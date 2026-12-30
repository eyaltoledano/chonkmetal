//! Which drafter a decode step uses, and whether each lane's MTP cache can serve it.
//!
//! Pure CPU logic with no Metal dependency. The scheduler asks [`pick_step_drafter`] once per step;
//! the engine tracks every slot's MTP cache with [`MtpPosition`] and refuses illegal transitions.
//!
//! Why lanes matter: one DFlash2 draft runs a 16-row block per lane through five layers, so its cost
//! grows with the lane count (about 4 ms alone, 8 ms at two lanes, 18 ms at four on an M4 Max), while
//! a batched one-token MTP draft stays under 1 ms. Alone, DFlash2's longer accepted runs pay for the
//! draft. With several lanes they do not.

use anyhow::{bail, Result};

use crate::speculate::MAX_VERIFY_T;

/// Hidden rows each slot can queue on the GPU before they must be written to its MTP cache.
pub const MTP_QUEUE_ROWS: usize = 96;

/// Operator setting for steps with two or more lanes (`CHONKMETAL_LANE_DRAFTER`).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum LaneDrafterMode {
    /// MTP when every lane's MTP cache is usable, plain decode otherwise.
    #[default]
    Auto,
    /// Never speculate with several lanes.
    Plain,
    /// Batched DFlash2 drafts for 2 to 4 lanes (the behaviour before this policy existed).
    DFlash2,
}

impl LaneDrafterMode {
    /// Parse `CHONKMETAL_LANE_DRAFTER`. `legacy_plain` is the older `CHONKMETAL_NO_DF2_MULTILANE`.
    pub fn parse(value: Option<&str>, legacy_plain: bool) -> Result<Self> {
        let fallback = if legacy_plain { Self::Plain } else { Self::Auto };
        match value.map(|v| v.trim().to_ascii_lowercase()).as_deref() {
            None | Some("") => Ok(fallback),
            Some("auto") => Ok(Self::Auto),
            Some("plain") => Ok(Self::Plain),
            Some("dflash2") => Ok(Self::DFlash2),
            Some(other) => bail!("CHONKMETAL_LANE_DRAFTER must be auto, plain or dflash2 (got {other:?})"),
        }
    }

    pub fn from_env() -> Result<Self> {
        Self::parse(
            std::env::var("CHONKMETAL_LANE_DRAFTER").ok().as_deref(),
            std::env::var_os("CHONKMETAL_NO_DF2_MULTILANE").is_some(),
        )
    }

    pub fn as_str(self) -> &'static str {
        match self {
            Self::Auto => "auto",
            Self::Plain => "plain",
            Self::DFlash2 => "dflash2",
        }
    }
}

/// Drafter for one decode step.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum StepDrafter {
    /// One lane: the solo stack (suffix, DFlash2 tree, MTP chain) decides.
    Solo,
    Mtp,
    DFlash2,
    Plain,
}

impl StepDrafter {
    pub fn as_str(self) -> &'static str {
        match self {
            Self::Solo => "solo",
            Self::Mtp => "mtp",
            Self::DFlash2 => "dflash2",
            Self::Plain => "plain",
        }
    }
}

/// What the policy needs to know about the coming step.
#[derive(Debug, Clone, Copy)]
pub struct StepFacts {
    pub lanes: usize,
    pub has_dflash2: bool,
    /// MTP weights are loaded, this lane count has a draft depth, and no lane's MTP cache is behind.
    pub mtp_ready: bool,
}

/// Lockstep speculation verifies two rows per lane and stays inside the fast 8-row trunk pass.
const LOCKSTEP_LANES: std::ops::RangeInclusive<usize> = 2..=4;

pub fn pick_step_drafter(mode: LaneDrafterMode, facts: StepFacts) -> StepDrafter {
    if facts.lanes <= 1 {
        return StepDrafter::Solo;
    }
    if !LOCKSTEP_LANES.contains(&facts.lanes) {
        return StepDrafter::Plain;
    }
    let mtp_or_plain = if facts.mtp_ready { StepDrafter::Mtp } else { StepDrafter::Plain };
    match mode {
        // The setting chooses between DFlash2 and MTP; without DFlash2 there is nothing to choose.
        _ if !facts.has_dflash2 => mtp_or_plain,
        LaneDrafterMode::Auto => mtp_or_plain,
        LaneDrafterMode::Plain => StepDrafter::Plain,
        LaneDrafterMode::DFlash2 => StepDrafter::DFlash2,
    }
}

/// State of one slot's MTP cache relative to its trunk cache.
///
/// The MTP cache holds one entry per pair `(hidden[i], token[i + 1])`. With `n` trunk tokens the last
/// pair needs token `n`, which is known only after sampling, so a cache is complete either without
/// that pair ([`Open`](Self::Open)) or with it ([`Closed`](Self::Closed)).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum MtpState {
    /// No tokens yet.
    Empty,
    /// Every pair but the last. An MTP draft or a prompt continuation can start here.
    Open,
    /// Every pair, counting queued ones. Any step that does not draft with MTP can start here.
    Closed,
    /// Pairs are missing and their hidden rows are gone. Only a slot reset recovers.
    Behind,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum MtpEvent {
    /// Prefill `rows` prompt tokens, writing their pairs in the same pass.
    Prefill { rows: usize },
    /// Queue the last pair now that its token is known.
    Close,
    /// A step that did not draft with MTP kept `rows` tokens; queue their pairs, last one included.
    Step { rows: usize },
    /// Write all queued pairs into the MTP cache.
    Flush,
    /// Drop the last pair so a draft or a new prompt can supply its token.
    Reopen,
    /// An MTP draft was verified and `accepted` drafts were kept and written.
    Lockstep { accepted: usize },
}

/// Lengths that define an [`MtpState`].
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub struct MtpPosition {
    /// Tokens in the trunk cache.
    pub trunk: usize,
    /// Pairs written to the MTP cache.
    pub cached: usize,
    /// Pairs whose hidden rows wait in the slot's GPU queue.
    pub queued: usize,
}

impl MtpPosition {
    pub fn state(&self) -> MtpState {
        let pairs = self.cached + self.queued;
        match self.trunk {
            0 if pairs == 0 => MtpState::Empty,
            t if t > 0 && pairs == t => MtpState::Closed,
            t if t > 0 && pairs + 1 == t => MtpState::Open,
            _ => MtpState::Behind,
        }
    }

    /// The queue must be written before another step could overflow it.
    pub fn queue_is_full(&self) -> bool {
        self.queued + 1 + MAX_VERIFY_T > MTP_QUEUE_ROWS
    }

    /// Next position after `event`, or an error if the event is illegal in the current state.
    pub fn apply(self, event: MtpEvent) -> Result<Self> {
        use MtpEvent as E;
        use MtpState as S;
        let mut next = self;
        match (self.state(), event) {
            // A cache that is behind stays behind: the trunk moves on and nothing is written.
            (S::Behind, E::Prefill { rows } | E::Step { rows }) => next.trunk += rows,
            (S::Behind, E::Close | E::Reopen) => {}
            // Queued rows no longer line up with the cache, so drop them.
            (S::Behind, E::Flush) => next.queued = 0,

            (S::Empty, E::Prefill { rows }) if rows > 0 => {
                next.trunk = rows;
                next.cached = rows - 1;
            }
            (S::Open, E::Prefill { rows }) if rows > 0 && self.queued == 0 => {
                next.trunk += rows;
                next.cached += rows;
            }

            (S::Open, E::Close) => next.queued += 1,
            (S::Closed, E::Close) => {}

            (S::Closed, E::Step { rows }) if rows > 0 => {
                next.trunk += rows;
                next.queued += rows;
            }

            (_, E::Flush) => {
                next.cached += self.queued;
                next.queued = 0;
            }

            (S::Closed, E::Reopen) if self.queued > 0 => next.queued -= 1,
            (S::Closed, E::Reopen) => next.cached -= 1,
            (S::Open | S::Empty, E::Reopen) => {}

            (S::Open, E::Lockstep { accepted }) if self.queued == 0 => {
                next.trunk += 1 + accepted;
                next.cached += 1 + accepted;
            }
            (state, event) => bail!("illegal MTP cache transition: {event:?} in {state:?} ({self:?})"),
        }
        if next.queued > MTP_QUEUE_ROWS {
            bail!("MTP queue overflow: {} rows > {MTP_QUEUE_ROWS}", next.queued);
        }
        Ok(next)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn facts(lanes: usize, has_dflash2: bool, mtp_ready: bool) -> StepFacts {
        StepFacts { lanes, has_dflash2, mtp_ready }
    }

    #[test]
    fn mode_parses_and_rejects_typos() {
        use LaneDrafterMode as M;
        assert_eq!(M::parse(None, false).unwrap(), M::Auto);
        assert_eq!(M::parse(Some("  "), false).unwrap(), M::Auto);
        assert_eq!(M::parse(None, true).unwrap(), M::Plain);
        assert_eq!(M::parse(Some("Auto"), true).unwrap(), M::Auto, "the new setting wins");
        for m in [M::Auto, M::Plain, M::DFlash2] {
            assert_eq!(M::parse(Some(m.as_str()), false).unwrap(), m);
        }
        assert!(M::parse(Some("mpt"), false).is_err());
    }

    #[test]
    fn policy_covers_every_lane_count() {
        use LaneDrafterMode as M;
        use StepDrafter as D;
        for mode in [M::Auto, M::Plain, M::DFlash2] {
            for df2 in [false, true] {
                for mtp in [false, true] {
                    assert_eq!(pick_step_drafter(mode, facts(1, df2, mtp)), D::Solo);
                    for lanes in 5..=8 {
                        assert_eq!(pick_step_drafter(mode, facts(lanes, df2, mtp)), D::Plain);
                    }
                }
            }
        }
        for lanes in 2..=4 {
            assert_eq!(pick_step_drafter(M::Auto, facts(lanes, true, true)), D::Mtp);
            assert_eq!(pick_step_drafter(M::Auto, facts(lanes, true, false)), D::Plain);
            assert_eq!(pick_step_drafter(M::Plain, facts(lanes, true, true)), D::Plain);
            assert_eq!(pick_step_drafter(M::DFlash2, facts(lanes, true, true)), D::DFlash2);
            // MTP-only servers keep their lockstep MTP whatever the setting says.
            for mode in [M::Auto, M::Plain, M::DFlash2] {
                assert_eq!(pick_step_drafter(mode, facts(lanes, false, true)), D::Mtp);
                assert_eq!(pick_step_drafter(mode, facts(lanes, false, false)), D::Plain);
            }
        }
    }

    fn run(mut p: MtpPosition, events: &[MtpEvent]) -> MtpPosition {
        for &e in events {
            p = p.apply(e).unwrap_or_else(|err| panic!("{err}"));
        }
        p
    }

    #[test]
    fn solo_then_lockstep_then_solo_keeps_every_pair() {
        use MtpEvent as E;
        let p = run(MtpPosition::default(), &[E::Prefill { rows: 100 }, E::Prefill { rows: 20 }]);
        assert_eq!((p.state(), p.cached), (MtpState::Open, 119));

        let solo = run(p, &[E::Close, E::Step { rows: 3 }, E::Close, E::Step { rows: 1 }]);
        assert_eq!((solo.state(), solo.trunk, solo.cached, solo.queued), (MtpState::Closed, 124, 119, 5));

        let joined = run(solo, &[E::Reopen, E::Flush]);
        assert_eq!((joined.state(), joined.cached, joined.queued), (MtpState::Open, 123, 0));

        let lock = run(joined, &[E::Lockstep { accepted: 1 }, E::Lockstep { accepted: 0 }]);
        assert_eq!((lock.state(), lock.trunk, lock.cached), (MtpState::Open, 127, 126));

        let left = run(lock, &[E::Close, E::Step { rows: 6 }]);
        assert_eq!((left.state(), left.queued), (MtpState::Closed, 7));
    }

    #[test]
    fn reopen_after_a_full_flush_steps_the_cache_back() {
        use MtpEvent as E;
        let p = run(MtpPosition { trunk: 10, cached: 9, queued: 0 }, &[E::Close, E::Flush]);
        assert_eq!((p.state(), p.cached), (MtpState::Closed, 10));
        let p = run(p, &[E::Reopen]);
        assert_eq!((p.state(), p.cached), (MtpState::Open, 9));
    }

    #[test]
    fn illegal_transitions_are_rejected() {
        use MtpEvent as E;
        let empty = MtpPosition::default();
        let open = MtpPosition { trunk: 10, cached: 9, queued: 0 };
        let open_queued = MtpPosition { trunk: 10, cached: 6, queued: 3 };
        let closed = MtpPosition { trunk: 10, cached: 9, queued: 1 };
        let behind = MtpPosition { trunk: 10, cached: 4, queued: 0 };
        for (p, e) in [
            (empty, E::Close),
            (empty, E::Step { rows: 1 }),
            (empty, E::Lockstep { accepted: 0 }),
            (empty, E::Prefill { rows: 0 }),
            // Stepping past an open pair would lose the hidden row it needs.
            (open, E::Step { rows: 1 }),
            // Drafts and prompt chunks write after the cached pairs, so queued ones must land first.
            (open_queued, E::Lockstep { accepted: 1 }),
            (open_queued, E::Prefill { rows: 5 }),
            // The last pair's token would be guessed twice.
            (closed, E::Lockstep { accepted: 1 }),
            (closed, E::Prefill { rows: 5 }),
            (closed, E::Step { rows: 0 }),
            (behind, E::Lockstep { accepted: 0 }),
        ] {
            assert!(p.apply(e).is_err(), "{e:?} must be illegal in {:?}", p.state());
        }
    }

    #[test]
    fn behind_is_absorbing() {
        use MtpEvent as E;
        let mut p = MtpPosition { trunk: 500, cached: 0, queued: 7 };
        for e in [E::Close, E::Step { rows: 4 }, E::Flush, E::Reopen, E::Prefill { rows: 64 }] {
            p = p.apply(e).unwrap();
            assert_eq!(p.state(), MtpState::Behind);
            assert_eq!(p.cached, 0);
        }
        assert_eq!((p.trunk, p.queued), (568, 0));
    }

    #[test]
    fn queue_never_overflows_when_flushed_on_demand() {
        use MtpEvent as E;
        let mut p = run(MtpPosition::default(), &[E::Prefill { rows: 64 }]);
        let mut flushes = 0;
        for i in 0..400usize {
            if p.queue_is_full() {
                p = p.apply(E::Flush).unwrap();
                flushes += 1;
            }
            p = run(p, &[E::Close, E::Step { rows: 1 + i % MAX_VERIFY_T }]);
            assert_eq!(p.state(), MtpState::Closed);
        }
        assert!(flushes > 0);
        // Without the check a wide enough run of steps is refused rather than corrupted.
        let full = MtpPosition { trunk: 200, cached: 200 - MTP_QUEUE_ROWS, queued: MTP_QUEUE_ROWS };
        assert!(full.apply(E::Step { rows: 1 }).is_err());
    }

    /// Drive one lane the way the scheduler does, through every kind of step in random order.
    #[test]
    fn lane_changes_in_any_order_never_lose_a_pair() {
        use MtpEvent as E;
        let mut rng = 0x9E37_79B9_7F4A_7C15u64;
        let mut roll = |n: usize| {
            rng ^= rng << 13;
            rng ^= rng >> 7;
            rng ^= rng << 17;
            (rng % n as u64) as usize
        };
        for _ in 0..200 {
            let mut p = run(MtpPosition::default(), &[E::Prefill { rows: 1 + roll(300) }]);
            for _ in 0..300 {
                let before = p.trunk;
                let grew;
                match roll(5) {
                    // Solo DFlash2, suffix or plain step.
                    0..=2 => {
                        if p.queue_is_full() {
                            p = run(p, &[E::Flush]);
                        }
                        grew = 1 + roll(MAX_VERIFY_T);
                        p = run(p, &[E::Close, E::Step { rows: grew }]);
                    }
                    // Lockstep MTP step.
                    3 => {
                        let accepted = roll(2);
                        grew = 1 + accepted;
                        p = run(p, &[E::Reopen, E::Flush, E::Lockstep { accepted }]);
                    }
                    // The finished slot continues with the next prompt of the conversation.
                    _ => {
                        grew = 1 + roll(1024);
                        p = run(p, &[E::Reopen, E::Flush, E::Prefill { rows: grew }]);
                    }
                }
                assert_eq!(p.trunk, before + grew);
                assert!(matches!(p.state(), MtpState::Open | MtpState::Closed), "{p:?}");
            }
        }
    }
}
