//! Lets streams that are already decoding take a step while a long prompt is being read.
//!
//! Admission still reads one prompt from start to finish. The only addition is a pause between
//! pieces of that prompt, in which the caller runs decode passes. Whenever there is nobody to pause
//! for, or a pause is not possible, a chunk runs exactly as if this module did not exist.

use std::time::Duration;

use anyhow::Result;

use crate::state::PAGE_TOKENS;

/// Longest piece of a prompt, in tokens, that runs while streams wait.
pub const PIECE: usize = 512;
const DEFAULT_SHARE: f64 = 0.10;
const MAX_SHARE: f64 = 0.50;

/// Share of the time spent on a prompt that goes to waiting streams. `None` never pauses.
///
/// `CHONKMETAL_PREFILL_YIELD`: `0`, `off` or `false` turns pausing off; a number up to 0.5 sets the
/// share. Anything else keeps the default.
pub fn share_from_env() -> Option<f64> {
    parse_share(std::env::var("CHONKMETAL_PREFILL_YIELD").ok().as_deref())
}

fn parse_share(raw: Option<&str>) -> Option<f64> {
    let Some(v) = raw.map(str::trim) else {
        return Some(DEFAULT_SHARE);
    };
    if v.eq_ignore_ascii_case("off") || v.eq_ignore_ascii_case("false") {
        return None;
    }
    match v.parse::<f64>() {
        Ok(s) if s <= 0.0 => None,
        Ok(s) if s.is_finite() => Some(s.min(MAX_SHARE)),
        _ => Some(DEFAULT_SHARE),
    }
}

/// Free pages that must remain before streams may decode in the middle of a prompt: everything the
/// rest of the prompt needs, plus the headroom a decode pass keeps for itself.
pub fn pages_to_keep_free(tokens_left: usize, kv_sequences: usize, streams: usize) -> usize {
    (tokens_left.div_ceil(PAGE_TOKENS) + 1) * kv_sequences + streams * 4 + 16
}

/// Who runs next while one prompt is read. The only transitions are
/// `Reading -> Owing` (a piece finished with streams waiting), `Owing -> Reading` (they had their
/// turn) and `Owing -> Alone` (nobody left to wait for). `Alone` is final for the prompt.
#[derive(Clone, Copy, Debug, PartialEq)]
enum Turn {
    Alone,
    Reading,
    Owing(Duration),
}

/// Turn-taking state for one prompt. It outlives the separate prefill calls of an admission, so the
/// pause also happens between them.
pub struct Turns {
    share: f64,
    turn: Turn,
}

impl Turns {
    pub fn new(share: Option<f64>, streams_waiting: bool) -> Self {
        match share {
            Some(share) if streams_waiting => Self { share, turn: Turn::Reading },
            _ => Self::alone(),
        }
    }

    /// Never pauses.
    pub fn alone() -> Self {
        Self { share: 0.0, turn: Turn::Alone }
    }

    pub fn pauses(&self) -> bool {
        self.turn != Turn::Alone
    }

    /// Read `[pos, end)` of a prompt of `len` tokens. `decode(engine, left)` runs one decode pass
    /// with `left` prompt tokens still to read, and returns whether streams are still waiting.
    /// No pause follows the last piece: its result must be used before anything else runs.
    pub fn run<E>(
        &mut self,
        engine: &mut E,
        mut pos: usize,
        end: usize,
        len: usize,
        now: &dyn Fn() -> Duration,
        decode: &mut dyn FnMut(&mut E, usize) -> bool,
        read: &mut dyn FnMut(&mut E, usize, usize) -> Result<()>,
    ) -> Result<()> {
        while pos < end {
            if let Turn::Owing(due) = self.turn {
                let started = now();
                self.turn = loop {
                    if !decode(engine, len - pos) {
                        break Turn::Alone;
                    }
                    if now().saturating_sub(started) >= due {
                        break Turn::Reading;
                    }
                };
            }
            if self.turn == Turn::Alone {
                return read(engine, pos, end);
            }
            let stop = end.min(pos + PIECE);
            let started = now();
            read(engine, pos, stop)?;
            let spent = now().saturating_sub(started);
            self.turn = Turn::Owing(spent.mul_f64(self.share / (1.0 - self.share)));
            pos = stop;
        }
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::state::SlotPageManager;
    use std::cell::Cell;

    struct Rng(u64);
    impl Rng {
        fn below(&mut self, n: usize) -> usize {
            self.0 ^= self.0 << 13;
            self.0 ^= self.0 >> 7;
            self.0 ^= self.0 << 17;
            (self.0 % n as u64) as usize
        }
    }

    #[derive(Clone, Copy, Debug, PartialEq)]
    enum Ran {
        Read(usize, usize),
        Decode,
    }

    /// `main`'s chunk loop: check for a hang-up, read one chunk, repeat.
    fn chunks(start: usize, len: usize, step: usize, mut each: impl FnMut(usize, usize) -> Result<()>) -> Result<()> {
        let mut pos = start;
        while pos < len {
            let end = (pos + step).min(len);
            each(pos, end)?;
            pos = end;
        }
        Ok(())
    }

    /// Read a prompt in the given prefill calls, 1 us per token and 40 us per decode pass.
    fn trace(turns: &mut Turns, calls: &[(usize, usize)], step: usize, mut streams_for: usize) -> Vec<Ran> {
        let clock = Cell::new(0u64);
        let mut log: Vec<Ran> = Vec::new();
        for &(start, len) in calls {
            chunks(start, len, step, |pos, end| {
                turns.run(
                    &mut log,
                    pos,
                    end,
                    len,
                    &|| Duration::from_micros(clock.get()),
                    &mut |log, _| {
                        log.push(Ran::Decode);
                        clock.set(clock.get() + 40);
                        streams_for = streams_for.saturating_sub(1);
                        streams_for > 0
                    },
                    &mut |log, a, b| {
                        log.push(Ran::Read(a, b));
                        clock.set(clock.get() + (b - a) as u64);
                        Ok(())
                    },
                )
            })
            .unwrap();
        }
        log
    }

    #[test]
    fn setting_turns_it_off_or_changes_the_share() {
        for off in ["0", "off", "FALSE", " 0.0 ", "-1"] {
            assert_eq!(parse_share(Some(off)), None, "{off}");
        }
        assert_eq!(parse_share(None), Some(DEFAULT_SHARE));
        assert_eq!(parse_share(Some("0.25")), Some(0.25));
        assert_eq!(parse_share(Some("7")), Some(MAX_SHARE));
        for junk in ["", "abc", "NaN", "inf"] {
            assert_eq!(parse_share(Some(junk)), Some(DEFAULT_SHARE), "{junk}");
        }
    }

    #[test]
    fn off_or_nobody_waiting_reads_the_same_chunks_as_before() {
        let calls = [(0, 3000), (3000, 9001), (9001, 9003)];
        let mut plain = Vec::new();
        for (start, len) in calls {
            chunks(start, len, 1024, |a, b| {
                plain.push(Ran::Read(a, b));
                Ok(())
            })
            .unwrap();
        }
        assert_eq!(trace(&mut Turns::new(None, true), &calls, 1024, 99), plain);
        assert_eq!(trace(&mut Turns::new(Some(0.25), false), &calls, 1024, 99), plain);
        assert_eq!(trace(&mut Turns::alone(), &calls, 1024, 99), plain);
    }

    #[test]
    fn full_chunks_come_back_when_the_last_stream_ends() {
        let log = trace(&mut Turns::new(Some(0.1), true), &[(0, 8192)], 1024, 2);
        let last_decode = log.iter().rposition(|r| *r == Ran::Decode).unwrap();
        assert_eq!(log.iter().filter(|r| **r == Ran::Decode).count(), 2);
        assert_eq!(log.last(), Some(&Ran::Read(7168, 8192)));
        assert!(log[last_decode + 1..].iter().skip(1).all(|r| matches!(r, Ran::Read(a, b) if b - a == 1024)));
    }

    #[test]
    fn a_failed_piece_stops_the_prompt() {
        let mut seen = 0;
        let res = Turns::new(Some(0.1), true).run(
            &mut seen,
            0,
            1024,
            1024,
            &|| Duration::ZERO,
            &mut |_, _| panic!("no decode may follow a failure"),
            &mut |seen, _, _| {
                *seen += 1;
                anyhow::bail!("gpu fault")
            },
        );
        assert!(res.is_err());
        assert_eq!(seen, 1);
    }

    #[test]
    fn random_prompts_are_read_once_in_order_with_bounded_pauses_and_no_trailing_decode() {
        let mut rng = Rng(0x9E37_79B9_7F4A_7C15);
        for case in 0..20_000 {
            let len = 1 + rng.below(20_000);
            let mut cuts = vec![rng.below(len), rng.below(len), rng.below(len)];
            cuts.sort_unstable();
            cuts.push(len);
            let calls: Vec<(usize, usize)> = cuts.windows(2).map(|w| (w[0], w[1])).filter(|(a, b)| a < b).collect();
            let step = [64, 256, 1000, 1024][rng.below(4)];
            let share = [0.05, 0.1, 0.25, 0.5][rng.below(4)];
            let streams_for = 1 + rng.below(60);
            let log = trace(&mut Turns::new(Some(share), true), &calls, step, streams_for);

            let mut at = calls[0].0;
            let (mut run, mut decodes) = (0, 0);
            for r in &log {
                match *r {
                    Ran::Read(a, b) => {
                        assert_eq!(a, at, "case {case}: gap or repeat");
                        at = b;
                        run += 1;
                        // While streams wait, exactly one piece separates two decode passes.
                        if decodes < streams_for {
                            assert!(run == 1 && b - a <= PIECE, "case {case}: streams waited too long");
                        }
                    }
                    Ran::Decode => {
                        decodes += 1;
                        run = 0;
                    }
                }
            }
            assert_eq!(at, len, "case {case}: prompt not finished");
            assert!(matches!(log.last(), Some(Ran::Read(..))), "case {case}: decode after the last piece");
            // Streams get at most their share, plus at most one pass per piece.
            let pieces = log.len() - decodes;
            let owed = (len - calls[0].0) as f64 * share / (1.0 - share);
            assert!(decodes as f64 * 40.0 <= owed + 40.0 * pieces as f64, "case {case}: prompt slowed too much");
        }
    }

    /// Streams grow while a prompt is read, on the real page allocator with idle warm slots in the
    /// way. The prompt must always get its pages, and nothing may leak.
    #[test]
    fn random_streams_never_take_the_prompts_pages() {
        const SLOTS: usize = 4;
        const CONTEXT: usize = 4096;
        let mut rng = Rng(0xD1B5_4A32_D192_ED03);
        let mut refused = 0;
        for case in 0..3_000 {
            // From the server's own sizing (every slot can be full) down to far too small.
            let full = SLOTS * CONTEXT.div_ceil(PAGE_TOKENS) + 64;
            let tight = rng.below(2) == 1;
            let pool = if tight { 90 + rng.below(full - 90) } else { full };
            let mut mgr = SlotPageManager::new(SLOTS, CONTEXT, pool);
            let grow = |mgr: &mut SlotPageManager, slot: usize, n: usize| -> Result<()> {
                mgr.prepare_append_trunk_bounded(slot, n)?;
                mgr.trunk_seq[slot].seq_len += n;
                Ok(())
            };
            let n_streams = 1 + rng.below(3);
            let streams: Vec<usize> = (1..=n_streams).collect();
            let mut fits = true;
            for s in 1..SLOTS {
                fits &= grow(&mut mgr, s, 1 + rng.below(1500)).is_ok();
            }
            let len = 1 + rng.below(CONTEXT - 64);
            // Admission's own rule: room for the whole prompt, or the request fails as it does today.
            mgr.evict_idle_for_pages(&streams, &[], &[0], len.div_ceil(PAGE_TOKENS) + 4);
            if !fits || mgr.pool.free_pages() < len.div_ceil(PAGE_TOKENS) + 4 {
                continue;
            }
            let mut turns = Turns::new(Some(0.5), true);
            // A pass takes 20 to 512 ticks and a token one, so a pause holds up to 25 passes.
            let clock = Cell::new(0u64);
            let pass = 20 + rng.below(493) as u64;
            chunks(0, len, 1024, |pos, end| {
                turns.run(
                    &mut mgr,
                    pos,
                    end,
                    len,
                    &|| Duration::from_micros(clock.get()),
                    &mut |mgr, left| {
                        clock.set(clock.get() + pass);
                        let need = pages_to_keep_free(left, 1, streams.len());
                        mgr.evict_idle_for_pages(&streams, &[], &[0], need);
                        if mgr.pool.free_pages() < need {
                            refused += 1;
                            return false;
                        }
                        for &s in &streams {
                            let n = (1 + rng.below(32)).min(CONTEXT - mgr.trunk_seq[s].seq_len);
                            grow(mgr, s, n).expect("a stream ran out of pages");
                        }
                        true
                    },
                    &mut |mgr, a, b| {
                        clock.set(clock.get() + (b - a) as u64);
                        grow(mgr, 0, b - a)
                    },
                )
            })
            .unwrap_or_else(|e| panic!("case {case}: the prompt lost its pages: {e}"));
            assert_eq!(mgr.trunk_seq[0].seq_len, len);
            for s in 0..SLOTS {
                mgr.reset_slot(s);
            }
            assert_eq!(mgr.pool.used_pages(), 0, "case {case}: leaked pages");
        }
        assert!(refused > 0, "the tight pools never exercised the refusal");
    }
}
