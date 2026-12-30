//! Pure request lifecycle, prefill plan and prefill/decode interleaving policy.
//!
//! No Metal, no clocks, no I/O: the engine loop feeds measured durations in and executes the steps
//! that come out, so every scheduling rule here is unit-tested on the CPU.
//!
//! ```text
//! Queued --Admit--> Prefilling{pos,len} --Chunk*--> Prefilling{len,len} --FirstToken--> Decoding
//!    |                    |                                 |                              |
//!    +---Cancel/Fail------+--------------Cancel/Fail--------+--Finish (prefix prime)       +--Finish/Cancel/Fail
//! ```
//!
//! Why interleave: running a whole prompt before the next decode step freezes every other stream for
//! as long as that prompt takes. The policy bounds both sides of the trade:
//! - active streams: prefill never holds the engine longer than `max_stall_ms` (or one smallest
//!   chunk, if even that is slower) between two decode steps;
//! - the long prompt: decode gets `decode_share` of the engine while a prompt is waiting, plus at
//!   most the remainder of one decode step, which is paid back on the next turn.

use std::fmt;

/// Where a request is in its life. Exactly one of these at any time.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Phase {
    Queued,
    Prefilling { pos: usize, len: usize },
    Decoding,
    Finished,
    Cancelled,
    Failed,
}

/// Everything that can happen to a request.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Event {
    /// Got a slot; `cached` of `len` prompt tokens were restored from a warm prefix.
    Admit { cached: usize, len: usize },
    /// Prompt tokens up to `to` are now in the slot's KV and recurrent state.
    Chunk { to: usize },
    /// The whole prompt is in and its first token was sampled.
    FirstToken,
    Finish,
    Cancel,
    Fail,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct IllegalTransition {
    pub from: Phase,
    pub event: Event,
}

impl fmt::Display for IllegalTransition {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "illegal request transition: {:?} on {:?}", self.event, self.from)
    }
}

impl std::error::Error for IllegalTransition {}

impl Phase {
    pub fn is_terminal(self) -> bool {
        matches!(self, Phase::Finished | Phase::Cancelled | Phase::Failed)
    }

    /// The only place a request changes phase. `self` is unchanged when the event is rejected.
    pub fn apply(&mut self, event: Event) -> Result<(), IllegalTransition> {
        *self = match (*self, event) {
            (Phase::Queued, Event::Admit { cached, len }) if cached < len => {
                Phase::Prefilling { pos: cached, len }
            }
            (Phase::Prefilling { pos, len }, Event::Chunk { to }) if pos < to && to <= len => {
                Phase::Prefilling { pos: to, len }
            }
            (Phase::Prefilling { pos, len }, Event::FirstToken) if pos == len => Phase::Decoding,
            // A primed fork_batch prefix is complete once its prompt is in; it never decodes.
            (Phase::Prefilling { pos, len }, Event::Finish) if pos == len => Phase::Finished,
            (Phase::Decoding, Event::Finish) => Phase::Finished,
            (p, Event::Cancel) if !p.is_terminal() => Phase::Cancelled,
            (p, Event::Fail) if !p.is_terminal() => Phase::Failed,
            (from, event) => return Err(IllegalTransition { from, event }),
        };
        Ok(())
    }
}

/// What has to happen when prefill reaches a stop position.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum StopKind {
    /// End of the reusable system + tools prefix: persist it to the L2 disk cache.
    SystemCapsule,
    /// End of the prompt minus the trailing pre-closed think block: checkpoint for the next turn.
    PromptCheckpoint,
    /// End of the prompt.
    PromptEnd,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Stop {
    pub at: usize,
    pub kind: StopKind,
    /// The state at `at` becomes reusable by other requests that share this prefix.
    pub publishes: bool,
}

/// One contiguous run of prompt tokens for the engine.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Chunk {
    pub start: usize,
    pub end: usize,
    /// End of the segment this chunk belongs to (the next stop, whether or not this chunk reaches it).
    pub segment_end: usize,
    /// The stop reached by this chunk.
    pub stop: Option<Stop>,
}

/// Ordered stop positions of one prompt. Chunks never cross a stop.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct PrefillPlan {
    stops: Vec<Stop>,
}

impl PrefillPlan {
    /// `stops` may be given in any order; those outside `cached < at < len` are dropped and
    /// `PromptEnd` at `len` is always last.
    pub fn new(cached: usize, len: usize, end_publishes: bool, stops: &[Stop]) -> Self {
        let mut v: Vec<Stop> = stops
            .iter()
            .copied()
            .filter(|s| s.kind != StopKind::PromptEnd && s.at > cached && s.at < len)
            .collect();
        v.sort_by_key(|s| s.at);
        v.dedup_by_key(|s| s.at);
        v.push(Stop { at: len, kind: StopKind::PromptEnd, publishes: end_publishes });
        Self { stops: v }
    }

    pub fn len(&self) -> usize {
        self.stops.last().map_or(0, |s| s.at)
    }

    pub fn is_empty(&self) -> bool {
        self.len() == 0
    }

    fn next_stop(&self, pos: usize) -> Option<Stop> {
        self.stops.iter().copied().find(|s| s.at > pos)
    }

    /// Next chunk of at most `max_rows` tokens, or `None` when the prompt is done.
    pub fn next_chunk(&self, pos: usize, max_rows: usize) -> Option<Chunk> {
        let stop = self.next_stop(pos)?;
        let end = (pos + max_rows.max(1)).min(stop.at);
        Some(Chunk {
            start: pos,
            end,
            segment_end: stop.at,
            stop: (end == stop.at).then_some(stop),
        })
    }

    pub fn has(&self, kind: StopKind) -> bool {
        self.stops.iter().any(|s| s.kind == kind)
    }

    /// Longest prefix of `query` this prompt will publish after `pos`. A request that shares it
    /// should wait for it rather than compute the same tokens a second time. Exact-match only:
    /// recurrent state cannot rewind. `from_disk` = the querying request may restore L2 capsules.
    pub fn will_publish_prefix_of(
        &self,
        pos: usize,
        prompt: &[u32],
        query: &[u32],
        from_disk: bool,
    ) -> Option<usize> {
        self.stops
            .iter()
            .rev()
            .filter(|s| s.publishes && (from_disk || s.kind != StopKind::SystemCapsule))
            .filter(|s| s.at > pos && s.at < query.len() && s.at <= prompt.len())
            .find(|s| prompt[..s.at] == query[..s.at])
            .map(|s| s.at)
    }
}

/// Tuning for [`Interleaver`].
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct InterleaveConfig {
    /// `false` restores run-to-completion prefill, one prompt at a time in arrival order.
    pub enabled: bool,
    /// Chunk size when no stream is waiting on the engine.
    pub full_rows: usize,
    /// Smallest chunk used while other streams decode.
    pub min_rows: usize,
    /// Longest time prefill may hold the engine between two decode steps.
    pub max_stall_ms: f64,
    /// Fraction of engine time decode keeps while a prompt is being prefilled. Every turn contains
    /// at least one decode step, so very small values are exceeded.
    pub decode_share: f64,
}

pub const DEFAULT_MIN_ROWS: usize = 256;
/// Room for 512-token chunks on an M4 Max, which cost about as much per token as full 1024-token
/// ones. A lower limit falls back to 256-token chunks at about 1.4x the cost per token; a higher one
/// only makes the pauses longer.
pub const DEFAULT_MAX_STALL_MS: f64 = 700.0;
pub const DEFAULT_DECODE_SHARE: f64 = 0.25;
/// The oldest prompt gets at least one of every `1 + MAX_BYPASS` chunks, however many shorter
/// prompts keep arriving.
pub const MAX_BYPASS: u32 = 3;

impl InterleaveConfig {
    pub fn new(full_rows: usize) -> Self {
        let full_rows = full_rows.max(64);
        Self {
            enabled: true,
            full_rows,
            min_rows: DEFAULT_MIN_ROWS.min(full_rows),
            max_stall_ms: DEFAULT_MAX_STALL_MS,
            decode_share: DEFAULT_DECODE_SHARE,
        }
    }

    /// Apply `CHONKMETAL_PREFILL_INTERLEAVE`, `CHONKMETAL_PREFILL_MAX_STALL_MS` and
    /// `CHONKMETAL_PREFILL_DECODE_SHARE`. Values that do not parse are ignored.
    pub fn from_lookup(full_rows: usize, get: impl Fn(&str) -> Option<String>) -> Self {
        let mut c = Self::new(full_rows);
        if let Some(v) = get("CHONKMETAL_PREFILL_INTERLEAVE") {
            let t = v.trim();
            c.enabled = !(t == "0" || t.eq_ignore_ascii_case("false") || t.eq_ignore_ascii_case("off"));
        }
        let num = |k: &str| {
            get(k)
                .and_then(|v| v.trim().parse::<f64>().ok())
                .filter(|v| v.is_finite())
        };
        if let Some(v) = num("CHONKMETAL_PREFILL_MAX_STALL_MS") {
            c.max_stall_ms = v.max(0.0);
        }
        if let Some(v) = num("CHONKMETAL_PREFILL_DECODE_SHARE") {
            c.decode_share = v.clamp(0.0, 0.9);
        }
        c
    }

    fn owed_per_stall(&self) -> f64 {
        self.decode_share / (1.0 - self.decode_share)
    }
}

/// What the policy needs to know about one prompt in flight, oldest first.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct JobView {
    /// Prompt tokens still to compute.
    pub remaining: usize,
    /// Tokens until the next stop (caps the next chunk).
    pub to_stop: usize,
}

/// The engine's next unit of work.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Step {
    Idle,
    Decode,
    Prefill { job: usize, max_rows: usize },
}

/// Whose turn it is while both kinds of work are waiting.
#[derive(Debug, Clone, Copy, PartialEq)]
enum Turn {
    Prefill { stalled_ms: f64 },
    Decode { owed_ms: f64 },
}

/// Decides, step by step, whether the engine prefills or decodes.
#[derive(Debug, Clone)]
pub struct Interleaver {
    cfg: InterleaveConfig,
    turn: Turn,
    /// Decode time already given beyond what was owed (steps are not divisible).
    credit_ms: f64,
    bypassed: u32,
    cost: ChunkCost,
}

impl Interleaver {
    pub fn new(cfg: InterleaveConfig) -> Self {
        Self {
            cfg,
            turn: Turn::Prefill { stalled_ms: 0.0 },
            credit_ms: 0.0,
            bypassed: 0,
            cost: ChunkCost::default(),
        }
    }

    pub fn config(&self) -> &InterleaveConfig {
        &self.cfg
    }

    /// May another prompt start while `in_flight` prompts are being prefilled?
    pub fn may_admit(&self, in_flight: usize) -> bool {
        self.cfg.enabled || in_flight == 0
    }

    /// `decoding` = streams waiting for their next token; `jobs` = prompts in flight, oldest first.
    pub fn next(&mut self, decoding: usize, jobs: &[JobView]) -> Step {
        if jobs.is_empty() || decoding == 0 || !self.cfg.enabled {
            self.turn = Turn::Prefill { stalled_ms: 0.0 };
            self.credit_ms = 0.0;
            return match (jobs.is_empty(), decoding) {
                (true, 0) => Step::Idle,
                (true, _) => Step::Decode,
                (false, _) => Step::Prefill { job: self.pick(jobs), max_rows: self.cfg.full_rows },
            };
        }
        let Turn::Prefill { stalled_ms } = self.turn else {
            return Step::Decode;
        };
        let job = self.pick(jobs);
        let budget = self.cfg.max_stall_ms - stalled_ms;
        match self.rows_within(budget, jobs[job].to_stop) {
            Some(max_rows) => Step::Prefill { job, max_rows },
            // One smallest chunk always runs, so a slow machine still makes progress.
            None if stalled_ms == 0.0 => Step::Prefill { job, max_rows: self.cfg.min_rows },
            None => {
                self.turn = Turn::Decode {
                    owed_ms: stalled_ms * self.cfg.owed_per_stall() - self.credit_ms,
                };
                self.credit_ms = 0.0;
                Step::Decode
            }
        }
    }

    /// Report a finished chunk of prompt `job`: `rows` tokens took `chunk_ms` on the engine, and
    /// `held_ms` in total with the work around it (page eviction, checkpoints, capsule writes).
    pub fn on_prefill(&mut self, job: usize, rows: usize, chunk_ms: f64, held_ms: f64) {
        self.cost.record(rows, chunk_ms);
        self.bypassed = if job == 0 { 0 } else { self.bypassed + 1 };
        if let Turn::Prefill { ref mut stalled_ms } = self.turn {
            *stalled_ms += held_ms.max(chunk_ms).max(f64::MIN_POSITIVE);
        }
    }

    /// Report a finished decode step.
    pub fn on_decode(&mut self, ms: f64) {
        if let Turn::Decode { ref mut owed_ms } = self.turn {
            *owed_ms -= ms;
            if *owed_ms <= 0.0 {
                self.credit_ms = -*owed_ms;
                self.turn = Turn::Prefill { stalled_ms: 0.0 };
            }
        }
    }

    /// Shortest remaining prompt first (a short question never waits behind a long file), except
    /// that the oldest prompt is served after `MAX_BYPASS` chunks went to younger ones.
    fn pick(&self, jobs: &[JobView]) -> usize {
        if !self.cfg.enabled || self.bypassed >= MAX_BYPASS {
            return 0;
        }
        (0..jobs.len()).min_by_key(|&i| (jobs[i].remaining, i)).unwrap_or(0)
    }

    /// Largest chunk size (power-of-two steps from `min_rows` to `full_rows`) predicted to fit.
    fn rows_within(&self, budget_ms: f64, to_stop: usize) -> Option<usize> {
        let mut best = None;
        let mut rows = self.cfg.min_rows;
        loop {
            let fits = self
                .cost
                .predict(rows.min(to_stop))
                .is_some_and(|ms| ms <= budget_ms);
            if !fits {
                return best;
            }
            best = Some(rows);
            if rows >= self.cfg.full_rows || rows >= to_stop {
                return best;
            }
            rows = (rows * 2).min(self.cfg.full_rows);
        }
    }
}

/// Measured chunk cost by size class. Cost per token falls with chunk size, so classes are kept
/// apart instead of fitting one rate.
#[derive(Debug, Clone, Copy, Default)]
struct ChunkCost {
    ms: [Option<f64>; 5],
}

/// Largest chunk of each class; the Neural Engine pads to these sizes as well.
const CLASS_ROWS: [usize; 5] = [128, 256, 512, 1024, 2048];

impl ChunkCost {
    fn class(rows: usize) -> usize {
        CLASS_ROWS.iter().position(|&cap| rows <= cap).unwrap_or(CLASS_ROWS.len() - 1)
    }

    fn record(&mut self, rows: usize, ms: f64) {
        let c = Self::class(rows);
        // Read a partly filled chunk as a full one. Below 128 tokens the cost is mostly fixed.
        let ms = if c == 0 { ms } else { ms * CLASS_ROWS[c] as f64 / rows as f64 };
        // Prompts get slower with depth: follow quickly, but do not jump on one noisy sample.
        self.ms[c] = Some(self.ms[c].map_or(ms, |old| 0.5 * old + 0.5 * ms));
    }

    /// Upper bound for a chunk of `rows`, or `None` before anything was measured. A size never run
    /// before is bounded by the next larger one, and by the next smaller one at the same rate.
    fn predict(&self, rows: usize) -> Option<f64> {
        let c = Self::class(rows);
        let from_larger = self.ms[c..].iter().flatten().next().copied();
        if self.ms[c].is_some() {
            return from_larger;
        }
        let from_smaller = (0..c)
            .rev()
            .find_map(|k| Some(self.ms[k]? * CLASS_ROWS[c] as f64 / CLASS_ROWS[k] as f64));
        match (from_smaller, from_larger) {
            (Some(a), Some(b)) => Some(a.min(b)),
            (a, b) => a.or(b),
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    const ALL_PHASES: [Phase; 7] = [
        Phase::Queued,
        Phase::Prefilling { pos: 4, len: 10 },
        Phase::Prefilling { pos: 10, len: 10 },
        Phase::Decoding,
        Phase::Finished,
        Phase::Cancelled,
        Phase::Failed,
    ];

    #[test]
    fn a_request_walks_queued_prefilling_decoding_finished() {
        let mut p = Phase::Queued;
        for e in [
            Event::Admit { cached: 3, len: 10 },
            Event::Chunk { to: 7 },
            Event::Chunk { to: 10 },
            Event::FirstToken,
            Event::Finish,
        ] {
            p.apply(e).unwrap();
        }
        assert_eq!(p, Phase::Finished);
        // A fork_batch prime ends without ever decoding.
        let mut p = Phase::Prefilling { pos: 10, len: 10 };
        p.apply(Event::Finish).unwrap();
        assert_eq!(p, Phase::Finished);
    }

    #[test]
    fn every_transition_not_in_the_diagram_is_rejected_and_leaves_the_phase_alone() {
        let events = [
            Event::Admit { cached: 0, len: 5 },
            Event::Admit { cached: 5, len: 5 },
            Event::Chunk { to: 4 },
            Event::Chunk { to: 6 },
            Event::Chunk { to: 11 },
            Event::FirstToken,
            Event::Finish,
            Event::Cancel,
            Event::Fail,
        ];
        let mut legal = Vec::new();
        for from in ALL_PHASES {
            for event in events {
                let mut p = from;
                match p.apply(event) {
                    Ok(()) => legal.push((from, event)),
                    Err(e) => {
                        assert_eq!((e.from, e.event), (from, event));
                        assert_eq!(p, from, "a rejected event must not move the phase");
                    }
                }
            }
        }
        let mid = Phase::Prefilling { pos: 4, len: 10 };
        let end = Phase::Prefilling { pos: 10, len: 10 };
        let mut want = vec![
            (Phase::Queued, Event::Admit { cached: 0, len: 5 }),
            (Phase::Queued, Event::Cancel),
            (Phase::Queued, Event::Fail),
            (mid, Event::Chunk { to: 6 }),
            (mid, Event::Cancel),
            (mid, Event::Fail),
            (end, Event::FirstToken),
            (end, Event::Finish),
            (end, Event::Cancel),
            (end, Event::Fail),
            (Phase::Decoding, Event::Finish),
            (Phase::Decoding, Event::Cancel),
            (Phase::Decoding, Event::Fail),
        ];
        let key = |x: &(Phase, Event)| format!("{x:?}");
        want.sort_by_key(key);
        legal.sort_by_key(key);
        assert_eq!(legal, want);
    }

    #[test]
    fn plan_chunks_match_run_to_completion_boundaries_and_never_cross_a_stop() {
        let sys = Stop { at: 1500, kind: StopKind::SystemCapsule, publishes: true };
        let ckpt = Stop { at: 2998, kind: StopKind::PromptCheckpoint, publishes: true };
        let plan = PrefillPlan::new(10, 3000, false, &[ckpt, sys]);
        let mut pos = 10;
        let mut got = Vec::new();
        while let Some(c) = plan.next_chunk(pos, 1024) {
            got.push((c.start, c.end, c.segment_end, c.stop.map(|s| s.kind)));
            pos = c.end;
        }
        assert_eq!(
            got,
            [
                (10, 1034, 1500, None),
                (1034, 1500, 1500, Some(StopKind::SystemCapsule)),
                (1500, 2524, 2998, None),
                (2524, 2998, 2998, Some(StopKind::PromptCheckpoint)),
                (2998, 3000, 3000, Some(StopKind::PromptEnd)),
            ]
        );
        // Stops already covered by the cached prefix, or past the end, disappear.
        let plan = PrefillPlan::new(1500, 2000, true, &[sys, ckpt]);
        assert_eq!(plan.next_chunk(1500, 4096).unwrap().stop.unwrap().kind, StopKind::PromptEnd);
        assert_eq!(plan.next_chunk(2000, 1024), None);
    }

    #[test]
    fn a_request_sharing_an_unfinished_prefix_waits_for_it() {
        let prompt: Vec<u32> = (0..100).collect();
        let sys = Stop { at: 40, kind: StopKind::SystemCapsule, publishes: true };
        let plan = PrefillPlan::new(0, 100, true, &[sys]);
        let mut sibling = prompt[..40].to_vec();
        sibling.extend([900, 901, 902]);
        assert_eq!(plan.will_publish_prefix_of(0, &prompt, &sibling, true), Some(40));
        assert_eq!(plan.will_publish_prefix_of(0, &prompt, &sibling, false), None, "capsule is on disk");
        assert_eq!(plan.will_publish_prefix_of(40, &prompt, &sibling, true), None, "already published");
        let mut next_turn = prompt.clone();
        next_turn.extend([7, 8]);
        assert_eq!(plan.will_publish_prefix_of(40, &prompt, &next_turn, false), Some(100));
        // The identical prompt, an unrelated one, and an unpublished end give nothing to wait for.
        assert_eq!(plan.will_publish_prefix_of(40, &prompt, &prompt, true), None);
        assert_eq!(plan.will_publish_prefix_of(0, &prompt, &[5; 200], true), None);
        let quiet = PrefillPlan::new(0, 100, false, &[]);
        assert_eq!(quiet.will_publish_prefix_of(0, &prompt, &next_turn, true), None);
    }

    #[test]
    fn knobs_parse_clamp_and_ignore_garbage() {
        let get = |pairs: &'static [(&str, &str)]| {
            move |k: &str| pairs.iter().find(|(n, _)| *n == k).map(|(_, v)| v.to_string())
        };
        let d = InterleaveConfig::from_lookup(1024, |_| None);
        assert_eq!(d, InterleaveConfig::new(1024));
        assert!(d.enabled && d.min_rows == 256 && d.full_rows == 1024);
        let c = InterleaveConfig::from_lookup(
            128,
            get(&[
                ("CHONKMETAL_PREFILL_INTERLEAVE", "off"),
                ("CHONKMETAL_PREFILL_MAX_STALL_MS", "150"),
                ("CHONKMETAL_PREFILL_DECODE_SHARE", "7"),
            ]),
        );
        assert_eq!((c.enabled, c.min_rows, c.max_stall_ms, c.decode_share), (false, 128, 150.0, 0.9));
        let g = InterleaveConfig::from_lookup(
            1024,
            get(&[
                ("CHONKMETAL_PREFILL_MAX_STALL_MS", "NaN"),
                ("CHONKMETAL_PREFILL_DECODE_SHARE", "x"),
            ]),
        );
        assert_eq!(g, d);
    }

    // ---- Policy simulation: same loop shape as the engine, with a synthetic clock. ----

    /// (rows -> ms) of the simulated machine; `slow` scales it to an older device.
    fn chunk_ms(rows: usize, slow: f64) -> f64 {
        slow * (60.0 + 0.9 * rows as f64)
    }

    struct Sim {
        policy: Interleaver,
        now: f64,
        /// (arrival ms, prompt tokens left, decode tokens left after the first)
        arrivals: Vec<(f64, usize, usize)>,
        jobs: Vec<(usize, usize, usize)>, // (request id, remaining, decode tokens)
        lanes: Vec<(usize, usize)>,       // (request id, decode tokens left)
        first_token_at: Vec<Option<f64>>,
        decode_ends: Vec<f64>,
        slow: f64,
        step_ms: f64,
    }

    impl Sim {
        fn new(cfg: InterleaveConfig, lanes: usize, arrivals: &[(f64, usize, usize)]) -> Self {
            Self {
                policy: Interleaver::new(cfg),
                now: 0.0,
                arrivals: arrivals.to_vec(),
                jobs: Vec::new(),
                lanes: (0..lanes).map(|i| (1000 + i, usize::MAX)).collect(),
                first_token_at: vec![None; arrivals.len()],
                decode_ends: vec![0.0],
                slow: 1.0,
                step_ms: 47.0,
            }
        }

        fn run(&mut self) {
            let mut next_arrival = 0;
            while self.first_token_at.iter().any(Option::is_none) {
                while next_arrival < self.arrivals.len()
                    && self.arrivals[next_arrival].0 <= self.now
                    && self.policy.may_admit(self.jobs.len())
                {
                    let (_, n, d) = self.arrivals[next_arrival];
                    self.jobs.push((next_arrival, n, d));
                    next_arrival += 1;
                }
                let views: Vec<JobView> = self
                    .jobs
                    .iter()
                    .map(|j| JobView { remaining: j.1, to_stop: j.1 })
                    .collect();
                match self.policy.next(self.lanes.len(), &views) {
                    Step::Idle => self.now = self.arrivals[next_arrival].0.max(self.now),
                    Step::Decode => {
                        self.now += self.step_ms;
                        self.policy.on_decode(self.step_ms);
                        self.decode_ends.push(self.now);
                        self.lanes.iter_mut().for_each(|l| l.1 -= 1);
                        self.lanes.retain(|l| l.1 > 0);
                    }
                    Step::Prefill { job, max_rows } => {
                        let rows = max_rows.min(self.jobs[job].1);
                        let ms = chunk_ms(rows, self.slow);
                        self.now += ms;
                        self.policy.on_prefill(job, rows, ms, ms);
                        self.jobs[job].1 -= rows;
                        if self.jobs[job].1 == 0 {
                            let (id, _, d) = self.jobs.remove(job);
                            self.first_token_at[id] = Some(self.now);
                            if d > 0 {
                                self.lanes.push((id, d));
                            }
                        }
                    }
                }
            }
        }

        fn worst_gap(&self) -> f64 {
            self.decode_ends.windows(2).map(|w| w[1] - w[0]).fold(0.0, f64::max)
        }
    }

    fn solo_ms(tokens: usize, slow: f64) -> f64 {
        let full = tokens / 1024;
        full as f64 * chunk_ms(1024, slow)
            + if tokens % 1024 > 0 { chunk_ms(tokens % 1024, slow) } else { 0.0 }
    }

    #[test]
    fn long_prompt_neither_freezes_streams_nor_starves() {
        let cfg = InterleaveConfig::new(1024);
        let mut s = Sim::new(cfg, 3, &[(0.0, 30_000, 8)]);
        s.run();
        // One decode step on top of the stall budget is the longest any stream waits.
        assert!(s.worst_gap() <= cfg.max_stall_ms + s.step_ms, "gap {}", s.worst_gap());
        // The prompt pays the decode share plus the smaller-chunk overhead, and no more.
        let chunk_overhead = chunk_ms(256, 1.0) * 4.0 / chunk_ms(1024, 1.0);
        let bound = solo_ms(30_000, 1.0) * chunk_overhead / (1.0 - cfg.decode_share) + s.step_ms;
        let ttft = s.first_token_at[0].unwrap();
        assert!(ttft <= bound, "ttft {ttft} > {bound}");

        let mut old = Sim::new(InterleaveConfig { enabled: false, ..cfg }, 3, &[(0.0, 30_000, 8)]);
        old.run();
        let old_ttft = old.first_token_at[0].unwrap();
        assert!((old_ttft - solo_ms(30_000, 1.0)).abs() < 1e-6, "opt-out runs to completion");
        assert_eq!(old.decode_ends.len(), 1, "opt-out decodes nothing meanwhile");
    }

    /// Chunk sizes and longest hold for a 31K prompt next to three streams, at the chunk costs
    /// measured on an M4 Max.
    fn m4_max_run(max_stall_ms: f64) -> (Vec<usize>, f64) {
        let ms = |rows: usize| match rows {
            0..=256 => 1.25 * rows as f64,
            _ => 0.92 * rows as f64,
        };
        let cfg = InterleaveConfig { max_stall_ms, ..InterleaveConfig::new(1024) };
        let mut p = Interleaver::new(cfg);
        let (mut left, mut sizes, mut held, mut longest) = (31_093, Vec::new(), 0.0, 0.0f64);
        while left > 0 {
            match p.next(3, &[JobView { remaining: left, to_stop: left }]) {
                Step::Prefill { job, max_rows } => {
                    let rows = max_rows.min(left);
                    p.on_prefill(job, rows, ms(rows), ms(rows));
                    held += ms(rows);
                    longest = longest.max(held);
                    left -= rows;
                    sizes.push(rows);
                }
                Step::Decode => {
                    p.on_decode(42.0);
                    held = 0.0;
                }
                Step::Idle => unreachable!(),
            }
        }
        (sizes, longest)
    }

    #[test]
    fn default_limit_is_long_enough_for_512_token_chunks_and_no_longer() {
        let (sizes, longest) = m4_max_run(DEFAULT_MAX_STALL_MS);
        let big = sizes.iter().filter(|&&r| r == 512).count();
        assert!(big * 512 > 31_093 * 9 / 10, "mostly 512-token chunks: {sizes:?}");
        assert!(sizes.iter().all(|&r| r <= 512));
        assert!(longest <= DEFAULT_MAX_STALL_MS, "held {longest}");
        // 512 tokens are only tried once two 256-token chunks would fit.
        let (sizes, _) = m4_max_run(600.0);
        assert!(sizes.iter().all(|&r| r <= 256), "{sizes:?}");
    }

    #[test]
    fn slow_machine_falls_back_to_one_smallest_chunk_per_turn() {
        let cfg = InterleaveConfig::new(1024);
        let mut s = Sim::new(cfg, 3, &[(0.0, 8_000, 8)]);
        s.slow = 5.0;
        s.run();
        // The first turn has no measurement yet and may only be the smallest chunk.
        assert!(s.worst_gap() <= chunk_ms(256, 5.0) + s.step_ms, "gap {}", s.worst_gap());
    }

    #[test]
    fn prompts_run_at_full_size_when_nothing_is_decoding() {
        let mut s = Sim::new(InterleaveConfig::new(1024), 0, &[(0.0, 13_650, 0)]);
        s.run();
        assert!((s.first_token_at[0].unwrap() - solo_ms(13_650, 1.0)).abs() < 1e-6);
    }

    #[test]
    fn short_prompt_overtakes_a_long_one_mid_prefill() {
        for lanes in [0, 2] {
            let mut s = Sim::new(InterleaveConfig::new(1024), lanes, &[(0.0, 30_000, 8), (5_000.0, 60, 8)]);
            s.run();
            let short_ttft = s.first_token_at[1].unwrap() - 5_000.0;
            assert!(short_ttft < 2.0 * chunk_ms(1024, 1.0), "lanes {lanes}: {short_ttft}");
            assert!(s.first_token_at[0].unwrap() > s.first_token_at[1].unwrap());
        }
    }

    #[test]
    fn a_stream_of_short_prompts_cannot_starve_the_long_one() {
        let mut arrivals = vec![(0.0, 20_480, 1)];
        arrivals.extend((0..400).map(|i| (1.0 + i as f64 * 100.0, 200, 0)));
        let mut s = Sim::new(InterleaveConfig::new(1024), 0, &arrivals);
        s.run();
        // At least one chunk in every 1 + MAX_BYPASS belongs to the oldest prompt.
        let worst = 20.0 * (chunk_ms(1024, 1.0) + MAX_BYPASS as f64 * chunk_ms(200, 1.0));
        assert!(s.first_token_at[0].unwrap() <= worst + chunk_ms(1024, 1.0));
    }

    #[test]
    fn two_long_prompts_finish_in_order_and_together_keep_streams_alive() {
        let cfg = InterleaveConfig::new(1024);
        let mut s = Sim::new(cfg, 1, &[(0.0, 13_000, 50), (10.0, 13_000, 50)]);
        s.run();
        assert!(s.first_token_at[0] < s.first_token_at[1], "equal prompts keep arrival order");
        assert!(s.worst_gap() <= cfg.max_stall_ms + s.step_ms);
    }

    #[test]
    fn fork_lanes_with_short_tails_still_start_back_to_back() {
        // Four 40-token tails fit one stall budget: no decode step is forced in between.
        let mut p = Interleaver::new(InterleaveConfig::new(1024));
        p.on_prefill(0, 40, 60.0, 60.0);
        p.next(0, &[]);
        let mut jobs = vec![JobView { remaining: 40, to_stop: 40 }; 4];
        let mut decoding = 0;
        while !jobs.is_empty() {
            let Step::Prefill { job, .. } = p.next(decoding, &jobs) else {
                panic!("decode forced after {decoding} lanes")
            };
            p.on_prefill(job, 40, 60.0, 60.0);
            jobs.remove(job);
            decoding += 1;
        }
        assert_eq!(p.next(decoding, &[]), Step::Decode);
        assert_eq!(p.next(0, &[]), Step::Idle);
    }

    #[test]
    fn chunk_cost_bounds_sizes_it_has_not_seen() {
        let mut c = ChunkCost::default();
        assert_eq!(c.predict(256), None);
        c.record(1024, 1000.0);
        assert_eq!(c.predict(256), Some(1000.0), "bounded by the larger chunk");
        c.record(256, 200.0);
        assert_eq!(c.predict(512), Some(400.0), "two smaller ones bound it tighter");
        assert_eq!(c.predict(1024), Some(1000.0), "a measured size wins");
        c.record(256, 400.0);
        assert_eq!(c.predict(200), Some(300.0));
        c.record(600, 600.0);
        assert_eq!(c.predict(1024), Some(1012.0), "partly filled chunks count as full ones");
    }

    #[test]
    fn decode_share_holds_over_a_long_prompt() {
        // Below ~0.14 here the "one decode step per turn" floor takes over and the share is exceeded.
        for share in [0.2, 0.25, 0.5] {
            let cfg = InterleaveConfig { decode_share: share, ..InterleaveConfig::new(1024) };
            let mut s = Sim::new(cfg, 3, &[(0.0, 60_000, 1)]);
            s.run();
            let decode_ms = (s.decode_ends.len() - 1) as f64 * s.step_ms;
            let got = decode_ms / s.now;
            assert!((got - share).abs() < 0.02, "asked {share}, got {got}");
        }
    }
}
