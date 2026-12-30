//! Prompts between arrival and first token: admission into a slot (warm prefix fork, L2 restore,
//! page eviction), chunk-by-chunk prefill, prompt checkpoints, and `fork_batch` primes.
//!
//! The engine loop runs one [`Prefiller::step`] at a time and decodes active lanes in between, as
//! told by [`Interleaver`]. Everything a prompt needs between two chunks lives in its slot (paged KV,
//! recurrent state, DFlash2 rings, last hidden row), so any other work may run there. What does not
//! live in a slot is the engine's scratch: decode lanes must flush deferred DFlash2 taps before a
//! chunk overwrites them.
//!
//! Generic over [`PrefillEngine`] so slot, page and checkpoint bookkeeping is tested on the CPU.

use std::collections::HashMap;
use std::sync::atomic::Ordering;
use std::sync::Arc;
use std::time::Instant;

use anyhow::{anyhow, Result};
use para_core::StreamEvent;
use tokio::sync::oneshot;

use crate::dflash2_replay::{is_recording_enabled, ActiveReplayTrace, MAX_PROMPT_CTX_CAPTURE};
use crate::l2_prefix::{
    read_capsule_file, L2CapsuleMeta, L2IndexEntry, L2PrefixIndex, MAX_L2_TOKENS, MIN_L2_TOKENS,
};
use crate::lifecycle::{
    Chunk, Event, Interleaver, JobView, Phase, PrefillPlan, Stop, StopKind,
};
use crate::lora::scale_adapters;
use crate::model::{sample_from_logits, ChonkEngine, SampleParams};
use crate::scheduler::{
    pick_free_slot, pick_prompt_cache_slot, ScheduledRequest, SchedulerMetrics,
};
use crate::state::{SlotPageManager, PAGE_TOKENS};

/// One engine call: prompt tokens `chunk.start..chunk.end` into `slot`.
pub(crate) struct ChunkRun<'a> {
    pub slot: usize,
    pub prompt: &'a [u32],
    pub chunk: Chunk,
    pub adapters: &'a [(usize, f32)],
    pub sample: &'a SampleParams,
    pub replay: Option<&'a mut ActiveReplayTrace>,
}

pub(crate) struct ChunkDone {
    /// Sampled only by the chunk that ends a segment.
    pub token: Option<u32>,
    pub mtp_primed: usize,
}

/// The engine operations prefill needs.
pub(crate) trait PrefillEngine {
    fn mgr(&self) -> &SlotPageManager;
    fn mgr_mut(&mut self) -> &mut SlotPageManager;
    fn wait_idle(&mut self);
    fn reset_slot(&mut self, slot: usize) -> Result<()>;
    fn fork_slot(&mut self, src: usize, dst: usize) -> Result<()>;
    /// KV sequences that grow with the prompt: 2 when the native MTP head keeps its own.
    fn kv_sequences(&self) -> usize;
    fn run_chunk(&mut self, run: ChunkRun<'_>) -> Result<ChunkDone>;
    fn prompt_state_vec(&self, slot: usize) -> Result<Vec<f32>>;
    fn replay_trace(&self, req: &ScheduledRequest, cached: usize) -> Option<ActiveReplayTrace>;
    fn l2_signature(&self) -> String;
    fn export_l2(&mut self, slot: usize, tokens: &[u32], sig: &str) -> Result<(L2CapsuleMeta, Vec<u8>)>;
    fn import_l2(&mut self, slot: usize, meta: &L2CapsuleMeta, payload: &[u8]) -> Result<usize>;
}

impl PrefillEngine for ChonkEngine {
    fn mgr(&self) -> &SlotPageManager {
        &self.state.mgr
    }
    fn mgr_mut(&mut self) -> &mut SlotPageManager {
        &mut self.state.mgr
    }
    fn wait_idle(&mut self) {
        self.wait_pending_async();
    }
    fn reset_slot(&mut self, slot: usize) -> Result<()> {
        self.reset_slot_all(slot)
    }
    fn fork_slot(&mut self, src: usize, dst: usize) -> Result<()> {
        self.fork_slot_all(src, dst)
    }
    fn kv_sequences(&self) -> usize {
        1 + usize::from(self.weights.mtp.is_some() && !self.dflash2_replaces_mtp())
    }

    /// Trunk chunk with synchronized MTP priming in one command buffer, then DFlash2 absorption.
    fn run_chunk(&mut self, run: ChunkRun<'_>) -> Result<ChunkDone> {
        let Chunk { start, end, segment_end, .. } = run.chunk;
        let tokens = &run.prompt[start..end];
        let is_last = end == segment_end;
        let row_adps: Vec<&[(usize, f32)]> = vec![run.adapters; tokens.len()];
        let (tok_opt, mtp_primed) =
            self.forward_prefill_chunk_with_mtp(run.slot, tokens, start > 0, is_last, &row_adps)?;
        if self.has_dflash2() {
            self.dflash2_absorb_prefill_chunk(run.slot, start, tokens.len(), segment_end)?;
            if let Some(tr) = run.replay {
                let keep_from = segment_end.saturating_sub(MAX_PROMPT_CTX_CAPTURE);
                if end > keep_from {
                    let skip = keep_from.saturating_sub(start);
                    if let Ok(rows) = self.read_dflash2_tap_slice(skip, end - (start + skip)) {
                        tr.observe_prefill_tail(start + skip, &tokens[skip..], &rows);
                    }
                }
            }
        }
        let token = if !is_last {
            None
        } else if run.sample.is_greedy() {
            tok_opt
        } else {
            let mut rng = 0x9E37_79B9_7F4A_7C15u64 ^ (segment_end as u64);
            Some(sample_from_logits(self.logits_row_f32(0), run.sample, &[], &mut rng))
        };
        Ok(ChunkDone { token, mtp_primed })
    }

    fn prompt_state_vec(&self, slot: usize) -> Result<Vec<f32>> {
        ChonkEngine::prompt_state_vec(self, slot)
    }
    fn replay_trace(&self, req: &ScheduledRequest, cached: usize) -> Option<ActiveReplayTrace> {
        (self.has_dflash2() && req.record_dflash.unwrap_or_else(is_recording_enabled)).then(|| {
            ActiveReplayTrace::new(
                req.req_id.clone(),
                req.adapter_label.clone(),
                cached as u64,
                self.dflash2_tap_width(),
            )
        })
    }
    fn l2_signature(&self) -> String {
        self.model_l2_signature()
    }
    fn export_l2(&mut self, slot: usize, tokens: &[u32], sig: &str) -> Result<(L2CapsuleMeta, Vec<u8>)> {
        self.export_slot_to_l2(slot, tokens, sig)
    }
    fn import_l2(&mut self, slot: usize, meta: &L2CapsuleMeta, payload: &[u8]) -> Result<usize> {
        self.import_slot_from_l2(slot, meta, payload)
    }
}

/// A prompt to prefill and what to do with the result.
pub(crate) enum Work {
    Request(ScheduledRequest),
    /// `fork_batch` prefix: prefilled once, then pinned for the batch's lanes.
    Prime {
        batch_id: String,
        prompt_tokens: Vec<u32>,
        reply: oneshot::Sender<Result<(usize, usize)>>,
    },
}

impl Work {
    fn prompt(&self) -> &[u32] {
        match self {
            Work::Request(r) => &r.prompt_tokens,
            Work::Prime { prompt_tokens, .. } => prompt_tokens,
        }
    }

    /// The client hung up.
    fn abandoned(&self) -> bool {
        match self {
            Work::Request(r) => r.tx.is_closed(),
            Work::Prime { reply, .. } => reply.is_closed(),
        }
    }

    /// Batch whose pinned prefix this request still needs.
    fn batch_id(&self) -> Option<&str> {
        match self {
            Work::Request(r) => r.batch_id.as_deref(),
            Work::Prime { .. } => None,
        }
    }

    /// LoRA blend active while prefilling.
    fn adapters(&self) -> Vec<(usize, f32)> {
        match self {
            Work::Request(r) => scale_adapters(&r.adapters, r.answer_lora_scale),
            Work::Prime { .. } => Vec::new(),
        }
    }

    /// L2 capsules hold adapter-free state, and primes have never consulted them.
    fn reads_l2(&self) -> bool {
        matches!(self, Work::Request(_)) && self.adapters().is_empty()
    }

    fn end(self, metrics: &SchedulerMetrics, error: Option<anyhow::Error>) {
        match self {
            Work::Request(r) => match error {
                Some(e) if !r.tx.is_closed() => {
                    let _ = r.tx.send(StreamEvent::Error(e.to_string()));
                }
                _ => {
                    metrics.cancelled_requests.fetch_add(1, Ordering::Relaxed);
                }
            },
            Work::Prime { reply, .. } => {
                let _ = reply.send(Err(error.unwrap_or_else(|| anyhow!("prefix prime cancelled"))));
            }
        }
    }
}

/// A prompt that owns a slot and is being prefilled.
pub(crate) struct PrefillJob {
    pub slot: usize,
    work: Work,
    phase: Phase,
    plan: PrefillPlan,
    cached: usize,
    adapters: Vec<(usize, f32)>,
    replay: Option<ActiveReplayTrace>,
    started: Instant,
}

impl PrefillJob {
    fn pos(&self) -> usize {
        match self.phase {
            Phase::Prefilling { pos, .. } => pos,
            _ => self.plan.len(),
        }
    }

    pub fn view(&self) -> JobView {
        let pos = self.pos();
        JobView {
            remaining: self.plan.len() - pos,
            to_stop: self.plan.next_chunk(pos, usize::MAX - pos).map_or(0, |c| c.end - pos),
        }
    }
}

/// A request whose prompt is in and whose first token is sampled: ready to decode.
pub(crate) struct Primed {
    pub slot: usize,
    pub phase: Phase,
    pub req: ScheduledRequest,
    pub cached: usize,
    pub first_tok: u32,
    pub replay_trace: Option<ActiveReplayTrace>,
    pub state_vec: Option<Vec<f32>>,
    pub prefill_ms: f64,
}

/// A slot that is decoding, as far as slot and page bookkeeping cares.
#[derive(Clone, Copy)]
pub(crate) struct LaneRef<'a> {
    pub slot: usize,
    pub batch_id: Option<&'a str>,
}

/// Warm slot holding the first `usize` tokens of a prompt.
type ForkSrc = Option<(usize, usize)>;

pub(crate) struct Prefiller {
    /// `Phase::Queued`, in arrival order.
    pub pending: Vec<Work>,
    /// `Phase::Prefilling`, oldest first.
    pub jobs: Vec<PrefillJob>,
    pub batch_prime_slot: HashMap<String, usize>,
    pub last_prompt_cache_slot: Option<usize>,
    pub policy: Interleaver,
    l2_index: L2PrefixIndex,
    max_slots: usize,
    /// `[INST]`: ends the reusable system + tools prefix.
    inst_token: u32,
    metrics: Arc<SchedulerMetrics>,
}

impl Prefiller {
    pub fn new(
        policy: Interleaver,
        l2_index: L2PrefixIndex,
        max_slots: usize,
        inst_token: u32,
        metrics: Arc<SchedulerMetrics>,
    ) -> Self {
        Self {
            pending: Vec::new(),
            jobs: Vec::new(),
            batch_prime_slot: HashMap::new(),
            last_prompt_cache_slot: None,
            policy,
            l2_index,
            max_slots,
            inst_token,
            metrics,
        }
    }

    pub fn is_idle(&self) -> bool {
        self.pending.is_empty() && self.jobs.is_empty()
    }

    /// Every slot that must not be reused, forked over or evicted.
    pub fn busy_slots(&self, decoding: &[LaneRef<'_>]) -> Vec<usize> {
        decoding.iter().map(|l| l.slot).chain(self.jobs.iter().map(|j| j.slot)).collect()
    }

    pub fn unpin(&mut self, slot: usize) {
        self.batch_prime_slot.retain(|_, &mut s| s != slot);
    }

    /// Evict idle cached slots (including stale fork pins) until `min_free_pages` are free. Never
    /// touches a busy slot or one in `keep`.
    pub fn make_room<E: PrefillEngine>(
        &mut self,
        engine: &mut E,
        decoding: &[LaneRef<'_>],
        keep: &[usize],
        min_free_pages: usize,
    ) {
        if engine.mgr().pool.free_pages() >= min_free_pages {
            return;
        }
        engine.wait_idle();
        let busy = self.busy_slots(decoding);
        // A pin only protects its slot while a lane of that batch is still around.
        let live_pinned: Vec<usize> = self
            .batch_prime_slot
            .iter()
            .filter(|(bid, _)| self.batch_is_live(bid, decoding))
            .map(|(_, &s)| s)
            .collect();
        while engine.mgr().pool.free_pages() < min_free_pages {
            let Some(v) = engine.mgr().pick_eviction_victim(&busy, &live_pinned, keep) else {
                break;
            };
            let _ = engine.reset_slot(v);
            self.unpin(v);
        }
    }

    fn batch_is_live(&self, bid: &str, decoding: &[LaneRef<'_>]) -> bool {
        self.batch_has_sibling_in_slot(bid, decoding)
            || self.pending.iter().any(|w| w.batch_id() == Some(bid))
    }

    fn batch_has_sibling_in_slot(&self, bid: &str, decoding: &[LaneRef<'_>]) -> bool {
        decoding.iter().any(|l| l.batch_id == Some(bid))
            || self.jobs.iter().any(|j| j.work.batch_id() == Some(bid))
    }

    /// Give up on prompts whose client is gone and return their pages to the pool.
    pub fn drop_abandoned<E: PrefillEngine>(&mut self, engine: &mut E) {
        let mut i = 0;
        while i < self.jobs.len() {
            if self.jobs[i].work.abandoned() {
                self.abort(engine, i, None);
            } else {
                i += 1;
            }
        }
        let mut i = 0;
        while i < self.pending.len() {
            if self.pending[i].abandoned() {
                self.pending.remove(i).end(&self.metrics, None);
            } else {
                i += 1;
            }
        }
    }

    /// Terminal exit of a job that will not produce a token: `None` = cancelled.
    fn abort<E: PrefillEngine>(&mut self, engine: &mut E, idx: usize, error: Option<anyhow::Error>) {
        let mut job = self.jobs.remove(idx);
        let event = if error.is_some() { Event::Fail } else { Event::Cancel };
        let applied = job.phase.apply(event);
        debug_assert!(applied.is_ok(), "{applied:?}");
        // A partial prompt must never become a reusable prefix.
        let _ = engine.reset_slot(job.slot);
        engine.mgr_mut().active[job.slot] = false;
        self.unpin(job.slot);
        job.work.end(&self.metrics, error);
    }

    /// Move queued prompts into free slots. A prompt whose prefix another one is about to publish
    /// stays queued until then; later arrivals may pass it.
    pub fn admit<E: PrefillEngine>(&mut self, engine: &mut E, decoding: &[LaneRef<'_>]) {
        while self.policy.may_admit(self.jobs.len())
            && decoding.len() + self.jobs.len() < self.max_slots
        {
            let Some(i) = (0..self.pending.len()).find(|&i| !self.waits_for_prefix(engine, i)) else {
                return;
            };
            let fork_src = self.find_fork_src(engine, &self.pending[i]);
            let Some(slot) = self.pick_slot(engine, i, fork_src, decoding) else {
                return;
            };
            let work = self.pending.remove(i);
            if work.abandoned() {
                work.end(&self.metrics, None);
                continue;
            }
            self.start(engine, work, slot, fork_src, decoding);
        }
    }

    /// Best warm slot for this prompt: its batch's primed prefix, else the longest cached one.
    fn find_fork_src<E: PrefillEngine>(&self, engine: &E, work: &Work) -> ForkSrc {
        let mgr = engine.mgr();
        let prompt = work.prompt();
        work.batch_id()
            .and_then(|bid| self.batch_prime_slot.get(bid).copied())
            .and_then(|src| {
                let common = mgr.token_history[src]
                    .iter()
                    .zip(prompt)
                    .take_while(|(a, b)| a == b)
                    .count();
                (common > 0 && common < prompt.len() && common == mgr.trunk_seq[src].seq_len)
                    .then_some((src, common))
            })
            .or_else(|| mgr.find_best_prefix_slot(prompt))
    }

    fn find_capsule<E: PrefillEngine>(&self, engine: &E, work: &Work) -> Option<L2IndexEntry> {
        if !self.l2_index.is_enabled() || !work.reads_l2() {
            return None;
        }
        self.l2_index.find_longest_prefix(&engine.l2_signature(), work.prompt())
    }

    fn waits_for_prefix<E: PrefillEngine>(&self, engine: &E, i: usize) -> bool {
        let work = &self.pending[i];
        let from_disk = self.l2_index.is_enabled() && work.reads_l2();
        let coming = self
            .jobs
            .iter()
            .filter_map(|j| {
                j.plan.will_publish_prefix_of(j.pos(), j.work.prompt(), work.prompt(), from_disk)
            })
            .max();
        coming.is_some_and(|at| {
            let warm = self.find_fork_src(engine, work).map_or(0, |(_, n)| n);
            let disk = self.find_capsule(engine, work).map_or(0, |e| e.prompt_tokens.len());
            at > warm.max(disk)
        })
    }

    fn pick_slot<E: PrefillEngine>(
        &mut self,
        engine: &E,
        i: usize,
        fork_src: ForkSrc,
        decoding: &[LaneRef<'_>],
    ) -> Option<usize> {
        let busy = self.busy_slots(decoding);
        // The last queued lane of a primed batch takes the primed slot itself (zero-copy) instead of
        // evicting a warm chat prefix. One admitted sibling proves the batch was fully submitted.
        if let Some(bid) = self.pending[i].batch_id() {
            if let Some(&prime) = self.batch_prime_slot.get(bid) {
                let more_queued = self
                    .pending
                    .iter()
                    .enumerate()
                    .any(|(k, w)| k != i && w.batch_id() == Some(bid));
                if fork_src.is_some_and(|(s, _)| s == prime)
                    && self.batch_has_sibling_in_slot(bid, decoding)
                    && !more_queued
                    && !busy.contains(&prime)
                {
                    let bid = bid.to_string();
                    self.batch_prime_slot.remove(&bid);
                    return Some(prime);
                }
            }
        }
        pick_free_slot(
            self.max_slots,
            &busy,
            &self.batch_prime_slot,
            engine.mgr(),
            fork_src.map(|(s, _)| s),
            self.last_prompt_cache_slot,
        )
    }

    /// `Queued -> Prefilling`: restore the warm prefix into `slot` and lay out the chunks.
    fn start<E: PrefillEngine>(
        &mut self,
        engine: &mut E,
        mut work: Work,
        slot: usize,
        fork_src: ForkSrc,
        decoding: &[LaneRef<'_>],
    ) {
        let started = Instant::now();
        let max_context = engine.mgr().max_context;
        let len = work.prompt().len();
        if len >= max_context {
            let what = if matches!(work, Work::Prime { .. }) { "prefix" } else { "prompt" };
            work.end(
                &self.metrics,
                Some(anyhow!(
                    "{what} length ({len} tokens) exceeds context window ({max_context} tokens); shorten the prompt or increase --context"
                )),
            );
            return;
        }
        if let Work::Request(ref mut req) = work {
            req.max_tokens = req.max_tokens.min(max_context - len).max(1);
            self.metrics.prompt_tokens.fetch_add(len as u64, Ordering::Relaxed);
        }
        engine.wait_idle();
        let mut phase = Phase::Queued;
        let admitted = self
            .restore_prefix(engine, &work, slot, fork_src, decoding)
            .and_then(|cached| Ok(phase.apply(Event::Admit { cached, len }).map(|()| cached)?));
        match admitted {
            Ok(cached) => {
                engine.mgr_mut().active[slot] = true;
                let adapters = work.adapters();
                let replay = match &work {
                    Work::Request(req) => engine.replay_trace(req, cached),
                    Work::Prime { .. } => None,
                };
                let plan = self.plan(engine, &work, cached);
                self.jobs.push(PrefillJob { slot, work, phase, plan, cached, adapters, replay, started });
            }
            Err(e) => {
                let _ = engine.reset_slot(slot);
                engine.mgr_mut().active[slot] = false;
                work.end(&self.metrics, Some(e));
            }
        }
    }

    /// Fill `slot` with the longest available prefix: an L2 capsule if it beats RAM, else a zero-copy
    /// fork, else empty state. Returns the number of prompt tokens covered.
    fn restore_prefix<E: PrefillEngine>(
        &mut self,
        engine: &mut E,
        work: &Work,
        slot: usize,
        fork_src: ForkSrc,
        decoding: &[LaneRef<'_>],
    ) -> Result<usize> {
        let prompt_len = work.prompt().len();
        let ram_matched = fork_src.map_or(0, |(_, m)| m);
        let capsule = self
            .find_capsule(engine, work)
            .filter(|e| e.prompt_tokens.len() > ram_matched);
        let covered = capsule.as_ref().map_or(ram_matched, |e| e.prompt_tokens.len());
        let restored = capsule.as_ref().map_or(0, |e| e.prompt_tokens.len());
        let need = (restored.div_ceil(PAGE_TOKENS) + (prompt_len - covered).div_ceil(PAGE_TOKENS))
            * engine.kv_sequences()
            + 4;
        let mut keep = vec![slot];
        keep.extend(fork_src.map(|(src, _)| src));
        self.make_room(engine, decoding, &keep, need);

        if let Some(entry) = capsule {
            match read_capsule_file(&entry.path) {
                Ok((meta, payload)) => {
                    if let Ok(n) = engine.import_l2(slot, &meta, &payload) {
                        self.unpin(slot);
                        self.metrics.l2_hits.fetch_add(1, Ordering::Relaxed);
                        return Ok(n);
                    }
                }
                Err(_) => {
                    // The file was removed behind our back: forget it.
                    self.l2_index.remove_key(&entry.key);
                    self.metrics.l2_files.store(self.l2_index.len(), Ordering::Relaxed);
                }
            }
        }
        if let Some((src, matched)) = fork_src {
            if matched == engine.mgr().trunk_seq[src].seq_len {
                if src == slot {
                    // Same-slot continuation: the warm state is already in place.
                    return Ok(matched);
                }
                let t = Instant::now();
                engine.fork_slot(src, slot)?;
                self.unpin(slot);
                if matches!(work, Work::Request(_)) {
                    *self.metrics.last_fork_ms.lock().unwrap() = t.elapsed().as_secs_f64() * 1000.0;
                    self.metrics.prefix_forks.fetch_add(1, Ordering::Relaxed);
                }
                return Ok(matched);
            }
        }
        engine.reset_slot(slot)?;
        self.unpin(slot);
        Ok(0)
    }

    fn plan<E: PrefillEngine>(&self, engine: &E, work: &Work, cached: usize) -> PrefillPlan {
        let len = work.prompt().len();
        let Work::Request(req) = work else {
            return PrefillPlan::new(cached, len, false, &[]);
        };
        // A pre-closed `[THINK][/THINK]` tail is not part of the next turn's history: checkpoint in
        // front of it so that turn reuses this whole prompt.
        let checkpoint_len = if req.preclosed_think && len >= PAGE_TOKENS + 2 { len - 2 } else { len };
        let want_checkpoint = self.max_slots >= 2
            && req.batch_id.is_none()
            && checkpoint_len >= PAGE_TOKENS
            && checkpoint_len > cached;
        let mut stops = Vec::new();
        if want_checkpoint && checkpoint_len < len {
            stops.push(Stop { at: checkpoint_len, kind: StopKind::PromptCheckpoint, publishes: true });
        }
        if self.l2_index.is_enabled() && req.batch_id.is_none() && work.reads_l2() {
            // System prompt + tools end right before the first `[INST]`.
            if let Some(at) = req.prompt_tokens.iter().position(|&id| id == self.inst_token) {
                if (MIN_L2_TOKENS..=MAX_L2_TOKENS).contains(&at)
                    && at < checkpoint_len
                    && !self.l2_index.has_exact(&engine.l2_signature(), &req.prompt_tokens[..at])
                {
                    stops.push(Stop { at, kind: StopKind::SystemCapsule, publishes: true });
                }
            }
        }
        PrefillPlan::new(cached, len, want_checkpoint && checkpoint_len == len, &stops)
    }

    /// Run one chunk of at most `max_rows` tokens for job `idx`. Returns the request once its prompt
    /// is complete. Failures and hang-ups end only this job.
    pub fn step<E: PrefillEngine>(
        &mut self,
        engine: &mut E,
        idx: usize,
        max_rows: usize,
        decoding: &[LaneRef<'_>],
    ) -> Option<Primed> {
        let t0 = Instant::now();
        let job = &self.jobs[idx];
        let Some(chunk) = job.plan.next_chunk(job.pos(), max_rows) else {
            self.abort(engine, idx, Some(anyhow!("prefill step on a complete prompt")));
            return None;
        };
        let rows = chunk.end - chunk.start;
        // Pages are taken chunk by chunk while others decode, so admission-time room may be gone.
        let need = rows.div_ceil(PAGE_TOKENS) * engine.kv_sequences() + decoding.len() * 4 + 4;
        self.make_room(engine, decoding, &[], need);

        let job = &mut self.jobs[idx];
        let greedy = SampleParams::default();
        let sample = match &job.work {
            Work::Request(req) => &req.sample,
            Work::Prime { .. } => &greedy,
        };
        let t_chunk = Instant::now();
        let ran = engine.run_chunk(ChunkRun {
            slot: job.slot,
            prompt: job.work.prompt(),
            chunk,
            adapters: &job.adapters,
            sample,
            replay: job.replay.as_mut(),
        });
        let chunk_ms = t_chunk.elapsed().as_secs_f64() * 1000.0;
        let ran = ran.and_then(|d| Ok(job.phase.apply(Event::Chunk { to: chunk.end }).map(|()| d)?));

        let primed = match ran {
            Err(e) => {
                self.abort(engine, idx, Some(e));
                None
            }
            // Checked after the last chunk too: an abandoned prompt is never published.
            Ok(_) if self.jobs[idx].work.abandoned() => {
                self.abort(engine, idx, None);
                None
            }
            Ok(done) => {
                self.metrics
                    .mtp_prompt_primed_tokens
                    .fetch_add(done.mtp_primed as u64, Ordering::Relaxed);
                if let Some(stop) = chunk.stop {
                    self.publish(engine, idx, stop, decoding);
                }
                match chunk.stop {
                    Some(Stop { kind: StopKind::PromptEnd, .. }) => self.complete(engine, idx, done.token),
                    _ => None,
                }
            }
        };
        self.policy.on_prefill(idx, rows, chunk_ms, t0.elapsed().as_secs_f64() * 1000.0);
        primed
    }

    /// Make the state at `stop` reusable. Best effort: a full disk or pool only costs a cache entry.
    fn publish<E: PrefillEngine>(
        &mut self,
        engine: &mut E,
        idx: usize,
        stop: Stop,
        decoding: &[LaneRef<'_>],
    ) {
        let job = &self.jobs[idx];
        let slot = job.slot;
        let prefix = &job.work.prompt()[..stop.at];
        engine.mgr_mut().token_history[slot] = prefix.to_vec();
        let Work::Request(req) = &job.work else { return };

        let is_history = stop.publishes || !job.plan.has(StopKind::PromptCheckpoint);
        let persist = match stop.kind {
            StopKind::SystemCapsule => true,
            StopKind::PromptCheckpoint | StopKind::PromptEnd => {
                req.cache_history
                    && is_history
                    && job.adapters.is_empty()
                    && self.l2_index.is_enabled()
                    && (MIN_L2_TOKENS..=MAX_L2_TOKENS).contains(&stop.at)
            }
        };
        if persist {
            let sig = engine.l2_signature();
            if !self.l2_index.has_exact(&sig, prefix) {
                if let Ok((meta, payload)) = engine.export_l2(slot, prefix, &sig) {
                    if self.l2_index.save_capsule(meta, &payload).is_ok() {
                        self.metrics.l2_files.store(self.l2_index.len(), Ordering::Relaxed);
                    }
                }
            }
        }
        if stop.publishes && stop.kind != StopKind::SystemCapsule {
            let target = pick_prompt_cache_slot(
                self.max_slots,
                &self.busy_slots(decoding),
                &self.batch_prime_slot,
                engine.mgr(),
                slot,
                self.last_prompt_cache_slot,
            );
            if let Some(cache_slot) = target {
                if engine.fork_slot(slot, cache_slot).is_ok() {
                    self.last_prompt_cache_slot = Some(cache_slot);
                }
            }
        }
    }

    /// `Prefilling -> Decoding`, or `-> Finished` for a prime.
    fn complete<E: PrefillEngine>(&mut self, engine: &mut E, idx: usize, token: Option<u32>) -> Option<Primed> {
        let slot = self.jobs[idx].slot;
        let wants_state = matches!(&self.jobs[idx].work, Work::Request(r) if r.return_state_vec);
        let state_vec = match wants_state.then(|| engine.prompt_state_vec(slot)).transpose() {
            Ok(v) => v,
            Err(e) => {
                self.abort(engine, idx, Some(e));
                return None;
            }
        };
        let mut job = self.jobs.remove(idx);
        let is_prime = matches!(job.work, Work::Prime { .. });
        let applied = job.phase.apply(if is_prime { Event::Finish } else { Event::FirstToken });
        debug_assert!(applied.is_ok(), "{applied:?}");
        match job.work {
            Work::Prime { batch_id, prompt_tokens, reply } => {
                engine.mgr_mut().active[slot] = false;
                self.batch_prime_slot.insert(batch_id, slot);
                let _ = reply.send(Ok((prompt_tokens.len(), job.cached)));
                None
            }
            Work::Request(req) => {
                self.metrics.cached_tokens.fetch_add(job.cached as u64, Ordering::Relaxed);
                Some(Primed {
                    slot,
                    phase: job.phase,
                    req,
                    cached: job.cached,
                    first_tok: token.unwrap_or(2),
                    replay_trace: job.replay,
                    state_vec,
                    prefill_ms: job.started.elapsed().as_secs_f64() * 1000.0,
                })
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::lifecycle::{InterleaveConfig, Step};
    use anyhow::ensure;
    use tokio::sync::mpsc;

    const INST: u32 = 3;

    /// Slot bookkeeping of the real engine without a GPU.
    struct FakeEngine {
        mgr: SlotPageManager,
        /// Every chunk in execution order: (slot, start, end).
        ran: Vec<(usize, usize, usize)>,
        fail_slot: Option<usize>,
    }

    impl FakeEngine {
        fn new(slots: usize, context: usize, pages: usize) -> Self {
            Self { mgr: SlotPageManager::new(slots, context, pages), ran: Vec::new(), fail_slot: None }
        }
    }

    impl PrefillEngine for FakeEngine {
        fn mgr(&self) -> &SlotPageManager {
            &self.mgr
        }
        fn mgr_mut(&mut self) -> &mut SlotPageManager {
            &mut self.mgr
        }
        fn wait_idle(&mut self) {}
        fn reset_slot(&mut self, slot: usize) -> Result<()> {
            self.mgr.reset_slot(slot);
            Ok(())
        }
        fn fork_slot(&mut self, src: usize, dst: usize) -> Result<()> {
            assert!(!self.mgr.active[dst], "forked over a busy slot");
            self.mgr.fork_slot_pages(src, dst, true).map(|_| ())
        }
        fn kv_sequences(&self) -> usize {
            1
        }
        fn run_chunk(&mut self, run: ChunkRun<'_>) -> Result<ChunkDone> {
            let Chunk { start, end, segment_end, .. } = run.chunk;
            ensure!(self.fail_slot != Some(run.slot), "GPU fault");
            assert!(self.mgr.active[run.slot], "prefilling slot is not marked busy");
            assert_eq!(self.mgr.trunk_seq[run.slot].seq_len, start, "state does not match position");
            self.mgr.prepare_append_trunk_bounded(run.slot, end - start)?;
            self.mgr.trunk_seq[run.slot].seq_len = end;
            self.ran.push((run.slot, start, end));
            Ok(ChunkDone { token: (end == segment_end).then_some(run.prompt[end - 1]), mtp_primed: 0 })
        }
        fn prompt_state_vec(&self, _: usize) -> Result<Vec<f32>> {
            Ok(Vec::new())
        }
        fn replay_trace(&self, _: &ScheduledRequest, _: usize) -> Option<ActiveReplayTrace> {
            None
        }
        fn l2_signature(&self) -> String {
            "fake".into()
        }
        fn export_l2(&mut self, _: usize, _: &[u32], _: &str) -> Result<(L2CapsuleMeta, Vec<u8>)> {
            Err(anyhow!("no disk"))
        }
        fn import_l2(&mut self, _: usize, _: &L2CapsuleMeta, _: &[u8]) -> Result<usize> {
            Err(anyhow!("no disk"))
        }
    }

    /// The fake engine takes no time, so a zero stall budget stands in for a slow one: one smallest
    /// chunk per turn.
    fn slow() -> InterleaveConfig {
        InterleaveConfig { max_stall_ms: 0.0, ..InterleaveConfig::new(1024) }
    }

    fn prefiller(slots: usize, cfg: InterleaveConfig) -> Prefiller {
        Prefiller::new(
            Interleaver::new(cfg),
            L2PrefixIndex::disabled(),
            slots,
            INST,
            Arc::new(SchedulerMetrics::default()),
        )
    }

    fn request(prompt: Vec<u32>, batch: Option<&str>) -> (Work, mpsc::UnboundedReceiver<StreamEvent>) {
        let (tx, rx) = mpsc::unbounded_channel();
        let req = ScheduledRequest {
            req_id: "r".into(),
            batch_id: batch.map(str::to_string),
            prompt_tokens: prompt,
            max_tokens: 8,
            reasoning_budget: None,
            preclosed_think: false,
            allow_tools: false,
            record_dflash: Some(false),
            return_state_vec: false,
            cache_history: false,
            sample: SampleParams::default(),
            stop_strings: Vec::new(),
            adapters: Vec::new(),
            adapter_label: None,
            think_lora_scale: 1.0,
            answer_lora_scale: 1.0,
            draft_hints: Vec::new(),
            tx,
        };
        (Work::Request(req), rx)
    }

    /// Distinct token stream per `seed`.
    fn toks(seed: u32, n: usize) -> Vec<u32> {
        (0..n as u32).map(|i| 1000 * seed + 10 + i % 900).collect()
    }

    /// One pass of the engine loop: clean up, admit, then whatever the policy says. Finished prompts
    /// become `lanes`, which stay busy until the test removes them.
    fn pass(p: &mut Prefiller, e: &mut FakeEngine, lanes: &mut Vec<Primed>) -> Step {
        p.drop_abandoned(e);
        let refs: Vec<LaneRef<'_>> = lanes
            .iter()
            .map(|l| LaneRef { slot: l.slot, batch_id: l.req.batch_id.as_deref() })
            .collect();
        p.admit(e, &refs);
        let views: Vec<JobView> = p.jobs.iter().map(PrefillJob::view).collect();
        let step = p.policy.next(refs.len(), &views);
        match step {
            Step::Prefill { job, max_rows } => {
                let done = p.step(e, job, max_rows, &refs);
                drop(refs);
                lanes.extend(done);
            }
            Step::Decode => p.policy.on_decode(1e9),
            Step::Idle => {}
        }
        step
    }

    fn finish_lane(e: &mut FakeEngine, lanes: &mut Vec<Primed>, i: usize) {
        e.mgr.active[lanes.remove(i).slot] = false;
    }

    #[test]
    fn chunks_match_run_to_completion_when_nothing_else_runs() {
        let (mut p, mut e, mut lanes) =
            (prefiller(4, InterleaveConfig::new(1024)), FakeEngine::new(4, 8192, 600), Vec::new());
        let (w, _rx) = request(toks(1, 2500), None);
        p.pending.push(w);
        while lanes.is_empty() {
            pass(&mut p, &mut e, &mut lanes);
        }
        let s = lanes[0].slot;
        assert_eq!(e.ran, [(s, 0, 1024), (s, 1024, 2048), (s, 2048, 2500)]);
        assert_eq!((lanes[0].phase, lanes[0].cached), (Phase::Decoding, 0));
        assert_eq!(e.mgr.token_history[s], toks(1, 2500));
        // The prompt-end checkpoint sits in an idle slot and serves the next turn.
        let mut next_turn = toks(1, 2500);
        next_turn.extend(toks(2, 100));
        let (w, _rx2) = request(next_turn, None);
        p.pending.push(w);
        while lanes.len() < 2 {
            pass(&mut p, &mut e, &mut lanes);
        }
        assert_eq!(lanes[1].cached, 2500);
    }

    #[test]
    fn a_client_that_leaves_mid_prefill_frees_every_page_and_only_its_own() {
        let (mut p, mut e, mut lanes) =
            (prefiller(4, slow()), FakeEngine::new(4, 8192, 600), Vec::new());
        let (w, _keep) = request(toks(1, 300), None);
        p.pending.push(w);
        pass(&mut p, &mut e, &mut lanes);
        let used = e.mgr.pool.used_pages();
        let (w, rx) = request(toks(2, 6000), None);
        p.pending.push(w);
        for _ in 0..8 {
            pass(&mut p, &mut e, &mut lanes);
        }
        assert_eq!(p.jobs.len(), 1, "still prefilling");
        assert!(e.mgr.pool.used_pages() > used);
        let slot = p.jobs[0].slot;
        drop(rx);
        pass(&mut p, &mut e, &mut lanes);
        assert!(p.is_idle());
        assert_eq!(e.mgr.pool.used_pages(), used);
        assert!(!e.mgr.active[slot] && e.mgr.token_history[slot].is_empty());
        assert!(e.mgr.active[lanes[0].slot], "the decoding lane is untouched");
        assert_eq!(p.metrics.cancelled_requests.load(Ordering::Relaxed), 1);
    }

    #[test]
    fn a_client_that_leaves_during_the_last_chunk_publishes_nothing() {
        let (mut p, mut e) = (prefiller(4, InterleaveConfig::new(1024)), FakeEngine::new(4, 8192, 600));
        let (w, rx) = request(toks(1, 900), None);
        p.pending.push(w);
        p.admit(&mut e, &[]);
        drop(rx);
        assert!(p.step(&mut e, 0, 1024, &[]).is_none());
        assert_eq!(e.mgr.pool.used_pages(), 0);
        assert_eq!(p.last_prompt_cache_slot, None);
    }

    #[test]
    fn short_prompt_passes_a_long_one_and_both_complete() {
        let (mut p, mut e, mut lanes) =
            (prefiller(4, slow()), FakeEngine::new(4, 8192, 600), Vec::new());
        let (long, _a) = request(toks(1, 7000), None);
        p.pending.push(long);
        pass(&mut p, &mut e, &mut lanes);
        let (short, _b) = request(toks(2, 40), None);
        p.pending.push(short);
        while lanes.len() < 2 {
            pass(&mut p, &mut e, &mut lanes);
        }
        let order: Vec<usize> = lanes.iter().map(|l| l.req.prompt_tokens.len()).collect();
        assert_eq!(order, [40, 7000]);
        // With the short one decoding, the long prompt continued in small chunks.
        let slot = lanes[1].slot;
        assert_eq!(e.ran.iter().find(|c| c.0 == slot).unwrap(), &(slot, 0, 1024));
        assert!(e.ran.iter().filter(|c| c.0 == slot).skip(1).all(|c| c.2 - c.1 <= 256));
    }

    #[test]
    fn opt_out_runs_prompts_to_completion_in_arrival_order() {
        let cfg = InterleaveConfig { enabled: false, ..InterleaveConfig::new(1024) };
        let (mut p, mut e, mut lanes) = (prefiller(4, cfg), FakeEngine::new(4, 8192, 600), Vec::new());
        let (a, _a) = request(toks(1, 3000), None);
        let (b, _b) = request(toks(2, 40), None);
        p.pending.extend([a, b]);
        while lanes.len() < 2 {
            let s = pass(&mut p, &mut e, &mut lanes);
            assert!(matches!(s, Step::Prefill { job: 0, max_rows: 1024 }), "{s:?}");
        }
        assert_eq!(lanes[0].req.prompt_tokens.len(), 3000);
    }

    #[test]
    fn next_turn_waits_for_the_prefix_in_flight_but_unrelated_work_does_not() {
        let (mut p, mut e, mut lanes) =
            (prefiller(4, InterleaveConfig::new(1024)), FakeEngine::new(4, 8192, 600), Vec::new());
        let (a, _a) = request(toks(1, 3000), None);
        p.pending.push(a);
        pass(&mut p, &mut e, &mut lanes);
        let mut turn2 = toks(1, 3000);
        turn2.extend(toks(3, 50));
        let (b, _b) = request(turn2, None);
        let (c, _c) = request(toks(4, 100), None);
        p.pending.extend([b, c]);
        pass(&mut p, &mut e, &mut lanes);
        assert_eq!(p.pending.len(), 1, "the unrelated prompt was admitted past the waiting one");
        while lanes.len() < 3 {
            pass(&mut p, &mut e, &mut lanes);
        }
        let turn2 = lanes.iter().find(|l| l.req.prompt_tokens.len() == 3050).unwrap();
        assert_eq!(turn2.cached, 3000, "waiting saved the whole shared prefix");
    }

    #[test]
    fn a_waiting_request_is_released_when_the_prefix_owner_dies() {
        let (mut p, mut e, mut lanes) =
            (prefiller(4, InterleaveConfig::new(1024)), FakeEngine::new(4, 8192, 600), Vec::new());
        let (a, a_rx) = request(toks(1, 3000), None);
        p.pending.push(a);
        pass(&mut p, &mut e, &mut lanes);
        let mut turn2 = toks(1, 3000);
        turn2.push(9);
        let (b, _b) = request(turn2, None);
        p.pending.push(b);
        pass(&mut p, &mut e, &mut lanes);
        assert_eq!((p.pending.len(), p.jobs.len()), (1, 1));
        drop(a_rx);
        while lanes.is_empty() {
            pass(&mut p, &mut e, &mut lanes);
        }
        assert_eq!((lanes[0].req.prompt_tokens.len(), lanes[0].cached), (3001, 0));
    }

    #[test]
    fn engine_fault_ends_one_prompt_and_reports_it() {
        let (mut p, mut e, mut lanes) =
            (prefiller(4, InterleaveConfig::new(1024)), FakeEngine::new(4, 8192, 600), Vec::new());
        let (a, mut a_rx) = request(toks(1, 3000), None);
        let (b, _b) = request(toks(2, 3000), None);
        p.pending.extend([a, b]);
        pass(&mut p, &mut e, &mut lanes);
        e.fail_slot = Some(p.jobs[0].slot);
        while lanes.is_empty() {
            pass(&mut p, &mut e, &mut lanes);
        }
        assert!(matches!(a_rx.try_recv(), Ok(StreamEvent::Error(m)) if m.contains("GPU fault")));
        assert_eq!(lanes[0].req.prompt_tokens, toks(2, 3000));
        assert!(p.is_idle());
    }

    #[test]
    fn two_long_prompts_and_warm_slots_share_a_tight_pool_without_failing() {
        // 4 slots x 64 pages. Two idle warm slots hold half of it when two near-limit prompts land.
        let (mut p, mut e, mut lanes) =
            (prefiller(4, InterleaveConfig::new(1024)), FakeEngine::new(4, 4096, 4 * 64 + 8), Vec::new());
        for seed in [1, 2] {
            let (w, _rx) = request(toks(seed, 4000), Some("warm"));
            p.pending.push(w);
            while lanes.is_empty() {
                pass(&mut p, &mut e, &mut lanes);
            }
            finish_lane(&mut e, &mut lanes, 0);
        }
        let (a, _a) = request(toks(5, 4000), None);
        let (b, _b) = request(toks(6, 4000), None);
        p.pending.extend([a, b]);
        while lanes.len() < 2 {
            assert_ne!(pass(&mut p, &mut e, &mut lanes), Step::Idle, "a prompt was lost");
        }
        for l in &lanes {
            assert_eq!(e.mgr.trunk_seq[l.slot].seq_len, 4000);
            assert_eq!(e.mgr.token_history[l.slot], l.req.prompt_tokens);
        }
    }

    #[test]
    fn primed_batch_interleaves_and_its_lanes_fork_the_prefix() {
        let (mut p, mut e, mut lanes) =
            (prefiller(4, slow()), FakeEngine::new(4, 8192, 600), Vec::new());
        let (w, _keep) = request(toks(9, 70), None);
        p.pending.push(w);
        pass(&mut p, &mut e, &mut lanes);
        let (reply, mut primed) = oneshot::channel();
        p.pending.push(Work::Prime { batch_id: "b".into(), prompt_tokens: toks(1, 2000), reply });
        let mut decoded = 0;
        let mut guard = 0;
        while primed.try_recv().map_or(true, |r| r.unwrap() != (2000, 0)) {
            decoded += usize::from(pass(&mut p, &mut e, &mut lanes) == Step::Decode);
            guard += 1;
            assert!(guard < 100);
        }
        assert!(decoded > 2, "the active stream kept decoding during the prime");
        let prime = p.batch_prime_slot["b"];
        assert!(!e.mgr.active[prime]);
        let mut rxs = Vec::new();
        for i in 0..3 {
            let mut t = toks(1, 2000);
            t.extend(toks(20 + i, 30));
            let (w, rx) = request(t, Some("b"));
            p.pending.push(w);
            rxs.push(rx);
        }
        while lanes.len() < 4 {
            pass(&mut p, &mut e, &mut lanes);
        }
        assert!(lanes[1..].iter().all(|l| l.cached == 2000), "every lane forked the primed prefix");
        assert!(lanes.iter().any(|l| l.slot == prime), "the last lane reused the primed slot in place");
    }

    #[test]
    fn oversized_prompt_is_rejected_before_it_takes_a_slot() {
        let (mut p, mut e) = (prefiller(2, InterleaveConfig::new(1024)), FakeEngine::new(2, 1024, 64));
        let (w, mut rx) = request(toks(1, 1024), None);
        p.pending.push(w);
        p.admit(&mut e, &[]);
        assert!(p.is_idle());
        assert!(matches!(rx.try_recv(), Ok(StreamEvent::Error(m)) if m.contains("exceeds context window")));
        assert!(e.mgr.active.iter().all(|a| !a));
    }

    #[tokio::test]
    async fn dropping_the_chat_body_stops_before_the_next_chunk() {
        let (mut p, mut e, mut lanes) =
            (prefiller(4, InterleaveConfig::new(1024)), FakeEngine::new(4, 65_536, 2000), Vec::new());
        let (w, rx) = request(toks(1, 32 * 1024), None);
        let body = para_core::sse::chat_sse_response("id".into(), "model".into(), 0, rx);
        p.pending.push(w);
        pass(&mut p, &mut e, &mut lanes);
        drop(body); // Client leaves before the first token.
        pass(&mut p, &mut e, &mut lanes);
        assert_eq!(e.ran.len(), 1);
        assert!(p.is_idle());
    }
}
