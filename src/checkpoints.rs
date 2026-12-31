//! RAM prefix checkpoints, kept apart from the serving slots.
//!
//! The 32 GDP layers are recurrent, so a prompt can only be resumed at a position whose state was
//! saved. A [`Trail`] holds the saved positions ("rewind points") of one prompt, one refcounted KV
//! page list and one copy of the DFlash2 ring. A later prompt resumes at the last point inside the
//! prefix it shares, so an identical repeat, an edited tail and interleaved chats all skip most of
//! their prefill.
//!
//! Life of a trail: [`TrailRecorder`] (collecting points while a prompt prefills) -> `publish`
//! (consumes the recorder; the trail becomes visible to lookups) -> evicted (pages released).
//! A dropped recorder publishes nothing.
//!
//! [`MemoryGate`] empties the store when memory is short or a copy fails. Whatever goes wrong here,
//! the caller falls back to one checkpoint in an idle slot, or to a cold prefill.
//!
//! The store itself is pure CPU bookkeeping, generic over its GPU payloads, so every rule here is
//! tested without Metal. The Metal half is the `impl ChonkEngine` block at the end.

use std::collections::HashSet;
use std::rc::Rc;
use std::time::{Duration, Instant};

use anyhow::{anyhow, ensure, Result};
use objc2_metal::{MTLCommandBuffer, MTLCommandBufferStatus};
use serde::Serialize;

use crate::dflash2::DFlash2Drafter;
use crate::faults;
use crate::metal::{Buffer, MetalContext};
use crate::model::{prefill_chunk_size, sample_from_logits, ChonkEngine, SampleParams};
use crate::state::{
    GpuStatePool, PageCopyOp, PagePoolAllocator, PagedSequence, SlotPageManager, PAGE_TOKENS,
};

/// Distance from the prompt end to the first thinned rewind point; each next one doubles it.
const POINT_SPACING: usize = 1024;
/// Trails shorter than this are cheap to rebuild, so a burst of them may not flush long ones.
const SMALL_TRAIL_TOKENS: usize = 1024;
const MAX_SMALL_TRAILS: usize = 8;
const DEFAULT_BUDGET_MB: usize = 2048;
/// Below this the store cannot hold one long prompt; the single-slot checkpoint is used instead.
const MIN_BUDGET_BYTES: usize = 192 << 20;
/// How long memory must stay fine before the store fills again.
const COOL_DOWN: Duration = Duration::from_secs(30);

/// Whether the store may hold memory.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum MemoryGate {
    /// Never holds anything: no budget, or a KV layout this module cannot copy. Final.
    #[default]
    Off,
    Open,
    /// Emptied because memory was short. Opens again after [`COOL_DOWN`] without a shortage.
    Shut { calm_since: Option<Instant> },
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum MemoryEvent {
    /// A look at the system's memory pressure.
    Reading { now: Instant, short: bool },
    /// A save or restore could not allocate or copy.
    CopyFailed,
    TurnOff,
}

impl MemoryGate {
    pub fn next(self, event: MemoryEvent) -> Self {
        use MemoryEvent::*;
        match (self, event) {
            (Self::Off, _) | (_, TurnOff) => Self::Off,
            (_, CopyFailed) | (_, Reading { short: true, .. }) => Self::Shut { calm_since: None },
            (Self::Open, Reading { .. }) => Self::Open,
            (Self::Shut { calm_since: None }, Reading { now, .. }) => Self::Shut { calm_since: Some(now) },
            (Self::Shut { calm_since: Some(t) }, Reading { now, .. }) if now.saturating_duration_since(t) >= COOL_DOWN => Self::Open,
            (Self::Shut { .. }, Reading { .. }) => self,
        }
    }

    fn name(self) -> &'static str {
        match self {
            Self::Off => "off",
            Self::Open => "open",
            Self::Shut { .. } => "shut",
        }
    }
}

/// macOS reports 1 = normal, 2 = warning, 4 = critical. An unreadable level counts as pressure.
pub fn under_memory_pressure() -> bool {
    if faults::on("pressure") {
        return true;
    }
    let mut level: libc::c_int = 0;
    let mut size = std::mem::size_of::<libc::c_int>();
    let rc = unsafe {
        libc::sysctlbyname(
            c"kern.memorystatus_vm_pressure_level".as_ptr(),
            (&raw mut level).cast(),
            &mut size,
            std::ptr::null_mut(),
            0,
        )
    };
    rc != 0 || level > 1
}

/// Which weights produced a slot's state. Adapters change hidden states, hence GDP state and KV,
/// so state is reusable only by a prefill that would run under the same effective adapters.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub enum PrefixKey {
    #[default]
    Base,
    /// `epoch` counts adapter reloads: the same id may hold different weights afterwards.
    Adapters { epoch: u64, blend: Vec<(usize, u32)> },
    /// Tokens evaluated under different adapters. Never reusable.
    Mixed,
}

impl PrefixKey {
    /// `adapters` must already be phase scaled (`scale_adapters`).
    pub fn new(epoch: u64, adapters: &[(usize, f32)]) -> Self {
        if adapters.is_empty() {
            return Self::Base;
        }
        Self::Adapters {
            epoch,
            blend: adapters.iter().map(|&(id, w)| (id, w.to_bits())).collect(),
        }
    }

    pub fn serves(&self, wanted: &Self) -> bool {
        *self != Self::Mixed && self == wanted
    }

    /// Key after more tokens are evaluated under `next`.
    pub fn then(&self, next: &Self) -> Self {
        if self.serves(next) {
            self.clone()
        } else {
            Self::Mixed
        }
    }
}

/// GPU memory held by a payload.
pub trait Weighed {
    fn bytes(&self) -> usize;
}

/// DFlash2 ring rows saved at a trail's end.
pub trait RingRows: Weighed {
    /// Oldest token position still usable after rewinding the ring to `len`.
    fn usable_from(&self, len: usize) -> usize;
}

/// Output of the last prompt token, so a full match needs no forward pass at all.
pub struct PromptExit {
    pub greedy: u32,
    pub logits: Vec<f32>,
}

impl PromptExit {
    pub fn first_token(&self, sample: &SampleParams, prompt_len: usize) -> u32 {
        if sample.is_greedy() {
            return self.greedy;
        }
        let mut rng = first_token_seed(prompt_len);
        sample_from_logits(&self.logits, sample, &[], &mut rng)
    }
}

/// Seed of the first sampled token. Shared with cold prefill so a repeat samples the same token.
pub fn first_token_seed(prompt_len: usize) -> u64 {
    0x9E37_79B9_7F4A_7C15u64 ^ (prompt_len as u64)
}

pub struct RewindPoint<S> {
    pub len: usize,
    pub mtp_len: usize,
    pub snap: Rc<S>,
    pub exit: Option<Rc<PromptExit>>,
}

impl<S> Clone for RewindPoint<S> {
    fn clone(&self) -> Self {
        Self {
            len: self.len,
            mtp_len: self.mtp_len,
            snap: self.snap.clone(),
            exit: self.exit.clone(),
        }
    }
}

/// A usable rewind point: resume `trail` after `len` tokens.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Hit {
    pub trail: u64,
    pub len: usize,
}

pub struct Trail<S, R> {
    id: u64,
    key: PrefixKey,
    tokens: Vec<u32>,
    trunk: PagedSequence,
    mtp: PagedSequence,
    /// Ascending by `len`; the last point is the end of `tokens`.
    points: Vec<RewindPoint<S>>,
    ring: Option<R>,
    last_used: u64,
}

/// Prefix lengths worth keeping a point near: just before the end, then 1K, 2K, 4K... back.
/// An edit `d` tokens from the end therefore re-evaluates at most about `2d + 2K` tokens.
fn point_targets(total: usize) -> impl Iterator<Item = usize> {
    std::iter::once(total.saturating_sub(1)).chain(
        std::iter::successors(Some(POINT_SPACING), |d| d.checked_mul(2))
            .map_while(move |d| total.checked_sub(d)),
    )
}

/// Collects rewind points while one prompt prefills.
pub struct TrailRecorder<S> {
    key: PrefixKey,
    total: usize,
    step: usize,
    parent: Option<Hit>,
    inherited: usize,
    points: Vec<RewindPoint<S>>,
}

impl<S: Weighed> TrailRecorder<S> {
    /// `step` is the prefill chunk: points can only be taken at chunk ends.
    fn wants(&self, pos: usize) -> bool {
        pos >= PAGE_TOKENS
            && self.points.last().is_none_or(|p| p.len < pos)
            && point_targets(self.total).any(|t| pos <= t && t < pos + self.step)
    }

    fn push(&mut self, point: RewindPoint<S>) -> Result<()> {
        let last = self.points.last().map_or(0, |p| p.len);
        ensure!(point.len > last, "rewind point {} is not past {last}", point.len);
        self.points.push(point);
        Ok(())
    }

    /// Bytes captured by this recorder that the store does not count yet.
    fn private_bytes(&self) -> usize {
        self.points[self.inherited..].iter().map(|p| p.snap.bytes()).sum()
    }
}

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Serialize)]
pub struct CheckpointStats {
    pub budget_bytes: usize,
    pub bytes: usize,
    pub trails: usize,
    pub points: usize,
    pub hits: u64,
    pub full_hits: u64,
    pub reused_tokens: u64,
    pub evicted: u64,
    /// `open`, `shut` (memory was short) or `off`.
    pub gate: &'static str,
    /// Times the store was emptied because memory was short.
    pub memory_drops: u64,
    /// Saves and restores that failed and fell back.
    pub failures: u64,
}

pub struct CheckpointStore<S, R> {
    budget: usize,
    gate: MemoryGate,
    memory_short: fn() -> bool,
    trails: Vec<Trail<S, R>>,
    clock: u64,
    next_id: u64,
    stats: CheckpointStats,
}

impl<S: Weighed, R: RingRows> CheckpointStore<S, R> {
    /// A zero budget disables the store.
    pub fn new(budget: usize, memory_short: fn() -> bool) -> Self {
        Self {
            budget,
            gate: if budget > 0 { MemoryGate::Open } else { MemoryGate::Off },
            memory_short,
            trails: Vec::new(),
            clock: 0,
            next_id: 1,
            stats: CheckpointStats::default(),
        }
    }

    pub fn enabled(&self) -> bool {
        self.gate != MemoryGate::Off
    }

    fn is_open(&self) -> bool {
        self.gate == MemoryGate::Open
    }

    /// Look at the system's memory pressure and empty the store if memory is short.
    /// Returns whether the store may be used.
    pub fn check_memory(&mut self, pool: &mut PagePoolAllocator) -> bool {
        if self.enabled() {
            let short = (self.memory_short)();
            let ahead = Duration::from_secs(faults::value("clock_ahead").unwrap_or(0) as u64);
            self.step(MemoryEvent::Reading { now: Instant::now() + ahead, short }, "macOS reports memory pressure", pool);
        }
        self.is_open()
    }

    /// A save or restore failed. The caller falls back, and an empty store cannot fail again.
    fn note_failure(&mut self, event: MemoryEvent, why: &str, pool: &mut PagePoolAllocator) {
        self.stats.failures += 1;
        self.step(event, why, pool);
    }

    fn step(&mut self, event: MemoryEvent, why: &str, pool: &mut PagePoolAllocator) {
        let was = self.gate;
        self.gate = was.next(event);
        if was.name() == self.gate.name() {
            return;
        }
        let mb = self.bytes() >> 20;
        let dropped = if self.is_open() { 0 } else { self.clear(pool) };
        match self.gate {
            MemoryGate::Open => eprintln!("[chonkmetal-prefix] memory is fine again, saving prompts"),
            MemoryGate::Shut { .. } => {
                self.stats.memory_drops += 1;
                eprintln!("[chonkmetal-prefix] {why}: dropped {dropped} saved prompts ({mb} MB)");
            }
            MemoryGate::Off => eprintln!("[chonkmetal-prefix] {why}: store turned off, {dropped} saved prompts dropped"),
        }
    }

    pub fn stats(&self) -> CheckpointStats {
        CheckpointStats {
            budget_bytes: self.budget,
            bytes: self.bytes(),
            trails: self.trails.len(),
            points: self.trails.iter().map(|t| t.points.len()).sum(),
            gate: self.gate.name(),
            ..self.stats
        }
    }

    /// Unique payload bytes. Trails that branch from one another share points.
    fn bytes(&self) -> usize {
        let mut seen = HashSet::new();
        let mut total = 0;
        for t in &self.trails {
            total += t.ring.as_ref().map_or(0, R::bytes);
            for p in &t.points {
                if seen.insert(Rc::as_ptr(&p.snap).cast::<u8>()) {
                    total += p.snap.bytes();
                }
                if let Some(e) = &p.exit {
                    if seen.insert(Rc::as_ptr(e).cast::<u8>()) {
                        total += e.logits.len() * 4;
                    }
                }
            }
        }
        total
    }

    fn trail(&self, id: u64) -> Option<&Trail<S, R>> {
        self.trails.iter().find(|t| t.id == id)
    }

    /// Longest rewind point usable for `prompt` under `key`, at least `min_len` long.
    /// A point at the very end of `prompt` counts only if its output was saved or `need_exit` is off.
    pub fn find(&self, prompt: &[u32], key: &PrefixKey, min_len: usize, need_exit: bool) -> Option<Hit> {
        let resume_limit = faults::value("resume_at_most").unwrap_or(usize::MAX);
        let mut best: Option<(Hit, u64)> = None;
        for t in self.trails.iter().filter(|t| t.key.serves(key)) {
            let common = common_prefix(&t.tokens, prompt);
            let point = t.points.iter().rev().find(|p| {
                p.len <= common && p.len <= resume_limit && (p.len < prompt.len() || !need_exit || p.exit.is_some())
            });
            if let Some(p) = point.filter(|p| p.len >= min_len.max(1)) {
                if best.is_none_or(|(b, used)| (p.len, t.last_used) > (b.len, used)) {
                    best = Some((Hit { trail: t.id, len: p.len }, t.last_used));
                }
            }
        }
        best.map(|(h, _)| h)
    }

    /// Ring rows for position `q` depend only on tokens up to `q`, so any trail sharing the first
    /// `len` tokens can supply them. Picks the one reaching furthest back.
    fn best_ring(&self, prompt: &[u32], key: &PrefixKey, len: usize) -> Option<&R> {
        self.trails
            .iter()
            .filter(|t| t.key.serves(key) && t.tokens.len() >= len && t.tokens[..len] == prompt[..len])
            .filter_map(|t| t.ring.as_ref())
            .filter(|r| r.usable_from(len) < len)
            .min_by_key(|r| r.usable_from(len))
    }

    fn recorder(&self, key: &PrefixKey, total: usize, step: usize, parent: Option<Hit>) -> TrailRecorder<S> {
        let points: Vec<_> = parent
            .and_then(|h| self.trail(h.trail).map(|t| (h, t)))
            .map(|(h, t)| t.points.iter().filter(|p| p.len <= h.len).cloned().collect())
            .unwrap_or_default();
        TrailRecorder {
            key: key.clone(),
            total,
            step,
            parent,
            inherited: points.len(),
            points,
        }
    }

    fn note_hit(&mut self, hit: Hit, prompt_len: usize) {
        self.clock += 1;
        if let Some(t) = self.trails.iter_mut().find(|t| t.id == hit.trail) {
            t.last_used = self.clock;
        }
        self.stats.hits += 1;
        self.stats.full_hits += u64::from(hit.len == prompt_len);
        self.stats.reused_tokens += hit.len as u64;
    }

    /// Turn a finished recorder into a visible trail. `tokens`, both sequences and the last point
    /// must end at the same position. The sequences' page references move into the store.
    fn publish(
        &mut self,
        rec: TrailRecorder<S>,
        tokens: Vec<u32>,
        trunk: PagedSequence,
        mtp: PagedSequence,
        ring: Option<R>,
        pool: &mut PagePoolAllocator,
    ) -> u64 {
        debug_assert_eq!(rec.points.last().map(|p| p.len), Some(tokens.len()));
        debug_assert_eq!(trunk.seq_len, tokens.len());
        // Replace an identical prompt, and the trail this one extends to its very end: every one of
        // its points was inherited, so keeping it would only duplicate the ring.
        let parent = rec.parent;
        self.remove_where(pool, |t| {
            t.key == rec.key
                && (t.tokens == tokens
                    || parent.is_some_and(|h| h.trail == t.id && h.len == t.tokens.len()))
        });
        let mut points = rec.points;
        let keep: HashSet<usize> = point_targets(tokens.len())
            .filter_map(|target| points.iter().rev().map(|p| p.len).find(|&l| l <= target))
            .chain([tokens.len()])
            .collect();
        points.retain(|p| keep.contains(&p.len));

        self.clock += 1;
        let id = self.next_id;
        self.next_id += 1;
        self.trails.push(Trail {
            id,
            key: rec.key,
            tokens,
            trunk,
            mtp,
            points,
            ring,
            last_used: self.clock,
        });
        while self.trails.iter().filter(|t| t.tokens.len() < SMALL_TRAIL_TOKENS).count() > MAX_SMALL_TRAILS {
            self.evict_lru(Some(id), pool, |t| t.tokens.len() < SMALL_TRAIL_TOKENS);
        }
        self.make_room(0, Some(id), pool);
        id
    }

    /// Evict least recently used trails until `incoming` more bytes fit the budget.
    fn make_room(&mut self, incoming: usize, keep: Option<u64>, pool: &mut PagePoolAllocator) -> bool {
        if incoming > self.budget || !self.is_open() {
            return false;
        }
        while self.bytes() + incoming > self.budget {
            if !self.evict_lru(keep, pool, |_| true) {
                return false;
            }
        }
        true
    }

    /// Evict the least recently used trail that alone (with other trails) holds some KV page.
    /// Trails whose pages all belong to live slots too are left alone: dropping them frees nothing.
    fn evict_for_pages(&mut self, keep: Option<u64>, pool: &mut PagePoolAllocator) -> bool {
        let mut held = vec![0u32; pool.max_pages];
        for t in &self.trails {
            for &p in t.trunk.pages.iter().chain(&t.mtp.pages) {
                held[p as usize] += 1;
            }
        }
        let frees: HashSet<u64> = self
            .trails
            .iter()
            .filter(|t| {
                let mut pages = t.trunk.pages.iter().chain(&t.mtp.pages);
                pages.any(|&p| pool.refcount(p) == held[p as usize])
            })
            .map(|t| t.id)
            .collect();
        self.evict_lru(keep, pool, |t| frees.contains(&t.id))
    }

    fn evict_lru(
        &mut self,
        keep: Option<u64>,
        pool: &mut PagePoolAllocator,
        eligible: impl Fn(&Trail<S, R>) -> bool,
    ) -> bool {
        let victim = self
            .trails
            .iter()
            .filter(|t| Some(t.id) != keep && eligible(t))
            .min_by_key(|t| t.last_used)
            .map(|t| t.id);
        let Some(id) = victim else {
            return false;
        };
        self.stats.evicted += 1;
        self.remove_where(pool, |t| t.id == id);
        true
    }

    fn remove_where(&mut self, pool: &mut PagePoolAllocator, gone: impl Fn(&Trail<S, R>) -> bool) -> usize {
        let before = self.trails.len();
        self.trails.retain_mut(|t| {
            let drop_it = gone(t);
            if drop_it {
                t.trunk.clear(pool);
                t.mtp.clear(pool);
            }
            !drop_it
        });
        before - self.trails.len()
    }

    pub fn clear(&mut self, pool: &mut PagePoolAllocator) -> usize {
        self.remove_where(pool, |_| true)
    }

    /// Adapter files were reloaded: everything built with an adapter is stale.
    pub fn drop_adapter_trails(&mut self, pool: &mut PagePoolAllocator) -> usize {
        self.remove_where(pool, |t| t.key != PrefixKey::Base)
    }
}

/// What [`reclaim_step`] gave up.
#[derive(Debug, PartialEq, Eq)]
pub enum Reclaimed {
    /// The caller must reset this idle slot.
    Slot(usize),
    /// A trail was dropped.
    Trail,
    Nothing,
}

/// One step towards more free KV pages: idle slots first (their prompts are in the store too), then
/// the oldest trail that frees a page, then idle slots pinned by a live fork batch.
pub fn reclaim_step<S: Weighed, R: RingRows>(
    mgr: &mut SlotPageManager,
    store: &mut CheckpointStore<S, R>,
    active: &[usize],
    pinned: &[usize],
    keep_slots: &[usize],
    keep_trail: Option<u64>,
) -> Reclaimed {
    match mgr.pick_eviction_victim(active, pinned, keep_slots) {
        Some(slot) if !pinned.contains(&slot) => Reclaimed::Slot(slot),
        _ if store.evict_for_pages(keep_trail, &mut mgr.pool) => Reclaimed::Trail,
        Some(slot) => Reclaimed::Slot(slot),
        None => Reclaimed::Nothing,
    }
}

fn common_prefix(a: &[u32], b: &[u32]) -> usize {
    a.iter().zip(b).take_while(|(x, y)| x == y).count()
}

/// Fork the first `len` tokens of `src` into `dst`: full pages are shared, a partial tail is copied.
/// A sequence without the pages for its tokens is an error, never a shorter copy.
fn fork_at(
    src: &PagedSequence,
    len: usize,
    dst: &mut PagedSequence,
    pool: &mut PagePoolAllocator,
) -> Result<Option<PageCopyOp>> {
    ensure!(len <= src.seq_len, "cannot fork {len} of {} tokens", src.seq_len);
    let need = len.div_ceil(PAGE_TOKENS);
    ensure!(src.pages.len() >= need, "{len} tokens need {need} KV pages, the sequence has {}", src.pages.len());
    let view = PagedSequence {
        pages: src.pages[..need].to_vec(),
        seq_len: len,
        limit: None,
    };
    view.fork_into(dst, pool, true)
}

/// Fork the MTP sequence: when `in_trunk_pages` is set, MTP entries share the trunk's pages
/// so the MTP sequence owns no pages of its own (only `seq_len` is tracked).
fn fork_mtp_at(
    src: &PagedSequence,
    len: usize,
    dst: &mut PagedSequence,
    pool: &mut PagePoolAllocator,
    in_trunk_pages: bool,
) -> Result<Option<PageCopyOp>> {
    if !in_trunk_pages {
        return fork_at(src, len, dst, pool);
    }
    ensure!(
        src.pages.is_empty(),
        "the MTP layer shares trunk pages but owns {}",
        src.pages.len()
    );
    ensure!(len <= src.seq_len, "cannot fork {len} of {} MTP entries", src.seq_len);
    dst.clear(pool);
    dst.seq_len = len;
    Ok(None)
}

/// Whether `slot` owns a page for every token of both its sequences, which is all [`fork_at`] can copy.
fn owns_its_pages(mgr: &SlotPageManager, slot: usize) -> bool {
    let trunk = &mgr.trunk_seq[slot];
    let mtp = &mgr.mtp_seq[slot];
    let trunk_ok = trunk.pages.len() >= trunk.seq_len.div_ceil(PAGE_TOKENS);
    let mtp_ok = if mgr.mtp_in_trunk_pages {
        mtp.pages.is_empty()
    } else {
        mtp.pages.len() >= mtp.seq_len.div_ceil(PAGE_TOKENS)
    };
    trunk_ok && mtp_ok
}

type PagePlan = [Option<PageCopyOp>; 2];

/// Page half of a save: both sequences of `slot`, plus the page copies to run. Takes nothing on error.
fn save_pages(mgr: &mut SlotPageManager, slot: usize) -> Result<(PagedSequence, PagedSequence, PagePlan)> {
    let (mut trunk, mut mtp) = (PagedSequence::default(), PagedSequence::default());
    let a = fork_at(&mgr.trunk_seq[slot], mgr.trunk_seq[slot].seq_len, &mut trunk, &mut mgr.pool)?;
    match fork_mtp_at(
        &mgr.mtp_seq[slot],
        mgr.mtp_seq[slot].seq_len,
        &mut mtp,
        &mut mgr.pool,
        mgr.mtp_in_trunk_pages,
    ) {
        Ok(b) => Ok((trunk, mtp, [a, b])),
        Err(e) => {
            trunk.clear(&mut mgr.pool);
            Err(e)
        }
    }
}

/// Page half of a restore into `slot`, which is emptied first and left empty on error.
fn load_pages<S, R>(mgr: &mut SlotPageManager, slot: usize, trail: &Trail<S, R>, point: &RewindPoint<S>) -> Result<PagePlan> {
    mgr.reset_slot(slot);
    let in_trunk = mgr.mtp_in_trunk_pages;
    let plan = fork_at(&trail.trunk, point.len, &mut mgr.trunk_seq[slot], &mut mgr.pool).and_then(|a| {
        let b = fork_mtp_at(&trail.mtp, point.mtp_len, &mut mgr.mtp_seq[slot], &mut mgr.pool, in_trunk)?;
        Ok([a, b])
    });
    if plan.is_err() {
        mgr.reset_slot(slot);
    }
    plan
}

/// Where absolute positions `lo..hi` live in a ring of `ring` rows: `(ring_row, rows after lo, count)`.
fn ring_spans(lo: usize, hi: usize, ring: usize) -> Vec<(usize, usize, usize)> {
    let mut out = Vec::with_capacity(2);
    let mut pos = lo;
    while pos < hi {
        let row = pos % ring;
        let count = (ring - row).min(hi - pos);
        out.push((row, pos - lo, count));
        pos += count;
    }
    out
}

// ---------------------------------------------------------------------------------------------
// Metal half
// ---------------------------------------------------------------------------------------------

type Copy<'a> = (&'a Buffer, usize, &'a Buffer, usize, usize);

/// One slot's recurrent state (all GDP layers) plus its last hidden row, in one private buffer.
pub struct GpuSnap {
    buf: Buffer,
    bytes: usize,
}

impl Weighed for GpuSnap {
    fn bytes(&self) -> usize {
        self.bytes
    }
}

/// DFlash2 K/V rows for the newest positions before `end`, stored unwrapped, layer after layer.
pub struct GpuRing {
    buf: Buffer,
    bytes: usize,
    from: usize,
    end: usize,
    rows: Vec<usize>,
    /// Drafting overwrites the oldest rows of a ring; only this many before `end` are certain.
    intact: usize,
}

impl Weighed for GpuRing {
    fn bytes(&self) -> usize {
        self.bytes
    }
}

impl RingRows for GpuRing {
    fn usable_from(&self, len: usize) -> usize {
        if len >= self.end {
            self.from
        } else {
            self.from.max(self.end.saturating_sub(self.intact)).min(len)
        }
    }
}

pub type GpuCheckpoints = CheckpointStore<GpuSnap, GpuRing>;
pub type GpuTrailRecorder = TrailRecorder<GpuSnap>;

impl GpuStatePool {
    fn snap_bytes(&self) -> usize {
        self.gdp_conv_states.len() * (self.conv_slot_bytes + self.ssm_slot_bytes)
            + self.config.hidden_size * 2
    }

    /// Copies between `slot`'s live state and a snapshot buffer (`save` picks the direction).
    fn snap_copies<'a>(&'a self, slot: usize, buf: &'a Buffer, save: bool) -> Vec<Copy<'a>> {
        let mut out = Vec::with_capacity(self.gdp_conv_states.len() * 2 + 8);
        let mut off = 0;
        let mut add = |live: &'a Buffer, len: usize| {
            out.push(if save {
                (live, slot * len, buf, off, len)
            } else {
                (buf, off, live, slot * len, len)
            });
            off += len;
        };
        for (conv, ssm) in self.gdp_conv_states.iter().zip(&self.gdp_ssm_states) {
            add(conv, self.conv_slot_bytes);
            add(ssm, self.ssm_slot_bytes);
        }
        add(&self.mtp_last_hidden, self.config.hidden_size * 2);
        out
    }

    fn page_copies(&self, op: &PageCopyOp) -> [Copy<'_>; 3] {
        let (s, d) = (op.src_page as usize, op.dst_page as usize);
        let (kv, ix) = (self.kv_page_bytes, self.idx_page_bytes);
        [
            (&self.k_pool, s * kv, &self.k_pool, d * kv, kv),
            (&self.v_pool, s * kv, &self.v_pool, d * kv, kv),
            (&self.idx_pool, s * ix, &self.idx_pool, d * ix, ix),
        ]
    }
}

impl DFlash2Drafter {
    /// Copies between `slot`'s rings and a [`GpuRing`], for positions `lo..hi`.
    fn ring_copies<'a>(&'a self, slot: usize, saved: &'a GpuRing, lo: usize, hi: usize, save: bool) -> Vec<Copy<'a>> {
        let row = self.config.kv_width() * 2;
        let cache = &self.slot_caches[slot];
        let mut out = Vec::with_capacity(self.config.num_layers * 4);
        let mut base = 0;
        for (l, &rows) in saved.rows.iter().enumerate() {
            let first = saved.end - rows;
            let lo = lo.max(first);
            for live in [&cache.k_rings[l], &cache.v_rings[l]] {
                for (at, after, n) in ring_spans(lo, hi, self.config.layer_ring(l)) {
                    let stored = base + (lo - first + after) * row;
                    out.push(if save {
                        (live, at * row, &saved.buf, stored, n * row)
                    } else {
                        (&saved.buf, stored, live, at * row, n * row)
                    });
                }
                base += rows * row;
            }
        }
        out
    }

    fn alloc_ring(&self, ctx: &MetalContext, slot: usize) -> Result<Option<GpuRing>> {
        let (from, end) = (self.slot_caches[slot].from, self.slot_caches[slot].end);
        if from >= end {
            return Ok(None);
        }
        let cfg = &self.config;
        let rows: Vec<usize> = (0..cfg.num_layers).map(|l| (end - from).min(cfg.layer_ring(l))).collect();
        let bytes = rows.iter().sum::<usize>() * cfg.kv_width() * 2 * 2;
        let intact = (0..cfg.num_layers).map(|l| cfg.layer_span(l)).min().unwrap_or(0);
        let buf = alloc_for_store(ctx, bytes)?;
        Ok(Some(GpuRing { buf, bytes, from, end, rows, intact }))
    }
}

/// `CHONKMETAL_PREFIX_RAM_MB` (0 = off), else 2 GiB, never more than a quarter of the GPU memory
/// still free after the model is loaded.
pub fn checkpoint_budget(ctx: &MetalContext) -> usize {
    let asked = std::env::var("CHONKMETAL_PREFIX_RAM_MB")
        .ok()
        .and_then(|v| v.trim().parse::<usize>().ok());
    let free = (ctx.recommended_max_working_set_bytes() as usize).saturating_sub(ctx.current_allocated_bytes());
    resolve_budget(asked, free)
}

fn resolve_budget(asked_mb: Option<usize>, free_bytes: usize) -> usize {
    let budget = match asked_mb {
        Some(mb) => mb.saturating_mul(1 << 20),
        None => (DEFAULT_BUDGET_MB << 20).min(free_bytes / 4),
    };
    if budget < MIN_BUDGET_BYTES {
        0
    } else {
        budget
    }
}

/// Buffer for a copy that will live in the store.
fn alloc_for_store(ctx: &MetalContext, bytes: usize) -> Result<Buffer> {
    ensure!(!faults::on("fail_alloc"), "injected allocation failure");
    ctx.alloc_private(bytes)
}

/// Run `copies` and wait. Unlike `blit_copy_regions` this reports a copy the GPU gave up on (out of
/// memory), which would otherwise leave garbage behind as a valid-looking prompt state.
fn copy_checked(ctx: &MetalContext, copies: &[Copy<'_>]) -> Result<()> {
    let Some(cmd) = ctx.blit_copy_regions_async(copies)? else {
        return Ok(());
    };
    cmd.waitUntilCompleted();
    ensure!(!faults::on("fail_copy"), "injected copy failure");
    match (cmd.status(), cmd.error()) {
        (MTLCommandBufferStatus::Completed, None) => Ok(()),
        (status, e) => Err(anyhow!("GPU copy ended with status {status:?}: {e:?}")),
    }
}

impl ChonkEngine {
    pub fn prefix_key(&self, scaled_adapters: &[(usize, f32)]) -> PrefixKey {
        PrefixKey::new(self.adapter_epoch, scaled_adapters)
    }

    pub fn clear_checkpoints(&mut self) -> usize {
        self.checkpoints.clear(&mut self.state.mgr.pool)
    }

    /// Empty the store if memory is short. Returns whether it may be used.
    pub fn check_checkpoint_memory(&mut self) -> bool {
        self.checkpoints.check_memory(&mut self.state.mgr.pool)
    }

    /// Start recording rewind points for a prompt of `total` tokens resumed from `parent`.
    pub fn start_trail(&self, key: &PrefixKey, total: usize, parent: Option<Hit>) -> Option<GpuTrailRecorder> {
        self.checkpoints
            .is_open()
            .then(|| self.checkpoints.recorder(key, total, prefill_chunk_size(), parent))
    }

    fn snapshot_slot(&self, slot: usize) -> Result<GpuSnap> {
        let bytes = self.state.snap_bytes();
        let buf = alloc_for_store(&self.ctx, bytes)?;
        copy_checked(&self.ctx, &self.state.snap_copies(slot, &buf, true))?;
        Ok(GpuSnap { buf, bytes })
    }

    /// Called after every completed prefill chunk; saves a rewind point where one is wanted.
    pub fn record_point(&mut self, rec: &mut GpuTrailRecorder, slot: usize) {
        let len = self.state.mgr.trunk_seq[slot].seq_len;
        if !rec.wants(len) || !self.check_checkpoint_memory() {
            return;
        }
        let incoming = rec.private_bytes() + self.state.snap_bytes();
        let keep = rec.parent.map(|h| h.trail);
        if !self.checkpoints.make_room(incoming, keep, &mut self.state.mgr.pool) {
            return;
        }
        let mtp_len = self.state.mgr.mtp_seq[slot].seq_len;
        let saved = self
            .snapshot_slot(slot)
            .and_then(|s| rec.push(RewindPoint { len, mtp_len, snap: Rc::new(s), exit: None }));
        if let Err(e) = saved {
            self.save_failed(&e);
        }
    }

    fn save_failed(&mut self, e: &anyhow::Error) {
        let why = format!("saving a prompt failed ({e:#})");
        self.checkpoints
            .note_failure(MemoryEvent::CopyFailed, &why, &mut self.state.mgr.pool);
    }

    /// Make `slot`'s current position reusable. `with_exit` says the logits of its last token are
    /// still in the workspace. Returns false when it could not be saved; the slot is never touched.
    pub fn publish_trail(&mut self, rec: GpuTrailRecorder, slot: usize, tokens: &[u32], with_exit: bool) -> bool {
        if !self.check_checkpoint_memory() {
            return false;
        }
        if !owns_its_pages(&self.state.mgr, slot) {
            let why = "a slot's tokens are not all in its own KV pages";
            self.checkpoints
                .note_failure(MemoryEvent::TurnOff, why, &mut self.state.mgr.pool);
            return false;
        }
        self.try_publish(rec, slot, tokens, with_exit).unwrap_or_else(|e| {
            self.save_failed(&e);
            false
        })
    }

    fn try_publish(&mut self, mut rec: GpuTrailRecorder, slot: usize, tokens: &[u32], with_exit: bool) -> Result<bool> {
        let len = self.state.mgr.trunk_seq[slot].seq_len;
        ensure!(len == tokens.len() && len >= PAGE_TOKENS, "slot {slot} holds {len} of {} tokens", tokens.len());
        let ring = match &self.dflash2 {
            Some(df2) if df2.slot_caches[slot].end == len => df2.alloc_ring(&self.ctx, slot)?,
            _ => None,
        };
        let captured = rec.points.last().is_some_and(|p| p.len == len);
        let exit = with_exit.then(|| Rc::new(PromptExit {
            greedy: self.last_row_argmax(),
            logits: self.logits_row_f32(0).to_vec(),
        }));
        let incoming = rec.private_bytes()
            + if captured { 0 } else { self.state.snap_bytes() }
            + ring.as_ref().map_or(0, Weighed::bytes)
            + exit.as_ref().map_or(0, |e| e.logits.len() * 4);
        let keep = rec.parent.map(|h| h.trail);
        if !self.checkpoints.make_room(incoming, keep, &mut self.state.mgr.pool) {
            return Ok(false);
        }
        if captured {
            if exit.is_some() {
                rec.points.last_mut().unwrap().exit = exit;
            }
        } else {
            rec.push(RewindPoint {
                len,
                mtp_len: self.state.mgr.mtp_seq[slot].seq_len,
                snap: Rc::new(self.snapshot_slot(slot)?),
                exit,
            })?;
        }

        // The only way this fails here is a KV pool without a free page for the tail.
        let Ok((mut trunk, mut mtp, plan)) = save_pages(&mut self.state.mgr, slot) else {
            return Ok(false);
        };
        let mut copies: Vec<Copy<'_>> = plan.iter().flatten().flat_map(|op| self.state.page_copies(op)).collect();
        if let (Some(r), Some(df2)) = (&ring, &self.dflash2) {
            copies.extend(df2.ring_copies(slot, r, r.from, r.end, true));
        }
        if let Err(e) = copy_checked(&self.ctx, &copies) {
            trunk.clear(&mut self.state.mgr.pool);
            mtp.clear(&mut self.state.mgr.pool);
            return Err(e);
        }
        self.checkpoints
            .publish(rec, tokens.to_vec(), trunk, mtp, ring, &mut self.state.mgr.pool);
        Ok(true)
    }

    /// Load a rewind point into `slot`. `None` means the slot must be reset and the prompt read in
    /// full. Otherwise returns the saved prompt output, if the whole prompt matched.
    pub fn restore_checkpoint(&mut self, slot: usize, hit: Hit, prompt: &[u32]) -> Option<Option<Rc<PromptExit>>> {
        match self.try_restore(slot, hit, prompt) {
            Ok(exit) => Some(exit),
            Err(e) => {
                let why = format!("resuming a saved prompt failed ({e:#})");
                self.checkpoints
                    .note_failure(MemoryEvent::CopyFailed, &why, &mut self.state.mgr.pool);
                None
            }
        }
    }

    fn try_restore(&mut self, slot: usize, hit: Hit, prompt: &[u32]) -> Result<Option<Rc<PromptExit>>> {
        self.wait_pending_async();
        let (trail, point) = self
            .checkpoints
            .trail(hit.trail)
            .and_then(|t| t.points.iter().find(|p| p.len == hit.len).map(|p| (t, p.clone())))
            .ok_or_else(|| anyhow!("{hit:?} is gone"))?;
        let key = trail.key.clone();
        let plan = load_pages(&mut self.state.mgr, slot, trail, &point)?;
        if faults::on("damage_page") {
            let pages = &mut self.state.mgr.trunk_seq[slot].pages;
            let middle = pages.len() / 2;
            pages.swap(0, middle);
        }
        let ring = self.checkpoints.best_ring(prompt, &key, point.len);
        let ring_from = ring.map_or(point.len, |r| r.usable_from(point.len));
        let mut copies = self.state.snap_copies(slot, &point.snap.buf, false);
        if faults::on("damage_state") {
            copies[33].1 = copies[1].1; // Layer 16 gets the recurrent state of layer 0.
        }
        copies.extend(plan.iter().flatten().flat_map(|op| self.state.page_copies(op)));
        if let (Some(r), Some(df2)) = (ring, &self.dflash2) {
            copies.extend(df2.ring_copies(slot, r, ring_from, point.len, false));
        }
        copy_checked(&self.ctx, &copies)?;
        if let Some(df2) = &mut self.dflash2 {
            df2.slot_caches[slot].from = ring_from;
            df2.slot_caches[slot].end = point.len;
        }
        self.state.mgr.token_history[slot] = prompt[..point.len].to_vec();
        self.state.mgr.prefix_key[slot] = key;
        self.state.sync_page_tables(slot);
        self.checkpoints.note_hit(hit, prompt.len());
        Ok(point.exit.filter(|_| hit.len == prompt.len()))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    struct Snap(usize);
    impl Weighed for Snap {
        fn bytes(&self) -> usize {
            self.0
        }
    }
    /// `(from, end)` with the last 4096 positions intact.
    struct Ring(usize, usize);
    impl Weighed for Ring {
        fn bytes(&self) -> usize {
            10
        }
    }
    impl RingRows for Ring {
        fn usable_from(&self, len: usize) -> usize {
            if len >= self.1 {
                self.0
            } else {
                self.0.max(self.1.saturating_sub(4096)).min(len)
            }
        }
    }
    type Store = CheckpointStore<Snap, Ring>;

    fn store(budget: usize) -> Store {
        Store::new(budget, || false)
    }

    fn toks(seed: u32, n: usize) -> Vec<u32> {
        (0..n as u32).map(|i| seed * 1_000_000 + i).collect()
    }

    /// Mimics the engine: resume from the best hit, take points at chunk ends, publish at the end.
    fn run(s: &mut Store, pool: &mut PagePoolAllocator, prompt: &[u32], key: &PrefixKey) -> usize {
        let hit = s.find(prompt, key, 0, true);
        if let Some(h) = hit {
            s.note_hit(h, prompt.len());
        }
        let mut pos = hit.map_or(0, |h| h.len);
        let resumed = pos;
        if pos == prompt.len() {
            return resumed;
        }
        let mut slot = PagedSequence::default();
        if let Some(h) = hit {
            fork_at(&s.trail(h.trail).unwrap().trunk, h.len, &mut slot, pool).unwrap();
        }
        let mut rec = s.recorder(key, prompt.len(), 1024, hit);
        while pos < prompt.len() {
            let end = (pos + 1024).min(prompt.len());
            slot.ensure_capacity_for_append(pool, end - pos).unwrap();
            slot.seq_len = end;
            pos = end;
            if rec.wants(pos) {
                rec.push(RewindPoint { len: pos, mtp_len: 0, snap: Rc::new(Snap(100)), exit: None }).unwrap();
            }
        }
        finish(s, pool, rec, prompt, &slot, true);
        slot.clear(pool);
        resumed
    }

    fn finish(s: &mut Store, pool: &mut PagePoolAllocator, mut rec: TrailRecorder<Snap>, prompt: &[u32], slot: &PagedSequence, exit: bool) {
        let mut trunk = PagedSequence::default();
        fork_at(slot, slot.seq_len, &mut trunk, pool).unwrap();
        let exit = exit.then(|| Rc::new(PromptExit { greedy: 7, logits: vec![] }));
        rec.push(RewindPoint { len: prompt.len(), mtp_len: 0, snap: Rc::new(Snap(100)), exit }).unwrap();
        let ring = Ring(prompt.len().saturating_sub(4224), prompt.len());
        s.publish(rec, prompt.to_vec(), trunk, PagedSequence::default(), Some(ring), pool);
    }

    fn store_pages(s: &Store) -> Vec<u32> {
        let mut held = vec![0; 4096];
        for t in &s.trails {
            for &p in t.trunk.pages.iter().chain(&t.mtp.pages) {
                held[p as usize] += 1;
            }
        }
        held
    }

    #[test]
    fn identical_repeat_edited_tail_and_interleaved_chats_all_resume() {
        let (mut s, mut pool) = (store(1 << 20), PagePoolAllocator::new(4096));
        let base = PrefixKey::Base;
        let a = toks(1, 13_650);
        assert_eq!(run(&mut s, &mut pool, &a, &base), 0);
        // Identical repeat: nothing to evaluate, and nothing new is stored.
        assert_eq!(run(&mut s, &mut pool, &a, &base), 13_650);
        assert_eq!(s.trails.len(), 1);
        // The last 200 tokens change: resume at the last chunk boundary before the edit.
        let mut edited = a.clone();
        edited[13_450..].fill(5);
        assert_eq!(run(&mut s, &mut pool, &edited, &base), 13_312);
        // A second chat evicts neither, and each chat's next turn resumes at its previous end.
        let b = toks(2, 4_600);
        assert_eq!(run(&mut s, &mut pool, &b, &base), 0);
        for (chat, seed) in [(&a, 3), (&b, 4)] {
            let mut next = chat.clone();
            next.extend(toks(seed, 300));
            assert_eq!(run(&mut s, &mut pool, &next, &base), chat.len());
        }
        // Each extension replaced the trail it extends; the edited branch is still there.
        assert_eq!(s.trails.len(), 3);
        assert_eq!(run(&mut s, &mut pool, &edited, &base), edited.len());
        assert_eq!(pool.refcounts, store_pages(&s));
        s.clear(&mut pool);
        assert_eq!(pool.used_pages(), 0);
    }

    #[test]
    fn an_edit_costs_at_most_twice_its_distance_from_the_end() {
        for total in [700usize, 1024, 1025, 4_600, 13_650, 65_536, 131_000] {
            let (mut s, mut pool) = (store(1 << 20), PagePoolAllocator::new(4096));
            let a = toks(1, total);
            run(&mut s, &mut pool, &a, &PrefixKey::Base);
            let points = s.trails[0].points.len();
            assert!(points <= 9, "{points} points for {total} tokens");
            for d in [1usize, 200, 900, 1500, 5_000, 20_000, 60_000] {
                if d >= total {
                    continue;
                }
                let mut b = a.clone();
                b[total - d..].fill(9);
                let resumed = s.find(&b, &PrefixKey::Base, 0, true).map_or(0, |h| h.len);
                assert!(resumed <= total - d);
                assert!(total - resumed <= 2 * d + 2048, "total={total} d={d} resumed={resumed}");
            }
        }
    }

    #[test]
    fn state_never_crosses_adapters_and_reload_drops_it() {
        let (mut s, mut pool) = (store(1 << 20), PagePoolAllocator::new(4096));
        let a = PrefixKey::new(0, &[(0, 1.0)]);
        let p = toks(1, 3_000);
        run(&mut s, &mut pool, &p, &a);
        let others = [
            PrefixKey::Base,
            PrefixKey::new(0, &[(1, 1.0)]),
            PrefixKey::new(0, &[(0, 0.5)]),
            PrefixKey::new(1, &[(0, 1.0)]),
            PrefixKey::Mixed,
        ];
        for other in &others {
            assert_eq!(s.find(&p, other, 0, true), None, "{other:?}");
        }
        assert!(s.find(&p, &a, 0, true).is_some());
        run(&mut s, &mut pool, &p, &PrefixKey::Base);
        assert_eq!(s.drop_adapter_trails(&mut pool), 1);
        assert_eq!(s.find(&p, &a, 0, true), None);
        assert!(s.find(&p, &PrefixKey::Base, 0, true).is_some());
        assert_eq!(pool.refcounts, store_pages(&s));
    }

    #[test]
    fn prefix_key_transitions() {
        let (base, a) = (PrefixKey::new(3, &[]), PrefixKey::new(3, &[(0, 1.0)]));
        assert_eq!(base, PrefixKey::Base);
        assert_eq!(base.then(&base), base);
        assert_eq!(a.then(&a), a);
        assert_eq!(base.then(&a), PrefixKey::Mixed);
        assert_eq!(a.then(&base), PrefixKey::Mixed);
        // Mixed is terminal and serves nobody, itself included.
        for next in [&base, &a, &PrefixKey::Mixed] {
            assert_eq!(PrefixKey::Mixed.then(next), PrefixKey::Mixed);
            assert!(!PrefixKey::Mixed.serves(next));
        }
    }

    #[test]
    fn recorder_rejects_points_that_do_not_advance() {
        let s = store(1 << 20);
        let mut rec = s.recorder(&PrefixKey::Base, 5_000, 1024, None);
        let point = |len| RewindPoint { len, mtp_len: 0, snap: Rc::new(Snap(1)), exit: None };
        assert!(rec.wants(4096) && !rec.wants(5_000) && !rec.wants(32));
        rec.push(point(4096)).unwrap();
        assert!(!rec.wants(4096) && !rec.wants(3072));
        assert!(rec.push(point(4096)).is_err());
        assert!(rec.push(point(1024)).is_err());
        assert_eq!(rec.points.len(), 1);
    }

    #[test]
    fn a_full_match_without_saved_output_is_only_usable_when_no_output_is_needed() {
        let (mut s, mut pool) = (store(1 << 20), PagePoolAllocator::new(4096));
        let p = toks(1, 2_000);
        let mut slot = PagedSequence::default();
        slot.ensure_capacity_for_append(&mut pool, p.len()).unwrap();
        slot.seq_len = p.len();
        let rec = s.recorder(&PrefixKey::Base, 9_000, 1024, None); // cancelled at 2,000 of 9,000
        finish(&mut s, &mut pool, rec, &p, &slot, false);
        slot.clear(&mut pool);
        assert_eq!(s.find(&p, &PrefixKey::Base, 0, true), None);
        assert_eq!(s.find(&p, &PrefixKey::Base, 0, false).map(|h| h.len), Some(2_000));
        let mut retry = p.clone();
        retry.extend(toks(2, 7_000));
        assert_eq!(s.find(&retry, &PrefixKey::Base, 0, true).map(|h| h.len), Some(2_000));
        assert_eq!(s.find(&retry, &PrefixKey::Base, 2_001, true), None);
    }

    #[test]
    fn byte_budget_evicts_least_recently_used_and_counts_shared_points_once() {
        // Each 4,600-token trail: points at 1K..4K near the end + end, 100 bytes each, ring 10.
        let mut pool = PagePoolAllocator::new(4096);
        let mut s = store(1 << 20);
        run(&mut s, &mut pool, &toks(1, 4_600), &PrefixKey::Base);
        let one = s.bytes();
        let mut s2 = store(one * 2 + 50);
        s.clear(&mut pool);
        for seed in 1..=2 {
            run(&mut s2, &mut pool, &toks(seed, 4_600), &PrefixKey::Base);
        }
        run(&mut s2, &mut pool, &toks(1, 4_600), &PrefixKey::Base); // touch 1, so 2 is the oldest
        run(&mut s2, &mut pool, &toks(3, 4_600), &PrefixKey::Base);
        assert!(s2.bytes() <= one * 2 + 50);
        let has = |s: &Store, seed| s.find(&toks(seed, 4_600), &PrefixKey::Base, 0, true).is_some();
        assert!(has(&s2, 1) && !has(&s2, 2) && has(&s2, 3));
        assert_eq!(pool.refcounts, store_pages(&s2));
        // A branch shares its parent's points: it adds less than a full trail.
        s2.clear(&mut pool);
        let mut s3 = store(1 << 20);
        run(&mut s3, &mut pool, &toks(1, 4_600), &PrefixKey::Base);
        let mut branch = toks(1, 4_600);
        branch[4_500..].fill(3);
        run(&mut s3, &mut pool, &branch, &PrefixKey::Base);
        assert_eq!(s3.bytes(), one + 110);
        // Something that can never fit evicts nothing.
        assert!(!s3.make_room((1 << 20) + 1, None, &mut pool));
        assert_eq!(s3.trails.len(), 2);
    }

    #[test]
    fn page_pressure_evicts_oldest_but_never_the_kept_or_unhelpful_trail() {
        let (mut s, mut pool) = (store(1 << 20), PagePoolAllocator::new(200));
        for seed in 1..=3 {
            run(&mut s, &mut pool, &toks(seed, 3_200), &PrefixKey::Base); // 50 full pages each
        }
        assert_eq!(pool.free_pages(), 50);
        // A live slot holds every page of trail 1: evicting trail 1 would free nothing.
        let mut live = PagedSequence::default();
        fork_at(&s.trails[0].trunk, 3_200, &mut live, &mut pool).unwrap();
        let ids: Vec<u64> = s.trails.iter().map(|t| t.id).collect();
        assert!(s.evict_for_pages(None, &mut pool));
        assert_eq!(pool.free_pages(), 100);
        assert_eq!(s.trails.iter().map(|t| t.id).collect::<Vec<_>>(), [ids[0], ids[2]]);
        assert!(!s.evict_for_pages(Some(ids[2]), &mut pool));
        assert!(s.evict_for_pages(None, &mut pool));
        assert_eq!(pool.free_pages(), 150);
        // The live slot keeps its pages after the store lets go of them.
        s.clear(&mut pool);
        assert_eq!(pool.free_pages(), 150);
        live.clear(&mut pool);
        assert_eq!(pool.free_pages(), 200);
    }

    #[test]
    fn a_large_request_reclaims_idle_slots_then_old_trails_then_pins() {
        // 256 pages. Slot 0 decodes, slot 1 is idle, slot 2 is pinned by a live batch, slot 3 is the
        // target of a new 8,192-token (128 page) prompt. Three chats sit in the store.
        let mut mgr = SlotPageManager::new(4, 16_384, 256);
        let mut s = store(1 << 20);
        for (slot, tokens) in [(0usize, 1_280usize), (1, 640), (2, 640)] {
            mgr.prepare_append_trunk_bounded(slot, tokens).unwrap();
            mgr.trunk_seq[slot].seq_len = tokens;
        }
        for seed in 1..=3 {
            run(&mut s, &mut mgr.pool, &toks(seed, 3_840), &PrefixKey::Base); // 60 pages each
        }
        assert_eq!(mgr.pool.free_pages(), 256 - 40 - 180);
        let keep = s.trails[0].id;
        let mut steps = Vec::new();
        let mut reclaim = |mgr: &mut SlotPageManager, s: &mut Store, need: usize| {
            while mgr.pool.free_pages() < need {
                let step = reclaim_step(mgr, s, &[0], &[2], &[3], Some(keep));
                match step {
                    Reclaimed::Slot(v) => mgr.reset_slot(v),
                    Reclaimed::Trail => {}
                    Reclaimed::Nothing => break,
                }
                steps.push(step);
            }
            std::mem::take(&mut steps)
        };
        assert_eq!(reclaim(&mut mgr, &mut s, 132), [Reclaimed::Slot(1), Reclaimed::Trail, Reclaimed::Trail]);
        mgr.prepare_append_trunk_bounded(3, 8_192).unwrap();
        mgr.trunk_seq[3].seq_len = 8_192;
        // Nothing but the pin is left to give, and an impossible request stops instead of looping.
        assert_eq!(reclaim(&mut mgr, &mut s, 256), [Reclaimed::Slot(2)]);
        assert_eq!((mgr.trunk_seq[0].pages.len(), s.trails.len()), (20, 1));
        mgr.reset_slot(0);
        mgr.reset_slot(3);
        assert_eq!(mgr.pool.refcounts[..], store_pages(&s)[..256]);
    }

    #[test]
    fn a_burst_of_short_prompts_does_not_flush_a_long_one() {
        let (mut s, mut pool) = (store(1 << 20), PagePoolAllocator::new(4096));
        let long = toks(1, 13_650);
        run(&mut s, &mut pool, &long, &PrefixKey::Base);
        for seed in 2..40 {
            run(&mut s, &mut pool, &toks(seed, 200), &PrefixKey::Base);
        }
        assert_eq!(s.trails.len(), 1 + MAX_SMALL_TRAILS);
        assert_eq!(run(&mut s, &mut pool, &long, &PrefixKey::Base), long.len());
        assert_eq!(pool.refcounts, store_pages(&s));
    }

    #[test]
    fn a_rewound_ring_only_claims_rows_that_survived() {
        let (mut s, mut pool) = (store(1 << 20), PagePoolAllocator::new(4096));
        let p = toks(1, 13_650);
        run(&mut s, &mut pool, &p, &PrefixKey::Base);
        let from = |len| s.best_ring(&p, &PrefixKey::Base, len).map(|r| r.usable_from(len));
        assert_eq!(from(13_650), Some(13_650 - 4224)); // same end: exactly what was saved
        assert_eq!(from(13_312), Some(13_650 - 4096)); // rewound: drop rows drafting may have hit
        assert_eq!(from(5_120), None); // too far back: start with an empty ring
    }

    #[test]
    fn ring_spans_round_trip_through_the_wrap() {
        for (lo, hi, ring) in [(0usize, 5usize, 8usize), (6, 13, 8), (8, 16, 8), (3, 3, 8), (1000, 5000, 4224)] {
            let mut live = vec![usize::MAX; ring];
            (lo..hi).for_each(|p| live[p % ring] = p);
            let mut saved = vec![usize::MAX; hi - lo];
            for (at, after, n) in ring_spans(lo, hi, ring) {
                saved[after..after + n].copy_from_slice(&live[at..at + n]);
            }
            assert_eq!(saved, (lo..hi).collect::<Vec<_>>());
        }
    }

    #[test]
    fn budget_respects_small_machines_and_the_off_switch() {
        assert_eq!(resolve_budget(None, 40 << 30), 2 << 30);
        assert_eq!(resolve_budget(None, 2 << 30), 512 << 20);
        assert_eq!(resolve_budget(None, 100 << 20), 0);
        assert_eq!(resolve_budget(Some(0), 40 << 30), 0);
        assert_eq!(resolve_budget(Some(4096), 1 << 30), 4 << 30);
    }

    #[test]
    fn memory_gate_transitions() {
        use MemoryGate::*;
        let t0 = Instant::now();
        let read = |secs, short| MemoryEvent::Reading { now: t0 + Duration::from_secs(secs), short };
        assert_eq!(Open.next(read(0, false)), Open);
        let shut = Open.next(read(0, true));
        assert_eq!(shut, Shut { calm_since: None });
        assert_eq!(Open.next(MemoryEvent::CopyFailed), shut);
        // Thirty calm seconds reopen it. A new shortage starts the wait again.
        let calm = shut.next(read(10, false));
        assert_eq!(calm, Shut { calm_since: Some(t0 + Duration::from_secs(10)) });
        assert_eq!(calm.next(read(39, false)), calm);
        assert_eq!(calm.next(read(40, false)), Open);
        assert_eq!(calm.next(read(39, true)), shut);
        assert_eq!(calm.next(MemoryEvent::CopyFailed), shut);
        // Off is final, whatever happens next.
        for gate in [Open, shut, calm, Off] {
            assert_eq!(gate.next(MemoryEvent::TurnOff), Off);
        }
        for event in [read(99, false), read(99, true), MemoryEvent::CopyFailed] {
            assert_eq!(Off.next(event), Off);
        }
    }

    thread_local!(static SHORT: std::cell::Cell<bool> = const { std::cell::Cell::new(false) });

    #[test]
    fn memory_pressure_empties_the_store_and_blocks_saves_until_it_is_over() {
        let mut pool = PagePoolAllocator::new(4096);
        let mut s = Store::new(1 << 20, || SHORT.get());
        let p = toks(1, 3_000);
        run(&mut s, &mut pool, &p, &PrefixKey::Base);
        assert!(s.check_memory(&mut pool) && s.bytes() > 0);
        SHORT.set(true);
        assert!(!s.check_memory(&mut pool));
        assert_eq!((s.bytes(), pool.used_pages()), (0, 0));
        assert_eq!(s.find(&p, &PrefixKey::Base, 0, false), None);
        assert!(!s.make_room(1, None, &mut pool), "a shut store must refuse saves");
        SHORT.set(false);
        assert!(!s.check_memory(&mut pool), "reopened without waiting");
        let later = Instant::now() + COOL_DOWN;
        s.step(MemoryEvent::Reading { now: later, short: false }, "", &mut pool);
        assert!(s.make_room(1, None, &mut pool));
        // A failed copy does the same.
        run(&mut s, &mut pool, &p, &PrefixKey::Base);
        s.note_failure(MemoryEvent::CopyFailed, "test", &mut pool);
        assert_eq!((s.bytes(), pool.used_pages(), s.is_open(), s.enabled()), (0, 0, false, true));
        let stats = s.stats();
        assert_eq!((stats.gate, stats.memory_drops, stats.failures), ("shut", 2, 1));
    }

    #[test]
    fn a_zero_budget_never_stores_or_finds_anything() {
        let mut pool = PagePoolAllocator::new(64);
        let mut s = Store::new(0, || panic!("an unused store must not poll the system"));
        assert!(!s.enabled() && !s.check_memory(&mut pool) && !s.make_room(0, None, &mut pool));
        s.note_failure(MemoryEvent::CopyFailed, "test", &mut pool);
        assert_eq!((s.stats().gate, s.stats().budget_bytes), ("off", 0));
    }

    /// The layout of a server whose MTP layer writes into the trunk's pages: tokens, but no pages.
    #[test]
    fn a_sequence_without_its_pages_is_refused_not_copied_short() {
        let mut mgr = SlotPageManager::new(2, 4096, 64);
        mgr.prepare_append_trunk_bounded(0, 150).unwrap();
        (mgr.trunk_seq[0].seq_len, mgr.mtp_seq[0].seq_len) = (150, 149);
        assert!(!owns_its_pages(&mgr, 0));
        assert!(save_pages(&mut mgr, 0).is_err());
        assert_eq!(mgr.pool.used_pages(), 3, "a refused save must give its pages back");
        for keep in [0, 1] {
            let mut short = mgr.trunk_seq[0].clone();
            short.pages.truncate(keep);
            assert!(fork_at(&short, 150, &mut PagedSequence::default(), &mut mgr.pool).is_err());
        }
        mgr.mtp_seq[0].seq_len = 0;
        assert!(owns_its_pages(&mgr, 0));
        let (mut trunk, _, plan) = save_pages(&mut mgr, 0).unwrap();
        assert!(plan[0].is_some());
        trunk.clear(&mut mgr.pool);
        assert_eq!(mgr.pool.used_pages(), 3);

        // When MTP lives in trunk pages, an empty MTP page list is valid for save/fork,
        // while a missing trunk page list remains an error.
        mgr.mtp_in_trunk_pages = true;
        mgr.mtp_seq[0].seq_len = 149;
        assert!(owns_its_pages(&mgr, 0));
        let (mut trunk, mtp, plan) = save_pages(&mut mgr, 0).unwrap();
        assert!(plan[0].is_some() && plan[1].is_none());
        assert!(mtp.pages.is_empty() && mtp.seq_len == 149);
        let mut dst = PagedSequence::default();
        assert!(fork_mtp_at(&mtp, 100, &mut dst, &mut mgr.pool, true).unwrap().is_none());
        assert_eq!(dst.seq_len, 100);
        assert!(fork_mtp_at(&mtp, 100, &mut dst, &mut mgr.pool, false).is_err());
        trunk.clear(&mut mgr.pool);
        assert_eq!(mgr.pool.used_pages(), 3);
    }

    /// The engine without a GPU: page contents, recurrent state and token history are simulated, the
    /// page and store code is the real one.
    struct World {
        mgr: SlotPageManager,
        store: CheckpointStore<State, Ring>,
        memory: Vec<[u32; PAGE_TOKENS]>,
        state: Vec<u64>,
        rng: u64,
        exhausted: usize,
        resumed: usize,
        slot_forks: usize,
    }

    /// Recurrent state after some tokens, as a hash of them.
    struct State(u64);
    impl Weighed for State {
        fn bytes(&self) -> usize {
            100
        }
    }
    fn state_after(tokens: &[u32]) -> u64 {
        tokens.iter().fold(7, |h, &t| (h ^ u64::from(t)).wrapping_mul(0x100_0000_01b3))
    }
    /// The MTP layer stores something else for the same token.
    const MTP: u32 = 1 << 31;

    impl World {
        fn new(seed: u64) -> Self {
            const PAGES: usize = 110;
            Self {
                mgr: SlotPageManager::new(4, 4096, PAGES),
                store: CheckpointStore::new(4_000, || false),
                memory: vec![[u32::MAX; PAGE_TOKENS]; PAGES],
                state: vec![0; 4],
                rng: seed,
                exhausted: 0,
                resumed: 0,
                slot_forks: 0,
            }
        }

        fn below(&mut self, n: usize) -> usize {
            self.rng = self.rng.wrapping_mul(6_364_136_223_846_793_005).wrapping_add(1_442_695_040_888_963_407);
            (self.rng >> 33) as usize % n
        }

        fn copy_pages(&mut self, plan: PagePlan) {
            for op in plan.into_iter().flatten() {
                assert_eq!(self.mgr.pool.refcount(op.dst_page), 1);
                self.memory[op.dst_page as usize] = self.memory[op.src_page as usize];
            }
        }

        fn append(&mut self, slot: usize, tokens: &[u32]) -> Result<()> {
            let trunk = self.mgr.prepare_append_trunk_bounded(slot, tokens.len())?;
            self.copy_pages([trunk, None]);
            let mtp = self.mgr.prepare_append_mtp_bounded(slot, tokens.len())?;
            self.copy_pages([mtp, None]);
            let Self { mgr, memory, .. } = self;
            for (seq, mark) in [(&mut mgr.trunk_seq[slot], 0), (&mut mgr.mtp_seq[slot], MTP)] {
                for &t in tokens {
                    let page = seq.pages[seq.seq_len / PAGE_TOKENS];
                    assert_eq!(mgr.pool.refcount(page), 1, "wrote to a shared page");
                    memory[page as usize][seq.seq_len % PAGE_TOKENS] = t | mark;
                    seq.seq_len += 1;
                }
            }
            mgr.token_history[slot].extend(tokens);
            self.state[slot] = state_after(&mgr.token_history[slot]);
            Ok(())
        }

        fn check(&self) {
            let mut held = vec![0; self.mgr.pool.max_pages];
            let mut reads = |seq: &PagedSequence, tokens: &[u32], mark: u32| {
                seq.pages.iter().for_each(|&p| held[p as usize] += 1);
                assert_eq!(seq.seq_len, tokens.len());
                for (i, &t) in tokens.iter().enumerate() {
                    let page = seq.pages[i / PAGE_TOKENS] as usize;
                    assert_eq!(self.memory[page][i % PAGE_TOKENS], t | mark, "token {i} reads foreign data");
                }
            };
            for s in 0..4 {
                let tokens = &self.mgr.token_history[s];
                reads(&self.mgr.trunk_seq[s], tokens, 0);
                reads(&self.mgr.mtp_seq[s], tokens, MTP);
                if !tokens.is_empty() {
                    assert_eq!(self.state[s], state_after(tokens));
                }
            }
            for t in &self.store.trails {
                reads(&t.trunk, &t.tokens, 0);
                reads(&t.mtp, &t.tokens, MTP);
                for p in &t.points {
                    assert_eq!((p.snap.0, p.mtp_len), (state_after(&t.tokens[..p.len]), p.len));
                }
            }
            assert_eq!(self.mgr.pool.refcounts, held);
            assert_eq!(self.mgr.pool.used_pages(), held.iter().filter(|&&n| n > 0).count());
        }

        fn reclaim(&mut self, slot: usize, keep_slot: Option<usize>, keep_trail: Option<u64>, need: usize) {
            let active: Vec<usize> = (0..4).filter(|&s| self.mgr.active[s]).collect();
            let keep: Vec<usize> = keep_slot.into_iter().chain([slot]).collect();
            while self.mgr.pool.free_pages() < need {
                match reclaim_step(&mut self.mgr, &mut self.store, &active, &[], &keep, keep_trail) {
                    Reclaimed::Slot(v) => self.mgr.reset_slot(v),
                    Reclaimed::Trail => {}
                    Reclaimed::Nothing => break,
                }
            }
        }

        /// Same steps as admission: look up, free pages, resume, prefill in chunks, save.
        fn admit(&mut self, prompt: &[u32], cancel_after: usize, fail_restore: bool) -> Result<()> {
            let base = PrefixKey::Base;
            let Some(slot) = (0..4).find(|&s| !self.mgr.active[s]) else {
                return Ok(());
            };
            let from_slot = self.mgr.find_best_prefix_slot(prompt, &base);
            let hit = self.store.find(prompt, &base, from_slot.map_or(0, |(_, n)| n), true);
            let from_slot = from_slot.filter(|_| hit.is_none());
            let matched = hit.map_or(from_slot.map_or(0, |(_, n)| n), |h| h.len);
            let pages = |tokens: usize| tokens.div_ceil(PAGE_TOKENS) * 2 + 4;
            self.reclaim(slot, from_slot.map(|(s, _)| s), hit.map(|h| h.trail), pages(prompt.len() - matched));

            let mut resumed = 0;
            let mut parent = None;
            if let Some(h) = hit {
                let trail = self.store.trail(h.trail).unwrap();
                let point = trail.points.iter().find(|p| p.len == h.len).unwrap().clone();
                let loaded = load_pages(&mut self.mgr, slot, trail, &point);
                if let Some(plan) = loaded.ok().filter(|_| !fail_restore) {
                    self.copy_pages(plan);
                    self.state[slot] = point.snap.0;
                    self.store.note_hit(h, prompt.len());
                    (resumed, parent) = (h.len, Some(h));
                    self.resumed += 1;
                } else {
                    self.mgr.reset_slot(slot);
                    self.store.note_failure(MemoryEvent::CopyFailed, "test", &mut self.mgr.pool);
                    self.reclaim(slot, None, None, pages(prompt.len()));
                }
            } else if let Some((src, n)) = from_slot.filter(|&(s, n)| n == self.mgr.trunk_seq[s].seq_len) {
                if src != slot {
                    let (a, b) = self.mgr.fork_slot_pages(src, slot, true)?;
                    self.copy_pages([a, b]);
                    self.state[slot] = self.state[src];
                }
                resumed = n;
                self.slot_forks += 1;
            } else {
                self.mgr.reset_slot(slot);
            }
            self.mgr.token_history[slot] = prompt[..resumed].to_vec();
            self.check();
            if resumed == prompt.len() {
                self.mgr.active[slot] = true;
                return Ok(());
            }

            let mut rec = self.store.recorder(&base, prompt.len(), 256, parent);
            let mut pos = resumed;
            while pos < prompt.len() && pos < cancel_after {
                let end = (pos + 256).min(prompt.len());
                self.append(slot, &prompt[pos..end])?;
                pos = end;
                if rec.wants(pos) && self.store.make_room(rec.private_bytes() + 100, parent.map(|h| h.trail), &mut self.mgr.pool) {
                    rec.push(RewindPoint { len: pos, mtp_len: pos, snap: Rc::new(State(self.state[slot])), exit: None })?;
                }
            }
            let done = pos == prompt.len();
            if pos >= PAGE_TOKENS && self.store.is_open() {
                let exit = done.then(|| Rc::new(PromptExit { greedy: 7, logits: vec![] }));
                if rec.points.last().is_some_and(|p| p.len == pos) {
                    rec.points.last_mut().unwrap().exit = exit;
                } else {
                    rec.push(RewindPoint { len: pos, mtp_len: pos, snap: Rc::new(State(self.state[slot])), exit })?;
                }
                if let Ok((trunk, mtp, plan)) = save_pages(&mut self.mgr, slot) {
                    self.copy_pages(plan);
                    let ring = Some(Ring(0, pos));
                    self.store.publish(rec, prompt[..pos].to_vec(), trunk, mtp, ring, &mut self.mgr.pool);
                }
            }
            if done {
                self.mgr.active[slot] = true;
            } else {
                self.mgr.reset_slot(slot);
            }
            Ok(())
        }

        /// Decode with speculation: write some tokens, then take the rejected ones back.
        fn decode(&mut self, slot: usize) -> Result<()> {
            let (n, seed) = (1 + self.below(24), self.below(1 << 20) as u32);
            self.append(slot, &toks(seed % 97, n))?;
            let rejected = self.below(n);
            let kept = self.mgr.token_history[slot].len() - rejected;
            self.mgr.trunk_seq[slot].trim_tail(&mut self.mgr.pool, rejected);
            self.mgr.mtp_seq[slot].trim_tail(&mut self.mgr.pool, rejected);
            self.mgr.token_history[slot].truncate(kept);
            self.state[slot] = state_after(&self.mgr.token_history[slot]);
            Ok(())
        }
    }

    #[test]
    fn random_traffic_on_a_tiny_page_pool_never_reads_foreign_data() {
        let mut totals = [0usize; 6];
        for seed in 1..=12 {
            let mut w = World::new(seed);
            let mut seen: Vec<Vec<u32>> = Vec::new();
            for step in 0..1_500 {
                let mut failed = None;
                match w.below(10) {
                    0..=3 => {
                        let mut p = match w.below(seen.len().min(8) + 1) {
                            0 => toks(step + 100, 40 + w.below(1_700)),
                            i => seen[seen.len() - i].clone(),
                        };
                        match w.below(3) {
                            0 => {
                                let at = p.len() - w.below(p.len().min(700));
                                p[at..].fill(step);
                            }
                            1 => p.extend(toks(step + 100, w.below(300))),
                            _ => {}
                        }
                        p.truncate(3_000);
                        seen.push(p.clone());
                        let cancel_after = if w.below(5) == 0 { w.below(p.len()) } else { usize::MAX };
                        let fail_restore = w.below(12) == 0;
                        let slot = (0..4).find(|&s| !w.mgr.active[s]);
                        failed = w.admit(&p, cancel_after, fail_restore).err().and(slot);
                    }
                    4..=6 => {
                        let slot = w.below(4);
                        if w.mgr.active[slot] {
                            failed = w.decode(slot).err().map(|_| slot);
                        }
                    }
                    7 | 8 => {
                        // The request ends; its slot stays warm.
                        let slot = w.below(4);
                        w.mgr.active[slot] = false;
                    }
                    _ => {
                        // Memory is fine again (after an injected failure).
                        let now = Instant::now();
                        for now in [now, now + COOL_DOWN] {
                            w.store.step(MemoryEvent::Reading { now, short: false }, "", &mut w.mgr.pool);
                        }
                    }
                }
                if let Some(slot) = failed {
                    w.exhausted += 1;
                    w.mgr.reset_slot(slot);
                    w.mgr.active[slot] = false;
                }
                w.check();
            }
            let stats = w.store.stats();
            for (t, n) in totals.iter_mut().zip([w.exhausted, w.resumed, w.slot_forks, stats.evicted as usize, stats.failures as usize, stats.full_hits as usize]) {
                *t += n;
            }
            w.store.clear(&mut w.mgr.pool);
            (0..4).for_each(|s| w.mgr.reset_slot(s));
            assert_eq!(w.mgr.pool.used_pages(), 0);
        }
        eprintln!("exhausted, resumed, slot forks, evicted, failed restores, full hits: {totals:?}");
        assert!(totals.iter().all(|&n| n >= 20), "a case was barely exercised: {totals:?}");
    }

    /// Real buffers, no model: state, KV tail pages and page counts survive save -> overwrite -> load.
    /// Also prints what one snapshot costs, which is what sets the point spacing.
    #[test]
    #[ignore = "requires Apple Silicon Metal 3.2 GPU"]
    fn metal_snapshot_round_trip_and_cost() {
        use crate::metal::{buf_as_mut_slice, buf_as_slice};
        use std::time::Instant;
        let ctx = MetalContext::new().unwrap();
        let cfg = crate::config::NemoChonkConfig::default();
        let mut st = GpuStatePool::new(&ctx, &cfg, 2, 4096, 256).unwrap();
        let bytes = st.snap_bytes();
        let fill = |st: &GpuStatePool, slot: usize, seed: u8| {
            let src = ctx.alloc_shared(bytes).unwrap();
            for (i, b) in buf_as_mut_slice::<u8>(&src, bytes).iter_mut().enumerate() {
                *b = (i as u8).wrapping_mul(31).wrapping_add(seed);
            }
            ctx.blit_copy_regions(&st.snap_copies(slot, &src, false)).unwrap();
        };
        let read = |st: &GpuStatePool, slot: usize| {
            let dst = ctx.alloc_shared(bytes).unwrap();
            ctx.blit_copy_regions(&st.snap_copies(slot, &dst, true)).unwrap();
            buf_as_slice::<u8>(&dst, bytes).to_vec()
        };
        fill(&st, 0, 1);
        fill(&st, 1, 2);
        let want = read(&st, 0);
        assert_ne!(want, read(&st, 1));
        let snap = ctx.alloc_private(bytes).unwrap();
        ctx.blit_copy_regions(&st.snap_copies(0, &snap, true)).unwrap();
        fill(&st, 0, 3);
        ctx.blit_copy_regions(&st.snap_copies(1, &snap, false)).unwrap();
        assert!(read(&st, 1) == want, "snapshot did not round-trip");

        // A partial tail page is copied, so later writes by the slot cannot reach the trail.
        st.prepare_append_trunk(&ctx, 0, 100).unwrap();
        st.mgr.trunk_seq[0].seq_len = 100;
        let tail = st.mgr.trunk_seq[0].pages[1] as usize * st.kv_page_bytes;
        let kv = ctx.alloc_shared(st.kv_page_bytes).unwrap();
        buf_as_mut_slice::<u8>(&kv, st.kv_page_bytes).fill(9);
        ctx.blit_copy_regions(&[(&kv, 0, &st.k_pool, tail, st.kv_page_bytes)]).unwrap();
        let mut trunk = PagedSequence::default();
        let op = fork_at(&st.mgr.trunk_seq[0], 100, &mut trunk, &mut st.mgr.pool).unwrap().unwrap();
        ctx.blit_copy_regions(&st.page_copies(&op)).unwrap();
        buf_as_mut_slice::<u8>(&kv, st.kv_page_bytes).fill(1);
        ctx.blit_copy_regions(&[(&kv, 0, &st.k_pool, tail, st.kv_page_bytes)]).unwrap();
        ctx.blit_copy_regions(&[(&st.k_pool, op.dst_page as usize * st.kv_page_bytes, &kv, 0, st.kv_page_bytes)]).unwrap();
        assert!(buf_as_slice::<u8>(&kv, st.kv_page_bytes).iter().all(|&b| b == 9));

        let ms = |mut f: Box<dyn FnMut() + '_>| {
            let mut v: Vec<f64> = (0..20)
                .map(|_| {
                    let t = Instant::now();
                    f();
                    t.elapsed().as_secs_f64() * 1e3
                })
                .collect();
            v.sort_by(f64::total_cmp);
            (v[10], v[19])
        };
        let mut kept = Vec::new();
        let fresh = ms(Box::new(|| {
            let b = ctx.alloc_private(bytes).unwrap();
            ctx.blit_copy_regions(&st.snap_copies(0, &b, true)).unwrap();
            kept.push(b);
        }));
        let reused = ms(Box::new(|| ctx.blit_copy_regions(&st.snap_copies(0, &snap, true)).unwrap()));
        let ring = 86_507_520usize; // 4224 rows x 5 layers x K+V x 2 KiB
        let ring_src = ctx.alloc_private(ring).unwrap();
        let ring_ms = ms(Box::new(|| {
            let b = ctx.alloc_private(ring).unwrap();
            ctx.blit_copy_regions(&[(&ring_src, 0, &b, 0, ring)]).unwrap();
        }));
        eprintln!("snapshot {bytes} bytes: fresh buffer {fresh:.2?} ms, reused buffer {reused:.2?} ms; ring {ring} bytes: {ring_ms:.2?} ms (median, max of 20)");
    }
}
