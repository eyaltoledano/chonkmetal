//! Per-slot inference state: GDP recurrent states + refcounted paged DSA KV/indexer cache
//! + MTP state with **zero-copy GPU prefix fork** (`<1ms` Para lane forking!).
//!
//! Memory layout per token (MQA `n_kv_heads=1`, 8 trunk DSA + 1 MTP DSA = 9 attention layers):
//! - Main K + V (FP16): `9 * 2 * 256 * 2 B = 9,216 B/tok`
//! - Indexer K (FP16):  `9 * 1 * 128 * 2 B = 2,304 B/tok`
//! - Total KV + Indexer: **11.25 KB/tok** (32K context = ~360 MB!)
//!
//! GDP recurrent state per slot (32 GDP layers, compact `[24, 64, 128]` FP32):
//! - Conv1d state (`3 * 16896 * 2 B` = 101 KB/layer)
//! - SSM state (`24 * 64 * 128 * 4 B` = 786 KB/layer)
//! - Total GDP state across 32 layers: **28.4 MB/slot** (~0.07 ms GPU blit on M4 Max!)
//!
//! Forking a primed prefix from slot `src` to `dst` performs:
//! 1. O(1) refcount retain on all full shared DSA KV + indexer pages (**0 bytes copied!**)
//! 2. Copy-on-write blit of at most 1 partial tail page (`<= 720 KB`) if `len % 64 != 0`
//! 3. One batched `MTLBlitCommandEncoder` copying all 32 GDP states (`~0.07 ms` GPU DMA)

use anyhow::{anyhow, bail, ensure, Result};
use objc2_metal::MTLCommandBuffer;

use crate::checkpoints::PrefixKey;
use crate::config::NemoChonkConfig;
use crate::lane_drafter::{MtpPosition, MTP_QUEUE_ROWS};
use crate::metal::{buf_as_mut_slice, Buffer, MetalContext};
use crate::speculate::{MAX_TREE_NODES, MAX_VERIFY_T};

pub const PAGE_TOKENS: usize = 64;

/// Physical page refcount allocator (pure CPU metadata, 100% testable without Metal).
#[derive(Debug, Clone)]
pub struct PagePoolAllocator {
    pub max_pages: usize,
    pub refcounts: Vec<u32>,
    free_list: Vec<u32>,
}

impl PagePoolAllocator {
    pub fn new(max_pages: usize) -> Self {
        let free_list = (0..max_pages as u32).rev().collect();
        Self {
            max_pages,
            refcounts: vec![0; max_pages],
            free_list,
        }
    }

    pub fn alloc_page(&mut self) -> Result<u32> {
        let p = self
            .free_list
            .pop()
            .ok_or_else(|| anyhow!("paged KV pool exhausted ({} physical pages)", self.max_pages))?;
        self.refcounts[p as usize] = 1;
        Ok(p)
    }

    pub fn retain(&mut self, page: u32) {
        self.refcounts[page as usize] += 1;
    }

    pub fn release(&mut self, page: u32) {
        let rc = &mut self.refcounts[page as usize];
        debug_assert!(*rc > 0, "double-free of KV page {page}");
        *rc -= 1;
        if *rc == 0 {
            self.free_list.push(page);
        }
    }

    pub fn refcount(&self, page: u32) -> u32 {
        self.refcounts[page as usize]
    }

    pub fn used_pages(&self) -> usize {
        self.max_pages - self.free_list.len()
    }

    pub fn free_pages(&self) -> usize {
        self.free_list.len()
    }

    /// Leave at most `keep` free pages, to test a full pool (see `faults`).
    pub fn hide_pages(&mut self, keep: usize) {
        self.free_list.truncate(keep);
    }
}

/// Logical-to-physical page map for one attention sequence (trunk DSA or MTP DSA).
#[derive(Debug, Clone, Default)]
pub struct PagedSequence {
    pub pages: Vec<u32>,
    pub seq_len: usize,
    /// Optional hard token ceiling (`Some(max_context)` for slot-owned sequences).
    pub limit: Option<usize>,
}

/// Plan produced by a pure-CPU fork/COW calculation describing exact physical page copies needed.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct PageCopyOp {
    pub src_page: u32,
    pub dst_page: u32,
}

impl PagedSequence {
    pub fn clear(&mut self, pool: &mut PagePoolAllocator) {
        for p in self.pages.drain(..) {
            pool.release(p);
        }
        self.seq_len = 0;
    }

    /// Ensure physical pages exist for tokens `seq_len .. seq_len + add_tokens`.
    /// If the current tail page is shared (`refcount > 1`) and partially full, performs COW
    /// and returns `Some(PageCopyOp)` so the caller blits the shared prefix tokens before writing.
    ///
    /// Strictly atomic: if the physical pool lacks enough free pages for both COW and new tail
    /// pages, returns `Err` without mutating `self.pages` or `pool` (so a smaller retry still
    /// observes the shared tail and requests the required `PageCopyOp`).
    pub fn ensure_capacity_for_append(
        &mut self,
        pool: &mut PagePoolAllocator,
        add_tokens: usize,
    ) -> Result<Option<PageCopyOp>> {
        let new_len = self
            .seq_len
            .checked_add(add_tokens)
            .ok_or_else(|| anyhow::anyhow!("context_length_exceeded: append integer overflow"))?;
        if let Some(limit) = self.limit {
            ensure!(
                new_len <= limit,
                "context_length_exceeded: {} + {add_tokens} exceeds context limit {limit}",
                self.seq_len
            );
        }
        if add_tokens == 0 {
            return Ok(None);
        }
        let needs_cow = if self.seq_len % PAGE_TOKENS != 0 {
            let tail_idx = self.seq_len / PAGE_TOKENS;
            let tail_page = self.pages[tail_idx];
            pool.refcount(tail_page) > 1
        } else {
            false
        };
        let needed_pages = new_len.div_ceil(PAGE_TOKENS);
        let extra_pages = needed_pages.saturating_sub(self.pages.len());
        let total_new_pages = usize::from(needs_cow) + extra_pages;
        if pool.free_pages() < total_new_pages {
            bail!(
                "paged KV pool exhausted (need {} physical pages, {} free of {})",
                total_new_pages,
                pool.free_pages(),
                pool.max_pages
            );
        }

        let mut cow_op = None;
        if needs_cow {
            let tail_idx = self.seq_len / PAGE_TOKENS;
            let tail_page = self.pages[tail_idx];
            let fresh = pool.alloc_page()?;
            pool.release(tail_page);
            self.pages[tail_idx] = fresh;
            cow_op = Some(PageCopyOp {
                src_page: tail_page,
                dst_page: fresh,
            });
        }
        while self.pages.len() < needed_pages {
            self.pages.push(pool.alloc_page()?);
        }
        Ok(cow_op)
    }

    /// Context-bounded atomic append: rejects any append whose resulting length exceeds
    /// `max_context` or `max_pages_per_slot * PAGE_TOKENS` BEFORE allocating or mutating state.
    pub fn ensure_capacity_for_append_bounded(
        &mut self,
        pool: &mut PagePoolAllocator,
        add_tokens: usize,
        max_context: usize,
        max_pages_per_slot: usize,
    ) -> Result<Option<PageCopyOp>> {
        if add_tokens == 0 {
            return Ok(None);
        }
        let new_len = self.seq_len.saturating_add(add_tokens);
        let needed_pages = new_len.div_ceil(PAGE_TOKENS);
        if new_len > max_context || needed_pages > max_pages_per_slot {
            bail!(
                "context window exceeded ({new_len} > {max_context} tokens; need {needed_pages} > {max_pages_per_slot} pages)"
            );
        }
        self.ensure_capacity_for_append(pool, add_tokens)
    }

    /// Trim `trim_tokens` off the tail (e.g., partial MTP draft rollback), releasing freed pages.
    pub fn trim_tail(&mut self, pool: &mut PagePoolAllocator, trim_tokens: usize) {
        let new_len = self.seq_len.saturating_sub(trim_tokens);
        self.seq_len = new_len;
        let keep_pages = new_len.div_ceil(PAGE_TOKENS);
        while self.pages.len() > keep_pages {
            if let Some(p) = self.pages.pop() {
                pool.release(p);
            }
        }
    }

    /// Count how many physical pages releasing `self` would actually return to `pool`.
    fn reclaimable_pages(&self, pool: &PagePoolAllocator) -> usize {
        self.pages
            .iter()
            .filter(|&&p| pool.refcount(p) == 1)
            .count()
    }

    /// Zero-copy fork `self` into `dst`:
    /// - Retains refcounts on ALL full pages (`0` bytes copied!).
    /// - For a partial tail page, retains it lazily (COW happens on first write to `dst` OR
    ///   immediately if `eager_cow_tail` is true).
    /// - Atomic: verifies page availability before clearing `dst`.
    pub fn fork_into(
        &self,
        dst: &mut Self,
        pool: &mut PagePoolAllocator,
        eager_cow_tail: bool,
    ) -> Result<Option<PageCopyOp>> {
        let full_pages = self.seq_len / PAGE_TOKENS;
        let need_fresh = usize::from(eager_cow_tail && self.pages.len() > full_pages);
        if need_fresh > 0 && pool.free_pages() + dst.reclaimable_pages(pool) < need_fresh {
            bail!(
                "paged KV pool exhausted during fork (need {} physical page, {} free)",
                need_fresh,
                pool.free_pages() + dst.reclaimable_pages(pool)
            );
        }

        dst.clear(pool);
        if self.pages.is_empty() {
            return Ok(None);
        }
        for &p in &self.pages[..full_pages] {
            pool.retain(p);
            dst.pages.push(p);
        }
        let mut copy_op = None;
        if self.pages.len() > full_pages {
            let tail = self.pages[full_pages];
            if eager_cow_tail {
                let fresh = pool.alloc_page()?;
                dst.pages.push(fresh);
                copy_op = Some(PageCopyOp {
                    src_page: tail,
                    dst_page: fresh,
                });
            } else {
                pool.retain(tail);
                dst.pages.push(tail);
            }
        }
        dst.seq_len = self.seq_len;
        Ok(copy_op)
    }
}

/// Pure-CPU multi-slot prefix & page-pool manager (zero Metal dependency; embedded inside `GpuStatePool`).
pub struct SlotPageManager {
    pub max_slots: usize,
    pub max_context: usize,
    pub max_pages_per_slot: usize,
    pub pool: PagePoolAllocator,
    pub trunk_seq: Vec<PagedSequence>,
    pub mtp_seq: Vec<PagedSequence>,
    pub token_history: Vec<Vec<u32>>,
    /// Which adapters produced each slot's state.
    pub prefix_key: Vec<PrefixKey>,
    pub active: Vec<bool>,
    /// The MTP layer writes into each slot's trunk pages instead of owning pages (`mtp_seq[_].pages`
    /// stays empty). Every page already reserves a layer for it, so this costs no memory.
    ///
    /// Two slots forked at an exact page boundary share the cell of the last MTP pair. The later
    /// writer wins, which can only change what a draft proposes, never what the trunk verifies.
    pub mtp_in_trunk_pages: bool,
    /// Next tokens of the hidden rows queued per slot (see `lane_drafter::MtpPosition`).
    pub mtp_queue: Vec<Vec<u32>>,
}

impl SlotPageManager {
    pub fn new(max_slots: usize, max_context: usize, max_phys_pages: usize) -> Self {
        let max_pages_per_slot = max_context.div_ceil(PAGE_TOKENS);
        Self {
            max_slots,
            max_context,
            max_pages_per_slot,
            pool: PagePoolAllocator::new(max_phys_pages),
            trunk_seq: (0..max_slots)
                .map(|_| PagedSequence {
                    limit: Some(max_context),
                    ..Default::default()
                })
                .collect(),
            mtp_seq: (0..max_slots)
                .map(|_| PagedSequence {
                    limit: Some(max_context),
                    ..Default::default()
                })
                .collect(),
            token_history: (0..max_slots).map(|_| Vec::new()).collect(),
            prefix_key: vec![PrefixKey::Base; max_slots],
            active: vec![false; max_slots],
            mtp_in_trunk_pages: false,
            mtp_queue: (0..max_slots).map(|_| Vec::new()).collect(),
        }
    }

    /// Where `slot`'s MTP cache stands relative to its trunk cache.
    pub fn mtp_position(&self, slot: usize) -> MtpPosition {
        MtpPosition {
            trunk: self.trunk_seq[slot].seq_len,
            cached: self.mtp_seq[slot].seq_len,
            queued: self.mtp_queue[slot].len(),
        }
    }

    /// Pages that back `slot`'s MTP entries.
    pub fn mtp_pages(&self, slot: usize) -> &[u32] {
        if self.mtp_in_trunk_pages {
            &self.trunk_seq[slot].pages
        } else {
            &self.mtp_seq[slot].pages
        }
    }

    pub fn reset_slot(&mut self, slot: usize) {
        self.trunk_seq[slot].clear(&mut self.pool);
        self.mtp_seq[slot].clear(&mut self.pool);
        self.mtp_queue[slot].clear();
        self.token_history[slot].clear();
        self.prefix_key[slot] = PrefixKey::Base;
    }

    /// Pure-CPU context-bounded trunk append check + page allocation (atomic on overflow).
    pub fn prepare_append_trunk_bounded(
        &mut self,
        slot: usize,
        add_tokens: usize,
    ) -> Result<Option<PageCopyOp>> {
        ensure!(slot < self.max_slots, "slot {slot} out of bounds");
        self.trunk_seq[slot].ensure_capacity_for_append_bounded(
            &mut self.pool,
            add_tokens,
            self.max_context,
            self.max_pages_per_slot,
        )
    }

    /// Pure-CPU context-bounded MTP append check + page allocation (atomic on overflow).
    pub fn prepare_append_mtp_bounded(
        &mut self,
        slot: usize,
        add_tokens: usize,
    ) -> Result<Option<PageCopyOp>> {
        ensure!(slot < self.max_slots, "slot {slot} out of bounds");
        if self.mtp_in_trunk_pages {
            let end = self.mtp_seq[slot].seq_len.saturating_add(add_tokens);
            let past_trunk = end.saturating_sub(self.trunk_seq[slot].seq_len);
            return self.prepare_append_trunk_bounded(slot, past_trunk);
        }
        self.mtp_seq[slot].ensure_capacity_for_append_bounded(
            &mut self.pool,
            add_tokens,
            self.max_context,
            self.max_pages_per_slot,
        )
    }

    /// Pure-CPU check that both trunk and MTP sequences can safely accommodate `trunk_add` and `mtp_add`
    /// tokens without exceeding `max_context` or `max_pages_per_slot`.
    pub fn check_slot_context_room(
        &self,
        slot: usize,
        trunk_add: usize,
        mtp_add: usize,
    ) -> Result<()> {
        ensure!(slot < self.max_slots, "slot {slot} out of bounds");
        let t_new = self
            .trunk_seq[slot]
            .seq_len
            .checked_add(trunk_add)
            .ok_or_else(|| anyhow::anyhow!("context_length_exceeded: trunk overflow"))?;
        let t_pages = t_new.div_ceil(PAGE_TOKENS);
        if t_new > self.max_context
            || t_pages > self.max_pages_per_slot
            || self.trunk_seq[slot].pages.len() > self.max_pages_per_slot
        {
            bail!(
                "context_length_exceeded: trunk slot {slot} needs {t_new} > {} tokens",
                self.max_context
            );
        }
        let m_new = self
            .mtp_seq[slot]
            .seq_len
            .checked_add(mtp_add)
            .ok_or_else(|| anyhow::anyhow!("context_length_exceeded: MTP overflow"))?;
        let m_pages = m_new.div_ceil(PAGE_TOKENS);
        if m_new > self.max_context
            || m_pages > self.max_pages_per_slot
            || self.mtp_seq[slot].pages.len() > self.max_pages_per_slot
        {
            bail!(
                "context_length_exceeded: MTP slot {slot} needs {m_new} > {} tokens",
                self.max_context
            );
        }
        Ok(())
    }

    /// Pick the best idle slot to evict to reclaim physical KV pages (trunk + MTP).
    /// Pass 1 prefers unpinned idle slots (reclaiming the most pages first); Pass 2 falls back
    /// to any idle slot not in `active_slots` or `keep_slots` (reclaiming stale/orphaned pins).
    pub fn pick_eviction_victim(
        &self,
        active_slots: &[usize],
        live_pinned_slots: &[usize],
        keep_slots: &[usize],
    ) -> Option<usize> {
        let held_pages = |s: usize| self.trunk_seq[s].pages.len() + self.mtp_seq[s].pages.len();
        let is_eligible = |s: usize, respect_pins: bool| {
            !keep_slots.contains(&s)
                && !active_slots.contains(&s)
                && (!respect_pins || !live_pinned_slots.contains(&s))
                && (held_pages(s) > 0
                    || self.trunk_seq[s].seq_len > 0
                    || self.mtp_seq[s].seq_len > 0)
        };
        (0..self.max_slots)
            .filter(|&s| is_eligible(s, true))
            .max_by_key(|&s| held_pages(s))
            .or_else(|| {
                (0..self.max_slots)
                    .filter(|&s| is_eligible(s, false))
                    .max_by_key(|&s| held_pages(s))
            })
    }

    /// Pure-CPU eviction loop used by unit tests and scheduler planning: resets idle/stale
    /// slots until `pool.free_pages() >= min_free_pages` or no evictable idle slot remains.
    pub fn evict_idle_for_pages(
        &mut self,
        active_slots: &[usize],
        live_pinned_slots: &[usize],
        keep_slots: &[usize],
        min_free_pages: usize,
    ) -> Vec<usize> {
        let mut evicted = Vec::new();
        while self.pool.free_pages() < min_free_pages {
            let Some(v) = self.pick_eviction_victim(active_slots, live_pinned_slots, keep_slots)
            else {
                break;
            };
            self.reset_slot(v);
            evicted.push(v);
        }
        evicted
    }

    /// Find the idle warm slot with the longest **exact-reusable** token prefix match against `prompt`.
    /// Because Gated DeltaNet (GDP) recurrent states cannot rewind past `trunk_seq[slot].seq_len`,
    /// a slot is only reusable when `common == trunk_seq[slot].seq_len` (and strictly `< prompt.len()`
    /// so at least 1 token is freshly evaluated to produce logits and `last_h`).
    /// `key` names the adapters the caller will prefill with; state built under others is skipped.
    pub fn find_best_prefix_slot(&self, prompt: &[u32], key: &PrefixKey) -> Option<(usize, usize)> {
        if prompt.len() < 2 {
            return None;
        }
        let mut best: Option<(usize, usize)> = None;
        for (slot, hist) in self.token_history.iter().enumerate() {
            if self.active[slot] || hist.is_empty() || !self.prefix_key[slot].serves(key) {
                continue;
            }
            let slot_len = self.trunk_seq[slot].seq_len;
            if slot_len < PAGE_TOKENS || slot_len >= prompt.len() || hist.len() < slot_len {
                continue;
            }
            if hist[..slot_len] == prompt[..slot_len]
                && best.map_or(true, |(_, bl)| slot_len > bl)
            {
                best = Some((slot, slot_len));
            }
        }
        best
    }

    /// Zero-copy fork of trunk + MTP page tables from `src` to `dst`.
    /// Returns any partial tail pages that require a single GPU page blit.
    /// Atomic across both trunk and MTP sequences.
    pub fn fork_slot_pages(
        &mut self,
        src: usize,
        dst: usize,
        eager_cow_tail: bool,
    ) -> Result<(Option<PageCopyOp>, Option<PageCopyOp>)> {
        ensure!(src < self.max_slots && dst < self.max_slots && src != dst, "invalid fork slots ({src} -> {dst})");
        if eager_cow_tail {
            let need_trunk = usize::from(
                self.trunk_seq[src].pages.len() > self.trunk_seq[src].seq_len / PAGE_TOKENS,
            );
            let need_mtp = usize::from(
                self.mtp_seq[src].pages.len() > self.mtp_seq[src].seq_len / PAGE_TOKENS,
            );
            let reclaim = self.trunk_seq[dst].reclaimable_pages(&self.pool)
                + self.mtp_seq[dst].reclaimable_pages(&self.pool);
            if self.pool.free_pages() + reclaim < need_trunk + need_mtp {
                bail!(
                    "paged KV pool exhausted during slot fork (need {} pages, {} available)",
                    need_trunk + need_mtp,
                    self.pool.free_pages() + reclaim
                );
            }
        }
        let src_trunk = self.trunk_seq[src].clone();
        let trunk_op = src_trunk.fork_into(&mut self.trunk_seq[dst], &mut self.pool, eager_cow_tail)?;
        let src_mtp = self.mtp_seq[src].clone();
        let mtp_op = src_mtp.fork_into(&mut self.mtp_seq[dst], &mut self.pool, eager_cow_tail)?;
        if self.mtp_in_trunk_pages {
            // `fork_into` copies the length only along with pages, and here the pages are the trunk's.
            self.mtp_seq[dst].seq_len = src_mtp.seq_len;
        }
        // Queued rows live in the source slot's GPU queue; callers flush them before forking.
        self.mtp_queue[dst].clear();
        self.token_history[dst] = self.token_history[src].clone();
        self.prefix_key[dst] = self.prefix_key[src].clone();
        Ok((trunk_op, mtp_op))
    }

    /// Total shared pages (refcount > 1) currently active across slots.
    pub fn shared_page_count(&self) -> usize {
        self.pool.refcounts.iter().filter(|&&rc| rc > 1).count()
    }
}

/// GPU-backed per-slot state pool for NemoChonk-Nano-95B.
pub struct GpuStatePool {
    pub config: NemoChonkConfig,
    pub max_slots: usize,
    pub mgr: SlotPageManager,
    /// Per GDP layer (`0..32`): conv state `[max_slots, K_conv - 1, conv_dim]` BF16.
    pub gdp_conv_states: Vec<Buffer>,
    /// Per GDP layer (`0..32`): recurrent state `[max_slots, H=24, Dv=64, Dk=128]` FP32.
    pub gdp_ssm_states: Vec<Buffer>,
    /// Per GDP layer (`0..32`): verify/tree conv snapshots `[snap_cap, K_conv - 1, conv_dim]` BF16.
    pub gdp_conv_snaps: Vec<Buffer>,
    /// Per GDP layer (`0..32`): verify/tree ssm snapshots `[snap_cap, H, Dv, Dk]` FP32.
    pub gdp_ssm_snaps: Vec<Buffer>,
    pub snap_cap: usize,
    /// Per GDP layer (`0..32`): compact ReplaySSM verify buffers (11x less HBM traffic than full snaps!).
    pub gdp_replay_conv_raw: Vec<Buffer>, // [replay_cap, conv_dim] BF16
    pub gdp_replay_k: Vec<Buffer>,        // [replay_cap, d_k] FP32 (bit-exact Householder-3 replay!)
    pub gdp_replay_v: Vec<Buffer>,        // [replay_cap, d_v] BF16
    pub gdp_replay_g: Vec<Buffer>,        // [replay_cap, H]   FP32
    pub gdp_replay_beta: Vec<Buffer>,     // [replay_cap, R*H] FP32
    pub replay_cap: usize,
    /// Shared physical paged KV pool for all 8 trunk DSA + 1 MTP DSA layers (`FP16`).
    pub k_pool: Buffer,
    pub v_pool: Buffer,
    pub idx_pool: Buffer,
    /// GPU page table `[max_slots, max_pages_per_slot]` U32 (trunk DSA).
    pub trunk_page_table_buf: Buffer,
    /// GPU page table `[max_slots, max_pages_per_slot]` U32 (MTP DSA).
    pub mtp_page_table_buf: Buffer,
    /// Last trunk normed hidden state per slot `[max_slots, hidden]` BF16 (feeds MTP step 0).
    pub mtp_last_hidden: Buffer,
    /// Hidden rows waiting for their MTP pass, `[max_slots, MTP_QUEUE_ROWS, hidden]` BF16.
    pub mtp_queue_hidden: Buffer,
    pub conv_slot_bytes: usize,
    pub ssm_slot_bytes: usize,
    pub kv_page_bytes: usize,
    pub idx_page_bytes: usize,
}

impl GpuStatePool {
    pub fn new(
        ctx: &MetalContext,
        config: &NemoChonkConfig,
        max_slots: usize,
        max_context: usize,
        max_phys_pages: usize,
    ) -> Result<Self> {
        ensure!(max_slots >= 1, "max_slots must be >= 1");
        let num_gdp = config.num_gdp_layers();
        let num_dsa_total = config.total_dsa_layers_with_mtp();
        // Tree snapshots stay capped at MAX_TREE_NODES.max(max_slots * 2) (<= 454 MB), while compact
        // ReplaySSM buffers cover wide BurstEdit verify up to MAX_VERIFY_T=32 (~82 MB across 32 layers)!
        let snap_cap = MAX_TREE_NODES.max(max_slots * 2);
        let replay_cap = MAX_VERIFY_T.max(max_slots * 2);

        let conv_slot_bytes = (config.gdp.conv_kernel_size - 1) * config.gdp.conv_dim() * 2;
        let ssm_slot_bytes =
            config.gdp.n_v_heads * config.gdp.v_head_dim * config.gdp.qk_head_dim * 4;
        let replay_conv_row_bytes = config.gdp.conv_dim() * 2;
        let replay_k_row_bytes = config.gdp.d_k() * 4;
        let replay_v_row_bytes = config.gdp.d_v() * 2;
        let replay_g_row_bytes = config.gdp.n_v_heads * 4;
        let replay_beta_row_bytes = config.gdp.num_householder * config.gdp.n_v_heads * 4;

        let mut gdp_conv_states = Vec::with_capacity(num_gdp);
        let mut gdp_ssm_states = Vec::with_capacity(num_gdp);
        let mut gdp_conv_snaps = Vec::with_capacity(num_gdp);
        let mut gdp_ssm_snaps = Vec::with_capacity(num_gdp);
        let mut gdp_replay_conv_raw = Vec::with_capacity(num_gdp);
        let mut gdp_replay_k = Vec::with_capacity(num_gdp);
        let mut gdp_replay_v = Vec::with_capacity(num_gdp);
        let mut gdp_replay_g = Vec::with_capacity(num_gdp);
        let mut gdp_replay_beta = Vec::with_capacity(num_gdp);
        for _ in 0..num_gdp {
            gdp_conv_states.push(ctx.alloc_private(max_slots * conv_slot_bytes)?);
            gdp_ssm_states.push(ctx.alloc_private(max_slots * ssm_slot_bytes)?);
            gdp_conv_snaps.push(ctx.alloc_private(snap_cap * conv_slot_bytes)?);
            gdp_ssm_snaps.push(ctx.alloc_private(snap_cap * ssm_slot_bytes)?);
            gdp_replay_conv_raw.push(ctx.alloc_private(replay_cap * replay_conv_row_bytes)?);
            gdp_replay_k.push(ctx.alloc_private(replay_cap * replay_k_row_bytes)?);
            gdp_replay_v.push(ctx.alloc_private(replay_cap * replay_v_row_bytes)?);
            gdp_replay_g.push(ctx.alloc_private(replay_cap * replay_g_row_bytes)?);
            gdp_replay_beta.push(ctx.alloc_private(replay_cap * replay_beta_row_bytes)?);
        }

        let kv_page_bytes = num_dsa_total * PAGE_TOKENS * config.head_dim * 2;
        let idx_page_bytes = num_dsa_total * PAGE_TOKENS * config.dsa.head_dim * 2;
        let k_pool = ctx.alloc_private(max_phys_pages * kv_page_bytes)?;
        let v_pool = ctx.alloc_private(max_phys_pages * kv_page_bytes)?;
        let idx_pool = ctx.alloc_private(max_phys_pages * idx_page_bytes)?;

        let mgr = SlotPageManager::new(max_slots, max_context, max_phys_pages);
        let pt_bytes = max_slots * mgr.max_pages_per_slot * 4;
        let trunk_page_table_buf = ctx.alloc_shared(pt_bytes)?;
        let mtp_page_table_buf = ctx.alloc_shared(pt_bytes)?;
        let mtp_last_hidden = ctx.alloc_private(max_slots * config.hidden_size * 2)?;
        let mtp_queue_hidden = ctx.alloc_private(max_slots * MTP_QUEUE_ROWS * config.hidden_size * 2)?;

        Ok(Self {
            config: config.clone(),
            max_slots,
            mgr,
            gdp_conv_states,
            gdp_ssm_states,
            gdp_conv_snaps,
            gdp_ssm_snaps,
            snap_cap,
            gdp_replay_conv_raw,
            gdp_replay_k,
            gdp_replay_v,
            gdp_replay_g,
            gdp_replay_beta,
            replay_cap,
            k_pool,
            v_pool,
            idx_pool,
            trunk_page_table_buf,
            mtp_page_table_buf,
            mtp_last_hidden,
            mtp_queue_hidden,
            conv_slot_bytes,
            ssm_slot_bytes,
            kv_page_bytes,
            idx_page_bytes,
        })
    }

    /// Sync CPU page tables for `slot` into unified GPU page-table buffers.
    pub fn sync_page_tables(&self, slot: usize) {
        let stride = self.mgr.max_pages_per_slot;
        let t_slice = buf_as_mut_slice::<u32>(&self.trunk_page_table_buf, self.max_slots * stride);
        let dst_t = &mut t_slice[slot * stride..(slot + 1) * stride];
        debug_assert!(
            self.mgr.trunk_seq[slot].pages.len() <= stride,
            "trunk page table overflow: {} > {stride}",
            self.mgr.trunk_seq[slot].pages.len()
        );
        for (i, &p) in self.mgr.trunk_seq[slot].pages.iter().take(stride).enumerate() {
            dst_t[i] = p;
        }
        let m_slice = buf_as_mut_slice::<u32>(&self.mtp_page_table_buf, self.max_slots * stride);
        let dst_m = &mut m_slice[slot * stride..(slot + 1) * stride];
        debug_assert!(
            self.mgr.mtp_pages(slot).len() <= stride,
            "mtp page table overflow: {} > {stride}",
            self.mgr.mtp_pages(slot).len()
        );
        for (i, &p) in self.mgr.mtp_pages(slot).iter().take(stride).enumerate() {
            dst_m[i] = p;
        }
    }

    /// Reset a slot's GDP recurrent states to zero + release its KV pages.
    pub fn reset_slot(&mut self, ctx: &MetalContext, slot: usize) -> Result<()> {
        ensure!(slot < self.max_slots, "slot {slot} out of bounds");
        self.mgr.reset_slot(slot);
        let mut zeroes: Vec<(&Buffer, usize, usize)> = Vec::with_capacity(self.gdp_conv_states.len() * 2);
        for (cb, sb) in self.gdp_conv_states.iter().zip(self.gdp_ssm_states.iter()) {
            zeroes.push((cb, slot * self.conv_slot_bytes, self.conv_slot_bytes));
            zeroes.push((sb, slot * self.ssm_slot_bytes, self.ssm_slot_bytes));
        }
        ctx.blit_zero_many(&zeroes)?;
        self.sync_page_tables(slot);
        Ok(())
    }

    /// **Zero-copy GPU prefix fork** (`src -> dst`) in `<1ms`!
    ///
    /// - Shares all full DSA KV + indexer pages with O(1) refcount retains (`0` bytes copied).
    /// - Blits at most 1 partial tail page (`<= 720 KB`) + all 32 GDP recurrent states (`28.4 MB`)
    ///   in ONE batched `MTLBlitCommandEncoder`.
    pub fn fork_slot(&mut self, ctx: &MetalContext, src: usize, dst: usize) -> Result<()> {
        let (trunk_cow, mtp_cow) = self.mgr.fork_slot_pages(src, dst, true)?;
        let mut copies: Vec<(&Buffer, usize, &Buffer, usize, usize)> =
            Vec::with_capacity(self.gdp_conv_states.len() * 2 + 8);

        for (cb, sb) in self.gdp_conv_states.iter().zip(self.gdp_ssm_states.iter()) {
            copies.push((
                cb,
                src * self.conv_slot_bytes,
                cb,
                dst * self.conv_slot_bytes,
                self.conv_slot_bytes,
            ));
            copies.push((
                sb,
                src * self.ssm_slot_bytes,
                sb,
                dst * self.ssm_slot_bytes,
                self.ssm_slot_bytes,
            ));
        }

        // Copy last trunk hidden state for MTP
        let h_bytes = self.config.hidden_size * 2;
        copies.push((
            &self.mtp_last_hidden,
            src * h_bytes,
            &self.mtp_last_hidden,
            dst * h_bytes,
            h_bytes,
        ));

        for op in [trunk_cow, mtp_cow].into_iter().flatten() {
            let src_kv = op.src_page as usize * self.kv_page_bytes;
            let dst_kv = op.dst_page as usize * self.kv_page_bytes;
            copies.push((&self.k_pool, src_kv, &self.k_pool, dst_kv, self.kv_page_bytes));
            copies.push((&self.v_pool, src_kv, &self.v_pool, dst_kv, self.kv_page_bytes));
            let src_ix = op.src_page as usize * self.idx_page_bytes;
            let dst_ix = op.dst_page as usize * self.idx_page_bytes;
            copies.push((&self.idx_pool, src_ix, &self.idx_pool, dst_ix, self.idx_page_bytes));
        }

        ctx.blit_copy_regions(&copies)?;
        self.sync_page_tables(dst);
        Ok(())
    }

    /// Ensure slot has writable KV capacity for `add_tokens` (performing COW blit if tail is shared).
    /// Strictly enforces `max_context` and `max_pages_per_slot` so page tables can never overflow.
    pub fn prepare_append_trunk(
        &mut self,
        ctx: &MetalContext,
        slot: usize,
        add_tokens: usize,
    ) -> Result<()> {
        if let Some(op) = self.mgr.prepare_append_trunk_bounded(slot, add_tokens)? {
            self.blit_single_page_copy(ctx, op)?;
        }
        self.sync_page_tables(slot);
        Ok(())
    }

    pub fn prepare_append_mtp(
        &mut self,
        ctx: &MetalContext,
        slot: usize,
        add_tokens: usize,
    ) -> Result<()> {
        if let Some(op) = self.mgr.prepare_append_mtp_bounded(slot, add_tokens)? {
            self.blit_single_page_copy(ctx, op)?;
        }
        self.sync_page_tables(slot);
        Ok(())
    }

    fn blit_single_page_copy(&self, ctx: &MetalContext, op: PageCopyOp) -> Result<()> {
        let sk = op.src_page as usize * self.kv_page_bytes;
        let dk = op.dst_page as usize * self.kv_page_bytes;
        let si = op.src_page as usize * self.idx_page_bytes;
        let di = op.dst_page as usize * self.idx_page_bytes;
        ctx.blit_copy_regions(&[
            (&self.k_pool, sk, &self.k_pool, dk, self.kv_page_bytes),
            (&self.v_pool, sk, &self.v_pool, dk, self.kv_page_bytes),
            (&self.idx_pool, si, &self.idx_pool, di, self.idx_page_bytes),
        ])
    }

    /// Exact partial MTP rollback for `slot` when `accepted < num_drafts` out of `1 + num_drafts` verified tokens.
    /// Restores GDP conv + SSM states from snapshot index `accepted` (plus optional `mtp_last_hidden` copy)
    /// in ONE single async blit encoder (ZERO CPU-GPU stall!) and trims DSA KV pages!
    #[allow(clippy::too_many_arguments)]
    pub fn rollback_mtp_partial(
        &mut self,
        ctx: &MetalContext,
        slot: usize,
        batch_idx: usize,
        batch_size: usize,
        accepted: usize,
        num_drafts: usize,
        extra_copy: Option<(&Buffer, usize, &Buffer, usize, usize)>,
    ) -> Result<()> {
        let trim_n = num_drafts.saturating_sub(accepted);
        if trim_n == 0 {
            return Ok(());
        }
        if accepted > num_drafts {
            bail!("invalid MTP rollback: accepted={accepted} > num_drafts={num_drafts}");
        }
        let mut copies: Vec<(&Buffer, usize, &Buffer, usize, usize)> =
            Vec::with_capacity(self.gdp_conv_states.len() * 2 + 1);
        let snap_elem = accepted * batch_size + batch_idx;
        ensure!(
            snap_elem < self.snap_cap,
            "GDP snapshot index {snap_elem} exceeds snap_cap {}",
            self.snap_cap
        );
        for i in 0..self.gdp_conv_states.len() {
            copies.push((
                &self.gdp_conv_snaps[i],
                snap_elem * self.conv_slot_bytes,
                &self.gdp_conv_states[i],
                slot * self.conv_slot_bytes,
                self.conv_slot_bytes,
            ));
            copies.push((
                &self.gdp_ssm_snaps[i],
                snap_elem * self.ssm_slot_bytes,
                &self.gdp_ssm_states[i],
                slot * self.ssm_slot_bytes,
                self.ssm_slot_bytes,
            ));
        }
        if let Some(ec) = extra_copy {
            copies.push(ec);
        }
        let _ = ctx.blit_copy_regions_async(&copies)?;
        self.mgr.trunk_seq[slot].trim_tail(&mut self.mgr.pool, trim_n);
        self.sync_page_tables(slot);
        Ok(())
    }

    /// Commit the winning leaf of a speculative tree verify:
    /// copies ONLY `snap[winning_leaf]` -> `slot` across all 32 GDP layers in ONE blit encoder!
    pub fn commit_tree_leaf_gdp(
        &mut self,
        ctx: &MetalContext,
        slot: usize,
        winning_leaf: usize,
    ) -> Result<()> {
        if let Some(cb) = self.commit_tree_leaf_gdp_async(ctx, slot, winning_leaf)? {
            cb.waitUntilCompleted();
        }
        Ok(())
    }

    /// Async variant of `commit_tree_leaf_gdp`: submits the 32-layer GDP state blit onto the
    /// FIFO `MTLCommandQueue` WITHOUT blocking the CPU, eliminating ~0.35ms sync stall per round!
    pub fn commit_tree_leaf_gdp_async(
        &mut self,
        ctx: &MetalContext,
        slot: usize,
        winning_leaf: usize,
    ) -> Result<Option<crate::metal::CommandBuf>> {
        ensure!(
            winning_leaf < self.snap_cap,
            "winning_leaf {winning_leaf} exceeds snap_cap {}",
            self.snap_cap
        );
        let mut copies: Vec<(&Buffer, usize, &Buffer, usize, usize)> =
            Vec::with_capacity(self.gdp_conv_states.len() * 2);
        for i in 0..self.gdp_conv_states.len() {
            copies.push((
                &self.gdp_conv_snaps[i],
                winning_leaf * self.conv_slot_bytes,
                &self.gdp_conv_states[i],
                slot * self.conv_slot_bytes,
                self.conv_slot_bytes,
            ));
            copies.push((
                &self.gdp_ssm_snaps[i],
                winning_leaf * self.ssm_slot_bytes,
                &self.gdp_ssm_states[i],
                slot * self.ssm_slot_bytes,
                self.ssm_slot_bytes,
            ));
        }
        ctx.blit_copy_regions_async(&copies)
    }

    /// Trim unused KV slots after `dsa_compact_tree_kv` packed `path_len` tokens into `base_pos..base_pos+path_len`.
    pub fn finish_tree_kv_trim(&mut self, slot: usize, base_pos: usize, path_len: usize) {
        let cur_len = self.mgr.trunk_seq[slot].seq_len;
        let target_len = base_pos + path_len;
        if cur_len > target_len {
            self.mgr.trunk_seq[slot].trim_tail(&mut self.mgr.pool, cur_len - target_len);
        } else {
            self.mgr.trunk_seq[slot].seq_len = target_len;
        }
        self.sync_page_tables(slot);
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn paged_prefix_fork_zero_copy_sharing_and_cow_tail() {
        let mut mgr = SlotPageManager::new(4, 4096, 128);

        // Prefill 150 tokens into slot 0 -> 2 full pages (0..128) + 1 partial tail page (128..150)
        assert!(mgr.trunk_seq[0]
            .ensure_capacity_for_append(&mut mgr.pool, 150)
            .unwrap()
            .is_none());
        mgr.trunk_seq[0].seq_len = 150;
        mgr.token_history[0] = (0..150u32).collect();
        assert_eq!(mgr.trunk_seq[0].pages.len(), 3);
        assert_eq!(mgr.pool.used_pages(), 3);

        // Zero-copy fork slot 0 -> slot 1, 2, 3 (eager COW tail so lanes can immediately decode in parallel!)
        for dst in 1..4 {
            let (trunk_cow, _) = mgr.fork_slot_pages(0, dst, true).unwrap();
            assert!(trunk_cow.is_some(), "partial tail page should COW on eager fork");
            assert_eq!(mgr.trunk_seq[dst].seq_len, 150);
            // Full pages 0 and 1 are shared zero-copy!
            assert_eq!(mgr.trunk_seq[dst].pages[0], mgr.trunk_seq[0].pages[0]);
            assert_eq!(mgr.trunk_seq[dst].pages[1], mgr.trunk_seq[0].pages[1]);
            // Partial tail page is private per lane!
            assert_ne!(mgr.trunk_seq[dst].pages[2], mgr.trunk_seq[0].pages[2]);
        }

        // Total physical pages used for 4 x 150 tokens = 2 shared + 4 private tails = 6 (instead of 12!)
        assert_eq!(mgr.pool.used_pages(), 6);
        assert_eq!(mgr.shared_page_count(), 2);
        assert_eq!(mgr.pool.refcount(mgr.trunk_seq[0].pages[0]), 4);

        // Longest prefix search matches slot 0..3 with 150 tokens when prompt extends it
        let mut probe: Vec<u32> = (0..150).collect();
        probe.push(999);
        let (_, matched) = mgr.find_best_prefix_slot(&probe, &PrefixKey::Base).unwrap();
        assert_eq!(matched, 150);

        // Partial rollback on slot 1 trims cleanly and releases pages when all slots clear
        mgr.trunk_seq[1].trim_tail(&mut mgr.pool, 30);
        assert_eq!(mgr.trunk_seq[1].seq_len, 120);
        assert_eq!(mgr.trunk_seq[1].pages.len(), 2);
        assert_eq!(mgr.pool.used_pages(), 5);

        for s in 0..4 {
            mgr.reset_slot(s);
        }
        assert_eq!(mgr.pool.used_pages(), 0);
        assert_eq!(mgr.pool.free_pages(), 128);
    }

    #[test]
    fn mtp_tree_page_boundary_append_and_trim_preserves_page_invariant() {
        let mut mgr = SlotPageManager::new(2, 512, 32);
        // Advance slot 0 to pos0 = 62 (2 tokens before page boundary 64)
        mgr.mtp_seq[0]
            .ensure_capacity_for_append(&mut mgr.pool, 62)
            .unwrap();
        mgr.mtp_seq[0].seq_len = 62;
        assert_eq!(mgr.mtp_seq[0].pages.len(), 1);

        // SpecTree reserves 5 positions (62..67 -> crosses page boundary -> allocates page 1!)
        mgr.mtp_seq[0]
            .ensure_capacity_for_append(&mut mgr.pool, 5)
            .unwrap();
        assert_eq!(mgr.mtp_seq[0].pages.len(), 2);

        // Commit only root (pos0 + 1 = 63) and trim 4 speculative slots -> page 1 MUST be freed!
        mgr.mtp_seq[0].seq_len = 62 + 5;
        mgr.mtp_seq[0].trim_tail(&mut mgr.pool, 4);
        assert_eq!(mgr.mtp_seq[0].seq_len, 63);
        assert_eq!(mgr.mtp_seq[0].pages.len(), 1);
        assert_eq!(mgr.pool.used_pages(), 1);

        // Fork at pos 63 with lazy COW then append -> tail_idx MUST target page 0, never OOB!
        let (_, _) = mgr.fork_slot_pages(0, 1, false).unwrap();
        let cow = mgr.mtp_seq[1]
            .ensure_capacity_for_append(&mut mgr.pool, 5)
            .unwrap();
        assert!(cow.is_some());
        assert_eq!(mgr.mtp_seq[1].pages.len(), 2);
        mgr.reset_slot(0);
        mgr.reset_slot(1);
        assert_eq!(mgr.pool.used_pages(), 0);
    }

    #[test]
    fn cow_append_exhaustion_is_atomic_across_945_grid_cases() {
        // Reproduces and verifies the exact 945-case Z3/Verdict matrix (including seq_len=63,
        // shared tail page, add_tokens=5 with only 1 free page remaining):
        // On Err, pages/refcounts/free_list MUST remain untouched, and a smaller retry MUST still
        // emit Some(PageCopyOp) so shared data is never overwritten or skipped.
        let caps = [1usize, 2, 3, 4, 5, 6, 7];
        let seq_lens = [1usize, 32, 62, 63, 64, 65, 96, 127, 128];
        let add_sizes = [0usize, 1, 2, 4, 5, 8, 16, 32, 63, 64, 65, 100, 128, 129, 192];
        let mut tested = 0usize;
        let mut failed_safely = 0usize;

        for &cap in &caps {
            for &seq_len in &seq_lens {
                for &add in &add_sizes {
                    tested += 1;
                    let init_pages = seq_len.div_ceil(PAGE_TOKENS);
                    if cap < init_pages {
                        continue;
                    }
                    let mut pool = PagePoolAllocator::new(cap);
                    let mut src = PagedSequence::default();
                    src.ensure_capacity_for_append(&mut pool, seq_len).unwrap();
                    src.seq_len = seq_len;

                    // Lazy fork shares the tail page (refcount == 2) when seq_len % 64 != 0.
                    let mut dst = PagedSequence::default();
                    src.fork_into(&mut dst, &mut pool, false).unwrap();

                    let before_pages = dst.pages.clone();
                    let before_rc = pool.refcounts.clone();
                    let before_free = pool.free_pages();

                    match dst.ensure_capacity_for_append(&mut pool, add) {
                        Ok(cow_op) => {
                            let expected_cow = add > 0 && seq_len % PAGE_TOKENS != 0;
                            assert_eq!(cow_op.is_some(), expected_cow);
                            assert_eq!(dst.pages.len(), (seq_len + add).div_ceil(PAGE_TOKENS));
                        }
                        Err(_) => {
                            failed_safely += 1;
                            // Strict transactional invariant: ZERO mutation on failure!
                            assert_eq!(dst.pages, before_pages, "cap={cap} seq={seq_len} add={add}");
                            assert_eq!(pool.refcounts, before_rc, "cap={cap} seq={seq_len} add={add}");
                            assert_eq!(pool.free_pages(), before_free);

                            // If 1 free page existed and tail was partial, a 1-token retry MUST
                            // still return Some(PageCopyOp) rather than silently skipping copy!
                            if before_free >= 1 && seq_len % PAGE_TOKENS != 0 {
                                let retry = dst.ensure_capacity_for_append(&mut pool, 1).unwrap();
                                assert!(
                                    retry.is_some(),
                                    "retry after failed append skipped COW blit (cap={cap} seq={seq_len} add={add})"
                                );
                            }
                        }
                    }
                }
            }
        }
        assert_eq!(tested, 945);
        assert!(failed_safely > 0);
    }

    #[test]
    fn find_best_prefix_slot_prefers_exact_checkpoint_over_diverged_longer_slot() {
        let mut mgr = SlotPageManager::new(4, 1024, 64);

        // Slot 0: finished Turn 1 with 128 prompt tokens + 32 [THINK] tokens (seq_len = 160).
        mgr.trunk_seq[0]
            .ensure_capacity_for_append(&mut mgr.pool, 160)
            .unwrap();
        mgr.trunk_seq[0].seq_len = 160;
        let mut h0: Vec<u32> = (10..138).collect();
        h0.extend(9000..9032); // [THINK] tokens stripped on Turn 2
        mgr.token_history[0] = h0;

        // Slot 3: prompt-end checkpoint saved before decode (seq_len = 128).
        mgr.trunk_seq[3]
            .ensure_capacity_for_append(&mut mgr.pool, 128)
            .unwrap();
        mgr.trunk_seq[3].seq_len = 128;
        mgr.token_history[3] = (10..138).collect();

        // Turn 2 prompt extends the 128-token prefix with stripped assistant call + tool output.
        let mut turn2: Vec<u32> = (10..138).collect();
        turn2.extend(500..540);

        let hit = mgr.find_best_prefix_slot(&turn2, &PrefixKey::Base);
        assert_eq!(hit, Some((3, 128)));

        // The same tokens built under an adapter are different state.
        let adapter = PrefixKey::new(0, &[(0, 1.0)]);
        assert_eq!(mgr.find_best_prefix_slot(&turn2, &adapter), None);
        mgr.prefix_key[3] = adapter.clone();
        assert_eq!(mgr.find_best_prefix_slot(&turn2, &PrefixKey::Base), None);
        assert_eq!(mgr.find_best_prefix_slot(&turn2, &adapter), Some((3, 128)));
    }

    #[test]
    fn context_window_hard_bounds_prevent_512_page_overflow_on_trunk_and_mtp() {
        // Reproduces exact OS22 scenario: 4 slots x 32K context (max_pages_per_slot = 512),
        // prompt 30,781 tokens + decode up to 32,768 + MTP-3 / tree-5 overflow attempts.
        let max_ctx = 32_768usize;
        let mut mgr = SlotPageManager::new(4, max_ctx, 2048);
        assert_eq!(mgr.max_pages_per_slot, 512);

        // Prefill 30,781 trunk tokens and 30,780 MTP tokens.
        mgr.prepare_append_trunk_bounded(0, 30_781).unwrap();
        mgr.trunk_seq[0].seq_len = 30_781;
        mgr.prepare_append_mtp_bounded(0, 30_780).unwrap();
        mgr.mtp_seq[0].seq_len = 30_780;

        // Decode up to 32,766 (2 tokens remaining).
        let delta = 32_766 - 30_781;
        mgr.prepare_append_trunk_bounded(0, delta).unwrap();
        mgr.trunk_seq[0].seq_len = 32_766;
        mgr.prepare_append_mtp_bounded(0, delta).unwrap();
        mgr.mtp_seq[0].seq_len = 32_765;

        // Attempting MTP-3 verify (+4 trunk, +3 mtp) at 32,766 MUST fail atomically (zero page growth).
        let pages_t_before = mgr.trunk_seq[0].pages.len();
        let pages_m_before = mgr.mtp_seq[0].pages.len();
        let free_before = mgr.pool.free_pages();
        assert!(mgr.check_slot_context_room(0, 4, 3).is_err());
        assert!(mgr.prepare_append_trunk_bounded(0, 4).is_err());
        assert!(mgr.prepare_append_mtp_bounded(0, 4).is_err());
        assert_eq!(mgr.trunk_seq[0].pages.len(), pages_t_before);
        assert_eq!(mgr.mtp_seq[0].pages.len(), pages_m_before);
        assert_eq!(mgr.pool.free_pages(), free_before);

        // Reaching exact 32,768 (512 pages) succeeds cleanly; +1 past 32,768 fails atomically.
        mgr.prepare_append_trunk_bounded(0, 2).unwrap();
        mgr.trunk_seq[0].seq_len = 32_768;
        mgr.prepare_append_mtp_bounded(0, 3).unwrap();
        mgr.mtp_seq[0].seq_len = 32_768;
        assert_eq!(mgr.trunk_seq[0].pages.len(), 512);
        assert_eq!(mgr.mtp_seq[0].pages.len(), 512);
        assert!(mgr.prepare_append_trunk_bounded(0, 1).is_err());
        assert!(mgr.prepare_append_mtp_bounded(0, 1).is_err());
        assert_eq!(mgr.trunk_seq[0].pages.len(), 512);
        assert_eq!(mgr.mtp_seq[0].pages.len(), 512);
    }

    #[test]
    fn idle_and_stale_slot_eviction_reclaims_trunk_and_mtp_pages_across_large_requests() {
        // Reproduces exact live exhaustion: 4 slots x 32K on a tight 2048-page pool across
        // 4 sequential large (~24K) requests with both trunk + MTP pages, stale fork pins,
        // and an orphaned slot whose pages were allocated with seq_len == 0.
        let mut mgr = SlotPageManager::new(4, 32_768, 2048);

        // Request 1 on slot 0 (24,000 trunk + 24,000 MTP = 750 pages).
        mgr.prepare_append_trunk_bounded(0, 24_000).unwrap();
        mgr.trunk_seq[0].seq_len = 24_000;
        mgr.prepare_append_mtp_bounded(0, 24_000).unwrap();
        mgr.mtp_seq[0].seq_len = 24_000;

        // Request 2 on slot 1 (24,000 trunk + 24,000 MTP = 750 pages; 548 pages free).
        mgr.prepare_append_trunk_bounded(1, 24_000).unwrap();
        mgr.trunk_seq[1].seq_len = 24_000;
        mgr.prepare_append_mtp_bounded(1, 24_000).unwrap();
        mgr.mtp_seq[1].seq_len = 24_000;

        // Orphaned/cancelled slot 2 with 500 pre-allocated pages and seq_len == 0 (48 pages free).
        mgr.prepare_append_trunk_bounded(2, 16_000).unwrap();
        mgr.prepare_append_mtp_bounded(2, 16_000).unwrap();
        assert_eq!(mgr.pool.free_pages(), 48);

        // Request 3 arrives on slot 3 needing 754 pages (trunk + MTP).
        // Even if slot 0 was previously pinned by an older fork batch, Pass 1 evicts unpinned
        // idle slots (slot 1, slot 2) first, freeing enough pages WITHOUT touching active slot 3!
        let evicted = mgr.evict_idle_for_pages(&[3], &[0], &[3], 754);
        assert!(
            evicted.contains(&1),
            "expected longest unpinned idle slot 1 evicted first, got {evicted:?}"
        );
        assert!(mgr.pool.free_pages() >= 754);
        mgr.prepare_append_trunk_bounded(3, 24_000).unwrap();
        mgr.trunk_seq[3].seq_len = 24_000;
        mgr.prepare_append_mtp_bounded(3, 24_000).unwrap();
        mgr.mtp_seq[3].seq_len = 24_000;

        // Pass 2 fallback: when slot 3 is active and needs 750 more pages (e.g. a 4th large request),
        // even a stale pin on idle slot 0 is evicted safely while active slot 3 stays untouched!
        let evicted2 = mgr.evict_idle_for_pages(&[3], &[0], &[3], 1290);
        assert!(
            evicted2.contains(&0),
            "expected stale-pinned idle slot 0 evicted in Pass 2, got {evicted2:?}"
        );
        assert_eq!(mgr.trunk_seq[3].seq_len, 24_000);
        assert_eq!(mgr.mtp_seq[3].seq_len, 24_000);
        assert_eq!(mgr.pool.free_pages(), 2048 - 750);
    }

    #[test]
    fn mtp_in_trunk_pages_costs_no_pages_and_survives_forks() {
        let mut mgr = SlotPageManager::new(4, 4096, 64);
        mgr.mtp_in_trunk_pages = true;
        assert!(mgr.mtp_pages(0).is_empty());

        // Prefill order used by the engine: MTP capacity first, then trunk.
        mgr.prepare_append_mtp_bounded(0, 149).unwrap();
        mgr.prepare_append_trunk_bounded(0, 150).unwrap();
        mgr.trunk_seq[0].seq_len = 150;
        mgr.mtp_seq[0].seq_len = 149;
        assert_eq!(mgr.pool.used_pages(), 3, "MTP must not allocate its own pages");
        assert_eq!(mgr.mtp_pages(0), mgr.trunk_seq[0].pages.as_slice());

        // A lockstep draft writes pair 149, which already has a page.
        assert_eq!(mgr.prepare_append_mtp_bounded(0, 1).unwrap(), None);
        assert_eq!(mgr.pool.used_pages(), 3);

        // Forks keep the MTP length; the source's queued rows do not follow.
        mgr.mtp_queue[0] = vec![7, 8];
        mgr.mtp_queue[1] = vec![9];
        let (trunk_op, mtp_op) = mgr.fork_slot_pages(0, 1, true).unwrap();
        assert!(trunk_op.is_some() && mtp_op.is_none(), "one shared tail page copy covers both");
        assert_eq!(mgr.mtp_seq[1].seq_len, 149);
        assert!(mgr.mtp_queue[1].is_empty());
        assert_eq!(mgr.mtp_position(1).state(), crate::lane_drafter::MtpState::Open);

        // A chained draft may run past the trunk; the trunk then owns the extra page.
        mgr.trunk_seq[0].seq_len = 192;
        mgr.mtp_seq[0].seq_len = 191;
        mgr.prepare_append_mtp_bounded(0, 3).unwrap();
        assert_eq!(mgr.trunk_seq[0].pages.len(), 4);
        assert!(mgr.mtp_seq[0].pages.is_empty());

        mgr.reset_slot(0);
        mgr.reset_slot(1);
        assert_eq!(mgr.pool.free_pages(), 64);
        assert_eq!(mgr.mtp_position(0), Default::default());
    }

    #[test]
    fn mtp_in_trunk_pages_respects_the_context_limit() {
        let mut mgr = SlotPageManager::new(1, 128, 8);
        mgr.mtp_in_trunk_pages = true;
        mgr.prepare_append_trunk_bounded(0, 128).unwrap();
        mgr.trunk_seq[0].seq_len = 128;
        mgr.mtp_seq[0].seq_len = 127;
        assert!(mgr.prepare_append_mtp_bounded(0, 1).is_ok());
        assert!(mgr.prepare_append_mtp_bounded(0, 2).is_err());
        assert_eq!(mgr.pool.used_pages(), 2);
    }
}
