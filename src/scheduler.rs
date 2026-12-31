//! Continuous-batching multi-slot scheduler (`B=1..8`), GPU prefix cache & `<1ms` prefix fork,
//! MTP prompt priming, 8-node branching tree verification, unchained 12-token `SuffixDrafter`,
//! multi-lane (`B=2..3`) lockstep speculative verify, lossless `T > 0` rejection sampling,
//! hot-reloadable `LearnedDrafter`, online `TraceRecorder`, and 4-way blended LoRA routing.

use std::collections::HashMap;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicU64, AtomicUsize, Ordering};
use std::sync::{Arc, Mutex};
use std::thread;
use std::time::{Duration, Instant, SystemTime, UNIX_EPOCH};

use anyhow::{anyhow, Result};
use para_core::{
    DraftSourceMetrics, DrafterAdapterInfo, LastMetrics, LiveSchedulerMetrics, LiveSlotMetric,
    SpeculativeBreakdown, StreamEvent, SuffixDrafter,
};
use serde::{Deserialize, Serialize};
use serde_json::{json, Value};
use tokio::sync::{mpsc as tokio_mpsc, oneshot};

use crate::ane::AneStatus;
use crate::chat_protocol::{
    render_v15_with_format, resolve_reasoning_budget, StreamTokenAction, ThinkBudgetStream,
};
use crate::checkpoints::{
    checkpoint_budget, first_token_seed, reclaim_step, under_memory_pressure, CheckpointStats,
    GpuCheckpoints, GpuTrailRecorder, PrefixKey, Reclaimed,
};
use crate::config::NemoChonkConfig;
use crate::dflash2::{is_dflash2_lora_file, DFlash2Config, DrafterLoraPatch};
use crate::dflash2_replay::{
    configured_max_disk_bytes, init_recording, is_recording_enabled, ActiveReplayTrace,
    ReplayWriter, MAX_PROMPT_CTX_CAPTURE,
};
use crate::drafter::{hash_prompt_tokens, LearnedDrafterState, TraceEntry, TraceRecorder};
use crate::faults;
use crate::l2_prefix::{
    configured_l2_max_bytes, default_l2_dir, l2_enabled, L2IndexEntry, L2PrefixIndex,
    MAX_L2_TOKENS, MIN_L2_TOKENS,
};
use crate::lane_drafter::{pick_step_drafter, StepDrafter, StepFacts};
use crate::lora::{scale_adapters_per_entry, AdapterCatalog, AdapterPhaseGate, MAX_BLEND_SLOTS};
use crate::model::{
    adaptive_solo_mtp_depth, mtp_depth_for_concurrency, next_solo_mtp_depth, prefill_chunk_size,
    sample_from_logits, ChonkEngine, SampleParams,
};
use crate::residency::GpuResidency;
use crate::speculate::{
    verify_chain_stochastic, verify_tree_greedy, verify_tree_stochastic, StaticCodingTrie,
    MAX_SUFFIX_DRAFT, MAX_TREE_NODES, MAX_VERIFY_T,
};
use crate::state::{SlotPageManager, PAGE_TOKENS};
use crate::prefill_yield::{self, Turns};
use crate::tekken::TekkenTokenizer;

pub const PREFILL_CHUNK: usize = 512;

fn now_ms() -> u64 {
    SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map(|d| d.as_millis() as u64)
        .unwrap_or(0)
}

/// Scheduled request submitted from the HTTP server into the scheduler thread.
pub struct ScheduledRequest {
    pub req_id: String,
    pub batch_id: Option<String>,
    pub prompt_tokens: Vec<u32>,
    pub max_tokens: usize,
    pub reasoning_budget: Option<usize>,
    pub preclosed_think: bool,
    pub allow_tools: bool,
    pub record_dflash: Option<bool>,
    pub return_state_vec: bool,
    pub cache_history: bool,
    pub sample: SampleParams,
    pub stop_strings: Vec<String>,
    pub adapters: Vec<(usize, f32)>,
    pub adapter_gates: Vec<AdapterPhaseGate>,
    pub adapter_label: Option<String>,
    pub draft_hints: Vec<Vec<u32>>,
    pub tx: tokio_mpsc::UnboundedSender<StreamEvent>,
}

impl ScheduledRequest {
    fn answer_adapters(&self) -> Vec<(usize, f32)> {
        scale_adapters_per_entry(&self.adapters, self.adapter_gates.iter().map(|g| g.answer_scale))
    }

    fn think_base_adapters(&self) -> Vec<(usize, f32)> {
        scale_adapters_per_entry(&self.adapters, self.adapter_gates.iter().map(|g| g.think_scale))
    }

    fn think_adapters(&self, reasoning_tokens: usize) -> Vec<(usize, f32)> {
        scale_adapters_per_entry(
            &self.adapters,
            self.adapter_gates
                .iter()
                .map(|g| g.think_scale_at(reasoning_tokens)),
        )
    }

    fn has_phase_gated_adapter(&self) -> bool {
        !self.adapters.is_empty() && self.adapter_gates.iter().any(|g| g.is_phase_gated())
    }
}

/// Command channel sent to the scheduler worker.
pub enum SchedulerCmd {
    Submit(ScheduledRequest),
    PrimePrefix {
        batch_id: String,
        prompt_tokens: Vec<u32>,
        reply: oneshot::Sender<Result<(usize, usize)>>,
    },
    ReloadAdapters {
        reply: oneshot::Sender<Result<Vec<para_core::AdapterSummary>>>,
    },
    ReloadDrafter {
        path: Option<PathBuf>,
        reply: oneshot::Sender<Result<Value>>,
    },
    ListPrefixes {
        reply: oneshot::Sender<Vec<CachedPrefixInfo>>,
    },
    ClearPrefixes {
        reply: oneshot::Sender<usize>,
    },
    /// macOS is short of memory: release what the checkpoint store holds.
    MemoryPressure,
}

impl SchedulerCmd {
    /// Whether this runs the model. Polling the prefix list must not extend the memory hold.
    fn runs_inference(&self) -> bool {
        matches!(self, Self::Submit(_) | Self::PrimePrefix { .. })
    }
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct CachedPrefixInfo {
    pub slot: usize,
    pub tokens: usize,
    pub mtp_primed_tokens: usize,
    pub shared_pages: usize,
    pub active: bool,
    pub batch_id: Option<String>,
}

#[derive(Default)]
pub struct SchedulerMetrics {
    pub total_requests: AtomicU64,
    pub fork_batches: AtomicU64,
    pub cancelled_requests: AtomicU64,
    pub prefix_forks: AtomicU64,
    pub active_decoding: AtomicUsize,
    pub active_prefilling: AtomicUsize,
    pub queued: AtomicUsize,
    pub prompt_tokens: AtomicU64,
    pub cached_tokens: AtomicU64,
    pub completion_tokens: AtomicU64,
    pub mtp_prompt_primed_tokens: AtomicU64,
    pub mtp_rounds: AtomicU64,
    pub mtp_proposed: AtomicU64,
    pub mtp_accepted: AtomicU64,
    pub tree_rounds: AtomicU64,
    pub tree_proposed: AtomicU64,
    pub tree_accepted: AtomicU64,
    pub suffix_rounds: AtomicU64,
    pub suffix_proposed: AtomicU64,
    pub suffix_accepted: AtomicU64,
    pub hybrid_rounds: AtomicU64,
    pub hybrid_proposed: AtomicU64,
    pub hybrid_accepted: AtomicU64,
    pub multilane_spec_rounds: AtomicU64,
    pub multilane_spec_accepted: AtomicU64,
    /// Steps that advanced two or more lanes without speculation.
    pub multilane_plain_steps: AtomicU64,
    pub l2_files: AtomicUsize,
    pub l2_hits: AtomicU64,
    pub checkpoints: Mutex<CheckpointStats>,
    pub last: Mutex<LastMetrics>,
    pub last_fork_ms: Mutex<f64>,
    pub last_live: Mutex<LiveSchedulerMetrics>,
    pub drafter_adapter: Mutex<Option<DrafterAdapterInfo>>,
    pub gpu_residency: Option<Arc<GpuResidency>>,
}

impl SchedulerMetrics {
    pub fn gpu_residency_json(&self) -> Value {
        match &self.gpu_residency {
            Some(r) => r.snapshot(),
            None => json!({ "state": "off" }),
        }
    }

    pub fn speculative_breakdown(&self) -> SpeculativeBreakdown {
        SpeculativeBreakdown {
            neural: DraftSourceMetrics::from_counts(
                self.mtp_rounds.load(Ordering::Relaxed) + self.tree_rounds.load(Ordering::Relaxed),
                self.mtp_proposed.load(Ordering::Relaxed) + self.tree_proposed.load(Ordering::Relaxed),
                self.mtp_accepted.load(Ordering::Relaxed) + self.tree_accepted.load(Ordering::Relaxed),
            ),
            suffix: DraftSourceMetrics::from_counts(
                self.suffix_rounds.load(Ordering::Relaxed),
                self.suffix_proposed.load(Ordering::Relaxed),
                self.suffix_accepted.load(Ordering::Relaxed),
            ),
            hybrid: DraftSourceMetrics::from_counts(
                self.hybrid_rounds.load(Ordering::Relaxed),
                self.hybrid_proposed.load(Ordering::Relaxed),
                self.hybrid_accepted.load(Ordering::Relaxed),
            ),
        }
    }

    pub fn to_json(&self, max_slots: usize) -> Value {
        let last = self.last.lock().unwrap().clone();
        let mut live = self.last_live.lock().unwrap().clone();
        live.l2_files = self.l2_files.load(Ordering::Relaxed);
        let neural = DraftSourceMetrics::from_counts(
            self.mtp_rounds.load(Ordering::Relaxed),
            self.mtp_proposed.load(Ordering::Relaxed),
            self.mtp_accepted.load(Ordering::Relaxed),
        );
        let tree = DraftSourceMetrics::from_counts(
            self.tree_rounds.load(Ordering::Relaxed),
            self.tree_proposed.load(Ordering::Relaxed),
            self.tree_accepted.load(Ordering::Relaxed),
        );
        let suffix = DraftSourceMetrics::from_counts(
            self.suffix_rounds.load(Ordering::Relaxed),
            self.suffix_proposed.load(Ordering::Relaxed),
            self.suffix_accepted.load(Ordering::Relaxed),
        );
        let hybrid = DraftSourceMetrics::from_counts(
            self.hybrid_rounds.load(Ordering::Relaxed),
            self.hybrid_proposed.load(Ordering::Relaxed),
            self.hybrid_accepted.load(Ordering::Relaxed),
        );
        json!({
            "total_requests": self.total_requests.load(Ordering::Relaxed),
            "fork_batches": self.fork_batches.load(Ordering::Relaxed),
            "cancelled_requests": self.cancelled_requests.load(Ordering::Relaxed),
            "prefix_forks": self.prefix_forks.load(Ordering::Relaxed),
            "last_prefix_fork_ms": *self.last_fork_ms.lock().unwrap(),
            "prompt_tokens": self.prompt_tokens.load(Ordering::Relaxed),
            "cached_tokens": self.cached_tokens.load(Ordering::Relaxed),
            "completion_tokens": self.completion_tokens.load(Ordering::Relaxed),
            "mtp_prompt_primed_tokens": self.mtp_prompt_primed_tokens.load(Ordering::Relaxed),
            "multilane_spec_rounds": self.multilane_spec_rounds.load(Ordering::Relaxed),
            "multilane_spec_accepted": self.multilane_spec_accepted.load(Ordering::Relaxed),
            "multilane_plain_steps": self.multilane_plain_steps.load(Ordering::Relaxed),
            "l2_hits": self.l2_hits.load(Ordering::Relaxed),
            "prefix_checkpoints": *self.checkpoints.lock().unwrap(),
            "max_slots": max_slots,
            "last": last,
            "live": live,
            "drafter_adapter": self.drafter_adapter.lock().unwrap().clone(),
            "gpu_residency": self.gpu_residency_json(),
            "speculative": {
                "neural": neural,
                "tree": tree,
                "suffix": suffix,
                "hybrid": hybrid,
            },
        })
    }
}

/// Handle used by `ChonkBackend` to submit work to either the live Metal engine or CPU mock.
pub struct SchedulerHandle {
    pub cmd_tx: tokio_mpsc::UnboundedSender<SchedulerCmd>,
    pub metrics: Arc<SchedulerMetrics>,
    pub config: NemoChonkConfig,
    pub tokenizer: Arc<TekkenTokenizer>,
    pub catalog: Arc<Mutex<AdapterCatalog>>,
    pub drafter: Arc<Mutex<LearnedDrafterState>>,
    pub traces: Arc<TraceRecorder>,
    pub replay_writer: Arc<ReplayWriter>,
    pub max_slots: usize,
    pub max_context: usize,
    pub max_mtp_depth: usize,
    pub mtp_shortlist_vocab: Option<usize>,
    pub tree_spec_active: bool,
    pub ane_status: AneStatus,
    /// Drafter for steps with 2 to 4 lanes: `mtp`, `dflash2` or `plain`.
    pub lockstep_drafter: &'static str,
    pub is_mock: bool,
}

impl SchedulerHandle {
    /// Start the live Metal 3.2 engine scheduler on a dedicated OS thread.
    #[allow(clippy::too_many_arguments)]
    pub fn spawn_live(
        engine: ChonkEngine,
        tokenizer: Arc<TekkenTokenizer>,
        max_slots: usize,
        max_context: usize,
        max_mtp_depth: usize,
        tree_spec_active: bool,
        mut drafter_state: LearnedDrafterState,
        trace_out: Option<PathBuf>,
        replay_dir: Option<PathBuf>,
        static_trie: Option<Arc<StaticCodingTrie>>,
    ) -> Self {
        let config = engine.config().clone();
        let mtp_shortlist_vocab = engine.shortlist_vocab_size();
        let ane_status = engine.ane_status.clone();
        let initial_adapter_info = engine.dflash2_adapter_info();
        let lockstep_drafter = pick_step_drafter(
            engine.lane_drafter,
            StepFacts {
                lanes: 2,
                has_dflash2: engine.has_dflash2(),
                mtp_ready: max_mtp_depth > 0
                    && engine.weights.mtp.is_some()
                    && (engine.mtp_rides_dflash2() || !engine.dflash2_replaces_mtp()),
            },
        )
        .as_str();
        let catalog = Arc::new(Mutex::new(engine.loras.catalog.clone()));
        let tree_drafts = tree_spec_active && max_mtp_depth >= 2;
        if drafter_state.drafter_active() {
            drafter_state.tree_spec_active = tree_drafts;
        } else {
            drafter_state = LearnedDrafterState::native(tree_drafts);
        }
        let drafter = Arc::new(Mutex::new(drafter_state));
        let traces = Arc::new(TraceRecorder::new(512, trace_out));
        let (resolved_replay_dir, replay_enabled) = init_recording(replay_dir.as_deref());
        let replay_writer = Arc::new(ReplayWriter::new(
            resolved_replay_dir.clone(),
            configured_max_disk_bytes(),
        ));
        if replay_enabled {
            eprintln!(
                "[chonkmetal] DFlash2 .df2span replay recording enabled -> {}",
                resolved_replay_dir.display()
            );
        }
        let metrics = Arc::new(SchedulerMetrics {
            gpu_residency: engine.ctx.residency().cloned(),
            ..Default::default()
        });
        *metrics.drafter_adapter.lock().unwrap() = initial_adapter_info;
        let (cmd_tx, cmd_rx) = tokio_mpsc::unbounded_channel();

        let worker_tok = tokenizer.clone();
        let worker_metrics = metrics.clone();
        let worker_cat = catalog.clone();
        let worker_drafter = drafter.clone();
        let worker_traces = traces.clone();
        let worker_replay = replay_writer.clone();
        watch_memory_pressure(cmd_tx.downgrade(), metrics.clone());

        thread::Builder::new()
            .name("chonkmetal-engine".into())
            .spawn(move || {
                run_live_engine_loop(
                    engine,
                    worker_tok,
                    cmd_rx,
                    worker_metrics,
                    worker_cat,
                    worker_drafter,
                    worker_traces,
                    worker_replay,
                    max_slots,
                    max_mtp_depth,
                    tree_spec_active,
                    static_trie,
                );
            })
            .expect("failed to spawn chonkmetal engine thread");

        Self {
            cmd_tx,
            metrics,
            config,
            tokenizer,
            catalog,
            drafter,
            traces,
            replay_writer,
            max_slots,
            max_context,
            max_mtp_depth,
            mtp_shortlist_vocab,
            tree_spec_active,
            ane_status,
            lockstep_drafter,
            is_mock: false,
        }
    }

    /// Start a 100% CPU-only deterministic mock scheduler (ZERO Metal/GPU calls) for tests.
    #[allow(clippy::too_many_arguments)]
    pub fn spawn_mock(
        config: NemoChonkConfig,
        tokenizer: Arc<TekkenTokenizer>,
        catalog: AdapterCatalog,
        max_slots: usize,
        max_context: usize,
        max_mtp_depth: usize,
        reply_script: Option<Arc<dyn Fn(&ScheduledRequest, &TekkenTokenizer) -> Vec<u32> + Send + Sync>>,
    ) -> Self {
        Self::spawn_mock_with_options(
            config,
            tokenizer,
            catalog,
            max_slots,
            max_context,
            max_mtp_depth,
            true,
            None,
            reply_script,
        )
    }

    #[allow(clippy::too_many_arguments)]
    pub fn spawn_mock_with_options(
        config: NemoChonkConfig,
        tokenizer: Arc<TekkenTokenizer>,
        catalog: AdapterCatalog,
        max_slots: usize,
        max_context: usize,
        max_mtp_depth: usize,
        tree_spec_active: bool,
        trace_out: Option<PathBuf>,
        reply_script: Option<Arc<dyn Fn(&ScheduledRequest, &TekkenTokenizer) -> Vec<u32> + Send + Sync>>,
    ) -> Self {
        let cat_arc = Arc::new(Mutex::new(catalog));
        let drafter = Arc::new(Mutex::new(LearnedDrafterState::native(
            tree_spec_active && max_mtp_depth >= 2,
        )));
        let traces = Arc::new(TraceRecorder::new(512, trace_out));
        let replay_writer = Arc::new(ReplayWriter::new(
            crate::dflash2_replay::default_replay_dir(),
            configured_max_disk_bytes(),
        ));
        let metrics = Arc::new(SchedulerMetrics::default());
        let (cmd_tx, cmd_rx) = tokio_mpsc::unbounded_channel();

        let worker_tok = tokenizer.clone();
        let worker_metrics = metrics.clone();
        let worker_cat = cat_arc.clone();
        let worker_drafter = drafter.clone();
        let worker_traces = traces.clone();

        thread::Builder::new()
            .name("chonkmetal-mock".into())
            .spawn(move || {
                run_mock_cpu_loop(
                    worker_tok,
                    cmd_rx,
                    worker_metrics,
                    worker_cat,
                    worker_drafter,
                    worker_traces,
                    max_slots,
                    max_context,
                    max_mtp_depth,
                    tree_spec_active,
                    reply_script,
                );
            })
            .expect("failed to spawn chonkmetal mock thread");

        Self {
            cmd_tx,
            metrics,
            config,
            tokenizer,
            catalog: cat_arc,
            drafter,
            traces,
            replay_writer,
            max_slots,
            max_context,
            max_mtp_depth,
            mtp_shortlist_vocab: None,
            tree_spec_active,
            ane_status: AneStatus::unsupported("CPU mock"),
            lockstep_drafter: if max_mtp_depth > 0 { "mtp" } else { "plain" },
            is_mock: true,
        }
    }
}

/// Active decoding state for one slot in the continuous batcher.
struct ActiveLane {
    slot: usize,
    req: ScheduledRequest,
    state_vec: Option<Vec<f32>>,
    stream: ThinkBudgetStream,
    suffix: SuffixDrafter,
    recent_tail: Vec<u32>,
    recent_counts: HashMap<u32, u32>,
    rng_state: u64,
    next_tok: u32,
    prompt_tokens: usize,
    cached_tokens: usize,
    generated: usize,
    prefill_ms: f64,
    decode_start: Instant,
    steps: usize,
    peak_lanes: usize,
    mtp_rounds: usize,
    mtp_accepted: usize,
    mtp_accept_ewma: f32,
    mtp_cur_depth: usize,
    mtp_miss_streak: u8,
    tree_rounds: usize,
    tree_accepted: usize,
    suffix_rounds: usize,
    suffix_accepted: usize,
    suffix_burst_cap: usize,
    hybrid_rounds: usize,
    hybrid_accepted: usize,
    force_inject_think_end: bool,
    df2_pending_absorb: Option<(usize, Vec<u32>)>,
    replay_trace: Option<ActiveReplayTrace>,
}

impl ActiveLane {
    #[inline]
    fn should_record_dflash(&self) -> bool {
        self.req.record_dflash.unwrap_or_else(is_recording_enabled)
    }

    fn effective_adapters(&self) -> Vec<(usize, f32)> {
        if self.stream.is_in_think() {
            self.req.think_adapters(self.stream.reasoning_tokens)
        } else {
            self.req.answer_adapters()
        }
    }

    fn has_phase_gated_adapter(&self) -> bool {
        self.req.has_phase_gated_adapter()
    }

    fn phase_adapter_pair(&self) -> (Vec<(usize, f32)>, Vec<(usize, f32)>) {
        (
            self.req.think_adapters(self.stream.reasoning_tokens),
            self.req.answer_adapters(),
        )
    }

    fn record_token(&mut self, tok_id: u32) {
        *self.recent_counts.entry(tok_id).or_insert(0) += 1;
        self.suffix.push_tokens(&[tok_id]);
        self.recent_tail.push(tok_id);
        if self.recent_tail.len() > 24 {
            let drain = self.recent_tail.len() - 16;
            self.recent_tail.drain(0..drain);
        }
    }

    fn check_stop(&self) -> bool {
        if self.req.stop_strings.is_empty() {
            return false;
        }
        self.req
            .stop_strings
            .iter()
            .any(|s| !s.is_empty() && self.stream.visible_text.ends_with(s))
    }

    fn emit_token(&mut self, tok: &TekkenTokenizer, tok_id: u32) -> bool {
        if tok.is_eos(tok_id) {
            return true;
        }
        self.generated += 1;
        self.record_token(tok_id);
        match self.stream.push_token(tok, tok_id) {
            StreamTokenAction::Reasoning(delta) => {
                let _ = self.req.tx.send(StreamEvent::ReasoningDelta(delta, 1));
            }
            StreamTokenAction::Content(delta) => {
                let _ = self.req.tx.send(StreamEvent::Delta(delta, 1));
            }
            StreamTokenAction::ForceCloseThink => {
                self.force_inject_think_end = true;
            }
            StreamTokenAction::Buffered => {}
        }
        self.generated >= self.req.max_tokens || self.check_stop()
    }

    fn finish_and_send(
        mut self,
        finish_reason: &str,
        metrics: &SchedulerMetrics,
        drafter: &Mutex<LearnedDrafterState>,
        traces: &TraceRecorder,
        replay_writer: &ReplayWriter,
    ) {
        let decode_ms = self.decode_start.elapsed().as_secs_f64() * 1000.0;
        let (full_text, reasoning_text, tool_calls) = self.stream.finish();
        let reason = if tool_calls.is_some() && finish_reason == "stop" {
            "tool_calls"
        } else {
            finish_reason
        };
        let mean_accept = if self.steps > 0 {
            self.generated as f64 / self.steps as f64
        } else {
            1.0
        };
        let dec_tps = if decode_ms > 0.0 && self.generated > 1 {
            (self.generated - 1) as f64 / (decode_ms / 1000.0)
        } else {
            0.0
        };
        let prompt_tps = if self.prefill_ms > 0.0 {
            self.prompt_tokens.saturating_sub(self.cached_tokens) as f64 / (self.prefill_ms / 1000.0)
        } else {
            0.0
        };
        metrics
            .completion_tokens
            .fetch_add(self.generated as u64, Ordering::Relaxed);
        *metrics.last.lock().unwrap() = LastMetrics {
            tps: dec_tps,
            prompt_tps,
            mean_accept,
            context_tokens: self.prompt_tokens + self.generated,
            cached_tokens: self.cached_tokens,
            prefill_ms: self.prefill_ms,
            decode_ms,
            speculative: metrics.speculative_breakdown(),
        };

        let ratio = |acc: usize, r: usize| -> f64 {
            if r > 0 {
                ((acc as f64 / r as f64) * 100.0).round() / 100.0
            } else {
                0.0
            }
        };
        let drafter_kind = drafter.lock().unwrap().kind.as_str().to_string();
        traces.record(TraceEntry {
            ts_ms: now_ms(),
            req_id: self.req.req_id.clone(),
            prompt_hash: hash_prompt_tokens(&self.req.prompt_tokens),
            prompt_tokens: self.prompt_tokens,
            cached_tokens: self.cached_tokens,
            completion_tokens: self.generated,
            active_lanes: self.peak_lanes.max(1),
            mtp_al: ratio(self.mtp_accepted, self.mtp_rounds),
            tree_al: ratio(self.tree_accepted, self.tree_rounds),
            suffix_al: ratio(self.suffix_accepted, self.suffix_rounds),
            hybrid_al: ratio(self.hybrid_accepted, self.hybrid_rounds),
            drafter_kind,
            adapter: self.req.adapter_label.clone(),
        });

        if let Some(tr) = self.replay_trace.take() {
            if tr.is_worth_saving() {
                replay_writer.submit(tr.into_span(mean_accept));
            }
        }

        let _ = self.req.tx.send(StreamEvent::Done {
            finish_reason: reason.to_string(),
            state_vec: self.state_vec,
            full_text,
            reasoning_text,
            tool_calls,
            prompt_tokens: self.prompt_tokens,
            cached_tokens: self.cached_tokens,
            completion_tokens: self.generated,
            reasoning_tokens: self.stream.reasoning_tokens,
            prefill_ms: self.prefill_ms,
            decode_ms,
            mean_accept,
        });
    }
}

fn pick_free_slot(
    max_slots: usize,
    active: &[ActiveLane],
    pinned_slots: &HashMap<String, usize>,
    mgr: &SlotPageManager,
    preferred_src: Option<usize>,
    protected_cache_slot: Option<usize>,
) -> Option<usize> {
    let is_busy = |s: usize| active.iter().any(|l| l.slot == s);
    let is_pinned = |s: usize| pinned_slots.values().any(|&p| p == s);
    // 1. Prefer an empty idle non-pinned slot that isn't the warm prefix source.
    if let Some(s) = (0..max_slots).find(|&s| {
        !is_busy(s)
            && !is_pinned(s)
            && Some(s) != preferred_src
            && mgr.trunk_seq[s].seq_len == 0
    }) {
        return Some(s);
    }
    // 2. Next prefer the shortest idle non-pinned slot other than `preferred_src` and
    //    `protected_cache_slot` so long multi-turn checkpoints survive parallel review batches.
    if let Some(s) = (0..max_slots)
        .filter(|&s| {
            !is_busy(s)
                && !is_pinned(s)
                && Some(s) != preferred_src
                && Some(s) != protected_cache_slot
        })
        .min_by_key(|&s| mgr.trunk_seq[s].seq_len)
    {
        return Some(s);
    }
    // 3. Reuse `preferred_src` itself (zero-copy same-slot continuation!) if idle and unpinned.
    if let Some(src) = preferred_src {
        if !is_busy(src) && !is_pinned(src) {
            return Some(src);
        }
    }
    // 4. Only evict `protected_cache_slot` when all other unpinned slots are busy.
    if let Some(prot) = protected_cache_slot {
        if prot < max_slots && !is_busy(prot) && !is_pinned(prot) {
            return Some(prot);
        }
    }
    // 5. Fallback: any idle slot (even if previously pinned to an older batch).
    (0..max_slots)
        .filter(|&s| !is_busy(s))
        .min_by_key(|&s| mgr.trunk_seq[s].seq_len)
}

/// Pick an idle non-pinned slot to store a `<0.1ms` zero-copy prompt-end checkpoint before decode.
/// Reuses `last_cache_slot` whenever free so at most one idle slot holds the prompt checkpoint.
fn pick_prompt_cache_slot(
    max_slots: usize,
    active: &[ActiveLane],
    pinned_slots: &HashMap<String, usize>,
    mgr: &SlotPageManager,
    exclude_slot: usize,
    last_cache_slot: Option<usize>,
) -> Option<usize> {
    let eligible = |s: usize| {
        s < max_slots
            && s != exclude_slot
            && !active.iter().any(|l| l.slot == s)
            && !pinned_slots.values().any(|&p| p == s)
    };
    if let Some(prev) = last_cache_slot {
        if eligible(prev) {
            return Some(prev);
        }
    }
    (0..max_slots)
        .filter(|&s| eligible(s))
        .min_by_key(|&s| mgr.trunk_seq[s].seq_len)
}

/// An idle engine sleeps on its command queue, so wake it when memory gets short while the
/// checkpoint store holds some. The engine then looks for itself. Ends with the server.
fn watch_memory_pressure(
    cmd_tx: tokio_mpsc::WeakUnboundedSender<SchedulerCmd>,
    metrics: Arc<SchedulerMetrics>,
) {
    let watch = move || loop {
        thread::sleep(Duration::from_secs(1));
        let Some(cmd_tx) = cmd_tx.upgrade() else {
            return;
        };
        let held = metrics.checkpoints.lock().unwrap().bytes;
        if held > 0 && under_memory_pressure() {
            let _ = cmd_tx.send(SchedulerCmd::MemoryPressure);
        }
    };
    if let Err(e) = thread::Builder::new().name("prefix-memory-watch".into()).spawn(watch) {
        eprintln!("[chonkmetal-prefix] memory pressure is only checked during requests: {e}");
    }
}

/// Make the prompt end in `slot` reusable: in the checkpoint store, or in one idle slot when the
/// store is off or could not take it. Best effort; a miss only costs a later prefill.
#[allow(clippy::too_many_arguments)]
fn save_prompt_checkpoint(
    engine: &mut ChonkEngine,
    slot: usize,
    trail: Option<GpuTrailRecorder>,
    tokens: &[u32],
    with_exit: bool,
    active: &[ActiveLane],
    pinned_slots: &HashMap<String, usize>,
    max_slots: usize,
    last_cache_slot: &mut Option<usize>,
) {
    if trail.is_some_and(|rec| engine.publish_trail(rec, slot, tokens, with_exit)) {
        return;
    }
    let mgr = &engine.state.mgr;
    if let Some(dst) =
        pick_prompt_cache_slot(max_slots, active, pinned_slots, mgr, slot, *last_cache_slot)
    {
        if engine.fork_slot_all(slot, dst).is_ok() {
            *last_cache_slot = Some(dst);
        }
    }
}

/// Free KV pages until the pool has at least `min_free_pages`, in the order `reclaim_step` sets.
/// Never touches `active`, `keep_slots` or `keep_trail`.
#[allow(clippy::too_many_arguments)]
fn evict_idle_cached_slots_for_pages(
    engine: &mut ChonkEngine,
    active: &[ActiveLane],
    pending: &[ScheduledRequest],
    batch_prime_slot: &mut HashMap<String, usize>,
    keep_slots: &[usize],
    keep_trail: Option<u64>,
    min_free_pages: usize,
) {
    if engine.state.mgr.pool.free_pages() >= min_free_pages {
        return;
    }
    let active_slots: Vec<usize> = active.iter().map(|l| l.slot).collect();
    // Only treat a `batch_prime_slot` pin as live if an active or pending request still needs it!
    let live_pinned: Vec<usize> = batch_prime_slot
        .iter()
        .filter(|(bid, _)| {
            active.iter().any(|l| l.req.batch_id.as_deref() == Some(bid.as_str()))
                || pending.iter().any(|r| r.batch_id.as_deref() == Some(bid.as_str()))
        })
        .map(|(_, &s)| s)
        .collect();
    while engine.state.mgr.pool.free_pages() < min_free_pages {
        match reclaim_step(
            &mut engine.state.mgr,
            &mut engine.checkpoints,
            &active_slots,
            &live_pinned,
            keep_slots,
            keep_trail,
        ) {
            Reclaimed::Slot(v) => {
                let _ = engine.reset_slot_all(v);
                batch_prime_slot.retain(|_, &mut s| s != v);
            }
            Reclaimed::Trail => {}
            Reclaimed::Nothing => break,
        }
    }
}

/// Physical KV pages a prompt needs beyond what it can share. A fork shares the pages of its
/// `ram_matched` tokens; an L2 capsule of `l2_len` tokens needs fresh pages for all of them.
fn prompt_pages_needed(
    prompt_len: usize,
    ram_matched: usize,
    l2_len: Option<usize>,
    kv_sequences: usize,
) -> usize {
    let restored_pages = l2_len.map_or(0, |n| n.div_ceil(PAGE_TOKENS));
    let covered = l2_len.unwrap_or(ram_matched);
    let new_pages = prompt_len.saturating_sub(covered).div_ceil(PAGE_TOKENS);
    (restored_pages + new_pages) * kv_sequences + 4
}

/// Restore the L2 capsule `hit` into `slot` and return its token count. On `None` the capsule was
/// unusable and `slot` may have been reset: fork from RAM or prefill instead.
fn restore_l2_capsule(
    engine: &mut ChonkEngine,
    l2_index: &mut L2PrefixIndex,
    metrics: &SchedulerMetrics,
    batch_prime_slot: &mut HashMap<String, usize>,
    slot: usize,
    hit: &L2IndexEntry,
) -> Option<usize> {
    let loaded = l2_index.load(hit);
    metrics.l2_files.store(l2_index.len(), Ordering::Relaxed);
    let (meta, payload) = loaded?;
    let restored = engine.import_slot_from_l2(slot, &meta, &payload).ok()?;
    batch_prime_slot.retain(|_, &mut s| s != slot);
    l2_index.touch(&hit.key);
    metrics.l2_hits.fetch_add(1, Ordering::Relaxed);
    Some(restored)
}

/// Append newly committed trunk tokens to `token_history[slot]` so `token_history[slot].len()`
/// stays strictly synchronized with `trunk_seq[slot].seq_len`.
fn append_committed_history(
    mgr: &mut SlotPageManager,
    slot: usize,
    first_committed: u32,
    accepted_drafts: &[u32],
) {
    let hist = &mut mgr.token_history[slot];
    hist.push(first_committed);
    hist.extend_from_slice(accepted_drafts);
    let seq_len = mgr.trunk_seq[slot].seq_len;
    if hist.len() > seq_len {
        hist.truncate(seq_len);
    }
}

/// Emit accepted speculative draft tokens before committing KV/MTP state so a mid-batch
/// `ForceCloseThink` (or EOS / `max_tokens` / stop string) truncates the commit cleanly.
fn emit_accepted_tokens(
    lane: &mut ActiveLane,
    tok: &TekkenTokenizer,
    tokens: &[u32],
) -> (usize, bool) {
    let mut committed_acc = 0usize;
    let mut done = false;
    for &dt in tokens {
        if lane.force_inject_think_end {
            break;
        }
        committed_acc += 1;
        if lane.emit_token(tok, dt) {
            done = true;
            break;
        }
    }
    (committed_acc, done)
}

// Each forward waits for its command buffer. Check before the first dispatch
// and after every completed chunk, including the last, before publishing KV.
#[cfg(test)]
fn prefill_chunks(
    pos: usize,
    len: usize,
    cancelled: impl Fn() -> bool,
    forward: impl FnMut(usize, usize) -> Result<()>,
) -> Result<()> {
    prefill_chunks_with(pos, len, PREFILL_CHUNK, cancelled, forward)
}

/// The client left between two chunks: every token evaluated so far is committed and reusable.
#[derive(Debug)]
struct PrefillCancelled;

impl std::fmt::Display for PrefillCancelled {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str("prefill cancelled")
    }
}

impl std::error::Error for PrefillCancelled {}

fn prefill_chunks_with(
    mut pos: usize,
    len: usize,
    chunk: usize,
    cancelled: impl Fn() -> bool,
    mut forward: impl FnMut(usize, usize) -> Result<()>,
) -> Result<()> {
    let step = chunk.max(64);
    loop {
        if cancelled() {
            return Err(PrefillCancelled.into());
        }
        if pos >= len {
            return Ok(());
        }
        let end = (pos + step).min(len);
        forward(pos, end)?;
        pos = end;
    }
}

fn push_session_suffix_segment(
    segs: &mut Vec<Vec<u32>>,
    total_tokens: &mut usize,
    tokens: &[u32],
) {
    if tokens.len() < 16 {
        return;
    }
    let keep = tokens.len().min(4096);
    let slice = tokens[tokens.len() - keep..].to_vec();
    *total_tokens += slice.len();
    segs.push(slice);
    while *total_tokens > 32_768 && segs.len() > 1 {
        let removed = segs.remove(0);
        *total_tokens = total_tokens.saturating_sub(removed.len());
    }
}

/// Chunked trunk prefill WITH 1-CB fused synchronized MTP prompt priming
/// (`(h[0..L-1], prompt[1..L])`) and skipped `lm_head` on all non-final chunks!
#[allow(clippy::too_many_arguments)]
fn prefill_with_mtp_prime(
    engine: &mut ChonkEngine,
    slot: usize,
    prompt_tokens: &[u32],
    start_pos: usize,
    adapters: &[(usize, f32)],
    sample: &SampleParams,
    metrics: &SchedulerMetrics,
    mut replay_trace: Option<&mut ActiveReplayTrace>,
    mut trail: Option<&mut GpuTrailRecorder>,
    cancelled: impl Fn() -> bool,
    turns: &mut Turns,
    decode: &mut dyn FnMut(&mut ChonkEngine, usize) -> bool,
) -> Result<u32> {
    let prompt_len = prompt_tokens.len();
    let mut first_tok = 2u32;

    let chunk = prefill_chunk_size();
    let mut read = |engine: &mut ChonkEngine, pos: usize, end: usize| -> Result<()> {
        let chunk = &prompt_tokens[pos..end];
        let is_last = end == prompt_len;
        let row_adps: Vec<&[(usize, f32)]> = vec![adapters; chunk.len()];

        let (tok_opt, primed) = engine.forward_prefill_chunk_with_mtp(
            slot,
            chunk,
            pos > 0,
            is_last,
            &row_adps,
        )?;
        if engine.has_dflash2() {
            engine.dflash2_absorb_prefill_chunk(slot, pos, chunk.len(), prompt_len)?;
            if let Some(tr) = replay_trace.as_deref_mut() {
                let keep_from = prompt_len.saturating_sub(MAX_PROMPT_CTX_CAPTURE);
                if end > keep_from {
                    let skip = keep_from.saturating_sub(pos);
                    let take = end - (pos + skip);
                    if let Ok(rows_bf16) = engine.read_dflash2_tap_slice(skip, take) {
                        tr.observe_prefill_tail(pos + skip, &chunk[skip..], &rows_bf16);
                    }
                }
            }
        }
        if let Some(rec) = trail.as_deref_mut() {
            engine.record_point(rec, slot);
        }
        if primed > 0 {
            metrics
                .mtp_prompt_primed_tokens
                .fetch_add(primed as u64, Ordering::Relaxed);
        }
        if is_last {
            first_tok = if sample.is_greedy() {
                tok_opt.unwrap()
            } else {
                let mut rng = first_token_seed(prompt_len);
                sample_from_logits(engine.logits_row_f32(0), sample, &[], &mut rng)
            };
        }
        Ok(())
    };
    let clock = Instant::now();
    prefill_chunks_with(start_pos, prompt_len, chunk, cancelled, |pos, end| {
        turns.run(engine, pos, end, prompt_len, &|| clock.elapsed(), decode, &mut read)
    })?;

    Ok(first_tok)
}

/// Absorb the DFlash2 taps that lanes deferred to their next solo draft, while `tap_buf` holds them.
fn flush_pending_taps(engine: &mut ChonkEngine, lanes: &mut [ActiveLane]) {
    for lane in lanes {
        if let Some((abs_start, abs_rows)) = lane.df2_pending_absorb.take() {
            let _ = engine.dflash2_absorb_tree_rows(lane.slot, &abs_rows, abs_start);
        }
    }
}

#[allow(clippy::too_many_arguments)]
fn run_live_engine_loop(
    mut engine: ChonkEngine,
    tok: Arc<TekkenTokenizer>,
    mut cmd_rx: tokio_mpsc::UnboundedReceiver<SchedulerCmd>,
    metrics: Arc<SchedulerMetrics>,
    catalog: Arc<Mutex<AdapterCatalog>>,
    drafter: Arc<Mutex<LearnedDrafterState>>,
    traces: Arc<TraceRecorder>,
    replay_writer: Arc<ReplayWriter>,
    max_slots: usize,
    max_mtp_depth: usize,
    tree_spec_active: bool,
    static_trie: Option<Arc<StaticCodingTrie>>,
) {
    let residency = engine.ctx.residency().cloned();
    if let Some(r) = &residency {
        r.log_start(engine.ctx.current_allocated_bytes());
    }
    // Some while there is inference to do; dropped on idle, which starts the hold window.
    let mut gpu_work = residency.as_ref().map(|r| r.begin_work());
    let mut pending: Vec<ScheduledRequest> = Vec::new();
    let mut active: Vec<ActiveLane> = Vec::new();
    let mut batch_prime_slot: HashMap<String, usize> = HashMap::new();
    let mut last_prompt_cache_slot: Option<usize> = None;
    engine.checkpoints = GpuCheckpoints::new(checkpoint_budget(&engine.ctx), under_memory_pressure);
    if let Some(pages) = faults::kv_pages() {
        engine.state.mgr.pool.hide_pages(pages);
    }
    let mut session_suffix_segs: Vec<Vec<u32>> = Vec::new();
    let mut session_suffix_total: usize = 0;
    let use_session_suffix = std::env::var("CHONKMETAL_NO_SESSION_SUFFIX")
        .ok()
        .map_or(true, |v| !(v == "1" || v.eq_ignore_ascii_case("true")));
    let fixed_mtp = std::env::var("CHONKMETAL_FIXED_MTP")
        .ok()
        .is_some_and(|v| v == "1" || v.eq_ignore_ascii_case("true"));
    let yield_share = prefill_yield::share_from_env();
    let env = DecodeEnv {
        tok: &tok,
        metrics: &metrics,
        drafter: &drafter,
        traces: &traces,
        replay_writer: &replay_writer,
        static_trie: &static_trie,
        use_session_suffix,
        fixed_mtp,
        max_mtp_depth,
        tree_spec_active,
    };
    let mut l2_index = L2PrefixIndex::open(default_l2_dir(), configured_l2_max_bytes(), l2_enabled());
    metrics.l2_files.store(l2_index.len(), Ordering::Relaxed);
    if l2_index.is_enabled() && !l2_index.is_empty() {
        eprintln!(
            "[chonkmetal-l2] indexed {} prefix capsules in {}",
            l2_index.len(),
            l2_index.dir().display()
        );
    }

    // Idle boot prefill warmup: runs ONE varied-token prefill chunk on slot 0 right after
    // HTTP bind so ANE `_1024`, Metal prefill pipelines, and all 512 MXFP4 experts are wired
    // into RAM/MMU before Turn 1 arrives (eliminating the one-time ~19s cold-start stall!).
    let warmup_prefill_enabled = std::env::var("CHONKMETAL_WARMUP_PREFILL")
        .ok()
        .map_or(true, |v| {
            let t = v.trim();
            !(t == "0" || t.eq_ignore_ascii_case("false") || t.eq_ignore_ascii_case("off"))
        });
    if warmup_prefill_enabled && cmd_rx.is_empty() {
        let warm_m = std::env::var("CHONKMETAL_WARMUP_ROWS")
            .ok()
            .and_then(|s| s.parse::<usize>().ok())
            .unwrap_or_else(prefill_chunk_size)
            .min(engine.state.mgr.max_context.saturating_sub(16));
        if warm_m >= 128 {
            let t_warm = Instant::now();
            let vocab = engine.config().vocab_size.min(16384).max(2);
            let warm_toks: Vec<u32> = (0..warm_m)
                .map(|i| (((i * 97 + 13) % (vocab - 1)) + 1) as u32)
                .collect();
            let empty_adps: Vec<&[(usize, f32)]> = vec![&[]; warm_m];
            let has_df2 = engine.has_dflash2();
            let _ = engine.forward_trunk(&warm_toks, &[0], warm_m, has_df2, &empty_adps);
            if has_df2 {
                let _ = engine.dflash2_absorb_prefill_chunk(0, 0, warm_m, warm_m);
            }
            let _ = engine.reset_slot_all(0);
            // Also warm the 256-row ANE procedure so Turn-1 short prompts avoid first-call stall.
            if warm_m > 256 {
                let _ = engine.forward_trunk(&warm_toks[..256], &[0], 256, false, &empty_adps[..256]);
                let _ = engine.reset_slot_all(0);
            }
            eprintln!(
                "[chonkmetal-warmup] warmed {warm_m}+256-tok prefill + ANE + DFlash2 + MMU in {:.2}s",
                t_warm.elapsed().as_secs_f64()
            );
        }
    }

    loop {
        let mut next_cmd = if active.is_empty() && pending.is_empty() {
            gpu_work = None;
            match cmd_rx.blocking_recv() {
                Some(cmd) => Some(cmd),
                None => break,
            }
        } else {
            cmd_rx.try_recv().ok()
        };
        while let Some(cmd) = next_cmd {
            if gpu_work.is_none() && cmd.runs_inference() {
                gpu_work = residency.as_ref().map(|r| r.begin_work());
            }
            // A solo lane's last taps still wait in `df2.tap_buf`, and priming a prefix overwrites it.
            flush_pending_taps(&mut engine, &mut active);
            handle_live_cmd(
                cmd,
                &mut engine,
                &mut l2_index,
                &mut pending,
                &active,
                &mut batch_prime_slot,
                last_prompt_cache_slot,
                &mut session_suffix_segs,
                &mut session_suffix_total,
                &metrics,
                &catalog,
                &drafter,
                max_slots,
            );
            next_cmd = cmd_rx.try_recv().ok();
        }

        // Instant SSE disconnect cancellation — immediately reclaim trunk + MTP physical KV pages
        // and clear any stale batch pin so cancelled requests can never exhaust the page pool.
        let mut i = 0;
        while i < active.len() {
            if active[i].req.tx.is_closed() {
                engine.wait_pending_async();
                let lane = active.remove(i);
                let _ = engine.reset_slot_all(lane.slot);
                engine.state.mgr.active[lane.slot] = false;
                batch_prime_slot.retain(|_, &mut s| s != lane.slot);
                metrics.cancelled_requests.fetch_add(1, Ordering::Relaxed);
            } else {
                i += 1;
            }
        }

        // Same for the prefill of a joining request.
        if !pending.is_empty() && active.len() < max_slots {
            flush_pending_taps(&mut engine, &mut active);
        }

        // Admit pending requests into free slots (zero-copy GPU prefix fork + MTP prompt priming!)
        while !pending.is_empty() && active.len() < max_slots {
            engine.check_checkpoint_memory();
            let prefill_adapters = pending[0].answer_adapters();
            let prefill_key = engine.prefix_key(&prefill_adapters);
            // Find the best warm prefix slot BEFORE picking the target slot so we never evict it.
            let fork_src = {
                let req_ref = &pending[0];
                let prompt_len = req_ref.prompt_tokens.len();
                req_ref
                    .batch_id
                    .as_ref()
                    .and_then(|bid| batch_prime_slot.get(bid).copied())
                    .and_then(|src| {
                        let common = engine.state.mgr.token_history[src]
                            .iter()
                            .zip(req_ref.prompt_tokens.iter())
                            .take_while(|(a, b)| a == b)
                            .count();
                        (common > 0
                            && common < prompt_len
                            && common == engine.state.mgr.trunk_seq[src].seq_len)
                            .then_some((src, common))
                    })
                    .or_else(|| {
                        engine
                            .state
                            .mgr
                            .find_best_prefix_slot(&req_ref.prompt_tokens, &prefill_key)
                    })
            };
            // A saved rewind point wins unless a slot reaches further. Primed batch lanes keep
            // forking from their prime slot.
            let ram_hit = if fork_src.is_some() && pending[0].batch_id.is_some() {
                None
            } else {
                let slot_len = fork_src.map_or(0, |(_, m)| m);
                engine
                    .checkpoints
                    .find(&pending[0].prompt_tokens, &prefill_key, slot_len, true)
            };
            let fork_src = fork_src.filter(|_| ram_hit.is_none());
            // If this is the final pending lane of a primed fork_batch (with at least one
            // sibling already admitted, so all lanes have drained from `cmd_rx`), release the
            // batch prime pin and reuse `prime_slot` in-place (zero-copy) instead of evicting
            // a warm main-chat prefix checkpoint!
            let reuse_prime_slot = pending[0].batch_id.as_deref().and_then(|bid| {
                let prime_slot = batch_prime_slot.get(bid).copied()?;
                let src_matches = fork_src.is_some_and(|(s, _)| s == prime_slot);
                let has_active_sibling = active
                    .iter()
                    .any(|l| l.req.batch_id.as_deref() == Some(bid));
                let has_more_pending = pending[1..]
                    .iter()
                    .any(|r| r.batch_id.as_deref() == Some(bid));
                let prime_idle = !active.iter().any(|l| l.slot == prime_slot);
                (src_matches && has_active_sibling && !has_more_pending && prime_idle)
                    .then_some((bid.to_string(), prime_slot))
            });
            let slot = if let Some((bid, prime_slot)) = reuse_prime_slot {
                batch_prime_slot.remove(&bid);
                prime_slot
            } else {
                let Some(s) = pick_free_slot(
                    max_slots,
                    &active,
                    &batch_prime_slot,
                    &engine.state.mgr,
                    fork_src.map(|(s, _)| s),
                    last_prompt_cache_slot,
                ) else {
                    break;
                };
                s
            };
            let mut req = pending.remove(0);
            if req.tx.is_closed() {
                metrics.cancelled_requests.fetch_add(1, Ordering::Relaxed);
                continue;
            }
            let max_context = engine.state.mgr.max_context;
            let prompt_len = req.prompt_tokens.len();
            if prompt_len >= max_context {
                let _ = req.tx.send(StreamEvent::Error(format!(
                    "prompt length ({prompt_len} tokens) exceeds context window ({max_context} tokens); shorten the prompt or increase --context"
                )));
                continue;
            }
            req.max_tokens = req.max_tokens.min(max_context - prompt_len).max(1);
            metrics
                .prompt_tokens
                .fetch_add(prompt_len as u64, Ordering::Relaxed);
            let t_pf = Instant::now();

            let mut cached = 0usize;
            let mut trail: Option<GpuTrailRecorder> = None;
            // Disk capsules are keyed by model and effective adapters. Batch lanes run their
            // adapters on a base-model prefix, so only base lanes may use the disk.
            let l2_sig = engine
                .l2_signature(&prefill_adapters)
                .filter(|_| req.batch_id.is_none() || prefill_adapters.is_empty());
            let use_l2 = l2_index.is_enabled() && l2_sig.is_some();
            let model_sig = l2_sig.unwrap_or_default();

            engine.wait_pending_async();
            let mut turns = Turns::new(yield_share, !active.is_empty());
            if turns.pauses() {
                flush_pending_absorbs(&mut engine, &mut active);
            }
            macro_rules! decode_between {
                () => {
                    &mut |engine: &mut ChonkEngine, left: usize| {
                        decode_while_reading(
                            engine,
                            slot,
                            left,
                            &mut active,
                            &pending,
                            &mut batch_prime_slot,
                            &mut session_suffix_segs,
                            &mut session_suffix_total,
                            &env,
                        )
                    }
                };
            }
            let prep_res = (|| -> Result<_> {
                let mut keep = vec![slot];
                if let Some((src, _)) = fork_src {
                    keep.push(src);
                }
                let ram_matched = ram_hit.map_or(fork_src.map_or(0, |(_, m)| m), |h| h.len);
                let l2_hit = if use_l2 {
                    l2_index
                        .find_longest_prefix(&model_sig, &req.prompt_tokens)
                        .filter(|e| e.prompt_tokens.len() > ram_matched)
                } else {
                    None
                };
                let mtp_mult = 1 + usize::from(engine.weights.mtp.is_some() && !engine.dflash2_replaces_mtp());
                let need_pages = prompt_pages_needed(
                    prompt_len,
                    ram_matched,
                    l2_hit.as_ref().map(|e| e.prompt_tokens.len()),
                    mtp_mult,
                );
                evict_idle_cached_slots_for_pages(
                    &mut engine,
                    &active,
                    &pending,
                    &mut batch_prime_slot,
                    &keep,
                    ram_hit.map(|h| h.trail),
                    need_pages,
                );
                let mut saved_exit = None;
                let mut parent = None;
                // Fork-batch lanes run their adapters on top of a base-model prefix by contract.
                let mut prompt_key = prefill_key.clone();
                let restored_l2 = l2_hit.and_then(|hit| {
                    restore_l2_capsule(
                        &mut engine,
                        &mut l2_index,
                        &metrics,
                        &mut batch_prime_slot,
                        slot,
                        &hit,
                    )
                });
                if let Some(hit) = restored_l2 {
                    cached = hit;
                }
                let mut restored_ram = false;
                if let Some(hit) = ram_hit.filter(|_| restored_l2.is_none()) {
                    if let Some(exit) = engine.restore_checkpoint(slot, hit, &req.prompt_tokens) {
                        batch_prime_slot.retain(|_, &mut s| s != slot);
                        cached = hit.len;
                        saved_exit = exit;
                        parent = Some(hit);
                        restored_ram = true;
                    } else {
                        // The cold read needs pages for the whole prompt, not only for its new part.
                        let all_pages = prompt_len.div_ceil(PAGE_TOKENS) * mtp_mult + 4;
                        evict_idle_cached_slots_for_pages(
                            &mut engine,
                            &active,
                            &pending,
                            &mut batch_prime_slot,
                            &[slot],
                            None,
                            all_pages,
                        );
                    }
                }
                if restored_l2.is_none() && !restored_ram {
                    if let Some((src, matched)) = fork_src {
                        prompt_key = engine.state.mgr.prefix_key[src].then(&prefill_key);
                        if matched == engine.state.mgr.trunk_seq[src].seq_len {
                            if src == slot {
                                // Zero-copy same-slot continuation: warm KV + GDP state already in place!
                                cached = matched;
                            } else {
                                let t_fork = Instant::now();
                                engine.fork_slot_all(src, slot)?;
                                batch_prime_slot.retain(|_, &mut s| s != slot);
                                let fork_ms = t_fork.elapsed().as_secs_f64() * 1000.0;
                                *metrics.last_fork_ms.lock().unwrap() = fork_ms;
                                metrics.prefix_forks.fetch_add(1, Ordering::Relaxed);
                                cached = matched;
                            }
                        } else {
                            engine.reset_slot_all(slot)?;
                            batch_prime_slot.retain(|_, &mut s| s != slot);
                        }
                    } else {
                        engine.reset_slot_all(slot)?;
                        batch_prime_slot.retain(|_, &mut s| s != slot);
                    }
                }

                // Multi-turn prompt-end checkpointing:
                // When `preclosed_think` appends trailing `[THINK][/THINK]`, checkpoint at `prompt_len - 2`
                // so the next turn (which strips `[THINK][/THINK]`) hits 100% of this turn's prompt!
                let checkpoint_len = if req.preclosed_think && prompt_len >= PAGE_TOKENS + 2 {
                    prompt_len - 2
                } else {
                    prompt_len
                };
                let want_checkpoint = (max_slots >= 2 || engine.checkpoints.enabled())
                    && req.batch_id.is_none()
                    && checkpoint_len >= PAGE_TOKENS
                    && checkpoint_len > cached;
                engine.state.mgr.prefix_key[slot] = prompt_key.clone();
                if want_checkpoint {
                    trail = engine.start_trail(&prefill_key, prompt_len, parent);
                }

                let record_req = req.record_dflash.unwrap_or_else(is_recording_enabled);
                let mut replay_trace = if engine.has_dflash2() && record_req {
                    Some(ActiveReplayTrace::new(
                        req.req_id.clone(),
                        req.adapter_label.clone(),
                        cached as u64,
                        engine.dflash2_tap_width(),
                    ))
                } else {
                    None
                };

                // Auto-persist the reusable `[BOS][SYSTEM_PROMPT]...[AVAILABLE_TOOLS]...[MODEL_SETTINGS]`
                // prefix right before the first `[INST]` token so every new session starts warm from L2 SSD!
                let mut prefill_from = cached;
                if use_l2 && req.batch_id.is_none() {
                    if let Some(sys_end) = req.prompt_tokens.iter().position(|&id| id == tok.special.inst) {
                        if sys_end >= MIN_L2_TOKENS
                            && sys_end <= MAX_L2_TOKENS
                            && sys_end < checkpoint_len
                            && prefill_from < sys_end
                            && !l2_index.has_exact(&model_sig, &req.prompt_tokens[..sys_end])
                        {
                            let _ = prefill_with_mtp_prime(
                                &mut engine,
                                slot,
                                &req.prompt_tokens[..sys_end],
                                prefill_from,
                                &prefill_adapters,
                                &req.sample,
                                &metrics,
                                replay_trace.as_mut(),
                                trail.as_mut(),
                                || req.tx.is_closed(),
                                &mut turns,
                                decode_between!(),
                            )?;
                            engine.state.mgr.token_history[slot] =
                                req.prompt_tokens[..sys_end].to_vec();
                            if let Ok((meta, payload)) = engine.export_slot_to_l2(
                                slot,
                                &req.prompt_tokens[..sys_end],
                                &model_sig,
                            ) {
                                if l2_index.save_capsule(meta, &payload).is_ok() {
                                    metrics.l2_files.store(l2_index.len(), Ordering::Relaxed);
                                }
                            }
                            prefill_from = sys_end;
                        }
                    }
                }

                let first_tok = if want_checkpoint && checkpoint_len < prompt_len {
                    let _ = prefill_with_mtp_prime(
                        &mut engine,
                        slot,
                        &req.prompt_tokens[..checkpoint_len],
                        prefill_from,
                        &prefill_adapters,
                        &req.sample,
                        &metrics,
                        replay_trace.as_mut(),
                        trail.as_mut(),
                        || req.tx.is_closed(),
                        &mut turns,
                        decode_between!(),
                    )?;
                    engine.state.mgr.token_history[slot] =
                        req.prompt_tokens[..checkpoint_len].to_vec();
                    if req.cache_history
                        && use_l2
                        && checkpoint_len >= MIN_L2_TOKENS
                        && checkpoint_len <= MAX_L2_TOKENS
                        && !l2_index.has_exact(&model_sig, &req.prompt_tokens[..checkpoint_len])
                    {
                        if let Ok((meta, payload)) = engine.export_slot_to_l2(
                            slot,
                            &req.prompt_tokens[..checkpoint_len],
                            &model_sig,
                        ) {
                            if l2_index.save_capsule(meta, &payload).is_ok() {
                                metrics.l2_files.store(l2_index.len(), Ordering::Relaxed);
                            }
                        }
                    }
                    save_prompt_checkpoint(
                        &mut engine,
                        slot,
                        trail.take(),
                        &req.prompt_tokens[..checkpoint_len],
                        false,
                        &active,
                        &batch_prime_slot,
                        max_slots,
                        &mut last_prompt_cache_slot,
                    );
                    prefill_with_mtp_prime(
                        &mut engine,
                        slot,
                        &req.prompt_tokens,
                        checkpoint_len,
                        &prefill_adapters,
                        &req.sample,
                        &metrics,
                        replay_trace.as_mut(),
                        None,
                        || req.tx.is_closed(),
                        &mut turns,
                        decode_between!(),
                    )?
                } else {
                    let ft = match saved_exit {
                        // The whole prompt was restored, output included: nothing to evaluate.
                        Some(exit) => exit.first_token(&req.sample, prompt_len),
                        None => prefill_with_mtp_prime(
                            &mut engine,
                            slot,
                            &req.prompt_tokens,
                            prefill_from,
                            &prefill_adapters,
                            &req.sample,
                            &metrics,
                            replay_trace.as_mut(),
                            trail.as_mut(),
                            || req.tx.is_closed(),
                            &mut turns,
                            decode_between!(),
                        )?,
                    };
                    engine.state.mgr.token_history[slot] = req.prompt_tokens.clone();
                    if req.cache_history
                        && use_l2
                        && prompt_len >= MIN_L2_TOKENS
                        && prompt_len <= MAX_L2_TOKENS
                        && !l2_index.has_exact(&model_sig, &req.prompt_tokens)
                    {
                        if let Ok((meta, payload)) =
                            engine.export_slot_to_l2(slot, &req.prompt_tokens, &model_sig)
                        {
                            if l2_index.save_capsule(meta, &payload).is_ok() {
                                metrics.l2_files.store(l2_index.len(), Ordering::Relaxed);
                            }
                        }
                    }
                    if want_checkpoint {
                        save_prompt_checkpoint(
                            &mut engine,
                            slot,
                            trail.take(),
                            &req.prompt_tokens,
                            true,
                            &active,
                            &batch_prime_slot,
                            max_slots,
                            &mut last_prompt_cache_slot,
                        );
                    }
                    ft
                };
                let state_vec = if req.return_state_vec && prompt_len > 0 {
                    Some(engine.prompt_state_vec(slot)?)
                } else {
                    None
                };
                engine.state.mgr.token_history[slot] = req.prompt_tokens.clone();
                // Thinking tokens may run under a different adapter scale than the prompt did.
                let think_key = engine.prefix_key(&req.think_base_adapters());
                engine.state.mgr.prefix_key[slot] = prompt_key.then(&prefill_key).then(&think_key);
                engine.state.mgr.active[slot] = true;
                Ok((first_tok, replay_trace, state_vec))
            })();
            *metrics.checkpoints.lock().unwrap() = engine.checkpoints.stats();

            match prep_res {
                Ok((first_tok, replay_trace, state_vec)) => {
                    metrics
                        .cached_tokens
                        .fetch_add(cached as u64, Ordering::Relaxed);
                    let mut suffix = SuffixDrafter::new();
                    if use_session_suffix && req.record_dflash != Some(false) {
                        for seg in &session_suffix_segs {
                            suffix.push_segment(seg);
                        }
                    }
                    for hint in &req.draft_hints {
                        suffix.push_segment(hint);
                    }
                    suffix.push_segment(&req.prompt_tokens);
                    let stream = ThinkBudgetStream::new_with_tools(
                        &tok,
                        req.reasoning_budget,
                        req.preclosed_think,
                        req.allow_tools,
                    );
                    let tail_start = req.prompt_tokens.len().saturating_sub(16);
                    let mut lane = ActiveLane {
                        slot,
                        req,
                        state_vec,
                        stream,
                        suffix,
                        recent_tail: Vec::new(),
                        recent_counts: HashMap::new(),
                        rng_state: 0xD1B5_4A32_D192_ED03u64 ^ (slot as u64),
                        next_tok: first_tok,
                        prompt_tokens: prompt_len,
                        cached_tokens: cached,
                        generated: 0,
                        prefill_ms: t_pf.elapsed().as_secs_f64() * 1000.0,
                        decode_start: Instant::now(),
                        steps: 1,
                        peak_lanes: 1,
                        mtp_rounds: 0,
                        mtp_accepted: 0,
                        mtp_accept_ewma: 0.65,
                        mtp_cur_depth: 3.min(max_mtp_depth.max(1)),
                        mtp_miss_streak: 0,
                        tree_rounds: 0,
                        tree_accepted: 0,
                        suffix_rounds: 0,
                        suffix_accepted: 0,
                        suffix_burst_cap: 16,
                        hybrid_rounds: 0,
                        hybrid_accepted: 0,
                        force_inject_think_end: false,
                        df2_pending_absorb: None,
                        replay_trace,
                    };
                    lane.recent_tail
                        .extend_from_slice(&lane.req.prompt_tokens[tail_start..]);
                    if lane.emit_token(&tok, first_tok) {
                        engine.state.mgr.active[slot] = false;
                        let reason = if lane.generated >= lane.req.max_tokens {
                            "length"
                        } else {
                            "stop"
                        };
                        lane.finish_and_send(reason, &metrics, &drafter, &traces, &replay_writer);
                    } else {
                        active.push(lane);
                    }
                }
                Err(e) => {
                    // The client left mid-prefill: keep what was evaluated, a retry is likely.
                    if let Some(rec) = trail.take().filter(|_| e.is::<PrefillCancelled>()) {
                        let done = engine.state.mgr.trunk_seq[slot].seq_len;
                        if done > cached.max(PAGE_TOKENS) {
                            let whole = done == prompt_len;
                            engine.publish_trail(rec, slot, &req.prompt_tokens[..done], whole);
                        }
                    }
                    let _ = engine.reset_slot_all(slot);
                    engine.state.mgr.active[slot] = false;
                    if req.tx.is_closed() {
                        metrics.cancelled_requests.fetch_add(1, Ordering::Relaxed);
                    } else {
                        let _ = req.tx.send(StreamEvent::Error(e.to_string()));
                    }
                }
            }
        }

        decode_pass(
            &mut engine,
            &mut active,
            &pending,
            &mut batch_prime_slot,
            &mut session_suffix_segs,
            &mut session_suffix_total,
            &env,
        );
    }
}

/// What a decode pass reads but never changes.
struct DecodeEnv<'a> {
    tok: &'a Arc<TekkenTokenizer>,
    metrics: &'a Arc<SchedulerMetrics>,
    drafter: &'a Arc<Mutex<LearnedDrafterState>>,
    traces: &'a Arc<TraceRecorder>,
    replay_writer: &'a Arc<ReplayWriter>,
    static_trie: &'a Option<Arc<StaticCodingTrie>>,
    use_session_suffix: bool,
    fixed_mtp: bool,
    max_mtp_depth: usize,
    tree_spec_active: bool,
}

/// Move deferred DFlash2 taps into their lanes' rings before a prompt overwrites the tap buffer.
fn flush_pending_absorbs(engine: &mut ChonkEngine, active: &mut [ActiveLane]) {
    for lane in active {
        if let Some((start, rows)) = lane.df2_pending_absorb.take() {
            let _ = engine.dflash2_absorb_tree_rows(lane.slot, &rows, start);
        }
    }
}

/// One decode pass in the middle of reading a prompt into `reading`. Returns whether streams are
/// still waiting; `false` makes the rest of the prompt run without pauses.
#[allow(clippy::too_many_arguments)]
fn decode_while_reading(
    engine: &mut ChonkEngine,
    reading: usize,
    tokens_left: usize,
    active: &mut Vec<ActiveLane>,
    pending: &[ScheduledRequest],
    batch_prime_slot: &mut HashMap<String, usize>,
    session_suffix_segs: &mut Vec<Vec<u32>>,
    session_suffix_total: &mut usize,
    env: &DecodeEnv<'_>,
) -> bool {
    if active.iter().all(|l| l.req.tx.is_closed()) {
        return false;
    }
    // Pages the prompt still needs come first. With this much free, the pass itself never evicts,
    // so the half-read slot cannot be picked as a victim.
    let sequences = 1 + usize::from(engine.weights.mtp.is_some() && !engine.dflash2_replaces_mtp());
    let need = prefill_yield::pages_to_keep_free(tokens_left, sequences, active.len());
    engine.wait_pending_async();
    evict_idle_cached_slots_for_pages(engine, active, pending, batch_prime_slot, &[reading], None, need);
    if engine.state.mgr.pool.free_pages() < need {
        eprintln!("[chonkmetal-prefill] too few free KV pages to decode during a prompt; reading the rest of it without pauses");
        return false;
    }
    decode_pass(engine, active, pending, batch_prime_slot, session_suffix_segs, session_suffix_total, env);
    engine.wait_pending_async();
    flush_pending_absorbs(engine, active);
    !active.is_empty()
}

/// One decode pass over every active lane.
///
/// The body is the second half of the engine loop. Running it as a loop of one keeps its `continue`
/// meaning "this pass is over".
fn decode_pass(
    mut engine: &mut ChonkEngine,
    lanes: &mut Vec<ActiveLane>,
    pending: &[ScheduledRequest],
    mut batch_prime_slot: &mut HashMap<String, usize>,
    mut session_suffix_segs: &mut Vec<Vec<u32>>,
    mut session_suffix_total: &mut usize,
    env: &DecodeEnv<'_>,
) {
    let &DecodeEnv {
        tok,
        metrics,
        drafter,
        traces,
        replay_writer,
        static_trie,
        use_session_suffix,
        fixed_mtp,
        max_mtp_depth,
        tree_spec_active,
    } = env;
    let mut active = std::mem::take(lanes);
    for _pass in 0..1 {
        // Hard context-window gate before any decode/speculative step: cleanly finish any lane
        // that has already reached `max_context` with `finish_reason = "length"`.
        let max_context = engine.state.mgr.max_context;
        let mut idx = 0;
        while idx < active.len() {
            let slot = active[idx].slot;
            if engine.state.mgr.trunk_seq[slot].seq_len >= max_context {
                engine.wait_pending_async();
                let finished = active.remove(idx);
                engine.state.mgr.active[finished.slot] = false;
                finished.finish_and_send("length", &metrics, &drafter, &traces, &replay_writer);
            } else {
                idx += 1;
            }
        }

        if active.is_empty() {
            metrics.active_decoding.store(0, Ordering::Relaxed);
            continue;
        }

        let cur_b = active.len();
        // Ensure active decode/MTP/tree steps always have free physical page headroom by evicting
        // idle or stale-pinned slots before crossing a 64-token page boundary!
        let decode_headroom = cur_b * 4 + 16;
        if engine.state.mgr.pool.free_pages() < decode_headroom {
            engine.wait_pending_async();
            let active_slots: Vec<usize> = active.iter().map(|l| l.slot).collect();
            evict_idle_cached_slots_for_pages(
                &mut engine,
                &active,
                &pending,
                &mut batch_prime_slot,
                &active_slots,
                None,
                decode_headroom,
            );
        }
        for l in &mut active {
            l.peak_lanes = l.peak_lanes.max(cur_b);
        }
        metrics.active_decoding.store(cur_b, Ordering::Relaxed);
        metrics.queued.store(pending.len(), Ordering::Relaxed);

        let b4_mtp_opt = std::env::var("CHONKMETAL_B4_MTP")
            .ok()
            .map_or(true, |v| v != "0" && !v.eq_ignore_ascii_case("false"));
        let eff_mtp = if cur_b == 4 && b4_mtp_opt && max_mtp_depth > 0 {
            1
        } else {
            mtp_depth_for_concurrency(cur_b, max_mtp_depth)
        };
        let step_drafter = pick_step_drafter(
            engine.lane_drafter,
            StepFacts {
                lanes: cur_b,
                has_dflash2: engine.has_dflash2(),
                mtp_ready: eff_mtp >= 1
                    && (engine.mtp_rides_dflash2() || !engine.dflash2_replaces_mtp())
                    && active.iter().all(|l| engine.mtp_usable(l.slot)),
            },
        );

        // ====================================================================
        // Path A: Solo Lane (`B == 1`) Speculative Stack
        //   1. Unchained SuffixDrafter (up to 12 tokens in ONE verify pass!)
        //   2. 8-Node Branching MTP SpecTree (ONE M=8 trunk pass, lossless T=0 & T>0!)
        //   3. Chain MTP + Hybrid Suffix Escalation (up to 12 tokens, lossless T=0 & T>0!)
        // ====================================================================
        if cur_b == 1 && !active[0].force_inject_think_end {
            let slot0 = active[0].slot;
            let trunk_rem = max_context.saturating_sub(engine.state.mgr.trunk_seq[slot0].seq_len);
            let mtp_rem = max_context.saturating_sub(engine.state.mgr.mtp_seq[slot0].seq_len);
            let mut max_rem = active[0]
                .req
                .max_tokens
                .saturating_sub(active[0].generated)
                .min(MAX_VERIFY_T - 1)
                .min(trunk_rem.saturating_sub(1));
            // Keep speculative batch inside remaining thinking budget so forced `[/THINK]`
            // never invalidates already-committed trunk KV/GDP states.
            if active[0].stream.is_in_think() {
                if let Some(budget) = active[0].req.reasoning_budget {
                    max_rem = max_rem.min(budget.saturating_sub(active[0].stream.reasoning_tokens));
                }
            }
            let suffix_mtp_cap = if engine.weights.mtp.is_some() && !engine.dflash2_replaces_mtp() {
                mtp_rem.saturating_sub(1)
            } else {
                max_rem
            };
            let max_rem_suffix = max_rem.min(suffix_mtp_cap);

            // A1: Unchained SuffixDrafter (AIMD BurstEdit up to 31 verbatim tokens inside MAX_VERIFY_T=32!) + Cross-Session Static Trie!
            let max_live_suffix = active[0].suffix_burst_cap.clamp(8, MAX_SUFFIX_DRAFT.min(MAX_VERIFY_T - 1));
            if max_rem_suffix >= 3 {
                let cap = max_live_suffix.min(max_rem_suffix);
                let draft_opt = active[0]
                    .suffix
                    .try_draft_gated(cap, 4, 3)
                    .or_else(|| active[0].suffix.try_draft_gated(cap, 3, 6))
                    .or_else(|| {
                        static_trie.as_ref().and_then(|tr| {
                            tr.try_draft(
                                &active[0].recent_tail,
                                cap.min(8),
                                140, // >= 0.55 train confidence
                                4,   // >= 4 consecutive tokens so short hits stay on MTP
                            )
                        })
                    });
                if let Some(sd) = draft_opt {
                let lane = &mut active[0];
                let drafts: Vec<u32> = sd.into_iter().take(cap).collect();
                let draft_probs = vec![1.0f32; drafts.len()];
                let mut verify_toks = Vec::with_capacity(1 + drafts.len());
                verify_toks.push(lane.next_tok);
                verify_toks.extend_from_slice(&drafts);
                let (think_adp, ans_adp) = lane.phase_adapter_pair();
                let row_flags = chain_row_think_flags(
                    lane.stream.is_in_think(),
                    lane.stream.is_think_closed(),
                    &verify_toks,
                    tok.special.think,
                    tok.special.think_end,
                );
                let row_adps: Vec<&[(usize, f32)]> = row_flags
                    .iter()
                    .map(|&in_t| if in_t { think_adp.as_slice() } else { ans_adp.as_slice() })
                    .collect();

                // Flush any deferred DFlash2 taps before `forward_trunk` overwrites `df2.tap_buf`!
                if let Some((abs_start, ref abs_rows)) = lane.df2_pending_absorb.take() {
                    let _ = engine.dflash2_absorb_tree_rows(lane.slot, abs_rows, abs_start);
                }

                // Prime MTP with committed `(h(x_{N-1}), x_N)` BEFORE `forward_trunk` overwrites `mtp_last_hidden`!
                let mtp_rides = engine.mtp_rides_dflash2();
                if mtp_rides {
                    let _ = engine.mtp_close(&[(lane.slot, lane.next_tok)]);
                } else if engine.weights.mtp.is_some() && !engine.dflash2_replaces_mtp() {
                    let _ = engine.mtp_reopen(&[lane.slot]);
                    let _ = engine.forward_mtp_prime_one_from_last_h(lane.slot, lane.next_tok);
                }

                let base_pos = engine.state.mgr.trunk_seq[lane.slot].seq_len;
                match engine.forward_trunk(
                    &verify_toks,
                    &[lane.slot as u32],
                    verify_toks.len(),
                    true,
                    &row_adps,
                ) {
                    Ok(preds) => {
                        let (accepted, bonus) = if lane.req.sample.is_greedy() {
                            let mut acc = 0;
                            for (di, &dt) in drafts.iter().enumerate() {
                                if preds[di] == dt {
                                    acc += 1;
                                } else {
                                    break;
                                }
                            }
                            (acc, preds[acc])
                        } else {
                            let rows: Vec<&[f32]> = (0..verify_toks.len())
                                .map(|r| engine.logits_row_f32(r))
                                .collect();
                            verify_chain_stochastic(
                                lane.next_tok,
                                &drafts,
                                &draft_probs,
                                &rows,
                                &lane.req.sample,
                                &mut lane.rng_state,
                            )
                        };

                        let thinking_before = lane.stream.is_in_think();
                        let mut done = false;
                        let mut committed_acc = 0usize;
                        for &dt in &drafts[..accepted] {
                            if lane.force_inject_think_end {
                                break;
                            }
                            committed_acc += 1;
                            if lane.emit_token(&tok, dt) {
                                done = true;
                                break;
                            }
                        }
                        let prev_next_tok = lane.next_tok;
                        if engine.has_dflash2() && lane.should_record_dflash() {
                            let win_len = 1 + committed_acc;
                            if let Ok(rows_bf16) = engine.read_dflash2_tap_slice(0, win_len) {
                                let tr = lane.replay_trace.get_or_insert_with(|| {
                                    ActiveReplayTrace::new(
                                        lane.req.req_id.clone(),
                                        lane.req.adapter_label.clone(),
                                        base_pos as u64,
                                        engine.dflash2_tap_width(),
                                    )
                                });
                                tr.observe_decode_round(
                                    base_pos,
                                    &verify_toks[..win_len],
                                    &rows_bf16,
                                    thinking_before,
                                    false,
                                );
                            }
                        }
                        let final_bonus = if lane.force_inject_think_end {
                            lane.force_inject_think_end = false;
                            tok.special.think_end
                        } else {
                            bonus
                        };
                        if !done {
                            done = lane.emit_token(&tok, final_bonus);
                            lane.next_tok = final_bonus;
                        }
                        // Fused 1-CB ReplaySSM commit + async MTP KV prime!
                        let can_prime = !done
                            && engine.weights.mtp.is_some()
                            && !engine.dflash2_replaces_mtp()
                            && committed_acc > 0
                            && engine.state.mgr.mtp_seq[lane.slot].seq_len + committed_acc
                                <= max_context;
                        let prime_rows: Vec<u32> = if can_prime {
                            (0..committed_acc as u32).collect()
                        } else {
                            Vec::new()
                        };
                        let prime_toks: &[u32] = if can_prime {
                            &drafts[..committed_acc]
                        } else {
                            &[]
                        };
                        if mtp_rides {
                            let mut follow = drafts[..committed_acc].to_vec();
                            follow.push(final_bonus);
                            let _ = engine.commit_suffix_queueing_mtp(
                                lane.slot,
                                base_pos,
                                committed_acc,
                                drafts.len(),
                                &follow,
                            );
                        } else {
                            let _ = engine.commit_and_prime_mtp_async(
                                lane.slot,
                                base_pos,
                                committed_acc,
                                drafts.len(),
                                false,
                                prime_toks,
                                &prime_rows,
                            );
                        }
                        append_committed_history(
                            &mut engine.state.mgr,
                            lane.slot,
                            prev_next_tok,
                            &drafts[..committed_acc],
                        );
                        if !done && engine.has_dflash2() {
                            lane.df2_pending_absorb = Some((
                                base_pos,
                                (0..=(committed_acc as u32)).collect(),
                            ));
                        }
                        // AIMD BurstEdit window adaptation (8..=31): grow +8 on >=75% accept, halve on <40%!
                        if committed_acc * 4 >= drafts.len() * 3 {
                            lane.suffix_burst_cap = (lane.suffix_burst_cap + 8).min(MAX_SUFFIX_DRAFT);
                        } else if committed_acc * 5 < drafts.len() * 2 {
                            lane.suffix_burst_cap = (lane.suffix_burst_cap / 2).max(8);
                        }
                        lane.steps += 1;
                        lane.suffix_rounds += 1;
                        lane.suffix_accepted += committed_acc;
                        metrics.suffix_rounds.fetch_add(1, Ordering::Relaxed);
                        metrics
                            .suffix_proposed
                            .fetch_add(drafts.len() as u64, Ordering::Relaxed);
                        metrics
                            .suffix_accepted
                            .fetch_add(committed_acc as u64, Ordering::Relaxed);

                        if done {
                            engine.wait_pending_async();
                            let finished = active.remove(0);
                            engine.state.mgr.active[finished.slot] = false;
                            let reason = if finished.generated >= finished.req.max_tokens {
                                "length"
                            } else {
                                "stop"
                            };
                            finished.finish_and_send(reason, &metrics, &drafter, &traces, &replay_writer);
                        }
                    }
                    Err(e) => {
                        let finished = active.remove(0);
                        let _ = engine.state.reset_slot(&engine.ctx, finished.slot);
                        engine.state.mgr.active[finished.slot] = false;
                        let _ = finished.req.tx.send(StreamEvent::Error(e.to_string()));
                    }
                }
                continue;
            }
            }

            // A2-DF2: Native 5-layer NemoChonk DFlash2 + Tree-DFlash2 block-diffusion drafter!
            // 100% lossless via single-pass `forward_trunk_tree` (up to 16 nodes = anchor + 15 tree nodes).
            if engine.has_dflash2() && max_rem >= 2 && trunk_rem >= MAX_TREE_NODES {
                let lane = &mut active[0];
                let anchor_pos = engine.state.mgr.trunk_seq[lane.slot].seq_len;
                let df2_ready = if let Some((abs_start, ref abs_rows)) = lane.df2_pending_absorb {
                    abs_start + abs_rows.len() == anchor_pos
                        && engine
                            .dflash2
                            .as_ref()
                            .is_some_and(|d| d.slot_caches[lane.slot].end == abs_start)
                } else {
                    engine.dflash2_slot_aligned(lane.slot)
                };
                if df2_ready {
                    let _ = engine.mtp_close(&[(lane.slot, lane.next_tok)]);
                    let env_nodes: usize = std::env::var("CHONKMETAL_DF2_MAX_NODES")
                        .ok()
                        .and_then(|s| s.parse::<usize>().ok())
                        .unwrap_or(5)
                        .clamp(3, MAX_TREE_NODES - 1);
                    let max_draft = env_nodes.min(max_rem).min(trunk_rem.saturating_sub(1));
                    let (abs_start, abs_rows) = match lane.df2_pending_absorb.take() {
                        Some((s, r)) => (s, Some(r)),
                        None => (anchor_pos, None),
                    };
                    if let Ok(tree) = engine.dflash2_absorb_and_draft_tree(
                        lane.slot,
                        abs_rows.as_deref(),
                        abs_start,
                        lane.next_tok,
                        anchor_pos,
                        max_draft,
                        tree_spec_active,
                        lane.req.sample.temperature,
                    ) {
                        let (think_adp, ans_adp) = lane.phase_adapter_pair();
                        let row_flags = tree_row_think_flags(
                            lane.stream.is_in_think(),
                            lane.stream.is_think_closed(),
                            &tree,
                            tok.special.think,
                            tok.special.think_end,
                        );
                        let row_adps: Vec<&[(usize, f32)]> = row_flags
                            .iter()
                            .map(|&in_t| if in_t { think_adp.as_slice() } else { ans_adp.as_slice() })
                            .collect();
                        match engine.forward_trunk_tree(lane.slot, &tree, &row_adps) {
                            Ok((base_pos, argmax_ids)) => {
                                let mut outcome = if lane.req.sample.is_greedy() {
                                    verify_tree_greedy(&tree, &argmax_ids)
                                } else {
                                    let rows: Vec<&[f32]> = (0..tree.num_nodes())
                                        .map(|r| engine.logits_row_f32(r))
                                        .collect();
                                    verify_tree_stochastic(
                                        &tree,
                                        &rows,
                                        &lane.req.sample,
                                        &mut lane.rng_state,
                                    )
                                };
                                let prev_next_tok = lane.next_tok;
                                let thinking_before = lane.stream.is_in_think();
                                let mut done = false;
                                let mut committed_acc = 0usize;
                                for &dt in &outcome.accepted_tokens {
                                    if lane.force_inject_think_end {
                                        break;
                                    }
                                    committed_acc += 1;
                                    if lane.emit_token(&tok, dt) {
                                        done = true;
                                        break;
                                    }
                                }
                                if committed_acc < outcome.accepted_tokens.len() {
                                    outcome.accepted_tokens.truncate(committed_acc);
                                    outcome.winning_path.truncate(1 + committed_acc);
                                    outcome.winning_leaf = *outcome.winning_path.last().unwrap_or(&0);
                                }
                                if lane.should_record_dflash() {
                                    let win_rows: Vec<u32> = outcome
                                        .winning_path
                                        .iter()
                                        .map(|&n| n as u32)
                                        .collect();
                                    if let Ok(rows_bf16) = engine.read_dflash2_tap_rows(&win_rows) {
                                        let mut committed =
                                            Vec::with_capacity(1 + outcome.accepted_tokens.len());
                                        committed.push(prev_next_tok);
                                        committed.extend_from_slice(&outcome.accepted_tokens);
                                        let tr = lane.replay_trace.get_or_insert_with(|| {
                                            ActiveReplayTrace::new(
                                                lane.req.req_id.clone(),
                                                lane.req.adapter_label.clone(),
                                                base_pos as u64,
                                                engine.dflash2_tap_width(),
                                            )
                                        });
                                        tr.observe_decode_round(
                                            base_pos,
                                            &committed,
                                            &rows_bf16,
                                            thinking_before,
                                            true,
                                        );
                                    }
                                }
                                let final_bonus = if lane.force_inject_think_end {
                                    lane.force_inject_think_end = false;
                                    tok.special.think_end
                                } else {
                                    outcome.bonus_token
                                };
                                let mut follow = outcome.accepted_tokens.clone();
                                follow.push(final_bonus);
                                let _ = engine.commit_tree_verify_queueing_mtp(
                                    lane.slot,
                                    base_pos,
                                    &outcome,
                                    Some(&follow),
                                );
                                append_committed_history(
                                    &mut engine.state.mgr,
                                    lane.slot,
                                    prev_next_tok,
                                    &outcome.accepted_tokens,
                                );

                                let accepted = outcome.accepted_tokens.len();
                                if !done {
                                    done = lane.emit_token(&tok, final_bonus);
                                    lane.next_tok = final_bonus;
                                    lane.df2_pending_absorb = Some((
                                        base_pos,
                                        outcome.winning_path.iter().map(|&n| n as u32).collect(),
                                    ));
                                }

                                lane.steps += 1;
                                lane.tree_rounds += 1;
                                lane.tree_accepted += accepted;
                                metrics.tree_rounds.fetch_add(1, Ordering::Relaxed);
                                metrics
                                    .tree_proposed
                                    .fetch_add((tree.num_nodes() - 1) as u64, Ordering::Relaxed);
                                metrics
                                    .tree_accepted
                                    .fetch_add(accepted as u64, Ordering::Relaxed);

                                if done {
                                    engine.wait_pending_async();
                                    let finished = active.remove(0);
                                    engine.state.mgr.active[finished.slot] = false;
                                    if use_session_suffix && finished.req.record_dflash != Some(false) {
                                        let hist = &engine.state.mgr.token_history[finished.slot];
                                        if hist.len() > finished.prompt_tokens {
                                            push_session_suffix_segment(
                                                &mut session_suffix_segs,
                                                &mut session_suffix_total,
                                                &hist[finished.prompt_tokens..],
                                            );
                                        }
                                    }
                                    let reason = if finished.generated >= finished.req.max_tokens {
                                        "length"
                                    } else {
                                        "stop"
                                    };
                                    finished.finish_and_send(reason, &metrics, &drafter, &traces, &replay_writer);
                                }
                                continue;
                            }
                            Err(e) => {
                                let finished = active.remove(0);
                                let _ = engine.reset_slot_all(finished.slot);
                                engine.state.mgr.active[finished.slot] = false;
                                let _ = finished.req.tx.send(StreamEvent::Error(e.to_string()));
                                continue;
                            }
                        }
                    }
                }
            }

            // Native MTP below drafts from an open, fully written cache. When it rides along with
            // DFlash2 and has fallen behind, plain decode beats drafting from a broken one.
            let native_mtp_ok = !engine.mtp_rides_dflash2()
                || (max_rem >= 2 && matches!(engine.mtp_reopen(&[slot0]), Ok(true)));

            // A2: 8-Node Branching MTP SpecTree verified in ONE `M=8` trunk pass!
            if native_mtp_ok
                && tree_spec_active
                && eff_mtp >= 2
                && engine.weights.mtp.is_some()
                && max_rem >= 3
                && trunk_rem >= MAX_TREE_NODES
                && mtp_rem >= 5
            {
                let lane = &mut active[0];
                if let Ok(tree) = engine.forward_mtp_tree(lane.slot, lane.next_tok) {
                    let (think_adp, ans_adp) = lane.phase_adapter_pair();
                    let row_flags = tree_row_think_flags(
                        lane.stream.is_in_think(),
                        lane.stream.is_think_closed(),
                        &tree,
                        tok.special.think,
                        tok.special.think_end,
                    );
                    let row_adps: Vec<&[(usize, f32)]> = row_flags
                        .iter()
                        .map(|&in_t| if in_t { think_adp.as_slice() } else { ans_adp.as_slice() })
                        .collect();
                    match engine.forward_trunk_tree(lane.slot, &tree, &row_adps) {
                        Ok((base_pos, argmax_ids)) => {
                            let mut outcome = if lane.req.sample.is_greedy() {
                                verify_tree_greedy(&tree, &argmax_ids)
                            } else {
                                let rows: Vec<&[f32]> = (0..tree.num_nodes())
                                    .map(|r| engine.logits_row_f32(r))
                                    .collect();
                                verify_tree_stochastic(
                                    &tree,
                                    &rows,
                                    &lane.req.sample,
                                    &mut lane.rng_state,
                                )
                            };
                            let prev_next_tok = lane.next_tok;
                            // Emit before committing: a budget close can land inside the path.
                            let (accepted, mut done) =
                                emit_accepted_tokens(lane, &tok, &outcome.accepted_tokens);
                            outcome.truncate_accepted(accepted);
                            let _ = engine.commit_tree_verify(lane.slot, base_pos, &outcome);
                            append_committed_history(
                                &mut engine.state.mgr,
                                lane.slot,
                                prev_next_tok,
                                &outcome.accepted_tokens,
                            );

                            let final_bonus = if lane.force_inject_think_end {
                                lane.force_inject_think_end = false;
                                tok.special.think_end
                            } else {
                                outcome.bonus_token
                            };
                            if !done {
                                done = lane.emit_token(&tok, final_bonus);
                                lane.next_tok = final_bonus;
                            }

                            // Sync MTP KV with accepted winning-path nodes (step 1 already added root!)
                            if !done
                                && accepted > 0
                                && engine.state.mgr.mtp_seq[lane.slot].seq_len + accepted
                                    <= max_context
                            {
                                let cur_rows: Vec<u32> = outcome.winning_path[..accepted]
                                    .iter()
                                    .map(|&n| n as u32)
                                    .collect();
                                let _ = engine.forward_mtp_prime_from_cur(
                                    lane.slot,
                                    &outcome.accepted_tokens,
                                    &cur_rows,
                                );
                            }

                            lane.steps += 1;
                            lane.tree_rounds += 1;
                            lane.tree_accepted += accepted;
                            metrics.tree_rounds.fetch_add(1, Ordering::Relaxed);
                            metrics.tree_proposed.fetch_add(3, Ordering::Relaxed);
                            metrics
                                .tree_accepted
                                .fetch_add(accepted as u64, Ordering::Relaxed);

                            if done {
                                engine.wait_pending_async();
                                let finished = active.remove(0);
                                engine.state.mgr.active[finished.slot] = false;
                                if use_session_suffix && finished.req.record_dflash != Some(false) {
                                    let hist = &engine.state.mgr.token_history[finished.slot];
                                    if hist.len() > finished.prompt_tokens {
                                        push_session_suffix_segment(
                                            &mut session_suffix_segs,
                                            &mut session_suffix_total,
                                            &hist[finished.prompt_tokens..],
                                        );
                                    }
                                }
                                let reason = if finished.generated >= finished.req.max_tokens {
                                    "length"
                                } else {
                                    "stop"
                                };
                                finished.finish_and_send(reason, &metrics, &drafter, &traces, &replay_writer);
                            }
                            continue;
                        }
                        Err(e) => {
                            let finished = active.remove(0);
                            let _ = engine.state.reset_slot(&engine.ctx, finished.slot);
                            engine.state.mgr.active[finished.slot] = false;
                            let _ = finished.req.tx.send(StreamEvent::Error(e.to_string()));
                            continue;
                        }
                    }
                }
            }

            // A3: Chain MTP + Unchained Hybrid Suffix Escalation
            // When DFlash2 is active and `max_rem < 2` (e.g. final token before reasoning budget or
            // `max_tokens`), skip MTP-1 and fall cleanly into Path C so DFlash2 tap state and
            // `.df2span` replay continuity stay intact across the boundary.
            let chain_cap = max_rem.min(mtp_rem);
            if native_mtp_ok
                && eff_mtp > 0
                && engine.weights.mtp.is_some()
                && chain_cap >= 1
                && !(engine.has_dflash2() && max_rem < 2)
            {
                let lane = &mut active[0];
                let adaptive_d = if fixed_mtp {
                    adaptive_solo_mtp_depth(eff_mtp, lane.mtp_accept_ewma)
                } else {
                    lane.mtp_cur_depth.clamp(1, eff_mtp)
                };
                let chain_depth = adaptive_d.min(chain_cap);

                // Fast-path: 1-Command-Buffer Fused MTP Draft + Trunk Verify (lossless for BOTH T=0 & T>0)!
                // Collapses `chain_depth` MTP drafts + `M=1+chain_depth` trunk verify into ONE Metal CB
                // (using fast argmax instead of 2-pass top2 softmax), falling back to separate draft+escalate
                // only when a >=3-token suffix match with >=2 continuation tokens can escalate drafts up to 12 tokens.
                let use_fused_1cb = lane.suffix.try_draft_gated(2, 3, 2).is_none()
                    && !(lane.has_phase_gated_adapter() && lane.stream.is_in_think());

                if use_fused_1cb {
                    let eff_adp = lane.effective_adapters();
                    let row_adps: Vec<&[(usize, f32)]> = vec![&eff_adp; 1 + chain_depth];
                    let base_pos = engine.state.mgr.trunk_seq[lane.slot].seq_len;
                    let allow_const_b = lane.req.sample.is_greedy() && chain_depth == 3;
                    match engine.forward_mtp_chain_and_verify_ex(
                        lane.slot,
                        lane.next_tok,
                        chain_depth,
                        allow_const_b,
                        &row_adps,
                    ) {
                        Ok((drafts, preds, branch_b_active)) => {
                            let mut branch_b_hit = false;
                            let mut acc_toks: Vec<u32> = Vec::with_capacity(drafts.len());
                            let bonus = if lane.req.sample.is_greedy() {
                                if !drafts.is_empty() && preds[0] == drafts[0] {
                                    let chain_limit = if branch_b_active { 2.min(drafts.len()) } else { drafts.len() };
                                    for (di, &dt) in drafts[..chain_limit].iter().enumerate() {
                                        if preds[di] == dt {
                                            acc_toks.push(dt);
                                        } else {
                                            break;
                                        }
                                    }
                                    preds[acc_toks.len()]
                                } else if branch_b_active && drafts.len() == 3 && preds[0] == drafts[2] {
                                    branch_b_hit = true;
                                    acc_toks.push(drafts[2]);
                                    preds[3]
                                } else {
                                    preds[0]
                                }
                            } else {
                                let rows: Vec<&[f32]> = (0..=drafts.len())
                                    .map(|r| engine.logits_row_f32(r))
                                    .collect();
                                let dummy_probs = vec![1.0f32; drafts.len()];
                                let (acc, b_tok) = verify_chain_stochastic(
                                    lane.next_tok,
                                    &drafts,
                                    &dummy_probs,
                                    &rows,
                                    &lane.req.sample,
                                    &mut lane.rng_state,
                                );
                                acc_toks.extend_from_slice(&drafts[..acc]);
                                b_tok
                            };

                            let prev_next_tok = lane.next_tok;
                            let mut done = false;
                            let mut committed_acc = 0usize;
                            for &dt in &acc_toks {
                                if lane.force_inject_think_end {
                                    break;
                                }
                                committed_acc += 1;
                                if lane.emit_token(&tok, dt) {
                                    done = true;
                                    break;
                                }
                            }
                            let committed_branch_b = branch_b_hit && committed_acc == 1;
                            let final_bonus = if lane.force_inject_think_end {
                                lane.force_inject_think_end = false;
                                tok.special.think_end
                            } else {
                                bonus
                            };
                            if !done {
                                done = lane.emit_token(&tok, final_bonus);
                                lane.next_tok = final_bonus;
                            }

                            if chain_depth > 1 {
                                engine.state.mgr.mtp_seq[lane.slot]
                                    .trim_tail(&mut engine.state.mgr.pool, chain_depth - 1);
                                engine.state.sync_page_tables(lane.slot);
                            }
                            let can_prime = !done
                                && committed_acc > 0
                                && engine.state.mgr.mtp_seq[lane.slot].seq_len + committed_acc
                                    <= max_context;
                            let prime_rows: Vec<u32> = if can_prime {
                                (0..committed_acc as u32).collect()
                            } else {
                                Vec::new()
                            };
                            let prime_toks: &[u32] = if can_prime {
                                &acc_toks[..committed_acc]
                            } else {
                                &[]
                            };
                            let _ = engine.commit_and_prime_mtp_async(
                                lane.slot,
                                base_pos,
                                committed_acc,
                                drafts.len(),
                                committed_branch_b,
                                prime_toks,
                                &prime_rows,
                            );
                            append_committed_history(
                                &mut engine.state.mgr,
                                lane.slot,
                                prev_next_tok,
                                &acc_toks[..committed_acc],
                            );

                            let accept_rate = committed_acc as f32 / drafts.len().max(1) as f32;
                            lane.mtp_accept_ewma = 0.75 * lane.mtp_accept_ewma + 0.25 * accept_rate;
                            lane.mtp_cur_depth = next_solo_mtp_depth(
                                lane.mtp_cur_depth,
                                eff_mtp,
                                committed_acc,
                                drafts.len(),
                                &mut lane.mtp_miss_streak,
                            );
                            lane.steps += 1;
                            lane.mtp_rounds += 1;
                            lane.mtp_accepted += committed_acc;
                            metrics.mtp_rounds.fetch_add(1, Ordering::Relaxed);
                            metrics
                                .mtp_proposed
                                .fetch_add(drafts.len() as u64, Ordering::Relaxed);
                            metrics
                                .mtp_accepted
                                .fetch_add(committed_acc as u64, Ordering::Relaxed);
                            if done {
                                engine.wait_pending_async();
                                let finished = active.remove(0);
                                engine.state.mgr.active[finished.slot] = false;
                                if use_session_suffix && finished.req.record_dflash != Some(false) {
                                    let hist = &engine.state.mgr.token_history[finished.slot];
                                    if hist.len() > finished.prompt_tokens {
                                        push_session_suffix_segment(
                                            &mut session_suffix_segs,
                                            &mut session_suffix_total,
                                            &hist[finished.prompt_tokens..],
                                        );
                                    }
                                }
                                let reason = if finished.generated >= finished.req.max_tokens {
                                    "length"
                                } else {
                                    "stop"
                                };
                                finished.finish_and_send(reason, &metrics, &drafter, &traces, &replay_writer);
                            }
                        }
                        Err(e) => {
                            let finished = active.remove(0);
                            let _ = engine.state.reset_slot(&engine.ctx, finished.slot);
                            engine.state.mgr.active[finished.slot] = false;
                            let _ = finished.req.tx.send(StreamEvent::Error(e.to_string()));
                        }
                    }
                    continue;
                }

                let mut drafts = Vec::with_capacity(eff_mtp);
                let mut draft_probs = Vec::with_capacity(eff_mtp);
                let mut cur_t = lane.next_tok;
                for d in 0..chain_depth {
                    match engine.forward_mtp_batch(&[lane.slot], &[cur_t], d == 0) {
                        Ok(res) => {
                            let (dt, dp) = res[0];
                            drafts.push(dt);
                            draft_probs.push(dp);
                            cur_t = dt;
                        }
                        Err(_) => break,
                    }
                }
                let chain_drafted = drafts.len();
                let mut is_hybrid = false;
                let esc_cap = MAX_SUFFIX_DRAFT.min(max_rem).min(mtp_rem.saturating_sub(1));
                if let Some(esc) = lane.suffix.try_escalate_with_draft_min(
                    &drafts,
                    4,
                    2,
                    esc_cap,
                ) {
                    let old_len = drafts.len();
                    drafts = esc.into_iter().take(esc_cap).collect();
                    draft_probs.resize(drafts.len(), 1.0);
                    is_hybrid = drafts.len() > old_len;
                }

                if !drafts.is_empty() {
                    let mut verify_toks = Vec::with_capacity(1 + drafts.len());
                    verify_toks.push(lane.next_tok);
                    verify_toks.extend_from_slice(&drafts);
                    let (think_adp, ans_adp) = lane.phase_adapter_pair();
                    let row_flags = chain_row_think_flags(
                        lane.stream.is_in_think(),
                        lane.stream.is_think_closed(),
                        &verify_toks,
                        tok.special.think,
                        tok.special.think_end,
                    );
                    let row_adps: Vec<&[(usize, f32)]> = row_flags
                        .iter()
                        .map(|&in_t| if in_t { think_adp.as_slice() } else { ans_adp.as_slice() })
                        .collect();

                    match engine.forward_trunk(
                        &verify_toks,
                        &[lane.slot as u32],
                        verify_toks.len(),
                        true,
                        &row_adps,
                    ) {
                        Ok(preds) => {
                            let (accepted, bonus) = if lane.req.sample.is_greedy() {
                                let mut acc = 0;
                                for (di, &dt) in drafts.iter().enumerate() {
                                    if preds[di] == dt {
                                        acc += 1;
                                    } else {
                                        break;
                                    }
                                }
                                (acc, preds[acc])
                            } else {
                                let rows: Vec<&[f32]> = (0..verify_toks.len())
                                    .map(|r| engine.logits_row_f32(r))
                                    .collect();
                                verify_chain_stochastic(
                                    lane.next_tok,
                                    &drafts,
                                    &draft_probs,
                                    &rows,
                                    &lane.req.sample,
                                    &mut lane.rng_state,
                                )
                            };

                            let prev_next_tok = lane.next_tok;
                            // A budget close can land inside the batch: rollback/commit only up to it.
                            let (accepted, mut done) =
                                emit_accepted_tokens(lane, &tok, &drafts[..accepted]);
                            let final_bonus = if lane.force_inject_think_end {
                                lane.force_inject_think_end = false;
                                tok.special.think_end
                            } else {
                                bonus
                            };
                            if !done {
                                done = lane.emit_token(&tok, final_bonus);
                                lane.next_tok = final_bonus;
                            }

                            let _ = engine.rollback_mtp_verify(
                                lane.slot,
                                0,
                                1,
                                accepted,
                                drafts.len(),
                            );
                            append_committed_history(
                                &mut engine.state.mgr,
                                lane.slot,
                                prev_next_tok,
                                &drafts[..accepted],
                            );
                            let accept_rate = accepted as f32 / drafts.len().max(1) as f32;
                            lane.mtp_accept_ewma = 0.75 * lane.mtp_accept_ewma + 0.25 * accept_rate;
                            lane.mtp_cur_depth = next_solo_mtp_depth(
                                lane.mtp_cur_depth,
                                eff_mtp,
                                accepted,
                                drafts.len(),
                                &mut lane.mtp_miss_streak,
                            );
                            // Keep only d=0 root MTP entry, then prime accepted drafts with exact trunk hiddens!
                            if chain_drafted > 1 {
                                engine.state.mgr.mtp_seq[lane.slot]
                                    .trim_tail(&mut engine.state.mgr.pool, chain_drafted - 1);
                                engine.state.sync_page_tables(lane.slot);
                            }
                            if !done
                                && accepted > 0
                                && engine.state.mgr.mtp_seq[lane.slot].seq_len + accepted
                                    <= max_context
                            {
                                let cur_rows: Vec<u32> = (0..accepted as u32).collect();
                                let _ = engine.forward_mtp_prime_from_cur_async(
                                    lane.slot,
                                    &drafts[..accepted],
                                    &cur_rows,
                                );
                            }
                            lane.steps += 1;
                            if is_hybrid {
                                lane.hybrid_rounds += 1;
                                lane.hybrid_accepted += accepted;
                                metrics.hybrid_rounds.fetch_add(1, Ordering::Relaxed);
                                metrics
                                    .hybrid_proposed
                                    .fetch_add(drafts.len() as u64, Ordering::Relaxed);
                                metrics
                                    .hybrid_accepted
                                    .fetch_add(accepted as u64, Ordering::Relaxed);
                            } else {
                                lane.mtp_rounds += 1;
                                lane.mtp_accepted += accepted;
                                metrics.mtp_rounds.fetch_add(1, Ordering::Relaxed);
                                metrics
                                    .mtp_proposed
                                    .fetch_add(drafts.len() as u64, Ordering::Relaxed);
                                metrics
                                    .mtp_accepted
                                    .fetch_add(accepted as u64, Ordering::Relaxed);
                            }
                            if done {
                                engine.wait_pending_async();
                                let finished = active.remove(0);
                                engine.state.mgr.active[finished.slot] = false;
                                if use_session_suffix && finished.req.record_dflash != Some(false) {
                                    let hist = &engine.state.mgr.token_history[finished.slot];
                                    if hist.len() > finished.prompt_tokens {
                                        push_session_suffix_segment(
                                            &mut session_suffix_segs,
                                            &mut session_suffix_total,
                                            &hist[finished.prompt_tokens..],
                                        );
                                    }
                                }
                                let reason = if finished.generated >= finished.req.max_tokens {
                                    "length"
                                } else {
                                    "stop"
                                };
                                finished.finish_and_send(reason, &metrics, &drafter, &traces, &replay_writer);
                            }
                        }
                        Err(e) => {
                            let finished = active.remove(0);
                            let _ = engine.state.reset_slot(&engine.ctx, finished.slot);
                            engine.state.mgr.active[finished.slot] = false;
                            let _ = finished.req.tx.send(StreamEvent::Error(e.to_string()));
                        }
                    }
                    continue;
                }
            }
        }

        // ====================================================================
        // Path B-DF2: Multi-Lane (`B = 2..=4`) Batched Linear DFlash2 Speculation!
        //   Drafts K linear tokens per lane (`t_per_slot = 1 + K`, default K=2 -> M <= 12)
        //   verified in ONE coalesced trunk pass + ONE multi-lane DFlash2 absorb + async ReplaySSM!
        // ====================================================================
        if step_drafter == StepDrafter::DFlash2 {
            flush_pending_taps(&mut engine, &mut active);
            // Concurrency-adaptive linear DFlash2 depth stays strictly inside M <= 8 sg8 wave:
            //   B=2 -> K=2 (M=6, +26% over Path C)
            //   B=3 -> K=1 (M=6)
            //   B=4 -> K=1 (M=8, disable via CHONKMETAL_DF2_MULTILANE_B4=0 if Path C wins)
            let b4_enabled = std::env::var("CHONKMETAL_DF2_MULTILANE_B4")
                .ok()
                .map_or(true, |v| v != "0" && !v.eq_ignore_ascii_case("false"));
            let default_k = if cur_b == 2 { 2usize } else { 1usize };
            let ml_k = std::env::var("CHONKMETAL_DF2_MULTILANE_K")
                .ok()
                .and_then(|s| s.parse::<usize>().ok())
                .unwrap_or(default_k)
                .clamp(1, 3);
            let t_per_slot = 1 + ml_k;
            let all_ready = (cur_b < 4 || b4_enabled) && active.iter().all(|l| {
                !l.force_inject_think_end
                    && l.req.max_tokens.saturating_sub(l.generated) >= t_per_slot
                    && engine.state.mgr.trunk_seq[l.slot].seq_len + t_per_slot <= max_context
                    && engine.dflash2_slot_aligned(l.slot)
                    && (!l.stream.is_in_think()
                        || l.req
                            .reasoning_budget
                            .map_or(true, |b| b.saturating_sub(l.stream.reasoning_tokens) >= t_per_slot))
            });
            if all_ready {
                let serial_df2 = std::env::var_os("CHONKMETAL_SERIAL_DF2_MULTILANE").is_some();
                let mut lane_drafts: Vec<Vec<u32>> = Vec::with_capacity(cur_b);
                let mut draft_ok = true;
                if serial_df2 {
                    for lane in &active {
                        let anchor_pos = engine.state.mgr.trunk_seq[lane.slot].seq_len;
                        match engine.dflash2_absorb_and_draft_tree(
                            lane.slot,
                            None,
                            anchor_pos,
                            lane.next_tok,
                            anchor_pos,
                            ml_k,
                            false,
                            lane.req.sample.temperature,
                        ) {
                            Ok(tree) if tree.num_nodes() == t_per_slot => {
                                lane_drafts.push(tree.active_tokens()[1..].to_vec());
                            }
                            _ => {
                                draft_ok = false;
                                break;
                            }
                        }
                    }
                } else {
                    let lane_reqs: Vec<(usize, u32, usize, f32)> = active
                        .iter()
                        .map(|l| {
                            (
                                l.slot,
                                l.next_tok,
                                engine.state.mgr.trunk_seq[l.slot].seq_len,
                                l.req.sample.temperature,
                            )
                        })
                        .collect();
                    match engine.dflash2_draft_multilane(&lane_reqs, ml_k) {
                        Ok(drafts) if drafts.len() == cur_b => {
                            lane_drafts = drafts;
                        }
                        _ => {
                            draft_ok = false;
                        }
                    }
                }
                if draft_ok {
                    let mut verify_toks = Vec::with_capacity(cur_b * t_per_slot);
                    let mut step_slots = Vec::with_capacity(cur_b);
                    let mut eff_adps: Vec<Vec<(usize, f32)>> = Vec::with_capacity(cur_b);
                    let mut base_positions = Vec::with_capacity(cur_b);
                    for (bi, lane) in active.iter().enumerate() {
                        verify_toks.push(lane.next_tok);
                        verify_toks.extend_from_slice(&lane_drafts[bi]);
                        step_slots.push(lane.slot as u32);
                        eff_adps.push(lane.effective_adapters());
                        base_positions.push(engine.state.mgr.trunk_seq[lane.slot].seq_len);
                    }
                    let mut adp_refs: Vec<&[(usize, f32)]> = Vec::with_capacity(cur_b * t_per_slot);
                    for a in &eff_adps {
                        for _ in 0..t_per_slot {
                            adp_refs.push(a.as_slice());
                        }
                    }
                    match engine.forward_trunk(&verify_toks, &step_slots, t_per_slot, true, &adp_refs) {
                        Ok(preds) => {
                            let mut completed_indices = Vec::new();
                            let mut commit_lanes: Vec<(usize, usize, usize)> = Vec::with_capacity(cur_b);
                            let mut absorb_items: Vec<(usize, usize, usize, usize)> = Vec::with_capacity(cur_b);
                            let dummy_probs = vec![1.0f32; ml_k];
                            for (bi, lane) in active.iter_mut().enumerate() {
                                let base_row = bi * t_per_slot;
                                let drafts = &lane_drafts[bi];
                                let (accepted, bonus) = if lane.req.sample.is_greedy() {
                                    let mut acc = 0usize;
                                    for (di, &dt) in drafts.iter().enumerate() {
                                        if preds[base_row + di] == dt {
                                            acc += 1;
                                        } else {
                                            break;
                                        }
                                    }
                                    (acc, preds[base_row + acc])
                                } else {
                                    let rows: Vec<&[f32]> = (0..t_per_slot)
                                        .map(|r| engine.logits_row_f32(base_row + r))
                                        .collect();
                                    verify_chain_stochastic(
                                        lane.next_tok,
                                        drafts,
                                        &dummy_probs,
                                        &rows,
                                        &lane.req.sample,
                                        &mut lane.rng_state,
                                    )
                                };
                                let prev_next_tok = lane.next_tok;
                                let mut done = false;
                                let mut committed_acc = 0usize;
                                for &dt in &drafts[..accepted] {
                                    if lane.force_inject_think_end {
                                        break;
                                    }
                                    committed_acc += 1;
                                    if lane.emit_token(&tok, dt) {
                                        done = true;
                                        break;
                                    }
                                }
                                let final_bonus = if lane.force_inject_think_end {
                                    lane.force_inject_think_end = false;
                                    tok.special.think_end
                                } else {
                                    bonus
                                };
                                if !done {
                                    done = lane.emit_token(&tok, final_bonus);
                                    lane.next_tok = final_bonus;
                                }
                                commit_lanes.push((lane.slot, bi, committed_acc));
                                append_committed_history(
                                    &mut engine.state.mgr,
                                    lane.slot,
                                    prev_next_tok,
                                    &drafts[..committed_acc],
                                );
                                if !done {
                                    absorb_items.push((
                                        lane.slot,
                                        base_row,
                                        base_positions[bi],
                                        1 + committed_acc,
                                    ));
                                }
                                lane.steps += 1;
                                lane.tree_rounds += 1;
                                lane.tree_accepted += committed_acc;
                                metrics.multilane_spec_rounds.fetch_add(1, Ordering::Relaxed);
                                metrics
                                    .multilane_spec_accepted
                                    .fetch_add(committed_acc as u64, Ordering::Relaxed);
                                metrics.tree_rounds.fetch_add(1, Ordering::Relaxed);
                                metrics
                                    .tree_proposed
                                    .fetch_add(ml_k as u64, Ordering::Relaxed);
                                metrics
                                    .tree_accepted
                                    .fetch_add(committed_acc as u64, Ordering::Relaxed);
                                if done {
                                    completed_indices.push(bi);
                                }
                            }
                            let _ = engine.dflash2_absorb_multilane_contiguous(&absorb_items);
                            let _ = engine.commit_multilane_trunk_async(&commit_lanes, cur_b, t_per_slot);
                            if !completed_indices.is_empty() {
                                engine.wait_pending_async();
                            }
                            for &idx in completed_indices.iter().rev() {
                                let finished = active.remove(idx);
                                engine.state.mgr.active[finished.slot] = false;
                                let reason = if finished.generated >= finished.req.max_tokens {
                                    "length"
                                } else {
                                    "stop"
                                };
                                finished.finish_and_send(reason, &metrics, &drafter, &traces, &replay_writer);
                            }
                            continue;
                        }
                        Err(e) => {
                            let msg = e.to_string();
                            for lane in active.drain(..) {
                                let _ = engine.reset_slot_all(lane.slot);
                                engine.state.mgr.active[lane.slot] = false;
                                let _ = lane.req.tx.send(StreamEvent::Error(msg.clone()));
                            }
                            continue;
                        }
                    }
                }
            }
        }

        // ====================================================================
        // Path B: Multi-Lane (`B = 2..=4`) Lockstep Speculative Verification
        //   Drafts 1 token/lane (SuffixDrafter or batched depth-1 MTP -> M = 2*B <= 8)
        //   verified in ONE lockstep trunk pass + ONE fused async rollback+prime CB!
        // ====================================================================
        let lanes_have_room = step_drafter == StepDrafter::Mtp
            && active.iter().all(|l| {
                !l.force_inject_think_end
                    && l.req.max_tokens.saturating_sub(l.generated) >= 2
                    && engine.state.mgr.trunk_seq[l.slot].seq_len + 2 <= max_context
                    && engine.state.mgr.mtp_seq[l.slot].seq_len + 2 <= max_context
                    && (!l.stream.is_in_think()
                        || l.req
                            .reasoning_budget
                            .map_or(true, |b| b.saturating_sub(l.stream.reasoning_tokens) >= 2))
            });
        if lanes_have_room {
            // Lanes that just decoded alone or took a plain step have pairs queued: write them now.
            let slots: Vec<usize> = active.iter().map(|l| l.slot).collect();
            if let Err(e) = engine.mtp_reopen(&slots) {
                eprintln!("[chonkmetal] MTP catch-up failed, decoding without speculation: {e}");
            }
        }
        if lanes_have_room
            && active.iter().all(|l| {
                engine.state.mgr.mtp_seq[l.slot].seq_len + 1
                    == engine.state.mgr.trunk_seq[l.slot].seq_len
            })
        {
            flush_pending_taps(&mut engine, &mut active);
            let mut draft_toks = vec![0u32; cur_b];
            let mut draft_probs = vec![1.0f32; cur_b];
            let mut mtp_slots = Vec::new();
            let mut mtp_next_toks = Vec::new();
            let mut mtp_lane_idxs = Vec::new();
            let mut suffix_prime_lanes = Vec::new();

            for (bi, lane) in active.iter().enumerate() {
                if let Some(sd) = lane.suffix.try_draft_gated(1, 4, 1) {
                    draft_toks[bi] = sd[0];
                    draft_probs[bi] = 1.0;
                    suffix_prime_lanes.push((lane.slot, lane.next_tok));
                } else {
                    mtp_slots.push(lane.slot);
                    mtp_next_toks.push(lane.next_tok);
                    mtp_lane_idxs.push(bi);
                }
            }

            // Prime MTP KV for suffix-drafted lanes BEFORE `forward_trunk` overwrites `mtp_last_hidden`!
            for (slot, next_tok) in suffix_prime_lanes {
                let _ = engine.forward_mtp_prime_one_from_last_h(slot, next_tok);
            }

            let mtp_ok = if !mtp_slots.is_empty() {
                match engine.forward_mtp_batch(&mtp_slots, &mtp_next_toks, true) {
                    Ok(res) => {
                        for (j, &(dt, dp)) in res.iter().enumerate() {
                            let bi = mtp_lane_idxs[j];
                            draft_toks[bi] = dt;
                            draft_probs[bi] = dp;
                        }
                        true
                    }
                    Err(_) => false,
                }
            } else {
                true
            };

            if mtp_ok {
                let mut verify_toks = Vec::with_capacity(cur_b * 2);
                let mut step_slots = Vec::with_capacity(cur_b);
                let mut eff_adps: Vec<Vec<(usize, f32)>> = Vec::with_capacity(cur_b);
                for (bi, lane) in active.iter().enumerate() {
                    verify_toks.push(lane.next_tok);
                    verify_toks.push(draft_toks[bi]);
                    step_slots.push(lane.slot as u32);
                    eff_adps.push(lane.effective_adapters());
                }
                let base_positions: Vec<usize> = active
                    .iter()
                    .map(|l| engine.state.mgr.trunk_seq[l.slot].seq_len)
                    .collect();
                let mut adp_refs: Vec<&[(usize, f32)]> = Vec::with_capacity(cur_b * 2);
                for a in &eff_adps {
                    adp_refs.push(a.as_slice());
                    adp_refs.push(a.as_slice());
                }

                match engine.forward_trunk(&verify_toks, &step_slots, 2, true, &adp_refs) {
                    Ok(preds) => {
                        let mut completed_indices = Vec::new();
                        let mut commit_lanes: Vec<(usize, usize, usize)> = Vec::with_capacity(cur_b);
                        let mut async_prime_items: Vec<(usize, u32, u32)> = Vec::with_capacity(cur_b);
                        let mut absorb_items: Vec<(usize, usize, usize, usize)> = Vec::new();
                        let mtp_rides = engine.mtp_rides_dflash2();
                        for (bi, lane) in active.iter_mut().enumerate() {
                            let base_row = bi * 2;
                            let (accepted, bonus) = if lane.req.sample.is_greedy() {
                                if preds[base_row] == draft_toks[bi] {
                                    (1usize, preds[base_row + 1])
                                } else {
                                    (0usize, preds[base_row])
                                }
                            } else {
                                let rows = [
                                    engine.logits_row_f32(base_row),
                                    engine.logits_row_f32(base_row + 1),
                                ];
                                verify_chain_stochastic(
                                    lane.next_tok,
                                    &[draft_toks[bi]],
                                    &[draft_probs[bi]],
                                    &rows,
                                    &lane.req.sample,
                                    &mut lane.rng_state,
                                )
                            };

                            let prev_next_tok = lane.next_tok;
                            commit_lanes.push((lane.slot, bi, accepted));
                            append_committed_history(
                                &mut engine.state.mgr,
                                lane.slot,
                                prev_next_tok,
                                &draft_toks[bi..bi + accepted],
                            );

                            let mut done = false;
                            if accepted == 1 && !lane.force_inject_think_end {
                                done = lane.emit_token(&tok, draft_toks[bi]);
                            }
                            if !done {
                                let fb = if lane.force_inject_think_end {
                                    lane.force_inject_think_end = false;
                                    tok.special.think_end
                                } else {
                                    bonus
                                };
                                done = lane.emit_token(&tok, fb);
                                lane.next_tok = fb;
                            }
                            // Keep DFlash2 aligned so the lane can go back to it when it is alone.
                            if !done
                                && engine.dflash2.as_ref().is_some_and(|d| {
                                    d.slot_caches[lane.slot].end == base_positions[bi]
                                })
                            {
                                absorb_items.push((lane.slot, base_row, base_positions[bi], 1 + accepted));
                            }
                            if (!done || mtp_rides)
                                && accepted > 0
                                && engine.state.mgr.mtp_seq[lane.slot].seq_len + 1 <= max_context
                            {
                                async_prime_items.push((lane.slot, draft_toks[bi], base_row as u32));
                            }
                            lane.steps += 1;
                            lane.mtp_rounds += 1;
                            lane.mtp_accepted += accepted;
                            metrics.multilane_spec_rounds.fetch_add(1, Ordering::Relaxed);
                            metrics
                                .multilane_spec_accepted
                                .fetch_add(accepted as u64, Ordering::Relaxed);
                            metrics.mtp_rounds.fetch_add(1, Ordering::Relaxed);
                            metrics.mtp_proposed.fetch_add(1, Ordering::Relaxed);
                            metrics
                                .mtp_accepted
                                .fetch_add(accepted as u64, Ordering::Relaxed);
                            if done {
                                completed_indices.push(bi);
                            }
                        }
                        let _ = engine.dflash2_absorb_multilane_async(&absorb_items);
                        let _ = engine.commit_and_prime_multilane_mtp_async(
                            &commit_lanes,
                            cur_b,
                            &async_prime_items,
                        );
                        if !completed_indices.is_empty() {
                            engine.wait_pending_async();
                        }
                        for &idx in completed_indices.iter().rev() {
                            let finished = active.remove(idx);
                            engine.state.mgr.active[finished.slot] = false;
                            let reason = if finished.generated >= finished.req.max_tokens {
                                "length"
                            } else {
                                "stop"
                            };
                            finished.finish_and_send(reason, &metrics, &drafter, &traces, &replay_writer);
                        }
                        continue;
                    }
                    Err(e) => {
                        let msg = e.to_string();
                        for lane in active.drain(..) {
                            engine.state.mgr.active[lane.slot] = false;
                            let _ = lane.req.tx.send(StreamEvent::Error(msg.clone()));
                        }
                        continue;
                    }
                }
            }
        }

        // ====================================================================
        // Path C: Standard Batched Lockstep Decode (`B = 4..=8` or `eff_mtp == 0`)
        // ====================================================================
        // If solo or multi-lane falls through here (e.g. `force_inject_think_end` or `max_rem == 1`),
        // flush any deferred DFlash2 taps before `forward_trunk` overwrites `df2.tap_buf` so
        // DFlash2 stays synchronized across `[/THINK]` transitions and replay keeps full ctx.
        flush_pending_taps(&mut engine, &mut active);
        let mut step_toks = Vec::with_capacity(cur_b);
        let mut step_slots = Vec::with_capacity(cur_b);
        let mut eff_adps: Vec<Vec<(usize, f32)>> = Vec::with_capacity(cur_b);
        let mut base_positions: Vec<usize> = Vec::with_capacity(cur_b);
        for lane in &mut active {
            if lane.force_inject_think_end {
                lane.force_inject_think_end = false;
                lane.next_tok = tok.special.think_end;
                let _ = lane.stream.push_token(&tok, tok.special.think_end);
            }
            step_toks.push(lane.next_tok);
            step_slots.push(lane.slot as u32);
            eff_adps.push(lane.effective_adapters());
            base_positions.push(engine.state.mgr.trunk_seq[lane.slot].seq_len);
        }
        let solo_base_pos = if cur_b == 1 {
            Some(base_positions[0])
        } else {
            None
        };
        let solo_thinking_before = if cur_b == 1 {
            active[0].stream.is_in_think()
        } else {
            false
        };
        let adp_refs: Vec<&[(usize, f32)]> = eff_adps.iter().map(|v| v.as_slice()).collect();
        let close_items: Vec<(usize, u32)> =
            active.iter().map(|l| (l.slot, l.next_tok)).collect();
        let _ = engine.mtp_close(&close_items);

        match engine.forward_trunk(&step_toks, &step_slots, 1, false, &adp_refs) {
            Ok(argmax_ids) => {
                if cur_b > 1 {
                    metrics.multilane_plain_steps.fetch_add(1, Ordering::Relaxed);
                }
                if let Some(base_pos) = solo_base_pos {
                    if engine.has_dflash2() && active[0].should_record_dflash() {
                        if let Ok(rows_bf16) = engine.read_dflash2_tap_slice(0, 1) {
                            let lane = &mut active[0];
                            let tr = lane.replay_trace.get_or_insert_with(|| {
                                ActiveReplayTrace::new(
                                    lane.req.req_id.clone(),
                                    lane.req.adapter_label.clone(),
                                    base_pos as u64,
                                    engine.dflash2_tap_width(),
                                )
                            });
                            tr.observe_decode_round(
                                base_pos,
                                &[step_toks[0]],
                                &rows_bf16,
                                solo_thinking_before,
                                false,
                            );
                        }
                    }
                }
                let mut completed_indices = Vec::new();
                for (bi, lane) in active.iter_mut().enumerate() {
                    let chosen = if lane.req.sample.is_greedy() {
                        argmax_ids[bi]
                    } else {
                        let counts: Vec<(u32, u32)> =
                            lane.recent_counts.iter().map(|(&k, &v)| (k, v)).collect();
                        sample_from_logits(
                            engine.logits_row_f32(bi),
                            &lane.req.sample,
                            &counts,
                            &mut lane.rng_state,
                        )
                    };
                    lane.steps += 1;
                    append_committed_history(&mut engine.state.mgr, lane.slot, step_toks[bi], &[]);
                    lane.next_tok = chosen;
                    if lane.emit_token(&tok, chosen)
                        || engine.state.mgr.trunk_seq[lane.slot].seq_len >= max_context
                    {
                        completed_indices.push(bi);
                    }
                }
                let queue_items: Vec<(usize, usize, u32, u32)> = active
                    .iter()
                    .enumerate()
                    .map(|(bi, l)| (l.slot, base_positions[bi], bi as u32, l.next_tok))
                    .collect();
                let _ = engine.mtp_queue_rows_async(&queue_items);
                if let Some(base_pos) = solo_base_pos {
                    if engine.has_dflash2() && !completed_indices.contains(&0) {
                        active[0].df2_pending_absorb = Some((base_pos, vec![0]));
                    }
                } else if engine.has_dflash2() {
                    let absorb_items: Vec<(usize, usize, usize, usize)> = active
                        .iter()
                        .enumerate()
                        .filter(|(bi, lane)| {
                            !completed_indices.contains(bi)
                                && engine.dflash2.as_ref().is_some_and(|d| {
                                    d.slot_caches[lane.slot].end == base_positions[*bi]
                                })
                        })
                        .map(|(bi, lane)| (lane.slot, bi, base_positions[bi], 1))
                        .collect();
                    let _ = engine.dflash2_absorb_multilane_contiguous(&absorb_items);
                }
                for &idx in completed_indices.iter().rev() {
                    let finished = active.remove(idx);
                    let hit_ctx = engine.state.mgr.trunk_seq[finished.slot].seq_len >= max_context;
                    engine.state.mgr.active[finished.slot] = false;
                    let reason = if finished.generated >= finished.req.max_tokens || hit_ctx {
                        "length"
                    } else {
                        "stop"
                    };
                    finished.finish_and_send(reason, &metrics, &drafter, &traces, &replay_writer);
                }
            }
            Err(e) => {
                let msg = e.to_string();
                for lane in active.drain(..) {
                    engine.state.mgr.active[lane.slot] = false;
                    let _ = lane.req.tx.send(StreamEvent::Error(msg.clone()));
                }
            }
        }
    }
    *lanes = active;
}

#[allow(clippy::too_many_arguments)]
fn handle_live_cmd(
    cmd: SchedulerCmd,
    engine: &mut ChonkEngine,
    l2_index: &mut L2PrefixIndex,
    pending: &mut Vec<ScheduledRequest>,
    active: &[ActiveLane],
    batch_prime_slot: &mut HashMap<String, usize>,
    last_prompt_cache_slot: Option<usize>,
    session_suffix_segs: &mut Vec<Vec<u32>>,
    session_suffix_total: &mut usize,
    metrics: &SchedulerMetrics,
    catalog: &Mutex<AdapterCatalog>,
    drafter: &Mutex<LearnedDrafterState>,
    max_slots: usize,
) {
    engine.wait_pending_async();
    match cmd {
        SchedulerCmd::Submit(req) => {
            metrics.total_requests.fetch_add(1, Ordering::Relaxed);
            pending.push(req);
        }
        SchedulerCmd::PrimePrefix {
            batch_id,
            prompt_tokens,
            reply,
        } => {
            if reply.is_closed() {
                return;
            }
            metrics.fork_batches.fetch_add(1, Ordering::Relaxed);
            let res = (|| -> Result<(usize, usize)> {
                let max_context = engine.state.mgr.max_context;
                if prompt_tokens.len() >= max_context {
                    anyhow::bail!(
                        "prefix length ({} tokens) exceeds context window ({max_context} tokens)",
                        prompt_tokens.len()
                    );
                }
                engine.check_checkpoint_memory();
                let key = PrefixKey::Base;
                let best_src = engine.state.mgr.find_best_prefix_slot(&prompt_tokens, &key);
                let slot_len = best_src.map_or(0, |(_, m)| m);
                let ram_hit = engine.checkpoints.find(&prompt_tokens, &key, slot_len, false);
                let best_src = best_src.filter(|_| ram_hit.is_none());
                let slot = pick_free_slot(
                    max_slots,
                    active,
                    batch_prime_slot,
                    &engine.state.mgr,
                    best_src.map(|(s, _)| s),
                    last_prompt_cache_slot,
                )
                .ok_or_else(|| anyhow!("no free slot available to prime fork_batch prefix"))?;
                let mut keep = vec![slot];
                if let Some((src, _)) = best_src {
                    keep.push(src);
                }
                let ram_matched = ram_hit.map_or(slot_len, |h| h.len);
                // Lanes evaluate their own last token, so a prime needs no logits and a capsule of
                // the whole prefix leaves nothing to prefill.
                let l2_hit = l2_index
                    .find_longest_prefix_or_exact(&engine.model_l2_signature(), &prompt_tokens)
                    .filter(|e| e.prompt_tokens.len() > ram_matched);
                let mtp_mult = 1 + usize::from(engine.weights.mtp.is_some() && !engine.dflash2_replaces_mtp());
                evict_idle_cached_slots_for_pages(
                    engine,
                    active,
                    pending,
                    batch_prime_slot,
                    &keep,
                    ram_hit.map(|h| h.trail),
                    prompt_pages_needed(
                        prompt_tokens.len(),
                        ram_matched,
                        l2_hit.as_ref().map(|e| e.prompt_tokens.len()),
                        mtp_mult,
                    ),
                );
                let mut cached = 0usize;
                let restored_l2 = l2_hit.and_then(|hit| {
                    restore_l2_capsule(engine, l2_index, metrics, batch_prime_slot, slot, &hit)
                });
                let restored = if restored_l2.is_some() {
                    None
                } else {
                    let hit = ram_hit
                        .filter(|&h| engine.restore_checkpoint(slot, h, &prompt_tokens).is_some());
                    if ram_hit.is_some() && hit.is_none() {
                        evict_idle_cached_slots_for_pages(
                            engine,
                            active,
                            pending,
                            batch_prime_slot,
                            &[slot],
                            None,
                            prompt_tokens.len().div_ceil(PAGE_TOKENS) * mtp_mult + 4,
                        );
                    }
                    hit
                };
                if let Some(hit) = restored_l2 {
                    cached = hit;
                } else if let Some(hit) = restored {
                    batch_prime_slot.retain(|_, &mut s| s != slot);
                    cached = hit.len;
                } else if let Some((src, matched)) = best_src {
                    if matched == engine.state.mgr.trunk_seq[src].seq_len {
                        if src == slot {
                            cached = matched;
                        } else {
                            engine.fork_slot_all(src, slot)?;
                            batch_prime_slot.retain(|_, &mut s| s != slot);
                            cached = matched;
                        }
                    } else {
                        engine.reset_slot_all(slot)?;
                        batch_prime_slot.retain(|_, &mut s| s != slot);
                    }
                } else {
                    engine.reset_slot_all(slot)?;
                    batch_prime_slot.retain(|_, &mut s| s != slot);
                }
                if cached < prompt_tokens.len() {
                    let mut trail = engine.start_trail(&key, prompt_tokens.len(), restored);
                    let _ = prefill_with_mtp_prime(
                        engine,
                        slot,
                        &prompt_tokens,
                        cached,
                        &[],
                        &SampleParams::default(),
                        metrics,
                        None,
                        trail.as_mut(),
                        || reply.is_closed(),
                        &mut Turns::alone(),
                        &mut |_, _| false,
                    )
                    .inspect_err(|_| {
                        // A partial prime must never become a reusable prefix.
                        let _ = engine.state.reset_slot(&engine.ctx, slot);
                    })?;
                    if let Some(rec) = trail.filter(|_| prompt_tokens.len() >= PAGE_TOKENS) {
                        engine.publish_trail(rec, slot, &prompt_tokens, true);
                    }
                }
                engine.state.mgr.token_history[slot] = prompt_tokens.clone();
                batch_prime_slot.insert(batch_id, slot);
                Ok((prompt_tokens.len(), cached))
            })();
            let _ = reply.send(res);
        }
        SchedulerCmd::MemoryPressure => {
            engine.check_checkpoint_memory();
            *metrics.checkpoints.lock().unwrap() = engine.checkpoints.stats();
        }
        SchedulerCmd::ReloadAdapters { reply } => {
            let res = engine.reload_adapters().map(|_| {
                let summaries = engine.loras.catalog.adapters.clone();
                *catalog.lock().unwrap() = engine.loras.catalog.clone();
                summaries
            });
            let _ = reply.send(res);
        }
        SchedulerCmd::ReloadDrafter { path, reply } => {
            session_suffix_segs.clear();
            *session_suffix_total = 0;
            let res = (|| -> Result<Value> {
                match path.as_deref() {
                    Some(p) if DFlash2Config::is_dflash2_dir(p) => {
                        engine.load_dflash2(p)?;
                        *metrics.drafter_adapter.lock().unwrap() = None;
                        let mut v = drafter.lock().unwrap().reload(Some(p))?;
                        if let Some(obj) = v.as_object_mut() {
                            obj.insert("drafter_adapter".to_string(), Value::Null);
                        }
                        Ok(v)
                    }
                    Some(p) if is_dflash2_lora_file(p) => {
                        let info = engine.apply_dflash2_lora(Some(p))?;
                        *metrics.drafter_adapter.lock().unwrap() = info.clone();
                        Ok(json!({
                            "ok": true,
                            "drafter_active": true,
                            "drafter_kind": "dflash2_nano",
                            "drafter_adapter": info,
                        }))
                    }
                    Some(p) => {
                        engine.unload_dflash2();
                        *metrics.drafter_adapter.lock().unwrap() = None;
                        drafter.lock().unwrap().reload(Some(p))
                    }
                    None if engine.has_dflash2() => {
                        let info = engine.apply_dflash2_lora(None)?;
                        *metrics.drafter_adapter.lock().unwrap() = info.clone();
                        Ok(json!({
                            "ok": true,
                            "drafter_active": true,
                            "drafter_kind": "dflash2_nano",
                            "drafter_adapter": info,
                        }))
                    }
                    None => {
                        engine.unload_dflash2();
                        *metrics.drafter_adapter.lock().unwrap() = None;
                        let mut v = drafter.lock().unwrap().reload(None)?;
                        if let Some(obj) = v.as_object_mut() {
                            obj.insert("drafter_adapter".to_string(), Value::Null);
                        }
                        Ok(v)
                    }
                }
            })();
            let _ = reply.send(res);
        }
        SchedulerCmd::ListPrefixes { reply } => {
            let mut out = Vec::new();
            let shared = engine.state.mgr.shared_page_count();
            for s in 0..max_slots {
                let len = engine.state.mgr.trunk_seq[s].seq_len;
                if len > 0 {
                    let bid = batch_prime_slot
                        .iter()
                        .find_map(|(k, &v)| (v == s).then(|| k.clone()));
                    out.push(CachedPrefixInfo {
                        slot: s,
                        tokens: len,
                        mtp_primed_tokens: engine.state.mgr.mtp_seq[s].seq_len,
                        shared_pages: shared,
                        active: engine.state.mgr.active[s],
                        batch_id: bid,
                    });
                }
            }
            let _ = reply.send(out);
        }
        SchedulerCmd::ClearPrefixes { reply } => {
            session_suffix_segs.clear();
            *session_suffix_total = 0;
            let mut cleared = 0usize;
            for s in 0..max_slots {
                if !active.iter().any(|l| l.slot == s) && engine.state.mgr.trunk_seq[s].seq_len > 0
                {
                    let _ = engine.reset_slot_all(s);
                    cleared += 1;
                }
            }
            cleared += engine.clear_checkpoints();
            *metrics.checkpoints.lock().unwrap() = engine.checkpoints.stats();
            batch_prime_slot.retain(|_, &mut s| active.iter().any(|l| l.slot == s));
            let _ = reply.send(cleared);
        }
    }
}

fn mock_reload_drafter(
    path: Option<&Path>,
    drafter: &Mutex<LearnedDrafterState>,
    metrics: &SchedulerMetrics,
) -> Result<Value> {
    match path {
        Some(p) if is_dflash2_lora_file(p) => {
            let patch = DrafterLoraPatch::load(p)?;
            *metrics.drafter_adapter.lock().unwrap() = Some(patch.info.clone());
            Ok(json!({
                "ok": true,
                "drafter_active": true,
                "drafter_kind": "dflash2_nano",
                "drafter_adapter": patch.info,
            }))
        }
        Some(p) => {
            *metrics.drafter_adapter.lock().unwrap() = None;
            drafter.lock().unwrap().reload(Some(p))
        }
        None => {
            *metrics.drafter_adapter.lock().unwrap() = None;
            let mut v = drafter.lock().unwrap().reload(None)?;
            if let Some(obj) = v.as_object_mut() {
                obj.insert("drafter_adapter".to_string(), Value::Null);
            }
            Ok(v)
        }
    }
}

/// 100% Pure-CPU deterministic scheduler loop for HTTP/protocol/conformance tests (ZERO GPU calls!).
#[allow(clippy::too_many_arguments)]
fn run_mock_cpu_loop(
    tok: Arc<TekkenTokenizer>,
    mut cmd_rx: tokio_mpsc::UnboundedReceiver<SchedulerCmd>,
    metrics: Arc<SchedulerMetrics>,
    catalog: Arc<Mutex<AdapterCatalog>>,
    drafter: Arc<Mutex<LearnedDrafterState>>,
    traces: Arc<TraceRecorder>,
    max_slots: usize,
    max_context: usize,
    max_mtp_depth: usize,
    tree_spec_active: bool,
    reply_script: Option<Arc<dyn Fn(&ScheduledRequest, &TekkenTokenizer) -> Vec<u32> + Send + Sync>>,
) {
    let mut mgr = SlotPageManager::new(
        max_slots,
        max_context,
        max_slots * 2 * max_context.div_ceil(PAGE_TOKENS) + 16,
    );
    let mut batch_prime_slot: HashMap<String, usize> = HashMap::new();
    let mut last_prompt_cache_slot: Option<usize> = None;

    while let Some(cmd) = cmd_rx.blocking_recv() {
        match cmd {
            SchedulerCmd::PrimePrefix {
                batch_id,
                prompt_tokens,
                reply,
            } => {
                metrics.fork_batches.fetch_add(1, Ordering::Relaxed);
                if prompt_tokens.len() >= max_context {
                    let _ = reply.send(Err(anyhow!(
                        "context_length_exceeded: prompt length ({}) exceeds context window ({max_context})",
                        prompt_tokens.len()
                    )));
                    continue;
                }
                let slot = batch_prime_slot.len() % max_slots;
                let cached = mgr
                    .find_best_prefix_slot(&prompt_tokens, &PrefixKey::Base)
                    .map_or(0, |(_, n)| n);
                mgr.reset_slot(slot);
                let _ = mgr.trunk_seq[slot]
                    .ensure_capacity_for_append(&mut mgr.pool, prompt_tokens.len());
                mgr.trunk_seq[slot].seq_len = prompt_tokens.len();
                // Simulate MTP prompt priming: `prompt_len - 1` pairs primed into mtp_seq!
                let mtp_prime_n = prompt_tokens.len().saturating_sub(1);
                let _ = mgr.mtp_seq[slot].ensure_capacity_for_append(&mut mgr.pool, mtp_prime_n);
                mgr.mtp_seq[slot].seq_len = mtp_prime_n;
                metrics
                    .mtp_prompt_primed_tokens
                    .fetch_add(mtp_prime_n as u64, Ordering::Relaxed);
                mgr.token_history[slot] = prompt_tokens.clone();
                batch_prime_slot.insert(batch_id, slot);
                let _ = reply.send(Ok((prompt_tokens.len(), cached)));
            }
            SchedulerCmd::Submit(req) => {
                // Drain any concurrent batch siblings so we can exercise multi-lane (`B=2..3`) lockstep spec in CPU tests!
                let is_fork_lane = req.batch_id.is_some();
                let mut batch = vec![req];
                if is_fork_lane {
                    // Brief coalesce window matching live GPU prefill time so all fork_batch siblings land together.
                    thread::sleep(std::time::Duration::from_millis(3));
                }
                while batch.len() < max_slots {
                    match cmd_rx.try_recv() {
                        Ok(SchedulerCmd::Submit(next_req)) => batch.push(next_req),
                        Ok(other) => {
                            // Handle control commands immediately without losing them
                            match other {
                                SchedulerCmd::ReloadAdapters { reply } => {
                                    let _ = reply.send(Ok(catalog.lock().unwrap().adapters.clone()));
                                }
                                SchedulerCmd::ReloadDrafter { path, reply } => {
                                    let _ = reply.send(mock_reload_drafter(
                                        path.as_deref(),
                                        &drafter,
                                        &metrics,
                                    ));
                                }
                                SchedulerCmd::ListPrefixes { reply } => {
                                    let _ = reply.send(Vec::new());
                                }
                                SchedulerCmd::ClearPrefixes { reply } => {
                                    let _ = reply.send(0);
                                }
                                SchedulerCmd::PrimePrefix { reply, .. } => {
                                    let _ = reply.send(Ok((0, 0)));
                                }
                                SchedulerCmd::Submit(r) => batch.push(r),
                                SchedulerCmd::MemoryPressure => {}
                            }
                        }
                        Err(_) => break,
                    }
                }

                let active_b = batch.len();
                let eff_mtp = mtp_depth_for_concurrency(active_b, max_mtp_depth);

                for req in batch {
                    metrics.total_requests.fetch_add(1, Ordering::Relaxed);
                    if req.tx.is_closed() {
                        metrics.cancelled_requests.fetch_add(1, Ordering::Relaxed);
                        continue;
                    }
                    let prompt_len = req.prompt_tokens.len();
                    if prompt_len >= max_context {
                        let _ = req.tx.send(StreamEvent::Error(format!(
                            "context_length_exceeded: prompt length ({prompt_len}) exceeds context window ({max_context})"
                        )));
                        continue;
                    }
                    metrics
                        .prompt_tokens
                        .fetch_add(prompt_len as u64, Ordering::Relaxed);

                    let mut cached = 0usize;
                    let prefill_key = PrefixKey::new(0, &req.answer_adapters());
                    let think_key = PrefixKey::new(0, &req.think_base_adapters());
                    let batch_src = req
                        .batch_id
                        .as_ref()
                        .and_then(|bid| batch_prime_slot.get(bid).copied());
                    let prefix_hit = if batch_src.is_some() {
                        None
                    } else {
                        mgr.find_best_prefix_slot(&req.prompt_tokens, &prefill_key)
                    };
                    let preferred_src = batch_src.or_else(|| prefix_hit.map(|(s, _)| s));
                    let dst_slot = pick_free_slot(
                        max_slots,
                        &[],
                        &batch_prime_slot,
                        &mgr,
                        preferred_src,
                        last_prompt_cache_slot,
                    )
                    .unwrap_or(0);
                    if let Some(src) = batch_src {
                        if src != dst_slot {
                            let _ = mgr.fork_slot_pages(src, dst_slot, true);
                            cached = mgr.trunk_seq[src].seq_len.min(prompt_len.saturating_sub(1));
                            metrics.prefix_forks.fetch_add(1, Ordering::Relaxed);
                            *metrics.last_fork_ms.lock().unwrap() = 0.12;
                        } else {
                            cached = mgr.trunk_seq[src].seq_len.min(prompt_len.saturating_sub(1));
                        }
                    } else {
                        if let Some((src, matched)) = prefix_hit {
                            if src != dst_slot {
                                let _ = mgr.fork_slot_pages(src, dst_slot, true);
                                metrics.prefix_forks.fetch_add(1, Ordering::Relaxed);
                                *metrics.last_fork_ms.lock().unwrap() = 0.08;
                            }
                            cached = matched;
                        } else {
                            mgr.reset_slot(dst_slot);
                        }
                        let delta = prompt_len.saturating_sub(cached);
                        let _ = mgr.trunk_seq[dst_slot]
                            .ensure_capacity_for_append(&mut mgr.pool, delta);
                        mgr.trunk_seq[dst_slot].seq_len = prompt_len;
                        let mtp_prime_n = prompt_len.saturating_sub(1);
                        let mtp_delta = mtp_prime_n.saturating_sub(mgr.mtp_seq[dst_slot].seq_len);
                        let _ = mgr.mtp_seq[dst_slot]
                            .ensure_capacity_for_append(&mut mgr.pool, mtp_delta);
                        mgr.mtp_seq[dst_slot].seq_len = mtp_prime_n;
                        metrics
                            .mtp_prompt_primed_tokens
                            .fetch_add(mtp_delta as u64, Ordering::Relaxed);
                        mgr.token_history[dst_slot] = req.prompt_tokens.clone();
                        mgr.prefix_key[dst_slot] = prefill_key.clone();

                        // Mirror live prompt-end checkpointing for multi-turn reuse!
                        let ckpt_len = if req.preclosed_think && prompt_len >= PAGE_TOKENS + 2 {
                            prompt_len - 2
                        } else {
                            prompt_len
                        };
                        if max_slots >= 2 && ckpt_len >= PAGE_TOKENS && ckpt_len > cached {
                            if let Some(cache_slot) = pick_prompt_cache_slot(
                                max_slots,
                                &[],
                                &batch_prime_slot,
                                &mgr,
                                dst_slot,
                                last_prompt_cache_slot,
                            ) {
                                let _ = mgr.fork_slot_pages(dst_slot, cache_slot, true);
                                if ckpt_len < prompt_len {
                                    mgr.trunk_seq[cache_slot]
                                        .trim_tail(&mut mgr.pool, prompt_len - ckpt_len);
                                    mgr.token_history[cache_slot].truncate(ckpt_len);
                                }
                                last_prompt_cache_slot = Some(cache_slot);
                            }
                        }
                    }
                    metrics
                        .cached_tokens
                        .fetch_add(cached as u64, Ordering::Relaxed);

                    let script_tokens = if let Some(ref f) = reply_script {
                        f(&req, &tok)
                    } else {
                        let mut out = Vec::new();
                        out.push(tok.special.think);
                        out.extend(tok.encode_ordinary("plan step one two three four"));
                        out.push(tok.special.think_end);
                        let tag = req
                            .adapter_label
                            .as_deref()
                            .map(|a| format!("[adapter={a}] "))
                            .unwrap_or_default();
                        out.extend(tok.encode_ordinary(&format!("{tag}hello world")));
                        out.push(tok.special.eos);
                        out
                    };

                    // Track realistic speculative breakdown for solo tree/suffix and B=2..3 multi-lane lockstep!
                    let mut tree_al = 0.0f64;
                    let mut mtp_al = 0.0f64;
                    let mut suffix_al = 0.0f64;
                    let mut suffix_d = SuffixDrafter::new();
                    for h in &req.draft_hints {
                        suffix_d.push_segment(h);
                    }
                    suffix_d.push_segment(&req.prompt_tokens);
                    let mut suffix_hit = suffix_d.try_draft_gated(MAX_SUFFIX_DRAFT, 4, 3);
                    if suffix_hit.is_none() {
                        // Also feed generated prefix tokens just like live decode does once output starts!
                        for &t in script_tokens.iter().take(6) {
                            if !tok.is_eos(t) && t != tok.special.think && t != tok.special.think_end {
                                suffix_d.push_tokens(&[t]);
                                if let Some(sd) = suffix_d.try_draft_gated(MAX_SUFFIX_DRAFT, 4, 3) {
                                    suffix_hit = Some(sd);
                                    break;
                                }
                            }
                        }
                    }
                    if let Some(sd) = suffix_hit {
                        let n = sd.len().min(MAX_SUFFIX_DRAFT);
                        metrics.suffix_rounds.fetch_add(1, Ordering::Relaxed);
                        metrics.suffix_proposed.fetch_add(n as u64, Ordering::Relaxed);
                        metrics.suffix_accepted.fetch_add(n as u64, Ordering::Relaxed);
                        suffix_al = n as f64;
                    } else if active_b == 1 && tree_spec_active && eff_mtp >= 2 {
                        metrics.tree_rounds.fetch_add(1, Ordering::Relaxed);
                        metrics.tree_proposed.fetch_add(3, Ordering::Relaxed);
                        metrics.tree_accepted.fetch_add(3, Ordering::Relaxed);
                        tree_al = 3.0;
                    } else if (2..=3).contains(&active_b) && eff_mtp >= 1 {
                        metrics.multilane_spec_rounds.fetch_add(1, Ordering::Relaxed);
                        metrics.multilane_spec_accepted.fetch_add(1, Ordering::Relaxed);
                        metrics.mtp_rounds.fetch_add(1, Ordering::Relaxed);
                        metrics.mtp_proposed.fetch_add(1, Ordering::Relaxed);
                        metrics.mtp_accepted.fetch_add(1, Ordering::Relaxed);
                        mtp_al = 1.0;
                    } else if eff_mtp > 0 {
                        metrics.mtp_rounds.fetch_add(1, Ordering::Relaxed);
                        metrics.mtp_proposed.fetch_add(eff_mtp as u64, Ordering::Relaxed);
                        metrics
                            .mtp_accepted
                            .fetch_add(eff_mtp.saturating_sub(1) as u64, Ordering::Relaxed);
                        mtp_al = eff_mtp.saturating_sub(1) as f64;
                    }

                    let mut stream = ThinkBudgetStream::new_with_tools(
                        &tok,
                        req.reasoning_budget,
                        req.preclosed_think,
                        req.allow_tools,
                    );
                    let mut generated = 0usize;
                    let mut finish_reason = "stop";
                    let mut force_close = false;

                    for &tid in &script_tokens {
                        if req.tx.is_closed() {
                            metrics.cancelled_requests.fetch_add(1, Ordering::Relaxed);
                            break;
                        }
                        if force_close {
                            force_close = false;
                            let _ = stream.push_token(&tok, tok.special.think_end);
                        }
                        if !stream.is_in_think() && tid == tok.special.think_end {
                            continue;
                        }
                        if tok.is_eos(tid) {
                            break;
                        }
                        generated += 1;
                        match stream.push_token(&tok, tid) {
                            StreamTokenAction::Reasoning(d) => {
                                let _ = req.tx.send(StreamEvent::ReasoningDelta(d, 1));
                            }
                            StreamTokenAction::Content(d) => {
                                let _ = req.tx.send(StreamEvent::Delta(d, 1));
                            }
                            StreamTokenAction::ForceCloseThink => {
                                force_close = true;
                            }
                            StreamTokenAction::Buffered => {}
                        }
                        if generated >= req.max_tokens {
                            finish_reason = "length";
                            break;
                        }
                    }

                    if !req.tx.is_closed() {
                        // Mirror live decode advancing both trunk_seq and mtp_seq past the prompt!
                        let gen_n = generated.min(script_tokens.len());
                        if gen_n > 0 {
                            let _ = mgr.trunk_seq[dst_slot]
                                .ensure_capacity_for_append(&mut mgr.pool, gen_n);
                            mgr.trunk_seq[dst_slot].seq_len += gen_n;
                            let _ = mgr.mtp_seq[dst_slot]
                                .ensure_capacity_for_append(&mut mgr.pool, gen_n);
                            mgr.mtp_seq[dst_slot].seq_len =
                                mgr.trunk_seq[dst_slot].seq_len.saturating_sub(1);
                            mgr.token_history[dst_slot]
                                .extend_from_slice(&script_tokens[..gen_n]);
                            mgr.prefix_key[dst_slot] =
                                mgr.prefix_key[dst_slot].then(&prefill_key).then(&think_key);
                        }
                        let (full_text, reasoning_text, tool_calls) = stream.finish();
                        let reason = if tool_calls.is_some() && finish_reason == "stop" {
                            "tool_calls"
                        } else {
                            finish_reason
                        };
                        metrics
                            .completion_tokens
                            .fetch_add(generated as u64, Ordering::Relaxed);
                        *metrics.last_live.lock().unwrap() = LiveSchedulerMetrics {
                            active_decoding: 0,
                            active_prefilling: 0,
                            queued: 0,
                            batch_width: active_b,
                            agg_decode_tps: 92.0 * active_b as f64,
                            warm_slots: 1,
                            max_slots,
                            l2_files: 0,
                            slots: vec![LiveSlotMetric {
                                slot: dst_slot,
                                phase: "idle".into(),
                                prompt_tokens: prompt_len,
                                cached_tokens: cached,
                                prefill_done: prompt_len,
                                prefill_tps: 1600.0,
                                gen_tokens: generated,
                                tps: 92.0,
                                mean_accept: 3.0,
                                loop_passes: 1,
                                auto_escalated: false,
                                adapter: req.adapter_label.clone(),
                            }],
                        };
                        let drafter_kind = drafter.lock().unwrap().kind.as_str().to_string();
                        traces.record(TraceEntry {
                            ts_ms: now_ms(),
                            req_id: req.req_id.clone(),
                            prompt_hash: hash_prompt_tokens(&req.prompt_tokens),
                            prompt_tokens: prompt_len,
                            cached_tokens: cached,
                            completion_tokens: generated,
                            active_lanes: active_b,
                            mtp_al,
                            tree_al,
                            suffix_al,
                            hybrid_al: 0.0,
                            drafter_kind,
                            adapter: req.adapter_label.clone(),
                        });
                        let _ = req.tx.send(StreamEvent::Done {
                            finish_reason: reason.to_string(),
                            state_vec: None,
                            full_text,
                            reasoning_text,
                            tool_calls,
                            prompt_tokens: prompt_len,
                            cached_tokens: cached,
                            completion_tokens: generated,
                            reasoning_tokens: stream.reasoning_tokens,
                            prefill_ms: 1.2,
                            decode_ms: 8.5,
                            mean_accept: 3.0,
                        });
                    }
                }
            }
            SchedulerCmd::ReloadAdapters { reply } => {
                let summaries = catalog.lock().unwrap().adapters.clone();
                let _ = reply.send(Ok(summaries));
            }
            SchedulerCmd::ReloadDrafter { path, reply } => {
                let res = mock_reload_drafter(path.as_deref(), &drafter, &metrics);
                let _ = reply.send(res);
            }
            SchedulerCmd::ListPrefixes { reply } => {
                let mut out = Vec::new();
                let shared = mgr.shared_page_count();
                for s in 0..max_slots {
                    let len = mgr.trunk_seq[s].seq_len;
                    if len > 0 {
                        let bid = batch_prime_slot
                            .iter()
                            .find_map(|(k, &v)| (v == s).then(|| k.clone()));
                        out.push(CachedPrefixInfo {
                            slot: s,
                            tokens: len,
                            mtp_primed_tokens: mgr.mtp_seq[s].seq_len,
                            shared_pages: shared,
                            active: false,
                            batch_id: bid,
                        });
                    }
                }
                let _ = reply.send(out);
            }
            SchedulerCmd::MemoryPressure => {}
            SchedulerCmd::ClearPrefixes { reply } => {
                let mut cleared = 0usize;
                for s in 0..max_slots {
                    if mgr.trunk_seq[s].seq_len > 0 {
                        mgr.reset_slot(s);
                        cleared += 1;
                    }
                }
                batch_prime_slot.clear();
                let _ = reply.send(cleared);
            }
        }
    }
}

/// Build Mistral v15 prompt tokens + budget from a chat request.
pub fn prepare_prompt_and_budget(
    tok: &TekkenTokenizer,
    messages: &[para_core::RawChatMessage],
    tools: Option<&[Value]>,
    effort: para_core::ReasoningEffort,
    max_thinking_tokens: Option<usize>,
    chat_template_kwargs: Option<&Value>,
) -> (Vec<u32>, Option<usize>, bool) {
    prepare_with_format(tok, messages, tools, effort, max_thinking_tokens, chat_template_kwargs, None)
}

pub(crate) fn prepare_with_format(
    tok: &TekkenTokenizer,
    messages: &[para_core::RawChatMessage],
    tools: Option<&[Value]>,
    effort: para_core::ReasoningEffort,
    max_thinking_tokens: Option<usize>,
    chat_template_kwargs: Option<&Value>,
    response_format: Option<&Value>,
) -> (Vec<u32>, Option<usize>, bool) {
    let preserve_thinking = crate::chat_protocol::resolve_preserve_thinking(chat_template_kwargs);
    let prompt_tokens = render_v15_with_format(
        tok, messages, tools, effort, true, response_format, preserve_thinking,
    );
    let budget = resolve_reasoning_budget(max_thinking_tokens, chat_template_kwargs);
    let preclosed_think = effort == para_core::ReasoningEffort::Off;
    (prompt_tokens, budget, preclosed_think)
}

pub fn max_blend_slots() -> usize {
    MAX_BLEND_SLOTS
}

fn next_think_state(
    in_think: bool,
    think_closed: bool,
    tid: u32,
    think_id: u32,
    think_end_id: u32,
) -> (bool, bool) {
    if tid == think_end_id {
        (false, true)
    } else if tid == think_id && !think_closed {
        (true, false)
    } else {
        (in_think, think_closed)
    }
}

fn chain_row_think_flags(
    start_in_think: bool,
    start_think_closed: bool,
    verify_toks: &[u32],
    think_id: u32,
    think_end_id: u32,
) -> Vec<bool> {
    let mut flags = Vec::with_capacity(verify_toks.len());
    let mut in_think = start_in_think;
    let mut think_closed = start_think_closed;
    for (i, &tid) in verify_toks.iter().enumerate() {
        // Row 0 consumes `lane.next_tok`, which already passed through `emit_token`.
        if i > 0 {
            (in_think, think_closed) =
                next_think_state(in_think, think_closed, tid, think_id, think_end_id);
        }
        flags.push(in_think);
    }
    flags
}

fn tree_row_think_flags(
    start_in_think: bool,
    start_think_closed: bool,
    tree: &crate::speculate::SpecTree,
    think_id: u32,
    think_end_id: u32,
) -> Vec<bool> {
    let n = tree.topology.num_nodes;
    let mut flags = vec![start_in_think; n];
    let mut closed = vec![start_think_closed; n];
    for i in 1..n {
        let p = tree.topology.parent_idx[i];
        let (pin, pclosed) = if p >= 0 && (p as usize) < i {
            (flags[p as usize], closed[p as usize])
        } else {
            (start_in_think, start_think_closed)
        };
        let (nin, nclosed) =
            next_think_state(pin, pclosed, tree.tokens[i], think_id, think_end_id);
        flags[i] = nin;
        closed[i] = nclosed;
    }
    flags
}

#[cfg(test)]
mod prefill_tests {
    use super::*;

    #[tokio::test]
    async fn dropping_chat_body_stops_before_the_next_chunk() {
        let (tx, rx) = tokio_mpsc::unbounded_channel();
        let mut body = Some(para_core::sse::chat_sse_response("id".into(), "model".into(), 0, rx));
        let mut chunks = 0;
        let result = prefill_chunks(0, 32 * PREFILL_CHUNK, || tx.is_closed(), |_, _| {
            chunks += 1;
            drop(body.take()); // Client leaves before the first token.
            Ok(())
        });
        assert!(result.is_err());
        assert_eq!(chunks, 1);
    }

    #[test]
    fn cancelled_prime_never_publishes_even_on_the_final_chunk() {
        let (reply, rx) = oneshot::channel::<()>();
        let mut receiver = Some(rx);
        let result = prefill_chunks(7, 9, || reply.is_closed(), |_, _| {
            drop(receiver.take());
            Ok(())
        });
        assert!(result.is_err());
        assert!(prefill_chunks(0, 1, || reply.is_closed(), |_, _| panic!("dispatched")).is_err());
    }

    #[test]
    fn connected_prefill_resumes_at_cached_offset_and_finishes_tail() {
        let mut ranges = Vec::new();
        let end = 7 + PREFILL_CHUNK;
        prefill_chunks(7, end + 2, || false, |start, stop| {
            ranges.push((start, stop));
            Ok(())
        }).unwrap();
        assert_eq!(ranges, [(7, end), (end, end + 2)]);
    }

    #[test]
    fn prime_restored_in_full_runs_no_chunk_but_still_notices_a_hang_up() {
        let none = |_, _| -> Result<()> { panic!("dispatched") };
        prefill_chunks(7_000, 7_000, || false, none).unwrap();
        assert!(prefill_chunks(7_000, 7_000, || true, none).is_err());
    }

    #[test]
    fn hang_up_after_a_restore_leaves_nothing_reusable() {
        let mut mgr = SlotPageManager::new(2, 4096, 128);
        let prefix: Vec<u32> = (0..2_000).collect();
        let next: Vec<u32> = (0..3_000).collect();
        // What `import_slot_from_l2` leaves behind for a 1,000-token capsule.
        mgr.prepare_append_trunk_bounded(0, 1_000).unwrap();
        mgr.trunk_seq[0].seq_len = 1_000;
        mgr.token_history[0] = prefix[..1_000].to_vec();
        assert_eq!(mgr.find_best_prefix_slot(&next, &crate::checkpoints::PrefixKey::Base), Some((0, 1_000)));

        let mut chunks = 0;
        let left = std::cell::Cell::new(false);
        let res = prefill_chunks(1_000, prefix.len(), || left.get(), |pos, end| {
            mgr.prepare_append_trunk_bounded(0, end - pos)?;
            mgr.trunk_seq[0].seq_len = end;
            chunks += 1;
            left.set(true); // Client leaves during the first chunk after the restore.
            Ok(())
        });
        assert!(res.is_err());
        assert_eq!(chunks, 1);
        // Half a prefix is not offered even before the slot is reset, and the reset frees it all.
        assert_eq!(mgr.find_best_prefix_slot(&next, &crate::checkpoints::PrefixKey::Base), None);
        mgr.reset_slot(0);
        assert_eq!(mgr.find_best_prefix_slot(&next, &crate::checkpoints::PrefixKey::Base), None);
        assert_eq!(mgr.pool.used_pages(), 0);
    }

    #[test]
    fn page_estimate_counts_every_restored_page() {
        // 6,400 = 100 pages, 7,000 - 6,400 = 600 tokens = 10 pages.
        assert_eq!(prompt_pages_needed(7_000, 0, None, 1), 110 + 4);
        assert_eq!(prompt_pages_needed(7_000, 6_400, None, 1), 10 + 4); // fork shares 100 pages
        assert_eq!(prompt_pages_needed(7_000, 640, Some(6_400), 1), 110 + 4); // restore shares none
        assert_eq!(prompt_pages_needed(7_000, 0, Some(7_000), 2), 110 * 2 + 4); // exact, MTP pages

        // Slot 1 is idle and holds most of a tight pool. The estimate has to push it out for a
        // capsule that covers the whole prompt, although nothing is left to prefill.
        let mut mgr = SlotPageManager::new(2, 8_192, 128);
        mgr.prepare_append_trunk_bounded(1, 6_400).unwrap();
        mgr.trunk_seq[1].seq_len = 6_400;
        assert!(mgr.prepare_append_trunk_bounded(0, 7_000).is_err());
        let need = prompt_pages_needed(7_000, 0, Some(7_000), 1);
        assert_eq!(mgr.evict_idle_for_pages(&[], &[], &[0], need), [1]);
        mgr.prepare_append_trunk_bounded(0, 7_000).unwrap();
    }

    #[test]
    fn pick_free_slot_protects_main_chat_checkpoint_until_last_resort() {
        let mut mgr = SlotPageManager::new(4, 1024, 64);
        mgr.trunk_seq[0].seq_len = 22_000; // Protected main-chat prompt checkpoint
        mgr.trunk_seq[1].seq_len = 22_500; // Previous finished turn tail (longer, disposable)
        mgr.trunk_seq[2].seq_len = 2_000;  // Pinned fork_batch prime slot
        mgr.trunk_seq[3].seq_len = 2_100;  // Active lane 0

        let mut pinned = HashMap::new();
        pinned.insert("batch-1".to_string(), 2usize);

        // Without active lanes blocking slot 1, slot 1 is chosen over protected slot 0
        // even though slot 0 is slightly shorter.
        let picked = pick_free_slot(4, &[], &pinned, &mgr, Some(2), Some(0));
        // Slot 3 (2100) is shortest non-pinned non-protected, so test with slot 3 occupied via seq_len=30000:
        assert_eq!(picked, Some(3));
        mgr.trunk_seq[3].seq_len = 30_000;
        let picked2 = pick_free_slot(4, &[], &pinned, &mgr, Some(2), Some(0));
        assert_eq!(picked2, Some(1));
    }

    #[test]
    fn phase_flags_switch_at_think_end_in_chain_and_tree() {
        // Chain: row 0 already consumed inside [THINK], row 2 is [/THINK], row 4 tries stray [THINK].
        let chain = [100u32, 101, 35, 102, 34, 103];
        assert_eq!(
            chain_row_think_flags(true, false, &chain, 34, 35),
            vec![true, true, false, false, false, false]
        );
        // Pre-closed (e.g. reasoning_effort=off): stays false even if [THINK] appears.
        assert_eq!(
            chain_row_think_flags(false, true, &[10, 34, 11], 34, 35),
            vec![false, false, false]
        );
        // Tree: root 0 -> child 1 ([/THINK]) -> child 3 (answer), root 0 -> child 2 (still think).
        let topo = crate::speculate::SpecTreeTopology::default_8node();
        let mut toks = [50u32; crate::speculate::MAX_TREE_NODES];
        toks[1] = 35; // [/THINK] on branch 1 only
        toks[3] = 34; // stray [THINK] after close on branch 1
        let probs = [1.0f32; crate::speculate::MAX_TREE_NODES];
        let tree = crate::speculate::SpecTree::new(topo, &toks[..8], &probs[..8]).unwrap();
        let flags = tree_row_think_flags(true, false, &tree, 34, 35);
        assert!(flags[0], "root stays in think");
        assert!(!flags[1], "node 1 is [/THINK] -> answer scale");
        assert!(flags[2], "sibling branch 2 stays in think");
        assert!(!flags[3], "child of [/THINK] stays on answer scale even on stray [THINK]");
    }

    #[test]
    fn compute_think_scale_ramps_linearly_and_preserves_default() {
        use crate::lora::compute_think_scale;
        assert_eq!(compute_think_scale(0.8, 0, None, None), 0.8);
        assert_eq!(compute_think_scale(1.0, 0, Some(96), Some(128)), 0.0);
        assert_eq!(compute_think_scale(1.0, 95, Some(96), Some(128)), 0.0);
        assert_eq!(compute_think_scale(1.0, 96, Some(96), Some(128)), 0.0);
        assert!((compute_think_scale(1.0, 160, Some(96), Some(128)) - 0.5).abs() < 1e-6);
        assert_eq!(compute_think_scale(1.0, 224, Some(96), Some(128)), 1.0);
        assert_eq!(compute_think_scale(1.0, 999, Some(96), Some(128)), 1.0);
        assert_eq!(compute_think_scale(0.75, 100, Some(100), Some(0)), 0.75);
    }

    fn make_test_lane(
        tok: &TekkenTokenizer,
        reasoning_budget: Option<usize>,
        adapters: Vec<(usize, f32)>,
        adapter_gates: Vec<AdapterPhaseGate>,
    ) -> (ActiveLane, tokio_mpsc::UnboundedReceiver<StreamEvent>) {
        let (tx, rx) = tokio_mpsc::unbounded_channel();
        let req = ScheduledRequest {
            req_id: "test".into(),
            batch_id: None,
            prompt_tokens: vec![1, 2, 3],
            max_tokens: 64,
            reasoning_budget,
            preclosed_think: false,
            allow_tools: false,
            record_dflash: Some(false),
            return_state_vec: false,
            cache_history: false,
            sample: SampleParams::default(),
            stop_strings: Vec::new(),
            adapters,
            adapter_label: None,
            adapter_gates,
            draft_hints: Vec::new(),
            tx,
        };
        let stream = ThinkBudgetStream::new_with_tools(tok, req.reasoning_budget, false, false);
        let lane = ActiveLane {
            slot: 0,
            req,
            state_vec: None,
            stream,
            suffix: SuffixDrafter::new(),
            recent_tail: Vec::new(),
            recent_counts: HashMap::new(),
            rng_state: 1,
            next_tok: tok.special.think,
            prompt_tokens: 3,
            cached_tokens: 0,
            generated: 0,
            prefill_ms: 0.0,
            decode_start: Instant::now(),
            steps: 0,
            peak_lanes: 1,
            mtp_rounds: 0,
            mtp_accepted: 0,
            mtp_accept_ewma: 0.0,
            mtp_cur_depth: 1,
            mtp_miss_streak: 0,
            tree_rounds: 0,
            tree_accepted: 0,
            suffix_rounds: 0,
            suffix_accepted: 0,
            suffix_burst_cap: 0,
            hybrid_rounds: 0,
            hybrid_accepted: 0,
            force_inject_think_end: false,
            df2_pending_absorb: None,
            replay_trace: None,
        };
        (lane, rx)
    }

    #[test]
    fn mtp_tree_mid_batch_force_close_truncates_commit_and_history() {
        let tok = TekkenTokenizer::synthetic_v15();
        let (mut lane, _rx) = make_test_lane(&tok, Some(2), Vec::new(), Vec::new());
        let _ = lane.emit_token(&tok, tok.special.think);
        let t1 = tok.encode_ordinary("alpha")[0];
        let t2 = tok.encode_ordinary("beta")[0];
        let t3 = tok.encode_ordinary("gamma")[0];
        let bonus = tok.encode_ordinary("delta")[0];
        let mut outcome = crate::speculate::TreeVerifyOutcome {
            winning_path: vec![0, 1, 3, 7],
            winning_leaf: 7,
            accepted_tokens: vec![t1, t2, t3],
            bonus_token: bonus,
            emitted_tokens: vec![t1, t2, t3, bonus],
        };
        let mut mgr = SlotPageManager::new(1, 256, 64);
        mgr.prepare_append_trunk_bounded(0, 16).unwrap();
        mgr.trunk_seq[0].seq_len = 16;

        let prev = lane.next_tok;
        let (accepted, done) = emit_accepted_tokens(&mut lane, &tok, &outcome.accepted_tokens);
        outcome.truncate_accepted(accepted);
        append_committed_history(&mut mgr, 0, prev, &outcome.accepted_tokens);

        assert!(!done);
        assert!(lane.force_inject_think_end);
        assert_eq!(accepted, 2);
        assert_eq!(outcome.accepted_tokens, vec![t1, t2]);
        assert_eq!(outcome.winning_path, vec![0, 1, 3]);
        assert_eq!(outcome.winning_leaf, 3);
        assert_eq!(outcome.emitted_tokens, vec![t1, t2]);
        assert_eq!(mgr.token_history[0], vec![prev, t1, t2]);
    }

    #[test]
    fn mtp_chain_mid_batch_force_close_truncates_rollback_and_history() {
        let tok = TekkenTokenizer::synthetic_v15();
        let (mut lane, _rx) = make_test_lane(&tok, Some(2), Vec::new(), Vec::new());
        let _ = lane.emit_token(&tok, tok.special.think);
        let t1 = tok.encode_ordinary("alpha")[0];
        let t2 = tok.encode_ordinary("beta")[0];
        let t3 = tok.encode_ordinary("gamma")[0];
        let drafts = vec![t1, t2, t3];
        let mut mgr = SlotPageManager::new(1, 256, 64);
        mgr.prepare_append_trunk_bounded(0, 16).unwrap();
        mgr.trunk_seq[0].seq_len = 16;

        let prev = lane.next_tok;
        let (accepted, done) = emit_accepted_tokens(&mut lane, &tok, &drafts[..3]);
        append_committed_history(&mut mgr, 0, prev, &drafts[..accepted]);

        assert!(!done);
        assert!(lane.force_inject_think_end);
        assert_eq!(accepted, 2);
        assert_eq!(&drafts[..accepted], &[t1, t2]);
        assert_eq!(mgr.token_history[0], vec![prev, t1, t2]);
    }

    #[test]
    fn active_lane_per_adapter_phase_gating_switches_cleanly_at_think_end() {
        let tok = TekkenTokenizer::synthetic_v15();
        let gates = vec![
            AdapterPhaseGate {
                think_scale: 1.0,
                answer_scale: 0.0,
                think_ramp_start: None,
                think_ramp_tokens: None,
            },
            AdapterPhaseGate {
                think_scale: 0.0,
                answer_scale: 1.0,
                think_ramp_start: None,
                think_ramp_tokens: None,
            },
        ];
        let (mut lane, _rx) = make_test_lane(&tok, None, vec![(0, 0.5), (1, 0.5)], gates);
        assert!(lane.has_phase_gated_adapter());

        // Enter [THINK]: only adapter 0 (thinkingless) is active.
        let _ = lane.emit_token(&tok, tok.special.think);
        assert_eq!(lane.effective_adapters(), vec![(0, 0.5)]);
        assert_eq!(lane.phase_adapter_pair(), (vec![(0, 0.5)], vec![(1, 0.5)]));

        // Close [/THINK]: only adapter 1 (surgical-editor) is active.
        let _ = lane.emit_token(&tok, tok.special.think_end);
        assert_eq!(lane.effective_adapters(), vec![(1, 0.5)]);
    }
}
