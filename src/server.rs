//! Native `para-core` Axum 0.8 HTTP server for `chonkmetal`.
//!
//! Serves all 23 Paracode + OpenAI routes via `para_core::build_router`, plus:
//! - `GET /v1/prefixes` & `DELETE /v1/prefixes` (cached GPU prefix handles inspection & eviction)
//! - Constant-time Bearer / `x-api-key` authentication middleware (leaving `GET /health` open
//!   with zero secrets exposed)
//! - Secret redaction on error paths

use std::sync::atomic::{AtomicU32, Ordering};
use std::sync::{Arc, Mutex};

use axum::extract::{Request, State};
use axum::http::{header, HeaderMap, StatusCode};
use axum::middleware::{self, Next};
use axum::response::{IntoResponse, Response};
use axum::routing::get;
use axum::{Json, Router};
use para_core::{
    build_router, normalize_draft_hints, resolve_reasoning_effort, unix_ts, BackendError,
    BoxFuture, ChatCompletionRequest, DFlashRecordPayload, DrafterReloadPayload, EffortPayload,
    ForkBatchRequest, ForkLaneSpec, LaneHandle, ParaBackend, RawChatMessage, ReasoningEffort,
    StreamEvent, ThinkLoraScalePayload,
};
use serde_json::{json, Value};
use tokio::sync::{mpsc as tokio_mpsc, oneshot};

use crate::chat_protocol::render_mistral_v15_prompt;
use crate::encode_pool::EncodePool;
use crate::lora::MAX_BLEND_SLOTS;
use crate::model::{mtp_depth_for_concurrency, SampleParams};
use crate::scheduler::{prepare_prompt_and_budget, ScheduledRequest, SchedulerCmd, SchedulerHandle};
use crate::speculate::{MAX_SUFFIX_DRAFT, MAX_TREE_NODES};

pub struct ChonkBackend {
    pub model_id: String,
    pub default_max_tokens: usize,
    pub scheduler: Arc<SchedulerHandle>,
    encode: EncodePool,
    default_effort: Mutex<ReasoningEffort>,
    think_lora_scale_bits: AtomicU32,
    api_key: Option<String>,
}

impl ChonkBackend {
    pub fn new(
        model_id: String,
        default_max_tokens: usize,
        default_effort: ReasoningEffort,
        api_key: Option<String>,
        scheduler: Arc<SchedulerHandle>,
    ) -> Self {
        Self {
            model_id,
            default_max_tokens,
            encode: EncodePool::new(scheduler.tokenizer.clone()),
            scheduler,
            default_effort: Mutex::new(default_effort),
            think_lora_scale_bits: AtomicU32::new(1.0f32.to_bits()),
            api_key,
        }
    }

    pub fn current_effort(&self) -> ReasoningEffort {
        *self.default_effort.lock().unwrap()
    }

    pub fn current_think_lora_scale(&self) -> f32 {
        f32::from_bits(self.think_lora_scale_bits.load(Ordering::Relaxed))
    }

    pub fn redact(&self, text: &str) -> String {
        redact_secret(text, self.api_key.as_deref())
    }

    async fn encode_draft_hints(&self, hints: Vec<String>) -> Result<Vec<Vec<u32>>, BackendError> {
        let bytes = hints.iter().map(String::len).sum();
        self.encode
            .run(bytes, move |tok| hints.iter().map(|h| tok.encode_ordinary(h)).collect())
            .await
    }

    async fn render_fork_lane(
        &self,
        req: &ForkBatchRequest,
        lane: &ForkLaneSpec,
    ) -> Result<(Vec<u32>, Option<usize>, bool, usize), BackendError> {
        let default_eff = resolve_reasoning_effort(
            req.reasoning_effort.as_deref(),
            None,
            self.current_effort(),
        );
        let effort = resolve_reasoning_effort(lane.reasoning_effort.as_deref(), None, default_eff);
        let tools = lane
            .tools
            .as_deref()
            .or(req.tools.as_deref())
            .filter(|t| !t.is_empty())
            .map(<[Value]>::to_vec);

        let mut all_messages = req.prefix_messages.clone();
        if !lane.suffix_messages.is_empty() {
            all_messages.extend(lane.suffix_messages.clone());
        } else if let Some(ref p) = lane.prompt {
            all_messages.push(RawChatMessage {
                role: "user".to_string(),
                content: Some(Value::String(p.clone())),
                reasoning_content: None,
                reasoning: None,
                tool_calls: None,
                tool_call_id: None,
                id: None,
                name: None,
            });
        }

        let max_thinking_tokens = lane.max_thinking_tokens.or(req.max_thinking_tokens);
        let bytes = prompt_text_bytes(&all_messages, tools.as_deref(), None);
        let (prompt_tokens, reasoning_budget, preclosed_think) = self
            .encode
            .run(bytes, move |tok| {
                prepare_prompt_and_budget(
                    tok,
                    &all_messages,
                    tools.as_deref(),
                    effort,
                    max_thinking_tokens,
                    None,
                )
            })
            .await?;
        let requested_max_tokens = lane
            .max_tokens
            .or(req.max_tokens)
            .unwrap_or(self.default_max_tokens)
            .max(1);
        let max_tokens = validate_and_clamp_context(
            prompt_tokens.len(),
            requested_max_tokens,
            self.scheduler.max_context,
        )?;
        Ok((prompt_tokens, reasoning_budget, preclosed_think, max_tokens))
    }
}

impl ParaBackend for ChonkBackend {
    fn model_id(&self) -> &str {
        &self.model_id
    }

    fn max_slots(&self) -> usize {
        self.scheduler.max_slots
    }

    fn default_max_tokens(&self) -> usize {
        self.default_max_tokens
    }

    fn default_reasoning_effort(&self) -> Option<ReasoningEffort> {
        Some(self.current_effort())
    }

    fn validate_fork<'a>(
        &'a self,
        req: &'a ForkBatchRequest,
    ) -> BoxFuture<'a, Result<(), BackendError>> {
        Box::pin(async move {
            if self.scheduler.cmd_tx.is_closed() {
                return Err(BackendError::unavailable("scheduler stopped"));
            }
            for lane in &req.lanes {
                self.render_fork_lane(req, lane).await?;
            }
            Ok(())
        })
    }

    fn health(&self) -> Value {
        let scheduler_alive = !self.scheduler.cmd_tx.is_closed();
        if !scheduler_alive {
            return json!({
                "status": "unavailable",
                "scheduler_alive": false,
                "para_core": true,
                "engine": "chonkmetal",
                "model": self.model_id,
                "error": "scheduler stopped",
            });
        }
        let cat = self.scheduler.catalog.lock().unwrap();
        let adapter_names = cat.names();
        let has_adapters = !adapter_names.is_empty();
        let dr = self.scheduler.drafter.lock().unwrap();
        let drafter_adapter = self.scheduler.metrics.drafter_adapter.lock().unwrap().clone();
        let dflash_replay = self.scheduler.replay_writer.stats();
        let cfg = &self.scheduler.config;
        json!({
            "status": "ok",
            "scheduler_alive": true,
            "para_core": true,
            "engine": "chonkmetal",
            "model": self.model_id,
            "architecture": cfg.architecture_summary(),
            "slots": self.scheduler.max_slots,
            "context_window": self.scheduler.max_context,
            "fork_batch": true,
            "prefix_fork": true,
            "prefix_cache": true,
            "has_adapters": has_adapters,
            "adapters": adapter_names,
            "max_blend_slots": MAX_BLEND_SLOTS,
            "think_lora_scale": self.current_think_lora_scale(),
            "reasoning_effort": self.current_effort().as_str(),
            "mtp_max_depth": self.scheduler.max_mtp_depth,
            "mtp_shortlist_vocab": self.scheduler.mtp_shortlist_vocab,
            "mtp_prompt_priming": true,
            "drafter_active": dr.drafter_active(),
            "drafter_kind": dr.kind.as_str(),
            "lockstep_drafter": self.scheduler.lockstep_drafter,
            "drafter_adapter": drafter_adapter,
            "dflash_replay": dflash_replay,
            "gpu_residency": self.scheduler.metrics.gpu_residency_json(),
            "record_dflash_per_request": true,
            "tree_spec_active": self.scheduler.tree_spec_active && self.scheduler.max_mtp_depth >= 2,
            "tree_nodes": MAX_TREE_NODES,
            "max_suffix_draft": MAX_SUFFIX_DRAFT,
            "coalesced_mxfp4_moe": true,
            "ane_prefill": self.scheduler.ane_status.to_json(),
            "mtp_adaptive_policy": {
                "lanes_1": mtp_depth_for_concurrency(1, self.scheduler.max_mtp_depth),
                "lanes_2": mtp_depth_for_concurrency(2, self.scheduler.max_mtp_depth),
                "lanes_4_plus": mtp_depth_for_concurrency(4, self.scheduler.max_mtp_depth),
            },
            "num_experts": cfg.moe.num_experts,
            "experts_per_tok": cfg.moe.num_experts_per_tok,
            "mock_mode": self.scheduler.is_mock,
        })
    }

    fn models(&self) -> Value {
        json!({
            "object": "list",
            "data": [{
                "id": self.model_id,
                "object": "model",
                "created": unix_ts(),
                "owned_by": "chonkmetal",
                "max_model_len": self.scheduler.max_context,
                "num_experts": self.scheduler.config.moe.num_experts,
            }]
        })
    }

    fn metrics(&self) -> Value {
        let mut v = self.scheduler.metrics.to_json(self.scheduler.max_slots);
        if let Some(obj) = v.as_object_mut() {
            obj.insert(
                "dflash_replay".to_string(),
                json!(self.scheduler.replay_writer.stats()),
            );
        }
        v
    }

    fn kv_cache(&self) -> Value {
        json!({
            "paged": true,
            "page_tokens": crate::state::PAGE_TOKENS,
            "max_slots": self.scheduler.max_slots,
            "context_window": self.scheduler.max_context,
            "dsa_layers": self.scheduler.config.total_dsa_layers_with_mtp(),
            "gdp_layers": self.scheduler.config.num_gdp_layers(),
            "prefix_forks": self.scheduler.metrics.prefix_forks.load(Ordering::Relaxed),
            "last_prefix_fork_ms": *self.scheduler.metrics.last_fork_ms.lock().unwrap(),
            "l2_capsules": self.scheduler.metrics.l2_files.load(Ordering::Relaxed),
            "l2_hits": self.scheduler.metrics.l2_hits.load(Ordering::Relaxed),
        })
    }

    fn adapters(&self) -> Value {
        let cat = self.scheduler.catalog.lock().unwrap();
        json!({
            "has_adapters": !cat.is_empty(),
            "max_blend_slots": MAX_BLEND_SLOTS,
            "think_lora_scale": self.current_think_lora_scale(),
            "adapters": cat.adapters,
        })
    }

    fn reload_adapters(&self) -> BoxFuture<'_, Result<Value, BackendError>> {
        Box::pin(async move {
            let (tx, rx) = oneshot::channel();
            self.scheduler
                .cmd_tx
                .send(SchedulerCmd::ReloadAdapters { reply: tx })
                .map_err(|_| BackendError::unavailable("scheduler closed"))?;
            let summaries = rx
                .await
                .map_err(|_| BackendError::unavailable("scheduler dropped reload reply"))?
                .map_err(|e| BackendError::internal(self.redact(&e.to_string())))?;
            Ok(json!({
                "ok": true,
                "count": summaries.len(),
                "adapters": summaries,
            }))
        })
    }

    fn reload_drafter(
        &self,
        payload: Option<DrafterReloadPayload>,
    ) -> BoxFuture<'_, Result<Value, BackendError>> {
        let path = payload
            .and_then(|p| p.path)
            .map(|s| s.trim().to_string())
            .filter(|s| {
                !s.is_empty()
                    && !s.eq_ignore_ascii_case("none")
                    && !s.eq_ignore_ascii_case("base")
            })
            .map(std::path::PathBuf::from);
        Box::pin(async move {
            let (tx, rx) = oneshot::channel();
            self.scheduler
                .cmd_tx
                .send(SchedulerCmd::ReloadDrafter { path, reply: tx })
                .map_err(|_| BackendError::unavailable("scheduler closed"))?;
            rx.await
                .map_err(|_| BackendError::unavailable("scheduler dropped drafter reload reply"))?
                .map_err(|e| BackendError::bad_request(self.redact(&e.to_string())))
        })
    }

    fn set_dflash_record(&self, payload: DFlashRecordPayload) -> Value {
        crate::dflash2_replay::set_recording_enabled(payload.enabled);
        self.scheduler
            .replay_writer
            .set_active_repo(payload.repo.as_deref());
        let stats = self.scheduler.replay_writer.stats();
        json!({ "ok": true, "dflash_replay": stats })
    }

    fn set_effort(&self, payload: EffortPayload) -> Value {
        let effort = ReasoningEffort::parse(&payload.effort).unwrap_or(ReasoningEffort::Low);
        *self.default_effort.lock().unwrap() = effort;
        json!({ "ok": true, "reasoning_effort": effort.as_str() })
    }

    fn set_think_lora_scale(&self, payload: ThinkLoraScalePayload) -> Value {
        let clamped = if payload.scale.is_finite() {
            payload.scale.clamp(0.0, 1.0)
        } else {
            0.0
        };
        self.think_lora_scale_bits
            .store(clamped.to_bits(), Ordering::Relaxed);
        json!({ "ok": true, "think_lora_scale": clamped })
    }

    fn submit_chat(
        &self,
        req_id: String,
        req: ChatCompletionRequest,
    ) -> BoxFuture<'_, Result<tokio_mpsc::UnboundedReceiver<StreamEvent>, BackendError>> {
        Box::pin(async move {
            if req.messages.is_empty() {
                return Err(BackendError::bad_request("messages must not be empty"));
            }
            let enable_thinking = req
                .chat_template_kwargs
                .as_ref()
                .and_then(|v| v.get("enable_thinking"))
                .and_then(|x| x.as_bool());
            let effort = resolve_reasoning_effort(
                req.reasoning_effort.as_deref(),
                enable_thinking,
                self.current_effort(),
            );
            fn prompt_tools(req: &ChatCompletionRequest) -> Option<&[Value]> {
                req.prefix_tools
                    .as_deref()
                    .or(req.tools.as_deref())
                    .filter(|t| !t.is_empty())
            }
            let bytes = prompt_text_bytes(
                &req.messages,
                prompt_tools(&req),
                req.response_format.as_ref(),
            );
            let (req, (prompt_tokens, reasoning_budget, preclosed_think)) = self
                .encode
                .run(bytes, move |tok| {
                    let prompt = crate::scheduler::prepare_with_format(
                        tok,
                        &req.messages,
                        prompt_tools(&req),
                        effort,
                        req.max_thinking_tokens,
                        req.chat_template_kwargs.as_ref(),
                        req.response_format.as_ref(),
                    );
                    (req, prompt)
                })
                .await?;
            let requested_max_tokens = req
                .max_completion_tokens
                .or(req.max_tokens)
                .unwrap_or(self.default_max_tokens)
                .max(1);
            let max_tokens = validate_and_clamp_context(
                prompt_tokens.len(),
                requested_max_tokens,
                self.scheduler.max_context,
            )?;

            let (
                adapters,
                adapter_label,
                meta_think_scale,
                meta_answer_scale,
                meta_ramp_start,
                meta_ramp_tokens,
            ) = {
                let cat = self.scheduler.catalog.lock().unwrap();
                match cat.resolve_spec(req.adapter.as_deref()) {
                    Some((resolved, label)) => {
                        let ms = cat.metadata_think_lora_scale(&resolved);
                        let ans = cat.metadata_answer_lora_scale(&resolved);
                        let rs = cat.metadata_think_ramp_start(&resolved);
                        let rt = cat.metadata_think_ramp_tokens(&resolved);
                        (resolved, Some(label), ms, ans, rs, rt)
                    }
                    None => (Vec::new(), None, None, None, None, None),
                }
            };
            let think_lora_scale = req
                .think_lora_scale
                .or(meta_think_scale)
                .unwrap_or_else(|| self.current_think_lora_scale())
                .clamp(0.0, 1.0);
            let answer_lora_scale = req
                .answer_lora_scale
                .or(meta_answer_scale)
                .unwrap_or(1.0)
                .clamp(0.0, 1.0);

            let mut hints_text = normalize_draft_hints(req.draft_hints.as_deref(), None);
            if let Some(pred_text) = req.prediction.as_ref().and_then(extract_prediction_text) {
                if !pred_text.is_empty() {
                    hints_text.push(pred_text);
                }
            }
            let draft_hints = self.encode_draft_hints(hints_text).await?;

            let sample = SampleParams {
                temperature: req.temperature.unwrap_or(0.0),
                top_p: req.top_p.unwrap_or(1.0),
                top_k: req.top_k.unwrap_or(0),
                min_p: req.min_p.unwrap_or(0.0),
                presence_penalty: req.presence_penalty.unwrap_or(0.0),
                frequency_penalty: req.frequency_penalty.unwrap_or(0.0),
                repetition_penalty: req.repetition_penalty.unwrap_or(1.0),
            };
            let stop_strings = req.stop.map(|s| s.into_vec()).unwrap_or_default();

            let allow_tools = req.tools.as_ref().is_some_and(|t| !t.is_empty())
                && req.tool_choice.as_ref().and_then(|v| v.as_str()) != Some("none");
            let record_dflash = req.record_dflash;
            let cache_history = req.cache_history;
            let (tx, rx) = tokio_mpsc::unbounded_channel();
            self.scheduler
                .cmd_tx
                .send(SchedulerCmd::Submit(ScheduledRequest {
                    req_id,
                    batch_id: None,
                    prompt_tokens,
                    max_tokens,
                    reasoning_budget,
                    preclosed_think,
                    allow_tools,
                    record_dflash,
                    return_state_vec: req.return_state_vec,
                    cache_history,
                    sample,
                    stop_strings,
                    adapters,
                    adapter_label,
                    think_lora_scale,
                    answer_lora_scale,
                    think_ramp_start: req.think_ramp_start.or(meta_ramp_start),
                    think_ramp_tokens: req.think_ramp_tokens.or(meta_ramp_tokens),
                    draft_hints,
                    tx,
                }))
                .map_err(|_| BackendError::unavailable("scheduler stopped"))?;

            Ok(rx)
        })
    }

    fn prime_fork<'a>(
        &'a self,
        batch_id: &'a str,
        messages: &'a [RawChatMessage],
        tools: Option<&'a [Value]>,
        effort: ReasoningEffort,
    ) -> BoxFuture<'a, Result<(usize, usize), BackendError>> {
        Box::pin(async move {
            let bytes = prompt_text_bytes(messages, tools, None);
            let mut messages = messages.to_vec();
            let tools = tools.map(<[Value]>::to_vec);
            let prompt_tokens = self
                .encode
                .run(bytes, move |tok| {
                    let render = |messages: &[RawChatMessage]| {
                        render_mistral_v15_prompt(tok, messages, tools.as_deref(), effort, false)
                    };
                    let mut base_tokens = render(&messages);
                    // Compute the exact BPE-boundary-invariant prefix shared with any appended user
                    // lane: when `prefix_messages` ends in a `user` turn, `sanitize_mistral_turns`
                    // joins the lane's prompt with `"\n\n"`, which can both drop trailing `[/INST]`
                    // and merge trailing whitespace tokens (e.g. `"\n"` + `"\n\n"` -> `"\n\n\n"`).
                    // Taking the LCP against a probe suffix guarantees every fork lane hits 100% of
                    // the primed KV + GDP state via `<1ms` GPU fork!
                    messages.push(RawChatMessage {
                        role: "user".to_string(),
                        content: Some(Value::String("\u{0001}".to_string())),
                        reasoning_content: None,
                        reasoning: None,
                        tool_calls: None,
                        tool_call_id: None,
                        id: None,
                        name: None,
                    });
                    let lcp = base_tokens
                        .iter()
                        .zip(&render(&messages))
                        .take_while(|(a, b)| a == b)
                        .count();
                    if lcp > 0 {
                        base_tokens.truncate(lcp);
                    }
                    base_tokens
                })
                .await?;
            validate_and_clamp_context(prompt_tokens.len(), 1, self.scheduler.max_context)?;
            let (tx, rx) = oneshot::channel();
            self.scheduler
                .cmd_tx
                .send(SchedulerCmd::PrimePrefix {
                    batch_id: batch_id.to_string(),
                    prompt_tokens,
                    reply: tx,
                })
                .map_err(|_| BackendError::unavailable("scheduler stopped"))?;
            rx.await
                .map_err(|_| BackendError::unavailable("scheduler dropped prime_fork reply"))?
                .map_err(|e| BackendError::internal(self.redact(&e.to_string())))
        })
    }

    fn submit_fork_lane<'a>(
        &'a self,
        batch_id: &'a str,
        idx: usize,
        req: &'a mut ForkBatchRequest,
        lane: ForkLaneSpec,
    ) -> BoxFuture<'a, Result<LaneHandle, BackendError>> {
        Box::pin(async move {
            let lane_id = lane.id.clone().unwrap_or_else(|| format!("lane-{idx}"));
            let (prompt_tokens, reasoning_budget, preclosed_think, max_tokens) =
                self.render_fork_lane(req, &lane).await?;

            let (
                adapters,
                adapter_label,
                meta_think_scale,
                meta_answer_scale,
                meta_ramp_start,
                meta_ramp_tokens,
            ) = {
                let cat = self.scheduler.catalog.lock().unwrap();
                match cat.resolve_spec(lane.adapter.as_deref()) {
                    Some((resolved, label)) => {
                        let ms = cat.metadata_think_lora_scale(&resolved);
                        let ans = cat.metadata_answer_lora_scale(&resolved);
                        let rs = cat.metadata_think_ramp_start(&resolved);
                        let rt = cat.metadata_think_ramp_tokens(&resolved);
                        (resolved, Some(label), ms, ans, rs, rt)
                    }
                    None => (Vec::new(), None, None, None, None, None),
                }
            };
            let think_lora_scale = lane
                .think_lora_scale
                .or(req.think_lora_scale)
                .or(meta_think_scale)
                .unwrap_or_else(|| self.current_think_lora_scale())
                .clamp(0.0, 1.0);
            let answer_lora_scale = lane
                .answer_lora_scale
                .or(req.answer_lora_scale)
                .or(meta_answer_scale)
                .unwrap_or(1.0)
                .clamp(0.0, 1.0);

            let hints_text =
                normalize_draft_hints(req.draft_hints.as_deref(), lane.draft_hints.as_deref());
            let draft_hints = self.encode_draft_hints(hints_text).await?;

            let sample = SampleParams {
                temperature: lane.temperature.or(req.temperature).unwrap_or(0.0),
                top_p: lane.top_p.or(req.top_p).unwrap_or(1.0),
                top_k: lane.top_k.or(req.top_k).unwrap_or(0),
                min_p: lane.min_p.unwrap_or(0.0),
                presence_penalty: lane.presence_penalty.or(req.presence_penalty).unwrap_or(0.0),
                frequency_penalty: lane.frequency_penalty.unwrap_or(0.0),
                repetition_penalty: lane
                    .repetition_penalty
                    .or(req.repetition_penalty)
                    .unwrap_or(1.0),
            };
            let stop_strings = lane.stop.map(|s| s.into_vec()).unwrap_or_default();

            let lane_tools = lane.tools.as_deref().or(req.tools.as_deref());
            let allow_tools = lane_tools.is_some_and(|t| !t.is_empty());
            let record_dflash = req.record_dflash;
            let (tx, rx) = tokio_mpsc::unbounded_channel();
            self.scheduler
                .cmd_tx
                .send(SchedulerCmd::Submit(ScheduledRequest {
                    req_id: format!("{batch_id}-{lane_id}"),
                    batch_id: Some(batch_id.to_string()),
                    prompt_tokens,
                    max_tokens,
                    reasoning_budget,
                    preclosed_think,
                    allow_tools,
                    record_dflash,
                    return_state_vec: req.return_state_vec,
                    cache_history: false,
                    sample,
                    stop_strings,
                    adapters,
                    adapter_label: adapter_label.clone(),
                    think_lora_scale,
                    answer_lora_scale,
                    think_ramp_start: lane
                        .think_ramp_start
                        .or(req.think_ramp_start)
                        .or(meta_ramp_start),
                    think_ramp_tokens: lane
                        .think_ramp_tokens
                        .or(req.think_ramp_tokens)
                        .or(meta_ramp_tokens),
                    draft_hints,
                    tx,
                }))
                .map_err(|_| BackendError::unavailable("scheduler stopped"))?;

            Ok(LaneHandle {
                idx,
                id: lane_id,
                loop_passes: lane.loop_passes.unwrap_or(1),
                adapter: adapter_label,
                max_tokens,
                rx,
            })
        })
    }
}

/// Build the complete `chonkmetal` Axum 0.8 router:
/// - All 23 `para-core` routes (`/health`, `/v1/chat/completions`, `/v1/fork_batch`, `/v1/fork_batch/continue`, `/adapters`, `/metrics`, etc.)
/// - `/v1/prefixes` (`GET` list cached warm prefix slots, `DELETE` evict idle cached prefixes)
/// - Constant-time Bearer / `x-api-key` auth middleware when `api_key` is configured
pub fn build_chonk_router(backend: Arc<ChonkBackend>, api_key: Option<String>) -> Router {
    let para_router = build_router(backend.clone() as Arc<dyn ParaBackend>);
    let extra_routes = Router::new()
        .route(
            "/v1/prefixes",
            get(handle_list_prefixes).delete(handle_clear_prefixes),
        )
        .route(
            "/v1/traces",
            get(handle_list_traces).delete(handle_clear_traces),
        )
        .with_state(backend.clone());

    let app = para_router.merge(extra_routes);
    if let Some(key) = api_key.filter(|k| !k.is_empty()) {
        app.layer(middleware::from_fn_with_state(Arc::new(key), auth_middleware))
    } else {
        app
    }
}

async fn handle_list_prefixes(State(backend): State<Arc<ChonkBackend>>) -> Response {
    let (tx, rx) = oneshot::channel();
    if backend
        .scheduler
        .cmd_tx
        .send(SchedulerCmd::ListPrefixes { reply: tx })
        .is_err()
    {
        return (
            StatusCode::SERVICE_UNAVAILABLE,
            Json(json!({ "error": { "message": "scheduler unavailable" } })),
        )
            .into_response();
    }
    match rx.await {
        Ok(prefixes) => Json(json!({
            "object": "list",
            "max_slots": backend.scheduler.max_slots,
            "prefix_forks": backend.scheduler.metrics.prefix_forks.load(Ordering::Relaxed),
            "last_prefix_fork_ms": *backend.scheduler.metrics.last_fork_ms.lock().unwrap(),
            "data": prefixes,
        }))
        .into_response(),
        Err(_) => (
            StatusCode::SERVICE_UNAVAILABLE,
            Json(json!({ "error": { "message": "scheduler dropped prefix list" } })),
        )
            .into_response(),
    }
}

async fn handle_clear_prefixes(State(backend): State<Arc<ChonkBackend>>) -> Response {
    let (tx, rx) = oneshot::channel();
    if backend
        .scheduler
        .cmd_tx
        .send(SchedulerCmd::ClearPrefixes { reply: tx })
        .is_err()
    {
        return (
            StatusCode::SERVICE_UNAVAILABLE,
            Json(json!({ "error": { "message": "scheduler unavailable" } })),
        )
            .into_response();
    }
    match rx.await {
        Ok(cleared) => Json(json!({ "ok": true, "cleared_slots": cleared })).into_response(),
        Err(_) => (
            StatusCode::SERVICE_UNAVAILABLE,
            Json(json!({ "error": { "message": "scheduler dropped prefix clear" } })),
        )
            .into_response(),
    }
}

async fn handle_list_traces(State(backend): State<Arc<ChonkBackend>>) -> Response {
    Json(backend.scheduler.traces.to_json()).into_response()
}

async fn handle_clear_traces(State(backend): State<Arc<ChonkBackend>>) -> Response {
    let cleared = backend.scheduler.traces.clear();
    Json(json!({ "ok": true, "cleared": cleared })).into_response()
}

async fn auth_middleware(
    State(expected): State<Arc<String>>,
    headers: HeaderMap,
    req: Request,
    next: Next,
) -> Response {
    if req.uri().path() == "/health" {
        return next.run(req).await;
    }
    let supplied = headers
        .get(header::AUTHORIZATION)
        .and_then(|v| v.to_str().ok())
        .and_then(|v| v.strip_prefix("Bearer ").or_else(|| v.strip_prefix("bearer ")))
        .or_else(|| headers.get("x-api-key").and_then(|v| v.to_str().ok()));

    match supplied {
        Some(tok) if constant_time_eq(tok.as_bytes(), expected.as_bytes()) => next.run(req).await,
        _ => (
            StatusCode::UNAUTHORIZED,
            Json(json!({
                "error": {
                    "message": "Invalid or missing API key",
                    "type": "authentication_error",
                }
            })),
        )
            .into_response(),
    }
}

pub fn constant_time_eq(a: &[u8], b: &[u8]) -> bool {
    if a.len() != b.len() {
        return false;
    }
    let mut diff = 0u8;
    for (&x, &y) in a.iter().zip(b.iter()) {
        diff |= x ^ y;
    }
    diff == 0
}

/// Hard context-window gate at HTTP admission: rejects prompts that leave zero generation room
/// with HTTP 400 Bad Request (`exceed_context_size_error` with `n_ctx` and `n_prompt_tokens` so
/// Para auto-compacts and retries), and clamps `max_tokens` to remaining context capacity when the
/// prompt fits so decode and speculative MTP steps never overflow the slot page table.
fn validate_and_clamp_context(
    prompt_len: usize,
    requested_max_tokens: usize,
    max_context: usize,
) -> Result<usize, BackendError> {
    if prompt_len >= max_context {
        return Err(BackendError::exceed_context_size(
            max_context,
            prompt_len,
            format!(
                "context_length_exceeded: prompt length ({prompt_len} tokens) exceeds context window ({max_context} tokens); shorten the prompt or increase --context"
            ),
        ));
    }
    let remaining = max_context - prompt_len;
    Ok(requested_max_tokens.min(remaining).max(1))
}

/// Roughly how much text rendering these will encode. Only decides where the work runs.
fn prompt_text_bytes(
    messages: &[RawChatMessage],
    tools: Option<&[Value]>,
    response_format: Option<&Value>,
) -> usize {
    fn text_bytes(value: &Value) -> usize {
        match value {
            Value::String(s) => s.len(),
            Value::Array(items) => items.iter().map(text_bytes).sum(),
            Value::Object(fields) => fields.iter().map(|(k, v)| k.len() + text_bytes(v)).sum(),
            _ => 4,
        }
    }
    messages
        .iter()
        .flat_map(|m| m.content.iter().chain(m.tool_calls.iter().flatten()))
        .chain(tools.unwrap_or_default())
        .chain(response_format)
        .map(text_bytes)
        .sum()
}

pub fn redact_secret(text: &str, secret: Option<&str>) -> String {
    match secret.filter(|s| !s.is_empty()) {
        Some(s) => text.replace(s, "[REDACTED]"),
        None => text.to_string(),
    }
}

/// Extract OpenAI Predicted Outputs (`prediction`) text for BurstEdit suffix seeding.
/// Accepts either a plain string, `{"type":"content","content":"..."}`, or
/// `{"type":"content","content":[{"type":"text","text":"..."}]}`.
pub fn extract_prediction_text(val: &Value) -> Option<String> {
    if let Some(s) = val.as_str() {
        return (!s.is_empty()).then(|| s.to_string());
    }
    let content = val.get("content")?;
    if let Some(s) = content.as_str() {
        return (!s.is_empty()).then(|| s.to_string());
    }
    if let Some(arr) = content.as_array() {
        let mut out = String::new();
        for part in arr {
            if let Some(t) = part.get("text").and_then(|x| x.as_str()) {
                out.push_str(t);
            }
        }
        return (!out.is_empty()).then_some(out);
    }
    None
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::time::Duration;
    use tower::ServiceExt;

    /// Router over the mock scheduler, and the length of every prompt that reaches it.
    fn mock_app() -> (Arc<ChonkBackend>, Router, std::sync::mpsc::Receiver<usize>) {
        let (tx, rx) = std::sync::mpsc::channel();
        let scheduler = SchedulerHandle::spawn_mock(
            Default::default(),
            Arc::new(crate::tekken::TekkenTokenizer::synthetic_v15()),
            crate::lora::AdapterCatalog::from_summaries(None, vec![]),
            4,
            131_072,
            3,
            Some(Arc::new(move |req, tok| {
                let _ = tx.send(req.prompt_tokens.len());
                vec![tok.special.eos]
            })),
        );
        let backend = Arc::new(ChonkBackend::new(
            "mock".into(),
            16,
            ReasoningEffort::Low,
            None,
            Arc::new(scheduler),
        ));
        (backend.clone(), build_chonk_router(backend, None), rx)
    }

    fn post(path: &str, prefix: Option<&str>, body: &Value) -> Request {
        let mut req = Request::post(path).header("content-type", "application/json");
        if let Some(handle) = prefix {
            req = req.header(para_core::PREFIX_HEADER, handle);
        }
        req.body(axum::body::Body::from(body.to_string())).unwrap()
    }

    /// Every route that encodes client text must wait its turn in the pool without holding a worker,
    /// and must not do the work at all if the client leaves first.
    #[tokio::test]
    async fn every_encoding_route_goes_through_the_pool() {
        let (backend, app, prompts) = mock_app();
        let long = "0123456789 ".repeat(2000);
        let messages = json!([{"role": "user", "content": long}]);
        let saved = app
            .clone()
            .oneshot(post("/v1/fork_batch", Some("save"), &json!({
                "prefix_messages": messages, "lanes": [{"prompt": "a"}],
            })))
            .await
            .unwrap();
        let handle = saved.headers()[para_core::PREFIX_HEADER].to_str().unwrap().to_string();
        while prompts.try_recv().is_ok() {}

        let short = json!([{"role": "user", "content": "hi"}]);
        let lanes = json!([{"prompt": "a"}, {"prompt": "b"}]);
        let cases = [
            ("chat", "/v1/chat/completions", None, json!({"messages": messages}), 1),
            ("tools", "/v1/chat/completions", None, json!({"messages": short, "tools": [
                {"type": "function", "function": {"name": "f", "description": long}},
            ]}), 1),
            ("response_format", "/v1/chat/completions", None, json!({"messages": short,
                "response_format": {"type": "json_schema", "json_schema": {"schema": {"title": long}}},
            }), 1),
            ("prediction", "/v1/chat/completions", None,
                json!({"messages": short, "prediction": long}), 1),
            ("fork", "/v1/fork_batch", None,
                json!({"prefix_messages": messages, "lanes": lanes}), 2),
            ("fork lane", "/v1/fork_batch", None,
                json!({"prefix_messages": short, "lanes": [{"prompt": long}]}), 1),
            ("continue", "/v1/fork_batch/continue", Some(handle.as_str()),
                json!({"prefix_messages": [], "lanes": lanes}), 2),
        ];
        for (name, path, prefix, body, expected_prompts) in &cases {
            let all_slots = backend.encode.running.available_permits() as u32;
            let busy = backend.encode.running.acquire_many(all_slots).await.unwrap();
            let abandoned = app.clone().oneshot(post(path, *prefix, body));
            let waiting = tokio::time::timeout(Duration::from_millis(50), abandoned).await;
            assert!(waiting.is_err(), "{name} did not wait for the pool");
            let health = app
                .clone()
                .oneshot(Request::get("/health").body(axum::body::Body::empty()).unwrap())
                .await
                .unwrap();
            assert_eq!(health.status(), StatusCode::OK);
            drop(busy);
            tokio::time::sleep(Duration::from_millis(20)).await;
            assert!(prompts.try_recv().is_err(), "{name} ran after its client left");

            let done = app.clone().oneshot(post(path, *prefix, body)).await.unwrap();
            assert_eq!(done.status(), StatusCode::OK, "{name}");
            assert_eq!(prompts.try_iter().count(), *expected_prompts, "{name}");
        }
    }

    /// A streamed fork answers first and encodes its lanes in a background task, which has to notice
    /// a disconnect by itself.
    #[tokio::test]
    async fn streamed_fork_stops_encoding_when_the_client_leaves() {
        let (backend, app, _prompts) = mock_app();
        let running = &backend.encode.running;
        let all_slots = running.available_permits() as u32;
        let body = json!({"stream": true, "lanes": [{"prompt": "7 ".repeat(4000)}]});
        for client_leaves in [false, true] {
            let response = app.clone().oneshot(post("/v1/fork_batch", None, &body)).await.unwrap();
            assert_eq!(response.status(), StatusCode::OK);
            // The background task has not run yet on this single-threaded runtime.
            let busy = running.acquire_many(all_slots).await.unwrap();
            tokio::time::sleep(Duration::from_millis(20)).await;
            if client_leaves {
                drop(response);
                tokio::time::sleep(Duration::from_millis(20)).await;
            }
            // Released slots go straight to whoever is queued for one.
            drop(busy);
            assert_eq!(running.try_acquire_many(all_slots).is_ok(), client_leaves);
        }
    }

    #[test]
    fn state_vec_requests_default_off() {
        for flag in [None, Some(false), Some(true)] {
            let mut body = json!({"messages": [], "lanes": []});
            if let Some(enabled) = flag {
                body["return_state_vec"] = json!(enabled);
            }
            let chat: ChatCompletionRequest = serde_json::from_value(body.clone()).unwrap();
            let fork: ForkBatchRequest = serde_json::from_value(body).unwrap();
            assert_eq!(chat.return_state_vec, flag.unwrap_or(false));
            assert_eq!(fork.return_state_vec, chat.return_state_vec);
        }
    }

    #[tokio::test]
    async fn state_vec_done_round_trip_omits_none() {
        let mut body = json!({"Done": {
            "finish_reason": "stop", "full_text": "", "reasoning_text": "", "tool_calls": null,
            "prompt_tokens": 1, "cached_tokens": 0, "completion_tokens": 1, "reasoning_tokens": 0,
            "prefill_ms": 0.0, "decode_ms": 0.0, "mean_accept": 1.0
        }});
        for enabled in [false, true] {
            if enabled {
                body["Done"]["state_vec"] = json!([1.0, 0.0]);
            }
            let event: StreamEvent = serde_json::from_value(body.clone()).unwrap();
            assert_eq!(serde_json::to_value(&event).unwrap(), body);
            let (tx, rx) = tokio_mpsc::unbounded_channel();
            tx.send(event).unwrap();
            let resp = para_core::sse::chat_json_response("id".into(), "model".into(), 0, rx).await;
            let bytes = axum::body::to_bytes(resp.into_body(), 4096).await.unwrap();
            let wire: Value = serde_json::from_slice(&bytes).unwrap();
            assert_eq!(wire.get("state_vec"), body["Done"].get("state_vec"));
        }
    }

    #[test]
    fn extract_prediction_text_supports_openai_shapes() {
        assert_eq!(
            extract_prediction_text(&json!("fn main() {}")).as_deref(),
            Some("fn main() {}")
        );
        assert_eq!(
            extract_prediction_text(&json!({
                "type": "content",
                "content": "let x = 42;"
            }))
            .as_deref(),
            Some("let x = 42;")
        );
        assert_eq!(
            extract_prediction_text(&json!({
                "type": "content",
                "content": [
                    {"type": "text", "text": "hello "},
                    {"type": "text", "text": "world"}
                ]
            }))
            .as_deref(),
            Some("hello world")
        );
        assert_eq!(extract_prediction_text(&json!({"type": "content", "content": ""})), None);
    }
}
