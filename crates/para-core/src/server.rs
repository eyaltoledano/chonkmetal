//! Model-agnostic Axum 0.8 router and `ParaBackend` trait for Paracode engines.
//!
//! Owns all 23 OpenAI + Paracode HTTP routes (including `/v1/fork_batch`,
//! `/v1/fork_batch/continue`, opaque `x-q4-prefix` handles, streaming SSE framing,
//! client disconnect cancellation, and secret-free error responses) with zero
//! GPU or model-specific dependencies.

use std::convert::Infallible;
use std::future::Future;
use std::pin::Pin;
use std::sync::{Arc, Mutex};

use axum::extract::State;
use axum::http::{HeaderMap, StatusCode};
use axum::response::sse::{Event, KeepAlive, Sse};
use axum::response::{IntoResponse, Response};
use axum::routing::{get, post};
use axum::{Json, Router};
use futures_util::StreamExt;
use serde_json::{json, Value};
use tokio::sync::mpsc as tokio_mpsc;
use tokio_stream::wrappers::UnboundedReceiverStream;
use uuid::Uuid;

use crate::prefixes::{Prefixes, PREFIX_HEADER};
use crate::protocol::{
    unix_ts, BackendError, ChatCompletionRequest, DFlashRecordPayload, DrafterReloadPayload,
    EffortPayload, ForkBatchRequest, ForkLaneSpec, LaneHandle, LoopPayload, RawChatMessage,
    ReasoningEffort, RoutingPayload, SlotLoopPayload, StreamEvent, ThinkLoraScalePayload,
    VisionPayload,
};
use crate::sse::{add_state_vec, chat_json_response, chat_sse_response, fork_batch_done_payload};

pub type BoxFuture<'a, T> = Pin<Box<dyn Future<Output = T> + Send + 'a>>;

/// Backend contract implemented by any Paracode inference engine (Metal, MLX, llama.cpp, vLLM, mock).
pub trait ParaBackend: Send + Sync + 'static {
    fn model_id(&self) -> &str;
    fn max_slots(&self) -> usize;
    fn default_max_tokens(&self) -> usize;
    fn default_reasoning_effort(&self) -> Option<ReasoningEffort> {
        None
    }

    fn health(&self) -> Value;
    /// Check every lane before anything is primed or submitted. Must not block: a backend that
    /// tokenizes here does it off the async workers.
    fn validate_fork<'a>(
        &'a self,
        _req: &'a ForkBatchRequest,
    ) -> BoxFuture<'a, Result<(), BackendError>> {
        Box::pin(async { Ok(()) })
    }
    fn models(&self) -> Value;
    fn metrics(&self) -> Value;
    fn kv_cache(&self) -> Value;
    fn adapters(&self) -> Value;

    fn reload_adapters(&self) -> BoxFuture<'_, Result<Value, BackendError>> {
        Box::pin(async {
            Err(BackendError::new(
                StatusCode::NOT_IMPLEMENTED,
                "adapter reload is not supported by this backend",
            ))
        })
    }

    fn reload_drafter(
        &self,
        _payload: Option<DrafterReloadPayload>,
    ) -> BoxFuture<'_, Result<Value, BackendError>> {
        Box::pin(async {
            Err(BackendError::new(
                StatusCode::NOT_IMPLEMENTED,
                "drafter reload is not supported by this backend",
            ))
        })
    }

    fn set_routing(&self, _payload: RoutingPayload) -> Value {
        json!({ "ok": false, "error": "routing config is not supported by this backend" })
    }

    fn set_loop(&self, _payload: LoopPayload) -> Value {
        json!({ "ok": false, "loop_passes": 1, "loop_auto": false, "loop_mode": "off", "loop_available": false, "error": "loop config is not supported by this backend" })
    }

    fn set_slot_loop(&self, _payload: SlotLoopPayload) -> Value {
        json!({ "ok": false, "error": "slot-loop config is not supported by this backend" })
    }

    fn set_vision(&self, _payload: VisionPayload) -> Value {
        json!({ "ok": false, "vision": false, "vision_available": false, "error": "vision config is not supported by this backend" })
    }

    fn set_effort(&self, payload: EffortPayload) -> Value {
        let effort = ReasoningEffort::parse(&payload.effort).unwrap_or(ReasoningEffort::Low);
        json!({ "ok": true, "reasoning_effort": effort.as_str() })
    }

    fn set_think_lora_scale(&self, payload: ThinkLoraScalePayload) -> Value {
        let clamped = if payload.scale.is_finite() {
            payload.scale.clamp(0.0, 1.0)
        } else {
            0.0
        };
        json!({ "ok": true, "think_lora_scale": clamped })
    }

    fn set_dflash_record(&self, payload: DFlashRecordPayload) -> Value {
        json!({ "ok": false, "enabled": payload.enabled, "error": "replay recording is not supported by this backend" })
    }

    fn submit_chat(
        &self,
        req_id: String,
        req: ChatCompletionRequest,
    ) -> BoxFuture<'_, Result<tokio_mpsc::UnboundedReceiver<StreamEvent>, BackendError>>;

    fn prime_fork<'a>(
        &'a self,
        batch_id: &'a str,
        messages: &'a [RawChatMessage],
        tools: Option<&'a [Value]>,
        effort: ReasoningEffort,
    ) -> BoxFuture<'a, Result<(usize, usize), BackendError>>;

    fn submit_fork_lane<'a>(
        &'a self,
        batch_id: &'a str,
        idx: usize,
        req: &'a mut ForkBatchRequest,
        lane: ForkLaneSpec,
    ) -> BoxFuture<'a, Result<LaneHandle, BackendError>>;
}

struct ServerState {
    backend: Arc<dyn ParaBackend>,
    prefixes: Mutex<Prefixes>,
}

/// Build the complete Paracode + OpenAI Axum 0.8 router for any [`ParaBackend`].
pub fn build_router(backend: Arc<dyn ParaBackend>) -> Router {
    let state = Arc::new(ServerState {
        backend,
        prefixes: Mutex::default(),
    });
    Router::new()
        .route("/health", get(handle_health))
        .route("/v1/models", get(handle_models))
        .route("/models", get(handle_models))
        .route("/metrics", get(handle_metrics))
        .route("/v1/adapters", get(handle_adapters))
        .route("/adapters", get(handle_adapters))
        .route("/v1/adapters/reload", post(handle_adapters_reload))
        .route("/adapters/reload", post(handle_adapters_reload))
        .route("/v1/drafter/reload", post(handle_drafter_reload))
        .route("/drafter/reload", post(handle_drafter_reload))
        .route("/v1/kv-cache", get(handle_kv_cache))
        .route("/config/routing", post(handle_set_routing))
        .route("/config/loop", post(handle_set_loop))
        .route("/config/slot-loop", post(handle_set_slot_loop))
        .route("/config/vision", post(handle_set_vision))
        .route("/config/effort", post(handle_set_effort))
        .route("/config/think-lora-scale", post(handle_set_think_lora_scale))
        .route("/config/dflash-record", post(handle_set_dflash_record))
        .route("/v1/chat/completions", post(handle_chat_completions))
        .route("/chat/completions", post(handle_chat_completions))
        .route("/v1/fork_batch", post(handle_fork_batch))
        .route("/fork_batch", post(handle_fork_batch))
        .route("/v1/fork_batch/continue", post(continue_fork_batch))
        .layer(axum::extract::DefaultBodyLimit::max(64 * 1024 * 1024))
        .with_state(state)
}

fn error_response(err: BackendError) -> Response {
    let mut obj = serde_json::Map::new();
    obj.insert("message".to_string(), Value::String(err.message));
    if let Some(t) = err.error_type {
        obj.insert("type".to_string(), Value::String(t));
    }
    if let Some(n_ctx) = err.n_ctx {
        obj.insert("n_ctx".to_string(), json!(n_ctx));
    }
    if let Some(n_prompt) = err.n_prompt_tokens {
        obj.insert("n_prompt_tokens".to_string(), json!(n_prompt));
    }
    (err.status, Json(json!({ "error": Value::Object(obj) }))).into_response()
}

fn ok_or_error_json(res: Result<Value, BackendError>) -> Response {
    match res {
        Ok(val) => Json(val).into_response(),
        Err(err) => (err.status, Json(json!({ "ok": false, "error": err.message }))).into_response(),
    }
}

async fn handle_health(State(st): State<Arc<ServerState>>) -> Response {
    let val = st.backend.health();
    let ok = val
        .get("status")
        .and_then(|v| v.as_str())
        .unwrap_or("ok")
        == "ok";
    if ok {
        (StatusCode::OK, Json(val)).into_response()
    } else {
        (StatusCode::SERVICE_UNAVAILABLE, Json(val)).into_response()
    }
}

async fn handle_models(State(st): State<Arc<ServerState>>) -> Json<Value> {
    Json(st.backend.models())
}

async fn handle_metrics(State(st): State<Arc<ServerState>>) -> Json<Value> {
    Json(st.backend.metrics())
}

async fn handle_kv_cache(State(st): State<Arc<ServerState>>) -> Json<Value> {
    Json(st.backend.kv_cache())
}

async fn handle_adapters(State(st): State<Arc<ServerState>>) -> Json<Value> {
    Json(st.backend.adapters())
}

async fn handle_adapters_reload(State(st): State<Arc<ServerState>>) -> Response {
    ok_or_error_json(st.backend.reload_adapters().await)
}

async fn handle_drafter_reload(
    State(st): State<Arc<ServerState>>,
    body: Option<Json<DrafterReloadPayload>>,
) -> Response {
    ok_or_error_json(st.backend.reload_drafter(body.map(|Json(p)| p)).await)
}

async fn handle_set_routing(
    State(st): State<Arc<ServerState>>,
    Json(req): Json<RoutingPayload>,
) -> Json<Value> {
    Json(st.backend.set_routing(req))
}

async fn handle_set_loop(
    State(st): State<Arc<ServerState>>,
    Json(req): Json<LoopPayload>,
) -> Json<Value> {
    Json(st.backend.set_loop(req))
}

async fn handle_set_slot_loop(
    State(st): State<Arc<ServerState>>,
    Json(req): Json<SlotLoopPayload>,
) -> Json<Value> {
    Json(st.backend.set_slot_loop(req))
}

async fn handle_set_vision(
    State(st): State<Arc<ServerState>>,
    Json(req): Json<VisionPayload>,
) -> Json<Value> {
    Json(st.backend.set_vision(req))
}

async fn handle_set_effort(
    State(st): State<Arc<ServerState>>,
    Json(req): Json<EffortPayload>,
) -> Json<Value> {
    Json(st.backend.set_effort(req))
}

async fn handle_set_think_lora_scale(
    State(st): State<Arc<ServerState>>,
    Json(req): Json<ThinkLoraScalePayload>,
) -> Json<Value> {
    Json(st.backend.set_think_lora_scale(req))
}

async fn handle_set_dflash_record(
    State(st): State<Arc<ServerState>>,
    Json(req): Json<DFlashRecordPayload>,
) -> Json<Value> {
    Json(st.backend.set_dflash_record(req))
}

async fn handle_chat_completions(
    State(st): State<Arc<ServerState>>,
    Json(req): Json<ChatCompletionRequest>,
) -> Response {
    let req_id = format!("chatcmpl-{}", &Uuid::new_v4().simple().to_string()[..12]);
    let model_name = req
        .model
        .clone()
        .unwrap_or_else(|| st.backend.model_id().to_string());
    let stream = req.stream.unwrap_or(false);
    let out_rx = match st.backend.submit_chat(req_id.clone(), req).await {
        Ok(rx) => rx,
        Err(err) => return error_response(err),
    };
    let created = unix_ts();
    if stream {
        chat_sse_response(req_id, model_name, created, out_rx)
    } else {
        chat_json_response(req_id, model_name, created, out_rx).await
    }
}

async fn continue_fork_batch(
    State(st): State<Arc<ServerState>>,
    headers: HeaderMap,
    Json(mut req): Json<ForkBatchRequest>,
) -> Response {
    let id = headers
        .get(PREFIX_HEADER)
        .and_then(|v| v.to_str().ok())
        .and_then(|s| s.parse().ok());
    let Some(mut prefix) = id.and_then(|key| st.prefixes.lock().ok()?.get(key)) else {
        return (StatusCode::CONFLICT, [(PREFIX_HEADER, "miss")]).into_response();
    };
    let unchanged = req.prefix_messages.is_empty();
    prefix.append(&mut req.prefix_messages);
    req.prefix_messages = prefix;
    let action = if unchanged {
        id.map(PrefixAction::Reuse)
    } else {
        Prefixes::prepare(&req.prefix_messages).map(PrefixAction::Save)
    };
    serve_fork(st, req, action).await
}

async fn handle_fork_batch(
    State(st): State<Arc<ServerState>>,
    headers: HeaderMap,
    Json(req): Json<ForkBatchRequest>,
) -> Response {
    let action = if headers.get(PREFIX_HEADER).is_some_and(|v| v == "save") {
        Prefixes::prepare(&req.prefix_messages).map(PrefixAction::Save)
    } else {
        None
    };
    serve_fork(st, req, action).await
}

enum PrefixAction {
    Reuse(Uuid),
    Save(Vec<RawChatMessage>),
}

async fn serve_fork(
    st: Arc<ServerState>,
    req: ForkBatchRequest,
    action: Option<PrefixAction>,
) -> Response {
    // Only publish a handle when it can be returned. Rejected batches must not evict valid ones.
    let mut result = run_fork(st.clone(), req).await;
    if !result.status().is_success() {
        return result;
    }
    let saved = match action {
        Some(PrefixAction::Reuse(id)) => Some(id),
        Some(PrefixAction::Save(messages)) => {
            st.prefixes.lock().ok().map(|mut p| p.insert(messages))
        }
        None => None,
    };
    if let Some(id) = saved {
        result
            .headers_mut()
            .insert(PREFIX_HEADER, id.to_string().parse().unwrap());
    }
    result
}

async fn run_fork(st: Arc<ServerState>, mut req: ForkBatchRequest) -> Response {
    let t_wall = std::time::Instant::now();
    if req.lanes.is_empty() {
        return error_response(BackendError::bad_request("fork_batch requires at least 1 lane"));
    }
    let max_slots = st.backend.max_slots();
    if req.lanes.len() > max_slots {
        return error_response(BackendError::bad_request(format!(
            "fork_batch requested {} lanes, max_slots is {}",
            req.lanes.len(),
            max_slots
        )));
    }

    // Prime and submit with the same effective default, including when the client omits it.
    if req.reasoning_effort.is_none() {
        req.reasoning_effort = st.backend.default_reasoning_effort().map(|e| e.as_str().to_owned());
    }

    // Validate expanded prefix and every lane BEFORE priming, dispatching siblings, or opening SSE.
    if let Err(err) = st.backend.validate_fork(&req).await {
        return error_response(err);
    }

    let want_stream = req.stream.unwrap_or(false);
    let batch_id = format!("forkbatch-{}", &Uuid::new_v4().simple().to_string()[..12]);
    let model_name = req
        .model
        .take()
        .unwrap_or_else(|| st.backend.model_id().to_string());

    if want_stream {
        let (sse_tx, sse_rx) = tokio_mpsc::unbounded_channel::<String>();
        let backend_bg = st.backend.clone();
        tokio::spawn(async move {
            let emit = |tx: &tokio_mpsc::UnboundedSender<String>, val: Value| -> bool {
                tx.send(val.to_string()).is_ok()
            };
            let mut prime_ms = 0.0f64;
            let mut prefix_tokens = 0usize;
            let mut prime_cached_tokens = 0usize;
            if let Some((effort, tools)) = req.shared_prefix() {
                let t_prime = std::time::Instant::now();
                let result = tokio::select! {
                    _ = sse_tx.closed() => return,
                    result = backend_bg.prime_fork(&batch_id, &req.prefix_messages, tools, effort) => result,
                };
                (prefix_tokens, prime_cached_tokens) = match result {
                    Ok(counts) => counts,
                    Err(err) => {
                        let _ = emit(&sse_tx, json!({ "type": "error", "message": err.message }));
                        return;
                    }
                };
                prime_ms = t_prime.elapsed().as_secs_f64() * 1000.0;
                if !emit(
                    &sse_tx,
                    json!({
                        "type": "prime",
                        "prefix_tokens": prefix_tokens,
                        "cached_tokens": prime_cached_tokens,
                        "prime_ms": prime_ms,
                    }),
                ) {
                    return;
                }
            }

            let mut lane_tasks = Vec::with_capacity(req.lanes.len());
            for (idx, lane) in std::mem::take(&mut req.lanes).into_iter().enumerate() {
                let submitted = tokio::select! {
                    _ = sse_tx.closed() => return,
                    result = backend_bg.submit_fork_lane(&batch_id, idx, &mut req, lane) => result,
                };
                let LaneHandle {
                    id: lane_id,
                    loop_passes: eff_lp,
                    adapter: lane_adapter,
                    max_tokens,
                    rx: mut lrx,
                    ..
                } = match submitted {
                    Ok(h) => h,
                    Err(err) => {
                        let _ = emit(&sse_tx, json!({ "type": "error", "message": err.message }));
                        return;
                    }
                };
                let tx_clone = sse_tx.clone();
                lane_tasks.push(tokio::spawn(async move {
                    let mut tokens = 0usize;
                    let mut last_emit_tokens = 0usize;
                    let mut last_phase = "prefill";
                    let mut first_tok_at: Option<std::time::Instant> = None;
                    let mut last_emit_at = std::time::Instant::now();
                    while let Some(ev) = tokio::select! {
                        _ = tx_clone.closed() => None,
                        event = lrx.recv() => event,
                    } {
                        match ev {
                            StreamEvent::ReasoningDelta(_, n) => {
                                if first_tok_at.is_none() {
                                    first_tok_at = Some(std::time::Instant::now());
                                }
                                tokens += n.max(1);
                                let phase_changed = last_phase != "thinking";
                                last_phase = "thinking";
                                if phase_changed
                                    || tokens.saturating_sub(last_emit_tokens) >= 6
                                    || last_emit_at.elapsed().as_millis() >= 150
                                {
                                    let dt = first_tok_at
                                        .map(|t| t.elapsed().as_secs_f64())
                                        .unwrap_or(0.0);
                                    let live_tps = if dt > 0.05 && tokens > 1 {
                                        (tokens - 1) as f64 / dt
                                    } else {
                                        0.0
                                    };
                                    last_emit_tokens = tokens;
                                    last_emit_at = std::time::Instant::now();
                                    let _ = tx_clone.send(
                                        json!({
                                            "type": "lane_progress",
                                            "id": lane_id,
                                            "phase": "thinking",
                                            "tokens": tokens,
                                            "max_tokens": max_tokens,
                                            "tps": live_tps,
                                        })
                                        .to_string(),
                                    );
                                }
                            }
                            StreamEvent::Delta(_, n) => {
                                if first_tok_at.is_none() {
                                    first_tok_at = Some(std::time::Instant::now());
                                }
                                tokens += n.max(1);
                                let phase_changed = last_phase != "generating";
                                last_phase = "generating";
                                if phase_changed
                                    || tokens.saturating_sub(last_emit_tokens) >= 6
                                    || last_emit_at.elapsed().as_millis() >= 150
                                {
                                    let dt = first_tok_at
                                        .map(|t| t.elapsed().as_secs_f64())
                                        .unwrap_or(0.0);
                                    let live_tps = if dt > 0.05 && tokens > 1 {
                                        (tokens - 1) as f64 / dt
                                    } else {
                                        0.0
                                    };
                                    last_emit_tokens = tokens;
                                    last_emit_at = std::time::Instant::now();
                                    let _ = tx_clone.send(
                                        json!({
                                            "type": "lane_progress",
                                            "id": lane_id,
                                            "phase": "generating",
                                            "tokens": tokens,
                                            "max_tokens": max_tokens,
                                            "tps": live_tps,
                                        })
                                        .to_string(),
                                    );
                                }
                            }
                            StreamEvent::Done {
                                finish_reason,
                                full_text,
                                reasoning_text,
                                tool_calls,
                                prompt_tokens,
                                cached_tokens,
                                completion_tokens,
                                reasoning_tokens,
                                prefill_ms,
                                decode_ms,
                                mean_accept,
                                state_vec,
                            } => {
                                let dec_toks = completion_tokens.saturating_sub(1);
                                let tps = if decode_ms > 0.0 {
                                    dec_toks as f64 / (decode_ms / 1000.0)
                                } else {
                                    0.0
                                };
                                let mut lane_done = json!({
                                    "type": "lane_done",
                                    "id": lane_id,
                                    "tokens": completion_tokens,
                                    "reasoning_tokens": reasoning_tokens,
                                    "max_tokens": max_tokens,
                                    "tps": tps,
                                    "finish_reason": finish_reason,
                                    "content": full_text,
                                    "adapter": lane_adapter,
                                    "loop_passes": eff_lp,
                                });
                                add_state_vec(&mut lane_done, state_vec.as_deref());
                                let _ = tx_clone.send(lane_done.to_string());
                                let mut lane_obj = json!({
                                    "index": idx,
                                    "id": lane_id,
                                    "loop_passes": eff_lp,
                                    "adapter": lane_adapter,
                                    "finish_reason": finish_reason,
                                    "content": full_text,
                                    "reasoning_content": reasoning_text,
                                    "reasoning_tokens": reasoning_tokens,
                                    "prompt_tokens": prompt_tokens,
                                    "cached_tokens": cached_tokens,
                                    "completion_tokens": completion_tokens,
                                    "prefill_ms": prefill_ms,
                                    "decode_ms": decode_ms,
                                    "tokens_per_second": tps,
                                    "mean_accept": mean_accept,
                                });
                                if let Some(tcs) = tool_calls {
                                    lane_obj["tool_calls"] = json!(tcs);
                                }
                                add_state_vec(&mut lane_obj, state_vec.as_deref());
                                return (completion_tokens, lane_obj);
                            }
                            StreamEvent::Error(msg) => {
                                let _ = tx_clone.send(
                                    json!({
                                        "type": "lane_error",
                                        "id": lane_id,
                                        "error": msg,
                                    })
                                    .to_string(),
                                );
                                return (
                                    0usize,
                                    json!({
                                        "index": idx,
                                        "id": lane_id,
                                        "loop_passes": eff_lp,
                                        "adapter": lane_adapter,
                                        "finish_reason": "error",
                                        "error": msg,
                                        "content": "",
                                    }),
                                );
                            }
                            _ => {}
                        }
                    }
                    (
                        0usize,
                        json!({
                            "index": idx,
                            "id": lane_id,
                            "loop_passes": eff_lp,
                            "adapter": lane_adapter,
                            "finish_reason": "cancelled",
                            "error": "cancelled",
                            "content": "",
                        }),
                    )
                }));
            }

            let joined = futures_util::future::join_all(lane_tasks).await;
            let mut total_completion_tokens = 0usize;
            let mut lane_vals = Vec::with_capacity(joined.len());
            for item in joined {
                if let Ok((c, v)) = item {
                    total_completion_tokens += c;
                    lane_vals.push(v);
                }
            }
            let wall_ms = t_wall.elapsed().as_secs_f64() * 1000.0;
            let payload = fork_batch_done_payload(
                &batch_id,
                &model_name,
                prefix_tokens,
                prime_ms,
                prime_cached_tokens,
                wall_ms,
                total_completion_tokens,
                lane_vals,
            );
            let _ = emit(&sse_tx, json!({ "type": "done", "response": payload }));
        });

        let stream =
            UnboundedReceiverStream::new(sse_rx).map(|s| Ok::<Event, Infallible>(Event::default().data(s)));
        return Sse::new(stream)
            .keep_alive(KeepAlive::default())
            .into_response();
    }

    let mut prime_ms = 0.0f64;
    let mut prefix_tokens = 0usize;
    let mut prime_cached_tokens = 0usize;
    if let Some((effort, tools)) = req.shared_prefix() {
        let t_prime = std::time::Instant::now();
        (prefix_tokens, prime_cached_tokens) = match st
            .backend
            .prime_fork(&batch_id, &req.prefix_messages, tools, effort)
            .await
        {
            Ok(counts) => counts,
            Err(err) => return error_response(err),
        };
        prime_ms = t_prime.elapsed().as_secs_f64() * 1000.0;
    }

    let mut handles = Vec::with_capacity(req.lanes.len());
    for (idx, lane) in std::mem::take(&mut req.lanes).into_iter().enumerate() {
        match st.backend.submit_fork_lane(&batch_id, idx, &mut req, lane).await {
            Ok(handle) => handles.push(handle),
            Err(err) => return error_response(err),
        }
    }

    let lane_futs = handles.into_iter().map(|mut h| async move {
        while let Some(ev) = h.rx.recv().await {
            match ev {
                StreamEvent::Done {
                    finish_reason,
                    full_text,
                    reasoning_text,
                    tool_calls,
                    prompt_tokens,
                    cached_tokens,
                    completion_tokens,
                    reasoning_tokens,
                    prefill_ms,
                    decode_ms,
                    mean_accept,
                    state_vec,
                } => {
                    let dec_toks = completion_tokens.saturating_sub(1);
                    let tps = if decode_ms > 0.0 {
                        dec_toks as f64 / (decode_ms / 1000.0)
                    } else {
                        0.0
                    };
                    let mut lane_obj = json!({
                        "index": h.idx,
                        "id": h.id,
                        "loop_passes": h.loop_passes,
                        "adapter": h.adapter,
                        "finish_reason": finish_reason,
                        "content": full_text,
                        "reasoning_content": reasoning_text,
                        "reasoning_tokens": reasoning_tokens,
                        "prompt_tokens": prompt_tokens,
                        "cached_tokens": cached_tokens,
                        "completion_tokens": completion_tokens,
                        "prefill_ms": prefill_ms,
                        "decode_ms": decode_ms,
                        "tokens_per_second": tps,
                        "mean_accept": mean_accept,
                    });
                    if let Some(tcs) = tool_calls {
                        lane_obj["tool_calls"] = json!(tcs);
                    }
                    add_state_vec(&mut lane_obj, state_vec.as_deref());
                    return (completion_tokens, lane_obj);
                }
                StreamEvent::Error(msg) => {
                    return (
                        0usize,
                        json!({
                            "index": h.idx,
                            "id": h.id,
                            "loop_passes": h.loop_passes,
                            "adapter": h.adapter,
                            "finish_reason": "error",
                            "error": msg,
                            "content": "",
                        }),
                    );
                }
                _ => {}
            }
        }
        (
            0usize,
            json!({
                "index": h.idx,
                "id": h.id,
                "loop_passes": h.loop_passes,
                "adapter": h.adapter,
                "finish_reason": "error",
                "error": "lane ended unexpectedly",
                "content": "",
            }),
        )
    });

    let results = futures_util::future::join_all(lane_futs).await;
    let total_completion_tokens: usize = results.iter().map(|(c, _)| *c).sum();
    let lane_vals: Vec<Value> = results.into_iter().map(|(_, v)| v).collect();
    let wall_ms = t_wall.elapsed().as_secs_f64() * 1000.0;

    Json(fork_batch_done_payload(
        &batch_id,
        &model_name,
        prefix_tokens,
        prime_ms,
        prime_cached_tokens,
        wall_ms,
        total_completion_tokens,
        lane_vals,
    ))
    .into_response()
}
