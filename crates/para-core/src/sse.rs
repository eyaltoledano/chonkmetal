//! OpenAI + Paracode HTTP JSON and Server-Sent Events (SSE) response builders.

use std::convert::Infallible;

use axum::http::StatusCode;
use axum::response::sse::{Event, KeepAlive, Sse};
use axum::response::{IntoResponse, Response};
use axum::Json;
use futures_util::StreamExt;
use serde_json::{json, Value};
use tokio::sync::mpsc as tokio_mpsc;
use tokio_stream::wrappers::UnboundedReceiverStream;

use crate::protocol::{unix_ts, StreamEvent};

// Chat and fork builders construct their own JSON objects for the wire.
pub(crate) fn add_state_vec(payload: &mut Value, state_vec: Option<&[f32]>) {
    if let Some(v) = state_vec {
        payload["state_vec"] = json!(v);
    }
}

pub fn chat_sse_response(
    req_id: String,
    model_name: String,
    created: u64,
    out_rx: tokio_mpsc::UnboundedReceiver<StreamEvent>,
) -> Response {
    let sse_stream = UnboundedReceiverStream::new(out_rx).flat_map(move |ev| {
        let mut frames: Vec<Result<Event, Infallible>> = Vec::new();
        match ev {
            StreamEvent::ReasoningDelta(reasoning, n_toks) => {
                let chunk = json!({
                    "id": req_id,
                    "object": "chat.completion.chunk",
                    "created": created,
                    "model": model_name,
                    "x_batch_tokens": n_toks,
                    "choices": [{
                        "index": 0,
                        "delta": { "role": "assistant", "reasoning_content": reasoning },
                        "finish_reason": Value::Null,
                    }]
                });
                frames.push(Ok(Event::default().data(chunk.to_string())));
            }
            StreamEvent::Delta(content, n_toks) => {
                let chunk = json!({
                    "id": req_id,
                    "object": "chat.completion.chunk",
                    "created": created,
                    "model": model_name,
                    "x_batch_tokens": n_toks,
                    "choices": [{
                        "index": 0,
                        "delta": { "role": "assistant", "content": content },
                        "finish_reason": Value::Null,
                    }]
                });
                frames.push(Ok(Event::default().data(chunk.to_string())));
            }
            StreamEvent::ToolCallDelta(tc) => {
                let idx = tc.get("index").and_then(|v| v.as_u64()).unwrap_or(0);
                let id = tc.get("id").and_then(|v| v.as_str()).unwrap_or("call_0");
                let name = tc.pointer("/function/name").and_then(|v| v.as_str()).unwrap_or("");
                let args = tc.pointer("/function/arguments").and_then(|v| v.as_str()).unwrap_or("{}");
                let head_chunk = json!({
                    "id": req_id,
                    "object": "chat.completion.chunk",
                    "created": created,
                    "model": model_name,
                    "choices": [{
                        "index": 0,
                        "delta": {
                            "role": "assistant",
                            "tool_calls": [{
                                "index": idx,
                                "id": id,
                                "type": "function",
                                "function": { "name": name, "arguments": "" }
                            }]
                        },
                        "finish_reason": Value::Null,
                    }]
                });
                let args_chunk = json!({
                    "id": req_id,
                    "object": "chat.completion.chunk",
                    "created": created,
                    "model": model_name,
                    "choices": [{
                        "index": 0,
                        "delta": {
                            "tool_calls": [{
                                "index": idx,
                                "function": { "arguments": args }
                            }]
                        },
                        "finish_reason": Value::Null,
                    }]
                });
                frames.push(Ok(Event::default().data(head_chunk.to_string())));
                frames.push(Ok(Event::default().data(args_chunk.to_string())));
            }
            StreamEvent::ToolProgress => {
                frames.push(Ok(Event::default().comment("tool")));
            }
            StreamEvent::Done {
                finish_reason,
                tool_calls,
                prompt_tokens,
                cached_tokens,
                completion_tokens,
                reasoning_tokens,
                prefill_ms,
                decode_ms,
                mean_accept,
                state_vec,
                ..
            } => {
                if let Some(tcs) = tool_calls {
                    let tc_chunk = json!({
                        "id": req_id,
                        "object": "chat.completion.chunk",
                        "created": created,
                        "model": model_name,
                        "choices": [{
                            "index": 0,
                            "delta": { "role": "assistant", "tool_calls": tcs },
                            "finish_reason": Value::Null,
                        }]
                    });
                    frames.push(Ok(Event::default().data(tc_chunk.to_string())));
                }
                let dec_toks = completion_tokens.saturating_sub(1);
                let tps = if decode_ms > 0.0 {
                    dec_toks as f64 / (decode_ms / 1000.0)
                } else {
                    0.0
                };
                let mut end_chunk = json!({
                    "id": req_id,
                    "object": "chat.completion.chunk",
                    "created": created,
                    "model": model_name,
                    "choices": [{
                        "index": 0,
                        "delta": {},
                        "finish_reason": finish_reason,
                    }],
                    "usage": {
                        "prompt_tokens": prompt_tokens,
                        "completion_tokens": completion_tokens,
                        "total_tokens": prompt_tokens + completion_tokens,
                        "completion_tokens_details": { "reasoning_tokens": reasoning_tokens },
                        "prompt_tokens_details": { "cached_tokens": cached_tokens }
                    },
                    "timings": {
                        "prefill_ms": prefill_ms,
                        "decode_ms": decode_ms,
                        "tokens_per_second": tps,
                        "mean_accept": mean_accept,
                        "cached_tokens": cached_tokens,
                    }
                });
                add_state_vec(&mut end_chunk, state_vec.as_deref());
                frames.push(Ok(Event::default().data(end_chunk.to_string())));
                frames.push(Ok(Event::default().data("[DONE]")));
            }
            StreamEvent::Error(msg) => {
                let err_chunk = json!({ "error": { "message": msg } });
                frames.push(Ok(Event::default().data(err_chunk.to_string())));
                frames.push(Ok(Event::default().data("[DONE]")));
            }
        }
        futures_util::stream::iter(frames)
    });
    Sse::new(sse_stream)
        .keep_alive(KeepAlive::default())
        .into_response()
}

pub async fn chat_json_response(
    req_id: String,
    model_name: String,
    created: u64,
    mut out_rx: tokio_mpsc::UnboundedReceiver<StreamEvent>,
) -> Response {
    while let Some(ev) = out_rx.recv().await {
        match ev {
            StreamEvent::ReasoningDelta(_, _)
            | StreamEvent::Delta(_, _)
            | StreamEvent::ToolCallDelta(_)
            | StreamEvent::ToolProgress => {}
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
                let mut msg = json!({
                    "role": "assistant",
                    "content": if full_text.is_empty() && tool_calls.is_some() { Value::Null } else { Value::String(full_text) },
                });
                if !reasoning_text.is_empty() {
                    msg["reasoning_content"] = Value::String(reasoning_text);
                }
                if let Some(tcs) = tool_calls {
                    msg["tool_calls"] = Value::Array(tcs);
                }
                let mut response = json!({
                    "id": req_id,
                    "object": "chat.completion",
                    "created": created,
                    "model": model_name,
                    "choices": [{
                        "index": 0,
                        "message": msg,
                        "finish_reason": finish_reason,
                    }],
                    "usage": {
                        "prompt_tokens": prompt_tokens,
                        "completion_tokens": completion_tokens,
                        "total_tokens": prompt_tokens + completion_tokens,
                        "completion_tokens_details": { "reasoning_tokens": reasoning_tokens },
                        "prompt_tokens_details": { "cached_tokens": cached_tokens }
                    },
                    "timings": {
                        "prefill_ms": prefill_ms,
                        "decode_ms": decode_ms,
                        "tokens_per_second": tps,
                        "mean_accept": mean_accept,
                        "cached_tokens": cached_tokens,
                    }
                });
                add_state_vec(&mut response, state_vec.as_deref());
                return Json(response).into_response();
            }
            StreamEvent::Error(msg) => {
                return (
                    StatusCode::INTERNAL_SERVER_ERROR,
                    Json(json!({"error": {"message": msg}})),
                )
                    .into_response();
            }
        }
    }
    (
        StatusCode::INTERNAL_SERVER_ERROR,
        Json(json!({"error": {"message": "generation ended unexpectedly"}})),
    )
        .into_response()
}

pub fn fork_batch_done_payload(
    batch_id: &str,
    model_name: &str,
    prefix_tokens: usize,
    prime_ms: f64,
    prime_cached_tokens: usize,
    wall_ms: f64,
    total_completion_tokens: usize,
    lane_vals: Vec<Value>,
) -> Value {
    let decode_wall_s = ((wall_ms - prime_ms).max(1.0)) / 1000.0;
    let aggregate_tps = total_completion_tokens as f64 / decode_wall_s;
    json!({
        "id": batch_id,
        "object": "fork.batch",
        "created": unix_ts(),
        "model": model_name,
        "prefix_tokens": prefix_tokens,
        "prime_ms": prime_ms,
        "prime_cached_tokens": prime_cached_tokens,
        "wall_ms": wall_ms,
        "total_completion_tokens": total_completion_tokens,
        "aggregate_tps": aggregate_tps,
        "lanes": lane_vals,
    })
}
