//! End-to-end HTTP + SSE conformance suite for `para-core` using a pure non-Metal mock backend.
//!
//! Verifies discovery, config routes, OpenAI JSON + SSE tool-call deltas, `/v1/fork_batch`
//! (underscore), `/v1/fork_batch/continue` opaque `x-q4-prefix` handles, stream cancellation
//! propagation, and secret-free error/metrics responses.

use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};
use std::sync::{Arc, Mutex};
use std::time::Duration;

use para_core::{
    build_router, BackendError, BoxFuture, ChatCompletionRequest, ForkBatchRequest, ForkLaneSpec,
    LaneHandle, ParaBackend, RawChatMessage, ReasoningEffort, StreamEvent, PREFIX_HEADER,
};
use serde_json::{json, Value};
use tokio::io::{AsyncReadExt, AsyncWriteExt};
use tokio::net::TcpStream;
use tokio::sync::mpsc as tokio_mpsc;

struct MockBackend {
    prime_calls: AtomicUsize,
    chat_cancelled: Arc<AtomicBool>,
    fork_cancelled: Arc<AtomicBool>,
    last_prefix_len: Mutex<usize>,
}

impl Default for MockBackend {
    fn default() -> Self {
        Self {
            prime_calls: AtomicUsize::new(0),
            chat_cancelled: Arc::new(AtomicBool::new(false)),
            fork_cancelled: Arc::new(AtomicBool::new(false)),
            last_prefix_len: Mutex::new(0),
        }
    }
}

impl ParaBackend for MockBackend {
    fn model_id(&self) -> &str {
        "mock-nano-95b"
    }

    fn max_slots(&self) -> usize {
        4
    }

    fn default_max_tokens(&self) -> usize {
        2048
    }

    fn health(&self) -> Value {
        json!({
            "status": "ok",
            "engine": "para-core-mock",
            "model": self.model_id(),
            "fork_batch": true,
            "slots": self.max_slots(),
        })
    }

    fn models(&self) -> Value {
        json!({
            "object": "list",
            "data": [{ "id": self.model_id(), "object": "model", "owned_by": "para-core-mock" }],
        })
    }

    fn metrics(&self) -> Value {
        json!({
            "engine": "para-core-mock",
            "model": self.model_id(),
            "prime_calls": self.prime_calls.load(Ordering::Relaxed),
        })
    }

    fn kv_cache(&self) -> Value {
        json!({ "apc_hit_pct": 95.0, "max_slots": self.max_slots() })
    }

    fn adapters(&self) -> Value {
        json!({ "count": 0, "adapters": [] })
    }

    fn submit_chat(
        &self,
        _req_id: String,
        req: ChatCompletionRequest,
    ) -> BoxFuture<'_, Result<tokio_mpsc::UnboundedReceiver<StreamEvent>, BackendError>> {
        let cancel_flag = self.chat_cancelled.clone();
        Box::pin(async move {
            let prompt = req
                .messages
                .last()
                .and_then(|m| m.content.as_ref())
                .and_then(|v| v.as_str())
                .unwrap_or("");
            if prompt.contains("FAIL_NOW") {
                return Err(BackendError::bad_request("invalid prompt requested"));
            }
            let (tx, rx) = tokio_mpsc::unbounded_channel();
            if prompt.contains("HOLD_STREAM") {
                tokio::spawn(async move {
                    let _ = tx.send(StreamEvent::Delta("start".into(), 1));
                    tx.closed().await;
                    cancel_flag.store(true, Ordering::SeqCst);
                });
                return Ok(rx);
            }
            tokio::spawn(async move {
                let _ = tx.send(StreamEvent::ReasoningDelta("thinking...".into(), 2));
                let _ = tx.send(StreamEvent::ToolProgress);
                let _ = tx.send(StreamEvent::ToolCallDelta(json!({
                    "index": 0,
                    "id": "call_1",
                    "type": "function",
                    "function": { "name": "read_file", "arguments": "{\"path\":\"a.rs\"}" }
                })));
                let _ = tx.send(StreamEvent::Delta("done".into(), 1));
                let _ = tx.send(StreamEvent::Done {
                    finish_reason: "tool_calls".into(),
                    full_text: "done".into(),
                    reasoning_text: "thinking...".into(),
                    tool_calls: Some(vec![json!({
                        "index": 0,
                        "id": "call_1",
                        "type": "function",
                        "function": { "name": "read_file", "arguments": "{\"path\":\"a.rs\"}" }
                    })]),
                    prompt_tokens: 120,
                    cached_tokens: 80,
                    completion_tokens: 16,
                    reasoning_tokens: 8,
                    prefill_ms: 4.0,
                    decode_ms: 150.0,
                    mean_accept: 3.5,
                    state_vec: None,
                });
            });
            Ok(rx)
        })
    }

    fn prime_fork<'a>(
        &'a self,
        _batch_id: &'a str,
        messages: &'a [RawChatMessage],
        _tools: Option<&'a [Value]>,
        _effort: ReasoningEffort,
    ) -> BoxFuture<'a, Result<(usize, usize), BackendError>> {
        self.prime_calls.fetch_add(1, Ordering::Relaxed);
        if let Ok(mut g) = self.last_prefix_len.lock() {
            *g = messages.len();
        }
        Box::pin(async { Ok((256, 128)) })
    }

    fn submit_fork_lane<'a>(
        &'a self,
        _batch_id: &'a str,
        idx: usize,
        req: &'a mut ForkBatchRequest,
        lane: ForkLaneSpec,
    ) -> BoxFuture<'a, Result<LaneHandle, BackendError>> {
        Box::pin(async move {
            let id = lane.id.unwrap_or_else(|| format!("lane-{idx}"));
            let hold = lane
                .prompt
                .as_deref()
                .is_some_and(|p| p.contains("HOLD_FORK"));
            let prefix_len = req.prefix_messages.len();
            let (tx, rx) = tokio_mpsc::unbounded_channel();
            let cancel_flag = self.fork_cancelled.clone();
            if hold {
                tokio::spawn(async move {
                    let _ = tx.send(StreamEvent::Delta("working".into(), 6));
                    tx.closed().await;
                    cancel_flag.store(true, Ordering::SeqCst);
                });
            } else {
                let reply = format!("lane={id} prefix_msgs={prefix_len}");
                tokio::spawn(async move {
                    let _ = tx.send(StreamEvent::ReasoningDelta("step".into(), 6));
                    let _ = tx.send(StreamEvent::Delta(reply.clone(), 6));
                    let _ = tx.send(StreamEvent::Done {
                        finish_reason: "stop".into(),
                        full_text: reply,
                        reasoning_text: "step".into(),
                        tool_calls: None,
                        prompt_tokens: 260,
                        cached_tokens: 256,
                        completion_tokens: 12,
                        reasoning_tokens: 6,
                        prefill_ms: 2.0,
                        decode_ms: 100.0,
                        mean_accept: 4.0,
                        state_vec: None,
                    });
                });
            }
            Ok(LaneHandle {
                idx,
                id,
                loop_passes: lane.loop_passes.unwrap_or(1),
                adapter: lane.adapter,
                max_tokens: lane.max_tokens.unwrap_or(self.default_max_tokens()),
                rx,
            })
        })
    }
}

async fn spawn_test_server(backend: Arc<MockBackend>) -> std::net::SocketAddr {
    let app = build_router(backend);
    let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
    let addr = listener.local_addr().unwrap();
    tokio::spawn(async move {
        let _ = axum::serve(listener, app).await;
    });
    addr
}

async fn http_raw(
    addr: std::net::SocketAddr,
    method: &str,
    path: &str,
    extra_headers: &[(&str, &str)],
    body: Option<&str>,
) -> (u16, Vec<(String, String)>, String) {
    let mut stream = TcpStream::connect(addr).await.unwrap();
    let body_bytes = body.unwrap_or("").as_bytes();
    let mut req = format!("{method} {path} HTTP/1.1\r\nHost: 127.0.0.1\r\nConnection: close\r\n");
    if body.is_some() {
        req.push_str("Content-Type: application/json\r\n");
        req.push_str(&format!("Content-Length: {}\r\n", body_bytes.len()));
    }
    for (k, v) in extra_headers {
        req.push_str(&format!("{k}: {v}\r\n"));
    }
    req.push_str("\r\n");
    stream.write_all(req.as_bytes()).await.unwrap();
    if !body_bytes.is_empty() {
        stream.write_all(body_bytes).await.unwrap();
    }
    let mut raw = Vec::new();
    stream.read_to_end(&mut raw).await.unwrap();
    let text = String::from_utf8_lossy(&raw).to_string();
    let (head, body_out) = text.split_once("\r\n\r\n").unwrap_or((&text, ""));
    let mut lines = head.lines();
    let status_line = lines.next().unwrap_or("");
    let status: u16 = status_line
        .split_whitespace()
        .nth(1)
        .and_then(|s| s.parse().ok())
        .unwrap_or(0);
    let mut headers = Vec::new();
    for line in lines {
        if let Some((k, v)) = line.split_once(':') {
            headers.push((k.trim().to_ascii_lowercase(), v.trim().to_string()));
        }
    }
    let decoded = if headers
        .iter()
        .any(|(k, v)| k == "transfer-encoding" && v.to_ascii_lowercase().contains("chunked"))
    {
        decode_chunked(body_out)
    } else {
        body_out.to_string()
    };
    (status, headers, decoded)
}

fn decode_chunked(raw: &str) -> String {
    let mut out = String::new();
    let mut rest = raw;
    loop {
        let Some((len_hex, after)) = rest.split_once("\r\n") else {
            break;
        };
        let Ok(len) = usize::from_str_radix(len_hex.trim(), 16) else {
            break;
        };
        if len == 0 {
            break;
        }
        if after.len() < len {
            out.push_str(after);
            break;
        }
        out.push_str(&after[..len]);
        rest = after[len..].strip_prefix("\r\n").unwrap_or(&after[len..]);
    }
    out
}

#[tokio::test]
async fn conformance_discovery_and_chat_tool_deltas() {
    let backend = Arc::new(MockBackend::default());
    let addr = spawn_test_server(backend).await;

    let (st, _, health_body) = http_raw(addr, "GET", "/health", &[], None).await;
    assert_eq!(st, 200);
    let health: Value = serde_json::from_str(&health_body).unwrap();
    assert_eq!(health["status"], "ok");
    assert_eq!(health["fork_batch"], true);

    let (st, _, models_body) = http_raw(addr, "GET", "/v1/models", &[], None).await;
    assert_eq!(st, 200);
    let models: Value = serde_json::from_str(&models_body).unwrap();
    assert_eq!(models["data"][0]["id"], "mock-nano-95b");

    let (st, _, eff_body) = http_raw(
        addr,
        "POST",
        "/config/effort",
        &[],
        Some(r#"{"effort":"high"}"#),
    )
    .await;
    assert_eq!(st, 200);
    assert_eq!(serde_json::from_str::<Value>(&eff_body).unwrap()["reasoning_effort"], "high");

    // Non-streaming chat completion
    let chat_req = json!({
        "messages": [{"role": "user", "content": "read a.rs"}],
        "stream": false
    })
    .to_string();
    let (st, _, body) = http_raw(addr, "POST", "/v1/chat/completions", &[], Some(&chat_req)).await;
    assert_eq!(st, 200);
    let v: Value = serde_json::from_str(&body).unwrap();
    assert_eq!(v["choices"][0]["finish_reason"], "tool_calls");
    assert_eq!(v["choices"][0]["message"]["tool_calls"][0]["function"]["name"], "read_file");
    assert_eq!(v["usage"]["prompt_tokens"], 120);
    assert_eq!(v["usage"]["prompt_tokens_details"]["cached_tokens"], 80);

    // Streaming SSE chat completion with reasoning delta, tool call head+args deltas, keep-alive comment, and [DONE]
    let sse_req = json!({
        "messages": [{"role": "user", "content": "read a.rs"}],
        "stream": true
    })
    .to_string();
    let (st, _, sse_body) = http_raw(addr, "POST", "/v1/chat/completions", &[], Some(&sse_req)).await;
    assert_eq!(st, 200);
    assert!(sse_body.contains("reasoning_content"));
    assert!(sse_body.contains(": tool"));
    assert!(sse_body.contains(r#""name":"read_file""#));
    assert!(sse_body.contains(r#"\"path\":\"a.rs\""#));
    assert!(sse_body.contains("data: [DONE]"));
}

#[tokio::test]
async fn conformance_fork_batch_continue_and_cancellation() {
    let backend = Arc::new(MockBackend::default());
    let addr = spawn_test_server(backend.clone()).await;

    // 1. /v1/fork_batch (underscore!) with x-q4-prefix: save + shared prefix priming + streaming SSE
    let big_prefix = "shared-context-".repeat(40); // >= 512 bytes
    let fork_req = json!({
        "prefix_messages": [{"role": "user", "content": big_prefix}],
        "reasoning_effort": "low",
        "stream": true,
        "lanes": [
            {"id": "lane-a", "prompt": "try A"},
            {"id": "lane-b", "prompt": "try B"}
        ]
    })
    .to_string();
    let (st, headers, body) = http_raw(
        addr,
        "POST",
        "/v1/fork_batch",
        &[(PREFIX_HEADER, "save")],
        Some(&fork_req),
    )
    .await;
    assert_eq!(st, 200);
    let prefix_id = headers
        .iter()
        .find(|(k, _)| k == PREFIX_HEADER)
        .map(|(_, v)| v.clone())
        .expect("expected x-q4-prefix handle header");
    assert_eq!(backend.prime_calls.load(Ordering::Relaxed), 1);
    assert!(body.contains(r#""type":"prime""#));
    assert!(body.contains(r#""type":"lane_done""#));
    assert!(body.contains(r#""type":"done""#));

    // 2. /v1/fork_batch/continue reuses the saved handle without resending prefix_messages
    let cont_req = json!({
        "prefix_messages": [{"role": "assistant", "content": "wave 1 note"}],
        "stream": false,
        "lanes": [
            {"id": "wave2-a", "prompt": "retry A"},
            {"id": "wave2-b", "prompt": "retry B"}
        ]
    })
    .to_string();
    let (st, cont_headers, cont_body) = http_raw(
        addr,
        "POST",
        "/v1/fork_batch/continue",
        &[(PREFIX_HEADER, &prefix_id)],
        Some(&cont_req),
    )
    .await;
    assert_eq!(st, 200);
    assert!(cont_headers.iter().any(|(k, _)| k == PREFIX_HEADER));
    let cont_json: Value = serde_json::from_str(&cont_body).unwrap();
    assert_eq!(cont_json["object"], "fork.batch");
    assert_eq!(cont_json["lanes"].as_array().unwrap().len(), 2);
    assert!(cont_json["lanes"][0]["content"]
        .as_str()
        .unwrap()
        .contains("prefix_msgs=2"));

    // 3. Unknown prefix handle returns 409 Conflict with x-q4-prefix: miss
    let (st, miss_headers, _) = http_raw(
        addr,
        "POST",
        "/v1/fork_batch/continue",
        &[(PREFIX_HEADER, "00000000-0000-0000-0000-000000000000")],
        Some(&cont_req),
    )
    .await;
    assert_eq!(st, 409);
    assert!(miss_headers
        .iter()
        .any(|(k, v)| k == PREFIX_HEADER && v == "miss"));

    // 4. Client disconnect on streaming /v1/chat/completions cancels backend stream promptly
    {
        let mut s = TcpStream::connect(addr).await.unwrap();
        let hold_req = json!({
            "messages": [{"role": "user", "content": "HOLD_STREAM"}],
            "stream": true
        })
        .to_string();
        let raw = format!(
            "POST /v1/chat/completions HTTP/1.1\r\nHost: 127.0.0.1\r\nContent-Type: application/json\r\nContent-Length: {}\r\n\r\n{}",
            hold_req.len(),
            hold_req
        );
        s.write_all(raw.as_bytes()).await.unwrap();
        let mut buf = [0u8; 512];
        let _ = tokio::time::timeout(Duration::from_secs(2), s.read(&mut buf)).await;
        drop(s);
    }
    let mut chat_canceled = false;
    for _ in 0..40 {
        if backend.chat_cancelled.load(Ordering::SeqCst) {
            chat_canceled = true;
            break;
        }
        tokio::time::sleep(Duration::from_millis(25)).await;
    }
    assert!(chat_canceled, "dropping chat SSE stream must cancel backend");

    // 5. Client disconnect on streaming /v1/fork_batch cancels active lanes promptly
    {
        let mut s = TcpStream::connect(addr).await.unwrap();
        let hold_fork = json!({
            "stream": true,
            "lanes": [{"id": "hold-1", "prompt": "HOLD_FORK"}]
        })
        .to_string();
        let raw = format!(
            "POST /v1/fork_batch HTTP/1.1\r\nHost: 127.0.0.1\r\nContent-Type: application/json\r\nContent-Length: {}\r\n\r\n{}",
            hold_fork.len(),
            hold_fork
        );
        s.write_all(raw.as_bytes()).await.unwrap();
        let mut buf = [0u8; 512];
        let _ = tokio::time::timeout(Duration::from_secs(2), s.read(&mut buf)).await;
        drop(s);
    }
    let mut fork_canceled = false;
    for _ in 0..40 {
        if backend.fork_cancelled.load(Ordering::SeqCst) {
            fork_canceled = true;
            break;
        }
        tokio::time::sleep(Duration::from_millis(25)).await;
    }
    assert!(fork_canceled, "dropping fork_batch SSE stream must cancel lanes");
}

#[tokio::test]
async fn conformance_no_secret_leak_in_errors_or_metrics() {
    let backend = Arc::new(MockBackend::default());
    let addr = spawn_test_server(backend).await;
    let bearer = "sk-para-top-secret-bearer-9999";
    let api_key = "x-para-secret-key-8888";
    let auth_headers = [
        ("Authorization", format!("Bearer {bearer}")),
        ("x-api-key", api_key.to_string()),
    ];
    let hdr_refs: Vec<(&str, &str)> = auth_headers.iter().map(|(k, v)| (*k, v.as_str())).collect();

    for (method, path, body) in [
        ("GET", "/health", None),
        ("GET", "/metrics", None),
        ("POST", "/v1/chat/completions", Some(r#"{"messages":[{"role":"user","content":"FAIL_NOW"}]}"#)),
        ("POST", "/v1/fork_batch", Some(r#"{"lanes":[]}"#)),
        ("POST", "/v1/fork_batch/continue", Some(r#"{"lanes":[{"prompt":"x"}]}"#)),
    ] {
        let (_, headers, resp_body) = http_raw(addr, method, path, &hdr_refs, body).await;
        assert!(!resp_body.contains(bearer), "bearer leaked on {method} {path}");
        assert!(!resp_body.contains(api_key), "api key leaked on {method} {path}");
        for (_, v) in headers {
            assert!(!v.contains(bearer), "bearer leaked in header on {method} {path}");
            assert!(!v.contains(api_key), "api key leaked in header on {method} {path}");
        }
    }
}
