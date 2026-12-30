//! Comprehensive 100% CPU-only integration & conformance test suite for `chonkmetal`.
//!
//! ZERO Metal/GPU calls, ZERO weight loading into GPU memory, ZERO TCP port bindings
//! (HTTP conformance runs directly via `tower::ServiceExt::oneshot`).

use std::collections::BTreeMap;
use std::sync::Arc;

use axum::body::Body;
use axum::http::{header, Method, Request, StatusCode};
use http_body_util::BodyExt;
use para_core::{AdapterSummary, ReasoningEffort, SuffixDrafter};
use serde_json::{json, Value};
use tower::ServiceExt;

use chonkmetal::config::{NemoChonkConfig, RenormStrategy, RouterBiasSpace};
use chonkmetal::lora::{AdapterCatalog, MAX_BLEND_SLOTS};
use chonkmetal::model::{
    mtp_depth_for_concurrency, route_latent_moe_cpu, squared_relu_tanh_clamp,
    wide_residual_read_rmsnorm, wide_residual_weights_from_logits, wide_residual_write_mix,
};
use chonkmetal::safetensors::{encode_safetensors_bytes, DType, SafetensorsIndex};
use chonkmetal::scheduler::{ScheduledRequest, SchedulerHandle, PREFILL_CHUNK};
use chonkmetal::server::{build_chonk_router, redact_secret, ChonkBackend};
use chonkmetal::speculate::{MAX_SUFFIX_DRAFT, MAX_TREE_NODES, MAX_VERIFY_T};
use chonkmetal::tekken::TekkenTokenizer;
use chonkmetal::weights::{
    dequant_affine_q4_g64, dequant_affine_q6_g64, dequant_affine_q8_g64, dequant_mxfp4_block,
    inspect_checkpoint_cpu, pack_affine_q4_g64, pack_affine_q6_g64, pack_affine_q8_g64,
    pack_mxfp4_nibbles, ue8m0_to_f32, E2M1_LUT,
};

fn mock_catalog() -> AdapterCatalog {
    let mk = |id: usize, name: &str, scale: f32| AdapterSummary {
        sha256: format!("sha_{name}_{id}"),
        id,
        name: name.to_string(),
        path: format!("/mock/{name}.safetensors"),
        rank: 16,
        scale: 1.0,
        active_modules: 112,
        size_mb: 18.4,
        description: Some(format!("Para Instinct {name}")),
        eval_score: Some(0.94),
        generation: Some(2),
        gain_pp: Some(5.5),
        gate_size: Some(30),
        gate_metric: Some("pass@1".into()),
        think_lora_scale: Some(scale),
        answer_lora_scale: Some(1.0),
        objective: Some("coding".into()),
    };
    AdapterCatalog::from_summaries(
        None,
        vec![
            mk(0, "surgical-editor", 0.0),
            mk(1, "edit-rust", 0.5),
            mk(2, "review-arch", 1.0),
            mk(3, "harness-fix", 0.25),
        ],
    )
}

fn build_mock_app(
    api_key: Option<String>,
    script: Option<Arc<dyn Fn(&ScheduledRequest, &TekkenTokenizer) -> Vec<u32> + Send + Sync>>,
) -> axum::Router {
    let cfg = NemoChonkConfig::default();
    let tok = Arc::new(TekkenTokenizer::synthetic_v15());
    let sched = Arc::new(SchedulerHandle::spawn_mock(
        cfg,
        tok,
        mock_catalog(),
        8,
        32768,
        3,
        script,
    ));
    let backend = Arc::new(ChonkBackend::new(
        "NemoChonk-Nano-95B-A7B-Preview-Q4-MXFP4-MTP-MLX".to_string(),
        1024,
        ReasoningEffort::Low,
        api_key.clone(),
        sched,
    ));
    build_chonk_router(backend, api_key)
}

async fn read_json(resp: axum::response::Response) -> (StatusCode, axum::http::HeaderMap, Value) {
    let status = resp.status();
    let headers = resp.headers().clone();
    let bytes = resp.into_body().collect().await.unwrap().to_bytes();
    let val = serde_json::from_slice(&bytes).unwrap_or(Value::Null);
    (status, headers, val)
}

#[test]
fn sharded_safetensors_and_cpu_inspect_roundtrip() {
    let dir = std::env::temp_dir().join(format!("chonkmetal-test-{}", uuid::Uuid::new_v4()));
    std::fs::create_dir_all(&dir).unwrap();

    // Mini 2-block NemoChonk config (1 GDP + 1 DSA-MoE, REAP-384)
    let cfg_json = json!({
        "model_type": "nemochonk",
        "dim": 128,
        "n_layers": 3,
        "head_dim": 64,
        "hidden_dim": 256,
        "n_heads": 2,
        "n_kv_heads": 1,
        "vocab_size": 2048,
        "nope": "nope",
        "hybrid_layer_pattern": "M*E",
        "gdp": { "n_qk_heads": 2, "n_v_heads": 2, "qk_head_dim": 64, "v_head_dim": 32, "conv_kernel_size": 4, "num_householder": 3 },
        "dsa": { "topk": 16, "n_heads": 2, "head_dim": 64, "rope_head_dim": 0, "norm_eps": 1e-6 },
        "moe": { "num_experts": 384, "num_experts_per_tok": 10, "routed_scale": 3.16, "expert_hidden_dim": 128, "expert_latent_dim": 64, "renorm_strategy": "NORMALIZED_SIGMOID", "router_bias_space": "score" },
        "mtp": { "n_layers": 1, "depth": 3, "is_moe": true },
        "quantization": { "group_size": 64, "bits": 4, "mode": "affine" }
    });
    std::fs::write(dir.join("config.json"), cfg_json.to_string()).unwrap();

    // Shard 1: trunk tensors; Shard 2: MXFP4 experts + MTP tensors
    let f32_3: Vec<u8> = [0.33f32, 0.33, 0.34]
        .iter()
        .flat_map(|v| v.to_le_bytes())
        .collect();
    let w_dummy = vec![0u8; 64];
    let sw1_w = vec![0u8; 384 * 4 * 4]; // tiny synthetic shape metadata test
    let sw1_s = vec![127u8; 384 * 4];

    let s1_bytes = encode_safetensors_bytes(
        &[
            ("model.embed_tokens.weight", DType::U32, &[2048, 16], &w_dummy),
            ("model.head_read_weight", DType::F32, &[3], &f32_3),
            ("model.norm.weight", DType::BF16, &[128], &vec![0u8; 256]),
            ("lm_head.weight", DType::U32, &[2048, 16], &w_dummy),
        ],
        None,
    );
    let s2_bytes = encode_safetensors_bytes(
        &[
            ("model.layers.1.mlp.switch_mlp.w1.weight", DType::U32, &[384, 1, 4], &sw1_w),
            ("model.layers.1.mlp.switch_mlp.w1.scales", DType::U8, &[384, 1, 4], &sw1_s),
            ("model.layers.1.mlp.switch_mlp.w2.weight", DType::U32, &[384, 1, 4], &sw1_w),
            ("model.layers.1.mlp.switch_mlp.w2.scales", DType::U8, &[384, 1, 4], &sw1_s),
            ("mtp.linear.weight", DType::U32, &[128, 32], &w_dummy),
            ("mtp.layer.mlp.switch_mlp.w1.weight", DType::U32, &[384, 1, 4], &sw1_w),
        ],
        None,
    );
    std::fs::write(dir.join("model-00001-of-00002.safetensors"), &s1_bytes).unwrap();
    std::fs::write(dir.join("model-00002-of-00002.safetensors"), &s2_bytes).unwrap();

    let mut wmap = BTreeMap::new();
    for k in [
        "model.embed_tokens.weight",
        "model.head_read_weight",
        "model.norm.weight",
        "lm_head.weight",
    ] {
        wmap.insert(k, "model-00001-of-00002.safetensors");
    }
    for k in [
        "model.layers.1.mlp.switch_mlp.w1.weight",
        "model.layers.1.mlp.switch_mlp.w1.scales",
        "model.layers.1.mlp.switch_mlp.w2.weight",
        "model.layers.1.mlp.switch_mlp.w2.scales",
        "mtp.linear.weight",
        "mtp.layer.mlp.switch_mlp.w1.weight",
    ] {
        wmap.insert(k, "model-00002-of-00002.safetensors");
    }
    std::fs::write(
        dir.join("model.safetensors.index.json"),
        json!({"weight_map": wmap}).to_string(),
    )
    .unwrap();

    let idx = SafetensorsIndex::open(&dir).unwrap();
    assert_eq!(idx.shards.len(), 2);
    let rw = idx.read_f32_vec("model.head_read_weight").unwrap();
    assert_eq!(rw, vec![0.33f32, 0.33, 0.34]);

    let (cfg, summary) = inspect_checkpoint_cpu(&dir).unwrap();
    assert_eq!(cfg.num_blocks(), 2);
    assert_eq!(summary.shard_count, 2);
    assert_eq!(summary.detected_num_experts, 384);
    assert!(summary.has_mtp_weights);
    assert!(summary.missing_required.is_empty());

    let _ = std::fs::remove_dir_all(&dir);
}

#[test]
fn mxfp4_and_affine_quant_dot_product_parity() {
    // Verify factored group dot product matches explicit dequantized dot product for Q4/Q6/Q8 & MXFP4!
    let x64: Vec<f32> = (0..64).map(|i| ((i as f32) - 31.5) * 0.05).collect();
    let scale = 0.0625f32;
    let bias = -0.75f32;

    // Q4 g64
    let mut q4_codes = [0u8; 64];
    for i in 0..64 {
        q4_codes[i] = ((i * 7 + 3) % 16) as u8;
    }
    let w4 = dequant_affine_q4_g64(&pack_affine_q4_g64(&q4_codes), scale, bias);
    let dot_explicit: f32 = w4.iter().zip(x64.iter()).map(|(a, b)| a * b).sum();
    let q_dot: f32 = q4_codes.iter().zip(x64.iter()).map(|(&q, &x)| (q as f32) * x).sum();
    let x_sum: f32 = x64.iter().sum();
    let dot_factored = scale * q_dot + bias * x_sum;
    assert!((dot_explicit - dot_factored).abs() < 1e-4);

    // Q6 g64
    let mut q6_codes = [0u8; 64];
    for i in 0..64 {
        q6_codes[i] = ((i * 19 + 11) % 64) as u8;
    }
    let w6 = dequant_affine_q6_g64(&pack_affine_q6_g64(&q6_codes), scale, bias);
    let dot_exp6: f32 = w6.iter().zip(x64.iter()).map(|(a, b)| a * b).sum();
    let q6_dot: f32 = q6_codes.iter().zip(x64.iter()).map(|(&q, &x)| (q as f32) * x).sum();
    assert!((dot_exp6 - (scale * q6_dot + bias * x_sum)).abs() < 1e-3);

    // Q8 g64
    let mut q8_codes = [0u8; 64];
    for i in 0..64 {
        q8_codes[i] = ((i * 37 + 5) % 256) as u8;
    }
    let w8 = dequant_affine_q8_g64(&pack_affine_q8_g64(&q8_codes), scale, bias);
    let dot_exp8: f32 = w8.iter().zip(x64.iter()).map(|(a, b)| a * b).sum();
    let q8_dot: f32 = q8_codes.iter().zip(x64.iter()).map(|(&q, &x)| (q as f32) * x).sum();
    assert!((dot_exp8 - (scale * q8_dot + bias * x_sum)).abs() < 1e-3);

    // MXFP4 g32
    let mut mxcodes = [0u8; 32];
    for i in 0..32 {
        mxcodes[i] = ((i * 5 + 1) % 16) as u8;
    }
    let exp_byte = 125u8; // 2^-2 = 0.25
    let wm = dequant_mxfp4_block(&pack_mxfp4_nibbles(&mxcodes), exp_byte);
    let dot_mx: f32 = wm.iter().zip(x64[..32].iter()).map(|(a, b)| a * b).sum();
    let dot_scaled = ue8m0_to_f32(exp_byte)
        * mxcodes
            .iter()
            .zip(x64[..32].iter())
            .map(|(&c, &x)| E2M1_LUT[c as usize] * x)
            .sum::<f32>();
    assert!((dot_mx - dot_scaled).abs() < 1e-5);
}

#[test]
fn wide_residual_shortcut_separation_and_suffix_drafter() {
    // Confirm pre-attention shortcut read sees pre-mixer streams while post-attention read sees updated streams!
    let mut streams = vec![
        vec![1.0, 0.0, 0.0, 0.0],
        vec![0.0, 1.0, 0.0, 0.0],
        vec![0.0, 0.0, 1.0, 0.0],
    ];
    let (rw, ww, ret) = wide_residual_weights_from_logits(
        &[0.0, 0.0, 0.0],
        &[0.0, 0.0, 0.0],
        &[2.0, 2.0, 2.0],
        0.1,
    );
    let norm_w = vec![1.0; 4];
    let pre_shortcut = wide_residual_read_rmsnorm(&streams, &rw, &norm_w, 1e-5);
    wide_residual_write_mix(&mut streams, &ret, &ww, &[0.0, 0.0, 0.0, 10.0]);
    let post_shared = wide_residual_read_rmsnorm(&streams, &rw, &norm_w, 1e-5);
    assert_eq!(pre_shortcut[3], 0.0);
    assert!(post_shared[3] > 1.5);

    // Check clamped_sq_relu & routing + adaptive MTP + para_core::SuffixDrafter
    assert_eq!(squared_relu_tanh_clamp(-0.1, 16.0), 0.0);
    let (ids, ws) = route_latent_moe_cpu(
        &vec![0.5; 448],
        &vec![0.0; 448],
        10,
        RouterBiasSpace::Score,
        RenormStrategy::NormalizedSigmoid,
        3.16,
    );
    assert_eq!(ids, (0..10).collect::<Vec<_>>());
    assert!((ws.iter().sum::<f32>() - 3.16).abs() < 1e-5);
    assert_eq!(mtp_depth_for_concurrency(1, 3), 3);
    assert_eq!(mtp_depth_for_concurrency(2, 3), 1);
    assert_eq!(mtp_depth_for_concurrency(4, 3), 0);

    let mut suffix = SuffixDrafter::new();
    let seq: Vec<u32> = vec![1001, 1002, 1003, 1004, 1005, 1006, 1007, 1008, 1001, 1002, 1003, 1004];
    suffix.push_segment(&seq);
    let draft = suffix
        .try_draft_gated(4, 4, 4)
        .expect("suffix drafter should match 4-gram");
    assert_eq!(draft, vec![1005, 1006, 1007, 1008]);
}

#[tokio::test]
async fn para_core_http_health_chat_streaming_tools_and_think_budget() {
    let script = Arc::new(|req: &ScheduledRequest, tok: &TekkenTokenizer| -> Vec<u32> {
        let prompt_str = tok.decode(&req.prompt_tokens, true);
        if prompt_str.contains("CALL_TOOL") {
            let mut out = vec![tok.special.tool_calls];
            out.extend(tok.encode_ordinary("read_file"));
            out.push(tok.special.call_id);
            out.extend(tok.encode_ordinary("call_42"));
            out.push(tok.special.args);
            out.extend(tok.encode_ordinary("{\"path\":\"src/lib.rs\"}"));
            out.push(tok.special.eos);
            return out;
        }
        let mut out = vec![tok.special.think];
        // 6 thinking tokens so reasoning_budget=2 forces [/THINK] injection!
        for _ in 0..6 {
            out.extend(tok.encode_ordinary("hello"));
        }
        out.push(tok.special.think_end);
        out.extend(tok.encode_ordinary(" world"));
        out.push(tok.special.eos);
        out
    });

    let app = build_mock_app(None, Some(script));

    // 1. /health capabilities
    let resp = app
        .clone()
        .oneshot(Request::builder().uri("/health").body(Body::empty()).unwrap())
        .await
        .unwrap();
    let (status, _, health) = read_json(resp).await;
    assert_eq!(status, StatusCode::OK);
    assert_eq!(health["para_core"], true);
    assert_eq!(health["engine"], "chonkmetal");
    assert_eq!(health["fork_batch"], true);
    assert_eq!(health["prefix_fork"], true);
    assert_eq!(health["prefix_cache"], true);
    assert_eq!(health["has_adapters"], true);
    assert_eq!(health["max_blend_slots"], MAX_BLEND_SLOTS);
    assert_eq!(health["mtp_prompt_priming"], true);
    assert_eq!(health["drafter_active"], false);
    assert_eq!(health["drafter_kind"], "native_mtp_tree");
    assert_eq!(health["tree_spec_active"], true);
    assert_eq!(health["tree_nodes"], MAX_TREE_NODES);
    assert_eq!(health["max_suffix_draft"], MAX_SUFFIX_DRAFT);
    assert_eq!(health["coalesced_mxfp4_moe"], true);
    assert_eq!(health["mtp_adaptive_policy"]["lanes_1"], 3);
    assert_eq!(health["mtp_adaptive_policy"]["lanes_2"], 1);
    assert_eq!(health["mtp_adaptive_policy"]["lanes_4_plus"], 0);

    // 2. /v1/chat/completions non-streaming with reasoning_budget_tokens = 2
    let chat_req = json!({
        "messages": [
            {"role": "system", "content": "Be brief"},
            {"role": "user", "content": "part 1"},
            {"role": "user", "content": "part 2"}
        ],
        "reasoning_effort": "low",
        "chat_template_kwargs": { "reasoning_budget_tokens": 2 },
        "stream": false
    });
    let resp = app
        .clone()
        .oneshot(
            Request::builder()
                .method(Method::POST)
                .uri("/v1/chat/completions")
                .header(header::CONTENT_TYPE, "application/json")
                .body(Body::from(chat_req.to_string()))
                .unwrap(),
        )
        .await
        .unwrap();
    let (status, _, body) = read_json(resp).await;
    assert_eq!(status, StatusCode::OK);
    assert_eq!(body["choices"][0]["finish_reason"], "stop");
    assert_eq!(body["usage"]["completion_tokens_details"]["reasoning_tokens"], 2);
    assert!(
        body["choices"][0]["message"]["content"]
            .as_str()
            .unwrap()
            .contains("world"),
        "must emit content after budget forces [/THINK]: {body}"
    );

    // 3. /v1/chat/completions streaming SSE
    let sse_req = json!({
        "messages": [{"role": "user", "content": "stream me"}],
        "stream": true
    });
    let resp = app
        .clone()
        .oneshot(
            Request::builder()
                .method(Method::POST)
                .uri("/v1/chat/completions")
                .header(header::CONTENT_TYPE, "application/json")
                .body(Body::from(sse_req.to_string()))
                .unwrap(),
        )
        .await
        .unwrap();
    assert_eq!(resp.status(), StatusCode::OK);
    let sse_bytes = resp.into_body().collect().await.unwrap().to_bytes();
    let sse_text = String::from_utf8_lossy(&sse_bytes);
    assert!(sse_text.contains("data: "), "expected SSE data lines: {sse_text}");
    assert!(sse_text.contains("[DONE]"), "expected SSE [DONE] sentinel");

    // 4. /v1/chat/completions with Mistral v15 [TOOL_CALLS]
    let tool_req = json!({
        "messages": [{"role": "user", "content": "CALL_TOOL now"}],
        "tools": [{"type": "function", "function": {"name": "read_file"}}],
        "stream": false
    });
    let resp = app
        .clone()
        .oneshot(
            Request::builder()
                .method(Method::POST)
                .uri("/v1/chat/completions")
                .header(header::CONTENT_TYPE, "application/json")
                .body(Body::from(tool_req.to_string()))
                .unwrap(),
        )
        .await
        .unwrap();
    let (status, _, body) = read_json(resp).await;
    assert_eq!(status, StatusCode::OK);
    assert_eq!(body["choices"][0]["finish_reason"], "tool_calls");
    let tcs = body["choices"][0]["message"]["tool_calls"].as_array().unwrap();
    assert_eq!(tcs.len(), 1);
    assert_eq!(tcs[0]["id"], "call_42");
    assert_eq!(tcs[0]["function"]["name"], "read_file");
}

#[tokio::test]
async fn fork_batch_multi_lane_prefix_handles_and_4way_lora_blend() {
    let app = build_mock_app(None, None);

    // 1. /v1/fork_batch with 4 concurrent lanes + 4-way LoRA blend + x-q4-prefix: save
    //    (para-core saves opaque prefix handles for prefixes >= 512 bytes)
    let shared_repo_ctx = format!(
        "Shared repository context for chonkmetal NemoChonk-Nano-95B inference engine. {}",
        "fn layer_forward() { /* wide-residual 3-stream + GDP + DSA + LatentMoE */ }\n".repeat(10)
    );
    let fork_req = json!({
        "prefix_messages": [
            {"role": "system", "content": shared_repo_ctx},
            {"role": "user", "content": "Analyze src/model.rs carefully"}
        ],
        "reasoning_effort": "low",
        "lanes": [
            {"id": "base-lane", "prompt": "Check safety"},
            {"id": "edit-lane", "prompt": "Propose patch", "adapter": "edit-rust"},
            {"id": "blend2", "prompt": "Review patch", "adapter": "surgical-editor+review-arch"},
            {"id": "blend4", "prompt": "Deep audit", "adapter": "0.4*surgical-editor+0.3*edit-rust+0.2*review-arch+0.1*harness-fix"}
        ]
    });
    let resp = app
        .clone()
        .oneshot(
            Request::builder()
                .method(Method::POST)
                .uri("/v1/fork_batch")
                .header(header::CONTENT_TYPE, "application/json")
                .header("x-q4-prefix", "save")
                .body(Body::from(fork_req.to_string()))
                .unwrap(),
        )
        .await
        .unwrap();
    let (status, headers, body) = read_json(resp).await;
    assert_eq!(status, StatusCode::OK);
    let prefix_handle = headers
        .get("x-q4-prefix")
        .expect("expected x-q4-prefix response header")
        .to_str()
        .unwrap()
        .to_string();
    let lanes = body["lanes"].as_array().unwrap();
    assert_eq!(lanes.len(), 4);
    assert!(lanes[0]["adapter"].is_null());
    assert_eq!(lanes[1]["adapter"], "edit-rust");
    assert_eq!(lanes[2]["adapter"], "0.50*surgical-editor+0.50*review-arch");
    assert_eq!(
        lanes[3]["adapter"],
        "0.40*surgical-editor+0.30*edit-rust+0.20*review-arch+0.10*harness-fix"
    );
    assert!(lanes[3]["content"]
        .as_str()
        .unwrap()
        .contains("0.40*surgical-editor+0.30*edit-rust+0.20*review-arch+0.10*harness-fix"));

    // 2. /v1/fork_batch/continue reusing the saved prefix handle
    let cont_req = json!({
        "lanes": [
            {"id": "followup-1", "prompt": "Follow up A"},
            {"id": "followup-2", "prompt": "Follow up B"}
        ]
    });
    let resp = app
        .clone()
        .oneshot(
            Request::builder()
                .method(Method::POST)
                .uri("/v1/fork_batch/continue")
                .header(header::CONTENT_TYPE, "application/json")
                .header("x-q4-prefix", &prefix_handle)
                .body(Body::from(cont_req.to_string()))
                .unwrap(),
        )
        .await
        .unwrap();
    let (status, _, body) = read_json(resp).await;
    assert_eq!(status, StatusCode::OK);
    assert_eq!(body["lanes"].as_array().unwrap().len(), 2);

    // 3. Unknown prefix handle returns 409 Conflict with x-q4-prefix: miss
    let resp = app
        .clone()
        .oneshot(
            Request::builder()
                .method(Method::POST)
                .uri("/v1/fork_batch/continue")
                .header(header::CONTENT_TYPE, "application/json")
                .header("x-q4-prefix", "00000000-0000-0000-0000-000000000000")
                .body(Body::from(cont_req.to_string()))
                .unwrap(),
        )
        .await
        .unwrap();
    assert_eq!(resp.status(), StatusCode::CONFLICT);
    assert_eq!(resp.headers().get("x-q4-prefix").unwrap(), "miss");

    // 4. /v1/prefixes lists warm slots, DELETE clears them
    let resp = app
        .clone()
        .oneshot(Request::builder().uri("/v1/prefixes").body(Body::empty()).unwrap())
        .await
        .unwrap();
    let (status, _, pref) = read_json(resp).await;
    assert_eq!(status, StatusCode::OK);
    assert!(!pref["data"].as_array().unwrap().is_empty());

    let resp = app
        .clone()
        .oneshot(
            Request::builder()
                .method(Method::DELETE)
                .uri("/v1/prefixes")
                .body(Body::empty())
                .unwrap(),
        )
        .await
        .unwrap();
    let (status, _, del) = read_json(resp).await;
    assert_eq!(status, StatusCode::OK);
    assert_eq!(del["ok"], true);
}

#[tokio::test]
async fn bearer_auth_enforcement_health_exemption_and_redaction() {
    let secret = "chonk_super_secret_token_999";
    let app = build_mock_app(Some(secret.to_string()), None);

    // /health stays accessible without auth and MUST NOT leak secret
    let resp = app
        .clone()
        .oneshot(Request::builder().uri("/health").body(Body::empty()).unwrap())
        .await
        .unwrap();
    assert_eq!(resp.status(), StatusCode::OK);
    let health_bytes = resp.into_body().collect().await.unwrap().to_bytes();
    assert!(!String::from_utf8_lossy(&health_bytes).contains(secret));

    // Unauthenticated /v1/models, /adapters, /metrics, /v1/prefixes, /v1/traces -> 401
    for uri in ["/v1/models", "/adapters", "/metrics", "/v1/prefixes", "/v1/traces"] {
        let resp = app
            .clone()
            .oneshot(Request::builder().uri(uri).body(Body::empty()).unwrap())
            .await
            .unwrap();
        assert_eq!(resp.status(), StatusCode::UNAUTHORIZED, "expected 401 for {uri}");
    }

    // Wrong key -> 401
    let resp = app
        .clone()
        .oneshot(
            Request::builder()
                .uri("/v1/models")
                .header(header::AUTHORIZATION, "Bearer wrong_key")
                .body(Body::empty())
                .unwrap(),
        )
        .await
        .unwrap();
    assert_eq!(resp.status(), StatusCode::UNAUTHORIZED);

    // Valid Bearer key -> 200
    let resp = app
        .clone()
        .oneshot(
            Request::builder()
                .uri("/v1/models")
                .header(header::AUTHORIZATION, format!("Bearer {secret}"))
                .body(Body::empty())
                .unwrap(),
        )
        .await
        .unwrap();
    assert_eq!(resp.status(), StatusCode::OK);

    // Valid x-api-key -> 200 on /adapters
    let resp = app
        .clone()
        .oneshot(
            Request::builder()
                .uri("/adapters")
                .header("x-api-key", secret)
                .body(Body::empty())
                .unwrap(),
        )
        .await
        .unwrap();
    let (status, _, body) = read_json(resp).await;
    assert_eq!(status, StatusCode::OK);
    assert_eq!(body["max_blend_slots"], 4);
    assert_eq!(body["adapters"].as_array().unwrap().len(), 4);

    // Secret redaction check (including /v1/drafter/reload error path)
    let bad_reload = json!({"path": format!("/nonexistent/{secret}/dflash2.safetensors")});
    let resp = app
        .clone()
        .oneshot(
            Request::builder()
                .method(Method::POST)
                .uri("/v1/drafter/reload")
                .header(header::CONTENT_TYPE, "application/json")
                .header(header::AUTHORIZATION, format!("Bearer {secret}"))
                .body(Body::from(bad_reload.to_string()))
                .unwrap(),
        )
        .await
        .unwrap();
    assert_eq!(resp.status(), StatusCode::BAD_REQUEST);
    let err_bytes = resp.into_body().collect().await.unwrap().to_bytes();
    let err_body = String::from_utf8_lossy(&err_bytes);
    assert!(!err_body.contains(secret), "reload error leaked api_key: {err_body}");
    assert!(err_body.contains("[REDACTED]"), "expected [REDACTED] in reload error: {err_body}");

    let err_msg = format!("upstream failed with key={secret} at line 10");
    let cleaned = redact_secret(&err_msg, Some(secret));
    assert!(!cleaned.contains(secret));
    assert!(cleaned.contains("[REDACTED]"));
}

#[tokio::test]
async fn mtp_prompt_priming_12tok_suffix_tree_and_multilane_spec() {
    assert_eq!(PREFILL_CHUNK, 512);
    assert_eq!(MAX_VERIFY_T, 32);
    assert_eq!(MAX_SUFFIX_DRAFT, 31);
    assert_eq!(MAX_TREE_NODES, 16);

    // Code block hint > 12 tokens so unchained SuffixDrafter proposes a full 12-token draft!
    let code_block = "fn forward_trunk_tree(slot: usize, tree: &SpecTree) -> Result<Vec<u32>> { Ok(vec![0, 1, 2, 3, 4, 5, 6, 7]) }";
    let script = Arc::new({
        let snippet = code_block.to_string();
        move |req: &ScheduledRequest, tok: &TekkenTokenizer| -> Vec<u32> {
            let prompt_str = tok.decode(&req.prompt_tokens, true);
            let mut out = Vec::new();
            if prompt_str.contains("EDIT_FILE") {
                out.extend(tok.encode_ordinary(&snippet));
            } else {
                out.extend(tok.encode_ordinary("fresh response without repeat"));
            }
            out.push(tok.special.eos);
            out
        }
    });

    let app = build_mock_app(None, Some(script));

    // 1. Solo edit chat with draft_hints -> verifies MTP prompt priming AND >3 (up to 12) suffix drafting!
    let suffix_req = json!({
        "messages": [{"role": "user", "content": "EDIT_FILE src/model.rs"}],
        "draft_hints": [code_block],
        "stream": false
    });
    let resp = app
        .clone()
        .oneshot(
            Request::builder()
                .method(Method::POST)
                .uri("/v1/chat/completions")
                .header(header::CONTENT_TYPE, "application/json")
                .body(Body::from(suffix_req.to_string()))
                .unwrap(),
        )
        .await
        .unwrap();
    assert_eq!(resp.status(), StatusCode::OK);

    // Confirm /v1/prefixes reports exact MTP prompt priming (`mtp_primed_tokens == tokens - 1`)
    let resp = app
        .clone()
        .oneshot(Request::builder().uri("/v1/prefixes").body(Body::empty()).unwrap())
        .await
        .unwrap();
    let (status, _, pref) = read_json(resp).await;
    assert_eq!(status, StatusCode::OK);
    let p_entry = &pref["data"][0];
    let p_tokens = p_entry["tokens"].as_u64().unwrap();
    let p_mtp_primed = p_entry["mtp_primed_tokens"].as_u64().unwrap();
    assert!(p_tokens > 4);
    assert_eq!(
        p_mtp_primed,
        p_tokens - 1,
        "MTP prompt priming must prime exactly prompt_len - 1 pairs"
    );

    let resp = app
        .clone()
        .oneshot(Request::builder().uri("/metrics").body(Body::empty()).unwrap())
        .await
        .unwrap();
    let (_, _, m1) = read_json(resp).await;
    assert!(m1["mtp_prompt_primed_tokens"].as_u64().unwrap() > 0);
    assert_eq!(m1["speculative"]["suffix"]["rounds"].as_u64().unwrap(), 1);
    let suffix_acc = m1["speculative"]["suffix"]["accepted"].as_u64().unwrap();
    assert!(
        suffix_acc > 3 && suffix_acc <= MAX_SUFFIX_DRAFT as u64,
        "unchained SuffixDrafter must accept >3 tokens (up to 12), got {suffix_acc}"
    );

    // 2. Solo non-repeating chat -> hits 8-node SpecTree path!
    let tree_req = json!({
        "messages": [{"role": "user", "content": "Explain wide residual connections"}],
        "stream": false
    });
    let resp = app
        .clone()
        .oneshot(
            Request::builder()
                .method(Method::POST)
                .uri("/v1/chat/completions")
                .header(header::CONTENT_TYPE, "application/json")
                .body(Body::from(tree_req.to_string()))
                .unwrap(),
        )
        .await
        .unwrap();
    assert_eq!(resp.status(), StatusCode::OK);

    let resp = app
        .clone()
        .oneshot(Request::builder().uri("/metrics").body(Body::empty()).unwrap())
        .await
        .unwrap();
    let (_, _, m2) = read_json(resp).await;
    assert_eq!(m2["speculative"]["tree"]["rounds"].as_u64().unwrap(), 1);
    assert_eq!(m2["speculative"]["tree"]["accepted"].as_u64().unwrap(), 3);

    // 3. Multi-lane B=2 and B=3 /v1/fork_batch -> hits lockstep multi-lane speculative verification!
    for lane_count in [2usize, 3usize] {
        let lanes: Vec<Value> = (0..lane_count)
            .map(|i| json!({"id": format!("lane-{i}"), "prompt": format!("Branch {i}")}))
            .collect();
        let fb = json!({
            "prefix_messages": [{"role": "user", "content": "Shared code review prefix"}],
            "lanes": lanes
        });
        let resp = app
            .clone()
            .oneshot(
                Request::builder()
                    .method(Method::POST)
                    .uri("/v1/fork_batch")
                    .header(header::CONTENT_TYPE, "application/json")
                    .body(Body::from(fb.to_string()))
                    .unwrap(),
            )
            .await
            .unwrap();
        let (status, _, body) = read_json(resp).await;
        assert_eq!(status, StatusCode::OK);
        assert_eq!(body["lanes"].as_array().unwrap().len(), lane_count);
    }

    let resp = app
        .clone()
        .oneshot(Request::builder().uri("/metrics").body(Body::empty()).unwrap())
        .await
        .unwrap();
    let (_, _, m3) = read_json(resp).await;
    assert!(
        m3["multilane_spec_rounds"].as_u64().unwrap() >= 5,
        "expected >=5 multi-lane spec rounds across B=2 + B=3 batches: {m3}"
    );
    assert!(
        m3["multilane_spec_accepted"].as_u64().unwrap() >= 5,
        "expected >=5 multi-lane spec accepted tokens: {m3}"
    );
}

#[tokio::test]
async fn traces_endpoint_jsonl_and_drafter_hot_reload() {
    let dir = std::env::temp_dir().join(format!("chonkmetal-drafter-{}", uuid::Uuid::new_v4()));
    std::fs::create_dir_all(&dir).unwrap();
    let trace_file = dir.join("traces.jsonl");

    let cfg = NemoChonkConfig::default();
    let tok = Arc::new(TekkenTokenizer::synthetic_v15());
    let sched = Arc::new(SchedulerHandle::spawn_mock_with_options(
        cfg,
        tok,
        mock_catalog(),
        8,
        32768,
        3,
        true,
        Some(trace_file.clone()),
        None,
    ));
    let backend = Arc::new(ChonkBackend::new(
        "NemoChonk-Nano-95B-A7B-Preview-Q4-MXFP4-MTP-MLX".to_string(),
        1024,
        ReasoningEffort::Low,
        None,
        sched,
    ));
    let app = build_chonk_router(backend, None);

    // 1. Run a turn and inspect /v1/traces + JSONL disk file
    let req = json!({
        "messages": [{"role": "user", "content": "Write a lock-free ring buffer"}],
        "stream": false
    });
    let resp = app
        .clone()
        .oneshot(
            Request::builder()
                .method(Method::POST)
                .uri("/v1/chat/completions")
                .header(header::CONTENT_TYPE, "application/json")
                .body(Body::from(req.to_string()))
                .unwrap(),
        )
        .await
        .unwrap();
    assert_eq!(resp.status(), StatusCode::OK);

    let resp = app
        .clone()
        .oneshot(Request::builder().uri("/v1/traces").body(Body::empty()).unwrap())
        .await
        .unwrap();
    let (status, _, tr) = read_json(resp).await;
    assert_eq!(status, StatusCode::OK);
    assert_eq!(tr["count"], 1);
    let item = &tr["data"][0];
    assert_eq!(item["drafter_kind"], "native_mtp_tree");
    assert_eq!(item["active_lanes"], 1);
    assert!(item["tree_al"].as_f64().unwrap() > 0.0);
    assert!(!item["prompt_hash"].as_str().unwrap().is_empty());

    let disk_jsonl = std::fs::read_to_string(&trace_file).unwrap();
    assert_eq!(disk_jsonl.lines().count(), 1);
    let parsed_line: Value = serde_json::from_str(disk_jsonl.lines().next().unwrap()).unwrap();
    assert_eq!(parsed_line["prompt_hash"], item["prompt_hash"]);

    // 2. DELETE /v1/traces clears ring buffer
    let resp = app
        .clone()
        .oneshot(
            Request::builder()
                .method(Method::DELETE)
                .uri("/v1/traces")
                .body(Body::empty())
                .unwrap(),
        )
        .await
        .unwrap();
    let (status, _, del) = read_json(resp).await;
    assert_eq!(status, StatusCode::OK);
    assert_eq!(del["ok"], true);
    assert_eq!(del["cleared"], 1);

    // 3. Hot-reload a DFlash2-Nano safetensors drafter via POST /v1/drafter/reload
    let drafter_path = dir.join("dflash2-nano.safetensors");
    let st_bytes = encode_safetensors_bytes(
        &[
            ("dflash.block_proj.weight", DType::BF16, &[4, 4], &vec![0u8; 32]),
            ("dflash.norm.weight", DType::F32, &[4], &vec![0u8; 16]),
        ],
        None,
    );
    std::fs::write(&drafter_path, st_bytes).unwrap();

    let reload_req = json!({"path": drafter_path.to_str().unwrap()});
    let resp = app
        .clone()
        .oneshot(
            Request::builder()
                .method(Method::POST)
                .uri("/v1/drafter/reload")
                .header(header::CONTENT_TYPE, "application/json")
                .body(Body::from(reload_req.to_string()))
                .unwrap(),
        )
        .await
        .unwrap();
    let (status, _, rbody) = read_json(resp).await;
    assert_eq!(status, StatusCode::OK);
    assert_eq!(rbody["ok"], true);
    assert_eq!(rbody["drafter_active"], true);
    assert_eq!(rbody["drafter_kind"], "dflash2_nano");
    assert_eq!(rbody["drafter"]["tensors_applied"], 2);

    // Verify /health immediately advertises the hot-reloaded drafter
    let resp = app
        .clone()
        .oneshot(Request::builder().uri("/health").body(Body::empty()).unwrap())
        .await
        .unwrap();
    let (_, _, health_after) = read_json(resp).await;
    assert_eq!(health_after["drafter_active"], true);
    assert_eq!(health_after["drafter_kind"], "dflash2_nano");

    // 4. Unload drafter back to native_mtp_tree via empty POST /v1/drafter/reload
    let resp = app
        .clone()
        .oneshot(
            Request::builder()
                .method(Method::POST)
                .uri("/v1/drafter/reload")
                .header(header::CONTENT_TYPE, "application/json")
                .body(Body::from("{}"))
                .unwrap(),
        )
        .await
        .unwrap();
    let (status, _, unload_body) = read_json(resp).await;
    assert_eq!(status, StatusCode::OK);
    assert_eq!(unload_body["drafter_active"], false);
    assert_eq!(unload_body["drafter_kind"], "native_mtp_tree");

    let _ = std::fs::remove_dir_all(&dir);
}

#[tokio::test]
async fn multiturn_chat_hits_prefix_cache_across_thinking_and_tool_turns() {
    let app = build_mock_app(None, None);

    // Long system prompt (>= 64 tokens so prompt-end checkpointing activates).
    let long_sys = "You are a systems engineer auditing a pure Rust Metal 3.2 engine. "
        .repeat(12);

    // Turn 1: thinking enabled (default effort=low); mock emits `[THINK]plan...[/THINK]hello world`
    let turn1 = json!({
        "messages": [
            {"role": "system", "content": long_sys},
            {"role": "user", "content": "Inspect src/state.rs and check page allocator atomicity."}
        ],
        "stream": false
    });
    let resp1 = app
        .clone()
        .oneshot(
            Request::builder()
                .method(Method::POST)
                .uri("/v1/chat/completions")
                .header(header::CONTENT_TYPE, "application/json")
                .body(Body::from(turn1.to_string()))
                .unwrap(),
        )
        .await
        .unwrap();
    let (s1, _, b1) = read_json(resp1).await;
    assert_eq!(s1, StatusCode::OK);
    let p1 = b1["usage"]["prompt_tokens"].as_u64().unwrap();
    assert!(p1 >= 64, "expected >=64 prompt tokens on turn 1, got {p1}");

    // Turn 2: appends assistant tool call + tool result (with Turn 1 `[THINK]` stripped, just like Para!).
    let turn2 = json!({
        "messages": [
            {"role": "system", "content": long_sys},
            {"role": "user", "content": "Inspect src/state.rs and check page allocator atomicity."},
            {
                "role": "assistant",
                "content": null,
                "tool_calls": [{
                    "id": "call_1",
                    "type": "function",
                    "function": {"name": "read_file", "arguments": "{\"path\":\"src/state.rs\"}"}
                }]
            },
            {"role": "tool", "tool_call_id": "call_1", "content": "pub fn ensure_capacity_for_append() {}"}
        ],
        "stream": false
    });
    let resp2 = app
        .clone()
        .oneshot(
            Request::builder()
                .method(Method::POST)
                .uri("/v1/chat/completions")
                .header(header::CONTENT_TYPE, "application/json")
                .body(Body::from(turn2.to_string()))
                .unwrap(),
        )
        .await
        .unwrap();
    let (s2, _, b2) = read_json(resp2).await;
    assert_eq!(s2, StatusCode::OK);
    let p2 = b2["usage"]["prompt_tokens"].as_u64().unwrap();
    assert!(p2 > p1);

    // Verify /metrics reports Turn 1's ENTIRE prompt prefix (`p1` tokens) was cached on Turn 2!
    let m_resp = app
        .clone()
        .oneshot(Request::builder().uri("/metrics").body(Body::empty()).unwrap())
        .await
        .unwrap();
    let (_, _, metrics) = read_json(m_resp).await;
    let cached = metrics["cached_tokens"].as_u64().unwrap();
    assert_eq!(
        cached, p1,
        "Turn 2 must reuse 100% of Turn 1's prompt prefix ({p1} tokens), got cached={cached}"
    );
}

#[tokio::test]
async fn context_window_overflow_returns_400_clamps_decode_and_keeps_server_healthy() {
    let cfg = NemoChonkConfig::default();
    let tok = Arc::new(TekkenTokenizer::synthetic_v15());
    // Tight 1024-token context window (16 pages of 64) so we hit exact page boundary fast
    // AND exceed `Prefixes::save()`'s byte threshold for `/v1/fork_batch/continue` preflight!
    let max_ctx = 1024usize;
    let sched = Arc::new(SchedulerHandle::spawn_mock_with_options(
        cfg,
        tok,
        mock_catalog(),
        4,
        max_ctx,
        3,
        false,
        None,
        None,
    ));
    let backend = Arc::new(ChonkBackend::new(
        "NemoChonk-Nano-95B-A7B-Preview-Q4-MXFP4-MTP-MLX".to_string(),
        128,
        ReasoningEffort::Low,
        None,
        sched,
    ));
    let app = build_chonk_router(backend, None);

    // 1. Oversized prompt (>= max_ctx) -> clear HTTP 400 Bad Request (ZERO panic!)
    let huge_prompt = "alpha beta gamma delta ".repeat(120);
    let over_req = json!({
        "messages": [{"role": "user", "content": huge_prompt}],
        "max_tokens": 64,
        "stream": false
    });
    let resp = app
        .clone()
        .oneshot(
            Request::builder()
                .method(Method::POST)
                .uri("/v1/chat/completions")
                .header(header::CONTENT_TYPE, "application/json")
                .body(Body::from(over_req.to_string()))
                .unwrap(),
        )
        .await
        .unwrap();
    let (status, _, body) = read_json(resp).await;
    assert_eq!(status, StatusCode::BAD_REQUEST, "oversized prompt must return 400: {body}");
    assert_eq!(
        body["error"]["type"].as_str(),
        Some("exceed_context_size_error"),
        "expected structured exceed_context_size_error for Para auto-compaction: {body}"
    );
    assert_eq!(body["error"]["n_ctx"].as_u64(), Some(max_ctx as u64));
    assert!(
        body["error"]["n_prompt_tokens"].as_u64().unwrap_or(0) > max_ctx as u64,
        "expected n_prompt_tokens > n_ctx, got: {body}"
    );
    let err_msg = body["error"]["message"].as_str().unwrap_or("");
    assert!(
        err_msg.contains("context_length_exceeded"),
        "expected context_length_exceeded in message, got: {err_msg}"
    );

    // 2. Oversized streaming fork_batch (lane 0 fits, lane 1 overflows) -> HTTP 400 BEFORE SSE opens!
    let over_fork = json!({
        "prefix_messages": [{"role": "user", "content": "shared prefix"}],
        "stream": true,
        "lanes": [
            {"id": "l0", "prompt": "short ok lane", "max_tokens": 16},
            {"id": "l1", "prompt": huge_prompt, "max_tokens": 16}
        ]
    });
    let resp = app
        .clone()
        .oneshot(
            Request::builder()
                .method(Method::POST)
                .uri("/v1/fork_batch")
                .header(header::CONTENT_TYPE, "application/json")
                .body(Body::from(over_fork.to_string()))
                .unwrap(),
        )
        .await
        .unwrap();
    let (status, _, body) = read_json(resp).await;
    assert_eq!(status, StatusCode::BAD_REQUEST, "oversized streaming fork_batch must fail 400 preflight: {body}");
    assert_eq!(body["error"]["type"].as_str(), Some("exceed_context_size_error"));
    assert_eq!(body["error"]["n_ctx"].as_u64(), Some(max_ctx as u64));

    // 2b. /v1/fork_batch/continue expanded prefix overflow -> HTTP 400 BEFORE SSE opens!
    let save_fork = json!({
        "prefix_messages": [{"role": "user", "content": "a".repeat(700)}],
        "lanes": [{"id": "l0", "prompt": "ok", "max_tokens": 4}]
    });
    let resp = app
        .clone()
        .oneshot(
            Request::builder()
                .method(Method::POST)
                .uri("/v1/fork_batch")
                .header(header::CONTENT_TYPE, "application/json")
                .header("x-q4-prefix", "save")
                .body(Body::from(save_fork.to_string()))
                .unwrap(),
        )
        .await
        .unwrap();
    let (status, headers, _) = read_json(resp).await;
    assert_eq!(status, StatusCode::OK);
    let prefix_id = headers["x-q4-prefix"].to_str().unwrap().to_string();
    let cont_over = json!({
        "prefix_messages": [{"role": "user", "content": "b".repeat(1200)}],
        "stream": true,
        "lanes": [{"id": "l0", "prompt": "ok", "max_tokens": 4}]
    });
    let resp = app
        .clone()
        .oneshot(
            Request::builder()
                .method(Method::POST)
                .uri("/v1/fork_batch/continue")
                .header(header::CONTENT_TYPE, "application/json")
                .header("x-q4-prefix", &prefix_id)
                .body(Body::from(cont_over.to_string()))
                .unwrap(),
        )
        .await
        .unwrap();
    let (status, _, body) = read_json(resp).await;
    assert_eq!(status, StatusCode::BAD_REQUEST, "oversized fork_batch/continue must fail 400 preflight: {body}");
    assert_eq!(body["error"]["type"].as_str(), Some("exceed_context_size_error"));

    // 3. Near-limit prompt where prompt + max_tokens > max_ctx (like OS22 30,781 + 8,192 > 32,768)
    //    -> succeeds 200 OK with clamped output budget and total tokens <= max_ctx!
    let near_prompt = "x".repeat(900);
    let near_req = json!({
        "messages": [{"role": "user", "content": near_prompt}],
        "max_tokens": 500,
        "stream": false
    });
    let resp = app
        .clone()
        .oneshot(
            Request::builder()
                .method(Method::POST)
                .uri("/v1/chat/completions")
                .header(header::CONTENT_TYPE, "application/json")
                .body(Body::from(near_req.to_string()))
                .unwrap(),
        )
        .await
        .unwrap();
    let (status, _, body) = read_json(resp).await;
    assert_eq!(status, StatusCode::OK, "near-limit prompt must clamp cleanly: {body}");
    let pt = body["usage"]["prompt_tokens"].as_u64().unwrap() as usize;
    let ct = body["usage"]["completion_tokens"].as_u64().unwrap() as usize;
    assert!(pt < max_ctx && pt + ct <= max_ctx, "total tokens {} + {} exceeded {max_ctx}", pt, ct);

    // 4. /health remains 200 OK with scheduler_alive == true, and the next normal request succeeds!
    let h_resp = app
        .clone()
        .oneshot(Request::builder().uri("/health").body(Body::empty()).unwrap())
        .await
        .unwrap();
    let (h_status, _, h_body) = read_json(h_resp).await;
    assert_eq!(h_status, StatusCode::OK);
    assert_eq!(h_body["status"], "ok");
    assert_eq!(h_body["scheduler_alive"], true);

    let ok_req = json!({
        "messages": [{"role": "user", "content": "Say hello."}],
        "max_tokens": 16,
        "stream": false
    });
    let ok_resp = app
        .clone()
        .oneshot(
            Request::builder()
                .method(Method::POST)
                .uri("/v1/chat/completions")
                .header(header::CONTENT_TYPE, "application/json")
                .body(Body::from(ok_req.to_string()))
                .unwrap(),
        )
        .await
        .unwrap();
    let (ok_status, _, ok_body) = read_json(ok_resp).await;
    assert_eq!(ok_status, StatusCode::OK, "subsequent request must succeed cleanly: {ok_body}");
}

#[tokio::test]
async fn closed_scheduler_marks_health_and_chat_unavailable_503() {
    let mut sched = SchedulerHandle::spawn_mock_with_options(
        NemoChonkConfig::default(),
        Arc::new(TekkenTokenizer::synthetic_v15()),
        mock_catalog(),
        2,
        128,
        3,
        false,
        None,
        None,
    );
    let (tx, rx) = tokio::sync::mpsc::unbounded_channel();
    drop(rx);
    sched.cmd_tx = tx;
    let backend = Arc::new(ChonkBackend::new(
        "test-nano".to_string(),
        16,
        ReasoningEffort::Low,
        None,
        Arc::new(sched),
    ));
    let app = build_chonk_router(backend, None);

    let h_resp = app
        .clone()
        .oneshot(Request::builder().uri("/health").body(Body::empty()).unwrap())
        .await
        .unwrap();
    let (h_status, _, h_body) = read_json(h_resp).await;
    assert_eq!(h_status, StatusCode::SERVICE_UNAVAILABLE);
    assert_eq!(h_body["status"], "unavailable");
    assert_eq!(h_body["scheduler_alive"], false);
    assert_eq!(h_body["error"], "scheduler stopped");

    let c_resp = app
        .oneshot(
            Request::builder()
                .method(Method::POST)
                .uri("/v1/chat/completions")
                .header(header::CONTENT_TYPE, "application/json")
                .body(Body::from(r#"{"messages":[{"role":"user","content":"hi"}]}"#))
                .unwrap(),
        )
        .await
        .unwrap();
    assert_eq!(c_resp.status(), StatusCode::SERVICE_UNAVAILABLE);
}

#[tokio::test]
async fn rejected_prefix_extensions_do_not_evict_the_original_handle() {
    let app = build_mock_app(None, None);
    let post = |path: &str, prefix: &str, body: Value| {
        app.clone().oneshot(
            Request::post(path)
                .header(header::CONTENT_TYPE, "application/json")
                .header("x-q4-prefix", prefix)
                .body(Body::from(body.to_string()))
                .unwrap(),
        )
    };
    let lane = json!([{"prompt": "ok", "max_tokens": 1}]);
    let save = json!({
        "prefix_messages": [{"role": "user", "content": "a".repeat(700)}],
        "lanes": lane
    });
    let (status, headers, _) = read_json(post("/v1/fork_batch", "save", save).await.unwrap()).await;
    assert_eq!(status, StatusCode::OK);
    let id = headers["x-q4-prefix"].to_str().unwrap().to_string();
    let path = "/v1/fork_batch/continue";

    // Each extension fits the text cache but exceeds the model window after expansion.
    for i in 0..8 {
        let bad = json!({
            "prefix_messages": [{"role": "user", "content": "b".repeat(32_200)}],
            "stream": i % 2 == 0,
            "lanes": lane
        });
        let (status, headers, body) = read_json(post(path, &id, bad).await.unwrap()).await;
        assert_eq!(status, StatusCode::BAD_REQUEST);
        assert_eq!(body["error"]["type"], "exceed_context_size_error");
        assert!(!headers.contains_key("x-q4-prefix"));
    }
    let retry = post(path, &id, json!({"lanes": lane})).await.unwrap();
    assert_eq!(retry.status(), StatusCode::OK);
    assert_eq!(retry.headers()["x-q4-prefix"], id.as_str());
}

#[tokio::test]
async fn dflash_record_toggle_and_lora_reload_contract_work_end_to_end() {
    let app = build_mock_app(None, None);

    // 1. Toggle .df2span replay recording live via POST /config/dflash-record.
    let rec_on = app
        .clone()
        .oneshot(
            Request::post("/config/dflash-record")
                .header(header::CONTENT_TYPE, "application/json")
                .body(Body::from(r#"{"enabled":true}"#))
                .unwrap(),
        )
        .await
        .unwrap();
    let (st, _, body) = read_json(rec_on).await;
    assert_eq!(st, StatusCode::OK);
    assert_eq!(body["ok"], true);
    assert_eq!(body["dflash_replay"]["enabled"], true);

    let health_on = app
        .clone()
        .oneshot(Request::get("/health").body(Body::empty()).unwrap())
        .await
        .unwrap();
    let (hst, _, hbody) = read_json(health_on).await;
    assert_eq!(hst, StatusCode::OK);
    assert_eq!(hbody["dflash_replay"]["enabled"], true);
    assert!(hbody["drafter_adapter"].is_null());

    // Turn recording back off cleanly.
    let rec_off = app
        .clone()
        .oneshot(
            Request::post("/config/dflash-record")
                .header(header::CONTENT_TYPE, "application/json")
                .body(Body::from(r#"{"enabled":false}"#))
                .unwrap(),
        )
        .await
        .unwrap();
    let (_, _, off_body) = read_json(rec_off).await;
    assert_eq!(off_body["dflash_replay"]["enabled"], false);

    // 2. Write a synthetic KV-invariant rank-4 LoRA .safetensors and hot-reload it.
    let tmp = std::env::temp_dir().join(format!(
        "chonkmetal-http-lora-{}.safetensors",
        std::process::id()
    ));
    let a_bytes = vec![0u8; 4 * 8 * 2]; // BF16 [4, 8]
    let b_bytes = vec![0u8; 16 * 4 * 2]; // BF16 [16, 4]
    let hdr = json!({
        "__metadata__": {
            "name": "repo-dream-lora",
            "rank": "4",
            "alpha": "8.0",
            "scale": "2.0",
            "base_al": "2.95",
            "adapted_al": "3.45"
        },
        "layers.0.self_attn.q_proj.lora_a": {
            "dtype": "BF16",
            "shape": [4, 8],
            "data_offsets": [0, a_bytes.len()]
        },
        "layers.0.self_attn.q_proj.lora_b": {
            "dtype": "BF16",
            "shape": [16, 4],
            "data_offsets": [a_bytes.len(), a_bytes.len() + b_bytes.len()]
        }
    });
    let hdr_bytes = serde_json::to_vec(&hdr).unwrap();
    let mut raw = Vec::new();
    raw.extend_from_slice(&(hdr_bytes.len() as u64).to_le_bytes());
    raw.extend_from_slice(&hdr_bytes);
    raw.extend_from_slice(&a_bytes);
    raw.extend_from_slice(&b_bytes);
    std::fs::write(&tmp, &raw).unwrap();

    let rel_resp = app
        .clone()
        .oneshot(
            Request::post("/v1/drafter/reload")
                .header(header::CONTENT_TYPE, "application/json")
                .body(Body::from(json!({"path": tmp.display().to_string()}).to_string()))
                .unwrap(),
        )
        .await
        .unwrap();
    let (rst, _, rbody) = read_json(rel_resp).await;
    assert_eq!(rst, StatusCode::OK, "reload failed: {rbody}");
    assert_eq!(rbody["ok"], true);
    assert_eq!(rbody["drafter_adapter"]["name"], "repo-dream-lora");
    assert_eq!(rbody["drafter_adapter"]["rank"], 4);
    assert_eq!(rbody["drafter_adapter"]["tensors_applied"], 1);
    assert_eq!(rbody["drafter_adapter"]["kv_modified"], false);

    // Health and metrics must both reflect the active drafter_adapter.
    let health_lora = app
        .clone()
        .oneshot(Request::get("/health").body(Body::empty()).unwrap())
        .await
        .unwrap();
    let (_, _, hlbody) = read_json(health_lora).await;
    assert_eq!(hlbody["drafter_adapter"]["name"], "repo-dream-lora");
    assert_eq!(hlbody["drafter_adapter"]["kv_modified"], false);

    // 3. Revert to base cleanly with {"path": "base"}.
    let rev_resp = app
        .clone()
        .oneshot(
            Request::post("/v1/drafter/reload")
                .header(header::CONTENT_TYPE, "application/json")
                .body(Body::from(r#"{"path":"base"}"#))
                .unwrap(),
        )
        .await
        .unwrap();
    let (rvst, _, rvbody) = read_json(rev_resp).await;
    assert_eq!(rvst, StatusCode::OK);
    assert_eq!(rvbody["ok"], true);
    assert!(rvbody["drafter_adapter"].is_null());

    let _ = std::fs::remove_file(&tmp);
}

#[tokio::test]
async fn code_only_lanes_suppress_tool_calls_and_record_dflash_and_kv_cache_contract() {
    // Model emits raw [TOOL_CALLS] tokens even when tools are omitted or tool_choice="none".
    let script = Arc::new(|_req: &ScheduledRequest, tok: &TekkenTokenizer| -> Vec<u32> {
        let mut out = vec![tok.special.tool_calls];
        out.extend(tok.encode_ordinary("read_file"));
        out.push(tok.special.args);
        out.extend(tok.encode_ordinary("{\"path\":\"src/lib.rs\"}"));
        out.push(tok.special.eos);
        out
    });
    let app = build_mock_app(None, Some(script));

    // 0. /health advertises record_dflash_per_request: true for isolated probes/evals
    let h_resp = app
        .clone()
        .oneshot(Request::get("/health").body(Body::empty()).unwrap())
        .await
        .unwrap();
    let (hst, _, hbody) = read_json(h_resp).await;
    assert_eq!(hst, StatusCode::OK);
    assert_eq!(hbody["record_dflash_per_request"], true);

    // 1. Code-only /v1/chat/completions (no tools) with record_dflash: false -> never finish_reason="tool_calls"
    let no_tools_req = json!({
        "messages": [{"role": "user", "content": "Return raw Rust code only"}],
        "record_dflash": false,
        "stream": false
    });
    let resp = app
        .clone()
        .oneshot(
            Request::post("/v1/chat/completions")
                .header(header::CONTENT_TYPE, "application/json")
                .body(Body::from(no_tools_req.to_string()))
                .unwrap(),
        )
        .await
        .unwrap();
    let (st, _, body) = read_json(resp).await;
    assert_eq!(st, StatusCode::OK, "code-only request failed: {body}");
    assert_ne!(body["choices"][0]["finish_reason"], "tool_calls");
    assert!(
        body["choices"][0]["message"]["tool_calls"].is_null(),
        "code-only lane must not emit tool_calls: {body}"
    );

    // 2. Explicit tool_choice: "none" with tools present -> also never emits tool_calls
    let none_tools_req = json!({
        "messages": [{"role": "user", "content": "Return raw Rust code only"}],
        "tools": [{"type": "function", "function": {"name": "read_file"}}],
        "tool_choice": "none",
        "record_dflash": false,
        "stream": false
    });
    let resp = app
        .clone()
        .oneshot(
            Request::post("/v1/chat/completions")
                .header(header::CONTENT_TYPE, "application/json")
                .body(Body::from(none_tools_req.to_string()))
                .unwrap(),
        )
        .await
        .unwrap();
    let (st, _, body) = read_json(resp).await;
    assert_eq!(st, StatusCode::OK, "tool_choice=none request failed: {body}");
    assert_ne!(body["choices"][0]["finish_reason"], "tool_calls");
    assert!(
        body["choices"][0]["message"]["tool_calls"].is_null(),
        "tool_choice=none must suppress tool_calls: {body}"
    );

    // 3. /v1/fork_batch accepts record_dflash: false cleanly
    let fb_req = json!({
        "prefix_messages": [{"role": "user", "content": "Shared context"}],
        "record_dflash": false,
        "lanes": [{"id": "l0", "prompt": "Code only"}]
    });
    let resp = app
        .clone()
        .oneshot(
            Request::post("/v1/fork_batch")
                .header(header::CONTENT_TYPE, "application/json")
                .body(Body::from(fb_req.to_string()))
                .unwrap(),
        )
        .await
        .unwrap();
    let (st, _, body) = read_json(resp).await;
    assert_eq!(st, StatusCode::OK, "fork_batch with record_dflash=false failed: {body}");
    assert_ne!(body["lanes"][0]["finish_reason"], "tool_calls");

    // 4. /v1/kv-cache exposes l2_capsules and l2_hits counters
    let resp = app
        .clone()
        .oneshot(Request::get("/v1/kv-cache").body(Body::empty()).unwrap())
        .await
        .unwrap();
    let (st, _, kv) = read_json(resp).await;
    assert_eq!(st, StatusCode::OK);
    assert!(kv["l2_capsules"].is_u64(), "expected l2_capsules in /v1/kv-cache: {kv}");
    assert!(kv["l2_hits"].is_u64(), "expected l2_hits in /v1/kv-cache: {kv}");
}

/// `think_repeat_close` end to end over HTTP: off by default, on per request, per lane or per
/// server, and always losing to a smaller explicit budget.
#[tokio::test]
async fn think_repeat_close_is_opt_in_per_request_and_per_server() {
    // Ten two-token "hello world"s: 20 reasoning tokens. A 2-token loop closes at 10 + 2 * 2 = 14.
    let script = Arc::new(|_: &ScheduledRequest, tok: &TekkenTokenizer| -> Vec<u32> {
        let mut out = vec![tok.special.think];
        out.extend(tok.encode_ordinary("hello world").repeat(10));
        out.push(tok.special.think_end);
        out.extend(tok.encode_ordinary("def"));
        out.push(tok.special.eos);
        out
    });
    let app = |server_default: bool| {
        let tok = Arc::new(TekkenTokenizer::synthetic_v15());
        let sched = Arc::new(SchedulerHandle::spawn_mock(
            NemoChonkConfig::default(), tok, mock_catalog(), 4, 32768, 3, Some(script.clone()),
        ));
        let backend = ChonkBackend::new("m".into(), 1024, ReasoningEffort::Low, None, sched)
            .with_think_repeat_close(server_default);
        build_chonk_router(Arc::new(backend), None)
    };
    let post = |app: axum::Router, uri: &'static str, body: Value| async move {
        let req = Request::builder()
            .method(Method::POST)
            .uri(uri)
            .header(header::CONTENT_TYPE, "application/json")
            .body(Body::from(body.to_string()))
            .unwrap();
        let (status, _, body) = read_json(app.oneshot(req).await.unwrap()).await;
        assert_eq!(status, StatusCode::OK, "{body}");
        body
    };
    let messages = json!([{"role": "user", "content": "go"}]);
    let cases = [
        (false, json!({}), 20),
        (false, json!({"think_repeat_close": true}), 14),
        (false, json!({"chat_template_kwargs": {"think_repeat_close": true}}), 14),
        (false, json!({"think_repeat_close": true, "max_thinking_tokens": 5}), 5),
        (false, json!({"think_repeat_close": true, "max_thinking_tokens": 19}), 14),
        (true, json!({}), 14),
        (true, json!({"think_repeat_close": false}), 20),
    ];
    for (server_default, extra, want) in cases {
        let mut body = json!({"messages": messages, "stream": false});
        body.as_object_mut().unwrap().extend(extra.as_object().unwrap().clone());
        let out = post(app(server_default), "/v1/chat/completions", body).await;
        let got = &out["usage"]["completion_tokens_details"]["reasoning_tokens"];
        assert_eq!(got, want, "server_default={server_default} {extra}");
        let text = out["choices"][0]["message"]["content"].as_str().unwrap();
        assert!(text.ends_with("def"), "{extra}: {text}");
    }

    let (_, _, health) = read_json(
        app(true)
            .oneshot(Request::builder().uri("/health").body(Body::empty()).unwrap())
            .await
            .unwrap(),
    )
    .await;
    assert_eq!(health["think_repeat_close"], true);

    // Fork lanes: a lane's own setting wins over the batch's.
    let fork = json!({
        "prefix_messages": messages,
        "reasoning_effort": "low",
        "think_repeat_close": true,
        "lanes": [{"id": "a", "prompt": "x"}, {"id": "b", "prompt": "y", "think_repeat_close": false}]
    });
    let out = post(app(false), "/v1/fork_batch", fork).await;
    let lens: Vec<usize> = out["lanes"].as_array().unwrap().iter()
        .map(|l| l["reasoning_content"].as_str().or(l["reasoning"].as_str()).unwrap_or("").len())
        .collect();
    assert_eq!(lens, vec![7 * "hello world".len(), 10 * "hello world".len()], "{out}");
}
