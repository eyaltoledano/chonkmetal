# `chonkmetal`

A clean-slate, pure Rust + Metal 3.2 inference engine for **Mistral 5 Nano (`NemoChonk-Nano-95B-A7B-Preview`)** on Apple Silicon. Runs standalone as an OpenAI-compatible HTTP server, integrates natively with `hmlx`, and implements the full `para-core` parallel prefix-forking and LoRA blending contract for Paracode.

## Highlights

- **Standalone Zero-Copy MLX Checkpoint Loading (`memmap2` + `MTLBuffer` no-copy)**:
  Loads published MLX safetensors checkpoints directly with zero weight conversion or RAM duplication:
  - `Q4/Q6/Q8-MXFP4-MTP-MLX` (4/6/8-bit affine `group_size=64` dense trunk + untouched native MXFP4 `group_size=32` routed experts + native MTP)
  - `REAP-448`, `REAP-384`, and **`REAP-384-Flex`** (native per-layer non-uniform expert counts via `layer_num_experts` + full 512-expert MTP preservation)
  - Mixed/hybrid trunk quantization maps and unquantized BF16 reference checkpoints
- **Exact NemoChonk-Nano-95B-A7B Architecture in Metal 3.2 (`MTLLanguageVersion3_2`, runtime-compiled, zero `xcrun` build dependency)**:
  - **40 trunk blocks** parsed from `hybrid_layer_pattern`: **32 GDP** (Gated DeltaNet with 3 Householder updates per token on compact `[24, 64, 128]` FP32 states, 50% smaller than padded square states) + **8 DSA** (NoPE MQA `16Q / 1KV, head_dim=256` with LayerNorm Lightning Indexer top-2048 sparse attention), **4 dense FFN** + **28 LatentMoE** layers (`top_k=10`, `NORMALIZED_SIGMOID` + `router_biases`, `routed_scale=3.16`, `squared_relu_tanh_clamp(16.0)`, latent dim `768`, hidden `4096`)
  - **3-stream Wide Residual hyper-connections** (`read_weight = sigmoid`, `write_weight = 2*sigmoid`, diagonal `retain_weight = 1 - max_forget * sigmoid(-x)`) with fused `wide_res_read_rmsnorm_dual`
  - **Expert-Coalesced Native MXFP4 `switch_mlp` kernels** with GPU bucketing (`moe_coalesce_experts` + indirect dispatch) loading each unique MXFP4 expert matrix once from HBM across batched rows, register E2M1 LUT + UE8M0 scaling, and deterministic FP32 top-k reduction
  - **SIMD-Tiled Q4/Q6/Q8 GEMMs**: `simdgroup_matrix` (`steel64x64` / `quad_steel64x64`) prefill kernels and SRAM-tiled `uint2` decode kernels
  - **Full Speculative Acceptance Stack**:
    - Native MTP prompt priming and lossless multi-step verification (greedy and stochastic)
    - Lossless coding-vocabulary shortlist option for SLC-hot MTP drafting while trunk verification runs full 262,144 vocabulary
    - 8-node branching `SpecTree` + 12-token `SuffixDrafter` hybrid escalation
    - Multi-lane lockstep speculative verification with per-lane partial rollback
    - Hot-reloadable learned drafter (`--drafter`) and online acceptance trace recording (`--trace-out`)
- **Instant `<1ms` Zero-Copy GPU Prefix Forking & Multi-Turn Prefix Caching**:
  - Atomic copy-on-write refcounted paged DSA KV + Lightning Indexer cache (`64` tokens/page, `11.25 KB/token` across all 9 attention layers) shares all full prefix pages with O(1) refcount retains (`0` bytes copied) + single COW tail page blit
  - Single batched `MTLBlitCommandEncoder` clones all 32 GDP recurrent states (`28.4 MB` total, `<0.1 ms` GPU DMA on M4 Max)
  - Automatic prompt-end checkpointing and exact-match prefix reuse across multi-turn chats with thinking and tool-call turns
- **4-Way Blended LoRA (`max_blend_slots: 4`)**:
  - Per-lane SGMV LoRA on KV-invariant projections (`o_proj`, `shared_experts.{w1,w2}`, `routed_expert_up_proj`)
  - Simultaneous multi-adapter weighted blends across concurrent `/v1/fork_batch` lanes plus phase-gated `think_lora_scale`
- **Pure-Rust Mistral v15 Tekken Tokenizer & Protocol**:
  - Native `tekken.json` BPE tokenizer (262,144 vocab, 1,000 control/special tokens)
  - Mistral v15 turn sanitization, hard `[THINK]` / `[/THINK]` budget enforcement, and structured `[TOOL_CALLS]` parsing resilient to tool markers inside code blocks
- **Standalone OpenAI + `para-core` HTTP Contract**:
  - `/health`, `/v1/models`, `/v1/chat/completions` (streaming SSE + instant cancel + non-streaming), `/v1/fork_batch`, `/v1/fork_batch/continue`, `/v1/prefixes`, `/v1/traces`, `/v1/drafter/reload`, `/adapters`, `/adapters/reload`, `/metrics`, `/v1/kv-cache`, `/config/*`, plus constant-time Bearer / `x-api-key` auth

## Benchmarks (Apple M4 Max, 128 GB, 546 GB/s)

Measured on `NemoChonk-Nano-95B-A7B-Preview-Q4-MXFP4-MTP-MLX` (`temperature=0`, `reasoning_effort=low`, native depth-3 MTP + lossless 16K shortlist + coding trie; `4/5` coding canary parity with stock `oMLX`):

| Metric | `llama.cpp` (Q8_0 GGUF) | `oMLX` (Q4 MLX) | `chonkmetal` (Q4 MLX) |
| --- | ---: | ---: | ---: |
| Solo Coding Median (4-probe) | 57.4 tok/s | 81.4 tok/s | **113.2 tok/s** |
| Solo Coding Peak | ~65 tok/s | 96.2 tok/s | **119.4 tok/s** |
| Code Edit (`SuffixDrafter` + MTP-3) | n/a | n/a | **171.2 tok/s** (`7.16x` AL) |
| 3.6K Prompt Prefill | ~310 tok/s | ~490 tok/s | **841 tok/s** (`4.28 s`) |
| 4-Lane Shared Prefix Decode (`<1ms` GPU fork) | 63.2 tok/s | n/a | **136.0 tok/s** |
| 4-Lane Steady Parallel | 76.8 tok/s | n/a | **193.0 tok/s** (`48.4/lane`) |
| 8-Lane Steady Parallel | 100.4 tok/s | n/a | **289.0 tok/s** (`36.2/lane`) |
| Multi-Turn Prefix Cache Hit (9.2K prompt) | n/a | n/a | **99.4% to 99.7%** (`14x` to `21x` faster TTFT) |

## Source Layout

| File | Responsibility |
| --- | --- |
| `crates/para-core/` | Vendored Apache-2.0 OpenAI + `/v1/fork_batch` wire protocol, Axum SSE server, prefix handles, suffix drafter |
| `src/config.rs` | `config.json` / `params.json` parser, `hybrid_layer_pattern`, dynamic & per-layer REAP-Flex `layer_num_experts`, mixed quantization map |
| `src/safetensors.rs` | Zero-copy `memmap2` sharded safetensors reader & Metal page-aligned `wrap_no_copy` |
| `src/weights.rs` | NemoChonk MLX weight loader + bit-exact MXFP4 (E2M1/UE8M0) & affine Q4/Q6/Q8 g64 CPU reference dequantizers |
| `src/tekken.rs` | Pure-Rust Mistral Tekken v15 BPE tokenizer & incremental UTF-8 streaming decoder |
| `src/chat_protocol.rs` | Mistral v15 turn sanitizer, prompt renderer, `[THINK]` budget state machine, `[TOOL_CALLS]` parser |
| `src/speculate.rs` | 8-node `SpecTree`, lossless greedy + `T > 0` tree/chain/Leviathan verifiers, CPU reference Tree-GDP / Tree-DSA / Coalesced MXFP4 MoE |
| `src/drafter.rs` | Hot-reloadable learned drafter state + `TraceRecorder` ring buffer & JSONL logger |
| `src/kernels.metal` | Complete Metal 3.2 MSL shader library |
| `src/metal.rs` | `objc2-metal` 3.2 runtime, compute passes + indirect dispatch, hardware blit encoders, pipeline cache |
| `src/state.rs` | Atomic COW refcounted paged DSA KV/indexer pool, compact GDP recurrent states, `<1ms` zero-copy prefix fork |
| `src/lora.rs` | Adapter loader, 4-way blend parser, per-lane SGMV Metal dispatcher |
| `src/model.rs` | 40-layer trunk + MTP forward pass, rollback/compaction, sampler |
| `src/scheduler.rs` | Continuous-batching multi-slot scheduler, multi-turn prefix cache, suffix + tree + multi-lane spec, CPU mock |
| `src/server.rs` | `para-core::ParaBackend` implementation, `/v1/prefixes`, `/v1/traces`, `/v1/drafter/reload`, constant-time auth & redaction |
| `src/main.rs` | CLI (`serve`, `inspect`, `generate`, `bench`, `parity`) |

## Build & Verification

```bash
# Run full CPU-only unit + para-core HTTP conformance tests (zero GPU calls)
cargo test --release --offline

# Build optimized release binary (zero warnings)
RUSTFLAGS="-D warnings" cargo build --release --offline

# Pure-CPU checkpoint inspection (zero Metal allocation)
./target/release/chonkmetal inspect --model /path/to/NemoChonk-Nano-95B-A7B-Preview-Q4-MXFP4-MTP-MLX
```

## Running Standalone

```bash
./target/release/chonkmetal serve \
  --model /path/to/NemoChonk-Nano-95B-A7B-Preview-Q4-MXFP4-MTP-MLX \
  --host 127.0.0.1 \
  --port 8080 \
  --slots 4 \
  --context 32768 \
  --mtp-depth 3 \
  --no-tree-spec \
  --reasoning-effort low
```

Works with any OpenAI-compatible client (curl, OpenCode, Codex, Claude Code via `hmlx`, or Paracode). For `REAP-384-Flex`, pass `--model /path/to/NemoChonk-Nano-95B-A7B-Preview-REAP-384-Flex-Q4-MXFP4-MTP-MLX` with no extra flags.

## License

Apache License 2.0. See [LICENSE](LICENSE).
