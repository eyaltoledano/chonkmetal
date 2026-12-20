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
  - **Expert-Coalesced Native MXFP4 `switch_mlp` kernels** with GPU bucketing (`moe_coalesce_experts` + indirect dispatch), zero-spill `template<CNT>` coalesced decode tiles (`M <= 12`, 0 B SRAM, 0 barriers, up to `494 GB/s`), register E2M1 LUT + UE8M0 scaling, and deterministic FP32 top-k reduction + RMSNorm
  - **Fused GDP Megakernel + ReplaySSM + Mixer/MoE Overlap**: single-dispatch `gdp_fused_core_decode` (`17 KB` SMEM, zero intermediate device bounces, bit-exact `0.000000` layer parity), read-only `ReplaySSM` during verify (`-96` barriers and `11x` less snapshot HBM), and Shortcut LatentMoE overlapped directly with GDP and DSA mixers
  - **SIMD-Tiled Q4/Q6/Q8 GEMMs**: `simdgroup_matrix` (`steel64x64` / `quad_steel64x64`) prefill kernels, `sg8` + `uint2` decode kernels, and `32x32` tiled Lightning Indexer + `mqa16_flash` online-softmax attention
  - **Full Speculative Acceptance Stack**:
    - Native MTP prompt priming and lossless multi-step verification (greedy and stochastic) with fused 1-CB async commit + MTP KV prime (`2` Metal CBs/round, `commandBufferWithUnretainedReferences`)
    - Constant-B adaptive 2-branch speculative tree (`M=4`, 1-pass `top2_margin_argmax` gate) recovering extra acceptance on uncertain step-1 drafts at zero extra verify width
    - Lossless coding-vocabulary shortlist option for SLC-hot MTP drafting while trunk verification runs full 262,144 vocabulary
    - Wide `M=32` `BurstEdit` `SuffixDrafter` (up to `31` verbatim draft tokens, AIMD window adaptation, OpenAI `prediction` buffer support) + 8-node branching `SpecTree`
    - Multi-lane `B=2..=4` lockstep speculative verification with 1-CB fused multi-lane commit + prime
    - Optional `--turbo` (`CHONKMETAL_SAFE_HIGH_K=10,4,3,2`) distance-decaying draft MoE routing (exact top-10 on anchor token; clearly opt-in and separate from exact lossless default)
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

Measured on `NemoChonk-Nano-95B-A7B-Preview-Q4-MXFP4-MTP-MLX` (`temperature=0`, `reasoning_effort=low`, native depth-3 MTP + lossless 16K shortlist + coding trie; `4/5` coding canary parity with stock `oMLX`, single authoritative lossless run in `research/live_m4max_mp7_final.json`):

| Metric | `llama.cpp` (Q8_0 GGUF) | `oMLX` (Q4 MLX) | `chonkmetal` (Exact Lossless) | `chonkmetal --turbo` (Opt-in) |
| --- | ---: | ---: | ---: | ---: |
| Solo Coding Median (4-probe) | 57.4 tok/s | 81.4 tok/s | **123.1 tok/s** (`2.47x` AL) | 138.8 tok/s (`2.44x` AL) |
| Solo Coding Peak | ~65 tok/s | 96.2 tok/s | **139.5 tok/s** (`2.70x` AL) | 153.8 tok/s (`2.70x` AL) |
| Code Edit (`BurstEdit M=32` + MTP-3) | n/a | n/a | **189.8 tok/s** (`8.77x` AL) | 210.9 tok/s (`8.46x` AL) |
| 3.6K Prompt Prefill | ~310 tok/s | ~490 tok/s | **821 tok/s** (`4.39 s`) | 912 tok/s (`3.95 s`) |
| 4-Lane Shared Prefix Decode (`0.38 ms` GPU fork) | 63.2 tok/s | n/a | **199.2 tok/s** | 197.6 tok/s |
| 4-Lane Steady Parallel | 76.8 tok/s | n/a | **251.4 tok/s** (`63.5/lane`) | 246.7 tok/s (`62.4/lane`) |
| 8-Lane Steady Parallel | 100.4 tok/s | n/a | **282.7 tok/s** (`35.4/lane`) | 308.4 tok/s (`38.6/lane`) |
| Long-Context Recall (real code, 64K to 523K) | n/a | n/a | **12/12 exact** (`63.0 GB` RAM at 523K) | n/a |
| Multi-Turn Prefix Cache Hit (9.2K prompt) | n/a | n/a | **99.4% to 99.7%** (`14x` to `21x` faster TTFT) | n/a |

> **Exact Lossless vs `--turbo`:** Default `chonkmetal` is 100% exact lossless (`4/5` coding canary parity with stock `oMLX`, 32/32 token-identical greedy parity vs unfused serial M=1). Opt-in `--turbo` (`SafeHighK 10/4/3/2` on speculative draft rows while keeping anchor token `m=0` exact top-10) scored `3/5` on the 5-probe coding canary in `research/live_m4max_mp7_turbo.json` and is disabled by default.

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
