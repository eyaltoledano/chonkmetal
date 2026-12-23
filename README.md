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
  - **Fused GDP Megakernel + ReplaySSM + Mixer/MoE Overlap**: single-dispatch `gdp_fused_core_decode` (`17 KB` SMEM, zero intermediate device bounces, bit-exact `0.000000` layer parity), read-only `ReplaySSM` during verify (`-96` barriers and `11x` less snapshot HBM), and Shortcut LatentMoE overlapped directly with GDP and DSA mixers (both chain and tree verify)
  - **Apple Neural Engine (`_ANEClient`) Prefill Acceleration + Metal 3.2 Prefill Kernels**: 1-Phase Shortcut-MoE ANE prefill engine (`IOSurface` + `MTLSharedEvent` overlap across all 40 layers, zero weight changes), unlimited-`M` `moe_coalesce_experts` prefill bucketing, register-resident-Q `BK=32` MQA (`dsa_paged_attention_mqa16_bk32`), `simdgroup_matrix` (`steel64x64` / `quad_steel64x64`) GEMMs, and `32x32` tiled Lightning Indexer
  - **Full Speculative Acceptance Stack**:
    - Native MTP prompt priming and lossless multi-step verification (greedy and stochastic) with fused 1-CB async commit + MTP KV prime (`2` Metal CBs/round, `commandBufferWithUnretainedReferences`)
    - Native pure-Rust Metal 3.2 `DFlash2` + `Tree-DFlash2` 5-layer block-diffusion drafter (`--drafter <DIR>`) with target block-readout tap absorption (`[0, 10, 19, 29, 39]`), 4-row cooperative-tile ring GQA attention (`16x` less drafter KV HBM bandwidth at 6K to 45K context), GPU `CandidateSelector` tree walk (`up to 16 nodes`), concurrency-adaptive multi-lane batched DFlash2 (`B=2..=4`), automatic MTP prefill/KV skip when active, and exact greedy/stochastic verification (`0` parity mismatches)
    - Constant-B adaptive 2-branch speculative tree (`M=4`, 1-pass `top2_margin_argmax` gate) recovering extra acceptance on uncertain step-1 drafts at zero extra verify width
    - Lossless coding-vocabulary shortlist option for SLC-hot MTP and DFlash2 drafting while trunk verification runs full 262,144 vocabulary
    - Wide `M=32` `BurstEdit` `SuffixDrafter` (up to `31` verbatim draft tokens, AIMD window adaptation, OpenAI `prediction` buffer support) + 16-node branching `SpecTree`
    - Multi-lane `B=2..=4` lockstep speculative verification with 1-CB fused multi-lane commit + prime
    - Optional `--turbo` (`CHONKMETAL_SAFE_HIGH_K=10,4,3,2`) distance-decaying draft MoE routing (exact top-10 on anchor token; clearly opt-in and separate from exact lossless default)
    - Hot-reloadable learned drafter (`--drafter`) and online acceptance trace recording (`--trace-out`)
- **Instant `<1ms` Zero-Copy GPU Prefix Forking & Multi-Turn Prefix Caching**:
  - Atomic copy-on-write refcounted paged DSA KV + Lightning Indexer cache (`64` tokens/page, `11.25 KB/token` across all 9 attention layers) shares all full prefix pages with O(1) refcount retains (`0` bytes copied) + single COW tail page blit
  - Single batched `MTLBlitCommandEncoder` clones all 32 GDP recurrent states (`28.4 MB` total, `<0.1 ms` GPU DMA on M4 Max)
  - Automatic prompt-end checkpointing and exact-match prefix reuse across multi-turn chats with thinking and tool-call turns
  - Disk-backed L2 prefix cache (`~/.cache/chonkmetal/l2_prefix/*.ckl2`, 4 GiB LRU): automatically persists reusable system + tool prefixes and explicit `cache_history: true` multi-turn checkpoints (full GDP + paged DSA KV/indexer + DFlash2 rings), restoring 5.5K-token sessions in `~75 to 100 ms` across RAM eviction or server restarts (`55x to 73x` faster than cold prefill)
- **4-Way Blended LoRA (`max_blend_slots: 4`)**:
  - Per-lane SGMV LoRA on KV-invariant projections (`o_proj`, `shared_experts.{w1,w2}`, `routed_expert_up_proj`)
  - Simultaneous multi-adapter weighted blends across concurrent `/v1/fork_batch` lanes plus phase-gated `think_lora_scale`
- **Pure-Rust Mistral v15 Tekken Tokenizer & Protocol**:
  - Native `tekken.json` BPE tokenizer (262,144 vocab, 1,000 control/special tokens)
  - Mistral v15 turn sanitization, hard `[THINK]` / `[/THINK]` budget enforcement, and structured `[TOOL_CALLS]` parsing resilient to tool markers inside code blocks
- **Standalone OpenAI + `para-core` HTTP Contract**:
  - `/health`, `/v1/models`, `/v1/chat/completions` (streaming SSE + instant cancel + non-streaming), `/v1/fork_batch`, `/v1/fork_batch/continue`, `/v1/prefixes`, `/v1/traces`, `/v1/drafter/reload`, `/adapters`, `/adapters/reload`, `/metrics`, `/v1/kv-cache`, `/config/*`, plus constant-time Bearer / `x-api-key` auth

## Benchmarks (Apple M4 Max, 128 GB, 546 GB/s)

Measured head-to-head on the exact same `NemoChonk-Nano-95B-A7B-Preview-Q4-MXFP4-MTP-MLX` checkpoint (`temperature=0`, `reasoning_effort=low`, `--no-cache` cold prefill) against `oMLX v0.8.8` (with PR #6729 + Lightning MTP):

| Metric | `llama.cpp` (Q8_0 GGUF) | `oMLX v0.8.8` (Q4 MLX) | `chonkmetal` (Exact Lossless) | `chonkmetal --turbo` (Opt-in) |
| --- | ---: | ---: | ---: | ---: |
| Solo Coding Median (4-probe) | 57.4 tok/s | 100.7 tok/s | **122.6 tok/s** (`135.6` peak, `+22%`) | 138.8 tok/s (`153.8` peak) |
| Solo Coding Median (5-probe) | n/a | 104.0 tok/s | **116.3 tok/s** (`+12%`) | n/a |
| Code Edit (`BurstEdit M=32` + MTP-3) | n/a | 129.7 tok/s (`9.46 s`) | **205.9 tok/s** (`4.17 s`, `8.86x` AL, `+59%`) | 210.9 tok/s (`8.46x` AL) |
| 4-Lane Shared Prefix Fork (`3.6K`) | 63.2 tok/s | n/a | **193.1 tok/s** decode (`0.32 ms` GPU fork) | 197.6 tok/s |
| 4-Lane Steady Parallel (`1,024` tok) | 76.8 tok/s | 118.6 tok/s (`32.1/lane`) | **259.3 tok/s** (`65.8/lane`, `2.19x` oMLX) | 246.7 tok/s (`62.4/lane`) |
| 8-Lane Steady Parallel (`2,048` tok) | 100.4 tok/s | 171.2 tok/s (`23.5/lane`) | **290.4 tok/s** (`36.3/lane`, `1.70x` oMLX) | 308.4 tok/s (`38.6/lane`) |
| Cold Prefill (`3.6K` tok) | ~310 tok/s | 622.0 tok/s (`5.85 s`) | **1,038.3 tok/s** (`3.57 s`, `+67%`) | n/a |
| Cold Prefill (`8K` tok) | n/a | 672.6 tok/s (`12.92 s`) | **1,052.1 tok/s** (`8.37 s`, `+56%`) | n/a |
| Cold Prefill (`16K` tok) | n/a | 683.2 tok/s (`25.40 s`) | **1,076.6 tok/s** (`16.31 s`, `+58%`) | n/a |
| Cold Prefill (`28K` / `30.7K` tok) | n/a | 670.1 tok/s (`45.29 s`) | **1,087.2 tok/s** (`28.24 s`, `+62%`) | n/a |
| Long-Context Recall (real code, 64K to 523K) | n/a | n/a | **12/12 exact** (`63.0 GB` RAM at 523K) | n/a |
| Multi-Turn Prefix Cache Hit (9.2K prompt) | n/a | n/a | **99.4% to 99.7%** (`14x` to `21x` faster TTFT) | n/a |

> **Exact Lossless vs `--turbo` vs Coding DFlash2 (`--drafter`):** Default `chonkmetal` (native MTP-3 + lossless 16K coding shortlist + BurstEdit + Apple Neural Engine prefill) is 100% exact lossless (token-identical greedy parity vs unfused serial M=1). Adding the coding-specialized [`sh0wie/NemoChonk-Nano-95B-A7B-DFlash2-Code`](https://huggingface.co/sh0wie/NemoChonk-Nano-95B-A7B-DFlash2-Code) drafter (`--drafter <DIR>`, default `TREE_6` / 5 drafted nodes) stays 100% lossless (`0` greedy parity mismatches) while pushing solo Rust coding to **`136.6 tok/s`** (`2.95x` AL on `TREE_6`, `3.26x` AL on `TREE_8`, beating stock TensorFold DFlash2 across every tree width), beating native MTP-3 by `+8.3%` median (`+12.8%` peak) on matched 4-slot solo coding, and raising acceptance on unseen multi-turn coding repositories by `+18.7%` (`2.87x -> 3.40x` `TREE_8` AL). Opt-in `--turbo` (`SafeHighK 10/4/3/2` on speculative draft rows while keeping anchor token `m=0` exact top-10) trades slight draft approximation for higher solo throughput and is disabled by default.

## Source Layout

| File | Responsibility |
| --- | --- |
| `crates/para-core/` | Vendored Apache-2.0 OpenAI + `/v1/fork_batch` wire protocol, Axum SSE server, prefix handles, suffix drafter |
| `src/config.rs` | `config.json` / `params.json` parser, `hybrid_layer_pattern`, dynamic & per-layer REAP-Flex `layer_num_experts`, mixed quantization map |
| `src/safetensors.rs` | Zero-copy `memmap2` sharded safetensors reader & Metal page-aligned `wrap_no_copy` |
| `src/weights.rs` | NemoChonk MLX weight loader + bit-exact MXFP4 (E2M1/UE8M0) & affine Q4/Q6/Q8 g64 CPU reference dequantizers |
| `src/tekken.rs` | Pure-Rust Mistral Tekken v15 BPE tokenizer & incremental UTF-8 streaming decoder |
| `src/chat_protocol.rs` | Mistral v15 turn sanitizer, prompt renderer, `[THINK]` budget state machine, `[TOOL_CALLS]` parser |
| `src/speculate.rs` | 16-node `SpecTree`, lossless greedy + `T > 0` tree/chain/Leviathan verifiers, CPU reference Tree-GDP / Tree-DSA / Coalesced MXFP4 MoE |
| `src/drafter.rs` | Hot-reloadable learned drafter state + `TraceRecorder` ring buffer & JSONL logger |
| `src/dflash2.rs` / `src/dflash2.metal` | Native pure-Rust Metal 3.2 5-layer `DFlash2` + `Tree-DFlash2` drafter (`CandidateSelector` tree walk, hybrid sliding/global KV rings, target tap absorption, in-place KV-invariant LoRA folding) |
| `src/dflash2_replay.rs` | Opt-in bounded circular `.df2span` tap replay recorder (`--replay-dir` / `POST /config/dflash-record`) for local drafter LoRA adaptation |
| `tools/train_dflash2_lora.py` | Zero-95B-RAM local Apple Silicon MLX rank-16 KV-invariant LoRA trainer (~3.6 GB RSS, <60s) with whole-span holdout promotion gate & live `/v1/drafter/reload` |
| `build.rs` / `src/ane.rs` / `src/chonk_ane_bridge.{h,m}` | Native Apple Neural Engine (`_ANEClient` + `IOSurface` + `MTLSharedEvent`) 1-Phase Shortcut-MoE prefill bridge |
| `src/kernels.metal` | Complete Metal 3.2 MSL shader library |
| `src/metal.rs` | `objc2-metal` 3.2 runtime, compute passes + indirect dispatch, hardware blit encoders, pipeline cache |
| `src/state.rs` / `src/l2_prefix.rs` | Atomic COW refcounted paged DSA KV/indexer pool, compact GDP recurrent states, `<1ms` zero-copy prefix fork, and disk-backed L2 `.ckl2` prefix capsule index & LRU cache |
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

Works with any OpenAI-compatible client (curl, OpenCode, Codex, Claude Code via `hmlx`, or Paracode). For `REAP-384-Flex`, pass `--model /path/to/NemoChonk-Nano-95B-A7B-Preview-REAP-384-Flex-Q4-MXFP4-MTP-MLX` with no extra flags. For the coding-specialized lossless DFlash2 drafter, add `--drafter /path/to/NemoChonk-Nano-95B-A7B-DFlash2-Code` (omit `--no-tree-spec` to enable default `TREE_6` tree drafting).

## Online Local-Repo DFlash2 LoRA Adaptation

`chonkmetal` supports zero-95B-RAM local drafter specialization (matching `paracode`'s drafter Dreaming contract):

1. Capture bounded `.df2span` tap spans live with `--replay-dir ~/.cache/chonkmetal/dflash_replay` (or toggle live via `POST /config/dflash-record {"enabled": true}`). Disabled by default with zero runtime overhead.
2. Train a rank-16 KV-invariant LoRA (~9.3 MB BF16, 25 modules across 5 layers, leaving `fc`/`k_proj`/`v_proj` untouched) locally on Apple Silicon MLX (~3.6 GB peak RSS while `chonkmetal` stays live):
   ```bash
   python tools/train_dflash2_lora.py \
     --replay-dir ~/.cache/chonkmetal/dflash_replay \
     --model-dir /path/to/NemoChonk-Nano-95B-A7B-Preview-Q4-MXFP4-MTP-MLX \
     --dflash-dir /path/to/NemoChonk-Nano-95B-A7B-DFlash2-Code \
     --out ~/.chonkmetal/drafter/active.safetensors \
     --promote-url http://127.0.0.1:8080
   ```
3. Hot-reload via `POST /v1/drafter/reload {"path": "..."}` (~350 ms in-place fold into `Q4_G64` Metal buffers, `0.00 ms` runtime overhead, `kv_modified=false` preserves active KV rings) or revert cleanly to base weights with `{"path": "base"}` (~220 ms). Pass `--drafter-lora <PATH>` on startup to fold immediately.

## License

Apache License 2.0. See [LICENSE](LICENSE).
