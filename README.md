# `chonkmetal`

A clean-slate, pure Rust + Metal 3.2 inference engine for **Mistral 5 Nano (`NemoChonk-Nano-95B-A7B-Preview`)** on Apple Silicon. Runs standalone as an OpenAI-compatible HTTP server, integrates natively with `hmlx`, and implements the full `para-core` parallel prefix-forking and 4-way LoRA blending contract for Paracode.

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
  - **Fused GDP Megakernel + ReplaySSM + Cooperative Split-K Tree DSA + Mixer/MoE Overlap**: single-dispatch `gdp_fused_core_decode` (`17 KB` SMEM, zero intermediate device bounces, bit-exact `0.000000` layer parity), read-only `ReplaySSM` during verify (`-96` barriers and `11x` less snapshot HBM), cooperative 4-row SRAM Split-K tree attention (`dsa_paged_attention_tree_split_r4` + merge), and Shortcut LatentMoE overlapped directly with GDP and DSA mixers
  - **Apple Neural Engine (`_ANEClient`) Prefill Acceleration + Idle Boot Warmup**: 1-Phase Shortcut-MoE ANE prefill engine (`IOSurface` + `MTLSharedEvent` overlap across all 40 layers, zero weight changes), automatic `1024+256`-token idle boot prefill warmup (`~2.0s` right after HTTP bind, toggleable via `CHONKMETAL_WARMUP_PREFILL=0`), unlimited-`M` `moe_coalesce_experts` prefill bucketing, register-resident-Q `BK=32` MQA, `simdgroup_matrix` (`steel64x64` at `M >= 48` / `quad_steel64x64`) GEMMs, and `32x32` tiled Lightning Indexer
  - **Full Speculative Acceptance Stack**:
    - Native MTP prompt priming and lossless multi-step verification (greedy and stochastic) with fused 1-CB async commit + MTP KV prime (`2` Metal CBs/round, `commandBufferWithUnretainedReferences`)
    - Native pure-Rust Metal 3.2 `DFlash2` + `Tree-DFlash2` 5-layer block-diffusion drafter (`--drafter <DIR>`) with target block-readout tap absorption (`[0, 10, 19, 29, 39]`), 4-row cooperative-tile ring GQA attention with `4096` default global window (`4x` less Layer-4 KV HBM & `+14% to +19%` faster 23K to 45K decode at zero acceptance loss; overridable up to `16384` via `CHONKMETAL_DF2_GLOBAL_WINDOW`), GPU `CandidateSelector` tree walk (`up to 16 nodes`), single-pass batched multi-lane DFlash2 draft + absorb (`B = 2..=4`, `M = B * 16`, up to `173.5 tok/s` bit-exact), automatic MTP prefill/KV skip when active, and exact greedy/stochastic verification (`0` parity mismatches)
    - Constant-B adaptive 2-branch speculative tree (`M=4`, 1-pass `top2_margin_argmax` gate) recovering extra acceptance on uncertain step-1 drafts at zero extra verify width
    - Lossless coding-vocabulary shortlist option for SLC-hot MTP and DFlash2 drafting while trunk verification runs full 262,144 vocabulary
    - Wide `M=32` `BurstEdit` `SuffixDrafter` (up to `31` verbatim draft tokens, AIMD window adaptation, OpenAI `prediction` buffer support) + 16-node branching `SpecTree`
    - Multi-lane `B=2..=4` lockstep speculative verification with 1-CB fused multi-lane commit + prime
    - Optional `--turbo` (`CHONKMETAL_SAFE_HIGH_K=10,4,3,2`) distance-decaying draft MoE routing (exact top-10 on anchor token; clearly opt-in and separate from exact lossless default)
    - Hot-reloadable learned drafter (`--drafter`), KL-anchored local DFlash2 LoRA adaptation (`tools/train_dflash2_lora.py`), per-request replay isolation (`record_dflash: false`), and online acceptance trace recording (`--trace-out`)
- **Instant `<1ms` Zero-Copy GPU Prefix Forking & Multi-Turn L2 Prefix Caching**:
  - Atomic copy-on-write refcounted paged DSA KV + Lightning Indexer cache (`64` tokens/page, `11.25 KB/token` across all 9 attention layers) shares all full prefix pages with O(1) refcount retains (`0` bytes copied) + single COW tail page blit
  - Single batched `MTLBlitCommandEncoder` clones all 32 GDP recurrent states (`28.4 MB` total, `<0.1 ms` GPU DMA on M4 Max)
  - Automatic prompt-end checkpointing and exact-match prefix reuse across multi-turn chats with thinking and tool-call turns
  - Disk-backed L2 prefix cache (`~/.cache/chonkmetal/l2_prefix/*.ckl2`, 4 GiB LRU): automatically persists reusable system + tool prefixes and explicit `cache_history: true` multi-turn checkpoints (full GDP + paged DSA KV/indexer + DFlash2 rings), restoring 5.5K-token sessions in `~75 to 100 ms` across RAM eviction or server restarts (`55x to 73x` faster than cold prefill)
- **4-Way Blended KV-Invariant LoRA (`max_blend_slots: 4`) + Local Pure-MLX 95B Trainer**:
  - Auto-discovers `~/.chonkmetal/adapters/*.safetensors` on startup with live `POST /v1/adapters/reload`
  - Per-lane SGMV LoRA on KV-invariant projections (`linear_attn.o_proj`, `self_attn.o_proj`, `mlp.shared_experts.{w1,w2}`, `mlp.routed_expert_up_proj`) with simultaneous multi-adapter weighted blends across concurrent `/v1/fork_batch` lanes plus phase-gated `think_lora_scale`
  - Includes standalone pure-MLX 2-stage trainer (`tools/train_nano_lora.py`) that streams frozen prefix layers at `~5.4 GiB` peak RSS and trains tail layers with vectorized Schur-block WY GDP-H3 + native differentiable `mx.gather_qmm(..., mode="mxfp4")` + top-32 KL-to-base anchoring at `~16.2 GiB` peak RSS
- **Pure-Rust Mistral v15 Tekken Tokenizer & Protocol**:
  - Native `tekken.json` BPE tokenizer (262,144 vocab, 1,000 control/special tokens)
  - Mistral v15 turn sanitization, hard `[THINK]` / `[/THINK]` budget enforcement, and structured `[TOOL_CALLS]` parsing resilient to tool markers inside code blocks
  - Opt-in `think_repeat_close`: ends `[THINK]` when the reasoning starts repeating itself (off by default, unproven for agent work, see [Limiting Reasoning](#limiting-reasoning))
- **Standalone OpenAI + `para-core` HTTP Contract**:
  - `/health`, `/v1/models`, `/v1/chat/completions` (streaming SSE + instant cancel + non-streaming), `/v1/fork_batch`, `/v1/fork_batch/continue`, `/v1/prefixes`, `/v1/traces`, `/v1/drafter/reload`, `/v1/adapters`, `/v1/adapters/reload`, `/metrics`, `/v1/kv-cache`, `/config/*`, plus constant-time Bearer / `x-api-key` auth

## Benchmarks (Apple M4 Max, 128 GB, 546 GB/s)

### 1. Head-to-Head vs Baselines (Exact Same `Q4-MXFP4-MTP-MLX` Checkpoint)

Measured head-to-head (`temperature=0`, `reasoning_effort=low`, `--no-cache` cold prefill) against `oMLX v0.8.8` (with PR #6729 + Lightning MTP) and `llama.cpp` (Q8_0 GGUF):

| Metric | `llama.cpp` (Q8_0 GGUF) | `oMLX v0.8.8` (Q4 MLX) | `chonkmetal` (Exact Lossless) | `chonkmetal --turbo` (Opt-in) |
| --- | ---: | ---: | ---: | ---: |
| Solo Coding Median (4-probe) | 57.4 tok/s | 100.7 tok/s | **122.6 tok/s** (`135.6` peak, `+22%`) | 138.8 tok/s (`153.8` peak) |
| Solo Coding Median (5-probe) | n/a | 104.0 tok/s | **116.3 tok/s** (`+12%`) | n/a |
| Code Edit (`BurstEdit M=32` + MTP-3) | n/a | 129.7 tok/s (`9.46 s`) | **205.9 tok/s** (`4.17 s`, `8.86x` AL, `+59%`) | 210.9 tok/s (`8.46x` AL) |
| 4-Lane Shared Prefix Fork (`3.6K`) | 63.2 tok/s | n/a | **193.1 tok/s** decode (`0.32 ms` GPU fork) | 197.6 tok/s |
| 4-Lane Steady Parallel (`1,024` tok) | 76.8 tok/s | 118.6 tok/s (`32.1/lane`) | **259.3 tok/s** (`65.8/lane`, `2.19x` oMLX) | 246.7 tok/s (`62.4/lane`) |
| 8-Lane Steady Parallel (`2,048` tok) | 100.4 tok/s | 171.2 tok/s (`23.5/lane`) | **290.4 tok/s** (`36.3/lane`, `1.70x` oMLX) | 308.4 tok/s (`38.6/lane`) |
| Cold Prefill (`5K` tok) | ~310 tok/s | 622.0 tok/s (`3.6K`) | **1,200.9 tok/s** (`4.15 s` warm turn) | n/a |
| Cold Prefill (`16.7K` tok) | n/a | 683.2 tok/s (`16K`) | **1,175.1 tok/s** (`14.25 s`, `+72%`) | n/a |
| Cold Prefill (`31.0K` tok) | n/a | 670.1 tok/s (`30.4K`) | **1,074.8 tok/s** (`28.84 s`, `+60%`) | n/a |
| L2 Disk Prefix Restore (`5.5K` tok) | n/a | n/a | **75 to 100 ms** (`55x to 73x` vs cold) | n/a |
| Long-Context Recall (real code, 64K to 523K) | n/a | n/a | **12/12 exact** (`63.0 GB` RAM at 523K) | n/a |
| Multi-Turn Prefix Cache Hit (9.2K prompt) | n/a | n/a | **99.4% to 99.7%** (`14x` to `21x` faster TTFT) | n/a |

### 2. Coding-Specialized `DFlash2-Code` (`--drafter`, 100% Lossless, `0` Greedy Mismatches)

Adding [`sh0wie/NemoChonk-Nano-95B-A7B-DFlash2-Code`](https://huggingface.co/sh0wie/NemoChonk-Nano-95B-A7B-DFlash2-Code) (`--drafter <DIR>`, default `TREE_6`, `W=4096`, batched multi-lane `M = B * 16`) breaks past the 151 tok/s autoregressive M4 Max bandwidth wall on clean coding tasks while staying 100% lossless:

| Workload (`chonkmetal` + `DFlash2-Code`) | Throughput | Acceptance (AL) | Notes |
| --- | ---: | ---: | --- |
| Structured JSON / TS Code / Reasoning-Low Fix | **151.5 to 181.7 tok/s** | `3.43x to 3.71x` | `162.5 tok/s` 3-probe mean (`0` greedy mismatches) |
| Solo Long-Context Code (`16.7K` prompt, `T=0.0`) | **87.6 tok/s** (`1,175 tok/s` prefill) | `2.91x` | `+18.9%` vs `W=16384` with identical AL & hash |
| Solo Long-Context Code (`31.0K` prompt, `T=0.0`) | **66.2 tok/s** (`1,075 tok/s` prefill) | `2.08x` | `+18.4%` vs `W=16384` (`55.3 tok/s` at `T=0.35`) |
| 2-Lane Parallel Batched DFlash2 (`B=2`, `K=2`) | **154.2 tok/s** (`77.1/lane`) | `2.03x` | `+45.5%` vs unbatched multi-lane (`106.0 tok/s`) |
| 3-Lane Parallel Batched DFlash2 (`B=3`, `K=2`) | **147.1 tok/s** (`49.0/lane`) | `2.11x` | `+16.7%` vs unbatched multi-lane (`126.1 tok/s`) |
| 4-Lane Parallel Batched DFlash2 (`B=4`, `K=1`) | **173.5 tok/s** (`43.4/lane`) | `1.69x` | `+20.8%` vs unbatched multi-lane (`143.6 tok/s`) |
| 2-Lane Parallel LoRA vs Base (`/v1/fork_batch`) | **57.3 vs 56.2 tok/s/lane** | n/a | Zero SGMV latency overhead (`surgical-editor` rank-16) |

> **Exact Lossless vs `--turbo`:** Default `chonkmetal` (native MTP-3 or `--drafter DFlash2-Code` + lossless 16K coding shortlist + BurstEdit + Apple Neural Engine prefill) is 100% exact lossless (token-identical greedy parity vs unfused serial `M=1`). Opt-in `--turbo` (`SafeHighK 10/4/3/2` on speculative draft rows while keeping anchor token `m=0` exact top-10) trades slight draft approximation for higher solo throughput and is disabled by default.

## Source Layout

| File | Responsibility |
| --- | --- |
| `crates/para-core/` | Vendored Apache-2.0 OpenAI + `/v1/fork_batch` wire protocol, Axum SSE server, prefix handles, suffix drafter |
| `src/config.rs` | `config.json` / `params.json` parser, `hybrid_layer_pattern`, dynamic & per-layer REAP-Flex `layer_num_experts`, mixed quantization map |
| `src/safetensors.rs` | Zero-copy `memmap2` sharded safetensors reader & Metal page-aligned `wrap_no_copy` |
| `src/weights.rs` | NemoChonk MLX weight loader + bit-exact MXFP4 (E2M1/UE8M0) & affine Q4/Q6/Q8 g64 CPU reference dequantizers |
| `src/tekken.rs` | Pure-Rust Mistral Tekken v15 BPE tokenizer & incremental UTF-8 streaming decoder |
| `src/chat_protocol.rs` | Mistral v15 turn sanitizer, prompt renderer, `[THINK]` stream with reasoning limits, `[TOOL_CALLS]` parser |
| `src/think_close.rs` | `[THINK]` lifecycle state machine, repeat detector, and the rule for stopping inside a speculative batch |
| `src/speculate.rs` | 16-node `SpecTree`, lossless greedy + `T > 0` tree/chain/Leviathan verifiers, CPU reference Tree-GDP / Tree-DSA / Coalesced MXFP4 MoE |
| `src/drafter.rs` | Hot-reloadable learned drafter state + `TraceRecorder` ring buffer & JSONL logger |
| `src/dflash2.rs` / `src/dflash2.metal` | Native pure-Rust Metal 3.2 5-layer `DFlash2` + `Tree-DFlash2` drafter (`CandidateSelector` tree walk, `4096` ring GQA, batched multi-lane draft/absorb, in-place KV-invariant LoRA folding) |
| `src/dflash2_replay.rs` | Opt-in bounded circular `.df2span` tap replay recorder (`--replay-dir` / `POST /config/dflash-record`, per-request `record_dflash` isolation) |
| `tools/train_dflash2_lora.py` | Zero-95B-RAM local Apple Silicon MLX rank-16 KL-anchored KV-invariant drafter LoRA trainer (`~4.4 GB` RSS) with whole-span holdout promotion gate |
| `tools/train_nano_lora.py` | Standalone pure-MLX 2-stage low-RAM KV-invariant 95B Nano LoRA Instinct trainer (Schur-block WY GDP-H3 + native MXFP4 `gather_qmm`, `5.4 GiB` Stage-1 / `16.2 GiB` Stage-2 RSS) |
| `build.rs` / `src/ane.rs` / `src/chonk_ane_bridge.{h,m}` | Native Apple Neural Engine (`_ANEClient` + `IOSurface` + `MTLSharedEvent`) 1-Phase Shortcut-MoE prefill bridge |
| `src/kernels.metal` | Complete Metal 3.2 MSL shader library (coalesced MXFP4 MoE, fused GDP + ReplaySSM, Split-K tree DSA, tiled Lightning Indexer, SGMV LoRA) |
| `src/metal.rs` | `objc2-metal` 3.2 runtime, compute passes + indirect dispatch, hardware blit encoders, pipeline cache |
| `src/state.rs` / `src/l2_prefix.rs` | Atomic COW refcounted paged DSA KV/indexer pool, compact GDP recurrent states, `<1ms` zero-copy prefix fork, and disk-backed L2 `.ckl2` prefix capsule index & LRU cache |
| `src/lora.rs` | Adapter loader, 4-way blend parser, per-lane SGMV Metal dispatcher |
| `src/model.rs` | 40-layer trunk + MTP forward pass, rollback/compaction, sampler |
| `src/scheduler.rs` | Continuous-batching multi-slot scheduler, idle boot prefill warmup, multi-turn prefix cache, suffix + tree + batched multi-lane DFlash2 spec, CPU mock |
| `src/server.rs` | `para-core::ParaBackend` implementation, `/v1/prefixes`, `/v1/traces`, `/v1/drafter/reload`, `/v1/adapters/reload`, constant-time auth & redaction |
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
  --drafter /path/to/NemoChonk-Nano-95B-A7B-DFlash2-Code \
  --host 127.0.0.1 \
  --port 8080 \
  --slots 4 \
  --context 131072 \
  --mtp-depth 3 \
  --reasoning-effort low
```

Works with any OpenAI-compatible client (curl, OpenCode, Codex, Claude Code via `hmlx`, or Paracode). For `REAP-384-Flex`, pass `--model /path/to/NemoChonk-Nano-95B-A7B-Preview-REAP-384-Flex-Q4-MXFP4-MTP-MLX` with no extra flags. To run native MTP-3 without DFlash2, omit `--drafter` and add `--no-tree-spec`.

## Limiting Reasoning

Two per-request limits close `[THINK]` before the model does. Both are off unless set, and if both are set the first one reached wins.

| Request field (or the same key in `chat_template_kwargs`) | Closes `[THINK]` when |
| --- | --- |
| `max_thinking_tokens` (`reasoning_budget_tokens` in `chat_template_kwargs`) | this many reasoning tokens have been produced |
| `think_repeat_close: true` | the same run of 10 tokens appears for the third time |

`/v1/fork_batch` accepts both fields on the batch and on each lane; the lane wins. `serve --think-repeat-close` turns the repeat limit on for requests that do not mention it, and `think_repeat_close: false` still turns it off for one request. `/health` reports the server default.

Sightings may overlap, and runs that are under 12 characters once trimmed (indentation, blank lines, bit strings) are ignored. Runs are compared token by token, so a hash collision cannot close reasoning. Tracking stops at 131,072 distinct runs per lane (about 12 MB; about 1.5 MB at 16K tokens) and is freed when `[THINK]` closes.

**Do not turn this on for agents without testing it.** On 28 single-turn tasks at temperature 0 the rule fired on 3. In a live run those 3 still passed with 2.8x fewer completion tokens (5,475 to 1,942), which is 1.28x fewer across all 28. That is one run per task, and 21 of the 25 tasks where it does not fire were checked by replaying saved output, not by a new run. On saved agent steps the rule often fired before the final command had been drafted (10 of the 15 steps where that could be checked), and the effect on agent results has not been measured.

## Local Adaptation: Drafter LoRA & Nano Instinct LoRA

1. **Local-Repo DFlash2 Drafter LoRA (`~4.4 GB` RSS while `chonkmetal` stays live)**:
   Capture bounded `.df2span` spans via `--replay-dir ~/.cache/chonkmetal/dflash_replay` (or `POST /config/dflash-record {"enabled": true}`), train with KL-to-base anchoring, and hot-reload in `~350 ms` with zero runtime overhead:
   ```bash
   python tools/train_dflash2_lora.py \
     --replay-dir ~/.cache/chonkmetal/dflash_replay \
     --model-dir /path/to/NemoChonk-Nano-95B-A7B-Preview-Q4-MXFP4-MTP-MLX \
     --dflash-dir /path/to/NemoChonk-Nano-95B-A7B-DFlash2-Code \
     --out ~/.chonkmetal/drafter/active.safetensors \
     --kl-base-weight 0.35 \
     --promote-url http://127.0.0.1:8080
   ```
2. **Local 95B Nano KV-Invariant Instinct LoRA (`~16.2 GB` peak RSS)**:
   Train rank-16 KV-invariant adapters directly on verified coding wins and load live into `~/.chonkmetal/adapters/` via `POST /v1/adapters/reload`:
   ```bash
   python tools/train_nano_lora.py \
     --model /path/to/NemoChonk-Nano-95B-A7B-Preview-Q4-MXFP4-MTP-MLX \
     --data /path/to/verified_wins.jsonl \
     --output ~/.chonkmetal/adapters/surgical-editor.safetensors \
     --cluster surgical-editor \
     --rank 16 --scale 2.0 --start-layer 28 \
     --iters 32 --grad-accum 4 --lr 6e-5 \
     --kl-coef 0.12 --think-lora-scale 0.0
   ```

## License

Apache License 2.0. See [LICENSE](LICENSE).
