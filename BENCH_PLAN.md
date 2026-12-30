# `chonkmetal` Post-05:00 EST Live Metal Verification & Benchmark Plan

> **Safety Gate**: Do **NOT** run any command in this file before **05:00 EST** while overnight GPU diagnostics occupy the Mac GPU. Never bind ports `8080`, `29493`, or `28476` during verification; all commands below use dedicated port `29500`.

## Prerequisites

1. Build the release binary (pure CPU, already verified — 31/31 CPU tests, 0 warnings):
   ```bash
   export DEVELOPER_DIR=/Library/Developer/CommandLineTools
   RUSTFLAGS="-D warnings" cargo build --release --offline
   ```
2. Set `MODEL_DIR` to one of our published MLX NemoChonk checkpoints:
   - `sh0wie/NemoChonk-Nano-95B-A7B-Preview-Q4-MXFP4-MTP-MLX` (48.96 GiB, 512 experts)
   - `sh0wie/NemoChonk-Nano-95B-A7B-Preview-Q6-MXFP4-MTP-MLX` (50.13 GiB, 512 experts)
   - `sh0wie/NemoChonk-Nano-95B-A7B-Preview-REAP-384-Q4-MXFP4-MTP-MLX` (384 experts)
   - `sh0wie/NemoChonk-Nano-95B-A7B-Preview-REAP-448-Q4-MXFP4-MTP-MLX` (448 experts)

---

## Stage 0: Pure-CPU Checkpoint & MSL Compile Smoke Check

```bash
# Pure CPU shard + tensor + Tekken check (0 GPU memory)
./target/release/chonkmetal inspect --model "$MODEL_DIR"
```
**Pass criteria**: `Integrity: OK`, detected `num_experts` matches checkpoint (`512` / `448` / `384`), `Native MTP: true (depth=3)`, Tekken `v15` `vocab=262144`.

---

## Stage 1: Greedy Token-ID Parity vs `oMLX` (`temperature=0`, `mtp=0` and `mtp=3`)

1. Dump greedy token IDs from `chonkmetal`:
   ```bash
   ./target/release/chonkmetal parity \
     --model "$MODEL_DIR" \
     --prompt "[INST]Write a Python function solve(nums) that returns the longest strictly increasing subsequence length.[/INST]" \
     --max-tokens 64 > /tmp/chonkmetal_parity.json
   ```
2. Compare against `oMLX` / `mlx_lm.models.nemochonk` (`generate_greedy_ar` + `generate_mtp_greedy` at `mtp_depth=3`) on the exact same prompt token IDs from `/tmp/chonkmetal_parity.json`.
3. Verify:
   - **MSL 3.2 runtime compilation succeeds with 0 shader compile errors** on Apple9 (M4 Max).
   - **Zero NaN/Inf logits** on prefill and decode across all 40 layers + MTP layer.
   - **Exact greedy token parity** (first 32–64 tokens match `oMLX`, and `mtp=3` matches `mtp=0` bit-for-bit on `chonkmetal`, confirming exact GDP partial rollback snapshots).

---

## Stage 2: Solo-Lane Decode Throughput (`B=1`, `mtp_depth=0` vs `mtp_depth=3`)

```bash
# Baseline AR (mtp_depth=0)
./target/release/chonkmetal generate \
  --model "$MODEL_DIR" \
  --prompt "Implement an LRU cache in Rust with O(1) get and put using std only." \
  --max-tokens 256 \
  --mtp-depth 0 \
  --reasoning-effort low

# Native Depth-3 MTP (mtp_depth=3)
./target/release/chonkmetal generate \
  --model "$MODEL_DIR" \
  --prompt "Implement an LRU cache in Rust with O(1) get and put using std only." \
  --max-tokens 256 \
  --mtp-depth 3 \
  --reasoning-effort low
```

**Targets (M4 Max 128 GB, Q4-MXFP4-MTP)**:
- Solo AR (`mtp=0`): baseline `>= 42–50 tok/s`
- Solo MTP-3 (`mtp=3`): `>= 80 tok/s` median (matching/beating oMLX Q4 median `81.44 tok/s`, peak `96.23 tok/s`) with mean acceptance length `>= 2.3 tok/step`

---

## Stage 3: `<1ms` Zero-Copy GPU Prefix Fork & 4/8-Lane Batched Decode (`bench`)

```bash
# 1-lane, 4-lane, and 8-lane batched decode + zero-copy GPU prefix fork timing
for L in 1 4 8; do
  ./target/release/chonkmetal bench \
    --model "$MODEL_DIR" \
    --prompt-tokens 2048 \
    --gen-tokens 128 \
    --lanes "$L" \
    --mtp-depth 3
done
```

**Targets**:
- **Zero-copy GPU prefix fork latency**: `< 1.0 ms/lane` (32 GDP states `28.4 MB` + <=1 COW DSA tail page blitted in one `MTLBlitCommandEncoder`, all full DSA KV pages shared O(1) with 0 bytes copied)
- **4-lane aggregate decode**: `>= 100+ tok/s` aggregate (batched multi-row Q4/Q6/Q8 GEMM reads trunk weights ONCE for all 4 lanes!)
- **8-lane aggregate decode**: `>= 135+ tok/s` aggregate (reads trunk weights ONCE for all 8 lanes; adaptive MTP automatically drops to `0` at `>= 4` lanes)

---

## Stage 4: Live `para-core` HTTP Server + `/v1/fork_batch` + `[THINK]` Budget + 4-Way LoRA Blend

1. Start `chonkmetal serve` on dedicated port `29500`:
   ```bash
   ./target/release/chonkmetal serve \
     --model "$MODEL_DIR" \
     --adapters ~/.chonkmetal/adapters \
     --host 127.0.0.1 \
     --port 29500 \
     --slots 8 \
     --context 32768 \
     --mtp-depth 3 \
     --reasoning-effort low
   ```
2. Verify Paracode capability discovery:
   ```bash
   curl -s http://127.0.0.1:29500/health | jq '{para_core, engine, slots, fork_batch, prefix_fork, has_adapters, max_blend_slots, mtp_adaptive_policy}'
   ```
3. Verify `[THINK]` reasoning budget enforcement on bounded coding turn (`max_tokens=1536`, `max_thinking_tokens=384`):
   ```bash
   curl -s http://127.0.0.1:29500/v1/chat/completions \
     -H 'Content-Type: application/json' \
     -d '{
       "messages": [{"role":"user","content":"Write solve(s) in Python to validate UTF-8 byte sequences."}],
       "reasoning_effort": "low",
       "max_tokens": 1536,
       "max_thinking_tokens": 384,
       "temperature": 0
     }' | jq '{finish: .choices[0].finish_reason, usage, timings}'
   ```
   **Pass criteria**: `usage.completion_tokens_details.reasoning_tokens <= 384`, `finish == "stop"`, complete code emitted outside `[THINK]`.
   Repeat with `"think_repeat_close": true` added: a task whose reasoning never repeats must return the same text and token counts as without it.
4. Verify 4-lane & 8-lane `/v1/fork_batch` with `x-q4-prefix: save` + `/v1/fork_batch/continue` + 4-way LoRA blend:
   ```bash
   curl -i -s http://127.0.0.1:29500/v1/fork_batch \
     -H 'Content-Type: application/json' \
     -H 'x-q4-prefix: save' \
     -d '{
       "prefix_messages": [{"role":"system","content":"You are an expert Rust engineer."},{"role":"user","content":"Inspect src/model.rs for concurrency safety."}],
       "reasoning_effort": "low",
       "max_tokens": 192,
       "lanes": [
         {"id":"base","prompt":"Summarize invariants."},
         {"id":"a1","prompt":"Suggest patch.","adapter":"edit-rust"},
         {"id":"blend2","prompt":"Review risks.","adapter":"surgical-editor+review-arch"},
         {"id":"blend4","prompt":"Full audit.","adapter":"0.4*surgical-editor+0.3*edit-rust+0.2*review-arch+0.1*harness-fix"}
       ]
     }'
   ```
   Check `/metrics` and `/v1/prefixes` after completion:
   - `last_prefix_fork_ms < 1.0`
   - All 4 lanes executed concurrently in one lockstep batch without serializing adapter slots
   - `x-q4-prefix` UUID returned and reusable via `/v1/fork_batch/continue`
5. Verify instant SSE cancellation:
   - Open streaming `/v1/chat/completions` (`"stream": true`), kill `curl` after 10 tokens, confirm `/metrics` increments `cancelled_requests` and active slot immediately frees.

---

## Stage 5: Pass 1 & Pass 2 Live Metal A/B Benchmarks (Speculative Acceptance + Metal 3.2 Bandwidth)

Start `chonkmetal serve` with trace recording enabled (`--trace-out /tmp/chonk_traces.jsonl`) on port `29500`:

### A/B 1: Linear MTP-3 Chain (`--no-tree-spec`) vs 8-Node Branching `SpecTree` (Default)
- Run 10 deterministic (`temperature=0`) + 10 stochastic (`temperature=1.0, min_p=0.005`) coding prompts (`max_tokens=256`) under two server launches:
  1. **Control (linear MTP-3 chain)**:
     ```bash
     ./target/release/chonkmetal serve --model "$MODEL_DIR" --port 29500 --mtp-depth 3 --no-tree-spec --trace-out /tmp/traces_chain.jsonl
     ```
  2. **Treatment (8-node `SpecTree` verified in ONE `M=8` pass)**:
     ```bash
     ./target/release/chonkmetal serve --model "$MODEL_DIR" --port 29500 --mtp-depth 3 --trace-out /tmp/traces_tree.jsonl
     ```
- Compare `GET /metrics` (`speculative.neural.mean_accept` vs `speculative.tree.mean_accept`), per-turn `tree_al` vs `mtp_al` in JSONL traces, and end-to-end tok/s.
- **Pass criteria**:
  - Greedy (`T=0`) output tokens from `SpecTree` match `--no-tree-spec` **100% bit-for-bit** (zero Tree-GDP/Tree-DSA drift, exact in-place `dsa_compact_tree_kv`).
  - Stochastic (`T=1.0`) passes lossless quality check with **higher `tree_al`** than linear chain at ~0% extra dense-trunk HBM cost.

### A/B 2: Unchained 12-Token `SuffixDrafter` & Hybrid Escalation on Real Code Edits
- Submit 5 multi-file edit / refactor turns carrying active file buffers in `draft_hints` (e.g., editing `src/model.rs` / `src/scheduler.rs`).
- Inspect `GET /metrics` -> `speculative.suffix.{rounds, proposed, accepted, mean_accept}` and `speculative.hybrid.*`.
- **Pass criteria**:
  - `suffix.mean_accept > 5.0` (routinely hitting 8–12 verbatim code/JSON tokens in ONE verify pass, up from the Phase 1 `.take(3)` ceiling).
  - Exact greedy token parity with `mtp=0`.

### A/B 3: Expert-Coalesced MXFP4 MoE + SRAM-Tiled `uint2` Q4/Q8 + Fused Dual Wide-Residual Read
- Measure `M=8` tree verify step latency and `B=4` / `B=8` `/v1/fork_batch` aggregate decode tok/s on M4 Max (546 GB/s HBM):
  - Check `GET /health` confirms `"coalesced_mxfp4_moe": true`, `"tree_spec_active": true`, `"tree_nodes": 8`, `"max_suffix_draft": 12`.
  - On 8-node tree verify & 8-lane `/v1/fork_batch`, verify expert coalescing collapses `80` `(m, k)` pairs to `~20–35` unique MXFP4 expert buckets (`~2.5x–4.0x` lower MoE HBM read volume), and SRAM-tiled `x_tile[8][512]` + `uint2` Q4 GEMM eliminates redundant `X` reads across the 4 simdgroups.
  - Check `wide_res_read_rmsnorm_dual` saves 28 kernel launches & 28 full `[M, 3, 3072]` FP32 stream reads per forward step across all 28 LatentMoE layers, and `PREFILL_CHUNK = 64` lifts long-prompt TTFT throughput.

### A/B 4: MTP Prompt Priming ON vs OFF on Long Coding Contexts (4K–16K)
- Run 4K, 8K, and 16K repository-context prompts and inspect:
  - `GET /v1/prefixes` -> confirm `mtp_primed_tokens == tokens - 1` (100% trunk-aligned MTP KV across chunk boundaries and `<1ms` prefix forks!).
  - `GET /metrics` -> confirm `mtp_prompt_primed_tokens` increments on every prefill/prime and `tree_al` / `mtp_al` stays high on file-grounded completions (symbols, imports, local APIs).

### A/B 5: Multi-Lane (`B=2..3`) Lockstep Speculative Verification + Online Traces + Hot Drafter Reload
- Submit 2-lane and 3-lane `/v1/fork_batch` requests and confirm `GET /metrics` increments `multilane_spec_rounds` and `multilane_spec_accepted` (`M = 2*B <= 6` lockstep verify with per-lane partial rollback!).
- Inspect `GET /v1/traces` (JSONL + ring buffer) for Para Dreaming ingestion.
- Test live `POST /v1/drafter/reload` with a `DFlash2-Nano` `.safetensors` path (and `{}` to unload back to `native_mtp_tree`) -> confirm `GET /health` updates `drafter_active` & `drafter_kind` atomically without server restart.

---

## Stage 6: REAP-384 / REAP-448 Verification

Repeat Stage 0 + Stage 1 + Stage 2 + Stage 5 A/B 1 pointing `--model` at `REAP-384-Q4-MXFP4-MTP-MLX` and `REAP-448-Q4-MXFP4-MTP-MLX`:
- Verify dynamic `moe.num_experts` (`384` / `448`) loads with zero hardcoded 512 assumptions.
- Verify peak resident memory drops proportionally (~37.5 GiB for REAP-384, fits cleanly on 48 GB / 64 GB Macs).
