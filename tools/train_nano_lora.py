#!/usr/bin/env python3
"""
Standalone Pure-MLX KV-Invariant LoRA Instinct Trainer for Mistral 5 Nano
(`NemoChonk-Nano-95B-A7B-Preview-Q4-MXFP4-MTP-MLX` / `chonkmetal`).

Key architectural features:
- Targets ONLY chonkmetal's KV-invariant shared backbone projections in layers `[start_layer..40)`:
    * `model.layers.{i}.linear_attn.o_proj` (GDP layers, 1536 -> 3072)
    * `model.layers.{i}.self_attn.o_proj`   (DSA layers, 4096 -> 3072)
    * `model.layers.{i}.mlp.shared_experts.w1` (MoE layers, 3072 -> 4096)
    * `model.layers.{i}.mlp.shared_experts.w2` (MoE layers, 4096 -> 3072)
    * `model.layers.{i}.mlp.routed_expert_up_proj` (MoE layers, 768 -> 3072)
  Because K/V and Lightning Indexer keys are untouched, trained adapters share 100% zero-copy
  paged KV prefixes and blend up to 4-way simultaneously inside `chonkmetal` SGMV slabs!
- Two-stage exact low-RAM training:
    * Stage 1 streams frozen prefix layers `0..start_layer-1` ONE LAYER AT A TIME (< 4 GiB RAM)
      and caches exact `[T, 3, H]` BF16 3-stream residual states for each training sequence.
    * Stage 2 loads ONLY layers `start_layer..39` using native differentiable MLX `quantized_matmul`
      (affine Q4_G64) and `gather_qmm(..., mode="mxfp4")` (~14-22 GiB RAM for `start_layer=28..24`,
      leaving plenty of headroom on 64-128 GB Apple Silicon Macs!).
- Exact algebraic 6-step Neumann WY chunked GDP-H3 recurrence (`C=16`, zero approximation since
  strictly lower-triangular `M^48 == 0`), exact 3-stream Wide Residual + Shortcut LatentMoE +
  NoPE MQA DSA causal attention, and Mistral v15 Tekken prompt formatting matching
  `chonkmetal/src/chat_protocol.rs`.
- Phase-gated (`think_lora_scale=0.0` by default) completion-only cross-entropy + optional
  top-K KL-to-base anchor so Nano keeps full reasoning sharpness while specializing coding actions.
- Saves a single `.safetensors` directly hot-loadable by `chonkmetal` (`POST /v1/adapters/reload`).
"""

from __future__ import annotations

import argparse
import base64
import gc
import json
import math
import os
import random
import resource
import struct
import tempfile
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import mlx.core as mx
import mlx.nn as nn
import mlx.optimizers as optim
from mlx.utils import tree_flatten
import numpy as np


# ---------------------------------------------------------------------------
# Minimal dependency-free safetensors reader & writer
# ---------------------------------------------------------------------------

def _read_st_header(path: Path) -> Tuple[Dict[str, Any], int]:
    with open(path, "rb") as f:
        hdr_len = struct.unpack("<Q", f.read(8))[0]
        hdr = json.loads(f.read(hdr_len).decode("utf-8"))
    return hdr, 8 + hdr_len


def _decode_st(raw: bytes, dtype: str, shape: Sequence[int]) -> mx.array:
    if dtype == "BF16":
        return mx.array(np.frombuffer(raw, dtype=np.uint16).reshape(shape)).view(mx.bfloat16)
    if dtype == "F16":
        return mx.array(np.frombuffer(raw, dtype=np.float16).reshape(shape))
    if dtype == "F32":
        return mx.array(np.frombuffer(raw, dtype=np.float32).reshape(shape))
    if dtype == "U32":
        return mx.array(np.frombuffer(raw, dtype=np.uint32).reshape(shape))
    if dtype == "I32":
        return mx.array(np.frombuffer(raw, dtype=np.int32).reshape(shape))
    if dtype == "U8":
        return mx.array(np.frombuffer(raw, dtype=np.uint8).reshape(shape))
    raise ValueError(f"Unsupported safetensors dtype: {dtype}")


class ShardedSafetensors:
    def __init__(self, model_dir: Path):
        self.model_dir = model_dir
        idx_path = model_dir / "model.safetensors.index.json"
        if idx_path.is_file():
            self.weight_map: Dict[str, str] = json.loads(idx_path.read_text())["weight_map"]
        else:
            self.weight_map = {}
            for sf in sorted(model_dir.glob("*.safetensors")):
                hdr, _ = _read_st_header(sf)
                for k in hdr:
                    if k != "__metadata__":
                        self.weight_map[k] = sf.name
        self._headers: Dict[str, Tuple[Dict[str, Any], int]] = {}

    def contains(self, key: str) -> bool:
        return key in self.weight_map

    def keys_with_prefix(self, prefix: str) -> List[str]:
        return [k for k in self.weight_map if k.startswith(prefix)]

    def load_keys(self, keys: Sequence[str]) -> Dict[str, mx.array]:
        by_shard: Dict[str, List[str]] = {}
        for k in keys:
            if k in self.weight_map:
                by_shard.setdefault(self.weight_map[k], []).append(k)
        out: Dict[str, mx.array] = {}
        for shard_name, skeys in by_shard.items():
            spath = self.model_dir / shard_name
            if shard_name not in self._headers:
                self._headers[shard_name] = _read_st_header(spath)
            hdr, base = self._headers[shard_name]
            with open(spath, "rb") as f:
                for k in skeys:
                    info = hdr[k]
                    s0, s1 = info["data_offsets"]
                    f.seek(base + s0)
                    raw = f.read(s1 - s0)
                    out[k] = _decode_st(raw, info["dtype"], info["shape"])
        return out


def save_safetensors_bf16(path: Path, tensors: Dict[str, mx.array], metadata: Dict[str, str]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    header: Dict[str, Any] = {"__metadata__": {str(k): str(v) for k, v in metadata.items()}}
    blobs: List[bytes] = []
    offset = 0
    for name in sorted(tensors.keys()):
        arr = tensors[name].astype(mx.bfloat16)
        u16 = arr.view(mx.uint16)
        mx.eval(u16)
        raw = np.array(u16, copy=False).tobytes()
        end = offset + len(raw)
        header[name] = {"dtype": "BF16", "shape": list(arr.shape), "data_offsets": [offset, end]}
        blobs.append(raw)
        offset = end
    hb = json.dumps(header, separators=(",", ":")).encode("utf-8")
    pad = (8 - (len(hb) % 8)) % 8
    if pad:
        hb += b" " * pad
    tmp = path.with_suffix(path.suffix + ".tmp")
    with open(tmp, "wb") as f:
        f.write(struct.pack("<Q", len(hb)))
        f.write(hb)
        for b in blobs:
            f.write(b)
    os.replace(tmp, path)


# ---------------------------------------------------------------------------
# Pure-Python Mistral v15 Tekken Tokenizer + Prompt Renderer
# (Matches chonkmetal/src/chat_protocol.rs & tekken.rs)
# ---------------------------------------------------------------------------

class TekkenV15Tokenizer:
    def __init__(self, model_dir: Path):
        data = json.loads((model_dir / "tekken.json").read_text(encoding="utf-8"))
        cfg = data["config"]
        self.num_special = int(cfg.get("default_num_special_tokens", 1000))
        self.vocab_size = int(cfg.get("default_vocab_size", 262144))
        self.special: Dict[str, int] = {}
        for sp in data.get("special_tokens", []):
            self.special[sp["token_str"]] = int(sp["rank"])
        self.bos = self.special.get("<s>", 1)
        self.eos = self.special.get("</s>", 2)
        self.inst = self.special.get("[INST]", 3)
        self.inst_end = self.special.get("[/INST]", 4)
        self.available_tools = self.special.get("[AVAILABLE_TOOLS]", 6)
        self.available_tools_end = self.special.get("[/AVAILABLE_TOOLS]", 7)
        self.tool_results = self.special.get("[TOOL_RESULTS]", 8)
        self.tool_results_end = self.special.get("[/TOOL_RESULTS]", 9)
        self.tool_calls = self.special.get("[TOOL_CALLS]", 5)
        self.system_prompt = self.special.get("[SYSTEM_PROMPT]", 17)
        self.system_prompt_end = self.special.get("[/SYSTEM_PROMPT]", 18)
        self.args = self.special.get("[ARGS]", 31)
        self.call_id = self.special.get("[CALL_ID]", 30)
        self.think = self.special.get("[THINK]", 34)
        self.think_end = self.special.get("[/THINK]", 35)
        self.model_settings = self.special.get("[MODEL_SETTINGS]", 40)
        self.model_settings_end = self.special.get("[/MODEL_SETTINGS]", 41)

        # Build fast tiktoken encoder when full 256-byte vocab is present, else byte fallback
        self._enc = None
        self._byte_to_rank: Dict[int, int] = {}
        for entry in data["vocab"][:256]:
            b = base64.b64decode(entry["token_bytes"])
            if len(b) == 1:
                self._byte_to_rank[b[0]] = int(entry["rank"])
        if len(data["vocab"]) >= 256:
            try:
                import tiktoken
                mergeable: Dict[bytes, int] = {}
                max_vocab = self.vocab_size - self.num_special
                for entry in data["vocab"][:max_vocab]:
                    tok_bytes = base64.b64decode(entry["token_bytes"])
                    mergeable[tok_bytes] = int(entry["rank"])
                pat = cfg.get("pattern", r"[^\r\n\p{L}\p{N}]?[\p{Lu}\p{Lt}\p{Lm}\p{Lo}\p{M}]*[\p{Ll}\p{Lm}\p{Lo}\p{M}]+|[^\r\n\p{L}\p{N}]?[\p{Lu}\p{Lt}\p{Lm}\p{Lo}\p{M}]+[\p{Ll}\p{Lm}\p{Lo}\p{M}]*|\p{N}| ?[^\s\p{L}\p{N}]+[\r\n/]*|\s*[\r\n]+|\s+(?!\S)|\s+")
                self._enc = tiktoken.Encoding(
                    name="tekken_v15",
                    pat_str=pat,
                    mergeable_ranks=mergeable,
                    special_tokens={},
                )
            except Exception:
                self._enc = None

    def encode_ordinary(self, text: str) -> List[int]:
        if not text:
            return []
        if self._enc is not None:
            return [r + self.num_special for r in self._enc.encode_ordinary(text)]
        n_ord = max(1, self.vocab_size - self.num_special)
        return [self._byte_to_rank.get(b, b % n_ord) + self.num_special for b in text.encode("utf-8")]

    def encode_sft_example(
        self,
        item: Dict[str, Any],
        effort: str = "low",
        max_seq_len: int = 1536,
        action_only_loss: bool = True,
    ) -> Optional[Tuple[List[int], List[int]]]:
        """Encode one Paracode verified-win / q4mota SFT item into `(prompt_ids, full_ids)`."""
        msgs = item.get("messages") or []
        tools = item.get("tools") or []
        if not msgs:
            return None
        # Support both q4mota SFT format (`messages` ending with assistant) and raw verified_wins (`gold_tool_calls`)
        if msgs[-1].get("role") == "assistant":
            prompt_msgs = msgs[:-1]
            gold = msgs[-1]
            gold_text = str(gold.get("content") or "").strip()
            gold_tcs = gold.get("tool_calls") or []
            gold_think = str(gold.get("reasoning_content") or item.get("gold_thinking") or "").strip()
        else:
            prompt_msgs = msgs
            gold_text = str(item.get("gold_text") or "").strip()
            gold_tcs = item.get("gold_tool_calls") or []
            gold_think = str(item.get("gold_thinking") or "").strip()
        if not gold_text and not gold_tcs:
            return None

        if not tools and gold_tcs:
            tools = [
                {
                    "type": "function",
                    "function": {
                        "name": "edit_file",
                        "description": "Edit an existing file. Always send path and replacement. For exact text, send target with the old text.",
                        "parameters": {
                            "type": "object",
                            "properties": {
                                "path": {"type": "string"},
                                "target": {"type": "string"},
                                "replacement": {"type": "string"},
                            },
                            "required": ["path", "replacement"],
                        },
                    },
                },
                {
                    "type": "function",
                    "function": {
                        "name": "write_file",
                        "description": "Write a complete file once. To revise it, read the current lines and use edit_file.",
                        "parameters": {
                            "type": "object",
                            "properties": {
                                "path": {"type": "string"},
                                "content": {"type": "string"},
                            },
                            "required": ["path", "content"],
                        },
                    },
                },
            ]
        # Strip synthetic post-hoc verification note from verified_wins.jsonl when gold tool calls exist!
        if gold_tcs and gold_text.startswith("Applied verified patch"):
            gold_text = ""

        ids: List[int] = [self.bos]
        first_user = True
        for m in prompt_msgs:
            role = m.get("role", "user")
            content = str(m.get("content") or "")
            if role == "system":
                ids.append(self.system_prompt)
                ids.extend(self.encode_ordinary(content))
                ids.append(self.system_prompt_end)
            elif role == "tool":
                ids.append(self.tool_results)
                ids.extend(self.encode_ordinary(content))
                ids.append(self.tool_results_end)
            elif role == "assistant":
                ids.extend(self.encode_ordinary(content))
                for tc in (m.get("tool_calls") or []):
                    fn = tc.get("function", tc)
                    ids.append(self.tool_calls)
                    ids.extend(self.encode_ordinary(str(fn.get("name", "unknown"))))
                    ids.append(self.args)
                    args_v = fn.get("arguments", {})
                    args_s = args_v if isinstance(args_v, str) else json.dumps(args_v, ensure_ascii=False)
                    ids.extend(self.encode_ordinary(args_s))
                ids.append(self.eos)
            else:
                if first_user:
                    first_user = False
                    if tools:
                        defs = [
                            {
                                "type": "function",
                                "function": {
                                    "name": (t.get("function") or t).get("name", ""),
                                    "description": (t.get("function") or t).get("description", ""),
                                    "parameters": (t.get("function") or t).get("parameters", {}),
                                },
                            }
                            for t in tools
                        ]
                        ids.append(self.available_tools)
                        ids.extend(self.encode_ordinary(json.dumps(defs, ensure_ascii=False)))
                        ids.append(self.available_tools_end)
                    eff_map = {"low": "low", "high": "high", "xhigh": "max"}
                    if effort in eff_map:
                        ids.append(self.model_settings)
                        ids.extend(self.encode_ordinary(json.dumps({"reasoning_effort": eff_map[effort]}, ensure_ascii=False)))
                        ids.append(self.model_settings_end)
                ids.append(self.inst)
                ids.extend(self.encode_ordinary(content))
                ids.append(self.inst_end)

        comp_ids: List[int] = []
        if effort == "off":
            ids.extend([self.think, self.think_end])
        elif action_only_loss or not gold_think:
            ids.append(self.think)
            if gold_think:
                ids.extend(self.encode_ordinary(gold_think[:1000]))
            ids.append(self.think_end)
        else:
            ids.append(self.think)
            comp_ids.extend(self.encode_ordinary(gold_think[:1000]))
            comp_ids.append(self.think_end)

        if gold_text:
            comp_ids.extend(self.encode_ordinary(gold_text))
        for tc in gold_tcs:
            fn = tc.get("function", tc)
            comp_ids.append(self.tool_calls)
            comp_ids.extend(self.encode_ordinary(str(fn.get("name", "unknown"))))
            comp_ids.append(self.args)
            args_v = fn.get("arguments", {})
            if isinstance(args_v, str):
                try:
                    args_s = json.dumps(json.loads(args_v), ensure_ascii=False)
                except Exception:
                    args_s = args_v
            else:
                args_s = json.dumps(args_v, ensure_ascii=False)
            comp_ids.extend(self.encode_ordinary(args_s))
        comp_ids.append(self.eos)

        if len(comp_ids) < 2:
            return None
        # Keep head + tail of long prompts so editable code preimage at tail is preserved!
        max_prompt = max_seq_len - len(comp_ids)
        if max_prompt < 64:
            comp_ids = comp_ids[: max_seq_len - 64]
            max_prompt = 64
        if len(ids) > max_prompt:
            head_keep = max_prompt // 3
            tail_keep = max_prompt - head_keep
            ids = ids[:head_keep] + ids[-tail_keep:]
        return ids, ids + comp_ids


# ---------------------------------------------------------------------------
# Exact Differentiable Pure-MLX NemoChonk-Nano Architecture & LoRA Modules
# ---------------------------------------------------------------------------

def rms_norm(x: mx.array, weight: mx.array, eps: float = 1e-5) -> mx.array:
    xf = x.astype(mx.float32)
    inv = mx.rsqrt(mx.mean(xf * xf, axis=-1, keepdims=True) + eps)
    return (xf * inv).astype(mx.bfloat16) * weight.astype(mx.bfloat16)


def clamped_sq_relu(x: mx.array, limit: float = 16.0) -> mx.array:
    xf = x.astype(mx.float32)
    if limit > 0.0:
        xf = limit * mx.tanh(xf / limit)
    r = mx.maximum(xf, 0.0)
    return (r * r).astype(mx.bfloat16)


class FrozenLinear(nn.Module):
    """Exact wrapper for quantized (affine Q4/Q6/Q8_G64) OR dense BF16 linear weights."""

    def __init__(
        self,
        weight: mx.array,
        scales: Optional[mx.array] = None,
        biases: Optional[mx.array] = None,
        bits: int = 4,
        group_size: int = 64,
    ):
        super().__init__()
        self.weight = weight
        self.scales = scales
        self.biases = biases
        self.bits = bits
        self.group_size = group_size

    def __call__(self, x: mx.array) -> mx.array:
        xb = x.astype(mx.bfloat16)
        if self.scales is not None and self.biases is not None:
            return mx.quantized_matmul(
                xb, self.weight, self.scales, self.biases,
                transpose=True, group_size=self.group_size, bits=self.bits, mode="affine",
            )
        return xb @ self.weight.astype(mx.bfloat16).T


class QuantLoRALinear(nn.Module):
    """Frozen quantized base linear + trainable BF16 LoRA (`y = base(x) + scale * (x @ A.T) @ B.T`)."""

    def __init__(self, base: FrozenLinear, in_dim: int, out_dim: int, rank: int, scale: float, key_prefix: str):
        super().__init__()
        self.base = base
        self.in_dim = in_dim
        self.out_dim = out_dim
        self.rank = rank
        self.scale = float(scale)
        self.key_prefix = key_prefix
        bound = 1.0 / math.sqrt(in_dim)
        # Keep trainable LoRA params in FP32 so AdamW (eps=1e-8) never divides by zero in BF16!
        self.lora_a = mx.random.uniform(low=-bound, high=bound, shape=(rank, in_dim), dtype=mx.float32)
        self.lora_b = mx.zeros((out_dim, rank), dtype=mx.float32)

    def __call__(self, x: mx.array) -> mx.array:
        y = self.base(x)
        xf = x.astype(mx.float32)
        delta = ((xf @ self.lora_a.T) @ self.lora_b.T) * self.scale
        return (y.astype(mx.float32) + delta).astype(mx.bfloat16)


def _invert_unit_lower_tri(a_strict_lower: mx.array) -> mx.array:
    """Exact, unconditionally stable `(I + A)^{-1}` for strictly lower-triangular `A` (`[..., M, M]`).

    Uses recursive Schur block inversion down to `M <= 6`, where 3-step Neumann
    `(I - A)(I + A^2)(I + A^4)` is algebraically exact (`A^6 == 0`, max entry <= 32 -> zero overflow)
    with a 10x smaller Metal compute graph than recursing to `M = 1`!
    """
    m = int(a_strict_lower.shape[-1])
    if m <= 6:
        eye = mx.eye(m, dtype=a_strict_lower.dtype)
        inv = eye - a_strict_lower
        if m > 2:
            p2 = a_strict_lower @ a_strict_lower
            inv = inv @ (eye + p2)
            if m > 4:
                p4 = p2 @ p2
                inv = inv @ (eye + p4)
        return inv
    h = m // 2
    inv11 = _invert_unit_lower_tri(a_strict_lower[..., :h, :h])
    inv22 = _invert_unit_lower_tri(a_strict_lower[..., h:, h:])
    l21 = a_strict_lower[..., h:, :h]
    inv21 = -(inv22 @ l21 @ inv11)
    zeros_top = mx.zeros(a_strict_lower.shape[:-2] + (h, m - h), dtype=a_strict_lower.dtype)
    top = mx.concatenate([inv11, zeros_top], axis=-1)
    bot = mx.concatenate([inv21, inv22], axis=-1)
    return mx.concatenate([top, bot], axis=-2)


def gdp_h3_recurrent_naive(
    q: mx.array,     # [T, H, Dk] float32 (already L2-normed * 1/sqrt(Dk))
    k: mx.array,     # [T, R, H, Dk] float32 (already L2-normed)
    v: mx.array,     # [T, R, H, Dv] float32
    g: mx.array,     # [T, H] float32
    beta: mx.array,  # [T, R, H] float32
) -> mx.array:
    """Exact reference step-by-step GDP 3-Householder recurrence (used for unit parity tests)."""
    t_len, r_cnt, h_cnt, dk = k.shape
    dv = v.shape[-1]
    state = mx.zeros((h_cnt, dv, dk), dtype=mx.float32)
    ys = []
    for t in range(t_len):
        state = state * g[t][:, None, None]
        for r in range(r_cnt):
            kr = k[t, r]          # [H, Dk]
            vr = v[t, r]          # [H, Dv]
            br = beta[t, r]       # [H]
            kv_mem = mx.sum(state * kr[:, None, :], axis=-1)  # [H, Dv]
            delta = (vr - kv_mem) * br[:, None]               # [H, Dv]
            state = state + delta[:, :, None] * kr[:, None, :]
        yt = mx.sum(state * q[t][:, None, :], axis=-1)        # [H, Dv]
        ys.append(yt)
    return mx.stack(ys, axis=0)


def gdp_h3_chunked_wy(
    q: mx.array,     # [T, H, Dk] float32
    k: mx.array,     # [T, R, H, Dk] float32
    v: mx.array,     # [T, R, H, Dv] float32
    g: mx.array,     # [T, H] float32
    beta: mx.array,  # [T, R, H] float32
    chunk_size: int = 16,
) -> mx.array:
    """Exact differentiable chunked WY GDP-H3 recurrence (`C=16`, `M_size = 3*C = 48`).

    Batches all `N_chunks` Schur triangular inversions, WY factorizations `(U_v, W_k)`, and `QK`
    blocks in parallel on GPU before running the ultra-light sequential inter-chunk state carry!
    Algebraically 100% identical to `gdp_h3_recurrent_naive`, ~100x faster in MLX with exact VJP!
    """
    t_len, r_cnt, h_cnt, dk = k.shape
    dv = v.shape[-1]
    pad = (chunk_size - (t_len % chunk_size)) % chunk_size
    if pad > 0:
        q = mx.concatenate([q, mx.zeros((pad, h_cnt, dk), dtype=mx.float32)], axis=0)
        k = mx.concatenate([k, mx.zeros((pad, r_cnt, h_cnt, dk), dtype=mx.float32)], axis=0)
        v = mx.concatenate([v, mx.zeros((pad, r_cnt, h_cnt, dv), dtype=mx.float32)], axis=0)
        g = mx.concatenate([g, mx.ones((pad, h_cnt), dtype=mx.float32)], axis=0)
        beta = mx.concatenate([beta, mx.zeros((pad, r_cnt, h_cnt), dtype=mx.float32)], axis=0)

    n_chunks = (t_len + pad) // chunk_size
    m_len = chunk_size * r_cnt

    # Parallel batched tensors across all `n_chunks`!
    qc = q.reshape(n_chunks, chunk_size, h_cnt, dk).transpose(0, 2, 1, 3)         # [N, H, C, Dk]
    kc = k.reshape(n_chunks, m_len, h_cnt, dk).transpose(0, 2, 1, 3)              # [N, H, M, Dk]
    vc = v.reshape(n_chunks, m_len, h_cnt, dv).transpose(0, 2, 1, 3)              # [N, H, M, Dv]
    gc = g.reshape(n_chunks, chunk_size, h_cnt).transpose(0, 2, 1)                # [N, H, C]
    bc = beta.reshape(n_chunks, m_len, h_cnt).transpose(0, 2, 1)                  # [N, H, M]

    log_g = mx.log(mx.maximum(gc, 1e-12))
    cum_log_g_tok = mx.cumsum(log_g, axis=-1)                                     # [N, H, C]
    cum_g_tok = mx.exp(cum_log_g_tok)                                             # [N, H, C]
    cum_log_g_sub = mx.repeat(cum_log_g_tok, r_cnt, axis=-1)                      # [N, H, M]
    cum_g_sub = mx.exp(cum_log_g_sub)                                             # [N, H, M]

    idx = mx.arange(m_len)
    strict_lower = (idx[:, None] > idx[None, :]).astype(mx.float32)               # [M, M]
    diff_log = mx.clip(cum_log_g_sub[:, :, :, None] - cum_log_g_sub[:, :, None, :], -40.0, 0.0)
    decay_pair = mx.exp(diff_log) * strict_lower[None, None, :, :]                # [N, H, M, M]

    kk = kc @ kc.transpose(0, 1, 3, 2)                                            # [N, H, M, M]
    a_mat = kk * decay_pair * bc[:, :, :, None]                                   # [N, H, M, M]
    t_inv = _invert_unit_lower_tri(a_mat)                                         # [N, H, M, M]

    # Pre-solve parallel WY factors across ALL chunks in ONE GPU pass:
    #   u_delta[ci] = u_v[ci] - w_k[ci] @ state.T
    u_v = t_inv @ (vc * bc[:, :, :, None])                                        # [N, H, M, Dv]
    w_k = t_inv @ (kc * (bc * cum_g_sub)[:, :, :, None])                          # [N, H, M, Dk]

    tok_idx = mx.arange(chunk_size)
    read_mask = (idx[None, :] <= (tok_idx[:, None] * r_cnt + (r_cnt - 1))).astype(mx.float32)  # [C, M]
    diff_q = mx.clip(cum_log_g_tok[:, :, :, None] - cum_log_g_sub[:, :, None, :], -40.0, 0.0)
    q_decay = mx.exp(diff_q) * read_mask[None, None, :, :]                        # [N, H, C, M]
    qk = (qc @ kc.transpose(0, 1, 3, 2)) * q_decay                                # [N, H, C, M]

    g_end_log = cum_log_g_tok[:, :, -1:]                                          # [N, H, 1]
    g_total = mx.exp(g_end_log)                                                   # [N, H, 1]
    tail_decay = mx.exp(mx.clip(g_end_log - cum_log_g_sub, -40.0, 0.0))           # [N, H, M]

    # Ultra-light inter-chunk state carry (only 3 tiny matmuls per chunk!)
    state = mx.zeros((h_cnt, dv, dk), dtype=mx.float32)
    out_chunks = []
    for ci in range(n_chunks):
        st_t = state.transpose(0, 2, 1)                                           # [H, Dk, Dv]
        u_delta = u_v[ci] - (w_k[ci] @ st_t)                                      # [H, M, Dv]
        y_carry = (qc[ci] @ st_t) * cum_g_tok[ci, :, :, None]                     # [H, C, Dv]
        y_intra = qk[ci] @ u_delta                                                # [H, C, Dv]
        out_chunks.append((y_carry + y_intra).transpose(1, 0, 2))                 # [C, H, Dv]
        u_scaled = u_delta * tail_decay[ci, :, :, None]                           # [H, M, Dv]
        state = state * g_total[ci, :, :, None] + u_scaled.transpose(0, 2, 1) @ kc[ci]

    out = mx.concatenate(out_chunks, axis=0)                                      # [N*C, H, Dv]
    return out[:t_len]


def _make_linear(
    weights: Dict[str, mx.array],
    prefix: str,
    qcfg: Dict[str, Any],
) -> FrozenLinear:
    w = weights[f"{prefix}.weight"]
    s = weights.get(f"{prefix}.scales")
    b = weights.get(f"{prefix}.biases")
    sub = qcfg.get(prefix)
    if isinstance(sub, dict):
        bits = int(sub.get("bits", 4))
        gs = int(sub.get("group_size", 64))
    else:
        bits = int(qcfg.get("bits", 4))
        gs = int(qcfg.get("group_size", 64))
    return FrozenLinear(w, s, b, bits=bits, group_size=gs)


class NanoGdpMixer(nn.Module):
    def __init__(
        self,
        layer_idx: int,
        weights: Dict[str, mx.array],
        qcfg: Dict[str, Any],
        cfg: Dict[str, Any],
        lora_rank: int = 0,
        lora_scale: float = 2.0,
    ):
        super().__init__()
        p = f"model.layers.{layer_idx}.linear_attn"
        gdp = cfg.get("gdp", {}) or {}
        self.n_heads = int(gdp.get("n_v_heads", 24))
        self.dk = int(gdp.get("qk_head_dim", 128))
        self.dv = int(gdp.get("v_head_dim", 64))
        self.r_cnt = int(gdp.get("num_householder", 3))
        self.k_size = int(gdp.get("conv_kernel_size", 4))
        decay_cfg = gdp.get("decay") if isinstance(gdp.get("decay"), dict) else {}
        self.decay_lb = gdp.get("decay_lower_bound", decay_cfg.get("lower_bound"))
        self.eps = float(cfg.get("norm_eps", 1e-5))

        self.q_proj = _make_linear(weights, f"{p}.q_proj", qcfg)
        self.k_proj = _make_linear(weights, f"{p}.k_proj", qcfg)
        self.v_proj = _make_linear(weights, f"{p}.v_proj", qcfg)
        self.o_gate = _make_linear(weights, f"{p}.o_gate", qcfg)
        self.decay_proj = _make_linear(weights, f"{p}.decay_proj", qcfg)
        self.beta_proj = _make_linear(weights, f"{p}.beta_proj", qcfg)
        o_base = _make_linear(weights, f"{p}.o_proj", qcfg)
        v_inner = self.n_heads * self.dv
        h_dim = int(cfg.get("dim", 3072))
        if lora_rank > 0:
            self.o_proj = QuantLoRALinear(o_base, v_inner, h_dim, lora_rank, lora_scale, f"{p}.o_proj")
        else:
            self.o_proj = o_base
        self.conv_w = weights[f"{p}.conv1d.weight"].reshape(-1, self.k_size).astype(mx.bfloat16)  # [C, 4]
        self.a_log = weights[f"{p}.A_log"].astype(mx.float32)
        self.dt_bias = weights[f"{p}.dt_bias"].astype(mx.float32)
        self.o_norm = weights[f"{p}.o_norm"].astype(mx.bfloat16)

    def __call__(self, x: mx.array) -> mx.array:
        # x: [T, H]
        t_len = x.shape[0]
        q = self.q_proj(x)
        k = self.k_proj(x)
        v = self.v_proj(x)
        mixed = mx.concatenate([q, k, v], axis=-1)  # [T, conv_dim]
        # Causal depthwise conv1d (kernel_size=4) + SiLU
        pad = mx.zeros((self.k_size - 1, mixed.shape[1]), dtype=mx.bfloat16)
        mp = mx.concatenate([pad, mixed], axis=0)
        conv_out = mx.zeros_like(mixed, dtype=mx.float32)
        for tap in range(self.k_size):
            # tap=0 is oldest (t-3), tap=3 is current (t) matching conv1d.weight[:, tap]
            conv_out = conv_out + mp[tap : tap + t_len].astype(mx.float32) * self.conv_w[:, tap].astype(mx.float32)[None, :]
        conv_out = nn.silu(conv_out)

        d_q = self.n_heads * self.dk
        d_k = self.r_cnt * d_q
        qf = conv_out[:, :d_q].reshape(t_len, self.n_heads, self.dk)
        kf = conv_out[:, d_q : d_q + d_k].reshape(t_len, self.r_cnt, self.n_heads, self.dk)
        vf = conv_out[:, d_q + d_k :].reshape(t_len, self.r_cnt, self.n_heads, self.dv)

        qf = qf * mx.rsqrt(mx.sum(qf * qf, axis=-1, keepdims=True) + 1e-6) * (1.0 / math.sqrt(self.dk))
        kf = kf * mx.rsqrt(mx.sum(kf * kf, axis=-1, keepdims=True) + 1e-6)

        a_in = self.decay_proj(x).astype(mx.float32)
        g = mx.exp(-mx.exp(self.a_log)[None, :] * nn.softplus(a_in + self.dt_bias[None, :]))
        if self.decay_lb is not None:
            g = mx.clip(g, math.exp(float(self.decay_lb)), 1.0)
        beta = mx.sigmoid(self.beta_proj(x).astype(mx.float32)).reshape(t_len, self.r_cnt, self.n_heads)

        y = gdp_h3_chunked_wy(qf, kf, vf, g, beta, chunk_size=16)  # [T, H, Dv]
        gate = self.o_gate(x).astype(mx.float32).reshape(t_len, self.n_heads, self.dv)
        yg = y * nn.silu(gate)
        inv = mx.rsqrt(mx.mean(yg * yg, axis=-1, keepdims=True) + self.eps)
        yn = (yg * inv).reshape(t_len, self.n_heads * self.dv).astype(mx.bfloat16) * self.o_norm
        return self.o_proj(yn)


class NanoDsaMixer(nn.Module):
    """Exact NoPE MQA DSA (`16Q / 1KV, head_dim=256`); exact dense causal for `T <= 2048`!"""

    def __init__(
        self,
        layer_idx: int,
        weights: Dict[str, mx.array],
        qcfg: Dict[str, Any],
        cfg: Dict[str, Any],
        lora_rank: int = 0,
        lora_scale: float = 2.0,
    ):
        super().__init__()
        p = f"model.layers.{layer_idx}.self_attn"
        self.n_heads = int(cfg.get("n_heads", 16))
        self.n_kv_heads = int(cfg.get("n_kv_heads", 1))
        self.head_dim = int(cfg.get("head_dim", 256))
        self.scale = 1.0 / math.sqrt(self.head_dim)
        h_dim = int(cfg.get("dim", 3072))

        self.q_proj = _make_linear(weights, f"{p}.q_proj", qcfg)
        self.k_proj = _make_linear(weights, f"{p}.k_proj", qcfg)
        self.v_proj = _make_linear(weights, f"{p}.v_proj", qcfg)
        o_base = _make_linear(weights, f"{p}.o_proj", qcfg)
        if lora_rank > 0:
            self.o_proj = QuantLoRALinear(
                o_base, self.n_heads * self.head_dim, h_dim, lora_rank, lora_scale, f"{p}.o_proj"
            )
        else:
            self.o_proj = o_base

    def __call__(self, x: mx.array) -> mx.array:
        t_len = x.shape[0]
        q = self.q_proj(x).reshape(1, t_len, self.n_heads, self.head_dim).transpose(0, 2, 1, 3)
        k = self.k_proj(x).reshape(1, t_len, self.n_kv_heads, self.head_dim).transpose(0, 2, 1, 3)
        v = self.v_proj(x).reshape(1, t_len, self.n_kv_heads, self.head_dim).transpose(0, 2, 1, 3)
        out = mx.fast.scaled_dot_product_attention(q, k, v, scale=self.scale, mask="causal")
        out = out.transpose(0, 2, 1, 3).reshape(t_len, self.n_heads * self.head_dim)
        return self.o_proj(out)


class NanoDenseFfn(nn.Module):
    def __init__(self, layer_idx: int, weights: Dict[str, mx.array], qcfg: Dict[str, Any], clamp_scale: float):
        super().__init__()
        p = f"model.layers.{layer_idx}.mlp"
        self.clamp_scale = clamp_scale
        self.w1 = _make_linear(weights, f"{p}.w1", qcfg)
        self.w2 = _make_linear(weights, f"{p}.w2", qcfg)

    def __call__(self, x: mx.array) -> mx.array:
        return self.w2(clamped_sq_relu(self.w1(x), self.clamp_scale))


class NanoLatentMoE(nn.Module):
    def __init__(
        self,
        layer_idx: int,
        weights: Dict[str, mx.array],
        qcfg: Dict[str, Any],
        cfg: Dict[str, Any],
        lora_rank: int = 0,
        lora_scale: float = 2.0,
    ):
        super().__init__()
        p = f"model.layers.{layer_idx}.mlp"
        moe = cfg.get("moe", {}) or {}
        h_dim = int(cfg.get("dim", 3072))
        e_hid = int(moe.get("expert_hidden_dim", 4096))
        e_lat = int(moe.get("expert_latent_dim", 768))
        self.top_k = int(moe.get("num_experts_per_tok", 10))
        self.routed_scale = float(moe.get("routed_scale", 3.16))
        self.bias_space = str(moe.get("router_bias_space", "score")).lower()
        self.renorm = str(moe.get("renorm_strategy", "NORMALIZED_SIGMOID")).upper()
        self.clamp_scale = float(cfg.get("squared_relu_tanh_clamp_scale", 16.0))
        self.eps = float(cfg.get("norm_eps", 1e-5))

        sw1_base = _make_linear(weights, f"{p}.shared_experts.w1", qcfg)
        sw2_base = _make_linear(weights, f"{p}.shared_experts.w2", qcfg)
        up_base = _make_linear(weights, f"{p}.routed_expert_up_proj", qcfg)
        if lora_rank > 0:
            self.shared_w1 = QuantLoRALinear(sw1_base, h_dim, e_hid, lora_rank, lora_scale, f"{p}.shared_experts.w1")
            self.shared_w2 = QuantLoRALinear(sw2_base, e_hid, h_dim, lora_rank, lora_scale, f"{p}.shared_experts.w2")
            self.routed_up = QuantLoRALinear(up_base, e_lat, h_dim, lora_rank, lora_scale, f"{p}.routed_expert_up_proj")
        else:
            self.shared_w1 = sw1_base
            self.shared_w2 = sw2_base
            self.routed_up = up_base

        self.routed_down = _make_linear(weights, f"{p}.routed_expert_down_proj", qcfg)
        self.routed_norm = weights[f"{p}.routed_expert_norm.weight"].astype(mx.bfloat16)
        self.gate_w = weights[f"{p}.gate.weight"].astype(mx.float32)
        self.router_biases = weights[f"{p}.router_biases"].astype(mx.float32)
        self.sw1_w = weights[f"{p}.switch_mlp.w1.weight"]
        self.sw1_s = weights[f"{p}.switch_mlp.w1.scales"]
        self.sw2_w = weights[f"{p}.switch_mlp.w2.weight"]
        self.sw2_s = weights[f"{p}.switch_mlp.w2.scales"]

    def __call__(self, cur_ffn: mx.array, shortcut: mx.array) -> mx.array:
        # 1. Shared expert branch (KV-invariant LoRA on w1 & w2!)
        shared_out = self.shared_w2(clamped_sq_relu(self.shared_w1(cur_ffn), self.clamp_scale))

        # 2. Shortcut LatentMoE branch (native MXFP4 gather_qmm + KV-invariant LoRA on routed_up!)
        # Routing indices are discrete (stop_gradient); gradients flow through latent_in, topk_w, and routed_up!
        logits = shortcut.astype(mx.float32) @ self.gate_w.T
        probs = mx.sigmoid(logits)
        sel = (logits if self.bias_space == "logit" else probs) + self.router_biases[None, :]
        topk_idx = mx.stop_gradient(mx.argpartition(-sel, kth=self.top_k - 1, axis=-1)[:, : self.top_k].astype(mx.uint32))
        topk_p = mx.take_along_axis(probs, topk_idx, axis=-1)
        if self.renorm == "NORMALIZED_SIGMOID":
            topk_w = (topk_p / (mx.sum(topk_p, axis=-1, keepdims=True) + 1e-20)) * self.routed_scale
        else:
            topk_w = topk_p * self.routed_scale

        latent = self.routed_down(shortcut)  # [T, 768]
        # Native MXFP4 gather_qmm: [T, 1, 1, 768] x [E, 4096, 96] -> [T, K, 1, 4096]
        eh = mx.gather_qmm(
            latent[:, None, None, :],
            self.sw1_w,
            self.sw1_s,
            None,
            rhs_indices=topk_idx,
            transpose=True,
            group_size=32,
            bits=4,
            mode="mxfp4",
        )
        eh = clamped_sq_relu(eh, self.clamp_scale)
        eo = mx.gather_qmm(
            eh,
            self.sw2_w,
            self.sw2_s,
            None,
            rhs_indices=topk_idx,
            transpose=True,
            group_size=32,
            bits=4,
            mode="mxfp4",
        ).squeeze(2)  # [T, K, 768]
        routed = mx.sum(eo.astype(mx.float32) * topk_w[:, :, None], axis=1)  # [T, 768]
        routed_n = rms_norm(routed, self.routed_norm, self.eps)
        routed_out = self.routed_up(routed_n)
        return shared_out + routed_out


class NanoBlock(nn.Module):
    def __init__(
        self,
        layer_idx: int,
        weights: Dict[str, mx.array],
        qcfg: Dict[str, Any],
        cfg: Dict[str, Any],
        lora_rank: int = 0,
        lora_scale: float = 2.0,
    ):
        super().__init__()
        p = f"model.layers.{layer_idx}"
        self.eps = float(cfg.get("norm_eps", 1e-5))
        self.in_norm = weights[f"{p}.input_layernorm.weight"].astype(mx.bfloat16)
        self.attn_r = weights[f"{p}.attn_conn.read_weight"].astype(mx.float32)
        self.attn_w = weights[f"{p}.attn_conn.write_weight"].astype(mx.float32)
        self.attn_ret = weights[f"{p}.attn_conn.retain_weight"].astype(mx.float32)

        self.is_dsa = f"{p}.self_attn.q_proj.weight" in weights
        if self.is_dsa:
            self.mixer = NanoDsaMixer(layer_idx, weights, qcfg, cfg, lora_rank, lora_scale)
        else:
            self.mixer = NanoGdpMixer(layer_idx, weights, qcfg, cfg, lora_rank, lora_scale)

        self.has_moe = f"{p}.mlp.switch_mlp.w1.weight" in weights
        self.has_dense = f"{p}.mlp.w1.weight" in weights
        self.has_ffn = self.has_moe or self.has_dense
        if self.has_ffn:
            self.post_norm = weights[f"{p}.post_attention_layernorm.weight"].astype(mx.bfloat16)
            self.ffn_r = weights[f"{p}.ffn_conn.read_weight"].astype(mx.float32)
            self.ffn_w = weights[f"{p}.ffn_conn.write_weight"].astype(mx.float32)
            self.ffn_ret = weights[f"{p}.ffn_conn.retain_weight"].astype(mx.float32)
        if self.has_moe:
            self.sc_r = weights[f"{p}.shortcut_read_weight"].astype(mx.float32)
            self.sc_norm = weights[f"{p}.shortcut_pre_norm.weight"].astype(mx.bfloat16)
            self.ffn = NanoLatentMoE(layer_idx, weights, qcfg, cfg, lora_rank, lora_scale)
        elif self.has_dense:
            clamp = float(cfg.get("squared_relu_tanh_clamp_scale", 16.0))
            self.ffn = NanoDenseFfn(layer_idx, weights, qcfg, clamp)
        else:
            self.ffn = None

    def _wide_read(self, streams: mx.array, rw: mx.array, norm_w: mx.array) -> mx.array:
        # streams: [T, 3, H] float32, rw: [3] float32
        x = mx.sum(streams * rw[None, :, None], axis=1)
        return rms_norm(x, norm_w, self.eps)

    def _wide_write(self, streams: mx.array, ret: mx.array, ww: mx.array, upd: mx.array) -> mx.array:
        return streams * ret[None, :, None] + ww[None, :, None] * upd.astype(mx.float32)[:, None, :]

    def __call__(self, streams: mx.array) -> mx.array:
        shortcut = self._wide_read(streams, self.sc_r, self.sc_norm) if self.has_moe else None
        cur = self._wide_read(streams, self.attn_r, self.in_norm)
        attn_out = self.mixer(cur)
        streams = self._wide_write(streams, self.attn_ret, self.attn_w, attn_out)
        if self.has_ffn:
            cur_ffn = self._wide_read(streams, self.ffn_r, self.post_norm)
            if self.has_moe:
                ffn_out = self.ffn(cur_ffn, shortcut)
            else:
                ffn_out = self.ffn(cur_ffn)
            streams = self._wide_write(streams, self.ffn_ret, self.ffn_w, ffn_out)
        return streams


class NanoTailModel(nn.Module):
    """Trainable tail `[start_layer .. num_layers)` + head readout + frozen Q4 `lm_head`."""

    def __init__(
        self,
        st: ShardedSafetensors,
        cfg: Dict[str, Any],
        start_layer: int,
        num_layers: int,
        lora_rank: int,
        lora_scale: float,
    ):
        super().__init__()
        qcfg = cfg.get("quantization", {}) if isinstance(cfg.get("quantization"), dict) else {}
        self.eps = float(cfg.get("norm_eps", 1e-5))
        self.start_layer = start_layer
        self.num_layers = num_layers
        self.lora_rank = lora_rank
        self.lora_scale = lora_scale

        # Load tail layers
        blocks = []
        for li in range(start_layer, num_layers):
            lkeys = st.keys_with_prefix(f"model.layers.{li}.")
            lw = st.load_keys(lkeys)
            blocks.append(NanoBlock(li, lw, qcfg, cfg, lora_rank=lora_rank, lora_scale=lora_scale))
        self.blocks = blocks

        head_keys = ["model.head_read_weight", "model.norm.weight", "lm_head.weight", "lm_head.scales", "lm_head.biases"]
        hw = st.load_keys(head_keys)
        self.head_r = hw["model.head_read_weight"].astype(mx.float32)
        self.final_norm = hw["model.norm.weight"].astype(mx.bfloat16)
        self.lm_head = _make_linear(hw, "lm_head", qcfg)

        # Freeze everything, then unfreeze ONLY QuantLoRALinear.{lora_a, lora_b}!
        self.freeze()
        self.lora_modules: List[QuantLoRALinear] = []
        for _, mod in self.named_modules():
            if isinstance(mod, QuantLoRALinear):
                mod.unfreeze(keys=["lora_a", "lora_b"])
                self.lora_modules.append(mod)

    def forward_logits(self, streams_in: mx.array, use_checkpoint: bool = True) -> mx.array:
        s = streams_in.astype(mx.float32)
        for blk in self.blocks:
            if use_checkpoint:
                def _run(params, x, _b=blk):
                    _b.update(params)
                    return _b(x)
                s = mx.checkpoint(_run)(blk.trainable_parameters(), s)
            else:
                s = blk(s)
        h = mx.sum(s * self.head_r[None, :, None], axis=1)
        hn = rms_norm(h, self.final_norm, self.eps)
        return self.lm_head(hn).astype(mx.float32)

    def export_lora_tensors(self) -> Dict[str, mx.array]:
        out: Dict[str, mx.array] = {}
        for mod in self.lora_modules:
            out[f"{mod.key_prefix}.lora_a"] = mod.lora_a.astype(mx.bfloat16)
            out[f"{mod.key_prefix}.lora_b"] = mod.lora_b.astype(mx.bfloat16)
        return out


# ---------------------------------------------------------------------------
# Stage-1 Low-RAM Frozen Prefix Streaming (< 4 GiB Peak RAM!)
# ---------------------------------------------------------------------------

def precompute_prefix_streams(
    st: ShardedSafetensors,
    cfg: Dict[str, Any],
    sequences: Sequence[List[int]],
    start_layer: int,
) -> List[np.ndarray]:
    """Stream layers `0..start_layer-1` ONE LAYER AT A TIME to produce exact `[T, 3, H]` BF16 states."""
    qcfg = cfg.get("quantization", {}) if isinstance(cfg.get("quantization"), dict) else {}
    ew = st.load_keys(["model.embed_tokens.weight", "model.embed_tokens.scales", "model.embed_tokens.biases"])
    emb_w = ew["model.embed_tokens.weight"]
    emb_s = ew.get("model.embed_tokens.scales")
    emb_b = ew.get("model.embed_tokens.biases")
    sub = qcfg.get("model.embed_tokens")
    ebits = int(sub.get("bits", 4)) if isinstance(sub, dict) else int(qcfg.get("bits", 4))
    egs = int(sub.get("group_size", 64)) if isinstance(sub, dict) else int(qcfg.get("group_size", 64))

    states_u16: List[np.ndarray] = []
    for seq in sequences:
        ids = mx.array(seq, dtype=mx.int32)
        if emb_s is not None and emb_b is not None:
            e = mx.dequantize(emb_w[ids], emb_s[ids], emb_b[ids], group_size=egs, bits=ebits).astype(mx.bfloat16)
        else:
            e = emb_w[ids].astype(mx.bfloat16)
        s = mx.repeat(e[:, None, :], 3, axis=1)  # [T, 3, H] BF16
        u16 = s.view(mx.uint16)
        mx.eval(u16)
        states_u16.append(np.array(u16, copy=True))
    del ew, emb_w, emb_s, emb_b
    mx.clear_cache()
    gc.collect()

    for li in range(start_layer):
        lkeys = st.keys_with_prefix(f"model.layers.{li}.")
        lw = st.load_keys(lkeys)
        blk = NanoBlock(li, lw, qcfg, cfg, lora_rank=0)
        for i in range(len(states_u16)):
            s_in = mx.array(states_u16[i]).view(mx.bfloat16).astype(mx.float32)
            s_out = blk(s_in).astype(mx.bfloat16).view(mx.uint16)
            mx.eval(s_out)
            states_u16[i] = np.array(s_out, copy=True)
        del blk, lw
        mx.clear_cache()
        if (li + 1) % 4 == 0 or li + 1 == start_layer:
            rss = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / (1024 * 1024)
            print(f"[train_nano_lora] stage-1 prefix layer {li + 1}/{start_layer} done (peak_rss={rss:.0f} MB)", flush=True)
    return states_u16


# ---------------------------------------------------------------------------
# Main LoRA Instinct Training Loop
# ---------------------------------------------------------------------------

def load_jsonl_dataset(data_path: Path, cluster: Optional[str] = None) -> List[Dict[str, Any]]:
    rows: List[Dict[str, Any]] = []
    if data_path.is_dir():
        train_file = data_path / "train.jsonl"
        files = [train_file] if train_file.is_file() else sorted(data_path.glob("*.jsonl"))
    else:
        files = [data_path]
    for fp in files:
        for line in fp.read_text(encoding="utf-8").splitlines():
            line = line.strip()
            if not line:
                continue
            item = json.loads(line)
            if cluster and item.get("cluster") and item.get("cluster") != cluster:
                continue
            rows.append(item)
    return rows


def train_nano_lora(
    model_dir: Path,
    data_path: Path,
    output_path: Path,
    cluster: str = "nano-coding",
    rank: int = 16,
    scale: float = 2.0,
    start_layer: int = 28,
    iters: int = 40,
    grad_accum: int = 4,
    lr: float = 1e-4,
    max_seq_len: int = 1024,
    effort: str = "low",
    kl_coef: float = 0.08,
    think_lora_scale: float = 0.0,
    seed: int = 42,
    filter_cluster: Optional[str] = None,
    cache_prefix: Optional[Path] = None,
) -> Dict[str, Any]:
    t0 = time.time()
    random.seed(seed)
    np.random.seed(seed)
    mx.random.seed(seed)

    cfg = json.loads((model_dir / "config.json").read_text(encoding="utf-8"))
    st = ShardedSafetensors(model_dir)
    # Count blocks present in checkpoint
    num_layers = 0
    while st.contains(f"model.layers.{num_layers}.input_layernorm.weight"):
        num_layers += 1
    if num_layers == 0:
        raise RuntimeError(f"No model.layers.*.input_layernorm.weight found in {model_dir}")
    start_layer = max(0, min(start_layer, num_layers - 1))

    tok = TekkenV15Tokenizer(model_dir)
    raw_items = load_jsonl_dataset(data_path, cluster=filter_cluster)
    encoded: List[Tuple[int, List[int]]] = []
    for item in raw_items:
        pair = tok.encode_sft_example(item, effort=effort, max_seq_len=max_seq_len, action_only_loss=(think_lora_scale <= 0.0))
        if pair is not None:
            p_ids, full_ids = pair
            if len(full_ids) - len(p_ids) >= 2:
                encoded.append((len(p_ids), full_ids))
    if len(encoded) < 2:
        raise ValueError(f"Need >= 2 valid SFT examples in {data_path}, got {len(encoded)}")

    random.shuffle(encoded)
    n_val = max(1, min(6, len(encoded) // 5))
    val_set = encoded[:n_val]
    train_set = encoded[n_val:]
    print(
        f"[train_nano_lora] cluster={cluster} layers={start_layer}..{num_layers - 1}/{num_layers} "
        f"examples={len(train_set)} train / {len(val_set)} val (max_seq_len={max_seq_len})",
        flush=True,
    )

    # Stage 1: Exact frozen prefix streaming (< 5.5 GiB RAM!), optionally cached to disk for instant Stage-2 retries
    all_seqs = [seq for _, seq in (train_set + val_set)]
    all_states: Optional[List[np.ndarray]] = None
    if cache_prefix is not None and cache_prefix.is_file():
        npz = np.load(cache_prefix)
        if int(npz["count"]) == len(all_seqs) and int(npz["start_layer"]) == start_layer:
            all_states = [npz[f"s_{i}"] for i in range(len(all_seqs))]
            print(f"[train_nano_lora] loaded cached stage-1 states ({len(all_states)} seqs) from {cache_prefix}", flush=True)
    if all_states is None:
        all_states = precompute_prefix_streams(st, cfg, all_seqs, start_layer)
        if cache_prefix is not None:
            cache_prefix.parent.mkdir(parents=True, exist_ok=True)
            np.savez(
                cache_prefix,
                count=np.array(len(all_states)),
                start_layer=np.array(start_layer),
                **{f"s_{i}": arr for i, arr in enumerate(all_states)},
            )
            print(f"[train_nano_lora] cached stage-1 states -> {cache_prefix}", flush=True)
    train_states = all_states[: len(train_set)]
    val_states = all_states[len(train_set) :]

    # Stage 2: Load ONLY tail layers `[start_layer..num_layers)` + LoRA
    tail = NanoTailModel(st, cfg, start_layer, num_layers, rank, scale)
    n_params = sum(v.size for _, v in tree_flatten(tail.trainable_parameters()))
    print(
        f"[train_nano_lora] attached {len(tail.lora_modules)} KV-invariant LoRA modules "
        f"(rank={rank}, scale={scale}, trainable={n_params / 1e6:.2f}M params)",
        flush=True,
    )

    def eval_loss(dataset, states) -> float:
        tot = 0.0
        for (p_len, full_ids), st_u16 in zip(dataset, states):
            s_in = mx.array(st_u16).view(mx.bfloat16)
            logits = tail.forward_logits(s_in, use_checkpoint=False)
            # Next-token shift on completion tokens ONLY `[p_len-1 .. len-2]` -> targets `[p_len .. len-1]`
            comp_logits = logits[p_len - 1 : -1]
            targets = mx.array(full_ids[p_len:], dtype=mx.int32)
            loss = mx.mean(nn.losses.cross_entropy(comp_logits, targets))
            mx.eval(loss)
            tot += float(loss.item())
        return tot / max(1, len(dataset))

    base_val_loss = eval_loss(val_set, val_states)
    print(f"[train_nano_lora] baseline val_loss={base_val_loss:.4f}", flush=True)

    # Precompute compact top-32 base logit anchors for KL-to-base regularization!
    kl_anchors: Optional[List[Tuple[np.ndarray, np.ndarray, np.ndarray]]] = None
    if kl_coef > 0.0:
        kl_anchors = []
        k_top = 32
        for (p_len, full_ids), st_u16 in zip(train_set, train_states):
            s_in = mx.array(st_u16).view(mx.bfloat16)
            logits = tail.forward_logits(s_in, use_checkpoint=False)[p_len - 1 : -1]
            k_eff = min(k_top, logits.shape[-1])
            t_idx = mx.argpartition(-logits, kth=k_eff - 1, axis=-1)[:, :k_eff]
            t_val = mx.take_along_axis(logits, t_idx, axis=-1)
            t_p = mx.softmax(t_val, axis=-1)
            t_lp = mx.log(mx.maximum(t_p, 1e-12))
            mx.eval(t_idx, t_p, t_lp)
            kl_anchors.append((
                np.array(t_idx, dtype=np.int32, copy=True),
                np.array(t_p, dtype=np.float16, copy=True),
                np.array(t_lp, dtype=np.float16, copy=True),
            ))
        print(f"[train_nano_lora] cached top-32 KL base anchors (kl_coef={kl_coef})", flush=True)

    def _step_loss(model: NanoTailModel, s_u16: np.ndarray, p_len: int, targets: mx.array, anc) -> mx.array:
        s_in = mx.array(s_u16).view(mx.bfloat16)
        logits = model.forward_logits(s_in, use_checkpoint=True)
        comp_logits = logits[p_len - 1 : -1]
        ce = mx.mean(nn.losses.cross_entropy(comp_logits, targets))
        if kl_coef > 0.0 and anc is not None:
            a_idx, a_p, a_lp = anc
            log_z = mx.logsumexp(comp_logits, axis=-1, keepdims=True)
            cand_lp = mx.take_along_axis(comp_logits, mx.array(a_idx), axis=-1) - log_z
            kl = mx.mean(mx.maximum(mx.sum(mx.array(a_p, dtype=mx.float32) * (mx.array(a_lp, dtype=mx.float32) - cand_lp), axis=-1), 0.0))
            return ce + kl_coef * kl
        return ce

    loss_and_grad = nn.value_and_grad(tail, _step_loss)
    optimizer = optim.AdamW(learning_rate=lr, weight_decay=1e-2)

    best_val_loss = base_val_loss
    best_tensors: Optional[Dict[str, mx.array]] = None
    eval_every = max(5, iters // 4)
    rng = np.random.default_rng(seed)

    for step in range(1, iters + 1):
        warm = max(3, iters // 10)
        if step <= warm:
            cur_lr = lr * (step / warm)
        else:
            prog = (step - warm) / max(1, iters - warm)
            cur_lr = lr * 0.1 + 0.9 * lr * 0.5 * (1.0 + math.cos(math.pi * prog))
        optimizer.learning_rate = cur_lr

        accum_grads = None
        step_loss_val = 0.0
        for _ in range(grad_accum):
            ei = int(rng.integers(0, len(train_set)))
            p_len, full_ids = train_set[ei]
            targets = mx.array(full_ids[p_len:], dtype=mx.int32)
            anc = kl_anchors[ei] if kl_anchors is not None else None
            loss, grads = loss_and_grad(tail, train_states[ei], p_len, targets, anc)
            mx.eval(loss, grads)
            step_loss_val += float(loss.item()) / grad_accum
            if accum_grads is None:
                accum_grads = grads
            else:
                from mlx.utils import tree_map
                accum_grads = tree_map(lambda a, b: a + b, accum_grads, grads)
        from mlx.utils import tree_map
        accum_grads = tree_map(lambda g: g.astype(mx.float32) / float(grad_accum), accum_grads)
        accum_grads, gnorm = optim.clip_grad_norm(accum_grads, max_norm=1.0)
        mx.eval(gnorm)
        gnorm_val = float(gnorm.item())
        if math.isfinite(step_loss_val) and math.isfinite(gnorm_val):
            optimizer.update(tail, accum_grads)
            mx.eval(tail.trainable_parameters(), optimizer.state)
        else:
            print(f"[train_nano_lora] WARN step {step}: non-finite loss={step_loss_val} gnorm={gnorm_val}, skipped!", flush=True)

        if step == 1 or step % eval_every == 0 or step == iters:
            vl = eval_loss(val_set, val_states)
            rss = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / (1024 * 1024)
            print(
                f"[train_nano_lora] step {step:3d}/{iters} train_loss={step_loss_val:.4f} "
                f"val_loss={vl:.4f} gnorm={gnorm_val:.3f} lr={cur_lr:.2e} peak_rss={rss:.0f} MB",
                flush=True,
            )
            if vl < best_val_loss:
                best_val_loss = vl
                best_tensors = {k: mx.array(v) for k, v in tail.export_lora_tensors().items()}
                mx.eval(list(best_tensors.values()))

    export_tensors = best_tensors if best_tensors is not None else tail.export_lora_tensors()
    wall_s = time.time() - t0
    peak_rss_mb = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / (1024 * 1024)
    meta = {
        "name": cluster,
        "lora_rank": str(rank),
        "lora_alpha": f"{rank * scale:.4f}",
        "lora_scale": f"{scale:.6f}",
        "think_lora_scale": f"{think_lora_scale:.4f}",
        "objective": "sft+kl",
        "start_layer": str(start_layer),
        "description": f"Nano KV-invariant coding Instinct ({cluster}, L{start_layer}..{num_layers - 1}, val_loss {base_val_loss:.3f}->{best_val_loss:.3f})",
        "base_val_loss": f"{base_val_loss:.5f}",
        "best_val_loss": f"{best_val_loss:.5f}",
    }
    save_safetensors_bf16(output_path, export_tensors, meta)
    print(
        f"[train_nano_lora] saved {output_path} ({output_path.stat().st_size / 1e6:.2f} MB, "
        f"{len(export_tensors)} tensors) | val_loss {base_val_loss:.4f} -> {best_val_loss:.4f} | "
        f"wall={wall_s:.1f}s peak_rss={peak_rss_mb:.0f} MB",
        flush=True,
    )
    return {
        "output": str(output_path),
        "cluster": cluster,
        "modules": len(tail.lora_modules),
        "base_val_loss": round(base_val_loss, 5),
        "best_val_loss": round(best_val_loss, 5),
        "wall_s": round(wall_s, 2),
        "peak_rss_mb": round(peak_rss_mb, 1),
    }


# ---------------------------------------------------------------------------
# Fast Synthetic End-to-End Smoke Test (WY GDP-H3 Parity + MXFP4 LoRA Train)
# ---------------------------------------------------------------------------

def run_smoke_test() -> None:
    print("[smoke-test] 1. Verifying algebraic 6-step Neumann WY GDP-H3 vs naive step recurrence...", flush=True)
    mx.random.seed(11)
    t_len, r_cnt, h_cnt, dk, dv = 37, 3, 4, 16, 8
    q = mx.random.normal((t_len, h_cnt, dk))
    q = q * mx.rsqrt(mx.sum(q * q, axis=-1, keepdims=True) + 1e-6) * (1.0 / math.sqrt(dk))
    k = mx.random.normal((t_len, r_cnt, h_cnt, dk))
    k = k * mx.rsqrt(mx.sum(k * k, axis=-1, keepdims=True) + 1e-6)
    v = mx.random.normal((t_len, r_cnt, h_cnt, dv)) * 0.3
    g = mx.sigmoid(mx.random.normal((t_len, h_cnt)) + 2.0)
    beta = mx.sigmoid(mx.random.normal((t_len, r_cnt, h_cnt)))

    y_ref = gdp_h3_recurrent_naive(q, k, v, g, beta)
    y_wy = gdp_h3_chunked_wy(q, k, v, g, beta, chunk_size=16)
    mx.eval(y_ref, y_wy)
    err = float(mx.max(mx.abs(y_ref - y_wy)).item())
    print(f"[smoke-test] WY GDP-H3 max abs err vs naive (T={t_len}, C=16): {err:.7f}", flush=True)
    assert err < 2e-5, f"WY GDP-H3 mismatch: {err}"

    # Verify VJP parity too!
    def f_ref(v_in): return mx.sum(gdp_h3_recurrent_naive(q, k, v_in, g, beta) ** 2)
    def f_wy(v_in): return mx.sum(gdp_h3_chunked_wy(q, k, v_in, g, beta, chunk_size=16) ** 2)
    g_ref = mx.grad(f_ref)(v)
    g_wy = mx.grad(f_wy)(v)
    mx.eval(g_ref, g_wy)
    g_err = float(mx.max(mx.abs(g_ref - g_wy)).item())
    print(f"[smoke-test] WY GDP-H3 grad max abs err vs naive: {g_err:.7f}", flush=True)
    assert g_err < 1e-4, f"WY GDP-H3 grad mismatch: {g_err}"

    print("[smoke-test] 2. Testing 2-stage low-RAM MXFP4 + Q4_G64 Nano LoRA training & export...", flush=True)
    with tempfile.TemporaryDirectory(prefix="chonk-nano-lora-smoke-") as td:
        root = Path(td)
        mdir = root / "model"
        mdir.mkdir()
        H, E_HID, E_LAT, V, E_NUM = 64, 128, 64, 64, 16
        NH_GDP, DK, DV, R = 2, 32, 32, 3
        NH_DSA, HD_DSA = 4, 16
        cfg = {
            "dim": H, "n_heads": NH_DSA, "n_kv_heads": 1, "head_dim": HD_DSA,
            "hidden_dim": 128, "norm_eps": 1e-5, "vocab_size": V,
            "squared_relu_tanh_clamp_scale": 16.0,
            "gdp": {"n_qk_heads": NH_GDP, "n_v_heads": NH_GDP, "qk_head_dim": DK, "v_head_dim": DV, "conv_kernel_size": 4, "num_householder": R},
            "moe": {"num_experts": E_NUM, "num_experts_per_tok": 4, "routed_scale": 3.16, "expert_hidden_dim": E_HID, "expert_latent_dim": E_LAT, "renorm_strategy": "NORMALIZED_SIGMOID", "router_bias_space": "score"},
            "quantization": {"bits": 4, "group_size": 64, "mode": "affine"},
        }
        (mdir / "config.json").write_text(json.dumps(cfg))
        # Minimal tekken.json (byte vocab)
        tekken = {
            "config": {"default_num_special_tokens": 16, "default_vocab_size": V},
            "special_tokens": [
                {"rank": 1, "token_str": "<s>"}, {"rank": 2, "token_str": "</s>"},
                {"rank": 3, "token_str": "[INST]"}, {"rank": 4, "token_str": "[/INST]"},
                {"rank": 5, "token_str": "[TOOL_CALLS]"}, {"rank": 6, "token_str": "[AVAILABLE_TOOLS]"},
                {"rank": 7, "token_str": "[/AVAILABLE_TOOLS]"}, {"rank": 8, "token_str": "[TOOL_RESULTS]"},
                {"rank": 9, "token_str": "[/TOOL_RESULTS]"}, {"rank": 10, "token_str": "[SYSTEM_PROMPT]"},
                {"rank": 11, "token_str": "[/SYSTEM_PROMPT]"}, {"rank": 12, "token_str": "[ARGS]"},
                {"rank": 13, "token_str": "[THINK]"}, {"rank": 14, "token_str": "[/THINK]"},
                {"rank": 15, "token_str": "[MODEL_SETTINGS]"}, {"rank": 0, "token_str": "[/MODEL_SETTINGS]"},
            ],
            "vocab": [{"rank": i, "token_bytes": base64.b64encode(bytes([i])).decode()} for i in range(V - 16)],
        }
        (mdir / "tekken.json").write_text(json.dumps(tekken))

        tensors: Dict[str, Tuple[mx.array, str]] = {}
        def add_q4(name: str, out_d: int, in_d: int):
            w = mx.random.normal((out_d, in_d)).astype(mx.bfloat16) * 0.1
            wq, ws, wb = mx.quantize(w, group_size=64, bits=4, mode="affine")
            tensors[f"{name}.weight"] = (wq, "U32")
            tensors[f"{name}.scales"] = (ws, "BF16")
            tensors[f"{name}.biases"] = (wb, "BF16")
        def add_mxfp4(name: str, shape: Tuple[int, ...]):
            w = mx.random.normal(shape).astype(mx.bfloat16) * 0.1
            wq, ws = mx.quantize(w, group_size=32, bits=4, mode="mxfp4")
            tensors[f"{name}.weight"] = (wq, "U32")
            tensors[f"{name}.scales"] = (ws, "U8")

        add_q4("model.embed_tokens", V, H)
        add_q4("lm_head", V, H)
        tensors["model.head_read_weight"] = (mx.array([0.34, 0.33, 0.33], dtype=mx.float32), "F32")
        tensors["model.norm.weight"] = (mx.ones((H,), dtype=mx.bfloat16), "BF16")
        # 2 layers: L0 = GDP + MoE, L1 = DSA + MoE
        for li, is_dsa in [(0, False), (1, True)]:
            p = f"model.layers.{li}"
            tensors[f"{p}.input_layernorm.weight"] = (mx.ones((H,), dtype=mx.bfloat16), "BF16")
            tensors[f"{p}.post_attention_layernorm.weight"] = (mx.ones((H,), dtype=mx.bfloat16), "BF16")
            for c in ("attn_conn", "ffn_conn"):
                tensors[f"{p}.{c}.read_weight"] = (mx.array([0.34, 0.33, 0.33], dtype=mx.float32), "F32")
                tensors[f"{p}.{c}.write_weight"] = (mx.array([0.5, 0.5, 0.5], dtype=mx.float32), "F32")
                tensors[f"{p}.{c}.retain_weight"] = (mx.array([0.95, 0.95, 0.95], dtype=mx.float32), "F32")
            if is_dsa:
                add_q4(f"{p}.self_attn.q_proj", NH_DSA * HD_DSA, H)
                add_q4(f"{p}.self_attn.k_proj", HD_DSA, H)
                add_q4(f"{p}.self_attn.v_proj", HD_DSA, H)
                add_q4(f"{p}.self_attn.o_proj", H, NH_DSA * HD_DSA)
            else:
                dq = NH_GDP * DK
                add_q4(f"{p}.linear_attn.q_proj", dq, H)
                add_q4(f"{p}.linear_attn.k_proj", R * dq, H)
                add_q4(f"{p}.linear_attn.v_proj", R * NH_GDP * DV, H)
                add_q4(f"{p}.linear_attn.o_gate", NH_GDP * DV, H)
                add_q4(f"{p}.linear_attn.o_proj", H, NH_GDP * DV)
                tensors[f"{p}.linear_attn.decay_proj.weight"] = (mx.random.normal((NH_GDP, H)).astype(mx.bfloat16) * 0.1, "BF16")
                tensors[f"{p}.linear_attn.beta_proj.weight"] = (mx.random.normal((R * NH_GDP, H)).astype(mx.bfloat16) * 0.1, "BF16")
                tensors[f"{p}.linear_attn.conv1d.weight"] = (mx.random.normal((dq + R * dq + R * NH_GDP * DV, 4, 1)).astype(mx.bfloat16) * 0.1, "BF16")
                tensors[f"{p}.linear_attn.A_log"] = (mx.zeros((NH_GDP,), dtype=mx.float32), "F32")
                tensors[f"{p}.linear_attn.dt_bias"] = (mx.zeros((NH_GDP,), dtype=mx.float32), "F32")
                tensors[f"{p}.linear_attn.o_norm"] = (mx.ones((NH_GDP * DV,), dtype=mx.bfloat16), "BF16")
            tensors[f"{p}.shortcut_read_weight"] = (mx.array([0.34, 0.33, 0.33], dtype=mx.float32), "F32")
            tensors[f"{p}.shortcut_pre_norm.weight"] = (mx.ones((H,), dtype=mx.bfloat16), "BF16")
            tensors[f"{p}.mlp.gate.weight"] = (mx.random.normal((E_NUM, H)).astype(mx.bfloat16) * 0.1, "BF16")
            tensors[f"{p}.mlp.router_biases"] = (mx.zeros((E_NUM,), dtype=mx.float32), "F32")
            add_q4(f"{p}.mlp.routed_expert_down_proj", E_LAT, H)
            add_q4(f"{p}.mlp.routed_expert_up_proj", H, E_LAT)
            tensors[f"{p}.mlp.routed_expert_norm.weight"] = (mx.ones((E_LAT,), dtype=mx.bfloat16), "BF16")
            add_q4(f"{p}.mlp.shared_experts.w1", E_HID, H)
            add_q4(f"{p}.mlp.shared_experts.w2", H, E_HID)
            add_mxfp4(f"{p}.mlp.switch_mlp.w1", (E_NUM, E_HID, E_LAT))
            add_mxfp4(f"{p}.mlp.switch_mlp.w2", (E_NUM, E_LAT, E_HID))

        # Write mixed-dtype safetensors
        hdr: Dict[str, Any] = {"__metadata__": {}}
        blobs: List[bytes] = []
        off = 0
        for name in sorted(tensors.keys()):
            arr, dt = tensors[name]
            mx.eval(arr)
            if dt == "U32":
                raw = np.array(arr.astype(mx.uint32), copy=False).tobytes()
            elif dt == "U8":
                raw = np.array(arr.astype(mx.uint8), copy=False).tobytes()
            elif dt == "F32":
                raw = np.array(arr.astype(mx.float32), copy=False).tobytes()
            else:
                raw = np.array(arr.astype(mx.bfloat16).view(mx.uint16), copy=False).tobytes()
            hdr[name] = {"dtype": dt, "shape": list(arr.shape), "data_offsets": [off, off + len(raw)]}
            blobs.append(raw)
            off += len(raw)
        hb = json.dumps(hdr, separators=(",", ":")).encode("utf-8")
        hb += b" " * ((8 - len(hb) % 8) % 8)
        with open(mdir / "model.safetensors", "wb") as f:
            f.write(struct.pack("<Q", len(hb)))
            f.write(hb)
            for b in blobs:
                f.write(b)

        ds = root / "train.jsonl"
        with open(ds, "w") as f:
            for i in range(6):
                f.write(json.dumps({
                    "messages": [{"role": "user", "content": f"fix bug {i}"}],
                    "gold_tool_calls": [{"name": "edit_file", "arguments": {"path": "a.ts", "target": "x", "replacement": "y"}}],
                }) + "\n")

        out_st = root / "smoke-instinct.safetensors"
        res = train_nano_lora(
            model_dir=mdir, data_path=ds, output_path=out_st,
            cluster="smoke-instinct", rank=4, scale=2.0, start_layer=1,
            iters=12, grad_accum=2, lr=5e-3, max_seq_len=128, effort="low", kl_coef=0.05,
        )
        assert out_st.is_file()
        assert res["best_val_loss"] < res["base_val_loss"], f"Val loss did not drop: {res}"
        print(f"[smoke-test] PASSED! {res}", flush=True)


def main() -> None:
    ap = argparse.ArgumentParser(description="Pure-MLX 2-stage KV-invariant LoRA Instinct trainer for Mistral 5 Nano.")
    ap.add_argument("--smoke-test", action="store_true")
    ap.add_argument("--model", type=Path, default=None, help="Local Nano MLX checkpoint directory")
    ap.add_argument("--data", type=Path, default=None, help="JSONL file or dataset directory (train.jsonl)")
    ap.add_argument("--output", type=Path, default=None, help="Output .safetensors path")
    ap.add_argument("--cluster", type=str, default="surgical-editor")
    ap.add_argument("--filter-cluster", type=str, default=None)
    ap.add_argument("--rank", type=int, default=16)
    ap.add_argument("--scale", type=float, default=2.0)
    ap.add_argument("--start-layer", type=int, default=28)
    ap.add_argument("--iters", type=int, default=40)
    ap.add_argument("--grad-accum", type=int, default=4)
    ap.add_argument("--lr", type=float, default=1e-4)
    ap.add_argument("--max-seq-len", type=int, default=1024)
    ap.add_argument("--effort", type=str, default="low")
    ap.add_argument("--kl-coef", type=float, default=0.08)
    ap.add_argument("--think-lora-scale", type=float, default=0.0)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--cache-prefix", type=Path, default=None, help="Optional .npz cache for Stage-1 frozen prefix states")
    args = ap.parse_args()

    if args.smoke_test:
        run_smoke_test()
        return
    if not args.model or not args.data or not args.output:
        ap.error("--model, --data, and --output are required unless --smoke-test is passed")

    res = train_nano_lora(
        model_dir=args.model,
        data_path=args.data,
        output_path=args.output,
        cluster=args.cluster,
        rank=args.rank,
        scale=args.scale,
        start_layer=args.start_layer,
        iters=args.iters,
        grad_accum=args.grad_accum,
        lr=args.lr,
        max_seq_len=args.max_seq_len,
        effort=args.effort,
        kl_coef=args.kl_coef,
        think_lora_scale=args.think_lora_scale,
        seed=args.seed,
        filter_cluster=args.filter_cluster,
        cache_prefix=args.cache_prefix,
    )
    print(json.dumps(res, indent=2), flush=True)


if __name__ == "__main__":
    main()
