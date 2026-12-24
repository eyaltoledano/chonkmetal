#!/usr/bin/env python3
"""
Standalone Zero-95B-RAM Online DFlash2 Drafter LoRA Trainer (Apple Silicon MLX)
for Mistral 5 Nano (`NemoChonk-Nano-95B-A7B-Preview` + `DFlash2-Code`).

Trains compact rank-16 KV-invariant LoRA adapters (~9 MB BF16, 25 modules across
5 layers) directly from `.df2span` replay traces captured live by `chonkmetal`
(`--replay-dir <DIR>`, `CHONKMETAL_RECORD_DFLASH=1`, or `POST /config/dflash-record`).

Key properties:
- Never loads the 95B Nano transformer (~50 GiB). Loads ONLY:
    1. 5-layer `DFlash2DraftModel` weights (~1.84 GB BF16)
    2. Frozen Nano `embed_tokens` + `lm_head` Q4_G64 slices (~450 MB)
  Total peak RAM ~2.5-3.5 GB -> runs safely while `chonkmetal` keeps serving live!
- Leaves `fc`, `k_proj`, `v_proj`, dynamic convs, and `candidate_selector` frozen
  (`kv_modified=false`), adapting ONLY `q_proj`, `o_proj`, `mlp.gate_proj`,
  `mlp.up_proj`, and `mlp.down_proj` across all 5 layers (25 modules).
  Context KV tensors are precomputed ONCE per span before training, and active
  `chonkmetal` slot KV rings stay 100% valid across hot-reloads!
- Exact parity with `chonkmetal/src/dflash2.rs` + `chonkmetal/src/dflash2.metal`:
    * 4-tap `GroupedDynamicCausalConv` (`group_size=16`, `kernel_size=4`)
    * 24Q / 8KV GQA (`head_dim=128`), NeoX RoPE (`theta=10000`) on layers 0..3,
      NoPE global attention on layer 4, FP32 residual stream
    * Exact `CandidateSelector` (`rank=256`, `top_k=32`) `TREE_6` & `TREE_8` walk
- Enforces whole-span chronological holdout promotion gate (`val TREE_6 AL >= base + 0.08`,
  `val loss < base`, no thinking/action bucket regression) and hot-reloads via
  `POST /v1/drafter/reload` (`<0.4s` in-place fold, `0.00 ms` runtime overhead).
"""

from __future__ import annotations

import argparse
import json
import math
import os
import resource
import struct
import tempfile
import time
import urllib.request
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import mlx.core as mx
import mlx.nn as nn
import mlx.optimizers as optim
import numpy as np

REPLAY_MAGICS = (b"CKDF2SP1", b"Q4DF2SP1")
FLAG_ANCHOR = 1 << 0
FLAG_LOW_AL_MISS = 1 << 1
FLAG_THINKING = 1 << 2
FLAG_NON_NEURAL = 1 << 3

DEFAULT_TARGET_MODULES = (
    "self_attn.q_proj",
    "self_attn.o_proj",
    "mlp.gate_proj",
    "mlp.up_proj",
    "mlp.down_proj",
)


# ---------------------------------------------------------------------------
# Minimal dependency-free safetensors slice reader & writer
# ---------------------------------------------------------------------------

def _read_safetensors_header(path: Path) -> Tuple[Dict[str, Any], int]:
    with open(path, "rb") as f:
        hdr_len = struct.unpack("<Q", f.read(8))[0]
        hdr = json.loads(f.read(hdr_len).decode("utf-8"))
    return hdr, 8 + hdr_len


def _decode_st_bytes(raw: bytes, dtype: str, shape: Sequence[int]) -> mx.array:
    if dtype == "BF16":
        arr = np.frombuffer(raw, dtype=np.uint16).reshape(shape)
        return mx.array(arr).view(mx.bfloat16)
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


def load_safetensors_keys(path: Path, keys: Optional[Sequence[str]] = None) -> Dict[str, mx.array]:
    hdr, data_base = _read_safetensors_header(path)
    wanted = set(keys) if keys is not None else {k for k in hdr.keys() if k != "__metadata__"}
    out: Dict[str, mx.array] = {}
    with open(path, "rb") as f:
        for k in wanted:
            info = hdr.get(k)
            if info is None:
                continue
            s0, s1 = info["data_offsets"]
            f.seek(data_base + s0)
            raw = f.read(s1 - s0)
            out[k] = _decode_st_bytes(raw, info["dtype"], info["shape"])
    return out


def save_safetensors(
    path: Path,
    tensors: Dict[str, mx.array],
    metadata: Dict[str, str],
    dtype_str: str = "BF16",
) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    header: Dict[str, Any] = {"__metadata__": {str(k): str(v) for k, v in metadata.items()}}
    blobs: List[bytes] = []
    offset = 0
    for name in sorted(tensors.keys()):
        arr = tensors[name]
        if dtype_str == "BF16":
            arr_u16 = arr.astype(mx.bfloat16).view(mx.uint16)
            mx.eval(arr_u16)
            raw = np.array(arr_u16, copy=False).tobytes()
            st_dtype = "BF16"
        else:
            arr_f32 = arr.astype(mx.float32)
            mx.eval(arr_f32)
            raw = np.array(arr_f32, copy=False).tobytes()
            st_dtype = "F32"
        end = offset + len(raw)
        header[name] = {
            "dtype": st_dtype,
            "shape": list(arr.shape),
            "data_offsets": [offset, end],
        }
        blobs.append(raw)
        offset = end

    hdr_bytes = json.dumps(header, separators=(",", ":")).encode("utf-8")
    pad = (8 - (len(hdr_bytes) % 8)) % 8
    if pad:
        hdr_bytes += b" " * pad
    tmp = path.with_suffix(path.suffix + ".tmp")
    with open(tmp, "wb") as f:
        f.write(struct.pack("<Q", len(hdr_bytes)))
        f.write(hdr_bytes)
        for b in blobs:
            f.write(b)
    os.replace(tmp, path)


# ---------------------------------------------------------------------------
# Binary .df2span v1 replay reader (`CKDF2SP1` / `Q4DF2SP1`)
# ---------------------------------------------------------------------------

@dataclass
class ReplaySpan:
    path: Path
    meta: Dict[str, Any]
    tokens: np.ndarray      # [N] uint32
    flags: np.ndarray       # [N] uint8
    round_al: np.ndarray    # [N] uint8
    hidden_u16: np.ndarray  # [N, hidden_dim] uint16 (raw BF16)


@dataclass
class DraftExample:
    span_idx: int
    anchor_pos: int         # index inside span
    anchor_id: int
    targets: List[int]      # length = eval_slots (padded with 0)
    mask: List[float]       # length = eval_slots (1.0 valid, 0.0 pad)
    is_miss: bool
    orig_al: int
    is_thinking: bool = False
    is_non_neural: bool = False


def load_replay_span(path: Path) -> ReplaySpan:
    raw = path.read_bytes()
    if len(raw) < 12 or raw[:8] not in REPLAY_MAGICS:
        raise ValueError(f"Invalid .df2span magic in {path}")
    meta_len = struct.unpack_from("<I", raw, 8)[0]
    meta = json.loads(raw[12 : 12 + meta_len].decode("utf-8"))
    if meta.get("version") != 1:
        raise ValueError(f"Unsupported .df2span version {meta.get('version')} in {path}")
    n = int(meta["num_tokens"])
    hdim = int(meta["hidden_dim"])
    off = 12 + meta_len
    off += (8 - (off % 8)) % 8
    tokens = np.frombuffer(raw, dtype="<u4", count=n, offset=off).copy()
    off += n * 4
    flags = np.frombuffer(raw, dtype=np.uint8, count=n, offset=off).copy()
    off += n
    round_al = np.frombuffer(raw, dtype=np.uint8, count=n, offset=off).copy()
    off += n
    off += (8 - (off % 8)) % 8
    hidden_u16 = np.frombuffer(raw, dtype="<u2", count=n * hdim, offset=off).reshape(n, hdim).copy()
    return ReplaySpan(
        path=path,
        meta=meta,
        tokens=tokens,
        flags=flags,
        round_al=round_al,
        hidden_u16=hidden_u16,
    )


def extract_examples(
    spans: Sequence[ReplaySpan],
    prop_len: int = 8,
    min_ctx: int = 4,
    dense_stride: int = 0,
    include_non_neural: bool = False,
) -> List[DraftExample]:
    out: List[DraftExample] = []
    for si, sp in enumerate(spans):
        n = len(sp.tokens)
        if n <= min_ctx + 1:
            continue
        prompt_ctx = int(sp.meta.get("prompt_ctx_tokens", 0))
        chosen: List[Tuple[int, bool, int, bool, bool]] = []
        seen = set()
        for i in range(max(min_ctx, prompt_ctx), n - 1):
            fl = int(sp.flags[i])
            is_non_neural = bool(fl & FLAG_NON_NEURAL)
            if is_non_neural and not include_non_neural:
                continue
            if fl & FLAG_ANCHOR:
                chosen.append((
                    i,
                    bool(fl & FLAG_LOW_AL_MISS),
                    int(sp.round_al[i]),
                    bool(fl & FLAG_THINKING),
                    is_non_neural,
                ))
                seen.add(i)
        if dense_stride > 0:
            for i in range(max(min_ctx, prompt_ctx), n - 1, dense_stride):
                if i not in seen:
                    fl = int(sp.flags[i])
                    is_non_neural = bool(fl & FLAG_NON_NEURAL)
                    if is_non_neural and not include_non_neural:
                        continue
                    chosen.append((i, False, 0, bool(fl & FLAG_THINKING), is_non_neural))
                    seen.add(i)
        chosen.sort(key=lambda x: x[0])
        for i, is_miss, orig_al, is_thinking, is_non_neural in chosen:
            avail = min(prop_len, n - 1 - i)
            if avail <= 0:
                continue
            targets = [int(sp.tokens[i + 1 + k]) if k < avail else 0 for k in range(prop_len)]
            mask = [1.0 if k < avail else 0.0 for k in range(prop_len)]
            out.append(
                DraftExample(
                    span_idx=si,
                    anchor_pos=i,
                    anchor_id=int(sp.tokens[i]),
                    targets=targets,
                    mask=mask,
                    is_miss=is_miss,
                    orig_al=orig_al,
                    is_thinking=is_thinking,
                    is_non_neural=is_non_neural,
                )
            )
    return out


def split_examples_by_span(
    examples: Sequence[DraftExample],
    val_frac: float = 0.2,
) -> Tuple[List[DraftExample], List[DraftExample], List[int], List[int]]:
    """Whole-span chronological holdout: zero response overlap between train and val."""
    span_order: List[int] = []
    seen = set()
    for ex in examples:
        if ex.span_idx not in seen:
            seen.add(ex.span_idx)
            span_order.append(ex.span_idx)
    if len(span_order) < 2:
        raise ValueError(
            f"Need at least 2 distinct spans for whole-session holdout (got {len(span_order)})"
        )
    n_val_spans = max(1, int(round(len(span_order) * val_frac)))
    n_val_spans = min(n_val_spans, len(span_order) - 1)
    train_span_ids = span_order[: len(span_order) - n_val_spans]
    val_span_ids = span_order[len(span_order) - n_val_spans :]
    val_set = set(val_span_ids)
    train_examples = [e for e in examples if e.span_idx not in val_set]
    val_examples = [e for e in examples if e.span_idx in val_set]
    return train_examples, val_examples, train_span_ids, val_span_ids


def should_promote_drafter(
    base_val: Dict[str, Any],
    adapted_al: float,
    adapted_loss: float,
    base_buckets: Optional[Dict[str, Dict[str, Any]]] = None,
    adapted_buckets: Optional[Dict[str, Dict[str, Any]]] = None,
    min_al_gain: float = 0.08,
    max_bucket_drop: float = 0.05,
    min_bucket_count: int = 4,
) -> Tuple[bool, str]:
    base_al = float(base_val["expected_al"])
    base_loss = float(base_val["loss"])
    if adapted_al < base_al + min_al_gain:
        return False, f"val E[AL] gain {adapted_al - base_al:+.3f} below threshold +{min_al_gain:.2f}"
    if adapted_loss >= base_loss:
        return False, f"val loss did not decrease ({base_loss:.4f} -> {adapted_loss:.4f})"
    if base_buckets and adapted_buckets:
        for label, b_stats in base_buckets.items():
            a_stats = adapted_buckets.get(label)
            if not a_stats or int(b_stats.get("count", 0)) < min_bucket_count:
                continue
            drop = float(b_stats["expected_al"]) - float(a_stats["expected_al"])
            if drop > max_bucket_drop:
                return (
                    False,
                    f"{label} bucket regressed by {drop:.3f} AL ({b_stats['expected_al']:.3f} -> {a_stats['expected_al']:.3f})",
                )
    return True, "ok"


# ---------------------------------------------------------------------------
# Frozen Nano embed_tokens & lm_head wrapper (Q4/Q6/Q8_G64 or dense BF16/F32)
# ---------------------------------------------------------------------------

class FrozenHead:
    """Zero-95B-RAM wrapper around Nano's frozen embed_tokens and lm_head."""

    def __init__(
        self,
        embed_w: mx.array,
        lm_w: mx.array,
        embed_s: Optional[mx.array] = None,
        embed_b: Optional[mx.array] = None,
        lm_s: Optional[mx.array] = None,
        lm_b: Optional[mx.array] = None,
        embed_bits: int = 4,
        embed_gs: int = 64,
        lm_bits: int = 4,
        lm_gs: int = 64,
    ):
        self.embed_w = embed_w
        self.embed_s = embed_s
        self.embed_b = embed_b
        self.embed_bits = embed_bits
        self.embed_gs = embed_gs
        self.lm_w = lm_w
        self.lm_s = lm_s
        self.lm_b = lm_b
        self.lm_bits = lm_bits
        self.lm_gs = lm_gs

    def embed(self, token_ids: mx.array) -> mx.array:
        w_rows = self.embed_w[token_ids]
        if self.embed_s is not None and self.embed_b is not None:
            return mx.dequantize(
                w_rows,
                self.embed_s[token_ids],
                self.embed_b[token_ids],
                group_size=self.embed_gs,
                bits=self.embed_bits,
            ).astype(mx.bfloat16)
        return w_rows.astype(mx.bfloat16)

    def lm_logits(self, hidden: mx.array) -> mx.array:
        if self.lm_s is not None and self.lm_b is not None:
            return mx.quantized_matmul(
                hidden.astype(mx.bfloat16),
                self.lm_w,
                self.lm_s,
                self.lm_b,
                transpose=True,
                group_size=self.lm_gs,
                bits=self.lm_bits,
            ).astype(mx.float32)
        return hidden.astype(mx.float32) @ self.lm_w.astype(mx.float32).T

    @classmethod
    def from_model_dir(cls, model_dir: Path) -> "FrozenHead":
        idx_path = model_dir / "model.safetensors.index.json"
        cfg_path = model_dir / "config.json"
        cfg = json.loads(cfg_path.read_text()) if cfg_path.is_file() else {}
        qcfg = cfg.get("quantization", {}) if isinstance(cfg.get("quantization"), dict) else {}

        def _qparams(prefix: str) -> Tuple[int, int]:
            sub = qcfg.get(prefix)
            if isinstance(sub, dict):
                return int(sub.get("bits", 4)), int(sub.get("group_size", 64))
            return int(qcfg.get("bits", 4)), int(qcfg.get("group_size", 64))

        if idx_path.is_file():
            wmap = json.loads(idx_path.read_text())["weight_map"]
        else:
            st_files = sorted(model_dir.glob("*.safetensors"))
            if not st_files:
                raise FileNotFoundError(f"No safetensors in {model_dir}")
            wmap = {}
            for sf in st_files:
                hdr, _ = _read_safetensors_header(sf)
                for k in hdr:
                    if k != "__metadata__":
                        wmap[k] = sf.name

        def _find_prefix(candidates: Sequence[str]) -> str:
            for c in candidates:
                if f"{c}.weight" in wmap:
                    return c
            raise KeyError(f"None of {candidates} found in {model_dir}")

        emb_pfx = _find_prefix(
            ["model.embed_tokens", "language_model.model.embed_tokens", "embed_tokens"]
        )
        lm_pfx = _find_prefix(["lm_head", "language_model.lm_head"])

        by_shard: Dict[str, List[str]] = {}
        for pfx in (emb_pfx, lm_pfx):
            for suf in ("weight", "scales", "biases"):
                key = f"{pfx}.{suf}"
                if key in wmap:
                    by_shard.setdefault(wmap[key], []).append(key)

        loaded: Dict[str, mx.array] = {}
        for shard_name, keys in by_shard.items():
            loaded.update(load_safetensors_keys(model_dir / shard_name, keys))

        ebits, egs = _qparams(emb_pfx)
        lbits, lgs = _qparams(lm_pfx)
        return cls(
            embed_w=loaded[f"{emb_pfx}.weight"],
            embed_s=loaded.get(f"{emb_pfx}.scales"),
            embed_b=loaded.get(f"{emb_pfx}.biases"),
            embed_bits=ebits,
            embed_gs=egs,
            lm_w=loaded[f"{lm_pfx}.weight"],
            lm_s=loaded.get(f"{lm_pfx}.scales"),
            lm_b=loaded.get(f"{lm_pfx}.biases"),
            lm_bits=lbits,
            lm_gs=lgs,
        )


# ---------------------------------------------------------------------------
# Exact MLX NemoChonk DFlash2DraftModel + KV-Invariant LoRA
# (100% Parity with chonkmetal/src/dflash2.rs & chonkmetal/src/dflash2.metal)
# ---------------------------------------------------------------------------

def df2_rms_norm(x: mx.array, weight: mx.array, eps: float = 1e-6) -> mx.array:
    xf = x.astype(mx.float32)
    inv = mx.rsqrt(mx.mean(xf * xf, axis=-1, keepdims=True) + eps)
    return ((xf * inv).astype(weight.dtype) * weight).astype(weight.dtype)


def df2_rope_neox(x: mx.array, positions: mx.array, inv_freq: mx.array) -> mx.array:
    """NeoX split-half RoPE matching chonkmetal/src/dflash2.metal."""
    # x: [S, H, D], positions: [S]
    ang = positions.astype(mx.float32)[:, None] * inv_freq[None, :]  # [S, D/2]
    cos_a = mx.cos(ang)[:, None, :]
    sin_a = mx.sin(ang)[:, None, :]
    xf = x.astype(mx.float32)
    half = xf.shape[-1] // 2
    x0 = xf[..., :half]
    x1 = xf[..., half:]
    y0 = x0 * cos_a - x1 * sin_a
    y1 = x1 * cos_a + x0 * sin_a
    return mx.concatenate([y0, y1], axis=-1).astype(x.dtype)


def df2_gdc_apply_side(
    x: mx.array,
    dyn: mx.array,
    base_k: mx.array,
    side: int,
    kernel_size: int,
    group_size: int,
) -> mx.array:
    """Exact K-tap GroupedDynamicCausalConv (K=4, group_size=16) matching dflash2.metal."""
    # x: [L, H], dyn: [L, 2 * K * G], base_k: [2, K, H]
    L, H = x.shape
    G = H // group_size
    d = dyn.reshape(L, 2, kernel_size, G)[:, side, :, :]  # [L, K, G]
    d_full = mx.repeat(d, group_size, axis=-1)            # [L, K, H]
    x_pad = mx.concatenate([mx.zeros((kernel_size - 1, H), dtype=x.dtype), x], axis=0)
    y = mx.zeros((L, H), dtype=mx.float32)
    for tap in range(kernel_size):
        x_t = x_pad[(kernel_size - 1 - tap) : (kernel_size - 1 - tap + L), :].astype(mx.float32)
        w_t = base_k[side, tap][None, :].astype(mx.float32) + d_full[:, tap, :].astype(mx.float32)
        y = y + w_t * x_t
    return y.astype(x.dtype)


class FrozenLinearWithOptionalLoRA(nn.Module):
    def __init__(self, weight: mx.array, rank: int = 0, scale: float = 1.0):
        super().__init__()
        self.weight = weight
        self.out_dim, self.in_dim = int(weight.shape[0]), int(weight.shape[1])
        self.rank = rank
        self.scale = float(scale)
        if rank > 0:
            bound = 1.0 / math.sqrt(self.in_dim)
            self.lora_a = mx.random.uniform(
                -bound, bound, shape=(rank, self.in_dim), dtype=mx.float32
            )
            self.lora_b = mx.zeros((self.out_dim, rank), dtype=mx.float32)
        else:
            self.lora_a = None
            self.lora_b = None

    def __call__(self, x: mx.array) -> mx.array:
        y = x.astype(self.weight.dtype) @ self.weight.T
        if self.lora_a is not None and self.lora_b is not None:
            xf = x.astype(mx.float32)
            delta = (xf @ self.lora_a.T) @ self.lora_b.T
            y = (y.astype(mx.float32) + self.scale * delta).astype(x.dtype)
        return y


class DFlash2Layer(nn.Module):
    def __init__(
        self,
        weights: Dict[str, mx.array],
        prefix: str,
        num_q_heads: int,
        num_kv_heads: int,
        head_dim: int,
        conv_kernel_size: int,
        conv_group_size: int,
        eps: float,
        use_rope: bool,
        sliding_window: Optional[int],
        rank: int,
        scale: float,
        target_modules: Sequence[str],
    ):
        super().__init__()
        self.num_q_heads = num_q_heads
        self.num_kv_heads = num_kv_heads
        self.head_dim = head_dim
        self.g_ratio = num_q_heads // num_kv_heads
        self.conv_kernel_size = conv_kernel_size
        self.conv_group_size = conv_group_size
        self.eps = eps
        self.use_rope = use_rope
        self.sliding_window = sliding_window
        self.attn_scale = 1.0 / math.sqrt(head_dim)

        def _w(sub: str) -> mx.array:
            k = f"{prefix}.{sub}"
            if k in weights:
                return weights[k]
            return weights[f"model.{k}"]

        def _lin(sub: str) -> FrozenLinearWithOptionalLoRA:
            r = rank if sub in target_modules else 0
            return FrozenLinearWithOptionalLoRA(_w(f"{sub}.weight"), rank=r, scale=scale)

        self.in_norm = _w("input_layernorm.weight")
        self.attn_conv_base = _w("attention_conv.base_kernel")
        self.attn_conv_proj = _lin("attention_conv.kernel_projection")
        self.q_proj = _lin("self_attn.q_proj")
        self.k_proj = _lin("self_attn.k_proj")
        self.v_proj = _lin("self_attn.v_proj")
        self.q_norm = _w("self_attn.q_norm.weight")
        self.k_norm = _w("self_attn.k_norm.weight")
        self.o_proj = _lin("self_attn.o_proj")

        self.post_norm = _w("post_attention_layernorm.weight")
        self.mlp_conv_base = _w("mlp_conv.base_kernel")
        self.mlp_conv_proj = _lin("mlp_conv.kernel_projection")
        self.gate_proj = _lin("mlp.gate_proj")
        self.up_proj = _lin("mlp.up_proj")
        self.down_proj = _lin("mlp.down_proj")

    def project_ctx_kv(
        self,
        ctx_normed: mx.array,
        ctx_positions: mx.array,
        inv_freq: mx.array,
    ) -> Tuple[mx.array, mx.array]:
        c = int(ctx_normed.shape[0])
        k = self.k_proj(ctx_normed).reshape(c, self.num_kv_heads, self.head_dim)
        v = self.v_proj(ctx_normed).reshape(c, self.num_kv_heads, self.head_dim)
        k = df2_rms_norm(k, self.k_norm, self.eps)
        if self.use_rope:
            k = df2_rope_neox(k, ctx_positions, inv_freq)
        return k, v

    def __call__(
        self,
        resid: mx.array,
        k_ctx: mx.array,
        v_ctx: mx.array,
        blk_positions: mx.array,
        inv_freq: mx.array,
    ) -> mx.array:
        # resid: [N, H] F32, k_ctx/v_ctx: [C, kv_heads, head_dim] BF16
        L = int(resid.shape[0])

        # 1. Attention sub-block with 4-tap pre/post GroupedDynamicCausalConv
        x = df2_rms_norm(resid, self.in_norm, self.eps)
        dyn_a = self.attn_conv_proj(x)
        xc = df2_gdc_apply_side(
            x, dyn_a, self.attn_conv_base, side=0,
            kernel_size=self.conv_kernel_size, group_size=self.conv_group_size,
        )
        q = self.q_proj(xc).reshape(L, self.num_q_heads, self.head_dim)
        kb = self.k_proj(xc).reshape(L, self.num_kv_heads, self.head_dim)
        vb = self.v_proj(xc).reshape(L, self.num_kv_heads, self.head_dim)

        q = df2_rms_norm(q, self.q_norm, self.eps)
        kb = df2_rms_norm(kb, self.k_norm, self.eps)
        if self.use_rope:
            q = df2_rope_neox(q, blk_positions, inv_freq)
            kb = df2_rope_neox(kb, blk_positions, inv_freq)

        k_all = mx.concatenate([k_ctx, kb], axis=0) if int(k_ctx.shape[0]) > 0 else kb
        v_all = mx.concatenate([v_ctx, vb], axis=0) if int(v_ctx.shape[0]) > 0 else vb

        # MLX fast SDPA supports GQA natively with [B, H, S, D]!
        q_4d = q.transpose(1, 0, 2)[None, :, :, :]
        k_4d = k_all.transpose(1, 0, 2)[None, :, :, :]
        v_4d = v_all.transpose(1, 0, 2)[None, :, :, :]
        attn_out = mx.fast.scaled_dot_product_attention(
            q_4d, k_4d, v_4d, scale=self.attn_scale
        )[0].transpose(1, 0, 2).reshape(L, self.num_q_heads * self.head_dim)
        o_out = self.o_proj(attn_out)
        y_attn = df2_gdc_apply_side(
            o_out, dyn_a, self.attn_conv_base, side=1,
            kernel_size=self.conv_kernel_size, group_size=self.conv_group_size,
        )
        resid = resid + y_attn.astype(mx.float32)

        # 2. SwiGLU MLP sub-block with 4-tap pre/post GroupedDynamicCausalConv
        xm = df2_rms_norm(resid, self.post_norm, self.eps)
        dyn_m = self.mlp_conv_proj(xm)
        xmc = df2_gdc_apply_side(
            xm, dyn_m, self.mlp_conv_base, side=0,
            kernel_size=self.conv_kernel_size, group_size=self.conv_group_size,
        )
        gate = self.gate_proj(xmc)
        up = self.up_proj(xmc)
        act = (nn.silu(gate.astype(mx.float32)) * up.astype(mx.float32)).astype(xmc.dtype)
        mlp_out = self.down_proj(act)
        y_mlp = df2_gdc_apply_side(
            mlp_out, dyn_m, self.mlp_conv_base, side=1,
            kernel_size=self.conv_kernel_size, group_size=self.conv_group_size,
        )
        resid = resid + y_mlp.astype(mx.float32)
        return resid


class NemoChonkDFlash2Model(nn.Module):
    def __init__(
        self,
        weights: Dict[str, mx.array],
        cfg: Dict[str, Any],
        rank: int = 16,
        alpha: float = 32.0,
        target_modules: Sequence[str] = DEFAULT_TARGET_MODULES,
    ):
        super().__init__()
        dcfg = cfg["dflash_config"]
        self.num_layers = int(cfg["num_hidden_layers"])
        self.hidden_size = int(cfg["hidden_size"])
        self.num_q_heads = int(cfg["num_attention_heads"])
        self.num_kv_heads = int(cfg["num_key_value_heads"])
        self.head_dim = int(cfg.get("head_dim", 128))
        self.eps = float(cfg.get("rms_norm_eps", 1e-6))
        self.block_size = int(dcfg["block_size"])
        self.mask_token_id = int(dcfg["mask_token_id"])
        self.conv_kernel_size = int(dcfg["conv_kernel_size"])
        self.conv_group_size = int(dcfg["conv_group_size"])
        self.selector_top_k = int(dcfg.get("selector_top_k", 32))
        self.sliding_window = int(cfg.get("sliding_window", 4096))
        self.rank = int(rank)
        self.alpha = float(alpha)
        self.scale = float(alpha) / float(max(rank, 1))
        self.target_modules = tuple(target_modules)

        no_rope = set(int(x) for x in cfg.get("no_rope_layers", [4]))
        ltypes = list(cfg.get("layer_types", ["sliding_attention"] * (self.num_layers - 1) + ["full_attention"]))

        theta = float(
            cfg.get("rope_parameters", {}).get("rope_theta", cfg.get("rope_theta", 10000.0))
        )
        self.inv_freq = 1.0 / (
            theta ** (mx.arange(0, self.head_dim, 2, dtype=mx.float32) / float(self.head_dim))
        )

        def _w(name: str) -> mx.array:
            return weights[name] if name in weights else weights[f"model.{name}"]

        self.fc = FrozenLinearWithOptionalLoRA(_w("fc.weight"), rank=0, scale=1.0)
        self.hidden_norm = _w("hidden_norm.weight")
        self.norm = _w("norm.weight")

        # Frozen CandidateSelector weights (exact TREE_6 / TREE_8 simulation!)
        self.sel_h_proj = _w("candidate_selector.hidden_projection.weight")
        self.sel_pred_cb = np.array(
            _w("candidate_selector.predecessor_codebook").astype(mx.float32), copy=False
        )
        self.sel_succ_cb = np.array(
            _w("candidate_selector.successor_codebook").astype(mx.float32), copy=False
        )

        self.layers = [
            DFlash2Layer(
                weights=weights,
                prefix=f"layers.{i}",
                num_q_heads=self.num_q_heads,
                num_kv_heads=self.num_kv_heads,
                head_dim=self.head_dim,
                conv_kernel_size=self.conv_kernel_size,
                conv_group_size=self.conv_group_size,
                eps=self.eps,
                use_rope=(i not in no_rope),
                sliding_window=self.sliding_window if ltypes[i] == "sliding_attention" else None,
                rank=rank,
                scale=self.scale,
                target_modules=target_modules,
            )
            for i in range(self.num_layers)
        ]

        # Freeze everything except lora_a & lora_b on the 25 target modules!
        self.freeze()
        for layer in self.layers:
            for attr in ("q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"):
                mod = getattr(layer, attr)
                if mod.lora_a is not None:
                    mod.unfreeze(keys=["lora_a", "lora_b"])

    def precompute_span_kv(
        self, hidden_bf16: mx.array, rope_pos_start: int
    ) -> List[Tuple[mx.array, mx.array]]:
        n = int(hidden_bf16.shape[0])
        ctx_h = df2_rms_norm(self.fc(hidden_bf16), self.hidden_norm, self.eps)
        ctx_pos = mx.arange(rope_pos_start, rope_pos_start + n, dtype=mx.int32)
        kv_list: List[Tuple[mx.array, mx.array]] = []
        for layer in self.layers:
            k_c, v_c = layer.project_ctx_kv(ctx_h, ctx_pos, self.inv_freq)
            kv_list.append((k_c, v_c))
        mx.eval([x for kv in kv_list for x in kv])
        return kv_list

    def forward_block(
        self,
        anchor_id: int,
        anchor_pos_in_span: int,
        rope_pos_start: int,
        span_kv: Sequence[Tuple[mx.array, mx.array]],
        head: FrozenHead,
        max_ctx_len: int = 512,
        out_slots: int = 8,
    ) -> mx.array:
        n = self.block_size
        tok_ids = [anchor_id] + [self.mask_token_id] * (n - 1)
        resid = head.embed(mx.array(tok_ids, dtype=mx.int32)).astype(mx.float32)

        abs_anchor = rope_pos_start + anchor_pos_in_span
        blk_pos = mx.arange(abs_anchor, abs_anchor + n, dtype=mx.int32)

        ctx_end = anchor_pos_in_span
        for li, layer in enumerate(self.layers):
            win = layer.sliding_window if layer.sliding_window is not None else max_ctx_len
            eff_win = min(max_ctx_len, win)
            ctx_lo = max(0, ctx_end - eff_win)
            k_c, v_c = span_kv[li]
            k_slice = k_c[ctx_lo:ctx_end]
            v_slice = v_c[ctx_lo:ctx_end]
            resid = layer(resid, k_slice, v_slice, blk_pos, self.inv_freq)

        h_out = df2_rms_norm(resid[1 : 1 + out_slots, :], self.norm, self.eps)
        return h_out

    def export_lora_tensors(self) -> Dict[str, mx.array]:
        out: Dict[str, mx.array] = {}
        mapping = (
            ("q_proj", "self_attn.q_proj"),
            ("k_proj", "self_attn.k_proj"),
            ("v_proj", "self_attn.v_proj"),
            ("o_proj", "self_attn.o_proj"),
            ("gate_proj", "mlp.gate_proj"),
            ("up_proj", "mlp.up_proj"),
            ("down_proj", "mlp.down_proj"),
        )
        for li, layer in enumerate(self.layers):
            for attr, sub in mapping:
                mod = getattr(layer, attr)
                if mod.lora_a is not None and mod.lora_b is not None:
                    out[f"layers.{li}.{sub}.lora_a"] = mod.lora_a
                    out[f"layers.{li}.{sub}.lora_b"] = mod.lora_b
        return out


# ---------------------------------------------------------------------------
# Exact Simulator of chonkmetal's `df2_tree_walk` (TREE_6 / TREE_8 / Linear)
# ---------------------------------------------------------------------------

def simulate_df2_walks(
    uv_np: np.ndarray,
    ui_np: np.ndarray,
    h_np: np.ndarray,
    pred_cb_np: np.ndarray,
    succ_cb_np: np.ndarray,
    anchor_tok: int,
    gt_tokens: Sequence[int],
    root_branch: int = 8,
    deep_branch: int = 4,
    min_prob: float = 0.01,
) -> Dict[str, int]:
    n_gt = len(gt_tokens)
    slots = min(uv_np.shape[0], 15)

    def slot_scores(slot_e: int, prev_tok: int) -> Tuple[np.ndarray, np.ndarray]:
        cands = ui_np[slot_e]
        ah = pred_cb_np[prev_tok] * h_np[slot_e]
        pair = succ_cb_np[cands] @ ah
        scores = uv_np[slot_e] + pair
        s_max = float(np.max(scores))
        ex = np.exp(scores - s_max)
        probs = ex / max(float(np.sum(ex)), 1e-12)
        return scores, probs

    lin_acc = 0
    prev = anchor_tok
    for e in range(min(7, slots, n_gt)):
        scores, _ = slot_scores(e, prev)
        best_tok = int(ui_np[e, int(np.argmax(scores))])
        if best_tok == int(gt_tokens[e]):
            lin_acc += 1
            prev = best_tok
        else:
            break

    max_n = min(7, slots)
    frontier: List[Tuple[float, int, int, int]] = []
    emitted_tok: List[int] = []
    emitted_par: List[int] = []
    exp_tok, exp_idx, exp_slot, exp_cp = anchor_tok, -1, 0, 1.0

    for _ in range(max_n):
        if exp_slot < slots:
            _, probs = slot_scores(exp_slot, exp_tok)
            bcap = root_branch if exp_idx < 0 else deep_branch
            order = np.argsort(-probs)[:bcap]
            for rk, ci in enumerate(order):
                p = float(probs[ci])
                if p <= 0.0:
                    continue
                cp = exp_cp * p
                if cp < min_prob and not (len(emitted_tok) == 0 and len(frontier) == 0 and rk == 0):
                    break
                frontier.append((cp, -exp_slot, int(ui_np[exp_slot, ci]), exp_idx))
        if not frontier:
            break
        best_j = max(range(len(frontier)), key=lambda j: (frontier[j][0], frontier[j][1]))
        cp, neg_dep, tok, par = frontier.pop(best_j)
        m = len(emitted_tok)
        emitted_tok.append(tok)
        emitted_par.append(par)
        exp_tok, exp_idx, exp_slot, exp_cp = tok, m, (-neg_dep) + 1, cp

    def eval_tree_prefix(num_draft_nodes: int) -> int:
        cap = min(num_draft_nodes, len(emitted_tok))
        cur_par = -1
        acc = 0
        for depth in range(min(cap, n_gt)):
            want = int(gt_tokens[depth])
            found = -2
            for ni in range(cap):
                if emitted_par[ni] == cur_par and emitted_tok[ni] == want:
                    found = ni
                    break
            if found >= 0:
                acc += 1
                cur_par = found
            else:
                break
        return acc

    return {
        "linear_8": 1 + lin_acc,
        "tree_6": 1 + eval_tree_prefix(5),
        "tree_8": 1 + eval_tree_prefix(7),
    }


# ---------------------------------------------------------------------------
# Acceptance-Aware Loss & Exact TREE_6 / TREE_8 Evaluation
# ---------------------------------------------------------------------------

def acceptance_position_weights(prop_len: int, gamma: float = 0.78) -> mx.array:
    raw = [gamma ** k for k in range(prop_len)]
    mean = sum(raw) / len(raw)
    return mx.array([w / mean for w in raw], dtype=mx.float32)


def precompute_base_logit_anchors(
    model: NemoChonkDFlash2Model,
    head: FrozenHead,
    spans: Sequence[ReplaySpan],
    span_kv_cache: Sequence[List[Tuple[mx.array, mx.array]]],
    examples: Sequence[DraftExample],
    prop_len: int = 8,
    max_ctx_len: int = 512,
    top_k: int = 64,
) -> List[Tuple[np.ndarray, np.ndarray, np.ndarray]]:
    """Precompute compact top-K base-drafter probability anchors ONCE before LoRA steps.

    Anchoring LoRA updates with `kl_base_weight * KL(p_base || p_lora)` prevents overfitting
    to narrow session styles (e.g. heavy `[THINK]` tool turns) so general coding prompts stay
    fast while repo-specific patterns still gain acceptance.
    """
    k = min(max(1, int(top_k)), int(head.lm_w.shape[0]))
    anchors: List[Tuple[np.ndarray, np.ndarray, np.ndarray]] = []
    for ex in examples:
        sp = spans[ex.span_idx]
        rope_start = int(sp.meta["rope_pos_start"])
        h_out = model.forward_block(
            anchor_id=ex.anchor_id,
            anchor_pos_in_span=ex.anchor_pos,
            rope_pos_start=rope_start,
            span_kv=span_kv_cache[ex.span_idx],
            head=head,
            max_ctx_len=max_ctx_len,
            out_slots=prop_len,
        )
        logits = head.lm_logits(h_out)  # [prop_len, vocab]
        top_idx = mx.argpartition(-logits, kth=k - 1, axis=-1)[:, :k]
        top_vals = mx.take_along_axis(logits, top_idx, axis=-1)
        top_p = mx.softmax(top_vals, axis=-1)
        top_lp = mx.log(mx.maximum(top_p, 1e-12))
        mx.eval(top_idx, top_p, top_lp)
        anchors.append((
            np.array(top_idx, dtype=np.int32, copy=True),
            np.array(top_p, dtype=np.float16, copy=True),
            np.array(top_lp, dtype=np.float16, copy=True),
        ))
    return anchors


def compute_example_loss(
    model: NemoChonkDFlash2Model,
    head: FrozenHead,
    spans: Sequence[ReplaySpan],
    span_kv_cache: Sequence[List[Tuple[mx.array, mx.array]]],
    batch: Sequence[DraftExample],
    pos_weights: mx.array,
    prop_len: int = 8,
    max_ctx_len: int = 512,
    miss_weight: float = 1.5,
    long_ctx_weight: float = 1.25,
    batch_anchors: Optional[Sequence[Tuple[np.ndarray, np.ndarray, np.ndarray]]] = None,
    kl_base_weight: float = 0.0,
) -> mx.array:
    total_loss = mx.array(0.0, dtype=mx.float32)
    total_w = 0.0
    for bi, ex in enumerate(batch):
        sp = spans[ex.span_idx]
        rope_start = int(sp.meta["rope_pos_start"])
        h_out = model.forward_block(
            anchor_id=ex.anchor_id,
            anchor_pos_in_span=ex.anchor_pos,
            rope_pos_start=rope_start,
            span_kv=span_kv_cache[ex.span_idx],
            head=head,
            max_ctx_len=max_ctx_len,
            out_slots=prop_len,
        )
        logits = head.lm_logits(h_out)  # [prop_len, vocab]
        targets = mx.array(ex.targets[:prop_len], dtype=mx.int32)
        mask = mx.array(ex.mask[:prop_len], dtype=mx.float32)
        ce = nn.losses.cross_entropy(logits, targets, reduction="none")  # [prop_len]
        w_vec = pos_weights * mask
        w_den = mx.maximum(mx.sum(w_vec), 1e-6)
        ex_loss = mx.sum(ce * w_vec) / w_den
        if kl_base_weight > 0.0 and batch_anchors is not None:
            a_idx, a_p, a_lp = batch_anchors[bi]
            log_z = mx.logsumexp(logits, axis=-1, keepdims=True)
            cand_top_lp = mx.take_along_axis(logits, mx.array(a_idx), axis=-1) - log_z
            p_base = mx.array(a_p, dtype=mx.float32)
            lp_base = mx.array(a_lp, dtype=mx.float32)
            kl_pos = mx.maximum(mx.sum(p_base * (lp_base - cand_top_lp), axis=-1), 0.0)
            ex_loss = ex_loss + kl_base_weight * (mx.sum(kl_pos * w_vec) / w_den)
        w = miss_weight if ex.is_miss else 1.0
        if rope_start + ex.anchor_pos >= 8192 and long_ctx_weight > 0.0:
            w *= long_ctx_weight
        total_loss = total_loss + w * ex_loss
        total_w += w
    return total_loss / max(total_w, 1e-6)


def _summarize_eval(
    count: int,
    loss_sum: float,
    tree6_sum: float,
    tree8_sum: float,
    lin_sum: float,
    pos_hits: Sequence[int],
    pos_cnts: Sequence[int],
    prop_len: int,
    eval_metric: str,
) -> Dict[str, Any]:
    if count <= 0:
        return {
            "count": 0,
            "expected_al": 1.0,
            "tree_6_al": 1.0,
            "tree_8_al": 1.0,
            "linear_al": 1.0,
            "loss": 0.0,
            "pos_acc": [],
        }
    tree6_al = tree6_sum / count
    tree8_al = tree8_sum / count
    lin_al = lin_sum / count
    primary_al = tree6_al if eval_metric == "tree_6" else (tree8_al if eval_metric == "tree_8" else lin_al)
    pos_acc = [
        round(pos_hits[k] / pos_cnts[k], 3) if pos_cnts[k] > 0 else 0.0
        for k in range(prop_len)
    ]
    return {
        "count": count,
        "expected_al": round(primary_al, 4),
        "tree_6_al": round(tree6_al, 4),
        "tree_8_al": round(tree8_al, 4),
        "linear_al": round(lin_al, 4),
        "loss": round(loss_sum / count, 5),
        "pos_acc": pos_acc,
    }


def evaluate_examples_with_buckets(
    model: NemoChonkDFlash2Model,
    head: FrozenHead,
    spans: Sequence[ReplaySpan],
    span_kv_cache: Sequence[List[Tuple[mx.array, mx.array]]],
    examples: Sequence[DraftExample],
    prop_len: int = 8,
    max_ctx_len: int = 512,
    eval_metric: str = "tree_6",
) -> Tuple[Dict[str, Any], Dict[str, Dict[str, Any]]]:
    """Single-pass evaluation returning both overall metrics and per-bucket (`thinking`/`action`) metrics."""
    if not examples:
        empty = _summarize_eval(0, 0.0, 0.0, 0.0, 0.0, [], [], prop_len, eval_metric)
        return empty, {}

    top_k = min(model.selector_top_k, int(head.lm_w.shape[0]))
    acc = {
        k: {"n": 0, "loss": 0.0, "t6": 0.0, "t8": 0.0, "lin": 0.0, "hits": [0] * prop_len, "cnts": [0] * prop_len}
        for k in ("all", "thinking", "action")
    }

    for ex in examples:
        sp = spans[ex.span_idx]
        rope_start = int(sp.meta["rope_pos_start"])
        h_out = model.forward_block(
            anchor_id=ex.anchor_id,
            anchor_pos_in_span=ex.anchor_pos,
            rope_pos_start=rope_start,
            span_kv=span_kv_cache[ex.span_idx],
            head=head,
            max_ctx_len=max_ctx_len,
            out_slots=prop_len,
        )
        logits = head.lm_logits(h_out)  # [prop_len, vocab]
        targets = mx.array(ex.targets[:prop_len], dtype=mx.int32)
        mask = mx.array(ex.mask[:prop_len], dtype=mx.float32)
        ce = nn.losses.cross_entropy(logits, targets, reduction="none")
        ex_loss = mx.sum(ce * mask) / mx.maximum(mx.sum(mask), 1e-6)

        part_idx = mx.argpartition(-logits, kth=top_k - 1, axis=-1)[:, :top_k]
        part_vals = mx.take_along_axis(logits, part_idx, axis=-1)
        h_proj = (h_out.astype(model.sel_h_proj.dtype) @ model.sel_h_proj.T).astype(mx.float32)
        mx.eval(ex_loss, part_vals, part_idx, h_proj)

        loss_v = float(ex_loss.item())
        uv_np = np.array(part_vals, copy=False)
        ui_np = np.array(part_idx, copy=False)
        hp_np = np.array(h_proj, copy=False)

        order = np.argsort(-uv_np, axis=-1)
        uv_sorted = np.take_along_axis(uv_np, order, axis=-1)
        ui_sorted = np.take_along_axis(ui_np, order, axis=-1)

        valid_len = int(sum(1 for m in ex.mask[:prop_len] if m > 0.5))
        gt = ex.targets[:valid_len]
        walks = simulate_df2_walks(
            uv_sorted,
            ui_sorted,
            hp_np,
            model.sel_pred_cb,
            model.sel_succ_cb,
            ex.anchor_id,
            gt,
        )
        bkey = "thinking" if ex.is_thinking else "action"
        for key in ("all", bkey):
            st = acc[key]
            st["n"] += 1
            st["loss"] += loss_v
            st["t6"] += float(walks["tree_6"])
            st["t8"] += float(walks["tree_8"])
            st["lin"] += float(walks["linear_8"])
            for k in range(valid_len):
                st["cnts"][k] += 1
                if int(ui_sorted[k, 0]) == int(gt[k]):
                    st["hits"][k] += 1

    overall = _summarize_eval(
        acc["all"]["n"], acc["all"]["loss"], acc["all"]["t6"], acc["all"]["t8"], acc["all"]["lin"],
        acc["all"]["hits"], acc["all"]["cnts"], prop_len, eval_metric,
    )
    buckets: Dict[str, Dict[str, Any]] = {}
    for lbl in ("thinking", "action"):
        st = acc[lbl]
        if st["n"] > 0:
            buckets[lbl] = _summarize_eval(
                st["n"], st["loss"], st["t6"], st["t8"], st["lin"],
                st["hits"], st["cnts"], prop_len, eval_metric,
            )
    return overall, buckets


def evaluate_examples(
    model: NemoChonkDFlash2Model,
    head: FrozenHead,
    spans: Sequence[ReplaySpan],
    span_kv_cache: Sequence[List[Tuple[mx.array, mx.array]]],
    examples: Sequence[DraftExample],
    prop_len: int = 8,
    max_ctx_len: int = 512,
    eval_metric: str = "tree_6",
) -> Dict[str, Any]:
    overall, _ = evaluate_examples_with_buckets(
        model, head, spans, span_kv_cache, examples,
        prop_len=prop_len, max_ctx_len=max_ctx_len, eval_metric=eval_metric,
    )
    return overall


def evaluate_buckets(
    model: NemoChonkDFlash2Model,
    head: FrozenHead,
    spans: Sequence[ReplaySpan],
    span_kv_cache: Sequence[List[Tuple[mx.array, mx.array]]],
    examples: Sequence[DraftExample],
    prop_len: int = 8,
    max_ctx_len: int = 512,
    eval_metric: str = "tree_6",
) -> Dict[str, Dict[str, Any]]:
    _, buckets = evaluate_examples_with_buckets(
        model, head, spans, span_kv_cache, examples,
        prop_len=prop_len, max_ctx_len=max_ctx_len, eval_metric=eval_metric,
    )
    return buckets


# ---------------------------------------------------------------------------
# Main Online LoRA Training Loop
# ---------------------------------------------------------------------------

def train_drafter_lora(
    replay_dir: Path,
    out_path: Path,
    model_dir: Path,
    dflash_dir: Path,
    name: str = "nano-repo-lora",
    rank: int = 16,
    alpha: float = 32.0,
    steps: int = 80,
    batch_size: int = 8,
    lr: float = 8e-5,
    weight_decay: float = 1e-2,
    gamma: float = 0.78,
    miss_weight: float = 1.5,
    long_ctx_weight: float = 1.25,
    kl_base_weight: float = 0.35,
    kl_top_k: int = 64,
    prop_len: int = 8,
    val_frac: float = 0.2,
    max_ctx_len: int = 512,
    dense_stride: int = 0,
    include_non_neural: bool = False,
    min_al_gain: float = 0.08,
    max_bucket_drop: float = 0.05,
    eval_metric: str = "tree_6",
    seed: int = 42,
    force_save: bool = False,
    promote_url: Optional[str] = None,
) -> Dict[str, Any]:
    t0 = time.time()
    mx.random.seed(seed)
    span_paths = sorted(replay_dir.rglob("*.df2span"))
    if not span_paths:
        raise FileNotFoundError(f"No .df2span files found in {replay_dir}")

    spans = [load_replay_span(p) for p in span_paths]
    spans.sort(key=lambda sp: (int(sp.meta.get("created_ms", 0)), sp.path.name))
    # Extract true FLAG_ANCHOR positions first for clean whole-span split & unbiased validation.
    anchor_examples = extract_examples(
        spans,
        prop_len=prop_len,
        dense_stride=0,
        include_non_neural=include_non_neural,
    )
    if len(anchor_examples) >= 8:
        train_anchors, val_examples, train_span_ids, val_span_ids = split_examples_by_span(
            anchor_examples, val_frac=val_frac
        )
        if dense_stride > 0:
            train_set = set(train_span_ids)
            all_dense = extract_examples(
                spans,
                prop_len=prop_len,
                dense_stride=dense_stride,
                include_non_neural=include_non_neural,
            )
            train_examples = [e for e in all_dense if e.span_idx in train_set]
        else:
            train_examples = train_anchors
        examples = train_examples + val_examples
    else:
        examples = extract_examples(
            spans,
            prop_len=prop_len,
            dense_stride=dense_stride,
            include_non_neural=include_non_neural,
        )
        if len(examples) < 8:
            raise ValueError(
                f"Only {len(examples)} neural draft examples found across {len(spans)} spans (need >= 8)"
            )
        train_examples, val_examples, train_span_ids, val_span_ids = split_examples_by_span(
            examples, val_frac=val_frac
        )
    n_train = len(train_examples)
    n_val = len(val_examples)

    print(
        f"[train_dflash2_lora] loaded {len(spans)} span(s) -> {len(examples)} neural anchors "
        f"(train={n_train} across {len(train_span_ids)} spans, val={n_val} across {len(val_span_ids)} held-out spans, "
        f"thinking={sum(1 for e in examples if e.is_thinking)}, misses={sum(1 for e in examples if e.is_miss)})",
        flush=True,
    )

    cfg = json.loads((dflash_dir / "config.json").read_text())
    st_path = dflash_dir / "model.safetensors"
    df2_weights = load_safetensors_keys(st_path)
    head = FrozenHead.from_model_dir(model_dir)
    model = NemoChonkDFlash2Model(
        weights=df2_weights,
        cfg=cfg,
        rank=rank,
        alpha=alpha,
        target_modules=DEFAULT_TARGET_MODULES,
    )

    t_kv = time.time()
    span_kv_cache = [
        model.precompute_span_kv(
            mx.array(sp.hidden_u16).view(mx.bfloat16),
            int(sp.meta["rope_pos_start"]),
        )
        for sp in spans
    ]
    print(
        f"[train_dflash2_lora] precomputed frozen context KV for {len(spans)} spans in {time.time() - t_kv:.2f}s",
        flush=True,
    )

    base_val, base_val_buckets = evaluate_examples_with_buckets(
        model, head, spans, span_kv_cache, val_examples,
        prop_len=prop_len, max_ctx_len=max_ctx_len, eval_metric=eval_metric,
    )
    print(
        f"[train_dflash2_lora] baseline val: TREE_6={base_val['tree_6_al']:.3f} "
        f"TREE_8={base_val['tree_8_al']:.3f} lin={base_val['linear_al']:.3f} "
        f"loss={base_val['loss']:.4f} pos_acc={base_val['pos_acc']} "
        f"buckets={ {k: v['expected_al'] for k, v in base_val_buckets.items()} }",
        flush=True,
    )

    base_anchors: Optional[List[Tuple[np.ndarray, np.ndarray, np.ndarray]]] = None
    if kl_base_weight > 0.0:
        t_kl = time.time()
        base_anchors = precompute_base_logit_anchors(
            model, head, spans, span_kv_cache, train_examples,
            prop_len=prop_len, max_ctx_len=max_ctx_len, top_k=kl_top_k,
        )
        print(
            f"[train_dflash2_lora] precomputed top-{kl_top_k} base KL anchors "
            f"(weight={kl_base_weight:.3f}) for {n_train} examples in {time.time() - t_kl:.2f}s",
            flush=True,
        )

    pos_weights = acceptance_position_weights(prop_len, gamma=gamma)
    optimizer = optim.AdamW(learning_rate=lr, weight_decay=weight_decay)
    rng = np.random.default_rng(seed)

    def _loss_fn(
        m: NemoChonkDFlash2Model,
        batch: Sequence[DraftExample],
        batch_anc: Optional[Sequence[Tuple[np.ndarray, np.ndarray, np.ndarray]]],
    ) -> mx.array:
        return compute_example_loss(
            m, head, spans, span_kv_cache, batch, pos_weights,
            prop_len=prop_len, max_ctx_len=max_ctx_len, miss_weight=miss_weight,
            long_ctx_weight=long_ctx_weight, batch_anchors=batch_anc,
            kl_base_weight=kl_base_weight,
        )

    loss_and_grad = nn.value_and_grad(model, _loss_fn)

    best_val_al = float(base_val["expected_al"])
    best_val_loss = float(base_val["loss"])
    best_val_full = dict(base_val)
    best_val_buckets: Optional[Dict[str, Dict[str, Any]]] = None
    best_tensors: Optional[Dict[str, mx.array]] = None
    eval_every = max(10, steps // 5)
    last_val = base_val
    last_val_buckets = base_val_buckets

    for step in range(1, steps + 1):
        warm = max(5, steps // 10)
        if step <= warm:
            cur_lr = lr * (step / warm)
        else:
            prog = (step - warm) / max(1, steps - warm)
            cur_lr = lr * 0.1 + 0.9 * lr * 0.5 * (1.0 + math.cos(math.pi * prog))
        optimizer.learning_rate = cur_lr

        idxs = rng.integers(0, n_train, size=min(batch_size, n_train))
        batch = [train_examples[int(i)] for i in idxs]
        batch_anc = [base_anchors[int(i)] for i in idxs] if base_anchors is not None else None
        loss, grads = loss_and_grad(model, batch, batch_anc)
        grads, _ = optim.clip_grad_norm(grads, max_norm=1.0)
        optimizer.update(model, grads)
        mx.eval(model.trainable_parameters(), optimizer.state, loss)

        if step % eval_every == 0 or step == steps:
            cur_val, cur_buckets = evaluate_examples_with_buckets(
                model, head, spans, span_kv_cache, val_examples,
                prop_len=prop_len, max_ctx_len=max_ctx_len, eval_metric=eval_metric,
            )
            last_val, last_val_buckets = cur_val, cur_buckets
            print(
                f"[train_dflash2_lora] step {step:3d}/{steps} train_loss={float(loss.item()):.4f} "
                f"val_loss={cur_val['loss']:.4f} val_TREE_6={cur_val['tree_6_al']:.3f} "
                f"val_TREE_8={cur_val['tree_8_al']:.3f} pos_acc={cur_val['pos_acc']} "
                f"buckets={ {k: v['expected_al'] for k, v in cur_buckets.items()} }",
                flush=True,
            )
            improved = (cur_val["expected_al"] > best_val_al + 1e-4) or (
                abs(cur_val["expected_al"] - best_val_al) <= 1e-4
                and cur_val["loss"] < best_val_loss
            )
            if improved:
                bucket_ok = True
                for lbl, b_stats in base_val_buckets.items():
                    a_stats = cur_buckets.get(lbl)
                    if a_stats and int(b_stats.get("count", 0)) >= 4:
                        if float(b_stats["expected_al"]) - float(a_stats["expected_al"]) > max_bucket_drop:
                            bucket_ok = False
                            break
                if bucket_ok:
                    best_val_al = float(cur_val["expected_al"])
                    best_val_loss = float(cur_val["loss"])
                    best_val_full = dict(cur_val)
                    best_val_buckets = cur_buckets
                    best_tensors = {k: mx.array(v) for k, v in model.export_lora_tensors().items()}
                    mx.eval(list(best_tensors.values()))

    final_val, final_val_buckets = last_val, last_val_buckets
    if best_tensors is not None and best_val_buckets is not None:
        export_tensors = best_tensors
        chosen_al = best_val_al
        chosen_loss = best_val_loss
        chosen_full = best_val_full
        chosen_val_buckets = best_val_buckets
    else:
        export_tensors = model.export_lora_tensors()
        chosen_al = float(final_val["expected_al"])
        chosen_loss = float(final_val["loss"])
        chosen_full = dict(final_val)
        chosen_val_buckets = final_val_buckets

    peak_rss_mb = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / (1024 * 1024)
    wall_s = time.time() - t0
    passed_gate, reject_reason = should_promote_drafter(
        base_val,
        chosen_al,
        chosen_loss,
        base_val_buckets,
        chosen_val_buckets,
        min_al_gain=min_al_gain,
        max_bucket_drop=max_bucket_drop,
    )
    saved = False
    promoted = False
    if force_save or passed_gate:
        meta = {
            "name": name,
            "mode": "online-lora",
            "target_model": dflash_dir.name,
            "block_size": str(model.block_size),
            "rank": str(rank),
            "alpha": f"{alpha:.4f}",
            "scale": f"{model.scale:.6f}",
            "kv_modified": "false",
            "eval_metric": eval_metric,
            "base_al": f"{base_val['expected_al']:.4f}",
            "adapted_al": f"{chosen_al:.4f}",
            "base_tree8_al": f"{base_val['tree_8_al']:.4f}",
            "adapted_tree8_al": f"{chosen_full['tree_8_al']:.4f}",
            "base_val_loss": f"{base_val['loss']:.5f}",
            "adapted_val_loss": f"{chosen_loss:.5f}",
            "spans": str(len(spans)),
            "train_spans": str(len(train_span_ids)),
            "val_spans": str(len(val_span_ids)),
            "train_blocks": str(n_train),
            "val_blocks": str(n_val),
        }
        save_safetensors(out_path, export_tensors, meta, dtype_str="BF16")
        saved = True
        print(
            f"[train_dflash2_lora] saved {out_path} ({out_path.stat().st_size / 1e6:.2f} MB) | "
            f"val {eval_metric} E[AL]: {base_val['expected_al']:.3f} -> {chosen_al:.3f} "
            f"(TREE_8: {base_val['tree_8_al']:.3f} -> {chosen_full['tree_8_al']:.3f}) | "
            f"val_loss: {base_val['loss']:.4f} -> {chosen_loss:.4f} | "
            f"gate={passed_gate} ({reject_reason}) | wall={wall_s:.1f}s peak_rss={peak_rss_mb:.0f} MB",
            flush=True,
        )
        if promote_url and passed_gate:
            req = urllib.request.Request(
                f"{promote_url.rstrip('/')}/v1/drafter/reload",
                data=json.dumps({"path": str(out_path)}).encode("utf-8"),
                headers={"Content-Type": "application/json"},
                method="POST",
            )
            with urllib.request.urlopen(req, timeout=30) as resp:
                body = json.loads(resp.read().decode("utf-8"))
                promoted = bool(body.get("ok"))
                print(f"[train_dflash2_lora] hot-reload response: {body}", flush=True)
    else:
        print(
            f"[train_dflash2_lora] skipped saving ({reject_reason}; pass --force-save to override)",
            flush=True,
        )

    return {
        "saved": saved,
        "promoted": promoted,
        "passed_gate": passed_gate,
        "reject_reason": "" if passed_gate else reject_reason,
        "out_path": str(out_path),
        "spans": len(spans),
        "train_spans": len(train_span_ids),
        "val_spans": len(val_span_ids),
        "train_blocks": n_train,
        "val_blocks": n_val,
        "base_val": base_val,
        "adapted_val": chosen_full,
        "base_val_buckets": base_val_buckets,
        "adapted_val_buckets": chosen_val_buckets,
        "best_val_al": chosen_al,
        "best_val_loss": chosen_loss,
        "wall_s": round(wall_s, 2),
        "peak_rss_mb": round(peak_rss_mb, 1),
    }


# ---------------------------------------------------------------------------
# Fast Synthetic End-to-End Smoke Test (Verifies MLX Q4 VJP, Conv, Tree Walk, Export)
# ---------------------------------------------------------------------------

def _write_synthetic_df2span(path: Path, seq_id: int, hdim: int, vocab: int) -> None:
    n = 36
    rng = np.random.default_rng(100 + seq_id)
    # Repeating structured pattern so a tiny rank-4 LoRA can legitimately raise val AL!
    pattern = [10, 11, 12, 13, 14, 15, 16, 17]
    tokens = np.array([pattern[(i + seq_id % 2) % len(pattern)] for i in range(n)], dtype="<u4")
    flags = np.zeros(n, dtype=np.uint8)
    round_al = np.zeros(n, dtype=np.uint8)
    prompt_ctx = 8
    for i in range(prompt_ctx, n - 4, 3):
        flags[i] = FLAG_ANCHOR | FLAG_LOW_AL_MISS
        round_al[i] = 2
    hid = rng.normal(0.0, 0.25, size=(n, hdim)).astype(np.float32)
    # Encode token cue into tap rows so drafter can learn the pattern cleanly
    for i in range(n):
        hid[i, int(tokens[i]) % hdim] += 2.0
    hid_u16 = np.array(mx.array(hid).astype(mx.bfloat16).view(mx.uint16), copy=False)

    meta = {
        "version": 1,
        "req_id": f"smoke-{seq_id}",
        "adapter": None,
        "rope_pos_start": 0,
        "num_tokens": n,
        "hidden_dim": hdim,
        "prompt_ctx_tokens": prompt_ctx,
        "num_anchors": int(np.sum((flags & FLAG_ANCHOR) > 0)),
        "num_misses": int(np.sum((flags & FLAG_LOW_AL_MISS) > 0)),
        "mean_accept": 2.0,
        "created_ms": 1_700_000_000_000 + seq_id * 1000,
    }
    meta_bytes = json.dumps(meta).encode("utf-8")
    hdr_pad = (8 - ((12 + len(meta_bytes)) % 8)) % 8
    arr_len = n * 4 + n + n
    arr_pad = (8 - (arr_len % 8)) % 8
    with open(path, "wb") as f:
        f.write(b"CKDF2SP1")
        f.write(struct.pack("<I", len(meta_bytes)))
        f.write(meta_bytes)
        f.write(b"\x00" * hdr_pad)
        f.write(tokens.tobytes())
        f.write(flags.tobytes())
        f.write(round_al.tobytes())
        f.write(b"\x00" * arr_pad)
        f.write(hid_u16.astype("<u2").tobytes())


def run_smoke_test() -> None:
    print("[smoke-test] building tiny synthetic NemoChonk DFlash2 + Q4_G64 head + .df2span fixture...", flush=True)
    mx.random.seed(7)
    with tempfile.TemporaryDirectory(prefix="chonkmetal-df2-lora-smoke-") as td:
        root = Path(td)
        replay_dir = root / "replay"
        dflash_dir = root / "dflash"
        model_dir = root / "model"
        out_path = root / "out" / "active.safetensors"
        replay_dir.mkdir()
        dflash_dir.mkdir()
        model_dir.mkdir()

        H = 64
        FFN = 128
        V = 64
        Q_H = 4
        KV_H = 2
        HD = 16
        K_CONV = 4
        G_CONV = 16
        RANK_SEL = 16
        TAPS = 5
        L = 2

        cfg = {
            "architectures": ["DFlash2DraftModel"],
            "hidden_size": H,
            "intermediate_size": FFN,
            "num_hidden_layers": L,
            "num_attention_heads": Q_H,
            "num_key_value_heads": KV_H,
            "head_dim": HD,
            "vocab_size": V,
            "sliding_window": 32,
            "rms_norm_eps": 1e-6,
            "rope_theta": 10000.0,
            "layer_types": ["sliding_attention", "full_attention"],
            "no_rope_layers": [1],
            "dflash_config": {
                "block_size": 8,
                "mask_token_id": 63,
                "conv_kernel_size": K_CONV,
                "conv_group_size": G_CONV,
                "selector_rank": RANK_SEL,
                "selector_top_k": 8,
                "tap_mode": "block_readout",
                "target_layer_ids": [0, 1, 2, 3, 4],
            },
        }
        (dflash_dir / "config.json").write_text(json.dumps(cfg))

        df2_t: Dict[str, mx.array] = {
            "fc.weight": mx.random.normal((H, TAPS * H)) * 0.04,
            "hidden_norm.weight": mx.ones((H,)),
            "norm.weight": mx.ones((H,)),
            "candidate_selector.hidden_projection.weight": mx.random.normal((RANK_SEL, H)) * 0.04,
            "candidate_selector.predecessor_codebook": mx.random.normal((V, RANK_SEL)) * 0.04,
            "candidate_selector.successor_codebook": mx.random.normal((V, RANK_SEL)) * 0.04,
        }
        for i in range(L):
            p = f"layers.{i}"
            df2_t[f"{p}.input_layernorm.weight"] = mx.ones((H,))
            df2_t[f"{p}.post_attention_layernorm.weight"] = mx.ones((H,))
            df2_t[f"{p}.self_attn.q_norm.weight"] = mx.ones((HD,))
            df2_t[f"{p}.self_attn.k_norm.weight"] = mx.ones((HD,))
            df2_t[f"{p}.self_attn.q_proj.weight"] = mx.random.normal((Q_H * HD, H)) * 0.05
            df2_t[f"{p}.self_attn.k_proj.weight"] = mx.random.normal((KV_H * HD, H)) * 0.05
            df2_t[f"{p}.self_attn.v_proj.weight"] = mx.random.normal((KV_H * HD, H)) * 0.05
            df2_t[f"{p}.self_attn.o_proj.weight"] = mx.random.normal((H, Q_H * HD)) * 0.05
            df2_t[f"{p}.mlp.gate_proj.weight"] = mx.random.normal((FFN, H)) * 0.05
            df2_t[f"{p}.mlp.up_proj.weight"] = mx.random.normal((FFN, H)) * 0.05
            df2_t[f"{p}.mlp.down_proj.weight"] = mx.random.normal((H, FFN)) * 0.05
            df2_t[f"{p}.attention_conv.base_kernel"] = mx.zeros((2, K_CONV, H))
            df2_t[f"{p}.attention_conv.kernel_projection.weight"] = mx.random.normal(
                (2 * K_CONV * (H // G_CONV), H)
            ) * 0.02
            df2_t[f"{p}.mlp_conv.base_kernel"] = mx.zeros((2, K_CONV, H))
            df2_t[f"{p}.mlp_conv.kernel_projection.weight"] = mx.random.normal(
                (2 * K_CONV * (H // G_CONV), H)
            ) * 0.02
        save_safetensors(dflash_dir / "model.safetensors", df2_t, {"smoke": "1"}, dtype_str="BF16")

        # Quantized Q4_G64 embed_tokens & lm_head matching real Nano MLX checkpoint!
        emb_f = mx.random.normal((V, H)).astype(mx.bfloat16) * 0.2
        lm_f = mx.random.normal((V, H)).astype(mx.bfloat16) * 0.2
        ew, es, eb = mx.quantize(emb_f, group_size=64, bits=4)
        lw, ls, lb = mx.quantize(lm_f, group_size=64, bits=4)
        mx.eval(ew, es, eb, lw, ls, lb)
        (model_dir / "config.json").write_text(
            json.dumps({"quantization": {"bits": 4, "group_size": 64, "mode": "affine"}})
        )
        # Save mixed U32 + BF16 quantized head shard
        hdr: Dict[str, Any] = {"__metadata__": {}}
        blobs: List[bytes] = []
        off = 0
        for name, arr, dt in (
            ("model.embed_tokens.weight", ew, "U32"),
            ("model.embed_tokens.scales", es, "BF16"),
            ("model.embed_tokens.biases", eb, "BF16"),
            ("lm_head.weight", lw, "U32"),
            ("lm_head.scales", ls, "BF16"),
            ("lm_head.biases", lb, "BF16"),
        ):
            raw = (
                np.array(arr.astype(mx.uint32), copy=False).tobytes()
                if dt == "U32"
                else np.array(arr.astype(mx.bfloat16).view(mx.uint16), copy=False).tobytes()
            )
            hdr[name] = {"dtype": dt, "shape": list(arr.shape), "data_offsets": [off, off + len(raw)]}
            blobs.append(raw)
            off += len(raw)
        hb = json.dumps(hdr, separators=(",", ":")).encode("utf-8")
        hb += b" " * ((8 - len(hb) % 8) % 8)
        with open(model_dir / "model.safetensors", "wb") as f:
            f.write(struct.pack("<Q", len(hb)))
            f.write(hb)
            for b in blobs:
                f.write(b)

        for si in range(4):
            _write_synthetic_df2span(replay_dir / f"span_{si}.df2span", si, TAPS * H, V)

        res = train_drafter_lora(
            replay_dir=replay_dir,
            out_path=out_path,
            model_dir=model_dir,
            dflash_dir=dflash_dir,
            name="smoke-lora",
            rank=4,
            alpha=8.0,
            steps=30,
            batch_size=4,
            lr=3e-3,
            prop_len=6,
            max_ctx_len=32,
            min_al_gain=0.05,
            force_save=True,
        )
        assert res["saved"], f"Expected saved LoRA: {res}"
        assert res["best_val_loss"] < res["base_val"]["loss"], f"Loss did not drop: {res}"
        loaded = load_safetensors_keys(out_path)
        assert len(loaded) == L * 5 * 2, f"Expected {L*10} LoRA tensors, got {len(loaded)}"
        assert not any("k_proj" in k or "v_proj" in k or "fc" in k for k in loaded)
        print(
            f"[smoke-test] PASSED! loss {res['base_val']['loss']:.4f} -> {res['best_val_loss']:.4f}, "
            f"TREE_6 AL {res['base_val']['expected_al']:.3f} -> {res['best_val_al']:.3f}, "
            f"{len(loaded)} KV-invariant LoRA tensors exported cleanly.",
            flush=True,
        )


def main() -> None:
    ap = argparse.ArgumentParser(
        description="Zero-95B-RAM local Apple Silicon MLX online LoRA trainer for NemoChonk DFlash2."
    )
    ap.add_argument("--smoke-test", action="store_true", help="Run fast synthetic end-to-end test.")
    ap.add_argument(
        "--replay-dir",
        type=Path,
        default=Path(os.path.expanduser("~/.cache/chonkmetal/dflash_replay")),
    )
    ap.add_argument(
        "--out",
        type=Path,
        default=Path(os.path.expanduser("~/.chonkmetal/drafter/active.safetensors")),
    )
    ap.add_argument(
        "--model-dir",
        type=Path,
        default=None,
        help="Path to local NemoChonk-Nano-95B MLX checkpoint (reads only embed_tokens + lm_head).",
    )
    ap.add_argument(
        "--dflash-dir",
        type=Path,
        default=None,
        help="Path to local DFlash2-Code checkpoint directory (config.json + model.safetensors).",
    )
    ap.add_argument("--name", type=str, default="nano-repo-lora")
    ap.add_argument("--rank", type=int, default=16)
    ap.add_argument("--alpha", type=float, default=32.0)
    ap.add_argument("--steps", type=int, default=80)
    ap.add_argument("--batch-size", type=int, default=8)
    ap.add_argument("--lr", type=float, default=8e-5)
    ap.add_argument("--weight-decay", type=float, default=1e-2)
    ap.add_argument("--gamma", type=float, default=0.78)
    ap.add_argument("--miss-weight", type=float, default=1.5)
    ap.add_argument("--long-ctx-weight", type=float, default=1.25)
    ap.add_argument("--kl-base-weight", type=float, default=0.35)
    ap.add_argument("--kl-top-k", type=int, default=64)
    ap.add_argument("--prop-len", type=int, default=8)
    ap.add_argument("--val-frac", type=float, default=0.2)
    ap.add_argument("--max-ctx-len", type=int, default=512)
    ap.add_argument("--dense-stride", type=int, default=0)
    ap.add_argument("--include-non-neural", action="store_true")
    ap.add_argument("--min-al-gain", type=float, default=0.08)
    ap.add_argument("--max-bucket-drop", type=float, default=0.05)
    ap.add_argument("--eval-metric", choices=["tree_6", "tree_8", "linear_8"], default="tree_6")
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--force-save", action="store_true")
    ap.add_argument("--promote-url", type=str, default=None)
    args = ap.parse_args()

    if args.smoke_test:
        run_smoke_test()
        return

    if args.model_dir is None or args.dflash_dir is None:
        ap.error("--model-dir and --dflash-dir are required unless --smoke-test is passed")

    res = train_drafter_lora(
        replay_dir=args.replay_dir,
        out_path=args.out,
        model_dir=args.model_dir,
        dflash_dir=args.dflash_dir,
        name=args.name,
        rank=args.rank,
        alpha=args.alpha,
        steps=args.steps,
        batch_size=args.batch_size,
        lr=args.lr,
        weight_decay=args.weight_decay,
        gamma=args.gamma,
        miss_weight=args.miss_weight,
        long_ctx_weight=args.long_ctx_weight,
        kl_base_weight=args.kl_base_weight,
        kl_top_k=args.kl_top_k,
        prop_len=args.prop_len,
        val_frac=args.val_frac,
        max_ctx_len=args.max_ctx_len,
        dense_stride=args.dense_stride,
        include_non_neural=args.include_non_neural,
        min_al_gain=args.min_al_gain,
        max_bucket_drop=args.max_bucket_drop,
        eval_metric=args.eval_metric,
        seed=args.seed,
        force_save=args.force_save,
        promote_url=args.promote_url,
    )
    print(json.dumps(res, indent=2), flush=True)


if __name__ == "__main__":
    main()
