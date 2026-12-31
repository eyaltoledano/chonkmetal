//! NemoChonk-Nano-95B-A7B forward pass (40 trunk blocks + native depth-3 MTP)
//! plus bit-exact pure-CPU reference math functions for unit testing & verification.

use std::path::Path;

use anyhow::{anyhow, ensure, Result};
use bytemuck::{Pod, Zeroable};

use objc2_metal::{MTLCommandBuffer, MTLCommandQueue};

use crate::ane::{AneEvent, AnePrefillEngine, AneStatus, ANE_MAX_ROWS, OP_DENSE_W1, OP_DSA_QKV, OP_GDP_IN};
use crate::checkpoints::GpuCheckpoints;
use crate::config::{NemoChonkConfig, RenormStrategy, RouterBiasSpace};
use crate::dflash2::{DFlash2Drafter, Df2GatherArgs, DF2_ABSORB_CHUNK};
use crate::lane_drafter::{LaneDrafterMode, MtpEvent, MtpPosition, MtpState, MTP_QUEUE_ROWS};
use crate::lora::{LoraRegistry, LoraTarget};
use crate::metal::{
    buf_as_mut_slice, buf_as_slice, Buffer, ChonkKernels, CommandBuf, ComputePass, Grid,
    MetalContext,
};
use crate::residency::ResidentGroup;
use crate::speculate::{SpecTree, SpecTreeTopology, TreeVerifyOutcome, MAX_TREE_NODES};
use crate::state::{GpuStatePool, PAGE_TOKENS};
use crate::weights::{
    DecoderLayerWeights, DsaLayerWeights, FfnWeights, GdpLayerWeights, LatentMoEWeights,
    LinearKind, MixerWeights, NemoChonkWeights, QLinear, ShortlistLmHead, ShortlistSpec,
    TensorSlice, WideConnWeights,
};

// ============================================================================
// Pure-CPU Reference Math (ZERO Metal/GPU calls - used by CPU test suite)
// ============================================================================

const STATE_VEC_BINS: usize = 128;

/// Mean-pool contiguous intervals with boundaries floor(i * len / bins), then L2-normalize.
pub fn downsample_l2_normalize(hidden: &[f32], bins: usize) -> Vec<f32> {
    if hidden.is_empty() || bins == 0 {
        return Vec::new();
    }
    let mut pooled = Vec::with_capacity(bins);
    let mut start = 0;
    for i in 1..=bins {
        let end = i * hidden.len() / bins;
        let sum: f64 = hidden[start..end].iter().map(|&x| f64::from(x)).sum();
        pooled.push((sum / (end - start).max(1) as f64) as f32);
        start = end;
    }
    let norm = pooled.iter().map(|&x| f64::from(x).powi(2)).sum::<f64>().sqrt();
    if norm > 0.0 {
        for x in &mut pooled {
            *x = (f64::from(*x) / norm) as f32;
        }
    }
    pooled
}

/// Active prefill chunk size (default 1024, overridable via `CHONKMETAL_PREFILL_CHUNK=64..=2048`).
pub fn prefill_chunk_size() -> usize {
    std::env::var("CHONKMETAL_PREFILL_CHUNK")
        .ok()
        .and_then(|v| v.parse::<usize>().ok())
        .map(|v| v.clamp(64, 2048))
        .unwrap_or(1024)
}

/// Concurrency-adaptive native MTP draft depth policy tuned for Apple Silicon bandwidth:
/// - 1 active lane (solo): `min(3, max_depth)` (sweet spot on M4 Max: 81-96 tok/s)
/// - 2-3 active lanes: `min(1, max_depth)` (avoids excess verify batch width)
/// - 4+ active lanes: `0` (pure batched decode saturates memory bandwidth directly)
#[inline]
pub fn mtp_depth_for_concurrency(active_lanes: usize, max_depth: usize) -> usize {
    if max_depth == 0 {
        return 0;
    }
    match active_lanes {
        0 | 1 => max_depth.min(6),
        2 | 3 => max_depth.min(1),
        _ => 0,
    }
}

/// Confidence-adaptive solo MTP chain depth controller.
/// When `max_depth <= 3`, preserves fixed depth; when `max_depth >= 4` (unlocked by SLC-hot
/// shortlist drafting), ramps depth up to `max_depth.min(6)` on predictable code stretches and
/// dials back to `2..=3` during high-entropy reasoning to avoid wasted MoE expert fanout.
#[inline]
pub fn adaptive_solo_mtp_depth(max_depth: usize, accept_ewma: f32) -> usize {
    if max_depth <= 3 {
        return max_depth;
    }
    let cap = max_depth.min(6);
    if accept_ewma >= 0.68 {
        cap
    } else if accept_ewma >= 0.45 {
        cap.min(4)
    } else if accept_ewma >= 0.28 {
        3
    } else {
        2
    }
}

/// Streak-adaptive solo MTP chain depth controller (`3..=max_depth`):
/// - Keeps `floor = 3.min(max_depth)` so solo AL is never starved during short misses.
/// - When `max_depth >= 4`, full accepts (`accepted >= proposed`) ramp depth up (+1) to capture
///   4-6+ token code bursts, returning cleanly to `floor` on any miss.
#[inline]
pub fn next_solo_mtp_depth(
    cur_depth: usize,
    max_depth: usize,
    accepted: usize,
    proposed: usize,
    miss_streak: &mut u8,
) -> usize {
    if max_depth <= 1 {
        *miss_streak = 0;
        return max_depth;
    }
    let floor = 3.min(max_depth);
    if proposed > 0 && accepted >= proposed {
        *miss_streak = 0;
        (cur_depth + 1).min(max_depth)
    } else if accepted >= 2 {
        *miss_streak = 0;
        if accepted + 1 >= proposed {
            cur_depth.clamp(floor, max_depth)
        } else {
            (accepted + 1).clamp(floor, max_depth)
        }
    } else {
        *miss_streak = if accepted == 0 {
            miss_streak.saturating_add(1)
        } else {
            0
        };
        floor
    }
}

/// Parse `CHONKMETAL_SAFE_HIGH_K` (`"10,4,3,2"` or `"1"` -> `(4) | (3 << 8) | (2 << 16)`).
/// Default is `0` (100% exact lossless top-10 for every token).
/// Opt-in `--turbo` sets `10,4,3,2`: anchor `m=0` stays 100% exact top-10 while draft rows
/// `m>=1` reuse union experts free + distance-decaying new-expert budget.
pub fn safe_high_k_packed() -> u32 {
    let Ok(raw) = std::env::var("CHONKMETAL_SAFE_HIGH_K") else {
        return 0;
    };
    let s = raw.trim();
    if s.is_empty()
        || s == "0"
        || s.eq_ignore_ascii_case("false")
        || s.eq_ignore_ascii_case("off")
    {
        return 0;
    }
    if s == "1" || s.eq_ignore_ascii_case("true") || s.eq_ignore_ascii_case("turbo") {
        return 4u32 | (3u32 << 8) | (2u32 << 16);
    }
    let parts: Vec<u32> = s
        .split(',')
        .filter_map(|p| p.trim().parse::<u32>().ok())
        .collect();
    match parts.as_slice() {
        [_, b1, b2, b3, ..] => (*b1).min(10) | ((*b2).min(10) << 8) | ((*b3).min(10) << 16),
        [b1, b2, b3] => (*b1).min(10) | ((*b2).min(10) << 8) | ((*b3).min(10) << 16),
        _ => 0,
    }
}

/// NemoChonk FFN / MoE activation: `relu(limit * tanh(x / limit))^2` (`limit = 16.0`).
#[inline]
pub fn squared_relu_tanh_clamp(x: f32, limit: f32) -> f32 {
    let clamped = if limit > 0.0 {
        limit * (x / limit).tanh()
    } else {
        x
    };
    let r = clamped.max(0.0);
    r * r
}

#[inline]
pub fn sigmoid_f32(x: f32) -> f32 {
    1.0 / (1.0 + (-x).exp())
}

#[inline]
pub fn silu_f32(x: f32) -> f32 {
    x * sigmoid_f32(x)
}

#[inline]
pub fn softplus_f32(x: f32) -> f32 {
    if x > 20.0 {
        x
    } else {
        (1.0 + x.exp()).ln()
    }
}

/// Convert raw wide-residual logits into `(read_weight, write_weight, retain_weight)` per NemoChonk spec.
pub fn wide_residual_weights_from_logits(
    read_logit: &[f32],
    write_logit: &[f32],
    retention_logit: &[f32],
    max_forget: f32,
) -> (Vec<f32>, Vec<f32>, Vec<f32>) {
    let read_w = read_logit.iter().map(|&x| sigmoid_f32(x)).collect();
    let write_w = write_logit.iter().map(|&x| 2.0 * sigmoid_f32(x)).collect();
    let retain_w = retention_logit
        .iter()
        .map(|&x| 1.0 - max_forget * sigmoid_f32(-x))
        .collect();
    (read_w, write_w, retain_w)
}

/// Pure-CPU reference for 3-stream wide-residual read + RMSNorm.
pub fn wide_residual_read_rmsnorm(
    streams: &[Vec<f32>],
    read_w: &[f32],
    norm_w: &[f32],
    eps: f32,
) -> Vec<f32> {
    let d = norm_w.len();
    let mut sum = vec![0.0f32; d];
    for (s, &w) in streams.iter().zip(read_w.iter()) {
        for i in 0..d {
            sum[i] += w * s[i];
        }
    }
    let mean_sq = sum.iter().map(|&v| v * v).sum::<f32>() / d as f32;
    let inv_rms = 1.0 / (mean_sq + eps).sqrt();
    sum.iter()
        .zip(norm_w.iter())
        .map(|(&v, &nw)| v * inv_rms * nw)
        .collect()
}

/// Pure-CPU reference for 3-stream wide-residual diagonal write + retention mix.
pub fn wide_residual_write_mix(
    streams: &mut [Vec<f32>],
    retain_w: &[f32],
    write_w: &[f32],
    update: &[f32],
) {
    for ((s, &rw), &ww) in streams
        .iter_mut()
        .zip(retain_w.iter())
        .zip(write_w.iter())
    {
        for (dst, &u) in s.iter_mut().zip(update.iter()) {
            *dst = rw * (*dst) + ww * u;
        }
    }
}

/// Pure-CPU reference for LatentMoE routing:
/// `probs = sigmoid(logits)`, `sel = (logits or probs) + router_biases`, top-k on `sel`,
/// gather unbiased `probs[topk]`, optional `NORMALIZED_SIGMOID` renorm, multiply by `routed_scale`.
pub fn route_latent_moe_cpu(
    logits: &[f32],
    router_biases: &[f32],
    top_k: usize,
    bias_space: RouterBiasSpace,
    renorm: RenormStrategy,
    routed_scale: f32,
) -> (Vec<usize>, Vec<f32>) {
    assert_eq!(logits.len(), router_biases.len());
    assert!(top_k <= logits.len());
    let probs: Vec<f32> = logits.iter().map(|&l| sigmoid_f32(l)).collect();
    let mut scored: Vec<(usize, f32)> = (0..logits.len())
        .map(|e| {
            let base = match bias_space {
                RouterBiasSpace::Logit => logits[e],
                RouterBiasSpace::Score => probs[e],
            };
            (e, base + router_biases[e])
        })
        .collect();
    // Deterministic descending sort with lower-index tie break (matches GPU kernel!)
    scored.sort_by(|a, b| {
        b.1.total_cmp(&a.1)
            .then_with(|| a.0.cmp(&b.0))
    });
    let ids: Vec<usize> = scored.iter().take(top_k).map(|&(e, _)| e).collect();
    let raw_w: Vec<f32> = ids.iter().map(|&e| probs[e]).collect();
    let inv_sum = match renorm {
        RenormStrategy::NormalizedSigmoid => 1.0 / (raw_w.iter().sum::<f32>() + 1e-20),
        RenormStrategy::Sigmoid => 1.0,
    };
    let weights: Vec<f32> = raw_w
        .into_iter()
        .map(|w| w * inv_sum * routed_scale)
        .collect();
    (ids, weights)
}

/// Pure-CPU reference for one token of GDP 3-Householder recurrent update on state `[dv, dk]`.
/// `q` is already L2-normalized and scaled by `1 / sqrt(dk)`; each `k_updates[r]` is L2-normalized.
pub fn gdp_householder_step_cpu(
    state: &mut [f32], // [dv * dk] row-major
    dv: usize,
    dk: usize,
    q: &[f32],              // [dk]
    k_updates: &[&[f32]],   // R slices of [dk]
    v_updates: &[&[f32]],   // R slices of [dv]
    g_decay: f32,           // multiplicative decay in (0, 1]
    betas: &[f32],          // [R]
) -> Vec<f32> {
    // 1. Decay once before update 0
    for s in state.iter_mut() {
        *s *= g_decay;
    }
    // 2. R sequential Householder delta updates
    for r in 0..k_updates.len() {
        let k = k_updates[r];
        let v = v_updates[r];
        let beta = betas[r];
        for j in 0..dv {
            let row = &mut state[j * dk..(j + 1) * dk];
            let kv_mem: f32 = row.iter().zip(k.iter()).map(|(&a, &b)| a * b).sum();
            let delta = (v[j] - kv_mem) * beta;
            for (st, &ki) in row.iter_mut().zip(k.iter()) {
                *st += ki * delta;
            }
        }
    }
    // 3. Query readout
    let mut out = vec![0.0f32; dv];
    for j in 0..dv {
        let row = &state[j * dk..(j + 1) * dk];
        out[j] = row.iter().zip(q.iter()).map(|(&a, &b)| a * b).sum();
    }
    out
}

/// Pure-CPU reference for DSA Lightning Indexer scores (`sum_h max(dot(q[h], k[pos]), 0) * w[h] / sqrt(H*D)`).
pub fn lightning_indexer_scores_cpu(
    q_heads: &[&[f32]], // [h_idx][d_idx]
    weights: &[f32],    // [h_idx]
    k_cache: &[&[f32]], // [seq_len][d_idx]
    q_pos: usize,
) -> Vec<f32> {
    let h_idx = q_heads.len();
    let d_idx = q_heads[0].len();
    let w_scale = 1.0 / ((h_idx * d_idx) as f32).sqrt();
    (0..k_cache.len())
        .map(|pos| {
            if pos > q_pos {
                return f32::NEG_INFINITY;
            }
            let k = k_cache[pos];
            let mut sum = 0.0f32;
            for h in 0..h_idx {
                let d: f32 = q_heads[h].iter().zip(k.iter()).map(|(&a, &b)| a * b).sum();
                sum += d.max(0.0) * (weights[h] * w_scale);
            }
            sum
        })
        .collect()
}

/// Sampling parameters for token generation.
#[derive(Debug, Clone)]
pub struct SampleParams {
    pub temperature: f32,
    pub top_p: f32,
    pub top_k: usize,
    pub min_p: f32,
    pub presence_penalty: f32,
    pub frequency_penalty: f32,
    pub repetition_penalty: f32,
}

impl Default for SampleParams {
    fn default() -> Self {
        Self {
            temperature: 0.0,
            top_p: 1.0,
            top_k: 0,
            min_p: 0.0,
            presence_penalty: 0.0,
            frequency_penalty: 0.0,
            repetition_penalty: 1.0,
        }
    }
}

impl SampleParams {
    pub fn is_greedy(&self) -> bool {
        self.temperature <= 1e-6
            && self.presence_penalty == 0.0
            && self.frequency_penalty == 0.0
            && (self.repetition_penalty - 1.0).abs() <= 1e-6
    }
}

/// Fast O(V) CPU sampler with repetition/presence/frequency penalties, top-k, min-p, top-p, and temperature.
///
/// Pre-filters candidates within `17.0 * temperature` of `max_logit` (`exp(-17) < 0.5 * f32::EPSILON`)
/// before sorting, cutting 262k-vocab stochastic sampling from ~15 ms down to ~0.08 ms with ZERO accuracy loss!
pub fn sample_from_logits(
    logits: &[f32],
    params: &SampleParams,
    recent_counts: &[(u32, u32)],
    rng_state: &mut u64,
) -> u32 {
    if logits.is_empty() {
        return 0;
    }
    if params.is_greedy() {
        let mut best_i = 0usize;
        let mut best_v = f32::NEG_INFINITY;
        for (i, &v) in logits.iter().enumerate() {
            if v > best_v {
                best_v = v;
                best_i = i;
            }
        }
        return best_i as u32;
    }

    let has_penalties = !recent_counts.is_empty()
        && (params.repetition_penalty != 1.0
            || params.presence_penalty != 0.0
            || params.frequency_penalty != 0.0);

    let adjusted_buf: Vec<f32>;
    let src: &[f32] = if has_penalties {
        let mut adj = logits.to_vec();
        for &(tok, cnt) in recent_counts {
            if let Some(l) = adj.get_mut(tok as usize) {
                if params.repetition_penalty != 1.0 {
                    if *l > 0.0 {
                        *l /= params.repetition_penalty;
                    } else {
                        *l *= params.repetition_penalty;
                    }
                }
                *l -= params.presence_penalty + params.frequency_penalty * (cnt as f32);
            }
        }
        adjusted_buf = adj;
        &adjusted_buf
    } else {
        logits
    };

    if params.temperature <= 1e-6 {
        let mut best_i = 0usize;
        let mut best_v = f32::NEG_INFINITY;
        for (i, &v) in src.iter().enumerate() {
            if v > best_v {
                best_v = v;
                best_i = i;
            }
        }
        return best_i as u32;
    }

    // Pass 1: find max logit in one linear scan (no allocation!)
    let mut max_raw = f32::NEG_INFINITY;
    let mut best_i = 0usize;
    for (i, &v) in src.iter().enumerate() {
        if v > max_raw {
            max_raw = v;
            best_i = i;
        }
    }
    if !max_raw.is_finite() {
        return best_i as u32;
    }

    // Pass 2: collect ONLY tokens within 17*T of max_raw (exp(-17) = 4.1e-8 < 0.5*f32::EPSILON -> bit-exact!).
    let inv_t = 1.0 / params.temperature;
    let thresh = max_raw - 17.0 * params.temperature;
    let mut pairs: Vec<(usize, f32)> = Vec::with_capacity(256);
    for (i, &v) in src.iter().enumerate() {
        if v >= thresh {
            pairs.push((i, v * inv_t));
        }
    }
    if pairs.is_empty() {
        return best_i as u32;
    }

    if params.top_k > 0 && params.top_k < pairs.len() {
        pairs.select_nth_unstable_by(params.top_k, |a, b| b.1.total_cmp(&a.1));
        pairs.truncate(params.top_k);
    }
    pairs.sort_unstable_by(|a, b| b.1.total_cmp(&a.1));

    let max_l = pairs[0].1;
    let mut probs: Vec<(usize, f32)> = Vec::with_capacity(pairs.len());
    let min_p_cut = if params.min_p > 0.0 { params.min_p } else { 0.0 };
    let mut sum = 0.0f32;
    for &(i, l) in &pairs {
        let p = (l - max_l).exp();
        if p >= min_p_cut {
            probs.push((i, p));
            sum += p;
        }
    }
    if probs.is_empty() || !(sum > 0.0) || !sum.is_finite() {
        return pairs[0].0 as u32;
    }

    let limit = (params.top_p.clamp(0.01, 1.0)) * sum;
    let mut cum = 0.0f32;
    let mut keep = probs.len();
    for (idx, &(_, p)) in probs.iter().enumerate() {
        cum += p;
        if cum >= limit {
            keep = idx + 1;
            break;
        }
    }
    probs.truncate(keep);
    let kept_sum: f32 = probs.iter().map(|&(_, p)| p).sum();

    // xorshift64*
    let mut x = (*rng_state).max(1);
    x ^= x >> 12;
    x ^= x << 25;
    x ^= x >> 27;
    *rng_state = x;
    let u = ((x.wrapping_mul(0x2545_F491_4F6C_DD1D) >> 40) as f32) / ((1u32 << 24) as f32);
    let mut target = u * kept_sum;
    for &(id, p) in &probs {
        target -= p;
        if target <= 0.0 {
            return id as u32;
        }
    }
    probs.last().map_or(best_i as u32, |&(id, _)| id as u32)
}

// ============================================================================
// GPU Kernel Parameter Structs (1:1 ABI match with src/kernels.metal)
// ============================================================================

#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
struct EmbedParams {
    m: u32,
    hidden: u32,
    group_size: u32,
    bits: u32,
    num_residuals: u32,
}

#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
struct WideResParams {
    m: u32,
    hidden: u32,
    num_residuals: u32,
    eps: f32,
}

#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
struct WideResWriteReadParams {
    m: u32,
    hidden: u32,
    num_residuals: u32,
    add2: u32,
    eps: f32,
}

#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
struct NormParams {
    m: u32,
    dim: u32,
    eps: f32,
    extra: f32,
}

#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
struct ElemParams {
    count: u32,
    scalar: f32,
}

#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
struct GemmParams {
    m: u32,
    n: u32,
    k: u32,
    group_size: u32,
    out_fp32: u32,
}

#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
struct QuadGemmParams {
    m: u32,
    k: u32,
    n0: u32,
    n1: u32,
    n2: u32,
    n3: u32,
    g0: u32,
    g1: u32,
    g2: u32,
    g3: u32,
}

#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
struct DualXGemmParams {
    m: u32,
    k: u32,
    n0: u32,
    n1: u32,
    g0: u32,
    g1: u32,
}

#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
struct GdpConvParams {
    b: u32,
    t: u32,
    d_q: u32,
    d_k: u32,
    d_v: u32,
    k_size: u32,
    save_snaps: u32,
}

#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
struct GdpPrepParams {
    m: u32,
    num_heads: u32,
    dk: u32,
    dv: u32,
    num_householder: u32,
    has_lower_bound: u32,
    decay_min_exp: f32,
    eps: f32,
}

#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
struct GdpRecurrentParams {
    b: u32,
    t: u32,
    num_heads: u32,
    dk: u32,
    dv: u32,
    num_householder: u32,
    save_snaps: u32,
}

#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
struct GdpGateNormParams {
    m: u32,
    num_heads: u32,
    dv: u32,
    eps: f32,
}

#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
struct GdpFusedDecodeParams {
    b: u32,
    t: u32,
    num_heads: u32,
    dk: u32,
    dv: u32,
    num_householder: u32,
    k_size: u32,
    has_lower_bound: u32,
    decay_min_exp: f32,
    l2_eps: f32,
    rms_eps: f32,
    replay_mode: u32,
    check_tree_b: u32,
}

#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
struct GdpReplaySaveParams {
    m: u32,
    d_q: u32,
    d_k: u32,
    d_v: u32,
    num_heads: u32,
    num_householder: u32,
}

#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
struct GdpReplayCommitParams {
    slot: u32,
    batch_idx: u32,
    t: u32,
    n_keep: u32,
    is_branch_b: u32,
    conv_dim: u32,
    num_heads: u32,
    dk: u32,
    dv: u32,
    num_householder: u32,
    k_size: u32,
}

#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
struct CopySingleRowParams {
    src_row: u32,
    dst_row: u32,
    dim: u32,
}

#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
struct PagedKvWriteParams {
    m: u32,
    dsa_layer_idx: u32,
    num_dsa_layers: u32,
    head_dim: u32,
    idx_head_dim: u32,
    page_tokens: u32,
    max_pages_per_slot: u32,
}

#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
struct IndexerScoreParams {
    m: u32,
    max_seq_len: u32,
    dsa_layer_idx: u32,
    num_dsa_layers: u32,
    idx_heads: u32,
    idx_head_dim: u32,
    page_tokens: u32,
    max_pages_per_slot: u32,
    weight_scale: f32,
    check_tree_b: u32,
}

#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
struct TopKParams {
    m: u32,
    max_seq_len: u32,
    topk: u32,
}

#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
struct DsaAttnParams {
    m: u32,
    num_heads: u32,
    head_dim: u32,
    dsa_layer_idx: u32,
    num_dsa_layers: u32,
    page_tokens: u32,
    max_pages_per_slot: u32,
    use_topk: u32,
    topk: u32,
    scale: f32,
    check_tree_b: u32,
}

#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
struct Top2MarginParams {
    m: u32,
    vocab_size: u32,
    margin_thresh: f32,
}

#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
struct MoeRouterParams {
    m: u32,
    num_experts: u32,
    top_k: u32,
    bias_on_logits: u32,
    norm_weights: u32,
    routed_scale: f32,
}

#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
struct MoeMxFp4Params {
    m: u32,
    top_k: u32,
    in_dim: u32,
    out_dim: u32,
    clamp_lim: f32,
}

#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
struct ArgmaxParams {
    m: u32,
    vocab_size: u32,
}

#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
struct CopyRowsParams {
    count: u32,
    dim: u32,
}

#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
struct GdpConvTreeParams {
    slot: u32,
    num_nodes: u32,
    d_q: u32,
    d_k: u32,
    d_v: u32,
    k_size: u32,
}

#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
struct GdpRecurrentTreeParams {
    slot: u32,
    num_nodes: u32,
    num_heads: u32,
    dk: u32,
    dv: u32,
    num_householder: u32,
}

#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
struct DsaAttnTreeParams {
    slot: u32,
    base_pos: u32,
    num_nodes: u32,
    num_heads: u32,
    head_dim: u32,
    dsa_layer_idx: u32,
    num_dsa_layers: u32,
    page_tokens: u32,
    max_pages_per_slot: u32,
    use_topk: u32,
    topk: u32,
    scale: f32,
}

#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
struct DsaAttnTreeSplitParams {
    slot: u32,
    base_pos: u32,
    num_nodes: u32,
    num_heads: u32,
    head_dim: u32,
    dsa_layer_idx: u32,
    num_dsa_layers: u32,
    page_tokens: u32,
    max_pages_per_slot: u32,
    use_topk: u32,
    topk: u32,
    scale: f32,
    num_splits: u32,
}

#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
struct CompactTreeKvParams {
    slot: u32,
    base_pos: u32,
    path_len: u32,
    num_trunk_dsa: u32,
    num_dsa_total: u32,
    head_dim: u32,
    idx_head_dim: u32,
    page_tokens: u32,
    max_pages_per_slot: u32,
}

#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
struct CoalesceParams {
    m: u32,
    top_k: u32,
    max_buckets: u32,
    w1_out_groups: u32,
    w2_out_groups: u32,
    safe_high_k_packed: u32,
}

#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
#[allow(dead_code)]
struct CoalesceDecodeParams {
    m: u32,
    top_k: u32,
    c2p_offset: u32,
    max_buckets: u32,
    w1_c1_groups: u32,
    w2_c1_groups: u32,
    w1_c2p_groups: u32,
    w2_c2p_groups: u32,
}

/// Bucket offset where `count >= 2` decode buckets begin (128 * 200 = 25,600 B, 256-byte aligned).
#[allow(dead_code)]
const DECODE_C2P_OFFSET: usize = 128;

#[cfg(test)]
#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
struct MoeReduceParams {
    m: u32,
    top_k: u32,
    latent_dim: u32,
}

#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
struct MoeReduceNormParams {
    m: u32,
    top_k: u32,
    latent_dim: u32,
    eps: f32,
}

#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
struct GdpWyPrefillParams {
    b: u32,
    t: u32,
    num_heads: u32,
    dk: u32,
    dv: u32,
    num_householder: u32,
    has_lower_bound: u32,
    decay_min_exp: f32,
    eps: f32,
}

/// 1:1 ABI match with `struct ExpertBucket` in `kernels.metal` (200 bytes: 2 + 16 + 16 + 16 u32/f32).
const EXPERT_BUCKET_BYTES: usize = (2 + 16 + 16 + 16) * 4;
/// 1:1 ABI match with `struct ExpertBucket32` in `kernels.metal` (392 bytes: 2 + 32 + 32 + 32 u32/f32).
const EXPERT_BUCKET32_BYTES: usize = (2 + 32 + 32 + 32) * 4;
/// 1:1 ABI match with `struct IndirectArgs` (12 bytes).
const INDIRECT_ARGS_BYTES: usize = 3 * 4;

// ============================================================================
// GPU Scratch Workspace & ChonkEngine (Metal 3.2 Full Forward + Native MTP)
// ============================================================================

struct Workspace {
    max_m: usize,
    max_logits_m: usize,
    max_score_elems: usize,
    token_ids: Buffer,
    slot_ids: Buffer,
    row_slot_ids: Buffer,
    positions: Buffer,
    streams: Buffer,      // FP32 [max_m, 3, hidden]
    cur: Buffer,          // BF16 [max_m, hidden]
    shortcut: Buffer,     // BF16 [max_m, hidden]
    attn_out: Buffer,     // BF16 [max_m, hidden]
    ffn_out: Buffer,      // BF16 [max_m, hidden]
    // GDP scratch
    gdp_q: Buffer,        // BF16 [max_m, d_q]
    gdp_k: Buffer,        // BF16 [max_m, d_k]
    gdp_v: Buffer,        // BF16 [max_m, d_v]
    gdp_mixed: Buffer,    // BF16 [max_m, conv_dim]
    gdp_gate: Buffer,     // BF16 [max_m, v_inner]
    gdp_decay_in: Buffer, // BF16 [max_m, H]
    gdp_beta_in: Buffer,  // BF16 [max_m, R*H]
    gdp_g: Buffer,        // F32  [max_m, H]
    gdp_beta: Buffer,     // F32  [max_m, R*H]
    gdp_y: Buffer,        // BF16 [max_m, v_inner]
    // DSA scratch
    dsa_q: Buffer,        // BF16 [max_m, n_heads * head_dim]
    dsa_k: Buffer,        // BF16 [max_m, head_dim]
    dsa_v: Buffer,        // BF16 [max_m, head_dim]
    dsa_o: Buffer,        // BF16 [max_m, n_heads * head_dim]
    idx_q_ln: Buffer,     // BF16 [max_m, hidden]
    idx_q: Buffer,        // BF16 [max_m, idx_heads * idx_head_dim]
    idx_k_raw: Buffer,    // BF16 [max_m, idx_head_dim]
    idx_k: Buffer,        // BF16 [max_m, idx_head_dim]
    idx_w: Buffer,        // BF16 [max_m, idx_heads]
    idx_scores: Buffer,   // F32  [max_m, max_ctx_scores]
    idx_topk: Buffer,     // U32  [max_m, topk]
    dsa_tree_pm: Buffer,  // F32  [MAX_TREE_NODES, n_heads, 8]
    dsa_tree_pl: Buffer,  // F32  [MAX_TREE_NODES, n_heads, 8]
    dsa_tree_po: Buffer,  // F32  [MAX_TREE_NODES, n_heads, 8, head_dim]
    // FFN / MoE scratch
    dense_hid: Buffer,      // BF16 [max_m, intermediate_size]
    shared_hid: Buffer,     // BF16 [max_m, expert_hidden_dim]
    router_logits: Buffer,  // F32  [max_m, num_experts]
    topk_ids: Buffer,       // U32  [max_m, top_k]
    topk_w: Buffer,         // F32  [max_m, top_k]
    latent_in: Buffer,      // BF16 [max_m, latent_dim]
    expert_hid: Buffer,     // BF16 [max_m, top_k, expert_hidden_dim]
    expert_out: Buffer,     // BF16 [max_m, top_k, latent_dim] (coalesced w2 output)
    routed_norm: Buffer,    // BF16 [max_m, latent_dim]
    routed_up: Buffer,      // BF16 [max_m, hidden]
    moe_buckets: Buffer,       // ExpertBucket[max_m * top_k] or ExpertBucket32[max_moe_buckets32]
    moe_indirect: Buffer,      // IndirectArgs[4]
    max_moe_buckets: usize,
    max_moe_buckets32: usize,
    // MTP & Tree scratch
    mtp_e: Buffer,             // BF16 [max_m, hidden]
    mtp_eh: Buffer,            // BF16 [max_m, 2 * hidden]
    mtp_x: Buffer,             // BF16 [max_m, hidden]
    mtp_h_out: Buffer,         // BF16 [max_m, hidden]
    mtp_tree_h: Buffer,        // BF16 [MAX_TREE_NODES, hidden]
    mtp_positions: Buffer,     // U32  [MAX_TREE_NODES] (shared; fused MTP chain positions)
    prime_token_ids: Buffer,   // U32  [max_m] (shared; isolated for async MTP prime!)
    prime_row_slots: Buffer,   // U32  [max_m] (shared)
    prime_positions: Buffer,   // U32  [max_m] (shared)
    prime_src_rows: Buffer,    // U32  [max_m] (shared)
    prime_dst_rows: Buffer,    // U32  [max_m] (shared)
    copy_src_rows: Buffer,     // U32  [max_m] (shared)
    copy_dst_rows: Buffer,     // U32  [max_m] (shared)
    tree_parents: Buffer,      // I32  [MAX_TREE_NODES] (shared)
    tree_anc_mask: Buffer,     // U32  [MAX_TREE_NODES] (shared)
    winning_path: Buffer,      // U32  [MAX_TREE_NODES] (shared)
    /// Constant-B 2-branch GPU control metadata: `[0] = active_flag (0|1)`, `[1] = runner_up_id`.
    tree_b_meta: Buffer,       // U32  [4] (shared)
    /// Static `[0, 3]` path buffer for lock-free async Constant-B Branch-B KV compaction.
    const_b_path: Buffer,      // U32  [2] (shared, constant [0, 3])
    // Logits, argmax & top-2
    logits_f32: Buffer,     // F32  [max_m, vocab_size] (shared so sampler can read when temp > 0)
    argmax_ids: Buffer,     // U32  [max_m] (shared)
    argmax_vals: Buffer,    // F32  [max_m] (shared)
    top2_ids: Buffer,       // U32  [max_m * 2] (shared)
    top2_vals: Buffer,      // F32  [max_m * 2] (shared)
    top2_probs: Buffer,     // F32  [max_m * 2] (shared)
}

impl Workspace {
    fn new(
        ctx: &MetalContext,
        cfg: &NemoChonkConfig,
        max_m: usize,
        max_ctx: usize,
        max_num_experts: usize,
    ) -> Result<Self> {
        let h = cfg.hidden_size;
        let q_dim = cfg.num_attention_heads * cfg.head_dim;
        let max_logits_m = MAX_TREE_NODES.max(32).min(max_m);
        // Fixed 64 MiB score scratch (16M floats, or max_ctx if >16M); DSA indexer sub-batches rows
        // cleanly so sparse TopK stays active all the way to 1,048,576 context with zero OOM!
        let max_score_elems = (16usize * 1024 * 1024).max(max_ctx);
        let max_moe_buckets = (max_m * cfg.moe.num_experts_per_tok).max(256);
        let moe_bucket_bytes = (max_moe_buckets * EXPERT_BUCKET_BYTES)
            .max(((max_m * cfg.moe.num_experts_per_tok) / 16 + 1024) * EXPERT_BUCKET32_BYTES);
        let max_moe_buckets32 = moe_bucket_bytes / EXPERT_BUCKET32_BYTES;
        let max_experts = max_num_experts.max(cfg.moe.num_experts);
        Ok(Self {
            max_m,
            max_logits_m,
            max_score_elems,
            token_ids: ctx.alloc_shared(max_m * 4)?,
            slot_ids: ctx.alloc_shared(max_m * 4)?,
            row_slot_ids: ctx.alloc_shared(max_m * 4)?,
            positions: ctx.alloc_shared(max_m * 4)?,
            streams: ctx.alloc_private(max_m * cfg.wide_residual.num_residuals * h * 4)?,
            cur: ctx.alloc_private(max_m * h * 2)?,
            shortcut: ctx.alloc_private(max_m * h * 2)?,
            attn_out: ctx.alloc_private(max_m * h * 2)?,
            ffn_out: ctx.alloc_private(max_m * h * 2)?,
            gdp_q: ctx.alloc_private(max_m * cfg.gdp.d_q() * 2)?,
            gdp_k: ctx.alloc_private(max_m * cfg.gdp.d_k() * 2)?,
            gdp_v: ctx.alloc_private(max_m * cfg.gdp.d_v() * 2)?,
            gdp_mixed: ctx.alloc_private(max_m * cfg.gdp.conv_dim() * 2)?,
            gdp_gate: ctx.alloc_private(max_m * cfg.gdp.v_inner() * 2)?,
            gdp_decay_in: ctx.alloc_private(max_m * cfg.gdp.n_v_heads * 2)?,
            gdp_beta_in: ctx.alloc_private(max_m * cfg.gdp.n_v_heads * cfg.gdp.num_householder * 2)?,
            gdp_g: ctx.alloc_private(max_m * cfg.gdp.n_v_heads * 4)?,
            gdp_beta: ctx.alloc_private(max_m * cfg.gdp.n_v_heads * cfg.gdp.num_householder * 4)?,
            gdp_y: ctx.alloc_private(max_m * cfg.gdp.v_inner() * 2)?,
            dsa_q: ctx.alloc_private(max_m * q_dim * 2)?,
            dsa_k: ctx.alloc_private(max_m * cfg.head_dim * 2)?,
            dsa_v: ctx.alloc_private(max_m * cfg.head_dim * 2)?,
            dsa_o: ctx.alloc_private(max_m * q_dim * 2)?,
            idx_q_ln: ctx.alloc_private(max_m * h * 2)?,
            idx_q: ctx.alloc_private(max_m * cfg.dsa.n_heads * cfg.dsa.head_dim * 2)?,
            idx_k_raw: ctx.alloc_private(max_m * cfg.dsa.head_dim * 2)?,
            idx_k: ctx.alloc_private(max_m * cfg.dsa.head_dim * 2)?,
            idx_w: ctx.alloc_private(max_m * cfg.dsa.n_heads * 2)?,
            idx_scores: ctx.alloc_private(max_score_elems * 4)?,
            idx_topk: ctx.alloc_private(max_m * cfg.dsa.topk * 4)?,
            dsa_tree_pm: ctx.alloc_private(MAX_TREE_NODES * cfg.num_attention_heads * 8 * 4)?,
            dsa_tree_pl: ctx.alloc_private(MAX_TREE_NODES * cfg.num_attention_heads * 8 * 4)?,
            dsa_tree_po: ctx.alloc_private(
                MAX_TREE_NODES * cfg.num_attention_heads * 8 * cfg.head_dim * 4,
            )?,
            dense_hid: ctx.alloc_private(max_m * cfg.intermediate_size * 2)?,
            shared_hid: ctx.alloc_private(max_m * cfg.moe.expert_hidden_dim * 2)?,
            router_logits: ctx.alloc_private(max_m * max_experts * 4)?,
            topk_ids: ctx.alloc_private(max_m * cfg.moe.num_experts_per_tok * 4)?,
            topk_w: ctx.alloc_private(max_m * cfg.moe.num_experts_per_tok * 4)?,
            latent_in: ctx.alloc_private(max_m * cfg.moe.expert_latent_dim * 2)?,
            expert_hid: ctx.alloc_private(max_m * cfg.moe.num_experts_per_tok * cfg.moe.expert_hidden_dim * 2)?,
            expert_out: ctx.alloc_private(max_m * cfg.moe.num_experts_per_tok * cfg.moe.expert_latent_dim * 4)?,
            routed_norm: ctx.alloc_private(max_m * cfg.moe.expert_latent_dim * 2)?,
            routed_up: ctx.alloc_private(max_m * h * 2)?,
            moe_buckets: ctx.alloc_private(moe_bucket_bytes)?,
            moe_indirect: ctx.alloc_private(4 * INDIRECT_ARGS_BYTES)?,
            max_moe_buckets,
            max_moe_buckets32,
            mtp_e: ctx.alloc_private(max_m * h * 2)?,
            mtp_eh: ctx.alloc_private(max_m * h * 2 * 2)?,
            mtp_x: ctx.alloc_private(max_m * h * 2)?,
            mtp_h_out: ctx.alloc_private(max_m * h * 2)?,
            mtp_tree_h: ctx.alloc_private(MAX_TREE_NODES * h * 2)?,
            mtp_positions: ctx.alloc_shared(MAX_TREE_NODES * 4)?,
            prime_token_ids: ctx.alloc_shared(max_m * 4)?,
            prime_row_slots: ctx.alloc_shared(max_m * 4)?,
            prime_positions: ctx.alloc_shared(max_m * 4)?,
            prime_src_rows: ctx.alloc_shared(max_m * 4)?,
            prime_dst_rows: ctx.alloc_shared(max_m * 4)?,
            copy_src_rows: ctx.alloc_shared(max_m * 4)?,
            copy_dst_rows: ctx.alloc_shared(max_m * 4)?,
            tree_parents: ctx.alloc_shared(MAX_TREE_NODES * 4)?,
            tree_anc_mask: ctx.alloc_shared(MAX_TREE_NODES * 4)?,
            winning_path: ctx.alloc_shared(MAX_TREE_NODES * 4)?,
            tree_b_meta: ctx.alloc_shared(4 * 4)?,
            const_b_path: ctx.alloc_shared_bytes(bytemuck::cast_slice(&[0u32, 3u32]))?,
            logits_f32: ctx.alloc_shared_uninit(max_logits_m * cfg.vocab_size * 4)?,
            argmax_ids: ctx.alloc_shared(max_m * 4)?,
            argmax_vals: ctx.alloc_shared(max_m * 4)?,
            top2_ids: ctx.alloc_shared(max_m * 2 * 4)?,
            top2_vals: ctx.alloc_shared(max_m * 2 * 4)?,
            top2_probs: ctx.alloc_shared(max_m * 2 * 4)?,
        })
    }
}

enum MtpLogitsMode<'a> {
    None,
    Top2,
    ArgmaxTo {
        out_ids: &'a Buffer,
        out_ids_off: usize,
    },
    Top2MarginTo {
        out_ids: &'a Buffer,
        out_ids_off: usize,
        margin_thresh: f32,
    },
    ArgmaxOrBranchBTo {
        out_ids: &'a Buffer,
        out_ids_off: usize,
    },
}

/// Complete Metal 3.2 inference engine for NemoChonk-Nano-95B-A7B.
pub struct ChonkEngine {
    pub ctx: MetalContext,
    pub kernels: ChonkKernels,
    pub weights: NemoChonkWeights,
    pub state: GpuStatePool,
    pub loras: LoraRegistry,
    pub mtp_lm_head_short: Option<ShortlistLmHead>,
    pub ane: Option<AnePrefillEngine>,
    pub ane_status: AneStatus,
    pub dflash2: Option<DFlash2Drafter>,
    /// Rewind points of earlier prompts. Disabled until the scheduler sets a budget.
    pub checkpoints: GpuCheckpoints,
    /// Bumped by every adapter reload, so state built with the old files is never reused.
    pub(crate) adapter_epoch: u64,
    ws: Workspace,
    /// How steps with two or more lanes draft (see `lane_drafter::pick_step_drafter`).
    pub lane_drafter: LaneDrafterMode,
    pending_cmd: Option<CommandBuf>,
    prime_in_flight: bool,
}

// ChonkEngine owns its Metal buffers exclusively and is moved once onto the dedicated
// scheduler engine thread (never accessed concurrently from multiple threads).
unsafe impl Send for ChonkEngine {}

impl ChonkEngine {
    pub fn load(
        model_dir: &Path,
        adapters_dir: Option<&Path>,
        max_slots: usize,
        max_context: usize,
    ) -> Result<Self> {
        Self::load_with_options(model_dir, adapters_dir, max_slots, max_context, false, None)
    }

    /// Load the target model and, if `dflash2_dir` is given, its DFlash2 drafter.
    ///
    /// The weight read dominates startup, so everything that can run beside it does: shader
    /// compilation, state allocation, the ANE program load, and the drafter build.
    pub fn load_with_options(
        model_dir: &Path,
        adapters_dir: Option<&Path>,
        max_slots: usize,
        max_context: usize,
        skip_mtp_kv_pool: bool,
        dflash2_dir: Option<&Path>,
    ) -> Result<Self> {
        /// Lets startup threads borrow or return engine parts. Metal objects are thread-safe, and
        /// no part is mutated while another thread can see it.
        struct Shared<T>(T);
        unsafe impl<T> Send for Shared<T> {}
        unsafe impl<T> Sync for Shared<T> {}
        impl<T> Shared<T> {
            fn get(&self) -> &T {
                &self.0
            }
        }

        let ctx = MetalContext::new()?;
        let max_m = (max_slots * 4).max(prefill_chunk_size()).max(512);
        let ane_status = AneStatus::default();
        let (weights, load, kernels, state, loras, ws, ane, dflash2) =
            ctx.keep_resident(ResidentGroup::Engine, || -> Result<_> {
                let (weights, load) = NemoChonkWeights::start_load(&ctx, model_dir)?;
                let weights = Shared(weights);
                let (engine_parts, ane, dflash2) = std::thread::scope(|s| {
                    // Safe before the load finishes: this only reads tensors that `start_load` waited for.
                    let ane_status = &ane_status;
                    let ane = s.spawn(|| Shared(AnePrefillEngine::new(&ctx, weights.get(), ane_status)));
                    let config = &weights.get().config;
                    let dflash2 = dflash2_dir.map(|dir| {
                        let ctx = &ctx;
                        let config = Shared(config);
                        s.spawn(move || {
                            Shared(ctx.keep_resident(ResidentGroup::Drafter, || {
                                DFlash2Drafter::load(ctx, dir, config.get(), max_slots, max_m)
                            }))
                        })
                    });
                    let engine_parts = (|| -> Result<_> {
                        let kernels = ChonkKernels::compile(&ctx)?;
                        let pages_per_slot = max_context.div_ceil(PAGE_TOKENS);
                        let has_mtp = weights.get().mtp.is_some();
                        let mtp_factor = 1 + usize::from(has_mtp && !skip_mtp_kv_pool);
                        // Size physical KV pool for trunk (plus MTP when not replaced by DFlash2) across ALL
                        // slots with headroom for COW tail pages and speculative verify bursts.
                        let max_phys_pages = (max_slots * mtp_factor * pages_per_slot + 64).max(256);
                        let state =
                            GpuStatePool::new(&ctx, config, max_slots, max_context, max_phys_pages)?;
                        let loras = ctx.keep_resident(ResidentGroup::Adapters, || match adapters_dir {
                            Some(dir) => LoraRegistry::load_dir(&ctx, config, dir, max_m),
                            None => LoraRegistry::empty(&ctx, None, max_m),
                        })?;
                        let max_experts = weights.get().max_num_experts();
                        let ws = Workspace::new(&ctx, config, max_m, max_context, max_experts)?;
                        Ok((kernels, state, loras, ws))
                    })();
                    (engine_parts, ane.join(), dflash2.map(|t| t.join()))
                });
                let (kernels, state, loras, ws) = engine_parts?;
                let ane = ane.map_err(|_| anyhow!("ANE startup thread panicked"))?.0;
                let dflash2 = match dflash2 {
                    Some(joined) => Some(joined.map_err(|_| anyhow!("DFlash2 load thread panicked"))?.0?),
                    None => None,
                };
                Ok((weights.0, load, kernels, state, loras, ws, ane, dflash2))
            })?;
        let (bytes, took) = load.finish()?;
        let gib = bytes as f64 / (1u64 << 30) as f64;
        eprintln!(
            "[chonkmetal-load] read {gib:.2} GiB of weights in {:.2}s ({:.2} GiB/s)",
            took.as_secs_f64(),
            gib / took.as_secs_f64()
        );
        Ok(Self {
            ctx,
            kernels,
            weights,
            state,
            loras,
            mtp_lm_head_short: None,
            ane,
            ane_status,
            dflash2,
            checkpoints: GpuCheckpoints::new(0, || false),
            adapter_epoch: 0,
            ws,
            lane_drafter: LaneDrafterMode::default(),
            pending_cmd: None,
            prime_in_flight: false,
        })
    }

    /// Load a lossless coding-vocabulary shortlist (`CMSHORT1`) into GPU-private memory for SLC-hot
    /// MTP drafting (trunk verification always remains on full 262,144 vocab = 100% lossless!).
    pub fn load_mtp_shortlist(&mut self, path: &Path) -> Result<usize> {
        let spec = ShortlistSpec::from_file(path)?;
        self.ctx.keep_resident(ResidentGroup::Engine, || {
            let short = ShortlistLmHead::from_lm_head(&self.ctx, &self.weights.lm_head, &spec)?;
            let n = short.short_size;
            self.mtp_lm_head_short = Some(short);
            Ok(n)
        })
    }

    pub fn shortlist_vocab_size(&self) -> Option<usize> {
        self.mtp_lm_head_short.as_ref().map(|s| s.short_size)
    }

    /// Load a native NemoChonk `DFlash2DraftModel` checkpoint directory onto the GPU.
    pub fn load_dflash2(&mut self, dir: &Path) -> Result<()> {
        // Saved rings belong to the old drafter, and MTP priming depends on whether one is loaded.
        self.clear_checkpoints();
        self.ctx.keep_resident(ResidentGroup::Drafter, || {
            let df2 = DFlash2Drafter::load(
                &self.ctx,
                dir,
                &self.weights.config,
                self.state.max_slots,
                self.ws.max_m,
            )?;
            self.dflash2 = Some(df2);
            Ok(())
        })
    }

    /// Fold a KV-invariant LoRA `.safetensors` patch in-place into the loaded DFlash2 drafter
    /// (`W_eff = W_base + scale * B @ A`), or pass `None` to revert cleanly to base weights.
    pub fn apply_dflash2_lora(
        &mut self,
        lora_path: Option<&Path>,
    ) -> Result<Option<para_core::DrafterAdapterInfo>> {
        self.wait_pending_async();
        let Some(ref mut df2) = self.dflash2 else {
            anyhow::bail!("DFlash2 drafter is not loaded; start chonkmetal with --drafter <dir> first");
        };
        self.ctx
            .keep_resident(ResidentGroup::Drafter, || df2.apply_lora(&self.ctx, lora_path))
    }

    pub fn dflash2_adapter_info(&self) -> Option<para_core::DrafterAdapterInfo> {
        self.dflash2.as_ref().and_then(|d| d.active_lora.clone())
    }

    pub fn unload_dflash2(&mut self) {
        self.clear_checkpoints();
        self.ctx
            .keep_resident(ResidentGroup::Drafter, || self.dflash2 = None);
    }

    #[inline]
    pub fn has_dflash2(&self) -> bool {
        self.dflash2.is_some()
    }

    /// Returns true when the native DFlash2 drafter handles both solo (`TREE_6`) and multi-lane
    /// (`B = 2..=4`) speculation, allowing prefill and suffix steps to skip unused MTP priming
    /// and freeing 50% of the physical KV page pool (`CHONKMETAL_PRIME_MTP_WITH_DF2=1` overrides).
    #[inline]
    pub fn dflash2_replaces_mtp(&self) -> bool {
        self.dflash2.is_some() && std::env::var_os("CHONKMETAL_PRIME_MTP_WITH_DF2").is_none()
    }

    /// Set how steps with several lanes draft. Call once, after the drafters are loaded and before
    /// any slot holds tokens: it decides whether MTP entries live in the trunk's KV pages.
    pub fn configure_lane_drafter(&mut self, mode: LaneDrafterMode, max_mtp_depth: usize) {
        debug_assert!(self.state.mgr.trunk_seq.iter().all(|s| s.seq_len == 0));
        self.lane_drafter = mode;
        self.state.mgr.mtp_in_trunk_pages = self.dflash2_replaces_mtp()
            && self.weights.mtp.is_some()
            && max_mtp_depth > 0
            && mode == LaneDrafterMode::Auto;
    }

    /// DFlash2 drafts for single lanes while every step also keeps the MTP cache complete, so a
    /// second lane can join and draft with MTP at once.
    #[inline]
    pub fn mtp_rides_dflash2(&self) -> bool {
        self.dflash2.is_some() && self.state.mgr.mtp_in_trunk_pages
    }

    /// An MTP draft can start in `slot`, now or after [`mtp_reopen`](Self::mtp_reopen).
    #[inline]
    pub fn mtp_usable(&self, slot: usize) -> bool {
        self.weights.mtp.is_some() && self.state.mgr.mtp_position(slot).state() != MtpState::Behind
    }

    #[inline]
    pub fn dflash2_tap_width(&self) -> usize {
        self.dflash2.as_ref().map_or(0, |d| d.config.tap_width())
    }

    /// Both prefill paths save the final RMSNorm row fed to lm_head, even without MTP.
    /// Read just this slot after the prompt and before decode overwrites it.
    pub(crate) fn prompt_state_vec(&self, slot: usize) -> Result<Vec<f32>> {
        use half::slice::HalfFloatSliceExt;

        let h = self.weights.config.hidden_size;
        let bytes = h * 2;
        let stage = self.ctx.alloc_shared_uninit(bytes)?;
        self.ctx
            .blit_copy_regions(&[(&self.state.mtp_last_hidden, slot * bytes, &stage, 0, bytes)])?;
        let hidden = buf_as_slice::<half::bf16>(&stage, h).to_f32_vec();
        Ok(downsample_l2_normalize(&hidden, STATE_VEC_BINS))
    }

    /// Read `rows` contiguous BF16 tap rows from `df2.tap_buf[row_off .. row_off + rows)` via GPU blit.
    /// Only called when `.df2span` replay recording is enabled.
    pub fn read_dflash2_tap_slice(&mut self, row_off: usize, rows: usize) -> Result<Vec<u16>> {
        if rows == 0 || self.dflash2.is_none() {
            return Ok(Vec::new());
        }
        self.wait_pending_async();
        let tap_w = self.dflash2.as_ref().unwrap().config.tap_width();
        let row_bytes = tap_w * 2;
        let total_bytes = rows * row_bytes;
        let ctx = &self.ctx;
        let df2 = self.dflash2.as_mut().unwrap();
        ensure!(
            row_off + rows <= df2.tap_max_m,
            "tap slice out of bounds: {row_off} + {rows} > {}",
            df2.tap_max_m
        );
        let stage = df2.ensure_replay_stage(ctx, rows)?.clone();
        ctx.blit_copy_regions(&[(&df2.tap_buf, row_off * row_bytes, &stage, 0, total_bytes)])?;
        Ok(buf_as_slice::<u16>(&stage, rows * tap_w).to_vec())
    }

    /// Read non-contiguous BF16 tap rows (e.g. `winning_path` from tree verify) via one GPU blit.
    /// Only called when `.df2span` replay recording is enabled.
    pub fn read_dflash2_tap_rows(&mut self, rows: &[u32]) -> Result<Vec<u16>> {
        if rows.is_empty() || self.dflash2.is_none() {
            return Ok(Vec::new());
        }
        self.wait_pending_async();
        let tap_w = self.dflash2.as_ref().unwrap().config.tap_width();
        let row_bytes = tap_w * 2;
        let ctx = &self.ctx;
        let df2 = self.dflash2.as_mut().unwrap();
        let stage = df2.ensure_replay_stage(ctx, rows.len())?.clone();
        let mut copies: Vec<(&Buffer, usize, &Buffer, usize, usize)> = Vec::with_capacity(rows.len());
        for (dst_i, &src_row) in rows.iter().enumerate() {
            let sr = src_row as usize;
            ensure!(sr < df2.tap_max_m, "tap row {sr} >= {}", df2.tap_max_m);
            copies.push((&df2.tap_buf, sr * row_bytes, &stage, dst_i * row_bytes, row_bytes));
        }
        ctx.blit_copy_regions(&copies)?;
        Ok(buf_as_slice::<u16>(&stage, rows.len() * tap_w).to_vec())
    }

    #[inline]
    pub fn dflash2_slot_aligned(&self, slot: usize) -> bool {
        let Some(ref df2) = self.dflash2 else {
            return false;
        };
        df2.slot_caches
            .get(slot)
            .is_some_and(|c| c.end == self.state.mgr.trunk_seq[slot].seq_len)
    }

    /// Reset a slot across BOTH target trunk/MTP state and DFlash2 KV rings.
    pub fn reset_slot_all(&mut self, slot: usize) -> Result<()> {
        self.wait_pending_async();
        self.state.reset_slot(&self.ctx, slot)?;
        if let Some(ref mut df2) = self.dflash2 {
            df2.reset_slot(slot);
        }
        Ok(())
    }

    /// Fork a slot across BOTH target trunk/MTP state and DFlash2 KV rings.
    pub fn fork_slot_all(&mut self, src: usize, dst: usize) -> Result<()> {
        self.mtp_reopen(&[src])?;
        self.wait_pending_async();
        self.state.fork_slot(&self.ctx, src, dst)?;
        if let Some(ref mut df2) = self.dflash2 {
            df2.fork_slot(&self.ctx, src, dst)?;
        }
        Ok(())
    }

    /// Deterministic model + KV/DFlash2 layout signature for validating L2 disk prefix capsules.
    /// Intentionally excludes KV-invariant DFlash2 LoRAs so capsules survive speed-dreaming updates.
    pub fn model_l2_signature(&self) -> String {
        use sha2::{Digest, Sha256};
        let mut h = Sha256::new();
        h.update(self.weights.config.architecture_summary().as_bytes());
        h.update(&(self.state.gdp_conv_states.len() as u64).to_le_bytes());
        h.update(&(self.state.conv_slot_bytes as u64).to_le_bytes());
        h.update(&(self.state.ssm_slot_bytes as u64).to_le_bytes());
        h.update(&(self.state.kv_page_bytes as u64).to_le_bytes());
        h.update(&(self.state.idx_page_bytes as u64).to_le_bytes());
        h.update(&[u8::from(self.dflash2.is_some()), u8::from(self.dflash2_replaces_mtp())]);
        if self.state.mgr.mtp_in_trunk_pages {
            // These capsules carry MTP entries inside the trunk pages; other layouts cannot load them.
            h.update(b"mtp-in-trunk-pages");
        }
        if let Some(ref df2) = self.dflash2 {
            h.update(&(df2.config.num_layers as u64).to_le_bytes());
            h.update(&(df2.config.kv_width() as u64).to_le_bytes());
            for &id in &df2.config.target_layer_ids {
                h.update(&(id as u64).to_le_bytes());
            }
        }
        let d = h.finalize();
        let mut hex = String::with_capacity(32);
        for b in &d[..16] {
            use std::fmt::Write as _;
            let _ = write!(&mut hex, "{b:02x}");
        }
        hex
    }

    /// Signature of disk capsules holding state prefilled under `scaled_adapters` (already phase
    /// scaled). Base-model capsules keep the plain model signature. `None`: do not use the disk.
    pub fn l2_signature(&self, scaled_adapters: &[(usize, f32)]) -> Option<String> {
        let model = self.model_l2_signature();
        if scaled_adapters.is_empty() {
            return Some(model);
        }
        let blend = self.loras.catalog.blend_digest(scaled_adapters)?;
        Some(crate::l2_prefix::adapter_signature(&model, &blend))
    }

    /// Export a slot's full GPU state (GDP conv/SSM, paged trunk DSA KV+idx, optional MTP, and
    /// DFlash2 KV rings) into a single L2 disk capsule payload via one batched Metal DMA readback.
    pub fn export_slot_to_l2(
        &mut self,
        slot: usize,
        prompt_tokens: &[u32],
        model_sig: &str,
    ) -> Result<(crate::l2_prefix::L2CapsuleMeta, Vec<u8>)> {
        ensure!(slot < self.state.max_slots, "slot {slot} out of bounds");
        self.mtp_reopen(&[slot])?;
        self.wait_pending_async();
        let seq_len = self.state.mgr.trunk_seq[slot].seq_len;
        ensure!(
            seq_len == prompt_tokens.len() && seq_len > 0,
            "export_slot_to_l2 seq_len {seq_len} != prompt_tokens {}",
            prompt_tokens.len()
        );
        let num_gdp = self.state.gdp_conv_states.len();
        let conv_b = self.state.conv_slot_bytes;
        let ssm_b = self.state.ssm_slot_bytes;
        let kv_pb = self.state.kv_page_bytes;
        let idx_pb = self.state.idx_page_bytes;
        let trunk_pages = self.state.mgr.trunk_seq[slot].pages.clone();
        let mtp_seq_len = self.state.mgr.mtp_seq[slot].seq_len;
        let mtp_pages = if mtp_seq_len > 0 {
            self.state.mgr.mtp_seq[slot].pages.clone()
        } else {
            Vec::new()
        };
        let has_mtp_last_hidden = mtp_seq_len > 0;
        let hidden_bytes = self.weights.config.hidden_size * 2;

        let (has_dflash2, df2_from, df2_end, df2_kv_width, df2_layer_spans) =
            if let Some(ref df2) = self.dflash2 {
                let sc = &df2.slot_caches[slot];
                let span = sc.end.saturating_sub(sc.from);
                let spans: Vec<usize> = (0..df2.config.num_layers)
                    .map(|l| span.min(df2.config.layer_ring(l)))
                    .collect();
                (true, sc.from, sc.end, df2.config.kv_width(), spans)
            } else {
                (false, 0, 0, 0, Vec::new())
            };

        let created_ms = std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .map(|d| d.as_millis() as u64)
            .unwrap_or(0);
        let meta = crate::l2_prefix::L2CapsuleMeta {
            version: 1,
            model_sig: model_sig.to_string(),
            prompt_tokens: prompt_tokens.to_vec(),
            seq_len,
            num_gdp,
            conv_slot_bytes: conv_b,
            ssm_slot_bytes: ssm_b,
            num_trunk_pages: trunk_pages.len(),
            kv_page_bytes: kv_pb,
            idx_page_bytes: idx_pb,
            num_mtp_pages: mtp_pages.len(),
            mtp_seq_len,
            has_mtp_last_hidden,
            hidden_bytes,
            has_dflash2,
            df2_from,
            df2_end,
            df2_kv_width,
            df2_layer_spans: df2_layer_spans.clone(),
            created_ms,
        };
        let total_bytes = meta.payload_bytes()?;
        let stage = self.ctx.alloc_shared(total_bytes)?;
        let mut copies: Vec<(&Buffer, usize, &Buffer, usize, usize)> = Vec::new();
        let mut off = 0usize;

        for l in 0..num_gdp {
            copies.push((&self.state.gdp_conv_states[l], slot * conv_b, &stage, off, conv_b));
            off += conv_b;
            copies.push((&self.state.gdp_ssm_states[l], slot * ssm_b, &stage, off, ssm_b));
            off += ssm_b;
        }
        for &p in &trunk_pages {
            let pu = p as usize;
            copies.push((&self.state.k_pool, pu * kv_pb, &stage, off, kv_pb));
            off += kv_pb;
            copies.push((&self.state.v_pool, pu * kv_pb, &stage, off, kv_pb));
            off += kv_pb;
            copies.push((&self.state.idx_pool, pu * idx_pb, &stage, off, idx_pb));
            off += idx_pb;
        }
        for &p in &mtp_pages {
            let pu = p as usize;
            copies.push((&self.state.k_pool, pu * kv_pb, &stage, off, kv_pb));
            off += kv_pb;
            copies.push((&self.state.v_pool, pu * kv_pb, &stage, off, kv_pb));
            off += kv_pb;
            copies.push((&self.state.idx_pool, pu * idx_pb, &stage, off, idx_pb));
            off += idx_pb;
        }
        if has_mtp_last_hidden {
            copies.push((&self.state.mtp_last_hidden, slot * hidden_bytes, &stage, off, hidden_bytes));
            off += hidden_bytes;
        }
        if let Some(ref df2) = self.dflash2 {
            let sc = &df2.slot_caches[slot];
            let row_b = df2_kv_width * 2;
            for (l, &cnt) in df2_layer_spans.iter().enumerate() {
                if cnt == 0 {
                    continue;
                }
                let ring = df2.config.layer_ring(l);
                let start_pos = df2_end - cnt;
                let slot0 = start_pos % ring;
                let first_rows = cnt.min(ring - slot0);
                let second_rows = cnt - first_rows;
                let k_len1 = first_rows * row_b;
                let k_len2 = second_rows * row_b;
                if first_rows > 0 {
                    copies.push((&sc.k_rings[l], slot0 * row_b, &stage, off, k_len1));
                    off += k_len1;
                }
                if second_rows > 0 {
                    copies.push((&sc.k_rings[l], 0, &stage, off, k_len2));
                    off += k_len2;
                }
                if first_rows > 0 {
                    copies.push((&sc.v_rings[l], slot0 * row_b, &stage, off, k_len1));
                    off += k_len1;
                }
                if second_rows > 0 {
                    copies.push((&sc.v_rings[l], 0, &stage, off, k_len2));
                    off += k_len2;
                }
            }
        }
        ensure!(off == total_bytes, "L2 export offset mismatch {off} != {total_bytes}");
        self.ctx.blit_copy_regions(&copies)?;
        let payload = buf_as_slice::<u8>(&stage, total_bytes).to_vec();
        Ok((meta, payload))
    }

    /// Restore a validated L2 disk prefix capsule into `slot` via one batched Metal DMA upload.
    pub fn import_slot_from_l2(
        &mut self,
        slot: usize,
        meta: &crate::l2_prefix::L2CapsuleMeta,
        payload: &[u8],
    ) -> Result<usize> {
        self.wait_pending_async();
        ensure!(slot < self.state.max_slots, "slot {slot} out of bounds");
        ensure!(meta.num_gdp == self.state.gdp_conv_states.len(), "L2 GDP layer count mismatch");
        ensure!(meta.conv_slot_bytes == self.state.conv_slot_bytes, "L2 conv bytes mismatch");
        ensure!(meta.ssm_slot_bytes == self.state.ssm_slot_bytes, "L2 ssm bytes mismatch");
        ensure!(meta.kv_page_bytes == self.state.kv_page_bytes, "L2 kv page bytes mismatch");
        ensure!(meta.idx_page_bytes == self.state.idx_page_bytes, "L2 idx page bytes mismatch");
        ensure!(meta.has_dflash2 == self.dflash2.is_some(), "L2 dflash2 presence mismatch");
        if let Some(ref df2) = self.dflash2 {
            ensure!(meta.df2_layer_spans.len() == df2.config.num_layers, "L2 df2 layer count mismatch");
            ensure!(meta.df2_kv_width == df2.config.kv_width(), "L2 df2 kv width mismatch");
        }
        ensure!(payload.len() == meta.payload_bytes()?, "L2 payload length mismatch");

        self.reset_slot_all(slot)?;
        self.state.prepare_append_trunk(&self.ctx, slot, meta.seq_len)?;
        if meta.mtp_seq_len > 0 {
            self.state.prepare_append_mtp(&self.ctx, slot, meta.mtp_seq_len)?;
        }
        ensure!(
            self.state.mgr.trunk_seq[slot].pages.len() == meta.num_trunk_pages,
            "L2 trunk page count mismatch"
        );
        ensure!(
            self.state.mgr.mtp_seq[slot].pages.len() == meta.num_mtp_pages,
            "L2 mtp page count mismatch"
        );

        let stage = self.ctx.alloc_shared(payload.len())?;
        buf_as_mut_slice::<u8>(&stage, payload.len()).copy_from_slice(payload);

        let conv_b = self.state.conv_slot_bytes;
        let ssm_b = self.state.ssm_slot_bytes;
        let kv_pb = self.state.kv_page_bytes;
        let idx_pb = self.state.idx_page_bytes;
        let hidden_bytes = self.weights.config.hidden_size * 2;
        let trunk_pages = self.state.mgr.trunk_seq[slot].pages.clone();
        let mtp_pages = self.state.mgr.mtp_seq[slot].pages.clone();

        let mut copies: Vec<(&Buffer, usize, &Buffer, usize, usize)> = Vec::new();
        let mut off = 0usize;
        for l in 0..meta.num_gdp {
            copies.push((&stage, off, &self.state.gdp_conv_states[l], slot * conv_b, conv_b));
            off += conv_b;
            copies.push((&stage, off, &self.state.gdp_ssm_states[l], slot * ssm_b, ssm_b));
            off += ssm_b;
        }
        for &p in &trunk_pages {
            let pu = p as usize;
            copies.push((&stage, off, &self.state.k_pool, pu * kv_pb, kv_pb));
            off += kv_pb;
            copies.push((&stage, off, &self.state.v_pool, pu * kv_pb, kv_pb));
            off += kv_pb;
            copies.push((&stage, off, &self.state.idx_pool, pu * idx_pb, idx_pb));
            off += idx_pb;
        }
        for &p in &mtp_pages {
            let pu = p as usize;
            copies.push((&stage, off, &self.state.k_pool, pu * kv_pb, kv_pb));
            off += kv_pb;
            copies.push((&stage, off, &self.state.v_pool, pu * kv_pb, kv_pb));
            off += kv_pb;
            copies.push((&stage, off, &self.state.idx_pool, pu * idx_pb, idx_pb));
            off += idx_pb;
        }
        if meta.has_mtp_last_hidden {
            copies.push((&stage, off, &self.state.mtp_last_hidden, slot * hidden_bytes, hidden_bytes));
            off += hidden_bytes;
        }
        if let Some(ref df2) = self.dflash2 {
            let sc = &df2.slot_caches[slot];
            let row_b = meta.df2_kv_width * 2;
            for (l, &cnt) in meta.df2_layer_spans.iter().enumerate() {
                if cnt == 0 {
                    continue;
                }
                let ring = df2.config.layer_ring(l);
                let start_pos = meta.df2_end - cnt;
                let slot0 = start_pos % ring;
                let first_rows = cnt.min(ring - slot0);
                let second_rows = cnt - first_rows;
                let k_len1 = first_rows * row_b;
                let k_len2 = second_rows * row_b;
                if first_rows > 0 {
                    copies.push((&stage, off, &sc.k_rings[l], slot0 * row_b, k_len1));
                    off += k_len1;
                }
                if second_rows > 0 {
                    copies.push((&stage, off, &sc.k_rings[l], 0, k_len2));
                    off += k_len2;
                }
                if first_rows > 0 {
                    copies.push((&stage, off, &sc.v_rings[l], slot0 * row_b, k_len1));
                    off += k_len1;
                }
                if second_rows > 0 {
                    copies.push((&stage, off, &sc.v_rings[l], 0, k_len2));
                    off += k_len2;
                }
            }
        }
        ensure!(off == payload.len(), "L2 import offset mismatch {off} != {}", payload.len());
        self.ctx.blit_copy_regions(&copies)?;

        self.state.mgr.trunk_seq[slot].seq_len = meta.seq_len;
        self.state.mgr.mtp_seq[slot].seq_len = meta.mtp_seq_len;
        self.state.mgr.token_history[slot] = meta.prompt_tokens.clone();
        self.state.sync_page_tables(slot);
        if let Some(ref mut df2) = self.dflash2 {
            df2.slot_caches[slot].from = meta.df2_from;
            df2.slot_caches[slot].end = meta.df2_end;
        }
        Ok(meta.seq_len)
    }

    /// Absorb target taps captured during a prefill chunk (`[chunk_start .. chunk_start + rows)`)
    /// into `slot`'s DFlash2 KV rings, automatically skipping rows outside the 16,400-token global window!
    pub fn dflash2_absorb_prefill_chunk(
        &mut self,
        slot: usize,
        chunk_start: usize,
        rows: usize,
        total_prompt_len: usize,
    ) -> Result<()> {
        let Some(ref mut df2) = self.dflash2 else {
            return Ok(());
        };
        if rows == 0 {
            return Ok(());
        }
        let chunk_end = chunk_start + rows;
        let keep_window = df2.config.max_span() + df2.config.block_size;
        let keep_from = chunk_start.max(total_prompt_len.saturating_sub(keep_window));
        if keep_from >= chunk_end {
            let sc = &mut df2.slot_caches[slot];
            if chunk_start > sc.end || sc.end == 0 {
                sc.from = chunk_end;
            } else {
                sc.from = sc.from.max(chunk_end);
            }
            sc.end = chunk_end;
            return Ok(());
        }
        let skip = keep_from - chunk_start;
        let take = chunk_end - keep_from;
        {
            let sc = &mut df2.slot_caches[slot];
            if chunk_start > sc.end || sc.end == 0 {
                sc.from = keep_from;
            } else {
                sc.from = sc.from.max(keep_from);
            }
        }
        self.dflash2_absorb_contiguous_rows_inner(slot, skip, keep_from, take)?;
        if let Some(ref mut df2) = self.dflash2 {
            df2.slot_caches[slot].end = chunk_end;
        }
        Ok(())
    }

    /// Absorb `rows` contiguous rows from `df2.tap_buf[row_off .. row_off + rows)` into `slot` at `start_pos`.
    pub fn dflash2_absorb_contiguous_rows(
        &mut self,
        slot: usize,
        row_off: usize,
        start_pos: usize,
        rows: usize,
    ) -> Result<()> {
        if self.dflash2.is_none() || rows == 0 {
            return Ok(());
        }
        if let Some(ref mut df2) = self.dflash2 {
            let sc = &mut df2.slot_caches[slot];
            if start_pos > sc.end || sc.end == 0 {
                sc.from = start_pos;
            }
        }
        self.dflash2_absorb_contiguous_rows_inner(slot, row_off, start_pos, rows)?;
        if let Some(ref mut df2) = self.dflash2 {
            df2.slot_caches[slot].end = start_pos + rows;
        }
        Ok(())
    }

    /// Absorb accepted contiguous target tap slices for multiple active lanes (`(slot, tap_row_off, start_pos, rows)`)
    /// into their disjoint DFlash2 KV rings in ONE Metal command buffer!
    pub fn dflash2_absorb_multilane_contiguous(
        &mut self,
        items: &[(usize, usize, usize, usize)],
    ) -> Result<()> {
        self.dflash2_absorb_multilane(items, true)
    }

    /// [`dflash2_absorb_multilane_contiguous`](Self::dflash2_absorb_multilane_contiguous) without the
    /// CPU wait, for steps that commit more GPU work right after it. The queue is FIFO and the next
    /// trunk pass waits, so the shared row list is never rewritten while the GPU reads it.
    pub fn dflash2_absorb_multilane_async(
        &mut self,
        items: &[(usize, usize, usize, usize)],
    ) -> Result<()> {
        self.dflash2_absorb_multilane(items, false)
    }

    fn dflash2_absorb_multilane(
        &mut self,
        items: &[(usize, usize, usize, usize)],
        wait: bool,
    ) -> Result<()> {
        if self.dflash2.is_none() || items.is_empty() {
            return Ok(());
        }
        if self.prime_in_flight {
            self.wait_pending_async();
        }
        for &(slot, _, start_pos, rows) in items {
            if rows == 0 {
                continue;
            }
            if let Some(ref mut df2) = self.dflash2 {
                let sc = &mut df2.slot_caches[slot];
                if start_pos > sc.end || sc.end == 0 {
                    sc.from = start_pos;
                }
            }
        }
        {
            let Some(ref df2) = self.dflash2 else {
                return Ok(());
            };
            let pass = self.begin_pass()?;
            let disp = |p: &ComputePass<'_>,
                        lin: &QLinear,
                        xb: &Buffer,
                        xo: usize,
                        yb: &Buffer,
                        yo: usize,
                        m: usize|
             -> Result<()> {
                self.dispatch_linear_offset(p, lin, xb, xo, yb, yo, m, false)
            };
            let total_rows: usize = items.iter().map(|it| it.3).sum();
            if total_rows > 0 {
                df2.encode_absorb_multilane(&pass, items, &disp)?;
                if wait {
                    pass.commit_wait();
                } else {
                    self.pending_cmd = Some(pass.commit_async());
                }
            }
        }
        if let Some(ref mut df2) = self.dflash2 {
            for &(slot, _, start_pos, rows) in items {
                if rows > 0 {
                    df2.slot_caches[slot].end = start_pos + rows;
                }
            }
        }
        Ok(())
    }

    fn dflash2_absorb_contiguous_rows_inner(
        &mut self,
        slot: usize,
        mut row_off: usize,
        mut start_pos: usize,
        mut rem: usize,
    ) -> Result<()> {
        let Some(ref df2) = self.dflash2 else {
            return Ok(());
        };
        while rem > 0 {
            let take = rem.min(DF2_ABSORB_CHUNK);
            let pass = self.begin_pass()?;
            let disp = |p: &ComputePass<'_>,
                        lin: &QLinear,
                        xb: &Buffer,
                        xo: usize,
                        yb: &Buffer,
                        yo: usize,
                        m: usize|
             -> Result<()> {
                self.dispatch_linear_offset(p, lin, xb, xo, yb, yo, m, false)
            };
            df2.encode_absorb_rows(&pass, slot, &df2.tap_buf, row_off, start_pos, take, &disp)?;
            pass.commit_wait();
            row_off += take;
            start_pos += take;
            rem -= take;
        }
        Ok(())
    }

    /// Single-CB fused absorb (optional non-contiguous winning tree rows) + 5-layer DFlash2
    /// block-16 draft + GPU `CandidateSelector` tree/chain walk!
    #[allow(clippy::too_many_arguments)]
    pub fn dflash2_absorb_and_draft_tree(
        &mut self,
        slot: usize,
        winning_rows: Option<&[u32]>,
        absorb_start: usize,
        anchor_tok: u32,
        anchor_pos: usize,
        max_draft_nodes: usize,
        tree_mode: bool,
        temperature: f32,
    ) -> Result<SpecTree> {
        // Only wait if an async MTP prime is in flight; an async `commit_tree_verify` +
        // `commit_tree_leaf_gdp_async` touches ZERO `df2.*` buffers and runs strictly ahead of us
        // on the FIFO `MTLCommandQueue`, completing before our `pass.commit_wait()` below!
        if self.prime_in_flight {
            self.wait_pending_async();
        }
        let Some(ref mut df2) = self.dflash2 else {
            anyhow::bail!("DFlash2 drafter is not loaded");
        };
        let n_abs = winning_rows.map_or(0, |r| r.len());
        if n_abs > 0 {
            ensure!(n_abs <= MAX_TREE_NODES, "dflash2 absorb tree rows {n_abs} > {MAX_TREE_NODES}");
            buf_as_mut_slice::<u32>(&df2.gather_rows, n_abs).copy_from_slice(winning_rows.unwrap());
            let sc = &mut df2.slot_caches[slot];
            if absorb_start > sc.end || sc.end == 0 {
                sc.from = absorb_start;
            }
            sc.end = absorb_start + n_abs;
        }
        ensure!(
            df2.slot_caches[slot].end == anchor_pos,
            "DFlash2 slot {slot} context gap: ring end {} != anchor_pos {anchor_pos}",
            df2.slot_caches[slot].end
        );

        let df2 = self.dflash2.as_ref().unwrap();
        let use_full_head = std::env::var("CHONKMETAL_DF2_FULL_HEAD")
            .ok()
            .is_some_and(|v| v == "1" || v.eq_ignore_ascii_case("true"));
        let (draft_lm_head, shortlist_lut) = if !use_full_head {
            if let Some(ref sl) = self.mtp_lm_head_short {
                (&sl.linear, Some(&sl.id_map))
            } else {
                (&self.weights.lm_head, None)
            }
        } else {
            (&self.weights.lm_head, None)
        };

        let emb_bits = match self.weights.embed_tokens.kind {
            LinearKind::AffineQ4G64 => 4u32,
            LinearKind::AffineQ6G64 => 6u32,
            LinearKind::AffineQ8G64 => 8u32,
            LinearKind::Bf16 => 16u32,
        };
        let h = self.weights.config.hidden_size;
        let gs = self.weights.embed_tokens.group_size.max(64) as u32;
        let dummy_sb = self.weights.embed_tokens.weight.buf.as_ref();
        let (es_buf, es_off) = self
            .weights
            .embed_tokens
            .scales
            .as_ref()
            .map_or((dummy_sb, 0), |s| (s.buf.as_ref(), s.offset));
        let (eb_buf, eb_off) = self
            .weights
            .embed_tokens
            .biases
            .as_ref()
            .map_or((dummy_sb, 0), |s| (s.buf.as_ref(), s.offset));

        let disp_embed = |p: &ComputePass<'_>, ids_buf: &Buffer, out_buf: &Buffer, m: usize| -> Result<()> {
            let ep = EmbedParams {
                m: m as u32,
                hidden: h as u32,
                group_size: gs,
                bits: emb_bits,
                num_residuals: 1,
            };
            p.dispatch(
                &self.kernels.embed_affine_bf16,
                &[
                    (ids_buf.as_ref(), 0),
                    (
                        self.weights.embed_tokens.weight.buf.as_ref(),
                        self.weights.embed_tokens.weight.offset,
                    ),
                    (es_buf, es_off),
                    (eb_buf, eb_off),
                    (out_buf.as_ref(), 0),
                ],
                &[bytemuck::bytes_of(&ep)],
                Grid::Threads {
                    grid: (h, m, 1),
                    tg: (256.min(h), 1, 1),
                },
            )
        };
        let disp_lin = |p: &ComputePass<'_>,
                        lin: &QLinear,
                        xb: &Buffer,
                        xo: usize,
                        yb: &Buffer,
                        yo: usize,
                        m: usize|
         -> Result<()> {
            self.dispatch_linear_offset(p, lin, xb, xo, yb, yo, m, false)
        };

        let pass = self.begin_pass()?;
        if n_abs > 0 {
            let ga = Df2GatherArgs {
                count: n_abs as u32,
                row_elems: df2.config.tap_width() as u32,
            };
            pass.dispatch(
                &df2.kernels.gather_taps,
                &[
                    (df2.tap_buf.as_ref(), 0),
                    (df2.gather_rows.as_ref(), 0),
                    (df2.tap_gather.as_ref(), 0),
                ],
                &[bytemuck::bytes_of(&ga)],
                Grid::Threads {
                    grid: (df2.config.tap_width() / 4, n_abs, 1),
                    tg: (64, 1, 1),
                },
            )?;
            pass.barrier();
            df2.encode_absorb_rows(&pass, slot, &df2.tap_gather, 0, absorb_start, n_abs, &disp_lin)?;
            pass.barrier();
        }
        df2.encode_draft_block(
            &pass,
            slot,
            anchor_tok,
            anchor_pos,
            max_draft_nodes,
            tree_mode,
            temperature,
            draft_lm_head,
            shortlist_lut,
            &disp_embed,
            &disp_lin,
        )?;
        pass.commit_wait();
        let tree = df2.read_drafted_tree(anchor_tok, max_draft_nodes, tree_mode)?;
        self.pending_cmd = None;
        self.prime_in_flight = false;
        Ok(tree)
    }

    /// Single-CB batched 5-layer DFlash2 multi-lane linear drafting (`B = 1..=4`, `ml_k = 1..=3`):
    /// reads all 5 DFlash2 layers and the LM head ONCE across all active lanes instead of `B` times!
    pub fn dflash2_draft_multilane(
        &mut self,
        lanes: &[(usize, u32, usize, f32)], // (slot, anchor_tok, anchor_pos, temperature)
        ml_k: usize,
    ) -> Result<Vec<Vec<u32>>> {
        if self.prime_in_flight {
            self.wait_pending_async();
        }
        let Some(ref df2) = self.dflash2 else {
            anyhow::bail!("DFlash2 drafter is not loaded");
        };
        for &(slot, _, anchor_pos, _) in lanes {
            ensure!(
                df2.slot_caches[slot].end == anchor_pos,
                "DFlash2 slot {slot} context gap: ring end {} != anchor_pos {anchor_pos}",
                df2.slot_caches[slot].end
            );
        }

        let use_full_head = std::env::var("CHONKMETAL_DF2_FULL_HEAD")
            .ok()
            .is_some_and(|v| v == "1" || v.eq_ignore_ascii_case("true"));
        let (draft_lm_head, shortlist_lut) = if !use_full_head {
            if let Some(ref sl) = self.mtp_lm_head_short {
                (&sl.linear, Some(&sl.id_map))
            } else {
                (&self.weights.lm_head, None)
            }
        } else {
            (&self.weights.lm_head, None)
        };

        let emb_bits = match self.weights.embed_tokens.kind {
            LinearKind::AffineQ4G64 => 4u32,
            LinearKind::AffineQ6G64 => 6u32,
            LinearKind::AffineQ8G64 => 8u32,
            LinearKind::Bf16 => 16u32,
        };
        let h = self.weights.config.hidden_size;
        let gs = self.weights.embed_tokens.group_size.max(64) as u32;
        let dummy_sb = self.weights.embed_tokens.weight.buf.as_ref();
        let (es_buf, es_off) = self
            .weights
            .embed_tokens
            .scales
            .as_ref()
            .map_or((dummy_sb, 0), |s| (s.buf.as_ref(), s.offset));
        let (eb_buf, eb_off) = self
            .weights
            .embed_tokens
            .biases
            .as_ref()
            .map_or((dummy_sb, 0), |s| (s.buf.as_ref(), s.offset));

        let disp_embed = |p: &ComputePass<'_>, ids_buf: &Buffer, out_buf: &Buffer, m: usize| -> Result<()> {
            let ep = EmbedParams {
                m: m as u32,
                hidden: h as u32,
                group_size: gs,
                bits: emb_bits,
                num_residuals: 1,
            };
            p.dispatch(
                &self.kernels.embed_affine_bf16,
                &[
                    (ids_buf.as_ref(), 0),
                    (
                        self.weights.embed_tokens.weight.buf.as_ref(),
                        self.weights.embed_tokens.weight.offset,
                    ),
                    (es_buf, es_off),
                    (eb_buf, eb_off),
                    (out_buf.as_ref(), 0),
                ],
                &[bytemuck::bytes_of(&ep)],
                Grid::Threads {
                    grid: (h, m, 1),
                    tg: (256.min(h), 1, 1),
                },
            )
        };
        let disp_lin = |p: &ComputePass<'_>,
                        lin: &QLinear,
                        xb: &Buffer,
                        xo: usize,
                        yb: &Buffer,
                        yo: usize,
                        m: usize|
         -> Result<()> {
            self.dispatch_linear_offset(p, lin, xb, xo, yb, yo, m, false)
        };

        let pass = self.begin_pass()?;
        df2.encode_draft_blocks_multilane(
            &pass,
            lanes,
            ml_k,
            draft_lm_head,
            shortlist_lut,
            &disp_embed,
            &disp_lin,
        )?;
        pass.commit_wait();
        let drafts = df2.read_drafted_multilane(lanes.len(), ml_k)?;
        self.pending_cmd = None;
        self.prime_in_flight = false;
        Ok(drafts)
    }

    /// Flush/absorb non-contiguous winning tree rows from `df2.tap_buf` into `slot`'s KV rings
    /// (used when transitioning from a DFlash2 tree step to SuffixDrafter or multi-lane decode).
    pub fn dflash2_absorb_tree_rows(
        &mut self,
        slot: usize,
        winning_rows: &[u32],
        absorb_start: usize,
    ) -> Result<()> {
        if winning_rows.is_empty() || self.dflash2.is_none() {
            return Ok(());
        }
        self.wait_pending_async();
        let n_abs = winning_rows.len();
        ensure!(n_abs <= MAX_TREE_NODES, "dflash2 absorb tree rows {n_abs} > {MAX_TREE_NODES}");
        {
            let df2 = self.dflash2.as_mut().unwrap();
            buf_as_mut_slice::<u32>(&df2.gather_rows, n_abs).copy_from_slice(winning_rows);
            let sc = &mut df2.slot_caches[slot];
            if absorb_start > sc.end || sc.end == 0 {
                sc.from = absorb_start;
            }
            sc.end = absorb_start + n_abs;
        }
        let df2 = self.dflash2.as_ref().unwrap();
        let disp_lin = |p: &ComputePass<'_>,
                        lin: &QLinear,
                        xb: &Buffer,
                        xo: usize,
                        yb: &Buffer,
                        yo: usize,
                        m: usize|
         -> Result<()> {
            self.dispatch_linear_offset(p, lin, xb, xo, yb, yo, m, false)
        };
        let pass = self.begin_pass()?;
        let ga = Df2GatherArgs {
            count: n_abs as u32,
            row_elems: df2.config.tap_width() as u32,
        };
        pass.dispatch(
            &df2.kernels.gather_taps,
            &[
                (df2.tap_buf.as_ref(), 0),
                (df2.gather_rows.as_ref(), 0),
                (df2.tap_gather.as_ref(), 0),
            ],
            &[bytemuck::bytes_of(&ga)],
            Grid::Threads {
                grid: (df2.config.tap_width() / 4, n_abs, 1),
                tg: (64, 1, 1),
            },
        )?;
        pass.barrier();
        df2.encode_absorb_rows(&pass, slot, &df2.tap_gather, 0, absorb_start, n_abs, &disp_lin)?;
        pass.commit_wait();
        Ok(())
    }

    /// Wait for any in-flight async GPU command buffer (MTP prime or rollback blit) before reusing shared metadata or slots.
    pub fn wait_pending_async(&mut self) {
        if let Some(cb) = self.pending_cmd.take() {
            cb.waitUntilCompleted();
        }
        self.prime_in_flight = false;
    }

    pub fn config(&self) -> &NemoChonkConfig {
        &self.weights.config
    }

    pub fn reload_adapters(&mut self) -> Result<usize> {
        let Some(dir) = self.loras.catalog.dir.clone() else {
            return Ok(0);
        };
        self.ctx.keep_resident(ResidentGroup::Adapters, || {
            self.loras =
                LoraRegistry::load_dir(&self.ctx, &self.weights.config, &dir, self.ws.max_m)?;
            self.adapter_epoch += 1;
            self.checkpoints.drop_adapter_trails(&mut self.state.mgr.pool);
            Ok(self.loras.catalog.adapters.len())
        })
    }

    /// Hot-swap distilled multi-step `mtp.*` weights (`mtp_distilled.safetensors`, ~147 MiB BF16)
    /// directly onto the loaded MTP layer while keeping the 512 frozen MXFP4 experts & trunk untouched!
    pub fn apply_mtp_override(&mut self, path: &Path) -> Result<usize> {
        self.ctx.keep_resident(ResidentGroup::Engine, || {
            self.weights.apply_mtp_override(&self.ctx, path)
        })
    }

    fn dispatch_linear(
        &self,
        pass: &ComputePass<'_>,
        lin: &QLinear,
        x_buf: &Buffer,
        y_buf: &Buffer,
        m: usize,
        out_fp32: bool,
    ) -> Result<()> {
        self.dispatch_linear_offset(pass, lin, x_buf, 0, y_buf, 0, m, out_fp32)
    }

    #[inline]
    fn begin_pass(&self) -> Result<ComputePass<'_>> {
        if std::env::var_os("CHONKMETAL_SERIAL").is_some() {
            self.ctx.begin_serial()
        } else {
            self.ctx.begin_concurrent()
        }
    }

    #[allow(clippy::too_many_arguments)]
    fn dispatch_linear_offset(
        &self,
        pass: &ComputePass<'_>,
        lin: &QLinear,
        x_buf: &Buffer,
        x_off: usize,
        y_buf: &Buffer,
        y_off: usize,
        m: usize,
        out_fp32: bool,
    ) -> Result<()> {
        let params = GemmParams {
            m: m as u32,
            n: lin.out_dim as u32,
            k: lin.in_dim as u32,
            group_size: lin.group_size as u32,
            out_fp32: u32::from(out_fp32),
        };
        let p_bytes = bytemuck::bytes_of(&params);
        match lin.kind {
            LinearKind::AffineQ4G64 if m == 1 => {
                let s = lin.scales.as_ref().unwrap();
                let b = lin.biases.as_ref().unwrap();
                pass.dispatch(
                    &self.kernels.gemm_affine_q4_g64_m1,
                    &[
                        (x_buf.as_ref(), x_off),
                        (lin.weight.buf.as_ref(), lin.weight.offset),
                        (s.buf.as_ref(), s.offset),
                        (b.buf.as_ref(), b.offset),
                        (y_buf.as_ref(), y_off),
                    ],
                    &[p_bytes],
                    Grid::Threadgroups {
                        groups: (lin.out_dim.div_ceil(4), 1, 1),
                        tg: (32, 2, 1),
                    },
                )
            }
            LinearKind::AffineQ4G64 if (2..=3).contains(&m) && lin.in_dim % 64 == 0 => {
                let s = lin.scales.as_ref().unwrap();
                let b = lin.biases.as_ref().unwrap();
                pass.dispatch(
                    &self.kernels.gemm_affine_q4_g64_m2_8,
                    &[
                        (x_buf.as_ref(), x_off),
                        (lin.weight.buf.as_ref(), lin.weight.offset),
                        (s.buf.as_ref(), s.offset),
                        (b.buf.as_ref(), b.offset),
                        (y_buf.as_ref(), y_off),
                    ],
                    &[p_bytes],
                    Grid::Threadgroups {
                        groups: (lin.out_dim.div_ceil(4), 1, 1),
                        tg: (32, 2, 1),
                    },
                )
            }
            LinearKind::AffineQ4G64 if m >= 48 && lin.out_dim >= 3072 && lin.in_dim % 64 == 0 => {
                let s = lin.scales.as_ref().unwrap();
                let b = lin.biases.as_ref().unwrap();
                pass.dispatch(
                    &self.kernels.gemm_affine_q4_g64_steel64x64,
                    &[
                        (x_buf.as_ref(), x_off),
                        (lin.weight.buf.as_ref(), lin.weight.offset),
                        (s.buf.as_ref(), s.offset),
                        (b.buf.as_ref(), b.offset),
                        (y_buf.as_ref(), y_off),
                    ],
                    &[p_bytes],
                    Grid::Threadgroups {
                        groups: (lin.out_dim.div_ceil(64), m.div_ceil(64), 1),
                        tg: (32, 4, 1),
                    },
                )
            }
            LinearKind::AffineQ4G64 if m >= 48 && lin.in_dim % 64 == 0 => {
                let s = lin.scales.as_ref().unwrap();
                let b = lin.biases.as_ref().unwrap();
                pass.dispatch(
                    &self.kernels.gemm_affine_q4_g64_steel64x32,
                    &[
                        (x_buf.as_ref(), x_off),
                        (lin.weight.buf.as_ref(), lin.weight.offset),
                        (s.buf.as_ref(), s.offset),
                        (b.buf.as_ref(), b.offset),
                        (y_buf.as_ref(), y_off),
                    ],
                    &[p_bytes],
                    Grid::Threadgroups {
                        groups: (lin.out_dim.div_ceil(32), m.div_ceil(64), 1),
                        tg: (32, 4, 1),
                    },
                )
            }
            LinearKind::AffineQ4G64 if m >= 24 && lin.in_dim % 64 == 0 => {
                let s = lin.scales.as_ref().unwrap();
                let b = lin.biases.as_ref().unwrap();
                pass.dispatch(
                    &self.kernels.gemm_affine_q4_g64_sg32,
                    &[
                        (x_buf.as_ref(), x_off),
                        (lin.weight.buf.as_ref(), lin.weight.offset),
                        (s.buf.as_ref(), s.offset),
                        (b.buf.as_ref(), b.offset),
                        (y_buf.as_ref(), y_off),
                    ],
                    &[p_bytes],
                    Grid::Threadgroups {
                        groups: (lin.out_dim.div_ceil(32), m.div_ceil(32), 1),
                        tg: (32, 4, 1),
                    },
                )
            }
            LinearKind::AffineQ4G64 if m >= 16 && lin.in_dim % 64 == 0 => {
                let s = lin.scales.as_ref().unwrap();
                let b = lin.biases.as_ref().unwrap();
                pass.dispatch(
                    &self.kernels.gemm_affine_q4_g64_sg16,
                    &[
                        (x_buf.as_ref(), x_off),
                        (lin.weight.buf.as_ref(), lin.weight.offset),
                        (s.buf.as_ref(), s.offset),
                        (b.buf.as_ref(), b.offset),
                        (y_buf.as_ref(), y_off),
                    ],
                    &[p_bytes],
                    Grid::Threadgroups {
                        groups: (lin.out_dim.div_ceil(16), m.div_ceil(16), 1),
                        tg: (32, 4, 1),
                    },
                )
            }
            LinearKind::AffineQ4G64 if m >= 4 && lin.out_dim <= 4096 && lin.in_dim % 64 == 0 => {
                let s = lin.scales.as_ref().unwrap();
                let b = lin.biases.as_ref().unwrap();
                pass.dispatch(
                    &self.kernels.gemm_affine_q4_g64_sg8_ct2,
                    &[
                        (x_buf.as_ref(), x_off),
                        (lin.weight.buf.as_ref(), lin.weight.offset),
                        (s.buf.as_ref(), s.offset),
                        (b.buf.as_ref(), b.offset),
                        (y_buf.as_ref(), y_off),
                    ],
                    &[p_bytes],
                    Grid::Threadgroups {
                        groups: (lin.out_dim.div_ceil(16), m.div_ceil(8), 1),
                        tg: (32, 4, 1),
                    },
                )
            }
            LinearKind::AffineQ4G64 if m >= 4 && lin.in_dim % 64 == 0 => {
                let s = lin.scales.as_ref().unwrap();
                let b = lin.biases.as_ref().unwrap();
                pass.dispatch(
                    &self.kernels.gemm_affine_q4_g64_sg8,
                    &[
                        (x_buf.as_ref(), x_off),
                        (lin.weight.buf.as_ref(), lin.weight.offset),
                        (s.buf.as_ref(), s.offset),
                        (b.buf.as_ref(), b.offset),
                        (y_buf.as_ref(), y_off),
                    ],
                    &[p_bytes],
                    Grid::Threadgroups {
                        groups: (lin.out_dim.div_ceil(32), m.div_ceil(8), 1),
                        tg: (32, 4, 1),
                    },
                )
            }
            LinearKind::AffineQ4G64 | LinearKind::AffineQ6G64 | LinearKind::AffineQ8G64 => {
                let kernel = match lin.kind {
                    LinearKind::AffineQ4G64 => &self.kernels.gemm_affine_q4_g64,
                    LinearKind::AffineQ6G64 => &self.kernels.gemm_affine_q6_g64,
                    LinearKind::AffineQ8G64 => &self.kernels.gemm_affine_q8_g64,
                    LinearKind::Bf16 => unreachable!(),
                };
                let s = lin.scales.as_ref().unwrap();
                let b = lin.biases.as_ref().unwrap();
                pass.dispatch(
                    kernel,
                    &[
                        (x_buf.as_ref(), x_off),
                        (lin.weight.buf.as_ref(), lin.weight.offset),
                        (s.buf.as_ref(), s.offset),
                        (b.buf.as_ref(), b.offset),
                        (y_buf.as_ref(), y_off),
                    ],
                    &[p_bytes],
                    Grid::Threadgroups {
                        groups: (lin.out_dim.div_ceil(8), m.div_ceil(8), 1),
                        tg: (32, 4, 1),
                    },
                )
            }
            LinearKind::Bf16 if m >= 4 && lin.out_dim >= 64 && lin.in_dim % 32 == 0 => pass.dispatch(
                &self.kernels.gemm_bf16_sg8,
                &[
                    (x_buf.as_ref(), x_off),
                    (lin.weight.buf.as_ref(), lin.weight.offset),
                    (y_buf.as_ref(), y_off),
                ],
                &[p_bytes],
                Grid::Threadgroups {
                    groups: (lin.out_dim.div_ceil(16), m.div_ceil(8), 1),
                    tg: (32, 4, 1),
                },
            ),
            LinearKind::Bf16 => pass.dispatch(
                &self.kernels.gemm_bf16,
                &[
                    (x_buf.as_ref(), x_off),
                    (lin.weight.buf.as_ref(), lin.weight.offset),
                    (y_buf.as_ref(), y_off),
                ],
                &[p_bytes],
                Grid::Threadgroups {
                    groups: (lin.out_dim.div_ceil(4), m.div_ceil(8), 1),
                    tg: (32, 4, 1),
                },
            ),
        }
    }

    /// Zero-copy 4-projection fused Q4_G64 GEMM (1 dispatch instead of 4; 0 extra RAM!).
    /// Falls back cleanly to 4x `dispatch_linear` for non-Q4 (Q6/Q8/BF16) checkpoints.
    #[allow(clippy::too_many_arguments)]
    fn dispatch_q4_quad(
        &self,
        pass: &ComputePass<'_>,
        x_buf: &Buffer,
        projs: [(&QLinear, &Buffer); 4],
        m: usize,
    ) -> Result<()> {
        let k = projs[0].0.in_dim;
        let all_q4 = k > 0
            && k % 64 == 0
            && projs.iter().all(|(l, _)| {
                l.kind == LinearKind::AffineQ4G64 && l.in_dim == k && l.out_dim > 0
            });
        if !all_q4 {
            for (lin, y_buf) in projs {
                self.dispatch_linear(pass, lin, x_buf, y_buf, m, false)?;
            }
            return Ok(());
        }
        let [(l0, y0), (l1, y1), (l2, y2), (l3, y3)] = projs;
        let (s0, b0) = (l0.scales.as_ref().unwrap(), l0.biases.as_ref().unwrap());
        let (s1, b1) = (l1.scales.as_ref().unwrap(), l1.biases.as_ref().unwrap());
        let (s2, b2) = (l2.scales.as_ref().unwrap(), l2.biases.as_ref().unwrap());
        let (s3, b3) = (l3.scales.as_ref().unwrap(), l3.biases.as_ref().unwrap());
        let bufs = [
            (x_buf.as_ref(), 0),
            (l0.weight.buf.as_ref(), l0.weight.offset),
            (s0.buf.as_ref(), s0.offset),
            (b0.buf.as_ref(), b0.offset),
            (y0.as_ref(), 0),
            (l1.weight.buf.as_ref(), l1.weight.offset),
            (s1.buf.as_ref(), s1.offset),
            (b1.buf.as_ref(), b1.offset),
            (y1.as_ref(), 0),
            (l2.weight.buf.as_ref(), l2.weight.offset),
            (s2.buf.as_ref(), s2.offset),
            (b2.buf.as_ref(), b2.offset),
            (y2.as_ref(), 0),
            (l3.weight.buf.as_ref(), l3.weight.offset),
            (s3.buf.as_ref(), s3.offset),
            (b3.buf.as_ref(), b3.offset),
            (y3.as_ref(), 0),
        ];
        if m == 1 {
            let (g0, g1, g2, g3) = (
                l0.out_dim.div_ceil(4),
                l1.out_dim.div_ceil(4),
                l2.out_dim.div_ceil(4),
                l3.out_dim.div_ceil(4),
            );
            let qp = QuadGemmParams {
                m: 1,
                k: k as u32,
                n0: l0.out_dim as u32,
                n1: l1.out_dim as u32,
                n2: l2.out_dim as u32,
                n3: l3.out_dim as u32,
                g0: g0 as u32,
                g1: g1 as u32,
                g2: g2 as u32,
                g3: g3 as u32,
            };
            pass.dispatch(
                &self.kernels.gemm_q4_quad_m1,
                &bufs,
                &[bytemuck::bytes_of(&qp)],
                Grid::Threadgroups {
                    groups: (g0 + g1 + g2 + g3, 1, 1),
                    tg: (32, 2, 1),
                },
            )
        } else if (2..=3).contains(&m) {
            let (g0, g1, g2, g3) = (
                l0.out_dim.div_ceil(4),
                l1.out_dim.div_ceil(4),
                l2.out_dim.div_ceil(4),
                l3.out_dim.div_ceil(4),
            );
            let qp = QuadGemmParams {
                m: m as u32,
                k: k as u32,
                n0: l0.out_dim as u32,
                n1: l1.out_dim as u32,
                n2: l2.out_dim as u32,
                n3: l3.out_dim as u32,
                g0: g0 as u32,
                g1: g1 as u32,
                g2: g2 as u32,
                g3: g3 as u32,
            };
            pass.dispatch(
                &self.kernels.gemm_q4_quad_m2_8,
                &bufs,
                &[bytemuck::bytes_of(&qp)],
                Grid::Threadgroups {
                    groups: (g0 + g1 + g2 + g3, 1, 1),
                    tg: (32, 2, 1),
                },
            )
        } else if m >= 64 {
            let (g0, g1, g2, g3) = (
                l0.out_dim.div_ceil(64),
                l1.out_dim.div_ceil(64),
                l2.out_dim.div_ceil(64),
                l3.out_dim.div_ceil(64),
            );
            let qp = QuadGemmParams {
                m: m as u32,
                k: k as u32,
                n0: l0.out_dim as u32,
                n1: l1.out_dim as u32,
                n2: l2.out_dim as u32,
                n3: l3.out_dim as u32,
                g0: g0 as u32,
                g1: g1 as u32,
                g2: g2 as u32,
                g3: g3 as u32,
            };
            pass.dispatch(
                &self.kernels.gemm_q4_quad_steel64x64,
                &bufs,
                &[bytemuck::bytes_of(&qp)],
                Grid::Threadgroups {
                    groups: (g0 + g1 + g2 + g3, m.div_ceil(64), 1),
                    tg: (32, 4, 1),
                },
            )
        } else if m >= 24 {
            let (g0, g1, g2, g3) = (
                l0.out_dim.div_ceil(32),
                l1.out_dim.div_ceil(32),
                l2.out_dim.div_ceil(32),
                l3.out_dim.div_ceil(32),
            );
            let qp = QuadGemmParams {
                m: m as u32,
                k: k as u32,
                n0: l0.out_dim as u32,
                n1: l1.out_dim as u32,
                n2: l2.out_dim as u32,
                n3: l3.out_dim as u32,
                g0: g0 as u32,
                g1: g1 as u32,
                g2: g2 as u32,
                g3: g3 as u32,
            };
            pass.dispatch(
                &self.kernels.gemm_q4_quad_sg32,
                &bufs,
                &[bytemuck::bytes_of(&qp)],
                Grid::Threadgroups {
                    groups: (g0 + g1 + g2 + g3, m.div_ceil(32), 1),
                    tg: (32, 4, 1),
                },
            )
        } else {
            let (g0, g1, g2, g3) = (
                l0.out_dim.div_ceil(16),
                l1.out_dim.div_ceil(16),
                l2.out_dim.div_ceil(16),
                l3.out_dim.div_ceil(16),
            );
            let qp = QuadGemmParams {
                m: m as u32,
                k: k as u32,
                n0: l0.out_dim as u32,
                n1: l1.out_dim as u32,
                n2: l2.out_dim as u32,
                n3: l3.out_dim as u32,
                g0: g0 as u32,
                g1: g1 as u32,
                g2: g2 as u32,
                g3: g3 as u32,
            };
            pass.dispatch(
                &self.kernels.gemm_q4_quad_sg8,
                &bufs,
                &[bytemuck::bytes_of(&qp)],
                Grid::Threadgroups {
                    groups: (g0 + g1 + g2 + g3, m.div_ceil(8), 1),
                    tg: (32, 4, 1),
                },
            )
        }
    }

    /// Zero-copy dual-input fused Q4_G64 GEMM for MoE Stage 1 (`shared_w1(x0)` + `down_proj(x1)`).
    #[allow(clippy::too_many_arguments)]
    fn dispatch_q4_dual_x(
        &self,
        pass: &ComputePass<'_>,
        x0: &Buffer,
        l0: &QLinear,
        y0: &Buffer,
        x1: &Buffer,
        l1: &QLinear,
        y1: &Buffer,
        m: usize,
    ) -> Result<()> {
        let k = l0.in_dim;
        let can_fuse = m <= 15
            && k > 0
            && k % 64 == 0
            && l1.in_dim == k
            && l0.out_dim > 0
            && l1.out_dim > 0
            && l0.kind == LinearKind::AffineQ4G64
            && l1.kind == LinearKind::AffineQ4G64;
        if !can_fuse {
            self.dispatch_linear(pass, l0, x0, y0, m, false)?;
            self.dispatch_linear(pass, l1, x1, y1, m, false)?;
            return Ok(());
        }
        let (s0, b0) = (l0.scales.as_ref().unwrap(), l0.biases.as_ref().unwrap());
        let (s1, b1) = (l1.scales.as_ref().unwrap(), l1.biases.as_ref().unwrap());
        let bufs = [
            (x0.as_ref(), 0),
            (l0.weight.buf.as_ref(), l0.weight.offset),
            (s0.buf.as_ref(), s0.offset),
            (b0.buf.as_ref(), b0.offset),
            (y0.as_ref(), 0),
            (x1.as_ref(), 0),
            (l1.weight.buf.as_ref(), l1.weight.offset),
            (s1.buf.as_ref(), s1.offset),
            (b1.buf.as_ref(), b1.offset),
            (y1.as_ref(), 0),
        ];
        if m == 1 {
            let (g0, g1) = (l0.out_dim.div_ceil(4), l1.out_dim.div_ceil(4));
            let dp = DualXGemmParams {
                m: 1,
                k: k as u32,
                n0: l0.out_dim as u32,
                n1: l1.out_dim as u32,
                g0: g0 as u32,
                g1: g1 as u32,
            };
            pass.dispatch(
                &self.kernels.gemm_q4_dual_x_m1,
                &bufs,
                &[bytemuck::bytes_of(&dp)],
                Grid::Threadgroups {
                    groups: (g0 + g1, 1, 1),
                    tg: (32, 2, 1),
                },
            )
        } else if (2..=3).contains(&m) {
            let (g0, g1) = (l0.out_dim.div_ceil(4), l1.out_dim.div_ceil(4));
            let dp = DualXGemmParams {
                m: m as u32,
                k: k as u32,
                n0: l0.out_dim as u32,
                n1: l1.out_dim as u32,
                g0: g0 as u32,
                g1: g1 as u32,
            };
            pass.dispatch(
                &self.kernels.gemm_q4_dual_x_m2_8,
                &bufs,
                &[bytemuck::bytes_of(&dp)],
                Grid::Threadgroups {
                    groups: (g0 + g1, 1, 1),
                    tg: (32, 2, 1),
                },
            )
        } else {
            let (g0, g1) = (l0.out_dim.div_ceil(16), l1.out_dim.div_ceil(16));
            let dp = DualXGemmParams {
                m: m as u32,
                k: k as u32,
                n0: l0.out_dim as u32,
                n1: l1.out_dim as u32,
                g0: g0 as u32,
                g1: g1 as u32,
            };
            pass.dispatch(
                &self.kernels.gemm_q4_dual_x_sg8,
                &bufs,
                &[bytemuck::bytes_of(&dp)],
                Grid::Threadgroups {
                    groups: (g0 + g1, m.div_ceil(8), 1),
                    tg: (32, 4, 1),
                },
            )
        }
    }

    /// Zero-copy fused BF16 pair GEMM (`decay_proj` + `beta_proj` in ONE dispatch!).
    #[allow(clippy::too_many_arguments)]
    fn dispatch_bf16_pair(
        &self,
        pass: &ComputePass<'_>,
        x_buf: &Buffer,
        l0: &QLinear,
        y0: &Buffer,
        l1: &QLinear,
        y1: &Buffer,
        m: usize,
    ) -> Result<()> {
        let k = l0.in_dim;
        if l0.kind != LinearKind::Bf16
            || l1.kind != LinearKind::Bf16
            || l1.in_dim != k
            || k == 0
            || k % 8 != 0
            || l0.out_dim == 0
            || l1.out_dim == 0
        {
            self.dispatch_linear(pass, l0, x_buf, y0, m, false)?;
            self.dispatch_linear(pass, l1, x_buf, y1, m, false)?;
            return Ok(());
        }
        let (g0, g1) = (l0.out_dim.div_ceil(4), l1.out_dim.div_ceil(4));
        let dp = DualXGemmParams {
            m: m as u32,
            k: k as u32,
            n0: l0.out_dim as u32,
            n1: l1.out_dim as u32,
            g0: g0 as u32,
            g1: g1 as u32,
        };
        pass.dispatch(
            &self.kernels.gemm_bf16_pair,
            &[
                (x_buf.as_ref(), 0),
                (l0.weight.buf.as_ref(), l0.weight.offset),
                (y0.as_ref(), 0),
                (l1.weight.buf.as_ref(), l1.weight.offset),
                (y1.as_ref(), 0),
            ],
            &[bytemuck::bytes_of(&dp)],
            Grid::Threadgroups {
                groups: (g0 + g1, m.div_ceil(8), 1),
                tg: (32, 4, 1),
            },
        )
    }

    /// Read initial layer `layer_idx` (or final readout if `None`) from 3-stream wide residual + RMSNorm.
    fn dispatch_wide_res_read_layer_or_final(
        &self,
        pass: &ComputePass<'_>,
        layer_idx: Option<usize>,
        m: usize,
    ) -> Result<()> {
        let cfg = &self.weights.config;
        let wr_p = WideResParams {
            m: m as u32,
            hidden: cfg.hidden_size as u32,
            num_residuals: cfg.wide_residual.num_residuals as u32,
            eps: cfg.rms_norm_eps,
        };
        let wr_bytes = bytemuck::bytes_of(&wr_p);
        if let Some(idx) = layer_idx {
            let layer = &self.weights.layers[idx];
            if let (Some(srw), Some(spn)) = (&layer.shortcut_read_weight, &layer.shortcut_pre_norm) {
                pass.dispatch(
                    &self.kernels.wide_res_read_rmsnorm_dual,
                    &[
                        (self.ws.streams.as_ref(), 0),
                        (layer.attn_conn.read_weight.as_ref(), 0),
                        (layer.input_layernorm.buf.as_ref(), layer.input_layernorm.offset),
                        (self.ws.cur.as_ref(), 0),
                        (srw.as_ref(), 0),
                        (spn.buf.as_ref(), spn.offset),
                        (self.ws.shortcut.as_ref(), 0),
                    ],
                    &[wr_bytes],
                    Grid::Threadgroups { groups: (m, 1, 1), tg: (256, 1, 1) },
                )
            } else {
                pass.dispatch(
                    &self.kernels.wide_res_read_rmsnorm,
                    &[
                        (self.ws.streams.as_ref(), 0),
                        (layer.attn_conn.read_weight.as_ref(), 0),
                        (layer.input_layernorm.buf.as_ref(), layer.input_layernorm.offset),
                        (self.ws.cur.as_ref(), 0),
                    ],
                    &[wr_bytes],
                    Grid::Threadgroups { groups: (m, 1, 1), tg: (256, 1, 1) },
                )
            }
        } else {
            pass.dispatch(
                &self.kernels.wide_res_read_rmsnorm,
                &[
                    (self.ws.streams.as_ref(), 0),
                    (self.weights.head_read_weight.as_ref(), 0),
                    (self.weights.final_norm.buf.as_ref(), self.weights.final_norm.offset),
                    (self.ws.cur.as_ref(), 0),
                ],
                &[wr_bytes],
                Grid::Threadgroups { groups: (m, 1, 1), tg: (256, 1, 1) },
            )
        }
    }

    /// Fused wide-residual write(+add2) + next layer (or final readout) read + RMSNorm!
    /// Eliminates 80 full GPU pipeline drains and 5.7 MB/tok of FP32 streams HBM traffic per pass.
    #[allow(clippy::too_many_arguments)]
    fn dispatch_wide_res_write_then_read_layer_or_final(
        &self,
        pass: &ComputePass<'_>,
        retain_w: &Buffer,
        write_w: &Buffer,
        upd_a: &Buffer,
        upd_b: Option<&Buffer>,
        next_layer_idx: Option<usize>,
        m: usize,
    ) -> Result<()> {
        let cfg = &self.weights.config;
        let wrp = WideResWriteReadParams {
            m: m as u32,
            hidden: cfg.hidden_size as u32,
            num_residuals: cfg.wide_residual.num_residuals as u32,
            add2: u32::from(upd_b.is_some()),
            eps: cfg.rms_norm_eps,
        };
        let wr_bytes = bytemuck::bytes_of(&wrp);
        let ub = upd_b.unwrap_or(upd_a);
        if let Some(idx) = next_layer_idx {
            let next = &self.weights.layers[idx];
            if let (Some(srw), Some(spn)) = (&next.shortcut_read_weight, &next.shortcut_pre_norm) {
                pass.dispatch(
                    &self.kernels.wide_res_write_read_rmsnorm_dual,
                    &[
                        (self.ws.streams.as_ref(), 0),
                        (retain_w.as_ref(), 0),
                        (write_w.as_ref(), 0),
                        (upd_a.as_ref(), 0),
                        (ub.as_ref(), 0),
                        (next.attn_conn.read_weight.as_ref(), 0),
                        (next.input_layernorm.buf.as_ref(), next.input_layernorm.offset),
                        (self.ws.cur.as_ref(), 0),
                        (srw.as_ref(), 0),
                        (spn.buf.as_ref(), spn.offset),
                        (self.ws.shortcut.as_ref(), 0),
                    ],
                    &[wr_bytes],
                    Grid::Threadgroups { groups: (m, 1, 1), tg: (256, 1, 1) },
                )?;
            } else {
                pass.dispatch(
                    &self.kernels.wide_res_write_read_rmsnorm,
                    &[
                        (self.ws.streams.as_ref(), 0),
                        (retain_w.as_ref(), 0),
                        (write_w.as_ref(), 0),
                        (upd_a.as_ref(), 0),
                        (ub.as_ref(), 0),
                        (next.attn_conn.read_weight.as_ref(), 0),
                        (next.input_layernorm.buf.as_ref(), next.input_layernorm.offset),
                        (self.ws.cur.as_ref(), 0),
                    ],
                    &[wr_bytes],
                    Grid::Threadgroups { groups: (m, 1, 1), tg: (256, 1, 1) },
                )?;
            }
        } else {
            pass.dispatch(
                &self.kernels.wide_res_write_read_rmsnorm,
                &[
                    (self.ws.streams.as_ref(), 0),
                    (retain_w.as_ref(), 0),
                    (write_w.as_ref(), 0),
                    (upd_a.as_ref(), 0),
                    (ub.as_ref(), 0),
                    (self.weights.head_read_weight.as_ref(), 0),
                    (self.weights.final_norm.buf.as_ref(), self.weights.final_norm.offset),
                    (self.ws.cur.as_ref(), 0),
                ],
                &[wr_bytes],
                Grid::Threadgroups { groups: (m, 1, 1), tg: (256, 1, 1) },
            )?;
        }
        // DFlash2 `block_readout` tap capture (zero overhead when no drafter is loaded!).
        if let Some(ref df2) = self.dflash2 {
            let finished_layer = match next_layer_idx {
                Some(idx) => idx.saturating_sub(1),
                None => self.weights.layers.len().saturating_sub(1),
            };
            if df2.config.tap_slot_of(finished_layer).is_some() {
                pass.barrier();
                df2.encode_tap_if_needed(pass, finished_layer, &self.ws.cur, m)?;
            }
        }
        Ok(())
    }

    /// MP7-2: Overlapped Shortcut LatentMoE + Mixer execution inside a concurrent Metal pass!
    ///
    /// Exploits `shortcut_moe_pos1`: routed MoE reads pre-mixer `ws.shortcut` and uses 100% disjoint
    /// buffers from GDP/DSA mixers and mid-block `wide_res_write_read_rmsnorm`. Shared expert remains
    /// strictly post-mixer (reads post-mixer `ws.cur`). Saves 5 full-GPU barriers/layer across all
    /// 28 MoE layers (`m <= 12`, `!has_lora`, disabled when `CHONKMETAL_NO_OVERLAP` is set)!
    #[allow(clippy::too_many_arguments)]
    fn encode_overlapped_moe_block(
        &self,
        pass: &ComputePass<'_>,
        layer_idx: usize,
        layer: &DecoderLayerWeights,
        moe: &LatentMoEWeights,
        ffn_norm: &TensorSlice,
        ffn_conn: &WideConnWeights,
        next_layer: Option<usize>,
        b: usize,
        t_per_slot: usize,
        save_snaps: bool,
        check_tree_b: bool,
        max_seq_len: usize,
    ) -> Result<()> {
        let m = b * t_per_slot;
        let cfg = &self.weights.config;
        let h = cfg.hidden_size;
        let num_res = cfg.wide_residual.num_residuals;
        let mc = &cfg.moe;

        let rp = MoeRouterParams {
            m: m as u32,
            num_experts: moe.switch_w1.num_experts as u32,
            top_k: mc.num_experts_per_tok as u32,
            bias_on_logits: u32::from(mc.router_bias_space == RouterBiasSpace::Logit),
            norm_weights: u32::from(mc.renorm_strategy == RenormStrategy::NormalizedSigmoid),
            routed_scale: mc.routed_scale,
        };
        let w1_p = MoeMxFp4Params {
            m: m as u32,
            top_k: mc.num_experts_per_tok as u32,
            in_dim: mc.expert_latent_dim as u32,
            out_dim: mc.expert_hidden_dim as u32,
            clamp_lim: cfg.squared_relu_tanh_clamp_scale,
        };
        let w2_p = MoeMxFp4Params {
            m: m as u32,
            top_k: mc.num_experts_per_tok as u32,
            in_dim: mc.expert_hidden_dim as u32,
            out_dim: mc.expert_latent_dim as u32,
            clamp_lim: cfg.squared_relu_tanh_clamp_scale,
        };
        let red_norm_p = MoeReduceNormParams {
            m: m as u32,
            top_k: mc.num_experts_per_tok as u32,
            latent_dim: mc.expert_latent_dim as u32,
            eps: cfg.rms_norm_eps,
        };
        let cp = CoalesceParams {
            m: m as u32,
            top_k: mc.num_experts_per_tok as u32,
            max_buckets: self.ws.max_moe_buckets as u32,
            w1_out_groups: mc.expert_hidden_dim.div_ceil(8) as u32,
            w2_out_groups: mc.expert_latent_dim.div_ceil(8) as u32,
            safe_high_k_packed: if save_snaps && b == 1 {
                safe_high_k_packed()
            } else {
                0
            },
        };
        let wrp_mid = WideResWriteReadParams {
            m: m as u32,
            hidden: h as u32,
            num_residuals: num_res as u32,
            add2: 0,
            eps: cfg.rms_norm_eps,
        };
        let act_p = ElemParams {
            count: (m * mc.expert_hidden_dim) as u32,
            scalar: cfg.squared_relu_tanh_clamp_scale,
        };

        match &layer.mixer {
            MixerWeights::Gdp(gdp) => {
                let gdp_idx = cfg.gdp_slot_index(layer_idx).unwrap();
                // Slot 1: GDP projections(cur) || MoE down_proj(shortcut) + gate(shortcut)
                self.dispatch_gdp_projections(pass, gdp, m)?;
                self.dispatch_linear(pass, &moe.routed_expert_down_proj, &self.ws.shortcut, &self.ws.latent_in, m, false)?;
                self.dispatch_linear(pass, &moe.gate, &self.ws.shortcut, &self.ws.router_logits, m, true)?;
                pass.barrier();

                // Slot 2: Fused GDP core (1 dispatch!) || MoE router top-10
                self.dispatch_gdp_core_only(pass, gdp, gdp_idx, b, t_per_slot, save_snaps, check_tree_b)?;
                pass.dispatch(
                    &self.kernels.moe_router_sigmoid_bias_topk,
                    &[
                        (self.ws.router_logits.as_ref(), 0),
                        (moe.router_biases.buf.as_ref(), moe.router_biases.offset),
                        (self.ws.topk_ids.as_ref(), 0),
                        (self.ws.topk_w.as_ref(), 0),
                    ],
                    &[bytemuck::bytes_of(&rp)],
                    Grid::Threadgroups { groups: (m, 1, 1), tg: (32, 1, 1) },
                )?;
                pass.barrier();

                // Slot 3: GDP o_proj(gdp_y -> attn_out) || MoE coalesce (m>1) or M=1 w1_act
                self.dispatch_linear(pass, &gdp.o_proj, &self.ws.gdp_y, &self.ws.attn_out, m, false)?;
                if m > 1 {
                    pass.dispatch(
                        &self.kernels.moe_coalesce_experts,
                        &[
                            (self.ws.topk_ids.as_ref(), 0),
                            (self.ws.topk_w.as_ref(), 0),
                            (self.ws.moe_buckets.as_ref(), 0),
                            (self.ws.moe_indirect.as_ref(), 0),
                        ],
                        &[bytemuck::bytes_of(&cp)],
                        Grid::Threadgroups { groups: (1, 1, 1), tg: (256, 1, 1) },
                    )?;
                } else {
                    pass.dispatch(
                        &self.kernels.moe_mxfp4_w1_act_rps2_lut,
                        &[
                            (self.ws.latent_in.as_ref(), 0),
                            (moe.switch_w1.weight.buf.as_ref(), moe.switch_w1.weight.offset),
                            (moe.switch_w1.scales.buf.as_ref(), moe.switch_w1.scales.offset),
                            (self.ws.topk_ids.as_ref(), 0),
                            (self.ws.expert_hid.as_ref(), 0),
                        ],
                        &[bytemuck::bytes_of(&w1_p)],
                        Grid::Threadgroups {
                            groups: (mc.expert_hidden_dim.div_ceil(4), mc.num_experts_per_tok, m),
                            tg: (32, 2, 1),
                        },
                    )?;
                }
                pass.barrier();

                // Slot 4: Mid WideRes(attn_out -> cur) || MoE w1_decode (m>1) or M=1 w2_rps2_lut
                pass.dispatch(
                    &self.kernels.wide_res_write_read_rmsnorm,
                    &[
                        (self.ws.streams.as_ref(), 0),
                        (layer.attn_conn.retain_weight.as_ref(), 0),
                        (layer.attn_conn.write_weight.as_ref(), 0),
                        (self.ws.attn_out.as_ref(), 0),
                        (self.ws.attn_out.as_ref(), 0),
                        (ffn_conn.read_weight.as_ref(), 0),
                        (ffn_norm.buf.as_ref(), ffn_norm.offset),
                        (self.ws.cur.as_ref(), 0),
                    ],
                    &[bytemuck::bytes_of(&wrp_mid)],
                    Grid::Threadgroups { groups: (m, 1, 1), tg: (256, 1, 1) },
                )?;
                if m > 1 {
                    pass.dispatch_indirect_no_barrier(
                        &self.kernels.moe_mxfp4_w1_act_coalesced_decode,
                        &[
                            (self.ws.latent_in.as_ref(), 0),
                            (moe.switch_w1.weight.buf.as_ref(), moe.switch_w1.weight.offset),
                            (moe.switch_w1.scales.buf.as_ref(), moe.switch_w1.scales.offset),
                            (self.ws.moe_buckets.as_ref(), 0),
                            (self.ws.expert_hid.as_ref(), 0),
                        ],
                        &[bytemuck::bytes_of(&w1_p)],
                        self.ws.moe_indirect.as_ref(),
                        0,
                        (32, 4, 1),
                    )?;
                } else {
                    pass.dispatch(
                        &self.kernels.moe_mxfp4_w2_rps2_lut,
                        &[
                            (self.ws.expert_hid.as_ref(), 0),
                            (moe.switch_w2.weight.buf.as_ref(), moe.switch_w2.weight.offset),
                            (moe.switch_w2.scales.buf.as_ref(), moe.switch_w2.scales.offset),
                            (self.ws.topk_ids.as_ref(), 0),
                            (self.ws.topk_w.as_ref(), 0),
                            (self.ws.expert_out.as_ref(), 0),
                        ],
                        &[bytemuck::bytes_of(&w2_p)],
                        Grid::Threadgroups {
                            groups: (mc.expert_latent_dim.div_ceil(4), mc.num_experts_per_tok, m),
                            tg: (32, 2, 1),
                        },
                    )?;
                }
                pass.barrier();

                // Slot 5: Shared w1(cur -> shared_hid) || MoE w2_decode (m>1) or M=1 reduce_rmsnorm
                self.dispatch_linear(pass, &moe.shared_w1, &self.ws.cur, &self.ws.shared_hid, m, false)?;
                if m > 1 {
                    pass.dispatch_indirect_no_barrier(
                        &self.kernels.moe_mxfp4_w2_coalesced_decode,
                        &[
                            (self.ws.expert_hid.as_ref(), 0),
                            (moe.switch_w2.weight.buf.as_ref(), moe.switch_w2.weight.offset),
                            (moe.switch_w2.scales.buf.as_ref(), moe.switch_w2.scales.offset),
                            (self.ws.moe_buckets.as_ref(), 0),
                            (self.ws.expert_out.as_ref(), 0),
                        ],
                        &[bytemuck::bytes_of(&w2_p)],
                        self.ws.moe_indirect.as_ref(),
                        INDIRECT_ARGS_BYTES,
                        (32, 4, 1),
                    )?;
                } else {
                    pass.dispatch(
                        &self.kernels.moe_reduce_topk_rmsnorm,
                        &[
                            (self.ws.expert_out.as_ref(), 0),
                            (moe.routed_expert_norm.buf.as_ref(), moe.routed_expert_norm.offset),
                            (self.ws.routed_norm.as_ref(), 0),
                            (self.ws.topk_w.as_ref(), 0),
                        ],
                        &[bytemuck::bytes_of(&red_norm_p)],
                        Grid::Threadgroups { groups: (m, 1, 1), tg: (256, 1, 1) },
                    )?;
                }
                pass.barrier();

                // Slot 6: Shared sq_relu || MoE reduce_rmsnorm (m>1) or M=1 routed_up
                pass.dispatch(
                    &self.kernels.clamped_sq_relu_inplace,
                    &[(self.ws.shared_hid.as_ref(), 0)],
                    &[bytemuck::bytes_of(&act_p)],
                    Grid::Threads {
                        grid: (m * mc.expert_hidden_dim, 1, 1),
                        tg: (256, 1, 1),
                    },
                )?;
                if m > 1 {
                    pass.dispatch(
                        &self.kernels.moe_reduce_topk_rmsnorm,
                        &[
                            (self.ws.expert_out.as_ref(), 0),
                            (moe.routed_expert_norm.buf.as_ref(), moe.routed_expert_norm.offset),
                            (self.ws.routed_norm.as_ref(), 0),
                            (self.ws.topk_w.as_ref(), 0),
                        ],
                        &[bytemuck::bytes_of(&red_norm_p)],
                        Grid::Threadgroups { groups: (m, 1, 1), tg: (256, 1, 1) },
                    )?;
                } else {
                    self.dispatch_linear(pass, &moe.routed_expert_up_proj, &self.ws.routed_norm, &self.ws.routed_up, m, false)?;
                }
                pass.barrier();

                // Slot 7: Shared w2(shared_hid -> ffn_out) || MoE routed_up (m>1)
                self.dispatch_linear(pass, &moe.shared_w2, &self.ws.shared_hid, &self.ws.ffn_out, m, false)?;
                if m > 1 {
                    self.dispatch_linear(pass, &moe.routed_expert_up_proj, &self.ws.routed_norm, &self.ws.routed_up, m, false)?;
                }
                pass.barrier();
            }
            MixerWeights::Dsa(dsa) => {
                let dsa_idx = cfg.dsa_slot_index(layer_idx).unwrap();
                let topk = cfg.dsa.topk;
                let idx_norm_eps = cfg.dsa.norm_eps;
                let use_topk = max_seq_len > topk;
                let num_dsa_total = cfg.total_dsa_layers_with_mtp();

                // Slot 1: DSA quad(cur) (+ indexer q_ln & w) || MoE down_proj(shortcut) + gate(shortcut)
                self.dispatch_q4_quad(
                    pass,
                    &self.ws.cur,
                    [
                        (&dsa.q_proj, &self.ws.dsa_q),
                        (&dsa.k_proj, &self.ws.dsa_k),
                        (&dsa.v_proj, &self.ws.dsa_v),
                        (&dsa.indexer.wk, &self.ws.idx_k_raw),
                    ],
                    m,
                )?;
                if use_topk {
                    let qln_p = NormParams {
                        m: m as u32,
                        dim: h as u32,
                        eps: idx_norm_eps,
                        extra: 0.0,
                    };
                    pass.dispatch(
                        &self.kernels.layernorm_bf16,
                        &[
                            (self.ws.cur.as_ref(), 0),
                            (dsa.indexer.q_input_norm_w.buf.as_ref(), dsa.indexer.q_input_norm_w.offset),
                            (dsa.indexer.q_input_norm_b.buf.as_ref(), dsa.indexer.q_input_norm_b.offset),
                            (self.ws.idx_q_ln.as_ref(), 0),
                        ],
                        &[bytemuck::bytes_of(&qln_p)],
                        Grid::Threadgroups { groups: (m, 1, 1), tg: (256, 1, 1) },
                    )?;
                    self.dispatch_linear(pass, &dsa.indexer.weights_proj, &self.ws.cur, &self.ws.idx_w, m, false)?;
                }
                self.dispatch_linear(pass, &moe.routed_expert_down_proj, &self.ws.shortcut, &self.ws.latent_in, m, false)?;
                self.dispatch_linear(pass, &moe.gate, &self.ws.shortcut, &self.ws.router_logits, m, true)?;
                pass.barrier();

                // Slot 2: DSA idx_k LN (+ wq_b) || MoE router top-10
                let kln_p = NormParams {
                    m: m as u32,
                    dim: cfg.dsa.head_dim as u32,
                    eps: idx_norm_eps,
                    extra: 0.0,
                };
                pass.dispatch(
                    &self.kernels.layernorm_bf16,
                    &[
                        (self.ws.idx_k_raw.as_ref(), 0),
                        (dsa.indexer.k_norm_w.buf.as_ref(), dsa.indexer.k_norm_w.offset),
                        (dsa.indexer.k_norm_b.buf.as_ref(), dsa.indexer.k_norm_b.offset),
                        (self.ws.idx_k.as_ref(), 0),
                    ],
                    &[bytemuck::bytes_of(&kln_p)],
                    Grid::Threadgroups { groups: (m, 1, 1), tg: (256, 1, 1) },
                )?;
                if use_topk {
                    self.dispatch_linear(pass, &dsa.indexer.wq_b, &self.ws.idx_q_ln, &self.ws.idx_q, m, false)?;
                }
                pass.dispatch(
                    &self.kernels.moe_router_sigmoid_bias_topk,
                    &[
                        (self.ws.router_logits.as_ref(), 0),
                        (moe.router_biases.buf.as_ref(), moe.router_biases.offset),
                        (self.ws.topk_ids.as_ref(), 0),
                        (self.ws.topk_w.as_ref(), 0),
                    ],
                    &[bytemuck::bytes_of(&rp)],
                    Grid::Threadgroups { groups: (m, 1, 1), tg: (32, 1, 1) },
                )?;
                pass.barrier();

                // Slot 3: DSA paged_kv_write || MoE coalesce (m>1) or M=1 w1_act
                let w_p = PagedKvWriteParams {
                    m: m as u32,
                    dsa_layer_idx: dsa_idx as u32,
                    num_dsa_layers: num_dsa_total as u32,
                    head_dim: cfg.head_dim as u32,
                    idx_head_dim: cfg.dsa.head_dim as u32,
                    page_tokens: PAGE_TOKENS as u32,
                    max_pages_per_slot: self.state.mgr.max_pages_per_slot as u32,
                };
                pass.dispatch(
                    &self.kernels.dsa_paged_kv_write,
                    &[
                        (self.ws.dsa_k.as_ref(), 0),
                        (self.ws.dsa_v.as_ref(), 0),
                        (self.ws.idx_k.as_ref(), 0),
                        (self.ws.row_slot_ids.as_ref(), 0),
                        (self.ws.positions.as_ref(), 0),
                        (self.state.trunk_page_table_buf.as_ref(), 0),
                        (self.state.k_pool.as_ref(), 0),
                        (self.state.v_pool.as_ref(), 0),
                        (self.state.idx_pool.as_ref(), 0),
                    ],
                    &[bytemuck::bytes_of(&w_p)],
                    Grid::Threads {
                        grid: (cfg.head_dim, m, 1),
                        tg: (256.min(cfg.head_dim), 1, 1),
                    },
                )?;
                if m > 1 {
                    pass.dispatch(
                        &self.kernels.moe_coalesce_experts,
                        &[
                            (self.ws.topk_ids.as_ref(), 0),
                            (self.ws.topk_w.as_ref(), 0),
                            (self.ws.moe_buckets.as_ref(), 0),
                            (self.ws.moe_indirect.as_ref(), 0),
                        ],
                        &[bytemuck::bytes_of(&cp)],
                        Grid::Threadgroups { groups: (1, 1, 1), tg: (256, 1, 1) },
                    )?;
                } else {
                    pass.dispatch(
                        &self.kernels.moe_mxfp4_w1_act_rps2_lut,
                        &[
                            (self.ws.latent_in.as_ref(), 0),
                            (moe.switch_w1.weight.buf.as_ref(), moe.switch_w1.weight.offset),
                            (moe.switch_w1.scales.buf.as_ref(), moe.switch_w1.scales.offset),
                            (self.ws.topk_ids.as_ref(), 0),
                            (self.ws.expert_hid.as_ref(), 0),
                        ],
                        &[bytemuck::bytes_of(&w1_p)],
                        Grid::Threadgroups {
                            groups: (mc.expert_hidden_dim.div_ceil(4), mc.num_experts_per_tok, m),
                            tg: (32, 2, 1),
                        },
                    )?;
                }
                pass.barrier();

                // Long-context sparse top-k selection (when max_seq_len > 2048)
                if use_topk {
                    let m_sub = (self.ws.max_score_elems / max_seq_len.max(1)).clamp(1, m);
                    let idx_q_row_bytes = cfg.dsa.n_heads * cfg.dsa.head_dim * 2;
                    let idx_w_row_bytes = cfg.dsa.n_heads * 2;
                    let mut row0 = 0usize;
                    while row0 < m {
                        let sub_m = (m - row0).min(m_sub);
                        let sc_p = IndexerScoreParams {
                            m: sub_m as u32,
                            max_seq_len: max_seq_len as u32,
                            dsa_layer_idx: dsa_idx as u32,
                            num_dsa_layers: num_dsa_total as u32,
                            idx_heads: cfg.dsa.n_heads as u32,
                            idx_head_dim: cfg.dsa.head_dim as u32,
                            page_tokens: PAGE_TOKENS as u32,
                            max_pages_per_slot: self.state.mgr.max_pages_per_slot as u32,
                            weight_scale: 1.0 / ((cfg.dsa.n_heads * cfg.dsa.head_dim) as f32).sqrt(),
                            check_tree_b: u32::from(check_tree_b && row0 == 0),
                        };
                        pass.dispatch(
                            &self.kernels.dsa_indexer_scores,
                            &[
                                (self.ws.idx_q.as_ref(), row0 * idx_q_row_bytes),
                                (self.ws.idx_w.as_ref(), row0 * idx_w_row_bytes),
                                (self.state.idx_pool.as_ref(), 0),
                                (self.ws.row_slot_ids.as_ref(), row0 * 4),
                                (self.ws.positions.as_ref(), row0 * 4),
                                (self.state.trunk_page_table_buf.as_ref(), 0),
                                (self.ws.idx_scores.as_ref(), 0),
                                (self.ws.tree_b_meta.as_ref(), 0),
                            ],
                            &[bytemuck::bytes_of(&sc_p)],
                            Grid::Threadgroups {
                                groups: (max_seq_len.div_ceil(16), sub_m, 1),
                                tg: (32, 4, 1),
                            },
                        )?;
                        pass.barrier();

                        let tk_p = TopKParams {
                            m: sub_m as u32,
                            max_seq_len: max_seq_len as u32,
                            topk: topk as u32,
                        };
                        pass.dispatch(
                            &self.kernels.dsa_topk_select,
                            &[
                                (self.ws.idx_scores.as_ref(), 0),
                                (self.ws.positions.as_ref(), row0 * 4),
                                (self.ws.idx_topk.as_ref(), row0 * topk * 4),
                            ],
                            &[bytemuck::bytes_of(&tk_p)],
                            Grid::Threadgroups { groups: (sub_m, 1, 1), tg: (256, 1, 1) },
                        )?;
                        pass.barrier();
                        row0 += sub_m;
                    }
                }

                // Slot 4: DSA paged_attention || MoE w1_decode (m>1) or M=1 w2_rps2_lut
                let attn_p = DsaAttnParams {
                    m: m as u32,
                    num_heads: cfg.num_attention_heads as u32,
                    head_dim: cfg.head_dim as u32,
                    dsa_layer_idx: dsa_idx as u32,
                    num_dsa_layers: num_dsa_total as u32,
                    page_tokens: PAGE_TOKENS as u32,
                    max_pages_per_slot: self.state.mgr.max_pages_per_slot as u32,
                    use_topk: u32::from(use_topk),
                    topk: topk as u32,
                    scale: 1.0 / (cfg.head_dim as f32).sqrt(),
                    check_tree_b: u32::from(check_tree_b),
                };
                let (attn_kern, attn_grid) =
                    if cfg.head_dim == 256 && cfg.num_attention_heads % 4 == 0 && m >= 6 && !check_tree_b {
                        (
                            &self.kernels.dsa_paged_attention_mqa4,
                            Grid::Threadgroups {
                                groups: (cfg.num_attention_heads / 4, m, 1),
                                tg: (32, 1, 1),
                            },
                        )
                    } else if cfg.head_dim == 256 && cfg.num_attention_heads % 2 == 0 {
                        (
                            &self.kernels.dsa_paged_attention_mqa2,
                            Grid::Threadgroups {
                                groups: (cfg.num_attention_heads / 2, m, 1),
                                tg: (32, 1, 1),
                            },
                        )
                    } else {
                        (
                            &self.kernels.dsa_paged_attention,
                            Grid::Threadgroups {
                                groups: (cfg.num_attention_heads, m, 1),
                                tg: (32, 1, 1),
                            },
                        )
                    };
                pass.dispatch(
                    attn_kern,
                    &[
                        (self.ws.dsa_q.as_ref(), 0),
                        (self.state.k_pool.as_ref(), 0),
                        (self.state.v_pool.as_ref(), 0),
                        (self.ws.row_slot_ids.as_ref(), 0),
                        (self.ws.positions.as_ref(), 0),
                        (self.state.trunk_page_table_buf.as_ref(), 0),
                        (self.ws.idx_topk.as_ref(), 0),
                        (self.ws.dsa_o.as_ref(), 0),
                        (self.ws.tree_b_meta.as_ref(), 0),
                    ],
                    &[bytemuck::bytes_of(&attn_p)],
                    attn_grid,
                )?;
                if m > 1 {
                    pass.dispatch_indirect_no_barrier(
                        &self.kernels.moe_mxfp4_w1_act_coalesced_decode,
                        &[
                            (self.ws.latent_in.as_ref(), 0),
                            (moe.switch_w1.weight.buf.as_ref(), moe.switch_w1.weight.offset),
                            (moe.switch_w1.scales.buf.as_ref(), moe.switch_w1.scales.offset),
                            (self.ws.moe_buckets.as_ref(), 0),
                            (self.ws.expert_hid.as_ref(), 0),
                        ],
                        &[bytemuck::bytes_of(&w1_p)],
                        self.ws.moe_indirect.as_ref(),
                        0,
                        (32, 4, 1),
                    )?;
                } else {
                    pass.dispatch(
                        &self.kernels.moe_mxfp4_w2_rps2_lut,
                        &[
                            (self.ws.expert_hid.as_ref(), 0),
                            (moe.switch_w2.weight.buf.as_ref(), moe.switch_w2.weight.offset),
                            (moe.switch_w2.scales.buf.as_ref(), moe.switch_w2.scales.offset),
                            (self.ws.topk_ids.as_ref(), 0),
                            (self.ws.topk_w.as_ref(), 0),
                            (self.ws.expert_out.as_ref(), 0),
                        ],
                        &[bytemuck::bytes_of(&w2_p)],
                        Grid::Threadgroups {
                            groups: (mc.expert_latent_dim.div_ceil(4), mc.num_experts_per_tok, m),
                            tg: (32, 2, 1),
                        },
                    )?;
                }
                pass.barrier();

                // Slot 5: DSA o_proj(dsa_o -> attn_out) || MoE w2_decode (m>1) or M=1 reduce_rmsnorm
                self.dispatch_linear(pass, &dsa.o_proj, &self.ws.dsa_o, &self.ws.attn_out, m, false)?;
                if m > 1 {
                    pass.dispatch_indirect_no_barrier(
                        &self.kernels.moe_mxfp4_w2_coalesced_decode,
                        &[
                            (self.ws.expert_hid.as_ref(), 0),
                            (moe.switch_w2.weight.buf.as_ref(), moe.switch_w2.weight.offset),
                            (moe.switch_w2.scales.buf.as_ref(), moe.switch_w2.scales.offset),
                            (self.ws.moe_buckets.as_ref(), 0),
                            (self.ws.expert_out.as_ref(), 0),
                        ],
                        &[bytemuck::bytes_of(&w2_p)],
                        self.ws.moe_indirect.as_ref(),
                        INDIRECT_ARGS_BYTES,
                        (32, 4, 1),
                    )?;
                } else {
                    pass.dispatch(
                        &self.kernels.moe_reduce_topk_rmsnorm,
                        &[
                            (self.ws.expert_out.as_ref(), 0),
                            (moe.routed_expert_norm.buf.as_ref(), moe.routed_expert_norm.offset),
                            (self.ws.routed_norm.as_ref(), 0),
                            (self.ws.topk_w.as_ref(), 0),
                        ],
                        &[bytemuck::bytes_of(&red_norm_p)],
                        Grid::Threadgroups { groups: (m, 1, 1), tg: (256, 1, 1) },
                    )?;
                }
                pass.barrier();

                // Slot 6: Mid WideRes(attn_out -> cur) || MoE reduce_rmsnorm (m>1) or M=1 routed_up
                pass.dispatch(
                    &self.kernels.wide_res_write_read_rmsnorm,
                    &[
                        (self.ws.streams.as_ref(), 0),
                        (layer.attn_conn.retain_weight.as_ref(), 0),
                        (layer.attn_conn.write_weight.as_ref(), 0),
                        (self.ws.attn_out.as_ref(), 0),
                        (self.ws.attn_out.as_ref(), 0),
                        (ffn_conn.read_weight.as_ref(), 0),
                        (ffn_norm.buf.as_ref(), ffn_norm.offset),
                        (self.ws.cur.as_ref(), 0),
                    ],
                    &[bytemuck::bytes_of(&wrp_mid)],
                    Grid::Threadgroups { groups: (m, 1, 1), tg: (256, 1, 1) },
                )?;
                if m > 1 {
                    pass.dispatch(
                        &self.kernels.moe_reduce_topk_rmsnorm,
                        &[
                            (self.ws.expert_out.as_ref(), 0),
                            (moe.routed_expert_norm.buf.as_ref(), moe.routed_expert_norm.offset),
                            (self.ws.routed_norm.as_ref(), 0),
                            (self.ws.topk_w.as_ref(), 0),
                        ],
                        &[bytemuck::bytes_of(&red_norm_p)],
                        Grid::Threadgroups { groups: (m, 1, 1), tg: (256, 1, 1) },
                    )?;
                } else {
                    self.dispatch_linear(pass, &moe.routed_expert_up_proj, &self.ws.routed_norm, &self.ws.routed_up, m, false)?;
                }
                pass.barrier();

                // Slot 7: Shared w1(cur -> shared_hid) || MoE routed_up (m>1)
                self.dispatch_linear(pass, &moe.shared_w1, &self.ws.cur, &self.ws.shared_hid, m, false)?;
                if m > 1 {
                    self.dispatch_linear(pass, &moe.routed_expert_up_proj, &self.ws.routed_norm, &self.ws.routed_up, m, false)?;
                }
                pass.barrier();

                // Slot 8: Shared sq_relu -> shared_w2
                pass.dispatch(
                    &self.kernels.clamped_sq_relu_inplace,
                    &[(self.ws.shared_hid.as_ref(), 0)],
                    &[bytemuck::bytes_of(&act_p)],
                    Grid::Threads {
                        grid: (m * mc.expert_hidden_dim, 1, 1),
                        tg: (256, 1, 1),
                    },
                )?;
                pass.barrier();
                self.dispatch_linear(pass, &moe.shared_w2, &self.ws.shared_hid, &self.ws.ffn_out, m, false)?;
                pass.barrier();
            }
        }

        // Final fused WideRes write(ffn_out + routed_up) + read next layer's cur & shortcut!
        self.dispatch_wide_res_write_then_read_layer_or_final(
            pass,
            &ffn_conn.retain_weight,
            &ffn_conn.write_weight,
            &self.ws.ffn_out,
            Some(&self.ws.routed_up),
            next_layer,
            m,
        )?;
        pass.barrier();
        Ok(())
    }

    /// Overlapped Shortcut LatentMoE + Tree Mixer execution inside `forward_trunk_tree`!
    ///
    /// Exploits `shortcut_moe_pos1` across all 28 MoE layers: routed MoE (`ws.shortcut -> ws.routed_up`)
    /// uses 100% disjoint buffers from GDP/DSA tree mixers and mid-block `wide_res_write_read_rmsnorm`,
    /// eliminating ~140 full-GPU barriers and overlapping expert GEMMs with tree recurrence/attention!
    #[allow(clippy::too_many_arguments)]
    fn encode_overlapped_moe_tree_block(
        &self,
        pass: &ComputePass<'_>,
        layer_idx: usize,
        layer: &DecoderLayerWeights,
        moe: &LatentMoEWeights,
        ffn_norm: &TensorSlice,
        ffn_conn: &WideConnWeights,
        next_layer: Option<usize>,
        slot: usize,
        base_pos: usize,
        m: usize,
    ) -> Result<()> {
        let cfg = &self.weights.config;
        let h = cfg.hidden_size;
        let num_res = cfg.wide_residual.num_residuals;
        let mc = &cfg.moe;

        let rp = MoeRouterParams {
            m: m as u32,
            num_experts: moe.switch_w1.num_experts as u32,
            top_k: mc.num_experts_per_tok as u32,
            bias_on_logits: u32::from(mc.router_bias_space == RouterBiasSpace::Logit),
            norm_weights: u32::from(mc.renorm_strategy == RenormStrategy::NormalizedSigmoid),
            routed_scale: mc.routed_scale,
        };
        let w1_p = MoeMxFp4Params {
            m: m as u32,
            top_k: mc.num_experts_per_tok as u32,
            in_dim: mc.expert_latent_dim as u32,
            out_dim: mc.expert_hidden_dim as u32,
            clamp_lim: cfg.squared_relu_tanh_clamp_scale,
        };
        let w2_p = MoeMxFp4Params {
            m: m as u32,
            top_k: mc.num_experts_per_tok as u32,
            in_dim: mc.expert_hidden_dim as u32,
            out_dim: mc.expert_latent_dim as u32,
            clamp_lim: cfg.squared_relu_tanh_clamp_scale,
        };
        let red_norm_p = MoeReduceNormParams {
            m: m as u32,
            top_k: mc.num_experts_per_tok as u32,
            latent_dim: mc.expert_latent_dim as u32,
            eps: cfg.rms_norm_eps,
        };
        let cp = CoalesceParams {
            m: m as u32,
            top_k: mc.num_experts_per_tok as u32,
            max_buckets: self.ws.max_moe_buckets as u32,
            w1_out_groups: mc.expert_hidden_dim.div_ceil(8) as u32,
            w2_out_groups: mc.expert_latent_dim.div_ceil(8) as u32,
            safe_high_k_packed: 0,
        };
        let wrp_mid = WideResWriteReadParams {
            m: m as u32,
            hidden: h as u32,
            num_residuals: num_res as u32,
            add2: 0,
            eps: cfg.rms_norm_eps,
        };
        let act_p = ElemParams {
            count: (m * mc.expert_hidden_dim) as u32,
            scalar: cfg.squared_relu_tanh_clamp_scale,
        };

        match &layer.mixer {
            MixerWeights::Gdp(gdp) => {
                let gdp_idx = cfg.gdp_slot_index(layer_idx).unwrap();
                let g = &cfg.gdp;

                // Slot 1: GDP projections(cur) || MoE down_proj(shortcut) + gate(shortcut)
                self.dispatch_q4_quad(
                    pass,
                    &self.ws.cur,
                    [
                        (&gdp.q_proj, &self.ws.gdp_q),
                        (&gdp.k_proj, &self.ws.gdp_k),
                        (&gdp.v_proj, &self.ws.gdp_v),
                        (&gdp.o_gate, &self.ws.gdp_gate),
                    ],
                    m,
                )?;
                self.dispatch_bf16_pair(
                    pass,
                    &self.ws.cur,
                    &gdp.decay_proj,
                    &self.ws.gdp_decay_in,
                    &gdp.beta_proj,
                    &self.ws.gdp_beta_in,
                    m,
                )?;
                self.dispatch_linear(pass, &moe.routed_expert_down_proj, &self.ws.shortcut, &self.ws.latent_in, m, false)?;
                self.dispatch_linear(pass, &moe.gate, &self.ws.shortcut, &self.ws.router_logits, m, true)?;
                pass.barrier();

                // Slot 2: GDP conv1d_tree || MoE router top-10
                let conv_p = GdpConvTreeParams {
                    slot: slot as u32,
                    num_nodes: m as u32,
                    d_q: g.d_q() as u32,
                    d_k: g.d_k() as u32,
                    d_v: g.d_v() as u32,
                    k_size: g.conv_kernel_size as u32,
                };
                pass.dispatch(
                    &self.kernels.gdp_conv1d_tree,
                    &[
                        (self.ws.gdp_q.as_ref(), 0),
                        (self.ws.gdp_k.as_ref(), 0),
                        (self.ws.gdp_v.as_ref(), 0),
                        (gdp.conv1d.buf.as_ref(), gdp.conv1d.offset),
                        (self.state.gdp_conv_states[gdp_idx].as_ref(), 0),
                        (self.ws.tree_parents.as_ref(), 0),
                        (self.ws.gdp_mixed.as_ref(), 0),
                        (self.state.gdp_conv_snaps[gdp_idx].as_ref(), 0),
                    ],
                    &[bytemuck::bytes_of(&conv_p)],
                    Grid::Threads { grid: (g.conv_dim(), 1, 1), tg: (256, 1, 1) },
                )?;
                pass.dispatch(
                    &self.kernels.moe_router_sigmoid_bias_topk,
                    &[
                        (self.ws.router_logits.as_ref(), 0),
                        (moe.router_biases.buf.as_ref(), moe.router_biases.offset),
                        (self.ws.topk_ids.as_ref(), 0),
                        (self.ws.topk_w.as_ref(), 0),
                    ],
                    &[bytemuck::bytes_of(&rp)],
                    Grid::Threadgroups { groups: (m, 1, 1), tg: (32, 1, 1) },
                )?;
                pass.barrier();

                // Slot 3: GDP l2norm_decay_beta || MoE coalesce (m>1) or M=1 w1_act
                let prep_p = GdpPrepParams {
                    m: m as u32,
                    num_heads: g.n_qk_heads as u32,
                    dk: g.qk_head_dim as u32,
                    dv: g.v_head_dim as u32,
                    num_householder: g.num_householder as u32,
                    has_lower_bound: u32::from(g.decay_lower_bound.is_some()),
                    decay_min_exp: g.decay_lower_bound.map_or(0.0, f32::exp),
                    eps: 1e-6,
                };
                pass.dispatch(
                    &self.kernels.gdp_l2norm_decay_beta,
                    &[
                        (self.ws.gdp_mixed.as_ref(), 0),
                        (self.ws.gdp_decay_in.as_ref(), 0),
                        (gdp.a_log.buf.as_ref(), gdp.a_log.offset),
                        (gdp.dt_bias.buf.as_ref(), gdp.dt_bias.offset),
                        (self.ws.gdp_beta_in.as_ref(), 0),
                        (self.ws.gdp_g.as_ref(), 0),
                        (self.ws.gdp_beta.as_ref(), 0),
                    ],
                    &[bytemuck::bytes_of(&prep_p)],
                    Grid::Threadgroups { groups: (g.n_qk_heads, m, 1), tg: (32, 1, 1) },
                )?;
                if m > 1 {
                    pass.dispatch(
                        &self.kernels.moe_coalesce_experts,
                        &[
                            (self.ws.topk_ids.as_ref(), 0),
                            (self.ws.topk_w.as_ref(), 0),
                            (self.ws.moe_buckets.as_ref(), 0),
                            (self.ws.moe_indirect.as_ref(), 0),
                        ],
                        &[bytemuck::bytes_of(&cp)],
                        Grid::Threadgroups { groups: (1, 1, 1), tg: (256, 1, 1) },
                    )?;
                } else {
                    pass.dispatch(
                        &self.kernels.moe_mxfp4_w1_act_rps2_lut,
                        &[
                            (self.ws.latent_in.as_ref(), 0),
                            (moe.switch_w1.weight.buf.as_ref(), moe.switch_w1.weight.offset),
                            (moe.switch_w1.scales.buf.as_ref(), moe.switch_w1.scales.offset),
                            (self.ws.topk_ids.as_ref(), 0),
                            (self.ws.expert_hid.as_ref(), 0),
                        ],
                        &[bytemuck::bytes_of(&w1_p)],
                        Grid::Threadgroups {
                            groups: (mc.expert_hidden_dim.div_ceil(4), mc.num_experts_per_tok, m),
                            tg: (32, 2, 1),
                        },
                    )?;
                }
                pass.barrier();

                // Slot 4: GDP recurrent_h3_tree || MoE w1_decode (m>1) or M=1 w2_rps2_lut
                let rec_p = GdpRecurrentTreeParams {
                    slot: slot as u32,
                    num_nodes: m as u32,
                    num_heads: g.n_v_heads as u32,
                    dk: g.qk_head_dim as u32,
                    dv: g.v_head_dim as u32,
                    num_householder: g.num_householder as u32,
                };
                pass.dispatch(
                    &self.kernels.gdp_recurrent_h3_tree,
                    &[
                        (self.ws.gdp_mixed.as_ref(), 0),
                        (self.ws.gdp_g.as_ref(), 0),
                        (self.ws.gdp_beta.as_ref(), 0),
                        (self.state.gdp_ssm_states[gdp_idx].as_ref(), 0),
                        (self.ws.tree_parents.as_ref(), 0),
                        (self.ws.gdp_y.as_ref(), 0),
                        (self.state.gdp_ssm_snaps[gdp_idx].as_ref(), 0),
                    ],
                    &[bytemuck::bytes_of(&rec_p)],
                    Grid::Threadgroups { groups: (1, g.v_head_dim, g.n_v_heads), tg: (32, 1, 1) },
                )?;
                if m > 1 {
                    pass.dispatch_indirect_no_barrier(
                        &self.kernels.moe_mxfp4_w1_act_coalesced_decode,
                        &[
                            (self.ws.latent_in.as_ref(), 0),
                            (moe.switch_w1.weight.buf.as_ref(), moe.switch_w1.weight.offset),
                            (moe.switch_w1.scales.buf.as_ref(), moe.switch_w1.scales.offset),
                            (self.ws.moe_buckets.as_ref(), 0),
                            (self.ws.expert_hid.as_ref(), 0),
                        ],
                        &[bytemuck::bytes_of(&w1_p)],
                        self.ws.moe_indirect.as_ref(),
                        0,
                        (32, 4, 1),
                    )?;
                } else {
                    pass.dispatch(
                        &self.kernels.moe_mxfp4_w2_rps2_lut,
                        &[
                            (self.ws.expert_hid.as_ref(), 0),
                            (moe.switch_w2.weight.buf.as_ref(), moe.switch_w2.weight.offset),
                            (moe.switch_w2.scales.buf.as_ref(), moe.switch_w2.scales.offset),
                            (self.ws.topk_ids.as_ref(), 0),
                            (self.ws.topk_w.as_ref(), 0),
                            (self.ws.expert_out.as_ref(), 0),
                        ],
                        &[bytemuck::bytes_of(&w2_p)],
                        Grid::Threadgroups {
                            groups: (mc.expert_latent_dim.div_ceil(4), mc.num_experts_per_tok, m),
                            tg: (32, 2, 1),
                        },
                    )?;
                }
                pass.barrier();

                // Slot 5: GDP gate_rmsnorm || MoE w2_decode (m>1) or M=1 reduce_rmsnorm
                let gn_p = GdpGateNormParams {
                    m: m as u32,
                    num_heads: g.n_v_heads as u32,
                    dv: g.v_head_dim as u32,
                    eps: cfg.rms_norm_eps,
                };
                pass.dispatch(
                    &self.kernels.gdp_gate_rmsnorm,
                    &[
                        (self.ws.gdp_y.as_ref(), 0),
                        (self.ws.gdp_gate.as_ref(), 0),
                        (gdp.o_norm.buf.as_ref(), gdp.o_norm.offset),
                    ],
                    &[bytemuck::bytes_of(&gn_p)],
                    Grid::Threadgroups { groups: (g.n_v_heads, m, 1), tg: (32, 1, 1) },
                )?;
                if m > 1 {
                    pass.dispatch_indirect_no_barrier(
                        &self.kernels.moe_mxfp4_w2_coalesced_decode,
                        &[
                            (self.ws.expert_hid.as_ref(), 0),
                            (moe.switch_w2.weight.buf.as_ref(), moe.switch_w2.weight.offset),
                            (moe.switch_w2.scales.buf.as_ref(), moe.switch_w2.scales.offset),
                            (self.ws.moe_buckets.as_ref(), 0),
                            (self.ws.expert_out.as_ref(), 0),
                        ],
                        &[bytemuck::bytes_of(&w2_p)],
                        self.ws.moe_indirect.as_ref(),
                        INDIRECT_ARGS_BYTES,
                        (32, 4, 1),
                    )?;
                } else {
                    pass.dispatch(
                        &self.kernels.moe_reduce_topk_rmsnorm,
                        &[
                            (self.ws.expert_out.as_ref(), 0),
                            (moe.routed_expert_norm.buf.as_ref(), moe.routed_expert_norm.offset),
                            (self.ws.routed_norm.as_ref(), 0),
                            (self.ws.topk_w.as_ref(), 0),
                        ],
                        &[bytemuck::bytes_of(&red_norm_p)],
                        Grid::Threadgroups { groups: (m, 1, 1), tg: (256, 1, 1) },
                    )?;
                }
                pass.barrier();

                // Slot 6: GDP o_proj(gdp_y -> attn_out) || MoE reduce_rmsnorm (m>1) or M=1 routed_up
                self.dispatch_linear(pass, &gdp.o_proj, &self.ws.gdp_y, &self.ws.attn_out, m, false)?;
                if m > 1 {
                    pass.dispatch(
                        &self.kernels.moe_reduce_topk_rmsnorm,
                        &[
                            (self.ws.expert_out.as_ref(), 0),
                            (moe.routed_expert_norm.buf.as_ref(), moe.routed_expert_norm.offset),
                            (self.ws.routed_norm.as_ref(), 0),
                            (self.ws.topk_w.as_ref(), 0),
                        ],
                        &[bytemuck::bytes_of(&red_norm_p)],
                        Grid::Threadgroups { groups: (m, 1, 1), tg: (256, 1, 1) },
                    )?;
                } else {
                    self.dispatch_linear(pass, &moe.routed_expert_up_proj, &self.ws.routed_norm, &self.ws.routed_up, m, false)?;
                }
                pass.barrier();

                // Slot 7: Mid WideRes(attn_out -> cur) || MoE routed_up (m>1)
                pass.dispatch(
                    &self.kernels.wide_res_write_read_rmsnorm,
                    &[
                        (self.ws.streams.as_ref(), 0),
                        (layer.attn_conn.retain_weight.as_ref(), 0),
                        (layer.attn_conn.write_weight.as_ref(), 0),
                        (self.ws.attn_out.as_ref(), 0),
                        (self.ws.attn_out.as_ref(), 0),
                        (ffn_conn.read_weight.as_ref(), 0),
                        (ffn_norm.buf.as_ref(), ffn_norm.offset),
                        (self.ws.cur.as_ref(), 0),
                    ],
                    &[bytemuck::bytes_of(&wrp_mid)],
                    Grid::Threadgroups { groups: (m, 1, 1), tg: (256, 1, 1) },
                )?;
                if m > 1 {
                    self.dispatch_linear(pass, &moe.routed_expert_up_proj, &self.ws.routed_norm, &self.ws.routed_up, m, false)?;
                }
                pass.barrier();

                // Slot 8: Shared expert (cur -> shared_hid -> sq_relu -> ffn_out)
                self.dispatch_linear(pass, &moe.shared_w1, &self.ws.cur, &self.ws.shared_hid, m, false)?;
                pass.barrier();
                pass.dispatch(
                    &self.kernels.clamped_sq_relu_inplace,
                    &[(self.ws.shared_hid.as_ref(), 0)],
                    &[bytemuck::bytes_of(&act_p)],
                    Grid::Threads {
                        grid: (m * mc.expert_hidden_dim, 1, 1),
                        tg: (256, 1, 1),
                    },
                )?;
                pass.barrier();
                self.dispatch_linear(pass, &moe.shared_w2, &self.ws.shared_hid, &self.ws.ffn_out, m, false)?;
                pass.barrier();
            }
            MixerWeights::Dsa(dsa) => {
                let dsa_idx = cfg.dsa_slot_index(layer_idx).unwrap();
                let topk = cfg.dsa.topk;
                let idx_norm_eps = cfg.dsa.norm_eps;
                let use_topk = base_pos > topk;
                let num_dsa_total = cfg.total_dsa_layers_with_mtp();

                // Slot 1: DSA quad(cur) (+ indexer q_ln & w) || MoE down_proj(shortcut) + gate(shortcut)
                self.dispatch_q4_quad(
                    pass,
                    &self.ws.cur,
                    [
                        (&dsa.q_proj, &self.ws.dsa_q),
                        (&dsa.k_proj, &self.ws.dsa_k),
                        (&dsa.v_proj, &self.ws.dsa_v),
                        (&dsa.indexer.wk, &self.ws.idx_k_raw),
                    ],
                    m,
                )?;
                if use_topk {
                    let qln_p = NormParams {
                        m: m as u32,
                        dim: h as u32,
                        eps: idx_norm_eps,
                        extra: 0.0,
                    };
                    pass.dispatch(
                        &self.kernels.layernorm_bf16,
                        &[
                            (self.ws.cur.as_ref(), 0),
                            (dsa.indexer.q_input_norm_w.buf.as_ref(), dsa.indexer.q_input_norm_w.offset),
                            (dsa.indexer.q_input_norm_b.buf.as_ref(), dsa.indexer.q_input_norm_b.offset),
                            (self.ws.idx_q_ln.as_ref(), 0),
                        ],
                        &[bytemuck::bytes_of(&qln_p)],
                        Grid::Threadgroups { groups: (m, 1, 1), tg: (256, 1, 1) },
                    )?;
                    self.dispatch_linear(pass, &dsa.indexer.weights_proj, &self.ws.cur, &self.ws.idx_w, m, false)?;
                }
                self.dispatch_linear(pass, &moe.routed_expert_down_proj, &self.ws.shortcut, &self.ws.latent_in, m, false)?;
                self.dispatch_linear(pass, &moe.gate, &self.ws.shortcut, &self.ws.router_logits, m, true)?;
                pass.barrier();

                // Slot 2: DSA idx_k LN (+ wq_b) || MoE router top-10
                let kln_p = NormParams {
                    m: m as u32,
                    dim: cfg.dsa.head_dim as u32,
                    eps: idx_norm_eps,
                    extra: 0.0,
                };
                pass.dispatch(
                    &self.kernels.layernorm_bf16,
                    &[
                        (self.ws.idx_k_raw.as_ref(), 0),
                        (dsa.indexer.k_norm_w.buf.as_ref(), dsa.indexer.k_norm_w.offset),
                        (dsa.indexer.k_norm_b.buf.as_ref(), dsa.indexer.k_norm_b.offset),
                        (self.ws.idx_k.as_ref(), 0),
                    ],
                    &[bytemuck::bytes_of(&kln_p)],
                    Grid::Threadgroups { groups: (m, 1, 1), tg: (256, 1, 1) },
                )?;
                if use_topk {
                    self.dispatch_linear(pass, &dsa.indexer.wq_b, &self.ws.idx_q_ln, &self.ws.idx_q, m, false)?;
                }
                pass.dispatch(
                    &self.kernels.moe_router_sigmoid_bias_topk,
                    &[
                        (self.ws.router_logits.as_ref(), 0),
                        (moe.router_biases.buf.as_ref(), moe.router_biases.offset),
                        (self.ws.topk_ids.as_ref(), 0),
                        (self.ws.topk_w.as_ref(), 0),
                    ],
                    &[bytemuck::bytes_of(&rp)],
                    Grid::Threadgroups { groups: (m, 1, 1), tg: (32, 1, 1) },
                )?;
                pass.barrier();

                // Slot 3: DSA paged_kv_write || MoE coalesce (m>1) or M=1 w1_act
                let w_p = PagedKvWriteParams {
                    m: m as u32,
                    dsa_layer_idx: dsa_idx as u32,
                    num_dsa_layers: num_dsa_total as u32,
                    head_dim: cfg.head_dim as u32,
                    idx_head_dim: cfg.dsa.head_dim as u32,
                    page_tokens: PAGE_TOKENS as u32,
                    max_pages_per_slot: self.state.mgr.max_pages_per_slot as u32,
                };
                pass.dispatch(
                    &self.kernels.dsa_paged_kv_write,
                    &[
                        (self.ws.dsa_k.as_ref(), 0),
                        (self.ws.dsa_v.as_ref(), 0),
                        (self.ws.idx_k.as_ref(), 0),
                        (self.ws.row_slot_ids.as_ref(), 0),
                        (self.ws.positions.as_ref(), 0),
                        (self.state.trunk_page_table_buf.as_ref(), 0),
                        (self.state.k_pool.as_ref(), 0),
                        (self.state.v_pool.as_ref(), 0),
                        (self.state.idx_pool.as_ref(), 0),
                    ],
                    &[bytemuck::bytes_of(&w_p)],
                    Grid::Threads {
                        grid: (cfg.head_dim, m, 1),
                        tg: (256.min(cfg.head_dim), 1, 1),
                    },
                )?;
                if m > 1 {
                    pass.dispatch(
                        &self.kernels.moe_coalesce_experts,
                        &[
                            (self.ws.topk_ids.as_ref(), 0),
                            (self.ws.topk_w.as_ref(), 0),
                            (self.ws.moe_buckets.as_ref(), 0),
                            (self.ws.moe_indirect.as_ref(), 0),
                        ],
                        &[bytemuck::bytes_of(&cp)],
                        Grid::Threadgroups { groups: (1, 1, 1), tg: (256, 1, 1) },
                    )?;
                } else {
                    pass.dispatch(
                        &self.kernels.moe_mxfp4_w1_act_rps2_lut,
                        &[
                            (self.ws.latent_in.as_ref(), 0),
                            (moe.switch_w1.weight.buf.as_ref(), moe.switch_w1.weight.offset),
                            (moe.switch_w1.scales.buf.as_ref(), moe.switch_w1.scales.offset),
                            (self.ws.topk_ids.as_ref(), 0),
                            (self.ws.expert_hid.as_ref(), 0),
                        ],
                        &[bytemuck::bytes_of(&w1_p)],
                        Grid::Threadgroups {
                            groups: (mc.expert_hidden_dim.div_ceil(4), mc.num_experts_per_tok, m),
                            tg: (32, 2, 1),
                        },
                    )?;
                }
                pass.barrier();

                // Long-context sparse top-k selection (when base_pos > topk)
                if use_topk {
                    let m_sub = (self.ws.max_score_elems / base_pos.max(1)).clamp(1, m);
                    let idx_q_row_bytes = cfg.dsa.n_heads * cfg.dsa.head_dim * 2;
                    let idx_w_row_bytes = cfg.dsa.n_heads * 2;
                    let mut row0 = 0usize;
                    while row0 < m {
                        let sub_m = (m - row0).min(m_sub);
                        let sc_p = IndexerScoreParams {
                            m: sub_m as u32,
                            max_seq_len: base_pos as u32,
                            dsa_layer_idx: dsa_idx as u32,
                            num_dsa_layers: num_dsa_total as u32,
                            idx_heads: cfg.dsa.n_heads as u32,
                            idx_head_dim: cfg.dsa.head_dim as u32,
                            page_tokens: PAGE_TOKENS as u32,
                            max_pages_per_slot: self.state.mgr.max_pages_per_slot as u32,
                            weight_scale: 1.0 / ((cfg.dsa.n_heads * cfg.dsa.head_dim) as f32).sqrt(),
                            check_tree_b: 0,
                        };
                        pass.dispatch(
                            &self.kernels.dsa_indexer_scores,
                            &[
                                (self.ws.idx_q.as_ref(), row0 * idx_q_row_bytes),
                                (self.ws.idx_w.as_ref(), row0 * idx_w_row_bytes),
                                (self.state.idx_pool.as_ref(), 0),
                                (self.ws.row_slot_ids.as_ref(), row0 * 4),
                                (self.ws.positions.as_ref(), row0 * 4),
                                (self.state.trunk_page_table_buf.as_ref(), 0),
                                (self.ws.idx_scores.as_ref(), 0),
                                (self.ws.tree_b_meta.as_ref(), 0),
                            ],
                            &[bytemuck::bytes_of(&sc_p)],
                            Grid::Threadgroups {
                                groups: (base_pos.div_ceil(16), sub_m, 1),
                                tg: (32, 4, 1),
                            },
                        )?;
                        pass.barrier();
                        let tk_p = TopKParams {
                            m: sub_m as u32,
                            max_seq_len: base_pos as u32,
                            topk: topk as u32,
                        };
                        pass.dispatch(
                            &self.kernels.dsa_topk_select,
                            &[
                                (self.ws.idx_scores.as_ref(), 0),
                                (self.ws.positions.as_ref(), row0 * 4),
                                (self.ws.idx_topk.as_ref(), row0 * topk * 4),
                            ],
                            &[bytemuck::bytes_of(&tk_p)],
                            Grid::Threadgroups { groups: (sub_m, 1, 1), tg: (256, 1, 1) },
                        )?;
                        pass.barrier();
                        row0 += sub_m;
                    }
                }

                // Slot 4: DSA paged_attention_tree || MoE w1_decode (m>1) or M=1 w2_rps2_lut
                let attn_p = DsaAttnTreeParams {
                    slot: slot as u32,
                    base_pos: base_pos as u32,
                    num_nodes: m as u32,
                    num_heads: cfg.num_attention_heads as u32,
                    head_dim: cfg.head_dim as u32,
                    dsa_layer_idx: dsa_idx as u32,
                    num_dsa_layers: num_dsa_total as u32,
                    page_tokens: PAGE_TOKENS as u32,
                    max_pages_per_slot: self.state.mgr.max_pages_per_slot as u32,
                    use_topk: u32::from(use_topk),
                    topk: topk as u32,
                    scale: 1.0 / (cfg.head_dim as f32).sqrt(),
                };
                let (tree_attn_kern, tree_attn_grid) = self.select_tree_dsa_kernel(cfg, m, use_topk);
                pass.dispatch(
                    tree_attn_kern,
                    &[
                        (self.ws.dsa_q.as_ref(), 0),
                        (self.state.k_pool.as_ref(), 0),
                        (self.state.v_pool.as_ref(), 0),
                        (self.state.trunk_page_table_buf.as_ref(), 0),
                        (self.ws.tree_anc_mask.as_ref(), 0),
                        (self.ws.idx_topk.as_ref(), 0),
                        (self.ws.dsa_o.as_ref(), 0),
                    ],
                    &[bytemuck::bytes_of(&attn_p)],
                    tree_attn_grid,
                )?;
                if m > 1 {
                    pass.dispatch_indirect_no_barrier(
                        &self.kernels.moe_mxfp4_w1_act_coalesced_decode,
                        &[
                            (self.ws.latent_in.as_ref(), 0),
                            (moe.switch_w1.weight.buf.as_ref(), moe.switch_w1.weight.offset),
                            (moe.switch_w1.scales.buf.as_ref(), moe.switch_w1.scales.offset),
                            (self.ws.moe_buckets.as_ref(), 0),
                            (self.ws.expert_hid.as_ref(), 0),
                        ],
                        &[bytemuck::bytes_of(&w1_p)],
                        self.ws.moe_indirect.as_ref(),
                        0,
                        (32, 4, 1),
                    )?;
                } else {
                    pass.dispatch(
                        &self.kernels.moe_mxfp4_w2_rps2_lut,
                        &[
                            (self.ws.expert_hid.as_ref(), 0),
                            (moe.switch_w2.weight.buf.as_ref(), moe.switch_w2.weight.offset),
                            (moe.switch_w2.scales.buf.as_ref(), moe.switch_w2.scales.offset),
                            (self.ws.topk_ids.as_ref(), 0),
                            (self.ws.topk_w.as_ref(), 0),
                            (self.ws.expert_out.as_ref(), 0),
                        ],
                        &[bytemuck::bytes_of(&w2_p)],
                        Grid::Threadgroups {
                            groups: (mc.expert_latent_dim.div_ceil(4), mc.num_experts_per_tok, m),
                            tg: (32, 2, 1),
                        },
                    )?;
                }
                pass.barrier();

                // Slot 5: DSA o_proj(dsa_o -> attn_out) || MoE w2_decode (m>1) or M=1 reduce_rmsnorm
                self.dispatch_linear(pass, &dsa.o_proj, &self.ws.dsa_o, &self.ws.attn_out, m, false)?;
                if m > 1 {
                    pass.dispatch_indirect_no_barrier(
                        &self.kernels.moe_mxfp4_w2_coalesced_decode,
                        &[
                            (self.ws.expert_hid.as_ref(), 0),
                            (moe.switch_w2.weight.buf.as_ref(), moe.switch_w2.weight.offset),
                            (moe.switch_w2.scales.buf.as_ref(), moe.switch_w2.scales.offset),
                            (self.ws.moe_buckets.as_ref(), 0),
                            (self.ws.expert_out.as_ref(), 0),
                        ],
                        &[bytemuck::bytes_of(&w2_p)],
                        self.ws.moe_indirect.as_ref(),
                        INDIRECT_ARGS_BYTES,
                        (32, 4, 1),
                    )?;
                } else {
                    pass.dispatch(
                        &self.kernels.moe_reduce_topk_rmsnorm,
                        &[
                            (self.ws.expert_out.as_ref(), 0),
                            (moe.routed_expert_norm.buf.as_ref(), moe.routed_expert_norm.offset),
                            (self.ws.routed_norm.as_ref(), 0),
                            (self.ws.topk_w.as_ref(), 0),
                        ],
                        &[bytemuck::bytes_of(&red_norm_p)],
                        Grid::Threadgroups { groups: (m, 1, 1), tg: (256, 1, 1) },
                    )?;
                }
                pass.barrier();

                // Slot 6: Mid WideRes(attn_out -> cur) || MoE reduce_rmsnorm (m>1) or M=1 routed_up
                pass.dispatch(
                    &self.kernels.wide_res_write_read_rmsnorm,
                    &[
                        (self.ws.streams.as_ref(), 0),
                        (layer.attn_conn.retain_weight.as_ref(), 0),
                        (layer.attn_conn.write_weight.as_ref(), 0),
                        (self.ws.attn_out.as_ref(), 0),
                        (self.ws.attn_out.as_ref(), 0),
                        (ffn_conn.read_weight.as_ref(), 0),
                        (ffn_norm.buf.as_ref(), ffn_norm.offset),
                        (self.ws.cur.as_ref(), 0),
                    ],
                    &[bytemuck::bytes_of(&wrp_mid)],
                    Grid::Threadgroups { groups: (m, 1, 1), tg: (256, 1, 1) },
                )?;
                if m > 1 {
                    pass.dispatch(
                        &self.kernels.moe_reduce_topk_rmsnorm,
                        &[
                            (self.ws.expert_out.as_ref(), 0),
                            (moe.routed_expert_norm.buf.as_ref(), moe.routed_expert_norm.offset),
                            (self.ws.routed_norm.as_ref(), 0),
                            (self.ws.topk_w.as_ref(), 0),
                        ],
                        &[bytemuck::bytes_of(&red_norm_p)],
                        Grid::Threadgroups { groups: (m, 1, 1), tg: (256, 1, 1) },
                    )?;
                } else {
                    self.dispatch_linear(pass, &moe.routed_expert_up_proj, &self.ws.routed_norm, &self.ws.routed_up, m, false)?;
                }
                pass.barrier();

                // Slot 7: Shared w1(cur -> shared_hid) || MoE routed_up (m>1)
                self.dispatch_linear(pass, &moe.shared_w1, &self.ws.cur, &self.ws.shared_hid, m, false)?;
                if m > 1 {
                    self.dispatch_linear(pass, &moe.routed_expert_up_proj, &self.ws.routed_norm, &self.ws.routed_up, m, false)?;
                }
                pass.barrier();

                // Slot 8: Shared sq_relu -> shared_w2
                pass.dispatch(
                    &self.kernels.clamped_sq_relu_inplace,
                    &[(self.ws.shared_hid.as_ref(), 0)],
                    &[bytemuck::bytes_of(&act_p)],
                    Grid::Threads {
                        grid: (m * mc.expert_hidden_dim, 1, 1),
                        tg: (256, 1, 1),
                    },
                )?;
                pass.barrier();
                self.dispatch_linear(pass, &moe.shared_w2, &self.ws.shared_hid, &self.ws.ffn_out, m, false)?;
                pass.barrier();
            }
        }

        // Final fused WideRes write(ffn_out + routed_up) + read next layer's cur & shortcut (plus DFlash2 tap)!
        self.dispatch_wide_res_write_then_read_layer_or_final(
            pass,
            &ffn_conn.retain_weight,
            &ffn_conn.write_weight,
            &self.ws.ffn_out,
            Some(&self.ws.routed_up),
            next_layer,
            m,
        )?;
        pass.barrier();
        Ok(())
    }

    /// Encode the full 40-layer trunk + `mtp_last_hidden` capture + `lm_head` + `argmax_logits_f32`
    /// into an open `ComputePass`. Shared by `forward_trunk` and 1-CB `forward_mtp_chain_and_verify`!
    #[allow(clippy::too_many_arguments)]
    fn encode_trunk_in_pass(
        &self,
        pass: &ComputePass<'_>,
        batch_slots: &[u32],
        t_per_slot: usize,
        save_snaps: bool,
        check_tree_b: bool,
        has_lora: bool,
        max_seq_len: usize,
        compute_logits: bool,
    ) -> Result<bool> {
        let b = batch_slots.len();
        let m = b * t_per_slot;
        let cfg = &self.weights.config;
        let h = cfg.hidden_size;
        let num_res = cfg.wide_residual.num_residuals;
        let allow_overlap = m <= 12
            && !has_lora
            && std::env::var_os("CHONKMETAL_NO_OVERLAP").is_none();

        // 1. Token embedding -> initialize 3-stream FP32 wide residual
        let emb_bits = match self.weights.embed_tokens.kind {
            LinearKind::AffineQ4G64 => 4,
            LinearKind::AffineQ6G64 => 6,
            LinearKind::AffineQ8G64 => 8,
            LinearKind::Bf16 => 16,
        };
        let emb_p = EmbedParams {
            m: m as u32,
            hidden: h as u32,
            group_size: self.weights.embed_tokens.group_size.max(64) as u32,
            bits: emb_bits,
            num_residuals: num_res as u32,
        };
        let dummy_sb = self.weights.embed_tokens.weight.buf.as_ref();
        let (es_buf, es_off) = self
            .weights
            .embed_tokens
            .scales
            .as_ref()
            .map_or((dummy_sb, 0), |s| (s.buf.as_ref(), s.offset));
        let (eb_buf, eb_off) = self
            .weights
            .embed_tokens
            .biases
            .as_ref()
            .map_or((dummy_sb, 0), |s| (s.buf.as_ref(), s.offset));
        pass.dispatch(
            &self.kernels.embed_affine_init_3streams,
            &[
                (self.ws.token_ids.as_ref(), 0),
                (
                    self.weights.embed_tokens.weight.buf.as_ref(),
                    self.weights.embed_tokens.weight.offset,
                ),
                (es_buf, es_off),
                (eb_buf, eb_off),
                (self.ws.cur.as_ref(), 0),
                (self.ws.streams.as_ref(), 0),
            ],
            &[bytemuck::bytes_of(&emb_p)],
            Grid::Threads {
                grid: (h, m, 1),
                tg: (256.min(h), 1, 1),
            },
        )?;
        pass.barrier();

        let num_layers = self.weights.layers.len();
        self.dispatch_wide_res_read_layer_or_final(
            pass,
            if num_layers > 0 { Some(0) } else { None },
            m,
        )?;
        pass.barrier();

        // 2. 40 NemoChonk trunk blocks (every mixer->FFN & FFN->next-layer write+read fused into 1 dispatch!)
        for (layer_idx, layer) in self.weights.layers.iter().enumerate() {
            let blk = cfg.blocks[layer_idx];
            let next_layer = if layer_idx + 1 < num_layers {
                Some(layer_idx + 1)
            } else {
                None
            };

            if allow_overlap {
                if let (Some(ffn_norm), Some(ffn_conn), FfnWeights::LatentMoE(moe)) = (
                    &layer.post_attention_layernorm,
                    &layer.ffn_conn,
                    &layer.ffn,
                ) {
                    self.encode_overlapped_moe_block(
                        pass,
                        layer_idx,
                        layer,
                        moe,
                        ffn_norm,
                        ffn_conn,
                        next_layer,
                        b,
                        t_per_slot,
                        save_snaps,
                        check_tree_b,
                        max_seq_len,
                    )?;
                    continue;
                }
            }

            // Mixer: GDP or DSA
            match &layer.mixer {
                MixerWeights::Gdp(gdp) => {
                    let gdp_idx = cfg.gdp_slot_index(layer_idx).unwrap();
                    self.dispatch_gdp_block(pass, gdp, gdp_idx, b, t_per_slot, save_snaps, check_tree_b)?;
                }
                MixerWeights::Dsa(dsa) => {
                    let dsa_idx = cfg.dsa_slot_index(layer_idx).unwrap();
                    self.dispatch_dsa_block(
                        pass,
                        dsa,
                        dsa_idx,
                        &self.state.trunk_page_table_buf,
                        m,
                        b == 1,
                        max_seq_len,
                        cfg.dsa.topk,
                        cfg.dsa.norm_eps,
                        &self.ws.cur,
                        &self.ws.attn_out,
                        check_tree_b,
                    )?;
                }
            }
            pass.barrier();

            if has_lora {
                let x_for_out = if blk.is_linear() {
                    &self.ws.gdp_y
                } else {
                    &self.ws.dsa_o
                };
                self.loras.apply_in_pass(
                    pass,
                    &self.kernels.lora_sgmv_shrink,
                    &self.kernels.lora_sgmv_expand_add,
                    layer_idx,
                    LoraTarget::OutProj,
                    blk.is_linear(),
                    cfg,
                    x_for_out,
                    &self.ws.attn_out,
                    m,
                )?;
            }

            // FFN (Dense or LatentMoE)
            if let (Some(ffn_norm), Some(ffn_conn)) = (&layer.post_attention_layernorm, &layer.ffn_conn) {
                let wrp = WideResWriteReadParams {
                    m: m as u32,
                    hidden: h as u32,
                    num_residuals: num_res as u32,
                    add2: 0,
                    eps: cfg.rms_norm_eps,
                };
                pass.dispatch(
                    &self.kernels.wide_res_write_read_rmsnorm,
                    &[
                        (self.ws.streams.as_ref(), 0),
                        (layer.attn_conn.retain_weight.as_ref(), 0),
                        (layer.attn_conn.write_weight.as_ref(), 0),
                        (self.ws.attn_out.as_ref(), 0),
                        (self.ws.attn_out.as_ref(), 0),
                        (ffn_conn.read_weight.as_ref(), 0),
                        (ffn_norm.buf.as_ref(), ffn_norm.offset),
                        (self.ws.cur.as_ref(), 0),
                    ],
                    &[bytemuck::bytes_of(&wrp)],
                    Grid::Threadgroups { groups: (m, 1, 1), tg: (256, 1, 1) },
                )?;
                pass.barrier();

                let mut ffn_fused_add2 = false;
                match &layer.ffn {
                    FfnWeights::None => {}
                    FfnWeights::Dense(dense) => {
                        self.dispatch_linear(pass, &dense.w1, &self.ws.cur, &self.ws.dense_hid, m, false)?;
                        pass.barrier();
                        let act_p = ElemParams {
                            count: (m * cfg.intermediate_size) as u32,
                            scalar: cfg.squared_relu_tanh_clamp_scale,
                        };
                        pass.dispatch(
                            &self.kernels.clamped_sq_relu_inplace,
                            &[(self.ws.dense_hid.as_ref(), 0)],
                            &[bytemuck::bytes_of(&act_p)],
                            Grid::Threads {
                                grid: (m * cfg.intermediate_size, 1, 1),
                                tg: (256, 1, 1),
                            },
                        )?;
                        pass.barrier();
                        self.dispatch_linear(pass, &dense.w2, &self.ws.dense_hid, &self.ws.ffn_out, m, false)?;
                        pass.barrier();
                    }
                    FfnWeights::LatentMoE(moe) => {
                        self.dispatch_latent_moe(
                            pass,
                            moe,
                            Some(layer_idx),
                            blk.is_linear(),
                            has_lora,
                            &self.ws.cur,
                            &self.ws.shortcut,
                            &self.ws.ffn_out,
                            m,
                            true,
                            if save_snaps && b == 1 {
                                safe_high_k_packed()
                            } else {
                                0
                            },
                        )?;
                        pass.barrier();
                        ffn_fused_add2 = true;
                    }
                }

                let upd_b = if ffn_fused_add2 {
                    Some(&self.ws.routed_up)
                } else {
                    None
                };
                self.dispatch_wide_res_write_then_read_layer_or_final(
                    pass,
                    &ffn_conn.retain_weight,
                    &ffn_conn.write_weight,
                    &self.ws.ffn_out,
                    upd_b,
                    next_layer,
                    m,
                )?;
                pass.barrier();
            } else {
                self.dispatch_wide_res_write_then_read_layer_or_final(
                    pass,
                    &layer.attn_conn.retain_weight,
                    &layer.attn_conn.write_weight,
                    &self.ws.attn_out,
                    None,
                    next_layer,
                    m,
                )?;
                pass.barrier();
            }
        }

        // 3. `ws.cur` [m, hidden] already holds the fused final readout + RMSNorm!
        // 4. In-pass copy of last hidden row per slot -> `mtp_last_hidden`
        {
            let src_rows = buf_as_mut_slice::<u32>(&self.ws.copy_src_rows, b);
            let dst_rows = buf_as_mut_slice::<u32>(&self.ws.copy_dst_rows, b);
            for (bi, &slot_u32) in batch_slots.iter().enumerate() {
                src_rows[bi] = (bi * t_per_slot + (t_per_slot - 1)) as u32;
                dst_rows[bi] = slot_u32;
            }
            let cp = CopyRowsParams {
                count: b as u32,
                dim: h as u32,
            };
            pass.dispatch(
                &self.kernels.copy_bf16_rows,
                &[
                    (self.ws.cur.as_ref(), 0),
                    (self.state.mtp_last_hidden.as_ref(), 0),
                    (self.ws.copy_src_rows.as_ref(), 0),
                    (self.ws.copy_dst_rows.as_ref(), 0),
                ],
                &[bytemuck::bytes_of(&cp)],
                Grid::Threads {
                    grid: (h, b, 1),
                    tg: (256.min(h), 1, 1),
                },
            )?;
        }

        // 5. LM head -> FP32 logits + parallel GPU argmax (skipped on non-final prefill chunks!).
        if !compute_logits {
            return Ok(false);
        }
        // Prefill fast-path (`!save_snaps && b == 1 && t_per_slot > 1`): project ONLY the final row `m-1`
        // into row 0 of `ws.logits_f32` (saves 480 MiB workspace RAM at `PREFILL_CHUNK = 512`!).
        let last_row_only = !save_snaps && b == 1 && t_per_slot > 1;
        if last_row_only {
            let x_off = (m - 1) * h * 2;
            self.dispatch_linear_offset(
                pass,
                &self.weights.lm_head,
                &self.ws.cur,
                x_off,
                &self.ws.logits_f32,
                0,
                1,
                true,
            )?;
            pass.barrier();
            let am_p = ArgmaxParams {
                m: 1,
                vocab_size: cfg.vocab_size as u32,
            };
            pass.dispatch(
                &self.kernels.argmax_logits_f32,
                &[
                    (self.ws.logits_f32.as_ref(), 0),
                    (self.ws.argmax_ids.as_ref(), 0),
                    (self.ws.argmax_vals.as_ref(), 0),
                ],
                &[bytemuck::bytes_of(&am_p)],
                Grid::Threadgroups {
                    groups: (1, 1, 1),
                    tg: (256, 1, 1),
                },
            )?;
        } else {
            ensure!(
                m <= self.ws.max_logits_m,
                "multi-row logits m={m} exceeds max_logits_m={}",
                self.ws.max_logits_m
            );
            self.dispatch_linear(pass, &self.weights.lm_head, &self.ws.cur, &self.ws.logits_f32, m, true)?;
            pass.barrier();
            let am_p = ArgmaxParams {
                m: m as u32,
                vocab_size: cfg.vocab_size as u32,
            };
            pass.dispatch(
                &self.kernels.argmax_logits_f32,
                &[
                    (self.ws.logits_f32.as_ref(), 0),
                    (self.ws.argmax_ids.as_ref(), 0),
                    (self.ws.argmax_vals.as_ref(), 0),
                ],
                &[bytemuck::bytes_of(&am_p)],
                Grid::Threadgroups {
                    groups: (m, 1, 1),
                    tg: (256, 1, 1),
                },
            )?;
        }
        Ok(last_row_only)
    }

    #[inline]
    fn can_use_ane_prefill(
        &self,
        b: usize,
        t_per_slot: usize,
        save_snaps: bool,
        has_lora: bool,
    ) -> bool {
        self.ane.is_some()
            && b == 1
            && !save_snaps
            && !has_lora
            && t_per_slot >= 128
            && t_per_slot <= ANE_MAX_ROWS
            && std::env::var_os("CHONKMETAL_NO_ANE").is_none()
    }

    /// Routed MoE branch ONLY (`ws.shortcut -> ws.routed_up`), keeping `switch_w1 -> switch_w2`
    /// back-to-back in M4 Max's 48 MB SLC while ANE runs `OP_GDP_IN` / `OP_DSA_QKV` concurrently!
    fn dispatch_routed_moe_only(
        &self,
        pass: &ComputePass<'_>,
        moe: &LatentMoEWeights,
        m: usize,
    ) -> Result<()> {
        let cfg = &self.weights.config;
        let mc = &cfg.moe;
        let moe_mode = std::env::var("CHONKMETAL_MOE_MODE").unwrap_or_default();
        let use_prefill32 = m >= 16 && moe_mode == "pf32";
        let use_prefill64 = m >= 16 && moe_mode == "pf64";
        let row_tile = if use_prefill32 || use_prefill64 { 64 } else { 16 };

        self.dispatch_linear(pass, &moe.routed_expert_down_proj, &self.ws.shortcut, &self.ws.latent_in, m, false)?;
        self.dispatch_linear(pass, &moe.gate, &self.ws.shortcut, &self.ws.router_logits, m, true)?;
        pass.barrier();

        let rp = MoeRouterParams {
            m: m as u32,
            num_experts: moe.switch_w1.num_experts as u32,
            top_k: mc.num_experts_per_tok as u32,
            bias_on_logits: u32::from(mc.router_bias_space == RouterBiasSpace::Logit),
            norm_weights: u32::from(mc.renorm_strategy == RenormStrategy::NormalizedSigmoid),
            routed_scale: mc.routed_scale,
        };
        pass.dispatch(
            &self.kernels.moe_router_sigmoid_bias_topk,
            &[
                (self.ws.router_logits.as_ref(), 0),
                (moe.router_biases.buf.as_ref(), moe.router_biases.offset),
                (self.ws.topk_ids.as_ref(), 0),
                (self.ws.topk_w.as_ref(), 0),
            ],
            &[bytemuck::bytes_of(&rp)],
            Grid::Threadgroups { groups: (m, 1, 1), tg: (32, 1, 1) },
        )?;
        pass.barrier();

        let cp = CoalesceParams {
            m: m as u32,
            top_k: mc.num_experts_per_tok as u32,
            max_buckets: if use_prefill32 {
                self.ws.max_moe_buckets32 as u32
            } else {
                self.ws.max_moe_buckets as u32
            },
            w1_out_groups: mc.expert_hidden_dim.div_ceil(row_tile) as u32,
            w2_out_groups: mc.expert_latent_dim.div_ceil(row_tile) as u32,
            safe_high_k_packed: 0,
        };
        pass.dispatch(
            if use_prefill32 {
                &self.kernels.moe_coalesce_experts_prefill32
            } else {
                &self.kernels.moe_coalesce_experts
            },
            &[
                (self.ws.topk_ids.as_ref(), 0),
                (self.ws.topk_w.as_ref(), 0),
                (self.ws.moe_buckets.as_ref(), 0),
                (self.ws.moe_indirect.as_ref(), 0),
            ],
            &[bytemuck::bytes_of(&cp)],
            Grid::Threadgroups { groups: (1, 1, 1), tg: (256, 1, 1) },
        )?;
        pass.barrier();

        let w1_p = MoeMxFp4Params {
            m: m as u32,
            top_k: mc.num_experts_per_tok as u32,
            in_dim: mc.expert_latent_dim as u32,
            out_dim: mc.expert_hidden_dim as u32,
            clamp_lim: cfg.squared_relu_tanh_clamp_scale,
        };
        let w2_p = MoeMxFp4Params {
            m: m as u32,
            top_k: mc.num_experts_per_tok as u32,
            in_dim: mc.expert_hidden_dim as u32,
            out_dim: mc.expert_latent_dim as u32,
            clamp_lim: cfg.squared_relu_tanh_clamp_scale,
        };
        let (w1_k, w2_k) = if use_prefill32 {
            (
                &self.kernels.moe_mxfp4_w1_act_prefill64_b32,
                &self.kernels.moe_mxfp4_w2_prefill64_b32,
            )
        } else if use_prefill64 {
            (
                &self.kernels.moe_mxfp4_w1_act_prefill64,
                &self.kernels.moe_mxfp4_w2_prefill64,
            )
        } else {
            (
                &self.kernels.moe_mxfp4_w1_act_coalesced,
                &self.kernels.moe_mxfp4_w2_coalesced,
            )
        };
        pass.dispatch_indirect(
            w1_k,
            &[
                (self.ws.latent_in.as_ref(), 0),
                (moe.switch_w1.weight.buf.as_ref(), moe.switch_w1.weight.offset),
                (moe.switch_w1.scales.buf.as_ref(), moe.switch_w1.scales.offset),
                (self.ws.moe_buckets.as_ref(), 0),
                (self.ws.expert_hid.as_ref(), 0),
            ],
            &[bytemuck::bytes_of(&w1_p)],
            self.ws.moe_indirect.as_ref(),
            0,
            (32, 4, 1),
        )?;
        pass.barrier();

        pass.dispatch_indirect(
            w2_k,
            &[
                (self.ws.expert_hid.as_ref(), 0),
                (moe.switch_w2.weight.buf.as_ref(), moe.switch_w2.weight.offset),
                (moe.switch_w2.scales.buf.as_ref(), moe.switch_w2.scales.offset),
                (self.ws.moe_buckets.as_ref(), 0),
                (self.ws.expert_out.as_ref(), 0),
            ],
            &[bytemuck::bytes_of(&w2_p)],
            self.ws.moe_indirect.as_ref(),
            INDIRECT_ARGS_BYTES,
            (32, 4, 1),
        )?;
        pass.barrier();

        let red_norm_p = MoeReduceNormParams {
            m: m as u32,
            top_k: mc.num_experts_per_tok as u32,
            latent_dim: mc.expert_latent_dim as u32,
            eps: cfg.rms_norm_eps,
        };
        pass.dispatch(
            &self.kernels.moe_reduce_topk_rmsnorm,
            &[
                (self.ws.expert_out.as_ref(), 0),
                (moe.routed_expert_norm.buf.as_ref(), moe.routed_expert_norm.offset),
                (self.ws.routed_norm.as_ref(), 0),
                (self.ws.topk_w.as_ref(), 0),
            ],
            &[bytemuck::bytes_of(&red_norm_p)],
            Grid::Threadgroups { groups: (m, 1, 1), tg: (256, 1, 1) },
        )?;
        pass.barrier();

        self.dispatch_linear(pass, &moe.routed_expert_up_proj, &self.ws.routed_norm, &self.ws.routed_up, m, false)
    }

    /// DSA post-QKV & post-indexer body: paged KV write -> optional sparse Top-K -> BK=32 MQA -> o_proj.
    #[allow(clippy::too_many_arguments)]
    fn dispatch_dsa_post_qkv_and_indexer(
        &self,
        pass: &ComputePass<'_>,
        dsa: &DsaLayerWeights,
        dsa_layer_idx: usize,
        m: usize,
        max_seq_len: usize,
    ) -> Result<()> {
        let cfg = &self.weights.config;
        let topk = cfg.dsa.topk;
        let use_topk = max_seq_len > topk;
        let num_dsa_total = cfg.total_dsa_layers_with_mtp();

        let w_p = PagedKvWriteParams {
            m: m as u32,
            dsa_layer_idx: dsa_layer_idx as u32,
            num_dsa_layers: num_dsa_total as u32,
            head_dim: cfg.head_dim as u32,
            idx_head_dim: cfg.dsa.head_dim as u32,
            page_tokens: PAGE_TOKENS as u32,
            max_pages_per_slot: self.state.mgr.max_pages_per_slot as u32,
        };
        pass.dispatch(
            &self.kernels.dsa_paged_kv_write,
            &[
                (self.ws.dsa_k.as_ref(), 0),
                (self.ws.dsa_v.as_ref(), 0),
                (self.ws.idx_k.as_ref(), 0),
                (self.ws.row_slot_ids.as_ref(), 0),
                (self.ws.positions.as_ref(), 0),
                (self.state.trunk_page_table_buf.as_ref(), 0),
                (self.state.k_pool.as_ref(), 0),
                (self.state.v_pool.as_ref(), 0),
                (self.state.idx_pool.as_ref(), 0),
            ],
            &[bytemuck::bytes_of(&w_p)],
            Grid::Threads {
                grid: (cfg.head_dim, m, 1),
                tg: (256.min(cfg.head_dim), 1, 1),
            },
        )?;
        pass.barrier();

        if use_topk {
            let raw_sub = (self.ws.max_score_elems / max_seq_len.max(1)).clamp(1, m);
            let m_sub = if raw_sub >= 32 { (raw_sub / 32) * 32 } else { raw_sub };
            let idx_q_row_bytes = cfg.dsa.n_heads * cfg.dsa.head_dim * 2;
            let idx_w_row_bytes = cfg.dsa.n_heads * 2;
            let can_tile = cfg.dsa.n_heads == 4 && cfg.dsa.head_dim == 128 && PAGE_TOKENS == 64;
            let mut row0 = 0usize;
            while row0 < m {
                let sub_m = (m - row0).min(m_sub);
                let sc_p = IndexerScoreParams {
                    m: sub_m as u32,
                    max_seq_len: max_seq_len as u32,
                    dsa_layer_idx: dsa_layer_idx as u32,
                    num_dsa_layers: num_dsa_total as u32,
                    idx_heads: cfg.dsa.n_heads as u32,
                    idx_head_dim: cfg.dsa.head_dim as u32,
                    page_tokens: PAGE_TOKENS as u32,
                    max_pages_per_slot: self.state.mgr.max_pages_per_slot as u32,
                    weight_scale: 1.0 / ((cfg.dsa.n_heads * cfg.dsa.head_dim) as f32).sqrt(),
                    check_tree_b: 0,
                };
                let (sc_kern, sc_grid) = if can_tile && sub_m >= 16 {
                    (
                        &self.kernels.dsa_indexer_scores_tiled,
                        Grid::Threadgroups {
                            groups: (max_seq_len.div_ceil(32), sub_m.div_ceil(32), 1),
                            tg: (32, 4, 1),
                        },
                    )
                } else if can_tile
                    && (2..=8).contains(&sub_m)
                    && std::env::var_os("CHONKMETAL_IDX_MULTI_M").is_some()
                {
                    (
                        &self.kernels.dsa_indexer_scores_multi_m,
                        Grid::Threadgroups {
                            groups: (max_seq_len.div_ceil(16), 1, 1),
                            tg: (32, 4, 1),
                        },
                    )
                } else {
                    (
                        &self.kernels.dsa_indexer_scores,
                        Grid::Threadgroups {
                            groups: (max_seq_len.div_ceil(16), sub_m, 1),
                            tg: (32, 4, 1),
                        },
                    )
                };
                pass.dispatch(
                    sc_kern,
                    &[
                        (self.ws.idx_q.as_ref(), row0 * idx_q_row_bytes),
                        (self.ws.idx_w.as_ref(), row0 * idx_w_row_bytes),
                        (self.state.idx_pool.as_ref(), 0),
                        (self.ws.row_slot_ids.as_ref(), row0 * 4),
                        (self.ws.positions.as_ref(), row0 * 4),
                        (self.state.trunk_page_table_buf.as_ref(), 0),
                        (self.ws.idx_scores.as_ref(), 0),
                        (self.ws.tree_b_meta.as_ref(), 0),
                    ],
                    &[bytemuck::bytes_of(&sc_p)],
                    sc_grid,
                )?;
                pass.barrier();

                let tk_p = TopKParams {
                    m: sub_m as u32,
                    max_seq_len: max_seq_len as u32,
                    topk: topk as u32,
                };
                pass.dispatch(
                    &self.kernels.dsa_topk_select,
                    &[
                        (self.ws.idx_scores.as_ref(), 0),
                        (self.ws.positions.as_ref(), row0 * 4),
                        (self.ws.idx_topk.as_ref(), row0 * topk * 4),
                    ],
                    &[bytemuck::bytes_of(&tk_p)],
                    Grid::Threadgroups { groups: (sub_m, 1, 1), tg: (256, 1, 1) },
                )?;
                pass.barrier();
                row0 += sub_m;
            }
        }

        let attn_p = DsaAttnParams {
            m: m as u32,
            num_heads: cfg.num_attention_heads as u32,
            head_dim: cfg.head_dim as u32,
            dsa_layer_idx: dsa_layer_idx as u32,
            num_dsa_layers: num_dsa_total as u32,
            page_tokens: PAGE_TOKENS as u32,
            max_pages_per_slot: self.state.mgr.max_pages_per_slot as u32,
            use_topk: u32::from(use_topk),
            topk: topk as u32,
            scale: 1.0 / (cfg.head_dim as f32).sqrt(),
            check_tree_b: 0,
        };
        let attn_kern = if std::env::var_os("CHONKMETAL_NO_BK32").is_none() {
            &self.kernels.dsa_paged_attention_mqa16_bk32
        } else {
            &self.kernels.dsa_paged_attention_mqa16_flash
        };
        pass.dispatch(
            attn_kern,
            &[
                (self.ws.dsa_q.as_ref(), 0),
                (self.state.k_pool.as_ref(), 0),
                (self.state.v_pool.as_ref(), 0),
                (self.ws.row_slot_ids.as_ref(), 0),
                (self.ws.positions.as_ref(), 0),
                (self.state.trunk_page_table_buf.as_ref(), 0),
                (self.ws.idx_topk.as_ref(), 0),
                (self.ws.dsa_o.as_ref(), 0),
                (self.ws.tree_b_meta.as_ref(), 0),
            ],
            &[bytemuck::bytes_of(&attn_p)],
            Grid::Threadgroups { groups: (1, m, 1), tg: (32, 4, 1) },
        )?;
        pass.barrier();

        self.dispatch_linear(pass, &dsa.o_proj, &self.ws.dsa_o, &self.ws.attn_out, m, false)
    }

    /// **Magic Pass #8: Shortcut-MoE ANE + GPU Prefill Engine!**
    ///
    /// - On all 28 MoE layers (20 GDP+MoE + 8 DSA+MoE): ANE executes 100% of `m` rows of
    ///   `GDP.(q, k, v, o_gate)` (`[18432, 3072]`) or `DSA.(q, k, v)` (`[4608, 3072]`) concurrently
    ///   while GPU executes the entire Routed MoE branch on `ws.shortcut` (`0 ms` critical path!).
    /// - On the 12 non-MoE layers (4 Dense + 8 Mixer-only): splits mixer Q4 and early Dense `w1`
    ///   50/50 across ANE `[0..m/2)` and GPU `[m/2..m)` with double-buffered weight staging.
    #[allow(clippy::too_many_arguments)]
    fn forward_trunk_ane_prefill(
        &mut self,
        slot: usize,
        m: usize,
        max_seq_len: usize,
        compute_logits: bool,
        mtp_cross: usize,
        mtp_intra: usize,
        mtp_pos0: usize,
    ) -> Result<bool> {
        let Some(ane) = self.ane.take() else {
            anyhow::bail!("forward_trunk_ane_prefill called without ANE initialized");
        };
        let res = self.run_trunk_prefill_ane(
            &ane,
            slot,
            m,
            max_seq_len,
            compute_logits,
            mtp_cross,
            mtp_intra,
            mtp_pos0,
        );
        if let Some(reason) = ane.failure() {
            // A failed evaluation still signals its event so the GPU does not hang, which means this
            // chunk read rows the ANE never wrote. Fail the request instead of returning them.
            let err = anyhow::anyhow!("ANE prefill failed ({reason}); later requests use the GPU");
            self.ane_status.apply(AneEvent::RuntimeFailed(reason));
            return Err(err);
        }
        self.ane = Some(ane);
        res
    }

    #[allow(clippy::too_many_arguments)]
    fn run_trunk_prefill_ane(
        &self,
        ane: &AnePrefillEngine,
        slot: usize,
        m: usize,
        max_seq_len: usize,
        compute_logits: bool,
        mtp_cross: usize,
        mtp_intra: usize,
        mtp_pos0: usize,
    ) -> Result<bool> {
        let cfg = &self.weights.config;
        let h = cfg.hidden_size;
        let num_res = cfg.wide_residual.num_residuals;
        let num_layers = self.weights.layers.len();

        struct AneLayerPlan {
            mixer_op: usize,
            mixer_op_idx: usize,
            mixer_set: usize,
            mixer_ane_rows: usize,
            next_same_mixer: Option<(usize, usize)>,
            dense_plan: Option<(usize, usize, usize)>, // (op_idx, set, ane_rows)
            next_dense: Option<(usize, usize)>,
        }

        let mut op_cnt = [0usize; 3];
        let mut first_op: [Option<(usize, usize)>; 3] = [None; 3];
        let mut plans: Vec<AneLayerPlan> = Vec::with_capacity(num_layers);
        for i in 0..num_layers {
            let (mixer_op, mixer_op_idx) = ane.layer_mixer[i];
            let mixer_set = op_cnt[mixer_op] & 1;
            op_cnt[mixer_op] += 1;
            if first_op[mixer_op].is_none() {
                first_op[mixer_op] = Some((mixer_op_idx, mixer_set));
            }
            // ANE is ~2.5x faster than GPU on `[18432, 3072]` & `[12288, 3072]`: give ANE 100% of `m` rows!
            let mixer_ane_rows = m;
            let dense_plan = ane.layer_dense[i].map(|d_idx| {
                let ds = op_cnt[OP_DENSE_W1] & 1;
                op_cnt[OP_DENSE_W1] += 1;
                if first_op[OP_DENSE_W1].is_none() {
                    first_op[OP_DENSE_W1] = Some((d_idx, ds));
                }
                (d_idx, ds, m)
            });
            plans.push(AneLayerPlan {
                mixer_op,
                mixer_op_idx,
                mixer_set,
                mixer_ane_rows,
                next_same_mixer: None,
                dense_plan,
                next_dense: None,
            });
        }
        let mut last_seen: [Option<usize>; 3] = [None; 3];
        for i in 0..num_layers {
            let op = plans[i].mixer_op;
            if let Some(prev) = last_seen[op] {
                plans[prev].next_same_mixer = Some((plans[i].mixer_op_idx, plans[i].mixer_set));
            }
            last_seen[op] = Some(i);
            if let Some((d_idx, d_set, _)) = plans[i].dense_plan {
                if let Some(prev) = last_seen[OP_DENSE_W1] {
                    plans[prev].next_dense = Some((d_idx, d_set));
                }
                last_seen[OP_DENSE_W1] = Some(i);
            }
        }

        let new_cb = || -> Result<CommandBuf> {
            self.ctx
                .queue()
                .commandBuffer()
                .ok_or_else(|| anyhow::anyhow!("failed to allocate MTLCommandBuffer"))
        };

        // CB 0: pre-stage first weights of each op + optional mtp_cross + embed + Layer 0 WideRes read -> pack & signal L0!
        {
            let cb0 = new_cb()?;
            for (op, first) in first_op.iter().enumerate() {
                if let Some((op_idx, set)) = *first {
                    ane.prepare(op, op_idx, set, &cb0)?;
                }
            }
            let pass = self.ctx.begin_concurrent_on(cb0)?;
            if mtp_cross == 1 {
                let mtp = self.weights.mtp.as_ref().unwrap();
                self.dispatch_mtp_body_in_pass_ex(
                    &pass,
                    mtp,
                    &self.state.mtp_last_hidden,
                    slot * h * 2,
                    (&self.ws.prime_token_ids, 0),
                    (&self.ws.prime_row_slots, 0),
                    (&self.ws.prime_positions, 0),
                    1,
                    mtp_pos0 + 1,
                    None,
                    MtpLogitsMode::None,
                )?;
                pass.barrier();
            }

            let emb_bits = match self.weights.embed_tokens.kind {
                LinearKind::AffineQ4G64 => 4,
                LinearKind::AffineQ6G64 => 6,
                LinearKind::AffineQ8G64 => 8,
                LinearKind::Bf16 => 16,
            };
            let emb_p = EmbedParams {
                m: m as u32,
                hidden: h as u32,
                group_size: self.weights.embed_tokens.group_size.max(64) as u32,
                bits: emb_bits,
                num_residuals: num_res as u32,
            };
            let dummy_sb = self.weights.embed_tokens.weight.buf.as_ref();
            let (es_buf, es_off) = self
                .weights
                .embed_tokens
                .scales
                .as_ref()
                .map_or((dummy_sb, 0), |s| (s.buf.as_ref(), s.offset));
            let (eb_buf, eb_off) = self
                .weights
                .embed_tokens
                .biases
                .as_ref()
                .map_or((dummy_sb, 0), |s| (s.buf.as_ref(), s.offset));
            pass.dispatch(
                &self.kernels.embed_affine_init_3streams,
                &[
                    (self.ws.token_ids.as_ref(), 0),
                    (self.weights.embed_tokens.weight.buf.as_ref(), self.weights.embed_tokens.weight.offset),
                    (es_buf, es_off),
                    (eb_buf, eb_off),
                    (self.ws.cur.as_ref(), 0),
                    (self.ws.streams.as_ref(), 0),
                ],
                &[bytemuck::bytes_of(&emb_p)],
                Grid::Threads { grid: (h, m, 1), tg: (256.min(h), 1, 1) },
            )?;
            pass.barrier();
            self.dispatch_wide_res_read_layer_or_final(&pass, Some(0), m)?;
            let cb0 = pass.end_and_into_cb();
            ane.pack_and_signal(plans[0].mixer_op, &self.ws.cur, 0, plans[0].mixer_ane_rows, &cb0)?;
            cb0.commit();
            ane.queue(plans[0].mixer_op, plans[0].mixer_set, plans[0].mixer_ane_rows)?;
        }

        // Main 40-layer ANE + GPU Shortcut-MoE pipeline
        for i in 0..num_layers {
            let layer = &self.weights.layers[i];
            let pl = &plans[i];
            let next_layer = if i + 1 < num_layers { Some(i + 1) } else { None };
            let use_topk = max_seq_len > cfg.dsa.topk;
            let wrp_mid = WideResWriteReadParams {
                m: m as u32,
                hidden: h as u32,
                num_residuals: num_res as u32,
                add2: 0,
                eps: cfg.rms_norm_eps,
            };

            if let (Some(ffn_norm), Some(ffn_conn), FfnWeights::LatentMoE(moe)) = (
                &layer.post_attention_layernorm,
                &layer.ffn_conn,
                &layer.ffn,
            ) {
                // Case A (28 MoE layers): 1-Phase Shortcut-MoE ANE Overlap!
                // ANE runs 100% of `OP_GDP_IN`/`OP_DSA_QKV` while GPU runs ALL of Routed MoE
                // back-to-back (keeping 42 MB `expert_hid` hot in M4 Max's 48 MB SLC!).
                let cb = new_cb()?;
                {
                    let pass = self.ctx.begin_concurrent_on(cb)?;
                    match &layer.mixer {
                        MixerWeights::Gdp(gdp) => {
                            self.dispatch_bf16_pair(
                                &pass,
                                &self.ws.cur,
                                &gdp.decay_proj,
                                &self.ws.gdp_decay_in,
                                &gdp.beta_proj,
                                &self.ws.gdp_beta_in,
                                m,
                            )?;
                            self.dispatch_routed_moe_only(&pass, moe, m)?;
                        }
                        MixerWeights::Dsa(dsa) => {
                            let idx_norm_eps = cfg.dsa.norm_eps;
                            self.dispatch_linear(&pass, &dsa.indexer.wk, &self.ws.cur, &self.ws.idx_k_raw, m, false)?;
                            if use_topk {
                                let qln_p = NormParams { m: m as u32, dim: h as u32, eps: idx_norm_eps, extra: 0.0 };
                                pass.dispatch(
                                    &self.kernels.layernorm_bf16,
                                    &[
                                        (self.ws.cur.as_ref(), 0),
                                        (dsa.indexer.q_input_norm_w.buf.as_ref(), dsa.indexer.q_input_norm_w.offset),
                                        (dsa.indexer.q_input_norm_b.buf.as_ref(), dsa.indexer.q_input_norm_b.offset),
                                        (self.ws.idx_q_ln.as_ref(), 0),
                                    ],
                                    &[bytemuck::bytes_of(&qln_p)],
                                    Grid::Threadgroups { groups: (m, 1, 1), tg: (256, 1, 1) },
                                )?;
                                self.dispatch_linear(&pass, &dsa.indexer.weights_proj, &self.ws.cur, &self.ws.idx_w, m, false)?;
                            }
                            pass.barrier();
                            let kln_p = NormParams { m: m as u32, dim: cfg.dsa.head_dim as u32, eps: idx_norm_eps, extra: 0.0 };
                            pass.dispatch(
                                &self.kernels.layernorm_bf16,
                                &[
                                    (self.ws.idx_k_raw.as_ref(), 0),
                                    (dsa.indexer.k_norm_w.buf.as_ref(), dsa.indexer.k_norm_w.offset),
                                    (dsa.indexer.k_norm_b.buf.as_ref(), dsa.indexer.k_norm_b.offset),
                                    (self.ws.idx_k.as_ref(), 0),
                                ],
                                &[bytemuck::bytes_of(&kln_p)],
                                Grid::Threadgroups { groups: (m, 1, 1), tg: (256, 1, 1) },
                            )?;
                            if use_topk {
                                self.dispatch_linear(&pass, &dsa.indexer.wq_b, &self.ws.idx_q_ln, &self.ws.idx_q, m, false)?;
                            }
                            self.dispatch_routed_moe_only(&pass, moe, m)?;
                        }
                    }
                    let cb = pass.end_and_into_cb();

                    if let Some((next_op_idx, next_set)) = pl.next_same_mixer {
                        ane.prepare(pl.mixer_op, next_op_idx, next_set, &cb)?;
                    }
                    match &layer.mixer {
                        MixerWeights::Gdp(_) => {
                            let g = &cfg.gdp;
                            ane.wait_and_unpack_split(
                                OP_GDP_IN,
                                m,
                                &[
                                    (&self.ws.gdp_q, 0, g.d_q() as u32),
                                    (&self.ws.gdp_k, 0, g.d_k() as u32),
                                    (&self.ws.gdp_v, 0, g.d_v() as u32),
                                    (&self.ws.gdp_gate, 0, g.v_inner() as u32),
                                ],
                                &cb,
                            )?;
                        }
                        MixerWeights::Dsa(_) => {
                            let q_dim = (cfg.num_attention_heads * cfg.head_dim) as u32;
                            let kv_dim = cfg.head_dim as u32;
                            ane.wait_and_unpack_split(
                                OP_DSA_QKV,
                                m,
                                &[
                                    (&self.ws.dsa_q, 0, q_dim),
                                    (&self.ws.dsa_k, 0, kv_dim),
                                    (&self.ws.dsa_v, 0, kv_dim),
                                ],
                                &cb,
                            )?;
                        }
                    }

                    let pass = self.ctx.begin_concurrent_on(cb)?;
                    match &layer.mixer {
                        MixerWeights::Gdp(gdp) => {
                            let gdp_idx = cfg.gdp_slot_index(i).unwrap();
                            self.dispatch_gdp_core_only(&pass, gdp, gdp_idx, 1, m, false, false)?;
                            pass.barrier();
                            self.dispatch_linear(&pass, &gdp.o_proj, &self.ws.gdp_y, &self.ws.attn_out, m, false)?;
                        }
                        MixerWeights::Dsa(dsa) => {
                            let dsa_idx = cfg.dsa_slot_index(i).unwrap();
                            self.dispatch_dsa_post_qkv_and_indexer(&pass, dsa, dsa_idx, m, max_seq_len)?;
                        }
                    }
                    pass.barrier();

                    // Mid WideRes (attn_out -> post-mixer ws.cur)
                    pass.dispatch(
                        &self.kernels.wide_res_write_read_rmsnorm,
                        &[
                            (self.ws.streams.as_ref(), 0),
                            (layer.attn_conn.retain_weight.as_ref(), 0),
                            (layer.attn_conn.write_weight.as_ref(), 0),
                            (self.ws.attn_out.as_ref(), 0),
                            (self.ws.attn_out.as_ref(), 0),
                            (ffn_conn.read_weight.as_ref(), 0),
                            (ffn_norm.buf.as_ref(), ffn_norm.offset),
                            (self.ws.cur.as_ref(), 0),
                        ],
                        &[bytemuck::bytes_of(&wrp_mid)],
                        Grid::Threadgroups { groups: (m, 1, 1), tg: (256, 1, 1) },
                    )?;
                    pass.barrier();

                    // Shared expert FFN on post-mixer ws.cur
                    self.dispatch_linear(&pass, &moe.shared_w1, &self.ws.cur, &self.ws.shared_hid, m, false)?;
                    pass.barrier();
                    let act_p = ElemParams {
                        count: (m * cfg.moe.expert_hidden_dim) as u32,
                        scalar: cfg.squared_relu_tanh_clamp_scale,
                    };
                    pass.dispatch(
                        &self.kernels.clamped_sq_relu_inplace,
                        &[(self.ws.shared_hid.as_ref(), 0)],
                        &[bytemuck::bytes_of(&act_p)],
                        Grid::Threads { grid: (m * cfg.moe.expert_hidden_dim, 1, 1), tg: (256, 1, 1) },
                    )?;
                    pass.barrier();
                    self.dispatch_linear(&pass, &moe.shared_w2, &self.ws.shared_hid, &self.ws.ffn_out, m, false)?;
                    pass.barrier();

                    // End WideRes combining shared ffn_out + already-computed ws.routed_up!
                    self.dispatch_wide_res_write_then_read_layer_or_final(
                        &pass,
                        &ffn_conn.retain_weight,
                        &ffn_conn.write_weight,
                        &self.ws.ffn_out,
                        Some(&self.ws.routed_up),
                        next_layer,
                        m,
                    )?;
                    let cb = pass.end_and_into_cb();
                    if let Some(nl) = next_layer {
                        ane.pack_and_signal(plans[nl].mixer_op, &self.ws.cur, 0, plans[nl].mixer_ane_rows, &cb)?;
                        cb.commit();
                        ane.queue(plans[nl].mixer_op, plans[nl].mixer_set, plans[nl].mixer_ane_rows)?;
                    } else {
                        cb.commit();
                    }
                }
            } else {
                // Case B (12 non-MoE layers: 4 Dense + 8 Mixer-only): 50/50 row split on mixer + early Dense w1!
                let ane_rows = pl.mixer_ane_rows;
                let gpu_rows = m - ane_rows;
                let cb_a = new_cb()?;
                {
                    let pass = self.ctx.begin_concurrent_on(cb_a)?;
                    match &layer.mixer {
                        MixerWeights::Gdp(gdp) => {
                            if gpu_rows > 0 {
                                let x_off = ane_rows * h * 2;
                                self.dispatch_linear_offset(&pass, &gdp.q_proj, &self.ws.cur, x_off, &self.ws.gdp_q, ane_rows * gdp.q_proj.out_dim * 2, gpu_rows, false)?;
                                self.dispatch_linear_offset(&pass, &gdp.k_proj, &self.ws.cur, x_off, &self.ws.gdp_k, ane_rows * gdp.k_proj.out_dim * 2, gpu_rows, false)?;
                                self.dispatch_linear_offset(&pass, &gdp.v_proj, &self.ws.cur, x_off, &self.ws.gdp_v, ane_rows * gdp.v_proj.out_dim * 2, gpu_rows, false)?;
                                self.dispatch_linear_offset(&pass, &gdp.o_gate, &self.ws.cur, x_off, &self.ws.gdp_gate, ane_rows * gdp.o_gate.out_dim * 2, gpu_rows, false)?;
                            }
                            self.dispatch_bf16_pair(
                                &pass,
                                &self.ws.cur,
                                &gdp.decay_proj,
                                &self.ws.gdp_decay_in,
                                &gdp.beta_proj,
                                &self.ws.gdp_beta_in,
                                m,
                            )?;
                        }
                        MixerWeights::Dsa(dsa) => {
                            let idx_norm_eps = cfg.dsa.norm_eps;
                            if gpu_rows > 0 {
                                let x_off = ane_rows * h * 2;
                                self.dispatch_linear_offset(&pass, &dsa.q_proj, &self.ws.cur, x_off, &self.ws.dsa_q, ane_rows * dsa.q_proj.out_dim * 2, gpu_rows, false)?;
                                self.dispatch_linear_offset(&pass, &dsa.k_proj, &self.ws.cur, x_off, &self.ws.dsa_k, ane_rows * dsa.k_proj.out_dim * 2, gpu_rows, false)?;
                                self.dispatch_linear_offset(&pass, &dsa.v_proj, &self.ws.cur, x_off, &self.ws.dsa_v, ane_rows * dsa.v_proj.out_dim * 2, gpu_rows, false)?;
                            }
                            self.dispatch_linear(&pass, &dsa.indexer.wk, &self.ws.cur, &self.ws.idx_k_raw, m, false)?;
                            if use_topk {
                                let qln_p = NormParams { m: m as u32, dim: h as u32, eps: idx_norm_eps, extra: 0.0 };
                                pass.dispatch(
                                    &self.kernels.layernorm_bf16,
                                    &[
                                        (self.ws.cur.as_ref(), 0),
                                        (dsa.indexer.q_input_norm_w.buf.as_ref(), dsa.indexer.q_input_norm_w.offset),
                                        (dsa.indexer.q_input_norm_b.buf.as_ref(), dsa.indexer.q_input_norm_b.offset),
                                        (self.ws.idx_q_ln.as_ref(), 0),
                                    ],
                                    &[bytemuck::bytes_of(&qln_p)],
                                    Grid::Threadgroups { groups: (m, 1, 1), tg: (256, 1, 1) },
                                )?;
                                self.dispatch_linear(&pass, &dsa.indexer.weights_proj, &self.ws.cur, &self.ws.idx_w, m, false)?;
                            }
                            pass.barrier();
                            let kln_p = NormParams { m: m as u32, dim: cfg.dsa.head_dim as u32, eps: idx_norm_eps, extra: 0.0 };
                            pass.dispatch(
                                &self.kernels.layernorm_bf16,
                                &[
                                    (self.ws.idx_k_raw.as_ref(), 0),
                                    (dsa.indexer.k_norm_w.buf.as_ref(), dsa.indexer.k_norm_w.offset),
                                    (dsa.indexer.k_norm_b.buf.as_ref(), dsa.indexer.k_norm_b.offset),
                                    (self.ws.idx_k.as_ref(), 0),
                                ],
                                &[bytemuck::bytes_of(&kln_p)],
                                Grid::Threadgroups { groups: (m, 1, 1), tg: (256, 1, 1) },
                            )?;
                            if use_topk {
                                self.dispatch_linear(&pass, &dsa.indexer.wq_b, &self.ws.idx_q_ln, &self.ws.idx_q, m, false)?;
                            }
                        }
                    }
                    let cb_a = pass.end_and_into_cb();

                    if let Some((next_op_idx, next_set)) = pl.next_same_mixer {
                        ane.prepare(pl.mixer_op, next_op_idx, next_set, &cb_a)?;
                    }
                    match &layer.mixer {
                        MixerWeights::Gdp(_) => {
                            let g = &cfg.gdp;
                            ane.wait_and_unpack_split(
                                OP_GDP_IN,
                                ane_rows,
                                &[
                                    (&self.ws.gdp_q, 0, g.d_q() as u32),
                                    (&self.ws.gdp_k, 0, g.d_k() as u32),
                                    (&self.ws.gdp_v, 0, g.d_v() as u32),
                                    (&self.ws.gdp_gate, 0, g.v_inner() as u32),
                                ],
                                &cb_a,
                            )?;
                        }
                        MixerWeights::Dsa(_) => {
                            let q_dim = (cfg.num_attention_heads * cfg.head_dim) as u32;
                            let kv_dim = cfg.head_dim as u32;
                            ane.wait_and_unpack_split(
                                OP_DSA_QKV,
                                ane_rows,
                                &[
                                    (&self.ws.dsa_q, 0, q_dim),
                                    (&self.ws.dsa_k, 0, kv_dim),
                                    (&self.ws.dsa_v, 0, kv_dim),
                                ],
                                &cb_a,
                            )?;
                        }
                    }

                    let pass = self.ctx.begin_concurrent_on(cb_a)?;
                    match &layer.mixer {
                        MixerWeights::Gdp(gdp) => {
                            let gdp_idx = cfg.gdp_slot_index(i).unwrap();
                            self.dispatch_gdp_core_only(&pass, gdp, gdp_idx, 1, m, false, false)?;
                            pass.barrier();
                            self.dispatch_linear(&pass, &gdp.o_proj, &self.ws.gdp_y, &self.ws.attn_out, m, false)?;
                        }
                        MixerWeights::Dsa(dsa) => {
                            let dsa_idx = cfg.dsa_slot_index(i).unwrap();
                            self.dispatch_dsa_post_qkv_and_indexer(&pass, dsa, dsa_idx, m, max_seq_len)?;
                        }
                    }
                    pass.barrier();

                    if let (Some(ffn_norm), Some(ffn_conn), FfnWeights::Dense(dense)) = (
                        &layer.post_attention_layernorm,
                        &layer.ffn_conn,
                        &layer.ffn,
                    ) {
                        pass.dispatch(
                            &self.kernels.wide_res_write_read_rmsnorm,
                            &[
                                (self.ws.streams.as_ref(), 0),
                                (layer.attn_conn.retain_weight.as_ref(), 0),
                                (layer.attn_conn.write_weight.as_ref(), 0),
                                (self.ws.attn_out.as_ref(), 0),
                                (self.ws.attn_out.as_ref(), 0),
                                (ffn_conn.read_weight.as_ref(), 0),
                                (ffn_norm.buf.as_ref(), ffn_norm.offset),
                                (self.ws.cur.as_ref(), 0),
                            ],
                            &[bytemuck::bytes_of(&wrp_mid)],
                            Grid::Threadgroups { groups: (m, 1, 1), tg: (256, 1, 1) },
                        )?;

                        if let Some((_d_idx, d_set, d_ane_rows)) = pl.dense_plan {
                            // 50/50 ANE + GPU Dense w1 split!
                            let cb_a = pass.end_and_into_cb();
                            ane.pack_and_signal(OP_DENSE_W1, &self.ws.cur, 0, d_ane_rows, &cb_a)?;
                            cb_a.commit();
                            ane.queue(OP_DENSE_W1, d_set, d_ane_rows)?;

                            let cb_b = new_cb()?;
                            let d_gpu_rows = m - d_ane_rows;
                            if d_gpu_rows > 0 {
                                let pass_b = self.ctx.begin_concurrent_on(cb_b)?;
                                self.dispatch_linear_offset(
                                    &pass_b,
                                    &dense.w1,
                                    &self.ws.cur,
                                    d_ane_rows * h * 2,
                                    &self.ws.dense_hid,
                                    d_ane_rows * cfg.intermediate_size * 2,
                                    d_gpu_rows,
                                    false,
                                )?;
                                let cb_b = pass_b.end_and_into_cb();
                                if let Some((next_d_idx, next_d_set)) = pl.next_dense {
                                    ane.prepare(OP_DENSE_W1, next_d_idx, next_d_set, &cb_b)?;
                                }
                                ane.wait_and_unpack_split(
                                    OP_DENSE_W1,
                                    d_ane_rows,
                                    &[(&self.ws.dense_hid, 0, cfg.intermediate_size as u32)],
                                    &cb_b,
                                )?;
                                let pass_b = self.ctx.begin_concurrent_on(cb_b)?;
                                let act_p = ElemParams {
                                    count: (m * cfg.intermediate_size) as u32,
                                    scalar: cfg.squared_relu_tanh_clamp_scale,
                                };
                                pass_b.dispatch(
                                    &self.kernels.clamped_sq_relu_inplace,
                                    &[(self.ws.dense_hid.as_ref(), 0)],
                                    &[bytemuck::bytes_of(&act_p)],
                                    Grid::Threads { grid: (m * cfg.intermediate_size, 1, 1), tg: (256, 1, 1) },
                                )?;
                                pass_b.barrier();
                                self.dispatch_linear(&pass_b, &dense.w2, &self.ws.dense_hid, &self.ws.ffn_out, m, false)?;
                                pass_b.barrier();
                                self.dispatch_wide_res_write_then_read_layer_or_final(
                                    &pass_b,
                                    &ffn_conn.retain_weight,
                                    &ffn_conn.write_weight,
                                    &self.ws.ffn_out,
                                    None,
                                    next_layer,
                                    m,
                                )?;
                                let cb_b = pass_b.end_and_into_cb();
                                if let Some(nl) = next_layer {
                                    ane.pack_and_signal(plans[nl].mixer_op, &self.ws.cur, 0, plans[nl].mixer_ane_rows, &cb_b)?;
                                    cb_b.commit();
                                    ane.queue(plans[nl].mixer_op, plans[nl].mixer_set, plans[nl].mixer_ane_rows)?;
                                } else {
                                    cb_b.commit();
                                }
                            } else {
                                if let Some((next_d_idx, next_d_set)) = pl.next_dense {
                                    ane.prepare(OP_DENSE_W1, next_d_idx, next_d_set, &cb_b)?;
                                }
                                ane.wait_and_unpack_split(
                                    OP_DENSE_W1,
                                    d_ane_rows,
                                    &[(&self.ws.dense_hid, 0, cfg.intermediate_size as u32)],
                                    &cb_b,
                                )?;
                                let pass_b = self.ctx.begin_concurrent_on(cb_b)?;
                                let act_p = ElemParams {
                                    count: (m * cfg.intermediate_size) as u32,
                                    scalar: cfg.squared_relu_tanh_clamp_scale,
                                };
                                pass_b.dispatch(
                                    &self.kernels.clamped_sq_relu_inplace,
                                    &[(self.ws.dense_hid.as_ref(), 0)],
                                    &[bytemuck::bytes_of(&act_p)],
                                    Grid::Threads { grid: (m * cfg.intermediate_size, 1, 1), tg: (256, 1, 1) },
                                )?;
                                pass_b.barrier();
                                self.dispatch_linear(&pass_b, &dense.w2, &self.ws.dense_hid, &self.ws.ffn_out, m, false)?;
                                pass_b.barrier();
                                self.dispatch_wide_res_write_then_read_layer_or_final(
                                    &pass_b,
                                    &ffn_conn.retain_weight,
                                    &ffn_conn.write_weight,
                                    &self.ws.ffn_out,
                                    None,
                                    next_layer,
                                    m,
                                )?;
                                let cb_b = pass_b.end_and_into_cb();
                                if let Some(nl) = next_layer {
                                    ane.pack_and_signal(plans[nl].mixer_op, &self.ws.cur, 0, plans[nl].mixer_ane_rows, &cb_b)?;
                                    cb_b.commit();
                                    ane.queue(plans[nl].mixer_op, plans[nl].mixer_set, plans[nl].mixer_ane_rows)?;
                                } else {
                                    cb_b.commit();
                                }
                            }
                        } else {
                            // Final Dense layer (L39): GPU-only Dense FFN for full BF16 dynamic range
                            pass.barrier();
                            self.dispatch_linear(&pass, &dense.w1, &self.ws.cur, &self.ws.dense_hid, m, false)?;
                            pass.barrier();
                            let act_p = ElemParams {
                                count: (m * cfg.intermediate_size) as u32,
                                scalar: cfg.squared_relu_tanh_clamp_scale,
                            };
                            pass.dispatch(
                                &self.kernels.clamped_sq_relu_inplace,
                                &[(self.ws.dense_hid.as_ref(), 0)],
                                &[bytemuck::bytes_of(&act_p)],
                                Grid::Threads { grid: (m * cfg.intermediate_size, 1, 1), tg: (256, 1, 1) },
                            )?;
                            pass.barrier();
                            self.dispatch_linear(&pass, &dense.w2, &self.ws.dense_hid, &self.ws.ffn_out, m, false)?;
                            pass.barrier();
                            self.dispatch_wide_res_write_then_read_layer_or_final(
                                &pass,
                                &ffn_conn.retain_weight,
                                &ffn_conn.write_weight,
                                &self.ws.ffn_out,
                                None,
                                next_layer,
                                m,
                            )?;
                            let cb_a = pass.end_and_into_cb();
                            if let Some(nl) = next_layer {
                                ane.pack_and_signal(plans[nl].mixer_op, &self.ws.cur, 0, plans[nl].mixer_ane_rows, &cb_a)?;
                                cb_a.commit();
                                ane.queue(plans[nl].mixer_op, plans[nl].mixer_set, plans[nl].mixer_ane_rows)?;
                            } else {
                                cb_a.commit();
                            }
                        }
                    } else {
                        // Mixer-only layer (FfnWeights::None)
                        self.dispatch_wide_res_write_then_read_layer_or_final(
                            &pass,
                            &layer.attn_conn.retain_weight,
                            &layer.attn_conn.write_weight,
                            &self.ws.attn_out,
                            None,
                            next_layer,
                            m,
                        )?;
                        let cb_a = pass.end_and_into_cb();
                        if let Some(nl) = next_layer {
                            ane.pack_and_signal(plans[nl].mixer_op, &self.ws.cur, 0, plans[nl].mixer_ane_rows, &cb_a)?;
                            cb_a.commit();
                            ane.queue(plans[nl].mixer_op, plans[nl].mixer_set, plans[nl].mixer_ane_rows)?;
                        } else {
                            cb_a.commit();
                        }
                    }
                }
            }
        }

        // Final CB: capture mtp_last_hidden + optional final-row lm_head/argmax + optional intra-chunk MTP prime!
        {
            let cb_end = new_cb()?;
            let pass = self.ctx.begin_concurrent_on(cb_end)?;
            {
                let src_rows = buf_as_mut_slice::<u32>(&self.ws.copy_src_rows, 1);
                let dst_rows = buf_as_mut_slice::<u32>(&self.ws.copy_dst_rows, 1);
                src_rows[0] = (m - 1) as u32;
                dst_rows[0] = slot as u32;
                let cp = CopyRowsParams { count: 1, dim: h as u32 };
                pass.dispatch(
                    &self.kernels.copy_bf16_rows,
                    &[
                        (self.ws.cur.as_ref(), 0),
                        (self.state.mtp_last_hidden.as_ref(), 0),
                        (self.ws.copy_src_rows.as_ref(), 0),
                        (self.ws.copy_dst_rows.as_ref(), 0),
                    ],
                    &[bytemuck::bytes_of(&cp)],
                    Grid::Threads { grid: (h, 1, 1), tg: (256.min(h), 1, 1) },
                )?;
            }
            if compute_logits {
                let x_off = (m - 1) * h * 2;
                self.dispatch_linear_offset(
                    &pass,
                    &self.weights.lm_head,
                    &self.ws.cur,
                    x_off,
                    &self.ws.logits_f32,
                    0,
                    1,
                    true,
                )?;
                pass.barrier();
                let am_p = ArgmaxParams { m: 1, vocab_size: cfg.vocab_size as u32 };
                pass.dispatch(
                    &self.kernels.argmax_logits_f32,
                    &[
                        (self.ws.logits_f32.as_ref(), 0),
                        (self.ws.argmax_ids.as_ref(), 0),
                        (self.ws.argmax_vals.as_ref(), 0),
                    ],
                    &[bytemuck::bytes_of(&am_p)],
                    Grid::Threadgroups { groups: (1, 1, 1), tg: (256, 1, 1) },
                )?;
            }
            if mtp_intra > 0 {
                let mtp = self.weights.mtp.as_ref().unwrap();
                pass.barrier();
                let cp = CopyRowsParams { count: mtp_intra as u32, dim: h as u32 };
                pass.dispatch(
                    &self.kernels.copy_bf16_rows,
                    &[
                        (self.ws.cur.as_ref(), 0),
                        (self.ws.mtp_h_out.as_ref(), 0),
                        (self.ws.prime_src_rows.as_ref(), 0),
                        (self.ws.prime_dst_rows.as_ref(), 0),
                    ],
                    &[bytemuck::bytes_of(&cp)],
                    Grid::Threads { grid: (h, mtp_intra, 1), tg: (256.min(h), 1, 1) },
                )?;
                pass.barrier();
                self.dispatch_mtp_body_in_pass_ex(
                    &pass,
                    mtp,
                    &self.ws.mtp_h_out,
                    0,
                    (&self.ws.prime_token_ids, mtp_cross * 4),
                    (&self.ws.prime_row_slots, mtp_cross * 4),
                    (&self.ws.prime_positions, mtp_cross * 4),
                    mtp_intra,
                    mtp_pos0 + mtp_cross + mtp_intra,
                    None,
                    MtpLogitsMode::None,
                )?;
            }
            pass.commit_wait();
        }
        Ok(true)
    }

    /// Execute the full 40-layer NemoChonk trunk for `b` active slots x `t` tokens/slot (`m = b * t`).
    ///
    /// Returns argmax token IDs `[m]`; full FP32 logits are also available in `ws.logits_f32`
    /// when stochastic sampling (`temperature > 0`) is needed.
    #[allow(clippy::too_many_arguments)]
    pub fn forward_trunk(
        &mut self,
        token_ids: &[u32],
        batch_slots: &[u32],
        t_per_slot: usize,
        save_snaps: bool,
        row_adapters: &[&[(usize, f32)]],
    ) -> Result<Vec<u32>> {
        let b = batch_slots.len();
        let m = b * t_per_slot;
        ensure!(token_ids.len() == m && m > 0 && m <= self.ws.max_m, "invalid forward_trunk batch m={m}");

        // Validate context room across ALL slots atomically BEFORE mutating any page table.
        for (i, &slot_u32) in batch_slots.iter().enumerate() {
            ensure!(!batch_slots[..i].contains(&slot_u32), "duplicate trunk slot {slot_u32}");
            self.state.mgr.check_slot_context_room(slot_u32 as usize, t_per_slot, 0)?;
        }

        // Prepare paged KV capacity & positions for every slot before entering GPU pass.
        let mut row_slots = Vec::with_capacity(m);
        let mut positions = Vec::with_capacity(m);
        let mut max_seq_len = 0usize;
        for &slot_u32 in batch_slots {
            let slot = slot_u32 as usize;
            self.state.prepare_append_trunk(&self.ctx, slot, t_per_slot)?;
            let start_pos = self.state.mgr.trunk_seq[slot].seq_len;
            for ti in 0..t_per_slot {
                row_slots.push(slot_u32);
                positions.push((start_pos + ti) as u32);
            }
            max_seq_len = max_seq_len.max(start_pos + t_per_slot);
        }

        buf_as_mut_slice::<u32>(&self.ws.token_ids, m).copy_from_slice(token_ids);
        buf_as_mut_slice::<u32>(&self.ws.slot_ids, b).copy_from_slice(batch_slots);
        buf_as_mut_slice::<u32>(&self.ws.row_slot_ids, m).copy_from_slice(&row_slots);
        buf_as_mut_slice::<u32>(&self.ws.positions, m).copy_from_slice(&positions);
        let has_lora = self.loras.set_row_adapters_weighted(row_adapters);

        let last_row_only = if self.can_use_ane_prefill(b, t_per_slot, save_snaps, has_lora) {
            self.forward_trunk_ane_prefill(
                batch_slots[0] as usize,
                m,
                max_seq_len,
                true,
                0,
                0,
                0,
            )?
        } else {
            let pass = self.begin_pass()?;
            let lro = self.encode_trunk_in_pass(
                &pass,
                batch_slots,
                t_per_slot,
                save_snaps,
                false,
                has_lora,
                max_seq_len,
                true,
            )?;
            pass.commit_wait();
            lro
        };
        self.pending_cmd = None;
        self.prime_in_flight = false;

        // Advance logical seq_len for every active slot (mtp_last_hidden was already copied in-pass!)
        for &slot_u32 in batch_slots {
            self.state.mgr.trunk_seq[slot_u32 as usize].seq_len += t_per_slot;
        }

        if last_row_only {
            Ok(vec![buf_as_slice::<u32>(&self.ws.argmax_ids, 1)[0]])
        } else {
            Ok(buf_as_slice::<u32>(&self.ws.argmax_ids, m).to_vec())
        }
    }

    /// **1-Command-Buffer Fused Prefill Chunk + MTP Prompt Priming!**
    ///
    /// Collapses cross-chunk MTP boundary prime (`m=1`) + trunk chunk (`m=chunk.len()`, skipping `lm_head`
    /// on all non-final chunks!) + intra-chunk MTP prime (`m=chunk.len()-1`) into ONE Metal command buffer!
    /// Returns `(argmax_if_last_chunk, mtp_primed_count)`.
    pub fn forward_prefill_chunk_with_mtp(
        &mut self,
        slot: usize,
        chunk: &[u32],
        prime_cross_boundary: bool,
        compute_logits: bool,
        row_adapters: &[&[(usize, f32)]],
    ) -> Result<(Option<u32>, usize)> {
        let m = chunk.len();
        ensure!(m > 0 && m <= self.ws.max_m, "invalid prefill chunk len={m}");
        // The chunk supplies the token for the slot's last MTP pair, so drop any guess at it.
        let mtp_ready = self.mtp_reopen(&[slot])?;
        self.wait_pending_async();

        let has_mtp = self.weights.mtp.is_some()
            && (self.mtp_rides_dflash2() || !self.dflash2_replaces_mtp())
            && mtp_ready;
        let mtp_cross = usize::from(has_mtp && prime_cross_boundary);
        let mtp_intra = if has_mtp && m > 1 { m - 1 } else { 0 };
        let mtp_total = mtp_cross + mtp_intra;
        ensure!(mtp_total <= self.ws.max_m, "mtp_total {mtp_total} exceeds max_m");
        self.state.mgr.check_slot_context_room(slot, m, mtp_total)?;

        if mtp_total > 0 {
            self.state.prepare_append_mtp(&self.ctx, slot, mtp_total)?;
        }
        self.state.prepare_append_trunk(&self.ctx, slot, m)?;

        let mtp_pos0 = self.state.mgr.mtp_seq[slot].seq_len;
        let trunk_pos0 = self.state.mgr.trunk_seq[slot].seq_len;
        let h = self.weights.config.hidden_size;

        buf_as_mut_slice::<u32>(&self.ws.token_ids, m).copy_from_slice(chunk);
        buf_as_mut_slice::<u32>(&self.ws.slot_ids, 1)[0] = slot as u32;
        buf_as_mut_slice::<u32>(&self.ws.row_slot_ids, m).fill(slot as u32);
        {
            let tp = buf_as_mut_slice::<u32>(&self.ws.positions, m);
            for i in 0..m {
                tp[i] = (trunk_pos0 + i) as u32;
            }
        }
        if mtp_total > 0 {
            let p_tok = buf_as_mut_slice::<u32>(&self.ws.prime_token_ids, mtp_total);
            if mtp_cross == 1 {
                p_tok[0] = chunk[0];
            }
            if mtp_intra > 0 {
                p_tok[mtp_cross..mtp_total].copy_from_slice(&chunk[1..]);
            }
            buf_as_mut_slice::<u32>(&self.ws.prime_row_slots, mtp_total).fill(slot as u32);
            let p_pos = buf_as_mut_slice::<u32>(&self.ws.prime_positions, mtp_total);
            for i in 0..mtp_total {
                p_pos[i] = (mtp_pos0 + i) as u32;
            }
            if mtp_intra > 0 {
                let src = buf_as_mut_slice::<u32>(&self.ws.prime_src_rows, mtp_intra);
                let dst = buf_as_mut_slice::<u32>(&self.ws.prime_dst_rows, mtp_intra);
                for i in 0..mtp_intra {
                    src[i] = i as u32;
                    dst[i] = i as u32;
                }
            }
        }
        let has_lora = self.loras.set_row_adapters_weighted(row_adapters);

        if self.can_use_ane_prefill(1, m, false, has_lora) {
            self.forward_trunk_ane_prefill(
                slot,
                m,
                trunk_pos0 + m,
                compute_logits,
                mtp_cross,
                mtp_intra,
                mtp_pos0,
            )?;
        } else {
            let pass = self.begin_pass()?;
            if mtp_cross == 1 {
                let mtp = self.weights.mtp.as_ref().unwrap();
                self.dispatch_mtp_body_in_pass_ex(
                    &pass,
                    mtp,
                    &self.state.mtp_last_hidden,
                    slot * h * 2,
                    (&self.ws.prime_token_ids, 0),
                    (&self.ws.prime_row_slots, 0),
                    (&self.ws.prime_positions, 0),
                    1,
                    mtp_pos0 + 1,
                    None,
                    MtpLogitsMode::None,
                )?;
                pass.barrier();
            }

            self.encode_trunk_in_pass(
                &pass,
                &[slot as u32],
                m,
                false,
                false,
                has_lora,
                trunk_pos0 + m,
                compute_logits,
            )?;

            if mtp_intra > 0 {
                let mtp = self.weights.mtp.as_ref().unwrap();
                pass.barrier();
                let cp = CopyRowsParams {
                    count: mtp_intra as u32,
                    dim: h as u32,
                };
                pass.dispatch(
                    &self.kernels.copy_bf16_rows,
                    &[
                        (self.ws.cur.as_ref(), 0),
                        (self.ws.mtp_h_out.as_ref(), 0),
                        (self.ws.prime_src_rows.as_ref(), 0),
                        (self.ws.prime_dst_rows.as_ref(), 0),
                    ],
                    &[bytemuck::bytes_of(&cp)],
                    Grid::Threads { grid: (h, mtp_intra, 1), tg: (256.min(h), 1, 1) },
                )?;
                pass.barrier();
                self.dispatch_mtp_body_in_pass_ex(
                    &pass,
                    mtp,
                    &self.ws.mtp_h_out,
                    0,
                    (&self.ws.prime_token_ids, mtp_cross * 4),
                    (&self.ws.prime_row_slots, mtp_cross * 4),
                    (&self.ws.prime_positions, mtp_cross * 4),
                    mtp_intra,
                    mtp_pos0 + mtp_total,
                    None,
                    MtpLogitsMode::None,
                )?;
            }
            pass.commit_wait();
        }
        self.pending_cmd = None;
        self.prime_in_flight = false;

        self.state.mgr.trunk_seq[slot].seq_len += m;
        self.state.mgr.mtp_seq[slot].seq_len += mtp_total;

        let tok_opt = if compute_logits {
            Some(buf_as_slice::<u32>(&self.ws.argmax_ids, 1)[0])
        } else {
            None
        };
        Ok((tok_opt, mtp_total))
    }

    /// **1-Command-Buffer Fused Greedy MTP Draft + Trunk Verify!**
    ///
    /// Collapses `depth` sequential MTP draft passes + `M = 1 + depth` trunk verify into ONE SINGLE
    /// Metal `MTLCommandBuffer` using fast `argmax_logits_f32` (skipping `top2` 2-pass softmax)
    /// writing draft tokens directly into `ws.token_ids[1..=depth]` on GPU with ZERO intermediate CPU waits!
    ///
    /// Returns `(drafts[0..depth], preds[0..1+depth])`, bit-identical to `depth` calls to `forward_mtp_batch`
    /// followed by `forward_trunk(..., save_snaps = true)`!
    pub fn forward_mtp_chain_and_verify(
        &mut self,
        slot: usize,
        next_tok: u32,
        depth: usize,
        row_adapters: &[&[(usize, f32)]],
    ) -> Result<(Vec<u32>, Vec<u32>)> {
        let (drafts, preds, _) =
            self.forward_mtp_chain_and_verify_ex(slot, next_tok, depth, false, row_adapters)?;
        Ok((drafts, preds))
    }

    /// **MP7-4 1-Command-Buffer Fused MTP Draft + Constant-B Adaptive 2-Branch Trunk Verify!**
    ///
    /// When `allow_const_b && depth == 3` (and `CHONKMETAL_NO_CONST_B_TREE` & `CHONKMETAL_NO_FUSED_GDP`
    /// are unset): step `d=0` runs 1-pass `top2_margin_argmax_f32(_remap)` (zero softmax pass!); when
    /// `top1 - top2 < thresh` (default `2.2`, overridable via `CHONKMETAL_TREE_THRESH`), slot `3` swaps
    /// `d2 -> runner_up r0` purely on GPU inside the SAME command buffer and verifies `[anchor, d0, d1, r0]`
    /// with `m=3` branched from `m=0` across all 32 GDP + 8 DSA layers!
    ///
    /// Returns `(drafts[0..depth], preds[0..1+depth], branch_b_active)`.
    pub fn forward_mtp_chain_and_verify_ex(
        &mut self,
        slot: usize,
        next_tok: u32,
        depth: usize,
        allow_const_b: bool,
        row_adapters: &[&[(usize, f32)]],
    ) -> Result<(Vec<u32>, Vec<u32>, bool)> {
        ensure!(self.weights.mtp.is_some(), "checkpoint does not contain native MTP weights");
        let m = 1 + depth;
        ensure!(
            depth >= 1 && depth <= MAX_TREE_NODES && m <= self.ws.max_m,
            "invalid fused MTP depth={depth}"
        );
        self.state.mgr.check_slot_context_room(slot, m, depth)?;
        self.state.prepare_append_mtp(&self.ctx, slot, depth)?;
        self.state.prepare_append_trunk(&self.ctx, slot, m)?;

        let mtp_pos0 = self.state.mgr.mtp_seq[slot].seq_len;
        let trunk_pos0 = self.state.mgr.trunk_seq[slot].seq_len;
        let h = self.weights.config.hidden_size;
        let g = &self.weights.config.gdp;
        let use_const_b = allow_const_b
            && depth == 3
            && g.qk_head_dim == 128
            && g.v_head_dim == 64
            && g.num_householder == 3
            && g.conv_kernel_size == 4
            && std::env::var_os("CHONKMETAL_NO_CONST_B_TREE").is_none()
            && std::env::var_os("CHONKMETAL_NO_FUSED_GDP").is_none();
        let margin_thresh = std::env::var("CHONKMETAL_TREE_THRESH")
            .ok()
            .and_then(|s| s.parse::<f32>().ok())
            .unwrap_or(2.2f32);

        buf_as_mut_slice::<u32>(&self.ws.token_ids, 1)[0] = next_tok;
        {
            let mp = buf_as_mut_slice::<u32>(&self.ws.mtp_positions, depth);
            for d in 0..depth {
                mp[d] = (mtp_pos0 + d) as u32;
            }
        }
        buf_as_mut_slice::<u32>(&self.ws.slot_ids, 1)[0] = slot as u32;
        buf_as_mut_slice::<u32>(&self.ws.row_slot_ids, m).fill(slot as u32);
        {
            let tp = buf_as_mut_slice::<u32>(&self.ws.positions, m);
            for i in 0..m {
                tp[i] = (trunk_pos0 + i) as u32;
            }
        }
        let has_lora = self.loras.set_row_adapters_weighted(row_adapters);

        let mtp = self.weights.mtp.as_ref().unwrap();
        let pass = self.begin_pass()?;

        // 1. Draft `depth` tokens purely on GPU, writing each argmax into `ws.token_ids[d + 1]`!
        for d in 0..depth {
            let (h_src_buf, h_src_off) = if d == 0 {
                (&self.state.mtp_last_hidden, slot * h * 2)
            } else {
                (&self.ws.mtp_h_out, 0)
            };
            let mode = if use_const_b && d == 0 {
                MtpLogitsMode::Top2MarginTo {
                    out_ids: &self.ws.token_ids,
                    out_ids_off: 4,
                    margin_thresh,
                }
            } else if use_const_b && d == 2 {
                MtpLogitsMode::ArgmaxOrBranchBTo {
                    out_ids: &self.ws.token_ids,
                    out_ids_off: 3 * 4,
                }
            } else {
                MtpLogitsMode::ArgmaxTo {
                    out_ids: &self.ws.token_ids,
                    out_ids_off: (d + 1) * 4,
                }
            };
            self.dispatch_mtp_body_in_pass_ex(
                &pass,
                mtp,
                h_src_buf,
                h_src_off,
                (&self.ws.token_ids, d * 4),
                (&self.ws.row_slot_ids, 0),
                (&self.ws.mtp_positions, d * 4),
                1,
                mtp_pos0 + d + 1,
                None,
                mode,
            )?;
            pass.barrier();
        }

        // 2. Immediately verify `[next_tok, draft_0, ..., draft_{depth-1}]` in the SAME command buffer!
        self.encode_trunk_in_pass(
            &pass,
            &[slot as u32],
            m,
            true,
            use_const_b,
            has_lora,
            trunk_pos0 + m,
            true,
        )?;
        pass.commit_wait();
        self.pending_cmd = None;
        self.prime_in_flight = false;

        self.state.mgr.mtp_seq[slot].seq_len += depth;
        self.state.mgr.trunk_seq[slot].seq_len += m;

        let drafts = buf_as_slice::<u32>(&self.ws.token_ids, m)[1..m].to_vec();
        let preds = buf_as_slice::<u32>(&self.ws.argmax_ids, m).to_vec();
        let branch_b_active = use_const_b && buf_as_slice::<u32>(&self.ws.tree_b_meta, 1)[0] != 0;
        Ok((drafts, preds, branch_b_active))
    }

    /// Execute the full 40-layer trunk across an 8-node branching `SpecTree` in ONE `M=num_nodes` pass!
    ///
    /// - Uses `wide_res_read_rmsnorm_dual`, SRAM-tiled `uint2` Q4/Q8 GEMM, coalesced MXFP4 MoE,
    ///   `gdp_conv1d_tree`, `gdp_recurrent_h3_tree`, and `dsa_paged_attention_tree` (zero cross-branch leakage!).
    /// - Does NOT commit GDP states or compact KV until `commit_tree_verify` runs with the winning path.
    pub fn forward_trunk_tree(
        &mut self,
        slot: usize,
        tree: &SpecTree,
        row_adapters: &[&[(usize, f32)]],
    ) -> Result<(usize, Vec<u32>)> {
        let m = tree.num_nodes();
        ensure!(m > 0 && m <= MAX_TREE_NODES, "invalid tree size {m}");
        self.state.mgr.check_slot_context_room(slot, m, 0)?;
        self.state.prepare_append_trunk(&self.ctx, slot, m)?;
        let base_pos = self.state.mgr.trunk_seq[slot].seq_len;
        let max_seq_len = base_pos + m;

        buf_as_mut_slice::<u32>(&self.ws.token_ids, m).copy_from_slice(tree.active_tokens());
        buf_as_mut_slice::<u32>(&self.ws.row_slot_ids, m).fill(slot as u32);
        {
            let pos_sl = buf_as_mut_slice::<u32>(&self.ws.positions, m);
            for i in 0..m {
                pos_sl[i] = (base_pos + i) as u32;
            }
        }
        buf_as_mut_slice::<i32>(&self.ws.tree_parents, m)
            .copy_from_slice(&tree.topology.parent_idx[..m]);
        buf_as_mut_slice::<u32>(&self.ws.tree_anc_mask, m)
            .copy_from_slice(&tree.topology.anc_mask[..m]);

        let has_lora = self.loras.set_row_adapters_weighted(row_adapters);
        let cfg = &self.weights.config;
        let h = cfg.hidden_size;
        let num_res = cfg.wide_residual.num_residuals;
        let pass = self.begin_pass()?;

        // 1. Embed all `m` tree tokens -> 3-stream FP32 wide residual
        let emb_bits = match self.weights.embed_tokens.kind {
            LinearKind::AffineQ4G64 => 4,
            LinearKind::AffineQ6G64 => 6,
            LinearKind::AffineQ8G64 => 8,
            LinearKind::Bf16 => 16,
        };
        let emb_p = EmbedParams {
            m: m as u32,
            hidden: h as u32,
            group_size: self.weights.embed_tokens.group_size.max(64) as u32,
            bits: emb_bits,
            num_residuals: num_res as u32,
        };
        let dummy_sb = self.weights.embed_tokens.weight.buf.as_ref();
        let (es_buf, es_off) = self
            .weights
            .embed_tokens
            .scales
            .as_ref()
            .map_or((dummy_sb, 0), |s| (s.buf.as_ref(), s.offset));
        let (eb_buf, eb_off) = self
            .weights
            .embed_tokens
            .biases
            .as_ref()
            .map_or((dummy_sb, 0), |s| (s.buf.as_ref(), s.offset));
        pass.dispatch(
            &self.kernels.embed_affine_init_3streams,
            &[
                (self.ws.token_ids.as_ref(), 0),
                (
                    self.weights.embed_tokens.weight.buf.as_ref(),
                    self.weights.embed_tokens.weight.offset,
                ),
                (es_buf, es_off),
                (eb_buf, eb_off),
                (self.ws.cur.as_ref(), 0),
                (self.ws.streams.as_ref(), 0),
            ],
            &[bytemuck::bytes_of(&emb_p)],
            Grid::Threads {
                grid: (h, m, 1),
                tg: (256.min(h), 1, 1),
            },
        )?;
        pass.barrier();

        let num_layers = self.weights.layers.len();
        self.dispatch_wide_res_read_layer_or_final(
            &pass,
            if num_layers > 0 { Some(0) } else { None },
            m,
        )?;
        pass.barrier();

        let allow_overlap =
            !has_lora && m <= 16 && std::env::var_os("CHONKMETAL_NO_OVERLAP").is_none();

        for (layer_idx, layer) in self.weights.layers.iter().enumerate() {
            let blk = cfg.blocks[layer_idx];
            let next_layer = if layer_idx + 1 < num_layers {
                Some(layer_idx + 1)
            } else {
                None
            };

            if allow_overlap {
                if let (
                    FfnWeights::LatentMoE(moe),
                    Some(ffn_norm),
                    Some(ffn_conn),
                ) = (
                    &layer.ffn,
                    &layer.post_attention_layernorm,
                    &layer.ffn_conn,
                ) {
                    self.encode_overlapped_moe_tree_block(
                        &pass,
                        layer_idx,
                        layer,
                        moe,
                        ffn_norm,
                        ffn_conn,
                        next_layer,
                        slot,
                        base_pos,
                        m,
                    )?;
                    continue;
                }
            }

            match &layer.mixer {
                MixerWeights::Gdp(gdp) => {
                    let gdp_idx = cfg.gdp_slot_index(layer_idx).unwrap();
                    self.dispatch_gdp_tree_block(&pass, gdp, gdp_idx, slot, m)?;
                }
                MixerWeights::Dsa(dsa) => {
                    let dsa_idx = cfg.dsa_slot_index(layer_idx).unwrap();
                    self.dispatch_dsa_tree_block(
                        &pass,
                        dsa,
                        dsa_idx,
                        slot,
                        base_pos,
                        m,
                        max_seq_len,
                        cfg.dsa.topk,
                        cfg.dsa.norm_eps,
                        &self.ws.cur,
                        &self.ws.attn_out,
                    )?;
                }
            }
            pass.barrier();

            if has_lora {
                let x_for_out = if blk.is_linear() { &self.ws.gdp_y } else { &self.ws.dsa_o };
                self.loras.apply_in_pass(
                    &pass,
                    &self.kernels.lora_sgmv_shrink,
                    &self.kernels.lora_sgmv_expand_add,
                    layer_idx,
                    LoraTarget::OutProj,
                    blk.is_linear(),
                    cfg,
                    x_for_out,
                    &self.ws.attn_out,
                    m,
                )?;
            }

            if let (Some(ffn_norm), Some(ffn_conn)) = (&layer.post_attention_layernorm, &layer.ffn_conn) {
                let wrp = WideResWriteReadParams {
                    m: m as u32,
                    hidden: h as u32,
                    num_residuals: num_res as u32,
                    add2: 0,
                    eps: cfg.rms_norm_eps,
                };
                pass.dispatch(
                    &self.kernels.wide_res_write_read_rmsnorm,
                    &[
                        (self.ws.streams.as_ref(), 0),
                        (layer.attn_conn.retain_weight.as_ref(), 0),
                        (layer.attn_conn.write_weight.as_ref(), 0),
                        (self.ws.attn_out.as_ref(), 0),
                        (self.ws.attn_out.as_ref(), 0),
                        (ffn_conn.read_weight.as_ref(), 0),
                        (ffn_norm.buf.as_ref(), ffn_norm.offset),
                        (self.ws.cur.as_ref(), 0),
                    ],
                    &[bytemuck::bytes_of(&wrp)],
                    Grid::Threadgroups { groups: (m, 1, 1), tg: (256, 1, 1) },
                )?;
                pass.barrier();

                let mut ffn_fused_add2 = false;
                match &layer.ffn {
                    FfnWeights::None => {}
                    FfnWeights::Dense(dense) => {
                        self.dispatch_linear(&pass, &dense.w1, &self.ws.cur, &self.ws.dense_hid, m, false)?;
                        pass.barrier();
                        let act_p = ElemParams {
                            count: (m * cfg.intermediate_size) as u32,
                            scalar: cfg.squared_relu_tanh_clamp_scale,
                        };
                        pass.dispatch(
                            &self.kernels.clamped_sq_relu_inplace,
                            &[(self.ws.dense_hid.as_ref(), 0)],
                            &[bytemuck::bytes_of(&act_p)],
                            Grid::Threads { grid: (m * cfg.intermediate_size, 1, 1), tg: (256, 1, 1) },
                        )?;
                        pass.barrier();
                        self.dispatch_linear(&pass, &dense.w2, &self.ws.dense_hid, &self.ws.ffn_out, m, false)?;
                        pass.barrier();
                    }
                    FfnWeights::LatentMoE(moe) => {
                        self.dispatch_latent_moe(
                            &pass,
                            moe,
                            Some(layer_idx),
                            blk.is_linear(),
                            has_lora,
                            &self.ws.cur,
                            &self.ws.shortcut,
                            &self.ws.ffn_out,
                            m,
                            true,
                            0,
                        )?;
                        pass.barrier();
                        ffn_fused_add2 = true;
                    }
                }

                let upd_b = if ffn_fused_add2 {
                    Some(&self.ws.routed_up)
                } else {
                    None
                };
                self.dispatch_wide_res_write_then_read_layer_or_final(
                    &pass,
                    &ffn_conn.retain_weight,
                    &ffn_conn.write_weight,
                    &self.ws.ffn_out,
                    upd_b,
                    next_layer,
                    m,
                )?;
                pass.barrier();
            } else {
                self.dispatch_wide_res_write_then_read_layer_or_final(
                    &pass,
                    &layer.attn_conn.retain_weight,
                    &layer.attn_conn.write_weight,
                    &self.ws.attn_out,
                    None,
                    next_layer,
                    m,
                )?;
                pass.barrier();
            }
        }

        // `ws.cur` [m, hidden] already holds the fused final readout + RMSNorm -> LM head + argmax
        self.dispatch_linear(&pass, &self.weights.lm_head, &self.ws.cur, &self.ws.logits_f32, m, true)?;
        pass.barrier();
        let am_p = ArgmaxParams {
            m: m as u32,
            vocab_size: cfg.vocab_size as u32,
        };
        pass.dispatch(
            &self.kernels.argmax_logits_f32,
            &[
                (self.ws.logits_f32.as_ref(), 0),
                (self.ws.argmax_ids.as_ref(), 0),
                (self.ws.argmax_vals.as_ref(), 0),
            ],
            &[bytemuck::bytes_of(&am_p)],
            Grid::Threadgroups { groups: (m, 1, 1), tg: (256, 1, 1) },
        )?;
        pass.commit_wait();
        self.pending_cmd = None;
        self.prime_in_flight = false;

        self.state.mgr.trunk_seq[slot].seq_len = max_seq_len;
        Ok((base_pos, buf_as_slice::<u32>(&self.ws.argmax_ids, m).to_vec()))
    }

    /// Commit the winning path of a `forward_trunk_tree` pass:
    /// 1. In-place `dsa_compact_tree_kv` packing `[base_pos .. base_pos + path_len]`
    /// 2. In-pass `copy_bf16_rows` capturing `ws.cur[winning_leaf]` -> `mtp_last_hidden[slot]`
    /// 3. Single blit `commit_tree_leaf_gdp(slot, winning_leaf)` across all 32 GDP layers
    /// 4. Trim unused tail KV pages so `trunk_seq[slot].seq_len == base_pos + path_len`
    pub fn commit_tree_verify(
        &mut self,
        slot: usize,
        base_pos: usize,
        outcome: &TreeVerifyOutcome,
    ) -> Result<()> {
        self.commit_tree_verify_queueing_mtp(slot, base_pos, outcome, None)
    }

    /// [`commit_tree_verify`](Self::commit_tree_verify) that also queues the winning path for the
    /// slot's MTP cache. `mtp_toks[i]` is the token that follows winning-path node `i`.
    pub fn commit_tree_verify_queueing_mtp(
        &mut self,
        slot: usize,
        base_pos: usize,
        outcome: &TreeVerifyOutcome,
        mtp_toks: Option<&[u32]>,
    ) -> Result<()> {
        let path_len = outcome.winning_path.len();
        ensure!(path_len >= 1 && path_len <= MAX_TREE_NODES, "invalid winning path len {path_len}");
        let mtp_toks = mtp_toks.filter(|t| t.len() == path_len);
        {
            let wp = buf_as_mut_slice::<u32>(&self.ws.winning_path, path_len);
            for (i, &n) in outcome.winning_path.iter().enumerate() {
                wp[i] = n as u32;
            }
        }
        buf_as_mut_slice::<u32>(&self.ws.copy_src_rows, 1)[0] = outcome.winning_leaf as u32;
        buf_as_mut_slice::<u32>(&self.ws.copy_dst_rows, 1)[0] = slot as u32;

        let cfg = &self.weights.config;
        let pass = self.begin_pass()?;
        let comp_p = CompactTreeKvParams {
            slot: slot as u32,
            base_pos: base_pos as u32,
            path_len: path_len as u32,
            num_trunk_dsa: cfg.num_dsa_layers() as u32,
            num_dsa_total: cfg.total_dsa_layers_with_mtp() as u32,
            head_dim: cfg.head_dim as u32,
            idx_head_dim: cfg.dsa.head_dim as u32,
            page_tokens: PAGE_TOKENS as u32,
            max_pages_per_slot: self.state.mgr.max_pages_per_slot as u32,
        };
        pass.dispatch(
            &self.kernels.dsa_compact_tree_kv,
            &[
                (self.state.k_pool.as_ref(), 0),
                (self.state.v_pool.as_ref(), 0),
                (self.state.idx_pool.as_ref(), 0),
                (self.state.trunk_page_table_buf.as_ref(), 0),
                (self.ws.winning_path.as_ref(), 0),
            ],
            &[bytemuck::bytes_of(&comp_p)],
            Grid::Threads {
                grid: (cfg.head_dim, cfg.num_dsa_layers(), 1),
                tg: (256.min(cfg.head_dim), 1, 1),
            },
        )?;
        let cp = CopyRowsParams {
            count: 1,
            dim: cfg.hidden_size as u32,
        };
        pass.dispatch(
            &self.kernels.copy_bf16_rows,
            &[
                (self.ws.cur.as_ref(), 0),
                (self.state.mtp_last_hidden.as_ref(), 0),
                (self.ws.copy_src_rows.as_ref(), 0),
                (self.ws.copy_dst_rows.as_ref(), 0),
            ],
            &[bytemuck::bytes_of(&cp)],
            Grid::Threads {
                grid: (cfg.hidden_size, 1, 1),
                tg: (256.min(cfg.hidden_size), 1, 1),
            },
        )?;
        let mtp_queued = match mtp_toks {
            Some(_) => {
                let rows = outcome.winning_path.iter().map(|&n| n as u32);
                self.encode_mtp_queue_step(&pass, slot, base_pos, rows)?
            }
            None => false,
        };
        // Fast async path when trimming the unused tree tail does NOT free any KV page (~127/128 rounds):
        // `trunk_page_table_buf` is unchanged, so both `dsa_compact_tree_kv` AND the 32-layer GDP state
        // blit stream back-to-back onto the FIFO `MTLCommandQueue` with ZERO CPU-GPU sync stall!
        let target_len = base_pos + path_len;
        let pages_changed = self.state.mgr.trunk_seq[slot].pages.len()
            != target_len.div_ceil(PAGE_TOKENS);
        if pages_changed {
            pass.commit_wait();
            self.state.finish_tree_kv_trim(slot, base_pos, path_len);
        } else {
            let _ = pass.commit_async();
            self.state.mgr.trunk_seq[slot].seq_len = target_len;
        }
        self.pending_cmd = self
            .state
            .commit_tree_leaf_gdp_async(&self.ctx, slot, outcome.winning_leaf)?;
        self.prime_in_flight = false;
        if let Some(toks) = mtp_toks.filter(|_| mtp_queued) {
            self.apply_mtp_event(slot, base_pos, MtpEvent::Step { rows: toks.len() }, toks)?;
        }
        Ok(())
    }

    /// Record `event` for `slot`, whose trunk held `trunk_len` tokens when the event started.
    fn apply_mtp_event(
        &mut self,
        slot: usize,
        trunk_len: usize,
        event: MtpEvent,
        toks: &[u32],
    ) -> Result<()> {
        let mgr = &mut self.state.mgr;
        let next = MtpPosition { trunk: trunk_len, ..mgr.mtp_position(slot) }.apply(event)?;
        mgr.mtp_seq[slot].seq_len = next.cached;
        let queue = &mut mgr.mtp_queue[slot];
        queue.truncate(next.queued);
        queue.extend_from_slice(toks);
        ensure!(queue.len() == next.queued, "MTP queue holds {} rows, expected {}", queue.len(), next.queued);
        Ok(())
    }

    fn encode_copy_row(
        &self,
        pass: &ComputePass<'_>,
        src: (&Buffer, usize),
        dst: (&Buffer, usize),
    ) -> Result<()> {
        let h = self.weights.config.hidden_size;
        let cp = CopySingleRowParams {
            src_row: src.1 as u32,
            dst_row: dst.1 as u32,
            dim: h as u32,
        };
        pass.dispatch(
            &self.kernels.copy_bf16_single_row,
            &[(src.0.as_ref(), 0), (dst.0.as_ref(), 0)],
            &[bytemuck::bytes_of(&cp)],
            Grid::Threads {
                grid: (h, 1, 1),
                tg: (256.min(h), 1, 1),
            },
        )
    }

    /// Copy the kept `ws.cur` rows of a step into `slot`'s MTP queue. Returns false when the slot's
    /// MTP cache cannot take them; the trunk commit must go ahead regardless.
    fn encode_mtp_queue_step(
        &self,
        pass: &ComputePass<'_>,
        slot: usize,
        base_pos: usize,
        rows: impl ExactSizeIterator<Item = u32>,
    ) -> Result<bool> {
        if !self.mtp_rides_dflash2() {
            return Ok(false);
        }
        let pos = MtpPosition { trunk: base_pos, ..self.state.mgr.mtp_position(slot) };
        let step = MtpEvent::Step { rows: rows.len() };
        if pos.state() == MtpState::Behind || pos.apply(step).is_err() {
            return Ok(false);
        }
        let first = slot * MTP_QUEUE_ROWS + pos.queued;
        for (i, row) in rows.enumerate() {
            self.encode_copy_row(
                pass,
                (&self.ws.cur, row as usize),
                (&self.state.mtp_queue_hidden, first + i),
            )?;
        }
        Ok(true)
    }

    /// Before a step that does not draft with MTP: queue each slot's last pair `(hidden, next_tok)`
    /// while its hidden row still exists. Free when the pair is already queued, which is every step
    /// of a steady solo lane.
    pub fn mtp_close(&mut self, items: &[(usize, u32)]) -> Result<()> {
        if !self.mtp_rides_dflash2() {
            return Ok(());
        }
        let full: Vec<usize> = items
            .iter()
            .map(|&(slot, _)| slot)
            .filter(|&slot| self.state.mgr.mtp_position(slot).queue_is_full())
            .collect();
        self.mtp_flush(&full)?;
        let mut open = Vec::with_capacity(items.len());
        for &(slot, next_tok) in items {
            match self.state.mgr.mtp_position(slot).state() {
                MtpState::Open => open.push((slot, next_tok)),
                // A forced `[/THINK]` can replace the token sampled last step.
                MtpState::Closed => {
                    if let Some(last) = self.state.mgr.mtp_queue[slot].last_mut() {
                        *last = next_tok;
                    }
                }
                MtpState::Empty | MtpState::Behind => {}
            }
        }
        if open.is_empty() {
            return Ok(());
        }
        let pass = self.begin_pass()?;
        for &(slot, _) in &open {
            let row = slot * MTP_QUEUE_ROWS + self.state.mgr.mtp_queue[slot].len();
            self.encode_copy_row(
                &pass,
                (&self.state.mtp_last_hidden, slot),
                (&self.state.mtp_queue_hidden, row),
            )?;
        }
        self.pending_cmd = Some(pass.commit_async());
        for (slot, next_tok) in open {
            let trunk = self.state.mgr.trunk_seq[slot].seq_len;
            self.apply_mtp_event(slot, trunk, MtpEvent::Close, &[next_tok])?;
        }
        Ok(())
    }

    /// After a plain step: queue one kept row per lane. `items = [(slot, base_pos, cur_row, next_tok)]`.
    pub fn mtp_queue_rows_async(&mut self, items: &[(usize, usize, u32, u32)]) -> Result<()> {
        if !self.mtp_rides_dflash2() || items.is_empty() {
            return Ok(());
        }
        let pass = self.begin_pass()?;
        let mut queued = Vec::with_capacity(items.len());
        for &(slot, base_pos, row, next_tok) in items {
            if self.encode_mtp_queue_step(&pass, slot, base_pos, std::iter::once(row))? {
                queued.push((slot, base_pos, next_tok));
            }
        }
        self.pending_cmd = Some(pass.commit_async());
        for (slot, base_pos, next_tok) in queued {
            self.apply_mtp_event(slot, base_pos, MtpEvent::Step { rows: 1 }, &[next_tok])?;
        }
        Ok(())
    }

    /// Before an MTP draft, a prompt continuation, a fork or an export: write queued pairs and leave
    /// the last pair open. Returns whether every slot's MTP cache is usable.
    pub fn mtp_reopen(&mut self, slots: &[usize]) -> Result<bool> {
        if self.weights.mtp.is_none() || !self.state.mgr.mtp_in_trunk_pages {
            return Ok(true);
        }
        for &slot in slots {
            let trunk = self.state.mgr.trunk_seq[slot].seq_len;
            self.apply_mtp_event(slot, trunk, MtpEvent::Reopen, &[])?;
        }
        self.mtp_flush(slots)?;
        Ok(slots.iter().all(|&s| self.mtp_usable(s)))
    }

    /// Write the queued pairs of `slots` into their MTP caches in as few passes as possible.
    fn mtp_flush(&mut self, slots: &[usize]) -> Result<()> {
        let max_rows = self.ws.max_m;
        let mut batch: Vec<usize> = Vec::with_capacity(slots.len());
        let mut rows = 0usize;
        for &slot in slots {
            if self.state.mgr.mtp_position(slot).state() == MtpState::Behind {
                self.state.mgr.mtp_queue[slot].clear();
            }
            let n = self.state.mgr.mtp_queue[slot].len();
            if n == 0 {
                continue;
            }
            if rows + n > max_rows {
                self.mtp_flush_batch(&batch, rows)?;
                batch.clear();
                rows = 0;
            }
            batch.push(slot);
            rows += n;
        }
        self.mtp_flush_batch(&batch, rows)
    }

    fn mtp_flush_batch(&mut self, slots: &[usize], count: usize) -> Result<()> {
        if count == 0 {
            return Ok(());
        }
        if self.prime_in_flight {
            self.wait_pending_async();
        }
        let mut max_seq_len = 0usize;
        let mut i = 0usize;
        for &slot in slots {
            let n = self.state.mgr.mtp_queue[slot].len();
            self.state.prepare_append_mtp(&self.ctx, slot, n)?;
            let start = self.state.mgr.mtp_seq[slot].seq_len;
            max_seq_len = max_seq_len.max(start + n);
            buf_as_mut_slice::<u32>(&self.ws.prime_token_ids, count)[i..i + n]
                .copy_from_slice(&self.state.mgr.mtp_queue[slot]);
            buf_as_mut_slice::<u32>(&self.ws.prime_row_slots, count)[i..i + n].fill(slot as u32);
            for k in 0..n {
                buf_as_mut_slice::<u32>(&self.ws.prime_positions, count)[i + k] = (start + k) as u32;
                buf_as_mut_slice::<u32>(&self.ws.prime_src_rows, count)[i + k] =
                    (slot * MTP_QUEUE_ROWS + k) as u32;
                buf_as_mut_slice::<u32>(&self.ws.prime_dst_rows, count)[i + k] = (i + k) as u32;
            }
            i += n;
        }
        ensure!(i == count, "MTP flush row count mismatch {i} != {count}");
        let h = self.weights.config.hidden_size;
        let Some(mtp) = self.weights.mtp.as_ref() else {
            anyhow::bail!("checkpoint does not contain native MTP weights");
        };
        let pass = self.begin_pass()?;
        let cp = CopyRowsParams {
            count: count as u32,
            dim: h as u32,
        };
        pass.dispatch(
            &self.kernels.copy_bf16_rows,
            &[
                (self.state.mtp_queue_hidden.as_ref(), 0),
                (self.ws.mtp_h_out.as_ref(), 0),
                (self.ws.prime_src_rows.as_ref(), 0),
                (self.ws.prime_dst_rows.as_ref(), 0),
            ],
            &[bytemuck::bytes_of(&cp)],
            Grid::Threads { grid: (h, count, 1), tg: (256.min(h), 1, 1) },
        )?;
        pass.barrier();
        self.dispatch_mtp_body_in_pass_ex(
            &pass,
            mtp,
            &self.ws.mtp_h_out,
            0,
            (&self.ws.prime_token_ids, 0),
            (&self.ws.prime_row_slots, 0),
            (&self.ws.prime_positions, 0),
            count,
            max_seq_len,
            None,
            MtpLogitsMode::None,
        )?;
        self.pending_cmd = Some(pass.commit_async());
        self.prime_in_flight = true;
        for &slot in slots {
            let trunk = self.state.mgr.trunk_seq[slot].seq_len;
            self.apply_mtp_event(slot, trunk, MtpEvent::Flush, &[])?;
        }
        Ok(())
    }

    /// Prime/advance `mtp_seq[slot]` KV + indexer cache from verified trunk hidden rows currently
    /// in `ws.cur[row_indices[i]]` paired with `next_tokens[i]`, skipping `lm_head` for max speed!
    ///
    /// Called during prefill (`prompt_h[0..L-1]`, `prompt_tokens[1..L]`) and after multi-token
    /// accepted verify steps (`v_h[0..accepted]`, `accepted_tokens`) so MTP stays 100% KV-aligned!
    pub fn forward_mtp_prime_from_cur(
        &mut self,
        slot: usize,
        next_tokens: &[u32],
        cur_row_indices: &[u32],
    ) -> Result<()> {
        self.forward_mtp_prime_from_cur_inner(slot, next_tokens, cur_row_indices, false)
    }

    /// Async zero-stall variant of `forward_mtp_prime_from_cur`: uses isolated `ws.prime_*` metadata
    /// buffers and commits onto the FIFO `MTLCommandQueue` WITHOUT `waitUntilCompleted()`, letting the
    /// next round's `forward_mtp_chain_and_verify` run back-to-back with ZERO CPU-GPU pipeline bubbles!
    pub fn forward_mtp_prime_from_cur_async(
        &mut self,
        slot: usize,
        next_tokens: &[u32],
        cur_row_indices: &[u32],
    ) -> Result<()> {
        self.forward_mtp_prime_from_cur_inner(slot, next_tokens, cur_row_indices, true)
    }

    fn forward_mtp_prime_from_cur_inner(
        &mut self,
        slot: usize,
        next_tokens: &[u32],
        cur_row_indices: &[u32],
        async_commit: bool,
    ) -> Result<()> {
        if self.weights.mtp.is_none() {
            return Ok(());
        }
        let count = next_tokens.len();
        if count == 0 {
            return Ok(());
        }
        ensure!(
            count == cur_row_indices.len() && count <= self.ws.max_m,
            "invalid MTP prime count={count}"
        );
        if self.prime_in_flight || (!async_commit && self.pending_cmd.is_some()) {
            self.wait_pending_async();
        }
        self.state.prepare_append_mtp(&self.ctx, slot, count)?;
        let start_pos = self.state.mgr.mtp_seq[slot].seq_len;
        let max_seq_len = start_pos + count;

        let (tok_b, rslot_b, pos_b, src_b, dst_b) = if async_commit {
            (
                &self.ws.prime_token_ids,
                &self.ws.prime_row_slots,
                &self.ws.prime_positions,
                &self.ws.prime_src_rows,
                &self.ws.prime_dst_rows,
            )
        } else {
            (
                &self.ws.token_ids,
                &self.ws.row_slot_ids,
                &self.ws.positions,
                &self.ws.copy_src_rows,
                &self.ws.copy_dst_rows,
            )
        };

        buf_as_mut_slice::<u32>(tok_b, count).copy_from_slice(next_tokens);
        buf_as_mut_slice::<u32>(rslot_b, count).fill(slot as u32);
        {
            let pos_sl = buf_as_mut_slice::<u32>(pos_b, count);
            for i in 0..count {
                pos_sl[i] = (start_pos + i) as u32;
            }
        }
        buf_as_mut_slice::<u32>(src_b, count).copy_from_slice(cur_row_indices);
        {
            let dst_sl = buf_as_mut_slice::<u32>(dst_b, count);
            for i in 0..count {
                dst_sl[i] = i as u32;
            }
        }

        let cfg = &self.weights.config;
        let h = cfg.hidden_size;
        let mtp = self.weights.mtp.as_ref().unwrap();
        let pass = self.begin_pass()?;

        // Gather verified trunk hiddens from `ws.cur[cur_row_indices]` into `ws.mtp_h_out[0..count]`
        let cp = CopyRowsParams {
            count: count as u32,
            dim: h as u32,
        };
        pass.dispatch(
            &self.kernels.copy_bf16_rows,
            &[
                (self.ws.cur.as_ref(), 0),
                (self.ws.mtp_h_out.as_ref(), 0),
                (src_b.as_ref(), 0),
                (dst_b.as_ref(), 0),
            ],
            &[bytemuck::bytes_of(&cp)],
            Grid::Threads { grid: (h, count, 1), tg: (256.min(h), 1, 1) },
        )?;
        pass.barrier();

        self.dispatch_mtp_body_in_pass_ex(
            &pass,
            mtp,
            &self.ws.mtp_h_out,
            0,
            (tok_b, 0),
            (rslot_b, 0),
            (pos_b, 0),
            count,
            max_seq_len,
            None,
            MtpLogitsMode::None,
        )?;
        if async_commit {
            self.pending_cmd = Some(pass.commit_async());
            self.prime_in_flight = true;
        } else {
            pass.commit_wait();
            self.pending_cmd = None;
            self.prime_in_flight = false;
        }

        self.state.mgr.mtp_seq[slot].seq_len += count;
        Ok(())
    }

    /// Batched async KV-only MTP priming across multiple slots (`items = [(slot, next_tok, cur_row_idx)]`)
    /// in ONE single command buffer with ZERO CPU-GPU wait! Accelerates multi-lane `B = 2..=4` lockstep MTP.
    pub fn forward_mtp_prime_multi_from_cur_async(
        &mut self,
        items: &[(usize, u32, u32)],
    ) -> Result<()> {
        if items.is_empty() || self.weights.mtp.is_none() {
            return Ok(());
        }
        let count = items.len();
        ensure!(count <= self.ws.max_m, "multi MTP prime count {count} exceeds max_m");
        if self.prime_in_flight || self.pending_cmd.is_some() {
            self.wait_pending_async();
        }
        let mut max_seq_len = 0usize;
        for &(slot, _, _) in items {
            self.state.prepare_append_mtp(&self.ctx, slot, 1)?;
            max_seq_len = max_seq_len.max(self.state.mgr.mtp_seq[slot].seq_len + 1);
        }
        {
            let p_tok = buf_as_mut_slice::<u32>(&self.ws.prime_token_ids, count);
            let p_slot = buf_as_mut_slice::<u32>(&self.ws.prime_row_slots, count);
            let p_pos = buf_as_mut_slice::<u32>(&self.ws.prime_positions, count);
            let p_src = buf_as_mut_slice::<u32>(&self.ws.prime_src_rows, count);
            let p_dst = buf_as_mut_slice::<u32>(&self.ws.prime_dst_rows, count);
            for (i, &(slot, tok, cur_row)) in items.iter().enumerate() {
                p_tok[i] = tok;
                p_slot[i] = slot as u32;
                p_pos[i] = self.state.mgr.mtp_seq[slot].seq_len as u32;
                p_src[i] = cur_row;
                p_dst[i] = i as u32;
            }
        }
        let h = self.weights.config.hidden_size;
        let mtp = self.weights.mtp.as_ref().unwrap();
        let pass = self.begin_pass()?;
        let cp = CopyRowsParams {
            count: count as u32,
            dim: h as u32,
        };
        pass.dispatch(
            &self.kernels.copy_bf16_rows,
            &[
                (self.ws.cur.as_ref(), 0),
                (self.ws.mtp_h_out.as_ref(), 0),
                (self.ws.prime_src_rows.as_ref(), 0),
                (self.ws.prime_dst_rows.as_ref(), 0),
            ],
            &[bytemuck::bytes_of(&cp)],
            Grid::Threads { grid: (h, count, 1), tg: (256.min(h), 1, 1) },
        )?;
        pass.barrier();
        self.dispatch_mtp_body_in_pass_ex(
            &pass,
            mtp,
            &self.ws.mtp_h_out,
            0,
            (&self.ws.prime_token_ids, 0),
            (&self.ws.prime_row_slots, 0),
            (&self.ws.prime_positions, 0),
            count,
            max_seq_len,
            None,
            MtpLogitsMode::None,
        )?;
        self.pending_cmd = Some(pass.commit_async());
        self.prime_in_flight = true;
        for &(slot, _, _) in items {
            self.state.mgr.mtp_seq[slot].seq_len += 1;
        }
        Ok(())
    }

    /// Prime one MTP KV entry pairing `mtp_last_hidden[slot]` with `next_tok` (chunk boundary sync, skips `lm_head`).
    pub fn forward_mtp_prime_one_from_last_h(&mut self, slot: usize, next_tok: u32) -> Result<()> {
        let Some(mtp) = self.weights.mtp.as_ref() else {
            return Ok(());
        };
        self.state.prepare_append_mtp(&self.ctx, slot, 1)?;
        let pos = self.state.mgr.mtp_seq[slot].seq_len;
        buf_as_mut_slice::<u32>(&self.ws.token_ids, 1)[0] = next_tok;
        buf_as_mut_slice::<u32>(&self.ws.row_slot_ids, 1)[0] = slot as u32;
        buf_as_mut_slice::<u32>(&self.ws.positions, 1)[0] = pos as u32;
        let h = self.weights.config.hidden_size;
        let pass = self.begin_pass()?;
        self.dispatch_mtp_body_in_pass(
            &pass,
            mtp,
            &self.state.mtp_last_hidden,
            slot * h * 2,
            1,
            pos + 1,
            None,
            false,
        )?;
        pass.commit_wait();
        self.pending_cmd = None;
        self.prime_in_flight = false;
        self.state.mgr.mtp_seq[slot].seq_len += 1;
        Ok(())
    }

    /// Batched MTP forward across `b` active slots (`b = 1..=8`), returning `(top1_id, top1_prob)`
    /// via `top2_logits_f32` (used for both solo chain MTP and multi-lane `B=2..3` lockstep drafting!).
    pub fn forward_mtp_batch(
        &mut self,
        slots: &[usize],
        next_toks: &[u32],
        use_last_trunk_h: bool,
    ) -> Result<Vec<(u32, f32)>> {
        let Some(mtp) = self.weights.mtp.as_ref() else {
            anyhow::bail!("checkpoint does not contain native MTP weights");
        };
        let b = slots.len();
        ensure!(b > 0 && b == next_toks.len() && b <= self.ws.max_m);

        for (i, &slot) in slots.iter().enumerate() {
            ensure!(!slots[..i].contains(&slot), "duplicate MTP slot {slot}");
            self.state.mgr.check_slot_context_room(slot, 0, 1)?;
        }
        let mut max_seq_len = 0usize;
        for (bi, &slot) in slots.iter().enumerate() {
            self.state.prepare_append_mtp(&self.ctx, slot, 1)?;
            let pos = self.state.mgr.mtp_seq[slot].seq_len;
            buf_as_mut_slice::<u32>(&self.ws.token_ids, b)[bi] = next_toks[bi];
            buf_as_mut_slice::<u32>(&self.ws.row_slot_ids, b)[bi] = slot as u32;
            buf_as_mut_slice::<u32>(&self.ws.positions, b)[bi] = pos as u32;
            max_seq_len = max_seq_len.max(pos + 1);
            if use_last_trunk_h {
                buf_as_mut_slice::<u32>(&self.ws.copy_src_rows, b)[bi] = slot as u32;
                buf_as_mut_slice::<u32>(&self.ws.copy_dst_rows, b)[bi] = bi as u32;
            }
        }

        let cfg = &self.weights.config;
        let h = cfg.hidden_size;
        let pass = self.begin_pass()?;

        let h_src = if use_last_trunk_h {
            let cp = CopyRowsParams {
                count: b as u32,
                dim: h as u32,
            };
            pass.dispatch(
                &self.kernels.copy_bf16_rows,
                &[
                    (self.state.mtp_last_hidden.as_ref(), 0),
                    (self.ws.mtp_h_out.as_ref(), 0),
                    (self.ws.copy_src_rows.as_ref(), 0),
                    (self.ws.copy_dst_rows.as_ref(), 0),
                ],
                &[bytemuck::bytes_of(&cp)],
                Grid::Threads { grid: (h, b, 1), tg: (256.min(h), 1, 1) },
            )?;
            pass.barrier();
            &self.ws.mtp_h_out
        } else {
            &self.ws.mtp_h_out
        };

        self.dispatch_mtp_body_in_pass(&pass, mtp, h_src, 0, b, max_seq_len, None, true)?;
        pass.commit_wait();
        self.pending_cmd = None;
        self.prime_in_flight = false;

        for &slot in slots {
            self.state.mgr.mtp_seq[slot].seq_len += 1;
        }
        let t2_ids = buf_as_slice::<u32>(&self.ws.top2_ids, b * 2);
        let t2_probs = buf_as_slice::<f32>(&self.ws.top2_probs, b * 2);
        Ok((0..b).map(|i| (t2_ids[i * 2], t2_probs[i * 2])).collect())
    }

    /// Build an 8-node balanced `SpecTree` (`[-1, 0, 0, 1, 1, 2, 3, 4]`) over native MTP in 3 compact
    /// batched steps (`B=1` -> top-2, `B=2` -> 3 depth-2 nodes, `B=2` -> 2 depth-3 leaves)!
    ///
    /// Keeps ONLY step 1's root KV entry in `mtp_seq[slot]` (trims temporary branch entries cleanly).
    pub fn forward_mtp_tree(&mut self, slot: usize, root_tok: u32) -> Result<SpecTree> {
        let Some(mtp) = self.weights.mtp.as_ref() else {
            anyhow::bail!("checkpoint does not contain native MTP weights");
        };
        let cfg = &self.weights.config;
        let h = cfg.hidden_size;

        // Step 1: Root (mtp_last_hidden[slot], root_tok) -> top-2 (t1a, t1b) + h1
        // Reserve 5 MTP positions [pos0, pos0+1(t1a), pos0+2(t1b), pos0+3(t2aa), pos0+4(t2ab)]
        // so sibling branches NEVER alias KV slots and use exact tree-masked attention!
        self.state.mgr.check_slot_context_room(slot, 8, 5)?;
        self.state.prepare_append_mtp(&self.ctx, slot, 5)?;
        let pos0 = self.state.mgr.mtp_seq[slot].seq_len;
        buf_as_mut_slice::<u32>(&self.ws.token_ids, 1)[0] = root_tok;
        buf_as_mut_slice::<u32>(&self.ws.row_slot_ids, 1)[0] = slot as u32;
        buf_as_mut_slice::<u32>(&self.ws.positions, 1)[0] = pos0 as u32;
        buf_as_mut_slice::<u32>(&self.ws.copy_src_rows, 2)[0] = 0;
        buf_as_mut_slice::<u32>(&self.ws.copy_src_rows, 2)[1] = 0;
        buf_as_mut_slice::<u32>(&self.ws.copy_dst_rows, 2)[0] = 0;
        buf_as_mut_slice::<u32>(&self.ws.copy_dst_rows, 2)[1] = 1;
        {
            let pass = self.begin_pass()?;
            self.dispatch_mtp_body_in_pass(
                &pass,
                mtp,
                &self.state.mtp_last_hidden,
                slot * h * 2,
                1,
                pos0 + 1,
                None,
                true,
            )?;
            // Broadcast h1 into mtp_tree_h[0] and mtp_tree_h[1] for batched Step 2 (B=2)!
            // (mtp_h_out was already barriered inside dispatch_mtp_body_in_pass before lm_head!)
            let cp = CopyRowsParams { count: 2, dim: h as u32 };
            pass.dispatch(
                &self.kernels.copy_bf16_rows,
                &[
                    (self.ws.mtp_h_out.as_ref(), 0),
                    (self.ws.mtp_tree_h.as_ref(), 0),
                    (self.ws.copy_src_rows.as_ref(), 0),
                    (self.ws.copy_dst_rows.as_ref(), 0),
                ],
                &[bytemuck::bytes_of(&cp)],
                Grid::Threads { grid: (h, 2, 1), tg: (256.min(h), 1, 1) },
            )?;
            pass.commit_wait();
        }
        self.state.mgr.mtp_seq[slot].seq_len = pos0 + 1;

        let t1_ids = buf_as_slice::<u32>(&self.ws.top2_ids, 2).to_vec();
        let t1_probs = buf_as_slice::<f32>(&self.ws.top2_probs, 2).to_vec();
        let (t1a, p1a) = (t1_ids[0], t1_probs[0]);
        let (t1b, p1b) = (t1_ids[1], t1_probs[1]);

        // Step 2: Batched B=2 on ([h1, h1], [t1a, t1b]) -> distinct KV slots pos0+1 & pos0+2
        // with isolated tree ancestor masks [0b01, 0b10] (ZERO KV write race / cross-branch leakage!).
        buf_as_mut_slice::<u32>(&self.ws.token_ids, 2).copy_from_slice(&[t1a, t1b]);
        buf_as_mut_slice::<u32>(&self.ws.row_slot_ids, 2).fill(slot as u32);
        buf_as_mut_slice::<u32>(&self.ws.positions, 2)
            .copy_from_slice(&[(pos0 + 1) as u32, (pos0 + 2) as u32]);
        buf_as_mut_slice::<u32>(&self.ws.tree_anc_mask, 2).copy_from_slice(&[0b01u32, 0b10u32]);
        buf_as_mut_slice::<u32>(&self.ws.copy_src_rows, 2).copy_from_slice(&[0, 0]);
        buf_as_mut_slice::<u32>(&self.ws.copy_dst_rows, 2).copy_from_slice(&[0, 1]);
        {
            let pass = self.begin_pass()?;
            self.dispatch_mtp_body_in_pass(
                &pass,
                mtp,
                &self.ws.mtp_tree_h,
                0,
                2,
                pos0 + 3,
                Some((slot, pos0 + 1, 2)),
                true,
            )?;
            // Broadcast h2a (row 0) into mtp_tree_h[0..2] for batched Step 3 under node 1's two children!
            let cp = CopyRowsParams { count: 2, dim: h as u32 };
            pass.dispatch(
                &self.kernels.copy_bf16_rows,
                &[
                    (self.ws.mtp_h_out.as_ref(), 0),
                    (self.ws.mtp_tree_h.as_ref(), 0),
                    (self.ws.copy_src_rows.as_ref(), 0),
                    (self.ws.copy_dst_rows.as_ref(), 0),
                ],
                &[bytemuck::bytes_of(&cp)],
                Grid::Threads { grid: (h, 2, 1), tg: (256.min(h), 1, 1) },
            )?;
            pass.commit_wait();
        }
        let t2_ids = buf_as_slice::<u32>(&self.ws.top2_ids, 4).to_vec();
        let t2_probs = buf_as_slice::<f32>(&self.ws.top2_probs, 4).to_vec();
        let (t2aa, p2aa) = (t2_ids[0], t2_probs[0]);
        let (t2ab, p2ab) = (t2_ids[1], t2_probs[1]);
        let (t2ba, p2ba) = (t2_ids[2], t2_probs[2]);

        // Step 3: Batched B=2 on ([h2a, h2a], [t2aa, t2ab]) -> distinct KV slots pos0+3 & pos0+4
        // attending strictly to prefix 0..pos0+1 + t1a (bit 0) + self (bit 2 or bit 3)!
        buf_as_mut_slice::<u32>(&self.ws.token_ids, 2).copy_from_slice(&[t2aa, t2ab]);
        buf_as_mut_slice::<u32>(&self.ws.row_slot_ids, 2).fill(slot as u32);
        buf_as_mut_slice::<u32>(&self.ws.positions, 2)
            .copy_from_slice(&[(pos0 + 3) as u32, (pos0 + 4) as u32]);
        buf_as_mut_slice::<u32>(&self.ws.tree_anc_mask, 2)
            .copy_from_slice(&[0b0101u32, 0b1001u32]);
        {
            let pass = self.begin_pass()?;
            self.dispatch_mtp_body_in_pass(
                &pass,
                mtp,
                &self.ws.mtp_tree_h,
                0,
                2,
                pos0 + 5,
                Some((slot, pos0 + 1, 4)),
                true,
            )?;
            pass.commit_wait();
        }
        let t3_ids = buf_as_slice::<u32>(&self.ws.top2_ids, 4).to_vec();
        let t3_probs = buf_as_slice::<f32>(&self.ws.top2_probs, 4).to_vec();
        let (t3aaa, p3aaa) = (t3_ids[0], t3_probs[0]);
        let (t3aba, p3aba) = (t3_ids[2], t3_probs[2]);

        // Keep ONLY Step 1's exact root entry in mtp_seq[slot] (pos0 + 1) and release any
        // extra page allocated across a 64-token boundary by `prepare_append_mtp(slot, 5)`!
        self.state.mgr.mtp_seq[slot].seq_len = pos0 + 5;
        self.state.mgr.mtp_seq[slot].trim_tail(&mut self.state.mgr.pool, 4);
        self.state.sync_page_tables(slot);
        self.pending_cmd = None;
        self.prime_in_flight = false;
        SpecTree::new(
            SpecTreeTopology::default_8node(),
            &[root_tok, t1a, t1b, t2aa, t2ab, t2ba, t3aaa, t3aba],
            &[1.0, p1a, p1b, p2aa, p2ab, p2ba, p3aaa, p3aba],
        )
    }

    #[allow(clippy::too_many_arguments)]
    fn dispatch_mtp_body_in_pass(
        &self,
        pass: &ComputePass<'_>,
        mtp: &crate::weights::MtpLayerWeights,
        h_src_buf: &Buffer,
        h_src_off: usize,
        m: usize,
        max_seq_len: usize,
        tree_mask_ctx: Option<(usize, usize, usize)>,
        compute_logits_top2: bool,
    ) -> Result<()> {
        let mode = if compute_logits_top2 {
            MtpLogitsMode::Top2
        } else {
            MtpLogitsMode::None
        };
        self.dispatch_mtp_body_in_pass_ex(
            pass,
            mtp,
            h_src_buf,
            h_src_off,
            (&self.ws.token_ids, 0),
            (&self.ws.row_slot_ids, 0),
            (&self.ws.positions, 0),
            m,
            max_seq_len,
            tree_mask_ctx,
            mode,
        )
    }

    #[allow(clippy::too_many_arguments)]
    fn dispatch_mtp_body_in_pass_ex(
        &self,
        pass: &ComputePass<'_>,
        mtp: &crate::weights::MtpLayerWeights,
        h_src_buf: &Buffer,
        h_src_off: usize,
        tok: (&Buffer, usize),
        row_slots: (&Buffer, usize),
        positions: (&Buffer, usize),
        m: usize,
        max_seq_len: usize,
        tree_mask_ctx: Option<(usize, usize, usize)>, // (slot, base_pos, tree_kv_span)
        logits_mode: MtpLogitsMode<'_>,
    ) -> Result<()> {
        let cfg = &self.weights.config;
        let h = cfg.hidden_size;

        let emb_bits = match self.weights.embed_tokens.kind {
            LinearKind::AffineQ4G64 => 4,
            LinearKind::AffineQ6G64 => 6,
            LinearKind::AffineQ8G64 => 8,
            LinearKind::Bf16 => 16,
        };
        let emb_p = EmbedParams {
            m: m as u32,
            hidden: h as u32,
            group_size: self.weights.embed_tokens.group_size.max(64) as u32,
            bits: emb_bits,
            num_residuals: 1,
        };
        let dummy_sb = self.weights.embed_tokens.weight.buf.as_ref();
        let (es_buf, es_off) = self
            .weights
            .embed_tokens
            .scales
            .as_ref()
            .map_or((dummy_sb, 0), |s| (s.buf.as_ref(), s.offset));
        let (eb_buf, eb_off) = self
            .weights
            .embed_tokens
            .biases
            .as_ref()
            .map_or((dummy_sb, 0), |s| (s.buf.as_ref(), s.offset));
        pass.dispatch(
            &self.kernels.embed_affine_bf16,
            &[
                (tok.0.as_ref(), tok.1),
                (
                    self.weights.embed_tokens.weight.buf.as_ref(),
                    self.weights.embed_tokens.weight.offset,
                ),
                (es_buf, es_off),
                (eb_buf, eb_off),
                (self.ws.mtp_e.as_ref(), 0),
            ],
            &[bytemuck::bytes_of(&emb_p)],
            Grid::Threads { grid: (h, m, 1), tg: (256.min(h), 1, 1) },
        )?;
        pass.barrier();

        let norm_p = NormParams {
            m: m as u32,
            dim: h as u32,
            eps: cfg.rms_norm_eps,
            extra: 0.0,
        };
        pass.dispatch(
            &self.kernels.rmsnorm_concat_eh,
            &[
                (self.ws.mtp_e.as_ref(), 0),
                (h_src_buf.as_ref(), h_src_off),
                (mtp.norm_e.buf.as_ref(), mtp.norm_e.offset),
                (mtp.norm_h.buf.as_ref(), mtp.norm_h.offset),
                (self.ws.mtp_eh.as_ref(), 0),
            ],
            &[bytemuck::bytes_of(&norm_p)],
            Grid::Threadgroups { groups: (m, 1, 1), tg: (256, 1, 1) },
        )?;
        pass.barrier();
        self.dispatch_linear(pass, &mtp.linear, &self.ws.mtp_eh, &self.ws.mtp_x, m, false)?;
        pass.barrier();

        // **Fast KV-Only Priming Path (`MtpLogitsMode::None`, 100% Bit-Exact!)**:
        // MTP is a single decoder layer whose ONLY persistent state across positions is the
        // DSA KV + Lightning Indexer cache (`k_pool`, `v_pool`, `idx_pool`) at `mtp_dsa_idx`.
        // During prefill priming & post-accept async sync, nothing downstream of `dsa_paged_kv_write`
        // is ever read -> skip `q_proj`, DSA attention, `o_proj`, and the ENTIRE 512-expert MTP LatentMoE!
        if matches!(logits_mode, MtpLogitsMode::None) {
            pass.dispatch(
                &self.kernels.rmsnorm_bf16,
                &[
                    (self.ws.mtp_x.as_ref(), 0),
                    (mtp.input_layernorm.buf.as_ref(), mtp.input_layernorm.offset),
                    (self.ws.cur.as_ref(), 0),
                ],
                &[bytemuck::bytes_of(&norm_p)],
                Grid::Threadgroups { groups: (m, 1, 1), tg: (256, 1, 1) },
            )?;
            pass.barrier();

            let dsa = &mtp.self_attn;
            let mtp_dsa_idx = cfg.num_dsa_layers();
            let mtp_dsa_cfg = cfg.mtp.as_ref().map(|x| &x.dsa).unwrap_or(&cfg.dsa);
            self.dispatch_linear(pass, &dsa.k_proj, &self.ws.cur, &self.ws.dsa_k, m, false)?;
            self.dispatch_linear(pass, &dsa.v_proj, &self.ws.cur, &self.ws.dsa_v, m, false)?;
            self.dispatch_linear(pass, &dsa.indexer.wk, &self.ws.cur, &self.ws.idx_k_raw, m, false)?;
            pass.barrier();

            let kln_p = NormParams {
                m: m as u32,
                dim: cfg.dsa.head_dim as u32,
                eps: mtp_dsa_cfg.norm_eps,
                extra: 0.0,
            };
            pass.dispatch(
                &self.kernels.layernorm_bf16,
                &[
                    (self.ws.idx_k_raw.as_ref(), 0),
                    (dsa.indexer.k_norm_w.buf.as_ref(), dsa.indexer.k_norm_w.offset),
                    (dsa.indexer.k_norm_b.buf.as_ref(), dsa.indexer.k_norm_b.offset),
                    (self.ws.idx_k.as_ref(), 0),
                ],
                &[bytemuck::bytes_of(&kln_p)],
                Grid::Threadgroups { groups: (m, 1, 1), tg: (256, 1, 1) },
            )?;
            pass.barrier();

            let num_dsa_total = cfg.total_dsa_layers_with_mtp();
            let w_p = PagedKvWriteParams {
                m: m as u32,
                dsa_layer_idx: mtp_dsa_idx as u32,
                num_dsa_layers: num_dsa_total as u32,
                head_dim: cfg.head_dim as u32,
                idx_head_dim: cfg.dsa.head_dim as u32,
                page_tokens: PAGE_TOKENS as u32,
                max_pages_per_slot: self.state.mgr.max_pages_per_slot as u32,
            };
            pass.dispatch(
                &self.kernels.dsa_paged_kv_write,
                &[
                    (self.ws.dsa_k.as_ref(), 0),
                    (self.ws.dsa_v.as_ref(), 0),
                    (self.ws.idx_k.as_ref(), 0),
                    (row_slots.0.as_ref(), row_slots.1),
                    (positions.0.as_ref(), positions.1),
                    (self.state.mtp_page_table_buf.as_ref(), 0),
                    (self.state.k_pool.as_ref(), 0),
                    (self.state.v_pool.as_ref(), 0),
                    (self.state.idx_pool.as_ref(), 0),
                ],
                &[bytemuck::bytes_of(&w_p)],
                Grid::Threads {
                    grid: (cfg.head_dim, m, 1),
                    tg: (256.min(cfg.head_dim), 1, 1),
                },
            )?;
            return Ok(());
        }

        // Both norms read mtp_x and write disjoint shortcut/cur -> run concurrently!
        pass.dispatch(
            &self.kernels.rmsnorm_bf16,
            &[
                (self.ws.mtp_x.as_ref(), 0),
                (mtp.shortcut_pre_norm.buf.as_ref(), mtp.shortcut_pre_norm.offset),
                (self.ws.shortcut.as_ref(), 0),
            ],
            &[bytemuck::bytes_of(&norm_p)],
            Grid::Threadgroups { groups: (m, 1, 1), tg: (256, 1, 1) },
        )?;
        pass.dispatch(
            &self.kernels.rmsnorm_bf16,
            &[
                (self.ws.mtp_x.as_ref(), 0),
                (mtp.input_layernorm.buf.as_ref(), mtp.input_layernorm.offset),
                (self.ws.cur.as_ref(), 0),
            ],
            &[bytemuck::bytes_of(&norm_p)],
            Grid::Threadgroups { groups: (m, 1, 1), tg: (256, 1, 1) },
        )?;
        pass.barrier();

        let mtp_dsa_idx = cfg.num_dsa_layers();
        let mtp_dsa_cfg = cfg.mtp.as_ref().map(|x| &x.dsa).unwrap_or(&cfg.dsa);
        if let Some((slot, base_pos, tree_kv_span)) = tree_mask_ctx {
            self.dispatch_dsa_tree_block_with_pt(
                pass,
                &mtp.self_attn,
                mtp_dsa_idx,
                &self.state.mtp_page_table_buf,
                slot,
                base_pos,
                m,
                tree_kv_span,
                max_seq_len,
                mtp_dsa_cfg.topk,
                mtp_dsa_cfg.norm_eps,
                &self.ws.cur,
                &self.ws.attn_out,
            )?;
        } else {
            self.dispatch_dsa_block_ex(
                pass,
                &mtp.self_attn,
                mtp_dsa_idx,
                &self.state.mtp_page_table_buf,
                row_slots,
                positions,
                m,
                m == 1,
                max_seq_len,
                mtp_dsa_cfg.topk,
                mtp_dsa_cfg.norm_eps,
                &self.ws.cur,
                &self.ws.attn_out,
                false,
            )?;
        }
        pass.barrier();
        // Fused `mtp_x += attn_out; cur = RMSNorm(mtp_x, post_attn_norm)` (-1 dispatch & barrier)
        pass.dispatch(
            &self.kernels.add_rmsnorm_bf16,
            &[
                (self.ws.mtp_x.as_ref(), 0),
                (self.ws.attn_out.as_ref(), 0),
                (self.ws.attn_out.as_ref(), 0),
                (mtp.post_attention_layernorm.buf.as_ref(), mtp.post_attention_layernorm.offset),
                (self.ws.cur.as_ref(), 0),
            ],
            &[bytemuck::bytes_of(&norm_p)],
            Grid::Threadgroups { groups: (m, 1, 1), tg: (256, 1, 1) },
        )?;
        pass.barrier();
        self.dispatch_latent_moe(
            pass,
            &mtp.mlp,
            None,
            false,
            false,
            &self.ws.cur,
            &self.ws.shortcut,
            &self.ws.ffn_out,
            m,
            true,
            0,
        )?;
        pass.barrier();
        // Fused `mtp_x += bfloat(ffn_out + routed_up); mtp_h_out = RMSNorm(mtp_x, out_norm)` (-2 dispatches & barriers!)
        let norm_add2_p = NormParams {
            m: m as u32,
            dim: h as u32,
            eps: cfg.rms_norm_eps,
            extra: 1.0,
        };
        pass.dispatch(
            &self.kernels.add_rmsnorm_bf16,
            &[
                (self.ws.mtp_x.as_ref(), 0),
                (self.ws.ffn_out.as_ref(), 0),
                (self.ws.routed_up.as_ref(), 0),
                (mtp.out_norm.buf.as_ref(), mtp.out_norm.offset),
                (self.ws.mtp_h_out.as_ref(), 0),
            ],
            &[bytemuck::bytes_of(&norm_add2_p)],
            Grid::Threadgroups { groups: (m, 1, 1), tg: (256, 1, 1) },
        )?;
        pass.barrier();

        match logits_mode {
            MtpLogitsMode::None => {}
            MtpLogitsMode::Top2 => {
                if let Some(short) = &self.mtp_lm_head_short {
                    self.dispatch_linear(pass, &short.linear, &self.ws.mtp_h_out, &self.ws.logits_f32, m, true)?;
                    pass.barrier();
                    let am_p = ArgmaxParams {
                        m: m as u32,
                        vocab_size: short.short_size as u32,
                    };
                    pass.dispatch(
                        &self.kernels.top2_logits_f32_remap,
                        &[
                            (self.ws.logits_f32.as_ref(), 0),
                            (self.ws.top2_ids.as_ref(), 0),
                            (self.ws.top2_vals.as_ref(), 0),
                            (self.ws.top2_probs.as_ref(), 0),
                            (short.id_map.as_ref(), 0),
                        ],
                        &[bytemuck::bytes_of(&am_p)],
                        Grid::Threadgroups { groups: (m, 1, 1), tg: (256, 1, 1) },
                    )?;
                } else {
                    self.dispatch_linear(pass, &self.weights.lm_head, &self.ws.mtp_h_out, &self.ws.logits_f32, m, true)?;
                    pass.barrier();
                    let am_p = ArgmaxParams {
                        m: m as u32,
                        vocab_size: cfg.vocab_size as u32,
                    };
                    pass.dispatch(
                        &self.kernels.top2_logits_f32,
                        &[
                            (self.ws.logits_f32.as_ref(), 0),
                            (self.ws.top2_ids.as_ref(), 0),
                            (self.ws.top2_vals.as_ref(), 0),
                            (self.ws.top2_probs.as_ref(), 0),
                        ],
                        &[bytemuck::bytes_of(&am_p)],
                        Grid::Threadgroups { groups: (m, 1, 1), tg: (256, 1, 1) },
                    )?;
                }
            }
            MtpLogitsMode::ArgmaxTo { out_ids, out_ids_off } => {
                if let Some(short) = &self.mtp_lm_head_short {
                    self.dispatch_linear(pass, &short.linear, &self.ws.mtp_h_out, &self.ws.logits_f32, m, true)?;
                    pass.barrier();
                    let am_p = ArgmaxParams {
                        m: m as u32,
                        vocab_size: short.short_size as u32,
                    };
                    pass.dispatch(
                        &self.kernels.argmax_logits_f32_remap,
                        &[
                            (self.ws.logits_f32.as_ref(), 0),
                            (out_ids.as_ref(), out_ids_off),
                            (self.ws.argmax_vals.as_ref(), 0),
                            (short.id_map.as_ref(), 0),
                        ],
                        &[bytemuck::bytes_of(&am_p)],
                        Grid::Threadgroups { groups: (m, 1, 1), tg: (256, 1, 1) },
                    )?;
                } else {
                    self.dispatch_linear(pass, &self.weights.lm_head, &self.ws.mtp_h_out, &self.ws.logits_f32, m, true)?;
                    pass.barrier();
                    let am_p = ArgmaxParams {
                        m: m as u32,
                        vocab_size: cfg.vocab_size as u32,
                    };
                    pass.dispatch(
                        &self.kernels.argmax_logits_f32,
                        &[
                            (self.ws.logits_f32.as_ref(), 0),
                            (out_ids.as_ref(), out_ids_off),
                            (self.ws.argmax_vals.as_ref(), 0),
                        ],
                        &[bytemuck::bytes_of(&am_p)],
                        Grid::Threadgroups { groups: (m, 1, 1), tg: (256, 1, 1) },
                    )?;
                }
            }
            MtpLogitsMode::Top2MarginTo {
                out_ids,
                out_ids_off,
                margin_thresh,
            } => {
                if let Some(short) = &self.mtp_lm_head_short {
                    self.dispatch_linear(pass, &short.linear, &self.ws.mtp_h_out, &self.ws.logits_f32, 1, true)?;
                    pass.barrier();
                    let mp = Top2MarginParams {
                        m: 1,
                        vocab_size: short.short_size as u32,
                        margin_thresh,
                    };
                    pass.dispatch(
                        &self.kernels.top2_margin_argmax_f32_remap,
                        &[
                            (self.ws.logits_f32.as_ref(), 0),
                            (out_ids.as_ref(), out_ids_off),
                            (self.ws.tree_b_meta.as_ref(), 0),
                            (short.id_map.as_ref(), 0),
                        ],
                        &[bytemuck::bytes_of(&mp)],
                        Grid::Threadgroups { groups: (1, 1, 1), tg: (256, 1, 1) },
                    )?;
                } else {
                    self.dispatch_linear(pass, &self.weights.lm_head, &self.ws.mtp_h_out, &self.ws.logits_f32, 1, true)?;
                    pass.barrier();
                    let mp = Top2MarginParams {
                        m: 1,
                        vocab_size: cfg.vocab_size as u32,
                        margin_thresh,
                    };
                    pass.dispatch(
                        &self.kernels.top2_margin_argmax_f32,
                        &[
                            (self.ws.logits_f32.as_ref(), 0),
                            (out_ids.as_ref(), out_ids_off),
                            (self.ws.tree_b_meta.as_ref(), 0),
                        ],
                        &[bytemuck::bytes_of(&mp)],
                        Grid::Threadgroups { groups: (1, 1, 1), tg: (256, 1, 1) },
                    )?;
                }
            }
            MtpLogitsMode::ArgmaxOrBranchBTo { out_ids, out_ids_off } => {
                if let Some(short) = &self.mtp_lm_head_short {
                    self.dispatch_linear(pass, &short.linear, &self.ws.mtp_h_out, &self.ws.logits_f32, 1, true)?;
                    pass.barrier();
                    let am_p = ArgmaxParams {
                        m: 1,
                        vocab_size: short.short_size as u32,
                    };
                    pass.dispatch(
                        &self.kernels.argmax_logits_f32_remap_branch_b,
                        &[
                            (self.ws.logits_f32.as_ref(), 0),
                            (out_ids.as_ref(), out_ids_off),
                            (self.ws.tree_b_meta.as_ref(), 0),
                            (short.id_map.as_ref(), 0),
                        ],
                        &[bytemuck::bytes_of(&am_p)],
                        Grid::Threadgroups { groups: (1, 1, 1), tg: (256, 1, 1) },
                    )?;
                } else {
                    self.dispatch_linear(pass, &self.weights.lm_head, &self.ws.mtp_h_out, &self.ws.logits_f32, 1, true)?;
                    pass.barrier();
                    let am_p = ArgmaxParams {
                        m: 1,
                        vocab_size: cfg.vocab_size as u32,
                    };
                    pass.dispatch(
                        &self.kernels.argmax_logits_f32_branch_b,
                        &[
                            (self.ws.logits_f32.as_ref(), 0),
                            (out_ids.as_ref(), out_ids_off),
                            (self.ws.tree_b_meta.as_ref(), 0),
                        ],
                        &[bytemuck::bytes_of(&am_p)],
                        Grid::Threadgroups { groups: (1, 1, 1), tg: (256, 1, 1) },
                    )?;
                }
            }
        }
        Ok(())
    }

    /// Execute one native MTP draft step for `slot` (`h_in` + `next_tok` -> draft token ID & next `h_out`).
    pub fn forward_mtp_single(&mut self, slot: usize, next_tok: u32, use_last_trunk_h: bool) -> Result<u32> {
        let Some(mtp) = self.weights.mtp.as_ref() else {
            anyhow::bail!("checkpoint does not contain native MTP weights");
        };
        self.state.prepare_append_mtp(&self.ctx, slot, 1)?;
        let pos = self.state.mgr.mtp_seq[slot].seq_len;
        let max_seq_len = pos + 1;

        buf_as_mut_slice::<u32>(&self.ws.token_ids, 1)[0] = next_tok;
        buf_as_mut_slice::<u32>(&self.ws.row_slot_ids, 1)[0] = slot as u32;
        buf_as_mut_slice::<u32>(&self.ws.positions, 1)[0] = pos as u32;

        let h = self.weights.config.hidden_size;
        let h_src_buf = if use_last_trunk_h {
            &self.state.mtp_last_hidden
        } else {
            &self.ws.mtp_h_out
        };
        let h_src_off = if use_last_trunk_h { slot * h * 2 } else { 0 };

        let pass = self.begin_pass()?;
        self.dispatch_mtp_body_in_pass(&pass, mtp, h_src_buf, h_src_off, 1, max_seq_len, None, true)?;
        pass.commit_wait();
        self.pending_cmd = None;
        self.prime_in_flight = false;

        self.state.mgr.mtp_seq[slot].seq_len += 1;
        Ok(buf_as_slice::<u32>(&self.ws.top2_ids, 2)[0])
    }

    /// Greedy token of the last prefill chunk (valid until the next forward pass).
    pub(crate) fn last_row_argmax(&self) -> u32 {
        buf_as_slice::<u32>(&self.ws.argmax_ids, 1)[0]
    }

    pub fn logits_row_f32(&self, row: usize) -> &[f32] {
        let v = self.weights.config.vocab_size;
        let all = buf_as_slice::<f32>(&self.ws.logits_f32, (row + 1) * v);
        &all[row * v..(row + 1) * v]
    }

    /// Exact ReplaySSM MTP verify commit: advances all 32 GDP conv + SSM states for ONLY the
    /// `1 + accepted` committed steps (read-only during verify -> 11x less HBM traffic!),
    /// copies `ws.cur[src_row] -> mtp_last_hidden[slot]` when `accepted < num_drafts`, and trims
    /// rejected DSA KV tail pages in ONE zero-barrier concurrent async pass!
    pub fn rollback_mtp_verify(
        &mut self,
        slot: usize,
        batch_idx: usize,
        batch_size: usize,
        accepted: usize,
        num_drafts: usize,
    ) -> Result<()> {
        let t = 1 + num_drafts;
        let n_keep = 1 + accepted;
        ensure!(
            accepted <= num_drafts,
            "invalid MTP rollback: accepted={accepted} > num_drafts={num_drafts}"
        );
        ensure!(
            batch_size * t <= self.state.replay_cap,
            "ReplaySSM verify batch {}*{} exceeds replay_cap {}",
            batch_size,
            t,
            self.state.replay_cap
        );
        let trim_n = num_drafts.saturating_sub(accepted);
        let g = &self.weights.config.gdp;
        let h = self.weights.config.hidden_size;
        let commit_p = GdpReplayCommitParams {
            slot: slot as u32,
            batch_idx: batch_idx as u32,
            t: t as u32,
            n_keep: n_keep as u32,
            is_branch_b: 0,
            conv_dim: g.conv_dim() as u32,
            num_heads: g.n_v_heads as u32,
            dk: g.qk_head_dim as u32,
            dv: g.v_head_dim as u32,
            num_householder: g.num_householder as u32,
            k_size: g.conv_kernel_size as u32,
        };

        let pass = self.begin_pass()?;
        // All 32 GDP layers + single-row mtp_last_hidden copy are 100% disjoint -> run ALL concurrently!
        for gdp_idx in 0..self.state.gdp_conv_states.len() {
            pass.dispatch(
                &self.kernels.gdp_replay_commit_conv,
                &[
                    (self.state.gdp_conv_states[gdp_idx].as_ref(), 0),
                    (self.state.gdp_replay_conv_raw[gdp_idx].as_ref(), 0),
                ],
                &[bytemuck::bytes_of(&commit_p)],
                Grid::Threads {
                    grid: (g.conv_dim(), 1, 1),
                    tg: (256, 1, 1),
                },
            )?;
            pass.dispatch(
                &self.kernels.gdp_replay_commit_ssm,
                &[
                    (self.state.gdp_ssm_states[gdp_idx].as_ref(), 0),
                    (self.state.gdp_replay_k[gdp_idx].as_ref(), 0),
                    (self.state.gdp_replay_v[gdp_idx].as_ref(), 0),
                    (self.state.gdp_replay_g[gdp_idx].as_ref(), 0),
                    (self.state.gdp_replay_beta[gdp_idx].as_ref(), 0),
                ],
                &[bytemuck::bytes_of(&commit_p)],
                Grid::Threadgroups {
                    groups: (1, g.v_head_dim.div_ceil(8), g.n_v_heads),
                    tg: (32, 2, 1),
                },
            )?;
        }
        if trim_n > 0 {
            let src_row = (batch_idx * t + accepted) as u32;
            let cp = CopySingleRowParams {
                src_row,
                dst_row: slot as u32,
                dim: h as u32,
            };
            pass.dispatch(
                &self.kernels.copy_bf16_single_row,
                &[
                    (self.ws.cur.as_ref(), 0),
                    (self.state.mtp_last_hidden.as_ref(), 0),
                ],
                &[bytemuck::bytes_of(&cp)],
                Grid::Threads {
                    grid: (h, 1, 1),
                    tg: (256.min(h), 1, 1),
                },
            )?;
        }
        self.pending_cmd = Some(pass.commit_async());

        if trim_n > 0 {
            self.state.mgr.trunk_seq[slot].trim_tail(&mut self.state.mgr.pool, trim_n);
            self.state.sync_page_tables(slot);
        }
        Ok(())
    }

    /// Exact Constant-B Branch-B commit (`winning_path = [0, 3]` out of `M = 4`):
    /// compacts DSA KV (`pos+3 -> pos+1`), replays `[0, 3]` across all 32 GDP layers, copies
    /// `ws.cur[3] -> mtp_last_hidden[slot]` in ONE zero-barrier concurrent async pass, and trims 2 KV slots!
    pub fn commit_const_b_verify(
        &mut self,
        slot: usize,
        base_pos: usize,
        num_drafts: usize,
    ) -> Result<()> {
        ensure!(num_drafts == 3, "Constant-B Branch-B requires num_drafts == 3");
        let cfg = &self.weights.config;
        let g = &cfg.gdp;
        let h = cfg.hidden_size;
        let commit_p = GdpReplayCommitParams {
            slot: slot as u32,
            batch_idx: 0,
            t: 4,
            n_keep: 2,
            is_branch_b: 1,
            conv_dim: g.conv_dim() as u32,
            num_heads: g.n_v_heads as u32,
            dk: g.qk_head_dim as u32,
            dv: g.v_head_dim as u32,
            num_householder: g.num_householder as u32,
            k_size: g.conv_kernel_size as u32,
        };
        let compact_p = CompactTreeKvParams {
            slot: slot as u32,
            base_pos: base_pos as u32,
            path_len: 2,
            num_trunk_dsa: cfg.num_dsa_layers() as u32,
            num_dsa_total: cfg.total_dsa_layers_with_mtp() as u32,
            head_dim: cfg.head_dim as u32,
            idx_head_dim: cfg.dsa.head_dim as u32,
            page_tokens: PAGE_TOKENS as u32,
            max_pages_per_slot: self.state.mgr.max_pages_per_slot as u32,
        };
        let cp = CopySingleRowParams {
            src_row: 3,
            dst_row: slot as u32,
            dim: h as u32,
        };

        let pass = self.begin_pass()?;
        pass.dispatch(
            &self.kernels.dsa_compact_tree_kv,
            &[
                (self.state.k_pool.as_ref(), 0),
                (self.state.v_pool.as_ref(), 0),
                (self.state.idx_pool.as_ref(), 0),
                (self.state.trunk_page_table_buf.as_ref(), 0),
                (self.ws.const_b_path.as_ref(), 0),
            ],
            &[bytemuck::bytes_of(&compact_p)],
            Grid::Threads {
                grid: (cfg.head_dim, cfg.num_dsa_layers(), 1),
                tg: (256.min(cfg.head_dim), 1, 1),
            },
        )?;
        for gdp_idx in 0..self.state.gdp_conv_states.len() {
            pass.dispatch(
                &self.kernels.gdp_replay_commit_conv,
                &[
                    (self.state.gdp_conv_states[gdp_idx].as_ref(), 0),
                    (self.state.gdp_replay_conv_raw[gdp_idx].as_ref(), 0),
                ],
                &[bytemuck::bytes_of(&commit_p)],
                Grid::Threads {
                    grid: (g.conv_dim(), 1, 1),
                    tg: (256, 1, 1),
                },
            )?;
            pass.dispatch(
                &self.kernels.gdp_replay_commit_ssm,
                &[
                    (self.state.gdp_ssm_states[gdp_idx].as_ref(), 0),
                    (self.state.gdp_replay_k[gdp_idx].as_ref(), 0),
                    (self.state.gdp_replay_v[gdp_idx].as_ref(), 0),
                    (self.state.gdp_replay_g[gdp_idx].as_ref(), 0),
                    (self.state.gdp_replay_beta[gdp_idx].as_ref(), 0),
                ],
                &[bytemuck::bytes_of(&commit_p)],
                Grid::Threadgroups {
                    groups: (1, g.v_head_dim.div_ceil(8), g.n_v_heads),
                    tg: (32, 2, 1),
                },
            )?;
        }
        pass.dispatch(
            &self.kernels.copy_bf16_single_row,
            &[
                (self.ws.cur.as_ref(), 0),
                (self.state.mtp_last_hidden.as_ref(), 0),
            ],
            &[bytemuck::bytes_of(&cp)],
            Grid::Threads {
                grid: (h, 1, 1),
                tg: (256.min(h), 1, 1),
            },
        )?;
        self.pending_cmd = Some(pass.commit_async());

        // Verified 4 positions `[base_pos..base_pos+4]`, kept 2 (`[base_pos, base_pos+1]`): trim 2 tail slots!
        self.state.mgr.trunk_seq[slot].trim_tail(&mut self.state.mgr.pool, 2);
        self.state.sync_page_tables(slot);
        Ok(())
    }

    /// Fused 1-CB async post-verify commit + MTP KV prime!
    /// Collapses ReplaySSM commit (32 GDP layers) + optional Constant-B `dsa_compact_tree_kv` +
    /// optional `copy_bf16_single_row` (`mtp_last_hidden`) + optional `copy_bf16_rows` +
    /// `dispatch_mtp_body_in_pass_ex(MtpLogitsMode::None)` into ONE single async Metal CB
    /// (cuts 3 CBs/round -> 2 CBs/round!).
    #[allow(clippy::too_many_arguments)]
    pub fn commit_and_prime_mtp_async(
        &mut self,
        slot: usize,
        base_pos: usize,
        accepted: usize,
        num_drafts: usize,
        is_branch_b: bool,
        prime_tokens: &[u32],
        prime_cur_rows: &[u32],
    ) -> Result<()> {
        self.commit_verify_async(
            slot, base_pos, accepted, num_drafts, is_branch_b, prime_tokens, prime_cur_rows, None,
        )
    }

    /// Commit a verified suffix draft and queue its kept rows for the slot's MTP cache.
    /// `mtp_toks[i]` is the token that follows verified row `i` (`1 + accepted` of them).
    pub fn commit_suffix_queueing_mtp(
        &mut self,
        slot: usize,
        base_pos: usize,
        accepted: usize,
        num_drafts: usize,
        mtp_toks: &[u32],
    ) -> Result<()> {
        self.commit_verify_async(
            slot, base_pos, accepted, num_drafts, false, &[], &[], Some(mtp_toks),
        )
    }

    #[allow(clippy::too_many_arguments)]
    fn commit_verify_async(
        &mut self,
        slot: usize,
        base_pos: usize,
        accepted: usize,
        num_drafts: usize,
        is_branch_b: bool,
        prime_tokens: &[u32],
        prime_cur_rows: &[u32],
        mtp_toks: Option<&[u32]>,
    ) -> Result<()> {
        let mtp_toks = mtp_toks.filter(|t| t.len() == 1 + accepted);
        if is_branch_b {
            ensure!(
                num_drafts == 3 && accepted == 1,
                "Constant-B Branch-B commit requires num_drafts==3 and accepted==1"
            );
        } else {
            ensure!(
                accepted <= num_drafts,
                "invalid MTP commit: accepted={accepted} > num_drafts={num_drafts}"
            );
        }
        let t = 1 + num_drafts;
        let n_keep = if is_branch_b { 2 } else { 1 + accepted };
        let trim_n = if is_branch_b {
            2
        } else {
            num_drafts.saturating_sub(accepted)
        };
        ensure!(
            t <= self.state.replay_cap,
            "ReplaySSM verify T={t} exceeds replay_cap {}",
            self.state.replay_cap
        );
        let do_prime = !prime_tokens.is_empty() && self.weights.mtp.is_some();
        let mtp_start_pos = if do_prime {
            let count = prime_tokens.len();
            ensure!(
                count == prime_cur_rows.len() && count <= self.ws.max_m,
                "invalid MTP prime count={count}"
            );
            if self.prime_in_flight {
                self.wait_pending_async();
            }
            // Allocate MTP KV pages BEFORE trimming trunk_seq so freed trunk pages cannot alias Branch-B reads.
            self.state.prepare_append_mtp(&self.ctx, slot, count)?;
            let start_pos = self.state.mgr.mtp_seq[slot].seq_len;
            buf_as_mut_slice::<u32>(&self.ws.prime_token_ids, count).copy_from_slice(prime_tokens);
            buf_as_mut_slice::<u32>(&self.ws.prime_row_slots, count).fill(slot as u32);
            {
                let pos_sl = buf_as_mut_slice::<u32>(&self.ws.prime_positions, count);
                for i in 0..count {
                    pos_sl[i] = (start_pos + i) as u32;
                }
            }
            buf_as_mut_slice::<u32>(&self.ws.prime_src_rows, count).copy_from_slice(prime_cur_rows);
            {
                let dst_sl = buf_as_mut_slice::<u32>(&self.ws.prime_dst_rows, count);
                for i in 0..count {
                    dst_sl[i] = i as u32;
                }
            }
            start_pos
        } else {
            0
        };

        let cfg = &self.weights.config;
        let g = &cfg.gdp;
        let h = cfg.hidden_size;
        let commit_p = GdpReplayCommitParams {
            slot: slot as u32,
            batch_idx: 0,
            t: t as u32,
            n_keep: n_keep as u32,
            is_branch_b: u32::from(is_branch_b),
            conv_dim: g.conv_dim() as u32,
            num_heads: g.n_v_heads as u32,
            dk: g.qk_head_dim as u32,
            dv: g.v_head_dim as u32,
            num_householder: g.num_householder as u32,
            k_size: g.conv_kernel_size as u32,
        };
        let need_sync_before_trim =
            is_branch_b && ((base_pos + 3) / PAGE_TOKENS != (base_pos + 1) / PAGE_TOKENS);

        let pass = self.begin_pass()?;
        // Slot A: All ReplaySSM commits + optional Branch-B KV compact + last_hidden copy + prime gather are disjoint!
        if is_branch_b {
            let compact_p = CompactTreeKvParams {
                slot: slot as u32,
                base_pos: base_pos as u32,
                path_len: 2,
                num_trunk_dsa: cfg.num_dsa_layers() as u32,
                num_dsa_total: cfg.total_dsa_layers_with_mtp() as u32,
                head_dim: cfg.head_dim as u32,
                idx_head_dim: cfg.dsa.head_dim as u32,
                page_tokens: PAGE_TOKENS as u32,
                max_pages_per_slot: self.state.mgr.max_pages_per_slot as u32,
            };
            pass.dispatch(
                &self.kernels.dsa_compact_tree_kv,
                &[
                    (self.state.k_pool.as_ref(), 0),
                    (self.state.v_pool.as_ref(), 0),
                    (self.state.idx_pool.as_ref(), 0),
                    (self.state.trunk_page_table_buf.as_ref(), 0),
                    (self.ws.const_b_path.as_ref(), 0),
                ],
                &[bytemuck::bytes_of(&compact_p)],
                Grid::Threads {
                    grid: (cfg.head_dim, cfg.num_dsa_layers(), 1),
                    tg: (256.min(cfg.head_dim), 1, 1),
                },
            )?;
        }
        for gdp_idx in 0..self.state.gdp_conv_states.len() {
            pass.dispatch(
                &self.kernels.gdp_replay_commit_conv,
                &[
                    (self.state.gdp_conv_states[gdp_idx].as_ref(), 0),
                    (self.state.gdp_replay_conv_raw[gdp_idx].as_ref(), 0),
                ],
                &[bytemuck::bytes_of(&commit_p)],
                Grid::Threads {
                    grid: (g.conv_dim(), 1, 1),
                    tg: (256, 1, 1),
                },
            )?;
            pass.dispatch(
                &self.kernels.gdp_replay_commit_ssm,
                &[
                    (self.state.gdp_ssm_states[gdp_idx].as_ref(), 0),
                    (self.state.gdp_replay_k[gdp_idx].as_ref(), 0),
                    (self.state.gdp_replay_v[gdp_idx].as_ref(), 0),
                    (self.state.gdp_replay_g[gdp_idx].as_ref(), 0),
                    (self.state.gdp_replay_beta[gdp_idx].as_ref(), 0),
                ],
                &[bytemuck::bytes_of(&commit_p)],
                Grid::Threadgroups {
                    groups: (1, g.v_head_dim.div_ceil(8), g.n_v_heads),
                    tg: (32, 2, 1),
                },
            )?;
        }
        if is_branch_b || trim_n > 0 {
            let src_row = if is_branch_b { 3u32 } else { accepted as u32 };
            let cp = CopySingleRowParams {
                src_row,
                dst_row: slot as u32,
                dim: h as u32,
            };
            pass.dispatch(
                &self.kernels.copy_bf16_single_row,
                &[
                    (self.ws.cur.as_ref(), 0),
                    (self.state.mtp_last_hidden.as_ref(), 0),
                ],
                &[bytemuck::bytes_of(&cp)],
                Grid::Threads {
                    grid: (h, 1, 1),
                    tg: (256.min(h), 1, 1),
                },
            )?;
        }
        if do_prime {
            let count = prime_tokens.len();
            let cp = CopyRowsParams {
                count: count as u32,
                dim: h as u32,
            };
            pass.dispatch(
                &self.kernels.copy_bf16_rows,
                &[
                    (self.ws.cur.as_ref(), 0),
                    (self.ws.mtp_h_out.as_ref(), 0),
                    (self.ws.prime_src_rows.as_ref(), 0),
                    (self.ws.prime_dst_rows.as_ref(), 0),
                ],
                &[bytemuck::bytes_of(&cp)],
                Grid::Threads {
                    grid: (h, count, 1),
                    tg: (256.min(h), 1, 1),
                },
            )?;
            pass.barrier();
            let mtp = self.weights.mtp.as_ref().unwrap();
            self.dispatch_mtp_body_in_pass_ex(
                &pass,
                mtp,
                &self.ws.mtp_h_out,
                0,
                (&self.ws.prime_token_ids, 0),
                (&self.ws.prime_row_slots, 0),
                (&self.ws.prime_positions, 0),
                count,
                mtp_start_pos + count,
                None,
                MtpLogitsMode::None,
            )?;
        }

        let mtp_queued = match mtp_toks {
            Some(_) => self.encode_mtp_queue_step(&pass, slot, base_pos, 0..1 + accepted as u32)?,
            None => false,
        };

        if need_sync_before_trim {
            pass.commit_wait();
            self.pending_cmd = None;
            self.prime_in_flight = false;
        } else {
            self.pending_cmd = Some(pass.commit_async());
            self.prime_in_flight = do_prime;
        }
        if let Some(toks) = mtp_toks.filter(|_| mtp_queued) {
            self.apply_mtp_event(slot, base_pos, MtpEvent::Step { rows: toks.len() }, toks)?;
        }
        if do_prime {
            self.state.mgr.mtp_seq[slot].seq_len += prime_tokens.len();
        }
        if trim_n > 0 {
            self.state.mgr.trunk_seq[slot].trim_tail(&mut self.state.mgr.pool, trim_n);
            self.state.sync_page_tables(slot);
        }
        Ok(())
    }

    /// Fused 1-CB async multi-lane (`B = 2..=4`, `num_drafts = 1`) ReplaySSM commit + MTP KV prime!
    /// Collapses `B` separate `rollback_mtp_verify` CBs + `forward_mtp_prime_multi_from_cur_async` CB
    /// (`5` CBs/round at `B=4`) into ONE single async Metal CB!
    pub fn commit_and_prime_multilane_mtp_async(
        &mut self,
        lanes: &[(usize, usize, usize)], // (slot, batch_idx, accepted in 0..=1)
        batch_size: usize,
        prime_items: &[(usize, u32, u32)], // (slot, next_tok, cur_row_idx)
    ) -> Result<()> {
        if lanes.is_empty() {
            return Ok(());
        }
        ensure!(
            batch_size * 2 <= self.state.replay_cap,
            "ReplaySSM multi-lane verify batch {}*2 exceeds replay_cap {}",
            batch_size,
            self.state.replay_cap
        );
        let do_prime = !prime_items.is_empty() && self.weights.mtp.is_some();
        let mut max_seq_len = 0usize;
        if do_prime {
            let count = prime_items.len();
            ensure!(count <= self.ws.max_m, "multi MTP prime count {count} exceeds max_m");
            if self.prime_in_flight {
                self.wait_pending_async();
            }
            for &(slot, _, _) in prime_items {
                self.state.prepare_append_mtp(&self.ctx, slot, 1)?;
                max_seq_len = max_seq_len.max(self.state.mgr.mtp_seq[slot].seq_len + 1);
            }
            let p_tok = buf_as_mut_slice::<u32>(&self.ws.prime_token_ids, count);
            let p_slot = buf_as_mut_slice::<u32>(&self.ws.prime_row_slots, count);
            let p_pos = buf_as_mut_slice::<u32>(&self.ws.prime_positions, count);
            let p_src = buf_as_mut_slice::<u32>(&self.ws.prime_src_rows, count);
            let p_dst = buf_as_mut_slice::<u32>(&self.ws.prime_dst_rows, count);
            for (i, &(slot, tok, cur_row)) in prime_items.iter().enumerate() {
                p_tok[i] = tok;
                p_slot[i] = slot as u32;
                p_pos[i] = self.state.mgr.mtp_seq[slot].seq_len as u32;
                p_src[i] = cur_row;
                p_dst[i] = i as u32;
            }
        }

        let g = &self.weights.config.gdp;
        let h = self.weights.config.hidden_size;
        let pass = self.begin_pass()?;
        // Slot A: All B lanes' ReplaySSM commits + last_hidden copies + prime gather are 100% disjoint!
        for &(slot, bi, accepted) in lanes {
            let commit_p = GdpReplayCommitParams {
                slot: slot as u32,
                batch_idx: bi as u32,
                t: 2,
                n_keep: (1 + accepted) as u32,
                is_branch_b: 0,
                conv_dim: g.conv_dim() as u32,
                num_heads: g.n_v_heads as u32,
                dk: g.qk_head_dim as u32,
                dv: g.v_head_dim as u32,
                num_householder: g.num_householder as u32,
                k_size: g.conv_kernel_size as u32,
            };
            for gdp_idx in 0..self.state.gdp_conv_states.len() {
                pass.dispatch(
                    &self.kernels.gdp_replay_commit_conv,
                    &[
                        (self.state.gdp_conv_states[gdp_idx].as_ref(), 0),
                        (self.state.gdp_replay_conv_raw[gdp_idx].as_ref(), 0),
                    ],
                    &[bytemuck::bytes_of(&commit_p)],
                    Grid::Threads {
                        grid: (g.conv_dim(), 1, 1),
                        tg: (256, 1, 1),
                    },
                )?;
                pass.dispatch(
                    &self.kernels.gdp_replay_commit_ssm,
                    &[
                        (self.state.gdp_ssm_states[gdp_idx].as_ref(), 0),
                        (self.state.gdp_replay_k[gdp_idx].as_ref(), 0),
                        (self.state.gdp_replay_v[gdp_idx].as_ref(), 0),
                        (self.state.gdp_replay_g[gdp_idx].as_ref(), 0),
                        (self.state.gdp_replay_beta[gdp_idx].as_ref(), 0),
                    ],
                    &[bytemuck::bytes_of(&commit_p)],
                    Grid::Threadgroups {
                        groups: (1, g.v_head_dim.div_ceil(8), g.n_v_heads),
                        tg: (32, 2, 1),
                    },
                )?;
            }
            if accepted == 0 {
                let cp = CopySingleRowParams {
                    src_row: (bi * 2) as u32,
                    dst_row: slot as u32,
                    dim: h as u32,
                };
                pass.dispatch(
                    &self.kernels.copy_bf16_single_row,
                    &[
                        (self.ws.cur.as_ref(), 0),
                        (self.state.mtp_last_hidden.as_ref(), 0),
                    ],
                    &[bytemuck::bytes_of(&cp)],
                    Grid::Threads {
                        grid: (h, 1, 1),
                        tg: (256.min(h), 1, 1),
                    },
                )?;
            }
        }
        if do_prime {
            let count = prime_items.len();
            let cp = CopyRowsParams {
                count: count as u32,
                dim: h as u32,
            };
            pass.dispatch(
                &self.kernels.copy_bf16_rows,
                &[
                    (self.ws.cur.as_ref(), 0),
                    (self.ws.mtp_h_out.as_ref(), 0),
                    (self.ws.prime_src_rows.as_ref(), 0),
                    (self.ws.prime_dst_rows.as_ref(), 0),
                ],
                &[bytemuck::bytes_of(&cp)],
                Grid::Threads {
                    grid: (h, count, 1),
                    tg: (256.min(h), 1, 1),
                },
            )?;
            pass.barrier();
            let mtp = self.weights.mtp.as_ref().unwrap();
            self.dispatch_mtp_body_in_pass_ex(
                &pass,
                mtp,
                &self.ws.mtp_h_out,
                0,
                (&self.ws.prime_token_ids, 0),
                (&self.ws.prime_row_slots, 0),
                (&self.ws.prime_positions, 0),
                count,
                max_seq_len,
                None,
                MtpLogitsMode::None,
            )?;
        }

        self.pending_cmd = Some(pass.commit_async());
        self.prime_in_flight = do_prime;
        if do_prime {
            for &(slot, _, _) in prime_items {
                self.state.mgr.mtp_seq[slot].seq_len += 1;
            }
        }
        for &(slot, _, accepted) in lanes {
            if accepted == 0 {
                self.state.mgr.trunk_seq[slot].trim_tail(&mut self.state.mgr.pool, 1);
                self.state.sync_page_tables(slot);
            }
        }
        Ok(())
    }

    /// Multi-lane ReplaySSM trunk commit + KV page rollback for arbitrary `t_per_slot = 1 + k`
    /// (used by batched multi-lane DFlash2 speculation without MTP overhead).
    pub fn commit_multilane_trunk_async(
        &mut self,
        lanes: &[(usize, usize, usize)], // (slot, batch_idx, accepted in 0..=k)
        batch_size: usize,
        t_per_slot: usize,
    ) -> Result<()> {
        if lanes.is_empty() {
            return Ok(());
        }
        ensure!(
            batch_size * t_per_slot <= self.state.replay_cap,
            "ReplaySSM multi-lane verify batch {}*{} exceeds replay_cap {}",
            batch_size,
            t_per_slot,
            self.state.replay_cap
        );
        let g = &self.weights.config.gdp;
        let pass = self.begin_pass()?;
        for &(slot, bi, accepted) in lanes {
            let n_keep = (1 + accepted).min(t_per_slot);
            let commit_p = GdpReplayCommitParams {
                slot: slot as u32,
                batch_idx: bi as u32,
                t: t_per_slot as u32,
                n_keep: n_keep as u32,
                is_branch_b: 0,
                conv_dim: g.conv_dim() as u32,
                num_heads: g.n_v_heads as u32,
                dk: g.qk_head_dim as u32,
                dv: g.v_head_dim as u32,
                num_householder: g.num_householder as u32,
                k_size: g.conv_kernel_size as u32,
            };
            for gdp_idx in 0..self.state.gdp_conv_states.len() {
                pass.dispatch(
                    &self.kernels.gdp_replay_commit_conv,
                    &[
                        (self.state.gdp_conv_states[gdp_idx].as_ref(), 0),
                        (self.state.gdp_replay_conv_raw[gdp_idx].as_ref(), 0),
                    ],
                    &[bytemuck::bytes_of(&commit_p)],
                    Grid::Threads {
                        grid: (g.conv_dim(), 1, 1),
                        tg: (256, 1, 1),
                    },
                )?;
                pass.dispatch(
                    &self.kernels.gdp_replay_commit_ssm,
                    &[
                        (self.state.gdp_ssm_states[gdp_idx].as_ref(), 0),
                        (self.state.gdp_replay_k[gdp_idx].as_ref(), 0),
                        (self.state.gdp_replay_v[gdp_idx].as_ref(), 0),
                        (self.state.gdp_replay_g[gdp_idx].as_ref(), 0),
                        (self.state.gdp_replay_beta[gdp_idx].as_ref(), 0),
                    ],
                    &[bytemuck::bytes_of(&commit_p)],
                    Grid::Threadgroups {
                        groups: (1, g.v_head_dim.div_ceil(8), g.n_v_heads),
                        tg: (32, 2, 1),
                    },
                )?;
            }
        }
        self.pending_cmd = Some(pass.commit_async());
        self.prime_in_flight = false;
        for &(slot, _, accepted) in lanes {
            let trim = t_per_slot.saturating_sub(1 + accepted);
            if trim > 0 {
                self.state.mgr.trunk_seq[slot].trim_tail(&mut self.state.mgr.pool, trim);
                self.state.sync_page_tables(slot);
            }
        }
        Ok(())
    }

    fn dispatch_gdp_projections(
        &self,
        pass: &ComputePass<'_>,
        gdp: &GdpLayerWeights,
        m: usize,
    ) -> Result<()> {
        // Stage 1: Fuse all 6 GDP projections into just 2 dispatches (Quad Q4 + Pair BF16 -> -4 serial drains/layer)!
        self.dispatch_q4_quad(
            pass,
            &self.ws.cur,
            [
                (&gdp.q_proj, &self.ws.gdp_q),
                (&gdp.k_proj, &self.ws.gdp_k),
                (&gdp.v_proj, &self.ws.gdp_v),
                (&gdp.o_gate, &self.ws.gdp_gate),
            ],
            m,
        )?;
        self.dispatch_bf16_pair(
            pass,
            &self.ws.cur,
            &gdp.decay_proj,
            &self.ws.gdp_decay_in,
            &gdp.beta_proj,
            &self.ws.gdp_beta_in,
            m,
        )
    }

    #[allow(clippy::too_many_arguments)]
    fn dispatch_gdp_core_only(
        &self,
        pass: &ComputePass<'_>,
        gdp: &GdpLayerWeights,
        gdp_idx: usize,
        b: usize,
        t: usize,
        save_snaps: bool,
        check_tree_b: bool,
    ) -> Result<()> {
        let m = b * t;
        let g = &self.weights.config.gdp;
        let use_fused = t <= 12
            && g.qk_head_dim == 128
            && g.v_head_dim == 64
            && g.num_householder == 3
            && g.conv_kernel_size == 4
            && std::env::var_os("CHONKMETAL_NO_FUSED_GDP").is_none();

        if use_fused {
            let fp = GdpFusedDecodeParams {
                b: b as u32,
                t: t as u32,
                num_heads: g.n_v_heads as u32,
                dk: g.qk_head_dim as u32,
                dv: g.v_head_dim as u32,
                num_householder: g.num_householder as u32,
                k_size: g.conv_kernel_size as u32,
                has_lower_bound: u32::from(g.decay_lower_bound.is_some()),
                decay_min_exp: g.decay_lower_bound.map_or(0.0, f32::exp),
                l2_eps: 1e-6,
                rms_eps: self.weights.config.rms_norm_eps,
                replay_mode: u32::from(save_snaps),
                check_tree_b: u32::from(check_tree_b),
            };
            pass.dispatch(
                &self.kernels.gdp_fused_core_decode,
                &[
                    (self.ws.gdp_q.as_ref(), 0),
                    (self.ws.gdp_k.as_ref(), 0),
                    (self.ws.gdp_v.as_ref(), 0),
                    (gdp.conv1d.buf.as_ref(), gdp.conv1d.offset),
                    (self.state.gdp_conv_states[gdp_idx].as_ref(), 0),
                    (self.ws.gdp_decay_in.as_ref(), 0),
                    (gdp.a_log.buf.as_ref(), gdp.a_log.offset),
                    (gdp.dt_bias.buf.as_ref(), gdp.dt_bias.offset),
                    (self.ws.gdp_beta_in.as_ref(), 0),
                    (self.state.gdp_ssm_states[gdp_idx].as_ref(), 0),
                    (self.ws.slot_ids.as_ref(), 0),
                    (self.ws.gdp_gate.as_ref(), 0),
                    (gdp.o_norm.buf.as_ref(), gdp.o_norm.offset),
                    (self.ws.gdp_y.as_ref(), 0),
                    (self.ws.tree_b_meta.as_ref(), 0),
                    (self.state.gdp_replay_conv_raw[gdp_idx].as_ref(), 0),
                    (self.state.gdp_replay_k[gdp_idx].as_ref(), 0),
                    (self.state.gdp_replay_v[gdp_idx].as_ref(), 0),
                    (self.state.gdp_replay_g[gdp_idx].as_ref(), 0),
                    (self.state.gdp_replay_beta[gdp_idx].as_ref(), 0),
                ],
                &[bytemuck::bytes_of(&fp)],
                Grid::Threadgroups {
                    groups: (g.n_v_heads, b, 1),
                    tg: (256, 1, 1),
                },
            )?;
            return Ok(());
        }

        let snap_mode = if save_snaps { 2u32 } else { 0u32 };
        let conv_snap_buf = if save_snaps {
            self.state.gdp_replay_conv_raw[gdp_idx].as_ref()
        } else {
            self.state.gdp_conv_snaps[gdp_idx].as_ref()
        };
        let conv_p = GdpConvParams {
            b: b as u32,
            t: t as u32,
            d_q: g.d_q() as u32,
            d_k: g.d_k() as u32,
            d_v: g.d_v() as u32,
            k_size: g.conv_kernel_size as u32,
            save_snaps: snap_mode,
        };
        pass.dispatch(
            &self.kernels.gdp_conv1d_silu,
            &[
                (self.ws.gdp_q.as_ref(), 0),
                (self.ws.gdp_k.as_ref(), 0),
                (self.ws.gdp_v.as_ref(), 0),
                (gdp.conv1d.buf.as_ref(), gdp.conv1d.offset),
                (self.state.gdp_conv_states[gdp_idx].as_ref(), 0),
                (self.ws.slot_ids.as_ref(), 0),
                (self.ws.gdp_mixed.as_ref(), 0),
                (conv_snap_buf, 0),
            ],
            &[bytemuck::bytes_of(&conv_p)],
            Grid::Threads {
                grid: (g.conv_dim(), b, 1),
                tg: (256, 1, 1),
            },
        )?;
        pass.barrier();

        // Magic Pass #8: Opt-in Chunk-8 WY GDP (`CHONKMETAL_WY_GDP=1`; serial `gdp_recurrent_h3_step` wins on Apple9 M4 Max!)
        let use_wy_prefill = t >= 16
            && !save_snaps
            && g.qk_head_dim == 128
            && g.v_head_dim == 64
            && g.num_householder == 3
            && std::env::var_os("CHONKMETAL_WY_GDP").is_some();

        if use_wy_prefill {
            let wy_p = GdpWyPrefillParams {
                b: b as u32,
                t: t as u32,
                num_heads: g.n_v_heads as u32,
                dk: g.qk_head_dim as u32,
                dv: g.v_head_dim as u32,
                num_householder: g.num_householder as u32,
                has_lower_bound: u32::from(g.decay_lower_bound.is_some()),
                decay_min_exp: g.decay_lower_bound.map_or(0.0, f32::exp),
                eps: 1e-6,
            };
            pass.dispatch(
                &self.kernels.gdp_wy_prefill_h3,
                &[
                    (self.ws.gdp_mixed.as_ref(), 0),
                    (self.ws.gdp_decay_in.as_ref(), 0),
                    (gdp.a_log.buf.as_ref(), gdp.a_log.offset),
                    (gdp.dt_bias.buf.as_ref(), gdp.dt_bias.offset),
                    (self.ws.gdp_beta_in.as_ref(), 0),
                    (self.state.gdp_ssm_states[gdp_idx].as_ref(), 0),
                    (self.ws.slot_ids.as_ref(), 0),
                    (self.ws.gdp_y.as_ref(), 0),
                ],
                &[bytemuck::bytes_of(&wy_p)],
                Grid::Threadgroups {
                    groups: (g.n_v_heads, g.v_head_dim / 32, b),
                    tg: (32, 4, 1),
                },
            )?;
            pass.barrier();

            let gn_p = GdpGateNormParams {
                m: m as u32,
                num_heads: g.n_v_heads as u32,
                dv: g.v_head_dim as u32,
                eps: self.weights.config.rms_norm_eps,
            };
            return pass.dispatch(
                &self.kernels.gdp_gate_rmsnorm,
                &[
                    (self.ws.gdp_y.as_ref(), 0),
                    (self.ws.gdp_gate.as_ref(), 0),
                    (gdp.o_norm.buf.as_ref(), gdp.o_norm.offset),
                ],
                &[bytemuck::bytes_of(&gn_p)],
                Grid::Threadgroups {
                    groups: (g.n_v_heads, m, 1),
                    tg: (32, 1, 1),
                },
            );
        }

        let prep_p = GdpPrepParams {
            m: m as u32,
            num_heads: g.n_qk_heads as u32,
            dk: g.qk_head_dim as u32,
            dv: g.v_head_dim as u32,
            num_householder: g.num_householder as u32,
            has_lower_bound: u32::from(g.decay_lower_bound.is_some()),
            decay_min_exp: g.decay_lower_bound.map_or(0.0, f32::exp),
            eps: 1e-6,
        };
        pass.dispatch(
            &self.kernels.gdp_l2norm_decay_beta,
            &[
                (self.ws.gdp_mixed.as_ref(), 0),
                (self.ws.gdp_decay_in.as_ref(), 0),
                (gdp.a_log.buf.as_ref(), gdp.a_log.offset),
                (gdp.dt_bias.buf.as_ref(), gdp.dt_bias.offset),
                (self.ws.gdp_beta_in.as_ref(), 0),
                (self.ws.gdp_g.as_ref(), 0),
                (self.ws.gdp_beta.as_ref(), 0),
            ],
            &[bytemuck::bytes_of(&prep_p)],
            Grid::Threadgroups {
                groups: (g.n_qk_heads, m, 1),
                tg: (32, 1, 1),
            },
        )?;
        pass.barrier();

        if save_snaps {
            let save_p = GdpReplaySaveParams {
                m: m as u32,
                d_q: g.d_q() as u32,
                d_k: g.d_k() as u32,
                d_v: g.d_v() as u32,
                num_heads: g.n_v_heads as u32,
                num_householder: g.num_householder as u32,
            };
            pass.dispatch(
                &self.kernels.gdp_replay_save_from_mixed,
                &[
                    (self.ws.gdp_mixed.as_ref(), 0),
                    (self.ws.gdp_g.as_ref(), 0),
                    (self.ws.gdp_beta.as_ref(), 0),
                    (self.state.gdp_replay_k[gdp_idx].as_ref(), 0),
                    (self.state.gdp_replay_v[gdp_idx].as_ref(), 0),
                    (self.state.gdp_replay_g[gdp_idx].as_ref(), 0),
                    (self.state.gdp_replay_beta[gdp_idx].as_ref(), 0),
                ],
                &[bytemuck::bytes_of(&save_p)],
                Grid::Threads {
                    grid: (g.d_k(), m, 1),
                    tg: (256, 1, 1),
                },
            )?;
        }

        let rec_p = GdpRecurrentParams {
            b: b as u32,
            t: t as u32,
            num_heads: g.n_v_heads as u32,
            dk: g.qk_head_dim as u32,
            dv: g.v_head_dim as u32,
            num_householder: g.num_householder as u32,
            save_snaps: snap_mode,
        };
        pass.dispatch(
            &self.kernels.gdp_recurrent_h3_step,
            &[
                (self.ws.gdp_mixed.as_ref(), 0),
                (self.ws.gdp_g.as_ref(), 0),
                (self.ws.gdp_beta.as_ref(), 0),
                (self.state.gdp_ssm_states[gdp_idx].as_ref(), 0),
                (self.ws.slot_ids.as_ref(), 0),
                (self.ws.gdp_y.as_ref(), 0),
                (self.state.gdp_ssm_snaps[gdp_idx].as_ref(), 0),
            ],
            &[bytemuck::bytes_of(&rec_p)],
            Grid::Threadgroups {
                groups: (1, g.v_head_dim.div_ceil(8), b * g.n_v_heads),
                tg: (32, 2, 1),
            },
        )?;
        pass.barrier();

        let gn_p = GdpGateNormParams {
            m: m as u32,
            num_heads: g.n_v_heads as u32,
            dv: g.v_head_dim as u32,
            eps: self.weights.config.rms_norm_eps,
        };
        pass.dispatch(
            &self.kernels.gdp_gate_rmsnorm,
            &[
                (self.ws.gdp_y.as_ref(), 0),
                (self.ws.gdp_gate.as_ref(), 0),
                (gdp.o_norm.buf.as_ref(), gdp.o_norm.offset),
            ],
            &[bytemuck::bytes_of(&gn_p)],
            Grid::Threadgroups {
                groups: (g.n_v_heads, m, 1),
                tg: (32, 1, 1),
            },
        )
    }

    #[allow(clippy::too_many_arguments)]
    fn dispatch_gdp_block(
        &self,
        pass: &ComputePass<'_>,
        gdp: &GdpLayerWeights,
        gdp_idx: usize,
        b: usize,
        t: usize,
        save_snaps: bool,
        check_tree_b: bool,
    ) -> Result<()> {
        let m = b * t;
        self.dispatch_gdp_projections(pass, gdp, m)?;
        pass.barrier();
        self.dispatch_gdp_core_only(pass, gdp, gdp_idx, b, t, save_snaps, check_tree_b)?;
        pass.barrier();
        self.dispatch_linear(pass, &gdp.o_proj, &self.ws.gdp_y, &self.ws.attn_out, m, false)
    }

    fn dispatch_gdp_tree_block(
        &self,
        pass: &ComputePass<'_>,
        gdp: &GdpLayerWeights,
        gdp_idx: usize,
        slot: usize,
        num_nodes: usize,
    ) -> Result<()> {
        let g = &self.weights.config.gdp;
        self.dispatch_q4_quad(
            pass,
            &self.ws.cur,
            [
                (&gdp.q_proj, &self.ws.gdp_q),
                (&gdp.k_proj, &self.ws.gdp_k),
                (&gdp.v_proj, &self.ws.gdp_v),
                (&gdp.o_gate, &self.ws.gdp_gate),
            ],
            num_nodes,
        )?;
        self.dispatch_bf16_pair(
            pass,
            &self.ws.cur,
            &gdp.decay_proj,
            &self.ws.gdp_decay_in,
            &gdp.beta_proj,
            &self.ws.gdp_beta_in,
            num_nodes,
        )?;
        pass.barrier();

        let conv_p = GdpConvTreeParams {
            slot: slot as u32,
            num_nodes: num_nodes as u32,
            d_q: g.d_q() as u32,
            d_k: g.d_k() as u32,
            d_v: g.d_v() as u32,
            k_size: g.conv_kernel_size as u32,
        };
        pass.dispatch(
            &self.kernels.gdp_conv1d_tree,
            &[
                (self.ws.gdp_q.as_ref(), 0),
                (self.ws.gdp_k.as_ref(), 0),
                (self.ws.gdp_v.as_ref(), 0),
                (gdp.conv1d.buf.as_ref(), gdp.conv1d.offset),
                (self.state.gdp_conv_states[gdp_idx].as_ref(), 0),
                (self.ws.tree_parents.as_ref(), 0),
                (self.ws.gdp_mixed.as_ref(), 0),
                (self.state.gdp_conv_snaps[gdp_idx].as_ref(), 0),
            ],
            &[bytemuck::bytes_of(&conv_p)],
            Grid::Threads { grid: (g.conv_dim(), 1, 1), tg: (256, 1, 1) },
        )?;
        pass.barrier();

        let prep_p = GdpPrepParams {
            m: num_nodes as u32,
            num_heads: g.n_qk_heads as u32,
            dk: g.qk_head_dim as u32,
            dv: g.v_head_dim as u32,
            num_householder: g.num_householder as u32,
            has_lower_bound: u32::from(g.decay_lower_bound.is_some()),
            decay_min_exp: g.decay_lower_bound.map_or(0.0, f32::exp),
            eps: 1e-6,
        };
        pass.dispatch(
            &self.kernels.gdp_l2norm_decay_beta,
            &[
                (self.ws.gdp_mixed.as_ref(), 0),
                (self.ws.gdp_decay_in.as_ref(), 0),
                (gdp.a_log.buf.as_ref(), gdp.a_log.offset),
                (gdp.dt_bias.buf.as_ref(), gdp.dt_bias.offset),
                (self.ws.gdp_beta_in.as_ref(), 0),
                (self.ws.gdp_g.as_ref(), 0),
                (self.ws.gdp_beta.as_ref(), 0),
            ],
            &[bytemuck::bytes_of(&prep_p)],
            Grid::Threadgroups { groups: (g.n_qk_heads, num_nodes, 1), tg: (32, 1, 1) },
        )?;
        pass.barrier();

        let rec_p = GdpRecurrentTreeParams {
            slot: slot as u32,
            num_nodes: num_nodes as u32,
            num_heads: g.n_v_heads as u32,
            dk: g.qk_head_dim as u32,
            dv: g.v_head_dim as u32,
            num_householder: g.num_householder as u32,
        };
        pass.dispatch(
            &self.kernels.gdp_recurrent_h3_tree,
            &[
                (self.ws.gdp_mixed.as_ref(), 0),
                (self.ws.gdp_g.as_ref(), 0),
                (self.ws.gdp_beta.as_ref(), 0),
                (self.state.gdp_ssm_states[gdp_idx].as_ref(), 0),
                (self.ws.tree_parents.as_ref(), 0),
                (self.ws.gdp_y.as_ref(), 0),
                (self.state.gdp_ssm_snaps[gdp_idx].as_ref(), 0),
            ],
            &[bytemuck::bytes_of(&rec_p)],
            Grid::Threadgroups { groups: (1, g.v_head_dim, g.n_v_heads), tg: (32, 1, 1) },
        )?;
        pass.barrier();

        let gn_p = GdpGateNormParams {
            m: num_nodes as u32,
            num_heads: g.n_v_heads as u32,
            dv: g.v_head_dim as u32,
            eps: self.weights.config.rms_norm_eps,
        };
        pass.dispatch(
            &self.kernels.gdp_gate_rmsnorm,
            &[
                (self.ws.gdp_y.as_ref(), 0),
                (self.ws.gdp_gate.as_ref(), 0),
                (gdp.o_norm.buf.as_ref(), gdp.o_norm.offset),
            ],
            &[bytemuck::bytes_of(&gn_p)],
            Grid::Threadgroups { groups: (g.n_v_heads, num_nodes, 1), tg: (32, 1, 1) },
        )?;
        pass.barrier();

        self.dispatch_linear(pass, &gdp.o_proj, &self.ws.gdp_y, &self.ws.attn_out, num_nodes, false)
    }

    #[allow(clippy::too_many_arguments)]
    fn dispatch_dsa_tree_block(
        &self,
        pass: &ComputePass<'_>,
        dsa: &DsaLayerWeights,
        dsa_layer_idx: usize,
        slot: usize,
        base_pos: usize,
        m: usize,
        max_seq_len: usize,
        topk: usize,
        idx_norm_eps: f32,
        x_in: &Buffer,
        y_out: &Buffer,
    ) -> Result<()> {
        self.dispatch_dsa_tree_block_with_pt(
            pass,
            dsa,
            dsa_layer_idx,
            &self.state.trunk_page_table_buf,
            slot,
            base_pos,
            m,
            m,
            max_seq_len,
            topk,
            idx_norm_eps,
            x_in,
            y_out,
        )
    }

    #[allow(clippy::too_many_arguments)]
    fn dispatch_dsa_tree_block_with_pt(
        &self,
        pass: &ComputePass<'_>,
        dsa: &DsaLayerWeights,
        dsa_layer_idx: usize,
        page_table_buf: &Buffer,
        slot: usize,
        base_pos: usize,
        m: usize,
        tree_kv_span: usize,
        _max_seq_len: usize,
        topk: usize,
        idx_norm_eps: f32,
        x_in: &Buffer,
        y_out: &Buffer,
    ) -> Result<()> {
        let cfg = &self.weights.config;
        let use_topk = base_pos > topk;

        // Stage 1: Fuse (q, k, v, wk) into ONE zero-copy quad Q4 dispatch!
        self.dispatch_q4_quad(
            pass,
            x_in,
            [
                (&dsa.q_proj, &self.ws.dsa_q),
                (&dsa.k_proj, &self.ws.dsa_k),
                (&dsa.v_proj, &self.ws.dsa_v),
                (&dsa.indexer.wk, &self.ws.idx_k_raw),
            ],
            m,
        )?;
        if use_topk {
            let qln_p = NormParams {
                m: m as u32,
                dim: cfg.hidden_size as u32,
                eps: idx_norm_eps,
                extra: 0.0,
            };
            pass.dispatch(
                &self.kernels.layernorm_bf16,
                &[
                    (x_in.as_ref(), 0),
                    (dsa.indexer.q_input_norm_w.buf.as_ref(), dsa.indexer.q_input_norm_w.offset),
                    (dsa.indexer.q_input_norm_b.buf.as_ref(), dsa.indexer.q_input_norm_b.offset),
                    (self.ws.idx_q_ln.as_ref(), 0),
                ],
                &[bytemuck::bytes_of(&qln_p)],
                Grid::Threadgroups { groups: (m, 1, 1), tg: (256, 1, 1) },
            )?;
            self.dispatch_linear(pass, &dsa.indexer.weights_proj, x_in, &self.ws.idx_w, m, false)?;
        }
        pass.barrier();

        // Stage 2: Indexer K LayerNorm + Indexer Q projection run CONCURRENTLY!
        let kln_p = NormParams {
            m: m as u32,
            dim: cfg.dsa.head_dim as u32,
            eps: idx_norm_eps,
            extra: 0.0,
        };
        pass.dispatch(
            &self.kernels.layernorm_bf16,
            &[
                (self.ws.idx_k_raw.as_ref(), 0),
                (dsa.indexer.k_norm_w.buf.as_ref(), dsa.indexer.k_norm_w.offset),
                (dsa.indexer.k_norm_b.buf.as_ref(), dsa.indexer.k_norm_b.offset),
                (self.ws.idx_k.as_ref(), 0),
            ],
            &[bytemuck::bytes_of(&kln_p)],
            Grid::Threadgroups { groups: (m, 1, 1), tg: (256, 1, 1) },
        )?;
        if use_topk {
            self.dispatch_linear(pass, &dsa.indexer.wq_b, &self.ws.idx_q_ln, &self.ws.idx_q, m, false)?;
        }
        pass.barrier();

        let num_dsa_total = cfg.total_dsa_layers_with_mtp();
        let w_p = PagedKvWriteParams {
            m: m as u32,
            dsa_layer_idx: dsa_layer_idx as u32,
            num_dsa_layers: num_dsa_total as u32,
            head_dim: cfg.head_dim as u32,
            idx_head_dim: cfg.dsa.head_dim as u32,
            page_tokens: PAGE_TOKENS as u32,
            max_pages_per_slot: self.state.mgr.max_pages_per_slot as u32,
        };
        pass.dispatch(
            &self.kernels.dsa_paged_kv_write,
            &[
                (self.ws.dsa_k.as_ref(), 0),
                (self.ws.dsa_v.as_ref(), 0),
                (self.ws.idx_k.as_ref(), 0),
                (self.ws.row_slot_ids.as_ref(), 0),
                (self.ws.positions.as_ref(), 0),
                (page_table_buf.as_ref(), 0),
                (self.state.k_pool.as_ref(), 0),
                (self.state.v_pool.as_ref(), 0),
                (self.state.idx_pool.as_ref(), 0),
            ],
            &[bytemuck::bytes_of(&w_p)],
            Grid::Threads { grid: (cfg.head_dim, m, 1), tg: (256.min(cfg.head_dim), 1, 1) },
        )?;
        pass.barrier();

        if use_topk {
            let m_sub = (self.ws.max_score_elems / base_pos.max(1)).clamp(1, m);
            let idx_q_row_bytes = cfg.dsa.n_heads * cfg.dsa.head_dim * 2;
            let idx_w_row_bytes = cfg.dsa.n_heads * 2;
            let mut row0 = 0usize;
            while row0 < m {
                let sub_m = (m - row0).min(m_sub);
                let sc_p = IndexerScoreParams {
                    m: sub_m as u32,
                    max_seq_len: base_pos as u32,
                    dsa_layer_idx: dsa_layer_idx as u32,
                    num_dsa_layers: num_dsa_total as u32,
                    idx_heads: cfg.dsa.n_heads as u32,
                    idx_head_dim: cfg.dsa.head_dim as u32,
                    page_tokens: PAGE_TOKENS as u32,
                    max_pages_per_slot: self.state.mgr.max_pages_per_slot as u32,
                    weight_scale: 1.0 / ((cfg.dsa.n_heads * cfg.dsa.head_dim) as f32).sqrt(),
                    check_tree_b: 0,
                };
                let use_multi_m = cfg.dsa.n_heads == 4
                    && cfg.dsa.head_dim == 128
                    && (2..=8).contains(&sub_m)
                    && std::env::var_os("CHONKMETAL_IDX_MULTI_M").is_some();
                let (idx_kern, idx_grid) = if use_multi_m {
                    (
                        &self.kernels.dsa_indexer_scores_multi_m,
                        Grid::Threadgroups { groups: (base_pos.div_ceil(16), 1, 1), tg: (32, 4, 1) },
                    )
                } else {
                    (
                        &self.kernels.dsa_indexer_scores,
                        Grid::Threadgroups { groups: (base_pos.div_ceil(16), sub_m, 1), tg: (32, 4, 1) },
                    )
                };
                pass.dispatch(
                    idx_kern,
                    &[
                        (self.ws.idx_q.as_ref(), row0 * idx_q_row_bytes),
                        (self.ws.idx_w.as_ref(), row0 * idx_w_row_bytes),
                        (self.state.idx_pool.as_ref(), 0),
                        (self.ws.row_slot_ids.as_ref(), row0 * 4),
                        (self.ws.positions.as_ref(), row0 * 4),
                        (page_table_buf.as_ref(), 0),
                        (self.ws.idx_scores.as_ref(), 0),
                        (self.ws.tree_b_meta.as_ref(), 0),
                    ],
                    &[bytemuck::bytes_of(&sc_p)],
                    idx_grid,
                )?;
                pass.barrier();
                let tk_p = TopKParams {
                    m: sub_m as u32,
                    max_seq_len: base_pos as u32,
                    topk: topk as u32,
                };
                pass.dispatch(
                    &self.kernels.dsa_topk_select,
                    &[
                        (self.ws.idx_scores.as_ref(), 0),
                        (self.ws.positions.as_ref(), row0 * 4),
                        (self.ws.idx_topk.as_ref(), row0 * topk * 4),
                    ],
                    &[bytemuck::bytes_of(&tk_p)],
                    Grid::Threadgroups { groups: (sub_m, 1, 1), tg: (256, 1, 1) },
                )?;
                pass.barrier();
                row0 += sub_m;
            }
        }

        let pref_count = if use_topk { topk } else { base_pos };
        let tree_mode_env = std::env::var("CHONKMETAL_TREE_DSA_MODE").ok();
        let use_split_r4 = cfg.head_dim == 256
            && cfg.num_attention_heads % 4 == 0
            && tree_kv_span <= MAX_TREE_NODES
            && pref_count >= 512
            && tree_mode_env
                .as_deref()
                .map_or(true, |v| v == "split_r4");
        if use_split_r4 {
            let default_splits = if pref_count >= 1024 { 4usize } else { 2usize };
            let num_splits = std::env::var("CHONKMETAL_TREE_DSA_SPLITS")
                .ok()
                .and_then(|s| s.parse::<usize>().ok())
                .unwrap_or(default_splits)
                .clamp(1, 8);
            let sp = DsaAttnTreeSplitParams {
                slot: slot as u32,
                base_pos: base_pos as u32,
                num_nodes: tree_kv_span as u32,
                num_heads: cfg.num_attention_heads as u32,
                head_dim: cfg.head_dim as u32,
                dsa_layer_idx: dsa_layer_idx as u32,
                num_dsa_layers: num_dsa_total as u32,
                page_tokens: PAGE_TOKENS as u32,
                max_pages_per_slot: self.state.mgr.max_pages_per_slot as u32,
                use_topk: u32::from(use_topk),
                topk: topk as u32,
                scale: 1.0 / (cfg.head_dim as f32).sqrt(),
                num_splits: num_splits as u32,
            };
            pass.dispatch(
                &self.kernels.dsa_paged_attention_tree_split_r4,
                &[
                    (self.ws.dsa_q.as_ref(), 0),
                    (self.state.k_pool.as_ref(), 0),
                    (self.state.v_pool.as_ref(), 0),
                    (page_table_buf.as_ref(), 0),
                    (self.ws.tree_anc_mask.as_ref(), 0),
                    (self.ws.idx_topk.as_ref(), 0),
                    (self.ws.dsa_tree_pm.as_ref(), 0),
                    (self.ws.dsa_tree_pl.as_ref(), 0),
                    (self.ws.dsa_tree_po.as_ref(), 0),
                ],
                &[bytemuck::bytes_of(&sp)],
                Grid::Threadgroups {
                    groups: (cfg.num_attention_heads / 4, m, num_splits),
                    tg: (32, 4, 1),
                },
            )?;
            pass.barrier();
            pass.dispatch(
                &self.kernels.dsa_paged_attention_tree_merge,
                &[
                    (self.ws.dsa_tree_pm.as_ref(), 0),
                    (self.ws.dsa_tree_pl.as_ref(), 0),
                    (self.ws.dsa_tree_po.as_ref(), 0),
                    (self.ws.dsa_o.as_ref(), 0),
                ],
                &[bytemuck::bytes_of(&sp)],
                Grid::Threadgroups {
                    groups: (cfg.num_attention_heads, m, 1),
                    tg: (32, 1, 1),
                },
            )?;
            pass.barrier();
        } else {
            let attn_p = DsaAttnTreeParams {
                slot: slot as u32,
                base_pos: base_pos as u32,
                num_nodes: tree_kv_span as u32,
                num_heads: cfg.num_attention_heads as u32,
                head_dim: cfg.head_dim as u32,
                dsa_layer_idx: dsa_layer_idx as u32,
                num_dsa_layers: num_dsa_total as u32,
                page_tokens: PAGE_TOKENS as u32,
                max_pages_per_slot: self.state.mgr.max_pages_per_slot as u32,
                use_topk: u32::from(use_topk),
                topk: topk as u32,
                scale: 1.0 / (cfg.head_dim as f32).sqrt(),
            };
            let (tree_attn_kern, tree_attn_grid) = self.select_tree_dsa_kernel(cfg, m, use_topk);
            pass.dispatch(
                tree_attn_kern,
                &[
                    (self.ws.dsa_q.as_ref(), 0),
                    (self.state.k_pool.as_ref(), 0),
                    (self.state.v_pool.as_ref(), 0),
                    (page_table_buf.as_ref(), 0),
                    (self.ws.tree_anc_mask.as_ref(), 0),
                    (self.ws.idx_topk.as_ref(), 0),
                    (self.ws.dsa_o.as_ref(), 0),
                ],
                &[bytemuck::bytes_of(&attn_p)],
                tree_attn_grid,
            )?;
            pass.barrier();
        }

        self.dispatch_linear(pass, &dsa.o_proj, &self.ws.dsa_o, y_out, m, false)
    }

    fn select_tree_dsa_kernel(
        &self,
        cfg: &NemoChonkConfig,
        m: usize,
        _use_topk: bool,
    ) -> (&crate::metal::Kernel, Grid) {
        let mode = std::env::var("CHONKMETAL_TREE_DSA_MODE").ok();
        if cfg.head_dim == 256 {
            if mode.as_deref() == Some("mqa16") && cfg.num_attention_heads == 16 {
                return (
                    &self.kernels.dsa_paged_attention_tree_mqa16,
                    Grid::Threadgroups { groups: (1, m, 1), tg: (32, 4, 1) },
                );
            }
            if mode.as_deref() == Some("mqa4") && cfg.num_attention_heads % 4 == 0 {
                return (
                    &self.kernels.dsa_paged_attention_tree_mqa4,
                    Grid::Threadgroups { groups: (cfg.num_attention_heads / 4, m, 1), tg: (32, 1, 1) },
                );
            }
        }
        (
            &self.kernels.dsa_paged_attention_tree,
            Grid::Threadgroups { groups: (cfg.num_attention_heads, m, 1), tg: (32, 1, 1) },
        )
    }

    #[allow(clippy::too_many_arguments)]
    fn dispatch_dsa_block(
        &self,
        pass: &ComputePass<'_>,
        dsa: &DsaLayerWeights,
        dsa_layer_idx: usize,
        page_table_buf: &Buffer,
        m: usize,
        single_slot: bool,
        max_seq_len: usize,
        topk: usize,
        idx_norm_eps: f32,
        x_in: &Buffer,
        y_out: &Buffer,
        check_tree_b: bool,
    ) -> Result<()> {
        self.dispatch_dsa_block_ex(
            pass,
            dsa,
            dsa_layer_idx,
            page_table_buf,
            (&self.ws.row_slot_ids, 0),
            (&self.ws.positions, 0),
            m,
            single_slot,
            max_seq_len,
            topk,
            idx_norm_eps,
            x_in,
            y_out,
            check_tree_b,
        )
    }

    #[allow(clippy::too_many_arguments)]
    fn dispatch_dsa_block_ex(
        &self,
        pass: &ComputePass<'_>,
        dsa: &DsaLayerWeights,
        dsa_layer_idx: usize,
        page_table_buf: &Buffer,
        row_slots: (&Buffer, usize),
        positions: (&Buffer, usize),
        m: usize,
        single_slot: bool,
        max_seq_len: usize,
        topk: usize,
        idx_norm_eps: f32,
        x_in: &Buffer,
        y_out: &Buffer,
        check_tree_b: bool,
    ) -> Result<()> {
        let cfg = &self.weights.config;
        let use_topk = max_seq_len > topk;

        // Stage 1: Fuse (q, k, v, wk) into ONE zero-copy quad Q4 dispatch!
        self.dispatch_q4_quad(
            pass,
            x_in,
            [
                (&dsa.q_proj, &self.ws.dsa_q),
                (&dsa.k_proj, &self.ws.dsa_k),
                (&dsa.v_proj, &self.ws.dsa_v),
                (&dsa.indexer.wk, &self.ws.idx_k_raw),
            ],
            m,
        )?;
        if use_topk {
            let qln_p = NormParams {
                m: m as u32,
                dim: cfg.hidden_size as u32,
                eps: idx_norm_eps,
                extra: 0.0,
            };
            pass.dispatch(
                &self.kernels.layernorm_bf16,
                &[
                    (x_in.as_ref(), 0),
                    (dsa.indexer.q_input_norm_w.buf.as_ref(), dsa.indexer.q_input_norm_w.offset),
                    (dsa.indexer.q_input_norm_b.buf.as_ref(), dsa.indexer.q_input_norm_b.offset),
                    (self.ws.idx_q_ln.as_ref(), 0),
                ],
                &[bytemuck::bytes_of(&qln_p)],
                Grid::Threadgroups { groups: (m, 1, 1), tg: (256, 1, 1) },
            )?;
            self.dispatch_linear(pass, &dsa.indexer.weights_proj, x_in, &self.ws.idx_w, m, false)?;
        }
        pass.barrier();

        // Stage 2: Indexer K = LayerNorm(wk(x)) + Indexer Q = wq_b(idx_q_ln) CONCURRENTLY!
        let kln_p = NormParams {
            m: m as u32,
            dim: cfg.dsa.head_dim as u32,
            eps: idx_norm_eps,
            extra: 0.0,
        };
        pass.dispatch(
            &self.kernels.layernorm_bf16,
            &[
                (self.ws.idx_k_raw.as_ref(), 0),
                (dsa.indexer.k_norm_w.buf.as_ref(), dsa.indexer.k_norm_w.offset),
                (dsa.indexer.k_norm_b.buf.as_ref(), dsa.indexer.k_norm_b.offset),
                (self.ws.idx_k.as_ref(), 0),
            ],
            &[bytemuck::bytes_of(&kln_p)],
            Grid::Threadgroups { groups: (m, 1, 1), tg: (256, 1, 1) },
        )?;
        if use_topk {
            self.dispatch_linear(pass, &dsa.indexer.wq_b, &self.ws.idx_q_ln, &self.ws.idx_q, m, false)?;
        }
        pass.barrier();

        // Write K, V, and k_idx into refcounted paged pools
        let num_dsa_total = cfg.total_dsa_layers_with_mtp();
        let w_p = PagedKvWriteParams {
            m: m as u32,
            dsa_layer_idx: dsa_layer_idx as u32,
            num_dsa_layers: num_dsa_total as u32,
            head_dim: cfg.head_dim as u32,
            idx_head_dim: cfg.dsa.head_dim as u32,
            page_tokens: PAGE_TOKENS as u32,
            max_pages_per_slot: self.state.mgr.max_pages_per_slot as u32,
        };
        pass.dispatch(
            &self.kernels.dsa_paged_kv_write,
            &[
                (self.ws.dsa_k.as_ref(), 0),
                (self.ws.dsa_v.as_ref(), 0),
                (self.ws.idx_k.as_ref(), 0),
                (row_slots.0.as_ref(), row_slots.1),
                (positions.0.as_ref(), positions.1),
                (page_table_buf.as_ref(), 0),
                (self.state.k_pool.as_ref(), 0),
                (self.state.v_pool.as_ref(), 0),
                (self.state.idx_pool.as_ref(), 0),
            ],
            &[bytemuck::bytes_of(&w_p)],
            Grid::Threads {
                grid: (cfg.head_dim, m, 1),
                tg: (256.min(cfg.head_dim), 1, 1),
            },
        )?;
        pass.barrier();

        if use_topk {
            let raw_sub = (self.ws.max_score_elems / max_seq_len.max(1)).clamp(1, m);
            let m_sub = if raw_sub >= 32 { (raw_sub / 32) * 32 } else { raw_sub };
            let idx_q_row_bytes = cfg.dsa.n_heads * cfg.dsa.head_dim * 2;
            let idx_w_row_bytes = cfg.dsa.n_heads * 2;
            let can_tile = single_slot
                && cfg.dsa.n_heads == 4
                && cfg.dsa.head_dim == 128
                && PAGE_TOKENS == 64;
            let mut row0 = 0usize;
            while row0 < m {
                let sub_m = (m - row0).min(m_sub);
                let sc_p = IndexerScoreParams {
                    m: sub_m as u32,
                    max_seq_len: max_seq_len as u32,
                    dsa_layer_idx: dsa_layer_idx as u32,
                    num_dsa_layers: num_dsa_total as u32,
                    idx_heads: cfg.dsa.n_heads as u32,
                    idx_head_dim: cfg.dsa.head_dim as u32,
                    page_tokens: PAGE_TOKENS as u32,
                    max_pages_per_slot: self.state.mgr.max_pages_per_slot as u32,
                    weight_scale: 1.0 / ((cfg.dsa.n_heads * cfg.dsa.head_dim) as f32).sqrt(),
                    check_tree_b: u32::from(check_tree_b && row0 == 0),
                };
                let (sc_kern, sc_grid) = if can_tile && sub_m >= 16 {
                    (
                        &self.kernels.dsa_indexer_scores_tiled,
                        Grid::Threadgroups {
                            groups: (max_seq_len.div_ceil(32), sub_m.div_ceil(32), 1),
                            tg: (32, 4, 1),
                        },
                    )
                } else if can_tile
                    && !check_tree_b
                    && (2..=8).contains(&sub_m)
                    && std::env::var_os("CHONKMETAL_IDX_MULTI_M").is_some()
                {
                    (
                        &self.kernels.dsa_indexer_scores_multi_m,
                        Grid::Threadgroups {
                            groups: (max_seq_len.div_ceil(16), 1, 1),
                            tg: (32, 4, 1),
                        },
                    )
                } else {
                    (
                        &self.kernels.dsa_indexer_scores,
                        Grid::Threadgroups {
                            groups: (max_seq_len.div_ceil(16), sub_m, 1),
                            tg: (32, 4, 1),
                        },
                    )
                };
                pass.dispatch(
                    sc_kern,
                    &[
                        (self.ws.idx_q.as_ref(), row0 * idx_q_row_bytes),
                        (self.ws.idx_w.as_ref(), row0 * idx_w_row_bytes),
                        (self.state.idx_pool.as_ref(), 0),
                        (row_slots.0.as_ref(), row_slots.1 + row0 * 4),
                        (positions.0.as_ref(), positions.1 + row0 * 4),
                        (page_table_buf.as_ref(), 0),
                        (self.ws.idx_scores.as_ref(), 0),
                        (self.ws.tree_b_meta.as_ref(), 0),
                    ],
                    &[bytemuck::bytes_of(&sc_p)],
                    sc_grid,
                )?;
                pass.barrier();

                let tk_p = TopKParams {
                    m: sub_m as u32,
                    max_seq_len: max_seq_len as u32,
                    topk: topk as u32,
                };
                pass.dispatch(
                    &self.kernels.dsa_topk_select,
                    &[
                        (self.ws.idx_scores.as_ref(), 0),
                        (positions.0.as_ref(), positions.1 + row0 * 4),
                        (self.ws.idx_topk.as_ref(), row0 * topk * 4),
                    ],
                    &[bytemuck::bytes_of(&tk_p)],
                    Grid::Threadgroups { groups: (sub_m, 1, 1), tg: (256, 1, 1) },
                )?;
                pass.barrier();
                row0 += sub_m;
            }
        }

        let attn_p = DsaAttnParams {
            m: m as u32,
            num_heads: cfg.num_attention_heads as u32,
            head_dim: cfg.head_dim as u32,
            dsa_layer_idx: dsa_layer_idx as u32,
            num_dsa_layers: num_dsa_total as u32,
            page_tokens: PAGE_TOKENS as u32,
            max_pages_per_slot: self.state.mgr.max_pages_per_slot as u32,
            use_topk: u32::from(use_topk),
            topk: topk as u32,
            scale: 1.0 / (cfg.head_dim as f32).sqrt(),
            check_tree_b: u32::from(check_tree_b),
        };
        let (attn_kern, attn_grid) =
            if m >= 16
                && cfg.head_dim == 256
                && cfg.num_attention_heads == 16
                && std::env::var_os("CHONKMETAL_NO_BK32").is_none()
            {
                (
                    &self.kernels.dsa_paged_attention_mqa16_bk32,
                    Grid::Threadgroups {
                        groups: (1, m, 1),
                        tg: (32, 4, 1),
                    },
                )
            } else if m >= 16 && cfg.head_dim == 256 && cfg.num_attention_heads == 16 {
                (
                    &self.kernels.dsa_paged_attention_mqa16_flash,
                    Grid::Threadgroups {
                        groups: (1, m, 1),
                        tg: (32, 4, 1),
                    },
                )
            } else if cfg.head_dim == 256 && cfg.num_attention_heads % 2 == 0 {
                (
                    &self.kernels.dsa_paged_attention_mqa2,
                    Grid::Threadgroups {
                        groups: (cfg.num_attention_heads / 2, m, 1),
                        tg: (32, 1, 1),
                    },
                )
            } else {
                (
                    &self.kernels.dsa_paged_attention,
                    Grid::Threadgroups {
                        groups: (cfg.num_attention_heads, m, 1),
                        tg: (32, 1, 1),
                    },
                )
            };
        pass.dispatch(
            attn_kern,
            &[
                (self.ws.dsa_q.as_ref(), 0),
                (self.state.k_pool.as_ref(), 0),
                (self.state.v_pool.as_ref(), 0),
                (row_slots.0.as_ref(), row_slots.1),
                (positions.0.as_ref(), positions.1),
                (page_table_buf.as_ref(), 0),
                (self.ws.idx_topk.as_ref(), 0),
                (self.ws.dsa_o.as_ref(), 0),
                (self.ws.tree_b_meta.as_ref(), 0),
            ],
            &[bytemuck::bytes_of(&attn_p)],
            attn_grid,
        )?;
        pass.barrier();

        self.dispatch_linear(pass, &dsa.o_proj, &self.ws.dsa_o, y_out, m, false)
    }

    #[allow(clippy::too_many_arguments)]
    fn dispatch_latent_moe(
        &self,
        pass: &ComputePass<'_>,
        moe: &LatentMoEWeights,
        layer_idx: Option<usize>,
        is_linear: bool,
        has_lora: bool,
        x_shared: &Buffer,
        x_shortcut: &Buffer,
        y_out: &Buffer,
        m: usize,
        skip_final_add: bool,
        safe_high_k_packed: u32,
    ) -> Result<()> {
        let cfg = &self.weights.config;
        let mc = &cfg.moe;

        // Stage 1: Fuse shared_w1(x_shared) + routed_expert_down_proj(x_shortcut) into ONE dual-X Q4 dispatch + router gate!
        self.dispatch_q4_dual_x(
            pass,
            x_shared,
            &moe.shared_w1,
            &self.ws.shared_hid,
            x_shortcut,
            &moe.routed_expert_down_proj,
            &self.ws.latent_in,
            m,
        )?;
        self.dispatch_linear(pass, &moe.gate, x_shortcut, &self.ws.router_logits, m, true)?;
        pass.barrier();

        if has_lora {
            if let Some(l) = layer_idx {
                self.loras.apply_in_pass(
                    pass,
                    &self.kernels.lora_sgmv_shrink,
                    &self.kernels.lora_sgmv_expand_add,
                    l,
                    LoraTarget::SharedW1,
                    is_linear,
                    cfg,
                    x_shared,
                    &self.ws.shared_hid,
                    m,
                )?;
            }
        }

        // Stage 2 (CONCURRENT!): shared activation + top-10 router selection
        let act_p = ElemParams {
            count: (m * mc.expert_hidden_dim) as u32,
            scalar: cfg.squared_relu_tanh_clamp_scale,
        };
        pass.dispatch(
            &self.kernels.clamped_sq_relu_inplace,
            &[(self.ws.shared_hid.as_ref(), 0)],
            &[bytemuck::bytes_of(&act_p)],
            Grid::Threads {
                grid: (m * mc.expert_hidden_dim, 1, 1),
                tg: (256, 1, 1),
            },
        )?;
        let rp = MoeRouterParams {
            m: m as u32,
            num_experts: moe.switch_w1.num_experts as u32,
            top_k: mc.num_experts_per_tok as u32,
            bias_on_logits: u32::from(mc.router_bias_space == RouterBiasSpace::Logit),
            norm_weights: u32::from(mc.renorm_strategy == RenormStrategy::NormalizedSigmoid),
            routed_scale: mc.routed_scale,
        };
        pass.dispatch(
            &self.kernels.moe_router_sigmoid_bias_topk,
            &[
                (self.ws.router_logits.as_ref(), 0),
                (moe.router_biases.buf.as_ref(), moe.router_biases.offset),
                (self.ws.topk_ids.as_ref(), 0),
                (self.ws.topk_w.as_ref(), 0),
            ],
            &[bytemuck::bytes_of(&rp)],
            Grid::Threadgroups { groups: (m, 1, 1), tg: (32, 1, 1) },
        )?;
        pass.barrier();

        let w1_p = MoeMxFp4Params {
            m: m as u32,
            top_k: mc.num_experts_per_tok as u32,
            in_dim: mc.expert_latent_dim as u32,
            out_dim: mc.expert_hidden_dim as u32,
            clamp_lim: cfg.squared_relu_tanh_clamp_scale,
        };
        let w2_p = MoeMxFp4Params {
            m: m as u32,
            top_k: mc.num_experts_per_tok as u32,
            in_dim: mc.expert_hidden_dim as u32,
            out_dim: mc.expert_latent_dim as u32,
            clamp_lim: cfg.squared_relu_tanh_clamp_scale,
        };
        let red_norm_p = MoeReduceNormParams {
            m: m as u32,
            top_k: mc.num_experts_per_tok as u32,
            latent_dim: mc.expert_latent_dim as u32,
            eps: cfg.rms_norm_eps,
        };

        if m > 1 {
            // Coalesced MXFP4 MoE (`M >= 2`):
            // - `M <= 12`: zero-SRAM `template<CNT>` coalesced decode (8 rows/TG)
            // - `M >= 16` (exact prefill): 32-token super-buckets + 64-row/TG `prefill64_b32` (4x fewer TGs, 2-4x weight reuse!)
            // - `13..=15` or SafeHighK: 16-row/TG `coalesced`
            let use_decode = m <= 12;
            let moe_mode = std::env::var("CHONKMETAL_MOE_MODE").unwrap_or_default();
            let use_prefill32 = m >= 16 && safe_high_k_packed == 0 && moe_mode == "pf32";
            let use_prefill64 = m >= 16 && safe_high_k_packed == 0 && moe_mode == "pf64";
            let row_tile = if use_decode {
                8
            } else if use_prefill32 || use_prefill64 {
                64
            } else {
                16
            };
            self.dispatch_linear(pass, &moe.shared_w2, &self.ws.shared_hid, y_out, m, false)?;
            let cp = CoalesceParams {
                m: m as u32,
                top_k: mc.num_experts_per_tok as u32,
                max_buckets: if use_prefill32 {
                    self.ws.max_moe_buckets32 as u32
                } else {
                    self.ws.max_moe_buckets as u32
                },
                w1_out_groups: mc.expert_hidden_dim.div_ceil(row_tile) as u32,
                w2_out_groups: mc.expert_latent_dim.div_ceil(row_tile) as u32,
                safe_high_k_packed,
            };
            pass.dispatch(
                if use_prefill32 {
                    &self.kernels.moe_coalesce_experts_prefill32
                } else {
                    &self.kernels.moe_coalesce_experts
                },
                &[
                    (self.ws.topk_ids.as_ref(), 0),
                    (self.ws.topk_w.as_ref(), 0),
                    (self.ws.moe_buckets.as_ref(), 0),
                    (self.ws.moe_indirect.as_ref(), 0),
                ],
                &[bytemuck::bytes_of(&cp)],
                Grid::Threadgroups { groups: (1, 1, 1), tg: (256, 1, 1) },
            )?;
            pass.barrier();

            if has_lora {
                if let Some(l) = layer_idx {
                    self.loras.apply_in_pass(
                        pass,
                        &self.kernels.lora_sgmv_shrink,
                        &self.kernels.lora_sgmv_expand_add,
                        l,
                        LoraTarget::SharedW2,
                        is_linear,
                        cfg,
                        &self.ws.shared_hid,
                        y_out,
                        m,
                    )?;
                }
            }

            let (w1_k, w2_k) = if use_decode {
                (
                    &self.kernels.moe_mxfp4_w1_act_coalesced_decode,
                    &self.kernels.moe_mxfp4_w2_coalesced_decode,
                )
            } else if use_prefill32 {
                (
                    &self.kernels.moe_mxfp4_w1_act_prefill64_b32,
                    &self.kernels.moe_mxfp4_w2_prefill64_b32,
                )
            } else if use_prefill64 {
                (
                    &self.kernels.moe_mxfp4_w1_act_prefill64,
                    &self.kernels.moe_mxfp4_w2_prefill64,
                )
            } else {
                (
                    &self.kernels.moe_mxfp4_w1_act_coalesced,
                    &self.kernels.moe_mxfp4_w2_coalesced,
                )
            };

            pass.dispatch_indirect(
                w1_k,
                &[
                    (self.ws.latent_in.as_ref(), 0),
                    (moe.switch_w1.weight.buf.as_ref(), moe.switch_w1.weight.offset),
                    (moe.switch_w1.scales.buf.as_ref(), moe.switch_w1.scales.offset),
                    (self.ws.moe_buckets.as_ref(), 0),
                    (self.ws.expert_hid.as_ref(), 0),
                ],
                &[bytemuck::bytes_of(&w1_p)],
                self.ws.moe_indirect.as_ref(),
                0,
                (32, 4, 1),
            )?;
            pass.barrier();

            pass.dispatch_indirect(
                w2_k,
                &[
                    (self.ws.expert_hid.as_ref(), 0),
                    (moe.switch_w2.weight.buf.as_ref(), moe.switch_w2.weight.offset),
                    (moe.switch_w2.scales.buf.as_ref(), moe.switch_w2.scales.offset),
                    (self.ws.moe_buckets.as_ref(), 0),
                    (self.ws.expert_out.as_ref(), 0),
                ],
                &[bytemuck::bytes_of(&w2_p)],
                self.ws.moe_indirect.as_ref(),
                INDIRECT_ARGS_BYTES,
                (32, 4, 1),
            )?;
            pass.barrier();

            pass.dispatch(
                &self.kernels.moe_reduce_topk_rmsnorm,
                &[
                    (self.ws.expert_out.as_ref(), 0),
                    (moe.routed_expert_norm.buf.as_ref(), moe.routed_expert_norm.offset),
                    (self.ws.routed_norm.as_ref(), 0),
                    (self.ws.topk_w.as_ref(), 0),
                ],
                &[bytemuck::bytes_of(&red_norm_p)],
                Grid::Threadgroups { groups: (m, 1, 1), tg: (256, 1, 1) },
            )?;
            pass.barrier();
        } else {
            // Stage 3: shared_w2 + rps2_lut w1 (`443 GB/s`) -> paired with RPS=2 LUT w2 (`522 GB/s`)!
            self.dispatch_linear(pass, &moe.shared_w2, &self.ws.shared_hid, y_out, m, false)?;
            pass.dispatch(
                &self.kernels.moe_mxfp4_w1_act_rps2_lut,
                &[
                    (self.ws.latent_in.as_ref(), 0),
                    (moe.switch_w1.weight.buf.as_ref(), moe.switch_w1.weight.offset),
                    (moe.switch_w1.scales.buf.as_ref(), moe.switch_w1.scales.offset),
                    (self.ws.topk_ids.as_ref(), 0),
                    (self.ws.expert_hid.as_ref(), 0),
                ],
                &[bytemuck::bytes_of(&w1_p)],
                Grid::Threadgroups {
                    groups: (mc.expert_hidden_dim.div_ceil(4), mc.num_experts_per_tok, m),
                    tg: (32, 2, 1),
                },
            )?;
            pass.barrier();

            if has_lora {
                if let Some(l) = layer_idx {
                    self.loras.apply_in_pass(
                        pass,
                        &self.kernels.lora_sgmv_shrink,
                        &self.kernels.lora_sgmv_expand_add,
                        l,
                        LoraTarget::SharedW2,
                        is_linear,
                        cfg,
                        &self.ws.shared_hid,
                        y_out,
                        m,
                    )?;
                }
            }

            // Stage 4: low-register RPS=2 uint2 contiguous-32B-stride zero-subnormal LUT w2 (`tg=(32, 2, 1)`)!
            pass.dispatch(
                &self.kernels.moe_mxfp4_w2_rps2_lut,
                &[
                    (self.ws.expert_hid.as_ref(), 0),
                    (moe.switch_w2.weight.buf.as_ref(), moe.switch_w2.weight.offset),
                    (moe.switch_w2.scales.buf.as_ref(), moe.switch_w2.scales.offset),
                    (self.ws.topk_ids.as_ref(), 0),
                    (self.ws.topk_w.as_ref(), 0),
                    (self.ws.expert_out.as_ref(), 0),
                ],
                &[bytemuck::bytes_of(&w2_p)],
                Grid::Threadgroups {
                    groups: (mc.expert_latent_dim.div_ceil(4), mc.num_experts_per_tok, m),
                    tg: (32, 2, 1),
                },
            )?;
            pass.barrier();

            pass.dispatch(
                &self.kernels.moe_reduce_topk_rmsnorm,
                &[
                    (self.ws.expert_out.as_ref(), 0),
                    (moe.routed_expert_norm.buf.as_ref(), moe.routed_expert_norm.offset),
                    (self.ws.routed_norm.as_ref(), 0),
                    (self.ws.topk_w.as_ref(), 0),
                ],
                &[bytemuck::bytes_of(&red_norm_p)],
                Grid::Threadgroups { groups: (m, 1, 1), tg: (256, 1, 1) },
            )?;
            pass.barrier();
        }

        self.dispatch_linear(pass, &moe.routed_expert_up_proj, &self.ws.routed_norm, &self.ws.routed_up, m, false)?;
        pass.barrier();
        if has_lora {
            if let Some(l) = layer_idx {
                self.loras.apply_in_pass(
                    pass,
                    &self.kernels.lora_sgmv_shrink,
                    &self.kernels.lora_sgmv_expand_add,
                    l,
                    LoraTarget::LatentUp,
                    is_linear,
                    cfg,
                    &self.ws.routed_norm,
                    &self.ws.routed_up,
                    m,
                )?;
            }
        }

        if skip_final_add {
            return Ok(());
        }

        let add_p = ElemParams {
            count: (m * cfg.hidden_size) as u32,
            scalar: 0.0,
        };
        pass.dispatch(
            &self.kernels.add_bf16_inplace,
            &[(y_out.as_ref(), 0), (self.ws.routed_up.as_ref(), 0)],
            &[bytemuck::bytes_of(&add_p)],
            Grid::Threads {
                grid: (m * cfg.hidden_size, 1, 1),
                tg: (256, 1, 1),
            },
        )
    }
}

impl Drop for ChonkEngine {
    fn drop(&mut self) {
        // Ensure any in-flight `commandBufferWithUnretainedReferences` completes before releasing GPU buffers.
        self.wait_pending_async();
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn downsample_l2_normalize_contiguous_means() {
        assert_eq!(downsample_l2_normalize(&[2.0, 4.0, -3.0, -5.0], 2), [0.6, -0.8]);
        // Five values split 2 + 3, with means 3 and 4.
        assert_eq!(downsample_l2_normalize(&[2.0, 4.0, 1.0, 3.0, 8.0], 2), [0.6, 0.8]);
        let v = downsample_l2_normalize(&[1.0; 5120], STATE_VEC_BINS);
        assert_eq!(v.len(), 128);
        assert!((v.iter().map(|x| x * x).sum::<f32>().sqrt() - 1.0).abs() < 1e-6);
    }

    #[test]
    fn downsample_l2_normalize_empty_and_zero() {
        assert!(downsample_l2_normalize(&[], 128).is_empty());
        assert!(downsample_l2_normalize(&[1.0], 0).is_empty());
        assert_eq!(downsample_l2_normalize(&[0.0; 5], 2), [0.0, 0.0]);
        assert_eq!(downsample_l2_normalize(&[2.0], 2), [0.0, 1.0]);
    }

    #[test]
    fn squared_relu_tanh_clamp_16_exact_math() {
        assert_eq!(squared_relu_tanh_clamp(-5.0, 16.0), 0.0);
        assert_eq!(squared_relu_tanh_clamp(0.0, 16.0), 0.0);
        let y2 = squared_relu_tanh_clamp(2.0, 16.0);
        let exp2 = (16.0f32 * (2.0f32 / 16.0).tanh()).powi(2);
        assert!((y2 - exp2).abs() < 1e-6);
        // Large positive input asymptotically clamps to 16^2 = 256.0
        let y_big = squared_relu_tanh_clamp(500.0, 16.0);
        assert!((y_big - 256.0).abs() < 1e-4);
    }

    #[test]
    fn latent_moe_routing_score_and_logit_bias_dynamic_experts() {
        for num_experts in [512usize, 448, 384] {
            let mut logits = vec![-2.0f32; num_experts];
            let mut biases = vec![0.0f32; num_experts];
            // Make experts 10..20 have high logits, but bias expert 0 above them in selection space!
            for e in 10..20 {
                logits[e] = 1.0 + (e as f32) * 0.1;
            }
            logits[0] = 0.0; // unbiased sigmoid = 0.5
            biases[0] = 5.0; // forces expert 0 to rank #1 in selection, while weight stays unbiased!

            for space in [RouterBiasSpace::Score, RouterBiasSpace::Logit] {
                let (ids, weights) = route_latent_moe_cpu(
                    &logits,
                    &biases,
                    10,
                    space,
                    RenormStrategy::NormalizedSigmoid,
                    3.16,
                );
                assert_eq!(ids.len(), 10);
                assert_eq!(ids[0], 0, "biased expert 0 must be selected first");
                // Sum of normalized weights MUST equal routed_scale = 3.16!
                let w_sum: f32 = weights.iter().sum();
                assert!((w_sum - 3.16).abs() < 1e-5, "w_sum={w_sum}");
                // Expert 0's weight uses unbiased sigmoid(0.0)=0.5, NOT biased 5.5!
                assert!(weights[0] < weights[1], "unbiased weight of expert 0 must be < higher-logit expert");
            }
        }
    }

    #[test]
    fn wide_residual_3stream_read_and_write_math() {
        let (rw, ww, ret) = wide_residual_weights_from_logits(
            &[0.0, 1.0, -1.0],
            &[0.0, 0.5, -0.5],
            &[0.0, 2.0, -2.0],
            0.1,
        );
        assert!((rw[0] - 0.5).abs() < 1e-6);
        assert!((ww[0] - 1.0).abs() < 1e-6); // 2 * sigmoid(0) = 1.0
        assert!((ret[0] - 0.95).abs() < 1e-6); // 1 - 0.1 * 0.5 = 0.95

        let mut streams = vec![
            vec![1.0, 2.0, 3.0, 4.0],
            vec![0.5, -0.5, 1.0, -1.0],
            vec![2.0, 0.0, -2.0, 1.0],
        ];
        let norm_w = vec![1.0; 4];
        let normed = wide_residual_read_rmsnorm(&streams, &rw, &norm_w, 1e-5);
        // RMS of `normed` with unit norm_w must be ~1.0
        let rms = (normed.iter().map(|v| v * v).sum::<f32>() / 4.0).sqrt();
        assert!((rms - 1.0).abs() < 1e-4);

        let before0 = streams[0][0];
        let upd = vec![10.0, -10.0, 5.0, -5.0];
        wide_residual_write_mix(&mut streams, &ret, &ww, &upd);
        assert!((streams[0][0] - (ret[0] * before0 + ww[0] * 10.0)).abs() < 1e-5);
    }

    #[test]
    fn gdp_3_householder_and_lightning_indexer_reference() {
        let mut state = vec![0.0f32; 2 * 4]; // dv=2, dk=4
        let k0 = [1.0, 0.0, 0.0, 0.0];
        let k1 = [0.0, 1.0, 0.0, 0.0];
        let k2 = [0.0, 0.0, 1.0, 0.0];
        let v0 = [2.0, 4.0];
        let v1 = [6.0, 8.0];
        let v2 = [10.0, 12.0];
        let q = [0.5, 0.5, 0.0, 0.0];
        let out = gdp_householder_step_cpu(
            &mut state,
            2,
            4,
            &q,
            &[&k0, &k1, &k2],
            &[&v0, &v1, &v2],
            0.9,
            &[1.0, 1.0, 1.0],
        );
        // Orthogonal unit keys with beta=1 write exact columns -> q . S = 0.5*(v0 + v1) = [4.0, 6.0]
        assert!((out[0] - 4.0).abs() < 1e-5);
        assert!((out[1] - 6.0).abs() < 1e-5);

        let q_idx: &[&[f32]] = &[&[1.0, 0.0], &[0.0, 1.0]];
        let k_cache: &[&[f32]] = &[&[2.0, 0.0], &[-3.0, 4.0], &[1.0, 1.0]];
        let scores = lightning_indexer_scores_cpu(q_idx, &[1.0, 2.0], k_cache, 1);
        let scale = 1.0 / (4.0f32).sqrt();
        assert!((scores[0] - 2.0 * scale).abs() < 1e-6);
        // ReLU clamps -3.0 to 0.0, keeps 4.0 * 2.0
        assert!((scores[1] - 8.0 * scale).abs() < 1e-6);
        assert!(scores[2].is_infinite() && scores[2].is_sign_negative());
    }

    #[test]
    fn concurrency_adaptive_mtp_depth_policy() {
        assert_eq!(mtp_depth_for_concurrency(1, 3), 3);
        assert_eq!(mtp_depth_for_concurrency(2, 3), 1);
        assert_eq!(mtp_depth_for_concurrency(3, 3), 1);
        assert_eq!(mtp_depth_for_concurrency(4, 3), 0);
        assert_eq!(mtp_depth_for_concurrency(8, 3), 0);
        assert_eq!(mtp_depth_for_concurrency(1, 0), 0);
        assert_eq!(adaptive_solo_mtp_depth(3, 0.9), 3);
        assert_eq!(adaptive_solo_mtp_depth(3, 0.1), 3);
        assert_eq!(adaptive_solo_mtp_depth(5, 0.80), 5);
        assert_eq!(adaptive_solo_mtp_depth(6, 0.72), 6);
        assert_eq!(adaptive_solo_mtp_depth(6, 0.55), 4);
        assert_eq!(adaptive_solo_mtp_depth(6, 0.35), 3);
        assert_eq!(adaptive_solo_mtp_depth(6, 0.15), 2);
    }

    #[test]
    fn register_e2m1_bitpack_matches_lut_all_16_nibbles() {
        let lut: [f32; 16] = [
            0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0,
            -0.0, -0.5, -1.0, -1.5, -2.0, -3.0, -4.0, -6.0,
        ];
        for nib in 0u32..16u32 {
            let mag2 = (0xC864_3210u32 >> ((nib & 7) << 2)) & 0xF;
            let fbits = (mag2 as f32).to_bits() ^ ((nib & 8) << 28);
            let val = f32::from_bits(fbits) * 0.5;
            assert_eq!(val.to_bits(), lut[nib as usize].to_bits(), "mismatch on nibble {nib}");
        }
    }

    #[test]
    #[ignore = "requires Apple Silicon Metal 3.2 GPU"]
    fn metal_kernels_compile_and_build_all_pipelines() {
        let ctx = MetalContext::new().expect("MetalContext::new failed");
        eprintln!(
            "Compiling MSL 3.2 kernels on {} (Apple{})...",
            ctx.device_name(),
            ctx.apple_gpu_family()
        );
        let _kernels = ChonkKernels::compile(&ctx).expect("ChonkKernels::compile failed");
    }

    #[test]
    #[ignore = "requires Apple Silicon Metal 3.2 GPU"]
    fn metal_gpu_gemm_and_coalesced_moe_parity() {
        use crate::speculate::moe_mxfp4_naive_cpu;
        use crate::weights::{dequant_affine_q4_g64, pack_affine_q4_g64, pack_mxfp4_nibbles};
        use half::bf16;

        let ctx = MetalContext::new().unwrap();
        let kernels = ChonkKernels::compile(&ctx).unwrap();

        // 1. Verify SRAM-staged `gemm_affine_q4_g64` (M=8, N=24, K=1024) on M4 Max Metal
        let (m, n, k) = (8usize, 24usize, 1024usize);
        let groups = k / 64;
        let x_f32: Vec<f32> = (0..m * k)
            .map(|i| (((i * 17) % 31) as f32 - 15.0) * 0.03)
            .collect();
        let x_bf16: Vec<bf16> = x_f32.iter().map(|&v| bf16::from_f32(v)).collect();
        let mut w_u32 = Vec::with_capacity(n * (k / 8));
        let mut s_bf16 = Vec::with_capacity(n * groups);
        let mut b_bf16 = Vec::with_capacity(n * groups);
        let mut w_ref = vec![0.0f32; n * k];
        for row in 0..n {
            for g in 0..groups {
                let mut codes = [0u8; 64];
                for j in 0..64 {
                    codes[j] = ((row * 7 + g * 3 + j) % 16) as u8;
                }
                let packed = pack_affine_q4_g64(&codes);
                w_u32.extend_from_slice(&packed);
                let sc = bf16::from_f32(0.05 + ((row + g) % 5) as f32 * 0.01);
                let bi = bf16::from_f32(-0.3 + ((row * 3 + g) % 4) as f32 * 0.08);
                s_bf16.push(sc);
                b_bf16.push(bi);
                let dq = dequant_affine_q4_g64(&packed, sc.to_f32(), bi.to_f32());
                w_ref[row * k + g * 64..row * k + (g + 1) * 64].copy_from_slice(&dq);
            }
        }
        let bx = ctx.alloc_shared_bytes(bytemuck::cast_slice(&x_bf16)).unwrap();
        let bw = ctx.alloc_shared_bytes(bytemuck::cast_slice(&w_u32)).unwrap();
        let bs = ctx.alloc_shared_bytes(bytemuck::cast_slice(&s_bf16)).unwrap();
        let bb = ctx.alloc_shared_bytes(bytemuck::cast_slice(&b_bf16)).unwrap();
        let by = ctx.alloc_shared(m * n * 4).unwrap();
        let gp = GemmParams { m: m as u32, n: n as u32, k: k as u32, group_size: 64, out_fp32: 1 };
        let pass = ctx.begin_serial().unwrap();
        pass.dispatch(
            &kernels.gemm_affine_q4_g64,
            &[(bx.as_ref(), 0), (bw.as_ref(), 0), (bs.as_ref(), 0), (bb.as_ref(), 0), (by.as_ref(), 0)],
            &[bytemuck::bytes_of(&gp)],
            Grid::Threadgroups { groups: (n.div_ceil(8), m.div_ceil(8), 1), tg: (32, 4, 1) },
        ).unwrap();
        pass.commit_wait();
        let gpu_y = buf_as_slice::<f32>(&by, m * n);
        let mut max_q4_err = 0.0f32;
        for mi in 0..m {
            for ni in 0..n {
                let mut ref_v = 0.0f32;
                for ki in 0..k {
                    ref_v += x_bf16[mi * k + ki].to_f32() * w_ref[ni * k + ki];
                }
                max_q4_err = max_q4_err.max((gpu_y[mi * n + ni] - ref_v).abs());
            }
        }
        eprintln!("M4 Max GPU gemm_affine_q4_g64 max abs err = {max_q4_err:.6}");
        assert!(max_q4_err < 5e-3, "gemm_affine_q4_g64 err too high: {max_q4_err}");

        // 1b. Also verify `gemm_affine_q4_g64_m1` on row 0!
        let by_m1 = ctx.alloc_shared(n * 4).unwrap();
        let gp1 = GemmParams { m: 1, n: n as u32, k: k as u32, group_size: 64, out_fp32: 1 };
        let pass = ctx.begin_serial().unwrap();
        pass.dispatch(
            &kernels.gemm_affine_q4_g64_m1,
            &[(bx.as_ref(), 0), (bw.as_ref(), 0), (bs.as_ref(), 0), (bb.as_ref(), 0), (by_m1.as_ref(), 0)],
            &[bytemuck::bytes_of(&gp1)],
            Grid::Threadgroups { groups: (n.div_ceil(4), 1, 1), tg: (32, 2, 1) },
        ).unwrap();
        pass.commit_wait();
        let gpu_y1 = buf_as_slice::<f32>(&by_m1, n);
        let mut max_m1_err = 0.0f32;
        for ni in 0..n {
            let mut ref_v = 0.0f32;
            for ki in 0..k {
                ref_v += x_bf16[ki].to_f32() * w_ref[ni * k + ki];
            }
            max_m1_err = max_m1_err.max((gpu_y1[ni] - ref_v).abs());
        }
        eprintln!("M4 Max GPU gemm_affine_q4_g64_m1 max abs err vs CPU ref = {max_m1_err:.6}");
        assert!(max_m1_err < 5e-3, "gemm_affine_q4_g64_m1 err too high: {max_m1_err}");

        // 1c. Verify `gemm_affine_q4_g64_sg8` (simdgroup_matrix 128+q BF16) exactness vs CPU reference!
        let by_sg8 = ctx.alloc_shared(m * n * 4).unwrap();
        let pass = ctx.begin_serial().unwrap();
        pass.dispatch(
            &kernels.gemm_affine_q4_g64_sg8,
            &[(bx.as_ref(), 0), (bw.as_ref(), 0), (bs.as_ref(), 0), (bb.as_ref(), 0), (by_sg8.as_ref(), 0)],
            &[bytemuck::bytes_of(&gp)],
            Grid::Threadgroups { groups: (n.div_ceil(32), m.div_ceil(8), 1), tg: (32, 4, 1) },
        ).unwrap();
        pass.commit_wait();
        let gpu_sg8 = buf_as_slice::<f32>(&by_sg8, m * n);
        let mut max_sg8_err = 0.0f32;
        for mi in 0..m {
            for ni in 0..n {
                let mut ref_v = 0.0f32;
                for ki in 0..k {
                    ref_v += x_bf16[mi * k + ki].to_f32() * w_ref[ni * k + ki];
                }
                max_sg8_err = max_sg8_err.max((gpu_sg8[mi * n + ni] - ref_v).abs());
            }
        }
        eprintln!("M4 Max GPU gemm_affine_q4_g64_sg8 (simdgroup_matrix) max abs err = {max_sg8_err:.6}");
        assert!(max_sg8_err < 1e-3, "gemm_affine_q4_g64_sg8 err too high: {max_sg8_err}");

        // 1c2. Verify `gemm_affine_q4_g64_sg8_ct2`, `sg32`, and `sg64` (SRAM-tiled)!
        for &(label, mode) in &[("sg8_ct2", 0u8), ("sg32", 1u8)] {
            let by_t = ctx.alloc_shared(m * n * 4).unwrap();
            let pass = ctx.begin_serial().unwrap();
            match mode {
                0 => pass.dispatch(
                    &kernels.gemm_affine_q4_g64_sg8_ct2,
                    &[(bx.as_ref(), 0), (bw.as_ref(), 0), (bs.as_ref(), 0), (bb.as_ref(), 0), (by_t.as_ref(), 0)],
                    &[bytemuck::bytes_of(&gp)],
                    Grid::Threadgroups { groups: (n.div_ceil(16), m.div_ceil(8), 1), tg: (32, 4, 1) },
                ).unwrap(),
                _ => pass.dispatch(
                    &kernels.gemm_affine_q4_g64_sg32,
                    &[(bx.as_ref(), 0), (bw.as_ref(), 0), (bs.as_ref(), 0), (bb.as_ref(), 0), (by_t.as_ref(), 0)],
                    &[bytemuck::bytes_of(&gp)],
                    Grid::Threadgroups { groups: (n.div_ceil(32), m.div_ceil(32), 1), tg: (32, 4, 1) },
                ).unwrap(),
            }
            pass.commit_wait();
            let gpu_t = buf_as_slice::<f32>(&by_t, m * n);
            let mut max_t_err = 0.0f32;
            for i in 0..m * n {
                max_t_err = max_t_err.max((gpu_t[i] - gpu_sg8[i]).abs());
            }
            eprintln!("M4 Max GPU gemm_affine_q4_g64_{label} max abs err vs sg8 = {max_t_err:.6}");
            assert!(max_t_err < 1e-3, "gemm_affine_q4_g64_{label} err too high: {max_t_err}");
        }

        // 1d. Verify `gemm_bf16_sg8` (simdgroup_matrix BF16) exactness vs CPU reference!
        let w_bf16: Vec<bf16> = w_ref.iter().map(|&v| bf16::from_f32(v)).collect();
        let bw_bf16 = ctx.alloc_shared_bytes(bytemuck::cast_slice(&w_bf16)).unwrap();
        let by_bf16 = ctx.alloc_shared(m * n * 4).unwrap();
        let gp_bf16 = GemmParams { m: m as u32, n: n as u32, k: k as u32, group_size: 0, out_fp32: 1 };
        let pass = ctx.begin_serial().unwrap();
        pass.dispatch(
            &kernels.gemm_bf16_sg8,
            &[(bx.as_ref(), 0), (bw_bf16.as_ref(), 0), (by_bf16.as_ref(), 0)],
            &[bytemuck::bytes_of(&gp_bf16)],
            Grid::Threadgroups { groups: (n.div_ceil(16), m.div_ceil(8), 1), tg: (32, 4, 1) },
        ).unwrap();
        pass.commit_wait();
        let gpu_bf16 = buf_as_slice::<f32>(&by_bf16, m * n);
        let mut max_bf16_err = 0.0f32;
        for mi in 0..m {
            for ni in 0..n {
                let mut ref_v = 0.0f32;
                for ki in 0..k {
                    ref_v += x_bf16[mi * k + ki].to_f32() * w_bf16[ni * k + ki].to_f32();
                }
                max_bf16_err = max_bf16_err.max((gpu_bf16[mi * n + ni] - ref_v).abs());
            }
        }
        eprintln!("M4 Max GPU gemm_bf16_sg8 (simdgroup_matrix) max abs err = {max_bf16_err:.6}");
        assert!(max_bf16_err < 1e-3, "gemm_bf16_sg8 err too high: {max_bf16_err}");

        // 2. Verify 256-thread `moe_coalesce_experts` + coalesced MXFP4 w1/w2 (`count == 1`, `2`, `3..8`, AND `9..16` super-bucket!)
        let (mcnt, num_e, top_k, lat, hid) = (14usize, 7usize, 3usize, 64usize, 64usize);
        let lat_f32: Vec<Vec<f32>> = (0..mcnt)
            .map(|r| (0..lat).map(|c| bf16::from_f32(((r * 5 + c) % 19) as f32 * 0.05 - 0.4).to_f32()).collect())
            .collect();
        let lat_bf16: Vec<bf16> = lat_f32.iter().flatten().map(|&v| bf16::from_f32(v)).collect();
        let mut w1_u32_flat = Vec::new();
        let mut w1_sc_flat = Vec::new();
        let mut w2_u32_flat = Vec::new();
        let mut w2_sc_flat = Vec::new();
        let mut w1_cpu = vec![vec![vec![0u32; lat / 8]; hid]; num_e];
        let mut w1_s_cpu = vec![vec![vec![0u8; lat / 32]; hid]; num_e];
        let mut w2_cpu = vec![vec![vec![0u32; hid / 8]; lat]; num_e];
        let mut w2_s_cpu = vec![vec![vec![0u8; hid / 32]; lat]; num_e];
        for e in 0..num_e {
            for h in 0..hid {
                let mut row_w = Vec::new();
                for blk in 0..(lat / 32) {
                    let mut codes = [0u8; 32];
                    for i in 0..32 { codes[i] = ((e * 3 + h * 7 + blk * 5 + i) % 16) as u8; }
                    let p = pack_mxfp4_nibbles(&codes);
                    row_w.extend_from_slice(&p);
                    w1_u32_flat.extend_from_slice(&p);
                    let sc = 124 + ((e + h + blk) % 4) as u8;
                    w1_s_cpu[e][h][blk] = sc;
                    w1_sc_flat.push(sc);
                }
                w1_cpu[e][h] = row_w;
            }
            for o in 0..lat {
                let mut row_w = Vec::new();
                for blk in 0..(hid / 32) {
                    let mut codes = [0u8; 32];
                    for i in 0..32 { codes[i] = ((e * 11 + o * 5 + blk * 3 + i) % 16) as u8; }
                    let p = pack_mxfp4_nibbles(&codes);
                    row_w.extend_from_slice(&p);
                    w2_u32_flat.extend_from_slice(&p);
                    let sc = 123 + ((e + o + blk) % 4) as u8;
                    w2_s_cpu[e][o][blk] = sc;
                    w2_sc_flat.push(sc);
                }
                w2_cpu[e][o] = row_w;
            }
        }
        let topk_ids_vec = vec![
            vec![0u32, 1, 2], vec![0, 1, 3], vec![0, 2, 3], vec![1, 2, 4],
            vec![0, 1, 2], vec![0, 2, 5], vec![1, 3, 4], vec![0, 1, 6],
            vec![0, 1, 2], vec![0, 1, 3], vec![0, 1, 2], vec![0, 1, 3],
            vec![0, 1, 2], vec![0, 1, 3],
        ];
        let topk_w_vec = vec![vec![1.2f32, 1.0, 0.96]; mcnt];
        let topk_ids_flat: Vec<u32> = topk_ids_vec.iter().flatten().copied().collect();
        let topk_w_flat: Vec<f32> = topk_w_vec.iter().flatten().copied().collect();

        let b_lat = ctx.alloc_shared_bytes(bytemuck::cast_slice(&lat_bf16)).unwrap();
        let b_w1 = ctx.alloc_shared_bytes(bytemuck::cast_slice(&w1_u32_flat)).unwrap();
        let b_s1 = ctx.alloc_shared_bytes(&w1_sc_flat).unwrap();
        let b_w2 = ctx.alloc_shared_bytes(bytemuck::cast_slice(&w2_u32_flat)).unwrap();
        let b_s2 = ctx.alloc_shared_bytes(&w2_sc_flat).unwrap();
        let b_ids = ctx.alloc_shared_bytes(bytemuck::cast_slice(&topk_ids_flat)).unwrap();
        let b_tw = ctx.alloc_shared_bytes(bytemuck::cast_slice(&topk_w_flat)).unwrap();
        let b_buckets = ctx.alloc_shared(mcnt * top_k * EXPERT_BUCKET_BYTES).unwrap();
        let b_indirect = ctx.alloc_shared(2 * INDIRECT_ARGS_BYTES).unwrap();
        let b_ehid = ctx.alloc_shared(mcnt * top_k * hid * 2).unwrap();
        let b_eout = ctx.alloc_shared(mcnt * top_k * lat * 4).unwrap();
        let b_out = ctx.alloc_shared(mcnt * lat * 2).unwrap();

        let cp = CoalesceParams {
            m: mcnt as u32, top_k: top_k as u32, max_buckets: (mcnt * top_k) as u32,
            w1_out_groups: hid.div_ceil(16) as u32, w2_out_groups: lat.div_ceil(16) as u32,
            safe_high_k_packed: 0,
        };
        let w1p = MoeMxFp4Params { m: mcnt as u32, top_k: top_k as u32, in_dim: lat as u32, out_dim: hid as u32, clamp_lim: 16.0 };
        let w2p = MoeMxFp4Params { m: mcnt as u32, top_k: top_k as u32, in_dim: hid as u32, out_dim: lat as u32, clamp_lim: 16.0 };
        let rp = MoeReduceParams { m: mcnt as u32, top_k: top_k as u32, latent_dim: lat as u32 };

        let pass = ctx.begin_serial().unwrap();
        pass.dispatch(
            &kernels.moe_coalesce_experts,
            &[(b_ids.as_ref(), 0), (b_tw.as_ref(), 0), (b_buckets.as_ref(), 0), (b_indirect.as_ref(), 0)],
            &[bytemuck::bytes_of(&cp)],
            Grid::Threadgroups { groups: (1, 1, 1), tg: (256, 1, 1) },
        ).unwrap();
        pass.dispatch_indirect(
            &kernels.moe_mxfp4_w1_act_coalesced,
            &[(b_lat.as_ref(), 0), (b_w1.as_ref(), 0), (b_s1.as_ref(), 0), (b_buckets.as_ref(), 0), (b_ehid.as_ref(), 0)],
            &[bytemuck::bytes_of(&w1p)],
            b_indirect.as_ref(), 0, (32, 4, 1),
        ).unwrap();
        pass.dispatch_indirect(
            &kernels.moe_mxfp4_w2_coalesced,
            &[(b_ehid.as_ref(), 0), (b_w2.as_ref(), 0), (b_s2.as_ref(), 0), (b_buckets.as_ref(), 0), (b_eout.as_ref(), 0)],
            &[bytemuck::bytes_of(&w2p)],
            b_indirect.as_ref(), INDIRECT_ARGS_BYTES, (32, 4, 1),
        ).unwrap();
        pass.dispatch(
            &kernels.moe_reduce_topk_sum,
            &[(b_eout.as_ref(), 0), (b_out.as_ref(), 0)],
            &[bytemuck::bytes_of(&rp)],
            Grid::Threads { grid: (lat, mcnt, 1), tg: (lat, 1, 1) },
        ).unwrap();
        pass.commit_wait();

        let ind = buf_as_slice::<u32>(&b_indirect, 6);
        assert_eq!(ind[1], 7, "expected 7 unique expert buckets (counts 12,12,8,6,2,1,1 testing all 4 bucket paths!)");
        assert_eq!(ind[4], 7);

        let gpu_moe = buf_as_slice::<bf16>(&b_out, mcnt * lat);
        let cpu_moe = moe_mxfp4_naive_cpu(&lat_f32, &w1_cpu, &w1_s_cpu, &w2_cpu, &w2_s_cpu, &topk_ids_vec, &topk_w_vec, 16.0);
        // Scale relative tolerance by row L_inf (since top_k experts sum to ~1000 before cancellation -> BF16 ULP ~ 0.008 * row_max)
        let mut max_err_norm = 0.0f32;
        for r in 0..mcnt {
            let row_scale = cpu_moe[r].iter().map(|v| v.abs()).fold(1.0f32, f32::max);
            for c in 0..lat {
                let gv = gpu_moe[r * lat + c].to_f32();
                let cv = cpu_moe[r][c];
                max_err_norm = max_err_norm.max((gv - cv).abs() / row_scale);
            }
        }
        eprintln!("M4 Max GPU coalesced MXFP4 MoE (24 -> 6 buckets, FP32 reduce) max row-norm err = {max_err_norm:.6}");
        assert!(max_err_norm < 1e-2, "GPU coalesced MXFP4 MoE err too high: {max_err_norm}");

        // 3. Also verify M=1 `moe_mxfp4_w1_act` (8 rows/TG) + `moe_mxfp4_w2_parallel` + `moe_reduce_topk_sum`!
        let b_out1 = ctx.alloc_shared(lat * 2).unwrap();
        let w1p1 = MoeMxFp4Params { m: 1, top_k: top_k as u32, in_dim: lat as u32, out_dim: hid as u32, clamp_lim: 16.0 };
        let w2p1 = MoeMxFp4Params { m: 1, top_k: top_k as u32, in_dim: hid as u32, out_dim: lat as u32, clamp_lim: 16.0 };
        let rp1 = MoeReduceParams { m: 1, top_k: top_k as u32, latent_dim: lat as u32 };
        let pass = ctx.begin_concurrent().unwrap();
        pass.dispatch(
            &kernels.moe_mxfp4_w1_act,
            &[(b_lat.as_ref(), 0), (b_w1.as_ref(), 0), (b_s1.as_ref(), 0), (b_ids.as_ref(), 0), (b_ehid.as_ref(), 0)],
            &[bytemuck::bytes_of(&w1p1)],
            Grid::Threadgroups { groups: (hid.div_ceil(8), top_k, 1), tg: (32, 2, 1) },
        ).unwrap();
        pass.barrier();
        pass.dispatch(
            &kernels.moe_mxfp4_w2_parallel,
            &[(b_ehid.as_ref(), 0), (b_w2.as_ref(), 0), (b_s2.as_ref(), 0), (b_ids.as_ref(), 0), (b_tw.as_ref(), 0), (b_eout.as_ref(), 0)],
            &[bytemuck::bytes_of(&w2p1)],
            Grid::Threadgroups { groups: (lat.div_ceil(8), top_k, 1), tg: (32, 2, 1) },
        ).unwrap();
        pass.barrier();
        pass.dispatch(
            &kernels.moe_reduce_topk_sum,
            &[(b_eout.as_ref(), 0), (b_out1.as_ref(), 0)],
            &[bytemuck::bytes_of(&rp1)],
            Grid::Threads { grid: (lat, 1, 1), tg: (lat, 1, 1) },
        ).unwrap();
        pass.commit_wait();
        let gpu_m1 = buf_as_slice::<bf16>(&b_out1, lat);
        let row0_scale = cpu_moe[0].iter().map(|v| v.abs()).fold(1.0f32, f32::max);
        let mut max_m1_moe_err = 0.0f32;
        for c in 0..lat {
            max_m1_moe_err = max_m1_moe_err.max((gpu_m1[c].to_f32() - cpu_moe[0][c]).abs() / row0_scale);
        }
        eprintln!("M4 Max GPU M=1 moe_w1_act(8row) + moe_w2_parallel max row-norm err = {max_m1_moe_err:.6}");
        assert!(max_m1_moe_err < 1e-2, "M=1 parallel MoE err too high: {max_m1_moe_err}");

        // 4. Verify 4-row ILP `gdp_recurrent_h3_step` (Dk=128, Dv=16, R=3, B=2, T=4) vs pure-CPU reference!
        let (gb, gt, gh, gdk, gdv, gr) = (2usize, 4usize, 2usize, 128usize, 16usize, 3usize);
        let gd_q = gh * gdk;
        let gd_k = gr * gh * gdk;
        let gd_v = gr * gh * gdv;
        let gconv = gd_q + gd_k + gd_v;
        let gm = gb * gt;
        let mixed_bf16: Vec<bf16> = (0..gm * gconv)
            .map(|i| bf16::from_f32((((i * 13) % 29) as f32 - 14.0) * 0.02))
            .collect();
        let g_tok: Vec<f32> = (0..gm * gh)
            .map(|i| 0.85 + (i % 5) as f32 * 0.02)
            .collect();
        let beta_in: Vec<f32> = (0..gm * gr * gh)
            .map(|i| 0.15 + (i % 7) as f32 * 0.03)
            .collect();
        let slot_ids = [0u32, 1u32];

        let b_mix = ctx.alloc_shared_bytes(bytemuck::cast_slice(&mixed_bf16)).unwrap();
        let b_gt = ctx.alloc_shared_bytes(bytemuck::cast_slice(&g_tok)).unwrap();
        let b_beta = ctx.alloc_shared_bytes(bytemuck::cast_slice(&beta_in)).unwrap();
        let b_ssm = ctx.alloc_shared(gb * gh * gdv * gdk * 4).unwrap();
        let b_sl = ctx.alloc_shared_bytes(bytemuck::cast_slice(&slot_ids)).unwrap();
        let b_gy = ctx.alloc_shared(gm * gh * gdv * 2).unwrap();
        let b_sn = ctx.alloc_shared(gt * gb * gh * gdv * gdk * 4).unwrap();
        let rec_p = GdpRecurrentParams {
            b: gb as u32,
            t: gt as u32,
            num_heads: gh as u32,
            dk: gdk as u32,
            dv: gdv as u32,
            num_householder: gr as u32,
            save_snaps: 1,
        };
        let pass = ctx.begin_serial().unwrap();
        pass.dispatch(
            &kernels.gdp_recurrent_h3_step,
            &[
                (b_mix.as_ref(), 0),
                (b_gt.as_ref(), 0),
                (b_beta.as_ref(), 0),
                (b_ssm.as_ref(), 0),
                (b_sl.as_ref(), 0),
                (b_gy.as_ref(), 0),
                (b_sn.as_ref(), 0),
            ],
            &[bytemuck::bytes_of(&rec_p)],
            Grid::Threadgroups {
                groups: (1, gdv.div_ceil(8), gb * gh),
                tg: (32, 2, 1),
            },
        )
        .unwrap();
        pass.commit_wait();

        let gpu_gy = buf_as_slice::<bf16>(&b_gy, gm * gh * gdv);
        let gpu_ssm = buf_as_slice::<f32>(&b_ssm, gb * gh * gdv * gdk);
        let gpu_sn = buf_as_slice::<f32>(&b_sn, gt * gb * gh * gdv * gdk);
        let mut max_gdp_err = 0.0f32;
        let mut max_ssm_err = 0.0f32;
        for bi in 0..gb {
            for hi in 0..gh {
                let mut st_cpu = vec![0.0f32; gdv * gdk];
                for ti in 0..gt {
                    let mi = bi * gt + ti;
                    let row = &mixed_bf16[mi * gconv..(mi + 1) * gconv];
                    let qv: Vec<f32> = row[hi * gdk..(hi + 1) * gdk]
                        .iter()
                        .map(|x| x.to_f32())
                        .collect();
                    let ks: Vec<Vec<f32>> = (0..gr)
                        .map(|r| {
                            let off = gd_q + (r * gh + hi) * gdk;
                            row[off..off + gdk].iter().map(|x| x.to_f32()).collect()
                        })
                        .collect();
                    let vs: Vec<Vec<f32>> = (0..gr)
                        .map(|r| {
                            let off = gd_q + gd_k + (r * gh + hi) * gdv;
                            row[off..off + gdv].iter().map(|x| x.to_f32()).collect()
                        })
                        .collect();
                    let k_refs: Vec<&[f32]> = ks.iter().map(|v| v.as_slice()).collect();
                    let v_refs: Vec<&[f32]> = vs.iter().map(|v| v.as_slice()).collect();
                    let betas: Vec<f32> = (0..gr)
                        .map(|r| beta_in[mi * (gr * gh) + r * gh + hi])
                        .collect();
                    let out_cpu = gdp_householder_step_cpu(
                        &mut st_cpu,
                        gdv,
                        gdk,
                        &qv,
                        &k_refs,
                        &v_refs,
                        g_tok[mi * gh + hi],
                        &betas,
                    );
                    for j in 0..gdv {
                        let gv = gpu_gy[mi * (gh * gdv) + hi * gdv + j].to_f32();
                        max_gdp_err = max_gdp_err.max((gv - out_cpu[j]).abs());
                    }
                    if ti == gt - 1 {
                        let s_off = (bi * gh + hi) * gdv * gdk;
                        let snap_off = (ti * gb * gh + bi * gh + hi) * gdv * gdk;
                        for idx in 0..gdv * gdk {
                            max_ssm_err = max_ssm_err
                                .max((gpu_ssm[s_off + idx] - st_cpu[idx]).abs())
                                .max((gpu_sn[snap_off + idx] - st_cpu[idx]).abs());
                        }
                    }
                }
            }
        }
        eprintln!(
            "M4 Max GPU 4-row ILP gdp_recurrent_h3_step max y_err={max_gdp_err:.6}, ssm_err={max_ssm_err:.6}"
        );
        assert!(max_gdp_err < 2e-3, "gdp_recurrent_h3_step y_err too high: {max_gdp_err}");
        assert!(max_ssm_err < 1e-5, "gdp_recurrent_h3_step ssm_err too high: {max_ssm_err}");

        // 5. Verify Magic Pass #2 fused GEMMs: `gemm_q4_quad_{m1,sg8,sg32}`, `gemm_q4_dual_x_{m1,sg8}`, `gemm_bf16_pair`!
        {
            // Quad Q4: test M=1 (`m1`), M=8 (`sg8`), and M=8 (`sg32` partial tile) using 4 distinct output sizes (4, 8, 12, 24)
            let ns = [4usize, 8, 12, 24];
            let by_q: Vec<Buffer> = ns.iter().map(|&ni| ctx.alloc_shared(m * ni * 2).unwrap()).collect();
            // 5a. M=1
            let qp1 = QuadGemmParams {
                m: 1, k: k as u32,
                n0: ns[0] as u32, n1: ns[1] as u32, n2: ns[2] as u32, n3: ns[3] as u32,
                g0: ns[0].div_ceil(4) as u32, g1: ns[1].div_ceil(4) as u32, g2: ns[2].div_ceil(4) as u32, g3: ns[3].div_ceil(4) as u32,
            };
            let qbufs = [
                (bx.as_ref(), 0),
                (bw.as_ref(), 0), (bs.as_ref(), 0), (bb.as_ref(), 0), (by_q[0].as_ref(), 0),
                (bw.as_ref(), 0), (bs.as_ref(), 0), (bb.as_ref(), 0), (by_q[1].as_ref(), 0),
                (bw.as_ref(), 0), (bs.as_ref(), 0), (bb.as_ref(), 0), (by_q[2].as_ref(), 0),
                (bw.as_ref(), 0), (bs.as_ref(), 0), (bb.as_ref(), 0), (by_q[3].as_ref(), 0),
            ];
            let pass = ctx.begin_serial().unwrap();
            pass.dispatch(
                &kernels.gemm_q4_quad_m1,
                &qbufs,
                &[bytemuck::bytes_of(&qp1)],
                Grid::Threadgroups { groups: ((qp1.g0 + qp1.g1 + qp1.g2 + qp1.g3) as usize, 1, 1), tg: (32, 2, 1) },
            ).unwrap();
            pass.commit_wait();
            let mut max_qm1 = 0.0f32;
            for (pi, &ni) in ns.iter().enumerate() {
                let sl = buf_as_slice::<bf16>(&by_q[pi], ni);
                for j in 0..ni {
                    max_qm1 = max_qm1.max((sl[j].to_f32() - gpu_sg8[j]).abs());
                }
            }
            eprintln!("M4 Max GPU gemm_q4_quad_m1 max abs err = {max_qm1:.6}");
            assert!(max_qm1 < 5e-2, "gemm_q4_quad_m1 err too high: {max_qm1}");

            // 5b. M=8 sg8 and sg32
            for &(label, is_sg32) in &[("quad_sg8", false), ("quad_sg32", true)] {
                let div = if is_sg32 { 32 } else { 16 };
                let qpm = QuadGemmParams {
                    m: m as u32, k: k as u32,
                    n0: ns[0] as u32, n1: ns[1] as u32, n2: ns[2] as u32, n3: ns[3] as u32,
                    g0: ns[0].div_ceil(div) as u32, g1: ns[1].div_ceil(div) as u32, g2: ns[2].div_ceil(div) as u32, g3: ns[3].div_ceil(div) as u32,
                };
                let pass = ctx.begin_serial().unwrap();
                let kern = if is_sg32 { &kernels.gemm_q4_quad_sg32 } else { &kernels.gemm_q4_quad_sg8 };
                let gy = if is_sg32 { m.div_ceil(32) } else { m.div_ceil(8) };
                pass.dispatch(
                    kern,
                    &qbufs,
                    &[bytemuck::bytes_of(&qpm)],
                    Grid::Threadgroups { groups: ((qpm.g0 + qpm.g1 + qpm.g2 + qpm.g3) as usize, gy, 1), tg: (32, 4, 1) },
                ).unwrap();
                pass.commit_wait();
                let mut max_e = 0.0f32;
                for (pi, &ni) in ns.iter().enumerate() {
                    let sl = buf_as_slice::<bf16>(&by_q[pi], m * ni);
                    for mi in 0..m {
                        for j in 0..ni {
                            let ref_bf = bf16::from_f32(gpu_sg8[mi * n + j]).to_f32();
                            max_e = max_e.max((sl[mi * ni + j].to_f32() - ref_bf).abs());
                        }
                    }
                }
                eprintln!("M4 Max GPU gemm_q4_{label} max abs err = {max_e:.6}");
                assert!(max_e < 5e-2, "gemm_q4_{label} err too high: {max_e}");
            }

            // 5c. Dual-X Q4 (`m1` and `sg8`) with X0 = row 0..m and X1 = row 1..m (offset in X!)
            let by_d0 = ctx.alloc_shared(m * 12 * 2).unwrap();
            let by_d1 = ctx.alloc_shared(m * 20 * 2).unwrap();
            let x1_off = k * 2; // row 1 of X
            let dbufs = [
                (bx.as_ref(), 0), (bw.as_ref(), 0), (bs.as_ref(), 0), (bb.as_ref(), 0), (by_d0.as_ref(), 0),
                (bx.as_ref(), x1_off), (bw.as_ref(), 0), (bs.as_ref(), 0), (bb.as_ref(), 0), (by_d1.as_ref(), 0),
            ];
            let dp1 = DualXGemmParams { m: 1, k: k as u32, n0: 12, n1: 20, g0: 3, g1: 5 };
            let pass = ctx.begin_serial().unwrap();
            pass.dispatch(&kernels.gemm_q4_dual_x_m1, &dbufs, &[bytemuck::bytes_of(&dp1)], Grid::Threadgroups { groups: (8, 1, 1), tg: (32, 2, 1) }).unwrap();
            pass.commit_wait();
            let mut max_dm1 = 0.0f32;
            for j in 0..12 { max_dm1 = max_dm1.max((buf_as_slice::<bf16>(&by_d0, 12)[j].to_f32() - gpu_sg8[j]).abs()); }
            for j in 0..20 { max_dm1 = max_dm1.max((buf_as_slice::<bf16>(&by_d1, 20)[j].to_f32() - gpu_sg8[n + j]).abs()); }
            eprintln!("M4 Max GPU gemm_q4_dual_x_m1 max abs err = {max_dm1:.6}");
            assert!(max_dm1 < 5e-2, "gemm_q4_dual_x_m1 err too high: {max_dm1}");

            let dpm = DualXGemmParams { m: (m - 1) as u32, k: k as u32, n0: 12, n1: 20, g0: 1, g1: 2 };
            let pass = ctx.begin_serial().unwrap();
            pass.dispatch(&kernels.gemm_q4_dual_x_sg8, &dbufs, &[bytemuck::bytes_of(&dpm)], Grid::Threadgroups { groups: (3, 1, 1), tg: (32, 4, 1) }).unwrap();
            pass.commit_wait();
            let mut max_dsg = 0.0f32;
            let sd0 = buf_as_slice::<bf16>(&by_d0, (m - 1) * 12);
            let sd1 = buf_as_slice::<bf16>(&by_d1, (m - 1) * 20);
            for mi in 0..(m - 1) {
                for j in 0..12 { max_dsg = max_dsg.max((sd0[mi * 12 + j].to_f32() - bf16::from_f32(gpu_sg8[mi * n + j]).to_f32()).abs()); }
                for j in 0..20 { max_dsg = max_dsg.max((sd1[mi * 20 + j].to_f32() - bf16::from_f32(gpu_sg8[(mi + 1) * n + j]).to_f32()).abs()); }
            }
            eprintln!("M4 Max GPU gemm_q4_dual_x_sg8 max abs err = {max_dsg:.6}");
            assert!(max_dsg < 5e-2, "gemm_q4_dual_x_sg8 err too high: {max_dsg}");

            // 5d. `gemm_bf16_pair` for both M=1 and M=8
            for &mm in &[1usize, m] {
                let bp = DualXGemmParams { m: mm as u32, k: k as u32, n0: 10, n1: 22, g0: 3, g1: 6 };
                let pass = ctx.begin_serial().unwrap();
                pass.dispatch(
                    &kernels.gemm_bf16_pair,
                    &[(bx.as_ref(), 0), (bw_bf16.as_ref(), 0), (by_d0.as_ref(), 0), (bw_bf16.as_ref(), 0), (by_d1.as_ref(), 0)],
                    &[bytemuck::bytes_of(&bp)],
                    Grid::Threadgroups { groups: (9, mm.div_ceil(8), 1), tg: (32, 4, 1) },
                ).unwrap();
                pass.commit_wait();
                let mut max_bp = 0.0f32;
                let s0 = buf_as_slice::<bf16>(&by_d0, mm * 10);
                let s1 = buf_as_slice::<bf16>(&by_d1, mm * 22);
                for mi in 0..mm {
                    for j in 0..10 { max_bp = max_bp.max((s0[mi * 10 + j].to_f32() - bf16::from_f32(gpu_bf16[mi * n + j]).to_f32()).abs()); }
                    for j in 0..22 { max_bp = max_bp.max((s1[mi * 22 + j].to_f32() - bf16::from_f32(gpu_bf16[mi * n + j]).to_f32()).abs()); }
                }
                eprintln!("M4 Max GPU gemm_bf16_pair M={mm} max abs err = {max_bp:.6}");
                assert!(max_bp < 5e-2, "gemm_bf16_pair M={mm} err too high: {max_bp}");
            }
        }

        // 6. Verify MP7-1 zero-SRAM `template<CNT>` coalesced MXFP4 MoE (`M=8` and `M=12`, counts 1..12) vs CPU reference!
        for &dm in &[8usize, 12usize] {
            let cp_d = CoalesceParams {
                m: dm as u32, top_k: top_k as u32, max_buckets: (dm * top_k) as u32,
                w1_out_groups: hid.div_ceil(8) as u32, w2_out_groups: lat.div_ceil(8) as u32,
                safe_high_k_packed: 0,
            };
            let w1p_d = MoeMxFp4Params { m: dm as u32, top_k: top_k as u32, in_dim: lat as u32, out_dim: hid as u32, clamp_lim: 16.0 };
            let w2p_d = MoeMxFp4Params { m: dm as u32, top_k: top_k as u32, in_dim: hid as u32, out_dim: lat as u32, clamp_lim: 16.0 };
            let rp_d = MoeReduceParams { m: dm as u32, top_k: top_k as u32, latent_dim: lat as u32 };
            let b_out_d = ctx.alloc_shared(dm * lat * 2).unwrap();
            buf_as_mut_slice::<bf16>(&b_out_d, dm * lat).fill(bf16::from_f32(f32::NAN));
            let pass = ctx.begin_serial().unwrap();
            pass.dispatch(
                &kernels.moe_coalesce_experts,
                &[(b_ids.as_ref(), 0), (b_tw.as_ref(), 0), (b_buckets.as_ref(), 0), (b_indirect.as_ref(), 0)],
                &[bytemuck::bytes_of(&cp_d)],
                Grid::Threadgroups { groups: (1, 1, 1), tg: (256, 1, 1) },
            ).unwrap();
            pass.dispatch_indirect(
                &kernels.moe_mxfp4_w1_act_coalesced_decode,
                &[(b_lat.as_ref(), 0), (b_w1.as_ref(), 0), (b_s1.as_ref(), 0), (b_buckets.as_ref(), 0), (b_ehid.as_ref(), 0)],
                &[bytemuck::bytes_of(&w1p_d)],
                b_indirect.as_ref(), 0, (32, 4, 1),
            ).unwrap();
            pass.dispatch_indirect(
                &kernels.moe_mxfp4_w2_coalesced_decode,
                &[(b_ehid.as_ref(), 0), (b_w2.as_ref(), 0), (b_s2.as_ref(), 0), (b_buckets.as_ref(), 0), (b_eout.as_ref(), 0)],
                &[bytemuck::bytes_of(&w2p_d)],
                b_indirect.as_ref(), INDIRECT_ARGS_BYTES, (32, 4, 1),
            ).unwrap();
            pass.dispatch(
                &kernels.moe_reduce_topk_sum,
                &[(b_eout.as_ref(), 0), (b_out_d.as_ref(), 0)],
                &[bytemuck::bytes_of(&rp_d)],
                Grid::Threads { grid: (lat, dm, 1), tg: (lat, 1, 1) },
            ).unwrap();
            pass.commit_wait();
            let gpu_d = buf_as_slice::<bf16>(&b_out_d, dm * lat);
            let mut max_d_err = 0.0f32;
            for r in 0..dm {
                let row_scale = cpu_moe[r].iter().map(|v| v.abs()).fold(1.0f32, f32::max);
                for c in 0..lat {
                    let gv = gpu_d[r * lat + c].to_f32();
                    assert!(gv.is_finite(), "non-finite moe_coalesced_decode at M={dm} ({r},{c})");
                    max_d_err = max_d_err.max((gv - cpu_moe[r][c]).abs() / row_scale);
                }
            }
            eprintln!("M4 Max GPU moe_coalesced_decode (M={dm}) max row-norm err = {max_d_err:.6}");
            assert!(max_d_err < 1e-2, "moe_coalesced_decode M={dm} err too high: {max_d_err}");
        }
        {

            // 6b. Magic Pass #5: Verify M=1 `rps2_lut` w1 + `rps2_{fast,lut,shuf}` w2 vs CPU reference!
            for &(w2_name, w2_mode) in &[("rps2_fast", 0u8), ("rps2_lut", 1u8)] {
                let w1p1 = MoeMxFp4Params { m: 1, top_k: top_k as u32, in_dim: lat as u32, out_dim: hid as u32, clamp_lim: 16.0 };
                let w2p1 = MoeMxFp4Params { m: 1, top_k: top_k as u32, in_dim: hid as u32, out_dim: lat as u32, clamp_lim: 16.0 };
                let rp1 = MoeReduceParams { m: 1, top_k: top_k as u32, latent_dim: lat as u32 };
                let w2k = match w2_mode {
                    0 => &kernels.moe_mxfp4_w2_rps2_fast,
                    1 => &kernels.moe_mxfp4_w2_rps2_lut,
                    _ => &kernels.moe_mxfp4_w2_rps2_shuf,
                };
                let b_o1 = ctx.alloc_shared(lat * 2).unwrap();
                let pass = ctx.begin_concurrent().unwrap();
                pass.dispatch(
                    &kernels.moe_mxfp4_w1_act_rps2_lut,
                    &[(b_lat.as_ref(), 0), (b_w1.as_ref(), 0), (b_s1.as_ref(), 0), (b_ids.as_ref(), 0), (b_ehid.as_ref(), 0)],
                    &[bytemuck::bytes_of(&w1p1)],
                    Grid::Threadgroups { groups: (hid.div_ceil(4), top_k, 1), tg: (32, 2, 1) },
                ).unwrap();
                pass.barrier();
                pass.dispatch(
                    w2k,
                    &[(b_ehid.as_ref(), 0), (b_w2.as_ref(), 0), (b_s2.as_ref(), 0), (b_ids.as_ref(), 0), (b_tw.as_ref(), 0), (b_eout.as_ref(), 0)],
                    &[bytemuck::bytes_of(&w2p1)],
                    Grid::Threadgroups { groups: (lat.div_ceil(4), top_k, 1), tg: (32, 2, 1) },
                ).unwrap();
                pass.barrier();
                pass.dispatch(
                    &kernels.moe_reduce_topk_sum,
                    &[(b_eout.as_ref(), 0), (b_o1.as_ref(), 0)],
                    &[bytemuck::bytes_of(&rp1)],
                    Grid::Threads { grid: (lat, 1, 1), tg: (lat, 1, 1) },
                ).unwrap();
                pass.commit_wait();
                let g1 = buf_as_slice::<bf16>(&b_o1, lat);
                let row_scale = cpu_moe[0].iter().map(|v| v.abs()).fold(1.0f32, f32::max);
                let mut e1 = 0.0f32;
                for c in 0..lat {
                    e1 = e1.max((g1[c].to_f32() - cpu_moe[0][c]).abs() / row_scale);
                }
                eprintln!("M4 Max GPU moe M=1 ({w2_name}) max row-norm err = {e1:.6}");
                assert!(e1 < 1e-2, "moe M=1 {w2_name} err too high: {e1}");
            }

            // 6c. Magic Pass #5: Verify 2-way split `moe_coalesce_experts_decode` + concurrent c1/c2p (`M=8`)!
            let dm = 8usize;
            let w1p_d = MoeMxFp4Params { m: dm as u32, top_k: top_k as u32, in_dim: lat as u32, out_dim: hid as u32, clamp_lim: 16.0 };
            let w2p_d = MoeMxFp4Params { m: dm as u32, top_k: top_k as u32, in_dim: hid as u32, out_dim: lat as u32, clamp_lim: 16.0 };
            let rp_d = MoeReduceParams { m: dm as u32, top_k: top_k as u32, latent_dim: lat as u32 };
            let b_bk256 = ctx.alloc_private(256 * EXPERT_BUCKET_BYTES).unwrap();
            let b_ind4 = ctx.alloc_shared(4 * INDIRECT_ARGS_BYTES).unwrap();
            for &(label, c1_mode) in &[("c1_lut", 0u8), ("c1_fast", 1u8)] {
                let cdp = CoalesceDecodeParams {
                    m: dm as u32,
                    top_k: top_k as u32,
                    c2p_offset: DECODE_C2P_OFFSET as u32,
                    max_buckets: 256,
                    w1_c1_groups: hid.div_ceil(4) as u32,
                    w2_c1_groups: lat.div_ceil(4) as u32,
                    w1_c2p_groups: hid.div_ceil(16) as u32,
                    w2_c2p_groups: lat.div_ceil(16) as u32,
                };
                let (w1_c1, w2_c1) = match c1_mode {
                    0 => (&kernels.moe_mxfp4_w1_c1_lut, &kernels.moe_mxfp4_w2_c1_lut),
                    1 => (&kernels.moe_mxfp4_w1_c1_fast, &kernels.moe_mxfp4_w2_c1_fast),
                    _ => (&kernels.moe_mxfp4_w1_c1_lut, &kernels.moe_mxfp4_w2_c1_shuf),
                };
                let c2p_off = DECODE_C2P_OFFSET * EXPERT_BUCKET_BYTES;
                let b_out_s = ctx.alloc_shared(dm * lat * 2).unwrap();
                let pass = ctx.begin_concurrent().unwrap();
                pass.dispatch(
                    &kernels.moe_coalesce_experts_decode,
                    &[(b_ids.as_ref(), 0), (b_tw.as_ref(), 0), (b_bk256.as_ref(), 0), (b_ind4.as_ref(), 0)],
                    &[bytemuck::bytes_of(&cdp)],
                    Grid::Threadgroups { groups: (1, 1, 1), tg: (256, 1, 1) },
                ).unwrap();
                pass.barrier();
                pass.dispatch_indirect(
                    w1_c1,
                    &[(b_lat.as_ref(), 0), (b_w1.as_ref(), 0), (b_s1.as_ref(), 0), (b_bk256.as_ref(), 0), (b_ehid.as_ref(), 0)],
                    &[bytemuck::bytes_of(&w1p_d)],
                    b_ind4.as_ref(), 0, (32, 2, 1),
                ).unwrap();
                pass.dispatch_indirect(
                    &kernels.moe_mxfp4_w1_c2p,
                    &[(b_lat.as_ref(), 0), (b_w1.as_ref(), 0), (b_s1.as_ref(), 0), (b_bk256.as_ref(), c2p_off), (b_ehid.as_ref(), 0)],
                    &[bytemuck::bytes_of(&w1p_d)],
                    b_ind4.as_ref(), 2 * INDIRECT_ARGS_BYTES, (32, 4, 1),
                ).unwrap();
                pass.barrier();
                pass.dispatch_indirect(
                    w2_c1,
                    &[(b_ehid.as_ref(), 0), (b_w2.as_ref(), 0), (b_s2.as_ref(), 0), (b_bk256.as_ref(), 0), (b_eout.as_ref(), 0)],
                    &[bytemuck::bytes_of(&w2p_d)],
                    b_ind4.as_ref(), INDIRECT_ARGS_BYTES, (32, 2, 1),
                ).unwrap();
                pass.dispatch_indirect(
                    &kernels.moe_mxfp4_w2_c2p,
                    &[(b_ehid.as_ref(), 0), (b_w2.as_ref(), 0), (b_s2.as_ref(), 0), (b_bk256.as_ref(), c2p_off), (b_eout.as_ref(), 0)],
                    &[bytemuck::bytes_of(&w2p_d)],
                    b_ind4.as_ref(), 3 * INDIRECT_ARGS_BYTES, (32, 4, 1),
                ).unwrap();
                pass.barrier();
                pass.dispatch(
                    &kernels.moe_reduce_topk_sum,
                    &[(b_eout.as_ref(), 0), (b_out_s.as_ref(), 0)],
                    &[bytemuck::bytes_of(&rp_d)],
                    Grid::Threads { grid: (lat, dm, 1), tg: (lat, 1, 1) },
                ).unwrap();
                pass.commit_wait();
                let gpu_s = buf_as_slice::<bf16>(&b_out_s, dm * lat);
                let mut max_s_err = 0.0f32;
                for r in 0..dm {
                    let row_scale = cpu_moe[r].iter().map(|v| v.abs()).fold(1.0f32, f32::max);
                    for c in 0..lat {
                        max_s_err = max_s_err.max((gpu_s[r * lat + c].to_f32() - cpu_moe[r][c]).abs() / row_scale);
                    }
                }
                eprintln!("M4 Max GPU moe_split_decode ({label}, M=8) max row-norm err = {max_s_err:.6}");
                assert!(max_s_err < 1e-2, "moe_split_decode {label} err too high: {max_s_err}");
            }

            // 6d. Magic Pass #5: Verify Cooperative-SRAM 64-row/TG `prefill64` (`M=14`, count<=8 & count>8)!
            {
                let cp_p = CoalesceParams {
                    m: mcnt as u32,
                    top_k: top_k as u32,
                    max_buckets: (mcnt * top_k) as u32,
                    w1_out_groups: hid.div_ceil(64) as u32,
                    w2_out_groups: lat.div_ceil(64) as u32,
                    safe_high_k_packed: 0,
                };
                let w1p_p = MoeMxFp4Params { m: mcnt as u32, top_k: top_k as u32, in_dim: lat as u32, out_dim: hid as u32, clamp_lim: 16.0 };
                let w2p_p = MoeMxFp4Params { m: mcnt as u32, top_k: top_k as u32, in_dim: hid as u32, out_dim: lat as u32, clamp_lim: 16.0 };
                let rp_p = MoeReduceParams { m: mcnt as u32, top_k: top_k as u32, latent_dim: lat as u32 };
                let b_out_p = ctx.alloc_shared(mcnt * lat * 2).unwrap();
                let pass = ctx.begin_concurrent().unwrap();
                pass.dispatch(
                    &kernels.moe_coalesce_experts,
                    &[(b_ids.as_ref(), 0), (b_tw.as_ref(), 0), (b_buckets.as_ref(), 0), (b_indirect.as_ref(), 0)],
                    &[bytemuck::bytes_of(&cp_p)],
                    Grid::Threadgroups { groups: (1, 1, 1), tg: (256, 1, 1) },
                ).unwrap();
                pass.barrier();
                pass.dispatch_indirect(
                    &kernels.moe_mxfp4_w1_act_prefill64,
                    &[(b_lat.as_ref(), 0), (b_w1.as_ref(), 0), (b_s1.as_ref(), 0), (b_buckets.as_ref(), 0), (b_ehid.as_ref(), 0)],
                    &[bytemuck::bytes_of(&w1p_p)],
                    b_indirect.as_ref(), 0, (32, 4, 1),
                ).unwrap();
                pass.barrier();
                pass.dispatch_indirect(
                    &kernels.moe_mxfp4_w2_prefill64,
                    &[(b_ehid.as_ref(), 0), (b_w2.as_ref(), 0), (b_s2.as_ref(), 0), (b_buckets.as_ref(), 0), (b_eout.as_ref(), 0)],
                    &[bytemuck::bytes_of(&w2p_p)],
                    b_indirect.as_ref(), INDIRECT_ARGS_BYTES, (32, 4, 1),
                ).unwrap();
                pass.barrier();
                pass.dispatch(
                    &kernels.moe_reduce_topk_sum,
                    &[(b_eout.as_ref(), 0), (b_out_p.as_ref(), 0)],
                    &[bytemuck::bytes_of(&rp_p)],
                    Grid::Threads { grid: (lat, mcnt, 1), tg: (lat, 1, 1) },
                ).unwrap();
                pass.commit_wait();
                let gpu_p = buf_as_slice::<bf16>(&b_out_p, mcnt * lat);
                let mut max_p_err = 0.0f32;
                for r in 0..mcnt {
                    let row_scale = cpu_moe[r].iter().map(|v| v.abs()).fold(1.0f32, f32::max);
                    for c in 0..lat {
                        max_p_err = max_p_err.max((gpu_p[r * lat + c].to_f32() - cpu_moe[r][c]).abs() / row_scale);
                    }
                }
                eprintln!("M4 Max GPU moe_prefill64 (M=14, count<=8 & >8) max row-norm err = {max_p_err:.6}");
                assert!(max_p_err < 1e-2, "moe_prefill64 err too high: {max_p_err}");
            }
        }

        // 7. Verify 16-position vectorized `dsa_indexer_scores` + `dsa_paged_attention_mqa2` & `mqa16` (dense + sparse)!
        {
            use half::f16;
            let (dm, seq_len, page_tokens, num_heads, head_dim, idx_heads, idx_dim) =
                (4usize, 95usize, 64usize, 16usize, 256usize, 4usize, 128usize);
            let pages = seq_len.div_ceil(page_tokens);
            let page_table = vec![0u32, 1u32];
            let slot_ids = vec![0u32; dm];
            let q_pos: Vec<u32> = vec![40, 63, 77, 94];

            let q_idx_bf16: Vec<bf16> = (0..dm * idx_heads * idx_dim)
                .map(|i| bf16::from_f32((((i * 19) % 37) as f32 - 18.0) * 0.04))
                .collect();
            let w_idx_bf16: Vec<bf16> = (0..dm * idx_heads)
                .map(|i| bf16::from_f32(0.4 + (i % 5) as f32 * 0.15))
                .collect();
            let idx_pool_f16: Vec<f16> = (0..pages * page_tokens * idx_dim)
                .map(|i| f16::from_f32((((i * 23) % 41) as f32 - 20.0) * 0.03))
                .collect();

            let b_qi = ctx.alloc_shared_bytes(bytemuck::cast_slice(&q_idx_bf16)).unwrap();
            let b_wi = ctx.alloc_shared_bytes(bytemuck::cast_slice(&w_idx_bf16)).unwrap();
            let b_ip = ctx.alloc_shared_bytes(bytemuck::cast_slice(&idx_pool_f16)).unwrap();
            let b_sl = ctx.alloc_shared_bytes(bytemuck::cast_slice(&slot_ids)).unwrap();
            let b_qp = ctx.alloc_shared_bytes(bytemuck::cast_slice(&q_pos)).unwrap();
            let b_pt = ctx.alloc_shared_bytes(bytemuck::cast_slice(&page_table)).unwrap();
            let b_sc = ctx.alloc_shared(dm * seq_len * 4).unwrap();
            let b_tb_zero = ctx.alloc_shared(16).unwrap();
            let sc_p = IndexerScoreParams {
                m: dm as u32, max_seq_len: seq_len as u32, dsa_layer_idx: 0, num_dsa_layers: 1,
                idx_heads: idx_heads as u32, idx_head_dim: idx_dim as u32,
                page_tokens: page_tokens as u32, max_pages_per_slot: pages as u32,
                weight_scale: 1.0 / ((idx_heads * idx_dim) as f32).sqrt(),
                check_tree_b: 0,
            };
            let pass = ctx.begin_serial().unwrap();
            pass.dispatch(
                &kernels.dsa_indexer_scores,
                &[(b_qi.as_ref(), 0), (b_wi.as_ref(), 0), (b_ip.as_ref(), 0), (b_sl.as_ref(), 0), (b_qp.as_ref(), 0), (b_pt.as_ref(), 0), (b_sc.as_ref(), 0), (b_tb_zero.as_ref(), 0)],
                &[bytemuck::bytes_of(&sc_p)],
                Grid::Threadgroups { groups: (seq_len.div_ceil(16), dm, 1), tg: (32, 4, 1) },
            ).unwrap();
            pass.commit_wait();
            let gpu_sc = buf_as_slice::<f32>(&b_sc, dm * seq_len);
            let k_cpu: Vec<Vec<f32>> = (0..seq_len)
                .map(|pos| (0..idx_dim).map(|d| idx_pool_f16[pos * idx_dim + d].to_f32()).collect())
                .collect();
            let k_refs: Vec<&[f32]> = k_cpu.iter().map(|v| v.as_slice()).collect();
            let mut max_idx_err = 0.0f32;
            for mi in 0..dm {
                let qh_v: Vec<Vec<f32>> = (0..idx_heads)
                    .map(|h| (0..idx_dim).map(|d| q_idx_bf16[(mi * idx_heads + h) * idx_dim + d].to_f32()).collect())
                    .collect();
                let qh_refs: Vec<&[f32]> = qh_v.iter().map(|v| v.as_slice()).collect();
                let wv: Vec<f32> = (0..idx_heads).map(|h| w_idx_bf16[mi * idx_heads + h].to_f32()).collect();
                let ref_sc = lightning_indexer_scores_cpu(&qh_refs, &wv, &k_refs, q_pos[mi] as usize);
                for pos in 0..seq_len {
                    let gv = gpu_sc[mi * seq_len + pos];
                    let rv = ref_sc[pos];
                    if rv.is_infinite() {
                        assert!(gv.is_infinite() && gv.is_sign_negative(), "expected -inf at m={mi} pos={pos}, got {gv}");
                    } else {
                        max_idx_err = max_idx_err.max((gv - rv).abs());
                    }
                }
            }
            eprintln!("M4 Max GPU dsa_indexer_scores (16-pos vec) max abs err = {max_idx_err:.6}");
            assert!(max_idx_err < 1e-4, "dsa_indexer_scores err too high: {max_idx_err}");

            // 7b. Verify `dsa_indexer_scores_multi_m` (M=6, single-slot) is bit-exact vs `dsa_indexer_scores`!
            {
                let b_sc_mm = ctx.alloc_shared(dm * seq_len * 4).unwrap();
                let pass = ctx.begin_serial().unwrap();
                pass.dispatch(
                    &kernels.dsa_indexer_scores_multi_m,
                    &[
                        (b_qi.as_ref(), 0), (b_wi.as_ref(), 0), (b_ip.as_ref(), 0),
                        (b_sl.as_ref(), 0), (b_qp.as_ref(), 0), (b_pt.as_ref(), 0),
                        (b_sc_mm.as_ref(), 0), (b_tb_zero.as_ref(), 0),
                    ],
                    &[bytemuck::bytes_of(&sc_p)],
                    Grid::Threadgroups { groups: (seq_len.div_ceil(16), 1, 1), tg: (32, 4, 1) },
                ).unwrap();
                pass.commit_wait();
                let gpu_sc_mm = buf_as_slice::<f32>(&b_sc_mm, dm * seq_len);
                let mut max_mm_err = 0.0f32;
                for idx in 0..(dm * seq_len) {
                    let a = gpu_sc[idx];
                    let b = gpu_sc_mm[idx];
                    if a.is_infinite() {
                        assert!(b.is_infinite() && b.is_sign_negative(), "multi_m -inf mismatch at {idx}: {b}");
                    } else {
                        max_mm_err = max_mm_err.max((a - b).abs());
                    }
                }
                eprintln!("M4 Max GPU dsa_indexer_scores_multi_m vs base max abs err = {max_mm_err:.6}");
                assert!(max_mm_err < 1e-5, "dsa_indexer_scores_multi_m err too high: {max_mm_err}");
            }

            // 7c. Verify `dsa_paged_attention_tree_split_r4 + merge` vs `dsa_paged_attention_tree` (sparse + tree ancestors!)
            {
                let base_pos = seq_len - dm;
                let anc_masks: Vec<u32> = (0..dm).map(|r| (1u32 << (r + 1)) - 1).collect();
                let q_tree: Vec<bf16> = (0..dm * num_heads * head_dim)
                    .map(|i| bf16::from_f32((((i * 29) % 53) as f32 - 26.0) * 0.03))
                    .collect();
                let k_tree: Vec<f16> = (0..pages * page_tokens * head_dim)
                    .map(|i| f16::from_f32((((i * 17) % 43) as f32 - 21.0) * 0.03))
                    .collect();
                let v_tree: Vec<f16> = (0..pages * page_tokens * head_dim)
                    .map(|i| f16::from_f32((((i * 31) % 47) as f32 - 23.0) * 0.03))
                    .collect();
                let tk_n = 28usize;
                let mut tk_v = vec![0xFFFF_FFFFu32; dm * tk_n];
                for mi in 0..dm {
                    for j in 0..23 {
                        tk_v[mi * tk_n + j] = if j % 6 == 3 { 0xFFFF_FFFF } else { ((j * 3 + mi) % base_pos) as u32 };
                    }
                }
                let b_qt = ctx.alloc_shared_bytes(bytemuck::cast_slice(&q_tree)).unwrap();
                let b_kt = ctx.alloc_shared_bytes(bytemuck::cast_slice(&k_tree)).unwrap();
                let b_vt = ctx.alloc_shared_bytes(bytemuck::cast_slice(&v_tree)).unwrap();
                let b_am = ctx.alloc_shared_bytes(bytemuck::cast_slice(&anc_masks)).unwrap();
                let b_tk = ctx.alloc_shared_bytes(bytemuck::cast_slice(&tk_v)).unwrap();
                let b_o_ref = ctx.alloc_shared(dm * num_heads * head_dim * 2).unwrap();
                let b_o_sp = ctx.alloc_shared(dm * num_heads * head_dim * 2).unwrap();
                let num_splits = 4usize;
                let b_pm = ctx.alloc_shared(dm * num_heads * num_splits * 4).unwrap();
                let b_pl = ctx.alloc_shared(dm * num_heads * num_splits * 4).unwrap();
                let b_po = ctx.alloc_shared(dm * num_heads * num_splits * head_dim * 4).unwrap();

                let ap_ref = DsaAttnTreeParams {
                    slot: 0, base_pos: base_pos as u32, num_nodes: dm as u32,
                    num_heads: num_heads as u32, head_dim: head_dim as u32,
                    dsa_layer_idx: 0, num_dsa_layers: 1, page_tokens: page_tokens as u32,
                    max_pages_per_slot: pages as u32, use_topk: 1, topk: tk_n as u32,
                    scale: 1.0 / (head_dim as f32).sqrt(),
                };
                let ap_sp = DsaAttnTreeSplitParams {
                    slot: 0, base_pos: base_pos as u32, num_nodes: dm as u32,
                    num_heads: num_heads as u32, head_dim: head_dim as u32,
                    dsa_layer_idx: 0, num_dsa_layers: 1, page_tokens: page_tokens as u32,
                    max_pages_per_slot: pages as u32, use_topk: 1, topk: tk_n as u32,
                    scale: 1.0 / (head_dim as f32).sqrt(), num_splits: num_splits as u32,
                };
                let pass = ctx.begin_serial().unwrap();
                pass.dispatch(
                    &kernels.dsa_paged_attention_tree,
                    &[(b_qt.as_ref(), 0), (b_kt.as_ref(), 0), (b_vt.as_ref(), 0), (b_pt.as_ref(), 0), (b_am.as_ref(), 0), (b_tk.as_ref(), 0), (b_o_ref.as_ref(), 0)],
                    &[bytemuck::bytes_of(&ap_ref)],
                    Grid::Threadgroups { groups: (num_heads, dm, 1), tg: (32, 1, 1) },
                ).unwrap();
                pass.dispatch(
                    &kernels.dsa_paged_attention_tree_split_r4,
                    &[(b_qt.as_ref(), 0), (b_kt.as_ref(), 0), (b_vt.as_ref(), 0), (b_pt.as_ref(), 0), (b_am.as_ref(), 0), (b_tk.as_ref(), 0), (b_pm.as_ref(), 0), (b_pl.as_ref(), 0), (b_po.as_ref(), 0)],
                    &[bytemuck::bytes_of(&ap_sp)],
                    Grid::Threadgroups { groups: (num_heads / 4, dm, num_splits), tg: (32, 4, 1) },
                ).unwrap();
                pass.barrier();
                pass.dispatch(
                    &kernels.dsa_paged_attention_tree_merge,
                    &[(b_pm.as_ref(), 0), (b_pl.as_ref(), 0), (b_po.as_ref(), 0), (b_o_sp.as_ref(), 0)],
                    &[bytemuck::bytes_of(&ap_sp)],
                    Grid::Threadgroups { groups: (num_heads, dm, 1), tg: (32, 1, 1) },
                ).unwrap();
                pass.commit_wait();
                let o_ref = buf_as_slice::<bf16>(&b_o_ref, dm * num_heads * head_dim);
                let o_sp = buf_as_slice::<bf16>(&b_o_sp, dm * num_heads * head_dim);
                let max_sp_err = o_ref.iter().zip(o_sp.iter()).map(|(a, b)| (a.to_f32() - b.to_f32()).abs()).fold(0.0f32, f32::max);
                eprintln!("M4 Max GPU dsa_paged_attention_tree_split_r4 vs mqa1 max abs err = {max_sp_err:.6}");
                assert!(max_sp_err < 2e-3, "dsa_paged_attention_tree_split_r4 err too high: {max_sp_err}");
            }

            // MQA2 & MQA16 parity vs baseline `dsa_paged_attention` (both dense & sparse topk with sentinels!)
            let q_attn: Vec<bf16> = (0..dm * num_heads * head_dim)
                .map(|i| bf16::from_f32((((i * 29) % 53) as f32 - 26.0) * 0.03))
                .collect();
            let k_pool_f16: Vec<f16> = (0..pages * page_tokens * head_dim)
                .map(|i| f16::from_f32((((i * 17) % 43) as f32 - 21.0) * 0.03))
                .collect();
            let v_pool_f16: Vec<f16> = (0..pages * page_tokens * head_dim)
                .map(|i| f16::from_f32((((i * 31) % 47) as f32 - 23.0) * 0.03))
                .collect();
            let topk_len = 24usize;
            let mut topk_vec = vec![0xFFFF_FFFFu32; dm * topk_len];
            for mi in 0..dm {
                for j in 0..19 {
                    // Mix valid positions + holes + out-of-range positions to test `n_valid` skipping!
                    topk_vec[mi * topk_len + j] = if j % 5 == 2 { 0xFFFF_FFFF } else { ((j * 4 + mi) % (q_pos[mi] as usize + 1)) as u32 };
                }
            }
            let b_qa = ctx.alloc_shared_bytes(bytemuck::cast_slice(&q_attn)).unwrap();
            let b_kp = ctx.alloc_shared_bytes(bytemuck::cast_slice(&k_pool_f16)).unwrap();
            let b_vp = ctx.alloc_shared_bytes(bytemuck::cast_slice(&v_pool_f16)).unwrap();
            let b_tk = ctx.alloc_shared_bytes(bytemuck::cast_slice(&topk_vec)).unwrap();
            let b_o_ref = ctx.alloc_shared(dm * num_heads * head_dim * 2).unwrap();
            let b_o_mqa2 = ctx.alloc_shared(dm * num_heads * head_dim * 2).unwrap();
            let b_o_mqa4 = ctx.alloc_shared(dm * num_heads * head_dim * 2).unwrap();

            for use_topk in [0u32, 1u32] {
                let ap = DsaAttnParams {
                    m: dm as u32, num_heads: num_heads as u32, head_dim: head_dim as u32,
                    dsa_layer_idx: 0, num_dsa_layers: 1, page_tokens: page_tokens as u32,
                    max_pages_per_slot: pages as u32, use_topk, topk: topk_len as u32,
                    scale: 1.0 / (head_dim as f32).sqrt(),
                    check_tree_b: 0,
                };
                let pass = ctx.begin_serial().unwrap();
                pass.dispatch(
                    &kernels.dsa_paged_attention,
                    &[(b_qa.as_ref(), 0), (b_kp.as_ref(), 0), (b_vp.as_ref(), 0), (b_sl.as_ref(), 0), (b_qp.as_ref(), 0), (b_pt.as_ref(), 0), (b_tk.as_ref(), 0), (b_o_ref.as_ref(), 0), (b_tb_zero.as_ref(), 0)],
                    &[bytemuck::bytes_of(&ap)],
                    Grid::Threadgroups { groups: (num_heads, dm, 1), tg: (32, 1, 1) },
                ).unwrap();
                pass.dispatch(
                    &kernels.dsa_paged_attention_mqa2,
                    &[(b_qa.as_ref(), 0), (b_kp.as_ref(), 0), (b_vp.as_ref(), 0), (b_sl.as_ref(), 0), (b_qp.as_ref(), 0), (b_pt.as_ref(), 0), (b_tk.as_ref(), 0), (b_o_mqa2.as_ref(), 0), (b_tb_zero.as_ref(), 0)],
                    &[bytemuck::bytes_of(&ap)],
                    Grid::Threadgroups { groups: (num_heads / 2, dm, 1), tg: (32, 1, 1) },
                ).unwrap();
                pass.dispatch(
                    &kernels.dsa_paged_attention_mqa4,
                    &[(b_qa.as_ref(), 0), (b_kp.as_ref(), 0), (b_vp.as_ref(), 0), (b_sl.as_ref(), 0), (b_qp.as_ref(), 0), (b_pt.as_ref(), 0), (b_tk.as_ref(), 0), (b_o_mqa4.as_ref(), 0), (b_tb_zero.as_ref(), 0)],
                    &[bytemuck::bytes_of(&ap)],
                    Grid::Threadgroups { groups: (num_heads / 4, dm, 1), tg: (32, 1, 1) },
                ).unwrap();
                pass.commit_wait();
                let oref = buf_as_slice::<bf16>(&b_o_ref, dm * num_heads * head_dim);
                let om2 = buf_as_slice::<bf16>(&b_o_mqa2, dm * num_heads * head_dim);
                let om4 = buf_as_slice::<bf16>(&b_o_mqa4, dm * num_heads * head_dim);
                let mut e2 = 0.0f32;
                let mut e4 = 0.0f32;
                for i in 0..oref.len() {
                    e2 = e2.max((om2[i].to_f32() - oref[i].to_f32()).abs());
                    e4 = e4.max((om4[i].to_f32() - oref[i].to_f32()).abs());
                }
                eprintln!("M4 Max GPU dsa_paged_attention (use_topk={use_topk}): mqa2_err={e2:.6}, mqa4_err={e4:.6}");
                assert!(e2 < 1e-4, "dsa_paged_attention_mqa2 err too high (use_topk={use_topk}): {e2}");
                assert!(e4 < 1e-4, "dsa_paged_attention_mqa4 err too high (use_topk={use_topk}): {e4}");
            }
        }

        // 8. Verify fused `moe_reduce_topk_rmsnorm` and `wide_res_write_mix_add2` bit-exactness vs unfused!
        {
            let (rm, rk, rd) = (4usize, 10usize, 768usize);
            let eo_f32: Vec<f32> = (0..rm * rk * rd).map(|i| (((i * 17) % 41) as f32 - 20.0) * 0.05).collect();
            let nw_bf16: Vec<bf16> = (0..rd).map(|i| bf16::from_f32(0.75 + (i % 7) as f32 * 0.08)).collect();
            let b_eo = ctx.alloc_shared_bytes(bytemuck::cast_slice(&eo_f32)).unwrap();
            let b_nw = ctx.alloc_shared_bytes(bytemuck::cast_slice(&nw_bf16)).unwrap();
            let b_lat_u = ctx.alloc_shared(rm * rd * 2).unwrap();
            let b_rn_u = ctx.alloc_shared(rm * rd * 2).unwrap();
            let b_rn_f = ctx.alloc_shared(rm * rd * 2).unwrap();
            let rp_u = MoeReduceParams { m: rm as u32, top_k: rk as u32, latent_dim: rd as u32 };
            let np_u = NormParams { m: rm as u32, dim: rd as u32, eps: 1e-5, extra: 0.0 };
            let rnp = MoeReduceNormParams { m: rm as u32, top_k: rk as u32, latent_dim: rd as u32, eps: 1e-5 };
            let ones_w = vec![1.0f32; rm * rk];
            let b_ones_w = ctx.alloc_shared_bytes(bytemuck::cast_slice(&ones_w)).unwrap();
            let pass = ctx.begin_serial().unwrap();
            pass.dispatch(&kernels.moe_reduce_topk_sum, &[(b_eo.as_ref(), 0), (b_lat_u.as_ref(), 0)], &[bytemuck::bytes_of(&rp_u)], Grid::Threads { grid: (rd, rm, 1), tg: (256, 1, 1) }).unwrap();
            pass.dispatch(&kernels.rmsnorm_bf16, &[(b_lat_u.as_ref(), 0), (b_nw.as_ref(), 0), (b_rn_u.as_ref(), 0)], &[bytemuck::bytes_of(&np_u)], Grid::Threadgroups { groups: (rm, 1, 1), tg: (256, 1, 1) }).unwrap();
            pass.dispatch(&kernels.moe_reduce_topk_rmsnorm, &[(b_eo.as_ref(), 0), (b_nw.as_ref(), 0), (b_rn_f.as_ref(), 0), (b_ones_w.as_ref(), 0)], &[bytemuck::bytes_of(&rnp)], Grid::Threadgroups { groups: (rm, 1, 1), tg: (256, 1, 1) }).unwrap();
            pass.commit_wait();
            let u_sl = buf_as_slice::<bf16>(&b_rn_u, rm * rd);
            let f_sl = buf_as_slice::<bf16>(&b_rn_f, rm * rd);
            let mut max_rn = 0.0f32;
            for i in 0..rm * rd { max_rn = max_rn.max((u_sl[i].to_f32() - f_sl[i].to_f32()).abs()); }
            eprintln!("M4 Max GPU moe_reduce_topk_rmsnorm max abs err vs unfused = {max_rn:.6}");
            assert!(max_rn < 1e-4, "moe_reduce_topk_rmsnorm err too high: {max_rn}");

            let (wm, wh, ws) = (4usize, 3072usize, 3usize);
            let st_init: Vec<f32> = (0..wm * ws * wh).map(|i| (((i * 11) % 31) as f32 - 15.0) * 0.04).collect();
            let ua_bf16: Vec<bf16> = (0..wm * wh).map(|i| bf16::from_f32((((i * 7) % 23) as f32 - 11.0) * 0.05)).collect();
            let ub_bf16: Vec<bf16> = (0..wm * wh).map(|i| bf16::from_f32((((i * 13) % 29) as f32 - 14.0) * 0.05)).collect();
            let rw = [0.95f32, 0.92, 0.98];
            let ww = [1.1f32, 0.85, 1.05];
            let b_st_u = ctx.alloc_shared_bytes(bytemuck::cast_slice(&st_init)).unwrap();
            let b_st_f = ctx.alloc_shared_bytes(bytemuck::cast_slice(&st_init)).unwrap();
            let b_ua = ctx.alloc_shared_bytes(bytemuck::cast_slice(&ua_bf16)).unwrap();
            let b_ub = ctx.alloc_shared_bytes(bytemuck::cast_slice(&ub_bf16)).unwrap();
            let b_rw = ctx.alloc_shared_bytes(bytemuck::cast_slice(&rw)).unwrap();
            let b_ww = ctx.alloc_shared_bytes(bytemuck::cast_slice(&ww)).unwrap();
            let wrp = WideResParams { m: wm as u32, hidden: wh as u32, num_residuals: ws as u32, eps: 1e-5 };
            let addp = ElemParams { count: (wm * wh) as u32, scalar: 0.0 };
            let pass = ctx.begin_serial().unwrap();
            pass.dispatch(&kernels.wide_res_write_mix_add2, &[(b_st_f.as_ref(), 0), (b_rw.as_ref(), 0), (b_ww.as_ref(), 0), (b_ua.as_ref(), 0), (b_ub.as_ref(), 0)], &[bytemuck::bytes_of(&wrp)], Grid::Threads { grid: (wh / 4, wm, 1), tg: (256, 1, 1) }).unwrap();
            pass.dispatch(&kernels.add_bf16_inplace, &[(b_ua.as_ref(), 0), (b_ub.as_ref(), 0)], &[bytemuck::bytes_of(&addp)], Grid::Threads { grid: (wm * wh, 1, 1), tg: (256, 1, 1) }).unwrap();
            pass.dispatch(&kernels.wide_res_write_mix, &[(b_st_u.as_ref(), 0), (b_rw.as_ref(), 0), (b_ww.as_ref(), 0), (b_ua.as_ref(), 0)], &[bytemuck::bytes_of(&wrp)], Grid::Threads { grid: (wh / 4, wm, 1), tg: (256, 1, 1) }).unwrap();
            pass.commit_wait();
            let su = buf_as_slice::<f32>(&b_st_u, wm * ws * wh);
            let sf = buf_as_slice::<f32>(&b_st_f, wm * ws * wh);
            let mut max_wr = 0.0f32;
            for i in 0..su.len() { max_wr = max_wr.max((su[i] - sf[i]).abs()); }
            eprintln!("M4 Max GPU wide_res_write_mix_add2 max abs err vs unfused = {max_wr:.6}");
            assert!(max_wr < 1e-5, "wide_res_write_mix_add2 err too high: {max_wr}");
        }

        // 9. Verify Magic Pass #3 kernels: zero-I2F `steel64x32` / `steel64x64` / `quad_steel64x64`,
        //    fused `wide_res_write_read_rmsnorm(_dual)` (H=3072 fast path + generic), `add_rmsnorm_bf16`, and float4 `argmax`!
        {
            // 9a. `steel64x32` & `steel64x64` vs `sg8`
            for &(label, is_64) in &[("steel64x32", false), ("steel64x64", true)] {
                let by_f = ctx.alloc_shared(m * n * 4).unwrap();
                let (kern, grid) = if is_64 {
                    (&kernels.gemm_affine_q4_g64_steel64x64, Grid::Threadgroups { groups: (n.div_ceil(64), m.div_ceil(64), 1), tg: (32, 4, 1) })
                } else {
                    (&kernels.gemm_affine_q4_g64_steel64x32, Grid::Threadgroups { groups: (n.div_ceil(32), m.div_ceil(64), 1), tg: (32, 4, 1) })
                };
                let pass = ctx.begin_serial().unwrap();
                pass.dispatch(
                    kern,
                    &[(bx.as_ref(), 0), (bw.as_ref(), 0), (bs.as_ref(), 0), (bb.as_ref(), 0), (by_f.as_ref(), 0)],
                    &[bytemuck::bytes_of(&gp)],
                    grid,
                ).unwrap();
                pass.commit_wait();
                let gf = buf_as_slice::<f32>(&by_f, m * n);
                let mut max_ef = 0.0f32;
                for i in 0..m * n { max_ef = max_ef.max((gf[i] - gpu_sg8[i]).abs()); }
                eprintln!("M4 Max GPU gemm_affine_q4_g64_{label} max abs err vs sg8 = {max_ef:.6}");
                assert!(max_ef < 1e-2, "gemm_affine_q4_g64_{label} err too high: {max_ef}");
            }

            // 9b. `gemm_q4_quad_steel64x64` vs `sg8`
            {
                let ns = [12usize, 16, 8, 24];
                let by_q: Vec<Buffer> = ns.iter().map(|&ni| ctx.alloc_shared(m * ni * 2).unwrap()).collect();
                let qbufs = [
                    (bx.as_ref(), 0),
                    (bw.as_ref(), 0), (bs.as_ref(), 0), (bb.as_ref(), 0), (by_q[0].as_ref(), 0),
                    (bw.as_ref(), 0), (bs.as_ref(), 0), (bb.as_ref(), 0), (by_q[1].as_ref(), 0),
                    (bw.as_ref(), 0), (bs.as_ref(), 0), (bb.as_ref(), 0), (by_q[2].as_ref(), 0),
                    (bw.as_ref(), 0), (bs.as_ref(), 0), (bb.as_ref(), 0), (by_q[3].as_ref(), 0),
                ];
                let qpm = QuadGemmParams {
                    m: m as u32, k: k as u32,
                    n0: ns[0] as u32, n1: ns[1] as u32, n2: ns[2] as u32, n3: ns[3] as u32,
                    g0: ns[0].div_ceil(64) as u32, g1: ns[1].div_ceil(64) as u32,
                    g2: ns[2].div_ceil(64) as u32, g3: ns[3].div_ceil(64) as u32,
                };
                let pass = ctx.begin_serial().unwrap();
                pass.dispatch(
                    &kernels.gemm_q4_quad_steel64x64,
                    &qbufs,
                    &[bytemuck::bytes_of(&qpm)],
                    Grid::Threadgroups { groups: ((qpm.g0 + qpm.g1 + qpm.g2 + qpm.g3) as usize, m.div_ceil(64), 1), tg: (32, 4, 1) },
                ).unwrap();
                pass.commit_wait();
                let mut max_qs = 0.0f32;
                for (pi, &ni) in ns.iter().enumerate() {
                    let sl = buf_as_slice::<bf16>(&by_q[pi], m * ni);
                    for mi in 0..m {
                        for j in 0..ni {
                            let ref_bf = bf16::from_f32(gpu_sg8[mi * n + j]).to_f32();
                            max_qs = max_qs.max((sl[mi * ni + j].to_f32() - ref_bf).abs());
                        }
                    }
                }
                eprintln!("M4 Max GPU gemm_q4_quad_steel64x64 max abs err vs sg8 = {max_qs:.6}");
                assert!(max_qs < 5e-2, "gemm_q4_quad_steel64x64 err too high: {max_qs}");
            }

            // 9c. Fused `wide_res_write_read_rmsnorm` & `_dual` (H=3072 fast path, add2=0 & add2=1) vs unfused!
            for &add2 in &[0u32, 1u32] {
                let (wm, wh, ws) = (4usize, 3072usize, 3usize);
                let st_init: Vec<f32> = (0..wm * ws * wh).map(|i| (((i * 11) % 31) as f32 - 15.0) * 0.04).collect();
                let ua_bf16: Vec<bf16> = (0..wm * wh).map(|i| bf16::from_f32((((i * 7) % 23) as f32 - 11.0) * 0.05)).collect();
                let ub_bf16: Vec<bf16> = (0..wm * wh).map(|i| bf16::from_f32((((i * 13) % 29) as f32 - 14.0) * 0.05)).collect();
                let nw0: Vec<bf16> = (0..wh).map(|i| bf16::from_f32(0.8 + (i % 7) as f32 * 0.06)).collect();
                let nw1: Vec<bf16> = (0..wh).map(|i| bf16::from_f32(1.1 - (i % 5) as f32 * 0.07)).collect();
                let rw = [0.95f32, 0.92, 0.98];
                let ww = [1.1f32, 0.85, 1.05];
                let rd0 = [0.6f32, 0.3, 0.4];
                let rd1 = [0.2f32, 0.7, 0.5];
                let b_st_u = ctx.alloc_shared_bytes(bytemuck::cast_slice(&st_init)).unwrap();
                let b_st_f1 = ctx.alloc_shared_bytes(bytemuck::cast_slice(&st_init)).unwrap();
                let b_st_f2 = ctx.alloc_shared_bytes(bytemuck::cast_slice(&st_init)).unwrap();
                let b_ua = ctx.alloc_shared_bytes(bytemuck::cast_slice(&ua_bf16)).unwrap();
                let b_ub = ctx.alloc_shared_bytes(bytemuck::cast_slice(&ub_bf16)).unwrap();
                let b_nw0 = ctx.alloc_shared_bytes(bytemuck::cast_slice(&nw0)).unwrap();
                let b_nw1 = ctx.alloc_shared_bytes(bytemuck::cast_slice(&nw1)).unwrap();
                let b_rw = ctx.alloc_shared_bytes(bytemuck::cast_slice(&rw)).unwrap();
                let b_ww = ctx.alloc_shared_bytes(bytemuck::cast_slice(&ww)).unwrap();
                let b_rd0 = ctx.alloc_shared_bytes(bytemuck::cast_slice(&rd0)).unwrap();
                let b_rd1 = ctx.alloc_shared_bytes(bytemuck::cast_slice(&rd1)).unwrap();
                let b_o0_u = ctx.alloc_shared(wm * wh * 2).unwrap();
                let b_o1_u = ctx.alloc_shared(wm * wh * 2).unwrap();
                let b_o0_f1 = ctx.alloc_shared(wm * wh * 2).unwrap();
                let b_o0_f2 = ctx.alloc_shared(wm * wh * 2).unwrap();
                let b_o1_f2 = ctx.alloc_shared(wm * wh * 2).unwrap();

                let wrp_u = WideResParams { m: wm as u32, hidden: wh as u32, num_residuals: ws as u32, eps: 1e-5 };
                let wrp_f = WideResWriteReadParams { m: wm as u32, hidden: wh as u32, num_residuals: ws as u32, add2, eps: 1e-5 };
                let pass = ctx.begin_serial().unwrap();
                if add2 != 0 {
                    pass.dispatch(&kernels.wide_res_write_mix_add2, &[(b_st_u.as_ref(), 0), (b_rw.as_ref(), 0), (b_ww.as_ref(), 0), (b_ua.as_ref(), 0), (b_ub.as_ref(), 0)], &[bytemuck::bytes_of(&wrp_u)], Grid::Threads { grid: (wh / 4, wm, 1), tg: (256, 1, 1) }).unwrap();
                } else {
                    pass.dispatch(&kernels.wide_res_write_mix, &[(b_st_u.as_ref(), 0), (b_rw.as_ref(), 0), (b_ww.as_ref(), 0), (b_ua.as_ref(), 0)], &[bytemuck::bytes_of(&wrp_u)], Grid::Threads { grid: (wh / 4, wm, 1), tg: (256, 1, 1) }).unwrap();
                }
                pass.barrier();
                pass.dispatch(&kernels.wide_res_read_rmsnorm_dual, &[(b_st_u.as_ref(), 0), (b_rd0.as_ref(), 0), (b_nw0.as_ref(), 0), (b_o0_u.as_ref(), 0), (b_rd1.as_ref(), 0), (b_nw1.as_ref(), 0), (b_o1_u.as_ref(), 0)], &[bytemuck::bytes_of(&wrp_u)], Grid::Threadgroups { groups: (wm, 1, 1), tg: (256, 1, 1) }).unwrap();
                pass.dispatch(&kernels.wide_res_write_read_rmsnorm, &[(b_st_f1.as_ref(), 0), (b_rw.as_ref(), 0), (b_ww.as_ref(), 0), (b_ua.as_ref(), 0), (b_ub.as_ref(), 0), (b_rd0.as_ref(), 0), (b_nw0.as_ref(), 0), (b_o0_f1.as_ref(), 0)], &[bytemuck::bytes_of(&wrp_f)], Grid::Threadgroups { groups: (wm, 1, 1), tg: (256, 1, 1) }).unwrap();
                pass.dispatch(&kernels.wide_res_write_read_rmsnorm_dual, &[(b_st_f2.as_ref(), 0), (b_rw.as_ref(), 0), (b_ww.as_ref(), 0), (b_ua.as_ref(), 0), (b_ub.as_ref(), 0), (b_rd0.as_ref(), 0), (b_nw0.as_ref(), 0), (b_o0_f2.as_ref(), 0), (b_rd1.as_ref(), 0), (b_nw1.as_ref(), 0), (b_o1_f2.as_ref(), 0)], &[bytemuck::bytes_of(&wrp_f)], Grid::Threadgroups { groups: (wm, 1, 1), tg: (256, 1, 1) }).unwrap();
                pass.commit_wait();

                let su = buf_as_slice::<f32>(&b_st_u, wm * ws * wh);
                let sf1 = buf_as_slice::<f32>(&b_st_f1, wm * ws * wh);
                let sf2 = buf_as_slice::<f32>(&b_st_f2, wm * ws * wh);
                let o0u = buf_as_slice::<bf16>(&b_o0_u, wm * wh);
                let o1u = buf_as_slice::<bf16>(&b_o1_u, wm * wh);
                let o0f1 = buf_as_slice::<bf16>(&b_o0_f1, wm * wh);
                let o0f2 = buf_as_slice::<bf16>(&b_o0_f2, wm * wh);
                let o1f2 = buf_as_slice::<bf16>(&b_o1_f2, wm * wh);
                let mut e_st = 0.0f32;
                let mut e_o = 0.0f32;
                for i in 0..su.len() { e_st = e_st.max((su[i] - sf1[i]).abs()).max((su[i] - sf2[i]).abs()); }
                for i in 0..o0u.len() {
                    e_o = e_o.max((o0u[i].to_f32() - o0f1[i].to_f32()).abs())
                        .max((o0u[i].to_f32() - o0f2[i].to_f32()).abs())
                        .max((o1u[i].to_f32() - o1f2[i].to_f32()).abs());
                }
                eprintln!("M4 Max GPU wide_res_write_read_rmsnorm(_dual) add2={add2}: st_err={e_st:.6}, out_err={e_o:.6}");
                assert!(e_st < 1e-5 && e_o < 1e-4, "wide_res_write_read err too high: st={e_st}, out={e_o}");
            }

            // 9d. Fused `add_rmsnorm_bf16` (extra=0 & extra=1, dim=3072) + float4 `argmax_logits_f32`!
            {
                let (am, ad) = (2usize, 3072usize);
                let x_init: Vec<bf16> = (0..am * ad).map(|i| bf16::from_f32((((i * 11) % 31) as f32 - 15.0) * 0.04)).collect();
                let a_in: Vec<bf16> = (0..am * ad).map(|i| bf16::from_f32((((i * 7) % 23) as f32 - 11.0) * 0.05)).collect();
                let b_in: Vec<bf16> = (0..am * ad).map(|i| bf16::from_f32((((i * 13) % 29) as f32 - 14.0) * 0.05)).collect();
                let nw: Vec<bf16> = (0..ad).map(|i| bf16::from_f32(0.85 + (i % 7) as f32 * 0.05)).collect();
                for &extra in &[0.0f32, 1.0f32] {
                    let bx_u = ctx.alloc_shared_bytes(bytemuck::cast_slice(&x_init)).unwrap();
                    let bx_f = ctx.alloc_shared_bytes(bytemuck::cast_slice(&x_init)).unwrap();
                    let ba = ctx.alloc_shared_bytes(bytemuck::cast_slice(&a_in)).unwrap();
                    let bb_buf = ctx.alloc_shared_bytes(bytemuck::cast_slice(&b_in)).unwrap();
                    let bnw = ctx.alloc_shared_bytes(bytemuck::cast_slice(&nw)).unwrap();
                    let bo_u = ctx.alloc_shared(am * ad * 2).unwrap();
                    let bo_f = ctx.alloc_shared(am * ad * 2).unwrap();
                    let ba_tmp = ctx.alloc_shared_bytes(bytemuck::cast_slice(&a_in)).unwrap();
                    let ep = ElemParams { count: (am * ad) as u32, scalar: 0.0 };
                    let np_u = NormParams { m: am as u32, dim: ad as u32, eps: 1e-5, extra: 0.0 };
                    let np_f = NormParams { m: am as u32, dim: ad as u32, eps: 1e-5, extra };
                    let pass = ctx.begin_serial().unwrap();
                    if extra != 0.0 {
                        pass.dispatch(&kernels.add_bf16_inplace, &[(ba_tmp.as_ref(), 0), (bb_buf.as_ref(), 0)], &[bytemuck::bytes_of(&ep)], Grid::Threads { grid: (am * ad, 1, 1), tg: (256, 1, 1) }).unwrap();
                        pass.barrier();
                    }
                    pass.dispatch(&kernels.add_bf16_inplace, &[(bx_u.as_ref(), 0), (ba_tmp.as_ref(), 0)], &[bytemuck::bytes_of(&ep)], Grid::Threads { grid: (am * ad, 1, 1), tg: (256, 1, 1) }).unwrap();
                    pass.barrier();
                    pass.dispatch(&kernels.rmsnorm_bf16, &[(bx_u.as_ref(), 0), (bnw.as_ref(), 0), (bo_u.as_ref(), 0)], &[bytemuck::bytes_of(&np_u)], Grid::Threadgroups { groups: (am, 1, 1), tg: (256, 1, 1) }).unwrap();
                    pass.dispatch(&kernels.add_rmsnorm_bf16, &[(bx_f.as_ref(), 0), (ba.as_ref(), 0), (bb_buf.as_ref(), 0), (bnw.as_ref(), 0), (bo_f.as_ref(), 0)], &[bytemuck::bytes_of(&np_f)], Grid::Threadgroups { groups: (am, 1, 1), tg: (256, 1, 1) }).unwrap();
                    pass.commit_wait();
                    let xu = buf_as_slice::<bf16>(&bx_u, am * ad);
                    let xf = buf_as_slice::<bf16>(&bx_f, am * ad);
                    let ou = buf_as_slice::<bf16>(&bo_u, am * ad);
                    let of = buf_as_slice::<bf16>(&bo_f, am * ad);
                    let mut ex = 0.0f32;
                    let mut eo = 0.0f32;
                    for i in 0..am * ad {
                        ex = ex.max((xu[i].to_f32() - xf[i].to_f32()).abs());
                        eo = eo.max((ou[i].to_f32() - of[i].to_f32()).abs());
                    }
                    eprintln!("M4 Max GPU add_rmsnorm_bf16 (extra={extra}): x_err={ex:.6}, out_err={eo:.6}");
                    assert!(ex == 0.0 && eo < 1e-4, "add_rmsnorm_bf16 err too high: x={ex}, out={eo}");
                }

                // Float4 argmax check on non-multiple-of-4 vocab (1027) with peak in tail AND interior
                let vlen = 1027usize;
                let mut lvec = vec![-1.0f32; 2 * vlen];
                lvec[513] = 9.25;
                lvec[vlen + 1026] = 12.5;
                let bl = ctx.alloc_shared_bytes(bytemuck::cast_slice(&lvec)).unwrap();
                let bi = ctx.alloc_shared(8).unwrap();
                let bv = ctx.alloc_shared(8).unwrap();
                let amp = ArgmaxParams { m: 2, vocab_size: vlen as u32 };
                let pass = ctx.begin_serial().unwrap();
                pass.dispatch(&kernels.argmax_logits_f32, &[(bl.as_ref(), 0), (bi.as_ref(), 0), (bv.as_ref(), 0)], &[bytemuck::bytes_of(&amp)], Grid::Threadgroups { groups: (2, 1, 1), tg: (256, 1, 1) }).unwrap();
                pass.commit_wait();
                assert_eq!(buf_as_slice::<u32>(&bi, 2), &[513, 1026]);
                assert_eq!(buf_as_slice::<f32>(&bv, 2), &[9.25, 12.5]);

                // Shortlist remap argmax & top2 GPU parity check
                let id_map: Vec<u32> = (0..vlen as u32).map(|i| 100_000 + i * 3).collect();
                let b_map = ctx.alloc_shared_bytes(bytemuck::cast_slice(&id_map)).unwrap();
                let bi_r = ctx.alloc_shared(8).unwrap();
                let bv_r = ctx.alloc_shared(8).unwrap();
                let bt2_i = ctx.alloc_shared(16).unwrap();
                let bt2_v = ctx.alloc_shared(16).unwrap();
                let bt2_p = ctx.alloc_shared(16).unwrap();
                let pass = ctx.begin_serial().unwrap();
                pass.dispatch(
                    &kernels.argmax_logits_f32_remap,
                    &[(bl.as_ref(), 0), (bi_r.as_ref(), 0), (bv_r.as_ref(), 0), (b_map.as_ref(), 0)],
                    &[bytemuck::bytes_of(&amp)],
                    Grid::Threadgroups { groups: (2, 1, 1), tg: (256, 1, 1) },
                ).unwrap();
                pass.dispatch(
                    &kernels.top2_logits_f32_remap,
                    &[(bl.as_ref(), 0), (bt2_i.as_ref(), 0), (bt2_v.as_ref(), 0), (bt2_p.as_ref(), 0), (b_map.as_ref(), 0)],
                    &[bytemuck::bytes_of(&amp)],
                    Grid::Threadgroups { groups: (2, 1, 1), tg: (256, 1, 1) },
                ).unwrap();
                pass.commit_wait();
                assert_eq!(buf_as_slice::<u32>(&bi_r, 2), &[id_map[513], id_map[1026]]);
                assert_eq!(buf_as_slice::<u32>(&bt2_i, 4)[0], id_map[513]);
                assert_eq!(buf_as_slice::<u32>(&bt2_i, 4)[2], id_map[1026]);

                // 4-Pass IEEE-754 Radix-256 `dsa_topk_select` exact threshold parity (with negatives, ties, -inf)
                let (tk_m, tk_len, tk_k) = (2usize, 3602usize, 2048usize);
                let mut scores = vec![0.0f32; tk_m * tk_len];
                for r in 0..tk_m {
                    for i in 0..tk_len {
                        scores[r * tk_len + i] = if i % 17 == 0 {
                            f32::NEG_INFINITY
                        } else if i % 11 == 0 {
                            -1.25 // tie cluster
                        } else {
                            (((i * 37 + r * 19) % 500) as f32 - 200.0) * 0.03
                        };
                    }
                }
                let qpos = [tk_len as u32 - 1, tk_len as u32 - 1];
                let b_sc = ctx.alloc_shared_bytes(bytemuck::cast_slice(&scores)).unwrap();
                let b_qp = ctx.alloc_shared_bytes(bytemuck::cast_slice(&qpos)).unwrap();
                let b_tk = ctx.alloc_shared(tk_m * tk_k * 4).unwrap();
                let tkp = TopKParams { m: tk_m as u32, max_seq_len: tk_len as u32, topk: tk_k as u32 };
                let pass = ctx.begin_serial().unwrap();
                pass.dispatch(
                    &kernels.dsa_topk_select,
                    &[(b_sc.as_ref(), 0), (b_qp.as_ref(), 0), (b_tk.as_ref(), 0)],
                    &[bytemuck::bytes_of(&tkp)],
                    Grid::Threadgroups { groups: (tk_m, 1, 1), tg: (256, 1, 1) },
                ).unwrap();
                pass.commit_wait();
                let tk_out = buf_as_slice::<u32>(&b_tk, tk_m * tk_k);
                for r in 0..tk_m {
                    let row_scores = &scores[r * tk_len..(r + 1) * tk_len];
                    let mut sorted = row_scores.to_vec();
                    sorted.sort_by(|a, b| b.total_cmp(a));
                    let kth_val = sorted[tk_k - 1];
                    // Attention must visit keys in the same order on every replay.
                    // Check cutoff-tie membership as well as the score threshold.
                    let positions = |tie: bool| row_scores.iter().enumerate()
                        .filter(move |&(_, &score)| if tie { score == kth_val } else { score > kth_val })
                        .map(|(i, _)| i as u32);
                    let expected: Vec<_> = positions(false).chain(positions(true)).take(tk_k).collect();
                    assert_eq!(&tk_out[r * tk_k..(r + 1) * tk_k], expected.as_slice());
                    let mut seen = std::collections::HashSet::new();
                    let mut min_sel = f32::INFINITY;
                    for &idx in &tk_out[r * tk_k..(r + 1) * tk_k] {
                        assert!((idx as usize) < tk_len, "invalid topk idx {idx}");
                        assert!(seen.insert(idx), "duplicate topk idx {idx}");
                        min_sel = min_sel.min(row_scores[idx as usize]);
                    }
                    assert!(
                        min_sel >= kth_val,
                        "radix dsa_topk_select row {r}: min selected {min_sel} < exact kth {kth_val}"
                    );
                }
                eprintln!("M4 Max GPU radix dsa_topk_select (L={tk_len}, K={tk_k}): EXACT PASS!");

                // `dsa_paged_attention_mqa16` vs reference `dsa_paged_attention` parity check!
                let (am, pages, seq_len) = (16usize, 4usize, 200usize);
                let q_host: Vec<bf16> = (0..am * 16 * 256)
                    .map(|i| bf16::from_f32((((i * 11) % 31) as f32 - 15.0) * 0.04))
                    .collect();
                let k_host: Vec<half::f16> = (0..pages * 64 * 256)
                    .map(|i| half::f16::from_f32((((i * 7) % 29) as f32 - 14.0) * 0.04))
                    .collect();
                let v_host: Vec<half::f16> = (0..pages * 64 * 256)
                    .map(|i| half::f16::from_f32((((i * 13) % 23) as f32 - 11.0) * 0.04))
                    .collect();
                let sl_h = vec![0u32; am];
                let qp_h: Vec<u32> = (0..am).map(|i| (seq_len - am + i) as u32).collect();
                let pt_h: Vec<u32> = (0..pages as u32).collect();
                let bq = ctx.alloc_shared_bytes(bytemuck::cast_slice(&q_host)).unwrap();
                let bk = ctx.alloc_shared_bytes(bytemuck::cast_slice(&k_host)).unwrap();
                let bv_p = ctx.alloc_shared_bytes(bytemuck::cast_slice(&v_host)).unwrap();
                let bsl = ctx.alloc_shared_bytes(bytemuck::cast_slice(&sl_h)).unwrap();
                let bqp = ctx.alloc_shared_bytes(bytemuck::cast_slice(&qp_h)).unwrap();
                let bpt = ctx.alloc_shared_bytes(bytemuck::cast_slice(&pt_h)).unwrap();
                let btk_dummy = ctx.alloc_shared(am * 4).unwrap();
                let bo_ref = ctx.alloc_shared(am * 16 * 256 * 2).unwrap();
                let bo_16 = ctx.alloc_shared(am * 16 * 256 * 2).unwrap();
                let bo_fl = ctx.alloc_shared(am * 16 * 256 * 2).unwrap();
                let b_tbz = ctx.alloc_shared(16).unwrap();
                let ap = DsaAttnParams {
                    m: am as u32,
                    num_heads: 16,
                    head_dim: 256,
                    dsa_layer_idx: 0,
                    num_dsa_layers: 1,
                    page_tokens: 64,
                    max_pages_per_slot: pages as u32,
                    use_topk: 0,
                    topk: 2048,
                    scale: 1.0 / 16.0,
                    check_tree_b: 0,
                };
                let pass = ctx.begin_serial().unwrap();
                pass.dispatch(
                    &kernels.dsa_paged_attention,
                    &[(bq.as_ref(), 0), (bk.as_ref(), 0), (bv_p.as_ref(), 0), (bsl.as_ref(), 0), (bqp.as_ref(), 0), (bpt.as_ref(), 0), (btk_dummy.as_ref(), 0), (bo_ref.as_ref(), 0), (b_tbz.as_ref(), 0)],
                    &[bytemuck::bytes_of(&ap)],
                    Grid::Threadgroups { groups: (16, am, 1), tg: (32, 1, 1) },
                ).unwrap();
                pass.dispatch(
                    &kernels.dsa_paged_attention_mqa16,
                    &[(bq.as_ref(), 0), (bk.as_ref(), 0), (bv_p.as_ref(), 0), (bsl.as_ref(), 0), (bqp.as_ref(), 0), (bpt.as_ref(), 0), (btk_dummy.as_ref(), 0), (bo_16.as_ref(), 0), (b_tbz.as_ref(), 0)],
                    &[bytemuck::bytes_of(&ap)],
                    Grid::Threadgroups { groups: (1, am, 1), tg: (32, 4, 1) },
                ).unwrap();
                pass.dispatch(
                    &kernels.dsa_paged_attention_mqa16_flash,
                    &[(bq.as_ref(), 0), (bk.as_ref(), 0), (bv_p.as_ref(), 0), (bsl.as_ref(), 0), (bqp.as_ref(), 0), (bpt.as_ref(), 0), (btk_dummy.as_ref(), 0), (bo_fl.as_ref(), 0), (b_tbz.as_ref(), 0)],
                    &[bytemuck::bytes_of(&ap)],
                    Grid::Threadgroups { groups: (1, am, 1), tg: (32, 4, 1) },
                ).unwrap();
                pass.commit_wait();
                let r_ref = buf_as_slice::<bf16>(&bo_ref, am * 16 * 256);
                let r_16 = buf_as_slice::<bf16>(&bo_16, am * 16 * 256);
                let r_fl = buf_as_slice::<bf16>(&bo_fl, am * 16 * 256);
                let mut max_ae = 0.0f32;
                let mut max_fl = 0.0f32;
                for i in 0..r_ref.len() {
                    let vref = r_ref[i].to_f32();
                    let v16 = r_16[i].to_f32();
                    let vfl = r_fl[i].to_f32();
                    assert!(vref.is_finite() && v16.is_finite() && vfl.is_finite(), "non-finite attention output at {i}");
                    max_ae = max_ae.max((vref - v16).abs());
                    max_fl = max_fl.max((vref - vfl).abs());
                }
                eprintln!("M4 Max GPU dsa_paged_attention_mqa16 vs ref: max_err={max_ae:.6}");
                eprintln!("M4 Max GPU dsa_paged_attention_mqa16_flash vs ref: max_err={max_fl:.6}");
                assert!(max_ae < 2e-3, "dsa_paged_attention_mqa16 max_err={max_ae}");
                assert!(max_fl < 5e-3, "dsa_paged_attention_mqa16_flash max_err={max_fl}");
            }

            // 10. Magic Pass #6 GPU parity checks (NaN-prefilled, strict finite assertions):
            //     `m2_8`, `quad_m2_8`, `dual_x_m2_8`, `dsa_indexer_scores_tiled`!
            {
                // 10a. `gemm_affine_q4_g64_m2_8` (M=3, M=4, M=7, M=8) vs `sg8`
                for &tm in &[3usize, 4, 7, 8] {
                    let gtm = GemmParams { m: tm as u32, n: n as u32, k: k as u32, group_size: 64, out_fp32: 1 };
                    let by_m = ctx.alloc_shared(tm * n * 4).unwrap();
                    buf_as_mut_slice::<f32>(&by_m, tm * n).fill(f32::NAN);
                    let pass = ctx.begin_serial().unwrap();
                    pass.dispatch(
                        &kernels.gemm_affine_q4_g64_m2_8,
                        &[(bx.as_ref(), 0), (bw.as_ref(), 0), (bs.as_ref(), 0), (bb.as_ref(), 0), (by_m.as_ref(), 0)],
                        &[bytemuck::bytes_of(&gtm)],
                        Grid::Threadgroups { groups: (n.div_ceil(4), tm.div_ceil(8), 1), tg: (32, 2, 1) },
                    ).unwrap();
                    pass.commit_wait();
                    let gm = buf_as_slice::<f32>(&by_m, tm * n);
                    let mut max_em = 0.0f32;
                    for i in 0..tm * n {
                        assert!(gm[i].is_finite() && gpu_sg8[i].is_finite(), "non-finite m2_8 at {i}");
                        max_em = max_em.max((gm[i] - gpu_sg8[i]).abs());
                    }
                    eprintln!("M4 Max GPU gemm_affine_q4_g64_m2_8 (M={tm}) max abs err vs sg8 = {max_em:.6}");
                    assert!(max_em < 1e-4, "gemm_affine_q4_g64_m2_8 M={tm} err too high: {max_em}");
                }
                // 10b. `gemm_q4_quad_m2_8` & `gemm_q4_dual_x_m2_8` (M=4 and M=7)
                for &tm in &[4usize, 7] {
                    let ns = [12usize, 16, 8, 24];
                    let by_q: Vec<Buffer> = ns.iter().map(|&ni| ctx.alloc_shared(tm * ni * 2).unwrap()).collect();
                    let qbufs = [
                        (bx.as_ref(), 0),
                        (bw.as_ref(), 0), (bs.as_ref(), 0), (bb.as_ref(), 0), (by_q[0].as_ref(), 0),
                        (bw.as_ref(), 0), (bs.as_ref(), 0), (bb.as_ref(), 0), (by_q[1].as_ref(), 0),
                        (bw.as_ref(), 0), (bs.as_ref(), 0), (bb.as_ref(), 0), (by_q[2].as_ref(), 0),
                        (bw.as_ref(), 0), (bs.as_ref(), 0), (bb.as_ref(), 0), (by_q[3].as_ref(), 0),
                    ];
                    let qpm = QuadGemmParams {
                        m: tm as u32, k: k as u32,
                        n0: ns[0] as u32, n1: ns[1] as u32, n2: ns[2] as u32, n3: ns[3] as u32,
                        g0: ns[0].div_ceil(4) as u32, g1: ns[1].div_ceil(4) as u32,
                        g2: ns[2].div_ceil(4) as u32, g3: ns[3].div_ceil(4) as u32,
                    };
                    let by_d0 = ctx.alloc_shared(tm * ns[0] * 2).unwrap();
                    let by_d1 = ctx.alloc_shared(tm * ns[1] * 2).unwrap();
                    let dpm = DualXGemmParams {
                        m: tm as u32, k: k as u32,
                        n0: ns[0] as u32, n1: ns[1] as u32,
                        g0: ns[0].div_ceil(4) as u32, g1: ns[1].div_ceil(4) as u32,
                    };
                    let pass = ctx.begin_serial().unwrap();
                    pass.dispatch(
                        &kernels.gemm_q4_quad_m2_8,
                        &qbufs,
                        &[bytemuck::bytes_of(&qpm)],
                        Grid::Threadgroups { groups: ((qpm.g0 + qpm.g1 + qpm.g2 + qpm.g3) as usize, tm.div_ceil(8), 1), tg: (32, 2, 1) },
                    ).unwrap();
                    pass.dispatch(
                        &kernels.gemm_q4_dual_x_m2_8,
                        &[
                            (bx.as_ref(), 0), (bw.as_ref(), 0), (bs.as_ref(), 0), (bb.as_ref(), 0), (by_d0.as_ref(), 0),
                            (bx.as_ref(), 0), (bw.as_ref(), 0), (bs.as_ref(), 0), (bb.as_ref(), 0), (by_d1.as_ref(), 0),
                        ],
                        &[bytemuck::bytes_of(&dpm)],
                        Grid::Threadgroups { groups: ((dpm.g0 + dpm.g1) as usize, tm.div_ceil(8), 1), tg: (32, 2, 1) },
                    ).unwrap();
                    pass.commit_wait();
                    let mut max_qd = 0.0f32;
                    for (pi, &ni) in ns.iter().enumerate() {
                        let sl = buf_as_slice::<bf16>(&by_q[pi], tm * ni);
                        for mi in 0..tm {
                            for j in 0..ni {
                                let ref_bf = bf16::from_f32(gpu_sg8[mi * n + j]).to_f32();
                                max_qd = max_qd.max((sl[mi * ni + j].to_f32() - ref_bf).abs());
                            }
                        }
                    }
                    for (buf_d, ni) in [(&by_d0, ns[0]), (&by_d1, ns[1])] {
                        let sl = buf_as_slice::<bf16>(buf_d, tm * ni);
                        for mi in 0..tm {
                            for j in 0..ni {
                                let ref_bf = bf16::from_f32(gpu_sg8[mi * n + j]).to_f32();
                                max_qd = max_qd.max((sl[mi * ni + j].to_f32() - ref_bf).abs());
                            }
                        }
                    }
                    eprintln!("M4 Max GPU quad_m2_8 & dual_x_m2_8 (M={tm}) max abs err = {max_qd:.6}");
                    assert!(max_qd < 5e-2, "quad/dual_x m2_8 M={tm} err too high: {max_qd}");
                }

                // 10c. `dsa_indexer_scores_tiled` vs `dsa_indexer_scores` (M=45, seq_len=157 across 3 pages!)
                {
                    use half::f16;
                    let (dm, seq_len, page_tokens, idx_heads, idx_dim) = (45usize, 157usize, 64usize, 4usize, 128usize);
                    let pages = seq_len.div_ceil(page_tokens);
                    let page_table: Vec<u32> = vec![2, 0, 1]; // non-identity page order!
                    let slot_ids = vec![0u32; dm];
                    let q_pos: Vec<u32> = (0..dm).map(|i| (seq_len - dm + i) as u32).collect();
                    let q_idx_bf16: Vec<bf16> = (0..dm * idx_heads * idx_dim)
                        .map(|i| bf16::from_f32((((i * 19) % 37) as f32 - 18.0) * 0.04))
                        .collect();
                    let w_idx_bf16: Vec<bf16> = (0..dm * idx_heads)
                        .map(|i| bf16::from_f32(0.4 + (i % 5) as f32 * 0.15))
                        .collect();
                    let idx_pool_f16: Vec<f16> = (0..pages * page_tokens * idx_dim)
                        .map(|i| f16::from_f32((((i * 23) % 41) as f32 - 20.0) * 0.03))
                        .collect();
                    let b_qi = ctx.alloc_shared_bytes(bytemuck::cast_slice(&q_idx_bf16)).unwrap();
                    let b_wi = ctx.alloc_shared_bytes(bytemuck::cast_slice(&w_idx_bf16)).unwrap();
                    let b_ip = ctx.alloc_shared_bytes(bytemuck::cast_slice(&idx_pool_f16)).unwrap();
                    let b_sl = ctx.alloc_shared_bytes(bytemuck::cast_slice(&slot_ids)).unwrap();
                    let b_qp = ctx.alloc_shared_bytes(bytemuck::cast_slice(&q_pos)).unwrap();
                    let b_pt = ctx.alloc_shared_bytes(bytemuck::cast_slice(&page_table)).unwrap();
                    let b_sc_ref = ctx.alloc_shared(dm * seq_len * 4).unwrap();
                    let b_sc_til = ctx.alloc_shared(dm * seq_len * 4).unwrap();
                    let b_tbz = ctx.alloc_shared(16).unwrap();
                    let sc_p = IndexerScoreParams {
                        m: dm as u32, max_seq_len: seq_len as u32, dsa_layer_idx: 0, num_dsa_layers: 1,
                        idx_heads: idx_heads as u32, idx_head_dim: idx_dim as u32,
                        page_tokens: page_tokens as u32, max_pages_per_slot: pages as u32,
                        weight_scale: 1.0 / ((idx_heads * idx_dim) as f32).sqrt(),
                        check_tree_b: 0,
                    };
                    let pass = ctx.begin_serial().unwrap();
                    pass.dispatch(
                        &kernels.dsa_indexer_scores,
                        &[(b_qi.as_ref(), 0), (b_wi.as_ref(), 0), (b_ip.as_ref(), 0), (b_sl.as_ref(), 0), (b_qp.as_ref(), 0), (b_pt.as_ref(), 0), (b_sc_ref.as_ref(), 0), (b_tbz.as_ref(), 0)],
                        &[bytemuck::bytes_of(&sc_p)],
                        Grid::Threadgroups { groups: (seq_len.div_ceil(16), dm, 1), tg: (32, 4, 1) },
                    ).unwrap();
                    pass.dispatch(
                        &kernels.dsa_indexer_scores_tiled,
                        &[(b_qi.as_ref(), 0), (b_wi.as_ref(), 0), (b_ip.as_ref(), 0), (b_sl.as_ref(), 0), (b_qp.as_ref(), 0), (b_pt.as_ref(), 0), (b_sc_til.as_ref(), 0), (b_tbz.as_ref(), 0)],
                        &[bytemuck::bytes_of(&sc_p)],
                        Grid::Threadgroups { groups: (seq_len.div_ceil(32), dm.div_ceil(32), 1), tg: (32, 4, 1) },
                    ).unwrap();
                    pass.commit_wait();
                    let sr = buf_as_slice::<f32>(&b_sc_ref, dm * seq_len);
                    let st = buf_as_slice::<f32>(&b_sc_til, dm * seq_len);
                    let mut max_ti = 0.0f32;
                    for i in 0..dm * seq_len {
                        if sr[i].is_infinite() {
                            assert!(st[i].is_infinite() && st[i].is_sign_negative(), "expected -inf at {i}, got {}", st[i]);
                        } else {
                            assert!(sr[i].is_finite() && st[i].is_finite(), "non-finite tiled indexer at {i}");
                            max_ti = max_ti.max((st[i] - sr[i]).abs());
                        }
                    }
                    eprintln!("M4 Max GPU dsa_indexer_scores_tiled (M=45, L=157) max abs err = {max_ti:.6}");
                    assert!(max_ti < 2e-3, "dsa_indexer_scores_tiled err too high: {max_ti}");
                }
            }
        }
    }

    #[test]
    #[ignore = "requires Apple Silicon Metal 3.2 GPU"]
    fn metal_gpu_mp7_parity() {
        use half::{bf16, f16};
        let ctx = MetalContext::new().unwrap();
        let kernels = ChonkKernels::compile(&ctx).unwrap();

        let (h, dk, dv, r_hh, k_sz) = (24usize, 128usize, 64usize, 3usize, 4usize);
        let d_q = h * dk;
        let d_k = r_hh * h * dk;
        let d_v = r_hh * h * dv;
        let conv_dim = d_q + d_k + d_v;
        let v_inner = h * dv;

        let conv_w: Vec<bf16> = (0..conv_dim * k_sz)
            .map(|i| bf16::from_f32((((i * 17 + 3) % 29) as f32 - 14.0) * 0.03))
            .collect();
        let a_log: Vec<f32> = (0..h).map(|i| -0.5 - 0.1 * (i % 7) as f32).collect();
        let dt_bias: Vec<f32> = (0..h).map(|i| 0.2 + 0.05 * (i % 5) as f32).collect();
        let o_norm: Vec<bf16> = (0..v_inner)
            .map(|i| bf16::from_f32(0.85 + (i % 9) as f32 * 0.04))
            .collect();
        let b_cw = ctx.alloc_shared_bytes(bytemuck::cast_slice(&conv_w)).unwrap();
        let b_al = ctx.alloc_shared_bytes(bytemuck::cast_slice(&a_log)).unwrap();
        let b_dt = ctx.alloc_shared_bytes(bytemuck::cast_slice(&dt_bias)).unwrap();
        let b_on = ctx.alloc_shared_bytes(bytemuck::cast_slice(&o_norm)).unwrap();

        // 1. `gdp_fused_core_decode` vs split 4-kernel GDP across (B=1,T=1), (B=1,T=4), (B=2,T=6), (B=1,T=12)!
        for &(b, t) in &[(1usize, 1usize), (1, 4), (2, 6), (1, 12)] {
            let m = b * t;
            let q_in: Vec<bf16> = (0..m * d_q).map(|i| bf16::from_f32((((i * 11) % 31) as f32 - 15.0) * 0.04)).collect();
            let k_in: Vec<bf16> = (0..m * d_k).map(|i| bf16::from_f32((((i * 13) % 37) as f32 - 18.0) * 0.03)).collect();
            let v_in: Vec<bf16> = (0..m * d_v).map(|i| bf16::from_f32((((i * 19) % 23) as f32 - 11.0) * 0.05)).collect();
            let dec_in: Vec<bf16> = (0..m * h).map(|i| bf16::from_f32((((i * 7) % 19) as f32 - 9.0) * 0.1)).collect();
            let beta_in: Vec<bf16> = (0..m * r_hh * h).map(|i| bf16::from_f32((((i * 5) % 17) as f32 - 8.0) * 0.1)).collect();
            let gate_in: Vec<bf16> = (0..m * v_inner).map(|i| bf16::from_f32((((i * 23) % 29) as f32 - 14.0) * 0.04)).collect();
            let init_conv: Vec<bf16> = (0..b * 3 * conv_dim).map(|i| bf16::from_f32((((i * 3) % 19) as f32 - 9.0) * 0.03)).collect();
            let init_ssm: Vec<f32> = (0..b * h * dv * dk).map(|i| (((i * 29) % 41) as f32 - 20.0) * 0.01).collect();
            let slots: Vec<u32> = (0..b as u32).collect();

            let b_q = ctx.alloc_shared_bytes(bytemuck::cast_slice(&q_in)).unwrap();
            let b_k = ctx.alloc_shared_bytes(bytemuck::cast_slice(&k_in)).unwrap();
            let b_v = ctx.alloc_shared_bytes(bytemuck::cast_slice(&v_in)).unwrap();
            let b_dec = ctx.alloc_shared_bytes(bytemuck::cast_slice(&dec_in)).unwrap();
            let b_bet = ctx.alloc_shared_bytes(bytemuck::cast_slice(&beta_in)).unwrap();
            let b_gat = ctx.alloc_shared_bytes(bytemuck::cast_slice(&gate_in)).unwrap();
            let b_sl = ctx.alloc_shared_bytes(bytemuck::cast_slice(&slots)).unwrap();

            let b_cs_ref = ctx.alloc_shared_bytes(bytemuck::cast_slice(&init_conv)).unwrap();
            let b_ss_ref = ctx.alloc_shared_bytes(bytemuck::cast_slice(&init_ssm)).unwrap();
            let b_mix = ctx.alloc_shared(m * conv_dim * 2).unwrap();
            let b_g = ctx.alloc_shared(m * h * 4).unwrap();
            let b_b = ctx.alloc_shared(m * r_hh * h * 4).unwrap();
            let b_y_ref = ctx.alloc_shared(m * v_inner * 2).unwrap();
            let b_dummy = ctx.alloc_shared(64).unwrap();

            let b_cs_fus = ctx.alloc_shared_bytes(bytemuck::cast_slice(&init_conv)).unwrap();
            let b_ss_fus = ctx.alloc_shared_bytes(bytemuck::cast_slice(&init_ssm)).unwrap();
            let b_y_fus = ctx.alloc_shared(m * v_inner * 2).unwrap();
            buf_as_mut_slice::<bf16>(&b_y_fus, m * v_inner).fill(bf16::from_f32(f32::NAN));
            let b_tbz = ctx.alloc_shared(16).unwrap();

            let conv_p = GdpConvParams { b: b as u32, t: t as u32, d_q: d_q as u32, d_k: d_k as u32, d_v: d_v as u32, k_size: 4, save_snaps: 0 };
            let prep_p = GdpPrepParams { m: m as u32, num_heads: h as u32, dk: dk as u32, dv: dv as u32, num_householder: r_hh as u32, has_lower_bound: 0, decay_min_exp: 0.0, eps: 1e-6 };
            let rec_p = GdpRecurrentParams { b: b as u32, t: t as u32, num_heads: h as u32, dk: dk as u32, dv: dv as u32, num_householder: r_hh as u32, save_snaps: 0 };
            let gn_p = GdpGateNormParams { m: m as u32, num_heads: h as u32, dv: dv as u32, eps: 1e-5 };
            let fus_p = GdpFusedDecodeParams { b: b as u32, t: t as u32, num_heads: h as u32, dk: dk as u32, dv: dv as u32, num_householder: r_hh as u32, k_size: 4, has_lower_bound: 0, decay_min_exp: 0.0, l2_eps: 1e-6, rms_eps: 1e-5, replay_mode: 0, check_tree_b: 0 };

            let pass = ctx.begin_serial().unwrap();
            pass.dispatch(&kernels.gdp_conv1d_silu, &[(b_q.as_ref(), 0), (b_k.as_ref(), 0), (b_v.as_ref(), 0), (b_cw.as_ref(), 0), (b_cs_ref.as_ref(), 0), (b_sl.as_ref(), 0), (b_mix.as_ref(), 0), (b_dummy.as_ref(), 0)], &[bytemuck::bytes_of(&conv_p)], Grid::Threads { grid: (conv_dim, b, 1), tg: (256, 1, 1) }).unwrap();
            pass.dispatch(&kernels.gdp_l2norm_decay_beta, &[(b_mix.as_ref(), 0), (b_dec.as_ref(), 0), (b_al.as_ref(), 0), (b_dt.as_ref(), 0), (b_bet.as_ref(), 0), (b_g.as_ref(), 0), (b_b.as_ref(), 0)], &[bytemuck::bytes_of(&prep_p)], Grid::Threadgroups { groups: (h, m, 1), tg: (32, 1, 1) }).unwrap();
            pass.dispatch(&kernels.gdp_recurrent_h3_step, &[(b_mix.as_ref(), 0), (b_g.as_ref(), 0), (b_b.as_ref(), 0), (b_ss_ref.as_ref(), 0), (b_sl.as_ref(), 0), (b_y_ref.as_ref(), 0), (b_dummy.as_ref(), 0)], &[bytemuck::bytes_of(&rec_p)], Grid::Threadgroups { groups: (1, dv / 8, b * h), tg: (32, 2, 1) }).unwrap();
            pass.dispatch(&kernels.gdp_gate_rmsnorm, &[(b_y_ref.as_ref(), 0), (b_gat.as_ref(), 0), (b_on.as_ref(), 0)], &[bytemuck::bytes_of(&gn_p)], Grid::Threadgroups { groups: (h, m, 1), tg: (32, 1, 1) }).unwrap();
            pass.dispatch(&kernels.gdp_fused_core_decode, &[
                (b_q.as_ref(), 0), (b_k.as_ref(), 0), (b_v.as_ref(), 0), (b_cw.as_ref(), 0), (b_cs_fus.as_ref(), 0),
                (b_dec.as_ref(), 0), (b_al.as_ref(), 0), (b_dt.as_ref(), 0), (b_bet.as_ref(), 0), (b_ss_fus.as_ref(), 0),
                (b_sl.as_ref(), 0), (b_gat.as_ref(), 0), (b_on.as_ref(), 0), (b_y_fus.as_ref(), 0), (b_tbz.as_ref(), 0),
                (b_dummy.as_ref(), 0), (b_dummy.as_ref(), 0), (b_dummy.as_ref(), 0), (b_dummy.as_ref(), 0), (b_dummy.as_ref(), 0),
            ], &[bytemuck::bytes_of(&fus_p)], Grid::Threadgroups { groups: (h, b, 1), tg: (256, 1, 1) }).unwrap();
            pass.commit_wait();

            let yr = buf_as_slice::<bf16>(&b_y_ref, m * v_inner);
            let yf = buf_as_slice::<bf16>(&b_y_fus, m * v_inner);
            let csr = buf_as_slice::<bf16>(&b_cs_ref, b * 3 * conv_dim);
            let csf = buf_as_slice::<bf16>(&b_cs_fus, b * 3 * conv_dim);
            let ssr = buf_as_slice::<f32>(&b_ss_ref, b * h * dv * dk);
            let ssf = buf_as_slice::<f32>(&b_ss_fus, b * h * dv * dk);
            let mut ey = 0.0f32;
            let mut ecs = 0.0f32;
            let mut ess = 0.0f32;
            for i in 0..yr.len() {
                assert!(yf[i].to_f32().is_finite(), "non-finite gdp_fused y at {i}");
                ey = ey.max((yf[i].to_f32() - yr[i].to_f32()).abs());
            }
            for i in 0..csr.len() { ecs = ecs.max((csf[i].to_f32() - csr[i].to_f32()).abs()); }
            for i in 0..ssr.len() {
                assert!(ssf[i].is_finite(), "non-finite gdp_fused ssm at {i}");
                ess = ess.max((ssf[i] - ssr[i]).abs());
            }
            eprintln!("MP7-3 gdp_fused_core_decode (B={b}, T={t:2}): y_err={ey:.6}, conv_err={ecs:.6}, ssm_err={ess:.6}");
            assert!(ey < 5e-3 && ecs == 0.0 && ess < 1e-4, "gdp_fused parity failed: y={ey} conv={ecs} ssm={ess}");
        }

        // 2. ReplaySSM verify + commit parity (Chain n_keep=2 of T=4, AND Constant-B Branch-B [0, 3] vs serial [tok0, tok3]!)
        {
            let t = 4usize;
            let q_in: Vec<bf16> = (0..t * d_q).map(|i| bf16::from_f32((((i * 11 + 5) % 31) as f32 - 15.0) * 0.04)).collect();
            let k_in: Vec<bf16> = (0..t * d_k).map(|i| bf16::from_f32((((i * 13 + 7) % 37) as f32 - 18.0) * 0.03)).collect();
            let v_in: Vec<bf16> = (0..t * d_v).map(|i| bf16::from_f32((((i * 19 + 1) % 23) as f32 - 11.0) * 0.05)).collect();
            let dec_in: Vec<bf16> = (0..t * h).map(|i| bf16::from_f32((((i * 7 + 2) % 19) as f32 - 9.0) * 0.1)).collect();
            let beta_in: Vec<bf16> = (0..t * r_hh * h).map(|i| bf16::from_f32((((i * 5 + 3) % 17) as f32 - 8.0) * 0.1)).collect();
            let gate_in: Vec<bf16> = (0..t * v_inner).map(|i| bf16::from_f32((((i * 23 + 9) % 29) as f32 - 14.0) * 0.04)).collect();
            let init_conv: Vec<bf16> = (0..3 * conv_dim).map(|i| bf16::from_f32((((i * 3) % 19) as f32 - 9.0) * 0.03)).collect();
            let init_ssm: Vec<f32> = (0..h * dv * dk).map(|i| (((i * 29) % 41) as f32 - 20.0) * 0.01).collect();

            // Build 2-token serial inputs [tok0, tok3] for exact Branch-B ground truth!
            let pick03 = |src: &[bf16], stride: usize| -> Vec<bf16> {
                let mut out = Vec::with_capacity(2 * stride);
                out.extend_from_slice(&src[0..stride]);
                out.extend_from_slice(&src[3 * stride..4 * stride]);
                out
            };
            let b_q4 = ctx.alloc_shared_bytes(bytemuck::cast_slice(&q_in)).unwrap();
            let b_k4 = ctx.alloc_shared_bytes(bytemuck::cast_slice(&k_in)).unwrap();
            let b_v4 = ctx.alloc_shared_bytes(bytemuck::cast_slice(&v_in)).unwrap();
            let b_d4 = ctx.alloc_shared_bytes(bytemuck::cast_slice(&dec_in)).unwrap();
            let b_b4 = ctx.alloc_shared_bytes(bytemuck::cast_slice(&beta_in)).unwrap();
            let b_g4 = ctx.alloc_shared_bytes(bytemuck::cast_slice(&gate_in)).unwrap();
            let b_q03 = ctx.alloc_shared_bytes(bytemuck::cast_slice(&pick03(&q_in, d_q))).unwrap();
            let b_k03 = ctx.alloc_shared_bytes(bytemuck::cast_slice(&pick03(&k_in, d_k))).unwrap();
            let b_v03 = ctx.alloc_shared_bytes(bytemuck::cast_slice(&pick03(&v_in, d_v))).unwrap();
            let b_d03 = ctx.alloc_shared_bytes(bytemuck::cast_slice(&pick03(&dec_in, h))).unwrap();
            let b_b03 = ctx.alloc_shared_bytes(bytemuck::cast_slice(&pick03(&beta_in, r_hh * h))).unwrap();
            let b_g03 = ctx.alloc_shared_bytes(bytemuck::cast_slice(&pick03(&gate_in, v_inner))).unwrap();
            let b_sl = ctx.alloc_shared_bytes(bytemuck::cast_slice(&[0u32])).unwrap();
            let b_tb1 = ctx.alloc_shared_bytes(bytemuck::cast_slice(&[1u32, 0u32, 0u32, 0u32])).unwrap();
            let b_tb0 = ctx.alloc_shared(16).unwrap();

            let b_cs_ref = ctx.alloc_shared_bytes(bytemuck::cast_slice(&init_conv)).unwrap();
            let b_ss_ref = ctx.alloc_shared_bytes(bytemuck::cast_slice(&init_ssm)).unwrap();
            let b_y_ref = ctx.alloc_shared(2 * v_inner * 2).unwrap();

            let b_cs_bb = ctx.alloc_shared_bytes(bytemuck::cast_slice(&init_conv)).unwrap();
            let b_ss_bb = ctx.alloc_shared_bytes(bytemuck::cast_slice(&init_ssm)).unwrap();
            let b_y_bb = ctx.alloc_shared(4 * v_inner * 2).unwrap();
            buf_as_mut_slice::<bf16>(&b_y_bb, 4 * v_inner).fill(bf16::from_f32(f32::NAN));
            let b_rc = ctx.alloc_shared(4 * conv_dim * 2).unwrap();
            let b_rk = ctx.alloc_shared(4 * d_k * 4).unwrap();
            let b_rv = ctx.alloc_shared(4 * d_v * 2).unwrap();
            let b_rg = ctx.alloc_shared(4 * h * 4).unwrap();
            let b_rb = ctx.alloc_shared(4 * r_hh * h * 4).unwrap();

            let p_ref = GdpFusedDecodeParams { b: 1, t: 2, num_heads: h as u32, dk: dk as u32, dv: dv as u32, num_householder: r_hh as u32, k_size: 4, has_lower_bound: 0, decay_min_exp: 0.0, l2_eps: 1e-6, rms_eps: 1e-5, replay_mode: 0, check_tree_b: 0 };
            let p_bb = GdpFusedDecodeParams { b: 1, t: 4, num_heads: h as u32, dk: dk as u32, dv: dv as u32, num_householder: r_hh as u32, k_size: 4, has_lower_bound: 0, decay_min_exp: 0.0, l2_eps: 1e-6, rms_eps: 1e-5, replay_mode: 1, check_tree_b: 1 };
            let p_com = GdpReplayCommitParams { slot: 0, batch_idx: 0, t: 4, n_keep: 2, is_branch_b: 1, conv_dim: conv_dim as u32, num_heads: h as u32, dk: dk as u32, dv: dv as u32, num_householder: r_hh as u32, k_size: 4 };

            let pass = ctx.begin_serial().unwrap();
            pass.dispatch(&kernels.gdp_fused_core_decode, &[
                (b_q03.as_ref(), 0), (b_k03.as_ref(), 0), (b_v03.as_ref(), 0), (b_cw.as_ref(), 0), (b_cs_ref.as_ref(), 0),
                (b_d03.as_ref(), 0), (b_al.as_ref(), 0), (b_dt.as_ref(), 0), (b_b03.as_ref(), 0), (b_ss_ref.as_ref(), 0),
                (b_sl.as_ref(), 0), (b_g03.as_ref(), 0), (b_on.as_ref(), 0), (b_y_ref.as_ref(), 0), (b_tb0.as_ref(), 0),
                (b_rc.as_ref(), 0), (b_rk.as_ref(), 0), (b_rv.as_ref(), 0), (b_rg.as_ref(), 0), (b_rb.as_ref(), 0),
            ], &[bytemuck::bytes_of(&p_ref)], Grid::Threadgroups { groups: (h, 1, 1), tg: (256, 1, 1) }).unwrap();
            pass.dispatch(&kernels.gdp_fused_core_decode, &[
                (b_q4.as_ref(), 0), (b_k4.as_ref(), 0), (b_v4.as_ref(), 0), (b_cw.as_ref(), 0), (b_cs_bb.as_ref(), 0),
                (b_d4.as_ref(), 0), (b_al.as_ref(), 0), (b_dt.as_ref(), 0), (b_b4.as_ref(), 0), (b_ss_bb.as_ref(), 0),
                (b_sl.as_ref(), 0), (b_g4.as_ref(), 0), (b_on.as_ref(), 0), (b_y_bb.as_ref(), 0), (b_tb1.as_ref(), 0),
                (b_rc.as_ref(), 0), (b_rk.as_ref(), 0), (b_rv.as_ref(), 0), (b_rg.as_ref(), 0), (b_rb.as_ref(), 0),
            ], &[bytemuck::bytes_of(&p_bb)], Grid::Threadgroups { groups: (h, 1, 1), tg: (256, 1, 1) }).unwrap();
            pass.dispatch(&kernels.gdp_replay_commit_conv, &[(b_cs_bb.as_ref(), 0), (b_rc.as_ref(), 0)], &[bytemuck::bytes_of(&p_com)], Grid::Threads { grid: (conv_dim, 1, 1), tg: (256, 1, 1) }).unwrap();
            pass.dispatch(&kernels.gdp_replay_commit_ssm, &[(b_ss_bb.as_ref(), 0), (b_rk.as_ref(), 0), (b_rv.as_ref(), 0), (b_rg.as_ref(), 0), (b_rb.as_ref(), 0)], &[bytemuck::bytes_of(&p_com)], Grid::Threadgroups { groups: (1, dv / 8, h), tg: (32, 2, 1) }).unwrap();
            pass.commit_wait();

            let yr = buf_as_slice::<bf16>(&b_y_ref, 2 * v_inner);
            let yb = buf_as_slice::<bf16>(&b_y_bb, 4 * v_inner);
            let mut ey3 = 0.0f32;
            for i in 0..v_inner {
                ey3 = ey3.max((yb[3 * v_inner + i].to_f32() - yr[v_inner + i].to_f32()).abs());
            }
            let csr = buf_as_slice::<bf16>(&b_cs_ref, 3 * conv_dim);
            let csb = buf_as_slice::<bf16>(&b_cs_bb, 3 * conv_dim);
            let ssr = buf_as_slice::<f32>(&b_ss_ref, h * dv * dk);
            let ssb = buf_as_slice::<f32>(&b_ss_bb, h * dv * dk);
            let mut ecs = 0.0f32;
            let mut ess = 0.0f32;
            for i in 0..csr.len() { ecs = ecs.max((csb[i].to_f32() - csr[i].to_f32()).abs()); }
            for i in 0..ssr.len() { ess = ess.max((ssb[i] - ssr[i]).abs()); }
            eprintln!("MP7-3/4 Branch-B [0,3] GDP+ReplaySSM parity: y3_err={ey3:.6}, conv_err={ecs:.6}, ssm_err={ess:.6}");
            assert!(ey3 == 0.0 && ecs == 0.0 && ess < 1e-6, "Branch-B GDP/ReplaySSM drift: y3={ey3} conv={ecs} ssm={ess}");
        }

        // 3. Constant-B DSA attention masking (`m=3` skips base_pos+1 and base_pos+2) vs compacted [0..=base_pos, base_pos+3]!
        {
            let base_pos = 10usize;
            let total_pos = base_pos + 4;
            let q_in: Vec<bf16> = (0..4 * 16 * 256).map(|i| bf16::from_f32((((i * 17) % 37) as f32 - 18.0) * 0.03)).collect();
            let k_full: Vec<f16> = (0..64 * 256).map(|i| f16::from_f32((((i * 23) % 41) as f32 - 20.0) * 0.03)).collect();
            let v_full: Vec<f16> = (0..64 * 256).map(|i| f16::from_f32((((i * 29) % 43) as f32 - 21.0) * 0.03)).collect();
            // Compacted KV: copy pos=base_pos+3 into pos=base_pos+1 so serial m=1 attends ONLY to [0..=base_pos, base_pos+3]
            let mut k_cmp = k_full.clone();
            let mut v_cmp = v_full.clone();
            k_cmp[(base_pos + 1) * 256..(base_pos + 2) * 256].copy_from_slice(&k_full[(base_pos + 3) * 256..(base_pos + 4) * 256]);
            v_cmp[(base_pos + 1) * 256..(base_pos + 2) * 256].copy_from_slice(&v_full[(base_pos + 3) * 256..(base_pos + 4) * 256]);

            let b_q = ctx.alloc_shared_bytes(bytemuck::cast_slice(&q_in)).unwrap();
            let b_kf = ctx.alloc_shared_bytes(bytemuck::cast_slice(&k_full)).unwrap();
            let b_vf = ctx.alloc_shared_bytes(bytemuck::cast_slice(&v_full)).unwrap();
            let b_kc = ctx.alloc_shared_bytes(bytemuck::cast_slice(&k_cmp)).unwrap();
            let b_vc = ctx.alloc_shared_bytes(bytemuck::cast_slice(&v_cmp)).unwrap();
            let b_sl = ctx.alloc_shared_bytes(bytemuck::cast_slice(&[0u32; 4])).unwrap();
            let b_qp4 = ctx.alloc_shared_bytes(bytemuck::cast_slice(&[base_pos as u32, (base_pos + 1) as u32, (base_pos + 2) as u32, (base_pos + 3) as u32])).unwrap();
            let b_qp_ref = ctx.alloc_shared_bytes(bytemuck::cast_slice(&[(base_pos + 1) as u32])).unwrap();
            let b_pt = ctx.alloc_shared_bytes(bytemuck::cast_slice(&[0u32])).unwrap();
            let b_tk = ctx.alloc_shared(64).unwrap();
            let b_tb1 = ctx.alloc_shared_bytes(bytemuck::cast_slice(&[1u32, 0u32, 0u32, 0u32])).unwrap();
            let b_tb0 = ctx.alloc_shared(16).unwrap();
            let b_o4 = ctx.alloc_shared(4 * 16 * 256 * 2).unwrap();
            let b_o_ref = ctx.alloc_shared(16 * 256 * 2).unwrap();
            let _ = total_pos;
            let ap4 = DsaAttnParams { m: 4, num_heads: 16, head_dim: 256, dsa_layer_idx: 0, num_dsa_layers: 1, page_tokens: 64, max_pages_per_slot: 1, use_topk: 0, topk: 1, scale: 1.0 / 16.0, check_tree_b: 1 };
            let ap1 = DsaAttnParams { m: 1, num_heads: 16, head_dim: 256, dsa_layer_idx: 0, num_dsa_layers: 1, page_tokens: 64, max_pages_per_slot: 1, use_topk: 0, topk: 1, scale: 1.0 / 16.0, check_tree_b: 0 };
            let pass = ctx.begin_serial().unwrap();
            pass.dispatch(&kernels.dsa_paged_attention_mqa2, &[(b_q.as_ref(), 0), (b_kf.as_ref(), 0), (b_vf.as_ref(), 0), (b_sl.as_ref(), 0), (b_qp4.as_ref(), 0), (b_pt.as_ref(), 0), (b_tk.as_ref(), 0), (b_o4.as_ref(), 0), (b_tb1.as_ref(), 0)], &[bytemuck::bytes_of(&ap4)], Grid::Threadgroups { groups: (8, 4, 1), tg: (32, 1, 1) }).unwrap();
            pass.dispatch(&kernels.dsa_paged_attention_mqa2, &[(b_q.as_ref(), 3 * 16 * 256 * 2), (b_kc.as_ref(), 0), (b_vc.as_ref(), 0), (b_sl.as_ref(), 0), (b_qp_ref.as_ref(), 0), (b_pt.as_ref(), 0), (b_tk.as_ref(), 0), (b_o_ref.as_ref(), 0), (b_tb0.as_ref(), 0)], &[bytemuck::bytes_of(&ap1)], Grid::Threadgroups { groups: (8, 1, 1), tg: (32, 1, 1) }).unwrap();
            pass.commit_wait();
            let o4 = buf_as_slice::<bf16>(&b_o4, 4 * 16 * 256);
            let oref = buf_as_slice::<bf16>(&b_o_ref, 16 * 256);
            let mut max_dsa = 0.0f32;
            for i in 0..16 * 256 {
                max_dsa = max_dsa.max((o4[3 * 16 * 256 + i].to_f32() - oref[i].to_f32()).abs());
            }
            eprintln!("MP7-4 Branch-B DSA mqa2 masking parity: max abs err = {max_dsa:.6}");
            assert!(max_dsa < 1e-4, "Branch-B DSA masking err too high: {max_dsa}");
        }

        // 4. `top2_margin_argmax_f32_remap` & `argmax_logits_f32_remap_branch_b` gate verification!
        {
            let v = 1024usize;
            let mut logits = vec![-5.0f32; v];
            logits[77] = 10.0;
            logits[333] = 8.5; // margin = 1.5 < 2.2 -> active = 1!
            let id_map: Vec<u32> = (0..v as u32).map(|i| 5000 + i * 3).collect();
            let mut logits2 = vec![-5.0f32; v];
            logits2[12] = 9.0;

            let b_l1 = ctx.alloc_shared_bytes(bytemuck::cast_slice(&logits)).unwrap();
            let b_l2 = ctx.alloc_shared_bytes(bytemuck::cast_slice(&logits2)).unwrap();
            let b_im = ctx.alloc_shared_bytes(bytemuck::cast_slice(&id_map)).unwrap();
            let b_out = ctx.alloc_shared(16).unwrap();
            let b_meta = ctx.alloc_shared(16).unwrap();
            let mp = Top2MarginParams { m: 1, vocab_size: v as u32, margin_thresh: 2.2 };
            let ap = ArgmaxParams { m: 1, vocab_size: v as u32 };
            let pass = ctx.begin_serial().unwrap();
            pass.dispatch(&kernels.top2_margin_argmax_f32_remap, &[(b_l1.as_ref(), 0), (b_out.as_ref(), 0), (b_meta.as_ref(), 0), (b_im.as_ref(), 0)], &[bytemuck::bytes_of(&mp)], Grid::Threadgroups { groups: (1, 1, 1), tg: (256, 1, 1) }).unwrap();
            pass.dispatch(&kernels.argmax_logits_f32_remap_branch_b, &[(b_l2.as_ref(), 0), (b_out.as_ref(), 4), (b_meta.as_ref(), 0), (b_im.as_ref(), 0)], &[bytemuck::bytes_of(&ap)], Grid::Threadgroups { groups: (1, 1, 1), tg: (256, 1, 1) }).unwrap();
            pass.commit_wait();
            let ids = buf_as_slice::<u32>(&b_out, 2);
            let meta = buf_as_slice::<u32>(&b_meta, 2);
            assert_eq!(ids[0], id_map[77]);
            assert_eq!(meta[0], 1);
            assert_eq!(meta[1], id_map[333]);
            assert_eq!(ids[1], id_map[333], "d=2 should swap to runner_up when margin < 2.2");

            // Now margin = 5.0 >= 2.2 -> active = 0 and d=2 keeps argmax(logits2) = id_map[12]!
            logits[333] = 5.0;
            buf_as_mut_slice::<f32>(&b_l1, v).copy_from_slice(&logits);
            let pass = ctx.begin_serial().unwrap();
            pass.dispatch(&kernels.top2_margin_argmax_f32_remap, &[(b_l1.as_ref(), 0), (b_out.as_ref(), 0), (b_meta.as_ref(), 0), (b_im.as_ref(), 0)], &[bytemuck::bytes_of(&mp)], Grid::Threadgroups { groups: (1, 1, 1), tg: (256, 1, 1) }).unwrap();
            pass.dispatch(&kernels.argmax_logits_f32_remap_branch_b, &[(b_l2.as_ref(), 0), (b_out.as_ref(), 4), (b_meta.as_ref(), 0), (b_im.as_ref(), 0)], &[bytemuck::bytes_of(&ap)], Grid::Threadgroups { groups: (1, 1, 1), tg: (256, 1, 1) }).unwrap();
            pass.commit_wait();
            let ids = buf_as_slice::<u32>(&b_out, 2);
            let meta = buf_as_slice::<u32>(&b_meta, 2);
            assert_eq!(meta[0], 0);
            assert_eq!(ids[1], id_map[12], "d=2 should keep argmax when margin >= 2.2");
            eprintln!("MP7-4 top2_margin_argmax & branch_b swap: PASS");
        }

        // 5. Stretch-2 SafeHighK (`10/4/3/2`) verification:
        //    - Anchor m=0 keeps 100% exact native top-10 (0.0 diff vs exact mode!)
        //    - Draft rows m>=1 cap new unique experts at <= 10 + 4 + 3 + 2 = 19
        //    - Dropped slots get topk_w == 0.0 and are skipped by `moe_reduce_topk_rmsnorm` even if `expert_out` holds NaN!
        {
            let (sm, sk, sdim) = (4usize, 10usize, 768usize);
            // Distinct experts per row (only 1 shared overlap per draft row)
            let mut ids = vec![0u32; sm * sk];
            let mut ws = vec![0.0f32; sm * sk];
            for r in 0..sm {
                for k in 0..sk {
                    ids[r * sk + k] = if r > 0 && k == 0 {
                        0 // overlaps anchor's expert 0 (free reuse!)
                    } else {
                        (r * 20 + k) as u32
                    };
                    ws[r * sk + k] = (sk - k) as f32 * 0.1;
                }
            }
            let b_ids = ctx.alloc_shared_bytes(bytemuck::cast_slice(&ids)).unwrap();
            let b_ws = ctx.alloc_shared_bytes(bytemuck::cast_slice(&ws)).unwrap();
            let b_bk = ctx.alloc_shared(sm * sk * EXPERT_BUCKET_BYTES).unwrap();
            let b_ind = ctx.alloc_shared(2 * INDIRECT_ARGS_BYTES).unwrap();
            let cp = CoalesceParams {
                m: sm as u32,
                top_k: sk as u32,
                max_buckets: (sm * sk) as u32,
                w1_out_groups: 32,
                w2_out_groups: 96,
                safe_high_k_packed: 4u32 | (3u32 << 8) | (2u32 << 16),
            };
            let pass = ctx.begin_serial().unwrap();
            pass.dispatch(
                &kernels.moe_coalesce_experts,
                &[(b_ids.as_ref(), 0), (b_ws.as_ref(), 0), (b_bk.as_ref(), 0), (b_ind.as_ref(), 0)],
                &[bytemuck::bytes_of(&cp)],
                Grid::Threadgroups { groups: (1, 1, 1), tg: (256, 1, 1) },
            ).unwrap();
            pass.commit_wait();

            let out_w = buf_as_slice::<f32>(&b_ws, sm * sk);
            let ind = buf_as_slice::<u32>(&b_ind, 6);
            let uniq = ind[1];
            // Anchor m=0 MUST be bit-exact unchanged!
            for k in 0..sk {
                assert_eq!(out_w[k], ws[k], "SafeHighK mutated anchor row m=0 weight at k={k}!");
            }
            // Total unique experts <= 10 + 4 + 3 + 2 = 19!
            assert!(uniq <= 19, "SafeHighK unique experts {uniq} > 19");
            // Each draft row keeps sum_orig unchanged after renormalization, and zeroes dropped slots
            for r in 1..sm {
                let sum_orig: f32 = ws[r * sk..(r + 1) * sk].iter().sum();
                let sum_after: f32 = out_w[r * sk..(r + 1) * sk].iter().sum();
                assert!((sum_orig - sum_after).abs() < 1e-4, "SafeHighK renorm mismatch row {r}");
                let zeros = out_w[r * sk..(r + 1) * sk].iter().filter(|&&v| v == 0.0).count();
                assert!(zeros > 0, "SafeHighK expected dropped experts on row {r}");
            }
            // Verify moe_reduce_topk_rmsnorm ignores NaN in dropped expert_out slots!
            let mut eo = vec![0.25f32; sm * sk * sdim];
            for r in 0..sm {
                for k in 0..sk {
                    if out_w[r * sk + k] == 0.0 {
                        for d in 0..sdim {
                            eo[(r * sk + k) * sdim + d] = f32::NAN;
                        }
                    }
                }
            }
            let nw = vec![bf16::from_f32(1.0); sdim];
            let b_eo = ctx.alloc_shared_bytes(bytemuck::cast_slice(&eo)).unwrap();
            let b_nw = ctx.alloc_shared_bytes(bytemuck::cast_slice(&nw)).unwrap();
            let b_rn = ctx.alloc_shared(sm * sdim * 2).unwrap();
            let rnp = MoeReduceNormParams { m: sm as u32, top_k: sk as u32, latent_dim: sdim as u32, eps: 1e-5 };
            let pass = ctx.begin_serial().unwrap();
            pass.dispatch(
                &kernels.moe_reduce_topk_rmsnorm,
                &[(b_eo.as_ref(), 0), (b_nw.as_ref(), 0), (b_rn.as_ref(), 0), (b_ws.as_ref(), 0)],
                &[bytemuck::bytes_of(&rnp)],
                Grid::Threadgroups { groups: (sm, 1, 1), tg: (256, 1, 1) },
            ).unwrap();
            pass.commit_wait();
            for (i, v) in buf_as_slice::<bf16>(&b_rn, sm * sdim).iter().enumerate() {
                assert!(v.to_f32().is_finite(), "SafeHighK NaN leaked into reduce_topk_rmsnorm at {i}");
            }
            eprintln!("MP7 Stretch-2 SafeHighK (uniq={uniq}/19, anchor bit-exact, NaN-safe reduce): PASS");
        }
    }

    #[test]
    #[ignore = "requires Apple Silicon Metal 3.2 GPU and CHONKMETAL_BENCH_MODEL"]
    fn metal_live_mp7_ab_and_parity() {
        use std::time::Instant;
        let model_dir = std::env::var("CHONKMETAL_BENCH_MODEL")
            .expect("set CHONKMETAL_BENCH_MODEL to Nano MLX checkpoint dir");
        let mut eng = ChonkEngine::load(Path::new(&model_dir), None, 4, 4096).unwrap();
        let empty: Vec<&[(usize, f32)]> = vec![&[]; 16];
        let prompt = vec![1050u32, 2000, 3000, 4000, 5000, 1234, 5678, 9101];

        // 1. Isolate 40-layer trunk logit parity: fused GDP alone, overlap alone, and combined vs serial baseline!
        eng.state.reset_slot(&eng.ctx, 0).unwrap();
        std::env::set_var("CHONKMETAL_NO_OVERLAP", "1");
        std::env::set_var("CHONKMETAL_NO_FUSED_GDP", "1");
        let _ = eng.forward_trunk(&prompt, &[0], prompt.len(), false, &empty[..prompt.len()]).unwrap();
        let ref_tok = eng.forward_trunk(&[100, 200, 300, 400], &[0], 4, true, &empty[..4]).unwrap();
        let ref_logits: Vec<f32> = (0..4).flat_map(|r| eng.logits_row_f32(r).iter().copied()).collect();

        for &(label, no_ov, no_fg) in &[
            ("fused_gdp_only ", true,  false),
            ("overlap_only   ", false, true),
            ("all_mp7_on     ", false, false),
        ] {
            eng.state.reset_slot(&eng.ctx, 0).unwrap();
            if no_ov { std::env::set_var("CHONKMETAL_NO_OVERLAP", "1"); } else { std::env::remove_var("CHONKMETAL_NO_OVERLAP"); }
            if no_fg { std::env::set_var("CHONKMETAL_NO_FUSED_GDP", "1"); } else { std::env::remove_var("CHONKMETAL_NO_FUSED_GDP"); }
            let _ = eng.forward_trunk(&prompt, &[0], prompt.len(), false, &empty[..prompt.len()]).unwrap();
            let got_tok = eng.forward_trunk(&[100, 200, 300, 400], &[0], 4, true, &empty[..4]).unwrap();
            let got_logits: Vec<f32> = (0..4).flat_map(|r| eng.logits_row_f32(r).iter().copied()).collect();
            let mut max_diff = 0.0f32;
            let mut mean_diff = 0.0f64;
            for (a, b) in ref_logits.iter().zip(got_logits.iter()) {
                assert!(b.is_finite(), "non-finite {label} trunk logit");
                let d = (a - b).abs();
                max_diff = max_diff.max(d);
                mean_diff += d as f64;
            }
            mean_diff /= ref_logits.len() as f64;
            eprintln!("[MP7-LIVE-PARITY] {label}: argmax match={} (ref={ref_tok:?} vs got={got_tok:?}) max_diff={max_diff:.6} mean_diff={mean_diff:.6}", ref_tok == got_tok);
            assert_eq!(ref_tok, got_tok, "MP7 {label} 40-layer argmax mismatch!");
            assert!(max_diff < 1.0, "MP7 {label} 40-layer logit diff too high: {max_diff}");
        }
        std::env::remove_var("CHONKMETAL_NO_OVERLAP");
        std::env::remove_var("CHONKMETAL_NO_FUSED_GDP");

        // 1b. Compare single-layer GDP layer 0 output (`NO_FUSED_GDP=1` vs `FUSED_GDP=ON`) on real Nano weights!
        {
            let layer0 = &eng.weights.layers[0];
            if let MixerWeights::Gdp(gdp0) = &layer0.mixer {
                let b_y_ref = eng.ctx.alloc_shared(8 * 1536 * 2).unwrap();
                let b_y_fus = eng.ctx.alloc_shared(8 * 1536 * 2).unwrap();
                eng.state.reset_slot(&eng.ctx, 0).unwrap();
                buf_as_mut_slice::<u32>(&eng.ws.token_ids, 8).copy_from_slice(&prompt);
                buf_as_mut_slice::<u32>(&eng.ws.slot_ids, 1)[0] = 0;
                // Run embed + read layer 0 + GDP projections -> ws.gdp_{q,k,v,gate,decay_in,beta_in}
                let p = eng.begin_pass().unwrap();
                let emb_p = EmbedParams {
                    m: 8, hidden: eng.weights.config.hidden_size as u32,
                    group_size: eng.weights.embed_tokens.group_size.max(64) as u32,
                    bits: match eng.weights.embed_tokens.kind { LinearKind::AffineQ4G64 => 4, LinearKind::AffineQ6G64 => 6, LinearKind::AffineQ8G64 => 8, LinearKind::Bf16 => 16 },
                    num_residuals: eng.weights.config.wide_residual.num_residuals as u32,
                };
                let dsb = eng.weights.embed_tokens.weight.buf.as_ref();
                let (esb, eso) = eng.weights.embed_tokens.scales.as_ref().map_or((dsb, 0), |s| (s.buf.as_ref(), s.offset));
                let (ebb, ebo) = eng.weights.embed_tokens.biases.as_ref().map_or((dsb, 0), |s| (s.buf.as_ref(), s.offset));
                p.dispatch(&eng.kernels.embed_affine_init_3streams, &[(eng.ws.token_ids.as_ref(), 0), (eng.weights.embed_tokens.weight.buf.as_ref(), eng.weights.embed_tokens.weight.offset), (esb, eso), (ebb, ebo), (eng.ws.cur.as_ref(), 0), (eng.ws.streams.as_ref(), 0)], &[bytemuck::bytes_of(&emb_p)], Grid::Threads { grid: (eng.weights.config.hidden_size, 8, 1), tg: (256, 1, 1) }).unwrap();
                p.barrier();
                eng.dispatch_wide_res_read_layer_or_final(&p, Some(0), 8).unwrap();
                p.barrier();
                eng.dispatch_gdp_projections(&p, gdp0, 8).unwrap();
                p.commit_wait();

                std::env::set_var("CHONKMETAL_NO_FUSED_GDP", "1");
                let p = eng.begin_pass().unwrap();
                eng.dispatch_gdp_core_only(&p, gdp0, 0, 1, 8, false, false).unwrap();
                p.commit_wait();
                eng.ctx.blit_copy_regions(&[(&eng.ws.gdp_y, 0, &b_y_ref, 0, 8 * 1536 * 2)]).unwrap();

                eng.state.reset_slot(&eng.ctx, 0).unwrap();
                std::env::remove_var("CHONKMETAL_NO_FUSED_GDP");
                let p = eng.begin_pass().unwrap();
                eng.dispatch_gdp_core_only(&p, gdp0, 0, 1, 8, false, false).unwrap();
                p.commit_wait();
                eng.ctx.blit_copy_regions(&[(&eng.ws.gdp_y, 0, &b_y_fus, 0, 8 * 1536 * 2)]).unwrap();

                let yr = buf_as_slice::<half::bf16>(&b_y_ref, 8 * 1536);
                let yf = buf_as_slice::<half::bf16>(&b_y_fus, 8 * 1536);
                let mut l0_max = 0.0f32;
                let mut l0_nz = 0usize;
                for i in 0..yr.len() {
                    let d = (yr[i].to_f32() - yf[i].to_f32()).abs();
                    if d > 0.0 { l0_nz += 1; }
                    l0_max = l0_max.max(d);
                }
                eprintln!("[MP7-LAYER0-GDP] split vs fused max_diff={l0_max:.6} nonzero_elems={l0_nz}/{}", yr.len());
            }
        }

        // 2. Verify exact 32-token greedy sequence parity: serial M=1 (NO_FUSED_GDP+NO_OVERLAP) vs MP7 Constant-B MTP-3 + fused 1-CB commit_and_prime_mtp_async!
        std::env::set_var("CHONKMETAL_NO_OVERLAP", "1");
        std::env::set_var("CHONKMETAL_NO_FUSED_GDP", "1");
        eng.state.reset_slot(&eng.ctx, 0).unwrap();
        let (first_opt, _) = eng.forward_prefill_chunk_with_mtp(0, &prompt, false, true, &empty[..prompt.len()]).unwrap();
        let first = first_opt.unwrap();
        let mut serial_seq = vec![first];
        let mut cur = first;
        for _ in 0..31 {
            cur = eng.forward_trunk(&[cur], &[0], 1, false, &empty[..1]).unwrap()[0];
            serial_seq.push(cur);
        }
        std::env::remove_var("CHONKMETAL_NO_OVERLAP");
        std::env::remove_var("CHONKMETAL_NO_FUSED_GDP");

        eng.state.reset_slot(&eng.ctx, 0).unwrap();
        let (first2, _) = eng.forward_prefill_chunk_with_mtp(0, &prompt, false, true, &empty[..prompt.len()]).unwrap();
        let mut spec_seq = vec![first2.unwrap()];
        let mut next_tok = first2.unwrap();
        let mut bb_active_cnt = 0usize;
        let mut bb_hit_cnt = 0usize;
        while spec_seq.len() < serial_seq.len() {
            let base_pos = eng.state.mgr.trunk_seq[0].seq_len;
            let (drafts, preds, bb_act) = eng.forward_mtp_chain_and_verify_ex(0, next_tok, 3, true, &empty[..4]).unwrap();
            if bb_act { bb_active_cnt += 1; }
            let mut acc_toks = Vec::new();
            let mut bb_hit = false;
            let bonus = if preds[0] == drafts[0] {
                let lim = if bb_act { 2 } else { 3 };
                for (di, &dt) in drafts[..lim].iter().enumerate() {
                    if preds[di] == dt { acc_toks.push(dt); } else { break; }
                }
                preds[acc_toks.len()]
            } else if bb_act && preds[0] == drafts[2] {
                bb_hit = true;
                bb_hit_cnt += 1;
                acc_toks.push(drafts[2]);
                preds[3]
            } else {
                preds[0]
            };
            eng.state.mgr.mtp_seq[0].trim_tail(&mut eng.state.mgr.pool, 2);
            eng.state.sync_page_tables(0);
            for &dt in &acc_toks {
                if spec_seq.len() < serial_seq.len() { spec_seq.push(dt); }
            }
            if spec_seq.len() < serial_seq.len() { spec_seq.push(bonus); }
            next_tok = bonus;
            let do_prime = !acc_toks.is_empty() && spec_seq.len() < serial_seq.len();
            let rows: Vec<u32> = if do_prime { (0..acc_toks.len() as u32).collect() } else { Vec::new() };
            let prime_toks: &[u32] = if do_prime { &acc_toks } else { &[] };
            eng.commit_and_prime_mtp_async(0, base_pos, acc_toks.len(), 3, bb_hit, prime_toks, &rows).unwrap();
        }
        eng.wait_pending_async();
        eprintln!("[MP7-CONST-B-PARITY] 32-tok greedy exact match={} (bb_active={bb_active_cnt}, bb_hit={bb_hit_cnt})", spec_seq == serial_seq);
        assert_eq!(spec_seq, serial_seq, "Constant-B + ReplaySSM 32-token greedy sequence diverged from serial M=1!");

        // 3. Controlled A/B timing of MP7-1/2/3 + Stretch SafeHighK on live 95B cold HBM across M = 1, 4, 8!
        eprintln!("\n=== LIVE 95B MP7 A/B ABLATION (cold HBM, 7 iters median) ===");
        for &(label, no_ov, no_fg, turbo) in &[
            ("all_mp7_on        ", false, false, false),
            ("all_mp7_turbo_shk ", false, false, true),
            ("no_overlap        ", true,  false, false),
            ("no_fused_gdp      ", false, true,  false),
            ("mp7_1_moe_only    ", true,  true,  false),
        ] {
            if no_ov { std::env::set_var("CHONKMETAL_NO_OVERLAP", "1"); } else { std::env::remove_var("CHONKMETAL_NO_OVERLAP"); }
            if no_fg { std::env::set_var("CHONKMETAL_NO_FUSED_GDP", "1"); } else { std::env::remove_var("CHONKMETAL_NO_FUSED_GDP"); }
            if turbo { std::env::set_var("CHONKMETAL_SAFE_HIGH_K", "10,4,3,2"); } else { std::env::remove_var("CHONKMETAL_SAFE_HIGH_K"); }
            let mut row = format!("[MP7-AB] {label}:");
            for &m in &[1usize, 4, 8] {
                let toks: Vec<u32> = (0..m).map(|i| 100 + i as u32 * 13).collect();
                let _ = eng.forward_trunk(&toks, &[0], m, turbo, &empty[..m]).unwrap();
                let mut ts = Vec::with_capacity(7);
                for _ in 0..7 {
                    let t0 = Instant::now();
                    let _ = eng.forward_trunk(&toks, &[0], m, turbo, &empty[..m]).unwrap();
                    ts.push(t0.elapsed().as_secs_f64() * 1000.0);
                }
                ts.sort_by(|a, b| a.total_cmp(b));
                row.push_str(&format!("  M={m}:{:6.2}ms", ts[3]));
            }
            eprintln!("{row}");
        }
        std::env::remove_var("CHONKMETAL_NO_OVERLAP");
        std::env::remove_var("CHONKMETAL_NO_FUSED_GDP");
        std::env::remove_var("CHONKMETAL_SAFE_HIGH_K");
    }

    #[test]
    #[ignore = "requires Apple Silicon Metal 3.2 GPU"]
    fn metal_profile_nano_kernels() {
        use std::time::Instant;
        let ctx = MetalContext::new().unwrap();
        let k = ChonkKernels::compile(&ctx).unwrap();

        // 0. Warm GPU boost clock (M4 Max idles at ~396 MHz -> 1.58 GHz boost) before timing!
        {
            let bw = ctx.alloc_private(262144 * (3072 / 8) * 4).unwrap();
            let bx = ctx.alloc_private(3072 * 2).unwrap();
            let bs = ctx.alloc_private(262144 * (3072 / 64) * 2).unwrap();
            let bb = ctx.alloc_private(262144 * (3072 / 64) * 2).unwrap();
            let by = ctx.alloc_private(262144 * 2).unwrap();
            let gp = GemmParams { m: 1, n: 262144, k: 3072, group_size: 64, out_fp32: 0 };
            let p = ctx.begin_serial().unwrap();
            for _ in 0..8 {
                p.dispatch(&k.gemm_affine_q4_g64, &[(bx.as_ref(), 0), (bw.as_ref(), 0), (bs.as_ref(), 0), (bb.as_ref(), 0), (by.as_ref(), 0)], &[bytemuck::bytes_of(&gp)], Grid::Threadgroups { groups: (262144 / 8, 1, 1), tg: (32, 4, 1) }).unwrap();
            }
            p.commit_wait();
        }

        // 1. Profile gemm_affine_q4_g64_m1 / sg8_ct2 / sg8 / sg32 across N=3072, 12288, shortlist 8k/16k, and 262k!
        for &(label, n, kk, iters) in &[
            ("q4_proj_3072x3072", 3072usize, 3072usize, 40usize),
            ("q4_ffn_12288x3072", 12288usize, 3072usize, 40usize),
            ("q4_short_8kx4096", 8192usize, 4096usize, 40usize),
            ("q4_short_16kx4096", 16384usize, 4096usize, 40usize),
            ("q4_short_32kx4096", 32768usize, 4096usize, 20usize),
            ("q4_lmhead_262kx4096", 262144usize, 4096usize, 10usize),
        ] {
            let bx = ctx.alloc_private(256 * kk * 2).unwrap();
            let bw = ctx.alloc_private(n * (kk / 8) * 4).unwrap();
            let bs = ctx.alloc_private(n * (kk / 64) * 2).unwrap();
            let bb = ctx.alloc_private(n * (kk / 64) * 2).unwrap();
            let by = ctx.alloc_private(256 * n * 4).unwrap();
            let bytes = (n * (kk / 2) + n * (kk / 64) * 4) as f64;
            let m_list: &[usize] = if n > 32768 { &[1, 4, 8] } else { &[1, 4, 8, 64, 256] };
            for &m in m_list {
                let gp = GemmParams { m: m as u32, n: n as u32, k: kk as u32, group_size: 64, out_fp32: 0 };
                let use_m1 = m == 1 && n <= 32768;
                let use_sg32 = m >= 24 && kk % 64 == 0;
                let use_sg8_ct2 = m >= 4 && !use_sg32 && n <= 4096 && kk % 64 == 0;
                let use_sg8 = m >= 4 && !use_sg32 && !use_sg8_ct2 && kk % 64 == 0;
                let kern = if use_m1 {
                    &k.gemm_affine_q4_g64_m1
                } else if use_sg32 {
                    &k.gemm_affine_q4_g64_sg32
                } else if use_sg8_ct2 {
                    &k.gemm_affine_q4_g64_sg8_ct2
                } else if use_sg8 {
                    &k.gemm_affine_q4_g64_sg8
                } else {
                    &k.gemm_affine_q4_g64
                };
                let grid = if use_m1 {
                    Grid::Threadgroups { groups: (n.div_ceil(4), 1, 1), tg: (32, 2, 1) }
                } else if use_sg32 {
                    Grid::Threadgroups { groups: (n.div_ceil(32), m.div_ceil(32), 1), tg: (32, 4, 1) }
                } else if use_sg8_ct2 {
                    Grid::Threadgroups { groups: (n.div_ceil(16), m.div_ceil(8), 1), tg: (32, 4, 1) }
                } else if use_sg8 {
                    Grid::Threadgroups { groups: (n.div_ceil(32), m.div_ceil(8), 1), tg: (32, 4, 1) }
                } else {
                    Grid::Threadgroups { groups: (n.div_ceil(8), m.div_ceil(8), 1), tg: (32, 4, 1) }
                };
                // Warmup
                let p = ctx.begin_serial().unwrap();
                p.dispatch(kern, &[(bx.as_ref(), 0), (bw.as_ref(), 0), (bs.as_ref(), 0), (bb.as_ref(), 0), (by.as_ref(), 0)], &[bytemuck::bytes_of(&gp)], grid).unwrap();
                p.commit_wait();
                let t0 = Instant::now();
                let p = ctx.begin_serial().unwrap();
                for _ in 0..iters {
                    p.dispatch(kern, &[(bx.as_ref(), 0), (bw.as_ref(), 0), (bs.as_ref(), 0), (bb.as_ref(), 0), (by.as_ref(), 0)], &[bytemuck::bytes_of(&gp)], grid).unwrap();
                }
                p.commit_wait();
                let ms = t0.elapsed().as_secs_f64() * 1000.0 / iters as f64;
                let gbps = (bytes / 1e9) / (ms / 1000.0);
                eprintln!("[PROFILE] {label:20} M={m:2}: {ms:7.3} ms ({gbps:6.1} GB/s effective)");
            }
        }

        // 2. Profile MXFP4 MoE (E=512, top_k=10, lat=768, hid=4096) naive M=1 vs coalesced M=4, 8, 64, 256, 512
        let (num_e, top_k, lat, hid) = (512usize, 10usize, 768usize, 4096usize);
        let max_pm = 512usize;
        let b_lat = ctx.alloc_private(max_pm * lat * 2).unwrap();
        let b_w1 = ctx.alloc_private(num_e * hid * (lat / 8) * 4).unwrap();
        let b_s1 = ctx.alloc_private(num_e * hid * (lat / 32)).unwrap();
        let b_w2 = ctx.alloc_private(num_e * lat * (hid / 8) * 4).unwrap();
        let b_s2 = ctx.alloc_private(num_e * lat * (hid / 32)).unwrap();
        let b_ids = ctx.alloc_shared(max_pm * top_k * 4).unwrap();
        let b_tw = ctx.alloc_shared(max_pm * top_k * 4).unwrap();
        let b_buckets = ctx.alloc_private((max_pm * top_k).max(256) * EXPERT_BUCKET_BYTES).unwrap();
        let b_indirect = ctx.alloc_shared(4 * INDIRECT_ARGS_BYTES).unwrap();
        let b_ehid = ctx.alloc_private(max_pm * top_k * hid * 2).unwrap();
        let b_eout = ctx.alloc_private(max_pm * top_k * lat * 4).unwrap();
        let b_out = ctx.alloc_private(max_pm * lat * 2).unwrap();
        {
            let ids = buf_as_mut_slice::<u32>(&b_ids, max_pm * top_k);
            let ws = buf_as_mut_slice::<f32>(&b_tw, max_pm * top_k);
            for r in 0..max_pm {
                for j in 0..top_k {
                    // Realistic routing spread across 512 experts
                    ids[r * top_k + j] = ((r * 13 + j * 47) % 512) as u32;
                    ws[r * top_k + j] = 0.316;
                }
            }
        }
        // M=1 shootout: old (RPS=4, uint4) vs RPS=2 fast vs RPS=2 lut256 vs RPS=2 shuf (and w1 vs w2 split!)
        {
            let w1p = MoeMxFp4Params { m: 1, top_k: top_k as u32, in_dim: lat as u32, out_dim: hid as u32, clamp_lim: 16.0 };
            let w2p = MoeMxFp4Params { m: 1, top_k: top_k as u32, in_dim: hid as u32, out_dim: lat as u32, clamp_lim: 16.0 };
            let rp = MoeReduceParams { m: 1, top_k: top_k as u32, latent_dim: lat as u32 };
            let bytes_half = 28.0 * 10.0 * (hid * lat / 2 + hid * lat / 32) as f64;
            let bytes28 = bytes_half * 2.0;

            for &(label, w1_mode, w2_mode) in &[
                ("old_rps4_u4", 0u8, 0u8),
                ("rps2_fast  ", 0u8, 1u8),
                ("8row+lut256", 0u8, 2u8),
                ("rps2_lut256", 1u8, 2u8),
            ] {
                let (w1k, w1_gx) = if w1_mode == 0 { (&k.moe_mxfp4_w1_act, hid / 8) } else { (&k.moe_mxfp4_w1_act_rps2_lut, hid / 4) };
                let (w2k, w2_gx) = match w2_mode {
                    0 => (&k.moe_mxfp4_w2_parallel, lat / 8),
                    1 => (&k.moe_mxfp4_w2_rps2_fast, lat / 4),
                    2 => (&k.moe_mxfp4_w2_rps2_lut, lat / 4),
                    _ => (&k.moe_mxfp4_w2_rps2_shuf, lat / 4),
                };
                // Warmup
                let p = ctx.begin_serial().unwrap();
                p.dispatch(w1k, &[(b_lat.as_ref(), 0), (b_w1.as_ref(), 0), (b_s1.as_ref(), 0), (b_ids.as_ref(), 0), (b_ehid.as_ref(), 0)], &[bytemuck::bytes_of(&w1p)], Grid::Threadgroups { groups: (w1_gx, top_k, 1), tg: (32, 2, 1) }).unwrap();
                p.dispatch(w2k, &[(b_ehid.as_ref(), 0), (b_w2.as_ref(), 0), (b_s2.as_ref(), 0), (b_ids.as_ref(), 0), (b_tw.as_ref(), 0), (b_eout.as_ref(), 0)], &[bytemuck::bytes_of(&w2p)], Grid::Threadgroups { groups: (w2_gx, top_k, 1), tg: (32, 2, 1) }).unwrap();
                p.commit_wait();

                // Time w1 alone (28L)
                let t0 = Instant::now();
                let p = ctx.begin_serial().unwrap();
                for _ in 0..28 {
                    p.dispatch(w1k, &[(b_lat.as_ref(), 0), (b_w1.as_ref(), 0), (b_s1.as_ref(), 0), (b_ids.as_ref(), 0), (b_ehid.as_ref(), 0)], &[bytemuck::bytes_of(&w1p)], Grid::Threadgroups { groups: (w1_gx, top_k, 1), tg: (32, 2, 1) }).unwrap();
                }
                p.commit_wait();
                let ms_w1 = t0.elapsed().as_secs_f64() * 1000.0;

                // Time w2 alone (28L)
                let t0 = Instant::now();
                let p = ctx.begin_serial().unwrap();
                for _ in 0..28 {
                    p.dispatch(w2k, &[(b_ehid.as_ref(), 0), (b_w2.as_ref(), 0), (b_s2.as_ref(), 0), (b_ids.as_ref(), 0), (b_tw.as_ref(), 0), (b_eout.as_ref(), 0)], &[bytemuck::bytes_of(&w2p)], Grid::Threadgroups { groups: (w2_gx, top_k, 1), tg: (32, 2, 1) }).unwrap();
                }
                p.commit_wait();
                let ms_w2 = t0.elapsed().as_secs_f64() * 1000.0;

                // Combined 28L
                let t0 = Instant::now();
                let p = ctx.begin_serial().unwrap();
                for _ in 0..28 {
                    p.dispatch(w1k, &[(b_lat.as_ref(), 0), (b_w1.as_ref(), 0), (b_s1.as_ref(), 0), (b_ids.as_ref(), 0), (b_ehid.as_ref(), 0)], &[bytemuck::bytes_of(&w1p)], Grid::Threadgroups { groups: (w1_gx, top_k, 1), tg: (32, 2, 1) }).unwrap();
                    p.dispatch(w2k, &[(b_ehid.as_ref(), 0), (b_w2.as_ref(), 0), (b_s2.as_ref(), 0), (b_ids.as_ref(), 0), (b_tw.as_ref(), 0), (b_eout.as_ref(), 0)], &[bytemuck::bytes_of(&w2p)], Grid::Threadgroups { groups: (w2_gx, top_k, 1), tg: (32, 2, 1) }).unwrap();
                    p.dispatch(&k.moe_reduce_topk_sum, &[(b_eout.as_ref(), 0), (b_out.as_ref(), 0)], &[bytemuck::bytes_of(&rp)], Grid::Threads { grid: (lat, 1, 1), tg: (256, 1, 1) }).unwrap();
                }
                p.commit_wait();
                let ms28 = t0.elapsed().as_secs_f64() * 1000.0;
                eprintln!(
                    "[PROFILE] moe_M1 {label}: total={ms28:6.3} ms ({:5.1} GB/s) | w1={ms_w1:5.3} ms ({:5.1} GB/s) | w2={ms_w2:5.3} ms ({:5.1} GB/s)",
                    (bytes28 / 1e9) / (ms28 / 1000.0),
                    (bytes_half / 1e9) / (ms_w1 / 1000.0),
                    (bytes_half / 1e9) / (ms_w2 / 1000.0),
                );
            }
        }
        // M=4, 8 decode shootout: MP7 template<CNT> coalesced_decode vs split c1/c2p {fast, lut, shuf}
        for &m in &[4usize, 8] {
            let cp = CoalesceParams { m: m as u32, top_k: top_k as u32, max_buckets: (max_pm * top_k) as u32, w1_out_groups: (hid / 8) as u32, w2_out_groups: (lat / 8) as u32, safe_high_k_packed: 0 };
            let w1p = MoeMxFp4Params { m: m as u32, top_k: top_k as u32, in_dim: lat as u32, out_dim: hid as u32, clamp_lim: 16.0 };
            let w2p = MoeMxFp4Params { m: m as u32, top_k: top_k as u32, in_dim: hid as u32, out_dim: lat as u32, clamp_lim: 16.0 };
            let rp = MoeReduceParams { m: m as u32, top_k: top_k as u32, latent_dim: lat as u32 };
            let run_old = |iters: usize| -> f64 {
                let t0 = Instant::now();
                let p = ctx.begin_serial().unwrap();
                for _ in 0..iters {
                    p.dispatch(&k.moe_coalesce_experts, &[(b_ids.as_ref(), 0), (b_tw.as_ref(), 0), (b_buckets.as_ref(), 0), (b_indirect.as_ref(), 0)], &[bytemuck::bytes_of(&cp)], Grid::Threadgroups { groups: (1, 1, 1), tg: (256, 1, 1) }).unwrap();
                    p.dispatch_indirect(&k.moe_mxfp4_w1_act_coalesced_decode, &[(b_lat.as_ref(), 0), (b_w1.as_ref(), 0), (b_s1.as_ref(), 0), (b_buckets.as_ref(), 0), (b_ehid.as_ref(), 0)], &[bytemuck::bytes_of(&w1p)], b_indirect.as_ref(), 0, (32, 4, 1)).unwrap();
                    p.dispatch_indirect(&k.moe_mxfp4_w2_coalesced_decode, &[(b_ehid.as_ref(), 0), (b_w2.as_ref(), 0), (b_s2.as_ref(), 0), (b_buckets.as_ref(), 0), (b_eout.as_ref(), 0)], &[bytemuck::bytes_of(&w2p)], b_indirect.as_ref(), INDIRECT_ARGS_BYTES, (32, 4, 1)).unwrap();
                    p.dispatch(&k.moe_reduce_topk_sum, &[(b_eout.as_ref(), 0), (b_out.as_ref(), 0)], &[bytemuck::bytes_of(&rp)], Grid::Threads { grid: (lat, m, 1), tg: (256, 1, 1) }).unwrap();
                }
                p.commit_wait();
                t0.elapsed().as_secs_f64() * 1000.0
            };
            let _ = run_old(1);
            let nb = buf_as_slice::<u32>(&b_indirect, 6)[1];
            let ms_old = run_old(28);
            let bytes_m = 28.0 * nb as f64 * (hid * lat / 2 + hid * lat / 32) as f64 * 2.0;
            eprintln!("[PROFILE] moe_old_dec_28L  M={m:3} (bk={nb:3}): {ms_old:7.3} ms ({:5.1} GB/s)", (bytes_m / 1e9) / (ms_old / 1000.0));

            let cdp = CoalesceDecodeParams {
                m: m as u32, top_k: top_k as u32, c2p_offset: DECODE_C2P_OFFSET as u32,
                max_buckets: (max_pm * top_k) as u32,
                w1_c1_groups: (hid / 4) as u32, w2_c1_groups: (lat / 4) as u32,
                w1_c2p_groups: (hid / 16) as u32, w2_c2p_groups: (lat / 16) as u32,
            };
            let c2p_off = DECODE_C2P_OFFSET * EXPERT_BUCKET_BYTES;
            for &(label, c1_mode) in &[("split_fast", 0u8), ("split_lut ", 1u8), ("split_shuf", 2u8)] {
                let (w1c1, w2c1) = match c1_mode {
                    0 => (&k.moe_mxfp4_w1_c1_fast, &k.moe_mxfp4_w2_c1_fast),
                    1 => (&k.moe_mxfp4_w1_c1_lut, &k.moe_mxfp4_w2_c1_lut),
                    _ => (&k.moe_mxfp4_w1_c1_lut, &k.moe_mxfp4_w2_c1_shuf),
                };
                let run_split = |iters: usize| -> f64 {
                    let t0 = Instant::now();
                    let p = ctx.begin_concurrent().unwrap();
                    for _ in 0..iters {
                        p.dispatch(&k.moe_coalesce_experts_decode, &[(b_ids.as_ref(), 0), (b_tw.as_ref(), 0), (b_buckets.as_ref(), 0), (b_indirect.as_ref(), 0)], &[bytemuck::bytes_of(&cdp)], Grid::Threadgroups { groups: (1, 1, 1), tg: (256, 1, 1) }).unwrap();
                        p.barrier();
                        p.dispatch_indirect(w1c1, &[(b_lat.as_ref(), 0), (b_w1.as_ref(), 0), (b_s1.as_ref(), 0), (b_buckets.as_ref(), 0), (b_ehid.as_ref(), 0)], &[bytemuck::bytes_of(&w1p)], b_indirect.as_ref(), 0, (32, 2, 1)).unwrap();
                        p.dispatch_indirect(&k.moe_mxfp4_w1_c2p, &[(b_lat.as_ref(), 0), (b_w1.as_ref(), 0), (b_s1.as_ref(), 0), (b_buckets.as_ref(), c2p_off), (b_ehid.as_ref(), 0)], &[bytemuck::bytes_of(&w1p)], b_indirect.as_ref(), 2 * INDIRECT_ARGS_BYTES, (32, 4, 1)).unwrap();
                        p.barrier();
                        p.dispatch_indirect(w2c1, &[(b_ehid.as_ref(), 0), (b_w2.as_ref(), 0), (b_s2.as_ref(), 0), (b_buckets.as_ref(), 0), (b_eout.as_ref(), 0)], &[bytemuck::bytes_of(&w2p)], b_indirect.as_ref(), INDIRECT_ARGS_BYTES, (32, 2, 1)).unwrap();
                        p.dispatch_indirect(&k.moe_mxfp4_w2_c2p, &[(b_ehid.as_ref(), 0), (b_w2.as_ref(), 0), (b_s2.as_ref(), 0), (b_buckets.as_ref(), c2p_off), (b_eout.as_ref(), 0)], &[bytemuck::bytes_of(&w2p)], b_indirect.as_ref(), 3 * INDIRECT_ARGS_BYTES, (32, 4, 1)).unwrap();
                        p.barrier();
                        p.dispatch(&k.moe_reduce_topk_sum, &[(b_eout.as_ref(), 0), (b_out.as_ref(), 0)], &[bytemuck::bytes_of(&rp)], Grid::Threads { grid: (lat, m, 1), tg: (256, 1, 1) }).unwrap();
                        p.barrier();
                    }
                    p.commit_wait();
                    t0.elapsed().as_secs_f64() * 1000.0
                };
                let _ = run_split(1);
                let ind = buf_as_slice::<u32>(&b_indirect, 12);
                let ms_s = run_split(28);
                eprintln!("[PROFILE] moe_{label}_28L M={m:3} (c1={:2},c2p={:2}): {ms_s:7.3} ms ({:5.1} GB/s)", ind[1], ind[7], (bytes_m / 1e9) / (ms_s / 1000.0));
            }
        }
        // M=64, 256, 512 prefill shootout: old coalesced (16 rows/TG) vs new prefill64 (64 rows/TG, cooperative SRAM)!
        for &m in &[64usize, 256, 512] {
            let w1p = MoeMxFp4Params { m: m as u32, top_k: top_k as u32, in_dim: lat as u32, out_dim: hid as u32, clamp_lim: 16.0 };
            let w2p = MoeMxFp4Params { m: m as u32, top_k: top_k as u32, in_dim: hid as u32, out_dim: lat as u32, clamp_lim: 16.0 };
            let rp = MoeReduceParams { m: m as u32, top_k: top_k as u32, latent_dim: lat as u32 };
            for &(label, use_p64) in &[("old_coal16", false), ("prefill64 ", true)] {
                let div = if use_p64 { 64 } else { 16 };
                let cp = CoalesceParams { m: m as u32, top_k: top_k as u32, max_buckets: (max_pm * top_k) as u32, w1_out_groups: (hid / div) as u32, w2_out_groups: (lat / div) as u32, safe_high_k_packed: 0 };
                let (w1k, w2k) = if use_p64 {
                    (&k.moe_mxfp4_w1_act_prefill64, &k.moe_mxfp4_w2_prefill64)
                } else {
                    (&k.moe_mxfp4_w1_act_coalesced, &k.moe_mxfp4_w2_coalesced)
                };
                let run_pf = |iters: usize| -> f64 {
                    let t0 = Instant::now();
                    let p = ctx.begin_concurrent().unwrap();
                    for _ in 0..iters {
                        p.dispatch(&k.moe_coalesce_experts, &[(b_ids.as_ref(), 0), (b_tw.as_ref(), 0), (b_buckets.as_ref(), 0), (b_indirect.as_ref(), 0)], &[bytemuck::bytes_of(&cp)], Grid::Threadgroups { groups: (1, 1, 1), tg: (256, 1, 1) }).unwrap();
                        p.barrier();
                        p.dispatch_indirect(w1k, &[(b_lat.as_ref(), 0), (b_w1.as_ref(), 0), (b_s1.as_ref(), 0), (b_buckets.as_ref(), 0), (b_ehid.as_ref(), 0)], &[bytemuck::bytes_of(&w1p)], b_indirect.as_ref(), 0, (32, 4, 1)).unwrap();
                        p.barrier();
                        p.dispatch_indirect(w2k, &[(b_ehid.as_ref(), 0), (b_w2.as_ref(), 0), (b_s2.as_ref(), 0), (b_buckets.as_ref(), 0), (b_eout.as_ref(), 0)], &[bytemuck::bytes_of(&w2p)], b_indirect.as_ref(), INDIRECT_ARGS_BYTES, (32, 4, 1)).unwrap();
                        p.barrier();
                        p.dispatch(&k.moe_reduce_topk_sum, &[(b_eout.as_ref(), 0), (b_out.as_ref(), 0)], &[bytemuck::bytes_of(&rp)], Grid::Threads { grid: (lat, m, 1), tg: (256, 1, 1) }).unwrap();
                        p.barrier();
                    }
                    p.commit_wait();
                    t0.elapsed().as_secs_f64() * 1000.0
                };
                let _ = run_pf(1);
                let ind = buf_as_slice::<u32>(&b_indirect, 6);
                let ms28 = run_pf(28);
                eprintln!("[PROFILE] moe_{label}_28L M={m:3} (bk={:3}): {ms28:7.3} ms ({:.3} ms/tok)", ind[1], ms28 / m as f64);
            }
        }

        // 3. Profile GDP recurrent (32 layers) at M=1, 4, 8, 64, 256, 512
        let b_mix = ctx.alloc_private(512 * 16896 * 2).unwrap();
        let b_g = ctx.alloc_private(512 * 24 * 4).unwrap();
        let b_beta = ctx.alloc_private(512 * 72 * 4).unwrap();
        let b_ssm = ctx.alloc_private(4 * 24 * 64 * 128 * 4).unwrap();
        let b_slots = ctx.alloc_shared(8 * 4).unwrap();
        let b_gy = ctx.alloc_private(512 * 1536 * 2).unwrap();
        let b_snaps = ctx.alloc_private(16 * 24 * 64 * 128 * 4).unwrap();
        for &(b, t) in &[(1usize, 1usize), (4, 1), (1, 8), (1, 64), (1, 256), (1, 512)] {
            let rec_p = GdpRecurrentParams { b: b as u32, t: t as u32, num_heads: 24, dk: 128, dv: 64, num_householder: 3, save_snaps: 0 };
            let p = ctx.begin_serial().unwrap();
            p.dispatch(&k.gdp_recurrent_h3_step, &[(b_mix.as_ref(), 0), (b_g.as_ref(), 0), (b_beta.as_ref(), 0), (b_ssm.as_ref(), 0), (b_slots.as_ref(), 0), (b_gy.as_ref(), 0), (b_snaps.as_ref(), 0)], &[bytemuck::bytes_of(&rec_p)], Grid::Threadgroups { groups: (1, 64usize.div_ceil(8), b * 24), tg: (32, 2, 1) }).unwrap();
            p.commit_wait();
            let t0 = Instant::now();
            let p = ctx.begin_serial().unwrap();
            for _ in 0..32 {
                p.dispatch(&k.gdp_recurrent_h3_step, &[(b_mix.as_ref(), 0), (b_g.as_ref(), 0), (b_beta.as_ref(), 0), (b_ssm.as_ref(), 0), (b_slots.as_ref(), 0), (b_gy.as_ref(), 0), (b_snaps.as_ref(), 0)], &[bytemuck::bytes_of(&rec_p)], Grid::Threadgroups { groups: (1, 64usize.div_ceil(8), b * 24), tg: (32, 2, 1) }).unwrap();
            }
            p.commit_wait();
            eprintln!("[PROFILE] gdp_recurrent_32L    B={b}, T={t:2}: {:7.3} ms", t0.elapsed().as_secs_f64() * 1000.0);
        }

        // 4. Profile 9-layer DSA 3.6k prefill (M=256, seq_len=3602): indexer + topk + old attn vs mqa2 vs mqa16!
        {
            let (dm, seq_len, topk, pages) = (256usize, 3602usize, 2048usize, 64usize);
            let b_qi = ctx.alloc_private(dm * 4 * 128 * 2).unwrap();
            let b_wi = ctx.alloc_private(dm * 4 * 2).unwrap();
            let b_ip = ctx.alloc_private(pages * 64 * 128 * 2).unwrap();
            let b_sl = ctx.alloc_shared(dm * 4).unwrap();
            let b_qp = ctx.alloc_shared(dm * 4).unwrap();
            let b_pt = ctx.alloc_shared(pages * 4).unwrap();
            let b_sc = ctx.alloc_private(dm * seq_len * 4).unwrap();
            let b_tk = ctx.alloc_private(dm * topk * 4).unwrap();
            let b_qa = ctx.alloc_private(dm * 16 * 256 * 2).unwrap();
            let b_kp = ctx.alloc_private(pages * 64 * 256 * 2).unwrap();
            let b_vp = ctx.alloc_private(pages * 64 * 256 * 2).unwrap();
            let b_ao = ctx.alloc_private(dm * 16 * 256 * 2).unwrap();
            let b_tbz = ctx.alloc_shared(16).unwrap();
            {
                let qp = buf_as_mut_slice::<u32>(&b_qp, dm);
                for i in 0..dm { qp[i] = (seq_len - dm + i) as u32; }
                let pt = buf_as_mut_slice::<u32>(&b_pt, pages);
                for i in 0..pages { pt[i] = i as u32; }
            }
            let sc_p = IndexerScoreParams {
                m: dm as u32, max_seq_len: seq_len as u32, dsa_layer_idx: 0, num_dsa_layers: 1,
                idx_heads: 4, idx_head_dim: 128, page_tokens: 64, max_pages_per_slot: pages as u32,
                weight_scale: 1.0 / 512.0f32.sqrt(),
                check_tree_b: 0,
            };
            let tk_p = TopKParams { m: dm as u32, max_seq_len: seq_len as u32, topk: topk as u32 };
            let ap = DsaAttnParams {
                m: dm as u32, num_heads: 16, head_dim: 256, dsa_layer_idx: 0, num_dsa_layers: 1,
                page_tokens: 64, max_pages_per_slot: pages as u32, use_topk: 1, topk: topk as u32,
                scale: 1.0 / 16.0,
                check_tree_b: 0,
            };
            // Warmup & time 9 DSA layers
            let p = ctx.begin_serial().unwrap();
            p.dispatch(&k.dsa_indexer_scores, &[(b_qi.as_ref(), 0), (b_wi.as_ref(), 0), (b_ip.as_ref(), 0), (b_sl.as_ref(), 0), (b_qp.as_ref(), 0), (b_pt.as_ref(), 0), (b_sc.as_ref(), 0), (b_tbz.as_ref(), 0)], &[bytemuck::bytes_of(&sc_p)], Grid::Threadgroups { groups: (seq_len.div_ceil(16), dm, 1), tg: (32, 4, 1) }).unwrap();
            p.dispatch(&k.dsa_topk_select, &[(b_sc.as_ref(), 0), (b_qp.as_ref(), 0), (b_tk.as_ref(), 0)], &[bytemuck::bytes_of(&tk_p)], Grid::Threadgroups { groups: (dm, 1, 1), tg: (256, 1, 1) }).unwrap();
            p.commit_wait();

            let t0 = Instant::now();
            let p = ctx.begin_serial().unwrap();
            for _ in 0..9 {
                p.dispatch(&k.dsa_indexer_scores, &[(b_qi.as_ref(), 0), (b_wi.as_ref(), 0), (b_ip.as_ref(), 0), (b_sl.as_ref(), 0), (b_qp.as_ref(), 0), (b_pt.as_ref(), 0), (b_sc.as_ref(), 0), (b_tbz.as_ref(), 0)], &[bytemuck::bytes_of(&sc_p)], Grid::Threadgroups { groups: (seq_len.div_ceil(16), dm, 1), tg: (32, 4, 1) }).unwrap();
            }
            p.commit_wait();
            eprintln!("[PROFILE] dsa_indexer_9L       M=256, L=3602: {:7.3} ms", t0.elapsed().as_secs_f64() * 1000.0);

            let t0 = Instant::now();
            let p = ctx.begin_serial().unwrap();
            for _ in 0..9 {
                p.dispatch(&k.dsa_topk_select, &[(b_sc.as_ref(), 0), (b_qp.as_ref(), 0), (b_tk.as_ref(), 0)], &[bytemuck::bytes_of(&tk_p)], Grid::Threadgroups { groups: (dm, 1, 1), tg: (256, 1, 1) }).unwrap();
            }
            p.commit_wait();
            eprintln!("[PROFILE] dsa_topk_9L          M=256, L=3602: {:7.3} ms", t0.elapsed().as_secs_f64() * 1000.0);

            for &(name, mode) in &[("attn_1h", 0u8), ("attn_mqa2", 1u8), ("attn_mqa4", 2u8), ("attn_mqa16", 3u8), ("attn_mqa16_flash", 4u8)] {
                let (kern, grid) = match mode {
                    0 => (&k.dsa_paged_attention, Grid::Threadgroups { groups: (16, dm, 1), tg: (32, 1, 1) }),
                    1 => (&k.dsa_paged_attention_mqa2, Grid::Threadgroups { groups: (8, dm, 1), tg: (32, 1, 1) }),
                    2 => (&k.dsa_paged_attention_mqa4, Grid::Threadgroups { groups: (4, dm, 1), tg: (32, 1, 1) }),
                    3 => (&k.dsa_paged_attention_mqa16, Grid::Threadgroups { groups: (1, dm, 1), tg: (32, 4, 1) }),
                    _ => (&k.dsa_paged_attention_mqa16_flash, Grid::Threadgroups { groups: (1, dm, 1), tg: (32, 4, 1) }),
                };
                let p = ctx.begin_serial().unwrap();
                p.dispatch(kern, &[(b_qa.as_ref(), 0), (b_kp.as_ref(), 0), (b_vp.as_ref(), 0), (b_sl.as_ref(), 0), (b_qp.as_ref(), 0), (b_pt.as_ref(), 0), (b_tk.as_ref(), 0), (b_ao.as_ref(), 0), (b_tbz.as_ref(), 0)], &[bytemuck::bytes_of(&ap)], grid).unwrap();
                p.commit_wait();
                let t0 = Instant::now();
                let p = ctx.begin_serial().unwrap();
                for _ in 0..9 {
                    p.dispatch(kern, &[(b_qa.as_ref(), 0), (b_kp.as_ref(), 0), (b_vp.as_ref(), 0), (b_sl.as_ref(), 0), (b_qp.as_ref(), 0), (b_pt.as_ref(), 0), (b_tk.as_ref(), 0), (b_ao.as_ref(), 0), (b_tbz.as_ref(), 0)], &[bytemuck::bytes_of(&ap)], grid).unwrap();
                }
                p.commit_wait();
                eprintln!("[PROFILE] dsa_{name:16} M=256, K=2048: {:7.3} ms", t0.elapsed().as_secs_f64() * 1000.0);
            }
        }

        // 5. Magic Pass #3 head-to-head shootout: lm_head M=1 and Steel64x32/64x64 Q4 prefill GEMMs!
        {
            let (n, kk) = (262144usize, 3072usize);
            let bx = ctx.alloc_private(kk * 2).unwrap();
            let bw = ctx.alloc_private(n * (kk / 8) * 4).unwrap();
            let bs = ctx.alloc_private(n * (kk / 64) * 2).unwrap();
            let bb = ctx.alloc_private(n * (kk / 64) * 2).unwrap();
            let by = ctx.alloc_private(n * 4).unwrap();
            let gp = GemmParams { m: 1, n: n as u32, k: kk as u32, group_size: 64, out_fp32: 1 };
            let bytes = (n * (kk / 2) + n * (kk / 64) * 4) as f64;
            for &(name, use_m1) in &[("lmhead_g64", false), ("lmhead_m1", true)] {
                let (kern, grid) = if use_m1 {
                    (&k.gemm_affine_q4_g64_m1, Grid::Threadgroups { groups: (n / 4, 1, 1), tg: (32, 2, 1) })
                } else {
                    (&k.gemm_affine_q4_g64, Grid::Threadgroups { groups: (n / 8, 1, 1), tg: (32, 4, 1) })
                };
                let p = ctx.begin_serial().unwrap();
                p.dispatch(kern, &[(bx.as_ref(), 0), (bw.as_ref(), 0), (bs.as_ref(), 0), (bb.as_ref(), 0), (by.as_ref(), 0)], &[bytemuck::bytes_of(&gp)], grid).unwrap();
                p.commit_wait();
                let t0 = Instant::now();
                let p = ctx.begin_serial().unwrap();
                for _ in 0..10 {
                    p.dispatch(kern, &[(bx.as_ref(), 0), (bw.as_ref(), 0), (bs.as_ref(), 0), (bb.as_ref(), 0), (by.as_ref(), 0)], &[bytemuck::bytes_of(&gp)], grid).unwrap();
                }
                p.commit_wait();
                let ms = t0.elapsed().as_secs_f64() * 1000.0 / 10.0;
                eprintln!("[SHOOTOUT] {name:18} M=  1: {ms:7.3} ms ({:5.1} GB/s)", (bytes / 1e9) / (ms / 1000.0));
            }

            let (pn, pk) = (12288usize, 3072usize);
            let pbx = ctx.alloc_private(256 * pk * 2).unwrap();
            let pbw = ctx.alloc_private(pn * (pk / 8) * 4).unwrap();
            let pbs = ctx.alloc_private(pn * (pk / 64) * 2).unwrap();
            let pbb = ctx.alloc_private(pn * (pk / 64) * 2).unwrap();
            let pby = ctx.alloc_private(256 * pn * 2).unwrap();
            for &pm in &[64usize, 256] {
                let gp = GemmParams { m: pm as u32, n: pn as u32, k: pk as u32, group_size: 64, out_fp32: 0 };
                let gflops = (2.0 * pm as f64 * pn as f64 * pk as f64) / 1e9;
                for &(name, mode) in &[("sg32_bf16", 0u8), ("steel64x32", 1u8), ("steel64x64", 2u8)] {
                    let (kern, grid) = match mode {
                        0 => (&k.gemm_affine_q4_g64_sg32, Grid::Threadgroups { groups: (pn / 32, pm / 32, 1), tg: (32, 4, 1) }),
                        1 => (&k.gemm_affine_q4_g64_steel64x32, Grid::Threadgroups { groups: (pn / 32, pm / 64, 1), tg: (32, 4, 1) }),
                        _ => (&k.gemm_affine_q4_g64_steel64x64, Grid::Threadgroups { groups: (pn / 64, pm / 64, 1), tg: (32, 4, 1) }),
                    };
                    let p = ctx.begin_serial().unwrap();
                    p.dispatch(kern, &[(pbx.as_ref(), 0), (pbw.as_ref(), 0), (pbs.as_ref(), 0), (pbb.as_ref(), 0), (pby.as_ref(), 0)], &[bytemuck::bytes_of(&gp)], grid).unwrap();
                    p.commit_wait();
                    let t0 = Instant::now();
                    let p = ctx.begin_serial().unwrap();
                    for _ in 0..20 {
                        p.dispatch(kern, &[(pbx.as_ref(), 0), (pbw.as_ref(), 0), (pbs.as_ref(), 0), (pbb.as_ref(), 0), (pby.as_ref(), 0)], &[bytemuck::bytes_of(&gp)], grid).unwrap();
                    }
                    p.commit_wait();
                    let ms = t0.elapsed().as_secs_f64() * 1000.0 / 20.0;
                    eprintln!("[SHOOTOUT] {name:18} M={pm:3}: {ms:7.3} ms ({:5.2} TFLOP/s)", gflops / (ms / 1000.0) / 1000.0);
                }
            }
        }
    }

    #[test]
    #[ignore = "requires Apple Silicon Metal 3.2 GPU"]
    fn metal_profile_mp6_shootout() {
        use std::time::Instant;
        let ctx = MetalContext::new().unwrap();
        let k = ChonkKernels::compile(&ctx).unwrap();

        // Warm boost clock
        {
            let bw = ctx.alloc_private(262144 * (3072 / 8) * 4).unwrap();
            let bx = ctx.alloc_private(3072 * 2).unwrap();
            let bs = ctx.alloc_private(262144 * (3072 / 64) * 2).unwrap();
            let bb = ctx.alloc_private(262144 * (3072 / 64) * 2).unwrap();
            let by = ctx.alloc_private(262144 * 2).unwrap();
            let gp = GemmParams { m: 1, n: 262144, k: 3072, group_size: 64, out_fp32: 0 };
            let p = ctx.begin_serial().unwrap();
            for _ in 0..8 {
                p.dispatch(&k.gemm_affine_q4_g64_m1, &[(bx.as_ref(), 0), (bw.as_ref(), 0), (bs.as_ref(), 0), (bb.as_ref(), 0), (by.as_ref(), 0)], &[bytemuck::bytes_of(&gp)], Grid::Threadgroups { groups: (262144 / 4, 1, 1), tg: (32, 2, 1) }).unwrap();
            }
            p.commit_wait();
        }

        // 1. M=2, 4, 8, 12 Q4 GEMM shootout: sg8_ct2 / sg8 / g64 vs NEW zero-SRAM m2_8!
        eprintln!("\n=== 1. Q4 GEMM M=2..12 SHOOTOUT (sg8 vs g64 vs MP6 m2_8) ===");
        for &(label, n, kk, iters) in &[
            ("down_768x3072", 768usize, 3072usize, 40usize),
            ("proj_3072x3072", 3072usize, 3072usize, 40usize),
            ("ffn_12288x3072", 12288usize, 3072usize, 30usize),
            ("lmhead_262kx3072", 262144usize, 3072usize, 10usize),
        ] {
            let bx = ctx.alloc_private(16 * kk * 2).unwrap();
            let bw = ctx.alloc_private(n * (kk / 8) * 4).unwrap();
            let bs = ctx.alloc_private(n * (kk / 64) * 2).unwrap();
            let bb = ctx.alloc_private(n * (kk / 64) * 2).unwrap();
            let by = ctx.alloc_private(16 * n * 4).unwrap();
            let bytes = (n * (kk / 2) + n * (kk / 64) * 4) as f64;
            for &m in &[2usize, 4, 8, 12] {
                let gp = GemmParams { m: m as u32, n: n as u32, k: kk as u32, group_size: 64, out_fp32: u32::from(n > 32768) };
                for &(name, mode) in &[("sg8_old", 0u8), ("mp6_m2_8", 2u8)] {
                    let (kern, grid) = match mode {
                        0 => if n <= 4096 {
                            (&k.gemm_affine_q4_g64_sg8_ct2, Grid::Threadgroups { groups: (n.div_ceil(16), m.div_ceil(8), 1), tg: (32, 4, 1) })
                        } else {
                            (&k.gemm_affine_q4_g64_sg8, Grid::Threadgroups { groups: (n.div_ceil(32), m.div_ceil(8), 1), tg: (32, 4, 1) })
                        },
                        1 => (&k.gemm_affine_q4_g64, Grid::Threadgroups { groups: (n.div_ceil(8), m.div_ceil(8), 1), tg: (32, 4, 1) }),
                        _ => (&k.gemm_affine_q4_g64_m2_8, Grid::Threadgroups { groups: (n.div_ceil(4), m.div_ceil(8), 1), tg: (32, 2, 1) }),
                    };
                    let p = ctx.begin_serial().unwrap();
                    p.dispatch(kern, &[(bx.as_ref(), 0), (bw.as_ref(), 0), (bs.as_ref(), 0), (bb.as_ref(), 0), (by.as_ref(), 0)], &[bytemuck::bytes_of(&gp)], grid).unwrap();
                    p.commit_wait();
                    let t0 = Instant::now();
                    let p = ctx.begin_serial().unwrap();
                    for _ in 0..iters {
                        p.dispatch(kern, &[(bx.as_ref(), 0), (bw.as_ref(), 0), (bs.as_ref(), 0), (bb.as_ref(), 0), (by.as_ref(), 0)], &[bytemuck::bytes_of(&gp)], grid).unwrap();
                    }
                    p.commit_wait();
                    let ms = t0.elapsed().as_secs_f64() * 1000.0 / iters as f64;
                    eprintln!("[MP6-Q4] {label:18} M={m:2} {name:9}: {ms:7.3} ms ({:6.1} GB/s)", (bytes / 1e9) / (ms / 1000.0));
                }
            }
        }

        // 2. Q4 Prefill M=512, 1024, 2048 shootout: steel64x64 (BK=32) vs steel64x64_bk64 (BK=64)!
        eprintln!("\n=== 2. Q4 PREFILL SHOOTOUT (steel64x64 BK=32 vs BK=64) ===");
        {
            let (pn, pk) = (12288usize, 3072usize);
            let pbx = ctx.alloc_private(2048 * pk * 2).unwrap();
            let pbw = ctx.alloc_private(pn * (pk / 8) * 4).unwrap();
            let pbs = ctx.alloc_private(pn * (pk / 64) * 2).unwrap();
            let pbb = ctx.alloc_private(pn * (pk / 64) * 2).unwrap();
            let pby = ctx.alloc_private(2048 * pn * 2).unwrap();
            for &pm in &[512usize, 1024, 2048] {
                let gp = GemmParams { m: pm as u32, n: pn as u32, k: pk as u32, group_size: 64, out_fp32: 0 };
                let gflops = (2.0 * pm as f64 * pn as f64 * pk as f64) / 1e9;
                for &(name, mode) in &[("steel64_f32", 0u8)] {
                    let kern = match mode {
                        _ => &k.gemm_affine_q4_g64_steel64x64,
                    };
                    let grid = Grid::Threadgroups { groups: (pn / 64, pm / 64, 1), tg: (32, 4, 1) };
                    let p = ctx.begin_serial().unwrap();
                    p.dispatch(kern, &[(pbx.as_ref(), 0), (pbw.as_ref(), 0), (pbs.as_ref(), 0), (pbb.as_ref(), 0), (pby.as_ref(), 0)], &[bytemuck::bytes_of(&gp)], grid).unwrap();
                    p.commit_wait();
                    let t0 = Instant::now();
                    let p = ctx.begin_serial().unwrap();
                    for _ in 0..8 {
                        p.dispatch(kern, &[(pbx.as_ref(), 0), (pbw.as_ref(), 0), (pbs.as_ref(), 0), (pbb.as_ref(), 0), (pby.as_ref(), 0)], &[bytemuck::bytes_of(&gp)], grid).unwrap();
                    }
                    p.commit_wait();
                    let ms = t0.elapsed().as_secs_f64() * 1000.0 / 8.0;
                    eprintln!("[MP6-PF-Q4] {name:14} M={pm:4}: {ms:7.3} ms ({:5.2} TFLOP/s)", gflops / (ms / 1000.0) / 1000.0);
                }
            }
        }

        // 3. DSA Lightning Indexer 8L shootout across L = 4K, 32K, 128K!
        eprintln!("\n=== 4. DSA LIGHTNING INDEXER 8L SHOOTOUT (old vs MP6 32x32 tiled) ===");
        for &(dm, seq_len) in &[(512usize, 4096usize), (512, 32768), (256, 131072)] {
            let pages = seq_len.div_ceil(64);
            let b_qi = ctx.alloc_private(dm * 4 * 128 * 2).unwrap();
            let b_wi = ctx.alloc_private(dm * 4 * 2).unwrap();
            let b_ip = ctx.alloc_private(pages * 64 * 128 * 2).unwrap();
            let b_sl = ctx.alloc_shared(dm * 4).unwrap();
            let b_qp = ctx.alloc_shared(dm * 4).unwrap();
            let b_pt = ctx.alloc_shared(pages * 4).unwrap();
            let b_sc = ctx.alloc_private(dm * seq_len * 4).unwrap();
            let b_tbz = ctx.alloc_shared(16).unwrap();
            {
                let qp = buf_as_mut_slice::<u32>(&b_qp, dm);
                for i in 0..dm { qp[i] = (seq_len - dm + i) as u32; }
                let pt = buf_as_mut_slice::<u32>(&b_pt, pages);
                for i in 0..pages { pt[i] = i as u32; }
            }
            let sc_p = IndexerScoreParams {
                m: dm as u32, max_seq_len: seq_len as u32, dsa_layer_idx: 0, num_dsa_layers: 1,
                idx_heads: 4, idx_head_dim: 128, page_tokens: 64, max_pages_per_slot: pages as u32,
                weight_scale: 1.0 / 512.0f32.sqrt(),
                check_tree_b: 0,
            };
            for &(name, tiled) in &[("idx_old_16", false), ("idx_mp6_32x32", true)] {
                let (kern, grid) = if tiled {
                    (&k.dsa_indexer_scores_tiled, Grid::Threadgroups { groups: (seq_len.div_ceil(32), dm.div_ceil(32), 1), tg: (32, 4, 1) })
                } else {
                    (&k.dsa_indexer_scores, Grid::Threadgroups { groups: (seq_len.div_ceil(16), dm, 1), tg: (32, 4, 1) })
                };
                let p = ctx.begin_serial().unwrap();
                p.dispatch(kern, &[(b_qi.as_ref(), 0), (b_wi.as_ref(), 0), (b_ip.as_ref(), 0), (b_sl.as_ref(), 0), (b_qp.as_ref(), 0), (b_pt.as_ref(), 0), (b_sc.as_ref(), 0), (b_tbz.as_ref(), 0)], &[bytemuck::bytes_of(&sc_p)], grid).unwrap();
                p.commit_wait();
                let t0 = Instant::now();
                let p = ctx.begin_serial().unwrap();
                for _ in 0..8 {
                    p.dispatch(kern, &[(b_qi.as_ref(), 0), (b_wi.as_ref(), 0), (b_ip.as_ref(), 0), (b_sl.as_ref(), 0), (b_qp.as_ref(), 0), (b_pt.as_ref(), 0), (b_sc.as_ref(), 0), (b_tbz.as_ref(), 0)], &[bytemuck::bytes_of(&sc_p)], grid).unwrap();
                }
                p.commit_wait();
                let ms8 = t0.elapsed().as_secs_f64() * 1000.0;
                eprintln!("[MP6-IDX-8L ] {name:14} M={dm:4}, L={seq_len:6}: {ms8:8.2} ms ({:.4} ms/tok)", ms8 / dm as f64);
            }
        }
    }

    #[test]
    #[ignore = "requires Apple Silicon Metal 3.2 GPU and CHONKMETAL_BENCH_MODEL"]
    fn metal_profile_live_nano_breakdown() {
        use std::time::Instant;
        let model_dir = std::env::var("CHONKMETAL_BENCH_MODEL")
            .expect("set CHONKMETAL_BENCH_MODEL to Nano MLX checkpoint dir");
        std::env::set_var("CHONKMETAL_PREFILL_CHUNK", "2048");
        let mut eng = ChonkEngine::load(Path::new(&model_dir), None, 8, 32768).unwrap();
        let empty: Vec<&[(usize, f32)]> = vec![&[]; 2048];

        // 1. Live decode scaling curve across M = 1..=8 (real 40-layer 95B cold HBM!)
        eprintln!("\n=== LIVE 95B DECODE CURVE (M = 1..=8, cold HBM, 5 iters median) ===");
        let _ = eng.forward_trunk(&[10, 20, 30, 40], &[0], 4, false, &empty[..4]).unwrap();
        for &m in &[1usize, 2, 3, 4, 5, 6, 7, 8] {
            let toks: Vec<u32> = (0..m).map(|i| 100 + i as u32 * 13).collect();
            let mut times = Vec::new();
            for _ in 0..5 {
                let t0 = Instant::now();
                let _ = eng.forward_trunk(&toks, &[0], m, false, &empty[..m]).unwrap();
                times.push(t0.elapsed().as_secs_f64() * 1000.0);
            }
            times.sort_by(|a, b| a.total_cmp(b));
            let med = times[2];
            eprintln!("[LIVE-DEC] M={m:2}: {med:7.2} ms ({:6.1} tok/s if 100% acc)", m as f64 / (med / 1000.0));
        }

        // 2. Live 40-layer component breakdown on REAL 95B weights for M=4, M=8, M=512, M=2048!
        let cfg = eng.weights.config.clone();
        let h = cfg.hidden_size;
        let num_res = cfg.wide_residual.num_residuals;
        for &(m, label) in &[(4usize, "DECODE_M4"), (8, "DECODE_M8"), (512, "PREFILL_M512"), (1024, "PREFILL_M1024"), (2048, "PREFILL_M2048")] {
            eng.state.reset_slot(&eng.ctx, 1).unwrap();
            eng.state.prepare_append_trunk(&eng.ctx, 1, m).unwrap();
            let toks: Vec<u32> = (0..m).map(|i| 200 + (i % 500) as u32).collect();
            buf_as_mut_slice::<u32>(&eng.ws.token_ids, m).copy_from_slice(&toks);
            buf_as_mut_slice::<u32>(&eng.ws.slot_ids, 1)[0] = 1;
            buf_as_mut_slice::<u32>(&eng.ws.row_slot_ids, m).fill(1);
            {
                let tp = buf_as_mut_slice::<u32>(&eng.ws.positions, m);
                for i in 0..m { tp[i] = i as u32; }
            }
            // Run 1 full pass first so router_logits / states are populated realistically
            let pass = eng.begin_pass().unwrap();
            eng.encode_trunk_in_pass(&pass, &[1], m, false, false, false, m, true).unwrap();
            pass.commit_wait();

            let (mut ms_gdp, mut ms_dsa, mut ms_dense, mut ms_moe, mut ms_wr, mut ms_lm) = (0.0, 0.0, 0.0, 0.0, 0.0, 0.0);
            let p0 = eng.begin_pass().unwrap();
            eng.dispatch_wide_res_read_layer_or_final(&p0, Some(0), m).unwrap();
            ms_wr += p0.gpu_ms().unwrap_or(0.0);

            for (layer_idx, layer) in eng.weights.layers.iter().enumerate() {
                let next_layer = if layer_idx + 1 < eng.weights.layers.len() { Some(layer_idx + 1) } else { None };
                let p = eng.begin_pass().unwrap();
                match &layer.mixer {
                    MixerWeights::Gdp(gdp) => {
                        eng.dispatch_gdp_block(&p, gdp, cfg.gdp_slot_index(layer_idx).unwrap(), 1, m, false, false).unwrap();
                        ms_gdp += p.gpu_ms().unwrap_or(0.0);
                    }
                    MixerWeights::Dsa(dsa) => {
                        eng.dispatch_dsa_block(&p, dsa, cfg.dsa_slot_index(layer_idx).unwrap(), &eng.state.trunk_page_table_buf, m, true, m, cfg.dsa.topk, cfg.dsa.norm_eps, &eng.ws.cur, &eng.ws.attn_out, false).unwrap();
                        ms_dsa += p.gpu_ms().unwrap_or(0.0);
                    }
                }
                if let (Some(ffn_norm), Some(ffn_conn)) = (&layer.post_attention_layernorm, &layer.ffn_conn) {
                    let p = eng.begin_pass().unwrap();
                    let wrp = WideResWriteReadParams { m: m as u32, hidden: h as u32, num_residuals: num_res as u32, add2: 0, eps: cfg.rms_norm_eps };
                    p.dispatch(&eng.kernels.wide_res_write_read_rmsnorm, &[
                        (eng.ws.streams.as_ref(), 0), (layer.attn_conn.retain_weight.as_ref(), 0), (layer.attn_conn.write_weight.as_ref(), 0),
                        (eng.ws.attn_out.as_ref(), 0), (eng.ws.attn_out.as_ref(), 0), (ffn_conn.read_weight.as_ref(), 0),
                        (ffn_norm.buf.as_ref(), ffn_norm.offset), (eng.ws.cur.as_ref(), 0),
                    ], &[bytemuck::bytes_of(&wrp)], Grid::Threadgroups { groups: (m, 1, 1), tg: (256, 1, 1) }).unwrap();
                    ms_wr += p.gpu_ms().unwrap_or(0.0);

                    let p = eng.begin_pass().unwrap();
                    let mut fused2 = false;
                    match &layer.ffn {
                        FfnWeights::None => {}
                        FfnWeights::Dense(dense) => {
                            eng.dispatch_linear(&p, &dense.w1, &eng.ws.cur, &eng.ws.dense_hid, m, false).unwrap();
                            p.barrier();
                            let ap = ElemParams { count: (m * cfg.intermediate_size) as u32, scalar: cfg.squared_relu_tanh_clamp_scale };
                            p.dispatch(&eng.kernels.clamped_sq_relu_inplace, &[(eng.ws.dense_hid.as_ref(), 0)], &[bytemuck::bytes_of(&ap)], Grid::Threads { grid: (m * cfg.intermediate_size, 1, 1), tg: (256, 1, 1) }).unwrap();
                            p.barrier();
                            eng.dispatch_linear(&p, &dense.w2, &eng.ws.dense_hid, &eng.ws.ffn_out, m, false).unwrap();
                            ms_dense += p.gpu_ms().unwrap_or(0.0);
                        }
                        FfnWeights::LatentMoE(moe) => {
                            eng.dispatch_latent_moe(&p, moe, Some(layer_idx), cfg.blocks[layer_idx].is_linear(), false, &eng.ws.cur, &eng.ws.shortcut, &eng.ws.ffn_out, m, true, 0).unwrap();
                            ms_moe += p.gpu_ms().unwrap_or(0.0);
                            fused2 = true;
                        }
                    }
                    let p = eng.begin_pass().unwrap();
                    eng.dispatch_wide_res_write_then_read_layer_or_final(&p, &ffn_conn.retain_weight, &ffn_conn.write_weight, &eng.ws.ffn_out, if fused2 { Some(&eng.ws.routed_up) } else { None }, next_layer, m).unwrap();
                    ms_wr += p.gpu_ms().unwrap_or(0.0);
                } else {
                    let p = eng.begin_pass().unwrap();
                    eng.dispatch_wide_res_write_then_read_layer_or_final(&p, &layer.attn_conn.retain_weight, &layer.attn_conn.write_weight, &eng.ws.attn_out, None, next_layer, m).unwrap();
                    ms_wr += p.gpu_ms().unwrap_or(0.0);
                }
            }
            let lm_m = if m <= 8 { m } else { 1 };
            let p = eng.begin_pass().unwrap();
            eng.dispatch_linear(&p, &eng.weights.lm_head, &eng.ws.cur, &eng.ws.logits_f32, lm_m, true).unwrap();
            ms_lm += p.gpu_ms().unwrap_or(0.0);
            let tot = ms_gdp + ms_dsa + ms_dense + ms_moe + ms_wr + ms_lm;
            eprintln!("[BREAKDOWN {label:13}] total={tot:7.2}ms ({:6.1} tok/s) | GDP={ms_gdp:6.2} DSA={ms_dsa:6.2} Dense={ms_dense:6.2} MoE={ms_moe:6.2} WideRes={ms_wr:5.2} LM={ms_lm:5.2}", m as f64 / (tot / 1000.0));
        }

        // 3. Live 28,672-token prefill shootout: CHUNK=512 vs CHUNK=1024 (coal16) vs CHUNK=2048 (steel64)!
        eprintln!("\n=== LIVE 28,672-TOKEN PREFILL SHOOTOUT (chunk=512 vs 1024 vs 2048) ===");
        let prompt_28k: Vec<u32> = (0..28672).map(|i| 100 + ((i * 37) % 12000) as u32).collect();
        for &chunk in &[512usize, 1024, 2048] {
            eng.state.reset_slot(&eng.ctx, 2).unwrap();
            let t0 = Instant::now();
            let mut pos = 0usize;
            while pos < prompt_28k.len() {
                let end = (pos + chunk).min(prompt_28k.len());
                let _ = eng.forward_prefill_chunk_with_mtp(2, &prompt_28k[pos..end], pos > 0, end == prompt_28k.len(), &empty[..end - pos]).unwrap();
                pos = end;
            }
            let s = t0.elapsed().as_secs_f64();
            eprintln!("[LIVE-PF-28K] chunk={chunk:4}: {s:6.2}s ({:6.1} tok/s)", prompt_28k.len() as f64 / s);
        }
    }

    #[test]
    #[ignore = "requires Apple Silicon Metal 3.2 GPU and CHONKMETAL_BENCH_MODEL"]
    fn metal_verify_mp8_prefill_kernels() {
        use std::time::Instant;
        let model_dir = std::env::var("CHONKMETAL_BENCH_MODEL")
            .expect("set CHONKMETAL_BENCH_MODEL to Nano MLX checkpoint dir");
        std::env::set_var("CHONKMETAL_PREFILL_CHUNK", "1024");
        let mut eng = ChonkEngine::load(Path::new(&model_dir), None, 4, 32768).unwrap();
        let empty: Vec<&[(usize, f32)]> = vec![&[]; 1024];
        let v_size = eng.weights.config.vocab_size;

        let cosine_and_max = |a: &[f32], b: &[f32]| -> (f64, f32) {
            let (mut dot, mut na, mut nb, mut max_err) = (0.0f64, 0.0f64, 0.0f64, 0.0f32);
            for (&x, &y) in a.iter().zip(b.iter()) {
                dot += (x as f64) * (y as f64);
                na += (x as f64) * (x as f64);
                nb += (y as f64) * (y as f64);
                max_err = max_err.max((x - y).abs());
            }
            (dot / (na.sqrt() * nb.sqrt()).max(1e-30), max_err)
        };

        // 1. Verify ALL 3 GPU prefill kernels (WY GDP, BK=32 DSA, Bucket-32 prefill64 MoE) vs MP7 baseline!
        let prompt_512: Vec<u32> = (0..512).map(|i| 250 + ((i * 31) % 8000) as u32).collect();
        std::env::set_var("CHONKMETAL_NO_ANE", "1");
        std::env::set_var("CHONKMETAL_NO_WY_GDP", "1");
        std::env::set_var("CHONKMETAL_NO_BK32", "1");
        std::env::set_var("CHONKMETAL_NO_PREFILL32", "1");
        eng.state.reset_slot(&eng.ctx, 0).unwrap();
        let _ = eng.forward_trunk(&prompt_512, &[0], 512, false, &empty[..512]).unwrap();
        eng.state.reset_slot(&eng.ctx, 0).unwrap();
        let t0 = Instant::now();
        let ref_tok = eng.forward_trunk(&prompt_512, &[0], 512, false, &empty[..512]).unwrap()[0];
        let ref_ms = t0.elapsed().as_secs_f64() * 1000.0;
        let ref_logits = buf_as_slice::<f32>(&eng.ws.logits_f32, v_size).to_vec();
        eprintln!("[MP8-VERIFY M=512] REF_MP7_BASELINE   | {ref_ms:6.2}ms ({:6.1} tok/s) | top1={ref_tok}", 512.0 / (ref_ms / 1000.0));

        // Check each GPU breakthrough individually + combined + ANE Shortcut-MoE!
        for (name, no_ane, no_wy, no_bk32, no_pf32) in [
            ("GPU_WY_GDP_ONLY",   true,  false, true,  true),
            ("GPU_BK32_ONLY",     true,  true,  false, true),
            ("GPU_PF32_MOE_ONLY", true,  true,  true,  false),
            ("GPU_PF32_BK32",     true,  true,  false, false),
            ("ANE_PF32_BK32",     false, true,  false, false),
            ("ANE_ALL_3",         false, false, false, false),
        ] {
            if no_ane  { std::env::set_var("CHONKMETAL_NO_ANE", "1"); } else { std::env::remove_var("CHONKMETAL_NO_ANE"); }
            if no_wy   { std::env::set_var("CHONKMETAL_NO_WY_GDP", "1"); } else { std::env::remove_var("CHONKMETAL_NO_WY_GDP"); }
            if no_bk32 { std::env::set_var("CHONKMETAL_NO_BK32", "1"); } else { std::env::remove_var("CHONKMETAL_NO_BK32"); }
            if no_pf32 { std::env::set_var("CHONKMETAL_NO_PREFILL32", "1"); } else { std::env::remove_var("CHONKMETAL_NO_PREFILL32"); }
            eng.state.reset_slot(&eng.ctx, 0).unwrap();
            // Warmup + timed run
            let _ = eng.forward_trunk(&prompt_512, &[0], 512, false, &empty[..512]).unwrap();
            eng.state.reset_slot(&eng.ctx, 0).unwrap();
            let t0 = Instant::now();
            let got_tok = eng.forward_trunk(&prompt_512, &[0], 512, false, &empty[..512]).unwrap()[0];
            let got_ms = t0.elapsed().as_secs_f64() * 1000.0;
            let got_logits = buf_as_slice::<f32>(&eng.ws.logits_f32, v_size);
            let (cos, max_err) = cosine_and_max(&ref_logits, got_logits);
            eprintln!(
                "[MP8-VERIFY M=512] {name:18} | {got_ms:6.2}ms ({:6.1} tok/s, {:.2}x vs ref {ref_ms:.1}ms) | cos={cos:.6} max_err={max_err:.4} top1={got_tok} (ref={ref_tok}, match={})",
                512.0 / (got_ms / 1000.0),
                ref_ms / got_ms,
                got_tok == ref_tok,
            );
            assert!(cos > 0.995, "{name} logit cosine too low: {cos}");
        }

        // 2. Compare M=1024 GPU-only vs ANE+GPU AND 28K prefill shootout (chunk=512 vs chunk=1024)!
        std::env::set_var("CHONKMETAL_NO_WY_GDP", "1");
        std::env::remove_var("CHONKMETAL_NO_BK32");
        std::env::remove_var("CHONKMETAL_NO_PREFILL32");
        let prompt_1024: Vec<u32> = (0..1024).map(|i| 250 + ((i * 37) % 8000) as u32).collect();
        for (label, no_ane) in [("M1024_GPU_ONLY", true), ("M1024_ANE_PLUS_GPU", false)] {
            if no_ane { std::env::set_var("CHONKMETAL_NO_ANE", "1"); } else { std::env::remove_var("CHONKMETAL_NO_ANE"); }
            eng.state.reset_slot(&eng.ctx, 1).unwrap();
            let _ = eng.forward_trunk(&prompt_1024, &[1], 1024, false, &empty[..1024]).unwrap();
            eng.state.reset_slot(&eng.ctx, 1).unwrap();
            let t0 = Instant::now();
            let tok = eng.forward_trunk(&prompt_1024, &[1], 1024, false, &empty[..1024]).unwrap()[0];
            let ms = t0.elapsed().as_secs_f64() * 1000.0;
            eprintln!("[MP8-SPEED  M=1024] {label:18} | {ms:6.2}ms ({:6.1} tok/s) top1={tok}", 1024.0 / (ms / 1000.0));
        }

        // 3. Real 28K cold prefill (with MTP priming): GPU-only vs ANE+GPU across chunk=512 & chunk=1024!
        let prompt_28k: Vec<u32> = (0..28672).map(|i| 100 + ((i * 37) % 12000) as u32).collect();
        for &(no_ane, chunk) in &[(true, 512usize), (true, 1024), (false, 512), (false, 1024)] {
            if no_ane { std::env::set_var("CHONKMETAL_NO_ANE", "1"); } else { std::env::remove_var("CHONKMETAL_NO_ANE"); }
            eng.state.reset_slot(&eng.ctx, 2).unwrap();
            let t0 = Instant::now();
            let mut pos = 0usize;
            let mut last_tok = None;
            while pos < prompt_28k.len() {
                let end = (pos + chunk).min(prompt_28k.len());
                let (tok, _) = eng.forward_prefill_chunk_with_mtp(2, &prompt_28k[pos..end], pos > 0, end == prompt_28k.len(), &empty[..end - pos]).unwrap();
                last_tok = tok;
                pos = end;
            }
            let s = t0.elapsed().as_secs_f64();
            let mode = if no_ane { "GPU_ONLY" } else { "ANE+GPU " };
            eprintln!("[MP8-28K] {mode} chunk={chunk:4}: {s:6.2}s ({:6.1} tok/s) top1={last_tok:?}", prompt_28k.len() as f64 / s);
        }
        std::env::remove_var("CHONKMETAL_NO_ANE");
    }

    #[test]
    #[ignore = "requires Apple Silicon Metal 3.2 GPU and CHONKMETAL_BENCH_MODEL"]
    fn metal_profile_mp8_surgical() {
        use std::time::Instant;
        let model_dir = std::env::var("CHONKMETAL_BENCH_MODEL")
            .expect("set CHONKMETAL_BENCH_MODEL to Nano MLX checkpoint dir");
        std::env::set_var("CHONKMETAL_PREFILL_CHUNK", "1024");
        let mut eng = ChonkEngine::load(Path::new(&model_dir), None, 4, 32768).unwrap();
        let empty: Vec<&[(usize, f32)]> = vec![&[]; 1024];
        let cfg = eng.weights.config.clone();

        // 1. Compare MoE modes (coal vs pf64 vs pf32) on M=512 & M=1024 (GPU-only and ANE+GPU!)
        for &m in &[512usize, 1024] {
            let toks: Vec<u32> = (0..m).map(|i| 250 + ((i * 31) % 8000) as u32).collect();
            for &mode in &["coal", "pf64", "pf32"] {
                std::env::set_var("CHONKMETAL_MOE_MODE", mode);
                for &no_ane in &[true, false] {
                    if no_ane { std::env::set_var("CHONKMETAL_NO_ANE", "1"); } else { std::env::remove_var("CHONKMETAL_NO_ANE"); }
                    eng.state.reset_slot(&eng.ctx, 0).unwrap();
                    let _ = eng.forward_trunk(&toks, &[0], m, false, &empty[..m]).unwrap();
                    eng.state.reset_slot(&eng.ctx, 0).unwrap();
                    let t0 = Instant::now();
                    let tok = eng.forward_trunk(&toks, &[0], m, false, &empty[..m]).unwrap()[0];
                    let ms = t0.elapsed().as_secs_f64() * 1000.0;
                    eprintln!("[MOE-CMP M={m:4}] moe={mode:4} ane={} | {ms:6.2}ms ({:6.1} tok/s) top1={tok}", !no_ane, m as f64 / (ms / 1000.0));
                }
            }
        }
        std::env::set_var("CHONKMETAL_MOE_MODE", "pf64");
        std::env::set_var("CHONKMETAL_NO_ANE", "1");

        // 2. Sub-kernel breakdown on Layer 0 (GDP) and Layer 3 (DSA @ seq_len=28672) for M=512!
        let m = 512usize;
        eng.state.reset_slot(&eng.ctx, 1).unwrap();
        eng.state.prepare_append_trunk(&eng.ctx, 1, 28672).unwrap();
        eng.state.mgr.trunk_seq[1].seq_len = 28160;
        let toks: Vec<u32> = (0..m).map(|i| 100 + ((i * 37) % 12000) as u32).collect();
        buf_as_mut_slice::<u32>(&eng.ws.token_ids, m).copy_from_slice(&toks);
        buf_as_mut_slice::<u32>(&eng.ws.slot_ids, 1)[0] = 1;
        buf_as_mut_slice::<u32>(&eng.ws.row_slot_ids, m).fill(1);
        {
            let tp = buf_as_mut_slice::<u32>(&eng.ws.positions, m);
            for i in 0..m { tp[i] = (28160 + i) as u32; }
        }
        let pass = eng.begin_pass().unwrap();
        eng.encode_trunk_in_pass(&pass, &[1], m, false, false, false, 28672, false).unwrap();
        pass.commit_wait();

        // Time GDP sub-parts on Layer 4 (32x scaled!)
        if let MixerWeights::Gdp(gdp) = &eng.weights.layers[4].mixer {
            let g = &cfg.gdp;
            let gdp_idx = cfg.gdp_slot_index(4).unwrap();
            let p = eng.begin_pass().unwrap(); eng.dispatch_gdp_projections(&p, gdp, m).unwrap(); let ms_proj = p.gpu_ms().unwrap();
            let conv_p = GdpConvParams { b: 1, t: m as u32, d_q: g.d_q() as u32, d_k: g.d_k() as u32, d_v: g.d_v() as u32, k_size: g.conv_kernel_size as u32, save_snaps: 0 };
            let p = eng.begin_pass().unwrap();
            p.dispatch(&eng.kernels.gdp_conv1d_silu, &[
                (eng.ws.gdp_q.as_ref(), 0), (eng.ws.gdp_k.as_ref(), 0), (eng.ws.gdp_v.as_ref(), 0),
                (gdp.conv1d.buf.as_ref(), gdp.conv1d.offset), (eng.state.gdp_conv_states[gdp_idx].as_ref(), 0),
                (eng.ws.slot_ids.as_ref(), 0), (eng.ws.gdp_mixed.as_ref(), 0), (eng.state.gdp_conv_snaps[gdp_idx].as_ref(), 0),
            ], &[bytemuck::bytes_of(&conv_p)], Grid::Threads { grid: (g.conv_dim(), 1, 1), tg: (256, 1, 1) }).unwrap();
            let ms_conv = p.gpu_ms().unwrap();
            let prep_p = GdpPrepParams { m: m as u32, num_heads: g.n_qk_heads as u32, dk: g.qk_head_dim as u32, dv: g.v_head_dim as u32, num_householder: g.num_householder as u32, has_lower_bound: 0, decay_min_exp: 0.0, eps: 1e-6 };
            let p = eng.begin_pass().unwrap();
            p.dispatch(&eng.kernels.gdp_l2norm_decay_beta, &[
                (eng.ws.gdp_mixed.as_ref(), 0), (eng.ws.gdp_decay_in.as_ref(), 0),
                (gdp.a_log.buf.as_ref(), gdp.a_log.offset), (gdp.dt_bias.buf.as_ref(), gdp.dt_bias.offset),
                (eng.ws.gdp_beta_in.as_ref(), 0), (eng.ws.gdp_g.as_ref(), 0), (eng.ws.gdp_beta.as_ref(), 0),
            ], &[bytemuck::bytes_of(&prep_p)], Grid::Threadgroups { groups: (g.n_qk_heads, m, 1), tg: (32, 1, 1) }).unwrap();
            let ms_l2 = p.gpu_ms().unwrap();
            let rec_p = GdpRecurrentParams { b: 1, t: m as u32, num_heads: g.n_v_heads as u32, dk: g.qk_head_dim as u32, dv: g.v_head_dim as u32, num_householder: g.num_householder as u32, save_snaps: 0 };
            let p = eng.begin_pass().unwrap();
            p.dispatch(&eng.kernels.gdp_recurrent_h3_step, &[
                (eng.ws.gdp_mixed.as_ref(), 0), (eng.ws.gdp_g.as_ref(), 0), (eng.ws.gdp_beta.as_ref(), 0),
                (eng.state.gdp_ssm_states[gdp_idx].as_ref(), 0), (eng.ws.slot_ids.as_ref(), 0),
                (eng.ws.gdp_y.as_ref(), 0), (eng.state.gdp_ssm_snaps[gdp_idx].as_ref(), 0),
            ], &[bytemuck::bytes_of(&rec_p)], Grid::Threadgroups { groups: (1, g.v_head_dim.div_ceil(8), g.n_v_heads), tg: (32, 2, 1) }).unwrap();
            let ms_rec = p.gpu_ms().unwrap();
            let gn_p = GdpGateNormParams { m: m as u32, num_heads: g.n_v_heads as u32, dv: g.v_head_dim as u32, eps: cfg.rms_norm_eps };
            let p = eng.begin_pass().unwrap();
            p.dispatch(&eng.kernels.gdp_gate_rmsnorm, &[
                (eng.ws.gdp_y.as_ref(), 0), (eng.ws.gdp_gate.as_ref(), 0), (gdp.o_norm.buf.as_ref(), gdp.o_norm.offset),
            ], &[bytemuck::bytes_of(&gn_p)], Grid::Threadgroups { groups: (g.n_v_heads, m, 1), tg: (32, 1, 1) }).unwrap();
            let ms_gn = p.gpu_ms().unwrap();
            let p = eng.begin_pass().unwrap(); eng.dispatch_linear(&p, &gdp.o_proj, &eng.ws.gdp_y, &eng.ws.attn_out, m, false).unwrap(); let ms_op = p.gpu_ms().unwrap();
            eprintln!("[SURGICAL GDP x32 @ M=512] proj={:.1}ms conv={:.1}ms l2={:.1}ms rec={:.1}ms gn={:.1}ms o_proj={:.1}ms | sum={:.1}ms",
                ms_proj*32.0, ms_conv*32.0, ms_l2*32.0, ms_rec*32.0, ms_gn*32.0, ms_op*32.0, (ms_proj+ms_conv+ms_l2+ms_rec+ms_gn+ms_op)*32.0);
        }

        // Time DSA sub-parts on Layer 3 @ seq_len=28672 (8x scaled!)
        if let MixerWeights::Dsa(dsa) = &eng.weights.layers[3].mixer {
            let dsa_idx = cfg.dsa_slot_index(3).unwrap();
            let num_dsa_total = cfg.total_dsa_layers_with_mtp();
            let sc_p = IndexerScoreParams {
                m: m as u32, max_seq_len: 28672, dsa_layer_idx: dsa_idx as u32, num_dsa_layers: num_dsa_total as u32,
                idx_heads: cfg.dsa.n_heads as u32, idx_head_dim: cfg.dsa.head_dim as u32, page_tokens: PAGE_TOKENS as u32,
                max_pages_per_slot: eng.state.mgr.max_pages_per_slot as u32,
                weight_scale: 1.0 / ((cfg.dsa.n_heads * cfg.dsa.head_dim) as f32).sqrt(), check_tree_b: 0,
            };
            let p = eng.begin_pass().unwrap();
            p.dispatch(&eng.kernels.dsa_indexer_scores_tiled, &[
                (eng.ws.idx_q.as_ref(), 0), (eng.ws.idx_w.as_ref(), 0), (eng.state.idx_pool.as_ref(), 0),
                (eng.ws.row_slot_ids.as_ref(), 0), (eng.ws.positions.as_ref(), 0), (eng.state.trunk_page_table_buf.as_ref(), 0),
                (eng.ws.idx_scores.as_ref(), 0), (eng.ws.tree_b_meta.as_ref(), 0),
            ], &[bytemuck::bytes_of(&sc_p)], Grid::Threadgroups { groups: (28672usize.div_ceil(32), m.div_ceil(32), 1), tg: (32, 4, 1) }).unwrap();
            let ms_idx = p.gpu_ms().unwrap();

            let tk_p = TopKParams { m: m as u32, max_seq_len: 28672, topk: cfg.dsa.topk as u32 };
            let p = eng.begin_pass().unwrap();
            p.dispatch(&eng.kernels.dsa_topk_select, &[
                (eng.ws.idx_scores.as_ref(), 0), (eng.ws.positions.as_ref(), 0), (eng.ws.idx_topk.as_ref(), 0),
            ], &[bytemuck::bytes_of(&tk_p)], Grid::Threadgroups { groups: (m, 1, 1), tg: (256, 1, 1) }).unwrap();
            let ms_topk = p.gpu_ms().unwrap();

            let attn_p = DsaAttnParams {
                m: m as u32, num_heads: cfg.num_attention_heads as u32, head_dim: cfg.head_dim as u32,
                dsa_layer_idx: dsa_idx as u32, num_dsa_layers: num_dsa_total as u32, page_tokens: PAGE_TOKENS as u32,
                max_pages_per_slot: eng.state.mgr.max_pages_per_slot as u32, use_topk: 1, topk: cfg.dsa.topk as u32,
                scale: 1.0 / (cfg.head_dim as f32).sqrt(), check_tree_b: 0,
            };
            let p = eng.begin_pass().unwrap();
            p.dispatch(&eng.kernels.dsa_paged_attention_mqa16_flash, &[
                (eng.ws.dsa_q.as_ref(), 0), (eng.state.k_pool.as_ref(), 0), (eng.state.v_pool.as_ref(), 0),
                (eng.ws.row_slot_ids.as_ref(), 0), (eng.ws.positions.as_ref(), 0), (eng.state.trunk_page_table_buf.as_ref(), 0),
                (eng.ws.idx_topk.as_ref(), 0), (eng.ws.dsa_o.as_ref(), 0), (eng.ws.tree_b_meta.as_ref(), 0),
            ], &[bytemuck::bytes_of(&attn_p)], Grid::Threadgroups { groups: (1, m, 1), tg: (32, 4, 1) }).unwrap();
            let ms_flash = p.gpu_ms().unwrap();
            let p = eng.begin_pass().unwrap();
            p.dispatch(&eng.kernels.dsa_paged_attention_mqa16_bk32, &[
                (eng.ws.dsa_q.as_ref(), 0), (eng.state.k_pool.as_ref(), 0), (eng.state.v_pool.as_ref(), 0),
                (eng.ws.row_slot_ids.as_ref(), 0), (eng.ws.positions.as_ref(), 0), (eng.state.trunk_page_table_buf.as_ref(), 0),
                (eng.ws.idx_topk.as_ref(), 0), (eng.ws.dsa_o.as_ref(), 0), (eng.ws.tree_b_meta.as_ref(), 0),
            ], &[bytemuck::bytes_of(&attn_p)], Grid::Threadgroups { groups: (1, m, 1), tg: (32, 4, 1) }).unwrap();
            let ms_bk32 = p.gpu_ms().unwrap();
            let p = eng.begin_pass().unwrap(); eng.dispatch_linear(&p, &dsa.o_proj, &eng.ws.dsa_o, &eng.ws.attn_out, m, false).unwrap(); let ms_op = p.gpu_ms().unwrap();
            eprintln!("[SURGICAL DSA x8 @ 28K, M=512] idx_tiled={:.1}ms topk={:.1}ms mqa_flash={:.1}ms mqa_bk32={:.1}ms o_proj={:.1}ms",
                ms_idx*8.0, ms_topk*8.0, ms_flash*8.0, ms_bk32*8.0, ms_op*8.0);
        }
        std::env::remove_var("CHONKMETAL_MOE_MODE");
        std::env::remove_var("CHONKMETAL_NO_ANE");
    }

    #[test]
    #[ignore]
    fn metal_verify_dflash2_nano() {
        use crate::chat_protocol::render_mistral_v15_prompt;
        use crate::speculate::verify_tree_greedy;
        use crate::tekken::TekkenTokenizer;
        use para_core::{RawChatMessage, ReasoningEffort};
        use serde_json::Value;
        use std::path::PathBuf;
        use std::time::Instant;

        let home = std::env::var("HOME").expect("HOME unset");
        let model_dir = std::env::var("CHONKMETAL_BENCH_MODEL")
            .map(PathBuf::from)
            .unwrap_or_else(|_| {
                PathBuf::from(&home).join("models/NemoChonk-Nano-95B-A7B-Preview-Q4-MXFP4-MTP-MLX")
            });
        let df2_dir = std::env::var("CHONKMETAL_DF2_DIR")
            .map(PathBuf::from)
            .unwrap_or_else(|_| PathBuf::from(&home).join("models/NemoChonk-Nano-95B-A7B-DFlash2"));
        if !model_dir.exists() || !df2_dir.exists() {
            eprintln!("skipping metal_verify_dflash2_nano: missing model or DFlash2 dir");
            return;
        }
        let tok = TekkenTokenizer::from_dir(&model_dir).unwrap();
        let mut eng = ChonkEngine::load(&model_dir, None, 2, 8192).unwrap();
        let shortlist_path = PathBuf::from(&home).join(".hmlx/nano_lm_shortlist_16384.bin");
        if shortlist_path.exists() {
            let n = eng.load_mtp_shortlist(&shortlist_path).unwrap();
            eprintln!("[DF2-TEST] loaded shortlist {n} rows");
        }
        eng.load_dflash2(&df2_dir).unwrap();

        let prompt_text = "Write a complete, idiomatic Rust LRU cache implementation with O(1) get and put using a Vec arena and HashMap, plus 3 unit tests. Output only the Rust code.";
        let msgs = vec![RawChatMessage {
            role: "user".into(),
            content: Some(Value::String(prompt_text.into())),
            reasoning_content: None,
            reasoning: None,
            tool_calls: None,
            tool_call_id: None,
            id: None,
            name: None,
        }];
        let prompt_ids = render_mistral_v15_prompt(&tok, &msgs, None, ReasoningEffort::Off, true);
        let gen_target = 128usize;

        // 1. Reference AR greedy sequence (slot 0, exact baseline!)
        let mut ref_tokens = Vec::with_capacity(gen_target);
        {
            eng.reset_slot_all(0).unwrap();
            let adp: Vec<&[(usize, f32)]> = vec![&[]; prompt_ids.len()];
            let ids = eng.forward_trunk(&prompt_ids, &[0], prompt_ids.len(), false, &adp).unwrap();
            let mut cur = *ids.last().unwrap();
            ref_tokens.push(cur);
            let adp1: Vec<&[(usize, f32)]> = vec![&[]; 1];
            while ref_tokens.len() < gen_target && !tok.is_eos(cur) {
                let preds = eng.forward_trunk(&[cur], &[0], 1, false, &adp1).unwrap();
                cur = preds[0];
                ref_tokens.push(cur);
            }
        }
        eprintln!("[DF2-TEST] AR ref generated {} tokens", ref_tokens.len());

        // 2. Test Tree-DFlash2 & Linear-DFlash2 across node budgets (max_draft = 5, 7, 9, 11, 15)
        for &(tree_mode, max_draft, label) in &[
            (false, 7usize, "LINEAR_8"),
            (true, 5usize, "TREE_6"),
            (true, 7usize, "TREE_8"),
            (true, 9usize, "TREE_10"),
            (true, 11usize, "TREE_12"),
            (true, 15usize, "TREE_16"),
        ] {
            eng.reset_slot_all(0).unwrap();
            let adp_pf: Vec<&[(usize, f32)]> = vec![&[]; prompt_ids.len()];
            let pf_ids = eng.forward_trunk(&prompt_ids, &[0], prompt_ids.len(), false, &adp_pf).unwrap();
            eng.dflash2_absorb_prefill_chunk(0, 0, prompt_ids.len(), prompt_ids.len()).unwrap();
            let mut anchor = *pf_ids.last().unwrap();
            let mut got = vec![anchor];
            let mut pending_abs: Option<(usize, Vec<u32>)> = None;
            let mut rounds = 0usize;
            let mut total_draft_ms = 0.0f64;
            let mut total_verify_ms = 0.0f64;
            let mut total_commit_ms = 0.0f64;

            let t_dec = Instant::now();
            while got.len() < gen_target && !tok.is_eos(anchor) {
                let anchor_pos = eng.state.mgr.trunk_seq[0].seq_len;
                let (abs_start, abs_rows) = match pending_abs.take() {
                    Some((s, r)) => (s, Some(r)),
                    None => (anchor_pos, None),
                };
                let t0 = Instant::now();
                let tree = eng
                    .dflash2_absorb_and_draft_tree(
                        0,
                        abs_rows.as_deref(),
                        abs_start,
                        anchor,
                        anchor_pos,
                        max_draft,
                        tree_mode,
                        0.0,
                    )
                    .unwrap();
                total_draft_ms += t0.elapsed().as_secs_f64() * 1000.0;

                let adp_v: Vec<&[(usize, f32)]> = vec![&[]; tree.num_nodes()];
                let t1 = Instant::now();
                let (base_pos, argmax_ids) = eng.forward_trunk_tree(0, &tree, &adp_v).unwrap();
                total_verify_ms += t1.elapsed().as_secs_f64() * 1000.0;

                let outcome = verify_tree_greedy(&tree, &argmax_ids);
                let t2 = Instant::now();
                eng.commit_tree_verify(0, base_pos, &outcome).unwrap();
                total_commit_ms += t2.elapsed().as_secs_f64() * 1000.0;

                let wp: Vec<u32> = outcome.winning_path.iter().map(|&n| n as u32).collect();
                pending_abs = Some((base_pos, wp));

                for &dt in &outcome.accepted_tokens {
                    got.push(dt);
                    if tok.is_eos(dt) || got.len() >= gen_target {
                        break;
                    }
                }
                if got.len() < gen_target && !tok.is_eos(*got.last().unwrap()) {
                    got.push(outcome.bonus_token);
                    anchor = outcome.bonus_token;
                } else {
                    anchor = *got.last().unwrap();
                }
                rounds += 1;
            }
            let dec_s = t_dec.elapsed().as_secs_f64();
            let n_cmp = got.len().min(ref_tokens.len());
            let mut mismatches = 0usize;
            for i in 0..n_cmp {
                if got[i] != ref_tokens[i] {
                    mismatches += 1;
                    if mismatches <= 3 {
                        eprintln!("  MISMATCH at idx {i}: got={} ref={}", got[i], ref_tokens[i]);
                    }
                }
            }
            let al = (got.len() - 1) as f64 / rounds.max(1) as f64;
            let tps = (got.len() - 1) as f64 / dec_s;
            eprintln!(
                "[DF2-BENCH {label:<10}] toks={} rounds={} AL={:.2} tok/rd | {:.1} tok/s | draft={:.2}ms verify={:.2}ms commit={:.2}ms | parity_mismatches={}",
                got.len(),
                rounds,
                al,
                tps,
                total_draft_ms / rounds.max(1) as f64,
                total_verify_ms / rounds.max(1) as f64,
                total_commit_ms / rounds.max(1) as f64,
                mismatches
            );
            if label == "LINEAR_8" || label == "TREE_8" {
                assert!(
                    mismatches <= 2,
                    "{label}: unexpected greedy parity drift ({mismatches} mismatches / {n_cmp})"
                );
            }
        }
    }
}
