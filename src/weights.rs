//! NemoChonk MLX safetensors weight loader & bit-exact quantization primitives.
//!
//! Loads published MLX checkpoints zero-copy into Metal buffers:
//! - Affine 4/6/8-bit dense trunk (`group_size=64`): `.weight` (U32), `.scales` (BF16), `.biases` (BF16)
//! - Native MXFP4 stacked LatentMoE routed experts (`group_size=32`): `switch_mlp.{w1,w2}.{weight,scales}`
//!   where `weight` is packed E2M1 nibbles in `U32` (8 nibbles/word, low-nibble first) and `scales`
//!   is `U8` UE8M0 exponents (one per 32 elements)
//! - Unquantized BF16/F32 routers, LayerNorms, RMSNorms, conv1d kernels, GDP `A_log`/`dt_bias`/`o_norm`,
//!   and wide-residual stream weights
//! - Native MTP layer (`mtp.*`)

use std::path::Path;

use anyhow::{anyhow, bail, ensure, Context, Result};
use half::bf16;

use crate::config::{FfnKind, MixerKind, NemoChonkConfig, QuantMode};
use crate::metal::{Buffer, MetalContext};
use crate::safetensors::{DType, SafetensorsIndex, TensorInfo};

/// OCP Microscaling FP4 (E2M1) 4-bit nibble lookup table.
/// Bit 3 = sign, bits 2..0 = magnitude index `[0, 0.5, 1, 1.5, 2, 3, 4, 6]`.
pub const E2M1_LUT: [f32; 16] = [
    0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0, -0.0, -0.5, -1.0, -1.5, -2.0, -3.0, -4.0, -6.0,
];

/// Convert OCP MX UE8M0 biased exponent byte to IEEE-754 f32 scale (`2^(e - 127)`).
///
/// - `1..=254`: normal power-of-two `f32::from_bits((e as u32) << 23)`
/// - `0`: subnormal `2^-127` (`f32::from_bits(0x0040_0000)`) per OCP MX v1.0 spec
/// - `255`: `f32::NAN`
#[inline]
pub fn ue8m0_to_f32(e: u8) -> f32 {
    match e {
        0 => f32::from_bits(0x0040_0000),
        255 => f32::NAN,
        _ => f32::from_bits((e as u32) << 23),
    }
}

/// Bit-exact CPU reference dequantizer for one 32-element MXFP4 block (`4 x u32` + `1 x u8` UE8M0 scale).
pub fn dequant_mxfp4_block(packed_words: &[u32; 4], scale_ue8m0: u8) -> [f32; 32] {
    let scale = ue8m0_to_f32(scale_ue8m0);
    let mut out = [0.0f32; 32];
    for (wi, &word) in packed_words.iter().enumerate() {
        for ni in 0..8 {
            let code = ((word >> (ni * 4)) & 0xF) as usize;
            out[wi * 8 + ni] = E2M1_LUT[code] * scale;
        }
    }
    out
}

/// Pack 32 E2M1 nibble codes (`0..16`) into 4 little-endian `u32` words.
pub fn pack_mxfp4_nibbles(codes: &[u8; 32]) -> [u32; 4] {
    let mut words = [0u32; 4];
    for wi in 0..4 {
        let mut w = 0u32;
        for ni in 0..8 {
            w |= ((codes[wi * 8 + ni] as u32) & 0xF) << (ni * 4);
        }
        words[wi] = w;
    }
    words
}

/// Bit-exact CPU reference dequantizer for one MLX affine 4-bit `group_size=64` block (`8 x u32`).
pub fn dequant_affine_q4_g64(packed_words: &[u32; 8], scale: f32, bias: f32) -> [f32; 64] {
    let mut out = [0.0f32; 64];
    for (wi, &word) in packed_words.iter().enumerate() {
        for ni in 0..8 {
            let q = ((word >> (ni * 4)) & 0xF) as f32;
            out[wi * 8 + ni] = q.mul_add(scale, bias);
        }
    }
    out
}

/// Pack 64 4-bit unsigned codes (`0..16`) into 8 `u32` words matching MLX `mx.quantize(..., bits=4)`.
pub fn pack_affine_q4_g64(codes: &[u8; 64]) -> [u32; 8] {
    let mut words = [0u32; 8];
    for wi in 0..8 {
        let mut w = 0u32;
        for ni in 0..8 {
            w |= ((codes[wi * 8 + ni] as u32) & 0xF) << (ni * 4);
        }
        words[wi] = w;
    }
    words
}

/// Bit-exact CPU reference dequantizer for one MLX affine 6-bit `group_size=64` block (`12 x u32`).
///
/// MLX packs 6-bit values tightly little-endian into a contiguous `u32` bitstream:
/// every 3 `u32` words (96 bits) hold 16 values (`bit_pos = 6 * i`).
pub fn dequant_affine_q6_g64(packed_words: &[u32; 12], scale: f32, bias: f32) -> [f32; 64] {
    let mut out = [0.0f32; 64];
    for i in 0..64 {
        let bit_pos = i * 6;
        let wi = bit_pos / 32;
        let bit_off = bit_pos % 32;
        let q = if bit_off <= 26 {
            (packed_words[wi] >> bit_off) & 0x3F
        } else {
            let lo = packed_words[wi] >> bit_off;
            let hi = packed_words[wi + 1] << (32 - bit_off);
            (lo | hi) & 0x3F
        };
        out[i] = (q as f32).mul_add(scale, bias);
    }
    out
}

/// Pack 64 6-bit unsigned codes (`0..64`) into 12 `u32` words matching MLX `mx.quantize(..., bits=6)`.
pub fn pack_affine_q6_g64(codes: &[u8; 64]) -> [u32; 12] {
    let mut words = [0u32; 12];
    for i in 0..64 {
        let v = (codes[i] as u32) & 0x3F;
        let bit_pos = i * 6;
        let wi = bit_pos / 32;
        let bit_off = bit_pos % 32;
        words[wi] |= v << bit_off;
        if bit_off > 26 {
            words[wi + 1] |= v >> (32 - bit_off);
        }
    }
    words
}

/// Bit-exact CPU reference dequantizer for one MLX affine 8-bit `group_size=64` block (`16 x u32`).
pub fn dequant_affine_q8_g64(packed_words: &[u32; 16], scale: f32, bias: f32) -> [f32; 64] {
    let mut out = [0.0f32; 64];
    for (wi, &word) in packed_words.iter().enumerate() {
        for bi in 0..4 {
            let q = ((word >> (bi * 8)) & 0xFF) as f32;
            out[wi * 4 + bi] = q.mul_add(scale, bias);
        }
    }
    out
}

/// Pack 64 8-bit unsigned codes (`0..=255`) into 16 `u32` words matching MLX `mx.quantize(..., bits=8)`.
pub fn pack_affine_q8_g64(codes: &[u8; 64]) -> [u32; 16] {
    let mut words = [0u32; 16];
    for wi in 0..16 {
        let mut w = 0u32;
        for bi in 0..4 {
            w |= (codes[wi * 4 + bi] as u32) << (bi * 8);
        }
        words[wi] = w;
    }
    words
}

/// Reference slice pointing into a zero-copy mmap'd Metal shard buffer.
#[derive(Clone)]
pub struct TensorSlice {
    pub buf: Buffer,
    pub offset: usize,
    pub shape: Vec<usize>,
    pub dtype: DType,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum LinearKind {
    AffineQ4G64,
    AffineQ6G64,
    AffineQ8G64,
    Bf16,
}

/// Quantized or unquantized dense linear / embedding weight in Metal unified memory.
pub struct QLinear {
    pub kind: LinearKind,
    pub in_dim: usize,
    pub out_dim: usize,
    pub group_size: usize,
    pub weight: TensorSlice,
    pub scales: Option<TensorSlice>,
    pub biases: Option<TensorSlice>,
}

/// Stacked MXFP4 routed expert projection: `[num_experts, out_dim, in_dim]`.
pub struct MxFp4SwitchLinear {
    pub num_experts: usize,
    pub in_dim: usize,
    pub out_dim: usize,
    pub weight: TensorSlice, // U32 [E, out_dim, in_dim / 8]
    pub scales: TensorSlice, // U8  [E, out_dim, in_dim / 32] (UE8M0)
}

/// Wide-residual 3-stream connection weights (pre-evaluated FP32 `[num_residuals]`).
pub struct WideConnWeights {
    pub read_weight: Buffer,   // FP32 [3]
    pub write_weight: Buffer,  // FP32 [3]
    pub retain_weight: Buffer, // FP32 [3]
}

pub struct GdpLayerWeights {
    pub q_proj: QLinear,      // [H*Dk, hidden]
    pub k_proj: QLinear,      // [R*H*Dk, hidden]
    pub v_proj: QLinear,      // [R*H*Dv, hidden]
    pub o_gate: QLinear,      // [H*Dv, hidden]
    pub o_proj: QLinear,      // [hidden, H*Dv]
    pub decay_proj: QLinear,  // [H, hidden] (BF16)
    pub beta_proj: QLinear,   // [R*H, hidden] (BF16)
    pub conv1d: TensorSlice,  // BF16 [conv_dim, K_conv, 1]
    pub a_log: TensorSlice,   // F32 [H]
    pub dt_bias: TensorSlice, // F32 [H]
    pub o_norm: TensorSlice,  // BF16 [H*Dv]
}

pub struct IndexerWeights {
    pub q_input_norm_w: TensorSlice, // BF16 [hidden]
    pub q_input_norm_b: TensorSlice, // BF16 [hidden]
    pub wq_b: QLinear,               // [h_idx * d_idx, hidden]
    pub wk: QLinear,                 // [d_idx, hidden]
    pub k_norm_w: TensorSlice,       // BF16 [d_idx]
    pub k_norm_b: TensorSlice,       // BF16 [d_idx]
    pub weights_proj: QLinear,       // [h_idx, hidden] (BF16)
}

pub struct DsaLayerWeights {
    pub q_proj: QLinear, // [n_heads * head_dim, hidden]
    pub k_proj: QLinear, // [n_kv_heads * head_dim, hidden]
    pub v_proj: QLinear, // [n_kv_heads * head_dim, hidden]
    pub o_proj: QLinear, // [hidden, n_heads * head_dim]
    pub indexer: IndexerWeights,
}

pub enum MixerWeights {
    Gdp(GdpLayerWeights),
    Dsa(DsaLayerWeights),
}

pub struct DenseFfnWeights {
    pub w1: QLinear, // [intermediate, hidden]
    pub w2: QLinear, // [hidden, intermediate]
}

pub struct LatentMoEWeights {
    pub gate: QLinear,                     // [num_experts, hidden] (BF16)
    pub router_biases: TensorSlice,        // F32 [num_experts]
    pub routed_expert_down_proj: QLinear,  // [latent, hidden]
    pub routed_expert_up_proj: QLinear,    // [hidden, latent]
    pub routed_expert_norm: TensorSlice,   // BF16 [latent]
    pub shared_w1: QLinear,                // [expert_hidden, hidden]
    pub shared_w2: QLinear,                // [hidden, expert_hidden]
    pub switch_w1: MxFp4SwitchLinear,      // [E, expert_hidden, latent]
    pub switch_w2: MxFp4SwitchLinear,      // [E, latent, expert_hidden]
}

pub enum FfnWeights {
    None,
    Dense(DenseFfnWeights),
    LatentMoE(LatentMoEWeights),
}

pub struct DecoderLayerWeights {
    pub input_layernorm: TensorSlice,
    pub attn_conn: WideConnWeights,
    pub mixer: MixerWeights,
    pub post_attention_layernorm: Option<TensorSlice>,
    pub ffn_conn: Option<WideConnWeights>,
    pub shortcut_read_weight: Option<Buffer>, // FP32 [3]
    pub shortcut_pre_norm: Option<TensorSlice>,
    pub ffn: FfnWeights,
}

pub struct MtpLayerWeights {
    pub norm_e: TensorSlice,
    pub norm_h: TensorSlice,
    pub linear: QLinear, // [hidden, 2 * hidden]
    pub out_norm: TensorSlice,
    pub input_layernorm: TensorSlice,
    pub post_attention_layernorm: TensorSlice,
    pub shortcut_pre_norm: TensorSlice,
    pub self_attn: DsaLayerWeights,
    pub mlp: LatentMoEWeights,
}

/// Complete zero-copy NemoChonk-Nano-95B weights resident in Metal unified memory.
pub struct NemoChonkWeights {
    /// Kept alive so mmap-backed `MTLBuffer` pointers remain valid for the entire lifetime.
    pub _index: SafetensorsIndex,
    pub _shard_buffers: Vec<Buffer>,
    pub config: NemoChonkConfig,
    pub embed_tokens: QLinear,
    pub head_read_weight: Buffer, // FP32 [3]
    pub final_norm: TensorSlice,
    pub lm_head: QLinear,
    pub layers: Vec<DecoderLayerWeights>,
    pub mtp: Option<MtpLayerWeights>,
}

impl NemoChonkWeights {
    /// Maximum expert count across all trunk MoE layers and MTP (supports non-uniform REAP-Flex
    /// and REAP v2 with 384 trunk experts + 512 unpruned MTP experts!).
    pub fn max_num_experts(&self) -> usize {
        let mut max_e = self.config.moe.num_experts;
        for l in &self.layers {
            if let FfnWeights::LatentMoE(moe) = &l.ffn {
                max_e = max_e.max(moe.switch_w1.num_experts);
            }
        }
        if let Some(mtp) = &self.mtp {
            max_e = max_e.max(mtp.mlp.switch_w1.num_experts);
        }
        max_e
    }

    /// Hot-swap distilled MTP dense/norm/router weights from a standalone `.safetensors` file
    /// (BF16/F32 or MLX affine Q4/Q6/Q8 `group_size=64`) while keeping all 512 frozen MXFP4
    /// experts and DSA indexer projections intact.
    pub fn apply_mtp_override(&mut self, ctx: &MetalContext, path: &Path) -> Result<usize> {
        let Some(mtp) = self.mtp.as_mut() else {
            bail!("cannot apply MTP override: base checkpoint has no native MTP layer");
        };
        let sf = crate::safetensors::SafetensorsFile::open(path)
            .with_context(|| format!("failed to open MTP override {}", path.display()))?;

        let load_bf16_1d = |name: &str, expected_len: usize| -> Result<TensorSlice> {
            let (info, bytes) = sf.bytes(name)?;
            ensure!(
                info.shape == [expected_len],
                "MTP override {name:?} shape {:?} != [{expected_len}]",
                info.shape
            );
            let bits = crate::safetensors::decode_to_bf16_bits(info.dtype, bytes)?;
            let buf = ctx.alloc_shared_bytes(bytemuck::cast_slice(&bits))?;
            Ok(TensorSlice {
                buf,
                offset: 0,
                shape: vec![expected_len],
                dtype: DType::BF16,
            })
        };

        let load_f32_1d = |name: &str, expected_len: usize| -> Result<TensorSlice> {
            let (info, bytes) = sf.bytes(name)?;
            ensure!(
                info.shape == [expected_len],
                "MTP override {name:?} shape {:?} != [{expected_len}]",
                info.shape
            );
            let vals = crate::safetensors::decode_to_f32(info.dtype, bytes)?;
            let buf = ctx.alloc_shared_bytes(bytemuck::cast_slice(&vals))?;
            Ok(TensorSlice {
                buf,
                offset: 0,
                shape: vec![expected_len],
                dtype: DType::F32,
            })
        };

        let load_override_linear =
            |prefix: &str, in_dim: usize, out_dim: usize| -> Result<QLinear> {
                let w_name = format!("{prefix}.weight");
                let s_name = format!("{prefix}.scales");
                let b_name = format!("{prefix}.biases");
                if sf.tensors.contains_key(&s_name) && sf.tensors.contains_key(&b_name) {
                    let (wi, wb) = sf.bytes(&w_name)?;
                    let (si, sb) = sf.bytes(&s_name)?;
                    let (bi, bb) = sf.bytes(&b_name)?;
                    ensure!(
                        wi.dtype == DType::U32,
                        "MTP quantized override {w_name:?} must be U32, got {:?}",
                        wi.dtype
                    );
                    ensure!(
                        wi.shape.len() == 2 && wi.shape[0] == out_dim,
                        "MTP override {w_name:?} out_dim mismatch: {:?} vs {out_dim}",
                        wi.shape
                    );
                    let packed_cols = wi.shape[1];
                    let groups = *si
                        .shape
                        .last()
                        .ok_or_else(|| anyhow!("invalid scales shape for {s_name:?}"))?;
                    let group_size = in_dim / groups.max(1);
                    ensure!(
                        group_size == 64 && si.shape == [out_dim, groups] && bi.shape == [out_dim, groups],
                        "expected affine group_size=64 for {prefix:?}, got g={group_size}, s={:?}, b={:?}",
                        si.shape,
                        bi.shape
                    );
                    let bits = (packed_cols * 32) / in_dim;
                    let kind = match bits {
                        4 => LinearKind::AffineQ4G64,
                        6 => LinearKind::AffineQ6G64,
                        8 => LinearKind::AffineQ8G64,
                        other => bail!("unsupported MTP override affine bit-width {other} for {prefix:?}"),
                    };
                    let s_bits = crate::safetensors::decode_to_bf16_bits(si.dtype, sb)?;
                    let b_bits = crate::safetensors::decode_to_bf16_bits(bi.dtype, bb)?;
                    let w_buf = ctx.alloc_shared_bytes(wb)?;
                    let s_buf = ctx.alloc_shared_bytes(bytemuck::cast_slice(&s_bits))?;
                    let b_buf = ctx.alloc_shared_bytes(bytemuck::cast_slice(&b_bits))?;
                    return Ok(QLinear {
                        kind,
                        in_dim,
                        out_dim,
                        group_size,
                        weight: TensorSlice {
                            buf: w_buf,
                            offset: 0,
                            shape: wi.shape.clone(),
                            dtype: DType::U32,
                        },
                        scales: Some(TensorSlice {
                            buf: s_buf,
                            offset: 0,
                            shape: vec![out_dim, groups],
                            dtype: DType::BF16,
                        }),
                        biases: Some(TensorSlice {
                            buf: b_buf,
                            offset: 0,
                            shape: vec![out_dim, groups],
                            dtype: DType::BF16,
                        }),
                    });
                }

                let bits = sf.read_2d_bf16(&w_name, out_dim, in_dim)?;
                let buf = ctx.alloc_shared_bytes(bytemuck::cast_slice(&bits))?;
                Ok(QLinear {
                    kind: LinearKind::Bf16,
                    in_dim,
                    out_dim,
                    group_size: 0,
                    weight: TensorSlice {
                        buf,
                        offset: 0,
                        shape: vec![out_dim, in_dim],
                        dtype: DType::BF16,
                    },
                    scales: None,
                    biases: None,
                })
            };

        let h = self.config.hidden_size;
        let q_out = self.config.num_attention_heads * self.config.head_dim;
        let kv_out = self.config.num_key_value_heads * self.config.head_dim;
        let m = &self.config.moe;
        let mtp_experts = mtp.mlp.switch_w1.num_experts;
        let mut replaced = 0usize;

        if sf.tensors.contains_key("mtp.norm_e.weight") {
            mtp.norm_e = load_bf16_1d("mtp.norm_e.weight", h)?;
            replaced += 1;
        }
        if sf.tensors.contains_key("mtp.norm_h.weight") {
            mtp.norm_h = load_bf16_1d("mtp.norm_h.weight", h)?;
            replaced += 1;
        }
        if sf.tensors.contains_key("mtp.linear.weight") {
            mtp.linear = load_override_linear("mtp.linear", h * 2, h)?;
            replaced += 1;
        }
        if sf.tensors.contains_key("mtp.out_norm.weight") {
            mtp.out_norm = load_bf16_1d("mtp.out_norm.weight", h)?;
            replaced += 1;
        }
        if sf.tensors.contains_key("mtp.layer.input_layernorm.weight") {
            mtp.input_layernorm = load_bf16_1d("mtp.layer.input_layernorm.weight", h)?;
            replaced += 1;
        }
        if sf.tensors.contains_key("mtp.layer.post_attention_layernorm.weight") {
            mtp.post_attention_layernorm =
                load_bf16_1d("mtp.layer.post_attention_layernorm.weight", h)?;
            replaced += 1;
        }
        if sf.tensors.contains_key("mtp.layer.shortcut_pre_norm.weight") {
            mtp.shortcut_pre_norm = load_bf16_1d("mtp.layer.shortcut_pre_norm.weight", h)?;
            replaced += 1;
        }
        if sf.tensors.contains_key("mtp.layer.self_attn.q_proj.weight") {
            mtp.self_attn.q_proj = load_override_linear("mtp.layer.self_attn.q_proj", h, q_out)?;
            replaced += 1;
        }
        if sf.tensors.contains_key("mtp.layer.self_attn.k_proj.weight") {
            mtp.self_attn.k_proj = load_override_linear("mtp.layer.self_attn.k_proj", h, kv_out)?;
            replaced += 1;
        }
        if sf.tensors.contains_key("mtp.layer.self_attn.v_proj.weight") {
            mtp.self_attn.v_proj = load_override_linear("mtp.layer.self_attn.v_proj", h, kv_out)?;
            replaced += 1;
        }
        if sf.tensors.contains_key("mtp.layer.self_attn.o_proj.weight") {
            mtp.self_attn.o_proj = load_override_linear("mtp.layer.self_attn.o_proj", q_out, h)?;
            replaced += 1;
        }
        if sf.tensors.contains_key("mtp.layer.mlp.gate.weight") {
            mtp.mlp.gate = load_override_linear("mtp.layer.mlp.gate", h, mtp_experts)?;
            replaced += 1;
        }
        if sf.tensors.contains_key("mtp.layer.mlp.router_biases") {
            mtp.mlp.router_biases = load_f32_1d("mtp.layer.mlp.router_biases", mtp_experts)?;
            replaced += 1;
        }
        if sf.tensors.contains_key("mtp.layer.mlp.routed_expert_down_proj.weight") {
            mtp.mlp.routed_expert_down_proj = load_override_linear(
                "mtp.layer.mlp.routed_expert_down_proj",
                h,
                m.expert_latent_dim,
            )?;
            replaced += 1;
        }
        if sf.tensors.contains_key("mtp.layer.mlp.routed_expert_up_proj.weight") {
            mtp.mlp.routed_expert_up_proj = load_override_linear(
                "mtp.layer.mlp.routed_expert_up_proj",
                m.expert_latent_dim,
                h,
            )?;
            replaced += 1;
        }
        if sf.tensors.contains_key("mtp.layer.mlp.routed_expert_norm.weight") {
            mtp.mlp.routed_expert_norm =
                load_bf16_1d("mtp.layer.mlp.routed_expert_norm.weight", m.expert_latent_dim)?;
            replaced += 1;
        }
        if sf.tensors.contains_key("mtp.layer.mlp.shared_experts.w1.weight") {
            mtp.mlp.shared_w1 = load_override_linear(
                "mtp.layer.mlp.shared_experts.w1",
                h,
                m.expert_hidden_dim,
            )?;
            replaced += 1;
        }
        if sf.tensors.contains_key("mtp.layer.mlp.shared_experts.w2.weight") {
            mtp.mlp.shared_w2 = load_override_linear(
                "mtp.layer.mlp.shared_experts.w2",
                m.expert_hidden_dim,
                h,
            )?;
            replaced += 1;
        }

        ensure!(
            replaced > 0,
            "MTP override {} contained no recognized mtp.* tensors",
            path.display()
        );
        Ok(replaced)
    }
}

/// Pure-CPU checkpoint inspection summary (ZERO Metal/GPU calls).
#[derive(Debug, Clone)]
pub struct CheckpointSummary {
    pub model_dir: String,
    pub shard_count: usize,
    pub total_gib: f64,
    pub tensor_count: usize,
    pub trunk_quant_summary: String,
    pub mxfp4_expert_tensors: usize,
    pub detected_num_experts: usize,
    pub has_mtp_weights: bool,
    pub missing_required: Vec<String>,
}

/// Verify and summarize a NemoChonk MLX checkpoint strictly on CPU (no Metal allocation).
pub fn inspect_checkpoint_cpu(model_dir: &Path) -> Result<(NemoChonkConfig, CheckpointSummary)> {
    let config = NemoChonkConfig::from_dir(model_dir)?;
    let index = SafetensorsIndex::open(model_dir)?;

    let mut missing = Vec::new();
    for req in [
        "model.embed_tokens.weight",
        "model.head_read_weight",
        "model.norm.weight",
        "lm_head.weight",
    ] {
        if !index.contains(req) {
            missing.push(req.to_string());
        }
    }

    let mut mxfp4_expert_tensors = 0usize;
    let mut detected_num_experts = config.moe.num_experts;
    for blk in &config.blocks {
        let bp = format!("model.layers.{}", blk.index);
        if blk.has_moe() {
            let w1 = format!("{bp}.mlp.switch_mlp.w1.weight");
            let w2 = format!("{bp}.mlp.switch_mlp.w2.weight");
            if let Some(info) = index.info(&w1) {
                mxfp4_expert_tensors += 1;
                if let Some(&e) = info.shape.first() {
                    detected_num_experts = e;
                }
            } else {
                missing.push(w1);
            }
            if index.contains(&w2) {
                mxfp4_expert_tensors += 1;
            } else {
                missing.push(w2);
            }
        }
    }

    let has_mtp_weights = index.contains("mtp.linear.weight")
        && index.contains("mtp.layer.mlp.switch_mlp.w1.weight");
    if has_mtp_weights {
        mxfp4_expert_tensors += 2;
    }

    let trunk_quant_summary = if let Some(q) = config.quantization.default_trunk {
        format!("affine Q{} g{}", q.bits, q.group_size)
    } else if index.contains("model.layers.0.linear_attn.q_proj.scales") {
        "quantized affine".to_string()
    } else {
        "BF16 unquantized".to_string()
    };

    let summary = CheckpointSummary {
        model_dir: model_dir.display().to_string(),
        shard_count: index.shards.len(),
        total_gib: index.total_bytes as f64 / (1024.0 * 1024.0 * 1024.0),
        tensor_count: index.tensors.len(),
        trunk_quant_summary,
        mxfp4_expert_tensors,
        detected_num_experts,
        has_mtp_weights,
        missing_required: missing,
    };
    Ok((config, summary))
}

impl NemoChonkWeights {
    /// Load a NemoChonk MLX checkpoint zero-copy into Metal unified memory.
    pub fn load(ctx: &MetalContext, model_dir: &Path) -> Result<Self> {
        let config = NemoChonkConfig::from_dir(model_dir)?;
        let mut index = SafetensorsIndex::open(model_dir)?;
        let shard_buffers = index.load_shards_metal_aligned(ctx)?;

        let loader = WeightLoader {
            ctx,
            index: &index,
            shard_buffers: &shard_buffers,
            config: &config,
        };

        let embed_tokens =
            loader.load_linear("model.embed_tokens", config.hidden_size, config.vocab_size)?;
        let head_read_weight = loader.load_f32_buf(
            "model.head_read_weight",
            config.wide_residual.num_residuals,
        )?;
        let final_norm = loader.load_slice("model.norm.weight")?;
        let lm_head = if config.tie_word_embeddings && !index.contains("lm_head.weight") {
            loader.load_linear("model.embed_tokens", config.hidden_size, config.vocab_size)?
        } else {
            loader.load_linear("lm_head", config.hidden_size, config.vocab_size)?
        };

        let mut layers = Vec::with_capacity(config.num_blocks());
        for blk in &config.blocks {
            let bp = format!("model.layers.{}", blk.index);
            let input_layernorm = loader.load_slice(&format!("{bp}.input_layernorm.weight"))?;
            let attn_conn = loader.load_wide_conn(&format!("{bp}.attn_conn"))?;

            let mixer = match blk.mixer {
                MixerKind::Gdp => MixerWeights::Gdp(loader.load_gdp(&format!("{bp}.linear_attn"))?),
                MixerKind::Dsa => MixerWeights::Dsa(loader.load_dsa(&format!("{bp}.self_attn"))?),
            };

            let (post_attention_layernorm, ffn_conn) = if blk.has_ffn() {
                (
                    Some(loader.load_slice(&format!("{bp}.post_attention_layernorm.weight"))?),
                    Some(loader.load_wide_conn(&format!("{bp}.ffn_conn"))?),
                )
            } else {
                (None, None)
            };

            let (shortcut_read_weight, shortcut_pre_norm, ffn) = match blk.ffn {
                FfnKind::None => (None, None, FfnWeights::None),
                FfnKind::Dense => {
                    let w1 = loader.load_linear(
                        &format!("{bp}.mlp.w1"),
                        config.hidden_size,
                        config.intermediate_size,
                    )?;
                    let w2 = loader.load_linear(
                        &format!("{bp}.mlp.w2"),
                        config.intermediate_size,
                        config.hidden_size,
                    )?;
                    (None, None, FfnWeights::Dense(DenseFfnWeights { w1, w2 }))
                }
                FfnKind::LatentMoE => {
                    let srw = loader.load_f32_buf(
                        &format!("{bp}.shortcut_read_weight"),
                        config.wide_residual.num_residuals,
                    )?;
                    let spn = loader.load_slice(&format!("{bp}.shortcut_pre_norm.weight"))?;
                    let moe = loader.load_latent_moe(&format!("{bp}.mlp"))?;
                    (Some(srw), Some(spn), FfnWeights::LatentMoE(moe))
                }
            };

            layers.push(DecoderLayerWeights {
                input_layernorm,
                attn_conn,
                mixer,
                post_attention_layernorm,
                ffn_conn,
                shortcut_read_weight,
                shortcut_pre_norm,
                ffn,
            });
        }

        let mtp = if config.has_mtp() && index.contains("mtp.linear.weight") {
            Some(loader.load_mtp()?)
        } else {
            None
        };

        Ok(Self {
            _index: index,
            _shard_buffers: shard_buffers,
            config,
            embed_tokens,
            head_read_weight,
            final_norm,
            lm_head,
            layers,
            mtp,
        })
    }
}

struct WeightLoader<'a> {
    ctx: &'a MetalContext,
    index: &'a SafetensorsIndex,
    shard_buffers: &'a [Buffer],
    config: &'a NemoChonkConfig,
}

impl<'a> WeightLoader<'a> {
    fn slice_from_info(&self, info: &TensorInfo) -> TensorSlice {
        TensorSlice {
            buf: self.shard_buffers[info.shard_idx].clone(),
            offset: info.file_offset,
            shape: info.shape.clone(),
            dtype: info.dtype,
        }
    }

    fn load_slice(&self, name: &str) -> Result<TensorSlice> {
        let info = self
            .index
            .info(name)
            .ok_or_else(|| anyhow!("missing tensor {name:?}"))?;
        Ok(self.slice_from_info(info))
    }

    fn load_f32_buf(&self, name: &str, expected_len: usize) -> Result<Buffer> {
        let info = self
            .index
            .info(name)
            .ok_or_else(|| anyhow!("missing tensor {name:?}"))?;
        let shard = &self.shard_buffers[info.shard_idx];
        let end = info.file_offset + info.nbytes;
        let all = crate::metal::buf_as_slice::<u8>(shard, end);
        let bytes = &all[info.file_offset..end];
        let vals = crate::safetensors::decode_to_f32(info.dtype, bytes)?;
        ensure!(
            vals.len() == expected_len,
            "tensor {name:?} len {} != {expected_len}",
            vals.len()
        );
        self.ctx.alloc_shared_bytes(bytemuck::cast_slice(&vals))
    }

    fn load_wide_conn(&self, prefix: &str) -> Result<WideConnWeights> {
        let n = self.config.wide_residual.num_residuals;
        Ok(WideConnWeights {
            read_weight: self.load_f32_buf(&format!("{prefix}.read_weight"), n)?,
            write_weight: self.load_f32_buf(&format!("{prefix}.write_weight"), n)?,
            retain_weight: self.load_f32_buf(&format!("{prefix}.retain_weight"), n)?,
        })
    }

    fn load_linear(&self, prefix: &str, in_dim: usize, out_dim: usize) -> Result<QLinear> {
        let w_name = format!("{prefix}.weight");
        let s_name = format!("{prefix}.scales");
        let b_name = format!("{prefix}.biases");
        let w = self.load_slice(&w_name)?;

        if self.index.contains(&s_name) && self.index.contains(&b_name) {
            let s = self.load_slice(&s_name)?;
            let b = self.load_slice(&b_name)?;
            ensure!(
                w.dtype == DType::U32,
                "quantized affine linear {w_name:?} must be U32, got {:?}",
                w.dtype
            );
            ensure!(
                w.shape.len() == 2 && w.shape[0] == out_dim,
                "linear {w_name:?} out_dim mismatch: {:?} vs {out_dim}",
                w.shape
            );
            let packed_cols = w.shape[1];
            let groups = *s
                .shape
                .last()
                .ok_or_else(|| anyhow!("invalid scales shape for {s_name:?}"))?;
            let group_size = in_dim / groups.max(1);
            ensure!(
                group_size == 64,
                "expected affine group_size=64 for {prefix:?}, got {group_size}"
            );
            let bits = (packed_cols * 32) / in_dim;
            let kind = match bits {
                4 => LinearKind::AffineQ4G64,
                6 => LinearKind::AffineQ6G64,
                8 => LinearKind::AffineQ8G64,
                other => bail!("unsupported affine bit-width {other} for {prefix:?}"),
            };
            Ok(QLinear {
                kind,
                in_dim,
                out_dim,
                group_size,
                weight: w,
                scales: Some(s),
                biases: Some(b),
            })
        } else {
            ensure!(
                w.dtype == DType::BF16 || w.dtype == DType::F32 || w.dtype == DType::F16,
                "unquantized linear {w_name:?} unexpected dtype {:?}",
                w.dtype
            );
            // If F32/F16, convert to BF16 shared buffer once on load so kernels stay uniform BF16.
            let weight = if w.dtype == DType::BF16 {
                w
            } else {
                let f32s = self.index.read_f32_vec(&w_name)?;
                let bf16s: Vec<u16> = f32s.iter().map(|&v| bf16::from_f32(v).to_bits()).collect();
                let buf = self.ctx.alloc_shared_bytes(bytemuck::cast_slice(&bf16s))?;
                TensorSlice {
                    buf,
                    offset: 0,
                    shape: w.shape,
                    dtype: DType::BF16,
                }
            };
            Ok(QLinear {
                kind: LinearKind::Bf16,
                in_dim,
                out_dim,
                group_size: 0,
                weight,
                scales: None,
                biases: None,
            })
        }
    }

    fn load_mxfp4_switch(
        &self,
        prefix: &str,
        num_experts: usize,
        in_dim: usize,
        out_dim: usize,
    ) -> Result<MxFp4SwitchLinear> {
        let w_name = format!("{prefix}.weight");
        let s_name = format!("{prefix}.scales");
        let weight = self.load_slice(&w_name)?;
        let scales = self.load_slice(&s_name)?;
        ensure!(
            weight.dtype == DType::U32 && scales.dtype == DType::U8,
            "MXFP4 switch linear {prefix:?} expected (U32, U8), got ({:?}, {:?})",
            weight.dtype,
            scales.dtype
        );
        ensure!(
            weight.shape == [num_experts, out_dim, in_dim / 8],
            "MXFP4 {w_name:?} shape {:?} != [{num_experts}, {out_dim}, {}]",
            weight.shape,
            in_dim / 8
        );
        ensure!(
            scales.shape == [num_experts, out_dim, in_dim / 32],
            "MXFP4 {s_name:?} shape {:?} != [{num_experts}, {out_dim}, {}]",
            scales.shape,
            in_dim / 32
        );
        if let Some(spec) = self.config.quantization.for_prefix(prefix) {
            if spec.mode == QuantMode::MxFp4 {
                ensure!(spec.bits == 4 && spec.group_size == 32);
            }
        }
        Ok(MxFp4SwitchLinear {
            num_experts,
            in_dim,
            out_dim,
            weight,
            scales,
        })
    }

    fn load_gdp(&self, p: &str) -> Result<GdpLayerWeights> {
        let g = &self.config.gdp;
        let h = self.config.hidden_size;
        Ok(GdpLayerWeights {
            q_proj: self.load_linear(&format!("{p}.q_proj"), h, g.d_q())?,
            k_proj: self.load_linear(&format!("{p}.k_proj"), h, g.d_k())?,
            v_proj: self.load_linear(&format!("{p}.v_proj"), h, g.d_v())?,
            o_gate: self.load_linear(&format!("{p}.o_gate"), h, g.v_inner())?,
            o_proj: self.load_linear(&format!("{p}.o_proj"), g.v_inner(), h)?,
            decay_proj: self.load_linear(&format!("{p}.decay_proj"), h, g.n_v_heads)?,
            beta_proj: self.load_linear(
                &format!("{p}.beta_proj"),
                h,
                g.n_v_heads * g.num_householder,
            )?,
            conv1d: self.load_slice(&format!("{p}.conv1d.weight"))?,
            a_log: self.load_slice(&format!("{p}.A_log"))?,
            dt_bias: self.load_slice(&format!("{p}.dt_bias"))?,
            o_norm: self.load_slice(&format!("{p}.o_norm"))?,
        })
    }

    fn load_dsa(&self, p: &str) -> Result<DsaLayerWeights> {
        let h = self.config.hidden_size;
        let q_out = self.config.num_attention_heads * self.config.head_dim;
        let kv_out = self.config.num_key_value_heads * self.config.head_dim;
        let idx = &self.config.dsa;
        let ip = format!("{p}.indexer");
        Ok(DsaLayerWeights {
            q_proj: self.load_linear(&format!("{p}.q_proj"), h, q_out)?,
            k_proj: self.load_linear(&format!("{p}.k_proj"), h, kv_out)?,
            v_proj: self.load_linear(&format!("{p}.v_proj"), h, kv_out)?,
            o_proj: self.load_linear(&format!("{p}.o_proj"), q_out, h)?,
            indexer: IndexerWeights {
                q_input_norm_w: self.load_slice(&format!("{ip}.q_input_norm.weight"))?,
                q_input_norm_b: self.load_slice(&format!("{ip}.q_input_norm.bias"))?,
                wq_b: self.load_linear(&format!("{ip}.wq_b"), h, idx.n_heads * idx.head_dim)?,
                wk: self.load_linear(&format!("{ip}.wk"), h, idx.head_dim)?,
                k_norm_w: self.load_slice(&format!("{ip}.k_norm.weight"))?,
                k_norm_b: self.load_slice(&format!("{ip}.k_norm.bias"))?,
                weights_proj: self.load_linear(&format!("{ip}.weights_proj"), h, idx.n_heads)?,
            },
        })
    }

    fn load_latent_moe(&self, p: &str) -> Result<LatentMoEWeights> {
        let h = self.config.hidden_size;
        let m = &self.config.moe;
        // Infer per-layer expert count from router_biases / switch_w1 so REAP v2 (384 trunk + 512 MTP)
        // and Layer-Adaptive Non-Uniform REAP-384-Flex load natively with zero config changes!
        let layer_experts = self
            .index
            .info(&format!("{p}.router_biases"))
            .and_then(|info| info.shape.first().copied())
            .unwrap_or(m.num_experts);
        Ok(LatentMoEWeights {
            gate: self.load_linear(&format!("{p}.gate"), h, layer_experts)?,
            router_biases: self.load_slice(&format!("{p}.router_biases"))?,
            routed_expert_down_proj: self.load_linear(
                &format!("{p}.routed_expert_down_proj"),
                h,
                m.expert_latent_dim,
            )?,
            routed_expert_up_proj: self.load_linear(
                &format!("{p}.routed_expert_up_proj"),
                m.expert_latent_dim,
                h,
            )?,
            routed_expert_norm: self.load_slice(&format!("{p}.routed_expert_norm.weight"))?,
            shared_w1: self.load_linear(
                &format!("{p}.shared_experts.w1"),
                h,
                m.expert_hidden_dim,
            )?,
            shared_w2: self.load_linear(
                &format!("{p}.shared_experts.w2"),
                m.expert_hidden_dim,
                h,
            )?,
            switch_w1: self.load_mxfp4_switch(
                &format!("{p}.switch_mlp.w1"),
                layer_experts,
                m.expert_latent_dim,
                m.expert_hidden_dim,
            )?,
            switch_w2: self.load_mxfp4_switch(
                &format!("{p}.switch_mlp.w2"),
                layer_experts,
                m.expert_hidden_dim,
                m.expert_latent_dim,
            )?,
        })
    }

    fn load_mtp(&self) -> Result<MtpLayerWeights> {
        let h = self.config.hidden_size;
        Ok(MtpLayerWeights {
            norm_e: self.load_slice("mtp.norm_e.weight")?,
            norm_h: self.load_slice("mtp.norm_h.weight")?,
            linear: self
                .load_linear("mtp.linear", h * 2, h)
                .context("loading mtp.linear")?,
            out_norm: self.load_slice("mtp.out_norm.weight")?,
            input_layernorm: self.load_slice("mtp.layer.input_layernorm.weight")?,
            post_attention_layernorm: self
                .load_slice("mtp.layer.post_attention_layernorm.weight")?,
            shortcut_pre_norm: self.load_slice("mtp.layer.shortcut_pre_norm.weight")?,
            self_attn: self.load_dsa("mtp.layer.self_attn")?,
            mlp: self.load_latent_moe("mtp.layer.mlp")?,
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn ue8m0_and_mxfp4_block_dequant_bit_exact() {
        // Test every UE8M0 regime: normal powers of 2, exponent 0 (2^-127), and 255 (NaN).
        assert_eq!(ue8m0_to_f32(127), 1.0);
        assert_eq!(ue8m0_to_f32(128), 2.0);
        assert_eq!(ue8m0_to_f32(126), 0.5);
        assert_eq!(ue8m0_to_f32(130), 8.0);
        assert_eq!(ue8m0_to_f32(1), f32::from_bits(1u32 << 23));
        assert_eq!(ue8m0_to_f32(0), f32::from_bits(0x0040_0000));
        assert!(ue8m0_to_f32(255).is_nan());

        // Pack all 16 E2M1 codes twice across 32 lanes with scale = 2^(129-127) = 4.0.
        let mut codes = [0u8; 32];
        for i in 0..32 {
            codes[i] = (i % 16) as u8;
        }
        let packed = pack_mxfp4_nibbles(&codes);
        let deq = dequant_mxfp4_block(&packed, 129);
        for i in 0..32 {
            let expected = E2M1_LUT[i % 16] * 4.0;
            assert_eq!(
                deq[i].to_bits(),
                expected.to_bits(),
                "lane {i} mismatch: got {} expected {}",
                deq[i],
                expected
            );
        }
    }

    #[test]
    fn affine_q4_q6_q8_g64_bit_exact_roundtrip() {
        let scale = 0.125f32;
        let bias = -2.5f32;

        // Q4 g64
        let mut c4 = [0u8; 64];
        for i in 0..64 {
            c4[i] = (i % 16) as u8;
        }
        let p4 = pack_affine_q4_g64(&c4);
        let d4 = dequant_affine_q4_g64(&p4, scale, bias);
        for i in 0..64 {
            let exp = (c4[i] as f32).mul_add(scale, bias);
            assert_eq!(d4[i].to_bits(), exp.to_bits());
        }

        // Q6 g64 (tests unaligned 6-bit word boundary crossings at indices 5, 10, 15, ...)
        let mut c6 = [0u8; 64];
        for i in 0..64 {
            c6[i] = ((i * 13 + 7) % 64) as u8;
        }
        let p6 = pack_affine_q6_g64(&c6);
        let d6 = dequant_affine_q6_g64(&p6, scale, bias);
        for i in 0..64 {
            let exp = (c6[i] as f32).mul_add(scale, bias);
            assert_eq!(d6[i].to_bits(), exp.to_bits(), "Q6 lane {i} mismatch");
        }

        // Q8 g64
        let mut c8 = [0u8; 64];
        for i in 0..64 {
            c8[i] = ((i * 4 + 3) % 256) as u8;
        }
        let p8 = pack_affine_q8_g64(&c8);
        let d8 = dequant_affine_q8_g64(&p8, scale, bias);
        for i in 0..64 {
            let exp = (c8[i] as f32).mul_add(scale, bias);
            assert_eq!(d8[i].to_bits(), exp.to_bits());
        }
    }
}
