//! Native Pure-Rust Metal 3.2 DFlash2 + Tree-DFlash2 block-diffusion drafter for NemoChonk-Nano-95B.
//!
//! Implements the exact `DFlash2DraftModel` (`tap_mode = "block_readout"`) contract:
//! - Captures 5 target block readouts (`target_layer_ids = [0, 10, 19, 29, 39]`)
//! - 5-layer hybrid sliding-window (`W=4096`, RoPE) + global (`W=16384`, NoPE layer 4) GQA (24Q/8KV)
//! - 4-tap `GroupedDynamicCausalConv` (`group_size=16`, `kernel_size=4`)
//! - On-load parallel CPU affine Q4_G64 / Q8_G64 / BF16 weight quantization (`CHONKMETAL_DF2_BITS`)
//! - Reuses target `embed_tokens` + `lm_head` (or SLC-hot `CMSHORT1` shortlist)
//! - GPU `CandidateSelector` (`rank=256`, `top_k=32`) best-first tree builder (`<= 15` draft nodes + root = 16!)
//! - 100% lossless verification against exact target trunk (`forward_trunk_tree`).

use std::collections::HashMap;
use std::path::{Path, PathBuf};
use std::time::Instant;

use anyhow::{anyhow, bail, ensure, Context, Result};
use bytemuck::{Pod, Zeroable};
use half::{bf16, f16};
use para_core::DrafterAdapterInfo;
use serde_json::Value;

use crate::config::NemoChonkConfig;
use crate::metal::{buf_as_mut_slice, buf_as_slice, Buffer, ComputePass, Grid, Kernel, MetalContext};
use crate::safetensors::{DType, SafetensorsFile};
use crate::speculate::{SpecTree, SpecTreeTopology, MAX_TREE_NODES};
use crate::weights::{pack_affine_q4_g64, LinearKind, QLinear, TensorSlice};

pub const DF2_MSL: &str = include_str!("dflash2.metal");
pub const DF2_GLOBAL_WINDOW: usize = 4096;
pub const DF2_MAX_GLOBAL_WINDOW: usize = 16384;
pub const DF2_ABSORB_CHUNK: usize = 512;
pub const DF2_KEY_BLOCK: usize = 256;
pub const DF2_HEAD_DIM: usize = 128;
pub const DF2_MAX_LAYERS: usize = 8;
pub const DF2_MAX_TAPS: usize = 8;

/// Validated `DFlash2DraftModel` configuration parsed from `config.json`.
#[derive(Debug, Clone)]
pub struct DFlash2Config {
    pub num_layers: usize,
    pub num_heads: usize,
    pub num_kv_heads: usize,
    pub hidden_size: usize,
    pub intermediate_size: usize,
    pub vocab_size: usize,
    pub sliding_window: usize,
    pub global_window: usize,
    pub block_size: usize,
    pub mask_token_id: u32,
    pub selector_rank: usize,
    pub selector_top_k: usize,
    pub conv_group_size: usize,
    pub conv_kernel_size: usize,
    pub target_layer_ids: Vec<usize>,
    pub is_global_layer: Vec<bool>,
    pub use_rope_layer: Vec<bool>,
    pub rope_theta: f32,
    pub rms_norm_eps: f32,
    pub final_logit_softcapping: f32,
}

impl DFlash2Config {
    pub fn q_width(&self) -> usize {
        self.num_heads * DF2_HEAD_DIM
    }

    pub fn kv_width(&self) -> usize {
        self.num_kv_heads * DF2_HEAD_DIM
    }

    pub fn tap_width(&self) -> usize {
        self.target_layer_ids.len() * self.hidden_size
    }

    pub fn conv_groups(&self) -> usize {
        self.hidden_size / self.conv_group_size
    }

    pub fn dyn_width(&self) -> usize {
        2 * self.conv_kernel_size * self.conv_groups()
    }

    pub fn layer_span(&self, layer: usize) -> usize {
        if self.is_global_layer[layer] {
            self.global_window
        } else {
            self.sliding_window
        }
    }

    /// Runtime attention window span for `layer` (cached from `CHONKMETAL_DF2_GLOBAL_WINDOW`
    /// at load time; defaults to `4096`, overridable up to `16384`).
    #[inline]
    pub fn effective_layer_span(&self, layer: usize) -> usize {
        self.layer_span(layer)
    }

    pub fn layer_ring(&self, layer: usize) -> usize {
        let raw = self.layer_span(layer) + self.block_size;
        raw.div_ceil(128) * 128
    }

    pub fn max_span(&self) -> usize {
        (0..self.num_layers)
            .map(|i| self.layer_span(i))
            .max()
            .unwrap_or(self.sliding_window)
    }

    pub fn max_key_blocks(&self) -> usize {
        (self.max_span() + self.block_size).div_ceil(DF2_KEY_BLOCK) + 1
    }

    /// Returns tap slot index `0..taps` if `block_idx` is in `target_layer_ids`.
    #[inline]
    pub fn tap_slot_of(&self, block_idx: usize) -> Option<usize> {
        self.target_layer_ids.iter().position(|&id| id == block_idx)
    }

    pub fn from_json_str(json_str: &str, target: &NemoChonkConfig) -> Result<Self> {
        let v: Value = serde_json::from_str(json_str).context("invalid DFlash2 config.json")?;
        let obj = v.as_object().ok_or_else(|| anyhow!("config.json root must be object"))?;

        let archs = obj
            .get("architectures")
            .and_then(|a| a.as_array())
            .ok_or_else(|| anyhow!("missing architectures in DFlash2 config.json"))?;
        ensure!(
            archs.iter().any(|x| x.as_str() == Some("DFlash2DraftModel")),
            "not a DFlash2DraftModel checkpoint"
        );

        let dc = obj
            .get("dflash_config")
            .and_then(|x| x.as_object())
            .ok_or_else(|| anyhow!("missing dflash_config object"))?;

        if let Some(tm) = dc.get("tap_mode").and_then(|x| x.as_str()) {
            ensure!(
                tm == "block_readout",
                "unsupported DFlash2 tap_mode {tm:?} (expected \"block_readout\")"
            );
        }
        if let Some(ic) = obj.get("is_causal").and_then(|x| x.as_bool()) {
            ensure!(!ic, "NemoChonk DFlash2 expects is_causal=false");
        }

        let u_obj = |m: &serde_json::Map<String, Value>, k: &str| -> Result<usize> {
            m.get(k)
                .and_then(|x| x.as_u64())
                .map(|n| n as usize)
                .ok_or_else(|| anyhow!("missing integer key {k:?} in DFlash2 config.json"))
        };
        let f_obj = |m: &serde_json::Map<String, Value>, k: &str| -> Result<f32> {
            m.get(k)
                .and_then(|x| x.as_f64())
                .map(|n| n as f32)
                .ok_or_else(|| anyhow!("missing float key {k:?} in DFlash2 config.json"))
        };

        let num_layers = u_obj(obj, "num_hidden_layers")?;
        let num_heads = u_obj(obj, "num_attention_heads")?;
        let num_kv_heads = u_obj(obj, "num_key_value_heads")?;
        let hidden_size = u_obj(obj, "hidden_size")?;
        let intermediate_size = u_obj(obj, "intermediate_size")?;
        let vocab_size = u_obj(obj, "vocab_size")?;
        let sliding_window = u_obj(obj, "sliding_window")?;
        let head_dim = obj.get("head_dim").and_then(|x| x.as_u64()).unwrap_or(128) as usize;
        let rms_norm_eps = f_obj(obj, "rms_norm_eps")?;
        let rope_theta = obj
            .get("rope_parameters")
            .and_then(|rp| rp.get("rope_theta"))
            .and_then(|x| x.as_f64())
            .map(|n| n as f32)
            .or_else(|| f_obj(obj, "rope_theta").ok())
            .unwrap_or(10000.0);

        let block_size = u_obj(dc, "block_size")?;
        let mask_token_id = u_obj(dc, "mask_token_id")? as u32;
        let selector_rank = u_obj(dc, "selector_rank")?;
        let selector_top_k = u_obj(dc, "selector_top_k")?;
        let conv_group_size = u_obj(dc, "conv_group_size")?;
        let conv_kernel_size = u_obj(dc, "conv_kernel_size")?;
        let final_logit_softcapping = dc
            .get("final_logit_softcapping")
            .and_then(|x| x.as_f64())
            .map(|n| n as f32)
            .unwrap_or(0.0);

        let target_layer_ids: Vec<usize> = dc
            .get("target_layer_ids")
            .and_then(|x| x.as_array())
            .ok_or_else(|| anyhow!("missing target_layer_ids"))?
            .iter()
            .map(|v| {
                v.as_u64()
                    .map(|n| n as usize)
                    .ok_or_else(|| anyhow!("invalid target_layer_id"))
            })
            .collect::<Result<Vec<_>>>()?;

        ensure!((1..=DF2_MAX_LAYERS).contains(&num_layers), "unsupported DFlash2 layers={num_layers}");
        ensure!(head_dim == DF2_HEAD_DIM, "unsupported DFlash2 head_dim={head_dim}");
        ensure!(
            hidden_size == target.hidden_size && vocab_size == target.vocab_size,
            "DFlash2 geometry ({hidden_size}, {vocab_size}) does not match target ({}, {})",
            target.hidden_size,
            target.vocab_size
        );
        ensure!(
            (2..=16).contains(&block_size),
            "unsupported DFlash2 block_size={block_size}"
        );
        ensure!(
            (1..=DF2_MAX_TAPS).contains(&target_layer_ids.len()),
            "unsupported target_layer_ids len {}",
            target_layer_ids.len()
        );
        for &tid in &target_layer_ids {
            ensure!(tid < target.num_hidden_layers, "target_layer_id {tid} out of bounds");
        }
        ensure!(num_heads % num_kv_heads == 0 && num_heads / num_kv_heads <= 4);
        ensure!(hidden_size % conv_group_size == 0);
        ensure!(selector_rank == 256 && selector_top_k <= 32);

        let mut is_global_layer = vec![false; num_layers];
        if let Some(lt) = obj.get("layer_types").and_then(|x| x.as_array()) {
            ensure!(lt.len() == num_layers, "layer_types len mismatch");
            for (i, item) in lt.iter().enumerate() {
                match item.as_str() {
                    Some("full_attention") => is_global_layer[i] = true,
                    Some("sliding_attention") => is_global_layer[i] = false,
                    other => bail!("unsupported DFlash2 layer_type {other:?}"),
                }
            }
        }

        let mut use_rope_layer = vec![true; num_layers];
        if let Some(nr) = obj.get("no_rope_layers").and_then(|x| x.as_array()) {
            for item in nr {
                let idx = item
                    .as_u64()
                    .ok_or_else(|| anyhow!("invalid no_rope_layers entry"))?
                    as usize;
                ensure!(idx < num_layers, "no_rope_layers index {idx} out of bounds");
                use_rope_layer[idx] = false;
            }
        }

        let global_window = std::env::var("CHONKMETAL_DF2_GLOBAL_WINDOW")
            .ok()
            .and_then(|s| s.parse::<usize>().ok())
            .map(|w| w.clamp(256, DF2_MAX_GLOBAL_WINDOW))
            .unwrap_or(DF2_GLOBAL_WINDOW);

        Ok(Self {
            num_layers,
            num_heads,
            num_kv_heads,
            hidden_size,
            intermediate_size,
            vocab_size,
            sliding_window,
            global_window,
            block_size,
            mask_token_id,
            selector_rank,
            selector_top_k,
            conv_group_size,
            conv_kernel_size,
            target_layer_ids,
            is_global_layer,
            use_rope_layer,
            rope_theta,
            rms_norm_eps,
            final_logit_softcapping,
        })
    }

    pub fn from_dir(dir: &Path, target: &NemoChonkConfig) -> Result<Self> {
        let cfg_path = dir.join("config.json");
        let text = std::fs::read_to_string(&cfg_path)
            .with_context(|| format!("failed to read {}", cfg_path.display()))?;
        Self::from_json_str(&text, target)
    }

    /// Quick probe whether `dir` is a valid `DFlash2DraftModel` checkpoint directory.
    pub fn is_dflash2_dir(path: &Path) -> bool {
        let dir = if path.is_dir() {
            path
        } else {
            match path.parent() {
                Some(p) => p,
                None => return false,
            }
        };
        let cfg_path = dir.join("config.json");
        let Ok(text) = std::fs::read_to_string(&cfg_path) else {
            return false;
        };
        let Ok(v) = serde_json::from_str::<Value>(&text) else {
            return false;
        };
        v.get("architectures")
            .and_then(|a| a.as_array())
            .is_some_and(|arr| arr.iter().any(|x| x.as_str() == Some("DFlash2DraftModel")))
    }
}

// ----------------------------------------------------------------------------
// Metal Param Structs (byte-exact match with `src/dflash2.metal`)
// ----------------------------------------------------------------------------

#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
pub struct Df2TapArgs {
    pub rows: u32,
    pub width: u32,
    pub taps: u32,
    pub at: u32,
}

#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
pub struct Df2GatherArgs {
    pub count: u32,
    pub row_elems: u32,
}

#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
pub struct Df2NormArgs {
    pub rows: u32,
    pub width: u32,
    pub eps: f32,
    pub _pad: u32,
}

#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
pub struct Df2ConvArgs {
    pub rows: u32,
    pub width: u32,
    pub block: u32,
    pub groups: u32,
    pub side: u32,
    pub taps: u32,
}

#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
pub struct Df2ConvNormArgs {
    pub rows: u32,
    pub width: u32,
    pub block: u32,
    pub groups: u32,
    pub side: u32,
    pub taps: u32,
    pub eps: f32,
    pub _pad: u32,
}

#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
pub struct Df2PrepArgs {
    pub rows: u32,
    pub heads: u32,
    pub kv_heads: u32,
    pub pos0: u32,
    pub stride: u32,
    pub q_off: u32,
    pub k_off: u32,
    pub v_off: u32,
    pub ring: u32,
    pub rope: u32,
    pub eps: f32,
    pub theta: f32,
}

#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
pub struct Df2AttendArgs {
    pub rows: u32,
    pub pos0: u32,
    pub heads: u32,
    pub groups: u32,
    pub blocks: u32,
    pub chunk: u32,
    pub first: u32,
    pub scale: f32,
    pub hi: u32,
    pub window: u32,
    pub ring: u32,
    pub floor: u32,
}

#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
pub struct Df2ActArgs {
    pub rows: u32,
    pub width: u32,
}

#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
pub struct Df2TopkArgs {
    pub rows: u32,
    pub vocab: u32,
    pub k: u32,
    pub stride: u32,
    pub chunks: u32,
    pub has_lut: u32,
}

#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
pub struct Df2WalkArgs {
    pub slots: u32,
    pub rank: u32,
    pub top: u32,
    pub vocab: u32,
    pub softcap: f32,
    pub inv_t: f32,
}

#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
pub struct Df2TreeWalkArgs {
    pub slots: u32,
    pub rank: u32,
    pub top: u32,
    pub vocab: u32,
    pub max_nodes: u32,
    pub root_branch: u32,
    pub deep_branch: u32,
    pub softcap: f32,
    pub inv_t: f32,
    pub min_prob: f32,
}

pub struct Df2Kernels {
    pub scatter_tap: Kernel,
    pub gather_taps: Kernel,
    pub resid_init_norm: Kernel,
    pub rms_norm: Kernel,
    pub gdc_prepare: Kernel,
    pub gdc_finish_add_norm: Kernel,
    pub prep_qkv: Kernel,
    pub attend_split: Kernel,
    pub attend_split_r4: Kernel,
    pub attend_merge: Kernel,
    pub swiglu: Kernel,
    pub topk32_part: Kernel,
    pub topk32_join: Kernel,
    pub walk: Kernel,
    pub tree_walk: Kernel,
}

impl Df2Kernels {
    pub fn compile(ctx: &MetalContext) -> Result<Self> {
        let k = |name: &'static str| ctx.kernel("dflash2", DF2_MSL, name);
        Ok(Self {
            scatter_tap: k("df2_scatter_tap")?,
            gather_taps: k("df2_gather_taps")?,
            resid_init_norm: k("df2_resid_init_norm")?,
            rms_norm: k("df2_rms_norm")?,
            gdc_prepare: k("df2_gdc_prepare")?,
            gdc_finish_add_norm: k("df2_gdc_finish_add_norm")?,
            prep_qkv: k("df2_prep_qkv")?,
            attend_split: k("df2_attend_split")?,
            attend_split_r4: k("df2_attend_split_r4")?,
            attend_merge: k("df2_attend_merge")?,
            swiglu: k("df2_swiglu")?,
            topk32_part: k("df2_topk32_part")?,
            topk32_join: k("df2_topk32_join")?,
            walk: k("df2_walk")?,
            tree_walk: k("df2_tree_walk")?,
        })
    }
}

// ----------------------------------------------------------------------------
// Parallel CPU On-Load Quantization (BF16 -> GPU-Private Affine Q4_G64 / Q8_G64 / BF16)
// ----------------------------------------------------------------------------

fn lookup_name<'a>(sf: &'a SafetensorsFile, base: &str) -> Result<String> {
    if sf.tensors.contains_key(base) {
        return Ok(base.to_string());
    }
    let alt = format!("model.{base}");
    if sf.tensors.contains_key(&alt) {
        return Ok(alt);
    }
    bail!("DFlash2 safetensors missing tensor {base:?}");
}

fn copy_bf16_private(
    ctx: &MetalContext,
    sf: &SafetensorsFile,
    base: &str,
    expected_shape: &[usize],
) -> Result<Buffer> {
    let key = lookup_name(sf, base)?;
    let (info, raw) = sf.bytes(&key)?;
    ensure!(
        info.dtype == DType::BF16 && info.shape == expected_shape,
        "DFlash2 tensor {key:?} mismatch: got {:?} {:?}, expected BF16 {:?}",
        info.dtype,
        info.shape,
        expected_shape
    );
    let stage = ctx.alloc_shared_bytes(raw)?;
    let priv_buf = ctx.alloc_private(raw.len())?;
    ctx.blit_copy_many(&[(&stage, &priv_buf, raw.len())])?;
    Ok(priv_buf)
}

fn copy_bf16_shared(
    ctx: &MetalContext,
    sf: &SafetensorsFile,
    base: &str,
    expected_shape: &[usize],
) -> Result<Buffer> {
    let key = lookup_name(sf, base)?;
    let (info, raw) = sf.bytes(&key)?;
    ensure!(
        info.dtype == DType::BF16 && info.shape == expected_shape,
        "DFlash2 tensor {key:?} mismatch: got {:?} {:?}, expected BF16 {:?}",
        info.dtype,
        info.shape,
        expected_shape
    );
    ctx.alloc_shared_bytes(raw)
}

// ----------------------------------------------------------------------------
// KV-Invariant Online LoRA Patch (`W_eff = W_base + scale * B @ A`)
// ----------------------------------------------------------------------------

/// One rank-`r` LoRA weight pair (`A: [r, in_dim]`, `B: [out_dim, r]`) folded in-place
/// into base BF16 weights before Q4_G64 / Q8_G64 / BF16 upload (`0.00 ms` runtime overhead).
#[derive(Debug, Clone)]
pub struct DrafterLoraPair {
    pub a: Vec<f32>,
    pub b: Vec<f32>,
    pub rank: usize,
    pub out_dim: usize,
    pub in_dim: usize,
    pub scale: f32,
}

/// Parsed DFlash2 LoRA adapter safetensors patch matching the `q4metal` / `paracode` contract.
#[derive(Debug, Clone)]
pub struct DrafterLoraPatch {
    pub pairs: HashMap<String, DrafterLoraPair>,
    pub info: DrafterAdapterInfo,
}

fn normalize_drafter_stem(weight_key: &str) -> String {
    let s = weight_key.strip_prefix("model.").unwrap_or(weight_key);
    s.strip_suffix(".weight").unwrap_or(s).to_string()
}

fn decode_tensor_f32(raw: &[u8], dtype: DType, count: usize) -> Result<Vec<f32>> {
    ensure!(
        raw.len() == count * dtype.elem_size(),
        "LoRA tensor byte length mismatch: got {}, expected {}",
        raw.len(),
        count * dtype.elem_size()
    );
    let mut out = Vec::with_capacity(count);
    match dtype {
        DType::F32 => {
            for ch in raw.chunks_exact(4) {
                out.push(f32::from_le_bytes([ch[0], ch[1], ch[2], ch[3]]));
            }
        }
        DType::BF16 => {
            for ch in raw.chunks_exact(2) {
                let bits = u16::from_le_bytes([ch[0], ch[1]]);
                out.push(f32::from_bits((bits as u32) << 16));
            }
        }
        DType::F16 => {
            for ch in raw.chunks_exact(2) {
                let bits = u16::from_le_bytes([ch[0], ch[1]]);
                out.push(f16::from_bits(bits).to_f32());
            }
        }
        other => bail!("unsupported DFlash2 LoRA dtype {other:?} (expected F32/F16/BF16)"),
    }
    Ok(out)
}

impl DrafterLoraPatch {
    pub fn load(path: &Path) -> Result<Self> {
        let sf = SafetensorsFile::open(path)
            .with_context(|| format!("failed to open DFlash2 LoRA {}", path.display()))?;
        ensure!(
            !sf.tensors.is_empty(),
            "DFlash2 LoRA {} contains zero tensors",
            path.display()
        );

        let meta_str = |k: &str| -> Option<String> { sf.metadata.get(k).cloned() };
        let explicit_scale = meta_str("scale")
            .and_then(|s| s.parse::<f32>().ok())
            .filter(|v| v.is_finite() && *v > 0.0);
        let meta_alpha = meta_str("alpha")
            .and_then(|s| s.parse::<f32>().ok())
            .filter(|v| v.is_finite() && *v > 0.0);
        let base_al = meta_str("base_al").and_then(|s| s.parse::<f64>().ok());
        let adapted_al = meta_str("adapted_al").and_then(|s| s.parse::<f64>().ok());
        let name = meta_str("name").unwrap_or_else(|| {
            path.file_stem()
                .and_then(|s| s.to_str())
                .unwrap_or("dflash2-lora")
                .to_string()
        });

        let mut raw_a: HashMap<String, (Vec<f32>, usize, usize)> = HashMap::new();
        let mut raw_b: HashMap<String, (Vec<f32>, usize, usize)> = HashMap::new();
        for (k, info) in &sf.tensors {
            if info.shape.len() != 2 {
                continue;
            }
            let d0 = info.shape[0];
            let d1 = info.shape[1];
            let norm_k = k.strip_prefix("model.").unwrap_or(k);
            if let Some(stem) = norm_k.strip_suffix(".lora_a") {
                let (_, raw) = sf.bytes(k)?;
                let vals = decode_tensor_f32(raw, info.dtype, d0 * d1)?;
                raw_a.insert(stem.to_string(), (vals, d0, d1));
            } else if let Some(stem) = norm_k.strip_suffix(".lora_b") {
                let (_, raw) = sf.bytes(k)?;
                let vals = decode_tensor_f32(raw, info.dtype, d0 * d1)?;
                raw_b.insert(stem.to_string(), (vals, d0, d1));
            }
        }

        let mut rank = 0usize;
        for &(_, r_a, _) in raw_a.values() {
            if rank == 0 {
                rank = r_a;
            }
        }
        let scale = explicit_scale
            .or_else(|| meta_alpha.map(|a| if rank > 0 { a / rank as f32 } else { a }))
            .unwrap_or(1.0);

        let mut pairs = HashMap::new();
        let mut kv_modified = false;
        for (stem, (a, r_a, in_dim)) in raw_a {
            let Some((b, out_dim, r_b)) = raw_b.remove(&stem) else {
                bail!("DFlash2 LoRA missing lora_b for '{stem}'");
            };
            ensure!(
                r_a == r_b && r_a > 0 && out_dim > 0 && in_dim > 0,
                "DFlash2 LoRA shape/rank mismatch for '{stem}': A=[{r_a}, {in_dim}], B=[{out_dim}, {r_b}]"
            );
            if stem == "fc" || stem.ends_with(".k_proj") || stem.ends_with(".v_proj") {
                kv_modified = true;
            }
            pairs.insert(
                stem,
                DrafterLoraPair {
                    a,
                    b,
                    rank: r_a,
                    out_dim,
                    in_dim,
                    scale,
                },
            );
        }
        ensure!(
            !pairs.is_empty(),
            "DFlash2 LoRA {} contains no lora_a/lora_b pairs",
            path.display()
        );

        let info = DrafterAdapterInfo {
            path: path.display().to_string(),
            name,
            rank,
            scale,
            tensors_applied: pairs.len(),
            kv_modified,
            base_al,
            adapted_al,
        };
        Ok(Self { pairs, info })
    }

    #[inline]
    pub fn get_for_weight(&self, weight_key: &str) -> Option<&DrafterLoraPair> {
        let stem = normalize_drafter_stem(weight_key);
        self.pairs.get(&stem)
    }
}

/// Returns true if `path` is a DFlash2 LoRA `.safetensors` patch (contains `.lora_a`/`.lora_b`,
/// not a full `DFlash2DraftModel` checkpoint containing `fc.weight`).
pub fn is_dflash2_lora_file(path: &Path) -> bool {
    if !path.is_file() {
        return false;
    }
    let Ok(sf) = SafetensorsFile::open(path) else {
        return false;
    };
    let has_full = sf
        .tensors
        .keys()
        .any(|k| k == "fc.weight" || k == "model.fc.weight");
    if has_full {
        return false;
    }
    let has_a = sf.tensors.keys().any(|k| k.ends_with(".lora_a"));
    let has_b = sf.tensors.keys().any(|k| k.ends_with(".lora_b"));
    has_a && has_b
}

/// Default auto-discovered DFlash2 LoRA adapter path (`CHONKMETAL_DRAFTER_ADAPTER` or
/// `~/.chonkmetal/drafter/active.safetensors`). Returns `None` if explicitly disabled (`none`/`base`/`0`).
pub fn default_drafter_adapter_path() -> Option<PathBuf> {
    if let Ok(env_val) = std::env::var("CHONKMETAL_DRAFTER_ADAPTER") {
        let trimmed = env_val.trim();
        if trimmed.is_empty()
            || trimmed.eq_ignore_ascii_case("none")
            || trimmed.eq_ignore_ascii_case("base")
            || trimmed == "0"
        {
            return None;
        }
        let p = PathBuf::from(trimmed);
        return p.is_file().then_some(p);
    }
    let home = std::env::var("HOME").ok()?;
    let candidate = PathBuf::from(home)
        .join(".chonkmetal")
        .join("drafter")
        .join("active.safetensors");
    candidate.is_file().then_some(candidate)
}

/// Pure-CPU row fold: decodes a BF16 weight row and optionally adds `scale * (B[row] @ A)` in FP32.
pub fn fold_bf16_row_with_lora(
    base_bf16_row: &[u8],
    lora: Option<(&DrafterLoraPair, usize)>,
    out_f32: &mut [f32],
) {
    let in_dim = out_f32.len();
    debug_assert_eq!(base_bf16_row.len(), in_dim * 2);
    for (j, dst) in out_f32.iter_mut().enumerate() {
        let off = j * 2;
        let bits16 = u16::from_le_bytes([base_bf16_row[off], base_bf16_row[off + 1]]);
        *dst = f32::from_bits((bits16 as u32) << 16);
    }
    if let Some((pair, local_row)) = lora {
        let r = pair.rank;
        let b_row = &pair.b[local_row * r..(local_row + 1) * r];
        let scale = pair.scale;
        for (k, &bk) in b_row.iter().enumerate() {
            let coef = scale * bk;
            if coef == 0.0 {
                continue;
            }
            let a_row = &pair.a[k * in_dim..(k + 1) * in_dim];
            for (dst, &aj) in out_f32.iter_mut().zip(a_row.iter()) {
                *dst += coef * aj;
            }
        }
    }
}

fn build_qlinear_from_bf16(
    ctx: &MetalContext,
    sf: &SafetensorsFile,
    bases: &[&str],
    in_dim: usize,
    bits: u8,
) -> Result<QLinear> {
    build_qlinear_from_bf16_with_lora(ctx, sf, bases, in_dim, bits, None)
}

fn build_qlinear_from_bf16_with_lora(
    ctx: &MetalContext,
    sf: &SafetensorsFile,
    bases: &[&str],
    in_dim: usize,
    bits: u8,
    lora: Option<&DrafterLoraPatch>,
) -> Result<QLinear> {
    let mut slices: Vec<(&[u8], Option<&DrafterLoraPair>)> = Vec::with_capacity(bases.len());
    let mut out_dim = 0usize;
    for b in bases {
        let key = lookup_name(sf, b)?;
        let (info, raw) = sf.bytes(&key)?;
        ensure!(
            info.dtype == DType::BF16 && info.shape.len() == 2 && info.shape[1] == in_dim,
            "DFlash2 linear {key:?} bad shape {:?} (expected [*, {in_dim}])",
            info.shape
        );
        let pair = lora.and_then(|p| p.get_for_weight(b));
        if let Some(p) = pair {
            ensure!(
                p.out_dim == info.shape[0] && p.in_dim == in_dim,
                "DFlash2 LoRA shape mismatch for {b:?}: LoRA=[{}, {}] vs base=[{}, {in_dim}]",
                p.out_dim,
                p.in_dim,
                info.shape[0]
            );
        }
        out_dim += info.shape[0];
        slices.push((raw, pair));
    }

    let row_bytes = in_dim * 2;
    let has_any_lora = slices.iter().any(|(_, p)| p.is_some());

    if bits == 16 {
        let mut all = Vec::with_capacity(out_dim * row_bytes);
        if !has_any_lora {
            for (s, _) in &slices {
                all.extend_from_slice(s);
            }
        } else {
            let mut row_buf = vec![0.0f32; in_dim];
            for &(s, pair) in &slices {
                let n_rows = s.len() / row_bytes;
                for r in 0..n_rows {
                    let src = &s[r * row_bytes..(r + 1) * row_bytes];
                    if let Some(p) = pair {
                        fold_bf16_row_with_lora(src, Some((p, r)), &mut row_buf);
                        for &v in &row_buf {
                            all.extend_from_slice(&bf16::from_f32(v).to_le_bytes());
                        }
                    } else {
                        all.extend_from_slice(src);
                    }
                }
            }
        }
        let stage = ctx.alloc_shared_bytes(&all)?;
        let priv_buf = ctx.alloc_private(all.len())?;
        ctx.blit_copy_many(&[(&stage, &priv_buf, all.len())])?;
        return Ok(QLinear {
            kind: LinearKind::Bf16,
            in_dim,
            out_dim,
            group_size: 0,
            weight: TensorSlice {
                buf: priv_buf,
                offset: 0,
                shape: vec![out_dim, in_dim],
                dtype: DType::BF16,
            },
            scales: None,
            biases: None,
        });
    }

    ensure!(in_dim % 64 == 0, "DFlash2 quantized linear in_dim {in_dim} not divisible by 64");
    let groups = in_dim / 64;
    // `(src_ptr, src_len, pair_ptr_or_null, local_row)`
    let mut row_ptrs: Vec<(usize, usize, usize, usize)> = Vec::with_capacity(out_dim);
    for &(sl, pair) in &slices {
        let n_rows = sl.len() / row_bytes;
        let pair_addr = pair.map_or(0usize, |p| p as *const DrafterLoraPair as usize);
        for r in 0..n_rows {
            row_ptrs.push((
                unsafe { sl.as_ptr().add(r * row_bytes) } as usize,
                row_bytes,
                pair_addr,
                r,
            ));
        }
    }

    let words_per_group = if bits == 4 { 8usize } else { 16usize };
    let words_per_row = groups * words_per_group;
    let mut w_all = vec![0u32; out_dim * words_per_row];
    let mut s_all = vec![0u16; out_dim * groups];
    let mut b_all = vec![0u16; out_dim * groups];

    let n_threads = 8usize.min(out_dim.max(1));
    let chunk_rows = out_dim.div_ceil(n_threads);
    let row_ptrs_ref: &[(usize, usize, usize, usize)] = &row_ptrs;
    let q_max: f32 = if bits == 4 { 15.0 } else { 255.0 };

    std::thread::scope(|scope| {
        for (ti, ((wc, sc), bc)) in w_all
            .chunks_mut(chunk_rows * words_per_row)
            .zip(s_all.chunks_mut(chunk_rows * groups))
            .zip(b_all.chunks_mut(chunk_rows * groups))
            .enumerate()
        {
            let r0 = ti * chunk_rows;
            let nr = wc.len() / words_per_row;
            scope.spawn(move || {
                let mut folded = if has_any_lora {
                    vec![0.0f32; in_dim]
                } else {
                    Vec::new()
                };
                for lr in 0..nr {
                    let (addr, len, pair_addr, local_row) = row_ptrs_ref[r0 + lr];
                    let src = unsafe { core::slice::from_raw_parts(addr as *const u8, len) };
                    let pair_opt = if pair_addr != 0 {
                        Some((unsafe { &*(pair_addr as *const DrafterLoraPair) }, local_row))
                    } else {
                        None
                    };
                    if pair_opt.is_some() {
                        fold_bf16_row_with_lora(src, pair_opt, &mut folded);
                    }
                    let w_row = &mut wc[lr * words_per_row..(lr + 1) * words_per_row];
                    let s_row = &mut sc[lr * groups..(lr + 1) * groups];
                    let b_row = &mut bc[lr * groups..(lr + 1) * groups];
                    for g in 0..groups {
                        let base = g * 64;
                        let mut vals = [0.0f32; 64];
                        let mut mn = f32::INFINITY;
                        let mut mx = f32::NEG_INFINITY;
                        if pair_opt.is_some() {
                            for (j, slot) in vals.iter_mut().enumerate() {
                                let v = folded[base + j];
                                *slot = v;
                                if v < mn {
                                    mn = v;
                                }
                                if v > mx {
                                    mx = v;
                                }
                            }
                        } else {
                            for (j, slot) in vals.iter_mut().enumerate() {
                                let off = (base + j) * 2;
                                let bits16 = u16::from_le_bytes([src[off], src[off + 1]]);
                                let v = f32::from_bits((bits16 as u32) << 16);
                                *slot = v;
                                if v < mn {
                                    mn = v;
                                }
                                if v > mx {
                                    mx = v;
                                }
                            }
                        }
                        let scale = ((mx - mn) / q_max).max(1e-12f32);
                        let s_bf16 = bf16::from_f32(scale);
                        let b_bf16 = bf16::from_f32(mn);
                        s_row[g] = s_bf16.to_bits();
                        b_row[g] = b_bf16.to_bits();
                        let b_real = b_bf16.to_f32();
                        let inv_real = 1.0f32 / s_bf16.to_f32().max(1e-12f32);
                        if bits == 4 {
                            let mut codes = [0u8; 64];
                            for j in 0..64 {
                                codes[j] = ((vals[j] - b_real) * inv_real).round().clamp(0.0, 15.0) as u8;
                            }
                            let packed = pack_affine_q4_g64(&codes);
                            w_row[g * 8..(g + 1) * 8].copy_from_slice(&packed);
                        } else {
                            for wi in 0..16 {
                                let mut word = 0u32;
                                for bi in 0..4 {
                                    let q = ((vals[wi * 4 + bi] - b_real) * inv_real)
                                        .round()
                                        .clamp(0.0, 255.0) as u32;
                                    word |= q << (bi * 8);
                                }
                                w_row[g * 16 + wi] = word;
                            }
                        }
                    }
                }
            });
        }
    });

    let w_bytes: &[u8] = bytemuck::cast_slice(&w_all);
    let s_bytes: &[u8] = bytemuck::cast_slice(&s_all);
    let b_bytes: &[u8] = bytemuck::cast_slice(&b_all);
    let w_stage = ctx.alloc_shared_bytes(w_bytes)?;
    let s_stage = ctx.alloc_shared_bytes(s_bytes)?;
    let b_stage = ctx.alloc_shared_bytes(b_bytes)?;
    let w_priv = ctx.alloc_private(w_bytes.len())?;
    let s_priv = ctx.alloc_private(s_bytes.len())?;
    let b_priv = ctx.alloc_private(b_bytes.len())?;
    ctx.blit_copy_many(&[
        (&w_stage, &w_priv, w_bytes.len()),
        (&s_stage, &s_priv, s_bytes.len()),
        (&b_stage, &b_priv, b_bytes.len()),
    ])?;

    let kind = if bits == 4 {
        LinearKind::AffineQ4G64
    } else {
        LinearKind::AffineQ8G64
    };
    Ok(QLinear {
        kind,
        in_dim,
        out_dim,
        group_size: 64,
        weight: TensorSlice {
            buf: w_priv,
            offset: 0,
            shape: vec![out_dim, words_per_row],
            dtype: DType::U32,
        },
        scales: Some(TensorSlice {
            buf: s_priv,
            offset: 0,
            shape: vec![out_dim, groups],
            dtype: DType::BF16,
        }),
        biases: Some(TensorSlice {
            buf: b_priv,
            offset: 0,
            shape: vec![out_dim, groups],
            dtype: DType::BF16,
        }),
    })
}

/// Zero-copy row-slice view into an existing `QLinear` (`[row_start .. row_start + row_count)`).
fn slice_qlinear_rows(src: &QLinear, row_start: usize, row_count: usize) -> Result<QLinear> {
    let (w_row, sb_row) = crate::weights::qlinear_row_strides(src.kind, src.in_dim, src.group_size)?;
    Ok(QLinear {
        kind: src.kind,
        in_dim: src.in_dim,
        out_dim: row_count,
        group_size: src.group_size,
        weight: TensorSlice {
            buf: src.weight.buf.clone(),
            offset: src.weight.offset + row_start * w_row,
            shape: vec![row_count, src.weight.shape[1]],
            dtype: src.weight.dtype,
        },
        scales: src.scales.as_ref().map(|s| TensorSlice {
            buf: s.buf.clone(),
            offset: s.offset + row_start * sb_row,
            shape: vec![row_count, s.shape[1]],
            dtype: s.dtype,
        }),
        biases: src.biases.as_ref().map(|b| TensorSlice {
            buf: b.buf.clone(),
            offset: b.offset + row_start * sb_row,
            shape: vec![row_count, b.shape[1]],
            dtype: b.dtype,
        }),
    })
}

// ----------------------------------------------------------------------------
// Weights, Per-Slot KV Rings & Scratch Workspace
// ----------------------------------------------------------------------------

pub struct Df2LayerWeights {
    pub in_norm: Buffer,
    pub post_norm: Buffer,
    pub q_norm: Buffer,
    pub k_norm: Buffer,
    pub qkv_fused: QLinear,      // [q_w + 2*kv_w, hidden]
    pub kv_fused: QLinear,       // row-sliced view of qkv_fused [q_w .. q_w + 2*kv_w)
    pub o_proj: QLinear,         // [hidden, q_w]
    pub gate_up_fused: QLinear,  // [2*ffn, hidden]
    pub down_proj: QLinear,      // [hidden, ffn]
    pub attn_conv_base: Buffer,  // [2, 4, hidden] BF16
    pub attn_conv_proj: QLinear, // [1536, hidden]
    pub mlp_conv_base: Buffer,   // [2, 4, hidden] BF16
    pub mlp_conv_proj: QLinear,  // [1536, hidden]
}

pub struct Df2SlotCache {
    pub k_rings: Vec<Buffer>, // per layer: [ring(l), kv_heads, 128] BF16 (GPU-private)
    pub v_rings: Vec<Buffer>,
    pub from: usize,          // oldest valid absolute token pos
    pub end: usize,           // next absolute token pos to absorb (= total absorbed)
}

impl Df2SlotCache {
    fn new(ctx: &MetalContext, cfg: &DFlash2Config) -> Result<Self> {
        let row_bytes = cfg.kv_width() * 2;
        let mut k_rings = Vec::with_capacity(cfg.num_layers);
        let mut v_rings = Vec::with_capacity(cfg.num_layers);
        for l in 0..cfg.num_layers {
            let bytes = cfg.layer_ring(l) * row_bytes;
            k_rings.push(ctx.alloc_private(bytes)?);
            v_rings.push(ctx.alloc_private(bytes)?);
        }
        Ok(Self {
            k_rings,
            v_rings,
            from: 0,
            end: 0,
        })
    }

    pub fn clear(&mut self) {
        self.from = 0;
        self.end = 0;
    }
}

pub struct DFlash2Drafter {
    pub config: DFlash2Config,
    pub base_st_path: PathBuf,
    pub quant_bits: u8,
    pub fc_bits: u8,
    pub active_lora: Option<DrafterAdapterInfo>,
    pub conv_lora_active: bool,
    pub kernels: Df2Kernels,
    pub fc: QLinear,
    pub hidden_norm: Buffer,
    pub norm: Buffer,
    pub h_proj: QLinear,
    pub pred_cb: Buffer, // Shared [vocab, rank] BF16
    pub succ_cb: Buffer, // Shared [vocab, rank] BF16
    pub layers: Vec<Df2LayerWeights>,
    pub slot_caches: Vec<Df2SlotCache>,
    // Target tap capture buffer: [max_m, taps * hidden] BF16 (GPU-private)
    pub tap_buf: Buffer,
    pub tap_max_m: usize,
    pub max_batch: usize,
    // Lazily-allocated shared readback buffer for `.df2span` replay capture (zero RAM when off!)
    pub replay_stage: Option<(Buffer, usize)>,
    // Gather scratch for non-contiguous tree winning path rows & multi-lane absorb
    pub gather_rows: Buffer, // Shared U32 [max(MAX_TREE_NODES, 64)]
    pub tap_gather: Buffer,  // Private BF16 [max(MAX_TREE_NODES, 64), tap_width]
    // Gather scratch for batched multi-lane LM-head + CandidateSelector projection (`B * K <= block-1`)
    pub draft_gather_rows: Buffer, // Shared U32 [block-1]
    pub x_draft: Buffer,           // Private BF16 [block-1, H]
    // Absorb scratch ([DF2_ABSORB_CHUNK, ...])
    pub fcx: Buffer,
    pub hctx: Buffer,
    pub absorb_kv: Vec<Buffer>, // per layer [DF2_ABSORB_CHUNK, 2*kv_w] BF16
    // Block-draft scratch ([block_size, ...])
    pub ids: Buffer,          // Shared U32 [block]
    pub emb_bf16: Buffer,     // Private BF16 [block, H]
    pub resid: Buffer,        // Private F32  [block, H]
    pub x: Buffer,            // Private BF16 [block, H]
    pub xc: Buffer,           // Private BF16 [block, H]
    pub dyn_buf: Buffer,      // Private BF16 [block, dyn]
    pub qkv: Buffer,          // Private BF16 [block, q_w + 2*kv_w]
    pub q: Buffer,            // Private BF16 [block, q_w]
    pub pm: Buffer,           // Private F32  [heads, block, max_key_blocks]
    pub pl: Buffer,           // Private F32  [heads, block, max_key_blocks]
    pub po: Buffer,           // Private F32  [heads, block, max_key_blocks, 128]
    pub attn: Buffer,         // Private BF16 [block, q_w]
    pub y: Buffer,            // Private BF16 [block, H]
    pub gu: Buffer,           // Private BF16 [block, 2*ffn]
    pub act: Buffer,          // Private BF16 [block, ffn]
    pub logits_bf16: Buffer,  // Private BF16 [block-1, vocab_size]
    pub hid_proj: Buffer,     // Private BF16 [block-1, rank]
    pub pvals: Buffer,        // Private F32  [block-1, max_chunks, top_k]
    pub pids: Buffer,         // Private U32  [block-1, max_chunks, top_k]
    pub tvals: Buffer,        // Private F32  [block-1, top_k]
    pub tids: Buffer,         // Private U32  [block-1, top_k]
    pub seq: Buffer,          // Shared  U32  [block]
    pub probs: Buffer,        // Shared  F32  [block-1]
    pub tree_parents: Buffer, // Shared  I32  [block] (0..14 parents, [15] emitted count)
}

impl DFlash2Drafter {
    pub fn load(
        ctx: &MetalContext,
        dir: &Path,
        target_cfg: &NemoChonkConfig,
        max_slots: usize,
        max_m: usize,
    ) -> Result<Self> {
        let t0 = Instant::now();
        let model_dir = if dir.is_dir() {
            dir
        } else {
            dir.parent().unwrap_or(dir)
        };
        let cfg = DFlash2Config::from_dir(model_dir, target_cfg)?;
        let st_path = if dir.is_file() {
            dir.to_path_buf()
        } else {
            model_dir.join("model.safetensors")
        };
        let sf = SafetensorsFile::open(&st_path)
            .with_context(|| format!("failed to open DFlash2 weights {}", st_path.display()))?;

        // Configurable drafter quantization (`4`, `8`, or `16`); default `4` for fast MMA M4 Max drafts!
        let bits: u8 = std::env::var("CHONKMETAL_DF2_BITS")
            .ok()
            .and_then(|s| s.trim().parse::<u8>().ok())
            .filter(|&b| matches!(b, 4 | 8 | 16))
            .unwrap_or(4);
        // Keep `fc` in exact BF16 (`16`) by default: zero tap quantization loss (+0.15 AL, +6 tok/s
        // over Q4 fc) and faster load via direct BF16 copy (override with `CHONKMETAL_DF2_FC_BITS=4|8|16`).
        let fc_bits: u8 = std::env::var("CHONKMETAL_DF2_FC_BITS")
            .ok()
            .and_then(|s| s.trim().parse::<u8>().ok())
            .filter(|&b| matches!(b, 4 | 8 | 16))
            .unwrap_or(16);

        let h = cfg.hidden_size;
        let qw = cfg.q_width();
        let kvw = cfg.kv_width();

        let fc = build_qlinear_from_bf16(ctx, &sf, &["fc.weight"], cfg.tap_width(), fc_bits)?;
        let hidden_norm = copy_bf16_private(ctx, &sf, "hidden_norm.weight", &[h])?;
        let norm = copy_bf16_private(ctx, &sf, "norm.weight", &[h])?;
        let h_proj = build_qlinear_from_bf16(
            ctx,
            &sf,
            &["candidate_selector.hidden_projection.weight"],
            h,
            16,
        )?;
        let pred_cb = copy_bf16_shared(
            ctx,
            &sf,
            "candidate_selector.predecessor_codebook",
            &[cfg.vocab_size, cfg.selector_rank],
        )?;
        let succ_cb = copy_bf16_shared(
            ctx,
            &sf,
            "candidate_selector.successor_codebook",
            &[cfg.vocab_size, cfg.selector_rank],
        )?;

        let mut layers = Vec::with_capacity(cfg.num_layers);
        for i in 0..cfg.num_layers {
            let p = format!("layers.{i}");
            let q_k = format!("{p}.self_attn.q_proj.weight");
            let k_k = format!("{p}.self_attn.k_proj.weight");
            let v_k = format!("{p}.self_attn.v_proj.weight");
            let o_k = format!("{p}.self_attn.o_proj.weight");
            let g_k = format!("{p}.mlp.gate_proj.weight");
            let u_k = format!("{p}.mlp.up_proj.weight");
            let d_k = format!("{p}.mlp.down_proj.weight");
            let ac_k = format!("{p}.attention_conv.kernel_projection.weight");
            let mc_k = format!("{p}.mlp_conv.kernel_projection.weight");

            let qkv_fused = build_qlinear_from_bf16(ctx, &sf, &[&q_k, &k_k, &v_k], h, bits)?;
            let kv_fused = slice_qlinear_rows(&qkv_fused, qw, 2 * kvw)?;

            layers.push(Df2LayerWeights {
                in_norm: copy_bf16_private(ctx, &sf, &format!("{p}.input_layernorm.weight"), &[h])?,
                post_norm: copy_bf16_private(
                    ctx,
                    &sf,
                    &format!("{p}.post_attention_layernorm.weight"),
                    &[h],
                )?,
                q_norm: copy_bf16_private(
                    ctx,
                    &sf,
                    &format!("{p}.self_attn.q_norm.weight"),
                    &[DF2_HEAD_DIM],
                )?,
                k_norm: copy_bf16_private(
                    ctx,
                    &sf,
                    &format!("{p}.self_attn.k_norm.weight"),
                    &[DF2_HEAD_DIM],
                )?,
                qkv_fused,
                kv_fused,
                o_proj: build_qlinear_from_bf16(ctx, &sf, &[&o_k], qw, bits)?,
                gate_up_fused: build_qlinear_from_bf16(ctx, &sf, &[&g_k, &u_k], h, bits)?,
                down_proj: build_qlinear_from_bf16(
                    ctx,
                    &sf,
                    &[&d_k],
                    cfg.intermediate_size,
                    bits,
                )?,
                attn_conv_base: copy_bf16_private(
                    ctx,
                    &sf,
                    &format!("{p}.attention_conv.base_kernel"),
                    &[2, cfg.conv_kernel_size, h],
                )?,
                attn_conv_proj: build_qlinear_from_bf16(ctx, &sf, &[&ac_k], h, bits)?,
                mlp_conv_base: copy_bf16_private(
                    ctx,
                    &sf,
                    &format!("{p}.mlp_conv.base_kernel"),
                    &[2, cfg.conv_kernel_size, h],
                )?,
                mlp_conv_proj: build_qlinear_from_bf16(ctx, &sf, &[&mc_k], h, bits)?,
            });
        }

        let kernels = Df2Kernels::compile(ctx)?;
        let mut slot_caches = Vec::with_capacity(max_slots);
        for _ in 0..max_slots {
            slot_caches.push(Df2SlotCache::new(ctx, &cfg)?);
        }

        let n = cfg.block_size;
        let max_batch = max_slots.clamp(1, 4);
        let bn = max_batch * n;
        let gather_cap = MAX_TREE_NODES.max(64);
        let slots = n - 1;
        let max_chunks = cfg.vocab_size.div_ceil(2048);
        let parts = cfg.num_heads * n * cfg.max_key_blocks();
        let mut absorb_kv = Vec::with_capacity(cfg.num_layers);
        for _ in 0..cfg.num_layers {
            absorb_kv.push(ctx.alloc_private(DF2_ABSORB_CHUNK * 2 * kvw * 2)?);
        }

        eprintln!(
            "[chonkmetal-dflash2] loaded {} (L={}, block={}, Q{}_G64 layers / Q{} fc, taps={:?}, {} slots, max_batch={}) in {:.2}s",
            st_path.display(),
            cfg.num_layers,
            cfg.block_size,
            bits,
            fc_bits,
            cfg.target_layer_ids,
            max_slots,
            max_batch,
            t0.elapsed().as_secs_f64()
        );

        Ok(Self {
            tap_buf: ctx.alloc_private(max_m * cfg.tap_width() * 2)?,
            tap_max_m: max_m,
            max_batch,
            gather_rows: ctx.alloc_shared(gather_cap * 4)?,
            tap_gather: ctx.alloc_private(gather_cap * cfg.tap_width() * 2)?,
            draft_gather_rows: ctx.alloc_shared(slots * 4)?,
            x_draft: ctx.alloc_private(slots * h * 2)?,
            fcx: ctx.alloc_private(DF2_ABSORB_CHUNK * h * 2)?,
            hctx: ctx.alloc_private(DF2_ABSORB_CHUNK * h * 2)?,
            absorb_kv,
            ids: ctx.alloc_shared(bn * 4)?,
            emb_bf16: ctx.alloc_private(bn * h * 2)?,
            resid: ctx.alloc_private(bn * h * 4)?,
            x: ctx.alloc_private(bn * h * 2)?,
            xc: ctx.alloc_private(bn * h * 2)?,
            dyn_buf: ctx.alloc_private(bn * cfg.dyn_width() * 2)?,
            qkv: ctx.alloc_private(bn * (qw + 2 * kvw) * 2)?,
            q: ctx.alloc_private(bn * qw * 2)?,
            pm: ctx.alloc_private(max_batch * parts * 4)?,
            pl: ctx.alloc_private(max_batch * parts * 4)?,
            po: ctx.alloc_private(max_batch * parts * DF2_HEAD_DIM * 4)?,
            attn: ctx.alloc_private(bn * qw * 2)?,
            y: ctx.alloc_private(bn * h * 2)?,
            gu: ctx.alloc_private(bn * 2 * cfg.intermediate_size * 2)?,
            act: ctx.alloc_private(bn * cfg.intermediate_size * 2)?,
            logits_bf16: ctx.alloc_private(slots * cfg.vocab_size * 2)?,
            hid_proj: ctx.alloc_private(slots * cfg.selector_rank * 2)?,
            pvals: ctx.alloc_private(slots * max_chunks * cfg.selector_top_k * 4)?,
            pids: ctx.alloc_private(slots * max_chunks * cfg.selector_top_k * 4)?,
            tvals: ctx.alloc_private(slots * cfg.selector_top_k * 4)?,
            tids: ctx.alloc_private(slots * cfg.selector_top_k * 4)?,
            seq: ctx.alloc_shared(bn * 4)?,
            probs: ctx.alloc_shared(max_batch * slots * 4)?,
            tree_parents: ctx.alloc_shared(bn * 4)?,
            config: cfg,
            base_st_path: st_path,
            quant_bits: bits,
            fc_bits,
            active_lora: None,
            conv_lora_active: false,
            replay_stage: None,
            kernels,
            fc,
            hidden_norm,
            norm,
            h_proj,
            pred_cb,
            succ_cb,
            layers,
            slot_caches,
        })
    }

    /// Lazily allocate or grow the shared tap readback staging buffer (`rows * tap_width * 2` bytes).
    pub fn ensure_replay_stage(&mut self, ctx: &MetalContext, min_rows: usize) -> Result<&Buffer> {
        let need_rows = min_rows.max(256);
        let needs_alloc = self
            .replay_stage
            .as_ref()
            .is_none_or(|(_, cap)| *cap < need_rows);
        if needs_alloc {
            let bytes = need_rows * self.config.tap_width() * 2;
            let buf = ctx.alloc_shared_uninit(bytes)?;
            self.replay_stage = Some((buf, need_rows));
        }
        Ok(&self.replay_stage.as_ref().unwrap().0)
    }

    /// Fold a KV-invariant LoRA `.safetensors` patch in-place into base DFlash2 Metal buffers
    /// (`W_eff = W_base + scale * B @ A`), or pass `None` to revert cleanly to base weights.
    ///
    /// Always re-reads unmodified base weights from `self.base_st_path` so repeated hot-reloads
    /// accumulate zero quantization drift. When `kv_modified == false` (`fc`/`k_proj`/`v_proj`
    /// untouched), all active `slot_caches` stay 100% valid across the reload!
    pub fn apply_lora(
        &mut self,
        ctx: &MetalContext,
        lora_path: Option<&Path>,
    ) -> Result<Option<DrafterAdapterInfo>> {
        let t0 = Instant::now();
        let patch = match lora_path {
            Some(p) => Some(DrafterLoraPatch::load(p)?),
            None => None,
        };
        let sf = SafetensorsFile::open(&self.base_st_path).with_context(|| {
            format!(
                "failed to reopen base DFlash2 weights {}",
                self.base_st_path.display()
            )
        })?;

        let prev_kv_mod = self.active_lora.as_ref().is_some_and(|i| i.kv_modified);
        let new_kv_mod = patch.as_ref().is_some_and(|p| p.info.kv_modified);
        let prev_conv = self.conv_lora_active;
        let new_conv = patch.as_ref().is_some_and(|p| {
            p.pairs
                .keys()
                .any(|k| k.contains("attention_conv") || k.contains("mlp_conv"))
        });

        let h = self.config.hidden_size;
        let qw = self.config.q_width();
        let kvw = self.config.kv_width();
        let bits = self.quant_bits;

        if prev_kv_mod || new_kv_mod {
            self.fc = build_qlinear_from_bf16_with_lora(
                ctx,
                &sf,
                &["fc.weight"],
                self.config.tap_width(),
                self.fc_bits,
                patch.as_ref(),
            )?;
        }

        for i in 0..self.config.num_layers {
            let p = format!("layers.{i}");
            let q_k = format!("{p}.self_attn.q_proj.weight");
            let k_k = format!("{p}.self_attn.k_proj.weight");
            let v_k = format!("{p}.self_attn.v_proj.weight");
            let o_k = format!("{p}.self_attn.o_proj.weight");
            let g_k = format!("{p}.mlp.gate_proj.weight");
            let u_k = format!("{p}.mlp.up_proj.weight");
            let d_k = format!("{p}.mlp.down_proj.weight");

            let qkv_fused = build_qlinear_from_bf16_with_lora(
                ctx,
                &sf,
                &[&q_k, &k_k, &v_k],
                h,
                bits,
                patch.as_ref(),
            )?;
            let kv_fused = slice_qlinear_rows(&qkv_fused, qw, 2 * kvw)?;

            let layer = &mut self.layers[i];
            layer.qkv_fused = qkv_fused;
            layer.kv_fused = kv_fused;
            layer.o_proj =
                build_qlinear_from_bf16_with_lora(ctx, &sf, &[&o_k], qw, bits, patch.as_ref())?;
            layer.gate_up_fused = build_qlinear_from_bf16_with_lora(
                ctx,
                &sf,
                &[&g_k, &u_k],
                h,
                bits,
                patch.as_ref(),
            )?;
            layer.down_proj = build_qlinear_from_bf16_with_lora(
                ctx,
                &sf,
                &[&d_k],
                self.config.intermediate_size,
                bits,
                patch.as_ref(),
            )?;

            if prev_conv || new_conv {
                let ac_k = format!("{p}.attention_conv.kernel_projection.weight");
                let mc_k = format!("{p}.mlp_conv.kernel_projection.weight");
                layer.attn_conv_proj =
                    build_qlinear_from_bf16_with_lora(ctx, &sf, &[&ac_k], h, bits, patch.as_ref())?;
                layer.mlp_conv_proj =
                    build_qlinear_from_bf16_with_lora(ctx, &sf, &[&mc_k], h, bits, patch.as_ref())?;
            }
        }

        if prev_kv_mod || new_kv_mod {
            for sc in &mut self.slot_caches {
                sc.clear();
            }
        }

        self.conv_lora_active = new_conv;
        self.active_lora = patch.map(|p| p.info);

        match &self.active_lora {
            Some(info) => {
                eprintln!(
                    "[chonkmetal-dflash2] folded LoRA '{}' ({} tensors, rank={}, scale={:.2}, kv_modified={}) in {:.2}s",
                    info.name,
                    info.tensors_applied,
                    info.rank,
                    info.scale,
                    info.kv_modified,
                    t0.elapsed().as_secs_f64()
                );
            }
            None => {
                eprintln!(
                    "[chonkmetal-dflash2] reverted to base weights ({}) in {:.2}s",
                    self.base_st_path.display(),
                    t0.elapsed().as_secs_f64()
                );
            }
        }

        Ok(self.active_lora.clone())
    }

    pub fn reset_slot(&mut self, slot: usize) {
        if let Some(c) = self.slot_caches.get_mut(slot) {
            c.clear();
        }
    }

    /// Copy populated DFlash2 KV ring entries from `src` -> `dst` in one GPU blit command buffer.
    pub fn fork_slot(&mut self, ctx: &MetalContext, src: usize, dst: usize) -> Result<()> {
        if src == dst || src >= self.slot_caches.len() || dst >= self.slot_caches.len() {
            return Ok(());
        }
        let s_from = self.slot_caches[src].from;
        let s_end = self.slot_caches[src].end;
        let span = s_end.saturating_sub(s_from);
        if span > 0 {
            let row_bytes = self.config.kv_width() * 2;
            let mut copies: Vec<(&Buffer, usize, &Buffer, usize, usize)> =
                Vec::with_capacity(self.config.num_layers * 4);
            for l in 0..self.config.num_layers {
                let ring = self.config.layer_ring(l);
                let cnt = span.min(ring);
                let start_pos = s_end - cnt;
                let slot0 = start_pos % ring;
                let first_rows = cnt.min(ring - slot0);
                let second_rows = cnt - first_rows;
                if first_rows > 0 {
                    let off = slot0 * row_bytes;
                    let len = first_rows * row_bytes;
                    copies.push((&self.slot_caches[src].k_rings[l], off, &self.slot_caches[dst].k_rings[l], off, len));
                    copies.push((&self.slot_caches[src].v_rings[l], off, &self.slot_caches[dst].v_rings[l], off, len));
                }
                if second_rows > 0 {
                    let len = second_rows * row_bytes;
                    copies.push((&self.slot_caches[src].k_rings[l], 0, &self.slot_caches[dst].k_rings[l], 0, len));
                    copies.push((&self.slot_caches[src].v_rings[l], 0, &self.slot_caches[dst].v_rings[l], 0, len));
                }
            }
            if !copies.is_empty() {
                ctx.blit_copy_regions(&copies)?;
            }
        }
        self.slot_caches[dst].from = s_from;
        self.slot_caches[dst].end = s_end;
        Ok(())
    }

    /// Encode target block-readout tap scatter for `block_idx` (`[0, 10, 19, 29, 39]`).
    #[inline]
    pub fn encode_tap_if_needed(
        &self,
        pass: &ComputePass<'_>,
        block_idx: usize,
        src_cur: &Buffer,
        rows: usize,
    ) -> Result<()> {
        let Some(slot_k) = self.config.tap_slot_of(block_idx) else {
            return Ok(());
        };
        ensure!(rows <= self.tap_max_m, "df2 tap rows {rows} > {}", self.tap_max_m);
        let a = Df2TapArgs {
            rows: rows as u32,
            width: self.config.hidden_size as u32,
            taps: self.config.target_layer_ids.len() as u32,
            at: slot_k as u32,
        };
        let w4 = self.config.hidden_size / 4;
        pass.dispatch(
            &self.kernels.scatter_tap,
            &[(src_cur.as_ref(), 0), (self.tap_buf.as_ref(), 0)],
            &[bytemuck::bytes_of(&a)],
            Grid::Threads {
                grid: (w4, rows, 1),
                tg: (64, 1, 1),
            },
        )
    }

    /// Encode absorbing `rows` contiguous tap rows starting at `taps_row_off` into `slot`'s 5 KV rings.
    #[allow(clippy::too_many_arguments)]
    pub fn encode_absorb_rows<F>(
        &self,
        pass: &ComputePass<'_>,
        slot: usize,
        taps_buf: &Buffer,
        taps_row_off: usize,
        start_pos: usize,
        rows: usize,
        dispatch_lin: &F,
    ) -> Result<()>
    where
        F: Fn(&ComputePass<'_>, &QLinear, &Buffer, usize, &Buffer, usize, usize) -> Result<()>,
    {
        if rows == 0 {
            return Ok(());
        }
        ensure!(rows <= DF2_ABSORB_CHUNK, "df2 absorb rows {rows} > {DF2_ABSORB_CHUNK}");
        let cfg = &self.config;
        let tap_row_bytes = cfg.tap_width() * 2;
        let kvw = cfg.kv_width();

        // 1. fc: [rows, 15360] -> [rows, 3072]
        dispatch_lin(
            pass,
            &self.fc,
            taps_buf,
            taps_row_off * tap_row_bytes,
            &self.fcx,
            0,
            rows,
        )?;
        pass.barrier();

        // 2. hidden_norm: [rows, 3072]
        let na = Df2NormArgs {
            rows: rows as u32,
            width: cfg.hidden_size as u32,
            eps: cfg.rms_norm_eps,
            _pad: 0,
        };
        pass.dispatch(
            &self.kernels.rms_norm,
            &[
                (self.fcx.as_ref(), 0),
                (self.hidden_norm.as_ref(), 0),
                (self.hctx.as_ref(), 0),
            ],
            &[bytemuck::bytes_of(&na)],
            Grid::Threadgroups {
                groups: (rows, 1, 1),
                tg: (256, 1, 1),
            },
        )?;
        pass.barrier();

        // 3. All 5 layers' kv_fused concurrently!
        for l in 0..cfg.num_layers {
            dispatch_lin(
                pass,
                &self.layers[l].kv_fused,
                &self.hctx,
                0,
                &self.absorb_kv[l],
                0,
                rows,
            )?;
        }
        pass.barrier();

        // 4. All 5 layers' k_norm + optional RoPE + ring write concurrently!
        let sc = &self.slot_caches[slot];
        for l in 0..cfg.num_layers {
            let pa = Df2PrepArgs {
                rows: rows as u32,
                heads: 0,
                kv_heads: cfg.num_kv_heads as u32,
                pos0: start_pos as u32,
                stride: (2 * kvw) as u32,
                q_off: 0,
                k_off: 0,
                v_off: kvw as u32,
                ring: cfg.layer_ring(l) as u32,
                rope: u32::from(cfg.use_rope_layer[l]),
                eps: cfg.rms_norm_eps,
                theta: cfg.rope_theta,
            };
            pass.dispatch(
                &self.kernels.prep_qkv,
                &[
                    (self.absorb_kv[l].as_ref(), 0),
                    (self.layers[l].q_norm.as_ref(), 0),
                    (self.layers[l].k_norm.as_ref(), 0),
                    (self.q.as_ref(), 0), // unused when heads==0
                    (sc.k_rings[l].as_ref(), 0),
                    (sc.v_rings[l].as_ref(), 0),
                ],
                &[bytemuck::bytes_of(&pa)],
                Grid::Threadgroups {
                    groups: (cfg.num_kv_heads, rows, 1),
                    tg: (32, 1, 1),
                },
            )?;
        }
        Ok(())
    }

    /// Batched multi-lane absorb: reads `fc` (94 MB BF16) and all 5 `kv_fused` weights ONCE
    /// across all active lanes (`total_rows <= 64`), then writes each lane's KV ring concurrently!
    pub fn encode_absorb_multilane<F>(
        &self,
        pass: &ComputePass<'_>,
        items: &[(usize, usize, usize, usize)], // (slot, tap_row_off, start_pos, rows)
        dispatch_lin: &F,
    ) -> Result<()>
    where
        F: Fn(&ComputePass<'_>, &QLinear, &Buffer, usize, &Buffer, usize, usize) -> Result<()>,
    {
        let total_rows: usize = items.iter().map(|it| it.3).sum();
        if total_rows == 0 {
            return Ok(());
        }
        let gather_cap = MAX_TREE_NODES.max(64).min(DF2_ABSORB_CHUNK);
        if total_rows > gather_cap {
            let mut any = false;
            for &(slot, row_off, start_pos, rows) in items {
                if rows == 0 {
                    continue;
                }
                if any {
                    pass.barrier();
                }
                self.encode_absorb_rows(pass, slot, &self.tap_buf, row_off, start_pos, rows, dispatch_lin)?;
                any = true;
            }
            return Ok(());
        }

        let cfg = &self.config;
        let kvw = cfg.kv_width();
        {
            let gr = buf_as_mut_slice::<u32>(&self.gather_rows, total_rows);
            let mut idx = 0usize;
            for &(_, row_off, _, rows) in items {
                for r in 0..rows {
                    gr[idx] = (row_off + r) as u32;
                    idx += 1;
                }
            }
        }

        // 1. Gather all lanes' accepted tap rows contiguously into `tap_gather`
        let ga = Df2GatherArgs {
            count: total_rows as u32,
            row_elems: cfg.tap_width() as u32,
        };
        pass.dispatch(
            &self.kernels.gather_taps,
            &[
                (self.tap_buf.as_ref(), 0),
                (self.gather_rows.as_ref(), 0),
                (self.tap_gather.as_ref(), 0),
            ],
            &[bytemuck::bytes_of(&ga)],
            Grid::Threads {
                grid: (cfg.tap_width() / 4, total_rows, 1),
                tg: (64, 1, 1),
            },
        )?;
        pass.barrier();

        // 2. ONE batched `fc` + ONE `hidden_norm` + 5 concurrent batched `kv_fused`!
        dispatch_lin(pass, &self.fc, &self.tap_gather, 0, &self.fcx, 0, total_rows)?;
        pass.barrier();
        let na = Df2NormArgs {
            rows: total_rows as u32,
            width: cfg.hidden_size as u32,
            eps: cfg.rms_norm_eps,
            _pad: 0,
        };
        pass.dispatch(
            &self.kernels.rms_norm,
            &[
                (self.fcx.as_ref(), 0),
                (self.hidden_norm.as_ref(), 0),
                (self.hctx.as_ref(), 0),
            ],
            &[bytemuck::bytes_of(&na)],
            Grid::Threadgroups {
                groups: (total_rows, 1, 1),
                tg: (256, 1, 1),
            },
        )?;
        pass.barrier();
        for l in 0..cfg.num_layers {
            dispatch_lin(
                pass,
                &self.layers[l].kv_fused,
                &self.hctx,
                0,
                &self.absorb_kv[l],
                0,
                total_rows,
            )?;
        }
        pass.barrier();

        // 3. Scatter-write k_norm + optional RoPE + ring K/V across ALL lanes & layers concurrently!
        let kv_row_bytes = 2 * kvw * 2;
        let mut cum_row = 0usize;
        for &(slot, _, start_pos, rows) in items {
            if rows == 0 {
                continue;
            }
            let sc = &self.slot_caches[slot];
            let kv_byte_off = cum_row * kv_row_bytes;
            for l in 0..cfg.num_layers {
                let pa = Df2PrepArgs {
                    rows: rows as u32,
                    heads: 0,
                    kv_heads: cfg.num_kv_heads as u32,
                    pos0: start_pos as u32,
                    stride: (2 * kvw) as u32,
                    q_off: 0,
                    k_off: 0,
                    v_off: kvw as u32,
                    ring: cfg.layer_ring(l) as u32,
                    rope: u32::from(cfg.use_rope_layer[l]),
                    eps: cfg.rms_norm_eps,
                    theta: cfg.rope_theta,
                };
                pass.dispatch(
                    &self.kernels.prep_qkv,
                    &[
                        (self.absorb_kv[l].as_ref(), kv_byte_off),
                        (self.layers[l].q_norm.as_ref(), 0),
                        (self.layers[l].k_norm.as_ref(), 0),
                        (self.q.as_ref(), 0),
                        (sc.k_rings[l].as_ref(), 0),
                        (sc.v_rings[l].as_ref(), 0),
                    ],
                    &[bytemuck::bytes_of(&pa)],
                    Grid::Threadgroups {
                        groups: (cfg.num_kv_heads, rows, 1),
                        tg: (32, 1, 1),
                    },
                )?;
            }
            cum_row += rows;
        }
        Ok(())
    }

    /// Encode a SINGLE batched 5-layer DFlash2 forward (`M = B * block_size`) + 1x LM-head +
    /// concurrent per-lane `CandidateSelector` linear walks for `B` active lanes (`1 <= B <= max_batch`)!
    /// Reads all 5 DFlash2 layers and the LM head ONCE instead of `B` separate times, in ONE command buffer!
    #[allow(clippy::too_many_arguments)]
    pub fn encode_draft_blocks_multilane<F, E>(
        &self,
        pass: &ComputePass<'_>,
        lanes: &[(usize, u32, usize, f32)], // (slot, anchor_tok, anchor_pos, temperature)
        ml_k: usize,
        draft_lm_head: &QLinear,
        shortlist_lut: Option<&Buffer>,
        dispatch_embed: &E,
        dispatch_lin: &F,
    ) -> Result<()>
    where
        E: Fn(&ComputePass<'_>, &Buffer, &Buffer, usize) -> Result<()>,
        F: Fn(&ComputePass<'_>, &QLinear, &Buffer, usize, &Buffer, usize, usize) -> Result<()>,
    {
        let b = lanes.len();
        let cfg = &self.config;
        let n = cfg.block_size;
        let slots = n - 1;
        ensure!((1..=self.max_batch).contains(&b), "df2 batched lanes {b} out of 1..={}", self.max_batch);
        let k = ml_k.clamp(1, slots);
        let total_draft_rows = b * k;
        ensure!(total_draft_rows <= slots, "df2 batched draft rows {total_draft_rows} > {slots}");

        let bn = b * n;
        let h = cfg.hidden_size;
        let qw = cfg.q_width();
        let kvw = cfg.kv_width();
        let stride = qw + 2 * kvw;
        let g_div = cfg.conv_group_size;
        let w4 = h / 4;
        let parts = cfg.num_heads * n * cfg.max_key_blocks();

        {
            let ids = buf_as_mut_slice::<u32>(&self.ids, bn);
            let seq = buf_as_mut_slice::<u32>(&self.seq, bn);
            let gr = buf_as_mut_slice::<u32>(&self.draft_gather_rows, total_draft_rows);
            for (bi, &(_, anchor_tok, _, _)) in lanes.iter().enumerate() {
                ids[bi * n] = anchor_tok;
                for s in 1..n {
                    ids[bi * n + s] = cfg.mask_token_id;
                }
                seq[bi * n] = anchor_tok;
                for s in 0..k {
                    gr[bi * k + s] = (bi * n + 1 + s) as u32;
                }
            }
        }

        // 1. Batched embed + resid_init_norm (`M = B * 16`)
        dispatch_embed(pass, &self.ids, &self.emb_bf16, bn)?;
        pass.barrier();
        let na0 = Df2NormArgs {
            rows: bn as u32,
            width: h as u32,
            eps: cfg.rms_norm_eps,
            _pad: 0,
        };
        pass.dispatch(
            &self.kernels.resid_init_norm,
            &[
                (self.emb_bf16.as_ref(), 0),
                (self.layers[0].in_norm.as_ref(), 0),
                (self.resid.as_ref(), 0),
                (self.x.as_ref(), 0),
            ],
            &[bytemuck::bytes_of(&na0)],
            Grid::Threadgroups {
                groups: (bn, 1, 1),
                tg: (256, 1, 1),
            },
        )?;
        pass.barrier();

        let scale = (DF2_HEAD_DIM as f32).sqrt().recip();
        let g_ratio = cfg.num_heads / cfg.num_kv_heads;
        let use_r4 = g_ratio == 4
            && n % 4 == 0
            && std::env::var_os("CHONKMETAL_NO_DF2_R4").is_none();
        let qkv_lane_bytes = n * stride * 2;
        let q_lane_bytes = n * qw * 2;
        let pm_lane_bytes = parts * 4;
        let po_lane_bytes = parts * DF2_HEAD_DIM * 4;

        // 2. Five batched hybrid DFlash2 layers (weights read ONCE for all B lanes!)
        for i in 0..cfg.num_layers {
            let l = &self.layers[i];

            // 2a. Attn conv prepare (`df2_gdc_prepare` uses `r % block` -> lane-isolated!)
            dispatch_lin(pass, &l.attn_conv_proj, &self.x, 0, &self.dyn_buf, 0, bn)?;
            pass.barrier();
            let ca = Df2ConvArgs {
                rows: bn as u32,
                width: h as u32,
                block: n as u32,
                groups: cfg.conv_groups() as u32,
                side: 0,
                taps: cfg.conv_kernel_size as u32,
            };
            pass.dispatch(
                &self.kernels.gdc_prepare,
                &[
                    (self.x.as_ref(), 0),
                    (self.dyn_buf.as_ref(), 0),
                    (l.attn_conv_base.as_ref(), 0),
                    (self.xc.as_ref(), 0),
                ],
                &[bytemuck::bytes_of(&ca)],
                Grid::Threadgroups {
                    groups: (w4.div_ceil(128), bn, 1),
                    tg: (128, 1, 1),
                },
            )?;
            pass.barrier();

            // 2b. Batched QKV linear + concurrent per-lane prep_qkv into disjoint KV rings!
            dispatch_lin(pass, &l.qkv_fused, &self.xc, 0, &self.qkv, 0, bn)?;
            pass.barrier();
            for (bi, &(slot, _, anchor_pos, _)) in lanes.iter().enumerate() {
                let sc = &self.slot_caches[slot];
                let pa = Df2PrepArgs {
                    rows: n as u32,
                    heads: cfg.num_heads as u32,
                    kv_heads: cfg.num_kv_heads as u32,
                    pos0: anchor_pos as u32,
                    stride: stride as u32,
                    q_off: 0,
                    k_off: qw as u32,
                    v_off: (qw + kvw) as u32,
                    ring: cfg.layer_ring(i) as u32,
                    rope: u32::from(cfg.use_rope_layer[i]),
                    eps: cfg.rms_norm_eps,
                    theta: cfg.rope_theta,
                };
                pass.dispatch(
                    &self.kernels.prep_qkv,
                    &[
                        (self.qkv.as_ref(), bi * qkv_lane_bytes),
                        (l.q_norm.as_ref(), 0),
                        (l.k_norm.as_ref(), 0),
                        (self.q.as_ref(), bi * q_lane_bytes),
                        (sc.k_rings[i].as_ref(), 0),
                        (sc.v_rings[i].as_ref(), 0),
                    ],
                    &[bytemuck::bytes_of(&pa)],
                    Grid::Threadgroups {
                        groups: (cfg.num_heads + cfg.num_kv_heads, n, 1),
                        tg: (32, 1, 1),
                    },
                )?;
            }
            pass.barrier();

            // 2c. Concurrent per-lane Ring GQA attention into disjoint `pm/pl/po/attn` slices!
            let span = cfg.effective_layer_span(i);
            let mut lane_aas: Vec<(usize, Df2AttendArgs)> = Vec::with_capacity(b);
            let mut any_merge = false;
            for (bi, &(slot, _, anchor_pos, _)) in lanes.iter().enumerate() {
                let sc = &self.slot_caches[slot];
                let hi = anchor_pos + n;
                let lo = (anchor_pos + 1).saturating_sub(span).max(sc.from);
                let first = lo / DF2_KEY_BLOCK;
                let blocks = (hi - 1) / DF2_KEY_BLOCK - first + 1;
                if blocks > 1 {
                    any_merge = true;
                }
                let aa = Df2AttendArgs {
                    rows: n as u32,
                    pos0: anchor_pos as u32,
                    heads: cfg.num_heads as u32,
                    groups: cfg.num_kv_heads as u32,
                    blocks: blocks as u32,
                    chunk: DF2_KEY_BLOCK as u32,
                    first: first as u32,
                    scale,
                    hi: hi as u32,
                    window: span as u32,
                    ring: cfg.layer_ring(i) as u32,
                    floor: sc.from as u32,
                };
                let (att_kern, att_grid) = if use_r4 {
                    (
                        &self.kernels.attend_split_r4,
                        Grid::Threadgroups {
                            groups: (cfg.num_kv_heads, n / 4, blocks),
                            tg: (32, 4, 1),
                        },
                    )
                } else {
                    (
                        &self.kernels.attend_split,
                        Grid::Threadgroups {
                            groups: (cfg.num_kv_heads, n, blocks),
                            tg: (32, g_ratio, 1),
                        },
                    )
                };
                pass.dispatch(
                    att_kern,
                    &[
                        (self.q.as_ref(), bi * q_lane_bytes),
                        (sc.k_rings[i].as_ref(), 0),
                        (sc.v_rings[i].as_ref(), 0),
                        (self.pm.as_ref(), bi * pm_lane_bytes),
                        (self.pl.as_ref(), bi * pm_lane_bytes),
                        (self.po.as_ref(), bi * po_lane_bytes),
                        (self.attn.as_ref(), bi * q_lane_bytes),
                    ],
                    &[bytemuck::bytes_of(&aa)],
                    att_grid,
                )?;
                lane_aas.push((bi, aa));
            }
            pass.barrier();
            if any_merge {
                for &(bi, ref aa) in &lane_aas {
                    if aa.blocks > 1 {
                        pass.dispatch(
                            &self.kernels.attend_merge,
                            &[
                                (self.pm.as_ref(), bi * pm_lane_bytes),
                                (self.pl.as_ref(), bi * pm_lane_bytes),
                                (self.po.as_ref(), bi * po_lane_bytes),
                                (self.attn.as_ref(), bi * q_lane_bytes),
                            ],
                            &[bytemuck::bytes_of(aa)],
                            Grid::Threadgroups {
                                groups: (cfg.num_heads, n, 1),
                                tg: (32, 1, 1),
                            },
                        )?;
                    }
                }
                pass.barrier();
            }

            // 2d. Batched o_proj + fused finish_conv + residual + post_norm
            dispatch_lin(pass, &l.o_proj, &self.attn, 0, &self.y, 0, bn)?;
            pass.barrier();
            let cna = Df2ConvNormArgs {
                rows: bn as u32,
                width: h as u32,
                block: n as u32,
                groups: (h / g_div) as u32,
                side: 1,
                taps: cfg.conv_kernel_size as u32,
                eps: cfg.rms_norm_eps,
                _pad: 0,
            };
            pass.dispatch(
                &self.kernels.gdc_finish_add_norm,
                &[
                    (self.resid.as_ref(), 0),
                    (self.y.as_ref(), 0),
                    (self.dyn_buf.as_ref(), 0),
                    (l.attn_conv_base.as_ref(), 0),
                    (l.post_norm.as_ref(), 0),
                    (self.x.as_ref(), 0),
                ],
                &[bytemuck::bytes_of(&cna)],
                Grid::Threadgroups {
                    groups: (bn, 1, 1),
                    tg: (768, 1, 1),
                },
            )?;
            pass.barrier();

            // 2e. Batched MLP conv prepare + gate_up + SwiGLU + down + finish_conv + next norm
            dispatch_lin(pass, &l.mlp_conv_proj, &self.x, 0, &self.dyn_buf, 0, bn)?;
            pass.barrier();
            pass.dispatch(
                &self.kernels.gdc_prepare,
                &[
                    (self.x.as_ref(), 0),
                    (self.dyn_buf.as_ref(), 0),
                    (l.mlp_conv_base.as_ref(), 0),
                    (self.xc.as_ref(), 0),
                ],
                &[bytemuck::bytes_of(&ca)],
                Grid::Threadgroups {
                    groups: (w4.div_ceil(128), bn, 1),
                    tg: (128, 1, 1),
                },
            )?;
            pass.barrier();

            dispatch_lin(pass, &l.gate_up_fused, &self.xc, 0, &self.gu, 0, bn)?;
            pass.barrier();
            let act_a = Df2ActArgs {
                rows: bn as u32,
                width: cfg.intermediate_size as u32,
            };
            pass.dispatch(
                &self.kernels.swiglu,
                &[(self.gu.as_ref(), 0), (self.act.as_ref(), 0)],
                &[bytemuck::bytes_of(&act_a)],
                Grid::Threads {
                    grid: (cfg.intermediate_size / 4, bn, 1),
                    tg: (256, 1, 1),
                },
            )?;
            pass.barrier();

            dispatch_lin(pass, &l.down_proj, &self.act, 0, &self.y, 0, bn)?;
            pass.barrier();
            let next_nw = if i + 1 < cfg.num_layers {
                &self.layers[i + 1].in_norm
            } else {
                &self.norm
            };
            pass.dispatch(
                &self.kernels.gdc_finish_add_norm,
                &[
                    (self.resid.as_ref(), 0),
                    (self.y.as_ref(), 0),
                    (self.dyn_buf.as_ref(), 0),
                    (l.mlp_conv_base.as_ref(), 0),
                    (next_nw.as_ref(), 0),
                    (self.x.as_ref(), 0),
                ],
                &[bytemuck::bytes_of(&cna)],
                Grid::Threadgroups {
                    groups: (bn, 1, 1),
                    tg: (768, 1, 1),
                },
            )?;
            pass.barrier();
        }

        // 3. Gather active draft rows `[bi * n + 1 .. bi * n + 1 + k]` -> ONE LM head + h_proj!
        let ga = Df2GatherArgs {
            count: total_draft_rows as u32,
            row_elems: h as u32,
        };
        pass.dispatch(
            &self.kernels.gather_taps,
            &[
                (self.x.as_ref(), 0),
                (self.draft_gather_rows.as_ref(), 0),
                (self.x_draft.as_ref(), 0),
            ],
            &[bytemuck::bytes_of(&ga)],
            Grid::Threads {
                grid: (w4, total_draft_rows, 1),
                tg: (64, 1, 1),
            },
        )?;
        pass.barrier();

        let head_vocab = draft_lm_head.out_dim;
        dispatch_lin(pass, draft_lm_head, &self.x_draft, 0, &self.logits_bf16, 0, total_draft_rows)?;
        dispatch_lin(pass, &self.h_proj, &self.x_draft, 0, &self.hid_proj, 0, total_draft_rows)?;
        pass.barrier();

        // 4. Batched 2-stage Top-32 across all `B * k` rows
        let chunks = head_vocab.div_ceil(2048);
        let ta = Df2TopkArgs {
            rows: total_draft_rows as u32,
            vocab: head_vocab as u32,
            k: cfg.selector_top_k as u32,
            stride: head_vocab as u32,
            chunks: chunks as u32,
            has_lut: u32::from(shortlist_lut.is_some()),
        };
        let lut_buf = shortlist_lut.unwrap_or(&self.ids);
        pass.dispatch(
            &self.kernels.topk32_part,
            &[
                (self.logits_bf16.as_ref(), 0),
                (self.pvals.as_ref(), 0),
                (self.pids.as_ref(), 0),
                (lut_buf.as_ref(), 0),
            ],
            &[bytemuck::bytes_of(&ta)],
            Grid::Threadgroups {
                groups: (chunks, total_draft_rows, 1),
                tg: (256, 1, 1),
            },
        )?;
        pass.barrier();
        pass.dispatch(
            &self.kernels.topk32_join,
            &[
                (self.pvals.as_ref(), 0),
                (self.pids.as_ref(), 0),
                (self.tvals.as_ref(), 0),
                (self.tids.as_ref(), 0),
            ],
            &[bytemuck::bytes_of(&ta)],
            Grid::Threadgroups {
                groups: (total_draft_rows, 1, 1),
                tg: (256, 1, 1),
            },
        )?;
        pass.barrier();

        // 5. Concurrent per-lane `CandidateSelector` linear walks!
        let topk_lane_bytes = k * cfg.selector_top_k * 4;
        let hid_lane_bytes = k * cfg.selector_rank * 2;
        for (bi, &(_, _, _, temperature)) in lanes.iter().enumerate() {
            let wa = Df2WalkArgs {
                slots: k as u32,
                rank: cfg.selector_rank as u32,
                top: cfg.selector_top_k as u32,
                vocab: cfg.vocab_size as u32,
                softcap: cfg.final_logit_softcapping,
                inv_t: tree_walk_inv_t(temperature),
            };
            pass.dispatch(
                &self.kernels.walk,
                &[
                    (self.tvals.as_ref(), bi * topk_lane_bytes),
                    (self.tids.as_ref(), bi * topk_lane_bytes),
                    (self.hid_proj.as_ref(), bi * hid_lane_bytes),
                    (self.pred_cb.as_ref(), 0),
                    (self.succ_cb.as_ref(), 0),
                    (self.seq.as_ref(), bi * n * 4),
                    (self.probs.as_ref(), bi * slots * 4),
                ],
                &[bytemuck::bytes_of(&wa)],
                Grid::Threadgroups {
                    groups: (1, 1, 1),
                    tg: (1024, 1, 1),
                },
            )?;
        }
        Ok(())
    }

    /// Read back per-lane linear draft tokens (`B` vectors of length `ml_k`) after `encode_draft_blocks_multilane`.
    pub fn read_drafted_multilane(&self, num_lanes: usize, ml_k: usize) -> Result<Vec<Vec<u32>>> {
        let n = self.config.block_size;
        let vocab = self.config.vocab_size as u32;
        let seq = buf_as_slice::<u32>(&self.seq, num_lanes * n);
        let mut out = Vec::with_capacity(num_lanes);
        for bi in 0..num_lanes {
            let mut drafts = Vec::with_capacity(ml_k);
            for s in 0..ml_k {
                let tok = seq[bi * n + 1 + s];
                ensure!(tok < vocab, "df2 batched lane {bi} emitted invalid draft token {tok} >= {vocab}");
                drafts.push(tok);
            }
            out.push(drafts);
        }
        Ok(out)
    }
    /// into an open concurrent Metal compute pass!
    #[allow(clippy::too_many_arguments)]
    pub fn encode_draft_block<F, E>(
        &self,
        pass: &ComputePass<'_>,
        slot: usize,
        anchor_tok: u32,
        anchor_pos: usize,
        max_draft_nodes: usize,
        tree_mode: bool,
        temperature: f32,
        draft_lm_head: &QLinear,
        shortlist_lut: Option<&Buffer>,
        dispatch_embed: &E,
        dispatch_lin: &F,
    ) -> Result<()>
    where
        E: Fn(&ComputePass<'_>, &Buffer, &Buffer, usize) -> Result<()>,
        F: Fn(&ComputePass<'_>, &QLinear, &Buffer, usize, &Buffer, usize, usize) -> Result<()>,
    {
        let cfg = &self.config;
        let n = cfg.block_size;
        let slots = n - 1;
        let h = cfg.hidden_size;
        let qw = cfg.q_width();
        let kvw = cfg.kv_width();
        let stride = qw + 2 * kvw;
        let g_div = cfg.conv_group_size;
        let w4 = h / 4;

        {
            let ids = buf_as_mut_slice::<u32>(&self.ids, n);
            ids[0] = anchor_tok;
            for s in 1..n {
                ids[s] = cfg.mask_token_id;
            }
            buf_as_mut_slice::<u32>(&self.seq, n)[0] = anchor_tok;
        }

        // 1. Target embed_tokens -> BF16 `emb_bf16`, then copy to FP32 `resid` + L0 `in_norm` -> `x`
        dispatch_embed(pass, &self.ids, &self.emb_bf16, n)?;
        pass.barrier();
        let na0 = Df2NormArgs {
            rows: n as u32,
            width: h as u32,
            eps: cfg.rms_norm_eps,
            _pad: 0,
        };
        pass.dispatch(
            &self.kernels.resid_init_norm,
            &[
                (self.emb_bf16.as_ref(), 0),
                (self.layers[0].in_norm.as_ref(), 0),
                (self.resid.as_ref(), 0),
                (self.x.as_ref(), 0),
            ],
            &[bytemuck::bytes_of(&na0)],
            Grid::Threadgroups {
                groups: (n, 1, 1),
                tg: (256, 1, 1),
            },
        )?;
        pass.barrier();

        let sc = &self.slot_caches[slot];
        let hi = anchor_pos + n;
        let scale = (DF2_HEAD_DIM as f32).sqrt().recip();

        // 2. Five hybrid DFlash2 layers
        for i in 0..cfg.num_layers {
            let l = &self.layers[i];

            // 2a. Attn conv prepare
            dispatch_lin(pass, &l.attn_conv_proj, &self.x, 0, &self.dyn_buf, 0, n)?;
            pass.barrier();
            let ca = Df2ConvArgs {
                rows: n as u32,
                width: h as u32,
                block: n as u32,
                groups: cfg.conv_groups() as u32,
                side: 0,
                taps: cfg.conv_kernel_size as u32,
            };
            pass.dispatch(
                &self.kernels.gdc_prepare,
                &[
                    (self.x.as_ref(), 0),
                    (self.dyn_buf.as_ref(), 0),
                    (l.attn_conv_base.as_ref(), 0),
                    (self.xc.as_ref(), 0),
                ],
                &[bytemuck::bytes_of(&ca)],
                Grid::Threadgroups {
                    groups: (w4.div_ceil(128), n, 1),
                    tg: (128, 1, 1),
                },
            )?;
            pass.barrier();

            // 2b. QKV fused + prep_qkv (writes draft K/V into ring[anchor_pos .. hi))
            dispatch_lin(pass, &l.qkv_fused, &self.xc, 0, &self.qkv, 0, n)?;
            pass.barrier();
            let pa = Df2PrepArgs {
                rows: n as u32,
                heads: cfg.num_heads as u32,
                kv_heads: cfg.num_kv_heads as u32,
                pos0: anchor_pos as u32,
                stride: stride as u32,
                q_off: 0,
                k_off: qw as u32,
                v_off: (qw + kvw) as u32,
                ring: cfg.layer_ring(i) as u32,
                rope: u32::from(cfg.use_rope_layer[i]),
                eps: cfg.rms_norm_eps,
                theta: cfg.rope_theta,
            };
            pass.dispatch(
                &self.kernels.prep_qkv,
                &[
                    (self.qkv.as_ref(), 0),
                    (l.q_norm.as_ref(), 0),
                    (l.k_norm.as_ref(), 0),
                    (self.q.as_ref(), 0),
                    (sc.k_rings[i].as_ref(), 0),
                    (sc.v_rings[i].as_ref(), 0),
                ],
                &[bytemuck::bytes_of(&pa)],
                Grid::Threadgroups {
                    groups: (cfg.num_heads + cfg.num_kv_heads, n, 1),
                    tg: (32, 1, 1),
                },
            )?;
            pass.barrier();

            // 2c. Ring GQA attention (split-K across 256-key blocks; single-pass direct write when blocks==1)
            let span = cfg.effective_layer_span(i);
            let lo = (anchor_pos + 1).saturating_sub(span).max(sc.from);
            let first = lo / DF2_KEY_BLOCK;
            let blocks = (hi - 1) / DF2_KEY_BLOCK - first + 1;
            let aa = Df2AttendArgs {
                rows: n as u32,
                pos0: anchor_pos as u32,
                heads: cfg.num_heads as u32,
                groups: cfg.num_kv_heads as u32,
                blocks: blocks as u32,
                chunk: DF2_KEY_BLOCK as u32,
                first: first as u32,
                scale,
                hi: hi as u32,
                window: span as u32,
                ring: cfg.layer_ring(i) as u32,
                floor: sc.from as u32,
            };
            let g_ratio = cfg.num_heads / cfg.num_kv_heads;
            let use_r4 = g_ratio == 4
                && n % 4 == 0
                && std::env::var_os("CHONKMETAL_NO_DF2_R4").is_none();
            let (att_kern, att_grid) = if use_r4 {
                (
                    &self.kernels.attend_split_r4,
                    Grid::Threadgroups {
                        groups: (cfg.num_kv_heads, n / 4, blocks),
                        tg: (32, 4, 1),
                    },
                )
            } else {
                (
                    &self.kernels.attend_split,
                    Grid::Threadgroups {
                        groups: (cfg.num_kv_heads, n, blocks),
                        tg: (32, g_ratio, 1),
                    },
                )
            };
            pass.dispatch(
                att_kern,
                &[
                    (self.q.as_ref(), 0),
                    (sc.k_rings[i].as_ref(), 0),
                    (sc.v_rings[i].as_ref(), 0),
                    (self.pm.as_ref(), 0),
                    (self.pl.as_ref(), 0),
                    (self.po.as_ref(), 0),
                    (self.attn.as_ref(), 0),
                ],
                &[bytemuck::bytes_of(&aa)],
                att_grid,
            )?;
            pass.barrier();
            if blocks > 1 {
                pass.dispatch(
                    &self.kernels.attend_merge,
                    &[
                        (self.pm.as_ref(), 0),
                        (self.pl.as_ref(), 0),
                        (self.po.as_ref(), 0),
                        (self.attn.as_ref(), 0),
                    ],
                    &[bytemuck::bytes_of(&aa)],
                    Grid::Threadgroups {
                        groups: (cfg.num_heads, n, 1),
                        tg: (32, 1, 1),
                    },
                )?;
                pass.barrier();
            }

            // 2d. o_proj + fused finish_conv(side=1) + residual add + post_attention_layernorm
            dispatch_lin(pass, &l.o_proj, &self.attn, 0, &self.y, 0, n)?;
            pass.barrier();
            let cna = Df2ConvNormArgs {
                rows: n as u32,
                width: h as u32,
                block: n as u32,
                groups: (h / g_div) as u32,
                side: 1,
                taps: cfg.conv_kernel_size as u32,
                eps: cfg.rms_norm_eps,
                _pad: 0,
            };
            pass.dispatch(
                &self.kernels.gdc_finish_add_norm,
                &[
                    (self.resid.as_ref(), 0),
                    (self.y.as_ref(), 0),
                    (self.dyn_buf.as_ref(), 0),
                    (l.attn_conv_base.as_ref(), 0),
                    (l.post_norm.as_ref(), 0),
                    (self.x.as_ref(), 0),
                ],
                &[bytemuck::bytes_of(&cna)],
                Grid::Threadgroups {
                    groups: (n, 1, 1),
                    tg: (768, 1, 1),
                },
            )?;
            pass.barrier();

            // 2e. MLP conv prepare + gate_up + SwiGLU + down + finish_conv + next norm
            dispatch_lin(pass, &l.mlp_conv_proj, &self.x, 0, &self.dyn_buf, 0, n)?;
            pass.barrier();
            pass.dispatch(
                &self.kernels.gdc_prepare,
                &[
                    (self.x.as_ref(), 0),
                    (self.dyn_buf.as_ref(), 0),
                    (l.mlp_conv_base.as_ref(), 0),
                    (self.xc.as_ref(), 0),
                ],
                &[bytemuck::bytes_of(&ca)],
                Grid::Threadgroups {
                    groups: (w4.div_ceil(128), n, 1),
                    tg: (128, 1, 1),
                },
            )?;
            pass.barrier();

            dispatch_lin(pass, &l.gate_up_fused, &self.xc, 0, &self.gu, 0, n)?;
            pass.barrier();
            let act_a = Df2ActArgs {
                rows: n as u32,
                width: cfg.intermediate_size as u32,
            };
            pass.dispatch(
                &self.kernels.swiglu,
                &[(self.gu.as_ref(), 0), (self.act.as_ref(), 0)],
                &[bytemuck::bytes_of(&act_a)],
                Grid::Threads {
                    grid: (cfg.intermediate_size / 4, n, 1),
                    tg: (256, 1, 1),
                },
            )?;
            pass.barrier();

            dispatch_lin(pass, &l.down_proj, &self.act, 0, &self.y, 0, n)?;
            pass.barrier();
            let next_nw = if i + 1 < cfg.num_layers {
                &self.layers[i + 1].in_norm
            } else {
                &self.norm
            };
            pass.dispatch(
                &self.kernels.gdc_finish_add_norm,
                &[
                    (self.resid.as_ref(), 0),
                    (self.y.as_ref(), 0),
                    (self.dyn_buf.as_ref(), 0),
                    (l.mlp_conv_base.as_ref(), 0),
                    (next_nw.as_ref(), 0),
                    (self.x.as_ref(), 0),
                ],
                &[bytemuck::bytes_of(&cna)],
                Grid::Threadgroups {
                    groups: (n, 1, 1),
                    tg: (768, 1, 1),
                },
            )?;
            pass.barrier();
        }

        // 3. Draft LM head (shortlist or full) || CandidateSelector hidden_projection concurrently!
        // Mathematical exactness: emitting at most `max_n` drafted nodes can NEVER read slot >= `max_n`
        // (longest possible chain has depths 0..max_n-1), so only projecting `active_slots = max_n` rows
        // is 100% bit-exact while halving LM-head + top-32 work for Tree-8 (`max_n = 7` -> 1 sg8 wave)!
        let max_n = max_draft_nodes.clamp(1, slots.min(MAX_TREE_NODES - 1));
        let active_slots = max_n;
        let x_draft_off = h * 2; // skip anchor row 0 -> rows [1..1 + active_slots)
        let head_vocab = draft_lm_head.out_dim;
        dispatch_lin(pass, draft_lm_head, &self.x, x_draft_off, &self.logits_bf16, 0, active_slots)?;
        dispatch_lin(pass, &self.h_proj, &self.x, x_draft_off, &self.hid_proj, 0, active_slots)?;
        pass.barrier();

        // 4. Exact 2-stage Top-32 extraction
        let chunks = head_vocab.div_ceil(2048);
        let ta = Df2TopkArgs {
            rows: active_slots as u32,
            vocab: head_vocab as u32,
            k: cfg.selector_top_k as u32,
            stride: head_vocab as u32,
            chunks: chunks as u32,
            has_lut: u32::from(shortlist_lut.is_some()),
        };
        let lut_buf = shortlist_lut.unwrap_or(&self.ids);
        pass.dispatch(
            &self.kernels.topk32_part,
            &[
                (self.logits_bf16.as_ref(), 0),
                (self.pvals.as_ref(), 0),
                (self.pids.as_ref(), 0),
                (lut_buf.as_ref(), 0),
            ],
            &[bytemuck::bytes_of(&ta)],
            Grid::Threadgroups {
                groups: (chunks, active_slots, 1),
                tg: (256, 1, 1),
            },
        )?;
        pass.barrier();
        pass.dispatch(
            &self.kernels.topk32_join,
            &[
                (self.pvals.as_ref(), 0),
                (self.pids.as_ref(), 0),
                (self.tvals.as_ref(), 0),
                (self.tids.as_ref(), 0),
            ],
            &[bytemuck::bytes_of(&ta)],
            Grid::Threadgroups {
                groups: (active_slots, 1, 1),
                tg: (256, 1, 1),
            },
        )?;
        pass.barrier();

        // 5. CandidateSelector walk (best-first Tree-DFlash2 OR linear chain)
        let inv_t = tree_walk_inv_t(temperature);
        if tree_mode {
            let twa = Df2TreeWalkArgs {
                slots: active_slots as u32,
                rank: cfg.selector_rank as u32,
                top: cfg.selector_top_k as u32,
                vocab: cfg.vocab_size as u32,
                max_nodes: max_n as u32,
                root_branch: 8,
                deep_branch: 4,
                softcap: cfg.final_logit_softcapping,
                inv_t,
                min_prob: 0.01,
            };
            pass.dispatch(
                &self.kernels.tree_walk,
                &[
                    (self.tvals.as_ref(), 0),
                    (self.tids.as_ref(), 0),
                    (self.hid_proj.as_ref(), 0),
                    (self.pred_cb.as_ref(), 0),
                    (self.succ_cb.as_ref(), 0),
                    (self.seq.as_ref(), 0),
                    (self.probs.as_ref(), 0),
                    (self.tree_parents.as_ref(), 0),
                ],
                &[bytemuck::bytes_of(&twa)],
                Grid::Threadgroups {
                    groups: (1, 1, 1),
                    tg: (1024, 1, 1),
                },
            )?;
        } else {
            let wa = Df2WalkArgs {
                slots: active_slots as u32,
                rank: cfg.selector_rank as u32,
                top: cfg.selector_top_k as u32,
                vocab: cfg.vocab_size as u32,
                softcap: cfg.final_logit_softcapping,
                inv_t,
            };
            pass.dispatch(
                &self.kernels.walk,
                &[
                    (self.tvals.as_ref(), 0),
                    (self.tids.as_ref(), 0),
                    (self.hid_proj.as_ref(), 0),
                    (self.pred_cb.as_ref(), 0),
                    (self.succ_cb.as_ref(), 0),
                    (self.seq.as_ref(), 0),
                    (self.probs.as_ref(), 0),
                ],
                &[bytemuck::bytes_of(&wa)],
                Grid::Threadgroups {
                    groups: (1, 1, 1),
                    tg: (1024, 1, 1),
                },
            )?;
        }
        Ok(())
    }

    /// Read back GPU walk output and build a validated `SpecTree` (`root 0 = anchor`, `1..=n = drafted nodes`).
    pub fn read_drafted_tree(
        &self,
        anchor_tok: u32,
        max_draft_nodes: usize,
        tree_mode: bool,
    ) -> Result<SpecTree> {
        let cap = max_draft_nodes.clamp(1, (self.config.block_size - 1).min(MAX_TREE_NODES - 1));
        let seq = buf_as_slice::<u32>(&self.seq, self.config.block_size);
        let probs = buf_as_slice::<f32>(&self.probs, self.config.block_size - 1);
        let raw_parents = buf_as_slice::<i32>(&self.tree_parents, self.config.block_size);
        build_spec_tree_from_walk(
            anchor_tok,
            seq,
            probs,
            raw_parents,
            cap,
            self.config.vocab_size as u32,
            tree_mode,
        )
    }
}

/// Convert `df2_tree_walk` / `df2_walk` GPU output arrays into a validated `SpecTree`.
///
/// In `df2_tree_walk`:
/// - `raw_parents[15]` = number of drafted nodes emitted (`0..=15`)
/// - `seq[1 + i]` = token of drafted node `i`
/// - `raw_parents[i]` = `-1` if child of anchor (`SpecTree` node `0`), else `p in 0..i` (`SpecTree` node `p + 1`)
pub fn build_spec_tree_from_walk(
    anchor_tok: u32,
    seq: &[u32],
    probs: &[f32],
    raw_parents: &[i32],
    max_draft_nodes: usize,
    vocab_size: u32,
    tree_mode: bool,
) -> Result<SpecTree> {
    let cap = max_draft_nodes.min(MAX_TREE_NODES - 1).min(seq.len().saturating_sub(1));
    let mut tokens = Vec::with_capacity(1 + cap);
    let mut parents = Vec::with_capacity(1 + cap);
    let mut dprobs = Vec::with_capacity(1 + cap);
    tokens.push(anchor_tok);
    parents.push(-1i32);
    dprobs.push(1.0f32);

    if tree_mode {
        let emitted = (raw_parents.get(15).copied().unwrap_or(0).max(0) as usize).min(cap);
        for i in 0..emitted {
            let tok = seq[1 + i];
            let p_raw = raw_parents[i];
            if tok >= vocab_size || p_raw < -1 || (p_raw as isize) >= (i as isize) {
                break;
            }
            let spec_par = p_raw + 1;
            // Deduplicate identical siblings under the same parent (strict SpecTree invariant)
            let dup = (1..tokens.len()).any(|u| parents[u] == spec_par && tokens[u] == tok);
            if dup {
                // Skip duplicate node? Wait: later nodes might reference `i + 1` as parent, so only break cleanly.
                break;
            }
            tokens.push(tok);
            parents.push(spec_par);
            dprobs.push(probs[i].clamp(0.0, 1.0));
        }
    } else {
        for i in 0..cap {
            let tok = seq[1 + i];
            if tok >= vocab_size {
                break;
            }
            tokens.push(tok);
            parents.push(i as i32);
            dprobs.push(probs[i].clamp(0.0, 1.0));
        }
    }

    let topo = SpecTreeTopology::from_parents(&parents)?;
    SpecTree::new(topo, &tokens, &dprobs)
}

/// Inverse temperature used by `df2_tree_walk` to allocate the 16-node draft tree.
///
/// `verify_tree_stochastic` is 100% lossless for any deterministic tree topology because it samples
/// directly from target logits at `temperature` and matches against `tree.children`. Clamping
/// `inv_t <= 1.0` ensures low nonzero temperatures (e.g. `T = 0.35` in coding agents) keep the
/// full multi-branch tree instead of over-sharpening into a single linear chain.
#[inline]
pub(crate) fn tree_walk_inv_t(temperature: f32) -> f32 {
    if temperature > 1.0 {
        1.0 / temperature
    } else {
        1.0
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn parses_locked_nemochonk_dflash2_config_and_rejects_mismatch() {
        let target = NemoChonkConfig::default();
        let sample = r#"{
            "architectures": ["DFlash2DraftModel"],
            "attention_bias": false,
            "dflash_config": {
                "block_size": 16,
                "conv_group_size": 16,
                "conv_kernel_size": 4,
                "mask_token_id": 999,
                "selector_rank": 256,
                "selector_top_k": 32,
                "tap_mode": "block_readout",
                "target_layer_ids": [0, 10, 19, 29, 39]
            },
            "head_dim": 128,
            "hidden_size": 3072,
            "intermediate_size": 12288,
            "is_causal": false,
            "layer_types": [
                "sliding_attention", "sliding_attention", "sliding_attention",
                "sliding_attention", "full_attention"
            ],
            "no_rope_layers": [4],
            "num_attention_heads": 24,
            "num_hidden_layers": 5,
            "num_key_value_heads": 8,
            "rms_norm_eps": 1e-6,
            "rope_theta": 10000.0,
            "sliding_window": 4096,
            "vocab_size": 262144
        }"#;

        let cfg = DFlash2Config::from_json_str(sample, &target).unwrap();
        assert_eq!(cfg.num_layers, 5);
        assert_eq!(cfg.block_size, 16);
        assert_eq!(cfg.mask_token_id, 999);
        assert_eq!(cfg.dyn_width(), 1536);
        assert_eq!(cfg.tap_width(), 15360);
        assert_eq!(cfg.layer_ring(0), 4224);
        assert_eq!(cfg.layer_ring(4), 4224);
        assert!(cfg.use_rope_layer[0] && !cfg.use_rope_layer[4]);
        assert!(!cfg.is_global_layer[0] && cfg.is_global_layer[4]);
        assert_eq!(cfg.tap_slot_of(0), Some(0));
        assert_eq!(cfg.tap_slot_of(19), Some(2));
        assert_eq!(cfg.tap_slot_of(39), Some(4));
        assert_eq!(cfg.tap_slot_of(18), None);

        assert_eq!(tree_walk_inv_t(0.0), 1.0);
        assert_eq!(tree_walk_inv_t(0.35), 1.0);
        assert_eq!(tree_walk_inv_t(1.0), 1.0);
        assert!((tree_walk_inv_t(2.0) - 0.5).abs() < 1e-6);

        let mut bad_target = target;
        bad_target.hidden_size = 2048;
        assert!(DFlash2Config::from_json_str(sample, &bad_target).is_err());
    }

    #[test]
    fn builds_valid_16_node_spec_tree_from_df2_tree_walk() {
        let mut seq = [0u32; 16];
        seq[0] = 42;
        for i in 1..16 {
            seq[i] = 100 + i as u32;
        }
        let probs = [0.8f32; 15];
        // Root children: 0, 1; children of 0: 2, 3; child of 1: 4; chain 2->5->6->7
        let mut raw_parents = [-1i32; 16];
        raw_parents[0] = -1;
        raw_parents[1] = -1;
        raw_parents[2] = 0;
        raw_parents[3] = 0;
        raw_parents[4] = 1;
        raw_parents[5] = 2;
        raw_parents[6] = 5;
        raw_parents[7] = 6;
        raw_parents[15] = 8; // 8 drafted nodes + root = 9 total nodes

        let tree = build_spec_tree_from_walk(42, &seq, &probs, &raw_parents, 15, 262144, true).unwrap();
        assert_eq!(tree.num_nodes(), 9);
        assert_eq!(tree.tokens[0], 42);
        assert_eq!(tree.topology.parent_idx[0], -1);
        assert_eq!(tree.topology.parent_idx[1], 0);
        assert_eq!(tree.topology.parent_idx[2], 0);
        assert_eq!(tree.topology.parent_idx[3], 1);
        assert_eq!(tree.topology.parent_idx[4], 1);
        assert_eq!(tree.topology.parent_idx[5], 2);
        assert_eq!(tree.topology.parent_idx[6], 3);
        assert_eq!(tree.topology.parent_idx[7], 6);
        assert_eq!(tree.topology.parent_idx[8], 7);
        assert_eq!(tree.topology.depths[8], 5);
    }

    fn write_test_safetensors(
        path: &Path,
        meta: &[(&str, &str)],
        tensors: &[(&str, &str, &[usize], &[u8])],
    ) {
        let mut hdr = serde_json::Map::new();
        let mut m = serde_json::Map::new();
        for &(k, v) in meta {
            m.insert(k.to_string(), Value::String(v.to_string()));
        }
        hdr.insert("__metadata__".to_string(), Value::Object(m));
        let mut offset = 0usize;
        for &(name, dtype, shape, raw) in tensors {
            let end = offset + raw.len();
            hdr.insert(
                name.to_string(),
                serde_json::json!({
                    "dtype": dtype,
                    "shape": shape,
                    "data_offsets": [offset, end],
                }),
            );
            offset = end;
        }
        let hdr_bytes = serde_json::to_vec(&Value::Object(hdr)).unwrap();
        let mut out = Vec::with_capacity(8 + hdr_bytes.len() + offset);
        out.extend_from_slice(&(hdr_bytes.len() as u64).to_le_bytes());
        out.extend_from_slice(&hdr_bytes);
        for &(_, _, _, raw) in tensors {
            out.extend_from_slice(raw);
        }
        std::fs::write(path, out).unwrap();
    }

    #[test]
    fn drafter_lora_patch_parses_kv_invariant_and_folds_exact_delta() {
        let tmp = std::env::temp_dir().join(format!(
            "chonkmetal-df2-lora-test-{}.safetensors",
            std::process::id()
        ));
        // rank=2, in_dim=4, out_dim=3, scale=2.0
        let a_f32: [f32; 8] = [
            1.0, -2.0, 0.5, 4.0, // row 0
            -1.0, 3.0, 2.0, 0.25, // row 1
        ];
        let b_f32: [f32; 6] = [
            0.5, -0.25, // out 0
            1.0, 2.0, // out 1
            0.0, 0.0, // out 2
        ];
        let a_bf16: Vec<u8> = a_f32
            .iter()
            .flat_map(|&v| bf16::from_f32(v).to_le_bytes())
            .collect();
        let b_bf16: Vec<u8> = b_f32
            .iter()
            .flat_map(|&v| bf16::from_f32(v).to_le_bytes())
            .collect();

        write_test_safetensors(
            &tmp,
            &[
                ("name", "repo-speed-lora"),
                ("rank", "2"),
                ("alpha", "4.0"),
                ("scale", "2.0"),
                ("base_al", "2.95"),
                ("adapted_al", "3.42"),
            ],
            &[
                ("layers.0.self_attn.q_proj.lora_a", "BF16", &[2, 4], &a_bf16),
                ("layers.0.self_attn.q_proj.lora_b", "BF16", &[3, 2], &b_bf16),
            ],
        );

        assert!(is_dflash2_lora_file(&tmp));
        let patch = DrafterLoraPatch::load(&tmp).unwrap();
        assert!(!patch.info.kv_modified);
        assert_eq!(patch.info.tensors_applied, 1);
        assert_eq!(patch.info.rank, 2);
        assert!((patch.info.scale - 2.0).abs() < 1e-6);
        assert_eq!(patch.info.name, "repo-speed-lora");
        assert_eq!(patch.info.base_al, Some(2.95));
        assert_eq!(patch.info.adapted_al, Some(3.42));

        let pair = patch
            .get_for_weight("layers.0.self_attn.q_proj.weight")
            .unwrap();
        assert!(patch
            .get_for_weight("layers.0.self_attn.k_proj.weight")
            .is_none());

        // Base row 1: [10.0, -5.0, 0.25, 1.0]
        let base_f32 = [10.0f32, -5.0, 0.25, 1.0];
        let base_bf16: Vec<u8> = base_f32
            .iter()
            .flat_map(|&v| bf16::from_f32(v).to_le_bytes())
            .collect();
        let mut folded = [0.0f32; 4];
        fold_bf16_row_with_lora(&base_bf16, Some((pair, 1)), &mut folded);
        // Expected: base + 2.0 * (1.0 * a[0] + 2.0 * a[1])
        // a[0] + 2*a[1] = [-1.0, 4.0, 4.5, 4.5] -> *2 = [-2.0, 8.0, 9.0, 9.0]
        let expected = [8.0f32, 3.0, 9.25, 10.0];
        for (got, exp) in folded.iter().zip(expected.iter()) {
            assert!((got - exp).abs() < 1e-4, "got {got} vs exp {exp}");
        }

        // k_proj LoRA must set kv_modified = true
        write_test_safetensors(
            &tmp,
            &[("scale", "1.0")],
            &[
                ("layers.0.self_attn.k_proj.lora_a", "BF16", &[2, 4], &a_bf16),
                ("layers.0.self_attn.k_proj.lora_b", "BF16", &[3, 2], &b_bf16),
            ],
        );
        let kv_patch = DrafterLoraPatch::load(&tmp).unwrap();
        assert!(kv_patch.info.kv_modified);
        let _ = std::fs::remove_file(&tmp);
    }
}
