//! Para Instincts LoRA adapter loader & **4-way blended LoRA** per-lane SGMV engine.
//!
//! Targets KV-invariant shared backbone projections across NemoChonk-Nano-95B:
//! - `OutProj`:  `linear_attn.o_proj` (1536 -> 3072) and `self_attn.o_proj` (4096 -> 3072)
//! - `SharedW1`: `mlp.shared_experts.w1` (3072 -> 4096)
//! - `SharedW2`: `mlp.shared_experts.w2` (4096 -> 3072)
//! - `LatentUp`: `mlp.routed_expert_up_proj` (768 -> 3072)
//!
//! Because K/V projections and Lightning Indexer keys are untouched, all adapters and
//! 4-way blends share 100% zero-copy paged DSA KV prefixes and execute simultaneously
//! across concurrent Para lanes in a single batched forward pass without serializing slots!

use std::collections::HashMap;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicUsize, Ordering};

use anyhow::{ensure, Context, Result};
use bytemuck::{Pod, Zeroable};
pub use para_core::AdapterSummary;
use serde_json::Value;
use sha2::{Digest, Sha256};

use crate::config::NemoChonkConfig;
use crate::metal::{buf_as_mut_slice, Buffer, ComputePass, Grid, Kernel, MetalContext};
use crate::safetensors::SafetensorsFile;

pub const MAX_LORA_RANK: usize = 64;
pub const MAX_BLEND_SLOTS: usize = 4;
pub const NUM_LORA_TARGETS: usize = 4;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[repr(usize)]
pub enum LoraTarget {
    OutProj = 0,
    SharedW1 = 1,
    SharedW2 = 2,
    LatentUp = 3,
}

impl LoraTarget {
    pub fn dims(self, cfg: &NemoChonkConfig, is_linear: bool) -> (usize, usize) {
        match self {
            LoraTarget::OutProj => {
                let in_d = if is_linear {
                    cfg.gdp.v_inner()
                } else {
                    cfg.num_attention_heads * cfg.head_dim
                };
                (in_d, cfg.hidden_size)
            }
            LoraTarget::SharedW1 => (cfg.hidden_size, cfg.moe.expert_hidden_dim),
            LoraTarget::SharedW2 => (cfg.moe.expert_hidden_dim, cfg.hidden_size),
            LoraTarget::LatentUp => (cfg.moe.expert_latent_dim, cfg.hidden_size),
        }
    }
}

#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable, Default)]
pub struct LoraMeta {
    pub rank: u32,
    pub scale: f32,
}

#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable, PartialEq)]
pub struct RowLora {
    pub id: i32,
    pub weight: f32,
}

impl RowLora {
    pub const NONE: Self = Self {
        id: -1,
        weight: 0.0,
    };
}

#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
pub struct LoraParams {
    pub m: u32,
    pub in_dim: u32,
    pub out_dim: u32,
    pub max_rank: u32,
    pub y_col_off: u32,
    pub y_stride: u32,
}

/// Per-adapter phase-gating parameters resolved from adapter metadata and/or request overrides.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct AdapterPhaseGate {
    pub think_scale: f32,
    pub answer_scale: f32,
    pub think_ramp_start: Option<u32>,
    pub think_ramp_tokens: Option<u32>,
}

impl AdapterPhaseGate {
    /// Returns the effective scale inside `[THINK]` at `reasoning_tokens`.
    pub fn think_scale_at(self, reasoning_tokens: usize) -> f32 {
        compute_think_scale(
            self.think_scale,
            reasoning_tokens,
            self.think_ramp_start,
            self.think_ramp_tokens,
        )
    }

    pub fn is_phase_gated(self) -> bool {
        (self.think_scale - self.answer_scale).abs() > 1e-6 || self.think_ramp_start.is_some()
    }
}

/// Computes the effective LoRA scale inside `[THINK]` with an optional linear ramp.
pub fn compute_think_scale(
    base_scale: f32,
    reasoning_tokens: usize,
    ramp_start: Option<u32>,
    ramp_tokens: Option<u32>,
) -> f32 {
    let Some(start) = ramp_start else {
        return base_scale;
    };
    let rt = reasoning_tokens as u32;
    if rt < start {
        return 0.0;
    }
    let span = ramp_tokens.unwrap_or(0);
    if span == 0 {
        return base_scale;
    }
    let frac = ((rt - start) as f32 / span as f32).clamp(0.0, 1.0);
    base_scale * frac
}

/// Scales a resolved adapter blend for phase-gated inference (`0.0` inside `[THINK]`, `1.0` after).
pub fn scale_adapters(adapters: &[(usize, f32)], scale: f32) -> Vec<(usize, f32)> {
    if !scale.is_finite() || scale.abs() <= 1e-5 || adapters.is_empty() {
        return Vec::new();
    }
    if (scale - 1.0).abs() <= 1e-5 {
        return adapters.to_vec();
    }
    adapters
        .iter()
        .filter_map(|&(id, w)| {
            let sw = w * scale;
            (sw.is_finite() && sw.abs() > 1e-5).then_some((id, sw))
        })
        .collect()
}

/// Scales each adapter in a blend by its own multiplier, dropping entries whose scaled weight is
/// non-finite or `<= 1e-5`.
pub fn scale_adapters_per_entry(
    adapters: &[(usize, f32)],
    scales: impl IntoIterator<Item = f32>,
) -> Vec<(usize, f32)> {
    adapters
        .iter()
        .zip(scales)
        .filter_map(|(&(id, w), scale)| {
            if !scale.is_finite() || scale.abs() <= 1e-5 {
                return None;
            }
            let sw = w * scale;
            (sw.is_finite() && sw.abs() > 1e-5).then_some((id, sw))
        })
        .collect()
}

/// Pure-CPU adapter catalog & 4-way blend resolver (shared by GPU `LoraRegistry` and CPU mock server).
#[derive(Debug, Clone, Default)]
pub struct AdapterCatalog {
    pub dir: Option<PathBuf>,
    pub adapters: Vec<AdapterSummary>,
    pub name_to_id: HashMap<String, usize>,
}

impl AdapterCatalog {
    pub fn from_summaries(dir: Option<PathBuf>, adapters: Vec<AdapterSummary>) -> Self {
        let mut name_to_id = HashMap::with_capacity(adapters.len());
        for a in &adapters {
            name_to_id.insert(a.name.clone(), a.id);
        }
        Self {
            dir,
            adapters,
            name_to_id,
        }
    }

    pub fn is_empty(&self) -> bool {
        self.adapters.is_empty()
    }

    pub fn names(&self) -> Vec<String> {
        self.adapters.iter().map(|a| a.name.clone()).collect()
    }

    pub fn resolve_id(&self, name: Option<&str>) -> Option<usize> {
        name.and_then(|n| self.name_to_id.get(n).copied())
    }

    /// Parses a single adapter (`"edit-rust"`) OR an N-way linear blend up to `MAX_BLEND_SLOTS` (4):
    /// - `"edit-rust+review-arch"` -> 0.50 / 0.50
    /// - `"0.50*surgical-editor+0.30*edit-ts+0.20*harness"`
    /// - `"a:0.4+b:0.3+c:0.2+d:0.1"`
    pub fn resolve_spec(&self, spec: Option<&str>) -> Option<(Vec<(usize, f32)>, String)> {
        let raw = spec?.trim();
        if raw.is_empty() || raw.eq_ignore_ascii_case("base") || raw.eq_ignore_ascii_case("none") {
            return None;
        }
        let parts: Vec<&str> = raw
            .split('+')
            .map(str::trim)
            .filter(|s| !s.is_empty())
            .collect();
        if parts.is_empty() {
            return None;
        }
        let default_w = if parts.len() == 1 {
            1.0f32
        } else {
            1.0f32 / (parts.len().min(MAX_BLEND_SLOTS) as f32)
        };

        let mut resolved: Vec<(usize, f32)> = Vec::with_capacity(MAX_BLEND_SLOTS);
        let mut labels: Vec<String> = Vec::with_capacity(MAX_BLEND_SLOTS);
        for part in parts {
            if resolved.len() >= MAX_BLEND_SLOTS {
                break;
            }
            let (name_s, weight_opt) = if let Some((lhs, rhs)) = part.split_once('*') {
                if let Ok(w) = lhs.trim().parse::<f32>() {
                    (rhs.trim(), Some(w))
                } else if let Ok(w) = rhs.trim().parse::<f32>() {
                    (lhs.trim(), Some(w))
                } else {
                    (part, None)
                }
            } else if let Some((lhs, rhs)) = part.rsplit_once(':') {
                if let Ok(w) = rhs.trim().parse::<f32>() {
                    (lhs.trim(), Some(w))
                } else {
                    (part, None)
                }
            } else {
                (part, None)
            };

            let w = weight_opt.unwrap_or(default_w);
            if !w.is_finite() || w.abs() < 1e-4 {
                continue;
            }
            let clamped = w.clamp(-2.0, 2.0);
            if let Some(&id) = self.name_to_id.get(name_s) {
                let canon = self.adapters[id].name.clone();
                if let Some(existing) = resolved.iter_mut().find(|(eid, _)| *eid == id) {
                    existing.1 = (existing.1 + clamped).clamp(-2.0, 2.0);
                } else {
                    resolved.push((id, clamped));
                    labels.push(canon);
                }
            }
        }

        if resolved.is_empty() {
            return None;
        }
        let display = if resolved.len() == 1 && (resolved[0].1 - 1.0).abs() < 1e-3 {
            labels[0].clone()
        } else {
            resolved
                .iter()
                .zip(labels.iter())
                .map(|((_, w), n)| format!("{w:.2}*{n}"))
                .collect::<Vec<_>>()
                .join("+")
        };
        Some((resolved, display))
    }

    /// Digest of the weights an effective (phase scaled) blend applies: file contents, load scale
    /// and blend weight, in order. Unlike ids it means the same thing after a reload or a restart.
    /// `None` when an id is unknown.
    pub fn blend_digest(&self, adapters: &[(usize, f32)]) -> Option<String> {
        let mut h = Sha256::new();
        for &(id, w) in adapters {
            let a = self.adapters.get(id)?;
            h.update((a.sha256.len() as u64).to_le_bytes());
            h.update(a.sha256.as_bytes());
            h.update(a.scale.to_bits().to_le_bytes());
            h.update(w.to_bits().to_le_bytes());
        }
        Some(format!("{:x}", h.finalize())[..32].to_string())
    }

    /// Weight-averaged metadata `think_lora_scale` when all adapters in `adapters` declare one.
    pub fn metadata_think_lora_scale(&self, adapters: &[(usize, f32)]) -> Option<f32> {
        if adapters.is_empty() {
            return None;
        }
        let mut w_sum = 0.0f32;
        let mut acc = 0.0f32;
        for &(id, w) in adapters {
            let s = self.adapters.get(id)?.think_lora_scale?;
            let aw = w.abs();
            acc += s.clamp(0.0, 1.0) * aw;
            w_sum += aw;
        }
        (w_sum > 1e-5).then_some((acc / w_sum).clamp(0.0, 1.0))
    }

    /// Weight-averaged metadata `answer_lora_scale` (scale outside `[THINK]`) when all adapters declare one.
    pub fn metadata_answer_lora_scale(&self, adapters: &[(usize, f32)]) -> Option<f32> {
        if adapters.is_empty() {
            return None;
        }
        let mut w_sum = 0.0f32;
        let mut acc = 0.0f32;
        for &(id, w) in adapters {
            let s = self.adapters.get(id)?.answer_lora_scale?;
            let aw = w.abs();
            acc += s.clamp(0.0, 1.0) * aw;
            w_sum += aw;
        }
        (w_sum > 1e-5).then_some((acc / w_sum).clamp(0.0, 1.0))
    }

    /// Weight-averaged metadata `think_ramp_start` when all adapters in `adapters` declare one.
    pub fn metadata_think_ramp_start(&self, adapters: &[(usize, f32)]) -> Option<u32> {
        if adapters.is_empty() {
            return None;
        }
        let mut w_sum = 0.0f64;
        let mut acc = 0.0f64;
        for &(id, w) in adapters {
            let v = self.adapters.get(id)?.think_ramp_start?;
            let aw = w.abs() as f64;
            acc += (v as f64) * aw;
            w_sum += aw;
        }
        (w_sum > 1e-5).then_some((acc / w_sum).round().max(0.0) as u32)
    }

    /// Weight-averaged metadata `think_ramp_tokens` when all adapters in `adapters` declare one.
    pub fn metadata_think_ramp_tokens(&self, adapters: &[(usize, f32)]) -> Option<u32> {
        if adapters.is_empty() {
            return None;
        }
        let mut w_sum = 0.0f64;
        let mut acc = 0.0f64;
        for &(id, w) in adapters {
            let v = self.adapters.get(id)?.think_ramp_tokens?;
            let aw = w.abs() as f64;
            acc += (v as f64) * aw;
            w_sum += aw;
        }
        (w_sum > 1e-5).then_some((acc / w_sum).round().max(0.0) as u32)
    }

    /// Resolves per-adapter phase-gating settings for every entry in `adapters`.
    ///
    /// Explicit request-level overrides apply to every adapter in the blend when `Some`. When
    /// `None`, each adapter uses its own metadata field, falling back to `default_think_scale`
    /// for `think_scale`, `1.0` for `answer_scale`, and `None` for ramp fields.
    pub fn resolve_phase_gates(
        &self,
        adapters: &[(usize, f32)],
        think_override: Option<f32>,
        answer_override: Option<f32>,
        ramp_start_override: Option<u32>,
        ramp_tokens_override: Option<u32>,
        default_think_scale: f32,
    ) -> Vec<AdapterPhaseGate> {
        let default_think = if default_think_scale.is_finite() {
            default_think_scale.clamp(0.0, 1.0)
        } else {
            1.0
        };
        adapters
            .iter()
            .map(|&(id, _)| {
                let meta = self.adapters.get(id);
                let think_scale = think_override
                    .or_else(|| meta.and_then(|a| a.think_lora_scale))
                    .unwrap_or(default_think)
                    .clamp(0.0, 1.0);
                let answer_scale = answer_override
                    .or_else(|| meta.and_then(|a| a.answer_lora_scale))
                    .unwrap_or(1.0)
                    .clamp(0.0, 1.0);
                let think_ramp_start =
                    ramp_start_override.or_else(|| meta.and_then(|a| a.think_ramp_start));
                let think_ramp_tokens =
                    ramp_tokens_override.or_else(|| meta.and_then(|a| a.think_ramp_tokens));
                AdapterPhaseGate {
                    think_scale,
                    answer_scale,
                    think_ramp_start,
                    think_ramp_tokens,
                }
            })
            .collect()
    }
}

/// Discover Para Instincts LoRA files in a directory (`<name>.safetensors` or `<name>/adapters.safetensors`).
pub fn discover_adapter_files(dir: &Path) -> Result<Vec<(String, PathBuf, Option<PathBuf>)>> {
    if !dir.exists() {
        return Ok(Vec::new());
    }
    let mut found = Vec::new();
    for entry in std::fs::read_dir(dir)
        .with_context(|| format!("failed to read adapters dir {}", dir.display()))?
    {
        let entry = entry?;
        let path = entry.path();
        if path.is_file() && path.extension().and_then(|s| s.to_str()) == Some("safetensors") {
            let name = path
                .file_stem()
                .and_then(|s| s.to_str())
                .unwrap_or("adapter")
                .to_string();
            found.push((name, path, None));
        } else if path.is_dir() {
            let st = path.join("adapters.safetensors");
            let st_alt = path.join("adapter_model.safetensors");
            let st_path = if st.exists() {
                Some(st)
            } else if st_alt.exists() {
                Some(st_alt)
            } else {
                None
            };
            if let Some(st_path) = st_path {
                let name = path
                    .file_name()
                    .and_then(|s| s.to_str())
                    .unwrap_or("adapter")
                    .to_string();
                let cfg = path.join("adapter_config.json");
                found.push((name, st_path, cfg.exists().then_some(cfg)));
            }
        }
    }
    found.sort_by(|a, b| a.0.cmp(&b.0));
    Ok(found)
}

/// Match a safetensors LoRA key to `(layer_idx, target, is_a)` supporting both MLX and PEFT naming.
pub fn parse_lora_tensor_key(key: &str) -> Option<(usize, LoraTarget, bool)> {
    let is_a = if key.ends_with(".lora_a") || key.ends_with(".lora_A.weight") {
        true
    } else if key.ends_with(".lora_b") || key.ends_with(".lora_B.weight") {
        false
    } else {
        return None;
    };
    let rest = key
        .strip_prefix("base_model.model.")
        .unwrap_or(key)
        .strip_prefix("model.layers.")?;
    let (layer_str, tail) = rest.split_once('.')?;
    let layer_idx: usize = layer_str.parse().ok()?;
    let target = if tail.starts_with("linear_attn.o_proj.") || tail.starts_with("self_attn.o_proj.")
    {
        LoraTarget::OutProj
    } else if tail.starts_with("mlp.shared_experts.w1.") {
        LoraTarget::SharedW1
    } else if tail.starts_with("mlp.shared_experts.w2.") {
        LoraTarget::SharedW2
    } else if tail.starts_with("mlp.routed_expert_up_proj.") {
        LoraTarget::LatentUp
    } else {
        return None;
    };
    Some((layer_idx, target, is_a))
}

struct ParsedAdapterRaw {
    name: String,
    path: PathBuf,
    st: SafetensorsFile,
    scale: f32,
    rank: usize,
    description: Option<String>,
    eval_score: Option<f64>,
    pairs: HashMap<(usize, usize), (String, String, usize)>,
}

fn parse_adapter_file(
    cfg: &NemoChonkConfig,
    name: String,
    st_path: PathBuf,
    cfg_path: Option<PathBuf>,
) -> Result<Option<ParsedAdapterRaw>> {
    let st = SafetensorsFile::open(&st_path)?;
    let cfg_val: Option<Value> = cfg_path
        .as_ref()
        .and_then(|p| std::fs::read_to_string(p).ok())
        .and_then(|s| serde_json::from_str(&s).ok());

    let mut a_keys: HashMap<(usize, usize), String> = HashMap::new();
    let mut b_keys: HashMap<(usize, usize), String> = HashMap::new();
    for k in st.tensors.keys() {
        if let Some((l, t, is_a)) = parse_lora_tensor_key(k) {
            if l < cfg.num_blocks() {
                if is_a {
                    a_keys.insert((l, t as usize), k.clone());
                } else {
                    b_keys.insert((l, t as usize), k.clone());
                }
            }
        }
    }

    let mut pairs = HashMap::new();
    let mut max_r = 0usize;
    for (lt, ka) in a_keys {
        if let Some(kb) = b_keys.get(&lt) {
            let info_a = &st.tensors[&ka];
            if info_a.shape.len() == 2 {
                let r = info_a.shape[0].min(info_a.shape[1]);
                if r > 0 && r <= MAX_LORA_RANK {
                    max_r = max_r.max(r);
                    pairs.insert(lt, (ka, kb.clone(), r));
                }
            }
        }
    }
    if pairs.is_empty() {
        return Ok(None);
    }

    let alpha = st
        .metadata
        .get("lora_alpha")
        .and_then(|s| s.parse::<f32>().ok())
        .or_else(|| {
            cfg_val
                .as_ref()
                .and_then(|v| v.get("lora_alpha"))
                .and_then(|x| x.as_f64())
                .map(|x| x as f32)
        });
    let explicit_scale = st
        .metadata
        .get("lora_scale")
        .and_then(|s| s.parse::<f32>().ok())
        .or_else(|| {
            cfg_val
                .as_ref()
                .and_then(|v| v.get("lora_parameters"))
                .and_then(|p| p.get("scale"))
                .and_then(|x| x.as_f64())
                .map(|x| x as f32)
        });
    let scale = explicit_scale
        .or_else(|| alpha.map(|a| a / max_r as f32))
        .unwrap_or(1.0);
    let description = st.metadata.get("description").cloned().or_else(|| {
        cfg_val
            .as_ref()
            .and_then(|v| v.get("description"))
            .and_then(|x| x.as_str())
            .map(|s| s.to_string())
    });
    let eval_score = st
        .metadata
        .get("eval_score")
        .and_then(|s| s.parse::<f64>().ok())
        .or_else(|| {
            cfg_val
                .as_ref()
                .and_then(|v| v.get("eval_score"))
                .and_then(|x| x.as_f64())
        });

    Ok(Some(ParsedAdapterRaw {
        name,
        path: st_path,
        st,
        scale,
        rank: max_r,
        description,
        eval_score,
        pairs,
    }))
}

/// GPU slab for one `(layer, target)` across all `K` loaded adapters.
pub struct TargetSlab {
    pub a_slab: Buffer, // [K, max_rank, in_dim] BF16
    pub b_slab: Buffer, // [K, out_dim, max_rank] BF16
    pub meta: Buffer,   // [K] LoraMeta
    pub max_rank: usize,
}

/// GPU-resident 4-way blended LoRA registry.
pub struct LoraRegistry {
    pub catalog: AdapterCatalog,
    pub slabs: Vec<[Option<TargetSlab>; NUM_LORA_TARGETS]>,
    pub row_adapter_slots: [Buffer; MAX_BLEND_SLOTS],
    pub mid_buf: Buffer,
    pub active_slots: AtomicUsize,
    pub max_m: usize,
}

impl LoraRegistry {
    pub fn empty(ctx: &MetalContext, dir: Option<PathBuf>, max_m: usize) -> Result<Self> {
        let cap = max_m.max(16);
        let init = vec![RowLora::NONE; cap];
        let row_adapter_slots = [
            ctx.alloc_shared_bytes(bytemuck::cast_slice(&init))?,
            ctx.alloc_shared_bytes(bytemuck::cast_slice(&init))?,
            ctx.alloc_shared_bytes(bytemuck::cast_slice(&init))?,
            ctx.alloc_shared_bytes(bytemuck::cast_slice(&init))?,
        ];
        let mid_buf = ctx.alloc_private(cap * MAX_LORA_RANK * 4)?;
        Ok(Self {
            catalog: AdapterCatalog::from_summaries(dir, Vec::new()),
            slabs: Vec::new(),
            row_adapter_slots,
            mid_buf,
            active_slots: AtomicUsize::new(0),
            max_m: cap,
        })
    }

    pub fn load_dir(
        ctx: &MetalContext,
        cfg: &NemoChonkConfig,
        dir: &Path,
        max_m: usize,
    ) -> Result<Self> {
        let files = discover_adapter_files(dir)?;
        let mut loaded = Vec::new();
        for (name, st_path, cfg_path) in files {
            if let Some(raw) = parse_adapter_file(cfg, name, st_path, cfg_path)? {
                loaded.push(raw);
            }
        }
        if loaded.is_empty() {
            return Self::empty(ctx, Some(dir.to_path_buf()), max_m);
        }

        let k = loaded.len();
        let mut summaries = Vec::with_capacity(k);
        for (id, lr) in loaded.iter().enumerate() {
            let mut total_bytes = 0usize;
            for (&(l, tidx), &(_, _, r)) in &lr.pairs {
                let target = match tidx {
                    0 => LoraTarget::OutProj,
                    1 => LoraTarget::SharedW1,
                    2 => LoraTarget::SharedW2,
                    _ => LoraTarget::LatentUp,
                };
                let (in_d, out_d) = target.dims(cfg, cfg.blocks[l].is_linear());
                total_bytes += (r * in_d + out_d * r) * 2;
            }
            summaries.push(AdapterSummary {
                sha256: format!("{:x}", Sha256::digest(&lr.st.mmap)),
                id,
                name: lr.name.clone(),
                path: lr.path.to_string_lossy().into_owned(),
                rank: lr.rank,
                scale: lr.scale,
                active_modules: lr.pairs.len(),
                size_mb: total_bytes as f64 / (1024.0 * 1024.0),
                description: lr.description.clone(),
                eval_score: lr.eval_score,
                generation: lr.st.metadata.get("generation").and_then(|s| s.parse().ok()),
                gain_pp: lr.st.metadata.get("gain_pp").and_then(|s| s.parse().ok()),
                gate_size: lr.st.metadata.get("gate_size").and_then(|s| s.parse().ok()),
                gate_metric: lr.st.metadata.get("gate_metric").cloned(),
                think_lora_scale: lr
                    .st
                    .metadata
                    .get("think_lora_scale")
                    .and_then(|s| s.parse::<f32>().ok())
                    .filter(|v| v.is_finite())
                    .map(|v| v.clamp(0.0, 1.0)),
                answer_lora_scale: lr
                    .st
                    .metadata
                    .get("answer_lora_scale")
                    .and_then(|s| s.parse::<f32>().ok())
                    .filter(|v| v.is_finite())
                    .map(|v| v.clamp(0.0, 1.0)),
                think_ramp_start: lr
                    .st
                    .metadata
                    .get("think_ramp_start")
                    .and_then(|s| s.parse::<u32>().ok()),
                think_ramp_tokens: lr
                    .st
                    .metadata
                    .get("think_ramp_tokens")
                    .and_then(|s| s.parse::<u32>().ok()),
                objective: lr.st.metadata.get("objective").cloned(),
            });
        }

        let mut slabs = Vec::with_capacity(cfg.num_blocks());
        for l in 0..cfg.num_blocks() {
            let is_lin = cfg.blocks[l].is_linear();
            let mut layer_slabs: [Option<TargetSlab>; NUM_LORA_TARGETS] = [None, None, None, None];
            for target in [
                LoraTarget::OutProj,
                LoraTarget::SharedW1,
                LoraTarget::SharedW2,
                LoraTarget::LatentUp,
            ] {
                let tidx = target as usize;
                let max_r = loaded
                    .iter()
                    .filter_map(|lr| lr.pairs.get(&(l, tidx)).map(|&(_, _, r)| r))
                    .max()
                    .unwrap_or(0);
                if max_r == 0 {
                    continue;
                }
                let r_pad = max_r.div_ceil(4) * 4;
                let (in_dim, out_dim) = target.dims(cfg, is_lin);
                let mut a_all = vec![0u16; k * r_pad * in_dim];
                let mut b_all = vec![0u16; k * out_dim * r_pad];
                let mut metas = vec![LoraMeta::default(); k];

                for (aid, lr) in loaded.iter().enumerate() {
                    if let Some((ka, kb, r)) = lr.pairs.get(&(l, tidx)) {
                        let a_bf16 = read_matrix_bf16_flex(&lr.st, ka, *r, in_dim)?;
                        let b_bf16 = read_matrix_bf16_flex(&lr.st, kb, out_dim, *r)?;
                        let a_dst = &mut a_all[aid * r_pad * in_dim..(aid + 1) * r_pad * in_dim];
                        a_dst[..(*r) * in_dim].copy_from_slice(&a_bf16);
                        let b_dst = &mut b_all[aid * out_dim * r_pad..(aid + 1) * out_dim * r_pad];
                        for n in 0..out_dim {
                            b_dst[n * r_pad..n * r_pad + (*r)]
                                .copy_from_slice(&b_bf16[n * (*r)..(n + 1) * (*r)]);
                        }
                        metas[aid] = LoraMeta {
                            rank: *r as u32,
                            scale: lr.scale,
                        };
                    }
                }
                layer_slabs[tidx] = Some(TargetSlab {
                    a_slab: ctx.alloc_shared_bytes(bytemuck::cast_slice(&a_all))?,
                    b_slab: ctx.alloc_shared_bytes(bytemuck::cast_slice(&b_all))?,
                    meta: ctx.alloc_shared_bytes(bytemuck::cast_slice(&metas))?,
                    max_rank: r_pad,
                });
            }
            slabs.push(layer_slabs);
        }

        let cap = max_m.max(16);
        let init = vec![RowLora::NONE; cap];
        let row_adapter_slots = [
            ctx.alloc_shared_bytes(bytemuck::cast_slice(&init))?,
            ctx.alloc_shared_bytes(bytemuck::cast_slice(&init))?,
            ctx.alloc_shared_bytes(bytemuck::cast_slice(&init))?,
            ctx.alloc_shared_bytes(bytemuck::cast_slice(&init))?,
        ];
        let mid_buf = ctx.alloc_private(cap * MAX_LORA_RANK * 4)?;

        Ok(Self {
            catalog: AdapterCatalog::from_summaries(Some(dir.to_path_buf()), summaries),
            slabs,
            row_adapter_slots,
            mid_buf,
            active_slots: AtomicUsize::new(0),
            max_m: cap,
        })
    }

    /// Populate up to 4 per-row weighted adapter blend slots for the current batch.
    pub fn set_row_adapters_weighted(&self, rows: &[&[(usize, f32)]]) -> bool {
        if self.catalog.is_empty() || rows.is_empty() {
            self.active_slots.store(0, Ordering::Relaxed);
            return false;
        }
        let n = rows.len().min(self.max_m);
        let k = self.catalog.adapters.len();
        let mut used_slots = 0usize;
        let mut slices: Vec<&mut [RowLora]> = self
            .row_adapter_slots
            .iter()
            .map(|b| buf_as_mut_slice::<RowLora>(b, n))
            .collect();
        for (row_idx, adapters) in rows.iter().take(n).enumerate() {
            let mut slot_idx = 0usize;
            for &(id, weight) in adapters.iter() {
                if slot_idx >= MAX_BLEND_SLOTS {
                    break;
                }
                if id < k && weight.is_finite() && weight.abs() > 1e-5 {
                    slices[slot_idx][row_idx] = RowLora {
                        id: id as i32,
                        weight,
                    };
                    slot_idx += 1;
                }
            }
            used_slots = used_slots.max(slot_idx);
            while slot_idx < MAX_BLEND_SLOTS {
                slices[slot_idx][row_idx] = RowLora::NONE;
                slot_idx += 1;
            }
        }
        self.active_slots.store(used_slots, Ordering::Relaxed);
        used_slots > 0
    }

    /// Dispatch active 4-way blended SGMV LoRA delta directly onto `y_buf` in-place.
    #[allow(clippy::too_many_arguments)]
    pub fn apply_in_pass(
        &self,
        pass: &ComputePass<'_>,
        shrink_k: &Kernel,
        expand_k: &Kernel,
        layer: usize,
        target: LoraTarget,
        is_linear: bool,
        cfg: &NemoChonkConfig,
        x_buf: &Buffer,
        y_buf: &Buffer,
        m: usize,
    ) -> Result<()> {
        let active = self.active_slots.load(Ordering::Relaxed);
        if active == 0 || m == 0 {
            return Ok(());
        }
        let Some(slab) = self.slabs.get(layer).and_then(|s| s[target as usize].as_ref()) else {
            return Ok(());
        };
        let (in_dim, out_dim) = target.dims(cfg, is_linear);
        let params = LoraParams {
            m: m as u32,
            in_dim: in_dim as u32,
            out_dim: out_dim as u32,
            max_rank: slab.max_rank as u32,
            y_col_off: 0,
            y_stride: out_dim as u32,
        };
        let p_bytes = bytemuck::bytes_of(&params);

        for slot in 0..active {
            pass.dispatch(
                shrink_k,
                &[
                    (x_buf.as_ref(), 0),
                    (slab.a_slab.as_ref(), 0),
                    (self.row_adapter_slots[slot].as_ref(), 0),
                    (slab.meta.as_ref(), 0),
                    (self.mid_buf.as_ref(), 0),
                ],
                &[p_bytes],
                Grid::Threadgroups {
                    groups: (slab.max_rank, m, 1),
                    tg: (32, 1, 1),
                },
            )?;
            pass.barrier_buf(self.mid_buf.as_ref());
            pass.dispatch(
                expand_k,
                &[
                    (self.mid_buf.as_ref(), 0),
                    (slab.b_slab.as_ref(), 0),
                    (self.row_adapter_slots[slot].as_ref(), 0),
                    (slab.meta.as_ref(), 0),
                    (y_buf.as_ref(), 0),
                ],
                &[p_bytes],
                Grid::Threads {
                    grid: (out_dim, m, 1),
                    tg: (256.min(out_dim), 1, 1),
                },
            )?;
            pass.barrier_buf(y_buf.as_ref());
        }
        Ok(())
    }
}

/// Reads `[rows, cols]` BF16, automatically transposing `[cols, rows]` (handles MLX vs PEFT orientation).
fn read_matrix_bf16_flex(
    st: &SafetensorsFile,
    name: &str,
    rows: usize,
    cols: usize,
) -> Result<Vec<u16>> {
    let info = &st.tensors[name];
    if info.shape == [rows, cols] {
        return st.read_2d_bf16(name, rows, cols);
    }
    ensure!(
        info.shape == [cols, rows],
        "LoRA tensor {name:?} shape {:?} matches neither [{rows}, {cols}] nor [{cols}, {rows}]",
        info.shape
    );
    let transposed = st.read_2d_bf16(name, cols, rows)?;
    let mut out = vec![0u16; rows * cols];
    for c in 0..cols {
        for r in 0..rows {
            out[r * cols + c] = transposed[c * rows + r];
        }
    }
    Ok(out)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn mk_summary(id: usize, name: &str, think_scale: Option<f32>) -> AdapterSummary {
        AdapterSummary {
            sha256: format!("deadbeef{id}"),
            id,
            name: name.to_string(),
            path: format!("/tmp/{name}.safetensors"),
            rank: 16,
            scale: 1.0,
            active_modules: 64,
            size_mb: 12.5,
            description: Some(format!("Specialist {name}")),
            eval_score: Some(0.92),
            generation: Some(1),
            gain_pp: Some(4.2),
            gate_size: Some(25),
            gate_metric: Some("pass@1".into()),
            think_lora_scale: think_scale,
            answer_lora_scale: Some(1.0),
            think_ramp_start: None,
            think_ramp_tokens: None,
            objective: Some("coding".into()),
        }
    }

    #[test]
    fn four_way_blend_parsing_and_phase_scaling() {
        let cat = AdapterCatalog::from_summaries(
            None,
            vec![
                mk_summary(0, "edit-rust", Some(0.0)),
                mk_summary(1, "review-arch", Some(0.5)),
                mk_summary(2, "harness-fix", Some(1.0)),
                mk_summary(3, "debug-trace", Some(0.5)),
                mk_summary(4, "extra-ignored", Some(1.0)),
            ],
        );

        let (blend, label) = cat
            .resolve_spec(Some("0.4*edit-rust+0.3*review-arch+0.2*harness-fix+0.1*debug-trace+0.5*extra-ignored"))
            .expect("4-way blend must resolve");
        assert_eq!(blend.len(), MAX_BLEND_SLOTS);
        assert_eq!(blend[0], (0, 0.4));
        assert_eq!(blend[1], (1, 0.3));
        assert_eq!(blend[2], (2, 0.2));
        assert_eq!(blend[3], (3, 0.1));
        assert!(label.contains("0.40*edit-rust"));
        assert!(!label.contains("extra-ignored"));

        // Colon syntax & equal-weight shorthand
        let (b2, _) = cat.resolve_spec(Some("edit-rust+review-arch")).unwrap();
        assert_eq!(b2, vec![(0, 0.5), (1, 0.5)]);
        let (b3, _) = cat.resolve_spec(Some("edit-rust:0.7+review-arch:0.3")).unwrap();
        assert_eq!(b3, vec![(0, 0.7), (1, 0.3)]);

        // Think phase scaling & metadata average
        assert!(scale_adapters(&blend, 0.0).is_empty());
        let half = scale_adapters(&blend, 0.5);
        assert!((half[0].1 - 0.2).abs() < 1e-6);
        let avg_scale = cat.metadata_think_lora_scale(&blend).unwrap();
        let expected = (0.4 * 0.0 + 0.3 * 0.5 + 0.2 * 1.0 + 0.1 * 0.5) / 1.0;
        assert!((avg_scale - expected).abs() < 1e-5);
        let ans_scale = cat.metadata_answer_lora_scale(&blend).unwrap();
        assert!((ans_scale - 1.0).abs() < 1e-5);
        let think_only_cat = AdapterCatalog::from_summaries(
            None,
            vec![AdapterSummary {
                think_lora_scale: Some(1.0),
                answer_lora_scale: Some(0.0),
                think_ramp_start: Some(160),
                think_ramp_tokens: Some(160),
                ..mk_summary(0, "thinkingless-r1", Some(1.0))
            }],
        );
        let (to, _) = think_only_cat.resolve_spec(Some("thinkingless-r1")).unwrap();
        assert_eq!(think_only_cat.metadata_think_lora_scale(&to), Some(1.0));
        assert_eq!(think_only_cat.metadata_answer_lora_scale(&to), Some(0.0));
        assert_eq!(think_only_cat.metadata_think_ramp_start(&to), Some(160));
        assert_eq!(think_only_cat.metadata_think_ramp_tokens(&to), Some(160));
    }

    #[test]
    fn per_adapter_phase_gating_isolates_think_and_answer_and_respects_overrides() {
        let cat = AdapterCatalog::from_summaries(
            None,
            vec![
                AdapterSummary {
                    think_lora_scale: Some(1.0),
                    answer_lora_scale: Some(0.0),
                    think_ramp_start: Some(160),
                    think_ramp_tokens: Some(160),
                    ..mk_summary(0, "thinkingless", Some(1.0))
                },
                AdapterSummary {
                    think_lora_scale: Some(0.0),
                    answer_lora_scale: Some(1.0),
                    think_ramp_start: None,
                    think_ramp_tokens: None,
                    ..mk_summary(1, "surgical-editor", Some(0.0))
                },
                AdapterSummary {
                    think_lora_scale: None,
                    answer_lora_scale: None,
                    think_ramp_start: None,
                    think_ramp_tokens: None,
                    ..mk_summary(2, "unannotated", None)
                },
            ],
        );

        let (blend, _) = cat.resolve_spec(Some("thinkingless+surgical-editor")).unwrap();
        assert_eq!(blend, vec![(0, 0.5), (1, 0.5)]);

        let gates = cat.resolve_phase_gates(&blend, None, None, None, None, 0.0);
        assert!(gates.iter().any(|g| g.is_phase_gated()));

        // Inside [THINK]: thinkingless ramps independently, surgical-editor stays dropped (0.0).
        assert!(scale_adapters_per_entry(&blend, gates.iter().map(|g| g.think_scale_at(0))).is_empty());
        let mid = scale_adapters_per_entry(&blend, gates.iter().map(|g| g.think_scale_at(240)));
        assert_eq!(mid.len(), 1);
        assert_eq!(mid[0].0, 0);
        assert!((mid[0].1 - 0.25).abs() < 1e-6);
        let full = scale_adapters_per_entry(&blend, gates.iter().map(|g| g.think_scale_at(320)));
        assert_eq!(full, vec![(0, 0.5)]);

        // Outside [THINK]: only surgical-editor remains active; thinkingless is dropped (0.0).
        let ans = scale_adapters_per_entry(&blend, gates.iter().map(|g| g.answer_scale));
        assert_eq!(ans, vec![(1, 0.5)]);

        // Explicit request-level override applies to ALL adapters in the blend.
        let (no_ramp_blend, _) = cat.resolve_spec(Some("thinkingless+surgical-editor")).unwrap();
        let overridden = cat.resolve_phase_gates(
            &no_ramp_blend,
            Some(0.25),
            None,
            Some(0),
            Some(0),
            0.0,
        );
        let ov_think =
            scale_adapters_per_entry(&no_ramp_blend, overridden.iter().map(|g| g.think_scale_at(0)));
        assert_eq!(ov_think, vec![(0, 0.125), (1, 0.125)]);
        assert_eq!(
            scale_adapters_per_entry(&no_ramp_blend, overridden.iter().map(|g| g.answer_scale)),
            vec![(1, 0.5)]
        );

        // Missing metadata falls back per-adapter (server default for think, 1.0 for answer)
        // without suppressing sibling adapters that DO declare metadata.
        let (mixed, _) = cat.resolve_spec(Some("thinkingless+unannotated")).unwrap();
        let mixed_gates = cat.resolve_phase_gates(&mixed, None, None, None, None, 0.4);
        assert_eq!(
            scale_adapters_per_entry(&mixed, mixed_gates.iter().map(|g| g.think_scale_at(0))),
            vec![(2, 0.2)]
        );
        assert_eq!(
            scale_adapters_per_entry(&mixed, mixed_gates.iter().map(|g| g.think_scale_at(320))),
            vec![(0, 0.5), (2, 0.2)]
        );
        assert_eq!(
            scale_adapters_per_entry(&mixed, mixed_gates.iter().map(|g| g.answer_scale)),
            vec![(2, 0.5)]
        );
    }

    #[test]
    fn blend_digest_follows_weights_not_ids_or_names() {
        let mk = |id, name: &str, sha: &str, scale| AdapterSummary {
            sha256: sha.into(),
            scale,
            ..mk_summary(id, name, None)
        };
        let cat = |v| AdapterCatalog::from_summaries(None, v);
        let before = cat(vec![mk(0, "edit", "e1", 2.0), mk(1, "review", "r1", 2.0)]);
        let edit = before.blend_digest(&[(0, 1.0)]).unwrap();
        assert_eq!(edit.len(), 32);

        // A new file sorted first moves every id; the same weights keep their digest.
        let shifted = cat(vec![mk(0, "aaa", "a1", 2.0), mk(1, "edit-renamed", "e1", 2.0)]);
        assert_eq!(shifted.blend_digest(&[(1, 1.0)]).unwrap(), edit);
        // The same id and name with new contents, another load scale or another weight is not it.
        assert_ne!(cat(vec![mk(0, "edit", "e2", 2.0)]).blend_digest(&[(0, 1.0)]).unwrap(), edit);
        assert_ne!(cat(vec![mk(0, "edit", "e1", 1.0)]).blend_digest(&[(0, 1.0)]).unwrap(), edit);
        assert_ne!(before.blend_digest(&[(0, 0.5)]).unwrap(), edit);
        assert_ne!(before.blend_digest(&[(1, 1.0)]).unwrap(), edit);
        assert_ne!(before.blend_digest(&[(0, 1.0), (1, 1.0)]).unwrap(), edit);
        assert_eq!(before.blend_digest(&[(0, 1.0), (7, 1.0)]), None);
    }

    #[test]
    fn lora_key_parser_matches_mlx_and_peft_nemochonk_targets() {
        assert_eq!(
            parse_lora_tensor_key("model.layers.3.self_attn.o_proj.lora_a"),
            Some((3, LoraTarget::OutProj, true))
        );
        assert_eq!(
            parse_lora_tensor_key("base_model.model.model.layers.0.linear_attn.o_proj.lora_B.weight"),
            Some((0, LoraTarget::OutProj, false))
        );
        assert_eq!(
            parse_lora_tensor_key("model.layers.4.mlp.shared_experts.w1.lora_a"),
            Some((4, LoraTarget::SharedW1, true))
        );
        assert_eq!(
            parse_lora_tensor_key("model.layers.4.mlp.routed_expert_up_proj.lora_b"),
            Some((4, LoraTarget::LatentUp, false))
        );
        // KV projections are intentionally ignored to keep prefix sharing 100% adapter-invariant!
        assert_eq!(
            parse_lora_tensor_key("model.layers.3.self_attn.k_proj.lora_a"),
            None
        );
    }
}
