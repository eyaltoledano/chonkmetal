//! NemoChonk-Nano-95B-A7B configuration loader (`config.json` / `params.json`).
//!
//! Supports all published MLX NemoChonk builds out of the box:
//! - `Q4/Q6/Q8-MXFP4-MTP-MLX` (512 experts, 4/6/8-bit affine g64 trunk, native MXFP4 g32 experts)
//! - `REAP-448` / `REAP-384` (dynamic `moe.num_experts` with structural expert pruning)
//! - Hybrid/mixed per-layer quantization maps (`quantization` / `quantization_config`)
//! - Unquantized BF16 reference checkpoints

use std::collections::BTreeMap;
use std::path::Path;

use anyhow::{anyhow, bail, ensure, Context, Result};
use serde::{Deserialize, Serialize};
use serde_json::Value;

pub const DEFAULT_HYBRID_PATTERN: &str =
    "M-M-M*EMEMEM*EMEMEMEM*EMEMEMEM*EMEMEMEM*EMEMEMEM*EMEMEMEM*EMEMEM*EMEM-M-";

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub enum MixerKind {
    /// Gated DeltaNet with 3 Householder updates (`M`).
    Gdp,
    /// DeepSeek Sparse Attention with Lightning Indexer (`*`).
    Dsa,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub enum FfnKind {
    /// Mixer-only layer (no FFN block).
    None,
    /// Dense clamped-squared-ReLU FFN (`-`).
    Dense,
    /// LatentMoE with shared experts + top-k routed MXFP4 experts (`E`).
    LatentMoE,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub struct BlockSpec {
    pub index: usize,
    pub mixer: MixerKind,
    pub ffn: FfnKind,
}

impl BlockSpec {
    pub fn is_linear(self) -> bool {
        self.mixer == MixerKind::Gdp
    }

    pub fn is_dsa(self) -> bool {
        self.mixer == MixerKind::Dsa
    }

    pub fn has_dense(self) -> bool {
        self.ffn == FfnKind::Dense
    }

    pub fn has_moe(self) -> bool {
        self.ffn == FfnKind::LatentMoE
    }

    pub fn has_ffn(self) -> bool {
        self.ffn != FfnKind::None
    }

    pub fn code(self) -> &'static str {
        match (self.mixer, self.ffn) {
            (MixerKind::Gdp, FfnKind::None) => "M",
            (MixerKind::Gdp, FfnKind::Dense) => "M-",
            (MixerKind::Gdp, FfnKind::LatentMoE) => "ME",
            (MixerKind::Dsa, FfnKind::None) => "*",
            (MixerKind::Dsa, FfnKind::Dense) => "*-",
            (MixerKind::Dsa, FfnKind::LatentMoE) => "*E",
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub enum QuantMode {
    Affine,
    MxFp4,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub struct QuantSpec {
    pub group_size: usize,
    pub bits: usize,
    pub mode: QuantMode,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct QuantizationMap {
    pub default_trunk: Option<QuantSpec>,
    pub overrides: BTreeMap<String, QuantSpec>,
}

impl Default for QuantizationMap {
    fn default() -> Self {
        Self {
            default_trunk: None,
            overrides: BTreeMap::new(),
        }
    }
}

impl QuantizationMap {
    /// Parse MLX `quantization` / `quantization_config` JSON object.
    pub fn from_json(val: &Value) -> Result<Self> {
        let Some(obj) = val.as_object() else {
            return Ok(Self::default());
        };
        let default_trunk = parse_quant_spec(obj);
        let mut overrides = BTreeMap::new();
        for (k, v) in obj {
            if matches!(k.as_str(), "group_size" | "bits" | "mode") {
                continue;
            }
            if let Some(sub) = v.as_object() {
                if let Some(spec) = parse_quant_spec(sub) {
                    overrides.insert(k.clone(), spec);
                }
            }
        }
        Ok(Self {
            default_trunk,
            overrides,
        })
    }

    /// Resolve quantization spec for a tensor prefix (e.g. `model.layers.3.mlp.switch_mlp.w1`).
    pub fn for_prefix(&self, prefix: &str) -> Option<QuantSpec> {
        if let Some(&spec) = self.overrides.get(prefix) {
            return Some(spec);
        }
        self.default_trunk
    }
}

fn parse_quant_spec(obj: &serde_json::Map<String, Value>) -> Option<QuantSpec> {
    let bits = obj.get("bits")?.as_u64()? as usize;
    let group_size = obj.get("group_size")?.as_u64()? as usize;
    let mode = match obj
        .get("mode")
        .and_then(|v| v.as_str())
        .unwrap_or("affine")
        .to_ascii_lowercase()
        .as_str()
    {
        "mxfp4" => QuantMode::MxFp4,
        _ => QuantMode::Affine,
    };
    Some(QuantSpec {
        group_size,
        bits,
        mode,
    })
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub enum RouterBiasSpace {
    Score,
    Logit,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub enum RenormStrategy {
    NormalizedSigmoid,
    Sigmoid,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct GdpConfig {
    pub n_qk_heads: usize,
    pub n_v_heads: usize,
    pub qk_head_dim: usize,
    pub v_head_dim: usize,
    pub conv_kernel_size: usize,
    pub num_householder: usize,
    pub decay_lower_bound: Option<f32>,
}

impl Default for GdpConfig {
    fn default() -> Self {
        Self {
            n_qk_heads: 24,
            n_v_heads: 24,
            qk_head_dim: 128,
            v_head_dim: 64,
            conv_kernel_size: 4,
            num_householder: 3,
            decay_lower_bound: None,
        }
    }
}

impl GdpConfig {
    pub fn d_q(&self) -> usize {
        self.n_qk_heads * self.qk_head_dim
    }
    pub fn d_k(&self) -> usize {
        self.n_qk_heads * self.qk_head_dim * self.num_householder
    }
    pub fn d_v(&self) -> usize {
        self.n_v_heads * self.v_head_dim * self.num_householder
    }
    pub fn v_inner(&self) -> usize {
        self.n_v_heads * self.v_head_dim
    }
    pub fn conv_dim(&self) -> usize {
        self.d_q() + self.d_k() + self.d_v()
    }
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct DsaConfig {
    pub topk: usize,
    pub n_heads: usize,
    pub head_dim: usize,
    pub rope_head_dim: usize,
    pub norm_eps: f32,
}

impl Default for DsaConfig {
    fn default() -> Self {
        Self {
            topk: 2048,
            n_heads: 4,
            head_dim: 128,
            rope_head_dim: 0,
            norm_eps: 1e-6,
        }
    }
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct MoeConfig {
    pub num_experts: usize,
    pub num_experts_per_tok: usize,
    pub routed_scale: f32,
    pub expert_hidden_dim: usize,
    pub expert_latent_dim: usize,
    pub num_shared_experts: usize,
    pub renorm_strategy: RenormStrategy,
    pub router_bias_space: RouterBiasSpace,
    pub use_load_balancing_bias: bool,
    pub shortcut_moe_pos1: bool,
}

impl Default for MoeConfig {
    fn default() -> Self {
        Self {
            num_experts: 512,
            num_experts_per_tok: 10,
            routed_scale: 3.16,
            expert_hidden_dim: 4096,
            expert_latent_dim: 768,
            num_shared_experts: 1,
            renorm_strategy: RenormStrategy::NormalizedSigmoid,
            router_bias_space: RouterBiasSpace::Score,
            use_load_balancing_bias: true,
            shortcut_moe_pos1: true,
        }
    }
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct WideResidualConfig {
    pub num_residuals: usize,
    pub max_forget: f32,
}

impl Default for WideResidualConfig {
    fn default() -> Self {
        Self {
            num_residuals: 3,
            max_forget: 0.1,
        }
    }
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct MtpConfig {
    pub n_layers: usize,
    pub depth: usize,
    pub is_moe: bool,
    pub shortcut_moe: bool,
    pub dsa: DsaConfig,
}

impl Default for MtpConfig {
    fn default() -> Self {
        Self {
            n_layers: 1,
            depth: 3,
            is_moe: true,
            shortcut_moe: true,
            dsa: DsaConfig::default(),
        }
    }
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct NemoChonkConfig {
    pub model_type: String,
    pub vocab_size: usize,
    pub hidden_size: usize,
    pub intermediate_size: usize,
    pub num_hidden_layers: usize,
    pub num_attention_heads: usize,
    pub num_key_value_heads: usize,
    pub head_dim: usize,
    pub rms_norm_eps: f32,
    pub max_position_embeddings: usize,
    pub tie_word_embeddings: bool,
    pub rope_theta: f32,
    pub use_nope: bool,
    pub squared_relu_tanh_clamp_scale: f32,
    pub unemb_logits_in_fp32: bool,
    pub hybrid_layer_pattern: String,
    pub blocks: Vec<BlockSpec>,
    pub gdp: GdpConfig,
    pub dsa: DsaConfig,
    pub moe: MoeConfig,
    pub wide_residual: WideResidualConfig,
    pub mtp: Option<MtpConfig>,
    pub quantization: QuantizationMap,
}

impl Default for NemoChonkConfig {
    fn default() -> Self {
        let blocks = parse_hybrid_pattern(DEFAULT_HYBRID_PATTERN)
            .expect("built-in default hybrid pattern must be valid");
        Self {
            model_type: "nemochonk".to_string(),
            vocab_size: 262_144,
            hidden_size: 3072,
            intermediate_size: 12_288,
            num_hidden_layers: 72,
            num_attention_heads: 16,
            num_key_value_heads: 1,
            head_dim: 256,
            rms_norm_eps: 1e-5,
            max_position_embeddings: 1_048_576,
            tie_word_embeddings: false,
            rope_theta: 10_000.0,
            use_nope: true,
            squared_relu_tanh_clamp_scale: 16.0,
            unemb_logits_in_fp32: true,
            hybrid_layer_pattern: DEFAULT_HYBRID_PATTERN.to_string(),
            blocks,
            gdp: GdpConfig::default(),
            dsa: DsaConfig::default(),
            moe: MoeConfig::default(),
            wide_residual: WideResidualConfig::default(),
            mtp: Some(MtpConfig::default()),
            quantization: QuantizationMap::default(),
        }
    }
}

/// Parse NemoChonk `hybrid_layer_pattern` matching regex `[M*][-E]?`.
pub fn parse_hybrid_pattern(pattern: &str) -> Result<Vec<BlockSpec>> {
    let bytes = pattern.as_bytes();
    let mut blocks = Vec::new();
    let mut i = 0usize;
    while i < bytes.len() {
        let mixer = match bytes[i] {
            b'M' => MixerKind::Gdp,
            b'*' => MixerKind::Dsa,
            ch => bail!(
                "invalid hybrid_layer_pattern character '{}' at byte {} in {:?}",
                ch as char,
                i,
                pattern
            ),
        };
        i += 1;
        let ffn = if i < bytes.len() {
            match bytes[i] {
                b'-' => {
                    i += 1;
                    FfnKind::Dense
                }
                b'E' => {
                    i += 1;
                    FfnKind::LatentMoE
                }
                _ => FfnKind::None,
            }
        } else {
            FfnKind::None
        };
        blocks.push(BlockSpec {
            index: blocks.len(),
            mixer,
            ffn,
        });
    }
    ensure!(
        !blocks.is_empty(),
        "hybrid_layer_pattern must contain at least one layer"
    );
    Ok(blocks)
}

impl NemoChonkConfig {
    /// Load from a model directory (tries `config.json`, falls back to `params.json`).
    pub fn from_dir(model_dir: &Path) -> Result<Self> {
        let cfg_path = model_dir.join("config.json");
        let path = if cfg_path.exists() {
            cfg_path
        } else {
            model_dir.join("params.json")
        };
        Self::from_file(&path)
    }

    pub fn from_file(path: &Path) -> Result<Self> {
        let raw = std::fs::read_to_string(path)
            .with_context(|| format!("failed to read config {}", path.display()))?;
        Self::from_json_str(&raw)
            .with_context(|| format!("failed to parse NemoChonk config {}", path.display()))
    }

    pub fn from_json_str(raw: &str) -> Result<Self> {
        let v: Value = serde_json::from_str(raw)?;
        Self::from_json_value(&v)
    }

    pub fn from_json_value(v: &Value) -> Result<Self> {
        let mut cfg = Self::default();

        if let Some(s) = v.get("model_type").and_then(|x| x.as_str()) {
            cfg.model_type = s.to_string();
        }
        cfg.vocab_size = get_usize(v, &["vocab_size"]).unwrap_or(cfg.vocab_size);
        cfg.hidden_size = get_usize(v, &["dim", "hidden_size"]).unwrap_or(cfg.hidden_size);
        cfg.intermediate_size =
            get_usize(v, &["hidden_dim", "intermediate_size"]).unwrap_or(cfg.intermediate_size);
        cfg.num_hidden_layers =
            get_usize(v, &["n_layers", "num_hidden_layers"]).unwrap_or(cfg.num_hidden_layers);
        cfg.num_attention_heads =
            get_usize(v, &["n_heads", "num_attention_heads"]).unwrap_or(cfg.num_attention_heads);
        cfg.num_key_value_heads =
            get_usize(v, &["n_kv_heads", "num_key_value_heads"]).unwrap_or(cfg.num_key_value_heads);
        cfg.head_dim = get_usize(v, &["head_dim"]).unwrap_or(cfg.head_dim);
        cfg.rms_norm_eps = get_f32(v, &["norm_eps", "rms_norm_eps"]).unwrap_or(cfg.rms_norm_eps);
        cfg.max_position_embeddings =
            get_usize(v, &["max_position_embeddings"]).unwrap_or(cfg.max_position_embeddings);
        cfg.tie_word_embeddings =
            get_bool(v, &["tied_embeddings", "tie_word_embeddings"]).unwrap_or(false);
        cfg.rope_theta = get_f32(v, &["rope_theta"]).unwrap_or(cfg.rope_theta);
        cfg.squared_relu_tanh_clamp_scale = get_f32(v, &["squared_relu_tanh_clamp_scale"])
            .unwrap_or(cfg.squared_relu_tanh_clamp_scale);
        cfg.unemb_logits_in_fp32 = get_bool(v, &["unemb_logits_in_fp32"]).unwrap_or(true);

        if let Some(nope) = v.get("nope") {
            cfg.use_nope = match nope {
                Value::String(s) => s.eq_ignore_ascii_case("nope") || s.eq_ignore_ascii_case("true"),
                Value::Bool(b) => *b,
                _ => false,
            };
        }

        if let Some(pat) = v.get("hybrid_layer_pattern").and_then(|x| x.as_str()) {
            cfg.hybrid_layer_pattern = pat.to_string();
        }
        cfg.blocks = parse_hybrid_pattern(&cfg.hybrid_layer_pattern)?;

        if let Some(gdp) = v.get("gdp").and_then(|x| x.as_object()) {
            cfg.gdp = parse_gdp(gdp, &cfg.gdp);
        }
        if let Some(dsa) = v.get("dsa").and_then(|x| x.as_object()) {
            cfg.dsa = parse_dsa(dsa, &cfg.dsa);
        }
        if let Some(moe) = v.get("moe").and_then(|x| x.as_object()) {
            cfg.moe = parse_moe(moe, &cfg.moe)?;
        }
        if let Some(wr) = v
            .get("residual")
            .and_then(|r| r.get("wide_residual"))
            .and_then(|w| w.as_object())
        {
            if let Some(n) = wr.get("num_residuals").and_then(|x| x.as_u64()) {
                cfg.wide_residual.num_residuals = n as usize;
            }
            if let Some(mf) = wr
                .get("retention")
                .and_then(|r| r.get("max_forget"))
                .and_then(|x| x.as_f64())
            {
                cfg.wide_residual.max_forget = mf as f32;
            }
        }

        cfg.mtp = match v.get("mtp") {
            Some(Value::Null) => None,
            Some(Value::Object(m)) => {
                let n_layers = m.get("n_layers").and_then(|x| x.as_u64()).unwrap_or(1) as usize;
                if n_layers == 0 {
                    None
                } else {
                    let depth = m.get("depth").and_then(|x| x.as_u64()).unwrap_or(3) as usize;
                    let is_moe = m.get("is_moe").and_then(|x| x.as_bool()).unwrap_or(true);
                    let shortcut_moe = m
                        .get("shortcut_moe")
                        .and_then(|x| x.as_bool())
                        .unwrap_or(true);
                    let dsa = m
                        .get("dsa")
                        .and_then(|x| x.as_object())
                        .map(|d| parse_dsa(d, &cfg.dsa))
                        .unwrap_or_else(|| cfg.dsa.clone());
                    Some(MtpConfig {
                        n_layers,
                        depth,
                        is_moe,
                        shortcut_moe,
                        dsa,
                    })
                }
            }
            _ => None,
        };

        if let Some(q) = v.get("quantization").or_else(|| v.get("quantization_config")) {
            cfg.quantization = QuantizationMap::from_json(q)?;
        }

        cfg.validate()?;
        Ok(cfg)
    }

    pub fn validate(&self) -> Result<()> {
        ensure!(self.hidden_size > 0 && self.hidden_size % 64 == 0, "hidden_size must be a positive multiple of 64");
        ensure!(self.vocab_size > 0, "vocab_size must be > 0");
        ensure!(self.num_attention_heads > 0, "num_attention_heads must be > 0");
        ensure!(self.num_key_value_heads > 0, "num_key_value_heads must be > 0");
        ensure!(
            self.num_attention_heads % self.num_key_value_heads == 0,
            "num_attention_heads must be divisible by num_key_value_heads"
        );
        ensure!(self.wide_residual.num_residuals >= 1, "num_residuals must be >= 1");
        ensure!(self.gdp.num_householder >= 1, "gdp.num_householder must be >= 1");
        ensure!(self.gdp.conv_kernel_size >= 1, "gdp.conv_kernel_size must be >= 1");
        ensure!(
            self.moe.num_experts >= self.moe.num_experts_per_tok,
            "moe.num_experts ({}) < num_experts_per_tok ({})",
            self.moe.num_experts,
            self.moe.num_experts_per_tok
        );
        ensure!(
            self.moe.expert_latent_dim % 32 == 0 && self.moe.expert_hidden_dim % 32 == 0,
            "LatentMoE dims must be multiples of 32 for MXFP4"
        );
        Ok(())
    }

    pub fn num_blocks(&self) -> usize {
        self.blocks.len()
    }

    pub fn num_gdp_layers(&self) -> usize {
        self.blocks.iter().filter(|b| b.is_linear()).count()
    }

    pub fn num_dsa_layers(&self) -> usize {
        self.blocks.iter().filter(|b| b.is_dsa()).count()
    }

    pub fn num_moe_layers(&self) -> usize {
        self.blocks.iter().filter(|b| b.has_moe()).count()
    }

    pub fn num_dense_layers(&self) -> usize {
        self.blocks.iter().filter(|b| b.has_dense()).count()
    }

    /// Map block index -> compact GDP index (`0..num_gdp_layers`), or `None` for DSA layers.
    pub fn gdp_slot_index(&self, block_idx: usize) -> Option<usize> {
        if !self.blocks.get(block_idx)?.is_linear() {
            return None;
        }
        Some(
            self.blocks[..block_idx]
                .iter()
                .filter(|b| b.is_linear())
                .count(),
        )
    }

    /// Map block index -> compact DSA index (`0..num_dsa_layers`), or `None` for GDP layers.
    pub fn dsa_slot_index(&self, block_idx: usize) -> Option<usize> {
        if !self.blocks.get(block_idx)?.is_dsa() {
            return None;
        }
        Some(
            self.blocks[..block_idx]
                .iter()
                .filter(|b| b.is_dsa())
                .count(),
        )
    }

    /// Total DSA attention layers including MTP (if enabled).
    pub fn total_dsa_layers_with_mtp(&self) -> usize {
        self.num_dsa_layers() + usize::from(self.mtp.is_some())
    }

    pub fn has_mtp(&self) -> bool {
        self.mtp.is_some()
    }

    pub fn max_mtp_depth(&self) -> usize {
        self.mtp.as_ref().map_or(0, |m| m.depth)
    }

    /// Summarize architecture string for `/health` and CLI inspect output.
    pub fn architecture_summary(&self) -> String {
        let trunk_bits = self
            .quantization
            .default_trunk
            .map(|q| format!("Q{}_G{}", q.bits, q.group_size))
            .unwrap_or_else(|| "BF16".to_string());
        format!(
            "NemoChonk ({} blocks: {} GDP-H{} + {} DSA-MQA, {} LatentMoE E={}/k={} MXFP4 + {} Dense, {} streams, trunk={}, mtp={})",
            self.num_blocks(),
            self.num_gdp_layers(),
            self.gdp.num_householder,
            self.num_dsa_layers(),
            self.num_moe_layers(),
            self.moe.num_experts,
            self.moe.num_experts_per_tok,
            self.num_dense_layers(),
            self.wide_residual.num_residuals,
            trunk_bits,
            self.max_mtp_depth(),
        )
    }
}

fn parse_gdp(m: &serde_json::Map<String, Value>, base: &GdpConfig) -> GdpConfig {
    let decay_lower_bound = m
        .get("decay")
        .and_then(|d| d.get("lower_bound"))
        .and_then(|x| x.as_f64())
        .map(|x| x as f32);
    GdpConfig {
        n_qk_heads: m
            .get("n_qk_heads")
            .and_then(|x| x.as_u64())
            .map(|x| x as usize)
            .unwrap_or(base.n_qk_heads),
        n_v_heads: m
            .get("n_v_heads")
            .and_then(|x| x.as_u64())
            .map(|x| x as usize)
            .unwrap_or(base.n_v_heads),
        qk_head_dim: m
            .get("qk_head_dim")
            .and_then(|x| x.as_u64())
            .map(|x| x as usize)
            .unwrap_or(base.qk_head_dim),
        v_head_dim: m
            .get("v_head_dim")
            .and_then(|x| x.as_u64())
            .map(|x| x as usize)
            .unwrap_or(base.v_head_dim),
        conv_kernel_size: m
            .get("conv_kernel_size")
            .and_then(|x| x.as_u64())
            .map(|x| x as usize)
            .unwrap_or(base.conv_kernel_size),
        num_householder: m
            .get("num_householder")
            .and_then(|x| x.as_u64())
            .map(|x| x as usize)
            .unwrap_or(base.num_householder),
        decay_lower_bound,
    }
}

fn parse_dsa(m: &serde_json::Map<String, Value>, base: &DsaConfig) -> DsaConfig {
    DsaConfig {
        topk: m
            .get("topk")
            .and_then(|x| x.as_u64())
            .map(|x| x as usize)
            .unwrap_or(base.topk),
        n_heads: m
            .get("n_heads")
            .and_then(|x| x.as_u64())
            .map(|x| x as usize)
            .unwrap_or(base.n_heads),
        head_dim: m
            .get("head_dim")
            .and_then(|x| x.as_u64())
            .map(|x| x as usize)
            .unwrap_or(base.head_dim),
        rope_head_dim: m
            .get("rope_head_dim")
            .and_then(|x| x.as_u64())
            .map(|x| x as usize)
            .unwrap_or(base.rope_head_dim),
        norm_eps: m
            .get("norm_eps")
            .and_then(|x| x.as_f64())
            .map(|x| x as f32)
            .unwrap_or(base.norm_eps),
    }
}

fn parse_moe(m: &serde_json::Map<String, Value>, base: &MoeConfig) -> Result<MoeConfig> {
    let renorm_strategy = match m
        .get("renorm_strategy")
        .and_then(|x| x.as_str())
        .unwrap_or("NORMALIZED_SIGMOID")
    {
        "NORMALIZED_SIGMOID" => RenormStrategy::NormalizedSigmoid,
        "SIGMOID" => RenormStrategy::Sigmoid,
        other => return Err(anyhow!("unsupported moe.renorm_strategy: {other:?}")),
    };
    let router_bias_space = match m
        .get("router_bias_space")
        .and_then(|x| x.as_str())
        .unwrap_or("score")
    {
        "logit" | "logits" => RouterBiasSpace::Logit,
        "score" | "scores" | "prob" | "probs" => RouterBiasSpace::Score,
        other => return Err(anyhow!("unsupported moe.router_bias_space: {other:?}")),
    };
    Ok(MoeConfig {
        num_experts: m
            .get("num_experts")
            .and_then(|x| x.as_u64())
            .map(|x| x as usize)
            .unwrap_or(base.num_experts),
        num_experts_per_tok: m
            .get("num_experts_per_tok")
            .and_then(|x| x.as_u64())
            .map(|x| x as usize)
            .unwrap_or(base.num_experts_per_tok),
        routed_scale: m
            .get("routed_scale")
            .and_then(|x| x.as_f64())
            .map(|x| x as f32)
            .unwrap_or(base.routed_scale),
        expert_hidden_dim: m
            .get("expert_hidden_dim")
            .and_then(|x| x.as_u64())
            .map(|x| x as usize)
            .unwrap_or(base.expert_hidden_dim),
        expert_latent_dim: m
            .get("expert_latent_dim")
            .and_then(|x| x.as_u64())
            .map(|x| x as usize)
            .unwrap_or(base.expert_latent_dim),
        num_shared_experts: m
            .get("num_shared_experts")
            .and_then(|x| x.as_u64())
            .map(|x| x as usize)
            .unwrap_or(base.num_shared_experts),
        renorm_strategy,
        router_bias_space,
        use_load_balancing_bias: m
            .get("use_load_balancing_bias")
            .and_then(|x| x.as_bool())
            .unwrap_or(base.use_load_balancing_bias),
        shortcut_moe_pos1: m
            .get("shortcut_moe_pos1")
            .and_then(|x| x.as_bool())
            .unwrap_or(base.shortcut_moe_pos1),
    })
}

fn get_usize(v: &Value, keys: &[&str]) -> Option<usize> {
    keys.iter()
        .find_map(|k| v.get(*k).and_then(|x| x.as_u64()).map(|n| n as usize))
}

fn get_f32(v: &Value, keys: &[&str]) -> Option<f32> {
    keys.iter()
        .find_map(|k| v.get(*k).and_then(|x| x.as_f64()).map(|n| n as f32))
}

fn get_bool(v: &Value, keys: &[&str]) -> Option<bool> {
    keys.iter().find_map(|k| v.get(*k).and_then(|x| x.as_bool()))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn default_nano_hybrid_pattern_counts_exact() {
        let cfg = NemoChonkConfig::default();
        assert_eq!(cfg.num_blocks(), 40);
        assert_eq!(cfg.num_gdp_layers(), 32);
        assert_eq!(cfg.num_dsa_layers(), 8);
        assert_eq!(cfg.num_moe_layers(), 28);
        assert_eq!(cfg.num_dense_layers(), 4);
        assert_eq!(cfg.total_dsa_layers_with_mtp(), 9);
        assert_eq!(cfg.gdp_slot_index(0), Some(0));
        assert_eq!(cfg.dsa_slot_index(3), Some(0));
        assert_eq!(cfg.gdp_slot_index(3), None);
    }

    #[test]
    fn reap_dynamic_experts_and_mixed_quantization_parse() {
        let raw = r#"{
            "model_type": "nemochonk",
            "dim": 3072,
            "n_layers": 72,
            "head_dim": 256,
            "hidden_dim": 12288,
            "n_heads": 16,
            "n_kv_heads": 1,
            "nope": "nope",
            "moe": {
                "num_experts": 384,
                "num_experts_per_tok": 10,
                "routed_scale": 3.16,
                "expert_hidden_dim": 4096,
                "expert_latent_dim": 768,
                "renorm_strategy": "NORMALIZED_SIGMOID",
                "router_bias_space": "logit"
            },
            "quantization": {
                "group_size": 64,
                "bits": 4,
                "mode": "affine",
                "lm_head": { "group_size": 64, "bits": 6, "mode": "affine" },
                "model.layers.3.mlp.switch_mlp.w1": { "group_size": 32, "bits": 4, "mode": "mxfp4" }
            }
        }"#;
        let cfg = NemoChonkConfig::from_json_str(raw).unwrap();
        assert_eq!(cfg.moe.num_experts, 384);
        assert_eq!(cfg.moe.router_bias_space, RouterBiasSpace::Logit);
        assert!(cfg.use_nope);
        assert_eq!(
            cfg.quantization.for_prefix("model.layers.0.linear_attn.q_proj"),
            Some(QuantSpec { group_size: 64, bits: 4, mode: QuantMode::Affine })
        );
        assert_eq!(
            cfg.quantization.for_prefix("lm_head"),
            Some(QuantSpec { group_size: 64, bits: 6, mode: QuantMode::Affine })
        );
        assert_eq!(
            cfg.quantization.for_prefix("model.layers.3.mlp.switch_mlp.w1"),
            Some(QuantSpec { group_size: 32, bits: 4, mode: QuantMode::MxFp4 })
        );
    }
}
