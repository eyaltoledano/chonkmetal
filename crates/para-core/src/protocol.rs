//! Shared OpenAI + Paracode wire protocol types, repair constraint validation,
//! and request/metrics schemas.

use std::collections::HashSet;
use std::time::{SystemTime, UNIX_EPOCH};

use axum::http::StatusCode;
use serde::{Deserialize, Serialize};
use serde_json::Value;
use tokio::sync::mpsc as tokio_mpsc;

pub const MAX_DRAFT_HINTS: usize = 8;
pub const MAX_DRAFT_HINTS_BYTES: usize = 24 * 1024;

pub fn unix_ts() -> u64 {
    SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map(|d| d.as_secs())
        .unwrap_or(0)
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ReasoningEffort {
    Off,
    Low,
    High,
    XHigh,
}

impl ReasoningEffort {
    pub fn parse(s: &str) -> Option<Self> {
        match s.trim().to_ascii_lowercase().as_str() {
            "off" | "none" | "false" | "0" => Some(Self::Off),
            "low" | "minimal" => Some(Self::Low),
            "medium" | "med" | "high" | "true" | "1" => Some(Self::High),
            "xhigh" | "max" => Some(Self::XHigh),
            _ => None,
        }
    }

    pub fn as_str(self) -> &'static str {
        match self {
            Self::Off => "off",
            Self::Low => "low",
            Self::High => "high",
            Self::XHigh => "xhigh",
        }
    }

    pub fn is_thinking_on(self) -> bool {
        !matches!(self, Self::Off)
    }

    pub fn instruction(self) -> &'static str {
        match self {
            Self::Off => "Reasoning effort is set to off.",
            Self::Low => "Reasoning effort is set to low.",
            Self::High => "Reasoning effort is set to high.",
            Self::XHigh => "Reasoning effort is set to xhigh.",
        }
    }
}

/// Resolves effective `ReasoningEffort` from client request fields and server default.
/// Client-supplied `reasoning_effort` or `enable_thinking` always wins over server default.
pub fn resolve_reasoning_effort(
    req_effort: Option<&str>,
    req_enable_thinking: Option<bool>,
    server_default: ReasoningEffort,
) -> ReasoningEffort {
    if let Some(s) = req_effort {
        if let Some(e) = ReasoningEffort::parse(s) {
            return e;
        }
    }
    match req_enable_thinking {
        Some(false) => ReasoningEffort::Off,
        Some(true) => {
            if server_default.is_thinking_on() {
                server_default
            } else {
                ReasoningEffort::Low
            }
        }
        None => server_default,
    }
}

#[derive(Debug, Clone, Deserialize, Serialize)]
pub struct RawChatMessage {
    pub role: String,
    #[serde(default)]
    pub content: Option<Value>,
    #[serde(default)]
    pub reasoning_content: Option<Value>,
    #[serde(default)]
    pub reasoning: Option<Value>,
    #[serde(default)]
    pub tool_calls: Option<Vec<Value>>,
    #[serde(default)]
    pub tool_call_id: Option<String>,
    #[serde(default)]
    pub id: Option<String>,
    #[serde(default)]
    pub name: Option<String>,
}

#[derive(Debug, Clone, Deserialize)]
#[serde(untagged)]
pub enum StopParam {
    One(String),
    Many(Vec<String>),
}

impl StopParam {
    pub fn into_vec(self) -> Vec<String> {
        match self {
            Self::One(s) => vec![s],
            Self::Many(v) => v,
        }
    }
}

#[derive(Debug, Clone, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct RepairFile {
    pub path: String,
    pub anchors: Vec<String>,
    pub searches: Vec<String>,
    pub allow_file: bool,
}

#[derive(Debug, Clone, Deserialize)]
#[serde(try_from = "Vec<RepairFile>")]
pub struct RepairConstraints(pub Vec<RepairFile>);

impl RepairConstraints {
    pub fn files(&self) -> &[RepairFile] {
        &self.0
    }

    pub fn into_files(self) -> Vec<RepairFile> {
        self.0
    }
}

pub fn repair_line_number(label: &str) -> Option<u32> {
    let (line, hash) = label.split_once(':')?;
    if hash.len() != 3
        || !hash
            .bytes()
            .all(|b| b.is_ascii_hexdigit() && !b.is_ascii_uppercase())
        || !line.bytes().all(|b| b.is_ascii_digit())
        || line.starts_with('0')
    {
        return None;
    }
    line.parse().ok()
}

impl TryFrom<Vec<RepairFile>> for RepairConstraints {
    type Error = &'static str;

    fn try_from(files: Vec<RepairFile>) -> Result<Self, Self::Error> {
        let mut paths = HashSet::new();
        let mut count = 0;
        for f in &files {
            if f.path.trim().is_empty()
                || f.path.starts_with('/')
                || f.path.split('/').any(|s| s == "..")
                || f.path.contains(['\n', '\r', '>', '\0'])
                || !paths.insert(&f.path)
            {
                return Err("Invalid or duplicate repair path");
            }
            if !f.allow_file && f.anchors.is_empty() && f.searches.is_empty() {
                return Err("A repair file needs at least one edit choice");
            }
            let mut previous = 0;
            for label in &f.anchors {
                let n = repair_line_number(label).ok_or("Invalid repair anchor")?;
                if n <= previous {
                    return Err("Repair anchors must be in increasing line order");
                }
                previous = n;
            }
            if f.searches.iter().any(|s| {
                s.trim().is_empty()
                    || s.contains(['\n', '\r'])
                    || s.trim_start().starts_with("<<<")
                    || s.len() > 2048
            }) {
                return Err("Invalid repair search line");
            }
            count += 1 + f.anchors.len() + f.searches.len();
        }
        if files.is_empty() || count > 32768 {
            return Err("Invalid number of repair choices");
        }
        Ok(Self(files))
    }
}

#[derive(Debug, Clone, Deserialize)]
pub struct ChatCompletionRequest {
    #[serde(default)]
    pub response_format: Option<Value>,
    #[serde(default)]
    pub repair_constraints: Option<RepairConstraints>,
    #[serde(default)]
    pub cache_history: bool,
    #[serde(default)]
    pub model: Option<String>,
    pub messages: Vec<RawChatMessage>,
    #[serde(default)]
    pub max_tokens: Option<usize>,
    #[serde(default)]
    pub max_thinking_tokens: Option<usize>,
    #[serde(default)]
    pub max_completion_tokens: Option<usize>,
    #[serde(default)]
    pub temperature: Option<f32>,
    #[serde(default)]
    pub top_p: Option<f32>,
    #[serde(default)]
    pub top_k: Option<usize>,
    #[serde(default)]
    pub min_p: Option<f32>,
    #[serde(default)]
    pub presence_penalty: Option<f32>,
    #[serde(default)]
    pub frequency_penalty: Option<f32>,
    #[serde(default)]
    pub repetition_penalty: Option<f32>,
    #[serde(default)]
    pub stream: Option<bool>,
    #[serde(default)]
    pub stop: Option<StopParam>,
    #[serde(default)]
    pub tools: Option<Vec<Value>>,
    #[serde(default)]
    pub tool_choice: Option<Value>,
    /// Render an unchanged history prefix for a final answer without installing callable tools.
    #[serde(default)]
    pub prefix_tools: Option<Vec<Value>>,
    #[serde(default)]
    pub reasoning_effort: Option<String>,
    #[serde(default)]
    pub adapter: Option<String>,
    #[serde(default)]
    pub drafter_adapter: Option<String>,
    #[serde(default)]
    pub think_lora_scale: Option<f32>,
    #[serde(default)]
    pub answer_lora_scale: Option<f32>,
    #[serde(default)]
    pub think_ramp_start: Option<u32>,
    #[serde(default)]
    pub think_ramp_tokens: Option<u32>,
    #[serde(default)]
    pub draft_hints: Option<Vec<String>>,
    /// OpenAI Predicted Outputs (`{"type":"content","content":"..."}`) for BurstEdit suffix seeding.
    #[serde(default)]
    pub prediction: Option<Value>,
    #[serde(default)]
    pub chat_template_kwargs: Option<Value>,
    /// Optional per-request DFlash2 replay recording override (`false` opts out even when global recording is enabled).
    #[serde(default)]
    pub record_dflash: Option<bool>,
    /// Include the pooled final prompt hidden state in the completion metadata.
    #[serde(default)]
    pub return_state_vec: bool,
}

#[derive(Debug, Clone, Deserialize)]
pub struct ForkLaneSpec {
    #[serde(default)]
    pub repair_constraints: Option<RepairConstraints>,
    #[serde(default)]
    pub id: Option<String>,
    #[serde(default)]
    pub suffix_messages: Vec<RawChatMessage>,
    /// Shorthand single user prompt appended after `prefix_messages` when `suffix_messages` is empty.
    #[serde(default)]
    pub prompt: Option<String>,
    #[serde(default)]
    pub max_tokens: Option<usize>,
    #[serde(default)]
    pub max_thinking_tokens: Option<usize>,
    #[serde(default)]
    pub temperature: Option<f32>,
    #[serde(default)]
    pub top_p: Option<f32>,
    #[serde(default)]
    pub top_k: Option<usize>,
    #[serde(default)]
    pub min_p: Option<f32>,
    #[serde(default)]
    pub presence_penalty: Option<f32>,
    #[serde(default)]
    pub frequency_penalty: Option<f32>,
    #[serde(default)]
    pub repetition_penalty: Option<f32>,
    #[serde(default)]
    pub loop_passes: Option<usize>,
    /// Per-lane specialist adapter name (`None` = base).
    #[serde(default)]
    pub adapter: Option<String>,
    #[serde(default)]
    pub drafter_adapter: Option<String>,
    #[serde(default)]
    pub think_lora_scale: Option<f32>,
    #[serde(default)]
    pub answer_lora_scale: Option<f32>,
    #[serde(default)]
    pub think_ramp_start: Option<u32>,
    #[serde(default)]
    pub think_ramp_tokens: Option<u32>,
    #[serde(default)]
    pub draft_hints: Option<Vec<String>>,
    #[serde(default)]
    pub tools: Option<Vec<Value>>,
    #[serde(default)]
    pub reasoning_effort: Option<String>,
    #[serde(default)]
    pub stop: Option<StopParam>,
}

#[derive(Debug, Clone, Deserialize)]
pub struct ForkBatchRequest {
    #[serde(default)]
    pub model: Option<String>,
    #[serde(default)]
    pub prefix_messages: Vec<RawChatMessage>,
    #[serde(default)]
    pub tools: Option<Vec<Value>>,
    #[serde(default)]
    pub lanes: Vec<ForkLaneSpec>,
    #[serde(default)]
    pub reasoning_effort: Option<String>,
    #[serde(default)]
    pub drafter_adapter: Option<String>,
    #[serde(default)]
    pub think_lora_scale: Option<f32>,
    #[serde(default)]
    pub answer_lora_scale: Option<f32>,
    #[serde(default)]
    pub think_ramp_start: Option<u32>,
    #[serde(default)]
    pub think_ramp_tokens: Option<u32>,
    #[serde(default)]
    pub draft_hints: Option<Vec<String>>,
    #[serde(default)]
    pub max_tokens: Option<usize>,
    #[serde(default)]
    pub max_thinking_tokens: Option<usize>,
    #[serde(default)]
    pub temperature: Option<f32>,
    #[serde(default)]
    pub top_p: Option<f32>,
    #[serde(default)]
    pub top_k: Option<usize>,
    #[serde(default)]
    pub presence_penalty: Option<f32>,
    #[serde(default)]
    pub repetition_penalty: Option<f32>,
    #[serde(default)]
    pub stream: Option<bool>,
    /// Optional per-request DFlash2 replay recording override (`false` opts out for every lane in this batch).
    #[serde(default)]
    pub record_dflash: Option<bool>,
    /// Include each lane's own final prompt state after its suffix.
    #[serde(default)]
    pub return_state_vec: bool,
}

impl ForkBatchRequest {
    pub fn effort(&self, lane: &ForkLaneSpec) -> ReasoningEffort {
        let default = resolve_reasoning_effort(self.reasoning_effort.as_deref(), None, ReasoningEffort::Off);
        resolve_reasoning_effort(lane.reasoning_effort.as_deref(), None, default)
    }

    /// Prime the largest lane group sharing identical effective reasoning effort and tool schemas.
    pub fn shared_prefix(&self) -> Option<(ReasoningEffort, Option<&[Value]>)> {
        if self.prefix_messages.is_empty() || self.lanes.len() < 2 {
            return None;
        }
        let mut groups = Vec::new();
        for lane in &self.lanes {
            let tools = lane.tools.as_deref().or(self.tools.as_deref()).filter(|t| !t.is_empty());
            let key = (self.effort(lane), tools);
            if let Some((_, count)) = groups.iter_mut().find(|(k, _)| *k == key) {
                *count += 1;
            } else {
                groups.push((key, 1));
            }
        }
        groups
            .into_iter()
            .max_by_key(|(_, count)| *count)
            .filter(|(_, count)| *count > 1)
            .map(|(key, _)| key)
    }
}

pub fn normalize_draft_hints(shared: Option<&[String]>, local: Option<&[String]>) -> Vec<String> {
    let mut out = Vec::new();
    let mut bytes = 0usize;
    for src in [shared, local].into_iter().flatten() {
        for raw in src {
            let trimmed = raw.trim();
            if trimmed.len() < 16 || out.len() >= MAX_DRAFT_HINTS {
                continue;
            }
            let remaining = MAX_DRAFT_HINTS_BYTES.saturating_sub(bytes);
            if remaining < 16 {
                return out;
            }
            let clipped = if trimmed.len() <= remaining {
                trimmed
            } else {
                let mut end = remaining;
                while end > 0 && !trimmed.is_char_boundary(end) {
                    end -= 1;
                }
                &trimmed[..end]
            };
            if clipped.len() >= 16 {
                bytes += clipped.len();
                out.push(clipped.to_string());
            }
        }
    }
    out
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct AdapterSummary {
    pub sha256: String,
    pub id: usize,
    pub name: String,
    pub path: String,
    pub rank: usize,
    pub scale: f32,
    pub active_modules: usize,
    pub size_mb: f64,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub description: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub eval_score: Option<f64>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub generation: Option<u32>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub gain_pp: Option<f64>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub gate_size: Option<usize>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub gate_metric: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub think_lora_scale: Option<f32>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub answer_lora_scale: Option<f32>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub think_ramp_start: Option<u32>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub think_ramp_tokens: Option<u32>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub objective: Option<String>,
}

#[derive(Clone, Debug, Serialize, Deserialize, PartialEq)]
pub struct DrafterAdapterInfo {
    pub path: String,
    pub name: String,
    pub rank: usize,
    pub scale: f32,
    pub tensors_applied: usize,
    pub kv_modified: bool,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub base_al: Option<f64>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub adapted_al: Option<f64>,
}

#[derive(Default, Clone, Copy, Debug, PartialEq, Serialize, Deserialize)]
pub struct DraftSourceMetrics {
    pub rounds: u64,
    pub proposed: u64,
    pub accepted: u64,
    pub mean_accept: f64,
}

impl DraftSourceMetrics {
    pub fn from_counts(rounds: u64, proposed: u64, accepted: u64) -> Self {
        let mean_accept = if rounds > 0 {
            ((accepted as f64 / rounds as f64) * 100.0).round() / 100.0
        } else {
            0.0
        };
        Self { rounds, proposed, accepted, mean_accept }
    }
}

#[derive(Default, Clone, Copy, Debug, PartialEq, Serialize, Deserialize)]
pub struct SpeculativeBreakdown {
    pub neural: DraftSourceMetrics,
    pub suffix: DraftSourceMetrics,
    pub hybrid: DraftSourceMetrics,
}

#[derive(Default, Clone, Debug, Serialize, Deserialize)]
pub struct ToolTraceEntry {
    pub ts_ms: u64,
    pub slot: usize,
    pub tool: String,
    pub repaired: bool,
    pub grammar_fixed: bool,
    pub loop_passes: usize,
    pub auto_escalated: bool,
    pub apc_pct: f64,
    pub tps: f64,
}

#[derive(Default, Clone, Debug, Serialize, Deserialize)]
pub struct WarmSlotSummary {
    pub slot: usize,
    pub tokens: usize,
    pub active: bool,
    pub checkpoints: usize,
}

#[derive(Default, Clone, Debug, Serialize, Deserialize)]
pub struct L2CapsuleSummary {
    pub name: String,
    pub tokens: usize,
    pub size_mb: f64,
}

#[derive(Default, Clone, Debug, Serialize, Deserialize)]
pub struct LiveSlotMetric {
    pub slot: usize,
    pub phase: String,
    pub prompt_tokens: usize,
    pub cached_tokens: usize,
    pub prefill_done: usize,
    pub prefill_tps: f64,
    pub gen_tokens: usize,
    pub tps: f64,
    pub mean_accept: f64,
    pub loop_passes: usize,
    pub auto_escalated: bool,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub adapter: Option<String>,
}

#[derive(Default, Clone, Debug, Serialize, Deserialize)]
pub struct LiveSchedulerMetrics {
    pub active_decoding: usize,
    pub active_prefilling: usize,
    pub queued: usize,
    pub batch_width: usize,
    pub agg_decode_tps: f64,
    pub warm_slots: usize,
    pub max_slots: usize,
    pub l2_files: usize,
    pub slots: Vec<LiveSlotMetric>,
}

#[derive(Default, Clone, Debug, Serialize, Deserialize)]
pub struct LastMetrics {
    pub tps: f64,
    pub prompt_tps: f64,
    pub mean_accept: f64,
    pub context_tokens: usize,
    pub cached_tokens: usize,
    pub prefill_ms: f64,
    pub decode_ms: f64,
    pub speculative: SpeculativeBreakdown,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub enum StreamEvent {
    ReasoningDelta(String, usize),
    Delta(String, usize),
    ToolCallDelta(Value),
    ToolProgress,
    Done {
        finish_reason: String,
        full_text: String,
        reasoning_text: String,
        tool_calls: Option<Vec<Value>>,
        prompt_tokens: usize,
        cached_tokens: usize,
        completion_tokens: usize,
        reasoning_tokens: usize,
        prefill_ms: f64,
        decode_ms: f64,
        mean_accept: f64,
        #[serde(skip_serializing_if = "Option::is_none")]
        state_vec: Option<Vec<f32>>,
    },
    Error(String),
}

pub struct LaneHandle {
    pub idx: usize,
    pub id: String,
    pub loop_passes: usize,
    pub adapter: Option<String>,
    pub max_tokens: usize,
    pub rx: tokio_mpsc::UnboundedReceiver<StreamEvent>,
}

#[derive(Debug, Clone)]
pub struct BackendError {
    pub status: StatusCode,
    pub message: String,
    pub error_type: Option<String>,
    pub n_ctx: Option<usize>,
    pub n_prompt_tokens: Option<usize>,
}

impl BackendError {
    pub fn new(status: StatusCode, message: impl Into<String>) -> Self {
        Self {
            status,
            message: message.into(),
            error_type: None,
            n_ctx: None,
            n_prompt_tokens: None,
        }
    }

    pub fn bad_request(message: impl Into<String>) -> Self {
        Self::new(StatusCode::BAD_REQUEST, message)
    }

    pub fn exceed_context_size(
        n_ctx: usize,
        n_prompt_tokens: usize,
        message: impl Into<String>,
    ) -> Self {
        Self {
            status: StatusCode::BAD_REQUEST,
            message: message.into(),
            error_type: Some("exceed_context_size_error".to_string()),
            n_ctx: Some(n_ctx),
            n_prompt_tokens: Some(n_prompt_tokens),
        }
    }

    pub fn unavailable(message: impl Into<String>) -> Self {
        Self::new(StatusCode::SERVICE_UNAVAILABLE, message)
    }

    pub fn internal(message: impl Into<String>) -> Self {
        Self::new(StatusCode::INTERNAL_SERVER_ERROR, message)
    }
}

#[derive(Debug, Deserialize)]
pub struct RoutingPayload {
    pub mode: String,
}

#[derive(Debug, Deserialize)]
pub struct LoopPayload {
    #[serde(default)]
    pub passes: Option<usize>,
    #[serde(default)]
    pub auto: Option<bool>,
    #[serde(default)]
    pub mode: Option<String>,
}

#[derive(Debug, Deserialize)]
pub struct EffortPayload {
    pub effort: String,
}

#[derive(Debug, Deserialize)]
pub struct ThinkLoraScalePayload {
    pub scale: f32,
}

#[derive(Debug, Deserialize)]
pub struct DFlashRecordPayload {
    pub enabled: bool,
    #[serde(default)]
    pub repo: Option<String>,
}

#[derive(Debug, Deserialize)]
pub struct SlotLoopPayload {
    pub slot: usize,
    pub passes: usize,
}

#[derive(Debug, Deserialize)]
pub struct VisionPayload {
    pub enabled: bool,
}

#[derive(Debug, Deserialize, Default)]
pub struct DrafterReloadPayload {
    #[serde(default)]
    pub path: Option<String>,
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;

    #[test]
    fn repair_constraints_validate_and_preserve_prefix_sharing() {
        let mask = json!([{"path":"a.ts","anchors":["1:abc"],"searches":[],"allow_file":false}]);
        let batch: ForkBatchRequest = serde_json::from_value(json!({
            "prefix_messages":[{"role":"user","content":"fix"}],
            "lanes":[{"repair_constraints": mask}, {"prompt":"write tests"}]
        }))
        .unwrap();
        assert!(batch.lanes[0].repair_constraints.is_some());
        assert!(batch.lanes[1].repair_constraints.is_none());
        assert!(batch.shared_prefix().is_some());
        let chat: ChatCompletionRequest = serde_json::from_value(json!({
            "messages":[{"role":"user","content":"fix"}],"repair_constraints":mask
        }))
        .unwrap();
        assert!(chat.repair_constraints.is_some());
    }

    #[test]
    fn fork_prime_picks_majority_effective_lane_settings() {
        let mut request: ForkBatchRequest = serde_json::from_value(json!({
            "prefix_messages": [{"role":"user","content":"shared"}],
            "reasoning_effort":"off",
            "tools":[{"name":"default"}],
            "lanes":[{}, {"reasoning_effort":"low","tools":[]},
                         {"reasoning_effort":"minimal","tools":[]}]
        }))
        .unwrap();
        assert_eq!(request.shared_prefix(), Some((ReasoningEffort::Low, None)));
        request.lanes[2].tools = None;
        assert!(request.shared_prefix().is_none());
        request.lanes[1].tools = request.tools.clone();
        assert_eq!(
            request.shared_prefix(),
            Some((ReasoningEffort::Low, request.tools.as_deref()))
        );
    }

    #[test]
    fn draft_hints_normalize_and_respect_bounds() {
        let norm = normalize_draft_hints(
            Some(&["const sharedHintLine = 1234567890;".to_string(), "tiny".to_string()]),
            Some(&["const laneHintLine = 9876543210;".to_string()]),
        );
        assert_eq!(norm.len(), 2);
        assert!(norm[0].starts_with("const sharedHintLine"));
        assert!(norm[1].starts_with("const laneHintLine"));
    }
}
