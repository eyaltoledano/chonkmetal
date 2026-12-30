//! Mistral v15 chat protocol, turn sanitization, `[THINK]`/`[/THINK]` reasoning budget
//! enforcement, and `[TOOL_CALLS]` parser for NemoChonk-Nano-95B-A7B.

use para_core::{RawChatMessage, ReasoningEffort};
use serde_json::{json, Value};

use crate::tekken::{IncrementalDecoder, TekkenTokenizer};
use crate::think_close::{
    CloseReason, Gram, RepeatDetector, ThinkEvent, ThinkPhase, REPEAT_MIN_CHARS,
};

/// Sanitized conversation message matching Mistral v15 strict alternation rules.
#[derive(Debug, Clone, PartialEq)]
pub struct SanitizedMessage {
    pub role: String,
    pub content: String,
    pub tool_calls: Vec<Value>,
    pub tool_call_id: Option<String>,
    pub name: Option<String>,
}

/// Extract plain text from an OpenAI `content` field (string or multimodal content array).
pub fn extract_text_content(val: Option<&Value>) -> String {
    match val {
        None | Some(Value::Null) => String::new(),
        Some(Value::String(s)) => s.clone(),
        Some(Value::Array(parts)) => {
            let mut out = String::new();
            for p in parts {
                if let Some(t) = p.get("text").and_then(|x| x.as_str()) {
                    out.push_str(t);
                } else if let Some(s) = p.as_str() {
                    out.push_str(s);
                }
            }
            out
        }
        Some(other) => other.to_string(),
    }
}

/// Match mistral-common's text normalization. IDs order parallel results, but
/// never appear on the v15 wire. Scope the lookup to the preceding call group.
pub fn sanitize_mistral_turns(messages: &[RawChatMessage]) -> Vec<SanitizedMessage> {
    let mut out: Vec<SanitizedMessage> = Vec::with_capacity(messages.len());
    for msg in messages {
        let content = extract_text_content(msg.content.as_ref());
        let mut tool_calls = msg.tool_calls.clone().unwrap_or_default();
        if let Some(prev) = out.last_mut() {
            if prev.role == msg.role && matches!(msg.role.as_str(), "user" | "assistant") {
                if !prev.content.is_empty() && !content.is_empty() {
                    prev.content.push_str("\n\n");
                }
                prev.content.push_str(&content);
                prev.tool_calls.append(&mut tool_calls);
                continue;
            }
        }
        out.push(SanitizedMessage {
            role: msg.role.clone(),
            content,
            tool_calls,
            tool_call_id: msg.tool_call_id.clone().or_else(|| msg.id.clone()),
            name: msg.name.clone(),
        });
    }

    let mut i = 0;
    while i < out.len() {
        if out[i].role != "tool" {
            i += 1;
            continue;
        }
        let start = i;
        while i < out.len() && out[i].role == "tool" {
            i += 1;
        }
        let (before, results) = out[..i].split_at_mut(start);
        if let Some(turn) = before.last().filter(|m| m.role == "assistant") {
            let order: std::collections::HashMap<_, _> = turn.tool_calls.iter().enumerate()
                .filter_map(|(idx, call)| Some((call.get("id")?.as_str()?, idx)))
                .collect();
            results.sort_by_key(|m| m.tool_call_id.as_deref()
                .and_then(|id| order.get(id).copied()).unwrap_or(usize::MAX));
        }
    }
    out
}

// Python json.dumps(ensure_ascii=False) uses one space after each structural
// comma/colon. Preserve input object order, including nested parameter schemas.
fn prompt_json(value: &Value) -> String {
    match value {
        Value::Array(items) => format!("[{}]", items.iter().map(prompt_json).collect::<Vec<_>>().join(", ")),
        Value::Object(fields) => {
            let entries = fields.iter().map(|(key, val)| {
                format!("{}: {}", serde_json::to_string(key).unwrap(), prompt_json(val))
            }).collect::<Vec<_>>();
            format!("{{{}}}", entries.join(", "))
        }
        Value::Number(n) if n.is_f64() => {
            let s = format!("{:?}", n.as_f64().unwrap());
            if let Some((mantissa, exp)) = s.split_once('e') {
                format!("{mantissa}e{:+03}", exp.parse::<i32>().unwrap())
            } else { s }
        }
        _ => value.to_string(),
    }
}

fn tool_schema(tool: &Value) -> Value {
    let f = tool.get("function").unwrap_or(tool);
    // Tool.model_dump excludes function.strict and fills an omitted description.
    json!({"type":"function", "function":{
        "name": f["name"],
        "description": f["description"].as_str().unwrap_or(""),
        "parameters": f.get("parameters").cloned().unwrap_or_else(|| json!({})),
    }})
}

fn tool_arguments(args: &Value) -> String {
    match args {
        Value::Null => "{}".into(),
        Value::String(s) if s.is_empty() => "{}".into(),
        Value::String(s) => match serde_json::from_str::<Value>(s) {
            Ok(parsed) => prompt_json(&parsed),
            Err(_) => prompt_json(args),
        },
        _ => prompt_json(args),
    }
}

/// Map `para_core::ReasoningEffort` to Mistral v15 native `model_settings.reasoning_effort`.
/// Mistral v15 supports `low`, `high`, `max` (and `None` when effort is `Off`).
pub fn mistral_v15_effort_str(effort: ReasoningEffort) -> Option<&'static str> {
    match effort {
        ReasoningEffort::Off => None,
        ReasoningEffort::Low => Some("low"),
        ReasoningEffort::High => Some("high"),
        ReasoningEffort::XHigh => Some("max"),
    }
}

/// Render sanitized chat messages + tools + reasoning effort directly into Mistral v15 Tekken IDs.
///
/// Prefix-cache friendly: identical `(system, tools, effort, prior turns)` always produces
/// byte-for-byte identical leading token IDs so `fork_batch` lanes share 100% of the prompt prefix.
pub fn render_mistral_v15_prompt(
    tok: &TekkenTokenizer,
    messages: &[RawChatMessage],
    tools: Option<&[Value]>,
    effort: ReasoningEffort,
    add_generation_prompt: bool,
) -> Vec<u32> {
    render_v15_with_format(tok, messages, tools, effort, add_generation_prompt, None)
}

pub(crate) fn render_v15_with_format(
    tok: &TekkenTokenizer,
    messages: &[RawChatMessage],
    tools: Option<&[Value]>,
    effort: ReasoningEffort,
    add_generation_prompt: bool,
    response_format: Option<&Value>,
) -> Vec<u32> {
    let clean = sanitize_mistral_turns(messages);
    let sp = &tok.special;
    let mut ids = vec![sp.bos];
    let mut first_user = true;
    for msg in &clean {
        match msg.role.as_str() {
            "system" => {
                ids.push(sp.system_prompt);
                tok.encode_ordinary_into(&msg.content, &mut ids);
                ids.push(sp.system_prompt_end);
            }
            "assistant" => {
                tok.encode_ordinary_into(&msg.content, &mut ids);
                for call in &msg.tool_calls {
                    let f = call.get("function").unwrap_or(call);
                    ids.push(sp.tool_calls);
                    tok.encode_ordinary_into(f["name"].as_str().unwrap_or("unknown"), &mut ids);
                    ids.push(sp.args);
                    tok.encode_ordinary_into(&tool_arguments(&f["arguments"]), &mut ids);
                }
                ids.push(sp.eos);
            }
            "tool" => {
                ids.push(sp.tool_results);
                tok.encode_ordinary_into(&msg.content, &mut ids);
                ids.push(sp.tool_results_end);
            }
            _ => {
                if first_user {
                    first_user = false;
                    if let Some(tools) = tools.filter(|t| !t.is_empty()) {
                        let defs = Value::Array(tools.iter().map(tool_schema).collect());
                        ids.push(sp.available_tools);
                        tok.encode_ordinary_into(&prompt_json(&defs), &mut ids);
                        ids.push(sp.available_tools_end);
                    }
                    // V15 sorts top-level settings only. Tools precede settings.
                    let mut settings = json!({});
                    if let Some(fmt) = response_format {
                        match fmt["type"].as_str() {
                            Some("json_object") => settings["json_schema"] =
                                json!({"anyOf":[{"type":"object"},{"type":"array"}]}),
                            Some("json_schema") => {
                                if let Some(schema) = fmt.pointer("/json_schema/schema") {
                                    settings["json_schema"] = schema.clone();
                                }
                            }
                            _ => {}
                        }
                    }
                    if let Some(level) = mistral_v15_effort_str(effort) {
                        settings["reasoning_effort"] = json!(level);
                    }
                    if settings != json!({}) {
                        ids.push(sp.model_settings);
                        tok.encode_ordinary_into(&prompt_json(&settings), &mut ids);
                        ids.push(sp.model_settings_end);
                    }
                }
                ids.push(sp.inst);
                tok.encode_ordinary_into(&msg.content, &mut ids);
                ids.push(sp.inst_end);
            }
        }
    }

    if add_generation_prompt && effort == ReasoningEffort::Off {
        // Pre-close an empty `[THINK][/THINK]` block so Nano immediately writes the answer.
        ids.push(sp.think);
        ids.push(sp.think_end);
    }

    ids
}

/// Output emitted by [`ThinkBudgetStream::push_token`].
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum StreamTokenAction {
    /// Emitted reasoning text (inside `[THINK]...[/THINK]`).
    Reasoning(String),
    /// Emitted visible content text (outside `[THINK]`).
    Content(String),
    /// Buffering (tag boundary / incomplete UTF-8 / `[TOOL_CALLS]` capture).
    Buffered,
    /// Reasoning budget exhausted, or reasoning repeating itself, while still inside `[THINK]`:
    /// caller MUST force-inject `tok.special.think_end` (`[/THINK]`) on the next decode step!
    ForceCloseThink,
}

/// Internal structured builder for a single native Mistral v15 `[TOOL_CALLS]` item.
/// Preserves exact special-token boundaries (`[TOOL_CALLS]`, `[CALL_ID]`, `[ARGS]`) so literal
/// occurrences of those strings inside edited source files cannot split or corrupt tool payloads.
#[derive(Debug, Clone)]
struct StructuredToolCall {
    name: String,
    call_id: String,
    args: String,
    stage: ToolCallStage,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum ToolCallStage {
    Name,
    CallId,
    Args,
}

/// Streaming Mistral v15 `[THINK]` / `[/THINK]` + `[TOOL_CALLS]` state machine with
/// hard `reasoning_budget_tokens` / `max_thinking_tokens` enforcement and the opt-in
/// `think_repeat_close` limit. Whichever limit is reached first closes `[THINK]`.
pub struct ThinkBudgetStream {
    think_id: u32,
    think_end_id: u32,
    tool_calls_id: u32,
    args_id: u32,
    call_id_tok: u32,
    phase: ThinkPhase,
    allow_tools: bool,
    in_tool_calls: bool,
    budget: Option<usize>,
    /// Present only while the request opted in and `[THINK]` can still be closed early.
    repeat: Option<RepeatDetector>,
    pub reasoning_tokens: usize,
    pub content_tokens: usize,
    pub reasoning_text: String,
    pub visible_text: String,
    pub raw_tool_text: String,
    structured_calls: Vec<StructuredToolCall>,
    dec: IncrementalDecoder,
}

impl ThinkBudgetStream {
    pub fn new(tok: &TekkenTokenizer, budget: Option<usize>, preclosed_think: bool) -> Self {
        Self::new_with_tools(tok, budget, preclosed_think, true)
    }

    pub fn new_with_tools(
        tok: &TekkenTokenizer,
        budget: Option<usize>,
        preclosed_think: bool,
        allow_tools: bool,
    ) -> Self {
        Self {
            think_id: tok.special.think,
            think_end_id: tok.special.think_end,
            tool_calls_id: tok.special.tool_calls,
            args_id: tok.special.args,
            call_id_tok: tok.special.call_id,
            phase: if preclosed_think { ThinkPhase::Closed } else { ThinkPhase::NotStarted },
            allow_tools,
            in_tool_calls: false,
            budget,
            repeat: None,
            reasoning_tokens: 0,
            content_tokens: 0,
            reasoning_text: String::new(),
            visible_text: String::new(),
            raw_tool_text: String::new(),
            structured_calls: Vec::new(),
            dec: IncrementalDecoder::default(),
        }
    }

    /// Opt in to closing `[THINK]` when the reasoning repeats itself (see [`RepeatDetector`]).
    pub fn with_repeat_close(mut self, enabled: bool) -> Self {
        self.repeat = (enabled && self.phase != ThinkPhase::Closed).then(RepeatDetector::default);
        self
    }

    fn push_structured_text(&mut self, piece: &str) {
        if let Some(cur) = self.structured_calls.last_mut() {
            match cur.stage {
                ToolCallStage::Name => cur.name.push_str(piece),
                ToolCallStage::CallId => cur.call_id.push_str(piece),
                ToolCallStage::Args => cur.args.push_str(piece),
            }
        }
    }

    pub fn is_in_think(&self) -> bool {
        self.phase.is_in_think()
    }

    /// Returns true if a limit has been reached and `[/THINK]` must be forced.
    pub fn should_force_close_think(&self) -> bool {
        self.close_reason().is_some()
    }

    /// The limit that is waiting for `[/THINK]`, if any.
    pub fn close_reason(&self) -> Option<CloseReason> {
        self.phase.close_reason()
    }

    /// Apply `event`, ignoring it where the lifecycle forbids it (e.g. a model that emits a second
    /// `[THINK]` after closing the first).
    fn advance_think(&mut self, event: ThinkEvent) {
        if let Ok(next) = self.phase.next(event) {
            self.phase = next;
        }
        if !matches!(self.phase, ThinkPhase::NotStarted | ThinkPhase::Open) {
            self.repeat = None;
        }
    }

    /// Request the close if the budget is used up or `token_id` (a reasoning token just counted)
    /// completes a repeat. Returns whether a close is pending.
    fn check_think_limits(&mut self, tok: &TekkenTokenizer, token_id: Option<u32>) -> bool {
        if self.phase == ThinkPhase::Open {
            if self.budget.is_some_and(|b| self.reasoning_tokens >= b) {
                self.advance_think(ThinkEvent::Limit(CloseReason::Budget));
            } else if let (Some(det), Some(id)) = (self.repeat.as_mut(), token_id) {
                let is_text = |gram: &Gram| {
                    tok.decode(gram, false).trim().chars().count() >= REPEAT_MIN_CHARS
                };
                if det.observe(id, is_text) {
                    self.advance_think(ThinkEvent::Limit(CloseReason::Repeat));
                }
            }
        }
        self.should_force_close_think()
    }

    /// Process one generated token ID from the model.
    pub fn push_token(&mut self, tok: &TekkenTokenizer, token_id: u32) -> StreamTokenAction {
        if token_id == self.think_id {
            self.advance_think(ThinkEvent::Start);
            return if self.check_think_limits(tok, None) {
                StreamTokenAction::ForceCloseThink
            } else {
                StreamTokenAction::Buffered
            };
        }

        if token_id == self.think_end_id {
            let tail = self.dec.flush();
            self.advance_think(ThinkEvent::End);
            if !tail.is_empty() {
                self.reasoning_text.push_str(&tail);
                return StreamTokenAction::Reasoning(tail);
            }
            return StreamTokenAction::Buffered;
        }

        if token_id == self.tool_calls_id {
            if !self.allow_tools {
                // Code-only / tool_choice="none" requests must never transition into tool-call mode
                // or emit finish_reason="tool_calls".
                return StreamTokenAction::Buffered;
            }
            let tail = self.dec.flush();
            if !tail.is_empty() {
                if self.in_tool_calls {
                    self.raw_tool_text.push_str(&tail);
                    self.push_structured_text(&tail);
                } else if self.is_in_think() {
                    self.reasoning_text.push_str(&tail);
                } else {
                    self.visible_text.push_str(&tail);
                }
            }
            self.advance_think(ThinkEvent::End);
            self.in_tool_calls = true;
            self.raw_tool_text.push_str("[TOOL_CALLS]");
            self.structured_calls.push(StructuredToolCall {
                name: String::new(),
                call_id: String::new(),
                args: String::new(),
                stage: ToolCallStage::Name,
            });
            return StreamTokenAction::Buffered;
        }

        if self.in_tool_calls {
            self.content_tokens += 1;
            if token_id == self.args_id {
                let tail = self.dec.flush();
                self.raw_tool_text.push_str(&tail);
                self.push_structured_text(&tail);
                self.raw_tool_text.push_str("[ARGS]");
                if let Some(cur) = self.structured_calls.last_mut() {
                    cur.stage = ToolCallStage::Args;
                }
            } else if token_id == self.call_id_tok {
                let tail = self.dec.flush();
                self.raw_tool_text.push_str(&tail);
                self.push_structured_text(&tail);
                self.raw_tool_text.push_str("[CALL_ID]");
                if let Some(cur) = self.structured_calls.last_mut() {
                    cur.stage = ToolCallStage::CallId;
                }
            } else if let Some(bytes) = tok.token_to_bytes(token_id, false) {
                let piece = self.dec.push_bytes(&bytes);
                self.raw_tool_text.push_str(&piece);
                self.push_structured_text(&piece);
            }
            return StreamTokenAction::Buffered;
        }

        // Ordinary text token
        let text = tok
            .token_to_bytes(token_id, false)
            .map(|b| self.dec.push_bytes(&b))
            .unwrap_or_default();

        if self.is_in_think() {
            self.reasoning_tokens += 1;
            if !text.is_empty() {
                self.reasoning_text.push_str(&text);
            }
            if self.check_think_limits(tok, Some(token_id)) {
                return StreamTokenAction::ForceCloseThink;
            }
            if text.is_empty() {
                StreamTokenAction::Buffered
            } else {
                StreamTokenAction::Reasoning(text)
            }
        } else {
            self.content_tokens += 1;
            if text.is_empty() {
                StreamTokenAction::Buffered
            } else {
                self.visible_text.push_str(&text);
                StreamTokenAction::Content(text)
            }
        }
    }

    /// Finalize stream on EOS / max_tokens and return `(visible_content, reasoning, parsed_tool_calls)`.
    pub fn finish(&mut self) -> (String, String, Option<Vec<Value>>) {
        let tail = self.dec.flush();
        if !tail.is_empty() {
            if self.in_tool_calls {
                self.raw_tool_text.push_str(&tail);
                self.push_structured_text(&tail);
            } else if self.is_in_think() {
                self.reasoning_text.push_str(&tail);
            } else {
                self.visible_text.push_str(&tail);
            }
        }
        if !self.allow_tools {
            return (self.visible_text.clone(), self.reasoning_text.clone(), None);
        }
        if !self.structured_calls.is_empty() {
            let mut calls = Vec::new();
            let mut seq = 0usize;
            for sc in &self.structured_calls {
                let raw_name = sc.name.trim();
                // Legacy JSON array directly after `[TOOL_CALLS]` special token
                if sc.stage == ToolCallStage::Name && raw_name.starts_with('[') {
                    parse_legacy_tool_array(raw_name, &mut calls, &mut seq);
                    continue;
                }
                // Missing `[ARGS]` special token at long context: `read_file{"path":"..."}`
                let (name, args_raw) = if sc.stage == ToolCallStage::Name {
                    if let Some((n, a)) = split_inline_name_and_json(raw_name) {
                        (n, a)
                    } else {
                        (raw_name, "")
                    }
                } else {
                    (raw_name, sc.args.as_str())
                };
                if name.is_empty() {
                    continue;
                }
                let cid = sc.call_id.trim();
                let id = if cid.is_empty() {
                    format!("call_chonk_{seq:04}")
                } else {
                    cid.to_string()
                };
                seq += 1;
                let args_str = clean_and_normalize_args(args_raw);
                calls.push(make_openai_tool_call(&id, name, &args_str));
            }
            if !calls.is_empty() {
                return (
                    self.visible_text.clone(),
                    self.reasoning_text.clone(),
                    Some(calls),
                );
            }
        }
        if !self.raw_tool_text.is_empty() {
            let (prefix, calls) = parse_mistral_tool_calls(&self.raw_tool_text);
            if !prefix.is_empty() {
                self.visible_text.push_str(&prefix);
            }
            return (
                self.visible_text.clone(),
                self.reasoning_text.clone(),
                calls,
            );
        }
        // Fallback: also detect literal `[TOOL_CALLS]` emitted as plain BPE text.
        if self.visible_text.contains("[TOOL_CALLS]") {
            let (clean, calls) = parse_mistral_tool_calls(&self.visible_text);
            if calls.is_some() {
                self.visible_text = clean;
                return (
                    self.visible_text.clone(),
                    self.reasoning_text.clone(),
                    calls,
                );
            }
        }
        (self.visible_text.clone(), self.reasoning_text.clone(), None)
    }
}

/// Strip markdown code fences (```` ```json ... ``` ````) if wrapped around tool arguments.
fn strip_code_fences(s: &str) -> &str {
    let t = s.trim();
    if let Some(rest) = t.strip_prefix("```") {
        let after_lang = rest
            .find('\n')
            .map(|i| &rest[i + 1..])
            .unwrap_or(rest);
        let inner = after_lang
            .trim_end()
            .strip_suffix("```")
            .unwrap_or(after_lang);
        return inner.trim();
    }
    t
}

/// Extract the first balanced JSON value from `raw` (cleanly ignoring trailing prose/extra braces
/// that long-context models occasionally emit after the closing `}`).
fn extract_first_json_value(raw: &str) -> Option<Value> {
    let s = strip_code_fences(raw);
    if s.is_empty() {
        return None;
    }
    if let Ok(v) = serde_json::from_str::<Value>(s) {
        return Some(v);
    }
    let start = s.find(|c| c == '{' || c == '[')?;
    let slice = &s[start..];
    let mut stream = serde_json::Deserializer::from_str(slice).into_iter::<Value>();
    if let Some(Ok(v)) = stream.next() {
        return Some(v);
    }
    None
}

fn clean_and_normalize_args(args_raw: &str) -> String {
    let trimmed = strip_code_fences(args_raw);
    if trimmed.is_empty() {
        return "{}".to_string();
    }
    if let Some(v) = extract_first_json_value(trimmed) {
        return v.to_string();
    }
    trimmed.to_string()
}

/// Split `tool_name{"key":"val"}` when a model omits `[ARGS]` at long context.
fn split_inline_name_and_json(seg: &str) -> Option<(&str, &str)> {
    let brace = seg.find('{')?;
    let name = seg[..brace].trim();
    if !name.is_empty()
        && name
            .bytes()
            .all(|b| b.is_ascii_alphanumeric() || matches!(b, b'_' | b'-' | b'.' | b':'))
    {
        Some((name, &seg[brace..]))
    } else {
        None
    }
}

fn parse_legacy_tool_array(seg: &str, calls: &mut Vec<Value>, seq: &mut usize) -> bool {
    let Some(Value::Array(arr)) = extract_first_json_value(seg) else {
        return false;
    };
    let mut added = false;
    for item in arr {
        if let Some(name) = item.get("name").and_then(|v| v.as_str()) {
            let id = item
                .get("id")
                .and_then(|v| v.as_str())
                .map(|s| s.to_string())
                .unwrap_or_else(|| format!("call_chonk_{:04}", *seq));
            *seq += 1;
            let args_str = normalize_args_value(item.get("arguments"));
            calls.push(make_openai_tool_call(&id, name, &args_str));
            added = true;
        }
    }
    added
}

/// Split plain-text `[TOOL_CALLS]` segments WITHOUT splitting inside quoted JSON strings.
fn split_tool_call_segments(tail: &str) -> Vec<&str> {
    const MARKER: &str = "[TOOL_CALLS]";
    let bytes = tail.as_bytes();
    let mbytes = MARKER.as_bytes();
    let mut starts = Vec::new();
    let mut in_str = false;
    let mut escape = false;
    let mut brace_depth = 0usize;
    let mut i = 0usize;
    while i < bytes.len() {
        let b = bytes[i];
        if in_str {
            if escape {
                escape = false;
            } else if b == b'\\' {
                escape = true;
            } else if b == b'"' {
                in_str = false;
            }
            i += 1;
            continue;
        }
        if b == b'"' && brace_depth > 0 {
            in_str = true;
            i += 1;
            continue;
        }
        if b == b'{' || b == b'[' {
            if tail[i..].starts_with(MARKER) && brace_depth == 0 {
                starts.push(i);
                i += mbytes.len();
                continue;
            }
            if b == b'{' {
                brace_depth += 1;
            }
            i += 1;
            continue;
        }
        if b == b'}' && brace_depth > 0 {
            brace_depth -= 1;
        }
        i += 1;
    }

    let mut segs = Vec::with_capacity(starts.len());
    for idx in 0..starts.len() {
        let seg_start = starts[idx] + MARKER.len();
        let seg_end = starts.get(idx + 1).copied().unwrap_or(tail.len());
        segs.push(&tail[seg_start..seg_end]);
    }
    segs
}

/// Parse Mistral v15 `[TOOL_CALLS]` payloads into OpenAI-compatible `tool_calls` JSON values.
///
/// Supports:
/// 1. Mistral v15 native tagged form (one or multiple calls):
///    `[TOOL_CALLS]read_file[ARGS]{"path":"src/main.rs"}`
///    `[TOOL_CALLS]read_file[CALL_ID]call_abc123[ARGS]{"path":"src/main.rs"}`
/// 2. Legacy Mistral JSON array form:
///    `[TOOL_CALLS][{"name":"read_file","arguments":{"path":"src/main.rs"}}]`
/// 3. Long-context recovery: trailing prose after JSON, markdown-fenced args, literal
///    `[TOOL_CALLS]` inside JSON string arguments, and missing `[ARGS]` delimiter.
pub fn parse_mistral_tool_calls(raw: &str) -> (String, Option<Vec<Value>>) {
    let Some(first_idx) = raw.find("[TOOL_CALLS]") else {
        return (raw.to_string(), None);
    };
    let prefix = raw[..first_idx].trim_end().to_string();
    let tail = &raw[first_idx..];

    let mut calls: Vec<Value> = Vec::new();
    let mut seq = 0usize;

    for segment in split_tool_call_segments(tail) {
        let seg = segment.trim();
        if seg.is_empty() {
            continue;
        }
        // Case 1: JSON array `[ { "name": ..., "arguments": ... }, ... ]`
        if seg.starts_with('[') && parse_legacy_tool_array(seg, &mut calls, &mut seq) {
            continue;
        }

        // Case 2: Mistral v15 native `name[CALL_ID]id[ARGS]{...}` or `name[ARGS]{...}`
        if let Some((head, args_raw)) = seg.split_once("[ARGS]") {
            let (name, call_id) = if let Some((n, cid)) = head.split_once("[CALL_ID]") {
                (n.trim(), Some(cid.trim()))
            } else {
                (head.trim(), None)
            };
            if name.is_empty() {
                continue;
            }
            let id = call_id
                .filter(|s| !s.is_empty())
                .map(|s| s.to_string())
                .unwrap_or_else(|| format!("call_chonk_{seq:04}"));
            seq += 1;
            let args_str = clean_and_normalize_args(args_raw);
            calls.push(make_openai_tool_call(&id, name, &args_str));
            continue;
        }

        // Case 3: Missing `[ARGS]` delimiter (`read_file{"path":"src/lib.rs"}`)
        if let Some((name, args_raw)) = split_inline_name_and_json(seg) {
            if extract_first_json_value(args_raw).is_some() {
                let id = format!("call_chonk_{seq:04}");
                seq += 1;
                let args_str = clean_and_normalize_args(args_raw);
                calls.push(make_openai_tool_call(&id, name, &args_str));
            }
        }
    }

    if calls.is_empty() {
        (raw.to_string(), None)
    } else {
        (prefix, Some(calls))
    }
}

fn normalize_args_value(val: Option<&Value>) -> String {
    match val {
        None | Some(Value::Null) => "{}".to_string(),
        Some(Value::String(s)) => s.clone(),
        Some(other) => other.to_string(),
    }
}

fn make_openai_tool_call(id: &str, name: &str, arguments: &str) -> Value {
    json!({
        "id": id,
        "type": "function",
        "function": {
            "name": name,
            "arguments": arguments,
        }
    })
}

/// Extract optional reasoning token budget from OpenAI/Paracode request fields.
/// Checks `max_thinking_tokens` and `chat_template_kwargs.reasoning_budget_tokens`.
pub fn resolve_reasoning_budget(
    max_thinking_tokens: Option<usize>,
    chat_template_kwargs: Option<&Value>,
) -> Option<usize> {
    if let Some(b) = max_thinking_tokens {
        return Some(b);
    }
    chat_template_kwargs
        .and_then(|v| {
            v.get("reasoning_budget_tokens")
                .or_else(|| v.get("max_thinking_tokens"))
        })
        .and_then(|x| x.as_u64())
        .map(|n| n as usize)
}

/// Whether this request closes `[THINK]` when the reasoning repeats itself.
/// The `think_repeat_close` field wins over `chat_template_kwargs.think_repeat_close`, which wins
/// over the server default; either can turn it off on a server that defaults to on.
pub fn resolve_think_repeat_close(
    think_repeat_close: Option<bool>,
    chat_template_kwargs: Option<&Value>,
    server_default: bool,
) -> bool {
    think_repeat_close
        .or_else(|| chat_template_kwargs?.get("think_repeat_close")?.as_bool())
        .unwrap_or(server_default)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn mk_msg(role: &str, content: Option<&str>, has_tc: bool) -> RawChatMessage {
        RawChatMessage {
            role: role.into(),
            content: content.map(|s| Value::String(s.into())),
            reasoning_content: Some(Value::String("secret internal thought".into())),
            reasoning: Some(Value::String("also stripped".into())),
            tool_calls: if has_tc {
                Some(vec![json!({
                    "id": "call_1",
                    "type": "function",
                    "function": {"name": "read_file", "arguments": "{\"path\":\"a.rs\"}"}
                })])
            } else {
                None
            },
            tool_call_id: (role == "tool").then(|| "call_1".into()),
            id: None,
            name: None,
        }
    }

    #[test]
    fn mistral_v15_sanitization_merges_users_without_bridging_tool_results() {
        let msgs = vec![
            mk_msg("system", Some("sys"), false),
            mk_msg("user", Some("part A"), false),
            mk_msg("user", Some("part B"), false),
            mk_msg("assistant", None, true),
            mk_msg("tool", Some("fn main() {}"), false),
            mk_msg("user", Some("now fix it"), false),
        ];
        let clean = sanitize_mistral_turns(&msgs);
        assert_eq!(clean.len(), 5);
        assert_eq!(clean[1].role, "user");
        assert_eq!(clean[1].content, "part A\n\npart B");
        assert_eq!(clean[4].role, "user");
        assert_eq!(clean[4].content, "now fix it");
    }

    #[test]
    fn mistral_v15_prompt_render_and_think_budget_enforcement() {
        let tok = TekkenTokenizer::synthetic_v15();
        let msgs = vec![
            mk_msg("system", Some("Be concise."), false),
            mk_msg("user", Some("hello world"), false),
        ];
        let ids_low = render_mistral_v15_prompt(&tok, &msgs, None, ReasoningEffort::Low, true);
        assert_eq!(ids_low[0], tok.special.bos);
        assert!(ids_low.contains(&tok.special.model_settings));
        assert!(ids_low.contains(&tok.special.system_prompt));
        assert!(ids_low.contains(&tok.special.inst));
        assert_eq!(*ids_low.last().unwrap(), tok.special.inst_end);

        let ids_off = render_mistral_v15_prompt(&tok, &msgs, None, ReasoningEffort::Off, true);
        let n = ids_off.len();
        assert_eq!(ids_off[n - 2], tok.special.think);
        assert_eq!(ids_off[n - 1], tok.special.think_end);

        // Stream with reasoning budget = 2 tokens
        let mut stream = ThinkBudgetStream::new(&tok, Some(2), false);
        assert_eq!(
            stream.push_token(&tok, tok.special.think),
            StreamTokenAction::Buffered
        );
        let hello_ids = tok.encode_ordinary("hello world");
        assert_eq!(
            stream.push_token(&tok, hello_ids[0]),
            StreamTokenAction::Reasoning("hello".into())
        );
        // 2nd thinking token hits budget == 2 -> ForceCloseThink!
        assert_eq!(
            stream.push_token(&tok, hello_ids[1]),
            StreamTokenAction::ForceCloseThink
        );
        assert!(stream.should_force_close_think());
        // Scheduler injects [/THINK]
        assert_eq!(
            stream.push_token(&tok, tok.special.think_end),
            StreamTokenAction::Buffered
        );
        assert!(!stream.is_in_think());
        assert_eq!(
            stream.push_token(&tok, hello_ids[0]),
            StreamTokenAction::Content("hello".into())
        );
        let (vis, reas, tcs) = stream.finish();
        assert_eq!(vis, "hello");
        assert_eq!(reas, "hello world");
        assert!(tcs.is_none());
    }

    /// Reasoning whose third "hello world ... return the def" ends at the returned position,
    /// followed by ten more reasoning tokens.
    fn repeating_reasoning(tok: &TekkenTokenizer) -> (Vec<u32>, usize) {
        let phrase = tok.encode_ordinary("hello world, return the def");
        assert!(phrase.len() >= crate::think_close::REPEAT_GRAM_TOKENS);
        let mut ids = Vec::new();
        for lead in ["abc", "xyzzy", "qrstuv"] {
            ids.extend(tok.encode_ordinary(lead));
            ids.extend(&phrase);
        }
        // The first 10-token window of the phrase completes the third sighting.
        let fire = ids.len() - phrase.len() + crate::think_close::REPEAT_GRAM_TOKENS;
        ids.extend(tok.encode_ordinary("0123456789"));
        (ids, fire)
    }

    /// Feed `[THINK]` then `ids`; return the 1-based reasoning token that forced the close.
    fn forced_at(tok: &TekkenTokenizer, mut st: ThinkBudgetStream, ids: &[u32]) -> Option<usize> {
        if st.push_token(tok, tok.special.think) == StreamTokenAction::ForceCloseThink {
            return Some(0);
        }
        ids.iter()
            .position(|&t| st.push_token(tok, t) == StreamTokenAction::ForceCloseThink)
            .map(|i| i + 1)
    }

    #[test]
    fn repeat_close_is_opt_in_and_the_first_limit_reached_wins() {
        let tok = TekkenTokenizer::synthetic_v15();
        let (ids, fire) = repeating_reasoning(&tok);
        let stream = |budget, repeat| {
            ThinkBudgetStream::new(&tok, budget, false).with_repeat_close(repeat)
        };
        // Off: nothing is tracked and nothing fires; budgets behave as before.
        assert!(stream(None, false).repeat.is_none());
        assert_eq!(forced_at(&tok, ThinkBudgetStream::new(&tok, None, false), &ids), None);
        assert_eq!(forced_at(&tok, stream(None, false), &ids), None);
        assert_eq!(forced_at(&tok, stream(Some(fire + 3), false), &ids), Some(fire + 3));
        // On: whichever of the two limits comes first.
        assert_eq!(forced_at(&tok, stream(None, true), &ids), Some(fire));
        assert_eq!(forced_at(&tok, stream(Some(fire + 1), true), &ids), Some(fire));
        assert_eq!(forced_at(&tok, stream(Some(fire - 1), true), &ids), Some(fire - 1));
        assert_eq!(forced_at(&tok, stream(Some(0), true), &ids), Some(0));
        // Both on the same token: the explicit budget is the reason given.
        let mut tie = stream(Some(fire), true);
        tie.push_token(&tok, tok.special.think);
        for &t in &ids[..fire] {
            tie.push_token(&tok, t);
        }
        assert_eq!(tie.close_reason(), Some(CloseReason::Budget));
    }

    #[test]
    fn repeat_close_ends_with_think_end_and_never_looks_at_the_answer() {
        let tok = TekkenTokenizer::synthetic_v15();
        let (ids, fire) = repeating_reasoning(&tok);
        let mut st = ThinkBudgetStream::new(&tok, None, false).with_repeat_close(true);
        st.push_token(&tok, tok.special.think);
        for &t in &ids[..fire] {
            st.push_token(&tok, t);
        }
        assert_eq!(st.close_reason(), Some(CloseReason::Repeat));
        assert!(st.is_in_think() && st.repeat.is_none(), "the table is freed once it has fired");
        st.push_token(&tok, tok.special.think_end);
        assert_eq!((st.is_in_think(), st.close_reason()), (false, None));
        // A second [THINK] cannot reopen reasoning, and repeated answer text is just text.
        assert_eq!(st.push_token(&tok, tok.special.think), StreamTokenAction::Buffered);
        for _ in 0..3 {
            for &t in &ids {
                assert_ne!(st.push_token(&tok, t), StreamTokenAction::ForceCloseThink);
            }
        }
        assert_eq!((st.reasoning_tokens, st.content_tokens), (fire, 3 * ids.len()));
        let (_, reasoning, _) = st.finish();
        assert_eq!(reasoning, tok.decode(&ids[..fire], false));

        // With thinking off there is no reasoning to watch.
        assert!(ThinkBudgetStream::new(&tok, None, true).with_repeat_close(true).repeat.is_none());
    }

    #[test]
    fn repeated_layout_does_not_close_thinking() {
        let tok = TekkenTokenizer::synthetic_v15();
        for layout in ["\n".repeat(200), " \t".repeat(100), "01".repeat(100)] {
            let ids = tok.encode_ordinary(&layout);
            assert!(ids.len() > 30);
            let st = ThinkBudgetStream::new(&tok, None, false).with_repeat_close(true);
            assert_eq!(forced_at(&tok, st, &ids), None, "{:?}", &layout[..2]);
        }
    }

    #[test]
    fn repeat_close_inside_a_speculative_batch_keeps_nothing_after_the_trigger() {
        use crate::speculate::{verify_tree_greedy, SpecTree, SpecTreeTopology, MAX_SUFFIX_DRAFT};
        use crate::think_close::{emit_accepted, Emitted};
        let tok = TekkenTokenizer::synthetic_v15();
        let (ids, fire) = repeating_reasoning(&tok);
        let primed = |upto: usize| {
            let mut st = ThinkBudgetStream::new(&tok, None, false).with_repeat_close(true);
            st.push_token(&tok, tok.special.think);
            for &t in &ids[..upto] {
                assert_ne!(st.push_token(&tok, t), StreamTokenAction::ForceCloseThink);
            }
            st
        };
        let emit = |st: &mut ThinkBudgetStream, sent: &mut Vec<u32>, t: u32| {
            sent.push(t);
            let close = st.push_token(&tok, t) == StreamTokenAction::ForceCloseThink;
            Emitted { done: false, close }
        };
        // Chain batches (suffix, MTP chain, hybrid): the trigger at every offset it can have.
        for offset in 1..=MAX_SUFFIX_DRAFT.min(fire) {
            let start = fire - offset;
            let batch = &ids[start..(start + MAX_SUFFIX_DRAFT).min(ids.len())];
            let (mut st, mut sent) = (primed(start), Vec::new());
            let (keep, done) = emit_accepted(batch, |t| emit(&mut st, &mut sent, t));
            assert_eq!((keep, done), (offset, false));
            assert_eq!(sent, ids[start..fire], "nothing after the trigger is emitted");
        }
        // Tree batches: committing the truncated outcome ends at the trigger's own node.
        for depth in 1..=4usize {
            for offset in 1..=depth {
                let start = fire - offset;
                let path = &ids[start - 1..start + depth];
                let tree = SpecTree::new(
                    SpecTreeTopology::chain(depth + 1).unwrap(),
                    path,
                    &vec![1.0; depth + 1],
                )
                .unwrap();
                let mut target = path[1..].to_vec();
                target.push(ids[start + depth]);
                let mut outcome = verify_tree_greedy(&tree, &target);
                assert_eq!(outcome.accepted_tokens.len(), depth);
                let (mut st, mut sent) = (primed(start), Vec::new());
                let (keep, _) =
                    emit_accepted(&outcome.accepted_tokens, |t| emit(&mut st, &mut sent, t));
                outcome.truncate_accepted(keep);
                assert_eq!(outcome.accepted_tokens, ids[start..fire]);
                assert_eq!(outcome.winning_path, (0..=offset).collect::<Vec<_>>());
                assert_eq!(outcome.winning_leaf, offset);
            }
        }
    }

    #[test]
    fn repeat_close_setting_resolves_field_then_template_kwargs_then_server_default() {
        let on = json!({"think_repeat_close": true});
        let off = json!({"think_repeat_close": false});
        let other = json!({"enable_thinking": true, "think_repeat_close": "yes"});
        for default in [false, true] {
            assert_eq!(resolve_think_repeat_close(None, None, default), default);
            assert_eq!(resolve_think_repeat_close(None, Some(&other), default), default);
            assert!(resolve_think_repeat_close(None, Some(&on), default));
            assert!(!resolve_think_repeat_close(None, Some(&off), default));
            assert!(resolve_think_repeat_close(Some(true), Some(&off), default));
            assert!(!resolve_think_repeat_close(Some(false), Some(&on), default));
        }
    }

    #[test]
    fn parse_mistral_v15_native_and_json_tool_calls() {
        let native = "Let me inspect that.\n[TOOL_CALLS]read_file[CALL_ID]c99[ARGS]{\"path\":\"src/lib.rs\"}[TOOL_CALLS]grep[ARGS]{\"q\":\"MTP\"}";
        let (prefix, calls) = parse_mistral_tool_calls(native);
        assert_eq!(prefix, "Let me inspect that.");
        let calls = calls.expect("expected tool calls");
        assert_eq!(calls.len(), 2);
        assert_eq!(calls[0]["id"], "c99");
        assert_eq!(calls[0]["function"]["name"], "read_file");
        assert_eq!(calls[0]["function"]["arguments"], "{\"path\":\"src/lib.rs\"}");
        assert_eq!(calls[1]["function"]["name"], "grep");

        let legacy = "[TOOL_CALLS][{\"name\":\"bash\",\"arguments\":{\"cmd\":\"ls\"}}]";
        let (p2, c2) = parse_mistral_tool_calls(legacy);
        assert_eq!(p2, "");
        let c2 = c2.expect("expected legacy tool call");
        assert_eq!(c2.len(), 1);
        assert_eq!(c2[0]["function"]["name"], "bash");
        assert_eq!(c2[0]["function"]["arguments"], "{\"cmd\":\"ls\"}");
    }

    #[test]
    fn parse_long_context_tool_calls_with_markers_in_code_trailing_prose_and_missing_args_tag() {
        // 1. Literal `[TOOL_CALLS]` and `[ARGS]` inside JSON string payload (e.g. editing chat_protocol.rs)
        let tricky = "[TOOL_CALLS]edit_file[ARGS]{\"path\":\"src/chat_protocol.rs\",\"text\":\"const M = \\\"[TOOL_CALLS]x[ARGS]{}\\\";\"}\n\nI have prepared the edit.";
        let (_, calls) = parse_mistral_tool_calls(tricky);
        let calls = calls.expect("must not split on marker inside JSON string");
        assert_eq!(calls.len(), 1);
        assert_eq!(calls[0]["function"]["name"], "edit_file");
        let parsed: Value = serde_json::from_str(calls[0]["function"]["arguments"].as_str().unwrap())
            .expect("trailing prose must be stripped for valid JSON");
        assert_eq!(parsed["path"], "src/chat_protocol.rs");
        assert!(parsed["text"].as_str().unwrap().contains("[TOOL_CALLS]"));

        // 2. Dropped `[ARGS]` token at 29k context (`read_file{"path":"src/state.rs"}`)
        let dropped = "[TOOL_CALLS]read_file{\"path\":\"src/state.rs\"}";
        let (_, calls2) = parse_mistral_tool_calls(dropped);
        let calls2 = calls2.expect("must recover missing [ARGS] delimiter");
        assert_eq!(calls2.len(), 1);
        assert_eq!(calls2[0]["function"]["name"], "read_file");
        assert_eq!(calls2[0]["function"]["arguments"], "{\"path\":\"src/state.rs\"}");

        // 3. Markdown-fenced JSON arguments
        let fenced = "[TOOL_CALLS]bash[ARGS]```json\n{\"cmd\":\"cargo test\"}\n```";
        let (_, calls3) = parse_mistral_tool_calls(fenced);
        let calls3 = calls3.expect("must unwrap code fences");
        assert_eq!(calls3[0]["function"]["arguments"], "{\"cmd\":\"cargo test\"}");

        // 4. Streaming special-token boundaries preserve literal `[TOOL_CALLS]` inside args
        let tok = TekkenTokenizer::synthetic_v15();
        let mut st = ThinkBudgetStream::new(&tok, None, true);
        st.push_token(&tok, tok.special.tool_calls);
        for id in tok.encode_ordinary("write_file") {
            st.push_token(&tok, id);
        }
        st.push_token(&tok, tok.special.args);
        for id in tok.encode_ordinary("{\"content\":\"see [TOOL_CALLS] and [ARGS]\"}") {
            st.push_token(&tok, id);
        }
        let (_, _, sc) = st.finish();
        let sc = sc.expect("structured stream must parse intact");
        assert_eq!(sc.len(), 1);
        assert_eq!(sc[0]["function"]["name"], "write_file");
        let parsed_sc: Value = serde_json::from_str(sc[0]["function"]["arguments"].as_str().unwrap()).unwrap();
        assert_eq!(parsed_sc["content"], "see [TOOL_CALLS] and [ARGS]");

        // 5. Code-only streams (`allow_tools = false`) must never emit tool_calls
        let mut code_st = ThinkBudgetStream::new_with_tools(&tok, None, true, false);
        for id in tok.encode_ordinary("const tag = \"[TOOL_CALLS]read_file[ARGS]{\\\"path\\\":\\\"a.ts\\\"}\";") {
            code_st.push_token(&tok, id);
        }
        code_st.push_token(&tok, tok.special.tool_calls);
        for id in tok.encode_ordinary("\nexport const ok = true;") {
            code_st.push_token(&tok, id);
        }
        let (vis, _, no_calls) = code_st.finish();
        assert!(no_calls.is_none());
        assert!(vis.contains("export const ok = true;"));
        assert!(vis.contains("[TOOL_CALLS]"));
    }
}
