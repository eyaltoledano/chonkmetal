//! Pure-Rust Mistral Tekken BPE tokenizer (`tekken.json`, Mistral v15).
//!
//! Layout per Mistral Tekken specification:
//! - Token IDs `0 .. num_special_tokens` (`0..1000`): control/special tokens (`special_tokens[i].rank`)
//! - Token IDs `num_special_tokens .. vocab_size` (`1000..262144`): BPE byte pieces (`vocab[r].rank + num_special_tokens`)
//!   where `r in 0..256` are the raw single-byte fallback pieces (`1000 + byte`).

use std::collections::HashMap;
use std::path::Path;

use anyhow::{anyhow, ensure, Context, Result};
use base64::engine::general_purpose::STANDARD as B64;
use base64::Engine;
use fancy_regex::Regex;
use serde::Deserialize;

/// Well-known Mistral v15 Tekken control token IDs (also looked up dynamically from `tekken.json`).
#[derive(Debug, Clone, Copy)]
pub struct SpecialIds {
    pub unk: u32,
    pub bos: u32,
    pub eos: u32,
    pub inst: u32,
    pub inst_end: u32,
    pub available_tools: u32,
    pub available_tools_end: u32,
    pub tool_results: u32,
    pub tool_results_end: u32,
    pub tool_calls: u32,
    pub pad: u32,
    pub system_prompt: u32,
    pub system_prompt_end: u32,
    pub tool_content: u32,
    pub args: u32,
    pub call_id: u32,
    pub think: u32,
    pub think_end: u32,
    pub model_settings: u32,
    pub model_settings_end: u32,
}

impl Default for SpecialIds {
    fn default() -> Self {
        Self {
            unk: 0,
            bos: 1,
            eos: 2,
            inst: 3,
            inst_end: 4,
            available_tools: 5,
            available_tools_end: 6,
            tool_results: 7,
            tool_results_end: 8,
            tool_calls: 9,
            pad: 11,
            system_prompt: 17,
            system_prompt_end: 18,
            tool_content: 19,
            args: 32,
            call_id: 33,
            think: 34,
            think_end: 35,
            model_settings: 36,
            model_settings_end: 37,
        }
    }
}

#[derive(Deserialize)]
struct TekkenJson {
    config: TekkenConfigJson,
    vocab: Vec<TekkenVocabEntry>,
    #[serde(default)]
    special_tokens: Vec<TekkenSpecialEntry>,
}

#[derive(Deserialize)]
struct TekkenConfigJson {
    pattern: String,
    num_vocab_tokens: usize,
    default_vocab_size: usize,
    default_num_special_tokens: usize,
    #[serde(default)]
    version: String,
}

#[derive(Deserialize)]
struct TekkenVocabEntry {
    rank: u32,
    token_bytes: String,
}

#[derive(Deserialize)]
struct TekkenSpecialEntry {
    rank: u32,
    token_str: String,
    #[serde(default)]
    is_control: bool,
}

pub struct TekkenTokenizer {
    pub version: String,
    pub vocab_size: usize,
    pub num_special_tokens: u32,
    pub special: SpecialIds,
    regex: Regex,
    /// Raw byte piece -> BPE merge rank (`0 .. vocab_size - num_special_tokens`).
    encoder: HashMap<Vec<u8>, u32>,
    /// BPE rank -> raw byte piece.
    decoder: Vec<Vec<u8>>,
    /// Special token ID (`0..num_special_tokens`) -> string representation + `is_control`.
    special_by_id: Vec<Option<(String, bool)>>,
    /// Named special token string -> token ID.
    special_by_str: HashMap<String, u32>,
    /// Sorted longest-first special token strings for `encode_with_specials`.
    special_match_order: Vec<(String, u32)>,
}

impl TekkenTokenizer {
    pub fn from_dir(model_dir: &Path) -> Result<Self> {
        let path = model_dir.join("tekken.json");
        Self::from_file(&path)
    }

    pub fn from_file(path: &Path) -> Result<Self> {
        let raw = std::fs::read_to_string(path)
            .with_context(|| format!("failed to read {}", path.display()))?;
        Self::from_json_str(&raw)
            .with_context(|| format!("failed to parse Tekken tokenizer {}", path.display()))
    }

    pub fn from_json_str(raw: &str) -> Result<Self> {
        let parsed: TekkenJson = serde_json::from_str(raw)?;
        let num_special = parsed.config.default_num_special_tokens as u32;
        let vocab_size = parsed
            .config
            .default_vocab_size
            .max(parsed.config.num_vocab_tokens);
        let max_bpe_tokens = vocab_size.saturating_sub(num_special as usize);
        ensure!(
            max_bpe_tokens >= 256,
            "Tekken vocab must hold at least 256 byte pieces (got {max_bpe_tokens})"
        );

        let regex = Regex::new(&parsed.config.pattern)
            .with_context(|| format!("invalid Tekken regex pattern: {:?}", parsed.config.pattern))?;

        let mut encoder = HashMap::with_capacity(parsed.vocab.len().min(max_bpe_tokens));
        let mut decoder: Vec<Vec<u8>> = vec![Vec::new(); max_bpe_tokens];
        for entry in parsed.vocab {
            let r = entry.rank as usize;
            if r >= max_bpe_tokens {
                continue;
            }
            let bytes = B64
                .decode(entry.token_bytes.as_bytes())
                .with_context(|| format!("invalid base64 token_bytes at rank {r}"))?;
            decoder[r] = bytes.clone();
            encoder.entry(bytes).or_insert(entry.rank);
        }
        // Ensure all 256 single-byte fallbacks exist even in synthetic fixtures.
        for b in 0u16..256 {
            let key = vec![b as u8];
            if decoder[b as usize].is_empty() {
                decoder[b as usize] = key.clone();
            }
            encoder.entry(key).or_insert(b as u32);
        }

        let mut special_by_id: Vec<Option<(String, bool)>> = vec![None; num_special as usize];
        let mut special_by_str = HashMap::new();
        for sp in parsed.special_tokens {
            if (sp.rank as usize) < (num_special as usize) {
                special_by_id[sp.rank as usize] = Some((sp.token_str.clone(), sp.is_control));
                if !sp.token_str.starts_with("<SPECIAL_") {
                    special_by_str.insert(sp.token_str, sp.rank);
                }
            }
        }

        let mut special = SpecialIds::default();
        let lookup = |name: &str, default_id: u32| -> u32 {
            special_by_str.get(name).copied().unwrap_or(default_id)
        };
        special.unk = lookup("<unk>", 0);
        special.bos = lookup("<s>", 1);
        special.eos = lookup("</s>", 2);
        special.inst = lookup("[INST]", 3);
        special.inst_end = lookup("[/INST]", 4);
        special.available_tools = lookup("[AVAILABLE_TOOLS]", 5);
        special.available_tools_end = lookup("[/AVAILABLE_TOOLS]", 6);
        special.tool_results = lookup("[TOOL_RESULTS]", 7);
        special.tool_results_end = lookup("[/TOOL_RESULTS]", 8);
        special.tool_calls = lookup("[TOOL_CALLS]", 9);
        special.pad = lookup("<pad>", 11);
        special.system_prompt = lookup("[SYSTEM_PROMPT]", 17);
        special.system_prompt_end = lookup("[/SYSTEM_PROMPT]", 18);
        special.tool_content = lookup("[TOOL_CONTENT]", 19);
        special.args = lookup("[ARGS]", 32);
        special.call_id = lookup("[CALL_ID]", 33);
        special.think = lookup("[THINK]", 34);
        special.think_end = lookup("[/THINK]", 35);
        special.model_settings = lookup("[MODEL_SETTINGS]", 36);
        special.model_settings_end = lookup("[/MODEL_SETTINGS]", 37);

        let mut special_match_order: Vec<(String, u32)> = special_by_str
            .iter()
            .map(|(s, &id)| (s.clone(), id))
            .collect();
        special_match_order.sort_by(|a, b| b.0.len().cmp(&a.0.len()).then_with(|| a.1.cmp(&b.1)));

        Ok(Self {
            version: parsed.config.version,
            vocab_size,
            num_special_tokens: num_special,
            special,
            regex,
            encoder,
            decoder,
            special_by_id,
            special_by_str,
            special_match_order,
        })
    }

    /// Build a compact synthetic Mistral v15 Tekken tokenizer for pure-CPU tests.
    pub fn synthetic_v15() -> Self {
        let mut vocab = Vec::with_capacity(280);
        for b in 0u16..256 {
            vocab.push(serde_json::json!({
                "rank": b,
                "token_bytes": B64.encode([b as u8]),
            }));
        }
        // Add common multi-byte BPE merges to exercise rank-order merging.
        let merges: &[&[u8]] = &[
            b"he", b"ll", b"lo", b"hel", b"hell", b"hello", b" w", b"wo", b"wor", b"worl",
            b"world", b" world", b"de", b"def", b"def ", b"fn", b"fn ", b"re", b"ret", b"return",
            b"return ", b"  ", b"    ", b"th", b"the", b" the",
        ];
        for (i, bytes) in merges.iter().enumerate() {
            vocab.push(serde_json::json!({
                "rank": 256 + i,
                "token_bytes": B64.encode(bytes),
            }));
        }
        let specials = vec![
            (0, "<unk>", true),
            (1, "<s>", true),
            (2, "</s>", true),
            (3, "[INST]", true),
            (4, "[/INST]", true),
            (5, "[AVAILABLE_TOOLS]", true),
            (6, "[/AVAILABLE_TOOLS]", true),
            (7, "[TOOL_RESULTS]", true),
            (8, "[/TOOL_RESULTS]", true),
            (9, "[TOOL_CALLS]", true),
            (10, "[IMG]", true),
            (11, "<pad>", true),
            (17, "[SYSTEM_PROMPT]", true),
            (18, "[/SYSTEM_PROMPT]", true),
            (19, "[TOOL_CONTENT]", true),
            (32, "[ARGS]", true),
            (33, "[CALL_ID]", true),
            (34, "[THINK]", false),
            (35, "[/THINK]", false),
            (36, "[MODEL_SETTINGS]", true),
            (37, "[/MODEL_SETTINGS]", true),
        ];
        let special_json: Vec<serde_json::Value> = specials
            .into_iter()
            .map(|(r, s, c)| serde_json::json!({"rank": r, "token_str": s, "is_control": c}))
            .collect();
        let json = serde_json::json!({
            "config": {
                "pattern": r"[^\r\n\p{L}\p{N}]?[\p{Lu}\p{Lt}\p{Lm}\p{Lo}\p{M}]*[\p{Ll}\p{Lm}\p{Lo}\p{M}]+|[^\r\n\p{L}\p{N}]?[\p{Lu}\p{Lt}\p{Lm}\p{Lo}\p{M}]+[\p{Ll}\p{Lm}\p{Lo}\p{M}]*|\p{N}{1,3}(?=(?:\p{N}{3})*(?!\p{N}))|\p{N}{1,2}| ?[^\s\p{L}\p{N}]+[\r\n/]*|\s*[\r\n]+|\s+(?!\S)|\s+",
                "num_vocab_tokens": 2048,
                "default_vocab_size": 2048,
                "default_num_special_tokens": 1000,
                "version": "v15",
            },
            "vocab": vocab,
            "special_tokens": special_json,
        });
        Self::from_json_str(&json.to_string()).expect("synthetic v15 tekken must be valid")
    }

    pub fn special_id(&self, token_str: &str) -> Option<u32> {
        self.special_by_str.get(token_str).copied()
    }

    pub fn is_special(&self, id: u32) -> bool {
        id < self.num_special_tokens
    }

    pub fn is_eos(&self, id: u32) -> bool {
        id == self.special.eos
    }

    /// Encode plain text (no special-token splitting; literal `[INST]` encodes as BPE bytes).
    pub fn encode_ordinary(&self, text: &str) -> Vec<u32> {
        let mut out = Vec::new();
        self.encode_ordinary_into(text, &mut out);
        out
    }

    pub fn encode_ordinary_into(&self, text: &str, out: &mut Vec<u32>) {
        if text.is_empty() {
            return;
        }
        let mut pos = 0usize;
        while pos < text.len() {
            match self.regex.find_from_pos(text, pos) {
                Ok(Some(m)) => {
                    if m.start() > pos {
                        self.bpe_encode_piece(text[pos..m.start()].as_bytes(), out);
                    }
                    let piece = m.as_str().as_bytes();
                    if !piece.is_empty() {
                        self.bpe_encode_piece(piece, out);
                    }
                    pos = m.end().max(pos + 1);
                }
                _ => {
                    self.bpe_encode_piece(text[pos..].as_bytes(), out);
                    break;
                }
            }
        }
    }

    /// Encode text recognizing any named Mistral special tokens (longest match first).
    pub fn encode_with_specials(&self, text: &str, add_bos: bool) -> Vec<u32> {
        let mut out = Vec::new();
        if add_bos {
            out.push(self.special.bos);
        }
        let mut cur = 0usize;
        let mut plain_start = 0usize;
        while cur < text.len() {
            let rest = &text[cur..];
            let mut matched = None;
            if rest.starts_with('[') || rest.starts_with('<') {
                for (sp_str, sp_id) in &self.special_match_order {
                    if rest.starts_with(sp_str.as_str()) {
                        matched = Some((sp_str.len(), *sp_id));
                        break;
                    }
                }
            }
            if let Some((len, id)) = matched {
                if cur > plain_start {
                    self.encode_ordinary_into(&text[plain_start..cur], &mut out);
                }
                out.push(id);
                cur += len;
                plain_start = cur;
            } else {
                let ch_len = rest.chars().next().map_or(1, char::len_utf8);
                cur += ch_len;
            }
        }
        if plain_start < text.len() {
            self.encode_ordinary_into(&text[plain_start..], &mut out);
        }
        out
    }

    /// Tiktoken-exact byte-pair rank-merge encoding on one pre-tokenized byte chunk.
    fn bpe_encode_piece(&self, piece: &[u8], out: &mut Vec<u32>) {
        if piece.is_empty() {
            return;
        }
        if let Some(&rank) = self.encoder.get(piece) {
            out.push(self.num_special_tokens + rank);
            return;
        }
        if piece.len() == 1 {
            out.push(self.num_special_tokens + piece[0] as u32);
            return;
        }

        // `parts[i] = (start_byte, merged_rank_with_next)` with sentinel `(piece.len(), u32::MAX)`.
        let mut parts: Vec<(usize, u32)> = Vec::with_capacity(piece.len() + 1);
        for i in 0..piece.len() {
            let rank = if i + 2 <= piece.len() {
                self.encoder
                    .get(&piece[i..i + 2])
                    .copied()
                    .unwrap_or(u32::MAX)
            } else {
                u32::MAX
            };
            parts.push((i, rank));
        }
        parts.push((piece.len(), u32::MAX));

        loop {
            let mut best_rank = u32::MAX;
            let mut best_idx = usize::MAX;
            for i in 0..parts.len().saturating_sub(2) {
                let r = parts[i].1;
                if r < best_rank {
                    best_rank = r;
                    best_idx = i;
                }
            }
            if best_rank == u32::MAX {
                break;
            }
            // Merge parts[best_idx] with parts[best_idx + 1] by removing best_idx + 1.
            parts.remove(best_idx + 1);
            // Recompute rank for (best_idx, best_idx + 1)
            if best_idx + 2 < parts.len() {
                let s = parts[best_idx].0;
                let e = parts[best_idx + 2].0;
                parts[best_idx].1 = self.encoder.get(&piece[s..e]).copied().unwrap_or(u32::MAX);
            } else {
                parts[best_idx].1 = u32::MAX;
            }
            // Recompute rank for (best_idx - 1, best_idx)
            if best_idx > 0 {
                let s = parts[best_idx - 1].0;
                let e = parts[best_idx + 1].0;
                parts[best_idx - 1].1 =
                    self.encoder.get(&piece[s..e]).copied().unwrap_or(u32::MAX);
            }
        }

        for w in parts.windows(2) {
            let seg = &piece[w[0].0..w[1].0];
            if let Some(&rank) = self.encoder.get(seg) {
                out.push(self.num_special_tokens + rank);
            } else {
                for &b in seg {
                    out.push(self.num_special_tokens + b as u32);
                }
            }
        }
    }

    /// Decode a token sequence to UTF-8 string.
    /// If `keep_specials` is false, control tokens (`is_control = true`) are omitted while
    /// non-control special tokens (`[THINK]`, `[/THINK]`) are preserved only when `keep_specials` is true.
    pub fn decode(&self, ids: &[u32], keep_specials: bool) -> String {
        let mut bytes: Vec<u8> = Vec::with_capacity(ids.len() * 4);
        for &id in ids {
            if id < self.num_special_tokens {
                if keep_specials {
                    if let Some(Some((ref s, _))) = self.special_by_id.get(id as usize) {
                        bytes.extend_from_slice(s.as_bytes());
                    }
                }
            } else {
                let rank = (id - self.num_special_tokens) as usize;
                if let Some(piece) = self.decoder.get(rank) {
                    bytes.extend_from_slice(piece);
                }
            }
        }
        String::from_utf8_lossy(&bytes).into_owned()
    }

    /// Decode a single token to raw bytes (returns `None` for hidden control tokens unless `keep_specials`).
    pub fn token_to_bytes(&self, id: u32, keep_specials: bool) -> Option<Vec<u8>> {
        if id < self.num_special_tokens {
            if keep_specials {
                self.special_by_id
                    .get(id as usize)
                    .and_then(|o| o.as_ref())
                    .map(|(s, _)| s.as_bytes().to_vec())
            } else {
                None
            }
        } else {
            let rank = (id - self.num_special_tokens) as usize;
            self.decoder.get(rank).cloned()
        }
    }

    pub fn token_str(&self, id: u32) -> Result<String> {
        if id < self.num_special_tokens {
            Ok(self
                .special_by_id
                .get(id as usize)
                .and_then(|o| o.as_ref())
                .map(|(s, _)| s.clone())
                .unwrap_or_else(|| format!("<SPECIAL_{id}>")))
        } else {
            let rank = (id - self.num_special_tokens) as usize;
            let b = self
                .decoder
                .get(rank)
                .ok_or_else(|| anyhow!("token id {id} out of vocab bounds"))?;
            Ok(String::from_utf8_lossy(b).into_owned())
        }
    }
}

/// Incremental UTF-8 streaming decoder that holds incomplete multi-byte UTF-8 trailing sequences
/// across token boundaries so emitted SSE deltas are always valid UTF-8.
#[derive(Default)]
pub struct IncrementalDecoder {
    pending: Vec<u8>,
}

impl IncrementalDecoder {
    pub fn push_bytes(&mut self, bytes: &[u8]) -> String {
        self.pending.extend_from_slice(bytes);
        let valid_up_to = match std::str::from_utf8(&self.pending) {
            Ok(_) => self.pending.len(),
            Err(e) => {
                if e.error_len().is_none() {
                    // Incomplete trailing UTF-8 sequence: wait for next token.
                    e.valid_up_to()
                } else {
                    // Invalid byte sequence: flush lossily up to the bad sequence + 1.
                    let out = String::from_utf8_lossy(&self.pending).into_owned();
                    self.pending.clear();
                    return out;
                }
            }
        };
        if valid_up_to == 0 {
            return String::new();
        }
        let s = std::str::from_utf8(&self.pending[..valid_up_to])
            .unwrap()
            .to_string();
        self.pending.drain(..valid_up_to);
        s
    }

    pub fn flush(&mut self) -> String {
        if self.pending.is_empty() {
            return String::new();
        }
        let s = String::from_utf8_lossy(&self.pending).into_owned();
        self.pending.clear();
        s
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn synthetic_tekken_bpe_merges_and_specials() {
        let tok = TekkenTokenizer::synthetic_v15();
        assert_eq!(tok.special.bos, 1);
        assert_eq!(tok.special.eos, 2);
        assert_eq!(tok.special.inst, 3);
        assert_eq!(tok.special.think, 34);
        assert_eq!(tok.special.think_end, 35);

        let ids = tok.encode_ordinary("hello world");
        // "hello" and " world" are both merged BPE tokens -> 2 tokens total!
        assert_eq!(ids.len(), 2);
        assert!(ids[0] >= 1000 && ids[1] >= 1000);
        assert_eq!(tok.decode(&ids, false), "hello world");

        let with_sp = tok.encode_with_specials("[INST]hello world[/INST][THINK]def fn[/THINK]", true);
        assert_eq!(with_sp[0], 1);
        assert_eq!(with_sp[1], 3);
        assert!(with_sp.contains(&4));
        assert!(with_sp.contains(&34));
        assert!(with_sp.contains(&35));
        assert_eq!(
            tok.decode(&with_sp, true),
            "<s>[INST]hello world[/INST][THINK]def fn[/THINK]"
        );
    }

    #[test]
    fn incremental_utf8_decoder_handles_split_multibyte() {
        let mut dec = IncrementalDecoder::default();
        let crab = "🦀".as_bytes();
        assert_eq!(dec.push_bytes(&crab[..2]), "");
        assert_eq!(dec.push_bytes(&crab[2..]), "🦀");
        assert_eq!(dec.flush(), "");
    }

    #[test]
    fn real_tekken_json_cross_check_if_present() {
        let Ok(raw_path) = std::env::var("CHONKMETAL_TEKKEN_JSON") else {
            return;
        };
        let path = Path::new(&raw_path);
        if !path.exists() {
            return;
        }
        let tok = TekkenTokenizer::from_file(path).expect("load real tekken.json");
        assert_eq!(tok.vocab_size, 262_144);
        assert_eq!(tok.num_special_tokens, 1000);
        assert_eq!(tok.version, "v15");
        assert_eq!(tok.special.bos, 1);
        assert_eq!(tok.special.eos, 2);
        assert_eq!(tok.special.inst, 3);
        assert_eq!(tok.special.inst_end, 4);
        assert_eq!(tok.special.tool_calls, 9);
        assert_eq!(tok.special.args, 32);
        assert_eq!(tok.special.call_id, 33);
        assert_eq!(tok.special.think, 34);
        assert_eq!(tok.special.think_end, 35);
        assert_eq!(tok.special.model_settings, 36);
        assert_eq!(tok.special.model_settings_end, 37);

        let sample = "def solve(nums: list[int]) -> int:\n    return sum(x * x for x in nums) # 日本語 🦀\n";
        let ids = tok.encode_ordinary(sample);
        assert!(ids.len() < sample.len(), "BPE should compress code");
        assert_eq!(tok.decode(&ids, false), sample);
    }
}
