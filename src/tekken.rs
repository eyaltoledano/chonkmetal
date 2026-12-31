//! Pure-Rust Mistral Tekken BPE tokenizer (`tekken.json`, Mistral v15).
//!
//! Layout per Mistral Tekken specification:
//! - Token IDs `0 .. num_special_tokens` (`0..1000`): control/special tokens (`special_tokens[i].rank`)
//! - Token IDs `num_special_tokens .. vocab_size` (`1000..262144`): BPE byte pieces (`vocab[r].rank + num_special_tokens`)
//!   where `r in 0..256` are the raw single-byte fallback pieces (`1000 + byte`).

use std::cmp::Reverse;
use std::collections::{BinaryHeap, HashMap};
use std::path::Path;
use std::sync::Arc;

use anyhow::{anyhow, ensure, Context, Result};
use base64::engine::general_purpose::STANDARD as B64;
use base64::Engine;
use fancy_regex::Regex;
use serde::Deserialize;

/// Split pattern shipped in Mistral v15 `tekken.json`. `encode_ordinary_into` may only take its
/// digit-run shortcut when the loaded pattern is exactly this one.
const V15_PATTERN: &str = r"[^\r\n\p{L}\p{N}]?[\p{Lu}\p{Lt}\p{Lm}\p{Lo}\p{M}]*[\p{Ll}\p{Lm}\p{Lo}\p{M}]+|[^\r\n\p{L}\p{N}]?[\p{Lu}\p{Lt}\p{Lm}\p{Lo}\p{M}]+[\p{Ll}\p{Lm}\p{Lo}\p{M}]*|\p{N}{1,3}(?=(?:\p{N}{3})*(?!\p{N}))|\p{N}{1,2}| ?[^\s\p{L}\p{N}]+[\r\n/]*|\s*[\r\n]+|\s+(?!\S)|\s+";

/// Pieces of at least this many bytes merge through a heap instead of a repeated scan.
/// Below it the scan is faster; both give the same tokens.
const HEAP_MERGE_MIN_BYTES: usize = 128;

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

/// Clones share the vocabulary but get their own regex scratch space. A regex lends its scratch space
/// to the first thread that uses it and makes every other thread go through a lock per match, so a
/// long encode on another thread is about 20% faster on a clone. Making one costs about 0.1 ms.
#[derive(Clone)]
pub struct TekkenTokenizer {
    pub version: String,
    pub vocab_size: usize,
    pub num_special_tokens: u32,
    pub special: SpecialIds,
    regex: Regex,
    /// Matches one `\p{N}`; present only when `regex` is [`V15_PATTERN`].
    digit: Option<Regex>,
    /// Raw byte piece -> BPE merge rank (`0 .. vocab_size - num_special_tokens`).
    encoder: Arc<HashMap<Vec<u8>, u32>>,
    /// Longest key in `encoder`; anything longer cannot be a token.
    max_piece_len: usize,
    /// BPE rank -> raw byte piece.
    decoder: Arc<Vec<Vec<u8>>>,
    /// Special token ID (`0..num_special_tokens`) -> string representation + `is_control`.
    special_by_id: Arc<Vec<Option<(String, bool)>>>,
    /// Named special token string -> token ID.
    special_by_str: Arc<HashMap<String, u32>>,
    /// Sorted longest-first special token strings for `encode_with_specials`.
    special_match_order: Arc<Vec<(String, u32)>>,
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
        let digit = (parsed.config.pattern == V15_PATTERN)
            .then(|| Regex::new(r"\p{N}"))
            .transpose()?;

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
        let max_piece_len = encoder.keys().map(Vec::len).max().unwrap_or(1);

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
            digit,
            encoder: Arc::new(encoder),
            max_piece_len,
            decoder: Arc::new(decoder),
            special_by_id: Arc::new(special_by_id),
            special_by_str: Arc::new(special_by_str),
            special_match_order: Arc::new(special_match_order),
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
                "pattern": V15_PATTERN,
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
                    pos = self.encode_rest_of_digit_run(text, m.as_str(), pos, out);
                }
                _ => {
                    self.bpe_encode_piece(text[pos..].as_bytes(), out);
                    break;
                }
            }
        }
    }

    /// The v15 pattern splits a digit run from the right: one leading group of 1 to 3 digits, then
    /// groups of exactly 3. Its lookahead rescans the rest of the run for every group, so letting it
    /// find them all is quadratic. Once it has matched the leading group (`matched`), the rest of the
    /// run is a multiple of 3 long and can be cut directly. Returns the new position in `text`.
    ///
    /// The leading group must still come from the regex: on runs of a million or more digits it can
    /// hit its backtrack limit, and the caller then encodes all remaining text as one piece.
    fn encode_rest_of_digit_run(
        &self,
        text: &str,
        matched: &str,
        mut pos: usize,
        out: &mut Vec<u32>,
    ) -> usize {
        let Some(digit) = &self.digit else {
            return pos;
        };
        // `is_numeric` screens out other scripts cheaply. The regex decides, because the two may
        // follow different Unicode versions.
        let is_digit = |c: char| {
            if c.is_ascii() {
                return c.is_ascii_digit();
            }
            c.is_numeric() && digit.is_match(c.encode_utf8(&mut [0; 4])).unwrap_or(false)
        };
        if !matched.starts_with(is_digit) {
            return pos;
        }
        loop {
            let mut group = text[pos..].chars().take(3).take_while(|&c| is_digit(c));
            let (Some(a), Some(b), Some(c)) = (group.next(), group.next(), group.next()) else {
                return pos;
            };
            let end = pos + a.len_utf8() + b.len_utf8() + c.len_utf8();
            self.bpe_encode_piece(text[pos..end].as_bytes(), out);
            pos = end;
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
                for (sp_str, sp_id) in self.special_match_order.iter() {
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
        // The heap version indexes with u32.
        if (HEAP_MERGE_MIN_BYTES..u32::MAX as usize).contains(&piece.len()) {
            self.merge_by_heap(piece, out);
        } else {
            self.merge_by_scan(piece, out);
        }
    }

    /// Repeatedly merge the lowest-rank adjacent pair, leftmost first on ties, rescanning every pair
    /// each time. O(n^2), but the fastest option for the short pieces that make up normal text.
    fn merge_by_scan(&self, piece: &[u8], out: &mut Vec<u32>) {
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
            self.push_segment(&piece[w[0].0..w[1].0], out);
        }
    }

    /// Same merges in the same order as [`Self::merge_by_scan`], in O(n log n). Segments form a
    /// linked list indexed by start byte; a heap ordered by (rank, start) yields the next merge.
    fn merge_by_heap(&self, piece: &[u8], out: &mut Vec<u32>) {
        const NONE: u32 = u32::MAX;
        let n = piece.len();
        let rank_of = |start: usize, end: usize| {
            if end - start > self.max_piece_len {
                return NONE;
            }
            self.encoder.get(&piece[start..end]).copied().unwrap_or(NONE)
        };

        // For a segment starting at `i`: where it ends, where the previous one starts, and the rank
        // of merging it with the one after it.
        let mut end_of: Vec<u32> = (1..=n as u32).collect();
        let mut prev_of: Vec<u32> = (0..n as u32).map(|i| i.saturating_sub(1)).collect();
        let mut rank_at: Vec<u32> = (0..n)
            .map(|i| if i + 2 <= n { rank_of(i, i + 2) } else { NONE })
            .collect();
        let mut heap: BinaryHeap<Reverse<(u32, u32)>> = rank_at
            .iter()
            .zip(0u32..)
            .filter(|(&rank, _)| rank != NONE)
            .map(|(&rank, start)| Reverse((rank, start)))
            .collect();

        while let Some(Reverse((rank, start))) = heap.pop() {
            let i = start as usize;
            // Entries are not removed when a pair changes; skip the ones that no longer apply.
            if rank_at[i] != rank {
                continue;
            }
            let absorbed = end_of[i] as usize;
            let end = end_of[absorbed] as usize;
            end_of[i] = end as u32;
            rank_at[absorbed] = NONE;
            rank_at[i] = NONE;
            if end < n {
                prev_of[end] = start;
                rank_at[i] = rank_of(i, end_of[end] as usize);
                if rank_at[i] != NONE {
                    heap.push(Reverse((rank_at[i], start)));
                }
            }
            if i > 0 {
                let p = prev_of[i] as usize;
                rank_at[p] = rank_of(p, end);
                if rank_at[p] != NONE {
                    heap.push(Reverse((rank_at[p], p as u32)));
                }
            }
        }

        let mut start = 0;
        while start < n {
            let end = end_of[start] as usize;
            self.push_segment(&piece[start..end], out);
            start = end;
        }
    }

    fn push_segment(&self, seg: &[u8], out: &mut Vec<u32>) {
        if let Some(&rank) = self.encoder.get(seg) {
            out.push(self.num_special_tokens + rank);
        } else {
            for &b in seg {
                out.push(self.num_special_tokens + b as u32);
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

    /// The encoder as it was before digit runs and long pieces got their own paths. Slow, kept as the
    /// definition of the right answer.
    mod reference {
        use super::TekkenTokenizer;

        pub fn encode(tok: &TekkenTokenizer, text: &str) -> Vec<u32> {
            let mut out = Vec::new();
            let mut pos = 0;
            while pos < text.len() {
                match tok.regex.find_from_pos(text, pos) {
                    Ok(Some(m)) => {
                        if m.start() > pos {
                            piece(tok, text[pos..m.start()].as_bytes(), &mut out);
                        }
                        piece(tok, m.as_str().as_bytes(), &mut out);
                        pos = m.end().max(pos + 1);
                    }
                    _ => {
                        piece(tok, text[pos..].as_bytes(), &mut out);
                        break;
                    }
                }
            }
            out
        }

        pub fn piece(tok: &TekkenTokenizer, piece: &[u8], out: &mut Vec<u32>) {
            let base = tok.num_special_tokens;
            let rank = |s: usize, e: usize| tok.encoder.get(&piece[s..e]).copied();
            if piece.is_empty() {
                return;
            }
            if let Some(r) = rank(0, piece.len()) {
                out.push(base + r);
                return;
            }
            let mut cuts: Vec<usize> = (0..=piece.len()).collect();
            loop {
                let best = (0..cuts.len().saturating_sub(2))
                    .filter_map(|i| Some((rank(cuts[i], cuts[i + 2])?, i)))
                    .min();
                let Some((_, i)) = best else { break };
                cuts.remove(i + 1);
            }
            for w in cuts.windows(2) {
                match rank(w[0], w[1]) {
                    Some(r) => out.push(base + r),
                    None => out.extend(piece[w[0]..w[1]].iter().map(|&b| base + b as u32)),
                }
            }
        }
    }

    struct Rng(u64);

    impl Rng {
        fn below(&mut self, n: usize) -> usize {
            self.0 = self.0.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
            (self.0 >> 33) as usize % n
        }

        fn string(&mut self, alphabet: &[char], chars: usize) -> String {
            (0..chars).map(|_| alphabet[self.below(alphabet.len())]).collect()
        }
    }

    /// Alphabets that reach every branch of the pattern, including multi-byte digits, combining
    /// marks, zero-width characters and unusual whitespace.
    fn alphabets() -> Vec<Vec<char>> {
        [
            "0123456789",
            "٠١٢३४५６７８𝟗𝟘½²ⅣⅫ〇",
            "0９a",
            " ",
            " \t",
            "\n",
            " \n\r\t",
            "\u{a0}\u{2003}\u{3000}\u{85}\u{200b} ",
            "=",
            "=-",
            "a",
            "ab",
            "abcdefghijklmnopqrstuvwxyz",
            "ABCdef",
            "ACGT",
            "{}()[];:,.<>/\\\"'",
            "/\r\n#",
            "日本語中文字符",
            "한국어かなカナー",
            "e\u{301}a\u{308}\u{20dd}n\u{303}",
            "🦀👩\u{200d}💻🏽🇯🇵\u{fe0f}",
            "ǅʰβЖßİ",
            "\u{0}\u{1}\u{7f}\u{fffd}\u{feff}\u{10ffff}",
        ]
        .iter()
        .map(|s| s.chars().collect())
        .collect()
    }

    /// Dense vocabulary over the test alphabets with shuffled ranks, so merges happen in an order
    /// unrelated to length and often leave bytes of split UTF-8 characters joined.
    fn dense_tokenizer() -> TekkenTokenizer {
        let mut rng = Rng(11);
        let mut pieces = std::collections::BTreeSet::new();
        for alphabet in alphabets() {
            for _ in 0..150 {
                let chars = 1 + rng.below(5);
                let bytes = rng.string(&alphabet, chars).into_bytes();
                let start = rng.below(bytes.len());
                pieces.insert(bytes[start..].to_vec());
                pieces.insert(bytes);
            }
        }
        for run in [2, 3, 4, 5, 8, 12, 16, 31, 64] {
            for ch in [b' ', b'=', b'a', b'\n', b'0'] {
                pieces.insert(vec![ch; run]);
            }
        }
        let mut pieces: Vec<_> = pieces.into_iter().filter(|p| p.len() > 1).collect();
        for i in (1..pieces.len()).rev() {
            pieces.swap(i, rng.below(i + 1));
        }
        let singles = (0..=255u8).map(|b| vec![b]);
        let vocab: Vec<_> = singles
            .chain(pieces)
            .enumerate()
            .map(|(rank, p)| serde_json::json!({"rank": rank, "token_bytes": B64.encode(p)}))
            .collect();
        let size = vocab.len() + 1000;
        let json = serde_json::json!({
            "config": {
                "pattern": V15_PATTERN,
                "num_vocab_tokens": size,
                "default_vocab_size": size,
                "default_num_special_tokens": 1000,
            },
            "vocab": vocab,
        });
        TekkenTokenizer::from_json_str(&json.to_string()).unwrap()
    }

    /// Both built-in vocabularies, plus the real one when `CHONKMETAL_TEKKEN_JSON` points at it.
    fn tokenizers() -> Vec<(&'static str, TekkenTokenizer)> {
        let mut toks = vec![
            ("synthetic", TekkenTokenizer::synthetic_v15()),
            ("dense", dense_tokenizer()),
        ];
        if let Some(path) = std::env::var_os("CHONKMETAL_TEKKEN_JSON") {
            toks.push(("real", TekkenTokenizer::from_file(Path::new(&path)).unwrap()));
        }
        for (name, tok) in &toks {
            assert!(tok.digit.is_some(), "{name} does not take the digit-run path");
        }
        toks
    }

    fn assert_same_as_reference(name: &str, tok: &TekkenTokenizer, text: &str) {
        let (got, want) = (tok.encode_ordinary(text), reference::encode(tok, text));
        assert!(got == want, "{name} vocabulary, text {text:?}\n got {got:?}\nwant {want:?}");
    }

    #[test]
    fn matches_reference_on_random_text() {
        let alphabets = alphabets();
        for (name, tok) in &tokenizers() {
            let mut rng = Rng(1);
            for case in 0..6000 {
                let mut text = String::new();
                for _ in 0..1 + rng.below(6) {
                    let alphabet = &alphabets[rng.below(alphabets.len())];
                    let max = if rng.below(12) == 0 { 300 } else { 24 };
                    let chars = rng.below(max);
                    text += &rng.string(alphabet, chars);
                }
                if case % 10 == 0 {
                    let everything: Vec<char> = alphabets.concat();
                    text += &rng.string(&everything, 60);
                }
                assert_same_as_reference(name, tok, &text);
            }
        }
    }

    #[test]
    fn matches_reference_on_digit_runs_of_every_length() {
        for (name, tok) in &tokenizers() {
            let mut rng = Rng(2);
            for digits in ["0123456789", "0", "٠١٢３４५𝟗½Ⅳ", "01２"] {
                let digits: Vec<char> = digits.chars().collect();
                for len in 1..=70 {
                    for (before, after) in [
                        ("", ""), ("", "x"), (" ", " "), ("-", "."), ("日", "年"), ("", "\u{301}"),
                        ("\n", "\n12"), ("v", "e+10"), ("", "🦀"), ("1,", ",234"), ("", "\u{200b}7"),
                    ] {
                        let run = rng.string(&digits, len);
                        assert_same_as_reference(name, tok, &format!("{before}{run}{after}"));
                    }
                }
            }
        }
    }

    #[test]
    fn matches_reference_on_source_and_protocol_fixtures() {
        let fixtures: serde_json::Value =
            serde_json::from_str(include_str!("../tests/tekken_v15.json")).unwrap();
        let mut texts: Vec<String> = fixtures["cases"].as_array().unwrap().iter()
            .flat_map(|c| [c["text"].as_str().unwrap().to_string(), c["request"].to_string()])
            .collect();
        for source in [
            include_str!("tekken.rs"),
            include_str!("chat_protocol.rs"),
            include_str!("kernels.metal"),
            include_str!("../README.md"),
            include_str!("../tests/tekken_v15.json"),
        ] {
            let chars: Vec<char> = source.chars().take(120_000).collect();
            texts.extend(chars.chunks(4000).map(|c| c.iter().collect()));
        }
        for (name, tok) in &tokenizers() {
            for text in &texts {
                assert_same_as_reference(name, tok, text);
            }
        }
    }

    #[test]
    fn special_tokens_split_around_long_runs() {
        let tok = TekkenTokenizer::synthetic_v15();
        let (digits, spaces) = ("7".repeat(1000), " ".repeat(1001));
        let text = format!("{digits}[INST]{spaces}[/INST][NOT_SPECIAL]{digits}</s>");
        let mut want = vec![tok.special.bos];
        want.extend(reference::encode(&tok, &digits));
        want.push(tok.special.inst);
        want.extend(reference::encode(&tok, &spaces));
        want.push(tok.special.inst_end);
        want.extend(reference::encode(&tok, &format!("[NOT_SPECIAL]{digits}")));
        want.push(tok.special.eos);
        assert_eq!(tok.encode_with_specials(&text, true), want);
    }

    /// Covers both sides of `HEAP_MERGE_MIN_BYTES`, so moving it cannot change any token. Runs of one
    /// character make every pair tie on rank, which checks that the leftmost goes first.
    #[test]
    fn heap_and_scan_merge_identically_at_every_length() {
        let alphabets = alphabets();
        for (name, tok) in &tokenizers() {
            let mut rng = Rng(3);
            for len in (2..=300).chain([511, 512, 513, 1024, 1500]) {
                for alphabet in &alphabets {
                    // Cutting at a byte offset leaves broken UTF-8, which merging must not care about.
                    let bytes = &rng.string(alphabet, len).into_bytes()[..len];
                    let (mut heap, mut scan, mut want) = (vec![], vec![], vec![]);
                    tok.merge_by_heap(bytes, &mut heap);
                    tok.merge_by_scan(bytes, &mut scan);
                    assert!(heap == scan, "{name} vocabulary, {bytes:?}\nheap {heap:?}\nscan {scan:?}");
                    if len <= 64 && !tok.encoder.contains_key(bytes) {
                        reference::piece(tok, bytes, &mut want);
                        assert_eq!(scan, want, "{name} vocabulary, {bytes:?}");
                    }
                }
            }
        }
    }

    /// Past a length that depends on the run, the regex gives up and the old encoder treated all
    /// remaining text as one piece. That output is kept.
    #[test]
    fn matches_reference_where_the_regex_hits_its_limits() {
        let tok = TekkenTokenizer::synthetic_v15();
        let mut gave_up = 0;
        for run in ["7".repeat(3_100_000), "7".repeat(3_100_001), "7".repeat(3_100_002), "\t".repeat(1_100_000)] {
            let text = format!("{run}hello world");
            gave_up += tok.regex.find_from_pos(&text, 0).is_err() as usize;
            assert!(tok.encode_ordinary(&text) == reference::encode(&tok, &text));
        }
        assert_eq!(gave_up, 4);

        // If the regex accepts the start of a run, it accepts every later group too.
        for len in [600_000, 600_001, 600_002] {
            let text = "7".repeat(len);
            let first = tok.regex.find_from_pos(&text, 0).unwrap().unwrap().end();
            assert_eq!(first, if len % 3 == 0 { 3 } else { len % 3 });
            for group in [0, 1, 1000, 100_000, 199_990] {
                let start = first + 3 * group;
                let m = tok.regex.find_from_pos(&text, start).unwrap().unwrap();
                assert_eq!((m.start(), m.end()), (start, (start + 3).min(len)));
            }
        }
    }

    /// Any other pattern may group digits differently, so it must not take the shortcut.
    #[test]
    fn other_patterns_do_not_use_the_digit_shortcut() {
        let json = r#"{"config":{"pattern":"\\p{N}|[^\\p{N}]+","num_vocab_tokens":1256,
            "default_vocab_size":1256,"default_num_special_tokens":1000},"vocab":[]}"#;
        let tok = TekkenTokenizer::from_json_str(json).unwrap();
        assert!(tok.digit.is_none());
        assert_same_as_reference("bytes", &tok, "a1234567 89b");
    }

    /// The old encoder needed minutes for the digits and most of a minute for the others.
    #[test]
    fn long_runs_do_not_take_quadratic_time() {
        let started = std::time::Instant::now();
        for (name, tok) in &tokenizers() {
            for unit in ["7", "９", " ", "=", "a", "\n", "ACGT", "日本"] {
                let text = unit.repeat(262_144 / unit.len());
                assert_eq!(tok.decode(&tok.encode_ordinary(&text), false), text, "{name} {unit:?}");
            }
        }
        assert!(started.elapsed().as_secs() < 60, "took {:?}", started.elapsed());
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
