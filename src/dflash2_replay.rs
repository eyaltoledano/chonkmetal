//! Opt-in bounded circular replay recorder for online DFlash2 drafter LoRA adaptation.
//!
//! When enabled (`--replay-dir <DIR>`, `CHONKMETAL_RECORD_DFLASH=1`, or
//! `POST /config/dflash-record`), captures compact `(token_id, flags, round_al, hidden_bf16[15360])`
//! tap spans (`target_layer_ids = [0, 10, 19, 29, 39]`) directly from `df2.tap_buf` and writes
//! them asynchronously to disk under a strict byte cap.
//!
//! Because the 5 target block readouts are captured live during normal inference, offline/idle
//! local DFlash2 LoRA training never needs to load the 95B NemoChonk-Nano transformer.

use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::sync::{mpsc, Arc, Mutex};
use std::time::{SystemTime, UNIX_EPOCH};

use anyhow::{bail, ensure, Result};
use serde::{Deserialize, Serialize};

pub const REPLAY_MAGIC: &[u8; 8] = b"CKDF2SP1";
pub const LEGACY_Q4_REPLAY_MAGIC: &[u8; 8] = b"Q4DF2SP1";

pub const FLAG_ANCHOR: u8 = 1 << 0;
pub const FLAG_LOW_AL_MISS: u8 = 1 << 1;
pub const FLAG_THINKING: u8 = 1 << 2;
pub const FLAG_NON_NEURAL: u8 = 1 << 3;

pub const DEFAULT_MAX_DISK_MB: u64 = 512;
pub const MAX_PROMPT_CTX_CAPTURE: usize = 192;
pub const MAX_SPAN_TOKENS: usize = 512;
pub const MIN_DECODE_TOKENS_TO_SAVE: usize = 12;
pub const MIN_ANCHORS_TO_SAVE: usize = 3;

static RECORDING_ENABLED: AtomicBool = AtomicBool::new(false);

/// Resolve replay directory and initial enabled state from CLI flag and environment.
///
/// Passing `--replay-dir <DIR>` explicitly enables recording immediately. Otherwise,
/// recording defaults to off (zero overhead) unless `CHONKMETAL_RECORD_DFLASH=1|true`,
/// and can be toggled live at runtime via `POST /config/dflash-record`.
pub fn init_recording(cli_dir: Option<&Path>) -> (PathBuf, bool) {
    let (dir, enabled) = if let Some(p) = cli_dir {
        (p.to_path_buf(), true)
    } else {
        let env_enabled = std::env::var("CHONKMETAL_RECORD_DFLASH")
            .map(|v| v == "1" || v.eq_ignore_ascii_case("true"))
            .unwrap_or(false);
        (default_replay_dir(), env_enabled)
    };
    RECORDING_ENABLED.store(enabled, Ordering::Relaxed);
    (dir, enabled)
}

#[inline]
pub fn is_recording_enabled() -> bool {
    RECORDING_ENABLED.load(Ordering::Relaxed)
}

pub fn set_recording_enabled(enabled: bool) -> bool {
    RECORDING_ENABLED.store(enabled, Ordering::Relaxed);
    enabled
}

pub fn default_replay_dir() -> PathBuf {
    if let Ok(custom) = std::env::var("CHONKMETAL_DFLASH_REPLAY_DIR") {
        let trimmed = custom.trim();
        if !trimmed.is_empty() {
            return PathBuf::from(trimmed);
        }
    }
    let home = std::env::var("HOME").unwrap_or_else(|_| "/tmp".to_string());
    PathBuf::from(home)
        .join(".cache")
        .join("chonkmetal")
        .join("dflash_replay")
}

pub fn configured_max_disk_bytes() -> u64 {
    let mb = std::env::var("CHONKMETAL_DFLASH_REPLAY_MAX_MB")
        .ok()
        .and_then(|v| v.parse::<u64>().ok())
        .unwrap_or(DEFAULT_MAX_DISK_MB)
        .clamp(32, 4096);
    mb * 1024 * 1024
}

pub fn sanitize_repo_slug(raw: &str) -> Option<String> {
    let trimmed = raw.trim().to_ascii_lowercase();
    if trimmed.is_empty() {
        return None;
    }
    let slug: String = trimmed
        .chars()
        .map(|c| {
            if c.is_ascii_alphanumeric() || c == '-' || c == '_' {
                c
            } else {
                '-'
            }
        })
        .take(48)
        .collect();
    let cleaned = slug.trim_matches('-').to_string();
    if cleaned.is_empty() {
        None
    } else {
        Some(cleaned)
    }
}

pub fn per_repo_max_bytes(global_max_bytes: u64) -> u64 {
    let half = global_max_bytes / 2;
    half.max(64 * 1024 * 1024).min(global_max_bytes)
}

#[derive(Clone, Debug, Serialize, Deserialize, PartialEq)]
pub struct ReplaySpanMeta {
    pub version: u32,
    pub req_id: String,
    pub adapter: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub repo: Option<String>,
    pub rope_pos_start: u64,
    pub num_tokens: usize,
    pub hidden_dim: usize,
    pub prompt_ctx_tokens: usize,
    pub num_anchors: usize,
    pub num_misses: usize,
    pub mean_accept: f64,
    pub created_ms: u64,
}

#[derive(Clone, Debug, Default, Serialize, Deserialize, PartialEq, Eq)]
pub struct ReplayStats {
    pub enabled: bool,
    pub dir: String,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub repo: Option<String>,
    pub spans: u64,
    pub total_bytes: u64,
    pub max_bytes: u64,
    pub recorded_anchors: u64,
    pub recorded_misses: u64,
}

#[derive(Default)]
struct ReplayCounters {
    spans: AtomicU64,
    total_bytes: AtomicU64,
    recorded_anchors: AtomicU64,
    recorded_misses: AtomicU64,
}

/// Per-request in-memory replay buffer accumulating exact `(token, tap_bf16)` rows.
pub struct ActiveReplayTrace {
    req_id: String,
    adapter: Option<String>,
    hidden_dim: usize,
    rope_pos_start: u64,
    prompt_ctx_tokens: usize,
    decode_tokens: usize,
    num_anchors: usize,
    num_misses: usize,
    tokens: Vec<u32>,
    flags: Vec<u8>,
    round_al: Vec<u8>,
    hidden_bf16: Vec<u16>,
    capped: bool,
}

impl ActiveReplayTrace {
    pub fn new(
        req_id: String,
        adapter: Option<String>,
        initial_rope_pos: u64,
        hidden_dim: usize,
    ) -> Self {
        Self {
            req_id,
            adapter,
            hidden_dim,
            rope_pos_start: initial_rope_pos,
            prompt_ctx_tokens: 0,
            decode_tokens: 0,
            num_anchors: 0,
            num_misses: 0,
            tokens: Vec::with_capacity(256),
            flags: Vec::with_capacity(256),
            round_al: Vec::with_capacity(256),
            hidden_bf16: Vec::with_capacity(256 * hidden_dim),
            capped: false,
        }
    }

    /// Captures the tail of a prefill chunk (retaining at most `MAX_PROMPT_CTX_CAPTURE` prompt rows).
    pub fn observe_prefill_tail(
        &mut self,
        chunk_start_pos: usize,
        tokens: &[u32],
        hidden_rows_bf16: &[u16],
    ) {
        if self.decode_tokens > 0 || tokens.is_empty() || self.hidden_dim == 0 {
            return;
        }
        let n = tokens.len();
        let hdim = self.hidden_dim;
        if hidden_rows_bf16.len() < n * hdim {
            return;
        }
        // Reset cleanly if a prefix discontinuity occurs between prefill chunks.
        if !self.tokens.is_empty() {
            let expected = self.rope_pos_start + self.tokens.len() as u64;
            if expected != chunk_start_pos as u64 {
                self.tokens.clear();
                self.flags.clear();
                self.round_al.clear();
                self.hidden_bf16.clear();
                self.prompt_ctx_tokens = 0;
            }
        }
        let take = n.min(MAX_PROMPT_CTX_CAPTURE);
        let skip = n - take;
        if self.tokens.len() + take > MAX_PROMPT_CTX_CAPTURE {
            let keep_old = MAX_PROMPT_CTX_CAPTURE.saturating_sub(take);
            let drop_old = self.tokens.len().saturating_sub(keep_old);
            if drop_old > 0 {
                self.tokens.drain(..drop_old);
                self.flags.drain(..drop_old);
                self.round_al.drain(..drop_old);
                self.hidden_bf16.drain(..drop_old * hdim);
                self.rope_pos_start += drop_old as u64;
            }
        }
        if self.tokens.is_empty() {
            self.rope_pos_start = (chunk_start_pos + skip) as u64;
        }
        self.tokens.extend_from_slice(&tokens[skip..]);
        self.flags.resize(self.tokens.len(), 0);
        self.round_al.resize(self.tokens.len(), 0);
        let h_start = skip * hdim;
        let h_end = n * hdim;
        self.hidden_bf16.extend_from_slice(&hidden_rows_bf16[h_start..h_end]);
        self.prompt_ctx_tokens = self.tokens.len();
    }

    /// Captures committed decode tokens `[anchor, acc_1, ...]` and their exact BF16 tap rows.
    /// `anchor_rope_pos` is the exact RoPE position of `accepted_tokens[0]` before commit.
    pub fn observe_decode_round(
        &mut self,
        anchor_rope_pos: usize,
        accepted_tokens: &[u32],
        hidden_rows_bf16: &[u16],
        thinking: bool,
        is_neural: bool,
    ) {
        if self.capped || accepted_tokens.is_empty() || self.hidden_dim == 0 {
            return;
        }
        let al = accepted_tokens.len();
        let hdim = self.hidden_dim;
        if hidden_rows_bf16.len() < al * hdim {
            return;
        }
        if self.tokens.is_empty() {
            self.rope_pos_start = anchor_rope_pos as u64;
        } else {
            let expected_pos = self.rope_pos_start + self.tokens.len() as u64;
            if expected_pos != anchor_rope_pos as u64 {
                self.tokens.clear();
                self.flags.clear();
                self.round_al.clear();
                self.hidden_bf16.clear();
                self.prompt_ctx_tokens = 0;
                self.decode_tokens = 0;
                self.num_anchors = 0;
                self.num_misses = 0;
                self.rope_pos_start = anchor_rope_pos as u64;
            }
        }
        if self.tokens.len() + al > MAX_SPAN_TOKENS {
            self.capped = true;
            return;
        }
        let low_al_miss = is_neural && al <= 2;
        for (i, &tok) in accepted_tokens.iter().enumerate() {
            let mut fl = if thinking { FLAG_THINKING } else { 0 };
            if !is_neural {
                fl |= FLAG_NON_NEURAL;
            }
            if i == 0 {
                fl |= FLAG_ANCHOR;
                if low_al_miss {
                    fl |= FLAG_LOW_AL_MISS;
                    self.num_misses += 1;
                }
                if is_neural {
                    self.num_anchors += 1;
                }
                self.round_al.push(al.min(255) as u8);
            } else {
                self.round_al.push(0);
            }
            self.tokens.push(tok);
            self.flags.push(fl);
        }
        self.hidden_bf16
            .extend_from_slice(&hidden_rows_bf16[..al * hdim]);
        self.decode_tokens += al;
    }

    pub fn is_worth_saving(&self) -> bool {
        self.decode_tokens >= MIN_DECODE_TOKENS_TO_SAVE && self.num_anchors >= MIN_ANCHORS_TO_SAVE
    }

    pub fn into_span(self, mean_accept: f64) -> ReplaySpan {
        let created_ms = SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .map(|d| d.as_millis() as u64)
            .unwrap_or(0);
        let meta = ReplaySpanMeta {
            version: 1,
            req_id: self.req_id,
            adapter: self.adapter,
            repo: None,
            rope_pos_start: self.rope_pos_start,
            num_tokens: self.tokens.len(),
            hidden_dim: self.hidden_dim,
            prompt_ctx_tokens: self.prompt_ctx_tokens,
            num_anchors: self.num_anchors,
            num_misses: self.num_misses,
            mean_accept,
            created_ms,
        };
        ReplaySpan {
            meta,
            tokens: self.tokens,
            flags: self.flags,
            round_al: self.round_al,
            hidden_bf16: self.hidden_bf16,
        }
    }
}

#[derive(Clone, Debug, PartialEq)]
pub struct ReplaySpan {
    pub meta: ReplaySpanMeta,
    pub tokens: Vec<u32>,
    pub flags: Vec<u8>,
    pub round_al: Vec<u8>,
    pub hidden_bf16: Vec<u16>,
}

impl ReplaySpan {
    pub fn encode_bytes(&self) -> Result<Vec<u8>> {
        let n = self.tokens.len();
        ensure!(
            self.flags.len() == n && self.round_al.len() == n,
            "replay span length mismatch"
        );
        ensure!(
            self.hidden_bf16.len() == n * self.meta.hidden_dim,
            "replay span hidden size mismatch"
        );
        let meta_bytes = serde_json::to_vec(&self.meta)?;
        let header_pad = (8 - ((12 + meta_bytes.len()) % 8)) % 8;
        let arrays_len = n * 4 + n + n;
        let arrays_pad = (8 - (arrays_len % 8)) % 8;
        let hidden_bytes = self.hidden_bf16.len() * 2;
        let total = 12 + meta_bytes.len() + header_pad + arrays_len + arrays_pad + hidden_bytes;

        let mut out = Vec::with_capacity(total);
        out.extend_from_slice(REPLAY_MAGIC);
        out.extend_from_slice(&(meta_bytes.len() as u32).to_le_bytes());
        out.extend_from_slice(&meta_bytes);
        out.resize(out.len() + header_pad, 0);
        out.extend_from_slice(bytemuck::cast_slice(&self.tokens));
        out.extend_from_slice(&self.flags);
        out.extend_from_slice(&self.round_al);
        out.resize(out.len() + arrays_pad, 0);
        out.extend_from_slice(bytemuck::cast_slice(&self.hidden_bf16));
        Ok(out)
    }

    pub fn decode_bytes(raw: &[u8]) -> Result<Self> {
        ensure!(raw.len() >= 12, "replay span too short");
        let magic = &raw[0..8];
        if magic != REPLAY_MAGIC && magic != LEGACY_Q4_REPLAY_MAGIC {
            bail!("invalid replay span magic");
        }
        let meta_len = u32::from_le_bytes([raw[8], raw[9], raw[10], raw[11]]) as usize;
        ensure!(raw.len() >= 12 + meta_len, "truncated replay metadata");
        let meta: ReplaySpanMeta = serde_json::from_slice(&raw[12..12 + meta_len])?;
        ensure!(meta.version == 1, "unsupported replay version {}", meta.version);
        let n = meta.num_tokens;
        let hdim = meta.hidden_dim;

        let mut off = 12 + meta_len;
        off += (8 - (off % 8)) % 8;

        let tok_bytes = n * 4;
        let fl_bytes = n;
        let al_bytes = n;
        ensure!(
            raw.len() >= off + tok_bytes + fl_bytes + al_bytes,
            "truncated replay token arrays"
        );

        let mut tokens = vec![0u32; n];
        for (i, chunk) in raw[off..off + tok_bytes].chunks_exact(4).enumerate() {
            tokens[i] = u32::from_le_bytes([chunk[0], chunk[1], chunk[2], chunk[3]]);
        }
        off += tok_bytes;
        let flags = raw[off..off + fl_bytes].to_vec();
        off += fl_bytes;
        let round_al = raw[off..off + al_bytes].to_vec();
        off += al_bytes;
        off += (8 - (off % 8)) % 8;

        let hid_elems = n * hdim;
        let hid_bytes = hid_elems * 2;
        ensure!(raw.len() >= off + hid_bytes, "truncated replay hidden states");
        let mut hidden_bf16 = vec![0u16; hid_elems];
        for (i, chunk) in raw[off..off + hid_bytes].chunks_exact(2).enumerate() {
            hidden_bf16[i] = u16::from_le_bytes([chunk[0], chunk[1]]);
        }

        Ok(Self {
            meta,
            tokens,
            flags,
            round_al,
            hidden_bf16,
        })
    }
}

fn collect_df2span_files(dir: &Path, out: &mut Vec<(PathBuf, u64, SystemTime)>) {
    let Ok(rd) = std::fs::read_dir(dir) else {
        return;
    };
    for entry in rd.flatten() {
        let p = entry.path();
        if let Ok(md) = entry.metadata() {
            if md.is_dir() {
                collect_df2span_files(&p, out);
            } else if p.extension().and_then(|e| e.to_str()) == Some("df2span") {
                let mtime = md.modified().unwrap_or(UNIX_EPOCH);
                out.push((p, md.len(), mtime));
            }
        }
    }
}

/// Recursively scans `dir` for `.df2span` files (flat legacy + `repos/<slug>/`)
/// and prunes oldest files until total size <= `max_bytes`.
/// Returns `(file_count, total_bytes)`.
pub fn prune_replay_dir(dir: &Path, max_bytes: u64) -> (u64, u64) {
    let mut files: Vec<(PathBuf, u64, SystemTime)> = Vec::new();
    collect_df2span_files(dir, &mut files);
    files.sort_by_key(|(_, _, t)| *t);
    let mut total: u64 = files.iter().map(|(_, len, _)| *len).sum();
    let mut kept = files.len();
    for (p, len, _) in &files {
        if total <= max_bytes {
            break;
        }
        if std::fs::remove_file(p).is_ok() {
            total = total.saturating_sub(*len);
            kept = kept.saturating_sub(1);
        }
    }
    (kept as u64, total)
}

/// Async background `.df2span` writer with strict circular byte ceiling and optional per-repo buckets.
pub struct ReplayWriter {
    dir: PathBuf,
    max_bytes: u64,
    active_repo: Mutex<Option<String>>,
    tx: Option<mpsc::SyncSender<ReplaySpan>>,
    counters: Arc<ReplayCounters>,
}

impl ReplayWriter {
    pub fn new(dir: PathBuf, max_bytes: u64) -> Self {
        let counters = Arc::new(ReplayCounters::default());
        if dir.exists() {
            let (spans, bytes) = prune_replay_dir(&dir, max_bytes);
            counters.spans.store(spans, Ordering::Relaxed);
            counters.total_bytes.store(bytes, Ordering::Relaxed);
        }
        let repo_cap = per_repo_max_bytes(max_bytes);
        let (tx, rx) = mpsc::sync_channel::<ReplaySpan>(8);
        let bg_dir = dir.clone();
        let bg_counters = counters.clone();
        let spawned = std::thread::Builder::new()
            .name("chonkmetal-df2-replay".into())
            .spawn(move || {
                while let Ok(span) = rx.recv() {
                    let target_dir = match span.meta.repo.as_deref().and_then(sanitize_repo_slug) {
                        Some(slug) => bg_dir.join("repos").join(slug),
                        None => bg_dir.clone(),
                    };
                    if std::fs::create_dir_all(&target_dir).is_err() {
                        continue;
                    }
                    let Ok(bytes) = span.encode_bytes() else {
                        continue;
                    };
                    let safe_id: String = span
                        .meta
                        .req_id
                        .chars()
                        .map(|c| {
                            if c.is_ascii_alphanumeric() || c == '-' || c == '_' {
                                c
                            } else {
                                '_'
                            }
                        })
                        .take(36)
                        .collect();
                    let fname = format!("{}-{}.df2span", span.meta.created_ms, safe_id);
                    let dst = target_dir.join(fname);
                    let tmp = dst.with_extension("tmp");
                    if std::fs::write(&tmp, &bytes)
                        .and_then(|_| std::fs::rename(&tmp, &dst))
                        .is_ok()
                    {
                        bg_counters
                            .recorded_anchors
                            .fetch_add(span.meta.num_anchors as u64, Ordering::Relaxed);
                        bg_counters
                            .recorded_misses
                            .fetch_add(span.meta.num_misses as u64, Ordering::Relaxed);
                        if target_dir != bg_dir {
                            let _ = prune_replay_dir(&target_dir, repo_cap);
                        }
                        let (count, total) = prune_replay_dir(&bg_dir, max_bytes);
                        bg_counters.spans.store(count, Ordering::Relaxed);
                        bg_counters.total_bytes.store(total, Ordering::Relaxed);
                    } else {
                        let _ = std::fs::remove_file(&tmp);
                    }
                }
            })
            .is_ok();

        Self {
            dir,
            max_bytes,
            active_repo: Mutex::new(None),
            tx: spawned.then_some(tx),
            counters,
        }
    }

    pub fn set_active_repo(&self, repo: Option<&str>) {
        if let Some(raw) = repo {
            let next = if raw.trim().is_empty() {
                None
            } else {
                sanitize_repo_slug(raw)
            };
            *self.active_repo.lock().unwrap() = next;
        }
    }

    pub fn active_repo(&self) -> Option<String> {
        self.active_repo.lock().unwrap().clone()
    }

    pub fn submit(&self, mut span: ReplaySpan) {
        if span.meta.repo.is_none() {
            span.meta.repo = self.active_repo();
        }
        if let Some(ref tx) = self.tx {
            let _ = tx.try_send(span);
        }
    }

    pub fn stats(&self) -> ReplayStats {
        ReplayStats {
            enabled: is_recording_enabled(),
            dir: self.dir.display().to_string(),
            repo: self.active_repo(),
            spans: self.counters.spans.load(Ordering::Relaxed),
            total_bytes: self.counters.total_bytes.load(Ordering::Relaxed),
            max_bytes: self.max_bytes,
            recorded_anchors: self.counters.recorded_anchors.load(Ordering::Relaxed),
            recorded_misses: self.counters.recorded_misses.load(Ordering::Relaxed),
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn replay_span_binary_round_trip_preserves_tokens_flags_and_hidden() {
        let n = 4usize;
        let hdim = 15360usize;
        let span = ReplaySpan {
            meta: ReplaySpanMeta {
                version: 1,
                req_id: "req-nano-1".to_string(),
                adapter: Some("surgical-editor".to_string()),
                repo: Some("paracode-a1b2c3".to_string()),
                rope_pos_start: 128,
                num_tokens: n,
                hidden_dim: hdim,
                prompt_ctx_tokens: 2,
                num_anchors: 1,
                num_misses: 1,
                mean_accept: 2.0,
                created_ms: 1_700_000_000_000,
            },
            tokens: vec![10, 20, 30, 40],
            flags: vec![0, 0, FLAG_ANCHOR | FLAG_LOW_AL_MISS, FLAG_THINKING],
            round_al: vec![0, 0, 2, 0],
            hidden_bf16: (0..(n * hdim)).map(|i| (i as u16).wrapping_mul(31)).collect(),
        };
        let mut encoded = span.encode_bytes().unwrap();
        assert_eq!(&encoded[0..8], REPLAY_MAGIC);
        let decoded = ReplaySpan::decode_bytes(&encoded).unwrap();
        assert_eq!(decoded, span);

        // Also accepts Q4DF2SP1 legacy magic transparently.
        encoded[0..8].copy_from_slice(LEGACY_Q4_REPLAY_MAGIC);
        let decoded_legacy = ReplaySpan::decode_bytes(&encoded).unwrap();
        assert_eq!(decoded_legacy, span);
    }

    #[test]
    fn active_trace_aligns_prefill_tail_and_decode_rounds_without_off_by_one() {
        let hdim = 32usize;
        let mut trace = ActiveReplayTrace::new("req-align".into(), None, 0, hdim);
        let prefill_toks = [100u32, 101, 102, 103];
        let prefill_hid = vec![1u16; prefill_toks.len() * hdim];
        trace.observe_prefill_tail(50, &prefill_toks, &prefill_hid);
        assert_eq!(trace.rope_pos_start, 50);
        assert_eq!(trace.prompt_ctx_tokens, 4);

        // Round 1 at RoPE position 54 accepts 2 tokens (low AL neural miss).
        let r1_hid = vec![2u16; 2 * hdim];
        trace.observe_decode_round(54, &[200, 201], &r1_hid, false, true);
        // Round 2 at RoPE position 56 accepts 4 tokens via suffix (non-neural).
        let r2_hid = vec![3u16; 4 * hdim];
        trace.observe_decode_round(56, &[202, 203, 204, 205], &r2_hid, true, false);
        // Round 3 at RoPE position 60 accepts 4 tokens via DFlash2 (thinking).
        let r3_hid = vec![4u16; 4 * hdim];
        trace.observe_decode_round(60, &[206, 207, 208, 209], &r3_hid, true, true);

        let span = trace.into_span(3.33);
        assert_eq!(span.meta.rope_pos_start, 50);
        assert_eq!(span.meta.prompt_ctx_tokens, 4);
        assert_eq!(span.meta.num_anchors, 2);
        assert_eq!(span.meta.num_misses, 1);
        assert_eq!(
            span.tokens,
            vec![100, 101, 102, 103, 200, 201, 202, 203, 204, 205, 206, 207, 208, 209]
        );
        assert_eq!(span.flags[4], FLAG_ANCHOR | FLAG_LOW_AL_MISS);
        assert_eq!(span.round_al[4], 2);
        assert_eq!(span.flags[6], FLAG_ANCHOR | FLAG_THINKING | FLAG_NON_NEURAL);
        assert_eq!(span.round_al[6], 4);
        assert_eq!(span.flags[10], FLAG_ANCHOR | FLAG_THINKING);
        assert_eq!(span.round_al[10], 4);
    }

    #[test]
    fn prune_replay_dir_enforces_strict_byte_cap_evicting_oldest_first() {
        let dir = std::env::temp_dir().join(format!("ckdf2-prune-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).unwrap();
        for i in 0..4u64 {
            let p = dir.join(format!("{i}.df2span"));
            std::fs::write(&p, vec![i as u8; 1024]).unwrap();
            std::thread::sleep(std::time::Duration::from_millis(15));
        }
        let (kept, total) = prune_replay_dir(&dir, 2048);
        assert_eq!(kept, 2);
        assert_eq!(total, 2048);
        assert!(!dir.join("0.df2span").exists());
        assert!(!dir.join("1.df2span").exists());
        assert!(dir.join("2.df2span").exists());
        assert!(dir.join("3.df2span").exists());
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn sanitize_repo_slug_and_recursive_prune_work_across_buckets() {
        assert_eq!(
            sanitize_repo_slug("My Repo/Sub!"),
            Some("my-repo-sub".to_string())
        );
        assert_eq!(sanitize_repo_slug("   ///  "), None);

        let dir = std::env::temp_dir().join(format!("ckdf2-nested-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        let r1 = dir.join("repos").join("alpha");
        let r2 = dir.join("repos").join("beta");
        std::fs::create_dir_all(&r1).unwrap();
        std::fs::create_dir_all(&r2).unwrap();
        std::fs::write(dir.join("legacy.df2span"), vec![0u8; 1024]).unwrap();
        std::thread::sleep(std::time::Duration::from_millis(15));
        std::fs::write(r1.join("a1.df2span"), vec![1u8; 1024]).unwrap();
        std::thread::sleep(std::time::Duration::from_millis(15));
        std::fs::write(r2.join("b1.df2span"), vec![2u8; 1024]).unwrap();
        let (kept, total) = prune_replay_dir(&dir, 2048);
        assert_eq!(kept, 2);
        assert_eq!(total, 2048);
        assert!(!dir.join("legacy.df2span").exists());
        assert!(r1.join("a1.df2span").exists());
        assert!(r2.join("b1.df2span").exists());
        let _ = std::fs::remove_dir_all(&dir);
    }
}
