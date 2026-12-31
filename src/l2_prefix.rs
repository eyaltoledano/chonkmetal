//! Disk-backed L2 prefix cache for `chonkmetal` (`~/.cache/chonkmetal/l2_prefix/*.ckl2`).
//!
//! Persists exact per-slot inference state (32 GDP recurrent conv/SSM states, paged trunk DSA KV +
//! indexer pages, optional MTP pages, and DFlash2 KV rings) keyed by exact `(model_sig, token_ids)`.
//!
//! On cold session startup (e.g. a brand-new `para` session sharing the ~6K-token system prompt +
//! tool schema) or after a 4-lane batch evicts RAM slots, restoring a capsule from Apple Silicon SSD
//! takes ~40 to 120 ms instead of 8 to 30 seconds of cold GPU prefill.

use std::collections::HashMap;
use std::fs;
use std::io::{Read, Write};
use std::path::{Path, PathBuf};
use std::time::{SystemTime, UNIX_EPOCH};

use anyhow::{bail, ensure, Context, Result};
use serde::{Deserialize, Serialize};
use sha2::{Digest, Sha256};

pub const L2_MAGIC: &[u8; 8] = b"CKL2P001";
pub const MIN_L2_TOKENS: usize = 512;
pub const MAX_L2_TOKENS: usize = 32_768;
pub const DEFAULT_L2_MAX_BYTES: u64 = 4 * 1024 * 1024 * 1024; // 4 GiB LRU cap

#[derive(Clone, Debug, Serialize, Deserialize, PartialEq, Eq)]
pub struct L2CapsuleMeta {
    pub version: u32,
    pub model_sig: String,
    pub prompt_tokens: Vec<u32>,
    pub seq_len: usize,
    pub num_gdp: usize,
    pub conv_slot_bytes: usize,
    pub ssm_slot_bytes: usize,
    pub num_trunk_pages: usize,
    pub kv_page_bytes: usize,
    pub idx_page_bytes: usize,
    pub num_mtp_pages: usize,
    pub mtp_seq_len: usize,
    pub has_mtp_last_hidden: bool,
    pub hidden_bytes: usize,
    pub has_dflash2: bool,
    pub df2_from: usize,
    pub df2_end: usize,
    pub df2_kv_width: usize,
    pub df2_layer_spans: Vec<usize>,
    pub created_ms: u64,
}

impl L2CapsuleMeta {
    /// Exact total binary payload size in bytes expected after the padded JSON header.
    pub fn payload_bytes(&self) -> Result<usize> {
        let mut total: usize = 0;
        let add = |acc: &mut usize, n: usize| -> Result<()> {
            *acc = acc
                .checked_add(n)
                .ok_or_else(|| anyhow::anyhow!("L2 payload byte size overflow"))?;
            Ok(())
        };
        let gdp_pair = self
            .conv_slot_bytes
            .checked_add(self.ssm_slot_bytes)
            .ok_or_else(|| anyhow::anyhow!("L2 GDP size overflow"))?;
        add(&mut total, self.num_gdp.checked_mul(gdp_pair).ok_or_else(|| anyhow::anyhow!("L2 GDP overflow"))?)?;
        let page_triplet = self
            .kv_page_bytes
            .checked_mul(2)
            .and_then(|v| v.checked_add(self.idx_page_bytes))
            .ok_or_else(|| anyhow::anyhow!("L2 page size overflow"))?;
        add(&mut total, self.num_trunk_pages.checked_mul(page_triplet).ok_or_else(|| anyhow::anyhow!("L2 trunk overflow"))?)?;
        add(&mut total, self.num_mtp_pages.checked_mul(page_triplet).ok_or_else(|| anyhow::anyhow!("L2 mtp overflow"))?)?;
        if self.has_mtp_last_hidden {
            add(&mut total, self.hidden_bytes)?;
        }
        if self.has_dflash2 {
            let row_bytes = self
                .df2_kv_width
                .checked_mul(2)
                .ok_or_else(|| anyhow::anyhow!("L2 df2 row overflow"))?;
            for &cnt in &self.df2_layer_spans {
                let kv_layer = cnt
                    .checked_mul(row_bytes)
                    .and_then(|v| v.checked_mul(2))
                    .ok_or_else(|| anyhow::anyhow!("L2 df2 layer overflow"))?;
                add(&mut total, kv_layer)?;
            }
        }
        Ok(total)
    }
}

pub fn default_l2_dir() -> PathBuf {
    if let Ok(custom) = std::env::var("CHONKMETAL_L2_DIR") {
        let t = custom.trim();
        if !t.is_empty() {
            return PathBuf::from(t);
        }
    }
    let home = std::env::var("HOME").unwrap_or_else(|_| "/tmp".to_string());
    PathBuf::from(home)
        .join(".cache")
        .join("chonkmetal")
        .join("l2_prefix")
}

pub fn l2_enabled() -> bool {
    std::env::var("CHONKMETAL_NO_L2")
        .ok()
        .map_or(true, |v| !(v == "1" || v.eq_ignore_ascii_case("true")))
}

pub fn configured_l2_max_bytes() -> u64 {
    std::env::var("CHONKMETAL_L2_MAX_GB")
        .ok()
        .and_then(|s| s.parse::<u64>().ok())
        .map(|gb| gb.clamp(1, 32) * 1024 * 1024 * 1024)
        .unwrap_or(DEFAULT_L2_MAX_BYTES)
}

/// Deterministic SHA-256 hex digest identifying `(model_sig, prompt_tokens)` for capsule filenames.
pub fn capsule_key(model_sig: &str, prompt_tokens: &[u32]) -> String {
    let mut h = Sha256::new();
    h.update(L2_MAGIC);
    h.update(model_sig.as_bytes());
    h.update(&(prompt_tokens.len() as u64).to_le_bytes());
    for &t in prompt_tokens {
        h.update(&t.to_le_bytes());
    }
    let digest = h.finalize();
    let mut hex = String::with_capacity(32);
    for b in &digest[..16] {
        use std::fmt::Write as _;
        let _ = write!(&mut hex, "{b:02x}");
    }
    hex
}

/// Signature of capsules whose state was computed under a LoRA blend. Adapters change hidden states,
/// so these capsules may serve neither the base model nor any other blend.
pub fn adapter_signature(model_sig: &str, blend_digest: &str) -> String {
    format!("{model_sig}+lora:{blend_digest}")
}

pub fn encode_capsule_header(meta: &L2CapsuleMeta) -> Result<Vec<u8>> {
    let meta_bytes = serde_json::to_vec(meta)?;
    let pad = (8 - ((12 + meta_bytes.len()) % 8)) % 8;
    let mut out = Vec::with_capacity(12 + meta_bytes.len() + pad);
    out.extend_from_slice(L2_MAGIC);
    out.extend_from_slice(&(meta_bytes.len() as u32).to_le_bytes());
    out.extend_from_slice(&meta_bytes);
    out.resize(out.len() + pad, 0);
    Ok(out)
}

/// Read only the metadata header of a `.ckl2` file (fast startup index scan).
pub fn read_capsule_meta(path: &Path) -> Result<(L2CapsuleMeta, usize)> {
    let mut f = fs::File::open(path).with_context(|| format!("open L2 capsule {}", path.display()))?;
    let mut prefix = [0u8; 12];
    f.read_exact(&mut prefix)?;
    ensure!(&prefix[0..8] == L2_MAGIC, "invalid L2 capsule magic");
    let meta_len = u32::from_le_bytes([prefix[8], prefix[9], prefix[10], prefix[11]]) as usize;
    ensure!(meta_len > 0 && meta_len <= 16 * 1024 * 1024, "invalid L2 header length {meta_len}");
    let mut meta_buf = vec![0u8; meta_len];
    f.read_exact(&mut meta_buf)?;
    let meta: L2CapsuleMeta = serde_json::from_slice(&meta_buf)?;
    ensure!(meta.version == 1, "unsupported L2 capsule version {}", meta.version);
    ensure!(
        meta.prompt_tokens.len() == meta.seq_len,
        "L2 capsule prompt_tokens len {} != seq_len {}",
        meta.prompt_tokens.len(),
        meta.seq_len
    );
    let mut payload_off = 12 + meta_len;
    payload_off += (8 - (payload_off % 8)) % 8;
    Ok((meta, payload_off))
}

/// Read full `.ckl2` capsule header + raw payload bytes, validating exact expected byte length.
pub fn read_capsule_file(path: &Path) -> Result<(L2CapsuleMeta, Vec<u8>)> {
    let raw = fs::read(path).with_context(|| format!("read L2 capsule {}", path.display()))?;
    ensure!(raw.len() >= 12, "L2 capsule too short");
    ensure!(&raw[0..8] == L2_MAGIC, "invalid L2 capsule magic");
    let meta_len = u32::from_le_bytes([raw[8], raw[9], raw[10], raw[11]]) as usize;
    ensure!(raw.len() >= 12 + meta_len, "truncated L2 capsule metadata");
    let meta: L2CapsuleMeta = serde_json::from_slice(&raw[12..12 + meta_len])?;
    ensure!(meta.version == 1, "unsupported L2 capsule version {}", meta.version);
    let mut off = 12 + meta_len;
    off += (8 - (off % 8)) % 8;
    let expected = meta.payload_bytes()?;
    if raw.len() != off + expected {
        bail!(
            "L2 capsule size mismatch: got {} payload bytes, expected {}",
            raw.len().saturating_sub(off),
            expected
        );
    }
    Ok((meta, raw[off..].to_vec()))
}

/// Atomically write a `.ckl2` capsule (`write tmp -> rename`) so interrupts never leave partial files.
pub fn write_capsule_atomic(path: &Path, meta: &L2CapsuleMeta, payload: &[u8]) -> Result<u64> {
    let expected = meta.payload_bytes()?;
    ensure!(
        payload.len() == expected,
        "L2 payload length {} != expected {}",
        payload.len(),
        expected
    );
    if let Some(parent) = path.parent() {
        fs::create_dir_all(parent)?;
    }
    let header = encode_capsule_header(meta)?;
    let tmp = path.with_extension(format!("ckl2.tmp.{}", std::process::id()));
    {
        let mut f = fs::File::create(&tmp)?;
        f.write_all(&header)?;
        f.write_all(payload)?;
        f.flush()?;
    }
    fs::rename(&tmp, path)?;
    Ok((header.len() + payload.len()) as u64)
}

#[derive(Clone, Debug)]
pub struct L2IndexEntry {
    pub key: String,
    pub path: PathBuf,
    pub model_sig: String,
    pub prompt_tokens: Vec<u32>,
    pub file_bytes: u64,
}

/// Lightweight in-memory directory index of `.ckl2` capsules on disk (only headers kept in RAM).
pub struct L2PrefixIndex {
    dir: PathBuf,
    max_bytes: u64,
    enabled: bool,
    entries: HashMap<String, L2IndexEntry>,
}

impl L2PrefixIndex {
    pub fn open(dir: PathBuf, max_bytes: u64, enabled: bool) -> Self {
        let mut idx = Self {
            dir,
            max_bytes,
            enabled,
            entries: HashMap::new(),
        };
        if enabled {
            idx.scan();
        }
        idx
    }

    pub fn disabled() -> Self {
        Self {
            dir: PathBuf::new(),
            max_bytes: 0,
            enabled: false,
            entries: HashMap::new(),
        }
    }

    pub fn is_enabled(&self) -> bool {
        self.enabled
    }

    pub fn len(&self) -> usize {
        self.entries.len()
    }

    pub fn is_empty(&self) -> bool {
        self.entries.is_empty()
    }

    pub fn dir(&self) -> &Path {
        &self.dir
    }

    pub fn remove_key(&mut self, key: &str) {
        self.entries.remove(key);
    }

    /// Mark a capsule as just used, so `prune_lru` removes idle capsules first.
    pub fn touch(&self, key: &str) {
        if let Some(e) = self.entries.get(key) {
            let _ = fs::File::options()
                .append(true)
                .open(&e.path)
                .and_then(|f| f.set_modified(SystemTime::now()));
        }
    }

    pub fn has_exact(&self, model_sig: &str, prompt_tokens: &[u32]) -> bool {
        if !self.enabled {
            return false;
        }
        let key = capsule_key(model_sig, prompt_tokens);
        self.entries
            .get(&key)
            .is_some_and(|e| e.model_sig == model_sig && e.prompt_tokens == prompt_tokens)
    }

    /// Scan `self.dir` for valid `.ckl2` capsules and enforce the LRU byte cap.
    pub fn scan(&mut self) {
        self.entries.clear();
        if !self.enabled || !self.dir.exists() {
            return;
        }
        let Ok(rd) = fs::read_dir(&self.dir) else {
            return;
        };
        for entry in rd.flatten() {
            let p = entry.path();
            if p.extension().and_then(|e| e.to_str()) != Some("ckl2") {
                continue;
            }
            let Ok(md) = entry.metadata() else {
                continue;
            };
            let Ok((meta, payload_off)) = read_capsule_meta(&p) else {
                continue;
            };
            let Ok(expected) = meta.payload_bytes() else {
                continue;
            };
            if md.len() != (payload_off + expected) as u64 {
                continue;
            }
            let key = capsule_key(&meta.model_sig, &meta.prompt_tokens);
            self.entries.insert(
                key.clone(),
                L2IndexEntry {
                    key,
                    path: p,
                    model_sig: meta.model_sig,
                    prompt_tokens: meta.prompt_tokens,
                    file_bytes: md.len(),
                },
            );
        }
        self.prune_lru();
    }

    /// Find the longest L2 capsule matching `model_sig` whose `prompt_tokens` is a strict prefix
    /// of `query_tokens` (`entry.len < query_tokens.len()`).
    pub fn find_longest_prefix(&self, model_sig: &str, query_tokens: &[u32]) -> Option<L2IndexEntry> {
        self.longest_match(model_sig, query_tokens, query_tokens.len().saturating_sub(1))
    }

    /// Like [`Self::find_longest_prefix`], but a capsule of the whole query counts too. For callers
    /// that need the state after `query_tokens` and not its logits, which capsules do not hold.
    pub fn find_longest_prefix_or_exact(
        &self,
        model_sig: &str,
        query_tokens: &[u32],
    ) -> Option<L2IndexEntry> {
        self.longest_match(model_sig, query_tokens, query_tokens.len())
    }

    fn longest_match(&self, model_sig: &str, query_tokens: &[u32], max_len: usize) -> Option<L2IndexEntry> {
        if !self.enabled || max_len < MIN_L2_TOKENS {
            return None;
        }
        let mut best: Option<&L2IndexEntry> = None;
        for e in self.entries.values() {
            if e.model_sig != model_sig {
                continue;
            }
            let n = e.prompt_tokens.len();
            if n == 0 || n > max_len {
                continue;
            }
            if best.is_some_and(|b| n <= b.prompt_tokens.len()) {
                continue;
            }
            if query_tokens[..n] == e.prompt_tokens[..] {
                best = Some(e);
            }
        }
        best.cloned()
    }

    /// Read the capsule behind `hit`. If the file is gone, damaged or holds another prefix, forget
    /// the entry and return `None`: the caller prefills, and the next save rewrites the file.
    pub fn load(&mut self, hit: &L2IndexEntry) -> Option<(L2CapsuleMeta, Vec<u8>)> {
        let loaded = read_capsule_file(&hit.path).ok().filter(|(meta, _)| {
            meta.model_sig == hit.model_sig
                && meta.prompt_tokens == hit.prompt_tokens
                && meta.seq_len == hit.prompt_tokens.len()
        });
        if loaded.is_none() {
            self.remove_key(&hit.key);
        }
        loaded
    }

    pub fn save_capsule(&mut self, meta: L2CapsuleMeta, payload: &[u8]) -> Result<PathBuf> {
        ensure!(self.enabled, "L2 prefix cache is disabled");
        let key = capsule_key(&meta.model_sig, &meta.prompt_tokens);
        let path = self.dir.join(format!("{key}.ckl2"));
        let bytes = write_capsule_atomic(&path, &meta, payload)?;
        self.entries.insert(
            key.clone(),
            L2IndexEntry {
                key,
                path: path.clone(),
                model_sig: meta.model_sig,
                prompt_tokens: meta.prompt_tokens,
                file_bytes: bytes,
            },
        );
        self.prune_lru();
        Ok(path)
    }

    pub fn prune_lru(&mut self) {
        if !self.enabled || self.max_bytes == 0 {
            return;
        }
        let mut items: Vec<(String, PathBuf, u64, SystemTime)> = self
            .entries
            .values()
            .map(|e| {
                let mt = fs::metadata(&e.path)
                    .and_then(|m| m.modified())
                    .unwrap_or(UNIX_EPOCH);
                (e.key.clone(), e.path.clone(), e.file_bytes, mt)
            })
            .collect();
        items.sort_by_key(|(_, _, _, t)| *t);
        let mut total: u64 = items.iter().map(|(_, _, b, _)| *b).sum();
        for (key, path, bytes, _) in items {
            if total <= self.max_bytes {
                break;
            }
            let _ = fs::remove_file(&path);
            self.entries.remove(&key);
            total = total.saturating_sub(bytes);
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn sample_meta(sig: &str, toks: Vec<u32>) -> L2CapsuleMeta {
        let seq_len = toks.len();
        L2CapsuleMeta {
            version: 1,
            model_sig: sig.to_string(),
            prompt_tokens: toks,
            seq_len,
            num_gdp: 2,
            conv_slot_bytes: 16,
            ssm_slot_bytes: 32,
            num_trunk_pages: 2,
            kv_page_bytes: 64,
            idx_page_bytes: 32,
            num_mtp_pages: 0,
            mtp_seq_len: 0,
            has_mtp_last_hidden: false,
            hidden_bytes: 0,
            has_dflash2: true,
            df2_from: 0,
            df2_end: seq_len,
            df2_kv_width: 8,
            df2_layer_spans: vec![4, 4],
            created_ms: 1234,
        }
    }

    #[test]
    fn capsule_roundtrip_prefix_match_and_lru_eviction() {
        let dir = std::env::temp_dir().join(format!("chonk_l2_test_{}", uuid::Uuid::new_v4()));
        let mut idx = L2PrefixIndex::open(dir.clone(), 1024 * 1024, true);

        let toks_short: Vec<u32> = (10..610).collect();
        let meta_short = sample_meta("sig-a", toks_short.clone());
        let pay_short = vec![0xABu8; meta_short.payload_bytes().unwrap()];
        idx.save_capsule(meta_short.clone(), &pay_short).unwrap();

        let toks_long: Vec<u32> = (10..1110).collect();
        let meta_long = sample_meta("sig-a", toks_long.clone());
        let pay_long = vec![0xCDu8; meta_long.payload_bytes().unwrap()];
        idx.save_capsule(meta_long.clone(), &pay_long).unwrap();

        let meta_other = sample_meta("sig-b", toks_long.clone());
        let pay_other = vec![0xEEu8; meta_other.payload_bytes().unwrap()];
        idx.save_capsule(meta_other, &pay_other).unwrap();

        // Reload index from disk to verify header-only startup scan
        let reloaded = L2PrefixIndex::open(dir.clone(), 1024 * 1024, true);
        assert_eq!(reloaded.len(), 3);

        // Query extending `toks_long` picks longest matching prefix for `sig-a`
        let mut q = toks_long.clone();
        q.extend_from_slice(&[9991, 9992]);
        let hit = reloaded.find_longest_prefix("sig-a", &q).unwrap();
        assert_eq!(hit.prompt_tokens.len(), 1100);
        let (dec_meta, dec_pay) = read_capsule_file(&hit.path).unwrap();
        assert_eq!(dec_meta, meta_long);
        assert_eq!(dec_pay, pay_long);

        // Exact equal-length query must not return a non-strict prefix
        assert_eq!(
            reloaded.find_longest_prefix("sig-a", &toks_long).unwrap().prompt_tokens.len(),
            600
        );
        // Unknown model signature never hits
        assert!(reloaded.find_longest_prefix("sig-unknown", &q).is_none());

        // Tight LRU cap prunes older capsules cleanly
        let tiny = L2PrefixIndex::open(dir.clone(), 1, true);
        assert_eq!(tiny.len(), 0);
        let _ = fs::remove_dir_all(&dir);
    }

    fn save_sig(idx: &mut L2PrefixIndex, sig: &str, toks: &[u32]) -> String {
        let meta = sample_meta(sig, toks.to_vec());
        let payload = vec![1u8; meta.payload_bytes().unwrap()];
        idx.save_capsule(meta, &payload).unwrap();
        capsule_key(sig, toks)
    }

    #[test]
    fn adapter_capsules_serve_only_their_own_blend() {
        let dir = std::env::temp_dir().join(format!("chonk_l2_lora_{}", uuid::Uuid::new_v4()));
        let mut idx = L2PrefixIndex::open(dir.clone(), 1 << 20, true);
        let (a, b) = (adapter_signature("m", "aa"), adapter_signature("m", "bb"));
        let toks: Vec<u32> = (0..900).collect();
        let query: Vec<u32> = (0..1000).collect();
        save_sig(&mut idx, &a, &toks);
        for foreign in ["m", b.as_str()] {
            assert!(idx.find_longest_prefix(foreign, &query).is_none());
            assert!(!idx.has_exact(foreign, &toks));
        }
        // The same tokens under the base model are a separate file, and both survive a restart.
        save_sig(&mut idx, "m", &toks[..700]);
        let idx = L2PrefixIndex::open(dir.clone(), 1 << 20, true);
        assert_eq!(idx.find_longest_prefix(&a, &query).unwrap().prompt_tokens.len(), 900);
        assert_eq!(idx.find_longest_prefix("m", &query).unwrap().prompt_tokens.len(), 700);
        assert!(idx.find_longest_prefix(&b, &query).is_none());
        let _ = fs::remove_dir_all(&dir);
    }

    fn save_toks(idx: &mut L2PrefixIndex, toks: &[u32]) -> PathBuf {
        let meta = sample_meta("sig", toks.to_vec());
        let payload = vec![7u8; meta.payload_bytes().unwrap()];
        idx.save_capsule(meta, &payload).unwrap()
    }

    #[test]
    fn exact_lookup_adds_only_the_capsule_of_the_whole_query() {
        let dir = std::env::temp_dir().join(format!("chonk_l2_test_{}", uuid::Uuid::new_v4()));
        let mut idx = L2PrefixIndex::open(dir.clone(), 1024 * 1024, true);
        let toks: Vec<u32> = (0..3_000).collect();
        save_toks(&mut idx, &toks[..MIN_L2_TOKENS]);
        save_toks(&mut idx, &toks[..2_000]);
        let strict = |q: &[u32]| idx.find_longest_prefix("sig", q).map(|e| e.prompt_tokens.len());
        let exact =
            |q: &[u32]| idx.find_longest_prefix_or_exact("sig", q).map(|e| e.prompt_tokens.len());

        // Query longer than any capsule: both take the longest one.
        assert_eq!((strict(&toks), exact(&toks)), (Some(2_000), Some(2_000)));
        // Query equal to a capsule.
        assert_eq!((strict(&toks[..2_000]), exact(&toks[..2_000])), (Some(512), Some(2_000)));
        assert_eq!((strict(&toks[..512]), exact(&toks[..512])), (None, Some(512)));
        // A capsule longer than the query never counts, however well it starts.
        assert_eq!(exact(&toks[..1_999]), Some(512));
        assert_eq!(exact(&toks[..511]), None);
        // One different token inside the capsule is a miss.
        let mut other = toks.clone();
        other[1_000] = 9;
        assert_eq!(exact(&other), Some(512));
        assert!(idx.find_longest_prefix_or_exact("other-sig", &toks).is_none());

        let off = L2PrefixIndex::open(dir.clone(), 1024 * 1024, false);
        assert!(off.find_longest_prefix_or_exact("sig", &toks).is_none());
        let _ = fs::remove_dir_all(&dir);
    }

    #[test]
    fn a_used_capsule_outlives_an_idle_newer_one() {
        let dir = std::env::temp_dir().join(format!("chonk_l2_touch_{}", uuid::Uuid::new_v4()));
        let mut idx = L2PrefixIndex::open(dir.clone(), 1 << 20, true);
        let toks: Vec<u32> = (0..2000).collect();
        let used = save_sig(&mut idx, "m", &toks[..600]);
        let idle = save_sig(&mut idx, "m", &toks[..700]);
        for (key, age_s) in [(&used, 200), (&idle, 100)] {
            let f = fs::File::options().append(true).open(&idx.entries[key].path).unwrap();
            f.set_modified(SystemTime::now() - std::time::Duration::from_secs(age_s)).unwrap();
        }
        idx.touch(&used);
        idx.touch("unknown key is ignored");
        idx.max_bytes = idx.entries.values().map(|e| e.file_bytes).sum::<u64>() - 1;
        idx.prune_lru();
        assert!(idx.entries.contains_key(&used) && !idx.entries.contains_key(&idle));
        let _ = fs::remove_dir_all(&dir);
    }

    #[test]
    fn unusable_capsules_are_forgotten_and_the_next_save_repairs_them() {
        let dir = std::env::temp_dir().join(format!("chonk_l2_test_{}", uuid::Uuid::new_v4()));
        let mut idx = L2PrefixIndex::open(dir.clone(), 1024 * 1024, true);
        let toks: Vec<u32> = (0..2_000).collect();
        let query: Vec<u32> = (0..2_100).collect();
        let good = fs::read(save_toks(&mut idx, &toks)).unwrap();
        let mut bad_magic = good.clone();
        bad_magic[0] ^= 0xFF;
        let mut other_prefix = Vec::new();
        let mut meta = sample_meta("sig", toks.clone());
        meta.prompt_tokens[5] = 77;
        other_prefix.extend(encode_capsule_header(&meta).unwrap());
        other_prefix.extend(vec![7u8; meta.payload_bytes().unwrap()]);
        let damaged: [(&str, Option<&[u8]>); 6] = [
            ("vanished", None),
            ("empty", Some(&[])),
            ("header cut", Some(&good[..100])),
            ("payload cut", Some(&good[..good.len() / 2])),
            ("bad magic", Some(&bad_magic)),
            ("holds another prefix", Some(&other_prefix)),
        ];
        for (what, bytes) in damaged {
            let path = save_toks(&mut idx, &toks);
            match bytes {
                Some(b) => fs::write(&path, b).unwrap(),
                None => fs::remove_file(&path).unwrap(),
            }
            let hit = idx.find_longest_prefix_or_exact("sig", &query).unwrap();
            assert!(idx.load(&hit).is_none(), "{what}");
            assert!(!idx.has_exact("sig", &toks), "{what}: entry must be dropped");
            assert!(idx.find_longest_prefix_or_exact("sig", &query).is_none(), "{what}");
        }
        save_toks(&mut idx, &toks);
        let hit = idx.find_longest_prefix_or_exact("sig", &query).unwrap();
        let (meta, payload) = idx.load(&hit).unwrap();
        assert_eq!(meta.prompt_tokens, toks);
        assert_eq!(payload.len(), meta.payload_bytes().unwrap());
        assert!(idx.has_exact("sig", &toks), "a good capsule stays indexed");
        let _ = fs::remove_dir_all(&dir);
    }
}
