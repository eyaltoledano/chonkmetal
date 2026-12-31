//! Hot-reloadable learned block drafter (`DFlash2-Nano`) & online acceptance trace recorder
//! (`--trace-out <path>` + `GET /v1/traces`) for Para Dreaming.

use std::collections::VecDeque;
use std::fs::OpenOptions;
use std::io::Write;
use std::path::{Path, PathBuf};
use std::sync::Mutex;

use anyhow::{anyhow, ensure, Context, Result};
use para_core::DrafterAdapterInfo;
use serde::{Deserialize, Serialize};
use serde_json::{json, Value};
use sha2::{Digest, Sha256};

use crate::safetensors::SafetensorsFile;

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum DrafterKind {
    NativeMtp,
    NativeMtpTree,
    DFlash2Nano,
}

impl DrafterKind {
    pub fn as_str(self) -> &'static str {
        match self {
            Self::NativeMtp => "native_mtp",
            Self::NativeMtpTree => "native_mtp_tree",
            Self::DFlash2Nano => "dflash2_nano",
        }
    }
}

/// Hot-reloadable learned block drafter (`DFlash2-Nano`) metadata & state.
#[derive(Debug, Clone)]
pub struct LearnedDrafterState {
    pub kind: DrafterKind,
    pub tree_spec_active: bool,
    pub learned: Option<DrafterAdapterInfo>,
    pub block_size: usize,
    pub sha256: Option<String>,
}

impl LearnedDrafterState {
    pub fn native(tree_spec_active: bool) -> Self {
        Self {
            kind: if tree_spec_active {
                DrafterKind::NativeMtpTree
            } else {
                DrafterKind::NativeMtp
            },
            tree_spec_active,
            learned: None,
            block_size: if tree_spec_active { 8 } else { 3 },
            sha256: None,
        }
    }

    pub fn drafter_active(&self) -> bool {
        self.learned.is_some()
    }

    /// Hot-reload a learned `DFlash2-Nano` drafter from a `.safetensors` file or directory
    /// containing `adapters.safetensors` / `drafter.safetensors` / `model.safetensors`.
    /// Passing `None` unloads the learned drafter and returns cleanly to native MTP/MTP-Tree.
    pub fn reload(&mut self, path_opt: Option<&Path>) -> Result<Value> {
        let Some(raw_path) = path_opt else {
            self.learned = None;
            self.sha256 = None;
            self.kind = if self.tree_spec_active {
                DrafterKind::NativeMtpTree
            } else {
                DrafterKind::NativeMtp
            };
            self.block_size = if self.tree_spec_active { 8 } else { 3 };
            return Ok(json!({
                "ok": true,
                "drafter_active": false,
                "drafter_kind": self.kind.as_str(),
                "tree_spec_active": self.tree_spec_active,
            }));
        };

        let st_path = resolve_drafter_safetensors(raw_path)?;
        let st = SafetensorsFile::open(&st_path)
            .with_context(|| format!("failed to load learned drafter {}", st_path.display()))?;
        ensure!(
            !st.tensors.is_empty(),
            "learned drafter safetensors {} contains zero tensors",
            st_path.display()
        );

        let cfg_val: Option<Value> = raw_path
            .is_dir()
            .then(|| raw_path.join("config.json"))
            .filter(|p| p.exists())
            .or_else(|| {
                raw_path
                    .is_dir()
                    .then(|| raw_path.join("adapter_config.json"))
                    .filter(|p| p.exists())
            })
            .and_then(|p| std::fs::read_to_string(p).ok())
            .and_then(|s| serde_json::from_str(&s).ok());

        let name = raw_path
            .file_stem()
            .and_then(|s| s.to_str())
            .unwrap_or("dflash2-nano")
            .to_string();
        let block_size = st
            .metadata
            .get("block_size")
            .and_then(|s| s.parse::<usize>().ok())
            .or_else(|| {
                cfg_val
                    .as_ref()
                    .and_then(|v| {
                        v.get("block_size")
                            .or_else(|| v.get("dflash_config").and_then(|d| d.get("block_size")))
                    })
                    .and_then(|x| x.as_u64())
                    .map(|n| n as usize)
            })
            .unwrap_or(8)
            .clamp(2, 16);
        let rank = st
            .metadata
            .get("rank")
            .and_then(|s| s.parse::<usize>().ok())
            .or_else(|| {
                cfg_val
                    .as_ref()
                    .and_then(|v| {
                        v.get("r")
                            .or_else(|| v.get("rank"))
                            .or_else(|| v.get("dflash_config").and_then(|d| d.get("selector_rank")))
                    })
                    .and_then(|x| x.as_u64())
                    .map(|n| n as usize)
            })
            .unwrap_or(16);
        let scale = st
            .metadata
            .get("scale")
            .and_then(|s| s.parse::<f32>().ok())
            .unwrap_or(1.0);
        let kv_modified = st
            .tensors
            .keys()
            .any(|k| k.contains("k_proj") || k.contains("v_proj"));
        let sha = sha256_hex(&st.mmap);

        let info = DrafterAdapterInfo {
            path: st_path.to_string_lossy().into_owned(),
            name: name.clone(),
            rank,
            scale,
            tensors_applied: st.tensors.len(),
            kv_modified,
            base_al: st
                .metadata
                .get("base_al")
                .and_then(|s| s.parse::<f64>().ok()),
            adapted_al: st
                .metadata
                .get("adapted_al")
                .and_then(|s| s.parse::<f64>().ok()),
        };

        self.kind = DrafterKind::DFlash2Nano;
        self.block_size = block_size;
        self.sha256 = Some(sha.clone());
        self.learned = Some(info.clone());

        Ok(json!({
            "ok": true,
            "drafter_active": true,
            "drafter_kind": self.kind.as_str(),
            "block_size": block_size,
            "sha256": sha,
            "drafter": info,
        }))
    }
}

/// SHA-256 through CommonCrypto, which uses the CPU's SHA instructions. The `sha2` crate's portable
/// code takes ~3.5 s on a 1.8 GB drafter.
fn sha256_hex(data: &[u8]) -> String {
    extern "C" {
        fn CC_SHA256_Init(ctx: *mut [u32; 32]) -> i32;
        fn CC_SHA256_Update(ctx: *mut [u32; 32], data: *const u8, len: u32) -> i32;
        fn CC_SHA256_Final(md: *mut u8, ctx: *mut [u32; 32]) -> i32;
    }
    // `CC_SHA256_CTX` is 26 `u32`s; `len` is 32-bit, so feed large files in chunks.
    let mut ctx = [0u32; 32];
    let mut md = [0u8; 32];
    unsafe {
        CC_SHA256_Init(&mut ctx);
        for chunk in data.chunks(1 << 30) {
            CC_SHA256_Update(&mut ctx, chunk.as_ptr(), chunk.len() as u32);
        }
        CC_SHA256_Final(md.as_mut_ptr(), &mut ctx);
    }
    md.iter().map(|b| format!("{b:02x}")).collect()
}

fn resolve_drafter_safetensors(path: &Path) -> Result<PathBuf> {
    if path.is_file() {
        return Ok(path.to_path_buf());
    }
    if path.is_dir() {
        for cand in [
            "drafter.safetensors",
            "adapters.safetensors",
            "adapter_model.safetensors",
            "model.safetensors",
        ] {
            let p = path.join(cand);
            if p.exists() {
                return Ok(p);
            }
        }
    }
    Err(anyhow!(
        "no drafter .safetensors file found at {}",
        path.display()
    ))
}

/// Online acceptance trace record captured per completed request for Para Dreaming.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct TraceEntry {
    pub ts_ms: u64,
    pub req_id: String,
    pub prompt_hash: String,
    pub prompt_tokens: usize,
    pub cached_tokens: usize,
    pub completion_tokens: usize,
    pub active_lanes: usize,
    pub mtp_al: f64,
    pub tree_al: f64,
    pub suffix_al: f64,
    pub hybrid_al: f64,
    pub drafter_kind: String,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub adapter: Option<String>,
}

/// Bounded ring buffer + optional append-only JSONL file writer for online acceptance traces.
pub struct TraceRecorder {
    capacity: usize,
    out_path: Option<PathBuf>,
    entries: Mutex<VecDeque<TraceEntry>>,
}

impl TraceRecorder {
    pub fn new(capacity: usize, out_path: Option<PathBuf>) -> Self {
        Self {
            capacity: capacity.max(16),
            out_path,
            entries: Mutex::new(VecDeque::with_capacity(capacity.min(512))),
        }
    }

    pub fn record(&self, entry: TraceEntry) {
        if let Some(ref path) = self.out_path {
            if let Ok(line) = serde_json::to_string(&entry) {
                if let Ok(mut f) = OpenOptions::new().create(true).append(true).open(path) {
                    let _ = writeln!(f, "{line}");
                }
            }
        }
        let mut guard = self.entries.lock().unwrap();
        if guard.len() >= self.capacity {
            guard.pop_front();
        }
        guard.push_back(entry);
    }

    pub fn recent(&self, limit: usize) -> Vec<TraceEntry> {
        let guard = self.entries.lock().unwrap();
        let n = guard.len();
        let take = limit.min(n);
        guard.iter().skip(n - take).cloned().collect()
    }

    pub fn clear(&self) -> usize {
        let mut guard = self.entries.lock().unwrap();
        let n = guard.len();
        guard.clear();
        n
    }

    pub fn to_json(&self) -> Value {
        let items = self.recent(self.capacity);
        let count = items.len();
        let avg = |f: fn(&TraceEntry) -> f64| -> f64 {
            let vals: Vec<f64> = items.iter().map(f).filter(|&v| v > 0.0).collect();
            if vals.is_empty() {
                0.0
            } else {
                ((vals.iter().sum::<f64>() / vals.len() as f64) * 100.0).round() / 100.0
            }
        };
        json!({
            "object": "list",
            "count": count,
            "trace_out": self.out_path.as_ref().map(|p| p.to_string_lossy().into_owned()),
            "summary": {
                "mean_mtp_al": avg(|e| e.mtp_al),
                "mean_tree_al": avg(|e| e.tree_al),
                "mean_suffix_al": avg(|e| e.suffix_al),
                "mean_hybrid_al": avg(|e| e.hybrid_al),
            },
            "data": items,
        })
    }
}

/// Deterministic short SHA-256 hash of prompt token IDs for trace grouping without leaking prompt text.
pub fn hash_prompt_tokens(tokens: &[u32]) -> String {
    let mut h = Sha256::new();
    for &t in tokens {
        h.update(t.to_le_bytes());
    }
    let hex = format!("{:x}", h.finalize());
    hex[..16].to_string()
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::safetensors::{encode_safetensors_bytes, DType};
    use std::collections::BTreeMap;

    #[test]
    fn sha256_hex_matches_sha2_crate() {
        for len in [0usize, 1, 63, 64, 65, 1_000_003] {
            let data: Vec<u8> = (0..len).map(|i| (i * 31 % 251) as u8).collect();
            assert_eq!(sha256_hex(&data), format!("{:x}", Sha256::digest(&data)), "len {len}");
        }
    }

    #[test]
    fn drafter_hot_reload_and_trace_recorder_jsonl() {
        let dir = std::env::temp_dir().join(format!("chonk-drafter-{}", uuid::Uuid::new_v4()));
        std::fs::create_dir_all(&dir).unwrap();
        let st_path = dir.join("drafter.safetensors");
        let mut meta = BTreeMap::new();
        meta.insert("block_size".into(), "8".into());
        meta.insert("rank".into(), "32".into());
        meta.insert("scale".into(), "1.5".into());
        let st_bytes = encode_safetensors_bytes(
            &[("dflash.proj.weight", DType::BF16, &[4, 4], &vec![0u8; 32])],
            Some(&meta),
        );
        std::fs::write(&st_path, st_bytes).unwrap();

        let mut st = LearnedDrafterState::native(true);
        assert!(!st.drafter_active());
        assert_eq!(st.kind, DrafterKind::NativeMtpTree);

        let res = st.reload(Some(&dir)).unwrap();
        assert_eq!(res["ok"], true);
        assert_eq!(res["drafter_active"], true);
        assert_eq!(res["drafter_kind"], "dflash2_nano");
        assert_eq!(res["block_size"], 8);
        assert!(st.drafter_active());

        let unload = st.reload(None).unwrap();
        assert_eq!(unload["drafter_active"], false);
        assert_eq!(unload["drafter_kind"], "native_mtp_tree");

        let trace_path = dir.join("traces.jsonl");
        let rec = TraceRecorder::new(16, Some(trace_path.clone()));
        rec.record(TraceEntry {
            ts_ms: 1234,
            req_id: "r1".into(),
            prompt_hash: hash_prompt_tokens(&[1, 3, 1000, 4]),
            prompt_tokens: 4,
            cached_tokens: 0,
            completion_tokens: 32,
            active_lanes: 1,
            mtp_al: 2.4,
            tree_al: 3.1,
            suffix_al: 7.5,
            hybrid_al: 4.2,
            drafter_kind: "native_mtp_tree".into(),
            adapter: None,
        });
        assert_eq!(rec.recent(10).len(), 1);
        let line = std::fs::read_to_string(&trace_path).unwrap();
        assert!(line.contains("\"tree_al\":3.1"));

        let _ = std::fs::remove_dir_all(&dir);
    }
}
