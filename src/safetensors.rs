//! Zero-copy `memmap2` sharded safetensors loader with optional Apple Silicon Metal
//! page-aligned `newBufferWithBytesNoCopy` wrapping.
//!
//! Pure CPU inspection (`SafetensorsIndex::open`, `tensor_bytes`, `read_f32_vec`, etc.)
//! never touches Metal and can be used safely without GPU access.

use std::collections::{BTreeMap, HashMap};
use std::ffi::c_void;
use std::fs::File;
use std::path::{Path, PathBuf};

use anyhow::{anyhow, ensure, Context, Result};
use half::{bf16, f16};
use memmap2::Mmap;
use serde::Deserialize;

use crate::metal::{Buffer, MetalContext};
use crate::shard_load::{open_direct, Dst, Segment, ShardLoad, Source, BLOCK_BYTES, WORKERS};

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum DType {
    F32,
    F16,
    BF16,
    U32,
    I32,
    U8,
    I64,
}

impl DType {
    pub fn parse(s: &str) -> Result<Self> {
        match s {
            "F32" => Ok(Self::F32),
            "F16" => Ok(Self::F16),
            "BF16" => Ok(Self::BF16),
            "U32" => Ok(Self::U32),
            "I32" => Ok(Self::I32),
            "U8" => Ok(Self::U8),
            "I64" => Ok(Self::I64),
            other => Err(anyhow!("unsupported safetensors dtype {other:?}")),
        }
    }

    pub fn elem_size(self) -> usize {
        match self {
            Self::U8 => 1,
            Self::F16 | Self::BF16 => 2,
            Self::F32 | Self::U32 | Self::I32 => 4,
            Self::I64 => 8,
        }
    }
}

#[derive(Debug, Clone)]
pub struct TensorInfo {
    /// Shard file index (Metal buffer index once `start_load_metal_aligned` has run).
    pub shard_idx: usize,
    pub dtype: DType,
    pub shape: Vec<usize>,
    /// Byte offset from start of the shard file, header included (from start of the Metal buffer
    /// once `start_load_metal_aligned` has run).
    pub file_offset: usize,
    pub nbytes: usize,
}

impl TensorInfo {
    pub fn numel(&self) -> usize {
        self.shape.iter().copied().product()
    }

    /// Reject a header whose byte range does not match its dtype and shape. Kernels size their
    /// reads from the shape, so a mismatch would have them read a neighbouring tensor.
    fn check_size(&self, name: &str) -> Result<()> {
        let want = self
            .shape
            .iter()
            .try_fold(self.dtype.elem_size(), |n, &d| n.checked_mul(d));
        ensure!(
            want == Some(self.nbytes),
            "corrupt header: tensor {name:?} has {} bytes, but {:?} {:?} needs {want:?}",
            self.nbytes,
            self.dtype,
            self.shape
        );
        Ok(())
    }
}

#[derive(Deserialize)]
struct RawTensorMeta {
    dtype: String,
    shape: Vec<usize>,
    data_offsets: [usize; 2],
}

#[derive(Deserialize)]
struct ShardedIndexJson {
    weight_map: HashMap<String, String>,
}

/// Single mmap'd `.safetensors` file (used directly for LoRA adapters and single-file fixtures).
pub struct SafetensorsFile {
    pub path: PathBuf,
    pub mmap: Mmap,
    pub metadata: HashMap<String, String>,
    pub tensors: BTreeMap<String, TensorInfo>,
}

impl SafetensorsFile {
    pub fn open(path: &Path) -> Result<Self> {
        let file =
            File::open(path).with_context(|| format!("failed to open {}", path.display()))?;
        let mmap = unsafe { Mmap::map(&file) }
            .with_context(|| format!("failed to mmap {}", path.display()))?;
        let (metadata, tensors) = parse_safetensors_header(&mmap, 0)
            .with_context(|| format!("failed to parse safetensors header {}", path.display()))?;
        Ok(Self {
            path: path.to_path_buf(),
            mmap,
            metadata,
            tensors,
        })
    }

    pub fn bytes(&self, name: &str) -> Result<(&TensorInfo, &[u8])> {
        let info = self
            .tensors
            .get(name)
            .ok_or_else(|| anyhow!("tensor {name:?} missing in {}", self.path.display()))?;
        let end = info.file_offset + info.nbytes;
        ensure!(
            end <= self.mmap.len(),
            "tensor {name:?} out of bounds ({end} > {})",
            self.mmap.len()
        );
        Ok((info, &self.mmap[info.file_offset..end]))
    }

    pub fn read_f32(&self, name: &str) -> Result<Vec<f32>> {
        let (info, bytes) = self.bytes(name)?;
        decode_to_f32(info.dtype, bytes)
    }

    pub fn read_2d_bf16(&self, name: &str, rows: usize, cols: usize) -> Result<Vec<u16>> {
        let (info, bytes) = self.bytes(name)?;
        ensure!(
            info.shape == [rows, cols],
            "tensor {name:?} shape {:?} != [{rows}, {cols}]",
            info.shape
        );
        decode_to_bf16_bits(info.dtype, bytes)
    }
}

/// Zero-copy sharded safetensors checkpoint (`model.safetensors.index.json` or `model.safetensors`).
pub struct SafetensorsIndex {
    pub dir: PathBuf,
    pub shards: Vec<Mmap>,
    pub shard_names: Vec<String>,
    pub tensors: BTreeMap<String, TensorInfo>,
    pub total_bytes: u64,
}

impl SafetensorsIndex {
    pub fn open(model_dir: &Path) -> Result<Self> {
        let index_path = model_dir.join("model.safetensors.index.json");
        let shard_files: Vec<String> = if index_path.exists() {
            let raw = std::fs::read_to_string(&index_path)
                .with_context(|| format!("failed to read {}", index_path.display()))?;
            let idx: ShardedIndexJson = serde_json::from_str(&raw)
                .with_context(|| format!("invalid index JSON {}", index_path.display()))?;
            let mut uniq: Vec<String> = idx.weight_map.into_values().collect();
            uniq.sort();
            uniq.dedup();
            uniq
        } else {
            let single = model_dir.join("model.safetensors");
            ensure!(
                single.exists(),
                "neither model.safetensors.index.json nor model.safetensors found in {}",
                model_dir.display()
            );
            vec!["model.safetensors".to_string()]
        };

        let mut shards = Vec::with_capacity(shard_files.len());
        let mut tensors = BTreeMap::new();
        let mut total_bytes = 0u64;

        for (shard_idx, fname) in shard_files.iter().enumerate() {
            let spath = model_dir.join(fname);
            let file =
                File::open(&spath).with_context(|| format!("failed to open {}", spath.display()))?;
            let mmap = unsafe { Mmap::map(&file) }
                .with_context(|| format!("failed to mmap {}", spath.display()))?;
            total_bytes += mmap.len() as u64;
            let (_, shard_tensors) = parse_safetensors_header(&mmap, shard_idx)
                .with_context(|| format!("failed to parse header of {}", spath.display()))?;
            for (k, v) in shard_tensors {
                tensors.insert(k, v);
            }
            shards.push(mmap);
        }

        Ok(Self {
            dir: model_dir.to_path_buf(),
            shards,
            shard_names: shard_files,
            tensors,
            total_bytes,
        })
    }

    pub fn contains(&self, name: &str) -> bool {
        self.tensors.contains_key(name)
    }

    pub fn info(&self, name: &str) -> Option<&TensorInfo> {
        self.tensors.get(name)
    }

    pub fn tensor_bytes(&self, name: &str) -> Result<(&TensorInfo, &[u8])> {
        let info = self
            .tensors
            .get(name)
            .ok_or_else(|| anyhow!("missing tensor {name:?} in {}", self.dir.display()))?;
        let shard = &self.shards[info.shard_idx];
        let end = info.file_offset + info.nbytes;
        ensure!(
            end <= shard.len(),
            "tensor {name:?} range {}..{} exceeds shard len {}",
            info.file_offset,
            end,
            shard.len()
        );
        Ok((info, &shard[info.file_offset..end]))
    }

    pub fn read_f32_vec(&self, name: &str) -> Result<Vec<f32>> {
        let (info, bytes) = self.tensor_bytes(name)?;
        decode_to_f32(info.dtype, bytes)
    }

    pub fn read_u32_vec(&self, name: &str) -> Result<Vec<u32>> {
        let (info, bytes) = self.tensor_bytes(name)?;
        ensure!(
            info.dtype == DType::U32,
            "expected U32 for {name:?}, got {:?}",
            info.dtype
        );
        ensure!(bytes.len() % 4 == 0, "unaligned U32 byte slice for {name:?}");
        Ok(bytes
            .chunks_exact(4)
            .map(|c| u32::from_le_bytes([c[0], c[1], c[2], c[3]]))
            .collect())
    }

    pub fn read_u8_vec(&self, name: &str) -> Result<Vec<u8>> {
        let (info, bytes) = self.tensor_bytes(name)?;
        ensure!(
            info.dtype == DType::U8,
            "expected U8 for {name:?}, got {:?}",
            info.dtype
        );
        Ok(bytes.to_vec())
    }

    /// Start reading every shard into 256-byte-aligned Metal `MTLBuffer`s and return at once.
    ///
    /// Safetensors headers (`8 + header_len`) are frequently NOT 4/8/16-byte aligned (e.g. odd
    /// byte offsets), which breaks Apple Metal `setBuffer:offset:` alignment requirements for
    /// `uint` / `uint2` / `bfloat4` vectorized kernels, so each tensor is repacked at 256 bytes
    /// (`<0.001%` padding). Tensors chosen by `early` go into one extra buffer at the end of the
    /// returned list and are read first. `info.shard_idx` / `info.file_offset` are rewritten to
    /// the tensor's buffer and its offset in it, and the source mmaps are dropped.
    ///
    /// The buffers are uninitialized until [`ShardLoad::finish`] succeeds (`early` tensors: until
    /// [`ShardLoad::wait_early`] does).
    pub fn start_load_metal_aligned(
        &mut self,
        ctx: &MetalContext,
        early: impl Fn(&str, &TensorInfo) -> bool,
    ) -> Result<(Vec<Buffer>, ShardLoad)> {
        const ALIGN: usize = 256;
        let early_buf = self.shards.len();
        let mut sources = Vec::with_capacity(self.shards.len());
        for (name, mmap) in self.shard_names.iter().zip(&self.shards) {
            sources.push(Source {
                name: name.clone(),
                reader: open_direct(&self.dir.join(name), mmap.len())?,
                file_len: mmap.len(),
                segments: Vec::new(),
            });
        }

        let mut order: Vec<(&String, &mut TensorInfo)> = self.tensors.iter_mut().collect();
        order.sort_by_key(|(_, info)| (info.shard_idx, info.file_offset));
        let mut lens = vec![0usize; early_buf + 1];
        for (name, info) in order {
            info.check_size(name)?;
            let is_early = early(name, info);
            let dst = if is_early { early_buf } else { info.shard_idx };
            let dst_off = lens[dst];
            sources[info.shard_idx].segments.push(Segment {
                src_off: info.file_offset,
                dst,
                dst_off,
                len: info.nbytes,
                early: is_early,
            });
            lens[dst] = (dst_off + info.nbytes).next_multiple_of(ALIGN);
            info.shard_idx = dst;
            info.file_offset = dst_off;
        }

        // Uninitialized buffers skip a redundant 50 GB zero-fill: every tensor byte is overwritten.
        let mut buffers: Vec<Buffer> = Vec::with_capacity(lens.len());
        for (idx, len) in lens.iter().enumerate() {
            let len = (*len).max(ALIGN);
            buffers.push(ctx.alloc_shared_uninit(len).with_context(|| {
                format!("failed to allocate aligned Metal weight buffer {idx} ({len} B)")
            })?);
        }
        let dsts = buffers.iter().map(Dst::from_buffer).collect();
        let load = ShardLoad::start(sources, dsts, WORKERS, BLOCK_BYTES)?;
        self.shards.clear();
        Ok((buffers, load))
    }

    /// Wrap every mmap shard as a single zero-copy Metal `MTLBuffer` (page-aligned).
    ///
    /// The caller MUST keep `self` (the `Mmap` backing allocations) alive for at least
    /// as long as the returned `Vec<Buffer>`!
    pub fn wrap_shards_metal(&self, ctx: &MetalContext) -> Result<Vec<Buffer>> {
        let page_size = unsafe { libc::sysconf(libc::_SC_PAGESIZE) as usize }.max(4096);
        let mut buffers = Vec::with_capacity(self.shards.len());
        for (idx, shard) in self.shards.iter().enumerate() {
            let ptr = shard.as_ptr();
            ensure!(
                (ptr as usize) % page_size == 0,
                "mmap shard {idx} is not page-aligned ({ptr:p})"
            );
            let aligned_len = shard.len().div_ceil(page_size) * page_size;
            let buf = unsafe { ctx.wrap_no_copy(ptr as *mut c_void, aligned_len) }
                .with_context(|| format!("failed to wrap shard {idx} zero-copy in Metal"))?;
            buffers.push(buf);
        }
        Ok(buffers)
    }
}

fn parse_safetensors_header(
    mmap: &[u8],
    shard_idx: usize,
) -> Result<(HashMap<String, String>, BTreeMap<String, TensorInfo>)> {
    ensure!(mmap.len() >= 8, "safetensors file too small (< 8 bytes)");
    let header_len = u64::from_le_bytes(mmap[0..8].try_into().unwrap()) as usize;
    let data_start = 8usize
        .checked_add(header_len)
        .ok_or_else(|| anyhow!("header length overflow"))?;
    ensure!(
        data_start <= mmap.len(),
        "safetensors header length {header_len} exceeds file size {}",
        mmap.len()
    );
    let header_val: serde_json::Value = serde_json::from_slice(&mmap[8..data_start])
        .context("invalid JSON in safetensors header")?;
    let obj = header_val
        .as_object()
        .ok_or_else(|| anyhow!("safetensors header root must be a JSON object"))?;

    let mut metadata = HashMap::new();
    let mut tensors = BTreeMap::new();
    for (k, v) in obj {
        if k == "__metadata__" {
            if let Some(meta_obj) = v.as_object() {
                for (mk, mv) in meta_obj {
                    if let Some(s) = mv.as_str() {
                        metadata.insert(mk.clone(), s.to_string());
                    }
                }
            }
            continue;
        }
        let raw: RawTensorMeta = serde_json::from_value(v.clone())
            .with_context(|| format!("invalid tensor header entry {k:?}"))?;
        let dtype = DType::parse(&raw.dtype)?;
        let [start, end] = raw.data_offsets;
        ensure!(end >= start, "invalid data_offsets for {k:?}: {start}..{end}");
        let nbytes = end - start;
        ensure!(
            data_start.checked_add(end).is_some_and(|e| e <= mmap.len()),
            "tensor {k:?} overflows shard"
        );
        let file_offset = data_start + start;
        tensors.insert(
            k.clone(),
            TensorInfo {
                shard_idx,
                dtype,
                shape: raw.shape,
                file_offset,
                nbytes,
            },
        );
    }
    Ok((metadata, tensors))
}

pub fn decode_to_f32(dtype: DType, bytes: &[u8]) -> Result<Vec<f32>> {
    match dtype {
        DType::F32 => {
            ensure!(bytes.len() % 4 == 0, "unaligned F32 buffer");
            Ok(bytes
                .chunks_exact(4)
                .map(|c| f32::from_le_bytes([c[0], c[1], c[2], c[3]]))
                .collect())
        }
        DType::BF16 => {
            ensure!(bytes.len() % 2 == 0, "unaligned BF16 buffer");
            Ok(bytes
                .chunks_exact(2)
                .map(|c| bf16::from_bits(u16::from_le_bytes([c[0], c[1]])).to_f32())
                .collect())
        }
        DType::F16 => {
            ensure!(bytes.len() % 2 == 0, "unaligned F16 buffer");
            Ok(bytes
                .chunks_exact(2)
                .map(|c| f16::from_bits(u16::from_le_bytes([c[0], c[1]])).to_f32())
                .collect())
        }
        other => Err(anyhow!("cannot convert dtype {other:?} to f32")),
    }
}

pub fn decode_to_bf16_bits(dtype: DType, bytes: &[u8]) -> Result<Vec<u16>> {
    match dtype {
        DType::BF16 => {
            ensure!(bytes.len() % 2 == 0, "unaligned BF16 buffer");
            Ok(bytes
                .chunks_exact(2)
                .map(|c| u16::from_le_bytes([c[0], c[1]]))
                .collect())
        }
        DType::F16 => {
            ensure!(bytes.len() % 2 == 0, "unaligned F16 buffer");
            Ok(bytes
                .chunks_exact(2)
                .map(|c| {
                    let v = f16::from_bits(u16::from_le_bytes([c[0], c[1]])).to_f32();
                    bf16::from_f32(v).to_bits()
                })
                .collect())
        }
        DType::F32 => {
            ensure!(bytes.len() % 4 == 0, "unaligned F32 buffer");
            Ok(bytes
                .chunks_exact(4)
                .map(|c| bf16::from_f32(f32::from_le_bytes([c[0], c[1], c[2], c[3]])).to_bits())
                .collect())
        }
        other => Err(anyhow!("cannot convert dtype {other:?} to bf16")),
    }
}

/// Serialize a tiny in-memory safetensors blob (useful for CPU unit tests without fixtures).
pub fn encode_safetensors_bytes(
    tensors: &[(&str, DType, &[usize], &[u8])],
    metadata: Option<&BTreeMap<String, String>>,
) -> Vec<u8> {
    let mut header = serde_json::Map::new();
    if let Some(meta) = metadata {
        let mut m = serde_json::Map::new();
        for (k, v) in meta {
            m.insert(k.clone(), serde_json::Value::String(v.clone()));
        }
        header.insert("__metadata__".to_string(), serde_json::Value::Object(m));
    }
    let mut offset = 0usize;
    for &(name, dtype, shape, data) in tensors {
        let dtype_str = match dtype {
            DType::F32 => "F32",
            DType::F16 => "F16",
            DType::BF16 => "BF16",
            DType::U32 => "U32",
            DType::I32 => "I32",
            DType::U8 => "U8",
            DType::I64 => "I64",
        };
        let end = offset + data.len();
        header.insert(
            name.to_string(),
            serde_json::json!({
                "dtype": dtype_str,
                "shape": shape,
                "data_offsets": [offset, end],
            }),
        );
        offset = end;
    }
    let header_bytes = serde_json::to_vec(&serde_json::Value::Object(header)).unwrap();
    let mut out = Vec::with_capacity(8 + header_bytes.len() + offset);
    out.extend_from_slice(&(header_bytes.len() as u64).to_le_bytes());
    out.extend_from_slice(&header_bytes);
    for &(_, _, _, data) in tensors {
        out.extend_from_slice(data);
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    fn parse(header: &str, data_len: usize) -> Result<BTreeMap<String, TensorInfo>> {
        let mut file = (header.len() as u64).to_le_bytes().to_vec();
        file.extend_from_slice(header.as_bytes());
        file.resize(file.len() + data_len, 0);
        parse_safetensors_header(&file, 0).map(|(_, tensors)| tensors)
    }

    #[test]
    fn corrupt_headers_are_rejected() {
        let one = |shape: &str, start: u64, end: u64| {
            format!(r#"{{"t":{{"dtype":"F32","shape":{shape},"data_offsets":[{start},{end}]}}}}"#)
        };
        let load = |header: &str, data_len| parse(header, data_len)?["t"].check_size("t");
        load(&one("[2,4]", 0, 32), 32).unwrap();
        for (what, header, data_len) in [
            ("truncated data", one("[2,4]", 0, 32), 31),
            ("size does not match shape", one("[2,3]", 0, 32), 32),
            ("shape product overflows", one("[4294967296,4294967296]", 0, 32), 32),
            ("end before start", one("[2,4]", 32, 0), 32),
            ("offset overflows", one("[2,4]", u64::MAX - 31, u64::MAX), 32),
            ("not JSON", "{\"t\":".to_string(), 32),
        ] {
            assert!(load(&header, data_len).is_err(), "{what}");
        }
    }
}
