//! Safe Rust wrapper around the direct Apple Neural Engine (`_ANEClient` + `MTLSharedEvent`)
//! Shortcut-MoE prefill accelerator for Mistral 5 Nano (NemoChonk-Nano-95B-A7B):
//!   - `OP_GDP_IN`   (`[18432, 3072]` Q4_G64, 32 GDP layers: q/k/v/o_gate overlapped with GPU MoE)
//!   - `OP_DSA_QKV`  (`[4608,  3072]` Q4_G64, 8 DSA layers: q/k/v overlapped with GPU MoE)
//!   - `OP_DENSE_W1` (`[6144,  3072]` Q4_G64, early Dense FFN layers: 50/50 split with GPU)
//!
//! Disabled on Apple10+ (M5 NAX) GPUs where GPU-only paths win, or when `CHONKMETAL_NO_ANE=1`.
//! Falls back cleanly to GPU if AppleNeuralEngine private ABI check or MIL compilation fails.

use std::ffi::c_void;

use anyhow::{bail, Result};
use objc2::rc::Retained;
use objc2::runtime::ProtocolObject;
use objc2_metal::MTLCommandBuffer;

use crate::metal::{Buffer, MetalContext};
use crate::weights::{FfnWeights, LinearKind, MixerWeights, NemoChonkWeights, QLinear};

pub const OP_GDP_IN: usize = 0;
pub const OP_DSA_QKV: usize = 1;
pub const OP_DENSE_W1: usize = 2;
pub const ANE_MAX_ROWS: usize = 1024;

#[repr(C)]
#[derive(Clone, Copy)]
struct ChonkAneQ4Part {
    w_buf: *mut c_void,
    w_off: usize,
    s_buf: *mut c_void,
    s_off: usize,
    b_buf: *mut c_void,
    b_off: usize,
    out_rows: u32,
}

impl Default for ChonkAneQ4Part {
    fn default() -> Self {
        Self {
            w_buf: std::ptr::null_mut(),
            w_off: 0,
            s_buf: std::ptr::null_mut(),
            s_off: 0,
            b_buf: std::ptr::null_mut(),
            b_off: 0,
            out_rows: 0,
        }
    }
}

impl ChonkAneQ4Part {
    fn from_qlinear(ql: &QLinear, out_rows_override: Option<usize>) -> Option<Self> {
        if ql.kind != LinearKind::AffineQ4G64 || ql.in_dim != 3072 {
            return None;
        }
        let s = ql.scales.as_ref()?;
        let b = ql.biases.as_ref()?;
        let rows = out_rows_override.unwrap_or(ql.out_dim);
        if rows == 0 || rows > ql.out_dim || rows % 64 != 0 {
            return None;
        }
        Some(Self {
            w_buf: Retained::as_ptr(&ql.weight.buf) as *mut c_void,
            w_off: ql.weight.offset,
            s_buf: Retained::as_ptr(&s.buf) as *mut c_void,
            s_off: s.offset,
            b_buf: Retained::as_ptr(&b.buf) as *mut c_void,
            b_off: b.offset,
            out_rows: rows as u32,
        })
    }
}

#[repr(C)]
struct ChonkAneQ4Layer {
    num_parts: u32,
    parts: [ChonkAneQ4Part; 4],
}

#[repr(C)]
struct ChonkAneEngineRaw {
    _private: [u8; 0],
}

extern "C" {
    fn chonk_ane_create(
        mtl_device: *mut c_void,
        gdp_layers: *const ChonkAneQ4Layer,
        n_gdp: i32,
        dsa_layers: *const ChonkAneQ4Layer,
        n_dsa: i32,
        dense_layers: *const ChonkAneQ4Layer,
        n_dense: i32,
    ) -> *mut ChonkAneEngineRaw;
    fn chonk_ane_destroy(eng: *mut ChonkAneEngineRaw);
    fn chonk_ane_prepare(
        eng: *mut ChonkAneEngineRaw,
        op: i32,
        layer_idx: i32,
        set: i32,
        cmd_buf: *mut c_void,
    ) -> i32;
    fn chonk_ane_pack_and_signal(
        eng: *mut ChonkAneEngineRaw,
        op: i32,
        x_buf: *mut c_void,
        x_off: usize,
        rows: i32,
        cmd_buf: *mut c_void,
    ) -> i32;
    fn chonk_ane_queue(eng: *mut ChonkAneEngineRaw, op: i32, set: i32, rows: i32) -> i32;
    fn chonk_ane_wait_and_unpack_split(
        eng: *mut ChonkAneEngineRaw,
        op: i32,
        rows: i32,
        num_dsts: i32,
        dst_bufs: *const *mut c_void,
        dst_offs: *const usize,
        dst_dims: *const u32,
        cmd_buf: *mut c_void,
    ) -> i32;
    fn chonk_ane_failed(eng: *mut ChonkAneEngineRaw) -> i32;
}

pub struct AnePrefillEngine {
    raw: *mut ChonkAneEngineRaw,
    /// Per model layer: `(mixer_op, op_layer_idx)` for `OP_GDP_IN` or `OP_DSA_QKV`.
    pub layer_mixer: Vec<(usize, usize)>,
    /// Per model layer: `Some(dense_op_idx)` for early Dense FFN layers eligible for ANE.
    pub layer_dense: Vec<Option<usize>>,
}

unsafe impl Send for AnePrefillEngine {}

impl AnePrefillEngine {
    pub fn new(ctx: &MetalContext, weights: &NemoChonkWeights) -> Option<Self> {
        if std::env::var_os("CHONKMETAL_NO_ANE").is_some() {
            return None;
        }
        // Only activate on non-NAX Apple Silicon (M1..M4 = Apple7..Apple9); M5+ NAX wins on GPU-only.
        let family = ctx.apple_gpu_family();
        if family >= 10 || family < 7 {
            return None;
        }
        let cfg = &weights.config;
        if cfg.hidden_size != 3072
            || cfg.gdp.d_q() != 3072
            || cfg.gdp.d_k() != 9216
            || cfg.gdp.d_v() != 4608
            || cfg.gdp.v_inner() != 1536
            || cfg.num_attention_heads * cfg.head_dim != 4096
            || cfg.head_dim != 256
        {
            return None;
        }

        let num_layers = weights.layers.len();
        let mut gdp_layers = Vec::new();
        let mut dsa_layers = Vec::new();
        let mut dense_layers = Vec::new();
        let mut layer_mixer = Vec::with_capacity(num_layers);
        let mut layer_dense = Vec::with_capacity(num_layers);

        for (i, layer) in weights.layers.iter().enumerate() {
            match &layer.mixer {
                MixerWeights::Gdp(gdp) => {
                    let p0 = ChonkAneQ4Part::from_qlinear(&gdp.q_proj, None)?;
                    let p1 = ChonkAneQ4Part::from_qlinear(&gdp.k_proj, None)?;
                    let p2 = ChonkAneQ4Part::from_qlinear(&gdp.v_proj, None)?;
                    let p3 = ChonkAneQ4Part::from_qlinear(&gdp.o_gate, None)?;
                    layer_mixer.push((OP_GDP_IN, gdp_layers.len()));
                    gdp_layers.push(ChonkAneQ4Layer {
                        num_parts: 4,
                        parts: [p0, p1, p2, p3],
                    });
                }
                MixerWeights::Dsa(dsa) => {
                    let p0 = ChonkAneQ4Part::from_qlinear(&dsa.q_proj, None)?;
                    let p1 = ChonkAneQ4Part::from_qlinear(&dsa.k_proj, None)?;
                    let p2 = ChonkAneQ4Part::from_qlinear(&dsa.v_proj, None)?;
                    layer_mixer.push((OP_DSA_QKV, dsa_layers.len()));
                    dsa_layers.push(ChonkAneQ4Layer {
                        num_parts: 3,
                        parts: [p0, p1, p2, ChonkAneQ4Part::default()],
                    });
                }
            }
            let mut dense_idx = None;
            if i + 1 < num_layers {
                if let FfnWeights::Dense(dense) = &layer.ffn {
                    if let Some(p0) = ChonkAneQ4Part::from_qlinear(&dense.w1, None) {
                        dense_idx = Some(dense_layers.len());
                        dense_layers.push(ChonkAneQ4Layer {
                            num_parts: 1,
                            parts: [p0, ChonkAneQ4Part::default(), ChonkAneQ4Part::default(), ChonkAneQ4Part::default()],
                        });
                    }
                }
            }
            layer_dense.push(dense_idx);
        }

        if gdp_layers.is_empty() || dsa_layers.is_empty() || dense_layers.is_empty() {
            return None;
        }

        let dev_ptr = ctx.device() as *const _ as *mut c_void;
        let t0 = std::time::Instant::now();
        let raw = unsafe {
            chonk_ane_create(
                dev_ptr,
                gdp_layers.as_ptr(),
                gdp_layers.len() as i32,
                dsa_layers.as_ptr(),
                dsa_layers.len() as i32,
                dense_layers.as_ptr(),
                dense_layers.len() as i32,
            )
        };
        if raw.is_null() {
            return None;
        }
        eprintln!(
            "[chonkmetal-ane] resident Apple Neural Engine ready ({} GDP + {} DSA + {} Dense, 9 procs) in {:.2}s",
            gdp_layers.len(),
            dsa_layers.len(),
            dense_layers.len(),
            t0.elapsed().as_secs_f64()
        );
        Some(Self {
            raw,
            layer_mixer,
            layer_dense,
        })
    }

    pub fn prepare(
        &self,
        op: usize,
        layer_idx: usize,
        set: usize,
        cb: &ProtocolObject<dyn MTLCommandBuffer>,
    ) -> Result<()> {
        let rc = unsafe {
            chonk_ane_prepare(
                self.raw,
                op as i32,
                layer_idx as i32,
                set as i32,
                cb as *const _ as *mut c_void,
            )
        };
        if rc != 0 {
            bail!("chonk_ane_prepare(op={op}, layer={layer_idx}) failed ({rc})");
        }
        Ok(())
    }

    pub fn pack_and_signal(
        &self,
        op: usize,
        x: &Buffer,
        x_off: usize,
        rows: usize,
        cb: &ProtocolObject<dyn MTLCommandBuffer>,
    ) -> Result<()> {
        let rc = unsafe {
            chonk_ane_pack_and_signal(
                self.raw,
                op as i32,
                Retained::as_ptr(x) as *mut c_void,
                x_off,
                rows as i32,
                cb as *const _ as *mut c_void,
            )
        };
        if rc != 0 {
            bail!("chonk_ane_pack_and_signal(op={op}) failed ({rc})");
        }
        Ok(())
    }

    pub fn queue(&self, op: usize, set: usize, rows: usize) -> Result<()> {
        let rc = unsafe { chonk_ane_queue(self.raw, op as i32, set as i32, rows as i32) };
        if rc != 0 {
            bail!("chonk_ane_queue(op={op}) failed ({rc})");
        }
        Ok(())
    }

    pub fn wait_and_unpack_split(
        &self,
        op: usize,
        rows: usize,
        dsts: &[(&Buffer, usize, u32)],
        cb: &ProtocolObject<dyn MTLCommandBuffer>,
    ) -> Result<()> {
        let mut bufs = [std::ptr::null_mut(); 4];
        let mut offs = [0usize; 4];
        let mut dims = [0u32; 4];
        for (i, &(buf, off, dim)) in dsts.iter().enumerate().take(4) {
            bufs[i] = Retained::as_ptr(buf) as *mut c_void;
            offs[i] = off;
            dims[i] = dim;
        }
        let rc = unsafe {
            chonk_ane_wait_and_unpack_split(
                self.raw,
                op as i32,
                rows as i32,
                dsts.len() as i32,
                bufs.as_ptr(),
                offs.as_ptr(),
                dims.as_ptr(),
                cb as *const _ as *mut c_void,
            )
        };
        if rc != 0 {
            bail!("chonk_ane_wait_and_unpack_split(op={op}) failed ({rc})");
        }
        Ok(())
    }

    pub fn failed(&self) -> bool {
        unsafe { chonk_ane_failed(self.raw) != 0 }
    }
}

impl Drop for AnePrefillEngine {
    fn drop(&mut self) {
        if !self.raw.is_null() {
            unsafe { chonk_ane_destroy(self.raw) };
            self.raw = std::ptr::null_mut();
        }
    }
}
