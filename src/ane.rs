//! Safe Rust wrapper around the direct Apple Neural Engine (`_ANEClient` + `MTLSharedEvent`)
//! Shortcut-MoE prefill accelerator for Mistral 5 Nano (NemoChonk-Nano-95B-A7B):
//!   - `OP_GDP_IN`   (`[18432, 3072]` Q4_G64, 32 GDP layers: q/k/v/o_gate overlapped with GPU MoE)
//!   - `OP_DSA_QKV`  (`[4608,  3072]` Q4_G64, 8 DSA layers: q/k/v overlapped with GPU MoE)
//!   - `OP_DENSE_W1` (`[6144,  3072]` Q4_G64, early Dense FFN layers: 50/50 split with GPU)
//!
//! Disabled on Apple10+ (M5 NAX) GPUs where GPU-only paths win, or when `CHONKMETAL_NO_ANE=1`.
//! Falls back cleanly to GPU if AppleNeuralEngine private ABI check or MIL compilation fails, and says
//! so: `AneStatus` holds the current state and reason, logged once and served as `ane_prefill` in `/health`.

use std::ffi::{c_char, c_void, CStr, CString};
use std::path::PathBuf;
use std::sync::{Arc, Mutex};
use std::time::Duration;

use anyhow::{bail, Result};
use objc2::rc::Retained;
use objc2::runtime::ProtocolObject;
use objc2_metal::MTLCommandBuffer;
use serde_json::{json, Value};

use crate::metal::{Buffer, MetalContext};
use crate::weights::{FfnWeights, LinearKind, MixerWeights, NemoChonkWeights, QLinear};

pub const OP_GDP_IN: usize = 0;
pub const OP_DSA_QKV: usize = 1;
pub const OP_DENSE_W1: usize = 2;
pub const ANE_MAX_ROWS: usize = 1024;

/// How the ANE program got loaded.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum AneProgram {
    /// The system already had it compiled.
    Cached,
    Compiled,
    /// The system listed a compiled program that did not load; recompiling fixed it.
    Recompiled,
}

/// Lifecycle of the ANE prefill path. `Starting` is the only initial state; `Disabled`, `Unsupported`
/// and `Failed` are final and mean GPU-only prefill for the rest of the process.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum AneState {
    Starting,
    Disabled,
    Unsupported(String),
    Ready(AneProgram),
    Failed(String),
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub enum AneEvent {
    DisabledByEnv,
    NotSupported(String),
    Loaded(AneProgram),
    LoadFailed(String),
    RuntimeFailed(String),
}

impl AneState {
    /// Pure transition function. Every pair not listed is illegal.
    pub fn next(&self, event: AneEvent) -> Result<AneState> {
        Ok(match (self, event) {
            (AneState::Starting, AneEvent::DisabledByEnv) => AneState::Disabled,
            (AneState::Starting, AneEvent::NotSupported(why)) => AneState::Unsupported(why),
            (AneState::Starting, AneEvent::Loaded(program)) => AneState::Ready(program),
            (AneState::Starting, AneEvent::LoadFailed(why)) => AneState::Failed(why),
            (AneState::Ready(_), AneEvent::RuntimeFailed(why)) => AneState::Failed(why),
            (state, event) => bail!("illegal ANE transition: {event:?} in {state:?}"),
        })
    }

    /// `(state, detail)` as shown in the log and in `/health`.
    fn describe(&self) -> (&'static str, &str) {
        match self {
            AneState::Starting => ("starting", ""),
            AneState::Disabled => ("disabled", "CHONKMETAL_NO_ANE is set"),
            AneState::Unsupported(why) => ("unsupported", why),
            AneState::Ready(AneProgram::Cached) => ("ready", "cached program"),
            AneState::Ready(AneProgram::Compiled) => ("ready", "compiled at startup"),
            AneState::Ready(AneProgram::Recompiled) => ("ready", "recompiled a stale cached program"),
            AneState::Failed(why) => ("failed", why),
        }
    }
}

/// Shared handle: the engine thread applies events, `/health` reads.
#[derive(Clone)]
pub struct AneStatus(Arc<Mutex<AneState>>);

impl Default for AneStatus {
    fn default() -> Self {
        Self(Arc::new(Mutex::new(AneState::Starting)))
    }
}

impl AneStatus {
    pub fn unsupported(why: &str) -> Self {
        Self(Arc::new(Mutex::new(AneState::Unsupported(why.into()))))
    }

    /// Applies `event` and logs one line whenever prefill ends up GPU-only.
    pub fn apply(&self, event: AneEvent) {
        let mut state = self.0.lock().unwrap();
        match state.next(event) {
            Ok(next) => *state = next,
            Err(e) => return eprintln!("[chonkmetal-ane] {e:#}"),
        }
        if !matches!(*state, AneState::Ready(_)) {
            let (name, detail) = state.describe();
            eprintln!("[chonkmetal-ane] prefill is GPU-only, ANE {name}: {detail}");
        }
    }

    pub fn state(&self) -> AneState {
        self.0.lock().unwrap().clone()
    }

    pub fn to_json(&self) -> Value {
        let state = self.state();
        let (name, detail) = state.describe();
        json!({ "state": name, "detail": detail })
    }
}

/// Where the MIL source of the ANE program lives. Not the temp dir: macOS deletes files there after
/// 3 days, and writing the file again makes the system's compiled copy stale.
pub fn default_ane_dir() -> PathBuf {
    match std::env::var("CHONKMETAL_ANE_DIR") {
        Ok(dir) if !dir.trim().is_empty() => PathBuf::from(dir.trim()),
        _ => PathBuf::from(std::env::var("HOME").unwrap_or_else(|_| "/tmp".into()))
            .join(".cache")
            .join("chonkmetal")
            .join("ane"),
    }
}

/// Longest time startup waits for the ANE service (compiling takes 2-5 s).
fn ane_timeout() -> Duration {
    let secs = std::env::var("CHONKMETAL_ANE_TIMEOUT_S").ok().and_then(|s| s.trim().parse().ok());
    Duration::from_secs(secs.unwrap_or(30))
}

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
struct ChonkAneReport {
    error: [c_char; 512],
    program_s: f64,
    compiled: i32,
    healed: i32,
}

impl ChonkAneReport {
    fn new() -> Self {
        Self { error: [0; 512], program_s: 0.0, compiled: 0, healed: 0 }
    }

    fn error(&self) -> String {
        unsafe { CStr::from_ptr(self.error.as_ptr()) }.to_string_lossy().into_owned()
    }

    fn program(&self) -> AneProgram {
        match (self.healed != 0, self.compiled != 0) {
            (true, _) => AneProgram::Recompiled,
            (false, true) => AneProgram::Compiled,
            (false, false) => AneProgram::Cached,
        }
    }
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
        cache_dir: *const c_char,
        timeout_s: f64,
        report: *mut ChonkAneReport,
    ) -> *mut ChonkAneEngineRaw;
    #[cfg(test)]
    fn chonk_ane_check_program(cache_dir: *const c_char, timeout_s: f64, report: *mut ChonkAneReport) -> i32;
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
    fn chonk_ane_error(eng: *mut ChonkAneEngineRaw, out: *mut c_char, len: usize);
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
    /// `None` means GPU-only prefill; `status` then says why.
    pub fn new(ctx: &MetalContext, weights: &NemoChonkWeights, status: &AneStatus) -> Option<Self> {
        match Self::load(ctx, weights) {
            Ok((engine, program)) => {
                status.apply(AneEvent::Loaded(program));
                Some(engine)
            }
            Err(event) => {
                status.apply(event);
                None
            }
        }
    }

    fn load(ctx: &MetalContext, weights: &NemoChonkWeights) -> Result<(Self, AneProgram), AneEvent> {
        let unsupported = |why: &str| AneEvent::NotSupported(why.into());
        let not_q4 = || unsupported("model weights are not Q4_G64");
        if std::env::var_os("CHONKMETAL_NO_ANE").is_some() {
            return Err(AneEvent::DisabledByEnv);
        }
        // Only activate on non-NAX Apple Silicon (M1..M4 = Apple7..Apple9); M5+ NAX wins on GPU-only.
        let family = ctx.apple_gpu_family();
        if family >= 10 || family < 7 {
            return Err(AneEvent::NotSupported(format!("not used on Apple{family} GPUs")));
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
            return Err(unsupported("model dimensions differ from the ANE program"));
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
                    let p0 = ChonkAneQ4Part::from_qlinear(&gdp.q_proj, None).ok_or_else(not_q4)?;
                    let p1 = ChonkAneQ4Part::from_qlinear(&gdp.k_proj, None).ok_or_else(not_q4)?;
                    let p2 = ChonkAneQ4Part::from_qlinear(&gdp.v_proj, None).ok_or_else(not_q4)?;
                    let p3 = ChonkAneQ4Part::from_qlinear(&gdp.o_gate, None).ok_or_else(not_q4)?;
                    layer_mixer.push((OP_GDP_IN, gdp_layers.len()));
                    gdp_layers.push(ChonkAneQ4Layer {
                        num_parts: 4,
                        parts: [p0, p1, p2, p3],
                    });
                }
                MixerWeights::Dsa(dsa) => {
                    let p0 = ChonkAneQ4Part::from_qlinear(&dsa.q_proj, None).ok_or_else(not_q4)?;
                    let p1 = ChonkAneQ4Part::from_qlinear(&dsa.k_proj, None).ok_or_else(not_q4)?;
                    let p2 = ChonkAneQ4Part::from_qlinear(&dsa.v_proj, None).ok_or_else(not_q4)?;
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
            return Err(unsupported("model has no Q4_G64 GDP, DSA or dense layers"));
        }

        let dev_ptr = ctx.device() as *const _ as *mut c_void;
        let t0 = std::time::Instant::now();
        let cache_dir = CString::new(default_ane_dir().into_os_string().into_encoded_bytes())
            .map_err(|_| AneEvent::LoadFailed("ANE directory contains a NUL byte".into()))?;
        let mut report = ChonkAneReport::new();
        let raw = unsafe {
            chonk_ane_create(
                dev_ptr,
                gdp_layers.as_ptr(),
                gdp_layers.len() as i32,
                dsa_layers.as_ptr(),
                dsa_layers.len() as i32,
                dense_layers.as_ptr(),
                dense_layers.len() as i32,
                cache_dir.as_ptr(),
                ane_timeout().as_secs_f64(),
                &mut report,
            )
        };
        if raw.is_null() {
            return Err(AneEvent::LoadFailed(report.error()));
        }
        eprintln!(
            "[chonkmetal-ane] resident Apple Neural Engine ready ({} GDP + {} DSA + {} Dense, 9 procs) in {:.2}s (program {:?} in {:.2}s)",
            gdp_layers.len(),
            dsa_layers.len(),
            dense_layers.len(),
            t0.elapsed().as_secs_f64(),
            report.program(),
            report.program_s
        );
        Ok((Self { raw, layer_mixer, layer_dense }, report.program()))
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

    /// Why the engine stopped working, if it did.
    pub fn failure(&self) -> Option<String> {
        if unsafe { chonk_ane_failed(self.raw) } == 0 {
            return None;
        }
        let mut buf = [0 as c_char; 256];
        unsafe { chonk_ane_error(self.raw, buf.as_mut_ptr(), buf.len()) };
        Some(unsafe { CStr::from_ptr(buf.as_ptr()) }.to_string_lossy().into_owned())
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

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn ane_state_machine_accepts_only_the_listed_transitions() {
        let states = [
            AneState::Starting,
            AneState::Disabled,
            AneState::Unsupported("m5".into()),
            AneState::Ready(AneProgram::Cached),
            AneState::Failed("x".into()),
        ];
        let events = [
            AneEvent::DisabledByEnv,
            AneEvent::NotSupported("m5".into()),
            AneEvent::Loaded(AneProgram::Recompiled),
            AneEvent::LoadFailed("load".into()),
            AneEvent::RuntimeFailed("eval".into()),
        ];
        for state in &states {
            for event in &events {
                let want = match (state, event) {
                    (AneState::Starting, AneEvent::DisabledByEnv) => Some(AneState::Disabled),
                    (AneState::Starting, AneEvent::NotSupported(_)) => Some(AneState::Unsupported("m5".into())),
                    (AneState::Starting, AneEvent::Loaded(_)) => Some(AneState::Ready(AneProgram::Recompiled)),
                    (AneState::Starting, AneEvent::LoadFailed(_)) => Some(AneState::Failed("load".into())),
                    (AneState::Ready(_), AneEvent::RuntimeFailed(_)) => Some(AneState::Failed("eval".into())),
                    _ => None,
                };
                assert_eq!(state.next(event.clone()).ok(), want, "{event:?} in {state:?}");
            }
        }
    }

    #[test]
    fn status_reports_the_reason_and_ignores_illegal_events() {
        let status = AneStatus::default();
        assert_eq!(status.to_json()["state"], "starting");
        status.apply(AneEvent::Loaded(AneProgram::Cached));
        assert_eq!(status.to_json()["state"], "ready");
        status.apply(AneEvent::RuntimeFailed("evaluate failed (op=0)".into()));
        status.apply(AneEvent::Loaded(AneProgram::Cached));
        assert_eq!(status.to_json(), json!({ "state": "failed", "detail": "evaluate failed (op=0)" }));
    }

    // The tests below talk to the real ANE service (2-5 s per compile). Each uses its own directory,
    // so they never touch the entry a running server uses. Run with:
    //   cargo test --release --offline ane::tests -- --ignored --test-threads=1

    fn check(dir: &std::path::Path, timeout_s: f64) -> Result<AneProgram, String> {
        let dir = CString::new(dir.to_str().unwrap()).unwrap();
        let mut report = ChonkAneReport::new();
        match unsafe { chonk_ane_check_program(dir.as_ptr(), timeout_s, &mut report) } {
            0 => Ok(report.program()),
            _ => Err(report.error()),
        }
    }

    struct TestDir(PathBuf);

    impl TestDir {
        fn new(name: &str) -> Self {
            let dir = std::env::temp_dir().join(format!("chonk-ane-test-{name}-{}", std::process::id()));
            std::fs::create_dir_all(&dir).unwrap();
            Self(dir)
        }

        fn mil(&self) -> PathBuf {
            let entry = std::fs::read_dir(&self.0).unwrap().next().unwrap().unwrap();
            entry.path().join("model.mil")
        }
    }

    impl Drop for TestDir {
        fn drop(&mut self) {
            let _ = std::fs::remove_dir_all(&self.0);
        }
    }

    #[test]
    #[ignore = "needs the Apple Neural Engine"]
    fn ane_program_survives_purged_and_corrupted_source() {
        let dir = TestDir::new("heal");
        assert_eq!(check(&dir.0, 60.0), Ok(AneProgram::Compiled));
        assert_eq!(check(&dir.0, 60.0), Ok(AneProgram::Cached));

        // What macOS temp cleaning plus the next startup did: same bytes, new file.
        let text = std::fs::read(dir.mil()).unwrap();
        std::fs::remove_file(dir.mil()).unwrap();
        assert_eq!(check(&dir.0, 60.0), Ok(AneProgram::Recompiled));
        assert_eq!(check(&dir.0, 60.0), Ok(AneProgram::Cached));

        std::fs::write(dir.mil(), b"garbage").unwrap();
        let healed = check(&dir.0, 60.0).unwrap();
        assert_ne!(healed, AneProgram::Cached);
        assert_eq!(std::fs::read(dir.mil()).unwrap(), text);
        assert_eq!(check(&dir.0, 60.0), Ok(AneProgram::Cached));
    }

    #[test]
    #[ignore = "needs the Apple Neural Engine"]
    fn ane_program_load_is_bounded() {
        let dir = TestDir::new("timeout");
        let t0 = std::time::Instant::now();
        assert!(check(&dir.0, 0.05).unwrap_err().contains("did not answer"));
        assert!(t0.elapsed() < Duration::from_secs(2));
        // The abandoned load still finishes in the background.
        std::thread::sleep(Duration::from_secs(12));
        assert_eq!(check(&dir.0, 60.0), Ok(AneProgram::Cached));
    }
}
