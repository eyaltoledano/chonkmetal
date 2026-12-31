//! Zero-bloat Metal 3.2 runtime for Apple Silicon (`objc2-metal` 0.3.2).
//!
//! - Runtime MSL 3.2 compilation via `MTLDevice::newLibraryWithSource` (zero `xcrun` build dependency).
//! - Zero-copy mmap buffer wrapping (`newBufferWithBytesNoCopy`).
//! - Hardware GPU-DMA multi-buffer / multi-region blit encoders for `<1ms` prefix forking.
//! - Serial and concurrent compute passes with fine-grained buffer barriers.

use std::cell::{Cell, RefCell};
use std::collections::HashMap;
use std::ffi::c_void;
use std::ptr::NonNull;
use std::sync::{Arc, Mutex};

use anyhow::{anyhow, ensure, Context, Result};
use objc2::rc::Retained;
use objc2::runtime::ProtocolObject;
use objc2_foundation::NSString;
use objc2_metal::{
    MTLBarrierScope, MTLBlitCommandEncoder, MTLBuffer, MTLCommandBuffer, MTLCommandEncoder,
    MTLCommandQueue, MTLCompileOptions, MTLComputeCommandEncoder, MTLComputePassDescriptor,
    MTLComputePipelineState, MTLCreateSystemDefaultDevice, MTLDevice, MTLDispatchType,
    MTLGPUFamily, MTLLanguageVersion, MTLLibrary, MTLResource, MTLResourceOptions, MTLSize,
};

use crate::residency::{GpuResidency, ResidentGroup, TrackedBuffer};

pub type Buffer = Retained<ProtocolObject<dyn MTLBuffer>>;
pub type Pipeline = Retained<ProtocolObject<dyn MTLComputePipelineState>>;
pub type CommandBuf = Retained<ProtocolObject<dyn MTLCommandBuffer>>;

pub const CHONK_MSL: &str = include_str!("kernels.metal");
const MAX_PARAMS: usize = 16;

#[derive(Clone)]
pub struct Kernel {
    pub pipeline: Pipeline,
}

#[derive(Clone, Copy)]
pub enum Grid {
    Threads {
        grid: (usize, usize, usize),
        tg: (usize, usize, usize),
    },
    Threadgroups {
        groups: (usize, usize, usize),
        tg: (usize, usize, usize),
    },
}

pub struct MetalContext {
    device: Retained<ProtocolObject<dyn MTLDevice>>,
    queue: Retained<ProtocolObject<dyn MTLCommandQueue>>,
    libraries: Mutex<HashMap<&'static str, Retained<ProtocolObject<dyn MTLLibrary>>>>,
    pipelines: Mutex<HashMap<(&'static str, &'static str), Pipeline>>,
    residency: Option<Arc<GpuResidency>>,
}

thread_local! {
    /// Buffers allocated by each [`MetalContext::keep_resident`] running on this thread, innermost
    /// last. Per thread, so loaders running side by side never mix up their buffers.
    static TRACKED: RefCell<Vec<Vec<TrackedBuffer>>> = const { RefCell::new(Vec::new()) };
}

// Metal devices/queues/libraries are thread-safe per Apple Metal specification.
unsafe impl Send for MetalContext {}
unsafe impl Sync for MetalContext {}

impl MetalContext {
    pub fn new() -> Result<Self> {
        let device =
            MTLCreateSystemDefaultDevice().ok_or_else(|| anyhow!("no Metal GPU device found"))?;
        let queue = device
            .newCommandQueue()
            .ok_or_else(|| anyhow!("failed to create MTLCommandQueue"))?;
        let residency = GpuResidency::from_env(&device);
        Ok(Self {
            device,
            queue,
            libraries: Mutex::new(HashMap::new()),
            pipelines: Mutex::new(HashMap::new()),
            residency,
        })
    }

    /// `None` when the GPU memory hold is disabled or unsupported.
    pub fn residency(&self) -> Option<&Arc<GpuResidency>> {
        self.residency.as_ref()
    }

    /// Run `build` and keep every buffer it leaves alive resident as part of `group`.
    ///
    /// Buffers it allocates and drops (staging) are not kept, and group members replaced by
    /// `build` are released, so assign the new value inside the closure. Only allocations on the
    /// calling thread count: a thread that `build` spawns needs a `keep_resident` of its own.
    pub fn keep_resident<T>(
        &self,
        group: ResidentGroup,
        build: impl FnOnce() -> T,
    ) -> T {
        let Some(residency) = &self.residency else {
            return build();
        };
        TRACKED.with_borrow_mut(|scopes| scopes.push(Vec::new()));
        let built = build();
        let tracked = TRACKED.with_borrow_mut(|scopes| scopes.pop()).unwrap_or_default();
        residency.update_group(&self.device, group, tracked);
        built
    }

    fn track(&self, buf: Buffer) -> Buffer {
        TRACKED.with_borrow_mut(|scopes| {
            if let Some(tracked) = scopes.last_mut() {
                tracked.push(TrackedBuffer::from_retained(&buf));
            }
        });
        buf
    }

    pub fn device(&self) -> &ProtocolObject<dyn MTLDevice> {
        &self.device
    }

    pub fn queue(&self) -> &ProtocolObject<dyn MTLCommandQueue> {
        &self.queue
    }

    pub fn device_name(&self) -> String {
        self.device.name().to_string()
    }

    pub fn apple_gpu_family(&self) -> i64 {
        (1..=10i64)
            .rev()
            .find(|&n| self.device.supportsFamily(MTLGPUFamily(n as isize + 1000)))
            .unwrap_or(0)
    }

    pub fn recommended_max_working_set_bytes(&self) -> u64 {
        self.device.recommendedMaxWorkingSetSize()
    }

    pub fn current_allocated_bytes(&self) -> usize {
        self.device.currentAllocatedSize()
    }

    pub fn compile_library(
        &self,
        lib_key: &'static str,
        source: &str,
    ) -> Result<Retained<ProtocolObject<dyn MTLLibrary>>> {
        let mut libs = self.libraries.lock().unwrap();
        if let Some(lib) = libs.get(lib_key) {
            return Ok(lib.clone());
        }
        let opts = MTLCompileOptions::new();
        opts.setLanguageVersion(MTLLanguageVersion::Version3_2);
        let lib = self
            .device
            .newLibraryWithSource_options_error(&NSString::from_str(source), Some(&opts))
            .map_err(|e| anyhow!("MSL 3.2 compile failed for '{lib_key}': {e:?}"))?;
        libs.insert(lib_key, lib.clone());
        Ok(lib)
    }

    pub fn kernel(&self, lib_key: &'static str, source: &str, fn_name: &'static str) -> Result<Kernel> {
        {
            let cache = self.pipelines.lock().unwrap();
            if let Some(p) = cache.get(&(lib_key, fn_name)) {
                return Ok(Kernel { pipeline: p.clone() });
            }
        }
        let lib = self.compile_library(lib_key, source)?;
        let func = lib
            .newFunctionWithName(&NSString::from_str(fn_name))
            .ok_or_else(|| anyhow!("kernel '{fn_name}' not found in '{lib_key}'"))?;
        let pso = self
            .device
            .newComputePipelineStateWithFunction_error(&func)
            .map_err(|e| anyhow!("PSO creation failed for '{fn_name}': {e:?}"))?;
        self.pipelines
            .lock()
            .unwrap()
            .insert((lib_key, fn_name), pso.clone());
        Ok(Kernel { pipeline: pso })
    }

    /// Zero-initialized shared unified-memory buffer (CPU + GPU accessible).
    pub fn alloc_shared(&self, len: usize) -> Result<Buffer> {
        let alloc_len = len.max(16);
        let buf = self
            .device
            .newBufferWithLength_options(alloc_len, MTLResourceOptions::StorageModeShared)
            .ok_or_else(|| anyhow!("failed to allocate {alloc_len}-byte shared buffer"))?;
        unsafe {
            core::ptr::write_bytes(buf.contents().as_ptr().cast::<u8>(), 0, alloc_len);
        }
        Ok(self.track(buf))
    }

    /// Uninitialized shared unified-memory buffer (skips redundant memset when caller overwrites all bytes).
    pub fn alloc_shared_uninit(&self, len: usize) -> Result<Buffer> {
        let alloc_len = len.max(16);
        self.device
            .newBufferWithLength_options(alloc_len, MTLResourceOptions::StorageModeShared)
            .map(|buf| self.track(buf))
            .ok_or_else(|| anyhow!("failed to allocate {alloc_len}-byte shared buffer"))
    }

    /// GPU-private scratch buffer (optimal L2/SLC cache residency on Apple Silicon).
    pub fn alloc_private(&self, len: usize) -> Result<Buffer> {
        let alloc_len = len.max(16);
        self.device
            .newBufferWithLength_options(alloc_len, MTLResourceOptions::StorageModePrivate)
            .map(|buf| self.track(buf))
            .ok_or_else(|| anyhow!("failed to allocate {alloc_len}-byte private buffer"))
    }

    pub fn alloc_shared_bytes(&self, bytes: &[u8]) -> Result<Buffer> {
        let buf = self.alloc_shared(bytes.len())?;
        if !bytes.is_empty() {
            unsafe {
                core::ptr::copy_nonoverlapping(
                    bytes.as_ptr(),
                    buf.contents().as_ptr().cast::<u8>(),
                    bytes.len(),
                );
            }
        }
        Ok(buf)
    }

    /// Zero-copy wrap over a page-aligned mmap'd pointer.
    ///
    /// # Safety
    /// `ptr` must be page-aligned, valid for `len` bytes, and outlive the returned `Buffer`.
    pub unsafe fn wrap_no_copy(&self, ptr: *mut c_void, len: usize) -> Result<Buffer> {
        let nn = NonNull::new(ptr).ok_or_else(|| anyhow!("null pointer in wrap_no_copy"))?;
        self.device
            .newBufferWithBytesNoCopy_length_options_deallocator(
                nn,
                len,
                MTLResourceOptions::StorageModeShared,
                None,
            )
            .map(|buf| self.track(buf))
            .ok_or_else(|| anyhow!("newBufferWithBytesNoCopy failed for {len} bytes"))
    }

    /// Hardware GPU-DMA multi-buffer copy in ONE BlitCommandEncoder (~400+ GB/s on M4 Max).
    pub fn blit_copy_many(&self, copies: &[(&Buffer, &Buffer, usize)]) -> Result<()> {
        if copies.is_empty() {
            return Ok(());
        }
        let cb = self
            .queue
            .commandBuffer()
            .ok_or_else(|| anyhow!("failed to allocate blit MTLCommandBuffer"))?;
        let blit = cb
            .blitCommandEncoder()
            .ok_or_else(|| anyhow!("failed to create MTLBlitCommandEncoder"))?;
        for &(src, dst, len) in copies {
            if len > 0 {
                unsafe {
                    blit.copyFromBuffer_sourceOffset_toBuffer_destinationOffset_size(
                        src, 0, dst, 0, len,
                    );
                }
            }
        }
        blit.endEncoding();
        cb.commit();
        cb.waitUntilCompleted();
        Ok(())
    }

    /// Hardware GPU-DMA multi-region copy `(src, src_off, dst, dst_off, len)` in ONE BlitCommandEncoder.
    pub fn blit_copy_regions(&self, copies: &[(&Buffer, usize, &Buffer, usize, usize)]) -> Result<()> {
        if let Some(cb) = self.blit_copy_regions_async(copies)? {
            cb.waitUntilCompleted();
        }
        Ok(())
    }

    /// Hardware GPU-DMA multi-region copy committed asynchronously onto the serial queue
    /// (FIFO-ordered before subsequent encoders with ZERO CPU-GPU stall!).
    pub fn blit_copy_regions_async(
        &self,
        copies: &[(&Buffer, usize, &Buffer, usize, usize)],
    ) -> Result<Option<CommandBuf>> {
        if copies.is_empty() {
            return Ok(None);
        }
        let cb = self
            .queue
            .commandBuffer()
            .ok_or_else(|| anyhow!("failed to allocate blit MTLCommandBuffer"))?;
        let blit = cb
            .blitCommandEncoder()
            .ok_or_else(|| anyhow!("failed to create MTLBlitCommandEncoder"))?;
        for &(src, src_off, dst, dst_off, len) in copies {
            if len > 0 {
                unsafe {
                    blit.copyFromBuffer_sourceOffset_toBuffer_destinationOffset_size(
                        src, src_off, dst, dst_off, len,
                    );
                }
            }
        }
        blit.endEncoding();
        cb.commit();
        Ok(Some(cb))
    }

    /// Zero a set of GPU buffers via hardware blit fill (works for both Shared and Private buffers).
    pub fn blit_zero_many(&self, targets: &[(&Buffer, usize, usize)]) -> Result<()> {
        if targets.is_empty() {
            return Ok(());
        }
        let cb = self
            .queue
            .commandBuffer()
            .ok_or_else(|| anyhow!("failed to allocate zero-fill command buffer"))?;
        let blit = cb
            .blitCommandEncoder()
            .ok_or_else(|| anyhow!("failed to create blit encoder"))?;
        for &(buf, off, len) in targets {
            if len > 0 {
                blit.fillBuffer_range_value(
                    buf,
                    objc2_foundation::NSRange::new(off, len),
                    0u8,
                );
            }
        }
        blit.endEncoding();
        cb.commit();
        cb.waitUntilCompleted();
        Ok(())
    }

    pub fn sync_queue(&self) {
        if let Some(cb) = self.queue.commandBuffer() {
            cb.commit();
            cb.waitUntilCompleted();
        }
    }

    pub fn begin_serial(&self) -> Result<ComputePass<'_>> {
        let cmd = self
            .queue
            .commandBuffer()
            .ok_or_else(|| anyhow!("failed to create MTLCommandBuffer"))?;
        let encoder = cmd
            .computeCommandEncoder()
            .ok_or_else(|| anyhow!("failed to create serial compute encoder"))?;
        Ok(ComputePass {
            _ctx: std::marker::PhantomData,
            cmd,
            encoder: RefCell::new(encoder),
            ended: Cell::new(false),
            is_concurrent: false,
        })
    }

    pub fn begin_concurrent(&self) -> Result<ComputePass<'_>> {
        let cmd = self
            .queue
            .commandBufferWithUnretainedReferences()
            .or_else(|| self.queue.commandBuffer())
            .ok_or_else(|| anyhow!("failed to create MTLCommandBuffer"))?;
        let desc = MTLComputePassDescriptor::computePassDescriptor();
        desc.setDispatchType(MTLDispatchType::Concurrent);
        let encoder = cmd
            .computeCommandEncoderWithDescriptor(&desc)
            .ok_or_else(|| anyhow!("failed to create concurrent compute encoder"))?;
        Ok(ComputePass {
            _ctx: std::marker::PhantomData,
            cmd,
            encoder: RefCell::new(encoder),
            ended: Cell::new(false),
            is_concurrent: true,
        })
    }

    pub fn begin_concurrent_on(&self, cmd: CommandBuf) -> Result<ComputePass<'_>> {
        let desc = MTLComputePassDescriptor::computePassDescriptor();
        desc.setDispatchType(MTLDispatchType::Concurrent);
        let encoder = cmd
            .computeCommandEncoderWithDescriptor(&desc)
            .ok_or_else(|| anyhow!("failed to create concurrent compute encoder"))?;
        Ok(ComputePass {
            _ctx: std::marker::PhantomData,
            cmd,
            encoder: RefCell::new(encoder),
            ended: Cell::new(false),
            is_concurrent: true,
        })
    }
}

pub struct ComputePass<'a> {
    _ctx: std::marker::PhantomData<&'a MetalContext>,
    cmd: Retained<ProtocolObject<dyn MTLCommandBuffer>>,
    encoder: RefCell<Retained<ProtocolObject<dyn MTLComputeCommandEncoder>>>,
    ended: Cell<bool>,
    is_concurrent: bool,
}

impl Drop for ComputePass<'_> {
    fn drop(&mut self) {
        if !self.ended.get() {
            self.encoder.borrow().endEncoding();
        }
    }
}

impl<'a> ComputePass<'a> {
    pub fn dispatch(
        &self,
        kernel: &Kernel,
        buffers: &[(&ProtocolObject<dyn MTLBuffer>, usize)],
        params: &[&[u8]],
        grid: Grid,
    ) -> Result<()> {
        ensure!(
            params.len() <= MAX_PARAMS,
            "too many params ({} > {MAX_PARAMS})",
            params.len()
        );
        let enc = self.encoder.borrow();
        enc.setComputePipelineState(&kernel.pipeline);
        for (i, (buf, off)) in buffers.iter().enumerate() {
            unsafe {
                enc.setBuffer_offset_atIndex(Some(*buf), *off, i);
            }
        }
        let base_idx = buffers.len();
        for (i, bytes) in params.iter().enumerate() {
            let ptr = NonNull::new(bytes.as_ptr() as *mut c_void)
                .context("empty kernel param slice")?;
            unsafe {
                enc.setBytes_length_atIndex(ptr, bytes.len(), base_idx + i);
            }
        }
        match grid {
            Grid::Threads {
                grid: (gx, gy, gz),
                tg: (tx, ty, tz),
            } => {
                enc.dispatchThreads_threadsPerThreadgroup(
                    MTLSize {
                        width: gx,
                        height: gy,
                        depth: gz,
                    },
                    MTLSize {
                        width: tx,
                        height: ty,
                        depth: tz,
                    },
                );
            }
            Grid::Threadgroups {
                groups: (gx, gy, gz),
                tg: (tx, ty, tz),
            } => {
                enc.dispatchThreadgroups_threadsPerThreadgroup(
                    MTLSize {
                        width: gx,
                        height: gy,
                        depth: gz,
                    },
                    MTLSize {
                        width: tx,
                        height: ty,
                        depth: tz,
                    },
                );
            }
        }
        Ok(())
    }

    pub fn dispatch_indirect(
        &self,
        kernel: &Kernel,
        buffers: &[(&ProtocolObject<dyn MTLBuffer>, usize)],
        params: &[&[u8]],
        indirect_buf: &ProtocolObject<dyn MTLBuffer>,
        indirect_offset: usize,
        tg: (usize, usize, usize),
    ) -> Result<()> {
        ensure!(
            params.len() <= MAX_PARAMS,
            "too many params ({} > {MAX_PARAMS})",
            params.len()
        );
        let enc = self.encoder.borrow();
        enc.setComputePipelineState(&kernel.pipeline);
        for (i, (buf, off)) in buffers.iter().enumerate() {
            unsafe {
                enc.setBuffer_offset_atIndex(Some(*buf), *off, i);
            }
        }
        let base_idx = buffers.len();
        for (i, bytes) in params.iter().enumerate() {
            let ptr = NonNull::new(bytes.as_ptr() as *mut c_void)
                .context("empty kernel param slice")?;
            unsafe {
                enc.setBytes_length_atIndex(ptr, bytes.len(), base_idx + i);
            }
        }
        // Ensure prior compute writes to the indirect dispatch buffer are visible to the GPU command frontend.
        enc.memoryBarrierWithScope(MTLBarrierScope::Buffers);
        unsafe {
            enc.dispatchThreadgroupsWithIndirectBuffer_indirectBufferOffset_threadsPerThreadgroup(
                indirect_buf,
                indirect_offset,
                MTLSize {
                    width: tg.0,
                    height: tg.1,
                    depth: tg.2,
                },
            );
        }
        Ok(())
    }

    /// Indirect dispatch when the caller ALREADY issued a `pass.barrier()` after writing `indirect_buf`.
    pub fn dispatch_indirect_no_barrier(
        &self,
        kernel: &Kernel,
        buffers: &[(&ProtocolObject<dyn MTLBuffer>, usize)],
        params: &[&[u8]],
        indirect_buf: &ProtocolObject<dyn MTLBuffer>,
        indirect_offset: usize,
        tg: (usize, usize, usize),
    ) -> Result<()> {
        ensure!(
            params.len() <= MAX_PARAMS,
            "too many params ({} > {MAX_PARAMS})",
            params.len()
        );
        let enc = self.encoder.borrow();
        enc.setComputePipelineState(&kernel.pipeline);
        for (i, (buf, off)) in buffers.iter().enumerate() {
            unsafe {
                enc.setBuffer_offset_atIndex(Some(*buf), *off, i);
            }
        }
        let base_idx = buffers.len();
        for (i, bytes) in params.iter().enumerate() {
            let ptr = NonNull::new(bytes.as_ptr() as *mut c_void)
                .context("empty kernel param slice")?;
            unsafe {
                enc.setBytes_length_atIndex(ptr, bytes.len(), base_idx + i);
            }
        }
        unsafe {
            enc.dispatchThreadgroupsWithIndirectBuffer_indirectBufferOffset_threadsPerThreadgroup(
                indirect_buf,
                indirect_offset,
                MTLSize {
                    width: tg.0,
                    height: tg.1,
                    depth: tg.2,
                },
            );
        }
        Ok(())
    }

    pub fn barrier(&self) {
        if self.is_concurrent {
            self.encoder
                .borrow()
                .memoryBarrierWithScope(MTLBarrierScope::Buffers);
        }
    }

    pub fn barrier_buf(&self, buf: &ProtocolObject<dyn MTLBuffer>) {
        if self.is_concurrent {
            let res: &ProtocolObject<dyn MTLResource> = ProtocolObject::from_ref(buf);
            let ptr = NonNull::from(res);
            unsafe {
                self.encoder
                    .borrow()
                    .memoryBarrierWithResources_count(NonNull::from(&ptr), 1);
            }
        }
    }

    pub fn commit(self) -> PendingPass<'a> {
        self.encoder.borrow().endEncoding();
        self.ended.set(true);
        self.cmd.commit();
        PendingPass {
            _ctx: std::marker::PhantomData,
            cmd: self.cmd.clone(),
        }
    }

    pub fn commit_async(self) -> CommandBuf {
        self.encoder.borrow().endEncoding();
        self.ended.set(true);
        self.cmd.commit();
        self.cmd.clone()
    }

    pub fn end_and_into_cb(self) -> CommandBuf {
        self.encoder.borrow().endEncoding();
        self.ended.set(true);
        self.cmd.clone()
    }

    pub fn commit_wait(self) {
        self.encoder.borrow().endEncoding();
        self.ended.set(true);
        self.cmd.commit();
        self.cmd.waitUntilCompleted();
    }

    pub fn gpu_ms(self) -> Result<f64> {
        self.encoder.borrow().endEncoding();
        self.ended.set(true);
        self.cmd.commit();
        self.cmd.waitUntilCompleted();
        let start = self.cmd.GPUStartTime();
        let end = self.cmd.GPUEndTime();
        if start <= 0.0 || end <= start || !start.is_finite() || !end.is_finite() {
            return Err(anyhow!("Metal did not return valid GPU timestamps"));
        }
        Ok((end - start) * 1000.0)
    }
}

pub struct PendingPass<'a> {
    _ctx: std::marker::PhantomData<&'a MetalContext>,
    cmd: Retained<ProtocolObject<dyn MTLCommandBuffer>>,
}

impl PendingPass<'_> {
    pub fn wait(self) {
        self.cmd.waitUntilCompleted();
    }
}

pub fn buf_as_slice<T: Copy>(buf: &ProtocolObject<dyn MTLBuffer>, count: usize) -> &[T] {
    unsafe { core::slice::from_raw_parts(buf.contents().as_ptr().cast::<T>(), count) }
}

#[allow(clippy::mut_from_ref)]
pub fn buf_as_mut_slice<T: Copy>(buf: &ProtocolObject<dyn MTLBuffer>, count: usize) -> &mut [T] {
    unsafe { core::slice::from_raw_parts_mut(buf.contents().as_ptr().cast::<T>(), count) }
}

/// Compiled pipeline bundle for all NemoChonk-Nano-95B Metal 3.2 kernels.
pub struct ChonkKernels {
    pub embed_affine_init_3streams: Kernel,
    pub embed_affine_bf16: Kernel,
    pub copy_bf16_rows: Kernel,
    pub copy_bf16_single_row: Kernel,
    pub wide_res_read_rmsnorm: Kernel,
    pub wide_res_read_rmsnorm_dual: Kernel,
    pub wide_res_write_mix: Kernel,
    pub wide_res_write_mix_add2: Kernel,
    pub wide_res_write_read_rmsnorm: Kernel,
    pub wide_res_write_read_rmsnorm_dual: Kernel,
    pub rmsnorm_bf16: Kernel,
    pub add_rmsnorm_bf16: Kernel,
    pub rmsnorm_concat_eh: Kernel,
    pub layernorm_bf16: Kernel,
    pub rope_apply_inplace: Kernel,
    pub add_bf16_inplace: Kernel,
    pub clamped_sq_relu_inplace: Kernel,
    pub gemm_affine_q4_g64: Kernel,
    pub gemm_affine_q4_g64_m1: Kernel,
    pub gemm_affine_q4_g64_m2_8: Kernel,
    pub gemm_affine_q4_g64_sg8: Kernel,
    pub gemm_affine_q4_g64_sg8_ct2: Kernel,
    pub gemm_affine_q4_g64_sg16: Kernel,
    pub gemm_affine_q4_g64_sg32: Kernel,
    pub gemm_affine_q4_g64_steel64x32: Kernel,
    pub gemm_affine_q4_g64_steel64x64: Kernel,
    pub gemm_q4_quad_m1: Kernel,
    pub gemm_q4_quad_m2_8: Kernel,
    pub gemm_q4_quad_sg8: Kernel,
    pub gemm_q4_quad_sg32: Kernel,
    pub gemm_q4_quad_steel64x64: Kernel,
    pub gemm_q4_dual_x_m1: Kernel,
    pub gemm_q4_dual_x_m2_8: Kernel,
    pub gemm_q4_dual_x_sg8: Kernel,
    pub gemm_affine_q6_g64: Kernel,
    pub gemm_affine_q8_g64: Kernel,
    pub gemm_bf16: Kernel,
    pub gemm_bf16_sg8: Kernel,
    pub gemm_bf16_pair: Kernel,
    pub gdp_conv1d_silu: Kernel,
    pub gdp_conv1d_tree: Kernel,
    pub gdp_l2norm_decay_beta: Kernel,
    pub gdp_recurrent_h3_step: Kernel,
    pub gdp_wy_prefill_h3: Kernel,
    pub gdp_recurrent_h3_tree: Kernel,
    pub gdp_gate_rmsnorm: Kernel,
    pub gdp_fused_core_decode: Kernel,
    pub gdp_replay_save_from_mixed: Kernel,
    pub gdp_replay_commit_conv: Kernel,
    pub gdp_replay_commit_ssm: Kernel,
    pub dsa_paged_kv_write: Kernel,
    pub dsa_indexer_scores: Kernel,
    pub dsa_indexer_scores_multi_m: Kernel,
    pub dsa_indexer_scores_tiled: Kernel,
    pub dsa_topk_select: Kernel,
    pub dsa_paged_attention: Kernel,
    pub dsa_paged_attention_mqa2: Kernel,
    pub dsa_paged_attention_mqa4: Kernel,
    pub dsa_paged_attention_mqa16: Kernel,
    pub dsa_paged_attention_mqa16_flash: Kernel,
    pub dsa_paged_attention_mqa16_bk32: Kernel,
    pub dsa_paged_attention_tree: Kernel,
    pub dsa_paged_attention_tree_mqa4: Kernel,
    pub dsa_paged_attention_tree_mqa16: Kernel,
    pub dsa_paged_attention_tree_split_r4: Kernel,
    pub dsa_paged_attention_tree_merge: Kernel,
    pub dsa_compact_tree_kv: Kernel,
    pub moe_router_sigmoid_bias_topk: Kernel,
    pub moe_mxfp4_w1_act: Kernel,
    pub moe_mxfp4_w1_act_rps2_lut: Kernel,
    pub moe_mxfp4_w2_parallel: Kernel,
    pub moe_mxfp4_w2_rps2_fast: Kernel,
    pub moe_mxfp4_w2_rps2_lut: Kernel,
    pub moe_mxfp4_w2_rps2_shuf: Kernel,
    pub moe_mxfp4_w2_weighted_reduce: Kernel,
    pub moe_coalesce_experts: Kernel,
    pub moe_coalesce_experts_prefill32: Kernel,
    pub moe_coalesce_experts_decode: Kernel,
    pub moe_mxfp4_w1_c1_lut: Kernel,
    pub moe_mxfp4_w1_c1_fast: Kernel,
    pub moe_mxfp4_w2_c1_lut: Kernel,
    pub moe_mxfp4_w2_c1_fast: Kernel,
    pub moe_mxfp4_w2_c1_shuf: Kernel,
    pub moe_mxfp4_w1_c2p: Kernel,
    pub moe_mxfp4_w2_c2p: Kernel,
    pub moe_mxfp4_w1_act_prefill64: Kernel,
    pub moe_mxfp4_w2_prefill64: Kernel,
    pub moe_mxfp4_w1_act_prefill64_b32: Kernel,
    pub moe_mxfp4_w2_prefill64_b32: Kernel,
    pub moe_mxfp4_w1_act_coalesced: Kernel,
    pub moe_mxfp4_w2_coalesced: Kernel,
    pub moe_mxfp4_w1_act_coalesced_decode: Kernel,
    pub moe_mxfp4_w2_coalesced_decode: Kernel,
    pub moe_reduce_topk_sum: Kernel,
    pub moe_reduce_topk_rmsnorm: Kernel,
    pub lora_sgmv_shrink: Kernel,
    pub lora_sgmv_expand_add: Kernel,
    pub argmax_logits_f32: Kernel,
    pub top2_logits_f32: Kernel,
    pub argmax_logits_f32_remap: Kernel,
    pub top2_logits_f32_remap: Kernel,
    pub top2_margin_argmax_f32: Kernel,
    pub top2_margin_argmax_f32_remap: Kernel,
    pub argmax_logits_f32_branch_b: Kernel,
    pub argmax_logits_f32_remap_branch_b: Kernel,
}

impl ChonkKernels {
    pub fn compile(ctx: &MetalContext) -> Result<Self> {
        let k = |name: &'static str| ctx.kernel("chonk", CHONK_MSL, name);
        Ok(Self {
            embed_affine_init_3streams: k("embed_affine_init_3streams")?,
            embed_affine_bf16: k("embed_affine_bf16")?,
            copy_bf16_rows: k("copy_bf16_rows")?,
            copy_bf16_single_row: k("copy_bf16_single_row")?,
            wide_res_read_rmsnorm: k("wide_res_read_rmsnorm")?,
            wide_res_read_rmsnorm_dual: k("wide_res_read_rmsnorm_dual")?,
            wide_res_write_mix: k("wide_res_write_mix")?,
            wide_res_write_mix_add2: k("wide_res_write_mix_add2")?,
            wide_res_write_read_rmsnorm: k("wide_res_write_read_rmsnorm")?,
            wide_res_write_read_rmsnorm_dual: k("wide_res_write_read_rmsnorm_dual")?,
            rmsnorm_bf16: k("rmsnorm_bf16")?,
            add_rmsnorm_bf16: k("add_rmsnorm_bf16")?,
            rmsnorm_concat_eh: k("rmsnorm_concat_eh")?,
            layernorm_bf16: k("layernorm_bf16")?,
            rope_apply_inplace: k("rope_apply_inplace")?,
            add_bf16_inplace: k("add_bf16_inplace")?,
            clamped_sq_relu_inplace: k("clamped_sq_relu_inplace")?,
            gemm_affine_q4_g64: k("gemm_affine_q4_g64")?,
            gemm_affine_q4_g64_m1: k("gemm_affine_q4_g64_m1")?,
            gemm_affine_q4_g64_m2_8: k("gemm_affine_q4_g64_m2_8")?,
            gemm_affine_q4_g64_sg8: k("gemm_affine_q4_g64_sg8")?,
            gemm_affine_q4_g64_sg8_ct2: k("gemm_affine_q4_g64_sg8_ct2")?,
            gemm_affine_q4_g64_sg16: k("gemm_affine_q4_g64_sg16")?,
            gemm_affine_q4_g64_sg32: k("gemm_affine_q4_g64_sg32")?,
            gemm_affine_q4_g64_steel64x32: k("gemm_affine_q4_g64_steel64x32")?,
            gemm_affine_q4_g64_steel64x64: k("gemm_affine_q4_g64_steel64x64")?,
            gemm_q4_quad_m1: k("gemm_q4_quad_m1")?,
            gemm_q4_quad_m2_8: k("gemm_q4_quad_m2_8")?,
            gemm_q4_quad_sg8: k("gemm_q4_quad_sg8")?,
            gemm_q4_quad_sg32: k("gemm_q4_quad_sg32")?,
            gemm_q4_quad_steel64x64: k("gemm_q4_quad_steel64x64")?,
            gemm_q4_dual_x_m1: k("gemm_q4_dual_x_m1")?,
            gemm_q4_dual_x_m2_8: k("gemm_q4_dual_x_m2_8")?,
            gemm_q4_dual_x_sg8: k("gemm_q4_dual_x_sg8")?,
            gemm_affine_q6_g64: k("gemm_affine_q6_g64")?,
            gemm_affine_q8_g64: k("gemm_affine_q8_g64")?,
            gemm_bf16: k("gemm_bf16")?,
            gemm_bf16_sg8: k("gemm_bf16_sg8")?,
            gemm_bf16_pair: k("gemm_bf16_pair")?,
            gdp_conv1d_silu: k("gdp_conv1d_silu")?,
            gdp_conv1d_tree: k("gdp_conv1d_tree")?,
            gdp_l2norm_decay_beta: k("gdp_l2norm_decay_beta")?,
            gdp_recurrent_h3_step: k("gdp_recurrent_h3_step")?,
            gdp_wy_prefill_h3: k("gdp_wy_prefill_h3")?,
            gdp_recurrent_h3_tree: k("gdp_recurrent_h3_tree")?,
            gdp_gate_rmsnorm: k("gdp_gate_rmsnorm")?,
            gdp_fused_core_decode: k("gdp_fused_core_decode")?,
            gdp_replay_save_from_mixed: k("gdp_replay_save_from_mixed")?,
            gdp_replay_commit_conv: k("gdp_replay_commit_conv")?,
            gdp_replay_commit_ssm: k("gdp_replay_commit_ssm")?,
            dsa_paged_kv_write: k("dsa_paged_kv_write")?,
            dsa_indexer_scores: k("dsa_indexer_scores")?,
            dsa_indexer_scores_multi_m: k("dsa_indexer_scores_multi_m")?,
            dsa_indexer_scores_tiled: k("dsa_indexer_scores_tiled")?,
            dsa_topk_select: k("dsa_topk_select")?,
            dsa_paged_attention: k("dsa_paged_attention")?,
            dsa_paged_attention_mqa2: k("dsa_paged_attention_mqa2")?,
            dsa_paged_attention_mqa4: k("dsa_paged_attention_mqa4")?,
            dsa_paged_attention_mqa16: k("dsa_paged_attention_mqa16")?,
            dsa_paged_attention_mqa16_flash: k("dsa_paged_attention_mqa16_flash")?,
            dsa_paged_attention_mqa16_bk32: k("dsa_paged_attention_mqa16_bk32")?,
            dsa_paged_attention_tree: k("dsa_paged_attention_tree")?,
            dsa_paged_attention_tree_mqa4: k("dsa_paged_attention_tree_mqa4")?,
            dsa_paged_attention_tree_mqa16: k("dsa_paged_attention_tree_mqa16")?,
            dsa_paged_attention_tree_split_r4: k("dsa_paged_attention_tree_split_r4")?,
            dsa_paged_attention_tree_merge: k("dsa_paged_attention_tree_merge")?,
            dsa_compact_tree_kv: k("dsa_compact_tree_kv")?,
            moe_router_sigmoid_bias_topk: k("moe_router_sigmoid_bias_topk")?,
            moe_mxfp4_w1_act: k("moe_mxfp4_w1_act")?,
            moe_mxfp4_w1_act_rps2_lut: k("moe_mxfp4_w1_act_rps2_lut")?,
            moe_mxfp4_w2_parallel: k("moe_mxfp4_w2_parallel")?,
            moe_mxfp4_w2_rps2_fast: k("moe_mxfp4_w2_rps2_fast")?,
            moe_mxfp4_w2_rps2_lut: k("moe_mxfp4_w2_rps2_lut")?,
            moe_mxfp4_w2_rps2_shuf: k("moe_mxfp4_w2_rps2_shuf")?,
            moe_mxfp4_w2_weighted_reduce: k("moe_mxfp4_w2_weighted_reduce")?,
            moe_coalesce_experts: k("moe_coalesce_experts")?,
            moe_coalesce_experts_prefill32: k("moe_coalesce_experts_prefill32")?,
            moe_coalesce_experts_decode: k("moe_coalesce_experts_decode")?,
            moe_mxfp4_w1_c1_lut: k("moe_mxfp4_w1_c1_lut")?,
            moe_mxfp4_w1_c1_fast: k("moe_mxfp4_w1_c1_fast")?,
            moe_mxfp4_w2_c1_lut: k("moe_mxfp4_w2_c1_lut")?,
            moe_mxfp4_w2_c1_fast: k("moe_mxfp4_w2_c1_fast")?,
            moe_mxfp4_w2_c1_shuf: k("moe_mxfp4_w2_c1_shuf")?,
            moe_mxfp4_w1_c2p: k("moe_mxfp4_w1_c2p")?,
            moe_mxfp4_w2_c2p: k("moe_mxfp4_w2_c2p")?,
            moe_mxfp4_w1_act_prefill64: k("moe_mxfp4_w1_act_prefill64")?,
            moe_mxfp4_w2_prefill64: k("moe_mxfp4_w2_prefill64")?,
            moe_mxfp4_w1_act_prefill64_b32: k("moe_mxfp4_w1_act_prefill64_b32")?,
            moe_mxfp4_w2_prefill64_b32: k("moe_mxfp4_w2_prefill64_b32")?,
            moe_mxfp4_w1_act_coalesced: k("moe_mxfp4_w1_act_coalesced")?,
            moe_mxfp4_w2_coalesced: k("moe_mxfp4_w2_coalesced")?,
            moe_mxfp4_w1_act_coalesced_decode: k("moe_mxfp4_w1_act_coalesced_decode")?,
            moe_mxfp4_w2_coalesced_decode: k("moe_mxfp4_w2_coalesced_decode")?,
            moe_reduce_topk_sum: k("moe_reduce_topk_sum")?,
            moe_reduce_topk_rmsnorm: k("moe_reduce_topk_rmsnorm")?,
            lora_sgmv_shrink: k("lora_sgmv_shrink")?,
            lora_sgmv_expand_add: k("lora_sgmv_expand_add")?,
            argmax_logits_f32: k("argmax_logits_f32")?,
            top2_logits_f32: k("top2_logits_f32")?,
            argmax_logits_f32_remap: k("argmax_logits_f32_remap")?,
            top2_logits_f32_remap: k("top2_logits_f32_remap")?,
            top2_margin_argmax_f32: k("top2_margin_argmax_f32")?,
            top2_margin_argmax_f32_remap: k("top2_margin_argmax_f32_remap")?,
            argmax_logits_f32_branch_b: k("argmax_logits_f32_branch_b")?,
            argmax_logits_f32_remap_branch_b: k("argmax_logits_f32_remap_branch_b")?,
        })
    }
}
