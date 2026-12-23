// ============================================================================
// chonkmetal/src/kernels.metal - Metal 3.2 MSL Shaders for NemoChonk-Nano-95B
//
// Compiled at runtime via MTLDevice::newLibraryWithSource (MTLLanguageVersion3_2).
// Zero Xcode / xcrun build dependency.
//
// Coverage:
//   1. Affine Q4/Q6/Q8 (group_size=64) embedding & batched GEMV/GEMM (B=1..8)
//   2. BF16 unquantized GEMM (routers, decay/beta/indexer weights)
//   3. Wide-residual 3-stream hyper-connection read+RMSNorm & write+mix
//   4. RMSNorm, MTP concat-RMSNorm, LayerNorm (DSA indexer), RoPE, SqReLU-tanh16
//   5. GDP (Gated DeltaNet, 3 Householder updates) conv1d + L2/decay + recurrent
//      step with optional MTP rollback snapshots + SiLU gate & per-head RMSNorm
//   6. DSA Lightning Indexer + Top-K selection + Paged KV write + Sparse/Dense MQA
//   7. LatentMoE router (dynamic 384/448/512 experts, top-10, normalized sigmoid)
//   8. Fused Native MXFP4 switch_mlp (register E2M1 LUT + OCP UE8M0) + weighted reduce
//   9. 4-way blended per-lane LoRA SGMV shrink / expand-add
//  10. Parallel vocab argmax (262,144 logits)
// ============================================================================

#include <metal_stdlib>
#include <metal_simdgroup>
#include <metal_simdgroup_matrix>
using namespace metal;

// ----------------------------------------------------------------------------
// Constant lookup tables & inline helpers
// ----------------------------------------------------------------------------

constant float E2M1_LUT[16] = {
     0.0f,  0.5f,  1.0f,  1.5f,  2.0f,  3.0f,  4.0f,  6.0f,
    -0.0f, -0.5f, -1.0f, -1.5f, -2.0f, -3.0f, -4.0f, -6.0f
};

// Exact FP16 E2M1 table in Apple9 hardware constant cache (2x native FP16 dot/FMA throughput!)
constant half E2M1_LUT_H[16] = {
     0.0h,  0.5h,  1.0h,  1.5h,  2.0h,  3.0h,  4.0h,  6.0h,
    -0.0h, -0.5h, -1.0h, -1.5h, -2.0h, -3.0h, -4.0h, -6.0h
};

// 256-entry byte-pair FP16 E2M1 table (512 B in constant cache): 1 lookup = 2 normal FP16 weights in natural order!
// Eliminates FP16 subnormals (0x0200), activation swizzling, prescaling, and 20-op bit-unpack chains.
constant half2 E2M1_PAIR_H[256] = {
    half2( 0.0h, 0.0h), half2( 0.5h, 0.0h), half2( 1.0h, 0.0h), half2( 1.5h, 0.0h),
    half2( 2.0h, 0.0h), half2( 3.0h, 0.0h), half2( 4.0h, 0.0h), half2( 6.0h, 0.0h),
    half2(-0.0h, 0.0h), half2(-0.5h, 0.0h), half2(-1.0h, 0.0h), half2(-1.5h, 0.0h),
    half2(-2.0h, 0.0h), half2(-3.0h, 0.0h), half2(-4.0h, 0.0h), half2(-6.0h, 0.0h),
    half2( 0.0h, 0.5h), half2( 0.5h, 0.5h), half2( 1.0h, 0.5h), half2( 1.5h, 0.5h),
    half2( 2.0h, 0.5h), half2( 3.0h, 0.5h), half2( 4.0h, 0.5h), half2( 6.0h, 0.5h),
    half2(-0.0h, 0.5h), half2(-0.5h, 0.5h), half2(-1.0h, 0.5h), half2(-1.5h, 0.5h),
    half2(-2.0h, 0.5h), half2(-3.0h, 0.5h), half2(-4.0h, 0.5h), half2(-6.0h, 0.5h),
    half2( 0.0h, 1.0h), half2( 0.5h, 1.0h), half2( 1.0h, 1.0h), half2( 1.5h, 1.0h),
    half2( 2.0h, 1.0h), half2( 3.0h, 1.0h), half2( 4.0h, 1.0h), half2( 6.0h, 1.0h),
    half2(-0.0h, 1.0h), half2(-0.5h, 1.0h), half2(-1.0h, 1.0h), half2(-1.5h, 1.0h),
    half2(-2.0h, 1.0h), half2(-3.0h, 1.0h), half2(-4.0h, 1.0h), half2(-6.0h, 1.0h),
    half2( 0.0h, 1.5h), half2( 0.5h, 1.5h), half2( 1.0h, 1.5h), half2( 1.5h, 1.5h),
    half2( 2.0h, 1.5h), half2( 3.0h, 1.5h), half2( 4.0h, 1.5h), half2( 6.0h, 1.5h),
    half2(-0.0h, 1.5h), half2(-0.5h, 1.5h), half2(-1.0h, 1.5h), half2(-1.5h, 1.5h),
    half2(-2.0h, 1.5h), half2(-3.0h, 1.5h), half2(-4.0h, 1.5h), half2(-6.0h, 1.5h),
    half2( 0.0h, 2.0h), half2( 0.5h, 2.0h), half2( 1.0h, 2.0h), half2( 1.5h, 2.0h),
    half2( 2.0h, 2.0h), half2( 3.0h, 2.0h), half2( 4.0h, 2.0h), half2( 6.0h, 2.0h),
    half2(-0.0h, 2.0h), half2(-0.5h, 2.0h), half2(-1.0h, 2.0h), half2(-1.5h, 2.0h),
    half2(-2.0h, 2.0h), half2(-3.0h, 2.0h), half2(-4.0h, 2.0h), half2(-6.0h, 2.0h),
    half2( 0.0h, 3.0h), half2( 0.5h, 3.0h), half2( 1.0h, 3.0h), half2( 1.5h, 3.0h),
    half2( 2.0h, 3.0h), half2( 3.0h, 3.0h), half2( 4.0h, 3.0h), half2( 6.0h, 3.0h),
    half2(-0.0h, 3.0h), half2(-0.5h, 3.0h), half2(-1.0h, 3.0h), half2(-1.5h, 3.0h),
    half2(-2.0h, 3.0h), half2(-3.0h, 3.0h), half2(-4.0h, 3.0h), half2(-6.0h, 3.0h),
    half2( 0.0h, 4.0h), half2( 0.5h, 4.0h), half2( 1.0h, 4.0h), half2( 1.5h, 4.0h),
    half2( 2.0h, 4.0h), half2( 3.0h, 4.0h), half2( 4.0h, 4.0h), half2( 6.0h, 4.0h),
    half2(-0.0h, 4.0h), half2(-0.5h, 4.0h), half2(-1.0h, 4.0h), half2(-1.5h, 4.0h),
    half2(-2.0h, 4.0h), half2(-3.0h, 4.0h), half2(-4.0h, 4.0h), half2(-6.0h, 4.0h),
    half2( 0.0h, 6.0h), half2( 0.5h, 6.0h), half2( 1.0h, 6.0h), half2( 1.5h, 6.0h),
    half2( 2.0h, 6.0h), half2( 3.0h, 6.0h), half2( 4.0h, 6.0h), half2( 6.0h, 6.0h),
    half2(-0.0h, 6.0h), half2(-0.5h, 6.0h), half2(-1.0h, 6.0h), half2(-1.5h, 6.0h),
    half2(-2.0h, 6.0h), half2(-3.0h, 6.0h), half2(-4.0h, 6.0h), half2(-6.0h, 6.0h),
    half2( 0.0h,-0.0h), half2( 0.5h,-0.0h), half2( 1.0h,-0.0h), half2( 1.5h,-0.0h),
    half2( 2.0h,-0.0h), half2( 3.0h,-0.0h), half2( 4.0h,-0.0h), half2( 6.0h,-0.0h),
    half2(-0.0h,-0.0h), half2(-0.5h,-0.0h), half2(-1.0h,-0.0h), half2(-1.5h,-0.0h),
    half2(-2.0h,-0.0h), half2(-3.0h,-0.0h), half2(-4.0h,-0.0h), half2(-6.0h,-0.0h),
    half2( 0.0h,-0.5h), half2( 0.5h,-0.5h), half2( 1.0h,-0.5h), half2( 1.5h,-0.5h),
    half2( 2.0h,-0.5h), half2( 3.0h,-0.5h), half2( 4.0h,-0.5h), half2( 6.0h,-0.5h),
    half2(-0.0h,-0.5h), half2(-0.5h,-0.5h), half2(-1.0h,-0.5h), half2(-1.5h,-0.5h),
    half2(-2.0h,-0.5h), half2(-3.0h,-0.5h), half2(-4.0h,-0.5h), half2(-6.0h,-0.5h),
    half2( 0.0h,-1.0h), half2( 0.5h,-1.0h), half2( 1.0h,-1.0h), half2( 1.5h,-1.0h),
    half2( 2.0h,-1.0h), half2( 3.0h,-1.0h), half2( 4.0h,-1.0h), half2( 6.0h,-1.0h),
    half2(-0.0h,-1.0h), half2(-0.5h,-1.0h), half2(-1.0h,-1.0h), half2(-1.5h,-1.0h),
    half2(-2.0h,-1.0h), half2(-3.0h,-1.0h), half2(-4.0h,-1.0h), half2(-6.0h,-1.0h),
    half2( 0.0h,-1.5h), half2( 0.5h,-1.5h), half2( 1.0h,-1.5h), half2( 1.5h,-1.5h),
    half2( 2.0h,-1.5h), half2( 3.0h,-1.5h), half2( 4.0h,-1.5h), half2( 6.0h,-1.5h),
    half2(-0.0h,-1.5h), half2(-0.5h,-1.5h), half2(-1.0h,-1.5h), half2(-1.5h,-1.5h),
    half2(-2.0h,-1.5h), half2(-3.0h,-1.5h), half2(-4.0h,-1.5h), half2(-6.0h,-1.5h),
    half2( 0.0h,-2.0h), half2( 0.5h,-2.0h), half2( 1.0h,-2.0h), half2( 1.5h,-2.0h),
    half2( 2.0h,-2.0h), half2( 3.0h,-2.0h), half2( 4.0h,-2.0h), half2( 6.0h,-2.0h),
    half2(-0.0h,-2.0h), half2(-0.5h,-2.0h), half2(-1.0h,-2.0h), half2(-1.5h,-2.0h),
    half2(-2.0h,-2.0h), half2(-3.0h,-2.0h), half2(-4.0h,-2.0h), half2(-6.0h,-2.0h),
    half2( 0.0h,-3.0h), half2( 0.5h,-3.0h), half2( 1.0h,-3.0h), half2( 1.5h,-3.0h),
    half2( 2.0h,-3.0h), half2( 3.0h,-3.0h), half2( 4.0h,-3.0h), half2( 6.0h,-3.0h),
    half2(-0.0h,-3.0h), half2(-0.5h,-3.0h), half2(-1.0h,-3.0h), half2(-1.5h,-3.0h),
    half2(-2.0h,-3.0h), half2(-3.0h,-3.0h), half2(-4.0h,-3.0h), half2(-6.0h,-3.0h),
    half2( 0.0h,-4.0h), half2( 0.5h,-4.0h), half2( 1.0h,-4.0h), half2( 1.5h,-4.0h),
    half2( 2.0h,-4.0h), half2( 3.0h,-4.0h), half2( 4.0h,-4.0h), half2( 6.0h,-4.0h),
    half2(-0.0h,-4.0h), half2(-0.5h,-4.0h), half2(-1.0h,-4.0h), half2(-1.5h,-4.0h),
    half2(-2.0h,-4.0h), half2(-3.0h,-4.0h), half2(-4.0h,-4.0h), half2(-6.0h,-4.0h),
    half2( 0.0h,-6.0h), half2( 0.5h,-6.0h), half2( 1.0h,-6.0h), half2( 1.5h,-6.0h),
    half2( 2.0h,-6.0h), half2( 3.0h,-6.0h), half2( 4.0h,-6.0h), half2( 6.0h,-6.0h),
    half2(-0.0h,-6.0h), half2(-0.5h,-6.0h), half2(-1.0h,-6.0h), half2(-1.5h,-6.0h),
    half2(-2.0h,-6.0h), half2(-3.0h,-6.0h), half2(-4.0h,-6.0h), half2(-6.0h,-6.0h)
};

// OCP MX v1.0 UE8M0 exponent -> IEEE-754 float32 scale:
//   e == 0   -> 2^-127 (0x00400000 subnormal)
//   1..254   -> 2^(e - 127) = (uint(e) << 23)
//   e == 255 -> NaN
static inline float ue8m0_to_f32(uchar e) {
    uint bits = (e == 0u) ? 0x00400000u : ((e == 255u) ? 0x7FC00000u : (uint(e) << 23u));
    return as_type<float>(bits);
}

static inline float clamped_sq_relu(float x, float limit) {
    if (limit > 0.0f) {
        x = limit * tanh(x / limit);
    }
    x = max(x, 0.0f);
    return x * x;
}

static inline float silu_f32(float x) {
    return x / (1.0f + exp(-x));
}

static inline float softplus_f32(float x) {
    return (x > 20.0f) ? x : log(1.0f + exp(x));
}

// ----------------------------------------------------------------------------
// 1. Embeddings (Q4/Q6/Q8 g64 + BF16) -> 3-stream Wide Residual Init
// ----------------------------------------------------------------------------

struct EmbedParams {
    uint M;
    uint hidden;
    uint group_size;
    uint bits;          // 4, 6, 8, or 16 (BF16)
    uint num_residuals; // 3 for NemoChonk-Nano
};

static inline float read_embed_elem(
    device const uint*   w_u32,
    device const bfloat* w_bf16,
    device const bfloat* scales,
    device const bfloat* biases,
    uint tok,
    uint d,
    uint hidden,
    uint group_size,
    uint bits)
{
    if (bits == 16u) {
        return float(w_bf16[(ulong)tok * hidden + d]);
    }
    uint g = d / group_size;
    uint groups = hidden / group_size;
    ulong sb_off = (ulong)tok * groups + g;
    float s = float(scales[sb_off]);
    float b = float(biases[sb_off]);

    float q = 0.0f;
    if (bits == 4u) {
        uint packed_cols = hidden >> 3u;
        uint word = w_u32[(ulong)tok * packed_cols + (d >> 3u)];
        q = float((word >> ((d & 7u) * 4u)) & 0xFu);
    } else if (bits == 8u) {
        uint packed_cols = hidden >> 2u;
        uint word = w_u32[(ulong)tok * packed_cols + (d >> 2u)];
        q = float((word >> ((d & 3u) * 8u)) & 0xFFu);
    } else {
        // 6-bit MLX tightly packed bitstream: 6 * d bits into row of (hidden * 6 / 32) u32 words
        uint packed_cols = (hidden * 6u) >> 5u;
        ulong row_base = (ulong)tok * packed_cols;
        uint bit_pos = d * 6u;
        uint wi = bit_pos >> 5u;
        uint bo = bit_pos & 31u;
        uint raw = (bo <= 26u)
            ? ((w_u32[row_base + wi] >> bo) & 0x3Fu)
            : (((w_u32[row_base + wi] >> bo) | (w_u32[row_base + wi + 1u] << (32u - bo))) & 0x3Fu);
        q = float(raw);
    }
    return fma(q, s, b);
}

kernel void embed_affine_init_3streams(
    device const uint*   token_ids  [[buffer(0)]],
    device const uint*   w_u32      [[buffer(1)]],
    device const bfloat* scales     [[buffer(2)]],
    device const bfloat* biases     [[buffer(3)]],
    device       bfloat* out_bf16   [[buffer(4)]],
    device       float*  out_stream [[buffer(5)]],
    constant EmbedParams& p         [[buffer(6)]],
    uint2 gid [[thread_position_in_grid]])
{
    uint d = gid.x;
    uint m = gid.y;
    if (m >= p.M || d >= p.hidden) return;

    device const bfloat* w_bf16 = reinterpret_cast<device const bfloat*>(w_u32);
    uint tok = token_ids[m];
    float v = read_embed_elem(w_u32, w_bf16, scales, biases, tok, d, p.hidden, p.group_size, p.bits);
    bfloat bv = bfloat(v);
    out_bf16[(ulong)m * p.hidden + d] = bv;

    float fv = float(bv);
    ulong base = (ulong)m * (ulong)p.num_residuals * p.hidden;
    for (uint s = 0u; s < p.num_residuals; ++s) {
        out_stream[base + (ulong)s * p.hidden + d] = fv;
    }
}

kernel void embed_affine_bf16(
    device const uint*   token_ids [[buffer(0)]],
    device const uint*   w_u32     [[buffer(1)]],
    device const bfloat* scales    [[buffer(2)]],
    device const bfloat* biases    [[buffer(3)]],
    device       bfloat* out_bf16  [[buffer(4)]],
    constant EmbedParams& p        [[buffer(5)]],
    uint2 gid [[thread_position_in_grid]])
{
    uint d = gid.x;
    uint m = gid.y;
    if (m >= p.M || d >= p.hidden) return;
    device const bfloat* w_bf16 = reinterpret_cast<device const bfloat*>(w_u32);
    float v = read_embed_elem(w_u32, w_bf16, scales, biases, token_ids[m], d, p.hidden, p.group_size, p.bits);
    out_bf16[(ulong)m * p.hidden + d] = bfloat(v);
}

struct CopyRowsParams {
    uint count;
    uint dim;
};

// In-pass row gather/scatter copy so forward_trunk captures mtp_last_hidden without an extra blit sync!
// Grid: Threads((dim, count, 1), tg=(256, 1, 1))
kernel void copy_bf16_rows(
    device const bfloat* src      [[buffer(0)]],
    device       bfloat* dst      [[buffer(1)]],
    device const uint*   src_rows [[buffer(2)]],
    device const uint*   dst_rows [[buffer(3)]],
    constant CopyRowsParams& p    [[buffer(4)]],
    uint2 gid [[thread_position_in_grid]])
{
    uint d = gid.x;
    uint i = gid.y;
    if (i >= p.count || d >= p.dim) return;
    dst[(ulong)dst_rows[i] * p.dim + d] = src[(ulong)src_rows[i] * p.dim + d];
}

// ----------------------------------------------------------------------------
// 2. Wide-Residual 3-Stream Hyper-Connection Read+RMSNorm & Write+Mix
// ----------------------------------------------------------------------------

struct WideResParams {
    uint  M;
    uint  hidden;
    uint  num_residuals;
    float eps;
};

// Grid: Threadgroups((M, 1, 1), tg=(256, 1, 1))
kernel void wide_res_read_rmsnorm(
    device const float*  streams [[buffer(0)]], // [M, S, H]
    device const float*  read_w  [[buffer(1)]], // [S]
    device const bfloat* norm_w  [[buffer(2)]], // [H]
    device       bfloat* out     [[buffer(3)]], // [M, H]
    constant WideResParams& p    [[buffer(4)]],
    uint tg_id [[threadgroup_position_in_grid]],
    uint tid   [[thread_index_in_threadgroup]],
    uint sg_id [[simdgroup_index_in_threadgroup]],
    uint lane  [[thread_index_in_simdgroup]])
{
    uint m = tg_id;
    if (m >= p.M) return;

    ulong base = (ulong)m * (ulong)p.num_residuals * p.hidden;
    float rw0 = read_w[0];
    float rw1 = (p.num_residuals > 1u) ? read_w[1] : 0.0f;
    float rw2 = (p.num_residuals > 2u) ? read_w[2] : 0.0f;

    // Zero-spill coalesced float4 fast path for NemoChonk-Nano (hidden == 3072, num_residuals == 3):
    // Reads streams ONCE into registers (halves HBM traffic vs 2-pass scalar loop!).
    if (p.hidden == 3072u && p.num_residuals == 3u) {
        ulong b0 = base;
        ulong b1 = base + 3072ul;
        ulong b2 = base + 6144ul;
        uint c0 = tid * 4u;
        uint c1 = (tid + 256u) * 4u;
        uint c2 = (tid + 512u) * 4u;

        float4 v0 = fma(rw2, *reinterpret_cast<device const float4*>(streams + b2 + c0),
                    fma(rw1, *reinterpret_cast<device const float4*>(streams + b1 + c0),
                        rw0 * *reinterpret_cast<device const float4*>(streams + b0 + c0)));
        float4 v1 = fma(rw2, *reinterpret_cast<device const float4*>(streams + b2 + c1),
                    fma(rw1, *reinterpret_cast<device const float4*>(streams + b1 + c1),
                        rw0 * *reinterpret_cast<device const float4*>(streams + b0 + c1)));
        float4 v2 = fma(rw2, *reinterpret_cast<device const float4*>(streams + b2 + c2),
                    fma(rw1, *reinterpret_cast<device const float4*>(streams + b1 + c2),
                        rw0 * *reinterpret_cast<device const float4*>(streams + b0 + c2)));

        float sq = simd_sum(dot(v0, v0) + dot(v1, v1) + dot(v2, v2));
        threadgroup float sg_sums[8];
        if (lane == 0u) sg_sums[sg_id] = sq;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (sg_id == 0u) {
            float t = simd_sum((lane < 8u) ? sg_sums[lane] : 0.0f);
            if (lane == 0u) sg_sums[0] = rsqrt(t * (1.0f / 3072.0f) + p.eps);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        float inv_rms = sg_sums[0];

        device bfloat* y = out + (ulong)m * 3072ul;
        *reinterpret_cast<device bfloat4*>(y + c0) = bfloat4(v0 * inv_rms * float4(*reinterpret_cast<device const bfloat4*>(norm_w + c0)));
        *reinterpret_cast<device bfloat4*>(y + c1) = bfloat4(v1 * inv_rms * float4(*reinterpret_cast<device const bfloat4*>(norm_w + c1)));
        *reinterpret_cast<device bfloat4*>(y + c2) = bfloat4(v2 * inv_rms * float4(*reinterpret_cast<device const bfloat4*>(norm_w + c2)));
        return;
    }

    float sum_sq = 0.0f;
    for (uint d = tid; d < p.hidden; d += 256u) {
        float acc = rw0 * streams[base + d];
        if (p.num_residuals > 1u) acc = fma(rw1, streams[base + p.hidden + d], acc);
        if (p.num_residuals > 2u) acc = fma(rw2, streams[base + 2ul * p.hidden + d], acc);
        for (uint s = 3u; s < p.num_residuals; ++s) {
            acc = fma(read_w[s], streams[base + (ulong)s * p.hidden + d], acc);
        }
        sum_sq = fma(acc, acc, sum_sq);
    }

    sum_sq = simd_sum(sum_sq);
    threadgroup float sg_sums[8];
    if (lane == 0u) sg_sums[sg_id] = sum_sq;
    threadgroup_barrier(mem_flags::mem_threadgroup);

    float total_sq = 0.0f;
    if (sg_id == 0u) {
        total_sq = (lane < 8u) ? sg_sums[lane] : 0.0f;
        total_sq = simd_sum(total_sq);
        if (lane == 0u) sg_sums[0] = rsqrt(total_sq / float(p.hidden) + p.eps);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float inv_rms = sg_sums[0];

    device bfloat* out_row = out + (ulong)m * p.hidden;
    for (uint d = tid; d < p.hidden; d += 256u) {
        float acc = rw0 * streams[base + d];
        if (p.num_residuals > 1u) acc = fma(rw1, streams[base + p.hidden + d], acc);
        if (p.num_residuals > 2u) acc = fma(rw2, streams[base + 2ul * p.hidden + d], acc);
        for (uint s = 3u; s < p.num_residuals; ++s) {
            acc = fma(read_w[s], streams[base + (ulong)s * p.hidden + d], acc);
        }
        out_row[d] = bfloat(acc * inv_rms * float(norm_w[d]));
    }
}

// Fused dual wide-residual read + RMSNorm for all 28 LatentMoE layers:
// Reads [M, 3, 3072] FP32 streams ONCE into registers and writes BOTH pre-mixer `out0` AND pre-shortcut `out1`!
// Grid: Threadgroups((M, 1, 1), tg=(256, 1, 1))
kernel void wide_res_read_rmsnorm_dual(
    device const float*  streams [[buffer(0)]], // [M, S, H]
    device const float*  read_w0 [[buffer(1)]], // [S]
    device const bfloat* norm_w0 [[buffer(2)]], // [H]
    device       bfloat* out0    [[buffer(3)]], // [M, H]
    device const float*  read_w1 [[buffer(4)]], // [S]
    device const bfloat* norm_w1 [[buffer(5)]], // [H]
    device       bfloat* out1    [[buffer(6)]], // [M, H]
    constant WideResParams& p    [[buffer(7)]],
    uint tg_id [[threadgroup_position_in_grid]],
    uint tid   [[thread_index_in_threadgroup]],
    uint sg_id [[simdgroup_index_in_threadgroup]],
    uint lane  [[thread_index_in_simdgroup]])
{
    uint m = tg_id;
    if (m >= p.M) return;

    ulong base = (ulong)m * (ulong)p.num_residuals * p.hidden;
    float a_rw0 = read_w0[0];
    float a_rw1 = (p.num_residuals > 1u) ? read_w0[1] : 0.0f;
    float a_rw2 = (p.num_residuals > 2u) ? read_w0[2] : 0.0f;

    float b_rw0 = read_w1[0];
    float b_rw1 = (p.num_residuals > 1u) ? read_w1[1] : 0.0f;
    float b_rw2 = (p.num_residuals > 2u) ? read_w1[2] : 0.0f;

    // Zero-spill coalesced float4 fast path for NemoChonk-Nano (hidden == 3072, num_residuals == 3):
    // 256 threads x 3 float4s = 3072 elems -> 100% coalesced 16-byte loads, ZERO register-array spill!
    if (p.hidden == 3072u && p.num_residuals == 3u) {
        ulong b0 = base;
        ulong b1 = base + 3072ul;
        ulong b2 = base + 6144ul;
        uint c0 = tid * 4u;
        uint c1 = (tid + 256u) * 4u;
        uint c2 = (tid + 512u) * 4u;

        float4 s0_0 = *reinterpret_cast<device const float4*>(streams + b0 + c0);
        float4 s1_0 = *reinterpret_cast<device const float4*>(streams + b1 + c0);
        float4 s2_0 = *reinterpret_cast<device const float4*>(streams + b2 + c0);
        float4 v0_0 = fma(a_rw2, s2_0, fma(a_rw1, s1_0, a_rw0 * s0_0));
        float4 v1_0 = fma(b_rw2, s2_0, fma(b_rw1, s1_0, b_rw0 * s0_0));

        float4 s0_1 = *reinterpret_cast<device const float4*>(streams + b0 + c1);
        float4 s1_1 = *reinterpret_cast<device const float4*>(streams + b1 + c1);
        float4 s2_1 = *reinterpret_cast<device const float4*>(streams + b2 + c1);
        float4 v0_1 = fma(a_rw2, s2_1, fma(a_rw1, s1_1, a_rw0 * s0_1));
        float4 v1_1 = fma(b_rw2, s2_1, fma(b_rw1, s1_1, b_rw0 * s0_1));

        float4 s0_2 = *reinterpret_cast<device const float4*>(streams + b0 + c2);
        float4 s1_2 = *reinterpret_cast<device const float4*>(streams + b1 + c2);
        float4 s2_2 = *reinterpret_cast<device const float4*>(streams + b2 + c2);
        float4 v0_2 = fma(a_rw2, s2_2, fma(a_rw1, s1_2, a_rw0 * s0_2));
        float4 v1_2 = fma(b_rw2, s2_2, fma(b_rw1, s1_2, b_rw0 * s0_2));

        float sq0 = dot(v0_0, v0_0) + dot(v0_1, v0_1) + dot(v0_2, v0_2);
        float sq1 = dot(v1_0, v1_0) + dot(v1_1, v1_1) + dot(v1_2, v1_2);
        sq0 = simd_sum(sq0);
        sq1 = simd_sum(sq1);
        threadgroup float sg0[8], sg1[8];
        if (lane == 0u) { sg0[sg_id] = sq0; sg1[sg_id] = sq1; }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (sg_id == 0u) {
            float t0 = simd_sum((lane < 8u) ? sg0[lane] : 0.0f);
            float t1 = simd_sum((lane < 8u) ? sg1[lane] : 0.0f);
            if (lane == 0u) {
                sg0[0] = rsqrt(t0 * (1.0f / 3072.0f) + p.eps);
                sg1[0] = rsqrt(t1 * (1.0f / 3072.0f) + p.eps);
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        float inv0 = sg0[0];
        float inv1 = sg1[0];

        device bfloat* y0 = out0 + (ulong)m * 3072ul;
        device bfloat* y1 = out1 + (ulong)m * 3072ul;
        *reinterpret_cast<device bfloat4*>(y0 + c0) = bfloat4(v0_0 * inv0 * float4(*reinterpret_cast<device const bfloat4*>(norm_w0 + c0)));
        *reinterpret_cast<device bfloat4*>(y0 + c1) = bfloat4(v0_1 * inv0 * float4(*reinterpret_cast<device const bfloat4*>(norm_w0 + c1)));
        *reinterpret_cast<device bfloat4*>(y0 + c2) = bfloat4(v0_2 * inv0 * float4(*reinterpret_cast<device const bfloat4*>(norm_w0 + c2)));
        *reinterpret_cast<device bfloat4*>(y1 + c0) = bfloat4(v1_0 * inv1 * float4(*reinterpret_cast<device const bfloat4*>(norm_w1 + c0)));
        *reinterpret_cast<device bfloat4*>(y1 + c1) = bfloat4(v1_1 * inv1 * float4(*reinterpret_cast<device const bfloat4*>(norm_w1 + c1)));
        *reinterpret_cast<device bfloat4*>(y1 + c2) = bfloat4(v1_2 * inv1 * float4(*reinterpret_cast<device const bfloat4*>(norm_w1 + c2)));
        return;
    }

    // Generic fallback for non-3072 / non-3-stream configs (zero stack-array spill!)
    float sq0 = 0.0f;
    float sq1 = 0.0f;
    for (uint d = tid; d < p.hidden; d += 256u) {
        float s0 = streams[base + d];
        float s1 = (p.num_residuals > 1u) ? streams[base + p.hidden + d] : 0.0f;
        float s2 = (p.num_residuals > 2u) ? streams[base + 2ul * p.hidden + d] : 0.0f;
        float v0 = fma(a_rw2, s2, fma(a_rw1, s1, a_rw0 * s0));
        float v1 = fma(b_rw2, s2, fma(b_rw1, s1, b_rw0 * s0));
        for (uint s = 3u; s < p.num_residuals; ++s) {
            float sv = streams[base + (ulong)s * p.hidden + d];
            v0 = fma(read_w0[s], sv, v0);
            v1 = fma(read_w1[s], sv, v1);
        }
        sq0 = fma(v0, v0, sq0);
        sq1 = fma(v1, v1, sq1);
    }

    sq0 = simd_sum(sq0);
    sq1 = simd_sum(sq1);
    threadgroup float sg0[8], sg1[8];
    if (lane == 0u) {
        sg0[sg_id] = sq0;
        sg1[sg_id] = sq1;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (sg_id == 0u) {
        float t0 = simd_sum((lane < 8u) ? sg0[lane] : 0.0f);
        float t1 = simd_sum((lane < 8u) ? sg1[lane] : 0.0f);
        if (lane == 0u) {
            sg0[0] = rsqrt(t0 / float(p.hidden) + p.eps);
            sg1[0] = rsqrt(t1 / float(p.hidden) + p.eps);
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float inv0 = sg0[0];
    float inv1 = sg1[0];

    device bfloat* y0 = out0 + (ulong)m * p.hidden;
    device bfloat* y1 = out1 + (ulong)m * p.hidden;
    for (uint d = tid; d < p.hidden; d += 256u) {
        float s0 = streams[base + d];
        float s1 = (p.num_residuals > 1u) ? streams[base + p.hidden + d] : 0.0f;
        float s2 = (p.num_residuals > 2u) ? streams[base + 2ul * p.hidden + d] : 0.0f;
        float v0 = fma(a_rw2, s2, fma(a_rw1, s1, a_rw0 * s0));
        float v1 = fma(b_rw2, s2, fma(b_rw1, s1, b_rw0 * s0));
        for (uint s = 3u; s < p.num_residuals; ++s) {
            float sv = streams[base + (ulong)s * p.hidden + d];
            v0 = fma(read_w0[s], sv, v0);
            v1 = fma(read_w1[s], sv, v1);
        }
        y0[d] = bfloat(v0 * inv0 * float(norm_w0[d]));
        y1[d] = bfloat(v1 * inv1 * float(norm_w1[d]));
    }
}

// Coalesced float4/bfloat4 wide-residual write+mix (4x fewer threads & 16-byte HBM transfers across 68 calls/pass!)
// Grid: Threads(((hidden + 3) / 4, M, 1), tg=(256, 1, 1))
kernel void wide_res_write_mix(
    device       float*  streams  [[buffer(0)]], // [M, S, H] in-place
    device const float*  retain_w [[buffer(1)]], // [S]
    device const float*  write_w  [[buffer(2)]], // [S]
    device const bfloat* update   [[buffer(3)]], // [M, H]
    constant WideResParams& p     [[buffer(4)]],
    uint2 gid [[thread_position_in_grid]])
{
    uint d = gid.x * 4u;
    uint m = gid.y;
    if (m >= p.M || d >= p.hidden) return;
    ulong base = (ulong)m * (ulong)p.num_residuals * p.hidden;
    if (d + 3u < p.hidden) {
        float4 u = float4(*reinterpret_cast<device const bfloat4*>(update + (ulong)m * p.hidden + d));
        if (p.num_residuals == 3u) {
            float rw0 = retain_w[0], rw1 = retain_w[1], rw2 = retain_w[2];
            float ww0 = write_w[0],  ww1 = write_w[1],  ww2 = write_w[2];
            device float4* s0 = reinterpret_cast<device float4*>(streams + base + d);
            device float4* s1 = reinterpret_cast<device float4*>(streams + base + p.hidden + d);
            device float4* s2 = reinterpret_cast<device float4*>(streams + base + 2ul * p.hidden + d);
            *s0 = fma(float4(rw0), *s0, ww0 * u);
            *s1 = fma(float4(rw1), *s1, ww1 * u);
            *s2 = fma(float4(rw2), *s2, ww2 * u);
        } else {
            for (uint s = 0u; s < p.num_residuals; ++s) {
                device float4* sp = reinterpret_cast<device float4*>(streams + base + (ulong)s * p.hidden + d);
                *sp = fma(float4(retain_w[s]), *sp, write_w[s] * u);
            }
        }
        return;
    }
    for (uint j = d; j < p.hidden; ++j) {
        float u = float(update[(ulong)m * p.hidden + j]);
        for (uint s = 0u; s < p.num_residuals; ++s) {
            ulong idx = base + (ulong)s * p.hidden + j;
            streams[idx] = fma(retain_w[s], streams[idx], write_w[s] * u);
        }
    }
}

// Fused `u = bfloat(a + b)` + 3-stream wide-residual write+mix for all 28 LatentMoE trunk layers!
// Eliminates 28 `add_bf16_inplace` dispatches, 28 pipeline drains, and 28 `ffn_out` roundtrips/pass!
// Grid: Threads(((hidden + 3) / 4, M, 1), tg=(256, 1, 1))
kernel void wide_res_write_mix_add2(
    device       float*  streams  [[buffer(0)]], // [M, S, H] in-place
    device const float*  retain_w [[buffer(1)]], // [S]
    device const float*  write_w  [[buffer(2)]], // [S]
    device const bfloat* upd_a    [[buffer(3)]], // [M, H]
    device const bfloat* upd_b    [[buffer(4)]], // [M, H]
    constant WideResParams& p     [[buffer(5)]],
    uint2 gid [[thread_position_in_grid]])
{
    uint d = gid.x * 4u;
    uint m = gid.y;
    if (m >= p.M || d >= p.hidden) return;
    ulong base = (ulong)m * (ulong)p.num_residuals * p.hidden;
    ulong u_off = (ulong)m * p.hidden + d;
    if (d + 3u < p.hidden) {
        float4 ua = float4(*reinterpret_cast<device const bfloat4*>(upd_a + u_off));
        float4 ub = float4(*reinterpret_cast<device const bfloat4*>(upd_b + u_off));
        float4 u = float4(bfloat4(ua + ub));
        if (p.num_residuals == 3u) {
            float rw0 = retain_w[0], rw1 = retain_w[1], rw2 = retain_w[2];
            float ww0 = write_w[0],  ww1 = write_w[1],  ww2 = write_w[2];
            device float4* s0 = reinterpret_cast<device float4*>(streams + base + d);
            device float4* s1 = reinterpret_cast<device float4*>(streams + base + p.hidden + d);
            device float4* s2 = reinterpret_cast<device float4*>(streams + base + 2ul * p.hidden + d);
            *s0 = fma(float4(rw0), *s0, ww0 * u);
            *s1 = fma(float4(rw1), *s1, ww1 * u);
            *s2 = fma(float4(rw2), *s2, ww2 * u);
        } else {
            for (uint s = 0u; s < p.num_residuals; ++s) {
                device float4* sp = reinterpret_cast<device float4*>(streams + base + (ulong)s * p.hidden + d);
                *sp = fma(float4(retain_w[s]), *sp, write_w[s] * u);
            }
        }
        return;
    }
    for (uint j = d; j < p.hidden; ++j) {
        float u = float(bfloat(float(upd_a[(ulong)m * p.hidden + j]) + float(upd_b[(ulong)m * p.hidden + j])));
        for (uint s = 0u; s < p.num_residuals; ++s) {
            ulong idx = base + (ulong)s * p.hidden + j;
            streams[idx] = fma(retain_w[s], streams[idx], write_w[s] * u);
        }
    }
}

struct WideResWriteReadParams {
    uint  M;
    uint  hidden;
    uint  num_residuals;
    uint  add2; // 0 = upd_a only, 1 = bfloat(upd_a + upd_b)
    float eps;
};

// Fused wide-residual write(+add2) + next read + RMSNorm!
// Eliminates 80 pipeline drains and 5.7 MB/tok of FP32 streams HBM traffic across the 40-layer trunk!
// Grid: Threadgroups((M, 1, 1), tg=(256, 1, 1))
kernel void wide_res_write_read_rmsnorm(
    device       float*  streams  [[buffer(0)]], // [M, S, H] in-place updated
    device const float*  retain_w [[buffer(1)]], // [S]
    device const float*  write_w  [[buffer(2)]], // [S]
    device const bfloat* upd_a    [[buffer(3)]], // [M, H]
    device const bfloat* upd_b    [[buffer(4)]], // [M, H] (only read when p.add2 != 0)
    device const float*  read_w0  [[buffer(5)]], // [S]
    device const bfloat* norm_w0  [[buffer(6)]], // [H]
    device       bfloat* out0     [[buffer(7)]], // [M, H]
    constant WideResWriteReadParams& p [[buffer(8)]],
    uint tg_id [[threadgroup_position_in_grid]],
    uint tid   [[thread_index_in_threadgroup]],
    uint sg_id [[simdgroup_index_in_threadgroup]],
    uint lane  [[thread_index_in_simdgroup]])
{
    uint m = tg_id;
    if (m >= p.M) return;

    ulong base = (ulong)m * (ulong)p.num_residuals * p.hidden;
    ulong row_off = (ulong)m * p.hidden;

    if (p.hidden == 3072u && p.num_residuals == 3u) {
        float rt0 = retain_w[0], rt1 = retain_w[1], rt2 = retain_w[2];
        float ww0 = write_w[0],  ww1 = write_w[1],  ww2 = write_w[2];
        float nr0 = read_w0[0],  nr1 = read_w0[1],  nr2 = read_w0[2];

        ulong b0 = base;
        ulong b1 = base + 3072ul;
        ulong b2 = base + 6144ul;
        uint c0 = tid * 4u;
        uint c1 = (tid + 256u) * 4u;
        uint c2 = (tid + 512u) * 4u;

        float4 v0, v1, v2;
        {
            float4 ua = float4(*reinterpret_cast<device const bfloat4*>(upd_a + row_off + c0));
            float4 u = (p.add2 != 0u) ? float4(bfloat4(ua + float4(*reinterpret_cast<device const bfloat4*>(upd_b + row_off + c0)))) : ua;
            device float4* p0 = reinterpret_cast<device float4*>(streams + b0 + c0);
            device float4* p1 = reinterpret_cast<device float4*>(streams + b1 + c0);
            device float4* p2 = reinterpret_cast<device float4*>(streams + b2 + c0);
            float4 s0 = fma(float4(rt0), *p0, ww0 * u);
            float4 s1 = fma(float4(rt1), *p1, ww1 * u);
            float4 s2 = fma(float4(rt2), *p2, ww2 * u);
            *p0 = s0; *p1 = s1; *p2 = s2;
            v0 = fma(nr2, s2, fma(nr1, s1, nr0 * s0));
        }
        {
            float4 ua = float4(*reinterpret_cast<device const bfloat4*>(upd_a + row_off + c1));
            float4 u = (p.add2 != 0u) ? float4(bfloat4(ua + float4(*reinterpret_cast<device const bfloat4*>(upd_b + row_off + c1)))) : ua;
            device float4* p0 = reinterpret_cast<device float4*>(streams + b0 + c1);
            device float4* p1 = reinterpret_cast<device float4*>(streams + b1 + c1);
            device float4* p2 = reinterpret_cast<device float4*>(streams + b2 + c1);
            float4 s0 = fma(float4(rt0), *p0, ww0 * u);
            float4 s1 = fma(float4(rt1), *p1, ww1 * u);
            float4 s2 = fma(float4(rt2), *p2, ww2 * u);
            *p0 = s0; *p1 = s1; *p2 = s2;
            v1 = fma(nr2, s2, fma(nr1, s1, nr0 * s0));
        }
        {
            float4 ua = float4(*reinterpret_cast<device const bfloat4*>(upd_a + row_off + c2));
            float4 u = (p.add2 != 0u) ? float4(bfloat4(ua + float4(*reinterpret_cast<device const bfloat4*>(upd_b + row_off + c2)))) : ua;
            device float4* p0 = reinterpret_cast<device float4*>(streams + b0 + c2);
            device float4* p1 = reinterpret_cast<device float4*>(streams + b1 + c2);
            device float4* p2 = reinterpret_cast<device float4*>(streams + b2 + c2);
            float4 s0 = fma(float4(rt0), *p0, ww0 * u);
            float4 s1 = fma(float4(rt1), *p1, ww1 * u);
            float4 s2 = fma(float4(rt2), *p2, ww2 * u);
            *p0 = s0; *p1 = s1; *p2 = s2;
            v2 = fma(nr2, s2, fma(nr1, s1, nr0 * s0));
        }

        float sq = simd_sum(dot(v0, v0) + dot(v1, v1) + dot(v2, v2));
        threadgroup float sg_sums[8];
        if (lane == 0u) sg_sums[sg_id] = sq;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (sg_id == 0u) {
            float t = simd_sum((lane < 8u) ? sg_sums[lane] : 0.0f);
            if (lane == 0u) sg_sums[0] = rsqrt(t * (1.0f / 3072.0f) + p.eps);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        float inv0 = sg_sums[0];

        device bfloat* y0 = out0 + row_off;
        *reinterpret_cast<device bfloat4*>(y0 + c0) = bfloat4(v0 * inv0 * float4(*reinterpret_cast<device const bfloat4*>(norm_w0 + c0)));
        *reinterpret_cast<device bfloat4*>(y0 + c1) = bfloat4(v1 * inv0 * float4(*reinterpret_cast<device const bfloat4*>(norm_w0 + c1)));
        *reinterpret_cast<device bfloat4*>(y0 + c2) = bfloat4(v2 * inv0 * float4(*reinterpret_cast<device const bfloat4*>(norm_w0 + c2)));
        return;
    }

    float sq = 0.0f;
    for (uint d = tid; d < p.hidden; d += 256u) {
        float u = (p.add2 != 0u)
            ? float(bfloat(float(upd_a[row_off + d]) + float(upd_b[row_off + d])))
            : float(upd_a[row_off + d]);
        float v = 0.0f;
        for (uint s = 0u; s < p.num_residuals; ++s) {
            ulong idx = base + (ulong)s * p.hidden + d;
            float ns = fma(retain_w[s], streams[idx], write_w[s] * u);
            streams[idx] = ns;
            v = fma(read_w0[s], ns, v);
        }
        sq = fma(v, v, sq);
    }
    sq = simd_sum(sq);
    threadgroup float sg_sums[8];
    if (lane == 0u) sg_sums[sg_id] = sq;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (sg_id == 0u) {
        float t = simd_sum((lane < 8u) ? sg_sums[lane] : 0.0f);
        if (lane == 0u) sg_sums[0] = rsqrt(t / float(p.hidden) + p.eps);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float inv0 = sg_sums[0];
    device bfloat* y0 = out0 + row_off;
    for (uint d = tid; d < p.hidden; d += 256u) {
        float v = 0.0f;
        for (uint s = 0u; s < p.num_residuals; ++s) {
            v = fma(read_w0[s], streams[base + (ulong)s * p.hidden + d], v);
        }
        y0[d] = bfloat(v * inv0 * float(norm_w0[d]));
    }
}

// Fused wide-residual write(+add2) + dual next read + RMSNorm (mixer input + MoE shortcut input)!
// Grid: Threadgroups((M, 1, 1), tg=(256, 1, 1))
kernel void wide_res_write_read_rmsnorm_dual(
    device       float*  streams  [[buffer(0)]], // [M, S, H] in-place updated
    device const float*  retain_w [[buffer(1)]], // [S]
    device const float*  write_w  [[buffer(2)]], // [S]
    device const bfloat* upd_a    [[buffer(3)]], // [M, H]
    device const bfloat* upd_b    [[buffer(4)]], // [M, H] (only read when p.add2 != 0)
    device const float*  read_w0  [[buffer(5)]], // [S]
    device const bfloat* norm_w0  [[buffer(6)]], // [H]
    device       bfloat* out0     [[buffer(7)]], // [M, H]
    device const float*  read_w1  [[buffer(8)]], // [S]
    device const bfloat* norm_w1  [[buffer(9)]], // [H]
    device       bfloat* out1     [[buffer(10)]], // [M, H]
    constant WideResWriteReadParams& p [[buffer(11)]],
    uint tg_id [[threadgroup_position_in_grid]],
    uint tid   [[thread_index_in_threadgroup]],
    uint sg_id [[simdgroup_index_in_threadgroup]],
    uint lane  [[thread_index_in_simdgroup]])
{
    uint m = tg_id;
    if (m >= p.M) return;

    ulong base = (ulong)m * (ulong)p.num_residuals * p.hidden;
    ulong row_off = (ulong)m * p.hidden;

    if (p.hidden == 3072u && p.num_residuals == 3u) {
        float rt0 = retain_w[0], rt1 = retain_w[1], rt2 = retain_w[2];
        float ww0 = write_w[0],  ww1 = write_w[1],  ww2 = write_w[2];
        float a0 = read_w0[0], a1 = read_w0[1], a2 = read_w0[2];
        float b_0 = read_w1[0], b_1 = read_w1[1], b_2 = read_w1[2];

        ulong sbase0 = base;
        ulong sbase1 = base + 3072ul;
        ulong sbase2 = base + 6144ul;
        uint c0 = tid * 4u;
        uint c1 = (tid + 256u) * 4u;
        uint c2 = (tid + 512u) * 4u;

        float4 v0_0, v0_1, v0_2, v1_0, v1_1, v1_2;
        {
            float4 ua = float4(*reinterpret_cast<device const bfloat4*>(upd_a + row_off + c0));
            float4 u = (p.add2 != 0u) ? float4(bfloat4(ua + float4(*reinterpret_cast<device const bfloat4*>(upd_b + row_off + c0)))) : ua;
            device float4* p0 = reinterpret_cast<device float4*>(streams + sbase0 + c0);
            device float4* p1 = reinterpret_cast<device float4*>(streams + sbase1 + c0);
            device float4* p2 = reinterpret_cast<device float4*>(streams + sbase2 + c0);
            float4 s0 = fma(float4(rt0), *p0, ww0 * u);
            float4 s1 = fma(float4(rt1), *p1, ww1 * u);
            float4 s2 = fma(float4(rt2), *p2, ww2 * u);
            *p0 = s0; *p1 = s1; *p2 = s2;
            v0_0 = fma(a2, s2, fma(a1, s1, a0 * s0));
            v1_0 = fma(b_2, s2, fma(b_1, s1, b_0 * s0));
        }
        {
            float4 ua = float4(*reinterpret_cast<device const bfloat4*>(upd_a + row_off + c1));
            float4 u = (p.add2 != 0u) ? float4(bfloat4(ua + float4(*reinterpret_cast<device const bfloat4*>(upd_b + row_off + c1)))) : ua;
            device float4* p0 = reinterpret_cast<device float4*>(streams + sbase0 + c1);
            device float4* p1 = reinterpret_cast<device float4*>(streams + sbase1 + c1);
            device float4* p2 = reinterpret_cast<device float4*>(streams + sbase2 + c1);
            float4 s0 = fma(float4(rt0), *p0, ww0 * u);
            float4 s1 = fma(float4(rt1), *p1, ww1 * u);
            float4 s2 = fma(float4(rt2), *p2, ww2 * u);
            *p0 = s0; *p1 = s1; *p2 = s2;
            v0_1 = fma(a2, s2, fma(a1, s1, a0 * s0));
            v1_1 = fma(b_2, s2, fma(b_1, s1, b_0 * s0));
        }
        {
            float4 ua = float4(*reinterpret_cast<device const bfloat4*>(upd_a + row_off + c2));
            float4 u = (p.add2 != 0u) ? float4(bfloat4(ua + float4(*reinterpret_cast<device const bfloat4*>(upd_b + row_off + c2)))) : ua;
            device float4* p0 = reinterpret_cast<device float4*>(streams + sbase0 + c2);
            device float4* p1 = reinterpret_cast<device float4*>(streams + sbase1 + c2);
            device float4* p2 = reinterpret_cast<device float4*>(streams + sbase2 + c2);
            float4 s0 = fma(float4(rt0), *p0, ww0 * u);
            float4 s1 = fma(float4(rt1), *p1, ww1 * u);
            float4 s2 = fma(float4(rt2), *p2, ww2 * u);
            *p0 = s0; *p1 = s1; *p2 = s2;
            v0_2 = fma(a2, s2, fma(a1, s1, a0 * s0));
            v1_2 = fma(b_2, s2, fma(b_1, s1, b_0 * s0));
        }

        float sq0 = simd_sum(dot(v0_0, v0_0) + dot(v0_1, v0_1) + dot(v0_2, v0_2));
        float sq1 = simd_sum(dot(v1_0, v1_0) + dot(v1_1, v1_1) + dot(v1_2, v1_2));
        threadgroup float sg0[8], sg1[8];
        if (lane == 0u) { sg0[sg_id] = sq0; sg1[sg_id] = sq1; }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (sg_id == 0u) {
            float t0 = simd_sum((lane < 8u) ? sg0[lane] : 0.0f);
            float t1 = simd_sum((lane < 8u) ? sg1[lane] : 0.0f);
            if (lane == 0u) {
                sg0[0] = rsqrt(t0 * (1.0f / 3072.0f) + p.eps);
                sg1[0] = rsqrt(t1 * (1.0f / 3072.0f) + p.eps);
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        float inv0 = sg0[0], inv1 = sg1[0];

        device bfloat* y0 = out0 + row_off;
        device bfloat* y1 = out1 + row_off;
        *reinterpret_cast<device bfloat4*>(y0 + c0) = bfloat4(v0_0 * inv0 * float4(*reinterpret_cast<device const bfloat4*>(norm_w0 + c0)));
        *reinterpret_cast<device bfloat4*>(y0 + c1) = bfloat4(v0_1 * inv0 * float4(*reinterpret_cast<device const bfloat4*>(norm_w0 + c1)));
        *reinterpret_cast<device bfloat4*>(y0 + c2) = bfloat4(v0_2 * inv0 * float4(*reinterpret_cast<device const bfloat4*>(norm_w0 + c2)));
        *reinterpret_cast<device bfloat4*>(y1 + c0) = bfloat4(v1_0 * inv1 * float4(*reinterpret_cast<device const bfloat4*>(norm_w1 + c0)));
        *reinterpret_cast<device bfloat4*>(y1 + c1) = bfloat4(v1_1 * inv1 * float4(*reinterpret_cast<device const bfloat4*>(norm_w1 + c1)));
        *reinterpret_cast<device bfloat4*>(y1 + c2) = bfloat4(v1_2 * inv1 * float4(*reinterpret_cast<device const bfloat4*>(norm_w1 + c2)));
        return;
    }

    float sq0 = 0.0f, sq1 = 0.0f;
    for (uint d = tid; d < p.hidden; d += 256u) {
        float u = (p.add2 != 0u)
            ? float(bfloat(float(upd_a[row_off + d]) + float(upd_b[row_off + d])))
            : float(upd_a[row_off + d]);
        float v0 = 0.0f, v1 = 0.0f;
        for (uint s = 0u; s < p.num_residuals; ++s) {
            ulong idx = base + (ulong)s * p.hidden + d;
            float ns = fma(retain_w[s], streams[idx], write_w[s] * u);
            streams[idx] = ns;
            v0 = fma(read_w0[s], ns, v0);
            v1 = fma(read_w1[s], ns, v1);
        }
        sq0 = fma(v0, v0, sq0);
        sq1 = fma(v1, v1, sq1);
    }
    sq0 = simd_sum(sq0);
    sq1 = simd_sum(sq1);
    threadgroup float sg0[8], sg1[8];
    if (lane == 0u) { sg0[sg_id] = sq0; sg1[sg_id] = sq1; }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (sg_id == 0u) {
        float t0 = simd_sum((lane < 8u) ? sg0[lane] : 0.0f);
        float t1 = simd_sum((lane < 8u) ? sg1[lane] : 0.0f);
        if (lane == 0u) {
            sg0[0] = rsqrt(t0 / float(p.hidden) + p.eps);
            sg1[0] = rsqrt(t1 / float(p.hidden) + p.eps);
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float inv0 = sg0[0], inv1 = sg1[0];
    device bfloat* y0 = out0 + row_off;
    device bfloat* y1 = out1 + row_off;
    for (uint d = tid; d < p.hidden; d += 256u) {
        float v0 = 0.0f, v1 = 0.0f;
        for (uint s = 0u; s < p.num_residuals; ++s) {
            float ns = streams[base + (ulong)s * p.hidden + d];
            v0 = fma(read_w0[s], ns, v0);
            v1 = fma(read_w1[s], ns, v1);
        }
        y0[d] = bfloat(v0 * inv0 * float(norm_w0[d]));
        y1[d] = bfloat(v1 * inv1 * float(norm_w1[d]));
    }
}

// ----------------------------------------------------------------------------
// 3. Norms (RMSNorm, MTP Concat RMSNorm, LayerNorm), RoPE, Residual Add, Act
// ----------------------------------------------------------------------------

struct NormParams {
    uint  M;
    uint  dim;
    float eps;
    float extra;
};

// Grid: Threadgroups((M, 1, 1), tg=(256, 1, 1))
kernel void rmsnorm_bf16(
    device const bfloat* X   [[buffer(0)]],
    device const bfloat* W   [[buffer(1)]],
    device       bfloat* out [[buffer(2)]],
    constant NormParams& p   [[buffer(3)]],
    uint m     [[threadgroup_position_in_grid]],
    uint tid   [[thread_index_in_threadgroup]],
    uint sg_id [[simdgroup_index_in_threadgroup]],
    uint lane  [[thread_index_in_simdgroup]])
{
    if (m >= p.M) return;
    device const bfloat* x_row = X + (ulong)m * p.dim;
    device bfloat* y_row = out + (ulong)m * p.dim;

    float sum_sq = 0.0f;
    for (uint d = tid; d < p.dim; d += 256u) {
        float v = float(x_row[d]);
        sum_sq = fma(v, v, sum_sq);
    }
    sum_sq = simd_sum(sum_sq);
    threadgroup float sg_sums[8];
    if (lane == 0u) sg_sums[sg_id] = sum_sq;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (sg_id == 0u) {
        float t = simd_sum((lane < 8u) ? sg_sums[lane] : 0.0f);
        if (lane == 0u) sg_sums[0] = rsqrt(t / float(p.dim) + p.eps);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float inv_rms = sg_sums[0];

    for (uint d = tid; d < p.dim; d += 256u) {
        y_row[d] = bfloat(float(x_row[d]) * inv_rms * float(W[d]));
    }
}

// Fused MTP residual add(+add2) + RMSNorm: `X += (extra!=0 ? bfloat(A+B) : A); out = RMSNorm(X) * W`!
// Eliminates 3 dispatches + 3 barriers per MTP draft step (9 barriers/round on solo MTP-3!).
// Grid: Threadgroups((M, 1, 1), tg=(256, 1, 1))
kernel void add_rmsnorm_bf16(
    device       bfloat* X   [[buffer(0)]], // [M, dim] in-place updated
    device const bfloat* A   [[buffer(1)]], // [M, dim]
    device const bfloat* B   [[buffer(2)]], // [M, dim] (only read when p.extra != 0.0f)
    device const bfloat* W   [[buffer(3)]], // [dim]
    device       bfloat* out [[buffer(4)]], // [M, dim]
    constant NormParams& p   [[buffer(5)]],
    uint m     [[threadgroup_position_in_grid]],
    uint tid   [[thread_index_in_threadgroup]],
    uint sg_id [[simdgroup_index_in_threadgroup]],
    uint lane  [[thread_index_in_simdgroup]])
{
    if (m >= p.M) return;
    ulong row_off = (ulong)m * p.dim;
    device bfloat* x_row = X + row_off;
    device const bfloat* a_row = A + row_off;
    device const bfloat* b_row = B + row_off;
    device bfloat* y_row = out + row_off;
    bool add2 = (p.extra != 0.0f);

    if (p.dim == 3072u) {
        uint c0 = tid * 4u, c1 = (tid + 256u) * 4u, c2 = (tid + 512u) * 4u;
        float4 u0 = float4(*reinterpret_cast<device const bfloat4*>(a_row + c0));
        if (add2) u0 = float4(bfloat4(u0 + float4(*reinterpret_cast<device const bfloat4*>(b_row + c0))));
        float4 v0 = float4(bfloat4(float4(*reinterpret_cast<device const bfloat4*>(x_row + c0)) + u0));
        *reinterpret_cast<device bfloat4*>(x_row + c0) = bfloat4(v0);

        float4 u1 = float4(*reinterpret_cast<device const bfloat4*>(a_row + c1));
        if (add2) u1 = float4(bfloat4(u1 + float4(*reinterpret_cast<device const bfloat4*>(b_row + c1))));
        float4 v1 = float4(bfloat4(float4(*reinterpret_cast<device const bfloat4*>(x_row + c1)) + u1));
        *reinterpret_cast<device bfloat4*>(x_row + c1) = bfloat4(v1);

        float4 u2 = float4(*reinterpret_cast<device const bfloat4*>(a_row + c2));
        if (add2) u2 = float4(bfloat4(u2 + float4(*reinterpret_cast<device const bfloat4*>(b_row + c2))));
        float4 v2 = float4(bfloat4(float4(*reinterpret_cast<device const bfloat4*>(x_row + c2)) + u2));
        *reinterpret_cast<device bfloat4*>(x_row + c2) = bfloat4(v2);

        float sq = simd_sum(dot(v0, v0) + dot(v1, v1) + dot(v2, v2));
        threadgroup float sg_sums[8];
        if (lane == 0u) sg_sums[sg_id] = sq;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (sg_id == 0u) {
            float t = simd_sum((lane < 8u) ? sg_sums[lane] : 0.0f);
            if (lane == 0u) sg_sums[0] = rsqrt(t * (1.0f / 3072.0f) + p.eps);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        float inv_rms = sg_sums[0];
        *reinterpret_cast<device bfloat4*>(y_row + c0) = bfloat4(v0 * inv_rms * float4(*reinterpret_cast<device const bfloat4*>(W + c0)));
        *reinterpret_cast<device bfloat4*>(y_row + c1) = bfloat4(v1 * inv_rms * float4(*reinterpret_cast<device const bfloat4*>(W + c1)));
        *reinterpret_cast<device bfloat4*>(y_row + c2) = bfloat4(v2 * inv_rms * float4(*reinterpret_cast<device const bfloat4*>(W + c2)));
        return;
    }

    float sum_sq = 0.0f;
    for (uint d = tid; d < p.dim; d += 256u) {
        float u = add2 ? float(bfloat(float(a_row[d]) + float(b_row[d]))) : float(a_row[d]);
        bfloat nv = bfloat(float(x_row[d]) + u);
        x_row[d] = nv;
        float v = float(nv);
        sum_sq = fma(v, v, sum_sq);
    }
    sum_sq = simd_sum(sum_sq);
    threadgroup float sg_sums[8];
    if (lane == 0u) sg_sums[sg_id] = sum_sq;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (sg_id == 0u) {
        float t = simd_sum((lane < 8u) ? sg_sums[lane] : 0.0f);
        if (lane == 0u) sg_sums[0] = rsqrt(t / float(p.dim) + p.eps);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float inv_rms = sg_sums[0];
    for (uint d = tid; d < p.dim; d += 256u) {
        y_row[d] = bfloat(float(x_row[d]) * inv_rms * float(W[d]));
    }
}

// Fused MTP input preparation: concat([RMSNorm(e, norm_e), RMSNorm(h, norm_h)]) -> [M, 2*H]
kernel void rmsnorm_concat_eh(
    device const bfloat* E      [[buffer(0)]], // [M, H]
    device const bfloat* H      [[buffer(1)]], // [M, H]
    device const bfloat* norm_e [[buffer(2)]], // [H]
    device const bfloat* norm_h [[buffer(3)]], // [H]
    device       bfloat* out    [[buffer(4)]], // [M, 2*H]
    constant NormParams& p      [[buffer(5)]],
    uint m     [[threadgroup_position_in_grid]],
    uint tid   [[thread_index_in_threadgroup]],
    uint sg_id [[simdgroup_index_in_threadgroup]],
    uint lane  [[thread_index_in_simdgroup]])
{
    if (m >= p.M) return;
    device const bfloat* e_row = E + (ulong)m * p.dim;
    device const bfloat* h_row = H + (ulong)m * p.dim;
    device bfloat* y_row = out + (ulong)m * (2ul * p.dim);

    float sq_e = 0.0f, sq_h = 0.0f;
    for (uint d = tid; d < p.dim; d += 256u) {
        float ve = float(e_row[d]);
        float vh = float(h_row[d]);
        sq_e = fma(ve, ve, sq_e);
        sq_h = fma(vh, vh, sq_h);
    }
    sq_e = simd_sum(sq_e);
    sq_h = simd_sum(sq_h);
    threadgroup float sg_e[8], sg_h[8];
    if (lane == 0u) {
        sg_e[sg_id] = sq_e;
        sg_h[sg_id] = sq_h;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (sg_id == 0u) {
        float te = simd_sum((lane < 8u) ? sg_e[lane] : 0.0f);
        float th = simd_sum((lane < 8u) ? sg_h[lane] : 0.0f);
        if (lane == 0u) {
            sg_e[0] = rsqrt(te / float(p.dim) + p.eps);
            sg_h[0] = rsqrt(th / float(p.dim) + p.eps);
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float inv_e = sg_e[0];
    float inv_h = sg_h[0];
    for (uint d = tid; d < p.dim; d += 256u) {
        y_row[d] = bfloat(float(e_row[d]) * inv_e * float(norm_e[d]));
        y_row[p.dim + d] = bfloat(float(h_row[d]) * inv_h * float(norm_h[d]));
    }
}

// Standard LayerNorm with mean subtraction + weight + bias (used by DSA Lightning Indexer!)
kernel void layernorm_bf16(
    device const bfloat* X   [[buffer(0)]],
    device const bfloat* W   [[buffer(1)]],
    device const bfloat* B   [[buffer(2)]],
    device       bfloat* out [[buffer(3)]],
    constant NormParams& p   [[buffer(4)]],
    uint m     [[threadgroup_position_in_grid]],
    uint tid   [[thread_index_in_threadgroup]],
    uint sg_id [[simdgroup_index_in_threadgroup]],
    uint lane  [[thread_index_in_simdgroup]])
{
    if (m >= p.M) return;
    device const bfloat* x_row = X + (ulong)m * p.dim;
    device bfloat* y_row = out + (ulong)m * p.dim;

    float sum = 0.0f;
    for (uint d = tid; d < p.dim; d += 256u) {
        sum += float(x_row[d]);
    }
    sum = simd_sum(sum);
    threadgroup float sg_buf[8];
    if (lane == 0u) sg_buf[sg_id] = sum;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (sg_id == 0u) {
        float t = simd_sum((lane < 8u) ? sg_buf[lane] : 0.0f);
        if (lane == 0u) sg_buf[0] = t / float(p.dim);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float mean = sg_buf[0];
    // Finish all mean reads before SIMD group 0 reuses sg_buf[0] for variance.
    threadgroup_barrier(mem_flags::mem_threadgroup);

    float var = 0.0f;
    for (uint d = tid; d < p.dim; d += 256u) {
        float diff = float(x_row[d]) - mean;
        var = fma(diff, diff, var);
    }
    var = simd_sum(var);
    if (lane == 0u) sg_buf[sg_id] = var;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (sg_id == 0u) {
        float t = simd_sum((lane < 8u) ? sg_buf[lane] : 0.0f);
        if (lane == 0u) sg_buf[0] = rsqrt(t / float(p.dim) + p.eps);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float inv_std = sg_buf[0];

    for (uint d = tid; d < p.dim; d += 256u) {
        float normed = (float(x_row[d]) - mean) * inv_std;
        y_row[d] = bfloat(fma(normed, float(W[d]), float(B[d])));
    }
}

struct RopeParams {
    uint  M;
    uint  num_heads;
    uint  head_dim;
    uint  rope_dim;
    float theta;
};

kernel void rope_apply_inplace(
    device       bfloat* X         [[buffer(0)]], // [M, num_heads, head_dim]
    device const uint*   positions [[buffer(1)]], // [M]
    constant RopeParams& p         [[buffer(2)]],
    uint3 gid [[thread_position_in_grid]])
{
    uint pair = gid.x;
    uint h = gid.y;
    uint m = gid.z;
    uint half_rope = p.rope_dim >> 1u;
    if (m >= p.M || h >= p.num_heads || pair >= half_rope) return;

    float pos = float(positions[m]);
    float inv_freq = pow(p.theta, -float(2u * pair) / float(p.rope_dim));
    float angle = pos * inv_freq;
    float c = cos(angle);
    float s = sin(angle);

    ulong base = ((ulong)m * p.num_heads + h) * p.head_dim;
    float x0 = float(X[base + pair]);
    float x1 = float(X[base + pair + half_rope]);
    X[base + pair]             = bfloat(x0 * c - x1 * s);
    X[base + pair + half_rope] = bfloat(x0 * s + x1 * c);
}

struct ElemParams {
    uint  count;
    float scalar;
};

kernel void add_bf16_inplace(
    device       bfloat* Y [[buffer(0)]],
    device const bfloat* X [[buffer(1)]],
    constant ElemParams& p [[buffer(2)]],
    uint gid [[thread_position_in_grid]])
{
    if (gid >= p.count) return;
    Y[gid] = bfloat(float(Y[gid]) + float(X[gid]));
}

kernel void clamped_sq_relu_inplace(
    device       bfloat* X [[buffer(0)]],
    constant ElemParams& p [[buffer(1)]],
    uint gid [[thread_position_in_grid]])
{
    if (gid >= p.count) return;
    X[gid] = bfloat(clamped_sq_relu(float(X[gid]), p.scalar));
}

// ----------------------------------------------------------------------------
// 4. Affine Q4 / Q6 / Q8 (group_size=64) GEMV & Batched Multi-Row GEMM + BF16
//    Processes up to 8 rows per weight pass (single weight read for B=1..8 / MTP!)
// ----------------------------------------------------------------------------

struct GemmParams {
    uint M;
    uint N;
    uint K;
    uint group_size; // 64
    uint out_fp32;   // 0 = bfloat output, 1 = float output
};

// Zero-I2F bit-cast Q4 nibble unpack: `as_type<half2>((w & 0x000F000Fu) | 0x64006400u) - 1024.0h`
// decodes two exact {0..15} FP16 weights in 3 ops with ZERO integer-to-float ALU stalls!
static inline float dot_q4_h16_fast(
    uint2 raw,
    half4 xa0, half4 xb0,
    half4 xa1, half4 xb1)
{
    const half4 k1024 = half4(1024.0h);
    uint a0 = (raw.x & 0x000F000Fu) | 0x64006400u;
    uint a1 = ((raw.x >> 4u) & 0x000F000Fu) | 0x64006400u;
    uint a2 = ((raw.x >> 8u) & 0x000F000Fu) | 0x64006400u;
    uint a3 = ((raw.x >> 12u) & 0x000F000Fu) | 0x64006400u;
    half4 qa0 = as_type<half4>(uint2(a0, a1)) - k1024;
    half4 qb0 = as_type<half4>(uint2(a2, a3)) - k1024;

    uint b0 = (raw.y & 0x000F000Fu) | 0x64006400u;
    uint b1 = ((raw.y >> 4u) & 0x000F000Fu) | 0x64006400u;
    uint b2 = ((raw.y >> 8u) & 0x000F000Fu) | 0x64006400u;
    uint b3 = ((raw.y >> 12u) & 0x000F000Fu) | 0x64006400u;
    half4 qa1 = as_type<half4>(uint2(b0, b1)) - k1024;
    half4 qb1 = as_type<half4>(uint2(b2, b3)) - k1024;

    return float(dot(qa0, xa0) + dot(qb0, xb0)) + float(dot(qa1, xa1) + dot(qb1, xb1));
}

// Dedicated 40-core-saturating M==1 Q4 GEMV (`4` rows/TG = 2 rows/SG, `tg=(32, 2, 1)`):
// Uses zero-I2F `0x64006400u` FP16 bit-cast unpack AND reuses each BF16->FP16 X load across 2 rows!
// Grid: Threadgroups(((N + 3) / 4, 1, 1), tg=(32, 2, 1))
kernel void gemm_affine_q4_g64_m1(
    device const bfloat* X [[buffer(0)]], // [1, K]
    device const uint*   W [[buffer(1)]], // [N, K / 8]
    device const bfloat* S [[buffer(2)]], // [N, K / 64]
    device const bfloat* B [[buffer(3)]], // [N, K / 64]
    device       bfloat* Y [[buffer(4)]], // [1, N] (or float* if out_fp32)
    constant GemmParams& p [[buffer(5)]],
    uint2 tg_id [[threadgroup_position_in_grid]],
    uint  sg_id [[simdgroup_index_in_threadgroup]],
    uint  lane  [[thread_index_in_simdgroup]])
{
    uint row0 = tg_id.x * 4u + sg_id * 2u;
    if (row0 >= p.N) return;
    bool has_r1 = (row0 + 1u) < p.N;
    uint K = p.K;
    uint packed_cols = K >> 3u;
    uint groups = K >> 6u;

    device const uint*   w0_row = W + (ulong)row0 * packed_cols;
    device const bfloat* s0_row = S + (ulong)row0 * groups;
    device const bfloat* b0_row = B + (ulong)row0 * groups;
    device const uint*   w1_row = has_r1 ? (w0_row + packed_cols) : w0_row;
    device const bfloat* s1_row = has_r1 ? (s0_row + groups) : s0_row;
    device const bfloat* b1_row = has_r1 ? (b0_row + groups) : b0_row;

    float a0 = 0.0f;
    float a1 = 0.0f;
    for (uint col = lane * 16u; col < K; col += 512u) {
        uint g = col >> 6u;
        uint w_idx = col >> 3u;
        uint2 raw0 = *reinterpret_cast<device const uint2*>(w0_row + w_idx);
        uint2 raw1 = has_r1 ? *reinterpret_cast<device const uint2*>(w1_row + w_idx) : uint2(0u);

        float s0 = float(s0_row[g]), bias0 = float(b0_row[g]);
        float s1 = has_r1 ? float(s1_row[g]) : 0.0f;
        float bias1 = has_r1 ? float(b1_row[g]) : 0.0f;

        device const bfloat* xp = X + col;
        half4 x0 = half4(float4(*reinterpret_cast<device const bfloat4*>(xp)));
        half4 x1 = half4(float4(*reinterpret_cast<device const bfloat4*>(xp + 4u)));
        half4 x2 = half4(float4(*reinterpret_cast<device const bfloat4*>(xp + 8u)));
        half4 x3 = half4(float4(*reinterpret_cast<device const bfloat4*>(xp + 12u)));
        half4 xs = (x0 + x1) + (x2 + x3);
        float xsum = float(xs.x + xs.y) + float(xs.z + xs.w);

        half4 xa0 = half4(x0.x, x1.x, x0.y, x1.y);
        half4 xb0 = half4(x0.z, x1.z, x0.w, x1.w);
        half4 xa1 = half4(x2.x, x3.x, x2.y, x3.y);
        half4 xb1 = half4(x2.z, x3.z, x2.w, x3.w);

        a0 += fma(s0, dot_q4_h16_fast(raw0, xa0, xb0, xa1, xb1), bias0 * xsum);
        if (has_r1) {
            a1 += fma(s1, dot_q4_h16_fast(raw1, xa0, xb0, xa1, xb1), bias1 * xsum);
        }
    }
    float r0 = simd_sum(a0);
    float r1 = has_r1 ? simd_sum(a1) : 0.0f;
    if (lane == 0u) {
        if (p.out_fp32 != 0u) {
            reinterpret_cast<device float*>(Y)[row0] = r0;
            if (has_r1) reinterpret_cast<device float*>(Y)[row0 + 1u] = r1;
        } else {
            Y[row0] = bfloat(r0);
            if (has_r1) Y[row0 + 1u] = bfloat(r1);
        }
    }
}

// Unpack 16 Q4 nibbles (`uint2 raw`) ONCE into 4 zero-I2F `half4` registers for multi-row M=2..8 reuse!
static inline void unpack_q4_u32x2_h16(
    uint2 raw,
    thread half4& qa0, thread half4& qb0,
    thread half4& qa1, thread half4& qb1)
{
    const half4 k1024 = half4(1024.0h);
    uint a0 = (raw.x & 0x000F000Fu) | 0x64006400u;
    uint a1 = ((raw.x >> 4u) & 0x000F000Fu) | 0x64006400u;
    uint a2 = ((raw.x >> 8u) & 0x000F000Fu) | 0x64006400u;
    uint a3 = ((raw.x >> 12u) & 0x000F000Fu) | 0x64006400u;
    qa0 = as_type<half4>(uint2(a0, a1)) - k1024;
    qb0 = as_type<half4>(uint2(a2, a3)) - k1024;

    uint b0 = (raw.y & 0x000F000Fu) | 0x64006400u;
    uint b1 = ((raw.y >> 4u) & 0x000F000Fu) | 0x64006400u;
    uint b2 = ((raw.y >> 8u) & 0x000F000Fu) | 0x64006400u;
    uint b3 = ((raw.y >> 12u) & 0x000F000Fu) | 0x64006400u;
    qa1 = as_type<half4>(uint2(b0, b1)) - k1024;
    qb1 = as_type<half4>(uint2(b2, b3)) - k1024;
}

// Magic Pass #6 Zero-SRAM Coalesced `uint2` Q4 GEMM for M=2..8 (verify / 4-lane / 8-lane / SpecTree!):
// Fixes `sg8`'s 124.6 GB/s uncoalesced scalar-load bottleneck with 256-byte contiguous `uint2` loads,
// zero-I2F `0x64006400u` unpack ONCE into registers, ZERO SRAM, ZERO barriers -> 450-550+ GB/s!
// Grid: Threadgroups(((N + 3) / 4, (M + 7) / 8, 1), tg=(32, 2, 1))
kernel void gemm_affine_q4_g64_m2_8(
    device const bfloat* X [[buffer(0)]], // [M, K]
    device const uint*   W [[buffer(1)]], // [N, K / 8]
    device const bfloat* S [[buffer(2)]], // [N, K / 64]
    device const bfloat* B [[buffer(3)]], // [N, K / 64]
    device       bfloat* Y [[buffer(4)]], // [M, N] (or float* if out_fp32)
    constant GemmParams& p [[buffer(5)]],
    uint2 tg_id [[threadgroup_position_in_grid]],
    uint  sg_id [[simdgroup_index_in_threadgroup]],
    uint  lane  [[thread_index_in_simdgroup]])
{
    uint row0 = tg_id.x * 4u + sg_id * 2u;
    if (row0 >= p.N) return;
    bool has_r1 = (row0 + 1u) < p.N;
    uint m_base = tg_id.y * 8u;
    if (m_base >= p.M) return;
    uint m_cnt = min(8u, p.M - m_base);
    uint K = p.K;
    uint packed_cols = K >> 3u;
    uint groups = K >> 6u;

    device const uint*   w0_row = W + (ulong)row0 * packed_cols;
    device const bfloat* s0_row = S + (ulong)row0 * groups;
    device const bfloat* b0_row = B + (ulong)row0 * groups;
    device const uint*   w1_row = has_r1 ? (w0_row + packed_cols) : w0_row;
    device const bfloat* s1_row = has_r1 ? (s0_row + groups) : s0_row;
    device const bfloat* b1_row = has_r1 ? (b0_row + groups) : b0_row;
    device float* Y_f32 = reinterpret_cast<device float*>(Y);

    if (m_cnt <= 4u) {
        float acc0[4] = {0.0f, 0.0f, 0.0f, 0.0f};
        float acc1[4] = {0.0f, 0.0f, 0.0f, 0.0f};
        for (uint col = lane * 16u; col < K; col += 512u) {
            uint g = col >> 6u;
            uint w_idx = col >> 3u;
            uint2 raw0 = *reinterpret_cast<device const uint2*>(w0_row + w_idx);
            uint2 raw1 = has_r1 ? *reinterpret_cast<device const uint2*>(w1_row + w_idx) : uint2(0u);
            float s0 = float(s0_row[g]), bias0 = float(b0_row[g]);
            float s1 = has_r1 ? float(s1_row[g]) : 0.0f;
            float bias1 = has_r1 ? float(b1_row[g]) : 0.0f;

            half4 q0a0, q0b0, q0a1, q0b1;
            half4 q1a0, q1b0, q1a1, q1b1;
            unpack_q4_u32x2_h16(raw0, q0a0, q0b0, q0a1, q0b1);
            if (has_r1) unpack_q4_u32x2_h16(raw1, q1a0, q1b0, q1a1, q1b1);

            #pragma unroll
            for (uint mi = 0u; mi < 4u; ++mi) {
                if (mi < m_cnt) {
                    device const bfloat* xp = X + (ulong)(m_base + mi) * K + col;
                    float4 x0 = float4(*reinterpret_cast<device const bfloat4*>(xp));
                    float4 x1 = float4(*reinterpret_cast<device const bfloat4*>(xp + 4u));
                    float4 x2 = float4(*reinterpret_cast<device const bfloat4*>(xp + 8u));
                    float4 x3 = float4(*reinterpret_cast<device const bfloat4*>(xp + 12u));
                    float4 xs = (x0 + x1) + (x2 + x3);
                    float xsum = (xs.x + xs.y) + (xs.z + xs.w);

                    float4 xa0 = float4(x0.x, x1.x, x0.y, x1.y);
                    float4 xb0 = float4(x0.z, x1.z, x0.w, x1.w);
                    float4 xa1 = float4(x2.x, x3.x, x2.y, x3.y);
                    float4 xb1 = float4(x2.z, x3.z, x2.w, x3.w);

                    float d0 = (dot(float4(q0a0), xa0) + dot(float4(q0b0), xb0)) + (dot(float4(q0a1), xa1) + dot(float4(q0b1), xb1));
                    acc0[mi] += fma(s0, d0, bias0 * xsum);
                    if (has_r1) {
                        float d1 = (dot(float4(q1a0), xa0) + dot(float4(q1b0), xb0)) + (dot(float4(q1a1), xa1) + dot(float4(q1b1), xb1));
                        acc1[mi] += fma(s1, d1, bias1 * xsum);
                    }
                }
            }
        }
        #pragma unroll
        for (uint mi = 0u; mi < 4u; ++mi) {
            if (mi < m_cnt) {
                float r0 = simd_sum(acc0[mi]);
                float r1 = has_r1 ? simd_sum(acc1[mi]) : 0.0f;
                if (lane == 0u) {
                    ulong y_off = (ulong)(m_base + mi) * p.N + row0;
                    if (p.out_fp32 != 0u) {
                        Y_f32[y_off] = r0;
                        if (has_r1) Y_f32[y_off + 1u] = r1;
                    } else {
                        Y[y_off] = bfloat(r0);
                        if (has_r1) Y[y_off + 1u] = bfloat(r1);
                    }
                }
            }
        }
        return;
    }

    float acc0[8] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
    float acc1[8] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
    for (uint col = lane * 16u; col < K; col += 512u) {
        uint g = col >> 6u;
        uint w_idx = col >> 3u;
        uint2 raw0 = *reinterpret_cast<device const uint2*>(w0_row + w_idx);
        uint2 raw1 = has_r1 ? *reinterpret_cast<device const uint2*>(w1_row + w_idx) : uint2(0u);
        float s0 = float(s0_row[g]), bias0 = float(b0_row[g]);
        float s1 = has_r1 ? float(s1_row[g]) : 0.0f;
        float bias1 = has_r1 ? float(b1_row[g]) : 0.0f;

        half4 q0a0, q0b0, q0a1, q0b1;
        half4 q1a0, q1b0, q1a1, q1b1;
        unpack_q4_u32x2_h16(raw0, q0a0, q0b0, q0a1, q0b1);
        if (has_r1) unpack_q4_u32x2_h16(raw1, q1a0, q1b0, q1a1, q1b1);

        #pragma unroll
        for (uint mi = 0u; mi < 8u; ++mi) {
            if (mi < m_cnt) {
                device const bfloat* xp = X + (ulong)(m_base + mi) * K + col;
                float4 x0 = float4(*reinterpret_cast<device const bfloat4*>(xp));
                float4 x1 = float4(*reinterpret_cast<device const bfloat4*>(xp + 4u));
                float4 x2 = float4(*reinterpret_cast<device const bfloat4*>(xp + 8u));
                float4 x3 = float4(*reinterpret_cast<device const bfloat4*>(xp + 12u));
                float4 xs = (x0 + x1) + (x2 + x3);
                float xsum = (xs.x + xs.y) + (xs.z + xs.w);

                float4 xa0 = float4(x0.x, x1.x, x0.y, x1.y);
                float4 xb0 = float4(x0.z, x1.z, x0.w, x1.w);
                float4 xa1 = float4(x2.x, x3.x, x2.y, x3.y);
                float4 xb1 = float4(x2.z, x3.z, x2.w, x3.w);

                float d0 = (dot(float4(q0a0), xa0) + dot(float4(q0b0), xb0)) + (dot(float4(q0a1), xa1) + dot(float4(q0b1), xb1));
                acc0[mi] += fma(s0, d0, bias0 * xsum);
                if (has_r1) {
                    float d1 = (dot(float4(q1a0), xa0) + dot(float4(q1b0), xb0)) + (dot(float4(q1a1), xa1) + dot(float4(q1b1), xb1));
                    acc1[mi] += fma(s1, d1, bias1 * xsum);
                }
            }
        }
    }
    #pragma unroll
    for (uint mi = 0u; mi < 8u; ++mi) {
        if (mi < m_cnt) {
            float r0 = simd_sum(acc0[mi]);
            float r1 = has_r1 ? simd_sum(acc1[mi]) : 0.0f;
            if (lane == 0u) {
                ulong y_off = (ulong)(m_base + mi) * p.N + row0;
                if (p.out_fp32 != 0u) {
                    Y_f32[y_off] = r0;
                    if (has_r1) Y_f32[y_off + 1u] = r1;
                } else {
                    Y[y_off] = bfloat(r0);
                    if (has_r1) Y[y_off + 1u] = bfloat(r1);
                }
            }
        }
    }
}

// Grid: Threadgroups(((N + 7) / 8, (M + 7) / 8, 1), tg=(32, 4, 1))
// Low-register Apple9 Metal 3.2 Q4 GEMV/GEMM:
//   - Dedicated M==1 scalar register fast-path (ZERO threadgroup barrier, native FP16 half4 dots)
//   - Batched M=2..8: threadgroup half x_tile[8][512] (bfloat->half ONCE per TG!), unpack half4 q0/q1 ONCE,
//     stream x_tile[mi] one row at a time (~32 regs vs ~96 regs -> full Apple9 GPU occupancy!).
kernel void gemm_affine_q4_g64(
    device const bfloat* X [[buffer(0)]], // [M, K]
    device const uint*   W [[buffer(1)]], // [N, K / 8]
    device const bfloat* S [[buffer(2)]], // [N, K / 64]
    device const bfloat* B [[buffer(3)]], // [N, K / 64]
    device       bfloat* Y [[buffer(4)]], // [M, N] (or float* if out_fp32)
    constant GemmParams& p [[buffer(5)]],
    uint2 tg_id [[threadgroup_position_in_grid]],
    uint  sg_id [[simdgroup_index_in_threadgroup]],
    uint  lane  [[thread_index_in_simdgroup]])
{
    uint row0 = tg_id.x * 8u + sg_id * 2u;
    bool has_r0 = row0 < p.N;
    bool has_r1 = (row0 + 1u) < p.N;

    uint m_base = tg_id.y * 8u;
    uint m_cnt = min(8u, p.M - m_base);
    uint K = p.K;
    uint packed_cols = K >> 3u;
    uint groups = K >> 6u;

    device const uint*   w0_row = has_r0 ? (W + (ulong)row0 * packed_cols) : W;
    device const bfloat* s0_row = has_r0 ? (S + (ulong)row0 * groups) : S;
    device const bfloat* b0_row = has_r0 ? (B + (ulong)row0 * groups) : B;

    device const uint*   w1_row = has_r1 ? (w0_row + packed_cols) : w0_row;
    device const bfloat* s1_row = has_r1 ? (s0_row + groups) : s0_row;
    device const bfloat* b1_row = has_r1 ? (b0_row + groups) : b0_row;

    device float* Y_f32 = reinterpret_cast<device float*>(Y);

    // Fast path M == 1 (solo decode / MTP draft / lm_head): ZERO barriers, zero-I2F 0x6400 bit-cast unpack!
    if (m_cnt == 1u) {
        if (!has_r0) return;
        device const bfloat* x_row = X + (ulong)m_base * K;
        float a0 = 0.0f;
        float a1 = 0.0f;
        for (uint col = lane * 16u; col < K; col += 512u) {
            uint g = col >> 6u;
            uint w_idx = col >> 3u;
            uint2 raw0 = *reinterpret_cast<device const uint2*>(w0_row + w_idx);
            uint2 raw1 = has_r1 ? *reinterpret_cast<device const uint2*>(w1_row + w_idx) : uint2(0u);

            float s0 = float(s0_row[g]), bias0 = float(b0_row[g]);
            float s1 = has_r1 ? float(s1_row[g]) : 0.0f;
            float bias1 = has_r1 ? float(b1_row[g]) : 0.0f;

            device const bfloat* xp = x_row + col;
            half4 x0 = half4(float4(*reinterpret_cast<device const bfloat4*>(xp)));
            half4 x1 = half4(float4(*reinterpret_cast<device const bfloat4*>(xp + 4u)));
            half4 x2 = half4(float4(*reinterpret_cast<device const bfloat4*>(xp + 8u)));
            half4 x3 = half4(float4(*reinterpret_cast<device const bfloat4*>(xp + 12u)));
            half4 xs = (x0 + x1) + (x2 + x3);
            float xsum = float(xs.x + xs.y) + float(xs.z + xs.w);

            half4 xa0 = half4(x0.x, x1.x, x0.y, x1.y);
            half4 xb0 = half4(x0.z, x1.z, x0.w, x1.w);
            half4 xa1 = half4(x2.x, x3.x, x2.y, x3.y);
            half4 xb1 = half4(x2.z, x3.z, x2.w, x3.w);

            a0 += fma(s0, dot_q4_h16_fast(raw0, xa0, xb0, xa1, xb1), bias0 * xsum);
            if (has_r1) {
                a1 += fma(s1, dot_q4_h16_fast(raw1, xa0, xb0, xa1, xb1), bias1 * xsum);
            }
        }
        float r0 = simd_sum(a0);
        float r1 = has_r1 ? simd_sum(a1) : 0.0f;
        if (lane == 0u) {
            ulong y_off = (ulong)m_base * p.N + row0;
            if (p.out_fp32 != 0u) {
                Y_f32[y_off] = r0;
                if (has_r1) Y_f32[y_off + 1u] = r1;
            } else {
                Y[y_off] = bfloat(r0);
                if (has_r1) Y[y_off + 1u] = bfloat(r1);
            }
        }
        return;
    }

    // Batched path M = 2..8: convert bfloat->half ONCE during SRAM load + single-pass low-register half4 loop!
    uint tid = sg_id * 32u + lane;
    threadgroup half x_tile[8][512]; // 8 KB SRAM (half precision -> ZERO inner-loop bf16 converts!)

    if (m_cnt <= 4u) {
        float acc0[4] = {0, 0, 0, 0};
        float acc1[4] = {0, 0, 0, 0};
        for (uint k_base = 0u; k_base < K; k_base += 512u) {
            uint load_off = tid * 4u;
            uint g_col = k_base + load_off;
            for (uint mi = 0u; mi < m_cnt; ++mi) {
                half4 xv = (g_col < K)
                    ? half4(float4(*reinterpret_cast<device const bfloat4*>(X + (ulong)(m_base + mi) * K + g_col)))
                    : half4(0.0h);
                *reinterpret_cast<threadgroup half4*>(&x_tile[mi][load_off]) = xv;
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);

            uint col = k_base + lane * 16u;
            if (has_r0 && col < K) {
                uint g = col >> 6u;
                uint w_idx = col >> 3u;
                uint t_off = lane * 16u;
                uint2 raw0 = *reinterpret_cast<device const uint2*>(w0_row + w_idx);
                uint2 raw1 = has_r1 ? *reinterpret_cast<device const uint2*>(w1_row + w_idx) : uint2(0u);
                float s0 = float(s0_row[g]), bias0 = float(b0_row[g]);
                float s1 = has_r1 ? float(s1_row[g]) : 0.0f;
                float bias1 = has_r1 ? float(b1_row[g]) : 0.0f;

                half4 q0_0 = half4(half(raw0.x & 0xFu), half((raw0.x >> 4u) & 0xFu), half((raw0.x >> 8u) & 0xFu), half((raw0.x >> 12u) & 0xFu));
                half4 q0_1 = half4(half((raw0.x >> 16u) & 0xFu), half((raw0.x >> 20u) & 0xFu), half((raw0.x >> 24u) & 0xFu), half((raw0.x >> 28u) & 0xFu));
                half4 q0_2 = half4(half(raw0.y & 0xFu), half((raw0.y >> 4u) & 0xFu), half((raw0.y >> 8u) & 0xFu), half((raw0.y >> 12u) & 0xFu));
                half4 q0_3 = half4(half((raw0.y >> 16u) & 0xFu), half((raw0.y >> 20u) & 0xFu), half((raw0.y >> 24u) & 0xFu), half((raw0.y >> 28u) & 0xFu));

                half4 q1_0 = half4(half(raw1.x & 0xFu), half((raw1.x >> 4u) & 0xFu), half((raw1.x >> 8u) & 0xFu), half((raw1.x >> 12u) & 0xFu));
                half4 q1_1 = half4(half((raw1.x >> 16u) & 0xFu), half((raw1.x >> 20u) & 0xFu), half((raw1.x >> 24u) & 0xFu), half((raw1.x >> 28u) & 0xFu));
                half4 q1_2 = half4(half(raw1.y & 0xFu), half((raw1.y >> 4u) & 0xFu), half((raw1.y >> 8u) & 0xFu), half((raw1.y >> 12u) & 0xFu));
                half4 q1_3 = half4(half((raw1.y >> 16u) & 0xFu), half((raw1.y >> 20u) & 0xFu), half((raw1.y >> 24u) & 0xFu), half((raw1.y >> 28u) & 0xFu));

                #pragma unroll
                for (uint mi = 0u; mi < 4u; ++mi) {
                    if (mi < m_cnt) {
                        threadgroup const half* xp = &x_tile[mi][t_off];
                        half4 x0 = *reinterpret_cast<threadgroup const half4*>(xp);
                        half4 x1 = *reinterpret_cast<threadgroup const half4*>(xp + 4u);
                        half4 x2 = *reinterpret_cast<threadgroup const half4*>(xp + 8u);
                        half4 x3 = *reinterpret_cast<threadgroup const half4*>(xp + 12u);
                        half4 xs = (x0 + x1) + (x2 + x3);
                        float xsum = float(xs.x + xs.y) + float(xs.z + xs.w);
                        float d0 = float(dot(q0_0, x0) + dot(q0_1, x1)) + float(dot(q0_2, x2) + dot(q0_3, x3));
                        acc0[mi] += fma(s0, d0, bias0 * xsum);
                        if (has_r1) {
                            float d1 = float(dot(q1_0, x0) + dot(q1_1, x1)) + float(dot(q1_2, x2) + dot(q1_3, x3));
                            acc1[mi] += fma(s1, d1, bias1 * xsum);
                        }
                    }
                }
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
        if (!has_r0) return;
        #pragma unroll
        for (uint mi = 0u; mi < 4u; ++mi) {
            if (mi < m_cnt) {
                float r0 = simd_sum(acc0[mi]);
                float r1 = has_r1 ? simd_sum(acc1[mi]) : 0.0f;
                if (lane == 0u) {
                    ulong y_off = (ulong)(m_base + mi) * p.N + row0;
                    if (p.out_fp32 != 0u) {
                        Y_f32[y_off] = r0;
                        if (has_r1) Y_f32[y_off + 1u] = r1;
                    } else {
                        Y[y_off] = bfloat(r0);
                        if (has_r1) Y[y_off + 1u] = bfloat(r1);
                    }
                }
            }
        }
        return;
    }

    float acc0[8] = {0, 0, 0, 0, 0, 0, 0, 0};
    float acc1[8] = {0, 0, 0, 0, 0, 0, 0, 0};

    for (uint k_base = 0u; k_base < K; k_base += 512u) {
        uint load_off = tid * 4u;
        uint g_col = k_base + load_off;
        for (uint mi = 0u; mi < m_cnt; ++mi) {
            half4 xv = (g_col < K)
                ? half4(float4(*reinterpret_cast<device const bfloat4*>(X + (ulong)(m_base + mi) * K + g_col)))
                : half4(0.0h);
            *reinterpret_cast<threadgroup half4*>(&x_tile[mi][load_off]) = xv;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        uint col = k_base + lane * 16u;
        if (has_r0 && col < K) {
            uint g = col >> 6u;
            uint w_idx = col >> 3u;
            uint t_off = lane * 16u;
            uint2 raw0 = *reinterpret_cast<device const uint2*>(w0_row + w_idx);
            uint2 raw1 = has_r1 ? *reinterpret_cast<device const uint2*>(w1_row + w_idx) : uint2(0u);
            float s0 = float(s0_row[g]), bias0 = float(b0_row[g]);
            float s1 = has_r1 ? float(s1_row[g]) : 0.0f;
            float bias1 = has_r1 ? float(b1_row[g]) : 0.0f;

            half4 q0_0 = half4(half(raw0.x & 0xFu), half((raw0.x >> 4u) & 0xFu), half((raw0.x >> 8u) & 0xFu), half((raw0.x >> 12u) & 0xFu));
            half4 q0_1 = half4(half((raw0.x >> 16u) & 0xFu), half((raw0.x >> 20u) & 0xFu), half((raw0.x >> 24u) & 0xFu), half((raw0.x >> 28u) & 0xFu));
            half4 q0_2 = half4(half(raw0.y & 0xFu), half((raw0.y >> 4u) & 0xFu), half((raw0.y >> 8u) & 0xFu), half((raw0.y >> 12u) & 0xFu));
            half4 q0_3 = half4(half((raw0.y >> 16u) & 0xFu), half((raw0.y >> 20u) & 0xFu), half((raw0.y >> 24u) & 0xFu), half((raw0.y >> 28u) & 0xFu));

            half4 q1_0 = half4(half(raw1.x & 0xFu), half((raw1.x >> 4u) & 0xFu), half((raw1.x >> 8u) & 0xFu), half((raw1.x >> 12u) & 0xFu));
            half4 q1_1 = half4(half((raw1.x >> 16u) & 0xFu), half((raw1.x >> 20u) & 0xFu), half((raw1.x >> 24u) & 0xFu), half((raw1.x >> 28u) & 0xFu));
            half4 q1_2 = half4(half(raw1.y & 0xFu), half((raw1.y >> 4u) & 0xFu), half((raw1.y >> 8u) & 0xFu), half((raw1.y >> 12u) & 0xFu));
            half4 q1_3 = half4(half((raw1.y >> 16u) & 0xFu), half((raw1.y >> 20u) & 0xFu), half((raw1.y >> 24u) & 0xFu), half((raw1.y >> 28u) & 0xFu));

            #pragma unroll
            for (uint mi = 0u; mi < 8u; ++mi) {
                if (mi < m_cnt) {
                    threadgroup const half* xp = &x_tile[mi][t_off];
                    half4 x0 = *reinterpret_cast<threadgroup const half4*>(xp);
                    half4 x1 = *reinterpret_cast<threadgroup const half4*>(xp + 4u);
                    half4 x2 = *reinterpret_cast<threadgroup const half4*>(xp + 8u);
                    half4 x3 = *reinterpret_cast<threadgroup const half4*>(xp + 12u);
                    half4 xs = (x0 + x1) + (x2 + x3);
                    float xsum = float(xs.x + xs.y) + float(xs.z + xs.w);
                    float d0 = float(dot(q0_0, x0) + dot(q0_1, x1)) + float(dot(q0_2, x2) + dot(q0_3, x3));
                    acc0[mi] += fma(s0, d0, bias0 * xsum);
                    if (has_r1) {
                        float d1 = float(dot(q1_0, x0) + dot(q1_1, x1)) + float(dot(q1_2, x2) + dot(q1_3, x3));
                        acc1[mi] += fma(s1, d1, bias1 * xsum);
                    }
                }
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    if (!has_r0) return;
    #pragma unroll
    for (uint mi = 0u; mi < 8u; ++mi) {
        if (mi < m_cnt) {
            float r0 = simd_sum(acc0[mi]);
            float r1 = has_r1 ? simd_sum(acc1[mi]) : 0.0f;
            if (lane == 0u) {
                ulong y_off = (ulong)(m_base + mi) * p.N + row0;
                if (p.out_fp32 != 0u) {
                    Y_f32[y_off] = r0;
                    if (has_r1) Y_f32[y_off + 1u] = r1;
                } else {
                    Y[y_off] = bfloat(r0);
                    if (has_r1) Y[y_off + 1u] = bfloat(r1);
                }
            }
        }
    }
}

// Apple9 Hardware `simdgroup_matrix<bfloat, 8, 8>` Affine Q4 (g64) GEMM (`sg8` 128+q exact BF16 trick!).
// - Computes `C^T = W * X^T` across 32 output columns (4 x 8 tiles) x 8 input rows per TG with 4-way split-K.
// - ZERO SRAM dequant tile, ZERO barriers inside the K-loop, 100% FP32 accumulation, 16 TFLOPs matrix units!
// - Exact identity: `0x4300 | q == bfloat(128 + q)` -> `out += s * acc + (bias - 128*s) * xsum`.
// - Accelerates BOTH verify/batched decode (`M = 4..8`) AND prefill (`M = 16..256`) by 1.5x to 6x!
// Grid: Threadgroups(((N + 31) / 32, (M + 7) / 8, 1), tg=(32, 4, 1))
kernel void gemm_affine_q4_g64_sg8(
    device const bfloat* X [[buffer(0)]], // [M, K]
    device const uint*   W [[buffer(1)]], // [N, K / 8]
    device const bfloat* S [[buffer(2)]], // [N, K / 64]
    device const bfloat* B [[buffer(3)]], // [N, K / 64]
    device       bfloat* Y [[buffer(4)]], // [M, N] (or float* if out_fp32)
    constant GemmParams& p [[buffer(5)]],
    uint2 tg_id [[threadgroup_position_in_grid]],
    uint  sg    [[simdgroup_index_in_threadgroup]],
    uint  lane  [[thread_index_in_simdgroup]])
{
    constexpr uint NSG = 4u;
    constexpr uint CT  = 4u; // 4 x 8 = 32 output columns per TG

    uint qid = lane >> 2u;
    uint fm  = (qid & 4u) | ((lane >> 1u) & 3u);         // 0..7 (matrix A row = output col offset)
    uint fn  = ((qid & 2u) << 1u) | ((lane & 1u) << 1u); // {0,2,4,6} (matrix B col pair = input row offset)

    uint K = p.K;
    uint N = p.N;
    uint M = p.M;
    uint groups = K >> 6u;     // K / 64
    uint w_words = K >> 3u;    // K / 8 (uint32 per weight row)

    uint nbase  = tg_id.x * (8u * CT);
    uint m_base = tg_id.y * 8u;
    uint row0   = min(m_base + fn, M - 1u);
    uint row1   = min(m_base + fn + 1u, M - 1u);
    bool r0_ok  = (m_base + fn) < M;
    bool r1_ok  = (m_base + fn + 1u) < M;

    uint kx = (fm >> 1u) * 8u + (fm & 1u) * 4u;
    device const bfloat* x0_base = X + (ulong)row0 * K + kx;
    device const bfloat* x1_base = X + (ulong)row1 * K + kx;

    uint n_idx[CT];
    #pragma unroll
    for (uint c = 0u; c < CT; ++c) {
        n_idx[c] = min(nbase + c * 8u + fm, N - 1u);
    }

    float2 out[CT];
    #pragma unroll
    for (uint c = 0u; c < CT; ++c) {
        out[c] = float2(0.0f);
    }

    for (uint g = sg; g < groups; g += NSG) {
        simdgroup_matrix<float, 8, 8> acc[CT];
        #pragma unroll
        for (uint c = 0u; c < CT; ++c) {
            acc[c] = simdgroup_matrix<float, 8, 8>(0.0f);
        }
        float2 xsum = float2(0.0f);

        #pragma unroll
        for (uint qd = 0u; qd < 2u; ++qd) {
            uint kq = g * 64u + qd * 32u;
            bfloat4 va = *reinterpret_cast<device const bfloat4*>(x0_base + kq);
            bfloat4 vb = *reinterpret_cast<device const bfloat4*>(x1_base + kq);
            xsum += float2(
                (float(va[0]) + float(va[1])) + (float(va[2]) + float(va[3])),
                (float(vb[0]) + float(vb[1])) + (float(vb[2]) + float(vb[3]))
            );

            uint w_off = g * 8u + qd * 4u + (fn >> 1u);
            #pragma unroll
            for (uint c = 0u; c < CT; ++c) {
                uint w = W[(ulong)n_idx[c] * w_words + w_off];
                #pragma unroll
                for (uint j = 0u; j < 4u; ++j) {
                    simdgroup_matrix<bfloat, 8, 8> a, b;
                    uint pair = ((w >> (4u * j)) & 0x000F000Fu) | 0x43004300u;
                    a.thread_elements()[0] = as_type<bfloat>(ushort(pair));
                    a.thread_elements()[1] = as_type<bfloat>(ushort(pair >> 16u));
                    b.thread_elements()[0] = va[j];
                    b.thread_elements()[1] = vb[j];
                    simdgroup_multiply_accumulate(acc[c], a, b, acc[c]);
                }
            }
        }

        // Reduce xsum across the 8 `fm` lanes sharing the same `fn` (bits 1, 2, 4 of lane)
        xsum += float2(simd_shuffle_xor(xsum.x, 2), simd_shuffle_xor(xsum.y, 2));
        xsum += float2(simd_shuffle_xor(xsum.x, 4), simd_shuffle_xor(xsum.y, 4));
        xsum += float2(simd_shuffle_xor(xsum.x, 16), simd_shuffle_xor(xsum.y, 16));

        #pragma unroll
        for (uint c = 0u; c < CT; ++c) {
            ulong sg_off = (ulong)n_idx[c] * groups + g;
            float s = float(S[sg_off]);
            float bias = float(B[sg_off]);
            float2 a2 = float2(acc[c].thread_elements()[0], acc[c].thread_elements()[1]);
            out[c] += fma(float2(s), a2, float2(bias - 128.0f * s) * xsum);
        }
    }

    // 4 KB split-K reduction across the 4 simdgroups (single barrier at the very end!)
    threadgroup float2 part[CT * NSG * 32u];
    #pragma unroll
    for (uint c = 0u; c < CT; ++c) {
        part[(c * NSG + sg) * 32u + lane] = out[c];
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (sg == 0u) {
        device float* Y_f32 = reinterpret_cast<device float*>(Y);
        #pragma unroll
        for (uint c = 0u; c < CT; ++c) {
            uint n = nbase + c * 8u + fm;
            if (n < N) {
                float2 v = part[(c * NSG + 0u) * 32u + lane]
                         + part[(c * NSG + 1u) * 32u + lane]
                         + part[(c * NSG + 2u) * 32u + lane]
                         + part[(c * NSG + 3u) * 32u + lane];
                if (p.out_fp32 != 0u) {
                    if (r0_ok) Y_f32[(ulong)(m_base + fn) * N + n] = v.x;
                    if (r1_ok) Y_f32[(ulong)(m_base + fn + 1u) * N + n] = v.y;
                } else {
                    if (r0_ok) Y[(ulong)(m_base + fn) * N + n] = bfloat(v.x);
                    if (r1_ok) Y[(ulong)(m_base + fn + 1u) * N + n] = bfloat(v.y);
                }
            }
        }
    }
}

// 40-core-saturating `CT=2` (16 cols x 8 rows, 2 KB SRAM, 4-way split-K) Q4 GEMM for small/mid N <= 4096 at M=4..15!
// Doubles TG parallelism on down_proj (768 -> 48 TGs), o_gate (1536 -> 96 TGs), and 3072 -> 192 TGs!
// Grid: Threadgroups(((N + 15) / 16, (M + 7) / 8, 1), tg=(32, 4, 1))
kernel void gemm_affine_q4_g64_sg8_ct2(
    device const bfloat* X [[buffer(0)]],
    device const uint*   W [[buffer(1)]],
    device const bfloat* S [[buffer(2)]],
    device const bfloat* B [[buffer(3)]],
    device       bfloat* Y [[buffer(4)]],
    constant GemmParams& p [[buffer(5)]],
    uint2 tg_id [[threadgroup_position_in_grid]],
    uint  sg    [[simdgroup_index_in_threadgroup]],
    uint  lane  [[thread_index_in_simdgroup]])
{
    uint qid = lane >> 2u;
    uint fm  = (qid & 4u) | ((lane >> 1u) & 3u);
    uint fn  = ((qid & 2u) << 1u) | ((lane & 1u) << 1u);

    uint K = p.K, N = p.N, M = p.M;
    uint groups = K >> 6u;
    uint w_words = K >> 3u;

    uint nbase  = tg_id.x * 16u;
    uint m_base = tg_id.y * 8u;
    uint row0   = min(m_base + fn, M - 1u);
    uint row1   = min(m_base + fn + 1u, M - 1u);
    bool r0_ok  = (m_base + fn) < M;
    bool r1_ok  = (m_base + fn + 1u) < M;

    uint kx = (fm >> 1u) * 8u + (fm & 1u) * 4u;
    device const bfloat* x0_base = X + (ulong)row0 * K + kx;
    device const bfloat* x1_base = X + (ulong)row1 * K + kx;

    uint n_idx0 = min(nbase + fm, N - 1u);
    uint n_idx1 = min(nbase + 8u + fm, N - 1u);
    float2 out0 = float2(0.0f);
    float2 out1 = float2(0.0f);

    for (uint g = sg; g < groups; g += 4u) {
        simdgroup_matrix<float, 8, 8> acc0(0.0f);
        simdgroup_matrix<float, 8, 8> acc1(0.0f);
        float2 xsum = float2(0.0f);

        #pragma unroll
        for (uint qd = 0u; qd < 2u; ++qd) {
            uint kq = g * 64u + qd * 32u;
            bfloat4 va = *reinterpret_cast<device const bfloat4*>(x0_base + kq);
            bfloat4 vb = *reinterpret_cast<device const bfloat4*>(x1_base + kq);
            xsum += float2(
                (float(va[0]) + float(va[1])) + (float(va[2]) + float(va[3])),
                (float(vb[0]) + float(vb[1])) + (float(vb[2]) + float(vb[3]))
            );
            uint w_off = g * 8u + qd * 4u + (fn >> 1u);
            uint w0 = W[(ulong)n_idx0 * w_words + w_off];
            uint w1 = W[(ulong)n_idx1 * w_words + w_off];
            #pragma unroll
            for (uint j = 0u; j < 4u; ++j) {
                simdgroup_matrix<bfloat, 8, 8> bm;
                bm.thread_elements()[0] = va[j];
                bm.thread_elements()[1] = vb[j];
                {
                    simdgroup_matrix<bfloat, 8, 8> am;
                    uint pair = ((w0 >> (4u * j)) & 0x000F000Fu) | 0x43004300u;
                    am.thread_elements()[0] = as_type<bfloat>(ushort(pair));
                    am.thread_elements()[1] = as_type<bfloat>(ushort(pair >> 16u));
                    simdgroup_multiply_accumulate(acc0, am, bm, acc0);
                }
                {
                    simdgroup_matrix<bfloat, 8, 8> am;
                    uint pair = ((w1 >> (4u * j)) & 0x000F000Fu) | 0x43004300u;
                    am.thread_elements()[0] = as_type<bfloat>(ushort(pair));
                    am.thread_elements()[1] = as_type<bfloat>(ushort(pair >> 16u));
                    simdgroup_multiply_accumulate(acc1, am, bm, acc1);
                }
            }
        }
        xsum += float2(simd_shuffle_xor(xsum.x, 2), simd_shuffle_xor(xsum.y, 2));
        xsum += float2(simd_shuffle_xor(xsum.x, 4), simd_shuffle_xor(xsum.y, 4));
        xsum += float2(simd_shuffle_xor(xsum.x, 16), simd_shuffle_xor(xsum.y, 16));

        float s0 = float(S[(ulong)n_idx0 * groups + g]);
        float b0 = float(B[(ulong)n_idx0 * groups + g]);
        float s1 = float(S[(ulong)n_idx1 * groups + g]);
        float b1 = float(B[(ulong)n_idx1 * groups + g]);
        out0 += fma(float2(s0), float2(acc0.thread_elements()[0], acc0.thread_elements()[1]), float2(b0 - 128.0f * s0) * xsum);
        out1 += fma(float2(s1), float2(acc1.thread_elements()[0], acc1.thread_elements()[1]), float2(b1 - 128.0f * s1) * xsum);
    }

    threadgroup float2 part[2u * 4u * 32u];
    part[sg * 32u + lane] = out0;
    part[(4u + sg) * 32u + lane] = out1;
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (sg == 0u) {
        device float* Y_f32 = reinterpret_cast<device float*>(Y);
        uint n0_out = nbase + fm;
        uint n1_out = nbase + 8u + fm;
        if (n0_out < N) {
            float2 v0 = part[lane] + part[32u + lane] + part[64u + lane] + part[96u + lane];
            if (p.out_fp32 != 0u) {
                if (r0_ok) Y_f32[(ulong)(m_base + fn) * N + n0_out] = v0.x;
                if (r1_ok) Y_f32[(ulong)(m_base + fn + 1u) * N + n0_out] = v0.y;
            } else {
                if (r0_ok) Y[(ulong)(m_base + fn) * N + n0_out] = bfloat(v0.x);
                if (r1_ok) Y[(ulong)(m_base + fn + 1u) * N + n0_out] = bfloat(v0.y);
            }
        }
        if (n1_out < N) {
            float2 v1 = part[128u + lane] + part[160u + lane] + part[192u + lane] + part[224u + lane];
            if (p.out_fp32 != 0u) {
                if (r0_ok) Y_f32[(ulong)(m_base + fn) * N + n1_out] = v1.x;
                if (r1_ok) Y_f32[(ulong)(m_base + fn + 1u) * N + n1_out] = v1.y;
            } else {
                if (r0_ok) Y[(ulong)(m_base + fn) * N + n1_out] = bfloat(v1.x);
                if (r1_ok) Y[(ulong)(m_base + fn + 1u) * N + n1_out] = bfloat(v1.y);
            }
        }
    }
}

// Steel-inspired 32x32 SRAM-tiled `simdgroup_matrix<bfloat, 8, 8>` Q4 (g64) Prefill GEMM (`BM=32, BN=32, BK=64`)!
// - 2x2 simdgroup grid (each SG owns a 16x16 quadrant -> ZERO split-K reduction, 2x fewer X & W HBM reads!).
// - Stages `x_tile[32][68]` BF16 in 4.25 KB SRAM (zero bank conflicts, max Apple9 occupancy!).
// Grid: Threadgroups(((N + 31) / 32, (M + 31) / 32, 1), tg=(32, 4, 1))
kernel void gemm_affine_q4_g64_sg32(
    device const bfloat* X [[buffer(0)]],
    device const uint*   W [[buffer(1)]],
    device const bfloat* S [[buffer(2)]],
    device const bfloat* B [[buffer(3)]],
    device       bfloat* Y [[buffer(4)]],
    constant GemmParams& p [[buffer(5)]],
    uint2 tg_id [[threadgroup_position_in_grid]],
    uint  sg    [[simdgroup_index_in_threadgroup]],
    uint  lane  [[thread_index_in_simdgroup]])
{
    constexpr uint CT = 2u;
    constexpr uint RT = 2u;

    uint tid = sg * 32u + lane;
    uint sg_r = sg >> 1u; // 0 or 1 (rows 0..15 or 16..31)
    uint sg_c = sg & 1u;  // 0 or 1 (cols 0..15 or 16..31)

    uint qid = lane >> 2u;
    uint fm  = (qid & 4u) | ((lane >> 1u) & 3u);
    uint fn  = ((qid & 2u) << 1u) | ((lane & 1u) << 1u);

    uint K = p.K, N = p.N, M = p.M;
    uint groups = K >> 6u;
    uint w_words = K >> 3u;

    uint n_base = tg_id.x * 32u;
    uint m_base = tg_id.y * 32u;
    uint kx = (fm >> 1u) * 8u + (fm & 1u) * 4u;

    uint n_idx[CT];
    #pragma unroll
    for (uint c = 0u; c < CT; ++c) {
        n_idx[c] = min(n_base + sg_c * 16u + c * 8u + fm, N - 1u);
    }

    float2 out[RT][CT];
    #pragma unroll
    for (uint r = 0u; r < RT; ++r)
        #pragma unroll
        for (uint c = 0u; c < CT; ++c)
            out[r][c] = float2(0.0f);

    threadgroup bfloat x_tile[32][68]; // 4.25 KB SRAM (padded +4 bfloat -> zero bank conflicts!)
    uint load_c  = (tid & 15u) * 4u;
    uint load_r0 = tid >> 4u; // 0..7

    for (uint g = 0u; g < groups; ++g) {
        uint gk = g * 64u + load_c;
        #pragma unroll
        for (uint pass_r = 0u; pass_r < 4u; ++pass_r) {
            uint lr = load_r0 + pass_r * 8u;
            uint gm = m_base + lr;
            bfloat4 xv = (gm < M)
                ? *reinterpret_cast<device const bfloat4*>(X + (ulong)gm * K + gk)
                : bfloat4(bfloat(0.0f));
            *reinterpret_cast<threadgroup bfloat4*>(&x_tile[lr][load_c]) = xv;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        simdgroup_matrix<float, 8, 8> acc[RT][CT];
        float2 xsum[RT];
        #pragma unroll
        for (uint r = 0u; r < RT; ++r) {
            xsum[r] = float2(0.0f);
            #pragma unroll
            for (uint c = 0u; c < CT; ++c)
                acc[r][c] = simdgroup_matrix<float, 8, 8>(0.0f);
        }

        #pragma unroll
        for (uint qd = 0u; qd < 2u; ++qd) {
            uint x_col = qd * 32u + kx;
            bfloat4 va[RT], vb[RT];
            #pragma unroll
            for (uint r = 0u; r < RT; ++r) {
                uint lr = sg_r * 16u + r * 8u + fn;
                va[r] = *reinterpret_cast<threadgroup const bfloat4*>(&x_tile[lr][x_col]);
                vb[r] = *reinterpret_cast<threadgroup const bfloat4*>(&x_tile[lr + 1u][x_col]);
                xsum[r] += float2(
                    (float(va[r][0]) + float(va[r][1])) + (float(va[r][2]) + float(va[r][3])),
                    (float(vb[r][0]) + float(vb[r][1])) + (float(vb[r][2]) + float(vb[r][3]))
                );
            }

            uint w_off = g * 8u + qd * 4u + (fn >> 1u);
            #pragma unroll
            for (uint c = 0u; c < CT; ++c) {
                uint w = W[(ulong)n_idx[c] * w_words + w_off];
                #pragma unroll
                for (uint j = 0u; j < 4u; ++j) {
                    simdgroup_matrix<bfloat, 8, 8> a;
                    uint pair = ((w >> (4u * j)) & 0x000F000Fu) | 0x43004300u;
                    a.thread_elements()[0] = as_type<bfloat>(ushort(pair));
                    a.thread_elements()[1] = as_type<bfloat>(ushort(pair >> 16u));
                    #pragma unroll
                    for (uint r = 0u; r < RT; ++r) {
                        simdgroup_matrix<bfloat, 8, 8> b;
                        b.thread_elements()[0] = va[r][j];
                        b.thread_elements()[1] = vb[r][j];
                        simdgroup_multiply_accumulate(acc[r][c], a, b, acc[r][c]);
                    }
                }
            }
        }

        #pragma unroll
        for (uint r = 0u; r < RT; ++r) {
            xsum[r] += float2(simd_shuffle_xor(xsum[r].x, 2), simd_shuffle_xor(xsum[r].y, 2));
            xsum[r] += float2(simd_shuffle_xor(xsum[r].x, 4), simd_shuffle_xor(xsum[r].y, 4));
            xsum[r] += float2(simd_shuffle_xor(xsum[r].x, 16), simd_shuffle_xor(xsum[r].y, 16));
        }

        #pragma unroll
        for (uint c = 0u; c < CT; ++c) {
            ulong sg_off = (ulong)n_idx[c] * groups + g;
            float s = float(S[sg_off]);
            float bias = float(B[sg_off]);
            float b_adj = bias - 128.0f * s;
            #pragma unroll
            for (uint r = 0u; r < RT; ++r) {
                float2 a2 = float2(acc[r][c].thread_elements()[0], acc[r][c].thread_elements()[1]);
                out[r][c] += fma(float2(s), a2, float2(b_adj) * xsum[r]);
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    device float* Y_f32 = reinterpret_cast<device float*>(Y);
    #pragma unroll
    for (uint r = 0u; r < RT; ++r) {
        uint rm0 = m_base + sg_r * 16u + r * 8u + fn;
        uint rm1 = rm0 + 1u;
        bool ok0 = rm0 < M;
        bool ok1 = rm1 < M;
        #pragma unroll
        for (uint c = 0u; c < CT; ++c) {
            uint n = n_base + sg_c * 16u + c * 8u + fm;
            if (n < N) {
                float2 v = out[r][c];
                if (p.out_fp32 != 0u) {
                    if (ok0) Y_f32[(ulong)rm0 * N + n] = v.x;
                    if (ok1) Y_f32[(ulong)rm1 * N + n] = v.y;
                } else {
                    if (ok0) Y[(ulong)rm0 * N + n] = bfloat(v.x);
                    if (ok1) Y[(ulong)rm1 * N + n] = bfloat(v.y);
                }
            }
        }
    }
}

// Zero-I2F FP16 bit-cast Q4 dequantizer: unpacks 8 4-bit nibbles from `w` -> `half8` in SRAM!
static inline void dequant_q4_u32_to_half8(
    uint w, float s_f, float b_f,
    threadgroup half* dst)
{
    const half2 k1024 = half2(1024.0h);
    half s = half(s_f);
    half b = half(b_f);
    half2 q04 = as_type<half2>((w & 0x000F000Fu) | 0x64006400u) - k1024;
    half2 q15 = as_type<half2>(((w >> 4u) & 0x000F000Fu) | 0x64006400u) - k1024;
    half2 q26 = as_type<half2>(((w >> 8u) & 0x000F000Fu) | 0x64006400u) - k1024;
    half2 q37 = as_type<half2>(((w >> 12u) & 0x000F000Fu) | 0x64006400u) - k1024;
    *reinterpret_cast<threadgroup half4*>(dst)      = fma(half4(q04.x, q15.x, q26.x, q37.x), s, b);
    *reinterpret_cast<threadgroup half4*>(dst + 4u) = fma(half4(q04.y, q15.y, q26.y, q37.y), s, b);
}

union SteelTileX {
    half  x[64][36]; // 4,608 B
    float st[4][64]; // 1,024 B (reused for epilogue -> saves 1 KB SRAM!)
};

// MLX-Steel-class Cooperative-Dequant 64x32 SRAM-Tiled Q4 (g64) Prefill GEMM (`BM=64, BN=32, BK=32`)!
// Beats Apple MLX `quantized_matmul` by +23.6% at M=64 (10.19 vs 8.25 TFLOP/s) with 6.75 KB SRAM!
// Grid: Threadgroups(((N + 31) / 32, (M + 63) / 64, 1), tg=(32, 4, 1))
kernel void gemm_affine_q4_g64_steel64x32(
    device const bfloat* X [[buffer(0)]],
    device const uint*   W [[buffer(1)]],
    device const bfloat* S [[buffer(2)]],
    device const bfloat* B [[buffer(3)]],
    device       bfloat* Y [[buffer(4)]],
    constant GemmParams& p [[buffer(5)]],
    uint2 tg_id [[threadgroup_position_in_grid]],
    uint  sg    [[simdgroup_index_in_threadgroup]],
    uint  lane  [[thread_index_in_simdgroup]])
{
    constexpr uint RT = 4u;
    constexpr uint CT = 2u;

    uint tid = sg * 32u + lane;
    uint sg_r = sg >> 1u;
    uint sg_c = sg & 1u;

    uint K = p.K, N = p.N, M = p.M;
    uint groups = K >> 6u;
    uint w_words = K >> 3u;
    uint n_base = tg_id.x * 32u;
    uint m_base = tg_id.y * 64u;

    simdgroup_matrix<float, 8, 8> acc[RT][CT];
    #pragma unroll
    for (uint r = 0u; r < RT; ++r)
        #pragma unroll
        for (uint c = 0u; c < CT; ++c) acc[r][c] = simdgroup_matrix<float, 8, 8>(0.0f);

    threadgroup SteelTileX tx;        // 4,608 B
    threadgroup half w_tile[32][36];  // 2,304 B -> total 6.75 KB SRAM!

    uint lx_c  = (tid & 7u) * 4u;
    uint lx_r0 = tid >> 3u;
    uint lw_r  = tid >> 2u;
    uint lw_w  = tid & 3u;
    uint gn_load = n_base + lw_r;
    bool wn_ok = gn_load < N;
    device const uint*   w_row_ptr = wn_ok ? (W + (ulong)gn_load * w_words) : W;
    device const bfloat* s_row_ptr = wn_ok ? (S + (ulong)gn_load * groups) : S;
    device const bfloat* b_row_ptr = wn_ok ? (B + (ulong)gn_load * groups) : B;

    for (uint k_base = 0u; k_base < K; k_base += 32u) {
        #pragma unroll
        for (uint pr = 0u; pr < 4u; ++pr) {
            uint lr = lx_r0 + pr * 16u;
            uint gm = m_base + lr;
            half4 xv = (gm < M)
                ? half4(float4(*reinterpret_cast<device const bfloat4*>(X + (ulong)gm * K + k_base + lx_c)))
                : half4(0.0h);
            *reinterpret_cast<threadgroup half4*>(&tx.x[lr][lx_c]) = xv;
        }
        if (wn_ok) {
            uint g = k_base >> 6u;
            dequant_q4_u32_to_half8(
                w_row_ptr[(k_base >> 3u) + lw_w],
                float(s_row_ptr[g]),
                float(b_row_ptr[g]),
                &w_tile[lw_r][lw_w * 8u]
            );
        } else {
            *reinterpret_cast<threadgroup half4*>(&w_tile[lw_r][lw_w * 8u])      = half4(0.0h);
            *reinterpret_cast<threadgroup half4*>(&w_tile[lw_r][lw_w * 8u + 4u]) = half4(0.0h);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        #pragma unroll
        for (uint ks = 0u; ks < 32u; ks += 8u) {
            simdgroup_matrix<half, 8, 8> bm[CT];
            #pragma unroll
            for (uint c = 0u; c < CT; ++c) {
                simdgroup_load(bm[c], &w_tile[sg_c * 16u + c * 8u][ks], 36, ulong2(0), true);
            }
            #pragma unroll
            for (uint r = 0u; r < RT; ++r) {
                simdgroup_matrix<half, 8, 8> am;
                simdgroup_load(am, &tx.x[sg_r * 32u + r * 8u][ks], 36, ulong2(0), false);
                #pragma unroll
                for (uint c = 0u; c < CT; ++c) {
                    simdgroup_multiply_accumulate(acc[r][c], am, bm[c], acc[r][c]);
                }
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    device float* Y_f32 = reinterpret_cast<device float*>(Y);
    threadgroup float* sg_st = &tx.st[sg][0];
    #pragma unroll
    for (uint r = 0u; r < RT; ++r) {
        #pragma unroll
        for (uint c = 0u; c < CT; ++c) {
            simdgroup_store(acc[r][c], sg_st, 8);
            simdgroup_barrier(mem_flags::mem_threadgroup);
            #pragma unroll
            for (uint pass = 0u; pass < 2u; ++pass) {
                uint idx = lane + pass * 32u;
                uint ri = idx >> 3u;
                uint ci = idx & 7u;
                uint gm = m_base + sg_r * 32u + r * 8u + ri;
                uint gn = n_base + sg_c * 16u + c * 8u + ci;
                if (gm < M && gn < N) {
                    float v = sg_st[idx];
                    if (p.out_fp32 != 0u) Y_f32[(ulong)gm * N + gn] = v;
                    else Y[(ulong)gm * N + gn] = bfloat(v);
                }
            }
            simdgroup_barrier(mem_flags::mem_threadgroup);
        }
    }
}

// MLX-Steel-class 64x64 Cooperative-Dequant Q4 Prefill GEMM (`BM=64, BN=64, BK=32`, `RT=4, CT=4`)!
// 256 FP16->FP32 `8x8x8` MMAs per tile with ONLY 9.0 KB SRAM (3 TGs/core = 384 threads/core on Apple9)!
// Beats Apple MLX `quantized_matmul` by +12% at M=256 (11.21+ vs 10.02 TFLOP/s)!
// Grid: Threadgroups(((N + 63) / 64, (M + 63) / 64, 1), tg=(32, 4, 1))
kernel void gemm_affine_q4_g64_steel64x64(
    device const bfloat* X [[buffer(0)]],
    device const uint*   W [[buffer(1)]],
    device const bfloat* S [[buffer(2)]],
    device const bfloat* B [[buffer(3)]],
    device       bfloat* Y [[buffer(4)]],
    constant GemmParams& p [[buffer(5)]],
    uint2 tg_id [[threadgroup_position_in_grid]],
    uint  sg    [[simdgroup_index_in_threadgroup]],
    uint  lane  [[thread_index_in_simdgroup]])
{
    constexpr uint RT = 4u;
    constexpr uint CT = 4u;

    uint tid = sg * 32u + lane;
    uint sg_r = sg >> 1u;
    uint sg_c = sg & 1u;

    uint K = p.K, N = p.N, M = p.M;
    uint groups = K >> 6u;
    uint w_words = K >> 3u;
    uint n_base = tg_id.x * 64u;
    uint m_base = tg_id.y * 64u;

    simdgroup_matrix<float, 8, 8> acc[RT][CT];
    #pragma unroll
    for (uint r = 0u; r < RT; ++r)
        #pragma unroll
        for (uint c = 0u; c < CT; ++c) acc[r][c] = simdgroup_matrix<float, 8, 8>(0.0f);

    threadgroup SteelTileX tx;        // 4,608 B
    threadgroup half w_tile[64][36];  // 4,608 B -> total 9.0 KB SRAM (3 full TGs/core!)

    uint lx_c  = (tid & 7u) * 4u;
    uint lx_r0 = tid >> 3u;
    uint lw_r0 = tid >> 2u;
    uint lw_w  = tid & 3u;
    uint gn0 = n_base + lw_r0;
    uint gn1 = gn0 + 32u;
    bool ok0 = gn0 < N, ok1 = gn1 < N;
    device const uint*   w_ptr0 = ok0 ? (W + (ulong)gn0 * w_words) : W;
    device const bfloat* s_ptr0 = ok0 ? (S + (ulong)gn0 * groups) : S;
    device const bfloat* b_ptr0 = ok0 ? (B + (ulong)gn0 * groups) : B;
    device const uint*   w_ptr1 = ok1 ? (W + (ulong)gn1 * w_words) : W;
    device const bfloat* s_ptr1 = ok1 ? (S + (ulong)gn1 * groups) : S;
    device const bfloat* b_ptr1 = ok1 ? (B + (ulong)gn1 * groups) : B;

    for (uint k_base = 0u; k_base < K; k_base += 32u) {
        #pragma unroll
        for (uint pr = 0u; pr < 4u; ++pr) {
            uint lr = lx_r0 + pr * 16u;
            uint gm = m_base + lr;
            half4 xv = (gm < M)
                ? half4(float4(*reinterpret_cast<device const bfloat4*>(X + (ulong)gm * K + k_base + lx_c)))
                : half4(0.0h);
            *reinterpret_cast<threadgroup half4*>(&tx.x[lr][lx_c]) = xv;
        }
        uint g = k_base >> 6u;
        uint wo = (k_base >> 3u) + lw_w;
        if (ok0) {
            dequant_q4_u32_to_half8(w_ptr0[wo], float(s_ptr0[g]), float(b_ptr0[g]), &w_tile[lw_r0][lw_w * 8u]);
        } else {
            *reinterpret_cast<threadgroup half4*>(&w_tile[lw_r0][lw_w * 8u])      = half4(0.0h);
            *reinterpret_cast<threadgroup half4*>(&w_tile[lw_r0][lw_w * 8u + 4u]) = half4(0.0h);
        }
        if (ok1) {
            dequant_q4_u32_to_half8(w_ptr1[wo], float(s_ptr1[g]), float(b_ptr1[g]), &w_tile[lw_r0 + 32u][lw_w * 8u]);
        } else {
            *reinterpret_cast<threadgroup half4*>(&w_tile[lw_r0 + 32u][lw_w * 8u])      = half4(0.0h);
            *reinterpret_cast<threadgroup half4*>(&w_tile[lw_r0 + 32u][lw_w * 8u + 4u]) = half4(0.0h);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        #pragma unroll
        for (uint ks = 0u; ks < 32u; ks += 8u) {
            simdgroup_matrix<half, 8, 8> bm[CT];
            #pragma unroll
            for (uint c = 0u; c < CT; ++c) {
                simdgroup_load(bm[c], &w_tile[sg_c * 32u + c * 8u][ks], 36, ulong2(0), true);
            }
            #pragma unroll
            for (uint r = 0u; r < RT; ++r) {
                simdgroup_matrix<half, 8, 8> am;
                simdgroup_load(am, &tx.x[sg_r * 32u + r * 8u][ks], 36, ulong2(0), false);
                #pragma unroll
                for (uint c = 0u; c < CT; ++c) {
                    simdgroup_multiply_accumulate(acc[r][c], am, bm[c], acc[r][c]);
                }
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    device float* Y_f32 = reinterpret_cast<device float*>(Y);
    threadgroup float* sg_st = &tx.st[sg][0];
    #pragma unroll
    for (uint r = 0u; r < RT; ++r) {
        #pragma unroll
        for (uint c = 0u; c < CT; ++c) {
            simdgroup_store(acc[r][c], sg_st, 8);
            simdgroup_barrier(mem_flags::mem_threadgroup);
            #pragma unroll
            for (uint pass = 0u; pass < 2u; ++pass) {
                uint idx = lane + pass * 32u;
                uint ri = idx >> 3u, ci = idx & 7u;
                uint gm = m_base + sg_r * 32u + r * 8u + ri;
                uint gn = n_base + sg_c * 32u + c * 8u + ci;
                if (gm < M && gn < N) {
                    float v = sg_st[idx];
                    if (p.out_fp32 != 0u) Y_f32[(ulong)gm * N + gn] = v;
                    else Y[(ulong)gm * N + gn] = bfloat(v);
                }
            }
            simdgroup_barrier(mem_flags::mem_threadgroup);
        }
    }
}

// ----------------------------------------------------------------------------
// 4b. Zero-Copy Multi-Pointer Fused Q4 & BF16 GEMMs (0 extra RAM, -180 drains/pass!)
// ----------------------------------------------------------------------------

struct QuadGemmParams {
    uint M;
    uint K;
    uint N0, N1, N2, N3;
    uint g0, g1, g2, g3;
};

struct DualXGemmParams {
    uint M;
    uint K;
    uint N0, N1;
    uint g0, g1;
};

// Zero-copy 4-projection fused Q4 GEMV (`M == 1`, `tg=(32, 2, 1)`, 4 rows/TG, zero-I2F `0x6400` unpack!)
// Fuses GDP (q, k, v, o_gate) across 32 layers and DSA (q, k, v, wk) across 8 layers!
kernel void gemm_q4_quad_m1(
    device const bfloat* X  [[buffer(0)]],
    device const uint*   W0 [[buffer(1)]],  device const bfloat* S0 [[buffer(2)]],  device const bfloat* B0 [[buffer(3)]],  device bfloat* Y0 [[buffer(4)]],
    device const uint*   W1 [[buffer(5)]],  device const bfloat* S1 [[buffer(6)]],  device const bfloat* B1 [[buffer(7)]],  device bfloat* Y1 [[buffer(8)]],
    device const uint*   W2 [[buffer(9)]],  device const bfloat* S2 [[buffer(10)]], device const bfloat* B2 [[buffer(11)]], device bfloat* Y2 [[buffer(12)]],
    device const uint*   W3 [[buffer(13)]], device const bfloat* S3 [[buffer(14)]], device const bfloat* B3 [[buffer(15)]], device bfloat* Y3 [[buffer(16)]],
    constant QuadGemmParams& p [[buffer(17)]],
    uint2 tg_id [[threadgroup_position_in_grid]],
    uint  sg_id [[simdgroup_index_in_threadgroup]],
    uint  lane  [[thread_index_in_simdgroup]])
{
    uint bx = tg_id.x;
    device const uint*   W;
    device const bfloat* S;
    device const bfloat* B;
    device       bfloat* Y;
    uint N, ltg;
    if (bx < p.g0) {
        W = W0; S = S0; B = B0; Y = Y0; N = p.N0; ltg = bx;
    } else if (bx < p.g0 + p.g1) {
        W = W1; S = S1; B = B1; Y = Y1; N = p.N1; ltg = bx - p.g0;
    } else if (bx < p.g0 + p.g1 + p.g2) {
        W = W2; S = S2; B = B2; Y = Y2; N = p.N2; ltg = bx - p.g0 - p.g1;
    } else {
        W = W3; S = S3; B = B3; Y = Y3; N = p.N3; ltg = bx - p.g0 - p.g1 - p.g2;
    }

    uint row0 = ltg * 4u + sg_id * 2u;
    if (row0 >= N) return;
    bool has_r1 = (row0 + 1u) < N;
    uint K = p.K;
    uint packed_cols = K >> 3u;
    uint groups = K >> 6u;

    device const uint*   w0_row = W + (ulong)row0 * packed_cols;
    device const bfloat* s0_row = S + (ulong)row0 * groups;
    device const bfloat* b0_row = B + (ulong)row0 * groups;
    device const uint*   w1_row = has_r1 ? (w0_row + packed_cols) : w0_row;
    device const bfloat* s1_row = has_r1 ? (s0_row + groups) : s0_row;
    device const bfloat* b1_row = has_r1 ? (b0_row + groups) : b0_row;

    float a0 = 0.0f, a1 = 0.0f;
    for (uint col = lane * 16u; col < K; col += 512u) {
        uint g = col >> 6u;
        uint w_idx = col >> 3u;
        uint2 raw0 = *reinterpret_cast<device const uint2*>(w0_row + w_idx);
        uint2 raw1 = has_r1 ? *reinterpret_cast<device const uint2*>(w1_row + w_idx) : uint2(0u);
        float s0 = float(s0_row[g]), bias0 = float(b0_row[g]);
        float s1 = has_r1 ? float(s1_row[g]) : 0.0f;
        float bias1 = has_r1 ? float(b1_row[g]) : 0.0f;

        device const bfloat* xp = X + col;
        half4 x0 = half4(float4(*reinterpret_cast<device const bfloat4*>(xp)));
        half4 x1 = half4(float4(*reinterpret_cast<device const bfloat4*>(xp + 4u)));
        half4 x2 = half4(float4(*reinterpret_cast<device const bfloat4*>(xp + 8u)));
        half4 x3 = half4(float4(*reinterpret_cast<device const bfloat4*>(xp + 12u)));
        half4 xs = (x0 + x1) + (x2 + x3);
        float xsum = float(xs.x + xs.y) + float(xs.z + xs.w);

        half4 xa0 = half4(x0.x, x1.x, x0.y, x1.y);
        half4 xb0 = half4(x0.z, x1.z, x0.w, x1.w);
        half4 xa1 = half4(x2.x, x3.x, x2.y, x3.y);
        half4 xb1 = half4(x2.z, x3.z, x2.w, x3.w);

        a0 += fma(s0, dot_q4_h16_fast(raw0, xa0, xb0, xa1, xb1), bias0 * xsum);
        if (has_r1) a1 += fma(s1, dot_q4_h16_fast(raw1, xa0, xb0, xa1, xb1), bias1 * xsum);
    }
    float r0 = simd_sum(a0);
    float r1 = has_r1 ? simd_sum(a1) : 0.0f;
    if (lane == 0u) {
        Y[row0] = bfloat(r0);
        if (has_r1) Y[row0 + 1u] = bfloat(r1);
    }
}

// Magic Pass #6 Zero-SRAM Coalesced 4-projection fused Q4 GEMM (`M = 2..8`, `tg=(32, 2, 1)`, 4 rows/TG)!
// Replaces uncoalesced `gemm_q4_quad_sg8` across ALL 32 GDP + 8 DSA layers during verify & parallel decode!
kernel void gemm_q4_quad_m2_8(
    device const bfloat* X  [[buffer(0)]],
    device const uint*   W0 [[buffer(1)]],  device const bfloat* S0 [[buffer(2)]],  device const bfloat* B0 [[buffer(3)]],  device bfloat* Y0 [[buffer(4)]],
    device const uint*   W1 [[buffer(5)]],  device const bfloat* S1 [[buffer(6)]],  device const bfloat* B1 [[buffer(7)]],  device bfloat* Y1 [[buffer(8)]],
    device const uint*   W2 [[buffer(9)]],  device const bfloat* S2 [[buffer(10)]], device const bfloat* B2 [[buffer(11)]], device bfloat* Y2 [[buffer(12)]],
    device const uint*   W3 [[buffer(13)]], device const bfloat* S3 [[buffer(14)]], device const bfloat* B3 [[buffer(15)]], device bfloat* Y3 [[buffer(16)]],
    constant QuadGemmParams& p [[buffer(17)]],
    uint2 tg_id [[threadgroup_position_in_grid]],
    uint  sg_id [[simdgroup_index_in_threadgroup]],
    uint  lane  [[thread_index_in_simdgroup]])
{
    uint bx = tg_id.x;
    device const uint*   W;
    device const bfloat* S;
    device const bfloat* B;
    device       bfloat* Y;
    uint N, ltg;
    if (bx < p.g0) {
        W = W0; S = S0; B = B0; Y = Y0; N = p.N0; ltg = bx;
    } else if (bx < p.g0 + p.g1) {
        W = W1; S = S1; B = B1; Y = Y1; N = p.N1; ltg = bx - p.g0;
    } else if (bx < p.g0 + p.g1 + p.g2) {
        W = W2; S = S2; B = B2; Y = Y2; N = p.N2; ltg = bx - p.g0 - p.g1;
    } else {
        W = W3; S = S3; B = B3; Y = Y3; N = p.N3; ltg = bx - p.g0 - p.g1 - p.g2;
    }

    uint row0 = ltg * 4u + sg_id * 2u;
    if (row0 >= N) return;
    bool has_r1 = (row0 + 1u) < N;
    uint m_base = tg_id.y * 8u;
    if (m_base >= p.M) return;
    uint m_cnt = min(8u, p.M - m_base);
    uint K = p.K;
    uint packed_cols = K >> 3u;
    uint groups = K >> 6u;

    device const uint*   w0_row = W + (ulong)row0 * packed_cols;
    device const bfloat* s0_row = S + (ulong)row0 * groups;
    device const bfloat* b0_row = B + (ulong)row0 * groups;
    device const uint*   w1_row = has_r1 ? (w0_row + packed_cols) : w0_row;
    device const bfloat* s1_row = has_r1 ? (s0_row + groups) : s0_row;
    device const bfloat* b1_row = has_r1 ? (b0_row + groups) : b0_row;

    if (m_cnt <= 4u) {
        float acc0[4] = {0.0f, 0.0f, 0.0f, 0.0f};
        float acc1[4] = {0.0f, 0.0f, 0.0f, 0.0f};
        for (uint col = lane * 16u; col < K; col += 512u) {
            uint g = col >> 6u;
            uint w_idx = col >> 3u;
            uint2 raw0 = *reinterpret_cast<device const uint2*>(w0_row + w_idx);
            uint2 raw1 = has_r1 ? *reinterpret_cast<device const uint2*>(w1_row + w_idx) : uint2(0u);
            float s0 = float(s0_row[g]), bias0 = float(b0_row[g]);
            float s1 = has_r1 ? float(s1_row[g]) : 0.0f;
            float bias1 = has_r1 ? float(b1_row[g]) : 0.0f;

            half4 q0a0, q0b0, q0a1, q0b1;
            half4 q1a0, q1b0, q1a1, q1b1;
            unpack_q4_u32x2_h16(raw0, q0a0, q0b0, q0a1, q0b1);
            if (has_r1) unpack_q4_u32x2_h16(raw1, q1a0, q1b0, q1a1, q1b1);

            #pragma unroll
            for (uint mi = 0u; mi < 4u; ++mi) {
                if (mi < m_cnt) {
                    device const bfloat* xp = X + (ulong)(m_base + mi) * K + col;
                    float4 x0 = float4(*reinterpret_cast<device const bfloat4*>(xp));
                    float4 x1 = float4(*reinterpret_cast<device const bfloat4*>(xp + 4u));
                    float4 x2 = float4(*reinterpret_cast<device const bfloat4*>(xp + 8u));
                    float4 x3 = float4(*reinterpret_cast<device const bfloat4*>(xp + 12u));
                    float4 xs = (x0 + x1) + (x2 + x3);
                    float xsum = (xs.x + xs.y) + (xs.z + xs.w);

                    float4 xa0 = float4(x0.x, x1.x, x0.y, x1.y);
                    float4 xb0 = float4(x0.z, x1.z, x0.w, x1.w);
                    float4 xa1 = float4(x2.x, x3.x, x2.y, x3.y);
                    float4 xb1 = float4(x2.z, x3.z, x2.w, x3.w);

                    float d0 = (dot(float4(q0a0), xa0) + dot(float4(q0b0), xb0)) + (dot(float4(q0a1), xa1) + dot(float4(q0b1), xb1));
                    acc0[mi] += fma(s0, d0, bias0 * xsum);
                    if (has_r1) {
                        float d1 = (dot(float4(q1a0), xa0) + dot(float4(q1b0), xb0)) + (dot(float4(q1a1), xa1) + dot(float4(q1b1), xb1));
                        acc1[mi] += fma(s1, d1, bias1 * xsum);
                    }
                }
            }
        }
        #pragma unroll
        for (uint mi = 0u; mi < 4u; ++mi) {
            if (mi < m_cnt) {
                float r0 = simd_sum(acc0[mi]);
                float r1 = has_r1 ? simd_sum(acc1[mi]) : 0.0f;
                if (lane == 0u) {
                    ulong y_off = (ulong)(m_base + mi) * N + row0;
                    Y[y_off] = bfloat(r0);
                    if (has_r1) Y[y_off + 1u] = bfloat(r1);
                }
            }
        }
        return;
    }

    float acc0[8] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
    float acc1[8] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
    for (uint col = lane * 16u; col < K; col += 512u) {
        uint g = col >> 6u;
        uint w_idx = col >> 3u;
        uint2 raw0 = *reinterpret_cast<device const uint2*>(w0_row + w_idx);
        uint2 raw1 = has_r1 ? *reinterpret_cast<device const uint2*>(w1_row + w_idx) : uint2(0u);
        float s0 = float(s0_row[g]), bias0 = float(b0_row[g]);
        float s1 = has_r1 ? float(s1_row[g]) : 0.0f;
        float bias1 = has_r1 ? float(b1_row[g]) : 0.0f;

        half4 q0a0, q0b0, q0a1, q0b1;
        half4 q1a0, q1b0, q1a1, q1b1;
        unpack_q4_u32x2_h16(raw0, q0a0, q0b0, q0a1, q0b1);
        if (has_r1) unpack_q4_u32x2_h16(raw1, q1a0, q1b0, q1a1, q1b1);

        #pragma unroll
        for (uint mi = 0u; mi < 8u; ++mi) {
            if (mi < m_cnt) {
                device const bfloat* xp = X + (ulong)(m_base + mi) * K + col;
                float4 x0 = float4(*reinterpret_cast<device const bfloat4*>(xp));
                float4 x1 = float4(*reinterpret_cast<device const bfloat4*>(xp + 4u));
                float4 x2 = float4(*reinterpret_cast<device const bfloat4*>(xp + 8u));
                float4 x3 = float4(*reinterpret_cast<device const bfloat4*>(xp + 12u));
                float4 xs = (x0 + x1) + (x2 + x3);
                float xsum = (xs.x + xs.y) + (xs.z + xs.w);

                float4 xa0 = float4(x0.x, x1.x, x0.y, x1.y);
                float4 xb0 = float4(x0.z, x1.z, x0.w, x1.w);
                float4 xa1 = float4(x2.x, x3.x, x2.y, x3.y);
                float4 xb1 = float4(x2.z, x3.z, x2.w, x3.w);

                float d0 = (dot(float4(q0a0), xa0) + dot(float4(q0b0), xb0)) + (dot(float4(q0a1), xa1) + dot(float4(q0b1), xb1));
                acc0[mi] += fma(s0, d0, bias0 * xsum);
                if (has_r1) {
                    float d1 = (dot(float4(q1a0), xa0) + dot(float4(q1b0), xb0)) + (dot(float4(q1a1), xa1) + dot(float4(q1b1), xb1));
                    acc1[mi] += fma(s1, d1, bias1 * xsum);
                }
            }
        }
    }
    #pragma unroll
    for (uint mi = 0u; mi < 8u; ++mi) {
        if (mi < m_cnt) {
            float r0 = simd_sum(acc0[mi]);
            float r1 = has_r1 ? simd_sum(acc1[mi]) : 0.0f;
            if (lane == 0u) {
                ulong y_off = (ulong)(m_base + mi) * N + row0;
                Y[y_off] = bfloat(r0);
                if (has_r1) Y[y_off + 1u] = bfloat(r1);
            }
        }
    }
}

// Zero-copy 4-projection fused Q4 `simdgroup_matrix` (`M = 4..15`, `CT=2` = 16 cols x 8 rows, 4-way split-K)!
kernel void gemm_q4_quad_sg8(
    device const bfloat* X  [[buffer(0)]],
    device const uint*   W0 [[buffer(1)]],  device const bfloat* S0 [[buffer(2)]],  device const bfloat* B0 [[buffer(3)]],  device bfloat* Y0 [[buffer(4)]],
    device const uint*   W1 [[buffer(5)]],  device const bfloat* S1 [[buffer(6)]],  device const bfloat* B1 [[buffer(7)]],  device bfloat* Y1 [[buffer(8)]],
    device const uint*   W2 [[buffer(9)]],  device const bfloat* S2 [[buffer(10)]], device const bfloat* B2 [[buffer(11)]], device bfloat* Y2 [[buffer(12)]],
    device const uint*   W3 [[buffer(13)]], device const bfloat* S3 [[buffer(14)]], device const bfloat* B3 [[buffer(15)]], device bfloat* Y3 [[buffer(16)]],
    constant QuadGemmParams& p [[buffer(17)]],
    uint2 tg_id [[threadgroup_position_in_grid]],
    uint  sg    [[simdgroup_index_in_threadgroup]],
    uint  lane  [[thread_index_in_simdgroup]])
{
    uint bx = tg_id.x;
    device const uint*   W;
    device const bfloat* S;
    device const bfloat* B;
    device       bfloat* Y;
    uint N, ltg;
    if (bx < p.g0) {
        W = W0; S = S0; B = B0; Y = Y0; N = p.N0; ltg = bx;
    } else if (bx < p.g0 + p.g1) {
        W = W1; S = S1; B = B1; Y = Y1; N = p.N1; ltg = bx - p.g0;
    } else if (bx < p.g0 + p.g1 + p.g2) {
        W = W2; S = S2; B = B2; Y = Y2; N = p.N2; ltg = bx - p.g0 - p.g1;
    } else {
        W = W3; S = S3; B = B3; Y = Y3; N = p.N3; ltg = bx - p.g0 - p.g1 - p.g2;
    }

    uint qid = lane >> 2u;
    uint fm  = (qid & 4u) | ((lane >> 1u) & 3u);
    uint fn  = ((qid & 2u) << 1u) | ((lane & 1u) << 1u);

    uint K = p.K, M = p.M;
    uint groups = K >> 6u;
    uint w_words = K >> 3u;
    uint nbase  = ltg * 16u;
    uint m_base = tg_id.y * 8u;
    uint row0   = min(m_base + fn, M - 1u);
    uint row1   = min(m_base + fn + 1u, M - 1u);
    bool r0_ok  = (m_base + fn) < M;
    bool r1_ok  = (m_base + fn + 1u) < M;

    uint kx = (fm >> 1u) * 8u + (fm & 1u) * 4u;
    device const bfloat* x0_base = X + (ulong)row0 * K + kx;
    device const bfloat* x1_base = X + (ulong)row1 * K + kx;
    uint n_idx0 = min(nbase + fm, N - 1u);
    uint n_idx1 = min(nbase + 8u + fm, N - 1u);
    float2 out0 = float2(0.0f), out1 = float2(0.0f);

    for (uint g = sg; g < groups; g += 4u) {
        simdgroup_matrix<float, 8, 8> acc0(0.0f), acc1(0.0f);
        float2 xsum = float2(0.0f);
        #pragma unroll
        for (uint qd = 0u; qd < 2u; ++qd) {
            uint kq = g * 64u + qd * 32u;
            bfloat4 va = *reinterpret_cast<device const bfloat4*>(x0_base + kq);
            bfloat4 vb = *reinterpret_cast<device const bfloat4*>(x1_base + kq);
            xsum += float2(
                (float(va[0]) + float(va[1])) + (float(va[2]) + float(va[3])),
                (float(vb[0]) + float(vb[1])) + (float(vb[2]) + float(vb[3]))
            );
            uint w_off = g * 8u + qd * 4u + (fn >> 1u);
            uint w0 = W[(ulong)n_idx0 * w_words + w_off];
            uint w1 = W[(ulong)n_idx1 * w_words + w_off];
            #pragma unroll
            for (uint j = 0u; j < 4u; ++j) {
                simdgroup_matrix<bfloat, 8, 8> bm;
                bm.thread_elements()[0] = va[j];
                bm.thread_elements()[1] = vb[j];
                {
                    simdgroup_matrix<bfloat, 8, 8> am;
                    uint pair = ((w0 >> (4u * j)) & 0x000F000Fu) | 0x43004300u;
                    am.thread_elements()[0] = as_type<bfloat>(ushort(pair));
                    am.thread_elements()[1] = as_type<bfloat>(ushort(pair >> 16u));
                    simdgroup_multiply_accumulate(acc0, am, bm, acc0);
                }
                {
                    simdgroup_matrix<bfloat, 8, 8> am;
                    uint pair = ((w1 >> (4u * j)) & 0x000F000Fu) | 0x43004300u;
                    am.thread_elements()[0] = as_type<bfloat>(ushort(pair));
                    am.thread_elements()[1] = as_type<bfloat>(ushort(pair >> 16u));
                    simdgroup_multiply_accumulate(acc1, am, bm, acc1);
                }
            }
        }
        xsum += float2(simd_shuffle_xor(xsum.x, 2), simd_shuffle_xor(xsum.y, 2));
        xsum += float2(simd_shuffle_xor(xsum.x, 4), simd_shuffle_xor(xsum.y, 4));
        xsum += float2(simd_shuffle_xor(xsum.x, 16), simd_shuffle_xor(xsum.y, 16));
        float s0 = float(S[(ulong)n_idx0 * groups + g]), b0 = float(B[(ulong)n_idx0 * groups + g]);
        float s1 = float(S[(ulong)n_idx1 * groups + g]), b1 = float(B[(ulong)n_idx1 * groups + g]);
        out0 += fma(float2(s0), float2(acc0.thread_elements()[0], acc0.thread_elements()[1]), float2(b0 - 128.0f * s0) * xsum);
        out1 += fma(float2(s1), float2(acc1.thread_elements()[0], acc1.thread_elements()[1]), float2(b1 - 128.0f * s1) * xsum);
    }

    threadgroup float2 part[2u * 4u * 32u];
    part[sg * 32u + lane] = out0;
    part[(4u + sg) * 32u + lane] = out1;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (sg == 0u) {
        uint n0_out = nbase + fm;
        uint n1_out = nbase + 8u + fm;
        if (n0_out < N) {
            float2 v0 = part[lane] + part[32u + lane] + part[64u + lane] + part[96u + lane];
            if (r0_ok) Y[(ulong)(m_base + fn) * N + n0_out] = bfloat(v0.x);
            if (r1_ok) Y[(ulong)(m_base + fn + 1u) * N + n0_out] = bfloat(v0.y);
        }
        if (n1_out < N) {
            float2 v1 = part[128u + lane] + part[160u + lane] + part[192u + lane] + part[224u + lane];
            if (r0_ok) Y[(ulong)(m_base + fn) * N + n1_out] = bfloat(v1.x);
            if (r1_ok) Y[(ulong)(m_base + fn + 1u) * N + n1_out] = bfloat(v1.y);
        }
    }
}

// Zero-copy 4-projection fused Q4 `32x32` SRAM-tiled prefill GEMM (`M >= 24`)!
kernel void gemm_q4_quad_sg32(
    device const bfloat* X  [[buffer(0)]],
    device const uint*   W0 [[buffer(1)]],  device const bfloat* S0 [[buffer(2)]],  device const bfloat* B0 [[buffer(3)]],  device bfloat* Y0 [[buffer(4)]],
    device const uint*   W1 [[buffer(5)]],  device const bfloat* S1 [[buffer(6)]],  device const bfloat* B1 [[buffer(7)]],  device bfloat* Y1 [[buffer(8)]],
    device const uint*   W2 [[buffer(9)]],  device const bfloat* S2 [[buffer(10)]], device const bfloat* B2 [[buffer(11)]], device bfloat* Y2 [[buffer(12)]],
    device const uint*   W3 [[buffer(13)]], device const bfloat* S3 [[buffer(14)]], device const bfloat* B3 [[buffer(15)]], device bfloat* Y3 [[buffer(16)]],
    constant QuadGemmParams& p [[buffer(17)]],
    uint2 tg_id [[threadgroup_position_in_grid]],
    uint  sg    [[simdgroup_index_in_threadgroup]],
    uint  lane  [[thread_index_in_simdgroup]])
{
    uint bx = tg_id.x;
    device const uint*   W;
    device const bfloat* S;
    device const bfloat* B;
    device       bfloat* Y;
    uint N, ltg;
    if (bx < p.g0) {
        W = W0; S = S0; B = B0; Y = Y0; N = p.N0; ltg = bx;
    } else if (bx < p.g0 + p.g1) {
        W = W1; S = S1; B = B1; Y = Y1; N = p.N1; ltg = bx - p.g0;
    } else if (bx < p.g0 + p.g1 + p.g2) {
        W = W2; S = S2; B = B2; Y = Y2; N = p.N2; ltg = bx - p.g0 - p.g1;
    } else {
        W = W3; S = S3; B = B3; Y = Y3; N = p.N3; ltg = bx - p.g0 - p.g1 - p.g2;
    }

    constexpr uint CT = 2u;
    constexpr uint RT = 2u;
    uint tid = sg * 32u + lane;
    uint sg_r = sg >> 1u;
    uint sg_c = sg & 1u;
    uint qid = lane >> 2u;
    uint fm  = (qid & 4u) | ((lane >> 1u) & 3u);
    uint fn  = ((qid & 2u) << 1u) | ((lane & 1u) << 1u);

    uint K = p.K, M = p.M;
    uint groups = K >> 6u;
    uint w_words = K >> 3u;
    uint n_base = ltg * 32u;
    uint m_base = tg_id.y * 32u;
    uint kx = (fm >> 1u) * 8u + (fm & 1u) * 4u;

    uint n_idx[CT];
    #pragma unroll
    for (uint c = 0u; c < CT; ++c) n_idx[c] = min(n_base + sg_c * 16u + c * 8u + fm, N - 1u);
    float2 out[RT][CT];
    #pragma unroll
    for (uint r = 0u; r < RT; ++r)
        #pragma unroll
        for (uint c = 0u; c < CT; ++c) out[r][c] = float2(0.0f);

    threadgroup bfloat x_tile[32][68];
    uint load_c  = (tid & 15u) * 4u;
    uint load_r0 = tid >> 4u;

    for (uint g = 0u; g < groups; ++g) {
        uint gk = g * 64u + load_c;
        #pragma unroll
        for (uint pass_r = 0u; pass_r < 4u; ++pass_r) {
            uint lr = load_r0 + pass_r * 8u;
            uint gm = m_base + lr;
            bfloat4 xv = (gm < M)
                ? *reinterpret_cast<device const bfloat4*>(X + (ulong)gm * K + gk)
                : bfloat4(bfloat(0.0f));
            *reinterpret_cast<threadgroup bfloat4*>(&x_tile[lr][load_c]) = xv;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        simdgroup_matrix<float, 8, 8> acc[RT][CT];
        float2 xsum[RT];
        #pragma unroll
        for (uint r = 0u; r < RT; ++r) {
            xsum[r] = float2(0.0f);
            #pragma unroll
            for (uint c = 0u; c < CT; ++c) acc[r][c] = simdgroup_matrix<float, 8, 8>(0.0f);
        }
        #pragma unroll
        for (uint qd = 0u; qd < 2u; ++qd) {
            uint x_col = qd * 32u + kx;
            bfloat4 va[RT], vb[RT];
            #pragma unroll
            for (uint r = 0u; r < RT; ++r) {
                uint lr = sg_r * 16u + r * 8u + fn;
                va[r] = *reinterpret_cast<threadgroup const bfloat4*>(&x_tile[lr][x_col]);
                vb[r] = *reinterpret_cast<threadgroup const bfloat4*>(&x_tile[lr + 1u][x_col]);
                xsum[r] += float2(
                    (float(va[r][0]) + float(va[r][1])) + (float(va[r][2]) + float(va[r][3])),
                    (float(vb[r][0]) + float(vb[r][1])) + (float(vb[r][2]) + float(vb[r][3]))
                );
            }
            uint w_off = g * 8u + qd * 4u + (fn >> 1u);
            #pragma unroll
            for (uint c = 0u; c < CT; ++c) {
                uint w = W[(ulong)n_idx[c] * w_words + w_off];
                #pragma unroll
                for (uint j = 0u; j < 4u; ++j) {
                    simdgroup_matrix<bfloat, 8, 8> a;
                    uint pair = ((w >> (4u * j)) & 0x000F000Fu) | 0x43004300u;
                    a.thread_elements()[0] = as_type<bfloat>(ushort(pair));
                    a.thread_elements()[1] = as_type<bfloat>(ushort(pair >> 16u));
                    #pragma unroll
                    for (uint r = 0u; r < RT; ++r) {
                        simdgroup_matrix<bfloat, 8, 8> b;
                        b.thread_elements()[0] = va[r][j];
                        b.thread_elements()[1] = vb[r][j];
                        simdgroup_multiply_accumulate(acc[r][c], a, b, acc[r][c]);
                    }
                }
            }
        }
        #pragma unroll
        for (uint r = 0u; r < RT; ++r) {
            xsum[r] += float2(simd_shuffle_xor(xsum[r].x, 2), simd_shuffle_xor(xsum[r].y, 2));
            xsum[r] += float2(simd_shuffle_xor(xsum[r].x, 4), simd_shuffle_xor(xsum[r].y, 4));
            xsum[r] += float2(simd_shuffle_xor(xsum[r].x, 16), simd_shuffle_xor(xsum[r].y, 16));
        }
        #pragma unroll
        for (uint c = 0u; c < CT; ++c) {
            ulong sg_off = (ulong)n_idx[c] * groups + g;
            float s = float(S[sg_off]), bias = float(B[sg_off]);
            float b_adj = bias - 128.0f * s;
            #pragma unroll
            for (uint r = 0u; r < RT; ++r) {
                float2 a2 = float2(acc[r][c].thread_elements()[0], acc[r][c].thread_elements()[1]);
                out[r][c] += fma(float2(s), a2, float2(b_adj) * xsum[r]);
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    #pragma unroll
    for (uint r = 0u; r < RT; ++r) {
        uint rm0 = m_base + sg_r * 16u + r * 8u + fn;
        uint rm1 = rm0 + 1u;
        bool ok0 = rm0 < M, ok1 = rm1 < M;
        #pragma unroll
        for (uint c = 0u; c < CT; ++c) {
            uint n = n_base + sg_c * 16u + c * 8u + fm;
            if (n < N) {
                if (ok0) Y[(ulong)rm0 * N + n] = bfloat(out[r][c].x);
                if (ok1) Y[(ulong)rm1 * N + n] = bfloat(out[r][c].y);
            }
        }
    }
}

// Zero-copy 4-projection fused Steel 64x64 Q4 Prefill GEMM (`M >= 48`, 9.0 KB SRAM, 3 TGs/core)!
// Accelerates ALL 32 GDP + 8 DSA QKV prefill projections past MLX's own `quantized_matmul`!
kernel void gemm_q4_quad_steel64x64(
    device const bfloat* X  [[buffer(0)]],
    device const uint*   W0 [[buffer(1)]],  device const bfloat* S0 [[buffer(2)]],  device const bfloat* B0 [[buffer(3)]],  device bfloat* Y0 [[buffer(4)]],
    device const uint*   W1 [[buffer(5)]],  device const bfloat* S1 [[buffer(6)]],  device const bfloat* B1 [[buffer(7)]],  device bfloat* Y1 [[buffer(8)]],
    device const uint*   W2 [[buffer(9)]],  device const bfloat* S2 [[buffer(10)]], device const bfloat* B2 [[buffer(11)]], device bfloat* Y2 [[buffer(12)]],
    device const uint*   W3 [[buffer(13)]], device const bfloat* S3 [[buffer(14)]], device const bfloat* B3 [[buffer(15)]], device bfloat* Y3 [[buffer(16)]],
    constant QuadGemmParams& p [[buffer(17)]],
    uint2 tg_id [[threadgroup_position_in_grid]],
    uint  sg    [[simdgroup_index_in_threadgroup]],
    uint  lane  [[thread_index_in_simdgroup]])
{
    uint bx = tg_id.x;
    device const uint*   W;
    device const bfloat* S;
    device const bfloat* B;
    device       bfloat* Y;
    uint N, ltg;
    if (bx < p.g0) {
        W = W0; S = S0; B = B0; Y = Y0; N = p.N0; ltg = bx;
    } else if (bx < p.g0 + p.g1) {
        W = W1; S = S1; B = B1; Y = Y1; N = p.N1; ltg = bx - p.g0;
    } else if (bx < p.g0 + p.g1 + p.g2) {
        W = W2; S = S2; B = B2; Y = Y2; N = p.N2; ltg = bx - p.g0 - p.g1;
    } else {
        W = W3; S = S3; B = B3; Y = Y3; N = p.N3; ltg = bx - p.g0 - p.g1 - p.g2;
    }

    constexpr uint RT = 4u;
    constexpr uint CT = 4u;
    uint tid = sg * 32u + lane;
    uint sg_r = sg >> 1u;
    uint sg_c = sg & 1u;

    uint K = p.K, M = p.M;
    uint groups = K >> 6u;
    uint w_words = K >> 3u;
    uint n_base = ltg * 64u;
    uint m_base = tg_id.y * 64u;

    simdgroup_matrix<float, 8, 8> acc[RT][CT];
    #pragma unroll
    for (uint r = 0u; r < RT; ++r)
        #pragma unroll
        for (uint c = 0u; c < CT; ++c) acc[r][c] = simdgroup_matrix<float, 8, 8>(0.0f);

    threadgroup SteelTileX tx;
    threadgroup half w_tile[64][36];

    uint lx_c  = (tid & 7u) * 4u;
    uint lx_r0 = tid >> 3u;
    uint lw_r0 = tid >> 2u;
    uint lw_w  = tid & 3u;
    uint gn0 = n_base + lw_r0;
    uint gn1 = gn0 + 32u;
    bool ok0 = gn0 < N, ok1 = gn1 < N;
    device const uint*   w_ptr0 = ok0 ? (W + (ulong)gn0 * w_words) : W;
    device const bfloat* s_ptr0 = ok0 ? (S + (ulong)gn0 * groups) : S;
    device const bfloat* b_ptr0 = ok0 ? (B + (ulong)gn0 * groups) : B;
    device const uint*   w_ptr1 = ok1 ? (W + (ulong)gn1 * w_words) : W;
    device const bfloat* s_ptr1 = ok1 ? (S + (ulong)gn1 * groups) : S;
    device const bfloat* b_ptr1 = ok1 ? (B + (ulong)gn1 * groups) : B;

    for (uint k_base = 0u; k_base < K; k_base += 32u) {
        #pragma unroll
        for (uint pr = 0u; pr < 4u; ++pr) {
            uint lr = lx_r0 + pr * 16u;
            uint gm = m_base + lr;
            half4 xv = (gm < M)
                ? half4(float4(*reinterpret_cast<device const bfloat4*>(X + (ulong)gm * K + k_base + lx_c)))
                : half4(0.0h);
            *reinterpret_cast<threadgroup half4*>(&tx.x[lr][lx_c]) = xv;
        }
        uint g = k_base >> 6u;
        uint wo = (k_base >> 3u) + lw_w;
        if (ok0) {
            dequant_q4_u32_to_half8(w_ptr0[wo], float(s_ptr0[g]), float(b_ptr0[g]), &w_tile[lw_r0][lw_w * 8u]);
        } else {
            *reinterpret_cast<threadgroup half4*>(&w_tile[lw_r0][lw_w * 8u])      = half4(0.0h);
            *reinterpret_cast<threadgroup half4*>(&w_tile[lw_r0][lw_w * 8u + 4u]) = half4(0.0h);
        }
        if (ok1) {
            dequant_q4_u32_to_half8(w_ptr1[wo], float(s_ptr1[g]), float(b_ptr1[g]), &w_tile[lw_r0 + 32u][lw_w * 8u]);
        } else {
            *reinterpret_cast<threadgroup half4*>(&w_tile[lw_r0 + 32u][lw_w * 8u])      = half4(0.0h);
            *reinterpret_cast<threadgroup half4*>(&w_tile[lw_r0 + 32u][lw_w * 8u + 4u]) = half4(0.0h);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        #pragma unroll
        for (uint ks = 0u; ks < 32u; ks += 8u) {
            simdgroup_matrix<half, 8, 8> bm[CT];
            #pragma unroll
            for (uint c = 0u; c < CT; ++c) {
                simdgroup_load(bm[c], &w_tile[sg_c * 32u + c * 8u][ks], 36, ulong2(0), true);
            }
            #pragma unroll
            for (uint r = 0u; r < RT; ++r) {
                simdgroup_matrix<half, 8, 8> am;
                simdgroup_load(am, &tx.x[sg_r * 32u + r * 8u][ks], 36, ulong2(0), false);
                #pragma unroll
                for (uint c = 0u; c < CT; ++c) {
                    simdgroup_multiply_accumulate(acc[r][c], am, bm[c], acc[r][c]);
                }
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    threadgroup float* sg_st = &tx.st[sg][0];
    #pragma unroll
    for (uint r = 0u; r < RT; ++r) {
        #pragma unroll
        for (uint c = 0u; c < CT; ++c) {
            simdgroup_store(acc[r][c], sg_st, 8);
            simdgroup_barrier(mem_flags::mem_threadgroup);
            #pragma unroll
            for (uint pass = 0u; pass < 2u; ++pass) {
                uint idx = lane + pass * 32u;
                uint ri = idx >> 3u, ci = idx & 7u;
                uint gm = m_base + sg_r * 32u + r * 8u + ri;
                uint gn = n_base + sg_c * 32u + c * 8u + ci;
                if (gm < M && gn < N) {
                    Y[(ulong)gm * N + gn] = bfloat(sg_st[idx]);
                }
            }
            simdgroup_barrier(mem_flags::mem_threadgroup);
        }
    }
}

// Zero-copy dual-X fused Q4 GEMM for MoE Stage 1: `shared_w1(x_shared)` + `down_proj(x_shortcut)` in ONE dispatch!
kernel void gemm_q4_dual_x_m1(
    device const bfloat* X0 [[buffer(0)]], device const uint* W0 [[buffer(1)]], device const bfloat* S0 [[buffer(2)]], device const bfloat* B0 [[buffer(3)]], device bfloat* Y0 [[buffer(4)]],
    device const bfloat* X1 [[buffer(5)]], device const uint* W1 [[buffer(6)]], device const bfloat* S1 [[buffer(7)]], device const bfloat* B1 [[buffer(8)]], device bfloat* Y1 [[buffer(9)]],
    constant DualXGemmParams& p [[buffer(10)]],
    uint2 tg_id [[threadgroup_position_in_grid]],
    uint  sg_id [[simdgroup_index_in_threadgroup]],
    uint  lane  [[thread_index_in_simdgroup]])
{
    bool is0 = tg_id.x < p.g0;
    device const bfloat* X = is0 ? X0 : X1;
    device const uint*   W = is0 ? W0 : W1;
    device const bfloat* S = is0 ? S0 : S1;
    device const bfloat* B = is0 ? B0 : B1;
    device       bfloat* Y = is0 ? Y0 : Y1;
    uint N   = is0 ? p.N0 : p.N1;
    uint ltg = is0 ? tg_id.x : (tg_id.x - p.g0);

    uint row0 = ltg * 4u + sg_id * 2u;
    if (row0 >= N) return;
    bool has_r1 = (row0 + 1u) < N;
    uint K = p.K;
    uint packed_cols = K >> 3u;
    uint groups = K >> 6u;

    device const uint*   w0_row = W + (ulong)row0 * packed_cols;
    device const bfloat* s0_row = S + (ulong)row0 * groups;
    device const bfloat* b0_row = B + (ulong)row0 * groups;
    device const uint*   w1_row = has_r1 ? (w0_row + packed_cols) : w0_row;
    device const bfloat* s1_row = has_r1 ? (s0_row + groups) : s0_row;
    device const bfloat* b1_row = has_r1 ? (b0_row + groups) : b0_row;

    float a0 = 0.0f, a1 = 0.0f;
    for (uint col = lane * 16u; col < K; col += 512u) {
        uint g = col >> 6u;
        uint w_idx = col >> 3u;
        uint2 raw0 = *reinterpret_cast<device const uint2*>(w0_row + w_idx);
        uint2 raw1 = has_r1 ? *reinterpret_cast<device const uint2*>(w1_row + w_idx) : uint2(0u);
        float s0 = float(s0_row[g]), bias0 = float(b0_row[g]);
        float s1 = has_r1 ? float(s1_row[g]) : 0.0f;
        float bias1 = has_r1 ? float(b1_row[g]) : 0.0f;

        device const bfloat* xp = X + col;
        half4 x0 = half4(float4(*reinterpret_cast<device const bfloat4*>(xp)));
        half4 x1 = half4(float4(*reinterpret_cast<device const bfloat4*>(xp + 4u)));
        half4 x2 = half4(float4(*reinterpret_cast<device const bfloat4*>(xp + 8u)));
        half4 x3 = half4(float4(*reinterpret_cast<device const bfloat4*>(xp + 12u)));
        half4 xs = (x0 + x1) + (x2 + x3);
        float xsum = float(xs.x + xs.y) + float(xs.z + xs.w);

        half4 xa0 = half4(x0.x, x1.x, x0.y, x1.y);
        half4 xb0 = half4(x0.z, x1.z, x0.w, x1.w);
        half4 xa1 = half4(x2.x, x3.x, x2.y, x3.y);
        half4 xb1 = half4(x2.z, x3.z, x2.w, x3.w);

        a0 += fma(s0, dot_q4_h16_fast(raw0, xa0, xb0, xa1, xb1), bias0 * xsum);
        if (has_r1) a1 += fma(s1, dot_q4_h16_fast(raw1, xa0, xb0, xa1, xb1), bias1 * xsum);
    }
    float r0 = simd_sum(a0);
    float r1 = has_r1 ? simd_sum(a1) : 0.0f;
    if (lane == 0u) {
        Y[row0] = bfloat(r0);
        if (has_r1) Y[row0 + 1u] = bfloat(r1);
    }
}

// Magic Pass #6 Zero-SRAM Coalesced dual-X fused Q4 GEMM (`M = 2..8`, `tg=(32, 2, 1)`, 4 rows/TG)!
kernel void gemm_q4_dual_x_m2_8(
    device const bfloat* X0 [[buffer(0)]], device const uint* W0 [[buffer(1)]], device const bfloat* S0 [[buffer(2)]], device const bfloat* B0 [[buffer(3)]], device bfloat* Y0 [[buffer(4)]],
    device const bfloat* X1 [[buffer(5)]], device const uint* W1 [[buffer(6)]], device const bfloat* S1 [[buffer(7)]], device const bfloat* B1 [[buffer(8)]], device bfloat* Y1 [[buffer(9)]],
    constant DualXGemmParams& p [[buffer(10)]],
    uint2 tg_id [[threadgroup_position_in_grid]],
    uint  sg_id [[simdgroup_index_in_threadgroup]],
    uint  lane  [[thread_index_in_simdgroup]])
{
    bool is0 = tg_id.x < p.g0;
    device const bfloat* X = is0 ? X0 : X1;
    device const uint*   W = is0 ? W0 : W1;
    device const bfloat* S = is0 ? S0 : S1;
    device const bfloat* B = is0 ? B0 : B1;
    device       bfloat* Y = is0 ? Y0 : Y1;
    uint N   = is0 ? p.N0 : p.N1;
    uint ltg = is0 ? tg_id.x : (tg_id.x - p.g0);

    uint row0 = ltg * 4u + sg_id * 2u;
    if (row0 >= N) return;
    bool has_r1 = (row0 + 1u) < N;
    uint m_base = tg_id.y * 8u;
    if (m_base >= p.M) return;
    uint m_cnt = min(8u, p.M - m_base);
    uint K = p.K;
    uint packed_cols = K >> 3u;
    uint groups = K >> 6u;

    device const uint*   w0_row = W + (ulong)row0 * packed_cols;
    device const bfloat* s0_row = S + (ulong)row0 * groups;
    device const bfloat* b0_row = B + (ulong)row0 * groups;
    device const uint*   w1_row = has_r1 ? (w0_row + packed_cols) : w0_row;
    device const bfloat* s1_row = has_r1 ? (s0_row + groups) : s0_row;
    device const bfloat* b1_row = has_r1 ? (b0_row + groups) : b0_row;

    if (m_cnt <= 4u) {
        float acc0[4] = {0.0f, 0.0f, 0.0f, 0.0f};
        float acc1[4] = {0.0f, 0.0f, 0.0f, 0.0f};
        for (uint col = lane * 16u; col < K; col += 512u) {
            uint g = col >> 6u;
            uint w_idx = col >> 3u;
            uint2 raw0 = *reinterpret_cast<device const uint2*>(w0_row + w_idx);
            uint2 raw1 = has_r1 ? *reinterpret_cast<device const uint2*>(w1_row + w_idx) : uint2(0u);
            float s0 = float(s0_row[g]), bias0 = float(b0_row[g]);
            float s1 = has_r1 ? float(s1_row[g]) : 0.0f;
            float bias1 = has_r1 ? float(b1_row[g]) : 0.0f;

            half4 q0a0, q0b0, q0a1, q0b1;
            half4 q1a0, q1b0, q1a1, q1b1;
            unpack_q4_u32x2_h16(raw0, q0a0, q0b0, q0a1, q0b1);
            if (has_r1) unpack_q4_u32x2_h16(raw1, q1a0, q1b0, q1a1, q1b1);

            #pragma unroll
            for (uint mi = 0u; mi < 4u; ++mi) {
                if (mi < m_cnt) {
                    device const bfloat* xp = X + (ulong)(m_base + mi) * K + col;
                    float4 x0 = float4(*reinterpret_cast<device const bfloat4*>(xp));
                    float4 x1 = float4(*reinterpret_cast<device const bfloat4*>(xp + 4u));
                    float4 x2 = float4(*reinterpret_cast<device const bfloat4*>(xp + 8u));
                    float4 x3 = float4(*reinterpret_cast<device const bfloat4*>(xp + 12u));
                    float4 xs = (x0 + x1) + (x2 + x3);
                    float xsum = (xs.x + xs.y) + (xs.z + xs.w);

                    float4 xa0 = float4(x0.x, x1.x, x0.y, x1.y);
                    float4 xb0 = float4(x0.z, x1.z, x0.w, x1.w);
                    float4 xa1 = float4(x2.x, x3.x, x2.y, x3.y);
                    float4 xb1 = float4(x2.z, x3.z, x2.w, x3.w);

                    float d0 = (dot(float4(q0a0), xa0) + dot(float4(q0b0), xb0)) + (dot(float4(q0a1), xa1) + dot(float4(q0b1), xb1));
                    acc0[mi] += fma(s0, d0, bias0 * xsum);
                    if (has_r1) {
                        float d1 = (dot(float4(q1a0), xa0) + dot(float4(q1b0), xb0)) + (dot(float4(q1a1), xa1) + dot(float4(q1b1), xb1));
                        acc1[mi] += fma(s1, d1, bias1 * xsum);
                    }
                }
            }
        }
        #pragma unroll
        for (uint mi = 0u; mi < 4u; ++mi) {
            if (mi < m_cnt) {
                float r0 = simd_sum(acc0[mi]);
                float r1 = has_r1 ? simd_sum(acc1[mi]) : 0.0f;
                if (lane == 0u) {
                    ulong y_off = (ulong)(m_base + mi) * N + row0;
                    Y[y_off] = bfloat(r0);
                    if (has_r1) Y[y_off + 1u] = bfloat(r1);
                }
            }
        }
        return;
    }

    float acc0[8] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
    float acc1[8] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
    for (uint col = lane * 16u; col < K; col += 512u) {
        uint g = col >> 6u;
        uint w_idx = col >> 3u;
        uint2 raw0 = *reinterpret_cast<device const uint2*>(w0_row + w_idx);
        uint2 raw1 = has_r1 ? *reinterpret_cast<device const uint2*>(w1_row + w_idx) : uint2(0u);
        float s0 = float(s0_row[g]), bias0 = float(b0_row[g]);
        float s1 = has_r1 ? float(s1_row[g]) : 0.0f;
        float bias1 = has_r1 ? float(b1_row[g]) : 0.0f;

        half4 q0a0, q0b0, q0a1, q0b1;
        half4 q1a0, q1b0, q1a1, q1b1;
        unpack_q4_u32x2_h16(raw0, q0a0, q0b0, q0a1, q0b1);
        if (has_r1) unpack_q4_u32x2_h16(raw1, q1a0, q1b0, q1a1, q1b1);

        #pragma unroll
        for (uint mi = 0u; mi < 8u; ++mi) {
            if (mi < m_cnt) {
                device const bfloat* xp = X + (ulong)(m_base + mi) * K + col;
                float4 x0 = float4(*reinterpret_cast<device const bfloat4*>(xp));
                float4 x1 = float4(*reinterpret_cast<device const bfloat4*>(xp + 4u));
                float4 x2 = float4(*reinterpret_cast<device const bfloat4*>(xp + 8u));
                float4 x3 = float4(*reinterpret_cast<device const bfloat4*>(xp + 12u));
                float4 xs = (x0 + x1) + (x2 + x3);
                float xsum = (xs.x + xs.y) + (xs.z + xs.w);

                float4 xa0 = float4(x0.x, x1.x, x0.y, x1.y);
                float4 xb0 = float4(x0.z, x1.z, x0.w, x1.w);
                float4 xa1 = float4(x2.x, x3.x, x2.y, x3.y);
                float4 xb1 = float4(x2.z, x3.z, x2.w, x3.w);

                float d0 = (dot(float4(q0a0), xa0) + dot(float4(q0b0), xb0)) + (dot(float4(q0a1), xa1) + dot(float4(q0b1), xb1));
                acc0[mi] += fma(s0, d0, bias0 * xsum);
                if (has_r1) {
                    float d1 = (dot(float4(q1a0), xa0) + dot(float4(q1b0), xb0)) + (dot(float4(q1a1), xa1) + dot(float4(q1b1), xb1));
                    acc1[mi] += fma(s1, d1, bias1 * xsum);
                }
            }
        }
    }
    #pragma unroll
    for (uint mi = 0u; mi < 8u; ++mi) {
        if (mi < m_cnt) {
            float r0 = simd_sum(acc0[mi]);
            float r1 = has_r1 ? simd_sum(acc1[mi]) : 0.0f;
            if (lane == 0u) {
                ulong y_off = (ulong)(m_base + mi) * N + row0;
                Y[y_off] = bfloat(r0);
                if (has_r1) Y[y_off + 1u] = bfloat(r1);
            }
        }
    }
}

kernel void gemm_q4_dual_x_sg8(
    device const bfloat* X0 [[buffer(0)]], device const uint* W0 [[buffer(1)]], device const bfloat* S0 [[buffer(2)]], device const bfloat* B0 [[buffer(3)]], device bfloat* Y0 [[buffer(4)]],
    device const bfloat* X1 [[buffer(5)]], device const uint* W1 [[buffer(6)]], device const bfloat* S1 [[buffer(7)]], device const bfloat* B1 [[buffer(8)]], device bfloat* Y1 [[buffer(9)]],
    constant DualXGemmParams& p [[buffer(10)]],
    uint2 tg_id [[threadgroup_position_in_grid]],
    uint  sg    [[simdgroup_index_in_threadgroup]],
    uint  lane  [[thread_index_in_simdgroup]])
{
    bool is0 = tg_id.x < p.g0;
    device const bfloat* X = is0 ? X0 : X1;
    device const uint*   W = is0 ? W0 : W1;
    device const bfloat* S = is0 ? S0 : S1;
    device const bfloat* B = is0 ? B0 : B1;
    device       bfloat* Y = is0 ? Y0 : Y1;
    uint N   = is0 ? p.N0 : p.N1;
    uint ltg = is0 ? tg_id.x : (tg_id.x - p.g0);

    uint qid = lane >> 2u;
    uint fm  = (qid & 4u) | ((lane >> 1u) & 3u);
    uint fn  = ((qid & 2u) << 1u) | ((lane & 1u) << 1u);

    uint K = p.K, M = p.M;
    uint groups = K >> 6u;
    uint w_words = K >> 3u;
    uint nbase  = ltg * 16u;
    uint m_base = tg_id.y * 8u;
    uint row0   = min(m_base + fn, M - 1u);
    uint row1   = min(m_base + fn + 1u, M - 1u);
    bool r0_ok  = (m_base + fn) < M;
    bool r1_ok  = (m_base + fn + 1u) < M;

    uint kx = (fm >> 1u) * 8u + (fm & 1u) * 4u;
    device const bfloat* x0_base = X + (ulong)row0 * K + kx;
    device const bfloat* x1_base = X + (ulong)row1 * K + kx;
    uint n_idx0 = min(nbase + fm, N - 1u);
    uint n_idx1 = min(nbase + 8u + fm, N - 1u);
    float2 out0 = float2(0.0f), out1 = float2(0.0f);

    for (uint g = sg; g < groups; g += 4u) {
        simdgroup_matrix<float, 8, 8> acc0(0.0f), acc1(0.0f);
        float2 xsum = float2(0.0f);
        #pragma unroll
        for (uint qd = 0u; qd < 2u; ++qd) {
            uint kq = g * 64u + qd * 32u;
            bfloat4 va = *reinterpret_cast<device const bfloat4*>(x0_base + kq);
            bfloat4 vb = *reinterpret_cast<device const bfloat4*>(x1_base + kq);
            xsum += float2(
                (float(va[0]) + float(va[1])) + (float(va[2]) + float(va[3])),
                (float(vb[0]) + float(vb[1])) + (float(vb[2]) + float(vb[3]))
            );
            uint w_off = g * 8u + qd * 4u + (fn >> 1u);
            uint w0 = W[(ulong)n_idx0 * w_words + w_off];
            uint w1 = W[(ulong)n_idx1 * w_words + w_off];
            #pragma unroll
            for (uint j = 0u; j < 4u; ++j) {
                simdgroup_matrix<bfloat, 8, 8> bm;
                bm.thread_elements()[0] = va[j];
                bm.thread_elements()[1] = vb[j];
                {
                    simdgroup_matrix<bfloat, 8, 8> am;
                    uint pair = ((w0 >> (4u * j)) & 0x000F000Fu) | 0x43004300u;
                    am.thread_elements()[0] = as_type<bfloat>(ushort(pair));
                    am.thread_elements()[1] = as_type<bfloat>(ushort(pair >> 16u));
                    simdgroup_multiply_accumulate(acc0, am, bm, acc0);
                }
                {
                    simdgroup_matrix<bfloat, 8, 8> am;
                    uint pair = ((w1 >> (4u * j)) & 0x000F000Fu) | 0x43004300u;
                    am.thread_elements()[0] = as_type<bfloat>(ushort(pair));
                    am.thread_elements()[1] = as_type<bfloat>(ushort(pair >> 16u));
                    simdgroup_multiply_accumulate(acc1, am, bm, acc1);
                }
            }
        }
        xsum += float2(simd_shuffle_xor(xsum.x, 2), simd_shuffle_xor(xsum.y, 2));
        xsum += float2(simd_shuffle_xor(xsum.x, 4), simd_shuffle_xor(xsum.y, 4));
        xsum += float2(simd_shuffle_xor(xsum.x, 16), simd_shuffle_xor(xsum.y, 16));
        float s0 = float(S[(ulong)n_idx0 * groups + g]), b0 = float(B[(ulong)n_idx0 * groups + g]);
        float s1 = float(S[(ulong)n_idx1 * groups + g]), b1 = float(B[(ulong)n_idx1 * groups + g]);
        out0 += fma(float2(s0), float2(acc0.thread_elements()[0], acc0.thread_elements()[1]), float2(b0 - 128.0f * s0) * xsum);
        out1 += fma(float2(s1), float2(acc1.thread_elements()[0], acc1.thread_elements()[1]), float2(b1 - 128.0f * s1) * xsum);
    }

    threadgroup float2 part[2u * 4u * 32u];
    part[sg * 32u + lane] = out0;
    part[(4u + sg) * 32u + lane] = out1;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (sg == 0u) {
        uint n0_out = nbase + fm;
        uint n1_out = nbase + 8u + fm;
        if (n0_out < N) {
            float2 v0 = part[lane] + part[32u + lane] + part[64u + lane] + part[96u + lane];
            if (r0_ok) Y[(ulong)(m_base + fn) * N + n0_out] = bfloat(v0.x);
            if (r1_ok) Y[(ulong)(m_base + fn + 1u) * N + n0_out] = bfloat(v0.y);
        }
        if (n1_out < N) {
            float2 v1 = part[128u + lane] + part[160u + lane] + part[192u + lane] + part[224u + lane];
            if (r0_ok) Y[(ulong)(m_base + fn) * N + n1_out] = bfloat(v1.x);
            if (r1_ok) Y[(ulong)(m_base + fn + 1u) * N + n1_out] = bfloat(v1.y);
        }
    }
}

// Fused BF16 pair GEMM (`gdp.decay_proj [24, 3072]` + `gdp.beta_proj [72, 3072]` in ONE dispatch!)
kernel void gemm_bf16_pair(
    device const bfloat* X  [[buffer(0)]],
    device const bfloat* W0 [[buffer(1)]], device bfloat* Y0 [[buffer(2)]],
    device const bfloat* W1 [[buffer(3)]], device bfloat* Y1 [[buffer(4)]],
    constant DualXGemmParams& p [[buffer(5)]],
    uint2 tg_id [[threadgroup_position_in_grid]],
    uint  sg_id [[simdgroup_index_in_threadgroup]],
    uint  lane  [[thread_index_in_simdgroup]])
{
    bool is0 = tg_id.x < p.g0;
    device const bfloat* W = is0 ? W0 : W1;
    device       bfloat* Y = is0 ? Y0 : Y1;
    uint N   = is0 ? p.N0 : p.N1;
    uint ltg = is0 ? tg_id.x : (tg_id.x - p.g0);
    uint row0 = ltg * 4u + sg_id;
    if (row0 >= N) return;

    uint m_base = tg_id.y * 8u;
    uint m_cnt = min(8u, p.M - m_base);
    uint K = p.K;
    device const bfloat* w_row = W + (ulong)row0 * K;

    if (m_cnt == 1u) {
        device const bfloat* x_row = X + (ulong)m_base * K;
        float acc = 0.0f;
        for (uint col = lane * 8u; col < K; col += 256u) {
            float4 w0 = float4(*reinterpret_cast<device const bfloat4*>(w_row + col));
            float4 w1 = float4(*reinterpret_cast<device const bfloat4*>(w_row + col + 4u));
            float4 x0 = float4(*reinterpret_cast<device const bfloat4*>(x_row + col));
            float4 x1 = float4(*reinterpret_cast<device const bfloat4*>(x_row + col + 4u));
            acc += dot(w0, x0) + dot(w1, x1);
        }
        float res = simd_sum(acc);
        if (lane == 0u) Y[(ulong)m_base * N + row0] = bfloat(res);
        return;
    }

    float acc[8] = {0, 0, 0, 0, 0, 0, 0, 0};
    for (uint k_base = 0u; k_base < K; k_base += 128u) {
        uint col = k_base + lane * 4u;
        if (col < K) {
            float4 wv = float4(*reinterpret_cast<device const bfloat4*>(w_row + col));
            #pragma unroll
            for (uint mi = 0u; mi < 8u; ++mi) {
                if (mi < m_cnt) {
                    float4 xv = float4(*reinterpret_cast<device const bfloat4*>(X + (ulong)(m_base + mi) * K + col));
                    acc[mi] += dot(wv, xv);
                }
            }
        }
    }
    #pragma unroll
    for (uint mi = 0u; mi < 8u; ++mi) {
        if (mi < m_cnt) {
            float res = simd_sum(acc[mi]);
            if (lane == 0u) Y[(ulong)(m_base + mi) * N + row0] = bfloat(res);
        }
    }
}

// Prefill-tuned 16-row x 16-col `simdgroup_matrix<bfloat, 8, 8>` Affine Q4 (g64) GEMM (`RT=2, CT=2`).
// Reuses every unpacked weight nibble across 16 input rows (HALVES dense trunk HBM traffic during prefill!)
// while keeping the exact same 4 `simdgroup_matrix` accumulators (zero register spill!).
// Grid: Threadgroups(((N + 15) / 16, (M + 15) / 16, 1), tg=(32, 4, 1))
kernel void gemm_affine_q4_g64_sg16(
    device const bfloat* X [[buffer(0)]], // [M, K]
    device const uint*   W [[buffer(1)]], // [N, K / 8]
    device const bfloat* S [[buffer(2)]], // [N, K / 64]
    device const bfloat* B [[buffer(3)]], // [N, K / 64]
    device       bfloat* Y [[buffer(4)]], // [M, N] (or float* if out_fp32)
    constant GemmParams& p [[buffer(5)]],
    uint2 tg_id [[threadgroup_position_in_grid]],
    uint  sg    [[simdgroup_index_in_threadgroup]],
    uint  lane  [[thread_index_in_simdgroup]])
{
    constexpr uint NSG = 4u;
    constexpr uint CT  = 2u; // 16 output cols per TG
    constexpr uint RT  = 2u; // 16 input rows per TG

    uint qid = lane >> 2u;
    uint fm  = (qid & 4u) | ((lane >> 1u) & 3u);
    uint fn  = ((qid & 2u) << 1u) | ((lane & 1u) << 1u);

    uint K = p.K;
    uint N = p.N;
    uint M = p.M;
    uint groups = K >> 6u;
    uint w_words = K >> 3u;

    uint nbase  = tg_id.x * 16u;
    uint m_base = tg_id.y * 16u;
    uint kx = (fm >> 1u) * 8u + (fm & 1u) * 4u;

    device const bfloat* x0_base[RT];
    device const bfloat* x1_base[RT];
    bool r0_ok[RT], r1_ok[RT];
    #pragma unroll
    for (uint r = 0u; r < RT; ++r) {
        uint rm = m_base + r * 8u;
        x0_base[r] = X + (ulong)min(rm + fn, M - 1u) * K + kx;
        x1_base[r] = X + (ulong)min(rm + fn + 1u, M - 1u) * K + kx;
        r0_ok[r] = (rm + fn) < M;
        r1_ok[r] = (rm + fn + 1u) < M;
    }

    uint n_idx[CT];
    #pragma unroll
    for (uint c = 0u; c < CT; ++c) {
        n_idx[c] = min(nbase + c * 8u + fm, N - 1u);
    }

    float2 out[RT][CT];
    #pragma unroll
    for (uint r = 0u; r < RT; ++r)
        #pragma unroll
        for (uint c = 0u; c < CT; ++c)
            out[r][c] = float2(0.0f);

    for (uint g = sg; g < groups; g += NSG) {
        simdgroup_matrix<float, 8, 8> acc[RT][CT];
        float2 xsum[RT];
        #pragma unroll
        for (uint r = 0u; r < RT; ++r) {
            xsum[r] = float2(0.0f);
            #pragma unroll
            for (uint c = 0u; c < CT; ++c)
                acc[r][c] = simdgroup_matrix<float, 8, 8>(0.0f);
        }

        #pragma unroll
        for (uint qd = 0u; qd < 2u; ++qd) {
            uint kq = g * 64u + qd * 32u;
            bfloat4 va[RT], vb[RT];
            #pragma unroll
            for (uint r = 0u; r < RT; ++r) {
                va[r] = *reinterpret_cast<device const bfloat4*>(x0_base[r] + kq);
                vb[r] = *reinterpret_cast<device const bfloat4*>(x1_base[r] + kq);
                xsum[r] += float2(
                    (float(va[r][0]) + float(va[r][1])) + (float(va[r][2]) + float(va[r][3])),
                    (float(vb[r][0]) + float(vb[r][1])) + (float(vb[r][2]) + float(vb[r][3]))
                );
            }

            uint w_off = g * 8u + qd * 4u + (fn >> 1u);
            #pragma unroll
            for (uint c = 0u; c < CT; ++c) {
                uint w = W[(ulong)n_idx[c] * w_words + w_off];
                #pragma unroll
                for (uint j = 0u; j < 4u; ++j) {
                    simdgroup_matrix<bfloat, 8, 8> a;
                    uint pair = ((w >> (4u * j)) & 0x000F000Fu) | 0x43004300u;
                    a.thread_elements()[0] = as_type<bfloat>(ushort(pair));
                    a.thread_elements()[1] = as_type<bfloat>(ushort(pair >> 16u));
                    #pragma unroll
                    for (uint r = 0u; r < RT; ++r) {
                        simdgroup_matrix<bfloat, 8, 8> b;
                        b.thread_elements()[0] = va[r][j];
                        b.thread_elements()[1] = vb[r][j];
                        simdgroup_multiply_accumulate(acc[r][c], a, b, acc[r][c]);
                    }
                }
            }
        }

        #pragma unroll
        for (uint r = 0u; r < RT; ++r) {
            xsum[r] += float2(simd_shuffle_xor(xsum[r].x, 2), simd_shuffle_xor(xsum[r].y, 2));
            xsum[r] += float2(simd_shuffle_xor(xsum[r].x, 4), simd_shuffle_xor(xsum[r].y, 4));
            xsum[r] += float2(simd_shuffle_xor(xsum[r].x, 16), simd_shuffle_xor(xsum[r].y, 16));
        }

        #pragma unroll
        for (uint c = 0u; c < CT; ++c) {
            ulong sg_off = (ulong)n_idx[c] * groups + g;
            float s = float(S[sg_off]);
            float bias = float(B[sg_off]);
            float b_adj = bias - 128.0f * s;
            #pragma unroll
            for (uint r = 0u; r < RT; ++r) {
                float2 a2 = float2(acc[r][c].thread_elements()[0], acc[r][c].thread_elements()[1]);
                out[r][c] += fma(float2(s), a2, float2(b_adj) * xsum[r]);
            }
        }
    }

    threadgroup float2 part[RT * CT * NSG * 32u];
    #pragma unroll
    for (uint r = 0u; r < RT; ++r)
        #pragma unroll
        for (uint c = 0u; c < CT; ++c)
            part[(((r * CT + c) * NSG) + sg) * 32u + lane] = out[r][c];
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (sg == 0u) {
        device float* Y_f32 = reinterpret_cast<device float*>(Y);
        #pragma unroll
        for (uint r = 0u; r < RT; ++r) {
            uint rm = m_base + r * 8u;
            #pragma unroll
            for (uint c = 0u; c < CT; ++c) {
                uint n = nbase + c * 8u + fm;
                if (n < N) {
                    uint pbase = ((r * CT + c) * NSG) * 32u + lane;
                    float2 v = part[pbase] + part[pbase + 32u] + part[pbase + 64u] + part[pbase + 96u];
                    if (p.out_fp32 != 0u) {
                        if (r0_ok[r]) Y_f32[(ulong)(rm + fn) * N + n] = v.x;
                        if (r1_ok[r]) Y_f32[(ulong)(rm + fn + 1u) * N + n] = v.y;
                    } else {
                        if (r0_ok[r]) Y[(ulong)(rm + fn) * N + n] = bfloat(v.x);
                        if (r1_ok[r]) Y[(ulong)(rm + fn + 1u) * N + n] = bfloat(v.y);
                    }
                }
            }
        }
    }
}

// Extract 4 consecutive 6-bit codes starting at element offset `elem_in_16` (0, 4, 8, or 12)
// inside a 3-u32-word (96-bit) packed 16-element tile.
static inline float4 unpack_q6_4(uint w0, uint w1, uint w2, uint elem_in_16) {
    float v[4];
    for (uint i = 0u; i < 4u; ++i) {
        uint bp = (elem_in_16 + i) * 6u;
        uint wi = bp >> 5u;
        uint bo = bp & 31u;
        uint cur = (wi == 0u) ? w0 : ((wi == 1u) ? w1 : w2);
        uint nxt = (wi == 0u) ? w1 : w2;
        uint q = (bo <= 26u) ? ((cur >> bo) & 0x3Fu) : (((cur >> bo) | (nxt << (32u - bo))) & 0x3Fu);
        v[i] = float(q);
    }
    return float4(v[0], v[1], v[2], v[3]);
}

// Grid: Threadgroups(((N + 7) / 8, (M + 7) / 8, 1), tg=(32, 4, 1))
kernel void gemm_affine_q6_g64(
    device const bfloat* X [[buffer(0)]],
    device const uint*   W [[buffer(1)]], // [N, (K / 16) * 3]
    device const bfloat* S [[buffer(2)]], // [N, K / 64]
    device const bfloat* B [[buffer(3)]], // [N, K / 64]
    device       bfloat* Y [[buffer(4)]],
    constant GemmParams& p [[buffer(5)]],
    uint2 tg_id [[threadgroup_position_in_grid]],
    uint  sg_id [[simdgroup_index_in_threadgroup]],
    uint  lane  [[thread_index_in_simdgroup]])
{
    uint row0 = tg_id.x * 8u + sg_id * 2u;
    if (row0 >= p.N) return;
    bool has_r1 = (row0 + 1u) < p.N;

    uint m_base = tg_id.y * 8u;
    uint m_cnt = min(8u, p.M - m_base);
    uint K = p.K;
    uint packed_cols = (K >> 4u) * 3u;
    uint groups = K >> 6u;

    device const uint*   w0_row = W + (ulong)row0 * packed_cols;
    device const bfloat* s0_row = S + (ulong)row0 * groups;
    device const bfloat* b0_row = B + (ulong)row0 * groups;

    device const uint*   w1_row = has_r1 ? (w0_row + packed_cols) : w0_row;
    device const bfloat* s1_row = has_r1 ? (s0_row + groups) : s0_row;
    device const bfloat* b1_row = has_r1 ? (b0_row + groups) : b0_row;

    float acc0[8] = {0, 0, 0, 0, 0, 0, 0, 0};
    float acc1[8] = {0, 0, 0, 0, 0, 0, 0, 0};

    // Each lane handles 4 consecutive K elements -> 128 K elements per simdgroup iteration!
    for (uint k_base = 0u; k_base < K; k_base += 128u) {
        uint col = k_base + lane * 4u;
        if (col < K) {
            uint g = col >> 6u;
            uint tile16 = col >> 4u;
            uint elem_in_16 = col & 15u;
            uint w_off = tile16 * 3u;

            float4 q0 = unpack_q6_4(w0_row[w_off], w0_row[w_off + 1u], w0_row[w_off + 2u], elem_in_16);
            float4 q1 = has_r1
                ? unpack_q6_4(w1_row[w_off], w1_row[w_off + 1u], w1_row[w_off + 2u], elem_in_16)
                : float4(0.0f);

            float s0 = float(s0_row[g]), bias0 = float(b0_row[g]);
            float s1 = has_r1 ? float(s1_row[g]) : 0.0f;
            float bias1 = has_r1 ? float(b1_row[g]) : 0.0f;

            for (uint mi = 0u; mi < m_cnt; ++mi) {
                device const bfloat* xp = X + (ulong)(m_base + mi) * K + col;
                float4 x0 = float4(*reinterpret_cast<device const bfloat4*>(xp));
                float xsum = (x0.x + x0.y) + (x0.z + x0.w);
                acc0[mi] += fma(s0, dot(q0, x0), bias0 * xsum);
                if (has_r1) {
                    acc1[mi] += fma(s1, dot(q1, x0), bias1 * xsum);
                }
            }
        }
    }

    device float* Y_f32 = reinterpret_cast<device float*>(Y);
    for (uint mi = 0u; mi < m_cnt; ++mi) {
        float r0 = simd_sum(acc0[mi]);
        float r1 = has_r1 ? simd_sum(acc1[mi]) : 0.0f;
        if (lane == 0u) {
            ulong y_off = (ulong)(m_base + mi) * p.N + row0;
            if (p.out_fp32 != 0u) {
                Y_f32[y_off] = r0;
                if (has_r1) Y_f32[y_off + 1u] = r1;
            } else {
                Y[y_off] = bfloat(r0);
                if (has_r1) Y[y_off + 1u] = bfloat(r1);
            }
        }
    }
}

// Grid: Threadgroups(((N + 7) / 8, (M + 7) / 8, 1), tg=(32, 4, 1))
// Threadgroup-staged X tile (4 KB SRAM) + uint2 Q8 vectorized loads (256 K elems/iter)!
kernel void gemm_affine_q8_g64(
    device const bfloat* X [[buffer(0)]],
    device const uchar*  W [[buffer(1)]], // [N, K] (same bytes as U32 [N, K/4] on LE)
    device const bfloat* S [[buffer(2)]], // [N, K / 64]
    device const bfloat* B [[buffer(3)]], // [N, K / 64]
    device       bfloat* Y [[buffer(4)]],
    constant GemmParams& p [[buffer(5)]],
    uint2 tg_id [[threadgroup_position_in_grid]],
    uint  sg_id [[simdgroup_index_in_threadgroup]],
    uint  lane  [[thread_index_in_simdgroup]])
{
    uint row0 = tg_id.x * 8u + sg_id * 2u;
    bool has_r0 = row0 < p.N;
    bool has_r1 = (row0 + 1u) < p.N;

    uint m_base = tg_id.y * 8u;
    uint m_cnt = min(8u, p.M - m_base);
    uint K = p.K;
    uint groups = K >> 6u;
    uint tid = sg_id * 32u + lane;

    device const uchar*  w0_row = has_r0 ? (W + (ulong)row0 * K) : W;
    device const bfloat* s0_row = has_r0 ? (S + (ulong)row0 * groups) : S;
    device const bfloat* b0_row = has_r0 ? (B + (ulong)row0 * groups) : B;

    device const uchar*  w1_row = has_r1 ? (w0_row + K) : w0_row;
    device const bfloat* s1_row = has_r1 ? (s0_row + groups) : s0_row;
    device const bfloat* b1_row = has_r1 ? (b0_row + groups) : b0_row;

    threadgroup bfloat x_tile[8][256]; // 4 KB SRAM

    float acc0[8] = {0, 0, 0, 0, 0, 0, 0, 0};
    float acc1[8] = {0, 0, 0, 0, 0, 0, 0, 0};

    for (uint k_base = 0u; k_base < K; k_base += 256u) {
        uint load_off = tid * 2u;
        uint g_col = k_base + load_off;
        for (uint mi = 0u; mi < m_cnt; ++mi) {
            if (g_col + 1u < K) {
                device const bfloat* xp = X + (ulong)(m_base + mi) * K + g_col;
                x_tile[mi][load_off]      = xp[0];
                x_tile[mi][load_off + 1u] = xp[1];
            } else {
                x_tile[mi][load_off]      = bfloat(0.0f);
                x_tile[mi][load_off + 1u] = bfloat(0.0f);
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        uint col = k_base + lane * 8u;
        if (has_r0 && col < K) {
            uint g = col >> 6u;
            uint2 raw0 = *reinterpret_cast<device const uint2*>(w0_row + col);
            uint2 raw1 = has_r1 ? *reinterpret_cast<device const uint2*>(w1_row + col) : uint2(0u);

            float4 q0_lo = float4(as_type<uchar4>(raw0.x));
            float4 q0_hi = float4(as_type<uchar4>(raw0.y));
            float4 q1_lo = float4(as_type<uchar4>(raw1.x));
            float4 q1_hi = float4(as_type<uchar4>(raw1.y));

            float s0 = float(s0_row[g]), bias0 = float(b0_row[g]);
            float s1 = has_r1 ? float(s1_row[g]) : 0.0f;
            float bias1 = has_r1 ? float(b1_row[g]) : 0.0f;

            uint t_off = lane * 8u;
            #pragma unroll
            for (uint mi = 0u; mi < 8u; ++mi) {
                if (mi < m_cnt) {
                    threadgroup const bfloat* xp = &x_tile[mi][t_off];
                    float4 x0 = float4(*reinterpret_cast<threadgroup const bfloat4*>(xp));
                    float4 x1 = float4(*reinterpret_cast<threadgroup const bfloat4*>(xp + 4u));
                    float4 xs = x0 + x1;
                    float xsum = (xs.x + xs.y) + (xs.z + xs.w);
                    acc0[mi] += fma(s0, dot(q0_lo, x0) + dot(q0_hi, x1), bias0 * xsum);
                    if (has_r1) {
                        acc1[mi] += fma(s1, dot(q1_lo, x0) + dot(q1_hi, x1), bias1 * xsum);
                    }
                }
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    if (!has_r0) return;
    device float* Y_f32 = reinterpret_cast<device float*>(Y);
    #pragma unroll
    for (uint mi = 0u; mi < 8u; ++mi) {
        if (mi < m_cnt) {
            float r0 = simd_sum(acc0[mi]);
            float r1 = has_r1 ? simd_sum(acc1[mi]) : 0.0f;
            if (lane == 0u) {
                ulong y_off = (ulong)(m_base + mi) * p.N + row0;
                if (p.out_fp32 != 0u) {
                    Y_f32[y_off] = r0;
                    if (has_r1) Y_f32[y_off + 1u] = r1;
                } else {
                    Y[y_off] = bfloat(r0);
                    if (has_r1) Y[y_off + 1u] = bfloat(r1);
                }
            }
        }
    }
}

// Unquantized BF16 GEMM (used for routers, decay_proj, beta_proj, indexer weights_proj)
kernel void gemm_bf16(
    device const bfloat* X [[buffer(0)]], // [M, K]
    device const bfloat* W [[buffer(1)]], // [N, K]
    device       bfloat* Y [[buffer(2)]], // [M, N] (or float* if out_fp32 == 1)
    constant GemmParams& p [[buffer(3)]],
    uint2 tg_id [[threadgroup_position_in_grid]],
    uint  sg_id [[simdgroup_index_in_threadgroup]],
    uint  lane  [[thread_index_in_simdgroup]])
{
    uint row0 = tg_id.x * 4u + sg_id;
    if (row0 >= p.N) return;

    uint m_base = tg_id.y * 8u;
    uint m_cnt = min(8u, p.M - m_base);
    uint K = p.K;
    device const bfloat* w_row = W + (ulong)row0 * K;
    device float* Y_f32 = reinterpret_cast<device float*>(Y);

    if (m_cnt == 1u) {
        device const bfloat* x_row = X + (ulong)m_base * K;
        float acc = 0.0f;
        for (uint col = lane * 8u; col < K; col += 256u) {
            float4 w0 = float4(*reinterpret_cast<device const bfloat4*>(w_row + col));
            float4 w1 = float4(*reinterpret_cast<device const bfloat4*>(w_row + col + 4u));
            float4 x0 = float4(*reinterpret_cast<device const bfloat4*>(x_row + col));
            float4 x1 = float4(*reinterpret_cast<device const bfloat4*>(x_row + col + 4u));
            acc += dot(w0, x0) + dot(w1, x1);
        }
        float res = simd_sum(acc);
        if (lane == 0u) {
            ulong y_off = (ulong)m_base * p.N + row0;
            if (p.out_fp32 != 0u) Y_f32[y_off] = res; else Y[y_off] = bfloat(res);
        }
        return;
    }

    float acc[8] = {0, 0, 0, 0, 0, 0, 0, 0};
    for (uint k_base = 0u; k_base < K; k_base += 128u) {
        uint col = k_base + lane * 4u;
        if (col < K) {
            float4 wv = float4(*reinterpret_cast<device const bfloat4*>(w_row + col));
            #pragma unroll
            for (uint mi = 0u; mi < 8u; ++mi) {
                if (mi < m_cnt) {
                    float4 xv = float4(*reinterpret_cast<device const bfloat4*>(X + (ulong)(m_base + mi) * K + col));
                    acc[mi] += dot(wv, xv);
                }
            }
        }
    }

    #pragma unroll
    for (uint mi = 0u; mi < 8u; ++mi) {
        if (mi < m_cnt) {
            float res = simd_sum(acc[mi]);
            if (lane == 0u) {
                ulong y_off = (ulong)(m_base + mi) * p.N + row0;
                if (p.out_fp32 != 0u) {
                    Y_f32[y_off] = res;
                } else {
                    Y[y_off] = bfloat(res);
                }
            }
        }
    }
}

// Apple9 hardware `simdgroup_matrix<bfloat, 8, 8>` BF16 GEMM (`CT=2` = 16 cols x 8 rows, 4-way split-K).
// Accelerates all 28 MoE router gates `[512, 3072]` & BF16 MTP layers for `M >= 4` (verify + prefill)!
// Grid: Threadgroups(((N + 15) / 16, (M + 7) / 8, 1), tg=(32, 4, 1))
kernel void gemm_bf16_sg8(
    device const bfloat* X [[buffer(0)]], // [M, K]
    device const bfloat* W [[buffer(1)]], // [N, K]
    device       bfloat* Y [[buffer(2)]], // [M, N] (or float* if out_fp32 == 1)
    constant GemmParams& p [[buffer(3)]],
    uint2 tg_id [[threadgroup_position_in_grid]],
    uint  sg    [[simdgroup_index_in_threadgroup]],
    uint  lane  [[thread_index_in_simdgroup]])
{
    uint qid = lane >> 2u;
    uint fm  = (qid & 4u) | ((lane >> 1u) & 3u);
    uint fn  = ((qid & 2u) << 1u) | ((lane & 1u) << 1u);

    uint K = p.K;
    uint N = p.N;
    uint M = p.M;
    uint num_blocks = K >> 5u;

    uint nbase  = tg_id.x * 16u;
    uint m_base = tg_id.y * 8u;
    uint row0   = min(m_base + fn, M - 1u);
    uint row1   = min(m_base + fn + 1u, M - 1u);
    bool r0_ok  = (m_base + fn) < M;
    bool r1_ok  = (m_base + fn + 1u) < M;

    uint kx = (fm >> 1u) * 8u + (fm & 1u) * 4u;
    device const bfloat* x0_base = X + (ulong)row0 * K + kx;
    device const bfloat* x1_base = X + (ulong)row1 * K + kx;

    uint n_idx0 = min(nbase + fm, N - 1u);
    uint n_idx1 = min(nbase + 8u + fm, N - 1u);
    device const bfloat* w0_base = W + (ulong)n_idx0 * K + (fn >> 1u) * 8u;
    device const bfloat* w1_base = W + (ulong)n_idx1 * K + (fn >> 1u) * 8u;

    simdgroup_matrix<float, 8, 8> acc0(0.0f);
    simdgroup_matrix<float, 8, 8> acc1(0.0f);

    for (uint blk = sg; blk < num_blocks; blk += 4u) {
        uint kq = blk * 32u;
        bfloat4 va = *reinterpret_cast<device const bfloat4*>(x0_base + kq);
        bfloat4 vb = *reinterpret_cast<device const bfloat4*>(x1_base + kq);
        bfloat4 w0_lo = *reinterpret_cast<device const bfloat4*>(w0_base + kq);
        bfloat4 w0_hi = *reinterpret_cast<device const bfloat4*>(w0_base + kq + 4u);
        bfloat4 w1_lo = *reinterpret_cast<device const bfloat4*>(w1_base + kq);
        bfloat4 w1_hi = *reinterpret_cast<device const bfloat4*>(w1_base + kq + 4u);

        #pragma unroll
        for (uint j = 0u; j < 4u; ++j) {
            simdgroup_matrix<bfloat, 8, 8> bm;
            bm.thread_elements()[0] = va[j];
            bm.thread_elements()[1] = vb[j];
            {
                simdgroup_matrix<bfloat, 8, 8> am;
                am.thread_elements()[0] = w0_lo[j];
                am.thread_elements()[1] = w0_hi[j];
                simdgroup_multiply_accumulate(acc0, am, bm, acc0);
            }
            {
                simdgroup_matrix<bfloat, 8, 8> am;
                am.thread_elements()[0] = w1_lo[j];
                am.thread_elements()[1] = w1_hi[j];
                simdgroup_multiply_accumulate(acc1, am, bm, acc1);
            }
        }
    }

    threadgroup float2 part[2u * 4u * 32u];
    part[sg * 32u + lane] = float2(acc0.thread_elements()[0], acc0.thread_elements()[1]);
    part[(4u + sg) * 32u + lane] = float2(acc1.thread_elements()[0], acc1.thread_elements()[1]);
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (sg == 0u) {
        device float* Y_f32 = reinterpret_cast<device float*>(Y);
        uint n0_out = nbase + fm;
        uint n1_out = nbase + 8u + fm;
        if (n0_out < N) {
            float2 v0 = part[lane] + part[32u + lane] + part[64u + lane] + part[96u + lane];
            if (p.out_fp32 != 0u) {
                if (r0_ok) Y_f32[(ulong)(m_base + fn) * N + n0_out] = v0.x;
                if (r1_ok) Y_f32[(ulong)(m_base + fn + 1u) * N + n0_out] = v0.y;
            } else {
                if (r0_ok) Y[(ulong)(m_base + fn) * N + n0_out] = bfloat(v0.x);
                if (r1_ok) Y[(ulong)(m_base + fn + 1u) * N + n0_out] = bfloat(v0.y);
            }
        }
        if (n1_out < N) {
            float2 v1 = part[128u + lane] + part[160u + lane] + part[192u + lane] + part[224u + lane];
            if (p.out_fp32 != 0u) {
                if (r0_ok) Y_f32[(ulong)(m_base + fn) * N + n1_out] = v1.x;
                if (r1_ok) Y_f32[(ulong)(m_base + fn + 1u) * N + n1_out] = v1.y;
            } else {
                if (r0_ok) Y[(ulong)(m_base + fn) * N + n1_out] = bfloat(v1.x);
                if (r1_ok) Y[(ulong)(m_base + fn + 1u) * N + n1_out] = bfloat(v1.y);
            }
        }
    }
}

// ----------------------------------------------------------------------------
// 5. GDP (Gated DeltaNet, 3 Householder Updates) Kernels
// ----------------------------------------------------------------------------

struct GdpConvParams {
    uint B;           // active lanes / batch size
    uint T;           // tokens per lane in this step (1 for decode, 1+K for MTP verify, chunk for prefill)
    uint d_q;         // 3072
    uint d_k;         // 9216
    uint d_v;         // 4608
    uint k_size;      // 4
    uint save_snaps;  // 1 during MTP verify
};

// Depthwise causal Conv1d + SiLU fusing (q_in, k_in, v_in) -> out_mixed [B, T, conv_dim]
// with per-slot conv_state and optional MTP rollback snapshots.
// Grid: Threads((conv_dim, B, 1), tg=(256, 1, 1))
kernel void gdp_conv1d_silu(
    device const bfloat* q_in       [[buffer(0)]], // [B * T, d_q]
    device const bfloat* k_in       [[buffer(1)]], // [B * T, d_k]
    device const bfloat* v_in       [[buffer(2)]], // [B * T, d_v]
    device const bfloat* conv_w     [[buffer(3)]], // [conv_dim, k_size]
    device       bfloat* conv_state [[buffer(4)]], // [max_slots, k_size - 1, conv_dim]
    device const uint*   slot_ids   [[buffer(5)]], // [B]
    device       bfloat* out_mixed  [[buffer(6)]], // [B, T, conv_dim]
    device       bfloat* conv_snaps [[buffer(7)]], // [T, B, k_size - 1, conv_dim] (when save_snaps==1)
    constant GdpConvParams& p       [[buffer(8)]],
    uint2 gid [[thread_position_in_grid]])
{
    uint conv_dim = p.d_q + p.d_k + p.d_v;
    uint c = gid.x;
    uint b = gid.y;
    if (b >= p.B || c >= conv_dim) return;

    uint slot = slot_ids[b];
    uint k_prev = p.k_size - 1u; // 3
    device bfloat* st_slot = conv_state + (ulong)slot * k_prev * conv_dim;

    float w0 = float(conv_w[(ulong)c * p.k_size + 0u]);
    float w1 = float(conv_w[(ulong)c * p.k_size + 1u]);
    float w2 = float(conv_w[(ulong)c * p.k_size + 2u]);
    float w3 = float(conv_w[(ulong)c * p.k_size + 3u]);

    float h0 = float(st_slot[0ul * conv_dim + c]);
    float h1 = float(st_slot[1ul * conv_dim + c]);
    float h2 = float(st_slot[2ul * conv_dim + c]);

    for (uint t = 0u; t < p.T; ++t) {
        ulong m = (ulong)b * p.T + t;
        float x;
        if (c < p.d_q) {
            x = float(q_in[m * p.d_q + c]);
        } else if (c < p.d_q + p.d_k) {
            x = float(k_in[m * p.d_k + (c - p.d_q)]);
        } else {
            x = float(v_in[m * p.d_v + (c - p.d_q - p.d_k)]);
        }
        float acc = fma(h0, w0, fma(h1, w1, fma(h2, w2, x * w3)));
        out_mixed[m * conv_dim + c] = bfloat(silu_f32(acc));

        h0 = h1;
        h1 = h2;
        h2 = x;

        if (p.save_snaps == 1u) {
            ulong snap_base = (((ulong)t * p.B + b) * k_prev) * conv_dim + c;
            conv_snaps[snap_base + 0ul * conv_dim] = bfloat(h0);
            conv_snaps[snap_base + 1ul * conv_dim] = bfloat(h1);
            conv_snaps[snap_base + 2ul * conv_dim] = bfloat(h2);
        } else if (p.save_snaps == 2u) {
            // ReplaySSM mode: buffer(7) holds compact `replay_conv_raw [B * T, conv_dim]`!
            conv_snaps[m * conv_dim + c] = bfloat(x);
        }
    }

    if (p.save_snaps != 2u) {
        st_slot[0ul * conv_dim + c] = bfloat(h0);
        st_slot[1ul * conv_dim + c] = bfloat(h1);
        st_slot[2ul * conv_dim + c] = bfloat(h2);
    }
}

struct GdpConvTreeParams {
    uint slot;
    uint num_nodes; // 1..=8
    uint d_q;
    uint d_k;
    uint d_v;
    uint k_size;    // 4
};

// Tree-aware GDP Conv1d + SiLU walking nodes 0..num_nodes in topological order.
// Reads parent < 0 ? conv_state[slot] : conv_snaps[parent]; writes conv_snaps[node].
// Does NOT overwrite conv_state[slot] until the winning leaf is committed!
// Grid: Threads((conv_dim, 1, 1), tg=(256, 1, 1))
kernel void gdp_conv1d_tree(
    device const bfloat* q_in       [[buffer(0)]], // [num_nodes, d_q]
    device const bfloat* k_in       [[buffer(1)]], // [num_nodes, d_k]
    device const bfloat* v_in       [[buffer(2)]], // [num_nodes, d_v]
    device const bfloat* conv_w     [[buffer(3)]], // [conv_dim, k_size]
    device const bfloat* conv_state [[buffer(4)]], // [max_slots, k_size - 1, conv_dim]
    device const int*    parent_idx [[buffer(5)]], // [num_nodes]
    device       bfloat* out_mixed  [[buffer(6)]], // [num_nodes, conv_dim]
    device       bfloat* conv_snaps [[buffer(7)]], // [MAX_VERIFY_T, k_size - 1, conv_dim]
    constant GdpConvTreeParams& p   [[buffer(8)]],
    uint c [[thread_position_in_grid]])
{
    uint conv_dim = p.d_q + p.d_k + p.d_v;
    if (c >= conv_dim) return;

    uint k_prev = p.k_size - 1u; // 3
    device const bfloat* st_slot = conv_state + (ulong)p.slot * k_prev * conv_dim;

    float w0 = float(conv_w[(ulong)c * p.k_size + 0u]);
    float w1 = float(conv_w[(ulong)c * p.k_size + 1u]);
    float w2 = float(conv_w[(ulong)c * p.k_size + 2u]);
    float w3 = float(conv_w[(ulong)c * p.k_size + 3u]);

    float init_h0 = float(st_slot[0ul * conv_dim + c]);
    float init_h1 = float(st_slot[1ul * conv_dim + c]);
    float init_h2 = float(st_slot[2ul * conv_dim + c]);

    float sh0[16], sh1[16], sh2[16];
    for (uint node = 0u; node < p.num_nodes; ++node) {
        int par = parent_idx[node];
        float h0 = (par < 0) ? init_h0 : sh0[par];
        float h1 = (par < 0) ? init_h1 : sh1[par];
        float h2 = (par < 0) ? init_h2 : sh2[par];

        float x;
        if (c < p.d_q) {
            x = float(q_in[(ulong)node * p.d_q + c]);
        } else if (c < p.d_q + p.d_k) {
            x = float(k_in[(ulong)node * p.d_k + (c - p.d_q)]);
        } else {
            x = float(v_in[(ulong)node * p.d_v + (c - p.d_q - p.d_k)]);
        }

        float acc = fma(h0, w0, fma(h1, w1, fma(h2, w2, x * w3)));
        out_mixed[(ulong)node * conv_dim + c] = bfloat(silu_f32(acc));

        sh0[node] = h1;
        sh1[node] = h2;
        sh2[node] = x;

        ulong snap_base = (ulong)node * k_prev * conv_dim + c;
        conv_snaps[snap_base + 0ul * conv_dim] = bfloat(h1);
        conv_snaps[snap_base + 1ul * conv_dim] = bfloat(h2);
        conv_snaps[snap_base + 2ul * conv_dim] = bfloat(x);
    }
}

struct GdpPrepParams {
    uint  M;               // B * T
    uint  num_heads;       // 24
    uint  dk;              // 128
    uint  dv;              // 64
    uint  num_householder; // 3
    uint  has_lower_bound;
    float decay_min_exp;   // exp(lower_bound) if has_lower_bound
    float eps;             // 1e-6
};

// Normalize Q (with 1/sqrt(Dk) scale) & K (L2 unit norm) in-place inside `mixed` [M, conv_dim],
// and compute g_tok [M, H] + beta [M, R, H].
// Grid: Threadgroups((num_heads, M, 1), tg=(32, 1, 1))
kernel void gdp_l2norm_decay_beta(
    device       bfloat* mixed     [[buffer(0)]], // [M, d_q + d_k + d_v]
    device const bfloat* decay_in  [[buffer(1)]], // [M, H]
    device const float*  a_log     [[buffer(2)]], // [H]
    device const float*  dt_bias   [[buffer(3)]], // [H]
    device const bfloat* beta_in   [[buffer(4)]], // [M, R * H]
    device       float*  g_out     [[buffer(5)]], // [M, H]
    device       float*  beta_out  [[buffer(6)]], // [M, R * H]
    constant GdpPrepParams& p      [[buffer(7)]],
    uint2 tg_id [[threadgroup_position_in_grid]],
    uint  lane  [[thread_index_in_simdgroup]])
{
    uint h = tg_id.x;
    uint m = tg_id.y;
    if (m >= p.M || h >= p.num_heads) return;

    uint d_q = p.num_heads * p.dk;
    uint d_k = p.num_householder * d_q;
    uint d_v = p.num_householder * p.num_heads * p.dv;
    uint conv_dim = d_q + d_k + d_v;
    device bfloat* row = mixed + (ulong)m * conv_dim;

    // 1. Q L2 norm * (1 / sqrt(dk))
    device bfloat* q_ptr = row + (ulong)h * p.dk;
    float q_sq = 0.0f;
    for (uint i = lane; i < p.dk; i += 32u) {
        float v = float(q_ptr[i]);
        q_sq = fma(v, v, q_sq);
    }
    float q_scale = rsqrt(simd_sum(q_sq) + p.eps) * rsqrt(float(p.dk));
    for (uint i = lane; i < p.dk; i += 32u) {
        q_ptr[i] = bfloat(float(q_ptr[i]) * q_scale);
    }

    // 2. K L2 norm for each of the R=3 Householder updates (stored (R, H, Dk))
    for (uint r = 0u; r < p.num_householder; ++r) {
        device bfloat* k_ptr = row + d_q + ((ulong)r * p.num_heads + h) * p.dk;
        float k_sq = 0.0f;
        for (uint i = lane; i < p.dk; i += 32u) {
            float v = float(k_ptr[i]);
            k_sq = fma(v, v, k_sq);
        }
        float k_scale = rsqrt(simd_sum(k_sq) + p.eps);
        for (uint i = lane; i < p.dk; i += 32u) {
            k_ptr[i] = bfloat(float(k_ptr[i]) * k_scale);
        }
    }

    // 3. Decay g_tok & Beta sigmoid
    if (lane == 0u) {
        float a = float(decay_in[(ulong)m * p.num_heads + h]);
        float g = exp(-exp(a_log[h]) * softplus_f32(a + dt_bias[h]));
        if (p.has_lower_bound != 0u) {
            g = clamp(g, p.decay_min_exp, 1.0f);
        }
        g_out[(ulong)m * p.num_heads + h] = g;

        for (uint r = 0u; r < p.num_householder; ++r) {
            uint rh = r * p.num_heads + h;
            float bv = float(beta_in[(ulong)m * (p.num_householder * p.num_heads) + rh]);
            beta_out[(ulong)m * (p.num_householder * p.num_heads) + rh] = 1.0f / (1.0f + exp(-bv));
        }
    }
}

struct GdpRecurrentParams {
    uint B;
    uint T;
    uint num_heads;       // 24
    uint dk;              // 128
    uint dv;              // 64
    uint num_householder; // 3
    uint save_snaps;      // 1 during MTP verify
};

// Native Metal 3.2 GDP 3-Householder Recurrent Step on [slot, H=24, Dv=64, Dk=128] FP32 state!
// 4 consecutive `dv` rows per simdgroup (`tg=(32, 2, 1)` -> 8 `dv` rows/TG):
//   - 4x fewer Q/K device loads & BF16->FP32 conversions during prefill (`T=64..256`) & verify (`T=4`)!
//   - 4-way independent `st0..st3` ILP hides `simd_sum` serial latency inside the `t` loop!
//   - Coalesced `bfloat4` loads for `v_ptr` and `bfloat4` stores for `y_out`!
// Grid: Threadgroups((1, (Dv + 7) / 8, B * num_heads), tg=(32, 2, 1))
kernel void gdp_recurrent_h3_step(
    device const bfloat* mixed      [[buffer(0)]], // [B, T, conv_dim]
    device const float*  g_tok      [[buffer(1)]], // [B, T, H]
    device const float*  beta_in    [[buffer(2)]], // [B, T, R, H]
    device       float*  ssm_state  [[buffer(3)]], // [max_slots, H, Dv, Dk] FP32
    device const uint*   slot_ids   [[buffer(4)]], // [B]
    device       bfloat* y_out      [[buffer(5)]], // [B, T, H * Dv]
    device       float*  ssm_snaps  [[buffer(6)]], // [T, B, H, Dv, Dk] when save_snaps==1
    constant GdpRecurrentParams& p  [[buffer(7)]],
    uint3 tg_id [[threadgroup_position_in_grid]],
    uint  sg_id [[simdgroup_index_in_threadgroup]],
    uint  lane  [[thread_index_in_simdgroup]])
{
    uint dv_base = (tg_id.y * 2u + sg_id) * 4u;
    uint bh = tg_id.z;
    uint b = bh / p.num_heads;
    uint h = bh % p.num_heads;
    if (b >= p.B || dv_base >= p.dv) return;

    uint slot = slot_ids[b];
    uint H = p.num_heads;
    uint Dk = p.dk;
    uint Dv = p.dv;
    uint R = p.num_householder;
    uint d_q = H * Dk;
    uint d_k = R * H * Dk;
    uint d_v = R * H * Dv;
    uint conv_dim = d_q + d_k + d_v;
    uint n_per_t = Dk >> 5u; // 4 for Dk=128
    ulong snap_stride = (ulong)p.B * H * Dv * Dk;

    // Zero-spill 4-row ILP Apple9 fast path for NemoChonk-Nano (Dk == 128, Dv % 4 == 0):
    if (Dk == 128u && (dv_base + 3u) < Dv) {
        device float* st_base = ssm_state + (((ulong)slot * H + h) * Dv + dv_base) * 128ul + lane * 4u;
        float4 st0 = *reinterpret_cast<device const float4*>(st_base);
        float4 st1 = *reinterpret_cast<device const float4*>(st_base + 128ul);
        float4 st2 = *reinterpret_cast<device const float4*>(st_base + 256ul);
        float4 st3 = *reinterpret_cast<device const float4*>(st_base + 384ul);

        ulong snap_off = (((ulong)b * H + h) * Dv + dv_base) * 128ul + lane * 4u;
        for (uint t = 0u; t < p.T; ++t) {
            ulong m = (ulong)b * p.T + t;
            device const bfloat* row = mixed + m * conv_dim;
            device const bfloat* q_ptr = row + (ulong)h * 128u;

            float g = g_tok[m * H + h];
            st0 *= g;
            st1 *= g;
            st2 *= g;
            st3 *= g;

            for (uint r = 0u; r < R; ++r) {
                device const bfloat* k_ptr = row + d_q + ((ulong)r * H + h) * 128u;
                device const bfloat* v_ptr = row + d_q + d_k + ((ulong)r * H + h) * Dv;
                float beta = beta_in[m * (R * H) + r * H + h];
                float4 kv = float4(*reinterpret_cast<device const bfloat4*>(k_ptr + lane * 4u));
                float4 vv = float4(*reinterpret_cast<device const bfloat4*>(v_ptr + dv_base));

                float m0 = simd_sum(dot(st0, kv));
                float m1 = simd_sum(dot(st1, kv));
                float m2 = simd_sum(dot(st2, kv));
                float m3 = simd_sum(dot(st3, kv));

                st0 = fma(kv, (vv.x - m0) * beta, st0);
                st1 = fma(kv, (vv.y - m1) * beta, st1);
                st2 = fma(kv, (vv.z - m2) * beta, st2);
                st3 = fma(kv, (vv.w - m3) * beta, st3);
            }

            float4 qv = float4(*reinterpret_cast<device const bfloat4*>(q_ptr + lane * 4u));
            float o0 = simd_sum(dot(st0, qv));
            float o1 = simd_sum(dot(st1, qv));
            float o2 = simd_sum(dot(st2, qv));
            float o3 = simd_sum(dot(st3, qv));
            if (lane == 0u) {
                *reinterpret_cast<device bfloat4*>(y_out + m * (H * Dv) + (ulong)h * Dv + dv_base) = bfloat4(float4(o0, o1, o2, o3));
            }
            if (p.save_snaps == 1u) {
                device float* sp = ssm_snaps + (ulong)t * snap_stride + snap_off;
                *reinterpret_cast<device float4*>(sp)         = st0;
                *reinterpret_cast<device float4*>(sp + 128ul) = st1;
                *reinterpret_cast<device float4*>(sp + 256ul) = st2;
                *reinterpret_cast<device float4*>(sp + 384ul) = st3;
            }
        }
        if (p.save_snaps != 2u) {
            *reinterpret_cast<device float4*>(st_base)         = st0;
            *reinterpret_cast<device float4*>(st_base + 128ul) = st1;
            *reinterpret_cast<device float4*>(st_base + 256ul) = st2;
            *reinterpret_cast<device float4*>(st_base + 384ul) = st3;
        }
        return;
    }

    // Generic fallback for non-128 Dk or tail Dv rows
    for (uint dvi = 0u; dvi < 4u; ++dvi) {
        uint dv_idx = dv_base + dvi;
        if (dv_idx >= Dv) break;
        device float* st_row = ssm_state + (((ulong)slot * H + h) * Dv + dv_idx) * Dk;

        float st[8];
        for (uint i = 0u; i < n_per_t; ++i) {
            st[i] = st_row[lane * n_per_t + i];
        }

        for (uint t = 0u; t < p.T; ++t) {
            ulong m = (ulong)b * p.T + t;
            device const bfloat* row = mixed + m * conv_dim;
            device const bfloat* q_ptr = row + (ulong)h * Dk;

            float g = g_tok[m * H + h];
            for (uint i = 0u; i < n_per_t; ++i) {
                st[i] *= g;
            }

            for (uint r = 0u; r < R; ++r) {
                device const bfloat* k_ptr = row + d_q + ((ulong)r * H + h) * Dk;
                device const bfloat* v_ptr = row + d_q + d_k + ((ulong)r * H + h) * Dv;
                float beta = beta_in[m * (R * H) + r * H + h];

                float kv_mem = 0.0f;
                for (uint i = 0u; i < n_per_t; ++i) {
                    uint idx = lane * n_per_t + i;
                    kv_mem = fma(st[i], float(k_ptr[idx]), kv_mem);
                }
                kv_mem = simd_sum(kv_mem);

                float delta = (float(v_ptr[dv_idx]) - kv_mem) * beta;
                for (uint i = 0u; i < n_per_t; ++i) {
                    uint idx = lane * n_per_t + i;
                    st[i] = fma(float(k_ptr[idx]), delta, st[i]);
                }
            }

            float out_val = 0.0f;
            for (uint i = 0u; i < n_per_t; ++i) {
                uint idx = lane * n_per_t + i;
                out_val = fma(st[i], float(q_ptr[idx]), out_val);
            }
            out_val = simd_sum(out_val);
            if (lane == 0u) {
                y_out[m * (H * Dv) + (ulong)h * Dv + dv_idx] = bfloat(out_val);
            }

            if (p.save_snaps == 1u) {
                device float* snap_row = ssm_snaps + (ulong)t * snap_stride + (((ulong)b * H + h) * Dv + dv_idx) * Dk;
                for (uint i = 0u; i < n_per_t; ++i) {
                    snap_row[lane * n_per_t + i] = st[i];
                }
            }
        }

        if (p.save_snaps != 2u) {
            for (uint i = 0u; i < n_per_t; ++i) {
                st_row[lane * n_per_t + i] = st[i];
            }
        }
    }
}

struct GdpRecurrentTreeParams {
    uint slot;
    uint num_nodes;       // 1..=8
    uint num_heads;       // 24
    uint dk;              // 128
    uint dv;              // 64
    uint num_householder; // 3
};

// Tree-aware GDP 3-Householder Recurrent Step walking nodes 0..num_nodes in topological order.
// Reads parent < 0 ? ssm_state[slot] : ssm_snaps[parent]; writes ssm_snaps[node] + y_out[node].
// Commit copies ONLY ssm_snaps[winning_leaf] -> ssm_state[slot]!
// Grid: Threadgroups((1, Dv, num_heads), tg=(32, 1, 1))
kernel void gdp_recurrent_h3_tree(
    device const bfloat* mixed          [[buffer(0)]], // [num_nodes, conv_dim]
    device const float*  g_tok          [[buffer(1)]], // [num_nodes, H]
    device const float*  beta_in        [[buffer(2)]], // [num_nodes, R, H]
    device const float*  ssm_state      [[buffer(3)]], // [max_slots, H, Dv, Dk]
    device const int*    parent_idx     [[buffer(4)]], // [num_nodes]
    device       bfloat* y_out          [[buffer(5)]], // [num_nodes, H * Dv]
    device       float*  ssm_snaps      [[buffer(6)]], // [MAX_VERIFY_T, H, Dv, Dk]
    constant GdpRecurrentTreeParams& p  [[buffer(7)]],
    uint3 tg_id [[threadgroup_position_in_grid]],
    uint  lane  [[thread_index_in_simdgroup]])
{
    uint dv_idx = tg_id.y;
    uint h = tg_id.z;
    if (h >= p.num_heads || dv_idx >= p.dv) return;

    uint H = p.num_heads;
    uint Dk = p.dk;
    uint Dv = p.dv;
    uint R = p.num_householder;
    uint d_q = H * Dk;
    uint d_k = R * H * Dk;
    uint d_v = R * H * Dv;
    uint conv_dim = d_q + d_k + d_v;
    uint n_per_t = Dk >> 5u;

    device const float* init_row = ssm_state + (((ulong)p.slot * H + h) * Dv + dv_idx) * Dk;
    ulong snap_stride = (ulong)H * Dv * Dk;
    ulong head_dv_off = ((ulong)h * Dv + dv_idx) * Dk;

    if (Dk == 128u) {
        float4 init_st = *reinterpret_cast<device const float4*>(init_row + lane * 4u);
        int prev_node = -1;
        float4 prev_st = init_st;
        for (uint node = 0u; node < p.num_nodes; ++node) {
            int par = parent_idx[node];
            float4 st = (par < 0)
                ? init_st
                : ((par == prev_node)
                    ? prev_st
                    : *reinterpret_cast<device const float4*>(ssm_snaps + (ulong)par * snap_stride + head_dv_off + lane * 4u));

            device const bfloat* row = mixed + (ulong)node * conv_dim;
            device const bfloat* q_ptr = row + (ulong)h * 128u;
            st *= g_tok[(ulong)node * H + h];

            for (uint r = 0u; r < R; ++r) {
                device const bfloat* k_ptr = row + d_q + ((ulong)r * H + h) * 128u;
                device const bfloat* v_ptr = row + d_q + d_k + ((ulong)r * H + h) * Dv;
                float beta = beta_in[(ulong)node * (R * H) + r * H + h];
                float4 kv = float4(*reinterpret_cast<device const bfloat4*>(k_ptr + lane * 4u));
                float kv_mem = simd_sum(dot(st, kv));
                float delta = (float(v_ptr[dv_idx]) - kv_mem) * beta;
                st = fma(kv, delta, st);
            }

            float4 qv = float4(*reinterpret_cast<device const bfloat4*>(q_ptr + lane * 4u));
            float out_val = simd_sum(dot(st, qv));
            if (lane == 0u) {
                y_out[(ulong)node * (H * Dv) + (ulong)h * Dv + dv_idx] = bfloat(out_val);
            }
            device float* snap_row = ssm_snaps + (ulong)node * snap_stride + head_dv_off;
            *reinterpret_cast<device float4*>(snap_row + lane * 4u) = st;
            prev_node = int(node);
            prev_st = st;
        }
        return;
    }

    float init_st[8];
    for (uint i = 0u; i < n_per_t; ++i) {
        init_st[i] = init_row[lane * n_per_t + i];
    }

    for (uint node = 0u; node < p.num_nodes; ++node) {
        int par = parent_idx[node];
        float st[8];
        if (par < 0) {
            for (uint i = 0u; i < n_per_t; ++i) st[i] = init_st[i];
        } else {
            device const float* par_row = ssm_snaps + (ulong)par * snap_stride + head_dv_off;
            for (uint i = 0u; i < n_per_t; ++i) st[i] = par_row[lane * n_per_t + i];
        }

        device const bfloat* row = mixed + (ulong)node * conv_dim;
        device const bfloat* q_ptr = row + (ulong)h * Dk;

        float g = g_tok[(ulong)node * H + h];
        for (uint i = 0u; i < n_per_t; ++i) {
            st[i] *= g;
        }

        for (uint r = 0u; r < R; ++r) {
            device const bfloat* k_ptr = row + d_q + ((ulong)r * H + h) * Dk;
            device const bfloat* v_ptr = row + d_q + d_k + ((ulong)r * H + h) * Dv;
            float beta = beta_in[(ulong)node * (R * H) + r * H + h];

            float kv_mem = 0.0f;
            for (uint i = 0u; i < n_per_t; ++i) {
                uint idx = lane * n_per_t + i;
                kv_mem = fma(st[i], float(k_ptr[idx]), kv_mem);
            }
            kv_mem = simd_sum(kv_mem);

            float delta = (float(v_ptr[dv_idx]) - kv_mem) * beta;
            for (uint i = 0u; i < n_per_t; ++i) {
                uint idx = lane * n_per_t + i;
                st[i] = fma(float(k_ptr[idx]), delta, st[i]);
            }
        }

        float out_val = 0.0f;
        for (uint i = 0u; i < n_per_t; ++i) {
            uint idx = lane * n_per_t + i;
            out_val = fma(st[i], float(q_ptr[idx]), out_val);
        }
        out_val = simd_sum(out_val);
        if (lane == 0u) {
            y_out[(ulong)node * (H * Dv) + (ulong)h * Dv + dv_idx] = bfloat(out_val);
        }

        device float* snap_row = ssm_snaps + (ulong)node * snap_stride + head_dv_off;
        for (uint i = 0u; i < n_per_t; ++i) {
            snap_row[lane * n_per_t + i] = st[i];
        }
    }
}

struct GdpGateNormParams {
    uint  M;
    uint  num_heads; // 24
    uint  dv;        // 64
    float eps;       // 1e-5
};

// Exact _gdp_gate_norm: y = RMSNorm_per_head(y * silu(gate_in)) * o_norm
// Grid: Threadgroups((num_heads, M, 1), tg=(32, 1, 1))
kernel void gdp_gate_rmsnorm(
    device       bfloat* y       [[buffer(0)]], // [M, H * Dv] in-place
    device const bfloat* gate_in [[buffer(1)]], // [M, H * Dv]
    device const bfloat* o_norm  [[buffer(2)]], // [H * Dv]
    constant GdpGateNormParams& p [[buffer(3)]],
    uint2 tg_id [[threadgroup_position_in_grid]],
    uint  lane  [[thread_index_in_simdgroup]])
{
    uint h = tg_id.x;
    uint m = tg_id.y;
    if (m >= p.M || h >= p.num_heads) return;

    uint v_inner = p.num_heads * p.dv;
    uint off = h * p.dv;
    device bfloat* y_ptr = y + (ulong)m * v_inner + off;
    device const bfloat* g_ptr = gate_in + (ulong)m * v_inner + off;
    device const bfloat* w_ptr = o_norm + off;

    // Zero-spill scalar fast path for NemoChonk-Nano (dv == 64 -> 2 elems/lane, ZERO array spill!)
    if (p.dv == 64u) {
        float v0 = float(y_ptr[lane]) * silu_f32(float(g_ptr[lane]));
        float v1 = float(y_ptr[lane + 32u]) * silu_f32(float(g_ptr[lane + 32u]));
        float inv_rms = rsqrt(simd_sum(fma(v0, v0, v1 * v1)) * (1.0f / 64.0f) + p.eps);
        y_ptr[lane]        = bfloat(v0 * inv_rms * float(w_ptr[lane]));
        y_ptr[lane + 32u]  = bfloat(v1 * inv_rms * float(w_ptr[lane + 32u]));
        return;
    }

    float vals[4];
    uint n_per_t = (p.dv + 31u) >> 5u;
    float sum_sq = 0.0f;
    for (uint i = 0u; i < n_per_t; ++i) {
        uint idx = lane + i * 32u;
        if (idx < p.dv) {
            float v = float(y_ptr[idx]) * silu_f32(float(g_ptr[idx]));
            vals[i] = v;
            sum_sq = fma(v, v, sum_sq);
        }
    }
    float inv_rms = rsqrt(simd_sum(sum_sq) / float(p.dv) + p.eps);
    for (uint i = 0u; i < n_per_t; ++i) {
        uint idx = lane + i * 32u;
        if (idx < p.dv) {
            y_ptr[idx] = bfloat(vals[i] * inv_rms * float(w_ptr[idx]));
        }
    }
}

// ----------------------------------------------------------------------------
// MP7-3: Fused GDP Megakernel (`gdp_fused_core_decode`, T <= 12) + ReplaySSM!
// Collapses conv1d_silu + l2norm_decay_beta + Householder-3 recurrence + gated
// RMSNorm into ONE dispatch (`17.0 KB` SMEM, ZERO device bounces, -96 barriers!),
// with read-only SSM/conv state during verify (`replay_mode == 1`) + Constant-B
// 2-branch `t == 3` replay from SMEM `qkv_s[0]`!
// ----------------------------------------------------------------------------

struct GdpFusedDecodeParams {
    uint  B;
    uint  T;               // 1..=12
    uint  num_heads;       // 24
    uint  dk;              // 128
    uint  dv;              // 64
    uint  num_householder; // 3
    uint  k_size;          // 4
    uint  has_lower_bound;
    float decay_min_exp;
    float l2_eps;          // 1e-6
    float rms_eps;         // 1e-5
    uint  replay_mode;     // 0 = update conv/ssm in-place; 1 = read-only state + save replay
    uint  check_tree_b;    // 1 when B==1 && T==4 && Constant-B 2-branch active check
};

// Grid: Threadgroups((num_heads=24, B, 1), tg=(256, 1, 1))
kernel void gdp_fused_core_decode(
    device const bfloat* q_in            [[buffer(0)]],  // [B*T, 3072]
    device const bfloat* k_in            [[buffer(1)]],  // [B*T, 9216]
    device const bfloat* v_in            [[buffer(2)]],  // [B*T, 4608]
    device const bfloat* conv_w          [[buffer(3)]],  // [16896, 4]
    device       bfloat* conv_state      [[buffer(4)]],  // [max_slots, 3, 16896]
    device const bfloat* decay_in        [[buffer(5)]],  // [B*T, 24]
    device const float*  a_log           [[buffer(6)]],  // [24]
    device const float*  dt_bias         [[buffer(7)]],  // [24]
    device const bfloat* beta_in         [[buffer(8)]],  // [B*T, 72]
    device       float*  ssm_state       [[buffer(9)]],  // [max_slots, 24, 64, 128]
    device const uint*   slot_ids        [[buffer(10)]], // [B]
    device const bfloat* gate_in         [[buffer(11)]], // [B*T, 1536]
    device const bfloat* o_norm          [[buffer(12)]], // [1536]
    device       bfloat* y_out           [[buffer(13)]], // [B*T, 1536]
    device const uint*   tree_b_flag     [[buffer(14)]], // [1] (1 = Constant-B m=3 is child of m=0)
    device       bfloat* replay_conv_raw [[buffer(15)]], // [B*T, 16896] when replay_mode==1
    device       float*  replay_k        [[buffer(16)]], // [B*T, 9216] FP32 when replay_mode==1
    device       bfloat* replay_v        [[buffer(17)]], // [B*T, 4608] BF16 when replay_mode==1
    device       float*  replay_g        [[buffer(18)]], // [B*T, 24]   FP32 when replay_mode==1
    device       float*  replay_beta     [[buffer(19)]], // [B*T, 72]   FP32 when replay_mode==1
    constant GdpFusedDecodeParams& p     [[buffer(20)]],
    uint2 tg_id [[threadgroup_position_in_grid]],
    uint  sg_id [[simdgroup_index_in_threadgroup]],
    uint  lane  [[thread_index_in_simdgroup]])
{
    uint h = tg_id.x;
    uint b = tg_id.y;
    if (b >= p.B || h >= p.num_heads) return;

    uint tid = sg_id * 32u + lane;
    uint slot = slot_ids[b];
    uint H = p.num_heads;       // 24
    uint d_q = H * 128u;        // 3072
    uint d_k = 3u * d_q;        // 9216
    uint d_v = 3u * H * 64u;    // 4608
    uint conv_dim = d_q + d_k + d_v; // 16896
    uint v_inner = H * 64u;     // 1536
    bool branch_b = (p.check_tree_b != 0u && p.B == 1u && p.T == 4u && tree_b_flag[0] != 0u);

    threadgroup bfloat qkv_s[12u * 704u]; // 16,896 B: per-head [q(128), k0..2(384), v0..2(192)] x T
    threadgroup float  o_s[64u];          //    256 B: current step readout

    // Stage A: Causal Conv1d(k=4) + SiLU directly into threadgroup SMEM `qkv_s`!
    device bfloat* st_conv = conv_state + (ulong)slot * 3ul * conv_dim;
    for (uint lc = tid; lc < 704u; lc += 256u) {
        uint c;
        uint kind; // 0=q, 1=k, 2=v
        uint k_or_v_off = 0u;
        if (lc < 128u) {
            kind = 0u;
            c = h * 128u + lc;
        } else if (lc < 512u) {
            kind = 1u;
            uint r = (lc - 128u) >> 7u;
            uint i = (lc - 128u) & 127u;
            k_or_v_off = (r * H + h) * 128u + i;
            c = d_q + k_or_v_off;
        } else {
            kind = 2u;
            uint r = (lc - 512u) >> 6u;
            uint j = (lc - 512u) & 63u;
            k_or_v_off = (r * H + h) * 64u + j;
            c = d_q + d_k + k_or_v_off;
        }

        float w0 = float(conv_w[(ulong)c * 4ul + 0ul]);
        float w1 = float(conv_w[(ulong)c * 4ul + 1ul]);
        float w2 = float(conv_w[(ulong)c * 4ul + 2ul]);
        float w3 = float(conv_w[(ulong)c * 4ul + 3ul]);

        float init_h0 = float(st_conv[0ul * conv_dim + c]);
        float init_h1 = float(st_conv[1ul * conv_dim + c]);
        float init_h2 = float(st_conv[2ul * conv_dim + c]);
        float h0 = init_h0, h1 = init_h1, h2 = init_h2;
        float x0_raw = 0.0f;

        for (uint t = 0u; t < p.T; ++t) {
            ulong m = (ulong)b * p.T + t;
            float x;
            if (kind == 0u) {
                x = float(q_in[m * d_q + c]);
            } else if (kind == 1u) {
                x = float(k_in[m * d_k + k_or_v_off]);
            } else {
                x = float(v_in[m * d_v + k_or_v_off]);
            }
            if (t == 0u) x0_raw = x;
            if (branch_b && t == 3u) {
                h0 = init_h1;
                h1 = init_h2;
                h2 = x0_raw;
            }
            float acc = fma(h0, w0, fma(h1, w1, fma(h2, w2, x * w3)));
            bfloat y_silu = bfloat(silu_f32(acc));
            qkv_s[t * 704u + lc] = y_silu;
            if (p.replay_mode != 0u) {
                replay_conv_raw[m * conv_dim + c] = bfloat(x);
                if (kind == 2u) {
                    replay_v[m * d_v + k_or_v_off] = y_silu;
                }
            }
            h0 = h1;
            h1 = h2;
            h2 = x;
        }
        if (p.replay_mode == 0u) {
            st_conv[0ul * conv_dim + c] = bfloat(h0);
            st_conv[1ul * conv_dim + c] = bfloat(h1);
            st_conv[2ul * conv_dim + c] = bfloat(h2);
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    // Stage B: Parallel L2-norm of Q (with 1/sqrt(128)) and K0..K2 in-place in `qkv_s` across all 8 SGs!
    // Uses the exact strided `i = lane; i < 128; i += 32` reduction order of `gdp_l2norm_decay_beta` for 0.000000 bit-parity!
    for (uint work = sg_id; work < p.T * 4u; work += 8u) {
        uint t = work >> 2u;
        uint vid = work & 3u; // 0=q, 1=k0, 2=k1, 3=k2
        threadgroup bfloat* ptr = &qkv_s[t * 704u + vid * 128u];
        float v0 = float(ptr[lane + 0u]);
        float v1 = float(ptr[lane + 32u]);
        float v2 = float(ptr[lane + 64u]);
        float v3 = float(ptr[lane + 96u]);
        float sq = fma(v3, v3, fma(v2, v2, fma(v1, v1, v0 * v0)));
        float sc = (vid == 0u) ? (rsqrt(simd_sum(sq) + p.l2_eps) * rsqrt(128.0f)) : rsqrt(simd_sum(sq) + p.l2_eps);
        bfloat n0 = bfloat(v0 * sc);
        bfloat n1 = bfloat(v1 * sc);
        bfloat n2 = bfloat(v2 * sc);
        bfloat n3 = bfloat(v3 * sc);
        ptr[lane + 0u]  = n0;
        ptr[lane + 32u] = n1;
        ptr[lane + 64u] = n2;
        ptr[lane + 96u] = n3;
        if (p.replay_mode != 0u && vid > 0u) {
            uint r = vid - 1u;
            ulong m = (ulong)b * p.T + t;
            device float* rk_dst = replay_k + m * d_k + ((ulong)r * H + h) * 128ul;
            rk_dst[lane + 0u]  = float(n0);
            rk_dst[lane + 32u] = float(n1);
            rk_dst[lane + 64u] = float(n2);
            rk_dst[lane + 96u] = float(n3);
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    // Stage C: Register-resident Householder-3 recurrence (8 SGs x 8 dv rows = 64) + inline Gate RMSNorm!
    uint dv0 = sg_id * 8u;
    device float* st_base = ssm_state + (((ulong)slot * H + h) * 64ul + dv0) * 128ul + lane * 4u;
    float4 s0 = *reinterpret_cast<device const float4*>(st_base);
    float4 s1 = *reinterpret_cast<device const float4*>(st_base + 128ul);
    float4 s2 = *reinterpret_cast<device const float4*>(st_base + 256ul);
    float4 s3 = *reinterpret_cast<device const float4*>(st_base + 384ul);
    float4 s4 = *reinterpret_cast<device const float4*>(st_base + 512ul);
    float4 s5 = *reinterpret_cast<device const float4*>(st_base + 640ul);
    float4 s6 = *reinterpret_cast<device const float4*>(st_base + 768ul);
    float4 s7 = *reinterpret_cast<device const float4*>(st_base + 896ul);

    float neg_exp_alog = -exp(a_log[h]);
    float dt_b = dt_bias[h];
    float g_t0 = 0.0f, b0_t0 = 0.0f, b1_t0 = 0.0f, b2_t0 = 0.0f;

    for (uint t = 0u; t < p.T; ++t) {
        ulong m = (ulong)b * p.T + t;
        if (branch_b && t == 3u) {
            // Branch-B (`m=3`) starts from pre-step L2-hot state + exact replay of `t=0` from SMEM `qkv_s[0]`!
            s0 = *reinterpret_cast<device const float4*>(st_base);
            s1 = *reinterpret_cast<device const float4*>(st_base + 128ul);
            s2 = *reinterpret_cast<device const float4*>(st_base + 256ul);
            s3 = *reinterpret_cast<device const float4*>(st_base + 384ul);
            s4 = *reinterpret_cast<device const float4*>(st_base + 512ul);
            s5 = *reinterpret_cast<device const float4*>(st_base + 640ul);
            s6 = *reinterpret_cast<device const float4*>(st_base + 768ul);
            s7 = *reinterpret_cast<device const float4*>(st_base + 896ul);
            s0 *= g_t0; s1 *= g_t0; s2 *= g_t0; s3 *= g_t0;
            s4 *= g_t0; s5 *= g_t0; s6 *= g_t0; s7 *= g_t0;
            #pragma unroll
            for (uint r = 0u; r < 3u; ++r) {
                float rb = (r == 0u) ? b0_t0 : ((r == 1u) ? b1_t0 : b2_t0);
                float4 kv = float4(*reinterpret_cast<threadgroup const bfloat4*>(&qkv_s[128u + r * 128u + lane * 4u]));
                float4 va = float4(*reinterpret_cast<threadgroup const bfloat4*>(&qkv_s[512u + r * 64u + dv0]));
                float4 vb = float4(*reinterpret_cast<threadgroup const bfloat4*>(&qkv_s[512u + r * 64u + dv0 + 4u]));
                float m0 = simd_sum(dot(s0, kv)); float m1 = simd_sum(dot(s1, kv));
                float m2 = simd_sum(dot(s2, kv)); float m3 = simd_sum(dot(s3, kv));
                float m4 = simd_sum(dot(s4, kv)); float m5 = simd_sum(dot(s5, kv));
                float m6 = simd_sum(dot(s6, kv)); float m7 = simd_sum(dot(s7, kv));
                s0 = fma(kv, (va.x - m0) * rb, s0); s1 = fma(kv, (va.y - m1) * rb, s1);
                s2 = fma(kv, (va.z - m2) * rb, s2); s3 = fma(kv, (va.w - m3) * rb, s3);
                s4 = fma(kv, (vb.x - m4) * rb, s4); s5 = fma(kv, (vb.y - m5) * rb, s5);
                s6 = fma(kv, (vb.z - m6) * rb, s6); s7 = fma(kv, (vb.w - m7) * rb, s7);
            }
        }

        float a_in = float(decay_in[m * H + h]);
        float g = exp(neg_exp_alog * softplus_f32(a_in + dt_b));
        if (p.has_lower_bound != 0u) {
            g = clamp(g, p.decay_min_exp, 1.0f);
        }
        float b0 = 1.0f / (1.0f + exp(-float(beta_in[m * (3u * H) + 0u * H + h])));
        float b1 = 1.0f / (1.0f + exp(-float(beta_in[m * (3u * H) + 1u * H + h])));
        float b2 = 1.0f / (1.0f + exp(-float(beta_in[m * (3u * H) + 2u * H + h])));
        if (t == 0u) {
            g_t0 = g; b0_t0 = b0; b1_t0 = b1; b2_t0 = b2;
        }
        if (p.replay_mode != 0u && tid == 0u) {
            replay_g[m * H + h] = g;
            replay_beta[m * (3u * H) + 0u * H + h] = b0;
            replay_beta[m * (3u * H) + 1u * H + h] = b1;
            replay_beta[m * (3u * H) + 2u * H + h] = b2;
        }

        s0 *= g; s1 *= g; s2 *= g; s3 *= g;
        s4 *= g; s5 *= g; s6 *= g; s7 *= g;

        uint base_t = t * 704u;
        #pragma unroll
        for (uint r = 0u; r < 3u; ++r) {
            float rb = (r == 0u) ? b0 : ((r == 1u) ? b1 : b2);
            float4 kv = float4(*reinterpret_cast<threadgroup const bfloat4*>(&qkv_s[base_t + 128u + r * 128u + lane * 4u]));
            float4 va = float4(*reinterpret_cast<threadgroup const bfloat4*>(&qkv_s[base_t + 512u + r * 64u + dv0]));
            float4 vb = float4(*reinterpret_cast<threadgroup const bfloat4*>(&qkv_s[base_t + 512u + r * 64u + dv0 + 4u]));
            float m0 = simd_sum(dot(s0, kv)); float m1 = simd_sum(dot(s1, kv));
            float m2 = simd_sum(dot(s2, kv)); float m3 = simd_sum(dot(s3, kv));
            float m4 = simd_sum(dot(s4, kv)); float m5 = simd_sum(dot(s5, kv));
            float m6 = simd_sum(dot(s6, kv)); float m7 = simd_sum(dot(s7, kv));
            s0 = fma(kv, (va.x - m0) * rb, s0); s1 = fma(kv, (va.y - m1) * rb, s1);
            s2 = fma(kv, (va.z - m2) * rb, s2); s3 = fma(kv, (va.w - m3) * rb, s3);
            s4 = fma(kv, (vb.x - m4) * rb, s4); s5 = fma(kv, (vb.y - m5) * rb, s5);
            s6 = fma(kv, (vb.z - m6) * rb, s6); s7 = fma(kv, (vb.w - m7) * rb, s7);
        }

        float4 qv = float4(*reinterpret_cast<threadgroup const bfloat4*>(&qkv_s[base_t + lane * 4u]));
        float o0 = simd_sum(dot(s0, qv)); float o1 = simd_sum(dot(s1, qv));
        float o2 = simd_sum(dot(s2, qv)); float o3 = simd_sum(dot(s3, qv));
        float o4 = simd_sum(dot(s4, qv)); float o5 = simd_sum(dot(s5, qv));
        float o6 = simd_sum(dot(s6, qv)); float o7 = simd_sum(dot(s7, qv));
        if (lane == 0u) {
            o_s[dv0 + 0u] = float(bfloat(o0));
            o_s[dv0 + 1u] = float(bfloat(o1));
            o_s[dv0 + 2u] = float(bfloat(o2));
            o_s[dv0 + 3u] = float(bfloat(o3));
            o_s[dv0 + 4u] = float(bfloat(o4));
            o_s[dv0 + 5u] = float(bfloat(o5));
            o_s[dv0 + 6u] = float(bfloat(o6));
            o_s[dv0 + 7u] = float(bfloat(o7));
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        // Inline Gate RMSNorm in SG 0 (ALL 32 lanes active -> uniform simd_sum, zero divergence!)
        if (sg_id == 0u) {
            ulong y_off = m * v_inner + (ulong)h * 64ul;
            device const bfloat* g_ptr = gate_in + y_off;
            device const bfloat* w_ptr = o_norm + (ulong)h * 64ul;
            device       bfloat* y_ptr = y_out + y_off;
            float v0 = o_s[lane] * silu_f32(float(g_ptr[lane]));
            float v1 = o_s[lane + 32u] * silu_f32(float(g_ptr[lane + 32u]));
            float inv_rms = rsqrt(simd_sum(fma(v0, v0, v1 * v1)) * (1.0f / 64.0f) + p.rms_eps);
            y_ptr[lane]       = bfloat(v0 * inv_rms * float(w_ptr[lane]));
            y_ptr[lane + 32u] = bfloat(v1 * inv_rms * float(w_ptr[lane + 32u]));
        }
        if (t + 1u < p.T) {
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
    }

    if (p.replay_mode == 0u) {
        *reinterpret_cast<device float4*>(st_base)         = s0;
        *reinterpret_cast<device float4*>(st_base + 128ul) = s1;
        *reinterpret_cast<device float4*>(st_base + 256ul) = s2;
        *reinterpret_cast<device float4*>(st_base + 384ul) = s3;
        *reinterpret_cast<device float4*>(st_base + 512ul) = s4;
        *reinterpret_cast<device float4*>(st_base + 640ul) = s5;
        *reinterpret_cast<device float4*>(st_base + 768ul) = s6;
        *reinterpret_cast<device float4*>(st_base + 896ul) = s7;
    }
}

struct GdpReplaySaveParams {
    uint M;
    uint d_q;
    uint d_k;
    uint d_v;
    uint num_heads;
    uint num_householder;
};

// Saves compact ReplaySSM tensors from `gdp_mixed`/`gdp_g`/`gdp_beta` when `save_snaps && T > 12` (wide BurstEdit).
// Grid: Threads((d_k, M, 1), tg=(256, 1, 1))
kernel void gdp_replay_save_from_mixed(
    device const bfloat* mixed       [[buffer(0)]],
    device const float*  g_in        [[buffer(1)]],
    device const float*  beta_in     [[buffer(2)]],
    device       float*  replay_k    [[buffer(3)]],
    device       bfloat* replay_v    [[buffer(4)]],
    device       float*  replay_g    [[buffer(5)]],
    device       float*  replay_beta [[buffer(6)]],
    constant GdpReplaySaveParams& p  [[buffer(7)]],
    uint2 gid [[thread_position_in_grid]])
{
    uint i = gid.x;
    uint m = gid.y;
    if (m >= p.M || i >= p.d_k) return;
    uint conv_dim = p.d_q + p.d_k + p.d_v;
    device const bfloat* row = mixed + (ulong)m * conv_dim;
    replay_k[(ulong)m * p.d_k + i] = float(row[p.d_q + i]);
    if (i < p.d_v) {
        replay_v[(ulong)m * p.d_v + i] = row[p.d_q + p.d_k + i];
    }
    if (i < p.num_heads) {
        replay_g[(ulong)m * p.num_heads + i] = g_in[(ulong)m * p.num_heads + i];
    }
    uint rh = p.num_householder * p.num_heads;
    if (i < rh) {
        replay_beta[(ulong)m * rh + i] = beta_in[(ulong)m * rh + i];
    }
}

struct GdpReplayCommitParams {
    uint slot;
    uint batch_idx;
    uint T;
    uint n_keep;          // 1..=32 (for is_branch_b==1, n_keep==2 -> indices [0, 3])
    uint is_branch_b;     // 0 = chain [0..n_keep-1]; 1 = Branch-B [0, 3]
    uint conv_dim;
    uint num_heads;       // 24
    uint dk;              // 128
    uint dv;              // 64
    uint num_householder; // 3
    uint k_size;          // 4
};

// ReplaySSM conv state commit: advances `conv_state[slot]` by ONLY accepted steps (`0..n_keep` or `[0, 3]`)!
// Grid: Threads((conv_dim, 1, 1), tg=(256, 1, 1))
kernel void gdp_replay_commit_conv(
    device       bfloat* conv_state      [[buffer(0)]],
    device const bfloat* replay_conv_raw [[buffer(1)]],
    constant GdpReplayCommitParams& p    [[buffer(2)]],
    uint c [[thread_position_in_grid]])
{
    if (c >= p.conv_dim) return;
    uint k_prev = p.k_size - 1u; // 3
    device bfloat* st = conv_state + (ulong)p.slot * k_prev * p.conv_dim;
    bfloat h0 = st[0ul * p.conv_dim + c];
    bfloat h1 = st[1ul * p.conv_dim + c];
    bfloat h2 = st[2ul * p.conv_dim + c];

    for (uint s = 0u; s < p.n_keep; ++s) {
        uint t = (p.is_branch_b != 0u && s == 1u) ? 3u : s;
        ulong m = (ulong)p.batch_idx * p.T + t;
        bfloat x = replay_conv_raw[m * p.conv_dim + c];
        h0 = h1;
        h1 = h2;
        h2 = x;
    }
    st[0ul * p.conv_dim + c] = h0;
    st[1ul * p.conv_dim + c] = h1;
    st[2ul * p.conv_dim + c] = h2;
}

// ReplaySSM Householder-3 state commit: replays ONLY accepted steps (`0..n_keep` or `[0, 3]`) using FP32 `replay_k`!
// Grid: Threadgroups((1, (Dv + 7) / 8, num_heads), tg=(32, 2, 1))
kernel void gdp_replay_commit_ssm(
    device       float*  ssm_state    [[buffer(0)]],
    device const float*  replay_k     [[buffer(1)]],
    device const bfloat* replay_v     [[buffer(2)]],
    device const float*  replay_g     [[buffer(3)]],
    device const float*  replay_beta  [[buffer(4)]],
    constant GdpReplayCommitParams& p [[buffer(5)]],
    uint3 tg_id [[threadgroup_position_in_grid]],
    uint  sg_id [[simdgroup_index_in_threadgroup]],
    uint  lane  [[thread_index_in_simdgroup]])
{
    uint dv_base = (tg_id.y * 2u + sg_id) * 4u;
    uint h = tg_id.z;
    if (h >= p.num_heads || dv_base >= p.dv) return;

    uint H = p.num_heads;
    uint Dk = p.dk;
    uint Dv = p.dv;
    uint R = p.num_householder;
    uint d_k = R * H * Dk;
    uint d_v = R * H * Dv;

    if (Dk == 128u && (dv_base + 3u) < Dv) {
        device float* st_base = ssm_state + (((ulong)p.slot * H + h) * Dv + dv_base) * 128ul + lane * 4u;
        float4 st0 = *reinterpret_cast<device const float4*>(st_base);
        float4 st1 = *reinterpret_cast<device const float4*>(st_base + 128ul);
        float4 st2 = *reinterpret_cast<device const float4*>(st_base + 256ul);
        float4 st3 = *reinterpret_cast<device const float4*>(st_base + 384ul);

        for (uint s = 0u; s < p.n_keep; ++s) {
            uint t = (p.is_branch_b != 0u && s == 1u) ? 3u : s;
            ulong m = (ulong)p.batch_idx * p.T + t;
            float g = replay_g[m * H + h];
            st0 *= g; st1 *= g; st2 *= g; st3 *= g;
            for (uint r = 0u; r < R; ++r) {
                float beta = replay_beta[m * (R * H) + r * H + h];
                float4 kv = *reinterpret_cast<device const float4*>(replay_k + m * d_k + ((ulong)r * H + h) * 128ul + lane * 4u);
                float4 vv = float4(*reinterpret_cast<device const bfloat4*>(replay_v + m * d_v + ((ulong)r * H + h) * Dv + dv_base));
                float m0 = simd_sum(dot(st0, kv));
                float m1 = simd_sum(dot(st1, kv));
                float m2 = simd_sum(dot(st2, kv));
                float m3 = simd_sum(dot(st3, kv));
                st0 = fma(kv, (vv.x - m0) * beta, st0);
                st1 = fma(kv, (vv.y - m1) * beta, st1);
                st2 = fma(kv, (vv.z - m2) * beta, st2);
                st3 = fma(kv, (vv.w - m3) * beta, st3);
            }
        }
        *reinterpret_cast<device float4*>(st_base)         = st0;
        *reinterpret_cast<device float4*>(st_base + 128ul) = st1;
        *reinterpret_cast<device float4*>(st_base + 256ul) = st2;
        *reinterpret_cast<device float4*>(st_base + 384ul) = st3;
        return;
    }

    uint n_per_t = Dk >> 5u;
    for (uint dvi = 0u; dvi < 4u; ++dvi) {
        uint dv_idx = dv_base + dvi;
        if (dv_idx >= Dv) break;
        device float* st_row = ssm_state + (((ulong)p.slot * H + h) * Dv + dv_idx) * Dk;
        float st[8];
        for (uint i = 0u; i < n_per_t; ++i) st[i] = st_row[lane * n_per_t + i];
        for (uint s = 0u; s < p.n_keep; ++s) {
            uint t = (p.is_branch_b != 0u && s == 1u) ? 3u : s;
            ulong m = (ulong)p.batch_idx * p.T + t;
            float g = replay_g[m * H + h];
            for (uint i = 0u; i < n_per_t; ++i) st[i] *= g;
            for (uint r = 0u; r < R; ++r) {
                float beta = replay_beta[m * (R * H) + r * H + h];
                device const float* kp = replay_k + m * d_k + ((ulong)r * H + h) * Dk;
                float v_val = float(replay_v[m * d_v + ((ulong)r * H + h) * Dv + dv_idx]);
                float kv_mem = 0.0f;
                for (uint i = 0u; i < n_per_t; ++i) kv_mem = fma(st[i], kp[lane * n_per_t + i], kv_mem);
                float delta = (v_val - simd_sum(kv_mem)) * beta;
                for (uint i = 0u; i < n_per_t; ++i) st[i] = fma(kp[lane * n_per_t + i], delta, st[i]);
            }
        }
        for (uint i = 0u; i < n_per_t; ++i) st_row[lane * n_per_t + i] = st[i];
    }
}

struct CopySingleRowParams {
    uint src_row;
    uint dst_row;
    uint dim;
};

// Zero-metadata async BF16 single-row copy (`dst[dst_row] = src[src_row]`) for lock-free ReplaySSM commit!
// Grid: Threads((dim, 1, 1), tg=(256, 1, 1))
kernel void copy_bf16_single_row(
    device const bfloat* src        [[buffer(0)]],
    device       bfloat* dst        [[buffer(1)]],
    constant CopySingleRowParams& p [[buffer(2)]],
    uint i [[thread_position_in_grid]])
{
    if (i < p.dim) {
        dst[(ulong)p.dst_row * p.dim + i] = src[(ulong)p.src_row * p.dim + i];
    }
}

// ----------------------------------------------------------------------------
// 6. DSA (DeepSeek Sparse Attention + Lightning Indexer + Paged KV Pool)
// ----------------------------------------------------------------------------

struct PagedKvWriteParams {
    uint M;             // total tokens written
    uint dsa_layer_idx; // 0..8 (8 trunk DSA + 1 MTP DSA)
    uint num_dsa_layers;
    uint head_dim;      // 256
    uint idx_head_dim;  // 128
    uint page_tokens;   // 64
    uint max_pages_per_slot;
};

// Writes K, V [M, 256] and k_idx [M, 128] into refcounted paged FP16 pools.
// Grid: Threads((head_dim, M, 1), tg=(256, 1, 1))
kernel void dsa_paged_kv_write(
    device const bfloat* k_in       [[buffer(0)]], // [M, head_dim]
    device const bfloat* v_in       [[buffer(1)]], // [M, head_dim]
    device const bfloat* k_idx_in   [[buffer(2)]], // [M, idx_head_dim]
    device const uint*   slot_ids   [[buffer(3)]], // [M]
    device const uint*   positions  [[buffer(4)]], // [M]
    device const uint*   page_table [[buffer(5)]], // [max_slots, max_pages_per_slot]
    device       half*   k_pool     [[buffer(6)]], // [num_phys_pages, num_dsa_layers, page_tokens, head_dim]
    device       half*   v_pool     [[buffer(7)]], // [num_phys_pages, num_dsa_layers, page_tokens, head_dim]
    device       half*   idx_pool   [[buffer(8)]], // [num_phys_pages, num_dsa_layers, page_tokens, idx_head_dim]
    constant PagedKvWriteParams& p  [[buffer(9)]],
    uint2 gid [[thread_position_in_grid]])
{
    uint d = gid.x;
    uint m = gid.y;
    if (m >= p.M || d >= p.head_dim) return;

    uint slot = slot_ids[m];
    uint pos = positions[m];
    uint lp = pos / p.page_tokens;
    uint po = pos % p.page_tokens;
    uint phys_page = page_table[(ulong)slot * p.max_pages_per_slot + lp];

    ulong kv_off = ((((ulong)phys_page * p.num_dsa_layers + p.dsa_layer_idx) * p.page_tokens + po) * p.head_dim) + d;
    k_pool[kv_off] = half(float(k_in[(ulong)m * p.head_dim + d]));
    v_pool[kv_off] = half(float(v_in[(ulong)m * p.head_dim + d]));

    if (d < p.idx_head_dim) {
        ulong idx_off = ((((ulong)phys_page * p.num_dsa_layers + p.dsa_layer_idx) * p.page_tokens + po) * p.idx_head_dim) + d;
        idx_pool[idx_off] = half(float(k_idx_in[(ulong)m * p.idx_head_dim + d]));
    }
}

struct IndexerScoreParams {
    uint  M;
    uint  max_seq_len;
    uint  dsa_layer_idx;
    uint  num_dsa_layers;
    uint  idx_heads;     // 4
    uint  idx_head_dim;  // 128
    uint  page_tokens;   // 64
    uint  max_pages_per_slot;
    float weight_scale;  // rsqrt(idx_heads * idx_head_dim)
    uint  check_tree_b;  // 1 when Constant-B m=3 skips qpos-1 and qpos-2
};

// Fast 16-position-per-TG vectorized Lightning Indexer scorer (`4` SGs x `4` pos/SG)!
// Loads all 4 Q heads ONCE into registers (`float4 q0..q3`), then dots 4 consecutive KV positions
// using coalesced `half4` loads -> 16x fewer TGs, 4x fewer Q reads, 4x fewer K reads!
// Grid: Threadgroups(((max_seq_len + 15) / 16, M, 1), tg=(32, 4, 1))
kernel void dsa_indexer_scores(
    device const bfloat* q_idx      [[buffer(0)]], // [M, idx_heads, idx_head_dim]
    device const bfloat* w_idx      [[buffer(1)]], // [M, idx_heads]
    device const half*   idx_pool   [[buffer(2)]], // [num_phys_pages, num_dsa_layers, page_tokens, idx_head_dim]
    device const uint*   slot_ids   [[buffer(3)]], // [M]
    device const uint*   q_pos      [[buffer(4)]], // [M]
    device const uint*   page_table [[buffer(5)]], // [max_slots, max_pages_per_slot]
    device       float*  scores_out [[buffer(6)]], // [M, max_seq_len]
    device const uint*   tree_b_flag [[buffer(7)]], // [1] Constant-B flag
    constant IndexerScoreParams& p  [[buffer(8)]],
    uint2 tg_id [[threadgroup_position_in_grid]],
    uint  sg_id [[simdgroup_index_in_threadgroup]],
    uint  lane  [[thread_index_in_simdgroup]])
{
    uint m = tg_id.y;
    uint pos_base = tg_id.x * 16u + sg_id * 4u;
    if (m >= p.M || pos_base >= p.max_seq_len) return;

    uint qpos = q_pos[m];
    uint slot = slot_ids[m];
    bool mask_b = (p.check_tree_b != 0u && m == 3u && tree_b_flag[0] != 0u);
    device const uint* slot_pages = page_table + (ulong)slot * p.max_pages_per_slot;

    if (p.idx_heads == 4u && p.idx_head_dim == 128u) {
        device const bfloat* q_base = q_idx + (ulong)m * 512ul + lane * 4u;
        float4 q0 = float4(*reinterpret_cast<device const bfloat4*>(q_base));
        float4 q1 = float4(*reinterpret_cast<device const bfloat4*>(q_base + 128u));
        float4 q2 = float4(*reinterpret_cast<device const bfloat4*>(q_base + 256u));
        float4 q3 = float4(*reinterpret_cast<device const bfloat4*>(q_base + 384u));
        device const bfloat* w_row = w_idx + (ulong)m * 4ul;
        float w0 = float(w_row[0]) * p.weight_scale;
        float w1 = float(w_row[1]) * p.weight_scale;
        float w2 = float(w_row[2]) * p.weight_scale;
        float w3 = float(w_row[3]) * p.weight_scale;

        for (uint pi = 0u; pi < 4u; ++pi) {
            uint pos = pos_base + pi;
            if (pos >= p.max_seq_len) break;
            if (pos > qpos || (mask_b && (pos + 1u == qpos || pos + 2u == qpos))) {
                if (lane == 0u) scores_out[(ulong)m * p.max_seq_len + pos] = -INFINITY;
                continue;
            }
            uint lp = pos / p.page_tokens;
            uint po = pos % p.page_tokens;
            uint phys_page = slot_pages[lp];
            device const half* k_ptr = idx_pool + ((((ulong)phys_page * p.num_dsa_layers + p.dsa_layer_idx) * p.page_tokens + po) * 128ul) + lane * 4u;
            float4 kv = float4(*reinterpret_cast<device const half4*>(k_ptr));
            float t0 = max(simd_sum(dot(q0, kv)), 0.0f);
            float t1 = max(simd_sum(dot(q1, kv)), 0.0f);
            float t2 = max(simd_sum(dot(q2, kv)), 0.0f);
            float t3 = max(simd_sum(dot(q3, kv)), 0.0f);
            if (lane == 0u) {
                scores_out[(ulong)m * p.max_seq_len + pos] = fma(t0, w0, fma(t1, w1, fma(t2, w2, t3 * w3)));
            }
        }
        return;
    }

    for (uint pi = 0u; pi < 4u; ++pi) {
        uint pos = pos_base + pi;
        if (pos >= p.max_seq_len) break;
        if (pos > qpos || (mask_b && (pos + 1u == qpos || pos + 2u == qpos))) {
            if (lane == 0u) scores_out[(ulong)m * p.max_seq_len + pos] = -INFINITY;
            continue;
        }
        uint lp = pos / p.page_tokens;
        uint po = pos % p.page_tokens;
        uint phys_page = slot_pages[lp];
        device const half* k_ptr = idx_pool + (((ulong)phys_page * p.num_dsa_layers + p.dsa_layer_idx) * p.page_tokens + po) * p.idx_head_dim;
        float total = 0.0f;
        for (uint h = 0u; h < p.idx_heads; ++h) {
            device const bfloat* q_ptr = q_idx + ((ulong)m * p.idx_heads + h) * p.idx_head_dim;
            float dot_val = 0.0f;
            for (uint d = lane; d < p.idx_head_dim; d += 32u) {
                dot_val = fma(float(q_ptr[d]), float(k_ptr[d]), dot_val);
            }
            float head_dot = max(simd_sum(dot_val), 0.0f);
            float w = float(w_idx[(ulong)m * p.idx_heads + h]) * p.weight_scale;
            total = fma(head_dot, w, total);
        }
        if (lane == 0u) {
            scores_out[(ulong)m * p.max_seq_len + pos] = total;
        }
    }
}

// Multi-M fused Lightning Indexer (`2 <= M <= 8`, single-slot, `idx_heads == 4`, `idx_head_dim == 128`, `check_tree_b == 0`):
// Stages all M queries ONCE into 8 KB SRAM, then loads each `idx_pool` key vector ONCE and scores all M rows ->
// M-x (6x for TREE_6) LESS `idx_pool` HBM traffic at long context, 100% bit-exact with `dsa_indexer_scores`!
// Grid: Threadgroups(((max_seq_len + 15) / 16, 1, 1), tg=(32, 4, 1))
kernel void dsa_indexer_scores_multi_m(
    device const bfloat* q_idx      [[buffer(0)]], // [M, 4, 128]
    device const bfloat* w_idx      [[buffer(1)]], // [M, 4]
    device const half*   idx_pool   [[buffer(2)]], // [num_phys_pages, num_dsa_layers, page_tokens, 128]
    device const uint*   slot_ids   [[buffer(3)]], // [M] (all share slot_ids[0])
    device const uint*   q_pos      [[buffer(4)]], // [M]
    device const uint*   page_table [[buffer(5)]], // [max_slots, max_pages_per_slot]
    device       float*  scores_out [[buffer(6)]], // [M, max_seq_len]
    device const uint*   tree_b_flag [[buffer(7)]], // unused
    constant IndexerScoreParams& p  [[buffer(8)]],
    uint2 tg_id [[threadgroup_position_in_grid]],
    uint  sg_id [[simdgroup_index_in_threadgroup]],
    uint  lane  [[thread_index_in_simdgroup]])
{
    uint pos_base = tg_id.x * 16u + sg_id * 4u;
    if (p.M == 0u || p.M > 8u || tg_id.x * 16u >= p.max_seq_len) return;

    uint tid = sg_id * 32u + lane;
    threadgroup bfloat q_sh[8][4][128]; // 8,192 B
    threadgroup float  w_sh[8][4];      // 128 B
    threadgroup uint   qpos_sh[8];      // 32 B
    threadgroup uint   sh_max_qp;

    uint total_q4 = p.M * 128u;
    for (uint idx = tid; idx < total_q4; idx += 128u) {
        uint mi = idx >> 7u;
        uint rem = idx & 127u;
        uint hi = rem >> 5u;
        uint li = rem & 31u;
        *reinterpret_cast<threadgroup bfloat4*>(&q_sh[mi][hi][li * 4u]) =
            *reinterpret_cast<device const bfloat4*>(q_idx + (ulong)idx * 4ul);
    }
    if (sg_id == 0u) {
        uint qp = (lane < p.M) ? q_pos[lane] : 0u;
        if (lane < p.M) {
            qpos_sh[lane] = qp;
            device const bfloat* wr = w_idx + (ulong)lane * 4ul;
            w_sh[lane][0] = float(wr[0]) * p.weight_scale;
            w_sh[lane][1] = float(wr[1]) * p.weight_scale;
            w_sh[lane][2] = float(wr[2]) * p.weight_scale;
            w_sh[lane][3] = float(wr[3]) * p.weight_scale;
        }
        uint mq = simd_max(qp);
        if (lane == 0u) sh_max_qp = mq;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (pos_base >= p.max_seq_len) return;
    uint slot = slot_ids[0];
    device const uint* slot_pages = page_table + (ulong)slot * p.max_pages_per_slot;
    uint d4 = lane * 4u;

    for (uint pi = 0u; pi < 4u; ++pi) {
        uint pos = pos_base + pi;
        if (pos >= p.max_seq_len) break;
        if (pos > sh_max_qp) {
            if (lane == 0u) {
                for (uint m = 0u; m < p.M; ++m) {
                    scores_out[(ulong)m * p.max_seq_len + pos] = -INFINITY;
                }
            }
            continue;
        }
        uint lp = pos / p.page_tokens;
        uint po = pos % p.page_tokens;
        uint phys_page = slot_pages[lp];
        device const half* k_ptr = idx_pool + ((((ulong)phys_page * p.num_dsa_layers + p.dsa_layer_idx) * p.page_tokens + po) * 128ul) + d4;
        float4 kv = float4(*reinterpret_cast<device const half4*>(k_ptr));

        for (uint m = 0u; m < p.M; ++m) {
            if (pos > qpos_sh[m]) {
                if (lane == 0u) scores_out[(ulong)m * p.max_seq_len + pos] = -INFINITY;
                continue;
            }
            float4 q0 = float4(*reinterpret_cast<threadgroup const bfloat4*>(&q_sh[m][0][d4]));
            float4 q1 = float4(*reinterpret_cast<threadgroup const bfloat4*>(&q_sh[m][1][d4]));
            float4 q2 = float4(*reinterpret_cast<threadgroup const bfloat4*>(&q_sh[m][2][d4]));
            float4 q3 = float4(*reinterpret_cast<threadgroup const bfloat4*>(&q_sh[m][3][d4]));
            float t0 = max(simd_sum(dot(q0, kv)), 0.0f);
            float t1 = max(simd_sum(dot(q1, kv)), 0.0f);
            float t2 = max(simd_sum(dot(q2, kv)), 0.0f);
            float t3 = max(simd_sum(dot(q3, kv)), 0.0f);
            if (lane == 0u) {
                scores_out[(ulong)m * p.max_seq_len + pos] =
                    fma(t0, w_sh[m][0], fma(t1, w_sh[m][1], fma(t2, w_sh[m][2], t3 * w_sh[m][3])));
            }
        }
    }
}

// Magic Pass #6 32x32 Tiled `simdgroup_matrix<half, 8, 8>` Lightning Indexer for Prefill (`M >= 16`)!
// - Loads each 32x128 FP16 key half-page ONCE into SRAM -> 32x fewer K_idx HBM reads & 40x+ faster at 32K-512K!
// - Early causal skip skips entire strictly-future 32x32 blocks (writes -INFINITY in 1 pass, zero HBM key loads!).
// Precondition (checked on CPU): idx_heads == 4, idx_head_dim == 128, page_tokens == 64, single slot.
// Grid: Threadgroups(((max_seq_len + 31) / 32, (M + 31) / 32, 1), tg=(32, 4, 1))
kernel void dsa_indexer_scores_tiled(
    device const bfloat* q_idx      [[buffer(0)]], // [M, 4, 128]
    device const bfloat* w_idx      [[buffer(1)]], // [M, 4]
    device const half*   idx_pool   [[buffer(2)]], // [pages, num_dsa, 64, 128]
    device const uint*   slot_ids   [[buffer(3)]], // [M] (all share slot_ids[m_base])
    device const uint*   q_pos      [[buffer(4)]], // [M]
    device const uint*   page_table  [[buffer(5)]], // [max_slots, max_pages_per_slot]
    device       float*  scores_out  [[buffer(6)]], // [M, max_seq_len]
    device const uint*   tree_b_flag [[buffer(7)]], // [1] unused on tiled M>=16
    constant IndexerScoreParams& p   [[buffer(8)]],
    uint2 tg_id [[threadgroup_position_in_grid]],
    uint  sg    [[simdgroup_index_in_threadgroup]],
    uint  lane  [[thread_index_in_simdgroup]])
{
    uint pos_base = tg_id.x * 32u;
    uint m_base   = tg_id.y * 32u;
    if (m_base >= p.M || pos_base >= p.max_seq_len) return;

    uint tid = sg * 32u + lane;
    threadgroup uint  sh_qpos[32];
    threadgroup float sh_w[32][4];
    threadgroup uint  sh_max_qp;

    if (tid < 32u) {
        uint gm = m_base + tid;
        uint qp = (gm < p.M) ? q_pos[gm] : 0u;
        sh_qpos[tid] = qp;
        uint mq = simd_max(qp);
        if (tid == 0u) sh_max_qp = mq;
        if (gm < p.M) {
            device const bfloat* wr = w_idx + (ulong)gm * 4ul;
            sh_w[tid][0] = float(wr[0]) * p.weight_scale;
            sh_w[tid][1] = float(wr[1]) * p.weight_scale;
            sh_w[tid][2] = float(wr[2]) * p.weight_scale;
            sh_w[tid][3] = float(wr[3]) * p.weight_scale;
        } else {
            sh_w[tid][0] = 0.0f; sh_w[tid][1] = 0.0f; sh_w[tid][2] = 0.0f; sh_w[tid][3] = 0.0f;
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    // Early causal skip: entire 32x32 block is strictly future (pos_base > max q_pos in block)!
    if (pos_base > sh_max_qp) {
        for (uint idx = tid; idx < 1024u; idx += 128u) {
            uint lr = idx >> 5u;
            uint lc = idx & 31u;
            uint gm = m_base + lr;
            uint gp = pos_base + lc;
            if (gm < p.M && gp < p.max_seq_len) {
                scores_out[(ulong)gm * p.max_seq_len + gp] = -INFINITY;
            }
        }
        return;
    }

    // Stage 32x128 FP16 K_idx half-page ONCE into SRAM (ALWAYS 1 single physical page since page_tokens == 64!)
    threadgroup half k_tile[32][132]; // 8,448 B (padded +4 -> zero bank conflicts!)
    threadgroup half q_tile[32][36];  // 2,304 B
    threadgroup float st[4][64];      // 1,024 B -> total ~12.4 KB SRAM!

    uint slot = slot_ids[m_base];
    uint phys_page = page_table[(ulong)slot * p.max_pages_per_slot + (pos_base >> 6u)];
    uint po_base = pos_base & 63u;
    ulong k_page_base = (((ulong)phys_page * p.num_dsa_layers + p.dsa_layer_idx) * 64ul + po_base) * 128ul;

    uint kr = tid >> 2u;         // 0..31
    uint kc = (tid & 3u) * 4u;   // 0, 4, 8, 12
    bool k_ok = (pos_base + kr) < p.max_seq_len;
    device const half* kp = idx_pool + k_page_base + (ulong)kr * 128ul + kc;
    #pragma unroll
    for (uint s = 0u; s < 8u; ++s) {
        uint col = s * 16u + kc;
        *reinterpret_cast<threadgroup half4*>(&k_tile[kr][col]) = k_ok
            ? *reinterpret_cast<device const half4*>(kp + s * 16u)
            : half4(0.0h);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    uint sg_r = sg >> 1u; // 0..1 (16 queries per SG)
    uint sg_c = sg & 1u;  // 0..1 (16 keys per SG)
    uint qr0 = tid >> 3u;         // 0..15
    uint qc  = (tid & 7u) * 4u;   // 0, 4, ..., 28

    float sum_sc[2][2][2] = {{{0.0f, 0.0f}, {0.0f, 0.0f}}, {{0.0f, 0.0f}, {0.0f, 0.0f}}};
    threadgroup float* sg_st = &st[sg][0];

    #pragma unroll
    for (uint hh = 0u; hh < 4u; ++hh) {
        uint h = 3u - hh;
        simdgroup_matrix<float, 8, 8> acc[2][2];
        acc[0][0] = simdgroup_matrix<float, 8, 8>(0.0f);
        acc[0][1] = simdgroup_matrix<float, 8, 8>(0.0f);
        acc[1][0] = simdgroup_matrix<float, 8, 8>(0.0f);
        acc[1][1] = simdgroup_matrix<float, 8, 8>(0.0f);

        #pragma unroll
        for (uint kb = 0u; kb < 128u; kb += 32u) {
            #pragma unroll
            for (uint pr = 0u; pr < 2u; ++pr) {
                uint lr = qr0 + pr * 16u;
                uint gm = m_base + lr;
                half4 qv = (gm < p.M)
                    ? half4(float4(*reinterpret_cast<device const bfloat4*>(
                          q_idx + ((ulong)gm * 4ul + h) * 128ul + kb + qc)))
                    : half4(0.0h);
                *reinterpret_cast<threadgroup half4*>(&q_tile[lr][qc]) = qv;
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);

            #pragma unroll
            for (uint ks = 0u; ks < 32u; ks += 8u) {
                simdgroup_matrix<half, 8, 8> bm0, bm1, am0, am1;
                simdgroup_load(bm0, &k_tile[sg_c * 16u + 0u][kb + ks], 132, ulong2(0), true);
                simdgroup_load(bm1, &k_tile[sg_c * 16u + 8u][kb + ks], 132, ulong2(0), true);
                simdgroup_load(am0, &q_tile[sg_r * 16u + 0u][ks], 36, ulong2(0), false);
                simdgroup_load(am1, &q_tile[sg_r * 16u + 8u][ks], 36, ulong2(0), false);
                simdgroup_multiply_accumulate(acc[0][0], am0, bm0, acc[0][0]);
                simdgroup_multiply_accumulate(acc[0][1], am0, bm1, acc[0][1]);
                simdgroup_multiply_accumulate(acc[1][0], am1, bm0, acc[1][0]);
                simdgroup_multiply_accumulate(acc[1][1], am1, bm1, acc[1][1]);
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }

        #pragma unroll
        for (uint r = 0u; r < 2u; ++r) {
            #pragma unroll
            for (uint c = 0u; c < 2u; ++c) {
                simdgroup_store(acc[r][c], sg_st, 8);
                simdgroup_barrier(mem_flags::mem_threadgroup);
                #pragma unroll
                for (uint pass = 0u; pass < 2u; ++pass) {
                    uint idx = lane + pass * 32u;
                    uint ri = idx >> 3u;
                    uint lm = sg_r * 16u + r * 8u + ri;
                    sum_sc[r][c][pass] = fma(max(sg_st[idx], 0.0f), sh_w[lm][h], sum_sc[r][c][pass]);
                }
                simdgroup_barrier(mem_flags::mem_threadgroup);
            }
        }
    }

    #pragma unroll
    for (uint r = 0u; r < 2u; ++r) {
        #pragma unroll
        for (uint c = 0u; c < 2u; ++c) {
            #pragma unroll
            for (uint pass = 0u; pass < 2u; ++pass) {
                uint idx = lane + pass * 32u;
                uint ri = idx >> 3u;
                uint ci = idx & 7u;
                uint lm = sg_r * 16u + r * 8u + ri;
                uint lc = sg_c * 16u + c * 8u + ci;
                uint gm = m_base + lm;
                uint gp = pos_base + lc;
                if (gm < p.M && gp < p.max_seq_len) {
                    scores_out[(ulong)gm * p.max_seq_len + gp] = (gp > sh_qpos[lm]) ? -INFINITY : sum_sc[r][c][pass];
                }
            }
        }
    }
}

struct TopKParams {
    uint M;
    uint max_seq_len;
    uint topk; // 2048
};

// Fast 4-pass IEEE-754 Radix-256 Histogram Top-K selector (6 passes vs 27-pass binary search = 4.5x faster!).
// Exact when seq_len <= topk; bit-exact k-th largest IEEE-754 score threshold for seq_len > topk.
inline uint float_to_ordered_u32(float f) {
    if (isnan(f) || f == -INFINITY) return 0u;
    uint u = as_type<uint>(f);
    uint flip = (u & 0x80000000u) ? 0xFFFFFFFFu : 0x80000000u;
    return u ^ flip;
}

kernel void dsa_topk_select(
    device const float* scores   [[buffer(0)]], // [M, max_seq_len]
    device const uint*  q_pos    [[buffer(1)]], // [M]
    device       uint*  topk_out [[buffer(2)]], // [M, topk]
    constant TopKParams& p       [[buffer(3)]],
    uint m     [[threadgroup_position_in_grid]],
    uint tid   [[thread_index_in_threadgroup]],
    uint sg_id [[simdgroup_index_in_threadgroup]],
    uint lane  [[thread_index_in_simdgroup]])
{
    if (m >= p.M || p.topk == 0u) return;
    uint seq_len = min(q_pos[m] + 1u, p.max_seq_len);
    device const float* srow = scores + (ulong)m * p.max_seq_len;
    device uint* out_row = topk_out + (ulong)m * p.topk;

    if (seq_len <= p.topk) {
        for (uint i = tid; i < p.topk; i += 256u) {
            out_row[i] = (i < seq_len) ? i : 0xFFFFFFFFu;
        }
        return;
    }

    threadgroup atomic_uint hist[256];
    threadgroup uint sg_sums[8];
    threadgroup uint chosen_bin;
    threadgroup uint chosen_count;
    threadgroup uint above_count;

    uint prefix = 0u;
    uint mask = 0u;
    uint remaining = p.topk;

    for (uint r = 0u; r < 4u; ++r) {
        uint shift = (3u - r) * 8u;
        atomic_store_explicit(&hist[tid], 0u, memory_order_relaxed);
        threadgroup_barrier(mem_flags::mem_threadgroup);

        // Coalesced per-simdgroup atomic aggregation eliminates 32-way contention on
        // shared exponent bytes during passes 0 and 1 while staying 100% bit-exact.
        uint full_end = seq_len & ~255u;
        for (uint i = tid; i < full_end; i += 256u) {
            uint key = float_to_ordered_u32(srow[i]);
            bool match = ((key & mask) == prefix);
            uint bin = (key >> shift) & 0xFFu;
            if (simd_all(match)) {
                uint b0 = simd_broadcast_first(bin);
                if (simd_all(bin == b0)) {
                    if (lane == 0u) {
                        atomic_fetch_add_explicit(&hist[b0], 32u, memory_order_relaxed);
                    }
                } else {
                    atomic_fetch_add_explicit(&hist[bin], 1u, memory_order_relaxed);
                }
            } else if (match) {
                atomic_fetch_add_explicit(&hist[bin], 1u, memory_order_relaxed);
            }
        }
        for (uint i = full_end + tid; i < seq_len; i += 256u) {
            uint key = float_to_ordered_u32(srow[i]);
            if ((key & mask) == prefix) {
                atomic_fetch_add_explicit(&hist[(key >> shift) & 0xFFu], 1u, memory_order_relaxed);
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        uint rev_bin = 255u - tid;
        uint c = atomic_load_explicit(&hist[rev_bin], memory_order_relaxed);
        uint sg_incl = simd_prefix_inclusive_sum(c);
        if (lane == 31u) sg_sums[sg_id] = sg_incl;
        threadgroup_barrier(mem_flags::mem_threadgroup);

        if (sg_id == 0u) {
            uint v = (lane < 8u) ? sg_sums[lane] : 0u;
            uint ex = simd_prefix_exclusive_sum(v);
            if (lane < 8u) sg_sums[lane] = ex;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        uint incl = sg_sums[sg_id] + sg_incl;
        uint excl = incl - c;
        if (excl < remaining && incl >= remaining) {
            chosen_bin = rev_bin;
            chosen_count = c;
            above_count = excl;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        remaining -= above_count;
        prefix |= (chosen_bin << shift);
        mask |= (0xFFu << shift);
        if (chosen_count == remaining) break;
    }

    // 'remaining' is the number of threshold ties still needed after radix selection.
    // Each SIMD group owns a contiguous range. Prefix sums give every key a
    // deterministic position, including ties, regardless of thread arrival order.
    uint span = ((seq_len + 255u) >> 8u) * 32u;
    uint start = sg_id * span;
    uint end = min(start + span, seq_len);
    uint2 count = uint2(0);
    for (uint i = start + lane; i < end; i += 32u) {
        uint key = float_to_ordered_u32(srow[i]) & mask;
        count += uint2(key > prefix, key == prefix);
    }
    threadgroup uint2 starts[8];
    uint2 total = uint2(simd_sum(count.x), simd_sum(count.y));
    if (lane == 0u) starts[sg_id] = total;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (sg_id == 0u) {
        uint2 size = (lane < 8u) ? starts[lane] : uint2(0);
        uint2 off = uint2(simd_prefix_exclusive_sum(size.x), simd_prefix_exclusive_sum(size.y));
        if (lane < 8u) starts[lane] = off;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    uint2 base = starts[sg_id] + uint2(0u, p.topk - remaining);
    for (uint tile = start; tile < end; tile += 32u) {
        uint i = tile + lane;
        uint key = i < end ? (float_to_ordered_u32(srow[i]) & mask) : 0u;
        uint high = uint(i < end && key > prefix);
        uint tie = uint(i < end && key == prefix);
        uint h = base.x + simd_prefix_exclusive_sum(high);
        uint t = base.y + simd_prefix_exclusive_sum(tie);
        if (high) out_row[h] = i;
        if (tie && t < p.topk) out_row[t] = i;
        base += uint2(simd_sum(high), simd_sum(tie));
    }
}

struct DsaAttnParams {
    uint  M;
    uint  num_heads;          // 16
    uint  head_dim;           // 256
    uint  dsa_layer_idx;
    uint  num_dsa_layers;
    uint  page_tokens;        // 64
    uint  max_pages_per_slot;
    uint  use_topk;           // 0 = dense causal, 1 = sparse top-k
    uint  topk;               // 2048
    float scale;              // 1 / sqrt(256) = 0.0625
    uint  check_tree_b;       // 1 when Constant-B m=3 skips max_pos-1 and max_pos-2
};

// Flash-style online-softmax MQA attention over paged KV cache (dense or sparse top-k).
// Grid: Threadgroups((num_heads, M, 1), tg=(32, 1, 1))
// Each lane owns `head_dim / 32 = 8` dimensions of Q and output accumulator!
kernel void dsa_paged_attention(
    device const bfloat* q_in        [[buffer(0)]], // [M, num_heads, head_dim]
    device const half*   k_pool      [[buffer(1)]],
    device const half*   v_pool      [[buffer(2)]],
    device const uint*   slot_ids    [[buffer(3)]], // [M]
    device const uint*   q_pos       [[buffer(4)]], // [M]
    device const uint*   page_table  [[buffer(5)]], // [max_slots, max_pages_per_slot]
    device const uint*   topk_idx    [[buffer(6)]], // [M, topk] (when use_topk==1)
    device       bfloat* out         [[buffer(7)]], // [M, num_heads, head_dim]
    device const uint*   tree_b_flag [[buffer(8)]], // [1] Constant-B flag
    constant DsaAttnParams& p        [[buffer(9)]],
    uint2 tg_id [[threadgroup_position_in_grid]],
    uint  lane  [[thread_index_in_simdgroup]])
{
    uint h = tg_id.x;
    uint m = tg_id.y;
    if (m >= p.M || h >= p.num_heads) return;

    uint slot = slot_ids[m];
    uint max_pos = q_pos[m];
    bool mask_b = (p.check_tree_b != 0u && m == 3u && tree_b_flag[0] != 0u);
    uint D = p.head_dim;
    device const bfloat* q_ptr = q_in + ((ulong)m * p.num_heads + h) * D;
    uint count = (p.use_topk != 0u) ? p.topk : (max_pos + 1u);
    device const uint* row_topk = topk_idx + (ulong)m * p.topk;
    device const uint* slot_pages = page_table + (ulong)slot * p.max_pages_per_slot;

    // Zero-spill vectorized half4 fast path for NemoChonk-Nano (head_dim == 256 -> 8 elems/lane = 2 float4s)!
    if (D == 256u) {
        uint d_off = lane * 8u;
        float4 q0 = float4(*reinterpret_cast<device const bfloat4*>(q_ptr + d_off));
        float4 q1 = float4(*reinterpret_cast<device const bfloat4*>(q_ptr + d_off + 4u));
        float4 o0 = float4(0.0f);
        float4 o1 = float4(0.0f);
        float m_max = -INFINITY;
        float l_sum = 0.0f;

        for (uint step = 0u; step < count; ++step) {
            uint pos = (p.use_topk != 0u) ? row_topk[step] : step;
            if (pos == 0xFFFFFFFFu || pos > max_pos || (mask_b && (pos + 1u == max_pos || pos + 2u == max_pos))) continue;

            uint lp = pos / p.page_tokens;
            uint po = pos % p.page_tokens;
            uint phys = slot_pages[lp];
            ulong kv_base = (((ulong)phys * p.num_dsa_layers + p.dsa_layer_idx) * p.page_tokens + po) * 256ul + d_off;

            float4 k0 = float4(*reinterpret_cast<device const half4*>(k_pool + kv_base));
            float4 k1 = float4(*reinterpret_cast<device const half4*>(k_pool + kv_base + 4u));
            float score = simd_sum(dot(q0, k0) + dot(q1, k1)) * p.scale;

            float new_max = max(m_max, score);
            float alpha = (m_max == -INFINITY) ? 0.0f : exp(m_max - new_max);
            float beta = exp(score - new_max);
            l_sum = l_sum * alpha + beta;

            float4 v0 = float4(*reinterpret_cast<device const half4*>(v_pool + kv_base));
            float4 v1 = float4(*reinterpret_cast<device const half4*>(v_pool + kv_base + 4u));
            o0 = fma(beta, v0, o0 * alpha);
            o1 = fma(beta, v1, o1 * alpha);
            m_max = new_max;
        }

        float inv_l = (l_sum > 0.0f) ? (1.0f / l_sum) : 0.0f;
        device bfloat* o_ptr = out + ((ulong)m * p.num_heads + h) * 256ul + d_off;
        *reinterpret_cast<device bfloat4*>(o_ptr)      = bfloat4(o0 * inv_l);
        *reinterpret_cast<device bfloat4*>(o_ptr + 4u) = bfloat4(o1 * inv_l);
        return;
    }

    uint n_per_t = D >> 5u; // generic fallback for D != 256
    float q_reg[8];
    float o_reg[8];
    for (uint i = 0u; i < n_per_t; ++i) {
        q_reg[i] = float(q_ptr[lane + i * 32u]);
        o_reg[i] = 0.0f;
    }

    float m_max = -INFINITY;
    float l_sum = 0.0f;

    for (uint step = 0u; step < count; ++step) {
        uint pos = (p.use_topk != 0u) ? row_topk[step] : step;
        if (pos == 0xFFFFFFFFu || pos > max_pos || (mask_b && (pos + 1u == max_pos || pos + 2u == max_pos))) continue;

        uint lp = pos / p.page_tokens;
        uint po = pos % p.page_tokens;
        uint phys = slot_pages[lp];
        ulong kv_base = (((ulong)phys * p.num_dsa_layers + p.dsa_layer_idx) * p.page_tokens + po) * D;

        float qk = 0.0f;
        for (uint i = 0u; i < n_per_t; ++i) {
            qk = fma(q_reg[i], float(k_pool[kv_base + lane + i * 32u]), qk);
        }
        float score = simd_sum(qk) * p.scale;

        float new_max = max(m_max, score);
        float alpha = (m_max == -INFINITY) ? 0.0f : exp(m_max - new_max);
        float beta = exp(score - new_max);
        l_sum = l_sum * alpha + beta;
        for (uint i = 0u; i < n_per_t; ++i) {
            o_reg[i] = fma(beta, float(v_pool[kv_base + lane + i * 32u]), o_reg[i] * alpha);
        }
        m_max = new_max;
    }

    float inv_l = (l_sum > 0.0f) ? (1.0f / l_sum) : 0.0f;
    device bfloat* o_ptr = out + ((ulong)m * p.num_heads + h) * D;
    for (uint i = 0u; i < n_per_t; ++i) {
        o_ptr[lane + i * 32u] = bfloat(o_reg[i] * inv_l);
    }
}

// 2-Head-per-SG MQA Decode Paged Attention (`head_dim == 256`, `num_heads % 2 == 0`):
// HALVES KV HBM traffic on decode & 4-lane/8-lane batching while saturating 40 cores with ZERO barriers!
// Grid: Threadgroups((num_heads / 2, M, 1), tg=(32, 1, 1))
kernel void dsa_paged_attention_mqa2(
    device const bfloat* q_in        [[buffer(0)]],
    device const half*   k_pool      [[buffer(1)]],
    device const half*   v_pool      [[buffer(2)]],
    device const uint*   slot_ids    [[buffer(3)]],
    device const uint*   q_pos       [[buffer(4)]],
    device const uint*   page_table  [[buffer(5)]],
    device const uint*   topk_idx    [[buffer(6)]],
    device       bfloat* out         [[buffer(7)]],
    device const uint*   tree_b_flag [[buffer(8)]],
    constant DsaAttnParams& p        [[buffer(9)]],
    uint2 tg_id [[threadgroup_position_in_grid]],
    uint  lane  [[thread_index_in_simdgroup]])
{
    uint h0 = tg_id.x * 2u;
    uint m = tg_id.y;
    if (m >= p.M || h0 >= p.num_heads) return;

    uint slot = slot_ids[m];
    uint max_pos = q_pos[m];
    bool mask_b = (p.check_tree_b != 0u && m == 3u && tree_b_flag[0] != 0u);
    uint count = (p.use_topk != 0u) ? p.topk : (max_pos + 1u);
    device const uint* row_topk = topk_idx + (ulong)m * p.topk;
    device const uint* slot_pages = page_table + (ulong)slot * p.max_pages_per_slot;

    uint d_off = lane * 8u;
    device const bfloat* q0_ptr = q_in + ((ulong)m * p.num_heads + h0) * 256ul + d_off;
    device const bfloat* q1_ptr = q0_ptr + 256ul;
    float qscale = p.scale * 1.4426950408889634f; // pre-scale for single-instruction exp2()!
    float4 q00 = float4(*reinterpret_cast<device const bfloat4*>(q0_ptr)) * qscale;
    float4 q01 = float4(*reinterpret_cast<device const bfloat4*>(q0_ptr + 4u)) * qscale;
    float4 q10 = float4(*reinterpret_cast<device const bfloat4*>(q1_ptr)) * qscale;
    float4 q11 = float4(*reinterpret_cast<device const bfloat4*>(q1_ptr + 4u)) * qscale;

    float4 o00 = float4(0.0f), o01 = float4(0.0f);
    float4 o10 = float4(0.0f), o11 = float4(0.0f);
    float m0 = -INFINITY, l0 = 0.0f;
    float m1 = -INFINITY, l1 = 0.0f;

    for (uint step = 0u; step < count; ++step) {
        uint pos = (p.use_topk != 0u) ? row_topk[step] : step;
        if (pos == 0xFFFFFFFFu || pos > max_pos || (mask_b && (pos + 1u == max_pos || pos + 2u == max_pos))) continue;

        uint lp = pos / p.page_tokens;
        uint po = pos % p.page_tokens;
        uint phys = slot_pages[lp];
        ulong kv_base = (((ulong)phys * p.num_dsa_layers + p.dsa_layer_idx) * p.page_tokens + po) * 256ul + d_off;

        float4 k0 = float4(*reinterpret_cast<device const half4*>(k_pool + kv_base));
        float4 k1 = float4(*reinterpret_cast<device const half4*>(k_pool + kv_base + 4u));
        float s0 = simd_sum(dot(q00, k0) + dot(q01, k1));
        float s1 = simd_sum(dot(q10, k0) + dot(q11, k1));

        float4 v0 = float4(*reinterpret_cast<device const half4*>(v_pool + kv_base));
        float4 v1 = float4(*reinterpret_cast<device const half4*>(v_pool + kv_base + 4u));

        float nm0 = max(m0, s0);
        float a0 = (m0 == -INFINITY) ? 0.0f : exp2(m0 - nm0);
        float b0 = exp2(s0 - nm0);
        l0 = l0 * a0 + b0;
        o00 = fma(b0, v0, o00 * a0);
        o01 = fma(b0, v1, o01 * a0);
        m0 = nm0;

        float nm1 = max(m1, s1);
        float a1 = (m1 == -INFINITY) ? 0.0f : exp2(m1 - nm1);
        float b1 = exp2(s1 - nm1);
        l1 = l1 * a1 + b1;
        o10 = fma(b1, v0, o10 * a1);
        o11 = fma(b1, v1, o11 * a1);
        m1 = nm1;
    }

    float il0 = (l0 > 0.0f) ? (1.0f / l0) : 0.0f;
    float il1 = (l1 > 0.0f) ? (1.0f / l1) : 0.0f;
    device bfloat* o0_ptr = out + ((ulong)m * p.num_heads + h0) * 256ul + d_off;
    device bfloat* o1_ptr = o0_ptr + 256ul;
    *reinterpret_cast<device bfloat4*>(o0_ptr)      = bfloat4(o00 * il0);
    *reinterpret_cast<device bfloat4*>(o0_ptr + 4u) = bfloat4(o01 * il0);
    *reinterpret_cast<device bfloat4*>(o1_ptr)      = bfloat4(o10 * il1);
    *reinterpret_cast<device bfloat4*>(o1_ptr + 4u) = bfloat4(o11 * il1);
}

// 4-Head-per-SG Barrier-Free MQA Paged Attention (`head_dim == 256`, `num_heads % 4 == 0`, `M >= 16`)!
// 4x LESS KV HBM traffic than 1-head, 2x LESS than mqa2, ZERO threadgroup barriers & ZERO SRAM!
// At M=256 launches 1,024 32-thread TGs (25.6 waves across 40 Apple9 cores = 100% saturation!).
// Grid: Threadgroups((num_heads / 4, M, 1), tg=(32, 1, 1))
kernel void dsa_paged_attention_mqa4(
    device const bfloat* q_in        [[buffer(0)]],
    device const half*   k_pool      [[buffer(1)]],
    device const half*   v_pool      [[buffer(2)]],
    device const uint*   slot_ids    [[buffer(3)]],
    device const uint*   q_pos       [[buffer(4)]],
    device const uint*   page_table  [[buffer(5)]],
    device const uint*   topk_idx    [[buffer(6)]],
    device       bfloat* out         [[buffer(7)]],
    device const uint*   tree_b_flag [[buffer(8)]],
    constant DsaAttnParams& p        [[buffer(9)]],
    uint2 tg_id [[threadgroup_position_in_grid]],
    uint  lane  [[thread_index_in_simdgroup]])
{
    uint h0 = tg_id.x * 4u;
    uint m = tg_id.y;
    if (m >= p.M || h0 >= p.num_heads) return;

    uint slot = slot_ids[m];
    uint max_pos = q_pos[m];
    uint count = (p.use_topk != 0u) ? p.topk : (max_pos + 1u);
    device const uint* row_topk = topk_idx + (ulong)m * p.topk;
    device const uint* slot_pages = page_table + (ulong)slot * p.max_pages_per_slot;

    uint d_off = lane * 8u;
    device const bfloat* qp = q_in + ((ulong)m * p.num_heads + h0) * 256ul + d_off;
    float qscale = p.scale * 1.4426950408889634f; // pre-scale for single-instruction exp2()!
    float4 q00 = float4(*reinterpret_cast<device const bfloat4*>(qp)) * qscale;
    float4 q01 = float4(*reinterpret_cast<device const bfloat4*>(qp + 4u)) * qscale;
    float4 q10 = float4(*reinterpret_cast<device const bfloat4*>(qp + 256u)) * qscale;
    float4 q11 = float4(*reinterpret_cast<device const bfloat4*>(qp + 260u)) * qscale;
    float4 q20 = float4(*reinterpret_cast<device const bfloat4*>(qp + 512u)) * qscale;
    float4 q21 = float4(*reinterpret_cast<device const bfloat4*>(qp + 516u)) * qscale;
    float4 q30 = float4(*reinterpret_cast<device const bfloat4*>(qp + 768u)) * qscale;
    float4 q31 = float4(*reinterpret_cast<device const bfloat4*>(qp + 772u)) * qscale;

    float4 o00 = float4(0.0f), o01 = float4(0.0f);
    float4 o10 = float4(0.0f), o11 = float4(0.0f);
    float4 o20 = float4(0.0f), o21 = float4(0.0f);
    float4 o30 = float4(0.0f), o31 = float4(0.0f);
    float m0 = -INFINITY, l0 = 0.0f;
    float m1 = -INFINITY, l1 = 0.0f;
    float m2 = -INFINITY, l2 = 0.0f;
    float m3 = -INFINITY, l3 = 0.0f;

    for (uint step = 0u; step < count; ++step) {
        uint pos = (p.use_topk != 0u) ? row_topk[step] : step;
        if (pos == 0xFFFFFFFFu || pos > max_pos) continue;

        uint lp = pos / p.page_tokens;
        uint po = pos % p.page_tokens;
        uint phys = slot_pages[lp];
        ulong kv_base = (((ulong)phys * p.num_dsa_layers + p.dsa_layer_idx) * p.page_tokens + po) * 256ul + d_off;

        float4 k0 = float4(*reinterpret_cast<device const half4*>(k_pool + kv_base));
        float4 k1 = float4(*reinterpret_cast<device const half4*>(k_pool + kv_base + 4u));
        float s0 = simd_sum(dot(q00, k0) + dot(q01, k1));
        float s1 = simd_sum(dot(q10, k0) + dot(q11, k1));
        float s2 = simd_sum(dot(q20, k0) + dot(q21, k1));
        float s3 = simd_sum(dot(q30, k0) + dot(q31, k1));

        float4 v0 = float4(*reinterpret_cast<device const half4*>(v_pool + kv_base));
        float4 v1 = float4(*reinterpret_cast<device const half4*>(v_pool + kv_base + 4u));

        {
            float nm = max(m0, s0);
            float a = (m0 == -INFINITY) ? 0.0f : exp2(m0 - nm);
            float b = exp2(s0 - nm);
            l0 = l0 * a + b;
            o00 = fma(b, v0, o00 * a);
            o01 = fma(b, v1, o01 * a);
            m0 = nm;
        }
        {
            float nm = max(m1, s1);
            float a = (m1 == -INFINITY) ? 0.0f : exp2(m1 - nm);
            float b = exp2(s1 - nm);
            l1 = l1 * a + b;
            o10 = fma(b, v0, o10 * a);
            o11 = fma(b, v1, o11 * a);
            m1 = nm;
        }
        {
            float nm = max(m2, s2);
            float a = (m2 == -INFINITY) ? 0.0f : exp2(m2 - nm);
            float b = exp2(s2 - nm);
            l2 = l2 * a + b;
            o20 = fma(b, v0, o20 * a);
            o21 = fma(b, v1, o21 * a);
            m2 = nm;
        }
        {
            float nm = max(m3, s3);
            float a = (m3 == -INFINITY) ? 0.0f : exp2(m3 - nm);
            float b = exp2(s3 - nm);
            l3 = l3 * a + b;
            o30 = fma(b, v0, o30 * a);
            o31 = fma(b, v1, o31 * a);
            m3 = nm;
        }
    }

    float il0 = (l0 > 0.0f) ? (1.0f / l0) : 0.0f;
    float il1 = (l1 > 0.0f) ? (1.0f / l1) : 0.0f;
    float il2 = (l2 > 0.0f) ? (1.0f / l2) : 0.0f;
    float il3 = (l3 > 0.0f) ? (1.0f / l3) : 0.0f;
    device bfloat* op = out + ((ulong)m * p.num_heads + h0) * 256ul + d_off;
    *reinterpret_cast<device bfloat4*>(op)        = bfloat4(o00 * il0);
    *reinterpret_cast<device bfloat4*>(op + 4u)   = bfloat4(o01 * il0);
    *reinterpret_cast<device bfloat4*>(op + 256u) = bfloat4(o10 * il1);
    *reinterpret_cast<device bfloat4*>(op + 260u) = bfloat4(o11 * il1);
    *reinterpret_cast<device bfloat4*>(op + 512u) = bfloat4(o20 * il2);
    *reinterpret_cast<device bfloat4*>(op + 516u) = bfloat4(o21 * il2);
    *reinterpret_cast<device bfloat4*>(op + 768u) = bfloat4(o30 * il3);
    *reinterpret_cast<device bfloat4*>(op + 772u) = bfloat4(o31 * il3);
}

// 16-Head Cooperative-Tile MQA Paged Attention (`head_dim == 256`, `num_heads == 16`, `M >= 16`):
// 4 simdgroups x 4 heads/SG = ALL 16 MQA heads for query token `m` in ONE TG!
// Cooperatively stages 4 KV positions into 4 KB SRAM (`k_sh[4][256]`, `v_sh[4][256]`) ->
// 4x LESS KV HBM/L2 traffic than `mqa4` + single-instruction `exp2()` online softmax!
// Grid: Threadgroups((1, M, 1), tg=(32, 4, 1))
kernel void dsa_paged_attention_mqa16(
    device const bfloat* q_in        [[buffer(0)]],
    device const half*   k_pool      [[buffer(1)]],
    device const half*   v_pool      [[buffer(2)]],
    device const uint*   slot_ids    [[buffer(3)]],
    device const uint*   q_pos       [[buffer(4)]],
    device const uint*   page_table  [[buffer(5)]],
    device const uint*   topk_idx    [[buffer(6)]],
    device       bfloat* out         [[buffer(7)]],
    device const uint*   tree_b_flag [[buffer(8)]],
    constant DsaAttnParams& p        [[buffer(9)]],
    uint2 tg_id [[threadgroup_position_in_grid]],
    uint  sg_id [[simdgroup_index_in_threadgroup]],
    uint  lane  [[thread_index_in_simdgroup]])
{
    uint m = tg_id.y;
    if (m >= p.M) return;

    uint h0 = sg_id * 4u;
    uint slot = slot_ids[m];
    uint max_pos = q_pos[m];
    uint count = (p.use_topk != 0u) ? p.topk : (max_pos + 1u);
    device const uint* row_topk = topk_idx + (ulong)m * p.topk;
    device const uint* slot_pages = page_table + (ulong)slot * p.max_pages_per_slot;

    uint d_off = lane * 8u;
    device const bfloat* qp = q_in + ((ulong)m * p.num_heads + h0) * 256ul + d_off;
    float qscale = p.scale * 1.4426950408889634f;
    float4 q00 = float4(*reinterpret_cast<device const bfloat4*>(qp)) * qscale;
    float4 q01 = float4(*reinterpret_cast<device const bfloat4*>(qp + 4u)) * qscale;
    float4 q10 = float4(*reinterpret_cast<device const bfloat4*>(qp + 256u)) * qscale;
    float4 q11 = float4(*reinterpret_cast<device const bfloat4*>(qp + 260u)) * qscale;
    float4 q20 = float4(*reinterpret_cast<device const bfloat4*>(qp + 512u)) * qscale;
    float4 q21 = float4(*reinterpret_cast<device const bfloat4*>(qp + 516u)) * qscale;
    float4 q30 = float4(*reinterpret_cast<device const bfloat4*>(qp + 768u)) * qscale;
    float4 q31 = float4(*reinterpret_cast<device const bfloat4*>(qp + 772u)) * qscale;

    float4 o00 = float4(0.0f), o01 = float4(0.0f);
    float4 o10 = float4(0.0f), o11 = float4(0.0f);
    float4 o20 = float4(0.0f), o21 = float4(0.0f);
    float4 o30 = float4(0.0f), o31 = float4(0.0f);
    float m0 = -INFINITY, l0 = 0.0f;
    float m1 = -INFINITY, l1 = 0.0f;
    float m2 = -INFINITY, l2 = 0.0f;
    float m3 = -INFINITY, l3 = 0.0f;

    threadgroup half k_sh[4][256];
    threadgroup half v_sh[4][256];
    threadgroup uint pos_valid[4];

    for (uint step = 0u; step < count; step += 4u) {
        uint s = step + sg_id;
        bool ok = false;
        if (s < count) {
            uint pos = (p.use_topk != 0u) ? row_topk[s] : s;
            if (pos != 0xFFFFFFFFu && pos <= max_pos) {
                ok = true;
                uint lp = pos / p.page_tokens;
                uint po = pos % p.page_tokens;
                uint phys = slot_pages[lp];
                ulong kv_base = (((ulong)phys * p.num_dsa_layers + p.dsa_layer_idx) * p.page_tokens + po) * 256ul + d_off;
                *reinterpret_cast<threadgroup half4*>(&k_sh[sg_id][d_off])      = *reinterpret_cast<device const half4*>(k_pool + kv_base);
                *reinterpret_cast<threadgroup half4*>(&k_sh[sg_id][d_off + 4u]) = *reinterpret_cast<device const half4*>(k_pool + kv_base + 4u);
                *reinterpret_cast<threadgroup half4*>(&v_sh[sg_id][d_off])      = *reinterpret_cast<device const half4*>(v_pool + kv_base);
                *reinterpret_cast<threadgroup half4*>(&v_sh[sg_id][d_off + 4u]) = *reinterpret_cast<device const half4*>(v_pool + kv_base + 4u);
            }
        }
        if (lane == 0u) pos_valid[sg_id] = ok ? 1u : 0u;
        threadgroup_barrier(mem_flags::mem_threadgroup);

        #pragma unroll
        for (uint ti = 0u; ti < 4u; ++ti) {
            if (pos_valid[ti] == 0u) continue;
            float4 k0 = float4(*reinterpret_cast<threadgroup const half4*>(&k_sh[ti][d_off]));
            float4 k1 = float4(*reinterpret_cast<threadgroup const half4*>(&k_sh[ti][d_off + 4u]));
            float s0 = simd_sum(dot(q00, k0) + dot(q01, k1));
            float s1 = simd_sum(dot(q10, k0) + dot(q11, k1));
            float s2 = simd_sum(dot(q20, k0) + dot(q21, k1));
            float s3 = simd_sum(dot(q30, k0) + dot(q31, k1));

            float4 v0 = float4(*reinterpret_cast<threadgroup const half4*>(&v_sh[ti][d_off]));
            float4 v1 = float4(*reinterpret_cast<threadgroup const half4*>(&v_sh[ti][d_off + 4u]));

            {
                float nm = max(m0, s0);
                float a = (m0 == -INFINITY) ? 0.0f : exp2(m0 - nm);
                float b = exp2(s0 - nm);
                l0 = l0 * a + b;
                o00 = fma(b, v0, o00 * a);
                o01 = fma(b, v1, o01 * a);
                m0 = nm;
            }
            {
                float nm = max(m1, s1);
                float a = (m1 == -INFINITY) ? 0.0f : exp2(m1 - nm);
                float b = exp2(s1 - nm);
                l1 = l1 * a + b;
                o10 = fma(b, v0, o10 * a);
                o11 = fma(b, v1, o11 * a);
                m1 = nm;
            }
            {
                float nm = max(m2, s2);
                float a = (m2 == -INFINITY) ? 0.0f : exp2(m2 - nm);
                float b = exp2(s2 - nm);
                l2 = l2 * a + b;
                o20 = fma(b, v0, o20 * a);
                o21 = fma(b, v1, o21 * a);
                m2 = nm;
            }
            {
                float nm = max(m3, s3);
                float a = (m3 == -INFINITY) ? 0.0f : exp2(m3 - nm);
                float b = exp2(s3 - nm);
                l3 = l3 * a + b;
                o30 = fma(b, v0, o30 * a);
                o31 = fma(b, v1, o31 * a);
                m3 = nm;
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    float il0 = (l0 > 0.0f) ? (1.0f / l0) : 0.0f;
    float il1 = (l1 > 0.0f) ? (1.0f / l1) : 0.0f;
    float il2 = (l2 > 0.0f) ? (1.0f / l2) : 0.0f;
    float il3 = (l3 > 0.0f) ? (1.0f / l3) : 0.0f;
    device bfloat* op = out + ((ulong)m * p.num_heads + h0) * 256ul + d_off;
    *reinterpret_cast<device bfloat4*>(op)        = bfloat4(o00 * il0);
    *reinterpret_cast<device bfloat4*>(op + 4u)   = bfloat4(o01 * il0);
    *reinterpret_cast<device bfloat4*>(op + 256u) = bfloat4(o10 * il1);
    *reinterpret_cast<device bfloat4*>(op + 260u) = bfloat4(o11 * il1);
    *reinterpret_cast<device bfloat4*>(op + 512u) = bfloat4(o20 * il2);
    *reinterpret_cast<device bfloat4*>(op + 516u) = bfloat4(o21 * il2);
    *reinterpret_cast<device bfloat4*>(op + 768u) = bfloat4(o30 * il3);
    *reinterpret_cast<device bfloat4*>(op + 772u) = bfloat4(o31 * il3);
}

// Magic Pass #6 Hardware `simdgroup_matrix<half, 8, 8>` FlashAttention for MQA-16 (`head_dim=256`, `M >= 16`)!
// Block-16 keys/step: 4 SGs compute `[head_group 0..1] x [key_half 0..1]` for full `dk=0..256` (ZERO split-K sum!),
// 16x fewer O rescalings, 2x fewer barriers, and direct register epilogue!
// Grid: Threadgroups((1, M, 1), tg=(32, 4, 1))
kernel void dsa_paged_attention_mqa16_flash(
    device const bfloat* q_in        [[buffer(0)]],
    device const half*   k_pool      [[buffer(1)]],
    device const half*   v_pool      [[buffer(2)]],
    device const uint*   slot_ids    [[buffer(3)]],
    device const uint*   q_pos       [[buffer(4)]],
    device const uint*   page_table  [[buffer(5)]],
    device const uint*   topk_idx    [[buffer(6)]],
    device       bfloat* out         [[buffer(7)]],
    device const uint*   tree_b_flag [[buffer(8)]],
    constant DsaAttnParams& p        [[buffer(9)]],
    uint2 tg_id [[threadgroup_position_in_grid]],
    uint  sg_id [[simdgroup_index_in_threadgroup]],
    uint  lane  [[thread_index_in_simdgroup]])
{
    uint m = tg_id.y;
    if (m >= p.M) return;

    uint tid = sg_id * 32u + lane;
    uint slot = slot_ids[m];
    uint max_pos = q_pos[m];
    uint count = (p.use_topk != 0u) ? p.topk : (max_pos + 1u);
    device const uint* row_topk = topk_idx + (ulong)m * p.topk;
    device const uint* slot_pages = page_table + (ulong)slot * p.max_pages_per_slot;

    // 18.1 KB total SRAM: Q[16,260] + KV[16,260] + P[16,20] + ST[16,16]
    threadgroup half  q_sh[16][260];  // 8,320 B (pre-scaled Q in FP16, loaded ONCE!)
    threadgroup half  kv_sh[16][260]; // 8,320 B (reused for K then V per 16-key tile!)
    threadgroup half  p_sh[16][20];   //   640 B (softmax weights P[16, 16])
    threadgroup float st[16][16];     // 1,024 B (direct QK^T[16, 16] scores!)
    threadgroup float sh_m[16];
    threadgroup float sh_l[16];
    threadgroup float sh_alpha[16];
    threadgroup uint  pos_valid[16];

    // Stage Q[16, 256] * (scale / ln(2)) into q_sh ONCE!
    float qscale = p.scale * 1.4426950408889634f;
    uint qr = tid >> 3u;         // 0..15 (head)
    uint qc = (tid & 7u) * 4u;   // 0, 4, ..., 28 (8 threads/row = 32 elems/pass x 8 passes)
    device const bfloat* q_row = q_in + ((ulong)m * 16ul + qr) * 256ul + qc;
    #pragma unroll
    for (uint s = 0u; s < 8u; ++s) {
        uint col = s * 32u + qc;
        half4 qv = half4(float4(*reinterpret_cast<device const bfloat4*>(q_row + s * 32u)) * qscale);
        *reinterpret_cast<threadgroup half4*>(&q_sh[qr][col]) = qv;
    }
    if (tid < 16u) {
        sh_m[tid] = -INFINITY;
        sh_l[tid] = 0.0f;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    simdgroup_matrix<float, 8, 8> acc_o[2][8];
    #pragma unroll
    for (uint hr = 0u; hr < 2u; ++hr)
        #pragma unroll
        for (uint dc = 0u; dc < 8u; ++dc)
            acc_o[hr][dc] = simdgroup_matrix<float, 8, 8>(0.0f);

    uint qid = lane >> 2u;
    uint fm  = (qid & 4u) | ((lane >> 1u) & 3u);         // row 0..7 in 8x8 tile
    uint fn  = ((qid & 2u) << 1u) | ((lane & 1u) << 1u); // col {0,2,4,6} in 8x8 tile

    uint sg_h = sg_id >> 1u; // 0: heads 0..7, 1: heads 8..15
    uint sg_k = sg_id & 1u;  // 0: keys 0..7,  1: keys 8..15

    for (uint step = 0u; step < count; step += 16u) {
        // 1. Load 16 K vectors into kv_sh[16][260] (16 rows x 8 threads/row x 8 passes = coalesced half4!)
        uint s_idx = step + qr;
        uint pos = (s_idx < count) ? ((p.use_topk != 0u) ? row_topk[s_idx] : s_idx) : 0xFFFFFFFFu;
        bool ok = (pos != 0xFFFFFFFFu && pos <= max_pos);
        if ((tid & 7u) == 0u) pos_valid[qr] = ok ? 1u : 0u;
        ulong kv_base = 0ul;
        if (ok) {
            uint lp = pos / p.page_tokens;
            uint po = pos % p.page_tokens;
            uint phys = slot_pages[lp];
            kv_base = (((ulong)phys * p.num_dsa_layers + p.dsa_layer_idx) * p.page_tokens + po) * 256ul + qc;
        }
        #pragma unroll
        for (uint ps = 0u; ps < 8u; ++ps) {
            uint col = ps * 32u + qc;
            *reinterpret_cast<threadgroup half4*>(&kv_sh[qr][col]) = ok
                ? *reinterpret_cast<device const half4*>(k_pool + kv_base + ps * 32u)
                : half4(0.0h);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        // 2. QK^T[16, 16] via hardware `simdgroup_matrix<half, 8, 8>` (full dk=0..256, ZERO split-K!)
        simdgroup_matrix<float, 8, 8> qk(0.0f);
        #pragma unroll
        for (uint dk = 0u; dk < 256u; dk += 8u) {
            simdgroup_matrix<half, 8, 8> am, bm;
            simdgroup_load(am, &q_sh[sg_h * 8u][dk], 260, ulong2(0), false);
            simdgroup_load(bm, &kv_sh[sg_k * 8u][dk], 260, ulong2(0), true);
            simdgroup_multiply_accumulate(qk, am, bm, qk);
        }
        simdgroup_store(qk, &st[sg_h * 8u][sg_k * 8u], 16);
        threadgroup_barrier(mem_flags::mem_threadgroup);

        // 3. Block-16 online softmax (16 threads) + OVERLAPPED load of 16 V vectors into kv_sh!
        if (tid < 16u) {
            uint h = tid;
            float sc[16];
            float bmax = -INFINITY;
            #pragma unroll
            for (uint k = 0u; k < 16u; ++k) {
                if (pos_valid[k] != 0u) {
                    float v = st[h][k];
                    sc[k] = v;
                    bmax = max(bmax, v);
                } else {
                    sc[k] = -INFINITY;
                }
            }
            float m_old = sh_m[h];
            float m_new = max(m_old, bmax);
            float alpha = (m_old == -INFINITY || m_new == -INFINITY) ? 0.0f : exp2(m_old - m_new);
            float l_add = 0.0f;
            #pragma unroll
            for (uint k = 0u; k < 16u; ++k) {
                float w = (pos_valid[k] != 0u && m_new != -INFINITY) ? exp2(sc[k] - m_new) : 0.0f;
                p_sh[h][k] = half(w);
                l_add += w;
            }
            sh_m[h] = m_new;
            sh_l[h] = sh_l[h] * alpha + l_add;
            sh_alpha[h] = alpha;
        }
        #pragma unroll
        for (uint ps = 0u; ps < 8u; ++ps) {
            uint col = ps * 32u + qc;
            *reinterpret_cast<threadgroup half4*>(&kv_sh[qr][col]) = ok
                ? *reinterpret_cast<device const half4*>(v_pool + kv_base + ps * 32u)
                : half4(0.0h);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        // 4. Rescale O ONCE per 16 keys + `O += P[16, 16] @ V[16, 256]` via hardware matrix units!
        float a0 = sh_alpha[fm];
        float a1 = sh_alpha[8u + fm];
        simdgroup_matrix<half, 8, 8> pm00, pm01, pm10, pm11;
        simdgroup_load(pm00, &p_sh[0][0], 20, ulong2(0), false);
        simdgroup_load(pm01, &p_sh[0][8], 20, ulong2(0), false);
        simdgroup_load(pm10, &p_sh[8][0], 20, ulong2(0), false);
        simdgroup_load(pm11, &p_sh[8][8], 20, ulong2(0), false);
        uint d_sg = sg_id * 64u;
        #pragma unroll
        for (uint dc = 0u; dc < 8u; ++dc) {
            simdgroup_matrix<half, 8, 8> vm0, vm1;
            simdgroup_load(vm0, &kv_sh[0][d_sg + dc * 8u], 260, ulong2(0), false);
            simdgroup_load(vm1, &kv_sh[8][d_sg + dc * 8u], 260, ulong2(0), false);
            acc_o[0][dc].thread_elements()[0] *= a0;
            acc_o[0][dc].thread_elements()[1] *= a0;
            simdgroup_multiply_accumulate(acc_o[0][dc], pm00, vm0, acc_o[0][dc]);
            simdgroup_multiply_accumulate(acc_o[0][dc], pm01, vm1, acc_o[0][dc]);
            acc_o[1][dc].thread_elements()[0] *= a1;
            acc_o[1][dc].thread_elements()[1] *= a1;
            simdgroup_multiply_accumulate(acc_o[1][dc], pm10, vm0, acc_o[1][dc]);
            simdgroup_multiply_accumulate(acc_o[1][dc], pm11, vm1, acc_o[1][dc]);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    // 5. Direct register epilogue (ZERO SRAM, ZERO barriers!): normalize by 1/l and store BF16!
    float inv_l0 = (sh_l[fm] > 0.0f) ? (1.0f / sh_l[fm]) : 0.0f;
    float inv_l1 = (sh_l[8u + fm] > 0.0f) ? (1.0f / sh_l[8u + fm]) : 0.0f;
    device bfloat* o0_row = out + ((ulong)m * 16ul + fm) * 256ul;
    device bfloat* o1_row = out + ((ulong)m * 16ul + 8ul + fm) * 256ul;
    uint d_sg = sg_id * 64u;
    #pragma unroll
    for (uint dc = 0u; dc < 8u; ++dc) {
        uint c = d_sg + dc * 8u + fn;
        o0_row[c]      = bfloat(acc_o[0][dc].thread_elements()[0] * inv_l0);
        o0_row[c + 1u] = bfloat(acc_o[0][dc].thread_elements()[1] * inv_l0);
        o1_row[c]      = bfloat(acc_o[1][dc].thread_elements()[0] * inv_l1);
        o1_row[c + 1u] = bfloat(acc_o[1][dc].thread_elements()[1] * inv_l1);
    }
}

struct DsaAttnTreeParams {
    uint  slot;
    uint  base_pos;           // number of prefix tokens before the tree
    uint  num_nodes;          // 1..=8
    uint  num_heads;          // 16
    uint  head_dim;           // 256
    uint  dsa_layer_idx;
    uint  num_dsa_layers;
    uint  page_tokens;        // 64
    uint  max_pages_per_slot;
    uint  use_topk;           // 1 if base_pos > topk
    uint  topk;               // 2048
    float scale;              // 1 / sqrt(256)
};

// Tree-aware DSA MQA paged attention: node `m` attends to prefix `0..base_pos` (dense or top-k)
// PLUS strictly its own ancestors `j in 0..num_nodes` where `(anc_mask[m] >> j) & 1 != 0`!
// Zero cross-branch KV leakage!
// Grid: Threadgroups((num_heads, num_nodes, 1), tg=(32, 1, 1))
kernel void dsa_paged_attention_tree(
    device const bfloat* q_in       [[buffer(0)]], // [num_nodes, num_heads, head_dim]
    device const half*   k_pool     [[buffer(1)]],
    device const half*   v_pool     [[buffer(2)]],
    device const uint*   page_table [[buffer(3)]], // [max_slots, max_pages_per_slot]
    device const uint*   anc_mask   [[buffer(4)]], // [num_nodes]
    device const uint*   topk_idx   [[buffer(5)]], // [num_nodes, topk] (prefix positions < base_pos)
    device       bfloat* out        [[buffer(6)]], // [num_nodes, num_heads, head_dim]
    constant DsaAttnTreeParams& p   [[buffer(7)]],
    uint2 tg_id [[threadgroup_position_in_grid]],
    uint  lane  [[thread_index_in_simdgroup]])
{
    uint h = tg_id.x;
    uint m = tg_id.y;
    if (m >= p.num_nodes || h >= p.num_heads) return;

    uint D = p.head_dim;
    device const bfloat* q_ptr = q_in + ((ulong)m * p.num_heads + h) * D;
    device const uint* slot_pages = page_table + (ulong)p.slot * p.max_pages_per_slot;
    uint pref_count = (p.use_topk != 0u) ? p.topk : p.base_pos;
    device const uint* row_topk = topk_idx + (ulong)m * p.topk;

    // Zero-spill vectorized half4 fast path for NemoChonk-Nano (head_dim == 256) with single-op exp2()!
    if (D == 256u) {
        uint d_off = lane * 8u;
        float qscale = p.scale * 1.4426950408889634f;
        float4 q0 = float4(*reinterpret_cast<device const bfloat4*>(q_ptr + d_off)) * qscale;
        float4 q1 = float4(*reinterpret_cast<device const bfloat4*>(q_ptr + d_off + 4u)) * qscale;
        float4 o0 = float4(0.0f);
        float4 o1 = float4(0.0f);
        float m_max = -INFINITY;
        float l_sum = 0.0f;

        for (uint step = 0u; step < pref_count; ++step) {
            uint pos = (p.use_topk != 0u) ? row_topk[step] : step;
            if (pos == 0xFFFFFFFFu || pos >= p.base_pos) continue;
            uint lp = pos / p.page_tokens;
            uint po = pos % p.page_tokens;
            uint phys = slot_pages[lp];
            ulong kv_base = (((ulong)phys * p.num_dsa_layers + p.dsa_layer_idx) * p.page_tokens + po) * 256ul + d_off;

            float4 k0 = float4(*reinterpret_cast<device const half4*>(k_pool + kv_base));
            float4 k1 = float4(*reinterpret_cast<device const half4*>(k_pool + kv_base + 4u));
            float score = simd_sum(dot(q0, k0) + dot(q1, k1));
            float new_max = max(m_max, score);
            float alpha = (m_max == -INFINITY) ? 0.0f : exp2(m_max - new_max);
            float beta = exp2(score - new_max);
            l_sum = l_sum * alpha + beta;
            float4 v0 = float4(*reinterpret_cast<device const half4*>(v_pool + kv_base));
            float4 v1 = float4(*reinterpret_cast<device const half4*>(v_pool + kv_base + 4u));
            o0 = fma(beta, v0, o0 * alpha);
            o1 = fma(beta, v1, o1 * alpha);
            m_max = new_max;
        }

        uint mask = anc_mask[m];
        for (uint j = 0u; j < p.num_nodes; ++j) {
            if (((mask >> j) & 1u) == 0u) continue;
            uint pos = p.base_pos + j;
            uint lp = pos / p.page_tokens;
            uint po = pos % p.page_tokens;
            uint phys = slot_pages[lp];
            ulong kv_base = (((ulong)phys * p.num_dsa_layers + p.dsa_layer_idx) * p.page_tokens + po) * 256ul + d_off;

            float4 k0 = float4(*reinterpret_cast<device const half4*>(k_pool + kv_base));
            float4 k1 = float4(*reinterpret_cast<device const half4*>(k_pool + kv_base + 4u));
            float score = simd_sum(dot(q0, k0) + dot(q1, k1));
            float new_max = max(m_max, score);
            float alpha = (m_max == -INFINITY) ? 0.0f : exp2(m_max - new_max);
            float beta = exp2(score - new_max);
            l_sum = l_sum * alpha + beta;
            float4 v0 = float4(*reinterpret_cast<device const half4*>(v_pool + kv_base));
            float4 v1 = float4(*reinterpret_cast<device const half4*>(v_pool + kv_base + 4u));
            o0 = fma(beta, v0, o0 * alpha);
            o1 = fma(beta, v1, o1 * alpha);
            m_max = new_max;
        }

        float inv_l = (l_sum > 0.0f) ? (1.0f / l_sum) : 0.0f;
        device bfloat* o_ptr = out + ((ulong)m * p.num_heads + h) * 256ul + d_off;
        *reinterpret_cast<device bfloat4*>(o_ptr)      = bfloat4(o0 * inv_l);
        *reinterpret_cast<device bfloat4*>(o_ptr + 4u) = bfloat4(o1 * inv_l);
        return;
    }

    uint n_per_t = D >> 5u;
    float q_reg[8];
    float o_reg[8];
    for (uint i = 0u; i < n_per_t; ++i) {
        q_reg[i] = float(q_ptr[lane + i * 32u]);
        o_reg[i] = 0.0f;
    }

    float m_max = -INFINITY;
    float l_sum = 0.0f;

    // 1. Prefix positions 0..base_pos
    for (uint step = 0u; step < pref_count; ++step) {
        uint pos = (p.use_topk != 0u) ? row_topk[step] : step;
        if (pos == 0xFFFFFFFFu || pos >= p.base_pos) continue;

        uint lp = pos / p.page_tokens;
        uint po = pos % p.page_tokens;
        uint phys = slot_pages[lp];
        ulong kv_base = (((ulong)phys * p.num_dsa_layers + p.dsa_layer_idx) * p.page_tokens + po) * D;

        float qk = 0.0f;
        for (uint i = 0u; i < n_per_t; ++i) {
            qk = fma(q_reg[i], float(k_pool[kv_base + lane + i * 32u]), qk);
        }
        float score = simd_sum(qk) * p.scale;
        float new_max = max(m_max, score);
        float alpha = (m_max == -INFINITY) ? 0.0f : exp(m_max - new_max);
        float beta = exp(score - new_max);
        l_sum = l_sum * alpha + beta;
        for (uint i = 0u; i < n_per_t; ++i) {
            o_reg[i] = fma(beta, float(v_pool[kv_base + lane + i * 32u]), o_reg[i] * alpha);
        }
        m_max = new_max;
    }

    // 2. Tree ancestor positions among base_pos .. base_pos + num_nodes
    uint mask = anc_mask[m];
    for (uint j = 0u; j < p.num_nodes; ++j) {
        if (((mask >> j) & 1u) == 0u) continue;
        uint pos = p.base_pos + j;
        uint lp = pos / p.page_tokens;
        uint po = pos % p.page_tokens;
        uint phys = slot_pages[lp];
        ulong kv_base = (((ulong)phys * p.num_dsa_layers + p.dsa_layer_idx) * p.page_tokens + po) * D;

        float qk = 0.0f;
        for (uint i = 0u; i < n_per_t; ++i) {
            qk = fma(q_reg[i], float(k_pool[kv_base + lane + i * 32u]), qk);
        }
        float score = simd_sum(qk) * p.scale;
        float new_max = max(m_max, score);
        float alpha = (m_max == -INFINITY) ? 0.0f : exp(m_max - new_max);
        float beta = exp(score - new_max);
        l_sum = l_sum * alpha + beta;
        for (uint i = 0u; i < n_per_t; ++i) {
            o_reg[i] = fma(beta, float(v_pool[kv_base + lane + i * 32u]), o_reg[i] * alpha);
        }
        m_max = new_max;
    }

    float inv_l = (l_sum > 0.0f) ? (1.0f / l_sum) : 0.0f;
    device bfloat* o_ptr = out + ((ulong)m * p.num_heads + h) * D;
    for (uint i = 0u; i < n_per_t; ++i) {
        o_ptr[lane + i * 32u] = bfloat(o_reg[i] * inv_l);
    }
}

// 4-Head-per-SG MQA Tree Paged Attention (`head_dim == 256`, `num_heads % 4 == 0`):
// 4x less scattered top-k KV HBM traffic than 1-head `dsa_paged_attention_tree`, zero barriers/SRAM!
// Grid: Threadgroups((num_heads / 4, num_nodes, 1), tg=(32, 1, 1))
kernel void dsa_paged_attention_tree_mqa4(
    device const bfloat* q_in       [[buffer(0)]],
    device const half*   k_pool     [[buffer(1)]],
    device const half*   v_pool     [[buffer(2)]],
    device const uint*   page_table [[buffer(3)]],
    device const uint*   anc_mask   [[buffer(4)]],
    device const uint*   topk_idx   [[buffer(5)]],
    device       bfloat* out        [[buffer(6)]],
    constant DsaAttnTreeParams& p   [[buffer(7)]],
    uint2 tg_id [[threadgroup_position_in_grid]],
    uint  lane  [[thread_index_in_simdgroup]])
{
    uint h0 = tg_id.x * 4u;
    uint m = tg_id.y;
    if (m >= p.num_nodes || h0 >= p.num_heads) return;

    device const uint* slot_pages = page_table + (ulong)p.slot * p.max_pages_per_slot;
    uint pref_count = (p.use_topk != 0u) ? p.topk : p.base_pos;
    device const uint* row_topk = topk_idx + (ulong)m * p.topk;

    uint d_off = lane * 8u;
    device const bfloat* qp = q_in + ((ulong)m * p.num_heads + h0) * 256ul + d_off;
    float qscale = p.scale * 1.4426950408889634f;
    float4 q00 = float4(*reinterpret_cast<device const bfloat4*>(qp)) * qscale;
    float4 q01 = float4(*reinterpret_cast<device const bfloat4*>(qp + 4u)) * qscale;
    float4 q10 = float4(*reinterpret_cast<device const bfloat4*>(qp + 256u)) * qscale;
    float4 q11 = float4(*reinterpret_cast<device const bfloat4*>(qp + 260u)) * qscale;
    float4 q20 = float4(*reinterpret_cast<device const bfloat4*>(qp + 512u)) * qscale;
    float4 q21 = float4(*reinterpret_cast<device const bfloat4*>(qp + 516u)) * qscale;
    float4 q30 = float4(*reinterpret_cast<device const bfloat4*>(qp + 768u)) * qscale;
    float4 q31 = float4(*reinterpret_cast<device const bfloat4*>(qp + 772u)) * qscale;

    float4 o00 = float4(0.0f), o01 = float4(0.0f);
    float4 o10 = float4(0.0f), o11 = float4(0.0f);
    float4 o20 = float4(0.0f), o21 = float4(0.0f);
    float4 o30 = float4(0.0f), o31 = float4(0.0f);
    float m0 = -INFINITY, l0 = 0.0f;
    float m1 = -INFINITY, l1 = 0.0f;
    float m2 = -INFINITY, l2 = 0.0f;
    float m3 = -INFINITY, l3 = 0.0f;

    for (uint step = 0u; step < pref_count; ++step) {
        uint pos = (p.use_topk != 0u) ? row_topk[step] : step;
        if (pos == 0xFFFFFFFFu || pos >= p.base_pos) continue;
        uint lp = pos / p.page_tokens;
        uint po = pos % p.page_tokens;
        uint phys = slot_pages[lp];
        ulong kv_base = (((ulong)phys * p.num_dsa_layers + p.dsa_layer_idx) * p.page_tokens + po) * 256ul + d_off;

        float4 k0 = float4(*reinterpret_cast<device const half4*>(k_pool + kv_base));
        float4 k1 = float4(*reinterpret_cast<device const half4*>(k_pool + kv_base + 4u));
        float s0 = simd_sum(dot(q00, k0) + dot(q01, k1));
        float s1 = simd_sum(dot(q10, k0) + dot(q11, k1));
        float s2 = simd_sum(dot(q20, k0) + dot(q21, k1));
        float s3 = simd_sum(dot(q30, k0) + dot(q31, k1));

        float4 v0 = float4(*reinterpret_cast<device const half4*>(v_pool + kv_base));
        float4 v1 = float4(*reinterpret_cast<device const half4*>(v_pool + kv_base + 4u));

        { float nm = max(m0, s0); float a = (m0 == -INFINITY) ? 0.0f : exp2(m0 - nm); float b = exp2(s0 - nm); l0 = l0 * a + b; o00 = fma(b, v0, o00 * a); o01 = fma(b, v1, o01 * a); m0 = nm; }
        { float nm = max(m1, s1); float a = (m1 == -INFINITY) ? 0.0f : exp2(m1 - nm); float b = exp2(s1 - nm); l1 = l1 * a + b; o10 = fma(b, v0, o10 * a); o11 = fma(b, v1, o11 * a); m1 = nm; }
        { float nm = max(m2, s2); float a = (m2 == -INFINITY) ? 0.0f : exp2(m2 - nm); float b = exp2(s2 - nm); l2 = l2 * a + b; o20 = fma(b, v0, o20 * a); o21 = fma(b, v1, o21 * a); m2 = nm; }
        { float nm = max(m3, s3); float a = (m3 == -INFINITY) ? 0.0f : exp2(m3 - nm); float b = exp2(s3 - nm); l3 = l3 * a + b; o30 = fma(b, v0, o30 * a); o31 = fma(b, v1, o31 * a); m3 = nm; }
    }

    uint mask = anc_mask[m];
    for (uint j = 0u; j < p.num_nodes; ++j) {
        if (((mask >> j) & 1u) == 0u) continue;
        uint pos = p.base_pos + j;
        uint lp = pos / p.page_tokens;
        uint po = pos % p.page_tokens;
        uint phys = slot_pages[lp];
        ulong kv_base = (((ulong)phys * p.num_dsa_layers + p.dsa_layer_idx) * p.page_tokens + po) * 256ul + d_off;

        float4 k0 = float4(*reinterpret_cast<device const half4*>(k_pool + kv_base));
        float4 k1 = float4(*reinterpret_cast<device const half4*>(k_pool + kv_base + 4u));
        float s0 = simd_sum(dot(q00, k0) + dot(q01, k1));
        float s1 = simd_sum(dot(q10, k0) + dot(q11, k1));
        float s2 = simd_sum(dot(q20, k0) + dot(q21, k1));
        float s3 = simd_sum(dot(q30, k0) + dot(q31, k1));

        float4 v0 = float4(*reinterpret_cast<device const half4*>(v_pool + kv_base));
        float4 v1 = float4(*reinterpret_cast<device const half4*>(v_pool + kv_base + 4u));

        { float nm = max(m0, s0); float a = (m0 == -INFINITY) ? 0.0f : exp2(m0 - nm); float b = exp2(s0 - nm); l0 = l0 * a + b; o00 = fma(b, v0, o00 * a); o01 = fma(b, v1, o01 * a); m0 = nm; }
        { float nm = max(m1, s1); float a = (m1 == -INFINITY) ? 0.0f : exp2(m1 - nm); float b = exp2(s1 - nm); l1 = l1 * a + b; o10 = fma(b, v0, o10 * a); o11 = fma(b, v1, o11 * a); m1 = nm; }
        { float nm = max(m2, s2); float a = (m2 == -INFINITY) ? 0.0f : exp2(m2 - nm); float b = exp2(s2 - nm); l2 = l2 * a + b; o20 = fma(b, v0, o20 * a); o21 = fma(b, v1, o21 * a); m2 = nm; }
        { float nm = max(m3, s3); float a = (m3 == -INFINITY) ? 0.0f : exp2(m3 - nm); float b = exp2(s3 - nm); l3 = l3 * a + b; o30 = fma(b, v0, o30 * a); o31 = fma(b, v1, o31 * a); m3 = nm; }
    }

    float il0 = (l0 > 0.0f) ? (1.0f / l0) : 0.0f;
    float il1 = (l1 > 0.0f) ? (1.0f / l1) : 0.0f;
    float il2 = (l2 > 0.0f) ? (1.0f / l2) : 0.0f;
    float il3 = (l3 > 0.0f) ? (1.0f / l3) : 0.0f;
    device bfloat* op = out + ((ulong)m * p.num_heads + h0) * 256ul + d_off;
    *reinterpret_cast<device bfloat4*>(op)        = bfloat4(o00 * il0);
    *reinterpret_cast<device bfloat4*>(op + 4u)   = bfloat4(o01 * il0);
    *reinterpret_cast<device bfloat4*>(op + 256u) = bfloat4(o10 * il1);
    *reinterpret_cast<device bfloat4*>(op + 260u) = bfloat4(o11 * il1);
    *reinterpret_cast<device bfloat4*>(op + 512u) = bfloat4(o20 * il2);
    *reinterpret_cast<device bfloat4*>(op + 516u) = bfloat4(o21 * il2);
    *reinterpret_cast<device bfloat4*>(op + 768u) = bfloat4(o30 * il3);
    *reinterpret_cast<device bfloat4*>(op + 772u) = bfloat4(o31 * il3);
}

// 16-Head Cooperative-Tile MQA Tree Paged Attention (`head_dim == 256`, `num_heads == 16`):
// 4 SGs x 4 heads cooperatively stage 4 KV rows into 4 KB SRAM -> 16x less KV HBM reads!
// Grid: Threadgroups((1, num_nodes, 1), tg=(32, 4, 1))
kernel void dsa_paged_attention_tree_mqa16(
    device const bfloat* q_in       [[buffer(0)]],
    device const half*   k_pool     [[buffer(1)]],
    device const half*   v_pool     [[buffer(2)]],
    device const uint*   page_table [[buffer(3)]],
    device const uint*   anc_mask   [[buffer(4)]],
    device const uint*   topk_idx   [[buffer(5)]],
    device       bfloat* out        [[buffer(6)]],
    constant DsaAttnTreeParams& p   [[buffer(7)]],
    uint2 tg_id [[threadgroup_position_in_grid]],
    uint  sg_id [[simdgroup_index_in_threadgroup]],
    uint  lane  [[thread_index_in_simdgroup]])
{
    uint m = tg_id.y;
    if (m >= p.num_nodes) return;

    uint h0 = sg_id * 4u;
    device const uint* slot_pages = page_table + (ulong)p.slot * p.max_pages_per_slot;
    uint pref_count = (p.use_topk != 0u) ? p.topk : p.base_pos;
    device const uint* row_topk = topk_idx + (ulong)m * p.topk;

    uint d_off = lane * 8u;
    device const bfloat* qp = q_in + ((ulong)m * p.num_heads + h0) * 256ul + d_off;
    float qscale = p.scale * 1.4426950408889634f;
    float4 q00 = float4(*reinterpret_cast<device const bfloat4*>(qp)) * qscale;
    float4 q01 = float4(*reinterpret_cast<device const bfloat4*>(qp + 4u)) * qscale;
    float4 q10 = float4(*reinterpret_cast<device const bfloat4*>(qp + 256u)) * qscale;
    float4 q11 = float4(*reinterpret_cast<device const bfloat4*>(qp + 260u)) * qscale;
    float4 q20 = float4(*reinterpret_cast<device const bfloat4*>(qp + 512u)) * qscale;
    float4 q21 = float4(*reinterpret_cast<device const bfloat4*>(qp + 516u)) * qscale;
    float4 q30 = float4(*reinterpret_cast<device const bfloat4*>(qp + 768u)) * qscale;
    float4 q31 = float4(*reinterpret_cast<device const bfloat4*>(qp + 772u)) * qscale;

    float4 o00 = float4(0.0f), o01 = float4(0.0f);
    float4 o10 = float4(0.0f), o11 = float4(0.0f);
    float4 o20 = float4(0.0f), o21 = float4(0.0f);
    float4 o30 = float4(0.0f), o31 = float4(0.0f);
    float m0 = -INFINITY, l0 = 0.0f;
    float m1 = -INFINITY, l1 = 0.0f;
    float m2 = -INFINITY, l2 = 0.0f;
    float m3 = -INFINITY, l3 = 0.0f;

    threadgroup half k_sh[4][256];
    threadgroup half v_sh[4][256];
    threadgroup uint pos_valid[4];

    for (uint step = 0u; step < pref_count; step += 4u) {
        uint s = step + sg_id;
        bool ok = false;
        if (s < pref_count) {
            uint pos = (p.use_topk != 0u) ? row_topk[s] : s;
            if (pos != 0xFFFFFFFFu && pos < p.base_pos) {
                ok = true;
                uint lp = pos / p.page_tokens;
                uint po = pos % p.page_tokens;
                uint phys = slot_pages[lp];
                ulong kv_base = (((ulong)phys * p.num_dsa_layers + p.dsa_layer_idx) * p.page_tokens + po) * 256ul + d_off;
                *reinterpret_cast<threadgroup half4*>(&k_sh[sg_id][d_off])      = *reinterpret_cast<device const half4*>(k_pool + kv_base);
                *reinterpret_cast<threadgroup half4*>(&k_sh[sg_id][d_off + 4u]) = *reinterpret_cast<device const half4*>(k_pool + kv_base + 4u);
                *reinterpret_cast<threadgroup half4*>(&v_sh[sg_id][d_off])      = *reinterpret_cast<device const half4*>(v_pool + kv_base);
                *reinterpret_cast<threadgroup half4*>(&v_sh[sg_id][d_off + 4u]) = *reinterpret_cast<device const half4*>(v_pool + kv_base + 4u);
            }
        }
        if (lane == 0u) pos_valid[sg_id] = ok ? 1u : 0u;
        threadgroup_barrier(mem_flags::mem_threadgroup);

        #pragma unroll
        for (uint ti = 0u; ti < 4u; ++ti) {
            if (pos_valid[ti] == 0u) continue;
            float4 k0 = float4(*reinterpret_cast<threadgroup const half4*>(&k_sh[ti][d_off]));
            float4 k1 = float4(*reinterpret_cast<threadgroup const half4*>(&k_sh[ti][d_off + 4u]));
            float s0 = simd_sum(dot(q00, k0) + dot(q01, k1));
            float s1 = simd_sum(dot(q10, k0) + dot(q11, k1));
            float s2 = simd_sum(dot(q20, k0) + dot(q21, k1));
            float s3 = simd_sum(dot(q30, k0) + dot(q31, k1));

            float4 v0 = float4(*reinterpret_cast<threadgroup const half4*>(&v_sh[ti][d_off]));
            float4 v1 = float4(*reinterpret_cast<threadgroup const half4*>(&v_sh[ti][d_off + 4u]));

            { float nm = max(m0, s0); float a = (m0 == -INFINITY) ? 0.0f : exp2(m0 - nm); float b = exp2(s0 - nm); l0 = l0 * a + b; o00 = fma(b, v0, o00 * a); o01 = fma(b, v1, o01 * a); m0 = nm; }
            { float nm = max(m1, s1); float a = (m1 == -INFINITY) ? 0.0f : exp2(m1 - nm); float b = exp2(s1 - nm); l1 = l1 * a + b; o10 = fma(b, v0, o10 * a); o11 = fma(b, v1, o11 * a); m1 = nm; }
            { float nm = max(m2, s2); float a = (m2 == -INFINITY) ? 0.0f : exp2(m2 - nm); float b = exp2(s2 - nm); l2 = l2 * a + b; o20 = fma(b, v0, o20 * a); o21 = fma(b, v1, o21 * a); m2 = nm; }
            { float nm = max(m3, s3); float a = (m3 == -INFINITY) ? 0.0f : exp2(m3 - nm); float b = exp2(s3 - nm); l3 = l3 * a + b; o30 = fma(b, v0, o30 * a); o31 = fma(b, v1, o31 * a); m3 = nm; }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    uint mask = anc_mask[m];
    for (uint j = 0u; j < p.num_nodes; ++j) {
        if (((mask >> j) & 1u) == 0u) continue;
        uint pos = p.base_pos + j;
        uint lp = pos / p.page_tokens;
        uint po = pos % p.page_tokens;
        uint phys = slot_pages[lp];
        ulong kv_base = (((ulong)phys * p.num_dsa_layers + p.dsa_layer_idx) * p.page_tokens + po) * 256ul + d_off;

        float4 k0 = float4(*reinterpret_cast<device const half4*>(k_pool + kv_base));
        float4 k1 = float4(*reinterpret_cast<device const half4*>(k_pool + kv_base + 4u));
        float s0 = simd_sum(dot(q00, k0) + dot(q01, k1));
        float s1 = simd_sum(dot(q10, k0) + dot(q11, k1));
        float s2 = simd_sum(dot(q20, k0) + dot(q21, k1));
        float s3 = simd_sum(dot(q30, k0) + dot(q31, k1));

        float4 v0 = float4(*reinterpret_cast<device const half4*>(v_pool + kv_base));
        float4 v1 = float4(*reinterpret_cast<device const half4*>(v_pool + kv_base + 4u));

        { float nm = max(m0, s0); float a = (m0 == -INFINITY) ? 0.0f : exp2(m0 - nm); float b = exp2(s0 - nm); l0 = l0 * a + b; o00 = fma(b, v0, o00 * a); o01 = fma(b, v1, o01 * a); m0 = nm; }
        { float nm = max(m1, s1); float a = (m1 == -INFINITY) ? 0.0f : exp2(m1 - nm); float b = exp2(s1 - nm); l1 = l1 * a + b; o10 = fma(b, v0, o10 * a); o11 = fma(b, v1, o11 * a); m1 = nm; }
        { float nm = max(m2, s2); float a = (m2 == -INFINITY) ? 0.0f : exp2(m2 - nm); float b = exp2(s2 - nm); l2 = l2 * a + b; o20 = fma(b, v0, o20 * a); o21 = fma(b, v1, o21 * a); m2 = nm; }
        { float nm = max(m3, s3); float a = (m3 == -INFINITY) ? 0.0f : exp2(m3 - nm); float b = exp2(s3 - nm); l3 = l3 * a + b; o30 = fma(b, v0, o30 * a); o31 = fma(b, v1, o31 * a); m3 = nm; }
    }

    float il0 = (l0 > 0.0f) ? (1.0f / l0) : 0.0f;
    float il1 = (l1 > 0.0f) ? (1.0f / l1) : 0.0f;
    float il2 = (l2 > 0.0f) ? (1.0f / l2) : 0.0f;
    float il3 = (l3 > 0.0f) ? (1.0f / l3) : 0.0f;
    device bfloat* op = out + ((ulong)m * p.num_heads + h0) * 256ul + d_off;
    *reinterpret_cast<device bfloat4*>(op)        = bfloat4(o00 * il0);
    *reinterpret_cast<device bfloat4*>(op + 4u)   = bfloat4(o01 * il0);
    *reinterpret_cast<device bfloat4*>(op + 256u) = bfloat4(o10 * il1);
    *reinterpret_cast<device bfloat4*>(op + 260u) = bfloat4(o11 * il1);
    *reinterpret_cast<device bfloat4*>(op + 512u) = bfloat4(o20 * il2);
    *reinterpret_cast<device bfloat4*>(op + 516u) = bfloat4(o21 * il2);
    *reinterpret_cast<device bfloat4*>(op + 768u) = bfloat4(o30 * il3);
    *reinterpret_cast<device bfloat4*>(op + 772u) = bfloat4(o31 * il3);
}

struct DsaAttnTreeSplitParams {
    uint  slot;
    uint  base_pos;
    uint  num_nodes;
    uint  num_heads;
    uint  head_dim;
    uint  dsa_layer_idx;
    uint  num_dsa_layers;
    uint  page_tokens;
    uint  max_pages_per_slot;
    uint  use_topk;
    uint  topk;
    float scale;
    uint  num_splits;
};

// Cooperative 4-SG Split-K MQA Tree Paged Attention (`head_dim == 256`, `num_heads % 4 == 0`):
// 4 SGs per TG (1 head per SG = ZERO register spill!), cooperatively staging 4 scattered K/V rows into 4 KB SRAM
// -> 4x LESS HBM K/V traffic + full Split-K GPU core occupancy (96 TGs / 384 SGs at TREE_6, S=4)!
// Grid: Threadgroups((num_heads / 4, num_nodes, num_splits), tg=(32, 4, 1))
kernel void dsa_paged_attention_tree_split_r4(
    device const bfloat* q_in       [[buffer(0)]], // [num_nodes, num_heads, 256]
    device const half*   k_pool     [[buffer(1)]],
    device const half*   v_pool     [[buffer(2)]],
    device const uint*   page_table [[buffer(3)]], // [max_slots, max_pages_per_slot]
    device const uint*   anc_mask   [[buffer(4)]], // [num_nodes]
    device const uint*   topk_idx   [[buffer(5)]], // [num_nodes, topk]
    device       float*  pm_out     [[buffer(6)]], // [num_nodes, num_heads, num_splits] (base-2 max)
    device       float*  pl_out     [[buffer(7)]], // [num_nodes, num_heads, num_splits]
    device       float*  po_out     [[buffer(8)]], // [num_nodes, num_heads, num_splits, 256]
    constant DsaAttnTreeSplitParams& p [[buffer(9)]],
    uint3 tg_id [[threadgroup_position_in_grid]],
    uint  sg    [[simdgroup_index_in_threadgroup]],
    uint  lane  [[thread_index_in_simdgroup]])
{
    uint h = tg_id.x * 4u + sg;
    uint m = tg_id.y;
    uint z = tg_id.z;
    if (m >= p.num_nodes || h >= p.num_heads || z >= p.num_splits) return;

    uint d_off = lane * 8u;
    float qscale = p.scale * 1.4426950408889634f;
    device const bfloat* q_ptr = q_in + ((ulong)m * p.num_heads + h) * 256ul + d_off;
    float4 q0 = float4(*reinterpret_cast<device const bfloat4*>(q_ptr)) * qscale;
    float4 q1 = float4(*reinterpret_cast<device const bfloat4*>(q_ptr + 4u)) * qscale;
    float4 o0 = float4(0.0f);
    float4 o1 = float4(0.0f);
    float m_max = -INFINITY;
    float l_sum = 0.0f;

    device const uint* slot_pages = page_table + (ulong)p.slot * p.max_pages_per_slot;
    uint pref_count = (p.use_topk != 0u) ? p.topk : p.base_pos;
    device const uint* row_topk = topk_idx + (ulong)m * p.topk;
    uint chunk = (pref_count + p.num_splits - 1u) / p.num_splits;
    uint split_start = min(z * chunk, pref_count);
    uint split_end = min(split_start + chunk, pref_count);

    threadgroup half k_sh[4][256]; // 2,048 B
    threadgroup half v_sh[4][256]; // 2,048 B
    threadgroup uint valid_sh[4];  // 16 B

    for (uint step0 = split_start; step0 < split_end; step0 += 4u) {
        uint s_idx = step0 + sg;
        uint pos = (s_idx < split_end) ? ((p.use_topk != 0u) ? row_topk[s_idx] : s_idx) : 0xFFFFFFFFu;
        bool ok = (pos != 0xFFFFFFFFu && pos < p.base_pos);
        if (lane == 0u) valid_sh[sg] = ok ? 1u : 0u;
        if (ok) {
            uint lp = pos / p.page_tokens;
            uint po = pos % p.page_tokens;
            uint phys = slot_pages[lp];
            ulong kv_base = (((ulong)phys * p.num_dsa_layers + p.dsa_layer_idx) * p.page_tokens + po) * 256ul + d_off;
            *reinterpret_cast<threadgroup half4*>(&k_sh[sg][d_off])      = *reinterpret_cast<device const half4*>(k_pool + kv_base);
            *reinterpret_cast<threadgroup half4*>(&k_sh[sg][d_off + 4u]) = *reinterpret_cast<device const half4*>(k_pool + kv_base + 4u);
            *reinterpret_cast<threadgroup half4*>(&v_sh[sg][d_off])      = *reinterpret_cast<device const half4*>(v_pool + kv_base);
            *reinterpret_cast<threadgroup half4*>(&v_sh[sg][d_off + 4u]) = *reinterpret_cast<device const half4*>(v_pool + kv_base + 4u);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        #pragma clang loop unroll(full)
        for (uint u = 0u; u < 4u; ++u) {
            if (valid_sh[u] != 0u) {
                float4 k0 = float4(*reinterpret_cast<threadgroup const half4*>(&k_sh[u][d_off]));
                float4 k1 = float4(*reinterpret_cast<threadgroup const half4*>(&k_sh[u][d_off + 4u]));
                float score = simd_sum(dot(q0, k0) + dot(q1, k1));
                float new_max = max(m_max, score);
                float alpha = (m_max == -INFINITY) ? 0.0f : exp2(m_max - new_max);
                float beta = exp2(score - new_max);
                l_sum = l_sum * alpha + beta;
                float4 v0 = float4(*reinterpret_cast<threadgroup const half4*>(&v_sh[u][d_off]));
                float4 v1 = float4(*reinterpret_cast<threadgroup const half4*>(&v_sh[u][d_off + 4u]));
                o0 = fma(beta, v0, o0 * alpha);
                o1 = fma(beta, v1, o1 * alpha);
                m_max = new_max;
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    // Last split folds the <=16 tree ancestor nodes directly (hot in L1/SLC, zero extra pass!)
    if (z + 1u == p.num_splits) {
        uint mask = anc_mask[m];
        for (uint j = 0u; j < p.num_nodes; ++j) {
            if (((mask >> j) & 1u) == 0u) continue;
            uint pos = p.base_pos + j;
            uint lp = pos / p.page_tokens;
            uint po = pos % p.page_tokens;
            uint phys = slot_pages[lp];
            ulong kv_base = (((ulong)phys * p.num_dsa_layers + p.dsa_layer_idx) * p.page_tokens + po) * 256ul + d_off;

            float4 k0 = float4(*reinterpret_cast<device const half4*>(k_pool + kv_base));
            float4 k1 = float4(*reinterpret_cast<device const half4*>(k_pool + kv_base + 4u));
            float score = simd_sum(dot(q0, k0) + dot(q1, k1));
            float new_max = max(m_max, score);
            float alpha = (m_max == -INFINITY) ? 0.0f : exp2(m_max - new_max);
            float beta = exp2(score - new_max);
            l_sum = l_sum * alpha + beta;
            float4 v0 = float4(*reinterpret_cast<device const half4*>(v_pool + kv_base));
            float4 v1 = float4(*reinterpret_cast<device const half4*>(v_pool + kv_base + 4u));
            o0 = fma(beta, v0, o0 * alpha);
            o1 = fma(beta, v1, o1 * alpha);
            m_max = new_max;
        }
    }

    ulong out_slot = ((ulong)m * p.num_heads + h) * p.num_splits + z;
    if (lane == 0u) {
        pm_out[out_slot] = m_max;
        pl_out[out_slot] = l_sum;
    }
    device float* po_ptr = po_out + out_slot * 256ul + d_off;
    *reinterpret_cast<device float4*>(po_ptr)      = o0;
    *reinterpret_cast<device float4*>(po_ptr + 4u) = o1;
}

// Merge Split-K partials from `dsa_paged_attention_tree_split_r4` (`head_dim == 256`).
// Grid: Threadgroups((num_heads, num_nodes, 1), tg=(32, 1, 1))
kernel void dsa_paged_attention_tree_merge(
    device const float*  pm_in  [[buffer(0)]],
    device const float*  pl_in  [[buffer(1)]],
    device const float*  po_in  [[buffer(2)]],
    device       bfloat* out    [[buffer(3)]],
    constant DsaAttnTreeSplitParams& p [[buffer(4)]],
    uint2 tg_id [[threadgroup_position_in_grid]],
    uint  lane  [[thread_index_in_simdgroup]])
{
    uint h = tg_id.x;
    uint m = tg_id.y;
    if (m >= p.num_nodes || h >= p.num_heads) return;

    ulong base = ((ulong)m * p.num_heads + h) * p.num_splits;
    float top = -INFINITY;
    for (uint z = 0u; z < p.num_splits; ++z) {
        top = max(top, pm_in[base + z]);
    }
    uint d_off = lane * 8u;
    float4 o0 = float4(0.0f);
    float4 o1 = float4(0.0f);
    float l_sum = 0.0f;
    for (uint z = 0u; z < p.num_splits; ++z) {
        float mz = pm_in[base + z];
        if (mz == -INFINITY) continue;
        float w = exp2(mz - top);
        l_sum = fma(pl_in[base + z], w, l_sum);
        device const float* po_ptr = po_in + (base + z) * 256ul + d_off;
        o0 = fma(float4(w), *reinterpret_cast<device const float4*>(po_ptr), o0);
        o1 = fma(float4(w), *reinterpret_cast<device const float4*>(po_ptr + 4u), o1);
    }
    float inv_l = (l_sum > 0.0f) ? (1.0f / l_sum) : 0.0f;
    device bfloat* o_ptr = out + ((ulong)m * p.num_heads + h) * 256ul + d_off;
    *reinterpret_cast<device bfloat4*>(o_ptr)      = bfloat4(o0 * inv_l);
    *reinterpret_cast<device bfloat4*>(o_ptr + 4u) = bfloat4(o1 * inv_l);
}

struct CompactTreeKvParams {
    uint slot;
    uint base_pos;
    uint path_len;         // 1..=4
    uint num_trunk_dsa;    // 8
    uint num_dsa_total;    // 9
    uint head_dim;         // 256
    uint idx_head_dim;     // 128
    uint page_tokens;      // 64
    uint max_pages_per_slot;
};

// In-place compaction of winning tree path into contiguous [base_pos .. base_pos + path_len).
// Topological invariant `winning_path[k] >= k` guarantees zero read-after-write aliasing!
// Grid: Threads((head_dim, num_trunk_dsa, 1), tg=(256, 1, 1))
kernel void dsa_compact_tree_kv(
    device       half* k_pool       [[buffer(0)]],
    device       half* v_pool       [[buffer(1)]],
    device       half* idx_pool     [[buffer(2)]],
    device const uint* page_table   [[buffer(3)]],
    device const uint* winning_path [[buffer(4)]], // [path_len]
    constant CompactTreeKvParams& p [[buffer(5)]],
    uint2 gid [[thread_position_in_grid]])
{
    uint d = gid.x;
    uint layer = gid.y;
    if (d >= p.head_dim || layer >= p.num_trunk_dsa) return;

    device const uint* slot_pages = page_table + (ulong)p.slot * p.max_pages_per_slot;
    for (uint k = 0u; k < p.path_len; ++k) {
        uint src_node = winning_path[k];
        if (src_node == k) continue;
        uint src_pos = p.base_pos + src_node;
        uint dst_pos = p.base_pos + k;

        uint s_phys = slot_pages[src_pos / p.page_tokens];
        uint s_off  = src_pos % p.page_tokens;
        uint d_phys = slot_pages[dst_pos / p.page_tokens];
        uint d_off  = dst_pos % p.page_tokens;

        ulong s_kv = ((((ulong)s_phys * p.num_dsa_total + layer) * p.page_tokens + s_off) * p.head_dim) + d;
        ulong d_kv = ((((ulong)d_phys * p.num_dsa_total + layer) * p.page_tokens + d_off) * p.head_dim) + d;
        k_pool[d_kv] = k_pool[s_kv];
        v_pool[d_kv] = v_pool[s_kv];

        if (d < p.idx_head_dim) {
            ulong s_ix = ((((ulong)s_phys * p.num_dsa_total + layer) * p.page_tokens + s_off) * p.idx_head_dim) + d;
            ulong d_ix = ((((ulong)d_phys * p.num_dsa_total + layer) * p.page_tokens + d_off) * p.idx_head_dim) + d;
            idx_pool[d_ix] = idx_pool[s_ix];
        }
    }
}

// ----------------------------------------------------------------------------
// 7. LatentMoE Router (Dynamic 384/448/512 Experts, Top-10, Normalized Sigmoid)
// ----------------------------------------------------------------------------

struct MoeRouterParams {
    uint  M;
    uint  num_experts;    // 384, 448, 512 (up to 1024)
    uint  top_k;          // 10
    uint  bias_on_logits; // 1 = logit space, 0 = score (sigmoid prob) space
    uint  norm_weights;   // 1 = NORMALIZED_SIGMOID
    float routed_scale;   // 3.16
};

// Grid: Threadgroups((M, 1, 1), tg=(32, 1, 1))
kernel void moe_router_sigmoid_bias_topk(
    device const float* logits        [[buffer(0)]], // [M, num_experts] FP32
    device const float* router_biases [[buffer(1)]], // [num_experts] FP32
    device       uint*  topk_ids      [[buffer(2)]], // [M, top_k]
    device       float* topk_weights  [[buffer(3)]], // [M, top_k]
    constant MoeRouterParams& p       [[buffer(4)]],
    uint m    [[threadgroup_position_in_grid]],
    uint lane [[thread_index_in_simdgroup]])
{
    if (m >= p.M) return;

    device const float* lrow = logits + (ulong)m * p.num_experts;
    threadgroup float tg_probs[1024];
    threadgroup float tg_sel[1024];

    for (uint e = lane; e < p.num_experts; e += 32u) {
        float lg = lrow[e];
        float pr = 1.0f / (1.0f + exp(-lg));
        tg_probs[e] = pr;
        tg_sel[e] = ((p.bias_on_logits != 0u) ? lg : pr) + router_biases[e];
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    // Select top_k experts iteratively via simd reduction (exact tie-break by lower index)
    float w_sum = 0.0f;
    threadgroup uint  picked_ids[32];
    threadgroup float picked_probs[32];

    for (uint k = 0u; k < p.top_k; ++k) {
        float best_val = -INFINITY;
        uint  best_idx = 0xFFFFFFFFu;
        for (uint e = lane; e < p.num_experts; e += 32u) {
            float v = tg_sel[e];
            if (v > best_val) {
                best_val = v;
                best_idx = e;
            }
        }
        float gmax = simd_max(best_val);
        uint cand = (best_val == gmax) ? best_idx : 0xFFFFFFFFu;
        uint winner = simd_min(cand);

        if (lane == 0u) {
            picked_ids[k] = winner;
            float pr = tg_probs[winner];
            picked_probs[k] = pr;
            w_sum += pr;
            tg_sel[winner] = -INFINITY;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    if (lane == 0u) {
        float inv_sum = (p.norm_weights != 0u) ? (1.0f / (w_sum + 1e-20f)) : 1.0f;
        for (uint k = 0u; k < p.top_k; ++k) {
            topk_ids[(ulong)m * p.top_k + k] = picked_ids[k];
            topk_weights[(ulong)m * p.top_k + k] = picked_probs[k] * inv_sum * p.routed_scale;
        }
    }
}

// ----------------------------------------------------------------------------
// 8. Fused Native MXFP4 switch_mlp (E2M1 LUT + UE8M0) + SqReLU-Tanh16 + Reduce
// ----------------------------------------------------------------------------

struct MoeMxFp4Params {
    uint  M;
    uint  top_k;      // 10
    uint  in_dim;     // 768 for w1, 4096 for w2
    uint  out_dim;    // 4096 for w1, 768 for w2
    float clamp_lim;  // 16.0
};

// Apple9 2-op raw FP16 E2M1 decode (returns value * 2^-14; scale absorbed ONCE per 32 weights!).
// ZERO LUT gathers, ZERO selects, ZERO per-weight multiplies!
static inline half4 decode_e2m1_h4_raw(uint p16) {
    ushort4 nib = ushort4(p16 & 0xFu, (p16 >> 4u) & 0xFu, (p16 >> 8u) & 0xFu, (p16 >> 12u) & 0xFu);
    return as_type<half4>(((nib & 8u) << 12u) | ((nib & 7u) << 9u));
}

static inline float ue8m0_to_f32_shift(uchar e, uint shift) {
    uint s = uint(e) + shift;
    return (s < 255u) ? as_type<float>(s << 23u) : (ue8m0_to_f32(e) * float(1u << shift));
}

// Packed dual-nibble raw FP16 E2M1 decode (4.6x less ALU than scalar decode_e2m1_h4_raw!):
// Decodes 8 MXFP4 weights in 1 uint32 into (n0,n4,n1,n5) and (n2,n6,n3,n7) scaled by 2^-14.
static inline float dot_mxfp4_u32_fast(uint w, half4 xa, half4 xb) {
    uint p0 = ((w & 0x00080008u) << 12u) | ((w & 0x00070007u) << 9u);
    uint s1 = w >> 4u;
    uint p1 = ((s1 & 0x00080008u) << 12u) | ((s1 & 0x00070007u) << 9u);
    uint s2 = w >> 8u;
    uint p2 = ((s2 & 0x00080008u) << 12u) | ((s2 & 0x00070007u) << 9u);
    uint s3 = w >> 12u;
    uint p3 = ((s3 & 0x00080008u) << 12u) | ((s3 & 0x00070007u) << 9u);
    return float(dot(as_type<half4>(uint2(p0, p1)), xa) + dot(as_type<half4>(uint2(p2, p3)), xb));
}

static inline float2 dot2_mxfp4_u32_fast(uint w, half4 ua, half4 ub, half4 va, half4 vb) {
    uint p0 = ((w & 0x00080008u) << 12u) | ((w & 0x00070007u) << 9u);
    uint s1 = w >> 4u;
    uint p1 = ((s1 & 0x00080008u) << 12u) | ((s1 & 0x00070007u) << 9u);
    uint s2 = w >> 8u;
    uint p2 = ((s2 & 0x00080008u) << 12u) | ((s2 & 0x00070007u) << 9u);
    uint s3 = w >> 12u;
    uint p3 = ((s3 & 0x00080008u) << 12u) | ((s3 & 0x00070007u) << 9u);
    half4 qa = as_type<half4>(uint2(p0, p1));
    half4 qb = as_type<half4>(uint2(p2, p3));
    return float2(float(dot(qa, ua) + dot(qb, ub)), float(dot(qa, va) + dot(qb, vb)));
}

static inline float dot_mxfp4_h16_fast(uint2 raw, half4 xa0, half4 xb0, half4 xa1, half4 xb1) {
    return dot_mxfp4_u32_fast(raw.x, xa0, xb0) + dot_mxfp4_u32_fast(raw.y, xa1, xb1);
}

// Zero-subnormal, zero-swizzle 256-entry byte-pair LUT MXFP4 dot (8 weights in natural order!)
static inline float dot_mxfp4_u32_lut256(uint w, half4 x0, half4 x1) {
    half4 q0 = half4(E2M1_PAIR_H[w & 0xFFu], E2M1_PAIR_H[(w >> 8u) & 0xFFu]);
    half4 q1 = half4(E2M1_PAIR_H[(w >> 16u) & 0xFFu], E2M1_PAIR_H[w >> 24u]);
    return float(dot(q0, x0) + dot(q1, x1));
}

static inline float2 dot2_mxfp4_u32_lut256(uint w, half4 u0, half4 u1, half4 v0, half4 v1) {
    half4 q0 = half4(E2M1_PAIR_H[w & 0xFFu], E2M1_PAIR_H[(w >> 8u) & 0xFFu]);
    half4 q1 = half4(E2M1_PAIR_H[(w >> 16u) & 0xFFu], E2M1_PAIR_H[w >> 24u]);
    return float2(float(dot(q0, u0) + dot(q1, u1)), float(dot(q0, v0) + dot(q1, v1)));
}

// Zero-subnormal, zero-swizzle 1-register SIMD-crossbar LUT MXFP4 dot (zero constant-cache misses!)
static inline float dot_mxfp4_u32_shuf(uint w, half4 x0, half4 x1, half e2m1_reg) {
    half4 q0 = half4(
        simd_shuffle(e2m1_reg, w & 0xFu),
        simd_shuffle(e2m1_reg, (w >> 4u) & 0xFu),
        simd_shuffle(e2m1_reg, (w >> 8u) & 0xFu),
        simd_shuffle(e2m1_reg, (w >> 12u) & 0xFu)
    );
    half4 q1 = half4(
        simd_shuffle(e2m1_reg, (w >> 16u) & 0xFu),
        simd_shuffle(e2m1_reg, (w >> 20u) & 0xFu),
        simd_shuffle(e2m1_reg, (w >> 24u) & 0xFu),
        simd_shuffle(e2m1_reg, w >> 28u)
    );
    return float(dot(q0, x0) + dot(q1, x1));
}


// Dot 16 MXFP4 elems (uint2) against pre-scaled half4 x0..x3 (caller scales x by Sx and scale by 16384/Sx).
static inline float dot_mxfp4_h16_raw(uint2 raw, half4 x0, half4 x1, half4 x2, half4 x3) {
    float lo = float(dot(decode_e2m1_h4_raw(raw.x), x0) + dot(decode_e2m1_h4_raw(raw.x >> 16u), x1));
    float hi = float(dot(decode_e2m1_h4_raw(raw.y), x2) + dot(decode_e2m1_h4_raw(raw.y >> 16u), x3));
    return lo + hi;
}

static inline half4 lut_e2m1_h4(uint p16) {
    return decode_e2m1_h4_raw(p16) * half(16384.0h);
}

// Dot 16 MXFP4 elems (uint2) against pre-loaded half4 x0..x3; returns unscaled FP32 sum!
static inline float dot_mxfp4_h16(uint2 raw, half4 x0, half4 x1, half4 x2, half4 x3) {
    float lo = float(dot(lut_e2m1_h4(raw.x), x0) + dot(lut_e2m1_h4(raw.x >> 16u), x1));
    float hi = float(dot(lut_e2m1_h4(raw.y), x2) + dot(lut_e2m1_h4(raw.y >> 16u), x3));
    return lo + hi;
}

static inline float dot_mxfp4_half16(
    uint2                raw,
    float                scale,
    device const bfloat* x_ptr)
{
    half4 x0 = half4(float4(*reinterpret_cast<device const bfloat4*>(x_ptr)));
    half4 x1 = half4(float4(*reinterpret_cast<device const bfloat4*>(x_ptr + 4u)));
    half4 x2 = half4(float4(*reinterpret_cast<device const bfloat4*>(x_ptr + 8u)));
    half4 x3 = half4(float4(*reinterpret_cast<device const bfloat4*>(x_ptr + 12u)));
    return dot_mxfp4_h16(raw, x0, x1, x2, x3) * scale;
}

// Vectorized 16-byte uint4 dot product of 32 MXFP4 elements against 32 BF16 activations via native FP16 LUT.
static inline float dot_mxfp4_block32(
    device const uint*   w_words,
    uchar                scale_ue8m0,
    device const bfloat* x_ptr)
{
    float s = ue8m0_to_f32(scale_ue8m0);
    uint4 ww = *reinterpret_cast<device const uint4*>(w_words);
    float acc = 0.0f;
    {
        half4 x0 = half4(float4(*reinterpret_cast<device const bfloat4*>(x_ptr)));
        half4 x1 = half4(float4(*reinterpret_cast<device const bfloat4*>(x_ptr + 4u)));
        acc += float(dot(lut_e2m1_h4(ww.x), x0) + dot(lut_e2m1_h4(ww.x >> 16u), x1));
    }
    {
        half4 x0 = half4(float4(*reinterpret_cast<device const bfloat4*>(x_ptr + 8u)));
        half4 x1 = half4(float4(*reinterpret_cast<device const bfloat4*>(x_ptr + 12u)));
        acc += float(dot(lut_e2m1_h4(ww.y), x0) + dot(lut_e2m1_h4(ww.y >> 16u), x1));
    }
    {
        half4 x0 = half4(float4(*reinterpret_cast<device const bfloat4*>(x_ptr + 16u)));
        half4 x1 = half4(float4(*reinterpret_cast<device const bfloat4*>(x_ptr + 20u)));
        acc += float(dot(lut_e2m1_h4(ww.z), x0) + dot(lut_e2m1_h4(ww.z >> 16u), x1));
    }
    {
        half4 x0 = half4(float4(*reinterpret_cast<device const bfloat4*>(x_ptr + 24u)));
        half4 x1 = half4(float4(*reinterpret_cast<device const bfloat4*>(x_ptr + 28u)));
        acc += float(dot(lut_e2m1_h4(ww.w), x0) + dot(lut_e2m1_h4(ww.w >> 16u), x1));
    }
    return acc * s;
}

// High-bandwidth switch_mlp.w1 + clamped_sq_relu(16.0) for M==1:
//   - 100%-SIMD zero-idle-lane loop (`in_dim=768` -> `96 / 32 = 3` full iterations!)
//   - RPS=4, NSG=2 (`tg=(32, 2, 1)`, 8 rows/TG): optimal 40-core saturation for 10 active experts!
//   - ZERO threadgroup SRAM -> max Apple9 TG occupancy + native `half` expert_hid output.
// Grid: Threadgroups(((out_dim + 7) / 8, top_k, M), tg=(32, 2, 1))
kernel void moe_mxfp4_w1_act(
    device const bfloat* latent_in [[buffer(0)]], // [M, in_dim=768]
    device const uint*   w1_u32    [[buffer(1)]], // [E, out_dim=4096, in_dim/8=96]
    device const uchar*  w1_scales [[buffer(2)]], // [E, out_dim=4096, in_dim/32=24]
    device const uint*   topk_ids  [[buffer(3)]], // [M, top_k]
    device       half*   out_hid   [[buffer(4)]], // [M, top_k, out_dim=4096] FP16 [0..256]
    constant MoeMxFp4Params& p     [[buffer(5)]],
    uint3 tg_id [[threadgroup_position_in_grid]],
    uint  sg_id [[simdgroup_index_in_threadgroup]],
    uint  lane  [[thread_index_in_simdgroup]])
{
    uint n0 = tg_id.x * 8u + sg_id * 4u;
    uint k_slot = tg_id.y;
    uint m = tg_id.z;
    if (m >= p.M || k_slot >= p.top_k || n0 >= p.out_dim) return;
    bool has1 = (n0 + 1u) < p.out_dim;
    bool has2 = (n0 + 2u) < p.out_dim;
    bool has3 = (n0 + 3u) < p.out_dim;

    uint expert = topk_ids[(ulong)m * p.top_k + k_slot];
    uint num_blocks = p.in_dim >> 5u;
    uint words_per_row = p.in_dim >> 3u;

    device const bfloat* x_row = latent_in + (ulong)m * p.in_dim;
    ulong row0 = (ulong)expert * p.out_dim + n0;
    device const uint*  w0_row = w1_u32 + row0 * words_per_row;
    device const uchar* s0_row = w1_scales + row0 * num_blocks;
    device const uint*  w1_row = has1 ? (w0_row + words_per_row) : w0_row;
    device const uchar* s1_row = has1 ? (s0_row + num_blocks) : s0_row;
    device const uint*  w2_row = has2 ? (w1_row + words_per_row) : w0_row;
    device const uchar* s2_row = has2 ? (s1_row + num_blocks) : s0_row;
    device const uint*  w3_row = has3 ? (w2_row + words_per_row) : w0_row;
    device const uchar* s3_row = has3 ? (s2_row + num_blocks) : s0_row;

    float acc0 = 0.0f, acc1 = 0.0f, acc2 = 0.0f, acc3 = 0.0f;
    for (uint wi = lane; wi < words_per_row; wi += 32u) {
        uint blk = wi >> 2u;
        device const bfloat* xp = x_row + wi * 8u;
        half4 x0 = half4(float4(*reinterpret_cast<device const bfloat4*>(xp))) * half(64.0h);
        half4 x1 = half4(float4(*reinterpret_cast<device const bfloat4*>(xp + 4u))) * half(64.0h);
        half4 xa = half4(x0.x, x1.x, x0.y, x1.y);
        half4 xb = half4(x0.z, x1.z, x0.w, x1.w);

        acc0 = fma(dot_mxfp4_u32_fast(w0_row[wi], xa, xb), ue8m0_to_f32_shift(s0_row[blk], 8u), acc0);
        if (has1) acc1 = fma(dot_mxfp4_u32_fast(w1_row[wi], xa, xb), ue8m0_to_f32_shift(s1_row[blk], 8u), acc1);
        if (has2) acc2 = fma(dot_mxfp4_u32_fast(w2_row[wi], xa, xb), ue8m0_to_f32_shift(s2_row[blk], 8u), acc2);
        if (has3) acc3 = fma(dot_mxfp4_u32_fast(w3_row[wi], xa, xb), ue8m0_to_f32_shift(s3_row[blk], 8u), acc3);
    }
    float t0 = simd_sum(acc0);
    float t1 = has1 ? simd_sum(acc1) : 0.0f;
    float t2 = has2 ? simd_sum(acc2) : 0.0f;
    float t3 = has3 ? simd_sum(acc3) : 0.0f;
    if (lane == 0u) {
        ulong base = ((ulong)m * p.top_k + k_slot) * p.out_dim + n0;
        out_hid[base] = half(clamped_sq_relu(t0, p.clamp_lim));
        if (has1) out_hid[base + 1u] = half(clamped_sq_relu(t1, p.clamp_lim));
        if (has2) out_hid[base + 2u] = half(clamped_sq_relu(t2, p.clamp_lim));
        if (has3) out_hid[base + 3u] = half(clamped_sq_relu(t3, p.clamp_lim));
    }
}

// 40-core parallel switch_mlp.w2 for M==1:
//   - RPS=4, NSG=2 (`tg=(32, 2, 1)`, 8 rows/TG): optimal 960-TG 40-core saturation for M==1!
//   - ZERO threadgroup SRAM + native FP16 `expert_hid` + 2-op raw FP16 E2M1!
// Grid: Threadgroups(((out_dim + 7) / 8, top_k, M), tg=(32, 2, 1))
kernel void moe_mxfp4_w2_parallel(
    device const half*   expert_hid [[buffer(0)]], // [M, top_k, in_dim=4096] FP16
    device const uint*   w2_u32     [[buffer(1)]], // [E, out_dim=768, in_dim/8=512]
    device const uchar*  w2_scales  [[buffer(2)]], // [E, out_dim=768, in_dim/32=128]
    device const uint*   topk_ids   [[buffer(3)]], // [M, top_k]
    device const float*  topk_w     [[buffer(4)]], // [M, top_k]
    device       float*  expert_out [[buffer(5)]], // [M, top_k, out_dim=768] FP32
    constant MoeMxFp4Params& p      [[buffer(6)]],
    uint3 tg_id [[threadgroup_position_in_grid]],
    uint  sg_id [[simdgroup_index_in_threadgroup]],
    uint  lane  [[thread_index_in_simdgroup]])
{
    uint n0 = tg_id.x * 8u + sg_id * 4u;
    uint k_slot = tg_id.y;
    uint m = tg_id.z;
    if (m >= p.M || k_slot >= p.top_k || n0 >= p.out_dim) return;
    bool has1 = (n0 + 1u) < p.out_dim;
    bool has2 = (n0 + 2u) < p.out_dim;
    bool has3 = (n0 + 3u) < p.out_dim;

    uint expert = topk_ids[(ulong)m * p.top_k + k_slot];
    float rw = topk_w[(ulong)m * p.top_k + k_slot];
    uint num_blocks = p.in_dim >> 5u;
    uint words_per_row = p.in_dim >> 3u;

    device const half* h_row = expert_hid + ((ulong)m * p.top_k + k_slot) * p.in_dim;
    ulong row0 = (ulong)expert * p.out_dim + n0;
    device const uint*  w0_row = w2_u32 + row0 * words_per_row;
    device const uchar* s0_row = w2_scales + row0 * num_blocks;
    device const uint*  w1_row = has1 ? (w0_row + words_per_row) : w0_row;
    device const uchar* s1_row = has1 ? (s0_row + num_blocks) : s0_row;
    device const uint*  w2_row = has2 ? (w1_row + words_per_row) : w0_row;
    device const uchar* s2_row = has2 ? (s1_row + num_blocks) : s0_row;
    device const uint*  w3_row = has3 ? (w2_row + words_per_row) : w0_row;
    device const uchar* s3_row = has3 ? (s2_row + num_blocks) : s0_row;

    float acc0 = 0.0f, acc1 = 0.0f, acc2 = 0.0f, acc3 = 0.0f;
    for (uint blk = lane; blk < num_blocks; blk += 32u) {
        device const half* hp = h_row + blk * 32u;
        uint4 w0 = *reinterpret_cast<device const uint4*>(w0_row + blk * 4u);
        uint4 w1 = has1 ? *reinterpret_cast<device const uint4*>(w1_row + blk * 4u) : uint4(0u);
        uint4 w2 = has2 ? *reinterpret_cast<device const uint4*>(w2_row + blk * 4u) : uint4(0u);
        uint4 w3 = has3 ? *reinterpret_cast<device const uint4*>(w3_row + blk * 4u) : uint4(0u);

        float d0 = 0.0f, d1 = 0.0f, d2 = 0.0f, d3 = 0.0f;
        {
            half4 x0 = *reinterpret_cast<device const half4*>(hp) * half(16.0h);
            half4 x1 = *reinterpret_cast<device const half4*>(hp + 4u) * half(16.0h);
            half4 x2 = *reinterpret_cast<device const half4*>(hp + 8u) * half(16.0h);
            half4 x3 = *reinterpret_cast<device const half4*>(hp + 12u) * half(16.0h);
            half4 xa0 = half4(x0.x, x1.x, x0.y, x1.y), xb0 = half4(x0.z, x1.z, x0.w, x1.w);
            half4 xa1 = half4(x2.x, x3.x, x2.y, x3.y), xb1 = half4(x2.z, x3.z, x2.w, x3.w);
            d0 += dot_mxfp4_h16_fast(uint2(w0.x, w0.y), xa0, xb0, xa1, xb1);
            if (has1) d1 += dot_mxfp4_h16_fast(uint2(w1.x, w1.y), xa0, xb0, xa1, xb1);
            if (has2) d2 += dot_mxfp4_h16_fast(uint2(w2.x, w2.y), xa0, xb0, xa1, xb1);
            if (has3) d3 += dot_mxfp4_h16_fast(uint2(w3.x, w3.y), xa0, xb0, xa1, xb1);
        }
        {
            half4 x0 = *reinterpret_cast<device const half4*>(hp + 16u) * half(16.0h);
            half4 x1 = *reinterpret_cast<device const half4*>(hp + 20u) * half(16.0h);
            half4 x2 = *reinterpret_cast<device const half4*>(hp + 24u) * half(16.0h);
            half4 x3 = *reinterpret_cast<device const half4*>(hp + 28u) * half(16.0h);
            half4 xa0 = half4(x0.x, x1.x, x0.y, x1.y), xb0 = half4(x0.z, x1.z, x0.w, x1.w);
            half4 xa1 = half4(x2.x, x3.x, x2.y, x3.y), xb1 = half4(x2.z, x3.z, x2.w, x3.w);
            d0 += dot_mxfp4_h16_fast(uint2(w0.z, w0.w), xa0, xb0, xa1, xb1);
            if (has1) d1 += dot_mxfp4_h16_fast(uint2(w1.z, w1.w), xa0, xb0, xa1, xb1);
            if (has2) d2 += dot_mxfp4_h16_fast(uint2(w2.z, w2.w), xa0, xb0, xa1, xb1);
            if (has3) d3 += dot_mxfp4_h16_fast(uint2(w3.z, w3.w), xa0, xb0, xa1, xb1);
        }
        acc0 = fma(d0, ue8m0_to_f32_shift(s0_row[blk], 10u), acc0);
        if (has1) acc1 = fma(d1, ue8m0_to_f32_shift(s1_row[blk], 10u), acc1);
        if (has2) acc2 = fma(d2, ue8m0_to_f32_shift(s2_row[blk], 10u), acc2);
        if (has3) acc3 = fma(d3, ue8m0_to_f32_shift(s3_row[blk], 10u), acc3);
    }
    float t0 = simd_sum(acc0) * rw;
    float t1 = has1 ? (simd_sum(acc1) * rw) : 0.0f;
    float t2 = has2 ? (simd_sum(acc2) * rw) : 0.0f;
    float t3 = has3 ? (simd_sum(acc3) * rw) : 0.0f;
    if (lane == 0u) {
        ulong dst = ((ulong)m * p.top_k + k_slot) * p.out_dim + n0;
        expert_out[dst] = t0;
        if (has1) expert_out[dst + 1u] = t1;
        if (has2) expert_out[dst + 2u] = t2;
        if (has3) expert_out[dst + 3u] = t3;
    }
}

// Fused switch_mlp.w2 + router-weight multiply + sum across all top_k experts!
//   routed_lat[m, n] = sum_{k=0..top_k} topk_w[m, k] * (W2_mxfp4[expert_id, n, :] . expert_hid[m, k, :])
// Grid: Threadgroups(((out_dim + 3) / 4, M, 1), tg=(32, 4, 1))
kernel void moe_mxfp4_w2_weighted_reduce(
    device const bfloat* expert_hid [[buffer(0)]], // [M, top_k, in_dim=4096]
    device const uint*   w2_u32     [[buffer(1)]], // [E, out_dim=768, in_dim/8=512]
    device const uchar*  w2_scales  [[buffer(2)]], // [E, out_dim=768, in_dim/32=128]
    device const uint*   topk_ids   [[buffer(3)]], // [M, top_k]
    device const float*  topk_w     [[buffer(4)]], // [M, top_k]
    device       bfloat* out_lat    [[buffer(5)]], // [M, out_dim=768]
    constant MoeMxFp4Params& p      [[buffer(6)]],
    uint2 tg_id [[threadgroup_position_in_grid]],
    uint  sg_id [[simdgroup_index_in_threadgroup]],
    uint  lane  [[thread_index_in_simdgroup]])
{
    uint n = tg_id.x * 4u + sg_id;
    uint m = tg_id.y;
    if (m >= p.M || n >= p.out_dim) return;

    uint num_blocks = p.in_dim >> 5u; // 128 blocks of 32 for 4096
    uint words_per_row = p.in_dim >> 3u;
    float sum_experts = 0.0f;

    for (uint k_slot = 0u; k_slot < p.top_k; ++k_slot) {
        uint expert = topk_ids[(ulong)m * p.top_k + k_slot];
        float rw = topk_w[(ulong)m * p.top_k + k_slot];
        device const bfloat* h_row = expert_hid + ((ulong)m * p.top_k + k_slot) * p.in_dim;
        ulong row_id = (ulong)expert * p.out_dim + n;
        device const uint*  w_row = w2_u32 + row_id * words_per_row;
        device const uchar* s_row = w2_scales + row_id * num_blocks;

        float acc = 0.0f;
        for (uint blk = lane; blk < num_blocks; blk += 32u) {
            acc += dot_mxfp4_block32(w_row + blk * 4u, s_row[blk], h_row + blk * 32u);
        }
        sum_experts = fma(rw, simd_sum(acc), sum_experts);
    }

    if (lane == 0u) {
        out_lat[(ulong)m * p.out_dim + n] = bfloat(sum_experts);
    }
}

// ----------------------------------------------------------------------------
// 8b. Expert-Coalesced Native MXFP4 switch_mlp (3x-4.5x less HBM on M > 1!)
//     Groups duplicate expert hits across M=2..64 tokens into unique buckets,
//     loading each 1.67 MB MXFP4 expert matrix ONCE from HBM and dotting all
//     matching rows in registers, dispatched via indirect threadgroups!
// ----------------------------------------------------------------------------

struct ExpertBucket {
    uint  expert_id;
    uint  count;        // 1..=16 (1..2 scalar fast path, 3..8 16x8 simdgroup_matrix, 9..16 16x16 super-bucket!)
    uint  rows[16];
    uint  k_slots[16];
    float weights[16];
};

struct IndirectArgs {
    uint x;
    uint y;
    uint z;
};

struct CoalesceParams {
    uint M;
    uint top_k;
    uint max_buckets;
    uint w1_out_groups; // (expert_hidden_dim + 7) / 8 for decode, /16 for coalesced
    uint w2_out_groups; // (expert_latent_dim + 7) / 8 for decode, /16 for coalesced
    uint safe_high_k_packed; // 0 = exact lossless; non-zero = (b1 | (b2<<8) | (b3<<16)) SafeHighK for draft rows m>=1!
};

// 256-thread parallel O(M * top_k / 256) expert bucketing with contiguous per-expert bucket ordering!
// Groups all hits for the same expert into adjacent buckets (maximizes L2 weight reuse across buckets of hot experts).
// Optional SafeHighK (`safe_high_k_packed != 0`): keeps anchor `m=0` at 100% exact native top-k, lets draft rows
// `m>=1` reuse any batch-union expert for free + admit a distance-decaying budget of new experts, renormalizing weights.
// Grid: Threadgroups((1, 1, 1), tg=(256, 1, 1))
kernel void moe_coalesce_experts(
    device const uint*         topk_ids      [[buffer(0)]], // [M, top_k]
    device       float*        topk_w        [[buffer(1)]], // [M, top_k] (mutated only when safe_high_k_packed != 0)
    device       ExpertBucket* buckets       [[buffer(2)]], // [max_buckets]
    device       IndirectArgs* indirect_args [[buffer(3)]], // [2]: [0]=w1, [1]=w2
    constant CoalesceParams& p               [[buffer(4)]],
    uint tid   [[thread_index_in_threadgroup]],
    uint sg_id [[simdgroup_index_in_threadgroup]],
    uint lane  [[thread_index_in_simdgroup]])
{
    threadgroup atomic_uint counts[1024];
    threadgroup atomic_uint write_pos[1024];
    threadgroup uint        base_bucket[1024];
    threadgroup uchar       in_union[1024];
    threadgroup uint        sg_totals[8];
    threadgroup uint        total_buckets_tg;

    uint total_hits = p.M * p.top_k;

    // Optional SafeHighK distance-decaying asymmetric draft routing (anchor m=0 is 100% exact!)
    if (p.safe_high_k_packed != 0u && p.M >= 2u) {
        for (uint e = tid; e < 1024u; e += 256u) {
            in_union[e] = 0u;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (tid == 0u) {
            uint b1 = p.safe_high_k_packed & 0xFFu;
            uint b2 = (p.safe_high_k_packed >> 8u) & 0xFFu;
            uint b3 = (p.safe_high_k_packed >> 16u) & 0xFFu;
            // Anchor token m=0: keep 100% exact native top_k experts!
            for (uint k = 0u; k < p.top_k; ++k) {
                uint eid = topk_ids[k];
                if (eid < 1024u) in_union[eid] = 1u;
            }
            // Draft tokens m>=1: free reuse of any union expert + distance-decaying budget of new experts
            for (uint m = 1u; m < p.M; ++m) {
                uint budget = (m == 1u) ? b1 : ((m == 2u) ? b2 : b3);
                uint new_used = 0u;
                float sum_orig = 0.0f;
                float sum_kept = 0.0f;
                ulong base_idx = (ulong)m * p.top_k;
                for (uint k = 0u; k < p.top_k; ++k) {
                    uint eid = topk_ids[base_idx + k];
                    float w = topk_w[base_idx + k];
                    sum_orig += w;
                    if (eid < 1024u && in_union[eid] != 0u) {
                        sum_kept += w;
                    } else if (eid < 1024u && new_used < budget) {
                        in_union[eid] = 1u;
                        new_used += 1u;
                        sum_kept += w;
                    } else {
                        topk_w[base_idx + k] = 0.0f;
                    }
                }
                if (sum_kept > 0.0f && sum_kept < sum_orig) {
                    float scale = sum_orig / sum_kept;
                    for (uint k = 0u; k < p.top_k; ++k) {
                        float w = topk_w[base_idx + k];
                        if (w != 0.0f) topk_w[base_idx + k] = w * scale;
                    }
                }
            }
        }
        threadgroup_barrier(mem_flags::mem_device | mem_flags::mem_threadgroup);
    }

    // Pass 1: zero per-expert hit counts & scatter write cursors (works for ANY M!)
    for (uint e = tid; e < 1024u; e += 256u) {
        atomic_store_explicit(&counts[e], 0u, memory_order_relaxed);
        atomic_store_explicit(&write_pos[e], 0u, memory_order_relaxed);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    // Pass 2: count hits per expert across all 256 threads (unlimited M, zero hit_pos overflow!)
    for (uint idx = tid; idx < total_hits; idx += 256u) {
        if (p.safe_high_k_packed != 0u && topk_w[idx] == 0.0f) continue;
        uint eid = topk_ids[idx];
        if (eid < 1024u) {
            atomic_fetch_add_explicit(&counts[eid], 1u, memory_order_relaxed);
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    // Pass 3: exclusive prefix sum of ceil(counts[e] / 16) across 1024 experts (4 experts/thread)
    uint e0 = tid * 4u;
    uint c0 = atomic_load_explicit(&counts[e0 + 0u], memory_order_relaxed);
    uint c1 = atomic_load_explicit(&counts[e0 + 1u], memory_order_relaxed);
    uint c2 = atomic_load_explicit(&counts[e0 + 2u], memory_order_relaxed);
    uint c3 = atomic_load_explicit(&counts[e0 + 3u], memory_order_relaxed);
    uint b0 = (c0 + 15u) >> 4u;
    uint b1 = (c1 + 15u) >> 4u;
    uint b2 = (c2 + 15u) >> 4u;
    uint b3 = (c3 + 15u) >> 4u;
    uint s = b0 + b1 + b2 + b3;

    uint sg_excl = simd_prefix_exclusive_sum(s);
    if (lane == 31u) {
        sg_totals[sg_id] = sg_excl + s;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (sg_id == 0u) {
        uint v = (lane < 8u) ? sg_totals[lane] : 0u;
        uint ex = simd_prefix_exclusive_sum(v);
        if (lane < 8u) sg_totals[lane] = ex;
        if (lane == 7u) total_buckets_tg = ex + v;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    // Pass 4: write base_bucket[e] + initialize bucket headers (expert_id, count)
    uint off0 = sg_totals[sg_id] + sg_excl;
    uint off1 = off0 + b0;
    uint off2 = off1 + b1;
    uint off3 = off2 + b2;
    base_bucket[e0 + 0u] = off0;
    base_bucket[e0 + 1u] = off1;
    base_bucket[e0 + 2u] = off2;
    base_bucket[e0 + 3u] = off3;

    for (uint bi = 0u; bi < b0; ++bi) {
        uint bidx = off0 + bi;
        if (bidx < p.max_buckets) {
            buckets[bidx].expert_id = e0 + 0u;
            buckets[bidx].count = min(16u, c0 - bi * 16u);
        }
    }
    for (uint bi = 0u; bi < b1; ++bi) {
        uint bidx = off1 + bi;
        if (bidx < p.max_buckets) {
            buckets[bidx].expert_id = e0 + 1u;
            buckets[bidx].count = min(16u, c1 - bi * 16u);
        }
    }
    for (uint bi = 0u; bi < b2; ++bi) {
        uint bidx = off2 + bi;
        if (bidx < p.max_buckets) {
            buckets[bidx].expert_id = e0 + 2u;
            buckets[bidx].count = min(16u, c2 - bi * 16u);
        }
    }
    for (uint bi = 0u; bi < b3; ++bi) {
        uint bidx = off3 + bi;
        if (bidx < p.max_buckets) {
            buckets[bidx].expert_id = e0 + 3u;
            buckets[bidx].count = min(16u, c3 - bi * 16u);
        }
    }
    threadgroup_barrier(mem_flags::mem_device | mem_flags::mem_threadgroup);

    // Pass 5: scatter all hits into contiguous per-expert bucket slots in parallel!
    for (uint idx = tid; idx < total_hits; idx += 256u) {
        if (p.safe_high_k_packed != 0u && topk_w[idx] == 0.0f) continue;
        uint eid = topk_ids[idx];
        if (eid < 1024u) {
            uint pos = atomic_fetch_add_explicit(&write_pos[eid], 1u, memory_order_relaxed);
            uint bidx = base_bucket[eid] + (pos >> 4u);
            if (bidx < p.max_buckets) {
                uint c = pos & 15u;
                buckets[bidx].rows[c] = idx / p.top_k;
                buckets[bidx].k_slots[c] = idx % p.top_k;
                buckets[bidx].weights[c] = topk_w[idx];
            }
        }
    }

    if (tid == 0u) {
        uint nb = min(total_buckets_tg, p.max_buckets);
        indirect_args[0].x = p.w1_out_groups;
        indirect_args[0].y = nb;
        indirect_args[0].z = 1u;
        indirect_args[1].x = p.w2_out_groups;
        indirect_args[1].y = nb;
        indirect_args[1].z = 1u;
    }
}

// Coalesced MXFP4 switch_mlp.w1 + clamped_sq_relu(16.0) (16 output rows/TG):
//   - count == 1, 2: 4 rows/SG (`RPS=4, NSG=4`) + 100%-SIMD 3-iter loop (`0%` idle lanes on `in_dim=768`!)
//   - count >= 3 (3..=8): Apple9 hardware `simdgroup_matrix<half, 8, 8>` (`CT=2`, 16 rows x 8 tokens,
//     4-way split-K across the 4 simdgroups, 2 KB reduction SRAM, ZERO barriers inside K-loop)!
// Dispatched indirectly with { (out_dim + 15) / 16, num_buckets, 1 }, tg=(32, 4, 1).
kernel void moe_mxfp4_w1_act_coalesced(
    device const bfloat*       latent_in [[buffer(0)]], // [M, in_dim=768]
    device const uint*         w1_u32    [[buffer(1)]], // [E, out_dim=4096, in_dim/8]
    device const uchar*        w1_scales [[buffer(2)]], // [E, out_dim=4096, in_dim/32]
    device const ExpertBucket* buckets   [[buffer(3)]], // [num_buckets]
    device       half*         out_hid   [[buffer(4)]], // [M, top_k, out_dim=4096] FP16 [0..256]
    constant MoeMxFp4Params& p           [[buffer(5)]],
    uint2 tg_id [[threadgroup_position_in_grid]],
    uint  sg_id [[simdgroup_index_in_threadgroup]],
    uint  lane  [[thread_index_in_simdgroup]])
{
    threadgroup float2 part[4u * 4u * 32u]; // 4 KB split-K reduction buffer (supports up to 16-token super-buckets!)

    uint b = tg_id.y;
    device const ExpertBucket& bk = buckets[b];
    uint count = bk.count;
    if (count == 0u) return;
    // Atomic hit order can move any row into a short final bucket.
    // Use the masked matrix path there, just as in the full bucket.
    bool split_tail = count <= 2u && b > 0u && buckets[b - 1u].expert_id == bk.expert_id;

    uint nbase = tg_id.x * 16u;
    uint num_blocks = p.in_dim >> 5u;
    uint words_per_row = p.in_dim >> 3u;

    // Fast path count == 1: 4 rows/SG, 100%-SIMD 8-elem/lane loop (`96 / 32 = 3` full iters, ZERO barriers!)
    if (count == 1u && !split_tail) {
        uint n0 = nbase + sg_id * 4u;
        if (n0 >= p.out_dim) return;
        bool has1 = (n0 + 1u) < p.out_dim;
        bool has2 = (n0 + 2u) < p.out_dim;
        bool has3 = (n0 + 3u) < p.out_dim;

        device const bfloat* x_row = latent_in + (ulong)bk.rows[0] * p.in_dim;
        ulong row0 = (ulong)bk.expert_id * p.out_dim + n0;
        device const uint*  w0_row = w1_u32 + row0 * words_per_row;
        device const uchar* s0_row = w1_scales + row0 * num_blocks;
        device const uint*  w1_row = has1 ? (w0_row + words_per_row) : w0_row;
        device const uchar* s1_row = has1 ? (s0_row + num_blocks) : s0_row;
        device const uint*  w2_row = has2 ? (w1_row + words_per_row) : w0_row;
        device const uchar* s2_row = has2 ? (s1_row + num_blocks) : s0_row;
        device const uint*  w3_row = has3 ? (w2_row + words_per_row) : w0_row;
        device const uchar* s3_row = has3 ? (s2_row + num_blocks) : s0_row;

        float acc0 = 0.0f, acc1 = 0.0f, acc2 = 0.0f, acc3 = 0.0f;
        for (uint wi = lane; wi < words_per_row; wi += 32u) {
            uint blk = wi >> 2u;
            device const bfloat* xp = x_row + wi * 8u;
            half4 x0 = half4(float4(*reinterpret_cast<device const bfloat4*>(xp))) * half(64.0h);
            half4 x1 = half4(float4(*reinterpret_cast<device const bfloat4*>(xp + 4u))) * half(64.0h);
            half4 xa = half4(x0.x, x1.x, x0.y, x1.y);
            half4 xb = half4(x0.z, x1.z, x0.w, x1.w);

            acc0 = fma(dot_mxfp4_u32_fast(w0_row[wi], xa, xb), ue8m0_to_f32_shift(s0_row[blk], 8u), acc0);
            if (has1) acc1 = fma(dot_mxfp4_u32_fast(w1_row[wi], xa, xb), ue8m0_to_f32_shift(s1_row[blk], 8u), acc1);
            if (has2) acc2 = fma(dot_mxfp4_u32_fast(w2_row[wi], xa, xb), ue8m0_to_f32_shift(s2_row[blk], 8u), acc2);
            if (has3) acc3 = fma(dot_mxfp4_u32_fast(w3_row[wi], xa, xb), ue8m0_to_f32_shift(s3_row[blk], 8u), acc3);
        }
        float t0 = simd_sum(acc0);
        float t1 = has1 ? simd_sum(acc1) : 0.0f;
        float t2 = has2 ? simd_sum(acc2) : 0.0f;
        float t3 = has3 ? simd_sum(acc3) : 0.0f;
        if (lane == 0u) {
            ulong dst = ((ulong)bk.rows[0] * p.top_k + bk.k_slots[0]) * p.out_dim + n0;
            out_hid[dst] = half(clamped_sq_relu(t0, p.clamp_lim));
            if (has1) out_hid[dst + 1u] = half(clamped_sq_relu(t1, p.clamp_lim));
            if (has2) out_hid[dst + 2u] = half(clamped_sq_relu(t2, p.clamp_lim));
            if (has3) out_hid[dst + 3u] = half(clamped_sq_relu(t3, p.clamp_lim));
        }
        return;
    }

    // Fast path count == 2: 4 rows/SG, 100%-SIMD 8-elem/lane loop, ZERO barriers!
    if (count == 2u && !split_tail) {
        uint n0 = nbase + sg_id * 4u;
        if (n0 >= p.out_dim) return;
        bool has1 = (n0 + 1u) < p.out_dim;
        bool has2 = (n0 + 2u) < p.out_dim;
        bool has3 = (n0 + 3u) < p.out_dim;

        device const bfloat* x0_row = latent_in + (ulong)bk.rows[0] * p.in_dim;
        device const bfloat* x1_row = latent_in + (ulong)bk.rows[1] * p.in_dim;
        ulong row0 = (ulong)bk.expert_id * p.out_dim + n0;
        device const uint*  w0_row = w1_u32 + row0 * words_per_row;
        device const uchar* s0_row = w1_scales + row0 * num_blocks;
        device const uint*  w1_row = has1 ? (w0_row + words_per_row) : w0_row;
        device const uchar* s1_row = has1 ? (s0_row + num_blocks) : s0_row;
        device const uint*  w2_row = has2 ? (w1_row + words_per_row) : w0_row;
        device const uchar* s2_row = has2 ? (s1_row + num_blocks) : s0_row;
        device const uint*  w3_row = has3 ? (w2_row + words_per_row) : w0_row;
        device const uchar* s3_row = has3 ? (s2_row + num_blocks) : s0_row;

        float a0_0 = 0.0f, a0_1 = 0.0f;
        float a1_0 = 0.0f, a1_1 = 0.0f;
        float a2_0 = 0.0f, a2_1 = 0.0f;
        float a3_0 = 0.0f, a3_1 = 0.0f;
        for (uint wi = lane; wi < words_per_row; wi += 32u) {
            uint blk = wi >> 2u;
            device const bfloat* xp0 = x0_row + wi * 8u;
            device const bfloat* xp1 = x1_row + wi * 8u;
            half4 u0 = half4(float4(*reinterpret_cast<device const bfloat4*>(xp0))) * half(64.0h);
            half4 u1 = half4(float4(*reinterpret_cast<device const bfloat4*>(xp0 + 4u))) * half(64.0h);
            half4 v0 = half4(float4(*reinterpret_cast<device const bfloat4*>(xp1))) * half(64.0h);
            half4 v1 = half4(float4(*reinterpret_cast<device const bfloat4*>(xp1 + 4u))) * half(64.0h);
            half4 ua = half4(u0.x, u1.x, u0.y, u1.y), ub = half4(u0.z, u1.z, u0.w, u1.w);
            half4 va = half4(v0.x, v1.x, v0.y, v1.y), vb = half4(v0.z, v1.z, v0.w, v1.w);

            {
                float2 d = dot2_mxfp4_u32_fast(w0_row[wi], ua, ub, va, vb);
                float sc = ue8m0_to_f32_shift(s0_row[blk], 8u);
                a0_0 = fma(d.x, sc, a0_0); a0_1 = fma(d.y, sc, a0_1);
            }
            if (has1) {
                float2 d = dot2_mxfp4_u32_fast(w1_row[wi], ua, ub, va, vb);
                float sc = ue8m0_to_f32_shift(s1_row[blk], 8u);
                a1_0 = fma(d.x, sc, a1_0); a1_1 = fma(d.y, sc, a1_1);
            }
            if (has2) {
                float2 d = dot2_mxfp4_u32_fast(w2_row[wi], ua, ub, va, vb);
                float sc = ue8m0_to_f32_shift(s2_row[blk], 8u);
                a2_0 = fma(d.x, sc, a2_0); a2_1 = fma(d.y, sc, a2_1);
            }
            if (has3) {
                float2 d = dot2_mxfp4_u32_fast(w3_row[wi], ua, ub, va, vb);
                float sc = ue8m0_to_f32_shift(s3_row[blk], 8u);
                a3_0 = fma(d.x, sc, a3_0); a3_1 = fma(d.y, sc, a3_1);
            }
        }
        float t0_0 = simd_sum(a0_0), t0_1 = simd_sum(a0_1);
        float t1_0 = has1 ? simd_sum(a1_0) : 0.0f, t1_1 = has1 ? simd_sum(a1_1) : 0.0f;
        float t2_0 = has2 ? simd_sum(a2_0) : 0.0f, t2_1 = has2 ? simd_sum(a2_1) : 0.0f;
        float t3_0 = has3 ? simd_sum(a3_0) : 0.0f, t3_1 = has3 ? simd_sum(a3_1) : 0.0f;
        if (lane == 0u) {
            ulong d0 = ((ulong)bk.rows[0] * p.top_k + bk.k_slots[0]) * p.out_dim + n0;
            ulong d1 = ((ulong)bk.rows[1] * p.top_k + bk.k_slots[1]) * p.out_dim + n0;
            out_hid[d0] = half(clamped_sq_relu(t0_0, p.clamp_lim));
            out_hid[d1] = half(clamped_sq_relu(t0_1, p.clamp_lim));
            if (has1) {
                out_hid[d0 + 1u] = half(clamped_sq_relu(t1_0, p.clamp_lim));
                out_hid[d1 + 1u] = half(clamped_sq_relu(t1_1, p.clamp_lim));
            }
            if (has2) {
                out_hid[d0 + 2u] = half(clamped_sq_relu(t2_0, p.clamp_lim));
                out_hid[d1 + 2u] = half(clamped_sq_relu(t2_1, p.clamp_lim));
            }
            if (has3) {
                out_hid[d0 + 3u] = half(clamped_sq_relu(t3_0, p.clamp_lim));
                out_hid[d1 + 3u] = half(clamped_sq_relu(t3_1, p.clamp_lim));
            }
        }
        return;
    }

    // count >= 3 or split tail: Apple9 `simdgroup_matrix<half, 8, 8>` (3..8 -> 16x8, 9..16 -> 16x16 super-bucket halving HBM!)
    uint qid = lane >> 2u;
    uint fm  = (qid & 4u) | ((lane >> 1u) & 3u);         // 0..7 output row in 8-row tile
    uint fn  = ((qid & 2u) << 1u) | ((lane & 1u) << 1u); // {0,2,4,6} bucket token pair

    uint kx = (fm >> 1u) * 8u + (fm & 1u) * 4u;
    uint n_idx0 = min(nbase + fm, p.out_dim - 1u);
    uint n_idx1 = min(nbase + 8u + fm, p.out_dim - 1u);
    ulong w_row0 = ((ulong)bk.expert_id * p.out_dim + n_idx0) * words_per_row;
    ulong w_row1 = ((ulong)bk.expert_id * p.out_dim + n_idx1) * words_per_row;
    ulong s_row0 = ((ulong)bk.expert_id * p.out_dim + n_idx0) * num_blocks;
    ulong s_row1 = ((ulong)bk.expert_id * p.out_dim + n_idx1) * num_blocks;

    if (count > 8u) {
        device const bfloat* x0a = latent_in + (ulong)bk.rows[fn] * p.in_dim + kx;
        device const bfloat* x0b = latent_in + (ulong)bk.rows[fn + 1u] * p.in_dim + kx;
        bool r1_c0 = (8u + fn) < count;
        bool r1_c1 = (9u + fn) < count;
        device const bfloat* x1a = latent_in + (ulong)bk.rows[min(8u + fn, count - 1u)] * p.in_dim + kx;
        device const bfloat* x1b = latent_in + (ulong)bk.rows[min(9u + fn, count - 1u)] * p.in_dim + kx;

        float2 o00 = float2(0.0f), o01 = float2(0.0f);
        float2 o10 = float2(0.0f), o11 = float2(0.0f);

        for (uint blk = sg_id; blk < num_blocks; blk += 4u) {
            uint kq = blk * 32u;
            half4 va0 = half4(float4(*reinterpret_cast<device const bfloat4*>(x0a + kq)));
            half4 vb0 = half4(float4(*reinterpret_cast<device const bfloat4*>(x0b + kq)));
            half4 va1 = half4(float4(*reinterpret_cast<device const bfloat4*>(x1a + kq)));
            half4 vb1 = half4(float4(*reinterpret_cast<device const bfloat4*>(x1b + kq)));

            uint w_off = blk * 4u + (fn >> 1u);
            uint w0 = w1_u32[w_row0 + w_off];
            uint w1 = w1_u32[w_row1 + w_off];

            simdgroup_matrix<float, 8, 8> a00(0.0f), a01(0.0f), a10(0.0f), a11(0.0f);
            #pragma unroll
            for (uint j = 0u; j < 4u; ++j) {
                simdgroup_matrix<half, 8, 8> bm0, bm1;
                bm0.thread_elements()[0] = va0[j]; bm0.thread_elements()[1] = vb0[j];
                bm1.thread_elements()[0] = va1[j]; bm1.thread_elements()[1] = vb1[j];
                {
                    uint s = w0 >> (4u * j);
                    half2 h2 = as_type<half2>(((s & 0x00080008u) << 12u) | ((s & 0x00070007u) << 9u)) * half2(16384.0h);
                    simdgroup_matrix<half, 8, 8> am;
                    am.thread_elements()[0] = h2.x; am.thread_elements()[1] = h2.y;
                    simdgroup_multiply_accumulate(a00, am, bm0, a00);
                    simdgroup_multiply_accumulate(a10, am, bm1, a10);
                }
                {
                    uint s = w1 >> (4u * j);
                    half2 h2 = as_type<half2>(((s & 0x00080008u) << 12u) | ((s & 0x00070007u) << 9u)) * half2(16384.0h);
                    simdgroup_matrix<half, 8, 8> am;
                    am.thread_elements()[0] = h2.x; am.thread_elements()[1] = h2.y;
                    simdgroup_multiply_accumulate(a01, am, bm0, a01);
                    simdgroup_multiply_accumulate(a11, am, bm1, a11);
                }
            }
            float sc0 = ue8m0_to_f32(w1_scales[s_row0 + blk]);
            float sc1 = ue8m0_to_f32(w1_scales[s_row1 + blk]);
            o00 = fma(float2(sc0), float2(a00.thread_elements()[0], a00.thread_elements()[1]), o00);
            o10 = fma(float2(sc0), float2(a10.thread_elements()[0], a10.thread_elements()[1]), o10);
            o01 = fma(float2(sc1), float2(a01.thread_elements()[0], a01.thread_elements()[1]), o01);
            o11 = fma(float2(sc1), float2(a11.thread_elements()[0], a11.thread_elements()[1]), o11);
        }

        part[(0u * 4u + sg_id) * 32u + lane] = o00;
        part[(1u * 4u + sg_id) * 32u + lane] = o01;
        part[(2u * 4u + sg_id) * 32u + lane] = o10;
        part[(3u * 4u + sg_id) * 32u + lane] = o11;
        threadgroup_barrier(mem_flags::mem_threadgroup);

        if (sg_id == 0u) {
            float2 v00 = part[lane] + part[32u + lane] + part[64u + lane] + part[96u + lane];
            float2 v01 = part[128u + lane] + part[160u + lane] + part[192u + lane] + part[224u + lane];
            float2 v10 = part[256u + lane] + part[288u + lane] + part[320u + lane] + part[352u + lane];
            float2 v11 = part[384u + lane] + part[416u + lane] + part[448u + lane] + part[480u + lane];
            uint n0_out = nbase + fm;
            uint n1_out = nbase + 8u + fm;
            if (n0_out < p.out_dim) {
                out_hid[((ulong)bk.rows[fn] * p.top_k + bk.k_slots[fn]) * p.out_dim + n0_out] = half(clamped_sq_relu(v00.x, p.clamp_lim));
                out_hid[((ulong)bk.rows[fn + 1u] * p.top_k + bk.k_slots[fn + 1u]) * p.out_dim + n0_out] = half(clamped_sq_relu(v00.y, p.clamp_lim));
                if (r1_c0) out_hid[((ulong)bk.rows[8u + fn] * p.top_k + bk.k_slots[8u + fn]) * p.out_dim + n0_out] = half(clamped_sq_relu(v10.x, p.clamp_lim));
                if (r1_c1) out_hid[((ulong)bk.rows[9u + fn] * p.top_k + bk.k_slots[9u + fn]) * p.out_dim + n0_out] = half(clamped_sq_relu(v10.y, p.clamp_lim));
            }
            if (n1_out < p.out_dim) {
                out_hid[((ulong)bk.rows[fn] * p.top_k + bk.k_slots[fn]) * p.out_dim + n1_out] = half(clamped_sq_relu(v01.x, p.clamp_lim));
                out_hid[((ulong)bk.rows[fn + 1u] * p.top_k + bk.k_slots[fn + 1u]) * p.out_dim + n1_out] = half(clamped_sq_relu(v01.y, p.clamp_lim));
                if (r1_c0) out_hid[((ulong)bk.rows[8u + fn] * p.top_k + bk.k_slots[8u + fn]) * p.out_dim + n1_out] = half(clamped_sq_relu(v11.x, p.clamp_lim));
                if (r1_c1) out_hid[((ulong)bk.rows[9u + fn] * p.top_k + bk.k_slots[9u + fn]) * p.out_dim + n1_out] = half(clamped_sq_relu(v11.y, p.clamp_lim));
            }
        }
        return;
    }

    bool c0_ok = fn < count;
    bool c1_ok = (fn + 1u) < count;
    uint b_row0 = bk.rows[min(fn, count - 1u)];
    uint b_row1 = bk.rows[min(fn + 1u, count - 1u)];
    device const bfloat* x0_base = latent_in + (ulong)b_row0 * p.in_dim + kx;
    device const bfloat* x1_base = latent_in + (ulong)b_row1 * p.in_dim + kx;

    float2 out0 = float2(0.0f);
    float2 out1 = float2(0.0f);

    for (uint blk = sg_id; blk < num_blocks; blk += 4u) {
        uint kq = blk * 32u;
        half4 va = half4(float4(*reinterpret_cast<device const bfloat4*>(x0_base + kq)));
        half4 vb = half4(float4(*reinterpret_cast<device const bfloat4*>(x1_base + kq)));

        uint w_off = blk * 4u + (fn >> 1u);
        uint w0 = w1_u32[w_row0 + w_off];
        uint w1 = w1_u32[w_row1 + w_off];

        simdgroup_matrix<float, 8, 8> acc0(0.0f);
        simdgroup_matrix<float, 8, 8> acc1(0.0f);
        #pragma unroll
        for (uint j = 0u; j < 4u; ++j) {
            simdgroup_matrix<half, 8, 8> bm;
            bm.thread_elements()[0] = va[j];
            bm.thread_elements()[1] = vb[j];
            {
                uint s = w0 >> (4u * j);
                half2 h2 = as_type<half2>(((s & 0x00080008u) << 12u) | ((s & 0x00070007u) << 9u)) * half2(16384.0h);
                simdgroup_matrix<half, 8, 8> am;
                am.thread_elements()[0] = h2.x;
                am.thread_elements()[1] = h2.y;
                simdgroup_multiply_accumulate(acc0, am, bm, acc0);
            }
            {
                uint s = w1 >> (4u * j);
                half2 h2 = as_type<half2>(((s & 0x00080008u) << 12u) | ((s & 0x00070007u) << 9u)) * half2(16384.0h);
                simdgroup_matrix<half, 8, 8> am;
                am.thread_elements()[0] = h2.x;
                am.thread_elements()[1] = h2.y;
                simdgroup_multiply_accumulate(acc1, am, bm, acc1);
            }
        }
        float sc0 = ue8m0_to_f32(w1_scales[s_row0 + blk]);
        float sc1 = ue8m0_to_f32(w1_scales[s_row1 + blk]);
        out0 = fma(float2(sc0), float2(acc0.thread_elements()[0], acc0.thread_elements()[1]), out0);
        out1 = fma(float2(sc1), float2(acc1.thread_elements()[0], acc1.thread_elements()[1]), out1);
    }

    part[sg_id * 32u + lane] = out0;
    part[(4u + sg_id) * 32u + lane] = out1;
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (sg_id == 0u) {
        float2 v0 = part[lane] + part[32u + lane] + part[64u + lane] + part[96u + lane];
        float2 v1 = part[128u + lane] + part[160u + lane] + part[192u + lane] + part[224u + lane];
        uint n0_out = nbase + fm;
        uint n1_out = nbase + 8u + fm;
        if (n0_out < p.out_dim) {
            if (c0_ok) {
                ulong dst = ((ulong)bk.rows[fn] * p.top_k + bk.k_slots[fn]) * p.out_dim + n0_out;
                out_hid[dst] = half(clamped_sq_relu(v0.x, p.clamp_lim));
            }
            if (c1_ok) {
                ulong dst = ((ulong)bk.rows[fn + 1u] * p.top_k + bk.k_slots[fn + 1u]) * p.out_dim + n0_out;
                out_hid[dst] = half(clamped_sq_relu(v0.y, p.clamp_lim));
            }
        }
        if (n1_out < p.out_dim) {
            if (c0_ok) {
                ulong dst = ((ulong)bk.rows[fn] * p.top_k + bk.k_slots[fn]) * p.out_dim + n1_out;
                out_hid[dst] = half(clamped_sq_relu(v1.x, p.clamp_lim));
            }
            if (c1_ok) {
                ulong dst = ((ulong)bk.rows[fn + 1u] * p.top_k + bk.k_slots[fn + 1u]) * p.out_dim + n1_out;
                out_hid[dst] = half(clamped_sq_relu(v1.y, p.clamp_lim));
            }
        }
    }
}

// Coalesced MXFP4 switch_mlp.w2 (16 output rows/TG):
//   - count == 1, 2: 4 rows/SG (`RPS=4, NSG=4`) + native FP16 `expert_hid` (HALVES activation L1 loads!)
//   - count >= 3 (3..=8): Apple9 hardware `simdgroup_matrix<half, 8, 8>` (`CT=2`, 16 rows x 8 tokens,
//     4-way split-K across the 4 simdgroups, native FP16 `half4` loads -> ZERO bf16 converts!)
// Dispatched indirectly with { (out_dim + 15) / 16, num_buckets, 1 }, tg=(32, 4, 1).
kernel void moe_mxfp4_w2_coalesced(
    device const half*         expert_hid [[buffer(0)]], // [M, top_k, in_dim=4096] FP16
    device const uint*         w2_u32     [[buffer(1)]], // [E, out_dim=768, in_dim/8]
    device const uchar*        w2_scales  [[buffer(2)]], // [E, out_dim=768, in_dim/32]
    device const ExpertBucket* buckets    [[buffer(3)]], // [num_buckets]
    device       float*        expert_out [[buffer(4)]], // [M, top_k, out_dim=768] FP32
    constant MoeMxFp4Params& p            [[buffer(5)]],
    uint2 tg_id [[threadgroup_position_in_grid]],
    uint  sg_id [[simdgroup_index_in_threadgroup]],
    uint  lane  [[thread_index_in_simdgroup]])
{
    threadgroup float2 part[4u * 4u * 32u]; // 4 KB split-K reduction buffer (supports up to 16-token super-buckets!)

    uint b = tg_id.y;
    device const ExpertBucket& bk = buckets[b];
    uint count = bk.count;
    if (count == 0u) return;
    // Atomic hit order can move any row into a short final bucket.
    // Use the masked matrix path there, just as in the full bucket.
    bool split_tail = count <= 2u && b > 0u && buckets[b - 1u].expert_id == bk.expert_id;

    uint nbase = tg_id.x * 16u;
    uint num_blocks = p.in_dim >> 5u;
    uint words_per_row = p.in_dim >> 3u;

    // Fast path count == 1: 4 rows/SG, ZERO barriers, native FP16 expert_hid reused across 4 rows!
    if (count == 1u && !split_tail) {
        uint n0 = nbase + sg_id * 4u;
        if (n0 >= p.out_dim) return;
        bool has1 = (n0 + 1u) < p.out_dim;
        bool has2 = (n0 + 2u) < p.out_dim;
        bool has3 = (n0 + 3u) < p.out_dim;

        device const half* h_row = expert_hid + ((ulong)bk.rows[0] * p.top_k + bk.k_slots[0]) * p.in_dim;
        ulong row0 = (ulong)bk.expert_id * p.out_dim + n0;
        device const uint*  w0_row = w2_u32 + row0 * words_per_row;
        device const uchar* s0_row = w2_scales + row0 * num_blocks;
        device const uint*  w1_row = has1 ? (w0_row + words_per_row) : w0_row;
        device const uchar* s1_row = has1 ? (s0_row + num_blocks) : s0_row;
        device const uint*  w2_row = has2 ? (w1_row + words_per_row) : w0_row;
        device const uchar* s2_row = has2 ? (s1_row + num_blocks) : s0_row;
        device const uint*  w3_row = has3 ? (w2_row + words_per_row) : w0_row;
        device const uchar* s3_row = has3 ? (s2_row + num_blocks) : s0_row;

        float acc0 = 0.0f, acc1 = 0.0f, acc2 = 0.0f, acc3 = 0.0f;
        for (uint blk = lane; blk < num_blocks; blk += 32u) {
            device const half* hp = h_row + blk * 32u;
            uint4 w0 = *reinterpret_cast<device const uint4*>(w0_row + blk * 4u);
            uint4 w1 = has1 ? *reinterpret_cast<device const uint4*>(w1_row + blk * 4u) : uint4(0u);
            uint4 w2 = has2 ? *reinterpret_cast<device const uint4*>(w2_row + blk * 4u) : uint4(0u);
            uint4 w3 = has3 ? *reinterpret_cast<device const uint4*>(w3_row + blk * 4u) : uint4(0u);

            float d0 = 0.0f, d1 = 0.0f, d2 = 0.0f, d3 = 0.0f;
            {
                half4 x0 = *reinterpret_cast<device const half4*>(hp) * half(16.0h);
                half4 x1 = *reinterpret_cast<device const half4*>(hp + 4u) * half(16.0h);
                half4 x2 = *reinterpret_cast<device const half4*>(hp + 8u) * half(16.0h);
                half4 x3 = *reinterpret_cast<device const half4*>(hp + 12u) * half(16.0h);
                half4 xa0 = half4(x0.x, x1.x, x0.y, x1.y), xb0 = half4(x0.z, x1.z, x0.w, x1.w);
                half4 xa1 = half4(x2.x, x3.x, x2.y, x3.y), xb1 = half4(x2.z, x3.z, x2.w, x3.w);
                d0 += dot_mxfp4_h16_fast(uint2(w0.x, w0.y), xa0, xb0, xa1, xb1);
                if (has1) d1 += dot_mxfp4_h16_fast(uint2(w1.x, w1.y), xa0, xb0, xa1, xb1);
                if (has2) d2 += dot_mxfp4_h16_fast(uint2(w2.x, w2.y), xa0, xb0, xa1, xb1);
                if (has3) d3 += dot_mxfp4_h16_fast(uint2(w3.x, w3.y), xa0, xb0, xa1, xb1);
            }
            {
                half4 x0 = *reinterpret_cast<device const half4*>(hp + 16u) * half(16.0h);
                half4 x1 = *reinterpret_cast<device const half4*>(hp + 20u) * half(16.0h);
                half4 x2 = *reinterpret_cast<device const half4*>(hp + 24u) * half(16.0h);
                half4 x3 = *reinterpret_cast<device const half4*>(hp + 28u) * half(16.0h);
                half4 xa0 = half4(x0.x, x1.x, x0.y, x1.y), xb0 = half4(x0.z, x1.z, x0.w, x1.w);
                half4 xa1 = half4(x2.x, x3.x, x2.y, x3.y), xb1 = half4(x2.z, x3.z, x2.w, x3.w);
                d0 += dot_mxfp4_h16_fast(uint2(w0.z, w0.w), xa0, xb0, xa1, xb1);
                if (has1) d1 += dot_mxfp4_h16_fast(uint2(w1.z, w1.w), xa0, xb0, xa1, xb1);
                if (has2) d2 += dot_mxfp4_h16_fast(uint2(w2.z, w2.w), xa0, xb0, xa1, xb1);
                if (has3) d3 += dot_mxfp4_h16_fast(uint2(w3.z, w3.w), xa0, xb0, xa1, xb1);
            }
            acc0 = fma(d0, ue8m0_to_f32_shift(s0_row[blk], 10u), acc0);
            if (has1) acc1 = fma(d1, ue8m0_to_f32_shift(s1_row[blk], 10u), acc1);
            if (has2) acc2 = fma(d2, ue8m0_to_f32_shift(s2_row[blk], 10u), acc2);
            if (has3) acc3 = fma(d3, ue8m0_to_f32_shift(s3_row[blk], 10u), acc3);
        }
        float rw = bk.weights[0];
        float t0 = simd_sum(acc0) * rw;
        float t1 = has1 ? (simd_sum(acc1) * rw) : 0.0f;
        float t2 = has2 ? (simd_sum(acc2) * rw) : 0.0f;
        float t3 = has3 ? (simd_sum(acc3) * rw) : 0.0f;
        if (lane == 0u) {
            ulong dst = ((ulong)bk.rows[0] * p.top_k + bk.k_slots[0]) * p.out_dim + n0;
            expert_out[dst] = t0;
            if (has1) expert_out[dst + 1u] = t1;
            if (has2) expert_out[dst + 2u] = t2;
            if (has3) expert_out[dst + 3u] = t3;
        }
        return;
    }

    // Fast path count == 2: 4 rows/SG, ZERO barriers, native FP16 expert_hid!
    if (count == 2u && !split_tail) {
        uint n0 = nbase + sg_id * 4u;
        if (n0 >= p.out_dim) return;
        bool has1 = (n0 + 1u) < p.out_dim;
        bool has2 = (n0 + 2u) < p.out_dim;
        bool has3 = (n0 + 3u) < p.out_dim;

        device const half* h0_row = expert_hid + ((ulong)bk.rows[0] * p.top_k + bk.k_slots[0]) * p.in_dim;
        device const half* h1_row = expert_hid + ((ulong)bk.rows[1] * p.top_k + bk.k_slots[1]) * p.in_dim;
        ulong row0 = (ulong)bk.expert_id * p.out_dim + n0;
        device const uint*  w0_row = w2_u32 + row0 * words_per_row;
        device const uchar* s0_row = w2_scales + row0 * num_blocks;
        device const uint*  w1_row = has1 ? (w0_row + words_per_row) : w0_row;
        device const uchar* s1_row = has1 ? (s0_row + num_blocks) : s0_row;
        device const uint*  w2_row = has2 ? (w1_row + words_per_row) : w0_row;
        device const uchar* s2_row = has2 ? (s1_row + num_blocks) : s0_row;
        device const uint*  w3_row = has3 ? (w2_row + words_per_row) : w0_row;
        device const uchar* s3_row = has3 ? (s2_row + num_blocks) : s0_row;

        float a0_0 = 0.0f, a0_1 = 0.0f;
        float a1_0 = 0.0f, a1_1 = 0.0f;
        float a2_0 = 0.0f, a2_1 = 0.0f;
        float a3_0 = 0.0f, a3_1 = 0.0f;
        for (uint blk = lane; blk < num_blocks; blk += 32u) {
            uint h_base = blk * 32u;
            uint4 w0 = *reinterpret_cast<device const uint4*>(w0_row + blk * 4u);
            uint4 w1 = has1 ? *reinterpret_cast<device const uint4*>(w1_row + blk * 4u) : uint4(0u);
            uint4 w2 = has2 ? *reinterpret_cast<device const uint4*>(w2_row + blk * 4u) : uint4(0u);
            uint4 w3 = has3 ? *reinterpret_cast<device const uint4*>(w3_row + blk * 4u) : uint4(0u);

            float d0_0 = 0.0f, d0_1 = 0.0f, d1_0 = 0.0f, d1_1 = 0.0f;
            float d2_0 = 0.0f, d2_1 = 0.0f, d3_0 = 0.0f, d3_1 = 0.0f;
            for (uint half_i = 0u; half_i < 2u; ++half_i) {
                uint off = h_base + half_i * 16u;
                half4 u0 = *reinterpret_cast<device const half4*>(h0_row + off) * half(16.0h);
                half4 u1 = *reinterpret_cast<device const half4*>(h0_row + off + 4u) * half(16.0h);
                half4 u2 = *reinterpret_cast<device const half4*>(h0_row + off + 8u) * half(16.0h);
                half4 u3 = *reinterpret_cast<device const half4*>(h0_row + off + 12u) * half(16.0h);
                half4 v0 = *reinterpret_cast<device const half4*>(h1_row + off) * half(16.0h);
                half4 v1 = *reinterpret_cast<device const half4*>(h1_row + off + 4u) * half(16.0h);
                half4 v2 = *reinterpret_cast<device const half4*>(h1_row + off + 8u) * half(16.0h);
                half4 v3 = *reinterpret_cast<device const half4*>(h1_row + off + 12u) * half(16.0h);
                half4 ua0 = half4(u0.x, u1.x, u0.y, u1.y), ub0 = half4(u0.z, u1.z, u0.w, u1.w);
                half4 ua1 = half4(u2.x, u3.x, u2.y, u3.y), ub1 = half4(u2.z, u3.z, u2.w, u3.w);
                half4 va0 = half4(v0.x, v1.x, v0.y, v1.y), vb0 = half4(v0.z, v1.z, v0.w, v1.w);
                half4 va1 = half4(v2.x, v3.x, v2.y, v3.y), vb1 = half4(v2.z, v3.z, v2.w, v3.w);

                uint2 r0 = (half_i == 0u) ? uint2(w0.x, w0.y) : uint2(w0.z, w0.w);
                float2 p0 = dot2_mxfp4_u32_fast(r0.x, ua0, ub0, va0, vb0) + dot2_mxfp4_u32_fast(r0.y, ua1, ub1, va1, vb1);
                d0_0 += p0.x; d0_1 += p0.y;
                if (has1) {
                    uint2 r = (half_i == 0u) ? uint2(w1.x, w1.y) : uint2(w1.z, w1.w);
                    float2 p1 = dot2_mxfp4_u32_fast(r.x, ua0, ub0, va0, vb0) + dot2_mxfp4_u32_fast(r.y, ua1, ub1, va1, vb1);
                    d1_0 += p1.x; d1_1 += p1.y;
                }
                if (has2) {
                    uint2 r = (half_i == 0u) ? uint2(w2.x, w2.y) : uint2(w2.z, w2.w);
                    float2 p2 = dot2_mxfp4_u32_fast(r.x, ua0, ub0, va0, vb0) + dot2_mxfp4_u32_fast(r.y, ua1, ub1, va1, vb1);
                    d2_0 += p2.x; d2_1 += p2.y;
                }
                if (has3) {
                    uint2 r = (half_i == 0u) ? uint2(w3.x, w3.y) : uint2(w3.z, w3.w);
                    float2 p3 = dot2_mxfp4_u32_fast(r.x, ua0, ub0, va0, vb0) + dot2_mxfp4_u32_fast(r.y, ua1, ub1, va1, vb1);
                    d3_0 += p3.x; d3_1 += p3.y;
                }
            }
            float sc0 = ue8m0_to_f32_shift(s0_row[blk], 10u);
            a0_0 = fma(d0_0, sc0, a0_0); a0_1 = fma(d0_1, sc0, a0_1);
            if (has1) { float sc = ue8m0_to_f32_shift(s1_row[blk], 10u); a1_0 = fma(d1_0, sc, a1_0); a1_1 = fma(d1_1, sc, a1_1); }
            if (has2) { float sc = ue8m0_to_f32_shift(s2_row[blk], 10u); a2_0 = fma(d2_0, sc, a2_0); a2_1 = fma(d2_1, sc, a2_1); }
            if (has3) { float sc = ue8m0_to_f32_shift(s3_row[blk], 10u); a3_0 = fma(d3_0, sc, a3_0); a3_1 = fma(d3_1, sc, a3_1); }
        }
        float rw0 = bk.weights[0], rw1 = bk.weights[1];
        float t0_0 = simd_sum(a0_0) * rw0, t0_1 = simd_sum(a0_1) * rw1;
        float t1_0 = has1 ? (simd_sum(a1_0) * rw0) : 0.0f, t1_1 = has1 ? (simd_sum(a1_1) * rw1) : 0.0f;
        float t2_0 = has2 ? (simd_sum(a2_0) * rw0) : 0.0f, t2_1 = has2 ? (simd_sum(a2_1) * rw1) : 0.0f;
        float t3_0 = has3 ? (simd_sum(a3_0) * rw0) : 0.0f, t3_1 = has3 ? (simd_sum(a3_1) * rw1) : 0.0f;
        if (lane == 0u) {
            ulong d0 = ((ulong)bk.rows[0] * p.top_k + bk.k_slots[0]) * p.out_dim + n0;
            ulong d1 = ((ulong)bk.rows[1] * p.top_k + bk.k_slots[1]) * p.out_dim + n0;
            expert_out[d0] = t0_0; expert_out[d1] = t0_1;
            if (has1) { expert_out[d0 + 1u] = t1_0; expert_out[d1 + 1u] = t1_1; }
            if (has2) { expert_out[d0 + 2u] = t2_0; expert_out[d1 + 2u] = t2_1; }
            if (has3) { expert_out[d0 + 3u] = t3_0; expert_out[d1 + 3u] = t3_1; }
        }
        return;
    }

    // count >= 3 or split tail: Apple9 `simdgroup_matrix<half, 8, 8>` (3..8 -> 16x8, 9..16 -> 16x16 super-bucket halving HBM!)
    uint qid = lane >> 2u;
    uint fm  = (qid & 4u) | ((lane >> 1u) & 3u);
    uint fn  = ((qid & 2u) << 1u) | ((lane & 1u) << 1u);

    uint kx = (fm >> 1u) * 8u + (fm & 1u) * 4u;
    uint n_idx0 = min(nbase + fm, p.out_dim - 1u);
    uint n_idx1 = min(nbase + 8u + fm, p.out_dim - 1u);
    ulong w_row0 = ((ulong)bk.expert_id * p.out_dim + n_idx0) * words_per_row;
    ulong w_row1 = ((ulong)bk.expert_id * p.out_dim + n_idx1) * words_per_row;
    ulong s_row0 = ((ulong)bk.expert_id * p.out_dim + n_idx0) * num_blocks;
    ulong s_row1 = ((ulong)bk.expert_id * p.out_dim + n_idx1) * num_blocks;

    if (count > 8u) {
        uint c10 = min(8u + fn, count - 1u);
        uint c11 = min(9u + fn, count - 1u);
        bool r1_c0 = (8u + fn) < count;
        bool r1_c1 = (9u + fn) < count;
        device const half* h0a = expert_hid + ((ulong)bk.rows[fn] * p.top_k + bk.k_slots[fn]) * p.in_dim + kx;
        device const half* h0b = expert_hid + ((ulong)bk.rows[fn + 1u] * p.top_k + bk.k_slots[fn + 1u]) * p.in_dim + kx;
        device const half* h1a = expert_hid + ((ulong)bk.rows[c10] * p.top_k + bk.k_slots[c10]) * p.in_dim + kx;
        device const half* h1b = expert_hid + ((ulong)bk.rows[c11] * p.top_k + bk.k_slots[c11]) * p.in_dim + kx;

        float2 o00 = float2(0.0f), o01 = float2(0.0f);
        float2 o10 = float2(0.0f), o11 = float2(0.0f);

        for (uint blk = sg_id; blk < num_blocks; blk += 4u) {
            uint kq = blk * 32u;
            half4 va0 = *reinterpret_cast<device const half4*>(h0a + kq);
            half4 vb0 = *reinterpret_cast<device const half4*>(h0b + kq);
            half4 va1 = *reinterpret_cast<device const half4*>(h1a + kq);
            half4 vb1 = *reinterpret_cast<device const half4*>(h1b + kq);

            uint w_off = blk * 4u + (fn >> 1u);
            uint w0 = w2_u32[w_row0 + w_off];
            uint w1 = w2_u32[w_row1 + w_off];

            simdgroup_matrix<float, 8, 8> a00(0.0f), a01(0.0f), a10(0.0f), a11(0.0f);
            #pragma unroll
            for (uint j = 0u; j < 4u; ++j) {
                simdgroup_matrix<half, 8, 8> bm0, bm1;
                bm0.thread_elements()[0] = va0[j]; bm0.thread_elements()[1] = vb0[j];
                bm1.thread_elements()[0] = va1[j]; bm1.thread_elements()[1] = vb1[j];
                {
                    uint s = w0 >> (4u * j);
                    half2 h2 = as_type<half2>(((s & 0x00080008u) << 12u) | ((s & 0x00070007u) << 9u)) * half2(16384.0h);
                    simdgroup_matrix<half, 8, 8> am;
                    am.thread_elements()[0] = h2.x; am.thread_elements()[1] = h2.y;
                    simdgroup_multiply_accumulate(a00, am, bm0, a00);
                    simdgroup_multiply_accumulate(a10, am, bm1, a10);
                }
                {
                    uint s = w1 >> (4u * j);
                    half2 h2 = as_type<half2>(((s & 0x00080008u) << 12u) | ((s & 0x00070007u) << 9u)) * half2(16384.0h);
                    simdgroup_matrix<half, 8, 8> am;
                    am.thread_elements()[0] = h2.x; am.thread_elements()[1] = h2.y;
                    simdgroup_multiply_accumulate(a01, am, bm0, a01);
                    simdgroup_multiply_accumulate(a11, am, bm1, a11);
                }
            }
            float sc0 = ue8m0_to_f32(w2_scales[s_row0 + blk]);
            float sc1 = ue8m0_to_f32(w2_scales[s_row1 + blk]);
            o00 = fma(float2(sc0), float2(a00.thread_elements()[0], a00.thread_elements()[1]), o00);
            o10 = fma(float2(sc0), float2(a10.thread_elements()[0], a10.thread_elements()[1]), o10);
            o01 = fma(float2(sc1), float2(a01.thread_elements()[0], a01.thread_elements()[1]), o01);
            o11 = fma(float2(sc1), float2(a11.thread_elements()[0], a11.thread_elements()[1]), o11);
        }

        part[(0u * 4u + sg_id) * 32u + lane] = o00;
        part[(1u * 4u + sg_id) * 32u + lane] = o01;
        part[(2u * 4u + sg_id) * 32u + lane] = o10;
        part[(3u * 4u + sg_id) * 32u + lane] = o11;
        threadgroup_barrier(mem_flags::mem_threadgroup);

        if (sg_id == 0u) {
            float2 v00 = part[lane] + part[32u + lane] + part[64u + lane] + part[96u + lane];
            float2 v01 = part[128u + lane] + part[160u + lane] + part[192u + lane] + part[224u + lane];
            float2 v10 = part[256u + lane] + part[288u + lane] + part[320u + lane] + part[352u + lane];
            float2 v11 = part[384u + lane] + part[416u + lane] + part[448u + lane] + part[480u + lane];
            float rw00 = bk.weights[fn], rw01 = bk.weights[fn + 1u];
            float rw10 = bk.weights[c10], rw11 = bk.weights[c11];
            uint n0_out = nbase + fm;
            uint n1_out = nbase + 8u + fm;
            if (n0_out < p.out_dim) {
                expert_out[((ulong)bk.rows[fn] * p.top_k + bk.k_slots[fn]) * p.out_dim + n0_out] = v00.x * rw00;
                expert_out[((ulong)bk.rows[fn + 1u] * p.top_k + bk.k_slots[fn + 1u]) * p.out_dim + n0_out] = v00.y * rw01;
                if (r1_c0) expert_out[((ulong)bk.rows[c10] * p.top_k + bk.k_slots[c10]) * p.out_dim + n0_out] = v10.x * rw10;
                if (r1_c1) expert_out[((ulong)bk.rows[c11] * p.top_k + bk.k_slots[c11]) * p.out_dim + n0_out] = v10.y * rw11;
            }
            if (n1_out < p.out_dim) {
                expert_out[((ulong)bk.rows[fn] * p.top_k + bk.k_slots[fn]) * p.out_dim + n1_out] = v01.x * rw00;
                expert_out[((ulong)bk.rows[fn + 1u] * p.top_k + bk.k_slots[fn + 1u]) * p.out_dim + n1_out] = v01.y * rw01;
                if (r1_c0) expert_out[((ulong)bk.rows[c10] * p.top_k + bk.k_slots[c10]) * p.out_dim + n1_out] = v11.x * rw10;
                if (r1_c1) expert_out[((ulong)bk.rows[c11] * p.top_k + bk.k_slots[c11]) * p.out_dim + n1_out] = v11.y * rw11;
            }
        }
        return;
    }

    bool c0_ok = fn < count;
    bool c1_ok = (fn + 1u) < count;
    uint c0_idx = min(fn, count - 1u);
    uint c1_idx = min(fn + 1u, count - 1u);
    device const half* h0_base = expert_hid + ((ulong)bk.rows[c0_idx] * p.top_k + bk.k_slots[c0_idx]) * p.in_dim + kx;
    device const half* h1_base = expert_hid + ((ulong)bk.rows[c1_idx] * p.top_k + bk.k_slots[c1_idx]) * p.in_dim + kx;

    float2 out0 = float2(0.0f);
    float2 out1 = float2(0.0f);

    for (uint blk = sg_id; blk < num_blocks; blk += 4u) {
        uint kq = blk * 32u;
        half4 va = *reinterpret_cast<device const half4*>(h0_base + kq);
        half4 vb = *reinterpret_cast<device const half4*>(h1_base + kq);

        uint w_off = blk * 4u + (fn >> 1u);
        uint w0 = w2_u32[w_row0 + w_off];
        uint w1 = w2_u32[w_row1 + w_off];

        simdgroup_matrix<float, 8, 8> acc0(0.0f);
        simdgroup_matrix<float, 8, 8> acc1(0.0f);
        #pragma unroll
        for (uint j = 0u; j < 4u; ++j) {
            simdgroup_matrix<half, 8, 8> bm;
            bm.thread_elements()[0] = va[j];
            bm.thread_elements()[1] = vb[j];
            {
                uint s = w0 >> (4u * j);
                half2 h2 = as_type<half2>(((s & 0x00080008u) << 12u) | ((s & 0x00070007u) << 9u)) * half2(16384.0h);
                simdgroup_matrix<half, 8, 8> am;
                am.thread_elements()[0] = h2.x;
                am.thread_elements()[1] = h2.y;
                simdgroup_multiply_accumulate(acc0, am, bm, acc0);
            }
            {
                uint s = w1 >> (4u * j);
                half2 h2 = as_type<half2>(((s & 0x00080008u) << 12u) | ((s & 0x00070007u) << 9u)) * half2(16384.0h);
                simdgroup_matrix<half, 8, 8> am;
                am.thread_elements()[0] = h2.x;
                am.thread_elements()[1] = h2.y;
                simdgroup_multiply_accumulate(acc1, am, bm, acc1);
            }
        }
        float sc0 = ue8m0_to_f32(w2_scales[s_row0 + blk]);
        float sc1 = ue8m0_to_f32(w2_scales[s_row1 + blk]);
        out0 = fma(float2(sc0), float2(acc0.thread_elements()[0], acc0.thread_elements()[1]), out0);
        out1 = fma(float2(sc1), float2(acc1.thread_elements()[0], acc1.thread_elements()[1]), out1);
    }

    part[sg_id * 32u + lane] = out0;
    part[(4u + sg_id) * 32u + lane] = out1;
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (sg_id == 0u) {
        float2 v0 = part[lane] + part[32u + lane] + part[64u + lane] + part[96u + lane];
        float2 v1 = part[128u + lane] + part[160u + lane] + part[192u + lane] + part[224u + lane];
        float rw0 = bk.weights[c0_idx];
        float rw1 = bk.weights[c1_idx];
        uint n0_out = nbase + fm;
        uint n1_out = nbase + 8u + fm;
        if (n0_out < p.out_dim) {
            if (c0_ok) {
                ulong dst = ((ulong)bk.rows[c0_idx] * p.top_k + bk.k_slots[c0_idx]) * p.out_dim + n0_out;
                expert_out[dst] = v0.x * rw0;
            }
            if (c1_ok) {
                ulong dst = ((ulong)bk.rows[c1_idx] * p.top_k + bk.k_slots[c1_idx]) * p.out_dim + n0_out;
                expert_out[dst] = v0.y * rw1;
            }
        }
        if (n1_out < p.out_dim) {
            if (c0_ok) {
                ulong dst = ((ulong)bk.rows[c0_idx] * p.top_k + bk.k_slots[c0_idx]) * p.out_dim + n1_out;
                expert_out[dst] = v1.x * rw0;
            }
            if (c1_ok) {
                ulong dst = ((ulong)bk.rows[c1_idx] * p.top_k + bk.k_slots[c1_idx]) * p.out_dim + n1_out;
                expert_out[dst] = v1.y * rw1;
            }
        }
    }
}

// ----------------------------------------------------------------------------
// MP7-1: Compile-time `template<uint CNT>` Zero-Spill, Zero-SRAM, Zero-Barrier
//        100%-Coalesced MXFP4 Coalesced MoE Decode (`M = 2..12`, `tg=(32, 4, 1)`, 8 rows/TG)!
// Eliminates strided `simdgroup_matrix` + 4-way split-K barrier for `count = 3..12`.
// Every token computes identical lane-order FP32 dot math (100% bucket-order invariant!).
// ----------------------------------------------------------------------------

template<uint CNT>
static inline void moe_w1_dedup_tile(
    device const bfloat*       latent_in,
    device const uint*         w0_row,
    device const uchar*        s0_row,
    device const uint*         w1_row,
    device const uchar*        s1_row,
    device const ExpertBucket& bk,
    device       half*         out_hid,
    constant MoeMxFp4Params&   p,
    uint                       base,
    uint                       n0,
    bool                       has1,
    uint                       words_per_row,
    uint                       lane)
{
    uint x_off[CNT];
    float a0[CNT];
    float a1[CNT];
    #pragma unroll
    for (uint c = 0u; c < CNT; ++c) {
        x_off[c] = bk.rows[base + c] * p.in_dim;
        a0[c] = 0.0f;
        a1[c] = 0.0f;
    }

    for (uint wi = lane; wi < words_per_row; wi += 32u) {
        uint blk = wi >> 2u;
        uint raw0 = w0_row[wi];
        uint raw1 = has1 ? w1_row[wi] : 0u;
        half4 q0a = half4(E2M1_PAIR_H[raw0 & 0xFFu], E2M1_PAIR_H[(raw0 >> 8u) & 0xFFu]);
        half4 q0b = half4(E2M1_PAIR_H[(raw0 >> 16u) & 0xFFu], E2M1_PAIR_H[raw0 >> 24u]);
        half4 q1a = has1 ? half4(E2M1_PAIR_H[raw1 & 0xFFu], E2M1_PAIR_H[(raw1 >> 8u) & 0xFFu]) : half4(0.0h);
        half4 q1b = has1 ? half4(E2M1_PAIR_H[(raw1 >> 16u) & 0xFFu], E2M1_PAIR_H[raw1 >> 24u]) : half4(0.0h);
        float sc0 = ue8m0_to_f32(s0_row[blk]);
        float sc1 = has1 ? ue8m0_to_f32(s1_row[blk]) : 0.0f;
        uint x_col = wi * 8u;

        #pragma unroll
        for (uint c = 0u; c < CNT; ++c) {
            device const bfloat* xp = latent_in + x_off[c] + x_col;
            half4 x0 = half4(float4(*reinterpret_cast<device const bfloat4*>(xp)));
            half4 x1 = half4(float4(*reinterpret_cast<device const bfloat4*>(xp + 4u)));
            a0[c] = fma(float(dot(q0a, x0) + dot(q0b, x1)), sc0, a0[c]);
            if (has1) {
                a1[c] = fma(float(dot(q1a, x0) + dot(q1b, x1)), sc1, a1[c]);
            }
        }
    }

    #pragma unroll
    for (uint c = 0u; c < CNT; ++c) {
        float t0 = simd_sum(a0[c]);
        float t1 = has1 ? simd_sum(a1[c]) : 0.0f;
        if (lane == 0u) {
            ulong dst = ((ulong)bk.rows[base + c] * p.top_k + bk.k_slots[base + c]) * p.out_dim + n0;
            out_hid[dst] = half(clamped_sq_relu(t0, p.clamp_lim));
            if (has1) out_hid[dst + 1u] = half(clamped_sq_relu(t1, p.clamp_lim));
        }
    }
}

template<uint CNT>
static inline void moe_w2_dedup_tile(
    device const half*         expert_hid,
    device const uint*         w0_row,
    device const uchar*        s0_row,
    device const uint*         w1_row,
    device const uchar*        s1_row,
    device const ExpertBucket& bk,
    device       float*        expert_out,
    constant MoeMxFp4Params&   p,
    uint                       base,
    uint                       n0,
    bool                       has1,
    uint                       lane)
{
    ulong h_off[CNT];
    float a0[CNT];
    float a1[CNT];
    #pragma unroll
    for (uint c = 0u; c < CNT; ++c) {
        h_off[c] = ((ulong)bk.rows[base + c] * p.top_k + bk.k_slots[base + c]) * p.in_dim;
        a0[c] = 0.0f;
        a1[c] = 0.0f;
    }

    for (uint col = lane * 16u; col < p.in_dim; col += 512u) {
        uint blk = col >> 5u;
        uint wi = col >> 3u;
        uint2 raw0 = *reinterpret_cast<device const uint2*>(w0_row + wi);
        uint2 raw1 = has1 ? *reinterpret_cast<device const uint2*>(w1_row + wi) : uint2(0u);
        float sc0 = ue8m0_to_f32(s0_row[blk]);
        float sc1 = has1 ? ue8m0_to_f32(s1_row[blk]) : 0.0f;

        // First half (cols 0..7): keeps live weight registers at 8 (zero register spill up to CNT=6!)
        {
            half4 q0a = half4(E2M1_PAIR_H[raw0.x & 0xFFu], E2M1_PAIR_H[(raw0.x >> 8u) & 0xFFu]);
            half4 q0b = half4(E2M1_PAIR_H[(raw0.x >> 16u) & 0xFFu], E2M1_PAIR_H[raw0.x >> 24u]);
            half4 q1a = has1 ? half4(E2M1_PAIR_H[raw1.x & 0xFFu], E2M1_PAIR_H[(raw1.x >> 8u) & 0xFFu]) : half4(0.0h);
            half4 q1b = has1 ? half4(E2M1_PAIR_H[(raw1.x >> 16u) & 0xFFu], E2M1_PAIR_H[raw1.x >> 24u]) : half4(0.0h);
            #pragma unroll
            for (uint c = 0u; c < CNT; ++c) {
                device const half* hp = expert_hid + h_off[c] + col;
                half4 x0 = *reinterpret_cast<device const half4*>(hp);
                half4 x1 = *reinterpret_cast<device const half4*>(hp + 4u);
                a0[c] = fma(float(dot(q0a, x0) + dot(q0b, x1)), sc0, a0[c]);
                if (has1) {
                    a1[c] = fma(float(dot(q1a, x0) + dot(q1b, x1)), sc1, a1[c]);
                }
            }
        }
        // Second half (cols 8..15): same L1 cache line and same UE8M0 block scale!
        {
            half4 q0a = half4(E2M1_PAIR_H[raw0.y & 0xFFu], E2M1_PAIR_H[(raw0.y >> 8u) & 0xFFu]);
            half4 q0b = half4(E2M1_PAIR_H[(raw0.y >> 16u) & 0xFFu], E2M1_PAIR_H[raw0.y >> 24u]);
            half4 q1a = has1 ? half4(E2M1_PAIR_H[raw1.y & 0xFFu], E2M1_PAIR_H[(raw1.y >> 8u) & 0xFFu]) : half4(0.0h);
            half4 q1b = has1 ? half4(E2M1_PAIR_H[(raw1.y >> 16u) & 0xFFu], E2M1_PAIR_H[raw1.y >> 24u]) : half4(0.0h);
            #pragma unroll
            for (uint c = 0u; c < CNT; ++c) {
                device const half* hp = expert_hid + h_off[c] + col + 8u;
                half4 x2 = *reinterpret_cast<device const half4*>(hp);
                half4 x3 = *reinterpret_cast<device const half4*>(hp + 4u);
                a0[c] = fma(float(dot(q0a, x2) + dot(q0b, x3)), sc0, a0[c]);
                if (has1) {
                    a1[c] = fma(float(dot(q1a, x2) + dot(q1b, x3)), sc1, a1[c]);
                }
            }
        }
    }

    #pragma unroll
    for (uint c = 0u; c < CNT; ++c) {
        float rw = bk.weights[base + c];
        float t0 = simd_sum(a0[c]) * rw;
        float t1 = has1 ? (simd_sum(a1[c]) * rw) : 0.0f;
        if (lane == 0u) {
            ulong dst = ((ulong)bk.rows[base + c] * p.top_k + bk.k_slots[base + c]) * p.out_dim + n0;
            expert_out[dst] = t0;
            if (has1) expert_out[dst + 1u] = t1;
        }
    }
}

// Zero-SRAM, zero-barrier, zero-spill coalesced MXFP4 w1 (`M = 2..12`, 8 rows/TG, `tg=(32, 4, 1)`)!
// Indirect grid: `{ (out_dim + 7) / 8, num_buckets, 1 }`, `tg = (32, 4, 1)`.
kernel void moe_mxfp4_w1_act_coalesced_decode(
    device const bfloat*       latent_in [[buffer(0)]],
    device const uint*         w1_u32    [[buffer(1)]],
    device const uchar*        w1_scales [[buffer(2)]],
    device const ExpertBucket* buckets   [[buffer(3)]],
    device       half*         out_hid   [[buffer(4)]],
    constant MoeMxFp4Params& p           [[buffer(5)]],
    uint2 tg_id [[threadgroup_position_in_grid]],
    uint  sg_id [[simdgroup_index_in_threadgroup]],
    uint  lane  [[thread_index_in_simdgroup]])
{
    uint b = tg_id.y;
    device const ExpertBucket& bk = buckets[b];
    uint count = bk.count;
    if (count == 0u) return;

    uint n0 = tg_id.x * 8u + sg_id * 2u;
    if (n0 >= p.out_dim) return;
    bool has1 = (n0 + 1u) < p.out_dim;

    uint num_blocks = p.in_dim >> 5u;
    uint words_per_row = p.in_dim >> 3u;
    ulong row0 = (ulong)bk.expert_id * p.out_dim + n0;
    device const uint*  w0_row = w1_u32 + row0 * words_per_row;
    device const uchar* s0_row = w1_scales + row0 * num_blocks;
    device const uint*  w1_row = has1 ? (w0_row + words_per_row) : w0_row;
    device const uchar* s1_row = has1 ? (s0_row + num_blocks) : s0_row;

    switch (count) {
        case 1u: moe_w1_dedup_tile<1u>(latent_in, w0_row, s0_row, w1_row, s1_row, bk, out_hid, p, 0u, n0, has1, words_per_row, lane); return;
        case 2u: moe_w1_dedup_tile<2u>(latent_in, w0_row, s0_row, w1_row, s1_row, bk, out_hid, p, 0u, n0, has1, words_per_row, lane); return;
        case 3u: moe_w1_dedup_tile<3u>(latent_in, w0_row, s0_row, w1_row, s1_row, bk, out_hid, p, 0u, n0, has1, words_per_row, lane); return;
        case 4u: moe_w1_dedup_tile<4u>(latent_in, w0_row, s0_row, w1_row, s1_row, bk, out_hid, p, 0u, n0, has1, words_per_row, lane); return;
        case 5u: moe_w1_dedup_tile<5u>(latent_in, w0_row, s0_row, w1_row, s1_row, bk, out_hid, p, 0u, n0, has1, words_per_row, lane); return;
        case 6u: moe_w1_dedup_tile<6u>(latent_in, w0_row, s0_row, w1_row, s1_row, bk, out_hid, p, 0u, n0, has1, words_per_row, lane); return;
        default: break;
    }

    uint base = 0u;
    while (base + 4u <= count) {
        moe_w1_dedup_tile<4u>(latent_in, w0_row, s0_row, w1_row, s1_row, bk, out_hid, p, base, n0, has1, words_per_row, lane);
        base += 4u;
    }
    uint rem = count - base;
    if (rem == 3u)      moe_w1_dedup_tile<3u>(latent_in, w0_row, s0_row, w1_row, s1_row, bk, out_hid, p, base, n0, has1, words_per_row, lane);
    else if (rem == 2u) moe_w1_dedup_tile<2u>(latent_in, w0_row, s0_row, w1_row, s1_row, bk, out_hid, p, base, n0, has1, words_per_row, lane);
    else if (rem == 1u) moe_w1_dedup_tile<1u>(latent_in, w0_row, s0_row, w1_row, s1_row, bk, out_hid, p, base, n0, has1, words_per_row, lane);
}

// Zero-SRAM, zero-barrier, zero-spill coalesced MXFP4 w2 (`M = 2..12`, 8 rows/TG, `tg=(32, 4, 1)`)!
// Indirect grid: `{ (out_dim + 7) / 8, num_buckets, 1 }`, `tg = (32, 4, 1)`.
kernel void moe_mxfp4_w2_coalesced_decode(
    device const half*         expert_hid [[buffer(0)]],
    device const uint*         w2_u32     [[buffer(1)]],
    device const uchar*        w2_scales  [[buffer(2)]],
    device const ExpertBucket* buckets    [[buffer(3)]],
    device       float*        expert_out [[buffer(4)]],
    constant MoeMxFp4Params& p            [[buffer(5)]],
    uint2 tg_id [[threadgroup_position_in_grid]],
    uint  sg_id [[simdgroup_index_in_threadgroup]],
    uint  lane  [[thread_index_in_simdgroup]])
{
    uint b = tg_id.y;
    device const ExpertBucket& bk = buckets[b];
    uint count = bk.count;
    if (count == 0u) return;

    uint n0 = tg_id.x * 8u + sg_id * 2u;
    if (n0 >= p.out_dim) return;
    bool has1 = (n0 + 1u) < p.out_dim;

    uint num_blocks = p.in_dim >> 5u;
    uint words_per_row = p.in_dim >> 3u;
    ulong row0 = (ulong)bk.expert_id * p.out_dim + n0;
    device const uint*  w0_row = w2_u32 + row0 * words_per_row;
    device const uchar* s0_row = w2_scales + row0 * num_blocks;
    device const uint*  w1_row = has1 ? (w0_row + words_per_row) : w0_row;
    device const uchar* s1_row = has1 ? (s0_row + num_blocks) : s0_row;

    switch (count) {
        case 1u: moe_w2_dedup_tile<1u>(expert_hid, w0_row, s0_row, w1_row, s1_row, bk, expert_out, p, 0u, n0, has1, lane); return;
        case 2u: moe_w2_dedup_tile<2u>(expert_hid, w0_row, s0_row, w1_row, s1_row, bk, expert_out, p, 0u, n0, has1, lane); return;
        case 3u: moe_w2_dedup_tile<3u>(expert_hid, w0_row, s0_row, w1_row, s1_row, bk, expert_out, p, 0u, n0, has1, lane); return;
        case 4u: moe_w2_dedup_tile<4u>(expert_hid, w0_row, s0_row, w1_row, s1_row, bk, expert_out, p, 0u, n0, has1, lane); return;
        case 5u: moe_w2_dedup_tile<5u>(expert_hid, w0_row, s0_row, w1_row, s1_row, bk, expert_out, p, 0u, n0, has1, lane); return;
        case 6u: moe_w2_dedup_tile<6u>(expert_hid, w0_row, s0_row, w1_row, s1_row, bk, expert_out, p, 0u, n0, has1, lane); return;
        default: break;
    }

    uint base = 0u;
    while (base + 4u <= count) {
        moe_w2_dedup_tile<4u>(expert_hid, w0_row, s0_row, w1_row, s1_row, bk, expert_out, p, base, n0, has1, lane);
        base += 4u;
    }
    uint rem = count - base;
    if (rem == 3u)      moe_w2_dedup_tile<3u>(expert_hid, w0_row, s0_row, w1_row, s1_row, bk, expert_out, p, base, n0, has1, lane);
    else if (rem == 2u) moe_w2_dedup_tile<2u>(expert_hid, w0_row, s0_row, w1_row, s1_row, bk, expert_out, p, base, n0, has1, lane);
    else if (rem == 1u) moe_w2_dedup_tile<1u>(expert_hid, w0_row, s0_row, w1_row, s1_row, bk, expert_out, p, base, n0, has1, lane);
}


// ----------------------------------------------------------------------------
// 8c. Magic Pass #5 High-Bandwidth Decode (RPS=2, uint2, 0-SRAM c1/c2p split)
//     & Cooperative-SRAM 64-Row/TG Prefill MXFP4 MoE Kernels!
// ----------------------------------------------------------------------------

// M==1 low-register RPS=2 w1_act with 256-entry byte-pair LUT (4 rows/TG, tg=(32, 2, 1))
kernel void moe_mxfp4_w1_act_rps2_lut(
    device const bfloat* latent_in [[buffer(0)]],
    device const uint*   w1_u32    [[buffer(1)]],
    device const uchar*  w1_scales [[buffer(2)]],
    device const uint*   topk_ids  [[buffer(3)]],
    device       half*   out_hid   [[buffer(4)]],
    constant MoeMxFp4Params& p     [[buffer(5)]],
    uint3 tg_id [[threadgroup_position_in_grid]],
    uint  sg_id [[simdgroup_index_in_threadgroup]],
    uint  lane  [[thread_index_in_simdgroup]])
{
    uint n0 = tg_id.x * 4u + sg_id * 2u;
    uint k_slot = tg_id.y;
    uint m = tg_id.z;
    if (m >= p.M || k_slot >= p.top_k || n0 >= p.out_dim) return;
    bool has1 = (n0 + 1u) < p.out_dim;

    uint expert = topk_ids[(ulong)m * p.top_k + k_slot];
    uint num_blocks = p.in_dim >> 5u;
    uint words_per_row = p.in_dim >> 3u;

    device const bfloat* x_row = latent_in + (ulong)m * p.in_dim;
    ulong row0 = (ulong)expert * p.out_dim + n0;
    device const uint*  w0_row = w1_u32 + row0 * words_per_row;
    device const uchar* s0_row = w1_scales + row0 * num_blocks;
    device const uint*  w1_row = has1 ? (w0_row + words_per_row) : w0_row;
    device const uchar* s1_row = has1 ? (s0_row + num_blocks) : s0_row;

    float acc0 = 0.0f, acc1 = 0.0f;
    for (uint wi = lane; wi < words_per_row; wi += 32u) {
        uint blk = wi >> 2u;
        device const bfloat* xp = x_row + wi * 8u;
        half4 x0 = half4(float4(*reinterpret_cast<device const bfloat4*>(xp)));
        half4 x1 = half4(float4(*reinterpret_cast<device const bfloat4*>(xp + 4u)));
        acc0 = fma(dot_mxfp4_u32_lut256(w0_row[wi], x0, x1), ue8m0_to_f32(s0_row[blk]), acc0);
        if (has1) acc1 = fma(dot_mxfp4_u32_lut256(w1_row[wi], x0, x1), ue8m0_to_f32(s1_row[blk]), acc1);
    }
    float t0 = simd_sum(acc0);
    float t1 = has1 ? simd_sum(acc1) : 0.0f;
    if (lane == 0u) {
        ulong base = ((ulong)m * p.top_k + k_slot) * p.out_dim + n0;
        out_hid[base] = half(clamped_sq_relu(t0, p.clamp_lim));
        if (has1) out_hid[base + 1u] = half(clamped_sq_relu(t1, p.clamp_lim));
    }
}

// M==1 low-register RPS=2, uint2 contiguous-32B-stride w2 (bit-hack variant)
kernel void moe_mxfp4_w2_rps2_fast(
    device const half*   expert_hid [[buffer(0)]],
    device const uint*   w2_u32     [[buffer(1)]],
    device const uchar*  w2_scales  [[buffer(2)]],
    device const uint*   topk_ids   [[buffer(3)]],
    device const float*  topk_w     [[buffer(4)]],
    device       float*  expert_out [[buffer(5)]],
    constant MoeMxFp4Params& p      [[buffer(6)]],
    uint3 tg_id [[threadgroup_position_in_grid]],
    uint  sg_id [[simdgroup_index_in_threadgroup]],
    uint  lane  [[thread_index_in_simdgroup]])
{
    uint n0 = tg_id.x * 4u + sg_id * 2u;
    uint k_slot = tg_id.y;
    uint m = tg_id.z;
    if (m >= p.M || k_slot >= p.top_k || n0 >= p.out_dim) return;
    bool has1 = (n0 + 1u) < p.out_dim;

    uint expert = topk_ids[(ulong)m * p.top_k + k_slot];
    float rw = topk_w[(ulong)m * p.top_k + k_slot];
    uint num_blocks = p.in_dim >> 5u;
    uint words_per_row = p.in_dim >> 3u;

    device const half* h_row = expert_hid + ((ulong)m * p.top_k + k_slot) * p.in_dim;
    ulong row0 = (ulong)expert * p.out_dim + n0;
    device const uint*  w0_row = w2_u32 + row0 * words_per_row;
    device const uchar* s0_row = w2_scales + row0 * num_blocks;
    device const uint*  w1_row = has1 ? (w0_row + words_per_row) : w0_row;
    device const uchar* s1_row = has1 ? (s0_row + num_blocks) : s0_row;

    float acc0 = 0.0f, acc1 = 0.0f;
    for (uint col = lane * 16u; col < p.in_dim; col += 512u) {
        uint blk = col >> 5u;
        uint wi = col >> 3u;
        uint2 raw0 = *reinterpret_cast<device const uint2*>(w0_row + wi);
        uint2 raw1 = has1 ? *reinterpret_cast<device const uint2*>(w1_row + wi) : uint2(0u);
        device const half* hp = h_row + col;
        half4 x0 = *reinterpret_cast<device const half4*>(hp) * half(16.0h);
        half4 x1 = *reinterpret_cast<device const half4*>(hp + 4u) * half(16.0h);
        half4 x2 = *reinterpret_cast<device const half4*>(hp + 8u) * half(16.0h);
        half4 x3 = *reinterpret_cast<device const half4*>(hp + 12u) * half(16.0h);
        half4 xa0 = half4(x0.x, x1.x, x0.y, x1.y), xb0 = half4(x0.z, x1.z, x0.w, x1.w);
        half4 xa1 = half4(x2.x, x3.x, x2.y, x3.y), xb1 = half4(x2.z, x3.z, x2.w, x3.w);
        acc0 = fma(dot_mxfp4_h16_fast(raw0, xa0, xb0, xa1, xb1), ue8m0_to_f32_shift(s0_row[blk], 10u), acc0);
        if (has1) acc1 = fma(dot_mxfp4_h16_fast(raw1, xa0, xb0, xa1, xb1), ue8m0_to_f32_shift(s1_row[blk], 10u), acc1);
    }
    float t0 = simd_sum(acc0) * rw;
    float t1 = has1 ? (simd_sum(acc1) * rw) : 0.0f;
    if (lane == 0u) {
        ulong dst = ((ulong)m * p.top_k + k_slot) * p.out_dim + n0;
        expert_out[dst] = t0;
        if (has1) expert_out[dst + 1u] = t1;
    }
}

// M==1 low-register RPS=2, uint2 contiguous-32B-stride w2 (256-entry byte-pair LUT: 0 subnormal, 0 swizzle!)
kernel void moe_mxfp4_w2_rps2_lut(
    device const half*   expert_hid [[buffer(0)]],
    device const uint*   w2_u32     [[buffer(1)]],
    device const uchar*  w2_scales  [[buffer(2)]],
    device const uint*   topk_ids   [[buffer(3)]],
    device const float*  topk_w     [[buffer(4)]],
    device       float*  expert_out [[buffer(5)]],
    constant MoeMxFp4Params& p      [[buffer(6)]],
    uint3 tg_id [[threadgroup_position_in_grid]],
    uint  sg_id [[simdgroup_index_in_threadgroup]],
    uint  lane  [[thread_index_in_simdgroup]])
{
    uint n0 = tg_id.x * 4u + sg_id * 2u;
    uint k_slot = tg_id.y;
    uint m = tg_id.z;
    if (m >= p.M || k_slot >= p.top_k || n0 >= p.out_dim) return;
    bool has1 = (n0 + 1u) < p.out_dim;

    uint expert = topk_ids[(ulong)m * p.top_k + k_slot];
    float rw = topk_w[(ulong)m * p.top_k + k_slot];
    uint num_blocks = p.in_dim >> 5u;
    uint words_per_row = p.in_dim >> 3u;

    device const half* h_row = expert_hid + ((ulong)m * p.top_k + k_slot) * p.in_dim;
    ulong row0 = (ulong)expert * p.out_dim + n0;
    device const uint*  w0_row = w2_u32 + row0 * words_per_row;
    device const uchar* s0_row = w2_scales + row0 * num_blocks;
    device const uint*  w1_row = has1 ? (w0_row + words_per_row) : w0_row;
    device const uchar* s1_row = has1 ? (s0_row + num_blocks) : s0_row;

    float acc0 = 0.0f, acc1 = 0.0f;
    for (uint col = lane * 16u; col < p.in_dim; col += 512u) {
        uint blk = col >> 5u;
        uint wi = col >> 3u;
        uint2 raw0 = *reinterpret_cast<device const uint2*>(w0_row + wi);
        uint2 raw1 = has1 ? *reinterpret_cast<device const uint2*>(w1_row + wi) : uint2(0u);
        device const half* hp = h_row + col;
        half4 x0 = *reinterpret_cast<device const half4*>(hp);
        half4 x1 = *reinterpret_cast<device const half4*>(hp + 4u);
        half4 x2 = *reinterpret_cast<device const half4*>(hp + 8u);
        half4 x3 = *reinterpret_cast<device const half4*>(hp + 12u);
        acc0 = fma(dot_mxfp4_u32_lut256(raw0.x, x0, x1) + dot_mxfp4_u32_lut256(raw0.y, x2, x3), ue8m0_to_f32(s0_row[blk]), acc0);
        if (has1) acc1 = fma(dot_mxfp4_u32_lut256(raw1.x, x0, x1) + dot_mxfp4_u32_lut256(raw1.y, x2, x3), ue8m0_to_f32(s1_row[blk]), acc1);
    }
    float t0 = simd_sum(acc0) * rw;
    float t1 = has1 ? (simd_sum(acc1) * rw) : 0.0f;
    if (lane == 0u) {
        ulong dst = ((ulong)m * p.top_k + k_slot) * p.out_dim + n0;
        expert_out[dst] = t0;
        if (has1) expert_out[dst + 1u] = t1;
    }
}

// M==1 low-register RPS=2, uint2 contiguous-32B-stride w2 (1-reg SIMD-crossbar shuffle LUT!)
kernel void moe_mxfp4_w2_rps2_shuf(
    device const half*   expert_hid [[buffer(0)]],
    device const uint*   w2_u32     [[buffer(1)]],
    device const uchar*  w2_scales  [[buffer(2)]],
    device const uint*   topk_ids   [[buffer(3)]],
    device const float*  topk_w     [[buffer(4)]],
    device       float*  expert_out [[buffer(5)]],
    constant MoeMxFp4Params& p      [[buffer(6)]],
    uint3 tg_id [[threadgroup_position_in_grid]],
    uint  sg_id [[simdgroup_index_in_threadgroup]],
    uint  lane  [[thread_index_in_simdgroup]])
{
    half e2m1_reg = E2M1_LUT_H[lane & 15u];
    uint n0 = tg_id.x * 4u + sg_id * 2u;
    uint k_slot = tg_id.y;
    uint m = tg_id.z;
    if (m >= p.M || k_slot >= p.top_k || n0 >= p.out_dim) return;
    bool has1 = (n0 + 1u) < p.out_dim;

    uint expert = topk_ids[(ulong)m * p.top_k + k_slot];
    float rw = topk_w[(ulong)m * p.top_k + k_slot];
    uint num_blocks = p.in_dim >> 5u;
    uint words_per_row = p.in_dim >> 3u;

    device const half* h_row = expert_hid + ((ulong)m * p.top_k + k_slot) * p.in_dim;
    ulong row0 = (ulong)expert * p.out_dim + n0;
    device const uint*  w0_row = w2_u32 + row0 * words_per_row;
    device const uchar* s0_row = w2_scales + row0 * num_blocks;
    device const uint*  w1_row = has1 ? (w0_row + words_per_row) : w0_row;
    device const uchar* s1_row = has1 ? (s0_row + num_blocks) : s0_row;

    float acc0 = 0.0f, acc1 = 0.0f;
    for (uint col = lane * 16u; col < p.in_dim; col += 512u) {
        uint blk = col >> 5u;
        uint wi = col >> 3u;
        uint2 raw0 = *reinterpret_cast<device const uint2*>(w0_row + wi);
        uint2 raw1 = has1 ? *reinterpret_cast<device const uint2*>(w1_row + wi) : uint2(0u);
        device const half* hp = h_row + col;
        half4 x0 = *reinterpret_cast<device const half4*>(hp);
        half4 x1 = *reinterpret_cast<device const half4*>(hp + 4u);
        half4 x2 = *reinterpret_cast<device const half4*>(hp + 8u);
        half4 x3 = *reinterpret_cast<device const half4*>(hp + 12u);
        acc0 = fma(dot_mxfp4_u32_shuf(raw0.x, x0, x1, e2m1_reg) + dot_mxfp4_u32_shuf(raw0.y, x2, x3, e2m1_reg), ue8m0_to_f32(s0_row[blk]), acc0);
        if (has1) acc1 = fma(dot_mxfp4_u32_shuf(raw1.x, x0, x1, e2m1_reg) + dot_mxfp4_u32_shuf(raw1.y, x2, x3, e2m1_reg), ue8m0_to_f32(s1_row[blk]), acc1);
    }
    float t0 = simd_sum(acc0) * rw;
    float t1 = has1 ? (simd_sum(acc1) * rw) : 0.0f;
    if (lane == 0u) {
        ulong dst = ((ulong)m * p.top_k + k_slot) * p.out_dim + n0;
        expert_out[dst] = t0;
        if (has1) expert_out[dst + 1u] = t1;
    }
}

struct CoalesceDecodeParams {
    uint M;
    uint top_k;
    uint c2p_offset;      // bucket index where count >= 2 buckets begin (128 -> 256-byte aligned!)
    uint max_buckets;     // total bucket capacity
    uint w1_c1_groups;    // div_ceil(out_dim, 4) for tg=(32, 2, 1) RPS=2
    uint w2_c1_groups;    // div_ceil(out_dim, 4) for tg=(32, 2, 1) RPS=2
    uint w1_c2p_groups;   // div_ceil(out_dim, 16) for tg=(32, 4, 1)
    uint w2_c2p_groups;   // div_ceil(out_dim, 16) for tg=(32, 4, 1)
};

// 2-way decode bucket partitioner (`M * top_k <= 128`, e.g. M=2..8):
// Partitions pure `count == 1` buckets into `buckets[0..n_c1]` (0-SRAM ~32-reg fast kernels!)
// and `count >= 2` buckets into `buckets[c2p_offset..c2p_offset+n_c2p]`, emitting 4 IndirectArgs!
// Grid: Threadgroups((1, 1, 1), tg=(256, 1, 1))
kernel void moe_coalesce_experts_decode(
    device const uint*            topk_ids      [[buffer(0)]],
    device const float*           topk_w        [[buffer(1)]],
    device       ExpertBucket*    buckets       [[buffer(2)]],
    device       IndirectArgs*    indirect_args [[buffer(3)]], // [4]: [0]=w1_c1, [1]=w2_c1, [2]=w1_c2p, [3]=w2_c2p
    constant CoalesceDecodeParams& p            [[buffer(4)]],
    uint tid   [[thread_index_in_threadgroup]],
    uint sg_id [[simdgroup_index_in_threadgroup]],
    uint lane  [[thread_index_in_simdgroup]])
{
    threadgroup atomic_uint counts[1024];
    threadgroup uint        base_bucket[1024];
    threadgroup ushort      hit_pos[256];
    threadgroup uint        sg_tot1[8];
    threadgroup uint        sg_tot2[8];
    threadgroup uint        total_c1_tg;
    threadgroup uint        total_c2p_tg;

    uint total_hits = p.M * p.top_k;

    for (uint e = tid; e < 1024u; e += 256u) {
        atomic_store_explicit(&counts[e], 0u, memory_order_relaxed);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    for (uint idx = tid; idx < total_hits; idx += 256u) {
        uint eid = topk_ids[idx];
        if (eid < 1024u) {
            uint pos = atomic_fetch_add_explicit(&counts[eid], 1u, memory_order_relaxed);
            hit_pos[idx] = ushort(pos);
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    uint e0 = tid * 4u;
    uint c0 = atomic_load_explicit(&counts[e0 + 0u], memory_order_relaxed);
    uint c1 = atomic_load_explicit(&counts[e0 + 1u], memory_order_relaxed);
    uint c2 = atomic_load_explicit(&counts[e0 + 2u], memory_order_relaxed);
    uint c3 = atomic_load_explicit(&counts[e0 + 3u], memory_order_relaxed);

    uint u1_0 = (c0 == 1u) ? 1u : 0u;
    uint u1_1 = (c1 == 1u) ? 1u : 0u;
    uint u1_2 = (c2 == 1u) ? 1u : 0u;
    uint u1_3 = (c3 == 1u) ? 1u : 0u;
    uint s1 = u1_0 + u1_1 + u1_2 + u1_3;

    uint u2_0 = (c0 >= 2u) ? ((c0 + 15u) >> 4u) : 0u;
    uint u2_1 = (c1 >= 2u) ? ((c1 + 15u) >> 4u) : 0u;
    uint u2_2 = (c2 >= 2u) ? ((c2 + 15u) >> 4u) : 0u;
    uint u2_3 = (c3 >= 2u) ? ((c3 + 15u) >> 4u) : 0u;
    uint s2 = u2_0 + u2_1 + u2_2 + u2_3;

    uint sg_ex1 = simd_prefix_exclusive_sum(s1);
    uint sg_ex2 = simd_prefix_exclusive_sum(s2);
    if (lane == 31u) {
        sg_tot1[sg_id] = sg_ex1 + s1;
        sg_tot2[sg_id] = sg_ex2 + s2;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (sg_id == 0u) {
        uint v1 = (lane < 8u) ? sg_tot1[lane] : 0u;
        uint ex1 = simd_prefix_exclusive_sum(v1);
        if (lane < 8u) sg_tot1[lane] = ex1;
        if (lane == 7u) total_c1_tg = ex1 + v1;

        uint v2 = (lane < 8u) ? sg_tot2[lane] : 0u;
        uint ex2 = simd_prefix_exclusive_sum(v2);
        if (lane < 8u) sg_tot2[lane] = ex2;
        if (lane == 7u) total_c2p_tg = ex2 + v2;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    uint o1_0 = sg_tot1[sg_id] + sg_ex1;
    uint o1_1 = o1_0 + u1_0;
    uint o1_2 = o1_1 + u1_1;
    uint o1_3 = o1_2 + u1_2;

    uint o2_0 = p.c2p_offset + sg_tot2[sg_id] + sg_ex2;
    uint o2_1 = o2_0 + u2_0;
    uint o2_2 = o2_1 + u2_1;
    uint o2_3 = o2_2 + u2_2;

    uint cc[4] = { c0, c1, c2, c3 };
    uint uu2[4] = { u2_0, u2_1, u2_2, u2_3 };
    uint oo1[4] = { o1_0, o1_1, o1_2, o1_3 };
    uint oo2[4] = { o2_0, o2_1, o2_2, o2_3 };

    #pragma unroll
    for (uint j = 0u; j < 4u; ++j) {
        uint e = e0 + j;
        uint c = cc[j];
        if (c == 1u) {
            base_bucket[e] = oo1[j];
            if (oo1[j] < p.c2p_offset) {
                buckets[oo1[j]].expert_id = e;
                buckets[oo1[j]].count = 1u;
            }
        } else if (c >= 2u) {
            base_bucket[e] = oo2[j];
            for (uint bi = 0u; bi < uu2[j]; ++bi) {
                uint bidx = oo2[j] + bi;
                if (bidx < p.max_buckets) {
                    buckets[bidx].expert_id = e;
                    buckets[bidx].count = min(16u, c - bi * 16u);
                }
            }
        }
    }
    threadgroup_barrier(mem_flags::mem_device | mem_flags::mem_threadgroup);

    for (uint idx = tid; idx < total_hits; idx += 256u) {
        uint eid = topk_ids[idx];
        if (eid < 1024u) {
            uint pos = uint(hit_pos[idx]);
            uint bidx = base_bucket[eid] + (pos >> 4u);
            if (bidx < p.max_buckets) {
                uint c = pos & 15u;
                buckets[bidx].rows[c] = idx / p.top_k;
                buckets[bidx].k_slots[c] = idx % p.top_k;
                buckets[bidx].weights[c] = topk_w[idx];
            }
        }
    }

    if (tid == 0u) {
        uint n_c1 = min(total_c1_tg, p.c2p_offset);
        uint n_c2p = min(total_c2p_tg, p.max_buckets - p.c2p_offset);
        indirect_args[0].x = p.w1_c1_groups;
        indirect_args[0].y = n_c1;
        indirect_args[0].z = 1u;
        indirect_args[1].x = p.w2_c1_groups;
        indirect_args[1].y = n_c1;
        indirect_args[1].z = 1u;
        indirect_args[2].x = p.w1_c2p_groups;
        indirect_args[2].y = n_c2p;
        indirect_args[2].z = 1u;
        indirect_args[3].x = p.w2_c2p_groups;
        indirect_args[3].y = n_c2p;
        indirect_args[3].z = 1u;
    }
}

// Pure count==1 ZERO-SRAM low-register w1 (4 rows/TG, tg=(32, 2, 1), 256-entry byte-pair LUT!)
kernel void moe_mxfp4_w1_c1_lut(
    device const bfloat*       latent_in [[buffer(0)]],
    device const uint*         w1_u32    [[buffer(1)]],
    device const uchar*        w1_scales [[buffer(2)]],
    device const ExpertBucket* buckets   [[buffer(3)]],
    device       half*         out_hid   [[buffer(4)]],
    constant MoeMxFp4Params& p           [[buffer(5)]],
    uint2 tg_id [[threadgroup_position_in_grid]],
    uint  sg_id [[simdgroup_index_in_threadgroup]],
    uint  lane  [[thread_index_in_simdgroup]])
{
    uint n0 = tg_id.x * 4u + sg_id * 2u;
    if (n0 >= p.out_dim) return;
    bool has1 = (n0 + 1u) < p.out_dim;

    device const ExpertBucket& bk = buckets[tg_id.y];
    uint num_blocks = p.in_dim >> 5u;
    uint words_per_row = p.in_dim >> 3u;

    device const bfloat* x_row = latent_in + (ulong)bk.rows[0] * p.in_dim;
    ulong row0 = (ulong)bk.expert_id * p.out_dim + n0;
    device const uint*  w0_row = w1_u32 + row0 * words_per_row;
    device const uchar* s0_row = w1_scales + row0 * num_blocks;
    device const uint*  w1_row = has1 ? (w0_row + words_per_row) : w0_row;
    device const uchar* s1_row = has1 ? (s0_row + num_blocks) : s0_row;

    float acc0 = 0.0f, acc1 = 0.0f;
    for (uint wi = lane; wi < words_per_row; wi += 32u) {
        uint blk = wi >> 2u;
        device const bfloat* xp = x_row + wi * 8u;
        half4 x0 = half4(float4(*reinterpret_cast<device const bfloat4*>(xp)));
        half4 x1 = half4(float4(*reinterpret_cast<device const bfloat4*>(xp + 4u)));
        acc0 = fma(dot_mxfp4_u32_lut256(w0_row[wi], x0, x1), ue8m0_to_f32(s0_row[blk]), acc0);
        if (has1) acc1 = fma(dot_mxfp4_u32_lut256(w1_row[wi], x0, x1), ue8m0_to_f32(s1_row[blk]), acc1);
    }
    float t0 = simd_sum(acc0);
    float t1 = has1 ? simd_sum(acc1) : 0.0f;
    if (lane == 0u) {
        ulong dst = ((ulong)bk.rows[0] * p.top_k + bk.k_slots[0]) * p.out_dim + n0;
        out_hid[dst] = half(clamped_sq_relu(t0, p.clamp_lim));
        if (has1) out_hid[dst + 1u] = half(clamped_sq_relu(t1, p.clamp_lim));
    }
}

// Pure count==1 ZERO-SRAM low-register w1 (4 rows/TG, tg=(32, 2, 1), bit-hack variant for shootout!)
kernel void moe_mxfp4_w1_c1_fast(
    device const bfloat*       latent_in [[buffer(0)]],
    device const uint*         w1_u32    [[buffer(1)]],
    device const uchar*        w1_scales [[buffer(2)]],
    device const ExpertBucket* buckets   [[buffer(3)]],
    device       half*         out_hid   [[buffer(4)]],
    constant MoeMxFp4Params& p           [[buffer(5)]],
    uint2 tg_id [[threadgroup_position_in_grid]],
    uint  sg_id [[simdgroup_index_in_threadgroup]],
    uint  lane  [[thread_index_in_simdgroup]])
{
    uint n0 = tg_id.x * 4u + sg_id * 2u;
    if (n0 >= p.out_dim) return;
    bool has1 = (n0 + 1u) < p.out_dim;

    device const ExpertBucket& bk = buckets[tg_id.y];
    uint num_blocks = p.in_dim >> 5u;
    uint words_per_row = p.in_dim >> 3u;

    device const bfloat* x_row = latent_in + (ulong)bk.rows[0] * p.in_dim;
    ulong row0 = (ulong)bk.expert_id * p.out_dim + n0;
    device const uint*  w0_row = w1_u32 + row0 * words_per_row;
    device const uchar* s0_row = w1_scales + row0 * num_blocks;
    device const uint*  w1_row = has1 ? (w0_row + words_per_row) : w0_row;
    device const uchar* s1_row = has1 ? (s0_row + num_blocks) : s0_row;

    float acc0 = 0.0f, acc1 = 0.0f;
    for (uint wi = lane; wi < words_per_row; wi += 32u) {
        uint blk = wi >> 2u;
        device const bfloat* xp = x_row + wi * 8u;
        half4 x0 = half4(float4(*reinterpret_cast<device const bfloat4*>(xp))) * half(64.0h);
        half4 x1 = half4(float4(*reinterpret_cast<device const bfloat4*>(xp + 4u))) * half(64.0h);
        half4 xa = half4(x0.x, x1.x, x0.y, x1.y), xb = half4(x0.z, x1.z, x0.w, x1.w);
        acc0 = fma(dot_mxfp4_u32_fast(w0_row[wi], xa, xb), ue8m0_to_f32_shift(s0_row[blk], 8u), acc0);
        if (has1) acc1 = fma(dot_mxfp4_u32_fast(w1_row[wi], xa, xb), ue8m0_to_f32_shift(s1_row[blk], 8u), acc1);
    }
    float t0 = simd_sum(acc0);
    float t1 = has1 ? simd_sum(acc1) : 0.0f;
    if (lane == 0u) {
        ulong dst = ((ulong)bk.rows[0] * p.top_k + bk.k_slots[0]) * p.out_dim + n0;
        out_hid[dst] = half(clamped_sq_relu(t0, p.clamp_lim));
        if (has1) out_hid[dst + 1u] = half(clamped_sq_relu(t1, p.clamp_lim));
    }
}

// Pure count==1 ZERO-SRAM low-register w2 (4 rows/TG, tg=(32, 2, 1), uint2 32B stride, 256-entry LUT!)
kernel void moe_mxfp4_w2_c1_lut(
    device const half*         expert_hid [[buffer(0)]],
    device const uint*         w2_u32     [[buffer(1)]],
    device const uchar*        w2_scales  [[buffer(2)]],
    device const ExpertBucket* buckets    [[buffer(3)]],
    device       float*        expert_out [[buffer(4)]],
    constant MoeMxFp4Params& p            [[buffer(5)]],
    uint2 tg_id [[threadgroup_position_in_grid]],
    uint  sg_id [[simdgroup_index_in_threadgroup]],
    uint  lane  [[thread_index_in_simdgroup]])
{
    uint n0 = tg_id.x * 4u + sg_id * 2u;
    if (n0 >= p.out_dim) return;
    bool has1 = (n0 + 1u) < p.out_dim;

    device const ExpertBucket& bk = buckets[tg_id.y];
    uint num_blocks = p.in_dim >> 5u;
    uint words_per_row = p.in_dim >> 3u;

    device const half* h_row = expert_hid + ((ulong)bk.rows[0] * p.top_k + bk.k_slots[0]) * p.in_dim;
    ulong row0 = (ulong)bk.expert_id * p.out_dim + n0;
    device const uint*  w0_row = w2_u32 + row0 * words_per_row;
    device const uchar* s0_row = w2_scales + row0 * num_blocks;
    device const uint*  w1_row = has1 ? (w0_row + words_per_row) : w0_row;
    device const uchar* s1_row = has1 ? (s0_row + num_blocks) : s0_row;

    float acc0 = 0.0f, acc1 = 0.0f;
    for (uint col = lane * 16u; col < p.in_dim; col += 512u) {
        uint blk = col >> 5u;
        uint wi = col >> 3u;
        uint2 raw0 = *reinterpret_cast<device const uint2*>(w0_row + wi);
        uint2 raw1 = has1 ? *reinterpret_cast<device const uint2*>(w1_row + wi) : uint2(0u);
        device const half* hp = h_row + col;
        half4 x0 = *reinterpret_cast<device const half4*>(hp);
        half4 x1 = *reinterpret_cast<device const half4*>(hp + 4u);
        half4 x2 = *reinterpret_cast<device const half4*>(hp + 8u);
        half4 x3 = *reinterpret_cast<device const half4*>(hp + 12u);
        acc0 = fma(dot_mxfp4_u32_lut256(raw0.x, x0, x1) + dot_mxfp4_u32_lut256(raw0.y, x2, x3), ue8m0_to_f32(s0_row[blk]), acc0);
        if (has1) acc1 = fma(dot_mxfp4_u32_lut256(raw1.x, x0, x1) + dot_mxfp4_u32_lut256(raw1.y, x2, x3), ue8m0_to_f32(s1_row[blk]), acc1);
    }
    float rw = bk.weights[0];
    float t0 = simd_sum(acc0) * rw;
    float t1 = has1 ? (simd_sum(acc1) * rw) : 0.0f;
    if (lane == 0u) {
        ulong dst = ((ulong)bk.rows[0] * p.top_k + bk.k_slots[0]) * p.out_dim + n0;
        expert_out[dst] = t0;
        if (has1) expert_out[dst + 1u] = t1;
    }
}

// Pure count==1 ZERO-SRAM low-register w2 (4 rows/TG, tg=(32, 2, 1), uint2 32B stride, bit-hack!)
kernel void moe_mxfp4_w2_c1_fast(
    device const half*         expert_hid [[buffer(0)]],
    device const uint*         w2_u32     [[buffer(1)]],
    device const uchar*        w2_scales  [[buffer(2)]],
    device const ExpertBucket* buckets    [[buffer(3)]],
    device       float*        expert_out [[buffer(4)]],
    constant MoeMxFp4Params& p            [[buffer(5)]],
    uint2 tg_id [[threadgroup_position_in_grid]],
    uint  sg_id [[simdgroup_index_in_threadgroup]],
    uint  lane  [[thread_index_in_simdgroup]])
{
    uint n0 = tg_id.x * 4u + sg_id * 2u;
    if (n0 >= p.out_dim) return;
    bool has1 = (n0 + 1u) < p.out_dim;

    device const ExpertBucket& bk = buckets[tg_id.y];
    uint num_blocks = p.in_dim >> 5u;
    uint words_per_row = p.in_dim >> 3u;

    device const half* h_row = expert_hid + ((ulong)bk.rows[0] * p.top_k + bk.k_slots[0]) * p.in_dim;
    ulong row0 = (ulong)bk.expert_id * p.out_dim + n0;
    device const uint*  w0_row = w2_u32 + row0 * words_per_row;
    device const uchar* s0_row = w2_scales + row0 * num_blocks;
    device const uint*  w1_row = has1 ? (w0_row + words_per_row) : w0_row;
    device const uchar* s1_row = has1 ? (s0_row + num_blocks) : s0_row;

    float acc0 = 0.0f, acc1 = 0.0f;
    for (uint col = lane * 16u; col < p.in_dim; col += 512u) {
        uint blk = col >> 5u;
        uint wi = col >> 3u;
        uint2 raw0 = *reinterpret_cast<device const uint2*>(w0_row + wi);
        uint2 raw1 = has1 ? *reinterpret_cast<device const uint2*>(w1_row + wi) : uint2(0u);
        device const half* hp = h_row + col;
        half4 x0 = *reinterpret_cast<device const half4*>(hp) * half(16.0h);
        half4 x1 = *reinterpret_cast<device const half4*>(hp + 4u) * half(16.0h);
        half4 x2 = *reinterpret_cast<device const half4*>(hp + 8u) * half(16.0h);
        half4 x3 = *reinterpret_cast<device const half4*>(hp + 12u) * half(16.0h);
        half4 xa0 = half4(x0.x, x1.x, x0.y, x1.y), xb0 = half4(x0.z, x1.z, x0.w, x1.w);
        half4 xa1 = half4(x2.x, x3.x, x2.y, x3.y), xb1 = half4(x2.z, x3.z, x2.w, x3.w);
        acc0 = fma(dot_mxfp4_h16_fast(raw0, xa0, xb0, xa1, xb1), ue8m0_to_f32_shift(s0_row[blk], 10u), acc0);
        if (has1) acc1 = fma(dot_mxfp4_h16_fast(raw1, xa0, xb0, xa1, xb1), ue8m0_to_f32_shift(s1_row[blk], 10u), acc1);
    }
    float rw = bk.weights[0];
    float t0 = simd_sum(acc0) * rw;
    float t1 = has1 ? (simd_sum(acc1) * rw) : 0.0f;
    if (lane == 0u) {
        ulong dst = ((ulong)bk.rows[0] * p.top_k + bk.k_slots[0]) * p.out_dim + n0;
        expert_out[dst] = t0;
        if (has1) expert_out[dst + 1u] = t1;
    }
}

// Pure count==1 ZERO-SRAM low-register w2 (4 rows/TG, tg=(32, 2, 1), uint2 32B stride, SIMD-shuffle LUT!)
kernel void moe_mxfp4_w2_c1_shuf(
    device const half*         expert_hid [[buffer(0)]],
    device const uint*         w2_u32     [[buffer(1)]],
    device const uchar*        w2_scales  [[buffer(2)]],
    device const ExpertBucket* buckets    [[buffer(3)]],
    device       float*        expert_out [[buffer(4)]],
    constant MoeMxFp4Params& p            [[buffer(5)]],
    uint2 tg_id [[threadgroup_position_in_grid]],
    uint  sg_id [[simdgroup_index_in_threadgroup]],
    uint  lane  [[thread_index_in_simdgroup]])
{
    half e2m1_reg = E2M1_LUT_H[lane & 15u];
    uint n0 = tg_id.x * 4u + sg_id * 2u;
    if (n0 >= p.out_dim) return;
    bool has1 = (n0 + 1u) < p.out_dim;

    device const ExpertBucket& bk = buckets[tg_id.y];
    uint num_blocks = p.in_dim >> 5u;
    uint words_per_row = p.in_dim >> 3u;

    device const half* h_row = expert_hid + ((ulong)bk.rows[0] * p.top_k + bk.k_slots[0]) * p.in_dim;
    ulong row0 = (ulong)bk.expert_id * p.out_dim + n0;
    device const uint*  w0_row = w2_u32 + row0 * words_per_row;
    device const uchar* s0_row = w2_scales + row0 * num_blocks;
    device const uint*  w1_row = has1 ? (w0_row + words_per_row) : w0_row;
    device const uchar* s1_row = has1 ? (s0_row + num_blocks) : s0_row;

    float acc0 = 0.0f, acc1 = 0.0f;
    for (uint col = lane * 16u; col < p.in_dim; col += 512u) {
        uint blk = col >> 5u;
        uint wi = col >> 3u;
        uint2 raw0 = *reinterpret_cast<device const uint2*>(w0_row + wi);
        uint2 raw1 = has1 ? *reinterpret_cast<device const uint2*>(w1_row + wi) : uint2(0u);
        device const half* hp = h_row + col;
        half4 x0 = *reinterpret_cast<device const half4*>(hp);
        half4 x1 = *reinterpret_cast<device const half4*>(hp + 4u);
        half4 x2 = *reinterpret_cast<device const half4*>(hp + 8u);
        half4 x3 = *reinterpret_cast<device const half4*>(hp + 12u);
        acc0 = fma(dot_mxfp4_u32_shuf(raw0.x, x0, x1, e2m1_reg) + dot_mxfp4_u32_shuf(raw0.y, x2, x3, e2m1_reg), ue8m0_to_f32(s0_row[blk]), acc0);
        if (has1) acc1 = fma(dot_mxfp4_u32_shuf(raw1.x, x0, x1, e2m1_reg) + dot_mxfp4_u32_shuf(raw1.y, x2, x3, e2m1_reg), ue8m0_to_f32(s1_row[blk]), acc1);
    }
    float rw = bk.weights[0];
    float t0 = simd_sum(acc0) * rw;
    float t1 = has1 ? (simd_sum(acc1) * rw) : 0.0f;
    if (lane == 0u) {
        ulong dst = ((ulong)bk.rows[0] * p.top_k + bk.k_slots[0]) * p.out_dim + n0;
        expert_out[dst] = t0;
        if (has1) expert_out[dst + 1u] = t1;
    }
}

// Lean count >= 2 decode w1 (16 rows/TG, tg=(32, 4, 1); count==2 runs 2x RPS=2 low-reg passes; count>=3 uses SG-matrix)
kernel void moe_mxfp4_w1_c2p(
    device const bfloat*       latent_in [[buffer(0)]],
    device const uint*         w1_u32    [[buffer(1)]],
    device const uchar*        w1_scales [[buffer(2)]],
    device const ExpertBucket* buckets   [[buffer(3)]],
    device       half*         out_hid   [[buffer(4)]],
    constant MoeMxFp4Params& p           [[buffer(5)]],
    uint2 tg_id [[threadgroup_position_in_grid]],
    uint  sg_id [[simdgroup_index_in_threadgroup]],
    uint  lane  [[thread_index_in_simdgroup]])
{
    threadgroup float2 part[2u * 4u * 32u];
    device const ExpertBucket& bk = buckets[tg_id.y];
    uint count = bk.count;
    if (count < 2u) return;

    uint nbase = tg_id.x * 16u;
    uint num_blocks = p.in_dim >> 5u;
    uint words_per_row = p.in_dim >> 3u;

    if (count == 2u) {
        device const bfloat* x0_row = latent_in + (ulong)bk.rows[0] * p.in_dim;
        device const bfloat* x1_row = latent_in + (ulong)bk.rows[1] * p.in_dim;
        ulong dst0_base = ((ulong)bk.rows[0] * p.top_k + bk.k_slots[0]) * p.out_dim;
        ulong dst1_base = ((ulong)bk.rows[1] * p.top_k + bk.k_slots[1]) * p.out_dim;
        for (uint pr = 0u; pr < 2u; ++pr) {
            uint n0 = nbase + sg_id * 4u + pr * 2u;
            if (n0 >= p.out_dim) break;
            bool has1 = (n0 + 1u) < p.out_dim;
            ulong row0 = (ulong)bk.expert_id * p.out_dim + n0;
            device const uint*  w0_row = w1_u32 + row0 * words_per_row;
            device const uchar* s0_row = w1_scales + row0 * num_blocks;
            device const uint*  w1_row = has1 ? (w0_row + words_per_row) : w0_row;
            device const uchar* s1_row = has1 ? (s0_row + num_blocks) : s0_row;
            float a0_0 = 0.0f, a0_1 = 0.0f, a1_0 = 0.0f, a1_1 = 0.0f;
            for (uint wi = lane; wi < words_per_row; wi += 32u) {
                uint blk = wi >> 2u;
                device const bfloat* xp0 = x0_row + wi * 8u, *xp1 = x1_row + wi * 8u;
                half4 u0 = half4(float4(*reinterpret_cast<device const bfloat4*>(xp0)));
                half4 u1 = half4(float4(*reinterpret_cast<device const bfloat4*>(xp0 + 4u)));
                half4 v0 = half4(float4(*reinterpret_cast<device const bfloat4*>(xp1)));
                half4 v1 = half4(float4(*reinterpret_cast<device const bfloat4*>(xp1 + 4u)));
                {
                    float2 d = dot2_mxfp4_u32_lut256(w0_row[wi], u0, u1, v0, v1);
                    float sc = ue8m0_to_f32(s0_row[blk]);
                    a0_0 = fma(d.x, sc, a0_0); a0_1 = fma(d.y, sc, a0_1);
                }
                if (has1) {
                    float2 d = dot2_mxfp4_u32_lut256(w1_row[wi], u0, u1, v0, v1);
                    float sc = ue8m0_to_f32(s1_row[blk]);
                    a1_0 = fma(d.x, sc, a1_0); a1_1 = fma(d.y, sc, a1_1);
                }
            }
            float t0_0 = simd_sum(a0_0), t0_1 = simd_sum(a0_1);
            float t1_0 = has1 ? simd_sum(a1_0) : 0.0f, t1_1 = has1 ? simd_sum(a1_1) : 0.0f;
            if (lane == 0u) {
                out_hid[dst0_base + n0] = half(clamped_sq_relu(t0_0, p.clamp_lim));
                out_hid[dst1_base + n0] = half(clamped_sq_relu(t0_1, p.clamp_lim));
                if (has1) {
                    out_hid[dst0_base + n0 + 1u] = half(clamped_sq_relu(t1_0, p.clamp_lim));
                    out_hid[dst1_base + n0 + 1u] = half(clamped_sq_relu(t1_1, p.clamp_lim));
                }
            }
        }
        return;
    }

    uint qid = lane >> 2u;
    uint fm  = (qid & 4u) | ((lane >> 1u) & 3u);
    uint fn  = ((qid & 2u) << 1u) | ((lane & 1u) << 1u);
    uint kx  = fm * 4u;
    bool c0_ok = fn < count, c1_ok = (fn + 1u) < count;
    device const bfloat* x0_base = latent_in + (ulong)bk.rows[min(fn, count - 1u)] * p.in_dim + kx;
    device const bfloat* x1_base = latent_in + (ulong)bk.rows[min(fn + 1u, count - 1u)] * p.in_dim + kx;
    uint n_idx0 = min(nbase + fm, p.out_dim - 1u), n_idx1 = min(nbase + 8u + fm, p.out_dim - 1u);
    ulong w_row0 = ((ulong)bk.expert_id * p.out_dim + n_idx0) * words_per_row;
    ulong w_row1 = ((ulong)bk.expert_id * p.out_dim + n_idx1) * words_per_row;
    ulong s_row0 = ((ulong)bk.expert_id * p.out_dim + n_idx0) * num_blocks;
    ulong s_row1 = ((ulong)bk.expert_id * p.out_dim + n_idx1) * num_blocks;
    float2 out0 = float2(0.0f), out1 = float2(0.0f);

    for (uint blk = sg_id; blk < num_blocks; blk += 4u) {
        uint kq = blk * 32u;
        half4 va = half4(float4(*reinterpret_cast<device const bfloat4*>(x0_base + kq)));
        half4 vb = half4(float4(*reinterpret_cast<device const bfloat4*>(x1_base + kq)));
        uint w_off = blk * 4u + (fn >> 1u);
        uint w0 = w1_u32[w_row0 + w_off], w1 = w1_u32[w_row1 + w_off];
        simdgroup_matrix<float, 8, 8> acc0(0.0f), acc1(0.0f);
        #pragma unroll
        for (uint j = 0u; j < 4u; ++j) {
            simdgroup_matrix<half, 8, 8> bm;
            bm.thread_elements()[0] = va[j]; bm.thread_elements()[1] = vb[j];
            {
                uint s = w0 >> (4u * j);
                half2 h2 = as_type<half2>(((s & 0x00080008u) << 12u) | ((s & 0x00070007u) << 9u)) * half2(16384.0h);
                simdgroup_matrix<half, 8, 8> am;
                am.thread_elements()[0] = h2.x; am.thread_elements()[1] = h2.y;
                simdgroup_multiply_accumulate(acc0, am, bm, acc0);
            }
            {
                uint s = w1 >> (4u * j);
                half2 h2 = as_type<half2>(((s & 0x00080008u) << 12u) | ((s & 0x00070007u) << 9u)) * half2(16384.0h);
                simdgroup_matrix<half, 8, 8> am;
                am.thread_elements()[0] = h2.x; am.thread_elements()[1] = h2.y;
                simdgroup_multiply_accumulate(acc1, am, bm, acc1);
            }
        }
        out0 = fma(float2(ue8m0_to_f32(w1_scales[s_row0 + blk])), float2(acc0.thread_elements()[0], acc0.thread_elements()[1]), out0);
        out1 = fma(float2(ue8m0_to_f32(w1_scales[s_row1 + blk])), float2(acc1.thread_elements()[0], acc1.thread_elements()[1]), out1);
    }
    part[sg_id * 32u + lane] = out0;
    part[(4u + sg_id) * 32u + lane] = out1;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (sg_id == 0u) {
        float2 v0 = part[lane] + part[32u + lane] + part[64u + lane] + part[96u + lane];
        float2 v1 = part[128u + lane] + part[160u + lane] + part[192u + lane] + part[224u + lane];
        uint n0_out = nbase + fm, n1_out = nbase + 8u + fm;
        if (n0_out < p.out_dim) {
            if (c0_ok) out_hid[((ulong)bk.rows[fn] * p.top_k + bk.k_slots[fn]) * p.out_dim + n0_out] = half(clamped_sq_relu(v0.x, p.clamp_lim));
            if (c1_ok) out_hid[((ulong)bk.rows[fn + 1u] * p.top_k + bk.k_slots[fn + 1u]) * p.out_dim + n0_out] = half(clamped_sq_relu(v0.y, p.clamp_lim));
        }
        if (n1_out < p.out_dim) {
            if (c0_ok) out_hid[((ulong)bk.rows[fn] * p.top_k + bk.k_slots[fn]) * p.out_dim + n1_out] = half(clamped_sq_relu(v1.x, p.clamp_lim));
            if (c1_ok) out_hid[((ulong)bk.rows[fn + 1u] * p.top_k + bk.k_slots[fn + 1u]) * p.out_dim + n1_out] = half(clamped_sq_relu(v1.y, p.clamp_lim));
        }
    }
}

// Lean count >= 2 decode w2 (16 rows/TG, tg=(32, 4, 1); count==2 runs 2x RPS=2 uint2 passes; count>=3 uses SG-matrix)
kernel void moe_mxfp4_w2_c2p(
    device const half*         expert_hid [[buffer(0)]],
    device const uint*         w2_u32     [[buffer(1)]],
    device const uchar*        w2_scales  [[buffer(2)]],
    device const ExpertBucket* buckets    [[buffer(3)]],
    device       float*        expert_out [[buffer(4)]],
    constant MoeMxFp4Params& p            [[buffer(5)]],
    uint2 tg_id [[threadgroup_position_in_grid]],
    uint  sg_id [[simdgroup_index_in_threadgroup]],
    uint  lane  [[thread_index_in_simdgroup]])
{
    threadgroup float2 part[2u * 4u * 32u];
    device const ExpertBucket& bk = buckets[tg_id.y];
    uint count = bk.count;
    if (count < 2u) return;

    uint nbase = tg_id.x * 16u;
    uint num_blocks = p.in_dim >> 5u;
    uint words_per_row = p.in_dim >> 3u;

    if (count == 2u) {
        device const half* h0_row = expert_hid + ((ulong)bk.rows[0] * p.top_k + bk.k_slots[0]) * p.in_dim;
        device const half* h1_row = expert_hid + ((ulong)bk.rows[1] * p.top_k + bk.k_slots[1]) * p.in_dim;
        float rw0 = bk.weights[0], rw1 = bk.weights[1];
        ulong dst0_base = ((ulong)bk.rows[0] * p.top_k + bk.k_slots[0]) * p.out_dim;
        ulong dst1_base = ((ulong)bk.rows[1] * p.top_k + bk.k_slots[1]) * p.out_dim;
        for (uint pr = 0u; pr < 2u; ++pr) {
            uint n0 = nbase + sg_id * 4u + pr * 2u;
            if (n0 >= p.out_dim) break;
            bool has1 = (n0 + 1u) < p.out_dim;
            ulong row0 = (ulong)bk.expert_id * p.out_dim + n0;
            device const uint*  w0_row = w2_u32 + row0 * words_per_row;
            device const uchar* s0_row = w2_scales + row0 * num_blocks;
            device const uint*  w1_row = has1 ? (w0_row + words_per_row) : w0_row;
            device const uchar* s1_row = has1 ? (s0_row + num_blocks) : s0_row;
            float a0_0 = 0.0f, a0_1 = 0.0f, a1_0 = 0.0f, a1_1 = 0.0f;
            for (uint col = lane * 16u; col < p.in_dim; col += 512u) {
                uint blk = col >> 5u;
                uint wi = col >> 3u;
                uint2 raw0 = *reinterpret_cast<device const uint2*>(w0_row + wi);
                uint2 raw1 = has1 ? *reinterpret_cast<device const uint2*>(w1_row + wi) : uint2(0u);
                half4 u0 = *reinterpret_cast<device const half4*>(h0_row + col);
                half4 u1 = *reinterpret_cast<device const half4*>(h0_row + col + 4u);
                half4 u2 = *reinterpret_cast<device const half4*>(h0_row + col + 8u);
                half4 u3 = *reinterpret_cast<device const half4*>(h0_row + col + 12u);
                half4 v0 = *reinterpret_cast<device const half4*>(h1_row + col);
                half4 v1 = *reinterpret_cast<device const half4*>(h1_row + col + 4u);
                half4 v2 = *reinterpret_cast<device const half4*>(h1_row + col + 8u);
                half4 v3 = *reinterpret_cast<device const half4*>(h1_row + col + 12u);
                {
                    float2 d = dot2_mxfp4_u32_lut256(raw0.x, u0, u1, v0, v1)
                             + dot2_mxfp4_u32_lut256(raw0.y, u2, u3, v2, v3);
                    float sc = ue8m0_to_f32(s0_row[blk]);
                    a0_0 = fma(d.x, sc, a0_0); a0_1 = fma(d.y, sc, a0_1);
                }
                if (has1) {
                    float2 d = dot2_mxfp4_u32_lut256(raw1.x, u0, u1, v0, v1)
                             + dot2_mxfp4_u32_lut256(raw1.y, u2, u3, v2, v3);
                    float sc = ue8m0_to_f32(s1_row[blk]);
                    a1_0 = fma(d.x, sc, a1_0); a1_1 = fma(d.y, sc, a1_1);
                }
            }
            float t0_0 = simd_sum(a0_0) * rw0, t0_1 = simd_sum(a0_1) * rw1;
            float t1_0 = has1 ? (simd_sum(a1_0) * rw0) : 0.0f, t1_1 = has1 ? (simd_sum(a1_1) * rw1) : 0.0f;
            if (lane == 0u) {
                expert_out[dst0_base + n0] = t0_0;
                expert_out[dst1_base + n0] = t0_1;
                if (has1) {
                    expert_out[dst0_base + n0 + 1u] = t1_0;
                    expert_out[dst1_base + n0 + 1u] = t1_1;
                }
            }
        }
        return;
    }

    uint qid = lane >> 2u;
    uint fm  = (qid & 4u) | ((lane >> 1u) & 3u);
    uint fn  = ((qid & 2u) << 1u) | ((lane & 1u) << 1u);
    uint kx  = fm * 4u;
    bool c0_ok = fn < count, c1_ok = (fn + 1u) < count;
    uint c0_idx = min(fn, count - 1u), c1_idx = min(fn + 1u, count - 1u);
    device const half* h0_base = expert_hid + ((ulong)bk.rows[c0_idx] * p.top_k + bk.k_slots[c0_idx]) * p.in_dim + kx;
    device const half* h1_base = expert_hid + ((ulong)bk.rows[c1_idx] * p.top_k + bk.k_slots[c1_idx]) * p.in_dim + kx;
    uint n_idx0 = min(nbase + fm, p.out_dim - 1u), n_idx1 = min(nbase + 8u + fm, p.out_dim - 1u);
    ulong w_row0 = ((ulong)bk.expert_id * p.out_dim + n_idx0) * words_per_row;
    ulong w_row1 = ((ulong)bk.expert_id * p.out_dim + n_idx1) * words_per_row;
    ulong s_row0 = ((ulong)bk.expert_id * p.out_dim + n_idx0) * num_blocks;
    ulong s_row1 = ((ulong)bk.expert_id * p.out_dim + n_idx1) * num_blocks;
    float2 out0 = float2(0.0f), out1 = float2(0.0f);

    for (uint blk = sg_id; blk < num_blocks; blk += 4u) {
        uint kq = blk * 32u;
        half4 va = *reinterpret_cast<device const half4*>(h0_base + kq);
        half4 vb = *reinterpret_cast<device const half4*>(h1_base + kq);
        uint w_off = blk * 4u + (fn >> 1u);
        uint w0 = w2_u32[w_row0 + w_off], w1 = w2_u32[w_row1 + w_off];
        simdgroup_matrix<float, 8, 8> acc0(0.0f), acc1(0.0f);
        #pragma unroll
        for (uint j = 0u; j < 4u; ++j) {
            simdgroup_matrix<half, 8, 8> bm;
            bm.thread_elements()[0] = va[j]; bm.thread_elements()[1] = vb[j];
            {
                uint s = w0 >> (4u * j);
                half2 h2 = as_type<half2>(((s & 0x00080008u) << 12u) | ((s & 0x00070007u) << 9u)) * half2(16384.0h);
                simdgroup_matrix<half, 8, 8> am;
                am.thread_elements()[0] = h2.x; am.thread_elements()[1] = h2.y;
                simdgroup_multiply_accumulate(acc0, am, bm, acc0);
            }
            {
                uint s = w1 >> (4u * j);
                half2 h2 = as_type<half2>(((s & 0x00080008u) << 12u) | ((s & 0x00070007u) << 9u)) * half2(16384.0h);
                simdgroup_matrix<half, 8, 8> am;
                am.thread_elements()[0] = h2.x; am.thread_elements()[1] = h2.y;
                simdgroup_multiply_accumulate(acc1, am, bm, acc1);
            }
        }
        out0 = fma(float2(ue8m0_to_f32(w2_scales[s_row0 + blk])), float2(acc0.thread_elements()[0], acc0.thread_elements()[1]), out0);
        out1 = fma(float2(ue8m0_to_f32(w2_scales[s_row1 + blk])), float2(acc1.thread_elements()[0], acc1.thread_elements()[1]), out1);
    }
    part[sg_id * 32u + lane] = out0;
    part[(4u + sg_id) * 32u + lane] = out1;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (sg_id == 0u) {
        float2 v0 = part[lane] + part[32u + lane] + part[64u + lane] + part[96u + lane];
        float2 v1 = part[128u + lane] + part[160u + lane] + part[192u + lane] + part[224u + lane];
        float rw0 = bk.weights[c0_idx], rw1 = bk.weights[c1_idx];
        uint n0_out = nbase + fm, n1_out = nbase + 8u + fm;
        if (n0_out < p.out_dim) {
            if (c0_ok) expert_out[((ulong)bk.rows[c0_idx] * p.top_k + bk.k_slots[c0_idx]) * p.out_dim + n0_out] = v0.x * rw0;
            if (c1_ok) expert_out[((ulong)bk.rows[c1_idx] * p.top_k + bk.k_slots[c1_idx]) * p.out_dim + n0_out] = v0.y * rw1;
        }
        if (n1_out < p.out_dim) {
            if (c0_ok) expert_out[((ulong)bk.rows[c0_idx] * p.top_k + bk.k_slots[c0_idx]) * p.out_dim + n1_out] = v1.x * rw0;
            if (c1_ok) expert_out[((ulong)bk.rows[c1_idx] * p.top_k + bk.k_slots[c1_idx]) * p.out_dim + n1_out] = v1.y * rw1;
        }
    }
}

// Zero-SRAM, Zero-Barrier 64-Row/TG MXFP4 Prefill w1 + clamped_sq_relu(16.0) (`tg=(32, 4, 1)`):
// - 4 SGs x 16 rows/SG = 64 output rows/TG (4x fewer TGs than 16-row coalesced, 0 bytes SRAM, 0 barriers!)
// - All 4 SGs read identical latent_in cache lines in lockstep -> 100% Apple Silicon L1 broadcast hit!
// - Zero split-K reduction, all 4 SGs write back in parallel!
// Dispatched indirectly with { (out_dim + 63) / 64, num_buckets, 1 }, tg=(32, 4, 1).
kernel void moe_mxfp4_w1_act_prefill64(
    device const bfloat*       latent_in [[buffer(0)]],
    device const uint*         w1_u32    [[buffer(1)]],
    device const uchar*        w1_scales [[buffer(2)]],
    device const ExpertBucket* buckets   [[buffer(3)]],
    device       half*         out_hid   [[buffer(4)]],
    constant MoeMxFp4Params& p           [[buffer(5)]],
    uint2 tg_id [[threadgroup_position_in_grid]],
    uint  sg_id [[simdgroup_index_in_threadgroup]],
    uint  lane  [[thread_index_in_simdgroup]])
{
    device const ExpertBucket& bk = buckets[tg_id.y];
    uint count = bk.count;
    if (count == 0u) return;

    uint qid = lane >> 2u;
    uint fm  = (qid & 4u) | ((lane >> 1u) & 3u);
    uint fn  = ((qid & 2u) << 1u) | ((lane & 1u) << 1u);
    uint kx  = fm * 4u;

    uint sg_nbase = tg_id.x * 64u + sg_id * 16u;
    if (sg_nbase >= p.out_dim) return;
    uint num_blocks = p.in_dim >> 5u;
    uint words_per_row = p.in_dim >> 3u;
    uint n_idx0 = min(sg_nbase + fm, p.out_dim - 1u);
    uint n_idx1 = min(sg_nbase + 8u + fm, p.out_dim - 1u);
    ulong w_row0 = ((ulong)bk.expert_id * p.out_dim + n_idx0) * words_per_row;
    ulong w_row1 = ((ulong)bk.expert_id * p.out_dim + n_idx1) * words_per_row;
    ulong s_row0 = ((ulong)bk.expert_id * p.out_dim + n_idx0) * num_blocks;
    ulong s_row1 = ((ulong)bk.expert_id * p.out_dim + n_idx1) * num_blocks;
    uint n0_out = sg_nbase + fm;
    uint n1_out = sg_nbase + 8u + fm;

    if (count > 8u) {
        device const bfloat* x0a = latent_in + (ulong)bk.rows[fn] * p.in_dim + kx;
        device const bfloat* x0b = latent_in + (ulong)bk.rows[fn + 1u] * p.in_dim + kx;
        bool r1_c0 = (8u + fn) < count;
        bool r1_c1 = (9u + fn) < count;
        device const bfloat* x1a = latent_in + (ulong)bk.rows[min(8u + fn, count - 1u)] * p.in_dim + kx;
        device const bfloat* x1b = latent_in + (ulong)bk.rows[min(9u + fn, count - 1u)] * p.in_dim + kx;

        float2 o00 = float2(0.0f), o01 = float2(0.0f);
        float2 o10 = float2(0.0f), o11 = float2(0.0f);

        for (uint blk = 0u; blk < num_blocks; ++blk) {
            uint kq = blk * 32u;
            half4 va0 = half4(float4(*reinterpret_cast<device const bfloat4*>(x0a + kq)));
            half4 vb0 = half4(float4(*reinterpret_cast<device const bfloat4*>(x0b + kq)));
            half4 va1 = half4(float4(*reinterpret_cast<device const bfloat4*>(x1a + kq)));
            half4 vb1 = half4(float4(*reinterpret_cast<device const bfloat4*>(x1b + kq)));

            uint w_off = blk * 4u + (fn >> 1u);
            uint w0 = w1_u32[w_row0 + w_off];
            uint w1 = w1_u32[w_row1 + w_off];

            simdgroup_matrix<float, 8, 8> a00(0.0f), a01(0.0f), a10(0.0f), a11(0.0f);
            #pragma unroll
            for (uint j = 0u; j < 4u; ++j) {
                simdgroup_matrix<half, 8, 8> bm0, bm1;
                bm0.thread_elements()[0] = va0[j]; bm0.thread_elements()[1] = vb0[j];
                bm1.thread_elements()[0] = va1[j]; bm1.thread_elements()[1] = vb1[j];
                {
                    uint s = w0 >> (4u * j);
                    half2 h2 = as_type<half2>(((s & 0x00080008u) << 12u) | ((s & 0x00070007u) << 9u)) * half2(16384.0h);
                    simdgroup_matrix<half, 8, 8> am;
                    am.thread_elements()[0] = h2.x; am.thread_elements()[1] = h2.y;
                    simdgroup_multiply_accumulate(a00, am, bm0, a00);
                    simdgroup_multiply_accumulate(a10, am, bm1, a10);
                }
                {
                    uint s = w1 >> (4u * j);
                    half2 h2 = as_type<half2>(((s & 0x00080008u) << 12u) | ((s & 0x00070007u) << 9u)) * half2(16384.0h);
                    simdgroup_matrix<half, 8, 8> am;
                    am.thread_elements()[0] = h2.x; am.thread_elements()[1] = h2.y;
                    simdgroup_multiply_accumulate(a01, am, bm0, a01);
                    simdgroup_multiply_accumulate(a11, am, bm1, a11);
                }
            }
            float sc0 = ue8m0_to_f32(w1_scales[s_row0 + blk]);
            float sc1 = ue8m0_to_f32(w1_scales[s_row1 + blk]);
            o00 = fma(float2(sc0), float2(a00.thread_elements()[0], a00.thread_elements()[1]), o00);
            o10 = fma(float2(sc0), float2(a10.thread_elements()[0], a10.thread_elements()[1]), o10);
            o01 = fma(float2(sc1), float2(a01.thread_elements()[0], a01.thread_elements()[1]), o01);
            o11 = fma(float2(sc1), float2(a11.thread_elements()[0], a11.thread_elements()[1]), o11);
        }

        if (n0_out < p.out_dim) {
            out_hid[((ulong)bk.rows[fn] * p.top_k + bk.k_slots[fn]) * p.out_dim + n0_out] = half(clamped_sq_relu(o00.x, p.clamp_lim));
            out_hid[((ulong)bk.rows[fn + 1u] * p.top_k + bk.k_slots[fn + 1u]) * p.out_dim + n0_out] = half(clamped_sq_relu(o00.y, p.clamp_lim));
            if (r1_c0) out_hid[((ulong)bk.rows[8u + fn] * p.top_k + bk.k_slots[8u + fn]) * p.out_dim + n0_out] = half(clamped_sq_relu(o10.x, p.clamp_lim));
            if (r1_c1) out_hid[((ulong)bk.rows[9u + fn] * p.top_k + bk.k_slots[9u + fn]) * p.out_dim + n0_out] = half(clamped_sq_relu(o10.y, p.clamp_lim));
        }
        if (n1_out < p.out_dim) {
            out_hid[((ulong)bk.rows[fn] * p.top_k + bk.k_slots[fn]) * p.out_dim + n1_out] = half(clamped_sq_relu(o01.x, p.clamp_lim));
            out_hid[((ulong)bk.rows[fn + 1u] * p.top_k + bk.k_slots[fn + 1u]) * p.out_dim + n1_out] = half(clamped_sq_relu(o01.y, p.clamp_lim));
            if (r1_c0) out_hid[((ulong)bk.rows[8u + fn] * p.top_k + bk.k_slots[8u + fn]) * p.out_dim + n1_out] = half(clamped_sq_relu(o11.x, p.clamp_lim));
            if (r1_c1) out_hid[((ulong)bk.rows[9u + fn] * p.top_k + bk.k_slots[9u + fn]) * p.out_dim + n1_out] = half(clamped_sq_relu(o11.y, p.clamp_lim));
        }
        return;
    }

    bool c0_ok = fn < count;
    bool c1_ok = (fn + 1u) < count;
    device const bfloat* x0_base = latent_in + (ulong)bk.rows[min(fn, count - 1u)] * p.in_dim + kx;
    device const bfloat* x1_base = latent_in + (ulong)bk.rows[min(fn + 1u, count - 1u)] * p.in_dim + kx;
    float2 out0 = float2(0.0f), out1 = float2(0.0f);

    for (uint blk = 0u; blk < num_blocks; ++blk) {
        uint kq = blk * 32u;
        half4 va = half4(float4(*reinterpret_cast<device const bfloat4*>(x0_base + kq)));
        half4 vb = half4(float4(*reinterpret_cast<device const bfloat4*>(x1_base + kq)));

        uint w_off = blk * 4u + (fn >> 1u);
        uint w0 = w1_u32[w_row0 + w_off];
        uint w1 = w1_u32[w_row1 + w_off];

        simdgroup_matrix<float, 8, 8> acc0(0.0f), acc1(0.0f);
        #pragma unroll
        for (uint j = 0u; j < 4u; ++j) {
            simdgroup_matrix<half, 8, 8> bm;
            bm.thread_elements()[0] = va[j]; bm.thread_elements()[1] = vb[j];
            {
                uint s = w0 >> (4u * j);
                half2 h2 = as_type<half2>(((s & 0x00080008u) << 12u) | ((s & 0x00070007u) << 9u)) * half2(16384.0h);
                simdgroup_matrix<half, 8, 8> am;
                am.thread_elements()[0] = h2.x; am.thread_elements()[1] = h2.y;
                simdgroup_multiply_accumulate(acc0, am, bm, acc0);
            }
            {
                uint s = w1 >> (4u * j);
                half2 h2 = as_type<half2>(((s & 0x00080008u) << 12u) | ((s & 0x00070007u) << 9u)) * half2(16384.0h);
                simdgroup_matrix<half, 8, 8> am;
                am.thread_elements()[0] = h2.x; am.thread_elements()[1] = h2.y;
                simdgroup_multiply_accumulate(acc1, am, bm, acc1);
            }
        }
        float sc0 = ue8m0_to_f32(w1_scales[s_row0 + blk]);
        float sc1 = ue8m0_to_f32(w1_scales[s_row1 + blk]);
        out0 = fma(float2(sc0), float2(acc0.thread_elements()[0], acc0.thread_elements()[1]), out0);
        out1 = fma(float2(sc1), float2(acc1.thread_elements()[0], acc1.thread_elements()[1]), out1);
    }

    if (n0_out < p.out_dim) {
        if (c0_ok) out_hid[((ulong)bk.rows[fn] * p.top_k + bk.k_slots[fn]) * p.out_dim + n0_out] = half(clamped_sq_relu(out0.x, p.clamp_lim));
        if (c1_ok) out_hid[((ulong)bk.rows[fn + 1u] * p.top_k + bk.k_slots[fn + 1u]) * p.out_dim + n0_out] = half(clamped_sq_relu(out0.y, p.clamp_lim));
    }
    if (n1_out < p.out_dim) {
        if (c0_ok) out_hid[((ulong)bk.rows[fn] * p.top_k + bk.k_slots[fn]) * p.out_dim + n1_out] = half(clamped_sq_relu(out1.x, p.clamp_lim));
        if (c1_ok) out_hid[((ulong)bk.rows[fn + 1u] * p.top_k + bk.k_slots[fn + 1u]) * p.out_dim + n1_out] = half(clamped_sq_relu(out1.y, p.clamp_lim));
    }
}

// Zero-SRAM, Zero-Barrier 64-Row/TG MXFP4 Prefill w2 (`tg=(32, 4, 1)`):
// - 4x fewer TGs than 16-row coalesced, 0 bytes SRAM, 0 barriers, 100% parallel epilogue!
// Dispatched indirectly with { (out_dim + 63) / 64, num_buckets, 1 }, tg=(32, 4, 1).
kernel void moe_mxfp4_w2_prefill64(
    device const half*         expert_hid [[buffer(0)]],
    device const uint*         w2_u32     [[buffer(1)]],
    device const uchar*        w2_scales  [[buffer(2)]],
    device const ExpertBucket* buckets    [[buffer(3)]],
    device       float*        expert_out [[buffer(4)]],
    constant MoeMxFp4Params& p            [[buffer(5)]],
    uint2 tg_id [[threadgroup_position_in_grid]],
    uint  sg_id [[simdgroup_index_in_threadgroup]],
    uint  lane  [[thread_index_in_simdgroup]])
{
    device const ExpertBucket& bk = buckets[tg_id.y];
    uint count = bk.count;
    if (count == 0u) return;

    uint qid = lane >> 2u;
    uint fm  = (qid & 4u) | ((lane >> 1u) & 3u);
    uint fn  = ((qid & 2u) << 1u) | ((lane & 1u) << 1u);
    uint kx  = fm * 4u;

    uint sg_nbase = tg_id.x * 64u + sg_id * 16u;
    if (sg_nbase >= p.out_dim) return;
    uint num_blocks = p.in_dim >> 5u;
    uint words_per_row = p.in_dim >> 3u;
    uint n_idx0 = min(sg_nbase + fm, p.out_dim - 1u);
    uint n_idx1 = min(sg_nbase + 8u + fm, p.out_dim - 1u);
    ulong w_row0 = ((ulong)bk.expert_id * p.out_dim + n_idx0) * words_per_row;
    ulong w_row1 = ((ulong)bk.expert_id * p.out_dim + n_idx1) * words_per_row;
    ulong s_row0 = ((ulong)bk.expert_id * p.out_dim + n_idx0) * num_blocks;
    ulong s_row1 = ((ulong)bk.expert_id * p.out_dim + n_idx1) * num_blocks;
    uint n0_out = sg_nbase + fm;
    uint n1_out = sg_nbase + 8u + fm;

    if (count > 8u) {
        uint c10 = min(8u + fn, count - 1u);
        uint c11 = min(9u + fn, count - 1u);
        bool r1_c0 = (8u + fn) < count;
        bool r1_c1 = (9u + fn) < count;
        device const half* h0a = expert_hid + ((ulong)bk.rows[fn] * p.top_k + bk.k_slots[fn]) * p.in_dim + kx;
        device const half* h0b = expert_hid + ((ulong)bk.rows[fn + 1u] * p.top_k + bk.k_slots[fn + 1u]) * p.in_dim + kx;
        device const half* h1a = expert_hid + ((ulong)bk.rows[c10] * p.top_k + bk.k_slots[c10]) * p.in_dim + kx;
        device const half* h1b = expert_hid + ((ulong)bk.rows[c11] * p.top_k + bk.k_slots[c11]) * p.in_dim + kx;

        float2 o00 = float2(0.0f), o01 = float2(0.0f);
        float2 o10 = float2(0.0f), o11 = float2(0.0f);

        for (uint blk = 0u; blk < num_blocks; ++blk) {
            uint kq = blk * 32u;
            half4 va0 = *reinterpret_cast<device const half4*>(h0a + kq);
            half4 vb0 = *reinterpret_cast<device const half4*>(h0b + kq);
            half4 va1 = *reinterpret_cast<device const half4*>(h1a + kq);
            half4 vb1 = *reinterpret_cast<device const half4*>(h1b + kq);

            uint w_off = blk * 4u + (fn >> 1u);
            uint w0 = w2_u32[w_row0 + w_off];
            uint w1 = w2_u32[w_row1 + w_off];

            simdgroup_matrix<float, 8, 8> a00(0.0f), a01(0.0f), a10(0.0f), a11(0.0f);
            #pragma unroll
            for (uint j = 0u; j < 4u; ++j) {
                simdgroup_matrix<half, 8, 8> bm0, bm1;
                bm0.thread_elements()[0] = va0[j]; bm0.thread_elements()[1] = vb0[j];
                bm1.thread_elements()[0] = va1[j]; bm1.thread_elements()[1] = vb1[j];
                {
                    uint s = w0 >> (4u * j);
                    half2 h2 = as_type<half2>(((s & 0x00080008u) << 12u) | ((s & 0x00070007u) << 9u)) * half2(16384.0h);
                    simdgroup_matrix<half, 8, 8> am;
                    am.thread_elements()[0] = h2.x; am.thread_elements()[1] = h2.y;
                    simdgroup_multiply_accumulate(a00, am, bm0, a00);
                    simdgroup_multiply_accumulate(a10, am, bm1, a10);
                }
                {
                    uint s = w1 >> (4u * j);
                    half2 h2 = as_type<half2>(((s & 0x00080008u) << 12u) | ((s & 0x00070007u) << 9u)) * half2(16384.0h);
                    simdgroup_matrix<half, 8, 8> am;
                    am.thread_elements()[0] = h2.x; am.thread_elements()[1] = h2.y;
                    simdgroup_multiply_accumulate(a01, am, bm0, a01);
                    simdgroup_multiply_accumulate(a11, am, bm1, a11);
                }
            }
            float sc0 = ue8m0_to_f32(w2_scales[s_row0 + blk]);
            float sc1 = ue8m0_to_f32(w2_scales[s_row1 + blk]);
            o00 = fma(float2(sc0), float2(a00.thread_elements()[0], a00.thread_elements()[1]), o00);
            o10 = fma(float2(sc0), float2(a10.thread_elements()[0], a10.thread_elements()[1]), o10);
            o01 = fma(float2(sc1), float2(a01.thread_elements()[0], a01.thread_elements()[1]), o01);
            o11 = fma(float2(sc1), float2(a11.thread_elements()[0], a11.thread_elements()[1]), o11);
        }

        float rw00 = bk.weights[fn], rw01 = bk.weights[fn + 1u];
        float rw10 = bk.weights[c10], rw11 = bk.weights[c11];
        if (n0_out < p.out_dim) {
            expert_out[((ulong)bk.rows[fn] * p.top_k + bk.k_slots[fn]) * p.out_dim + n0_out] = o00.x * rw00;
            expert_out[((ulong)bk.rows[fn + 1u] * p.top_k + bk.k_slots[fn + 1u]) * p.out_dim + n0_out] = o00.y * rw01;
            if (r1_c0) expert_out[((ulong)bk.rows[c10] * p.top_k + bk.k_slots[c10]) * p.out_dim + n0_out] = o10.x * rw10;
            if (r1_c1) expert_out[((ulong)bk.rows[c11] * p.top_k + bk.k_slots[c11]) * p.out_dim + n0_out] = o10.y * rw11;
        }
        if (n1_out < p.out_dim) {
            expert_out[((ulong)bk.rows[fn] * p.top_k + bk.k_slots[fn]) * p.out_dim + n1_out] = o01.x * rw00;
            expert_out[((ulong)bk.rows[fn + 1u] * p.top_k + bk.k_slots[fn + 1u]) * p.out_dim + n1_out] = o01.y * rw01;
            if (r1_c0) expert_out[((ulong)bk.rows[c10] * p.top_k + bk.k_slots[c10]) * p.out_dim + n1_out] = o11.x * rw10;
            if (r1_c1) expert_out[((ulong)bk.rows[c11] * p.top_k + bk.k_slots[c11]) * p.out_dim + n1_out] = o11.y * rw11;
        }
        return;
    }

    bool c0_ok = fn < count;
    bool c1_ok = (fn + 1u) < count;
    uint c0_idx = min(fn, count - 1u);
    uint c1_idx = min(fn + 1u, count - 1u);
    device const half* h0_base = expert_hid + ((ulong)bk.rows[c0_idx] * p.top_k + bk.k_slots[c0_idx]) * p.in_dim + kx;
    device const half* h1_base = expert_hid + ((ulong)bk.rows[c1_idx] * p.top_k + bk.k_slots[c1_idx]) * p.in_dim + kx;
    float2 out0 = float2(0.0f), out1 = float2(0.0f);

    for (uint blk = 0u; blk < num_blocks; ++blk) {
        uint kq = blk * 32u;
        half4 va = *reinterpret_cast<device const half4*>(h0_base + kq);
        half4 vb = *reinterpret_cast<device const half4*>(h1_base + kq);

        uint w_off = blk * 4u + (fn >> 1u);
        uint w0 = w2_u32[w_row0 + w_off];
        uint w1 = w2_u32[w_row1 + w_off];

        simdgroup_matrix<float, 8, 8> acc0(0.0f), acc1(0.0f);
        #pragma unroll
        for (uint j = 0u; j < 4u; ++j) {
            simdgroup_matrix<half, 8, 8> bm;
            bm.thread_elements()[0] = va[j]; bm.thread_elements()[1] = vb[j];
            {
                uint s = w0 >> (4u * j);
                half2 h2 = as_type<half2>(((s & 0x00080008u) << 12u) | ((s & 0x00070007u) << 9u)) * half2(16384.0h);
                simdgroup_matrix<half, 8, 8> am;
                am.thread_elements()[0] = h2.x; am.thread_elements()[1] = h2.y;
                simdgroup_multiply_accumulate(acc0, am, bm, acc0);
            }
            {
                uint s = w1 >> (4u * j);
                half2 h2 = as_type<half2>(((s & 0x00080008u) << 12u) | ((s & 0x00070007u) << 9u)) * half2(16384.0h);
                simdgroup_matrix<half, 8, 8> am;
                am.thread_elements()[0] = h2.x; am.thread_elements()[1] = h2.y;
                simdgroup_multiply_accumulate(acc1, am, bm, acc1);
            }
        }
        float sc0 = ue8m0_to_f32(w2_scales[s_row0 + blk]);
        float sc1 = ue8m0_to_f32(w2_scales[s_row1 + blk]);
        out0 = fma(float2(sc0), float2(acc0.thread_elements()[0], acc0.thread_elements()[1]), out0);
        out1 = fma(float2(sc1), float2(acc1.thread_elements()[0], acc1.thread_elements()[1]), out1);
    }

    float rw0 = bk.weights[c0_idx], rw1 = bk.weights[c1_idx];
    if (n0_out < p.out_dim) {
        if (c0_ok) expert_out[((ulong)bk.rows[c0_idx] * p.top_k + bk.k_slots[c0_idx]) * p.out_dim + n0_out] = out0.x * rw0;
        if (c1_ok) expert_out[((ulong)bk.rows[c1_idx] * p.top_k + bk.k_slots[c1_idx]) * p.out_dim + n0_out] = out0.y * rw1;
    }
    if (n1_out < p.out_dim) {
        if (c0_ok) expert_out[((ulong)bk.rows[c0_idx] * p.top_k + bk.k_slots[c0_idx]) * p.out_dim + n1_out] = out1.x * rw0;
        if (c1_ok) expert_out[((ulong)bk.rows[c1_idx] * p.top_k + bk.k_slots[c1_idx]) * p.out_dim + n1_out] = out1.y * rw1;
    }
}

struct MoeReduceParams {
    uint M;
    uint top_k;
    uint latent_dim;
};

// Deterministic FP32 sum over k = 0..top_k of expert_out[m, k, n] -> out_lat[m, n]
// Grid: Threads((latent_dim, M, 1), tg=(256, 1, 1))
kernel void moe_reduce_topk_sum(
    device const float*  expert_out [[buffer(0)]], // [M, top_k, latent_dim] FP32
    device       bfloat* out_lat    [[buffer(1)]], // [M, latent_dim]
    constant MoeReduceParams& p     [[buffer(2)]],
    uint2 gid [[thread_position_in_grid]])
{
    uint n = gid.x;
    uint m = gid.y;
    if (m >= p.M || n >= p.latent_dim) return;

    float acc = 0.0f;
    for (uint k = 0u; k < p.top_k; ++k) {
        acc += expert_out[((ulong)m * p.top_k + k) * p.latent_dim + n];
    }
    out_lat[(ulong)m * p.latent_dim + n] = bfloat(acc);
}

struct MoeReduceNormParams {
    uint  M;
    uint  top_k;
    uint  latent_dim;
    float eps;
};

// Fused FP32 top-k sum + RMSNorm -> `out_norm[M, latent_dim]`!
// Eliminates 29 `rmsnorm_bf16` dispatches + 29 pipeline drains + 29 `routed_lat` roundtrips/pass!
// Grid: Threadgroups((M, 1, 1), tg=(256, 1, 1))
kernel void moe_reduce_topk_rmsnorm(
    device const float*  expert_out [[buffer(0)]], // [M, top_k, latent_dim] FP32
    device const bfloat* norm_w     [[buffer(1)]], // [latent_dim]
    device       bfloat* out_norm   [[buffer(2)]], // [M, latent_dim]
    device const float*  topk_w     [[buffer(3)]], // [M, top_k] (zero marks SafeHighK dropped slot!)
    constant MoeReduceNormParams& p [[buffer(4)]],
    uint m     [[threadgroup_position_in_grid]],
    uint tid   [[thread_index_in_threadgroup]],
    uint sg_id [[simdgroup_index_in_threadgroup]],
    uint lane  [[thread_index_in_simdgroup]])
{
    if (m >= p.M) return;
    uint D = p.latent_dim;
    device const float* m_base = expert_out + (ulong)m * p.top_k * D;
    device const float* w_row = topk_w + (ulong)m * p.top_k;

    float vals[8];
    float ss = 0.0f;
    uint iter = 0u;
    for (uint d = tid; d < D; d += 256u, ++iter) {
        float acc = 0.0f;
        for (uint k = 0u; k < p.top_k; ++k) {
            if (w_row[k] != 0.0f) acc += m_base[(ulong)k * D + d];
        }
        float v = float(bfloat(acc));
        if (iter < 8u) vals[iter] = v;
        ss = fma(v, v, ss);
    }

    ss = simd_sum(ss);
    threadgroup float sg_ss[8];
    if (lane == 0u) sg_ss[sg_id] = ss;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (sg_id == 0u) {
        float tot = simd_sum((lane < 8u) ? sg_ss[lane] : 0.0f);
        if (lane == 0u) sg_ss[0] = rsqrt(tot / float(D) + p.eps);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float inv_rms = sg_ss[0];

    device bfloat* y_row = out_norm + (ulong)m * D;
    iter = 0u;
    for (uint d = tid; d < D; d += 256u, ++iter) {
        float v;
        if (iter < 8u) {
            v = vals[iter];
        } else {
            float acc = 0.0f;
            for (uint k = 0u; k < p.top_k; ++k) {
                if (w_row[k] != 0.0f) acc += m_base[(ulong)k * D + d];
            }
            v = float(bfloat(acc));
        }
        y_row[d] = bfloat(v * inv_rms * float(norm_w[d]));
    }
}

// ----------------------------------------------------------------------------
// 9. Per-Lane 4-Way Blended LoRA SGMV Kernels
// ----------------------------------------------------------------------------

struct LoraMeta {
    uint  rank;
    float scale;
};

struct RowLora {
    int   id;
    float weight;
};

struct LoraParams {
    uint m;
    uint in_dim;
    uint out_dim;
    uint max_rank;
    uint y_col_off;
    uint y_stride;
};

kernel void lora_sgmv_shrink(
    device const bfloat*   X        [[buffer(0)]],
    device const bfloat*   A_slab   [[buffer(1)]],
    device const RowLora*  row_lora [[buffer(2)]],
    device const LoraMeta* meta     [[buffer(3)]],
    device       float*    mid      [[buffer(4)]],
    constant     LoraParams& p      [[buffer(5)]],
    uint2 tg_pos [[threadgroup_position_in_grid]],
    uint  lane   [[thread_index_in_simdgroup]])
{
    uint r = tg_pos.x;
    uint m = tg_pos.y;
    if (m >= p.m || r >= p.max_rank) return;

    RowLora rl = row_lora[m];
    if (rl.id < 0 || rl.weight == 0.0f) return;
    LoraMeta am = meta[uint(rl.id)];
    if (r >= am.rank) return;

    device const bfloat* x_row = X + (ulong)m * p.in_dim;
    device const bfloat* a_row = A_slab + ((ulong)uint(rl.id) * p.max_rank + r) * p.in_dim;

    float acc = 0.0f;
    uint vec4_cnt = p.in_dim >> 2u;
    device const bfloat4* x4 = reinterpret_cast<device const bfloat4*>(x_row);
    device const bfloat4* a4 = reinterpret_cast<device const bfloat4*>(a_row);
    for (uint i = lane; i < vec4_cnt; i += 32u) {
        acc += dot(float4(x4[i]), float4(a4[i]));
    }
    float total = simd_sum(acc);
    if (lane == 0u) {
        mid[(ulong)m * p.max_rank + r] = total * am.scale * rl.weight;
    }
}

kernel void lora_sgmv_expand_add(
    device const float*    mid      [[buffer(0)]],
    device const bfloat*   B_slab   [[buffer(1)]],
    device const RowLora*  row_lora [[buffer(2)]],
    device const LoraMeta* meta     [[buffer(3)]],
    device       bfloat*   Y        [[buffer(4)]],
    constant     LoraParams& p      [[buffer(5)]],
    uint2 gid [[thread_position_in_grid]])
{
    uint n = gid.x;
    uint m = gid.y;
    if (m >= p.m || n >= p.out_dim) return;

    RowLora rl = row_lora[m];
    if (rl.id < 0 || rl.weight == 0.0f) return;
    uint rank = meta[uint(rl.id)].rank;
    if (rank == 0u) return;

    device const float*  m_row = mid + (ulong)m * p.max_rank;
    device const bfloat* b_row = B_slab + ((ulong)uint(rl.id) * p.out_dim + n) * p.max_rank;

    float acc = 0.0f;
    for (uint r = 0u; r < rank; ++r) {
        acc = fma(m_row[r], float(b_row[r]), acc);
    }
    ulong y_idx = (ulong)m * p.y_stride + p.y_col_off + n;
    Y[y_idx] = bfloat(float(Y[y_idx]) + acc);
}

// ----------------------------------------------------------------------------
// 10. Parallel Vocab Argmax (262,144 FP32 logits -> argmax token ID per row)
// ----------------------------------------------------------------------------

struct ArgmaxParams {
    uint M;
    uint vocab_size;
};

// Grid: Threadgroups((M, 1, 1), tg=(256, 1, 1))
kernel void argmax_logits_f32(
    device const float* logits   [[buffer(0)]], // [M, vocab_size]
    device       uint*  out_ids  [[buffer(1)]], // [M]
    device       float* out_vals [[buffer(2)]], // [M]
    constant ArgmaxParams& p     [[buffer(3)]],
    uint m     [[threadgroup_position_in_grid]],
    uint tid   [[thread_index_in_threadgroup]],
    uint sg_id [[simdgroup_index_in_threadgroup]],
    uint lane  [[thread_index_in_simdgroup]])
{
    if (m >= p.M) return;
    device const float* row = logits + (ulong)m * p.vocab_size;

    float best_v = -INFINITY;
    uint  best_i = 0u;
    uint v4 = p.vocab_size >> 2u;
    device const float4* row4 = reinterpret_cast<device const float4*>(row);
    for (uint i = tid; i < v4; i += 256u) {
        float4 v = row4[i];
        uint base_i = i << 2u;
        if (v.x > best_v) { best_v = v.x; best_i = base_i; }
        if (v.y > best_v) { best_v = v.y; best_i = base_i + 1u; }
        if (v.z > best_v) { best_v = v.z; best_i = base_i + 2u; }
        if (v.w > best_v) { best_v = v.w; best_i = base_i + 3u; }
    }
    for (uint i = (v4 << 2u) + tid; i < p.vocab_size; i += 256u) {
        float v = row[i];
        if (v > best_v) {
            best_v = v;
            best_i = i;
        }
    }

    float sg_max = simd_max(best_v);
    uint sg_best = simd_min((best_v == sg_max) ? best_i : 0xFFFFFFFFu);
    threadgroup float tg_v[8];
    threadgroup uint  tg_i[8];
    if (lane == 0u) {
        tg_v[sg_id] = sg_max;
        tg_i[sg_id] = sg_best;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (sg_id == 0u) {
        float v = (lane < 8u) ? tg_v[lane] : -INFINITY;
        uint  i = (lane < 8u) ? tg_i[lane] : 0xFFFFFFFFu;
        float vmax = simd_max(v);
        uint  imax = simd_min((v == vmax) ? i : 0xFFFFFFFFu);
        if (lane == 0u) {
            out_ids[m] = imax;
            out_vals[m] = vmax;
        }
    }
}

// Parallel Top-2 + exact softmax draft probabilities over 262,144 vocab logits in ONE pass!
// Used by batched 8-node MTP tree drafting for both greedy branching and lossless T > 0 verify.
// Grid: Threadgroups((M, 1, 1), tg=(256, 1, 1))
kernel void top2_logits_f32(
    device const float* logits    [[buffer(0)]], // [M, vocab_size]
    device       uint*  out_ids   [[buffer(1)]], // [M * 2]
    device       float* out_vals  [[buffer(2)]], // [M * 2]
    device       float* out_probs [[buffer(3)]], // [M * 2]
    constant ArgmaxParams& p      [[buffer(4)]],
    uint m     [[threadgroup_position_in_grid]],
    uint tid   [[thread_index_in_threadgroup]],
    uint sg_id [[simdgroup_index_in_threadgroup]],
    uint lane  [[thread_index_in_simdgroup]])
{
    if (m >= p.M) return;
    device const float* row = logits + (ulong)m * p.vocab_size;

    // Pass 1: find local top-2 per thread
    float b1_v = -INFINITY, b2_v = -INFINITY;
    uint  b1_i = 0xFFFFFFFFu, b2_i = 0xFFFFFFFFu;
    for (uint i = tid; i < p.vocab_size; i += 256u) {
        float v = row[i];
        if (v > b1_v) {
            b2_v = b1_v; b2_i = b1_i;
            b1_v = v;    b1_i = i;
        } else if (v > b2_v) {
            b2_v = v;    b2_i = i;
        }
    }

    // Reduce top-1 across threadgroup
    float sg_m1 = simd_max(b1_v);
    uint  sg_i1 = simd_min((b1_v == sg_m1) ? b1_i : 0xFFFFFFFFu);
    threadgroup float tg_v[8];
    threadgroup uint  tg_i[8];
    threadgroup float g_top1_v;
    threadgroup uint  g_top1_i;
    if (lane == 0u) {
        tg_v[sg_id] = sg_m1;
        tg_i[sg_id] = sg_i1;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (sg_id == 0u) {
        float v = (lane < 8u) ? tg_v[lane] : -INFINITY;
        uint  i = (lane < 8u) ? tg_i[lane] : 0xFFFFFFFFu;
        float vmax = simd_max(v);
        uint  imax = simd_min((v == vmax) ? i : 0xFFFFFFFFu);
        if (lane == 0u) {
            g_top1_v = vmax;
            g_top1_i = imax;
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    // Mask out top-1 and reduce top-2 across threadgroup
    float cand2_v = (b1_i == g_top1_i) ? b2_v : b1_v;
    uint  cand2_i = (b1_i == g_top1_i) ? b2_i : b1_i;
    float sg_m2 = simd_max(cand2_v);
    uint  sg_i2 = simd_min((cand2_v == sg_m2) ? cand2_i : 0xFFFFFFFFu);
    if (lane == 0u) {
        tg_v[sg_id] = sg_m2;
        tg_i[sg_id] = sg_i2;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    threadgroup float g_top2_v;
    threadgroup uint  g_top2_i;
    if (sg_id == 0u) {
        float v = (lane < 8u) ? tg_v[lane] : -INFINITY;
        uint  i = (lane < 8u) ? tg_i[lane] : 0xFFFFFFFFu;
        float vmax = simd_max(v);
        uint  imax = simd_min((v == vmax) ? i : 0xFFFFFFFFu);
        if (lane == 0u) {
            g_top2_v = vmax;
            g_top2_i = imax;
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    // Pass 2: exact softmax denominator sum_exp = sum_i exp(logits[i] - g_top1_v)
    float vmax = g_top1_v;
    float sum_e = 0.0f;
    for (uint i = tid; i < p.vocab_size; i += 256u) {
        sum_e += exp(row[i] - vmax);
    }
    sum_e = simd_sum(sum_e);
    if (lane == 0u) tg_v[sg_id] = sum_e;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (sg_id == 0u) {
        float tot = simd_sum((lane < 8u) ? tg_v[lane] : 0.0f);
        if (lane == 0u) {
            float inv_z = (tot > 0.0f && isfinite(tot)) ? (1.0f / tot) : 1.0f;
            out_ids[m * 2u + 0u]   = g_top1_i;
            out_ids[m * 2u + 1u]   = g_top2_i;
            out_vals[m * 2u + 0u]  = g_top1_v;
            out_vals[m * 2u + 1u]  = g_top2_v;
            out_probs[m * 2u + 0u] = inv_z; // exp(top1 - top1) / Z
            out_probs[m * 2u + 1u] = exp(g_top2_v - vmax) * inv_z;
        }
    }
}

// Lossless shortlist-remapped argmax over compact `V_short` logits (`8k..32k`, fits inside M4 Max 48 MB SLC!).
// Writes the true full-vocab Tekken ID (`id_map[best_short_idx]`) directly into `out_ids[m]`.
// Grid: Threadgroups((M, 1, 1), tg=(256, 1, 1))
kernel void argmax_logits_f32_remap(
    device const float* logits   [[buffer(0)]], // [M, V_short]
    device       uint*  out_ids  [[buffer(1)]], // [M] (remapped to full vocab IDs!)
    device       float* out_vals [[buffer(2)]], // [M]
    device const uint*  id_map   [[buffer(3)]], // [V_short]
    constant ArgmaxParams& p     [[buffer(4)]],
    uint m     [[threadgroup_position_in_grid]],
    uint tid   [[thread_index_in_threadgroup]],
    uint sg_id [[simdgroup_index_in_threadgroup]],
    uint lane  [[thread_index_in_simdgroup]])
{
    if (m >= p.M) return;
    device const float* row = logits + (ulong)m * p.vocab_size;

    float best_v = -INFINITY;
    uint  best_i = 0u;
    uint v4 = p.vocab_size >> 2u;
    device const float4* row4 = reinterpret_cast<device const float4*>(row);
    for (uint i = tid; i < v4; i += 256u) {
        float4 v = row4[i];
        uint base_i = i << 2u;
        if (v.x > best_v) { best_v = v.x; best_i = base_i; }
        if (v.y > best_v) { best_v = v.y; best_i = base_i + 1u; }
        if (v.z > best_v) { best_v = v.z; best_i = base_i + 2u; }
        if (v.w > best_v) { best_v = v.w; best_i = base_i + 3u; }
    }
    for (uint i = (v4 << 2u) + tid; i < p.vocab_size; i += 256u) {
        float v = row[i];
        if (v > best_v) {
            best_v = v;
            best_i = i;
        }
    }

    float sg_max = simd_max(best_v);
    uint sg_best = simd_min((best_v == sg_max) ? best_i : 0xFFFFFFFFu);
    threadgroup float tg_v[8];
    threadgroup uint  tg_i[8];
    if (lane == 0u) {
        tg_v[sg_id] = sg_max;
        tg_i[sg_id] = sg_best;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (sg_id == 0u) {
        float v = (lane < 8u) ? tg_v[lane] : -INFINITY;
        uint  i = (lane < 8u) ? tg_i[lane] : 0xFFFFFFFFu;
        float vmax = simd_max(v);
        uint  imax = simd_min((v == vmax) ? i : 0xFFFFFFFFu);
        if (lane == 0u) {
            out_ids[m] = (imax < p.vocab_size) ? id_map[imax] : 0u;
            out_vals[m] = vmax;
        }
    }
}

// Lossless shortlist-remapped Top-2 + softmax probabilities over compact `V_short` logits.
// Grid: Threadgroups((M, 1, 1), tg=(256, 1, 1))
kernel void top2_logits_f32_remap(
    device const float* logits    [[buffer(0)]], // [M, V_short]
    device       uint*  out_ids   [[buffer(1)]], // [M * 2] (remapped to full vocab IDs!)
    device       float* out_vals  [[buffer(2)]], // [M * 2]
    device       float* out_probs [[buffer(3)]], // [M * 2]
    device const uint*  id_map    [[buffer(4)]], // [V_short]
    constant ArgmaxParams& p      [[buffer(5)]],
    uint m     [[threadgroup_position_in_grid]],
    uint tid   [[thread_index_in_threadgroup]],
    uint sg_id [[simdgroup_index_in_threadgroup]],
    uint lane  [[thread_index_in_simdgroup]])
{
    if (m >= p.M) return;
    device const float* row = logits + (ulong)m * p.vocab_size;

    float b1_v = -INFINITY, b2_v = -INFINITY;
    uint  b1_i = 0xFFFFFFFFu, b2_i = 0xFFFFFFFFu;
    for (uint i = tid; i < p.vocab_size; i += 256u) {
        float v = row[i];
        if (v > b1_v) {
            b2_v = b1_v; b2_i = b1_i;
            b1_v = v;    b1_i = i;
        } else if (v > b2_v) {
            b2_v = v;    b2_i = i;
        }
    }

    float sg_m1 = simd_max(b1_v);
    uint  sg_i1 = simd_min((b1_v == sg_m1) ? b1_i : 0xFFFFFFFFu);
    threadgroup float tg_v[8];
    threadgroup uint  tg_i[8];
    threadgroup float g_top1_v;
    threadgroup uint  g_top1_i;
    if (lane == 0u) {
        tg_v[sg_id] = sg_m1;
        tg_i[sg_id] = sg_i1;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (sg_id == 0u) {
        float v = (lane < 8u) ? tg_v[lane] : -INFINITY;
        uint  i = (lane < 8u) ? tg_i[lane] : 0xFFFFFFFFu;
        float vmax = simd_max(v);
        uint  imax = simd_min((v == vmax) ? i : 0xFFFFFFFFu);
        if (lane == 0u) {
            g_top1_v = vmax;
            g_top1_i = imax;
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    float cand2_v = (b1_i == g_top1_i) ? b2_v : b1_v;
    uint  cand2_i = (b1_i == g_top1_i) ? b2_i : b1_i;
    float sg_m2 = simd_max(cand2_v);
    uint  sg_i2 = simd_min((cand2_v == sg_m2) ? cand2_i : 0xFFFFFFFFu);
    if (lane == 0u) {
        tg_v[sg_id] = sg_m2;
        tg_i[sg_id] = sg_i2;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    threadgroup float g_top2_v;
    threadgroup uint  g_top2_i;
    if (sg_id == 0u) {
        float v = (lane < 8u) ? tg_v[lane] : -INFINITY;
        uint  i = (lane < 8u) ? tg_i[lane] : 0xFFFFFFFFu;
        float vmax = simd_max(v);
        uint  imax = simd_min((v == vmax) ? i : 0xFFFFFFFFu);
        if (lane == 0u) {
            g_top2_v = vmax;
            g_top2_i = imax;
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    float vmax = g_top1_v;
    float sum_e = 0.0f;
    for (uint i = tid; i < p.vocab_size; i += 256u) {
        sum_e += exp(row[i] - vmax);
    }
    sum_e = simd_sum(sum_e);
    if (lane == 0u) tg_v[sg_id] = sum_e;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (sg_id == 0u) {
        float tot = simd_sum((lane < 8u) ? tg_v[lane] : 0.0f);
        if (lane == 0u) {
            float inv_z = (tot > 0.0f && isfinite(tot)) ? (1.0f / tot) : 1.0f;
            out_ids[m * 2u + 0u]   = (g_top1_i < p.vocab_size) ? id_map[g_top1_i] : 0u;
            out_ids[m * 2u + 1u]   = (g_top2_i < p.vocab_size) ? id_map[g_top2_i] : 0u;
            out_vals[m * 2u + 0u]  = g_top1_v;
            out_vals[m * 2u + 1u]  = g_top2_v;
            out_probs[m * 2u + 0u] = inv_z;
            out_probs[m * 2u + 1u] = exp(g_top2_v - vmax) * inv_z;
        }
    }
}

// ----------------------------------------------------------------------------
// MP7-4: 1-Pass Constant-B 2-Branch Tree Argmax & Margin Gate (ZERO softmax pass!)
// ----------------------------------------------------------------------------

struct Top2MarginParams {
    uint  M;
    uint  vocab_size;
    float margin_thresh; // default 2.2f
};

// 1-pass top-2 + margin gate (`tree_b_meta[0] = active`, `tree_b_meta[1] = runner_up`).
// Grid: Threadgroups((1, 1, 1), tg=(256, 1, 1))
kernel void top2_margin_argmax_f32(
    device const float* logits      [[buffer(0)]],
    device       uint*  out_id      [[buffer(1)]],
    device       uint*  tree_b_meta [[buffer(2)]], // [0]=active, [1]=runner_up
    constant Top2MarginParams& p    [[buffer(3)]],
    uint tid   [[thread_index_in_threadgroup]],
    uint sg_id [[simdgroup_index_in_threadgroup]],
    uint lane  [[thread_index_in_simdgroup]])
{
    float b1_v = -INFINITY, b2_v = -INFINITY;
    uint  b1_i = 0xFFFFFFFFu, b2_i = 0xFFFFFFFFu;
    uint v4 = p.vocab_size >> 2u;
    device const float4* row4 = reinterpret_cast<device const float4*>(logits);
    for (uint i = tid; i < v4; i += 256u) {
        float4 v = row4[i];
        uint base_i = i << 2u;
        float vals[4] = { v.x, v.y, v.z, v.w };
        #pragma unroll
        for (uint k = 0u; k < 4u; ++k) {
            float x = vals[k];
            uint idx = base_i + k;
            if (x > b1_v) { b2_v = b1_v; b2_i = b1_i; b1_v = x; b1_i = idx; }
            else if (x > b2_v) { b2_v = x; b2_i = idx; }
        }
    }
    for (uint i = (v4 << 2u) + tid; i < p.vocab_size; i += 256u) {
        float x = logits[i];
        if (x > b1_v) { b2_v = b1_v; b2_i = b1_i; b1_v = x; b1_i = i; }
        else if (x > b2_v) { b2_v = x; b2_i = i; }
    }

    float sg_m1 = simd_max(b1_v);
    uint  sg_i1 = simd_min((b1_v == sg_m1) ? b1_i : 0xFFFFFFFFu);
    threadgroup float tg_v[8];
    threadgroup uint  tg_i[8];
    threadgroup float g_top1_v;
    threadgroup uint  g_top1_i;
    if (lane == 0u) { tg_v[sg_id] = sg_m1; tg_i[sg_id] = sg_i1; }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (sg_id == 0u) {
        float v = (lane < 8u) ? tg_v[lane] : -INFINITY;
        uint  i = (lane < 8u) ? tg_i[lane] : 0xFFFFFFFFu;
        float vmax = simd_max(v);
        uint  imax = simd_min((v == vmax) ? i : 0xFFFFFFFFu);
        if (lane == 0u) { g_top1_v = vmax; g_top1_i = imax; }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    float cand2_v = (b1_i == g_top1_i) ? b2_v : b1_v;
    uint  cand2_i = (b1_i == g_top1_i) ? b2_i : b1_i;
    float sg_m2 = simd_max(cand2_v);
    uint  sg_i2 = simd_min((cand2_v == sg_m2) ? cand2_i : 0xFFFFFFFFu);
    if (lane == 0u) { tg_v[sg_id] = sg_m2; tg_i[sg_id] = sg_i2; }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (sg_id == 0u) {
        float v = (lane < 8u) ? tg_v[lane] : -INFINITY;
        uint  i = (lane < 8u) ? tg_i[lane] : 0xFFFFFFFFu;
        float vmax = simd_max(v);
        uint  imax = simd_min((v == vmax) ? i : 0xFFFFFFFFu);
        if (lane == 0u) {
            uint id1 = (g_top1_i < p.vocab_size) ? g_top1_i : 0u;
            uint id2 = (imax < p.vocab_size) ? imax : id1;
            out_id[0] = id1;
            bool active = (id2 != id1) && ((g_top1_v - vmax) < p.margin_thresh);
            tree_b_meta[0] = active ? 1u : 0u;
            tree_b_meta[1] = id2;
        }
    }
}

// 1-pass shortlist-remapped top-2 + margin gate (`tree_b_meta[0] = active`, `tree_b_meta[1] = runner_up`).
// Grid: Threadgroups((1, 1, 1), tg=(256, 1, 1))
kernel void top2_margin_argmax_f32_remap(
    device const float* logits      [[buffer(0)]],
    device       uint*  out_id      [[buffer(1)]],
    device       uint*  tree_b_meta [[buffer(2)]],
    device const uint*  id_map      [[buffer(3)]],
    constant Top2MarginParams& p    [[buffer(4)]],
    uint tid   [[thread_index_in_threadgroup]],
    uint sg_id [[simdgroup_index_in_threadgroup]],
    uint lane  [[thread_index_in_simdgroup]])
{
    float b1_v = -INFINITY, b2_v = -INFINITY;
    uint  b1_i = 0xFFFFFFFFu, b2_i = 0xFFFFFFFFu;
    uint v4 = p.vocab_size >> 2u;
    device const float4* row4 = reinterpret_cast<device const float4*>(logits);
    for (uint i = tid; i < v4; i += 256u) {
        float4 v = row4[i];
        uint base_i = i << 2u;
        float vals[4] = { v.x, v.y, v.z, v.w };
        #pragma unroll
        for (uint k = 0u; k < 4u; ++k) {
            float x = vals[k];
            uint idx = base_i + k;
            if (x > b1_v) { b2_v = b1_v; b2_i = b1_i; b1_v = x; b1_i = idx; }
            else if (x > b2_v) { b2_v = x; b2_i = idx; }
        }
    }
    for (uint i = (v4 << 2u) + tid; i < p.vocab_size; i += 256u) {
        float x = logits[i];
        if (x > b1_v) { b2_v = b1_v; b2_i = b1_i; b1_v = x; b1_i = i; }
        else if (x > b2_v) { b2_v = x; b2_i = i; }
    }

    float sg_m1 = simd_max(b1_v);
    uint  sg_i1 = simd_min((b1_v == sg_m1) ? b1_i : 0xFFFFFFFFu);
    threadgroup float tg_v[8];
    threadgroup uint  tg_i[8];
    threadgroup float g_top1_v;
    threadgroup uint  g_top1_i;
    if (lane == 0u) { tg_v[sg_id] = sg_m1; tg_i[sg_id] = sg_i1; }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (sg_id == 0u) {
        float v = (lane < 8u) ? tg_v[lane] : -INFINITY;
        uint  i = (lane < 8u) ? tg_i[lane] : 0xFFFFFFFFu;
        float vmax = simd_max(v);
        uint  imax = simd_min((v == vmax) ? i : 0xFFFFFFFFu);
        if (lane == 0u) { g_top1_v = vmax; g_top1_i = imax; }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    float cand2_v = (b1_i == g_top1_i) ? b2_v : b1_v;
    uint  cand2_i = (b1_i == g_top1_i) ? b2_i : b1_i;
    float sg_m2 = simd_max(cand2_v);
    uint  sg_i2 = simd_min((cand2_v == sg_m2) ? cand2_i : 0xFFFFFFFFu);
    if (lane == 0u) { tg_v[sg_id] = sg_m2; tg_i[sg_id] = sg_i2; }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (sg_id == 0u) {
        float v = (lane < 8u) ? tg_v[lane] : -INFINITY;
        uint  i = (lane < 8u) ? tg_i[lane] : 0xFFFFFFFFu;
        float vmax = simd_max(v);
        uint  imax = simd_min((v == vmax) ? i : 0xFFFFFFFFu);
        if (lane == 0u) {
            uint id1 = (g_top1_i < p.vocab_size) ? id_map[g_top1_i] : 0u;
            uint id2 = (imax < p.vocab_size) ? id_map[imax] : id1;
            out_id[0] = id1;
            bool active = (id2 != id1) && ((g_top1_v - vmax) < p.margin_thresh);
            tree_b_meta[0] = active ? 1u : 0u;
            tree_b_meta[1] = id2;
        }
    }
}

// Writes `tree_b_meta[0] ? tree_b_meta[1] : argmax(logits)` into `out_id[0]` (step d=2 of 1-CB Constant-B!).
// Grid: Threadgroups((1, 1, 1), tg=(256, 1, 1))
kernel void argmax_logits_f32_branch_b(
    device const float* logits      [[buffer(0)]],
    device       uint*  out_id      [[buffer(1)]],
    device const uint*  tree_b_meta [[buffer(2)]],
    constant ArgmaxParams& p        [[buffer(3)]],
    uint tid   [[thread_index_in_threadgroup]],
    uint sg_id [[simdgroup_index_in_threadgroup]],
    uint lane  [[thread_index_in_simdgroup]])
{
    if (tree_b_meta[0] != 0u) {
        if (tid == 0u) out_id[0] = tree_b_meta[1];
        return;
    }
    float best_v = -INFINITY;
    uint  best_i = 0u;
    uint v4 = p.vocab_size >> 2u;
    device const float4* row4 = reinterpret_cast<device const float4*>(logits);
    for (uint i = tid; i < v4; i += 256u) {
        float4 v = row4[i];
        uint base_i = i << 2u;
        if (v.x > best_v) { best_v = v.x; best_i = base_i; }
        if (v.y > best_v) { best_v = v.y; best_i = base_i + 1u; }
        if (v.z > best_v) { best_v = v.z; best_i = base_i + 2u; }
        if (v.w > best_v) { best_v = v.w; best_i = base_i + 3u; }
    }
    for (uint i = (v4 << 2u) + tid; i < p.vocab_size; i += 256u) {
        float v = logits[i];
        if (v > best_v) { best_v = v; best_i = i; }
    }
    float sg_max = simd_max(best_v);
    uint  sg_best = simd_min((best_v == sg_max) ? best_i : 0xFFFFFFFFu);
    threadgroup float tg_v[8];
    threadgroup uint  tg_i[8];
    if (lane == 0u) { tg_v[sg_id] = sg_max; tg_i[sg_id] = sg_best; }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (sg_id == 0u) {
        float v = (lane < 8u) ? tg_v[lane] : -INFINITY;
        uint  i = (lane < 8u) ? tg_i[lane] : 0xFFFFFFFFu;
        float vmax = simd_max(v);
        uint  imax = simd_min((v == vmax) ? i : 0xFFFFFFFFu);
        if (lane == 0u) out_id[0] = (imax < p.vocab_size) ? imax : 0u;
    }
}

// Shortlist-remapped Constant-B step d=2 argmax: writes `tree_b_meta[0] ? tree_b_meta[1] : id_map[argmax]`.
// Grid: Threadgroups((1, 1, 1), tg=(256, 1, 1))
kernel void argmax_logits_f32_remap_branch_b(
    device const float* logits      [[buffer(0)]],
    device       uint*  out_id      [[buffer(1)]],
    device const uint*  tree_b_meta [[buffer(2)]],
    device const uint*  id_map      [[buffer(3)]],
    constant ArgmaxParams& p        [[buffer(4)]],
    uint tid   [[thread_index_in_threadgroup]],
    uint sg_id [[simdgroup_index_in_threadgroup]],
    uint lane  [[thread_index_in_simdgroup]])
{
    if (tree_b_meta[0] != 0u) {
        if (tid == 0u) out_id[0] = tree_b_meta[1];
        return;
    }
    float best_v = -INFINITY;
    uint  best_i = 0u;
    uint v4 = p.vocab_size >> 2u;
    device const float4* row4 = reinterpret_cast<device const float4*>(logits);
    for (uint i = tid; i < v4; i += 256u) {
        float4 v = row4[i];
        uint base_i = i << 2u;
        if (v.x > best_v) { best_v = v.x; best_i = base_i; }
        if (v.y > best_v) { best_v = v.y; best_i = base_i + 1u; }
        if (v.z > best_v) { best_v = v.z; best_i = base_i + 2u; }
        if (v.w > best_v) { best_v = v.w; best_i = base_i + 3u; }
    }
    for (uint i = (v4 << 2u) + tid; i < p.vocab_size; i += 256u) {
        float v = logits[i];
        if (v > best_v) { best_v = v; best_i = i; }
    }
    float sg_max = simd_max(best_v);
    uint  sg_best = simd_min((best_v == sg_max) ? best_i : 0xFFFFFFFFu);
    threadgroup float tg_v[8];
    threadgroup uint  tg_i[8];
    if (lane == 0u) { tg_v[sg_id] = sg_max; tg_i[sg_id] = sg_best; }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (sg_id == 0u) {
        float v = (lane < 8u) ? tg_v[lane] : -INFINITY;
        uint  i = (lane < 8u) ? tg_i[lane] : 0xFFFFFFFFu;
        float vmax = simd_max(v);
        uint  imax = simd_min((v == vmax) ? i : 0xFFFFFFFFu);
        if (lane == 0u) out_id[0] = (imax < p.vocab_size) ? id_map[imax] : 0u;
    }
}

// ============================================================================
// Magic Pass #8: Prefill Breakthrough Kernels
//   1. `gdp_wy_prefill_h3`: Fused L2-norm + decay/beta + Chunk-8 WY Householder-3
//      `simdgroup_matrix<float, 8, 8>` recurrence (100% FP32 exact, 0 l2norm dispatch!)
//   2. `dsa_paged_attention_mqa16_bk32`: Register-resident Q + BK=32 + 8-lane
//      SIMD-parallel online softmax (2x fewer barriers & rescalings, 20.2 KB SRAM!)
//   3. `moe_coalesce_experts_prefill32` + `moe_mxfp4_w{1,2}_prefill64_b32`:
//      32-token super-buckets, 64 output rows/TG, zero split-K (4x weight reuse!)
// ============================================================================

struct GdpWyPrefillParams {
    uint  B;
    uint  T;
    uint  num_heads;       // 24
    uint  dk;              // 128
    uint  dv;              // 64
    uint  num_householder; // 3
    uint  has_lower_bound;
    float decay_min_exp;
    float eps;             // 1e-6
};

// Chunk-8 WY Householder-3 GDP Prefill Kernel (`TB = 8` tokens = `24` Householder updates, `DB = 32` Dv rows/TG):
// - Fuses `gdp_l2norm_decay_beta` + 3-Householder recurrence into ONE SRAM-tiled pass!
// - State `S[8, 128]` lives 100% in `simdgroup_matrix<float, 8, 8>` registers across all `T` tokens!
// - Zero division (pure decay prefix products `d_pair[a][b] <= 1.0`), 100% FP32 exact (`cos = 1.000000`)!
// - Grid: Threadgroups((num_heads, dv / 32, B), tg=(32, 4, 1)) -> 48 TGs saturate all 40 M4 Max GPU cores!
kernel void gdp_wy_prefill_h3(
    device const bfloat* mixed     [[buffer(0)]], // [B, T, conv_dim] (raw post-conv1d_silu)
    device const bfloat* decay_in  [[buffer(1)]], // [B, T, H]
    device const float*  a_log     [[buffer(2)]], // [H]
    device const float*  dt_bias   [[buffer(3)]], // [H]
    device const bfloat* beta_in   [[buffer(4)]], // [B, T, R * H]
    device       float*  ssm_state [[buffer(5)]], // [max_slots, H, Dv, Dk] FP32
    device const uint*   slot_ids  [[buffer(6)]], // [B]
    device       bfloat* y_out     [[buffer(7)]], // [B, T, H * Dv]
    constant GdpWyPrefillParams& p [[buffer(8)]],
    uint3 tg_id [[threadgroup_position_in_grid]],
    uint  sg_id [[simdgroup_index_in_threadgroup]],
    uint  lane  [[thread_index_in_simdgroup]])
{
    uint h = tg_id.x;
    uint dv_tg_base = tg_id.y * 32u;
    uint b = tg_id.z;
    if (h >= p.num_heads || dv_tg_base >= p.dv || b >= p.B) return;

    uint tid = sg_id * 32u + lane;
    uint slot = slot_ids[b];
    uint H = p.num_heads;
    uint d_q = H * 128u;
    uint d_k = 3u * d_q;
    uint d_v = 3u * H * 64u;
    uint conv_dim = d_q + d_k + d_v;
    uint dv_sg_base = dv_tg_base + sg_id * 8u;

    // 23.4 KB SRAM (100% FP32): QK[32][128] + M[32][24] + U[4][8][24] + SQ[4][8][8] + scalars
    threadgroup float QK_sh[32][128];
    threadgroup float M_sh[32][24];
    threadgroup float U_sh[4][8][24];
    threadgroup float SQ_sh[4][8][8];
    threadgroup float g_sh[8];
    threadgroup float beta_sh[24];
    threadgroup float d_init[8];
    threadgroup float d_pair[8][8];

    // Load S_sg[8, 128] ONCE into 16 hardware simdgroup_matrix<float, 8, 8> registers!
    device float* st_base = ssm_state + (((ulong)slot * H + h) * 64ul + dv_sg_base) * 128ul;
    simdgroup_matrix<float, 8, 8> s_reg[16];
    #pragma unroll
    for (uint dc = 0u; dc < 16u; ++dc) {
        simdgroup_load(s_reg[dc], st_base + dc * 8u, 128, ulong2(0), false);
    }

    float a_log_h = a_log[h];
    float dt_bias_h = dt_bias[h];
    float q_inv_sqrt = rsqrt(128.0f);

    for (uint t0 = 0u; t0 < p.T; t0 += 8u) {
        uint tc = min(8u, p.T - t0);
        uint nc = tc * 3u;

        // 1. Fused load + L2 norm of K[0..23] and Q[0..7] into QK_sh[32][128]
        for (uint v = sg_id; v < 32u; v += 4u) {
            if (v < 24u) {
                uint t = v / 3u;
                uint r = v % 3u;
                if (t < tc) {
                    ulong m_idx = (ulong)b * p.T + (t0 + t);
                    device const bfloat* k_ptr = mixed + m_idx * conv_dim + d_q + ((ulong)r * H + h) * 128u;
                    float4 kv = float4(*reinterpret_cast<device const bfloat4*>(k_ptr + lane * 4u));
                    float k_scale = rsqrt(simd_sum(dot(kv, kv)) + p.eps);
                    *reinterpret_cast<threadgroup float4*>(&QK_sh[v][lane * 4u]) = float4(bfloat4(kv * k_scale));
                } else {
                    *reinterpret_cast<threadgroup float4*>(&QK_sh[v][lane * 4u]) = float4(0.0f);
                }
            } else {
                uint t = v - 24u;
                if (t < tc) {
                    ulong m_idx = (ulong)b * p.T + (t0 + t);
                    device const bfloat* q_ptr = mixed + m_idx * conv_dim + (ulong)h * 128u;
                    float4 qv = float4(*reinterpret_cast<device const bfloat4*>(q_ptr + lane * 4u));
                    float q_scale = rsqrt(simd_sum(dot(qv, qv)) + p.eps) * q_inv_sqrt;
                    *reinterpret_cast<threadgroup float4*>(&QK_sh[v][lane * 4u]) = float4(bfloat4(qv * q_scale));
                } else {
                    *reinterpret_cast<threadgroup float4*>(&QK_sh[v][lane * 4u]) = float4(0.0f);
                }
            }
        }

        // Compute g_sh[0..7] and beta_sh[0..23] concurrently
        if (tid < 8u) {
            if (tid < tc) {
                ulong m_idx = (ulong)b * p.T + (t0 + tid);
                float a = float(decay_in[m_idx * H + h]);
                float g = exp(-exp(a_log_h) * softplus_f32(a + dt_bias_h));
                if (p.has_lower_bound != 0u) {
                    g = clamp(g, p.decay_min_exp, 1.0f);
                }
                g_sh[tid] = g;
                for (uint r = 0u; r < 3u; ++r) {
                    float bv = float(beta_in[m_idx * (3u * H) + r * H + h]);
                    beta_sh[tid * 3u + r] = 1.0f / (1.0f + exp(-bv));
                }
            } else {
                g_sh[tid] = 1.0f;
                beta_sh[tid * 3u + 0u] = 0.0f;
                beta_sh[tid * 3u + 1u] = 0.0f;
                beta_sh[tid * 3u + 2u] = 0.0f;
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        // Build division-free decay products: d_init[t] = prod_{0..t} g_i, d_pair[a][b] = prod_{a+1..b} g_i
        if (tid == 0u) {
            float acc = 1.0f;
            for (uint t = 0u; t < 8u; ++t) {
                acc *= g_sh[t];
                d_init[t] = acc;
            }
        } else if (tid >= 32u && tid < 40u) {
            uint a = tid - 32u;
            float acc = 1.0f;
            for (uint j = 0u; j < 8u; ++j) {
                if (j < a) {
                    d_pair[a][j] = 0.0f;
                } else if (j == a) {
                    d_pair[a][j] = 1.0f;
                } else {
                    acc *= g_sh[j];
                    d_pair[a][j] = acc;
                }
            }
        }

        // 2. Gram matrix M_sh[32, 24] = QK_sh[32, 128] @ K_sh[24, 128]^T
        //    AND state projections S_sg[8, 128] @ QK_sh[32, 128]^T in ONE pass over dc=0..15!
        simdgroup_matrix<float, 8, 8> gm0(0.0f), gm1(0.0f), gm2(0.0f);
        simdgroup_matrix<float, 8, 8> sk0(0.0f), sk1(0.0f), sk2(0.0f), sq0(0.0f);
        #pragma unroll
        for (uint dc = 0u; dc < 16u; ++dc) {
            simdgroup_matrix<float, 8, 8> bk0, bk1, bk2, bq0, aq;
            simdgroup_load(bk0, &QK_sh[0u][dc * 8u],          128, ulong2(0), true);
            simdgroup_load(bk1, &QK_sh[8u][dc * 8u],          128, ulong2(0), true);
            simdgroup_load(bk2, &QK_sh[16u][dc * 8u],         128, ulong2(0), true);
            simdgroup_load(bq0, &QK_sh[24u][dc * 8u],         128, ulong2(0), true);
            simdgroup_load(aq,  &QK_sh[sg_id * 8u][dc * 8u],  128, ulong2(0), false);
            simdgroup_multiply_accumulate(gm0, aq, bk0, gm0);
            simdgroup_multiply_accumulate(gm1, aq, bk1, gm1);
            simdgroup_multiply_accumulate(gm2, aq, bk2, gm2);
            simdgroup_multiply_accumulate(sk0, s_reg[dc], bk0, sk0);
            simdgroup_multiply_accumulate(sk1, s_reg[dc], bk1, sk1);
            simdgroup_multiply_accumulate(sk2, s_reg[dc], bk2, sk2);
            simdgroup_multiply_accumulate(sq0, s_reg[dc], bq0, sq0);
        }
        simdgroup_store(gm0, &M_sh[sg_id * 8u][0u],  24);
        simdgroup_store(gm1, &M_sh[sg_id * 8u][8u],  24);
        simdgroup_store(gm2, &M_sh[sg_id * 8u][16u], 24);
        simdgroup_store(sk0, &U_sh[sg_id][0u][0u],   24);
        simdgroup_store(sk1, &U_sh[sg_id][0u][8u],   24);
        simdgroup_store(sk2, &U_sh[sg_id][0u][16u],  24);
        simdgroup_store(sq0, &SQ_sh[sg_id][0u][0u],  8);
        threadgroup_barrier(mem_flags::mem_threadgroup);

        // 3. In-place exact lower-triangular solve (I + L) U = R + output y_out + decay scaling for state update
        if (lane < 8u) {
            uint dv_loc = lane;
            uint dv_abs = dv_sg_base + dv_loc;
            for (uint pp = 0u; pp < nc; ++pp) {
                uint tp = pp / 3u;
                uint rp = pp % 3u;
                ulong m_idx = (ulong)b * p.T + (t0 + tp);
                float v_val = float(mixed[m_idx * conv_dim + d_q + d_k + ((ulong)rp * H + h) * 64u + dv_abs]);
                float pred = d_init[tp] * U_sh[sg_id][dv_loc][pp];
                for (uint j = 0u; j < pp; ++j) {
                    uint tj = j / 3u;
                    pred = fma(d_pair[tj][tp] * M_sh[pp][j], U_sh[sg_id][dv_loc][j], pred);
                }
                U_sh[sg_id][dv_loc][pp] = (v_val - pred) * beta_sh[pp];
            }
            for (uint t = 0u; t < tc; ++t) {
                float yv = d_init[t] * SQ_sh[sg_id][dv_loc][t];
                uint p_end = (t + 1u) * 3u;
                for (uint j = 0u; j < p_end; ++j) {
                    uint tj = j / 3u;
                    yv = fma(d_pair[tj][t] * M_sh[24u + t][j], U_sh[sg_id][dv_loc][j], yv);
                }
                ulong m_idx = (ulong)b * p.T + (t0 + t);
                y_out[m_idx * (H * 64u) + (ulong)h * 64u + dv_abs] = bfloat(yv);
            }
            uint t_last = tc - 1u;
            for (uint pp = 0u; pp < 24u; ++pp) {
                U_sh[sg_id][dv_loc][pp] = (pp < nc) ? (d_pair[pp / 3u][t_last] * U_sh[sg_id][dv_loc][pp]) : 0.0f;
            }
        }
        simdgroup_barrier(mem_flags::mem_threadgroup);

        // 4. Hardware simdgroup_matrix state update: S_sg = g_chunk * S_sg + U_tilde[8, 24] @ K_sh[24, 128]
        float g_chunk = d_init[tc - 1u];
        simdgroup_matrix<float, 8, 8> u0, u1, u2;
        simdgroup_load(u0, &U_sh[sg_id][0u][0u],  24, ulong2(0), false);
        simdgroup_load(u1, &U_sh[sg_id][0u][8u],  24, ulong2(0), false);
        simdgroup_load(u2, &U_sh[sg_id][0u][16u], 24, ulong2(0), false);
        #pragma unroll
        for (uint dc = 0u; dc < 16u; ++dc) {
            s_reg[dc].thread_elements()[0] *= g_chunk;
            s_reg[dc].thread_elements()[1] *= g_chunk;
            simdgroup_matrix<float, 8, 8> k0, k1, k2;
            simdgroup_load(k0, &QK_sh[0u][dc * 8u],  128, ulong2(0), false);
            simdgroup_load(k1, &QK_sh[8u][dc * 8u],  128, ulong2(0), false);
            simdgroup_load(k2, &QK_sh[16u][dc * 8u], 128, ulong2(0), false);
            simdgroup_multiply_accumulate(s_reg[dc], u0, k0, s_reg[dc]);
            simdgroup_multiply_accumulate(s_reg[dc], u1, k1, s_reg[dc]);
            simdgroup_multiply_accumulate(s_reg[dc], u2, k2, s_reg[dc]);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    // Store final S_sg[8, 128] back to HBM ONCE!
    #pragma unroll
    for (uint dc = 0u; dc < 16u; ++dc) {
        simdgroup_store(s_reg[dc], st_base + dc * 8u, 128);
    }
}

// Magic Pass #8: Register-Resident-Q + BK=32 Sparse MQA-16 FlashAttention (`head_dim=256`, `M >= 16`)!
// - Keeps pre-scaled Q[8, 256] in 32 `simdgroup_matrix<half, 8, 8>` registers -> ZERO q_sh SRAM reads!
// - BK=32 keys/step halves iterations, barriers, and O rescalings vs BK=16!
// - 128-thread SIMD-parallel 8-lane/head online softmax via 3 `simd_shuffle_xor` instructions!
// - 20.2 KB total SRAM!
// Grid: Threadgroups((1, M, 1), tg=(32, 4, 1))
kernel void dsa_paged_attention_mqa16_bk32(
    device const bfloat* q_in        [[buffer(0)]],
    device const half*   k_pool      [[buffer(1)]],
    device const half*   v_pool      [[buffer(2)]],
    device const uint*   slot_ids    [[buffer(3)]],
    device const uint*   q_pos       [[buffer(4)]],
    device const uint*   page_table  [[buffer(5)]],
    device const uint*   topk_idx    [[buffer(6)]],
    device       bfloat* out         [[buffer(7)]],
    device const uint*   tree_b_flag [[buffer(8)]],
    constant DsaAttnParams& p        [[buffer(9)]],
    uint2 tg_id [[threadgroup_position_in_grid]],
    uint  sg_id [[simdgroup_index_in_threadgroup]],
    uint  lane  [[thread_index_in_simdgroup]])
{
    uint m = tg_id.y;
    if (m >= p.M) return;

    uint tid = sg_id * 32u + lane;
    uint slot = slot_ids[m];
    uint max_pos = q_pos[m];
    uint count = (p.use_topk != 0u) ? p.topk : (max_pos + 1u);
    device const uint* row_topk = topk_idx + (ulong)m * p.topk;
    device const uint* slot_pages = page_table + (ulong)slot * p.max_pages_per_slot;

    // 20.2 KB total SRAM: kv_sh[32][260] (reused for Q init -> K -> V) + p_sh[16][36] + st[16][32]
    threadgroup half  kv_sh[32][260]; // 16,640 B
    threadgroup half  p_sh[16][36];   //  1,152 B
    threadgroup float st[16][32];     //  2,048 B
    threadgroup float sh_m[16];
    threadgroup float sh_l[16];
    threadgroup float sh_alpha[16];
    threadgroup uint  pos_valid[32];

    // Stage Q[16, 256] * (scale / ln(2)) into kv_sh[0..15] ONCE, then lift into q_reg[32] registers!
    float qscale = p.scale * 1.4426950408889634f;
    {
        uint qr = tid >> 3u;       // 0..15
        uint qc = (tid & 7u) * 4u; // 0, 4, ..., 28
        device const bfloat* q_row = q_in + ((ulong)m * 16ul + qr) * 256ul + qc;
        #pragma unroll
        for (uint s = 0u; s < 8u; ++s) {
            uint col = s * 32u + qc;
            half4 qv = half4(float4(*reinterpret_cast<device const bfloat4*>(q_row + s * 32u)) * qscale);
            *reinterpret_cast<threadgroup half4*>(&kv_sh[qr][col]) = qv;
        }
    }
    if (tid < 16u) {
        sh_m[tid] = -INFINITY;
        sh_l[tid] = 0.0f;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    uint sg_h = sg_id >> 1u; // 0: heads 0..7, 1: heads 8..15
    uint sg_k = sg_id & 1u;  // 0: keys 0..15, 1: keys 16..31
    simdgroup_matrix<half, 8, 8> q_reg[32];
    #pragma unroll
    for (uint dk = 0u; dk < 32u; ++dk) {
        simdgroup_load(q_reg[dk], &kv_sh[sg_h * 8u][dk * 8u], 260, ulong2(0), false);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    simdgroup_matrix<float, 8, 8> acc_o[2][8];
    #pragma unroll
    for (uint hr = 0u; hr < 2u; ++hr)
        #pragma unroll
        for (uint dc = 0u; dc < 8u; ++dc)
            acc_o[hr][dc] = simdgroup_matrix<float, 8, 8>(0.0f);

    uint qid = lane >> 2u;
    uint fm  = (qid & 4u) | ((lane >> 1u) & 3u);         // row 0..7
    uint fn  = ((qid & 2u) << 1u) | ((lane & 1u) << 1u); // col {0,2,4,6}

    // 32 rows x 4 threads/row = 128 threads -> each thread loads 2 half4 (8 elems) x 8 passes = 64 elems!
    uint kr = tid >> 2u;       // 0..31
    uint kc = (tid & 3u) * 8u; // 0, 8, 16, 24

    for (uint step = 0u; step < count; step += 32u) {
        // 1. Load 32 K vectors into kv_sh[32][260] (compute page-table kv_base ONCE!)
        uint s_idx = step + kr;
        uint pos = (s_idx < count) ? ((p.use_topk != 0u) ? row_topk[s_idx] : s_idx) : 0xFFFFFFFFu;
        bool ok = (pos != 0xFFFFFFFFu && pos <= max_pos);
        if ((tid & 3u) == 0u) pos_valid[kr] = ok ? 1u : 0u;
        ulong kv_base = 0ul;
        if (ok) {
            uint lp = pos / p.page_tokens;
            uint po = pos % p.page_tokens;
            uint phys = slot_pages[lp];
            kv_base = (((ulong)phys * p.num_dsa_layers + p.dsa_layer_idx) * p.page_tokens + po) * 256ul + kc;
        }
        #pragma unroll
        for (uint ps = 0u; ps < 8u; ++ps) {
            uint col = ps * 32u + kc;
            *reinterpret_cast<threadgroup half4*>(&kv_sh[kr][col]) = ok
                ? *reinterpret_cast<device const half4*>(k_pool + kv_base + ps * 32u)
                : half4(0.0h);
            *reinterpret_cast<threadgroup half4*>(&kv_sh[kr][col + 4u]) = ok
                ? *reinterpret_cast<device const half4*>(k_pool + kv_base + ps * 32u + 4u)
                : half4(0.0h);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        // 2. QK^T[16, 32] with register-resident q_reg[32] (ZERO q_sh SRAM reads, 2x K reuse per q_reg!)
        simdgroup_matrix<float, 8, 8> qk0(0.0f), qk1(0.0f);
        uint k_base = sg_k * 16u;
        #pragma unroll
        for (uint dk = 0u; dk < 32u; ++dk) {
            simdgroup_matrix<half, 8, 8> bm0, bm1;
            simdgroup_load(bm0, &kv_sh[k_base][dk * 8u],      260, ulong2(0), true);
            simdgroup_load(bm1, &kv_sh[k_base + 8u][dk * 8u], 260, ulong2(0), true);
            simdgroup_multiply_accumulate(qk0, q_reg[dk], bm0, qk0);
            simdgroup_multiply_accumulate(qk1, q_reg[dk], bm1, qk1);
        }
        simdgroup_store(qk0, &st[sg_h * 8u][k_base],      32);
        simdgroup_store(qk1, &st[sg_h * 8u][k_base + 8u], 32);
        threadgroup_barrier(mem_flags::mem_threadgroup);

        // 3. 128-thread SIMD-parallel 8-lane/head online softmax + OVERLAPPED 32-V load into kv_sh!
        {
            uint sh = tid >> 3u;       // 0..15 (head)
            uint k4 = (tid & 7u) * 4u; // 0, 4, ..., 28
            float s0 = (pos_valid[k4 + 0u] != 0u) ? st[sh][k4 + 0u] : -INFINITY;
            float s1 = (pos_valid[k4 + 1u] != 0u) ? st[sh][k4 + 1u] : -INFINITY;
            float s2 = (pos_valid[k4 + 2u] != 0u) ? st[sh][k4 + 2u] : -INFINITY;
            float s3 = (pos_valid[k4 + 3u] != 0u) ? st[sh][k4 + 3u] : -INFINITY;
            float vmax = max(max(s0, s1), max(s2, s3));
            vmax = max(vmax, simd_shuffle_xor(vmax, 1u));
            vmax = max(vmax, simd_shuffle_xor(vmax, 2u));
            vmax = max(vmax, simd_shuffle_xor(vmax, 4u));
            float m_old = sh_m[sh];
            float m_new = max(m_old, vmax);
            float alpha = (m_old == -INFINITY || m_new == -INFINITY) ? 0.0f : exp2(m_old - m_new);
            float w0 = (pos_valid[k4 + 0u] != 0u && m_new != -INFINITY) ? exp2(s0 - m_new) : 0.0f;
            float w1 = (pos_valid[k4 + 1u] != 0u && m_new != -INFINITY) ? exp2(s1 - m_new) : 0.0f;
            float w2 = (pos_valid[k4 + 2u] != 0u && m_new != -INFINITY) ? exp2(s2 - m_new) : 0.0f;
            float w3 = (pos_valid[k4 + 3u] != 0u && m_new != -INFINITY) ? exp2(s3 - m_new) : 0.0f;
            *reinterpret_cast<threadgroup half4*>(&p_sh[sh][k4]) = half4(half(w0), half(w1), half(w2), half(w3));
            float l_add = (w0 + w1) + (w2 + w3);
            l_add += simd_shuffle_xor(l_add, 1u);
            l_add += simd_shuffle_xor(l_add, 2u);
            l_add += simd_shuffle_xor(l_add, 4u);
            if ((tid & 7u) == 0u) {
                sh_m[sh] = m_new;
                sh_l[sh] = sh_l[sh] * alpha + l_add;
                sh_alpha[sh] = alpha;
            }
        }
        #pragma unroll
        for (uint ps = 0u; ps < 8u; ++ps) {
            uint col = ps * 32u + kc;
            *reinterpret_cast<threadgroup half4*>(&kv_sh[kr][col]) = ok
                ? *reinterpret_cast<device const half4*>(v_pool + kv_base + ps * 32u)
                : half4(0.0h);
            *reinterpret_cast<threadgroup half4*>(&kv_sh[kr][col + 4u]) = ok
                ? *reinterpret_cast<device const half4*>(v_pool + kv_base + ps * 32u + 4u)
                : half4(0.0h);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        // 4. Rescale O ONCE per 32 keys + O += P[16, 32] @ V[32, 256]
        float a0 = sh_alpha[fm];
        float a1 = sh_alpha[8u + fm];
        simdgroup_matrix<half, 8, 8> p00, p01, p02, p03, p10, p11, p12, p13;
        simdgroup_load(p00, &p_sh[0][0],  36, ulong2(0), false);
        simdgroup_load(p01, &p_sh[0][8],  36, ulong2(0), false);
        simdgroup_load(p02, &p_sh[0][16], 36, ulong2(0), false);
        simdgroup_load(p03, &p_sh[0][24], 36, ulong2(0), false);
        simdgroup_load(p10, &p_sh[8][0],  36, ulong2(0), false);
        simdgroup_load(p11, &p_sh[8][8],  36, ulong2(0), false);
        simdgroup_load(p12, &p_sh[8][16], 36, ulong2(0), false);
        simdgroup_load(p13, &p_sh[8][24], 36, ulong2(0), false);
        uint d_sg = sg_id * 64u;
        #pragma unroll
        for (uint dc = 0u; dc < 8u; ++dc) {
            simdgroup_matrix<half, 8, 8> v0, v1, v2, v3;
            simdgroup_load(v0, &kv_sh[0][d_sg + dc * 8u],  260, ulong2(0), false);
            simdgroup_load(v1, &kv_sh[8][d_sg + dc * 8u],  260, ulong2(0), false);
            simdgroup_load(v2, &kv_sh[16][d_sg + dc * 8u], 260, ulong2(0), false);
            simdgroup_load(v3, &kv_sh[24][d_sg + dc * 8u], 260, ulong2(0), false);
            acc_o[0][dc].thread_elements()[0] *= a0;
            acc_o[0][dc].thread_elements()[1] *= a0;
            simdgroup_multiply_accumulate(acc_o[0][dc], p00, v0, acc_o[0][dc]);
            simdgroup_multiply_accumulate(acc_o[0][dc], p01, v1, acc_o[0][dc]);
            simdgroup_multiply_accumulate(acc_o[0][dc], p02, v2, acc_o[0][dc]);
            simdgroup_multiply_accumulate(acc_o[0][dc], p03, v3, acc_o[0][dc]);
            acc_o[1][dc].thread_elements()[0] *= a1;
            acc_o[1][dc].thread_elements()[1] *= a1;
            simdgroup_multiply_accumulate(acc_o[1][dc], p10, v0, acc_o[1][dc]);
            simdgroup_multiply_accumulate(acc_o[1][dc], p11, v1, acc_o[1][dc]);
            simdgroup_multiply_accumulate(acc_o[1][dc], p12, v2, acc_o[1][dc]);
            simdgroup_multiply_accumulate(acc_o[1][dc], p13, v3, acc_o[1][dc]);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    // 5. Direct register epilogue: normalize by 1/l and store BF16
    float inv_l0 = (sh_l[fm] > 0.0f) ? (1.0f / sh_l[fm]) : 0.0f;
    float inv_l1 = (sh_l[8u + fm] > 0.0f) ? (1.0f / sh_l[8u + fm]) : 0.0f;
    device bfloat* o0_row = out + ((ulong)m * 16ul + fm) * 256ul;
    device bfloat* o1_row = out + ((ulong)m * 16ul + 8ul + fm) * 256ul;
    uint d_sg = sg_id * 64u;
    #pragma unroll
    for (uint dc = 0u; dc < 8u; ++dc) {
        uint c = d_sg + dc * 8u + fn;
        o0_row[c]      = bfloat(acc_o[0][dc].thread_elements()[0] * inv_l0);
        o0_row[c + 1u] = bfloat(acc_o[0][dc].thread_elements()[1] * inv_l0);
        o1_row[c]      = bfloat(acc_o[1][dc].thread_elements()[0] * inv_l1);
        o1_row[c + 1u] = bfloat(acc_o[1][dc].thread_elements()[1] * inv_l1);
    }
}

// 32-token Super-Bucket for high-throughput prefill MoE (392 bytes/bucket)
struct ExpertBucket32 {
    uint  expert_id;
    uint  count;        // 1..=32
    uint  rows[32];
    uint  k_slots[32];
    float weights[32];
};

// Unlimited-M 256-thread parallel 32-token super-bucketing (contiguous per-expert ordering!)
// Grid: Threadgroups((1, 1, 1), tg=(256, 1, 1))
kernel void moe_coalesce_experts_prefill32(
    device const uint*           topk_ids      [[buffer(0)]],
    device const float*          topk_w        [[buffer(1)]],
    device       ExpertBucket32* buckets       [[buffer(2)]],
    device       IndirectArgs*   indirect_args [[buffer(3)]],
    constant CoalesceParams& p                 [[buffer(4)]],
    uint tid   [[thread_index_in_threadgroup]],
    uint sg_id [[simdgroup_index_in_threadgroup]],
    uint lane  [[thread_index_in_simdgroup]])
{
    threadgroup atomic_uint counts[1024];
    threadgroup atomic_uint write_pos[1024];
    threadgroup uint        base_bucket[1024];
    threadgroup uint        sg_totals[8];
    threadgroup uint        total_buckets_tg;

    uint total_hits = p.M * p.top_k;

    for (uint e = tid; e < 1024u; e += 256u) {
        atomic_store_explicit(&counts[e], 0u, memory_order_relaxed);
        atomic_store_explicit(&write_pos[e], 0u, memory_order_relaxed);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    for (uint idx = tid; idx < total_hits; idx += 256u) {
        uint eid = topk_ids[idx];
        if (eid < 1024u) {
            atomic_fetch_add_explicit(&counts[eid], 1u, memory_order_relaxed);
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    uint e0 = tid * 4u;
    uint c0 = atomic_load_explicit(&counts[e0 + 0u], memory_order_relaxed);
    uint c1 = atomic_load_explicit(&counts[e0 + 1u], memory_order_relaxed);
    uint c2 = atomic_load_explicit(&counts[e0 + 2u], memory_order_relaxed);
    uint c3 = atomic_load_explicit(&counts[e0 + 3u], memory_order_relaxed);
    uint b0 = (c0 + 31u) >> 5u;
    uint b1 = (c1 + 31u) >> 5u;
    uint b2 = (c2 + 31u) >> 5u;
    uint b3 = (c3 + 31u) >> 5u;
    uint s = b0 + b1 + b2 + b3;

    uint sg_excl = simd_prefix_exclusive_sum(s);
    if (lane == 31u) sg_totals[sg_id] = sg_excl + s;
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (sg_id == 0u) {
        uint v = (lane < 8u) ? sg_totals[lane] : 0u;
        uint ex = simd_prefix_exclusive_sum(v);
        if (lane < 8u) sg_totals[lane] = ex;
        if (lane == 7u) total_buckets_tg = ex + v;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    uint off0 = sg_totals[sg_id] + sg_excl;
    uint off1 = off0 + b0;
    uint off2 = off1 + b1;
    uint off3 = off2 + b2;
    base_bucket[e0 + 0u] = off0;
    base_bucket[e0 + 1u] = off1;
    base_bucket[e0 + 2u] = off2;
    base_bucket[e0 + 3u] = off3;

    for (uint bi = 0u; bi < b0; ++bi) {
        uint bidx = off0 + bi;
        if (bidx < p.max_buckets) { buckets[bidx].expert_id = e0 + 0u; buckets[bidx].count = min(32u, c0 - bi * 32u); }
    }
    for (uint bi = 0u; bi < b1; ++bi) {
        uint bidx = off1 + bi;
        if (bidx < p.max_buckets) { buckets[bidx].expert_id = e0 + 1u; buckets[bidx].count = min(32u, c1 - bi * 32u); }
    }
    for (uint bi = 0u; bi < b2; ++bi) {
        uint bidx = off2 + bi;
        if (bidx < p.max_buckets) { buckets[bidx].expert_id = e0 + 2u; buckets[bidx].count = min(32u, c2 - bi * 32u); }
    }
    for (uint bi = 0u; bi < b3; ++bi) {
        uint bidx = off3 + bi;
        if (bidx < p.max_buckets) { buckets[bidx].expert_id = e0 + 3u; buckets[bidx].count = min(32u, c3 - bi * 32u); }
    }
    threadgroup_barrier(mem_flags::mem_device | mem_flags::mem_threadgroup);

    for (uint idx = tid; idx < total_hits; idx += 256u) {
        uint eid = topk_ids[idx];
        if (eid < 1024u) {
            uint pos = atomic_fetch_add_explicit(&write_pos[eid], 1u, memory_order_relaxed);
            uint bidx = base_bucket[eid] + (pos >> 5u);
            if (bidx < p.max_buckets) {
                uint c = pos & 31u;
                buckets[bidx].rows[c] = idx / p.top_k;
                buckets[bidx].k_slots[c] = idx % p.top_k;
                buckets[bidx].weights[c] = topk_w[idx];
            }
        }
    }

    if (tid == 0u) {
        uint nb = min(total_buckets_tg, p.max_buckets);
        indirect_args[0].x = p.w1_out_groups;
        indirect_args[0].y = nb;
        indirect_args[0].z = 1u;
        indirect_args[1].x = p.w2_out_groups;
        indirect_args[1].y = nb;
        indirect_args[1].z = 1u;
    }
}

// 32-Token Super-Bucket 64-Row/TG MXFP4 Prefill w1 + clamped_sq_relu(16.0) (`tg=(32, 4, 1)`):
// - Loads each MXFP4 weight ONCE for up to 32 tokens (4 M-tiles x 2 N-tiles/SG)!
// - 4.25 KB SRAM `x_sh[32][68]`, ZERO split-K, 4x fewer TGs than 16-row coalesced!
kernel void moe_mxfp4_w1_act_prefill64_b32(
    device const bfloat*         latent_in [[buffer(0)]],
    device const uint*           w1_u32    [[buffer(1)]],
    device const uchar*          w1_scales [[buffer(2)]],
    device const ExpertBucket32* buckets   [[buffer(3)]],
    device       half*           out_hid   [[buffer(4)]],
    constant MoeMxFp4Params& p             [[buffer(5)]],
    uint2 tg_id [[threadgroup_position_in_grid]],
    uint  sg_id [[simdgroup_index_in_threadgroup]],
    uint  lane  [[thread_index_in_simdgroup]])
{
    device const ExpertBucket32& bk = buckets[tg_id.y];
    uint count = bk.count;
    if (count == 0u) return;

    threadgroup half x_sh[32][68]; // 4.25 KB SRAM (2 MXFP4 blocks = 64 K-elems x 32 tokens)

    uint tid = sg_id * 32u + lane;
    uint load_r = tid >> 3u;       // 0..15
    uint load_c = (tid & 7u) * 4u; // 0, 4, ..., 28
    bool load_ok0 = load_r < count;
    bool load_ok1 = (load_r + 16u) < count;
    device const bfloat* x_base0 = load_ok0 ? (latent_in + (ulong)bk.rows[load_r] * p.in_dim + load_c) : latent_in;
    device const bfloat* x_base1 = load_ok1 ? (latent_in + (ulong)bk.rows[load_r + 16u] * p.in_dim + load_c) : latent_in;

    uint qid = lane >> 2u;
    uint fm  = (qid & 4u) | ((lane >> 1u) & 3u);
    uint fn  = ((qid & 2u) << 1u) | ((lane & 1u) << 1u);
    uint kx  = fm * 4u;

    uint sg_nbase = tg_id.x * 64u + sg_id * 16u;
    uint num_blocks = p.in_dim >> 5u;
    uint words_per_row = p.in_dim >> 3u;
    uint n_idx0 = min(sg_nbase + fm, p.out_dim - 1u);
    uint n_idx1 = min(sg_nbase + 8u + fm, p.out_dim - 1u);
    ulong w_row0 = ((ulong)bk.expert_id * p.out_dim + n_idx0) * words_per_row;
    ulong w_row1 = ((ulong)bk.expert_id * p.out_dim + n_idx1) * words_per_row;
    ulong s_row0 = ((ulong)bk.expert_id * p.out_dim + n_idx0) * num_blocks;
    ulong s_row1 = ((ulong)bk.expert_id * p.out_dim + n_idx1) * num_blocks;
    uint n0_out = sg_nbase + fm;
    uint n1_out = sg_nbase + 8u + fm;

    if (count > 16u) {
        float2 o00 = float2(0.0f), o01 = float2(0.0f);
        float2 o10 = float2(0.0f), o11 = float2(0.0f);
        float2 o20 = float2(0.0f), o21 = float2(0.0f);
        float2 o30 = float2(0.0f), o31 = float2(0.0f);

        for (uint blk_pair = 0u; blk_pair < num_blocks; blk_pair += 2u) {
            bool has_b1 = (blk_pair + 1u) < num_blocks;
            *reinterpret_cast<threadgroup half4*>(&x_sh[load_r][load_c]) = load_ok0
                ? half4(float4(*reinterpret_cast<device const bfloat4*>(x_base0 + blk_pair * 32u))) : half4(0.0h);
            *reinterpret_cast<threadgroup half4*>(&x_sh[load_r + 16u][load_c]) = load_ok1
                ? half4(float4(*reinterpret_cast<device const bfloat4*>(x_base1 + blk_pair * 32u))) : half4(0.0h);
            if (has_b1) {
                *reinterpret_cast<threadgroup half4*>(&x_sh[load_r][32u + load_c]) = load_ok0
                    ? half4(float4(*reinterpret_cast<device const bfloat4*>(x_base0 + (blk_pair + 1u) * 32u))) : half4(0.0h);
                *reinterpret_cast<threadgroup half4*>(&x_sh[load_r + 16u][32u + load_c]) = load_ok1
                    ? half4(float4(*reinterpret_cast<device const bfloat4*>(x_base1 + (blk_pair + 1u) * 32u))) : half4(0.0h);
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);

            #pragma unroll
            for (uint sub = 0u; sub < 2u; ++sub) {
                uint blk = blk_pair + sub;
                if (blk >= num_blocks) break;
                uint xoff = sub * 32u + kx;
                half4 va0 = *reinterpret_cast<threadgroup const half4*>(&x_sh[fn][xoff]);
                half4 vb0 = *reinterpret_cast<threadgroup const half4*>(&x_sh[fn + 1u][xoff]);
                half4 va1 = *reinterpret_cast<threadgroup const half4*>(&x_sh[8u + fn][xoff]);
                half4 vb1 = *reinterpret_cast<threadgroup const half4*>(&x_sh[9u + fn][xoff]);
                half4 va2 = *reinterpret_cast<threadgroup const half4*>(&x_sh[16u + fn][xoff]);
                half4 vb2 = *reinterpret_cast<threadgroup const half4*>(&x_sh[17u + fn][xoff]);
                half4 va3 = *reinterpret_cast<threadgroup const half4*>(&x_sh[24u + fn][xoff]);
                half4 vb3 = *reinterpret_cast<threadgroup const half4*>(&x_sh[25u + fn][xoff]);

                uint w_off = blk * 4u + (fn >> 1u);
                uint w0 = w1_u32[w_row0 + w_off];
                uint w1 = w1_u32[w_row1 + w_off];

                simdgroup_matrix<float, 8, 8> a00(0.0f), a01(0.0f), a10(0.0f), a11(0.0f);
                simdgroup_matrix<float, 8, 8> a20(0.0f), a21(0.0f), a30(0.0f), a31(0.0f);
                #pragma unroll
                for (uint j = 0u; j < 4u; ++j) {
                    simdgroup_matrix<half, 8, 8> bm0, bm1, bm2, bm3;
                    bm0.thread_elements()[0] = va0[j]; bm0.thread_elements()[1] = vb0[j];
                    bm1.thread_elements()[0] = va1[j]; bm1.thread_elements()[1] = vb1[j];
                    bm2.thread_elements()[0] = va2[j]; bm2.thread_elements()[1] = vb2[j];
                    bm3.thread_elements()[0] = va3[j]; bm3.thread_elements()[1] = vb3[j];
                    {
                        uint s = w0 >> (4u * j);
                        half2 h2 = as_type<half2>(((s & 0x00080008u) << 12u) | ((s & 0x00070007u) << 9u)) * half2(16384.0h);
                        simdgroup_matrix<half, 8, 8> am;
                        am.thread_elements()[0] = h2.x; am.thread_elements()[1] = h2.y;
                        simdgroup_multiply_accumulate(a00, am, bm0, a00);
                        simdgroup_multiply_accumulate(a10, am, bm1, a10);
                        simdgroup_multiply_accumulate(a20, am, bm2, a20);
                        simdgroup_multiply_accumulate(a30, am, bm3, a30);
                    }
                    {
                        uint s = w1 >> (4u * j);
                        half2 h2 = as_type<half2>(((s & 0x00080008u) << 12u) | ((s & 0x00070007u) << 9u)) * half2(16384.0h);
                        simdgroup_matrix<half, 8, 8> am;
                        am.thread_elements()[0] = h2.x; am.thread_elements()[1] = h2.y;
                        simdgroup_multiply_accumulate(a01, am, bm0, a01);
                        simdgroup_multiply_accumulate(a11, am, bm1, a11);
                        simdgroup_multiply_accumulate(a21, am, bm2, a21);
                        simdgroup_multiply_accumulate(a31, am, bm3, a31);
                    }
                }
                float sc0 = ue8m0_to_f32(w1_scales[s_row0 + blk]);
                float sc1 = ue8m0_to_f32(w1_scales[s_row1 + blk]);
                o00 = fma(float2(sc0), float2(a00.thread_elements()[0], a00.thread_elements()[1]), o00);
                o10 = fma(float2(sc0), float2(a10.thread_elements()[0], a10.thread_elements()[1]), o10);
                o20 = fma(float2(sc0), float2(a20.thread_elements()[0], a20.thread_elements()[1]), o20);
                o30 = fma(float2(sc0), float2(a30.thread_elements()[0], a30.thread_elements()[1]), o30);
                o01 = fma(float2(sc1), float2(a01.thread_elements()[0], a01.thread_elements()[1]), o01);
                o11 = fma(float2(sc1), float2(a11.thread_elements()[0], a11.thread_elements()[1]), o11);
                o21 = fma(float2(sc1), float2(a21.thread_elements()[0], a21.thread_elements()[1]), o21);
                o31 = fma(float2(sc1), float2(a31.thread_elements()[0], a31.thread_elements()[1]), o31);
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }

        bool r2_c0 = (16u + fn) < count, r2_c1 = (17u + fn) < count;
        bool r3_c0 = (24u + fn) < count, r3_c1 = (25u + fn) < count;
        if (n0_out < p.out_dim) {
            out_hid[((ulong)bk.rows[fn] * p.top_k + bk.k_slots[fn]) * p.out_dim + n0_out] = half(clamped_sq_relu(o00.x, p.clamp_lim));
            out_hid[((ulong)bk.rows[fn + 1u] * p.top_k + bk.k_slots[fn + 1u]) * p.out_dim + n0_out] = half(clamped_sq_relu(o00.y, p.clamp_lim));
            out_hid[((ulong)bk.rows[8u + fn] * p.top_k + bk.k_slots[8u + fn]) * p.out_dim + n0_out] = half(clamped_sq_relu(o10.x, p.clamp_lim));
            out_hid[((ulong)bk.rows[9u + fn] * p.top_k + bk.k_slots[9u + fn]) * p.out_dim + n0_out] = half(clamped_sq_relu(o10.y, p.clamp_lim));
            if (r2_c0) out_hid[((ulong)bk.rows[16u + fn] * p.top_k + bk.k_slots[16u + fn]) * p.out_dim + n0_out] = half(clamped_sq_relu(o20.x, p.clamp_lim));
            if (r2_c1) out_hid[((ulong)bk.rows[17u + fn] * p.top_k + bk.k_slots[17u + fn]) * p.out_dim + n0_out] = half(clamped_sq_relu(o20.y, p.clamp_lim));
            if (r3_c0) out_hid[((ulong)bk.rows[24u + fn] * p.top_k + bk.k_slots[24u + fn]) * p.out_dim + n0_out] = half(clamped_sq_relu(o30.x, p.clamp_lim));
            if (r3_c1) out_hid[((ulong)bk.rows[25u + fn] * p.top_k + bk.k_slots[25u + fn]) * p.out_dim + n0_out] = half(clamped_sq_relu(o30.y, p.clamp_lim));
        }
        if (n1_out < p.out_dim) {
            out_hid[((ulong)bk.rows[fn] * p.top_k + bk.k_slots[fn]) * p.out_dim + n1_out] = half(clamped_sq_relu(o01.x, p.clamp_lim));
            out_hid[((ulong)bk.rows[fn + 1u] * p.top_k + bk.k_slots[fn + 1u]) * p.out_dim + n1_out] = half(clamped_sq_relu(o01.y, p.clamp_lim));
            out_hid[((ulong)bk.rows[8u + fn] * p.top_k + bk.k_slots[8u + fn]) * p.out_dim + n1_out] = half(clamped_sq_relu(o11.x, p.clamp_lim));
            out_hid[((ulong)bk.rows[9u + fn] * p.top_k + bk.k_slots[9u + fn]) * p.out_dim + n1_out] = half(clamped_sq_relu(o11.y, p.clamp_lim));
            if (r2_c0) out_hid[((ulong)bk.rows[16u + fn] * p.top_k + bk.k_slots[16u + fn]) * p.out_dim + n1_out] = half(clamped_sq_relu(o21.x, p.clamp_lim));
            if (r2_c1) out_hid[((ulong)bk.rows[17u + fn] * p.top_k + bk.k_slots[17u + fn]) * p.out_dim + n1_out] = half(clamped_sq_relu(o21.y, p.clamp_lim));
            if (r3_c0) out_hid[((ulong)bk.rows[24u + fn] * p.top_k + bk.k_slots[24u + fn]) * p.out_dim + n1_out] = half(clamped_sq_relu(o31.x, p.clamp_lim));
            if (r3_c1) out_hid[((ulong)bk.rows[25u + fn] * p.top_k + bk.k_slots[25u + fn]) * p.out_dim + n1_out] = half(clamped_sq_relu(o31.y, p.clamp_lim));
        }
        return;
    }

    if (count > 8u) {
        float2 o00 = float2(0.0f), o01 = float2(0.0f);
        float2 o10 = float2(0.0f), o11 = float2(0.0f);
        for (uint blk_pair = 0u; blk_pair < num_blocks; blk_pair += 2u) {
            bool has_b1 = (blk_pair + 1u) < num_blocks;
            *reinterpret_cast<threadgroup half4*>(&x_sh[load_r][load_c]) = load_ok0
                ? half4(float4(*reinterpret_cast<device const bfloat4*>(x_base0 + blk_pair * 32u))) : half4(0.0h);
            if (has_b1) {
                *reinterpret_cast<threadgroup half4*>(&x_sh[load_r][32u + load_c]) = load_ok0
                    ? half4(float4(*reinterpret_cast<device const bfloat4*>(x_base0 + (blk_pair + 1u) * 32u))) : half4(0.0h);
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
            #pragma unroll
            for (uint sub = 0u; sub < 2u; ++sub) {
                uint blk = blk_pair + sub;
                if (blk >= num_blocks) break;
                uint xoff = sub * 32u + kx;
                half4 va0 = *reinterpret_cast<threadgroup const half4*>(&x_sh[fn][xoff]);
                half4 vb0 = *reinterpret_cast<threadgroup const half4*>(&x_sh[fn + 1u][xoff]);
                half4 va1 = *reinterpret_cast<threadgroup const half4*>(&x_sh[8u + fn][xoff]);
                half4 vb1 = *reinterpret_cast<threadgroup const half4*>(&x_sh[9u + fn][xoff]);
                uint w_off = blk * 4u + (fn >> 1u);
                uint w0 = w1_u32[w_row0 + w_off];
                uint w1 = w1_u32[w_row1 + w_off];
                simdgroup_matrix<float, 8, 8> a00(0.0f), a01(0.0f), a10(0.0f), a11(0.0f);
                #pragma unroll
                for (uint j = 0u; j < 4u; ++j) {
                    simdgroup_matrix<half, 8, 8> bm0, bm1;
                    bm0.thread_elements()[0] = va0[j]; bm0.thread_elements()[1] = vb0[j];
                    bm1.thread_elements()[0] = va1[j]; bm1.thread_elements()[1] = vb1[j];
                    {
                        uint s = w0 >> (4u * j);
                        half2 h2 = as_type<half2>(((s & 0x00080008u) << 12u) | ((s & 0x00070007u) << 9u)) * half2(16384.0h);
                        simdgroup_matrix<half, 8, 8> am;
                        am.thread_elements()[0] = h2.x; am.thread_elements()[1] = h2.y;
                        simdgroup_multiply_accumulate(a00, am, bm0, a00);
                        simdgroup_multiply_accumulate(a10, am, bm1, a10);
                    }
                    {
                        uint s = w1 >> (4u * j);
                        half2 h2 = as_type<half2>(((s & 0x00080008u) << 12u) | ((s & 0x00070007u) << 9u)) * half2(16384.0h);
                        simdgroup_matrix<half, 8, 8> am;
                        am.thread_elements()[0] = h2.x; am.thread_elements()[1] = h2.y;
                        simdgroup_multiply_accumulate(a01, am, bm0, a01);
                        simdgroup_multiply_accumulate(a11, am, bm1, a11);
                    }
                }
                float sc0 = ue8m0_to_f32(w1_scales[s_row0 + blk]);
                float sc1 = ue8m0_to_f32(w1_scales[s_row1 + blk]);
                o00 = fma(float2(sc0), float2(a00.thread_elements()[0], a00.thread_elements()[1]), o00);
                o10 = fma(float2(sc0), float2(a10.thread_elements()[0], a10.thread_elements()[1]), o10);
                o01 = fma(float2(sc1), float2(a01.thread_elements()[0], a01.thread_elements()[1]), o01);
                o11 = fma(float2(sc1), float2(a11.thread_elements()[0], a11.thread_elements()[1]), o11);
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
        bool r1_c0 = (8u + fn) < count, r1_c1 = (9u + fn) < count;
        if (n0_out < p.out_dim) {
            out_hid[((ulong)bk.rows[fn] * p.top_k + bk.k_slots[fn]) * p.out_dim + n0_out] = half(clamped_sq_relu(o00.x, p.clamp_lim));
            out_hid[((ulong)bk.rows[fn + 1u] * p.top_k + bk.k_slots[fn + 1u]) * p.out_dim + n0_out] = half(clamped_sq_relu(o00.y, p.clamp_lim));
            if (r1_c0) out_hid[((ulong)bk.rows[8u + fn] * p.top_k + bk.k_slots[8u + fn]) * p.out_dim + n0_out] = half(clamped_sq_relu(o10.x, p.clamp_lim));
            if (r1_c1) out_hid[((ulong)bk.rows[9u + fn] * p.top_k + bk.k_slots[9u + fn]) * p.out_dim + n0_out] = half(clamped_sq_relu(o10.y, p.clamp_lim));
        }
        if (n1_out < p.out_dim) {
            out_hid[((ulong)bk.rows[fn] * p.top_k + bk.k_slots[fn]) * p.out_dim + n1_out] = half(clamped_sq_relu(o01.x, p.clamp_lim));
            out_hid[((ulong)bk.rows[fn + 1u] * p.top_k + bk.k_slots[fn + 1u]) * p.out_dim + n1_out] = half(clamped_sq_relu(o01.y, p.clamp_lim));
            if (r1_c0) out_hid[((ulong)bk.rows[8u + fn] * p.top_k + bk.k_slots[8u + fn]) * p.out_dim + n1_out] = half(clamped_sq_relu(o11.x, p.clamp_lim));
            if (r1_c1) out_hid[((ulong)bk.rows[9u + fn] * p.top_k + bk.k_slots[9u + fn]) * p.out_dim + n1_out] = half(clamped_sq_relu(o11.y, p.clamp_lim));
        }
        return;
    }

    float2 out0 = float2(0.0f), out1 = float2(0.0f);
    for (uint blk_pair = 0u; blk_pair < num_blocks; blk_pair += 2u) {
        bool has_b1 = (blk_pair + 1u) < num_blocks;
        if (load_r < 8u) {
            *reinterpret_cast<threadgroup half4*>(&x_sh[load_r][load_c]) = load_ok0
                ? half4(float4(*reinterpret_cast<device const bfloat4*>(x_base0 + blk_pair * 32u))) : half4(0.0h);
            if (has_b1) {
                *reinterpret_cast<threadgroup half4*>(&x_sh[load_r][32u + load_c]) = load_ok0
                    ? half4(float4(*reinterpret_cast<device const bfloat4*>(x_base0 + (blk_pair + 1u) * 32u))) : half4(0.0h);
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        #pragma unroll
        for (uint sub = 0u; sub < 2u; ++sub) {
            uint blk = blk_pair + sub;
            if (blk >= num_blocks) break;
            uint xoff = sub * 32u + kx;
            half4 va = *reinterpret_cast<threadgroup const half4*>(&x_sh[fn][xoff]);
            half4 vb = *reinterpret_cast<threadgroup const half4*>(&x_sh[fn + 1u][xoff]);
            uint w_off = blk * 4u + (fn >> 1u);
            uint w0 = w1_u32[w_row0 + w_off];
            uint w1 = w1_u32[w_row1 + w_off];
            simdgroup_matrix<float, 8, 8> acc0(0.0f), acc1(0.0f);
            #pragma unroll
            for (uint j = 0u; j < 4u; ++j) {
                simdgroup_matrix<half, 8, 8> bm;
                bm.thread_elements()[0] = va[j]; bm.thread_elements()[1] = vb[j];
                {
                    uint s = w0 >> (4u * j);
                    half2 h2 = as_type<half2>(((s & 0x00080008u) << 12u) | ((s & 0x00070007u) << 9u)) * half2(16384.0h);
                    simdgroup_matrix<half, 8, 8> am;
                    am.thread_elements()[0] = h2.x; am.thread_elements()[1] = h2.y;
                    simdgroup_multiply_accumulate(acc0, am, bm, acc0);
                }
                {
                    uint s = w1 >> (4u * j);
                    half2 h2 = as_type<half2>(((s & 0x00080008u) << 12u) | ((s & 0x00070007u) << 9u)) * half2(16384.0h);
                    simdgroup_matrix<half, 8, 8> am;
                    am.thread_elements()[0] = h2.x; am.thread_elements()[1] = h2.y;
                    simdgroup_multiply_accumulate(acc1, am, bm, acc1);
                }
            }
            float sc0 = ue8m0_to_f32(w1_scales[s_row0 + blk]);
            float sc1 = ue8m0_to_f32(w1_scales[s_row1 + blk]);
            out0 = fma(float2(sc0), float2(acc0.thread_elements()[0], acc0.thread_elements()[1]), out0);
            out1 = fma(float2(sc1), float2(acc1.thread_elements()[0], acc1.thread_elements()[1]), out1);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    bool c0_ok = fn < count, c1_ok = (fn + 1u) < count;
    if (n0_out < p.out_dim) {
        if (c0_ok) out_hid[((ulong)bk.rows[fn] * p.top_k + bk.k_slots[fn]) * p.out_dim + n0_out] = half(clamped_sq_relu(out0.x, p.clamp_lim));
        if (c1_ok) out_hid[((ulong)bk.rows[fn + 1u] * p.top_k + bk.k_slots[fn + 1u]) * p.out_dim + n0_out] = half(clamped_sq_relu(out0.y, p.clamp_lim));
    }
    if (n1_out < p.out_dim) {
        if (c0_ok) out_hid[((ulong)bk.rows[fn] * p.top_k + bk.k_slots[fn]) * p.out_dim + n1_out] = half(clamped_sq_relu(out1.x, p.clamp_lim));
        if (c1_ok) out_hid[((ulong)bk.rows[fn + 1u] * p.top_k + bk.k_slots[fn + 1u]) * p.out_dim + n1_out] = half(clamped_sq_relu(out1.y, p.clamp_lim));
    }
}

// 32-Token Super-Bucket 64-Row/TG MXFP4 Prefill w2 (`tg=(32, 4, 1)`):
// - Loads each MXFP4 w2 weight ONCE for up to 32 tokens, 4x less expert_hid HBM traffic!
kernel void moe_mxfp4_w2_prefill64_b32(
    device const half*           expert_hid [[buffer(0)]],
    device const uint*           w2_u32     [[buffer(1)]],
    device const uchar*          w2_scales  [[buffer(2)]],
    device const ExpertBucket32* buckets    [[buffer(3)]],
    device       float*          expert_out [[buffer(4)]],
    constant MoeMxFp4Params& p              [[buffer(5)]],
    uint2 tg_id [[threadgroup_position_in_grid]],
    uint  sg_id [[simdgroup_index_in_threadgroup]],
    uint  lane  [[thread_index_in_simdgroup]])
{
    device const ExpertBucket32& bk = buckets[tg_id.y];
    uint count = bk.count;
    if (count == 0u) return;

    threadgroup half x_sh[32][68];

    uint tid = sg_id * 32u + lane;
    uint load_r = tid >> 3u;
    uint load_c = (tid & 7u) * 4u;
    bool load_ok0 = load_r < count;
    bool load_ok1 = (load_r + 16u) < count;
    device const half* h_base0 = load_ok0 ? (expert_hid + ((ulong)bk.rows[load_r] * p.top_k + bk.k_slots[load_r]) * p.in_dim + load_c) : expert_hid;
    device const half* h_base1 = load_ok1 ? (expert_hid + ((ulong)bk.rows[load_r + 16u] * p.top_k + bk.k_slots[load_r + 16u]) * p.in_dim + load_c) : expert_hid;

    uint qid = lane >> 2u;
    uint fm  = (qid & 4u) | ((lane >> 1u) & 3u);
    uint fn  = ((qid & 2u) << 1u) | ((lane & 1u) << 1u);
    uint kx  = fm * 4u;

    uint sg_nbase = tg_id.x * 64u + sg_id * 16u;
    uint num_blocks = p.in_dim >> 5u;
    uint words_per_row = p.in_dim >> 3u;
    uint n_idx0 = min(sg_nbase + fm, p.out_dim - 1u);
    uint n_idx1 = min(sg_nbase + 8u + fm, p.out_dim - 1u);
    ulong w_row0 = ((ulong)bk.expert_id * p.out_dim + n_idx0) * words_per_row;
    ulong w_row1 = ((ulong)bk.expert_id * p.out_dim + n_idx1) * words_per_row;
    ulong s_row0 = ((ulong)bk.expert_id * p.out_dim + n_idx0) * num_blocks;
    ulong s_row1 = ((ulong)bk.expert_id * p.out_dim + n_idx1) * num_blocks;
    uint n0_out = sg_nbase + fm;
    uint n1_out = sg_nbase + 8u + fm;

    if (count > 16u) {
        float2 o00 = float2(0.0f), o01 = float2(0.0f);
        float2 o10 = float2(0.0f), o11 = float2(0.0f);
        float2 o20 = float2(0.0f), o21 = float2(0.0f);
        float2 o30 = float2(0.0f), o31 = float2(0.0f);

        for (uint blk_pair = 0u; blk_pair < num_blocks; blk_pair += 2u) {
            bool has_b1 = (blk_pair + 1u) < num_blocks;
            *reinterpret_cast<threadgroup half4*>(&x_sh[load_r][load_c]) = load_ok0
                ? (*reinterpret_cast<device const half4*>(h_base0 + blk_pair * 32u)) : half4(0.0h);
            *reinterpret_cast<threadgroup half4*>(&x_sh[load_r + 16u][load_c]) = load_ok1
                ? (*reinterpret_cast<device const half4*>(h_base1 + blk_pair * 32u)) : half4(0.0h);
            if (has_b1) {
                *reinterpret_cast<threadgroup half4*>(&x_sh[load_r][32u + load_c]) = load_ok0
                    ? (*reinterpret_cast<device const half4*>(h_base0 + (blk_pair + 1u) * 32u)) : half4(0.0h);
                *reinterpret_cast<threadgroup half4*>(&x_sh[load_r + 16u][32u + load_c]) = load_ok1
                    ? (*reinterpret_cast<device const half4*>(h_base1 + (blk_pair + 1u) * 32u)) : half4(0.0h);
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);

            #pragma unroll
            for (uint sub = 0u; sub < 2u; ++sub) {
                uint blk = blk_pair + sub;
                if (blk >= num_blocks) break;
                uint xoff = sub * 32u + kx;
                half4 va0 = *reinterpret_cast<threadgroup const half4*>(&x_sh[fn][xoff]);
                half4 vb0 = *reinterpret_cast<threadgroup const half4*>(&x_sh[fn + 1u][xoff]);
                half4 va1 = *reinterpret_cast<threadgroup const half4*>(&x_sh[8u + fn][xoff]);
                half4 vb1 = *reinterpret_cast<threadgroup const half4*>(&x_sh[9u + fn][xoff]);
                half4 va2 = *reinterpret_cast<threadgroup const half4*>(&x_sh[16u + fn][xoff]);
                half4 vb2 = *reinterpret_cast<threadgroup const half4*>(&x_sh[17u + fn][xoff]);
                half4 va3 = *reinterpret_cast<threadgroup const half4*>(&x_sh[24u + fn][xoff]);
                half4 vb3 = *reinterpret_cast<threadgroup const half4*>(&x_sh[25u + fn][xoff]);

                uint w_off = blk * 4u + (fn >> 1u);
                uint w0 = w2_u32[w_row0 + w_off];
                uint w1 = w2_u32[w_row1 + w_off];

                simdgroup_matrix<float, 8, 8> a00(0.0f), a01(0.0f), a10(0.0f), a11(0.0f);
                simdgroup_matrix<float, 8, 8> a20(0.0f), a21(0.0f), a30(0.0f), a31(0.0f);
                #pragma unroll
                for (uint j = 0u; j < 4u; ++j) {
                    simdgroup_matrix<half, 8, 8> bm0, bm1, bm2, bm3;
                    bm0.thread_elements()[0] = va0[j]; bm0.thread_elements()[1] = vb0[j];
                    bm1.thread_elements()[0] = va1[j]; bm1.thread_elements()[1] = vb1[j];
                    bm2.thread_elements()[0] = va2[j]; bm2.thread_elements()[1] = vb2[j];
                    bm3.thread_elements()[0] = va3[j]; bm3.thread_elements()[1] = vb3[j];
                    {
                        uint s = w0 >> (4u * j);
                        half2 h2 = as_type<half2>(((s & 0x00080008u) << 12u) | ((s & 0x00070007u) << 9u)) * half2(16384.0h);
                        simdgroup_matrix<half, 8, 8> am;
                        am.thread_elements()[0] = h2.x; am.thread_elements()[1] = h2.y;
                        simdgroup_multiply_accumulate(a00, am, bm0, a00);
                        simdgroup_multiply_accumulate(a10, am, bm1, a10);
                        simdgroup_multiply_accumulate(a20, am, bm2, a20);
                        simdgroup_multiply_accumulate(a30, am, bm3, a30);
                    }
                    {
                        uint s = w1 >> (4u * j);
                        half2 h2 = as_type<half2>(((s & 0x00080008u) << 12u) | ((s & 0x00070007u) << 9u)) * half2(16384.0h);
                        simdgroup_matrix<half, 8, 8> am;
                        am.thread_elements()[0] = h2.x; am.thread_elements()[1] = h2.y;
                        simdgroup_multiply_accumulate(a01, am, bm0, a01);
                        simdgroup_multiply_accumulate(a11, am, bm1, a11);
                        simdgroup_multiply_accumulate(a21, am, bm2, a21);
                        simdgroup_multiply_accumulate(a31, am, bm3, a31);
                    }
                }
                float sc0 = ue8m0_to_f32(w2_scales[s_row0 + blk]);
                float sc1 = ue8m0_to_f32(w2_scales[s_row1 + blk]);
                o00 = fma(float2(sc0), float2(a00.thread_elements()[0], a00.thread_elements()[1]), o00);
                o10 = fma(float2(sc0), float2(a10.thread_elements()[0], a10.thread_elements()[1]), o10);
                o20 = fma(float2(sc0), float2(a20.thread_elements()[0], a20.thread_elements()[1]), o20);
                o30 = fma(float2(sc0), float2(a30.thread_elements()[0], a30.thread_elements()[1]), o30);
                o01 = fma(float2(sc1), float2(a01.thread_elements()[0], a01.thread_elements()[1]), o01);
                o11 = fma(float2(sc1), float2(a11.thread_elements()[0], a11.thread_elements()[1]), o11);
                o21 = fma(float2(sc1), float2(a21.thread_elements()[0], a21.thread_elements()[1]), o21);
                o31 = fma(float2(sc1), float2(a31.thread_elements()[0], a31.thread_elements()[1]), o31);
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }

        uint c20 = min(16u + fn, count - 1u), c21 = min(17u + fn, count - 1u);
        uint c30 = min(24u + fn, count - 1u), c31 = min(25u + fn, count - 1u);
        bool r2_c0 = (16u + fn) < count, r2_c1 = (17u + fn) < count;
        bool r3_c0 = (24u + fn) < count, r3_c1 = (25u + fn) < count;
        float rw00 = bk.weights[fn], rw01 = bk.weights[fn + 1u];
        float rw10 = bk.weights[8u + fn], rw11 = bk.weights[9u + fn];
        float rw20 = bk.weights[c20], rw21 = bk.weights[c21];
        float rw30 = bk.weights[c30], rw31 = bk.weights[c31];
        if (n0_out < p.out_dim) {
            expert_out[((ulong)bk.rows[fn] * p.top_k + bk.k_slots[fn]) * p.out_dim + n0_out] = o00.x * rw00;
            expert_out[((ulong)bk.rows[fn + 1u] * p.top_k + bk.k_slots[fn + 1u]) * p.out_dim + n0_out] = o00.y * rw01;
            expert_out[((ulong)bk.rows[8u + fn] * p.top_k + bk.k_slots[8u + fn]) * p.out_dim + n0_out] = o10.x * rw10;
            expert_out[((ulong)bk.rows[9u + fn] * p.top_k + bk.k_slots[9u + fn]) * p.out_dim + n0_out] = o10.y * rw11;
            if (r2_c0) expert_out[((ulong)bk.rows[c20] * p.top_k + bk.k_slots[c20]) * p.out_dim + n0_out] = o20.x * rw20;
            if (r2_c1) expert_out[((ulong)bk.rows[c21] * p.top_k + bk.k_slots[c21]) * p.out_dim + n0_out] = o20.y * rw21;
            if (r3_c0) expert_out[((ulong)bk.rows[c30] * p.top_k + bk.k_slots[c30]) * p.out_dim + n0_out] = o30.x * rw30;
            if (r3_c1) expert_out[((ulong)bk.rows[c31] * p.top_k + bk.k_slots[c31]) * p.out_dim + n0_out] = o30.y * rw31;
        }
        if (n1_out < p.out_dim) {
            expert_out[((ulong)bk.rows[fn] * p.top_k + bk.k_slots[fn]) * p.out_dim + n1_out] = o01.x * rw00;
            expert_out[((ulong)bk.rows[fn + 1u] * p.top_k + bk.k_slots[fn + 1u]) * p.out_dim + n1_out] = o01.y * rw01;
            expert_out[((ulong)bk.rows[8u + fn] * p.top_k + bk.k_slots[8u + fn]) * p.out_dim + n1_out] = o11.x * rw10;
            expert_out[((ulong)bk.rows[9u + fn] * p.top_k + bk.k_slots[9u + fn]) * p.out_dim + n1_out] = o11.y * rw11;
            if (r2_c0) expert_out[((ulong)bk.rows[c20] * p.top_k + bk.k_slots[c20]) * p.out_dim + n1_out] = o21.x * rw20;
            if (r2_c1) expert_out[((ulong)bk.rows[c21] * p.top_k + bk.k_slots[c21]) * p.out_dim + n1_out] = o21.y * rw21;
            if (r3_c0) expert_out[((ulong)bk.rows[c30] * p.top_k + bk.k_slots[c30]) * p.out_dim + n1_out] = o31.x * rw30;
            if (r3_c1) expert_out[((ulong)bk.rows[c31] * p.top_k + bk.k_slots[c31]) * p.out_dim + n1_out] = o31.y * rw31;
        }
        return;
    }

    if (count > 8u) {
        float2 o00 = float2(0.0f), o01 = float2(0.0f);
        float2 o10 = float2(0.0f), o11 = float2(0.0f);
        for (uint blk_pair = 0u; blk_pair < num_blocks; blk_pair += 2u) {
            bool has_b1 = (blk_pair + 1u) < num_blocks;
            *reinterpret_cast<threadgroup half4*>(&x_sh[load_r][load_c]) = load_ok0
                ? (*reinterpret_cast<device const half4*>(h_base0 + blk_pair * 32u)) : half4(0.0h);
            if (has_b1) {
                *reinterpret_cast<threadgroup half4*>(&x_sh[load_r][32u + load_c]) = load_ok0
                    ? (*reinterpret_cast<device const half4*>(h_base0 + (blk_pair + 1u) * 32u)) : half4(0.0h);
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
            #pragma unroll
            for (uint sub = 0u; sub < 2u; ++sub) {
                uint blk = blk_pair + sub;
                if (blk >= num_blocks) break;
                uint xoff = sub * 32u + kx;
                half4 va0 = *reinterpret_cast<threadgroup const half4*>(&x_sh[fn][xoff]);
                half4 vb0 = *reinterpret_cast<threadgroup const half4*>(&x_sh[fn + 1u][xoff]);
                half4 va1 = *reinterpret_cast<threadgroup const half4*>(&x_sh[8u + fn][xoff]);
                half4 vb1 = *reinterpret_cast<threadgroup const half4*>(&x_sh[9u + fn][xoff]);
                uint w_off = blk * 4u + (fn >> 1u);
                uint w0 = w2_u32[w_row0 + w_off];
                uint w1 = w2_u32[w_row1 + w_off];
                simdgroup_matrix<float, 8, 8> a00(0.0f), a01(0.0f), a10(0.0f), a11(0.0f);
                #pragma unroll
                for (uint j = 0u; j < 4u; ++j) {
                    simdgroup_matrix<half, 8, 8> bm0, bm1;
                    bm0.thread_elements()[0] = va0[j]; bm0.thread_elements()[1] = vb0[j];
                    bm1.thread_elements()[0] = va1[j]; bm1.thread_elements()[1] = vb1[j];
                    {
                        uint s = w0 >> (4u * j);
                        half2 h2 = as_type<half2>(((s & 0x00080008u) << 12u) | ((s & 0x00070007u) << 9u)) * half2(16384.0h);
                        simdgroup_matrix<half, 8, 8> am;
                        am.thread_elements()[0] = h2.x; am.thread_elements()[1] = h2.y;
                        simdgroup_multiply_accumulate(a00, am, bm0, a00);
                        simdgroup_multiply_accumulate(a10, am, bm1, a10);
                    }
                    {
                        uint s = w1 >> (4u * j);
                        half2 h2 = as_type<half2>(((s & 0x00080008u) << 12u) | ((s & 0x00070007u) << 9u)) * half2(16384.0h);
                        simdgroup_matrix<half, 8, 8> am;
                        am.thread_elements()[0] = h2.x; am.thread_elements()[1] = h2.y;
                        simdgroup_multiply_accumulate(a01, am, bm0, a01);
                        simdgroup_multiply_accumulate(a11, am, bm1, a11);
                    }
                }
                float sc0 = ue8m0_to_f32(w2_scales[s_row0 + blk]);
                float sc1 = ue8m0_to_f32(w2_scales[s_row1 + blk]);
                o00 = fma(float2(sc0), float2(a00.thread_elements()[0], a00.thread_elements()[1]), o00);
                o10 = fma(float2(sc0), float2(a10.thread_elements()[0], a10.thread_elements()[1]), o10);
                o01 = fma(float2(sc1), float2(a01.thread_elements()[0], a01.thread_elements()[1]), o01);
                o11 = fma(float2(sc1), float2(a11.thread_elements()[0], a11.thread_elements()[1]), o11);
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
        uint c10 = min(8u + fn, count - 1u), c11 = min(9u + fn, count - 1u);
        bool r1_c0 = (8u + fn) < count, r1_c1 = (9u + fn) < count;
        float rw00 = bk.weights[fn], rw01 = bk.weights[fn + 1u];
        float rw10 = bk.weights[c10], rw11 = bk.weights[c11];
        if (n0_out < p.out_dim) {
            expert_out[((ulong)bk.rows[fn] * p.top_k + bk.k_slots[fn]) * p.out_dim + n0_out] = o00.x * rw00;
            expert_out[((ulong)bk.rows[fn + 1u] * p.top_k + bk.k_slots[fn + 1u]) * p.out_dim + n0_out] = o00.y * rw01;
            if (r1_c0) expert_out[((ulong)bk.rows[c10] * p.top_k + bk.k_slots[c10]) * p.out_dim + n0_out] = o10.x * rw10;
            if (r1_c1) expert_out[((ulong)bk.rows[c11] * p.top_k + bk.k_slots[c11]) * p.out_dim + n0_out] = o10.y * rw11;
        }
        if (n1_out < p.out_dim) {
            expert_out[((ulong)bk.rows[fn] * p.top_k + bk.k_slots[fn]) * p.out_dim + n1_out] = o01.x * rw00;
            expert_out[((ulong)bk.rows[fn + 1u] * p.top_k + bk.k_slots[fn + 1u]) * p.out_dim + n1_out] = o01.y * rw01;
            if (r1_c0) expert_out[((ulong)bk.rows[c10] * p.top_k + bk.k_slots[c10]) * p.out_dim + n1_out] = o11.x * rw10;
            if (r1_c1) expert_out[((ulong)bk.rows[c11] * p.top_k + bk.k_slots[c11]) * p.out_dim + n1_out] = o11.y * rw11;
        }
        return;
    }

    float2 out0 = float2(0.0f), out1 = float2(0.0f);
    for (uint blk_pair = 0u; blk_pair < num_blocks; blk_pair += 2u) {
        bool has_b1 = (blk_pair + 1u) < num_blocks;
        if (load_r < 8u) {
            *reinterpret_cast<threadgroup half4*>(&x_sh[load_r][load_c]) = load_ok0
                ? (*reinterpret_cast<device const half4*>(h_base0 + blk_pair * 32u)) : half4(0.0h);
            if (has_b1) {
                *reinterpret_cast<threadgroup half4*>(&x_sh[load_r][32u + load_c]) = load_ok0
                    ? (*reinterpret_cast<device const half4*>(h_base0 + (blk_pair + 1u) * 32u)) : half4(0.0h);
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        #pragma unroll
        for (uint sub = 0u; sub < 2u; ++sub) {
            uint blk = blk_pair + sub;
            if (blk >= num_blocks) break;
            uint xoff = sub * 32u + kx;
            half4 va = *reinterpret_cast<threadgroup const half4*>(&x_sh[fn][xoff]);
            half4 vb = *reinterpret_cast<threadgroup const half4*>(&x_sh[fn + 1u][xoff]);
            uint w_off = blk * 4u + (fn >> 1u);
            uint w0 = w2_u32[w_row0 + w_off];
            uint w1 = w2_u32[w_row1 + w_off];
            simdgroup_matrix<float, 8, 8> acc0(0.0f), acc1(0.0f);
            #pragma unroll
            for (uint j = 0u; j < 4u; ++j) {
                simdgroup_matrix<half, 8, 8> bm;
                bm.thread_elements()[0] = va[j]; bm.thread_elements()[1] = vb[j];
                {
                    uint s = w0 >> (4u * j);
                    half2 h2 = as_type<half2>(((s & 0x00080008u) << 12u) | ((s & 0x00070007u) << 9u)) * half2(16384.0h);
                    simdgroup_matrix<half, 8, 8> am;
                    am.thread_elements()[0] = h2.x; am.thread_elements()[1] = h2.y;
                    simdgroup_multiply_accumulate(acc0, am, bm, acc0);
                }
                {
                    uint s = w1 >> (4u * j);
                    half2 h2 = as_type<half2>(((s & 0x00080008u) << 12u) | ((s & 0x00070007u) << 9u)) * half2(16384.0h);
                    simdgroup_matrix<half, 8, 8> am;
                    am.thread_elements()[0] = h2.x; am.thread_elements()[1] = h2.y;
                    simdgroup_multiply_accumulate(acc1, am, bm, acc1);
                }
            }
            float sc0 = ue8m0_to_f32(w2_scales[s_row0 + blk]);
            float sc1 = ue8m0_to_f32(w2_scales[s_row1 + blk]);
            out0 = fma(float2(sc0), float2(acc0.thread_elements()[0], acc0.thread_elements()[1]), out0);
            out1 = fma(float2(sc1), float2(acc1.thread_elements()[0], acc1.thread_elements()[1]), out1);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    uint c0_idx = min(fn, count - 1u), c1_idx = min(fn + 1u, count - 1u);
    bool c0_ok = fn < count, c1_ok = (fn + 1u) < count;
    float rw0 = bk.weights[c0_idx], rw1 = bk.weights[c1_idx];
    if (n0_out < p.out_dim) {
        if (c0_ok) expert_out[((ulong)bk.rows[c0_idx] * p.top_k + bk.k_slots[c0_idx]) * p.out_dim + n0_out] = out0.x * rw0;
        if (c1_ok) expert_out[((ulong)bk.rows[c1_idx] * p.top_k + bk.k_slots[c1_idx]) * p.out_dim + n0_out] = out0.y * rw1;
    }
    if (n1_out < p.out_dim) {
        if (c0_ok) expert_out[((ulong)bk.rows[c0_idx] * p.top_k + bk.k_slots[c0_idx]) * p.out_dim + n1_out] = out1.x * rw0;
        if (c1_ok) expert_out[((ulong)bk.rows[c1_idx] * p.top_k + bk.k_slots[c1_idx]) * p.out_dim + n1_out] = out1.y * rw1;
    }
}
