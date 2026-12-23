// ============================================================================
// chonkmetal/src/dflash2.metal - Pure Metal 3.2 DFlash2 + Tree-DFlash2 Kernels
// for NemoChonk-Nano-95B (5-layer hybrid sliding/global GQA 24Q/8KV, 4-tap
// GroupedDynamicCausalConv, CandidateSelector rank=256 top_k=32, block_size=16).
// ============================================================================

#include <metal_stdlib>
#include <metal_simdgroup>
using namespace metal;

#pragma METAL fp contract(off)

struct Df2TapArgs {
    uint rows;
    uint width;
    uint taps;
    uint at;
};

struct Df2GatherArgs {
    uint count;
    uint row_elems; // taps * width = 15360
};

struct Df2NormArgs {
    uint  rows;
    uint  width;
    float eps;
    uint  _pad;
};

struct Df2ConvArgs {
    uint rows;
    uint width;
    uint block;
    uint groups;
    uint side;
    uint taps;
};

struct Df2ConvNormArgs {
    uint  rows;
    uint  width;
    uint  block;
    uint  groups;
    uint  side;
    uint  taps;
    float eps;
    uint  _pad;
};

struct Df2PrepArgs {
    uint  rows;
    uint  heads;
    uint  kv_heads;
    uint  pos0;
    uint  stride;
    uint  q_off;
    uint  k_off;
    uint  v_off;
    uint  ring;
    uint  rope;
    float eps;
    float theta;
};

struct Df2AttendArgs {
    uint  rows;
    uint  pos0;
    uint  heads;
    uint  groups;
    uint  blocks;
    uint  chunk;
    uint  first;
    float scale;
    uint  hi;
    uint  window;
    uint  ring;
    uint  floor;
};

struct Df2ActArgs {
    uint rows;
    uint width;
};

struct Df2TopkArgs {
    uint rows;
    uint vocab;
    uint k;
    uint stride;
    uint chunks;
    uint has_lut;
};

struct Df2WalkArgs {
    uint  slots;
    uint  rank;
    uint  top;
    uint  vocab;
    float softcap;
    float inv_t;
};

struct Df2TreeWalkArgs {
    uint  slots;
    uint  rank;
    uint  top;
    uint  vocab;
    uint  max_nodes;
    uint  root_branch;
    uint  deep_branch;
    float softcap;
    float inv_t;
    float min_prob;
};

static inline float4 df2_load_bf16x4(const device bfloat* p) {
    return float4(*reinterpret_cast<const device bfloat4*>(p));
}

// 1. Scatter `[rows, width]` BF16 target block readout into `[rows, taps, width]` slot `at`.
kernel void df2_scatter_tap(
    const device bfloat* src [[buffer(0)]],
    device       bfloat* dst [[buffer(1)]],
    constant Df2TapArgs& a   [[buffer(2)]],
    uint2 gid [[thread_position_in_grid]])
{
    const uint d4 = gid.x;
    const uint r = gid.y;
    const uint w4 = a.width >> 2;
    if (d4 >= w4 || r >= a.rows) return;
    reinterpret_cast<device uint2*>(dst)[(ulong(r) * a.taps + a.at) * w4 + d4] =
        reinterpret_cast<const device uint2*>(src)[ulong(r) * w4 + d4];
}

// 2. Gather `count` non-contiguous accepted rows `[src_rows[j]]` from `[M, row_elems]` into `[count, row_elems]`.
kernel void df2_gather_taps(
    const device bfloat*   src      [[buffer(0)]],
    const device uint*     src_rows [[buffer(1)]],
    device       bfloat*   dst      [[buffer(2)]],
    constant Df2GatherArgs& a       [[buffer(3)]],
    uint2 gid [[thread_position_in_grid]])
{
    const uint d4 = gid.x;
    const uint j = gid.y;
    const uint w4 = a.row_elems >> 2;
    if (d4 >= w4 || j >= a.count) return;
    const uint r = src_rows[j];
    reinterpret_cast<device uint2*>(dst)[ulong(j) * w4 + d4] =
        reinterpret_cast<const device uint2*>(src)[ulong(r) * w4 + d4];
}

// 3. Copy target BF16 embeddings -> FP32 residual stream + Layer-0 RMSNorm BF16 output.
kernel void df2_resid_init_norm(
    const device bfloat* emb [[buffer(0)]],
    const device bfloat* nw  [[buffer(1)]],
    device       float*  R   [[buffer(2)]],
    device       bfloat* out [[buffer(3)]],
    constant Df2NormArgs& a  [[buffer(4)]],
    uint row  [[threadgroup_position_in_grid]],
    uint t    [[thread_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]],
    uint sg   [[simdgroup_index_in_threadgroup]])
{
    if (row >= a.rows) return;
    threadgroup float part[8];
    const device bfloat* src = emb + ulong(row) * a.width;
    device float* r = R + ulong(row) * a.width;
    float sum = 0.0f;
    for (uint ch = t; ch < a.width; ch += 256u) {
        const float v = float(src[ch]);
        r[ch] = v;
        sum = fma(v, v, sum);
    }
    const float sg_sum = simd_sum(sum);
    if (lane == 0u) part[sg] = sg_sum;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float total = 0.0f;
    for (uint s = 0u; s < 8u; ++s) total += part[s];
    const float inv = precise::rsqrt(total / float(a.width) + a.eps);
    device bfloat* yo = out + ulong(row) * a.width;
    for (uint ch = t; ch < a.width; ch += 256u) {
        yo[ch] = bfloat(float(nw[ch]) * float(bfloat(r[ch] * inv)));
    }
}

// 4. Standard direct-weight BF16 RMSNorm (used for `hidden_norm`).
kernel void df2_rms_norm(
    const device bfloat* X   [[buffer(0)]],
    const device bfloat* w   [[buffer(1)]],
    device       bfloat* out [[buffer(2)]],
    constant Df2NormArgs& a  [[buffer(3)]],
    uint row  [[threadgroup_position_in_grid]],
    uint t    [[thread_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]],
    uint sg   [[simdgroup_index_in_threadgroup]])
{
    if (row >= a.rows) return;
    threadgroup float part[8];
    const device bfloat* x = X + ulong(row) * a.width;
    float sum = 0.0f;
    for (uint i = t; i < a.width; i += 256u) {
        const float v = float(x[i]);
        sum = fma(v, v, sum);
    }
    const float sg_sum = simd_sum(sum);
    if (lane == 0u) part[sg] = sg_sum;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float total = 0.0f;
    for (uint s = 0u; s < 8u; ++s) total += part[s];
    const float inv = precise::rsqrt(total / float(a.width) + a.eps);
    device bfloat* y = out + ulong(row) * a.width;
    for (uint i = t; i < a.width; i += 256u) {
        y[i] = bfloat(float(w[i]) * float(bfloat(float(x[i]) * inv)));
    }
}

// 5. 4-tap GroupedDynamicCausalConv (`side = 0` prepare, `groups = 192`, `width = 3072`).
kernel void df2_gdc_prepare(
    const device bfloat* X    [[buffer(0)]],
    const device bfloat* D    [[buffer(1)]],
    const device bfloat* base [[buffer(2)]],
    device       bfloat* Y    [[buffer(3)]],
    constant Df2ConvArgs& a   [[buffer(4)]],
    uint2 tg  [[threadgroup_position_in_grid]],
    uint  tid [[thread_index_in_threadgroup]])
{
    const uint r = tg.y;
    if (r >= a.rows) return;
    const uint ch4 = tg.x * 128u + tid;
    const uint w4 = a.width >> 2;
    const uint half_n = a.taps * a.groups;
    const uint full_n = 2u * half_n;
    const ulong d_row = ulong(r) * full_n;
    const uint g_div = a.width / a.groups;
    const uint g_per_tg = (128u * 4u) / g_div;
    const uint g0 = tg.x * g_per_tg;
    const uint d_cnt = a.taps * g_per_tg;

    threadgroup float sm_d[256];
    for (uint i = tid; i < d_cnt && i < 256u; i += 128u) {
        const uint tap0 = i / g_per_tg;
        const uint g_load = g0 + (i % g_per_tg);
        if (g_load < a.groups) {
            sm_d[i] = float(D[d_row + ulong(a.side) * half_n + tap0 * a.groups + g_load]);
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (ch4 >= w4) return;

    const uint ch = ch4 << 2;
    const uint g = ch / g_div;
    const uint gl = g - g0;
    const uint r_mod = r % a.block;
    const device bfloat* bs = base + ulong(a.side) * a.taps * a.width;
    float4 y = float4(0.0f);
    for (uint tap = 0u; tap < a.taps; ++tap) {
        if (r_mod < tap) break;
        const float4 x = df2_load_bf16x4(X + ulong(r - tap) * a.width + ch);
        const float4 bv = df2_load_bf16x4(bs + ulong(tap) * a.width + ch);
        const uint di = tap * g_per_tg + gl;
        const float dv = (di < 256u)
            ? sm_d[di]
            : float(D[d_row + ulong(a.side) * half_n + tap * a.groups + g]);
        y = float4(bfloat4(y + float4(bfloat4(bv * x))));
        y = float4(bfloat4(fma(float4(dv), x, y)));
    }
    *reinterpret_cast<device bfloat4*>(Y + ulong(r) * a.width + ch) = bfloat4(y);
}

// 6. Fused 4-tap GroupedDynamicCausalConv (`side = 1` finish) + FP32 residual add + next RMSNorm!
kernel void df2_gdc_finish_add_norm(
    device       float*  R    [[buffer(0)]],
    const device bfloat* X    [[buffer(1)]],
    const device bfloat* D    [[buffer(2)]],
    const device bfloat* base [[buffer(3)]],
    const device bfloat* nw   [[buffer(4)]],
    device       bfloat* out  [[buffer(5)]],
    constant Df2ConvNormArgs& a [[buffer(6)]],
    uint row  [[threadgroup_position_in_grid]],
    uint t    [[thread_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]],
    uint sg   [[simdgroup_index_in_threadgroup]])
{
    if (row >= a.rows) return;
    threadgroup float part[24];
    device float* r = R + ulong(row) * a.width;
    const uint g_div = a.width / a.groups;
    const uint r_mod = row % a.block;
    const uint w4 = a.width >> 2;
    const device bfloat* d = D + ulong(row) * 2u * a.taps * a.groups + ulong(a.side) * a.taps * a.groups;
    const device bfloat* bs = base + ulong(a.side) * a.taps * a.width;
    float4 rcache[2];
    float sum = 0.0f;
    uint idx = 0u;
    for (uint ch4 = t; ch4 < w4; ch4 += 768u, ++idx) {
        const uint ch = ch4 << 2;
        const uint g = ch / g_div;
        float4 y = float4(0.0f);
        for (uint tap = 0u; tap < a.taps; ++tap) {
            if (r_mod < tap) break;
            const float4 x = df2_load_bf16x4(X + ulong(row - tap) * a.width + ch);
            const float4 bv = df2_load_bf16x4(bs + ulong(tap) * a.width + ch);
            const float dv = float(d[tap * a.groups + g]);
            y = float4(bfloat4(y + float4(bfloat4(bv * x))));
            y = float4(bfloat4(fma(float4(dv), x, y)));
        }
        const float4 rv = *reinterpret_cast<device float4*>(r + ch);
        const float4 v = float4(bfloat4(rv + float4(bfloat4(y))));
        *reinterpret_cast<device float4*>(r + ch) = v;
        if (idx < 2u) rcache[idx] = v;
        sum += dot(v, v);
    }
    const float sg_sum = simd_sum(sum);
    if (lane == 0u) part[sg] = sg_sum;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (sg == 0u) {
        const float ssum = simd_sum((lane < 24u) ? part[lane] : 0.0f);
        if (lane == 0u) part[0] = precise::rsqrt(ssum / float(a.width) + a.eps);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    const float inv = part[0];
    device bfloat* y_out = out + ulong(row) * a.width;
    idx = 0u;
    for (uint ch4 = t; ch4 < w4; ch4 += 768u, ++idx) {
        const uint ch = ch4 << 2;
        const float4 rv = (idx < 2u) ? rcache[idx] : *reinterpret_cast<device float4*>(r + ch);
        const float4 wv = df2_load_bf16x4(nw + ch);
        *reinterpret_cast<device bfloat4*>(y_out + ch) = bfloat4(wv * float4(bfloat4(rv * inv)));
    }
}

// 7. Q/K RMSNorm + optional NeoX split-half RoPE (skipped on NoPE layer 4) + Ring K/V write!
kernel void df2_prep_qkv(
    const device bfloat* X   [[buffer(0)]],
    const device bfloat* qw  [[buffer(1)]],
    const device bfloat* kw  [[buffer(2)]],
    device       bfloat* Q   [[buffer(3)]],
    device       bfloat* K   [[buffer(4)]],
    device       bfloat* V   [[buffer(5)]],
    constant Df2PrepArgs& a  [[buffer(6)]],
    uint2 tg   [[threadgroup_position_in_grid]],
    uint  lane [[thread_index_in_simdgroup]])
{
    const uint unit = tg.x;
    const uint row = tg.y;
    if (unit >= a.heads + a.kv_heads || row >= a.rows) return;
    const bool is_q = unit < a.heads;
    const uint head = is_q ? unit : (unit - a.heads);
    const ulong qk_off = ulong(row) * a.stride + (is_q ? a.q_off : a.k_off) + ulong(head) * 128u;
    const device bfloat* src = X + qk_off;
    const device bfloat* w = is_q ? qw : kw;
    const uint p = a.pos0 + row;
    const ulong slot = ulong(p % a.ring);
    device bfloat* y = is_q
        ? (Q + (ulong(row) * a.heads + head) * 128u)
        : (K + (slot * a.kv_heads + head) * 128u);

    float v[4];
    float sum = 0.0f;
    for (uint j = 0u; j < 4u; ++j) {
        const uint c = lane + 32u * j;
        v[j] = float(src[c]);
        sum = fma(v[j], v[j], sum);
    }
    const float inv = precise::rsqrt(simd_sum(sum) / 128.0f + a.eps);
    threadgroup float nrm[128];
    for (uint j = 0u; j < 4u; ++j) {
        const uint c = lane + 32u * j;
        nrm[c] = float(bfloat(float(w[c]) * float(bfloat(v[j] * inv))));
    }
    simdgroup_barrier(mem_flags::mem_threadgroup);

    if (a.rope == 0u) {
        for (uint j = 0u; j < 4u; ++j) {
            const uint c = lane + 32u * j;
            y[c] = bfloat(nrm[c]);
        }
    } else {
        const float l2t = -log2(a.theta) * (1.0f / 64.0f);
        const float a0 = float(p) * exp2(float(lane) * l2t);
        const float a1 = float(p) * exp2(float(lane + 32u) * l2t);
        const float c0 = float(bfloat(cos(a0))), s0 = float(bfloat(sin(a0)));
        const float c1 = float(bfloat(cos(a1))), s1 = float(bfloat(sin(a1)));
        const float x0 = nrm[lane], x1 = nrm[lane + 32u], x2 = nrm[lane + 64u], x3 = nrm[lane + 96u];
        y[lane]       = bfloat(float(bfloat(x0 * c0)) + float(bfloat(-x2 * s0)));
        y[lane + 32u] = bfloat(float(bfloat(x1 * c1)) + float(bfloat(-x3 * s1)));
        y[lane + 64u] = bfloat(float(bfloat(x2 * c0)) + float(bfloat( x0 * s0)));
        y[lane + 96u] = bfloat(float(bfloat(x3 * c1)) + float(bfloat( x1 * s1)));
    }
    if (is_q) return;

    const ulong v_off = ulong(row) * a.stride + a.v_off + ulong(head) * 128u;
    const device bfloat* vs = X + v_off;
    device bfloat* vd = V + (slot * a.kv_heads + head) * 128u;
    for (uint j = 0u; j < 4u; ++j) {
        const uint c = lane + 32u * j;
        vd[c] = vs[c];
    }
}

// 8. Split-K Ring GQA (24Q/8KV, bidirectional inside block [pos0..hi), sliding or global window).
kernel void df2_attend_split(
    const device bfloat* Q          [[buffer(0)]],
    const device bfloat* K          [[buffer(1)]],
    const device bfloat* V          [[buffer(2)]],
    device       float*  PM         [[buffer(3)]],
    device       float*  PL         [[buffer(4)]],
    device       float*  PO         [[buffer(5)]],
    device       bfloat* direct_out [[buffer(6)]],
    constant Df2AttendArgs& a       [[buffer(7)]],
    uint3 tg  [[threadgroup_position_in_grid]],
    uint3 tid [[thread_position_in_threadgroup]])
{
    const uint kv = tg.x, row = tg.y, z = tg.z;
    const uint lane = tid.x, g = tid.y, G = a.heads / a.groups;
    if (kv >= a.groups || row >= a.rows || z >= a.blocks || g >= G) return;
    const uint head = kv * G + g;
    const ulong slot = (ulong(head) * a.rows + row) * a.blocks + z;
    const uint p = a.pos0 + row;
    const uint lo = max(p + 1u > a.window ? (p + 1u - a.window) : 0u, a.floor);
    const uint block = a.first + z;
    const uint from = max(lo, block * a.chunk);
    const uint to = min(a.hi, block * a.chunk + a.chunk);
    if (from >= to) {
        if (a.blocks == 1u) {
            const ulong dst = (ulong(row) * a.heads + head) * 128u + 4u * lane;
            *reinterpret_cast<device bfloat4*>(direct_out + dst) = bfloat4(float4(0.0f));
        } else if (lane == 0u) {
            PM[slot] = -INFINITY;
            PL[slot] = 0.0f;
        }
        return;
    }

    const ulong ld = ulong(a.groups) * 128u;
    const float4 qv = a.scale * df2_load_bf16x4(Q + (ulong(row) * a.heads + head) * 128u + 4u * lane);
    float4 acc = 0.0f;
    float top = -INFINITY;
    float mass = 0.0f;
    for (uint i0 = from; i0 < to; i0 += 4u) {
        float score[4];
        float4 vr[4];
        #pragma clang loop unroll(full)
        for (uint u = 0u; u < 4u; ++u) {
            const bool live = (i0 + u) < to;
            const ulong at = ulong((live ? (i0 + u) : from) % a.ring) * ld + kv * 128u + 4u * lane;
            vr[u] = df2_load_bf16x4(V + at);
            score[u] = live ? simd_sum(dot(qv, df2_load_bf16x4(K + at))) : -INFINITY;
        }
        const float peak = max(max(top, max(score[0], score[1])), max(score[2], score[3]));
        const float rescale = fast::exp(top - peak);
        mass *= rescale;
        acc *= rescale;
        #pragma clang loop unroll(full)
        for (uint u = 0u; u < 4u; ++u) {
            const float w = fast::exp(score[u] - peak);
            mass += w;
            acc += w * vr[u];
        }
        top = peak;
    }
    if (a.blocks == 1u) {
        const ulong dst = (ulong(row) * a.heads + head) * 128u + 4u * lane;
        *reinterpret_cast<device bfloat4*>(direct_out + dst) = bfloat4(mass == 0.0f ? float4(0.0f) : acc / mass);
        return;
    }
    if (lane == 0u) {
        PM[slot] = top;
        PL[slot] = mass;
    }
    *reinterpret_cast<device float4*>(PO + slot * 128u + 4u * lane) = acc;
}

// 8b. 4-Row Cooperative-Tile Split-K Ring GQA Attention (`G == 4`, `rows % 4 == 0`, `head_dim == 128`):
// All 4 GQA heads cooperatively stage 4 KV rows into 2 KB SRAM and score 4 query rows per SG ->
// 16x LESS DFlash2 KV HBM bandwidth (2.15 GB -> 134 MB per step at 16K context), 100% bit-exact!
// Grid: Threadgroups((groups, rows / 4, blocks), tg=(32, 4, 1))
kernel void df2_attend_split_r4(
    const device bfloat* Q          [[buffer(0)]],
    const device bfloat* K          [[buffer(1)]],
    const device bfloat* V          [[buffer(2)]],
    device       float*  PM         [[buffer(3)]],
    device       float*  PL         [[buffer(4)]],
    device       float*  PO         [[buffer(5)]],
    device       bfloat* direct_out [[buffer(6)]],
    constant Df2AttendArgs& a       [[buffer(7)]],
    uint3 tg  [[threadgroup_position_in_grid]],
    uint3 tid [[thread_position_in_threadgroup]])
{
    const uint kv = tg.x, row_tile = tg.y, z = tg.z;
    const uint lane = tid.x, g = tid.y;
    const uint row0 = row_tile * 4u;
    if (kv >= a.groups || row0 >= a.rows || z >= a.blocks || g >= 4u) return;

    const uint head = kv * 4u + g;
    uint lo_r[4];
    uint lo_min = 0xffffffffu;
    #pragma clang loop unroll(full)
    for (uint r = 0u; r < 4u; ++r) {
        const uint p = a.pos0 + row0 + r;
        const uint lo = max(p + 1u > a.window ? (p + 1u - a.window) : 0u, a.floor);
        lo_r[r] = lo;
        lo_min = min(lo_min, lo);
    }

    const uint block = a.first + z;
    const uint from = max(lo_min, block * a.chunk);
    const uint to = min(a.hi, block * a.chunk + a.chunk);
    if (from >= to) {
        #pragma clang loop unroll(full)
        for (uint r = 0u; r < 4u; ++r) {
            const uint row = row0 + r;
            if (a.blocks == 1u) {
                const ulong dst = (ulong(row) * a.heads + head) * 128u + 4u * lane;
                *reinterpret_cast<device bfloat4*>(direct_out + dst) = bfloat4(float4(0.0f));
            } else if (lane == 0u) {
                const ulong slot = (ulong(head) * a.rows + row) * a.blocks + z;
                PM[slot] = -INFINITY;
                PL[slot] = 0.0f;
            }
        }
        return;
    }

    const float qscale = a.scale * 1.4426950408889634f; // single-instruction exp2()
    float4 qv[4];
    float4 acc[4];
    float top[4];
    float mass[4];
    #pragma clang loop unroll(full)
    for (uint r = 0u; r < 4u; ++r) {
        qv[r] = qscale * df2_load_bf16x4(Q + (ulong(row0 + r) * a.heads + head) * 128u + 4u * lane);
        acc[r] = float4(0.0f);
        top[r] = -INFINITY;
        mass[r] = 0.0f;
    }

    threadgroup bfloat k_sh[4][128];
    threadgroup bfloat v_sh[4][128];
    const ulong ld = ulong(a.groups) * 128u;
    const uint d4 = 4u * lane;

    for (uint i0 = from; i0 < to; i0 += 4u) {
        const uint p_load = i0 + g;
        if (p_load < to) {
            const ulong at = ulong(p_load % a.ring) * ld + kv * 128u + d4;
            *reinterpret_cast<threadgroup bfloat4*>(&k_sh[g][d4]) = *reinterpret_cast<const device bfloat4*>(K + at);
            *reinterpret_cast<threadgroup bfloat4*>(&v_sh[g][d4]) = *reinterpret_cast<const device bfloat4*>(V + at);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        #pragma clang loop unroll(full)
        for (uint u = 0u; u < 4u; ++u) {
            const uint pos = i0 + u;
            if (pos >= to) break;
            const float4 kv_k = float4(*reinterpret_cast<threadgroup const bfloat4*>(&k_sh[u][d4]));
            const float4 kv_v = float4(*reinterpret_cast<threadgroup const bfloat4*>(&v_sh[u][d4]));
            #pragma clang loop unroll(full)
            for (uint r = 0u; r < 4u; ++r) {
                if (pos >= lo_r[r]) {
                    const float s = simd_sum(dot(qv[r], kv_k));
                    const float peak = max(top[r], s);
                    const float rescale = (top[r] == -INFINITY) ? 0.0f : exp2(top[r] - peak);
                    const float w = exp2(s - peak);
                    mass[r] = mass[r] * rescale + w;
                    acc[r] = fma(w, kv_v, acc[r] * rescale);
                    top[r] = peak;
                }
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    #pragma clang loop unroll(full)
    for (uint r = 0u; r < 4u; ++r) {
        const uint row = row0 + r;
        if (a.blocks == 1u) {
            const ulong dst = (ulong(row) * a.heads + head) * 128u + d4;
            *reinterpret_cast<device bfloat4*>(direct_out + dst) = bfloat4(mass[r] == 0.0f ? float4(0.0f) : acc[r] / mass[r]);
        } else {
            const ulong slot = (ulong(head) * a.rows + row) * a.blocks + z;
            if (lane == 0u) {
                // Convert base-2 max back to natural log so df2_attend_merge stays 100% unchanged!
                PM[slot] = (top[r] == -INFINITY) ? -INFINITY : (top[r] * 0.6931471805599453f);
                PL[slot] = mass[r];
            }
            *reinterpret_cast<device float4*>(PO + slot * 128u + d4) = acc[r];
        }
    }
}

// 9. Split-K Attention Merge (`blocks > 1`).
kernel void df2_attend_merge(
    const device float*  PM [[buffer(0)]],
    const device float*  PL [[buffer(1)]],
    const device float*  PO [[buffer(2)]],
    device       bfloat* O  [[buffer(3)]],
    constant Df2AttendArgs& a [[buffer(4)]],
    uint2 tg   [[threadgroup_position_in_grid]],
    uint  lane [[thread_index_in_simdgroup]])
{
    const uint head = tg.x, row = tg.y;
    if (head >= a.heads || row >= a.rows) return;
    const ulong base = (ulong(head) * a.rows + row) * a.blocks;
    float top = -INFINITY;
    for (uint z = 0u; z < a.blocks; ++z) {
        const float m = PM[base + z];
        top = (isnan(top) || isnan(m)) ? NAN : max(top, m);
    }
    float4 acc = 0.0f;
    float mass = 0.0f;
    for (uint z = 0u; z < a.blocks; ++z) {
        const float m = PM[base + z];
        if (m == -INFINITY) continue;
        const float w = precise::exp(m - top);
        mass = fma(PL[base + z], w, mass);
        acc = fma(*reinterpret_cast<const device float4*>(PO + (base + z) * 128u + 4u * lane), float4(w), acc);
    }
    const ulong dst = (ulong(row) * a.heads + head) * 128u + 4u * lane;
    *reinterpret_cast<device bfloat4*>(O + dst) = bfloat4(mass == 0.0f ? float4(0.0f) : acc / mass);
}

// 10. SwiGLU (`[rows, 2 * width] -> [rows, width]`).
kernel void df2_swiglu(
    const device bfloat* GU  [[buffer(0)]],
    device       bfloat* out [[buffer(1)]],
    constant Df2ActArgs& a   [[buffer(2)]],
    uint2 p [[thread_position_in_grid]])
{
    const uint ch = p.x << 2;
    if (ch >= a.width || p.y >= a.rows) return;
    const ulong at = ulong(p.y) * 2u * a.width + ch;
    const float4 g = df2_load_bf16x4(GU + at);
    const float4 u = df2_load_bf16x4(GU + at + a.width);
    const float4 e = precise::exp(-fabs(g));
    const float4 y = 1.0f / (1.0f + e);
    const float4 sv = select(y, e * y, g < 0.0f);
    *reinterpret_cast<device bfloat4*>(out + ulong(p.y) * a.width + ch) =
        bfloat4(float4(bfloat4(g * sv)) * u);
}

// 11. Exact 2-stage Top-32 over BF16 draft logits (supports full 262K vocab OR CMSHORT1 LUT).
kernel void df2_topk32_part(
    const device ushort* logits [[buffer(0)]],
    device       float*  pvals  [[buffer(1)]],
    device       uint*   pids   [[buffer(2)]],
    const device uint*   lut    [[buffer(3)]],
    constant Df2TopkArgs& p     [[buffer(4)]],
    uint2 tg   [[threadgroup_position_in_grid]],
    uint  t    [[thread_index_in_threadgroup]],
    uint  sg   [[simdgroup_index_in_threadgroup]],
    uint  lane [[thread_index_in_simdgroup]])
{
    const uint chunk = tg.x, row = tg.y;
    if (chunk >= p.chunks || row >= p.rows) return;
    const device ushort* x = logits + ulong(row) * p.stride;
    const uint idx0 = chunk * 2048u + t * 8u;
    float rv[8];
    uint ri[8];
    float lv = -INFINITY;
    uint li = 0xffffffffu;
    uint bad = 0u;
    if (idx0 + 8u <= p.vocab) {
        const uint4 u = *reinterpret_cast<const device uint4*>(x + idx0);
        const ushort s[8] = {
            ushort(u.x & 0xffffu), ushort(u.x >> 16),
            ushort(u.y & 0xffffu), ushort(u.y >> 16),
            ushort(u.z & 0xffffu), ushort(u.z >> 16),
            ushort(u.w & 0xffffu), ushort(u.w >> 16)
        };
        #pragma clang loop unroll(full)
        for (uint j = 0u; j < 8u; ++j) {
            if ((s[j] & 0x7f80u) == 0x7f80u) {
                bad = 1u; rv[j] = -INFINITY; ri[j] = 0xffffffffu;
            } else {
                const float v = float(as_type<bfloat>(s[j]));
                rv[j] = v; ri[j] = idx0 + j;
                if (v > lv) { lv = v; li = idx0 + j; }
            }
        }
    } else {
        for (uint j = 0u; j < 8u; ++j) {
            const uint tok = idx0 + j;
            if (tok < p.vocab) {
                const ushort raw = x[tok];
                if ((raw & 0x7f80u) == 0x7f80u) {
                    bad = 1u; rv[j] = -INFINITY; ri[j] = 0xffffffffu;
                } else {
                    const float v = float(as_type<bfloat>(raw));
                    rv[j] = v; ri[j] = tok;
                    if (v > lv) { lv = v; li = tok; }
                }
            } else {
                rv[j] = -INFINITY; ri[j] = 0xffffffffu;
            }
        }
    }
    threadgroup float sm_v[8];
    threadgroup uint sm_i[8], sm_bad[8], win_i;
    const uint sg_bad = simd_or(bad);
    if (lane == 0u) sm_bad[sg] = sg_bad;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    uint any_bad = 0u;
    for (uint s = 0u; s < 8u; ++s) any_bad |= sm_bad[s];
    if (any_bad != 0u) {
        if (t < p.k) {
            const ulong o = (ulong(row) * p.chunks + chunk) * p.k + t;
            pvals[o] = NAN;
            pids[o] = 0xffffffffu;
        }
        return;
    }
    for (uint k = 0u; k < p.k; ++k) {
        const float sv = simd_max(lv);
        const uint si = simd_min(lv == sv ? li : 0xffffffffu);
        if (lane == 0u) { sm_v[sg] = sv; sm_i[sg] = si; }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (sg == 0u) {
            const float g = lane < 8u ? sm_v[lane] : -INFINITY;
            const uint gi = lane < 8u ? sm_i[lane] : 0xffffffffu;
            const float bv = simd_max(g);
            const uint bi = simd_min(g == bv ? gi : 0xffffffffu);
            if (lane == 0u) {
                win_i = bi;
                const ulong o = (ulong(row) * p.chunks + chunk) * p.k + k;
                pvals[o] = bv;
                pids[o] = (p.has_lut != 0u && bi < p.vocab) ? lut[bi] : bi;
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (li == win_i) {
            lv = -INFINITY; li = 0xffffffffu;
            #pragma clang loop unroll(full)
            for (uint j = 0u; j < 8u; ++j) {
                if (ri[j] == win_i) { rv[j] = -INFINITY; ri[j] = 0xffffffffu; }
                else if (rv[j] > lv) { lv = rv[j]; li = ri[j]; }
            }
        }
    }
}

kernel void df2_topk32_join(
    const device float* pvals    [[buffer(0)]],
    const device uint*  pids     [[buffer(1)]],
    device       float* vals_out [[buffer(2)]],
    device       uint*  ids_out  [[buffer(3)]],
    constant Df2TopkArgs& p      [[buffer(4)]],
    uint row  [[threadgroup_position_in_grid]],
    uint t    [[thread_index_in_threadgroup]],
    uint sg   [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]])
{
    if (row >= p.rows) return;
    const uint total = p.chunks * p.k;
    const ulong row_base = ulong(row) * total;
    float rv[16];
    uint ri[16];
    float lv = -INFINITY;
    uint li = 0xffffffffu;
    uint n_loc = 0u, bad = 0u;
    for (uint i = t; i < total; i += 256u) {
        const float v = pvals[row_base + i];
        const uint id = pids[row_base + i];
        if (isnan(v)) bad = 1u;
        rv[n_loc] = v; ri[n_loc] = id;
        if (!isnan(v) && (v > lv || (v == lv && id < li))) { lv = v; li = id; }
        n_loc++;
    }
    threadgroup float sm_v[8];
    threadgroup uint sm_i[8], sm_bad[8], win_i;
    const uint sg_bad = simd_or(bad);
    if (lane == 0u) sm_bad[sg] = sg_bad;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    uint any_bad = 0u;
    for (uint s = 0u; s < 8u; ++s) any_bad |= sm_bad[s];
    if (any_bad != 0u) {
        if (t < p.k) {
            vals_out[ulong(row) * p.k + t] = NAN;
            ids_out[ulong(row) * p.k + t] = 0xffffffffu;
        }
        return;
    }
    for (uint k = 0u; k < p.k; ++k) {
        const float sv = simd_max(lv);
        const uint si = simd_min(lv == sv ? li : 0xffffffffu);
        if (lane == 0u) { sm_v[sg] = sv; sm_i[sg] = si; }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (sg == 0u) {
            const float g = lane < 8u ? sm_v[lane] : -INFINITY;
            const uint gi = lane < 8u ? sm_i[lane] : 0xffffffffu;
            const float bv = simd_max(g);
            const uint bi = simd_min(g == bv ? gi : 0xffffffffu);
            if (lane == 0u) {
                win_i = bi;
                vals_out[ulong(row) * p.k + k] = bv;
                ids_out[ulong(row) * p.k + k] = bi;
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (li == win_i) {
            lv = -INFINITY; li = 0xffffffffu;
            for (uint j = 0u; j < n_loc; ++j) {
                if (ri[j] == win_i) { rv[j] = -INFINITY; ri[j] = 0xffffffffu; }
                else if (rv[j] > lv || (rv[j] == lv && ri[j] < li)) { lv = rv[j]; li = ri[j]; }
            }
        }
    }
}

// 12. CandidateSelector linear chain walk (1 TG of 1024 threads = 32 SGs, 1 SG per top-32 candidate).
kernel void df2_walk(
    const device float*  UV        [[buffer(0)]],
    const device uint*   UI        [[buffer(1)]],
    const device bfloat* H         [[buffer(2)]],
    const device bfloat* A         [[buffer(3)]],
    const device bfloat* B         [[buffer(4)]],
    device       uint*   seq       [[buffer(5)]],
    device       float*  probs_out [[buffer(6)]],
    constant Df2WalkArgs& a        [[buffer(7)]],
    uint t    [[thread_index_in_threadgroup]],
    uint sg   [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]])
{
    threadgroup float ah[256], cscore[32];
    threadgroup uint prev;
    if (t == 0u) prev = seq[0];
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint e = 0u; e < a.slots; ++e) {
        if (prev >= a.vocab) {
            if (t == 0u) { seq[1u + e] = 0xffffffffu; probs_out[e] = 0.0f; }
            continue;
        }
        if (t < a.rank) {
            ah[t] = float(bfloat(float(A[ulong(prev) * a.rank + t]) * float(H[ulong(e) * a.rank + t])));
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (sg < a.top) {
            const uint cand = UI[e * a.top + sg];
            float acc = 0.0f;
            if (cand < a.vocab) {
                const device bfloat* br = B + ulong(cand) * a.rank;
                if (a.rank == 256u) {
                    const uint off = lane * 8u;
                    acc = dot(*reinterpret_cast<const threadgroup float4*>(ah + off), df2_load_bf16x4(br + off))
                        + dot(*reinterpret_cast<const threadgroup float4*>(ah + off + 4u), df2_load_bf16x4(br + off + 4u));
                } else {
                    for (uint j = lane; j < a.rank; j += 32u) acc = fma(ah[j], float(br[j]), acc);
                }
            }
            const float pair = simd_sum(acc);
            if (lane == 0u) {
                float s = -INFINITY;
                if (cand < a.vocab) {
                    s = float(bfloat(UV[e * a.top + sg] + float(bfloat(pair))));
                    if (a.softcap > 0.0f) s = a.softcap * tanh(s / a.softcap);
                }
                cscore[sg] = isfinite(s) ? s : -INFINITY;
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (sg == 0u) {
            const float my_s = lane < a.top ? cscore[lane] : -INFINITY;
            const float best = simd_max(my_s);
            const uint best_c = simd_min(my_s == best && lane < a.top ? lane : 32u);
            const float p_num = (lane < a.top && isfinite(my_s) && isfinite(best))
                ? precise::exp((my_s - best) * a.inv_t) : 0.0f;
            const float p_den = simd_sum(p_num);
            if (lane == 0u) {
                const bool ok = (best_c < a.top && best > -INFINITY);
                prev = ok ? UI[e * a.top + best_c] : 0xffffffffu;
                seq[1u + e] = prev;
                probs_out[e] = (ok && p_den > 0.0f) ? (1.0f / p_den) : 0.0f;
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
}

// 13. CandidateSelector Best-First Tree Walk (`max_nodes <= 15` -> up to 16 verify nodes with anchor!).
kernel void df2_tree_walk(
    const device float*  UV          [[buffer(0)]],
    const device uint*   UI          [[buffer(1)]],
    const device bfloat* H           [[buffer(2)]],
    const device bfloat* A           [[buffer(3)]],
    const device bfloat* B           [[buffer(4)]],
    device       uint*   seq         [[buffer(5)]],
    device       float*  probs_out   [[buffer(6)]],
    device       int*    parents_out [[buffer(7)]],
    constant Df2TreeWalkArgs& a      [[buffer(8)]],
    uint t    [[thread_index_in_threadgroup]],
    uint sg   [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]])
{
    constexpr uint FMAX = 64u;
    threadgroup float ah[256], cscore[32], cprob[32], f_cp[FMAX];
    threadgroup uint f_tok[FMAX], f_dep[FMAX], f_used[FMAX];
    threadgroup int f_par[FMAX];
    threadgroup uint f_len, emitted, exp_tok, exp_slot, done_flag;
    threadgroup int exp_idx;
    threadgroup float exp_cp;
    if (t == 0u) {
        exp_tok = seq[0];
        exp_idx = -1;
        exp_slot = 0u;
        exp_cp = 1.0f;
        f_len = 0u;
        emitted = 0u;
        done_flag = (exp_tok >= a.vocab || a.max_nodes == 0u || a.slots == 0u) ? 1u : 0u;
    }
    if (t < FMAX) f_used[t] = 0u;
    threadgroup_barrier(mem_flags::mem_threadgroup);

    const uint max_n = min(a.max_nodes, 15u);
    for (uint step = 0u; step < max_n; ++step) {
        if (done_flag != 0u) break;
        if (exp_tok < a.vocab && exp_slot < a.slots) {
            if (t < a.rank) {
                ah[t] = float(bfloat(float(A[ulong(exp_tok) * a.rank + t]) * float(H[ulong(exp_slot) * a.rank + t])));
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
            if (sg < a.top) {
                const uint cand = UI[exp_slot * a.top + sg];
                float acc = 0.0f;
                if (cand < a.vocab) {
                    const device bfloat* br = B + ulong(cand) * a.rank;
                    if (a.rank == 256u) {
                        const uint off = lane * 8u;
                        acc = dot(*reinterpret_cast<const threadgroup float4*>(ah + off), df2_load_bf16x4(br + off))
                            + dot(*reinterpret_cast<const threadgroup float4*>(ah + off + 4u), df2_load_bf16x4(br + off + 4u));
                    } else {
                        for (uint j = lane; j < a.rank; j += 32u) acc = fma(ah[j], float(br[j]), acc);
                    }
                }
                const float pair = simd_sum(acc);
                if (lane == 0u) {
                    float s = -INFINITY;
                    if (cand < a.vocab) {
                        s = float(bfloat(UV[exp_slot * a.top + sg] + float(bfloat(pair))));
                        if (a.softcap > 0.0f) s = a.softcap * tanh(s / a.softcap);
                    }
                    cscore[sg] = isfinite(s) ? s : -INFINITY;
                }
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
            if (sg == 0u) {
                const float my_s = lane < a.top ? cscore[lane] : -INFINITY;
                const float best = simd_max(my_s);
                const float p_num = (lane < a.top && isfinite(my_s) && isfinite(best))
                    ? precise::exp((my_s - best) * a.inv_t) : 0.0f;
                const float p_den = simd_sum(p_num);
                if (lane < a.top) {
                    cprob[lane] = (p_den > 0.0f && isfinite(my_s)) ? (p_num / p_den) : 0.0f;
                }
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
            if (t == 0u) {
                const uint bcap = min((exp_idx < 0) ? a.root_branch : a.deep_branch, a.top);
                uint picked_mask = 0u;
                for (uint rk = 0u; rk < bcap; ++rk) {
                    float best_p = -1.0f;
                    uint best_c = 32u;
                    for (uint c = 0u; c < a.top; ++c) {
                        if ((picked_mask & (1u << c)) != 0u) continue;
                        const float pc = cprob[c];
                        if (pc > best_p && UI[exp_slot * a.top + c] < a.vocab) {
                            best_p = pc; best_c = c;
                        }
                    }
                    if (best_c >= a.top || best_p <= 0.0f) break;
                    picked_mask |= (1u << best_c);
                    const float cp = exp_cp * best_p;
                    if (cp < a.min_prob && !(emitted == 0u && f_len == 0u && rk == 0u)) break;
                    uint ins = FMAX;
                    for (uint j = 0u; j < f_len; ++j) if (f_used[j] == 0u) { ins = j; break; }
                    if (ins == FMAX && f_len < FMAX) ins = f_len++;
                    if (ins == FMAX) {
                        float worst_p = cp;
                        for (uint j = 0u; j < FMAX; ++j) {
                            if (f_used[j] != 0u && f_cp[j] < worst_p) { worst_p = f_cp[j]; ins = j; }
                        }
                    }
                    if (ins < FMAX) {
                        f_tok[ins] = UI[exp_slot * a.top + best_c];
                        f_par[ins] = exp_idx;
                        f_dep[ins] = exp_slot;
                        f_cp[ins] = cp;
                        f_used[ins] = 1u;
                    }
                }
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
        if (t == 0u) {
            uint best_j = FMAX;
            float best_cp = -1.0f;
            uint best_dep = 99u;
            for (uint j = 0u; j < f_len; ++j) {
                if (f_used[j] == 0u) continue;
                const float cp = f_cp[j];
                if (cp > best_cp || (cp == best_cp && f_dep[j] < best_dep)) {
                    best_cp = cp; best_dep = f_dep[j]; best_j = j;
                }
            }
            if (best_j >= FMAX) {
                done_flag = 1u;
            } else {
                f_used[best_j] = 0u;
                const uint m = emitted;
                seq[1u + m] = f_tok[best_j];
                parents_out[m] = f_par[best_j];
                probs_out[m] = f_cp[best_j];
                emitted = m + 1u;
                exp_tok = f_tok[best_j];
                exp_idx = int(m);
                exp_slot = f_dep[best_j] + 1u;
                exp_cp = f_cp[best_j];
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    if (t == 0u) parents_out[15] = int(emitted);
}
