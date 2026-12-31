// Direct Apple Neural Engine (_ANEClient + IOSurface + MTLSharedEvent) bridge for
// Mistral 5 Nano (NemoChonk-Nano-95B-A7B) Q4_G64 Shortcut-MoE prefill overlap:
//   OP 0: GDP `wqkv_gate` [18432, 3072] (q 3072 + k 9216 + v 4608 + o_gate 1536)
//   OP 1: DSA `qkv_proj`  [4608,  3072] (q 4096 + k 256  + v 256)
//   OP 2: Dense `w1_half` [6144,  3072] (first half of Dense FFN w1 on early layers)
// All 9 procedures (`{gdp,dsa,dense}_{256,512,1024}`) live in ONE resident MIL 1.3 `_ANEModel`.
// Runtime ABI-guarded via dlopen + method type encoding verification; returns NULL safely if unsupported.
#import <Foundation/Foundation.h>
#import <IOSurface/IOSurface.h>
#import <Metal/Metal.h>
#import <objc/message.h>
#import <objc/runtime.h>
#import <os/lock.h>
#include <CommonCrypto/CommonDigest.h>
#include <dlfcn.h>
#include <stdatomic.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <unistd.h>
#include "chonk_ane_bridge.h"

@protocol ChonkAneModel
+ (id)modelAtURL:(NSURL *)url key:(NSString *)key;
- (NSDictionary *)modelAttributes;
@end
@protocol ChonkAneClient
+ (id)sharedConnection;
- (BOOL)compileModel:(id)model options:(NSDictionary *)options qos:(unsigned)qos error:(NSError **)error;
- (BOOL)compiledModelExistsFor:(id)model;
- (BOOL)loadModel:(id)model options:(NSDictionary *)options qos:(unsigned)qos error:(NSError **)error;
- (BOOL)unloadModel:(id)model options:(NSDictionary *)options qos:(unsigned)qos error:(NSError **)error;
- (BOOL)evaluateWithModel:(id)model options:(NSDictionary *)options request:(id)request qos:(unsigned)qos error:(NSError **)error;
@end
@protocol ChonkAneSurface
+ (id)objectWithIOSurface:(IOSurfaceRef)surface;
@end
@protocol ChonkAneRequest
+ (id)requestWithInputs:(NSArray *)inputs inputIndices:(NSArray *)inputIndices outputs:(NSArray *)outputs
          outputIndices:(NSArray *)outputIndices weightsBuffer:(id)weights perfStats:(id)stats
         procedureIndex:(NSNumber *)procedure sharedEvents:(id)events transactionHandle:(NSNumber *)transaction;
- (void)setCompletionHandler:(void (^)(BOOL success, NSError *error))handler;
@end
@protocol ChonkAneSharedEvents
+ (id)sharedEventsWithSignalEvents:(NSArray *)signals waitEvents:(NSArray *)waits;
@end
@protocol ChonkAneSignalEvent
+ (id)signalEventWithValue:(uint64_t)value symbolIndex:(unsigned)symbol eventType:(int64_t)type sharedEvent:(id)event;
@end
@protocol ChonkAneWaitEvent
+ (id)waitEventWithValue:(uint64_t)value sharedEvent:(id)event eventType:(uint64_t)type;
@end

#define CHONK_MAX_R    CHONK_ANE_MAX_ROWS
#define CHONK_FUNCS    3
#define CHONK_NAMES    4
#define CHONK_INFLIGHT 32

static const uint32_t kFnRows[CHONK_FUNCS] = {256, 512, 1024};
static const uint32_t kOpN[CHONK_ANE_NUM_OPS] = {18432, 4608, 12288};
static const uint32_t kOpK[CHONK_ANE_NUM_OPS] = {3072, 3072, 3072};
static const char *const kOpPrefix[CHONK_ANE_NUM_OPS] = {"gdp", "dsa", "dense"};

typedef struct {
    IOSurfaceRef ref;
    id<MTLBuffer> buf;
    uint32_t stride; // bytes per row
} ChonkSurf;

typedef struct {
    uint32_t out_stride;   // bytes for int8 surfaces, half-elems for fp16 surfaces
    uint32_t scale_stride; // half-elems per row in sw
    uint32_t n_dim;
    uint32_t k_dim;
    uint32_t valid;
    uint32_t fn_rows;
    uint32_t row_base;
} ChonkAneParams;

typedef struct {
    uint32_t out_stride; // half-elems per row in y_ane
    uint32_t valid;      // active token rows
    uint32_t n0;
    uint32_t n1;
    uint32_t n2;
    uint32_t n3;
    uint32_t total_n;
} ChonkUnpackSplitParams;

typedef struct {
    uint32_t num_parts;
    uint32_t out_rows[CHONK_ANE_MAX_PARTS];
    id<MTLBuffer> w_buf[CHONK_ANE_MAX_PARTS];
    id<MTLBuffer> s_buf[CHONK_ANE_MAX_PARTS];
    id<MTLBuffer> b_buf[CHONK_ANE_MAX_PARTS];
    NSUInteger w_off[CHONK_ANE_MAX_PARTS];
    NSUInteger s_off[CHONK_ANE_MAX_PARTS];
    NSUInteger b_off[CHONK_ANE_MAX_PARTS];
} ChonkOpLayer;

typedef struct {
    uint32_t n_dim;
    uint32_t k_dim;
    int n_layers;
    ChonkOpLayer *layers;
    id<MTLBuffer> row_scales; // [n_layers][n_dim] fp16
    ChonkSurf w[2], sw[2];
    ChonkSurf x, tx, y;
    id<MTLSharedEvent> event;
    uint64_t value;
    NSNumber *procedure[CHONK_FUNCS];
    NSArray *input_indices[CHONK_FUNCS];
    NSNumber *output_index[CHONK_FUNCS];
} ChonkAneOpState;

struct ChonkAneEngine {
    id<MTLDevice> dev;
    id<MTLComputePipelineState> pso_scales_q4, pso_stage_q4, pso_pack, pso_unpack_split;
    id client, model;
    NSArray *symbols;
    ChonkAneOpState ops[CHONK_ANE_NUM_OPS];
    dispatch_semaphore_t inflight;
    _Atomic int failed;
    os_unfair_lock error_lock;
    char error[256]; // first runtime failure, guarded by error_lock
};

// Marks the engine unusable and keeps the first reason. Always returns -1.
static int chonk_fail(ChonkAneEngine *s, NSString *why) {
    os_unfair_lock_lock(&s->error_lock);
    if (!s->error[0]) strlcpy(s->error, why.UTF8String ?: "unknown error", sizeof(s->error));
    os_unfair_lock_unlock(&s->error_lock);
    atomic_store(&s->failed, 1);
    return -1;
}

static const char *kChonkAneMsl =
"#include <metal_stdlib>\n"
"using namespace metal;\n"
"struct ChonkAneParams {\n"
"    uint out_stride; uint scale_stride; uint n_dim; uint k_dim; uint valid; uint fn_rows; uint row_base;\n"
"};\n"
"struct ChonkUnpackSplitParams {\n"
"    uint out_stride; uint valid; uint n0; uint n1; uint n2; uint n3; uint total_n;\n"
"};\n"
"static inline float bf(ushort v) { return as_type<float>(uint(v) << 16); }\n"
// 1. Per-row peak abs scale for Affine Q4_G64 weights [n_dim, k_dim] (8 nibbles/uint32, group=64)
"kernel void chonk_ane_scales_q4(\n"
"    device const uint *wq [[buffer(0)]], device const ushort *sc [[buffer(1)]],\n"
"    device const ushort *bi [[buffer(2)]], constant ChonkAneParams &p [[buffer(3)]],\n"
"    device half *sout [[buffer(4)]],\n"
"    uint row [[threadgroup_position_in_grid]], uint tid [[thread_position_in_threadgroup]]) {\n"
"    threadgroup float red[128];\n"
"    const uint words = p.k_dim >> 3u;\n"
"    const uint groups = p.k_dim >> 6u;\n"
"    device const uint *wr = wq + (size_t)row * words;\n"
"    const size_t sb = (size_t)row * groups;\n"
"    float peak = 0.0f;\n"
"    for (uint wi = tid; wi < words; wi += 128u) {\n"
"        uint g = wi >> 3u;\n"
"        float s = bf(sc[sb + g]), b = bf(bi[sb + g]);\n"
"        uint word = wr[wi];\n"
"        for (uint j = 0u; j < 8u; ++j) {\n"
"            float q = float((word >> (j * 4u)) & 0xFu);\n"
"            peak = max(peak, fabs(fma(q, s, b)));\n"
"        }\n"
"    }\n"
"    red[tid] = peak;\n"
"    threadgroup_barrier(mem_flags::mem_threadgroup);\n"
"    for (uint s = 64u; s > 0u; s >>= 1) {\n"
"        if (tid < s) red[tid] = max(red[tid], red[tid + s]);\n"
"        threadgroup_barrier(mem_flags::mem_threadgroup);\n"
"    }\n"
"    if (tid == 0u) sout[p.row_base + row] = half(red[0] * (128.0f / 127.0f));\n"
"}\n"
// 2. Stage Q4_G64 sub-projection [n_dim, k_dim] -> INT8 IOSurface rows [row_base .. row_base + n_dim)
//    Grid: ((n_dim + 7)/8, k_dim / 512, 1), TG: (256, 1, 1) -> 8 SGs/TG, 1 row/SG, 16 cols (2 words)/lane!
"kernel void chonk_ane_stage_q4(\n"
"    device const uint *wq [[buffer(0)]], device const ushort *sc [[buffer(1)]],\n"
"    device const ushort *bi [[buffer(2)]], device const half *rscale [[buffer(3)]],\n"
"    constant ChonkAneParams &p [[buffer(4)]], device half *sout [[buffer(5)]],\n"
"    device char *out [[buffer(6)]],\n"
"    uint2 gid [[threadgroup_position_in_grid]], uint sg [[simdgroup_index_in_threadgroup]],\n"
"    uint lane [[thread_index_in_simdgroup]]) {\n"
"    const uint row = gid.x * 8u + sg;\n"
"    if (row >= p.n_dim) return;\n"
"    const uint dst_row = p.row_base + row;\n"
"    const uint block = gid.y; // 512 cols per block\n"
"    const uint base_col = block * 512u + lane * 16u;\n"
"    const half rs = rscale[dst_row];\n"
"    const float inv = rs > half(0) ? (128.0f / float(rs)) : 0.0f;\n"
"    const uint g = base_col >> 6u;\n"
"    const size_t sb = (size_t)row * (p.k_dim >> 6u);\n"
"    const float s0 = bf(sc[sb + g]), b0 = bf(bi[sb + g]);\n"
"    const float s_scaled = s0 * inv;\n"
"    const float b_scaled = b0 * inv;\n"
"    const uint w_idx = base_col >> 3u;\n"
"    device const uint *wr = wq + (size_t)row * (p.k_dim >> 3u) + w_idx;\n"
"    uint w0 = wr[0], w1 = wr[1];\n"
"    float4 f0 = float4(float(w0 & 0xFu), float((w0 >> 4u) & 0xFu), float((w0 >> 8u) & 0xFu), float((w0 >> 12u) & 0xFu));\n"
"    float4 f1 = float4(float((w0 >> 16u) & 0xFu), float((w0 >> 20u) & 0xFu), float((w0 >> 24u) & 0xFu), float((w0 >> 28u) & 0xFu));\n"
"    float4 f2 = float4(float(w1 & 0xFu), float((w1 >> 4u) & 0xFu), float((w1 >> 8u) & 0xFu), float((w1 >> 12u) & 0xFu));\n"
"    float4 f3 = float4(float((w1 >> 16u) & 0xFu), float((w1 >> 20u) & 0xFu), float((w1 >> 24u) & 0xFu), float((w1 >> 28u) & 0xFu));\n"
"    device char4 *dst = (device char4 *)(out + (size_t)dst_row * p.out_stride + base_col);\n"
"    dst[0] = char4(clamp(rint(fma(f0, s_scaled, b_scaled)), -127.0f, 127.0f));\n"
"    dst[1] = char4(clamp(rint(fma(f1, s_scaled, b_scaled)), -127.0f, 127.0f));\n"
"    dst[2] = char4(clamp(rint(fma(f2, s_scaled, b_scaled)), -127.0f, 127.0f));\n"
"    dst[3] = char4(clamp(rint(fma(f3, s_scaled, b_scaled)), -127.0f, 127.0f));\n"
"    if (block == 0u && lane == 0u) sout[(size_t)dst_row * p.scale_stride] = rs;\n"
"}\n"
// 3. Pack BF16 [valid, K] -> transposed INT8 [K, stride=1024] + per-token FP16 scale tx[fn_rows]
"kernel void chonk_ane_pack_bf16(\n"
"    device const ushort *x [[buffer(0)]], constant ChonkAneParams &p [[buffer(1)]],\n"
"    device char *xo [[buffer(2)]], device half *tx [[buffer(3)]],\n"
"    uint tg [[threadgroup_position_in_grid]], uint tid [[thread_position_in_threadgroup]]) {\n"
"    const uint t_base = tg * 16u;\n"
"    const uint sg = tid >> 5u;\n"
"    const uint lane = tid & 31u;\n"
"    const uint k4 = p.k_dim >> 2u;\n"
"    threadgroup float s_inv[16];\n"
"    threadgroup char tile[32][17];\n"
"    for (uint wi = 0u; wi < 4u; ++wi) {\n"
"        const uint lt = sg * 4u + wi;\n"
"        const uint t = t_base + lt;\n"
"        float peak = 0.0f;\n"
"        if (t < p.valid) {\n"
"            device const ushort4 *xr = (device const ushort4 *)(x + (size_t)t * p.k_dim);\n"
"            for (uint c4 = lane; c4 < k4; c4 += 32u) {\n"
"                ushort4 v = xr[c4];\n"
"                peak = max(peak, max(max(fabs(bf(v.x)), fabs(bf(v.y))), max(fabs(bf(v.z)), fabs(bf(v.w)))));\n"
"            }\n"
"        }\n"
"        peak = simd_max(peak);\n"
"        if (lane == 0u) {\n"
"            s_inv[lt] = peak > 0.0f ? (127.0f / peak) : 0.0f;\n"
"            tx[t] = half(peak * (128.0f / 127.0f));\n"
"        }\n"
"    }\n"
"    threadgroup_barrier(mem_flags::mem_threadgroup);\n"
"    const uint hl = lane & 15u;\n"
"    const uint sr = (sg << 1u) | (lane >> 4u);\n"
"    for (uint c_base = 0u; c_base < p.k_dim; c_base += 32u) {\n"
"        for (uint k = 0u; k < 4u; ++k) {\n"
"            const uint lt = sg + k * 4u;\n"
"            const uint t = t_base + lt;\n"
"            float v = (t < p.valid) ? bf(x[(size_t)t * p.k_dim + c_base + lane]) : 0.0f;\n"
"            tile[lane][lt] = (char)clamp(rint(v * s_inv[lt]), -127.0f, 127.0f);\n"
"        }\n"
"        threadgroup_barrier(mem_flags::mem_threadgroup);\n"
"        for (uint k = 0u; k < 4u; ++k) {\n"
"            const uint lc = sr + k * 8u;\n"
"            xo[(size_t)(c_base + lc) * p.out_stride + (t_base + hl)] = tile[lc][hl];\n"
"        }\n"
"        threadgroup_barrier(mem_flags::mem_threadgroup);\n"
"    }\n"
"}\n"
// 4. Unpack & transpose ANE FP16 [total_n, stride=1024] -> up to 4 disjoint BF16 [valid, n_i] buffers!
//    32x32 SRAM tile; every partition dim (n0, n1, n2, n3) is a multiple of 64 so every 32-col tile belongs to 1 dst!
"kernel void chonk_ane_unpack_split_bf16(\n"
"    device const half *y_ane [[buffer(0)]],\n"
"    device bfloat *d0 [[buffer(1)]], device bfloat *d1 [[buffer(2)]],\n"
"    device bfloat *d2 [[buffer(3)]], device bfloat *d3 [[buffer(4)]],\n"
"    constant ChonkUnpackSplitParams &p [[buffer(5)]],\n"
"    uint2 tg [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]]) {\n"
"    const uint c0 = tg.x * 32u;\n"
"    const uint t0 = tg.y * 32u;\n"
"    if (c0 >= p.total_n || t0 >= p.valid) return;\n"
"    const uint sg = tid >> 5u;\n"
"    const uint lane = tid & 31u;\n"
"    threadgroup bfloat tile[32][33];\n"
"    for (uint k = 0u; k < 4u; ++k) {\n"
"        const uint lc = sg + k * 8u;\n"
"        const uint c = c0 + lc;\n"
"        const uint t = t0 + lane;\n"
"        half v = (c < p.total_n && t < p.valid) ? y_ane[(size_t)c * p.out_stride + t] : half(0);\n"
"        tile[lc][lane] = bfloat(float(v));\n"
"    }\n"
"    threadgroup_barrier(mem_flags::mem_threadgroup);\n"
"    device bfloat *dst;\n"
"    uint dst_n, local_c0;\n"
"    const uint b1 = p.n0;\n"
"    const uint b2 = b1 + p.n1;\n"
"    const uint b3 = b2 + p.n2;\n"
"    if (c0 < b1)      { dst = d0; dst_n = p.n0; local_c0 = c0; }\n"
"    else if (c0 < b2) { dst = d1; dst_n = p.n1; local_c0 = c0 - b1; }\n"
"    else if (c0 < b3) { dst = d2; dst_n = p.n2; local_c0 = c0 - b2; }\n"
"    else              { dst = d3; dst_n = p.n3; local_c0 = c0 - b3; }\n"
"    for (uint k = 0u; k < 4u; ++k) {\n"
"        const uint lt = sg + k * 8u;\n"
"        const uint t = t0 + lt;\n"
"        const uint lc = local_c0 + lane;\n"
"        if (t < p.valid && lc < dst_n) {\n"
"            dst[(size_t)t * dst_n + lc] = tile[lane][lt];\n"
"        }\n"
"    }\n"
"}\n";

static NSString *chonk_build_mil_program(void) {
    NSMutableString *mil = [NSMutableString stringWithString:@"program(1.3)\n{\n"];
    for (int op = 0; op < CHONK_ANE_NUM_OPS; ++op) {
        const uint32_t N = kOpN[op];
        const uint32_t K = kOpK[op];
        const long xs = (long)K * CHONK_MAX_R;
        const long ws = (long)N * K;
        const long sws = (long)N * 32;
        const long ys = (long)N * CHONK_MAX_R;
        for (int f = 0; f < CHONK_FUNCS; ++f) {
            const uint32_t R = kFnRows[f];
            [mil appendFormat:
                @"    func %s_%u<ios18>("
                @"tensor_buffer<int8, shape=[1, 1, %u, %u], strides=[%ld, %ld, %u, 1], interleave_factors=[1, 1, 1, 1]> x%d, "
                @"tensor_buffer<fp16, shape=[1, 1, 1, %u], strides=[%u, %u, %u, 1], interleave_factors=[1, 1, 1, 1]> tx%d, "
                @"tensor_buffer<int8, shape=[1, 1, %u, %u], strides=[%ld, %ld, %u, 1], interleave_factors=[1, 1, 1, 1]> w%d, "
                @"tensor_buffer<fp16, shape=[1, 1, %u, 1], strides=[%ld, %ld, 32, 1], interleave_factors=[1, 1, 1, 1]> sw%d) {\n"
                @"        tensor<int8, [1, 1, %u, %u]> x_t = tensor_buffer_to_tensor<ios17>(input = x%d);\n"
                @"        tensor<fp16, [1, 1, 1, %u]> tx_t = tensor_buffer_to_tensor<ios17>(input = tx%d);\n"
                @"        tensor<int8, [1, 1, %u, %u]> w_t = tensor_buffer_to_tensor<ios17>(input = w%d);\n"
                @"        tensor<fp16, [1, 1, %u, 1]> sw_t = tensor_buffer_to_tensor<ios17>(input = sw%d);\n"
                @"        tensor<fp16, [1, 1, %u, %u]> x_d = dequantize(input = x_t, scale = fp16(0x1p-7));\n"
                @"        tensor<fp16, [1, 1, %u, %u]> w_d = dequantize(input = w_t, scale = fp16(0x1p-7));\n"
                @"        tensor<fp16, [1, 1, %u, %u]> mm = matmul(transpose_x = bool(false), transpose_y = bool(false), x = w_d, y = x_d);\n"
                @"        tensor<fp16, [1, 1, %u, %u]> ms = mul(x = mm, y = sw_t);\n"
                @"        tensor<fp16, [1, 1, %u, %u]> yt = mul(x = ms, y = tx_t);\n"
                @"        tensor_buffer<fp16, shape=[1, 1, %u, %u], strides=[%ld, %ld, %u, 1], interleave_factors=[1, 1, 1, 1]> y%d = tensor_to_tensor_buffer<ios17>(input = yt, interleave_factors = tensor<uint8, [4]>([1, 1, 1, 1]), strides = tensor<int64, [4]>([%ld, %ld, %u, 1]));\n"
                @"    } -> (y%d);\n",
                kOpPrefix[op], R,
                K, R, xs, xs, (unsigned)CHONK_MAX_R, op,
                R, (unsigned)CHONK_MAX_R, (unsigned)CHONK_MAX_R, (unsigned)CHONK_MAX_R, op,
                N, K, ws, ws, K, op,
                N, sws, sws, op,
                K, R, op,
                R, op,
                N, K, op,
                N, op,
                K, R,
                N, K,
                N, R,
                N, R,
                N, R,
                N, R, ys, ys, (unsigned)CHONK_MAX_R, op, ys, ys, (unsigned)CHONK_MAX_R, op];
        }
    }
    [mil appendString:@"}\n"];
    return mil;
}

static uint32_t chonk_row_bytes(uint32_t width, BOOL is_int8) {
    return ((is_int8 ? width : width * 2) + 63) / 64 * 64;
}

static ChonkSurf chonk_make_surf(id<MTLDevice> dev, uint32_t rows, uint32_t width, BOOL is_int8) {
    ChonkSurf s = {0};
    const uint32_t stride = chonk_row_bytes(width, is_int8);
    const size_t size = (size_t)stride * rows;
    NSDictionary *props = @{
        (id)kIOSurfaceWidth: @(width),
        (id)kIOSurfaceHeight: @(rows),
        (id)kIOSurfaceBytesPerElement: @(is_int8 ? 1 : 2),
        (id)kIOSurfaceBytesPerRow: @(stride),
        (id)kIOSurfaceAllocSize: @(size),
        (id)kIOSurfacePixelFormat: @(is_int8 ? 0x4c303038 : 0x4c303068),
    };
    s.ref = IOSurfaceCreate((__bridge CFDictionaryRef)props);
    if (!s.ref || IOSurfaceGetBytesPerRow(s.ref) != stride) {
        if (s.ref) CFRelease(s.ref);
        return (ChonkSurf){0};
    }
    const size_t page = (size_t)getpagesize();
    const size_t len = (IOSurfaceGetAllocSize(s.ref) + page - 1) / page * page;
    s.buf = [dev newBufferWithBytesNoCopy:IOSurfaceGetBaseAddress(s.ref)
                                   length:len
                                  options:MTLResourceStorageModeShared
                              deallocator:nil];
    s.stride = stride;
    return s;
}

static void chonk_free_surf(ChonkSurf *s) {
    s->buf = nil;
    if (s->ref) CFRelease(s->ref);
    s->ref = NULL;
}

static BOOL chonk_check_sel(Class cls, BOOL is_cls, SEL sel, const char *want) {
    Method m = is_cls ? class_getClassMethod(cls, sel) : class_getInstanceMethod(cls, sel);
    if (!m) return NO;
    NSMutableString *got = [NSMutableString string];
    for (const char *p = method_getTypeEncoding(m); *p; ++p)
        if (*p < '0' || *p > '9') [got appendFormat:@"%c", *p];
    return [got isEqualToString:@(want)];
}

static BOOL chonk_check_api(void) {
    if (!dlopen("/System/Library/PrivateFrameworks/AppleNeuralEngine.framework/AppleNeuralEngine", RTLD_NOW)) return NO;
    Class model = NSClassFromString(@"_ANEModel"), client = NSClassFromString(@"_ANEClient");
    Class surface = NSClassFromString(@"_ANEIOSurfaceObject"), request = NSClassFromString(@"_ANERequest");
    Class events = NSClassFromString(@"_ANESharedEvents"), signal = NSClassFromString(@"_ANESharedSignalEvent");
    Class wait = NSClassFromString(@"_ANESharedWaitEvent");
    if (!model || !client || !surface || !request || !events || !signal || !wait) return NO;
    return chonk_check_sel(model, YES, @selector(modelAtURL:key:), "@@:@@") &&
           chonk_check_sel(model, NO, @selector(modelAttributes), "@@:") &&
           chonk_check_sel(client, YES, @selector(sharedConnection), "@@:") &&
           chonk_check_sel(client, NO, @selector(compileModel:options:qos:error:), "B@:@@I^@") &&
           chonk_check_sel(client, NO, @selector(compiledModelExistsFor:), "B@:@") &&
           chonk_check_sel(client, NO, @selector(loadModel:options:qos:error:), "B@:@@I^@") &&
           chonk_check_sel(client, NO, @selector(unloadModel:options:qos:error:), "B@:@@I^@") &&
           chonk_check_sel(client, NO, @selector(evaluateWithModel:options:request:qos:error:), "B@:@@@I^@") &&
           chonk_check_sel(surface, YES, @selector(objectWithIOSurface:), "@@:^{__IOSurface=}") &&
           chonk_check_sel(request, YES, @selector(requestWithInputs:inputIndices:outputs:outputIndices:weightsBuffer:perfStats:procedureIndex:sharedEvents:transactionHandle:), "@@:@@@@@@@@@") &&
           chonk_check_sel(request, NO, @selector(setCompletionHandler:), "v@:@?") &&
           chonk_check_sel(events, YES, @selector(sharedEventsWithSignalEvents:waitEvents:), "@@:@@") &&
           chonk_check_sel(signal, YES, @selector(signalEventWithValue:symbolIndex:eventType:sharedEvent:), "@@:QIq@") &&
           chonk_check_sel(wait, YES, @selector(waitEventWithValue:sharedEvent:eventType:), "@@:Q@Q");
}

static BOOL chonk_init_op(ChonkAneEngine *s, int op, const ChonkAneQ4Layer *layers, int n_layers) {
    if (!layers || n_layers <= 0) return NO;
    ChonkAneOpState *o = &s->ops[op];
    o->n_dim = kOpN[op];
    o->k_dim = kOpK[op];
    o->n_layers = n_layers;
    o->layers = calloc((size_t)n_layers, sizeof(ChonkOpLayer));
    if (!o->layers) return NO;
    for (int l = 0; l < n_layers; ++l) {
        const ChonkAneQ4Layer *src = &layers[l];
        if (src->num_parts == 0 || src->num_parts > CHONK_ANE_MAX_PARTS) return NO;
        o->layers[l].num_parts = src->num_parts;
        uint32_t sum_rows = 0;
        for (uint32_t pi = 0; pi < src->num_parts; ++pi) {
            o->layers[l].out_rows[pi] = src->parts[pi].out_rows;
            o->layers[l].w_buf[pi] = (__bridge id<MTLBuffer>)src->parts[pi].w_buf;
            o->layers[l].s_buf[pi] = (__bridge id<MTLBuffer>)src->parts[pi].s_buf;
            o->layers[l].b_buf[pi] = (__bridge id<MTLBuffer>)src->parts[pi].b_buf;
            o->layers[l].w_off[pi] = (NSUInteger)src->parts[pi].w_off;
            o->layers[l].s_off[pi] = (NSUInteger)src->parts[pi].s_off;
            o->layers[l].b_off[pi] = (NSUInteger)src->parts[pi].b_off;
            sum_rows += src->parts[pi].out_rows;
        }
        if (sum_rows != o->n_dim) return NO;
    }
    for (int i = 0; i < 2; ++i) {
        o->w[i]  = chonk_make_surf(s->dev, o->n_dim, o->k_dim, YES);
        o->sw[i] = chonk_make_surf(s->dev, o->n_dim, 1, NO);
        if (!o->w[i].buf || !o->sw[i].buf) return NO;
    }
    o->x  = chonk_make_surf(s->dev, o->k_dim, CHONK_MAX_R, YES);
    o->tx = chonk_make_surf(s->dev, 1, CHONK_MAX_R, NO);
    o->y  = chonk_make_surf(s->dev, o->n_dim, CHONK_MAX_R, NO);
    o->event = [s->dev newSharedEvent];
    o->row_scales = [s->dev newBufferWithLength:(NSUInteger)n_layers * o->n_dim * 2
                                       options:MTLResourceStorageModeShared];
    return o->x.buf && o->tx.buf && o->y.buf && o->event && o->row_scales;
}

// Compile + load of the MIL program. Owned by the worker block until it hands over (see below).
@interface ChonkAneProgram : NSObject {
@public
    id client, model;
    NSString *error; // nil when loaded
    BOOL compiled, healed;
    _Atomic int phase; // 0 loading, 1 finished, 2 abandoned by the waiter
}
@end
@implementation ChonkAneProgram
@end

// Directory holding an up-to-date model.mil, or nil if `root` is not usable. Never rewrites identical
// bytes: aned ties a compiled entry to the exact file, so replacing it makes the entry stale.
static NSString *chonk_program_dir(NSString *root, NSString *key, NSData *text) {
    NSString *dir = [root stringByAppendingPathComponent:key];
    NSString *mil = [dir stringByAppendingPathComponent:@"model.mil"];
    if ([[NSData dataWithContentsOfFile:mil] isEqualToData:text]) return dir;
    [NSFileManager.defaultManager createDirectoryAtPath:dir withIntermediateDirectories:YES attributes:nil error:nil];
    return [text writeToFile:mil atomically:YES] ? dir : nil;
}

static void chonk_program_load(ChonkAneProgram *p, NSString *root) {
    NSData *text = [chonk_build_mil_program() dataUsingEncoding:NSUTF8StringEncoding];
    unsigned char digest[CC_SHA256_DIGEST_LENGTH];
    CC_SHA256(text.bytes, (CC_LONG)text.length, digest);
    NSMutableString *key = [NSMutableString string];
    for (int i = 0; i < 8; ++i) [key appendFormat:@"%02x", digest[i]];
    NSString *dir = chonk_program_dir(root, key, text);
    if (!dir) {
        NSString *tmp = [NSTemporaryDirectory() stringByAppendingPathComponent:@"chonkmetal-ane"];
        fprintf(stderr, "[chonkmetal-ane] cannot write %s; using %s\n", root.UTF8String, tmp.UTF8String);
        dir = chonk_program_dir(tmp, key, text);
    }
    if (!dir) { p->error = @"no writable directory for the ANE program"; return; }

    p->client = [NSClassFromString(@"_ANEClient") sharedConnection];
    p->model = [NSClassFromString(@"_ANEModel") modelAtURL:[NSURL fileURLWithPath:dir isDirectory:YES] key:key];
    if (!p->client || !p->model) { p->error = @"no connection to the ANE service"; return; }
    NSError *err = nil;
    // `compiledModelExistsFor:` can say YES for a stale entry. The load then fails and evicts it, so
    // compile and load once more instead of giving up.
    const BOOL listed = [p->client compiledModelExistsFor:p->model];
    if (listed) {
        if ([p->client loadModel:p->model options:@{} qos:QOS_CLASS_USER_INITIATED error:&err]) return;
        fprintf(stderr, "[chonkmetal-ane] cached program does not load, recompiling: %s\n", err.localizedDescription.UTF8String);
        err = nil;
    }
    p->compiled = YES;
    if (![p->client compileModel:p->model
                         options:@{@"kANEFModelType": @"kANEFModelMIL", @"kANEFNetPlistFilenameKey": @"model.mil"}
                             qos:QOS_CLASS_USER_INITIATED
                           error:&err]) {
        p->error = [NSString stringWithFormat:@"compile failed: %@", err.localizedDescription];
        return;
    }
    if (![p->client loadModel:p->model options:@{} qos:QOS_CLASS_USER_INITIATED error:&err]) {
        p->error = [NSString stringWithFormat:@"load failed after compile: %@", err.localizedDescription];
        return;
    }
    p->healed = listed;
}

// Runs the load on a worker thread and waits at most `timeout_s`: these are synchronous XPC calls with
// no timeout of their own. A load that finishes after that is unloaded and dropped.
static ChonkAneProgram *chonk_program_load_bounded(const char *root, double timeout_s, ChonkAneReport *report) {
    ChonkAneProgram *p = [ChonkAneProgram new];
    NSString *dir = @(root);
    dispatch_semaphore_t done = dispatch_semaphore_create(0);
    const uint64_t t0 = clock_gettime_nsec_np(CLOCK_UPTIME_RAW);
    dispatch_async(dispatch_get_global_queue(QOS_CLASS_USER_INITIATED, 0), ^{
        @autoreleasepool {
            chonk_program_load(p, dir);
            if (atomic_exchange(&p->phase, 1) == 2 && !p->error)
                [p->client unloadModel:p->model options:@{} qos:QOS_CLASS_USER_INITIATED error:nil];
            dispatch_semaphore_signal(done);
        }
    });
    const BOOL late = dispatch_semaphore_wait(done, dispatch_time(DISPATCH_TIME_NOW, (int64_t)(timeout_s * NSEC_PER_SEC))) != 0;
    const BOOL abandoned = late && atomic_exchange(&p->phase, 2) == 0;
    report->program_s = (double)(clock_gettime_nsec_np(CLOCK_UPTIME_RAW) - t0) / NSEC_PER_SEC;
    NSString *error = abandoned ? [NSString stringWithFormat:@"ANE service did not answer within %.0f s", timeout_s] : p->error;
    if (error) {
        strlcpy(report->error, error.UTF8String, sizeof(report->error));
        return nil;
    }
    report->compiled = p->compiled;
    report->healed = p->healed;
    return p;
}

int chonk_ane_check_program(const char *cache_dir, double timeout_s, ChonkAneReport *report) {
    @autoreleasepool {
        memset(report, 0, sizeof(*report));
        if (!chonk_check_api()) {
            strlcpy(report->error, "AppleNeuralEngine private ABI check failed", sizeof(report->error));
            return -1;
        }
        ChonkAneProgram *p = chonk_program_load_bounded(cache_dir, timeout_s, report);
        if (!p) return -1;
        [p->client unloadModel:p->model options:@{} qos:QOS_CLASS_USER_INITIATED error:nil];
        return 0;
    }
}

static BOOL chonk_bind_procedures(ChonkAneEngine *s) {
    NSDictionary *desc = [s->model modelAttributes][@"ANEFModelDescription"];
    NSArray *procedures = desc[@"ANEFModelProcedures"];
    s->symbols = desc[@"kANEFModelInputSymbolsArrayKey"];
    if (!s->symbols || procedures.count != CHONK_ANE_NUM_OPS * CHONK_FUNCS) return NO;
    NSDictionary *ids = desc[@"kANEFModelProcedureNameToIDMapKey"];
    for (int op = 0; op < CHONK_ANE_NUM_OPS; ++op) {
        ChonkAneOpState *o = &s->ops[op];
        for (int f = 0; f < CHONK_FUNCS; ++f) {
            NSString *pname = [NSString stringWithFormat:@"%s_%u", kOpPrefix[op], kFnRows[f]];
            NSNumber *id_val = ids[pname];
            if (!id_val || id_val.unsignedIntegerValue >= procedures.count) return NO;
            NSDictionary *entry = procedures[id_val.unsignedIntegerValue];
            o->procedure[f] = entry[@"ANEFModelProcedureID"];
            o->input_indices[f] = entry[@"ANEFModelInputSymbolIndexArray"];
            o->output_index[f] = [entry[@"ANEFModelOutputSymbolIndexArray"] firstObject];
            if (!o->procedure[f] || o->input_indices[f].count != CHONK_NAMES || !o->output_index[f]) return NO;
        }
    }
    return YES;
}

ChonkAneEngine *chonk_ane_create(
    void *mtl_device,
    const ChonkAneQ4Layer *gdp_layers,
    int n_gdp,
    const ChonkAneQ4Layer *dsa_layers,
    int n_dsa,
    const ChonkAneQ4Layer *dense_layers,
    int n_dense,
    const char *cache_dir,
    double timeout_s,
    ChonkAneReport *report
) {
    @autoreleasepool {
        memset(report, 0, sizeof(*report));
#define CHONK_REJECT(...) do { \
            snprintf(report->error, sizeof(report->error), __VA_ARGS__); \
            chonk_ane_destroy(s); \
            return NULL; \
        } while (0)
        ChonkAneEngine *s = NULL;
        if (!mtl_device) CHONK_REJECT("no Metal device");
        if (!chonk_check_api()) CHONK_REJECT("AppleNeuralEngine private ABI check failed");
        s = calloc(1, sizeof(*s));
        if (!s) CHONK_REJECT("out of memory");
        s->error_lock = OS_UNFAIR_LOCK_INIT;
        s->dev = (__bridge id<MTLDevice>)mtl_device;
        NSError *err = nil;
        id<MTLLibrary> lib = [s->dev newLibraryWithSource:@(kChonkAneMsl) options:nil error:&err];
        if (!lib) CHONK_REJECT("MSL compile failed: %s", err.localizedDescription.UTF8String);
        s->pso_scales_q4 = [s->dev newComputePipelineStateWithFunction:[lib newFunctionWithName:@"chonk_ane_scales_q4"] error:&err];
        s->pso_stage_q4 = [s->dev newComputePipelineStateWithFunction:[lib newFunctionWithName:@"chonk_ane_stage_q4"] error:&err];
        s->pso_pack = [s->dev newComputePipelineStateWithFunction:[lib newFunctionWithName:@"chonk_ane_pack_bf16"] error:&err];
        s->pso_unpack_split = [s->dev newComputePipelineStateWithFunction:[lib newFunctionWithName:@"chonk_ane_unpack_split_bf16"] error:&err];
        if (!s->pso_scales_q4 || !s->pso_stage_q4 || !s->pso_pack || !s->pso_unpack_split)
            CHONK_REJECT("Metal pipeline creation failed: %s", err.localizedDescription.UTF8String);

        if (!chonk_init_op(s, CHONK_ANE_OP_GDP_IN, gdp_layers, n_gdp) ||
            !chonk_init_op(s, CHONK_ANE_OP_DSA_QKV, dsa_layers, n_dsa) ||
            !chonk_init_op(s, CHONK_ANE_OP_DENSE_W1, dense_layers, n_dense))
            CHONK_REJECT("cannot allocate IOSurfaces for the ANE operands");
        s->inflight = dispatch_semaphore_create(CHONK_INFLIGHT);
        if (!s->inflight) CHONK_REJECT("out of memory");

        // Precompute per-row peak scales once across all Q4_G64 layers in ONE command buffer (~3 ms!)
        id<MTLCommandQueue> q = [s->dev newCommandQueue];
        id<MTLCommandBuffer> cb = [q commandBuffer];
        id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
        [enc setComputePipelineState:s->pso_scales_q4];
        for (int op = 0; op < CHONK_ANE_NUM_OPS; ++op) {
            ChonkAneOpState *o = &s->ops[op];
            for (int l = 0; l < o->n_layers; ++l) {
                const ChonkOpLayer *lay = &o->layers[l];
                uint32_t row_base = 0;
                for (uint32_t pi = 0; pi < lay->num_parts; ++pi) {
                    ChonkAneParams p = {0, 0, lay->out_rows[pi], o->k_dim, lay->out_rows[pi], 0, row_base};
                    [enc setBuffer:lay->w_buf[pi] offset:lay->w_off[pi] atIndex:0];
                    [enc setBuffer:lay->s_buf[pi] offset:lay->s_off[pi] atIndex:1];
                    [enc setBuffer:lay->b_buf[pi] offset:lay->b_off[pi] atIndex:2];
                    [enc setBytes:&p length:sizeof(p) atIndex:3];
                    [enc setBuffer:o->row_scales offset:(NSUInteger)l * o->n_dim * 2 atIndex:4];
                    [enc dispatchThreadgroups:MTLSizeMake(lay->out_rows[pi], 1, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
                    row_base += lay->out_rows[pi];
                }
            }
        }
        [enc endEncoding];
        [cb commit];
        [cb waitUntilCompleted];
        if (cb.status != MTLCommandBufferStatusCompleted) CHONK_REJECT("row-scale pass failed on the GPU");

        ChonkAneProgram *p = chonk_program_load_bounded(cache_dir, timeout_s, report);
        if (!p) { chonk_ane_destroy(s); return NULL; }
        s->client = p->client;
        s->model = p->model;
        if (!chonk_bind_procedures(s)) CHONK_REJECT("compiled ANE program has unexpected procedures");
        return s;
#undef CHONK_REJECT
    }
}

void chonk_ane_destroy(ChonkAneEngine *s) {
    if (!s) return;
    @autoreleasepool {
        if (s->inflight) {
            for (int i = 0; i < CHONK_INFLIGHT; ++i) dispatch_semaphore_wait(s->inflight, DISPATCH_TIME_FOREVER);
            for (int i = 0; i < CHONK_INFLIGHT; ++i) dispatch_semaphore_signal(s->inflight);
            s->inflight = nil;
        }
        if (s->model && s->client) {
            NSError *err = nil;
            [s->client unloadModel:s->model options:@{} qos:QOS_CLASS_USER_INITIATED error:&err];
        }
        for (int op = 0; op < CHONK_ANE_NUM_OPS; ++op) {
            ChonkAneOpState *o = &s->ops[op];
            for (int i = 0; i < 2; ++i) {
                chonk_free_surf(&o->w[i]);
                chonk_free_surf(&o->sw[i]);
            }
            chonk_free_surf(&o->x);
            chonk_free_surf(&o->tx);
            chonk_free_surf(&o->y);
            o->event = nil;
            if (o->layers) {
                for (int l = 0; l < o->n_layers; ++l) {
                    for (uint32_t pi = 0; pi < CHONK_ANE_MAX_PARTS; ++pi) {
                        o->layers[l].w_buf[pi] = nil;
                        o->layers[l].s_buf[pi] = nil;
                        o->layers[l].b_buf[pi] = nil;
                    }
                }
                free(o->layers);
                o->layers = NULL;
            }
            o->row_scales = nil;
        }
        s->pso_scales_q4 = nil;
        s->pso_stage_q4 = nil;
        s->pso_pack = nil;
        s->pso_unpack_split = nil;
        s->symbols = nil;
        s->model = nil;
        s->client = nil;
        s->dev = nil;
        free(s);
    }
}

int chonk_ane_prepare(ChonkAneEngine *s, int op, int layer_idx, int set, void *cmd_buf) {
    if (!s || op < 0 || op >= CHONK_ANE_NUM_OPS || set < 0 || set > 1 || !cmd_buf) return -1;
    ChonkAneOpState *o = &s->ops[op];
    if (layer_idx < 0 || layer_idx >= o->n_layers) return -1;
    @autoreleasepool {
        id<MTLCommandBuffer> cb = (__bridge id<MTLCommandBuffer>)cmd_buf;
        id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
        [enc setComputePipelineState:s->pso_stage_q4];
        const ChonkOpLayer *lay = &o->layers[layer_idx];
        uint32_t row_base = 0;
        for (uint32_t pi = 0; pi < lay->num_parts; ++pi) {
            ChonkAneParams p = {
                o->w[set].stride, o->sw[set].stride / 2, lay->out_rows[pi], o->k_dim, lay->out_rows[pi], 0, row_base
            };
            [enc setBuffer:lay->w_buf[pi] offset:lay->w_off[pi] atIndex:0];
            [enc setBuffer:lay->s_buf[pi] offset:lay->s_off[pi] atIndex:1];
            [enc setBuffer:lay->b_buf[pi] offset:lay->b_off[pi] atIndex:2];
            [enc setBuffer:o->row_scales offset:(NSUInteger)layer_idx * o->n_dim * 2 atIndex:3];
            [enc setBytes:&p length:sizeof(p) atIndex:4];
            [enc setBuffer:o->sw[set].buf offset:0 atIndex:5];
            [enc setBuffer:o->w[set].buf offset:0 atIndex:6];
            [enc dispatchThreadgroups:MTLSizeMake((lay->out_rows[pi] + 7) / 8, o->k_dim / 512, 1)
                threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
            row_base += lay->out_rows[pi];
        }
        [enc endEncoding];
        return 0;
    }
}

static int chonk_fn_idx(int rows) {
    if (rows <= 256) return 0;
    if (rows <= 512) return 1;
    return 2;
}

int chonk_ane_pack_and_signal(ChonkAneEngine *s, int op, void *x_buf, size_t x_off, int rows, void *cmd_buf) {
    if (!s || op < 0 || op >= CHONK_ANE_NUM_OPS || !x_buf || rows <= 0 || rows > CHONK_MAX_R || !cmd_buf) return -1;
    ChonkAneOpState *o = &s->ops[op];
    @autoreleasepool {
        id<MTLCommandBuffer> cb = (__bridge id<MTLCommandBuffer>)cmd_buf;
        id<MTLBuffer> xb = (__bridge id<MTLBuffer>)x_buf;
        const uint32_t fn_rows = kFnRows[chonk_fn_idx(rows)];
        id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
        ChonkAneParams p = {o->x.stride, 0, o->n_dim, o->k_dim, (uint32_t)rows, fn_rows, 0};
        [enc setComputePipelineState:s->pso_pack];
        [enc setBuffer:xb offset:(NSUInteger)x_off atIndex:0];
        [enc setBytes:&p length:sizeof(p) atIndex:1];
        [enc setBuffer:o->x.buf offset:0 atIndex:2];
        [enc setBuffer:o->tx.buf offset:0 atIndex:3];
        [enc dispatchThreadgroups:MTLSizeMake(fn_rows / 16, 1, 1)
            threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
        [enc endEncoding];
        [cb encodeSignalEvent:o->event value:o->value + 1];
        return 0;
    }
}

int chonk_ane_queue(ChonkAneEngine *s, int op, int set, int rows) {
    if (!s || op < 0 || op >= CHONK_ANE_NUM_OPS || set < 0 || set > 1 || rows <= 0 || rows > CHONK_MAX_R || atomic_load(&s->failed)) return -1;
    ChonkAneOpState *o = &s->ops[op];
    const int f = chonk_fn_idx(rows);
    @autoreleasepool {
        const uint64_t base = o->value;
        id<MTLSharedEvent> event = o->event;
        Class sig = NSClassFromString(@"_ANESharedSignalEvent"), wt = NSClassFromString(@"_ANESharedWaitEvent");
        id signal = [sig signalEventWithValue:base + 2 symbolIndex:0 eventType:0 sharedEvent:event];
        id wait = [wt waitEventWithValue:base + 1 sharedEvent:event eventType:0];
        id events = [NSClassFromString(@"_ANESharedEvents") sharedEventsWithSignalEvents:@[signal] waitEvents:@[wait]];
        NSMutableArray *objects = [NSMutableArray arrayWithCapacity:CHONK_NAMES];
        for (NSNumber *index in o->input_indices[f]) {
            NSUInteger sym_idx = index.unsignedIntegerValue;
            if (sym_idx >= s->symbols.count) return chonk_fail(s, @"unknown ANE input symbol");
            NSString *name = s->symbols[sym_idx];
            IOSurfaceRef surf = NULL;
            if ([name hasPrefix:@"tx"]) surf = o->tx.ref;
            else if ([name hasPrefix:@"sw"]) surf = o->sw[set].ref;
            else if ([name hasPrefix:@"x"]) surf = o->x.ref;
            else if ([name hasPrefix:@"w"]) surf = o->w[set].ref;
            if (!surf) return chonk_fail(s, @"unknown ANE input name");
            [objects addObject:[NSClassFromString(@"_ANEIOSurfaceObject") objectWithIOSurface:surf]];
        }
        id out = [NSClassFromString(@"_ANEIOSurfaceObject") objectWithIOSurface:o->y.ref];
        id request = [NSClassFromString(@"_ANERequest") requestWithInputs:objects
                                                            inputIndices:o->input_indices[f]
                                                                 outputs:@[out]
                                                           outputIndices:@[o->output_index[f]]
                                                           weightsBuffer:nil
                                                               perfStats:nil
                                                          procedureIndex:o->procedure[f]
                                                            sharedEvents:events
                                                       transactionHandle:nil];
        if (!request) return chonk_fail(s, @"cannot build an ANE request");
        o->value = base + 2;
        dispatch_semaphore_wait(s->inflight, DISPATCH_TIME_FOREVER);
        dispatch_semaphore_t inflight = s->inflight;
        __block _Atomic int finished = 0;
        void (^finish)(BOOL, NSError *) = ^(BOOL success, NSError *error) {
            if (atomic_exchange(&finished, 1)) return;
            if (!success) {
                // `s` is alive: chonk_ane_destroy waits for the inflight signal below.
                chonk_fail(s, [NSString stringWithFormat:@"evaluate failed (op=%d): %@", op, error.localizedDescription ?: @"no reason given"]);
                if (event.signaledValue < base + 2) event.signaledValue = base + 2;
            }
            dispatch_semaphore_signal(inflight);
        };
        [request setCompletionHandler:^(BOOL success, NSError *error) {
            finish(success, error);
        }];
        NSError *err = nil;
        if (![s->client evaluateWithModel:s->model options:@{} request:request qos:QOS_CLASS_USER_INITIATED error:&err]) {
            finish(NO, err);
            return -1;
        }
        return 0;
    }
}

int chonk_ane_wait_and_unpack_split(
    ChonkAneEngine *s,
    int op,
    int rows,
    int num_dsts,
    void *const *dst_bufs,
    const size_t *dst_offs,
    const uint32_t *dst_dims,
    void *cmd_buf
) {
    if (!s || op < 0 || op >= CHONK_ANE_NUM_OPS || rows <= 0 || rows > CHONK_MAX_R || num_dsts <= 0 || num_dsts > 4 || !dst_bufs || !dst_offs || !dst_dims || !cmd_buf) {
        return -1;
    }
    ChonkAneOpState *o = &s->ops[op];
    @autoreleasepool {
        id<MTLCommandBuffer> cb = (__bridge id<MTLCommandBuffer>)cmd_buf;
        [cb encodeWaitForEvent:o->event value:o->value];
        id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
        ChonkUnpackSplitParams p = {
            o->y.stride / 2,
            (uint32_t)rows,
            dst_dims[0],
            num_dsts > 1 ? dst_dims[1] : 0u,
            num_dsts > 2 ? dst_dims[2] : 0u,
            num_dsts > 3 ? dst_dims[3] : 0u,
            o->n_dim
        };
        [enc setComputePipelineState:s->pso_unpack_split];
        [enc setBuffer:o->y.buf offset:0 atIndex:0];
        for (int i = 0; i < 4; ++i) {
            int idx = (i < num_dsts) ? i : 0;
            id<MTLBuffer> db = (__bridge id<MTLBuffer>)dst_bufs[idx];
            [enc setBuffer:db offset:(NSUInteger)dst_offs[idx] atIndex:(NSUInteger)(1 + i)];
        }
        [enc setBytes:&p length:sizeof(p) atIndex:5];
        [enc dispatchThreadgroups:MTLSizeMake((o->n_dim + 31) / 32, ((uint32_t)rows + 31) / 32, 1)
            threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
        [enc endEncoding];
        return 0;
    }
}

int chonk_ane_failed(ChonkAneEngine *s) {
    return s ? atomic_load(&s->failed) : 1;
}

void chonk_ane_error(ChonkAneEngine *s, char *out, size_t len) {
    os_unfair_lock_lock(&s->error_lock);
    strlcpy(out, s->error, len);
    os_unfair_lock_unlock(&s->error_lock);
}
