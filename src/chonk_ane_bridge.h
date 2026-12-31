#pragma once
#include <stddef.h>
#include <stdint.h>

// Resident Apple Neural Engine (_ANEClient + IOSurface + MTLSharedEvent) prefill bridge
// for Mistral 5 Nano (NemoChonk-Nano-95B-A7B) Shortcut-MoE cross-block overlap:
//   OP 0: GDP `wqkv_gate` [18432, 3072] (4 Q4_G64 sub-projections: q 3072, k 9216, v 4608, o_gate 1536)
//   OP 1: DSA `qkv_proj`  [4608,  3072] (3 Q4_G64 sub-projections: q 4096, k 256,  v 256)
//   OP 2: Dense `w1`      [12288, 3072] (1 Q4_G64 sub-projection: Dense FFN w1 on early layers)
#define CHONK_ANE_OP_GDP_IN    0
#define CHONK_ANE_OP_DSA_QKV   1
#define CHONK_ANE_OP_DENSE_W1  2
#define CHONK_ANE_NUM_OPS      3
#define CHONK_ANE_MAX_PARTS    4
#define CHONK_ANE_MAX_ROWS     1024

typedef struct {
    void *w_buf;
    size_t w_off;
    void *s_buf;
    size_t s_off;
    void *b_buf;
    size_t b_off;
    uint32_t out_rows;
} ChonkAneQ4Part;

typedef struct {
    uint32_t num_parts;
    ChonkAneQ4Part parts[CHONK_ANE_MAX_PARTS];
} ChonkAneQ4Layer;

typedef struct ChonkAneEngine ChonkAneEngine;

typedef struct {
    char error[512];  // why there is no engine; empty on success
    double program_s; // time spent waiting for the ANE program
    int compiled;     // 1 if the program was compiled now, 0 if aned already had it
    int healed;       // 1 if aned listed a cached program that did not load, and recompiling fixed it
} ChonkAneReport;

// Creates a unified 3-op / 9-procedure (R = 256, 512, 1024) resident ANE engine.
// The MIL text lives in `cache_dir` (falls back to the per-user temp dir if that is not writable).
// Waits at most `timeout_s` for the ANE service. Returns NULL with `report->error` set on any failure.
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
);

// Compiles/loads the ANE program exactly like chonk_ane_create, then unloads it. Needs no model weights.
// Returns 0 on success, -1 with `report->error` set otherwise.
int chonk_ane_check_program(const char *cache_dir, double timeout_s, ChonkAneReport *report);

void chonk_ane_destroy(ChonkAneEngine *eng);

// Stages `(op, layer_idx)`'s Q4_G64 sub-projections into double-buffered INT8 IOSurface `w[set]`.
int chonk_ane_prepare(ChonkAneEngine *eng, int op, int layer_idx, int set, void *cmd_buf);

// Packs BF16 activation slice `[x_buf + x_off]` (`rows` tokens <= 1024, stride K=3072) into `ops[op].x`
// and signals `ops[op].event` on `cmd_buf` so ANE starts immediately after GPU finishes packing.
int chonk_ane_pack_and_signal(
    ChonkAneEngine *eng,
    int op,
    void *x_buf,
    size_t x_off,
    int rows,
    void *cmd_buf
);

// Queues asynchronous ANE matmul (`*_256`, `*_512`, or `*_1024`) waiting on GPU signal.
int chonk_ane_queue(ChonkAneEngine *eng, int op, int set, int rows);

// Encodes GPU wait on ANE completion event + unpacks/transposes FP16 `[N, rows]` directly into
// up to 4 separate BF16 destination buffers `[rows, n_part]` (zero extra copy!).
int chonk_ane_wait_and_unpack_split(
    ChonkAneEngine *eng,
    int op,
    int rows,
    int num_dsts,
    void *const *dst_bufs,
    const size_t *dst_offs,
    const uint32_t *dst_dims,
    void *cmd_buf
);

int chonk_ane_failed(ChonkAneEngine *eng);

// Copies the first runtime failure reason (empty if none).
void chonk_ane_error(ChonkAneEngine *eng, char *out, size_t len);
