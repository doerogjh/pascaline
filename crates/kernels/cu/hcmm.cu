// Qwen4: the two matrices around the residual streams' mixers, each together with the small work next to it.
#include "formats.cuh"

enum { N = 2048, HC = 4, LOW = 288, LANES = 64 };

DEV float sigmoid(float v) { return 1.0f / (1.0f + expf(-v)); }

// low[t][stream][row] = sum over the columns of one stream of W[row][col] * x[t][col]. The matrix has 4 * 2048 columns and
// is stored whole; a block takes one tile and the columns of one stream, a warp 256 of them.
// Grid (tiles * 4, groups of NT tokens). 256 threads.
template <int F, int NT> DEV void down(const u32 *W0, const u32 *q, const float *s, const short *m, float *low) {
    constexpr int NQ = N / 4;
    static __shared__ u32 xq[NT * NQ];
    static __shared__ float xs[NT * NQ / 8];
    static __shared__ short xm[NT * NQ / 4];
    static __shared__ float part[NT][256];
    const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31, tile = blockIdx.x >> 2, st = blockIdx.x & 3;
    const u32 *w = W0 + (u64)tile * tile_words<F>(HC * N / 256) + lane;
    const u16 *odd = (const u16 *)(w - lane + HC * N / 256 * Fmt<F>::words * 32) + lane;
    float acc[NT];
#pragma unroll
    for (int t = 0; t < NT; t++) {
        acc[t] = 0;
        const u64 at = ((u64)(blockIdx.y * NT + t) * HC + st) * N;
        load_act(q + (at >> 2), s + (at >> 5), m + (at >> 4), xq + t * NQ, xs + t * (NQ / 8), xm + t * (NQ / 4), N / 256);
    }
    __syncthreads();
    const int b = st * (N / 256) + warp;
    block_dot<F, NT, NQ>(w + b * (Fmt<F>::words * 32), odd + b * 32, (const uint2 *)0, xq + 64 * warp, xs + 8 * warp, xm + 16 * warp, acc);
#pragma unroll
    for (int t = 0; t < NT; t++) part[t][threadIdx.x] = acc[t];
    __syncthreads();
    if (warp) return;
#pragma unroll
    for (int t = 0; t < NT; t++) {
        float a = 0;
#pragma unroll
        for (int i = 0; i < 8; i++) a += part[t][lane + 32 * i];
        low[((u64)(blockIdx.y * NT + t) * HC + st) * LOW + tile * 32 + lane] = a;
    }
}

// The rest of a mixer. The four parts of `low` are added: 256 values, whose silu(v / 4) is the input of the matrix W with
// 4 * 2048 rows, and one value per stream that goes to `inject`. Then out = mean over the streams of x * sigmoid(W ...),
// also copied to `host` if that is not null. Grid (32, groups of NT tokens). 256 threads: 2 x 32 channels for 4 streams.
template <int F, int NT>
DEV void up(const u32 *W0, const float *low, const float *x, float *inject, float *out, float *host, signed char *q, float *s, short *m) {
    static __shared__ u32 xq[NT * 64];
    static __shared__ float xs[NT * 8];
    static __shared__ short xm[NT * 16];
    static __shared__ float part[NT][256];
    const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31, st = warp & 3, group = blockIdx.x * 2 + (warp >> 2), t0 = blockIdx.y * NT;
    float acc[NT];
#pragma unroll
    for (int t = 0; t < NT; t++) {
        acc[t] = 0;
        const float *l = low + (u64)(t0 + t) * HC * LOW;
        float v = 0;
#pragma unroll
        for (int i = 0; i < HC; i++) v += l[i * LOW + threadIdx.x];
        v *= 0.25f;
        quant32(v * sigmoid(v), (signed char *)(xq + t * 64) + warp * 32, xs + t * 8 + warp, xm + t * 16 + warp * 2);
        if (blockIdx.x == 0 && threadIdx.x < HC) {
            v = 0;
#pragma unroll
            for (int i = 0; i < HC; i++) v += l[i * LOW + 256 + threadIdx.x];
            inject[(t0 + t) * HC + threadIdx.x] = v;
        }
    }
    __syncthreads();
    const u32 *w = W0 + (u64)(st * LANES + group) * tile_words<F>(1) + lane;
    block_dot<F, NT, 64>(w, (const u16 *)(w - lane + Fmt<F>::words * 32) + lane, (const uint2 *)0, xq, xs, xm, acc);
#pragma unroll
    for (int t = 0; t < NT; t++) part[t][threadIdx.x] = x[((u64)(t0 + t) * HC + st) * N + group * 32 + lane] * sigmoid(acc[t]);
    __syncthreads();
    if (st) return;
#pragma unroll
    for (int t = 0; t < NT; t++) {
        float v = 0;
#pragma unroll
        for (int i = 0; i < HC; i++) v += part[t][threadIdx.x + 32 * i];
        v *= 0.25f;
        const u64 g = (u64)(t0 + t) * (N / 32) + group;
        out[g * 32 + lane] = v;
        if (host) host[g * 32 + lane] = v;
        quant32(v, q + g * 32, s + g, m + g * 2);
    }
}

#define HC_NT(tag, F, NT)                                                                                                              \
    KERNEL hc_down##NT##_##tag(const u32 *W0, const u32 *q, const float *s, const short *m, float *low) { down<F, NT>(W0, q, s, m, low); } \
    KERNEL hc_up##NT##_##tag(const u32 *W0, const float *low, const float *x, float *inject, float *out, float *host, signed char *q,       \
                             float *s, short *m) {                                                                                      \
        up<F, NT>(W0, low, x, inject, out, host, q, s, m);                                                                                \
    }
#define HC_ALL(tag, F) HC_NT(tag, F, 1) HC_NT(tag, F, 2) HC_NT(tag, F, 4) HC_NT(tag, F, 8)
HC_ALL(q8_0, Q8_0)
HC_ALL(q3_k, Q3_K)
HC_ALL(q4_k, Q4_K)
HC_ALL(q5_k, Q5_K)
