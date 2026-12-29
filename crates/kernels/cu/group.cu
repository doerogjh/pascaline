// The routed experts of a long batch. One expert serves up to 8 tokens here, so its weights are read once for all of them.
// A lookup is one of the 8 experts of a token: number `token * 8 + k`.
#include "formats.cuh"

struct Group {
    const u32 *e;    // the expert
    u16 lookup[8];   // which lookups it serves, NT of them
};

// Like `gate_up`: h[lookup][r] = silu(gate[r] . x) * (up[r] . x) as int8. The input row is lookup >> shift: 3, or 0 for the
// shared expert. A block does `rounds` times 4 tiles with one copy of its inputs. Grid (ff / 128 / rounds, groups).
template <int F, int NT> DEV void gate_up_n(const Group *groups, const u32 *q, const float *s, const short *m, signed char *hq, float *hs, short *hm, int ff, int cols, int rounds, int shift) {
    constexpr int NQ = 512;
    static __shared__ u32 xq[NT * NQ];
    static __shared__ float xs[NT * NQ / 8];
    static __shared__ short xm[NT * NQ / 4];
    static __shared__ uint2 grid[Fmt<F>::grid + 1];
    static __shared__ float part[NT][256];
    const Group *G = groups + blockIdx.y;
    const int nb = cols >> 8, up = threadIdx.x >> 7, warp = (threadIdx.x >> 5) & 3, lane = threadIdx.x & 31;
    load_grid<F>(grid);
#pragma unroll
    for (int t = 0; t < NT; t++) {
        const u64 at = (u64)(G->lookup[t] >> shift) * cols;
        load_act(q + (at >> 2), s + (at >> 5), m + (at >> 4), xq + t * NQ, xs + t * (NQ / 8), xm + t * (NQ / 4), nb);
    }
    __syncthreads();
    for (int r = 0; r < rounds; r++) {
        const int tile = (blockIdx.x * rounds + r) * 4 + warp;
        const u32 *w = G->e + (u64)(up * (ff >> 5) + tile) * tile_words<F>(nb) + lane;
        const u16 *odd = (const u16 *)(w - lane + nb * Fmt<F>::words * 32) + lane;
        float a[NT];
#pragma unroll
        for (int t = 0; t < NT; t++) a[t] = 0;
        for (int b = 0; b < nb; b++) block_dot<F, NT, NQ>(w + b * (Fmt<F>::words * 32), odd + b * 32, grid, xq + 64 * b, xs + 8 * b, xm + 16 * b, a);
#pragma unroll
        for (int t = 0; t < NT; t++) part[t][threadIdx.x] = a[t];
        __syncthreads();
        if (!up)
            for (int t = 0; t < NT; t++) {
                const float g = a[t], u = part[t][threadIdx.x + 128];
                const u64 c = (u64)G->lookup[t] * (ff >> 5) + tile;
                quant32(g / (1.0f + expf(-g)) * u, hq + c * 32, hs + c, hm + c * 2);
            }
        __syncthreads();
    }
}

// parts[lookup][r] = down[r] . h. The matrix starts `start` words into the expert. A warp does
// `rounds` tiles, one after the other. Grid (cols / 256 / rounds, groups). ff is 512.
template <int F, int NT> DEV void down_n(const Group *groups, const u32 *q, const float *s, const short *m, float *parts, int ff, int cols, int start, int rounds) {
    constexpr int NQ = 128;
    static __shared__ u32 xq[NT * NQ];
    static __shared__ float xs[NT * NQ / 8];
    static __shared__ short xm[NT * NQ / 4];
    static __shared__ uint2 grid[Fmt<F>::grid + 1];
    const Group *G = groups + blockIdx.y;
    const int nb = ff >> 8, lane = threadIdx.x & 31;
    load_grid<F>(grid);
#pragma unroll
    for (int t = 0; t < NT; t++) {
        const u64 at = (u64)G->lookup[t] * ff;
        load_act(q + (at >> 2), s + (at >> 5), m + (at >> 4), xq + t * NQ, xs + t * (NQ / 8), xm + t * (NQ / 4), nb);
    }
    __syncthreads();
    for (int r = 0; r < rounds; r++) {
        const int tile = (blockIdx.x * rounds + r) * 8 + (threadIdx.x >> 5);
        const u32 *w = G->e + start + tile * tile_words<F>(nb) + lane;
        const u16 *odd = (const u16 *)(w - lane + nb * Fmt<F>::words * 32) + lane;
        float a[NT];
#pragma unroll
        for (int t = 0; t < NT; t++) a[t] = 0;
        for (int b = 0; b < nb; b++) block_dot<F, NT, NQ>(w + b * (Fmt<F>::words * 32), odd + b * 32, grid, xq + 64 * b, xs + 8 * b, xm + 16 * b, a);
#pragma unroll
        for (int t = 0; t < NT; t++) parts[(u64)G->lookup[t] * cols + tile * 32 + lane] = a[t];
    }
}

#define PAIR(tag, F, NT)                                                                                                                 \
    KERNEL gate_up##NT##_##tag(const Group *groups, const u32 *q, const float *s, const short *m, signed char *hq, float *hs, short *hm,  \
                               int ff, int cols, int rounds, int shift) {                                                                 \
        gate_up_n<F, NT>(groups, q, s, m, hq, hs, hm, ff, cols, rounds, shift);                                                               \
    }                                                                                                                                    \
    KERNEL down##NT##_##tag(const Group *groups, const u32 *q, const float *s, const short *m, float *parts, int ff, int cols, int start, int rounds) { \
        down_n<F, NT>(groups, q, s, m, parts, ff, cols, start, rounds);                                                                                 \
    }
#define GROUP(tag, F) PAIR(tag, F, 1) PAIR(tag, F, 2) PAIR(tag, F, 4) PAIR(tag, F, 8)
FOR_FORMATS(GROUP)

// y[t] = sum over the lookups of token t that ran here of weight * parts. Grid (cols / 256, tokens).
KERNEL group_sum(const float *parts, const float *wt, const u8 *here, float *y, int cols) {
    const int r = blockIdx.x * 256 + threadIdx.x, t = blockIdx.y;
    float v = 0;
#pragma unroll
    for (int k = 0; k < 8; k++)
        if (here[t * 8 + k]) v += wt[t * 8 + k] * parts[(u64)(t * 8 + k) * cols + r];
    y[(u64)t * cols + r] = v;
}
