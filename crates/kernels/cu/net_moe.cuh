// Routed experts for `engine::net`: like moe.cu and group.cu, for any number of experts per token up to 8, any width up to 3072 and all curves.
// An expert is one contiguous piece of memory: gate tiles (not with relu^2), up tiles, down tiles. `ff` and `cols` are whole blocks of 256.
// A lookup is one of the experts of a token: number `token * per + k`.
#pragma once
#include "formats.cuh"

enum { RELU2 = 2 }; // see `net.cu`; it has no gate
DEV float bend(int curve, float g, float u) {
    if (curve == 0) return g / (1.0f + expf(-g)) * u;
    if (curve == 1) return 0.5f * g * (1.0f + tanhf(0.79788456080286541643f * g * (1.0f + 0.044715f * g * g))) * u;
    return g > 0 ? g * g : 0;
}

// The hidden values of every lookup as int8. `where` has the address of each expert, or 0: then the CPU computes it.
// 256 threads. With a gate warps 0..3 take it and 4..7 the same rows of up, else all take rows of up. 1 << ls warps split the columns
// of a tile. Grid ((ff / 32 << ls) / (4 or 8), tokens * per).
template <int F> DEV void net_up(const u64 *where, const u8 *ids, const u32 *q, const float *s, const short *m, signed char *hq, float *hs, short *hm, int ff, int cols, int ls, int per,
                                 int curve) {
    constexpr int NQ = 768;
    static __shared__ u32 xq[NQ];
    static __shared__ float xs[NQ / 8];
    static __shared__ short xm[NQ / 4];
    static __shared__ uint2 grid[Fmt<F>::grid + 1];
    static __shared__ float part[256];
    const int wide = curve == RELU2 ? 8 : 4, warp = threadIdx.x >> 5, lane = threadIdx.x & 31, up = warp >= wide, w0 = warp & (wide - 1);
    const int nb = cols >> 8, t = blockIdx.y / per, piece = w0 & ((1 << ls) - 1), tile = (blockIdx.x * wide + w0) >> ls;
    const u32 *e = (const u32 *)where[ids[blockIdx.y]];
    if (!e || nb > NQ / 64) return; // `net_down` skips it too
    load_grid<F>(grid);
    load_act(q + t * (cols >> 2), s + t * (cols >> 5), m + t * (cols >> 4), xq, xs, xm, nb);
    __syncthreads();
    const u32 *w = e + (u64)(up * (ff >> 5) + tile) * tile_words<F>(nb) + lane;
    const u16 *odd = (const u16 *)(w - lane + nb * Fmt<F>::words * 32) + lane;
    float a[1] = {0};
    const int b1 = (nb * (piece + 1)) >> ls;
    for (int b = (nb * piece) >> ls; b < b1; b++) block_dot<F, 1, NQ>(w + b * (Fmt<F>::words * 32), odd + b * 32, grid, xq + 64 * b, xs + 8 * b, xm + 16 * b, a);
    part[threadIdx.x] = a[0];
    __syncthreads();
    if (up || piece) return;
    float g = a[0], u = wide == 4 ? part[threadIdx.x + 128] : 0;
    for (int i = 1; i < 1 << ls; i++) {
        g += part[threadIdx.x + 32 * i];
        if (wide == 4) u += part[threadIdx.x + 128 + 32 * i];
    }
    const u64 c = (u64)blockIdx.y * (ff >> 5) + tile;
    quant32(bend(curve, g, u), hq + c * 32, hs + c, hm + c * 2);
}

// y[t][r] = sum over the experts of token t of weight * down[r] . h. 256 threads: warp k takes expert k, all take the same rows.
// The matrix starts `start` words into the expert. Grid (cols / 32, tokens).
template <int F> DEV void net_down(const u64 *where, const u8 *ids, const float *wt, const u32 *q, const float *s, const short *m, float *y, int ff, int cols, int start, int per) {
    constexpr int NQ = 4096; // 8 experts of 2048 values
    static __shared__ u32 xq[NQ];
    static __shared__ float xs[NQ / 8];
    static __shared__ short xm[NQ / 4];
    static __shared__ uint2 grid[Fmt<F>::grid + 1];
    static __shared__ float part[256];
    const int k = threadIdx.x >> 5, lane = threadIdx.x & 31, nb = ff >> 8, i = blockIdx.y * per + k, tile = blockIdx.x;
    if (nb * per > NQ / 64) return;
    load_grid<F>(grid);
    const u64 at = (u64)blockIdx.y * per * ff;
    load_act(q + (at >> 2), s + (at >> 5), m + (at >> 4), xq, xs, xm, per * nb);
    __syncthreads();
    const u32 *e = k < per ? (const u32 *)where[ids[i]] : 0;
    float a[1] = {0};
    if (e) {
        const u32 *w = e + start + (u64)tile * tile_words<F>(nb) + lane;
        const u16 *odd = (const u16 *)(w - lane + nb * Fmt<F>::words * 32) + lane;
        for (int b = 0; b < nb; b++) {
            const int c = k * nb + b;
            block_dot<F, 1, NQ>(w + b * (Fmt<F>::words * 32), odd + b * 32, grid, xq + 64 * c, xs + 8 * c, xm + 16 * c, a);
        }
        a[0] *= wt[i];
    }
    part[threadIdx.x] = a[0];
    __syncthreads();
    if (k) return;
    float r = 0;
    for (int j = 0; j < per; j++) r += part[lane + 32 * j];
    y[(u64)blockIdx.y * cols + tile * 32 + lane] = r;
}

// The same for long batches: one expert serves up to 8 lookups, so its weights are read once for all of them.
struct Group {
    const u32 *e;
    u16 lookup[8];
};

// A block does `rounds` times 4 or 8 tiles with one copy of its inputs. Grid (ff / 32 / (4 or 8) / rounds rounded up, groups).
template <int F, int NT> DEV void net_up_n(const Group *groups, const u32 *q, const float *s, const short *m, signed char *hq, float *hs, short *hm, int ff, int cols, int rounds, int per,
                                           int curve) {
    constexpr int NQ = 768;
    static __shared__ u32 xq[NT * NQ];
    static __shared__ float xs[NT * NQ / 8];
    static __shared__ short xm[NT * NQ / 4];
    static __shared__ uint2 grid[Fmt<F>::grid + 1];
    static __shared__ float part[NT][128];
    const Group *G = groups + blockIdx.y;
    const int wide = curve == RELU2 ? 8 : 4, warp = threadIdx.x >> 5, lane = threadIdx.x & 31, up = warp >= wide, w0 = warp & (wide - 1), nb = cols >> 8;
    if (nb > NQ / 64) return;
    load_grid<F>(grid);
#pragma unroll
    for (int t = 0; t < NT; t++) {
        const u64 at = (u64)(G->lookup[t] / per) * cols;
        load_act(q + (at >> 2), s + (at >> 5), m + (at >> 4), xq + t * NQ, xs + t * (NQ / 8), xm + t * (NQ / 4), nb);
    }
    __syncthreads();
    for (int r = 0; r < rounds; r++) {
        const int tile = (blockIdx.x * rounds + r) * wide + w0;
        if (tile >= ff >> 5) break; // so do the partners: ff is a multiple of 8 tiles
        const u32 *w = G->e + (u64)(up * (ff >> 5) + tile) * tile_words<F>(nb) + lane;
        const u16 *odd = (const u16 *)(w - lane + nb * Fmt<F>::words * 32) + lane;
        float a[NT];
#pragma unroll
        for (int t = 0; t < NT; t++) a[t] = 0;
        for (int b = 0; b < nb; b++) block_dot<F, NT, NQ>(w + b * (Fmt<F>::words * 32), odd + b * 32, grid, xq + 64 * b, xs + 8 * b, xm + 16 * b, a);
        if (up)
#pragma unroll
            for (int t = 0; t < NT; t++) part[t][threadIdx.x - 128] = a[t];
        __syncthreads();
        if (!up)
            for (int t = 0; t < NT; t++) {
                const u64 c = (u64)G->lookup[t] * (ff >> 5) + tile;
                quant32(bend(curve, a[t], wide == 4 ? part[t][threadIdx.x] : 0), hq + c * 32, hs + c, hm + c * 2);
            }
        __syncthreads();
    }
}

// parts[lookup][r] = down[r] . h. A warp does `rounds` tiles, one after the other. Grid (cols / 256 / rounds rounded up, groups).
template <int F, int NT> DEV void net_down_n(const Group *groups, const u32 *q, const float *s, const short *m, float *parts, int ff, int cols, int start, int rounds) {
    constexpr int NQ = 512;
    static __shared__ u32 xq[NT * NQ];
    static __shared__ float xs[NT * NQ / 8];
    static __shared__ short xm[NT * NQ / 4];
    static __shared__ uint2 grid[Fmt<F>::grid + 1];
    const Group *G = groups + blockIdx.y;
    const int nb = ff >> 8, lane = threadIdx.x & 31;
    if (nb > NQ / 64) return;
    load_grid<F>(grid);
#pragma unroll
    for (int t = 0; t < NT; t++) {
        const u64 at = (u64)G->lookup[t] * ff;
        load_act(q + (at >> 2), s + (at >> 5), m + (at >> 4), xq + t * NQ, xs + t * (NQ / 8), xm + t * (NQ / 4), nb);
    }
    __syncthreads();
    for (int r = 0; r < rounds; r++) {
        const int tile = (blockIdx.x * rounds + r) * 8 + (threadIdx.x >> 5);
        if (tile >= cols >> 5) break;
        const u32 *w = G->e + start + (u64)tile * tile_words<F>(nb) + lane;
        const u16 *odd = (const u16 *)(w - lane + nb * Fmt<F>::words * 32) + lane;
        float a[NT];
#pragma unroll
        for (int t = 0; t < NT; t++) a[t] = 0;
        for (int b = 0; b < nb; b++) block_dot<F, NT, NQ>(w + b * (Fmt<F>::words * 32), odd + b * 32, grid, xq + 64 * b, xs + 8 * b, xm + 16 * b, a);
#pragma unroll
        for (int t = 0; t < NT; t++) parts[(u64)G->lookup[t] * cols + tile * 32 + lane] = a[t];
    }
}

#define NET_PAIR(tag, F, NT)                                                                                                                        \
    KERNEL net_up##NT##_##tag(const Group *groups, const u32 *q, const float *s, const short *m, signed char *hq, float *hs, short *hm, int ff,      \
                              int cols, int rounds, int per, int curve) {                                                                            \
        net_up_n<F, NT>(groups, q, s, m, hq, hs, hm, ff, cols, rounds, per, curve);                                                                  \
    }                                                                                                                                               \
    KERNEL net_down##NT##_##tag(const Group *groups, const u32 *q, const float *s, const short *m, float *parts, int ff, int cols, int start,        \
                                int rounds) {                                                                                                        \
        net_down_n<F, NT>(groups, q, s, m, parts, ff, cols, start, rounds);                                                                          \
    }
#define NET_MOE(tag, F)                                                                                                                             \
    KERNEL net_up_##tag(const u64 *where, const u8 *ids, const u32 *q, const float *s, const short *m, signed char *hq, float *hs, short *hm,        \
                        int ff, int cols, int ls, int per, int curve) {                                                                              \
        net_up<F>(where, ids, q, s, m, hq, hs, hm, ff, cols, ls, per, curve);                                                                        \
    }                                                                                                                                               \
    KERNEL net_down_##tag(const u64 *where, const u8 *ids, const float *wt, const u32 *q, const float *s, const short *m, float *y, int ff,          \
                          int cols, int start, int per) {                                                                                            \
        net_down<F>(where, ids, wt, q, s, m, y, ff, cols, start, per);                                                                               \
    }                                                                                                                                               \
    NET_PAIR(tag, F, 1) NET_PAIR(tag, F, 2) NET_PAIR(tag, F, 4) NET_PAIR(tag, F, 8)
