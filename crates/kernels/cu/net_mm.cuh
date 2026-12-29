// `mm` of mm.cu for matrices of any width: the columns of a tile are split as evenly as their number allows, and few tokens take more
// columns at a time, so that fewer splits are uneven.
#pragma once
#include "formats.cuh"

// 256 threads, 8 warps. A warp owns one tile of 32 rows; 1 << ls warps share a tile and split its columns.
// Grid ((tiles << ls) / 8, groups of NT tokens), rounded up. Tokens from `tokens` on do not exist.
template <int F, int NT> DEV void net_mm(const u32 *W0, const u32 *q, const float *s, const short *m, float *y, int rows, int cols, int ls, int stride, int tokens) {
    constexpr int CH = NT == 8 ? 8 : NT == 4 ? 16 : 32, NQ = CH * 64; // blocks and activation words per token and step
    static __shared__ u32 xq[NT * NQ];
    static __shared__ float xs[NT * NQ / 8];
    static __shared__ short xm[NT * NQ / 4];
    static __shared__ uint2 grid[Fmt<F>::grid + 1];
    static __shared__ float part[NT][256];
    const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
    const int piece = warp & ((1 << ls) - 1), tile = (blockIdx.x * 8 + warp) >> ls;
    const int nb = cols >> 8, t0 = blockIdx.y * NT;
    const bool on = tile * 32 < rows;
    const u32 *w = W0 + (u64)tile * tile_words<F>(nb) + lane;
    const u16 *odd = (const u16 *)(w - lane + nb * Fmt<F>::words * 32) + lane;
    float acc[NT];
#pragma unroll
    for (int t = 0; t < NT; t++) acc[t] = 0;
    load_grid<F>(grid);
    for (int c = 0; c < nb; c += CH) {
        const int n = min(CH, nb - c), b1 = (n * (piece + 1)) >> ls;
        if (c) __syncthreads();
#pragma unroll
        for (int t = 0; t < NT; t++) {
            if (t0 + t >= tokens) break;
            const u64 at = (u64)(t0 + t) * cols + c * 256;
            load_act(q + (at >> 2), s + (at >> 5), m + (at >> 4), xq + t * NQ, xs + t * (NQ / 8), xm + t * (NQ / 4), n);
        }
        __syncthreads();
        if (on)
#pragma unroll 1
            for (int b = (n * piece) >> ls; b < b1; b++)
                block_dot<F, NT, NQ>(w + (c + b) * (Fmt<F>::words * 32), odd + (c + b) * 32, grid, xq + 64 * b, xs + 8 * b, xm + 16 * b, acc);
    }
    if (ls) {
#pragma unroll
        for (int t = 0; t < NT; t++) part[t][threadIdx.x] = acc[t];
        __syncthreads();
        if (piece) return;
        for (int o = 1; o < 1 << ls; o++)
#pragma unroll
            for (int t = 0; t < NT; t++) acc[t] += part[t][threadIdx.x + 32 * o];
    }
    if (on)
#pragma unroll
        for (int t = 0; t < NT; t++)
            if (t0 + t < tokens) y[(u64)(t0 + t) * stride + tile * 32 + lane] = acc[t];
}

#define NET_ONE(name, F, NT)                                                                                                                 \
    extern "C" __global__ __launch_bounds__(256, F == Q8_0 || NT == 8 ? 1 : 2) void name(const u32 *W0, const u32 *q, const float *s, const short *m,    \
                                                                      float *y, int rows, int cols, int ls, int stride, int tokens) {        \
        net_mm<F, NT>(W0, q, s, m, y, rows, cols, ls, stride, tokens);                                                                       \
    }
#define NET_MM(tag, F) NET_ONE(net1_##tag, F, 1) NET_ONE(net2_##tag, F, 2) NET_ONE(net4_##tag, F, 4) NET_ONE(net8_##tag, F, 8)
