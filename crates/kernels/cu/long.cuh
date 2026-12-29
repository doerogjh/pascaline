// `mm` for a long batch. There are enough tokens to keep the GPU busy, so no tile is split; a block copies its activations to shared
// memory once and uses them for as many tiles as possible, because that copy costs as much as the products of a few tiles.
#pragma once
#include "formats.cuh"

// `block_dot` for Q4_K and Q5_K, one half of the values after the other: half as many sums are alive, which leaves registers for the rest.
template <int F, int NT, int NQ> DEV void nibble_dot(const u32 *w, const u32 *xq, const float *xs, const short *xm, float *acc) {
    const u32 head = W(0), a0 = W(1), b0 = W(2), c0 = W(3);
    const float d = half(head), dm = half(head >> 16);
    const u32 sc[2] = {a0 & 0x3F3F3F3F, (c0 & 0x0F0F0F0F) | ((a0 & 0xC0C0C0C0) >> 2)};
    const u32 mn[2] = {b0 & 0x3F3F3F3F, ((c0 >> 4) & 0x0F0F0F0F) | ((b0 & 0xC0C0C0C0) >> 2)};
#pragma unroll
    for (int j = 0; j < 4; j++) {
        u32 v[8], h[8];
#pragma unroll
        for (int k = 0; k < 8; k++) {
            v[k] = W((F == Q4_K ? 4 : 12) + 8 * j + k);
            if constexpr (F == Q5_K) h[k] = W(4 + k) >> (2 * j);
        }
#pragma unroll
        for (int g = 0; g < 2; g++) {
            int s[NT];
#pragma unroll
            for (int t = 0; t < NT; t++) s[t] = 0;
#pragma unroll
            for (int k = 0; k < 8; k++) {
                u32 e = (v[k] >> (4 * g)) & 0x0F0F0F0F;
                if constexpr (F == Q5_K) e |= ((h[k] >> g) & 0x01010101) << 4;
#pragma unroll
                for (int t = 0; t < NT; t++) s[t] = dp4a(e, xq[t * (NQ) + 16 * j + 8 * g + k], s[t]);
            }
            const float a = d * BYTE(sc[j >> 1], 2 * (j & 1) + g), b = dm * BYTE(mn[j >> 1], 2 * (j & 1) + g);
#pragma unroll
            for (int t = 0; t < NT; t++) {
                const short *m = xm + t * (NQ / 4) + 4 * j + 2 * g;
                acc[t] += xs[t * (NQ / 8) + 2 * j + g] * (a * s[t] - b * (m[0] + m[1]));
            }
        }
    }
}

// 256 threads, 8 warps, a warp owns one tile of 32 rows after another. MANY: the matrix has more than 2048
// columns; they are taken 2048 at a time, and `rounds` is 1. Two kernels, because one for both needs more registers than there are.
// Grid (tiles / 8 / rounds, tokens / 8), both rounded up.
template <int F, bool MANY> DEV void mm_long(const u32 *W0, const u32 *q, const float *s, const short *m, float *y, int rows, int cols, int rounds, int stride) {
    constexpr int NT = 8, NQ = 512;
    static __shared__ u32 xq[NT * NQ];
    static __shared__ float xs[NT * NQ / 8];
    static __shared__ short xm[NT * NQ / 4];
    static __shared__ uint2 grid[Fmt<F>::grid + 1];
    const int lane = threadIdx.x & 31, nb = cols >> 8, t0 = blockIdx.y * NT;
    float acc[NT];
#pragma unroll
    for (int t = 0; t < NT; t++) acc[t] = 0;
    load_grid<F>(grid);
    for (int c = 0; c < (MANY ? nb : 1); c += 8) {
        const int n = MANY ? min(8, nb - c) : nb;
        if (c) __syncthreads();
#pragma unroll
        for (int t = 0; t < NT; t++) {
            const u64 at = (u64)(t0 + t) * cols + c * 256;
            load_act(q + (at >> 2), s + (at >> 5), m + (at >> 4), xq + t * NQ, xs + t * (NQ / 8), xm + t * (NQ / 4), n);
        }
        __syncthreads();
#pragma unroll 1
        for (int r = 0; r < (MANY ? 1 : rounds); r++) {
            const int tile = (MANY ? blockIdx.x : blockIdx.x * rounds + r) * 8 + (threadIdx.x >> 5);
            if (tile * 32 >= rows) break;
            if (!MANY)
#pragma unroll
                for (int t = 0; t < NT; t++) acc[t] = 0;
            const u32 *w = W0 + (u64)tile * tile_words<F>(nb) + lane;
            const u16 *odd = (const u16 *)(w - lane + nb * Fmt<F>::words * 32) + lane;
#pragma unroll 1
            for (int b = 0; b < n; b++) {
                const u32 *v = w + (c + b) * (Fmt<F>::words * 32);
                if constexpr (F == Q4_K || F == Q5_K) nibble_dot<F, NT, NQ>(v, xq + 64 * b, xs + 8 * b, xm + 16 * b, acc);
                else block_dot<F, NT, NQ>(v, odd + (c + b) * 32, grid, xq + 64 * b, xs + 8 * b, xm + 16 * b, acc);
            }
            if (MANY && c + n < nb) break;
#pragma unroll
            for (int t = 0; t < NT; t++) y[(u64)(t0 + t) * stride + tile * 32 + lane] = acc[t];
        }
    }
}

#define LONG_ONE(name, F, MANY)                                                                                                             \
    extern "C" __global__ __launch_bounds__(256, F == Q8_0 || F == Q5_0 ? 1 : 2) void name(const u32 *W0, const u32 *q, const float *s, const short *m, float *y, \
                                                                     int rows, int cols, int rounds, int stride) {                          \
        mm_long<F, MANY>(W0, q, s, m, y, rows, cols, rounds, stride);                                                                         \
    }
#define LONG(tag, F) LONG_ONE(mm_long_##tag, F, false) LONG_ONE(mm_long_many_##tag, F, true)
