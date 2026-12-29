// Dense matrix products: y[t * stride + row] = sum over cols of W[row][col] * x[t][col].
#include "formats.cuh"

// 256 threads, 8 warps. A warp owns one tile of 32 rows; 1 << ls warps share a tile and split its columns.
// The grid is (tiles << ls) / 8 by groups of NT tokens. Columns are taken 2048 at a time, which bounds shared memory.
template <int F, int NT> DEV void mm(const u32 *W0, const u32 *q, const float *s, const short *m, float *y, int rows, int cols, int ls, int stride) {
    constexpr int NQ = 512; // activation words per token and step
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
    for (int c = 0; c < nb; c += 8) {
        const int n = min(8, nb - c), each = n >> ls;
        if (c) __syncthreads();
#pragma unroll
        for (int t = 0; t < NT; t++) {
            const u64 at = (u64)(t0 + t) * cols + c * 256;
            load_act(q + (at >> 2), s + (at >> 5), m + (at >> 4), xq + t * NQ, xs + t * (NQ / 8), xm + t * (NQ / 4), n);
        }
        __syncthreads();
        if (on)
            for (int b = piece * each; b < (piece + 1) * each; b++)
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
        for (int t = 0; t < NT; t++) y[(u64)(t0 + t) * stride + tile * 32 + lane] = acc[t];
}

// With at most 128 registers a second block fits into every SM, which hides the latency of the memory. Q8_0 has fewer by itself.
template <int F> struct Blocks { enum { n = F == Q8_0 ? 1 : 2 }; };

#define MM(tag, F)                                                                                                                   \
    KERNEL mm1_##tag(const u32 *W0, const u32 *q, const float *s, const short *m, float *y, int rows, int cols, int ls, int stride) {               \
        mm<F, 1>(W0, q, s, m, y, rows, cols, ls, stride);                                                                                     \
    }                                                                                                                                \
    KERNEL mm2_##tag(const u32 *W0, const u32 *q, const float *s, const short *m, float *y, int rows, int cols, int ls, int stride) {               \
        mm<F, 2>(W0, q, s, m, y, rows, cols, ls, stride);                                                                                     \
    }                                                                                                                                \
    KERNEL mm3_##tag(const u32 *W0, const u32 *q, const float *s, const short *m, float *y, int rows, int cols, int ls, int stride) {               \
        mm<F, 3>(W0, q, s, m, y, rows, cols, ls, stride);                                                                                     \
    }                                                                                                                                \
    extern "C" __global__ __launch_bounds__(256, Blocks<F>::n) void mm4_##tag(const u32 *W0, const u32 *q, const float *s, const short *m, float *y, int rows, int cols, int ls, int stride) {               \
        mm<F, 4>(W0, q, s, m, y, rows, cols, ls, stride);                                                                                     \
    }                                                                                                                                \
    extern "C" __global__ __launch_bounds__(256, Blocks<F>::n) void mm8_##tag(const u32 *W0, const u32 *q, const float *s, const short *m, float *y, int rows, int cols, int ls, int stride) {               \
        mm<F, 8>(W0, q, s, m, y, rows, cols, ls, stride);                                                                                     \
    }
FOR_FORMATS(MM)
