// The routed experts. An expert is one contiguous piece of memory: gate tiles, up tiles, down tiles.
// `where` maps an expert id to its address in VRAM; 0 means the CPU computes it and this kernel adds nothing.
#include "formats.cuh"

// h[t][k][r] = silu(gate[r] . x) * (up[r] . x), written as int8. `per` experts per token: 8, or 1 for the
// shared expert. 256 threads: warps 0..3 take gate, 4..7 the same rows of up.
// 1 << ls warps split the 2048 columns of a tile. Grid ((ff / 32) << ls) / 4 by tokens * per.
template <int F> DEV void gate_up(const u64 *where, const u8 *ids, const u32 *q, const float *s, const short *m, signed char *hq, float *hs, short *hm, int ff, int cols, int ls, int per) {
    constexpr int NQ = 512;
    static __shared__ u32 xq[NQ];
    static __shared__ float xs[NQ / 8];
    static __shared__ short xm[NQ / 4];
    static __shared__ uint2 grid[Fmt<F>::grid + 1];
    static __shared__ float part[256];
    const int nb = cols >> 8, up = threadIdx.x >> 7, warp = (threadIdx.x >> 5) & 3, lane = threadIdx.x & 31, t = blockIdx.y / per;
    const int piece = warp & ((1 << ls) - 1), tile = (blockIdx.x * 4 + warp) >> ls;
    const u32 *e = (const u32 *)where[ids[blockIdx.y]];
    if (!e) return; // `down` skips it too
    load_grid<F>(grid);
    load_act(q + t * (cols >> 2), s + t * (cols >> 5), m + t * (cols >> 4), xq, xs, xm, nb);
    __syncthreads();
    const u32 *w = e + (u64)(up * (ff >> 5) + tile) * tile_words<F>(nb) + lane;
    const u16 *odd = (const u16 *)(w - lane + nb * Fmt<F>::words * 32) + lane;
    const int each = nb >> ls;
    float a[1] = {0};
    for (int b = piece * each; b < (piece + 1) * each; b++)
        block_dot<F, 1, NQ>(w + b * (Fmt<F>::words * 32), odd + b * 32, grid, xq + 64 * b, xs + 8 * b, xm + 16 * b, a);
    part[threadIdx.x] = a[0];
    __syncthreads();
    if (up || piece) return;
    float g = a[0], u = part[threadIdx.x + 128];
    for (int i = 1; i < 1 << ls; i++) g += part[threadIdx.x + 32 * i], u += part[threadIdx.x + 128 + 32 * i];
    const u64 c = (u64)blockIdx.y * (ff >> 5) + tile; // a tile's 32 rows are one quantization group
    quant32(g / (1.0f + expf(-g)) * u, hq + c * 32, hs + c, hm + c * 2);
}

// y[t][r] = sum over the 8 experts of weight * down[r] . h. 256 threads: warp k takes expert k, all take the same rows.
// A block does `tiles` tiles one after another. The matrix starts `start` words into the expert: its format may differ from the
// others'. Grid (cols / 32 / tiles, tokens). ff is 512.
template <int F> DEV void down(const u64 *where, const u8 *ids, const float *wt, const u32 *q, const float *s, const short *m, float *y, int ff, int cols, int tiles, int start) {
    constexpr int NQ = 1024; // 8 experts of 512 values
    static __shared__ u32 xq[NQ];
    static __shared__ float xs[NQ / 8];
    static __shared__ short xm[NQ / 4];
    static __shared__ uint2 grid[Fmt<F>::grid + 1];
    static __shared__ float part[256];
    const int k = threadIdx.x >> 5, lane = threadIdx.x & 31, i = blockIdx.y * 8 + k, nb = ff >> 8, all = 8 * nb;
    load_grid<F>(grid);
    const u64 at = (u64)blockIdx.y * 8 * ff;
    load_act(q + (at >> 2), s + (at >> 5), m + (at >> 4), xq, xs, xm, all);
    const u32 *e = (const u32 *)where[ids[i]];
    const float weight = wt[i];
    __syncthreads();
    for (int n = 0; n < tiles; n++) {
        const int tile = blockIdx.x * tiles + n;
        float a[1] = {0};
        if (e) {
            const u32 *w = e + start + tile * tile_words<F>(nb) + lane;
            const u16 *odd = (const u16 *)(w - lane + nb * Fmt<F>::words * 32) + lane;
            for (int b = 0; b < nb; b++) {
                const int c = k * nb + b;
                block_dot<F, 1, NQ>(w + b * (Fmt<F>::words * 32), odd + b * 32, grid, xq + 64 * c, xs + 8 * c, xm + 16 * c, a);
            }
        }
        part[threadIdx.x] = a[0] * weight;
        __syncthreads();
        // 32 sums of 8 parts, done by the first warp
        if (k == 0) {
            float r = 0;
#pragma unroll
            for (int j = 0; j < 8; j++) r += part[lane + 32 * j];
            y[(u64)blockIdx.y * cols + tile * 32 + lane] = r;
        }
        __syncthreads();
    }
}

#define MOE(tag, F)                                                                                                                      \
    KERNEL gate_up_##tag(const u64 *where, const u8 *ids, const u32 *q, const float *s, const short *m, signed char *hq,         \
                         float *hs, short *hm, int ff, int cols, int ls, int per) {                                                       \
        gate_up<F>(where, ids, q, s, m, hq, hs, hm, ff, cols, ls, per);                                                                                 \
    }                                                                                                                                    \
    KERNEL down_##tag(const u64 *where, const u8 *ids, const float *wt, const u32 *q, const float *s, const short *m, float *y, int ff,   \
                      int cols, int tiles, int start) {                                                                                   \
        down<F>(where, ids, wt, q, s, m, y, ff, cols, tiles, start);                                                                             \
    }
FOR_FORMATS(MOE)
