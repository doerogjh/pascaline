// The product of a matrix of any width with a long batch.
//
// Two things limit it, neither of them the arithmetic. Reading the weights from VRAM: neighbouring blocks do the same tiles for other
// tokens at the same time, so all but one find them in the L2 cache. And shared memory, which gives a lane 4 bytes a clock at best: a lane
// owns a row in each of two tiles, so every word of the activations is used twice.
#pragma once
#include "formats.cuh"

// One scale for 32 values, or for 16.
template <int F> struct Wide { enum { yes = !(F == Q2_K || F == Q3_K || F == Q6_K || F == IQ2_XXS || F == IQ2_XS || F == IQ2_S || F == IQ1_M) }; };

// Piece u of a block is half h of group b. The order keeps pieces together that share words.
template <int F> DEV void piece(int u, int &b, int &h) {
    if constexpr (F == Q2_K || F == Q3_K || F == Q6_K) b = 4 * (u >> 3) + (u & 3), h = (u >> 2) & 1;
    else if constexpr (F == Q2_0) b = 2 * ((u >> 1) & 3) + (u >> 3), h = u & 1;
    else b = u >> 1, h = u & 1;
}

// The 16 values of half h of group b as bytes; offsets that all blocks share are already taken off.
template <int F> DEV void unpack(const u32 *w, const uint2 *grid, int b, int h, u32 *e) {
#define FOR4 _Pragma("unroll") for (int k = 0; k < 4; k++)
    if constexpr (F == Q4_K || F == Q5_K) {
        FOR4 {
            e[k] = (W((F == Q4_K ? 4 : 12) + 8 * (b >> 1) + 4 * h + k) >> (4 * (b & 1))) & 0x0F0F0F0F;
            if constexpr (F == Q5_K) e[k] |= ((W(4 + 4 * h + k) >> b) & 0x01010101) << 4;
        }
    } else if constexpr (F == Q6_K) {
        const int n = b >> 2, p = b & 3;
        FOR4 e[k] = ((W(16 * n + 8 * (p & 1) + 4 * h + k) >> (p & 2 ? 4 : 0)) & 0x0F0F0F0F) | (((W(32 + 8 * n + 4 * h + k) >> (2 * p)) & 0x03030303) << 4);
        FOR4 e[k] = (e[k] + 0x60606060) ^ 0x80808080; // - 32
    } else if constexpr (F == Q2_K || F == Q3_K) {
        const int n = b >> 2, p = b & 3;
        FOR4 {
            e[k] = (W((F == Q3_K ? 8 : 4) + 8 * n + 4 * h + k) >> (2 * p)) & 0x03030303;
            if constexpr (F == Q3_K) e[k] = ((e[k] | ((W(4 * h + k) >> b) & 0x01010101) << 2) + 0x7C7C7C7C) ^ 0x80808080; // - 4
        }
    } else if constexpr (F == IQ2_XXS || F == IQ2_XS || F == IQ2_S) {
#pragma unroll
        for (int i = 0; i < 2; i++) {
            const int l = 2 * h + i;
            u32 id, sg;
            if constexpr (F == IQ2_XS) {
                const u32 q = (W(2 * b + h) >> (16 * i)) & 0xFFFF;
                id = q & 511, sg = even(q >> 9);
            } else if constexpr (F == IQ2_XXS) id = BYTE(W(2 * b), l), sg = even((W(2 * b + 1) >> (7 * l)) & 127);
            else id = BYTE(W(b), l) | ((W(16 + (b >> 2)) >> (8 * (b & 3) + 2 * l)) & 3) << 8, sg = BYTE(W(8 + b), l);
            const uint2 v = grid[id];
            e[2 * i] = negate(v.x, sg & 15), e[2 * i + 1] = negate(v.y, (sg >> 4) & 15);
        }
    } else if constexpr (F == IQ3_XXS || F == IQ3_S) {
        const u32 v = W(2 * b + h), sg = W((F == IQ3_XXS ? 16 : 18) + b), hi = F == IQ3_S ? BYTE(W(16 + (b >> 2)), b & 3) >> (4 * h) : 0;
        const u32 *entry = (const u32 *)grid;
#pragma unroll
        for (int i = 0; i < 2; i++) {
            const int l = 2 * h + i;
            const u32 m = F == IQ3_XXS ? even((sg >> (7 * l)) & 127) : BYTE(sg, l);
#pragma unroll
            for (int k = 0; k < 2; k++) e[2 * i + k] = negate(entry[BYTE(v, 2 * i + k) | ((hi >> (2 * i + k)) & 1) << 8], (m >> (4 * k)) & 15);
        }
    } else if constexpr (F == IQ1_M) {
        const u16 *entry = (const u16 *)grid;
#pragma unroll
        for (int i = 0; i < 2; i++) {
            const int l = 2 * h + i;
            const u32 n = W(8 + (b >> 1)) >> (16 * (b & 1) + 4 * l), code = entry[BYTE(W(b), l) | (n & 7) << 8], add = n & 8 ? 0x77777777 : 0x79797979; // -9 or -7
#pragma unroll
            for (int k = 0; k < 2; k++) {
                u32 v = (code >> (8 * k)) & 0xFF;
                v = (v | v << 12) & 0x000F000F;
                v = ((v | v << 6) & 0x03030303) << 3;
                e[2 * i + k] = (v + add) ^ 0x80808080;
            }
        }
    } else if constexpr (F == Q2_0) {
        FOR4 e[k] = (((W(8 * (b & 1) + 4 * h + k) >> (2 * (b >> 1))) & 0x03030303) + 0x7F7F7F7F) ^ 0x80808080; // - 1
    } else if constexpr (F == Q8_0) {
        FOR4 e[k] = W(8 * b + 4 * h + k);
    } else { // Q4_0, Q5_0, IQ4_NL, IQ4_XS
        const u16 *pair = (const u16 *)grid;
        FOR4 {
            u32 v = (W((F == IQ4_XS ? 2 : 0) + 4 * b + k) >> (4 * h)) & 0x0F0F0F0F;
            if constexpr (F == IQ4_NL || F == IQ4_XS) {
                v |= v >> 4;
                v = pair[v & 0xFF] | (u32)pair[(v >> 16) & 0xFF] << 16;
            } else {
                if constexpr (F == Q5_0) v |= ((W(32 + 4 * h + k) >> b) & 0x01010101) << 4;
                v = (v + (F == Q4_0 ? 0x78787878 : 0x70707070)) ^ 0x80808080;
            }
            e[k] = v;
        }
    }
#undef FOR4
}

// The dot product of a piece is sc * sum(e x) - mn * sum(x).
template <int F> DEV void scale_of(const u32 *w, const u16 *odd, int b, int h, float &sc, float &mn) {
    mn = 0;
    if constexpr (F == Q4_K || F == Q5_K) {
        const u32 head = W(0), a0 = W(1), b0 = W(2), c0 = W(3);
        const u32 s = b < 4 ? a0 & 0x3F3F3F3F : (c0 & 0x0F0F0F0F) | ((a0 & 0xC0C0C0C0) >> 2);
        const u32 m = b < 4 ? b0 & 0x3F3F3F3F : ((c0 >> 4) & 0x0F0F0F0F) | ((b0 & 0xC0C0C0C0) >> 2);
        sc = half(head) * BYTE(s, b & 3), mn = half(head >> 16) * BYTE(m, b & 3);
    } else if constexpr (F == Q6_K) {
        const int i = 2 * b + h;
        sc = half(*odd) * (signed char)BYTE(W(48 + (i >> 2)), i & 3);
    } else if constexpr (F == Q3_K) {
        const int i = 2 * b + h;
        const u32 lo = (W(24 + ((i & 7) >> 2)) >> (8 * (i & 3) + (i < 8 ? 0 : 4))) & 15, hi = (W(26) >> (8 * (i & 3) + 2 * (i >> 2))) & 3;
        sc = half(*odd) * ((int)(lo | hi << 4) - 32);
    } else if constexpr (F == Q2_K) {
        const int i = 2 * b + h;
        const u32 v = W(20), s = BYTE(W(i >> 2), i & 3);
        sc = half(v) * (s & 15), mn = half(v >> 16) * (s >> 4);
    } else if constexpr (F == IQ2_XXS || F == IQ2_XS || F == IQ2_S) {
        const u32 s = F == IQ2_XXS ? (W(2 * b + 1) >> 28) * 17 : W((F == IQ2_XS ? 16 : 18) + (b >> 2)) >> (8 * (b & 3));
        sc = half(*odd) * 0.125f * (2 * ((s >> (4 * h)) & 15) + 1);
    } else if constexpr (F == IQ3_XXS) sc = half(*odd) * 0.25f * (2 * (W(16 + b) >> 28) + 1);
    else if constexpr (F == IQ3_S) sc = half(*odd) * (2 * ((W(26) >> (4 * b)) & 15) + 1);
    else if constexpr (F == IQ1_M) {
        const u32 s0 = W(12), s1 = W(13), s = (b < 4 ? s0 : s1) >> (16 * ((b >> 1) & 1) + 6 * (b & 1));
        sc = half(((s0 >> 12) & 15) | ((s0 >> 24) & 0xF0) | ((s1 >> 4) & 0xF00) | ((s1 >> 16) & 0xF000)) * 0.125f * (2 * ((s >> (3 * h)) & 7) + 1);
    } else if constexpr (F == IQ4_XS) sc = half(W(0)) * ((int)(((W(1) >> (4 * b)) & 15) | ((W(0) >> (16 + 2 * b)) & 3) << 4) - 32);
    else if constexpr (F == Q2_0) sc = half(W(16 + (b >> 2)) >> (16 * ((b >> 1) & 1)));
    else sc = half(W((F == Q8_0 ? 64 : F == Q5_0 ? 40 : 32) + (b >> 1)) >> (16 * (b & 1)));
}

// 256 threads, a warp owns NR tiles. Grid (tokens / NT, tiles / 8 / NR), rounded up. Tokens from `tokens` on do not exist.
template <int F, int NR, int NT> DEV void net_long(const u32 *W0, const u32 *q, const float *s, const short *m, float *y, int rows, int cols, int tokens, int stride) {
    constexpr int CH = 8, NQ = CH * 64;
    static __shared__ __align__(16) u32 xq[NT * NQ];
    static __shared__ float xs[NT * NQ / 8];
    static __shared__ short xm[NT * NQ / 4];
    static __shared__ uint2 grid[Fmt<F>::grid ? Fmt<F>::grid : 1];
    const int lane = threadIdx.x & 31, nb = cols >> 8, t0 = blockIdx.x * NT, tile = (blockIdx.y * 8 + (threadIdx.x >> 5)) * NR;
    // an odd number of tiles: the last one is done twice
    const bool on = tile * 32 < rows, two = NR == 2 && tile * 32 + 32 < rows;
    const u32 far = two ? tile_words<F>(nb) : 0;
    const u32 *W1 = W0 + (u64)tile * tile_words<F>(nb) + lane;
    const u16 *odd1 = (const u16 *)(W1 - lane + nb * Fmt<F>::words * 32) + lane;
    float acc[NT][NR];
#pragma unroll
    for (int t = 0; t < NT * NR; t++) acc[t / NR][t % NR] = 0;
    load_grid<F>(grid);
    for (int c = 0; c < nb; c += CH) {
        const int n = min(CH, nb - c);
        if (c) __syncthreads();
        for (int t = 0; t < NT && t0 + t < tokens; t++) {
            const u64 at = (u64)(t0 + t) * cols + c * 256;
            load_act(q + (at >> 2), s + (at >> 5), m + (at >> 4), xq + t * NQ, xs + t * (NQ / 8), xm + t * (NQ / 4), n);
        }
        __syncthreads();
        if (on)
#pragma unroll 1
            for (int o = 0; o < n; o++) {
                const u32 *w = W1 + (c + o) * (Fmt<F>::words * 32);
                const u16 *odd = odd1 + (c + o) * 32;
                const u32 *a = xq + 64 * o;
                const float *as = xs + 8 * o;
                const short *am = xm + 16 * o;
                int r[NT][NR];
#pragma unroll
                for (int u = 0; u < 16; u++) {
                    int b, h;
                    piece<F>(u, b, h);
                    u32 e[NR][4];
#pragma unroll
                    for (int z = 0; z < NR; z++) unpack<F>(w + z * far, grid, b, h, e[z]);
                    const bool first = !Wide<F>::yes || !(u & 1), last = !Wide<F>::yes || u & 1;
#pragma unroll
                    for (int t = 0; t < NT; t++) {
                        const uint4 x = *(const uint4 *)(a + t * NQ + 8 * b + 4 * h);
#pragma unroll
                        for (int z = 0; z < NR; z++) r[t][z] = dp4a(e[z][3], x.w, dp4a(e[z][2], x.z, dp4a(e[z][1], x.y, dp4a(e[z][0], x.x, first ? 0 : r[t][z]))));
                    }
                    if (!last) continue;
                    float sc[NR], mn[NR];
#pragma unroll
                    for (int z = 0; z < NR; z++) scale_of<F>(w + z * far, odd + 2 * z * far, b, h, sc[z], mn[z]);
#pragma unroll
                    for (int t = 0; t < NT; t++) {
                        const float k = as[t * (NQ / 8) + b];
                        const short *i = am + t * (NQ / 4) + 2 * b;
                        constexpr bool sums = F == Q2_K || F == Q4_K || F == Q5_K;
                        const float v = !sums ? 0 : Wide<F>::yes ? i[0] + i[1] : i[h];
#pragma unroll
                        for (int z = 0; z < NR; z++) acc[t][z] += k * (sums ? sc[z] * r[t][z] - mn[z] * v : sc[z] * r[t][z]);
                    }
                }
            }
    }
    if (on)
#pragma unroll
        for (int t = 0; t < NT; t++)
            if (t0 + t < tokens) {
                float *o = y + (u64)(t0 + t) * stride + tile * 32 + lane;
                o[0] = acc[t][0];
                if (two) o[32] = acc[t][NR - 1];
            }
}

#define NET_LONG(tag, F, NR, NT, B)                                                                                                                      \
    extern "C" __global__ __launch_bounds__(256, B) void net_long_##tag(const u32 *W0, const u32 *q, const float *s, const short *m, float *y, \
                                                                        int rows, int cols, int tokens, int stride) {                         \
        net_long<F, NR, NT>(W0, q, s, m, y, rows, cols, tokens, stride);                                                                              \
    }
