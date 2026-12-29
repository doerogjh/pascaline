// Dot products between one 256-value weight block and int8 activations.
//
// Weights are stored for Pascal, not as in the file. 32 rows form a tile. Inside a tile, word j of block b of
// all 32 rows is one 128-byte line, so a warp in which every lane owns one row reads whole lines.
// A tile is: for every block `words` lines, then for every block 32 FP16 scales (formats with an odd half word).
// The size is the same as in the file. `kernels::pack` writes this layout.
//
// Activations are quantized in groups of 32: q holds the int8 values, s one scale per group, m the sums of
// 16 neighbouring values (needed for formats with a minimum or an offset). Kernels copy them to shared memory
// first: all lanes of a warp need the same value, and global loads are not cached here (docs/TROUBLESHOOTING.md).
#pragma once
#include "common.cuh"
#include "grids.cuh"

enum { Q4_0 = 2, Q5_0 = 6, IQ4_NL = 20, Q2_0 = 42, Q8_0 = 8, Q2_K = 10, Q3_K = 11, Q4_K = 12, Q5_K = 13, Q6_K = 14, IQ2_XXS = 16, IQ2_XS = 17, IQ3_XXS = 18, IQ3_S = 21, IQ2_S = 22, IQ4_XS = 23, IQ1_M = 29, IQ3_W = 1000 };

// bytes per block, how many whole words of it are stored as lines, and the size of its codebook in shared memory (8 bytes each)
template <int F> struct Fmt;
template <> struct Fmt<Q8_0> { enum { bytes = 272, words = 68, grid = 0 }; };
template <> struct Fmt<Q2_K> { enum { bytes = 84, words = 21, grid = 0 }; };
template <> struct Fmt<Q3_K> { enum { bytes = 110, words = 27, grid = 0 }; };
template <> struct Fmt<Q4_K> { enum { bytes = 144, words = 36, grid = 0 }; };
template <> struct Fmt<Q5_K> { enum { bytes = 176, words = 44, grid = 0 }; };
template <> struct Fmt<Q6_K> { enum { bytes = 210, words = 52, grid = 0 }; };
template <> struct Fmt<IQ2_XS> { enum { bytes = 74, words = 18, grid = 512 }; };
template <> struct Fmt<IQ2_S> { enum { bytes = 82, words = 20, grid = 1024 }; };
template <> struct Fmt<IQ2_XXS> { enum { bytes = 66, words = 16, grid = 256 }; };
template <> struct Fmt<IQ3_XXS> { enum { bytes = 98, words = 24, grid = 128 }; };
template <> struct Fmt<IQ3_S> { enum { bytes = 110, words = 27, grid = 256 }; };
template <> struct Fmt<IQ1_M> { enum { bytes = 56, words = 14, grid = 512 }; };
template <> struct Fmt<IQ4_XS> { enum { bytes = 136, words = 34, grid = 64 }; };

// Eight blocks of 32 values, or four of 64, joined: first the values, then the FP16 scales. `kernels::pack` sorts the high bits of
// Q5_0 like those of Q5_K and the values of Q2_0 like those of Q2_K.
template <> struct Fmt<Q4_0> { enum { bytes = 144, words = 36, grid = 0 }; };
template <> struct Fmt<Q5_0> { enum { bytes = 176, words = 44, grid = 0 }; };
template <> struct Fmt<IQ4_NL> { enum { bytes = 144, words = 36, grid = 64 }; };
template <> struct Fmt<Q2_0> { enum { bytes = 72, words = 18, grid = 0 }; };

template <> struct Fmt<IQ3_W> { enum { bytes = 134, words = 33, grid = 0 }; };

template <int F> DEV int tile_words(int nb) { return nb * 8 * Fmt<F>::bytes; }

// The codebook, for IQ2 unpacked to eight bytes of 8, 25 or 43 per entry. 256 threads fill it once per block.
template <int F> DEV void load_grid(uint2 *grid) {
    if constexpr (F == IQ3_XXS || F == IQ3_S || F == IQ1_M || F == IQ4_XS || F == IQ4_NL) {
        const uint2 *src = (const uint2 *)(F == IQ3_XXS ? (const void *)iq3xxs_grid : F == IQ3_S ? (const void *)iq3s_grid : F == IQ1_M ? (const void *)iq1m_grid : (const void *)iq4_pairs);
#pragma unroll
        for (int i = threadIdx.x; i < Fmt<F>::grid; i += 256) grid[i] = src[i];
    } else if constexpr (Fmt<F>::grid != 0) {
        const u32 *src = (const u32 *)(F == IQ2_XXS ? iq2xxs_grid : F == IQ2_XS ? iq2xs_grid : iq2s_grid);
#pragma unroll
        for (int i = threadIdx.x; i < Fmt<F>::grid / 2; i += 256) {
            const u32 two = src[i];
#pragma unroll
            for (int k = 0; k < 2; k++) {
                u32 o[2];
#pragma unroll
                for (int j = 0; j < 2; j++) {
                    u32 e = (two >> (16 * k + 8 * j)) & 0xFF;
                    e = (e | e << 12) & 0x000F000F;
                    e = (e | e << 6) & 0x03030303;
                    o[j] = 0x08080808 + (e | e << 4) + ((e >> 1) & 0x01010101); // 0,1,2 -> 8,25,43
                }
                grid[2 * i + k] = make_uint2(o[0], o[1]);
            }
        }
    }
}

// Copies the activations of `nb` blocks to shared memory. 256 threads.
DEV void load_act(const u32 *q, const float *s, const short *m, u32 *xq, float *xs, short *xm, int nb) {
    for (int i = threadIdx.x; i < 64 * nb; i += 256) xq[i] = q[i];
    for (int i = threadIdx.x; i < 8 * nb; i += 256) {
        xs[i] = s[i];
        ((u32 *)xm)[i] = ((const u32 *)m)[i];
    }
}

DEV float half(u32 bits) {
    float f;
    asm("cvt.f32.f16 %0, %1;" : "=f"(f) : "h"((u16)bits));
    return f;
}

// Four bytes with the sign of those whose bit is set in `m` changed; none of them may be zero.
DEV u32 negate(u32 v, u32 m) {
    m = m + (m << 7);
    m = (m + (m << 14)) & 0x01010101; // one bit per negative value
    return (v ^ ((m << 8) - m)) + m;
}
// The eighth sign makes their number even.
DEV u32 even(u32 s) { return s | (__popc(s) & 1) << 7; }

#define BYTE(w, i) (((w) >> (8 * (i))) & 0xFF)
#define W(j) (w[32 * (j)])

// acc[t] += block . x[t]. `w`: this lane's first word of the block, `odd`: its FP16 scale for formats that store it apart.
// Token t finds its activations at xq[t * NQ + ..], xs[t * NQ / 8 + ..], xm[t * NQ / 4 + ..], all in shared memory.
template <int F, int NT, int NQ> DEV void block_dot(const u32 *w, const u16 *odd, const uint2 *grid, const u32 *xq, const float *xs, const short *xm, float *acc) {
    constexpr int NS = NQ / 8, NM = NQ / 4;
    if constexpr (F == Q4_K || F == Q5_K) {
        const u32 head = W(0), a0 = W(1), b0 = W(2), c0 = W(3);
        const float d = half(head), dm = half(head >> 16);
        // 6-bit scales and minimums as bytes
        const u32 sc[2] = {a0 & 0x3F3F3F3F, (c0 & 0x0F0F0F0F) | ((a0 & 0xC0C0C0C0) >> 2)};
        const u32 mn[2] = {b0 & 0x3F3F3F3F, ((c0 >> 4) & 0x0F0F0F0F) | ((b0 & 0xC0C0C0C0) >> 2)};
        u32 h[8];
        if constexpr (F == Q5_K)
#pragma unroll
            for (int k = 0; k < 8; k++) h[k] = W(4 + k);
#pragma unroll
        for (int j = 0; j < 4; j++) {
            int lo[NT], hi[NT];
#pragma unroll
            for (int t = 0; t < NT; t++) lo[t] = hi[t] = 0;
#pragma unroll
            for (int k = 0; k < 8; k++) {
                const u32 v = W((F == Q4_K ? 4 : 12) + 8 * j + k);
                u32 a = v & 0x0F0F0F0F, b = (v >> 4) & 0x0F0F0F0F;
                if constexpr (F == Q5_K) {
                    a |= ((h[k] >> (2 * j)) & 0x01010101) << 4;
                    b |= ((h[k] >> (2 * j + 1)) & 0x01010101) << 4;
                }
#pragma unroll
                for (int t = 0; t < NT; t++) {
                    lo[t] = dp4a(a, xq[t * NQ + 16 * j + k], lo[t]);
                    hi[t] = dp4a(b, xq[t * NQ + 16 * j + 8 + k], hi[t]);
                }
            }
            const float s0 = d * BYTE(sc[j >> 1], 2 * (j & 1)), s1 = d * BYTE(sc[j >> 1], 2 * (j & 1) + 1);
            const float m0 = dm * BYTE(mn[j >> 1], 2 * (j & 1)), m1 = dm * BYTE(mn[j >> 1], 2 * (j & 1) + 1);
#pragma unroll
            for (int t = 0; t < NT; t++) {
                const short *m = xm + t * NM + 4 * j;
                acc[t] += xs[t * NS + 2 * j] * (s0 * lo[t] - m0 * (m[0] + m[1])) + xs[t * NS + 2 * j + 1] * (s1 * hi[t] - m1 * (m[2] + m[3]));
            }
        }
    } else if constexpr (F == Q2_K || F == Q3_K || F == Q6_K) {
        float d, dm = 0;
        u32 sw[4]; // the packed scales
        constexpr int first = F == Q2_K ? 0 : F == Q3_K ? 24 : 48;
#pragma unroll
        for (int i = 0; i < (F == Q3_K ? 3 : 4); i++) sw[i] = W(first + i);
        if constexpr (F == Q2_K) {
            const u32 v = W(20);
            d = half(v), dm = half(v >> 16);
        } else d = half(*odd);
        u32 hm[8];
        if constexpr (F == Q3_K)
#pragma unroll
            for (int k = 0; k < 8; k++) hm[k] = W(k);
#pragma unroll
        for (int n = 0; n < 2; n++) {
#pragma unroll
            for (int g = 0; g < 2; g++) {
                // four groups of 16 values share these words; one group after the other needs the fewest registers
                u32 a[4], b[4], h[4];
#pragma unroll
                for (int k = 0; k < 4; k++) {
                    const int j = 4 * g + k;
                    if constexpr (F == Q6_K) a[k] = W(16 * n + j), b[k] = W(16 * n + 8 + j), h[k] = W(32 + 8 * n + j);
                    else a[k] = W((F == Q3_K ? 8 : 4) + 8 * n + j);
                }
#pragma unroll
                for (int p = 0; p < 4; p++) {
                    const int i = 8 * n + 2 * p + g;
                    int s[NT];
#pragma unroll
                    for (int t = 0; t < NT; t++) s[t] = 0;
#pragma unroll
                    for (int k = 0; k < 4; k++) {
                        u32 v;
                        if constexpr (F == Q6_K) v = (((p & 1 ? b[k] : a[k]) >> (p & 2 ? 4 : 0)) & 0x0F0F0F0F) | (((h[k] >> (2 * p)) & 0x03030303) << 4);
                        else v = (a[k] >> (2 * p)) & 0x03030303;
                        if constexpr (F == Q3_K) v |= ((hm[4 * g + k] >> (4 * n + p)) & 0x01010101) << 2;
#pragma unroll
                        for (int t = 0; t < NT; t++) s[t] = dp4a(v, xq[t * NQ + 32 * n + 8 * p + 4 * g + k], s[t]);
                    }
                    float sc;
                    int off = 0;
                    float mn = 0;
                    if constexpr (F == Q6_K) {
                        sc = d * (signed char)BYTE(sw[i >> 2], i & 3);
                        off = 32;
                    } else if constexpr (F == Q3_K) {
                        const u32 lo = (sw[(i & 7) >> 2] >> (8 * (i & 3) + (i < 8 ? 0 : 4))) & 15, hi = (sw[2] >> (8 * (i & 3) + 2 * (i >> 2))) & 3;
                        sc = d * ((int)(lo | hi << 4) - 32);
                        off = 4;
                    } else {
                        const u32 b = BYTE(sw[i >> 2], i & 3);
                        sc = d * (b & 15);
                        mn = dm * (b >> 4);
                    }
#pragma unroll
                    for (int t = 0; t < NT; t++) {
                        const int m = xm[t * NM + i];
                        float r = sc * (s[t] - off * m);
                        if constexpr (F == Q2_K) r -= mn * m;
                        acc[t] += xs[t * NS + 4 * n + p] * r;
                    }
                }
            }
        }
    } else if constexpr (F == IQ2_XXS || F == IQ2_XS || F == IQ2_S) {
        const float d = half(*odd) * 0.125f;
#pragma unroll
        for (int b = 0; b < 8; b++) {
            // eight groups of 32 values; four codebook entries of eight values each
            u32 id[4], sg[4];
            if constexpr (F == IQ2_XS) {
                const u32 v[2] = {W(2 * b), W(2 * b + 1)};
#pragma unroll
                for (int l = 0; l < 4; l++) {
                    const u32 q = (v[l >> 1] >> (16 * (l & 1))) & 0xFFFF;
                    id[l] = q & 511;
                    sg[l] = even(q >> 9);
                }
            } else if constexpr (F == IQ2_XXS) {
                const u32 v = W(2 * b), s = W(2 * b + 1);
#pragma unroll
                for (int l = 0; l < 4; l++) {
                    id[l] = BYTE(v, l);
                    sg[l] = even((s >> (7 * l)) & 127);
                }
            } else {
                const u32 v = W(b), s = W(8 + b), h = W(16 + (b >> 2)) >> (8 * (b & 3));
#pragma unroll
                for (int l = 0; l < 4; l++) {
                    id[l] = BYTE(v, l) | ((h >> (2 * l)) & 3) << 8;
                    sg[l] = BYTE(s, l);
                }
            }
            const u32 sc = F == IQ2_XXS ? (W(2 * b + 1) >> 28) * 17 : W((F == IQ2_XS ? 16 : 18) + (b >> 2)) >> (8 * (b & 3));
#pragma unroll
            for (int h = 0; h < 2; h++) {
                int s[NT];
#pragma unroll
                for (int t = 0; t < NT; t++) s[t] = 0;
#pragma unroll
                for (int l = 2 * h; l < 2 * h + 2; l++) {
                    const uint2 v = grid[id[l]];
#pragma unroll
                    for (int k = 0; k < 2; k++) {
                        const u32 e = negate(k ? v.y : v.x, (sg[l] >> (4 * k)) & 15);
#pragma unroll
                        for (int t = 0; t < NT; t++) s[t] = dp4a(e, xq[t * NQ + 8 * b + 2 * l + k], s[t]);
                    }
                }
                const float k = d * (2 * ((sc >> (4 * h)) & 15) + 1);
#pragma unroll
                for (int t = 0; t < NT; t++) acc[t] += xs[t * NS + b] * k * s[t];
            }
        }
    } else if constexpr (F == IQ3_W) {
        // a code n stands for 2 * n - 15
        const u32 sc = W(32);
#pragma unroll
        for (int g = 0; g < 8; g++) {
            int i[NT];
#pragma unroll
            for (int t = 0; t < NT; t++) i[t] = 0;
#pragma unroll
            for (int j = 0; j < 4; j++) {
                const u32 w4 = W(4 * g + j), lo = w4 & 0x0F0F0F0F, hi = (w4 >> 4) & 0x0F0F0F0F;
#pragma unroll
                for (int t = 0; t < NT; t++) i[t] = dp4a(hi, xq[t * NQ + 8 * g + 2 * j + 1], dp4a(lo, xq[t * NQ + 8 * g + 2 * j], i[t]));
            }
            const float s = (float)(2 * ((sc >> (4 * g)) & 15) + 1) * half(*odd);
#pragma unroll
            for (int t = 0; t < NT; t++) acc[t] += (float)(2 * i[t] - 15 * (xm[t * NM + 2 * g] + xm[t * NM + 2 * g + 1])) * xs[t * NS + g] * s;
        }
    } else if constexpr (F == IQ3_XXS || F == IQ3_S) {
        const float d = half(*odd) * (F == IQ3_XXS ? 0.25f : 1.0f);
        const u32 *entry = (const u32 *)grid;
#pragma unroll
        for (int b = 0; b < 8; b++) {
            // eight codebook entries of four values each
            const u32 v[2] = {W(2 * b), W(2 * b + 1)};
            u32 hi = 0, sg, sc;
            if constexpr (F == IQ3_XXS) sg = W(16 + b), sc = sg >> 28;
            else hi = BYTE(W(16 + (b >> 2)), b & 3), sg = W(18 + b), sc = (W(26) >> (4 * b)) & 15;
            int s[NT];
#pragma unroll
            for (int t = 0; t < NT; t++) s[t] = 0;
#pragma unroll
            for (int l = 0; l < 4; l++) {
                const u32 m = F == IQ3_XXS ? even((sg >> (7 * l)) & 127) : BYTE(sg, l);
#pragma unroll
                for (int k = 0; k < 2; k++) {
                    const int i = 2 * l + k;
                    const u32 e = negate(entry[BYTE(v[i >> 2], i & 3) | ((hi >> i) & 1) << 8], (m >> (4 * k)) & 15);
#pragma unroll
                    for (int t = 0; t < NT; t++) s[t] = dp4a(e, xq[t * NQ + 8 * b + i], s[t]);
                }
            }
            const float k = d * (2 * sc + 1);
#pragma unroll
            for (int t = 0; t < NT; t++) acc[t] += xs[t * NS + b] * k * s[t];
        }
    } else if constexpr (F == IQ1_M) {
        // 8 x value = 8 x (-1, 0 or 1) + or - 1. The FP16 scale sits in the top bits of the four scale words.
        const u32 s0 = W(12), s1 = W(13);
        const float d = half(((s0 >> 12) & 15) | ((s0 >> 24) & 0xF0) | ((s1 >> 4) & 0xF00) | ((s1 >> 16) & 0xF000)) * 0.125f;
        const u16 *entry = (const u16 *)grid;
#pragma unroll
        for (int b = 0; b < 8; b++) {
            const u32 v = W(b), h = W(8 + (b >> 1)) >> (16 * (b & 1)), sc = (b < 4 ? s0 : s1) >> (16 * ((b >> 1) & 1) + 6 * (b & 1));
#pragma unroll
            for (int g = 0; g < 2; g++) {
                int s[NT];
#pragma unroll
                for (int t = 0; t < NT; t++) s[t] = 0;
#pragma unroll
                for (int l = 2 * g; l < 2 * g + 2; l++) {
                    const u32 n = h >> (4 * l), code = entry[BYTE(v, l) | (n & 7) << 8], add = n & 8 ? 0xF7F7F7F7 : 0xF9F9F9F9; // -9 or -7
#pragma unroll
                    for (int k = 0; k < 2; k++) {
                        u32 e = (code >> (8 * k)) & 0xFF;
                        e = (e | e << 12) & 0x000F000F;
                        e = ((e | e << 6) & 0x03030303) << 3;
#pragma unroll
                        for (int t = 0; t < NT; t++) {
                            const u32 x = xq[t * NQ + 8 * b + 2 * l + k];
                            s[t] = dp4a(add, x, dp4a(e, x, s[t]));
                        }
                    }
                }
                const float k = d * (2 * ((sc >> (3 * g)) & 7) + 1);
#pragma unroll
                for (int t = 0; t < NT; t++) acc[t] += xs[t * NS + b] * k * s[t];
            }
        }
    } else if constexpr (F == IQ4_XS) {
        const u32 head = W(0), low = W(1);
        const float d = half(head);
        const u16 *pair = (const u16 *)grid;
#pragma unroll
        for (int b = 0; b < 8; b++) {
            int s[NT];
#pragma unroll
            for (int t = 0; t < NT; t++) s[t] = 0;
#pragma unroll
            for (int k = 0; k < 4; k++) {
                const u32 v = W(2 + 4 * b + k);
#pragma unroll
                for (int n = 0; n < 2; n++) {
                    u32 p = (v >> (4 * n)) & 0x0F0F0F0F;
                    p |= p >> 4;
                    const u32 e = pair[p & 0xFF] | (u32)pair[(p >> 16) & 0xFF] << 16;
#pragma unroll
                    for (int t = 0; t < NT; t++) s[t] = dp4a(e, xq[t * NQ + 8 * b + 4 * n + k], s[t]);
                }
            }
            const float k = d * ((int)(((low >> (4 * b)) & 15) | ((head >> (16 + 2 * b)) & 3) << 4) - 32);
#pragma unroll
            for (int t = 0; t < NT; t++) acc[t] += xs[t * NS + b] * k * s[t];
        }
    } else if constexpr (F == Q4_0 || F == Q5_0 || F == IQ4_NL) {
        const u16 *pair = (const u16 *)grid;
        u32 h[8];
        if constexpr (F == Q5_0)
#pragma unroll
            for (int k = 0; k < 8; k++) h[k] = W(32 + k);
#pragma unroll
        for (int b = 0; b < 8; b++) {
            int s[NT];
#pragma unroll
            for (int t = 0; t < NT; t++) s[t] = 0;
#pragma unroll
            for (int k = 0; k < 4; k++) {
                const u32 v = W(4 * b + k);
#pragma unroll
                for (int n = 0; n < 2; n++) {
                    u32 e = (v >> (4 * n)) & 0x0F0F0F0F;
                    if constexpr (F == IQ4_NL) {
                        e |= e >> 4;
                        e = pair[e & 0xFF] | (u32)pair[(e >> 16) & 0xFF] << 16;
                    } else if constexpr (F == Q5_0) e |= ((h[4 * n + k] >> b) & 0x01010101) << 4;
                    // many tokens: signed values, instead of a sum of activations for every token
                    if constexpr (NT >= 4 && F != IQ4_NL) e = (e + (F == Q4_0 ? 0x78787878 : 0x70707070)) ^ 0x80808080;
#pragma unroll
                    for (int t = 0; t < NT; t++) s[t] = dp4a(e, xq[t * NQ + 8 * b + 4 * n + k], s[t]);
                }
            }
            const float d = half(W((F == Q5_0 ? 40 : 32) + (b >> 1)) >> (16 * (b & 1)));
#pragma unroll
            for (int t = 0; t < NT; t++) {
                if constexpr (NT < 4 && F != IQ4_NL) s[t] -= (F == Q4_0 ? 8 : 16) * (xm[t * NM + 2 * b] + xm[t * NM + 2 * b + 1]);
                acc[t] += xs[t * NS + b] * d * s[t];
            }
        }
    } else if constexpr (F == Q2_0) {
#pragma unroll
        for (int g = 0; g < 2; g++) {
            u32 a[8];
#pragma unroll
            for (int k = 0; k < 8; k++) a[k] = W(8 * g + k);
#pragma unroll
            for (int p = 0; p < 4; p++) {
                const int b = 2 * p + g;
                int s[NT];
#pragma unroll
                for (int t = 0; t < NT; t++) s[t] = 0;
#pragma unroll
                for (int k = 0; k < 8; k++) {
                    const u32 e = (a[k] >> (2 * p)) & 0x03030303;
#pragma unroll
                    for (int t = 0; t < NT; t++) s[t] = dp4a(e, xq[t * NQ + 8 * b + k], s[t]);
                }
                const float d = half(W(16 + (p >> 1)) >> (16 * (p & 1)));
#pragma unroll
                for (int t = 0; t < NT; t++) acc[t] += xs[t * NS + b] * d * (s[t] - xm[t * NM + 2 * b] - xm[t * NM + 2 * b + 1]);
            }
        }
    } else { // Q8_0: eight small blocks of 32, then their eight scales
#pragma unroll
        for (int b = 0; b < 8; b++) {
            int s[NT];
#pragma unroll
            for (int t = 0; t < NT; t++) s[t] = 0;
#pragma unroll
            for (int k = 0; k < 8; k++) {
                const u32 v = W(8 * b + k);
#pragma unroll
                for (int t = 0; t < NT; t++) s[t] = dp4a(v, xq[t * NQ + 8 * b + k], s[t]);
            }
            const float d = half(W(64 + (b >> 1)) >> (16 * (b & 1)));
#pragma unroll
            for (int t = 0; t < NT; t++) acc[t] += xs[t * NS + b] * d * s[t];
        }
    }
}

#define FOR_FORMATS(X) X(q8_0, Q8_0) X(q2_k, Q2_K) X(q3_k, Q3_K) X(q4_k, Q4_K) X(q5_k, Q5_K) X(q6_k, Q6_K) X(iq2_xs, IQ2_XS) X(iq2_s, IQ2_S) \
    X(iq1_m, IQ1_M) X(iq2_xxs, IQ2_XXS) X(iq3_xxs, IQ3_XXS) X(iq3_s, IQ3_S) X(iq4_xs, IQ4_XS) X(iq3_w, IQ3_W)
// Formats that only the models of `engine::net` have.
#define MORE_FORMATS(X) X(q4_0, Q4_0) X(q5_0, Q5_0) X(iq4_nl, IQ4_NL) X(q2_0, Q2_0)
