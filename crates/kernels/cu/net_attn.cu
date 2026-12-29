// Attention for any number of heads and channels, with an int8 cache. The cache grows by blocks of 256 positions; a block has, for
// one layer, [kv head][position][DK keys], [kv head][position][DV values] and the scales of both, one per 64 channels.
// EXACT keeps keys as FP16 and queries as FP32: Qwen2 adds up to 400 to some channels of its keys, and int8 would lose the rest.
#include "common.cuh"

DEV float reduce(float v, bool mx) { // all threads of a block, at most 512
    static __shared__ float r[16];
    const int warps = blockDim.x >> 5;
#pragma unroll
    for (int o = 16; o; o >>= 1) {
        const float u = __shfl_xor_sync(~0u, v, o);
        v = mx ? fmaxf(v, u) : v + u;
    }
    if ((threadIdx.x & 31) == 0) r[threadIdx.x >> 5] = v;
    __syncthreads();
    v = r[0];
    for (int i = 1; i < warps; i++) v = mx ? fmaxf(v, r[i]) : v + r[i];
    __syncthreads();
    return v;
}

// Rotates all D channels in pairs (i, i + D / 2). `turns` holds frequency / 2pi and may be null.
template <int D> DEV float rope(float v, int pos, const float *turns) {
    static __shared__ float r[D];
    if (!turns) return v;
    r[threadIdx.x] = v;
    __syncthreads();
    const int i = threadIdx.x & (D / 2 - 1);
    const float f = turns[i], a = pos * f, rest = fmaf(pos, f, -a);
    float s, c;
    sincospif(2.0f * (a - floorf(a) + rest), &s, &c);
    v = (int)threadIdx.x < D / 2 ? r[i] * c - r[i + D / 2] * s : r[i] * s + r[i + D / 2] * c;
    __syncthreads();
    return v;
}

// int8 with one scale for 64 neighbouring channels.
DEV void store(float v, signed char *q, float *s, float scale) {
    static __shared__ float r[16];
    float a = fabsf(v);
#pragma unroll
    for (int o = 16; o; o >>= 1) a = fmaxf(a, __shfl_xor_sync(~0u, a, o));
    if ((threadIdx.x & 31) == 0) r[threadIdx.x >> 5] = a;
    __syncthreads();
    const int g = threadIdx.x >> 6;
    a = fmaxf(r[2 * g], r[2 * g + 1]);
    __syncthreads();
    q[threadIdx.x] = a > 0 ? iround(v * (127.0f / a)) : 0;
    if ((threadIdx.x & 63) == 0) s[g] = a * (scale / 127.0f);
}

DEV float half(u32 bits) {
    float f;
    asm("cvt.f32.f16 %0, %1;" : "=f"(f) : "h"((u16)bits));
    return f;
}

DEV u16 to_half(float v) {
    u16 h;
    asm("cvt.rn.f16.f32 %0, %1;" : "=h"(h) : "f"(v));
    return h;
}

// RMS norm over D channels, with weights unless `w` is null.
template <int D> DEV float norm(float v, const float *w, float eps) {
    v *= rsqrtf(reduce(v * v, false) / D + eps);
    return w ? v * w[threadIdx.x] : v;
}

// Queries. A row of x has [head][D] values from its start on. `bias` may be null. `flags` 1: RMS norm with the weights `w`.
// `orig` > 0: the scale grows with every `orig` positions (Ministral 3). Grid (heads, tokens). D threads.
template <int D, bool EXACT>
DEV void queries(const float *x, const float *bias, const float *w, const float *turns, signed char *q, float *s, int heads, int pos, int stride, float eps,
                 float scale, int orig, int flags) {
    const u64 i = (u64)blockIdx.y * heads + blockIdx.x;
    const int p = pos + blockIdx.y;
    float v = x[(u64)blockIdx.y * stride + blockIdx.x * D + threadIdx.x];
    if (bias) v += bias[blockIdx.x * D + threadIdx.x];
    if (flags & 1) v = norm<D>(v, w, eps);
    if (orig > 0 && p >= orig) scale *= 1.0f + 0.1f * logf((float)(p / orig + 1));
    v = rope<D>(v, p, turns);
    if (EXACT) ((float *)q)[i * D + threadIdx.x] = v * scale;
    else store(v, q + i * D, s + i * (D / 64), scale);
}

// Keys and values of new tokens go straight into the cache. EXACT 0: both int8, 1: keys FP16, 2: both FP16. `flags` 1: norm of the keys, 2: norm of the values without weights.
// `ring`: blocks of the cache, used in turn. Grid (kv heads, tokens). D threads.
template <int D, int EXACT>
DEV void keys(const float *k, const float *v, const float *kb, const float *vb, const float *w, const float *turns, char *cache, u64 block, int ring, int heads,
              int pos, int stride, float eps, int flags) {
    const int p = pos + blockIdx.y, h = blockIdx.x;
    const u64 i = (u64)blockIdx.y * stride + h * D + threadIdx.x;
    char *c = cache + (u64)((p >> 8) % ring) * block;
    const int row = h * 256 + (p & 255), all = heads * 256;
    const int DK = EXACT ? 2 * D : D, DV = EXACT == 2 ? 2 * D : D; // bytes
    signed char *K = (signed char *)c + (u64)row * DK, *V = (signed char *)c + (u64)all * DK + (u64)row * DV;
    float *S = (float *)(c + (u64)all * (DK + DV));
    float a = k[i], b = v[i];
    if (kb) a += kb[h * D + threadIdx.x];
    if (vb) b += vb[h * D + threadIdx.x];
    if (flags & 1) a = norm<D>(a, w, eps);
    a = rope<D>(a, p, turns);
    if (EXACT) ((u16 *)K)[threadIdx.x] = to_half(a);
    else store(a, K, S + row * (D / 64), 1.0f);
    if (flags & 2) b = norm<D>(b, 0, eps);
    if (EXACT == 2) ((u16 *)V)[threadIdx.x] = to_half(b);
    else store(b, V, S + (all + row) * (D / 64), 1.0f);
}

#define ROWS(name, D, EXACT)                                                                                                                              \
    KERNEL net_q_##name(const float *x, const float *bias, const float *w, const float *turns, signed char *q, float *s, int heads, int pos,      \
                     int stride, float eps, float scale, int orig, int flags) {                                                              \
        queries<D, (EXACT) != 0>(x, bias, w, turns, q, s, heads, pos, stride, eps, scale, orig, flags);                                                      \
    }                                                                                                                                        \
    KERNEL net_kv_##name(const float *k, const float *v, const float *kb, const float *vb, const float *w, const float *turns, char *cache,       \
                      u64 block, int ring, int heads, int pos, int stride, float eps, int flags) {                                           \
        keys<D, EXACT>(k, v, kb, vb, w, turns, cache, block, ring, heads, pos, stride, eps, flags);                                                   \
    }
ROWS(128, 128, 0)
ROWS(256, 256, 0)
ROWS(512, 512, 0)
ROWS(128e, 128, 1)
ROWS(256e, 256, 1)
ROWS(512e, 512, 1)
ROWS(256f, 256, 2)
ROWS(512f, 512, 2)

// One segment of the past for up to G queries that share a key/value head: `per` heads of G / per neighbouring tokens. Every key
// and value is read from VRAM once for all of them. The softmax runs online: `mx` is the best score so far, and the sums are
// rescaled when it grows. part = [t][head][segment]{max, sum, DV values}. A token sees the last `window` positions with itself.
// Values are the first DV channels of the keys if SAME (DeepSeek's latent cache).
// Grid (segments, groups of heads, token groups). 256 threads.
template <int DK, int DV, int G, bool SAME, int EXACT>
DEV void net_tile(const u32 *Q, const float *QS, const char *cache, u64 block, int ring, float *part, int heads, int kvs, int per, int tokens, int pos, int seg, int window) {
    enum { FV = EXACT == 2, WK = EXACT ? DK / 2 : DK / 4, WQ = EXACT ? DK : DK / 4, WV = DV / 4, GK = DK / 64, GV = DV / 64, SUBS = 256 / WV, AHEAD = 8 };
    static __shared__ u32 q[G][WQ];
    static __shared__ float qs[G][GK], p[G][256], r[G][8], mx[G], sum[G], fs[G];
    const int i = threadIdx.x, w = i & (WV - 1), sub = i / WV, warp = i >> 5, h0 = blockIdx.y * per, kv = h0 / (heads / kvs);
    const int wide = G / per, t0 = blockIdx.z * wide, here = min(wide, tokens - t0), used = here * per;
    // the row of query j in q, qs and part
    #define ROW(j) ((u64)(t0 + (j) / per) * heads + h0 + (j) % per)
    for (int n = i; n < G * WQ; n += 256) q[n / WQ][n % WQ] = n / WQ < used ? Q[ROW(n / WQ) * WQ + n % WQ] : 0;
    if (!EXACT && i < G * GK) qs[i / GK][i % GK] = i / GK < used ? QS[ROW(i / GK) * GK + i % GK] : 0;
    if (i < G) mx[i] = -1e30f, sum[i] = 0;
    __syncthreads();
    const int now = pos + t0, first = max(0, pos + 1 - window) & ~255;
    const int n0 = first + blockIdx.x * seg, n1 = min(n0 + seg, now + here), all = kvs * 256;
    float a[G][4];
#pragma unroll
    for (int j = 0; j < G; j++)
#pragma unroll
        for (int d = 0; d < 4; d++) a[j][d] = 0;
    for (int c = n0; c < n1; c += 256) {
        const char *base = cache + (u64)((c >> 8) % ring) * block;
        const u32 *K = (const u32 *)base + (u64)(kv * 256) * WK, *V = SAME ? K : (const u32 *)base + (u64)all * WK + (u64)(kv * 256) * (WV << FV);
        const float *KS = (const float *)(base + (u64)all * (SAME ? DK : 4 * WK + DV)) + kv * 256 * GK, *VS = SAME ? KS : KS + all * GK;
        constexpr int VW = SAME ? WK : WV, VG = SAME ? GK : GV;
        float s[G];
#pragma unroll
        for (int j = 0; j < G; j++) s[j] = -1e30f;
        // queries lo..hi see position c + i
        const int d = c + i - now, lo = max(0, d) * per, hi = d + window >= here ? used : (d + window) * per;
        if (c + i < n1 && lo < hi) {
            const uint4 *k = (const uint4 *)(K + i * WK);
#pragma unroll
            for (int j = 0; j < G; j++) s[j] = 0;
            if (EXACT)
#pragma unroll 16
                for (int n = 0; n < WK / 4; n++) {
                    const uint4 v = k[n];
                    const float f[8] = {half(v.x), half(v.x >> 16), half(v.y), half(v.y >> 16), half(v.z), half(v.z >> 16), half(v.w), half(v.w >> 16)};
#pragma unroll
                    for (int j = 0; j < G; j++) {
                        const float4 a = *(const float4 *)&q[j][8 * n], b = *(const float4 *)&q[j][8 * n + 4];
                        s[j] = fmaf(f[3], a.w, fmaf(f[2], a.z, fmaf(f[1], a.y, fmaf(f[0], a.x, s[j]))));
                        s[j] = fmaf(f[7], b.w, fmaf(f[6], b.z, fmaf(f[5], b.y, fmaf(f[4], b.x, s[j]))));
                    }
                }
            else
#pragma unroll
            for (int g = 0; g < GK; g++) {
                int e[G];
#pragma unroll
                for (int j = 0; j < G; j++) e[j] = 0;
#pragma unroll
                for (int n = 0; n < 4; n++) {
                    const uint4 v = k[4 * g + n];
#pragma unroll
                    for (int j = 0; j < G; j++) {
                        const uint4 u = *(const uint4 *)&q[j][16 * g + 4 * n];
                        e[j] = dp4a(v.w, u.w, dp4a(v.z, u.z, dp4a(v.y, u.y, dp4a(v.x, u.x, e[j]))));
                    }
                }
                const float f = KS[i * GK + g];
#pragma unroll
                for (int j = 0; j < G; j++) s[j] += qs[j][g] * f * e[j];
            }
#pragma unroll
            for (int j = 0; j < G; j++)
                if (j < lo || j >= hi) s[j] = -1e30f;
        }
#pragma unroll
        for (int j = 0; j < G; j++) {
            float m = s[j];
#pragma unroll
            for (int o = 16; o; o >>= 1) m = fmaxf(m, __shfl_xor_sync(~0u, m, o));
            if ((i & 31) == 0) r[j][warp] = m;
        }
        __syncthreads();
        if (i < G) {
            float m = r[i][0];
#pragma unroll
            for (int n = 1; n < 8; n++) m = fmaxf(m, r[i][n]);
            m = fmaxf(mx[i], m);
            fs[i] = expf(mx[i] - m), mx[i] = m;
        }
        __syncthreads();
#pragma unroll
        for (int j = 0; j < G; j++) {
            float e = s[j] > -1e29f ? expf(s[j] - mx[j]) : 0.0f;
            p[j][i] = e;
#pragma unroll
            for (int o = 16; o; o >>= 1) e = sum_xor(e, o);
            if ((i & 31) == 0) r[j][warp] = e;
        }
        __syncthreads();
        if (i < G) {
            float v = r[i][0];
#pragma unroll
            for (int n = 1; n < 8; n++) v += r[i][n];
            sum[i] = sum[i] * fs[i] + v;
        }
#pragma unroll
        for (int j = 0; j < G; j++) {
            const float f = fs[j];
#pragma unroll
            for (int e = 0; e < 4; e++) a[j][e] *= f;
        }
        const int last = min(255, n1 - 1 - c);
        for (int n = sub; n <= last; n += SUBS * AHEAD) {
            // several reads under way at once: waiting for one after the other would take most of the time
            u32 v[AHEAD];
            uint2 h[AHEAD];
            float f[AHEAD];
#pragma unroll
            for (int e = 0; e < AHEAD; e++) {
                // past the end the weights are 0, but the address has to exist
                const int at = min(n + SUBS * e, last);
                if (FV) h[e] = ((const uint2 *)V)[at * WV + w];
                else v[e] = V[at * VW + w], f[e] = VS[at * VG + (w >> 4)];
            }
#pragma unroll
            for (int e = 0; e < AHEAD; e++) {
                float b[4];
                if (FV) b[0] = half(h[e].x), b[1] = half(h[e].x >> 16), b[2] = half(h[e].y), b[3] = half(h[e].y >> 16);
                else
#pragma unroll
                    for (int z = 0; z < 4; z++) b[z] = f[e] * (signed char)(v[e] >> (8 * z));
                if (n + SUBS * e <= last)
#pragma unroll
                    for (int j = 0; j < G; j++) {
                        const float k = p[j][n + SUBS * e];
#pragma unroll
                        for (int z = 0; z < 4; z++) a[j][z] += k * b[z];
                    }
            }
        }
        __syncthreads();
    }
    // `p` is free now: one result at a time in pieces of 256 threads
    float *acc = (float *)p; // [G / 4 results][SUBS][DV] fits, because SUBS * DV is 1024
#pragma unroll
    for (int c = 0; c < 4; c++) {
#pragma unroll
        for (int j = 0; j < G / 4; j++)
#pragma unroll
            for (int z = 0; z < 4; z++) acc[j * 1024 + sub * DV + w * 4 + z] = a[c * (G / 4) + j][z];
        __syncthreads();
#pragma unroll
        for (int j = 0; j < G / 4; j++) {
            const int n = c * (G / 4) + j;
            if (n < used) {
                float *o = part + (ROW(n) * gridDim.x + blockIdx.x) * (DV + 2);
                if (i == 0) o[0] = mx[n], o[1] = sum[n];
                for (int z = i; z < DV; z += 256) {
                    float v = 0;
#pragma unroll
                    for (int u = 0; u < SUBS; u++) v += acc[j * 1024 + u * DV + z];
                    o[2 + z] = v;
                }
            }
        }
        __syncthreads();
    }
    #undef ROW
}

#define TILE(name, DK, DV, G, SAME, EXACT)                                                                                                           \
    KERNEL name(const u32 *Q, const float *QS, const char *cache, u64 block, int ring, float *part, int heads, int kvs, int per, int tokens, \
                int pos, int seg, int window) {                                                                                               \
        net_tile<DK, DV, G, SAME, EXACT>(Q, QS, cache, block, ring, part, heads, kvs, per, tokens, pos, seg, window);                                \
    }
TILE(net_tile4_128, 128, 128, 4, false, false)
TILE(net_tile8_128, 128, 128, 8, false, false)
TILE(net_tile16_128, 128, 128, 16, false, false)
TILE(net_tile4_256, 256, 256, 4, false, false)
TILE(net_tile8_256, 256, 256, 8, false, false)
TILE(net_tile16_256, 256, 256, 16, false, false)
TILE(net_tile4_512, 512, 512, 4, false, false)
TILE(net_tile8_512, 512, 512, 8, false, false)
TILE(net_tile16_512, 512, 512, 16, false, false)
TILE(net_tile4_576, 576, 512, 4, true, false)
TILE(net_tile8_576, 576, 512, 8, true, false)
TILE(net_tile4_128e, 128, 128, 4, false, true)
TILE(net_tile8_128e, 128, 128, 8, false, true)
TILE(net_tile16_128e, 128, 128, 16, false, true)
TILE(net_tile4_256e, 256, 256, 4, false, true)
TILE(net_tile8_256e, 256, 256, 8, false, true)
TILE(net_tile16_256e, 256, 256, 16, false, true)
// the queries of 16 heads would not fit into shared memory
TILE(net_tile4_512e, 512, 512, 4, false, true)
TILE(net_tile8_512e, 512, 512, 8, false, true)
TILE(net_tile4_256f, 256, 256, 4, false, 2)
TILE(net_tile8_256f, 256, 256, 8, false, 2)
TILE(net_tile16_256f, 256, 256, 16, false, 2)
TILE(net_tile4_512f, 512, 512, 4, false, 2)
TILE(net_tile8_512f, 512, 512, 8, false, 2)

// Joins the segments, applies the output gate if there is one ([head][DV] values per row of x), and writes int8.
// Grid (heads, tokens). DV threads.
template <int DV> DEV void merge(const float *part, const float *x, signed char *q, float *qs, short *qm, int heads, int segs, int stride) {
    const u64 i = (u64)blockIdx.y * heads + blockIdx.x;
    const float *p = part + i * segs * (DV + 2);
    float m = -1e30f, s = 0, v = 0;
    for (int g = 0; g < segs; g++)
        if (p[g * (DV + 2) + 1] > 0) m = fmaxf(m, p[g * (DV + 2)]);
    for (int g = 0; g < segs; g++)
        if (p[g * (DV + 2) + 1] > 0) {
            const float e = expf(p[g * (DV + 2)] - m);
            s += e * p[g * (DV + 2) + 1];
            v += e * p[g * (DV + 2) + 2 + threadIdx.x];
        }
    v /= s;
    if (x) v /= 1.0f + expf(-x[(u64)blockIdx.y * stride + blockIdx.x * DV + threadIdx.x]);
    const u64 c = i * (DV / 32) + (threadIdx.x >> 5);
    quant32(v, q + c * 32, qs + c, qm + c * 2);
}
KERNEL net_merge_128(const float *part, const float *x, signed char *q, float *qs, short *qm, int heads, int segs, int stride) { merge<128>(part, x, q, qs, qm, heads, segs, stride); }
KERNEL net_merge_256(const float *part, const float *x, signed char *q, float *qs, short *qm, int heads, int segs, int stride) { merge<256>(part, x, q, qs, qm, heads, segs, stride); }
KERNEL net_merge_512(const float *part, const float *x, signed char *q, float *qs, short *qm, int heads, int segs, int stride) { merge<512>(part, x, q, qs, qm, heads, segs, stride); }

// DeepSeek's latent attention. All heads share one row of 576 channels per position: 512 from which both the keys' and the values' parts of a
// head follow by a matrix, and 64 that rotate, as pairs of neighbours. Instead of the keys the queries go through that matrix, and the sums
// of the rows become values afterwards. W is FP16, [head][128 rows for keys, 128 for values][512].
enum { LATENT = 512, TURN = 64, WIDE = LATENT + TURN, PLAIN = 128 };

DEV void turn2(float &a, float &b, int pos, float f) {
    const float v = pos * f, rest = fmaf(pos, f, -v);
    float s, c;
    sincospif(2.0f * (v - floorf(v) + rest), &s, &c);
    const float r = a * c - b * s;
    b = a * s + b * c, a = r;
}

// int8 with one scale for the 64 channels of this warp: a and b are channels lane and lane + 32.
DEV void store2(float a, float b, signed char *q, float *s, float scale) {
    const int l = threadIdx.x & 31;
    float m = fmaxf(fabsf(a), fabsf(b));
#pragma unroll
    for (int o = 16; o; o >>= 1) m = fmaxf(m, __shfl_xor_sync(~0u, m, o));
    const float f = m > 0 ? 127.0f / m : 0;
    q[l] = iround(a * f), q[l + 32] = iround(b * f);
    if (l == 0) *s = m * (scale / 127.0f);
}

// The rows of new tokens go into the cache: a block has [position][576] and the scales [position][9]. One block of 288 threads per token.
KERNEL net_kv_576(const float *x, const float *w, const float *turns, char *cache, u64 block, int ring, int pos, int stride, float eps) {
    static __shared__ float r[9];
    const int g = threadIdx.x >> 5, l = threadIdx.x & 31, p = pos + blockIdx.x;
    x += (u64)blockIdx.x * stride + g * 64;
    float a, b;
    if (g < 8) {
        a = x[l], b = x[l + 32];
        float s = a * a + b * b;
#pragma unroll
        for (int o = 16; o; o >>= 1) s = sum_xor(s, o);
        if (l == 0) r[g] = s;
    }
    __syncthreads();
    if (g < 8) {
        float s = 0;
#pragma unroll
        for (int i = 0; i < 8; i++) s += r[i];
        s = rsqrtf(s / LATENT + eps);
        a *= s * w[g * 64 + l], b *= s * w[g * 64 + l + 32];
    } else {
        // here a lane has the pair (2 l, 2 l + 1)
        a = x[2 * l], b = x[2 * l + 1];
        turn2(a, b, p, turns[l]);
    }
    char *c = cache + (u64)((p >> 8) % ring) * block;
    store2(a, b, (signed char *)c + (p & 255) * WIDE + g * 64, (float *)(c + 256 * WIDE) + (p & 255) * 9 + g, 1.0f);
}

// A row of x has [head][128 that meet the keys' part, 64 that rotate]. Grid (heads, tokens / 8 rounded up). 256 threads.
KERNEL net_q_576(const float *x, const u16 *W, const float *turns, signed char *q, float *s, int heads, int pos, int stride, int tokens, float scale) {
    static __shared__ float in[8][PLAIN], v[8][LATENT];
    const int i = threadIdx.x, h = blockIdx.x, t0 = blockIdx.y * 8, n = min(8, tokens - t0);
    for (int j = i; j < 8 * PLAIN; j += 256) in[j / PLAIN][j % PLAIN] = j / PLAIN < n ? x[(u64)(t0 + j / PLAIN) * stride + h * (PLAIN + TURN) + j % PLAIN] : 0;
    __syncthreads();
    W += (u64)h * 2 * PLAIN * LATENT;
    float a[8][2];
#pragma unroll
    for (int t = 0; t < 8; t++) a[t][0] = a[t][1] = 0;
    for (int r = 0; r < PLAIN; r++)
#pragma unroll
        for (int k = 0; k < 2; k++) {
            const float f = half(W[r * LATENT + k * 256 + i]);
#pragma unroll
            for (int t = 0; t < 8; t++) a[t][k] = fmaf(f, in[t][r], a[t][k]);
        }
#pragma unroll
    for (int t = 0; t < 8; t++) v[t][i] = a[t][0], v[t][256 + i] = a[t][1];
    __syncthreads();
    // a warp makes 64 channels at a time
    const int l = i & 31;
    for (int j = i >> 5; j < n * 9; j += 8) {
        const int t = j / 9, g = j % 9;
        const u64 row = (u64)(t0 + t) * heads + h;
        float c, d;
        if (g < 8) c = v[t][g * 64 + l], d = v[t][g * 64 + l + 32];
        else {
            const float *y = x + (u64)(t0 + t) * stride + h * (PLAIN + TURN) + PLAIN;
            c = y[2 * l], d = y[2 * l + 1];
            turn2(c, d, pos + t0 + t, turns[l]);
        }
        store2(c, d, q + row * WIDE + g * 64, s + row * 9 + g, scale);
    }
}

// Joins the segments and makes the 128 values of a head from the 512 sums, as int8. Grid (heads, tokens / 8 rounded up). 256 threads.
KERNEL net_merge_576(const float *part, const u16 *W, signed char *q, float *qs, short *qm, int heads, int segs, int tokens) {
    static __shared__ float in[8][LATENT];
    const int i = threadIdx.x, h = blockIdx.x, t0 = blockIdx.y * 8, n = min(8, tokens - t0), l = i & 31;
#pragma unroll
    for (int t = 0; t < 8; t++) {
        const float *p = part + ((u64)(t0 + t) * heads + h) * segs * (LATENT + 2);
        float m = -1e30f, s = 0, a = 0, b = 0;
        if (t < n) {
            for (int g = 0; g < segs; g++)
                if (p[g * (LATENT + 2) + 1] > 0) m = fmaxf(m, p[g * (LATENT + 2)]);
            for (int g = 0; g < segs; g++) {
                const float *o = p + g * (LATENT + 2);
                if (o[1] > 0) {
                    const float e = expf(o[0] - m);
                    s += e * o[1], a += e * o[2 + i], b += e * o[2 + 256 + i];
                }
            }
            a /= s, b /= s;
        }
        in[t][i] = a, in[t][256 + i] = b;
    }
    __syncthreads();
    W += ((u64)h * 2 + 1) * PLAIN * LATENT;
    // a warp makes 16 values, one after the other; then lane k has value k / 2
    float v[8];
#pragma unroll
    for (int t = 0; t < 8; t++) v[t] = 0;
    for (int r = 0; r < 16; r++) {
        const u16 *w = W + ((i >> 5) * 16 + r) * LATENT;
        float a[8];
#pragma unroll
        for (int t = 0; t < 8; t++) a[t] = 0;
#pragma unroll
        for (int j = 0; j < LATENT; j += 32) {
            const float f = half(w[j + l]);
#pragma unroll
            for (int t = 0; t < 8; t++) a[t] = fmaf(f, in[t][j + l], a[t]);
        }
#pragma unroll
        for (int t = 0; t < 8; t++) {
#pragma unroll
            for (int o = 16; o; o >>= 1) a[t] = sum_xor(a[t], o);
            if (l == r) v[t] = a[t];
        }
    }
    __syncthreads();
#pragma unroll
    for (int t = 0; t < 8; t++)
        if (l < 16) in[t][(i >> 5) * 16 + l] = v[t];
    __syncthreads();
    for (int j = i >> 5; j < n * (PLAIN / 32); j += 8) {
        const int t = j / (PLAIN / 32), g = j % (PLAIN / 32);
        const u64 c = ((u64)(t0 + t) * heads + h) * (PLAIN / 32) + g;
        quant32(in[t][g * 32 + l], q + c * 32, qs + c, qm + c * 2);
    }
}
