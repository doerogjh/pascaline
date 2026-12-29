// Full attention with an int8 KV cache: 256 channels per head, one scale per 64 channels.
#include "common.cuh"

enum { D = 256, ROT = 32, PICKS = 512, ID = 128, IH = 4, AHEAD = 8 };

DEV float reduce256(float v, bool mx) { // 256 threads per block
    static __shared__ float r[8];
#pragma unroll
    for (int o = 16; o; o >>= 1) {
        const float u = __shfl_xor_sync(~0u, v, o);
        v = mx ? fmaxf(v, u) : v + u;
    }
    if ((threadIdx.x & 31) == 0) r[threadIdx.x >> 5] = v;
    __syncthreads();
    v = r[0];
#pragma unroll
    for (int i = 1; i < 8; i++) v = mx ? fmaxf(v, r[i]) : v + r[i];
    __syncthreads();
    return v;
}

// Rotates channels 0..63 in pairs (i, i + 32). `turns` holds frequency / 2pi.
DEV float rope(float v, int pos, const float *turns) {
    static __shared__ float r[2 * ROT];
    const int d = threadIdx.x;
    if (d < 2 * ROT) r[d] = v;
    __syncthreads();
    if (d < 2 * ROT) {
        const int i = d & (ROT - 1);
        float a = pos * turns[i], s, c;
        a -= floorf(a);
        sincospif(2.0f * a, &s, &c);
        v = d < ROT ? r[i] * c - r[i + ROT] * s : r[i] * s + r[i + ROT] * c;
    }
    __syncthreads();
    return v;
}

DEV void store8(float v, signed char *q, float *s) {
    static __shared__ float r[8];
    float a = fabsf(v);
#pragma unroll
    for (int o = 16; o; o >>= 1) a = fmaxf(a, __shfl_xor_sync(~0u, a, o));
    if ((threadIdx.x & 31) == 0) r[threadIdx.x >> 5] = a;
    __syncthreads();
    const int g = threadIdx.x >> 6;
    a = fmaxf(r[2 * g], r[2 * g + 1]);
    __syncthreads();
    q[threadIdx.x] = a > 0 ? iround(v * (127.0f / a)) : 0;
    if ((threadIdx.x & 63) == 0) s[g] = a * (1.0f / 127.0f);
}

// Query: RMS norm, rotation, int8. A row of x starts with [head][query 256 | gate 256]. Grid (heads, tokens). 256 threads.
KERNEL attn_q(const float *x, const float *w, const float *turns, signed char *q, float *s, int heads, int pos, int stride, float eps) {
    const u64 i = (u64)blockIdx.y * heads + blockIdx.x;
    const float v = x[(u64)blockIdx.y * stride + blockIdx.x * 2 * D + threadIdx.x];
    const float r = rsqrtf(reduce256(v * v, false) / D + eps);
    store8(rope(v * r * w[threadIdx.x], pos + blockIdx.y, turns), q + i * D, s + i * 4);
}

// Key and value of new tokens go straight into the cache [head][position]. Grid (kv heads, tokens). 256 threads.
KERNEL attn_kv(const float *k, const float *v, const float *w, const float *turns, signed char *K, float *KS, signed char *V, float *VS, int heads,
               int pos, int ctx, int stride, float eps) {
    const u64 i = (u64)blockIdx.y * stride + blockIdx.x * D + threadIdx.x, c = (u64)blockIdx.x * ctx + pos + blockIdx.y;
    const float a = k[i], r = rsqrtf(reduce256(a * a, false) / D + eps);
    store8(rope(a * r * w[threadIdx.x], pos + blockIdx.y, turns), K + c * D, KS + c * 4);
    store8(v[i], V + c * D, VS + c * 4);
}

// The position of the c-th value a query looks at.
DEV int place(int c, bool pick, const u32 *picks, int whole) {
    return !pick ? c : c < PICKS * 4 ? (int)picks[c >> 2] * 4 + (c & 3) : whole * 4 + c - PICKS * 4;
}

// One segment of the past for G queries that share a key/value head: PER heads of G / PER neighbouring tokens. Every key and
// value is read from VRAM once for all of them; with one read per query a long past costs little but memory traffic.
// The softmax runs online: `mx` is the best score so far and the sums are rescaled when it grows.
// part = [t][head][segment]{max, sum, 256 values}. Positions before `first` do not exist for this layer.
// `picks` (may be null, needs G == PER) lists for every token the PICKS blocks of 4 positions it looks at; they matter once
// more than that many blocks are complete. The positions after the last complete block are always seen.
// Grid (segments, kv heads, token groups). 256 threads.
template <int G, int PER>
DEV void tile(const u32 *Q, const float *QS, const u32 *K, const float *KS, const u32 *V, const float *VS, float *part, int tokens, int pos, int ctx,
              int seg, int first, const u32 *picks) {
    static __shared__ u32 q[G][64];
    static __shared__ float qs[G][4], p[G][256], r[G][8], mx[G], sum[G], fs[G];
    const int i = threadIdx.x, w = i & 63, sub = i >> 6, warp = i >> 5, kv = blockIdx.y, heads = gridDim.y * PER;
    const int t0 = blockIdx.z * (G / PER), here = min(G / PER, tokens - t0);
    // the row of query j in q, qs and part
    #define ROW(j) ((u64)(t0 + (j) / PER) * heads + kv * PER + (j) % PER)
    for (int n = i; n < here * PER * 64; n += 256) q[n >> 6][n & 63] = Q[ROW(n >> 6) * 64 + (n & 63)];
    if (i < here * PER * 4) qs[i >> 2][i & 3] = QS[ROW(i >> 2) * 4 + (i & 3)] * 0.0625f; // 1 / sqrt(256)
    if (i < G) mx[i] = -1e30f, sum[i] = 0;
    __syncthreads();
    const u64 base = (u64)kv * ctx;
    const int n0 = blockIdx.x * seg, now = pos + t0 + 1, whole = now >> 2;
    const bool pick = G == PER && picks && whole > PICKS;
    const int n1 = min(n0 + seg, pick ? PICKS * 4 + (now & 3) : now + here - 1);
    if (picks) picks += (u64)t0 * PICKS;
    float a[G][4];
#pragma unroll
    for (int j = 0; j < G; j++)
#pragma unroll
        for (int d = 0; d < 4; d++) a[j][d] = 0;
    for (int c = n0; c < n1; c += 256) {
        float s[G];
#pragma unroll
        for (int j = 0; j < G; j++) s[j] = -1e30f;
        const int at = c + i < n1 ? place(c + i, pick, picks, whole) : -1;
        if (at >= first) {
            const uint4 *k = (const uint4 *)(K + (base + at) * 64);
            const float4 ks = *(const float4 *)(KS + (base + at) * 4);
#pragma unroll
            for (int j = 0; j < G; j++) s[j] = 0;
#pragma unroll
            for (int g = 0; g < 4; g++) {
                int d[G];
#pragma unroll
                for (int j = 0; j < G; j++) d[j] = 0;
#pragma unroll
                for (int n = 0; n < 4; n++) {
                    const uint4 v = k[4 * g + n];
#pragma unroll
                    for (int j = 0; j < G; j++) {
                        const uint4 u = *(const uint4 *)&q[j][16 * g + 4 * n];
                        d[j] = dp4a(v.w, u.w, dp4a(v.z, u.z, dp4a(v.y, u.y, dp4a(v.x, u.x, d[j]))));
                    }
                }
                const float f = g == 0 ? ks.x : g == 1 ? ks.y : g == 2 ? ks.z : ks.w;
#pragma unroll
                for (int j = 0; j < G; j++) s[j] += qs[j][g] * f * d[j];
            }
            // a token does not see the ones after it
#pragma unroll
            for (int j = 0; j < G - PER; j++)
                if (at >= now + j / PER) s[j] = -1e30f;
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
            float e = expf(s[j] - mx[j]);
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
            for (int d = 0; d < 4; d++) a[j][d] *= f;
        }
        for (int n = sub; n < 256 && c + n < n1; n += 4 * AHEAD) {
            // several reads under way at once: waiting for one after the other would take most of the time
            u32 v[AHEAD];
            float f[AHEAD];
#pragma unroll
            for (int e = 0; e < AHEAD; e++) {
                // past the end the weights are 0, but the address has to exist
                const u64 at = base + place(min(c + n + 4 * e, n1 - 1), pick, picks, whole);
                v[e] = V[at * 64 + w], f[e] = VS[at * 4 + (w >> 4)];
            }
#pragma unroll
            for (int e = 0; e < AHEAD; e++) {
                float b[4];
#pragma unroll
                for (int d = 0; d < 4; d++) b[d] = f[e] * (signed char)(v[e] >> (8 * d));
#pragma unroll
                for (int j = 0; j < G; j++) {
                    const float k = p[j][n + 4 * e];
#pragma unroll
                    for (int d = 0; d < 4; d++) a[j][d] += k * b[d];
                }
            }
        }
        __syncthreads();
    }
    // `p` is free now: the four parts of G / 4 results at a time
    float(*acc)[4][256] = (float(*)[4][256])p;
#pragma unroll
    for (int c = 0; c < 4; c++) {
#pragma unroll
        for (int j = 0; j < G / 4; j++)
#pragma unroll
            for (int d = 0; d < 4; d++) acc[j][sub][w * 4 + d] = a[c * (G / 4) + j][d];
        __syncthreads();
#pragma unroll
        for (int j = 0; j < G / 4; j++) {
            const int n = c * (G / 4) + j;
            if (n < here * PER) {
                float *o = part + (ROW(n) * gridDim.x + blockIdx.x) * 258;
                if (i == 0) o[0] = mx[n], o[1] = sum[n];
                o[2 + i] = acc[j][0][i] + acc[j][1][i] + acc[j][2][i] + acc[j][3][i];
            }
        }
        __syncthreads();
    }
    #undef ROW
}

#define TILE(name, G, PER)                                                                                                                    \
    KERNEL name(const u32 *Q, const float *QS, const u32 *K, const float *KS, const u32 *V, const float *VS, float *part, int tokens, int pos, \
                int ctx, int seg, int first, const u32 *picks) {                                                                              \
        tile<G, PER>(Q, QS, K, KS, V, VS, part, tokens, pos, ctx, seg, first, picks);                                                          \
    }
// queries and heads of one key/value head
TILE(attn_tile8_8, 8, 8)
TILE(attn_tile16_8, 16, 8)
TILE(attn_tile4_4, 4, 4)
TILE(attn_tile8_4, 8, 4)
TILE(attn_tile16_4, 16, 4)

// Joins the segments, applies the output gate and writes int8. Grid (heads, tokens). 256 threads.
KERNEL attn_merge(const float *part, const float *x, signed char *q, float *qs, short *qm, int heads, int segs, int stride) {
    const u64 i = (u64)blockIdx.y * heads + blockIdx.x;
    const float *p = part + i * segs * 258;
    float m = -1e30f, s = 0, v = 0;
    for (int g = 0; g < segs; g++)
        if (p[g * 258 + 1] > 0) m = fmaxf(m, p[g * 258]);
    for (int g = 0; g < segs; g++)
        if (p[g * 258 + 1] > 0) {
            const float e = expf(p[g * 258] - m);
            s += e * p[g * 258 + 1];
            v += e * p[g * 258 + 2 + threadIdx.x];
        }
    const float gate = x[(u64)blockIdx.y * stride + blockIdx.x * 2 * D + D + threadIdx.x];
    const u64 c = i * 8 + (threadIdx.x >> 5);
    quant32(v / s / (1.0f + expf(-gate)), q + c * 32, qs + c, qm + c * 2);
}

// The sparse attention of Qwen4 looks at the PICKS best of all complete blocks of 4 positions. A block has one key of ID
// values: the mean of its 4 raw keys, normalized and rotated to the block's first position.

// Keys of the blocks from `first` on that end inside this batch. Raw keys of tokens before the batch are in `past`, 8 rows used
// in turn. Grid (blocks). 128 threads.
enum { SEEN = 16 }; // `kernels::INDEX_RING`
KERNEL block_key(const float *raw, const float *past, const float *w, const float *turns, u16 *keys, int first, int pos, int stride, float eps) {
    static __shared__ float r[4];
    const int b = first + blockIdx.x, i = threadIdx.x;
    float v = 0;
#pragma unroll
    for (int k = 0; k < 4; k++) {
        const int p = b * 4 + k;
        v += p < pos ? past[(p & (SEEN - 1)) * ID + i] : raw[(u64)(p - pos) * stride + i];
    }
    v *= 0.25f;
    float a = v * v;
#pragma unroll
    for (int o = 16; o; o >>= 1) a = sum_xor(a, o);
    if ((i & 31) == 0) r[i >> 5] = a;
    __syncthreads();
    a = r[0] + r[1] + r[2] + r[3];
    __syncthreads();
    v = rope(v * rsqrtf(a / ID + eps) * w[i], b * 4, turns);
    u32 h;
    asm("{ .reg .b16 t; cvt.rn.f16.f32 t, %1; cvt.u32.u16 %0, t; }" : "=r"(h) : "f"(v));
    keys[(u64)b * ID + i] = h;
}

// score[t][block] = sum over the 4 query heads of max(0, query . key) / sqrt(ID). One warp per block.
// Grid (segments of `seg` blocks, tokens). 256 threads.
KERNEL block_score(const float *x, const float *w, const float *turns, const u32 *keys, float *score, int pos, int stride, int seg, int most, float eps) {
    static __shared__ float q[IH][ID];
    const int t = blockIdx.y, i = threadIdx.x & 127, l = threadIdx.x & 31;
#pragma unroll
    for (int g = 0; g < IH; g += 2) {
        const int h = g + (threadIdx.x >> 7);
        const float v = x[(u64)t * stride + h * ID + i];
        float a = v * v;
        static __shared__ float r[8];
#pragma unroll
        for (int o = 16; o; o >>= 1) a = sum_xor(a, o);
        if (l == 0) r[threadIdx.x >> 5] = a;
        __syncthreads();
        const float *s = r + 4 * (h & 1);
        q[h][i] = v * rsqrtf((s[0] + s[1] + s[2] + s[3]) / ID + eps) * w[i];
        __syncthreads();
    }
    if (threadIdx.x < IH * ROT) {
        float *v = q[threadIdx.x >> 5], s, c, a = (pos + t) * turns[l];
        a -= floorf(a);
        sincospif(2.0f * a, &s, &c);
        const float u = v[l], z = v[l + ROT];
        v[l] = u * c - z * s, v[l + ROT] = u * s + z * c;
    }
    __syncthreads();
    const int n0 = blockIdx.x * seg, n1 = min(n0 + seg, (pos + t + 1) >> 2);
    for (int b = n0 + (threadIdx.x >> 5); b < n1; b += 8) {
        const uint2 k = ((const uint2 *)keys)[(u64)b * (ID / 4) + l];
        float f[4], sum = 0;
#pragma unroll
        for (int j = 0; j < 4; j++) {
            const u32 v = (j & 2 ? k.y : k.x) >> (16 * (j & 1));
            asm("cvt.f32.f16 %0, %1;" : "=f"(f[j]) : "h"((u16)v));
        }
#pragma unroll
        for (int h = 0; h < IH; h++) {
            float a = 0;
#pragma unroll
            for (int j = 0; j < 4; j++) a += f[j] * q[h][l * 4 + j];
#pragma unroll
            for (int o = 16; o; o >>= 1) a = sum_xor(a, o);
            sum += fmaxf(a, 0);
        }
        if (l == 0) score[(u64)t * most + b] = sum * 0.08838834764831845f;
    }
}

// The PICKS blocks with the highest scores, in ascending order; among equal ones the first. Tokens with fewer complete blocks
// are skipped. Grid (tokens). 256 threads.
KERNEL block_pick(const float *score, u32 *picks, int pos, int most) {
    static __shared__ u32 hist[256], part[9];
    const int t = blockIdx.x, n = (pos + t + 1) >> 2, warp = threadIdx.x >> 5, l = threadIdx.x & 31;
    if (n <= PICKS) return;
    const u32 *s = (const u32 *)score + (u64)t * most; // scores are not negative, so their bits have the same order
    picks += (u64)t * PICKS;
    // finds the value of the last block that is taken, 8 bits at a time
    u32 last = 0, need = PICKS;
#pragma unroll
    for (int shift = 24; shift >= 0; shift -= 8) {
        hist[threadIdx.x] = 0;
        __syncthreads();
        for (int b = threadIdx.x; b < n; b += 256)
            if (shift == 24 || s[b] >> (shift + 8) == last >> (shift + 8)) atomicAdd(&hist[(s[b] >> shift) & 255], 1u);
        __syncthreads();
        if (threadIdx.x == 0) {
            int d = 255;
            while (hist[d] < need) need -= hist[d--];
            part[0] = d, part[1] = need;
        }
        __syncthreads();
        last |= part[0] << shift, need = part[1];
        __syncthreads();
    }
    // `need` blocks with exactly this value are left to take
    int out = 0;
    for (int c = 0; c < n; c += 256) {
        const int b = c + threadIdx.x;
        const u32 v = b < n ? s[b] : 0;
        bool on = b < n && v > last;
#pragma unroll
        for (int round = 0; round < 2; round++) {
            // round 0 ranks the blocks that equal the limit, round 1 all that are taken
            const u32 m = __ballot_sync(~0u, round ? on : b < n && v == last);
            if (l == 0) part[warp] = __popc(m);
            __syncthreads();
            u32 before = __popc(m & ((1u << l) - 1)), all = 0;
#pragma unroll
            for (int i = 0; i < 8; i++) before += i < warp ? part[i] : 0, all += part[i];
            __syncthreads();
            if (round == 0) {
                on |= b < n && v == last && before < need;
                need -= min(need, all);
            } else {
                if (on) picks[out + before] = b;
                out += all;
            }
        }
    }
}
