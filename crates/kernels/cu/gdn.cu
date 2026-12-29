// Gated DeltaNet layers: 32 value heads and 16 query/key heads of 128 channels.
#include "common.cuh"

enum { D = 128, HV = 32, HK = 16, CH = (HK + HK + HV) * D };
// a row of the window: what the convolution saw, alpha and beta; and the rows of a window: `kernels::MOST` tokens and their past
enum { KEPT = CH + 2 * HV, ROWS = 8 + 3 };

DEV float silu(float v) { return v / (1.0f + expf(-v)); }

// The whole layer between its matrices, one block of 256 threads per value head, all tokens of the batch in order.
// A row of `x` is [queries, keys, values: 8192 | z: 4096 | alpha: 32 | beta: 32]; in Qwen4 beta comes before alpha.
//   1. causal depthwise convolution over 4 tokens and SiLU; queries and keys get unit length
//   2. the recurrent update of the head's 128 x 128 state
//   3. RMS norm, the SiLU(z) gate (Qwen4: sigmoid), int8 output
// `st` holds the last 3 inputs, oldest first. The next window goes to `st2`: two value heads share a query and a key head, so
// writing in place would be a race.
// Wrong guesses are taken back by repeating the right tokens: `from` is then the state before that batch, `st` starts 3 rows
// before it, and the R rows that follow bring the state to where it should be, with the same operations as the first time.
// `before` (may be null) receives the state at that point, before the T new tokens; `state` the one after them. T may be 0.
// Two threads share an output channel j: each keeps 64 of its 128 state values in registers for the whole batch (all
// 128 in one thread would spill). The state is [head][i][j], so neighbouring threads read neighbouring addresses.
template <bool Q4>
DEV void gdn(const float *x0, const float *st, float *st2, const float *cw, const float *dt, const float *a, const float *nw, const float *from, float *state, float *before,
                signed char *oq, float *os, short *om, int T, int R, float eps) {
    enum { N = D / 2, ROW = CH + HV * D + 2 * HV };
    static __shared__ float q[D], k[D], red[8], val[D];
    const int h = blockIdx.x, half = (threadIdx.x >> 4) & 1, j = (threadIdx.x >> 5) * 16 + (threadIdx.x & 15);
    const int i0 = threadIdx.x & 127, isk = threadIdx.x >> 7;
    const int cqk = (isk * HK + h % HK) * D + i0, cv = (2 * HK + h) * D + j;
    const int at = (h * D + half * N) * D + j;
    float M[N];
#pragma unroll
    for (int i = 0; i < N; i++) M[i] = from[at + i * D];
    const float *old = st + (u64)(3 + R) * KEPT; // where token 0 would be
    for (int t = -R; t < T; t++) {
        if (before && t == 0)
#pragma unroll
            for (int i = 0; i < N; i++) before[at + i * D] = M[i];
        const float *x = x0 + (u64)t * ROW;
        float u = 0, v = 0;
#pragma unroll
        for (int i = 0; i < 4; i++) {
            const int b = t + i - 3;
            const float *from = b < 0 ? old + b * KEPT : x0 + (u64)b * ROW;
            u += cw[cqk * 4 + i] * from[cqk];
            v += cw[cv * 4 + i] * from[cv];
        }
        u = silu(u), v = silu(v);
        float e = u * u;
#pragma unroll
        for (int w = 16; w; w >>= 1) e = sum_xor(e, w);
        if ((threadIdx.x & 31) == 0) red[threadIdx.x >> 5] = e;
        __syncthreads();
        const float *r4 = red + 4 * isk;
        (isk ? k : q)[i0] = u * rsqrtf(r4[0] + r4[1] + r4[2] + r4[3] + eps);
        __syncthreads();
        const float *tail = t < 0 ? old + t * KEPT + CH : x + CH + HV * D;
        const float g = expf(log1pf(expf(tail[Q4 ? HV + h : h] + dt[h])) * a[h]);
        const float b = 1.0f / (1.0f + expf(-tail[Q4 ? h : HV + h]));
        const float *qh = q + half * N, *kh = k + half * N;
        float s = 0;
#pragma unroll
        for (int i = 0; i < N; i++) {
            M[i] *= g;
            s += M[i] * kh[i];
        }
        const float d = (v - sum_xor(s, 16)) * b;
        float o = 0;
#pragma unroll
        for (int i = 0; i < N; i++) {
            M[i] += d * kh[i];
            o += M[i] * qh[i];
        }
        if (t < 0) continue;
        o = sum_xor(o, 16) * 0.08838834764831845f; // 1 / sqrt(128)
        e = o * o;
#pragma unroll
        for (int w = 8; w; w >>= 1) e = sum_xor(e, w);
        if ((threadIdx.x & 31) == 0) red[threadIdx.x >> 5] = e;
        __syncthreads();
        e = 0;
#pragma unroll
        for (int i = 0; i < 8; i++) e += red[i];
        if (half == 0) val[j] = o * rsqrtf(e / D + eps) * nw[j] * (Q4 ? 1.0f / (1.0f + expf(-x[CH + h * D + j])) : silu(x[CH + h * D + j]));
        __syncthreads();
        if (!isk) {
            const u64 c = (u64)t * HV * 4 + h * 4 + (i0 >> 5);
            quant32(val[i0], oq + c * 32, os + c, om + c * 2);
        }
        __syncthreads();
    }
#pragma unroll
    for (int i = 0; i < N; i++) state[at + i * D] = M[i];
#pragma unroll 1
    for (int i = 0; i < ROWS; i++) {
        const int b = T - ROWS + i;
        if (b < -3 - R) continue;
        const float *x = b < 0 ? old + b * KEPT : x0 + (u64)b * ROW, *tail = b < 0 ? x + CH : x + CH + HV * D;
        float *to = st2 + i * KEPT;
        if (h < HK) to[cqk] = x[cqk];
        if (half == 0) to[cv] = x[cv];
        if (threadIdx.x < 2) to[CH + threadIdx.x * HV + h] = tail[threadIdx.x * HV + h];
    }
}

#define GDN(name, q4)                                                                                                                  \
    KERNEL name(const float *x0, const float *st, float *st2, const float *cw, const float *dt, const float *a, const float *nw,          \
                const float *from, float *state, float *before, signed char *oq, float *os, short *om, int T, int R, float eps) {                                 \
        gdn<q4>(x0, st, st2, cw, dt, a, nw, from, state, before, oq, os, om, T, R, eps);                                                          \
    }
GDN(gdn_step, false)
GDN(gdn_step4, true)
