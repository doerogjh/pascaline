// Layers with a state: Mamba-2, and at the end the delta net of Dory 2. For Mamba a row of `a` is what the input matrix gives for a token: [z: inner][x: inner][B: groups * 128][C: groups * 128][dt: heads].
#include "common.cuh"

DEV float silu(float v) { return v / (1.0f + expf(-v)); }

// The short convolution over tokens: c = silu(b + sum of w[k] * channel k - 3 tokens back). `last` holds the 3 rows before the batch,
// the oldest first. `x`: where the channels start in a row of a. Grid (channels / 256, tokens). 256 threads.
KERNEL net_conv(const float *a, int x, int stride, const float *last, const float *w, const float *b, float *c, int channels) {
    const int i = blockIdx.x * 256 + threadIdx.x, t = blockIdx.y;
    if (i >= channels) return;
    float v = b ? b[i] : 0;
#pragma unroll
    for (int k = 0; k < 4; k++) {
        const int at = t + k - 3;
        v += w[(u64)k * channels + i] * (at < 0 ? last[(u64)(at + 3) * channels + i] : a[(u64)at * stride + x + i]);
    }
    c[(u64)t * channels + i] = silu(v);
}

// Keeps the last 3 rows for the next batch. Grid (channels / 256).
KERNEL net_conv_keep(const float *a, int x, int stride, float *last, int channels, int tokens) {
    const int i = blockIdx.x * 256 + threadIdx.x;
    if (i >= channels) return;
    float v[3];
#pragma unroll
    for (int k = 0; k < 3; k++) {
        const int at = tokens + k - 3;
        v[k] = at < 0 ? last[(u64)(at + 3) * channels + i] : a[(u64)at * stride + x + i];
    }
#pragma unroll
    for (int k = 0; k < 3; k++) last[(u64)k * channels + i] = v[k];
}

// Runs the states S[inner][128] through all tokens and writes y = (states * C + x * D) * silu(z), [token][inner].
// A block has 16 channels of one head; a thread has 1 of the 128 numbers of 8 channels in registers. `c` comes from net_conv.
// Grid (inner / 16). 256 threads.
KERNEL net_scan(const float *a, int stride, const float *c, const float *A, const float *D, const float *dtb, float *S, float *y, int inner, int heads,
                int groups, int tokens) {
    enum { T = 64, AHEAD = 8 };
    static __shared__ float in[T][18], out[T][4][16];
    const int i = threadIdx.x, s = i & 127, half = i >> 7, warp = (i >> 5) & 3, lane = i & 31;
    const int d0 = blockIdx.x * 16, h = d0 / (inner / heads), g = h / (heads / groups), row = inner + 2 * groups * 128;
    float st[8];
#pragma unroll
    for (int e = 0; e < 8; e++) st[e] = S[(u64)(d0 + half * 8 + e) * 128 + s];
    for (int t0 = 0; t0 < tokens; t0 += T) {
        const int here = min((int)T, tokens - t0);
        for (int n = i; n < here * 16; n += 256) in[n >> 4][n & 15] = c[(u64)(t0 + (n >> 4)) * row + d0 + (n & 15)];
        if (i < here) {
            const float v = a[(u64)(t0 + i) * stride + 2 * inner + 2 * groups * 128 + h] + dtb[h];
            const float dt = v > 20.0f ? v : log1pf(expf(v));
            in[i][16] = expf(dt * A[h]), in[i][17] = dt;
        }
        __syncthreads();
        for (int t1 = 0; t1 < here; t1 += AHEAD) {
            float B[AHEAD], C[AHEAD];
#pragma unroll
            for (int k = 0; k < AHEAD; k++) {
                // past the end the address still has to exist
                const float *p = c + (u64)(t0 + min(t1 + k, here - 1)) * row + inner + g * 128 + s;
                B[k] = *p, C[k] = p[groups * 128];
            }
#pragma unroll
            for (int k = 0; k < AHEAD; k++) {
                const int t = t1 + k;
                if (t >= here) break;
                const float keep = in[t][16], b = B[k] * in[t][17];
                float v[8];
#pragma unroll
                for (int e = 0; e < 8; e++) st[e] = fmaf(st[e], keep, b * in[t][half * 8 + e]), v[e] = st[e] * C[k];
                // sums of 8 numbers over a warp: every step halves the numbers that a thread cares about
#pragma unroll
                for (int z = 0; z < 3; z++) {
                    const bool up = (lane >> z) & 1;
                    const int n = 4 >> z;
#pragma unroll
                    for (int e = 0; e < n; e++) {
                        const float mine = up ? v[e + n] : v[e], give = up ? v[e] : v[e + n];
                        v[e] = mine + __shfl_xor_sync(~0u, give, 1 << z);
                    }
                }
                v[0] += __shfl_xor_sync(~0u, v[0], 8);
                v[0] += __shfl_xor_sync(~0u, v[0], 16);
                if (lane < 8) out[t][warp][half * 8 + ((lane & 1) << 2 | (lane & 2) | lane >> 2)] = v[0];
            }
        }
        __syncthreads();
        for (int n = i; n < here * 16; n += 256) {
            const int t = n >> 4, e = n & 15;
            const float v = out[t][0][e] + out[t][1][e] + out[t][2][e] + out[t][3][e] + in[t][e] * D[h];
            y[(u64)(t0 + t) * inner + d0 + e] = v * silu(a[(u64)(t0 + t) * stride + d0 + e]);
        }
        __syncthreads();
    }
#pragma unroll
    for (int e = 0; e < 8; e++) S[(u64)(d0 + half * 8 + e) * 128 + s] = st[e];
}

// RMS norm of every group of `n` channels with weights, as int8. Grid (groups, tokens). 256 threads.
KERNEL net_groups(const float *y, const float *w, signed char *q, float *qs, short *qm, int n, float eps) {
    static __shared__ float r[8];
    const u64 at = ((u64)blockIdx.y * gridDim.x + blockIdx.x) * n;
    float a = 0;
    for (int j = threadIdx.x; j < n; j += 256) a += y[at + j] * y[at + j];
#pragma unroll
    for (int o = 16; o; o >>= 1) a = sum_xor(a, o);
    if ((threadIdx.x & 31) == 0) r[threadIdx.x >> 5] = a;
    __syncthreads();
    a = 0;
#pragma unroll
    for (int j = 0; j < 8; j++) a += r[j];
    const float f = rsqrtf(a / n + eps);
    w += (u64)blockIdx.x * n;
    for (int j = threadIdx.x; j < n; j += 256) {
        const u64 c = (at + j) >> 5;
        quant32(y[at + j] * f * w[j], q + c * 32, qs + c, qm + c * 2);
    }
}

// The delta net of Dory 2: every head has a state S[64][32] that takes three steps per token, with a key k, a value v and a rate b each:
//   S *= exp(softplus(alpha + dt) * A)  before the first step;  S += k (v - k S) b;  y = q S / 8 * silu(z)  after the last
// A row of `c`, from net_conv, is [v: 3 * heads * 32][k: 3 * groups * 64][q: groups * 64]; keys and queries get unit length here.
// In a row of `a` are z [heads * 32], alpha [heads] and beta [3 * heads] at the given places.
// Eight threads share a channel, each has 8 of its 64 numbers in registers. Grid (heads). 256 threads.
KERNEL net_delta(const float *c, const float *a, int z, int alpha, int beta, int stride, const float *A, const float *dtb, float *S, float *y, int heads,
                 int groups, int tokens) {
    enum { K = 64, V = 32, M = 3, T = 12 };
    static __shared__ float k[T][M + 1][K], v[T][M][V], b[T][M + 1], red[T][8];
    const int i = threadIdx.x, h = blockIdx.x, e8 = (i & 7) * 8, j = i >> 3, which = i >> 6, warp = i >> 5;
    const int inner = heads * V, keys = groups * K, row = M * inner + (M + 1) * keys;
    const int mine = M * inner + which * keys + h / (heads / groups) * K + (i & 63);
    float st[8];
    S += (u64)h * K * V + i;
#pragma unroll
    for (int e = 0; e < 8; e++) st[e] = S[e * 256];
    for (int t0 = 0; t0 < tokens; t0 += T) {
        const int here = min((int)T, tokens - t0);
        const float *c0 = c + (u64)t0 * row, *a0 = a + (u64)t0 * stride;
        for (int t = 0; t < here; t++) {
            const float u = c0[t * row + mine];
            k[t][which][i & 63] = u;
            float n = u * u;
#pragma unroll
            for (int o = 16; o; o >>= 1) n = sum_xor(n, o);
            if ((i & 31) == 0) red[t][warp] = n;
        }
        for (int n = i; n < here * M * V; n += 256) {
            const int t = n / (M * V), r = n % (M * V);
            v[t][0][r] = c0[t * row + (r >> 5) * inner + h * V + (r & 31)];
        }
        for (int n = i; n < here * (M + 1); n += 256) {
            const int t = n >> 2, r = n & 3;
            const float *p = a0 + t * stride;
            if (r < M) {
                b[t][r] = 1.0f / (1.0f + expf(-p[beta + r * heads + h]));
            } else {
                const float s = p[alpha + h] + dtb[h];
                b[t][M] = expf((s > 20.0f ? s : log1pf(expf(s))) * A[h]);
            }
        }
        __syncthreads();
        for (int t = 0; t < here; t++) k[t][which][i & 63] *= rsqrtf(red[t][warp & 6] + red[t][warp | 1] + 1e-6f);
        __syncthreads();
        for (int t = 0; t < here; t++) {
            const float keep = b[t][M];
#pragma unroll
            for (int e = 0; e < 8; e++) st[e] *= keep;
#pragma unroll
            for (int m = 0; m < M; m++) {
                const float *key = &k[t][m][e8];
                float s = 0;
#pragma unroll
                for (int e = 0; e < 8; e++) s = fmaf(st[e], key[e], s);
                s = sum_xor(sum_xor(sum_xor(s, 4), 2), 1);
                const float d = (v[t][m][j] - s) * b[t][m];
#pragma unroll
                for (int e = 0; e < 8; e++) st[e] = fmaf(d, key[e], st[e]);
            }
            const float *q = &k[t][M][e8];
            float s = 0;
#pragma unroll
            for (int e = 0; e < 8; e++) s = fmaf(st[e], q[e], s);
            s = sum_xor(sum_xor(sum_xor(s, 4), 2), 1);
            if ((i & 7) == 0) y[(u64)(t0 + t) * inner + h * V + j] = s * 0.125f * silu(a0[t * stride + z + h * V + j]);
        }
        __syncthreads();
    }
#pragma unroll
    for (int e = 0; e < 8; e++) S[e * 256] = st[e];
}
