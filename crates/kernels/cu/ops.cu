// Everything between the matrix products: norms, activation quantization, element-wise steps, the router.
#include "common.cuh"

DEV float sum256(float v) { // 256 threads per block
    static __shared__ float r[8];
    for (int o = 16; o; o >>= 1) v = sum_xor(v, o);
    if ((threadIdx.x & 31) == 0) r[threadIdx.x >> 5] = v;
    __syncthreads();
    float a = 0;
#pragma unroll
    for (int i = 0; i < 8; i++) a += r[i];
    return a;
}

// Closes one half of a layer and opens the next, one block of 256 threads per token:
//   x += y * sigmoid(gate) + moe + extra       (every term but x may be null)
//   out = x / rms(x) * w, also copied to `host` if that is not null
//   q, s, m = int8 form of out
// N is the row length / 256.
template <int N>
DEV void prep(float *x, const float *y, const float *gate, int lstride, const float *moe, const float *extra, const float *w, float *out, float *host,
              signed char *q, float *s, short *m, float eps) {
    const int n = N * 256;
    const u64 at = (u64)blockIdx.x * n;
    float v[N], a = 0;
    const float g = gate ? 1.0f / (1.0f + expf(-gate[blockIdx.x * lstride + lstride - 1])) : 1.0f;
#pragma unroll
    for (int i = 0; i < N; i++) v[i] = x[at + i * 256 + threadIdx.x];
    if (y)
#pragma unroll
        for (int i = 0; i < N; i++) v[i] += y[at + i * 256 + threadIdx.x] * g;
    if (moe)
#pragma unroll
        for (int i = 0; i < N; i++) v[i] += moe[at + i * 256 + threadIdx.x];
    if (extra)
#pragma unroll
        for (int i = 0; i < N; i++) v[i] += extra[at + i * 256 + threadIdx.x];
#pragma unroll
    for (int i = 0; i < N; i++) x[at + i * 256 + threadIdx.x] = v[i], a += v[i] * v[i];
    const float k = rsqrtf(sum256(a) / n + eps);
    const int warp = threadIdx.x >> 5;
#pragma unroll
    for (int i = 0; i < N; i++) {
        const u64 o = at + i * 256 + threadIdx.x;
        const float r = v[i] * k * w[i * 256 + threadIdx.x];
        out[o] = r;
        if (host) host[o] = r;
        const u64 c = (at >> 5) + i * 8 + warp;
        quant32(r, q + c * 32, s + c, m + c * 2);
    }
}
#define PREP(N)                                                                                                                      \
    KERNEL prep##N(float *x, const float *y, const float *gate, int lstride, const float *moe, const float *extra, const float *w,      \
                   float *out, float *host, signed char *q, float *s, short *m, float eps) {                                          \
        prep<N>(x, y, gate, lstride, moe, extra, w, out, host, q, s, m, eps);                                                         \
    }
PREP(8)
PREP(16)

// int8 with one scale per 32 values, plus sums of 16. Each warp does one group. Grid (groups / 8). 256 threads.
KERNEL quantize(const float *x, signed char *q, float *s, short *m, int groups) {
    const int g = blockIdx.x * 8 + (threadIdx.x >> 5);
    if (g < groups) quant32(x[(u64)g * 32 + (threadIdx.x & 31)], q + (u64)g * 32, s + g, m + g * 2);
}

// h = silu(g) * u. Grid (n / 256).
KERNEL silu_mul(const float *g, const float *u, float *h, int n) {
    const int i = blockIdx.x * 256 + threadIdx.x;
    if (i < n) h[i] = g[i] / (1.0f + expf(-g[i])) * u[i];
}

// F32 matrix for the router. One warp per output value, grid (rows / 4, tokens). 128 threads.
KERNEL mm_f32(const float *W, const float *x, float *y, int rows, int cols) {
    const int r = blockIdx.x * 4 + (threadIdx.x >> 5), l = threadIdx.x & 31;
    if (r >= rows) return;
    const float *w = W + (u64)r * cols, *v = x + (u64)blockIdx.y * cols;
    float s = 0;
    for (int i = l; i < cols; i += 32) s += w[i] * v[i];
#pragma unroll
    for (int o = 16; o; o >>= 1) s = sum_xor(s, o);
    if (l == 0) y[(u64)blockIdx.y * rows + r] = s;
}

// The same for long batches: 8 rows and 4 tokens per block, so that the weights are read once for 4 tokens.
// Grid (rows / 8, tokens / 4). 256 threads. At most 2048 columns.
KERNEL mm_f32_4(const float *W, const float *x, float *y, int rows, int cols, int tokens) {
    static __shared__ float v[4][2048];
    const int r = blockIdx.x * 8 + (threadIdx.x >> 5), l = threadIdx.x & 31, t0 = blockIdx.y * 4, n = min(4, tokens - t0);
    for (int t = 0; t < n; t++)
        for (int i = threadIdx.x; i < cols; i += 256) v[t][i] = x[(u64)(t0 + t) * cols + i];
    __syncthreads();
    if (r >= rows) return;
    const float *w = W + (u64)r * cols;
    float s[4] = {0, 0, 0, 0};
    for (int i = l; i < cols; i += 32) {
        const float a = w[i];
#pragma unroll
        for (int t = 0; t < 4; t++) s[t] += a * v[t][i];
    }
    for (int t = 0; t < n; t++) {
        float o = s[t];
#pragma unroll
        for (int k = 16; k; k >>= 1) o = sum_xor(o, k);
        if (l == 0) y[(u64)(t0 + t) * rows + r] = o;
    }
}

// The 8 best of 256 router logits and their softmax weights. One warp per token, 32 threads.
// Softmax over all 256 followed by division by the sum of the chosen 8 is the same as softmax over those 8.
// The ids go to VRAM for the expert kernels and to host memory for the CPU.
KERNEL topk(const float *logits, u8 *ids, float *wt, u8 *ids_host, float *wt_host, int stride) {
    const float *l = logits + (u64)blockIdx.x * stride;
    float v[8];
#pragma unroll
    for (int i = 0; i < 8; i++) v[i] = l[threadIdx.x * 8 + i];
    float best[8];
    int id[8];
#pragma unroll
    for (int k = 0; k < 8; k++) {
        float b = v[0];
        int bi = 0;
#pragma unroll
        for (int i = 1; i < 8; i++)
            if (v[i] > b) b = v[i], bi = i;
        bi += threadIdx.x * 8;
#pragma unroll
        for (int o = 16; o; o >>= 1) {
            const float c = __shfl_xor_sync(~0u, b, o);
            const int ci = __shfl_xor_sync(~0u, bi, o);
            if (c > b || (c == b && ci < bi)) b = c, bi = ci;
        }
        best[k] = b;
        id[k] = bi;
#pragma unroll
        for (int i = 0; i < 8; i++)
            if (bi == (int)threadIdx.x * 8 + i) v[i] = -1e30f;
    }
    if (threadIdx.x) return;
    float e[8], s = 0;
#pragma unroll
    for (int k = 0; k < 8; k++) s += e[k] = expf(best[k] - best[0]);
    s = 1.0f / s;
#pragma unroll
    for (int k = 0; k < 8; k++) {
        const int i = blockIdx.x * 8 + k;
        ids[i] = ids_host[i] = id[k];
        wt[i] = wt_host[i] = e[k] * s;
    }
}

// Input of the prediction layer: [rms norm of the token's embedding | rms norm of the hidden state before it] as int8.
// The first token takes its hidden state from `h0`, the others from the rows of `h`. Grid (2, tokens). 256 threads.
template <int N> DEV void mtp_in(const float *e, const float *h0, const float *h, const float *ew, const float *hw, signed char *q, float *s, short *m, float eps) {
    const int t = blockIdx.y, half = blockIdx.x;
    const float *x = half == 0 ? e + (u64)t * N : t ? h + (u64)(t - 1) * N : h0, *w = half ? hw : ew;
    float v[N / 256], a = 0;
#pragma unroll
    for (int i = 0; i < N / 256; i++) v[i] = x[i * 256 + threadIdx.x], a += v[i] * v[i];
    const float k = rsqrtf(sum256(a) / N + eps);
#pragma unroll
    for (int i = 0; i < N / 256; i++) {
        const u64 c = ((u64)(2 * t + half) * N >> 5) + i * 8 + (threadIdx.x >> 5);
        quant32(v[i] * k * w[i * 256 + threadIdx.x], q + c * 32, s + c, m + c * 2);
    }
}

KERNEL mtp_in8(const float *e, const float *h0, const float *h, const float *ew, const float *hw, signed char *q, float *s, short *m, float eps) {
    mtp_in<2048>(e, h0, h, ew, hw, q, s, m, eps);
}
KERNEL mtp_in16(const float *e, const float *h0, const float *h, const float *ew, const float *hw, signed char *q, float *s, short *m, float eps) {
    mtp_in<4096>(e, h0, h, ew, hw, q, s, m, eps);
}

// The best of 256 neighbouring logits: out[block] = {logit, sum of exp(logit - best), id}. Grid (rows / 256).
struct Best { float v, sum; u32 id, unused; };
KERNEL best(const float *logits, Best *out) {
    static __shared__ float r[8];
    static __shared__ int ri[8];
    const float v = logits[blockIdx.x * 256 + threadIdx.x];
    const int warp = threadIdx.x >> 5;
    float b = v;
    int id = threadIdx.x;
#pragma unroll
    for (int o = 16; o; o >>= 1) {
        const float c = __shfl_xor_sync(~0u, b, o);
        const int ci = __shfl_xor_sync(~0u, id, o);
        if (c > b || (c == b && ci < id)) b = c, id = ci;
    }
    if ((threadIdx.x & 31) == 0) r[warp] = b, ri[warp] = id;
    __syncthreads();
    b = r[0], id = ri[0];
#pragma unroll
    for (int i = 1; i < 8; i++)
        if (r[i] > b) b = r[i], id = ri[i];
    __syncthreads();
    const float sum = sum256(expf(v - b));
    if (threadIdx.x == 0) {
        Best o = {b, sum, blockIdx.x * 256 + (u32)id, 0};
        out[blockIdx.x] = o;
    }
}

// table[index] = value for `n` pairs. One block of 64 threads.
KERNEL set_table(u64 *table, const u64 *list, int n) {
    for (int i = threadIdx.x; i < n; i += 64) table[list[2 * i]] = list[2 * i + 1];
}
