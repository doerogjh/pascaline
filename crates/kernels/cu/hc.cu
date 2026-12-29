// Qwen4: four parallel residual streams, the n-gram memory, and products with BF16 matrices.
// A row of the residual is [stream][N]. Rows of N values are handled 256 at a time.
#include "common.cuh"

enum { N = 2048, HC = 4, P = N / 256 };

DEV float sum256(float v) { // 256 threads per block
    static __shared__ float r[8];
#pragma unroll
    for (int o = 16; o; o >>= 1) v = sum_xor(v, o);
    if ((threadIdx.x & 31) == 0) r[threadIdx.x >> 5] = v;
    __syncthreads();
    float a = 0;
#pragma unroll
    for (int i = 0; i < 8; i++) a += r[i];
    __syncthreads();
    return a;
}

DEV float sigmoid(float v) { return 1.0f / (1.0f + expf(-v)); }
DEV float silu(float v) { return v * sigmoid(v); }

// The result of the layer half that just ended, added to one stream:
//   (y * sigmoid(gate) + moe + extra) * 2 sigmoid(inject / 4)
// Every pointer but `inject` may be null; without `y` there is nothing to add.
struct Pending {
    const float *y, *gate, *moe, *extra, *inject;
    int lstride, istride;
};

// Loads this thread's values of one stream and adds what is pending.
DEV void load_stream(const float *x, const Pending &p, int t, int s, float *v) {
    const u64 at = (u64)t * N + threadIdx.x;
#pragma unroll
    for (int i = 0; i < P; i++) v[i] = x[i * 256 + threadIdx.x];
    if (!p.y) return;
    const float g = p.gate ? sigmoid(p.gate[(u64)t * p.lstride + p.lstride - 1]) : 1.0f, k = 2.0f * sigmoid(0.25f * p.inject[(u64)t * p.istride + s]);
    float b[P];
#pragma unroll
    for (int i = 0; i < P; i++) b[i] = p.y[at + i * 256] * g;
    if (p.moe)
#pragma unroll
        for (int i = 0; i < P; i++) b[i] += p.moe[at + i * 256];
    if (p.extra)
#pragma unroll
        for (int i = 0; i < P; i++) b[i] += p.extra[at + i * 256];
#pragma unroll
    for (int i = 0; i < P; i++) v[i] += b[i] * k;
}

DEV float rms(const float *v, float eps) {
    float a = 0;
#pragma unroll
    for (int i = 0; i < P; i++) a += v[i] * v[i];
    return rsqrtf(sum256(a) / N + eps);
}

// Every stream starts as the token's embedding. Grid (8, tokens). 256 threads.
KERNEL hc_start(const float *e, float *x) {
    const int i = blockIdx.x * 256 + threadIdx.x;
    const float v = e[(u64)blockIdx.y * N + i];
#pragma unroll
    for (int s = 0; s < HC; s++) x[((u64)blockIdx.y * HC + s) * N + i] = v;
}

// Closes one half of a layer and opens the next: x += pending, out = x / rms(stream) * w, and its int8 form.
// Grid (streams, tokens). 256 threads.
KERNEL hc_norm(float *x, const float *y, const float *gate, int lstride, const float *moe, const float *extra, const float *inject, int istride,
               const float *w, float *out, signed char *q, float *s, short *m, float eps) {
    const Pending p = {y, gate, moe, extra, inject, lstride, istride};
    const u64 at = ((u64)blockIdx.y * HC + blockIdx.x) * N;
    float v[P];
    load_stream(x + at, p, blockIdx.y, blockIdx.x, v);
    const float k = rms(v, eps);
#pragma unroll
    for (int i = 0; i < P; i++) {
        const int c = i * 256 + threadIdx.x;
        if (y) x[at + c] = v[i];
        const float r = v[i] * k * w[blockIdx.x * N + c];
        out[at + c] = r;
        const u64 g = (at + c) >> 5;
        quant32(r, q + g * 32, s + g, m + g * 2);
    }
}

// The narrow layer between the two matrices of a mixer: silu(v / 4) of the first 256 values of each row. 256 threads.
KERNEL hc_narrow(const float *v, int stride, float *out, signed char *q, float *s, short *m) {
    const float r = silu(0.25f * v[(u64)blockIdx.x * stride + threadIdx.x]);
    out[blockIdx.x * 256 + threadIdx.x] = r;
    const int g = blockIdx.x * 8 + (threadIdx.x >> 5);
    quant32(r, q + g * 32, s + g, m + g * 2);
}

// The streams become one: out = mean of x * sigmoid(gate). Also copied to `host` if that is not null.
// Grid (8, tokens). 256 threads.
KERNEL hc_mix(const float *x, const float *gate, float *out, float *host, signed char *q, float *s, short *m) {
    const int i = blockIdx.x * 256 + threadIdx.x;
    const u64 at = (u64)blockIdx.y * HC * N + i;
    float v = 0;
#pragma unroll
    for (int c = 0; c < HC; c++) v += x[at + c * N] * sigmoid(gate[at + c * N]);
    v *= 0.25f;
    const u64 o = (u64)blockIdx.y * N + i, g = o >> 5;
    out[o] = v;
    if (host) host[o] = v;
    quant32(v, q + g * 32, s + g, m + g * 2);
}

// Input of the prediction layer: for every stream [norm of the token's embedding | that stream of the normalized hidden
// state before it] as int8. The norm of the hidden state covers all streams. The first token takes its hidden state from
// `h0`, the others from the rows of `h`. Grid (2, tokens). 256 threads.
KERNEL hc_mtp_in(const float *e, const float *h0, const float *h, const float *ew, const float *hw, signed char *q, float *s, short *m, float eps) {
    const int t = blockIdx.y, half = blockIdx.x;
    const float *x = half == 0 ? e + (u64)t * N : t ? h + (u64)(t - 1) * HC * N : h0;
    float a = 0;
    for (int i = threadIdx.x; i < (half ? HC * N : N); i += 256) a += x[i] * x[i];
    const float k = rsqrtf(sum256(a) / (half ? HC * N : N) + eps);
#pragma unroll
    for (int c = 0; c < HC; c++)
#pragma unroll
        for (int i = 0; i < P; i++) {
            const int j = i * 256 + threadIdx.x + (half ? c * N : 0);
            const u64 g = ((((u64)t * HC + c) * 2 + half) * N >> 5) + i * 8 + (threadIdx.x >> 5);
            quant32(x[j] * k * (half ? hw : ew)[j], q + g * 32, s + g, m + g * 2);
        }
}

// The n-gram memory, first part, for one stream: adds what is pending to x, compares it with the key the memory gave,
// and adds the value as far as the two agree. `kept` receives the normalized addend for the convolution.
// Grid (streams, tokens). 256 threads.
KERNEL ngram_gate(float *x, const float *y, const float *gate, int lstride, const float *moe, const float *extra, const float *inject, int istride,
                  const float *key, const float *value, const float *wk, const float *wq, const float *wc, float *kept, float eps) {
    const Pending p = {y, gate, moe, extra, inject, lstride, istride};
    const u64 at = ((u64)blockIdx.y * HC + blockIdx.x) * N;
    const int own = blockIdx.x * N + threadIdx.x;
    float v[P], k[P], d = 0;
    load_stream(x + at, p, blockIdx.y, blockIdx.x, v);
#pragma unroll
    for (int i = 0; i < P; i++) k[i] = key[at + i * 256 + threadIdx.x];
    const float kq = rms(v, eps), kk = rms(k, eps);
#pragma unroll
    for (int i = 0; i < P; i++) d += v[i] * kq * wq[own + i * 256] * (k[i] * kk * wk[own + i * 256]);
    d = sum256(d) * 0.022097086912079608f; // 1 / sqrt(2048)
    const float r = sqrtf(fmaxf(fabsf(d), 1e-6f)), g = sigmoid(d > 0 ? r : d < 0 ? -r : 0);
#pragma unroll
    for (int i = 0; i < P; i++) {
        k[i] = value[(u64)blockIdx.y * N + i * 256 + threadIdx.x] * g;
        x[at + i * 256 + threadIdx.x] = v[i] + k[i];
    }
    const float n = rms(k, eps);
#pragma unroll
    for (int i = 0; i < P; i++) kept[at + i * 256 + threadIdx.x] = k[i] * n * wc[own + i * 256];
}

// Second part: a causal convolution over tokens t, t - 3, t - 6 and t - 9 for every channel. Tokens before the batch are
// in `past`, 16 rows used in turn. Grid (32, tokens). 256 threads.
KERNEL ngram_conv(const float *kept, const float *past, const float *w, float *x, int pos) {
    const int c = blockIdx.x * 256 + threadIdx.x, t = blockIdx.y;
    float a = 0;
#pragma unroll
    for (int k = 0; k < 4; k++) {
        const int b = t - 3 * (3 - k);
        a += w[c * 4 + k] * (b < 0 ? past + ((pos + b) & 15) * HC * N : kept + (u64)b * HC * N)[c];
    }
    x[(u64)t * HC * N + c] += silu(a);
}

// Copies `width` values per row of the last `rows` tokens of a batch to a ring of `slots` rows. Row `from` belongs to
// position `pos`. Grid (width / 256 rounded up, rows). 256 threads.
KERNEL keep_rows(const float *x, float *ring, int from, int pos, int stride, int width, int slots) {
    const int c = blockIdx.x * 256 + threadIdx.x, t = blockIdx.y;
    if (c < width) ring[((pos + t) & (slots - 1)) * width + c] = x[(u64)(from + t) * stride + c];
}

DEV float bf16(u32 v) { return __int_as_float(v << 16); }

// y[t * stride + row] = sum over cols of W[row][col] * x[t][col] for a BF16 matrix as it is in the file.
// One warp per row. Grid (rows / 8, tokens). 256 threads.
KERNEL mm1_bf16(const u32 *W, const float *x, float *y, int rows, int cols, int stride) {
    const int r = blockIdx.x * 8 + (threadIdx.x >> 5), l = threadIdx.x & 31;
    if (r >= rows) return;
    const u32 *w = W + (u64)r * (cols / 2);
    const float2 *v = (const float2 *)(x + (u64)blockIdx.y * cols);
    float s = 0;
    for (int i = l; i < cols / 2; i += 32) {
        const u32 a = w[i];
        const float2 b = v[i];
        s += bf16(a) * b.x + bf16(a >> 16) * b.y;
    }
#pragma unroll
    for (int o = 16; o; o >>= 1) s = sum_xor(s, o);
    if (l == 0) y[(u64)blockIdx.y * stride + r] = s;
}

// The same for 4 tokens per block, so that the weights are read once. Grid (rows / 8, tokens / 4). 256 threads.
KERNEL mm4_bf16(const u32 *W, const float *x, float *y, int rows, int cols, int stride, int tokens) {
    static __shared__ float2 v[4][1024];
    const int r = blockIdx.x * 8 + (threadIdx.x >> 5), l = threadIdx.x & 31, t0 = blockIdx.y * 4, n = min(4, tokens - t0);
    const u32 *w = W + (u64)r * (cols / 2);
    float s[4] = {0, 0, 0, 0};
    for (int c = 0; c < cols / 2; c += 1024) {
        const int most = min(1024, cols / 2 - c);
        if (c) __syncthreads();
        for (int t = 0; t < n; t++)
            for (int i = threadIdx.x; i < most; i += 256) v[t][i] = ((const float2 *)(x + (u64)(t0 + t) * cols))[c + i];
        __syncthreads();
        if (r < rows)
            for (int i = l; i < most; i += 32) {
                const u32 a = w[c + i];
#pragma unroll
                for (int t = 0; t < 4; t++) s[t] += bf16(a) * v[t][i].x + bf16(a >> 16) * v[t][i].y;
            }
    }
    if (r >= rows) return;
    for (int t = 0; t < n; t++) {
        float o = s[t];
#pragma unroll
        for (int k = 16; k; k >>= 1) o = sum_xor(o, k);
        if (l == 0) y[(u64)(t0 + t) * stride + r] = o;
    }
}
