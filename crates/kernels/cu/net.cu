// Everything between the matrix products of `engine::net`. Rows of x have `np` values, a multiple of 256, of which the model
// knows the first `n`; the others stay 0.
#include "common.cuh"

DEV float sum_block(float v, int warps) {
    static __shared__ float r[16];
#pragma unroll
    for (int o = 16; o; o >>= 1) v = sum_xor(v, o);
    if ((threadIdx.x & 31) == 0) r[threadIdx.x >> 5] = v;
    __syncthreads();
    float a = 0;
    for (int i = 0; i < warps; i++) a += r[i];
    __syncthreads();
    return a;
}

enum { NORM = 1, POST = 2 };

// Closes one half of a layer and opens the next, one block of 256 threads per token:
//   r = y + y2 + extra                          (each may be null)
//   r = r / rms(r) * post                       with POST; `post` may be null
//   x = (x + r * scale) * after
//   out = x / rms(x) * w + shift                with NORM, else out = x * w + shift; `w` and `shift` may be null
//   q, s, m = int8 form of out
// `out` gets the values before they are multiplied by w, `host` the result. `post` works without POST too.
// A row of y has `ystride` values. `np` must not be more than WIDEST.
enum { WIDEST = 8192 };
KERNEL net_prep(float *x, const float *y, const float *y2, const float *extra, const float *post, const float *w, const float *shift, float *out, float *host, signed char *q,
                float *s, short *m, int n, int np, int ystride, float scale, float after, float eps, float eps_post, int flags) {
    static __shared__ float v[WIDEST];
    if (np > WIDEST) return; // an address outside of shared memory would stop the GPU
    const int i = threadIdx.x, t = blockIdx.x;
    const u64 at = (u64)t * np, from = (u64)t * ystride;
    float a = 0, k = scale;
    if (y || y2 || extra) {
        for (int j = i; j < np; j += 256) {
            float r = 0;
            if (j < n) {
                if (y) r = y[from + j];
                if (y2) r += y2[at + j];
                if (extra) r += extra[at + j];
            }
            v[j] = r, a += r * r;
        }
        if (flags & POST) k *= rsqrtf(sum_block(a, 8) / n + eps_post);
        a = 0;
        for (int j = i; j < np; j += 256) {
            float r = v[j] * k;
            if (post && j < n) r *= post[j];
            x[at + j] = r = (x[at + j] + r) * after;
            v[j] = r, a += r * r;
        }
    } else {
        for (int j = i; j < np; j += 256) {
            const float r = x[at + j] * after;
            if (after != 1.0f) x[at + j] = r;
            v[j] = r, a += r * r;
        }
    }
    const float f = flags & NORM ? rsqrtf(sum_block(a, 8) / n + eps) : 1.0f;
    for (int j = i; j < np; j += 256) {
        float r = v[j] * f;
        if (out) out[at + j] = r;
        if (w && j < n) r *= w[j];
        if (shift && j < n) r += shift[j];
        if (host) host[at + j] = r;
        const u64 c = (at + j) >> 5;
        quant32(r, q + c * 32, s + c, m + c * 2);
    }
}

// The hidden values of a feed forward as int8. A row of `y` has the gate's results and, `up` values later, those of up.
// MODE 0: silu(g) * u, 1: gelu(g) * u, 2: relu(g)^2. The first `ff` of `ffp` values exist. Grid (ffp / 256, tokens). 256 threads.
template <int MODE> DEV void act(const float *y, int up, int stride, signed char *q, float *s, short *m, int ff, int ffp) {
    const int i = blockIdx.x * 256 + threadIdx.x;
    float v = 0;
    if (i < ff) {
        y += (u64)blockIdx.y * stride + i;
        const float g = *y;
        if constexpr (MODE == 0) v = g / (1.0f + expf(-g)) * y[up];
        else if constexpr (MODE == 1) v = 0.5f * g * (1.0f + tanhf(0.79788456080286541643f * g * (1.0f + 0.044715f * g * g))) * y[up];
        else v = g > 0 ? g * g : 0;
    }
    const u64 c = ((u64)blockIdx.y * ffp + i) >> 5;
    quant32(v, q + c * 32, s + c, m + c * 2);
}
KERNEL net_silu(const float *y, int up, int stride, signed char *q, float *s, short *m, int ff, int ffp) { act<0>(y, up, stride, q, s, m, ff, ffp); }
KERNEL net_gelu(const float *y, int up, int stride, signed char *q, float *s, short *m, int ff, int ffp) { act<1>(y, up, stride, q, s, m, ff, ffp); }
KERNEL net_relu2(const float *y, int up, int stride, signed char *q, float *s, short *m, int ff, int ffp) { act<2>(y, up, stride, q, s, m, ff, ffp); }

DEV float half_of(u32 bits) {
    float f;
    asm("cvt.f32.f16 %0, %1;" : "=f"(f) : "h"((u16)bits));
    return f;
}

// What every layer of Gemma 4 E adds about the tokens themselves, 256 values per layer:
//   out[layer][token] = p / rms(p) * w * scale + tok[token][layer], with p = W x
// W is FP16 and lies as [layer][column][256 rows]. A layer of `out` has room for `most` tokens. Grid (layers, tokens / 8).
KERNEL net_own(const u16 *W, const float *x, const float *tok, const float *w, float *out, int cols, int tokens, int most, float eps, float scale) {
    static __shared__ float v[8][256];
    const int i = threadIdx.x, l = blockIdx.x, t0 = blockIdx.y * 8, here = min(8, tokens - t0);
    float a[8];
#pragma unroll
    for (int j = 0; j < 8; j++) a[j] = 0;
    W += (u64)l * cols * 256 + i;
    for (int c = 0; c < cols; c += 256) {
#pragma unroll
        for (int j = 0; j < 8; j++) v[j][i] = j < here ? x[(u64)(t0 + j) * cols + c + i] : 0;
        __syncthreads();
#pragma unroll 16
        for (int k = 0; k < 256; k++) {
            const float f = half_of(W[(c + k) * 256]);
#pragma unroll
            for (int j = 0; j < 8; j++) a[j] = fmaf(f, v[j][k], a[j]);
        }
        __syncthreads();
    }
    for (int j = 0; j < here; j++) {
        const float f = rsqrtf(sum_block(a[j] * a[j], 8) / 256 + eps);
        out[((u64)l * most + t0 + j) * 256 + i] = a[j] * f * w[i] * scale + tok[((u64)(t0 + j) * gridDim.x + l) * 256 + i];
    }
}

// l = cap * tanh(l * scale / cap). Grid (rows / 256, tokens).
KERNEL net_cap(float *l, int rows, float scale, float cap) {
    const int i = blockIdx.x * 256 + threadIdx.x;
    if (i >= rows) return;
    l += (u64)blockIdx.y * rows + i;
    *l = cap * tanhf(*l * (scale / cap));
}

// Rows `ids` of a packed matrix in the order of the words in a tile, to host memory. `words` lines per block, `half`: with FP16 odds.
// A row of `out` has nb * words words, then nb half words. Grid (tokens). 256 threads.
KERNEL net_rows(const u32 *W0, const u32 *ids, u32 *out, int nb, int words, int half, int bytes) {
    const u32 id = ids[blockIdx.x], lane = id & 31;
    const u32 *w = W0 + (u64)(id >> 5) * nb * 8 * bytes;
    out += (u64)blockIdx.x * ((nb * bytes + 3) >> 2);
    for (int j = threadIdx.x; j < nb * words; j += 256) out[j] = w[32 * j + lane];
    if (half) {
        const u16 *odd = (const u16 *)(w + nb * words * 32) + lane;
        u16 *o = (u16 *)(out + nb * words);
        for (int j = threadIdx.x; j < nb; j += 256) o[j] = odd[32 * j];
    }
}

// y += x. Grid (n / 1024). 256 threads.
KERNEL net_add(float *y, const float *x, int n) {
    for (int i = blockIdx.x * 1024 + threadIdx.x; i < min(n, (int)(blockIdx.x + 1) * 1024); i += 256) y[i] += x[i];
}

// y = W x for an FP16 matrix that lies as [256 rows][column][row]. A block has 128 rows, two threads share one. Grid (rows / 128, tokens / 8).
KERNEL net_full(const u16 *W, const float *x, float *y, int cols, int rows, int tokens) {
    static __shared__ float v[8][256];
    const int i = threadIdx.x & 127, part = threadIdx.x >> 7, r0 = blockIdx.x * 128, t0 = blockIdx.y * 8, here = min(8, tokens - t0);
    float a[8];
#pragma unroll
    for (int j = 0; j < 8; j++) a[j] = 0;
    W += (u64)(r0 >> 8) * cols * 256 + (r0 & 128) + i;
    for (int c = 0; c < cols; c += 256) {
#pragma unroll
        for (int j = 0; j < 8; j++) v[j][threadIdx.x] = j < here ? x[(u64)(t0 + j) * cols + c + threadIdx.x] : 0;
        __syncthreads();
#pragma unroll 16
        for (int k = part * 128; k < part * 128 + 128; k++) {
            const float f = half_of(W[(c + k) * 256]);
#pragma unroll
            for (int j = 0; j < 8; j++) a[j] = fmaf(f, v[j][k], a[j]);
        }
        __syncthreads();
    }
#pragma unroll
    for (int j = 0; j < 8; j++) v[j][threadIdx.x] = a[j];
    __syncthreads();
    if (part == 0)
        for (int j = 0; j < here; j++) y[(u64)(t0 + j) * rows + r0 + i] = v[j][i] + v[j][i + 128];
}

// Dory 2 runs its middle layers several times. This happens before the first round, between two, and after the last:
//   FIRST: in = h = x, l = h + in, x = l
//   else   h += sigmoid(p + bias) * rate * (x - h), where p = W l;  then x = h with LAST, or
//          l = h + in, x = l / rms(l) * w + shift + mix * in
// One block of 256 threads per token.
enum { FIRST = 1, LAST = 2 };
KERNEL net_round(float *x, float *h, float *in, float *l, const float *p, const float *bias, const float *rate, const float *w, const float *shift,
                 const float *mix, int n, float eps, int flags) {
    static __shared__ float v[WIDEST];
    if (n > WIDEST) return;
    const int i = threadIdx.x;
    const u64 at = (u64)blockIdx.x * n;
    float a = 0;
    x += at, h += at, in += at, l += at, p += at;
    for (int j = i; j < n; j += 256) {
        if (flags & FIRST) {
            const float s = x[j];
            in[j] = s, h[j] = s, l[j] = s + s, x[j] = s + s;
            continue;
        }
        float s = h[j];
        s += rate[j] / (1.0f + expf(-(p[j] + bias[j]))) * (x[j] - s);
        h[j] = s;
        if (flags & LAST) {
            x[j] = s;
            continue;
        }
        s += in[j];
        l[j] = s, v[j] = s, a += s * s;
    }
    if (flags) return;
    const float f = rsqrtf(sum_block(a, 8) / n + eps);
    for (int j = i; j < n; j += 256) x[j] = v[j] * f * w[j] + shift[j] + mix[j] * in[j];
}
