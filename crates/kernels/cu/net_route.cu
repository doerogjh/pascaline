// Which experts a token gets, and what happens to their results. The products are in net_moe.cuh.
#include "common.cuh"

// y = W x with an F32 matrix. A block does 8 rows for up to 8 tokens. Grid (rows / 8, tokens / 8), rounded up. 256 threads.
KERNEL net_router(const float *W, const float *x, float *y, int rows, int cols, int tokens) {
    static __shared__ float v[8][256];
    const int i = threadIdx.x, r = blockIdx.x * 8 + (i >> 5), l = i & 31, t0 = blockIdx.y * 8, n = min(8, tokens - t0);
    float a[8];
#pragma unroll
    for (int t = 0; t < 8; t++) a[t] = 0;
    const float *w = W + (u64)min(r, rows - 1) * cols;
    for (int c = 0; c < cols; c += 256) {
        if (c) __syncthreads();
#pragma unroll
        for (int t = 0; t < 8; t++) v[t][i] = t < n && c + i < cols ? x[(u64)(t0 + t) * cols + c + i] : 0;
        __syncthreads();
#pragma unroll
        for (int k = l; k < 256; k += 32) {
            const float f = c + k < cols ? w[c + k] : 0;
#pragma unroll
            for (int t = 0; t < 8; t++) a[t] = fmaf(f, v[t][k], a[t]);
        }
    }
    for (int t = 0; t < n; t++) {
        float o = a[t];
#pragma unroll
        for (int k = 16; k; k >>= 1) o = sum_xor(o, k);
        if (l == 0 && r < rows) y[(u64)(t0 + t) * rows + r] = o;
    }
}

// The `per` best experts of up to 256, at most 8, and their weights. One warp per token.
// MODE 0: softmax over the chosen ones, 1: softmax over all, 2: sigmoid divided by the sum of the chosen ones; there `bias` takes part in the
// choice only. All times `factor` and, if it is not null, `scale` of the expert.
// The ids go to VRAM for the expert kernels and to host memory for the CPU.
KERNEL net_route(const float *logits, const float *bias, const float *scale, u8 *ids, float *wt, u8 *ids_host, float *wt_host, int experts, int per, int mode, float factor) {
    const float *l = logits + (u64)blockIdx.x * experts;
    const int lane = threadIdx.x;
    float v[8], best[8];
    int id[8];
#pragma unroll
    for (int i = 0; i < 8; i++) {
        const int e = lane * 8 + i;
        v[i] = -1e30f;
        if (e < experts) {
            v[i] = l[e];
            if (mode == 2) v[i] = 1.0f / (1.0f + expf(-v[i])) + (bias ? bias[e] : 0);
        }
    }
#pragma unroll
    for (int k = 0; k < 8; k++) {
        float b = v[0];
        int bi = 0;
#pragma unroll
        for (int i = 1; i < 8; i++)
            if (v[i] > b) b = v[i], bi = i;
        bi += lane * 8;
#pragma unroll
        for (int o = 16; o; o >>= 1) {
            const float c = __shfl_xor_sync(~0u, b, o);
            const int ci = __shfl_xor_sync(~0u, bi, o);
            if (c > b || (c == b && ci < bi)) b = c, bi = ci;
        }
        best[k] = b, id[k] = bi;
#pragma unroll
        for (int i = 0; i < 8; i++)
            if (bi == lane * 8 + i) v[i] = -1e30f;
    }
    float all = 0;
    if (mode == 1) {
        for (int e = lane; e < experts; e += 32) all += expf(l[e] - best[0]);
#pragma unroll
        for (int o = 16; o; o >>= 1) all = sum_xor(all, o);
    }
    if (lane) return;
    float e[8], s = 0;
    // whole loops: an index that is not known would put the arrays into local memory
#pragma unroll
    for (int k = 0; k < 8; k++) {
        e[k] = k >= per ? 0 : mode == 2 ? 1.0f / (1.0f + expf(-l[id[k]])) : expf(best[k] - best[0]);
        s += e[k];
    }
    if (mode == 1) s = all;
    if (mode == 2) s = fmaxf(s, 6.103515625e-5f);
#pragma unroll
    for (int k = 0; k < 8; k++) {
        if (k >= per) break;
        const int i = blockIdx.x * per + k;
        const float w = e[k] / s * factor * (scale ? scale[id[k]] : 1.0f);
        ids[i] = id[k], ids_host[i] = id[k];
        wt[i] = w, wt_host[i] = w;
    }
}

// y[t] = sum over the lookups of token t that ran here of weight * parts. Grid (cols / 256, tokens).
KERNEL net_sum(const float *parts, const float *wt, const u8 *here, float *y, int cols, int per) {
    const int r = blockIdx.x * 256 + threadIdx.x, t = blockIdx.y;
    float v = 0;
    for (int k = 0; k < per; k++)
        if (here[t * per + k]) v += wt[t * per + k] * parts[(u64)(t * per + k) * cols + r];
    y[(u64)t * cols + r] = v;
}

// y = y / rms(y) * w1 + (a + b) / rms(a + b) * w2, one block per token; `b` may be null. At most 3072 values.
KERNEL net_join(float *y, const float *a, const float *b, const float *w1, const float *w2, int n, int np, float eps) {
    static __shared__ float v[3072], r[16];
    const int i = threadIdx.x;
    if (np > 3072) return;
    const u64 at = (u64)blockIdx.x * np;
    float s = 0, z = 0;
    for (int j = i; j < n; j += 256) {
        const float f = a[at + j] + (b ? b[at + j] : 0), g = y[at + j];
        v[j] = f;
        s += g * g, z += f * f;
    }
#pragma unroll
    for (int o = 16; o; o >>= 1) s = sum_xor(s, o), z = sum_xor(z, o);
    if ((i & 31) == 0) r[i >> 5] = s, r[8 + (i >> 5)] = z;
    __syncthreads();
    s = z = 0;
#pragma unroll
    for (int j = 0; j < 8; j++) s += r[j], z += r[8 + j];
    s = rsqrtf(s / n + eps), z = rsqrtf(z / n + eps);
    for (int j = i; j < n; j += 256) y[at + j] = y[at + j] * s * w1[j] + v[j] * z * w2[j];
}

// Changes of the table of addresses: pairs of index and address.
KERNEL net_table(u64 *table, const u64 *list, int n) {
    for (int i = threadIdx.x; i < n; i += 256) table[list[2 * i]] = list[2 * i + 1];
}
