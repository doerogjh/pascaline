// Shared helpers. Everything here targets sm_61 only.
#pragma once
typedef unsigned char u8;
typedef unsigned short u16;
typedef unsigned int u32;
typedef unsigned long long u64;

#define DEV static __device__ __forceinline__
#define KERNEL extern "C" __global__ void

// Four int8 products and one int32 sum: the only integer multiply that runs at full rate on Pascal.
DEV int dp4a(u32 a, u32 b, int c) {
    int d;
    asm("dp4a.s32.s32 %0, %1, %2, %3;" : "=r"(d) : "r"(a), "r"(b), "r"(c));
    return d;
}

DEV float sum_xor(float v, int o) { return v + __shfl_xor_sync(~0u, v, o); }

// Nearest integer for |v| < 2^22, without a quarter-rate cvt.
DEV int iround(float v) { return __float_as_int(v + 12582912.0f) - 0x4B400000; }

// Quantizes 32 neighbouring values, one per lane: int8 with one scale, plus the sums of both halves.
DEV void quant32(float v, signed char *q, float *s, short *m) {
    const int l = threadIdx.x & 31;
    float a = fabsf(v);
#pragma unroll
    for (int o = 16; o; o >>= 1) a = fmaxf(a, __shfl_xor_sync(~0u, a, o));
    const int i = a > 0 ? iround(v * (127.0f / a)) : 0;
    q[l] = i;
    int c = i;
#pragma unroll
    for (int o = 8; o; o >>= 1) c += __shfl_xor_sync(~0u, c, o);
    if ((l & 15) == 0) m[l >> 4] = c;
    if (l == 0) *s = a * (1.0f / 127.0f);
}
