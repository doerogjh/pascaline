//! The kernels for every x86-64 CPU. They use SSE2 only, which belongs to x86-64.
//!
//! The integers are exact, and the float operations are the ones of `avx2.rs` in the same order, with `fma` in the place of
//! the instruction. So both versions give the same bits.
use crate::*;
use std::arch::x86_64::*;

/// a * b + c, rounded once.
///
/// The product of two f32 is exact in f64. Rounding the sum to f64 and then to f32 differs from rounding once only if the f64
/// lies exactly between two f32 although the true sum does not; those rare cases go through `exact`.
#[inline(always)]
fn fma(a: __m128, b: __m128, c: __m128) -> __m128 {
    unsafe {
        let half = |a: __m128, b: __m128, c: __m128| _mm_add_pd(_mm_mul_pd(_mm_cvtps_pd(a), _mm_cvtps_pd(b)), _mm_cvtps_pd(c));
        let high = |v| _mm_movehl_ps(v, v);
        let (l, h) = (half(a, b, c), half(high(a), high(b), high(c)));
        // the 29 bits that f32 does not have; the upper word is never equal
        let (mask, tie) = (_mm_set1_epi64x(0x1FFF_FFFF), _mm_set1_epi64x(0x1_1000_0000));
        let between = |s: __m128d| _mm_cmpeq_epi32(_mm_and_si128(_mm_castpd_si128(s), mask), tie);
        if _mm_movemask_epi8(_mm_or_si128(between(l), between(h))) != 0 {
            return exact(a, b, c);
        }
        _mm_movelh_ps(_mm_cvtpd_ps(l), _mm_cvtpd_ps(h))
    }
}

/// `fma` without its shortcut: the sum is rounded to f64 so that its last bit tells whether something was cut off.
#[cold]
#[inline(never)]
fn exact(a: __m128, b: __m128, c: __m128) -> __m128 {
    let f = |v: __m128| unsafe { std::mem::transmute::<__m128, [f32; 4]>(v) };
    let (a, b, c) = (f(a), f(b), f(c));
    let r: [f32; 4] = std::array::from_fn(|i| {
        let (p, c) = (a[i] as f64 * b[i] as f64, c[i] as f64);
        let s = p + c;
        let t = s - p;
        let lost = (p - (s - t)) + (c - t);
        if lost != 0.0 && s.is_finite() && s.to_bits() & 1 == 0 {
            return f64::from_bits(if (lost > 0.0) == (s > 0.0) { s.to_bits() + 1 } else { s.to_bits() - 1 }) as f32;
        }
        s as f32
    });
    unsafe { std::mem::transmute(r) }
}

#[inline(always)]
fn minus(v: __m128) -> __m128 {
    unsafe { _mm_xor_ps(v, _mm_set1_ps(-0.0)) }
}

/// Activations as int8 with one scale per 32 values.
pub fn quantize(x: &[f32], q: &mut [V32], s: &mut [f32]) {
    for ((x, q), s) in x.as_chunks::<32>().0.iter().zip(q).zip(s) {
        unsafe {
            let v: [__m128; 8] = std::array::from_fn(|i| _mm_loadu_ps(x.as_ptr().add(4 * i)));
            let abs = _mm_castsi128_ps(_mm_set1_epi32(0x7fff_ffff));
            let m = v.iter().fold(_mm_setzero_ps(), |m, &v| _mm_max_ps(m, _mm_and_ps(v, abs)));
            let m = _mm_max_ps(m, _mm_movehl_ps(m, m));
            let a = _mm_cvtss_f32(_mm_max_ss(m, _mm_shuffle_ps::<1>(m, m)));
            *s = a * (1.0 / 127.0);
            let k = _mm_set1_ps(if a > 0.0 { 127.0 / a } else { 0.0 });
            let i = v.map(|v| _mm_cvtps_epi32(_mm_mul_ps(v, k)));
            for (o, i) in i.as_chunks::<4>().0.iter().enumerate() {
                let p = _mm_packs_epi16(_mm_packs_epi32(i[0], i[1]), _mm_packs_epi32(i[2], i[3]));
                _mm_store_si128(q.0.as_mut_ptr().add(16 * o).cast(), p);
            }
        }
    }
}

/// Four rows of one word, rows `4 * r..4 * r + 4` of the tile.
#[inline(always)]
unsafe fn word(p: *const u8, j: usize, r: usize) -> __m128i {
    unsafe { _mm_load_si128(p.add(128 * j + 16 * r).cast()) }
}

#[inline(always)]
fn right16(v: __m128i, n: usize) -> __m128i {
    unsafe { _mm_srl_epi16(v, _mm_cvtsi32_si128(n as i32)) }
}

#[inline(always)]
fn right32(v: __m128i, n: usize) -> __m128i {
    unsafe { _mm_srl_epi32(v, _mm_cvtsi32_si128(n as i32)) }
}

#[inline(always)]
fn low(v: __m128i, m: i32) -> __m128i {
    unsafe { _mm_and_si128(v, _mm_set1_epi32(m)) }
}

/// Products of 32-bit numbers where `a` fits into 16 bits with a sign and `b` into 15 bits, or is the lower half of a small negative number.
#[inline(always)]
fn small(a: __m128i, b: __m128i) -> __m128i {
    unsafe { _mm_madd_epi16(a, _mm_and_si128(b, _mm_set1_epi32(0xFFFF))) }
}

/// Products of 32-bit numbers. SSE2 only has them for every other lane.
#[inline(always)]
fn wide(a: __m128i, b: __m128i) -> __m128i {
    unsafe {
        let (even, odd) = (_mm_mul_epu32(a, b), _mm_mul_epu32(_mm_srli_epi64::<32>(a), _mm_srli_epi64::<32>(b)));
        _mm_unpacklo_epi32(_mm_shuffle_epi32::<0b1000>(even), _mm_shuffle_epi32::<0b1000>(odd))
    }
}

/// The activations of a block as 16-bit numbers.
struct Block {
    /// Of every 4 columns the first and third, and the second and fourth, repeated for 4 rows.
    even: [__m128i; 64],
    odd: [__m128i; 64],
    /// 8 columns.
    eight: [__m128i; 32],
    /// Sums of 16 columns.
    sum: [i32; 16],
}

impl Block {
    #[inline(always)]
    unsafe fn new(x: *const V32) -> Block {
        unsafe {
            let x: *const i8 = x.cast();
            let four = |j: usize| _mm_set1_epi32(x.add(4 * j).cast::<i32>().read());
            Block {
                even: std::array::from_fn(|j| _mm_srai_epi16::<8>(_mm_slli_epi16::<8>(four(j)))),
                odd: std::array::from_fn(|j| _mm_srai_epi16::<8>(four(j))),
                eight: std::array::from_fn(|j| {
                    let v = _mm_loadl_epi64(x.add(8 * j).cast());
                    _mm_srai_epi16::<8>(_mm_unpacklo_epi8(v, v))
                }),
                sum: std::array::from_fn(|j| (0..16).map(|i| *x.add(16 * j + i) as i32).sum()),
            }
        }
    }

    /// 4 columns of 4 rows, bytes without a sign, times the activations from column `4 * j` on.
    #[inline(always)]
    fn dot(&self, v: __m128i, j: usize) -> __m128i {
        unsafe { _mm_add_epi32(_mm_madd_epi16(_mm_and_si128(v, _mm_set1_epi16(255)), self.even[j]), _mm_madd_epi16(_mm_srli_epi16::<8>(v), self.odd[j])) }
    }

    /// The same for bytes with a sign.
    #[inline(always)]
    fn signed(&self, v: __m128i, j: usize) -> __m128i {
        unsafe { _mm_add_epi32(_mm_madd_epi16(_mm_srai_epi16::<8>(_mm_slli_epi16::<8>(v)), self.even[j]), _mm_madd_epi16(_mm_srai_epi16::<8>(v), self.odd[j])) }
    }
}

/// One block of 256 columns of 4 Q3_K rows. Word j, field f holds the columns 4 * j + 32 * f onwards.
#[inline(always)]
unsafe fn q3k(p: *const u8, r: usize, x: &Block, xs: *const f32) -> __m128 {
    unsafe {
        let mut sum = _mm_setzero_ps();
        for h in 0..8 {
            let mut i = _mm_setzero_si128();
            for g in 0..2 {
                let mut a = _mm_setzero_si128();
                for k in 4 * g..4 * g + 4 {
                    let lo = _mm_and_si128(right16(word(p, 8 + h / 4 * 8 + k, r), 2 * (h % 4)), _mm_set1_epi8(3));
                    let hi = _mm_and_si128(right16(word(p, k, r), h), _mm_set1_epi8(1));
                    a = _mm_add_epi32(a, x.dot(_mm_or_si128(lo, _mm_slli_epi16::<2>(hi)), 8 * h + k));
                }
                let n = 2 * h + g;
                // a value v stands for v - 4
                let a = _mm_sub_epi32(a, _mm_set1_epi32(4 * x.sum[n]));
                let lo = low(right32(word(p, 24 + n % 8 / 4, r), 8 * (n % 4) + 4 * (n / 8)), 15);
                let hi = low(right32(word(p, 26, r), 8 * (n % 4) + 2 * (n / 4)), 3);
                let s = _mm_sub_epi32(_mm_or_si128(lo, _mm_slli_epi32::<4>(hi)), _mm_set1_epi32(32));
                i = _mm_add_epi32(i, small(a, s));
            }
            sum = fma(_mm_cvtepi32_ps(i), _mm_set1_ps(*xs.add(h)), sum);
        }
        sum
    }
}

/// The same for Q2_K: values 0..3 with a scale and an offset per 16 columns, words 4..19 hold the values.
#[inline(always)]
unsafe fn q2k(p: *const u8, r: usize, x: &Block, xs: *const f32) -> __m128 {
    unsafe {
        let (mut sum, mut off) = (_mm_setzero_ps(), _mm_setzero_ps());
        for h in 0..8 {
            let (mut i, mut k) = (_mm_setzero_si128(), _mm_setzero_si128());
            for g in 0..2 {
                let mut a = _mm_setzero_si128();
                for w in 4 * g..4 * g + 4 {
                    a = _mm_add_epi32(a, x.dot(_mm_and_si128(right16(word(p, 4 + h / 4 * 8 + w, r), 2 * (h % 4)), _mm_set1_epi8(3)), 8 * h + w));
                }
                let n = 2 * h + g;
                let s = right32(word(p, n / 4, r), 8 * (n % 4));
                i = _mm_add_epi32(i, small(a, low(s, 15)));
                k = _mm_add_epi32(k, small(_mm_set1_epi32(x.sum[n]), low(_mm_srli_epi32::<4>(s), 15)));
            }
            let xs = _mm_set1_ps(*xs.add(h));
            sum = fma(_mm_cvtepi32_ps(i), xs, sum);
            off = fma(_mm_cvtepi32_ps(k), xs, off);
        }
        let (d, m) = halves(word(p, 20, r));
        fma(sum, d, minus(_mm_mul_ps(off, m)))
    }
}

/// The same for Q4_K and Q5_K (`FIVE`): values without a sign, with a 6-bit scale and offset per 32 columns. Word 0 holds both FP16
/// factors, 1..3 the scales; then come the fifth bits of Q5_K, and 8 words for every 64 columns.
#[inline(always)]
unsafe fn q45k<const FIVE: bool>(p: *const u8, r: usize, x: &Block, xs: *const f32) -> __m128 {
    unsafe {
        let (mut sum, mut off) = (_mm_setzero_ps(), _mm_setzero_ps());
        // the lower four fields are whole, the upper four are split over two words
        let six = |lo: __m128i, hi: __m128i| {
            let top = _mm_srli_epi32::<2>(_mm_and_si128(lo, _mm_set1_epi8(0xC0u8 as i8)));
            [_mm_and_si128(lo, _mm_set1_epi8(0x3F)), _mm_or_si128(_mm_and_si128(hi, _mm_set1_epi8(15)), top)]
        };
        let c = word(p, 3, r);
        let (sc, mn) = (six(word(p, 1, r), c), six(word(p, 2, r), _mm_srli_epi16::<4>(c)));
        for g in 0..8 {
            let mut i = _mm_setzero_si128();
            for k in 0..8 {
                let mut v = _mm_and_si128(right16(word(p, if FIVE { 12 } else { 4 } + g / 2 * 8 + k, r), 4 * (g % 2)), _mm_set1_epi8(15));
                if FIVE {
                    v = _mm_or_si128(v, _mm_slli_epi16::<4>(_mm_and_si128(right16(word(p, 4 + k, r), g), _mm_set1_epi8(1))));
                }
                i = _mm_add_epi32(i, x.dot(v, 8 * g + k));
            }
            let field = |v: &[__m128i; 2]| low(right32(v[g / 4], 8 * (g % 4)), 63);
            let xs = _mm_set1_ps(*xs.add(g));
            sum = fma(_mm_cvtepi32_ps(wide(i, field(&sc))), xs, sum);
            off = fma(_mm_cvtepi32_ps(small(_mm_set1_epi32(x.sum[2 * g] + x.sum[2 * g + 1]), field(&mn))), xs, off);
        }
        let (d, m) = halves(word(p, 0, r));
        fma(sum, d, minus(_mm_mul_ps(off, m)))
    }
}

/// Four FP16 numbers in the lower halves of the lanes.
#[inline(always)]
fn f16s(v: __m128i) -> __m128 {
    unsafe {
        // the bits of the number, moved to where f32 has them, are 2^112 times too small; the product is exact, for tiny ones too
        let f = _mm_mul_ps(_mm_castsi128_ps(_mm_slli_epi32::<13>(low(v, 0x7FFF))), _mm_set1_ps(f32::from_bits(0x7780_0000)));
        _mm_or_ps(f, _mm_castsi128_ps(_mm_slli_epi32::<16>(low(v, 0x8000))))
    }
}

/// The two FP16 values in every word.
#[inline(always)]
fn halves(v: __m128i) -> (__m128, __m128) {
    (f16s(v), f16s(unsafe { _mm_srli_epi32::<16>(v) }))
}

/// 7 sign bits; the eighth makes the number of minus signs even.
#[inline(always)]
fn even(v: u32) -> u32 {
    let s = v & 127;
    let e = s ^ s >> 4;
    let e = e ^ e >> 2;
    s | ((e ^ e >> 1) & 1) << 7
}

/// The same for the formats with a codebook: every 8 columns are an entry (IQ1, IQ2) or two (IQ3), and 8 sign bits.
#[inline(always)]
unsafe fn iq<const F: u8>(p: *const u8, r: usize, grid: *const u8, x: &Block, xs: *const f32) -> __m128 {
    unsafe {
        let mut sum = _mm_setzero_ps();
        let bits = _mm_setr_epi16(1, 2, 4, 8, 16, 32, 64, 128);
        let eight = |w: &dyn Fn(usize) -> u32, i: usize| {
            let (at, sign);
            let mut at2 = 0;
            match F {
                XS => {
                    let u = w(i / 2) >> (16 * (i % 2));
                    (at, sign) = (u & 511, even(u >> 9));
                }
                XXS => (at, sign) = (w(i / 4 * 2) >> (8 * (i % 4)) & 255, even(w(i / 4 * 2 + 1) >> (7 * (i % 4)))),
                ONE => {
                    let h = w(8 + i / 8) >> (4 * (i % 8));
                    (at, sign) = (w(i / 4) >> (8 * (i % 4)) & 255 | (h & 7) << 8, h >> 3 & 1);
                }
                XXS3 | S3 => {
                    let v = w(i / 2) >> (16 * (i % 2));
                    let h = if F == S3 { w(16 + i / 16) >> (2 * (i % 16)) } else { 0 };
                    (at, at2) = (v & 255 | (h & 1) << 8, v >> 8 & 255 | (h & 2) << 7);
                    sign = if F == S3 { w(18 + i / 4) >> (8 * (i % 4)) } else { even(w(16 + i / 4) >> (7 * (i % 4))) };
                }
                _ => {
                    let hi = w(16 + i / 16) >> (2 * (i % 16)) & 3;
                    (at, sign) = (w(i / 4) >> (8 * (i % 4)) & 255 | hi << 8, w(8 + i / 4) >> (8 * (i % 4)));
                }
            }
            let v = if F == XXS3 || F == S3 {
                let g = |i: u32| _mm_cvtsi32_si128(*grid.cast::<i32>().add(i as usize));
                _mm_unpacklo_epi32(g(at), g(at2))
            } else {
                _mm_loadl_epi64(grid.add(8 * at as usize).cast())
            };
            let v = _mm_srai_epi16::<8>(_mm_unpacklo_epi8(v, v));
            let v = if F == ONE {
                // the sign is that of the 1/8 which all 8 values are moved by
                _mm_add_epi16(v, _mm_set1_epi16(1 - 2 * sign as i16))
            } else {
                let m = _mm_cmpeq_epi16(_mm_and_si128(_mm_set1_epi16(sign as i16), bits), bits);
                _mm_sub_epi16(_mm_xor_si128(v, m), m)
            };
            _mm_madd_epi16(v, x.eight[i])
        };
        for h in 0..8 {
            let row: [__m128i; 4] = std::array::from_fn(|k| {
                let w = |j: usize| *p.add(128 * j + 16 * r + 4 * k).cast::<u32>();
                let mut all = _mm_setzero_si128();
                for n in 2 * h..2 * h + 2 {
                    let s = match F {
                        XXS => w(n / 2 * 2 + 1) >> 28,
                        ONE => w(12 + n / 8) >> (n / 4 % 2 * 16 + 3 * (n % 4)) & 7,
                        XXS3 => w(16 + n / 2) >> 28,
                        S3 => w(26) >> (4 * (n / 2)) & 15,
                        _ => w(if F == XS { 16 } else { 18 } + n / 8) >> (4 * (n % 8)) & 15,
                    };
                    let v = _mm_add_epi32(eight(&w, 2 * n), eight(&w, 2 * n + 1));
                    all = _mm_add_epi32(all, small(v, _mm_set1_epi32((2 * s + 1) as i32)));
                }
                all
            });
            // the sums inside of the four registers side by side
            let (a, b) = (_mm_unpacklo_epi32(row[0], row[1]), _mm_unpackhi_epi32(row[0], row[1]));
            let (c, d) = (_mm_unpacklo_epi32(row[2], row[3]), _mm_unpackhi_epi32(row[2], row[3]));
            let (a, c) = (_mm_add_epi32(a, b), _mm_add_epi32(c, d));
            let i = _mm_add_epi32(_mm_unpacklo_epi64(a, c), _mm_unpackhi_epi64(a, c));
            sum = fma(_mm_cvtepi32_ps(i), _mm_set1_ps(*xs.add(h)), sum);
        }
        _mm_mul_ps(sum, _mm_set1_ps(match F { XXS3 => 0.25, S3 => 1.0, _ => 0.125 }))
    }
}

/// The same for IQ3_W, where a code n stands for 2 * n - 15.
#[inline(always)]
unsafe fn iq3w(p: *const u8, r: usize, x: &Block, xs: *const f32) -> __m128 {
    unsafe {
        let mut sum = _mm_setzero_ps();
        let sc = word(p, 32, r);
        for g in 0..8 {
            let mut i = _mm_setzero_si128();
            for j in 0..4 {
                let w = word(p, 4 * g + j, r);
                i = _mm_add_epi32(i, x.dot(_mm_and_si128(w, _mm_set1_epi8(15)), 8 * g + 2 * j));
                i = _mm_add_epi32(i, x.dot(_mm_and_si128(_mm_srli_epi16::<4>(w), _mm_set1_epi8(15)), 8 * g + 2 * j + 1));
            }
            let i = _mm_sub_epi32(_mm_slli_epi32::<1>(i), _mm_set1_epi32(15 * (x.sum[2 * g] + x.sum[2 * g + 1])));
            let s = _mm_or_si128(_mm_slli_epi32::<1>(low(right32(sc, 4 * g), 15)), _mm_set1_epi32(1));
            sum = fma(_mm_mul_ps(_mm_cvtepi32_ps(i), _mm_cvtepi32_ps(s)), _mm_set1_ps(*xs.add(g)), sum);
        }
        sum
    }
}

/// The same for the formats of eight groups of 32 columns with a scale each: all small ones, and IQ4_XS.
#[inline(always)]
unsafe fn groups(ty: Ty, p: *const u8, r: usize, x: &Block, xs: *const f32) -> __m128 {
    unsafe {
        let mut sum = _mm_setzero_ps();
        let nibble = |w: usize, n: usize| _mm_and_si128(right16(word(p, w, r), 4 * n), _mm_set1_epi8(15));
        let level = |v: __m128i| std::mem::transmute::<[i8; 16], __m128i>(std::mem::transmute::<__m128i, [u8; 16]>(v).map(|v| LEVEL[v as usize]));
        let scale = |w: usize, b: usize| {
            let (a, c) = halves(word(p, w + b / 2, r));
            if b.is_multiple_of(2) { a } else { c }
        };
        for b in 0..8 {
            let xs = _mm_set1_ps(*xs.add(b));
            let total = x.sum[2 * b] + x.sum[2 * b + 1];
            let mut a = _mm_setzero_si128();
            for j in 0..8 {
                let at = 8 * b + j;
                let v = match ty {
                    Ty::Q4_0 => x.dot(nibble(4 * b + j % 4, j / 4), at),
                    Ty::Q2_0 => x.dot(_mm_and_si128(right16(word(p, b % 2 * 8 + j, r), b / 2 * 2), _mm_set1_epi8(3)), at),
                    Ty::Q8_0 => x.signed(word(p, at, r), at),
                    Ty::Iq4Nl => x.signed(level(nibble(4 * b + j % 4, j / 4)), at),
                    _ => x.signed(level(nibble(2 + 4 * b + j % 4, j / 4)), at),
                };
                a = _mm_add_epi32(a, v);
            }
            let (i, d) = match ty {
                Ty::Q4_0 => (_mm_sub_epi32(a, _mm_set1_epi32(8 * total)), scale(32, b)),
                Ty::Q2_0 => (_mm_sub_epi32(a, _mm_set1_epi32(total)), scale(16, b / 2)),
                Ty::Q8_0 => (a, scale(64, b)),
                Ty::Iq4Nl => (a, scale(32, b)),
                _ => {
                    let (lo, hi) = (low(right32(word(p, 1, r), 4 * b), 15), low(right32(word(p, 0, r), 16 + 2 * b), 3));
                    let k = _mm_sub_epi32(_mm_or_si128(lo, _mm_slli_epi32::<4>(hi)), _mm_set1_epi32(32));
                    sum = fma(_mm_cvtepi32_ps(wide(a, k)), xs, sum);
                    continue;
                }
            };
            sum = fma(_mm_cvtepi32_ps(i), _mm_mul_ps(xs, d), sum);
        }
        if ty == Ty::Iq4Xs { _mm_mul_ps(sum, halves(word(p, 0, r)).0) } else { sum }
    }
}

/// The same for Q6_K: values from -32 to 31 with an int8 scale per 16 columns.
#[inline(always)]
unsafe fn q6k(p: *const u8, r: usize, x: &Block, xs: *const f32) -> __m128 {
    unsafe {
        let mut sum = _mm_setzero_ps();
        for h in 0..8 {
            let (n, q) = (h / 4, h % 4);
            let mut i = _mm_setzero_si128();
            for g in 0..2 {
                let mut a = _mm_setzero_si128();
                for j in 4 * g..4 * g + 4 {
                    let v = _mm_and_si128(right16(word(p, 16 * n + q % 2 * 8 + j, r), q / 2 * 4), _mm_set1_epi8(15));
                    let t = _mm_and_si128(right16(word(p, 32 + 8 * n + j, r), 2 * q), _mm_set1_epi8(3));
                    a = _mm_add_epi32(a, x.signed(_mm_sub_epi8(_mm_or_si128(v, _mm_slli_epi16::<4>(t)), _mm_set1_epi8(32)), 8 * h + j));
                }
                let k = 2 * h + g;
                let s = _mm_srai_epi32::<24>(_mm_sll_epi32(word(p, 48 + k / 4, r), _mm_cvtsi32_si128(24 - 8 * (k as i32 % 4))));
                i = _mm_add_epi32(i, wide(a, s));
            }
            sum = fma(_mm_cvtepi32_ps(i), _mm_set1_ps(*xs.add(h)), sum);
        }
        sum
    }
}

/// One tile of `nb` blocks times the activations.
///
/// # Safety
/// `w` must hold the tile, on a 32-byte boundary, and `x` the activations of `nb` blocks.
pub unsafe fn tile(ty: Ty, w: *const u8, x: &Act, nb: usize, out: &mut [f32; TILE]) {
    unsafe {
        let line = ty.row_bytes(256) / 4 * 128;
        let (odd, gr) = (w.add(nb * line), grids());
        let mut acc = [_mm_setzero_ps(); 8];
        for b in 0..nb {
            let p = w.add(b * line);
            let (q, xs) = (Block::new(x.q.as_ptr().add(8 * b)), x.s.as_ptr().add(8 * b));
            for (r, acc) in acc.iter_mut().enumerate() {
                // as in `avx2`
                for i in line / 64 * r / 8..line / 64 * (r + 1) / 8 {
                    _mm_prefetch::<_MM_HINT_T0>(p.wrapping_add(line + 64 * i).cast());
                }
                let v = match ty {
                    Ty::Q3K => q3k(p, r, &q, xs),
                    Ty::Q2K | Ty::Q4K | Ty::Q5K => {
                        let v = match ty {
                            Ty::Q2K => q2k(p, r, &q, xs),
                            Ty::Q4K => q45k::<false>(p, r, &q, xs),
                            _ => q45k::<true>(p, r, &q, xs),
                        };
                        *acc = _mm_add_ps(*acc, v);
                        continue;
                    }
                    Ty::Q4_0 | Ty::Q8_0 | Ty::Q2_0 | Ty::Iq4Nl | Ty::Iq4Xs => {
                        *acc = _mm_add_ps(*acc, groups(ty, p, r, &q, xs));
                        continue;
                    }
                    Ty::Q6K => q6k(p, r, &q, xs),
                    Ty::Iq2S => iq::<S>(p, r, gr.s.as_ptr().cast(), &q, xs),
                    Ty::Iq2Xs => iq::<XS>(p, r, gr.xs.as_ptr().cast(), &q, xs),
                    Ty::Iq2Xxs => iq::<XXS>(p, r, gr.xxs.as_ptr().cast(), &q, xs),
                    Ty::Iq3Xxs => iq::<XXS3>(p, r, IQ3XXS_GRID.as_ptr().cast(), &q, xs),
                    Ty::Iq3S => iq::<S3>(p, r, IQ3S_GRID.as_ptr().cast(), &q, xs),
                    Ty::Iq3W => iq3w(p, r, &q, xs),
                    Ty::Iq1M => {
                        // the bits of the FP16 scale are the top bits of the four scale words
                        let v = iq::<ONE>(p, r, gr.one.as_ptr().cast(), &q, xs);
                        let (a, b) = (word(p, 12, r), word(p, 13, r));
                        let lo = _mm_or_si128(low(right32(a, 12), 15), low(right32(a, 24), 0xF0));
                        let hi = _mm_or_si128(low(right32(b, 4), 0xF00), low(right32(b, 16), 0xF000));
                        *acc = fma(v, f16s(_mm_or_si128(lo, hi)), *acc);
                        continue;
                    }
                    _ => unreachable!("the planner keeps {ty:?} experts in VRAM"),
                };
                let d = f16s(_mm_unpacklo_epi16(_mm_loadl_epi64(odd.add(64 * b + 8 * r).cast()), _mm_setzero_si128()));
                *acc = fma(v, d, *acc);
            }
        }
        for (a, o) in acc.iter().zip(out.as_chunks_mut::<4>().0) {
            _mm_storeu_ps(o.as_mut_ptr(), *a);
        }
    }
}

/// exp(x) for the SiLU, accurate to a few ulp over the range that matters.
#[inline(always)]
fn exp4(x: __m128) -> __m128 {
    unsafe {
        let x = _mm_min_ps(_mm_max_ps(x, _mm_set1_ps(-87.0)), _mm_set1_ps(88.0));
        let whole = _mm_cvtps_epi32(_mm_mul_ps(x, _mm_set1_ps(std::f32::consts::LOG2_E)));
        let n = minus(_mm_cvtepi32_ps(whole));
        let r = fma(n, _mm_set1_ps(0.693_359_4), x);
        let r = fma(n, _mm_set1_ps(-2.121_944_4e-4), r);
        let mut p = _mm_set1_ps(1.0 / 720.0);
        for c in [1.0 / 120.0, 1.0 / 24.0, 1.0 / 6.0, 0.5, 1.0, 1.0] {
            p = fma(p, r, _mm_set1_ps(c));
        }
        _mm_mul_ps(p, _mm_castsi128_ps(_mm_slli_epi32::<23>(_mm_add_epi32(whole, _mm_set1_epi32(127)))))
    }
}

pub fn bend<const C: u8>(g: &mut [f32], u: &[f32]) {
    for (i, g) in g.as_chunks_mut::<4>().0.iter_mut().enumerate() {
        unsafe {
            let v = _mm_loadu_ps(g.as_ptr());
            let one = _mm_set1_ps(1.0);
            let r = if C == RELU2 {
                let v = _mm_max_ps(v, _mm_setzero_ps());
                _mm_mul_ps(v, v)
            } else {
                let z = if C == GELU {
                    let cube = fma(_mm_mul_ps(v, v), _mm_set1_ps(0.044715), one);
                    _mm_mul_ps(_mm_mul_ps(v, _mm_set1_ps(GELU_IN)), cube)
                } else {
                    v
                };
                let s = _mm_div_ps(v, _mm_add_ps(one, exp4(_mm_sub_ps(_mm_setzero_ps(), z))));
                _mm_mul_ps(s, _mm_loadu_ps(u.as_ptr().add(4 * i)))
            };
            _mm_storeu_ps(g.as_mut_ptr(), r);
        }
    }
}

/// Copies `n` bytes past the caches.
///
/// # Safety
/// Both must be valid for `n` bytes, on a 16-byte boundary.
pub unsafe fn stream(from: *const u8, to: *mut u8, n: usize) {
    unsafe {
        for i in (0..n).step_by(16) {
            _mm_stream_si128(to.add(i).cast(), _mm_load_si128(from.add(i).cast()));
        }
        _mm_sfence();
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Against the instruction, with many sums that lie between two f32 or next to that.
    #[test]
    fn fma_rounds_once() {
        #[target_feature(enable = "fma")]
        fn want(a: f32, b: f32, c: f32) -> f32 {
            _mm_cvtss_f32(_mm_fmadd_ss(_mm_set_ss(a), _mm_set_ss(b), _mm_set_ss(c)))
        }
        if !std::arch::is_x86_feature_detected!("fma") {
            println!("this CPU has no FMA to compare with");
            return;
        }
        let mut u = 88172645463325252u64;
        let mut next = || {
            u ^= u << 13;
            u ^= u >> 7;
            u ^= u << 17;
            u
        };
        let (mut n, mut ties) = (0u64, 0u64);
        for i in 0..4_000_000u64 {
            // few mantissa bits make ties likely; exponents close together make both parts matter
            let bits = [23, 12, 6, 2][(i % 4) as usize];
            let mut f = |e: u64| f32::from_bits((next() as u32 & 0x8000_0000) | ((127 - e as u32 + (next() % (2 * e)) as u32) << 23) | (next() as u32 & 0x7f_ffff & !(0x7f_ffffu32 >> bits)));
            let (a, b, c) = (f(13), f(13), f(26));
            let r = unsafe { _mm_cvtss_f32(fma(_mm_set1_ps(a), _mm_set1_ps(b), _mm_set1_ps(c))) };
            let s = a as f64 * b as f64 + c as f64;
            ties += (s.to_bits() & 0x1FFF_FFFF == 0x1000_0000) as u64;
            n += (r.to_bits() != unsafe { want(a, b, c) }.to_bits()) as u64;
        }
        println!("{ties} ties");
        assert!(n == 0 && ties > 1000, "{n} differ, {ties} ties");
    }

    #[test]
    fn fp16_numbers() {
        for h in (0..=u16::MAX).filter(|h| h & 0x7C00 != 0x7C00) {
            let v = unsafe { _mm_cvtss_f32(f16s(_mm_set1_epi32(h as i32))) };
            assert_eq!(v.to_bits(), gguf::quant::f16_to_f32(h).to_bits(), "{h:04x}");
        }
    }
}
