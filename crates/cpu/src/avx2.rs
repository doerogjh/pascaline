//! The kernels for CPUs with AVX2, FMA and F16C. Only `lib.rs` calls them, after it asked the CPU.
use crate::*;
use std::arch::x86_64::*;

/// Activations as int8 with one scale per 32 values.
#[target_feature(enable = "avx2,fma")]
pub fn quantize(x: &[f32], q: &mut [V32], s: &mut [f32]) {
    for ((x, q), s) in x.as_chunks::<32>().0.iter().zip(q).zip(s) {
        quantize32(x, &mut q.0, s);
    }
}

#[target_feature(enable = "avx2,fma")]
fn quantize32(x: &[f32], q: &mut [i8; 32], s: &mut f32) {
    unsafe {
        let v: [__m256; 4] = std::array::from_fn(|i| _mm256_loadu_ps(x.as_ptr().add(8 * i)));
        let abs = _mm256_castsi256_ps(_mm256_set1_epi32(0x7fff_ffff));
        let m = v.iter().fold(_mm256_setzero_ps(), |m, &v| _mm256_max_ps(m, _mm256_and_ps(v, abs)));
        let m = _mm_max_ps(_mm256_castps256_ps128(m), _mm256_extractf128_ps(m, 1));
        let m = _mm_max_ps(m, _mm_movehl_ps(m, m));
        let a = _mm_cvtss_f32(_mm_max_ss(m, _mm_movehdup_ps(m)));
        *s = a * (1.0 / 127.0);
        let k = _mm256_set1_ps(if a > 0.0 { 127.0 / a } else { 0.0 });
        let i = v.map(|v| _mm256_cvtps_epi32(_mm256_mul_ps(v, k)));
        let p = _mm256_packs_epi16(_mm256_packs_epi32(i[0], i[1]), _mm256_packs_epi32(i[2], i[3]));
        let p = _mm256_permutevar8x32_epi32(p, _mm256_setr_epi32(0, 4, 1, 5, 2, 6, 3, 7));
        _mm256_storeu_si256(q.as_mut_ptr().cast(), p);
    }
}

/// 8 rows of one word, rows `8 * r..8 * r + 8` of the tile.
#[inline]
#[target_feature(enable = "avx2")]
unsafe fn word(p: *const u8, j: usize, r: usize) -> __m256i {
    unsafe { _mm256_load_si256(p.add(128 * j + 32 * r).cast()) }
}

/// The scale of a 16-column group, one per row in a 32-bit lane, as two equal 16-bit factors.
const TWICE: [i8; 32] = [0, 1, 0, 1, 4, 5, 4, 5, 8, 9, 8, 9, 12, 13, 12, 13, 0, 1, 0, 1, 4, 5, 4, 5, 8, 9, 8, 9, 12, 13, 12, 13];

/// One block of 256 columns of 8 Q3_K rows. Word j, field f holds the columns 4 * j + 32 * f onwards.
#[target_feature(enable = "avx2,fma")]
unsafe fn q3k(p: *const u8, r: usize, x: *const i32, xa: *const i32, xs: *const f32) -> __m256 {
    unsafe {
        let mut sum = _mm256_setzero_ps();
        let (m3, m4) = (_mm256_set1_epi8(3), _mm256_set1_epi8(4));
        let lut = _mm256_setr_epi8(-4, -3, -2, -1, 0, 1, 2, 3, 0, 0, 0, 0, 0, 0, 0, 0, -4, -3, -2, -1, 0, 1, 2, 3, 0, 0, 0, 0, 0, 0, 0, 0);
        let twice = _mm256_loadu_si256(TWICE.as_ptr().cast());
        let (s0, s1, top) = (word(p, 24, r), word(p, 25, r), word(p, 26, r));
        macro_rules! columns {
            ($($h:literal)*) => {$({
                macro_rules! four {
                    ($k:expr) => {{
                        let lo = _mm256_and_si256(_mm256_srli_epi16::<{ 2 * ($h % 4) }>(word(p, 8 + $h / 4 * 8 + $k, r)), m3);
                        let hi = word(p, $k, r);
                        let hi = if $h < 2 { _mm256_slli_epi16::<{ if $h < 2 { 2 - $h } else { 0 } }>(hi) } else { _mm256_srli_epi16::<{ if $h < 2 { 0 } else { $h - 2 } }>(hi) };
                        let v = _mm256_shuffle_epi8(lut, _mm256_or_si256(lo, _mm256_and_si256(hi, m4)));
                        let at = 8 * $h + $k;
                        _mm256_maddubs_epi16(_mm256_set1_epi32(*xa.add(at)), _mm256_sign_epi8(v, _mm256_set1_epi32(*x.add(at))))
                    }};
                }
                macro_rules! sixteen {
                    ($g:literal) => {{
                        const G: i32 = 2 * $h + $g;
                        let i = _mm256_add_epi16(_mm256_add_epi16(four!(4 * $g), four!(4 * $g + 1)), _mm256_add_epi16(four!(4 * $g + 2), four!(4 * $g + 3)));
                        let lo = _mm256_srli_epi32::<{ 8 * (G % 4) + 4 * (G / 8) }>(if G % 8 < 4 { s0 } else { s1 });
                        let hi = _mm256_srli_epi32::<{ 8 * (G % 4) + 2 * (G / 4) }>(top);
                        let s = _mm256_or_si256(_mm256_and_si256(lo, _mm256_set1_epi32(15)), _mm256_slli_epi32::<4>(_mm256_and_si256(hi, _mm256_set1_epi32(3))));
                        _mm256_madd_epi16(i, _mm256_shuffle_epi8(_mm256_sub_epi32(s, _mm256_set1_epi32(32)), twice))
                    }};
                }
                let i = _mm256_add_epi32(sixteen!(0), sixteen!(1));
                sum = _mm256_fmadd_ps(_mm256_cvtepi32_ps(i), _mm256_set1_ps(*xs.add($h)), sum);
            })*};
        }
        columns!(0 1 2 3 4 5 6 7);
        sum
    }
}

/// The same for Q2_K: values 0..3 with a scale and an offset per 16 columns, words 4..19 hold the values.
#[target_feature(enable = "avx2,fma,f16c")]
unsafe fn q2k(p: *const u8, r: usize, x: *const i32, xs: *const f32) -> __m256 {
    unsafe {
        let (mut sum, mut off) = (_mm256_setzero_ps(), _mm256_setzero_ps());
        let (m3, m15, one) = (_mm256_set1_epi8(3), _mm256_set1_epi32(15), _mm256_set1_epi8(1));
        let twice = _mm256_loadu_si256(TWICE.as_ptr().cast());
        for h in 0..8usize {
            let (mut i, mut k) = (_mm256_setzero_si256(), _mm256_setzero_si256());
            for g in 0..2 {
                let (mut a, mut b) = (_mm256_setzero_si256(), _mm256_setzero_si256());
                for w in 4 * g..4 * g + 4 {
                    let v = _mm256_and_si256(_mm256_srl_epi16(word(p, 4 + h / 4 * 8 + w, r), _mm_cvtsi32_si128(2 * (h as i32 % 4))), m3);
                    let q = _mm256_set1_epi32(*x.add(8 * h + w));
                    a = _mm256_add_epi16(a, _mm256_maddubs_epi16(v, q));
                    b = _mm256_add_epi16(b, _mm256_maddubs_epi16(one, q));
                }
                let n = 2 * h + g;
                let s = _mm256_srl_epi32(word(p, n / 4, r), _mm_cvtsi32_si128(8 * (n as i32 % 4)));
                let m = _mm256_and_si256(_mm256_srli_epi32::<4>(s), m15);
                i = _mm256_add_epi32(i, _mm256_madd_epi16(a, _mm256_shuffle_epi8(_mm256_and_si256(s, m15), twice)));
                k = _mm256_add_epi32(k, _mm256_madd_epi16(b, _mm256_shuffle_epi8(m, twice)));
            }
            let xs = _mm256_set1_ps(*xs.add(h));
            sum = _mm256_fmadd_ps(_mm256_cvtepi32_ps(i), xs, sum);
            off = _mm256_fmadd_ps(_mm256_cvtepi32_ps(k), xs, off);
        }
        // both FP16 factors of a row are in word 20
        let (d, m) = halves(word(p, 20, r));
        _mm256_fmsub_ps(sum, d, _mm256_mul_ps(off, m))
    }
}

/// The same for Q4_K and Q5_K (`FIVE`): values without a sign, with a 6-bit scale and offset per 32 columns. Word 0 holds both FP16
/// factors, 1..3 the scales; then come the fifth bits of Q5_K, and 8 words for every 64 columns. `xt`: sums of 32 activations.
#[target_feature(enable = "avx2,fma,f16c")]
unsafe fn q45k<const FIVE: bool>(p: *const u8, r: usize, x: *const i32, xs: *const f32, xt: *const i32) -> __m256 {
    unsafe {
        let (mut sum, mut off) = (_mm256_setzero_ps(), _mm256_setzero_ps());
        let (ones, low, bit) = (_mm256_set1_epi16(1), _mm256_set1_epi8(15), _mm256_set1_epi8(16));
        let six = |lo: __m256i, hi: __m256i| {
            // the lower four fields are whole, the upper four are split over two words
            let top = _mm256_srli_epi32::<2>(_mm256_and_si256(lo, _mm256_set1_epi8(0xC0u8 as i8)));
            (_mm256_and_si256(lo, _mm256_set1_epi8(0x3F)), _mm256_or_si256(_mm256_and_si256(hi, low), top))
        };
        let (a, b, c) = (word(p, 1, r), word(p, 2, r), word(p, 3, r));
        let (sc, mn) = (six(a, c), six(b, _mm256_srli_epi16::<4>(c)));
        macro_rules! columns {
            ($($g:literal)*) => {$({
                // 32 columns: 4 pairs of products of at most 2 * 31 * 127 fit into 16 bits
                macro_rules! four {
                    ($k:expr) => {{
                        let mut sum = _mm256_setzero_si256();
                        for k in $k..$k + 4 {
                            let v = word(p, if FIVE { 12 } else { 4 } + $g / 2 * 8 + k, r);
                            let mut v = _mm256_and_si256(if $g % 2 == 0 { v } else { _mm256_srli_epi16::<4>(v) }, low);
                            if FIVE {
                                let h = word(p, 4 + k, r);
                                let h = if $g < 4 { _mm256_slli_epi16::<{ if $g < 4 { 4 - $g } else { 0 } }>(h) } else { _mm256_srli_epi16::<{ if $g < 4 { 0 } else { $g - 4 } }>(h) };
                                v = _mm256_or_si256(v, _mm256_and_si256(h, bit));
                            }
                            sum = _mm256_add_epi16(sum, _mm256_maddubs_epi16(v, _mm256_set1_epi32(*x.add(8 * $g + k))));
                        }
                        _mm256_madd_epi16(sum, ones)
                    }};
                }
                let i = _mm256_add_epi32(four!(0), four!(4));
                let field = |v: (__m256i, __m256i)| _mm256_and_si256(_mm256_srli_epi32::<{ 8 * ($g % 4) }>(if $g < 4 { v.0 } else { v.1 }), _mm256_set1_epi32(63));
                let xs = _mm256_set1_ps(*xs.add($g));
                sum = _mm256_fmadd_ps(_mm256_cvtepi32_ps(_mm256_mullo_epi32(i, field(sc))), xs, sum);
                off = _mm256_fmadd_ps(_mm256_cvtepi32_ps(_mm256_mullo_epi32(_mm256_set1_epi32(*xt.add($g)), field(mn))), xs, off);
            })*};
        }
        columns!(0 1 2 3 4 5 6 7);
        let (d, m) = halves(word(p, 0, r));
        _mm256_fmsub_ps(sum, d, _mm256_mul_ps(off, m))
    }
}

/// The same for the formats of eight groups of 32 columns with a scale each: all small ones, and IQ4_XS. `xt`: sums of 32 activations.
#[target_feature(enable = "avx2,fma,f16c")]
unsafe fn groups(ty: Ty, p: *const u8, r: usize, x: *const i32, xs: *const f32, xt: *const i32) -> __m256 {
    unsafe {
        let mut sum = _mm256_setzero_ps();
        let (ones, low) = (_mm256_set1_epi16(1), _mm256_set1_epi8(15));
        let four = |j: usize| _mm256_set1_epi32(*x.add(j));
        // bytes with a sign
        let signed = |v: __m256i, j: usize| _mm256_madd_epi16(_mm256_maddubs_epi16(_mm256_abs_epi8(v), _mm256_sign_epi8(four(j), v)), ones);
        let nibble = |w: usize, n: usize| _mm256_and_si256(if n == 0 { word(p, w, r) } else { _mm256_srli_epi16::<4>(word(p, w, r)) }, low);
        // scale `b` of those that lie as pairs of FP16 from word `w` on
        let scale = |w: usize, b: usize| {
            let (a, c) = halves(word(p, w + b / 2, r));
            if b.is_multiple_of(2) { a } else { c }
        };
        let lut = _mm256_broadcastsi128_si256(_mm_loadu_si128(LEVEL.as_ptr().cast()));
        for b in 0..8usize {
            let xs = _mm256_set1_ps(*xs.add(b));
            let (i, d) = match ty {
                Ty::Q4_0 => {
                    // 8 pairs of products of at most 2 * 15 * 127 fit into 16 bits
                    let mut a = _mm256_setzero_si256();
                    for j in 0..8 {
                        a = _mm256_add_epi16(a, _mm256_maddubs_epi16(nibble(4 * b + j % 4, j / 4), four(8 * b + j)));
                    }
                    (_mm256_sub_epi32(_mm256_madd_epi16(a, ones), _mm256_set1_epi32(8 * *xt.add(b))), scale(32, b))
                }
                Ty::Q2_0 => {
                    let mut a = _mm256_setzero_si256();
                    for j in 0..8 {
                        let v = _mm256_and_si256(_mm256_srl_epi16(word(p, b % 2 * 8 + j, r), _mm_cvtsi32_si128(b as i32 / 2 * 2)), _mm256_set1_epi8(3));
                        a = _mm256_add_epi16(a, _mm256_maddubs_epi16(v, four(8 * b + j)));
                    }
                    (_mm256_sub_epi32(_mm256_madd_epi16(a, ones), _mm256_set1_epi32(*xt.add(b))), scale(16, b / 2))
                }
                Ty::Q8_0 => {
                    let mut a = _mm256_setzero_si256();
                    for j in 0..8 {
                        a = _mm256_add_epi32(a, signed(word(p, 8 * b + j, r), 8 * b + j));
                    }
                    (a, scale(64, b))
                }
                _ => {
                    let first = if ty == Ty::Iq4Xs { 2 } else { 0 };
                    let mut a = _mm256_setzero_si256();
                    for j in 0..8 {
                        a = _mm256_add_epi32(a, signed(_mm256_shuffle_epi8(lut, nibble(first + 4 * b + j % 4, j / 4)), 8 * b + j));
                    }
                    if ty == Ty::Iq4Nl {
                        (a, scale(32, b))
                    } else {
                        let lo = _mm256_and_si256(_mm256_srl_epi32(word(p, 1, r), _mm_cvtsi32_si128(4 * b as i32)), _mm256_set1_epi32(15));
                        let hi = _mm256_and_si256(_mm256_srl_epi32(word(p, 0, r), _mm_cvtsi32_si128(16 + 2 * b as i32)), _mm256_set1_epi32(3));
                        let k = _mm256_sub_epi32(_mm256_or_si256(lo, _mm256_slli_epi32::<4>(hi)), _mm256_set1_epi32(32));
                        sum = _mm256_fmadd_ps(_mm256_cvtepi32_ps(_mm256_mullo_epi32(a, k)), xs, sum);
                        continue;
                    }
                }
            };
            sum = _mm256_fmadd_ps(_mm256_cvtepi32_ps(i), _mm256_mul_ps(xs, d), sum);
        }
        if ty == Ty::Iq4Xs { _mm256_mul_ps(sum, halves(word(p, 0, r)).0) } else { sum }
    }
}

/// The same for Q6_K: values from -32 to 31 with an int8 scale per 16 columns.
#[target_feature(enable = "avx2,fma")]
unsafe fn q6k(p: *const u8, r: usize, x: *const i32, xs: *const f32) -> __m256 {
    unsafe {
        let mut sum = _mm256_setzero_ps();
        let (low, m3, twice) = (_mm256_set1_epi8(15), _mm256_set1_epi8(3), _mm256_loadu_si256(TWICE.as_ptr().cast()));
        for h in 0..8usize {
            // 32 columns: half `n` of the block, pair `q` of its bits
            let (n, q) = (h / 4, h % 4);
            let mut i = _mm256_setzero_si256();
            for g in 0..2 {
                let mut a = _mm256_setzero_si256();
                for j in 4 * g..4 * g + 4 {
                    let v = word(p, 16 * n + q % 2 * 8 + j, r);
                    let v = _mm256_and_si256(if q < 2 { v } else { _mm256_srli_epi16::<4>(v) }, low);
                    let t = _mm256_and_si256(_mm256_srl_epi16(word(p, 32 + 8 * n + j, r), _mm_cvtsi32_si128(2 * q as i32)), m3);
                    let v = _mm256_sub_epi8(_mm256_or_si256(v, _mm256_slli_epi16::<4>(t)), _mm256_set1_epi8(32));
                    // 4 pairs of products of at most 2 * 32 * 127 fit into 16 bits
                    a = _mm256_add_epi16(a, _mm256_maddubs_epi16(_mm256_abs_epi8(v), _mm256_sign_epi8(_mm256_set1_epi32(*x.add(8 * h + j)), v)));
                }
                let k = 2 * h + g;
                let s = _mm256_srai_epi32::<24>(_mm256_sll_epi32(word(p, 48 + k / 4, r), _mm_cvtsi32_si128(24 - 8 * (k as i32 % 4))));
                i = _mm256_add_epi32(i, _mm256_madd_epi16(a, _mm256_shuffle_epi8(s, twice)));
            }
            sum = _mm256_fmadd_ps(_mm256_cvtepi32_ps(i), _mm256_set1_ps(*xs.add(h)), sum);
        }
        sum
    }
}

/// The two FP16 values in every word.
#[target_feature(enable = "avx2,f16c")]
fn halves(v: __m256i) -> (__m256, __m256) {
    let pick = _mm256_setr_epi8(0, 1, 4, 5, 8, 9, 12, 13, 2, 3, 6, 7, 10, 11, 14, 15, 0, 1, 4, 5, 8, 9, 12, 13, 2, 3, 6, 7, 10, 11, 14, 15);
    let v = _mm256_permute4x64_epi64::<0b11_01_10_00>(_mm256_shuffle_epi8(v, pick));
    (_mm256_cvtph_ps(_mm256_castsi256_si128(v)), _mm256_cvtph_ps(_mm256_extracti128_si256::<1>(v)))
}

/// The same for the formats with a codebook: every 8 columns are an entry (IQ1, IQ2) or two (IQ3), and 8 sign bits.
// inside the macros it takes `$i + 1` for the rounding of a division
#[allow(clippy::manual_div_ceil)]
#[target_feature(enable = "avx2,fma")]
unsafe fn iq<const F: u8>(p: *const u8, r: usize, grid: *const u8, x: *const i64, xs: *const f32) -> __m256 {
    unsafe {
        let mut sum = _mm256_setzero_ps();
        let (one, m15) = (_mm256_set1_epi32(1), _mm256_set1_epi32(15));
        let bit = _mm256_set1_epi64x(0x8040_2010_0804_0201u64 as i64);
        // rows 0, 1, 4, 5 go to one register and 2, 3, 6, 7 to the other: `hadd` puts them back in order
        let spread = |a: i8, b: i8| _mm256_setr_epi8(a, a, a, a, a, a, a, a, b, b, b, b, b, b, b, b, a, a, a, a, a, a, a, a, b, b, b, b, b, b, b, b);
        let pairs = |a: i8| _mm256_setr_epi8(a, a + 1, a, a + 1, a, a + 1, a, a + 1, a + 4, a + 5, a + 4, a + 5, a + 4, a + 5, a + 4, a + 5, a, a + 1, a, a + 1, a, a + 1, a, a + 1, a + 4, a + 5, a + 4, a + 5, a + 4, a + 5, a + 4, a + 5);
        let (ua, ub, sa, sb) = (spread(0, 4), spread(8, 12), pairs(0), pairs(8));
        let (mut id, mut id2) = ([0u32; 8], [0u32; 8]);
        let byte = |v: __m256i| _mm256_and_si256(v, _mm256_set1_epi32(255));
        // 7 sign bits; the eighth makes the number of minus signs even
        let even = |v: __m256i| {
            let s = _mm256_and_si256(v, _mm256_set1_epi32(127));
            let e = _mm256_xor_si256(s, _mm256_srli_epi32::<4>(s));
            let e = _mm256_xor_si256(e, _mm256_srli_epi32::<2>(e));
            let e = _mm256_xor_si256(e, _mm256_srli_epi32::<1>(e));
            _mm256_or_si256(s, _mm256_slli_epi32::<7>(_mm256_and_si256(e, one)))
        };
        macro_rules! eight {
            ($i:expr) => {{
                let (at, sign);
                if F == XS {
                    let u = _mm256_srli_epi32::<{ 16 * ($i % 2) }>(word(p, $i / 2, r));
                    at = _mm256_and_si256(u, _mm256_set1_epi32(511));
                    sign = even(_mm256_srli_epi32::<9>(u));
                } else if F == XXS {
                    at = byte(_mm256_srli_epi32::<{ 8 * ($i % 4) }>(word(p, $i / 4 * 2, r)));
                    sign = even(_mm256_srli_epi32::<{ 7 * ($i % 4) }>(word(p, $i / 4 * 2 + 1, r)));
                } else if F == ONE {
                    // the sign is that of the 1/8 which all 8 values are moved by
                    let h = _mm256_srli_epi32::<{ 4 * ($i % 8) }>(word(p, 8 + $i / 8, r));
                    at = _mm256_or_si256(byte(_mm256_srli_epi32::<{ 8 * ($i % 4) }>(word(p, $i / 4, r))), _mm256_slli_epi32::<8>(_mm256_and_si256(h, _mm256_set1_epi32(7))));
                    sign = _mm256_srai_epi32::<31>(_mm256_slli_epi32::<28>(h));
                } else if F == XXS3 || F == S3 {
                    let v = word(p, $i / 2, r);
                    let (mut a, mut b) = (byte(_mm256_srli_epi32::<{ 16 * ($i % 2) }>(v)), byte(_mm256_srli_epi32::<{ 16 * ($i % 2) + 8 }>(v)));
                    if F == S3 {
                        let h = _mm256_srli_epi32::<{ 2 * ($i % 16) }>(word(p, 16 + $i / 16, r));
                        a = _mm256_or_si256(a, _mm256_slli_epi32::<8>(_mm256_and_si256(h, one)));
                        b = _mm256_or_si256(b, _mm256_slli_epi32::<8>(_mm256_and_si256(_mm256_srli_epi32::<1>(h), one)));
                        sign = _mm256_srli_epi32::<{ 8 * ($i % 4) }>(word(p, 18 + $i / 4, r));
                    } else {
                        sign = even(_mm256_srli_epi32::<{ 7 * ($i % 4) }>(word(p, 16 + $i / 4, r)));
                    }
                    at = a;
                    _mm256_storeu_si256(id2.as_mut_ptr().cast(), b);
                } else {
                    let hi = _mm256_and_si256(_mm256_srli_epi32::<{ 2 * ($i % 16) }>(word(p, 16 + $i / 16, r)), _mm256_set1_epi32(3));
                    let lo = _mm256_and_si256(_mm256_srli_epi32::<{ 8 * ($i % 4) }>(word(p, $i / 4, r)), _mm256_set1_epi32(255));
                    at = _mm256_or_si256(lo, _mm256_slli_epi32::<8>(hi));
                    sign = _mm256_srli_epi32::<{ 8 * ($i % 4) }>(word(p, 8 + $i / 4, r));
                }
                _mm256_storeu_si256(id.as_mut_ptr().cast(), at);
                macro_rules! two {
                    ($a:literal, $b:literal) => {{
                        if F == XXS3 || F == S3 {
                            let g = |i: u32| _mm_cvtsi32_si128(*grid.cast::<i32>().add(i as usize));
                            _mm_unpacklo_epi64(_mm_unpacklo_epi32(g(id[$a]), g(id2[$a])), _mm_unpacklo_epi32(g(id[$b]), g(id2[$b])))
                        } else {
                            let v = _mm_castsi128_pd(_mm_loadl_epi64(grid.add(8 * id[$a] as usize).cast()));
                            _mm_castpd_si128(_mm_loadh_pd(v, grid.add(8 * id[$b] as usize).cast()))
                        }
                    }};
                }
                let q = _mm256_set1_epi64x(*x.add($i));
                macro_rules! signed {
                    ($mask:expr) => {{
                        let m = _mm256_cmpeq_epi8(_mm256_and_si256(_mm256_shuffle_epi8(sign, $mask), bit), bit);
                        _mm256_sub_epi8(_mm256_xor_si256(q, m), m)
                    }};
                }
                let (va, vb) = (_mm256_set_m128i(two!(4, 5), two!(0, 1)), _mm256_set_m128i(two!(6, 7), two!(2, 3)));
                if F == ONE {
                    // adds 1, or subtracts 1 where the mask is set
                    let moved = |v: __m256i, m: __m256i| _mm256_add_epi8(v, _mm256_or_si256(_mm256_shuffle_epi8(sign, m), _mm256_set1_epi8(1)));
                    let (va, vb) = (moved(va, ua), moved(vb, ub));
                    (_mm256_maddubs_epi16(_mm256_abs_epi8(va), _mm256_sign_epi8(q, va)), _mm256_maddubs_epi16(_mm256_abs_epi8(vb), _mm256_sign_epi8(q, vb)))
                } else {
                    (_mm256_maddubs_epi16(va, signed!(ua)), _mm256_maddubs_epi16(vb, signed!(ub)))
                }
            }};
        }
        macro_rules! sixteen {
            ($n:expr) => {{
                let ((a, b), (c, d)) = (eight!(2 * $n), eight!(2 * $n + 1));
                let s = match F {
                    XXS => _mm256_srli_epi32::<28>(word(p, $n / 2 * 2 + 1, r)),
                    ONE => _mm256_and_si256(_mm256_srli_epi32::<{ $n / 4 % 2 * 16 + 3 * ($n % 4) }>(word(p, 12 + $n / 8, r)), _mm256_set1_epi32(7)),
                    XXS3 => _mm256_srli_epi32::<28>(word(p, 16 + $n / 2, r)),
                    S3 => _mm256_and_si256(_mm256_srli_epi32::<{ 4 * ($n / 2) }>(word(p, 26, r)), m15),
                    _ => _mm256_and_si256(_mm256_srli_epi32::<{ 4 * ($n % 8) }>(word(p, if F == XS { 16 } else { 18 } + $n / 8, r)), m15),
                };
                let s = _mm256_or_si256(_mm256_slli_epi32::<1>(s), one);
                (_mm256_madd_epi16(_mm256_add_epi16(a, c), _mm256_shuffle_epi8(s, sa)), _mm256_madd_epi16(_mm256_add_epi16(b, d), _mm256_shuffle_epi8(s, sb)))
            }};
        }
        macro_rules! columns {
            ($($h:literal)*) => {$({
                let ((a, b), (c, d)) = (sixteen!(2 * $h), sixteen!(2 * $h + 1));
                let i = _mm256_hadd_epi32(_mm256_add_epi32(a, c), _mm256_add_epi32(b, d));
                sum = _mm256_fmadd_ps(_mm256_cvtepi32_ps(i), _mm256_set1_ps(*xs.add($h)), sum);
            })*};
        }
        columns!(0 1 2 3 4 5 6 7);
        _mm256_mul_ps(sum, _mm256_set1_ps(match F { XXS3 => 0.25, S3 => 1.0, _ => 0.125 }))
    }
}

/// The same for IQ3_W, where a code n stands for 2 * n - 15. `xt`: sums of 32 activations.
#[target_feature(enable = "avx2,fma")]
unsafe fn iq3w(p: *const u8, r: usize, x: *const i32, xs: *const f32, xt: *const i32) -> __m256 {
    unsafe {
        let mut sum = _mm256_setzero_ps();
        let (ones, one, m15, low) = (_mm256_set1_epi16(1), _mm256_set1_epi32(1), _mm256_set1_epi32(15), _mm256_set1_epi8(15));
        let sc = word(p, 32, r);
        macro_rules! columns {
            ($($g:literal)*) => {$({
                // 32 columns: 8 products of at most 2 * 15 * 127 fit into 16 bits
                macro_rules! eight {
                    ($j:expr) => {{
                        let w = word(p, 4 * $g + $j, r);
                        let at = |k: usize| _mm256_set1_epi32(*x.add(8 * $g + 2 * $j + k));
                        _mm256_add_epi16(_mm256_maddubs_epi16(_mm256_and_si256(w, low), at(0)), _mm256_maddubs_epi16(_mm256_and_si256(_mm256_srli_epi16::<4>(w), low), at(1)))
                    }};
                }
                let i = _mm256_madd_epi16(_mm256_add_epi16(_mm256_add_epi16(eight!(0), eight!(1)), _mm256_add_epi16(eight!(2), eight!(3))), ones);
                let i = _mm256_sub_epi32(_mm256_slli_epi32::<1>(i), _mm256_set1_epi32(15 * *xt.add($g)));
                let s = _mm256_or_si256(_mm256_slli_epi32::<1>(_mm256_and_si256(_mm256_srli_epi32::<{ 4 * $g }>(sc), m15)), one);
                sum = _mm256_fmadd_ps(_mm256_mul_ps(_mm256_cvtepi32_ps(i), _mm256_cvtepi32_ps(s)), _mm256_set1_ps(*xs.add($g)), sum);
            })*};
        }
        columns!(0 1 2 3 4 5 6 7);
        sum
    }
}

/// One tile of `nb` blocks times the activations.
#[target_feature(enable = "avx2,fma,f16c")]
pub unsafe fn tile(ty: Ty, w: *const u8, x: &Act, nb: usize, out: &mut [f32; TILE]) {
    unsafe {
        let line = ty.row_bytes(256) / 4 * 128;
        let (odd, gr) = (w.add(nb * line), grids());
        let mut acc = [_mm256_setzero_ps(); 4];
        for b in 0..nb {
            let p = w.add(b * line);
            let (xq, xa, xs) = (x.q.as_ptr().add(8 * b), x.a.as_ptr().add(8 * b), x.s.as_ptr().add(8 * b));
            for (r, acc) in acc.iter_mut().enumerate() {
                // The lines of a block are read out of order, so the hardware sees no stream. The next block is requested in order, a
                // quarter at a time: up to 1.4 times as fast as the lines that are needed together, and as 2 or 4 blocks ahead.
                for i in line / 64 * r / 4..line / 64 * (r + 1) / 4 {
                    _mm_prefetch::<_MM_HINT_T0>(p.wrapping_add(line + 64 * i).cast());
                }
                let v = match ty {
                    Ty::Q3K => q3k(p, r, xq.cast(), xa.cast(), xs),
                    Ty::Q2K | Ty::Q4K | Ty::Q5K => {
                        let v = match ty {
                            Ty::Q2K => q2k(p, r, xq.cast(), xs),
                            Ty::Q4K => q45k::<false>(p, r, xq.cast(), xs, x.t.as_ptr().add(8 * b)),
                            _ => q45k::<true>(p, r, xq.cast(), xs, x.t.as_ptr().add(8 * b)),
                        };
                        *acc = _mm256_add_ps(*acc, v);
                        continue;
                    }
                    Ty::Q4_0 | Ty::Q8_0 | Ty::Q2_0 | Ty::Iq4Nl | Ty::Iq4Xs => {
                        *acc = _mm256_add_ps(*acc, groups(ty, p, r, xq.cast(), xs, x.t.as_ptr().add(8 * b)));
                        continue;
                    }
                    Ty::Q6K => q6k(p, r, xq.cast(), xs),
                    Ty::Iq2S => iq::<S>(p, r, gr.s.as_ptr().cast(), xq.cast(), xs),
                    Ty::Iq2Xs => iq::<XS>(p, r, gr.xs.as_ptr().cast(), xq.cast(), xs),
                    Ty::Iq2Xxs => iq::<XXS>(p, r, gr.xxs.as_ptr().cast(), xq.cast(), xs),
                    Ty::Iq3Xxs => iq::<XXS3>(p, r, IQ3XXS_GRID.as_ptr().cast(), xq.cast(), xs),
                    Ty::Iq3S => iq::<S3>(p, r, IQ3S_GRID.as_ptr().cast(), xq.cast(), xs),
                    Ty::Iq3W => iq3w(p, r, xq.cast(), xs, x.t.as_ptr().add(8 * b)),
                    Ty::Iq1M => {
                        // the bits of the FP16 scale are the top bits of the four scale words
                        let v = iq::<ONE>(p, r, gr.one.as_ptr().cast(), xq.cast(), xs);
                        let (a, b) = (word(p, 12, r), word(p, 13, r));
                        let bits = |v: __m256i, m: i32| _mm256_and_si256(v, _mm256_set1_epi32(m));
                        let lo = _mm256_or_si256(bits(_mm256_srli_epi32::<12>(a), 15), bits(_mm256_srli_epi32::<24>(a), 0xF0));
                        let hi = _mm256_or_si256(bits(_mm256_srli_epi32::<4>(b), 0xF00), bits(_mm256_srli_epi32::<16>(b), 0xF000));
                        let d = _mm256_or_si256(lo, hi);
                        let d = _mm256_cvtph_ps(_mm_packus_epi32(_mm256_castsi256_si128(d), _mm256_extracti128_si256::<1>(d)));
                        *acc = _mm256_fmadd_ps(v, d, *acc);
                        continue;
                    }
                    _ => unreachable!("the planner keeps {ty:?} experts in VRAM"),
                };
                let d = _mm256_cvtph_ps(_mm_load_si128(odd.add(64 * b + 16 * r).cast()));
                *acc = _mm256_fmadd_ps(v, d, *acc);
            }
        }
        for (a, o) in acc.iter().zip(out.as_chunks_mut::<8>().0) {
            _mm256_storeu_ps(o.as_mut_ptr(), *a);
        }
    }
}

/// exp(x) for the SiLU, accurate to a few ulp over the range that matters.
#[target_feature(enable = "avx2,fma")]
fn exp8(x: __m256) -> __m256 {
    let x = _mm256_min_ps(_mm256_max_ps(x, _mm256_set1_ps(-87.0)), _mm256_set1_ps(88.0));
    let n = _mm256_round_ps(_mm256_mul_ps(x, _mm256_set1_ps(std::f32::consts::LOG2_E)), _MM_FROUND_TO_NEAREST_INT | _MM_FROUND_NO_EXC);
    let r = _mm256_fnmadd_ps(n, _mm256_set1_ps(0.693_359_4), x);
    let r = _mm256_fnmadd_ps(n, _mm256_set1_ps(-2.121_944_4e-4), r);
    let mut p = _mm256_set1_ps(1.0 / 720.0);
    for c in [1.0 / 120.0, 1.0 / 24.0, 1.0 / 6.0, 0.5, 1.0, 1.0] {
        p = _mm256_fmadd_ps(p, r, _mm256_set1_ps(c));
    }
    let e = _mm256_slli_epi32(_mm256_add_epi32(_mm256_cvtps_epi32(n), _mm256_set1_epi32(127)), 23);
    _mm256_mul_ps(p, _mm256_castsi256_ps(e))
}

#[target_feature(enable = "avx2,fma")]
pub fn bend<const C: u8>(g: &mut [f32], u: &[f32]) {
    for (i, g) in g.as_chunks_mut::<8>().0.iter_mut().enumerate() {
        unsafe {
            let v = _mm256_loadu_ps(g.as_ptr());
            let one = _mm256_set1_ps(1.0);
            let r = if C == RELU2 {
                let v = _mm256_max_ps(v, _mm256_setzero_ps());
                _mm256_mul_ps(v, v)
            } else {
                let z = if C == GELU {
                    let cube = _mm256_fmadd_ps(_mm256_mul_ps(v, v), _mm256_set1_ps(0.044715), one);
                    _mm256_mul_ps(_mm256_mul_ps(v, _mm256_set1_ps(GELU_IN)), cube)
                } else {
                    v
                };
                let s = _mm256_div_ps(v, _mm256_add_ps(one, exp8(_mm256_sub_ps(_mm256_setzero_ps(), z))));
                _mm256_mul_ps(s, _mm256_loadu_ps(u.as_ptr().add(8 * i)))
            };
            _mm256_storeu_ps(g.as_mut_ptr(), r);
        }
    }
}

/// Copies `n` bytes past the caches.
#[target_feature(enable = "avx2")]
pub unsafe fn stream(from: *const u8, to: *mut u8, n: usize) {
    unsafe {
        for i in (0..n).step_by(32) {
            _mm256_stream_si256(to.add(i).cast(), _mm256_load_si256(from.add(i).cast()));
        }
        _mm_sfence();
    }
}
