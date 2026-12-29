//! Block formats and their reference decoders. The layouts follow ggml (MIT License, the ggml authors).
use crate::tables::{IQ1M_GRID, IQ2S_GRID, IQ2XS_GRID, IQ2XXS_GRID, IQ3S_GRID, IQ3XXS_GRID, IQ4_LEVEL};

#[derive(Clone, Copy, PartialEq, Eq, Debug, Hash)]
#[repr(u32)]
pub enum Ty {
    F32 = 0,
    F16 = 1,
    Q4_0 = 2,
    Q5_0 = 6,
    Q8_0 = 8,
    Q2K = 10,
    Q3K = 11,
    Q4K = 12,
    Q5K = 13,
    Q6K = 14,
    Iq2Xxs = 16,
    Iq2Xs = 17,
    Iq3Xxs = 18,
    Iq1S = 19,
    Iq4Nl = 20,
    Iq3S = 21,
    Iq2S = 22,
    Iq4Xs = 23,
    Iq1M = 29,
    Bf16 = 30,
    Q2_0 = 42,
    /// Not in files: the weights of `Iq3S` without its codebook. They are odd numbers from -15 to 15, so 4 bits hold each. Columns
    /// 8 * w + k and 8 * w + 4 + k are the low and high half of byte 4 * w + k; then come the 8 scales and the FP16 factor.
    Iq3W = 1000,
}

pub const QUANTS: [Ty; 14] =
    [Ty::Q8_0, Ty::Q2K, Ty::Q3K, Ty::Q4K, Ty::Q5K, Ty::Q6K, Ty::Iq2Xs, Ty::Iq2S, Ty::Iq1M, Ty::Iq2Xxs, Ty::Iq3Xxs, Ty::Iq3S, Ty::Iq4Xs, Ty::Iq3W];

/// Formats that only the models of `engine::net` have. IQ1_S is read as IQ1_M, see `iq1s_to_iq1m`.
pub const MORE: [Ty; 4] = [Ty::Q4_0, Ty::Q5_0, Ty::Iq4Nl, Ty::Q2_0];

impl Ty {
    pub fn from_id(id: u32) -> Result<Ty, String> {
        Ok(match id {
            0 => Ty::F32,
            1 => Ty::F16,
            2 => Ty::Q4_0,
            6 => Ty::Q5_0,
            8 => Ty::Q8_0,
            10 => Ty::Q2K,
            11 => Ty::Q3K,
            12 => Ty::Q4K,
            13 => Ty::Q5K,
            14 => Ty::Q6K,
            16 => Ty::Iq2Xxs,
            17 => Ty::Iq2Xs,
            18 => Ty::Iq3Xxs,
            19 => Ty::Iq1S,
            20 => Ty::Iq4Nl,
            21 => Ty::Iq3S,
            22 => Ty::Iq2S,
            23 => Ty::Iq4Xs,
            29 => Ty::Iq1M,
            30 => Ty::Bf16,
            42 => Ty::Q2_0,
            _ => return Err(format!("ggml type {id} is not supported")),
        })
    }
    /// (values per block, bytes per block)
    pub fn block(self) -> (usize, usize) {
        match self {
            Ty::F32 => (1, 4),
            Ty::F16 | Ty::Bf16 => (1, 2),
            Ty::Q4_0 | Ty::Iq4Nl => (32, 18),
            Ty::Q5_0 => (32, 22),
            Ty::Q2_0 => (64, 18),
            Ty::Iq1S => (256, 50),
            Ty::Q8_0 => (32, 34),
            Ty::Q2K => (256, 84),
            Ty::Q3K => (256, 110),
            Ty::Q4K => (256, 144),
            Ty::Q5K => (256, 176),
            Ty::Q6K => (256, 210),
            Ty::Iq2Xs => (256, 74),
            Ty::Iq2S => (256, 82),
            Ty::Iq1M => (256, 56),
            Ty::Iq2Xxs => (256, 66),
            Ty::Iq3Xxs => (256, 98),
            Ty::Iq3S => (256, 110),
            Ty::Iq4Xs => (256, 136),
            Ty::Iq3W => (256, 134),
        }
    }
    pub fn row_bytes(self, cols: usize) -> usize {
        let (n, b) = self.block();
        cols / n * b
    }
    /// Suffix of the GPU kernels for this format.
    pub fn tag(self) -> &'static str {
        match self {
            Ty::F32 => "f32",
            Ty::F16 => "f16",
            Ty::Bf16 => "bf16",
            Ty::Q4_0 => "q4_0",
            Ty::Q5_0 => "q5_0",
            Ty::Iq4Nl => "iq4_nl",
            Ty::Q2_0 => "q2_0",
            Ty::Iq1S => "iq1_s",
            Ty::Q8_0 => "q8_0",
            Ty::Q2K => "q2_k",
            Ty::Q3K => "q3_k",
            Ty::Q4K => "q4_k",
            Ty::Q5K => "q5_k",
            Ty::Q6K => "q6_k",
            Ty::Iq2Xs => "iq2_xs",
            Ty::Iq2S => "iq2_s",
            Ty::Iq1M => "iq1_m",
            Ty::Iq2Xxs => "iq2_xxs",
            Ty::Iq3Xxs => "iq3_xxs",
            Ty::Iq3S => "iq3_s",
            Ty::Iq4Xs => "iq4_xs",
            Ty::Iq3W => "iq3_w",
        }
    }
}

pub fn f16_to_f32(h: u16) -> f32 {
    let s = ((h as u32) & 0x8000) << 16;
    let e = (h >> 10) & 31;
    let m = (h & 1023) as u32;
    match e {
        0 => f32::from_bits(s | (m as f32 * f32::powi(2.0, -24)).to_bits()),
        31 => f32::from_bits(s | 0x7f80_0000 | (m << 13)),
        _ => f32::from_bits(s | ((e as u32 + 112) << 23) | (m << 13)),
    }
}

fn f16_at(b: &[u8], i: usize) -> f32 {
    f16_to_f32(u16::from_le_bytes([b[i], b[i + 1]]))
}

/// 6-bit scales and mins shared by Q4_K and Q5_K.
pub fn k4_scales(s: &[u8]) -> ([u8; 8], [u8; 8]) {
    let (mut sc, mut mn) = ([0; 8], [0; 8]);
    for j in 0..4 {
        sc[j] = s[j] & 63;
        mn[j] = s[j + 4] & 63;
        sc[j + 4] = (s[j + 8] & 15) | ((s[j] >> 6) << 4);
        mn[j + 4] = (s[j + 8] >> 4) | ((s[j + 4] >> 6) << 4);
    }
    (sc, mn)
}

pub fn q3k_scales(s: &[u8]) -> [i8; 16] {
    let mut o = [0i8; 16];
    for j in 0..16 {
        let lo = if j < 8 { s[j] & 15 } else { s[j - 8] >> 4 };
        let hi = (s[8 + j % 4] >> (2 * (j / 4))) & 3;
        o[j] = (lo | (hi << 4)) as i8 - 32;
    }
    o
}

host::twice! {
    /// Quantizes to Q3_K: 16 values share a 6-bit scale, 256 values an FP16 scale. For each group a few scales around the
    /// obvious one are tried and the one with the smallest squared error wins.
    pub fn quantize_q3k(x: &[f32], out: &mut [u8]) {
        for (x, o) in x.as_chunks::<256>().0.iter().zip(out.as_chunks_mut::<110>().0) {
            let mut scale = [0f32; 16];
            for (x, s) in x.as_chunks::<16>().0.iter().zip(&mut scale) {
                let m = x.iter().fold(0f32, |m, &v| if v.abs() > m.abs() { v } else { m });
                if m == 0.0 {
                    continue;
                }
                let mut best = 0.0;
                for i in 0..7 {
                    let k = -(3.1 + 0.2 * i as f32) / m;
                    let (mut xl, mut ll) = (0f32, 0f32);
                    for v in x {
                        let l = (v * k).round_ties_even().clamp(-4.0, 3.0);
                        xl += v * l;
                        ll += l * l;
                    }
                    if xl * xl > best * ll {
                        best = xl * xl / ll;
                        *s = xl / ll;
                    }
                }
            }
            let m = scale.iter().fold(0f32, |m, &v| if v.abs() > m.abs() { v } else { m });
            o.fill(0);
            let d = f16_to_f32(f32_to_f16(m / -32.0));
            o[108..110].copy_from_slice(&f32_to_f16(m / -32.0).to_le_bytes());
            for (j, x) in x.as_chunks::<16>().0.iter().enumerate() {
                let s = if d == 0.0 { 0.0 } else { (scale[j] / d).round_ties_even().clamp(-32.0, 31.0) };
                let b = (s as i32 + 32) as u8;
                o[96 + j % 8] |= (b & 15) << (4 * (j / 8));
                o[104 + j % 4] |= (b >> 4) << (2 * (j / 4));
                for (i, v) in x.iter().enumerate() {
                    let (l, i) = (if s == 0.0 { 4 } else { (v / (s * d)).round_ties_even().clamp(-4.0, 3.0) as i32 + 4 }, 16 * j + i);
                    o[32 + i / 128 * 32 + i % 32] |= ((l & 3) << (2 * (i / 32 % 4))) as u8;
                    o[i % 32] |= ((l >> 2) << (i / 32)) as u8;
                }
            }
        }
    }
}

/// Nearest FP16 value of a normal, not too large number; tiny ones become zero.
pub fn f32_to_f16(v: f32) -> u16 {
    let b = v.to_bits() + 0x1000;
    let (sign, e) = ((b >> 16) & 0x8000, (b >> 23 & 255) as i32 - 112);
    match e {
        ..=0 => sign as u16,
        1..=30 => (sign | (e as u32) << 10 | (b >> 13 & 1023)) as u16,
        _ => (sign | 0x7bff) as u16,
    }
}

/// The eighth sign bit makes the number of minus signs even.
pub fn iq2xs_signs(i: u32) -> u32 {
    i | ((i.count_ones() & 1) << 7)
}

/// Blocks of IQ1_S as blocks of IQ1_M. Both have the same codebook; IQ1_M has a scale for 16 values and a shift for 8 instead of one
/// of each for 32, so nothing is lost.
pub fn iq1s_to_iq1m(from: &[u8], to: &mut [u8]) {
    assert!(from.len().is_multiple_of(50) && from.len() / 50 == to.len() / 56);
    for (b, m) in from.as_chunks::<50>().0.iter().zip(to.as_chunks_mut::<56>().0) {
        m.fill(0);
        m[..32].copy_from_slice(&b[2..34]);
        let d = u16::from_le_bytes([b[0], b[1]]);
        let mut scale: [u16; 4] = std::array::from_fn(|i| (d >> (4 * i) & 15) << 12);
        for g in 0..8 {
            let h = u16::from_le_bytes([b[34 + 2 * g], b[35 + 2 * g]]);
            for l in 0..4 {
                m[32 + 2 * g + l / 2] |= (((h >> (3 * l)) & 7) | (h >> 15) << 3).wrapping_shl(4 * (l as u32 % 2)) as u8;
            }
            // two groups of 16 values
            let s = h >> 12 & 7;
            scale[g / 2] |= (s | s << 3) << (6 * (g % 2));
        }
        for (i, s) in scale.iter().enumerate() {
            m[48 + 2 * i..50 + 2 * i].copy_from_slice(&s.to_le_bytes());
        }
    }
}

pub const IQ2_LEVEL: [i32; 4] = [8, 25, 43, 0];

host::twice! {
    /// Decodes whole blocks from `b` into `out`.
    pub fn dequantize(ty: Ty, b: &[u8], out: &mut [f32]) {
        let (bn, bb) = ty.block();
        assert!(out.len().is_multiple_of(bn) && b.len() == out.len() / bn * bb);
        for (b, y) in b.chunks_exact(bb).zip(out.chunks_exact_mut(bn)) {
            match ty {
                Ty::F32 => y[0] = f32::from_le_bytes(b.try_into().unwrap()),
                Ty::F16 => y[0] = f16_at(b, 0),
                Ty::Bf16 => y[0] = f32::from_bits((u16::from_le_bytes([b[0], b[1]]) as u32) << 16),
                Ty::Q8_0 => {
                    let d = f16_at(b, 0);
                    for i in 0..32 {
                        y[i] = b[2 + i] as i8 as f32 * d;
                    }
                }
                Ty::Q4_0 | Ty::Iq4Nl => {
                    let d = f16_at(b, 0);
                    for i in 0..32 {
                        let q = b[2 + i % 16] >> (4 * (i / 16)) & 15;
                        y[i] = d * if ty == Ty::Q4_0 { q as f32 - 8.0 } else { IQ4_LEVEL[q as usize] as f32 };
                    }
                }
                Ty::Q5_0 => {
                    let d = f16_at(b, 0);
                    for i in 0..32 {
                        let q = (b[6 + i % 16] >> (4 * (i / 16)) & 15) | (b[2 + i / 8] >> (i % 8) & 1) << 4;
                        y[i] = d * (q as f32 - 16.0);
                    }
                }
                Ty::Q2_0 => {
                    let d = f16_at(b, 0);
                    for i in 0..64 {
                        y[i] = d * ((b[2 + i / 4] >> (2 * (i % 4)) & 3) as f32 - 1.0);
                    }
                }
                Ty::Iq1S => {
                    let mut m = [0u8; 56];
                    iq1s_to_iq1m(b, &mut m);
                    dequantize(Ty::Iq1M, &m, y);
                }
                Ty::Q2K => {
                    let (d, m) = (f16_at(b, 80), f16_at(b, 82));
                    for i in 0..256 {
                        let sc = b[i / 16];
                        let q = (b[16 + i / 128 * 32 + i % 32] >> (2 * (i % 128 / 32))) & 3;
                        y[i] = d * (sc & 15) as f32 * q as f32 - m * (sc >> 4) as f32;
                    }
                }
                Ty::Q3K => {
                    let sc = q3k_scales(&b[96..108]);
                    let d = f16_at(b, 108);
                    for i in 0..256 {
                        let lo = (b[32 + i / 128 * 32 + i % 32] >> (2 * (i % 128 / 32))) & 3;
                        let hi = (b[i % 32] >> (i / 32)) & 1;
                        y[i] = d * sc[i / 16] as f32 * ((lo | hi << 2) as i32 - 4) as f32;
                    }
                }
                Ty::Q4K | Ty::Q5K => {
                    let (d, m) = (f16_at(b, 0), f16_at(b, 2));
                    let (sc, mn) = k4_scales(&b[4..16]);
                    let q0 = if ty == Ty::Q4K { 16 } else { 48 };
                    for i in 0..256 {
                        let j = i / 32;
                        let n = b[q0 + i / 64 * 32 + i % 32];
                        let mut q = if j % 2 == 0 { n & 15 } else { n >> 4 };
                        if ty == Ty::Q5K {
                            q |= ((b[16 + i % 32] >> j) & 1) << 4;
                        }
                        y[i] = d * sc[j] as f32 * q as f32 - m * mn[j] as f32;
                    }
                }
                Ty::Q6K => {
                    let d = f16_at(b, 208);
                    for i in 0..256 {
                        let (h, p, l) = (i / 128, i % 128 / 32, i % 32);
                        let n = b[h * 64 + (p & 1) * 32 + l];
                        let lo = if p < 2 { n & 15 } else { n >> 4 };
                        let hi = (b[128 + h * 32 + l] >> (2 * p)) & 3;
                        y[i] = d * b[192 + i / 16] as i8 as f32 * ((lo | hi << 4) as i32 - 32) as f32;
                    }
                }
                Ty::Iq2Xs | Ty::Iq2S | Ty::Iq2Xxs => {
                    let d = f16_at(b, 0);
                    for g in 0..32 {
                        let (sb, l) = (g / 4, g % 4);
                        let (idx, sg, sc) = if ty == Ty::Iq2Xs {
                            let q = u16::from_le_bytes([b[2 + 2 * g], b[3 + 2 * g]]) as u32;
                            (IQ2XS_GRID[(q & 511) as usize], iq2xs_signs(q >> 9), b[66 + sb])
                        } else if ty == Ty::Iq2Xxs {
                            // per 32 values: four indices, then four times 7 signs and the scale
                            let s = u32::from_le_bytes(b[6 + 8 * sb..10 + 8 * sb].try_into().unwrap());
                            (IQ2XXS_GRID[b[2 + 8 * sb + l] as usize], iq2xs_signs((s >> (7 * l)) & 127), (s >> 28) as u8 * 17)
                        } else {
                            let i = b[2 + g] as usize | (((b[66 + sb] as usize) << (8 - 2 * l)) & 0x300);
                            (IQ2S_GRID[i], b[34 + g] as u32, b[74 + sb])
                        };
                        let sc = if l < 2 { sc & 15 } else { sc >> 4 };
                        let k = d * (0.5 + sc as f32) * 0.25;
                        for j in 0..8 {
                            let v = k * IQ2_LEVEL[((idx >> (2 * j)) & 3) as usize] as f32;
                            y[g * 8 + j] = if (sg >> j) & 1 == 1 { -v } else { v };
                        }
                    }
                }
                Ty::Iq3W => {
                    let d = f16_at(b, 132);
                    for (i, y) in y.iter_mut().enumerate() {
                        let n = b[i / 8 * 4 + i % 4] >> (i % 8 / 4 * 4) & 15;
                        let s = b[128 + i / 64] >> (i / 32 % 2 * 4) & 15;
                        *y = d * (2 * s + 1) as f32 * (2 * n as i32 - 15) as f32;
                    }
                }
                Ty::Iq3Xxs | Ty::Iq3S => {
                    let d = f16_at(b, 0);
                    for g in 0..64 {
                        // four values per codebook entry
                        let sb = g / 8;
                        let (e, sg, k) = if ty == Ty::Iq3Xxs {
                            let s = u32::from_le_bytes(b[66 + 4 * sb..70 + 4 * sb].try_into().unwrap());
                            (IQ3XXS_GRID[b[2 + g] as usize], iq2xs_signs((s >> (7 * (g % 8 / 2))) & 127), d * (0.5 + (s >> 28) as f32) * 0.5)
                        } else {
                            let hi = (b[66 + sb] as usize >> (g % 8)) & 1;
                            (IQ3S_GRID[b[2 + g] as usize | hi << 8], b[74 + g / 2] as u32, d * (1.0 + 2.0 * (b[106 + sb / 2] >> (4 * (sb % 2)) & 15) as f32))
                        };
                        for j in 0..4 {
                            let v = k * ((e >> (8 * j)) & 255) as f32;
                            y[g * 4 + j] = if (sg >> (4 * (g % 2) + j)) & 1 == 1 { -v } else { v };
                        }
                    }
                }
                Ty::Iq1M => {
                    let sc: [u16; 4] = std::array::from_fn(|i| u16::from_le_bytes([b[48 + 2 * i], b[49 + 2 * i]]));
                    let d = f16_to_f32(sc[0] >> 12 | (sc[1] >> 8 & 0xf0) | (sc[2] >> 4 & 0xf00) | (sc[3] & 0xf000));
                    for g in 0..32 {
                        let h = b[32 + g / 2] as usize >> (4 * (g % 2));
                        let e = IQ1M_GRID[b[g] as usize | (h & 7) << 8];
                        let k = d * (2 * ((sc[g / 8] >> (3 * (g % 8 / 2))) & 7) + 1) as f32;
                        let shift = if h & 8 != 0 { -0.125 } else { 0.125 };
                        for j in 0..8 {
                            y[g * 8 + j] = k * ((e >> (2 * j) & 3) as f32 - 1.0 + shift);
                        }
                    }
                }
                Ty::Iq4Xs => {
                    let (d, hi) = (f16_at(b, 0), u16::from_le_bytes([b[2], b[3]]));
                    for i in 0..256 {
                        let j = i / 32;
                        let s = (b[4 + j / 2] >> (4 * (j % 2)) & 15) as i32 | ((hi >> (2 * j) & 3) as i32) << 4;
                        let q = b[8 + 16 * j + i % 16] >> (4 * (i % 32 / 16)) & 15;
                        y[i] = d * (s - 32) as f32 * IQ4_LEVEL[q as usize] as f32;
                    }
                }
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn q3k_round_trip() {
        let mut u = 7u64;
        let mut next = || {
            u ^= u << 13;
            u ^= u >> 7;
            u ^= u << 17;
            (u >> 40) as f32 / (1 << 24) as f32
        };
        let x: Vec<f32> = (0..256 * 64).map(|_| (0..6).map(|_| next()).sum::<f32>() - 3.0).map(|v| v * 0.01).collect();
        let (mut b, mut y) = (vec![0u8; 110 * 64], vec![0f32; x.len()]);
        quantize_q3k(&x, &mut b);
        dequantize(Ty::Q3K, &b, &mut y);
        let (e, a) = x.iter().zip(&y).fold((0.0, 0.0), |(e, a), (x, y)| (e + (x - y) * (x - y), a + x * x));
        println!("relative squared error {:.4}", e / a);
        assert!(e / a < 0.03);
    }

    /// Compares every decoder with values written by ggml itself.
    #[test]
    fn matches_ggml() {
        // the second file has the formats that came later
        let d = [&include_bytes!("../testdata/ggml.bin")[..], include_bytes!("../testdata/ggml2.bin")].concat();
        let (mut at, mut seen) = (0, 0);
        while at < d.len() {
            let h: Vec<usize> = (0..4).map(|i| i32::from_le_bytes(d[at + 4 * i..at + 4 * i + 4].try_into().unwrap()) as usize).collect();
            let raw = &d[at + 16..at + 16 + h[1] * h[2]];
            at += 16 + raw.len();
            let want: Vec<f32> = d[at..at + 8192].as_chunks().0.iter().map(|c| f32::from_le_bytes(*c)).collect();
            at += 8192;
            let Ok(ty) = Ty::from_id(h[0] as u32) else { continue };
            assert_eq!(ty.block(), (h[3], h[2]), "{ty:?}");
            let mut got = vec![0f32; 2048];
            dequantize(ty, raw, &mut got);
            for (i, (a, b)) in got.iter().zip(&want).enumerate() {
                assert!((a - b).abs() <= 1e-6 * b.abs().max(1e-6), "{ty:?} value {i}: {a} vs {b}");
            }
            seen += 1;
        }
        // F16 and BF16 too, but not IQ3_W: ggml does not have it, a test of the CPU kernels compares it with IQ3_S
        assert_eq!(seen, QUANTS.len() - 1 + 2 + MORE.len() + 1);
    }
}
