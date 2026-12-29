//! Experts that did not fit into VRAM.
//!
//! The arithmetic is the same as in the GPU kernels: activations are int8 with one scale per 32 values, sums
//! inside a group are exact integers. An expert gives the same result wherever it runs, up to float rounding.
//! There are two versions of every kernel, `avx2` and `baseline`; those two agree in every bit.
//!
//! The weights have the layout of the GPU (`kernels::pack`): 32 rows side by side, word j of a block of all 32 rows in
//! one 128-byte line. An expert can move between RAM and VRAM as it is, and here one AVX register holds the same 4 columns
//! of 8 rows, an SSE register those of 4.
mod avx2;
mod baseline;
mod pool;

use gguf::{Curve, Ty};
use gguf::quant::IQ2_LEVEL;
use gguf::tables::{IQ1M_GRID, IQ2S_GRID, IQ2XS_GRID, IQ2XXS_GRID, IQ3S_GRID, IQ3XXS_GRID};
use host::Isa;
pub use pool::Pool;
use std::sync::OnceLock;

/// Formats an expert may have when it lives in RAM.
pub fn supported(ty: Ty) -> bool {
    matches!(ty, Ty::Q4_0 | Ty::Q8_0 | Ty::Q2_0 | Ty::Iq4Nl | Ty::Iq4Xs | Ty::Q2K | Ty::Q3K | Ty::Q4K | Ty::Q5K | Ty::Q6K | Ty::Iq2Xs | Ty::Iq2S | Ty::Iq1M | Ty::Iq2Xxs | Ty::Iq3Xxs | Ty::Iq3S | Ty::Iq3W)
}

/// Quantized activations of one token.
#[derive(Default)]
#[repr(align(64))]
pub struct Act {
    q: Vec<V32>,
    /// Absolute values of `q`.
    a: Vec<V32>,
    s: Vec<f32>,
    /// Sums of 32 values.
    t: Vec<i32>,
}

#[derive(Clone, Copy)]
#[repr(align(32))]
struct V32([i8; 32]);

impl Act {
    pub fn set(&mut self, x: &[f32], isa: Isa) {
        let n = x.len() / 32;
        self.q.resize(n, V32([0; 32]));
        self.a.resize(n, V32([0; 32]));
        self.s.resize(n, 0.0);
        self.t.resize(n, 0);
        match isa {
            Isa::Avx2 => unsafe { avx2::quantize(x, &mut self.q, &mut self.s) },
            Isa::Baseline => baseline::quantize(x, &mut self.q, &mut self.s),
        }
        sizes(&self.q, &mut self.a, &mut self.t);
    }
}

host::twice! {
    /// Absolute values, and sums of 32.
    fn sizes(q: &[V32], a: &mut [V32], t: &mut [i32]) {
        for ((q, a), t) in q.iter().zip(a).zip(t) {
            // -128 stays the byte 128, which the products read without a sign
            a.0 = q.0.map(|v| v.wrapping_abs());
            *t = q.0.iter().map(|&v| v as i32).sum();
        }
    }
}

host::twice! {
    fn add_scaled(out: &mut [f32], x: &[f32], k: f32) {
        out.iter_mut().zip(x).for_each(|(o, v)| *o += v * k);
    }
}

/// Codebooks expanded to bytes.
struct Grids {
    xxs: Vec<u64>,
    xs: Vec<u64>,
    s: Vec<u64>,
    /// 8 times the entries of IQ1_M.
    one: Vec<u64>,
}

fn grids() -> &'static Grids {
    static G: OnceLock<Grids> = OnceLock::new();
    let ex = |g: &[u16], level: [i32; 4]| g.iter().map(|&v| (0..8).fold(0u64, |a, j| a | (level[(v as usize >> (2 * j)) & 3] as u8 as u64) << (8 * j))).collect();
    G.get_or_init(|| Grids { xxs: ex(&IQ2XXS_GRID, IQ2_LEVEL), xs: ex(&IQ2XS_GRID, IQ2_LEVEL), s: ex(&IQ2S_GRID, IQ2_LEVEL), one: ex(&IQ1M_GRID, [-8, 0, 8, 0]) })
}

/// What the 16 codes of IQ4 stand for.
const LEVEL: [i8; 16] = {
    let mut v = [0; 16];
    let mut i = 0;
    while i < 16 {
        v[i] = gguf::tables::IQ4_LEVEL[i];
        i += 1;
    }
    v
};

/// The curves of `bend`, as constants.
const SILU: u8 = 0;
const GELU: u8 = 1;
const RELU2: u8 = 2;
/// GELU with a tanh is x times a sigmoid too: x / (1 + exp(-GELU_IN x (1 + 0.044715 x^2))), with 2 sqrt(2 / pi).
const GELU_IN: f32 = 1.595_769_2;

/// g = curve(g) * u; `u` is not looked at if the curve has no second factor.
fn bend(isa: Isa, curve: Curve, g: &mut [f32], u: &[f32]) {
    match (isa, curve) {
        (Isa::Avx2, Curve::Silu) => unsafe { avx2::bend::<SILU>(g, u) },
        (Isa::Avx2, Curve::Gelu) => unsafe { avx2::bend::<GELU>(g, u) },
        (Isa::Avx2, Curve::Relu2) => unsafe { avx2::bend::<RELU2>(g, u) },
        (Isa::Baseline, Curve::Silu) => baseline::bend::<SILU>(g, u),
        (Isa::Baseline, Curve::Gelu) => baseline::bend::<GELU>(g, u),
        (Isa::Baseline, Curve::Relu2) => baseline::bend::<RELU2>(g, u),
    }
}

/// The sizes of an expert: inputs, hidden values, and how these come about.
#[derive(Clone, Copy, Debug)]
pub struct Shape {
    pub n: usize,
    pub ff: usize,
    pub curve: Curve,
}

/// Rows that are stored side by side.
const TILE: usize = 32;

/// The formats of `iq`, as constants.
const XXS: u8 = 0;
const XS: u8 = 1;
const S: u8 = 2;
const ONE: u8 = 3;
const XXS3: u8 = 4;
const S3: u8 = 5;

/// `out[i]` = row `from + i` of the matrix at `w` times the activations. Whole tiles only.
fn product(isa: Isa, ty: Ty, w: *const u8, x: &Act, nb: usize, from: usize, out: &mut [f32]) {
    let bytes = ty.row_bytes(nb * 256) * TILE;
    for (i, o) in out.as_chunks_mut::<TILE>().0.iter_mut().enumerate() {
        unsafe {
            let w = w.add((from / TILE + i) * bytes);
            match isa {
                Isa::Avx2 => avx2::tile(ty, w, x, nb, o),
                Isa::Baseline => baseline::tile(ty, w, x, nb, o),
            }
        }
    }
}

/// Copies `n` bytes from each source to its target, past the caches: the targets are only read by the GPU.
///
/// # Safety
/// Every pair must be valid for `n` bytes, on a 32-byte boundary, and nothing else may use the targets meanwhile.
pub unsafe fn copy_out(pool: &Pool, pairs: &[(*const u8, *mut u8)], n: usize) {
    const PIECE: usize = 64 << 10;
    struct Pairs<'a>(&'a [(*const u8, *mut u8)]);
    unsafe impl Sync for Pairs<'_> {}
    assert!(n.is_multiple_of(32) && pairs.iter().all(|p| (p.0 as usize).is_multiple_of(32) && (p.1 as usize).is_multiple_of(32)));
    let (p, per) = (Pairs(pairs), n.div_ceil(PIECE));
    pool.run(pairs.len() * per, &|i| {
        let p = &p;
        let ((from, to), at) = (p.0[i / per], i % per * PIECE);
        let (from, to, n) = unsafe { (from.add(at), to.add(at), PIECE.min(n - at)) };
        match pool.isa {
            Isa::Avx2 => unsafe { avx2::stream(from, to, n) },
            Isa::Baseline => unsafe { baseline::stream(from, to, n) },
        }
    });
}

/// Rows of IQ3_S as IQ3_W and back, both in the GPU's layout. Experts have the second form while they are in RAM: it takes 22%
/// more room, but the CPU multiplies it twice as fast.
struct Forms {
    /// Codebook entry -> four codes of positive weights, and the way back from their lower 3 bits.
    wide: [u32; 512],
    entry: [u16; 4096],
    /// Sign bits -> what they flip in the codes.
    flip: [u32; 16],
}

fn forms() -> &'static Forms {
    static F: OnceLock<Forms> = OnceLock::new();
    F.get_or_init(|| {
        // an odd weight v has the code (v + 15) / 2
        let wide: [u32; 512] = std::array::from_fn(|i| (IQ3S_GRID[i] >> 1) & 0x0707_0707 | 0x0808_0808);
        let mut entry = [0; 4096];
        wide.iter().enumerate().for_each(|(i, &w)| entry[short(w) as usize] = i as u16);
        Forms { wide, entry, flip: std::array::from_fn(|s| (0..4).map(|k| ((s as u32 >> k & 1) * 15) << (8 * k)).sum()) }
    })
}

/// The lower 3 bits of four codes side by side.
#[inline(always)]
fn short(w: u32) -> u32 {
    let w = w & 0x0707_0707;
    let w = (w | w >> 5) & 0x003F_003F;
    (w | w >> 10) & 0xFFF
}

type Line = [u32; TILE];
const NARROW: usize = 110;
const WIDE: usize = 134;

/// The blocks of a tile and its FP16 factors.
fn blocks(tile: &[u8], bytes: usize) -> (&[Line], &[u8]) {
    let (lines, odd) = tile.split_at(tile.len() / bytes * (bytes / 4 * 4));
    let (head, lines, tail) = unsafe { lines.align_to::<Line>() };
    assert!(head.is_empty() && tail.is_empty());
    (lines, odd)
}

fn blocks_mut(tile: &mut [u8], bytes: usize) -> (&mut [Line], &mut [u8]) {
    let (lines, odd) = tile.split_at_mut(tile.len() / bytes * (bytes / 4 * 4));
    let (head, lines, tail) = unsafe { lines.align_to_mut::<Line>() };
    assert!(head.is_empty() && tail.is_empty());
    (lines, odd)
}

host::twice! {
    /// Rows of `cols` weights from IQ3_S to IQ3_W.
    pub fn widen(cols: usize, from: &[u8], to: &mut [u8]) {
        let (f, tile) = (forms(), TILE * cols / 256);
        assert!(from.len().is_multiple_of(tile * NARROW) && from.len() / NARROW == to.len() / WIDE);
        for (s, d) in from.chunks_exact(tile * NARROW).zip(to.chunks_exact_mut(tile * WIDE)) {
            let ((s, so), (d, dodd)) = (blocks(s, NARROW), blocks_mut(d, WIDE));
            for (s, d) in s.as_chunks::<{ NARROW / 4 }>().0.iter().zip(d.as_chunks_mut::<{ WIDE / 4 }>().0) {
                for (w, d) in d[..32].iter_mut().enumerate() {
                    let (low, high, sign) = (&s[w / 2], &s[16 + w / 16], &s[18 + w / 4]);
                    for r in 0..TILE {
                        let (i, h, g) = (low[r] >> (16 * (w % 2)), high[r] >> (2 * (w % 16)), sign[r] >> (8 * (w % 4)));
                        let a = f.wide[(i & 255 | (h & 1) << 8) as usize] ^ f.flip[(g & 15) as usize];
                        let b = f.wide[(i >> 8 & 255 | (h & 2) << 7) as usize] ^ f.flip[(g >> 4 & 15) as usize];
                        d[r] = a | b << 4;
                    }
                }
                d[32] = s[26];
            }
            dodd.copy_from_slice(so);
        }
    }
}

host::twice! {
    /// Rows of `cols` weights from IQ3_W back to IQ3_S.
    pub fn narrow(cols: usize, from: &[u8], to: &mut [u8]) {
        let (f, tile) = (forms(), TILE * cols / 256);
        assert!(from.len().is_multiple_of(tile * WIDE) && from.len() / WIDE == to.len() / NARROW);
        for (s, d) in from.chunks_exact(tile * WIDE).zip(to.chunks_exact_mut(tile * NARROW)) {
            let ((s, so), (d, dodd)) = (blocks(s, WIDE), blocks_mut(d, NARROW));
            for (s, d) in s.as_chunks::<{ WIDE / 4 }>().0.iter().zip(d.as_chunks_mut::<{ NARROW / 4 }>().0) {
                d[..26].fill([0; TILE]);
                for (w, s) in s[..32].iter().enumerate() {
                    for r in 0..TILE {
                        // the entry and the signs of four codes
                        let back = |c: u32| {
                            let minus = !c >> 3 & 0x0101_0101;
                            (f.entry[short(c ^ (minus * 15)) as usize] as u32, minus.wrapping_mul(0x1020_4080) >> 28)
                        };
                        let ((a, sa), (b, sb)) = (back(s[r] & 0x0F0F_0F0F), back(s[r] >> 4 & 0x0F0F_0F0F));
                        d[w / 2][r] |= (a & 255 | (b & 255) << 8) << (16 * (w % 2));
                        d[16 + w / 16][r] |= (a >> 8 | b >> 8 << 1) << (2 * (w % 16));
                        d[18 + w / 4][r] |= (sa | sb << 4) << (8 * (w % 4));
                    }
                }
                d[26] = s[32];
            }
            dodd.copy_from_slice(so);
        }
    }
}

/// One expert for one token.
#[derive(Clone, Copy)]
pub struct Job {
    /// The format of gate and up, and that of down.
    pub ty: Ty,
    pub down: Ty,
    /// Gate rows, if the curve has two factors, up rows, down rows, in the GPU's layout, on a 32-byte boundary.
    pub blob: *const u8,
    pub token: usize,
    pub weight: f32,
}

unsafe impl Send for Job {}
unsafe impl Sync for Job {}

struct Raw(*mut f32);
unsafe impl Sync for Raw {}
impl Raw {
    /// # Safety
    /// Callers must write disjoint ranges.
    #[allow(clippy::mut_from_ref)]
    unsafe fn at(&self, i: usize, n: usize) -> &mut [f32] {
        unsafe { std::slice::from_raw_parts_mut(self.0.add(i), n) }
    }
}

/// Scratch space that lives as long as the engine, so that a miss never allocates.
#[derive(Default)]
pub struct Scratch {
    x: Vec<Act>,
    h: Vec<Act>,
    g: Vec<f32>,
    part: Vec<f32>,
}

/// Adds `weight * expert(x[token])` for every job into `out[token]`. `x` and `out` are [tokens][n].
/// Jobs of one expert run together, tile by tile, so that its weights come from RAM once.
pub fn experts(pool: &Pool, sc: &mut Scratch, jobs: &mut [Job], x: &[f32], out: &mut [f32], shape: Shape) {
    let Shape { n, ff, curve } = shape;
    let up = if curve == Curve::Relu2 { 1 } else { 2 };
    const RG: usize = 64; // rows per task
    let (nt, isa) = (x.len() / n, pool.isa);
    sc.x.resize_with(nt.max(sc.x.len()), Act::default);
    sc.h.resize_with(jobs.len().max(sc.h.len()), Act::default);
    sc.g.resize((jobs.len() * up * ff).max(sc.g.len()), 0.0);
    sc.part.resize((jobs.len() * n).max(sc.part.len()), 0.0);
    jobs.sort_unstable_by_key(|j| (j.blob as usize, j.token));
    let jobs = &*jobs;
    let mut seen = vec![false; nt];
    for j in jobs {
        if !std::mem::replace(&mut seen[j.token], true) {
            sc.x[j.token].set(&x[j.token * n..][..n], isa);
        }
    }
    let mut runs: Vec<std::ops::Range<usize>> = vec![];
    for (i, j) in jobs.iter().enumerate() {
        match runs.last_mut() {
            Some(r) if jobs[r.start].blob == j.blob => r.end = i + 1,
            _ => runs.push(i..i + 1),
        }
    }
    // one matrix with `rows` rows times the vectors of all jobs of a run
    let multiply = |start: usize, rows: usize, cols: usize, act: &[&Act], to: &Raw| {
        let per = rows / RG;
        pool.run(runs.len() * per, &|i| {
            let (run, r0) = (&runs[i / per], i % per * RG);
            for r in (r0..r0 + RG).step_by(TILE) {
                for (k, j) in run.clone().zip(&jobs[run.clone()]) {
                    let o = unsafe { to.at(k * rows + r, TILE) };
                    product(isa, if start == 0 { j.ty } else { j.down }, unsafe { j.blob.add(j.ty.row_bytes(start * n)) }, act[k], cols / 256, r, o);
                }
            }
        });
    };
    multiply(0, up * ff, n, &jobs.iter().map(|j| &sc.x[j.token]).collect::<Vec<_>>(), &Raw(sc.g.as_mut_ptr()));
    for (i, h) in sc.h.iter_mut().take(jobs.len()).enumerate() {
        let (a, b) = sc.g[i * up * ff..(i + 1) * up * ff].split_at_mut(ff);
        bend(isa, curve, a, b);
        h.set(a, isa);
    }
    multiply(up * ff, n, ff, &sc.h.iter().collect::<Vec<_>>(), &Raw(sc.part.as_mut_ptr()));
    for (i, j) in jobs.iter().enumerate() {
        add_scaled(&mut out[j.token * n..][..n], &sc.part[i * n..][..n], j.weight);
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use gguf::quant::dequantize;

    const NEW: [Ty; 6] = [Ty::Q4_0, Ty::Q8_0, Ty::Q2_0, Ty::Iq4Nl, Ty::Iq4Xs, Ty::Q6K];
    const QWEN: Shape = Shape { n: 2048, ff: 512, curve: Curve::Silu };
    const ALL: [Ty; 11] = [Ty::Q2K, Ty::Q3K, Ty::Q4K, Ty::Q5K, Ty::Iq2Xs, Ty::Iq2S, Ty::Iq1M, Ty::Iq2Xxs, Ty::Iq3Xxs, Ty::Iq3S, Ty::Iq3W];

    struct Rng(u64);
    impl Rng {
        fn u(&mut self) -> u64 {
            self.0 ^= self.0 << 13;
            self.0 ^= self.0 >> 7;
            self.0 ^= self.0 << 17;
            self.0
        }
        fn f(&mut self) -> f32 {
            (self.u() >> 40) as f32 / (1 << 24) as f32
        }
        fn n(&mut self) -> f32 {
            (-2.0 * (self.f() + 1e-9).ln()).sqrt() * (std::f32::consts::TAU * self.f()).cos()
        }
    }

    /// The three matrices of an expert as they lie in RAM, aligned.
    fn packed(ty: Ty, raw: &[u8], n: usize, ff: usize, up: usize) -> (Vec<u8>, usize) {
        let (part, one) = (raw.len() / (up + 1), ty.row_bytes(n * ff));
        let mut v = vec![0u8; (up + 1) * one + 64];
        let at = v.as_ptr().align_offset(64);
        for i in 0..up + 1 {
            kernels::pack(ty, if i < up { n } else { ff }, &raw[i * part..][..part], &mut v[at + i * one..][..one]);
        }
        (v, at)
    }

    fn blob(r: &mut Rng, ty: Ty, values: usize) -> Vec<u8> {
        let (bn, bb) = ty.block();
        let mut v: Vec<u8> = (0..values / bn * bb).map(|_| (r.u() >> 32) as u8).collect();
        let at: &[usize] = match ty {
            Ty::Q2K => &[80, 82],
            Ty::Q3K => &[108],
            Ty::Q4K | Ty::Q5K => &[0, 2],
            Ty::Iq3W => &[132],
            Ty::Q6K => &[208],
            _ => &[0],
        };
        for b in v.chunks_exact_mut(bb) {
            for &a in at {
                let h = 0x1000u16 | (r.u() as u16 & 0x7ff);
                if ty == Ty::Iq1M {
                    (0..4).for_each(|i| b[49 + 2 * i] = b[49 + 2 * i] & 15 | ((h >> (4 * i)) as u8) << 4);
                    continue;
                }
                b[a..a + 2].copy_from_slice(&h.to_le_bytes());
            }
        }
        v
    }

    #[test]
    fn experts_match_fp32() {
        let nt = 2;
        let mut r = Rng(88172645463325252);
        // the other version without workers, as on a single core
        let (pool, plain) = (Pool::new(), Pool::with(Isa::Baseline, &[], false, Default::default()));
        let mut sc = Scratch::default();
        let old = ALL.map(|ty| (ty, QWEN));
        let new = NEW.iter().enumerate().map(|(i, &ty)| (ty, [Shape { n: 2816, ff: 768, curve: Curve::Gelu }, Shape { n: 2048, ff: 1536, curve: Curve::Silu }, Shape { n: 2816, ff: 2048, curve: Curve::Relu2 }][i % 3]));
        for (ty, shape) in old.into_iter().chain(new) {
            let Shape { n, ff, curve } = shape;
            let up = if curve == Curve::Relu2 { 1 } else { 2 };
            assert!(supported(ty));
            let x: Vec<f32> = (0..nt * n).map(|_| r.n()).collect();
            let blobs: Vec<Vec<u8>> = (0..3).map(|_| blob(&mut r, ty, (up + 1) * n * ff)).collect();
            let ram: Vec<_> = blobs.iter().map(|b| packed(ty, b, n, ff, up)).collect();
            // (expert, token, weight); expert 0 serves both tokens
            let uses = [(0, 0, 0.7f32), (1, 1, 0.2), (2, 1, 0.4), (0, 1, 0.3)];
            let mut jobs: Vec<Job> = uses.map(|(e, token, weight)| Job { ty, down: ty, blob: &ram[e].0[ram[e].1], token, weight }).to_vec();
            let mut got = vec![0f32; nt * n];
            experts(&pool, &mut sc, &mut jobs, &x, &mut got, shape);
            let mut other = vec![0f32; nt * n];
            experts(&plain, &mut sc, &mut jobs, &x, &mut other, shape);
            let differ = got.iter().zip(&other).filter(|(a, b)| a.to_bits() != b.to_bits()).count();
            assert!(differ == 0, "{ty:?}: {differ} values differ between {} and {}", pool.isa.name(), plain.isa.name());
            let mut want = vec![0f64; nt * n];
            for (e, token, weight) in uses {
                let mut w = vec![0f32; (up + 1) * n * ff];
                dequantize(ty, &blobs[e], &mut w);
                let x = &x[token * n..][..n];
                let dot = |w: &[f32], x: &[f32]| w.iter().zip(x).map(|(a, b)| *a as f64 * *b as f64).sum::<f64>();
                let h: Vec<f32> = (0..ff)
                    .map(|i| {
                        let g = dot(&w[i * n..][..n], x);
                        let u = || dot(&w[(ff + i) * n..][..n], x);
                        (match curve {
                            Curve::Silu => g / (1.0 + (-g).exp()) * u(),
                            Curve::Gelu => 0.5 * g * (1.0 + (std::f64::consts::FRAC_2_PI.sqrt() * g * (1.0 + 0.044715 * g * g)).tanh()) * u(),
                            Curve::Relu2 => g.max(0.0).powi(2),
                        }) as f32
                    })
                    .collect();
                for i in 0..n {
                    want[token * n + i] += weight as f64 * dot(&w[up * ff * n + i * ff..][..ff], &h);
                }
            }
            let (mut ab, mut aa, mut bb) = (0f64, 0f64, 0f64);
            for (a, b) in got.iter().zip(&want) {
                ab += *a as f64 * b;
                aa += (*a as f64).powi(2);
                bb += b * b;
            }
            let c = ab / (aa * bb).sqrt();
            println!("{ty:?} {curve:?} cosine {c:.7}");
            assert!(c > 0.9995, "{ty:?}: cosine {c}");
        }
    }

    /// What an AMD Zen 2 computed, by both versions.
    const FINGERPRINT: u64 = 0x1bcc87a6c9aea2e9;
    /// The same for what came later.
    const FINGERPRINT_NEW: u64 = 0xf93a731f92dfad30;

    /// Both versions of every step give the same bits, for ordinary activations and for awkward ones.
    #[test]
    fn both_versions_give_the_same_bits() {
        assert_eq!(fingerprint(&ALL, &[Curve::Silu]), FINGERPRINT);
        assert_eq!(fingerprint(&NEW, &[Curve::Gelu, Curve::Relu2]), FINGERPRINT_NEW);
    }

    fn fingerprint(types: &[Ty], curves: &[Curve]) -> u64 {
        if host::best() != Isa::Avx2 {
            println!("this CPU runs only the baseline version; its results are compared with those of another one");
        }
        let fast = host::best();
        // of all results, on any CPU
        let mut print = 0xcbf29ce484222325u64;
        let cols = 2048;
        let mut r = Rng(99);
        // without `ln` and `cos`: the C library has versions of them for FMA, which differ in the last bit
        let n = |r: &mut Rng| r.f() * 6.0 - 3.0;
        let bits = |v: &[f32]| v.iter().map(|v| v.to_bits()).collect::<Vec<_>>();
        for round in 0..40 {
            let x: Vec<f32> = (0..cols)
                .map(|i| match round % 5 {
                    0 => n(&mut r),
                    // all at the limits, so that the 16-bit sums are as large as they get
                    1 => if r.u() & 1 == 0 { 1.0 } else { -1.0 },
                    2 => 1.0,
                    3 => if i % 97 == 0 { n(&mut r) * 1e3 } else { n(&mut r) * 1e-3 },
                    _ => if i / 32 % 2 == 0 { 0.0 } else { n(&mut r) },
                })
                .collect();
            let (mut a, mut b) = (Act::default(), Act::default());
            a.set(&x, fast);
            b.set(&x, Isa::Baseline);
            assert!(a.q.iter().zip(&b.q).all(|(a, b)| a.0 == b.0) && bits(&a.s) == bits(&b.s));
            for &ty in types {
                let raw = if round % 5 == 2 {
                    // the largest codes everywhere, with the scale of an ordinary block
                    let mut v = blob(&mut r, ty, cols * TILE);
                    if NEW.contains(&ty) || matches!(ty, Ty::Q2K | Ty::Q3K | Ty::Q4K | Ty::Q5K | Ty::Iq3W) {
                        let (bb, keep) = (ty.block().1, match ty { Ty::Q2K => 80..84, Ty::Q3K => 108..110, Ty::Iq3W => 132..134, Ty::Q4K | Ty::Q5K => 0..4, Ty::Q6K => 208..210, _ => 0..2 });
                        let most = if ty == Ty::Q8_0 { 128 } else { 255 };
                        v.iter_mut().enumerate().filter(|(i, _)| !keep.contains(&(i % bb))).for_each(|(_, v)| *v = most);
                    }
                    v
                } else {
                    blob(&mut r, ty, cols * TILE)
                };
                let mut w = vec![V32([0; 32]); raw.len() / 32 + 1];
                let w = unsafe { std::slice::from_raw_parts_mut(w.as_mut_ptr().cast::<u8>(), raw.len()) };
                kernels::pack(ty, cols, &raw, w);
                let (mut p, mut q) = ([0f32; TILE], [0f32; TILE]);
                product(fast, ty, w.as_ptr(), &a, cols / 256, 0, &mut p);
                product(Isa::Baseline, ty, w.as_ptr(), &a, cols / 256, 0, &mut q);
                assert!(bits(&p) == bits(&q), "{ty:?}, round {round}: {p:?} {q:?}");
                q.iter().for_each(|v| print = (print ^ v.to_bits() as u64).wrapping_mul(0x100000001b3));
            }
            for &c in curves {
                let mut g: Vec<f32> = x.iter().map(|v| v * 9.0).collect();
                let mut h = g.clone();
                bend(fast, c, &mut g, &x);
                bend(Isa::Baseline, c, &mut h, &x);
                assert!(bits(&g) == bits(&h), "{c:?}, round {round}");
                h.iter().for_each(|v| print = (print ^ v.to_bits() as u64).wrapping_mul(0x100000001b3));
            }
        }
        println!("fingerprint {print:016x}");
        print
    }

    /// Every task runs once, with any number of workers and also if they are more than cores.
    #[test]
    fn pools_of_all_sizes() {
        for (cpus, pinned) in [(&[][..], false), (&[0], false), (&[0, 0, 0], true), (&[0, 1, 2, 3, 4, 5, 6], false)] {
            let pool = Pool::with(Isa::Baseline, cpus, pinned, std::time::Duration::from_micros(50));
            for n in (0..600).chain([5000]) {
                let seen: Vec<_> = (0..n).map(|_| std::sync::atomic::AtomicU8::new(0)).collect();
                pool.run(n, &|i| {
                    seen[i].fetch_add(1, std::sync::atomic::Ordering::Relaxed);
                });
                assert!(seen.iter().all(|s| s.load(std::sync::atomic::Ordering::Relaxed) == 1));
            }
        }
    }

    /// IQ3_S blocks of a file as IQ3_W.
    fn written_out(b: &[u8], out: &mut [u8]) {
        assert!(b.len().is_multiple_of(110) && out.len() == b.len() / 110 * 134);
        for (b, o) in b.as_chunks::<110>().0.iter().zip(out.as_chunks_mut::<134>().0) {
            for g in 0..64 {
                let e = IQ3S_GRID[b[2 + g] as usize | (b[66 + g / 8] as usize >> (g % 8) & 1) << 8].to_le_bytes();
                let sign = b[74 + g / 2] >> (g % 2 * 4);
                for (k, e) in e.iter().enumerate() {
                    let n = (if sign >> k & 1 == 1 { 15 - e } else { 15 + e }) / 2;
                    let o = &mut o[g / 2 * 4 + k];
                    *o = if g % 2 == 0 { n } else { *o | n << 4 };
                }
            }
            o[128..132].copy_from_slice(&b[106..110]);
            o[132..].copy_from_slice(&b[..2]);
        }
    }

    #[test]
    fn both_forms_are_the_same_weights() {
        let (n, ff) = (2048, 512);
        let raw = blob(&mut Rng(77), Ty::Iq3S, 3 * n * ff);
        let mut wide = vec![0; raw.len() / NARROW * WIDE];
        written_out(&raw, &mut wide);
        let (mut a, mut b) = (vec![0f32; 3 * n * ff], vec![0f32; 3 * n * ff]);
        dequantize(Ty::Iq3S, &raw, &mut a);
        dequantize(Ty::Iq3W, &wide, &mut b);
        assert!(a == b);
        let ((s, si), (w, wi)) = (packed(Ty::Iq3S, &raw, n, ff, 2), packed(Ty::Iq3W, &wide, n, ff, 2));
        let one = |bytes: usize| bytes * n * ff / 256;
        let (mut there, mut back) = (vec![V32([0; 32]); one(3 * WIDE) / 32 + 4], vec![V32([0; 32]); one(3 * NARROW) / 32 + 4]);
        let there = unsafe { std::slice::from_raw_parts_mut(there.as_mut_ptr().cast::<u8>(), one(3 * WIDE)) };
        let back = unsafe { std::slice::from_raw_parts_mut(back.as_mut_ptr().cast::<u8>(), one(3 * NARROW)) };
        let mut us = [f64::MAX; 2];
        for _ in 0..16 {
            for (part, cols) in [n, n, ff].into_iter().enumerate() {
                let t = std::time::Instant::now();
                widen(cols, &s[si + part * one(NARROW)..][..one(NARROW)], &mut there[part * one(WIDE)..][..one(WIDE)]);
                us[0] = us[0].min(t.elapsed().as_secs_f64() * 3e6);
                let t = std::time::Instant::now();
                narrow(cols, &there[part * one(WIDE)..][..one(WIDE)], &mut back[part * one(NARROW)..][..one(NARROW)]);
                us[1] = us[1].min(t.elapsed().as_secs_f64() * 3e6);
            }
        }
        println!("an expert: {:.0} us to the wide form, {:.0} us back", us[0], us[1]);
        assert!(there[..] == w[wi..][..there.len()] && back[..] == s[si..][..back.len()]);
    }

    #[test]
    fn copies_are_exact() {
        let n = (150 << 10) + 32;
        let from: Vec<Vec<V32>> = (0..3).map(|k| (0..n / 32).map(|i| V32(std::array::from_fn(|j| (i * 7 + j + k) as i8))).collect()).collect();
        let mut to = vec![vec![V32([0; 32]); n / 32 + 1]; 3];
        let pairs: Vec<_> = from.iter().zip(&mut to).map(|(a, b)| (a.as_ptr().cast(), b.as_mut_ptr().cast())).collect();
        unsafe { copy_out(&Pool::new(), &pairs, n) };
        for (a, b) in from.iter().zip(&to) {
            assert!(a.iter().zip(b).all(|(a, b)| a.0 == b.0) && b[n / 32].0 == [0; 32]);
        }
    }

    #[test]
    fn speed_of_one_expert() {
        let (n, ff) = (2048, 512);
        let mut r = Rng(5);
        let pool = Pool::new();
        println!("{}, {} threads", pool.isa.name(), pool.threads());
        let mut sc = Scratch::default();
        let x: Vec<f32> = (0..n).map(|_| r.n()).collect();
        for ty in ALL.into_iter().chain(NEW) {
            // 128 different experts, so that the weights come from RAM and not from L3
            let blobs: Vec<_> = (0..128).map(|_| packed(ty, &blob(&mut r, ty, 3 * n * ff), n, ff, 2)).collect();
            let mut out = vec![0f32; n];
            // the best of 16 rounds: other programs take the cores and the memory now and then
            let s = (0..16)
                .map(|_| {
                    let t = std::time::Instant::now();
                    for (b, at) in &blobs {
                        experts(&pool, &mut sc, &mut [Job { ty, down: ty, blob: &b[*at], token: 0, weight: 1.0 }], &x, &mut out, QWEN);
                    }
                    t.elapsed().as_secs_f64() / 128.0
                })
                .fold(f64::MAX, f64::min);
            println!("{ty:?}: {:.0} us per expert, {:.1} GB/s", s * 1e6, ty.row_bytes(3 * n * ff) as f64 / s / 1e9);
        }
    }

    /// One missing expert at a time as in a step: the threads wait ~150 us in between and the input is new.
    /// PASCALINE_CALLER pins the thread that asks, PASCALINE_CPUS the workers.
    #[test]
    fn speed_with_pauses() {
        if let Some(c) = std::env::var("PASCALINE_CALLER").ok().and_then(|v| v.parse::<usize>().ok()) {
            host::sys::pin(c);
        }
        let (n, ff) = (2048, 512);
        let mut r = Rng(5);
        let pool = Pool::new();
        let mut sc = Scratch::default();
        let mut x: Vec<f32> = (0..n).map(|_| r.n()).collect();
        for ty in [Ty::Q3K, Ty::Iq2S] {
            let blobs: Vec<_> = (0..96).map(|_| packed(ty, &blob(&mut r, ty, 3 * n * ff), n, ff, 2)).collect();
            let mut out = vec![0f32; n];
            let mut all = vec![];
            for round in 0..12 {
                for (b, at) in &blobs {
                    let p = std::time::Instant::now();
                    while p.elapsed().as_micros() < 150 {
                        std::hint::spin_loop();
                    }
                    x.iter_mut().for_each(|v| *v = -*v);
                    let t = std::time::Instant::now();
                    experts(&pool, &mut sc, &mut [Job { ty, down: ty, blob: &b[*at], token: 0, weight: 1.0 }], &x, &mut out, QWEN);
                    if round > 0 {
                        all.push(t.elapsed().as_secs_f64() * 1e6);
                    }
                }
            }
            all.sort_by(f64::total_cmp);
            print!("{ty:?} median {:.0} mean {:.0} p90 {:.0} us;  ", all[all.len() / 2], all.iter().sum::<f64>() / all.len() as f64, all[all.len() * 9 / 10]);
        }
        println!("END");
    }
}
