//! `kernel-check`: every GPU kernel against a plain FP32/FP64 reference on the CPU.
use cuda::{Gpu, Pinned, Ptr, Vram, launch};
use gguf::Ty;
use gguf::quant::{QUANTS, dequantize};
use kernels::{KEPT, KEPT_ROWS, Kernels, MOST};

type Result<T> = std::result::Result<T, String>;

pub struct Rng(u64);

impl Rng {
    pub fn new(s: u64) -> Rng {
        Rng(s.wrapping_mul(0x9E37_79B9_7F4A_7C15) | 1)
    }
    pub fn u(&mut self) -> u64 {
        self.0 ^= self.0 << 13;
        self.0 ^= self.0 >> 7;
        self.0 ^= self.0 << 17;
        self.0
    }
    pub fn f(&mut self) -> f32 {
        (self.u() >> 40) as f32 / (1u64 << 24) as f32
    }
    /// Normal distribution.
    pub fn n(&mut self) -> f32 {
        (-2.0 * (self.f() + 1e-9).ln()).sqrt() * (std::f32::consts::TAU * self.f()).cos()
    }
    pub fn vec(&mut self, n: usize, k: f32) -> Vec<f32> {
        (0..n).map(|_| self.n() * k).collect()
    }
    /// Random bits with sane FP16 scales, so that every bit pattern of the format is exercised.
    pub fn blocks(&mut self, ty: Ty, values: usize) -> Vec<u8> {
        let (bn, bb) = ty.block();
        let mut v: Vec<u8> = (0..values / bn * bb).map(|_| (self.u() >> 32) as u8).collect();
        for b in v.chunks_exact_mut(bb) {
            let mut half = |b: &mut [u8], at: usize| {
                let h = 0x1000u16 | (self.u() as u16 & 0x07ff); // about 0.0005 .. 0.002
                b[at..at + 2].copy_from_slice(&h.to_le_bytes());
            };
            match ty {
                Ty::Q2K => {
                    half(b, 80);
                    half(b, 82);
                }
                Ty::Q3K => half(b, 108),
                Ty::Iq3W => half(b, 132),
                Ty::Q4K | Ty::Q5K => {
                    half(b, 0);
                    half(b, 2);
                }
                Ty::Q6K => half(b, 208),
                Ty::Iq1M => {
                    // its FP16 scale is spread over the top bits of four words
                    let mut h = [0u8; 2];
                    half(&mut h, 0);
                    for i in 0..4 {
                        b[49 + 2 * i] = b[49 + 2 * i] & 15 | (h[i / 2] >> (4 * (i % 2))) << 4;
                    }
                }
                _ => half(b, 0),
            }
        }
        v
    }
}

/// Where the lines go: to the terminal, or to `doctor`, which counts them.
static COLLECTED: std::sync::Mutex<Option<Vec<String>>> = std::sync::Mutex::new(None);

fn tell(l: String) {
    match &mut *COLLECTED.lock().unwrap() {
        Some(k) => k.push(l),
        None => println!("{l}"),
    }
}

macro_rules! say {
    ($($t:tt)*) => { tell(format!($($t)*)) };
}

/// Runs the check without printing anything and returns its lines.
pub fn quietly(g: &Gpu, k: &Kernels) -> Result<Vec<String>> {
    *COLLECTED.lock().unwrap() = Some(vec![]);
    let r = run(g, k);
    let l = COLLECTED.lock().unwrap().take().unwrap_or_default();
    r.map(|_| l)
}

/// (cosine, largest error relative to the RMS of the reference)
pub fn compare(got: &[f32], want: &[f32]) -> (f64, f64) {
    assert_eq!(got.len(), want.len());
    let (mut ab, mut aa, mut bb, mut e) = (0f64, 0f64, 0f64, 0f64);
    for (&a, &b) in got.iter().zip(want) {
        let (a, b) = (a as f64, b as f64);
        ab += a * b;
        aa += a * a;
        bb += b * b;
        e = if a.is_finite() { e.max((a - b).abs()) } else { f64::INFINITY };
    }
    let rms = (bb / want.len() as f64).sqrt();
    (ab / (aa * bb).sqrt().max(1e-300), e / rms.max(1e-300))
}

pub(crate) struct Bench<'a> {
    pub g: &'a Gpu,
    pub bad: usize,
    pub keep: Vec<Vram>,
}

impl Bench<'_> {
    pub(crate) fn up<T: Copy>(&mut self, v: &[T]) -> Result<Ptr> {
        let b = Vram::new(size_of_val(v))?;
        self.g.write(b.p, v)?;
        let p = b.p;
        self.keep.push(b);
        Ok(p)
    }
    pub(crate) fn buf(&mut self, bytes: usize) -> Result<Ptr> {
        let b = Vram::new(bytes)?;
        self.g.zero(b.p, bytes)?;
        let p = b.p;
        self.keep.push(b);
        Ok(p)
    }
    /// Reads int8 values back as floats and checks the sums of 16 that go with them.
    pub(crate) fn int8(&mut self, a: (Ptr, Ptr, Ptr), n: usize) -> Result<Vec<f32>> {
        let (mut q, mut m) = (vec![0i8; n], vec![0i16; n / 16]);
        self.g.read(&mut q, a.0)?;
        self.g.read(&mut m, a.2)?;
        let s = self.g.read_vec(a.1, n / 32)?;
        if q.chunks(16).zip(&m).any(|(q, &m)| q.iter().map(|&v| v as i16).sum::<i16>() != m) {
            say!("FAIL sums of 16 int8 values");
            self.bad += 1;
        }
        Ok(q.iter().enumerate().map(|(i, &v)| v as f32 * s[i / 32]).collect())
    }
    pub(crate) fn act(&mut self, n: usize) -> Result<(Ptr, Ptr, Ptr)> {
        Ok((self.buf(n)?, self.buf(n / 8)?, self.buf(n / 8)?))
    }
    pub(crate) fn report(&mut self, name: &str, got: &[f32], want: &[f32], min: f64) {
        let (c, e) = compare(got, want);
        let ok = c >= min;
        self.bad += !ok as usize;
        say!("{:<4} {name:<34} cosine {c:.7}  max error {e:.5} rms", if ok { "ok" } else { "FAIL" });
    }
}

pub(crate) fn dense(w: &[f32], x: &[f32], rows: usize, cols: usize, y: &mut Vec<f32>) {
    for r in 0..rows {
        y.push(w[r * cols..(r + 1) * cols].iter().zip(x).map(|(&a, &b)| a as f64 * b as f64).sum::<f64>() as f32);
    }
}

pub(crate) fn sigmoid(x: f32) -> f32 {
    1.0 / (1.0 + (-x).exp())
}

pub(crate) fn silu(x: f32) -> f32 {
    x * sigmoid(x)
}

/// Tells about local memory and registers, and returns how many kernels use the former.
pub(crate) fn resources(all: &[&cuda::Func]) -> usize {
    let mut spill = 0;
    for f in all.iter().filter(|f| f.lmem != 0) {
        say!("FAIL {:<34} uses {} bytes of local memory per thread", f.name, f.lmem);
        spill += 1;
    }
    let most = all.iter().max_by_key(|f| f.regs).unwrap();
    say!("{} kernels loaded, {spill} with local memory, most registers: {} ({})", all.len(), most.regs, most.name);
    spill
}

pub fn run(g: &Gpu, k: &Kernels) -> Result<bool> {
    say!("{}, CUDA {}.{}", g.name, g.driver / 1000, g.driver % 1000 / 10);
    let spill = resources(&k.all());
    let mut b = Bench { g, bad: spill, keep: vec![] };
    let mut r = Rng::new(7);
    let quant = |b: &mut Bench, x: &[f32]| -> Result<(Ptr, Ptr, Ptr)> {
        let n = x.len();
        let (p, q, s, m) = (b.up(x)?, b.buf(n)?, b.buf(n / 8)?, b.buf(n / 8)?);
        launch!(g, &k.quantize, [(n / 256).max(1) as u32, 1, 1], p, q, s, m, (n / 32) as i32)?;
        Ok((q, s, m))
    };
    for ty in QUANTS {
        // cols: Qwen4 gates, experts' down, 35B rows, 9B rows, Qwen4 streams, 9B ffn_down
        for (cols, rows) in [(256usize, 8192usize), (512, 2048), (2048, 96), (4096, 288), (8192, 288), (12288, 64)] {
            let w = r.blocks(ty, rows * cols);
            let mut wf = vec![0f32; rows * cols];
            dequantize(ty, &w, &mut wf);
            let mut packed = vec![0u8; w.len()];
            kernels::pack(ty, cols, &w, &mut packed);
            let wp = b.up(&packed)?;
            let (bx, ls) = kernels::mm_grid(rows, cols);
            for nt in [1usize, 2, 3, 4, 8] {
                let x = r.vec(nt * cols, 1.0);
                let (q, s, m) = quant(&mut b, &x)?;
                // results of several matrices may share a row
                let stride = rows + 64;
                let y = b.buf(nt * stride * 4)?;
                let f = k.fmt[&ty].mm(nt).0;
                launch!(g, f, [bx, 1, 1], wp, q, s, m, y, rows as i32, cols as i32, ls, stride as i32)?;
                let all = g.read_vec(y, nt * stride)?;
                let got: Vec<f32> = all.chunks(stride).flat_map(|r| r[..rows].to_vec()).collect();
                let mut want = vec![];
                for t in 0..nt {
                    dense(&wf, &x[t * cols..(t + 1) * cols], rows, cols, &mut want);
                }
                b.report(&format!("mm{nt} {} {cols}x{rows}", ty.tag()), &got, &want, 0.9995);
                // one block for each 8 tiles, and the most tiles that a block may get
                for rounds in [1, (rows / kernels::TILE).div_ceil(8)] {
                    if nt != 8 || rounds > 1 && cols > 2048 {
                        continue;
                    }
                    g.zero(y, nt * stride * 4)?;
                    launch!(g, k.fmt[&ty].long(cols), [rows.div_ceil(8 * kernels::TILE).div_ceil(rounds) as u32, 1, 1], wp, q, s, m, y, rows as i32, cols as i32, rounds as i32, stride as i32)?;
                    let all = g.read_vec(y, nt * stride)?;
                    if all.chunks(stride).any(|r| r[rows..].iter().any(|&v| v != 0.0)) {
                        return Err(format!("mm_long {} writes outside of its rows", ty.tag()));
                    }
                    let got: Vec<f32> = all.chunks(stride).flat_map(|r| r[..rows].to_vec()).collect();
                    b.report(&format!("mm_long {} {cols}x{rows}, {rounds} times", ty.tag()), &got, &want, 0.9995);
                }
            }
        }
        b.keep.clear();
        experts(&mut b, k, &mut r, ty, ty)?;
        b.keep.clear();
    }
    experts(&mut b, k, &mut r, Ty::Iq2Xs, Ty::Q2K)?;
    norms(&mut b, k, &mut r)?;
    b.keep.clear();
    prediction(&mut b, k, &mut r)?;
    b.keep.clear();
    for q4 in [false, true] {
        gdn(&mut b, k, &mut r, q4)?;
        b.keep.clear();
    }
    attention(&mut b, k, &mut r, 2)?;
    attention(&mut b, k, &mut r, 4)?;
    b.keep.clear();
    blocks(&mut b, k, &mut r)?;
    b.keep.clear();
    streams(&mut b, k, &mut r)?;
    b.keep.clear();
    ngram(&mut b, k, &mut r)?;
    b.keep.clear();
    bf16(&mut b, k, &mut r)?;
    say!("{}", if b.bad == 0 { "all kernels passed" } else { "some kernels FAILED" });
    Ok(b.bad == 0)
}

fn experts(b: &mut Bench, k: &Kernels, r: &mut Rng, ty: Ty, dty: Ty) -> Result<()> {
    let g = b.g;
    let (ff, n, nt) = (512usize, 2048usize, 9usize);
    let (part, start) = (ty.row_bytes(n) * ff, (2 * ty.row_bytes(n * ff) / 4) as i32);
    let tag = if ty == dty { ty.tag().to_string() } else { format!("{}/{}", ty.tag(), dty.tag()) };
    let mut ptrs = vec![0u64; 256];
    let (mut w, mut blobs) = (vec![], vec![]);
    for e in 0..9 {
        let (blob, down) = (r.blocks(ty, 2 * ff * n), r.blocks(dty, ff * n));
        let mut f = vec![0f32; 3 * ff * n];
        dequantize(ty, &blob, &mut f[..2 * ff * n]);
        dequantize(dty, &down, &mut f[2 * ff * n..]);
        let mut packed = vec![0u8; blob.len() + down.len()];
        for i in 0..2 {
            kernels::pack(ty, n, &blob[i * part..(i + 1) * part], &mut packed[i * part..(i + 1) * part]);
        }
        kernels::pack(dty, ff, &down, &mut packed[2 * part..]);
        ptrs[e * 7] = b.up(&packed)?;
        blobs.push(packed);
        w.push(f);
    }
    // the second token uses expert 5, which stays outside VRAM: it must add exactly nothing
    let ids: Vec<u8> = (0..8).map(|e| e * 7).chain([5, 56, 7, 14, 21, 28, 35, 42]).chain((2..nt).flat_map(|t| (0..8).map(move |e| ((e * 3 + t) % 9 * 7) as u8))).collect();
    let wt: Vec<f32> = (0..nt * 8).map(|_| r.f() / 4.0).collect();
    let x = r.vec(nt * n, 1.0);
    let (xp, q, s, m) = (b.up(&x)?, b.buf(nt * n)?, b.buf(nt * n / 8)?, b.buf(nt * n / 8)?);
    launch!(g, &k.quantize, [(nt * n / 256) as u32, 1, 1], xp, q, s, m, (nt * n / 32) as i32)?;
    let (wh, idp, wp) = (b.up(&ptrs)?, b.up(&ids)?, b.up(&wt)?);
    let hn = nt * 8 * ff;
    let ((hq, hs, hm), y) = (b.act(hn)?, b.buf(nt * n * 4)?);
    let f = &k.fmt[&ty];
    let ((gb, gl), (db, dt)) = (kernels::gate_up_grid(ff), kernels::down_grid(n));
    launch!(g, &f.gate_up, [gb, nt as u32 * 8, 1], wh, idp, q, s, m, hq, hs, hm, ff as i32, n as i32, gl, 8i32)?;
    launch!(g, &k.fmt[&dty].down, [db, nt as u32, 1], wh, idp, wp, hq, hs, hm, y, ff as i32, n as i32, dt, start)?;
    let got = g.read_vec(y, nt * n)?;
    if cpu::supported(ty) && cpu::supported(dty) {
        // an expert may move at any time, so the CPU has to give the same result, not just a good one
        let ram: Vec<memory::Ram> = blobs.iter().map(|b| {
            let r = memory::Ram::new(b.len())?;
            unsafe { std::ptr::copy_nonoverlapping(b.as_ptr(), r.at(0), b.len()) };
            Ok(r)
        }).collect::<Result<_>>()?;
        let mut jobs: Vec<cpu::Job> = (0..nt * 8)
            .filter(|&i| ptrs[ids[i] as usize] != 0)
            .map(|i| cpu::Job { ty, down: dty, blob: ram[ids[i] as usize / 7].at(0), token: i / 8, weight: wt[i] })
            .collect();
        let mut out = vec![0f32; nt * n];
        let pool = cpu::Pool::new();
        cpu::experts(&pool, &mut cpu::Scratch::default(), &mut jobs, &x, &mut out, cpu::Shape { n, ff, curve: gguf::Curve::Silu });
        b.report(&format!("experts {tag} CPU against GPU"), &out, &got, 0.999999);
        if pool.isa != host::Isa::Baseline {
            // what a CPU without AVX2 would run, without workers as on a single core: the same bits
            let mut plain = vec![0f32; nt * n];
            cpu::experts(&cpu::Pool::with(host::Isa::Baseline, &[], false, Default::default()), &mut cpu::Scratch::default(), &mut jobs, &x, &mut plain, cpu::Shape { n, ff, curve: gguf::Curve::Silu });
            let differ = out.iter().zip(&plain).filter(|(a, b)| a.to_bits() != b.to_bits()).count();
            b.bad += (differ > 0) as usize;
            say!("{:<4} experts {tag} CPU, SSE2 against AVX2: {differ} of {} values differ", if differ == 0 { "ok" } else { "FAIL" }, out.len());
        }
    }
    let mut want = vec![0f32; nt * n];
    for i in 0..nt * 8 {
        if ptrs[ids[i] as usize] == 0 {
            continue;
        }
        let e = &w[ids[i] as usize / 7];
        let xt = &x[i / 8 * n..(i / 8 + 1) * n];
        let (mut gu, mut d) = (vec![], vec![]);
        dense(e, xt, 2 * ff, n, &mut gu);
        let hh: Vec<f32> = (0..ff).map(|j| silu(gu[j]) * gu[ff + j]).collect();
        dense(&e[2 * ff * n..], &hh, n, ff, &mut d);
        for j in 0..n {
            want[i / 8 * n + j] += d[j] * wt[i];
        }
    }
    b.report(&format!("experts {tag}"), &got, &want, 0.9995);

    // the same lookups, each kernel size with groups that mix tokens
    let lookups: Vec<usize> = (0..nt * 8).filter(|&i| ptrs[ids[i] as usize] != 0).collect();
    for (z, size) in kernels::GROUPS.into_iter().enumerate() {
        let mut one = vec![];
        for e in 0..=255u8 {
            let mine: Vec<u16> = lookups.iter().filter(|&&i| ids[i] == e).map(|&i| i as u16).collect();
            for c in mine.chunks(size) {
                // a group that is not full repeats its first lookup
                one.push(kernels::Group { expert: ptrs[e as usize], lookup: std::array::from_fn(|i| *c.get(i).unwrap_or(&c[0])) });
            }
        }
        let here: Vec<u8> = (0..nt * 8).map(|i| (ptrs[ids[i] as usize] != 0) as u8).collect();
        let (gp, hp, parts, y) = (b.buf(one.len() * 24)?, b.buf(nt * 8)?, b.buf(nt * 8 * n * 4)?, b.buf(nt * n * 4)?);
        g.write(gp, &one)?;
        g.write(hp, &here)?;
        let ((gb, gr), (db, dr)) = kernels::group_grid(ff, n);
        launch!(g, &f.gate_up_n[z], [gb, one.len() as u32, 1], gp, q, s, m, hq, hs, hm, ff as i32, n as i32, gr, 3i32)?;
        launch!(g, &k.fmt[&dty].down_n[z], [db, one.len() as u32, 1], gp, hq, hs, hm, parts, ff as i32, n as i32, start, dr)?;
        launch!(g, &k.group_sum, [n as u32 / 256, nt as u32, 1], parts, wp, hp, y, n as i32)?;
        b.report(&format!("experts {tag} for {size} tokens"), &g.read_vec(y, nt * n)?, &want, 0.9995);
    }

    // the shared expert: one per token, always the first entry of its own table
    let zeros = b.buf(nt)?;
    launch!(g, &f.gate_up, [gb, nt as u32, 1], wh, zeros, q, s, m, hq, hs, hm, ff as i32, n as i32, gl, 1i32)?;
    let got = b.int8((hq, hs, hm), nt * ff)?;
    let mut want = vec![];
    for xt in x.chunks(n) {
        let mut gu = vec![];
        dense(&w[0], xt, 2 * ff, n, &mut gu);
        want.extend((0..ff).map(|j| silu(gu[j]) * gu[ff + j]));
    }
    b.report(&format!("shared expert {tag}"), &got, &want, 0.9995);
    Ok(())
}

fn norms(b: &mut Bench, k: &Kernels, r: &mut Rng) -> Result<()> {
    let g = b.g;
    let (n, nt) = (2048usize, 3usize);
    let x = r.vec(nt * n, 1.0);
    let (xp, o) = (b.up(&x)?, b.buf(nt * n * 4)?);
    launch!(g, &k.silu_mul, [(nt * n / 256) as u32, 1, 1], xp, xp, o, (nt * n) as i32)?;
    let want: Vec<f32> = x.iter().map(|&v| silu(v) * v).collect();
    let got = g.read_vec(o, nt * n)?;
    b.report("silu_mul", &got, &want, 0.999999);

    let rows = 257;
    let rw = r.vec(rows * n, 0.05);
    let (rp, l) = (b.up(&rw)?, b.buf(nt * rows * 4)?);
    launch!(g, &k.mm_f32, [rows.div_ceil(4) as u32, nt as u32, 1], rp, xp, l, rows as i32, n as i32)?;
    let mut want = vec![];
    for t in x.chunks(n) {
        dense(&rw, t, rows, n, &mut want);
    }
    let logits = g.read_vec(l, nt * rows)?;
    b.report("mm_f32 (router)", &logits, &want, 0.999999);
    // 7 tokens: a full and a partial group
    let (x7, l7) = (b.up(&[&x[..], &x[..], &x[..n]].concat())?, b.buf(7 * rows * 4)?);
    launch!(g, &k.mm_f32_4, [rows.div_ceil(8) as u32, 2, 1], rp, x7, l7, rows as i32, n as i32, 7i32)?;
    b.report("mm_f32 for 4 tokens", &g.read_vec(l7, 7 * rows)?, &[&want[..], &want[..], &want[..rows]].concat(), 0.999999);

    let host = Pinned::new(4096)?;
    let (ids, wt) = (b.buf(nt * 8)?, b.buf(nt * 32)?);
    launch!(g, &k.topk, [nt as u32, 1, 1], l, ids, wt, host.dev, host.dev + 1024, rows as i32)?;
    g.sync()?;
    let mut idv = vec![0u8; nt * 8];
    g.read(&mut idv, ids)?;
    let wv = g.read_vec(wt, nt * 8)?;
    let mut want_w = vec![];
    let mut same = true;
    for (t, l) in logits.chunks(rows).enumerate() {
        let mut o: Vec<usize> = (0..256).collect();
        o.sort_by(|&a, &b| l[b].total_cmp(&l[a]));
        same &= o[..8].iter().zip(&idv[t * 8..]).all(|(a, b)| *a == *b as usize);
        let p: Vec<f64> = l[..256].iter().map(|&v| (v as f64 - l[o[0]] as f64).exp()).collect();
        let s: f64 = p.iter().sum();
        let top: f64 = o[..8].iter().map(|&i| p[i] / s).sum();
        want_w.extend(o[..8].iter().map(|&i| (p[i] / s / top) as f32));
    }
    let (hi, hw) = unsafe { (host.slice::<u8>(0, nt * 8), host.slice::<f32>(1024, nt * 8)) };
    same &= hi == idv && hw == wv;
    say!("{:<4} topk ids", if same { "ok" } else { "FAIL" });
    b.bad += !same as usize;
    b.report("topk weights", &wv, &want_w, 0.999999);

    // every combination of terms the engine uses, for both row lengths
    for (n, f) in [(2048usize, &k.prep8), (4096, &k.prep16)] {
        let (y, gate, moe, extra, w) = (r.vec(nt * n, 2.0), r.vec(nt * rows, 1.0), r.vec(nt * n, 1.0), r.vec(nt * n, 0.5), r.vec(n, 1.0));
        let (yp, gp, mp, wp) = (b.up(&y)?, b.up(&gate)?, b.up(&moe)?, b.up(&w)?);
        let host = Pinned::new(2 * nt * n * 4)?;
        let copy = nt * n * 4;
        unsafe { host.slice_mut::<f32>(0, nt * n) }.copy_from_slice(&extra);
        for terms in 0..4 {
            let x = r.vec(nt * n, 3.0);
            let (xp, o, a) = (b.up(&x)?, b.buf(nt * n * 4)?, b.act(nt * n)?);
            let on = |least: usize, p: Ptr| if terms >= least { p } else { 0 };
            launch!(
                g, f, [nt as u32, 1, 1], xp, on(1, yp), on(2, gp), rows as i32, on(2, mp), on(3, host.dev), wp, o, on(2, host.dev + copy as u64), a.0, a.1,
                a.2, 1e-6f32
            )?;
            let sum: Vec<f32> = (0..nt * n)
                .map(|i| {
                    let gated = if terms >= 2 { y[i] * sigmoid(gate[i / n * rows + 256]) + moe[i] } else { y[i] };
                    x[i] + if terms >= 1 { gated } else { 0.0 } + if terms >= 3 { extra[i] } else { 0.0 }
                })
                .collect();
            let mut want = vec![];
            for t in sum.chunks(n) {
                let k = 1.0 / (t.iter().map(|v| (v * v) as f64).sum::<f64>() / n as f64 + 1e-6).sqrt();
                want.extend(t.iter().zip(&w).map(|(v, w)| (*v as f64 * k) as f32 * w));
            }
            let name = format!("prep {n}, {} terms", [0, 1, 2, 3][terms]);
            let (got_x, got_o, got_q) = (g.read_vec(xp, nt * n)?, g.read_vec(o, nt * n)?, b.int8(a, nt * n)?);
            b.report(&format!("{name}: sum"), &got_x, &sum, 0.999999);
            b.report(&format!("{name}: norm"), &got_o, &want, 0.999999);
            b.report(&format!("{name}: int8"), &got_q, &want, 0.9999);
            if terms >= 2 && unsafe { host.slice::<f32>(copy, nt * n) } != got_o {
                say!("FAIL {name}: the host copy differs");
                b.bad += 1;
            }
        }
    }
    Ok(())
}

/// The two kernels that only the prediction layer uses.
fn prediction(b: &mut Bench, k: &Kernels, r: &mut Rng) -> Result<()> {
    let (g, nt) = (b.g, 3usize);
    for (n, f) in [(2048usize, &k.mtp_in8), (4096, &k.mtp_in16)] {
        let (e, h, ew, hw) = (r.vec(nt * n, 2.0), r.vec(nt * n, 0.3), r.vec(n, 1.0), r.vec(n, 1.0));
        let (ep, hp, ewp, hwp, o) = (b.up(&e)?, b.up(&h)?, b.up(&ew)?, b.up(&hw)?, b.act(nt * 2 * n)?);
        // the first token's state is the last row, the others follow from row 0
        launch!(g, f, [2, nt as u32, 1], ep, hp + ((nt - 1) * n * 4) as u64, hp, ewp, hwp, o.0, o.1, o.2, 1e-6f32)?;
        let mut want = vec![];
        for t in 0..nt {
            for (v, w) in [(&e[t * n..][..n], &ew), (&h[(t + nt - 1) % nt * n..][..n], &hw)] {
                let k = 1.0 / (v.iter().map(|a| a * a).sum::<f32>() / n as f32 + 1e-6).sqrt();
                want.extend(v.iter().zip(w).map(|(a, w)| a * k * w));
            }
        }
        let got = b.int8(o, nt * 2 * n)?;
        b.report(&format!("prediction layer input {n}"), &got, &want, 0.9999);
    }
    let l = r.vec(1024, 3.0);
    let (lp, out) = (b.up(&l)?, b.buf(4 * 16)?);
    launch!(g, &k.best, [4, 1, 1], lp, out)?;
    let mut got = vec![0u32; 16];
    g.read(&mut got, out)?;
    let (mut a, mut w) = (vec![], vec![]);
    for (i, l) in l.chunks(256).enumerate() {
        let id = engine::argmax(l);
        w.extend([l[id], l.iter().map(|v| (v - l[id]).exp()).sum::<f32>(), (i * 256 + id) as f32]);
        a.extend([f32::from_bits(got[4 * i]), f32::from_bits(got[4 * i + 1]), got[4 * i + 2] as f32]);
    }
    b.report("best of the draft's logits", &a, &w, 0.999999);
    Ok(())
}

fn gdn(b: &mut Bench, k: &Kernels, r: &mut Rng, q4: bool) -> Result<()> {
    let g = b.g;
    let (f, name) = if q4 { (&k.gdn_step4, "gated delta net of Qwen4") } else { (&k.gdn_step, "gated delta net") };
    let (ch, hv, d) = (8192usize, 32usize, 128usize);
    let w = r.vec(ch * 4, 0.5);
    let (dt, a) = (r.vec(hv, 1.0), (0..hv).map(|_| -r.f()).collect::<Vec<_>>());
    let nw = r.vec(d, 1.0);
    let mut conv = r.vec(3 * ch, 1.0);
    let mut st = r.vec(hv * d * d, 0.1); // [head][j][i]
    let mut stg = vec![0f32; st.len()]; // the GPU keeps [head][i][j]
    for h in 0..hv {
        for i in 0..d {
            for j in 0..d {
                stg[(h * d + i) * d + j] = st[(h * d + j) * d + i];
            }
        }
    }
    let (wp, dp, ap, np, sp) = (b.up(&w)?, b.up(&dt)?, b.up(&a)?, b.up(&nw)?, b.up(&stg)?);
    let (mut cp, mut next) = ({
        let mut w = vec![0f32; MOST * KEPT];
        for c in conv.chunks(ch) {
            w.extend(c);
            w.extend([0f32; KEPT - 8192]);
        }
        b.up(&w)?
    }, b.buf(KEPT_ROWS * KEPT * 4)?);
    let before = b.buf(st.len() * 4)?;
    let past = (MOST * KEPT * 4) as u64;
    let mut prev = vec![];
    // batches of 5, 1 and 2 tokens: every case of the convolution window
    for nt in [5usize, 1, 2] {
        let (x, al, be, z) = (r.vec(nt * ch, 1.0), r.vec(nt * hv, 1.0), r.vec(nt * hv, 1.0), r.vec(nt * hv * d, 1.0));
        let mut rows = vec![];
        for t in 0..nt {
            rows.extend_from_slice(&x[t * ch..(t + 1) * ch]);
            rows.extend_from_slice(&z[t * hv * d..(t + 1) * hv * d]);
            let (one, two) = if q4 { (&be, &al) } else { (&al, &be) };
            rows.extend_from_slice(&one[t * hv..(t + 1) * hv]);
            rows.extend_from_slice(&two[t * hv..(t + 1) * hv]);
        }
        let (xp, o) = (b.up(&rows)?, b.act(nt * hv * d)?);
        launch!(g, f, [hv as u32, 1, 1], xp, cp + past, next, wp, dp, ap, np, sp, sp, before, o.0, o.1, o.2, nt as i32, 0i32, 1e-6f32)?;
        std::mem::swap(&mut cp, &mut next);
        conv.extend(&x);
        let mut cv = vec![0f32; nt * ch];
        for t in 0..nt {
            for i in 0..ch {
                cv[t * ch + i] = silu((0..4).map(|j| w[i * 4 + j] * conv[(t + j) * ch + i]).sum());
            }
            for h in cv[t * ch..t * ch + 4096].chunks_mut(d) {
                let k = 1.0 / (h.iter().map(|v| v * v).sum::<f32>() + 1e-6).sqrt();
                h.iter_mut().for_each(|v| *v *= k);
            }
        }
        conv.drain(..nt * ch);
        let mut want = vec![];
        for t in 0..nt {
            if t == 0 {
                prev = st.clone();
            }
            let x = &cv[t * ch..(t + 1) * ch];
            for h in 0..hv {
                let (q, ky, v) = (&x[h % 16 * d..][..d], &x[2048 + h % 16 * d..][..d], &x[4096 + h * d..][..d]);
                let dec = ((al[t * hv + h] + dt[h]).exp().ln_1p() * a[h]).exp();
                let bt = sigmoid(be[t * hv + h]);
                let mut o = vec![0f32; d];
                for j in 0..d {
                    let m = &mut st[(h * d + j) * d..][..d];
                    m.iter_mut().for_each(|v| *v *= dec);
                    let s: f32 = m.iter().zip(ky).map(|(a, b)| a * b).sum();
                    let dl = (v[j] - s) * bt;
                    m.iter_mut().zip(ky).for_each(|(a, b)| *a += dl * b);
                    o[j] = m.iter().zip(q).map(|(a, b)| a * b).sum::<f32>() / (d as f32).sqrt();
                }
                let k = 1.0 / (o.iter().map(|v| v * v).sum::<f32>() / d as f32 + 1e-6).sqrt();
                want.extend((0..d).map(|j| o[j] * k * nw[j] * if q4 { sigmoid(z[(t * hv + h) * d + j]) } else { silu(z[(t * hv + h) * d + j]) }));
            }
        }
        let got = b.int8(o, nt * hv * d)?;
        b.report(&format!("{name}, {nt} tokens"), &got, &want, 0.9999);
    }
    for (what, at, st) in [("state", sp, &st), ("state before the batch", before, &prev)] {
        let got = g.read_vec(at, st.len())?;
        let want: Vec<f32> = (0..st.len()).map(|p| st[(p / d / d * d + p % d) * d + p / d % d]).collect();
        b.report(&format!("{name}, {what}"), &got, &want, 0.99999);
    }
    let got: Vec<f32> = g.read_vec(cp + past, 3 * KEPT)?.chunks(KEPT).flat_map(|r| r[..ch].to_vec()).collect();
    b.report(&format!("{name}, window"), &got, &conv, 0.999999);

    // wrong guesses taken back must leave the very same bits as if they had never been there
    let (row, all) = (ch + hv * d + 2 * hv, KEPT_ROWS * KEPT);
    let step = |b: &mut Bench, x: &[f32], st: u64, to: u64, from: u64, now: u64, before: u64, t: usize, again: usize| -> Result<Vec<i8>> {
        let (xp, o) = (b.up(x)?, b.act(t.max(1) * hv * d)?);
        launch!(g, f, [hv as u32, 1, 1], xp, st, to, wp, dp, ap, np, from, now, before, o.0, o.1, o.2, t as i32, again as i32, 1e-6f32)?;
        let mut q = vec![0i8; t * hv * d];
        if t > 0 {
            g.read(&mut q, o.0)?;
        }
        Ok(q)
    };
    for (n, right, then) in [(2usize, 1usize, 2usize), (4, 1, 1), (4, 3, 4), (8, 5, 8), (8, 7, 1), (3, 2, 0)] {
        let (x, y) = (r.vec(n * row, 1.0), r.vec(then.max(1) * row, 1.0));
        let s: Vec<u64> = (0..5).map(|_| b.buf(st.len() * 4)).collect::<Result<_>>()?;
        let w: Vec<u64> = (0..4).map(|_| b.buf(all * 4)).collect::<Result<_>>()?;
        // guesses: the state before them stays in `sp`
        step(b, &x, cp + past, w[0], sp, s[0], 0, n, 0)?;
        let a = step(b, &y, w[0] + ((MOST - n) * KEPT * 4) as u64, w[1], sp, s[1], s[2], then, right)?;
        // only the right ones
        step(b, &x[..right * row], cp + past, w[2], sp, s[3], 0, right, 0)?;
        let c = step(b, &y, w[2] + past, w[3], s[3], s[4], 0, then, 0)?;
        let bits = |p: u64, n: usize| -> Result<Vec<u32>> {
            let mut v = vec![0u32; n];
            g.read(&mut v, p)?;
            Ok(v)
        };
        let same = a == c && bits(s[1], st.len())? == bits(s[4], st.len())? && (then == 0 || bits(s[2], st.len())? == bits(s[3], st.len())?) && bits(w[1] + past, 3 * KEPT)? == bits(w[3] + past, 3 * KEPT)?;
        say!("{} {name}: {right} of {n} tokens repeated, {then} after them, {}", if same { "ok  " } else { "FAIL" }, if same { "same bits" } else { "other bits" });
        b.bad += !same as usize;
    }
    Ok(())
}

fn attention(b: &mut Bench, k: &Kernels, r: &mut Rng, kvh: usize) -> Result<()> {
    let g = b.g;
    let (heads, d, ctx) = (16usize, 256usize, 3072usize);
    let per = heads / kvh;
    let turns: Vec<f32> = (0..32).map(|i| (1e7f64.powf(-2.0 * i as f64 / 64.0) / std::f64::consts::TAU) as f32).collect();
    let (qw, kw) = (r.vec(d, 1.0), r.vec(d, 1.0));
    let (tp, qwp, kwp) = (b.up(&turns)?, b.up(&qw)?, b.up(&kw)?);
    let (kc, ks, vc, vs) = (b.buf(kvh * ctx * d)?, b.buf(kvh * ctx * 16)?, b.buf(kvh * ctx * d)?, b.buf(kvh * ctx * 16)?);
    let norm = |v: &[f32], w: &[f32]| -> Vec<f32> {
        let k = 1.0 / (v.iter().map(|a| a * a).sum::<f32>() / d as f32 + 1e-6).sqrt();
        v.iter().zip(w).map(|(a, w)| a * k * w).collect()
    };
    let rope = |v: &mut [f32], p: usize| {
        for i in 0..32 {
            let (s, c) = (p as f64 * 1e7f64.powf(-2.0 * i as f64 / 64.0)).sin_cos();
            let (a, b) = (v[i] as f64, v[i + 32] as f64);
            v[i] = (a * c - b * s) as f32;
            v[i + 32] = (a * s + b * c) as f32;
        }
    };
    let (mut ka, mut va): (Vec<Vec<f32>>, Vec<Vec<f32>>) = (vec![], vec![]);
    let mut pos = 0;
    // the first two positions are switched off
    const FIRST: usize = 2;
    // a long batch, then one token whose past needs three segments
    // and at the end only some blocks of the past are looked at
    for (nt, seg, some) in [(39usize, 1024usize, false), (2600, 1024, false), (1, 1024, false), (2, 512, false), (3, 1024, false), (4, 256, false), (3, 1024, true)] {
        if some && per != 8 {
            continue;
        }
        let (kx, vx) = (r.vec(nt * kvh * d, 1.0), r.vec(nt * kvh * d, 1.0));
        // a row holds the queries with their gates, the keys and the values
        let row = heads * 512 + 2 * kvh * d;
        let x = r.vec(nt.min(40) * heads * 512, 1.0);
        let mut rows = vec![0f32; nt * row];
        for (t, o) in rows.chunks_mut(row).enumerate() {
            if t < 40 {
                o[..heads * 512].copy_from_slice(&x[t * heads * 512..(t + 1) * heads * 512]);
            }
            o[heads * 512..][..kvh * d].copy_from_slice(&kx[t * kvh * d..(t + 1) * kvh * d]);
            o[heads * 512 + kvh * d..].copy_from_slice(&vx[t * kvh * d..(t + 1) * kvh * d]);
        }
        let xp = b.up(&rows)?;
        let kp = xp + (heads * 512 * 4) as u64;
        let vp = kp + (kvh * d * 4) as u64;
        launch!(g, &k.attn_kv, [kvh as u32, nt as u32, 1], kp, vp, kwp, tp, kc, ks, vc, vs, kvh as i32, pos as i32, ctx as i32, row as i32, 1e-6f32)?;
        for i in 0..nt * kvh {
            let mut v = norm(&kx[i * d..(i + 1) * d], &kw);
            rope(&mut v, pos + i / kvh);
            ka.push(v);
            va.push(vx[i * d..(i + 1) * d].to_vec());
        }
        let nq = nt.min(40);
        if nt == 2600 {
            pos += nt;
            continue;
        }
        let segs = (pos + nq).div_ceil(seg);
        let (q, qs, part, o) = (b.buf(nq * heads * d)?, b.buf(nq * heads * 16)?, b.buf(nq * heads * segs * 258 * 4)?, b.act(nq * heads * d)?);
        launch!(g, &k.attn_q, [heads as u32, nq as u32, 1], xp, qwp, tp, q, qs, heads as i32, pos as i32, row as i32, 1e-6f32)?;
        let mut picks: Vec<Vec<u32>> = vec![];
        for t in 0..nq * some as usize {
            let mut v: Vec<u32> = (0..(pos + t + 1) as u32 / 4).collect();
            while v.len() > kernels::PICKS {
                v.remove(r.u() as usize % v.len());
            }
            picks.push(v);
        }
        let pp = if some { b.up(&picks.concat())? } else { 0 };
        let (tile, wide) = k.tile(per, nq, some);
        launch!(g, tile, [segs as u32, kvh as u32, nq.div_ceil(wide) as u32], q, qs, kc, ks, vc, vs, part, nq as i32, pos as i32, ctx as i32, seg as i32, FIRST as i32, pp)?;
        launch!(g, &k.attn_merge, [heads as u32, nq as u32, 1], part, xp, o.0, o.1, o.2, heads as i32, segs as i32, row as i32)?;
        let mut want = vec![];
        for t in 0..nq {
            for h in 0..heads {
                let xx = &x[(t * heads + h) * 512..][..512];
                let mut q = norm(&xx[..d], &qw);
                rope(&mut q, pos + t);
                let sc: Vec<f64> = (0..=pos + t).map(|n| if n < FIRST || (some && n / 4 < (pos + t + 1) / 4 && !picks[t].contains(&(n as u32 / 4))) { f64::MIN / 2.0 } else { ka[n * kvh + h / per].iter().zip(&q).map(|(a, b)| a * b).sum::<f32>() as f64 / 16.0 }).collect();
                let mx = sc.iter().cloned().fold(f64::MIN, f64::max);
                let sum: f64 = sc.iter().map(|s| (s - mx).exp()).sum();
                let mut o = vec![0f64; d];
                for (n, s) in sc.iter().enumerate() {
                    let p = (s - mx).exp() / sum;
                    for j in 0..d {
                        o[j] += p * va[n * kvh + h / per][j] as f64;
                    }
                }
                want.extend((0..d).map(|j| o[j] as f32 * sigmoid(xx[d + j])));
            }
        }
        let got = b.int8(o, nq * heads * d)?;
        // tokens before FIRST have nothing to look at; the engine never asks for them
        let skip = FIRST.saturating_sub(pos) * heads * d;
        b.report(&format!("attention, {per} heads share, {nt} new after {pos}{}", if some { ", sparse" } else { "" }), &got[skip..], &want[skip..], 0.9995);
        pos += nt;
    }
    Ok(())
}

fn unit(v: &[f32], w: &[f32]) -> Vec<f32> {
    let k = 1.0 / (v.iter().map(|a| (a * a) as f64).sum::<f64>() / v.len() as f64 + 1e-6).sqrt();
    v.iter().zip(w).map(|(a, w)| (*a as f64 * k) as f32 * w).collect()
}

/// The search for the blocks that the sparse attention of Qwen4 looks at.
fn blocks(b: &mut Bench, k: &Kernels, r: &mut Rng) -> Result<()> {
    let g = b.g;
    let (d, heads, most) = (128usize, 4usize, 1024usize);
    let turns: Vec<f32> = (0..32).map(|i| (1e7f64.powf(-2.0 * i as f64 / 64.0) / std::f64::consts::TAU) as f32).collect();
    let rope = |v: &mut [f32], p: usize| {
        for i in 0..32 {
            let (s, c) = (p as f64 * 1e7f64.powf(-2.0 * i as f64 / 64.0)).sin_cos();
            let (a, b) = (v[i] as f64, v[i + 32] as f64);
            (v[i], v[i + 32]) = ((a * c - b * s) as f32, (a * s + b * c) as f32);
        }
    };
    let (kw, qw) = (r.vec(d, 1.0), r.vec(d, 1.0));
    let (tp, kwp, qwp) = (b.up(&turns)?, b.up(&kw)?, b.up(&qw)?);
    let (ring, keys) = (b.buf(kernels::INDEX_RING * d * 4)?, b.buf(most * d * 2)?);
    let row = d + heads * d;
    let mut raw: Vec<f32> = vec![];
    // blocks that end in the same batch, in a later one, and after a single token
    // and after wrong guesses, of which only the first tokens stay
    for (nt, right) in [(510usize, 510usize), (3, 3), (1, 1), (1, 1), (512, 512), (512, 512), (512, 512), (512, 512), (8, 1), (8, 1), (8, 1), (8, 1), (8, 1), (7, 2), (8, 3), (6, 1), (8, 8), (6, 6)] {
        let pos = raw.len() / d;
        let x = r.vec(nt * row, 1.0);
        x.chunks(row).take(right).for_each(|x| raw.extend(&x[..d]));
        let xp = b.up(&x)?;
        let (from, to) = (pos / 4, (pos + nt) / 4);
        if to > from {
            launch!(g, &k.block_key, [(to - from) as u32, 1, 1], xp, ring, kwp, tp, keys, from as i32, pos as i32, row as i32, 1e-6f32)?;
        }
        let kept = nt.min(8);
        launch!(g, &k.keep_rows, [1, kept as u32, 1], xp, ring, (nt - kept) as i32, (pos + nt - kept) as i32, row as i32, d as i32, kernels::INDEX_RING as i32)?;
        if right != 6 {
            continue;
        }
        let mut half = vec![0u8; to * d * 2];
        g.read(&mut half, keys)?;
        let mut got = vec![0f32; to * d];
        dequantize(Ty::F16, &half, &mut got);
        let want: Vec<Vec<f32>> = (0..to)
            .map(|b| {
                let m: Vec<f32> = (0..d).map(|i| (0..4).map(|p| raw[(b * 4 + p) * d + i]).sum::<f32>() / 4.0).collect();
                let mut v = unit(&m, &kw);
                rope(&mut v, b * 4);
                v
            })
            .collect();
        b.report("block keys", &got, &want.concat(), 0.999999);
        let (score, picks) = (b.buf(nt * most * 4)?, b.buf(nt * kernels::PICKS * 4)?);
        launch!(g, &k.block_score, [2, nt as u32, 1], xp + (d * 4) as u64, qwp, tp, keys, score, pos as i32, row as i32, (most / 2) as i32, most as i32, 1e-6f32)?;
        let mut all = g.read_vec(score, nt * most)?;
        let mut same = true;
        for t in 0..nt {
            let n = (pos + t + 1) / 4;
            let mut w = vec![0f32; n];
            for h in 0..heads {
                let mut q = unit(&x[t * row + d + h * d..][..d], &qw);
                rope(&mut q, pos + t);
                w.iter_mut().zip(&want).for_each(|(s, k)| *s += k.iter().zip(&q).map(|(a, b)| a * b).sum::<f32>().max(0.0) / (d as f32).sqrt());
            }
            b.report(&format!("block scores, token {}", pos + t), &all[t * most..][..n], &w, 0.99999);
            // many equal scores: the choice has to be stable
            if t % 2 == 1 {
                all[t * most..][..n].iter_mut().for_each(|v| *v = (*v * 4.0).round() / 4.0);
            }
        }
        g.write(score, &all)?;
        launch!(g, &k.block_pick, [nt as u32, 1, 1], score, picks, pos as i32, most as i32)?;
        let mut got = vec![0u32; nt * kernels::PICKS];
        g.read(&mut got, picks)?;
        for t in 0..nt {
            let s = &all[t * most..][..(pos + t + 1) / 4];
            let mut o: Vec<u32> = (0..s.len() as u32).collect();
            o.sort_by(|&a, &b| s[b as usize].total_cmp(&s[a as usize]));
            o.truncate(kernels::PICKS);
            o.sort();
            same &= o == got[t * kernels::PICKS..][..kernels::PICKS];
        }
        say!("{:<4} the best {} of {} blocks", if same { "ok" } else { "FAIL" }, kernels::PICKS, (pos + nt) / 4);
        b.bad += !same as usize;
    }
    Ok(())
}

/// Hyper-connections: four residual streams that become one and get its result back.
fn streams(b: &mut Bench, k: &Kernels, r: &mut Rng) -> Result<()> {
    let (g, n, hc, nt, low) = (b.g, 2048usize, 4usize, 3usize, 288usize);
    let e = r.vec(nt * n, 1.0);
    let (ep, xp) = (b.up(&e)?, b.buf(nt * hc * n * 4)?);
    launch!(g, &k.hc_start, [8, nt as u32, 1], ep, xp)?;
    b.report("streams, start", &g.read_vec(xp, nt * hc * n)?, &e.chunks(n).flat_map(|t| t.repeat(hc)).collect::<Vec<_>>(), 0.9999999);

    let x = r.vec(nt * hc * n, 2.0);
    let (y, gate, moe, extra, inj, w) = (r.vec(nt * n, 2.0), r.vec(nt * 257, 1.0), r.vec(nt * n, 1.0), r.vec(nt * n, 0.5), r.vec(nt * low, 3.0), r.vec(hc * n, 1.0));
    let (yp, gp, mp, xtp, ip, wp) = (b.up(&y)?, b.up(&gate)?, b.up(&moe)?, b.up(&extra)?, b.up(&inj)?, b.up(&w)?);
    let mut last = vec![];
    for terms in 0..4usize {
        let (xp, o, a) = (b.up(&x)?, b.buf(nt * hc * n * 4)?, b.act(nt * hc * n)?);
        let on = |least: usize, p: Ptr| if terms >= least { p } else { 0 };
        launch!(g, &k.hc_norm, [hc as u32, nt as u32, 1], xp, on(1, yp), on(2, gp), 257i32, on(2, mp), on(3, xtp), ip + 1024, low as i32, wp, o, a.0, a.1, a.2, 1e-6f32)?;
        let mut sum = x.clone();
        for (i, v) in sum.iter_mut().enumerate() {
            let (t, s, c) = (i / (hc * n), i / n % hc, i % n);
            let j = t * n + c;
            let mut a = if terms >= 1 { y[j] } else { 0.0 };
            if terms >= 2 {
                a = a * sigmoid(gate[t * 257 + 256]) + moe[j];
            }
            if terms >= 3 {
                a += extra[j];
            }
            *v += a * 2.0 * sigmoid(inj[t * low + 256 + s] / 4.0);
        }
        let want: Vec<f32> = sum.chunks(n).enumerate().flat_map(|(i, v)| unit(v, &w[i % hc * n..][..n])).collect();
        b.report(&format!("streams, {terms} terms: sum"), &g.read_vec(xp, sum.len())?, &sum, 0.999999);
        let got = g.read_vec(o, want.len())?;
        b.report(&format!("streams, {terms} terms: norm"), &got, &want, 0.999999);
        let q = b.int8(a, want.len())?;
        b.report(&format!("streams, {terms} terms: int8"), &q, &want, 0.9999);
        last = got;
    }
    let (o, a) = (b.buf(nt * 256 * 4)?, b.act(nt * 256)?);
    launch!(g, &k.hc_narrow, [nt as u32, 1, 1], ip, low as i32, o, a.0, a.1, a.2)?;
    let want: Vec<f32> = inj.chunks(low).flat_map(|v| v[..256].iter().map(|v| silu(v / 4.0)).collect::<Vec<_>>()).collect();
    b.report("streams, narrow layer", &g.read_vec(o, nt * 256)?, &want, 0.999999);
    let q = b.int8(a, nt * 256)?;
    b.report("streams, narrow layer int8", &q, &want, 0.9999);

    let gates = r.vec(nt * hc * n, 1.5);
    let host = Pinned::new(nt * n * 4)?;
    let (lp, gp, o, a) = (b.up(&last)?, b.up(&gates)?, b.buf(nt * n * 4)?, b.act(nt * n)?);
    launch!(g, &k.hc_mix, [8, nt as u32, 1], lp, gp, o, host.dev, a.0, a.1, a.2)?;
    let want: Vec<f32> = (0..nt * n).map(|i| (0..hc).map(|s| i / n * hc * n + s * n + i % n).map(|j| last[j] * sigmoid(gates[j])).sum::<f32>() / 4.0).collect();
    let got = g.read_vec(o, nt * n)?;
    b.report("streams, mix", &got, &want, 0.999999);
    let q = b.int8(a, nt * n)?;
    b.report("streams, mix int8", &q, &want, 0.9999);
    if unsafe { host.slice::<f32>(0, nt * n) } != got {
        say!("FAIL streams, mix: the host copy differs");
        b.bad += 1;
    }

    // the same by the kernels that join the steps after the norm, against exact products
    for ty in kernels::STREAMS {
        let blocks = |r: &mut Rng, rows: usize, cols: usize| {
            let w = r.blocks(ty, rows * cols);
            let (mut f, mut p) = (vec![0f32; rows * cols], vec![0u8; w.len()]);
            dequantize(ty, &w, &mut f);
            kernels::pack(ty, cols, &w, &mut p);
            (f, p)
        };
        let ((df, dp), (uf, up)) = (blocks(r, low, hc * n), blocks(r, hc * n, 256));
        let (dp, up) = (b.up(&dp)?, b.up(&up)?);
        for nt in [1usize, 2, 3, 11] {
            let x = r.vec(nt * hc * n, 1.0);
            let (rows, m) = (nt.next_multiple_of(8), b.act(nt.next_multiple_of(8) * hc * n)?);
            let (xp, xq, lowp, inj, o) = (b.up(&x)?, m, b.buf(rows * hc * low * 4)?, b.buf(rows * hc * 4)?, b.buf(rows * n * 4)?);
            launch!(g, &k.quantize, [(nt * hc * n / 256) as u32, 1, 1], xp, xq.0, xq.1, xq.2, (nt * hc * n / 32) as i32)?;
            let mut full = x.clone();
            full.resize(rows * hc * n, 0.0);
            let (xp, host, a, (i, groups)) = (b.up(&full)?, Pinned::new(rows * n * 4)?, b.act(rows * n)?, kernels::Streams::pick(nt));
            let s = &k.streams[&ty];
            launch!(g, &s.down[i], [(low / 8) as u32, groups, 1], dp, xq.0, xq.1, xq.2, lowp)?;
            launch!(g, &s.up[i], [32, groups, 1], up, lowp, xp, inj, o, host.dev, a.0, a.1, a.2)?;
            let (mut wi, mut wo) = (vec![], vec![]);
            // the narrow values as the first kernel really gave them, so that each step is judged alone
            let got_low: Vec<f32> = g.read_vec(lowp, nt * hc * low)?.chunks(hc * low).flat_map(|t| (0..low).map(|r| (0..hc).map(|s| t[s * low + r]).sum::<f32>()).collect::<Vec<_>>()).collect();
            let mut want_low = vec![];
            for t in 0..nt {
                dense(&df, &x[t * hc * n..][..hc * n], low, hc * n, &mut want_low);
                let v: Vec<f32> = got_low[t * low..][..256].iter().map(|v| silu(v / 4.0)).collect();
                let mut gate = vec![];
                dense(&uf, &v, hc * n, 256, &mut gate);
                wi.extend_from_slice(&got_low[t * low + 256..][..hc]);
                wo.extend((0..n).map(|c| (0..hc).map(|s| x[(t * hc + s) * n + c] * sigmoid(gate[s * n + c])).sum::<f32>() / 4.0));
            }
            let name = format!("streams {}, {nt} tokens", ty.tag());
            b.report(&format!("{name}: down"), &got_low, &want_low, 0.9995);
            b.report(&format!("{name}: inject"), &g.read_vec(inj, nt * hc)?, &wi, 0.999999);
            let got = g.read_vec(o, nt * n)?;
            b.report(&format!("{name}: mix"), &got, &wo, 0.9995);
            let q = b.int8(a, nt * n)?;
            b.report(&format!("{name}: int8"), &q, &got, 0.9999);
            if unsafe { host.slice::<f32>(0, nt * n) } != got {
                say!("FAIL {name}: the host copy differs");
                b.bad += 1;
            }
        }
    }

    // the prediction layer's input
    let (ew, hw) = (r.vec(n, 1.0), r.vec(hc * n, 1.0));
    let (hp, ewp, hwp, o) = (b.up(&x)?, b.up(&ew)?, b.up(&hw)?, b.act(nt * hc * 2 * n)?);
    launch!(g, &k.hc_mtp_in, [2, nt as u32, 1], ep, hp + ((nt - 1) * hc * n * 4) as u64, hp, ewp, hwp, o.0, o.1, o.2, 1e-6f32)?;
    let mut want = vec![];
    for t in 0..nt {
        let (a, h) = (unit(&e[t * n..][..n], &ew), unit(&x[(t + nt - 1) % nt * hc * n..][..hc * n], &hw));
        h.chunks(n).for_each(|h| want.extend(a.iter().chain(h)));
    }
    let q = b.int8(o, want.len())?;
    b.report("streams, prediction layer input", &q, &want, 0.9999);
    Ok(())
}

/// The n-gram memory of Qwen4.
fn ngram(b: &mut Bench, k: &Kernels, r: &mut Rng) -> Result<()> {
    let (g, n, hc) = (b.g, 2048usize, 4usize);
    let ch = hc * n;
    let (wk, wq, wc, cw) = (r.vec(ch, 1.0), r.vec(ch, 1.0), r.vec(ch, 1.0), r.vec(4 * ch, 0.5));
    let (wkp, wqp, wcp, cwp, ring) = (b.up(&wk)?, b.up(&wq)?, b.up(&wc)?, b.up(&cw)?, b.buf(16 * ch * 4)?);
    let mut past = vec![0f32; 9 * ch];
    let mut pos = 0;
    for nt in [2usize, 1, 20, 1, 5] {
        let (x, key, value, y, inj) = (r.vec(nt * ch, 2.0), r.vec(nt * ch, 1.0), r.vec(nt * n, 1.0), r.vec(nt * n, 1.0), r.vec(nt * 288, 2.0));
        let (xp, kp, vp, yp, ip, kept) = (b.up(&x)?, b.up(&key)?, b.up(&value)?, b.up(&y)?, b.up(&inj)?, b.buf(nt * ch * 4)?);
        launch!(g, &k.ngram_gate, [hc as u32, nt as u32, 1], xp, yp, 0u64, 257i32, 0u64, 0u64, ip + 1024, 288i32, kp, vp, wkp, wqp, wcp, kept, 1e-6f32)?;
        launch!(g, &k.ngram_conv, [32, nt as u32, 1], kept, ring, cwp, xp, pos as i32)?;
        let last = nt.min(16);
        launch!(g, &k.keep_rows, [32, last as u32, 1], kept, ring, (nt - last) as i32, (pos + nt - last) as i32, ch as i32, ch as i32, 16i32)?;
        let mut want = x.clone();
        for (i, h) in want.chunks_mut(n).enumerate() {
            let (t, s) = (i / hc, i % hc);
            let f = 2.0 * sigmoid(inj[t * 288 + 256 + s] / 4.0);
            h.iter_mut().zip(&y[t * n..]).for_each(|(h, y)| *h += y * f);
            let (a, q) = (unit(&key[i * n..][..n], &wk[s * n..][..n]), unit(h, &wq[s * n..][..n]));
            let d = a.iter().zip(&q).map(|(a, b)| (a * b) as f64).sum::<f64>() as f32 / (n as f32).sqrt();
            let gate = sigmoid(d.signum() * d.abs().max(1e-6).sqrt());
            let v: Vec<f32> = value[t * n..][..n].iter().map(|v| v * gate).collect();
            h.iter_mut().zip(&v).for_each(|(h, v)| *h += v);
            past.extend(unit(&v, &wc[s * n..][..n]));
        }
        for (i, h) in want.iter_mut().enumerate() {
            *h += silu((0..4).map(|j| cw[i % ch * 4 + j] * past[i + 3 * j * ch]).sum());
        }
        past.drain(..nt * ch);
        b.report(&format!("n-gram memory, {nt} tokens after {pos}"), &g.read_vec(xp, nt * ch)?, &want, 0.99999);
        pos += nt;
    }
    Ok(())
}

fn bf16(b: &mut Bench, k: &Kernels, r: &mut Rng) -> Result<()> {
    let g = b.g;
    for (cols, rows) in [(2048usize, 64usize), (8192, 256), (256, 8192)] {
        let w: Vec<u16> = r.vec(rows * cols, 0.1).iter().map(|v| (v.to_bits() >> 16) as u16).collect();
        let wf: Vec<f32> = w.iter().map(|&v| f32::from_bits((v as u32) << 16)).collect();
        let (wp, stride) = (b.up(&w)?, rows + 32);
        for nt in [1usize, 2, 7] {
            let x = r.vec(nt * cols, 1.0);
            let (xp, y) = (b.up(&x)?, b.buf(nt * stride * 4)?);
            if nt > 2 {
                launch!(g, &k.mm4_bf16, [rows as u32 / 8, nt.div_ceil(4) as u32, 1], wp, xp, y, rows as i32, cols as i32, stride as i32, nt as i32)?;
            } else {
                launch!(g, &k.mm1_bf16, [rows as u32 / 8, nt as u32, 1], wp, xp, y, rows as i32, cols as i32, stride as i32)?;
            }
            let got: Vec<f32> = g.read_vec(y, nt * stride)?.chunks(stride).flat_map(|r| r[..rows].to_vec()).collect();
            let mut want = vec![];
            x.chunks(cols).for_each(|x| dense(&wf, x, rows, cols, &mut want));
            b.report(&format!("bf16 {cols}x{rows}, {nt} tokens"), &got, &want, 0.999999);
        }
    }
    Ok(())
}
