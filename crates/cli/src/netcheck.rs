//! `kernel-check net`: the kernels of `engine::net` against a plain FP32/FP64 reference on the CPU.
use crate::check::{Bench, Rng, compare, dense, resources, sigmoid, silu};
use cuda::{Gpu, Pinned, Ptr, launch};
use gguf::Ty;
use gguf::quant::{MORE, QUANTS, dequantize};
use kernels::net::{Curve, Net};

type Result<T> = std::result::Result<T, String>;

/// `only`: the tag of a format, `halves`, `rows` or `attention`.
pub fn run(g: &Gpu, only: Option<&str>) -> Result<bool> {
    let k = Net::load()?;
    let spill = resources(&k.all());
    let mut b = Bench { g, bad: spill, keep: vec![] };
    let mut r = Rng::new(11);
    let wanted = |s: &str| only.is_none_or(|o| o == s || o == "products" && QUANTS.iter().chain(&MORE).any(|t| t.tag() == s));
    if wanted("halves") {
        halves(&mut b, &k, &mut r)?;
        b.keep.clear();
    }
    if wanted("rows") {
        rows(&mut b, &k, &mut r)?;
        b.keep.clear();
    }
    for ty in QUANTS.into_iter().chain(MORE).filter(|t| *t != Ty::Iq3W && wanted(t.tag())) {
        products(&mut b, &k, &mut r, ty)?;
        b.keep.clear();
    }
    if only == Some("speed") {
        speed(&mut b, &k, &mut r)?;
    }
    if wanted("latent") {
        latent(&mut b, &k, &mut r)?;
        b.keep.clear();
    }
    if wanted("experts") {
        route(&mut b, &k, &mut r)?;
        for ty in QUANTS.into_iter().chain(MORE).filter(|t| *t != Ty::Iq3W) {
            experts(&mut b, &k, &mut r, ty)?;
            b.keep.clear();
        }
    }
    if wanted("own") {
        own(&mut b, &k, &mut r)?;
        b.keep.clear();
    }
    if wanted("states") {
        states(&mut b, &k, &mut r, 1024, 16, 4)?;
        states(&mut b, &k, &mut r, 2560, 32, 2)?;
        b.keep.clear();
    }
    if wanted("dory") {
        delta(&mut b, &k, &mut r)?;
        rounds(&mut b, &k, &mut r)?;
        b.keep.clear();
    }
    if wanted("attention") {
        for (d, heads, kvs, extra, exact) in [(128, 8, 2, false, 0), (128, 24, 8, true, 0), (128, 12, 2, false, 0), (128, 32, 2, true, 0), (256, 8, 2, true, 0), (256, 16, 8, false, 0), (512, 16, 1, true, 0), (512, 8, 2, false, 0), (128, 12, 2, false, 1), (128, 32, 8, false, 1), (256, 16, 8, true, 1), (256, 8, 2, false, 1), (512, 16, 1, true, 1), (512, 8, 2, false, 1), (256, 16, 8, true, 2), (256, 8, 2, false, 2), (512, 16, 1, true, 2), (512, 8, 2, false, 2)] {
            attention(&mut b, &k, &mut r, d, heads, kvs, extra, exact)?;
            b.keep.clear();
        }
    }
    println!("{}", if b.bad == 0 { "all kernels passed" } else { "some kernels FAILED" });
    Ok(b.bad == 0)
}

/// Quantizes values as the kernels expect them: (q, s, m). A row of `net_prep` has at most 8192 values and here nothing goes
/// over a whole row, so the rows are as short as they can be.
fn acts(b: &mut Bench, k: &Net, x: &[f32]) -> Result<(Ptr, Ptr, Ptr)> {
    let (n, np, a) = (x.len(), 256usize, b.act(x.len())?);
    let (p, out) = (b.up(x)?, b.buf(n * 4)?);
    launch!(b.g, &k.prep, [(n / np) as u32, 1, 1], p, 0u64, 0u64, 0u64, 0u64, 0u64, 0u64, out, 0u64, a.0, a.1, a.2, np as i32, np as i32, np as i32, 1f32, 1f32, 0f32, 0f32, 0i32)?;
    Ok(a)
}

/// Few tokens with every split of the columns, and long batches. Tokens that do not exist must not be written.
fn products(b: &mut Bench, k: &Net, r: &mut Rng, ty: Ty) -> Result<()> {
    let g = b.g;
    let mut worst: Vec<(String, f64, f64)> = vec![];
    for (cols, rows) in [(1536usize, 288usize), (4096, 64), (6656, 288), (10240, 96), (256, 2560)] {
        let w = r.blocks(ty, rows * cols);
        let mut wf = vec![0f32; rows * cols];
        dequantize(ty, &w, &mut wf);
        let mut packed = vec![0u8; w.len()];
        kernels::pack(ty, cols, &w, &mut packed);
        let wp = b.up(&packed)?;
        let x = r.vec(11 * cols, 1.0);
        let (q, s, m) = acts(b, k, &x)?;
        let mut want = vec![];
        for x in x.chunks(cols) {
            dense(&wf, x, rows, cols, &mut want);
        }
        let stride = rows + 64;
        // the first `n` rows are asked for
        let mut see = |name: String, y: Ptr, nt: usize, n: usize| -> Result<()> {
            let all = g.read_vec(y, 12 * stride)?;
            if all.chunks(stride).enumerate().any(|(t, l)| l[if t < nt { n } else { 0 }..].iter().any(|&v| v != 0.0)) {
                return Err(format!("{name} {} writes outside of its rows", ty.tag()));
            }
            let got: Vec<f32> = all.chunks(stride).take(nt).flat_map(|l| l[..n].to_vec()).collect();
            let want: Vec<f32> = want.chunks(rows).take(nt).flat_map(|l| l[..n].to_vec()).collect();
            let (c, e) = compare(&got, &want);
            worst.push((format!("{name} {cols}x{n}"), c, e));
            g.zero(y, 12 * stride * 4)
        };
        let y = b.buf(12 * stride * 4)?;
        for nt in [1usize, 2, 3, 4, 5, 8, 11] {
            for ls in (0..4).filter(|l| cols >> l >= 256) {
                let (f, groups) = k.mm[&ty].few(nt);
                launch!(g, f, [((rows / 32usize) << ls).div_ceil(8) as u32, groups, 1], wp, q, s, m, y, rows as i32, cols as i32, ls, stride as i32, nt as i32)?;
                see(format!("net{nt} split {}", 1 << ls), y, nt, rows)?;
            }
        }
        // 11 tokens: the second block has places left; 9 tiles or 2: a warp without a second one
        for nt in [8usize, 11] {
            for rows in [rows, rows - 32] {
                launch!(g, &k.mm[&ty].long, kernels::net::long_grid(ty, rows, nt), wp, q, s, m, y, rows as i32, cols as i32, nt as i32, stride as i32)?;
                see(format!("long, {nt} tokens"), y, nt, rows)?;
            }
        }
    }
    let low = worst.iter().min_by(|a, b| a.1.total_cmp(&b.1)).unwrap();
    let ok = low.1 >= 0.9995;
    b.bad += !ok as usize;
    println!("{:<4} {:<8} {} products, worst cosine {:.7}, error {:.5} rms ({})", if ok { "ok" } else { "FAIL" }, ty.tag(), worst.len(), low.1, low.2, low.0);
    Ok(())
}

fn rms(v: &[f32], eps: f32) -> f32 {
    ((v.iter().map(|&a| a as f64 * a as f64).sum::<f64>() / v.len() as f64) as f32 + eps).sqrt()
}

fn halves(b: &mut Bench, k: &Net, r: &mut Rng) -> Result<()> {
    let g = b.g;
    // DeepSeek's smallest, Nemotron 9B (padded) and Muse
    for (n, np) in [(1536usize, 1536usize), (4480, 4608), (6656, 6656)] {
        let t = 3;
        let pad = |v: &[f32]| v.chunks(n).flat_map(|r| r.iter().copied().chain(std::iter::repeat_n(0.0, np - n))).collect::<Vec<f32>>();
        let (x, y, y2, ex) = (r.vec(t * n, 2.0), r.vec(t * n, 0.5), r.vec(t * n, 0.7), r.vec(t * n, 0.2));
        let (post, w, shift) = (r.vec(n, 0.3), r.vec(n, 1.5), r.vec(n, 0.4));
        let sp = b.up(&shift)?;
        let (yp, y2p, exp, pp, wp) = (b.up(&pad(&y))?, b.up(&pad(&y2))?, b.up(&pad(&ex))?, b.up(&post)?, b.up(&w)?);
        for case in 0..6 {
            let (yes, posted, normed) = (case != 0, case % 2 == 1, case != 4);
            // factors for the result without a norm, and values added behind the weights: Dory 2
            let (gated, shifted) = (case == 4, case == 1 || case == 4);
            let (scale, after) = (if case == 2 { 0.25 } else { 1.0 }, if case == 3 { 0.7 } else { 1.0 });
            let xp = b.up(&pad(&x))?;
            let (out, a) = (b.buf(t * np * 4)?, b.act(t * np)?);
            let host = Pinned::new(t * np * 4)?;
            let null = |c: bool, p: Ptr| if c { p } else { 0 };
            launch!(
                g, &k.prep, [t as u32, 1, 1], xp, null(yes, yp), null(case == 5, y2p), null(case >= 3, exp), null(posted || gated, pp), null(case != 2, wp), null(shifted, sp), out, host.dev, a.0, a.1, a.2, n as i32,
                np as i32, np as i32, scale, after, 1e-5f32, 1e-8f32, normed as i32 | (posted as i32) << 1
            )?;
            let (mut wx, mut wo) = (vec![], vec![]);
            for i in 0..t {
                let at = i * n..(i + 1) * n;
                let mut d: Vec<f32> = at.clone().map(|j| if yes { y[j] } else { 0.0 } + if case == 5 { y2[j] } else { 0.0 } + if case >= 3 { ex[j] } else { 0.0 }).collect();
                if posted {
                    let f = rms(&d, 1e-8);
                    d.iter_mut().zip(&post).for_each(|(d, p)| *d *= p / f);
                }
                if gated {
                    d.iter_mut().zip(&post).for_each(|(d, p)| *d *= p);
                }
                let v: Vec<f32> = x[at].iter().zip(&d).map(|(x, d)| (x + d * scale) * after).collect();
                let f = if normed { rms(&v, 1e-5) } else { 1.0 };
                wo.extend(v.iter().enumerate().map(|(j, v)| v / f * if case != 2 { w[j] } else { 1.0 }));
                wx.extend(v);
            }
            b.report(&format!("net_prep {n} case {case}, state"), &g.read_vec(xp, t * np)?, &pad(&wx), 0.999999);
            // without the weights
            let plain: Vec<f32> = wo.iter().enumerate().map(|(i, v)| if case != 2 { v / w[i % n] } else { *v }).collect();
            b.report(&format!("net_prep {n} case {case}, divided"), &g.read_vec(out, t * np)?, &pad(&plain), 0.99999);
            if shifted {
                wo.iter_mut().enumerate().for_each(|(i, v)| *v += shift[i % n]);
            }
            let got = b.int8(a, t * np)?;
            b.report(&format!("net_prep {n} case {case}, int8"), &got, &pad(&wo), 0.9999);
            let h = unsafe { std::slice::from_raw_parts(host.ptr::<f32>(0), t * np) };
            b.report(&format!("net_prep {n} case {case}, host"), h, &pad(&wo), 0.999999);
        }
    }
    let (ff, ffp, t, stride) = (15680usize, 15872usize, 3usize, 40000usize);
    let y = r.vec(t * stride, 1.5);
    let yp = b.up(&y)?;
    for c in [Curve::Silu, Curve::Gelu, Curve::Relu2] {
        let a = b.act(t * ffp)?;
        launch!(g, k.curve(c), [ffp as u32 / 256, t as u32, 1], yp, 20000i32, stride as i32, a.0, a.1, a.2, ff as i32, ffp as i32)?;
        let want: Vec<f32> = (0..t * ffp)
            .map(|i| {
                let (t, i) = (i / ffp, i % ffp);
                let (g, u) = (y[t * stride + i], y[t * stride + 20000 + i]);
                match c {
                    _ if i >= ff => 0.0,
                    Curve::Silu => silu(g) * u,
                    Curve::Gelu => 0.5 * g * (1.0 + ((2.0 / std::f32::consts::PI).sqrt() * g * (1.0 + 0.044715 * g * g)).tanh()) * u,
                    Curve::Relu2 => g.max(0.0).powi(2),
                }
            })
            .collect();
        let got = b.int8(a, t * ffp)?;
        b.report(&format!("net {c:?}"), &got, &want, 0.9999);
    }
    let l = r.vec(2 * 1000, 30.0);
    let lp = b.up(&l)?;
    launch!(g, &k.cap, [4, 2, 1], lp, 1000i32, 0.5f32, 20f32)?;
    let want: Vec<f32> = l.iter().map(|l| 20.0 * (l * 0.5 / 20.0).tanh()).collect();
    b.report("net_cap", &g.read_vec(lp, 2000)?, &want, 0.999999);
    Ok(())
}

/// Embeddings that are read from the output matrix must be exactly those of the file.
fn rows(b: &mut Bench, k: &Net, r: &mut Rng) -> Result<()> {
    let g = b.g;
    for ty in [Ty::Q8_0, Ty::Q4_0, Ty::Iq4Nl, Ty::Q2K, Ty::Q3K, Ty::Q4K, Ty::Q5K, Ty::Q6K, Ty::Iq4Xs] {
        let (cols, rows, ids) = (2560usize, 256usize, [3u32, 0, 255, 32, 100]);
        let w = r.blocks(ty, rows * cols);
        let mut packed = vec![0u8; w.len()];
        kernels::pack(ty, cols, &w, &mut packed);
        let (wp, idp) = (b.up(&packed)?, b.up(&ids)?);
        let (nb, bytes, one) = (cols / 256, ty.row_bytes(256), ty.row_bytes(cols));
        let gathered = one.next_multiple_of(4);
        let host = Pinned::new(ids.len() * gathered)?;
        launch!(g, &k.rows, [ids.len() as u32, 1, 1], wp, idp, host.dev, nb as i32, (bytes / 4) as i32, (bytes % 4 / 2) as i32, bytes as i32)?;
        g.sync()?;
        let mut same = true;
        for (i, &id) in ids.iter().enumerate() {
            let mut out = vec![0u8; one];
            kernels::unpack_row(ty, cols, unsafe { std::slice::from_raw_parts(host.ptr::<u8>(i * gathered), gathered) }, &mut out);
            same &= out == w[id as usize * one..(id as usize + 1) * one];
        }
        b.bad += !same as usize;
        println!("{:<4} rows of a packed matrix, {}", if same { "ok" } else { "FAIL" }, ty.tag());
    }
    Ok(())
}

fn turned(v: &mut [f32], pos: usize, freq: &[f64]) {
    let h = v.len() / 2;
    for i in 0..h {
        let (s, c) = (pos as f64 * freq[i]).sin_cos();
        let (a, b) = (v[i] as f64, v[h + i] as f64);
        (v[i], v[h + i]) = ((a * c - b * s) as f32, (a * s + b * c) as f32);
    }
}

/// `extra`: with a sliding window over a ring of blocks, norms, an output gate and a scale that grows; without: biases.
#[allow(clippy::too_many_arguments)]
fn attention(b: &mut Bench, k: &Net, r: &mut Rng, d: usize, heads: usize, kvs: usize, extra: bool, exact: u8) -> Result<()> {
    let g = b.g;
    let h = &k.heads[&(d, exact)];
    // 300 positions back and a batch of 220 may touch four blocks
    let (window, ring) = if extra { (300usize, 4usize) } else { (1 << 20, 4) };
    let (total, stride) = (if extra { 1500usize } else { 900 }, (heads + 2 * kvs) * d + 64);
    // keys that differ from one another and queries that look for some of them, as in a trained model
    let topics: Vec<Vec<f32>> = (0..16).map(|_| r.vec(d, 1.0)).collect();
    let mut x = r.vec(total * stride, 0.6);
    for row in x.chunks_mut(stride) {
        for part in row[..(heads + kvs) * d].chunks_mut(d) {
            let t = &topics[r.u() as usize % 16];
            part.iter_mut().zip(t).for_each(|(a, t)| *a += t);
        }
    }
    let freq: Vec<f64> = (0..d / 2).map(|i| 10000f64.powf(-2.0 * i as f64 / d as f64)).collect();
    let turns: Vec<f32> = freq.iter().map(|f| (f / std::f64::consts::TAU) as f32).collect();
    let (wq, wk, mut bias) = (r.vec(d, 1.0), r.vec(d, 1.0), r.vec((heads + 2 * kvs) * d, 0.2));
    if exact > 0 {
        // as in the first layer of Qwen2 1.5B
        for k in bias[heads * d..(heads + kvs) * d].chunks_mut(d / 2) {
            k[d / 2 - 4..].iter_mut().for_each(|v| *v *= 1000.0);
        }
    }
    let (tp, wqp, wkp, bp) = (b.up(&turns)?, b.up(&wq)?, b.up(&wk)?, b.up(&bias)?);
    let block = kvs * 256 * ((h.wide.2 + h.wide.0) * d + 2 * (d / 64 * 4)) + 128;
    let cache = b.buf(ring * block + 256)?;
    let (scale, orig, flags) = (0.35 / (d as f32).sqrt(), if extra { 512i32 } else { 0 }, if extra { 3i32 } else { 0 });
    let (kn, qn) = if extra { (wkp, wqp) } else { (0, 0) };
    let or = |p: Ptr, at: usize| if extra { 0 } else { p + (at * 4) as u64 };
    // the reference
    let part = |t: usize, at: usize, i: usize| -> Vec<f32> {
        let from = (at + i) * d;
        let mut v = x[t * stride + from..][..d].to_vec();
        if !extra {
            v.iter_mut().zip(&bias[from..]).for_each(|(v, b)| *v += b);
        }
        v
    };
    let norm = |v: &mut Vec<f32>, w: Option<&[f32]>| {
        let f = rms(v, 1e-6);
        v.iter_mut().enumerate().for_each(|(i, v)| *v *= w.map_or(1.0, |w| w[i]) / f);
    };
    let (mut keys, mut values) = (vec![], vec![]);
    for t in 0..total {
        for i in 0..kvs {
            let (mut kk, mut vv) = (part(t, heads, i), part(t, heads + kvs, i));
            if extra {
                norm(&mut kk, Some(&wk));
                norm(&mut vv, None);
            }
            turned(&mut kk, t, &freq);
            keys.push(kk);
            values.push(vv);
        }
    }
    let ratio = heads / kvs;
    let mut lows = vec![];
    let mut pos = 0;
    // batches of every shape on the way: long ones, few tokens and single ones
    for t in [220usize, 37, 200, 1, 3, 8, 90, 1, 5].into_iter().cycle() {
        let t = t.min(total - pos);
        if t == 0 {
            break;
        }
        let kept = b.keep.len();
        let xp = b.up(&x[pos * stride..(pos + t) * stride])?;
        let (q, qs, a) = (b.buf(t * heads * d * h.wide.1)?, b.buf(t * heads * d / 16)?, b.act(t * heads * d)?);
        let (kp, vp) = (xp + (heads * d * 4) as u64, xp + ((heads + kvs) * d * 4) as u64);
        launch!(g, &h.kv, [kvs as u32, t as u32, 1], kp, vp, or(bp, heads * d), or(bp, (heads + kvs) * d), kn, tp, cache, block, ring as i32, kvs as i32, pos as i32, stride as i32, 1e-6f32, flags)?;
        launch!(g, &h.q, [heads as u32, t as u32, 1], xp, or(bp, 0), qn, tp, q, qs, heads as i32, pos as i32, stride as i32, 1e-6f32, scale, orig, flags & 1)?;
        let (z, wide, per) = kernels::net::share(ratio, t, h.tile.len());
        let first = (pos + 1).saturating_sub(window) & !255;
        let seg = if t > 8 { 1024 } else { 256 };
        let segs = (pos + t - first).div_ceil(seg);
        let p = b.buf(t * heads * segs * (d + 2) * 4)?;
        launch!(g, &h.tile[z], [segs as u32, (heads / per) as u32, t.div_ceil(wide) as u32], q, qs, cache, block, ring as i32, p, heads as i32, kvs as i32, per as i32, t as i32, pos as i32, seg as i32, window as i32)?;
        launch!(g, &h.merge, [heads as u32, t as u32, 1], p, if extra { xp } else { 0 }, a.0, a.1, a.2, heads as i32, segs as i32, stride as i32)?;
        let got = b.int8(a, t * heads * d)?;
        let mut want = vec![];
        for i in pos..pos + t {
            for hh in 0..heads {
                let mut qq = part(i, 0, hh);
                if extra {
                    norm(&mut qq, Some(&wq));
                }
                turned(&mut qq, i, &freq);
                let s = scale * if extra && i >= 512 { 1.0 + 0.1 * ((i / 512 + 1) as f32).ln() } else { 1.0 };
                let from = (i + 1).saturating_sub(window);
                let e: Vec<f64> = (from..=i).map(|c| keys[c * kvs + hh / ratio].iter().zip(&qq).map(|(a, b)| *a as f64 * *b as f64).sum::<f64>() * s as f64).collect();
                let m = e.iter().cloned().fold(f64::MIN, f64::max);
                let sum: f64 = e.iter().map(|e| (e - m).exp()).sum();
                let mut o = vec![0f64; d];
                for (c, e) in e.iter().enumerate() {
                    let p = (e - m).exp() / sum;
                    o.iter_mut().zip(&values[(from + c) * kvs + hh / ratio]).for_each(|(o, v)| *o += p * *v as f64);
                }
                let gate = &x[i * stride + hh * d..];
                want.extend(o.iter().zip(gate).map(|(o, g)| *o as f32 * if extra { sigmoid(*g) } else { 1.0 }));
            }
        }
        lows.push((compare(&got, &want).0, pos, t));
        pos += t;
        // the cache is what has to stay
        g.sync()?;
        b.keep.truncate(kept);
    }
    let low = lows.iter().min_by(|a, b| a.0.total_cmp(&b.0)).unwrap();
    let ok = low.0 >= 0.999;
    b.bad += !ok as usize;
    println!("{:<4} attention {heads}/{kvs} heads of {d}{}: {} batches, worst cosine {:.6} ({} tokens at {})", if ok { "ok" } else { "FAIL" }, if exact == 2 { ", all exact, large bias" } else if exact == 1 { ", exact, large bias" } else if extra { ", window, norms, gate" } else { ", bias" }, lows.len(), low.0, low.2, low.1);
    Ok(())
}

/// The product and the norm behind the values that Gemma 4 E has for every layer.
fn own(b: &mut Bench, k: &Net, r: &mut Rng) -> Result<()> {
    let (g, cols, layers, most) = (b.g, 512usize, 3usize, 16usize);
    let w: Vec<f32> = r.vec(layers * 256 * cols, 1.0);
    // values that FP16 holds exactly: 1 + 10 bits
    let half = |v: f32| -> (u16, f32) {
        let v = (v.clamp(-1.9, 1.9) * 512.0).round() / 512.0;
        let (a, sign) = (v.abs(), if v < 0.0 { 0x8000 } else { 0 });
        let (e, m) = if a >= 1.0 { (15, a - 1.0) } else if a >= 0.5 { (14, a * 2.0 - 1.0) } else { return (sign, 0.0) };
        (sign | e << 10 | (m * 1024.0) as u16, v)
    };
    let (mut packed, mut wf) = (vec![0u16; w.len()], vec![0f32; w.len()]);
    for (i, v) in w.iter().enumerate() {
        let (row, c) = (i / cols, i % cols);
        (packed[(row / 256 * cols + c) * 256 + row % 256], wf[i]) = half(*v);
    }
    for t in [1usize, 11] {
        let (x, tok, n) = (r.vec(t * cols, 1.0), r.vec(t * layers * 256, 1.0), r.vec(256, 1.0));
        let out = b.buf(layers * most * 256 * 4)?;
        launch!(g, &k.own, [layers as u32, t.div_ceil(8) as u32, 1], b.up(&packed)?, b.up(&x)?, b.up(&tok)?, b.up(&n)?, out, cols as i32, t as i32, most as i32, 1e-3f32, 0.7f32)?;
        let all = g.read_vec(out, layers * most * 256)?;
        let (mut got, mut want) = (vec![], vec![]);
        for l in 0..layers {
            for (i, x) in x.chunks(cols).enumerate() {
                got.extend_from_slice(&all[(l * most + i) * 256..][..256]);
                let mut p = vec![];
                dense(&wf[l * 256 * cols..], x, 256, cols, &mut p);
                let f = rms(&p, 1e-3);
                want.extend((0..256).map(|j| p[j] / f * n[j] * 0.7 + tok[(i * layers + l) * 256 + j]));
            }
        }
        b.report(&format!("net_own, {t} tokens"), &got, &want, 0.999999);
    }
    Ok(())
}

/// Mamba-2: batches of several sizes, one after the other, against a loop over tokens.
fn states(b: &mut Bench, k: &Net, r: &mut Rng, inner: usize, heads: usize, groups: usize) -> Result<()> {
    let g = b.g;
    let (ch, dim) = (inner + 2 * groups * 128, inner / heads);
    let row = inner + ch + heads;
    let stride = row + 32;
    let (w, bias, dtb, norm) = (r.vec(4 * ch, 0.5), r.vec(ch, 0.1), r.vec(heads, 1.0), r.vec(inner, 1.0));
    let (decay, skip): (Vec<f32>, Vec<f32>) = (r.vec(heads, 0.5).iter().map(|v| -v.abs() - 0.01).collect(), r.vec(heads, 1.0));
    let (wp, bp, dp, np, ap, sp) = (b.up(&w)?, b.up(&bias)?, b.up(&dtb)?, b.up(&norm)?, b.up(&decay)?, b.up(&skip)?);
    let (last, state) = (b.buf(3 * ch * 4)?, b.buf(inner * 128 * 4)?);
    let (mut old, mut memory) = (vec![vec![0f32; ch]; 3], vec![0f64; inner * 128]);
    let (mut lows, mut far) = (vec![], 0f64);
    for t in [130usize, 1, 2, 64, 1, 5] {
        let a = r.vec(t * stride, 1.0);
        let (c, y, q) = (b.buf(t * ch * 4)?, b.buf(t * inner * 4)?, b.act(t * inner)?);
        let x = b.up(&a)?;
        let wide = ch.div_ceil(256) as u32;
        launch!(g, &k.ssm.conv, [wide, t as u32, 1], x, inner as i32, stride as i32, last, wp, bp, c, ch as i32)?;
        launch!(g, &k.ssm.keep, [wide, 1, 1], x, inner as i32, stride as i32, last, ch as i32, t as i32)?;
        launch!(g, &k.ssm.scan, [inner as u32 / 16, 1, 1], x, stride as i32, c, ap, sp, dp, state, y, inner as i32, heads as i32, groups as i32, t as i32)?;
        launch!(g, &k.ssm.groups, [groups as u32, t as u32, 1], y, np, q.0, q.1, q.2, (inner / groups) as i32, 1e-5f32)?;
        let (got, small) = (g.read_vec(y, t * inner)?, b.int8(q, t * inner)?);
        let (mut want, mut normed) = (vec![], vec![]);
        for a in a.chunks(stride) {
            old.push(a[inner..inner + ch].to_vec());
            let c: Vec<f64> = (0..ch).map(|i| (0..4).map(|k| w[k * ch + i] as f64 * old[k][i] as f64).sum::<f64>() + bias[i] as f64).map(|v| v / (1.0 + (-v).exp())).collect();
            old.remove(0);
            for i in 0..inner {
                let h = i / dim;
                let at = inner + h / (heads / groups) * 128;
                let dt = (a[inner + ch + h] as f64 + dtb[h] as f64).exp().ln_1p();
                let mut v = c[i] * skip[h] as f64;
                for (j, m) in memory[i * 128..][..128].iter_mut().enumerate() {
                    *m = *m * (dt * decay[h] as f64).exp() + c[at + j] * c[i] * dt;
                    v += *m * c[at + groups * 128 + j];
                }
                want.push((v * silu(a[i]) as f64) as f32);
            }
            for y in want[want.len() - inner..].chunks(inner / groups).enumerate() {
                let f = rms(y.1, 1e-5);
                normed.extend(y.1.iter().enumerate().map(|(i, v)| v / f * norm[y.0 * (inner / groups) + i]));
            }
        }
        let (p, e) = compare(&got, &want);
        far = far.max(e);
        lows.push(p.min(compare(&small, &normed).0 + 0.0005));
    }
    let end: Vec<f32> = memory.iter().map(|v| *v as f32).collect();
    let low = lows.iter().cloned().fold(compare(&g.read_vec(state, inner * 128)?, &end).0, f64::min);
    let ok = low >= 0.99999;
    b.bad += !ok as usize;
    println!("{:<4} states {inner} channels, {heads} heads, {groups} groups: worst cosine {low:.7}, error {far:.5} rms", if ok { "ok" } else { "FAIL" });
    Ok(())
}

/// Dory 2: three steps of the state per token, in batches of every size, against the formula in f64.
fn delta(b: &mut Bench, k: &Net, r: &mut Rng) -> Result<()> {
    let g = b.g;
    for (heads, groups) in [(96usize, 8usize), (24, 4)] {
        let (inner, keys) = (heads * 32, groups * 64);
        let ch = 3 * inner + 4 * keys;
        let (z, al, be) = (ch, ch + inner, ch + inner + heads);
        let stride = be + 3 * heads;
        let (w, norm, dtb) = (r.vec(4 * ch, 0.5), r.vec(inner, 1.0), r.vec(heads, 1.0));
        let decay: Vec<f32> = r.vec(heads, 0.5).iter().map(|v| -v.abs() - 0.01).collect();
        let (wp, np, dp, ap) = (b.up(&w)?, b.up(&norm)?, b.up(&dtb)?, b.up(&decay)?);
        let (last, state) = (b.buf(3 * ch * 4)?, b.buf(heads * 2048 * 4)?);
        let (mut old, mut memory) = (vec![vec![0f32; ch]; 3], vec![0f64; heads * 2048]);
        let mut low = 1f64;
        for t in [30usize, 1, 2, 12, 1, 5, 13] {
            let a = r.vec(t * stride, 1.0);
            let (c, y, q) = (b.buf(t * ch * 4)?, b.buf(t * inner * 4)?, b.act(t * inner)?);
            let x = b.up(&a)?;
            let wide = ch.div_ceil(256) as u32;
            launch!(g, &k.ssm.conv, [wide, t as u32, 1], x, 0i32, stride as i32, last, wp, 0u64, c, ch as i32)?;
            launch!(g, &k.ssm.keep, [wide, 1, 1], x, 0i32, stride as i32, last, ch as i32, t as i32)?;
            launch!(g, &k.ssm.delta, [heads as u32, 1, 1], c, x, z as i32, al as i32, be as i32, stride as i32, ap, dp, state, y, heads as i32, groups as i32, t as i32)?;
            launch!(g, &k.ssm.groups, [groups as u32, t as u32, 1], y, np, q.0, q.1, q.2, (inner / groups) as i32, 1e-5f32)?;
            let (mut want, mut normed) = (vec![], vec![]);
            for a in a.chunks(stride) {
                old.push(a[..ch].to_vec());
                let c: Vec<f64> = (0..ch).map(|i| (0..4).map(|k| w[k * ch + i] as f64 * old[k][i] as f64).sum::<f64>()).map(|v| v / (1.0 + (-v).exp())).collect();
                old.remove(0);
                for h in 0..heads {
                    let s = &mut memory[h * 2048..][..2048];
                    let unit = |m: usize| {
                        let v = &c[3 * inner + m * keys + h / (heads / groups) * 64..][..64];
                        let f = 1.0 / (v.iter().map(|v| v * v).sum::<f64>() + 1e-6).sqrt();
                        v.iter().map(|v| v * f).collect::<Vec<f64>>()
                    };
                    let keep = ((a[al + h] as f64 + dtb[h] as f64).exp().ln_1p() * decay[h] as f64).exp();
                    s.iter_mut().for_each(|v| *v *= keep);
                    for m in 0..3 {
                        let key = unit(m);
                        let rate = 1.0 / (1.0 + (-a[be + m * heads + h] as f64).exp());
                        for (j, s) in s.chunks_mut(64).enumerate() {
                            let d = (c[m * inner + h * 32 + j] - s.iter().zip(&key).map(|(a, b)| a * b).sum::<f64>()) * rate;
                            s.iter_mut().zip(&key).for_each(|(s, k)| *s += d * k);
                        }
                    }
                    let query = unit(3);
                    want.extend(s.chunks(64).enumerate().map(|(j, s)| (s.iter().zip(&query).map(|(a, b)| a * b).sum::<f64>() / 8.0 * silu(a[z + h * 32 + j]) as f64) as f32));
                }
                for (i, y) in want[want.len() - inner..].chunks(inner / groups).enumerate() {
                    let f = rms(y, 1e-5);
                    normed.extend(y.iter().enumerate().map(|(j, v)| v / f * norm[i * (inner / groups) + j]));
                }
            }
            low = low.min(compare(&g.read_vec(y, t * inner)?, &want).0).min(compare(&b.int8(q, t * inner)?, &normed).0 + 0.0005);
        }
        // the kernel has threads outside, then a thread's own numbers
        let got = g.read_vec(state, heads * 2048)?;
        let end: Vec<f32> = (0..heads * 2048).map(|n| {
            let (h, e, i) = (n / 2048, n % 2048 / 256, n % 256);
            memory[h * 2048 + (i >> 3) * 64 + (i & 7) * 8 + e] as f32
        }).collect();
        low = low.min(compare(&got, &end).0);
        let ok = low >= 0.99999;
        b.bad += !ok as usize;
        println!("{:<4} delta net of {heads} heads and {groups} keys: worst cosine {low:.7}", if ok { "ok" } else { "FAIL" });
    }
    Ok(())
}

/// Dory 2: the FP16 product and what happens between two rounds.
fn rounds(b: &mut Bench, k: &Net, r: &mut Rng) -> Result<()> {
    let (g, n, t) = (b.g, 3072usize, 11usize);
    let w: Vec<u16> = r.vec(n * n, 0.02).into_iter().map(gguf::quant::f32_to_f16).collect();
    let mut wf = vec![0f32; n * n];
    dequantize(Ty::F16, &w.iter().flat_map(|v| v.to_le_bytes()).collect::<Vec<u8>>(), &mut wf);
    let turned: Vec<u16> = (0..n * n).map(|i| (i / (256 * n) * 256 + i % 256) * n + i / 256 % n).map(|i| w[i]).collect();
    let (x, wp) = (r.vec(t * n, 1.0), b.up(&turned)?);
    let [xp, h, input, l, p] = [b.up(&x)?, b.buf(t * n * 4)?, b.buf(t * n * 4)?, b.buf(t * n * 4)?, b.buf(t * n * 4)?];
    let v: Vec<Vec<f32>> = (0..5).map(|i| r.vec(n, if i == 1 { 0.3 } else { 1.0 })).collect();
    let v5 = v.iter().map(|v| b.up(v)).collect::<Result<Vec<_>>>()?;
    let go = |flags: i32| launch!(g, &k.round, [t as u32, 1, 1], xp, h, input, l, p, v5[0], v5[1], v5[2], v5[3], v5[4], n as i32, 1e-5f32, flags);
    go(1)?;
    let (mut wh, mut wl, mut wx): (Vec<f32>, Vec<f32>, Vec<f32>) = (x.clone(), x.iter().map(|v| 2.0 * v).collect(), vec![]);
    b.report("net_round, first", &g.read_vec(xp, t * n)?, &wl, 0.9999999);
    for flags in [0, 0, 2] {
        launch!(g, &k.full, [n as u32 / 128, t.div_ceil(8) as u32, 1], wp, l, p, n as i32, n as i32, t as i32)?;
        let mut wp = vec![];
        wl.chunks(n).for_each(|x| dense(&wf, x, n, n, &mut wp));
        b.report("net_full 3072x3072", &g.read_vec(p, t * n)?, &wp, 0.999999);
        // the layers between
        let now = r.vec(t * n, 2.0);
        g.write(xp, &now)?;
        go(flags)?;
        wh.iter_mut().enumerate().for_each(|(i, s)| *s += sigmoid(wp[i] + v[0][i % n]) * v[1][i % n] * (now[i] - *s));
        wx.clear();
        for i in 0..t {
            let s: Vec<f32> = wh[i * n..][..n].iter().zip(&x[i * n..]).map(|(h, x)| h + x).collect();
            let f = rms(&s, 1e-5);
            wx.extend((0..n).map(|j| if flags == 2 { wh[i * n + j] } else { s[j] / f * v[2][j] + v[3][j] + v[4][j] * x[i * n + j] }));
            wl[i * n..][..n].copy_from_slice(&s);
        }
        b.report(&format!("net_round, flags {flags}, state"), &g.read_vec(h, t * n)?, &wh, 0.999999);
        b.report(&format!("net_round, flags {flags}, output"), &g.read_vec(xp, t * n)?, &wx, 0.999999);
    }
    Ok(())
}

/// The router with its three ways to choose, and the sum of a dense part and experts.
fn route(b: &mut Bench, k: &Net, r: &mut Rng) -> Result<()> {
    let g = b.g;
    for (count, cols, t, per, way) in [(128usize, 2816usize, 11usize, 8usize, 0i32), (64, 2048, 1, 6, 1), (128, 2816, 3, 6, 2), (256, 2048, 4, 8, 0)] {
        let (w, x) = (r.vec(count * cols, 0.05), r.vec(t * cols, 1.0));
        let (bias, scale) = (r.vec(count, 0.1), r.vec(count, 1.0));
        let (wp, xp, bp, sp) = (b.up(&w)?, b.up(&x)?, b.up(&bias)?, b.up(&scale)?);
        let (y, ids, wt) = (b.buf(t * count * 4)?, b.buf(t * per)?, b.buf(t * per * 4)?);
        let host = Pinned::new(8192)?;
        launch!(g, &k.route.router, [count as u32 / 8, t.div_ceil(8) as u32, 1], wp, xp, y, count as i32, cols as i32, t as i32)?;
        let mut want = vec![];
        x.chunks(cols).for_each(|x| dense(&w, x, count, cols, &mut want));
        b.report(&format!("net_router {count}x{cols}, {t} tokens"), &g.read_vec(y, t * count)?, &want, 0.999999);
        launch!(g, &k.route.choose, [t as u32, 1, 1], y, if way == 2 { bp } else { 0 }, if way == 0 { sp } else { 0 }, ids, wt, host.dev, host.dev + 4096, count as i32, per as i32, way, 2.5f32)?;
        let mut seen = vec![0u8; t * per];
        g.read(&mut seen, ids)?;
        let (hi, hw) = unsafe { (host.slice::<u8>(0, t * per), host.slice::<f32>(4096, t * per)) };
        let (mut wi, mut ww) = (vec![], vec![]);
        for l in want.chunks(count) {
            let value = |e: usize| if way == 2 { sigmoid(l[e]) } else { l[e].exp() };
            let mut order: Vec<usize> = (0..count).collect();
            let key = |e: usize| if way == 2 { value(e) + bias[e] } else { l[e] };
            order.sort_by(|&a, &b| key(b).total_cmp(&key(a)));
            order.truncate(per);
            let sum: f32 = if way == 1 { (0..count).map(value).sum() } else { order.iter().map(|&e| value(e)).sum() };
            ww.extend(order.iter().map(|&e| value(e) / sum * 2.5 * if way == 0 { scale[e] } else { 1.0 }));
            wi.extend(order.iter().map(|&e| e as u8));
        }
        let same = seen == wi && hi == wi && g.read_vec(wt, t * per)? == hw;
        b.bad += !same as usize;
        println!("{:<4} net_route way {way}: {}", if same { "ok" } else { "FAIL" }, if same { "the same experts" } else { "other experts" });
        b.report(&format!("net_route way {way}, weights"), hw, &ww, 0.99999);
        b.keep.clear();
    }
    let (n, np, t) = (2688usize, 2816usize, 3usize);
    let pad = |v: &[f32]| v.chunks(n).flat_map(|r| r.iter().copied().chain(std::iter::repeat_n(0.0, np - n))).collect::<Vec<f32>>();
    let (y, a, c, w1, w2) = (r.vec(t * n, 2.0), r.vec(t * n, 0.1), r.vec(t * n, 0.1), r.vec(n, 1.0), r.vec(n, 1.0));
    for extra in [false, true] {
        let (yp, ap, cp, p1, p2) = (b.up(&pad(&y))?, b.up(&pad(&a))?, b.up(&pad(&c))?, b.up(&w1)?, b.up(&w2)?);
        launch!(g, &k.route.join, [t as u32, 1, 1], yp, ap, if extra { cp } else { 0 }, p1, p2, n as i32, np as i32, 1e-6f32)?;
        let mut want = vec![];
        for i in 0..t {
            let (y, m) = (&y[i * n..][..n], (0..n).map(|j| a[i * n + j] + if extra { c[i * n + j] } else { 0.0 }).collect::<Vec<_>>());
            let (f, h) = (rms(y, 1e-6), rms(&m, 1e-6));
            want.extend((0..n).map(|j| y[j] / f * w1[j] + m[j] / h * w2[j]));
        }
        b.report(&format!("net_join, two parts: {extra}"), &g.read_vec(yp, t * np)?, &pad(&want), 0.999999);
    }
    Ok(())
}

/// Experts of the three shapes that the models have, for few tokens and in groups. One in five is missing and must add nothing.
fn experts(b: &mut Bench, k: &Net, r: &mut Rng, ty: Ty) -> Result<()> {
    let g = b.g;
    for (np, ff, per, curve) in [(2816usize, 768usize, 8usize, Curve::Gelu), (2048, 1536, 6, Curve::Silu), (2816, 2048, 6, Curve::Relu2)] {
        let (count, up, one, t) = (10usize, if curve == Curve::Relu2 { 1 } else { 2 }, ty.row_bytes(np * ff), 20usize);
        let mut wf = vec![];
        let mut table = vec![];
        for e in 0..count {
            let w = r.blocks(ty, (up + 1) * np * ff);
            let mut f = vec![0f32; (up + 1) * np * ff];
            dequantize(ty, &w, &mut f);
            wf.push(f);
            let mut packed = vec![0u8; w.len()];
            for i in 0..up + 1 {
                kernels::pack(ty, if i < up { np } else { ff }, &w[i * one..][..one], &mut packed[i * one..][..one]);
            }
            let p = b.up(&packed)?;
            table.push(if e % 5 == 3 { 0 } else { p });
        }
        let where_ = b.buf(count * 8)?;
        g.write(where_, &table)?;
        let x = r.vec(t * np, 1.0);
        let (q, s, m) = acts(b, k, &x)?;
        let ids: Vec<u8> = (0..t * per).map(|i| ((i * 7 + i / per) % count) as u8).collect();
        let wt = r.vec(t * per, 0.3);
        let (ip, wp) = (b.buf(ids.len())?, b.up(&wt)?);
        g.write(ip, &ids)?;
        // The reference takes the int8 values that the kernels take. Against unrounded ones the sums of random weights cancel out so far
        // now and then that rounding alone looks like a wrong kernel (Q4_K had cosine 0.9987 that way, equal on both paths).
        let x = b.int8((q, s, m), t * np)?;
        let mut hidden = vec![0f32; t * per * ff];
        for (i, &e) in ids.iter().enumerate().filter(|(_, e)| table[**e as usize] != 0) {
            let mut a = vec![];
            dense(&wf[e as usize][..up * np * ff], &x[i / per * np..][..np], up * ff, np, &mut a);
            for (j, h) in hidden[i * ff..][..ff].iter_mut().enumerate() {
                *h = match curve {
                    Curve::Silu => silu(a[j]) * a[ff + j],
                    Curve::Gelu => 0.5 * a[j] * (1.0 + ((2.0 / std::f32::consts::PI).sqrt() * a[j] * (1.0 + 0.044715 * a[j] * a[j])).tanh()) * a[ff + j],
                    Curve::Relu2 => a[j].max(0.0).powi(2),
                };
            }
        }
        // what the kernels made of it: every value within half a step of its 32, and the result from exactly these
        let down = |b: &mut Bench, name: &str, h: (Ptr, Ptr, Ptr), got: &[f32]| -> Result<()> {
            let n = got.len() / np * per;
            let rounded = b.int8(h, n * ff)?;
            let mut far = 0f32;
            for (r, h) in rounded.chunks(32).zip(hidden.chunks(32)) {
                let step = h.iter().fold(0f32, |m, v| m.max(v.abs())) / 127.0;
                far = r.iter().zip(h).fold(far, |m, (r, h)| m.max((r - h).abs() / step.max(f32::MIN_POSITIVE)));
            }
            let mut want = vec![0f32; got.len()];
            for (i, &e) in ids[..n].iter().enumerate().filter(|(_, e)| table[**e as usize] != 0) {
                let mut y = vec![];
                dense(&wf[e as usize][up * np * ff..], &rounded[i * ff..][..ff], np, ff, &mut y);
                want[i / per * np..][..np].iter_mut().zip(&y).for_each(|(o, y)| *o += y * wt[i]);
            }
            b.report(&format!("experts {name}, hidden off by {far:.3} steps"), got, &want, if far < 0.51 { 0.9999999 } else { 2.0 });
            Ok(())
        };
        let f = &k.moe[&ty];
        let start = (up * one / 4) as i32;
        let tag = format!("{} {curve:?}", ty.tag());
        // few tokens
        let few = 3usize;
        let (h, y) = (b.act(t * per * ff)?, b.buf(t * np * 4)?);
        let (blocks, ls) = kernels::net::up_grid(ff, up == 2);
        launch!(g, &f.up, [blocks, (few * per) as u32, 1], where_, ip, q, s, m, h.0, h.1, h.2, ff as i32, np as i32, ls, per as i32, curve as i32)?;
        launch!(g, &f.down, [np as u32 / 32, few as u32, 1], where_, ip, wp, h.0, h.1, h.2, y, ff as i32, np as i32, start, per as i32)?;
        down(b, &format!("{tag}, {few} tokens"), h, &g.read_vec(y, few * np)?)?;
        // the groups must not live on what the kernels above left behind
        g.zero(h.0, t * per * ff)?;
        // groups of 8, 4, 2 and 1
        let mut of = vec![vec![]; count];
        ids.iter().enumerate().for_each(|(i, &e)| of[e as usize].push(i as u16));
        let parts = b.buf(t * per * np * 4)?;
        let ((ub, ur), (db, dr)) = kernels::net::group_grid(ff, np, up == 2);
        for (z, size) in kernels::GROUPS.into_iter().enumerate() {
            let mut list = vec![];
            for (e, v) in of.iter_mut().enumerate().filter(|(e, _)| table[*e] != 0) {
                while v.len() >= size && !(size == 8 && v.len() == 8) {
                    let mut lookup = [0; 8];
                    v.drain(..size).enumerate().for_each(|(i, l)| lookup[i] = l);
                    list.push(kernels::Group { expert: table[e], lookup });
                }
            }
            if list.is_empty() {
                continue;
            }
            let lp = b.buf(list.len() * size_of::<kernels::Group>())?;
            g.write(lp, &list)?;
            launch!(g, &f.up_n[z], [ub, list.len() as u32, 1], lp, q, s, m, h.0, h.1, h.2, ff as i32, np as i32, ur, per as i32, curve as i32)?;
            launch!(g, &f.down_n[z], [db, list.len() as u32, 1], lp, h.0, h.1, h.2, parts, ff as i32, np as i32, start, dr)?;
        }
        let here: Vec<u8> = ids.iter().map(|&e| (table[e as usize] != 0) as u8).collect();
        let hp = b.buf(here.len())?;
        g.write(hp, &here)?;
        launch!(g, &k.route.sum, [np as u32 / 256, t as u32, 1], parts, wp, hp, y, np as i32, per as i32)?;
        down(b, &format!("{tag}, {t} tokens in groups"), h, &g.read_vec(y, t * np)?)?;
        b.keep.clear();
    }
    Ok(())
}

/// DeepSeek's latent attention with 16 heads, against the plain way: keys and values made from the latent rows.
fn latent(b: &mut Bench, k: &Net, r: &mut Rng) -> Result<()> {
    let g = b.g;
    let h = &k.heads[&(576, 0)];
    let (heads, total, ring) = (16usize, 700usize, 3usize);
    let stride = heads * 192 + 576 + 64;
    let topics: Vec<Vec<f32>> = (0..16).map(|_| r.vec(stride, 1.0)).collect();
    let mut x = r.vec(total * stride, 0.6);
    for row in x.chunks_mut(stride) {
        let t = &topics[r.u() as usize % 16];
        row.iter_mut().zip(t).for_each(|(a, t)| *a += t);
    }
    let halves: Vec<u16> = r.vec(heads * 256 * 512, 0.05).into_iter().map(gguf::quant::f32_to_f16).collect();
    let w: Vec<f64> = halves.iter().map(|&h| gguf::quant::f16_to_f32(h) as f64).collect();
    let norm = r.vec(512, 1.0);
    let freq: Vec<f64> = (0..32).map(|i| 10000f64.powf(-2.0 * i as f64 / 64.0)).collect();
    let turns: Vec<f32> = freq.iter().map(|f| (f / std::f64::consts::TAU) as f32).collect();
    let (wp, np, tp) = (b.buf(halves.len() * 2)?, b.up(&norm)?, b.up(&turns)?);
    g.write(wp, &halves)?;
    let block = 256 * (576 + 36);
    let cache = b.buf(ring * block)?;
    let scale = 0.4f32 / 192f32.sqrt();
    let turned = |v: &[f32], pos: usize| -> Vec<f64> {
        let mut o = vec![0f64; 64];
        for i in 0..32 {
            let ((s, c), a, b) = ((pos as f64 * freq[i]).sin_cos(), v[2 * i] as f64, v[2 * i + 1] as f64);
            (o[2 * i], o[2 * i + 1]) = (a * c - b * s, a * s + b * c);
        }
        o
    };
    let of = |m: &[f64], v: &[f64]| m.chunks(512).map(|m| m.iter().zip(v).map(|(a, b)| a * b).sum::<f64>()).collect::<Vec<f64>>();
    let (mut keys, mut values) = (vec![], vec![]);
    for t in 0..total {
        let row = &x[t * stride + heads * 192..][..576];
        let f = rms(&row[..512], 1e-6);
        let v: Vec<f64> = (0..512).map(|i| (row[i] * norm[i] / f) as f64).collect();
        let turn = turned(&row[512..], t);
        for m in w.chunks(256 * 512) {
            let (mut kk, vv) = (of(&m[..128 * 512], &v), of(&m[128 * 512..], &v));
            kk.extend(&turn);
            keys.push(kk);
            values.push(vv);
        }
    }
    let (mut lows, mut pos) = (vec![], 0);
    for t in [150usize, 37, 1, 3, 8, 90, 1, 5, 200].into_iter().cycle() {
        let t = t.min(total - pos);
        if t == 0 {
            break;
        }
        let kept = b.keep.len();
        let xp = b.up(&x[pos * stride..(pos + t) * stride])?;
        let (q, qs, a) = (b.buf(t * heads * 576)?, b.buf(t * heads * 36)?, b.act(t * heads * 128)?);
        launch!(g, &h.kv, [t as u32, 1, 1], xp + (heads * 192 * 4) as u64, np, tp, cache, block as u64, ring as i32, pos as i32, stride as i32, 1e-6f32)?;
        launch!(g, &h.q, [heads as u32, t.div_ceil(8) as u32, 1], xp, wp, tp, q, qs, heads as i32, pos as i32, stride as i32, t as i32, scale)?;
        let (z, wide, per) = kernels::net::share(heads, t, h.tile.len());
        let segs = (pos + t).div_ceil(256);
        let p = b.buf(t * heads * segs * 514 * 4)?;
        launch!(g, &h.tile[z], [segs as u32, (heads / per) as u32, t.div_ceil(wide) as u32], q, qs, cache, block as u64, ring as i32, p, heads as i32, 1i32, per as i32, t as i32, pos as i32, 256i32, 1i32 << 20)?;
        launch!(g, &h.merge, [heads as u32, t.div_ceil(8) as u32, 1], p, wp, a.0, a.1, a.2, heads as i32, segs as i32, t as i32)?;
        let got = b.int8(a, t * heads * 128)?;
        let mut want = vec![];
        for i in pos..pos + t {
            for hh in 0..heads {
                let v = &x[i * stride + hh * 192..][..192];
                let mut q: Vec<f64> = v[..128].iter().map(|&v| v as f64).collect();
                q.extend(turned(&v[128..], i));
                let e: Vec<f64> = (0..=i).map(|c| keys[c * heads + hh].iter().zip(&q).map(|(a, b)| a * b).sum::<f64>() * scale as f64).collect();
                let m = e.iter().cloned().fold(f64::MIN, f64::max);
                let sum: f64 = e.iter().map(|e| (e - m).exp()).sum();
                let mut o = vec![0f64; 128];
                for (c, e) in e.iter().enumerate() {
                    o.iter_mut().zip(&values[c * heads + hh]).for_each(|(o, v)| *o += (e - m).exp() / sum * v);
                }
                want.extend(o.iter().map(|&o| o as f32));
            }
        }
        lows.push((compare(&got, &want).0, pos, t));
        pos += t;
        g.sync()?;
        b.keep.truncate(kept);
    }
    let low = lows.iter().min_by(|a, b| a.0.total_cmp(&b.0)).unwrap();
    let ok = low.0 >= 0.999;
    b.bad += !ok as usize;
    println!("{:<4} latent attention, 16 heads: {} batches, worst cosine {:.6} ({} tokens at {})", if ok { "ok" } else { "FAIL" }, lows.len(), low.0, low.2, low.1);
    Ok(())
}

/// How fast the kernels for long batches are, in products per second.
fn speed(b: &mut Bench, k: &Net, r: &mut Rng) -> Result<()> {
    let g = b.g;
    let nt = 512usize;
    let qwen = kernels::Kernels::load()?;
    for ty in QUANTS.into_iter().chain(MORE).filter(|t| *t != Ty::Iq3W) {
        for (rows, cols) in [(8192usize, 3072usize), (4096, 5120)] {
            let n = rows * ty.row_bytes(cols);
            let many = (96usize << 20).div_ceil(n);
            let raw = r.blocks(ty, rows * cols);
            let mut part = vec![0u8; n];
            kernels::pack(ty, cols, &raw, &mut part);
            let w = b.buf(n * many)?;
            for i in 0..many {
                g.write(w + (i * n) as u64, &part)?;
            }
            let x = r.vec(nt * cols, 1.0);
            let (q, s, m) = acts(b, k, &x)?;
            let y = b.buf(nt * rows * 4)?;
            let old = QUANTS.contains(&ty);
            let (blocks, rounds) = if old { kernels::long_grid(ty, rows, cols, nt) } else { (0, 0) };
            let run = |kind: usize, j: usize| {
                let w = w + (j % many * n) as u64;
                match kind {
                    0 => launch!(g, qwen.fmt[&ty].long(cols), [blocks, nt as u32 / 8, 1], w, q, s, m, y, rows as i32, cols as i32, rounds, rows as i32),
                    _ => launch!(g, &k.mm[&ty].long, kernels::net::long_grid(ty, rows, nt), w, q, s, m, y, rows as i32, cols as i32, nt as i32, rows as i32),
                }
            };
            let mut line = format!("{:<6} {rows:>5} x {cols:<5}", ty.tag());
            let mut first = vec![];
            for kind in if old { 0..2 } else { 1..2 } {
                let (mut best, mut j) = (0f64, 0);
                for _ in 0..4 {
                    let t0 = std::time::Instant::now();
                    for _ in 0..4 {
                        run(kind, j)?;
                        j += 1;
                    }
                    g.sync()?;
                    best = best.max((4 * nt * rows * cols) as f64 / t0.elapsed().as_secs_f64() / 1e12);
                }
                let v = g.read_vec(y, nt * rows)?;
                if first.is_empty() {
                    first = v;
                } else if compare(&v, &first).0 < 0.9999999 {
                    line += " WRONG";
                    b.bad += 1;
                }
                line += &format!("  {}: {best:>5.2}", ["one row", "two rows"][kind]);
            }
            println!("{line}  T products/s");
            b.keep.clear();
        }
    }
    Ok(())
}
