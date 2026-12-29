//! Every kind of layer of the engine's step on random weights, repeated. Every result is compared with the first one.
//! usage: moe-stress <seconds> [parts], parts: any of c (CPU load) h (host copies) n (missing experts) b (batches) f (fill VRAM)
use crate::check::Rng;
use cuda::{Event, Gpu, Pinned, Vram, launch};
use engine::Result;
use gguf::quant::QUANTS;
use kernels::Kernels;
use std::sync::atomic::{AtomicBool, Ordering::Relaxed};
use std::time::Instant;

pub fn run(g: &Gpu, k: &Kernels, seconds: f64, parts: &str) -> Result<bool> {
    let has = |c| parts.contains(c);
    let (n, ff, maxt) = (2048usize, 512usize, 128usize);
    let mut r = Rng::new(11);
    let mut fill = vec![];
    let v = |b: usize| Vram::new(b);
    let (x, nx, res) = (v(maxt * n * 4)?, v(maxt * n * 4)?, v(maxt * n * 4)?);
    g.write(x.p, &r.vec(maxt * n, 1.0))?;
    let ones = v(n * 4)?;
    g.write(ones.p, &vec![1f32; n])?;
    let router = v(257 * n * 4)?;
    g.write(router.p, &r.vec(257 * n, 0.05))?;
    let (q, s, m) = (v(maxt * n)?, v(maxt * n / 8)?, v(maxt * n / 8)?);
    let (hq, hs, hm) = (v(maxt * 4096)?, v(maxt * 512)?, v(maxt * 512)?);
    let (sq, ss, sm) = (v(maxt * 512)?, v(maxt * 64)?, v(maxt * 64)?);
    let (oq, os, om) = (v(maxt * n)?, v(maxt * n / 8)?, v(maxt * n / 8)?);
    let (d, ids, wt, zeros) = (v(maxt * 257 * 4)?, v(maxt * 8)?, v(maxt * 32)?, v(maxt)?);
    g.zero(zeros.p, maxt)?;
    let (moe, y) = (v(maxt * n * 4)?, v(maxt * n * 4)?);
    let mail = Pinned::new(4 << 20)?;
    unsafe { mail.slice_mut::<f32>(2 << 20, maxt * n) }.copy_from_slice(&r.vec(maxt * n, 0.1));
    // the two mixers: input rows, past, weights of the small tensors
    let (gx, ax) = (v(maxt * 12352 * 4)?, v(maxt * 9216 * 4)?);
    g.write(gx.p, &r.vec(maxt * 12352, 1.0))?;
    g.write(ax.p, &r.vec(maxt * 9216, 1.0))?;
    let (state, windows, conv) = (v(2 * 32 * 128 * 128 * 4)?, v(2 * WINDOW)?, v(4 * 8192 * 4)?);
    g.write(conv.p, &r.vec(4 * 8192, 0.5))?;
    let decay = v(32 * 4)?;
    g.write(decay.p, &[-0.1f32; 32])?;
    let (gq, gs, gm) = (v(maxt * 4096)?, v(maxt * 512)?, v(maxt * 512)?);
    let (aq, aqs, am) = (v(maxt * 4096)?, v(maxt * 512)?, v(maxt * 512)?);
    let (qq, qs) = (v(maxt * 4096)?, v(maxt * 256)?);
    let (kc, ks, vc, vs) = (v(2 * 1024 * 256)?, v(2 * 1024 * 16)?, v(2 * 1024 * 256)?, v(2 * 1024 * 16)?);
    let part = v(maxt * 16 * 258 * 4)?;
    // the norm for rows of 4096, which only the 9B uses
    let (wx, wsum, wn) = (v(maxt * 4096 * 4)?, v(maxt * 4096 * 4)?, v(maxt * 4096 * 4)?);
    g.write(wx.p, &r.vec(maxt * 4096, 1.0))?;
    let wones = v(4096 * 4)?;
    g.write(wones.p, &vec![1f32; 4096])?;
    let (wq, ws, wm) = (v(maxt * 4096)?, v(maxt * 512)?, v(maxt * 512)?);
    let (pq, ps, pm, pb) = (v(maxt * 4096)?, v(maxt * 512)?, v(maxt * 512)?, v(16)?);
    let ev = Event::new(false)?;
    // gate, up and down of one expert
    let packed = |r: &mut Rng, ty: gguf::Ty| -> Vec<u8> {
        let part = ty.row_bytes(n * ff);
        let raw = r.blocks(ty, 3 * n * ff);
        let mut o = vec![0u8; raw.len()];
        for i in 0..3 {
            kernels::pack(ty, if i < 2 { n } else { ff }, &raw[i * part..(i + 1) * part], &mut o[i * part..(i + 1) * part]);
        }
        o
    };
    // 256 experts of each format the model uses, a quarter of the entries missing
    let mut kinds = vec![];
    for ty in QUANTS.into_iter().filter(|t| ["iq2_s", "q3_k"].contains(&t.tag())) {
        let one = 3 * ty.row_bytes(n * ff);
        let w = v(256 * one)?;
        for e in 0..256 {
            g.write(w.p + (e * one) as u64, &packed(&mut r, ty))?;
        }
        let t: Vec<u64> = (0..256).map(|e| if has('n') && e % 4 == 1 { 0 } else { w.p + (e * one) as u64 }).collect();
        let table = v(2048)?;
        g.write(table.p, &t)?;
        kinds.push((ty, w, table));
    }
    let mut dense = vec![];
    for ty in QUANTS.into_iter().filter(|t| ["q4_k", "q5_k"].contains(&t.tag())) {
        let w = v(3 * ty.row_bytes(n * ff))?;
        g.write(w.p, &packed(&mut r, ty))?;
        let table = v(8)?;
        g.write(table.p, &[w.p])?;
        dense.push((ty, w, table));
    }
    if has('f') {
        while g.mem()?.0 > (600 + 64) << 20 {
            fill.push(v(64 << 20)?);
        }
    }
    println!("{} MiB of VRAM free, parts '{parts}'", g.mem()?.0 >> 20);
    let ((gb, gl), (db, dt)) = (kernels::gate_up_grid(ff), kernels::down_grid(n));
    let (vb, vl) = kernels::mm_grid(n, ff);
    let step = |ty: usize, dense_ty: usize, t: usize| -> Result<()> {
        let (tt, nt) = (t as u32, t * n);
        let (ty, _, table) = &kinds[ty];
        g.zero(state.p, 32 * 128 * 128 * 4)?;
        g.zero(windows.p, WINDOW)?;
        let next = windows.p + WINDOW as u64;
        let before = state.p + 32 * 128 * 128 * 4;
        launch!(g, &k.gdn_step, [32, 1, 1], gx.p, windows.p, next, conv.p, ones.p, decay.p, ones.p, state.p, state.p, before, gq.p, gs.p, gm.p, t as i32, 0i32, 1e-6f32)?;
        let key = ax.p + 8192 * 4;
        launch!(g, &k.attn_q, [16, tt, 1], ax.p, ones.p, ones.p, qq.p, qs.p, 16i32, 0i32, 9216i32, 1e-6f32)?;
        launch!(g, &k.attn_kv, [2, tt, 1], key, key + 2048, ones.p, ones.p, kc.p, ks.p, vc.p, vs.p, 2i32, 0i32, 1024i32, 9216i32, 1e-6f32)?;
        let (tile, wide) = k.tile(8, t, false);
        launch!(g, tile, [1, 2, tt.div_ceil(wide as u32)], qq.p, qs.p, kc.p, ks.p, vc.p, vs.p, part.p, tt as i32, 0i32, 1024i32, 1024i32, 0i32, 0u64)?;
        launch!(g, &k.attn_merge, [16, tt, 1], part.p, ax.p, aq.p, aqs.p, am.p, 16i32, 1i32, 9216i32)?;

        launch!(g, &k.mtp_in8, [2, tt, 1], x.p, x.p, x.p, ones.p, ones.p, pq.p, ps.p, pm.p, 1e-6f32)?;
        launch!(g, &k.best, [1, 1, 1], x.p, pb.p)?;
        g.copy(wsum.p, wx.p, t * 4096 * 4)?;
        launch!(g, &k.prep16, [tt, 1, 1], wsum.p, wx.p, 0u64, 257i32, 0u64, 0u64, wones.p, wn.p, 0u64, wq.p, ws.p, wm.p, 1e-6f32)?;

        g.copy(res.p, x.p, nt * 4)?;
        let host = if has('h') { mail.dev + (1 << 20) } else { 0 };
        launch!(g, &k.prep8, [tt, 1, 1], res.p, 0u64, 0u64, 257i32, 0u64, 0u64, ones.p, nx.p, host, q.p, s.p, m.p, 1e-6f32)?;
        launch!(g, &k.mm_f32, [65, tt, 1], router.p, nx.p, d.p, 257i32, n as i32)?;
        launch!(g, &k.topk, [tt, 1, 1], d.p, ids.p, wt.p, mail.dev, mail.dev + 1024, 257i32)?;
        ev.record()?;
        let f = &k.fmt[ty];
        launch!(g, &f.gate_up, [gb, tt * 8, 1], table.p, ids.p, q.p, s.p, m.p, hq.p, hs.p, hm.p, ff as i32, n as i32, gl, 8i32)?;
        launch!(g, &f.down, [db, tt, 1], table.p, ids.p, wt.p, hq.p, hs.p, hm.p, moe.p, ff as i32, n as i32, dt, (2 * ty.row_bytes(n * ff) / 4) as i32)?;
        let (dty, w, one) = &dense[dense_ty];
        let part = dty.row_bytes(n * ff) as u64;
        let f = &k.fmt[dty];
        let (mm, by) = f.mm(t);
        launch!(g, &f.gate_up, [gb, tt, 1], one.p, zeros.p, q.p, s.p, m.p, sq.p, ss.p, sm.p, ff as i32, n as i32, gl, 1i32)?;
        launch!(g, mm, [vb, by, 1], w.p + 2 * part, sq.p, ss.p, sm.p, y.p, n as i32, ff as i32, vl, n as i32)?;
        ev.wait()?;
        let extra = if has('h') { mail.dev + (2 << 20) } else { 0 };
        launch!(g, &k.prep8, [tt, 1, 1], res.p, y.p, d.p, 257i32, moe.p, extra, ones.p, nx.p, 0u64, oq.p, os.p, om.p, 1e-6f32)
    };
    let sizes: &[usize] = if has('b') { &[1, 2, 1, 2, 128] } else { &[1] };
    // every buffer of the step, in the order the kernels write them
    let all = |t: usize| -> Result<Vec<(&'static str, Vec<u32>)>> {
        let mut o = vec![];
        for (name, p, bytes) in [
            ("delta net state", state.p, 32 * 128 * 128 * 4),
            ("delta net state before", state.p + 32 * 128 * 128 * 4, 32 * 128 * 128 * 4),
            ("delta net window", windows.p + WINDOW as u64, WINDOW),
            ("prediction input", pq.p, t * 4096),
            ("prediction scales", ps.p, t * 512),
            ("prediction best", pb.p, 16),
            ("delta net", gq.p, t * 4096),
            ("delta net scales", gs.p, t * 512),
            ("attention", aq.p, t * 4096),
            ("attention scales", aqs.p, t * 512),
            ("wide sum", wsum.p, t * 4096 * 4),
            ("wide int8", wq.p, t * 4096),
            ("int8 x", q.p, t * n),
            ("router", d.p, t * 257 * 4),
            ("ids", ids.p, t * 8),
            ("weights", wt.p, t * 32),
            ("down", moe.p, t * n * 4),
            ("shared gate_up", sq.p, t * ff),
            ("shared down", y.p, t * n * 4),
            ("next int8 x", oq.p, t * n),
            ("result", res.p, t * n * 4),
        ] {
            let mut v = vec![0u32; bytes / 4];
            g.read(&mut v, p)?;
            o.push((name, v));
        }
        Ok(o)
    };
    let mut want = vec![];
    for ty in 0..2 {
        for dt in 0..2 {
            for &t in sizes {
                step(ty, dt, t)?;
                let first = all(t)?;
                let floats = first.iter().filter(|b| ["result", "delta net state", "delta net scales", "attention scales"].contains(&b.0));
                if floats.flat_map(|b| &b.1).any(|&v| !f32::from_bits(v).is_finite()) {
                    return Err("the test data gives values that are not finite".into());
                }
                want.push(first);
            }
        }
    }
    let stop = AtomicBool::new(false);
    let (mut steps, mut bad) = (0u64, 0u64);
    std::thread::scope(|sc| -> Result<()> {
        if has('c') {
            for _ in 0..3 {
                sc.spawn(|| {
                    let mut v = vec![1f32; 16 << 20];
                    while !stop.load(Relaxed) {
                        v.iter_mut().for_each(|x| *x = x.mul_add(0.999, 0.001));
                    }
                    std::hint::black_box(&v);
                });
            }
        }
        let t0 = Instant::now();
        while t0.elapsed().as_secs_f64() < seconds && bad == 0 {
            let mut at = 0;
            for (ty, kind) in kinds.iter().enumerate().take(2) {
                for dt in 0..2 {
                    for &t in sizes {
                        for _ in 0..if t == 1 { 20 } else { 2 } {
                            step(ty, dt, t)?;
                            steps += 1;
                        }
                        for ((name, got), (_, want)) in all(t)?.iter().zip(&want[at]) {
                            let w: Vec<usize> = (0..got.len()).filter(|&i| got[i] != want[i]).collect();
                            if !w.is_empty() {
                                println!("WRONG after {steps} steps, {}, {t} tokens: {name} {} of {} values, from {} to {}", kind.0.tag(), w.len(), got.len(), w[0], w[w.len() - 1]);
                                for &i in w.iter().take(4) {
                                    println!("    [{i}] {:08x} ({:e}) instead of {:08x} ({:e})", got[i], f32::from_bits(got[i]), want[i], f32::from_bits(want[i]));
                                }
                                bad += 1;
                            }
                        }
                        at += 1;
                    }
                }
            }
        }
        stop.store(true, Relaxed);
        Ok(())
    })?;
    println!("{steps} steps, {bad} wrong");
    Ok(bad == 0)
}

/// Bytes of a delta net's window.
const WINDOW: usize = kernels::KEPT_ROWS * kernels::KEPT * 4;
