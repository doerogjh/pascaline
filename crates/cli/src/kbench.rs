//! `kernel-bench`: weight throughput of the matrix kernels on data far larger than the GPU's caches.
//! Every result is compared with the first one, so this is also a stability test under full load.
use crate::check::Rng;
use cuda::{Event, Gpu, Pinned, Stream, Vram, launch, launch_on};
use engine::Result;
use gguf::quant::QUANTS;
use kernels::Kernels;
use std::time::Instant;

/// Attention over a long past: microseconds per token, for the segments it can be cut into.
fn attention(g: &Gpu, k: &Kernels) -> Result<bool> {
    let (heads, kv, d, ctx) = (16usize, 2usize, 256usize, 32768usize);
    let mut r = Rng::new(5);
    let v = |bytes: usize| -> Result<Vram> { let m = Vram::new(bytes)?; Ok(m) };
    let (kc, vc, ks, vs) = (v(kv * ctx * d)?, v(kv * ctx * d)?, v(kv * ctx * 16)?, v(kv * ctx * 16)?);
    let some: Vec<u32> = (0..1 << 18).map(|_| r.u() as u32 & 0x7f7f7f7f).collect();
    for p in [kc.p, vc.p] {
        for at in (0..kv * ctx * d).step_by(1 << 20) {
            g.write(p + at as u64, &some)?;
        }
    }
    for p in [ks.p, vs.p] {
        g.write(p, &vec![0.01f32; kv * ctx * 4])?;
    }
    let (q, qs, part) = (v(96 * heads * d)?, v(96 * heads * 16)?, v(96 * heads * 16 * 258 * 4)?);
    g.write(q.p, &some[..96 * heads * d / 4])?;
    g.write(qs.p, &vec![0.01f32; 96 * heads * 4])?;
    for (t, past) in [(96usize, 6144usize), (96, 12288), (96, 28672), (1, 12288), (2, 12288), (1, 28672)] {
        let (tile, wide) = k.tile(heads / kv, t, false);
        let mut l = format!("{t:>3} tokens after {past:>5}: ");
        for segs in [1usize, 2, 3, 4, 6, 8, 12, 16] {
            let seg = past.div_ceil(segs).next_multiple_of(256);
            let mut n = 0;
            g.sync()?;
            let t0 = Instant::now();
            while t0.elapsed().as_secs_f64() < 0.05 {
                for _ in 0..4 {
                    launch!(g, tile, [past.div_ceil(seg) as u32, kv as u32, t.div_ceil(wide) as u32], q.p, qs.p, kc.p, ks.p, vc.p, vs.p, part.p, t as i32, (past - t) as i32, ctx as i32, seg as i32, 0i32, 0u64)?;
                }
                g.sync()?;
                n += 4;
            }
            l += &format!("  {segs}: {:.1}", t0.elapsed().as_secs_f64() * 1e6 / (n * t) as f64);
        }
        println!("{l}");
    }
    Ok(true)
}

/// The expert half of a layer as a step runs it, with parts of it changed: microseconds per layer.
fn layer(g: &Gpu, k: &Kernels) -> Result<bool> {
    const GIB: usize = 1 << 30;
    const LAYERS: usize = 40;
    let mut r = Rng::new(4);
    let w = Vram::new(7 * GIB)?;
    g.zero(w.p, 7 * GIB)?;
    let v = |n: usize| -> Result<Vram> {
        let m = Vram::new(n)?;
        g.zero(m.p, n)?;
        Ok(m)
    };
    let (x, n, norm, router) = (v(4 * 8192)?, v(4 * 8192)?, v(8192)?, v(LAYERS * 257 * 8192)?);
    g.write(x.p, &r.vec(8192, 1.0))?;
    g.write(norm.p, &vec![1f32; 2048])?;
    g.write(router.p, &r.vec(LAYERS * 257 * 2048, 0.02))?;
    let (q, s, m, hq, hs, hm) = (v(1 << 16)?, v(1 << 16)?, v(1 << 16)?, v(1 << 18)?, v(1 << 18)?, v(1 << 18)?);
    let (sq, ss, sm) = (v(1 << 16)?, v(1 << 16)?, v(1 << 16)?);
    let (logits, ids, wt, zeros, moe, y, table) = (v(1 << 14)?, v(256)?, v(1024)?, v(256)?, v(1 << 16)?, v(1 << 16)?, v(LAYERS * 2048)?);
    let shared_table = v(LAYERS * 8)?;
    g.write(shared_table.p, &(0..LAYERS).map(|l| w.p + (6 * GIB + l * (4 << 20)) as u64).collect::<Vec<_>>())?;
    let host = Pinned::new(1 << 16)?;
    let (routed, half, joined) = (Event::new(false)?, Event::new(false)?, Event::new(false)?);
    let side = Stream::new(g)?;
    let marks: Vec<Event> = (0..4 * LAYERS).map(|_| Event::new(true)).collect::<Result<_>>()?;
    for ty in [gguf::Ty::Q3K, gguf::Ty::Iq2S] {
        let (f, sf, one) = (&k.fmt[&ty], &k.fmt[&gguf::Ty::Q4K], 1536 * ty.row_bytes(2048));
        let all = 6 * GIB / one;
        let t: Vec<u64> = (0..LAYERS * 256).map(|_| w.p + (r.u() as usize % all * one) as u64).collect();
        g.write(table.p, &t)?;
        for tokens in [1u32, 2] {
            println!("{} experts, Q4_K shared expert, {tokens} tokens", ty.tag());
            // what is left out or done differently
            for (what, prep, route, far, event, chosen, shared, beside, wait, mark) in [
                ("experts, shared one with the same code", false, false, false, false, true, 2, 0, false, false),
                ("shared one alone with the same code", false, false, false, false, false, 2, 0, false, false),
                ("experts, one block of other code", false, false, false, false, true, 3, 0, false, false),
                ("one block of other code", false, false, false, false, false, 3, 0, false, false),
                ("experts, one block of the same code", false, false, false, false, true, 4, 0, false, false),
                ("one block of the same code", false, false, false, false, false, 4, 0, false, false),
                ("all of it, always the same address", true, true, true, true, true, 1, 0, false, false),
                ("experts, always the same address", false, false, false, false, true, 0, 0, false, false),
                ("router, always the same address", false, true, true, true, false, 0, 0, false, false),
                ("norm, experts", true, false, false, false, true, 0, 0, false, false),
                ("norm, experts, always the same address", true, false, false, false, true, 0, 0, false, false),
                ("router, experts", false, true, true, true, true, 0, 0, false, false),
                ("experts, shared", false, false, false, false, true, 1, 0, false, false),
                ("experts, shared, always the same address", false, false, false, false, true, 1, 0, false, false),
                ("one copy of 4 bytes, router and choice", false, true, true, false, false, 0, 0, false, false),
                ("shared expert, always the same address", false, false, false, false, false, 1, 0, false, false),
                ("norm twice", true, false, false, false, false, 0, 9, false, false),
                ("all of it", true, true, true, true, true, 1, 0, false, false),
                ("ids stay on the GPU", true, true, false, true, true, 1, 0, false, false),
                ("no event", true, true, true, false, true, 1, 0, false, false),
                ("neither", true, true, false, false, true, 1, 0, false, false),
                ("CPU looks at the ids of every layer", true, true, true, true, true, 1, 0, true, false),
                ("the same with timing marks", true, true, true, true, true, 1, 0, true, true),
                ("shared expert beside the router", true, true, true, true, true, 0, 1, false, false),
                ("the same, CPU looks", true, true, true, true, true, 0, 1, true, false),
                ("only norm", true, false, false, false, false, 0, 0, false, false),
                ("only router and choice", false, true, true, false, false, 0, 0, false, false),
                ("only the chosen experts", false, false, false, false, true, 0, 0, false, false),
                ("only the shared expert", false, false, false, false, false, 1, 0, false, false),
            ] {
                let (copy, same) = (what.starts_with("one copy"), what.ends_with("same address"));
                let mut best = f64::MAX;
                for _ in 0..12 {
                    g.sync()?;
                    let t0 = Instant::now();
                    for l in 0..LAYERS {
                        let at = table.p + if same { 0 } else { (l * 2048) as u64 };
                        let sw = w.p + (6 * GIB + if same { 0 } else { l * (4 << 20) }) as u64;
                        let sd = sw + (2 << 20);
                        if copy { g.write_async(zeros.p + 64, &host, 1 << 15, 4)?; }
                        if mark { marks[4 * l].record()?; }
                        if prep {
                            launch!(g, &k.prep8, [tokens, 1, 1], x.p, 0u64, 0u64, 257i32, 0u64, 0u64, norm.p, n.p, host.dev, q.p, s.p, m.p, 1e-6f32)?;
                        }
                        let (sb, sl) = kernels::gate_up_grid(512);
                        // the shared expert has its own table, as in the engine
                        let st = shared_table.p + if same { 0 } else { (l * 8) as u64 };
                        if beside == 9 {
                            launch!(g, &k.prep8, [tokens, 1, 1], x.p, 0u64, 0u64, 257i32, 0u64, 0u64, norm.p, n.p, host.dev, q.p, s.p, m.p, 1e-6f32)?;
                        }
                        let (db, dl) = kernels::mm_grid(2048, 512);
                        // the shared expert's address comes through a table with one entry
                        if beside == 1 {
                            half.record()?;
                            side.after(&half)?;
                            launch_on!(g, &side, &sf.gate_up, [sb, tokens, 1], st, zeros.p, q.p, s.p, m.p, sq.p, ss.p, sm.p, 512i32, 2048i32, sl, 1i32)?;
                            launch_on!(g, &side, if tokens == 1 { &sf.mm1 } else { &sf.mm2 }, [db, 1, 1], sd, sq.p, ss.p, sm.p, y.p, 2048i32, 512i32, dl, 2048i32)?;
                            side.record(&joined)?;
                        }
                        if route {
                            let (hi, hw) = if far { (host.dev + 32768 + 1024, host.dev + 32768 + 2048) } else { (ids.p + 128, wt.p + 512) };
                            launch!(g, &k.mm_f32, [65, tokens, 1], router.p + if same { 0 } else { (l * 257 * 8192) as u64 }, n.p, logits.p, 257i32, 2048i32)?;
                            launch!(g, &k.topk, [tokens, 1, 1], logits.p, ids.p, wt.p, hi, hw, 257i32)?;
                        }
                        if event { routed.record()?; }
                        if mark { marks[4 * l + 1].record()?; }
                        if chosen {
                            launch!(g, &f.gate_up, [sb, tokens * 8, 1], at, ids.p, q.p, s.p, m.p, hq.p, hs.p, hm.p, 512i32, 2048i32, sl, 8i32)?;
                            launch!(g, &f.down, [64, tokens, 1], at, ids.p, wt.p, hq.p, hs.p, hm.p, moe.p, 512i32, 2048i32, 1i32, (2 * one / 3 / 4) as i32)?;
                        }
                        if mark { marks[4 * l + 2].record()?; }
                        if shared == 1 {
                            launch!(g, &sf.gate_up, [sb, tokens, 1], st, zeros.p, q.p, s.p, m.p, sq.p, ss.p, sm.p, 512i32, 2048i32, sl, 1i32)?;
                            launch!(g, if tokens == 1 { &sf.mm1 } else { &sf.mm2 }, [db, 1, 1], sd, sq.p, ss.p, sm.p, y.p, 2048i32, 512i32, dl, 2048i32)?;
                        }
                        if shared == 2 {
                            launch!(g, &f.gate_up, [sb, tokens, 1], st, zeros.p, q.p, s.p, m.p, sq.p, ss.p, sm.p, 512i32, 2048i32, sl, 1i32)?;
                            launch!(g, &f.down, [8, tokens, 1], st, zeros.p, wt.p, sq.p, ss.p, sm.p, y.p, 512i32, 2048i32, 1i32, (2 * one / 3 / 4) as i32)?;
                        }
                        if shared >= 3 {
                            let e = if shared == 3 { sf } else { f };
                            launch!(g, &e.gate_up, [1, 1, 1], st, zeros.p, q.p, s.p, m.p, sq.p, ss.p, sm.p, 512i32, 2048i32, sl, 1i32)?;
                        }
                        if beside == 1 { g.after(&joined)?; }
                        if mark { marks[4 * l + 3].record()?; }
                        if wait { routed.wait()?; }
                    }
                    g.sync()?;
                    best = best.min(t0.elapsed().as_secs_f64() / LAYERS as f64);
                }
                let mut parts = String::new();
                if mark {
                    for (i, p) in ["norm and router", "experts", "shared"].iter().enumerate() {
                        let mut a = 0.0;
                        for l in 0..LAYERS { a += marks[4 * l + i + 1].ms_since(&marks[4 * l + i])? * 1e3; }
                        parts += &format!("  {p} {:.1}", a / LAYERS as f32);
                    }
                }
                println!("  {what:<40} {:>6.1} us{parts}", best * 1e6);
            }
        }
    }
    Ok(true)
}

/// The experts of one token when they lie scattered over more and more VRAM.
fn spread(g: &Gpu, k: &Kernels) -> Result<bool> {
    const GIB: usize = 1 << 30;
    let ty = gguf::Ty::Q3K;
    let one = 1536 * ty.row_bytes(2048);
    let w = Vram::new(8 * GIB + GIB / 2)?;
    g.zero(w.p, 8 * GIB + GIB / 2)?;
    let (q, s, m) = (Vram::new(1 << 16)?, Vram::new(1 << 16)?, Vram::new(1 << 16)?);
    for v in [&q, &s, &m] {
        g.zero(v.p, 1 << 16)?;
    }
    let (y, hq, hs, hm) = (Vram::new(1 << 20)?, Vram::new(1 << 18)?, Vram::new(1 << 18)?, Vram::new(1 << 18)?);
    let f = &k.fmt[&ty];
    let (ids, wt, table) = (Vram::new(256)?, Vram::new(1024)?, Vram::new(400 * 2048)?);
    g.write(ids.p, &(0..=255u8).collect::<Vec<_>>())?;
    g.write(wt.p, &[0.1f32; 256])?;
    let mut r = Rng::new(9);
    for (mib, scattered) in [(512usize, true), (1024, true), (1536, true), (2048, true), (3072, true), (4096, true), (6144, true), (8192, true), (8192, false)] {
        let n = (mib << 20) / one;
        let t: Vec<u64> = (0..400 * 256usize).map(|i| w.p + ((if scattered { r.u() as usize } else { i / 256 * 16 + i % 256 }) % n * one) as u64).collect();
        g.write(table.p, &t)?;
        let mut l = format!("{mib:>5} MiB, {}:", if scattered { "scattered " } else { "one by one" });
        for tokens in [1usize, 2] {
            for what in 0..3 {
                let mut best = f64::MAX;
                for _ in 0..5 {
                    g.sync()?;
                    let t0 = Instant::now();
                    for i in 0..400usize {
                        let at = table.p + (i * 2048) as u64;
                        if what != 1 {
                            launch!(g, &f.gate_up, [8, tokens as u32 * 8, 1], at, ids.p, q.p, s.p, m.p, hq.p, hs.p, hm.p, 512i32, 2048i32, 1i32, 8i32)?;
                        }
                        if what != 0 {
                            launch!(g, &f.down, [64, tokens as u32, 1], at, ids.p, wt.p, hq.p, hs.p, hm.p, y.p, 512i32, 2048i32, 1i32, (2 * one / 3 / 4) as i32)?;
                        }
                    }
                    g.sync()?;
                    best = best.min(t0.elapsed().as_secs_f64() / 400.0);
                }
                l += &format!("  {} {:>5.1} us", ["gate+up", "down", "both"][what], best * 1e6);
            }
            l += if tokens == 1 { "  |  2 tokens:" } else { "" };
        }
        println!("{l}");
    }
    Ok(true)
}

/// The matrices of one layer at their real size, one launch after the other as in a step: microseconds per launch, and the
/// share of 290 GB/s that this is.
fn small(g: &Gpu, k: &Kernels) -> Result<bool> {
    use gguf::Ty;
    let w = Vram::new(1536 << 20)?; // far larger than the caches, every launch reads another part
    let some: Vec<u32> = (0..1 << 18).map(|i: u32| i.wrapping_mul(2654435761) & 0x3f3f3f3f).collect();
    for at in (0..1536usize << 20).step_by(1 << 20) {
        g.write(w.p + at as u64, &some)?;
    }
    let (q, s, m) = (Vram::new(1 << 16)?, Vram::new(1 << 16)?, Vram::new(1 << 16)?);
    g.write(q.p, &some[..1 << 14])?;
    g.write(s.p, &vec![0.001f32; 1 << 14])?;
    g.write(m.p, &vec![0i16; 1 << 15])?;
    let (y, hq, hs, hm) = (Vram::new(8 << 20)?, Vram::new(1 << 18)?, Vram::new(1 << 18)?, Vram::new(1 << 18)?);
    let time = |what: String, bytes: usize, go: &dyn Fn(usize) -> Result<()>| -> Result<()> {
        let mut best = f64::MAX;
        for _ in 0..5 {
            g.sync()?;
            let t0 = Instant::now();
            for i in 0..400 {
                go(i)?;
            }
            g.sync()?;
            best = best.min(t0.elapsed().as_secs_f64() / 400.0);
        }
        println!("{what:<58} {:>8.0} KB {:>7.1} us {:>5.0} GB/s, {:>3.0}%", bytes as f64 / 1e3, best * 1e6, bytes as f64 / best / 1e9, bytes as f64 / best / 2.9e9);
        Ok(())
    };
    time("nothing: one block that writes 32 values".into(), 128, &|_| launch!(g, &k.quantize, [1, 1, 1], y.p, q.p, s.p, m.p, 1i32))?;
    for ty in [Ty::Q3K, Ty::Iq2S, Ty::Iq3Xxs] {
        let f = &k.fmt[&ty];
        let one = 1536 * ty.row_bytes(2048);
        // a table with other experts for every launch
        let n = (1536 << 20) / one;
        let table = Vram::new(400 * 2048)?;
        let t: Vec<u64> = (0..400 * 256usize).map(|i| w.p + ((i / 256 * 16 + i % 256) % n * one) as u64).collect();
        g.write(table.p, &t)?;
        let ids = Vram::new(256)?;
        g.write(ids.p, &(0..=255u8).collect::<Vec<_>>())?;
        let wt = Vram::new(1024)?;
        g.write(wt.p, &[0.1f32; 256])?;
        for tokens in [1usize, 2, 4] {
            for ls in 0..=2i32 {
                time(format!("{} gate+up of 8 experts, {tokens} tokens, columns in {}", ty.tag(), 1 << ls), tokens * 8 * one / 3 * 2, &|i| {
                    launch!(g, &f.gate_up, [(16u32 << ls) / 4, tokens as u32 * 8, 1], table.p + (i * 2048) as u64, ids.p, q.p, s.p, m.p, hq.p, hs.p, hm.p, 512i32, 2048i32, ls, 8i32)
                })?;
            }
            for dt in [1i32, 2, 4] {
                time(format!("{} down of 8 experts, {tokens} tokens, {dt} tiles a block", ty.tag()), tokens * 8 * one / 3, &|i| {
                    launch!(g, &f.down, [64 / dt as u32, tokens as u32, 1], table.p + (i * 2048) as u64, ids.p, wt.p, hq.p, hs.p, hm.p, y.p, 512i32, 2048i32, dt, (2 * one / 3 / 4) as i32)
                })?;
            }
        }
        for (what, rows, cols) in [("delta net in", 12288usize + 64, 2048usize), ("delta net out", 2048, 4096), ("attention out", 2048, 4096), ("shared down", 2048, 512)] {
            for tokens in [1usize, 2] {
                let rows = rows.next_multiple_of(32);
                let ((bx, best), nb) = (kernels::mm_grid(rows, cols), cols / 256);
                let _ = bx;
                let bytes = rows * ty.row_bytes(cols);
                for ls in 0..=3i32 {
                    if nb % (1 << ls) != 0 {
                        continue;
                    }
                    let b = ((rows / 32) << ls).div_ceil(8) as u32;
                    time(format!("{} {what} {rows} x {cols}, {tokens} tokens, in {}{}", ty.tag(), 1 << ls, if ls == best { " (now)" } else { "" }), bytes, &|i| {
                        launch!(g, if tokens == 1 { &f.mm1 } else { &f.mm2 }, [b, 1, 1], w.p + (i * bytes % (1400 << 20) / 4096 * 4096) as u64, q.p, s.p, m.p, y.p, rows as i32, cols as i32, ls, rows as i32)
                    })?;
                }
            }
        }
    }
    Ok(true)
}

/// The kernels of long batches: `mm8`, which short ones use, against `mm_long`, and the experts, for the tiles that a block does.
fn long(g: &Gpu, k: &Kernels) -> Result<bool> {
    const MIB: usize = 1 << 20;
    let mut r = Rng::new(3);
    let mut ok = true;
    for ty in [gguf::Ty::Q3K, gguf::Ty::Q4K, gguf::Ty::Q5K, gguf::Ty::Iq2S, gguf::Ty::Iq3Xxs] {
        for (rows, cols) in [(12352usize, 2048usize), (2048, 4096), (2048, 512), (12288, 4096), (4096, 12288)] {
            let n = rows * ty.row_bytes(cols);
            let (raw, w) = (r.blocks(ty, rows * cols), Vram::new((64 * MIB / n).max(1) * n)?);
            let mut part = vec![0u8; n];
            kernels::pack(ty, cols, &raw, &mut part);
            let many = w.bytes / n;
            for i in 0..many {
                g.write(w.p + (i * n) as u64, &part)?;
            }
            let nt = 256;
            let (x, q, s, m) = (Vram::new(nt * cols * 4)?, Vram::new(nt * cols)?, Vram::new(nt * cols / 8)?, Vram::new(nt * cols / 8)?);
            g.write(x.p, &r.vec(nt * cols, 1.0))?;
            launch!(g, &k.quantize, [(nt * cols / 256) as u32, 1, 1], x.p, q.p, s.p, m.p, (nt * cols / 32) as i32)?;
            let y = Vram::new(nt * rows * 4)?;
            let f = &k.fmt[&ty];
            let (mut line, mut first) = (format!("{:<8} {rows:>5} x {cols:<5}", ty.tag()), vec![]);
            let blocks = rows.div_ceil(8 * kernels::TILE);
            let kinds: Vec<usize> = [0, 1, 2, 4, 8].into_iter().filter(|&r| r < 2 || cols <= 2048 && r <= blocks).collect();
            let run = |i: usize, j: usize| {
                let (w, (bx, ls), rounds) = (w.p + (j % many * n) as u64, kernels::mm_grid(rows, cols), kinds[i]);
                if rounds == 0 {
                    launch!(g, &f.mm8, [bx, nt as u32 / 8, 1], w, q.p, s.p, m.p, y.p, rows as i32, cols as i32, ls, rows as i32)
                } else {
                    launch!(g, f.long(cols), [blocks.div_ceil(rounds) as u32, nt as u32 / 8, 1], w, q.p, s.p, m.p, y.p, rows as i32, cols as i32, rounds as i32, rows as i32)
                }
            };
            let time = |i: usize, s: f64| -> Result<f64> {
                let (mut j, t0) = (0, Instant::now());
                while t0.elapsed().as_secs_f64() < s {
                    for _ in 0..4 {
                        run(i, j)?;
                        j += 1;
                    }
                    g.sync()?;
                }
                Ok((j * nt * rows * cols) as f64 / t0.elapsed().as_secs_f64() / 1e12)
            };
            for (i, kind) in kinds.iter().enumerate() {
                g.zero(y.p, y.bytes)?;
                run(i, 0)?;
                let v: Vec<f32> = g.read_vec(y.p, nt * rows)?;
                if i == 0 {
                    first = v;
                } else {
                    let top = first.iter().fold(0f32, |a, v| a.max(v.abs()));
                    let far = first.iter().zip(&v).fold(0f32, |a, (x, y)| a.max((x - y).abs()));
                    if far > top * 1e-5 {
                        ok = false;
                        line += &format!(" WRONG {kind}");
                    }
                }
            }
            // the clock rises for a while after a pause; then everything in turn
            time(0, 0.3)?;
            let mut all = vec![vec![]; kinds.len()];
            for _ in 0..3 {
                for (i, a) in all.iter_mut().enumerate() {
                    a.push(time(i, 0.04)?);
                }
            }
            for (a, k) in all.iter_mut().zip(&kinds) {
                a.sort_by(f64::total_cmp);
                line += &format!(" | {} {:.2} T", if *k == 0 { "mm8".to_string() } else { format!("{k} times") }, a[1]);
            }
            println!("{line}");
        }
        // the experts: 1536 rows of gate and up, 2048 rows of down
        let (n, ff, one) = (2048usize, 512usize, 1536 * ty.row_bytes(2048));
        let many = 40;
        let w = Vram::new(many * one)?;
        let raw = r.blocks(ty, 1536 * 2048);
        let mut part = vec![0u8; one];
        kernels::pack(ty, n, &raw[..one / 3 * 2], &mut part[..one / 3 * 2]);
        kernels::pack(ty, ff, &raw[one / 3 * 2..], &mut part[one / 3 * 2..]);
        for i in 0..many {
            g.write(w.p + (i * one) as u64, &part)?;
        }
        let f = &k.fmt[&ty];
        for (z, nt) in [(0usize, 8usize), (1, 4)] {
            let t = 128;
            let v = |b: usize| Vram::new(b);
            let (x, q, s, m) = (v(t * n * 4)?, v(t * n)?, v(t * n / 8)?, v(t * n / 8)?);
            g.write(x.p, &r.vec(t * n, 1.0))?;
            launch!(g, &k.quantize, [(t * n / 256) as u32, 1, 1], x.p, q.p, s.p, m.p, (t * n / 32) as i32)?;
            let groups: Vec<kernels::Group> = (0..t * 8 / nt).map(|i| kernels::Group { expert: w.p + (i % many * one) as u64, lookup: std::array::from_fn(|j| (i * nt + j.min(nt - 1)) as u16) }).collect();
            let gp = v(groups.len() * std::mem::size_of::<kernels::Group>())?;
            g.write(gp.p, &groups)?;
            let (c, start) = (groups.len() as u32, (one / 3 * 2 / 4) as i32);
            let (hq, hs, hm, y) = (v(t * 8 * ff)?, v(t * ff)?, v(t * ff)?, v(t * 8 * n * 4)?);
            let mut line = format!("{:<8} experts, {nt} tokens ", ty.tag());
            let mut first = vec![];
            for rounds in [1usize, 2, 4, 8] {
                let up = || launch!(g, &f.gate_up_n[z], [(4 / rounds.min(4)) as u32, c, 1], gp.p, q.p, s.p, m.p, hq.p, hs.p, hm.p, ff as i32, n as i32, rounds.min(4) as i32, 3i32);
                let down = || launch!(g, &f.down_n[z], [(8 / rounds) as u32, c, 1], gp.p, hq.p, hs.p, hm.p, y.p, ff as i32, n as i32, start, rounds as i32);
                g.zero(y.p, y.bytes)?;
                up()?;
                down()?;
                let v = g.read_vec(y.p, t * 8 * n)?;
                if first.is_empty() {
                    first = v;
                } else if first != v {
                    ok = false;
                    line += " WRONG";
                }
                let t0 = Instant::now();
                while t0.elapsed().as_secs_f64() < 0.2 {
                    up()?;
                    g.sync()?;
                }
                for (name, rows, cols, go) in [("gate+up", 2 * ff, n, &up as &dyn Fn() -> Result<()>), ("down", n, ff, &down)] {
                    let (mut j, t0) = (0, Instant::now());
                    while t0.elapsed().as_secs_f64() < 0.06 {
                        for _ in 0..8 { go()?; }
                        j += 8;
                        g.sync()?;
                    }
                    line += &format!(" | {} times {name} {:.2} T", if name == "down" { rounds } else { rounds.min(4) }, (j * t * 8 * rows * cols) as f64 / t0.elapsed().as_secs_f64() / 1e12);
                }
            }
            println!("{line}");
        }
    }
    Ok(ok)
}

pub fn run(g: &Gpu, k: &Kernels, only: Option<&str>) -> Result<bool> {
    if only == Some("attention") {
        return attention(g, k);
    }
    if only == Some("layer") {
        return layer(g, k);
    }
    if only == Some("spread") {
        return spread(g, k);
    }
    if only == Some("long") {
        return long(g, k);
    }
    if only == Some("small") {
        return small(g, k);
    }
    const MIB: usize = 1 << 20;
    let (cols, seconds) = (2048usize, 0.25);
    let mut r = Rng::new(3);
    let nt = 128;
    let x = Vram::new(nt * cols * 4)?;
    g.write(x.p, &r.vec(nt * cols, 1.0))?;
    let (q, s, m) = (Vram::new(nt * cols)?, Vram::new(nt * cols / 8)?, Vram::new(nt * cols / 8)?);
    launch!(g, &k.quantize, [(nt * cols / 256) as u32, 1, 1], x.p, q.p, s.p, m.p, (nt * cols / 32) as i32)?;
    let w = Vram::new(192 * MIB)?;
    let mut ok = true;
    println!("{:<10} {:>18} {:>18} {:>18} {:>18} {:>18}", "format", "1 token", "2 tokens", "8 tokens", "experts gate+up", "experts down");
    for ty in QUANTS.into_iter().filter(|t| only.is_none_or(|o| o == t.tag())) {
        let rb = ty.row_bytes(cols);
        let rows = 192 * MIB / rb / 1536 * 1536;
        // 8 MiB of random blocks, repeated: generating more would take longer than the test
        let raw = r.blocks(ty, 8 * MIB / rb / kernels::TILE * kernels::TILE * cols);
        let n = rows * rb;
        let fill = |cols: usize| -> Result<()> {
            let mut part = vec![0u8; raw.len()];
            kernels::pack(ty, cols, &raw, &mut part);
            for at in (0..n).step_by(part.len()) {
                g.write(w.p + at as u64, &part[..part.len().min(n - at)])?;
            }
            Ok(())
        };
        fill(cols)?;
        let y = Vram::new(8 * rows * 4)?;
        let one = 1536 * rb;
        let experts = (rows / 1536).min(256);
        let table = Vram::new(2048)?;
        let mut t: Vec<u64> = (0..256).map(|e| w.p + ((e % experts) * one) as u64).collect();
        t[7] = 0;
        g.write(table.p, &t)?;
        let ids: Vec<u8> = (0..nt * 8).map(|i| ((i * 101) % experts) as u8).collect();
        let (idp, wt) = (Vram::new(nt * 8)?, Vram::new(nt * 32)?);
        g.write(idp.p, &ids)?;
        g.write(wt.p, &vec![0.125f32; nt * 8])?;
        let (hq, hs, hm) = (Vram::new(nt * 4096)?, Vram::new(nt * 512)?, Vram::new(nt * 512)?);
        let ey = Vram::new(nt * cols * 4)?;
        let f = &k.fmt[&ty];
        let ((bx, ls), (gb, gl), (db, dt)) = (kernels::mm_grid(rows, cols), kernels::gate_up_grid(512), kernels::down_grid(cols));
        let mut cell = |what: usize| -> Result<String> {
            let (bytes, tokens, out, len) = match what {
                0 => (n, 1, y.p, rows),
                1 => (n, 2, y.p, 2 * rows),
                2 => (n, 8, y.p, 8 * rows),
                3 => (nt * 8 * one / 3 * 2, 1, hq.p, nt * 1024),
                _ => (nt * 8 * one / 3, 1, ey.p, nt * cols),
            };
            let go = || match what {
                0 => launch!(g, &f.mm1, [bx, 1, 1], w.p, q.p, s.p, m.p, y.p, rows as i32, cols as i32, ls, rows as i32),
                1 => launch!(g, &f.mm2, [bx, 1, 1], w.p, q.p, s.p, m.p, y.p, rows as i32, cols as i32, ls, rows as i32),
                2 => launch!(g, &f.mm8, [bx, 1, 1], w.p, q.p, s.p, m.p, y.p, rows as i32, cols as i32, ls, rows as i32),
                3 => launch!(g, &f.gate_up, [gb, nt as u32 * 8, 1], table.p, idp.p, q.p, s.p, m.p, hq.p, hs.p, hm.p, 512i32, cols as i32, gl, 8i32),
                _ => launch!(g, &f.down, [db, nt as u32, 1], table.p, idp.p, wt.p, hq.p, hs.p, hm.p, ey.p, 512i32, cols as i32, dt, (2 * one / 3 / 4) as i32),
            };
            go()?;
            let read = || -> Result<Vec<u32>> {
                let mut v = vec![0u32; len];
                g.read(&mut v, out)?;
                Ok(v)
            };
            let first = read()?;
            // int8 results have their scales elsewhere
            let floats = if what == 3 { g.read_vec(hs.p, nt * 128)? } else { first.iter().map(|&v| f32::from_bits(v)).collect() };
            let (mut n, t0) = (0, Instant::now());
            while t0.elapsed().as_secs_f64() < seconds {
                for _ in 0..4 {
                    go()?;
                }
                g.sync().map_err(|e| format!("{} kernel {what}: {e}", ty.tag()))?;
                n += 4;
            }
            let s = t0.elapsed().as_secs_f64() / n as f64;
            if floats.iter().any(|v| !v.is_finite()) {
                return Err(format!("{} kernel {what}: the test data gives values that are not finite", ty.tag()));
            }
            if read()? != first {
                ok = false;
                return Ok("UNSTABLE".into());
            }
            Ok(format!("{:>5.0} GB/s {:>4.1} T", bytes as f64 / s / 1e9, (bytes / rb * cols * tokens) as f64 / s / 1e12))
        };
        let (a, two, b, c) = (cell(0)?, cell(1)?, cell(2)?, cell(3)?);
        fill(512)?;
        println!("{:<10} {a:>18} {two:>18} {b:>18} {c:>18} {:>18}", ty.tag(), cell(4)?);
    }
    println!("GB/s: weights read; T: 10^12 weight x activation products per second");
    Ok(ok)
}
