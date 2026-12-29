//! Looks for GPU faults and silent errors in the complete engine.
//! `soak`: the same tokens again and again; every logit must repeat bit for bit.
//! `weight-sums`: one checksum per 16 MiB of the weights in VRAM, to compare before and after a fault.
use engine::{Engine, Result};
use std::io::Write;
use std::time::Instant;

fn sum(v: &[f32]) -> u64 {
    v.iter().fold(0xcbf2_9ce4_8422_2325, |h, x| (h ^ x.to_bits() as u64).wrapping_mul(0x100_0000_01b3))
}

pub fn run(e: &mut Engine, seconds: f64) -> Result<bool> {
    let ids: Vec<u32> = (0..64u32).map(|i| 1000 + i * 977 % 50000).collect();
    let mut want: Vec<u64> = vec![];
    let (mut rounds, mut bad) = (0, 0);
    let t0 = Instant::now();
    while t0.elapsed().as_secs_f64() < seconds && bad == 0 {
        e.reset()?;
        let mut got = vec![sum(e.forward(&ids)?)];
        for t in &ids {
            got.push(sum(e.forward(&[*t])?));
        }
        if want.is_empty() {
            want = got;
        } else if let Some(i) = (0..got.len()).find(|&i| got[i] != want[i]) {
            println!("WRONG logits in round {rounds}, first at step {i} of {}, after {:.1} s", got.len(), t0.elapsed().as_secs_f64());
            bad += 1;
        }
        rounds += 1;
        // stays readable when a fault ends the process
        print!("\r{rounds} rounds, {:.1} s ", t0.elapsed().as_secs_f64());
        std::io::stdout().flush().map_err(|e| e.to_string())?;
    }
    println!("\n{rounds} rounds of 64 + 64 tokens, {bad} wrong");
    Ok(bad == 0)
}

/// Repeats one batch and names the first layer whose output changes.
/// `between` single tokens run after every batch, before the reset.
pub fn layers(e: &mut Engine, t: usize, between: usize, rounds: usize) -> Result<bool> {
    let ids: Vec<u32> = (0..t as u32).map(|i| 1000 + i * 977 % 50000).collect();
    let n = e.cfg.n;
    let mut want: Vec<Vec<f32>> = vec![];
    let mut bad = 0;
    for r in 0..rounds {
        e.reset()?;
        e.trace = Some(vec![]);
        e.forward(&ids)?;
        let got = e.trace.take().unwrap();
        for i in 0..between {
            e.forward(&[ids[i % t]])?;
        }
        if r == 0 {
            want = got;
            continue;
        }
        let Some(l) = (0..got.len()).find(|&l| sum(&got[l]) != sum(&want[l])) else { continue };
        bad += 1;
        let d: Vec<usize> = (0..t * n).filter(|&i| got[l][i].to_bits() != want[l][i].to_bits()).collect();
        let mut rows: Vec<usize> = d.iter().map(|i| i / n).collect();
        rows.dedup();
        let big = d.iter().map(|&i| (got[l][i] - want[l][i]).abs()).fold(0f32, f32::max);
        let kind = if e.cfg.full[l] { "attention" } else { "delta net" };
        println!("round {r}: layer {l} ({kind}): {} values differ, up to {big:e}, tokens {:?}, first at {}", d.len(), &rows[..rows.len().min(12)], d[0] % n);
    }
    println!("{rounds} rounds of {t} tokens, {between} single tokens between them: {bad} changed");
    Ok(bad == 0)
}

pub fn sums(e: &Engine) -> Result<()> {
    for (i, s) in e.weight_sums()?.iter().enumerate() {
        println!("{i:>4} {s:016x}");
    }
    Ok(())
}

/// One dense product, launched again and again and read back every time.
/// `gap`: wait for the GPU between the launches; without it 8 launches are queued back to back and the last one is read.
pub fn product(g: &cuda::Gpu, k: &kernels::Kernels, seconds: f64) -> Result<bool> {
    use cuda::{Vram, launch};
    let mut r = crate::check::Rng::new(5);
    let mut all = 0;
    println!("{:<8} {:>12} {:>6} {:>8} {:>9} {:>7}", "format", "cols x rows", "tokens", "queued", "products", "wrong");
    for ty in gguf::quant::QUANTS.into_iter().filter(|t| ["q4_k", "q6_k", "q3_k"].contains(&t.tag())) {
        for (cols, rows) in [(4096usize, 12288usize), (12288, 4096)] {
            let raw = r.blocks(ty, rows * cols);
            let mut w = vec![0u8; raw.len()];
            kernels::pack(ty, cols, &raw, &mut w);
            let wp = Vram::new(w.len())?;
            g.write(wp.p, &w)?;
            let (x, q, s, m) = (Vram::new(8 * cols * 4)?, Vram::new(8 * cols)?, Vram::new(cols)?, Vram::new(cols)?);
            g.write(x.p, &r.vec(8 * cols, 1.0))?;
            launch!(g, &k.quantize, [(8 * cols / 256) as u32, 1, 1], x.p, q.p, s.p, m.p, (8 * cols / 32) as i32)?;
            let y = Vram::new(8 * rows * 4)?;
            let (bx, ls) = kernels::mm_grid(rows, cols);
            for t in [1usize, 8] {
                let f = k.fmt[&ty].mm(t).0;
                for queued in [1usize, 8] {
                    let one = || -> Result<Vec<f32>> {
                        for _ in 0..queued {
                            launch!(g, f, [bx, 1, 1], wp.p, q.p, s.p, m.p, y.p, rows as i32, cols as i32, ls, rows as i32)?;
                        }
                        g.read_vec(y.p, t * rows)
                    };
                    // the reference is what two runs in a row agree on
                    let mut want = one()?;
                    loop {
                        let again = one()?;
                        if sum(&again) == sum(&want) {
                            break;
                        }
                        want = again;
                    }
                    let (good, t0, mut n, mut bad) = (sum(&want), Instant::now(), 0, 0);
                    let mut first = String::new();
                    while t0.elapsed().as_secs_f64() < seconds {
                        let got = one()?;
                        n += queued;
                        if sum(&got) != good {
                            bad += 1;
                            if first.is_empty() {
                                let d: Vec<usize> = (0..got.len()).filter(|&i| got[i].to_bits() != want[i].to_bits()).collect();
                                first = format!("  first: {} values, row {}", d.len(), d[0] % rows);
                            }
                        }
                    }
                    all += bad;
                    println!("{:<8} {:>12} {t:>6} {queued:>8} {n:>9} {bad:>7}{first}", ty.tag(), format!("{cols}x{rows}"));
                }
            }
        }
    }
    Ok(all == 0)
}
