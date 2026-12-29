//! `grow`: one conversation that gets longer. At every length: how fast the text up to it was read, how fast an answer
//! is written there, and with `--profile` where the time goes.
use engine::{Model, Profile, Result, argmax};
use std::time::Instant;

const STOPS: [usize; 6] = [512, 4096, 9216, 14336, 20480, 28160];

fn show(e: &mut dyn Model, what: &str, tokens: usize) {
    if let Some(p) = e.profile().take() {
        let parts: Vec<_> = p.total.iter().map(|(n, ms, _)| format!("{n} {:.3}", ms / tokens as f64)).collect();
        println!("          {what}, ms per token: {}", parts.join("  "));
    }
}

/// `most`: tokens of the document to read.
pub fn run(e: &mut dyn Model, doc: &[u32], most: usize, gen_n: usize, profile: bool) -> Result<()> {
    if doc.len() < most {
        return Err(format!("the text has only {} tokens", doc.len()));
    }
    let mut stops: Vec<usize> = STOPS.iter().copied().filter(|&s| s < most).collect();
    stops.push(most);
    e.reset()?;
    let (mut at, mut read) = (0, 0.0);
    println!("{:>8} {:>13} {:>13} {:>12} {:>12} {:>8} {:>10}", "tokens", "read, tok/s", "from 0, tok/s", "write, tok/s", "CPU experts", "CPU, ms", "right");
    for s in stops {
        *e.profile() = profile.then(Profile::default);
        let (s0, t0) = (*e.stats(), Instant::now());
        let t = argmax(e.forward(&doc[at..s])?) as u32;
        let dt = t0.elapsed().as_secs_f64();
        let s1 = *e.stats();
        read += dt;
        let was = e.profile().take();
        let mark = e.checkpoint()?;
        *e.profile() = profile.then(Profile::default);
        let (mut out, t0) = (vec![t], Instant::now());
        while out.len() <= gen_n {
            e.generate(out[out.len() - 1], &mut |l| argmax(l) as u32, &mut out)?;
        }
        let (n, dw, s2) = (out.len() - 1, t0.elapsed().as_secs_f64(), *e.stats());
        println!(
            "{s:>8} {:>13.1} {:>13.1} {:>12.1} {:>12.2} {:>8.2} {:>9.0}%",
            (s - at) as f64 / dt,
            s as f64 / read,
            n as f64 / dw,
            (s2.misses - s1.misses) as f64 / n as f64,
            (s2.cpu_ms - s1.cpu_ms) / n as f64,
            100.0 * (s2.accepted - s1.accepted) as f64 / (s2.drafts - s1.drafts).max(1) as f64
        );
        if profile {
            let (writing, r) = (e.profile().take(), (s - at) as f64);
            *e.profile() = was;
            show(e, "read", s - at);
            println!("          per token read: {:.2} experts visit the GPU, {:.2} run on the CPU in {:.3} ms", (s1.visits - s0.visits) as f64 / r, (s1.misses - s0.misses) as f64 / r, (s1.cpu_ms - s0.cpu_ms) / r);
            *e.profile() = writing;
            show(e, "write", n);
        }
        e.rewind(&mark)?;
        at = s;
    }
    println!("disk {} bytes, swap {} bytes, pinned {:.1} MiB", memory::disk_reads().0, memory::swapped(), engine::pinned() as f64 / (1 << 20) as f64);
    Ok(())
}

/// The mean loss for every 1024 tokens and for all of them. `first`: tokens in the first piece; other pieces mean other rounding.
/// Experts stay where they are, so that equal programs give equal numbers.
pub fn loss(e: &mut dyn Model, doc: &[u32], first: usize) -> Result<()> {
    // PASCALINE_PIECE: tokens per step after the first 1024, which are read as usual
    let piece: Option<usize> = std::env::var("PASCALINE_PIECE").ok().and_then(|v| v.parse().ok());
    e.steady(std::env::var("PASCALINE_ADAPT").is_ok());
    e.reset()?;
    *e.stats() = Default::default();
    let v = e.about().vocab;
    let (mut at, mut all) = (0, vec![]);
    while at + 1 < doc.len() {
        // small pieces: the logits of a token take a megabyte
        let to = doc.len().min(at + if at == 0 && first > 0 { first } else { piece.filter(|_| at >= 1024).unwrap_or(256) });
        let l = e.forward_all(&doc[at..to])?;
        for (i, l) in l.chunks_exact(v).enumerate().take(doc.len() - 1 - at) {
            let m = l.iter().fold(f32::MIN, |a, &b| if b > a { b } else { a });
            let z: f32 = l.iter().map(|&x| (x - m).exp()).sum();
            all.push(((m - l[doc[at + i + 1] as usize]) + z.ln()) as f64);
        }
        at = to;
    }
    let mean = |v: &[f64]| v.iter().sum::<f64>() / v.len() as f64;
    println!("loss per 1024 tokens: {}", all.chunks(1024).map(|c| format!("{:.4}", mean(c))).collect::<Vec<_>>().join("  "));
    println!("loss of {} tokens: {:.4}", all.len(), mean(&all));
    if let Some(f) = std::env::var_os("PASCALINE_LOSSES") {
        std::fs::write(f, all.iter().map(|v| format!("{v:.6}\n")).collect::<String>()).map_err(|e| e.to_string())?;
    }
    println!("{:.4} after token 1024; per token {:.2} CPU experts, {:.2} left out", mean(&all[all.len().min(1024)..]), e.stats().misses as f64 / all.len() as f64, e.stats().skipped as f64 / all.len() as f64);
    Ok(())
}
