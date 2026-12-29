//! `bench`: prefill, time to first token and decode speed on real text.
use engine::{Model, Profile, Result, argmax};
use gguf::tokenizer::Tokenizer;
use std::time::Instant;

const TEXT: &str = include_str!("../bench.txt");

fn median(v: &mut [f64]) -> f64 {
    v.sort_by(f64::total_cmp);
    v[v.len() / 2]
}

/// What stands before and after the text, in the format of the model.
fn ends(e: &dyn Model, tok: &Tokenizer) -> Result<(Vec<u32>, Vec<u32>)> {
    const ASK: &str = "Summarize this text and then write a Rust program that counts the words in it.\n\n";
    let template = server::chat::Template::new(e.gguf(), tok).ok().filter(|_| !e.gguf().s("general.architecture").is_some_and(|a| a.starts_with("qwen3") && a != "qwen3" || a == "qwen4exp"));
    let Some(t) = template else {
        return Ok((tok.encode(&format!("<|im_start|>user\n{ASK}"), true), tok.encode("<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n", true)));
    };
    let ask = serde_json::json!([{"role": "user", "content": format!("{ASK}@TEXT@")}]);
    let p = t.prompt(tok, &ask, &serde_json::json!([]), server::chat::Think::Off, &serde_json::json!({}))?;
    let whole = tok.decode(&p.tokens);
    let (a, b) = whole.split_once("@TEXT@").ok_or("the chat template changes the question")?;
    Ok((tok.encode(a, true), tok.encode(b, true)))
}

pub fn run(e: &mut dyn Model, tok: &Tokenizer, prompt: usize, gen_n: usize, reps: usize, profile: bool, step: usize) -> Result<()> {
    const MIB: f64 = 1048576.0;
    let body = tok.encode(TEXT, false);
    let (head, tail) = ends(e, tok)?;
    let mut p = head;
    p.extend(body.iter().cycle().take(prompt.saturating_sub(p.len() + tail.len())));
    p.extend(tail);
    let (mut pre, mut dec, mut ttft) = (vec![], vec![], vec![]);
    for r in 0..=reps {
        e.reset()?;
        *e.stats() = Default::default();
        let t0 = Instant::now();
        let t = argmax(e.forward(&p)?) as u32;
        let t1 = Instant::now();
        if profile && r == reps {
            *e.profile() = Some(Profile::default());
        }
        let mut made = gen_n;
        let (io0, l0, s0) = (memory::disk_reads(), e.gpu().launches(), *e.stats());
        if step > 1 {
            // known text, several tokens at a time: what one step of that width costs
            let known: Vec<u32> = body.iter().copied().cycle().skip(prompt).take(gen_n).collect();
            for c in known.chunks_exact(step) {
                e.forward(c)?;
            }
        } else {
            let mut out = vec![t];
            while out.len() <= gen_n {
                e.generate(out[out.len() - 1], &mut |l| argmax(l) as u32, &mut out)?;
            }
            made = out.len() - 1;
        }
        let s = t1.elapsed().as_secs_f64();
        let io1 = memory::disk_reads();
        let a = (p.len() as f64 / (t1 - t0).as_secs_f64(), made as f64 / s, (t1 - t0).as_secs_f64() * 1e3);
        let miss = e.stats().misses - s0.misses;
        println!(
            "{} prefill {:>7.1} tok/s  first token {:>7.1} ms  decode {:>6.2} tok/s  {} launches/token  {:.2} CPU experts/token ({:.2} ms)  disk {} bytes, {} major faults, swap {} bytes",
            if r == 0 { "warm-up" } else { "run    " },
            a.0,
            a.2,
            a.1,
            (e.gpu().launches() - l0) / made as u64,
            miss as f64 / made as f64,
            (e.stats().cpu_ms - s0.cpu_ms) / made as f64,
            io1.0 - io0.0,
            io1.1 - io0.1,
            memory::swapped()
        );
        let g = *e.stats();
        if g.guesses > 0 {
            println!("        {} guesses, {} checked, {} right ({:.0}%), {:.2} tokens per step", g.guesses, g.drafts, g.accepted, 100.0 * g.accepted as f64 / g.drafts.max(1) as f64, made as f64 / g.guesses as f64);
        }
        if r > 0 {
            pre.push(a.0);
            dec.push(a.1);
            ttft.push(a.2);
        }
    }
    println!("median of {reps}: prompt {} tokens, prefill {:.1} tok/s, first token {:.1} ms, decode {:.2} tok/s", p.len(), median(&mut pre), median(&mut ttft), median(&mut dec));
    let (free, total) = e.gpu().mem()?;
    let f = &e.foot();
    println!(
        "memory: VRAM {:.0} MiB used by the engine (dense {:.0}, cache {:.0}, work {:.0}, experts {:.0}), {:.0} of {:.0} MiB free; RAM {:.0} MiB resident, experts {:.0}; {} of {} experts in VRAM",
        (f.dense + f.cache + f.work + f.experts_vram) as f64 / MIB,
        f.dense as f64 / MIB,
        f.cache as f64 / MIB,
        f.work as f64 / MIB,
        f.experts_vram as f64 / MIB,
        free as f64 / MIB,
        total as f64 / MIB,
        memory::rss() as f64 / MIB,
        f.experts_ram as f64 / MIB,
        f.experts_in_vram,
        f.experts_total
    );
    if let Some(p) = e.profile().take() {
        let all: f64 = p.total.iter().map(|t| t.1).sum();
        println!("GPU timeline per token (with timing events, so slower than the runs above):");
        for (n, ms, c) in &p.total {
            println!("  {n:<18} {:>7.3} ms  {:>5.1}%  x{}", ms / gen_n as f64, ms / all * 100.0, *c as usize / gen_n);
        }
        println!("  {:<18} {:>7.3} ms", "total", all / gen_n as f64);
    }
    Ok(())
}
