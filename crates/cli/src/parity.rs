//! `parity`: logits of this engine against logits that llama.cpp wrote for the same tokens.
use crate::check::compare;
use engine::{Engine, Result, argmax};
use std::path::Path;

pub fn floats(p: &Path) -> Result<Vec<f32>> {
    let b = std::fs::read(p).map_err(|e| format!("{}: {e}", p.display()))?;
    Ok(b.as_chunks().0.iter().map(|c| f32::from_le_bytes(*c)).collect())
}

pub fn ids(p: &Path) -> Result<Vec<u32>> {
    Ok(floats(p)?.iter().map(|f| f.to_bits()).collect())
}

fn log_softmax(l: &[f32]) -> Vec<f64> {
    let m = l.iter().cloned().fold(f32::MIN, f32::max) as f64;
    let s: f64 = l.iter().map(|&v| (v as f64 - m).exp()).sum();
    l.iter().map(|&v| v as f64 - m - s.ln()).collect()
}

/// KL divergence in nats from the reference to this engine.
fn kl(want: &[f32], got: &[f32]) -> f64 {
    let (p, q) = (log_softmax(want), log_softmax(got));
    p.iter().zip(&q).map(|(a, b)| a.exp() * (a - b)).sum()
}

/// The standard error of the mean.
fn error(v: &[f64]) -> f64 {
    let (n, m) = (v.len() as f64, v.iter().sum::<f64>() / v.len() as f64);
    (v.iter().map(|x| (x - m).powi(2)).sum::<f64>() / (n * (n - 1.0))).sqrt()
}

pub struct Tally {
    n: usize,
    pub top1: usize,
    /// Disagreements where the reference itself is almost undecided (gap under 0.25 in logits).
    pub close: usize,
    pub kl: Vec<f64>,
    cos: f64,
    /// Mean loss of both on the text itself.
    loss: [f64; 2],
    /// How much more this engine loses, for every token.
    more: Vec<f64>,
}

/// `next`: the tokens that really follow.
pub fn tally(want: &[f32], got: &[f32], v: usize, next: &[u32]) -> Tally {
    let mut t = Tally { n: 0, top1: 0, close: 0, kl: vec![], cos: 1.0, loss: [0.0; 2], more: vec![] };
    for (i, (w, g)) in want.chunks(v).zip(got.chunks(v)).enumerate() {
        if let Some(&n) = next.get(i) {
            let (a, b) = (-log_softmax(w)[n as usize], -log_softmax(g)[n as usize]);
            t.loss[0] += a / next.len() as f64;
            t.loss[1] += b / next.len() as f64;
            t.more.push(b - a);
        }
        let (a, b) = (argmax(w), argmax(g));
        t.n += 1;
        t.top1 += (a == b) as usize;
        t.close += (a != b && w[a] - w[b] < 0.25) as usize;
        t.kl.push(kl(w, g));
        t.cos = t.cos.min(compare(g, w).0);
    }
    t
}

impl Tally {
    /// `loose`: Qwen4 with its 3-bit weights turns the last bit of a sum into other experts and other logits, also between two
    /// runs of this engine with different batch sizes. So there the typical token and the loss on the text have to agree.
    pub fn show(&self, what: &str, loose: bool) -> bool {
        let mut k = self.kl.clone();
        k.sort_by(f64::total_cmp);
        let mean = k.iter().sum::<f64>() / k.len() as f64;
        println!(
            "{what:<18} top-1 {}/{} ({} of the misses are near ties)  KL mean {mean:.5} median {:.5} max {:.5}  worst cosine {:.5}  loss {:.3} and {:.3}, {:+.3} ± {:.3}",
            self.top1,
            self.n,
            self.close,
            k[k.len() / 2],
            k[k.len() - 1],
            self.cos,
            self.loss[0],
            self.loss[1],
            self.loss[1] - self.loss[0],
            error(&self.more),
        );
        if loose {
            return k[k.len() / 2] < 0.02 && self.loss[1] < self.loss[0] + 0.05;
        }
        self.top1 + self.close == self.n && mean < 0.02
    }
}

/// Reads one tensor of the reference dump `file` as floats.
pub fn reference(dir: &Path, file: &str, name: &str) -> Option<Vec<f32>> {
    let idx = std::fs::read_to_string(dir.join(format!("{file}.idx"))).ok()?;
    let l: Vec<&str> = idx.lines().map(|l| l.split(' ').collect::<Vec<_>>()).find(|l| l[0] == name && l[1] == "f32")?;
    let d: Vec<usize> = l[2..].iter().map(|x| x.parse().unwrap()).collect();
    let mut b = vec![0u8; d[1..].iter().product::<usize>() * 4];
    host::sys::read_exact_at(&std::fs::File::open(dir.join(format!("{file}.bin"))).ok()?, &mut b, d[0] as u64).ok()?;
    Some(b.as_chunks().0.iter().map(|c| f32::from_le_bytes(*c)).collect())
}

/// A long real prompt: `positions` are those of the logits that were recorded. The first of them end whole batches,
/// then comes a run without gaps, which is read in one batch, and the rest is fed token by token as in an answer.
fn long(e: &mut Engine, dir: &Path) -> Result<bool> {
    let (v, q4) = (e.cfg.vocab, e.cfg.q4);
    let (tokens, at) = (ids(&dir.join("tokens.i32"))?, ids(&dir.join("positions.i32"))?.iter().map(|&p| p as usize).collect::<Vec<_>>());
    let file = std::fs::File::open(dir.join("logits.f32")).map_err(|e| format!("{}: {e}", dir.display()))?;
    let want = |from: usize, n: usize| -> Result<Vec<f32>> {
        let mut b = vec![0u8; n * v * 4];
        host::sys::read_exact_at(&file, &mut b, (from * v * 4) as u64).map_err(|e| format!("logits.f32: {e}"))?;
        Ok(b.as_chunks().0.iter().map(|c| f32::from_le_bytes(*c)).collect())
    };
    let run = at.windows(2).position(|w| w[1] == w[0] + 1).ok_or("positions.i32 has no run")?;
    let after = run + 1 + at[run..].windows(2).take_while(|w| w[1] == w[0] + 1).count();
    let next = |a: &[usize]| a.iter().filter_map(|&p| tokens.get(p + 1).copied()).collect::<Vec<_>>();
    e.reset()?;
    let (mut got, mut pos) = (vec![], 0);
    for &p in &at[..run] {
        got.extend_from_slice(e.forward(&tokens[pos..=p])?);
        pos = p + 1;
    }
    let first = tally(&want(0, run)?, &got, v, &next(&at[..run]));
    // does the difference grow with the length?
    println!("KL after n tokens: {}", at.iter().zip(&first.kl).map(|(p, k)| format!("{}: {k:.4}", p + 1)).collect::<Vec<_>>().join("  "));
    let mut ok = first.show(&format!("batches to {pos}"), q4);
    // how much do other sums of the same numbers change? The same text again in other batches
    let before = std::mem::take(&mut got);
    e.reset()?;
    pos = 0;
    for &p in &at[..run] {
        let mid = pos + (p + 1 - pos) * 3 / 8;
        e.forward(&tokens[pos..mid])?;
        got.extend_from_slice(e.forward(&tokens[mid..=p])?);
        pos = p + 1;
    }
    let own = tally(&before, &got, v, &next(&at[..run]));
    println!("the same, against this engine with other batches: {}", own.kl.iter().map(|k| format!("{k:.4}")).collect::<Vec<_>>().join("  "));
    own.show("with itself", q4);
    // the run may start later than the batch
    let got = e.forward_all(&tokens[pos..=at[after - 1]])?.split_off((at[run] - pos) * v);
    ok &= tally(&want(run, after - run)?, &got, v, &next(&at[run..after])).show(&format!("batch after {pos}"), q4);
    if q4 {
        // Is that the size of its own rounding noise? The same places again, with the text before them cut elsewhere
        let (reference, first, names) = (want(run, after - run)?, got, next(&at[run..after]));
        for cut in [100, 200, 300, 400] {
            e.reset()?;
            e.forward(&tokens[..cut])?;
            e.forward(&tokens[cut..at[run] - cut])?;
            let got = e.forward_all(&tokens[at[run] - cut..=at[after - 1]])?.split_off(cut * v);
            tally(&reference, &got, v, &names).show(&format!("cut {cut}, llama.cpp"), q4);
            tally(&first, &got, v, &names).show(&format!("cut {cut}, itself"), q4);
        }
    }
    pos = at[after - 1] + 1;
    let (from, mut got) = (pos, vec![]);
    for (i, &t) in tokens.iter().enumerate().take(at[at.len() - 1] + 1).skip(pos) {
        let l = e.forward(&[t])?;
        if at[after..].binary_search(&i).is_ok() {
            got.extend_from_slice(l);
        }
    }
    ok &= tally(&want(after, at.len() - after)?, &got, v, &next(&at[after..])).show(&format!("singles after {from}"), q4);
    println!("{}", if ok { "parity passed" } else { "parity FAILED" });
    Ok(ok)
}

/// `exchange`: experts may move while the text with guesses is written.
pub fn run(e: &mut Engine, dir: &Path, exchange: bool) -> Result<bool> {
    if dir.join("positions.i32").exists() {
        return long(e, dir);
    }
    let v = e.cfg.vocab;
    let prompt = ids(&dir.join("prompt.i32"))?;
    e.reset()?;
    e.trace = Some(vec![]);
    let got = e.forward_all(&prompt)?;
    let layers = e.trace.take().unwrap();
    println!("layer outputs, cosine with llama.cpp:");
    // Qwen4 has several residual streams, so there the two halves of each layer are compared
    let names: Vec<(usize, String)> = (0..e.cfg.layers)
        .flat_map(|l| {
            let mixer = if e.cfg.full[l] { "attn_output" } else { "linear_attn_out" };
            if e.cfg.q4 { vec![(l, format!("{mixer}-{l}")), (l, format!("ffn_out-{l}"))] } else { vec![(l, format!("l_out-{l}"))] }
        })
        .collect();
    for (i, (g, (l, name))) in layers.iter().zip(&names).enumerate() {
        let (l, Some(w)) = (*l, reference(dir, "tensors", name)) else { continue };
        let kind = if e.cfg.full[l] { "attention" } else { "delta net" };
        if g.len() == w.len() {
            print!("  {l:>2} {kind:<9} {:.6}{}", compare(g, &w).0, if i % 4 == 3 { "\n" } else { "" });
        }
    }
    println!();
    let q4 = e.cfg.q4;
    let mut ok = tally(&floats(&dir.join("logits.f32"))?, &got, v, &prompt[1..]).show("prompt, batched", q4);

    // the same prompt token by token must agree with the batch
    e.reset()?;
    let mut one = vec![];
    for t in &prompt {
        one.extend_from_slice(e.forward(&[*t])?);
    }
    ok &= tally(&got, &one, v, &prompt[1..]).show("one by one", q4);

    // continue with the reference's own tokens
    let greedy = ids(&dir.join("greedy.i32"))?;
    let mut cont = vec![];
    for t in &greedy {
        cont.extend_from_slice(e.forward(&[*t])?);
    }
    ok &= tally(&floats(&dir.join("greedy_logits.f32"))?, &cont, v, &greedy[1..]).show("continuation", q4);

    // more tokens than one batch holds: everything at once must leave the same state as one by one. For Qwen4 this is ordinary
    // text: on a repeated one its loss jumps by 0.1 with every way to split it, with this one all ways agree within 0.01
    let long: Vec<u32> = if q4 {
        gguf::tokenizer::Tokenizer::new(&e.gguf)?.encode(include_str!("../../engine/src/exchange.rs"), false)
    } else {
        prompt.iter().chain(&greedy).copied().cycle().take(engine::BATCH + 88).collect()
    };
    let tail = if q4 { 200 } else { 40 };
    let long = &long[..engine::BATCH + 48 + tail];
    let (before, last) = long.split_at(long.len() - tail);
    e.reset()?;
    e.forward(before)?;
    let batched = e.forward_all(last)?;
    e.reset()?;
    for t in before {
        e.forward(&[*t])?;
    }
    let mut one = vec![];
    for t in last {
        one.extend_from_slice(e.forward(&[*t])?);
    }
    ok &= tally(&one, &batched, v, &last[1..]).show("long prompt", q4);

    // free-running greedy text
    e.reset()?;
    let mut t = argmax(e.forward(&prompt)?) as u32;
    let mut mine = vec![];
    for _ in 0..greedy.len() {
        mine.push(t);
        t = argmax(e.forward(&[t])?) as u32;
    }
    let same = mine.iter().zip(&greedy).take_while(|(a, b)| a == b).count();
    println!("greedy text        {same}/{} tokens identical", greedy.len());

    if e.cfg.mtp {
        // the prediction layer alone: token i and the hidden state before it
        e.speculate = true;
        e.reset()?;
        let mut mtp = vec![];
        e.forward(&prompt[..1])?;
        for t in &prompt[1..] {
            mtp.extend(e.draft_logits(*t)?);
            e.forward(&[*t])?;
        }
        // its experts are stored smaller than in the file and every guess is checked, so this only has to be good enough
        let t = if dir.join("mtp_logits.f32").exists() {
            tally(&floats(&dir.join("mtp_logits.f32"))?, &mtp, v, &prompt[2..])
        } else {
            // llama.cpp gave no logits of this layer: compare its guesses with what the whole model says next
            tally(&got[v..], &mtp, v, &prompt[2..])
        };
        t.show("prediction layer", q4);
        ok &= t.top1 * 10 >= t.n * if dir.join("mtp_logits.f32").exists() { 9 } else { 4 };

        // text with guesses, and with experts that move meanwhile, must be the text without them
        // (moving an expert changes last bits, and with them the text of Qwen4)
        e.adapt = !q4 && exchange;
        e.reset()?;
        e.stats = Default::default();
        let mut text = vec![argmax(e.forward(&prompt)?) as u32];
        while text.len() < greedy.len() {
            let t = text[text.len() - 1];
            e.generate(t, &mut |l| argmax(l) as u32, &mut text)?;
        }
        let same = text.iter().zip(&mine).take_while(|(a, b)| a == b).count();
        println!("with guesses       {same}/{} tokens identical, {} of {} guesses right, {} experts moved", greedy.len(), e.stats.accepted, e.stats.drafts, e.traded());
        ok &= same == greedy.len();
    }
    println!("{}", if ok { "parity passed" } else { "parity FAILED" });
    Ok(ok)
}
