//! `learn` and `mix`: short answers to varied prompts. The prompts of `learn` teach the usage profile which experts are
//! needed often; those of `mix` are different ones and measure the speed.
use serde_json::json;
use server::chat::Think;
use engine::{Model, Engine, History, How, Result, argmax};
use gguf::tokenizer::Tokenizer;
use std::time::Instant;

const PROMPTS: &str = include_str!("../prompts.txt");

/// `document` comes before every question.
pub fn run(e: &mut Engine, tok: &Tokenizer, set: &str, gen_n: usize, document: &str) -> Result<()> {
    let (mut tokens, mut seconds, mut cpu, mut misses) = (0, 0.0, 0.0, 0);
    let (mut speeds, mut right, mut checked) = (vec![], 0, 0);
    let (mut skipped, mut steps, mut copied, mut copied_right) = (0, 0, 0, 0);
    for (kind, text) in PROMPTS.lines().filter_map(|l| l.split_once('|')) {
        if kind != set {
            continue;
        }
        let p = tok.encode(&format!("<|im_start|>user\n{document}{text}<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n"), true);
        e.reset()?;
        let mut out = vec![argmax(e.forward(&p)?) as u32];
        e.stats = Default::default();
        let moved = e.traded();
        let t0 = Instant::now();
        while out.len() <= gen_n && !tok.eot.contains(&out[out.len() - 1]) {
            e.generate(out[out.len() - 1], &mut |l| argmax(l) as u32, &mut out)?;
        }
        let (s, n, st) = (t0.elapsed().as_secs_f64(), out.len() - 1, e.stats);
        println!(
            "{:>6.1} tok/s  {n:>4} tokens  {:>5.2} CPU experts/token  {:>2.0}% right  {:>4} moved  {}",
            n as f64 / s,
            st.misses as f64 / n.max(1) as f64,
            100.0 * st.accepted as f64 / st.drafts.max(1) as f64,
            e.traded() - moved,
            text.chars().take(50).collect::<String>()
        );
        tokens += n;
        seconds += s;
        cpu += st.cpu_ms;
        misses += st.misses;
        right += st.accepted;
        checked += st.drafts;
        speeds.push(n as f64 / s);
        skipped += st.skipped;
        steps += st.steps;
        copied += st.copied;
        copied_right += st.copied_right;
    }
    println!("{:.2} tokens and {:.2} ms a step, {copied_right} of {copied} copied guesses right", tokens as f64 / steps as f64, seconds * 1e3 / steps as f64);
    println!("{:.2} experts left out per token", skipped as f64 / tokens as f64);
    speeds.sort_by(f64::total_cmp);
    let n = tokens as f64;
    println!(
        "all: {:.2} tok/s ({:.1} to {:.1}), {tokens} tokens, {:.2} CPU experts and {:.2} ms of CPU per token, {:.0}% of the guesses right, {} of {} experts in VRAM",
        n / seconds,
        speeds[0],
        speeds[speeds.len() - 1],
        misses as f64 / n,
        cpu / n,
        100.0 * right as f64 / checked.max(1) as f64,
        e.foot.experts_in_vram,
        e.foot.experts_total
    );
    Ok(())
}

/// One way to write, for experiments: `normal`, `turbo`, or `plain`, which is one guess and nothing else, and changes to it:
/// d2: up to two guesses of the prediction layer; c0.4: while all are right with this chance; r: guesses from the text; m3: at most 3 of them;
/// s0.1: experts of the RAM below this weight are left out; l: the others come one layer later; b: the shared expert runs
/// beside the router. Upper case letters switch off.
pub fn way(e: &Engine, s: &str) -> Result<How> {
    let mut w = How { depth: 1, chain: 0.5, repeat: false, ..How::normal(&e.cfg) };
    for p in s.split(',') {
        let bad = |_| format!("what is {p}?");
        match (p, p.split_at(p.len().min(1))) {
            ("plain", _) => {}
            ("normal", _) => w = How::normal(&e.cfg),
            ("turbo", _) => w = How::turbo(&e.cfg),
            (_, ("s", v)) => w.skip = v.parse().map_err(bad)?,
            (_, ("c", v)) => w.chain = v.parse().map_err(bad)?,
            (_, ("d", v)) => w.depth = v.parse::<f32>().map_err(bad)? as usize,
            (_, ("m", v)) => w.copy = v.parse::<f32>().map_err(bad)? as usize,
            ("l" | "L", _) => w.defer = p == "l",
            ("b" | "B", _) => w.beside = p == "b",
            ("w" | "W", _) => w.long = p == "w",
            ("r" | "R", _) => w.repeat = p == "r",
            _ => return Err(format!("what is {p}?")),
        }
    }
    Ok(w)
}

/// Experiments against the first of `ways`, in turn on the same prompts: whatever else runs on this PC slows all of them alike.
pub fn ab(e: &mut Engine, tok: &Tokenizer, gen_n: usize, reps: usize, set: &str, ways: &str) -> Result<()> {
    let ways: Vec<(&str, How)> = ways.split(' ').map(|w| Ok((w, way(e, w)?))).collect::<Result<_>>()?;
    let texts: Vec<String> = PROMPTS.lines().filter_map(|l| l.split_once('|')).filter(|l| l.0 == set).map(|l| match l.1.strip_prefix('@').and_then(|p| p.split_once('|')) {
        // a file of this project and what to do with it
        Some((f, what)) => Ok(format!("{f}:\n```\n{}\n```\n{what}", std::fs::read_to_string(f).map_err(|e| format!("{f}: {e}"))?)),
        None => Ok(l.1.to_string()),
    }).collect::<Result<_>>()?;
    let mut all = vec![vec![(0.0, 0.0, 0.0, 0.0); ways.len()]; texts.len()];
    // every text goes through all ways, with all other texts in between: experts move as in daily use
    for r in 0..reps * ways.len() + 1 {
        for (i, text) in texts.iter().enumerate() {
            let w = if r == 0 { 0 } else { (i + r) % ways.len() };
            let p = tok.encode(&format!("<|im_start|>user\n{text}<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n"), true);
            e.how = ways[w].1;
            e.reset()?;
            let mut out = vec![argmax(e.forward(&p)?) as u32];
            e.stats = Default::default();
            let t0 = Instant::now();
            while out.len() <= gen_n && !tok.eot.contains(&out[out.len() - 1]) {
                e.generate(out[out.len() - 1], &mut |l| argmax(l) as u32, &mut out)?;
            }
            let (ms, n) = (t0.elapsed().as_secs_f64() * 1e3, (out.len() - 1) as f64);
            if r > 0 {
                let s = &mut all[i][w];
                *s = (s.0 + ms, s.1 + n, s.2 + e.stats.steps as f64, s.3 + e.stats.misses as f64);
            }
        }
    }
    println!("{} prompts, {reps} times {gen_n} tokens each way", all.len());
    for (w, way) in ways.iter().enumerate() {
        let total = |f: fn(&(f64, f64, f64, f64)) -> f64| all.iter().map(|s| f(&s[w])).sum::<f64>();
        let ratio = |f: fn(&(f64, f64, f64, f64)) -> f64| {
            let v: Vec<f64> = all.iter().map(|s| (f(&s[w]) / f(&s[0])).ln()).collect();
            let (n, m) = (v.len() as f64, v.iter().sum::<f64>() / v.len() as f64);
            (100.0 * m, 100.0 * (v.iter().map(|x| (x - m).powi(2)).sum::<f64>() / n / (n - 1.0)).sqrt())
        };
        let (ms, n, steps) = (total(|s| s.0), total(|s| s.1), total(|s| s.2));
        let a = ratio(|s| s.1 / s.0);
        println!("{:<24} {:>6.1} tok/s  {:>5.2} ms a step  {:.2} tokens a step  {:>4.1} CPU experts a token  speed {:+.1} +- {:.1}%", way.0, n / ms * 1e3, ms / steps, n / steps, total(|s| s.3) / n, a.0, a.1);
    }
    Ok(())
}

/// Every expert must be bit for bit the same after the exchange has moved many of them around.
pub fn check(e: &mut Engine, tok: &Tokenizer, gen_n: usize) -> Result<bool> {
    let before = e.expert_sums()?;
    run(e, tok, "learn", gen_n, "")?;
    let after = e.expert_sums()?;
    let bad = before.iter().zip(&after).filter(|(a, b)| a != b).count();
    println!("{} experts, {} moved to VRAM, {bad} changed", after.len(), e.traded());
    Ok(bad == 0 && !after.is_empty() && e.traded() > 0)
}

/// A second turn, another conversation and a return to the first one must give bit for bit what reading everything again gives,
/// if that is split into the same parts: the last bits of a sum depend on the size of a batch.
/// `tight`: as if there was no RAM for copies of replaced conversations. `bits`: without that condition, for models that can go back to
/// any token, also into the middle of a batch, the answers only have to be as close as those of batches of different sizes are.
pub fn history(e: &mut dyn Model, tok: &Tokenizer, document: &str, tight: bool, bits: bool) -> Result<bool> {
    println!("{}", if tight { "replaced conversations stay in VRAM:" } else { "replaced conversations go to RAM:" });
    let mut h = History::default();
    h.tight = tight;
    h.clear(e)?;
    let chat = server::chat::Template::new(e.gguf(), tok)?;
    let user = |t: &str| json!({"role": "user", "content": t});
    let said = |t: &str| json!({"role": "assistant", "content": t});
    let first = user(&format!("{document}\n\nSummarize the document above in five sentences."));
    let second = json!([first, said("It is about finding a fault."), user("Which part of it matters most, and why?")]);
    let other = json!([user("Name three rivers.")]);
    let long = json!([user(&format!("Name three rivers. Then read this: {document}{document}"))]);
    let branch = json!([first, said("Yes."), user("Name the first word of the document.")]);
    let mut turns = vec![("first turn", json!([first])), ("second turn", second.clone()), ("another conversation", other.clone()), ("back to the first", second.clone())];
    // one with the same beginning, back again, and one that does not fit behind the first
    turns.extend([("same beginning", branch), ("back to the first", second), ("another conversation", other), ("a long one", long)]);
    let answer = |e: &mut dyn Model| -> Result<(Vec<f32>, Vec<u32>)> {
        let logits = e.logits().to_vec();
        let mut out = vec![argmax(&logits) as u32];
        while out.len() < 40 {
            e.generate(out[out.len() - 1], &mut |l| argmax(l) as u32, &mut out)?;
        }
        Ok((logits, out))
    };
    // where the history may continue from
    let mut kept: Vec<Vec<u32>> = vec![];
    let mut got = vec![];
    for (what, messages) in &turns {
        let p = chat.prompt(tok, messages, &json!([]), Think::Off, &json!({}))?;
        // a vocabulary without a token that begins a turn has no cuts
        let (p, cut) = (p.tokens, p.cuts.last().copied());
        let cut = cut.unwrap_or(p.len() - 1);
        kept.push(p[..cut].to_vec());
        let t0 = Instant::now();
        let known = h.prompt(e, &p, &[cut])?;
        let s = t0.elapsed().as_secs_f64();
        // the part that was known had been read up to the older cuts, the rest was read now
        let mut parts: Vec<usize> = kept.iter().filter(|k| k.len() <= known && p.starts_with(k)).map(|k| k.len()).collect();
        parts.extend([0, cut, p.len()]);
        if !bits {
            parts.push(known);
        }
        parts.sort_unstable();
        parts.dedup();
        let a = answer(e)?;
        h.answered(e, &a.1);
        got.push((what, p, parts, known, s, a));
    }
    let mut ok = true;
    for (what, p, parts, known, s, (logits, text)) in got {
        let t0 = Instant::now();
        e.reset()?;
        for r in parts.windows(2) {
            e.forward(&p[r[0]..r[1]])?;
        }
        let full = t0.elapsed().as_secs_f64();
        let (l, t) = answer(e)?;
        let same = t.iter().zip(&text).take_while(|(a, b)| a == b).count();
        let far = kl(&l, &logits);
        // how far the same text is from itself, read from the beginning without any history, if only its first part is cut elsewhere
        let mut noise = 0f64;
        if !bits && far >= 0.01 {
            for first in [known / 2, known + 1, known + 9].into_iter().filter(|&f| f < p.len()) {
                e.reset()?;
                let parts: Vec<usize> = [0, first].into_iter().chain(parts.iter().copied().filter(|&p| p > first)).collect();
                for r in parts.windows(2).filter(|r| r[0] < r[1]) {
                    e.forward(&p[r[0]..r[1]])?;
                }
                let k = kl(&l, e.logits());
                println!("     the first part ends at {first} instead of {known}: KL {k:.5}");
                noise = noise.max(k);
            }
        }
        let fine = l == logits && t == text || !bits && far < 0.01f64.max(1.5 * noise);
        println!("{:<4} {what:<22} {known:>5} of {} tokens known, {s:.2} s instead of {full:.2}, logits {}, then {same} of {} tokens identical", if fine { "ok" } else { "FAIL" }, p.len(), if l == logits { "identical".into() } else { format!("differ, KL {far:.5}") }, text.len());
        ok &= fine;
    }
    let (n, b) = h.parked();
    println!("{n} replaced conversations in RAM, {:.0} MB", b as f64 / 1e6);
    Ok(ok & goes_on(e, tok, document)?)
}

/// How far the second answer is from the first.
fn kl(a: &[f32], b: &[f32]) -> f64 {
    let log = |v: &[f32]| {
        let most = v.iter().cloned().fold(f32::MIN, f32::max) as f64;
        let sum = v.iter().map(|x| (*x as f64 - most).exp()).sum::<f64>().ln();
        v.iter().map(|x| *x as f64 - most - sum).collect::<Vec<f64>>()
    };
    let (a, b) = (log(a), log(b));
    a.iter().zip(&b).map(|(a, b)| a.exp() * (a - b)).sum()
}

/// What a coding agent does when its context is full: it asks for a summary, which replaces the last messages, and goes on with a new
/// conversation that starts with it. With little RAM too the new one must stay in the engine, although the old one is longer.
fn goes_on(e: &mut dyn Model, tok: &Tokenizer, document: &str) -> Result<bool> {
    let mut h = History::default();
    h.short = true;
    h.clear(e)?;
    let chat = server::chat::Template::new(e.gguf(), tok)?;
    let turn = |who: &str, t: &str| json!({"role": who, "content": t});
    let system = turn("system", document);
    let (work, done) = (turn("user", &format!("Read this. {document}")), turn("assistant", "I have read it."));
    let new = turn("user", "Summary of the work so far: a fault was found. Go on.");
    let start = (0..=document.len().min(6000)).rev().find(|&i| document.is_char_boundary(i)).unwrap_or(0);
    let next = json!([system, new, turn("assistant", "Yes."), turn("user", &document[..start])]);
    let mut last = (0, 0);
    let mut before = 0;
    for m in [json!([system, work, done, turn("user", &format!("Go on. {document}"))]), json!([system, work, done, turn("user", "Summarize this.")]), json!([system, new]), next] {
        let p = chat.prompt(tok, &m, &json!([]), Think::Off, &json!({}))?;
        let known = h.prompt(e, &p.tokens, &p.cuts)?;
        let mut out = vec![argmax(e.logits()) as u32];
        while out.len() < 8 {
            e.generate(out[out.len() - 1], &mut |l| argmax(l) as u32, &mut out)?;
        }
        h.answered(e, &out);
        h.settle(false);
        // all of the prompt before has to be there, up to its last mark
        last = (known, before);
        before = *p.cuts.last().unwrap_or(&0);
    }
    let ok = last.0 >= last.1;
    println!("{:<4} after a summary, with little RAM: {} tokens known, at least {} expected", if ok { "ok" } else { "FAIL" }, last.0, last.1);
    Ok(ok)
}
