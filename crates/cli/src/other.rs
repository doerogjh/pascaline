//! The commands for models that are not Qwen, and their comparison with recorded values of llama.cpp.
use crate::check::compare;
use crate::parity::{floats, ids, reference, tally};
use crate::{Args, bench, grow};
use engine::net::Net;
use engine::{Model, Options, Result, argmax};
use gguf::tokenizer::Tokenizer;
use std::io::Write;
use std::path::Path;

/// The text of a file that an option names, as tokens.
fn document(a: &Args, t: &Tokenizer) -> Result<Vec<u32>> {
    let f = a.text("doc").ok_or("this needs --doc FILE")?;
    Ok(t.encode(&std::fs::read_to_string(f).map_err(|e| format!("{f}: {e}"))?, false))
}

pub fn run(cmd: &str, a: &Args, g: &gguf::Gguf, model: &Path, opt: &Options) -> Result<bool> {
    if !["parity", "exact", "bench", "grow", "loss", "run", "history-check"].contains(&cmd) {
        return Err(format!("`{cmd}` is only for Qwen models"));
    }
    let t = Tokenizer::new(g)?;
    let mut e = Net::load(model, opt)?;
    let gen_n = a.num("gen")?;
    match cmd {
        "parity" => {
            let dirs = a.pos.get(2..).filter(|d| !d.is_empty()).ok_or("which reference directory?")?;
            let mut ok = true;
            for d in dirs {
                println!("== {d}");
                ok &= parity(&mut e, d.as_ref())?;
            }
            return Ok(ok);
        }
        "exact" => {
            let dir = Path::new(a.pos.get(2).ok_or("which reference directory?")?);
            return exact(&mut e, g, dir, a.num("prompt")?.unwrap_or(32));
        }
        "bench" => {
            // the bench's text repeats itself, and guesses from it would count as speed
            e.steady(true);
            bench::run(&mut e, &t, a.num("prompt")?.unwrap_or(512), gen_n.unwrap_or(128), a.num("reps")?.unwrap_or(3), a.has("profile"), a.num("step")?.unwrap_or(1))?
        }
        "grow" => grow::run(&mut e, &document(a, &t)?, a.num("prompt")?.unwrap_or(28160), gen_n.unwrap_or(128), a.has("profile"))?,
        "history-check" => {
            // nothing may depend on what was guessed or traded
            e.steady(false);
            let f = a.text("doc").ok_or("history-check needs --doc FILE")?;
            return crate::mix::history(&mut e, &t, &std::fs::read_to_string(f).map_err(|e| format!("{f}: {e}"))?, a.has("tight"), false);
        }
        "loss" => {
            let doc: Vec<u32> = t.bos.into_iter().chain(document(a, &t)?).take(a.num("prompt")?.unwrap_or(4096)).collect();
            grow::loss(&mut e, &doc, a.num("step")?.unwrap_or(0))?
        }
        _ => {
            // the text goes on, without the frame of a chat: that is what `chat` is for
            let p: Vec<u32> = t.bos.into_iter().chain(t.encode(a.pos.get(2).ok_or("which text shall go on?")?, true)).collect();
            answer(&mut e, &t, &p, gen_n.unwrap_or(256))?
        }
    }
    Ok(true)
}

/// Writes what follows `p` to the terminal.
pub fn answer(e: &mut dyn Model, t: &Tokenizer, p: &[u32], most: usize) -> Result<()> {
    let mut ids = vec![argmax(e.forward(p)?) as u32];
    let t0 = std::time::Instant::now();
    let (mut n, mut out) = (0, std::io::stdout().lock());
    while n < most && !t.eot.contains(&ids[n]) {
        let _ = out.write_all(t.piece(ids[n])).and_then(|_| out.flush());
        n += 1;
        if n == ids.len() {
            e.generate(ids[n - 1], &mut |l| argmax(l) as u32, &mut ids)?;
        }
    }
    println!("\n[{n} tokens, {:.1} tok/s]", n as f64 / t0.elapsed().as_secs_f64());
    Ok(())
}

/// Who is closer to the same sums without rounding, the engine or llama.cpp?
fn exact(e: &mut Net, g: &gguf::Gguf, dir: &Path, most: usize) -> Result<bool> {
    let v = e.about().vocab;
    let mut prompt = ids(&dir.join("prompt.i32"))?;
    prompt.truncate(most);
    e.reset()?;
    e.trace = Some(vec![]);
    let got = e.forward_all(&prompt)?;
    let ours = e.trace.take().unwrap();
    let t0 = std::time::Instant::now();
    let (states, want) = crate::exact::run(g, &e.spec, &prompt)?;
    println!("{} tokens without rounding took {:.0} s", prompt.len(), t0.elapsed().as_secs_f64());
    println!("state after a layer, error against it in %: Pascaline and llama.cpp");
    let n = e.spec.n;
    // the first token has values so large that they would hide all others
    let error = |a: &[f32], b: &[f32]| {
        let (d, s) = a[n..].iter().zip(&b[n..]).fold((0f64, 0f64), |(d, s), (a, b)| (d + (a - b).powi(2) as f64, s + (b * b) as f64));
        100.0 * (d / s).sqrt()
    };
    for (l, (o, s)) in ours.iter().zip(&states).enumerate().filter(|(l, _)| l % 5 == 0 || l + 1 == states.len()) {
        let r = reference(dir, "layers", &format!("l_out-{l}")).filter(|r| r.len() >= s.len());
        print!("  {l}: {:.2} {}", error(o, s), r.map_or("-".into(), |r| format!("{:.2}", error(&r[..s.len()], s))));
    }
    println!();
    let theirs = floats(&dir.join("logits.f32"))?;
    let next = &prompt[1..];
    let ok = tally(&want, &got, v, next).show("Pascaline", false);
    tally(&want, &theirs[..want.len()], v, next).show("llama.cpp", false);
    Ok(ok)
}

/// Every layer, all logits of a prompt, the text that follows, and a long text.
fn parity(e: &mut Net, dir: &Path) -> Result<bool> {
    let v = e.about().vocab;
    let prompt = ids(&dir.join("prompt.i32"))?;
    e.reset()?;
    e.trace = Some(vec![]);
    let got = e.forward_all(&prompt)?;
    let layers = e.trace.take().unwrap();
    let mut low = (1.0, 0);
    print!("state after every layer, cosine with llama.cpp:");
    for (l, g) in layers.iter().enumerate() {
        let Some(w) = reference(dir, "layers", &format!("l_out-{l}")).filter(|w| w.len() == g.len()) else { continue };
        let c = compare(g, &w).0;
        low = if c < low.0 { (c, l) } else { low };
        if l % 4 == 0 || l + 1 == layers.len() {
            print!("  {l}: {c:.5}");
        }
    }
    println!("  lowest {:.5} after layer {}", low.0, low.1);
    let want = floats(&dir.join("logits.f32"))?;
    let mut ok = tally(&want, &got, v, &prompt[1..]).show("prompt, batched", false);
    // small steps have other kernels than long batches; all of them must agree
    for step in [1, 2, 4, 7] {
        e.reset()?;
        let mut parts = vec![];
        for c in prompt.chunks(step) {
            parts.extend(e.forward_all(c)?);
        }
        ok &= tally(&got, &parts, v, &prompt[1..]).show(&format!("steps of {step}"), false);
    }
    let greedy = ids(&dir.join("greedy.i32"))?;
    e.reset()?;
    let mut text = vec![argmax(e.forward(&prompt)?) as u32];
    while text.len() < greedy.len() {
        e.generate(text[text.len() - 1], &mut |l| argmax(l) as u32, &mut text)?;
    }
    println!("greedy text        {}/{} tokens identical", text.iter().zip(&greedy).take_while(|(a, b)| a == b).count(), greedy.len());

    // a long text in batches of two sizes; every place with a reference ends a piece
    let (tokens, at) = (ids(&dir.join("long/tokens.i32"))?, ids(&dir.join("long/positions.i32"))?);
    let want = floats(&dir.join("long/logits.f32"))?;
    let next: Vec<u32> = at.iter().filter_map(|&p| tokens.get(p as usize + 1).copied()).collect();
    for step in [512, 200] {
        e.reset()?;
        let mut ends: Vec<usize> = at.iter().map(|&p| p as usize + 1).chain((step..tokens.len()).step_by(step)).collect();
        ends.sort_unstable();
        ends.dedup();
        let (mut got, mut pos) = (vec![], 0);
        for end in ends {
            let l = e.forward(&tokens[pos..end])?;
            if at.contains(&(end as u32 - 1)) {
                got.extend_from_slice(l);
            }
            pos = end;
        }
        let t = tally(&want, &got, v, &next);
        println!("KL after n tokens: {}", at.iter().zip(&t.kl).map(|(p, k)| format!("{}: {k:.4}", p + 1)).collect::<Vec<_>>().join("  "));
        ok &= t.show(&format!("long, {step} at once"), false);
    }
    println!("{}", if ok { "parity passed" } else { "parity FAILED" });
    Ok(ok)
}
