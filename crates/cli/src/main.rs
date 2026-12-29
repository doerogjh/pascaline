mod bench;
mod check;
mod doctor;
mod grow;
mod kbench;
mod mix;
mod moestress;
mod exact;
mod netcheck;
mod other;
mod parity;
mod screen;
mod serve;
mod soak;

use engine::{Engine, Options};
use gguf::tokenizer::Tokenizer;

const HELP: &str = "pascaline: local inference on one NVIDIA Pascal GPU (GTX 10 series, Titan X/Xp, Tesla P4/P40, Quadro P)

  pascaline doctor               tests this PC for about a minute and prints a report to paste into an issue
  pascaline models [model]       the models that were found and how they fit into this PC
  pascaline serve <model>        OpenAI and Anthropic API on http://127.0.0.1:8080, with live telemetry
      --web           also a page in the browser: choose a model, chat, watch the PC; the model may be left out
      --plain         log lines instead of the live screen, as when the output is no terminal
      --turbo         faster, for a little accuracy: experts in RAM that weigh under 10% are left out, the others come
                      one layer later (on Qwen4 they stay in their place). Without it every expert is computed exactly
      --port N        another port
      --thoughts N    most tokens of reasoning when a client sets no budget (Qwen 8192, others 2048 to 3072)
      --debug DIR     keep every request, the prompt made of it and the answer
  pascaline chat [model]         talk in the terminal, with the running server or with one of its own
  pascaline claude [arguments]   Claude Code with the running server; the arguments go to `claude`
  pascaline run <model> \"text\"   one answer
      --gen N         most tokens to generate (256)
  pascaline bench <model>        speed of reading a prompt, of the first token and of writing
      --prompt N      prompt length (512)   --gen N   generated tokens (128)   --reps N   runs (3)

A model is the path of a .gguf file or a part of its name.

  --models DIR        where to look for models, may be repeated
  --ctx N             context length (serve: 32768 for Qwen, 65536 for the others; else 32768)
  --expert-vram MIB   limit the experts' share of VRAM
  --cpu-isa NAME      code for the CPU's share of the work: auto, avx2 or baseline (every x86-64 CPU)
  --version           the version

Settings, all optional: ~/.config/pascaline/config, on Windows %APPDATA%\\pascaline\\config, lines of `key = value`
  models = DIR                 may be repeated
  cpu_isa = NAME               as --cpu-isa; PASCALINE_CPU_ISA does the same
  cpus = LIST                  CPUs of the worker threads, such as 2,3; PASCALINE_CPUS does the same
  max_memory_offset = MHZ      only for a card that misreads its memory at full speed: refuse to run at a higher clock offset
  memory_offset_command = ..   what the message then tells to do

Commands for work on Pascaline itself: pascaline dev";

const DEV: &str = "Commands for work on Pascaline itself: pascaline dev NAME

  kernel-check [net]             every GPU kernel against an FP32 reference; `net`: those of the models that are not Qwen
  kernel-bench [format]          weight throughput of the matrix kernels

For a card or a model that seems to compute wrongly:
  mm-soak [seconds]              one matrix product at a time, every result compared
  moe-stress [seconds]           repeats the expert path and compares every buffer with the first pass
  soak <model> [seconds]         repeats the same tokens, every logit must stay identical
  soak-layers <model> [tokens] [singles] [rounds]   which layer changes first
  soak-weights <model> [seconds] [one]              every matrix alone, wrong products counted (8 tokens, or one)
  soak-explain <model>           which stored bit explains a wrong row (Qwen3.5 9B only)
  weight-sums <model>            checksums of the weights in VRAM
  exchange-check <model>         moves experts for a while and compares the checksum of every expert

Accuracy:
  parity <model> <refs dir>      logits against llama.cpp
  exact <model> <refs dir>       both against the same sums without rounding, on the CPU (not for Qwen3.5 and later)
  loss <model> --doc FILE        how well the model predicts a text: mean of -ln p over its tokens
      --prompt N   how many tokens of it (4096)   --step N   size of the first piece, to see the effect of rounding
  history-check <model> --doc FILE   turns that continue a conversation against reading it again
      --tight    as if there was no RAM for copies of replaced conversations

Speed:
  bench <model> --profile        also the time of each part; --step N feeds known text N tokens at a time
  grow <model> --doc FILE        one text that gets longer: reading and writing speed at every length
      --prompt N   its length (28160)   --gen N   tokens written at each length (128)   --profile
  mix <model>                    speed on varied prompts
      --gen N   tokens per answer (200)   --routes FILE   write the chosen experts to a file
      --doc FILE  ask questions about this text instead
  learn <model>                  answers varied prompts to learn which experts are needed often
  ab <model> [refs dir]          ways to write answers against each other
      --ways LIST   in one argument, such as 'plain normal turbo'   --reps N   how often (1)
  audit <model> --doc FILE       a fixed series of speed and accuracy tests with one load
  hold <model>                   keep the weights loaded until Ctrl+C; other commands then start at once

  --any-clock          run although the settings forbid this GPU memory clock
  --no-guess           do not guess tokens with the prediction layer (MTP)
  --no-exchange        leave every expert where it is instead of moving the needed ones to VRAM
  --no-save            do not update the expert usage profile
  --sure PERCENT       check a guess only if the prediction layer is at least this sure (30)
  --way LIST           how answers are written, such as turbo or plain,d2,c0.5,r (see `mix.rs`)
  RUST_LOG=debug       log every request of the server";

struct Args {
    pos: Vec<String>,
    opt: Vec<(String, String)>,
}

impl Args {
    fn parse() -> Result<Args, String> {
        const FLAGS: [&str; 9] = ["turbo", "tight", "profile", "no-save", "no-guess", "no-exchange", "web", "any-clock", "plain"];
        const VALUES: [&str; 18] = ["cpu-isa", "port", "debug", "thoughts", "models", "prompt", "gen", "reps", "ctx", "expert-vram", "step", "sure", "routes", "doc", "docs", "set", "ways", "way"];
        let mut a = Args { pos: vec![], opt: vec![] };
        let mut it = std::env::args().skip(1);
        while let Some(s) = it.next() {
            match s.strip_prefix("--") {
                Some(k) if FLAGS.contains(&k) => a.opt.push((k.into(), String::new())),
                Some(k) if VALUES.contains(&k) => a.opt.push((k.into(), it.next().ok_or(format!("--{k} needs a value"))?)),
                Some(k) => return Err(format!("unknown option --{k}; `pascaline --help` lists them")),
                None => a.pos.push(s),
            }
        }
        Ok(a)
    }
    /// How to load a model.
    fn options(&self) -> Result<Options, String> {
        Ok(Options {
            ctx: self.num("ctx")?.unwrap_or(32768),
            max_expert_vram: self.num("expert-vram")?.map(|m| m << 20),
            guess: !self.has("no-guess"),
            exchange: !self.has("no-exchange"),
            turbo: self.has("turbo"),
            ..Default::default()
        })
    }
    fn has(&self, k: &str) -> bool {
        self.opt.iter().any(|o| o.0 == k)
    }
    fn text(&self, k: &str) -> Option<&str> {
        self.opt.iter().rfind(|o| o.0 == k).map(|o| &o.1[..])
    }
    fn num(&self, k: &str) -> Result<Option<usize>, String> {
        self.opt.iter().rfind(|o| o.0 == k).map(|o| o.1.parse().map_err(|_| format!("--{k}: \"{}\" is not a number", o.1))).transpose()
    }
}

fn main() {
    let code = match real() {
        Ok(ok) => !ok as i32,
        Err(e) => {
            eprintln!("error: {e}");
            1
        }
    };
    std::process::exit(code);
}

fn scope() -> Result<(), String> {
    if let Some(n) = memory::enter_no_swap_scope()? {
        eprintln!("note: {n}");
    }
    Ok(())
}

/// Sleeps until Ctrl+C or another signal to stop.
fn wait_for_signal() {
    let s = host::sys::Signals::block(false);
    while s.wait(60_000).is_none() {}
}

const ON_GPU: [&str; 4] = ["kernel-check", "kernel-bench", "moe-stress", "mm-soak"];
/// Those of the next list that need no `dev` in front.
const EVERYDAY: [&str; 2] = ["bench", "run"];
const WITH_MODEL: [&str; 18] = ["parity", "exact", "bench", "audit", "ab", "loss", "grow", "mix", "learn", "exchange-check", "history-check", "run", "hold", "soak", "soak-layers", "soak-weights", "soak-explain", "weight-sums"];

fn real() -> Result<bool, String> {
    let own: Vec<String> = std::env::args().skip(1).collect();
    // everything after it belongs to Claude Code
    if own.first().is_some_and(|s| s == "claude") {
        return serve::claude(&own[1..]);
    }
    if own.iter().any(|s| s == "--help" || s == "-h") {
        println!("{}", if own[0] == "dev" { DEV } else { HELP });
        return Ok(true);
    }
    if own.first().is_some_and(|s| s == "--version" || s == "-V") {
        println!("pascaline {}", env!("CARGO_PKG_VERSION"));
        return Ok(true);
    }
    let mut a = Args::parse()?;
    let dev = a.pos.first().is_some_and(|c| c == "dev");
    if dev {
        a.pos.remove(0);
        if a.pos.is_empty() {
            println!("{DEV}");
            return Ok(true);
        }
    }
    // before anything else: a mistake in the settings must not be found later
    host::choose(a.text("cpu-isa"))?;
    let cmd = a.pos.first().map(|s| s.as_str()).unwrap_or("");
    if !dev && !EVERYDAY.contains(&cmd) && (ON_GPU.contains(&cmd) || WITH_MODEL.contains(&cmd)) {
        return Err(format!("\"{cmd}\" is a command for work on Pascaline itself: pascaline dev {cmd}"));
    }
    match cmd {
        // tell what is wrong with the PC also when nothing may run
        "doctor" if a.pos.len() == 1 => return doctor::run(&a),
        "doctor-part" => return doctor::part(&a),
        "models" | "doctor" => return serve::models(&a),
        "serve" | "chat" => {
            scope()?;
            return if cmd == "serve" { serve::serve(&a) } else { serve::chat(&a) };
        }
        "" | "help" => {
            println!("{HELP}");
            return Ok(true);
        }
        _ if !ON_GPU.contains(&cmd) && !WITH_MODEL.contains(&cmd) => return Err(format!("there is no command \"{cmd}\"; `pascaline --help` lists them")),
        _ if a.has("any-clock") || std::env::var_os("ANY_CLOCK").is_some() => {}
        // without a limit in the settings every clock is fine, and the sensors are not needed
        _ if host::config::get()?.max_memory_offset.is_some() => serve::check_clock(&cuda::nvml::Sensors::open()?)?,
        _ => {}
    }
    if ON_GPU.contains(&cmd) {
        let g = cuda::Gpu::open()?;
        if (cmd, a.pos.get(1).map(|s| s.as_str())) == ("kernel-check", Some("net")) {
            return netcheck::run(&g, a.pos.get(2).map(|s| s.as_str()));
        }
        let k = kernels::Kernels::load()?;
        let arg = a.pos.get(1).map(|s| s.as_str());
        return match cmd {
            "kernel-check" => check::run(&g, &k),
            "kernel-bench" => kbench::run(&g, &k, arg),
            "mm-soak" => soak::product(&g, &k, arg.unwrap_or("1").parse().map_err(|_| "how many seconds?")?),
            _ => {
                let s = arg.unwrap_or("10").parse().map_err(|_| "how many seconds?")?;
                moestress::run(&g, &k, s, a.pos.get(2).map_or("chnb", |s| s.as_str()))
            }
        };
    }
    let model = serve::model(&a, a.pos.get(1).ok_or("which model? give the path of a .gguf file or a part of its name")?)?;
    scope()?;
    let opt = a.options()?;
    if cmd == "hold" {
        let held = Engine::hold(&model, &opt)?;
        println!("weights are loaded, Ctrl+C releases them");
        wait_for_signal();
        drop(held);
        return Ok(true);
    }
    let g = gguf::Gguf::open(&model)?;
    if g.s("general.architecture").is_some_and(|a| engine::net::ARCHS.contains(&a)) {
        return other::run(cmd, &a, &g, &model, &opt);
    }
    drop(g);
    let mut e = Engine::load(&model, &opt)?;
    e.adapt &= !["parity", "soak", "soak-layers", "soak-weights", "soak-explain", "weight-sums"].contains(&cmd);
    if let Some(p) = a.num("sure")? {
        e.draft_min = p as f32 / 100.0;
    }
    // for experiments, see `mix::way`
    if let Some(w) = a.text("way") {
        e.how = mix::way(&e, w)?;
    }
    let gen_n = a.num("gen")?;
    let ok = match cmd {
        "parity" => {
            let dirs = a.pos.get(2..).filter(|d| !d.is_empty()).ok_or("which reference directory?")?;
            let mut ok = true;
            for d in dirs {
                println!("== {d}");
                ok &= parity::run(&mut e, d.as_ref(), opt.exchange)?;
            }
            ok
        }
        "soak" => soak::run(&mut e, a.pos.get(2).map_or("10", |s| s.as_str()).parse().map_err(|_| "how many seconds?")?)?,
        "soak-layers" => {
            let n = |i: usize, d: usize| a.pos.get(i).map_or(Ok(d), |s| s.parse().map_err(|_| format!("\"{s}\" is not a number")));
            soak::layers(&mut e, n(2, 64)?, n(3, 0)?, n(4, 10)?)?
        }
        "soak-weights" => e.soak_weights(a.pos.get(2).map_or("10", |s| s.as_str()).parse().map_err(|_| "how many seconds?")?, if a.pos.len() > 3 { 1 } else { 8 })? == 0,
        "soak-explain" => {
            for l in [2, 9, 27] {
                println!("layer {l}");
                e.explain(l, 500)?;
            }
            true
        }
        "weight-sums" => soak::sums(&e).map(|_| true)?,
        "history-check" => {
            let t = Tokenizer::new(&e.gguf)?;
            let f = a.opt.iter().find(|o| o.0 == "doc").ok_or("history-check needs --doc FILE")?;
            e.adapt = false;
            mix::history(&mut e, &t, &std::fs::read_to_string(&f.1).map_err(|e| format!("{}: {e}", f.1))?, a.has("tight"), true)?
        }
        "exchange-check" => {
            let t = Tokenizer::new(&e.gguf)?;
            mix::check(&mut e, &t, gen_n.unwrap_or(100))?
        }
        "learn" | "mix" => {
            let t = Tokenizer::new(&e.gguf)?;
            let file = a.opt.iter().find(|o| o.0 == "routes").map(|o| o.1.clone());
            e.routes = file.is_some().then(Vec::new);
            let doc = match a.opt.iter().find(|o| o.0 == "doc") {
                Some((_, f)) => std::fs::read_to_string(f).map_err(|e| format!("{f}: {e}"))? + "\n\n",
                None => String::new(),
            };
            mix::run(&mut e, &t, if !doc.is_empty() { "doc" } else if cmd == "mix" { "test" } else { cmd }, gen_n.unwrap_or(200), &doc)?;
            if let (Some(f), Some(r)) = (file, e.routes.take()) {
                std::fs::write(&f, r).map_err(|e| format!("{f}: {e}"))?;
            }
            true
        }
        "loss" => {
            let f = a.opt.iter().find(|o| o.0 == "doc").ok_or("loss needs --doc FILE")?;
            let doc = Tokenizer::new(&e.gguf)?.encode(&std::fs::read_to_string(&f.1).map_err(|e| format!("{}: {e}", f.1))?, false);
            grow::loss(&mut e, &doc[..doc.len().min(a.num("prompt")?.unwrap_or(4096))], a.num("step")?.unwrap_or(0))?;
            true
        }
        "grow" => {
            let f = a.opt.iter().find(|o| o.0 == "doc").ok_or("grow needs --doc FILE")?;
            let doc = Tokenizer::new(&e.gguf)?.encode(&std::fs::read_to_string(&f.1).map_err(|e| format!("{}: {e}", f.1))?, false);
            grow::run(&mut e, &doc, a.num("prompt")?.unwrap_or(28160), gen_n.unwrap_or(128), a.has("profile"))?;
            true
        }
        "ab" => {
            let t = Tokenizer::new(&e.gguf)?;
            // a reference directory: parity first, in the same load
            if let Some(d) = a.pos.get(2) {
                parity::run(&mut e, d.as_ref(), opt.exchange)?;
                (e.adapt, e.how) = (opt.exchange, engine::How::normal(&e.cfg));
            }
            for set in a.text("set").unwrap_or("test").split(',') {
                println!("\n## {set}");
                mix::ab(&mut e, &t, gen_n.unwrap_or(128), a.num("reps")?.unwrap_or(1), set, a.text("ways").unwrap_or("plain normal turbo"))?;
            }
            // --docs NAME=FILE,..: the loss of the ways that change the numbers, token by token into the folder NAME
            if let Some((_, f)) = a.opt.iter().find(|o| o.0 == "docs") {
                unsafe {
                    std::env::set_var("PASCALINE_PIECE", "2");
                    std::env::set_var("PASCALINE_ADAPT", "1");
                }
                for (name, file) in f.split(',').filter_map(|p| p.split_once('=')) {
                    let doc = t.encode(&std::fs::read_to_string(file).map_err(|e| format!("{file}: {e}"))?, false);
                    for (way, how) in [("0", "plain"), ("weak", "s0.1"), ("turbo", "turbo")] {
                        println!("\n## {name}: {way}");
                        e.how = mix::way(&e, how)?;
                        unsafe { std::env::set_var("PASCALINE_LOSSES", format!("{name}/adapt-{way}.txt")) };
                        grow::loss(&mut e, &doc[..doc.len().min(3072)], 0)?;
                    }
                }
            }
            true
        }
        "audit" => {
            // a fixed series of speed and accuracy tests, with the weights loaded once
            let t = Tokenizer::new(&e.gguf)?;
            let f = a.opt.iter().find(|o| o.0 == "doc").ok_or("audit needs --doc FILE")?;
            let doc = t.encode(&std::fs::read_to_string(&f.1).map_err(|e| format!("{}: {e}", f.1))?, false);
            for (skip, guess) in [(0.0, true), (0.0, false), (9.0, true), (9.0, false)] {
                println!("\n## bench, experts below {skip} left out, guesses {guess}");
                (e.how.skip, e.speculate) = (skip, guess);
                bench::run(&mut e, &t, 512, 256, 2, true, 1)?;
            }
            (e.how.skip, e.speculate) = (0.0, true);
            for n in [2, 3, 4, 6, 8] {
                println!("\n## step {n}");
                bench::run(&mut e, &t, 512, 240, 1, true, n)?;
            }
            for (skip, depth) in [(0.0, 1), (0.0, 2), (0.0, 3), (0.1, 1), (9.0, 1)] {
                println!("\n## mix, below {skip} left out, up to {depth} guesses");
                (e.how.skip, e.how.depth) = (skip, depth);
                mix::run(&mut e, &t, "test", 200, "")?;
            }
            e.how = mix::way(&e, "plain")?;
            println!("\n## grow");
            grow::run(&mut e, &doc, 28160, 200, true)?;
            unsafe {
                std::env::set_var("PASCALINE_PIECE", "2");
                std::env::set_var("PASCALINE_ADAPT", "1");
            }
            for skip in [0.0, 0.1, 9.0] {
                println!("\n## loss, below {skip} left out");
                e.how.skip = skip;
                unsafe { std::env::set_var("PASCALINE_LOSSES", format!("losses-{skip}.txt")) };
                grow::loss(&mut e, &doc[..3584], 0)?;
            }
            true
        }
        "bench" => {
            let t = Tokenizer::new(&e.gguf)?;
            bench::run(&mut e, &t, a.num("prompt")?.unwrap_or(512), gen_n.unwrap_or(128), a.num("reps")?.unwrap_or(3), a.has("profile"), a.num("step")?.unwrap_or(1))?;
            true
        }
        _ => {
            let t = Tokenizer::new(&e.gguf)?;
            let text = a.pos.get(2).ok_or("what should the model answer?")?;
            let p = t.encode(&format!("<|im_start|>user\n{text}<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n"), true);
            other::answer(&mut e, &t, &p, gen_n.unwrap_or(256))?;
            true
        }
    };
    if !a.has("no-save") && !["soak", "soak-layers", "weight-sums", "mix", "audit", "ab", "grow", "exchange-check", "history-check"].contains(&cmd) {
        e.save_usage()?;
    }
    Ok(ok)
}
