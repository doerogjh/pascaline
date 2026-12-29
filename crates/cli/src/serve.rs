//! The everyday commands: `serve`, `chat` and `models`.
use crate::Args;
use crate::screen::{self, Screen};
use cuda::nvml::Sensors;
use serde_json::{Value as Json, json};
use server::worker::Command;
use server::{Server, fit, worker};
use std::collections::VecDeque;
use std::io::{BufRead, BufReader, IsTerminal, Read, Write};
use std::net::{Shutdown, TcpStream};
use std::path::{Path, PathBuf};
use host::sys::{Signal, Signals};
use std::sync::atomic::{AtomicBool, Ordering::*};
use std::sync::{Arc, Mutex};
use std::time::{Duration, Instant};

type Result<T> = std::result::Result<T, String>;

pub const PORT: usize = 8080;
const GIB: f64 = (1u64 << 30) as f64;

/// Refuses to use the GPU while its memory runs faster than the owner's settings allow. Some cards misread bits at full speed,
/// and that ends in a fault that takes the desktop down. Without the setting every clock is fine.
pub fn check_clock(s: &Sensors) -> Result<()> {
    let c = host::config::get()?;
    let Some(most) = c.max_memory_offset else { return Ok(()) };
    let (_, m) = s.offsets().map_err(|e| format!("{e}, but the settings limit the memory clock (max_memory_offset = {most})"))?;
    if m <= most {
        return Ok(());
    }
    Err(format!(
        "the GPU memory clock offset is {m} MHz, and `max_memory_offset` in the settings allows at most {most}. That limit is for a card that misreads its memory at higher clocks, a fault that can take the desktop down.\n       Lower it first (it lasts until the next boot):  {}\n       Or accept the risk with --any-clock",
        c.memory_offset_command.clone().unwrap_or(format!("sudo lab/gpu-clocks.py 0 {most}   (in Pascaline's source directory)"))
    ))
}

/// Where to look for models: --models, the settings, or the usual places.
fn dirs(a: &Args) -> Result<Vec<PathBuf>> {
    let own: Vec<PathBuf> = a.opt.iter().filter(|o| o.0 == "models").map(|o| PathBuf::from(&o.1)).collect();
    if !own.is_empty() {
        return Ok(own);
    }
    let set = &host::config::get()?.models;
    if !set.is_empty() {
        return Ok(set.clone());
    }
    let home = host::config::home()?;
    Ok(vec![home.join("models"), host::config::data()?.join("models"), home.join(".lmstudio/models"), home.join(".cache/huggingface/hub")])
}

/// A path, or a part of the name of one model on the disks.
pub fn model(a: &Args, name: &str) -> Result<PathBuf> {
    let p = PathBuf::from(name);
    if p.exists() {
        return Ok(p);
    }
    let all = fit::find(&dirs(a)?);
    let mut hit: Vec<_> = all.iter().filter(|p| p.to_string_lossy().to_lowercase().contains(&name.to_lowercase())).collect();
    match hit.len() {
        1 => Ok(hit.remove(0).clone()),
        0 => Err(format!("{name}: no such file, and no model has this in its name. `pascaline models` lists those that were found; --models DIR or a line `models = DIR` in {} adds a place", host::config::path()?.display())),
        _ => Err(format!("\"{name}\" fits several models:\n{}", hit.iter().map(|p| format!("  {}", p.display())).collect::<Vec<_>>().join("\n"))),
    }
}

fn clock() -> String {
    host::clock::format(host::clock::now(), "%T")
}

/// `--port`, or 8080.
fn port(a: &Args) -> Result<u16> {
    let p = a.num("port")?.unwrap_or(PORT);
    u16::try_from(p).ok().filter(|&p| p > 0).ok_or(format!("--port: {p} is not a port"))
}

/// Starts the engine thread and the server.
fn start(a: &Args, web: bool, log: Box<dyn Fn(&str) + Send + Sync>) -> Result<(Arc<Server>, std::thread::JoinHandle<()>)> {
    let sensors = Sensors::open()?;
    if !a.has("any-clock") {
        check_clock(&sensors)?;
    }
    let port = port(a)?;
    let dir = a.opt.iter().find(|o| o.0 == "debug").map(|o| PathBuf::from(&o.1));
    let debug = if dir.is_some() || std::env::var("RUST_LOG").is_ok_and(|v| v.contains("debug")) { Some(server::debug::Debug::new(dir)?) } else { None };
    let (engine, thread) = worker::start()?;
    let s = Arc::new(Server { engine, sensors, port, options: engine::Options { ctx: a.num("ctx")?.unwrap_or(0), ..a.options()? }, web, dirs: dirs(a)?, log, speeds: Mutex::new(fit::Speeds::open()), connections: Default::default(), debug, thoughts: a.num("thoughts")?, names: Default::default(), monitor: Default::default() });
    s.listen()?;
    Ok((s, thread))
}

/// Ends the program now. Loading cannot be interrupted otherwise, and an orderly exit would wait for the driver.
fn leave() -> ! {
    host::sys::exit_now(130)
}

fn stop(s: &Server, thread: std::thread::JoinHandle<()>) -> Result<()> {
    if s.engine.shared.live.lock().unwrap().loading.is_some() {
        let _ = s.speeds.lock().unwrap().save();
        leave();
    }
    s.engine.send(Command::Quit)?;
    thread.join().map_err(|_| "the engine thread crashed")?;
    s.speeds.lock().unwrap().save()
}

fn gib(b: usize) -> String {
    format!("{:.1}", b as f64 / GIB)
}

/// Columns and lines of the terminal.
fn size() -> (usize, usize) {
    host::sys::terminal_size().unwrap_or((100, 40))
}

pub fn serve(a: &Args) -> Result<bool> {
    let signals = Signals::block(true);
    let web = a.has("web");
    let first = match a.pos.get(1) {
        Some(m) => Some(model(a, m)?),
        None if web => None,
        None => return Err("which model? give the path of a .gguf file or a part of its name, or choose one in the browser with --web".into()),
    };
    let lines = Arc::new(Mutex::new(VecDeque::new()));
    let l = lines.clone();
    let (s, thread) = start(a, web, Box::new(move |t| l.lock().unwrap().push_back(format!("{}  {t}", clock()))))?;
    println!("pascaline  http://127.0.0.1:{}  (OpenAI: /v1, Anthropic: /v1/messages){}{}", s.port, if s.options.turbo { "  turbo" } else { "" }, if web { "\nopen that address in a browser to choose a model and to chat" } else { "" });
    if let Some(p) = first {
        s.load(p, s.options.ctx)?;
    }
    // on a terminal a picture, everywhere else, or with --plain, one line for everything that happens
    let live = std::io::stdout().is_terminal() && !a.has("plain") && host::sys::terminal_codes();
    if web || live {
        server::monitor::watch(&s);
    }
    let mut screen = live.then(Screen::open);
    if live {
        // both would write into the middle of the picture
        cuda::on_abandon(screen::close);
        let l = lines.clone();
        std::panic::set_hook(Box::new(move |i| {
            let text = format!("{}  the program failed: {}", clock(), i.to_string().replace('\n', " "));
            // the main thread draws the picture, so nobody would see it there
            if std::thread::current().name() == Some("main") {
                screen::close();
                eprintln!("{text}");
            } else {
                l.lock().unwrap_or_else(|e| e.into_inner()).push_back(text);
            }
        }));
    }
    // what the screen shows as its log, and what is printed when it closes
    let (mut events, mut all): (Vec<String>, VecDeque<String>) = (vec![], VecDeque::new());
    let (mut told, mut loaded, mut ticks) = (String::new(), false, 0);
    let mut out = std::io::stdout();
    let mut ok = true;
    loop {
        let got = signals.wait(250);
        if got == Some(Signal::Suspend) {
            let busy = {
                let l = s.engine.shared.live.lock().unwrap();
                l.running + l.waiting > 0 || l.loading.is_some()
            };
            // a stopped program could not watch the GPU any more
            if !busy {
                drop(screen.take());
                host::sys::suspend();
                screen = live.then(Screen::open);
            }
            continue;
        }
        let done = got.is_some();
        if thread.is_finished() {
            // without an engine every request would fail for ever
            drop(screen.take());
            lines.lock().unwrap_or_else(|e| e.into_inner()).iter().for_each(|l| eprintln!("{l}"));
            return Err("the engine stopped unexpectedly, so the server ends too".into());
        }
        let mut new: Vec<String> = lines.lock().unwrap().drain(..).collect();
        let (state, error, mode) = {
            let l = s.engine.shared.live.lock().unwrap();
            (l.loading.clone(), l.error.clone(), l.mode)
        };
        let now = s.engine.shared.model().is_some();
        if now != loaded {
            loaded = now;
            new.push(format!("{}  {}", clock(), if now { format!("the model is ready, mode: {mode}") } else { "the model was unloaded".into() }));
        }
        // the picture shows the progress of loading
        let news = error.map(|e| format!("error: {e}")).or(state.filter(|_| !live)).unwrap_or_default();
        if news != told {
            if !news.is_empty() {
                new.push(format!("{}  {news}", clock()));
            }
            told = news;
        }
        let written = match &screen {
            Some(x) => {
                // answers have their own table
                events.extend(new.iter().filter(|l| !l.contains("  answered: ")).cloned());
                events.drain(..events.len().saturating_sub(20));
                all.extend(new);
                all.drain(..all.len().saturating_sub(1000));
                x.draw(&s, &events, size())
            }
            None => new.iter().try_for_each(|l| writeln!(out, "{l}")).and_then(|_| out.flush()).is_ok(),
        };
        if !written || done {
            break;
        }
        // nothing to choose another model with: the program has no use any more
        if !web && !now && told.starts_with("error") {
            ok = false;
            break;
        }
        ticks += 1;
        if ticks % 240 == 0 {
            // a full disk is no reason to stop
            if let Err(e) = s.speeds.lock().unwrap().save() {
                (s.log)(&format!("the measured speeds were not saved: {e}"));
            }
        }
    }
    if screen.take().is_some() {
        let _ = all.iter().try_for_each(|l| writeln!(out, "{l}"));
    }
    // the terminal may be gone already
    let _ = writeln!(out, "stopping");
    stop(&s, thread)?;
    Ok(ok)
}

/// The connection of an answer that another thread may cut.
#[derive(Default)]
struct Line {
    c: Mutex<Option<TcpStream>>,
    cut: AtomicBool,
}

impl Line {
    fn cut(&self) {
        if let Some(c) = self.c.lock().unwrap().take() {
            self.cut.store(true, Release);
            let _ = c.shutdown(Shutdown::Both);
        }
    }
}

/// One request to a server on this computer. Gives the lines of the answer's body one by one.
fn ask(port: u16, method: &str, path: &str, body: Option<&Json>, line: Option<&Line>, mut each: impl FnMut(&str)) -> Result<u16> {
    let err = |e: std::io::Error| e.to_string();
    let mut c = TcpStream::connect(("127.0.0.1", port)).map_err(err)?;
    if let Some(l) = line {
        l.cut.store(false, Release);
        *l.c.lock().unwrap() = Some(c.try_clone().map_err(err)?);
    }
    let b = body.map_or(String::new(), |b| b.to_string());
    write!(c, "{method} {path} HTTP/1.1\r\nHost: 127.0.0.1:{port}\r\nContent-Type: application/json\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{b}", b.len()).map_err(err)?;
    let mut r = BufReader::new(c);
    let mut l = String::new();
    r.read_line(&mut l).map_err(err)?;
    let status = l.split(' ').nth(1).and_then(|s| s.parse().ok()).ok_or("no HTTP answer")?;
    let mut len = None;
    loop {
        l.clear();
        if r.read_line(&mut l).map_err(err)? == 0 || l.trim().is_empty() {
            break;
        }
        if let Some(n) = l.to_lowercase().strip_prefix("content-length:") {
            len = n.trim().parse::<u64>().ok();
        }
    }
    let r = &mut r;
    let mut r: Box<dyn BufRead> = match len {
        Some(n) => Box::new(r.take(n)),
        None => Box::new(r),
    };
    loop {
        l.clear();
        match r.read_line(&mut l) {
            Ok(0) => break,
            Ok(_) => each(l.trim_end()),
            // hung up on purpose
            Err(_) if line.is_some_and(|l| l.cut.load(Acquire)) => break,
            Err(e) => return Err(err(e)),
        }
    }
    Ok(status)
}

pub fn get(port: u16, path: &str) -> Result<Json> {
    let mut t = String::new();
    ask(port, "GET", path, None, None, |l| t += l)?;
    serde_json::from_str(&t).map_err(|e| e.to_string())
}

/// Starts Claude Code with the running server. Variables in the shell are not enough: the `env` block of `~/.claude/settings.json`
/// wins over them, and only `--settings` wins over that block.
pub fn claude(args: &[String]) -> Result<bool> {
    let (port, args) = match args {
        [k, v, rest @ ..] if k == "--port" => (v.parse().map_err(|_| format!("--port: {v} is not a port"))?, rest),
        _ => (PORT as u16, args),
    };
    let s = get(port, "/api/status").map_err(|_| format!("no server is running at port {port}; start one first: pascaline serve <model>. For another port: pascaline claude --port N"))?;
    let ctx = s.pointer("/model/ctx").or(s.pointer("/ctx")).and_then(|c| c.as_u64()).unwrap_or(32768);
    // tokens that one answer may have
    let most = 8192.min(ctx / 4);
    let mut env = json!({
        "ANTHROPIC_BASE_URL": format!("http://127.0.0.1:{port}"),
        "ANTHROPIC_AUTH_TOKEN": "local",
        "ANTHROPIC_API_KEY": "",
        "CLAUDE_CODE_MAX_OUTPUT_TOKENS": most.to_string(),
        // it takes 200000 tokens for granted with the name below; it has to summarize long before that
        "CLAUDE_AUTOCOMPACT_PCT_OVERRIDE": ((ctx - most - ctx / 32) * 100 / (200_000 - most)).to_string(),
        "CLAUDE_CODE_DISABLE_NONESSENTIAL_TRAFFIC": "1",
    });
    for k in ["ANTHROPIC_MODEL", "ANTHROPIC_SMALL_FAST_MODEL", "ANTHROPIC_DEFAULT_OPUS_MODEL", "ANTHROPIC_DEFAULT_SONNET_MODEL", "ANTHROPIC_DEFAULT_HAIKU_MODEL"] {
        // a name it does not know brings a warning with every start; the server answers to any name
        env[k] = "claude-sonnet-4-6".into();
    }
    let mut more: Vec<&str> = vec![];
    if ctx < 60_000 {
        // its tools and instructions take 22 000 tokens; without the ones for fleets of agents and for its own notes, 11 000
        env["CLAUDE_CODE_DISABLE_AUTO_MEMORY"] = "1".into();
        if !args.iter().any(|a| a == "--tools" || a.starts_with("--tools=")) {
            more.extend(["--tools", "Bash,Read,Edit,Write,Skill,ToolSearch"]);
        }
    }
    let start = |name: &str| host::sys::become_program(std::process::Command::new(name).args(&more).arg("--settings").arg(json!({"env": env}).to_string()).args(args));
    let mut e = start("claude");
    if cfg!(windows) && e.kind() == std::io::ErrorKind::NotFound {
        // as npm installs it there
        e = start("claude.cmd");
    }
    Err(format!("claude did not start: {e}"))
}

/// The output is a terminal that understands escape codes.
fn terminal() -> bool {
    static YES: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *YES.get_or_init(|| std::io::stdout().is_terminal() && host::sys::terminal_codes())
}

fn colors() -> bool {
    static YES: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *YES.get_or_init(|| terminal() && std::env::var_os("NO_COLOR").is_none_or(|v| v.is_empty()))
}

/// Text in bold (1) or faint (2), if this is a terminal.
fn ink(code: &str, t: &str) -> String {
    if colors() { format!("\x1b[{code}m{t}\x1b[0m") } else { t.into() }
}

/// Goes back to the start of the line and erases it, where that is possible.
fn again() -> &'static str {
    if terminal() { "\r\x1b[K" } else { "" }
}

/// A chat in the terminal. Uses the server that is running already, or starts one of its own.
pub fn chat(a: &Args) -> Result<bool> {
    let signals = Signals::block(false);
    let port = port(a)?;
    let running = get(port, "/v1/models").ok();
    let mut own = None;
    match (&running, a.pos.get(1)) {
        (Some(_), Some(m)) => {
            let have = get(port, "/api/status")?;
            if have.pointer("/model/path").and_then(|p| p.as_str()) != model(a, m)?.to_str() {
                return Err(format!("another model is running at port {port}; use `pascaline chat` for it, or stop it first"));
            }
        }
        (Some(_), None) => {}
        (None, None) => return Err("no server is running; which model should be loaded? give the path of a .gguf file or a part of its name".into()),
        (None, Some(m)) => {
            let p = model(a, m)?;
            let (s, t) = start(a, false, Box::new(|_| {}))?;
            s.load(p, s.options.ctx)?;
            own = Some((s, t));
        }
    }
    let mut out = std::io::stdout();
    loop {
        let s = get(port, "/api/status")?;
        match (&s["model"], s["loading"].as_str(), s["error"].as_str()) {
            (m, _, _) if m.is_object() => {
                println!("{}{}  ctx {}", again(), m["name"].as_str().unwrap_or(""), m["ctx"]);
                break;
            }
            (_, Some(l), _) => print!("{}{l}{}", again(), if again().is_empty() { "\n" } else { "" }),
            (_, _, Some(e)) => return Err(e.into()),
            _ => return Err("the server has no model loaded".into()),
        }
        let _ = out.flush();
        if own.as_ref().is_some_and(|o| o.1.is_finished()) {
            return Err("the engine stopped unexpectedly".into());
        }
        if signals.wait(300).is_some() {
            let _ = writeln!(out);
            leave();
        }
    }
    println!("{}", ink("2", "/new forget the conversation   /think on|off|low|high|max   /budget N most tokens of reasoning   /stats   /quit   Ctrl+C stops an answer"));
    // Ctrl+C cuts the connection, and the server stops working on the answer
    let line = Arc::new(Line::default());
    let (cut, answering) = (line.clone(), Arc::new(AtomicBool::new(false)));
    let busy = answering.clone();
    let quit = own.as_ref().map(|o| o.0.clone());
    std::thread::spawn(move || {
        loop {
            if signals.wait(60_000).is_none() {
                continue;
            }
            if busy.load(Acquire) {
                cut.cut();
            } else {
                let _ = writeln!(std::io::stdout());
                if let Some(s) = &quit {
                    let _ = s.speeds.lock().unwrap().save();
                    let _ = s.engine.send(Command::Quit);
                    // it has nothing else to do and saves its usage profile first
                    let t = Instant::now();
                    while s.engine.shared.model().is_some() && t.elapsed() < Duration::from_secs(5) {
                        std::thread::sleep(Duration::from_millis(20));
                    }
                }
                std::process::exit(0);
            }
        }
    });
    let mut talk: Vec<Json> = vec![];
    let (mut effort, mut budget): (Option<String>, Option<usize>) = (None, None);
    let mut input = std::io::stdin().lock();
    loop {
        print!("\n{}", ink("1", "> "));
        let _ = out.flush();
        let mut l = String::new();
        if input.read_line(&mut l).map_err(|e| e.to_string())? == 0 {
            break;
        }
        // a line that ends with \ goes on
        while let Some(n) = l.trim_end_matches(['\r', '\n']).strip_suffix('\\').map(str::len) {
            l.truncate(n);
            l.push('\n');
            print!("  ");
            let _ = out.flush();
            if input.read_line(&mut l).map_err(|e| e.to_string())? == 0 {
                break;
            }
        }
        let l = l.trim();
        match l.split_once(' ').unwrap_or((l, "")) {
            ("", _) => continue,
            ("/quit" | "/exit", _) => break,
            ("/new", _) => {
                talk.clear();
                println!("a new conversation");
                continue;
            }
            ("/think", e) => {
                match e {
                    "on" => {
                        effort = None;
                        println!("reasoning: on");
                    }
                    "off" | "low" | "high" | "max" => {
                        effort = Some(e.into());
                        println!("reasoning: {e}");
                    }
                    _ => println!("/think on, off, low, high or max"),
                }
                continue;
            }
            ("/budget", n) => {
                budget = n.trim().parse().ok();
                println!("{}", budget.map_or("the server's own limit for reasoning".into(), |n| format!("at most {n} tokens of reasoning")));
                continue;
            }
            ("/stats", _) => {
                println!("{}", serde_json::to_string_pretty(&get(port, "/api/status")?).unwrap_or_default());
                continue;
            }
            (c, _) if c.starts_with('/') && !c[1..].contains('/') => {
                println!("unknown command {c}");
                continue;
            }
            _ => {}
        }
        talk.push(json!({"role": "user", "content": l}));
        let mut b = json!({"messages": talk, "stream": true, "stream_options": {"include_usage": true}});
        if let Some(e) = &effort {
            b["reasoning_effort"] = e.as_str().into();
        }
        if let Some(n) = budget {
            b["thinking_budget"] = n.into();
        }
        let (mut said, mut thought, mut stats, mut failed) = (String::new(), String::new(), Json::Null, None);
        answering.store(true, Release);
        let r = ask(port, "POST", "/v1/chat/completions", Some(&b), Some(&line), |l| {
            let Ok(j) = serde_json::from_str::<Json>(l.strip_prefix("data: ").unwrap_or(l)) else { return };
            if let Some(e) = j.pointer("/error/message") {
                failed = e.as_str().map(String::from);
            }
            if j["timings"].is_object() {
                stats = j;
                return;
            }
            let d = |k: &str| j.pointer(&format!("/choices/0/delta/{k}")).and_then(|t| t.as_str()).unwrap_or("");
            if !d("reasoning_content").is_empty() {
                thought += d("reasoning_content");
                print!("{}", ink("2", d("reasoning_content")));
            }
            if !d("content").is_empty() {
                if said.is_empty() && !thought.is_empty() {
                    print!("\n\n");
                }
                said += d("content");
                print!("{}", d("content"));
            }
            let _ = std::io::stdout().flush();
        });
        answering.store(false, Release);
        println!();
        if let Some(e) = failed.or(r.err()) {
            println!("error: {e}");
            talk.pop();
            continue;
        }
        talk.push(json!({"role": "assistant", "content": said, "reasoning_content": thought}));
        if stats.is_object() {
            let (t, live) = (&stats["timings"], get(port, "/api/status")?);
            let f = |v: &Json| v.as_f64().unwrap_or(0.0);
            let line = format!(
                "[prefill {:.0} tok/s, decode {:.1} tok/s, TTFT {:.2} s, {} + {} tokens, VRAM {} GiB, {} C]",
                f(&t["prompt_per_second"]),
                f(&t["predicted_per_second"]),
                f(&live["last"]["ttft_ms"]) / 1e3,
                stats.pointer("/usage/prompt_tokens").unwrap_or(&Json::Null),
                stats.pointer("/usage/completion_tokens").unwrap_or(&Json::Null),
                gib(f(&live["gpu"]["vram_used"]) as usize),
                live["gpu"]["celsius"]
            );
            println!("{}", ink("2", &line));
        } else {
            println!("{}", ink("2", "[stopped]"));
        }
    }
    if let Some((s, t)) = own {
        stop(&s, t)?;
    }
    Ok(true)
}

/// How the models that were found fit into this PC, or where one of them would go.
pub fn models(a: &Args) -> Result<bool> {
    let mut good = true;
    let ram = memory::ram_available();
    let free = format!("{} of {} GiB of RAM", gib(ram), gib(memory::ram_total()));
    // the files can be looked at on a PC that cannot run them
    let card = Sensors::open().map(|s| s.read());
    let r = match &card {
        Ok(r) => {
            println!("{} of {} GiB of VRAM and {free} are free", gib(r.vram_free), gib(r.vram_total));
            *r
        }
        Err(e) => {
            println!("no graphics card to run them: {e}\n{free} are free");
            Default::default()
        }
    };
    let ctx = a.num("ctx")?.unwrap_or(0);
    let files = match a.pos.get(1) {
        Some(m) => vec![model(a, m)?],
        None => fit::find(&dirs(a)?),
    };
    let speeds = fit::Speeds::open();
    println!("context {}", if ctx > 0 { ctx.to_string() } else { "32768 for Qwen, 65536 for the others".into() });
    // what a running server would give back
    let (mut vram, mut ram) = (r.vram_free, ram);
    if let Ok(s) = get(port(a)?, "/api/status")
        && let Some(m) = s["memory"].as_object().filter(|m| m["dense"].as_u64() > Some(0))
    {
        let sum = |k: &[&str]| k.iter().filter_map(|k| m[*k].as_u64()).sum::<u64>() as usize;
        vram += sum(&["dense", "cache", "work", "experts_vram"]) + engine::CONTEXT;
        ram += sum(&["experts_ram", "embeddings"]);
        println!("  a server is running with {}; its memory counts as free here", s.pointer("/model/name").and_then(|n| n.as_str()).unwrap_or("a model"));
    }
    for f in &files {
        let mut j = fit::look(f, ctx, vram, ram, &speeds);
        if card.is_err() && j["runs"] == json!(true) {
            // how much of it would fit where depends on the card
            j = json!({"name": j["name"], "bytes": j["bytes"], "architecture": j["architecture"], "formats": j["formats"], "runs": false, "problem": "there is no graphics card for it here; its architecture is supported"});
        }
        report(&j, f, files.len() == 1);
        good &= files.len() > 1 || j["problem"].is_null();
    }
    if files.is_empty() {
        println!("no .gguf files in {}", dirs(a)?.iter().map(|d| d.display().to_string()).collect::<Vec<_>>().join(", "));
        println!("--models DIR looks elsewhere; a line `models = DIR` in {} does so always", host::config::path()?.display());
    }
    if files.len() > 1 {
        println!("\n`pascaline models <name>` shows where one model would go");
    }
    Ok(good)
}

fn report(j: &Json, path: &Path, long: bool) {
    let n = |p: &str| j.pointer(p).and_then(|v| v.as_f64()).unwrap_or(0.0);
    println!("\n  {}", j["name"].as_str().unwrap_or(""));
    println!("    {:.1} GiB, {}, {}", n("/bytes") / GIB, j["architecture"].as_str().unwrap_or("?"), j["formats"].as_str().unwrap_or("?"));
    if long {
        println!("    {}", path.display());
    }
    let row = |what: &str, bytes: f64| println!("      {what:<34}{:>7.2} GiB", bytes / GIB);
    if j["runs"] == json!(true) {
        let used: f64 = ["dense", "experts", "cache", "work"].iter().map(|k| n(&format!("/vram/{k}"))).sum();
        if long {
            println!("    VRAM, {:.2} GiB free", n("/vram/free") / GIB);
            row("weights that every token needs", n("/vram/dense"));
            if j["moe"] == json!(true) {
                row(&format!("experts, {} of {}", n("/experts/in_vram"), n("/experts/total")), n("/vram/experts"));
            }
            row("context and state", n("/vram/cache"));
            row("work buffers", n("/vram/work"));
            row("kept free for the desktop", n("/vram/reserve"));
            println!("    a token reads {:.2} GiB of weights", n("/touched") / GIB);
            println!("    RAM, {:.2} GiB available", n("/ram/available") / GIB);
            row("experts", n("/ram/experts"));
            row("embeddings", n("/ram/embeddings"));
            row("must stay available", n("/ram/keep"));
        } else {
            println!("    VRAM {:.1} GiB, RAM {:.1} GiB", used / GIB, (n("/ram/experts") + n("/ram/embeddings")) / GIB);
        }
        if let Some(h) = j.pointer("/experts/hits").and_then(|h| h.as_f64()) {
            println!("    {:.1}% of the experts a token needs are in VRAM from the start", 100.0 * h);
        }
    }
    if j["runs"] == json!(true) && j["problem"].is_null() {
        let from = |k: &str| if j["speed"][k] == json!(true) { "measured" } else { "estimate" };
        println!("    prefill {:.0} tok/s ({}), decode {:.0} tok/s ({})", n("/speed/prefill"), from("prefill_measured"), n("/speed/decode"), from("decode_measured"));
    } else if j["size"].is_object() {
        row("weights that every token needs", n("/size/dense"));
        row("experts", n("/size/experts"));
        row("embeddings", n("/size/embeddings"));
    }
    match (j["held"] == json!(true), j["problem"].as_str()) {
        (_, Some(p)) => println!("    does not run: {p}"),
        (true, _) => println!("    runs, `pascaline dev hold` has it loaded"),
        _ => println!("    runs"),
    }
}
