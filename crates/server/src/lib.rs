//! The local server: OpenAI and Anthropic APIs, and a page for the browser.
pub mod api;
pub mod chat;
pub mod circles;
pub mod debug;
pub mod fit;
pub mod grammar;
pub mod http;
pub mod monitor;
pub mod output;
pub mod pick;
pub mod speech;
pub mod worker;

use api::{Ask, Reply, Style};
use http::{Connection, Lost, Request};
use output::Output;
use serde_json::{Value as Json, json};
use std::collections::HashSet;
use std::net::{Ipv4Addr, TcpListener};
use std::path::PathBuf;
use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering::*};
use std::sync::mpsc::{RecvTimeoutError, channel};
use std::panic::AssertUnwindSafe;
use std::sync::{Arc, Mutex};
use std::time::{Duration, Instant};
use worker::{Command, Event, Handle, Result};

/// Connections that are served at the same time.
const CONNECTIONS: usize = 64;

pub struct Server {
    pub engine: Handle,
    pub sensors: cuda::nvml::Sensors,
    pub port: u16,
    /// For models that are loaded later, except where the page says otherwise.
    pub options: engine::Options,
    /// Serve the page, and let it load models from `dirs`.
    pub web: bool,
    pub dirs: Vec<PathBuf>,
    pub log: Box<dyn Fn(&str) + Send + Sync>,
    pub speeds: Mutex<fit::Speeds>,
    pub connections: AtomicUsize,
    pub debug: Option<debug::Debug>,
    /// Tokens of reasoning for a request that does not set a budget itself.
    pub thoughts: Option<usize>,
    /// Names that clients used although another model answers; each is told once.
    pub names: Mutex<HashSet<String>>,
    pub monitor: monitor::Shared,
}

/// Names of Anthropic's models that programs written for its API ask for. The loaded model answers to these, and to any other name.
const ALIASES: [&str; 4] = ["claude-opus-4-6", "claude-sonnet-4-6", "claude-haiku-4-5", "claude-haiku-4-5-20251001"];

/// Two names of the same model, give or take case, quantization suffixes and punctuation.
fn alike(asked: &str, name: &str) -> bool {
    let plain = |s: &str| s.to_lowercase().chars().filter(|c| c.is_alphanumeric()).collect::<String>();
    let (a, n) = (plain(asked.rsplit('/').next().unwrap_or("")), plain(name));
    ["", "local", "default", "pascaline"].contains(&a.as_str()) || a.starts_with("claude") || n.contains(&a) || a.contains(&n)
}

const PAGE: &str = include_str!("page.html");

/// The page and what the browser may do with it: run its own script and talk to this server. Whatever a model writes into an answer
/// can neither run nor fetch anything.
fn page() -> (String, String) {
    use std::hash::{BuildHasher, RandomState};
    let number: String = (0..2).map(|i| format!("{:016x}", RandomState::new().hash_one(i))).collect();
    let rules = format!(
        "Content-Security-Policy: default-src 'none'; script-src 'nonce-{number}'; style-src 'unsafe-inline'; img-src 'self' data:; connect-src 'self'; base-uri 'none'; form-action 'none'; frame-ancestors 'none'\r\n"
    );
    (rules, PAGE.replace("<script>", &format!("<script nonce=\"{number}\">")))
}

const LOGO: &[u8] = include_bytes!("../../../assets/logo-192.png");
const ICON: &[u8] = include_bytes!("../../../assets/favicon.png");

impl Server {
    /// Answers on 127.0.0.1 from now on.
    pub fn listen(self: &Arc<Server>) -> Result<()> {
        let l = TcpListener::bind((Ipv4Addr::LOCALHOST, self.port)).map_err(|e| format!("port {}: {e}; choose another one with --port", self.port))?;
        let me = self.clone();
        std::thread::spawn(move || {
            for s in l.incoming() {
                let Ok(s) = s.and_then(Connection::new) else {
                    // out of file handles, most likely
                    std::thread::sleep(Duration::from_millis(50));
                    continue;
                };
                let me = me.clone();
                me.connections.fetch_add(1, AcqRel);
                std::thread::spawn(move || {
                    me.serve(s);
                    me.connections.fetch_sub(1, AcqRel);
                });
            }
        });
        Ok(())
    }

    fn serve(&self, mut c: Connection) {
        if self.connections.load(Acquire) > CONNECTIONS {
            let _ = c.reply(503, "application/json", b"{\"error\":{\"message\":\"too many connections\"}}");
            return;
        }
        loop {
            let asked = c.head().and_then(|mut r| {
                if !self.trusted(&r) {
                    return Err(Lost::Bad(403, "this server only answers programs and pages on this computer"));
                }
                c.body(&mut r).map(|_| r)
            });
            match asked {
                Ok(r) => {
                    let close = r.header("connection").is_some_and(|v| v.eq_ignore_ascii_case("close"));
                    // the page asks for the state all the time
                    let told = self.debug.as_ref().filter(|_| !r.path.starts_with("/api/")).map(|d| d.request(&r));
                    let (t, mut number) = (Instant::now(), 0);
                    if let Some((n, line, copy)) = told {
                        (number, c.copy, c.status) = (n, copy, 0);
                        (self.log)(&line);
                    }
                    let done = std::panic::catch_unwind(AssertUnwindSafe(|| self.answer(&mut c, &r, number))).unwrap_or_else(|_| {
                        (self.log)(&format!("the program failed while it answered {} {}", r.method, r.path));
                        if c.status == 0 { c.reply(500, "application/json", b"{\"error\":{\"message\":\"the server failed, see its log\"}}") } else { Err(std::io::ErrorKind::Other.into()) }
                    });
                    if number > 0 {
                        (self.log)(&format!("debug #{number}: status {}, {:.2} s{}", c.status, t.elapsed().as_secs_f64(), if done.is_err() { ", the client left before the end" } else { "" }));
                        c.copy = None;
                    }
                    if done.is_err() || close {
                        return;
                    }
                }
                Err(Lost::Closed) => return,
                Err(Lost::Bad(status, what)) => {
                    let _ = c.reply(status, "application/json", json!({"error": {"message": what}}).to_string().as_bytes());
                    c.refuse();
                    return;
                }
            }
        }
    }

    /// Other web pages must not be able to use this server through the browser, not even under a name that points here.
    fn trusted(&self, r: &Request) -> bool {
        let local = |h: &str| {
            let name = if h.starts_with('[') { h.split_inclusive(']').next().unwrap_or("") } else { h.split(':').next().unwrap_or("") };
            ["127.0.0.1", "localhost", "[::1]"].contains(&name)
        };
        // a page at another port of this computer belongs to another program
        let own = |o: &str| o.strip_prefix("http://").is_some_and(|o| r.header("host") == Some(o));
        r.header("host").is_none_or(local) && r.header("origin").is_none_or(own)
    }

    /// `number`: under which `--debug` keeps this request.
    fn answer(&self, c: &mut Connection, r: &Request, number: usize) -> std::io::Result<()> {
        let style = if r.path.starts_with("/v1/messages") || r.header("anthropic-version").is_some() { Style::Anthropic } else { Style::OpenAi };
        let fail = |c: &mut Connection, status: u16, what: &str| c.reply(status, "application/json", api::error(style, status, what).to_string().as_bytes());
        let give = |c: &mut Connection, j: Json| c.reply(200, "application/json", j.to_string().as_bytes());
        let body = || serde_json::from_slice::<Json>(&r.body).map_err(|e| format!("the body is not valid JSON: {e}"));
        // the same answer, of which `reply` sends the headers alone
        let method = if r.method == "HEAD" { "GET" } else { &r.method };
        match (method, r.path.trim_end_matches('/')) {
            ("GET", "") if self.web => {
                let (rules, page) = page();
                c.reply_with(200, "text/html; charset=utf-8", &rules, page.as_bytes())
            }
            ("GET", "/logo.png") if self.web => c.reply(200, "image/png", LOGO),
            ("GET", "/favicon.ico" | "/favicon.png") if self.web => c.reply(200, "image/png", ICON),
            ("GET", "") => give(c, json!({"name": "pascaline", "endpoints": ["/v1/chat/completions", "/v1/messages", "/v1/messages/count_tokens", "/v1/models", "/health", "/api/status", "/api/monitor"]})),
            ("GET", "/health") => match (self.engine.shared.model(), self.engine.shared.live.lock().unwrap().loading.clone()) {
                (Some(_), _) => give(c, json!({"status": "ok"})),
                (None, Some(l)) => c.reply(503, "application/json", json!({"status": "loading model", "progress": l}).to_string().as_bytes()),
                _ => c.reply(503, "application/json", b"{\"status\":\"no model\"}"),
            },
            ("GET", "/v1/models") => give(c, self.models(style)),
            ("GET", p) if p.starts_with("/v1/models/") => match self.engine.shared.model() {
                // whatever it is called, the loaded model answers
                Some(m) => give(c, Server::model(style, &m, &p["/v1/models/".len()..])),
                None => fail(c, 404, "no model is loaded"),
            },
            ("GET", "/api/status") => give(c, self.status()),
            ("GET", "/api/monitor") => {
                let j = self.monitor.lock().unwrap().json();
                give(c, j)
            }
            ("POST", "/v1/chat/completions" | "/v1/messages" | "/v1/messages/count_tokens") => {
                let count = r.path.contains("count_tokens");
                match body() {
                    Ok(b) => self.chat(c, style, &b, count, number),
                    Err(e) => fail(c, 400, &e),
                }
            }
            ("GET", "/api/models") if self.web => {
                let ctx = r.query.split('&').find_map(|q| q.strip_prefix("ctx=")).and_then(|v| v.parse().ok()).unwrap_or(self.options.ctx);
                let (vram, ram) = self.room();
                let speeds = self.speeds.lock().unwrap().clone();
                let list: Vec<Json> = fit::find(&self.dirs).iter().map(|p| fit::look(p, ctx, vram, ram, &speeds)).collect();
                give(c, json!({"models": list, "ctx": ctx}))
            }
            ("POST", "/api/load") if self.web => {
                let b = body().unwrap_or(Json::Null);
                let ctx = b.get("ctx").and_then(|c| c.as_u64()).map_or(self.options.ctx, |c| c as usize);
                let found = fit::find(&self.dirs).into_iter().find(|p| b.get("path").and_then(|v| v.as_str()) == p.to_str());
                match found {
                    None => fail(c, 404, "this file is not in a model directory"),
                    Some(_) if ctx != 0 && !(1024..=1 << 20).contains(&ctx) => fail(c, 400, "the context must be between 1024 and 1048576 tokens"),
                    Some(p) => match self.load(p, ctx) {
                        Ok(()) => give(c, json!({"ok": true})),
                        Err(e) => fail(c, 500, &e),
                    },
                }
            }
            ("POST", "/api/unload") if self.web => match self.engine.send(Command::Unload) {
                Ok(()) => give(c, json!({"ok": true})),
                Err(e) => fail(c, 500, &e),
            },
            (_, "/v1/chat/completions" | "/v1/messages" | "/v1/messages/count_tokens" | "/v1/models" | "/health" | "/api/status" | "/api/monitor") => fail(c, 405, "this path does not take this method"),
            (m, p) => fail(c, 404, &format!("there is no {m} {p} here")),
        }
    }

    pub fn load(&self, path: PathBuf, ctx: usize) -> Result<()> {
        // from now on, so that nobody sees a moment without a model and without loading
        self.engine.shared.live.lock().unwrap().loading = Some("waiting".into());
        self.engine.send(Command::Load(path, engine::Options { ctx, ..self.options.clone() })).inspect_err(|e| {
            let mut l = self.engine.shared.live.lock().unwrap();
            (l.loading, l.error) = (None, Some(e.clone()));
        })
    }

    /// VRAM and RAM that a model could have: what is free, and what the loaded one would give back.
    fn room(&self) -> (usize, usize) {
        let f = self.engine.shared.live.lock().unwrap().foot;
        let r = self.sensors.read();
        let ours = if f.dense > 0 { f.dense + f.cache + f.work + f.experts_vram + engine::CONTEXT } else { 0 };
        (r.vram_free + ours, memory::ram_available() + f.experts_ram + f.embed)
    }

    fn models(&self, style: Style) -> Json {
        let m = self.engine.shared.model();
        let mut list: Vec<Json> = m.iter().map(|m| Server::model(style, m, &m.name)).collect();
        if let (Style::Anthropic, Some(m)) = (style, &m) {
            list.extend(ALIASES.iter().map(|a| Server::model(style, m, a)));
        }
        match style {
            Style::OpenAi => json!({"object": "list", "data": list}),
            Style::Anthropic => json!({"data": list, "has_more": false, "first_id": m.as_ref().map(|m| &m.name), "last_id": list.last().map(|l| l["id"].clone())}),
        }
    }

    fn model(style: Style, m: &worker::Model, id: &str) -> Json {
        match style {
            Style::OpenAi => json!({"id": id, "object": "model", "created": m.made, "owned_by": "local", "context_length": m.ctx}),
            Style::Anthropic => json!({"type": "model", "id": id, "display_name": m.name, "created_at": "2026-01-01T00:00:00Z", "max_input_tokens": m.ctx, "max_tokens": m.ctx}),
        }
    }

    pub fn status(&self) -> Json {
        let mut j = self.engine.shared.live.lock().unwrap().json();
        let (r, x) = (self.sensors.read(), self.sensors.limits());
        j["model"] = self.engine.shared.model().map_or(Json::Null, |m| json!({"name": m.name, "path": m.path, "ctx": m.ctx, "tools": m.template.tools, "thinks": m.template.speech.think.is_some(), "architecture": m.architecture}));
        j["gpu"] = json!({"name": self.sensors.name, "celsius": r.celsius, "watts": r.watts, "load": r.load, "core_mhz": r.core_mhz, "memory_mhz": r.memory_mhz,
            "vram_total": r.vram_total, "vram_used": r.vram_total - r.vram_free, "pcie": format!("{}.0 x{}", r.pcie.0, r.pcie.1),
            "watts_limit": x.watts, "celsius_limit": x.celsius, "fan": x.fan, "driver": self.sensors.driver});
        j["ram"] = json!({"available": memory::ram_available(), "total": memory::ram_total(), "process": memory::rss(), "swapped": memory::swapped(), "keep": memory::RAM_RESERVE});
        let (m, k) = (self.monitor.lock().unwrap(), host::cores());
        j["cpu"] = json!({"name": host::cpu_name().1, "code": host::isa().name(), "threads": k.workers.len() + 1, "of": k.total, "load": m.samples.back().map(|s| s.cpu), "each": m.cpus});
        j
    }

    /// The loaded model. While one is being loaded, the request waits for it: an error would only make the client ask again,
    /// and most give up before a large model is there.
    fn wait_for_model(&self, c: &mut Connection, style: Style, stream: bool) -> std::io::Result<std::result::Result<Arc<worker::Model>, String>> {
        let (mut told, mut open) = (Instant::now(), false);
        loop {
            // in this order: the worker sets the model before it takes the progress away
            let (loading, error) = {
                let l = self.engine.shared.live.lock().unwrap();
                (l.loading.is_some(), l.error.clone())
            };
            // the model that is still there while another one is about to be loaded will not answer any more
            if !loading {
                return Ok(self.engine.shared.model().ok_or(error.map_or("no model is loaded".into(), |e| format!("no model is loaded: {e}"))));
            }
            if !open {
                open = true;
                (self.log)("a request waits until the model is loaded");
                if stream {
                    c.stream()?;
                }
            }
            if c.gone() {
                return Err(std::io::ErrorKind::ConnectionAborted.into());
            }
            if stream && told.elapsed() > Duration::from_secs(5) {
                told = Instant::now();
                c.send(Reply::ping(style))?;
            }
            std::thread::sleep(Duration::from_millis(100));
        }
    }

    fn chat(&self, c: &mut Connection, style: Style, b: &Json, count: bool, number: usize) -> std::io::Result<()> {
        let stream = !count && b.get("stream").and_then(|s| s.as_bool()).unwrap_or(false);
        let fail = |c: &mut Connection, status: u16, what: &str| {
            (self.log)(&format!("refused: {what}"));
            let j = api::error(style, status, what);
            if c.status == 200 {
                // the stream has begun already, while the model was loaded
                c.send(&Reply::failure(style, &j))?;
                return c.finish();
            }
            // nothing here gets better by asking again
            c.reply_with(status, "application/json", "x-should-retry: false\r\n", j.to_string().as_bytes())
        };
        c.status = 0;
        let m = match self.wait_for_model(c, style, stream)? {
            Ok(m) => m,
            // not 503: clients would ask again for minutes, and only the user can load one
            Err(why) => return fail(c, 400, &format!("{why}; load one on the page http://127.0.0.1:{} or with `pascaline serve <model>`", self.port)),
        };
        if let Some(asked) = b.get("model").and_then(|m| m.as_str())
            && !alike(asked, &m.name)
            && self.names.lock().unwrap().insert(format!("{asked}\n{}", m.name))
        {
            (self.log)(&format!("note: a client asks for \"{asked}\", but {} is loaded and answers", m.name));
        }
        let ask = if style == Style::OpenAi { Ask::openai(&m, b) } else { Ask::anthropic(&m, b) };
        let ask = match ask {
            Ok(a) => a,
            Err(e) => return fail(c, 400, &e),
        };
        if count {
            return match m.template.prompt(&m.tok, &ask.messages, &ask.tools_json, ask.think, &ask.more) {
                Ok(p) => c.reply(200, "application/json", json!({"input_tokens": p.tokens.len()}).to_string().as_bytes()),
                Err(e) => fail(c, 400, &e),
            };
        }
        ask.notes.iter().for_each(|n| (self.log)(n));
        if !ask.tools.is_empty() && !m.template.tools {
            (self.log)(&format!("note: the client offers {} tools, but the chat template of {} knows none; the model answers without them", ask.tools.len(), m.name));
        }
        let usage = ask.usage;
        let (tx, rx) = channel();
        let cancel = Arc::new(AtomicBool::new(false));
        let (job, mut out) = match ask.job(&m, self.thoughts, tx, cancel.clone()) {
            Ok(j) => j,
            Err(e) => return fail(c, 400, &e),
        };
        if let (Some(d), true) = (&self.debug, number > 0) {
            (self.log)(&format!("debug #{number}: {} prompt tokens, at most {} new ones, at most {} of them reasoning, {:?}", job.prompt.len(), job.most, job.picker.budget(), job.picker.sampling()));
            d.write(number, "prompt.txt", m.tok.decode(&job.prompt).as_bytes());
            d.write(number, "tokens.i32", &job.prompt.iter().flat_map(|t| t.to_le_bytes()).collect::<Vec<u8>>());
        }
        let mut reply = Reply::new(style, &m, stream, usage, job.prompt.len());
        if let Err(e) = self.engine.send(Command::Run(Box::new(job))) {
            return fail(c, 503, &e);
        }
        if stream {
            if c.status == 0 {
                c.stream()?;
            }
            c.send(&reply.start()).inspect_err(|_| cancel.store(true, Relaxed))?;
        }
        let r = self.pass_on(c, &m, &mut reply, &mut out, rx, &cancel, stream);
        // whatever happened, nobody listens any more
        cancel.store(true, Relaxed);
        r
    }

    #[allow(clippy::too_many_arguments)]
    fn pass_on(&self, c: &mut Connection, m: &worker::Model, reply: &mut Reply, out: &mut Output, rx: std::sync::mpsc::Receiver<Event>, cancel: &AtomicBool, stream: bool) -> std::io::Result<()> {
        let mut parts = vec![];
        let mut said = Instant::now();
        // tokens up to a stop sequence
        let mut used = 0;
        loop {
            let mut text = String::new();
            match rx.recv_timeout(Duration::from_millis(500)) {
                Ok(Event::Reading(_)) | Err(RecvTimeoutError::Timeout) => {
                    if c.gone() {
                        return Err(std::io::ErrorKind::ConnectionAborted.into());
                    }
                    if stream && said.elapsed() > Duration::from_secs(5) {
                        text += Reply::ping(reply.style());
                    }
                }
                Ok(Event::Tokens(t)) => {
                    for t in t {
                        if out.stopped.is_none() {
                            out.push(m.tok.piece(t), &mut parts);
                            used += 1;
                        }
                    }
                    if out.stopped.is_some() {
                        cancel.store(true, Relaxed);
                    }
                    parts.drain(..).for_each(|p| text += &reply.part(p));
                    if !stream && c.gone() {
                        return Err(std::io::ErrorKind::ConnectionAborted.into());
                    }
                }
                Ok(Event::Done(why, mut u)) => {
                    out.end(&mut parts);
                    parts.drain(..).for_each(|p| text += &reply.part(p));
                    if out.stopped.is_some() {
                        u.made = used;
                    }
                    text += &reply.end(why, out.stopped.as_deref(), u);
                    self.speeds.lock().unwrap().add(&m.name, &u);
                    self.monitor.lock().unwrap().asked(&m.name, u, None);
                    (self.log)(&format!(
                        "answered: {} prompt tokens, {} reused, {:.0} tok/s; {} generated, {:.1} tok/s; first after {:.2} s{}{}{}",
                        u.prompt, u.cached, u.read_speed(), u.made, u.make_speed(), (u.wait_ms + u.read_ms) / 1e3, u.cut.map_or(String::new(), |c| format!("; {c}")),
                        if u.disk_ms > 500.0 && u.disk_ms > (u.read_ms + u.make_ms) / 5.0 { format!("; {:.1} s of it waiting for the SSD, which was busy", u.disk_ms / 1e3) } else { String::new() },
                        if u.lost > 0 { format!("; too little RAM to keep the conversation before it ({} tokens)", u.lost) } else { String::new() }
                    ));
                    if stream {
                        c.send(&text)?;
                        return c.finish();
                    }
                    return c.reply(200, "application/json", text.as_bytes());
                }
                Ok(Event::Failed(e)) => {
                    (self.log)(&format!("failed: {e}"));
                    self.monitor.lock().unwrap().asked(&m.name, Default::default(), Some(e.clone()));
                    let j = api::error(reply.style(), 500, &e);
                    if stream {
                        c.send(&Reply::failure(reply.style(), &j))?;
                        return c.finish();
                    }
                    return c.reply(500, "application/json", j.to_string().as_bytes());
                }
                Err(RecvTimeoutError::Disconnected) => return Err(std::io::ErrorKind::BrokenPipe.into()),
            }
            if stream && !text.is_empty() {
                said = Instant::now();
                c.send(&text)?;
            }
        }
    }
}

#[cfg(test)]
mod tests {
    #[test]
    fn only_the_script_of_the_page_may_run() {
        let ((a, page), (b, _)) = (super::page(), super::page());
        let number = a.split_once("'nonce-").unwrap().1.split_once('\'').unwrap().0;
        assert!(a != b && number.len() == 32);
        // one script, and nothing in the page that the rules forbid
        assert_eq!((page.matches("<script").count(), page.matches(&format!("<script nonce=\"{number}\">")).count()), (1, 1));
        for no in [" onclick=\"", " onload=\"", " onerror=\"", "javascript:", "eval(", "new Function"] {
            assert!(!page.contains(no), "{no}");
        }
    }
}
