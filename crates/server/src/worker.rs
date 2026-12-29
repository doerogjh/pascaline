//! The thread that owns the engine. It answers up to two requests at a time by turns: while one runs, the other waits in RAM.
//!
//! Running both in one batch would gain little here. A step on two tokens is already used for a token and its guess, so taking
//! turns costs about the time of the copies, and a single request always has the whole engine for itself.
use crate::chat::Template;
use crate::output::Output;
use crate::pick::{Picker, Sampling};
use engine::{History, Options, Paused, Stats};
use gguf::tokenizer::Tokenizer;
use serde_json::{Value as Json, json};
use std::collections::VecDeque;
use std::panic::{AssertUnwindSafe, catch_unwind};
use std::path::PathBuf;
use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering::*};
use std::sync::mpsc::{Receiver, RecvTimeoutError, Sender, TryRecvError};
use std::sync::{Arc, Mutex};
use std::time::{Duration, Instant};

pub type Result<T> = std::result::Result<T, String>;

/// Requests that are answered at the same time.
const BOTH: usize = 2;
/// How long one of them runs before it is the other's turn.
const TURN: Duration = Duration::from_millis(500);
/// But not less than so many times what the change to the other one took, and not longer than this.
const WORTHWHILE: u32 = 10;
const LONG_TURN: Duration = Duration::from_millis(2000);
/// Prompt tokens read at once, alone and while another request waits.
const READ: usize = engine::BATCH;
const READ_SHARED: usize = engine::BATCH / 2;

/// What the threads of the server need to know about the loaded model.
pub struct Model {
    pub path: PathBuf,
    pub name: String,
    pub architecture: String,
    pub tok: Arc<Tokenizer>,
    pub template: Template,
    pub sampling: Sampling,
    pub ctx: usize,
    /// Tokens of reasoning before an answer has to begin, normally and for a client that asks for much.
    pub thoughts: (usize, usize),
    /// A tool that it calls again and again without any change is closed for one answer, see `api::stuck`.
    pub unstick: bool,
    /// When the file was written, in seconds since 1970.
    pub made: u64,
}

#[derive(Clone, Copy, PartialEq, Debug)]
pub enum Reason {
    Stop,
    Length,
}

#[derive(Clone, Copy, Default, Debug)]
pub struct Usage {
    pub prompt: usize,
    /// Prompt tokens that the engine still knew.
    pub cached: usize,
    pub made: usize,
    pub wait_ms: f64,
    pub read_ms: f64,
    pub make_ms: f64,
    /// Part of the two times before, in which nothing happened because the SSD was busy.
    pub disk_ms: f64,
    /// Another request took turns with this one.
    pub shared: bool,
    /// Why the reasoning or the answer was ended from outside.
    pub cut: Option<&'static str>,
    /// Tokens of the conversation before this one that were dropped, because RAM is short.
    pub lost: usize,
}

impl Usage {
    pub fn read_speed(&self) -> f64 {
        (self.prompt - self.cached) as f64 / (self.read_ms / 1e3).max(1e-9)
    }
    pub fn make_speed(&self) -> f64 {
        self.made.saturating_sub(1) as f64 / (self.make_ms / 1e3).max(1e-9)
    }
}

pub enum Event {
    /// Prompt tokens read so far.
    Reading(usize),
    Tokens(Vec<u32>),
    Done(Reason, Usage),
    Failed(String),
}

pub struct Job {
    /// What the prompt and the picker were made for.
    pub model: Arc<Model>,
    pub prompt: Vec<u32>,
    pub cuts: Vec<usize>,
    pub picker: Picker,
    pub most: usize,
    pub events: Sender<Event>,
    pub cancel: Arc<AtomicBool>,
}

pub enum Command {
    /// Path and options; the worker sets where the progress goes.
    Load(PathBuf, Options),
    Unload,
    Run(Box<Job>),
    Quit,
}

/// Numbers for the terminal and the web page.
#[derive(Clone, Default)]
pub struct Live {
    pub loading: Option<String>,
    pub error: Option<String>,
    pub foot: engine::Footprint,
    pub moe: bool,
    pub guesses: bool,
    pub running: usize,
    pub waiting: usize,
    pub reading: Option<(usize, usize)>,
    pub last: Usage,
    /// Tokens per second over the last moments.
    pub speed: f64,
    pub requests: u64,
    pub made: u64,
    pub read: u64,
    pub reused: u64,
    pub failed: u64,
    /// Of the last answer.
    pub stats: Stats,
    pub moved: u64,
    /// Bytes read from disks while generating.
    pub disk: u64,
    pub parked: (usize, usize),
    /// Time for four bytes from the GPU, in microseconds.
    pub pcie_us: f64,
    pub turbo: bool,
    /// How the loaded model writes, see `How::name`.
    pub mode: &'static str,
}

impl Live {
    pub fn json(&self) -> Json {
        let u = self.last;
        let share = |a: u64, b: u64| if b == 0 { Json::Null } else { json!(a as f64 / b as f64) };
        json!({
            "loading": self.loading, "error": self.error, "running": self.running, "waiting": self.waiting,
            "reading": self.reading.map(|r| json!({"done": r.0, "of": r.1})),
            "tokens_per_second": self.speed, "turbo": self.turbo, "mode": self.mode,
            "last": {"prompt": u.prompt, "cached": u.cached, "made": u.made, "prefill_tok_s": u.read_speed(), "decode_tok_s": u.make_speed(), "ttft_ms": u.wait_ms + u.read_ms},
            "total": {"requests": self.requests, "failed": self.failed, "prompt_tokens": self.read, "reused_tokens": self.reused, "generated_tokens": self.made},
            "experts_hit_rate": share(self.stats.lookups - self.stats.misses, self.stats.lookups),
            "guesses_right": share(self.stats.accepted, self.stats.drafts),
            "experts_moved": self.moved, "disk_bytes": self.disk, "pcie_us": self.pcie_us,
            "memory": {"pinned": engine::pinned(), "dense": self.foot.dense, "cache": self.foot.cache, "work": self.foot.work, "embeddings": self.foot.embed, "experts_vram": self.foot.experts_vram, "experts_ram": self.foot.experts_ram, "experts_in_vram": self.foot.experts_in_vram, "experts_total": self.foot.experts_total},
            "parked": {"conversations": self.parked.0, "bytes": self.parked.1},
        })
    }
}

#[derive(Default)]
pub struct Shared {
    pub model: Mutex<Option<Arc<Model>>>,
    pub live: Mutex<Live>,
    /// Commands that the worker has not seen yet.
    orders: AtomicUsize,
}

/// The way to the worker.
#[derive(Clone)]
pub struct Handle {
    pub shared: Arc<Shared>,
    commands: Sender<Command>,
}

impl Handle {
    pub fn send(&self, c: Command) -> Result<()> {
        self.shared.orders.fetch_add(1, AcqRel);
        self.commands.send(c).map_err(|_| "the engine stopped".into())
    }
}

impl Shared {
    pub fn model(&self) -> Option<Arc<Model>> {
        self.model.lock().unwrap().clone()
    }
    fn live(&self, f: impl FnOnce(&mut Live)) {
        f(&mut self.live.lock().unwrap())
    }
}

/// A request that was taken up.
struct Run {
    job: Job,
    came: Instant,
    /// Prompt tokens read, and those that were known.
    read: usize,
    cached: usize,
    out: Vec<u32>,
    /// Tokens of `out` that the client has.
    sent: usize,
    away: Option<Paused>,
    opened: bool,
    first: Option<Instant>,
    usage: Usage,
}

/// Sends the events of one request to the text of its answer. For callers in the same process.
pub fn collect(m: &Model, events: Receiver<Event>, mut o: Output, mut each: impl FnMut(crate::output::Part)) -> Result<(Reason, Usage)> {
    let mut v = vec![];
    for e in events {
        let done = match e {
            Event::Reading(_) => None,
            Event::Tokens(t) => {
                t.iter().for_each(|&t| o.push(m.tok.piece(t), &mut v));
                None
            }
            Event::Done(r, u) => {
                o.end(&mut v);
                Some((r, u))
            }
            Event::Failed(e) => return Err(e),
        };
        v.drain(..).for_each(&mut each);
        if let Some(d) = done {
            return Ok(d);
        }
    }
    Err("the engine stopped".into())
}

pub fn start() -> Result<(Handle, std::thread::JoinHandle<()>)> {
    let (commands, orders) = std::sync::mpsc::channel();
    let shared = Arc::new(Shared::default());
    let h = Handle { shared: shared.clone(), commands };
    let t = std::thread::Builder::new().name("engine".into()).spawn(move || Worker { shared, engine: None, history: History::default(), runs: vec![], waiting: VecDeque::new(), current: None, change: Duration::ZERO, dirty: false }.work(orders)).map_err(|e| e.to_string())?;
    Ok((h, t))
}

struct Worker {
    shared: Arc<Shared>,
    engine: Option<Box<dyn engine::Model + Send>>,
    history: History,
    runs: Vec<Run>,
    waiting: VecDeque<Run>,
    /// `came` of the request whose conversation is in the engine.
    current: Option<Instant>,
    /// How long it took the last time to put a waiting conversation in the place of another one.
    change: Duration,
    /// The usage profile learned something since it was saved.
    dirty: bool,
}

impl Worker {
    fn work(mut self, commands: Receiver<Command>) {
        let mut next = 0;
        // no mistake may end this thread: the server would go on without an engine
        while catch_unwind(AssertUnwindSafe(|| self.step(&commands, &mut next))).unwrap_or_else(|_| {
            self.broken("the program failed between two answers, so the model was unloaded; load it again");
            true
        }) {}
    }

    /// Runs until something else is to be done: false when the program ends.
    fn step(&mut self, commands: &Receiver<Command>, next: &mut usize) -> bool {
        loop {
            while self.runs.len() < BOTH && !self.waiting.is_empty() {
                self.runs.extend(self.waiting.pop_front());
            }
            self.shared.live(|l| (l.running, l.waiting) = (self.runs.len(), self.waiting.len()));
            let c = if self.runs.is_empty() {
                match commands.recv_timeout(Duration::from_secs(20)) {
                    Ok(c) => Some(c),
                    Err(RecvTimeoutError::Timeout) => {
                        self.settle(true);
                        self.save();
                        continue;
                    }
                    Err(RecvTimeoutError::Disconnected) => Some(Command::Quit),
                }
            } else {
                match commands.try_recv() {
                    Ok(c) => Some(c),
                    Err(TryRecvError::Empty) => None,
                    Err(TryRecvError::Disconnected) => Some(Command::Quit),
                }
            };
            if c.is_some() {
                self.shared.orders.fetch_sub(1, AcqRel);
            }
            match c {
                Some(Command::Quit) => {
                    self.unload("the server is shutting down");
                    return false;
                }
                Some(Command::Unload) => self.unload("the model was unloaded"),
                Some(Command::Load(p, opt)) => {
                    if catch_unwind(AssertUnwindSafe(|| self.load(p, opt))).is_err() {
                        self.broken("the program failed while it loaded the model; the file may be damaged");
                    }
                }
                Some(Command::Run(job)) => {
                    let now = Instant::now();
                    let r = Run { job: *job, came: now, read: 0, cached: 0, out: vec![], sent: 0, away: None, opened: false, first: None, usage: Usage::default() };
                    self.waiting.push_back(r);
                    continue;
                }
                None => {}
            }
            if self.runs.is_empty() {
                continue;
            }
            *next = (*next + 1) % self.runs.len();
            let mut r = self.runs.remove(*next);
            let end = catch_unwind(AssertUnwindSafe(|| self.turn(&mut r))).unwrap_or_else(|_| {
                self.broken("the program failed while it answered, so the model was unloaded; load it again");
                Err("the engine failed, see the log of the server".into())
            });
            match end {
                Ok(None) => self.runs.insert(*next, r),
                Ok(Some(reason)) => {
                    let u = r.usage;
                    self.shared.live(|l| {
                        l.last = u;
                        l.requests += 1;
                        l.made += u.made as u64;
                        l.read += u.prompt as u64;
                        l.reused += u.cached as u64;
                    });
                    let _ = r.job.events.send(Event::Done(reason, u));
                    self.settle(false);
                }
                Err(e) => {
                    self.shared.live(|l| l.failed += 1);
                    let _ = r.job.events.send(Event::Failed(e));
                    // whatever is in the engine now is not to be trusted
                    self.current = None;
                    if let Some(e) = &mut self.engine {
                        let _ = self.history.clear(&mut **e);
                    }
                }
            }
        }
    }

    /// All requests are answered. `late`: that was a while ago, so what they borrowed goes back.
    fn settle(&mut self, late: bool) {
        if self.runs.is_empty() {
            self.history.settle(late);
            let p = self.history.parked();
            self.shared.live(|l| l.parked = p);
        }
    }

    fn unload(&mut self, why: &str) {
        for r in self.runs.drain(..).chain(self.waiting.drain(..)) {
            let _ = r.job.events.send(Event::Failed(why.into()));
        }
        self.save();
        *self.shared.model.lock().unwrap() = None;
        self.engine = None;
        self.history = History::default();
        self.current = None;
        self.shared.live(|l| {
            (l.foot, l.parked, l.stats, l.moved) = Default::default();
            (l.running, l.waiting, l.reading, l.speed) = (0, 0, None, 0.0);
        });
    }

    /// After a mistake in the program: nothing that is loaded can be trusted any more.
    fn broken(&mut self, why: &str) {
        self.dirty = false;
        if catch_unwind(AssertUnwindSafe(|| self.unload(why))).is_err() {
            (self.engine, self.current) = (None, None);
        }
        self.shared.live(|l| (l.loading, l.error) = (None, Some(why.into())));
    }

    fn save(&mut self) {
        if let (true, Some(e)) = (std::mem::take(&mut self.dirty), &self.engine)
            && let Err(e) = e.save_usage() {
                self.shared.live(|l| l.error = Some(format!("saving the expert usage: {e}")));
            }
    }

    fn load(&mut self, path: PathBuf, opt: Options) {
        self.unload("another model is being loaded");
        self.shared.live(|l| (l.loading, l.error) = (Some("reading the header".into()), None));
        let s = self.shared.clone();
        let opt = Options { log: Arc::new(move |t: &str| s.live(|l| l.loading = Some(t.into()))), ..opt };
        let turbo = opt.turbo;
        let r = engine::load(&path, &opt).and_then(|e| {
            let tok = Arc::new(Tokenizer::new(e.gguf())?);
            let template = Template::new(e.gguf(), &tok)?;
            // some of the others never end by themselves, at 35 tokens a second: an agent waited four minutes for every step
            let net = engine::is_net(&path)?;
            let thoughts = if net { (2048, 3072) } else { (8192, 8192) };
            let name = path.file_stem().unwrap_or_default().to_string_lossy().into_owned();
            let made = std::fs::metadata(&path).and_then(|m| m.modified()).ok().and_then(|t| t.duration_since(std::time::UNIX_EPOCH).ok()).map_or(0, |d| d.as_secs());
            let architecture = e.gguf().s("general.architecture").unwrap_or("unknown").to_string();
            Ok((Model { made, name, architecture, template, sampling: Sampling::of(e.gguf()), ctx: e.ctx(), thoughts, unstick: net, tok, path }, e))
        });
        match r {
            Ok((m, mut e)) => {
                e.ends(m.tok.eot.to_vec());
                let us = e.latency().unwrap_or(0.0);
                let mode = e.way();
                self.shared.live(|l| (l.pcie_us, l.mode) = (us, mode));
                let (foot, moe, mtp) = (e.foot(), e.about().moe, e.about().mtp);
                self.engine = Some(e);
                // the model first: nobody may see a moment with neither
                *self.shared.model.lock().unwrap() = Some(Arc::new(m));
                self.shared.live(|l| (l.loading, l.foot, l.moe, l.guesses, l.turbo) = (None, foot, moe, mtp, turbo));
            }
            Err(e) => self.shared.live(|l| (l.loading, l.error) = (None, Some(e))),
        }
    }

    /// Lets one request run until it is done or somebody else wants something.
    fn turn(&mut self, r: &mut Run) -> Result<Option<Reason>> {
        let waited = |w: &Worker| w.engine.as_ref().map_or(0.0, |e| e.rows_read().2.as_secs_f64() * 1e3);
        let before = waited(self);
        let end = self.go_on(r);
        r.usage.disk_ms += waited(self) - before;
        end
    }

    fn go_on(&mut self, r: &mut Run) -> Result<Option<Reason>> {
        let e = &mut **self.engine.as_mut().ok_or("no model is loaded")?;
        let h = &mut self.history;
        if !self.shared.model().is_some_and(|m| Arc::ptr_eq(&m, &r.job.model)) {
            return Err("the model was changed".into());
        }
        if r.job.cancel.load(Relaxed) {
            if self.current == Some(r.came) {
                self.current = None;
            }
            return Ok(Some(Reason::Stop));
        }
        // bring the right conversation into the engine
        if self.current != Some(r.came) {
            let t0 = Instant::now();
            if let Some(o) = self.current.and_then(|c| self.runs.iter_mut().find(|o| o.came == c)) {
                match h.suspend(e)? {
                    Some(p) => o.away = Some(p),
                    // without room for both, the other one finishes first
                    None => return Ok(None),
                }
            }
            self.current = Some(r.came);
            if let Some(p) = r.away.take() {
                h.resume(e, p)?;
                self.change = t0.elapsed();
            }
        }
        let t0 = Instant::now();
        if !r.opened {
            r.opened = true;
            r.usage.wait_ms = r.came.elapsed().as_secs_f64() * 1e3;
            r.cached = h.open(e, &r.job.prompt)?;
            r.usage.lost = std::mem::take(&mut h.lost);
            r.read = r.cached;
            (r.usage.prompt, r.usage.cached) = (r.job.prompt.len(), r.cached);
        }
        let shared = !self.runs.is_empty();
        r.usage.shared |= shared;
        self.dirty = true;
        let n = r.job.prompt.len();
        if r.read < n {
            let cut = r.job.cuts.iter().copied().find(|&c| c > r.read && c < n);
            let to = (r.read + if shared { READ_SHARED } else { READ }).min(cut.unwrap_or(n));
            h.read(e, &r.job.prompt[r.read..], to - r.read, Some(to) == cut)?;
            r.read = to;
            r.usage.read_ms += t0.elapsed().as_secs_f64() * 1e3;
            let _ = r.job.events.send(Event::Reading(to));
            self.shared.live(|l| l.reading = Some((to, n)));
            if to < n {
                return Ok(None);
            }
            self.shared.live(|l| (l.reading, l.parked) = (None, h.parked()));
            r.out.push(r.job.picker.pick(e.logits()));
            r.first = Some(Instant::now());
            r.usage.made = 1;
            // the numbers of the answer start here
            *e.stats() = Default::default();
        }
        let model = r.job.model.clone();
        let (t1, io) = (Instant::now(), memory::disk_reads().0);
        let (mut told, mut since) = (t1, r.out.len());
        let reason = loop {
            // send what is new, up to the end of the answer
            let end = r.out[r.sent..].iter().position(|t| model.tok.eot.contains(t)).map(|p| r.sent + p);
            let to = end.unwrap_or(r.out.len()).min(r.job.most);
            r.usage.made = to;
            if to > r.sent {
                let gone = r.job.events.send(Event::Tokens(r.out[r.sent..to].to_vec())).is_err();
                r.sent = to;
                if gone {
                    break Some(Reason::Stop);
                }
            }
            r.usage.cut = r.job.picker.cut;
            if end.is_some() || r.job.cancel.load(Relaxed) {
                break Some(if r.job.picker.endless() { Reason::Length } else { Reason::Stop });
            }
            if r.sent >= r.job.most || e.len() + 2 > e.room() && !h.widen(e)? {
                break Some(Reason::Length);
            }
            e.most(r.job.most);
            let (picker, last) = (&mut r.job.picker, r.out[r.out.len() - 1]);
            e.generate(last, &mut |l| picker.pick(l), &mut r.out)?;
            if told.elapsed() > Duration::from_millis(250) {
                let speed = (r.out.len() - since) as f64 / told.elapsed().as_secs_f64();
                (told, since) = (Instant::now(), r.out.len());
                let (stats, moved) = (*e.stats(), e.traded());
                self.shared.live(|l| (l.speed, l.stats, l.moved) = (speed, stats, moved));
            }
            if shared && t1.elapsed() > (self.change * WORTHWHILE).clamp(TURN, LONG_TURN) {
                break None;
            }
            // a new request or an order must not wait for the end of this answer
            if self.shared.orders.load(Acquire) > 0 {
                break None;
            }
        };
        r.usage.make_ms += t1.elapsed().as_secs_f64() * 1e3;
        let known = h.len() - n;
        h.answered(e, &r.out[known..]);
        let (stats, moved, disk) = (*e.stats(), e.traded(), memory::disk_reads().0 - io);
        self.shared.live(|l| {
            (l.stats, l.moved) = (stats, moved);
            l.disk += disk;
            if reason.is_some() {
                l.speed = 0.0;
            }
        });
        if reason.is_some() {
            self.current = None;
            let us = e.latency()?;
            self.shared.live(|l| l.pcie_us = us);
        }
        Ok(reason)
    }
}
