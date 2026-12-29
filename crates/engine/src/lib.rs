//! The model: loading, one forward pass, recurrent state and KV cache.
mod config;
mod exchange;
mod history;
mod load;
pub use load::CONTEXT;
mod model;
mod ngram;
mod profile;
mod text;

/// A mark of the profile where fields are borrowed.
macro_rules! note {
    ($s:ident, $what:expr) => {
        if let Some(p) = &mut $s.profile {
            p.mark($what)?;
        }
    };
}

pub mod net;

pub use config::Config;
pub use history::{History, Mark, Paused};
pub use load::Held;
pub use model::{About, Model, is_net, load, plan};
use cpu::{Job, Pool, Scratch};
use cuda::{Event, Gpu, Pinned, Ptr, Vram, launch, launch_on};
use gguf::{Gguf, Ty};
use kernels::{FEW, GROUPS, KEPT, KEPT_ROWS, MOST, Group, Kernels, PICKS, Streams};
use ngram::{Gram, Ngrams};
use text::Text;
use memory::{Place, Ram};
pub use profile::Profile;
pub use cuda::pinned;
use std::cell::Cell;
use std::path::PathBuf;

pub type Result<T> = std::result::Result<T, String>;

host::twice! {
    /// Index of the largest value; the first one if there are several.
    pub fn argmax(l: &[f32]) -> usize {
        // blocks of 64 vectorize, the position is looked up only in the best one
        let max = |c: &[f32]| c.iter().fold(f32::MIN, |m, &v| if v > m { v } else { m });
        let (mut best, mut at) = (f32::MIN, 0);
        for (i, c) in l.chunks(64).enumerate() {
            let mut m = [f32::MIN; 8];
            if c.len() == 64 {
                for c in c.as_chunks::<8>().0 {
                    for j in 0..8 {
                        m[j] = if c[j] > m[j] { c[j] } else { m[j] };
                    }
                }
            }
            let v = if c.len() == 64 { max(&m) } else { max(c) };
            if v > best {
                (best, at) = (v, i * 64);
            }
        }
        at + l[at..].iter().take(64).position(|&v| v == best).unwrap_or(0)
    }
}

/// Most and least likely tokens part here: ids below this are searched first for a guess.
const COMMON: usize = 65536;
/// Guesses that search the whole vocabulary after a token from the rest of it.
const WIDE: u32 = 32;

/// Most tokens in one GPU batch.
pub const BATCH: usize = 1024;
/// Tokens whose attention is computed at once: its scratch memory is large.
const ATTEND: usize = 96;
/// Tokens after the present batch whose rows of the n-gram memory are read from the disk already.
const AHEAD: usize = 1024;

/// Where the bytes of `Work::plan` start that tell which lookups run on the GPU, and its size.
/// An embedding that is not in RAM.
const IN_FILE: u32 = u32::MAX;
const PLAN_HERE: usize = BATCH * 9 * size_of::<Group>();
const PLAN: usize = PLAN_HERE + BATCH * 8;

/// The formats of one layer's experts: gate and up, then down.
#[derive(Clone, Copy)]
pub(crate) struct Kind {
    ty: Ty,
    down: Ty,
    /// There is a gate, in the format of up.
    gate: bool,
    /// RAM is short: experts lie there as they do in VRAM. Otherwise some take more room and the CPU is twice as fast with them.
    tight: bool,
}

impl Kind {
    /// Size of an expert whose matrices have `n` weights each.
    fn bytes(self, n: usize) -> usize {
        self.start(n) as usize * 4 + self.down.row_bytes(n)
    }
    /// The formats while the expert is in RAM.
    fn in_ram(self) -> Kind {
        let wide = |ty| if ty == Ty::Iq3S && !self.tight { Ty::Iq3W } else { ty };
        Kind { ty: wide(self.ty), down: wide(self.down), ..self }
    }
    /// The sizes in VRAM and in RAM.
    fn sizes(self, n: usize) -> (usize, usize) {
        (self.bytes(n), self.in_ram().bytes(n))
    }
    /// Copies an expert with `n` inputs and `ff` hidden values from its form in VRAM to that in RAM, or the other way if `out`.
    fn convert(self, n: usize, ff: usize, from: &[u8], to: &mut [u8], out: bool) {
        let (mut from, mut to) = (from, to);
        for (ty, cols) in [(self.ty, n), (self.ty, n), (self.down, ff)].into_iter().skip(!self.gate as usize) {
            let mut have = (ty.row_bytes(n * ff), Kind { ty, down: ty, ..self }.in_ram().ty.row_bytes(n * ff));
            if out {
                have = (have.1, have.0);
            }
            let ((a, b), (c, d)) = (from.split_at(have.0), std::mem::take(&mut to).split_at_mut(have.1));
            match (a.len() == c.len(), out) {
                (true, _) => c.copy_from_slice(a),
                (_, false) => cpu::widen(cols, a, c),
                (_, true) => cpu::narrow(cols, a, c),
            }
            (from, to) = (b, d);
        }
    }
    /// Words before the down matrix.
    fn start(self, n: usize) -> i32 {
        ((1 + self.gate as usize) * self.ty.row_bytes(n) / 4) as i32
    }
}

#[derive(Clone, Copy)]
pub(crate) struct Mat {
    p: Ptr,
    ty: Ty,
    rows: usize,
    cols: usize,
}

impl Mat {
    fn bytes(&self) -> u64 {
        (self.rows * self.ty.row_bytes(self.cols)) as u64
    }
}

/// Matrices that multiply the same input. Neighbours of one format are joined, so that one launch covers them.
/// Their results form one row of `rows` values per token.
pub(crate) struct Stack {
    parts: Vec<(Mat, usize)>,
    rows: usize,
}

impl Stack {
    fn new(mats: impl IntoIterator<Item = Mat>) -> Stack {
        let (mut parts, mut rows) = (Vec::<(Mat, usize)>::new(), 0);
        for m in mats {
            match parts.last_mut() {
                Some((l, _)) if l.ty == m.ty && l.p + l.bytes() == m.p => l.rows += m.rows,
                _ => parts.push((m, rows)),
            }
            rows += m.rows;
        }
        Stack { parts, rows }
    }
}

pub(crate) enum Mixer {
    /// `inp`: queries, keys and values, z, alpha, beta (Qwen4: beta, alpha). `window`: two copies that take turns.
    Gdn { inp: Stack, dt: Ptr, a: Ptr, conv: Ptr, norm: Ptr, out: Mat, window: Ptr, state: Ptr },
    /// `inp`: queries with their gates, keys, values, and for the index its keys and queries.
    Full { inp: Stack, qn: Ptr, kn: Ptr, out: Mat, kc: Ptr, ks: Ptr, vc: Ptr, vs: Ptr, index: Option<Index> },
}

pub(crate) enum Ffn {
    Dense { gate: Mat, up: Mat, down: Mat },
    /// `shared` holds the address of the shared expert's gate; its up matrix follows directly.
    /// `shared_at` is the shared expert itself.
    Moe { router: Ptr, shared: Ptr, shared_at: Ptr, shared_ty: Ty, down: Mat, kind: Kind, table: Ptr },
}

pub(crate) struct Layer {
    norm1: Norm,
    norm2: Norm,
    mixer: Mixer,
    ffn: Ffn,
}

/// int8 activations on the GPU.
#[derive(Clone, Copy, Default)]
struct Act {
    q: Ptr,
    s: Ptr,
    m: Ptr,
    /// The same values as floats, for BF16 matrices. Not every user has them.
    f: Ptr,
}

/// What stands before each half of a layer.
#[derive(Clone, Copy)]
pub(crate) enum Norm {
    Rms(Ptr),
    /// Qwen4: `down` sees all four normalized streams and makes 256 values, from which `up` makes a gate for every value of the
    /// streams; their gated mean goes on. Four more rows of `down` tell how much of the result each stream gets back.
    Streams { norm: Ptr, down: Mat, up: Mat },
}

/// The search for blocks of 4 positions that a layer's sparse attention looks at.
pub(crate) struct Index {
    kn: Ptr,
    qn: Ptr,
    /// Keys of the last 8 positions, and one FP16 key for every block.
    ring: Ptr,
    keys: Ptr,
}

/// The layers around the n-gram memory. `ring` holds what the convolution saw of the last `RING` positions.
pub(crate) struct Memory {
    key: Mat,
    value: Mat,
    wk: Ptr,
    wq: Ptr,
    wc: Ptr,
    conv: Ptr,
    ring: Ptr,
    rows: Ngrams,
}

/// What the prediction layer has besides an ordinary layer. It reads the hidden state of one token and the
/// embedding of the next one, and guesses the token after that.
pub(crate) struct Mtp {
    enorm: Ptr,
    hnorm: Ptr,
    norm: Norm,
    eh: Mat,
    /// Hidden state of the last token, kept while the next batch overwrites the work buffers.
    last: Ptr,
}

/// Work buffers for one batch, all inside one allocation.
pub(crate) struct Work {
    /// The residual, [BATCH][n], for Qwen4 [BATCH][4][n].
    x: Ptr,
    n: Ptr,
    act: Act,
    /// Results of the current input matrices, [BATCH][row], or of single experts, [BATCH * 8][n].
    a: Ptr,
    /// Hidden values of the dense feed forward, [BATCH][ff].
    c: Ptr,
    /// Router logits, [BATCH][257].
    router: Ptr,
    /// BATCH zero bytes: the id list of the shared expert.
    zeros: Ptr,
    y: Ptr,
    moe: Ptr,
    part: Ptr,
    qq: Ptr,
    qs: Ptr,
    ids: Ptr,
    wt: Ptr,
    /// `PLAN` bytes: the groups of experts and tokens, then one byte per lookup.
    plan: Ptr,
    /// Expert hidden values, [BATCH * 8][ff].
    hact: Act,
    /// Qwen4: results of `Norm::Streams::down` for each stream's columns, [BATCH][4][LOW], how much of the next result each
    /// stream gets, [BATCH][4], and the blocks chosen for each query, [ATTEND][PICKS].
    low: Ptr,
    inject: Ptr,
    picks: Ptr,
    logits: Ptr,
}

/// What still has to be added to `x`. The next `prep` does it together with its norm.
#[derive(Clone, Copy, Default)]
struct Pending {
    y: Ptr,
    /// Router logits whose last value gates `y`.
    gate: Ptr,
    moe: Ptr,
    /// The CPU's experts, in host memory.
    extra: Ptr,
    /// Qwen4: `Work::inject`.
    inject: Ptr,
}

/// Host side of the per-layer exchange. Offsets into one pinned buffer.
struct Mail {
    m: Pinned,
    ids: usize,
    wt: usize,
    /// Expert inputs written by the GPU, [BATCH][n].
    x: usize,
    /// Expert outputs written by the CPU, [BATCH][n].
    y: usize,
    embed: usize,
    /// Rows from the n-gram memory, [BATCH][n].
    ngram: usize,
    /// Logits of up to two tokens.
    logits: usize,
    /// The draft's best logits, 16 bytes per 256 rows.
    best: usize,
    plan: usize,
}

#[derive(Clone)]
pub struct Options {
    pub ctx: usize,
    /// Upper limit for the expert area in VRAM, for tests.
    pub max_expert_vram: Option<usize>,
    /// Guess tokens with the prediction layer, and move experts between RAM and VRAM while generating.
    pub guess: bool,
    pub exchange: bool,
    /// Speed before the last bit of accuracy: see `How::turbo`.
    pub turbo: bool,
    /// Gets a line whenever loading makes progress.
    pub log: std::sync::Arc<dyn Fn(&str) + Send + Sync>,
}

impl Default for Options {
    fn default() -> Self {
        Options { ctx: 32768, max_expert_vram: None, guess: true, exchange: true, turbo: false, log: std::sync::Arc::new(|s| eprintln!("{s}")) }
    }
}

/// How answers are written. Guesses change nothing but the last bits of a sum, which depend on the tokens of a step.
#[derive(Clone, Copy, Debug)]
pub struct How {
    /// Most guesses of the prediction layer in a row, and how likely all of them together have to be right.
    pub depth: usize,
    pub chain: f32,
    /// Guess that a text goes on as it did after the same tokens earlier in the conversation.
    pub repeat: bool,
    /// Most tokens of such a guess once one was right to its end.
    pub copy: usize,
    /// Experts in RAM whose weight is below this are left out.
    pub skip: f32,
    /// The CPU's experts of a layer are added after the next layer's mixer, which the GPU runs meanwhile.
    pub defer: bool,
    /// The shared expert runs beside the router, in a second queue.
    pub beside: bool,
    /// Long batches have a dense product of their own. Off only for a comparison.
    pub long: bool,
}

impl How {
    /// Every expert, in its place. The guesses are what was fastest for each kind of model.
    pub fn normal(cfg: &Config) -> How {
        let (depth, chain) = if cfg.moe { (3, 0.5) } else { (3, 0.2) };
        How { depth, chain, repeat: true, copy: MOST - 1, skip: 0.0, defer: false, beside: false, long: true }
    }
    /// Leaves out what hardly matters, so that the GPU waits less for the CPU.
    pub fn turbo(cfg: &Config) -> How {
        // longer steps ask for so many experts that they are not worth it once the short ones are this quick
        let copy = if cfg.moe { FEW - 1 } else { MOST - 1 };
        // Qwen4 gets sums wrong after a long text if experts come late
        How { copy, skip: 0.1, defer: !cfg.q4, beside: !cfg.q4, ..How::normal(cfg) }
    }
    /// For people.
    pub fn name(&self) -> &'static str {
        match (self.defer, self.skip > 0.0) {
            (true, _) => "turbo",
            (_, true) => "turbo, only its safe half for this model",
            _ => "normal",
        }
    }
}

#[derive(Clone, Copy, Default, Debug)]
pub struct Stats {
    pub lookups: u64,
    pub misses: u64,
    /// Experts that went to VRAM for one batch.
    pub visits: u64,
    pub cpu_ms: f64,
    /// Tokens guessed, guesses that were sure enough to be checked, guesses that were right.
    pub guesses: u64,
    pub drafts: u64,
    pub accepted: u64,
    /// Calls of `generate`; guesses copied from earlier text, and how many were right.
    pub steps: u64,
    pub copied: u64,
    pub copied_right: u64,
    /// Experts left out.
    pub skipped: u64,
}

/// A second queue, its buffers, and the two points where the queues meet.
struct Second {
    s: cuda::Stream,
    h: Vram,
    half: Event,
    joined: Event,
}

/// What loading a model would do.
pub struct Plan {
    pub cfg: About,
    pub ctx: usize,
    pub foot: Footprint,
    /// VRAM that stays free for the desktop, the driver and rounding.
    pub reserve: usize,
    pub vram_free: usize,
    pub ram_free: usize,
    /// Share of the experts' work that would find its expert in VRAM, if the usage of this model is known.
    pub hits: Option<f64>,
    /// Weights that a token needs, in bytes.
    pub touched: usize,
    /// Another process holds the weights already.
    pub held: bool,
    /// Why it cannot be loaded now.
    pub problem: Option<String>,
}

/// What the loader decided, in bytes.
#[derive(Clone, Copy, Default, Debug)]
pub struct Footprint {
    pub dense: usize,
    pub cache: usize,
    pub work: usize,
    pub experts_vram: usize,
    pub experts_ram: usize,
    pub experts_in_vram: usize,
    pub experts_total: usize,
    /// The token embeddings, in RAM.
    pub embed: usize,
}

pub struct Engine {
    pub cfg: Config,
    pub gguf: Gguf,
    pub ctx: usize,
    pub foot: Footprint,
    pub stats: Stats,
    /// Set to collect GPU time per operation.
    pub profile: Option<Profile>,
    pub how: How,
    /// Tokens that end an answer, and how long it may get. No guess after that is taken: the next turn does not go on with it.
    pub ends: Vec<u32>,
    pub most: usize,
    /// Layer, tokens and kind of the CPU's experts that `How::defer` left for the next layer.
    late: Option<(usize, usize, Kind)>,
    /// For `How::beside`.
    second: Option<Second>,
    /// When set, `forward` stores the output of every layer here.
    pub trace: Option<Vec<Vec<f32>>>,
    /// When set, every choice of experts is appended: layer, tokens, 8 ids per token.
    pub routes: Option<Vec<u8>>,
    /// Expert usage per layer, saved for the next start.
    pub uses: Vec<Vec<f32>>,
    pub profile_path: PathBuf,
    pos: usize,
    /// Row of the attention caches where the conversation starts. The rows before it belong to another one.
    base: usize,
    layers: Vec<Layer>,
    where_: Vec<Vec<Place>>,
    exchange: Option<exchange::Exchange>,
    /// Move experts between RAM and VRAM while generating.
    pub adapt: bool,
    /// Tokens since the last look at the exchange.
    aged: usize,
    /// The experts in VRAM, and the GPU's table of their addresses.
    experts: Ptr,
    table: Ptr,
    lent: Option<load::Lent>,
    embed_at: usize,
    embed_ty: Ty,
    /// Not all embeddings are in RAM: the file, where they start in it, and the place of every row in RAM or `IN_FILE`.
    embed_file: Option<(std::fs::File, u64, Vec<u32>)>,
    out_norm: Norm,
    output: Mat,
    turns: Ptr,
    w: Work,
    mail: Mail,
    porch: Porch,
    /// Which copy of the convolution windows holds the past.
    phase: bool,
    /// Which copy of the recurrent state is current.
    side: bool,
    /// After wrong guesses: the tokens that were right and have to be run through the recurrent state again. The convolution
    /// windows are read from row `window_row` on.
    replay: usize,
    window_row: usize,
    /// Keep the state before the batch.
    keep: bool,
    /// Guess tokens with the prediction layer while generating.
    pub speculate: bool,
    /// There is a second copy of the state, without which no guess can be taken back.
    undo: bool,
    /// Guesses less likely than this are not checked.
    pub draft_min: f32,
    text: Text,
    /// The last such guess was right to its end.
    streak: bool,
    /// Rows of logits on their way to the host.
    sent: [Event; 2],
    mtp: Option<Mtp>,
    memory: Option<Memory>,
    /// The last three tokens, for the n-gram memory.
    last: Gram,
    grams: Vec<Gram>,
    /// Tokens the prediction layer has seen, and the first position its cache holds.
    fed: usize,
    first: usize,
    /// Accepted guesses that the prediction layer has not seen with the model's own states yet.
    owed: Vec<u32>,
    /// Hidden state of the last token.
    hidden: Ptr,
    /// Guesses left for which the whole vocabulary is searched.
    wide: u32,
    pending: Pending,
    routed: Event,
    pool: Pool,
    scratch: Scratch,
    ram: Ram,
    /// Dense weights, cache, work buffers, experts.
    mem: Vec<Vram>,
    k: Kernels,
    pub gpu: Gpu,
}

impl Engine {
    pub fn pos(&self) -> usize {
        self.pos
    }

    /// Microseconds until four bytes from the GPU arrive: the best of a few tries.
    pub fn latency(&self) -> Result<f64> {
        let mut best = f64::MAX;
        for _ in 0..5 {
            let t = std::time::Instant::now();
            self.gpu.read(&mut [0f32], self.w.x)?;
            best = best.min(t.elapsed().as_secs_f64() * 1e6);
        }
        Ok(best)
    }

    /// Forgets the conversation.
    pub fn reset(&mut self) -> Result<()> {
        self.pos = 0;
        (self.phase, self.side, self.replay, self.window_row) = (false, false, 0, MOST);
        // an error may have come in the middle of a batch
        (self.keep, self.late, self.pending) = (false, None, Pending::default());
        self.owed.clear();
        // the first token has no hidden state before it
        (self.fed, self.first) = (1, 1);
        if let Some(m) = &mut self.memory {
            m.rows.clear();
            self.last = m.rows.nothing();
        }
        // only the recurrent part: nobody looks at rows of the attention caches that the conversation has not written
        self.pieces(true).into_iter().try_for_each(|(p, n)| self.gpu.zero(p, n))
    }

    fn mark(&mut self, what: &'static str) -> Result<()> {
        match &mut self.profile {
            Some(p) => p.mark(what),
            None => Ok(()),
        }
    }

    /// y = W x for `t` tokens, `x` already quantized. Rows of y are `stride` values apart.
    fn mm(&self, w: &Mat, x: Act, y: Ptr, stride: usize, t: usize) -> Result<()> {
        if w.ty == Ty::Bf16 {
            let (rows, cols, stride, blocks) = (w.rows as i32, w.cols as i32, stride as i32, w.rows as u32 / 8);
            return if t > 2 {
                launch!(self.gpu, &self.k.mm4_bf16, [blocks, t.div_ceil(4) as u32, 1], w.p, x.f, y, rows, cols, stride, t as i32)
            } else {
                launch!(self.gpu, &self.k.mm1_bf16, [blocks, t as u32, 1], w.p, x.f, y, rows, cols, stride)
            };
        }
        let f = &self.k.fmt[&w.ty];
        if t > 2 * MOST && self.how.long {
            let (blocks, rounds) = kernels::long_grid(w.ty, w.rows, w.cols, t);
            return launch!(self.gpu, f.long(w.cols), [blocks, t.div_ceil(8) as u32, 1], w.p, x.q, x.s, x.m, y, w.rows as i32, w.cols as i32, rounds, stride as i32);
        }
        let (bx, ls) = kernels::mm_grid(w.rows, w.cols);
        let (f, by) = f.mm(t);
        launch!(self.gpu, f, [bx, by, 1], w.p, x.q, x.s, x.m, y, w.rows as i32, w.cols as i32, ls, stride as i32)
    }

    fn stack(&self, w: &Stack, x: Act, y: Ptr, t: usize) -> Result<()> {
        for (m, at) in &w.parts {
            self.mm(m, x, y + *at as u64 * 4, w.rows, t)?;
        }
        Ok(())
    }

    /// Adds what is pending to `x`, then writes the normalized rows and their int8 form. Works on tokens `from..from + t`.
    fn prep(&self, w: &Norm, from: usize, t: usize, host: Ptr) -> Result<()> {
        let (n, p, b) = (self.cfg.n, self.pending, &self.w);
        let at = |p: Ptr, row: usize| if p == 0 { 0 } else { p + (from * row * 4) as u64 };
        let w = match w {
            Norm::Rms(w) => *w,
            Norm::Streams { norm, down, up } => {
                let (g, k, a, tt) = (&self.gpu, &self.k, b.act, t as u32);
                let gate = b.a + (t * 4 * n * 4) as u64;
                launch!(
                    g, &k.hc_norm, [4, tt, 1], at(b.x, 4 * n), at(p.y, n), at(p.gate, 257), 257i32, at(p.moe, n), at(p.extra, n), at(p.inject, 4), 4i32,
                    *norm, b.a, a.q, a.s, a.m, self.cfg.eps
                )?;
                if let (Some(d), Some(u)) = (k.streams.get(&down.ty), k.streams.get(&up.ty)) {
                    let (i, groups) = Streams::pick(t);
                    launch!(g, &d.down[i], [(down.rows / 8) as u32, groups, 1], down.p, a.q, a.s, a.m, b.low)?;
                    return launch!(g, &u.up[i], [32, groups, 1], up.p, b.low, b.a, b.inject, b.n, host, a.q, a.s, a.m);
                }
                self.mm(down, Act { f: b.a, ..a }, b.low, LOW, t)?;
                launch!(g, &k.hc_narrow, [tt, 1, 1], b.low, LOW as i32, b.n, a.q, a.s, a.m)?;
                self.mm(up, a, gate, 4 * n, t)?;
                return launch!(g, &k.hc_mix, [n as u32 / 256, tt, 1], b.a, gate, b.n, host, a.q, a.s, a.m);
            }
        };
        let f = if n == 2048 { &self.k.prep8 } else { &self.k.prep16 };
        launch!(
            self.gpu, f, [t as u32, 1, 1], at(b.x, n), at(p.y, n), at(p.gate, 257), 257i32, at(p.moe, n), at(p.extra, n), w, b.n, host,
            b.act.q, b.act.s, b.act.m, self.cfg.eps
        )
    }

    /// Runs `tokens` after everything seen so far and returns the logits of the last one.
    pub fn forward(&mut self, tokens: &[u32]) -> Result<&[f32]> {
        self.forward_before(tokens, &[])
    }

    /// The same when it is known already that the tokens `next` will follow: what they need from the disk is read meanwhile.
    pub fn forward_before(&mut self, tokens: &[u32], next: &[u32]) -> Result<&[f32]> {
        self.check(tokens)?;
        self.start()?;
        self.streak = false;
        let grams = self.memory.as_ref().map_or(vec![], |m| m.rows.grams(self.last, &[tokens, &next[..next.len().min(AHEAD)]].concat()));
        let (v, mut chunks) = (self.cfg.vocab, tokens.chunks(BATCH).enumerate().peekable());
        while let Some((i, c)) = chunks.next() {
            if let Some(m) = &mut self.memory {
                m.rows.request(&grams[i * BATCH..grams.len().min((i + 1) * BATCH + AHEAD)]);
            }
            self.batch(c)?;
            if chunks.peek().is_none() {
                self.head(c.len() - 1, 1)?;
                self.gpu.read_async(&self.mail.m, self.mail.logits, self.w.logits, v * 4)?;
                self.mark("logits to host")?;
            }
            self.feed(c)?;
        }
        self.finish()?;
        Ok(unsafe { self.mail.m.slice(self.mail.logits, v) })
    }

    fn start(&mut self) -> Result<()> {
        match &mut self.profile {
            Some(p) => p.start(),
            None => Ok(()),
        }
    }

    fn finish(&mut self) -> Result<()> {
        self.gpu.sync()?;
        match &mut self.profile {
            Some(p) => p.collect(),
            None => Ok(()),
        }
    }

    /// Runs `t`, the last chosen token, and calls `pick` to choose the next one from its logits, and again after every
    /// guess that was right. The chosen tokens are added to `out`; all but the last have been run.
    pub fn generate(&mut self, t: u32, pick: &mut dyn FnMut(&[f32]) -> u32, out: &mut Vec<u32>) -> Result<()> {
        self.trade(true)?;
        if let Some(m) = &mut self.memory {
            let g = m.rows.grams(self.last, &[t]);
            m.rows.request(&g);
        }
        let room = if self.undo && self.pos > 0 { self.room().saturating_sub(self.pos + 1).min(MOST - 1) } else { 0 };
        let mut all = vec![t];
        if self.how.repeat && room > 0 {
            let n = if self.streak { room.min(self.how.copy) } else { room.min(FEW - 1) };
            all.extend(self.text.follow(self.pos, t, n));
        }
        let copied = all.len() > 1;
        if !copied && self.speculate && self.mtp.is_some() && room > 0 {
            self.draft(t, room.min(self.how.depth), &mut all)?;
        }
        self.stats.steps += 1;
        if all.len() == 1 {
            out.push(pick(self.forward(&[t])?));
            return Ok(());
        }
        let (n, v) = (all.len(), self.cfg.vocab * 4);
        self.start()?;
        self.keep = true;
        let r = self.batch(&all);
        self.keep = false;
        r?;
        self.head(0, n)?;
        // a row travels while the one before it is looked at
        let send = |e: &Self, i: usize| -> Result<()> {
            e.gpu.read_async(&e.mail.m, e.mail.logits + i % 2 * v, e.w.logits + (i * v) as u64, v)?;
            e.sent[i % 2].record()
        };
        send(self, 0)?;
        send(self, 1)?;
        self.mark("logits to host")?;
        let mut right = 0;
        loop {
            self.sent[right % 2].wait()?;
            let a = pick(unsafe { self.mail.m.slice(self.mail.logits + right % 2 * v, v / 4) });
            out.push(a);
            if all.get(right + 1) != Some(&a) || out.len() >= self.most || self.ends.contains(&a) {
                break;
            }
            if right + 2 < n {
                send(self, right + 2)?;
            }
            right += 1;
        }
        self.finish()?;
        self.stats.drafts += n as u64 - 1;
        self.stats.accepted += right as u64;
        let valid = right + 1;
        if valid < n {
            self.pos -= n - valid;
            self.side = !self.side;
            (self.replay, self.window_row) = (valid, MOST - n);
            if self.memory.is_some() {
                self.last = self.grams[right];
            }
        }
        if copied {
            self.streak = valid == n;
            self.stats.copied += n as u64 - 1;
            self.stats.copied_right += right as u64;
            // the prediction layer has not seen these
            self.start()?;
            self.feed(&all[..valid])?;
            self.finish()?;
        } else {
            all.drain(..1);
            all.truncate(right);
            self.owed = all;
            self.hidden = self.states() + right as u64 * self.hidden_row();
        }
        Ok(())
    }

    /// Guesses the tokens that follow `t`, which itself has not been run yet, and adds them to `out`.
    fn draft(&mut self, t: u32, most: usize, out: &mut Vec<u32>) -> Result<()> {
        self.check(&[t])?;
        self.start()?;
        let (l, row, h) = (self.cfg.layers, self.hidden_row(), self.states());
        // accepted guesses first: now the model's own states before them are known
        let mut own = std::mem::take(&mut self.owed);
        own.push(t);
        let rows = own.len();
        self.embed(&own)?;
        self.predict(0, rows, if rows > 1 { h } else { self.hidden }, h + row, 0)?;
        self.mixer(l, rows, self.pos + 1 - rows, false)?;
        self.fed = self.pos + 1;
        self.ffn(l, rows - 1, 1)?;
        // the common tokens come first in the vocabulary; the rest is searched only while the text uses it
        self.wide = if t >= COMMON as u32 { WIDE } else { self.wide.saturating_sub(1) };
        let (mut d, mut sure) = self.best(rows - 1)?;
        self.stats.guesses += 1;
        if sure < self.draft_min {
            return Ok(());
        }
        out.push(d);
        // further ones from the layer's own last state, as long as they are likely enough to pay for themselves
        for ahead in 1..most {
            if sure < self.how.chain {
                break;
            }
            let h = if !self.cfg.q4 { self.w.n } else if ahead == 1 { self.w.x + (rows as u64 - 1) * row } else { self.w.x };
            self.start()?;
            self.embed(&[d])?;
            self.predict(0, 1, h, 0, 0)?;
            self.mixer(l, 1, self.pos + ahead, false)?;
            self.ffn(l, 0, 1)?;
            let p;
            (d, p) = self.best(0)?;
            sure *= p;
            if sure < self.how.chain {
                break;
            }
            out.push(d);
        }
        Ok(())
    }

    /// The prediction layer's choice after its row `row` and how sure it is.
    fn best(&mut self, row: usize) -> Result<(u32, f32)> {
        let v = if self.wide > 0 { self.cfg.vocab } else { COMMON.min(self.cfg.vocab) };
        self.prep(&self.mtp.as_ref().unwrap().norm, row, 1, 0)?;
        self.pending = Pending::default();
        self.mm(&Mat { rows: v, ..self.output }, self.w.act, self.w.logits, v, 1)?;
        launch!(self.gpu, &self.k.best, [v as u32 / 256, 1, 1], self.w.logits, self.mail.m.dev + self.mail.best as u64)?;
        self.mark("draft")?;
        self.finish()?;
        // [best logit, sum of exp(logit - best), id, -] per 256 rows
        let b = unsafe { self.mail.m.slice::<[f32; 4]>(self.mail.best, v / 256) };
        let top = b.iter().fold(b[0], |m, v| if v[0] > m[0] { *v } else { m });
        let sum: f32 = b.iter().map(|v| v[1] * (v[0] - top[0]).exp()).sum();
        Ok((top[2].to_bits(), 1.0 / sum))
    }

    /// The prediction layer's logits for the token after `t`, without running `t` through the model.
    pub fn draft_logits(&mut self, t: u32) -> Result<Vec<f32>> {
        self.wide = WIDE;
        self.draft(t, 1, &mut vec![])?;
        self.gpu.read_vec(self.w.logits, self.cfg.vocab)
    }

    /// Turns `t` tokens, whose embeddings are in the mail buffer from row `from` on, into the input of the prediction
    /// layer. `h0` is the hidden state before the first token, `h` has those before the others. The hidden state at
    /// `keep` is saved before the work buffers are overwritten.
    fn predict(&mut self, from: usize, t: usize, h0: Ptr, h: Ptr, keep: Ptr) -> Result<()> {
        let (n, w) = (self.cfg.n, &self.w);
        let p = self.mtp.as_ref().ok_or("this model has no prediction layer")?;
        let e = self.mail.m.dev + (self.mail.embed + from * n * 4) as u64;
        let f = if self.cfg.q4 { &self.k.hc_mtp_in } else if n == 2048 { &self.k.mtp_in8 } else { &self.k.mtp_in16 };
        launch!(self.gpu, f, [2, t as u32, 1], e, h0, h, p.enorm, p.hnorm, w.act.q, w.act.s, w.act.m, self.cfg.eps)?;
        if keep != 0 {
            self.gpu.copy(p.last, keep, self.hidden_row() as usize)?;
        }
        // in Qwen4 every stream has its own row
        self.mm(&p.eh, w.act, w.x, n, if self.cfg.q4 { 4 * t } else { t })?;
        self.pending = Pending::default();
        Ok(())
    }

    /// Fills the prediction layer's cache with the tokens of the batch that just ran.
    fn feed(&mut self, tokens: &[u32]) -> Result<()> {
        let (t, row, n) = (tokens.len(), self.hidden_row(), self.states());
        let (from, last) = (self.pos - t, n + (t as u64 - 1) * row);
        let seen = self.fed.saturating_sub(from);
        if self.mtp.is_none() || !self.speculate {
            (self.fed, self.first) = (self.pos.max(1), self.pos.max(1));
            self.owed.clear();
        }
        if self.mtp.is_none() || !self.speculate || seen >= t {
            self.hidden = last;
            return Ok(());
        }
        let h0 = if seen == 0 { self.hidden } else { n + (seen as u64 - 1) * row };
        self.predict(seen, t - seen, h0, n + seen as u64 * row, last)?;
        self.mixer(self.cfg.layers, t - seen, from + seen, true)?;
        self.hidden = self.mtp.as_ref().unwrap().last;
        self.fed = self.pos;
        Ok(())
    }

    /// Before a batch that the prediction layer has not seen: brings the hidden state it will need to safety.
    fn settle(&mut self) -> Result<()> {
        let Some(last) = self.mtp.as_ref().map(|m| m.last) else { return Ok(()) };
        if !self.speculate || self.pos == 0 || self.fed > self.pos {
            return Ok(());
        }
        let own = std::mem::take(&mut self.owed);
        if !own.is_empty() {
            self.embed(&own)?;
            let (h, row) = (self.states(), self.hidden_row());
            self.predict(0, own.len(), h, h + row, h + own.len() as u64 * row)?;
            self.mixer(self.cfg.layers, own.len(), self.pos - own.len(), true)?;
            self.fed = self.pos;
            self.gpu.sync()?;
        } else if self.hidden != last {
            self.gpu.copy(last, self.hidden, self.hidden_row() as usize)?;
        }
        self.hidden = last;
        Ok(())
    }

    /// Where the hidden states of the last batch are, the prediction layer's input, and the bytes of one.
    fn states(&self) -> Ptr {
        if self.cfg.q4 { self.w.x } else { self.w.n }
    }
    fn hidden_row(&self) -> u64 {
        (self.cfg.n * 4 * if self.cfg.q4 { 4 } else { 1 }) as u64
    }

    /// Writes the embeddings of `tokens` to the mail buffer. The GPU must not be reading it.
    fn embed(&mut self, tokens: &[u32]) -> Result<()> {
        let n = self.cfg.n;
        let rb = self.embed_ty.row_bytes(n);
        let e = unsafe { self.mail.m.slice_mut::<f32>(self.mail.embed, tokens.len() * n) };
        let mut b = vec![0u8; if self.embed_file.is_some() { rb } else { 0 }];
        for (&id, e) in tokens.iter().zip(e.chunks_exact_mut(n)) {
            let slot = self.embed_file.as_ref().map_or(id, |f| f.2[id as usize]);
            let row = match &self.embed_file {
                Some((f, start, _)) if slot == IN_FILE => {
                    host::sys::read_exact_at(f, &mut b, start + (id as usize * rb) as u64).map_err(|e| format!("reading a token embedding: {e}"))?;
                    &b[..]
                }
                _ => unsafe { std::slice::from_raw_parts(self.ram.at(self.embed_at + slot as usize * rb), rb) },
            };
            gguf::quant::dequantize(self.embed_ty, row, e);
        }
        Ok(())
    }

    /// Logits of the last token that `forward` ran.
    pub fn logits(&self) -> &[f32] {
        unsafe { self.mail.m.slice(self.mail.logits, self.cfg.vocab) }
    }

    /// Like `forward`, but returns the logits of every token.
    pub fn forward_all(&mut self, tokens: &[u32]) -> Result<Vec<f32>> {
        self.check(tokens)?;
        let v = self.cfg.vocab;
        let mut all = vec![0f32; tokens.len() * v];
        for (c, out) in tokens.chunks(BATCH).zip(all.chunks_mut(BATCH * v)) {
            if c.len() <= FEW && self.adapt {
                self.trade(true)?; // as `generate` does
            }
            self.batch(c)?;
            for (i, o) in out.chunks_mut(8 * v).enumerate() {
                self.head(i * 8, o.len() / v)?;
                self.gpu.read(o, self.w.logits)?;
            }
            self.feed(c)?;
        }
        Ok(all)
    }

    fn check(&self, tokens: &[u32]) -> Result<()> {
        if tokens.is_empty() {
            return Err("no tokens to run".into());
        }
        if self.pos + tokens.len() > self.room() {
            return Err(format!("{} tokens do not fit: the context holds {}, {} are used", tokens.len(), self.room(), self.pos));
        }
        match tokens.iter().find(|&&t| t as usize >= self.cfg.vocab) {
            Some(t) => Err(format!("token {t} is outside the vocabulary of {}", self.cfg.vocab)),
            None => Ok(()),
        }
    }

    /// Logits of tokens `from..from + t` of the last batch, at most 8.
    fn head(&mut self, from: usize, t: usize) -> Result<()> {
        let (a, at) = (self.w.act, (from * self.cfg.n) as u64);
        self.mm(&self.output, Act { q: a.q + at, s: a.s + at / 8, m: a.m + at / 8, f: 0 }, self.w.logits, self.cfg.vocab, t)?;
        self.mark("output head")
    }

    fn batch(&mut self, tokens: &[u32]) -> Result<()> {
        let (t, n) = (tokens.len(), self.cfg.n);
        // the previous batch may still be copying from the mail buffer
        self.gpu.sync()?;
        self.settle()?;
        self.text.run(self.pos, tokens);
        self.embed(tokens)?;
        if let Some(m) = &mut self.memory {
            self.grams = m.rows.grams(self.last, tokens);
            m.rows.request(&self.grams);
            self.last = self.grams[t - 1];
            launch!(self.gpu, &self.k.hc_start, [n as u32 / 256, t as u32, 1], self.mail.m.dev + self.mail.embed as u64, self.w.x)?;
        } else {
            self.gpu.write_async(self.w.x, &self.mail.m, self.mail.embed, t * n * 4)?;
        }
        self.pending = Pending::default();
        self.mark("embedding")?;
        for l in 0..self.cfg.layers {
            if l == self.cfg.ngram {
                self.recall(t)?;
            }
            self.mixer(l, t, self.pos, false)?;
            if self.cfg.q4 && self.trace.is_some() {
                self.log(t)?;
            }
            self.ffn(l, 0, t)?;
            if t > FEW {
                // keeps the queue short, so that a wait covers one layer and stays far below the limit
                self.gpu.sync()?;
                self.trade(true)?;
            }
            if self.cfg.q4 && self.trace.is_some() {
                self.log(t)?;
            } else if self.trace.is_some() {
                self.prep(&self.out_norm, 0, t, 0)?;
                self.pending = Pending::default();
                let v = self.gpu.read_vec(self.w.x, t * n)?;
                self.trace.as_mut().unwrap().push(v);
            }
        }
        // the hidden states: input of the output head and of the prediction layer
        self.prep(&self.out_norm, 0, t, 0)?;
        self.pending = Pending::default();
        self.pos += t;
        self.aged += t;
        self.phase = !self.phase;
        if self.keep && self.replay == 0 {
            self.side = !self.side;
        }
        (self.replay, self.window_row) = (0, MOST);
        Ok(())
    }

    /// Keeps the result of half a layer for a comparison.
    fn log(&mut self, t: usize) -> Result<()> {
        let (n, p) = (self.cfg.n, self.pending);
        let mut y = self.gpu.read_vec(p.y, t * n)?;
        if p.gate != 0 {
            let (gate, moe) = (self.gpu.read_vec(p.gate, t * 257)?, self.gpu.read_vec(p.moe, t * n)?);
            let extra = if p.extra == 0 { &[][..] } else { unsafe { self.mail.m.slice::<f32>(self.mail.y, t * n) } };
            for (i, y) in y.iter_mut().enumerate() {
                *y = *y / (1.0 + (-gate[i / n * 257 + 256]).exp()) + moe[i] + extra.get(i).unwrap_or(&0.0);
            }
        }
        self.trace.as_mut().unwrap().push(y);
        Ok(())
    }

    /// Adds what the n-gram memory knows about the batch to the residual, together with what is pending.
    fn recall(&mut self, t: usize) -> Result<()> {
        let (n, w, p, tt) = (self.cfg.n, &self.w, self.pending, t as u32);
        let m = self.memory.as_mut().unwrap();
        m.rows.collect(&self.grams, unsafe { self.mail.m.slice_mut(self.mail.ngram, t * n) })?;
        self.gpu.write_async(w.n, &self.mail.m, self.mail.ngram, t * n * 4)?;
        let (m, g, k) = (self.memory.as_ref().unwrap(), &self.gpu, &self.k);
        let (value, kept) = (w.a + (t * 4 * n * 4) as u64, w.a + (t * 5 * n * 4) as u64);
        if [m.key.ty, m.value.ty].iter().any(|&ty| ty != Ty::Bf16) {
            launch!(g, &k.quantize, [(t * n / 256) as u32, 1, 1], w.n, w.act.q, w.act.s, w.act.m, (t * n / 32) as i32)?;
        }
        self.mm(&m.key, w.act, w.a, 4 * n, t)?;
        self.mm(&m.value, w.act, value, n, t)?;
        launch!(
            g, &k.ngram_gate, [4, tt, 1], w.x, p.y, p.gate, 257i32, p.moe, p.extra, p.inject, 4i32, w.a, value, m.wk, m.wq, m.wc, kept, self.cfg.eps
        )?;
        launch!(g, &k.ngram_conv, [32, tt, 1], kept, m.ring, m.conv, w.x, self.pos as i32)?;
        let last = t.min(RING);
        launch!(g, &k.keep_rows, [32, last as u32, 1], kept, m.ring, (t - last) as i32, (self.pos + t - last) as i32, 8192i32, 8192i32, RING as i32)?;
        self.pending = Pending::default();
        self.mark("n-gram memory")
    }

    /// The first half of layer `l` for tokens at `pos..pos + t`. `fill`: only their keys and values are needed.
    fn mixer(&mut self, l: usize, t: usize, pos: usize, fill: bool) -> Result<()> {
        let eps = self.cfg.eps;
        self.prep(&self.layers[l].norm1, 0, t, 0)?;
        let w = &self.w;
        let (g, k, tt) = (&self.gpu, &self.k, t as u32);
        let out = match &self.layers[l].mixer {
            Mixer::Gdn { inp, dt, a, conv, norm, out, window, state } => {
                note!(self, "norm before delta net");
                self.stack(inp, w.act, w.a, t)?;
                note!(self, "delta net, matrix in");
                let other = *window + (WINDOW * 4) as u64;
                let (past, next) = if self.phase { (other, *window) } else { (*window, other) };
                let past = past + (self.window_row * KEPT * 4) as u64;
                let copy = |side: bool| *state + if side { (STATE * 4) as u64 } else { 0 };
                // with guesses one copy keeps the state before the batch
                let (from, other) = (copy(self.side), copy(!self.side));
                let (now, before) = match (self.keep, self.replay) {
                    (false, _) => (from, 0),
                    (true, 0) => (other, 0),
                    (true, _) => (from, other),
                };
                launch!(g, if self.cfg.q4 { &k.gdn_step4 } else { &k.gdn_step }, [32, 1, 1], w.a, past, next, *conv, *dt, *a, *norm, from, now, before, w.act.q, w.act.s, w.act.m, t as i32, self.replay as i32, eps)?;
                out
            }
            Mixer::Full { inp, qn, kn, out, kc, ks, vc, vs, index } => {
                let (h, kv, ctx, row) = (self.cfg.heads, self.cfg.kv_heads, self.ctx, inp.rows as i32);
                let first = if l < self.cfg.layers { 0 } else { self.first };
                let [kc, ks, vc, vs] = [(kc, 256), (ks, 16), (vc, 256), (vs, 16)].map(|(p, row)| *p + (self.base * row) as u64);
                let blocks = index.as_ref().map_or(0, |x| x.keys + (self.base / 4 * 256) as u64);
                note!(self, "norm before attention");
                self.stack(inp, w.act, w.a, t)?;
                note!(self, "attention, matrix in");
                let (key, value) = (w.a + (h * 512 * 4) as u64, w.a + ((h * 512 + kv * 256) * 4) as u64);
                launch!(g, &k.attn_kv, [kv as u32, tt, 1], key, value, *kn, self.turns, kc, ks, vc, vs, kv as i32, pos as i32, ctx as i32, row, eps)?;
                // the index's keys and queries follow the values
                let own = value + (kv * 256 * 4) as u64;
                if let Some(x) = index {
                    let (from, to, kept) = (pos / 4, (pos + t) / 4, t.min(8));
                    if to > from {
                        launch!(g, &k.block_key, [(to - from) as u32, 1, 1], own, x.ring, x.kn, self.turns, blocks, from as i32, pos as i32, row, eps)?;
                    }
                    launch!(g, &k.keep_rows, [1, kept as u32, 1], own, x.ring, (t - kept) as i32, (pos + t - kept) as i32, row, 128i32, kernels::INDEX_RING as i32)?;
                }
                if fill {
                    return self.mark("draft");
                }
                launch!(g, &k.attn_q, [h as u32, tt, 1], w.a, *qn, self.turns, w.qq, w.qs, h as i32, pos as i32, row, eps)?;
                // a sparse layer never looks at more than the chosen blocks and an incomplete one
                let past = if index.is_some() { (pos + t).min(PICKS * 4 + 3) } else { pos + t };
                // few tokens: a block for every SM of the GPU; many: long segments, which leave less to merge
                let (most, least) = if t > FEW { (3, 1024) } else { ((28 / kv).min(SEGMENTS), 256) };
                let seg = past.div_ceil(most).next_multiple_of(256).max(least);
                let segs = past.div_ceil(seg);
                for c in (0..t).step_by(ATTEND) {
                    let (tt, v) = ((t - c).min(ATTEND) as u32, (c * h * 256) as u64);
                    let mut picks = 0;
                    if let Some(x) = index.as_ref().filter(|_| (pos + c + tt as usize) / 4 > PICKS) {
                        // attention has not started, so its scratch memory can hold the scores
                        let most = (pos + t) / 4;
                        let seg = if t > FEW { 1024 } else { 128 };
                        let ask = own + ((c * inp.rows + 128) * 4) as u64;
                        launch!(g, &k.block_score, [most.div_ceil(seg) as u32, tt, 1], ask, x.qn, self.turns, blocks, w.part, (pos + c) as i32, row, seg as i32, most as i32, eps)?;
                        launch!(g, &k.block_pick, [tt, 1, 1], w.part, w.picks, (pos + c) as i32, most as i32)?;
                        picks = w.picks;
                    }
                    let (tile, wide) = k.tile(h / kv, tt as usize, picks != 0);
                    launch!(g, tile, [segs as u32, kv as u32, tt.div_ceil(wide as u32)], w.qq + v, w.qs + v / 16, kc, ks, vc, vs, w.part, tt as i32, (pos + c) as i32, ctx as i32, seg as i32, first as i32, picks)?;
                    let gates = w.a + (c * inp.rows * 4) as u64;
                    launch!(g, &k.attn_merge, [h as u32, tt, 1], w.part, gates, w.act.q + v, w.act.s + v / 8, w.act.m + v / 8, h as i32, segs as i32, row)?;
                }
                out
            }
        };
        note!(self, if self.cfg.full[l.min(self.cfg.layers - 1)] || l == self.cfg.layers { "attention, core" } else { "delta net, state" });
        self.mm(out, w.act, w.y, self.cfg.n, t)?;
        self.pending = Pending { y: w.y, inject: w.inject, ..Default::default() };
        let what = if l == self.cfg.layers { "draft" } else if self.cfg.full[l] { "attention, matrix out" } else { "delta net, matrix out" };
        self.mark(what)?;
        if let Some((l, t, kind)) = self.late.take() {
            self.routed.wait()?;
            self.pending.extra = self.misses(l, t, kind, &[true; 256])?;
            self.mark("GPU waits for CPU")?;
        }
        Ok(())
    }

    /// The second half of layer `l` for rows `from..from + t`.
    fn ffn(&mut self, l: usize, from: usize, t: usize) -> Result<()> {
        let n = self.cfg.n;
        // the CPU needs the expert inputs too
        let host = if self.cfg.moe { self.mail.m.dev + self.mail.x as u64 } else { 0 };
        self.prep(&self.layers[l].norm2, from, t, host)?;
        note!(self, "norm before feed forward");
        let w = &self.w;
        let (g, k, tt) = (&self.gpu, &self.k, t as u32);
        match &self.layers[l].ffn {
            Ffn::Dense { gate, up, down } => {
                let ff = gate.rows;
                let half = w.a + (t * ff * 4) as u64;
                self.mm(gate, w.act, w.a, ff, t)?;
                self.mm(up, w.act, half, ff, t)?;
                launch!(g, &k.silu_mul, [(t * ff).div_ceil(256) as u32, 1, 1], w.a, half, w.c, (t * ff) as i32)?;
                launch!(g, &k.quantize, [(t * ff).div_ceil(256) as u32, 1, 1], w.c, w.act.q, w.act.s, w.act.m, (t * ff / 32) as i32)?;
                self.mm(down, w.act, w.y, n, t)?;
                self.pending = Pending { y: w.y - (from * n * 4) as u64, ..Default::default() };
                self.mark("feed forward")
            }
            Ffn::Moe { router, shared, shared_ty, down, kind, table, .. } => {
                let (ff, sff, kind) = (self.cfg.ff, self.cfg.shared_ff, *kind);
                let m = &self.mail;
                let second = self.second.as_ref().filter(|_| self.how.beside && t <= FEW);
                if let Some(s) = second {
                    s.half.record()?;
                    s.s.after(&s.half)?;
                    let (gb, gl) = kernels::gate_up_grid(sff);
                    let h = Act { q: s.h.p, s: s.h.p + 16384, m: s.h.p + 32768, f: 0 };
                    launch_on!(g, &s.s, &k.fmt[shared_ty].gate_up, [gb, tt, 1], *shared, w.zeros, w.act.q, w.act.s, w.act.m, h.q, h.s, h.m, sff as i32, n as i32, gl, 1i32)?;
                    let ((bx, ls), (f, by)) = (kernels::mm_grid(down.rows, down.cols), k.fmt[&down.ty].mm(t));
                    launch_on!(g, &s.s, f, [bx, by, 1], down.p, h.q, h.s, h.m, w.y, down.rows as i32, down.cols as i32, ls, n as i32)?;
                    s.s.record(&s.joined)?;
                }
                if t > 2 {
                    launch!(g, &k.mm_f32_4, [33, tt.div_ceil(4), 1], *router, w.n, w.router, 257i32, n as i32, t as i32)?;
                } else {
                    launch!(g, &k.mm_f32, [65, tt, 1], *router, w.n, w.router, 257i32, n as i32)?;
                }
                launch!(g, &k.topk, [tt, 1, 1], w.router, w.ids, w.wt, m.m.dev + m.ids as u64, m.m.dev + m.wt as u64, 257i32)?;
                self.routed.record()?;
                note!(self, "router");
                let (f, h) = (&k.fmt[&kind.ty], w.hact);
                let ((gb, gl), (db, dt)) = (kernels::gate_up_grid(ff), kernels::down_grid(n));
                if t > FEW {
                    assert!(from == 0);
                    self.grouped(l, t)?;
                    return self.mark("experts");
                }
                launch!(g, &f.gate_up, [gb, tt * 8, 1], *table, w.ids, w.act.q, w.act.s, w.act.m, h.q, h.s, h.m, ff as i32, n as i32, gl, 8i32)?;
                launch!(g, &k.fmt[&kind.down].down, [db, tt, 1], *table, w.ids, w.wt, h.q, h.s, h.m, w.moe, ff as i32, n as i32, dt, kind.start(n * ff))?;
                let (gb, gl) = kernels::gate_up_grid(sff);
                if second.is_none() {
                    launch!(g, &k.fmt[shared_ty].gate_up, [gb, tt, 1], *shared, w.zeros, w.act.q, w.act.s, w.act.m, h.q, h.s, h.m, sff as i32, n as i32, gl, 1i32)?;
                }
                note!(self, "experts, chosen");
                if second.is_none() {
                    self.mm(down, h, w.y, n, t)?;
                }
                if let Some(s) = second {
                    g.after(&s.joined)?;
                }
                note!(self, "experts, shared down");
                let later = self.how.defer && l + 1 < self.cfg.layers;
                if later {
                    self.late = Some((l, t, kind));
                }
                let extra = if later { 0 } else {
                    self.routed.wait()?;
                    self.misses(l, t, kind, &[true; 256])?
                };
                // the results start at row 0, `x` goes on at row `from`
                let back = |p: Ptr, row: usize| if p == 0 { 0 } else { p - (from * row * 4) as u64 };
                self.pending = Pending { y: back(self.w.y, n), gate: back(self.w.router, 257), moe: back(self.w.moe, n), extra: back(extra, n), inject: back(self.w.inject, 4) };
                self.mark(if l == self.cfg.layers { "draft: waits for CPU" } else { "GPU waits for CPU" })
            }
        }
    }

    /// Computes the chosen experts that live in RAM. Returns where the GPU finds their sum, or 0 if there were none.
    /// The feed forward of a long batch, after its router. Each expert's weights are read once for up to 8 tokens.
    /// Experts in RAM that several tokens chose visit the GPU; the CPU computes the others.
    fn grouped(&mut self, l: usize, t: usize) -> Result<()> {
        let (n, ff, sff) = (self.cfg.n, self.cfg.ff, self.cfg.shared_ff);
        let Ffn::Moe { shared_at, shared_ty, down, kind, .. } = &self.layers[l].ffn else { unreachable!() };
        let (shared, down, kind) = (*shared_at, *down, *kind);
        let (g, k, w, m, h) = (&self.gpu, &self.k, &self.w, &self.mail, self.w.hact);
        let sf = &k.fmt[shared_ty];
        // the lists of what to compute depend on the router
        self.routed.wait()?;
        let ids = unsafe { m.m.slice::<u8>(m.ids, t * 8) };
        let (list, here) = unsafe { (m.m.slice_mut::<Group>(m.plan, PLAN_HERE / size_of::<Group>()), m.m.slice_mut::<u8>(m.plan + PLAN_HERE, t * 8)) };
        let mut of = vec![vec![]; 256];
        for (i, &e) in ids.iter().enumerate() {
            of[e as usize].push(i as u16);
        }
        let at = &self.where_[l];
        let ram = |e: usize| if let Place::Ram(o) = at[e] { Some(self.ram.at(o)) } else { None };
        let mut guests: Vec<usize> = (0..256).filter(|&e| of[e].len() >= VISIT && ram(e).is_some()).collect();
        guests.sort_by_key(|&e| std::cmp::Reverse(of[e].len()));
        let mut alone = [false; 256];
        (0..256).for_each(|e| alone[e] = ram(e).is_some() && !guests.contains(&e));
        for (h, &e) in here.iter_mut().zip(ids) {
            *h = !alone[e as usize] as u8;
        }
        g.write_async(w.plan + PLAN_HERE as u64, &m.m, m.plan + PLAN_HERE, t * 8)?;

        let mut used = 0;
        // queues the experts at the given addresses
        let mut queue = |lists: Vec<(Ptr, &[u16])>, kind: Kind, shared: bool| -> Result<()> {
            let sizes = groups(lists, &mut list[used..]);
            let (from, count) = (used * size_of::<Group>(), sizes.iter().map(|s| s.1 as usize).sum::<usize>());
            g.write_async(w.plan + from as u64, &m.m, m.plan + from, count * size_of::<Group>())?;
            used += count;
            let (f, ff, shift) = if shared { (sf, sff, 0i32) } else { (&k.fmt[&kind.ty], ff, 3) };
            let ((gb, gr), (db, dr)) = kernels::group_grid(ff, n);
            let some = || sizes.iter().enumerate().filter(|(_, s)| s.1 > 0).map(|(z, s)| (z, w.plan + from as u64 + s.0, s.1));
            for (z, p, c) in some() {
                launch!(g, &f.gate_up_n[z], [gb, c, 1], p, w.act.q, w.act.s, w.act.m, h.q, h.s, h.m, ff as i32, n as i32, gr, shift)?;
            }
            for (z, p, c) in some().filter(|_| !shared) {
                launch!(g, &k.fmt[&kind.down].down_n[z], [db, c, 1], p, h.q, h.s, h.m, w.a, ff as i32, n as i32, kind.start(n * ff), dr)?;
            }
            Ok(())
        };
        queue((0..256).filter(|&e| !of[e].is_empty()).filter_map(|e| if let Place::Vram(o) = at[e] { Some((self.experts + o as u64, &of[e][..])) } else { None }).collect(), kind, false)?;
        let bytes = kind.in_ram().bytes(n * ff);
        let room = self.porch.m.bytes / 2;
        for v in guests.chunks((room / bytes).min(VISITORS)) {
            let half = self.porch.turn.get();
            self.porch.turn.set(!half);
            let (slot, sent, used) = (|i: usize| half as usize * room + i * bytes, &self.porch.sent[half as usize], &self.porch.used[half as usize]);
            // the copies of two rounds ago have to be done with this half
            sent.wait()?;
            let pairs: Vec<_> = v.iter().enumerate().map(|(i, &e)| (ram(e).unwrap() as *const u8, self.porch.m.ptr::<u8>(slot(i)))).collect();
            unsafe { cpu::copy_out(&self.pool, &pairs, bytes) };
            // the attention's scratch memory is free: the router came after it, and its result is here
            self.porch.road.after(used)?;
            self.porch.road.write(w.part + slot(0) as u64, &self.porch.m, slot(0), v.len() * bytes)?;
            self.porch.road.record(sent)?;
            g.after(sent)?;
            queue(v.iter().enumerate().map(|(i, &e)| (w.part + slot(i) as u64, &of[e][..])).collect(), kind.in_ram(), false)?;
            used.record()?;
        }
        launch!(g, &k.group_sum, [n as u32 / 256, t as u32, 1], w.a, w.wt, w.plan + PLAN_HERE as u64, w.moe, n as i32)?;
        let rows: Vec<u16> = (0..t as u16).collect();
        queue(vec![(shared, &rows)], kind, true)?;
        self.mm(&down, h, w.y, n, t)?;
        self.stats.visits += guests.len() as u64;
        let extra = self.misses(l, t, kind, &alone)?;
        self.pending = Pending { y: self.w.y, gate: self.w.router, moe: self.w.moe, extra, inject: self.w.inject };
        Ok(())
    }

    /// Computes the chosen experts for which `alone` is set.
    fn misses(&mut self, l: usize, t: usize, kind: Kind, alone: &[bool; 256]) -> Result<Ptr> {
        let n = self.cfg.n;
        let (ids, wt) = unsafe { (self.mail.m.slice::<u8>(self.mail.ids, t * 8), self.mail.m.slice::<f32>(self.mail.wt, t * 8)) };
        if let Some(r) = &mut self.routes {
            r.extend([l as u8, t as u8]);
            r.extend(ids);
        }
        let mut jobs = vec![];
        for (i, (&e, &weight)) in ids.iter().zip(wt).enumerate() {
            self.uses[l][e as usize] += 1.0;
            if let Some(x) = &mut self.exchange {
                x.used(l, e as usize, matches!(self.where_[l][e as usize], Place::Ram(_)), t - 1 - i / 8);
            }
            if weight < self.how.skip && matches!(self.where_[l][e as usize], Place::Ram(_)) && t <= FEW {
                self.stats.skipped += 1;
                continue;
            }
            if let (Place::Ram(o), true) = (self.where_[l][e as usize], alone[e as usize]) {
                let kind = kind.in_ram();
                jobs.push(Job { ty: kind.ty, down: kind.down, blob: self.ram.at(o), token: i / 8, weight });
            }
        }
        self.stats.lookups += ids.len() as u64;
        if jobs.is_empty() {
            return Ok(0);
        }
        let t0 = std::time::Instant::now();
        let (x, y) = unsafe { (self.mail.m.slice::<f32>(self.mail.x, t * n), self.mail.m.slice_mut::<f32>(self.mail.y, t * n)) };
        y.fill(0.0);
        cpu::experts(&self.pool, &mut self.scratch, &mut jobs, x, y, cpu::Shape { n, ff: self.cfg.ff, curve: gguf::Curve::Silu });
        self.stats.misses += jobs.len() as u64;
        self.stats.cpu_ms += t0.elapsed().as_secs_f64() * 1e3;
        Ok(self.mail.m.dev + self.mail.y as u64)
    }

    /// Multiplies every dense matrix by the same activations, over and over for `seconds`, and compares each result with
    /// the first one that came out twice in a row. Returns the number of wrong products.
    pub fn soak_weights(&self, seconds: f64, tokens: usize) -> Result<usize> {
        let mut mats = vec![(String::from("output"), self.output)];
        for (l, layer) in self.layers.iter().enumerate() {
            match &layer.mixer {
                Mixer::Gdn { inp, out, .. } | Mixer::Full { inp, out, .. } => {
                    mats.extend(inp.parts.iter().map(|m| (format!("layer {l} in"), m.0)));
                    mats.push((format!("layer {l} out"), *out));
                }
            }
            match &layer.ffn {
                Ffn::Dense { gate, up, down } => mats.extend([(format!("layer {l} gate"), *gate), (format!("layer {l} up"), *up), (format!("layer {l} down"), *down)]),
                Ffn::Moe { down, .. } => mats.push((format!("layer {l} shared down"), *down)),
            }
        }
        let a = self.w.act;
        let q: Vec<i8> = (0..8 * 12288u32).map(|i| (i.wrapping_mul(2654435761) >> 24) as i8).collect();
        let q = &q[..q.len().min(8 * mats.iter().map(|m| m.1.cols).max().unwrap())];
        let m: Vec<i16> = q.chunks(16).map(|c| c.iter().map(|&v| v as i16).sum()).collect();
        self.gpu.write(a.q, q)?;
        self.gpu.write(a.m, &m)?;
        self.gpu.write(a.s, &vec![0.01f32; q.len() / 32])?;
        let mut buf = vec![0u64; 4 * self.cfg.vocab];
        let mut one = |m: &Mat| -> Result<u64> {
            let y = if m.rows == self.cfg.vocab { self.w.logits } else { self.w.a };
            let b = &mut buf[..tokens * m.rows / 2];
            self.mm(m, a, y, m.rows, tokens)?;
            self.gpu.read(b, y)?;
            Ok(b.iter().fold(0, |h, x| (h ^ x).wrapping_mul(0x9E37_79B9_7F4A_7C15).rotate_left(29)))
        };
        let mut good = vec![];
        for (_, m) in &mats {
            let mut h = one(m)?;
            loop {
                let again = one(m)?;
                if again == h {
                    break;
                }
                h = again;
            }
            good.push(h);
        }
        let mut wrong = vec![0usize; mats.len()];
        let (t0, mut n, mut bytes) = (std::time::Instant::now(), 0, 0u64);
        while t0.elapsed().as_secs_f64() < seconds {
            for (i, (_, m)) in mats.iter().enumerate() {
                wrong[i] += (one(m)? != good[i]) as usize;
                n += 1;
                bytes += m.bytes();
            }
        }
        for (i, (name, m)) in mats.iter().enumerate().filter(|m| wrong[m.0] > 0) {
            println!("{name} {:?} {}x{}: {} wrong", m.ty, m.cols, m.rows, wrong[i]);
        }
        let all = wrong.iter().sum();
        println!("{} matrices, {tokens} tokens: {n} products, {:.0} GB of weights read in {:.0} s, wrong: {all}", mats.len(), bytes as f64 / 1e9, t0.elapsed().as_secs_f64());
        Ok(all)
    }

    /// Repeats one `ffn_down` and searches, for every wrong row, the single stored bit whose flip explains all 8 tokens.
    pub fn explain(&self, layer: usize, rounds: usize) -> Result<()> {
        let Ffn::Dense { down: m, .. } = &self.layers[layer].ffn else { return Err("this model has no dense feed forward".into()) };
        let t = self.gguf.tensor(&format!("blk.{layer}.ffn_down.weight"))?;
        let a = self.w.act;
        let q: Vec<i8> = (0..8 * m.cols as u32).map(|i| (i.wrapping_mul(2654435761) >> 24) as i8).collect();
        let sums: Vec<i16> = q.chunks(16).map(|c| c.iter().map(|&v| v as i16).sum()).collect();
        self.gpu.write(a.q, &q)?;
        self.gpu.write(a.m, &sums)?;
        self.gpu.write(a.s, &vec![0.01f32; q.len() / 32])?;
        let mut all = vec![];
        for _ in 0..rounds {
            self.mm(m, a, self.w.a, m.rows, 8)?;
            all.push(self.gpu.read_vec(self.w.a, 8 * m.rows)?);
        }
        let rb = m.ty.row_bytes(m.cols);
        let bb = m.ty.row_bytes(256);
        let (mut raw, mut left) = (vec![0u8; rb], 40);
        for row in 0..m.rows {
            // the majority of all rounds is the truth for this row
            let col: Vec<[u32; 8]> = all.iter().map(|v| std::array::from_fn(|t| v[t * m.rows + row].to_bits())).collect();
            let good = *col.iter().max_by_key(|c| col.iter().filter(|d| d == c).count()).unwrap();
            for (r, c) in col.iter().enumerate().filter(|(_, c)| **c != good) {
                if left == 0 {
                    return Ok(());
                }
                left -= 1;
                let e: [f64; 8] = std::array::from_fn(|t| f32::from_bits(c[t]) as f64 - f32::from_bits(good[t]) as f64);
                let norm = e.iter().map(|v| v * v).sum::<f64>().sqrt();
                self.gguf.read(t, row * rb, &mut raw, false)?;
                let mut best = (f64::MAX, 0, 0);
                let (mut w0, mut w1) = ([0f32; 256], [0f32; 256]);
                for b in 0..m.cols / 256 {
                    let block = &raw[b * bb..(b + 1) * bb];
                    gguf::quant::dequantize(m.ty, block, &mut w0);
                    for bit in 0..bb * 8 {
                        let mut x = block.to_vec();
                        x[bit / 8] ^= 1 << (bit % 8);
                        gguf::quant::dequantize(m.ty, &x, &mut w1);
                        let mut d = 0f64;
                        for t in 0..8 {
                            let qq = &q[t * m.cols + b * 256..][..256];
                            let p: f64 = (0..256).filter(|&i| w0[i] != w1[i]).map(|i| (w1[i] - w0[i]) as f64 * qq[i] as f64 * 0.01).sum();
                            d += (p - e[t]).powi(2);
                        }
                        let d = d.sqrt() / norm;
                        if d < best.0 {
                            best = (d, b, bit);
                        }
                    }
                }
                let changed = (0..8).filter(|&t| c[t] != good[t]).count();
                println!("round {r:>3} row {row:>4} (tile {:>3}, lane {:>2}) tokens {changed}  best single bit: block {:>2} word {:>2} bit {:>2}, unexplained {:.4}", row / 32, row % 32, best.1, best.2 / 32, best.2 % 32, best.0);
            }
        }
        Ok(())
    }

    /// A checksum for every 16 MiB of weights as they are in VRAM now.
    pub fn weight_sums(&self) -> Result<Vec<u64>> {
        let mut buf = vec![0u64; 2 << 20];
        let mut out = vec![];
        for m in [&self.mem[0], &self.mem[3]] {
            for at in (0..m.bytes / 8).step_by(buf.len()) {
                let b = &mut buf[..(2 << 20).min(m.bytes / 8 - at)];
                self.gpu.read(b, m.p + at as u64 * 8)?;
                out.push(b.iter().fold(0u64, |h, x| (h ^ x).wrapping_mul(0x9E37_79B9_7F4A_7C15).rotate_left(29)));
            }
        }
        Ok(out)
    }

    pub fn save_usage(&self) -> Result<()> {
        if self.cfg.moe { memory::save_profile(&self.profile_path, &self.uses) } else { Ok(()) }
    }
}

/// Values in one convolution window.
pub(crate) const WINDOW: usize = KEPT_ROWS * KEPT;
/// Recurrent state of one layer.
pub(crate) const STATE: usize = 32 * 128 * 128;

/// Rows of `Norm::Streams::down`: 256, then one for each stream; whole tiles.
pub(crate) const LOW: usize = 288;
/// Positions the convolution after the n-gram memory can look back to, with room to take a token back.
pub(crate) const RING: usize = 16;

/// Most pieces the attention kernel splits the past into.
pub(crate) const SEGMENTS: usize = 16;

/// Cuts lists of lookups into groups of the sizes in `GROUPS`, largest first. Returns (byte offset, groups) for each size.
fn groups(mut lists: Vec<(Ptr, &[u16])>, out: &mut [Group]) -> [(u64, u32); 4] {
    let mut n = 0;
    GROUPS.map(|size| {
        let from = n;
        for (expert, v) in lists.iter_mut() {
            while v.len() >= size {
                let mut lookup = [0; 8];
                lookup[..size].copy_from_slice(&v[..size]);
                out[n] = Group { expert: *expert, lookup };
                (*v, n) = (&v[size..], n + 1);
            }
        }
        ((from * size_of::<Group>()) as u64, (n - from) as u32)
    })
}

/// Where experts wait on their way to a short visit in VRAM: two halves, filled in turn.
struct Porch {
    m: Pinned,
    turn: Cell<bool>,
    /// The copy of a half arrived; the kernels that needed it are done.
    sent: [Event; 2],
    used: [Event; 2],
    /// The copies have a queue of their own: they travel while the GPU computes the experts that it has.
    road: cuda::Stream,
}

/// Lookups in one batch from which an expert in RAM visits the GPU.
const VISIT: usize = 2;
/// Most of them on the way at once.
const VISITORS: usize = 8;
