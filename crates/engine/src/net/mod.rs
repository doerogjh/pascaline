//! The engine for everything but Qwen: layers of attention and a feed forward, described by `Spec`.
//!
//! It has kernels, caches and work buffers of its own. Both halves of a layer are `x = (x + scale norm(op(norm(x)))) after`, and one
//! kernel closes a half and opens the next, so a layer is: that, the products for queries, keys and values, the cache, attention,
//! its output, that again, gate and up, the curve, down.
mod load;
mod wing;
mod moe;
mod spec;
use moe::{Experts, Moe};
pub use spec::{ALL, ARCHS, Choice, Kind, Layer, Spec, States, Way};

use crate::history::Mark;
use crate::model::{About, Model};
use crate::text::Text;
use crate::{Act, Footprint, IN_FILE, Mat, Profile, Result, Stats};
use cuda::{Event, Gpu, Pinned, Ptr, Vram, launch};
use gguf::{Gguf, Ty};
use kernels::MOST;
use kernels::net::Net as Kernels;
use memory::Ram;

/// Most tokens of one batch.
const BATCH: usize = 512;
/// Positions in a block of the caches.
const BLOCK: usize = 256;
/// Most pieces into which the past of one token is cut.
const SEGMENTS: usize = 16;

/// Matrices with the same input. `at`: where the results of each start in a row of `rows` values. Those of one format that lie side by
/// side are one product.
#[derive(Clone)]
struct Parts {
    mats: Vec<(Mat, usize)>,
    /// The same for every matrix of the file, in the order in which they were asked for.
    at: Vec<usize>,
    rows: usize,
}

/// A cache for the layers with one window: `ring` blocks of `block` bytes, used in turn.
#[derive(Clone, Copy, Default)]
struct Cache {
    p: Ptr,
    block: usize,
    ring: usize,
    window: usize,
    /// Blocks before this one are lost for the present conversation.
    floor: usize,
}

/// `x = (x + norm(op(norm(x)))) after`, the unit of which all models consist.
#[derive(Clone)]
struct Half {
    layer: usize,
    /// Weights of the norm before it, or 0: x goes in as it is.
    norm: Ptr,
    /// Of the norm of its result, or 0.
    post: Ptr,
    after: f32,
    /// Dory 2: what depends on the round.
    round: Option<Round>,
    op: Op,
}

/// Dory 2: the input of a half is `norm(x) w + shift`, plus `up(gate * down(that))`, and `Half::post` multiplies its result without a norm.
#[derive(Clone, Copy)]
struct Round {
    shift: Ptr,
    down: Mat,
    gate: Ptr,
    up: Mat,
}

/// Dory 2, between the rounds, see `net_round`.
struct Between {
    /// FP16.
    update: Ptr,
    bias: Ptr,
    /// For every round, those for its input and for the state after it: (weights, shift, mix, rate).
    of: Vec<[Ptr; 4]>,
    /// [BATCH][np] each: the state, the input of all rounds, the input of the present one, and its product.
    h: Ptr,
    input: Ptr,
    l: Ptr,
    p: Ptr,
    /// The input of a half before its adapter.
    plain: Ptr,
}

#[derive(Clone)]
enum Op {
    Attention(Attention),
    Feed(Feed),
    Experts(Experts),
    Own(Own),
    States(Scan),
    Delta(Delta),
}

#[derive(Clone)]
struct Attention {
    inp: Parts,
    /// Where queries, keys, values and the gate of the result start in a row of `inp`.
    q: usize,
    k: usize,
    v: usize,
    gate: Option<usize>,
    /// For queries, keys and values, or 0.
    bias: [Ptr; 3],
    /// Weights of the norms of queries and keys, or 0.
    qn: Ptr,
    kn: Ptr,
    turns: Ptr,
    /// FP16 matrices from latent rows to keys and values, or 0.
    latent: Ptr,
    out: Mat,
    /// Which cache, and where this layer's part of a block starts.
    cache: usize,
    at: usize,
    writes: bool,
}

#[derive(Clone)]
struct Feed {
    /// Gate and up, or only up.
    hidden: Parts,
    down: Mat,
    /// Hidden values that exist; the matrices have room for more.
    ff: usize,
}

/// Adds the values that this layer has for each token: up(gelu(gate x) * values).
#[derive(Clone)]
struct Own {
    gate: Mat,
    up: Mat,
}

/// Mamba-2.
#[derive(Clone)]
struct Scan {
    inp: Mat,
    out: Mat,
    /// Weights [4][channels] and bias of the convolution.
    conv: Ptr,
    conv_bias: Ptr,
    a: Ptr,
    d: Ptr,
    dt_bias: Ptr,
    norm: Ptr,
    /// The last 3 inputs of the convolution, then [inner][128] numbers.
    state: Ptr,
}

/// The delta net of Dory 2. A row of `inp`: [values][keys][query][z][alpha][beta].
#[derive(Clone)]
struct Delta {
    inp: Parts,
    out: Mat,
    /// Weights [4][channels] of the convolution.
    conv: Ptr,
    a: Ptr,
    dt_bias: Ptr,
    norm: Ptr,
    /// The last 3 inputs of the convolution, then the numbers of the heads.
    state: Ptr,
}

/// Where those values come from: a table per token, and a product with the embedding.
struct OwnInput {
    table: Table,
    /// FP16, [layer][column][256 rows].
    w: Ptr,
    norm: Ptr,
    /// [BATCH][layers][256] and, with the product, [layers][BATCH][256].
    tok: Ptr,
    all: Ptr,
}

struct Work {
    /// The state between the layers, [BATCH][n].
    x: Ptr,
    /// Input of the present products.
    act: Act,
    /// Results of attention, [BATCH][heads * d], or hidden values.
    mid: Act,
    /// Results of `Parts`.
    a: Ptr,
    /// Tokens whose feed forward fits into `a` and `mid`.
    wide: usize,
    /// Of a Mamba layer: after the convolution, [BATCH][channels], and after the states, [BATCH][inner].
    conv: Ptr,
    scan: Ptr,
    /// What a half adds, [BATCH][n].
    y: Ptr,
    q: Ptr,
    qs: Ptr,
    part: Ptr,
    part_bytes: usize,
    /// [MOST][vocabulary, rounded up to whole tiles].
    logits: Ptr,
}

/// Markers in the queue of a long prompt. Each one is waited for by itself: the driver's wait has a limit, and a prompt of many batches
/// may take longer than that.
struct Pace {
    marks: [Event; 4],
    /// Where the oldest open marker is, and how many there are.
    at: usize,
    open: usize,
}

impl Pace {
    /// Halves between two markers.
    const EVERY: usize = 16;

    fn new() -> Result<Pace> {
        let e = || Event::new(false);
        Ok(Pace { marks: [e()?, e()?, e()?, e()?], at: 0, open: 0 })
    }
    fn next(&mut self) -> Result<()> {
        self.marks[self.at].wait()?;
        (self.at, self.open) = ((self.at + 1) % 4, self.open - 1);
        Ok(())
    }
    fn tick(&mut self) -> Result<()> {
        if self.open == 4 {
            self.next()?;
        }
        self.marks[(self.at + self.open) % 4].record()?;
        self.open += 1;
        Ok(())
    }
    fn finish(&mut self) -> Result<()> {
        while self.open > 0 {
            self.next()?;
        }
        Ok(())
    }
}

/// Host memory: embeddings of two batches and logits of two tokens.
struct Mail {
    m: Pinned,
    embed: [usize; 2],
    own: [usize; 2],
    logits: usize,
    turn: usize,
    /// The GPU has read that half.
    sent: [Event; 2],
    rows: [Event; 2],
}

/// A row for every token: in RAM, and those of rare scripts in the file when RAM is short.
struct Table {
    ram: Ram,
    ty: Ty,
    row: usize,
    file: Option<(std::fs::File, u64, Vec<u32>)>,
}

impl Table {
    fn read(&self, id: u32, scale: f32, x: &mut [f32]) -> Result<()> {
        let slot = self.file.as_ref().map_or(id, |f| f.2[id as usize]);
        match &self.file {
            Some((f, start, _)) if slot == IN_FILE => {
                let mut b = vec![0u8; self.row];
                host::sys::read_exact_at(f, &mut b, start + (id as usize * self.row) as u64).map_err(|e| format!("reading a token embedding: {e}"))?;
                gguf::quant::dequantize(self.ty, &b, x);
            }
            _ => gguf::quant::dequantize(self.ty, unsafe { std::slice::from_raw_parts(self.ram.at(slot as usize * self.row), self.row) }, x),
        }
        if scale != 1.0 {
            x.iter_mut().for_each(|v| *v *= scale);
        }
        Ok(())
    }
}

pub struct Net {
    pub spec: Spec,
    pub gguf: Gguf,
    pub ctx: usize,
    pub foot: Footprint,
    pub stats: Stats,
    pub profile: Option<Profile>,
    /// When set, the state after every layer is stored here.
    pub trace: Option<Vec<Vec<f32>>>,
    pub ends: Vec<u32>,
    pub most: usize,
    /// Guess that a text goes on as it did after the same tokens earlier.
    pub repeat: bool,
    /// Keys are FP16 and queries FP32 instead of int8.
    exact: u8,
    pos: usize,
    text: Text,
    /// The last such guess was right to its end.
    streak: bool,
    halves: Vec<Half>,
    /// The rows of all work buffers: `Spec::n` rounded up to whole blocks of 256.
    np: usize,
    /// What the Mamba layers remember: address and bytes.
    states: (Ptr, usize),
    out_norm: Ptr,
    output: Mat,
    caches: Vec<Cache>,
    w: Work,
    mail: Mail,
    pace: Pace,
    wing: Option<wing::Wing>,
    between: Option<Between>,
    embed: Table,
    own: Option<OwnInput>,
    moe: Option<Moe>,
    /// Tokens of the last batch that were not taken through the last layers.
    skipped: usize,
    _mem: Vec<Vram>,
    k: Kernels,
    pub gpu: Gpu,
}

/// What still has to be added to `x`: the result of a half, the norm for it, and the factor after it.
#[derive(Clone, Copy)]
struct Owed {
    y: Ptr,
    /// Of the experts in VRAM and in RAM, or 0.
    more: (Ptr, Ptr),
    post: Ptr,
    after: f32,
}

impl Net {
    fn mark(&mut self, what: &'static str) -> Result<()> {
        self.profile.as_mut().map_or(Ok(()), |p| p.mark(what))
    }

    fn shorter(&mut self) {
        if let Some(w) = &mut self.wing {
            w.stale = true;
        }
    }

    fn finish(&mut self) -> Result<()> {
        self.pace.finish()?;
        self.gpu.sync()?;
        self.profile.as_mut().map_or(Ok(()), |p| p.collect())
    }

    /// y = W x for `t` tokens. Rows of y are `stride` values apart.
    fn mm(&self, w: &Mat, x: Act, y: Ptr, stride: usize, t: usize) -> Result<()> {
        let f = &self.k.mm[&w.ty];
        let (rows, cols) = (w.rows as i32, w.cols as i32);
        if t > MOST {
            return launch!(self.gpu, &f.long, kernels::net::long_grid(w.ty, w.rows, t), w.p, x.q, x.s, x.m, y, rows, cols, t as i32, stride as i32);
        }
        let ((f, groups), (blocks, ls)) = (f.few(t), kernels::net::grid(w.rows, w.cols));
        launch!(self.gpu, f, [blocks, groups, 1], w.p, x.q, x.s, x.m, y, rows, cols, ls, stride as i32, t as i32)
    }

    fn parts(&self, w: &Parts, x: Act, t: usize) -> Result<()> {
        w.mats.iter().try_for_each(|(m, at)| self.mm(m, x, self.w.a + *at as u64 * 4, w.rows, t))
    }

    /// Adds what is owed to x and prepares the next input: normed with the weights `norm`, as int8.
    ///
    /// `also`: where the state goes that is only divided by its size, and the normed one for the CPU, or 0.
    fn step(&self, owed: Option<Owed>, norm: Ptr, shift: Ptr, t: usize, also: (Ptr, Ptr)) -> Result<()> {
        let (w, s) = (&self.w, &self.spec);
        let o = owed.unwrap_or(Owed { y: 0, more: (0, 0), post: 0, after: 1.0 });
        let flags = (norm != 0) as i32 | ((o.post != 0 && self.between.is_none()) as i32) << 1;
        let (n, np) = (s.n as i32, self.np as i32);
        launch!(
            self.gpu, &self.k.prep, [t as u32, 1, 1], w.x + (self.skipped * self.np * 4) as u64, o.y, o.more.0, o.more.1, o.post, norm, shift, also.0, also.1, w.act.q, w.act.s, w.act.m, n, np, np, 1f32, o.after, s.eps, s.eps_post, flags
        )
    }

    /// Keys and values of the batch go into the cache, then its queries look at everything before them.
    fn attention(&self, l: usize, b: &Attention, pos: usize, t: usize) -> Result<()> {
        let s = &self.spec.layers[l];
        // channels of a key and of what a head sums up
        let (dk, dv) = if b.latent != 0 { (576, 512) } else { (s.d, s.d) };
        let (g, w, h) = (&self.gpu, &self.w, &self.k.heads[&(dk, self.exact)]);
        self.parts(&b.inp, w.act, t)?;
        let c = self.caches[b.cache];
        let (cache, block, ring) = (c.p + b.at as u64, c.block as u64, c.ring as i32);
        let row = b.inp.rows as i32;
        let from = |at: usize| w.a + at as u64 * 4;
        let normed = (b.kn != 0 || b.qn != 0) as i32;
        if b.latent != 0 {
            launch!(g, &h.kv, [t as u32, 1, 1], from(b.k), b.kn, b.turns, cache, block, ring, pos as i32, row, self.spec.eps)?;
            launch!(g, &h.q, [s.heads as u32, t.div_ceil(8) as u32, 1], from(b.q), b.latent, b.turns, w.q, w.qs, s.heads as i32, pos as i32, row, t as i32, s.scale)?;
        } else if b.writes {
            let flags = normed | (self.spec.value_norm as i32) << 1;
            launch!(
                g, &h.kv, [s.kv as u32, t as u32, 1], from(b.k), from(b.v), b.bias[1], b.bias[2], b.kn, b.turns, cache, block, ring, s.kv as i32, pos as i32, row, self.spec.eps, flags
            )?;
        }
        if b.latent == 0 {
            launch!(g, &h.q, [s.heads as u32, t as u32, 1], from(b.q), b.bias[0], b.qn, b.turns, w.q, w.qs, s.heads as i32, pos as i32, row, self.spec.eps, s.scale, self.spec.orig as i32, normed)?;
        }
        let one = s.heads * dk;
        let mut c0 = 0;
        while c0 < t {
            // how much of the past there is for the first token, and how it is cut
            let at = pos + c0;
            let first = (at + 1).saturating_sub(c.window) / BLOCK * BLOCK;
            let left = t - c0;
            let (_, wide, per) = kernels::net::share(s.heads / s.kv, left, h.tile.len());
            let groups = s.heads / per * left.div_ceil(wide);
            let (most, least) = if left > MOST { (3, 4 * BLOCK) } else { ((28 / groups).clamp(1, SEGMENTS), BLOCK) };
            let bytes = |segs: usize| s.heads * segs * (dv + 2) * 4;
            let mut tt = left.min(w.part_bytes / bytes(most) / 16 * 16);
            if tt == 0 {
                return Err("internal: the buffer for attention is too small".into());
            }
            let span = at + tt - first;
            let seg = span.div_ceil(most).next_multiple_of(BLOCK).max(least);
            let segs = span.div_ceil(seg);
            tt = tt.min(left);
            let (z, wide, per) = kernels::net::share(s.heads / s.kv, tt, h.tile.len());
            let (q, qs) = (w.q + (c0 * one * h.wide.1) as u64, w.qs + (c0 * one / 16) as u64);
            launch!(
                g, &h.tile[z], [segs as u32, (s.heads / per) as u32, tt.div_ceil(wide) as u32], q, qs, cache, block, ring, w.part, s.heads as i32, s.kv as i32, per as i32, tt as i32,
                at as i32, seg as i32, c.window as i32
            )?;
            let o = (c0 * b.out.cols) as u64;
            let (q, qs, qm) = (w.mid.q + o, w.mid.s + o / 8, w.mid.m + o / 8);
            if b.latent != 0 {
                launch!(g, &h.merge, [s.heads as u32, tt.div_ceil(8) as u32, 1], w.part, b.latent, q, qs, qm, s.heads as i32, segs as i32, tt as i32)?;
            } else {
                let gate = b.gate.map_or(0, |v| from(c0 * b.inp.rows + v));
                launch!(g, &h.merge, [s.heads as u32, tt as u32, 1], w.part, gate, q, qs, qm, s.heads as i32, segs as i32, row)?;
            }
            c0 += tt;
        }
        self.mm(&b.out, self.w.mid, self.w.y, self.np, t)
    }

    fn feed_forward(&self, b: &Feed, t: usize) -> Result<()> {
        let (np, wide) = (self.np, self.w.wide);
        for c in (0..t).step_by(wide) {
            let (w, tt) = (&self.w, wide.min(t - c));
            let o = (c * np) as u64;
            self.parts(&b.hidden, Act { q: w.act.q + o, s: w.act.s + o / 8, m: w.act.m + o / 8, f: 0 }, tt)?;
            let (ff, h) = (b.down.cols, w.mid);
            let first = b.hidden.at[0];
            let up = b.hidden.at.get(1).map_or(0, |&u| u as i32 - first as i32);
            launch!(
                self.gpu, self.k.curve(self.spec.curve), [ff as u32 / 256, tt as u32, 1], w.a + first as u64 * 4, up, b.hidden.rows as i32, h.q, h.s, h.m, b.ff as i32, ff as i32
            )?;
            self.mm(&b.down, h, w.y + o * 4, np, tt)?;
        }
        Ok(())
    }

    fn own_values(&self, l: usize, b: &Own, t: usize) -> Result<()> {
        let (w, h) = (&self.w, self.w.mid);
        self.mm(&b.gate, w.act, w.a, 256, t)?;
        // the kernel finds the second factor behind the first
        let all = self.own.as_ref().ok_or("internal: no values per layer")?.all;
        let at = all + ((l * BATCH + self.skipped) * 256 * 4) as u64;
        let far = i32::try_from((at as i64 - w.a as i64) / 4).map_err(|_| "internal: buffers too far apart")?;
        launch!(self.gpu, self.k.curve(self.spec.curve), [1, t as u32, 1], w.a, far, 256i32, h.q, h.s, h.m, 256i32, 256i32)?;
        self.mm(&b.up, h, w.y, self.np, t)
    }

    fn states(&self, b: &Scan, t: usize) -> Result<()> {
        let s = self.spec.states.ok_or("internal: no sizes of the states")?;
        let (g, k, w, h) = (&self.gpu, &self.k.ssm, &self.w, self.w.mid);
        let (channels, row) = (s.channels(), b.inp.rows as i32);
        let wide = (channels.div_ceil(256)) as u32;
        let (inner, ch) = (s.inner as i32, channels as i32);
        self.mm(&b.inp, w.act, w.a, b.inp.rows, t)?;
        launch!(g, &k.conv, [wide, t as u32, 1], w.a, inner, row, b.state, b.conv, b.conv_bias, w.conv, ch)?;
        launch!(g, &k.keep, [wide, 1, 1], w.a, inner, row, b.state, ch, t as i32)?;
        let numbers = b.state + (3 * channels * 4) as u64;
        launch!(g, &k.scan, [s.inner as u32 / 16, 1, 1], w.a, row, w.conv, b.a, b.d, b.dt_bias, numbers, w.scan, inner, s.heads as i32, s.groups as i32, t as i32)?;
        launch!(g, &k.groups, [s.groups as u32, t as u32, 1], w.scan, b.norm, h.q, h.s, h.m, (s.inner / s.groups) as i32, self.spec.eps)?;
        self.mm(&b.out, h, w.y, self.np, t)
    }

    fn delta(&self, b: &Delta, t: usize) -> Result<()> {
        let s = self.spec.states.ok_or("internal: no sizes of the states")?;
        let (g, k, w, h) = (&self.gpu, &self.k.ssm, &self.w, self.w.mid);
        let (ch, row, wide) = (s.channels(), b.inp.rows as i32, s.channels().div_ceil(256) as u32);
        self.parts(&b.inp, w.act, t)?;
        launch!(g, &k.conv, [wide, t as u32, 1], w.a, 0i32, row, b.state, b.conv, 0u64, w.conv, ch as i32)?;
        launch!(g, &k.keep, [wide, 1, 1], w.a, 0i32, row, b.state, ch as i32, t as i32)?;
        let at = |i: usize| b.inp.at[i] as i32;
        launch!(g, &k.delta, [s.heads as u32, 1, 1], w.conv, w.a, at(3), at(4), at(5), row, b.a, b.dt_bias, b.state + (3 * ch * 4) as u64, w.scan, s.heads as i32, s.groups as i32, t as i32)?;
        launch!(g, &k.groups, [s.groups as u32, t as u32, 1], w.scan, b.norm, h.q, h.s, h.m, (s.inner / s.groups) as i32, self.spec.eps)?;
        self.mm(&b.out, h, w.y, self.np, t)
    }

    /// Adds the adapter of this round to the input of a half.
    fn adapt(&self, r: &Round, plain: Ptr, t: usize) -> Result<()> {
        let (g, w, np, no) = (&self.gpu, &self.w, self.np as i32, 0u64);
        let rank = r.down.rows as i32;
        self.mm(&r.down, w.act, w.a, r.down.rows, t)?;
        launch!(g, &self.k.prep, [t as u32, 1, 1], w.a, no, no, no, no, r.gate, no, no, no, w.mid.q, w.mid.s, w.mid.m, rank, rank, rank, 1f32, 1f32, 0f32, 0f32, 0i32)?;
        // what a half added before is in x by now
        self.mm(&r.up, w.mid, w.y, self.np, t)?;
        launch!(g, &self.k.prep, [t as u32, 1, 1], plain, w.y, no, no, no, no, no, no, no, w.act.q, w.act.s, w.act.m, np, np, np, 1f32, 1f32, 0f32, 0f32, 0i32)
    }

    /// Before round `i`, or after the last one. `x` is complete.
    fn round(&self, i: usize, t: usize) -> Result<()> {
        let b = self.between.as_ref().ok_or("internal: no rounds")?;
        let (g, np, last) = (&self.gpu, self.np, i == b.of.len());
        if i > 0 {
            launch!(g, &self.k.full, [np as u32 / 128, t.div_ceil(8) as u32, 1], b.update, b.l, b.p, np as i32, np as i32, t as i32)?;
        }
        let [w, shift, mix, _] = b.of[i.min(b.of.len() - 1)];
        let rate = b.of[i.max(1) - 1][3];
        launch!(g, &self.k.round, [t as u32, 1, 1], self.w.x, b.h, b.input, b.l, b.p, b.bias, rate, w, shift, mix, np as i32, self.spec.eps, (i == 0) as i32 | (last as i32) << 1)
    }

    fn embed(&mut self, tokens: &[u32]) -> Result<()> {
        let (n, np, t, s) = (self.spec.n, self.np, tokens.len(), &self.spec);
        self.mail.turn ^= 1;
        let (i, m) = (self.mail.turn, &self.mail);
        m.sent[i].wait()?;
        let out = unsafe { m.m.slice_mut::<f32>(m.embed[i], t * np) };
        for (&id, x) in tokens.iter().zip(out.chunks_exact_mut(np)) {
            let (x, rest) = x.split_at_mut(n);
            rest.fill(0.0);
            self.embed.read(id, s.embed_scale, x)?;
            if s.embed_norm {
                let f = 1.0 / (x.iter().map(|v| v * v).sum::<f32>() / n as f32 + s.eps).sqrt();
                x.iter_mut().for_each(|v| *v *= f);
            }
        }
        self.gpu.write_async(self.w.x, &m.m, m.embed[i], t * np * 4)?;
        if let Some(o) = &self.own {
            let row = s.layers.len() * 256;
            let out = unsafe { m.m.slice_mut::<f32>(m.own[i], t * row) };
            for (&id, x) in tokens.iter().zip(out.chunks_exact_mut(row)) {
                o.table.read(id, 16.0 / 2f32.sqrt(), x)?;
            }
            self.gpu.write_async(o.tok, &m.m, m.own[i], t * row * 4)?;
            launch!(
                self.gpu, &self.k.own, [s.layers.len() as u32, t.div_ceil(8) as u32, 1], o.w, self.w.x, o.tok, o.norm, o.all, np as i32, t as i32, BATCH as i32, s.eps * n as f32, 0.5f32.sqrt()
            )?;
        }
        self.mail.sent[i].record()?;
        self.mark("embeddings")
    }

    /// Runs at most `BATCH` tokens, of which the logits of the last `want` may be asked for. Then `w.act` holds what the output
    /// matrix needs, without the first `skipped` tokens.
    fn batch(&mut self, tokens: &[u32], want: usize) -> Result<()> {
        let mut t = tokens.len();
        if self.moe.is_some() {
            // the trades need a GPU without work, and a long batch would undo what the text before it made of them
            self.pace.finish()?;
            self.gpu.sync()?;
            self.trade(t <= kernels::FEW)?;
        }
        self.make_room(self.pos + t)?;
        self.embed(tokens)?;
        self.text.run(self.pos, tokens);
        let last = (self.pos + t - 1) / BLOCK;
        for c in &mut self.caches {
            c.floor = c.floor.max((last + 1).saturating_sub(c.ring));
        }
        let mut owed: Option<Owed> = None;
        let want = if self.trace.is_some() { t } else { want };
        self.skipped = 0;
        for i in 0..self.halves.len() {
            let l = self.halves[i].layer;
            let first = i == 0 || self.halves[i - 1].layer != l;
            if first && l == self.spec.free && want < t {
                self.skipped = t - want;
                t = want;
                if t == 0 {
                    break;
                }
                owed = owed.map(|o| Owed { y: o.y + (self.skipped * self.np * 4) as u64, ..o });
            }
            let round = self.spec.loops.filter(|r| first && l >= r.first && l <= r.first + r.per * r.count && (l - r.first).is_multiple_of(r.per));
            if let Some(r) = round {
                self.step(owed.take(), 0, 0, t, (0, 0))?;
                self.keep(true, t)?;
                self.round((l - r.first) / r.per, t)?;
            }
            let h = &self.halves[i];
            let plain = self.between.as_ref().filter(|_| h.round.is_some()).map_or(0, |b| b.plain);
            let also = match (&h.op, &self.moe) {
                (Op::Experts(b), Some(m)) => (m.b.plain, if b.apart.is_some() { 0 } else { m.post.m.dev + m.post.x as u64 }),
                _ if plain != 0 => (0, plain),
                _ => (0, self.wing_input(i, t)),
            };
            self.step(owed, h.norm, h.round.map_or(0, |r| r.shift), t, also)?;
            if let Some(r) = &h.round {
                self.adapt(r, plain, t)?;
            }
            if let Some(w) = self.wing.as_ref().filter(|w| w.far(i)) {
                // the input is there, and attention is done with its scratch memory
                w.ready.record()?;
            }
            if first && round.is_none() {
                self.keep(i > 0, t)?;
            }
            self.mark("norms")?;
            let h = &self.halves[i];
            let (post, after) = (h.post, h.after);
            let mut more = (0, 0);
            let what = match &h.op {
                Op::Attention(b) => self.attention(l, b, self.pos + self.skipped, t).map(|_| "attention"),
                Op::Feed(b) => {
                    self.feed_forward(b, t)?;
                    more = (0, self.wing(i, t)?);
                    Ok("feed forward")
                }
                Op::Experts(_) => {
                    more = self.experts(l, i, t)?;
                    Ok("experts")
                }
                Op::Own(b) => self.own_values(l, b, t).map(|_| "values per layer"),
                Op::States(b) => self.states(b, t).map(|_| "states"),
                Op::Delta(b) => self.delta(b, t).map(|_| "states"),
            }?;
            owed = Some(Owed { y: self.w.y, more, post, after });
            self.mark(what)?;
            if t > MOST && i % Pace::EVERY == Pace::EVERY - 1 {
                self.pace.tick()?;
            }
        }
        if t > 0 {
            self.step(owed, self.out_norm, 0, t, (0, 0))?;
            self.keep(true, t)?;
            self.mark("norms")?;
        }
        self.pos += tokens.len();
        if let Some(m) = &mut self.moe {
            m.aged += tokens.len();
        }
        Ok(())
    }

    /// Copies the state for `trace`.
    fn keep(&mut self, yes: bool, t: usize) -> Result<()> {
        if let (true, Some(v)) = (yes, &mut self.trace) {
            let x = self.gpu.read_vec(self.w.x, t * self.np)?;
            v.push(x.chunks_exact(self.np).flat_map(|r| &r[..self.spec.n]).copied().collect());
        }
        Ok(())
    }

    /// Logits of tokens `from..from + t` of the last batch, at most `MOST`.
    fn head(&mut self, from: usize, t: usize) -> Result<()> {
        let (a, at, s) = (self.w.act, ((from - self.skipped) * self.np) as u64, &self.spec);
        self.mm(&self.output, Act { q: a.q + at, s: a.s + at / 8, m: a.m + at / 8, f: 0 }, self.w.logits, self.output.rows, t)?;
        if s.cap > 0.0 {
            launch!(self.gpu, &self.k.cap, [self.output.rows.div_ceil(256) as u32, t as u32, 1], self.w.logits, self.output.rows as i32, s.logit_scale, s.cap)?;
        }
        self.mark("output head")
    }

    fn check(&self, tokens: &[u32]) -> Result<()> {
        if tokens.is_empty() {
            return Err("no tokens to run".into());
        }
        if self.pos + tokens.len() > self.ctx {
            return Err(format!("{} tokens do not fit: the context holds {}, {} are used", tokens.len(), self.ctx, self.pos));
        }
        match tokens.iter().find(|&&t| t as usize >= self.spec.vocab) {
            Some(t) => Err(format!("token {t} is outside the vocabulary of {}", self.spec.vocab)),
            None => Ok(()),
        }
    }

    /// Row `i` of the logits starts its way to the host.
    fn send(&self, i: usize) -> Result<()> {
        let v = self.spec.vocab * 4;
        self.gpu.read_async(&self.mail.m, self.mail.logits + i % 2 * v, self.w.logits + (i * self.output.rows * 4) as u64, v)?;
        self.mail.rows[i % 2].record()
    }

    fn row(&self, i: usize) -> Result<&[f32]> {
        self.mail.rows[i % 2].wait()?;
        Ok(unsafe { self.mail.m.slice(self.mail.logits + i % 2 * self.spec.vocab * 4, self.spec.vocab) })
    }

    /// The part of the ring caches that the next token needs when `pos` tokens were read: (cache, address, bytes).
    fn ring(&self, pos: usize) -> Vec<(usize, Ptr, usize)> {
        let mut v = vec![];
        for (i, c) in self.caches.iter().enumerate().filter(|c| c.1.ring * BLOCK < self.ctx && pos > 0) {
            for b in (pos + 1).saturating_sub(c.window) / BLOCK..=(pos - 1) / BLOCK {
                v.push((i, c.p + (b % c.ring * c.block) as u64, c.block));
            }
        }
        v
    }
}

impl Model for Net {
    fn about(&self) -> About {
        about(&self.spec)
    }
    fn gguf(&self) -> &Gguf {
        &self.gguf
    }
    fn foot(&self) -> Footprint {
        self.foot
    }
    fn gpu(&self) -> &Gpu {
        &self.gpu
    }
    fn stats(&mut self) -> &mut Stats {
        &mut self.stats
    }
    fn profile(&mut self) -> &mut Option<Profile> {
        &mut self.profile
    }
    fn way(&self) -> &'static str {
        "normal"
    }
    fn ends(&mut self, ends: Vec<u32>) {
        self.ends = ends;
    }
    fn most(&mut self, most: usize) {
        self.most = most;
    }
    fn steady(&mut self, moving: bool) {
        self.repeat = false;
        if let Some(m) = &mut self.moe {
            m.adapt = moving;
        }
    }
    fn len(&self) -> usize {
        self.pos
    }
    fn room(&self) -> usize {
        self.ctx
    }
    fn ctx(&self) -> usize {
        self.ctx
    }

    fn reset(&mut self) -> Result<()> {
        (self.pos, self.streak) = (0, false);
        self.shorter();
        self.caches.iter_mut().for_each(|c| c.floor = 0);
        self.gpu.zero(self.states.0, self.states.1)
    }

    fn forward_before(&mut self, tokens: &[u32], _: &[u32]) -> Result<&[f32]> {
        self.check(tokens)?;
        self.mark("")?;
        self.streak = false;
        for (i, c) in tokens.chunks(BATCH).enumerate() {
            self.batch(c, ((i + 1) * BATCH >= tokens.len()) as usize)?;
        }
        self.head((tokens.len() - 1) % BATCH, 1)?;
        self.send(0)?;
        self.mark("logits to host")?;
        self.finish()?;
        self.row(0)
    }

    fn forward_all(&mut self, tokens: &[u32]) -> Result<Vec<f32>> {
        self.check(tokens)?;
        let (v, rows) = (self.spec.vocab, self.output.rows);
        let mut all = Vec::with_capacity(tokens.len() * v);
        for c in tokens.chunks(BATCH) {
            self.batch(c, c.len())?;
            self.pace.finish()?;
            for i in (0..c.len()).step_by(MOST) {
                let t = MOST.min(c.len() - i);
                self.head(i, t)?;
                self.gpu.read_vec(self.w.logits, t * rows)?.chunks_exact(rows).for_each(|r| all.extend_from_slice(&r[..v]));
            }
        }
        Ok(all)
    }

    fn logits(&self) -> &[f32] {
        unsafe { self.mail.m.slice(self.mail.logits, self.spec.vocab) }
    }

    fn generate(&mut self, t: u32, pick: &mut dyn FnMut(&[f32]) -> u32, out: &mut Vec<u32>) -> Result<()> {
        let mut all = vec![t];
        // states cannot be taken back
        let room = if self.repeat && self.pos > 0 && self.states.1 == 0 { self.ctx.saturating_sub(self.pos + 1).min(MOST - 1) } else { 0 };
        if room > 0 {
            // more tokens take the way of long batches through the experts
            let room = if self.moe.is_some() { room.min(kernels::FEW - 1) } else { room };
            all.extend(self.text.follow(self.pos, t, if self.streak { room } else { room.min(kernels::FEW - 1) }));
        }
        self.stats.steps += 1;
        let n = all.len();
        if n == 1 {
            out.push(pick(self.forward_before(&[t], &[])?));
            return Ok(());
        }
        self.check(&all)?;
        self.mark("")?;
        self.batch(&all, n)?;
        self.head(0, n)?;
        // a row travels while the one before it is looked at
        self.send(0)?;
        self.send(1)?;
        self.mark("logits to host")?;
        let mut right = 0;
        loop {
            let a = pick(self.row(right)?);
            out.push(a);
            if all.get(right + 1) != Some(&a) || out.len() >= self.most || self.ends.contains(&a) {
                break;
            }
            if right + 2 < n {
                self.send(right + 2)?;
            }
            right += 1;
        }
        self.finish()?;
        self.pos -= n - right - 1;
        self.streak = right + 1 == n;
        self.stats.drafts += n as u64 - 1;
        self.stats.accepted += right as u64;
        self.stats.copied += n as u64 - 1;
        self.stats.copied_right += right as u64;
        Ok(())
    }

    fn checkpoint(&mut self) -> Result<Mark> {
        self.gpu.sync()?;
        let mut ring = self.ring(self.pos);
        ring.push((0, self.states.0, self.states.1));
        let mut data = vec![0u8; ring.iter().map(|r| r.2).sum()];
        let mut rest = &mut data[..];
        for (_, p, n) in ring {
            let (now, later) = rest.split_at_mut(n);
            self.gpu.read(now, p)?;
            rest = later;
        }
        Ok(Mark::at(self.pos, data))
    }

    fn rewind(&mut self, m: &Mark) -> Result<()> {
        self.gpu.sync()?;
        let mut rest = m.data();
        for (i, p, n) in self.ring(m.pos()) {
            let (now, later) = rest.split_at(n);
            rest = later;
            // usually the blocks are still there
            let c = &self.caches[i];
            if c.floor > (m.pos() + 1).saturating_sub(c.window) / BLOCK {
                self.gpu.write(p, now)?;
            }
        }
        if m.pos() == 0 {
            return self.reset();
        }
        self.gpu.write(self.states.0, rest)?;
        let ctx = self.ctx;
        for c in self.caches.iter_mut().filter(|c| c.ring * BLOCK < ctx) {
            let first = (m.pos() + 1).saturating_sub(c.window) / BLOCK;
            if c.floor > first {
                c.floor = first;
            }
        }
        (self.pos, self.streak) = (m.pos(), false);
        self.shorter();
        Ok(())
    }

    fn goes_back(&self, pos: Option<usize>) -> bool {
        if self.states.1 > 0 {
            return pos == Some(self.pos);
        }
        let mut rings = self.caches.iter().filter(|c| c.ring * BLOCK < self.ctx);
        match pos {
            None => rings.next().is_none(),
            Some(p) => p <= self.pos && rings.all(|c| (p + 1).saturating_sub(c.window) / BLOCK >= c.floor),
        }
    }

    fn go_back(&mut self, pos: usize) -> Result<()> {
        assert!(self.goes_back(Some(pos)));
        self.gpu.sync()?;
        (self.pos, self.streak) = (pos, false);
        self.shorter();
        Ok(())
    }

    fn mark_bytes(&self) -> usize {
        self.ring(self.pos).iter().map(|r| r.2).sum::<usize>() + self.states.1
    }

    fn rows(&self, pos: usize) -> Vec<(Ptr, usize)> {
        self.caches.iter().filter(|c| c.ring * BLOCK >= self.ctx).map(|c| (c.p, pos.div_ceil(BLOCK) * c.block)).collect()
    }

    fn replaced(&mut self, seen: &[u32]) {
        self.text.set(seen);
        // nothing of the old conversation may be taken for the new one
        self.caches.iter_mut().for_each(|c| c.floor = usize::MAX);
        self.overwritten(seen.len());
    }

    fn save_usage(&self) -> Result<()> {
        self.moe.as_ref().map_or(Ok(()), |m| memory::save_profile(&m.path, &m.uses))
    }

    fn traded(&self) -> u64 {
        self.moe.as_ref().and_then(|m| m.exchange.as_ref()).map_or(0, |x| x.traded)
    }

    fn latency(&self) -> Result<f64> {
        let mut best = f64::MAX;
        for _ in 0..5 {
            let t = std::time::Instant::now();
            self.gpu.read(&mut [0f32], self.w.x)?;
            best = best.min(t.elapsed().as_secs_f64() * 1e6);
        }
        Ok(best)
    }
}

fn about(s: &Spec) -> About {
    About { moe: s.experts.is_some(), q4: false, mtp: false, layers: s.layers.len(), vocab: s.vocab, train_ctx: s.train_ctx }
}
