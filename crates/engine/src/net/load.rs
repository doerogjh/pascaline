//! From the file to VRAM and RAM.
use super::*;
use super::moe::{Bench, Post, plan_bytes, porch};
use super::wing::{Chunk, Wing};
use crate::exchange::{Exchange, classes, spares};
use crate::load::{Bump, CONTEXT, PINNED_MOST, slots, usage_path};
use crate::{Kind as Form, Options, Plan, VISITORS};
use gguf::Tensor;
use memory::{MIB, Place, Placement, RAM_RESERVE, VRAM_RESERVE};
use std::path::Path;

/// VRAM for results that wait for the next product of a feed forward: as many tokens as fit are done at once.
const HIDDEN: usize = 48 * MIB;
/// VRAM for the parts of attention.
const PART: usize = 24 * MIB;
/// The same if experts visit it from RAM.
const PART_VISITS: usize = 48 * MIB;

enum To {
    /// Rows of `d` channels per head change places if `d` is not 0: see `Spec::pairs`.
    Mat(Ptr, usize),
    Floats(Ptr, usize),
    /// F32 with rows and columns exchanged.
    Turned(Ptr),
    /// FP16, blocks of 256 rows with the columns outside.
    Halves(Ptr),
    /// Any format, written as FP16 in the order of the file.
    Plain(Ptr),
    /// A table in RAM, by its index.
    Table(usize),
    /// F32 rows, longer by zeros, whose columns are multiplied by these factors.
    Router(Ptr, Vec<f32>),
    /// A matrix of a feed forward that is cut: the place of its last hidden values in VRAM, the index of the cut layer, and which matrix.
    Cut(Ptr, usize, usize),
    /// Matrices of all experts of a layer: which of the layers with experts, the matrix, and how many follow each other for one expert.
    Experts(usize, usize, usize),
}

/// Where the channel that ends up at `i` of a head is in the file.
fn origin(d: usize, i: usize) -> usize {
    if i < d / 2 { 2 * i } else { 2 * (i - d / 2) + 1 }
}

/// What is in VRAM in this format after loading.
fn kept(ty: Ty) -> Ty {
    if ty == Ty::Iq1S { Ty::Iq1M } else { ty }
}

/// Collects where every tensor goes. Addresses are offsets until the memory exists.
struct Layout<'a> {
    g: &'a Gguf,
    at: Bump,
    to: Vec<(&'a Tensor, To)>,
    /// Values that are not in the file as such.
    made: Vec<(Ptr, Vec<f32>)>,
}

impl<'a> Layout<'a> {
    fn mat(&mut self, name: &str, cols: usize, rows: usize, d: usize) -> Result<Mat> {
        let t = self.g.tensor(name)?;
        // `cols` may have been rounded up
        if (t.cols().next_multiple_of(256), t.rows()) != (cols.next_multiple_of(256), rows) {
            return Err(format!("{name} is {}x{}, expected {cols}x{rows}", t.cols(), t.rows()));
        }
        let ty = kept(t.ty);
        if !cuda_has(ty) {
            return Err(format!("{name}: no kernel for {:?} matrices", t.ty));
        }
        let m = Mat { p: 0, ty, rows: rows.next_multiple_of(kernels::TILE), cols: cols.next_multiple_of(256) };
        // not aligned any further, so that neighbours of one format can be joined
        let p = self.at.0 as u64;
        self.at.0 += m.bytes() as usize;
        self.to.push((t, To::Mat(p, d)));
        Ok(Mat { p, ..m })
    }

    /// F32 values, or 0 if the file has none under this name.
    fn floats(&mut self, name: &str, n: usize, d: usize) -> Result<Ptr> {
        let Some(t) = self.g.tensors.get(name) else { return Ok(0) };
        if t.ty != Ty::F32 || t.bytes != n * 4 {
            return Err(format!("{name}: {:?} with {} values, expected {n} F32", t.ty, t.bytes / 4));
        }
        self.at.0 = self.at.0.next_multiple_of(256);
        // the first bytes stay empty, so that no tensor has the address 0
        let p = self.at.take(n * 4);
        self.to.push((t, To::Floats(p, d)));
        Ok(p)
    }

    fn make(&mut self, v: Vec<f32>) -> Ptr {
        self.at.0 = self.at.0.next_multiple_of(256);
        let p = self.at.take(v.len() * 4);
        self.made.push((p, v));
        p
    }

    fn need(&mut self, name: &str, n: usize) -> Result<Ptr> {
        self.floats(name, n, 0).and_then(|p| if p == 0 { Err(format!("tensor {name} is missing")) } else { Ok(p) })
    }

    /// Matrices with the same input, those of one format next to each other: (name, rows, channels per head to sort).
    fn parts(&mut self, list: &[(String, usize, usize)], cols: usize) -> Result<Parts> {
        let mut order: Vec<usize> = (0..list.len()).collect();
        let ty = |i: usize| self.g.tensor(&list[i].0).map_or(0, |t| kept(t.ty) as usize);
        order.sort_by_key(|&i| (ty(i), i));
        self.parts_in(list, cols, order)
    }

    fn parts_in(&mut self, list: &[(String, usize, usize)], cols: usize, order: Vec<usize>) -> Result<Parts> {
        self.at.0 = self.at.0.next_multiple_of(256);
        let (mut mats, mut starts) = (Vec::<(Mat, usize)>::new(), 0);
        let mut at = vec![0; list.len()];
        for i in order {
            let (name, rows, d) = &list[i];
            if rows % kernels::TILE != 0 {
                return Err(format!("{name}: {rows} rows are not whole tiles"));
            }
            let m = self.mat(name, cols, *rows, *d)?;
            at[i] = starts;
            match mats.last_mut() {
                Some((l, _)) if l.ty == m.ty && l.p + l.bytes() == m.p => l.rows += m.rows,
                _ => mats.push((m, starts)),
            }
            starts += rows;
        }
        Ok(Parts { mats, at, rows: starts })
    }
}

fn cuda_has(ty: Ty) -> bool {
    ty != Ty::Iq3W && (gguf::quant::QUANTS.contains(&ty) || gguf::quant::MORE.contains(&ty))
}

/// One matrix, or whole tiles of it, as the kernels read it. `row`: bytes of a row in the file.
fn pack(t: &Tensor, m: &Mat, d: usize, from: &[u8]) -> Vec<u8> {
    pack_cols(t.ty, t.cols(), m, d, from)
}

fn pack_cols(ty: Ty, cols: usize, m: &Mat, d: usize, from: &[u8]) -> Vec<u8> {
    let (row, wide) = (ty.row_bytes(cols), m.ty.row_bytes(m.cols));
    let rows = from.len() / row;
    let mut b = vec![0u8; rows.next_multiple_of(kernels::TILE) * wide];
    for (i, out) in b.chunks_exact_mut(wide).enumerate().take(rows) {
        let i = i.checked_div(d).map_or(i, |k| k * d + origin(d, i % d));
        let src = &from[i * row..][..row];
        if ty == Ty::Iq1S { gguf::quant::iq1s_to_iq1m(src, &mut out[..m.ty.row_bytes(cols)]) } else { out[..row].copy_from_slice(src) }
    }
    let mut packed = vec![0u8; b.len()];
    kernels::pack(m.ty, m.cols, &b, &mut packed);
    packed
}

/// One matrix of an expert: like `pack`, with rows of zeros up to `rows`.
fn pack_expert(t: &Tensor, rows: usize, from: &[u8]) -> Vec<u8> {
    let m = Mat { p: 0, ty: kept(t.ty), rows, cols: t.cols().next_multiple_of(256) };
    let (row, wide) = (t.ty.row_bytes(t.cols()), m.ty.row_bytes(m.cols));
    let mut b = vec![0u8; rows * wide];
    for (src, out) in from.chunks_exact(row).zip(b.chunks_exact_mut(wide)) {
        if t.ty == Ty::Iq1S { gguf::quant::iq1s_to_iq1m(src, &mut out[..m.ty.row_bytes(t.cols())]) } else { out[..row].copy_from_slice(src) }
    }
    let mut packed = vec![0u8; b.len()];
    kernels::pack(m.ty, m.cols, &b, &mut packed);
    packed
}

/// Any tensor as FP32.
fn values(g: &Gguf, name: &str, n: usize) -> Result<Vec<f32>> {
    let t = g.tensor(name)?;
    let mut v = vec![0f32; t.bytes / t.ty.row_bytes(t.cols()) * t.cols()];
    if v.len() != n {
        return Err(format!("{name} has {} values, expected {n}", v.len()));
    }
    gguf::quant::dequantize(t.ty, &g.read_all(t)?, &mut v);
    Ok(v)
}

/// Dory 2: the vector that tells every layer which round it is, and what is made of it. It depends on nothing else, so all of this
/// is done once, while loading.
struct Rounds<'a> {
    g: &'a Gguf,
    /// The vector for every round.
    of: Vec<Vec<f32>>,
}

impl Rounds<'_> {
    fn new(g: &Gguf, count: usize) -> Result<Rounds<'_>> {
        let u = |s: &str| g.u(&format!("dory2.loop_conditioning.{s}")).ok_or(format!("dory2.loop_conditioning.{s} is missing"));
        let (n, most) = (u("hidden_size")? as usize, u("max_loops")? as f32);
        if n == 0 || n > 4096 || !n.is_multiple_of(2) || most < 1.0 || !matches!(g.get("dory2.loop_input_mixing"), Some(gguf::Value::Bool(true))) {
            return Err("this form of repeated layers is not supported".into());
        }
        let wave = |v: f32| {
            let arg = move |i: usize| 100.0 * v * (-(100f32.ln()) / (n / 2) as f32 * i as f32).exp();
            (0..n / 2).map(move |i| arg(i).cos()).chain((0..n / 2).map(move |i| arg(i).sin()))
        };
        let mut r = Rounds { g, of: vec![] };
        for k in 0..count {
            let x: Vec<f32> = wave((k + 1) as f32 / count as f32).chain(wave((count as f32).min(most) / most)).collect();
            let up: Vec<f32> = r.linear("loop_cond_up", &x, n)?.iter().map(|v| v / (1.0 + (-v).exp())).collect();
            let c = r.linear("loop_cond_down", &up, n)?;
            r.of.push(c);
        }
        Ok(r)
    }
    fn linear(&self, name: &str, x: &[f32], rows: usize) -> Result<Vec<f32>> {
        let (w, b) = (values(self.g, &format!("{name}.weight"), rows * x.len())?, values(self.g, &format!("{name}.bias"), rows)?);
        Ok(w.chunks_exact(x.len()).zip(b).map(|(w, b)| w.iter().zip(x).map(|(w, x)| *w as f64 * *x as f64).sum::<f64>() as f32 + b).collect())
    }
    /// The same for every round.
    fn all(&self, name: &str, rows: usize, add: f32) -> Result<Vec<Vec<f32>>> {
        self.of.iter().map(|c| Ok(self.linear(name, c, rows)?.into_iter().map(|v| v + add).collect())).collect()
    }
}

/// One cache for every window, and for every layer which one it uses and where its part of a block starts.
fn caches_for(spec: &Spec, ctx: usize, exact: u8) -> (Vec<Cache>, Vec<(usize, usize)>) {
    let mut caches: Vec<Cache> = vec![];
    let mut places = vec![(0, 0); spec.layers.len()];
    for (l, s) in spec.layers.iter().enumerate().filter(|s| s.1.kind.attends()) {
        if s.source != l {
            places[l] = places[s.source];
            continue;
        }
        let i = caches.iter().position(|c| c.window == s.window).unwrap_or_else(|| {
            // the window behind every token of a batch, and some room to go back
            let ring = (s.window.saturating_add(2 * BATCH) / BLOCK + 1).min(ctx / BLOCK);
            caches.push(Cache { window: s.window, ring, ..Default::default() });
            caches.len() - 1
        });
        places[l] = (i, caches[i].block);
        if spec.latent {
            caches[i].block += BLOCK * (576 + 9 * 4);
            continue;
        }
        caches[i].block += s.kv * BLOCK * (s.d * (2 + exact as usize) + if exact < 2 { s.d / 64 * 8 } else { 0 });
    }
    (caches, places)
}

/// Which feed forwards are cut to save `bytes` of VRAM: the hidden values of a chunk, and for every layer its formats and how many chunks
/// it gives away. All layers give the same, as far as the CPU knows their formats.
#[allow(clippy::type_complexity)]
fn cut(g: &Gguf, spec: &Spec, bytes: usize) -> Result<(usize, Vec<(Option<Form>, usize)>)> {
    let np = spec.n.next_multiple_of(256);
    let ty = |l: usize, t: &str| g.tensors.get(&format!("blk.{l}.{t}.weight")).map(|t| (kept(t.ty), t.cols()));
    let mut v = vec![(None, 0); spec.layers.len()];
    let mut unit = 0;
    let bytes = if spec.loops.is_some() { 0 } else { bytes };
    for (l, v) in v.iter_mut().enumerate().filter(|(l, _)| spec.layers[*l].kind.feeds() && bytes > 0) {
        let (Some((up, _)), Some((down, ff))) = (ty(l, "ffn_up"), ty(l, "ffn_down")) else { continue };
        let gate = ty(l, "ffn_gate");
        if gate.is_none_or(|g| g.0 == up) && cpu::supported(up) && cpu::supported(down) && cuda_has(up) && cuda_has(down) {
            unit = unit.max((ff / 16).next_multiple_of(256));
            *v = (Some(Form { ty: up, down, gate: gate.is_some(), tight: true }), 0);
        }
    }
    let (mut left, mut round) = (bytes, 0);
    while left > 0 {
        let before = left;
        // at least a chunk of every layer stays
        for (l, v) in v.iter_mut().enumerate() {
            let ff = ty(l, "ffn_down").map_or(0, |t| t.1);
            if let (Some(f), true) = (v.0, left > 0 && ff >= (round + 2) * unit) {
                v.1 += 1;
                left = left.saturating_sub(f.bytes(np * unit));
            }
        }
        round += 1;
        if left == before {
            return Ok((unit, vec![(None, 0); v.len()]));
        }
    }
    Ok((unit, v))
}

enum Loaded {
    Net(Box<Net>),
    Plan(Box<Plan>),
}

impl Net {
    pub fn load(path: &Path, opt: &Options) -> Result<Net> {
        match Net::prepare(path, opt, None, 0)? {
            Loaded::Net(n) => Ok(*n),
            Loaded::Plan(_) => unreachable!("a plan was not asked for"),
        }
    }

    pub fn plan(path: &Path, opt: &Options, vram: usize, ram: usize) -> Result<Plan> {
        match Net::prepare(path, opt, Some((vram, ram)), 0)? {
            Loaded::Plan(p) => Ok(*p),
            Loaded::Net(_) => unreachable!("only a plan was asked for"),
        }
    }

    /// `far`: bytes of the feed forwards that have no place of their own in VRAM.
    fn prepare(path: &Path, opt: &Options, only: Option<(usize, usize)>, far: usize) -> Result<Loaded> {
        let g = Gguf::open(path)?;
        let spec = Spec::new(&g)?;
        let (n, np) = (spec.n, spec.n.next_multiple_of(256));
        if np > 8192 {
            return Err(format!("{n} channels are not supported"));
        }
        let ctx = opt.ctx.min(spec.train_ctx).next_multiple_of(BLOCK);
        let mut a = Layout { g: &g, at: Bump(256), to: vec![], made: vec![] };
        let rounds = spec.loops.map(|r| Rounds::new(&g, r.count)).transpose()?;
        let mut found: Vec<Option<usize>> = vec![None; spec.layers.len()];

        let mut halves: Vec<Half> = vec![];
        let mut state_bytes = 0;
        let mut forms: Vec<Form> = vec![];
        // for tests: MiB to cut away although they fit, and how many copies VRAM may have
        let test: Vec<usize> = std::env::var("PASCALINE_FAR").iter().flat_map(|v| v.split(',')).filter_map(|v| v.parse().ok()).collect();
        let far = far.max(test.first().map_or(0, |m| m * MIB));
        let (unit, cuts) = cut(&g, &spec, far)?;
        let mut cut_forms: Vec<(Form, usize)> = vec![];
        for (l, s) in spec.layers.iter().enumerate() {
            // the layer in the file
            let (this, l) = (l, s.from);
            if let Some(i) = found[l] {
                let state = halves[i].layer;
                debug_assert_eq!(spec.layers[state].from, l);
                let mut h = halves[i].clone();
                h.layer = this;
                if let (Op::Delta(b), Some(z)) = (&mut h.op, spec.states) {
                    b.state = state_bytes as u64;
                    state_bytes += (3 * z.channels() + z.numbers()) * 4;
                }
                halves.push(h);
                continue;
            }
            found[l] = Some(halves.len());
            let name = |t: &str| format!("blk.{l}.{t}.weight");
            let d = if spec.pairs { s.d } else { 0 };
            let first = halves.len();
            let has = |t: &str| g.tensors.contains_key(&name(t));
            for t in ["attn_q", "attn_k", "attn_v", "attn_output", "ffn_gate", "ffn_up", "ffn_down"] {
                let known = spec.arch == "qwen2" && ["attn_q", "attn_k", "attn_v"].contains(&t);
                if !known && g.tensors.contains_key(&format!("blk.{l}.{t}.bias")) {
                    return Err(format!("blk.{l}.{t}.bias is not supported for {}", spec.arch));
                }
            }
            if s.kind.attends() && spec.latent {
                let (q, v) = (s.heads * s.d, s.heads * 128);
                let list = [(name("attn_q"), q, 0), (name("attn_kv_a_mqa"), 576, 0)];
                let norm = a.need(&name("attn_norm"), n)?;
                let inp = a.parts(&list, n)?;
                let t = g.tensor(&name("attn_kv_b"))?;
                if (t.cols(), t.rows()) != (512, s.heads * 256) {
                    return Err(format!("{} is {}x{}, expected 512x{}", t.name, t.cols(), t.rows(), s.heads * 256));
                }
                a.at.0 = a.at.0.next_multiple_of(256);
                let latent = a.at.take(t.cols() * t.rows() * 2);
                a.to.push((t, To::Plain(latent)));
                let kn = a.need(&name("attn_kv_a_norm"), 512)?;
                let op = Attention { q: inp.at[0], k: inp.at[1], v: 0, gate: None, bias: [0; 3], qn: 0, kn, turns: 0, latent, out: a.mat(&name("attn_output"), v, n, 0)?, cache: 0, at: 0, writes: true, inp };
                halves.push(Half { layer: this, norm, post: 0, after: 1.0, round: None, op: Op::Attention(op) });
            } else if s.kind.attends() {
                let (q, kv) = (s.heads * s.d, s.kv * s.d);
                let writes = s.source == this;
                let mut list = vec![(name("attn_q"), q, d)];
                if writes {
                    list.push((name("attn_k"), kv, d));
                    // values that are missing are the keys
                    if has("attn_v") {
                        list.push((name("attn_v"), kv, 0));
                    }
                }
                if has("attn_gate") {
                    list.push((name("attn_gate"), q, 0));
                }
                let norm = a.need(&name("attn_norm"), n)?;
                let inp = a.parts(&list, n)?;
                let at = |t: &str| list.iter().position(|p| p.0 == name(t)).map(|i| inp.at[i]);
                let bias = |a: &mut Layout, t: &str, n: usize, d: usize| a.floats(&format!("blk.{l}.{t}.bias"), n, d);
                let k = at("attn_k").unwrap_or(0);
                let op = Attention {
                    q: at("attn_q").unwrap(),
                    k,
                    v: at("attn_v").unwrap_or(k),
                    gate: at("attn_gate"),
                    bias: [bias(&mut a, "attn_q", q, d)?, bias(&mut a, "attn_k", kv, d)?, bias(&mut a, "attn_v", kv, 0)?],
                    qn: a.floats(&name("attn_q_norm"), s.d, d)?,
                    kn: if writes { a.floats(&name("attn_k_norm"), s.d, d)? } else { 0 },
                    turns: 0,
                    latent: 0,
                    out: a.mat(&name("attn_output"), q, n, 0)?,
                    cache: 0,
                    at: 0,
                    writes,
                    inp,
                };
                halves.push(Half { layer: this, norm, post: a.floats(&name("post_attention_norm"), n, 0)?, after: 1.0, round: None, op: Op::Attention(op) });
            }
            if s.kind.feeds() {
                let norm_name = name(if s.kind == Kind::Both { "ffn_norm" } else { "attn_norm" });
                let norm = a.need(&norm_name, n)?;
                let feed = |a: &mut Layout, end: &str| -> Result<Feed> {
                    let of = |t: &str| name(&format!("{t}{end}"));
                    let ff = g.tensor(&of("ffn_down"))?.cols();
                    let mut list = vec![(of("ffn_up"), ff, 0)];
                    if g.tensors.contains_key(&of("ffn_gate")) {
                        list.insert(0, (of("ffn_gate"), ff, 0));
                    }
                    Ok(Feed { hidden: a.parts(&list, n)?, down: a.mat(&of("ffn_down"), ff, n, 0)?, ff })
                };
                let op = match spec.experts.filter(|_| has("ffn_gate_inp")) {
                    None if cuts[l].1 > 0 => {
                        // the hidden values from `first` on stay
                        let (kind, count) = cuts[l];
                        let kind = kind.unwrap();
                        let (at, down) = (cut_forms.len(), g.tensor(&name("ffn_down"))?);
                        let (first, ff) = (count * unit, down.cols());
                        if down.rows() != n {
                            return Err(format!("{} has {} rows, expected {n}", down.name, down.rows()));
                        }
                        cut_forms.push((kind, count));
                        a.at.0 = a.at.0.next_multiple_of(256);
                        let mut mats: Vec<(Mat, usize)> = vec![];
                        for (t, part) in [("ffn_gate", 0), ("ffn_up", 1)].into_iter().skip(!kind.gate as usize) {
                            let m = Mat { p: a.at.0 as u64, ty: kind.ty, rows: (ff - first).next_multiple_of(kernels::TILE), cols: np };
                            a.at.0 += m.bytes() as usize;
                            let t = g.tensor(&name(t))?;
                            if (t.cols(), t.rows()) != (n, ff) {
                                return Err(format!("{} is {}x{}, expected {n}x{ff}", t.name, t.cols(), t.rows()));
                            }
                            a.to.push((t, To::Cut(m.p, at, part)));
                            match mats.last_mut() {
                                Some((l, _)) => l.rows += m.rows,
                                None => mats.push((m, 0)),
                            }
                        }
                        let rows = mats[0].0.rows;
                        let m = Mat { p: a.at.0 as u64, ty: kind.down, rows: np, cols: (ff - first).next_multiple_of(256) };
                        a.at.0 += m.bytes() as usize;
                        a.to.push((down, To::Cut(m.p, at, 2)));
                        Op::Feed(Feed { hidden: Parts { mats, at: if kind.gate { vec![0, rows / 2] } else { vec![0] }, rows }, down: m, ff: ff - first })
                    }
                    None => Op::Feed(feed(&mut a, "")?),
                    Some(c) => {
                        let gemma = has("pre_ffw_norm_2");
                        let floats = |name: &str| -> Result<Vec<f32>> {
                            let t = g.tensor(name)?;
                            if t.ty != Ty::F32 || t.bytes != n * 4 {
                                return Err(format!("{name}: {:?} {:?} is not supported", t.ty, t.dims));
                            }
                            Ok(g.read_all(t)?.as_chunks().0.iter().map(|c| f32::from_le_bytes(*c)).collect())
                        };
                        let factors = if gemma {
                            floats(&format!("blk.{l}.ffn_gate_inp.scale"))?.iter().map(|v| v / (n as f32).sqrt()).collect()
                        } else {
                            floats(&norm_name)?
                        };
                        let t = g.tensor(&name("ffn_gate_inp"))?;
                        if t.ty != Ty::F32 || (t.cols(), t.rows()) != (n, c.count) {
                            return Err(format!("{}: {:?} {:?} is not supported", t.name, t.ty, t.dims));
                        }
                        a.at.0 = a.at.0.next_multiple_of(256);
                        let router = a.at.take(c.count * np * 4);
                        a.to.push((t, To::Router(router, factors)));
                        let at = forms.len();
                        let (mut up, mut gate) = (vec![], true);
                        for (t, part, pieces) in [("ffn_gate_up_exps", 0, 2), ("ffn_gate_exps", 0, 1), ("ffn_up_exps", 1, 1), ("ffn_down_exps", 2, 1)] {
                            let Some(t) = g.tensors.get(&name(t)) else {
                                gate &= t != "ffn_gate_exps" || !up.is_empty();
                                continue;
                            };
                            let (cols, rows) = if part == 2 { (c.ff, n) } else { (n, pieces * c.ff) };
                            if t.cols() != cols || t.bytes != t.ty.row_bytes(cols) * rows * c.count || !cuda_has(kept(t.ty)) {
                                return Err(format!("{}: {:?} {:?} is not supported", t.name, t.ty, t.dims));
                            }
                            a.to.push((t, To::Experts(at, part, pieces)));
                            up.push(kept(t.ty));
                        }
                        let down = up.pop().unwrap();
                        if up.is_empty() || up.iter().any(|&t| t != up[0]) || gate == (spec.curve == gguf::Curve::Relu2) {
                            return Err(format!("layer {l}: experts made of these matrices are not supported"));
                        }
                        let kind = Form { ty: up[0], down, gate, tight: true };
                        forms.push(kind);
                        let beside = if gemma { Some(feed(&mut a, "")?) } else if has("ffn_down_shexp") { Some(feed(&mut a, "_shexp")?) } else { None };
                        let apart = if gemma { Some([a.need(&name("pre_ffw_norm_2"), n)?, a.need(&name("post_ffw_norm_1"), n)?, a.need(&name("post_ffw_norm_2"), n)?]) } else { None };
                        let list = |a: &mut Layout, t: &str| a.floats(&format!("blk.{l}.{t}"), c.count, 0);
                        Op::Experts(Experts { at, router, bias: list(&mut a, "exp_probs_b.bias")?, scale: list(&mut a, "ffn_down_exps.scale")?, kind, beside, apart })
                    }
                };
                halves.push(Half { layer: this, norm, post: a.floats(&name("post_ffw_norm"), n, 0)?, after: 1.0, round: None, op });
            }
            if let (Kind::States, Some(z)) = (s.kind, spec.states) {
                let channels = z.channels();
                let w = g.tensor(&name("ssm_conv1d"))?;
                if w.ty != Ty::F32 || (w.cols(), w.rows()) != (4, channels) {
                    return Err(format!("{}: {:?} {}x{} is not supported", w.name, w.ty, w.cols(), w.rows()));
                }
                a.at.0 = a.at.0.next_multiple_of(256);
                let conv = a.at.take(w.bytes);
                a.to.push((w, To::Turned(conv)));
                let norm = a.need(&name("attn_norm"), n)?;
                let op = Scan {
                    conv,
                    conv_bias: a.floats(&format!("blk.{l}.ssm_conv1d.bias"), channels, 0)?,
                    a: a.need(&format!("blk.{l}.ssm_a"), z.heads)?,
                    d: a.need(&format!("blk.{l}.ssm_d"), z.heads)?,
                    dt_bias: a.need(&format!("blk.{l}.ssm_dt.bias"), z.heads)?,
                    norm: a.need(&name("ssm_norm"), z.inner)?,
                    inp: a.mat(&name("ssm_in"), n, 2 * z.inner + 2 * z.groups * 128 + z.heads, 0)?,
                    out: a.mat(&name("ssm_out"), z.inner, n, 0)?,
                    state: state_bytes as u64,
                };
                state_bytes += (3 * channels + z.numbers()) * 4;
                halves.push(Half { layer: this, norm, post: 0, after: 1.0, round: None, op: Op::States(op) });
            }
            if let (Kind::Delta, Some(z)) = (s.kind, spec.states) {
                let (channels, keys) = (z.channels(), z.groups * 64);
                let w = g.tensor(&name("ssm_conv1d"))?;
                if w.ty != Ty::F32 || (w.cols(), w.rows()) != (4, channels) {
                    return Err(format!("{}: {:?} {}x{} is not supported", w.name, w.ty, w.cols(), w.rows()));
                }
                a.at.0 = a.at.0.next_multiple_of(256);
                let conv = a.at.take(w.bytes);
                a.to.push((w, To::Turned(conv)));
                // the convolution takes the first three as one
                let list = [("attn_v", 3 * z.inner), ("attn_k", 3 * keys), ("attn_q", keys), ("attn_gate", z.inner), ("ssm_alpha", z.heads), ("ssm_beta", 3 * z.heads)].map(|(t, rows)| (name(t), rows, 0));
                let norm = a.need(&name("attn_norm"), n)?;
                let op = Delta {
                    inp: a.parts_in(&list, n, (0..list.len()).collect())?,
                    out: a.mat(&name("ssm_out"), z.inner, n, 0)?,
                    conv,
                    a: a.need(&format!("blk.{l}.ssm_a"), z.heads)?,
                    dt_bias: a.need(&format!("blk.{l}.ssm_dt.bias"), z.heads)?,
                    norm: a.need(&name("ssm_norm"), z.inner)?,
                    state: state_bytes as u64,
                };
                state_bytes += (3 * channels + z.numbers()) * 4;
                halves.push(Half { layer: this, norm, post: 0, after: 1.0, round: None, op: Op::Delta(op) });
            }
            if spec.own {
                let op = Own { gate: a.mat(&name("inp_gate"), n, 256, 0)?, up: a.mat(&name("proj"), 256, n, 0)? };
                halves.push(Half { layer: this, norm: 0, post: a.need(&name("post_norm"), n)?, after: 1.0, round: None, op: Op::Own(op) });
            }
            if halves.len() == first {
                return Err(format!("layer {l} has no part that is known"));
            }
            if let Some(t) = g.tensors.get(&name("layer_output_scale")) {
                halves.last_mut().unwrap().after = f32::from_le_bytes(g.read_all(t)?[..4].try_into().unwrap());
            }
        }
        let mut between = None;
        if let (Some(r), Some(z)) = (&rounds, spec.loops) {
            if n != np {
                return Err(format!("{n} channels are not supported for repeated layers"));
            }
            let rank = g.u("dory2.loop_adapter_rank").unwrap_or(0) as usize;
            if rank == 0 || !rank.is_multiple_of(256) {
                return Err(format!("adapters of {rank} values are not supported"));
            }
            let times = |a: &[f32], b: &[f32]| a.iter().zip(b).map(|(a, b)| a * b).collect::<Vec<f32>>();
            for p in z.first..found.len() {
                // every layer has one half
                let mine: Vec<usize> = (0..halves.len()).filter(|&i| spec.layers[halves[i].layer].from == p).collect();
                if mine.is_empty() {
                    break;
                }
                let name = |t: &str| format!("blk.{p}.loop_{t}");
                let w = values(&g, &format!("blk.{p}.attn_norm.weight"), n)?;
                let (gamma, beta, gate, inner) = (r.all(&name("gamma"), n, 1.0)?, r.all(&name("beta"), n, 0.0)?, r.all(&name("gate"), n, 1.0)?, r.all(&name("adapter_gate"), rank, 0.0)?);
                let (down, up) = (a.mat(&format!("{}.weight", name("adapter_down")), n, rank, 0)?, a.mat(&format!("{}.weight", name("adapter_up")), rank, n, 0)?);
                for (k, &i) in mine.iter().enumerate() {
                    // the layers after the rounds belong to the last one
                    let k = if p < z.first + z.per { k } else { z.count - 1 };
                    halves[i].norm = a.make(times(&w, &gamma[k]));
                    halves[i].post = a.make(gate[k].clone());
                    halves[i].round = Some(Round { shift: a.make(beta[k].clone()), down, gate: a.make(inner[k].clone()), up });
                }
            }
            let t = g.tensor("state_update.weight")?;
            if ![Ty::F16, Ty::Bf16].contains(&t.ty) || (t.cols(), t.rows()) != (n, n) {
                return Err(format!("{}: {:?} {}x{} is not supported", t.name, t.ty, t.cols(), t.rows()));
            }
            a.at.0 = a.at.0.next_multiple_of(256);
            let update = a.at.take(n * n * 2);
            a.to.push((t, To::Halves(update)));
            let w = values(&g, "loop_entry_norm.weight", n)?;
            let alpha: Vec<f32> = values(&g, "state_alpha.weight", n)?.iter().map(|v| (*v as f64).exp().ln_1p() as f32).collect();
            let (gamma, beta, mix, exit) = (r.all("loop_entry_gamma", n, 1.0)?, r.all("loop_entry_beta", n, 0.0)?, r.all("loop_input_mix", n, 0.0)?, r.all("loop_exit_gate", n, 0.0)?);
            let of = (0..z.count).map(|k| {
                let rate = exit[k].iter().zip(&alpha).map(|(e, a)| (e + if k == 0 { 1.0 } else { 0.0 }) * a).collect();
                [a.make(times(&w, &gamma[k])), a.make(beta[k].clone()), a.make(mix[k].clone()), a.make(rate)]
            }).collect();
            between = Some(Between { update, bias: a.need("state_update.bias", n)?, of, h: 0, input: 0, l: 0, p: 0, plain: 0 });
        }
        let mut out_norm = a.need("output_norm.weight", n)?;
        let tied = !g.tensors.contains_key("output.weight");
        let mut output = a.mat(if tied { "token_embd.weight" } else { "output.weight" }, n, spec.vocab, 0)?;
        let turns: Vec<u64> = spec.turns.iter().map(|t| {
            a.at.0 = a.at.0.next_multiple_of(256);
            a.at.take(t.len() * 4)
        }).collect();
        let mut own = match spec.own {
            true => {
                let (t, rows) = (g.tensor("per_layer_model_proj.weight")?, spec.layers.len() * 256);
                if t.ty != Ty::F16 || (t.cols(), t.rows()) != (n, rows) {
                    return Err(format!("{}: {:?} {}x{} is not supported", t.name, t.ty, t.cols(), t.rows()));
                }
                let norm = a.need("per_layer_proj_norm.weight", 256)?;
                a.at.0 = a.at.0.next_multiple_of(256);
                let w = a.at.take(t.bytes);
                a.to.push((t, To::Halves(w)));
                Some((w, norm))
            }
            false => None,
        };
        a.at.0 = a.at.0.next_multiple_of(256);
        let table = a.at.take(forms.len() * spec.experts.map_or(0, |c| c.count) * 8);
        // rows for every token stay in RAM
        let mut tables = vec![g.tensor("token_embd.weight")?];
        if spec.own {
            tables.push(g.tensor("per_layer_token_embd.weight")?);
        }
        let (dense, mut to, made) = (a.at.0, a.to, a.made);

        // work buffers
        let mut wb = Bump(0);
        // the widest rows: heads together, results of the inputs of attention and Mamba, hidden values, results of gate and up
        let (mut one, mut row, mut ff, mut both) = (0, 0, 0, 1);
        for h in &halves {
            let s = &spec.layers[h.layer];
            match &h.op {
                Op::Attention(b) => (one, row) = (one.max(s.heads * if spec.latent { 576 } else { s.d }), row.max(b.inp.rows)),
                Op::Feed(b) => (ff, both) = (ff.max(b.down.cols), both.max(b.hidden.rows)),
                Op::Experts(b) => if let Some(b) = &b.beside {
                    (ff, both) = (ff.max(b.down.cols), both.max(b.hidden.rows))
                }
                Op::Own(_) => row = row.max(256),
                Op::States(b) => (one, row) = (one.max(b.out.cols), row.max(b.inp.rows)),
                Op::Delta(b) => (one, row) = (one.max(b.out.cols), row.max(b.inp.rows)),
            }
        }
        let wide = (HIDDEN / (both * 4) / 8 * 8).clamp(8, BATCH);
        let (channels, inner) = spec.states.map_or((0, 0), |s| (s.channels(), s.inner));
        // results of every expert that a token uses, and experts on a visit
        let lookups = BATCH * spec.experts.map_or(0, |c| c.per);
        let ffe = spec.experts.map_or(0, |c| c.ff.next_multiple_of(256));
        let one_expert = forms.iter().map(|f| f.bytes(np * ffe)).max().unwrap_or(0);
        let visit = if one_expert > 0 { (VISITORS * one_expert).min(PART_VISITS / 2).max(one_expert).next_multiple_of(4096) } else { 0 };
        let part_bytes = PART.max(2 * visit);
        // chunks of cut layers visit too
        let one_chunk = cut_forms.iter().map(|f| f.0.bytes(np * unit)).max().unwrap_or(0);
        let visit = if one_chunk > 0 { (VISITORS * one_chunk).min(PART_VISITS / 2).max(one_chunk).next_multiple_of(4096) } else { visit };
        let part_bytes = part_bytes.max(2 * visit);
        if one_chunk > 0 {
            (one, row) = (one.max(unit), row.max(2 * unit));
        }
        let act = |b: &mut Bump, n: usize| Act { q: b.take(n), s: b.take(n / 8), m: b.take(n / 8), f: 0 };
        let mut w = Work {
            x: wb.take(BATCH * np * 4),
            act: act(&mut wb, BATCH * np),
            mid: act(&mut wb, (BATCH * one).max(wide * ff)),
            a: wb.take((BATCH * row).max(wide * both).max(lookups * np) * 4),
            wide,
            conv: wb.take(BATCH * channels * 4),
            scan: wb.take(BATCH * inner * 4),
            y: wb.take(BATCH * np * 4),
            q: 0,
            qs: wb.take(BATCH * one / 16),
            part: wb.take(part_bytes),
            part_bytes,
            logits: wb.take(MOST * output.rows * 4),
        };
        let mut bench = match spec.experts {
            None => Bench::default(),
            Some(c) => Bench {
                plain: wb.take(BATCH * np * 4),
                act: act(&mut wb, BATCH * np),
                hidden: act(&mut wb, lookups * ffe),
                logits: wb.take(BATCH * c.count * 4),
                ids: wb.take(lookups),
                wt: wb.take(lookups * 4),
                plan: wb.take(plan_bytes(lookups).0),
                y: wb.take(BATCH * np * 4),
            },
        };
        let mut wing_y = if one_chunk > 0 { wb.take(BATCH * np * 4) } else { 0 };
        if let Some(b) = &mut between {
            [&mut b.h, &mut b.input, &mut b.l, &mut b.p, &mut b.plain].into_iter().for_each(|p| *p = wb.take(BATCH * np * 4));
        }
        let own_row = if spec.own { spec.layers.len() * 256 } else { 0 };
        let mut own_work = [wb.take(BATCH * own_row * 4), wb.take(BATCH * own_row * 4)];
        let gpu = match only {
            None => Some((Gpu::open()?, Kernels::load()?)),
            Some(_) => None,
        };
        let (free, avail) = match (&gpu, only) {
            (Some(g), _) => (g.0.mem()?.0, memory::ram_available()),
            (None, Some((v, r))) => (v.saturating_sub(CONTEXT), r),
            _ => unreachable!(),
        };
        let reserve = VRAM_RESERVE + 64 * MIB;

        // Keys as FP16 are closer to the original wherever some channels are much larger than others: the first layer of a Qwen3 has
        // an error of 0.7% instead of 8.4% (see `exact`). Biases of Qwen2 make them a must, else they are taken if there is room.
        // The values of Gemma 4 have no weights that could make up for their size, and its layers make every error larger: with int8 values
        // it is 1.3 times that of llama.cpp. With experts the cache takes 240 MiB from them for that, 2 to 5% of the speed, and the error is
        // 0.6 times as large.
        let must = g.tensors.contains_key("blk.0.attn_k.bias");
        let bytes = |exact: u8| caches_for(&spec, ctx, exact).0.iter().map(|c| c.ring * c.block).sum::<usize>() + BATCH * one * if exact > 0 { 4 } else { 1 };
        let exact = match std::env::var("PASCALINE_KEYS").as_deref() {
            Ok("int8") => 0,
            _ if spec.latent || far > 0 && !must => 0,
            Ok("exact") => 1,
            Ok("all") => 2,
            _ => {
                let fits = |exact: u8| dense + state_bytes + wb.0 + bytes(exact) + reserve + MIB <= free;
                let chosen: usize = spec.experts.map_or(0, |c| forms.iter().map(|f| f.bytes(np * ffe) * c.count).sum());
                let room = if spec.experts.is_some() { avail.saturating_sub(RAM_RESERVE + 512 * MIB) } else { 0 };
                let all = |exact: u8| dense + state_bytes + wb.0 + bytes(exact) + chosen + reserve + MIB <= free + room;
                if spec.value_norm && all(2) { 2 } else { (must || spec.experts.is_some() || fits(1)) as u8 }
            }
        };
        let (mut caches, at) = caches_for(&spec, ctx, exact);
        for h in &mut halves {
            if let Op::Attention(b) = &mut h.op {
                (b.cache, b.at) = at[h.layer];
            }
        }
        w.q = wb.take(BATCH * one * if exact > 0 { 4 } else { 1 });
        let mut cb = Bump(0);
        let mut states = (cb.take(state_bytes), state_bytes);
        // the longest cache comes last: chunks of cut layers use what it does not need yet
        let mut order: Vec<usize> = (0..caches.len()).collect();
        order.sort_by_key(|&i| caches[i].ring);
        for &i in &order {
            caches[i].p = cb.take(caches[i].ring * caches[i].block);
        }
        let need = dense + cb.0 + wb.0;
        if need + reserve > free && far == 0 && spec.experts.is_none() {
            // what is missing goes to RAM, if the layers can be cut that far
            let missing = need + reserve - free + 32 * MIB + PART_VISITS + BATCH * np * 4;
            if cut(&g, &spec, missing)?.1.iter().any(|c| c.1 > 0) {
                drop(gpu);
                return Net::prepare(path, opt, only, missing);
            }
        }
        let mut problem = (need + reserve > free).then(|| {
            format!(
                "the model needs {} MiB of VRAM ({} weights, {} for {ctx} tokens, {} to work), {} MiB are free and {} stay reserved for the desktop; close GPU programs or use a smaller --ctx",
                need / MIB, dense / MIB, cb.0 / MIB, wb.0 / MIB, free / MIB, reserve / MIB
            )
        });
        // what is left goes to experts
        let path_uses = usage_path(path)?;
        let count = spec.experts.map_or(0, |c| c.count);
        let mut uses = vec![vec![0f32; count]; forms.len()];
        let mut place = Placement { at: vec![], vram_bytes: 0, ram_bytes: 0, in_vram: 0, spare: vec![] };
        if spec.experts.is_some() {
            match memory::load_profile(&path_uses, forms.len(), count) {
                Some(p) => uses = p,
                None => (opt.log)("no usage profile yet: experts are spread evenly over the layers"),
            }
            let size: Vec<_> = forms.iter().map(|f| f.sizes(np * ffe)).map(|(a, b)| (a.next_multiple_of(128), b.next_multiple_of(128))).collect();
            let room = free.saturating_sub(need + reserve).min(opt.max_expert_vram.unwrap_or(usize::MAX));
            let all: usize = size.iter().map(|s| s.0 * count).sum();
            // room for trades is only needed if there is something to trade
            let sizes = if all <= room { vec![] } else { classes(&size) };
            let extra = sizes.iter().map(|&s| s.0 * spares(&size, s)).sum::<usize>();
            place = memory::place(&size, &uses, room.saturating_sub(extra));
            for s in sizes {
                place.spare.push((0..spares(&size, s)).map(|i| place.vram_bytes + i * s.0).collect());
                place.vram_bytes += spares(&size, s) * s.0;
            }
            if let Some(f) = forms.iter().find(|f| place.ram_bytes > 0 && !(cpu::supported(f.ty) && cpu::supported(f.down))) {
                problem = Some(format!("experts in {:?} and {:?} have no CPU kernel and do not all fit into VRAM", f.ty, f.down));
            }
        }
        // every chunk in RAM starts at a multiple of 128
        let size: Vec<usize> = cut_forms.iter().map(|f| f.0.bytes(np * unit).next_multiple_of(128)).collect();
        let cut_at: Vec<usize> = cut_forms.iter().zip(&size).scan(0, |at, (f, n)| Some(std::mem::replace(at, *at + f.1 * n))).collect();
        place.ram_bytes += cut_forms.iter().zip(&size).map(|(f, n)| f.1 * n).sum::<usize>();
        let total_chunks: usize = cut_forms.iter().map(|f| f.1).sum();
        let grows = order.last().map(|&i| caches[i]);
        let slots_free = grows.filter(|_| total_chunks > 0).map_or(0, |c| (c.ring * c.block / one_chunk.next_multiple_of(256)).min(total_chunks).min(test.get(1).copied().unwrap_or(usize::MAX)));
        let avail = avail.saturating_sub(place.ram_bytes);
        let rows_of = |t: &Tensor| t.ty.row_bytes(t.cols());
        let line: usize = tables.iter().map(|t| rows_of(t)).sum();
        let ids = tables[0].rows();
        if tables.iter().any(|t| t.rows() != ids) {
            return Err("the tables of the tokens differ in length".into());
        }
        let fits = (avail.saturating_sub(RAM_RESERVE) / line).min(ids);
        let places = if fits == ids { None } else { Some(slots(&g, fits)?) };
        let embed = fits * line;
        if problem.is_none() && fits < ids / 8 {
            problem = Some(format!(
                "the model needs up to {} MiB of RAM next to VRAM ({} for the part of the layers that does not fit there, {} for the token embeddings), {} MiB are available and {} must stay free; close some programs or use a smaller --ctx",
                (place.ram_bytes + ids * line) / MIB, place.ram_bytes / MIB, ids * line / MIB, (avail + place.ram_bytes) / MIB, RAM_RESERVE / MIB
            ));
        }
        let foot = Footprint {
            dense,
            cache: cb.0,
            work: wb.0,
            embed,
            experts_vram: place.vram_bytes,
            experts_ram: place.ram_bytes,
            experts_in_vram: place.in_vram + slots_free,
            experts_total: place.at.iter().map(|l| l.len()).sum::<usize>() + total_chunks,
        };
        let Some((gpu, k)) = gpu else {
            let share = |(u, at): (&Vec<f32>, &Vec<Place>)| {
                let here: f32 = u.iter().zip(at).filter(|(_, p)| matches!(p, Place::Vram(_))).map(|(u, _)| u).sum();
                let sum: f32 = u.iter().sum();
                (sum > 0.0).then(|| (here / sum) as f64)
            };
            let hits: Option<Vec<f64>> = uses.iter().zip(&place.at).map(share).collect();
            let hits = hits.filter(|h| !h.is_empty()).map(|h| h.iter().sum::<f64>() / h.len() as f64);
            let touched = dense + forms.iter().map(|f| spec.experts.unwrap().per * f.bytes(np * ffe)).sum::<usize>();
            return Ok(Loaded::Plan(Box::new(Plan { cfg: about(&spec), ctx, foot, reserve, vram_free: free, ram_free: avail + place.ram_bytes, hits, touched, held: false, problem })));
        };
        if let Some(p) = problem {
            return Err(p);
        }
        let (dm, cm, wm) = (Vram::new(dense)?, Vram::new(cb.0)?, Vram::new(wb.0)?);
        let em = Vram::new(place.vram_bytes.max(256))?;
        let expert_ram = Ram::new(place.ram_bytes)?;
        let rams = tables.iter().map(|t| Ram::new(fits * rows_of(t))).collect::<Result<Vec<_>>>()?;

        // offsets become addresses
        let fix = |p: &mut Ptr| *p += if *p != 0 { dm.p } else { 0 };
        for h in &mut halves {
            fix(&mut h.norm);
            fix(&mut h.post);
            if let Some(r) = &mut h.round {
                [&mut r.shift, &mut r.down.p, &mut r.gate, &mut r.up.p].into_iter().for_each(fix);
            }
            match &mut h.op {
                Op::Attention(b) => {
                    b.bias.iter_mut().chain([&mut b.qn, &mut b.kn, &mut b.latent, &mut b.out.p]).chain(b.inp.mats.iter_mut().map(|m| &mut m.0.p)).for_each(fix);
                    b.turns = spec.layers[h.layer].turns.map_or(0, |i| dm.p + turns[i]);
                }
                Op::Feed(b) => b.hidden.mats.iter_mut().map(|m| &mut m.0.p).chain([&mut b.down.p]).for_each(fix),
                Op::Experts(b) => {
                    [&mut b.router, &mut b.bias, &mut b.scale].into_iter().chain(b.apart.iter_mut().flatten()).for_each(fix);
                    if let Some(b) = &mut b.beside {
                        b.hidden.mats.iter_mut().map(|m| &mut m.0.p).chain([&mut b.down.p]).for_each(fix);
                    }
                }
                Op::Delta(b) => {
                    b.inp.mats.iter_mut().map(|m| &mut m.0.p).chain([&mut b.out.p, &mut b.conv, &mut b.a, &mut b.dt_bias, &mut b.norm]).for_each(fix);
                    b.state += cm.p + states.0;
                }
                Op::Own(b) => [&mut b.gate.p, &mut b.up.p].into_iter().for_each(fix),
                Op::States(b) => {
                    [&mut b.inp.p, &mut b.out.p, &mut b.conv, &mut b.conv_bias, &mut b.a, &mut b.d, &mut b.dt_bias, &mut b.norm].into_iter().for_each(fix);
                    b.state += cm.p + states.0;
                }
            }
        }
        states.0 += cm.p;
        if let Some(b) = &mut between {
            [&mut b.update, &mut b.bias].into_iter().chain(b.of.iter_mut().flatten()).for_each(fix);
            [&mut b.h, &mut b.input, &mut b.l, &mut b.p, &mut b.plain].into_iter().for_each(|p| *p += wm.p);
        }
        for (p, v) in &made {
            gpu.write(dm.p + p, v)?;
        }
        if let Some((w, norm)) = &mut own {
            fix(w);
            fix(norm);
        }
        own_work.iter_mut().for_each(|p| *p += wm.p);
        wing_y += wm.p;
        fix(&mut out_norm);
        fix(&mut output.p);
        caches.iter_mut().for_each(|c| c.p += cm.p);
        [&mut w.x, &mut w.a, &mut w.conv, &mut w.scan, &mut w.y, &mut w.q, &mut w.qs, &mut w.part, &mut w.logits].into_iter().for_each(|p| *p += wm.p);
        [&mut bench.plain, &mut bench.logits, &mut bench.ids, &mut bench.wt, &mut bench.plan, &mut bench.y].into_iter().for_each(|p| *p += wm.p);
        let addresses: Vec<u64> = place.at.iter().flatten().map(|p| if let Place::Vram(o) = p { em.p + *o as u64 } else { 0 }).collect();
        if !addresses.is_empty() {
            gpu.write(dm.p + table, &addresses)?;
        }
        for a in [&mut w.act, &mut w.mid, &mut bench.act, &mut bench.hidden] {
            [&mut a.q, &mut a.s, &mut a.m].into_iter().for_each(|p| *p += wm.p);
        }
        for (p, t) in turns.iter().zip(&spec.turns) {
            gpu.write(dm.p + p, t)?;
        }

        // one pass over the file in disk order
        to.extend(tables.iter().enumerate().map(|(i, t)| (*t, To::Table(i))));
        // of two uses of a tensor the second finds it in the page cache
        to.sort_by_key(|t| (t.0.file, t.0.offset));
        let total: usize = to.iter().map(|t| t.0.bytes).sum();
        let (t0, mut done, mut told) = (std::time::Instant::now(), 0, 0);
        let say = |s: String| (opt.log)(&s);
        say(format!("loading: 0% of {:.1} GiB", total as f64 / 1.074e9));
        let mut buf = vec![0u8; 16 * MIB];
        for (t, to) in &to {
            // a whole number of experts' matrices at a time
            let piece = |pieces: usize| t.bytes / count / pieces;
            let row = t.ty.row_bytes(t.cols());
            let step = match to {
                To::Floats(..) | To::Turned(_) | To::Router(..) => t.bytes,
                To::Experts(_, _, pieces) => piece(*pieces),
                // rows change places only inside of a head
                To::Mat(_, d) => row * kernels::TILE * (d / kernels::TILE).max(1),
                To::Halves(_) => row * 256,
                To::Cut(..) => row * kernels::TILE,
                To::Plain(_) => row,
                To::Table(_) => row,
            };
            let step = (buf.len() / step).max(1) * step;
            if step > buf.len() {
                buf.resize(step, 0);
            }
            for at in (0..t.bytes).step_by(step) {
                let b = &mut buf[..step.min(t.bytes - at)];
                g.read(t, at, b, total > 8 << 30)?;
                match to {
                    To::Floats(p, d) => {
                        let v: Vec<f32> = b.as_chunks().0.iter().map(|c| f32::from_le_bytes(*c)).collect();
                        let v: Vec<f32> = (0..v.len()).map(|i| if *d > 0 { v[i / d * d + origin(*d, i % d)] } else { v[i] }).collect();
                        gpu.write(dm.p + p, &v)?;
                    }
                    To::Turned(p) => {
                        let (cols, rows) = (t.cols(), t.rows());
                        let v: Vec<f32> = (0..cols * rows).map(|i| i / rows + i % rows * cols).map(|j| f32::from_le_bytes(b[j * 4..][..4].try_into().unwrap())).collect();
                        gpu.write(dm.p + p, &v)?;
                    }
                    To::Mat(p, d) => {
                        let m = Mat { p: 0, ty: kept(t.ty), rows: 0, cols: t.cols().next_multiple_of(256) };
                        gpu.write(dm.p + p + (at / row * m.ty.row_bytes(m.cols)) as u64, &pack(t, &m, *d, b))?;
                    }
                    To::Cut(p, l, part) => {
                        let (kind, count) = cut_forms[*l];
                        let (first, blob) = (count * unit, |c: usize| expert_ram.at(cut_at[*l] + c * size[*l]));
                        let put = |c: usize, at: usize, v: &[u8]| unsafe { std::ptr::copy_nonoverlapping(v.as_ptr(), blob(c).add(at), v.len()) };
                        for (r, b) in (at / row..).step_by(kernels::TILE).zip(b.chunks(row * kernels::TILE)) {
                            if *part < 2 {
                                let m = Mat { p: 0, ty: kind.ty, rows: 0, cols: np };
                                let v = pack(t, &m, 0, b);
                                let wide = m.ty.row_bytes(np);
                                if r < first {
                                    put(r / unit, (if *part == 1 && kind.gate { unit } else { 0 } + r % unit) * wide, &v);
                                } else {
                                    gpu.write(dm.p + p + ((r - first) * wide) as u64, &v)?;
                                }
                                continue;
                            }
                            // columns [from, from + n) of these rows
                            let some = |from: usize, n: usize| -> Vec<u8> {
                                let (at, len) = (t.ty.row_bytes(256) * from / 256, t.ty.row_bytes(n));
                                let part: Vec<u8> = b.chunks_exact(row).flat_map(|r| &r[at..at + len]).copied().collect();
                                pack_cols(t.ty, n, &Mat { p: 0, ty: kind.down, rows: 0, cols: n.next_multiple_of(256) }, 0, &part)
                            };
                            for c in 0..count {
                                put(c, kind.start(np * unit) as usize * 4 + r * kind.down.row_bytes(unit), &some(c * unit, unit));
                            }
                            let rest = t.cols() - first;
                            gpu.write(dm.p + p + (r * kind.down.row_bytes(rest.next_multiple_of(256))) as u64, &some(first, rest))?;
                        }
                    }
                    To::Plain(p) => {
                        let mut v = vec![0f32; b.len() / row * t.cols()];
                        gguf::quant::dequantize(t.ty, b, &mut v);
                        let v: Vec<u16> = v.into_iter().map(gguf::quant::f32_to_f16).collect();
                        gpu.write(dm.p + p + (at / row * t.cols() * 2) as u64, &v)?;
                    }
                    To::Halves(p) => {
                        let mut out = vec![0u8; b.len()];
                        if t.ty == Ty::Bf16 {
                            // FP16 has more digits, and no weight is too large for it
                            b.as_chunks_mut().0.iter_mut().for_each(|v| {
                                let f = f32::from_bits((u16::from_le_bytes(*v) as u32) << 16);
                                *v = gguf::quant::f32_to_f16(f).to_le_bytes();
                            });
                        }
                        for (from, to) in b.chunks_exact(row * 256).zip(out.chunks_exact_mut(row * 256)) {
                            for (i, v) in from.as_chunks::<2>().0.iter().enumerate() {
                                let (r, c) = (i / t.cols(), i % t.cols());
                                to[(c * 256 + r) * 2..][..2].copy_from_slice(v);
                            }
                        }
                        gpu.write(dm.p + p + at as u64, &out)?;
                    }
                    To::Router(p, factors) => {
                        let mut v = vec![0f32; count * np];
                        for (i, b) in b.as_chunks().0.iter().enumerate() {
                            v[i / n * np + i % n] = f32::from_le_bytes(*b) * factors[i % n];
                        }
                        gpu.write(dm.p + p, &v)?;
                    }
                    To::Experts(l, part, pieces) => {
                        let one = piece(*pieces);
                        let rows = if *part == 2 { np } else { ffe };
                        let form = forms[*l];
                        for (i, b) in (at / one..).zip(b.chunks_exact(one)) {
                            let packed = pack_expert(t, rows, b);
                            let first = match (part + i % pieces, form.gate) {
                                (0, _) | (1, false) => 0,
                                (1, true) => form.ty.row_bytes(np * ffe),
                                _ => form.start(np * ffe) as usize * 4,
                            };
                            match place.at[*l][i / pieces] {
                                Place::Vram(o) => gpu.write(em.p + (o + first) as u64, &packed)?,
                                Place::Ram(o) => unsafe { std::ptr::copy_nonoverlapping(packed.as_ptr(), expert_ram.at(o + first), packed.len()) },
                            }
                        }
                    }
                    To::Table(i) => {
                        for (id, b) in (at / row..).zip(b.chunks_exact(row)) {
                            let slot = places.as_ref().map_or(id, |s| s[id] as usize);
                            if slot != IN_FILE as usize {
                                unsafe { std::ptr::copy_nonoverlapping(b.as_ptr(), rams[*i].at(slot * row), row) };
                            }
                        }
                    }
                }
                done += b.len();
                if done * 20 / total > told {
                    told = done * 20 / total;
                    let s = t0.elapsed().as_secs_f64();
                    say(format!("loading: {}%  {:.1} of {:.1} GiB  {:.0} MB/s", told * 5, done as f64 / 1.074e9, total as f64 / 1.074e9, done as f64 / 1e6 / s));
                }
            }
        }
        if places.is_some() {
            say(format!("little RAM: {}% of the token embeddings stay in the file, those of rare scripts first", 100 - fits * 100 / ids));
        }
        let mut mb = Bump(0);
        let mut two = |n: usize| [mb.take(n) as usize, mb.take(n) as usize];
        let (embeds, owns, logits) = (two(BATCH * np * 4), two(BATCH * own_row * 4), two(spec.vocab * 4)[0]);
        let event = || Event::new(false);
        let mail = Mail { m: Pinned::new(mb.0)?, embed: embeds, own: owns, logits, turn: 0, sent: [event()?, event()?], rows: [event()?, event()?] };
        let mut expert_ram = Some(expert_ram);
        let moe = match spec.experts {
            None => None,
            Some(c) => {
                let blobs = expert_ram.as_ref().unwrap().at(0);
                let mut pb = Bump(0);
                let mut take = |n: usize| pb.take(n) as usize;
                let (ids, wt, x, y, plan) = (take(lookups), take(lookups * 4), take(BATCH * np * 4), take(BATCH * np * 4), take(plan_bytes(lookups).0));
                let post = Post { m: Pinned::new(pb.0)?, ids, wt, x, y, plan };
                // without experts in RAM nobody visits
                let porch = porch(&gpu, if place.ram_bytes > 0 { visit } else { 4096 })?;
                let left = PINNED_MOST.saturating_sub(mail.m.bytes + post.m.bytes + porch.m.bytes + 4096);
                let exchange = if place.ram_bytes > 0 { Some(Exchange::new(&gpu, em.p, blobs, &forms, (np, ffe), std::mem::take(&mut place.spare), &uses, c.per, left)?) } else { None };
                Some(Moe {
                    ff: ffe,
                    vram: em.p,
                    table: dm.p + table,
                    ram: expert_ram.take().unwrap(),
                    places: std::mem::take(&mut place.at),
                    uses,
                    path: path_uses,
                    exchange,
                    adapt: opt.exchange,
                    aged: 0,
                    pool: cpu::Pool::new(),
                    scratch: Default::default(),
                    porch,
                    routed: event()?,
                    b: bench,
                    post,
                })
            }
        };
        let wing = if total_chunks == 0 {
            None
        } else {
            let c = grows.ok_or("internal: a cut model without a cache")?;
            // one chunk of every layer after the other, so that all layers lose their copies at the same pace
            let mut names: Vec<(usize, usize)> = cut_forms.iter().enumerate().flat_map(|(l, f)| (0..f.1).map(move |c| (l, c))).collect();
            names.sort_by_key(|&(l, c)| (c, l * 7 % cut_forms.len(), l));
            let slot = one_chunk.next_multiple_of(256) as u64;
            let base = caches[*order.last().unwrap()].p + (c.ring * c.block) as u64;
            let chunks: Vec<Chunk> = names.iter().enumerate().map(|(i, &(l, c))| Chunk { ram: cut_at[l] + c * size[l], vram: if i < slots_free { (base - slot * (i as u64 + 1)) & !255 } else { 0 }, here: false }).collect();
            let mut next = 0..cut_forms.len();
            let of = halves.iter().map(|h| match &h.op {
                Op::Feed(_) if cuts[h.layer].1 > 0 => next.next().map(|l| (cut_forms[l].0, (0..names.len()).filter(|&i| names[i].0 == l).collect())),
                _ => None,
            }).collect();
            Some(Wing {
                unit,
                of,
                size: names.iter().map(|n| cut_forms[n.0].0.bytes(np * unit)).collect(),
                chunks,
                ram: expert_ram.take().unwrap(),
                cache: *order.last().unwrap(),
                stale: true,
                pool: cpu::Pool::new(),
                scratch: Default::default(),
                porch: porch(&gpu, visit)?,
                post: Pinned::new(2 * Wing::input(np))?,
                ready: event()?,
                y: wing_y,
            })
        };
        let mut found = vec![];
        for (t, ram) in tables.iter().zip(rams) {
            let file = places.as_ref().map(|s| g.source(t).map(|(f, at)| (f, at, s.clone()))).transpose()?;
            found.push(Table { ram, ty: t.ty, row: rows_of(t), file });
        }
        let own = own.map(|(w, norm)| OwnInput { table: found.pop().unwrap(), w, norm, tok: own_work[0], all: own_work[1] });
        let mut net = Net {
            ctx,
            foot,
            stats: Stats::default(),
            profile: None,
            trace: None,
            ends: vec![],
            most: usize::MAX,
            repeat: opt.guess,
            exact,
            pos: 0,
            text: Default::default(),
            streak: false,
            halves,
            np,
            states,
            out_norm,
            output,
            caches,
            w,
            mail,
            pace: Pace::new()?,
            embed: found.pop().unwrap(),
            own,
            moe,
            wing,
            between,
            skipped: 0,
            _mem: vec![dm, cm, wm, em],
            k,
            gpu,
            gguf: g,
            spec,
        };
        // an event has to happen once before it can be waited for
        net.mail.sent.iter().chain(&net.mail.rows).try_for_each(|e| e.record())?;
        net.reset()?;
        net.make_room(0)?;
        net.finish()?;
        Ok(Loaded::Net(Box::new(net)))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Reads the headers of those test models that are on this PC and lays them out, without a GPU.
    #[test]
    fn plans() {
        let mut seen = 0;
        for f in host::config::files() {
            let Ok(g) = Gguf::open(&f) else { continue };
            if !ARCHS.contains(&g.s("general.architecture").unwrap_or("")) {
                continue;
            }
            match Net::plan(&f, &Options::default(), 10300 * MIB, 9000 * MIB) {
                Ok(p) => println!("{}: {:?} {:?}", f.display(), p.foot, p.problem),
                Err(e) => println!("{}: {e}", f.display()),
            }
            seen += 1;
        }
        println!("{seen} models");
    }

    /// First the channels that are the cosine part of a pair, then their partners.
    #[test]
    fn sorted() {
        assert_eq!((0..8).map(|i| origin(8, i)).collect::<Vec<_>>(), [0, 2, 4, 6, 1, 3, 5, 7]);
    }
}
