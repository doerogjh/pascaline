use crate::exchange::{Exchange, classes, spares};
use crate::*;
use cuda::{Ipc, Stream};
use memory::{MIB, Placement, RAM_RESERVE, VRAM_RESERVE};
use std::collections::HashMap;
use std::path::{Path, PathBuf};

/// Where the counts of the experts of a model are kept between runs.
pub(crate) fn usage_path(path: &Path) -> Result<PathBuf> {
    let name = path.file_stem().unwrap_or_default().to_string_lossy();
    Ok(host::config::data()?.join("usage").join(format!("{name}.bin")))
}

/// Page-locked RAM of one engine: it can neither be moved nor swapped, so it stays small.
pub(crate) const PINNED_MOST: usize = 128 * MIB;
/// VRAM that a CUDA context takes.
pub const CONTEXT: usize = 160 * MIB;

/// Hands out aligned offsets inside an allocation that is made later.
#[derive(Default)]
pub(crate) struct Bump(pub usize);

impl Bump {
    pub fn take(&mut self, bytes: usize) -> u64 {
        let o = self.0;
        self.0 = (o + bytes).next_multiple_of(256);
        o as u64
    }
}

/// The place in RAM of every token's embedding when there is room for `room` of them, or `IN_FILE`. First come tokens with only Latin,
/// Greek, Cyrillic, symbols and emoji, and parts of characters.
pub(crate) fn slots(g: &gguf::Gguf, room: usize) -> Result<Vec<u32>> {
    let near = |c: char| matches!(c as u32, 0..0x530 | 0x1e00..0x2c00 | 0xfe00..0xfe10 | 0xfffd | 0x1f000..);
    let tokens = gguf::tokenizer::Tokenizer::new(g)?.tokens;
    let far = |i: &usize| !String::from_utf8_lossy(&tokens[*i]).chars().all(near);
    let (mut ids, mut slots): (Vec<usize>, _) = ((0..tokens.len()).collect(), vec![IN_FILE; tokens.len()]);
    ids.sort_by_key(far);
    ids.iter().take(room).enumerate().for_each(|(slot, &id)| slots[id] = slot as u32);
    Ok(slots)
}

/// Where one tensor goes.
enum To {
    /// A matrix, or F32 values.
    Vram(Ptr),
    /// BF16 values that become F32.
    Floats(Ptr),
    /// Part 0, 1 or 2 (gate, up, down) of every expert of a layer.
    Experts(usize, usize),
    Embed,
}

/// Weights that outlive an engine: another process keeps them loaded.
pub struct Held {
    _dense: Vram,
    _experts: Vram,
    _ram: Ram,
    file: PathBuf,
    /// Dropped last: destroying the context frees every allocation made in it.
    _gpu: Gpu,
}

impl Drop for Held {
    fn drop(&mut self) {
        let _ = std::fs::remove_file(&self.file);
    }
}

/// The note a holder leaves for engines, one `key value` pair per line.
struct Note {
    pid: u32,
    fd: i32,
    dense: (Ipc, usize),
    experts: (Ipc, usize),
    ram: usize,
    place: Placement,
}

/// Weights that belong to another process. Its note must always match them.
pub(crate) struct Lent {
    note: Note,
    stamp: String,
}

impl Lent {
    pub fn hide(&self) {
        let _ = note_path().map(std::fs::remove_file);
    }
    pub fn publish(&mut self, at: &[Vec<Place>], spare: &[Vec<usize>]) -> Result<()> {
        (self.note.place.at, self.note.place.spare) = (at.to_vec(), spare.to_vec());
        self.note.write(&self.stamp)
    }
}

/// In the directory that belongs to this user alone. Without one nobody holds weights: a note in a place where everybody may write
/// could name the memory of anybody.
fn note_path() -> Result<PathBuf> {
    if cfg!(windows) {
        return Err("weights can only be held on Linux".into());
    }
    let d = std::env::var_os("XDG_RUNTIME_DIR").map(PathBuf::from).filter(|d| d.is_absolute());
    Ok(d.ok_or("weights are held through a note in XDG_RUNTIME_DIR, which is not set")?.join("pascaline-hold"))
}


/// Changes when the model file or the order of the weights in memory changes.
fn stamp(path: &Path, dense: usize) -> Result<String> {
    let m = std::fs::metadata(path).map_err(|e| format!("{}: {e}", path.display()))?;
    #[cfg(unix)]
    let id = {
        use std::os::unix::fs::MetadataExt;
        (m.dev(), m.ino())
    };
    // nobody compares it there
    #[cfg(windows)]
    let id = (0, 0);
    let time = m.modified().ok().and_then(|t| t.duration_since(std::time::UNIX_EPOCH).ok()).map_or(0, |d| d.as_secs());
    Ok(format!("{}:{}:{}:{time}:{dense}:tiles7", id.0, id.1, m.len()))
}

/// Whole experts of `one` bytes each, rewritten as Q3_K experts of `size` bytes.
fn requantize(ty: Ty, b: &[u8], one: usize, size: usize) -> Vec<u8> {
    let mut out = vec![0u8; b.len() / one * size];
    std::thread::scope(|s| {
        let each = (b.len() / one).div_ceil(host::cores().workers.len() + 1);
        for (b, o) in b.chunks(each * one).zip(out.chunks_mut(each * size)) {
            s.spawn(move || {
                let mut x = vec![0f32; size / 110 * 256];
                for (b, o) in b.chunks_exact(one).zip(o.chunks_exact_mut(size)) {
                    gguf::quant::dequantize(ty, b, &mut x);
                    gguf::quant::quantize_q3k(&x, o);
                }
            });
        }
    });
    out
}

fn hex(h: &Ipc) -> String {
    h.0.iter().map(|b| format!("{b:02x}")).collect()
}

impl Note {
    fn write(&self, stamp: &str) -> Result<()> {
        let pl: Vec<String> = self.place.at.iter().flatten().map(|p| match p { Place::Vram(o) => format!("v{o}"), Place::Ram(o) => format!("r{o}") }).collect();
        let spare: Vec<String> = self.place.spare.iter().map(|s| s.iter().map(|o| o.to_string()).collect::<Vec<_>>().join(",")).collect();
        let s = format!(
            "stamp {stamp}\npid {}\nfd {}\ndense {} {}\nexperts {} {}\nram {}\nused {} {} {}\nspare {}\nplace {}\n",
            self.pid, self.fd, hex(&self.dense.0), self.dense.1, hex(&self.experts.0), self.experts.1, self.ram,
            self.place.vram_bytes, self.place.ram_bytes, self.place.in_vram, spare.join(" "), pl.join(" ")
        );
        let p = note_path()?;
        std::fs::write(&p, s).map_err(|e| format!("{}: {e}", p.display()))
    }

    /// `None` when nobody holds this model.
    fn find(stamp: &str) -> Option<Note> {
        let p = note_path().ok().filter(|p| host::sys::own_file(p))?;
        let s = std::fs::read_to_string(p).ok()?;
        let f = |k: &str| s.lines().find_map(|l| l.strip_prefix(k)?.strip_prefix(' ')).map(|v| v.split(' ').collect::<Vec<_>>());
        let pid: u32 = f("pid")?[0].parse().ok()?;
        if f("stamp")?[0] != stamp || !Path::new(&format!("/proc/{pid}")).exists() {
            return None;
        }
        let mem = |k: &str| {
            let v = f(k)?;
            let mut h = Ipc([0; 64]);
            for (i, b) in h.0.iter_mut().enumerate() {
                *b = u8::from_str_radix(v[0].get(2 * i..2 * i + 2)?, 16).ok()?;
            }
            Some((h, v[1].parse().ok()?))
        };
        let used: Vec<usize> = f("used")?.iter().map(|v| v.parse().ok()).collect::<Option<_>>()?;
        let spare = f("spare")?.iter().filter(|c| !c.is_empty()).map(|c| c.split(',').map(|o| o.parse().ok()).collect::<Option<_>>()).collect::<Option<_>>()?;
        let at: Vec<Place> = f("place")?
            .iter()
            .filter(|v| !v.is_empty())
            .map(|v| {
                let o = v.get(1..)?.parse().ok()?;
                Some(if v.starts_with('v') { Place::Vram(o) } else { Place::Ram(o) })
            })
            .collect::<Option<_>>()?;
        Some(Note {
            pid,
            fd: f("fd")?[0].parse().ok()?,
            dense: mem("dense")?,
            experts: mem("experts")?,
            ram: f("ram")?[0].parse().ok()?,
            place: Placement { at: at.chunks(256).map(|c| c.to_vec()).collect(), vram_bytes: used[0], ram_bytes: used[1], in_vram: used[2], spare },
        })
    }
}

/// What `build` is asked for.
#[derive(Clone, Copy, PartialEq)]
enum Want {
    Engine,
    Hold,
    /// Only the numbers, for this much free VRAM and RAM. Does not touch the GPU.
    Plan(usize, usize),
}

enum Loaded {
    Plan(Box<Plan>),
    Engine(Box<Engine>),
    Held(Held),
}

impl Engine {
    /// Loads the model, or attaches to the weights of a running holder.
    pub fn load(path: &Path, opt: &Options) -> Result<Engine> {
        match Engine::build(path, opt, Want::Engine)? {
            Loaded::Engine(e) => Ok(*e),
            _ => unreachable!("an engine was asked for"),
        }
    }

    /// Loads only the weights and publishes them until the result is dropped.
    pub fn hold(path: &Path, opt: &Options) -> Result<Held> {
        match Engine::build(path, opt, Want::Hold)? {
            Loaded::Held(h) => Ok(h),
            _ => unreachable!("the weights were asked for"),
        }
    }

    /// Where everything would go with this much free VRAM (as the driver counts it) and available RAM.
    pub fn plan(path: &Path, opt: &Options, vram: usize, ram: usize) -> Result<Plan> {
        match Engine::build(path, opt, Want::Plan(vram, ram))? {
            Loaded::Plan(p) => Ok(*p),
            _ => unreachable!("a plan was asked for"),
        }
    }

    fn build(path: &Path, opt: &Options, want: Want) -> Result<Loaded> {
        let hold = want == Want::Hold;
        if hold {
            note_path()?;
        }
        let say = |s: String| (opt.log)(&s);
        let g = Gguf::open(path)?;
        let cfg = Config::new(&g)?;
        cfg.check(&g)?;
        let ctx = opt.ctx.min(cfg.train_ctx).next_multiple_of(256);
        let n = cfg.n;

        // dense weights
        let mut dense = Bump::default();
        let mut to: HashMap<String, To> = HashMap::new();
        let mut put = |name: String, to: &mut HashMap<String, To>| -> Result<(u64, &gguf::Tensor)> {
            let t = g.tensor(&name)?;
            // the kernels work on whole tiles; missing rows are zero
            let o = dense.take(t.ty.row_bytes(t.cols()) * t.rows().next_multiple_of(kernels::TILE));
            to.insert(name, To::Vram(o));
            Ok((o, t))
        };
        let mut mat = |name: String, to: &mut HashMap<String, To>| -> Result<Mat> {
            let (p, t) = put(name, to)?;
            if t.cols() % 256 != 0 || !(gguf::quant::QUANTS.contains(&t.ty) || t.ty == Ty::Bf16) {
                return Err(format!("{}: a {:?} matrix with {} columns has no kernel", t.name, t.ty, t.cols()));
            }
            Ok(Mat { p, ty: t.ty, rows: t.rows().next_multiple_of(kernels::TILE), cols: t.cols() })
        };
        let mut layers = vec![];
        let mut vecs: Vec<(String, usize)> = vec![];
        let mut kinds: Vec<Kind> = vec![];
        let count = cfg.layers + cfg.mtp as usize;
        for l in 0..count {
            let b = |s: &str| format!("blk.{l}.{s}");
            let mut vec = |s: &str, len: usize| {
                vecs.push((b(s), len));
                (vecs.len() - 1) as u64
            };
            let (norm1, norm2) = if cfg.q4 {
                let mut streams = |s: &str| -> Result<Norm> {
                    Ok(Norm::Streams {
                        norm: vec(&format!("hc_{s}_norm.weight"), 4 * n),
                        down: mat(b(&format!("hc_{s}_down_inject.weight")), &mut to)?,
                        up: mat(b(&format!("hc_{s}_up.weight")), &mut to)?,
                    })
                    .and_then(|v| match v {
                        // only these kernels tell how much of a result each stream gets back
                        Norm::Streams { down, up, .. } if [down, up].iter().any(|m| !kernels::STREAMS.contains(&m.ty)) => Err(format!("layer {l}: stream mixers in {:?} and {:?} have no kernel", down.ty, up.ty)),
                        v => Ok(v),
                    })
                };
                (streams("attn")?, streams("ffn")?)
            } else {
                (Norm::Rms(vec("attn_norm.weight", n)), Norm::Rms(vec("post_attention_norm.weight", n)))
            };
            let mixer = if cfg.full[l] {
                Mixer::Full {
                    inp: {
                        let own = ["attn_q", "attn_k", "attn_v", "indexer.k_proj", "indexer.q_proj"];
                        Stack::new(own[..if cfg.q4 { 5 } else { 3 }].iter().map(|s| mat(b(&format!("{s}.weight")), &mut to)).collect::<Result<Vec<_>>>()?)
                    },
                    index: if cfg.q4 { Some(Index { kn: vec("indexer.k_norm.weight", 128), qn: vec("indexer.q_norm.weight", 128), ring: 0, keys: 0 }) } else { None },
                    qn: vec("attn_q_norm.weight", 256),
                    kn: vec("attn_k_norm.weight", 256),
                    out: mat(b("attn_output.weight"), &mut to)?,
                    kc: 0,
                    ks: 0,
                    vc: 0,
                    vs: 0,
                }
            } else {
                Mixer::Gdn {
                    inp: {
                        let own: &[&str] = if cfg.q4 { &["attn_qkv_gate", "ssm_beta_alpha"] } else { &["attn_qkv", "attn_gate", "ssm_alpha", "ssm_beta"] };
                        Stack::new(own.iter().map(|s| mat(b(&format!("{s}.weight")), &mut to)).collect::<Result<Vec<_>>>()?)
                    },
                    dt: vec("ssm_dt.bias", 32),
                    a: vec("ssm_a", 32),
                    conv: vec("ssm_conv1d.weight", 4 * 8192),
                    norm: vec("ssm_norm.weight", 128),
                    out: mat(b("ssm_out.weight"), &mut to)?,
                    window: 0,
                    state: 0,
                }
            };
            let ffn = if cfg.moe {
                let t: Vec<&gguf::Tensor> = ["gate", "up", "down"].iter().map(|s| g.tensor(&b(&format!("ffn_{s}_exps.weight")))).collect::<Result<_>>()?;
                if t[0].ty != t[1].ty {
                    return Err(format!("layer {l}: the gate and up experts have different formats"));
                }
                for (i, t) in t.iter().enumerate() {
                    to.insert(t.name.clone(), To::Experts(l, i));
                }
                // Guesses are checked, so the prediction layer's experts need not be exact. As Q3_K they leave 500 MiB more
                // for the experts that every token needs.
                let small = |ty: Ty| if l == cfg.layers && [Ty::Q8_0, Ty::Q4K].contains(&ty) { Ty::Q3K } else { ty };
                let kind = Kind { ty: small(t[0].ty), down: small(t[2].ty), gate: true, tight: false };
                kinds.push(kind);
                let (gate, up) = (mat(b("ffn_gate_shexp.weight"), &mut to)?, mat(b("ffn_up_shexp.weight"), &mut to)?);
                if gate.ty != up.ty || gate.p + gate.bytes() != up.p {
                    return Err(format!("layer {l}: the shared expert's gate and up matrices cannot be joined"));
                }
                Ffn::Moe {
                    router: vec("ffn_gate_inp.weight", 256 * n),
                    shared: gate.p,
                    shared_at: 0,
                    shared_ty: gate.ty,
                    down: mat(b("ffn_down_shexp.weight"), &mut to)?,
                    kind,
                    table: 0,
                }
            } else {
                Ffn::Dense { gate: mat(b("ffn_gate.weight"), &mut to)?, up: mat(b("ffn_up.weight"), &mut to)?, down: mat(b("ffn_down.weight"), &mut to)? }
            };
            layers.push(Layer { norm1, norm2, mixer, ffn });
        }
        let mut output = mat("output.weight".into(), &mut to)?;
        let mut mtp = None;
        let states = if cfg.q4 { 4 * n } else { n };
        let mut vec = |s: String, len: usize| {
            vecs.push((s, len));
            (vecs.len() - 1) as u64
        };
        // the last mixer before a matrix of logits; it gives nothing back to the streams
        #[allow(clippy::type_complexity)]
        let last = |s: &str, to: &mut HashMap<String, To>, vec: &mut dyn FnMut(String, usize) -> u64, mat: &mut dyn FnMut(String, &mut HashMap<String, To>) -> Result<Mat>| -> Result<Norm> {
            Ok(Norm::Streams { norm: vec(format!("{s}norm.weight"), 4 * n), down: mat(format!("{s}down.weight"), to)?, up: mat(format!("{s}up.weight"), to)? })
        };
        if cfg.mtp {
            let b = |s: &str| format!("blk.{}.nextn.{s}", cfg.layers);
            mtp = Some(Mtp {
                enorm: vec(b("enorm.weight"), n),
                hnorm: vec(b("hnorm.weight"), states),
                norm: if cfg.q4 { last(&b("hc_head_"), &mut to, &mut vec, &mut mat)? } else { Norm::Rms(vec(b("shared_head_norm.weight"), n)) },
                eh: mat(b("eh_proj.weight"), &mut to)?,
                last: 0,
            });
        }
        let mut out_norm = if cfg.q4 { last("output_hc_", &mut to, &mut vec, &mut mat)? } else { Norm::Rms(vec("output_norm.weight".into(), n)) };
        let mut memory = None;
        if cfg.q4 {
            let b = |s: &str| format!("blk.{}.ple_{s}.weight", cfg.ngram);
            memory = Some(Memory {
                key: mat(b("key"), &mut to)?,
                value: mat(b("value"), &mut to)?,
                wk: vec(b("norm_key"), states),
                wq: vec(b("norm_query"), states),
                wc: vec(b("norm_conv"), states),
                conv: vec(b("conv1d"), 4 * states),
                ring: 0,
                rows: Ngrams::new(&g)?,
            });
        }
        // plain FP32 vectors; the shared expert's gate becomes row 257 of the router
        let mut at = vec![];
        for (name, len) in &vecs {
            let t = g.tensor(name)?;
            if ![Ty::F32, Ty::F16, Ty::Bf16].contains(&t.ty) || t.bytes != t.ty.row_bytes(*len) {
                return Err(format!("{name}: expected {len} F32, F16 or BF16 values, found {:?} {:?}", t.ty, t.dims));
            }
            let router = name.ends_with("ffn_gate_inp.weight");
            let o = dense.take(len * 4 + if router { n * 4 } else { 0 });
            to.insert(name.clone(), if t.ty == Ty::F32 { To::Vram(o) } else { To::Floats(o) });
            if router {
                let s = name.replace("ffn_gate_inp", "ffn_gate_inp_shexp");
                if g.tensor(&s)?.bytes != n * 4 {
                    return Err(format!("{s}: expected {n} F32 values"));
                }
                to.insert(s, To::Vram(o + t.bytes as u64));
            }
            at.push(o);
        }
        let turns_at = dense.take(32 * 4);
        let tables_at = dense.take(count * 256 * 8);
        let shared_at = dense.take(count * 8);
        to.insert("token_embd.weight".into(), To::Embed);

        // KV cache and recurrent state
        let mut cache = Bump::default();
        for l in &mut layers {
            match &mut l.mixer {
                Mixer::Gdn { window, state, .. } => {
                    *window = cache.take(2 * WINDOW * 4);
                    // the second copy is the state before the last batch, needed to take back wrong guesses
                    *state = cache.take(STATE * 4 * if opt.guess { 2 } else { 1 });
                }
                Mixer::Full { kc, ks, vc, vs, index, .. } => {
                    if let Some(i) = index {
                        i.ring = cache.take(kernels::INDEX_RING * 128 * 4);
                        i.keys = cache.take(ctx / 4 * 128 * 2);
                    }
                    *kc = cache.take(cfg.kv_heads * ctx * 256);
                    *ks = cache.take(cfg.kv_heads * ctx * 16);
                    *vc = cache.take(cfg.kv_heads * ctx * 256);
                    *vs = cache.take(cfg.kv_heads * ctx * 16);
                }
            }
        }

        if let Some(m) = &mut memory {
            m.ring = cache.take(RING * states * 4);
        }

        // work buffers
        let mut wb = Bump::default();
        let row = 12352.max((cfg.heads + cfg.kv_heads) * 512);
        // the n-gram memory needs keys and values and keeps one more row of all streams
        let wide = BATCH * row.max(if cfg.q4 { 9 * n } else if cfg.moe { 8 * n } else { 2 * cfg.ff }) * 4;
        let mut act = |values: usize| Act { q: wb.take(values), s: wb.take(values / 8), m: wb.take(values / 8), f: 0 };
        let acts = act(BATCH * if cfg.q4 { 8 * n } else { 4096 }.max(4096.max(cfg.heads * 256).max(if cfg.moe { cfg.shared_ff } else { cfg.ff })));
        let hidden = if cfg.moe { BATCH * 8 * cfg.ff } else { 0 };
        let hact = act(hidden);
        let mut w = Work {
            x: wb.take(BATCH * states * 4),
            n: wb.take(BATCH * n * 4),
            act: acts,
            a: wb.take(wide),
            c: wb.take(if cfg.moe { 0 } else { BATCH * cfg.ff * 4 }),
            router: wb.take(BATCH * 257 * 4),
            zeros: wb.take(BATCH),
            y: wb.take(BATCH * n * 4),
            moe: wb.take(BATCH * n * 4),
            part: wb.take(ATTEND * cfg.heads * SEGMENTS * 258 * 4),
            qq: wb.take(BATCH * cfg.heads * 256),
            qs: wb.take(BATCH * cfg.heads * 16),
            ids: wb.take(BATCH * 8),
            wt: wb.take(BATCH * 32),
            plan: wb.take(PLAN),
            hact,
            low: wb.take(if cfg.q4 { BATCH * 4 * LOW * 4 } else { 0 }),
            inject: wb.take(if cfg.q4 { BATCH * 4 * 4 } else { 0 }),
            picks: wb.take(if cfg.q4 { ATTEND * PICKS * 4 } else { 0 }),
            logits: wb.take(8 * cfg.vocab * 4),
        };
        if let Some(m) = &mut mtp {
            m.last = wb.take(states * 4);
        }

        // what is left goes to experts
        let gpu = if let Want::Plan(..) = want { None } else { Some((Gpu::open()?, Kernels::load()?)) };
        let (free, avail) = match (&gpu, want) {
            (Some(g), _) => (g.0.mem()?.0, memory::ram_available()),
            (None, Want::Plan(v, r)) => (v.saturating_sub(CONTEXT), r),
            _ => unreachable!("only a plan does without the GPU"),
        };
        let mut problem = None;
        let fixed = dense.0 + cache.0 + wb.0;
        let profile_path = usage_path(path)?;
        let mut uses = vec![vec![0f32; 256]; count];
        let mut place = Placement { at: vec![], vram_bytes: 0, ram_bytes: 0, in_vram: 0, spare: vec![] };
        // module code, the driver's own buffers and allocation granularity
        let mut slack = 64 * MIB;
        let mark = stamp(path, dense.0)?;
        let note = if hold { None } else { Note::find(&mark) };
        let fixed = if note.is_some() { cache.0 + wb.0 } else { fixed };
        // a holder leaves room for the context of the engine that attaches later, which has already used it by now
        const SECOND_CONTEXT: usize = 192 * MIB;
        let mut reserve = VRAM_RESERVE;
        if hold {
            slack += SECOND_CONTEXT;
        } else if note.is_some() {
            reserve -= SECOND_CONTEXT;
        }
        let room = free as i64 - (fixed + reserve + slack) as i64;
        if room < 0 {
            problem = Some(format!("the model needs {} MiB of VRAM without experts, {} MiB are free and {} stay reserved for the desktop; close GPU programs or use a smaller --ctx", fixed / MIB, free / MIB, reserve / MIB));
        }
        let room = room.max(0);
        if let (Some(p), Some(_)) = (&problem, &gpu) {
            return Err(p.clone());
        }
        let emb = g.tensor("token_embd.weight")?;
        if cfg.moe {
            match memory::load_profile(&profile_path, count, 256) {
                Some(p) => uses = p,
                None => say("no usage profile yet: experts are spread evenly over the layers".into()),
            }
            let spread = |kinds: &[Kind]| {
                let size: Vec<_> = kinds.iter().map(|k| k.sizes(n * cfg.ff)).collect();
                let sizes = classes(&size);
                let extra = sizes.iter().map(|&s| s.0 * spares(&size, s)).sum::<usize>();
                let mut p = memory::place(&size, &uses, (room as usize).min(opt.max_expert_vram.unwrap_or(usize::MAX)).saturating_sub(extra));
                for s in sizes {
                    p.spare.push((0..spares(&size, s)).map(|i| p.vram_bytes + i * s.0).collect());
                    p.vram_bytes += spares(&size, s) * s.0;
                }
                p
            };
            place = note.as_ref().map_or_else(|| spread(&kinds), |n| n.place.clone());
            if !hold && note.is_none() && place.ram_bytes + emb.bytes + RAM_RESERVE > avail {
                kinds.iter_mut().for_each(|k| k.tight = true);
                for l in &mut layers {
                    if let Ffn::Moe { kind, .. } = &mut l.ffn {
                        kind.tight = true;
                    }
                }
                place = spread(&kinds);
                say("little RAM: experts stay in their smallest form, which takes the CPU longer".into());
            }
            if let Some((l, _)) = kinds.iter().enumerate().find(|(l, k)| !(cpu::supported(k.ty) && cpu::supported(k.down)) && place.at[*l].iter().any(|p| matches!(p, Place::Ram(_)))) {
                problem = Some(format!("layer {l}: experts in {:?} and {:?} have no CPU kernel and do not all fit into VRAM", kinds[l].ty, kinds[l].down));
            }
        }
        let embed_at = place.ram_bytes.next_multiple_of(4096);
        // Every token needs one row of them. When RAM is short the rows of scripts that nobody writes here stay in the file: a read from
        // the hard disk takes 12 ms, and its cache in RAM does not last when RAM is short
        let row = emb.ty.row_bytes(emb.cols());
        let fits = avail.saturating_sub(embed_at + RAM_RESERVE) / row;
        let slots = if hold || note.is_some() || fits * row >= emb.bytes { None } else { Some(slots(&g, fits)?) };
        let embed_bytes = slots.as_ref().map_or(emb.bytes, |s| s.iter().filter(|&&s| s != IN_FILE).count() * row);
        let ram_bytes = embed_at + embed_bytes;
        let need = if note.is_some() { 0 } else { ram_bytes };
        if problem.is_none() && need + RAM_RESERVE > avail {
            problem = Some(format!(
                "the model needs {} MiB of RAM next to VRAM, {} MiB are available and {} must stay free. Reading experts from the disk while generating is not an option here, so close some programs or lower --ctx",
                need / MIB,
                avail / MIB,
                RAM_RESERVE / MIB
            ));
        }
        let foot = Footprint {
            dense: dense.0,
            cache: cache.0,
            work: wb.0,
            experts_vram: place.vram_bytes,
            experts_ram: place.ram_bytes,
            experts_in_vram: place.in_vram,
            experts_total: place.at.iter().map(|l| l.len()).sum(),
            embed: embed_bytes,
        };
        let Some((gpu, k)) = gpu else {
            let share = |l: usize| -> Option<f64> {
                let sum: f32 = uses[l].iter().sum();
                let here: f32 = uses[l].iter().zip(place.at.get(l)?).filter(|(_, p)| matches!(p, Place::Vram(_))).map(|(u, _)| u).sum();
                (sum > 0.0).then(|| (here / sum) as f64)
            };
            // the prediction layer does not count: its share says nothing about the answer's own tokens
            let hits: Option<Vec<f64>> = (0..cfg.layers).map(share).collect();
            let experts: usize = kinds.iter().take(cfg.layers).map(|k| 8 * k.bytes(n * cfg.ff)).sum();
            return Ok(Loaded::Plan(Box::new(Plan {
                ctx,
                foot,
                reserve: reserve + slack,
                vram_free: free,
                ram_free: avail,
                hits: hits.map(|h| (h.iter().sum::<f64>() / h.len() as f64).max(0.0)),
                touched: dense.0 + experts,
                held: note.is_some(),
                problem,
                cfg: (&cfg).into(),
            })));
        };
        if let Some(p) = problem {
            return Err(p);
        }
        let (dm, em, ram) = match &note {
            Some(n) => {
                say(format!("weights are already loaded by process {}", n.pid));
                (Vram::attach(n.dense.0, n.dense.1)?, Vram::attach(n.experts.0, n.experts.1)?, Ram::attach(n.pid, n.fd, n.ram)?)
            }
            None => (Vram::new(dense.0)?, Vram::new(place.vram_bytes)?, Ram::new(ram_bytes)?),
        };
        let mine = if hold { (4, 4) } else { (cache.0, wb.0) };
        let (cm, wm) = (Vram::new(mine.0)?, Vram::new(mine.1)?);

        // offsets become addresses
        for v in to.values_mut() {
            if let To::Vram(p) | To::Floats(p) = v {
                *p += dm.p;
            }
        }
        let mut shared_ptrs: Vec<u64> = vec![];
        let fix = |p: &mut Ptr| *p = at[*p as usize] + dm.p;
        let place_norm = |v: &mut Norm| match v {
            Norm::Rms(p) => fix(p),
            Norm::Streams { norm, down, up } => {
                fix(norm);
                (down.p, up.p) = (down.p + dm.p, up.p + dm.p);
            }
        };
        for (i, l) in layers.iter_mut().enumerate() {
            place_norm(&mut l.norm1);
            place_norm(&mut l.norm2);
            match &mut l.mixer {
                Mixer::Gdn { inp, dt, a, conv, norm, out, window, state } => {
                    inp.parts.iter_mut().map(|m| &mut m.0).chain([out]).for_each(|m| m.p += dm.p);
                    [dt, a, conv, norm].into_iter().for_each(fix);
                    [window, state].into_iter().for_each(|p| *p += cm.p);
                }
                Mixer::Full { inp, qn, kn, out, kc, ks, vc, vs, index } => {
                    if let Some(x) = index {
                        [&mut x.kn, &mut x.qn].into_iter().for_each(fix);
                        [&mut x.ring, &mut x.keys].into_iter().for_each(|p| *p += cm.p);
                    }
                    inp.parts.iter_mut().map(|m| &mut m.0).chain([out]).for_each(|m| m.p += dm.p);
                    [qn, kn].into_iter().for_each(fix);
                    [kc, ks, vc, vs].into_iter().for_each(|p| *p += cm.p);
                }
            }
            match &mut l.ffn {
                Ffn::Dense { gate, up, down } => {
                    [gate, up, down].into_iter().for_each(|m| m.p += dm.p);
                }
                Ffn::Moe { router, shared, shared_at: shared_expert, down, table, .. } => {
                    down.p += dm.p;
                    fix(router);
                    *shared_expert = dm.p + *shared;
                    shared_ptrs.push(*shared_expert);
                    *shared = dm.p + shared_at + i as u64 * 8;
                    *table = dm.p + tables_at + (i * 256 * 8) as u64;
                }
            }
        }
        output.p += dm.p;
        if let Some(m) = &mut mtp {
            [&mut m.enorm, &mut m.hnorm].into_iter().for_each(fix);
            place_norm(&mut m.norm);
            m.eh.p += dm.p;
            m.last += wm.p;
        }
        place_norm(&mut out_norm);
        if let Some(m) = &mut memory {
            [&mut m.wk, &mut m.wq, &mut m.wc, &mut m.conv].into_iter().for_each(fix);
            (m.key.p, m.value.p, m.ring) = (m.key.p + dm.p, m.value.p + dm.p, m.ring + cm.p);
        }
        [&mut w.x, &mut w.n, &mut w.a, &mut w.c, &mut w.router, &mut w.zeros, &mut w.y, &mut w.moe, &mut w.part, &mut w.qq, &mut w.qs, &mut w.ids, &mut w.wt, &mut w.plan, &mut w.logits, &mut w.low, &mut w.inject, &mut w.picks]
            .into_iter()
            .for_each(|p| *p += wm.p);
        for a in [&mut w.act, &mut w.hact] {
            [&mut a.q, &mut a.s, &mut a.m].into_iter().for_each(|p| *p += wm.p);
        }
        w.act.f = w.n;
        let turns: Vec<f32> = (0..32).map(|i| (cfg.rope_base.powf(-2.0 * i as f64 / 64.0) / std::f64::consts::TAU) as f32).collect();
        gpu.write(dm.p + turns_at, &turns)?;
        if cfg.moe {
            let t: Vec<u64> = place.at.iter().flatten().map(|p| if let Place::Vram(o) = p { em.p + *o as u64 } else { 0 }).collect();
            gpu.write(dm.p + tables_at, &t)?;
            gpu.write(dm.p + shared_at, &shared_ptrs)?;
        }

        // one pass over the file in disk order
        let mut list: Vec<(&gguf::Tensor, &To)> = to.iter().map(|(n, to)| (&g.tensors[n], to)).collect();
        list.sort_by_key(|t| (t.0.file, t.0.offset));
        let total: usize = list.iter().map(|t| t.0.bytes).sum();
        let (mut buf, mut packed) = (vec![0u8; 16 * MIB], vec![0u8; 16 * MIB]);
        let (t0, mut done, mut told) = (std::time::Instant::now(), 0usize, 0usize);
        if note.is_none() {
            say(format!("loading: 0% of {:.1} GiB", total as f64 / 1.074e9));
        }
        let drop_cache = total > 8 << 30;
        for (t, to) in list.into_iter().filter(|_| note.is_none()) {
            let step = match to {
                To::Experts(..) => t.bytes / 256 * (buf.len() / (t.bytes / 256)),
                To::Embed => buf.len() / row * row,
                To::Vram(_) if ![Ty::F32, Ty::Bf16].contains(&t.ty) => {
                    let tile = t.ty.row_bytes(t.cols()) * kernels::TILE;
                    buf.len() / tile * tile
                }
                _ => buf.len(),
            };
            for at in (0..t.bytes).step_by(step) {
                let b = &mut buf[..step.min(t.bytes - at)];
                g.read(t, at, b, drop_cache)?;
                match to {
                    To::Vram(p) if [Ty::F32, Ty::Bf16].contains(&t.ty) => gpu.write(p + at as u64, b)?,
                    To::Floats(p) => {
                        let mut f = vec![0f32; b.len() / 2];
                        gguf::quant::dequantize(t.ty, b, &mut f);
                        gpu.write(p + at as u64 * 2, &f)?;
                    }
                    To::Vram(p) => {
                        let tile = t.ty.row_bytes(t.cols()) * kernels::TILE;
                        let mut last = b[b.len() / tile * tile..].to_vec();
                        let whole = b.len() - last.len();
                        kernels::pack(t.ty, t.cols(), &b[..whole], &mut packed[..whole]);
                        gpu.write(p + at as u64, &packed[..whole])?;
                        if !last.is_empty() {
                            last.resize(tile, 0);
                            kernels::pack(t.ty, t.cols(), &last, &mut packed[..tile]);
                            gpu.write(p + (at + whole) as u64, &packed[..tile])?;
                        }
                    }
                    To::Embed => {
                        for (id, b) in (at / row..).zip(b.chunks_exact(row)) {
                            let slot = slots.as_ref().map_or(id, |s| s[id] as usize);
                            if slot != IN_FILE as usize {
                                unsafe { std::ptr::copy_nonoverlapping(b.as_ptr(), ram.at(embed_at + slot * row), row) };
                            }
                        }
                    }
                    To::Experts(l, part) => {
                        let one = t.bytes / 256;
                        let ty = if *part < 2 { kinds[*l].ty } else { kinds[*l].down };
                        let (size, start) = (ty.row_bytes(n * cfg.ff), part * kinds[*l].ty.row_bytes(n * cfg.ff));
                        let smaller = if ty != t.ty { requantize(t.ty, b, one, size) } else { vec![] };
                        let b = if ty != t.ty { &smaller[..] } else { &b[..] };
                        for (i, b) in b.chunks_exact(size).enumerate() {
                            match place.at[*l][at / one + i] {
                                Place::Vram(o) => {
                                    kernels::pack(ty, t.cols(), b, &mut packed[..size]);
                                    gpu.write(em.p + (o + start) as u64, &packed[..size])?;
                                }
                                Place::Ram(o) => {
                                    let there = Kind { ty, down: ty, ..kinds[*l] }.in_ram().ty;
                                    let start = part * kinds[*l].in_ram().ty.row_bytes(n * cfg.ff);
                                    let to = unsafe { std::slice::from_raw_parts_mut(ram.at(o + start), there.row_bytes(n * cfg.ff)) };
                                    if there == ty {
                                        kernels::pack(ty, t.cols(), b, to);
                                    } else {
                                        kernels::pack(ty, t.cols(), b, &mut packed[..size]);
                                        cpu::widen(t.cols(), &packed[..size], to);
                                    }
                                }
                            }
                        }
                    }
                }
                done += b.len();
                if done / (total / 20).max(1) > told {
                    told = done / (total / 20).max(1);
                    let s = t0.elapsed().as_secs_f64();
                    say(format!("loading: {}%  {:.1} of {:.1} GiB  {:.0} MB/s", told * 5, done as f64 / 1.074e9, total as f64 / 1.074e9, done as f64 / 1e6 / s));
                }
            }
        }
        if embed_bytes < emb.bytes {
            say(format!("little RAM: {}% of the token embeddings stay in the file, those of rare scripts first", 100 - embed_bytes * 100 / emb.bytes));
        }

        if hold {
            gpu.sync()?;
            let n = Note { pid: std::process::id(), fd: ram.fd, dense: (dm.share()?, dm.bytes), experts: (em.share()?, em.bytes), ram: ram.bytes, place };
            n.write(&mark)?;
            return Ok(Loaded::Held(Held { _dense: dm, _experts: em, _ram: ram, file: note_path()?, _gpu: gpu }));
        }

        let mut mb = Bump::default();
        let host = if cfg.moe { BATCH * n * 4 } else { 4 };
        let (ids, wt, x, y) = (mb.take(BATCH * 8), mb.take(BATCH * 32), mb.take(host), mb.take(host));
        let (e, lo) = (mb.take(BATCH * n * 4), mb.take(2 * cfg.vocab * 4));
        let ngram = mb.take(if cfg.q4 { BATCH * n * 4 } else { 0 });
        let best = mb.take(cfg.vocab / 256 * 16);
        let plan = mb.take(PLAN);
        let mail = Mail { m: Pinned::new(mb.0)?, ids: ids as usize, wt: wt as usize, x: x as usize, y: y as usize, embed: e as usize, ngram: ngram as usize, logits: lo as usize, best: best as usize, plan: plan as usize };
        // weights of 0 are multiplied with rows that were never written, which must not be NaN
        gpu.zero(cm.p, cm.bytes)?;
        let most = kinds.iter().map(|k| k.in_ram().bytes(n * cfg.ff)).max();
        // the visits use the scratch memory of the attention
        let half = (VISITORS * most.unwrap_or(4)).min(ATTEND * cfg.heads * SEGMENTS * 258 * 2) / 4096 * 4096;
        let porch = Porch { m: Pinned::new(2 * half.max(4096))?, turn: Default::default(), sent: [Event::new(false)?, Event::new(false)?], used: [Event::new(false)?, Event::new(false)?], road: cuda::Stream::new(&gpu)? };
        // what cannot be moved or swapped stays small
        let left = PINNED_MOST.saturating_sub(mail.m.bytes + porch.m.bytes + 4096);
        let exchange = if place.ram_bytes > 0 && !place.spare.is_empty() { Some(Exchange::new(&gpu, em.p, ram.at(0), &kinds, (n, cfg.ff), place.spare, &uses, 8, left)?) } else { None };
        let mut how = if opt.turbo { How::turbo(&cfg) } else { How::normal(&cfg) };
        how.repeat &= opt.guess;
        let mut e = Engine {
            ctx,
            foot,
            stats: Stats::default(),
            profile: None,
            how,
            ends: vec![], most: usize::MAX, late: None,
            second: if cfg.moe { Some(Second { s: Stream::new(&gpu)?, h: Vram::new(1 << 16)?, half: Event::new(false)?, joined: Event::new(false)? }) } else { None },
            trace: None,
            routes: None,
            uses,
            profile_path,
            pos: 0,
            base: 0,
            layers,
            where_: place.at,
            exchange,
            adapt: opt.exchange,
            aged: 0,
            experts: em.p,
            table: dm.p + tables_at,
            lent: note.map(|note| Lent { note, stamp: mark }),
            embed_at,
            embed_ty: emb.ty,
            embed_file: slots.map(|s| g.source(emb).map(|(f, at)| (f, at, s))).transpose()?,
            out_norm,
            output,
            turns: dm.p + turns_at,
            w,
            mail,
            porch,
            phase: false,
            side: false,
            replay: 0,
            window_row: kernels::MOST,
            keep: false,
            speculate: opt.guess && mtp.is_some(),
            undo: opt.guess,
            draft_min: 0.3,
            text: Default::default(),
            streak: false,
            sent: [Event::new(false)?, Event::new(false)?],
            mtp,
            last: Default::default(),
            grams: vec![],
            memory,
            fed: 1,
            first: 1,
            owed: vec![],
            hidden: 0,
            wide: 0,
            pending: Pending::default(),
            routed: Event::new(false)?,
            pool: Pool::new(),
            scratch: Scratch::default(),
            ram,
            mem: vec![dm, cm, wm, em],
            k,
            gpu,
            cfg,
            gguf: g,
        };
        e.gpu.zero(e.w.zeros, BATCH)?;
        e.reset()?;
        Ok(Loaded::Engine(Box::new(e)))
    }
}
