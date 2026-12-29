//! Exchanges experts between VRAM and RAM while the model runs.
//!
//! One answer uses few enough experts to fit into VRAM, but a different set for every topic. So experts that the CPU had to
//! compute trade places with those that were not needed for longest. All of it happens next to the GPU's work: a second
//! thread copies through small pinned buffers and its own command stream, and the engine only changes addresses, at moments
//! when the GPU is idle.
//!
//! A batch of trades goes through two copies:
//!   1. the wanted expert RAM -> spare VRAM slot, the unwanted one VRAM -> pinned buffer; then the wanted one is used from VRAM
//!   2. the unwanted one pinned buffer -> the RAM slot that became free; then its VRAM slot is the new spare
use crate::{Engine, Kind, Result};
use cuda::{Func, Gpu, Pinned, Ptr, Stream, launch};
use memory::Place;
use std::sync::atomic::{AtomicBool, Ordering::*};
use std::sync::{Arc, mpsc};
use std::thread::JoinHandle;

/// The bytes of an expert in VRAM and in RAM.
type Size = (usize, usize);

/// Spare VRAM slots for the experts of size `bytes`, which is also the most trades of that size in one batch. Sizes that
/// only a few layers have need fewer.
pub(crate) fn spares(size: &[Size], bytes: Size) -> usize {
    (48 * size.iter().filter(|&&s| s == bytes).count()).div_ceil(size.len()).clamp(2, 16)
}
/// Tokens after which a use counts half.
const HALF: f64 = 100.0;
/// Weight of the learned usage at the start.
const PRIOR: f32 = 1.0;
/// A trade must promise this many times more uses than it costs.
const MARGIN: f32 = 1.5;

#[derive(Clone, Copy)]
struct Trade {
    wanted: (usize, usize),
    unwanted: (usize, usize),
    /// Offsets in the VRAM area and the RAM arena.
    spare: usize,
    old: usize,
    ram: usize,
    bytes: Size,
}

enum Step {
    Load(Vec<Trade>),
    Store(Vec<Trade>),
}

#[derive(PartialEq, Clone, Copy)]
enum State {
    Idle,
    Loading,
    Storing,
}

/// Where the experts are, and how the GPU learns that one has moved.
pub(crate) struct Area<'a> {
    pub gpu: &'a Gpu,
    /// Writes pairs of index and address into `table`, which has a row for every layer.
    pub set: &'a Func,
    pub table: Ptr,
    pub vram: Ptr,
    pub at: &'a mut [Vec<Place>],
}

pub(crate) struct Exchange {
    /// Uses of every expert, recent ones count more.
    score: Vec<Vec<f32>>,
    /// What one use adds now. It grows instead of all scores shrinking.
    gain: f64,
    /// What a use counts after so many tokens.
    fade: Vec<f64>,
    /// Expert sizes, and which one each layer has.
    sizes: Vec<Size>,
    kinds: Vec<Kind>,
    /// Input and hidden values of an expert.
    shape: (usize, usize),
    class: Vec<usize>,
    pub spare: Vec<Vec<usize>>,
    missed: Vec<(usize, usize)>,
    batch: Vec<Trade>,
    /// The bytes that one batch may have: the size of each of the two pinned buffers.
    room: usize,
    state: State,
    done: Arc<AtomicBool>,
    send: Option<mpsc::Sender<Step>>,
    thread: Option<JoinHandle<()>>,
    /// Table changes for the GPU: (index, address) pairs.
    list: Pinned,
    pub traded: u64,
}

struct Addr(*mut u8);
unsafe impl Send for Addr {}

impl Exchange {
    /// `vram` and `ram` are the starts of the two expert areas, `kinds[l]` the formats of the experts of layer `l`.
    /// `per`: experts that a token uses in a layer. `most`: pinned bytes that are left for this.
    #[allow(clippy::too_many_arguments)]
    pub fn new(gpu: &Gpu, vram: Ptr, ram: *mut u8, kinds: &[Kind], shape: (usize, usize), spare: Vec<Vec<usize>>, uses: &[Vec<f32>], per: usize, most: usize) -> Result<Exchange> {
        let (n, ff) = shape;
        let size: Vec<Size> = kinds.iter().map(|k| k.sizes(n * ff)).collect();
        let sizes = classes(&size);
        let class = size.iter().map(|s| sizes.iter().position(|c| c == s).unwrap()).collect();
        let slots = spare.iter().map(|s| s.len()).sum::<usize>();
        let room = sizes.iter().zip(&spare).map(|(b, s)| b.0 * s.len()).sum::<usize>().min(most / 2);
        let (up, down) = (Pinned::new(room)?, Pinned::new(room)?);
        let (stream, ram) = (Stream::new(gpu)?, Addr(ram));
        let done = Arc::new(AtomicBool::new(false));
        let (send, steps) = mpsc::channel::<Step>();
        let (flag, kind) = (done.clone(), kinds.to_vec());
        let work = move || -> Result<()> {
            let ram = ram;
            stream.bind()?;
            // experts lie one after another in the pinned buffers
            let at = |b: &[Trade]| b.iter().scan(0, |o, t| { *o += t.bytes.0; Some(*o - t.bytes.0) }).collect::<Vec<_>>();
            while let Ok(s) = steps.recv() {
                match s {
                    Step::Load(b) => {
                        for (t, o) in b.iter().zip(at(&b)) {
                            stream.read(&down, o, vram + t.old as u64, t.bytes.0)?;
                        }
                        for (t, o) in b.iter().zip(at(&b)) {
                            let (from, to) = unsafe { (std::slice::from_raw_parts(ram.0.add(t.ram), t.bytes.1), up.slice_mut(o, t.bytes.0)) };
                            kind[t.wanted.0].convert(n, ff, from, to, true);
                            stream.write(vram + t.spare as u64, &up, o, t.bytes.0)?;
                        }
                        stream.wait()?;
                    }
                    Step::Store(b) => {
                        for (t, o) in b.iter().zip(at(&b)) {
                            let (from, to) = unsafe { (down.slice(o, t.bytes.0), std::slice::from_raw_parts_mut(ram.0.add(t.ram), t.bytes.1)) };
                            kind[t.unwanted.0].convert(n, ff, from, to, false);
                        }
                    }
                }
                flag.store(true, Release);
            }
            Ok(())
        };
        let thread = std::thread::Builder::new()
            .name("exchange".into())
            .spawn(move || {
                if let Err(e) = work() {
                    // the engine would wait for this thread or use half-copied weights
                    cuda::abandon(&format!("exchanging experts: {e}"));
                }
            })
            .map_err(|e| format!("starting the exchange thread: {e}"))?;
        let per_token = |u: &Vec<f32>| per as f32 / u.iter().sum::<f32>().max(1.0);
        let steady = (HALF / std::f64::consts::LN_2) as f32 * PRIOR;
        Ok(Exchange {
            score: uses.iter().map(|u| u.iter().map(|n| n * per_token(u) * steady).collect()).collect(),
            gain: 1.0,
            fade: (0..crate::BATCH).map(|i| (-(i as f64) / HALF).exp2()).collect(),
            sizes,
            kinds: kinds.to_vec(),
            shape,
            class,
            spare,
            missed: vec![],
            batch: vec![],
            room,
            state: State::Idle,
            done,
            send: Some(send),
            thread: Some(thread),
            list: Pinned::new(slots * 16)?,
            traded: 0,
        })
    }

    /// `after`: how many tokens of the same batch came later.
    pub fn used(&mut self, l: usize, e: usize, in_ram: bool, after: usize) {
        self.score[l][e] += (self.gain * self.fade[after]) as f32;
        if in_ram {
            self.missed.push((l, e));
        }
    }

    fn go(&mut self, s: Step, state: State) {
        self.done.store(false, Release);
        self.state = state;
        self.send.as_ref().unwrap().send(s).expect("the exchange thread ends the process if it fails");
    }

    /// The next batch: the missed experts with the highest scores against the lowest scores in VRAM.
    fn choose(&mut self, at: &[Vec<Place>]) -> Vec<Trade> {
        let mut out = vec![];
        self.missed.sort_unstable();
        self.missed.dedup();
        for (c, &bytes) in self.sizes.iter().enumerate() {
            let score = |&(l, e): &(usize, usize)| self.score[l][e];
            let mut want: Vec<_> = self.missed.iter().copied().filter(|&(l, e)| self.class[l] == c && matches!(at[l][e], Place::Ram(_))).collect();
            want.sort_unstable_by(|a, b| score(b).total_cmp(&score(a)));
            want.truncate(self.spare[c].len());
            if want.is_empty() {
                continue;
            }
            let layers = (0..at.len()).filter(|&l| self.class[l] == c);
            let mut cold: Vec<_> = layers.flat_map(|l| (0..at[l].len()).map(move |e| (l, e))).filter(|&(l, e)| matches!(at[l][e], Place::Vram(_))).collect();
            if cold.len() < want.len() {
                continue;
            }
            cold.select_nth_unstable_by(want.len() - 1, |a, b| score(a).total_cmp(&score(b)));
            cold.truncate(want.len());
            cold.sort_unstable_by(|a, b| score(a).total_cmp(&score(b)));
            for (w, u) in want.into_iter().zip(cold) {
                if score(&w) <= score(&u) * MARGIN {
                    break;
                }
                let (Place::Ram(ram), Place::Vram(old)) = (at[w.0][w.1], at[u.0][u.1]) else { unreachable!() };
                out.push((score(&w) - score(&u), c, Trade { wanted: w, unwanted: u, spare: 0, old, ram, bytes }));
            }
        }
        self.missed.clear();
        // the most useful ones first, as many as the pinned buffers take
        out.sort_by(|a, b| b.0.total_cmp(&a.0));
        let mut left = self.room;
        out.retain(|t| {
            let fits = t.2.bytes.0 <= left;
            left -= if fits { t.2.bytes.0 } else { 0 };
            fits
        });
        out.into_iter().map(|(_, c, t)| Trade { spare: self.spare[c].pop().unwrap(), ..t }).collect()
    }
}

impl Drop for Exchange {
    fn drop(&mut self) {
        self.send = None;
        if let Some(t) = self.thread.take() {
            let _ = t.join();
        }
    }
}

/// The different expert sizes, smallest first.
pub(crate) fn classes(size: &[Size]) -> Vec<Size> {
    let mut s = size.to_vec();
    s.sort_unstable();
    s.dedup();
    s
}

impl Exchange {
    pub fn idle(&self) -> bool {
        self.state == State::Idle
    }

    /// Moves the exchange on, `tokens` after the last time. Only call this while the GPU has nothing to do. With `start` new trades may
    /// begin; `first` runs before one does.
    pub fn go_on(&mut self, a: Area, tokens: usize, start: bool, first: impl FnOnce()) -> Result<()> {
        self.gain *= (tokens as f64 / HALF).exp2();
        if self.gain > 1e12 {
            self.score.iter_mut().flatten().for_each(|s| *s = (*s as f64 / self.gain) as f32);
            self.gain = 1.0;
        }
        if self.state != State::Idle && !self.done.load(Acquire) {
            return Ok(());
        }
        let row = a.at[0].len();
        let mut change = |x: &mut Exchange, to: fn(&Trade) -> ((usize, usize), Place)| -> Result<()> {
            let list = unsafe { x.list.slice_mut::<[u64; 2]>(0, x.batch.len()) };
            for (b, o) in x.batch.iter().zip(list) {
                let ((l, e), p) = to(b);
                a.at[l][e] = p;
                *o = [(l * row + e) as u64, if let Place::Vram(v) = p { a.vram + v as u64 } else { 0 }];
            }
            launch!(a.gpu, a.set, [1, 1, 1], a.table, x.list.dev, x.batch.len() as i32)?;
            a.gpu.sync()
        };
        match self.state {
            State::Loading => {
                change(self, |t| (t.wanted, Place::Vram(t.spare)))?;
                let b = self.batch.clone();
                self.go(Step::Store(b), State::Storing);
                return Ok(());
            }
            State::Storing => {
                change(self, |t| (t.unwanted, Place::Ram(t.ram)))?;
                for t in std::mem::take(&mut self.batch) {
                    let c = self.sizes.iter().position(|&s| s == t.bytes).unwrap();
                    self.spare[c].push(t.old);
                    self.traded += 1;
                }
                self.state = State::Idle;
            }
            State::Idle => {}
        }
        if start {
            self.batch = self.choose(a.at);
            if !self.batch.is_empty() {
                first();
                let b = self.batch.clone();
                self.go(Step::Load(b), State::Loading);
            }
        }
        Ok(())
    }
}

impl Engine {
    /// Moves the exchange on. Only call this while the GPU has nothing to do.
    pub(crate) fn trade(&mut self, start: bool) -> Result<()> {
        let Some(x) = &mut self.exchange else { return Ok(()) };
        let a = Area { gpu: &self.gpu, set: &self.k.set_table, table: self.table, vram: self.experts, at: &mut self.where_ };
        // the note of the weights' holder would be wrong from then on
        x.go_on(a, std::mem::take(&mut self.aged), start && self.adapt, || if let Some(l) = &self.lent { l.hide() })
    }

    /// Finishes what is under way, so that every expert is in exactly one place.
    pub fn settle_experts(&mut self) -> Result<()> {
        self.gpu.sync()?;
        while self.exchange.as_ref().is_some_and(|x| !x.idle()) {
            self.trade(false)?;
            std::thread::yield_now();
        }
        Ok(())
    }

    /// Ends the exchange and tells the holder of the weights, if there is one, where everything is now.
    fn close(&mut self) -> Result<()> {
        self.settle_experts()?;
        if let (Some(l), Some(x)) = (&mut self.lent, &self.exchange) {
            l.publish(&self.where_, &x.spare)?;
        }
        self.exchange = None;
        Ok(())
    }

    /// The n-gram memory: rows that were needed so far, the ones among them that came from the disk, and how long the engine waited.
    pub fn rows_read(&self) -> (u64, u64, std::time::Duration) {
        self.memory.as_ref().map_or(Default::default(), |m| (m.rows.used, m.rows.read, m.rows.waited))
    }

    /// Experts that moved to VRAM so far.
    pub fn traded(&self) -> u64 {
        self.exchange.as_ref().map_or(0, |x| x.traded)
    }

    /// A checksum of every expert, wherever it is.
    pub fn expert_sums(&mut self) -> Result<Vec<u64>> {
        self.settle_experts()?;
        let Some(x) = &self.exchange else { return Ok(vec![]) };
        let mut out = vec![];
        for (l, at) in self.where_.iter().enumerate() {
            let (n, ram) = x.sizes[x.class[l]];
            let mut b = vec![0u64; n / 8];
            for p in at {
                match p {
                    Place::Vram(o) => self.gpu.read(&mut b, self.experts + *o as u64)?,
                    Place::Ram(o) => {
                        let to = unsafe { std::slice::from_raw_parts_mut(b.as_mut_ptr().cast(), n) };
                        x.kinds[l].convert(x.shape.0, x.shape.1, unsafe { std::slice::from_raw_parts(self.ram.at(*o), ram) }, to, true)
                    }
                }
                out.push(b.iter().fold(0u64, |h, v| (h.rotate_left(5) ^ v).wrapping_mul(0x517c_c1b7_2722_0a95)));
            }
        }
        Ok(out)
    }
}

impl Drop for Engine {
    fn drop(&mut self) {
        if let Err(e) = self.close() {
            eprintln!("closing the engine: {e}");
        }
    }
}
