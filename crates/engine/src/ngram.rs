//! The n-gram memory of Qwen4: 160 million rows on the SSD, 16 of them for every token.
//!
//! The rows of a token depend only on the token and the two before it, so they are requested as soon as the token is known and
//! are usually there when the layer that needs them runs. This table is the one thing the engine reads from a disk while it
//! generates: it is larger than the memory of most computers.
use crate::Result;
use gguf::{Gguf, Ty, Value};
use std::collections::{HashMap, VecDeque};
use std::fs::File;
use std::path::Path;
use std::sync::atomic::{AtomicU8, AtomicU32, Ordering::*};
use std::sync::{Arc, Condvar, Mutex};
use std::thread::JoinHandle;

/// Rows per token: 8 for the last two tokens and 8 for the last three.
const ROWS: usize = 16;
const COLS: usize = 128;
const BYTES: usize = COLS / 32 * 34;
/// Reads in flight. The SSD answers single reads slowly but many at once.
const THREADS: usize = 32;
/// The reads go past the page cache: that would keep 4096 bytes for each row and push out the pages of other programs, which then read
/// from the same SSD.
const PAGE: usize = 4096;
/// Rows that stay in RAM, in sets of `WAYS`. Texts repeat themselves, and a busy SSD can take 100 ms for one row.
const SETS: usize = 1 << 17;
const WAYS: usize = 8;

/// A token and the two before it, the newest first. What does not exist is the end-of-text token.
pub(crate) type Gram = [u32; 3];

/// The rows that were used last. Its memory is taken as it fills.
struct Cache {
    /// Row number + 1, the newest of a set first, and the place of its bytes in the set.
    tags: Vec<[u32; WAYS]>,
    place: Vec<[u8; WAYS]>,
    data: Vec<u8>,
}

impl Cache {
    fn new() -> Cache {
        Cache { tags: vec![[0; WAYS]; SETS], place: vec![[0; WAYS]; SETS], data: vec![0; SETS * WAYS * BYTES] }
    }

    fn set(row: u64) -> usize {
        (row.wrapping_mul(0x9E37_79B9_7F4A_7C15) >> 32) as usize % SETS
    }

    /// Makes way `i` the newest one of its set and returns where its bytes are.
    fn touch(&mut self, s: usize, i: usize) -> usize {
        self.tags[s][..=i].rotate_right(1);
        self.place[s][..=i].rotate_right(1);
        (s * WAYS + self.place[s][0] as usize) * BYTES
    }

    fn get(&mut self, row: u64) -> Option<&[u8]> {
        let s = Cache::set(row);
        let i = self.tags[s].iter().position(|&t| t == row as u32 + 1)?;
        let at = self.touch(s, i);
        Some(&self.data[at..at + BYTES])
    }

    fn put(&mut self, row: u64, b: &[u8]) {
        let s = Cache::set(row);
        let known = self.tags[s].iter().position(|&t| t == row as u32 + 1);
        let i = known.or(self.tags[s].iter().position(|&t| t == 0)).unwrap_or(WAYS - 1);
        if self.tags[s][i] == 0 {
            self.place[s][i] = i as u8;
        }
        let at = self.touch(s, i);
        self.tags[s][0] = row as u32 + 1;
        self.data[at..at + BYTES].copy_from_slice(b);
    }
}

struct Rows {
    /// Rows of the table.
    at: [u64; ROWS],
    /// Heads whose rows come from the disk.
    miss: u16,
    data: [AtomicU8; ROWS * BYTES],
    left: AtomicU32,
}

#[derive(Default)]
struct Queue {
    rows: VecDeque<(Arc<Rows>, u8)>,
    stop: bool,
    error: Option<String>,
}

#[derive(Default)]
struct Shared {
    q: Mutex<Queue>,
    work: Condvar,
    done: Condvar,
}

pub(crate) struct Ngrams {
    shared: Arc<Shared>,
    threads: Vec<JoinHandle<()>>,
    wanted: HashMap<Gram, Arc<Rows>>,
    mult: [u64; 3],
    offset: [u64; ROWS],
    size: [u64; ROWS],
    eos: u32,
    cache: Cache,
    /// Rows that were needed, the ones among them that had to be read, and how long the engine waited for those.
    pub used: u64,
    pub read: u64,
    pub waited: std::time::Duration,
}

fn numbers<const N: usize>(g: &Gguf, key: &str) -> Result<[u64; N]> {
    let v = g.arr(key).ok_or(format!("{key} is missing"))?;
    let v: Vec<u64> = v.iter().filter_map(|v| match v { Value::U64(v) => Some(*v), Value::I64(v) => u64::try_from(*v).ok(), _ => None }).collect();
    v.try_into().map_err(|v: Vec<u64>| format!("{key}: {} usable numbers, {N} expected", v.len()))
}

impl Ngrams {
    pub fn new(g: &Gguf) -> Result<Ngrams> {
        let t = g.tensor(gguf::NGRAMS)?;
        let (offset, size) = (numbers::<ROWS>(g, "qwen4exp.ple.head_offsets")?, numbers::<ROWS>(g, "qwen4exp.ple.head_vocab_sizes")?);
        if t.ty != Ty::Q8_0 || t.cols() != COLS || offset.iter().zip(&size).any(|(o, s)| *s == 0 || o + s > t.rows() as u64) {
            return Err(format!("{}: {:?} {:?} does not hold the rows that the header describes", t.name, t.ty, t.dims));
        }
        let (path, start) = g.place(t);
        if t.rows() >= u32::MAX as usize {
            return Err(format!("{}: {} rows are too many", t.name, t.rows()));
        }
        let shared = Arc::new(Shared::default());
        let threads = (0..THREADS)
            .map(|_| {
                // each its own: Windows does one read of an open file after the other
                let (f, s) = (open(path)?, shared.clone());
                std::thread::Builder::new().name("n-grams".into()).stack_size(128 << 10).spawn(move || serve(&f, start, &s)).map_err(|e| format!("starting a reader: {e}"))
            })
            .collect::<Result<_>>()?;
        let eos = g.u("qwen4exp.ple.eos_token_id").ok_or("qwen4exp.ple.eos_token_id is missing")? as u32;
        Ok(Ngrams { shared, threads, wanted: HashMap::new(), mult: numbers(g, "qwen4exp.ple.layer_multipliers")?, offset, size, eos, cache: Cache::new(), used: 0, read: 0, waited: Default::default() })
    }

    /// What stands before the first token.
    pub fn nothing(&self) -> Gram {
        [self.eos; 3]
    }

    /// The gram of every token of `tokens`, which follow `last`.
    pub fn grams(&self, mut last: Gram, tokens: &[u32]) -> Vec<Gram> {
        tokens
            .iter()
            .map(|&t| {
                // nothing is remembered across the end of a text
                last = [t, last[0], if last[0] == self.eos { self.eos } else { last[1] }];
                last
            })
            .collect()
    }

    /// The table row of every head for one gram.
    fn rows(&self, g: &Gram) -> [u64; ROWS] {
        let two = (g[0] as u64).wrapping_mul(self.mult[0]) ^ (g[1] as u64).wrapping_mul(self.mult[1]);
        let three = two ^ (g[2] as u64).wrapping_mul(self.mult[2]);
        std::array::from_fn(|h| if h < 8 { two } else { three } % self.size[h] + self.offset[h])
    }

    /// Starts reading what these tokens need.
    pub fn request(&mut self, grams: &[Gram]) {
        let mut new = vec![];
        for g in grams {
            if !self.wanted.contains_key(g) {
                let mut r = Rows { at: self.rows(g), miss: 0, data: [const { AtomicU8::new(0) }; ROWS * BYTES], left: AtomicU32::new(0) };
                for i in 0..ROWS {
                    match self.cache.get(r.at[i]) {
                        Some(b) => b.iter().zip(&r.data[i * BYTES..]).for_each(|(b, d)| d.store(*b, Relaxed)),
                        None => r.miss |= 1 << i,
                    }
                }
                r.left = AtomicU32::new(r.miss.count_ones());
                self.used += ROWS as u64;
                self.read += r.miss.count_ones() as u64;
                let r = Arc::new(r);
                self.wanted.insert(*g, r.clone());
                if r.miss != 0 {
                    new.push(r);
                }
            }
        }
        if !new.is_empty() {
            let mut q = self.shared.q.lock().unwrap();
            for r in new {
                q.rows.extend((0..ROWS as u8).filter(|i| r.miss >> i & 1 == 1).map(|i| (r.clone(), i)));
            }
            drop(q);
            self.shared.work.notify_all();
        }
    }

    /// Waits for the rows of these tokens and writes them as floats, ROWS * COLS per token.
    pub fn collect(&mut self, grams: &[Gram], out: &mut [f32]) -> Result<()> {
        self.request(grams);
        for (g, o) in grams.iter().zip(out.as_chunks_mut::<{ ROWS * COLS }>().0) {
            let r = &self.wanted[g];
            if r.left.load(Acquire) > 0 {
                let t = std::time::Instant::now();
                let mut q = self.shared.q.lock().unwrap();
                while r.left.load(Acquire) > 0 && q.error.is_none() {
                    q = self.shared.done.wait(q).unwrap();
                }
                if let Some(e) = &q.error {
                    return Err(format!("reading the n-gram table: {e}"));
                }
                self.waited += t.elapsed();
            }
            let mut b = [0u8; ROWS * BYTES];
            b.iter_mut().zip(&r.data).for_each(|(b, d)| *b = d.load(Relaxed));
            for i in (0..ROWS).filter(|i| r.miss >> i & 1 == 1) {
                self.cache.put(r.at[i], &b[i * BYTES..(i + 1) * BYTES]);
            }
            gguf::quant::dequantize(Ty::Q8_0, &b, o);
        }
        grams.iter().for_each(|g| drop(self.wanted.remove(g)));
        Ok(())
    }

    /// Forgets requests that nobody will collect.
    pub fn clear(&mut self) {
        self.shared.q.lock().unwrap().rows.clear();
        self.wanted.clear();
    }
}

/// What a direct read needs: an aligned buffer. A row may lie across the border of two pages.
#[repr(align(4096))]
struct Pages([u8; 2 * PAGE]);

impl Pages {
    fn new() -> Box<Pages> {
        Box::new(Pages([0; 2 * PAGE]))
    }
}

fn open(path: &Path) -> Result<File> {
    let direct = host::sys::open_direct(path).ok();
    // not every file system can do that
    let f = match direct.filter(|f| host::sys::read_exact_at(f, &mut Pages::new().0[..PAGE], 0).is_ok()) {
        Some(f) => f,
        None => File::open(path).map_err(|e| format!("{}: {e}", path.display()))?,
    };
    // without this the kernel reads the neighbourhood of every row too
    host::sys::expect_random(&f);
    Ok(f)
}

fn serve(f: &File, start: u64, s: &Shared) {
    let mut p = Pages::new();
    loop {
        let (r, i) = {
            let mut q = s.q.lock().unwrap();
            loop {
                if q.stop {
                    return;
                }
                if let Some(r) = q.rows.pop_front() {
                    break r;
                }
                q = s.work.wait(q).unwrap();
            }
        };
        let i = i as usize;
        let at = start + r.at[i] * BYTES as u64;
        let skip = at as usize % PAGE;
        // the file may end inside of the last page
        let n = host::sys::read_at(f, &mut p.0[..(skip + BYTES).next_multiple_of(PAGE)], at - skip as u64);
        if let Err(e) = n.and_then(|n| if n >= skip + BYTES { Ok(()) } else { Err(std::io::Error::other("the file is too short")) }) {
            s.q.lock().unwrap().error = Some(e.to_string());
            s.done.notify_all();
            return;
        }
        p.0[skip..skip + BYTES].iter().zip(&r.data[i * BYTES..]).for_each(|(b, d)| d.store(*b, Relaxed));
        if r.left.fetch_sub(1, AcqRel) == 1 {
            // taking the lock makes sure that a waiting engine is really asleep
            drop(s.q.lock().unwrap());
            s.done.notify_all();
        }
    }
}

impl Drop for Ngrams {
    fn drop(&mut self) {
        self.shared.q.lock().unwrap().stop = true;
        self.shared.work.notify_all();
        self.threads.drain(..).for_each(|t| drop(t.join()));
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Every row that the cache knows has its own bytes, and the newest ones are known.
    #[test]
    fn cache_keeps_the_newest() {
        let mut c = Cache::new();
        let bytes = |r: u64| std::array::from_fn::<u8, BYTES, _>(|i| (r.wrapping_mul(31) >> (i % 5 * 8)) as u8 ^ i as u8);
        let n = (SETS * WAYS) as u64;
        let row = |i: u64| i * 7919 % 160_000_000;
        for i in 0..3 * n {
            c.put(row(i), &bytes(row(i)));
        }
        let mut known = 0;
        for i in 0..3 * n {
            if let Some(b) = c.get(row(i)) {
                assert!(b == bytes(row(i)), "row {}", row(i));
                known += 1;
            }
        }
        assert!(known > n * 9 / 10, "{known} of {n}");
        assert!((3 * n - 1000..3 * n).all(|i| c.get(row(i)).is_some()));
    }
}
