//! Dense models that do not fit into VRAM. A part of every feed forward is cut into chunks of hidden values that live in RAM. VRAM that the
//! cache does not need yet holds copies of them: those the GPU computes, the others the CPU at the same time, or in a long batch they visit
//! VRAM. So a short conversation runs almost at full speed, and a long one takes the room from the copies piece by piece.
use super::*;
use crate::{Kind, Porch};
use kernels::FEW;

pub(super) struct Chunk {
    /// Where it is in RAM.
    pub ram: usize,
    /// Its place in VRAM, or 0 if there can never be one, and whether it is there now.
    pub vram: Ptr,
    pub here: bool,
}

pub(super) struct Wing {
    /// Hidden values of a chunk.
    pub unit: usize,
    /// For every half of a layer: the formats and its chunks, by their index.
    pub of: Vec<Option<(Kind, Vec<usize>)>>,
    /// Those with a place in VRAM come first, from the highest address down.
    pub chunks: Vec<Chunk>,
    /// Bytes of every chunk.
    pub size: Vec<usize>,
    pub ram: Ram,
    /// The cache that grows towards the chunks: its index.
    pub cache: usize,
    /// The conversation became shorter, so there may be room for more chunks.
    pub stale: bool,
    pub pool: cpu::Pool,
    pub scratch: cpu::Scratch,
    pub porch: Porch,
    /// Pinned: input and results of the CPU, [FEW][np].
    pub post: Pinned,
    pub ready: Event,
    /// Results of one chunk, [BATCH][np].
    pub y: Ptr,
}

/// Tokens that a new conversation may grow before the first chunk has to leave again.
const AHEAD: usize = 1024;

impl Wing {
    /// Bytes of `post` before the results.
    pub fn input(np: usize) -> usize {
        FEW * np * 4
    }
    /// Is a chunk of half `i` only in RAM?
    pub fn far(&self, i: usize) -> bool {
        self.of[i].as_ref().is_some_and(|(_, of)| of.iter().any(|&c| !self.chunks[c].here))
    }
}

impl Net {
    /// Before a batch that ends at `end`: chunks where the cache is about to grow lose their place, and if the conversation became shorter
    /// chunks come back.
    pub(super) fn make_room(&mut self, end: usize) -> Result<()> {
        let Some(w) = &mut self.wing else { return Ok(()) };
        let c = &self.caches[w.cache];
        let edge = |end: usize| c.p + (end.div_ceil(BLOCK).min(c.ring) * c.block) as u64;
        let used = edge(end);
        // the queue keeps the order: work that still reads a chunk is done before the cache is written there
        w.chunks.iter_mut().filter(|c| c.vram < used).for_each(|c| c.here = false);
        if !std::mem::take(&mut w.stale) {
            return Ok(());
        }
        let used = edge(end + AHEAD);
        for (c, &n) in w.chunks.iter_mut().zip(&w.size).filter(|(c, _)| !c.here && c.vram >= used) {
            self.gpu.write(c.vram, unsafe { std::slice::from_raw_parts(w.ram.at(c.ram) as *const u8, n) })?;
            c.here = true;
        }
        Ok(())
    }

    /// The cache was filled from outside with `n` tokens, which may have hit chunks that were there.
    pub(super) fn overwritten(&mut self, n: usize) {
        if let Some(w) = &mut self.wing {
            let c = &self.caches[w.cache];
            let used = c.p + (n.div_ceil(BLOCK).min(c.ring) * c.block) as u64;
            w.chunks.iter_mut().filter(|c| c.vram < used).for_each(|c| c.here = false);
            w.stale = true;
        }
    }

    /// Does the CPU take part in half `i` for `t` tokens? Then its input has to go to RAM.
    pub(super) fn wing_input(&self, i: usize, t: usize) -> Ptr {
        let Some(w) = &self.wing else { return 0 };
        if w.far(i) && t <= FEW { w.post.dev } else { 0 }
    }

    /// The chunks of half `i`, after its main part was queued. Returns where the results of the CPU are, or 0.
    pub(super) fn wing(&mut self, i: usize, t: usize) -> Result<Ptr> {
        let Some(mut wing) = self.wing.take() else { return Ok(0) };
        let r = self.wing_of(&mut wing, i, t);
        self.wing = Some(wing);
        r
    }

    fn wing_of(&mut self, w: &mut Wing, i: usize, t: usize) -> Result<Ptr> {
        let Some((kind, of)) = &w.of[i] else { return Ok(0) };
        let (g, np, bytes) = (&self.gpu, self.np, kind.bytes(self.np * w.unit));
        for &c in of.iter().filter(|&&c| w.chunks[c].here) {
            self.chunk(w, *kind, w.chunks[c].vram, t)?;
        }
        let far: Vec<*mut u8> = of.iter().map(|&c| &w.chunks[c]).filter(|c| !c.here).map(|c| w.ram.at(c.ram)).collect();
        if far.is_empty() {
            return Ok(0);
        }
        if t > FEW {
            let room = w.porch.m.bytes / 2;
            // the chunks go where attention works. It is done when the input of this half is there, and the next one comes after `used`
            w.porch.road.after(&w.ready)?;
            for c in far.chunks(room / bytes) {
                let half = w.porch.turn.get();
                w.porch.turn.set(!half);
                let (slot, sent, used) = (|i: usize| half as usize * room + i * bytes, &w.porch.sent[half as usize], &w.porch.used[half as usize]);
                sent.wait()?;
                let pairs: Vec<_> = c.iter().enumerate().map(|(i, &p)| (p as *const u8, w.porch.m.ptr::<u8>(slot(i)))).collect();
                unsafe { cpu::copy_out(&w.pool, &pairs, bytes) };
                w.porch.road.after(used)?;
                w.porch.road.write(self.w.part + slot(0) as u64, &w.porch.m, slot(0), c.len() * bytes)?;
                w.porch.road.record(sent)?;
                g.after(sent)?;
                (0..c.len()).try_for_each(|i| self.chunk(w, *kind, self.w.part + slot(i) as u64, t))?;
                used.record()?;
            }
            return Ok(0);
        }
        w.ready.wait()?;
        let t0 = std::time::Instant::now();
        let behind = Wing::input(np);
        let (x, y) = unsafe { (w.post.slice::<f32>(0, t * np), w.post.slice_mut::<f32>(behind, t * np)) };
        y.fill(0.0);
        let mut jobs: Vec<cpu::Job> = far.iter().flat_map(|&p| (0..t).map(move |token| (p, token))).map(|(p, token)| cpu::Job { ty: kind.ty, down: kind.down, blob: p, token, weight: 1.0 }).collect();
        cpu::experts(&w.pool, &mut w.scratch, &mut jobs, x, y, cpu::Shape { n: np, ff: w.unit, curve: self.spec.curve });
        self.stats.misses += far.len() as u64;
        self.stats.cpu_ms += t0.elapsed().as_secs_f64() * 1e3;
        Ok(w.post.dev + behind as u64)
    }

    /// Adds the results of one chunk at `p` to those of the main part.
    fn chunk(&self, w: &Wing, kind: Kind, p: Ptr, t: usize) -> Result<()> {
        let (np, u, h) = (self.np, w.unit, self.w.mid);
        let rows = u * (1 + kind.gate as usize);
        self.mm(&Mat { p, ty: kind.ty, rows, cols: np }, self.w.act, self.w.a, rows, t)?;
        launch!(self.gpu, self.k.curve(self.spec.curve), [u as u32 / 256, t as u32, 1], self.w.a, if kind.gate { u as i32 } else { 0 }, rows as i32, h.q, h.s, h.m, u as i32, u as i32)?;
        self.mm(&Mat { p: p + kind.start(np * u) as u64 * 4, ty: kind.down, rows: np, cols: u }, h, w.y, np, t)?;
        launch!(self.gpu, &self.k.add, [(t * np).div_ceil(1024) as u32, 1, 1], self.w.y, w.y, (t * np) as i32)
    }
}
