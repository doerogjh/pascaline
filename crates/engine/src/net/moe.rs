//! Layers whose feed forward is a choice of experts. As many as fit are in VRAM, the others in RAM: there the CPU computes them while the
//! GPU works on the rest, or in a long batch they visit VRAM. While text is written the needed ones trade places with those that are not.
use super::*;
use crate::exchange::{Area, Exchange};
use crate::{Kind, Porch, VISIT, VISITORS, groups};
use kernels::{FEW, Group};
use memory::Place;
use std::cell::Cell;
use std::path::PathBuf;

/// The experts of one layer.
#[derive(Clone)]
pub(super) struct Experts {
    /// Which of the layers with experts this is.
    pub at: usize,
    /// F32, [experts][np]. The weights of the norm before it are multiplied in.
    pub router: Ptr,
    /// Takes part in the choice only, or 0; factor of every expert, or 0.
    pub bias: Ptr,
    pub scale: Ptr,
    pub kind: Kind,
    /// A dense part that runs next to them on the same input.
    pub beside: Option<Feed>,
    /// Gemma: the norms before the experts, after the dense part and after the experts.
    pub apart: Option<[Ptr; 3]>,
}

/// Offsets in pinned memory.
pub(super) struct Post {
    pub m: Pinned,
    pub ids: usize,
    pub wt: usize,
    /// Inputs written by the GPU and results written by the CPU, [BATCH][np].
    pub x: usize,
    pub y: usize,
    /// The groups of experts and tokens, then one byte per lookup.
    pub plan: usize,
}

/// Buffers in VRAM.
#[derive(Clone, Copy, Default)]
pub(super) struct Bench {
    /// The state divided by its size, [BATCH][np].
    pub plain: Ptr,
    /// Input of the experts if it differs from that of the dense part.
    pub act: Act,
    pub hidden: Act,
    pub logits: Ptr,
    pub ids: Ptr,
    pub wt: Ptr,
    pub plan: Ptr,
    pub y: Ptr,
}

/// Everything about the experts that belongs to no single layer.
pub(super) struct Moe {
    /// Rounded up to whole blocks.
    pub ff: usize,
    pub vram: Ptr,
    pub table: Ptr,
    pub ram: Ram,
    pub places: Vec<Vec<Place>>,
    pub uses: Vec<Vec<f32>>,
    pub path: PathBuf,
    pub exchange: Option<Exchange>,
    pub adapt: bool,
    /// Tokens since the last look at the exchange.
    pub aged: usize,
    pub pool: cpu::Pool,
    pub scratch: cpu::Scratch,
    pub porch: Porch,
    pub routed: Event,
    pub b: Bench,
    pub post: Post,
}

/// Bytes of `Bench::plan` and where the second part starts, for `most` lookups in a batch.
pub(super) fn plan_bytes(most: usize) -> (usize, usize) {
    (most * size_of::<Group>() + most, most * size_of::<Group>())
}

pub(super) fn porch(gpu: &Gpu, half: usize) -> Result<Porch> {
    let two = || -> Result<[Event; 2]> { Ok([Event::new(false)?, Event::new(false)?]) };
    Ok(Porch { m: Pinned::new(2 * half)?, turn: Cell::new(false), sent: two()?, used: two()?, road: cuda::Stream::new(gpu)? })
}

impl Net {
    /// Looks after the trades between RAM and VRAM. Only while the GPU has nothing to do.
    pub(super) fn trade(&mut self, start: bool) -> Result<()> {
        let Some(m) = &mut self.moe else { return Ok(()) };
        let Some(x) = &mut m.exchange else { return Ok(()) };
        let a = Area { gpu: &self.gpu, set: &self.k.route.table, table: m.table, vram: m.vram, at: &mut m.places };
        x.go_on(a, std::mem::take(&mut m.aged), start && m.adapt, || ())
    }

    /// A feed forward with experts. What it owes to the state is in `Work::y`, or also in the two other places that it returns.
    pub(super) fn experts(&mut self, l: usize, i: usize, t: usize) -> Result<(Ptr, Ptr)> {
        let Op::Experts(b) = &self.halves[i].op else { unreachable!() };
        let (s, m) = (self.spec.experts.as_ref().unwrap(), self.moe.as_ref().unwrap());
        let (g, k, w, v, p) = (&self.gpu, &self.k, &self.w, &m.b, &m.post);
        let (n, np, ff, per, tt) = (self.spec.n as i32, self.np as i32, m.ff as i32, s.per as i32, t as u32);
        let host = |at: usize| p.m.dev + at as u64;
        let act = if let Some([norm, ..]) = b.apart {
            let a = v.act;
            launch!(g, &k.prep, [tt, 1, 1], w.x, 0u64, 0u64, 0u64, 0u64, norm, 0u64, 0u64, host(p.x), a.q, a.s, a.m, n, np, np, 1f32, 1f32, self.spec.eps, 0f32, 1i32)?;
            a
        } else {
            w.act
        };
        launch!(g, &k.route.router, [s.count.div_ceil(8) as u32, tt.div_ceil(8), 1], b.router, v.plain, v.logits, s.count as i32, np, t as i32)?;
        launch!(g, &k.route.choose, [tt, 1, 1], v.logits, b.bias, b.scale, v.ids, v.wt, host(p.ids), host(p.wt), s.count as i32, per, s.way as i32, s.factor)?;
        m.routed.record()?;
        let mut alone = vec![true; s.count];
        if t <= FEW {
            let (f, h) = (&k.moe[&b.kind.ty], v.hidden);
            let table = m.table + (b.at * s.count * 8) as u64;
            let (blocks, ls) = kernels::net::up_grid(m.ff, b.kind.gate);
            launch!(g, &f.up, [blocks, tt * per as u32, 1], table, v.ids, act.q, act.s, act.m, h.q, h.s, h.m, ff, np, ls, per, self.spec.curve as i32)?;
            launch!(g, &k.moe[&b.kind.down].down, [np as u32 / 32, tt, 1], table, v.ids, v.wt, h.q, h.s, h.m, v.y, ff, np, b.kind.start(self.np * m.ff), per)?;
        } else {
            self.grouped(b, act, t, &mut alone)?;
        }
        if let Some(f) = &b.beside {
            self.feed_forward(f, t)?;
        }
        let at = b.at;
        let (kind, apart) = (b.kind, b.apart);
        let extra = self.misses(at, t, kind, &alone)?;
        let y = self.moe.as_ref().unwrap().b.y;
        let Op::Experts(b) = &self.halves[i].op else { unreachable!() };
        if let Some([_, one, two]) = apart {
            launch!(self.gpu, &self.k.route.join, [tt, 1, 1], self.w.y, y, extra, one, two, n, np, self.spec.eps)?;
            return Ok((0, 0));
        }
        debug_assert_eq!(self.halves[i].layer, l);
        if b.beside.is_none() {
            self.gpu.copy(self.w.y, y, t * self.np * 4)?;
            return Ok((0, extra));
        }
        Ok((y, extra))
    }

    /// The chosen experts of a long batch. Each one's weights are read once for up to 8 tokens; those in RAM that several tokens chose visit
    /// the GPU. `alone` tells afterwards which ones are left to the CPU.
    fn grouped(&self, b: &Experts, act: Act, t: usize, alone: &mut [bool]) -> Result<()> {
        let (s, m) = (self.spec.experts.as_ref().unwrap(), self.moe.as_ref().unwrap());
        let (g, k, w, v, p, h) = (&self.gpu, &self.k, &self.w, &m.b, &m.post, m.b.hidden);
        let (np, ff, per, kind) = (self.np, m.ff, s.per, b.kind);
        // the lists of what to compute depend on the router
        m.routed.wait()?;
        let most = BATCH * per;
        let behind = plan_bytes(most).1;
        let ids = unsafe { p.m.slice::<u8>(p.ids, t * per) };
        let (list, here) = unsafe { (p.m.slice_mut::<Group>(p.plan, most), p.m.slice_mut::<u8>(p.plan + behind, t * per)) };
        let mut of = vec![vec![]; s.count];
        for (i, &e) in ids.iter().enumerate() {
            of[e as usize].push(i as u16);
        }
        let at = &m.places[b.at];
        let ram = |e: usize| if let Place::Ram(o) = at[e] { Some(m.ram.at(o)) } else { None };
        let mut guests: Vec<usize> = (0..s.count).filter(|&e| of[e].len() >= VISIT && ram(e).is_some()).collect();
        guests.sort_by_key(|&e| std::cmp::Reverse(of[e].len()));
        (0..s.count).for_each(|e| alone[e] = ram(e).is_some() && !guests.contains(&e));
        for (h, &e) in here.iter_mut().zip(ids) {
            *h = !alone[e as usize] as u8;
        }
        g.write_async(v.plan + behind as u64, &p.m, p.plan + behind, t * per)?;

        let mut used = 0;
        let ((ub, ur), (db, dr)) = kernels::net::group_grid(ff, np, kind.gate);
        // queues the experts at the given addresses
        let mut queue = |lists: Vec<(Ptr, &[u16])>| -> Result<()> {
            let sizes = groups(lists, &mut list[used..]);
            let (from, count) = (used * size_of::<Group>(), sizes.iter().map(|s| s.1 as usize).sum::<usize>());
            g.write_async(v.plan + from as u64, &p.m, p.plan + from, count * size_of::<Group>())?;
            used += count;
            let some = || sizes.iter().enumerate().filter(|(_, s)| s.1 > 0).map(|(z, s)| (z, v.plan + from as u64 + s.0, s.1));
            for (z, p, c) in some() {
                launch!(g, &k.moe[&kind.ty].up_n[z], [ub, c, 1], p, act.q, act.s, act.m, h.q, h.s, h.m, ff as i32, np as i32, ur, per as i32, self.spec.curve as i32)?;
            }
            for (z, p, c) in some() {
                launch!(g, &k.moe[&kind.down].down_n[z], [db, c, 1], p, h.q, h.s, h.m, w.a, ff as i32, np as i32, kind.start(np * ff), dr)?;
            }
            Ok(())
        };
        queue((0..s.count).filter(|&e| !of[e].is_empty()).filter_map(|e| if let Place::Vram(o) = at[e] { Some((m.vram + o as u64, &of[e][..])) } else { None }).collect())?;
        let bytes = kind.bytes(np * ff);
        let porch = &m.porch;
        let room = porch.m.bytes / 2;
        for c in guests.chunks((room / bytes).clamp(1, VISITORS)) {
            let half = porch.turn.get();
            porch.turn.set(!half);
            let (slot, sent, used) = (|i: usize| half as usize * room + i * bytes, &porch.sent[half as usize], &porch.used[half as usize]);
            // the copies of two rounds ago have to be done with this half
            sent.wait()?;
            let pairs: Vec<_> = c.iter().enumerate().map(|(i, &e)| (ram(e).unwrap() as *const u8, porch.m.ptr::<u8>(slot(i)))).collect();
            unsafe { cpu::copy_out(&m.pool, &pairs, bytes) };
            // no attention runs now, so its scratch memory is free
            porch.road.after(used)?;
            porch.road.write(w.part + slot(0) as u64, &porch.m, slot(0), c.len() * bytes)?;
            porch.road.record(sent)?;
            g.after(sent)?;
            queue(c.iter().enumerate().map(|(i, &e)| (w.part + slot(i) as u64, &of[e][..])).collect())?;
            used.record()?;
        }
        launch!(g, &k.route.sum, [np as u32 / 256, t as u32, 1], w.a, v.wt, v.plan + behind as u64, v.y, np as i32, per as i32)?;
        Ok(())
    }

    /// Computes the chosen experts that live in RAM and for which `alone` is set. Returns where the GPU finds their sum, or 0 if there were none.
    fn misses(&mut self, l: usize, t: usize, kind: Kind, alone: &[bool]) -> Result<Ptr> {
        let (np, per) = (self.np, self.spec.experts.as_ref().unwrap().per);
        let m = self.moe.as_mut().unwrap();
        m.routed.wait()?;
        let (ids, wt) = unsafe { (m.post.m.slice::<u8>(m.post.ids, t * per), m.post.m.slice::<f32>(m.post.wt, t * per)) };
        let mut jobs = vec![];
        let mut missed = 0;
        for (i, (&e, &weight)) in ids.iter().zip(wt).enumerate() {
            m.uses[l][e as usize] += 1.0;
            let place = m.places[l][e as usize];
            if let Some(x) = &mut m.exchange {
                x.used(l, e as usize, matches!(place, Place::Ram(_)), t - 1 - i / per);
            }
            if let Place::Ram(o) = place {
                missed += 1;
                if alone[e as usize] {
                    jobs.push(cpu::Job { ty: kind.ty, down: kind.down, blob: m.ram.at(o), token: i / per, weight });
                }
            }
        }
        self.stats.lookups += ids.len() as u64;
        self.stats.visits += missed - jobs.len() as u64;
        if jobs.is_empty() {
            return Ok(0);
        }
        let t0 = std::time::Instant::now();
        let (x, y) = unsafe { (m.post.m.slice::<f32>(m.post.x, t * np), m.post.m.slice_mut::<f32>(m.post.y, t * np)) };
        y.fill(0.0);
        cpu::experts(&m.pool, &mut m.scratch, &mut jobs, x, y, cpu::Shape { n: np, ff: m.ff, curve: self.spec.curve });
        self.stats.misses += jobs.len() as u64;
        self.stats.cpu_ms += t0.elapsed().as_secs_f64() * 1e3;
        Ok(m.post.m.dev + m.post.y as u64)
    }
}
