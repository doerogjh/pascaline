//! Lets a conversation go on without reading it again.
//!
//! Attention caches can go back to any length, recurrent states cannot. Clients send the whole conversation every time and
//! often change its end (reasoning is left out of older answers), so the recurrent states are kept as they were at a few
//! places where the next request probably still agrees. A conversation that another one replaces is kept in RAM. If there is
//! too little, it stays in VRAM as long as the other one fits into the rows of the attention caches after it.
use crate::ngram::Gram;
use kernels::{KEPT, MOST};
use cuda::launch;
use crate::{Engine, Mixer, Model, RING, Result, STATE, WINDOW};
use cuda::Ptr;
use std::collections::VecDeque;
use std::sync::Arc;

/// The recurrent part of a conversation after its first `pos` tokens.
pub struct Mark {
    pos: usize,
    first: usize,
    last: Gram,
    data: Vec<u8>,
}

impl Mark {
    /// For an engine without recurrent states: `data` is what its caches may lose.
    pub(crate) fn at(pos: usize, data: Vec<u8>) -> Mark {
        Mark { pos, first: 0, last: Default::default(), data }
    }
    pub(crate) fn pos(&self) -> usize {
        self.pos
    }
    pub(crate) fn data(&self) -> &[u8] {
        &self.data
    }
}

/// Bytes of one row of a convolution window. Three rows are the past of the next token.
const ROW: usize = KEPT * 4;

impl Engine {
    /// Tokens in the context.
    pub fn len(&self) -> usize {
        self.pos
    }
    pub fn is_empty(&self) -> bool {
        self.pos == 0
    }
    /// Tokens that the present conversation may have.
    pub fn room(&self) -> usize {
        self.ctx - self.base
    }

    /// The next conversation starts at row `base`, with a copy of the first `n` tokens of the present one.
    pub(crate) fn step_aside(&mut self, base: usize, n: usize) -> Result<()> {
        self.gpu.sync()?;
        let from = self.rows(n);
        self.base = base;
        from.into_iter().zip(self.rows(n)).filter(|((_, bytes), _)| *bytes > 0).try_for_each(|((s, bytes), (d, _))| self.gpu.copy(d, s, bytes))
    }

    /// Moves the conversation to the first row of the caches. What was there is lost.
    pub(crate) fn slide(&mut self) -> Result<()> {
        self.gpu.sync()?;
        let from = self.rows(self.pos);
        self.base = 0;
        for ((s, n), (d, _)) in from.into_iter().zip(self.rows(self.pos)) {
            // pieces as long as the way they move do not overlap
            for at in (0..n).step_by((s - d).max(1) as usize) {
                self.gpu.copy(d + at as u64, s + at as u64, (n - at).min((s - d) as usize))?;
            }
        }
        self.gpu.sync()
    }

    /// Where the pieces of the recurrent state are now, or where they are after a rewind.
    pub(crate) fn pieces(&self, canonical: bool) -> Vec<(Ptr, usize)> {
        let (phase, side) = if canonical { (false, false) } else { (self.phase, self.side) };
        let mut v = vec![];
        for l in &self.layers[..self.cfg.layers] {
            if let Mixer::Gdn { window, state, .. } = &l.mixer {
                let past = *window + if phase { (WINDOW * 4) as u64 } else { 0 } + (MOST * ROW) as u64;
                v.push((past, 3 * ROW));
                v.push((*state + if side { (STATE * 4) as u64 } else { 0 }, STATE * 4));
            }
        }
        for l in &self.layers {
            if let Mixer::Full { index: Some(i), .. } = &l.mixer {
                v.push((i.ring, kernels::INDEX_RING * 128 * 4));
            }
        }
        if let Some(m) = &self.memory {
            v.push((m.ring, RING * 8192 * 4));
        }
        if let Some(m) = &self.mtp {
            v.push((m.last, self.hidden_row() as usize));
        }
        v
    }

    /// The used part of the attention caches: (address, bytes) of the first `pos` rows.
    pub(crate) fn rows(&self, pos: usize) -> Vec<(Ptr, usize)> {
        let mut v = vec![];
        for l in &self.layers {
            if let Mixer::Full { kc, ks, vc, vs, index, .. } = &l.mixer {
                v.extend(index.as_ref().map(|i| (i.keys + (self.base / 4 * 256) as u64, pos / 4 * 256)));
                for (p, row) in [(kc, 256), (ks, 16), (vc, 256), (vs, 16)] {
                    v.extend((0..self.cfg.kv_heads).map(|h| (*p + ((h * self.ctx + self.base) * row) as u64, pos * row)));
                }
            }
        }
        v
    }

    /// After wrong guesses: brings the recurrent state to the last right token now instead of with the next batch.
    fn repeat_right(&mut self) -> Result<()> {
        if self.replay == 0 {
            return Ok(());
        }
        let (k, w) = (&self.k, &self.w);
        for l in &self.layers[..self.cfg.layers] {
            if let Mixer::Gdn { dt, a, conv, norm, window, state, .. } = &l.mixer {
                let (one, two) = (*window, *window + (WINDOW * 4) as u64);
                let (past, next) = if self.phase { (two, one) } else { (one, two) };
                let now = *state + if self.side { (STATE * 4) as u64 } else { 0 };
                launch!(
                    self.gpu, if self.cfg.q4 { &k.gdn_step4 } else { &k.gdn_step }, [32, 1, 1], w.a, past + (self.window_row * ROW) as u64, next, *conv, *dt, *a, *norm,
                    now, now, 0u64, w.act.q, w.act.s, w.act.m, 0i32, self.replay as i32, self.cfg.eps
                )?;
            }
        }
        (self.phase, self.replay, self.window_row) = (!self.phase, 0, MOST);
        Ok(())
    }

    pub fn checkpoint(&mut self) -> Result<Mark> {
        // the prediction layer catches up, so that its input is in the usual place
        self.settle()?;
        self.repeat_right()?;
        self.gpu.sync()?;
        let pieces = self.pieces(false);
        let mut data = vec![0u8; pieces.iter().map(|p| p.1).sum()];
        let mut rest = &mut data[..];
        for (p, n) in pieces {
            let (now, later) = rest.split_at_mut(n);
            self.gpu.read(now, p)?;
            rest = later;
        }
        Ok(Mark { pos: self.pos, first: self.first, last: self.last, data })
    }

    /// Goes back to a mark of the same conversation: the caches must still hold its first `m.pos` tokens.
    pub fn rewind(&mut self, m: &Mark) -> Result<()> {
        if let Some(m) = &mut self.memory {
            m.rows.clear();
        }
        let mut rest = &m.data[..];
        for (p, n) in self.pieces(true) {
            let (now, later) = rest.split_at(n);
            self.gpu.write(p, now)?;
            rest = later;
        }
        (self.phase, self.side, self.replay, self.window_row) = (false, false, 0, MOST);
        self.owed.clear();
        (self.pos, self.fed, self.first, self.last) = (m.pos, m.pos, m.first, m.last);
        if let Some(p) = &self.mtp {
            self.hidden = p.last;
        }
        Ok(())
    }
}

/// Bytes of all replaced conversations together, whatever else runs on the PC.
const PARKED: usize = 768 << 20;
/// And the most if there is much RAM. An agent with helpers goes back and forth between its conversations, and one of 20,000 tokens of a
/// model with many states takes more than `PARKED`: each was read again from the beginning, a minute or more every time.
const PARKED_MOST: usize = 3 << 30;
/// RAM that stays free besides the usual reserve before more than `PARKED` is used.
const SPACE: usize = 1 << 30;
/// Shorter conversations are read again faster than anyone notices.
const WORTH: usize = 1024;
/// Marks in RAM, 67 MB each.
const MARKS: usize = 4;
/// A conversation starts behind another one only if it has room for this many tokens more than its prompt.
const SPARE: usize = 1024;

/// A replaced conversation. Its last mark is its end.
struct Parked {
    seen: Vec<u32>,
    marks: Vec<Arc<Mark>>,
    /// The attention caches, in the order of `Engine::rows`.
    rows: Vec<u8>,
    /// There is too little RAM to keep it for long: only until the next request tells which conversation goes on.
    loan: bool,
}

/// A conversation that waits while another one runs.
pub struct Paused(Parked);

impl Parked {
    fn bytes(&self) -> usize {
        self.rows.len() + self.marks.iter().map(|m| m.data.len()).sum::<usize>()
    }
}

/// The conversation in the engine and the ones it replaced, newest first.
#[derive(Default)]
pub struct History {
    /// The tokens in the engine's context.
    seen: Vec<u32>,
    marks: Vec<Arc<Mark>>,
    /// What is in the engine was also copied to RAM.
    copied: bool,
    parked: VecDeque<Parked>,
    /// The conversation in the first rows of the caches while the present one uses those after it. Its `rows` are empty.
    below: Option<Parked>,
    /// Keep replaced conversations in VRAM whatever the RAM has room for, for tests.
    pub tight: bool,
    /// As if the RAM had room for a copy only for a while, for tests.
    pub short: bool,
    /// Tokens of a replaced conversation that could not be kept: too little RAM.
    pub lost: usize,
}

fn common(a: &[u32], b: &[u32]) -> usize {
    a.iter().zip(b).take_while(|(a, b)| a == b).count()
}

impl History {
    /// Brings the engine to the end of `tokens` and returns how many of them did not have to be read. The logits of the last
    /// token follow from `Engine::logits`. `cuts`: positions where a later request may branch off, ascending.
    pub fn prompt(&mut self, e: &mut dyn Model, tokens: &[u32], cuts: &[usize]) -> Result<usize> {
        let from = self.open(e, tokens)?;
        let mut at = from;
        for &cut in cuts.iter().filter(|&&p| p > from && p < tokens.len()) {
            self.read(e, &tokens[at..], cut - at, true)?;
            at = cut;
        }
        self.read(e, &tokens[at..], tokens.len() - at, false)?;
        Ok(from)
    }

    /// Finds the conversation that `tokens` go on with and returns how many of them the engine knows now. The rest is for `read`.
    pub fn open(&mut self, e: &mut dyn Model, tokens: &[u32]) -> Result<usize> {
        // the last token always runs, its logits are the answer
        let most = tokens.len().checked_sub(1).ok_or("no tokens to run")?;
        // what the engine can reach by itself
        let free = e.goes_back(None);
        let reach = |seen: &[u32], marks: &[Arc<Mark>]| {
            let c = common(seen, tokens).min(most);
            if c == seen.len() || free { c } else { marks.iter().map(|m| m.pos).filter(|&p| p <= c).max().unwrap_or(0) }
        };
        let mut here = reach(&self.seen, &self.marks);
        // the next turn of a conversation agrees with all of its marks, another conversation does not
        let c = common(&self.seen, tokens).min(most);
        if self.seen.len() == e.len() && e.goes_back(Some(c)) {
            here = c;
        }
        let other = self.marks.last().map_or(c < self.seen.len(), |m| m.pos > c) && here + WORTH < self.seen.len();
        let below = self.below.as_ref().map_or(0, |p| reach(&p.seen, &p.marks));
        // this request tells which conversation goes on: the borrowed RAM of all others is given back
        let of = |p: &Parked| reach(&p.seen, &p.marks);
        let most_known = self.parked.iter().map(&of).max().unwrap_or(0);
        self.parked.retain(|p| !p.loan || of(p) == most_known && most_known > here + WORTH);
        let better = (0..self.parked.len()).map(|i| (reach(&self.parked[i].seen, &self.parked[i].marks), i)).max_by_key(|p| p.0);
        if below > here + WORTH && better.is_none_or(|p| p.0 <= below) {
            let p = self.below.take().unwrap();
            self.park(e, false)?;
            e.set_base(0);
            self.fetch(e, p)?;
        } else if let Some((_, i)) = better.filter(|p| p.0 > here + WORTH) {
            let p = self.parked.remove(i).unwrap();
            self.leave(e, &[], tokens.len().max(p.seen.len()))?;
            self.fetch(e, p)?;
        } else if other {
            self.leave(e, tokens, tokens.len())?;
        }
        if tokens.len() + 2 > e.room() {
            self.widen(e)?;
        }
        let c = common(&self.seen, tokens).min(most);
        self.marks.retain(|m| m.pos <= c);
        // a parked conversation leaves nothing in `seen`, but the engine still holds it
        let from = if c == self.seen.len() && c == e.len() {
            c
        } else if c > 0 && self.seen.len() == e.len() && e.goes_back(Some(c)) {
            e.go_back(c)?;
            c
        } else if let Some(m) = self.marks.last() {
            e.rewind(m)?;
            m.pos
        } else {
            e.reset()?;
            0
        };
        self.seen.truncate(from);
        Ok(from)
    }

    /// Gives the present conversation the whole context. False if it has it already.
    pub fn widen(&mut self, e: &mut dyn Model) -> Result<bool> {
        let Some(p) = self.below.take() else { return Ok(false) };
        self.lost = p.seen.len();
        e.slide()?;
        Ok(true)
    }

    /// Makes room for another conversation, which has at least `need` tokens and starts with `next`.
    fn leave(&mut self, e: &mut dyn Model, next: &[u32], need: usize) -> Result<()> {
        let keep = !self.copied && self.seen.len() >= WORTH && self.seen.len() == e.len();
        let base = self.seen.len().next_multiple_of(4);
        if keep && self.below.is_none() && !self.fits(e) && base + need + SPARE <= e.ctx() && e.can_step_aside() && memory::ram_available() > memory::RAM_RESERVE / 2 {
            let end = Arc::new(e.checkpoint()?);
            // what both have in common, usually the system prompt, is copied
            let c = common(&self.seen, next);
            let marks: Vec<_> = self.marks.iter().filter(|m| m.pos <= c).cloned().collect();
            let same = marks.last().map_or(0, |m| m.pos);
            e.step_aside(base, same)?;
            let seen = self.seen[..same].to_vec();
            let mut p = Parked { seen: std::mem::replace(&mut self.seen, seen), marks: std::mem::replace(&mut self.marks, marks), rows: vec![], loan: false };
            p.marks.push(end);
            self.parked.retain(|o| common(&o.seen, &p.seen) < o.seen.len());
            self.below = Some(p);
            return Ok(());
        }
        // a request that branches off inside of this conversation, such as one for its summary, is over soon
        let branch = common(&self.seen, next) > self.marks.first().map_or(0, |m| m.pos) + WORTH;
        self.park(e, branch)?;
        if self.below.is_some() && e.base() + need + SPARE > e.ctx() {
            self.widen(e)?;
        }
        Ok(())
    }

    /// Bytes that all replaced conversations may take now.
    fn limit(&self) -> usize {
        let have: usize = self.parked.iter().map(|p| p.bytes()).sum();
        (have + memory::ram_available()).saturating_sub(memory::RAM_RESERVE + SPACE).clamp(PARKED, PARKED_MOST)
    }

    /// There is RAM for a copy of the conversation in the engine.
    fn fits(&self, e: &dyn Model) -> bool {
        !self.tight && !self.short && self.size(e) <= self.limit() && memory::ram_available() > self.more(e) + memory::RAM_RESERVE
    }

    /// Runs the first `n` of the tokens that are left. `mark`: a later request may branch off after them.
    pub fn read(&mut self, e: &mut dyn Model, left: &[u32], n: usize, mark: bool) -> Result<()> {
        self.copied = false;
        let (tokens, next) = left.split_at(n);
        e.forward_before(tokens, next)?;
        self.seen.extend(tokens);
        if mark {
            let m = e.checkpoint()?;
            if self.marks.len() == MARKS {
                // the first one, usually the end of the system prompt, serves new conversations too
                self.marks.remove(1);
            }
            self.marks.push(Arc::new(m));
        }
        Ok(())
    }

    /// Copies a conversation to RAM in the middle of an answer. Another one may then start from what they have in common.
    /// `None` if there is not enough RAM.
    pub fn suspend(&mut self, e: &mut dyn Model) -> Result<Option<Paused>> {
        if memory::ram_available() < self.more(e) + memory::RAM_RESERVE / 2 {
            return Ok(None);
        }
        let p = self.take(e)?;
        self.copied = true;
        Ok(Some(Paused(p)))
    }

    /// Goes on with a suspended conversation. The one in the engine is parked first.
    pub fn resume(&mut self, e: &mut dyn Model, p: Paused) -> Result<()> {
        self.park(e, true)?;
        self.widen(e)?;
        self.fetch(e, p.0)
    }

    /// Nobody uses the engine now. A conversation that had to leave although RAM is short waits for the next request, because only that
    /// tells which one goes on. `late`: that request did not come soon, or the RAM is needed now.
    pub fn settle(&mut self, late: bool) {
        if late || memory::ram_available() < memory::RAM_RESERVE / 2 {
            self.parked.retain(|p| !p.loan);
        }
    }

    /// Bytes of a copy.
    fn size(&self, e: &dyn Model) -> usize {
        self.marks.iter().map(|m| m.data.len()).sum::<usize>() + self.more(e)
    }

    /// Bytes that a copy takes from the RAM. The marks are there already, only the last one is missing.
    fn more(&self, e: &dyn Model) -> usize {
        e.mark_bytes() + e.rows(e.len()).iter().map(|r| r.1).sum::<usize>()
    }

    /// Copies the conversation in the engine to RAM.
    fn take(&mut self, e: &mut dyn Model) -> Result<Parked> {
        let end = e.checkpoint()?;
        let places = e.rows(end.pos);
        let mut marks = self.marks.clone();
        // a pause right at a mark: that one is still needed after its copy was used to go on
        let end = marks.last().filter(|m| m.pos == end.pos).cloned().unwrap_or_else(|| Arc::new(end));
        marks.push(end);
        let mut rows = vec![0; places.iter().map(|r| r.1).sum()];
        let mut rest = &mut rows[..];
        for (at, n) in places {
            let (now, later) = rest.split_at_mut(n);
            e.gpu().read(now, at)?;
            rest = later;
        }
        Ok(Parked { seen: self.seen.clone(), marks, rows, loan: false })
    }

    /// Tells what was generated since the last call. The engine may not have read the last tokens; the next call has to repeat those.
    pub fn answered(&mut self, e: &dyn Model, out: &[u32]) {
        self.copied = false;
        self.seen.extend(out);
        self.seen.truncate(e.len());
    }

    /// Tokens of the conversation that the engine has read.
    pub fn len(&self) -> usize {
        self.seen.len()
    }
    pub fn is_empty(&self) -> bool {
        self.seen.is_empty()
    }

    /// Forgets the conversation in the engine.
    pub fn clear(&mut self, e: &mut dyn Model) -> Result<()> {
        self.seen.clear();
        self.marks.clear();
        self.copied = false;
        self.below = None;
        e.set_base(0);
        e.reset()
    }

    /// Copies the conversation in the engine to RAM, if reading it again would take long. `loan`: even if there is too little RAM to
    /// keep it, as for the time that two requests take turns; the next request or `settle` ends that.
    fn park(&mut self, e: &mut dyn Model, loan: bool) -> Result<()> {
        if self.copied || self.seen.len() < WORTH || self.seen.len() != e.len() {
            return Ok(());
        }
        let size = self.size(e);
        let seen = &self.seen;
        // an earlier state of this conversation is of no use any more, then the oldest ones make room
        self.parked.retain(|o| common(&o.seen, seen) < o.seen.len());
        let limit = self.limit();
        while !self.parked.is_empty() && self.parked.iter().map(|p| p.bytes()).sum::<usize>() + size > limit {
            self.parked.pop_back();
        }
        let fits = self.fits(e);
        if fits || loan && !self.tight && size <= limit && memory::ram_available() > self.more(e) + memory::RAM_RESERVE / 2 {
            let mut p = self.take(e)?;
            p.loan = !fits;
            self.parked.push_front(p);
            self.copied = true;
        } else {
            self.lost = self.seen.len();
        }
        Ok(())
    }

    fn fetch(&mut self, e: &mut dyn Model, mut p: Parked) -> Result<()> {
        let mut rest = &p.rows[..];
        // without a copy they are still in their place
        for (at, n) in if rest.is_empty() { vec![] } else { e.rows(p.seen.len()) } {
            let (now, later) = rest.split_at(n);
            e.gpu().write(at, now)?;
            rest = later;
        }
        let end = p.marks.pop().unwrap();
        e.replaced(&p.seen);
        e.rewind(&end)?;
        (self.seen, self.marks, self.copied) = (p.seen, p.marks, false);
        Ok(())
    }

    /// Conversations that wait and the bytes of RAM they take.
    pub fn parked(&self) -> (usize, usize) {
        let all = || self.parked.iter().chain(&self.below);
        (all().count(), all().map(|p| p.bytes()).sum())
    }
}
