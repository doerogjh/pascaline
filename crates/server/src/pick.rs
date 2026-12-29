//! Chooses the next token: sampling, grammars, and where the reasoning ends.
use crate::circles::Circles;
use crate::grammar::{Grammar, Matcher};
use crate::speech::{self, Speech};
use gguf::Gguf;
use gguf::tokenizer::Tokenizer;
use std::collections::{HashMap, VecDeque};
use std::sync::Arc;

#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Sampling {
    pub temperature: f32,
    /// 0: no limit.
    pub top_k: usize,
    pub top_p: f32,
    pub min_p: f32,
    pub repeat: f32,
    pub presence: f32,
    pub frequency: f32,
    pub seed: Option<u64>,
}

impl Sampling {
    /// What the model file recommends, or else what its authors do on its page. At 1.0 most of these models lose the thread.
    pub fn of(g: &Gguf) -> Sampling {
        let f = |k: &str| g.f(&format!("general.sampling.{k}")).map(|v| v as f32);
        let name = g.s("general.name").unwrap_or("").to_lowercase();
        let (temp, top_p, min_p) = match g.s("general.architecture").unwrap_or("") {
            "llama" if name.contains("muse") => (0.8, 0.95, 0.025),
            "llama" => (0.6, 0.9, 0.0),
            "mistral3" if name.contains("devstral") => (0.15, 0.95, 0.0),
            "mistral3" => (0.1, 0.95, 0.0),
            "qwen2" | "qwen3" | "nemotron_h" => (0.6, 0.95, 0.0),
            "deepseek2" => (0.3, 0.95, 0.0),
            _ => (1.0, 0.95, 0.0),
        };
        Sampling {
            temperature: f("temp").unwrap_or(temp),
            top_k: g.u("general.sampling.top_k").unwrap_or(20) as usize,
            top_p: f("top_p").unwrap_or(top_p),
            min_p: f("min_p").unwrap_or(min_p),
            repeat: 1.0,
            presence: 0.0,
            frequency: 0.0,
            seed: None,
        }
    }
}

/// What the answer has to look like.
#[derive(Clone, Default)]
pub struct Rules {
    /// The whole answer, after the reasoning.
    pub answer: Option<Arc<Grammar>>,
    /// What follows the marker of a call. Without it the model cannot call anything.
    pub call: Option<Arc<Grammar>>,
    /// The answer is a call.
    pub must_call: bool,
    /// Nothing follows the first call.
    pub one_call: bool,
    /// Most tokens of reasoning.
    pub budget: usize,
}

enum Mode {
    Think,
    Free,
    Answer(Matcher),
    Call(Matcher),
    /// Only the end may follow.
    Over,
}

pub struct Picker {
    tok: Arc<Tokenizer>,
    set: Sampling,
    rules: Rules,
    mode: Mode,
    /// Tokens that come next whatever the model says.
    forced: VecDeque<u32>,
    gap: Vec<u32>,
    speech: &'static Speech,
    /// The markers that are one token. The others are looked for in `said`, the end of the text so far.
    think_end: Option<u32>,
    call_start: Option<u32>,
    said: Vec<u8>,
    /// Nothing but spaces so far in the answer.
    fresh: bool,
    /// The tokens of `NEVER`.
    never: Vec<u32>,
    thought: usize,
    circles: Circles,
    /// Why the reasoning or the answer was ended from outside.
    pub cut: Option<&'static str>,
    counts: HashMap<u32, u32>,
    random: u64,
}

/// How the reasoning ends when it has to. The models know this sentence from their training, and go on with the answer.
const ENOUGH: &str = "\n\nConsidering the limited time by the user, I have to give the solution based on the thinking directly now.";
const LONG: &str = "the reasoning reached its budget and was ended";
const ROUND: &str = "the reasoning went in circles and was ended";
const ENDLESS: &str = "the answer repeated itself endlessly and was cut off";

/// Control tokens of Llama 3 that no answer may have: the first begins calls of functions that nobody here has, the others belong to the frame
/// of a turn. The 8B model sometimes begins a call with one.
const NEVER: [&str; 4] = ["<|python_tag|>", "<|start_header_id|>", "<|end_header_id|>", "<|begin_of_text|>"];

/// Tokens a grammar looks at before it searches the whole vocabulary.
const NEAR: usize = 256;
/// Tokens that sampling without `top_k` considers.
const MOST: usize = 4096;

host::twice! {
    /// The `n` largest logits, best first.
    fn top(l: &[f32], n: usize) -> Vec<(f32, u32)> {
        let mut v: Vec<(f32, u32)> = Vec::with_capacity(4 * n + 64);
        let mut least = f32::MIN;
        let order = |a: &(f32, u32), b: &(f32, u32)| b.0.total_cmp(&a.0).then(a.1.cmp(&b.1));
        for (i, c) in l.chunks(64).enumerate() {
            // most blocks hold nothing of interest, and this comparison vectorizes
            if !c.iter().fold(false, |a, &x| a | (x > least)) {
                continue;
            }
            v.extend(c.iter().enumerate().filter(|x| *x.1 > least).map(|(j, &x)| (x, (i * 64 + j) as u32)));
            if v.len() >= 4 * n {
                v.select_nth_unstable_by(n - 1, order);
                v.truncate(n);
                least = v.iter().fold(f32::MAX, |m, x| m.min(x.0));
            }
        }
        v.sort_unstable_by(order);
        v.truncate(n);
        v
    }
}

/// Where `m` ends in `said` followed by `piece`, counted from the beginning of `piece`.
fn ends(said: &[u8], piece: &[u8], m: &str) -> Option<usize> {
    let m = m.as_bytes();
    let from = said.len().saturating_sub(m.len() - 1);
    let all: Vec<u8> = said[from..].iter().chain(piece).copied().collect();
    let p = all.windows(m.len()).position(|w| w == m)?;
    Some(p + m.len() - (said.len() - from))
}

impl Picker {
    pub fn new(speech: &'static Speech, tok: Arc<Tokenizer>, set: Sampling, rules: Rules, thinking: bool, gap: Vec<u32>) -> Picker {
        let seed = set.seed.unwrap_or_else(|| std::time::SystemTime::now().duration_since(std::time::UNIX_EPOCH).map_or(1, |d| d.as_nanos() as u64));
        let mut p = Picker {
            think_end: speech.think.and_then(|t| tok.id_of(t.1)),
            call_start: speech.calls.as_ref().and_then(|c| tok.id_of(c.open)),
            never: NEVER.iter().filter_map(|t| tok.id_of(t)).collect(),
            said: vec![],
            fresh: true,
            speech,
            tok,
            set,
            rules,
            mode: if thinking { Mode::Think } else { Mode::Free },
            forced: VecDeque::new(),
            gap,
            thought: 0,
            circles: Circles::default(),
            cut: None,
            counts: HashMap::new(),
            random: seed.wrapping_mul(0x9E37_79B9_7F4A_7C15) | 1,
        };
        if !thinking {
            p.begin(false);
        }
        p
    }

    /// The reasoning is over.
    fn begin(&mut self, gap: bool) {
        self.mode = Mode::Free;
        self.said.clear();
        if self.rules.must_call || self.rules.answer.is_some() {
            if gap {
                self.forced.extend(&self.gap);
            }
            let to = |s: &'static str| if self.speech.parts { s } else { "" };
            if self.rules.must_call {
                let open = self.speech.calls.as_ref().map_or("", |c| c.open);
                self.forced.extend(self.tok.encode(&format!("{}{open}", to(speech::TO_TOOL)), true));
            } else {
                self.forced.extend(self.tok.encode(to(speech::TO_USER), true));
                if self.forced.is_empty() {
                    self.mode = Mode::Answer(Matcher::new(self.rules.answer.clone().unwrap()));
                }
            }
        }
    }

    /// With this token the marker of a call is complete: how much of it belongs to what follows.
    fn calls(&self, t: u32) -> Option<usize> {
        let c = self.speech.calls.as_ref()?;
        let piece = &self.tok.tokens[t as usize];
        if self.call_start.is_some() {
            return (Some(t) == self.call_start).then_some(piece.len());
        }
        let end = ends(&self.said, piece, c.open)?;
        let begun = self.said.iter().chain(piece).skip_while(|b| b.is_ascii_whitespace()).take(c.open.len()).copied().eq(c.open.bytes());
        (!c.alone || self.fresh && begun).then_some(end)
    }

    fn allowed(&mut self, t: u32) -> bool {
        let i = t as usize;
        let end = self.tok.eot.contains(&t);
        if !end && (self.tok.barred.get(i).copied().unwrap_or(true) || self.tok.tokens[i].is_empty()) {
            return false;
        }
        match &mut self.mode {
            Mode::Think => true,
            Mode::Free if end => true,
            Mode::Free => {
                if self.never.contains(&t) {
                    return false;
                }
                match (self.calls(t), &self.rules.call) {
                    (None, _) => true,
                    // a marker of plain letters stays text
                    (Some(_), None) => self.call_start.is_none(),
                    (Some(n), Some(g)) => {
                        let rest = &self.tok.tokens[i][n..];
                        rest.is_empty() || {
                            let mut m = Matcher::new(g.clone());
                            m.after(m.at, rest).is_some()
                        }
                    }
                }
            }
            Mode::Answer(m) if end => m.complete(),
            Mode::Call(_) if end => false,
            Mode::Answer(m) | Mode::Call(m) => m.after(m.at, &self.tok.tokens[i]).is_some(),
            Mode::Over => end,
        }
    }

    fn advance(&mut self, t: u32) {
        match &mut self.mode {
            Mode::Think => {
                self.thought += 1;
                let over = match (self.think_end, self.speech.think) {
                    (None, Some((_, close))) => {
                        let piece = &self.tok.tokens[t as usize];
                        let over = ends(&self.said, piece, close).is_some();
                        self.said.extend(piece);
                        over
                    }
                    (e, _) => Some(t) == e,
                };
                if over {
                    self.circles = Circles::default();
                    self.begin(true);
                } else if self.cut.is_none() {
                    self.circles.push(t);
                    let round = self.circles.exact(3, 96) || self.circles.stale();
                    if round || self.thought >= self.rules.budget {
                        self.cut = Some(if round { ROUND } else { LONG });
                        self.forced.extend(self.tok.encode(ENOUGH, false));
                        if !self.gap.is_empty() {
                            self.forced.extend(self.tok.encode("\n", false));
                        }
                        self.forced.extend(self.tok.encode(self.speech.think.map_or("", |t| t.1), true));
                    }
                }
            }
            Mode::Free => {
                let piece = self.tok.tokens.get(t as usize).map_or(&[][..], |p| p);
                if let Some(n) = self.calls(t).filter(|_| !self.tok.eot.contains(&t)) {
                    if let Some(g) = &self.rules.call {
                        let mut m = Matcher::new(g.clone());
                        if let Some(s) = m.after(m.at, &piece[n..]) {
                            m.at = s;
                        }
                        self.mode = Mode::Call(m);
                    }
                } else if let (true, false, Some(g)) = (self.forced.is_empty(), self.rules.must_call, &self.rules.answer) {
                    self.mode = Mode::Answer(Matcher::new(g.clone()));
                }
                if self.call_start.is_none() {
                    self.said.extend(piece);
                    // the marker of a call that may only come first is short
                    self.fresh &= self.said.len() < 32;
                    let n = self.said.len().saturating_sub(64);
                    self.said.drain(..n);
                }
            }
            Mode::Answer(m) | Mode::Call(m) => {
                if let Some(s) = self.tok.tokens.get(t as usize).and_then(|b| m.after(m.at, b)) {
                    m.at = s;
                }
                let over = m.finished();
                if over && matches!(self.mode, Mode::Call(_)) {
                    let alone = self.speech.calls.as_ref().is_some_and(|c| c.alone);
                    self.mode = if self.rules.one_call || alone { Mode::Over } else { Mode::Free };
                    self.said.clear();
                }
            }
            Mode::Over => {}
        }
        // an answer may repeat itself for good reasons, a table of zeros for one, so here it takes much more
        if !matches!(self.mode, Mode::Think | Mode::Over) && !self.endless() {
            self.circles.push(t);
            if self.circles.exact(6, 600) {
                self.cut = Some(ENDLESS);
                self.forced.clear();
                self.forced.push_back(self.tok.eos);
            }
        }
        if self.set.presence != 0.0 || self.set.frequency != 0.0 || self.set.repeat != 1.0 {
            *self.counts.entry(t).or_insert(0) += 1;
        }
    }

    /// The answer was cut off because it repeated itself.
    pub fn endless(&self) -> bool {
        self.cut == Some(ENDLESS)
    }
    pub fn budget(&self) -> usize {
        self.rules.budget
    }
    pub fn sampling(&self) -> Sampling {
        self.set
    }

    pub fn pick(&mut self, logits: &[f32]) -> u32 {
        if self.wants_call(logits) {
            let open = self.speech.calls.as_ref().map_or("", |c| c.open);
            self.forced.extend(self.tok.encode(open, true));
        }
        let t = match self.forced.pop_front() {
            Some(t) => t,
            None => self.choose(logits),
        };
        self.advance(t);
        t
    }

    /// Llama 3.1 often begins a call with `<|python_tag|>`, which its template leaves out when the call is read again. It gets the beginning of a
    /// call instead: with the tag only forbidden, it would begin with something else or say nothing.
    fn wants_call(&self, logits: &[f32]) -> bool {
        let begins = self.fresh && self.said.is_empty() && self.forced.is_empty() && matches!(self.mode, Mode::Free) && self.rules.call.is_some();
        begins && self.speech.calls.as_ref().is_some_and(|c| c.alone) && self.tok.id_of(NEVER[0]) == Some(engine::argmax(logits) as u32)
    }

    fn choose(&mut self, logits: &[f32]) -> u32 {
        let s = self.set;
        let held = matches!(self.mode, Mode::Answer(_) | Mode::Call(_) | Mode::Over);
        let copy;
        let mut logits = logits;
        if !self.counts.is_empty() {
            let mut l = logits.to_vec();
            for (&t, &n) in &self.counts {
                let v = &mut l[t as usize];
                *v = if *v > 0.0 { *v / s.repeat } else { *v * s.repeat } - s.presence - s.frequency * n as f32;
            }
            copy = l;
            logits = &copy;
        }
        let greedy = s.temperature <= 0.0 || s.top_k == 1;
        if greedy && !held {
            let t = engine::argmax(logits) as u32;
            if self.allowed(t) {
                return t;
            }
        }
        let k = if greedy { 1 } else if s.top_k == 0 { MOST } else { s.top_k.min(MOST) };
        // what is not allowed must not take the place of something else
        let mut v = top(logits, if held { k.max(NEAR) } else { k + 8 });
        v.retain(|c| self.allowed(c.1));
        if v.is_empty() {
            v = logits.iter().enumerate().map(|(i, &l)| (l, i as u32)).collect();
            v.retain(|c| self.allowed(c.1));
            v.sort_unstable_by(|a, b| b.0.total_cmp(&a.0));
        }
        v.truncate(k);
        let Some(best) = v.first().copied() else {
            // a grammar that nothing in the vocabulary continues
            self.mode = Mode::Over;
            return self.tok.eos;
        };
        if greedy {
            return best.1;
        }
        let mut p: Vec<f64> = v.iter().map(|c| ((c.0 - best.0) as f64 / s.temperature as f64).exp()).collect();
        let sum: f64 = p.iter().sum();
        let mut kept = 0.0;
        for i in 0..p.len() {
            if i > 0 && (kept >= s.top_p as f64 * sum || p[i] < s.min_p as f64) {
                p.truncate(i);
                break;
            }
            kept += p[i];
        }
        self.random ^= self.random << 13;
        self.random ^= self.random >> 7;
        self.random ^= self.random << 17;
        let mut x = (self.random >> 11) as f64 / (1u64 << 53) as f64 * kept;
        for (c, p) in v.iter().zip(&p) {
            x -= p;
            if x < 0.0 {
                return c.1;
            }
        }
        v[p.len() - 1].1
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn top_finds_the_best() {
        let mut x = 1u64;
        let l: Vec<f32> = (0..248320)
            .map(|_| {
                x = x.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
                (x >> 40) as f32
            })
            .collect();
        let mut all: Vec<(f32, u32)> = l.iter().enumerate().map(|(i, &v)| (v, i as u32)).collect();
        all.sort_by(|a, b| b.0.total_cmp(&a.0).then(a.1.cmp(&b.1)));
        let t = std::time::Instant::now();
        let got = top(&l, 28);
        println!("{} us", t.elapsed().as_micros());
        assert!(got == all[..28] && top(&l, 4096) == all[..4096]);
    }
}
