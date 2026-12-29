//! What the server, the history of conversations and the tools need from an engine: `Engine` for Qwen, `net::Net` for the others.
use crate::{Config, Engine, Footprint, Gguf, How, Mark, Options, Plan, Profile, Result, Stats};
use cuda::{Gpu, Ptr};
use std::path::Path;

/// The few things about a model that everybody asks for.
#[derive(Clone, Debug)]
pub struct About {
    pub moe: bool,
    pub q4: bool,
    /// The model has a prediction layer.
    pub mtp: bool,
    pub layers: usize,
    pub vocab: usize,
    pub train_ctx: usize,
}

impl From<&Config> for About {
    fn from(c: &Config) -> About {
        About { moe: c.moe, q4: c.q4, mtp: c.mtp, layers: c.layers, vocab: c.vocab, train_ctx: c.train_ctx }
    }
}

pub trait Model {
    fn about(&self) -> About;
    fn gguf(&self) -> &Gguf;
    fn foot(&self) -> Footprint;
    fn gpu(&self) -> &Gpu;
    fn stats(&mut self) -> &mut Stats;
    fn profile(&mut self) -> &mut Option<Profile>;
    /// How answers are written, for people.
    fn way(&self) -> &'static str;
    /// Tokens that end an answer, and how long it may get.
    fn ends(&mut self, ends: Vec<u32>);
    fn most(&mut self, most: usize);
    /// For measurements that have to repeat: no guesses, nothing moves unless `moving`.
    fn steady(&mut self, moving: bool);

    /// Tokens in the context, how many the conversation may have, and how many the caches hold.
    fn len(&self) -> usize;
    fn is_empty(&self) -> bool {
        self.len() == 0
    }
    fn room(&self) -> usize;
    fn ctx(&self) -> usize;

    fn reset(&mut self) -> Result<()>;
    fn forward_before(&mut self, tokens: &[u32], next: &[u32]) -> Result<&[f32]>;
    fn forward(&mut self, tokens: &[u32]) -> Result<&[f32]> {
        self.forward_before(tokens, &[])
    }
    fn forward_all(&mut self, tokens: &[u32]) -> Result<Vec<f32>>;
    fn logits(&self) -> &[f32];
    fn generate(&mut self, t: u32, pick: &mut dyn FnMut(&[f32]) -> u32, out: &mut Vec<u32>) -> Result<()>;

    fn checkpoint(&mut self) -> Result<Mark>;
    fn rewind(&mut self, m: &Mark) -> Result<()>;
    /// The conversation can be cut after its first `pos` tokens without a mark, or after any number of them.
    fn goes_back(&self, _pos: Option<usize>) -> bool {
        false
    }
    fn go_back(&mut self, _pos: usize) -> Result<()> {
        Err("this engine needs a mark to go back".into())
    }
    /// Bytes of a mark made now.
    fn mark_bytes(&self) -> usize;
    /// The attention caches of the first `pos` tokens: (address, bytes).
    fn rows(&self, pos: usize) -> Vec<(Ptr, usize)>;
    /// The caches got another conversation from outside, `seen`; `rewind` to its end follows.
    fn replaced(&mut self, seen: &[u32]);
    /// Row where the conversation starts, for engines that can keep another one before it.
    fn base(&self) -> usize {
        0
    }
    fn set_base(&mut self, _: usize) {}
    fn can_step_aside(&self) -> bool {
        false
    }
    fn step_aside(&mut self, _: usize, _: usize) -> Result<()> {
        Err("this engine keeps one conversation".into())
    }
    fn slide(&mut self) -> Result<()> {
        Ok(())
    }

    fn latency(&self) -> Result<f64>;
    fn save_usage(&self) -> Result<()> {
        Ok(())
    }
    fn rows_read(&self) -> (u64, u64, std::time::Duration) {
        Default::default()
    }
    fn traded(&self) -> u64 {
        0
    }
}

impl Model for Engine {
    fn about(&self) -> About {
        (&self.cfg).into()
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
        How::name(&self.how)
    }
    fn ends(&mut self, ends: Vec<u32>) {
        self.ends = ends;
    }
    fn most(&mut self, most: usize) {
        self.most = most;
    }
    fn steady(&mut self, moving: bool) {
        (self.adapt, self.speculate) = (moving, false);
    }
    fn len(&self) -> usize {
        Engine::len(self)
    }
    fn room(&self) -> usize {
        Engine::room(self)
    }
    fn ctx(&self) -> usize {
        self.ctx
    }
    fn reset(&mut self) -> Result<()> {
        Engine::reset(self)
    }
    fn forward_before(&mut self, tokens: &[u32], next: &[u32]) -> Result<&[f32]> {
        Engine::forward_before(self, tokens, next)
    }
    fn forward_all(&mut self, tokens: &[u32]) -> Result<Vec<f32>> {
        Engine::forward_all(self, tokens)
    }
    fn logits(&self) -> &[f32] {
        Engine::logits(self)
    }
    fn generate(&mut self, t: u32, pick: &mut dyn FnMut(&[f32]) -> u32, out: &mut Vec<u32>) -> Result<()> {
        Engine::generate(self, t, pick, out)
    }
    fn checkpoint(&mut self) -> Result<Mark> {
        Engine::checkpoint(self)
    }
    fn rewind(&mut self, m: &Mark) -> Result<()> {
        Engine::rewind(self, m)
    }
    fn mark_bytes(&self) -> usize {
        self.pieces(false).iter().map(|p| p.1).sum()
    }
    fn rows(&self, pos: usize) -> Vec<(Ptr, usize)> {
        Engine::rows(self, pos)
    }
    fn replaced(&mut self, seen: &[u32]) {
        self.text.set(seen);
    }
    fn base(&self) -> usize {
        self.base
    }
    fn set_base(&mut self, base: usize) {
        self.base = base;
    }
    fn can_step_aside(&self) -> bool {
        true
    }
    fn step_aside(&mut self, base: usize, n: usize) -> Result<()> {
        Engine::step_aside(self, base, n)
    }
    fn slide(&mut self) -> Result<()> {
        Engine::slide(self)
    }
    fn latency(&self) -> Result<f64> {
        Engine::latency(self)
    }
    fn save_usage(&self) -> Result<()> {
        Engine::save_usage(self)
    }
    fn rows_read(&self) -> (u64, u64, std::time::Duration) {
        Engine::rows_read(self)
    }
    fn traded(&self) -> u64 {
        Engine::traded(self)
    }
}

/// The file is none of the Qwen models that `Engine` was written for.
pub fn is_net(path: &Path) -> Result<bool> {
    Ok(Gguf::open(path)?.s("general.architecture").is_some_and(|a| crate::net::ARCHS.contains(&a)))
}

/// A context of 0 is chosen here: 32768 tokens for Qwen. The other models lose little with twice as much, because their caches are small or
/// grow only when they are used, and a coding agent spends 14,000 tokens on its own instructions.
fn chosen(opt: &Options, net: bool) -> Options {
    Options { ctx: if opt.ctx > 0 { opt.ctx } else if net { 65536 } else { 32768 }, ..opt.clone() }
}

/// Loads a model with the engine for its architecture.
pub fn load(path: &Path, opt: &Options) -> Result<Box<dyn Model + Send>> {
    let net = is_net(path)?;
    let opt = &chosen(opt, net);
    Ok(if net { Box::new(crate::net::Net::load(path, opt)?) } else { Box::new(Engine::load(path, opt)?) })
}

/// What `load` would do with so much free VRAM and RAM.
pub fn plan(path: &Path, opt: &Options, vram: usize, ram: usize) -> Result<Plan> {
    let net = is_net(path)?;
    let opt = &chosen(opt, net);
    if net { crate::net::Net::plan(path, opt, vram, ram) } else { Engine::plan(path, opt, vram, ram) }
}
