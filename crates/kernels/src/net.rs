//! The kernels of `engine::net`. They have cubins of their own, so that the other engine loads none of them.
use crate::{GROUPS, TILE, UNITS};
use cuda::{Func, Module, Result};
pub use gguf::Curve;
use gguf::Ty;
use gguf::quant::{MORE, QUANTS};
use std::collections::HashMap;

/// The dense products of one format, for 1, 2, 4 and 8 tokens and for long batches.
pub struct Mm {
    few: [Func; 4],
    pub long: Func,
}

impl Mm {
    /// The kernel for `t` tokens of a step of writing, and how many token groups it needs.
    pub fn few(&self, t: usize) -> (&Func, u32) {
        match t {
            1 => (&self.few[0], 1),
            2 => (&self.few[1], 1),
            3 | 4 => (&self.few[2], 1),
            _ => (&self.few[3], t.div_ceil(8) as u32),
        }
    }
}

/// How `Mm::long` is cut in this format: (tiles of a warp, tokens of a block).
fn long_shape(ty: Ty) -> (usize, usize) {
    match ty {
        // a longer look into the codebook than at the activations: one row, or the second would wait for its own look
        Ty::Iq2Xs | Ty::Iq2S | Ty::Iq2Xxs | Ty::Iq1M | Ty::Iq3Xxs | Ty::Iq3S => (1, 8),
        // these need more registers
        Ty::Q3K => (2, 6),
        Ty::Q6K => (2, 7),
        _ => (2, 8),
    }
}

/// The grid of `Mm::long` for `t` tokens.
pub fn long_grid(ty: Ty, rows: usize, t: usize) -> [u32; 3] {
    let (tiles, tokens) = long_shape(ty);
    [t.div_ceil(tokens) as u32, rows.div_ceil(tiles * 8 * TILE) as u32, 1]
}

/// How `Mm::few` is cut: (blocks, log2 of the warps that share the columns of a tile).
pub fn grid(rows: usize, cols: usize) -> (u32, i32) {
    let (tiles, nb) = (rows.div_ceil(TILE), cols / 256);
    let ls = (0..3).find(|&l| (tiles << l) >= 56 * 8 || nb < 2 << l).unwrap_or(3);
    ((tiles << ls).div_ceil(8) as u32, ls)
}

/// How queries share a read of the past, when `ratio` heads have the same keys and there are `t` tokens: (index into
/// `Heads::tile`, neighbouring tokens, neighbouring heads). `kinds`: how many kernels there are.
pub fn share(ratio: usize, t: usize, kinds: usize) -> (usize, usize, usize) {
    let z = (0..kinds - 1).find(|z| ratio * t <= 4 << z || ratio <= 4 << z && t == 1).unwrap_or(kinds - 1);
    // more heads than queries of the widest kernel would need several reads anyway
    let per = (1..=ratio.min(4 << z)).rev().find(|p| ratio.is_multiple_of(*p)).unwrap();
    (z, (4 << z) / per, per)
}

/// Attention for heads of one size.
pub struct Heads {
    /// Bytes of a channel of a key, of a query and of a value in memory: 1, 1 and 1, or 2, 4 and 1 or 2.
    pub wide: (usize, usize, usize),
    pub q: Func,
    pub kv: Func,
    /// For 4, 8 and 16 queries that share a read.
    pub tile: Vec<Func>,
    pub merge: Func,
}

/// The experts of one format: for few tokens by a table of addresses, for long batches in groups of the sizes in `GROUPS`.
pub struct Moe {
    pub up: Func,
    pub down: Func,
    pub up_n: Vec<Func>,
    pub down_n: Vec<Func>,
}

/// How `Moe::up` is cut: (blocks, log2 of the warps that share a tile).
pub fn up_grid(ff: usize, gate: bool) -> (u32, i32) {
    ((ff / TILE * 2 / if gate { 4 } else { 8 }) as u32, 1)
}

/// The same for `up_n` and `down_n`: (blocks, tiles that a warp does one after another).
pub fn group_grid(ff: usize, cols: usize, gate: bool) -> ((u32, i32), (u32, i32)) {
    let (up, down) = (ff / TILE / if gate { 4 } else { 8 }, cols / TILE / 8);
    let rounds = (1..=4).rev().find(|r| up % r == 0).unwrap();
    ((up as u32 / rounds as u32, rounds as i32), (down.div_ceil(4) as u32, 4))
}

/// What happens around the experts.
pub struct Route {
    pub router: Func,
    pub choose: Func,
    pub sum: Func,
    pub join: Func,
    pub table: Func,
}

/// The state-space layers of Mamba-2.
pub struct Ssm {
    pub conv: Func,
    pub keep: Func,
    pub scan: Func,
    pub groups: Func,
    /// Of Dory 2, between `keep` and `groups`.
    pub delta: Func,
}

pub struct Net {
    pub mm: HashMap<Ty, Mm>,
    /// By the channels, and what stays exact: 0 nothing, 1 keys and queries, 2 the values too. 576 channels: DeepSeek's latent rows.
    pub heads: HashMap<(usize, u8), Heads>,
    pub prep: Func,
    curves: [Func; 3],
    pub cap: Func,
    pub rows: Func,
    pub own: Func,
    pub add: Func,
    pub full: Func,
    pub round: Func,
    pub ssm: Ssm,
    pub moe: HashMap<Ty, Moe>,
    pub route: Route,
    _modules: Vec<Module>,
}

impl Net {
    pub fn load() -> Result<Net> {
        let mut m = HashMap::new();
        for (n, b) in UNITS.iter().filter(|u| u.0.starts_with("net")) {
            m.insert(*n, Module::load(b)?);
        }
        let f = |u: &str, n: String, t: u32| m[u].func(&n, t);
        let mut mm = HashMap::new();
        for ty in QUANTS.iter().chain(&MORE).copied().filter(|t| *t != Ty::Iq3W) {
            let g = ty.tag();
            let few = if MORE.contains(&ty) { "net_mm_0" } else if g.starts_with('q') { "net_mm_k" } else { "net_mm_i" };
            let long = if MORE.contains(&ty) || ty == Ty::Iq4Xs { "net_long_0" } else if g.starts_with('q') { "net_long_k" } else { "net_long_i" };
            let one = |n: usize| f(few, format!("net{n}_{g}"), 256);
            mm.insert(ty, Mm { few: [one(1)?, one(2)?, one(4)?, one(8)?], long: f(long, format!("net_long_{g}"), 256)? });
        }
        let mut moe = HashMap::new();
        for ty in QUANTS.iter().chain(&MORE).copied().filter(|t| *t != Ty::Iq3W) {
            let g = ty.tag();
            let unit = if MORE.contains(&ty) || ty == Ty::Q8_0 { "net_moe_0" } else if g.starts_with('q') { "net_moe_k" } else { "net_moe_i" };
            let one = |n: String| f(unit, n, 256);
            let all = |s: &str| GROUPS.map(|n| one(format!("net_{s}{n}_{g}"))).into_iter().collect::<Result<_>>();
            moe.insert(ty, Moe { up: one(format!("net_up_{g}"))?, down: one(format!("net_down_{g}"))?, up_n: all("up")?, down_n: all("down")? });
        }
        let r = |n: &str, t: u32| f("net_route", n.into(), t);
        let route = Route { router: r("net_router", 256)?, choose: r("net_route", 32)?, sum: r("net_sum", 256)?, join: r("net_join", 256)?, table: r("net_table", 256)? };
        let mut heads = HashMap::new();
        for (d, exact) in [(128, 0), (256, 0), (512, 0), (128, 1), (256, 1), (512, 1), (256, 2), (512, 2)] {
            let e = ["", "e", "f"][exact as usize];
            let one = |n: &str| f("net_attn", format!("net_{n}_{d}{e}"), d as u32);
            let tile = |g: usize| f("net_attn", format!("net_tile{g}_{d}{e}"), 256);
            heads.insert((d, exact), Heads { wide: [(1, 1, 1), (2, 4, 1), (2, 4, 2)][exact as usize], q: one("q")?, kv: one("kv")?, tile: [4, 8, 16].into_iter().filter(|&g| exact == 0 || g * d < 8192).map(tile).collect::<Result<_>>()?, merge: f("net_attn", format!("net_merge_{d}"), d as u32)? });
        }
        let one = |n: &str, t: u32| f("net_attn", n.into(), t);
        let tile = [4, 8].map(|g| one(&format!("net_tile{g}_576"), 256)).into_iter().collect::<Result<_>>()?;
        heads.insert((576, 0), Heads { wide: (1, 1, 1), q: one("net_q_576", 256)?, kv: one("net_kv_576", 288)?, tile, merge: one("net_merge_576", 256)? });
        let op = |n: &str| f("net", n.into(), 256);
        let ssm = |n: &str| f("net_ssm", n.into(), 256);
        Ok(Net { mm, heads, prep: op("net_prep")?, curves: [op("net_silu")?, op("net_gelu")?, op("net_relu2")?], cap: op("net_cap")?, rows: op("net_rows")?, own: op("net_own")?, add: op("net_add")?, full: op("net_full")?, round: op("net_round")?, ssm: Ssm { conv: ssm("net_conv")?, keep: ssm("net_conv_keep")?, scan: ssm("net_scan")?, groups: ssm("net_groups")?, delta: ssm("net_delta")? }, moe, route, _modules: m.into_values().collect() })
    }

    pub fn curve(&self, c: Curve) -> &Func {
        &self.curves[c as usize]
    }

    pub fn all(&self) -> Vec<&Func> {
        let mut v = vec![&self.prep, &self.cap, &self.rows, &self.own, &self.ssm.conv, &self.ssm.keep, &self.ssm.scan, &self.ssm.groups];
        v.extend(&self.curves);
        v.extend([&self.route.router, &self.route.choose, &self.route.sum, &self.route.join, &self.route.table, &self.add, &self.full, &self.round, &self.ssm.delta]);
        self.moe.values().for_each(|m| v.extend([&m.up, &m.down].into_iter().chain(&m.up_n).chain(&m.down_n)));
        self.mm.values().for_each(|m| v.extend(m.few.iter().chain([&m.long])));
        self.heads.values().for_each(|h| v.extend([&h.q, &h.kv, &h.merge].into_iter().chain(&h.tile)));
        v
    }
}
