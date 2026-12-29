//! The compiled sm_61 kernels and a typed handle for each of them.
use cuda::{Func, Module, Result};
use gguf::Ty;
use gguf::quant::QUANTS;
use std::collections::HashMap;

include!(concat!(env!("OUT_DIR"), "/units.rs"));

/// Rows that are stored together, one per lane of a warp.
pub const TILE: usize = 32;

pub mod net;

host::twice! {
    /// Rearranges whole tiles of `rows` x `cols` weights from the file's order into the order of `cu/formats.cuh`.
    pub fn pack(ty: Ty, cols: usize, src: &[u8], dst: &mut [u8]) {
        let (nb, bytes) = (cols / 256, ty.row_bytes(256));
        let (row, words) = (nb * bytes, bytes / 4);
        assert!(src.len() == dst.len() && src.len().is_multiple_of(TILE * row), "only whole tiles can be packed");
        // byte offset in the file's block of every stored word, and of the FP16 value that is left over
        let q8;
        let (at, odd): (Vec<usize>, usize) = match ty {
            Ty::Iq2S | Ty::Iq2Xs | Ty::Iq2Xxs | Ty::Iq3Xxs | Ty::Iq3S => ((0..words).map(|w| 2 + 4 * w).collect(), 0),
            // IQ3_W too: whole words, then the FP16 factor
            _ => ((0..words).map(|w| 4 * w).collect(), 4 * words),
        };
        let src = if ty == Ty::Q8_0 {
            // eight times (scale, 32 bytes) becomes 8 x 32 bytes followed by the scales
            let mut v = vec![0u8; src.len()];
            for (s, d) in src.as_chunks::<272>().0.iter().zip(v.as_chunks_mut::<272>().0) {
                for b in 0..8 {
                    d[32 * b..32 * b + 32].copy_from_slice(&s[34 * b + 2..34 * b + 34]);
                    d[256 + 2 * b..258 + 2 * b].copy_from_slice(&s[34 * b..34 * b + 2]);
                }
            }
            q8 = v;
            &q8[..]
        } else if gguf::quant::MORE.contains(&ty) {
            q8 = joined(ty, src);
            &q8[..]
        } else {
            src
        };
        for (s, d) in src.chunks_exact(TILE * row).zip(dst.chunks_exact_mut(TILE * row)) {
            let (lines, odds) = d.split_at_mut(nb * words * 4 * TILE);
            for (r, s) in s.chunks_exact(row).enumerate() {
                for (b, s) in s.chunks_exact(bytes).enumerate() {
                    for (j, &a) in at.iter().enumerate() {
                        let o = ((b * words + j) * TILE + r) * 4;
                        lines[o..o + 4].copy_from_slice(&s[a..a + 4]);
                    }
                    if bytes % 4 == 2 {
                        let o = (b * TILE + r) * 2;
                        odds[o..o + 2].copy_from_slice(&s[odd..odd + 2]);
                    }
                }
            }
        }
    }
}

/// Blocks of 256 values made of the small blocks of these formats: first all values, then all scales.
fn joined(ty: Ty, src: &[u8]) -> Vec<u8> {
    let bytes = ty.row_bytes(256);
    let mut v = vec![0u8; src.len()];
    for (s, d) in src.chunks_exact(bytes).zip(v.chunks_exact_mut(bytes)) {
        match ty {
            Ty::Q2_0 => {
                // block b: value i goes to bits 2 b of byte i
                for (b, s) in s.as_chunks::<18>().0.iter().enumerate() {
                    for i in 0..64 {
                        d[i] |= (s[2 + i / 4] >> (2 * (i % 4)) & 3) << (2 * b);
                    }
                    d[64 + 2 * b..66 + 2 * b].copy_from_slice(&s[..2]);
                }
            }
            _ => {
                let small = bytes / 8;
                for (b, s) in s.chunks_exact(small).enumerate() {
                    d[16 * b..16 * b + 16].copy_from_slice(&s[small - 16..]);
                    d[bytes - 16 + 2 * b..bytes - 14 + 2 * b].copy_from_slice(&s[..2]);
                    if ty == Ty::Q5_0 {
                        // the high bit of value i goes to bit b of byte i
                        for i in 0..32 {
                            d[128 + i] |= (s[2 + i / 8] >> (i % 8) & 1) << b;
                        }
                    }
                }
            }
        }
    }
    v
}

/// A row of a packed matrix, whose words were gathered in the order of the tile, as it was in the file.
pub fn unpack_row(ty: Ty, cols: usize, words: &[u8], out: &mut [u8]) {
    let (nb, bytes) = (cols / 256, ty.row_bytes(256));
    let (n, odds) = (bytes / 4 * 4, &words[nb * (bytes / 4) * 4..]);
    for (b, (s, d)) in words.chunks_exact(n).zip(out.chunks_exact_mut(bytes)).take(nb).enumerate() {
        match ty {
            Ty::Q8_0 => (0..8).for_each(|g| {
                d[34 * g..34 * g + 2].copy_from_slice(&s[256 + 2 * g..258 + 2 * g]);
                d[34 * g + 2..34 * g + 34].copy_from_slice(&s[32 * g..32 * g + 32]);
            }),
            Ty::Q4_0 | Ty::Iq4Nl => (0..8).for_each(|g| {
                d[18 * g..18 * g + 2].copy_from_slice(&s[128 + 2 * g..130 + 2 * g]);
                d[18 * g + 2..18 * g + 18].copy_from_slice(&s[16 * g..16 * g + 16]);
            }),
            Ty::Q2K | Ty::Q3K | Ty::Q4K | Ty::Q5K | Ty::Q6K | Ty::Iq4Xs => {
                d[..n].copy_from_slice(s);
                if bytes > n {
                    d[n..].copy_from_slice(&odds[2 * b..2 * b + 2]);
                }
            }
            _ => unimplemented!("{ty:?} token embeddings that serve as output matrix"),
        }
    }
}

/// How a dense product is cut: (blocks, log2 of the warps that share the columns of one tile).
/// Few rows need more warps per row, or most of the GPU would idle.
pub fn mm_grid(rows: usize, cols: usize) -> (u32, i32) {
    let (tiles, nb) = (rows / TILE, cols / 256);
    let most = if nb % 8 == 0 { 3 } else { nb.trailing_zeros().min(3) };
    let ls = (0..most).find(|&l| (tiles << l) >= 56 * 8).unwrap_or(most);
    ((tiles << ls).div_ceil(8) as u32, ls as i32)
}

/// The same for one expert's gate and up: (blocks, log2 of the split).
pub fn gate_up_grid(ff: usize) -> (u32, i32) {
    (((ff / TILE) << GATE_SPLIT) as u32 / 4, GATE_SPLIT)
}
const GATE_SPLIT: i32 = 1;

/// (blocks, tiles per block) for the experts' down.
pub fn down_grid(cols: usize) -> (u32, i32) {
    ((cols / TILE / DOWN_TILES) as u32, DOWN_TILES as i32)
}
const DOWN_TILES: usize = 1;

/// One expert and the lookups it serves (`token * 8 + k`), as `group.cu` reads it.
#[repr(C)]
#[derive(Clone, Copy, Default, Debug)]
pub struct Group {
    pub expert: u64,
    pub lookup: [u16; 8],
}

/// Sizes of the groups that have a kernel.
pub const GROUPS: [usize; 4] = [8, 4, 2, 1];

/// Blocks of 4 positions that the sparse attention of Qwen4 looks at.
pub const PICKS: usize = 512;

/// Rows of the index's input that stay for its next block: up to 3 of them, although wrong guesses come after them. Also in `attn.cu`.
pub const INDEX_RING: usize = 16;

/// Up to so many tokens count as a step of writing: kernels made for them, no list of experts from the CPU.
pub const FEW: usize = 4;
/// Most tokens of a step of writing: one that is certain and the guesses after it.
pub const MOST: usize = 8;
/// Values in a row of the delta net's window, and its rows (`KEPT` and `ROWS` in gdn.cu).
pub const KEPT: usize = 8192 + 64;
pub const KEPT_ROWS: usize = MOST + 3;

/// How a dense product of a long batch is cut: (blocks, tiles that a warp does with one copy of the activations).
pub fn long_grid(ty: Ty, rows: usize, cols: usize, t: usize) -> (u32, i32) {
    let blocks = rows.div_ceil(8 * TILE);
    // enough blocks for all SMs have to be left
    let rounds = if cols > 2048 { 1 } else { (blocks * t.div_ceil(8) / 224).clamp(1, blocks.min(if matches!(ty, Ty::Q4K | Ty::Q5K) { 8 } else { 4 })) };
    (blocks.div_ceil(rounds) as u32, rounds as i32)
}

/// The same for a group's gate and up, and for its down.
pub fn group_grid(ff: usize, cols: usize) -> ((u32, i32), (u32, i32)) {
    let (up, down) = (ff / TILE / 4, cols / TILE / 8);
    ((up.div_ceil(UP_ROUNDS) as u32, UP_ROUNDS as i32), (down.div_ceil(DOWN_ROUNDS) as u32, DOWN_ROUNDS as i32))
}
const UP_ROUNDS: usize = 4;
const DOWN_ROUNDS: usize = 8;

/// Kernels compiled once per weight format.
pub struct ByFormat {
    pub mm1: Func,
    pub mm2: Func,
    pub mm3: Func,
    pub mm4: Func,
    pub mm8: Func,
    /// For long batches.
    pub mm_long: Func,
    /// The same for more than 2048 columns.
    pub mm_long_many: Func,
    pub gate_up: Func,
    pub down: Func,
    /// The experts for long batches, in the order of `GROUPS`.
    pub gate_up_n: Vec<Func>,
    pub down_n: Vec<Func>,
}

impl ByFormat {
    /// The dense product of a long batch.
    pub fn long(&self, cols: usize) -> &Func {
        if cols > 2048 { &self.mm_long_many } else { &self.mm_long }
    }
    /// The dense product for `t` tokens: the kernel and how many token groups it needs.
    pub fn mm(&self, t: usize) -> (&Func, u32) {
        match t {
            1 => (&self.mm1, 1),
            2 => (&self.mm2, 1),
            3 => (&self.mm3, 1),
            4 => (&self.mm4, 1),
            _ => (&self.mm8, t.div_ceil(8) as u32),
        }
    }
}

/// The matrices of Qwen4's stream mixers, for 1, 2, 4 and 8 tokens.
pub struct Streams {
    pub down: [Func; 4],
    pub up: [Func; 4],
}

impl Streams {
    /// Which kernel runs `t` tokens and how many token groups it needs. The last group may work on rows that do not exist.
    pub fn pick(t: usize) -> (usize, u32) {
        match t {
            1 => (0, 1),
            2 => (1, 1),
            3 | 4 => (2, 1),
            _ => (3, t.div_ceil(8) as u32),
        }
    }
}

/// Formats that `Streams` exists for.
pub const STREAMS: [Ty; 4] = [Ty::Q8_0, Ty::Q3K, Ty::Q4K, Ty::Q5K];

pub struct Kernels {
    pub streams: HashMap<Ty, Streams>,
    pub fmt: HashMap<Ty, ByFormat>,
    /// For rows of 2048 and 4096.
    pub prep8: Func,
    pub prep16: Func,
    pub quantize: Func,
    pub silu_mul: Func,
    pub mm_f32: Func,
    pub mm_f32_4: Func,
    pub topk: Func,
    /// For rows of 2048 and 4096.
    pub mtp_in8: Func,
    pub mtp_in16: Func,
    pub best: Func,
    pub set_table: Func,
    pub group_sum: Func,
    pub gdn_step: Func,
    /// The variant of Qwen4.
    pub gdn_step4: Func,
    pub attn_q: Func,
    pub attn_kv: Func,
    /// For 8 and for 4 heads per key/value head, by the number of tokens that share a read: 1, 2, 4.
    attn_tile: [Vec<Func>; 2],
    pub attn_merge: Func,
    pub block_key: Func,
    pub block_score: Func,
    pub block_pick: Func,
    pub hc_start: Func,
    pub hc_norm: Func,
    pub hc_narrow: Func,
    pub hc_mix: Func,
    pub hc_mtp_in: Func,
    pub ngram_gate: Func,
    pub ngram_conv: Func,
    pub keep_rows: Func,
    pub mm1_bf16: Func,
    pub mm4_bf16: Func,
    _modules: Vec<Module>,
}

impl Kernels {
    pub fn load() -> Result<Kernels> {
        let mut m = HashMap::new();
        for (n, b) in UNITS.iter().filter(|u| !u.0.starts_with("net")) {
            m.insert(*n, Module::load(b)?);
        }
        let f = |u: &str, n: &str, t: u32| m[u].func(n, t);
        let mut fmt = HashMap::new();
        for ty in QUANTS {
            let g = ty.tag();
            fmt.insert(
                ty,
                ByFormat {
                    mm1: f("mm", &format!("mm1_{g}"), 256)?,
                    mm2: f("mm", &format!("mm2_{g}"), 256)?,
                    mm3: f("mm", &format!("mm3_{g}"), 256)?,
                    mm4: f("mm", &format!("mm4_{g}"), 256)?,
                    mm8: f("mm", &format!("mm8_{g}"), 256)?,
                    mm_long: f(if g.starts_with('q') { "long_k" } else { "long_i" }, &format!("mm_long_{g}"), 256)?,
                    mm_long_many: f(if g.starts_with('q') { "long_k" } else { "long_i" }, &format!("mm_long_many_{g}"), 256)?,
                    gate_up: f("moe", &format!("gate_up_{g}"), 256)?,
                    down: f("moe", &format!("down_{g}"), 256)?,
                    gate_up_n: GROUPS.iter().map(|n| f("group", &format!("gate_up{n}_{g}"), 256)).collect::<Result<_>>()?,
                    down_n: GROUPS.iter().map(|n| f("group", &format!("down{n}_{g}"), 256)).collect::<Result<_>>()?,
                },
            );
        }
        let mut streams = HashMap::new();
        for ty in STREAMS {
            let sizes = |s: &str| Ok::<_, String>([f("hcmm", &format!("{s}1_{}", ty.tag()), 256)?, f("hcmm", &format!("{s}2_{}", ty.tag()), 256)?, f("hcmm", &format!("{s}4_{}", ty.tag()), 256)?, f("hcmm", &format!("{s}8_{}", ty.tag()), 256)?]);
            streams.insert(ty, Streams { down: sizes("hc_down")?, up: sizes("hc_up")? });
        }
        Ok(Kernels {
            fmt,
            streams,
            prep8: f("ops", "prep8", 256)?,
            prep16: f("ops", "prep16", 256)?,
            quantize: f("ops", "quantize", 256)?,
            silu_mul: f("ops", "silu_mul", 256)?,
            mm_f32: f("ops", "mm_f32", 128)?,
            mm_f32_4: f("ops", "mm_f32_4", 256)?,
            topk: f("ops", "topk", 32)?,
            mtp_in8: f("ops", "mtp_in8", 256)?,
            mtp_in16: f("ops", "mtp_in16", 256)?,
            best: f("ops", "best", 256)?,
            group_sum: f("group", "group_sum", 256)?,
            set_table: f("ops", "set_table", 64)?,
            gdn_step: f("gdn", "gdn_step", 256)?,
            gdn_step4: f("gdn", "gdn_step4", 256)?,
            attn_q: f("attn", "attn_q", 256)?,
            attn_kv: f("attn", "attn_kv", 256)?,
            attn_tile: [vec![f("attn", "attn_tile8_8", 256)?, f("attn", "attn_tile16_8", 256)?], vec![f("attn", "attn_tile4_4", 256)?, f("attn", "attn_tile8_4", 256)?, f("attn", "attn_tile16_4", 256)?]],
            attn_merge: f("attn", "attn_merge", 256)?,
            block_key: f("attn", "block_key", 128)?,
            block_score: f("attn", "block_score", 256)?,
            block_pick: f("attn", "block_pick", 256)?,
            hc_start: f("hc", "hc_start", 256)?,
            hc_norm: f("hc", "hc_norm", 256)?,
            hc_narrow: f("hc", "hc_narrow", 256)?,
            hc_mix: f("hc", "hc_mix", 256)?,
            hc_mtp_in: f("hc", "hc_mtp_in", 256)?,
            ngram_gate: f("hc", "ngram_gate", 256)?,
            ngram_conv: f("hc", "ngram_conv", 256)?,
            keep_rows: f("hc", "keep_rows", 256)?,
            mm1_bf16: f("hc", "mm1_bf16", 256)?,
            mm4_bf16: f("hc", "mm4_bf16", 256)?,
            _modules: m.into_values().collect(),
        })
    }

    /// The attention of `t` tokens with `per` heads to a key/value head: the kernel, and how many tokens one block takes.
    /// `sparse`: every token looks at other positions, so none can share.
    pub fn tile(&self, per: usize, t: usize, sparse: bool) -> (&Func, usize) {
        let v = &self.attn_tile[match per {
            8 => 0,
            4 => 1,
            _ => panic!("no attention kernel for {per} heads to a key/value head"),
        }];
        let i = if sparse { 0 } else { (t.next_power_of_two().trailing_zeros() as usize).min(v.len() - 1) };
        (&v[i], 1 << i)
    }

    pub fn all(&self) -> Vec<&Func> {
        let mut v = vec![
            &self.prep8, &self.prep16, &self.quantize, &self.silu_mul, &self.mm_f32, &self.mm_f32_4, &self.topk, &self.mtp_in8, &self.mtp_in16, &self.best, &self.set_table, &self.group_sum, &self.gdn_step, &self.gdn_step4, &self.attn_q, &self.attn_kv,  &self.attn_merge,
            &self.block_key, &self.block_score, &self.block_pick, &self.hc_start, &self.hc_norm, &self.hc_narrow, &self.hc_mix, &self.hc_mtp_in, &self.ngram_gate, &self.ngram_conv, &self.keep_rows, &self.mm1_bf16, &self.mm4_bf16,
        ];
        v.extend(self.attn_tile.iter().flatten());
        for s in STREAMS.iter().map(|t| &self.streams[t]) {
            v.extend(s.down.iter().chain(&s.up));
        }
        for ty in QUANTS {
            let f = &self.fmt[&ty];
            v.extend([&f.mm1, &f.mm2, &f.mm3, &f.mm4, &f.mm8, &f.mm_long, &f.mm_long_many, &f.gate_up, &f.down]);
            v.extend(f.gate_up_n.iter().chain(&f.down_n));
        }
        v
    }
}
