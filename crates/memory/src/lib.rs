//! Where the experts live, and the guards that keep the desktop usable.
use std::path::Path;

pub type Result<T> = std::result::Result<T, String>;

pub const MIB: usize = 1 << 20;
/// VRAM left to the desktop.
pub const VRAM_RESERVE: usize = 400 * MIB;
/// RAM that must stay available after loading.
pub const RAM_RESERVE: usize = 2048 * MIB;

#[cfg(unix)]
#[path = "unix.rs"]
mod system;
#[cfg(windows)]
#[path = "windows.rs"]
mod system;

pub use system::*;

#[derive(Clone, Copy, PartialEq, Debug)]
pub enum Place {
    /// Offset inside the expert area of VRAM.
    Vram(usize),
    /// Offset inside the RAM arena.
    Ram(usize),
}

/// One place for every expert: `at[layer][expert]`.
#[derive(Clone)]
pub struct Placement {
    pub at: Vec<Vec<Place>>,
    pub vram_bytes: usize,
    pub ram_bytes: usize,
    pub in_vram: usize,
    /// Unused slots in VRAM for each expert size, smallest first.
    pub spare: Vec<Vec<usize>>,
}

/// Fills `budget` bytes of VRAM with the experts that are used most per byte.
///
/// `size[l]` is the size of one expert of layer `l` in VRAM and in RAM; `uses[l][e]` counts how often it was chosen. Without a
/// profile every layer gets the same share.
pub fn place(size: &[(usize, usize)], uses: &[Vec<f32>], budget: usize) -> Placement {
    let mut all: Vec<(f64, usize, usize)> = vec![];
    for (l, u) in uses.iter().enumerate() {
        let sum: f32 = u.iter().sum();
        for (e, &n) in u.iter().enumerate() {
            // the tiny second term spreads unused experts evenly over the layers
            let tie = 1e-6 * (1.0 - e as f64 / u.len() as f64);
            all.push(((n as f64 / sum.max(1.0) as f64 + tie) / size[l].0 as f64, l, e));
        }
    }
    all.sort_by(|a, b| b.0.total_cmp(&a.0).then(a.1.cmp(&b.1)).then(a.2.cmp(&b.2)));
    let mut p = Placement { at: uses.iter().map(|u| vec![Place::Ram(0); u.len()]).collect(), vram_bytes: 0, ram_bytes: 0, in_vram: 0, spare: vec![] };
    for (_, l, e) in all {
        // 128-byte lines on the GPU, 64-byte lines on the CPU
        let (n, ram) = (size[l].0.next_multiple_of(128), size[l].1.next_multiple_of(128));
        p.at[l][e] = if p.vram_bytes + n <= budget {
            p.vram_bytes += n;
            p.in_vram += 1;
            Place::Vram(p.vram_bytes - n)
        } else {
            p.ram_bytes += ram;
            Place::Ram(p.ram_bytes - ram)
        };
    }
    p
}

/// Usage counts of the experts, kept between runs: a text header line and raw f32 values.
pub fn load_profile(path: &Path, layers: usize, experts: usize) -> Option<Vec<Vec<f32>>> {
    let b = std::fs::read(path).ok()?;
    let head = format!("pascaline expert usage {layers} {experts}\n");
    let v = b.strip_prefix(head.as_bytes())?;
    if v.len() != layers * experts * 4 {
        return None;
    }
    let f: Vec<f32> = v.as_chunks().0.iter().map(|c| f32::from_le_bytes(*c)).collect();
    Some(f.chunks(experts).map(|c| c.to_vec()).collect())
}

pub fn save_profile(path: &Path, uses: &[Vec<f32>]) -> Result<()> {
    let err = |e: std::io::Error| format!("{}: {e}", path.display());
    if let Some(d) = path.parent() {
        std::fs::create_dir_all(d).map_err(err)?;
    }
    let mut b = format!("pascaline expert usage {} {}\n", uses.len(), uses[0].len()).into_bytes();
    for v in uses.iter().flatten() {
        b.extend(v.to_le_bytes());
    }
    let tmp = path.with_extension("tmp");
    std::fs::write(&tmp, b).map_err(err)?;
    std::fs::rename(&tmp, path).map_err(err)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn numbers_of_this_computer() {
        let (total, free) = (ram_total(), ram_available());
        println!("RAM {} MiB, {} available; swap {:?}; this process {} MiB, {:?} read", total / MIB, free / MIB, swap(), rss() / MIB, disk_reads());
        assert!(total > 256 * MIB && free > 0 && free <= total);
        assert!(rss() > 1 << 19 && rss() < total);
        let before = rss();
        let r = Ram::new(64 * MIB).unwrap();
        assert!(r.bytes == 64 * MIB && (r.at(0) as usize).is_multiple_of(4096));
        let b = unsafe { std::slice::from_raw_parts_mut(r.at(0), r.bytes) };
        assert!(b.iter().step_by(4096).all(|v| *v == 0));
        b.fill(7);
        // other tests may give memory back in the meantime
        assert!(rss() > before + 32 * MIB, "{} and {before}", rss());
    }

    #[test]
    fn hot_and_small_experts_go_first() {
        let size = [(1000, 1200), (500, 600)];
        let mut uses = vec![vec![0.0; 4], vec![0.0; 4]];
        uses[0][3] = 90.0; // hot
        uses[0][0] = 10.0;
        uses[1][2] = 50.0; // the same share per call but half the size of layer 0
        uses[1][1] = 50.0;
        let p = place(&size, &uses, 2 * 512 + 1024);
        assert!(matches!(p.at[1][2], Place::Vram(_)) && matches!(p.at[1][1], Place::Vram(_)));
        assert!(matches!(p.at[0][3], Place::Vram(_)) && matches!(p.at[0][0], Place::Ram(_)));
        assert_eq!((p.in_vram, p.vram_bytes), (3, 2048));
        let mut spans: Vec<(bool, usize, usize)> = (0..2)
            .flat_map(|l| (0..4).map(move |e| (l, e)))
            .map(|(l, e)| match p.at[l][e] {
                Place::Vram(o) => (true, o, size[l].0),
                Place::Ram(o) => (false, o, size[l].1),
            })
            .collect();
        spans.sort();
        for w in spans.windows(2) {
            assert!(w[0].0 != w[1].0 || w[0].1 + w[0].2 <= w[1].1, "{w:?} overlap");
        }
    }
}
