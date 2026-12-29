//! Which models are on the disks, whether they fit into this PC, and how fast they will be.
use crate::worker::Usage;
use engine::Options;
use gguf::Gguf;
use serde_json::{Value as Json, json};
use std::path::{Path, PathBuf};
use std::sync::Arc;

/// Model files in these directories and up to three levels below. Later parts of a split file and image encoders are left out.
pub fn find(dirs: &[PathBuf]) -> Vec<PathBuf> {
    fn walk(d: &Path, deep: usize, out: &mut Vec<PathBuf>) {
        for e in std::fs::read_dir(d).into_iter().flatten().flatten() {
            let (p, n) = (e.path(), e.file_name().to_string_lossy().into_owned());
            if e.file_type().is_ok_and(|t| t.is_dir()) {
                if deep > 0 && !n.starts_with('.') {
                    walk(&p, deep - 1, out);
                }
            } else if n.ends_with(".gguf") && !n.starts_with("mmproj") && !gguf::only_ngrams(&n) && (!n.contains("-of-") || n.contains("-00001-of-")) {
                out.push(p);
            }
        }
    }
    let mut out = vec![];
    dirs.iter().for_each(|d| walk(d, 3, &mut out));
    // the same file under another name is not another model
    let real = |p: &PathBuf| std::fs::canonicalize(p).unwrap_or(p.clone());
    out.sort();
    let all: Vec<PathBuf> = out.iter().map(real).collect();
    let mut i = 0;
    out.retain(|_| {
        i += 1;
        !all[..i - 1].contains(&all[i - 1])
    });
    out
}

/// Speeds of earlier answers, by model. Kept between runs.
#[derive(Clone, Default)]
pub struct Speeds {
    /// Name, then the latest (reading, generating) speeds; zero where an answer was too short to tell.
    all: Vec<(String, Vec<(f64, f64)>)>,
    changed: bool,
}

/// Answers that are remembered.
const KEPT: usize = 15;

impl Speeds {
    fn path() -> Option<PathBuf> {
        Some(host::config::data().ok()?.join("speeds.json"))
    }

    pub fn open() -> Speeds {
        let j: Json = Speeds::path().and_then(|p| std::fs::read(p).ok()).and_then(|b| serde_json::from_slice(&b).ok()).unwrap_or(Json::Null);
        let pairs = |v: &Json| v.as_array().into_iter().flatten().filter_map(|p| Some((p.get(0)?.as_f64()?, p.get(1)?.as_f64()?))).collect();
        Speeds { all: j.as_object().into_iter().flatten().map(|(k, v)| (k.clone(), pairs(v))).collect(), changed: false }
    }

    pub fn save(&mut self) -> Result<(), String> {
        let (true, Some(p)) = (std::mem::take(&mut self.changed), Speeds::path()) else { return Ok(()) };
        let j: serde_json::Map<String, Json> = self.all.iter().map(|(k, v)| (k.clone(), json!(v))).collect();
        std::fs::create_dir_all(p.parent().unwrap()).and_then(|_| std::fs::write(&p, Json::Object(j).to_string())).map_err(|e| format!("{}: {e}", p.display()))
    }

    pub fn add(&mut self, name: &str, u: &Usage) {
        let new = (if u.prompt - u.cached >= 256 { u.read_speed().round() } else { 0.0 }, if u.made >= 100 { (u.make_speed() * 10.0).round() / 10.0 } else { 0.0 });
        // two at a time push each other's experts out
        if new == (0.0, 0.0) || u.shared {
            return;
        }
        self.changed = true;
        let i = self.all.iter().position(|a| a.0 == name).unwrap_or_else(|| {
            self.all.push((name.into(), vec![]));
            self.all.len() - 1
        });
        let v = &mut self.all[i].1;
        v.push(new);
        if v.len() > KEPT {
            v.remove(0);
        }
    }

    /// The middle of the remembered (reading, generating) speeds.
    pub fn of(&self, name: &str) -> (Option<f64>, Option<f64>) {
        let v = self.all.iter().find(|a| a.0 == name).map_or(&[][..], |a| &a.1);
        let mid = |f: fn(&(f64, f64)) -> f64| {
            let mut s: Vec<f64> = v.iter().map(f).filter(|x| *x > 0.0).collect();
            s.sort_by(f64::total_cmp);
            s.get(s.len() / 2).copied()
        };
        (mid(|p| p.0), mid(|p| p.1))
    }
}

/// Reading and generating speed to expect, in tokens per second.
///
/// Fitted to the four models that were measured on the reference hardware (docs/BENCHMARKS.md), so it is right for those and a guess for others.
fn guess(p: &engine::Plan) -> (f64, f64) {
    const GIB: f64 = (1u64 << 30) as f64;
    let touched = p.touched as f64 / GIB;
    // milliseconds per token with the prediction layer: kernels and waiting, then weights
    let mut ms = 6.2 + 1.63 * touched;
    if p.cfg.q4 {
        ms *= 1.25;
    }
    if !p.cfg.mtp {
        ms *= 1.37;
    }
    if !p.cfg.moe {
        return (1e3 / (0.88 * touched), 1e3 / ms);
    }
    let f = &p.foot;
    let all = f.experts_total.max(1) as f64;
    let here = f.experts_in_vram as f64 / all;
    // a few experts do most of the work, so without a usage profile the share is higher than the count says
    let hits = p.hits.unwrap_or(1.0 - (1.0 - here).powi(4));
    // the measured models found 94 % and more; what is missing beyond that waits for the CPU at 20 GB/s
    let one = (f.experts_vram + f.experts_ram) as f64 / all;
    ms += (0.94 - hits).max(0.0) * 8.0 * p.cfg.layers as f64 * one / 20e6;
    (1e3 / (1.22 + 0.2 * f.experts_ram as f64 / GIB), 1e3 / ms)
}

/// What a file is and what would happen if it was loaded, for the page and for `doctor`.
pub fn look(path: &Path, ctx: usize, vram: usize, ram: usize, speeds: &Speeds) -> Json {
    std::panic::catch_unwind(|| judge(path, ctx, vram, ram, speeds)).unwrap_or_else(|_| {
        json!({"path": path, "name": path.file_stem().unwrap_or_default().to_string_lossy(), "runs": false, "problem": "the program failed while it read this file; the file is probably damaged"})
    })
}

fn judge(path: &Path, ctx: usize, vram: usize, ram: usize, speeds: &Speeds) -> Json {
    let name = path.file_stem().unwrap_or_default().to_string_lossy().into_owned();
    let mut j = json!({"path": path, "name": name});
    let g = match Gguf::open(path) {
        Ok(g) => g,
        Err(e) => {
            j["problem"] = e.into();
            return j;
        }
    };
    let mut by_type: Vec<(String, usize)> = vec![];
    for t in g.tensors.values() {
        let n = format!("{:?}", t.ty);
        match by_type.iter_mut().find(|b| b.0 == n) {
            Some(b) => b.1 += t.bytes,
            None => by_type.push((n, t.bytes)),
        }
    }
    by_type.sort_by_key(|b| std::cmp::Reverse(b.1));
    let total: usize = by_type.iter().map(|b| b.1).sum();
    j["bytes"] = total.into();
    j["architecture"] = g.s("general.architecture").unwrap_or("unknown").into();
    j["formats"] = by_type.iter().take(3).map(|b| b.0.as_str()).collect::<Vec<_>>().join(", ").into();
    let opt = Options { ctx, log: Arc::new(|_| {}), ..Default::default() };
    match engine::plan(path, &opt, vram, ram) {
        Ok(p) => {
            let f = p.foot;
            j["runs"] = true.into();
            j["ctx"] = p.ctx.into();
            j["train_ctx"] = p.cfg.train_ctx.into();
            j["moe"] = p.cfg.moe.into();
            j["guesses"] = p.cfg.mtp.into();
            j["touched"] = p.touched.into();
            j["held"] = p.held.into();
            j["problem"] = p.problem.clone().into();
            j["vram"] = json!({"free": vram, "dense": f.dense, "experts": f.experts_vram, "cache": f.cache, "work": f.work, "reserve": p.reserve});
            j["ram"] = json!({"available": ram, "experts": f.experts_ram, "embeddings": f.embed, "keep": memory::RAM_RESERVE});
            j["experts"] = json!({"in_vram": f.experts_in_vram, "total": f.experts_total, "hits": p.hits});
            let (seen, g) = (speeds.of(&name), guess(&p));
            j["speed"] = json!({"prefill": seen.0.unwrap_or(g.0), "decode": seen.1.unwrap_or(g.1), "prefill_measured": seen.0.is_some(), "decode_measured": seen.1.is_some()});
        }
        Err(e) => {
            j["runs"] = false.into();
            j["problem"] = e.into();
            // sizes at least: what a layer-by-layer engine would have to hold
            let of = |f: &dyn Fn(&str) -> bool| g.tensors.values().filter(|t| f(&t.name)).map(|t| t.bytes).sum::<usize>();
            let embed = of(&|n| n.starts_with("token_embd") || n == gguf::NGRAMS);
            let experts = of(&|n| n.contains("_exps"));
            j["size"] = json!({"dense": total - embed - experts, "experts": experts, "embeddings": embed});
        }
    }
    j
}
