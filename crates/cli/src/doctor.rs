//! `doctor`: tests this PC for about a minute and prints a report in Markdown. It names no paths, users or hosts.
//!
//! The tests run in processes of their own. If one crashes, hangs or loses the GPU, the report says so instead of missing.
use crate::Args;
use crate::check::{self, Rng, compare};
use cpu::{Job, Pool, Scratch};
use cuda::nvml::Sensors;
use cuda::{Gpu, Pinned, Vram, launch};
use gguf::Ty;
use host::Isa;
use serde_json::{Value as Json, json};
use std::io::Read;
use std::process::{Command, Stdio};
use std::time::{Duration, Instant};

type Result<T> = std::result::Result<T, String>;

/// The longest that a part may take, in seconds. A single slow core needs several times the usual time.
const PATIENCE: u64 = 240;
const MIB: usize = 1 << 20;
const GIB: f64 = (1u64 << 30) as f64;

/// Runs one part in a process of its own and returns what it found, or why there is nothing.
fn apart(what: &str, more: &[&str]) -> Result<Json> {
    let me = std::env::current_exe().map_err(|e| e.to_string())?;
    let mut c = Command::new(me).args(["doctor-part", what]).args(more).stdin(Stdio::null()).stdout(Stdio::piped()).stderr(Stdio::piped()).spawn().map_err(|e| e.to_string())?;
    let (mut out, mut err) = (c.stdout.take().unwrap(), c.stderr.take().unwrap());
    let read = std::thread::spawn(move || {
        let mut t = String::new();
        let _ = out.read_to_string(&mut t);
        t
    });
    let said = std::thread::spawn(move || {
        let mut t = String::new();
        let _ = err.read_to_string(&mut t);
        t
    });
    let t = Instant::now();
    let end = loop {
        match c.try_wait().map_err(|e| e.to_string())? {
            Some(s) => break s,
            None if t.elapsed() > Duration::from_secs(PATIENCE) => {
                let _ = c.kill();
                let _ = c.wait();
                return Err(format!("no result after {PATIENCE} s"));
            }
            None => std::thread::sleep(Duration::from_millis(50)),
        }
    };
    let (out, err) = (read.join().unwrap_or_default(), said.join().unwrap_or_default());
    match (host::sys::crash(&end), serde_json::from_str(&out)) {
        (Some(s), _) => Err(format!("crashed with {s}")),
        (_, Ok(j)) => Ok(j),
        _ => {
            let l = err.lines().rfind(|l| !l.trim().is_empty()).unwrap_or("ended without a result");
            Err(l.trim_start_matches("error: ").to_string())
        }
    }
}

/// What `apart` starts.
pub fn part(a: &Args) -> Result<bool> {
    let j = match a.pos.get(1).map(|s| s.as_str()) {
        Some("cpu") => processor()?,
        Some("gpu") => graphics()?,
        _ => return Err("doctor-part: cpu or gpu?".into()),
    };
    println!("{j}");
    Ok(true)
}

host::twice! {
    fn total(v: &[u64]) -> u64 {
        v.iter().fold(0, |a, b| a ^ b)
    }
}

/// Experts in every format against FP32, by both versions of the code, and how fast this CPU is.
fn processor() -> Result<Json> {
    let (n, ff) = (2048usize, 512usize);
    let mut r = Rng::new(11);
    let pool = Pool::new();
    let mut versions = vec![pool.isa];
    if pool.isa != Isa::Baseline {
        versions.push(Isa::Baseline);
    }
    let (mut worst, mut wrong, mut formats, mut differ) = (1f64, vec![], 0, 0);
    let mut sc = Scratch::default();
    for ty in gguf::quant::QUANTS.into_iter().filter(|t| cpu::supported(*t)) {
        let one = ty.row_bytes(n * ff);
        let raw = r.blocks(ty, 3 * n * ff);
        let ram = memory::Ram::new(3 * one)?;
        let to = unsafe { std::slice::from_raw_parts_mut(ram.at(0), 3 * one) };
        for i in 0..3 {
            kernels::pack(ty, if i < 2 { n } else { ff }, &raw[i * one..][..one], &mut to[i * one..][..one]);
        }
        let mut w = vec![0f32; 3 * n * ff];
        gguf::quant::dequantize(ty, &raw, &mut w);
        let x = r.vec(n, 1.0);
        let dot = |w: &[f32], x: &[f32]| w.iter().zip(x).map(|(a, b)| *a as f64 * *b as f64).sum::<f64>();
        let h: Vec<f32> = (0..ff)
            .map(|i| {
                let (g, u) = (dot(&w[i * n..][..n], &x), dot(&w[(ff + i) * n..][..n], &x));
                (g / (1.0 + (-g).exp()) * u) as f32
            })
            .collect();
        let want: Vec<f32> = (0..n).map(|i| dot(&w[2 * ff * n + i * ff..][..ff], &h) as f32).collect();
        let mut first: Option<Vec<f32>> = None;
        for &isa in &versions {
            // with the workers of this CPU, and without any
            let alone = Pool::with(isa, &[], false, Duration::ZERO);
            let mut got = vec![0f32; n];
            cpu::experts(if isa == pool.isa { &pool } else { &alone }, &mut sc, &mut [Job { ty, down: ty, blob: ram.at(0), token: 0, weight: 1.0 }], &x, &mut got, cpu::Shape { n, ff, curve: gguf::Curve::Silu });
            let c = compare(&got, &want).0;
            worst = worst.min(c);
            // not a number is wrong too
            if c.is_nan() || c < 0.9995 {
                wrong.push(format!("{} {}", ty.tag(), isa.name()));
            }
            match &first {
                Some(f) => differ += f.iter().zip(&got).filter(|(a, b)| a.to_bits() != b.to_bits()).count(),
                None => first = Some(got),
            }
        }
        formats += 1;
    }

    // reading RAM: far more than the caches hold
    let big = vec![0x0123_4567_89ab_cdefu64; (256 * MIB).min(memory::ram_available() / 4) / 8];
    let sum = std::sync::atomic::AtomicU64::new(0);
    let piece = 64 * 1024 / 8;
    let read = |p: &Pool| {
        let best = (0..4)
            .map(|_| {
                let t = Instant::now();
                p.run(big.len() / piece, &|i| {
                    sum.fetch_xor(total(&big[i * piece..][..piece]), std::sync::atomic::Ordering::Relaxed);
                });
                t.elapsed().as_secs_f64()
            })
            .fold(f64::MAX, f64::min);
        (big.len() * 8) as f64 / best / 1e9
    };
    let single = Pool::with(pool.isa, &[], false, Duration::ZERO);
    let speed = (read(&single), read(&pool));
    std::hint::black_box(&sum);

    // one expert after another, as many as do not fit into the caches
    let mut times = vec![];
    for ty in [Ty::Q3K, Ty::Iq2S] {
        let one = ty.row_bytes(3 * n * ff);
        let ram = memory::Ram::new(96 * one.next_multiple_of(128))?;
        let raw = r.blocks(ty, 3 * n * ff);
        for e in 0..96 {
            unsafe { std::ptr::copy_nonoverlapping(raw.as_ptr(), ram.at(e * one.next_multiple_of(128)), one) };
        }
        let x = r.vec(n, 1.0);
        let mut time = |p: &Pool| {
            let mut out = vec![0f32; n];
            (0..6)
                .map(|_| {
                    let t = Instant::now();
                    for e in 0..96 {
                        cpu::experts(p, &mut sc, &mut [Job { ty, down: ty, blob: ram.at(e * one.next_multiple_of(128)), token: 0, weight: 1.0 }], &x, &mut out, cpu::Shape { n, ff, curve: gguf::Curve::Silu });
                    }
                    t.elapsed().as_secs_f64() / 96.0 * 1e6
                })
                .fold(f64::MAX, f64::min)
        };
        times.push(json!({"format": ty.tag(), "all": time(&pool), "one": time(&single)}));
    }
    Ok(json!({"formats": formats, "worst": worst, "wrong": wrong, "versions": versions.len(), "differ": differ, "read_one": speed.0, "read_all": speed.1, "experts": times, "threads": pool.threads()}))
}

/// Every kernel against FP32, then speed, with the same product over and over: a card that misreads its memory shows it here.
fn graphics() -> Result<Json> {
    let t = Instant::now();
    let g = Gpu::open()?;
    let k = kernels::Kernels::load()?;
    let lines = check::quietly(&g, &k)?;
    let failed: Vec<&String> = lines.iter().filter(|l| l.starts_with("FAIL")).collect();
    let passed = lines.iter().filter(|l| l.starts_with("ok")).count();
    let worst = lines.iter().filter_map(|l| l.split_once(" cosine ")?.1.split(' ').next()?.parse::<f64>().ok()).fold(1.0, f64::min);
    let mut j = json!({"driver": g.driver, "kernels": k.all().len(), "passed": passed, "failed": failed, "worst": worst, "check_s": t.elapsed().as_secs_f64()});

    // the way there and back
    let host = Pinned::new(32 * MIB)?;
    let there = Vram::new(32 * MIB)?;
    let copy = |up: bool| -> Result<f64> {
        let mut best = f64::MAX;
        for _ in 0..12 {
            let t = Instant::now();
            if up { g.write_async(there.p, &host, 0, 32 * MIB)? } else { g.read_async(&host, 0, there.p, 32 * MIB)? }
            g.sync()?;
            best = best.min(t.elapsed().as_secs_f64());
        }
        Ok((32 * MIB) as f64 / best / 1e9)
    };
    j["up"] = copy(true)?.into();
    j["down"] = copy(false)?.into();
    let mut trip: Vec<f64> = (0..400)
        .map(|_| {
            let t = Instant::now();
            g.zero(there.p, 4)?;
            g.sync()?;
            Ok(t.elapsed().as_secs_f64() * 1e6)
        })
        .collect::<Result<_>>()?;
    trip.sort_by(f64::total_cmp);
    j["trip_us"] = trip[trip.len() / 2].into();

    // 192 MiB of Q4_K weights times one token
    let (ty, cols) = (Ty::Q4K, 2048);
    let rb = ty.row_bytes(cols);
    let rows = 192 * MIB / rb / 1536 * 1536;
    let mut r = Rng::new(3);
    let raw = r.blocks(ty, 8 * MIB / rb / kernels::TILE * kernels::TILE * cols);
    let mut some = vec![0u8; raw.len()];
    kernels::pack(ty, cols, &raw, &mut some);
    let (w, y) = (Vram::new(rows * rb)?, Vram::new(rows * 4)?);
    for at in (0..rows * rb).step_by(some.len()) {
        g.write(w.p + at as u64, &some[..some.len().min(rows * rb - at)])?;
    }
    let (x, q, s, m) = (Vram::new(cols * 4)?, Vram::new(cols)?, Vram::new(cols / 8)?, Vram::new(cols / 8)?);
    g.write(x.p, &r.vec(cols, 1.0))?;
    launch!(g, &k.quantize, [(cols / 256) as u32, 1, 1], x.p, q.p, s.p, m.p, (cols / 32) as i32)?;
    let (bx, ls) = kernels::mm_grid(rows, cols);
    let run = |times: usize| -> Result<Vec<u32>> {
        for _ in 0..times {
            launch!(g, &k.fmt[&ty].mm1, [bx, 1, 1], w.p, q.p, s.p, m.p, y.p, rows as i32, cols as i32, ls, rows as i32)?;
        }
        let mut v = vec![0u32; rows];
        g.read(&mut v, y.p)?;
        Ok(v)
    };
    let mut want = run(1)?;
    // what two runs in a row agree on
    for _ in 0..10 {
        let again = run(1)?;
        if again == want {
            break;
        }
        want = again;
    }
    let (mut rounds, mut wrong, mut best, t) = (0usize, 0usize, f64::MAX, Instant::now());
    let sensors = Sensors::open().ok();
    let (mut core, mut memory, mut hot) = (0, 0, 0);
    while t.elapsed().as_secs_f64() < 8.0 {
        let t = Instant::now();
        for _ in 0..8 {
            launch!(g, &k.fmt[&ty].mm1, [bx, 1, 1], w.p, q.p, s.p, m.p, y.p, rows as i32, cols as i32, ls, rows as i32)?;
        }
        g.sync()?;
        best = best.min(t.elapsed().as_secs_f64() / 8.0);
        wrong += (run(1)? != want) as usize;
        rounds += 1;
        if let Some(r) = sensors.as_ref().filter(|_| rounds % 50 == 0).map(|s| s.read()) {
            (core, memory, hot) = (r.core_mhz, r.memory_mhz, r.celsius);
        }
    }
    j["weights"] = ((rows * rb) as f64 / best / 1e9).into();
    j["products"] = rounds.into();
    j["unstable"] = wrong.into();
    j["busy"] = json!({"core": core, "memory": memory, "celsius": hot});
    Ok(j)
}

pub fn run(a: &Args) -> Result<bool> {
    let isa = host::isa();
    let c = host::cores();
    let mut good = true;
    let mut rows: Vec<(String, String)> = vec![];
    let mut tests: Vec<(&str, Option<bool>, String)> = vec![];
    let mut add = |k: &str, v: String| rows.push((k.into(), v));

    add("Pascaline", env!("CARGO_PKG_VERSION").into());
    add("OS", host::sys::os_name());
    let (vendor, name) = host::cpu_name();
    add("CPU", format!("{name} ({vendor})"));
    let kinds = if c.slow > 0 { format!("{} fast and {} slow cores", c.fast, c.slow) } else { format!("{} core{}", c.fast, if c.fast == 1 { "" } else { "s" }) };
    let limit = c.quota.map_or(String::new(), |q| format!(", limited to {q:.1} CPUs"));
    add("Cores", format!("{} of {} CPU threads available ({kinds}{limit}); threads that compute experts: {}", c.allowed.len(), c.total, c.workers.len() + 1));
    add("CPU code", format!("{}{}", isa.name(), if isa != host::best() { format!(", chosen by hand; this CPU supports {}", host::best().name()) } else { String::new() }));
    let gib = |b: usize| b as f64 / GIB;
    let swap = memory::swap().map_or(String::new(), |(all, used)| format!("; swap {:.1} GiB, {:.1} used", gib(all), gib(used)));
    add("RAM", format!("{:.1} GiB, {:.1} available{swap}", gib(memory::ram_total()), gib(memory::ram_available())));

    let mut may = Ok(());
    match Sensors::open() {
        Ok(s) => {
            let r = s.read();
            let (maj, min) = s.capability;
            add("GPU", format!("{}, sm_{maj}{min}, {:.1} GiB VRAM, {:.1} free", s.name, r.vram_total as f64 / GIB, r.vram_free as f64 / GIB));
            add("Driver", s.driver.clone());
            add("Clocks now", format!("core {} MHz, memory {} MHz{}; {} C, load {}%", r.core_mhz, r.memory_mhz, s.offsets().map_or(String::new(), |(c, m)| format!(" (offsets {c:+} and {m:+})")), r.celsius, r.load));
            if (maj, min) != (6, 1) {
                may = Err(format!("the kernels need sm_61, this GPU is sm_{maj}{min}"));
            } else if !a.has("any-clock") {
                may = crate::serve::check_clock(&s).map_err(|_| "not run: the memory clock is above the limit in the settings".into());
            }
            if may.is_ok() && r.vram_free < 1 << 30 {
                may = Err(format!("not run: only {:.1} GiB of VRAM are free", r.vram_free as f64 / GIB));
            }
        }
        Err(e) => {
            add("GPU", e.clone());
            may = Err(e);
        }
    }

    let own: Vec<&str> = a.text("cpu-isa").map_or(vec![], |i| vec!["--cpu-isa", i]);
    eprintln!("testing the CPU ...");
    let n = |j: &Json, k: &str| j.pointer(k).and_then(|v| v.as_f64()).unwrap_or(0.0);
    match apart("cpu", &own) {
        Ok(j) => {
            let ok = j["wrong"].as_array().is_some_and(|w| w.is_empty());
            tests.push(("CPU kernels against FP32", Some(ok), format!("{} formats, worst cosine {:.7}{}", j["formats"], n(&j, "/worst"), if ok { String::new() } else { format!("; wrong: {}", j["wrong"]) })));
            if j["versions"] == json!(2) {
                tests.push(("SSE2 code against AVX2 code", Some(n(&j, "/differ") == 0.0), if n(&j, "/differ") == 0.0 { "the same bits".into() } else { format!("{} values differ", j["differ"]) }));
            }
            // without workers the second number would be the first one again
            let more = |v: String| if n(&j, "/threads") > 1.0 { format!(", {v} with {}", j["threads"]) } else { String::new() };
            tests.push(("RAM, reading", None, format!("{:.1} GB/s with 1 thread{}", n(&j, "/read_one"), more(format!("{:.1}", n(&j, "/read_all"))))));
            for e in j["experts"].as_array().into_iter().flatten() {
                tests.push(("CPU, one expert", None, format!("{}: {:.0} us with 1 thread{}", e["format"].as_str().unwrap_or(""), n(e, "/one"), more(format!("{:.0}", n(e, "/all"))))));
            }
        }
        Err(e) => tests.push(("CPU kernels", Some(false), e)),
    }
    if let Err(e) = &may {
        tests.push(("GPU kernels", Some(false), e.clone()));
    } else {
        eprintln!("testing the GPU ...");
        match apart("gpu", &own) {
            Ok(j) => {
                let bad = j["failed"].as_array().map_or(1, |f| f.len());
                rows.iter_mut().find(|r| r.0 == "Driver").unwrap().1 += &format!(", CUDA {}.{}", j["driver"].as_i64().unwrap_or(0) / 1000, j["driver"].as_i64().unwrap_or(0) % 1000 / 10);
                tests.push(("GPU kernels against FP32", Some(bad == 0), format!("{} kernels, {} checks passed, {bad} failed, worst cosine {:.7}", j["kernels"], j["passed"], n(&j, "/worst"))));
                for f in j["failed"].as_array().into_iter().flatten().take(5) {
                    tests.push(("", Some(false), f.as_str().unwrap_or("").split_whitespace().collect::<Vec<_>>().join(" ")));
                }
                tests.push(("GPU, the same product again and again", Some(n(&j, "/unstable") == 0.0), format!("{} rounds, {} wrong", j["products"], j["unstable"])));
                tests.push(("GPU, reading Q4_K weights", None, format!("{:.0} GB/s at core {} MHz, memory {} MHz, {} C", n(&j, "/weights"), j["busy"]["core"], j["busy"]["memory"], j["busy"]["celsius"])));
                tests.push(("PCIe", None, format!("{:.1} GB/s to the GPU, {:.1} back, {:.1} us for an empty round trip", n(&j, "/up"), n(&j, "/down"), n(&j, "/trip_us"))));
            }
            Err(e) => tests.push(("GPU kernels", Some(false), e)),
        }
    }
    let faults = Command::new("journalctl").args(["-k", "-b", "--no-pager", "-g", "NVRM: Xid", "-o", "cat"]).stderr(Stdio::null()).output().ok().filter(|o| o.status.success() || o.stdout.is_empty());
    if let Some(f) = faults {
        let f = String::from_utf8_lossy(&f.stdout).lines().filter(|l| l.contains("Xid")).count();
        tests.push(("GPU faults (Xid) since boot", if f == 0 { None } else { Some(false) }, if f == 0 { "none in the log that this user can read".into() } else { f.to_string() }));
    }
    tests.iter().for_each(|t| good &= t.1 != Some(false));

    // cells must not break the table
    let cell = |s: &str| s.replace('|', "/").replace('\n', " ");
    println!("### Pascaline doctor: {}\n", if good { "PASS" } else { "FAIL" });
    println!("| System | |\n|---|---|");
    rows.iter().for_each(|(k, v)| println!("| {k} | {} |", cell(v)));
    println!("\n| Test | Result | Details |\n|---|---|---|");
    tests.iter().for_each(|(k, ok, v)| println!("| {k} | {} | {} |", match ok { Some(true) => "PASS", Some(false) => "**FAIL**", None => "info" }, cell(v)));
    Ok(good)
}
