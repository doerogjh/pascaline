//! Which cores the program may use, and which of them get the worker threads.
#[cfg(any(unix, test))]
use std::path::Path;
use std::sync::OnceLock;

/// Most threads that compute experts, the one that asks included. The work is limited by the speed of RAM: here, with two
/// memory channels and four cores, three threads read 29.4 GB/s and four 26.9. More are for CPUs with more channels or
/// without AVX2.
const MOST: usize = 6;

#[derive(Clone, Debug, PartialEq)]
pub struct Cores {
    /// CPUs (hardware threads) of this computer.
    pub total: usize,
    /// The ones this process may use. Containers and `taskset` take some away.
    pub allowed: Vec<usize>,
    /// Physical cores among them: performance cores, and the slower ones of hybrid CPUs.
    pub fast: usize,
    pub slow: usize,
    /// CPUs' worth of time that the control group grants, if it is limited.
    pub quota: Option<f64>,
    /// Cores to plan with: allowed, not slower than others, and paid for by the quota.
    pub usable: usize,
    /// The CPU of every worker thread. The thread that asks for the work computes too.
    pub workers: Vec<usize>,
    /// Workers stay on their CPU. With few cores the system decides better.
    pub pin: bool,
}

/// "0-3,8" as numbers.
fn list(s: &str) -> Vec<usize> {
    let mut v = vec![];
    for p in s.trim().split(',') {
        let (a, b) = p.split_once('-').unwrap_or((p, p));
        if let (Ok(a), Ok(b)) = (a.trim().parse::<usize>(), b.trim().parse::<usize>()) {
            v.extend(a..=b);
        }
    }
    v
}

fn allowed() -> Vec<usize> {
    let v = crate::sys::allowed_cpus();
    if v.is_empty() { (0..std::thread::available_parallelism().map_or(1, |n| n.get())).collect() } else { v }
}

/// The tightest CPU limit of the control group and those above it.
#[cfg(any(unix, test))]
fn quota(root: &Path, group: &str) -> Option<f64> {
    let mut least: Option<f64> = None;
    let mut d = root.join(group.trim_start_matches('/'));
    loop {
        let read = |f: &str| std::fs::read_to_string(d.join(f)).ok();
        let found = match read("cpu.max") {
            Some(t) => t.trim().split_once(' ').and_then(|(q, p)| Some(q.parse::<f64>().ok()? / p.parse::<f64>().ok()?)),
            // the first version of control groups
            None => read("cpu.cfs_quota_us").zip(read("cpu.cfs_period_us")).and_then(|(q, p)| Some(q.trim().parse::<f64>().ok()? / p.trim().parse::<f64>().ok()?)),
        };
        if let Some(q) = found.filter(|q| *q > 0.0) {
            least = Some(least.map_or(q, |l| l.min(q)));
        }
        if d == root || !d.pop() {
            return least;
        }
    }
}

/// The first CPU of a physical core.
struct Core {
    /// Which cores share its cache of the third level.
    near: usize,
    cpu: usize,
    /// Slower than others.
    slow: bool,
}

/// `devices` is /sys/devices.
#[cfg(any(unix, test))]
fn look(devices: &Path, total: usize, allowed: Vec<usize>, quota: Option<f64>) -> Cores {
    let read = |p: String| std::fs::read_to_string(devices.join(p)).ok();
    let atoms = read("cpu_atom/cpus".into()).map_or(vec![], |s| list(&s));
    let clock = |c: usize| read(format!("system/cpu/cpu{c}/cpufreq/cpuinfo_max_freq")).and_then(|s| s.trim().parse::<f64>().ok());
    let top = allowed.iter().filter_map(|&c| clock(c)).fold(0.0, f64::max);
    let mut all = vec![];
    let mut seen: Vec<usize> = vec![];
    for &c in &allowed {
        if seen.contains(&c) {
            continue;
        }
        let of = |f: &str| read(format!("system/cpu/cpu{c}/{f}")).map(|s| list(&s)).filter(|v| v.contains(&c));
        let twins = of("topology/core_cpus_list").or_else(|| of("topology/thread_siblings_list")).unwrap_or(vec![c]);
        let near = of("cache/index3/shared_cpu_list").map_or(0, |v| v[0]);
        seen.extend(twins);
        // hybrid Intel names its efficiency cores; the compact cores of AMD only have lower clocks
        let slow = atoms.contains(&c) || clock(c).is_some_and(|f| f < 0.75 * top);
        all.push(Core { near, cpu: c, slow });
    }
    plan(all, total, allowed, quota)
}

/// `cores`: the hardware threads of every core and how fast its kind is. `caches`: the CPUs that share one.
#[cfg(any(windows, test))]
fn arrange(cores: Vec<(Vec<usize>, u8)>, caches: &[Vec<usize>], total: usize, allowed: Vec<usize>) -> Cores {
    let mine: Vec<_> = cores.iter().filter_map(|(c, kind)| Some((*c.iter().find(|c| allowed.contains(c))?, *kind))).collect();
    let top = mine.iter().map(|c| c.1).max().unwrap_or(0);
    let near = |cpu: usize| caches.iter().find(|c| c.contains(&cpu)).map_or(0, |c| c[0]);
    let mut all: Vec<Core> = mine.iter().map(|&(cpu, kind)| Core { near: near(cpu), cpu, slow: kind < top }).collect();
    if all.is_empty() {
        all = allowed.iter().map(|&cpu| Core { near: 0, cpu, slow: false }).collect();
    }
    plan(all, total, allowed, None)
}

fn plan(mut all: Vec<Core>, total: usize, allowed: Vec<usize>, quota: Option<f64>) -> Cores {
    let slow = all.iter().filter(|c| c.slow).count();
    let fast = all.len() - slow;
    // a slow core would finish its last piece late; two fast ones do better alone
    if fast >= 2 {
        all.retain(|c| !c.slow);
    }
    all.sort_unstable_by_key(|c| (c.near, c.cpu));
    let usable = quota.map_or(all.len(), |q| all.len().min(q.ceil() as usize)).max(1);
    // one core stays free for everything else, as soon as there are three
    let threads = match usable {
        1 => 1,
        2 | 3 => 2,
        n => (n - 1).min(MOST),
    };
    // the last ones: the first CPUs serve most interrupts, and neighbours share a cache
    let workers = all[all.len() - (threads - 1)..].iter().map(|c| c.cpu).collect();
    Cores { total, allowed, fast, slow, quota, usable, workers, pin: usable >= 4 }
}

#[cfg(unix)]
fn here() -> Cores {
    let total = std::fs::read_to_string("/sys/devices/system/cpu/online").map_or(0, |s| list(&s).len());
    let a = allowed();
    let g = std::fs::read_to_string("/proc/self/cgroup").unwrap_or_default();
    let v2 = g.lines().find_map(|l| l.strip_prefix("0::"));
    let v1 = g.lines().find_map(|l| l.split_once(':').and_then(|l| l.1.split_once(':')).filter(|l| l.0.split(',').any(|c| c == "cpu")).map(|l| l.1));
    let q = match (v1, v2) {
        (Some(g), _) => quota(Path::new("/sys/fs/cgroup/cpu"), g),
        (_, g) => quota(Path::new("/sys/fs/cgroup"), g.unwrap_or("/")),
    };
    look(Path::new("/sys/devices"), total.max(a.len()), a, q)
}

#[cfg(windows)]
fn here() -> Cores {
    let (c, a) = (crate::sys::cores(), allowed());
    arrange(c, &crate::sys::shared_caches(), crate::sys::cpu_times().len().saturating_sub(1).max(a.len()), a)
}

/// Asked once, by the first thread that wants to know, before any thread is moved to a CPU of its own.
pub fn cores() -> &'static Cores {
    static C: OnceLock<Cores> = OnceLock::new();
    C.get_or_init(|| {
        let mut c = here();
        // the owner knows better
        let own = std::env::var("PASCALINE_CPUS").ok().or_else(|| crate::config::get().ok().and_then(|c| c.cpus.clone()));
        if let Some(l) = own {
            c.workers = list(&l).into_iter().filter(|w| c.allowed.contains(w)).collect();
            c.pin = true;
        }
        c
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    /// A copy of the files in /sys/devices that `look` reads. (CPU, its core's CPUs, its cache's CPUs, highest clock)
    fn fake(name: &str, cpus: &[(usize, &str, &str, usize)], atoms: &str) -> std::path::PathBuf {
        let d = std::env::temp_dir().join(format!("pascaline-cores-{}-{name}", std::process::id()));
        for (c, twins, near, mhz) in cpus {
            let c = d.join(format!("system/cpu/cpu{c}"));
            for (f, t) in [("topology/core_cpus_list", twins.to_string()), ("cache/index3/shared_cpu_list", near.to_string()), ("cpufreq/cpuinfo_max_freq", format!("{}000", mhz))] {
                std::fs::create_dir_all(c.join(f).parent().unwrap()).unwrap();
                std::fs::write(c.join(f), t + "\n").unwrap();
            }
        }
        if !atoms.is_empty() {
            std::fs::create_dir_all(d.join("cpu_atom")).unwrap();
            std::fs::write(d.join("cpu_atom/cpus"), atoms).unwrap();
        }
        d
    }

    fn asked(d: &Path, total: usize, allowed: &[usize], quota: Option<f64>) -> (usize, Vec<usize>, bool) {
        let c = look(d, total, allowed.to_vec(), quota);
        (c.usable, c.workers, c.pin)
    }

    #[test]
    fn workers_for_every_kind_of_cpu() {
        // Zen 2 with four cores in two groups
        let near = |c: usize| if c % 4 < 2 { "0-1,4-5" } else { "2-3,6-7" };
        let twins = ["0,4", "1,5", "2,6", "3,7"];
        let r3: Vec<_> = (0..8).map(|c| (c, twins[c % 4], near(c), 3900)).collect();
        let d = fake("zen2x4", &r3, "");
        let all: Vec<usize> = (0..8).collect();
        assert_eq!(asked(&d, 8, &all, None), (4, vec![2, 3], true));
        // taskset: one CPU, both threads of one core, two cores, three
        assert_eq!(asked(&d, 8, &[0], None), (1, vec![], false));
        assert_eq!(asked(&d, 8, &[0, 4], None), (1, vec![], false));
        assert_eq!(asked(&d, 8, &[0, 1], None), (2, vec![1], false));
        assert_eq!(asked(&d, 8, &[1, 5, 6, 7], None), (3, vec![7], false));
        // a container that may use every core, but only for a while
        assert_eq!(asked(&d, 8, &all, Some(1.0)), (1, vec![], false));
        assert_eq!(asked(&d, 8, &all, Some(1.5)), (2, vec![3], false));
        assert_eq!(asked(&d, 8, &all, Some(9.0)), (4, vec![2, 3], true));
        // Core i7-12700: eight P cores with two threads each, four E cores
        let two: Vec<String> = (0..8).map(|c| format!("{}-{}", 2 * c, 2 * c + 1)).collect();
        let one: Vec<String> = (16..20).map(|c| c.to_string()).collect();
        let i7: Vec<_> = (0..20).map(|c| if c < 16 { (c, &two[c / 2][..], "0-19", 4900) } else { (c, &one[c - 16][..], "0-19", 3600) }).collect();
        let d = fake("i7", &i7, "16-19\n");
        let all: Vec<usize> = (0..20).collect();
        let c = look(&d, 20, all, None);
        assert_eq!((c.fast, c.slow, c.usable, c.workers), (8, 4, 8, vec![6, 8, 10, 12, 14]));
        // only its E cores
        assert_eq!(asked(&d, 20, &[16, 17, 18, 19], None), (4, vec![18, 19], true));
        // one P core and the E cores: too few fast ones to leave the others out
        assert_eq!(asked(&d, 20, &[0, 1, 16, 17, 18, 19], None).0, 5);
        // Core i3-3220: two cores, four threads
        let i3 = fake("i3", &[(0, "0,2", "0-3", 3300), (1, "1,3", "0-3", 3300), (2, "0,2", "0-3", 3300), (3, "1,3", "0-3", 3300)], "");
        assert_eq!(asked(&i3, 4, &[0, 1, 2, 3], None), (2, vec![1], false));
        // a virtual machine that shows nothing
        let none = Path::new("/nonexistent");
        assert_eq!(asked(none, 1, &[0], None), (1, vec![], false));
        assert_eq!(asked(none, 2, &[0, 1], None), (2, vec![1], false));
        assert_eq!(asked(none, 64, &(0..64).collect::<Vec<_>>(), None), (64, vec![59, 60, 61, 62, 63], true));
        for n in ["zen2x4", "i7", "i3"] {
            std::fs::remove_dir_all(std::env::temp_dir().join(format!("pascaline-cores-{}-{n}", std::process::id()))).unwrap();
        }
    }

    #[test]
    fn workers_as_windows_describes_the_cpu() {
        let of = |cores: Vec<(Vec<usize>, u8)>, caches: &[Vec<usize>], allowed: &[usize]| {
            let c = arrange(cores, caches, 20, allowed.to_vec());
            (c.fast, c.slow, c.usable, c.workers)
        };
        let all: Vec<usize> = (0..20).collect();
        // the same Core i7-12700 and Zen 2 as above
        let i7: Vec<_> = (0..8).map(|c| (vec![2 * c, 2 * c + 1], 1)).chain((16..20).map(|c| (vec![c], 0))).collect();
        assert_eq!(of(i7.clone(), std::slice::from_ref(&all), &all), (8, 4, 8, vec![6, 8, 10, 12, 14]));
        assert_eq!(of(i7, &[], &[1, 16, 17, 18, 19]).2, 5);
        let zen: Vec<_> = (0..4).map(|c| (vec![2 * c, 2 * c + 1], 0)).collect();
        assert_eq!(of(zen.clone(), &[vec![0, 1, 2, 3], vec![4, 5, 6, 7]], &all[..8]), (4, 0, 4, vec![4, 6]));
        assert_eq!(of(zen, &[], &[3]), (1, 0, 1, vec![]));
        // a system that tells nothing
        assert_eq!(of(vec![], &[], &[0, 1]), (2, 0, 2, vec![1]));
    }

    #[test]
    fn limits_of_control_groups() {
        let d = std::env::temp_dir().join(format!("pascaline-quota-{}", std::process::id()));
        std::fs::create_dir_all(d.join("a/b")).unwrap();
        std::fs::write(d.join("a/cpu.max"), "150000 100000\n").unwrap();
        std::fs::write(d.join("a/b/cpu.max"), "max 100000\n").unwrap();
        assert_eq!(quota(&d, "/a/b"), Some(1.5));
        std::fs::write(d.join("a/b/cpu.max"), "50000 100000\n").unwrap();
        assert_eq!(quota(&d, "/a/b"), Some(0.5));
        assert_eq!(quota(&d, "/"), None);
        std::fs::remove_dir_all(&d).unwrap();
    }

    #[test]
    fn lists_of_cpus() {
        assert_eq!(list("0-2,8,10-11\n"), [0, 1, 2, 8, 10, 11]);
        assert_eq!(list(""), Vec::<usize>::new());
    }

    #[test]
    fn this_computer() {
        let c = cores();
        println!("{c:?}");
        assert!(!c.allowed.is_empty() && c.usable >= 1 && c.workers.len() < MOST.max(c.allowed.len()));
    }
}
