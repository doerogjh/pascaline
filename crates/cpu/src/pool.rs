//! The caller and a few workers, as many as `host::cores` finds useful: two on a CPU with four cores, one with two or three, none
//! with one.
use host::Isa;
use std::sync::Arc;
use std::sync::atomic::{AtomicBool, AtomicU64, AtomicUsize, Ordering::*};
use std::thread::{JoinHandle, Thread};
use std::time::{Duration, Instant};

type Task = *const (dyn Fn(usize) + Sync);

struct Shared {
    /// Number of the run, its tasks, and the next task that nobody took: 32, 16 and 16 bits. One value, so that a worker that
    /// comes too late cannot take a task of another run.
    ticket: AtomicU64,
    task: std::cell::UnsafeCell<Option<Task>>,
    done: AtomicUsize,
    stop: AtomicBool,
    panicked: AtomicBool,
}

unsafe impl Send for Shared {}
unsafe impl Sync for Shared {}

pub struct Pool {
    s: Arc<Shared>,
    workers: Vec<(Thread, Option<JoinHandle<()>>)>,
    /// Which kernels its work uses.
    pub isa: Isa,
}

/// Most tasks of one run.
const MANY: usize = u16::MAX as usize;

fn run_of(ticket: u64) -> u32 {
    (ticket >> 32) as u32
}

/// Takes tasks of run `run` until none is left.
fn work(s: &Shared, run: u32) {
    let mut t = s.ticket.load(Acquire);
    loop {
        if run_of(t) != run || t & 0xffff >= t >> 16 & 0xffff {
            return;
        }
        if let Err(now) = s.ticket.compare_exchange_weak(t, t + 1, AcqRel, Acquire) {
            t = now;
            continue;
        }
        // `run` waits for every task that was taken, so from here on the closure is alive
        let r = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| unsafe { (*(*s.task.get()).unwrap())((t & 0xffff) as usize) }));
        if r.is_err() {
            s.panicked.store(true, Relaxed);
        }
        s.done.fetch_add(1, Release);
        t = s.ticket.load(Acquire);
    }
}

impl Pool {
    pub fn new() -> Pool {
        let c = host::cores();
        // a core that nobody else needs may stay hot between the misses of one token
        Pool::with(host::isa(), &c.workers, c.pin, Duration::from_micros(if c.pin { 3500 } else { 50 }))
    }

    /// Workers for the given CPUs. Each spins for `hot` after its work, then it sleeps.
    pub fn with(isa: Isa, cpus: &[usize], pinned: bool, hot: Duration) -> Pool {
        let s = Arc::new(Shared {
            ticket: AtomicU64::new(0),
            task: std::cell::UnsafeCell::new(None),
            done: AtomicUsize::new(0),
            stop: AtomicBool::new(false),
            panicked: AtomicBool::new(false),
        });
        let workers = cpus
            .iter()
            .map(|&cpu| {
                let s = s.clone();
                let h = std::thread::Builder::new()
                    .name(format!("expert-{cpu}"))
                    .spawn(move || {
                        if pinned {
                            host::sys::pin(cpu);
                        }
                        let mut seen = 0;
                        loop {
                            let (mut spins, mut since) = (0u32, None);
                            while run_of(s.ticket.load(Acquire)) == seen {
                                // a `pause` takes 10 cycles on some CPUs and 140 on others, so the clock decides
                                spins += 1;
                                if spins % 64 == 0 && since.get_or_insert_with(Instant::now).elapsed() > hot { std::thread::park() } else { std::hint::spin_loop() }
                            }
                            seen = run_of(s.ticket.load(Acquire));
                            if s.stop.load(Relaxed) {
                                return;
                            }
                            work(&s, seen);
                        }
                    })
                    .expect("starting a worker thread");
                (h.thread().clone(), Some(h))
            })
            .collect();
        Pool { s, workers, isa }
    }

    /// Threads that compute, the caller included.
    pub fn threads(&self) -> usize {
        self.workers.len() + 1
    }

    /// Calls `f(0..n)` on all threads and returns when every call finished. It does not wait for a worker that has not begun:
    /// another program may be on its CPU, and the threads that run take over its share.
    pub fn run(&self, n: usize, f: &(dyn Fn(usize) + Sync)) {
        if self.workers.is_empty() {
            return (0..n).for_each(f);
        }
        let s = &*self.s;
        assert!(n <= MANY, "{n} tasks in one run");
        // all tasks of the run before are done, so nobody reads this now
        unsafe { *s.task.get() = Some(std::mem::transmute::<&(dyn Fn(usize) + Sync), Task>(f)) };
        s.done.store(0, Relaxed);
        let run = run_of(s.ticket.load(Relaxed)).wrapping_add(1);
        s.ticket.store((run as u64) << 32 | (n as u64) << 16, Release);
        for w in &self.workers {
            w.0.unpark();
        }
        work(s, run);
        let mut w = host::Wait::new();
        while s.done.load(Acquire) != n {
            w.turn();
        }
        assert!(!s.panicked.swap(false, Relaxed), "a CPU expert task panicked");
    }
}

impl Default for Pool {
    fn default() -> Self {
        Self::new()
    }
}

impl Drop for Pool {
    fn drop(&mut self) {
        self.s.stop.store(true, Relaxed);
        self.s.ticket.fetch_add(1 << 32, Release);
        for w in &mut self.workers {
            w.0.unpark();
            if let Some(h) = w.1.take() {
                let _ = h.join();
            }
        }
    }
}
