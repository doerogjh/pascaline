//! What the monitoring page and the terminal show beside the live numbers: a short history of the PC and the last requests.
use crate::Server;
use crate::worker::Usage;
use serde_json::{Value as Json, json};
use std::collections::VecDeque;
use std::sync::{Arc, Mutex};
use std::time::{Duration, Instant, SystemTime, UNIX_EPOCH};

/// One sample a second, ten minutes of them.
const SAMPLES: usize = 600;
const REQUESTS: usize = 50;

#[derive(Clone, Copy, Default)]
pub struct Sample {
    pub celsius: u32,
    pub watts: u32,
    pub gpu: u32,
    /// Percent of all CPUs.
    pub cpu: f64,
    pub vram: usize,
    /// RAM that programs could still get.
    pub ram: usize,
    /// Tokens per second right now, zero while nothing is written or read.
    pub decode: f64,
    pub prefill: f64,
}

#[derive(Clone)]
pub struct Asked {
    /// Seconds since 1970.
    pub at: u64,
    pub model: String,
    pub usage: Usage,
    pub error: Option<String>,
}

#[derive(Default)]
pub struct Monitor {
    pub samples: VecDeque<Sample>,
    pub requests: VecDeque<Asked>,
    /// Percent of the time that each CPU worked during the last second.
    pub cpus: Vec<f64>,
}

/// Percent of the time that each CPU worked between two looks at their busy and total times.
fn busy(before: &[(u64, u64)], now: &[(u64, u64)]) -> Vec<f64> {
    now.iter().zip(before).map(|(n, b)| 100.0 * n.0.saturating_sub(b.0) as f64 / n.1.saturating_sub(b.1).max(1) as f64).collect()
}

impl Monitor {
    pub fn asked(&mut self, model: &str, usage: Usage, error: Option<String>) {
        // most prompts are read between two samples: they get their speed afterwards, at the second in which they were read
        let ago = (usage.make_ms / 1e3) as usize + 1;
        if usage.read_ms > 0.0 && usage.prompt > usage.cached && self.samples.len() >= ago {
            let i = self.samples.len() - ago;
            self.samples[i].prefill = self.samples[i].prefill.max(usage.read_speed());
        }
        let at = SystemTime::now().duration_since(UNIX_EPOCH).map_or(0, |d| d.as_secs());
        self.requests.push_back(Asked { at, model: model.into(), usage, error });
        if self.requests.len() > REQUESTS {
            self.requests.pop_front();
        }
    }

    pub fn json(&self) -> Json {
        let of = |f: &dyn Fn(&Sample) -> Json| self.samples.iter().map(f).collect::<Vec<_>>();
        let round = |v: f64| json!((v * 10.0).round() / 10.0);
        json!({
            "samples": {
                "celsius": of(&|s| s.celsius.into()), "watts": of(&|s| s.watts.into()), "gpu": of(&|s| s.gpu.into()), "cpu": of(&|s| round(s.cpu)),
                "vram": of(&|s| s.vram.into()), "ram": of(&|s| s.ram.into()), "decode": of(&|s| round(s.decode)), "prefill": of(&|s| round(s.prefill)),
            },
            "requests": self.requests.iter().rev().map(|r| {
                let u = &r.usage;
                json!({"at": r.at, "model": r.model, "prompt": u.prompt, "cached": u.cached, "made": u.made, "prefill_tok_s": round(u.read_speed()), "decode_tok_s": round(u.make_speed()), "ttft_ms": u.wait_ms + u.read_ms, "error": r.error})
            }).collect::<Vec<_>>(),
        })
    }
}

/// Takes the samples for as long as the server exists.
pub fn watch(s: &Arc<Server>) {
    let s = Arc::downgrade(s);
    std::thread::spawn(move || {
        let (mut before, mut was, mut at) = (host::sys::cpu_times(), None, Instant::now());
        loop {
            std::thread::sleep(Duration::from_secs(1));
            let Some(s) = s.upgrade() else { return };
            let (now, r) = (host::sys::cpu_times(), s.sensors.read());
            let each = busy(&before, &now);
            before = now;
            let l = s.engine.shared.live.lock().unwrap();
            let (decode, reading) = (if l.running > 0 && l.reading.is_none() { l.speed } else { 0.0 }, l.reading);
            drop(l);
            // the same prompt a second ago tells how fast it is read
            let prefill = match (was, reading) {
                (Some((a, of)), Some((b, n))) if of == n && b > a => (b - a) as f64 / at.elapsed().as_secs_f64(),
                _ => 0.0,
            };
            (was, at) = (reading, Instant::now());
            let mut m = s.monitor.lock().unwrap();
            m.samples.push_back(Sample { celsius: r.celsius, watts: r.watts, gpu: r.load, cpu: each.first().copied().unwrap_or(0.0), vram: r.vram_total - r.vram_free, ram: memory::ram_available(), decode, prefill });
            m.cpus = each.into_iter().skip(1).collect();
            if m.samples.len() > SAMPLES {
                m.samples.pop_front();
            }
        }
    });
}

/// For the field of the server.
pub type Shared = Mutex<Monitor>;

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn load_of_the_cpus() {
        let (a, b) = ([(200, 1000), (100, 500)], [(300, 1200), (200, 600)]);
        assert_eq!(busy(&a, &b), [50.0, 100.0]);
        assert_eq!(busy(&a, &a), [0.0, 0.0]);
    }

    #[test]
    fn old_requests_go() {
        let mut m = Monitor::default();
        (0..60).for_each(|i| m.asked("m", Usage { prompt: i, ..Default::default() }, None));
        let j = m.json();
        assert_eq!(j["requests"].as_array().unwrap().len(), REQUESTS);
        assert_eq!(j["requests"][0]["prompt"], 59);
    }

    #[test]
    fn short_prompts_are_seen() {
        let mut m = Monitor { samples: (0..5).map(|_| Sample::default()).collect(), ..Default::default() };
        m.asked("m", Usage { prompt: 110, cached: 10, read_ms: 200.0, make_ms: 2100.0, ..Default::default() }, None);
        assert_eq!(m.samples.iter().map(|s| s.prefill).collect::<Vec<_>>(), [0.0, 0.0, 500.0, 0.0, 0.0]);
        // written for longer than the history lasts
        m.asked("m", Usage { prompt: 9, read_ms: 1.0, make_ms: 9e9, ..Default::default() }, None);
        assert_eq!(m.samples.iter().filter(|s| s.prefill > 0.0).count(), 1);
    }
}
