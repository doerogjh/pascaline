//! Waiting for something that takes microseconds, such as the GPU or another thread.
use crate::cores;
use std::time::Duration;

/// How long a wait with few cores spins before it lets others run.
const SHORT: u32 = 500;

/// One wait. With four cores and more it spins, which reacts fastest. With two or three it gives its core away after a moment.
/// With one it never spins: whatever it waits for may need this very core.
pub struct Wait {
    cores: usize,
    turns: u32,
}

impl Wait {
    #[inline]
    pub fn new() -> Wait {
        Wait { cores: cores().usable, turns: 0 }
    }

    /// Call between two looks.
    #[inline]
    pub fn turn(&mut self) {
        self.turns = self.turns.saturating_add(1);
        match self.cores {
            0 | 1 => nap(),
            2 | 3 if self.turns > SHORT => std::thread::yield_now(),
            _ => std::hint::spin_loop(),
        }
    }
}

impl Default for Wait {
    fn default() -> Self {
        Self::new()
    }
}

/// Sleeps for about 20 us, on Windows for as short as its timers allow.
fn nap() {
    thread_local!(static PRECISE: () = crate::sys::precise_sleep());
    PRECISE.with(|_| ());
    std::thread::sleep(Duration::from_micros(20));
}
