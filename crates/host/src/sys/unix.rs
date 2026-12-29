use super::{NoLibrary, Signal};
use std::ffi::{CStr, CString, c_void};
use std::fs::File;
use std::io::Result;
use std::os::fd::AsRawFd;
use std::os::unix::fs::{FileExt, MetadataExt, OpenOptionsExt};
use std::path::Path;

/// A library that stays loaded until the program ends.
#[derive(Clone, Copy)]
pub struct Library(*mut c_void);

impl Library {
    pub fn open(name: &str) -> std::result::Result<Library, NoLibrary> {
        let c = CString::new(name).map_err(|e| NoLibrary { missing: true, why: e.to_string() })?;
        unsafe {
            let h = libc::dlopen(c.as_ptr(), libc::RTLD_NOW);
            if h.is_null() {
                let why = CStr::from_ptr(libc::dlerror()).to_string_lossy().into_owned();
                return Err(NoLibrary { missing: why.contains("No such file"), why });
            }
            Ok(Library(h))
        }
    }
    /// Null if there is nothing of this name.
    pub fn get(self, name: &CStr) -> *mut c_void {
        unsafe { libc::dlsym(self.0, name.as_ptr()) }
    }
}

/// Ends the process at once, without anything that an orderly end does.
pub fn exit_now(code: i32) -> ! {
    unsafe { libc::_exit(code) }
}

pub fn read_at(f: &File, b: &mut [u8], at: u64) -> Result<usize> {
    f.read_at(b, at)
}

/// Opens a file for reads that go past the page cache: whole pages at places that are multiples of a page, into aligned memory.
pub fn open_direct(p: &Path) -> Result<File> {
    std::fs::OpenOptions::new().read(true).custom_flags(libc::O_DIRECT).open(p)
}

/// The next reads are all over the file, so reading ahead would be in vain.
pub fn expect_random(f: &File) {
    unsafe { libc::posix_fadvise(f.as_raw_fd(), 0, 0, libc::POSIX_FADV_RANDOM) };
}

/// Drops a part of a file from the page cache.
pub fn forget(f: &File, at: u64, bytes: usize) {
    unsafe { libc::posix_fadvise(f.as_raw_fd(), at as i64, bytes as i64, libc::POSIX_FADV_DONTNEED) };
}

/// Whether this is a file, and no link to one, that belongs to the user of this process.
pub fn own_file(p: &Path) -> bool {
    std::fs::symlink_metadata(p).is_ok_and(|m| m.is_file() && m.uid() == unsafe { libc::geteuid() })
}

/// Free bytes on the disk with this directory, for a user without special rights.
pub fn disk_free(dir: &Path) -> Option<u64> {
    let c = CString::new(dir.to_str()?).ok()?;
    let mut s: libc::statvfs = unsafe { std::mem::zeroed() };
    if unsafe { libc::statvfs(c.as_ptr(), &mut s) } == 0 { Some(s.f_bavail * s.f_frsize) } else { None }
}

/// The CPUs in this thread's affinity mask.
pub fn allowed_cpus() -> Vec<usize> {
    // room for 16384 CPUs: the call fails if the kernel's mask is longer than the buffer
    let mut m = [0u64; 256];
    let n = unsafe { libc::sched_getaffinity(0, size_of_val(&m), m.as_mut_ptr().cast()) };
    if n == 0 { (0..m.len() * 64).filter(|c| m[c / 64] >> (c % 64) & 1 == 1).collect() } else { vec![] }
}

/// Keeps the calling thread on one CPU.
pub fn pin(cpu: usize) {
    unsafe {
        let mut c: libc::cpu_set_t = std::mem::zeroed();
        if cpu < libc::CPU_SETSIZE as usize {
            libc::CPU_SET(cpu, &mut c);
            libc::sched_setaffinity(0, size_of::<libc::cpu_set_t>(), &c);
        }
    }
}

/// Linux adds 50 us to every sleep unless a thread asks for more precision.
pub fn precise_sleep() {
    unsafe { libc::prctl(libc::PR_SET_TIMERSLACK, 1000 as libc::c_ulong, 0, 0, 0) };
}

/// Busy and total time of all CPUs together, then of each one.
pub fn cpu_times() -> Vec<(u64, u64)> {
    ticks(&std::fs::read_to_string("/proc/stat").unwrap_or_default())
}

fn ticks(stat: &str) -> Vec<(u64, u64)> {
    let of = |l: &str| {
        // user nice system idle iowait irq softirq steal; guests are part of user
        let v: Vec<u64> = l.split_whitespace().skip(1).take(8).filter_map(|n| n.parse().ok()).collect();
        let all: u64 = v.iter().sum();
        (all - v.get(3).unwrap_or(&0) - v.get(4).unwrap_or(&0), all)
    };
    stat.lines().take_while(|l| l.starts_with("cpu")).map(of).collect()
}

/// Seconds since 1970 as year, month, day, hour, minute, second in local time.
pub fn local_time(at: i64) -> [i32; 6] {
    unsafe {
        let mut t: libc::tm = std::mem::zeroed();
        libc::localtime_r(&(at as libc::time_t), &mut t);
        [t.tm_year + 1900, t.tm_mon + 1, t.tm_mday, t.tm_hour, t.tm_min, t.tm_sec]
    }
}

pub fn os_name() -> String {
    let t = std::fs::read_to_string("/etc/os-release").unwrap_or_default();
    let name = t.lines().find_map(|l| l.strip_prefix("PRETTY_NAME=")).unwrap_or("Linux").trim_matches('"').to_string();
    let kernel = std::fs::read_to_string("/proc/sys/kernel/osrelease").unwrap_or_default();
    format!("{name}, kernel {}", kernel.trim())
}

fn window() -> Option<libc::winsize> {
    let mut w: libc::winsize = unsafe { std::mem::zeroed() };
    let ok = unsafe { libc::ioctl(1, libc::TIOCGWINSZ, &mut w) } == 0;
    if ok && w.ws_col > 0 && w.ws_row > 0 { Some(w) } else { None }
}

/// Columns and lines of the terminal.
pub fn terminal_size() -> Option<(usize, usize)> {
    window().map(|w| (w.ws_col.into(), w.ws_row.into()))
}

/// How many times as high as wide a character is, where the terminal tells its size in pixels.
pub fn terminal_shape() -> Option<f64> {
    let w = window().filter(|w| w.ws_xpixel > 0 && w.ws_ypixel > 0)?;
    Some(f64::from(w.ws_ypixel) / f64::from(w.ws_row) / (f64::from(w.ws_xpixel) / f64::from(w.ws_col)))
}

/// Whether the terminal understands colors and the other escape codes.
pub fn terminal_codes() -> bool {
    std::env::var("TERM").is_ok_and(|t| t != "dumb")
}

/// Writes to the standard output at once, past every lock and buffer.
pub fn write_now(t: &[u8]) {
    unsafe { libc::write(1, t.as_ptr().cast(), t.len()) };
}

/// Signals that come to a thread which waits for them instead of ending the program.
#[derive(Clone, Copy)]
pub struct Signals(libc::sigset_t);

impl Signals {
    /// To be called before any thread is started: they inherit it. `suspend`: Ctrl+Z too, for those who can handle it.
    pub fn block(suspend: bool) -> Signals {
        unsafe {
            let mut s: libc::sigset_t = std::mem::zeroed();
            libc::sigemptyset(&mut s);
            [libc::SIGINT, libc::SIGTERM, libc::SIGHUP, libc::SIGQUIT].iter().chain(suspend.then_some(&libc::SIGTSTP)).for_each(|&n| {
                libc::sigaddset(&mut s, n);
            });
            libc::pthread_sigmask(libc::SIG_BLOCK, &s, std::ptr::null_mut());
            Signals(s)
        }
    }
    /// Waits at most so many milliseconds.
    pub fn wait(&self, ms: u32) -> Option<Signal> {
        let t = libc::timespec { tv_sec: (ms / 1000).into(), tv_nsec: i64::from(ms % 1000) * 1_000_000 };
        match unsafe { libc::sigtimedwait(&self.0, std::ptr::null_mut(), &t) } {
            libc::SIGTSTP => Some(Signal::Suspend),
            n if n > 0 => Some(Signal::Stop),
            _ => None,
        }
    }
}

/// Stops this process until the shell continues it.
pub fn suspend() {
    unsafe { libc::raise(libc::SIGSTOP) };
}

/// What ended a process, if it did not end by itself.
pub fn crash(s: &std::process::ExitStatus) -> Option<String> {
    let n = std::os::unix::process::ExitStatusExt::signal(s)?;
    let what = match n {
        libc::SIGILL => " (illegal instruction)",
        libc::SIGKILL => " (killed)",
        libc::SIGSEGV => " (segmentation fault)",
        _ => "",
    };
    Some(format!("signal {n}{what}"))
}

/// Puts another program in the place of this one. Comes back only with an error.
pub fn become_program(c: &mut std::process::Command) -> std::io::Error {
    std::os::unix::process::CommandExt::exec(c)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn times_of_the_cpus() {
        let a = ticks("cpu  100 0 100 700 100 0 0 0 50 0\ncpu0 50 0 50 350 50 0 0 0 0 0\nintr 5\n");
        assert_eq!(a, [(200, 1000), (100, 500)]);
    }
}
