use crate::{MIB, Result};

/// A value in kB from a /proc file, in bytes.
fn proc_kb(file: &str, key: &str) -> Option<usize> {
    let s = std::fs::read_to_string(file).ok()?;
    let l = s.lines().find(|l| l.starts_with(key))?;
    Some(l.split_whitespace().nth(1)?.parse::<usize>().ok()? * 1024)
}

pub fn ram_available() -> usize {
    proc_kb("/proc/meminfo", "MemAvailable:").unwrap_or(0)
}
pub fn ram_total() -> usize {
    proc_kb("/proc/meminfo", "MemTotal:").unwrap_or(0)
}
/// (bytes of swap, bytes of it in use) of this computer.
pub fn swap() -> Option<(usize, usize)> {
    let total = proc_kb("/proc/meminfo", "SwapTotal:")?;
    Some((total, total - proc_kb("/proc/meminfo", "SwapFree:")?.min(total)))
}
/// Bytes of this process that the kernel moved to swap.
pub fn swapped() -> usize {
    proc_kb("/proc/self/status", "VmSwap:").unwrap_or(0)
}
pub fn rss() -> usize {
    proc_kb("/proc/self/status", "VmRSS:").unwrap_or(0)
}
/// (bytes read from disks, major page faults) of this process so far.
pub fn disk_reads() -> (u64, u64) {
    let io = std::fs::read_to_string("/proc/self/io").unwrap_or_default();
    let rd = io.lines().find_map(|l| l.strip_prefix("read_bytes: ")).and_then(|v| v.parse().ok()).unwrap_or(0);
    let st = std::fs::read_to_string("/proc/self/stat").unwrap_or_default();
    let fl = st.rsplit(')').next().and_then(|s| s.split_whitespace().nth(9)).and_then(|v| v.parse().ok()).unwrap_or(0);
    (rd, fl)
}

/// Restarts the program inside a user cgroup without swap. The weights barely compress, and where `swappiness` is high the
/// kernel would push them out. Needs no root. There the few threads of the engine also come before those of other programs, which
/// would hold up every token.
///
/// Containers and systems without systemd cannot do that. Then it says so, and the program runs as it is.
pub fn enter_no_swap_scope() -> Result<Option<String>> {
    const MARK: &str = "PASCALINE_SCOPE";
    let cg = std::fs::read_to_string("/proc/self/cgroup").unwrap_or_default();
    let dir = format!("/sys/fs/cgroup{}", cg.trim().strip_prefix("0::").unwrap_or("/"));
    if std::fs::read_to_string(format!("{dir}/memory.swap.max")).is_ok_and(|v| v.trim() == "0") {
        return Ok(None);
    }
    let without = |why: &str| Ok(if proc_kb("/proc/meminfo", "SwapTotal:").unwrap_or(0) == 0 { None } else { Some(format!("{why}, so the system may move the model to swap if RAM gets short")) });
    if std::env::var_os(MARK).is_some() {
        return without("systemd did not apply MemorySwapMax=0");
    }
    // `exec` cannot come back, so try it with nothing first
    let limits = ["--user", "--scope", "--quiet", "--collect", "-p", "MemorySwapMax=0", "-p", "CPUWeight=1000", "--"];
    let quiet = std::process::Stdio::null;
    if !std::process::Command::new("systemd-run").args(limits).arg("true").stdin(quiet()).stdout(quiet()).stderr(quiet()).status().is_ok_and(|s| s.success()) {
        return without("there is no systemd user session to forbid swap");
    }
    use std::os::unix::process::CommandExt;
    let exe = std::env::current_exe().map_err(|e| e.to_string())?;
    let e = std::process::Command::new("systemd-run")
        .args(limits)
        .arg(exe)
        .args(std::env::args_os().skip(1))
        .env(MARK, "1")
        .exec();
    Err(format!("systemd-run did not start: {e}"))
}

/// Page-aligned RAM, not pinned. It is backed by an anonymous file, so that a second process can map the same
/// pages through `/proc/<pid>/fd/<fd>`.
pub struct Ram {
    p: *mut u8,
    pub bytes: usize,
    pub fd: i32,
}

unsafe impl Send for Ram {}
unsafe impl Sync for Ram {}

impl Ram {
    pub fn new(bytes: usize) -> Result<Ram> {
        let bytes = bytes.max(1).next_multiple_of(2 * MIB);
        let err = |what: &str| format!("{what} {} MiB of RAM: {}", bytes / MIB, std::io::Error::last_os_error());
        unsafe {
            let fd = libc::memfd_create(c"pascaline experts".as_ptr(), libc::MFD_CLOEXEC);
            if fd < 0 || libc::ftruncate(fd, bytes as i64) != 0 {
                return Err(err("reserving"));
            }
            Ram::map(fd, bytes)
        }
    }
    pub fn attach(pid: u32, fd: i32, bytes: usize) -> Result<Ram> {
        let p = std::ffi::CString::new(format!("/proc/{pid}/fd/{fd}")).map_err(|e| e.to_string())?;
        let fd = unsafe { libc::open(p.as_ptr(), libc::O_RDWR | libc::O_CLOEXEC) };
        if fd < 0 {
            return Err(format!("the holder's memory did not open: {}", std::io::Error::last_os_error()));
        }
        Ram::map(fd, bytes)
    }
    fn map(fd: i32, bytes: usize) -> Result<Ram> {
        unsafe {
            let p = libc::mmap(std::ptr::null_mut(), bytes, libc::PROT_READ | libc::PROT_WRITE, libc::MAP_SHARED, fd, 0);
            if p == libc::MAP_FAILED {
                libc::close(fd);
                return Err(format!("mapping {} MiB of RAM: {}", bytes / MIB, std::io::Error::last_os_error()));
            }
            libc::madvise(p, bytes, libc::MADV_HUGEPAGE);
            Ok(Ram { p: p.cast(), bytes, fd })
        }
    }
    pub fn at(&self, off: usize) -> *mut u8 {
        assert!(off < self.bytes);
        unsafe { self.p.add(off) }
    }
}

impl Drop for Ram {
    fn drop(&mut self) {
        unsafe {
            libc::munmap(self.p.cast(), self.bytes);
            libc::close(self.fd);
        }
    }
}
