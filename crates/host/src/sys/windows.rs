use super::{NoLibrary, Signal};
use std::ffi::{CStr, OsStr, c_void};
use std::fs::File;
use std::io::Result;
use std::os::windows::ffi::OsStrExt;
use std::os::windows::fs::{FileExt, OpenOptionsExt};
use std::path::Path;
use std::sync::{Condvar, Mutex};
use std::time::Duration;

type Handle = *mut c_void;

#[repr(C)]
#[derive(Clone, Copy, Default)]
struct SystemTime {
    year: u16,
    month: u16,
    weekday: u16,
    day: u16,
    hour: u16,
    minute: u16,
    second: u16,
    ms: u16,
}

#[repr(C)]
#[derive(Default)]
struct ScreenBuffer {
    size: [i16; 2],
    cursor: [i16; 2],
    colors: u16,
    /// Left, top, right, bottom.
    window: [i16; 4],
    largest: [i16; 2],
}

/// Times of one CPU in units of 100 ns.
#[repr(C)]
#[derive(Clone, Copy, Default)]
struct Processor {
    idle: i64,
    /// Contains the idle time.
    kernel: i64,
    user: i64,
    deferred: i64,
    interrupt: i64,
    interrupts: u32,
}

#[repr(C)]
struct Version {
    size: u32,
    major: u32,
    minor: u32,
    build: u32,
    platform: u32,
    pack: [u16; 128],
}

#[link(name = "kernel32")]
unsafe extern "system" {
    fn LoadLibraryExW(name: *const u16, file: Handle, flags: u32) -> Handle;
    fn GetProcAddress(lib: Handle, name: *const std::ffi::c_char) -> *mut c_void;
    fn GetCurrentProcess() -> Handle;
    fn GetCurrentThread() -> Handle;
    fn TerminateProcess(process: Handle, code: u32) -> i32;
    fn GetDiskFreeSpaceExW(dir: *const u16, mine: *mut u64, total: *mut u64, free: *mut u64) -> i32;
    fn GetProcessAffinityMask(process: Handle, own: *mut usize, all: *mut usize) -> i32;
    fn SetThreadAffinityMask(thread: Handle, mask: usize) -> usize;
    fn FileTimeToSystemTime(from: *const u64, to: *mut SystemTime) -> i32;
    fn SystemTimeToTzSpecificLocalTime(zone: *const c_void, from: *const SystemTime, to: *mut SystemTime) -> i32;
    fn GetStdHandle(which: u32) -> Handle;
    fn GetConsoleMode(console: Handle, mode: *mut u32) -> i32;
    fn SetConsoleMode(console: Handle, mode: u32) -> i32;
    fn GetConsoleScreenBufferInfo(console: Handle, to: *mut ScreenBuffer) -> i32;
    fn WriteFile(file: Handle, from: *const u8, bytes: u32, written: *mut u32, overlapped: *mut c_void) -> i32;
    fn SetConsoleCtrlHandler(handler: Option<unsafe extern "system" fn(u32) -> i32>, add: i32) -> i32;
    fn GetLogicalProcessorInformationEx(kind: u32, to: *mut u8, bytes: *mut u32) -> i32;
}

#[link(name = "ntdll")]
unsafe extern "system" {
    fn NtQuerySystemInformation(class: u32, to: *mut Processor, bytes: u32, used: *mut u32) -> i32;
    fn RtlGetVersion(v: *mut Version) -> i32;
}

const OUTPUT: u32 = -11i32 as u32;

fn wide(s: &OsStr) -> Vec<u16> {
    s.encode_wide().chain([0]).collect()
}

/// A library that stays loaded until the program ends.
#[derive(Clone, Copy)]
pub struct Library(Handle);

impl Library {
    /// A name alone is only looked for in the system's own directory, where the driver puts its libraries: a file of the same name
    /// next to the program or in the current directory is not to be trusted. With a path, the libraries that it needs may lie beside it.
    pub fn open(name: &str) -> std::result::Result<Library, NoLibrary> {
        let flags = if name.contains(['\\', '/']) { 0x100 | 0x1000 } else { 0x800 };
        let h = unsafe { LoadLibraryExW(wide(name.as_ref()).as_ptr(), std::ptr::null_mut(), flags) };
        if h.is_null() {
            let e = std::io::Error::last_os_error();
            // ERROR_FILE_NOT_FOUND, ERROR_PATH_NOT_FOUND, ERROR_MOD_NOT_FOUND
            return Err(NoLibrary { missing: matches!(e.raw_os_error(), Some(2 | 3 | 126)), why: format!("{name}: {e}") });
        }
        Ok(Library(h))
    }
    /// Null if there is nothing of this name.
    pub fn get(self, name: &CStr) -> *mut c_void {
        unsafe { GetProcAddress(self.0, name.as_ptr()) }
    }
}

/// Ends the process at once, without anything that an orderly end does: that would call the driver once more.
pub fn exit_now(code: i32) -> ! {
    unsafe { TerminateProcess(GetCurrentProcess(), code as u32) };
    std::process::abort()
}

pub fn read_at(f: &File, b: &mut [u8], at: u64) -> Result<usize> {
    f.seek_read(b, at)
}

/// Opens a file for reads that go past the cache of the system: whole pages at places that are multiples of a page, into aligned memory.
pub fn open_direct(p: &Path) -> Result<File> {
    const NO_BUFFERING: u32 = 0x2000_0000;
    std::fs::OpenOptions::new().read(true).custom_flags(NO_BUFFERING).open(p)
}

/// Windows is told that when a file is opened.
pub fn expect_random(_: &File) {}

/// Windows gives its file cache back by itself: it counts as available memory.
pub fn forget(_: &File, _: u64, _: usize) {}

/// Nothing here depends on who owns a file.
pub fn own_file(_: &Path) -> bool {
    false
}

/// Free bytes on the disk with this directory, for this user.
pub fn disk_free(dir: &Path) -> Option<u64> {
    let mut mine = 0;
    let ok = unsafe { GetDiskFreeSpaceExW(wide(dir.as_os_str()).as_ptr(), &mut mine, std::ptr::null_mut(), std::ptr::null_mut()) };
    if ok != 0 { Some(mine) } else { None }
}

/// The CPUs that this process may use. More than 64 are in several groups, of which a process gets one.
pub fn allowed_cpus() -> Vec<usize> {
    let (mut own, mut all) = (0usize, 0usize);
    unsafe { GetProcessAffinityMask(GetCurrentProcess(), &mut own, &mut all) };
    (0..64).filter(|c| own >> c & 1 == 1).collect()
}

/// Keeps the calling thread on one CPU.
pub fn pin(cpu: usize) {
    if cpu < 64 {
        unsafe { SetThreadAffinityMask(GetCurrentThread(), 1 << cpu) };
    }
}

/// The standard library asks for precise timers by itself.
pub fn precise_sleep() {}

/// Cores and caches: calls `f` with every record, which begins behind its kind and size.
fn processors(kind: u32, mut f: impl FnMut(&[u8])) {
    let mut n = 0;
    unsafe { GetLogicalProcessorInformationEx(kind, std::ptr::null_mut(), &mut n) };
    let mut b = vec![0u8; n as usize];
    if n == 0 || unsafe { GetLogicalProcessorInformationEx(kind, b.as_mut_ptr(), &mut n) } == 0 {
        return;
    }
    let mut r = &b[..];
    while r.len() >= 8 {
        let size = u32::from_le_bytes([r[4], r[5], r[6], r[7]]) as usize;
        if size < 8 || size > r.len() {
            return;
        }
        f(&r[8..size]);
        r = &r[size..];
    }
}

/// The CPUs of the first group in a record that has its number of groups at `at`, followed by the masks.
fn mask(r: &[u8], at: usize) -> Vec<usize> {
    let n = r.get(at..at + 2).map_or(0, |b| u16::from_le_bytes([b[0], b[1]])).max(1);
    // the masks are aligned to 8 bytes, the group's number follows each
    let first = at + 2 + (8 - (at + 2 + 8) % 8) % 8;
    let mut v = vec![];
    for g in 0..n as usize {
        let Some(b) = r.get(first + 16 * g..first + 16 * g + 10) else { break };
        let m = u64::from_le_bytes(std::array::from_fn(|i| b[i]));
        if u16::from_le_bytes([b[8], b[9]]) == 0 {
            v.extend((0..64).filter(|c| m >> c & 1 == 1));
        }
    }
    v
}

/// The hardware threads of every core and how fast its kind is: higher is faster.
pub fn cores() -> Vec<(Vec<usize>, u8)> {
    let mut v = vec![];
    processors(0, |r| {
        let m = mask(r, 22);
        if !m.is_empty() {
            v.push((m, r[1]));
        }
    });
    v
}

/// The CPUs that share each cache of the third level.
pub fn shared_caches() -> Vec<Vec<usize>> {
    let mut v = vec![];
    processors(2, |r| {
        if r[0] == 3 {
            v.push(mask(r, 30));
        }
    });
    v
}

/// Busy and total time of all CPUs together, then of each one.
pub fn cpu_times() -> Vec<(u64, u64)> {
    let mut p = [Processor::default(); 64];
    let mut used = 0;
    // SystemProcessorPerformanceInformation
    if unsafe { NtQuerySystemInformation(8, p.as_mut_ptr(), size_of_val(&p) as u32, &mut used) } < 0 {
        return vec![];
    }
    let each = p[..used as usize / size_of::<Processor>()].iter().map(|p| {
        let all = (p.kernel + p.user) as u64;
        (all.saturating_sub(p.idle as u64), all)
    });
    let sum = each.clone().fold((0, 0), |a, b| (a.0 + b.0, a.1 + b.1));
    [sum].into_iter().chain(each).collect()
}

/// Seconds since 1970 as year, month, day, hour, minute, second in local time.
pub fn local_time(at: i64) -> [i32; 6] {
    // Windows counts 100 ns from the year 1601
    let t = ((at + 11_644_473_600) * 10_000_000) as u64;
    let (mut u, mut l) = (SystemTime::default(), SystemTime::default());
    unsafe {
        FileTimeToSystemTime(&t, &mut u);
        if SystemTimeToTzSpecificLocalTime(std::ptr::null(), &u, &mut l) == 0 {
            l = u;
        }
    }
    [l.year, l.month, l.day, l.hour, l.minute, l.second].map(i32::from)
}

pub fn os_name() -> String {
    let mut v = Version { size: size_of::<Version>() as u32, major: 0, minor: 0, build: 0, platform: 0, pack: [0; 128] };
    unsafe { RtlGetVersion(&mut v) };
    // Windows 11 still calls itself 10.0
    format!("Windows {}, build {}", if v.build >= 22000 { 11 } else { v.major }, v.build)
}

/// Columns and lines of the terminal.
pub fn terminal_size() -> Option<(usize, usize)> {
    let mut b = ScreenBuffer::default();
    if unsafe { GetConsoleScreenBufferInfo(GetStdHandle(OUTPUT), &mut b) } == 0 {
        return None;
    }
    let [left, top, right, bottom] = b.window.map(usize::try_from);
    let (w, h) = ((right.ok()? + 1).checked_sub(left.ok()?)?, (bottom.ok()? + 1).checked_sub(top.ok()?)?);
    if w > 0 && h > 0 { Some((w, h)) } else { None }
}

/// The console does not tell its size in pixels.
pub fn terminal_shape() -> Option<f64> {
    None
}

/// Whether the terminal understands colors and the other escape codes. Every console since Windows 10 does, once it is asked to.
pub fn terminal_codes() -> bool {
    // ENABLE_PROCESSED_OUTPUT, ENABLE_VIRTUAL_TERMINAL_PROCESSING
    const CODES: u32 = 1 | 4;
    unsafe {
        let (h, mut mode) = (GetStdHandle(OUTPUT), 0);
        GetConsoleMode(h, &mut mode) != 0 && (mode & CODES == CODES || SetConsoleMode(h, mode | CODES) != 0)
    }
}

/// Writes to the standard output at once, past every lock and buffer.
pub fn write_now(t: &[u8]) {
    let mut n = 0;
    unsafe { WriteFile(GetStdHandle(OUTPUT), t.as_ptr(), t.len() as u32, &mut n, std::ptr::null_mut()) };
}

/// How often somebody asked the program to stop, and who waits for that.
static STOPS: Mutex<u32> = Mutex::new(0);
static STOPPED: Condvar = Condvar::new();

/// Runs in a thread of its own that Windows starts.
unsafe extern "system" fn asked(event: u32) -> i32 {
    *STOPS.lock().unwrap_or_else(|e| e.into_inner()) += 1;
    STOPPED.notify_all();
    // CTRL_CLOSE_EVENT and later: Windows ends the program when this returns, or after a few seconds
    if event >= 2 {
        std::thread::sleep(Duration::from_secs(30));
    }
    1
}

/// Ctrl+C and its relatives come to a thread which waits for them instead of ending the program.
#[derive(Clone, Copy)]
pub struct Signals(());

impl Signals {
    pub fn block(_: bool) -> Signals {
        unsafe { SetConsoleCtrlHandler(Some(asked), 1) };
        Signals(())
    }
    /// Waits at most so many milliseconds.
    pub fn wait(&self, ms: u32) -> Option<Signal> {
        let n = STOPS.lock().unwrap_or_else(|e| e.into_inner());
        let (mut n, _) = STOPPED.wait_timeout_while(n, Duration::from_millis(ms.into()), |n| *n == 0).unwrap_or_else(|e| e.into_inner());
        if *n == 0 {
            return None;
        }
        *n -= 1;
        Some(Signal::Stop)
    }
}

/// Windows has no Ctrl+Z for programs, so nobody calls this.
pub fn suspend() {}

/// What ended a process, if it did not end by itself.
pub fn crash(s: &std::process::ExitStatus) -> Option<String> {
    let n = s.code()? as u32;
    let what = match n {
        0xC000_0005 => " (access violation)",
        0xC000_001D => " (illegal instruction)",
        0xC000_00FD => " (stack overflow)",
        0xC000_0409 => " (aborted)",
        0xC000_0000.. => "",
        _ => return None,
    };
    Some(format!("code {n:#x}{what}"))
}

/// Runs another program in the place of this one: this one only waits and passes on how it ended. Comes back only with an error.
pub fn become_program(c: &mut std::process::Command) -> std::io::Error {
    // Ctrl+C belongs to the other one
    Signals::block(false);
    match c.status() {
        Ok(s) => std::process::exit(s.code().unwrap_or(1)),
        Err(e) => e,
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn cores_and_caches() {
        let (c, all) = (cores(), allowed_cpus());
        println!("cores {c:?}, caches {:?}", shared_caches());
        assert!(c.iter().flat_map(|c| &c.0).count() >= all.len(), "{c:?} {all:?}");
    }
}
