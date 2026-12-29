use crate::{MIB, Result};
use std::ffi::c_void;

#[repr(C)]
#[derive(Default)]
struct Status {
    size: u32,
    load: u32,
    total: u64,
    available: u64,
    /// The most that all programs together may ask for: RAM and page file.
    commit: u64,
    commit_free: u64,
    own: u64,
    own_free: u64,
    extended: u64,
}

#[repr(C)]
#[derive(Default)]
struct Counters {
    size: u32,
    faults: u32,
    largest: usize,
    working_set: usize,
    pools: [usize; 4],
    pagefile: usize,
    largest_pagefile: usize,
}

#[repr(C)]
#[derive(Default)]
struct Io {
    /// Reads, writes, others, then the bytes of each.
    counts: [u64; 3],
    bytes: [u64; 3],
}

#[link(name = "kernel32")]
unsafe extern "system" {
    fn GetCurrentProcess() -> *mut c_void;
    fn GlobalMemoryStatusEx(to: *mut Status) -> i32;
    fn K32GetProcessMemoryInfo(process: *mut c_void, to: *mut Counters, bytes: u32) -> i32;
    fn GetProcessIoCounters(process: *mut c_void, to: *mut Io) -> i32;
    fn VirtualAlloc(at: *mut c_void, bytes: usize, kind: u32, protection: u32) -> *mut c_void;
    fn VirtualFree(at: *mut c_void, bytes: usize, kind: u32) -> i32;
}

fn status() -> Status {
    let mut s = Status { size: size_of::<Status>() as u32, ..Default::default() };
    unsafe { GlobalMemoryStatusEx(&mut s) };
    s
}

fn counters() -> Counters {
    let mut c = Counters { size: size_of::<Counters>() as u32, ..Default::default() };
    unsafe { K32GetProcessMemoryInfo(GetCurrentProcess(), &mut c, c.size) };
    c
}

/// What programs could still get. The file cache counts, the page file does not.
pub fn ram_available() -> usize {
    status().available as usize
}
pub fn ram_total() -> usize {
    status().total as usize
}
/// Windows does not tell how much of its page file is in use.
pub fn swap() -> Option<(usize, usize)> {
    None
}
/// Windows does not tell what it moved to the page file either.
pub fn swapped() -> usize {
    0
}
pub fn rss() -> usize {
    counters().working_set
}
/// (bytes read from files, page faults) of this process so far. It does not say what came from the file cache.
pub fn disk_reads() -> (u64, u64) {
    let mut io = Io::default();
    unsafe { GetProcessIoCounters(GetCurrentProcess(), &mut io) };
    (io.bytes[0], counters().faults.into())
}

/// Windows cannot forbid the page file for one program. The engine leaves RAM free instead, so that there is no need for it.
pub fn enter_no_swap_scope() -> Result<Option<String>> {
    Ok(None)
}

/// Page-aligned RAM, not pinned.
pub struct Ram {
    p: *mut u8,
    pub bytes: usize,
    /// Only Linux shares it with other processes.
    pub fd: i32,
}

unsafe impl Send for Ram {}
unsafe impl Sync for Ram {}

impl Ram {
    pub fn new(bytes: usize) -> Result<Ram> {
        let bytes = bytes.max(1).next_multiple_of(2 * MIB);
        // MEM_COMMIT and MEM_RESERVE, PAGE_READWRITE
        let p = unsafe { VirtualAlloc(std::ptr::null_mut(), bytes, 0x1000 | 0x2000, 4) };
        if p.is_null() {
            return Err(format!("reserving {} MiB of RAM: {}", bytes / MIB, std::io::Error::last_os_error()));
        }
        Ok(Ram { p: p.cast(), bytes, fd: -1 })
    }
    pub fn attach(_: u32, _: i32, _: usize) -> Result<Ram> {
        Err("programs share weights only on Linux".into())
    }
    pub fn at(&self, off: usize) -> *mut u8 {
        assert!(off < self.bytes);
        unsafe { self.p.add(off) }
    }
}

impl Drop for Ram {
    fn drop(&mut self) {
        // MEM_RELEASE
        unsafe { VirtualFree(self.p.cast(), 0, 0x8000) };
    }
}
