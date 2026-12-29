//! Direct calls into the driver's CUDA library, only the entry points this engine uses.
use host::sys::{Library, NoLibrary};
use std::cell::Cell;
use std::ffi::{CStr, CString, c_char, c_int, c_uint, c_void};
use std::sync::OnceLock;

pub type Result<T> = std::result::Result<T, String>;
pub type Ptr = u64;
type Rc = c_int;
type H = *mut c_void;

/// The versions of NVIDIA's driver that can run this program: older ones do not know CUDA 12, later ones do not know Pascal.
const DRIVERS: &str = if cfg!(windows) {
    "NVIDIA's driver for Windows, 528.33 or newer, but not newer than branch 580, which is the last one that supports Pascal"
} else {
    "NVIDIA's driver for Linux, version 525 to 580 (580 is the last one that supports Pascal)"
};

fn no_library(lib: &str, e: &NoLibrary) -> String {
    if e.missing { format!("{lib} was not found: the NVIDIA driver is not installed. Pascaline needs {DRIVERS}") } else { format!("{lib} does not load: {}", e.why) }
}

/// What to do about an error of the driver at the start, or nothing if the name says it all.
fn advice(cuda: c_int) -> String {
    match cuda {
        100 => format!(". The driver sees no NVIDIA GPU that it can use; `nvidia-smi` shows what it finds. Pascaline needs {DRIVERS}"),
        // the kernel still runs the module of another version
        803 | 804 => ". The driver was updated while the PC was running, a restart helps".into(),
        999 if cfg!(windows) => ". A restart of the PC may help".into(),
        999 => ". If the PC was asleep: `sudo rmmod nvidia_uvm; sudo modprobe nvidia_uvm`, or a restart".into(),
        _ => String::new(),
    }
}

macro_rules! api {
    ($lib:expr; $($f:ident($($a:ty),*);)*) => {
        #[allow(non_snake_case)]
        struct Api { $($f: unsafe extern "C" fn($($a),*) -> Rc,)* }
        fn load() -> Result<Api> {
            let lib = Library::open($lib).map_err(|e| no_library($lib, &e))?;
            Ok(Api { $($f: {
                let p = lib.get(const { match CStr::from_bytes_with_nul(concat!(stringify!($f), "\0").as_bytes()) { Ok(n) => n, Err(_) => panic!() } });
                if p.is_null() { return Err(format!("{} is missing from {}", stringify!($f), $lib)); }
                unsafe { std::mem::transmute::<H, unsafe extern "C" fn($($a),*) -> Rc>(p) }
            },)* })
        }
    };
}

pub mod nvml;

const CUDA: &str = if cfg!(windows) { "nvcuda.dll" } else { "libcuda.so.1" };

api! {
    CUDA;
    cuInit(c_uint);
    cuDriverGetVersion(*mut c_int);
    cuDeviceGetCount(*mut c_int);
    cuDeviceGet(*mut c_int, c_int);
    cuDeviceGetPCIBusId(*mut c_char, c_int, c_int);
    cuDeviceGetName(*mut c_char, c_int, c_int);
    cuDeviceGetAttribute(*mut c_int, c_int, c_int);
    cuCtxCreate_v2(*mut H, c_uint, c_int);
    cuCtxDestroy_v2(H);
    cuCtxSetCurrent(H);
    cuMemGetInfo_v2(*mut usize, *mut usize);
    cuMemAlloc_v2(*mut Ptr, usize);
    cuMemFree_v2(Ptr);
    cuIpcGetMemHandle(*mut Ipc, Ptr);
    cuIpcOpenMemHandle_v2(*mut Ptr, Ipc, c_uint);
    cuIpcCloseMemHandle(Ptr);
    cuMemHostAlloc(*mut H, usize, c_uint);
    cuMemFreeHost(H);
    cuMemHostGetDevicePointer_v2(*mut Ptr, H, c_uint);
    cuMemcpyHtoD_v2(Ptr, *const c_void, usize);
    cuMemcpyDtoH_v2(*mut c_void, Ptr, usize);
    cuMemcpyHtoDAsync_v2(Ptr, *const c_void, usize, H);
    cuMemcpyDtoHAsync_v2(*mut c_void, Ptr, usize, H);
    cuMemcpyDtoDAsync_v2(Ptr, Ptr, usize, H);
    cuMemsetD8Async(Ptr, u8, usize, H);
    cuModuleLoadData(*mut H, *const c_void);
    cuModuleGetFunction(*mut H, H, *const c_char);
    cuFuncGetAttribute(*mut c_int, c_int, H);
    cuLaunchKernel(H, c_uint, c_uint, c_uint, c_uint, c_uint, c_uint, c_uint, H, *mut *mut c_void, *mut *mut c_void);
    cuEventCreate(*mut H, c_uint);
    cuStreamCreate(*mut H, c_uint);
    cuStreamQuery(H);
    cuStreamWaitEvent(H, H, c_uint);
    cuStreamDestroy_v2(H);
    cuEventRecord(H, H);
    cuEventQuery(H);
    cuEventElapsedTime(*mut f32, H, H);
    cuEventDestroy_v2(H);
    cuGetErrorName(c_int, *mut *const c_char);
}

fn api() -> Result<&'static Api> {
    static A: OnceLock<Result<Api>> = OnceLock::new();
    A.get_or_init(load).as_ref().map_err(|e| e.clone())
}

/// Only used after `Gpu::open` succeeded.
fn a() -> &'static Api {
    api().expect("libcuda is loaded")
}

fn chk(rc: Rc, what: &str) -> Result<()> {
    if rc == 0 {
        return Ok(());
    }
    let mut p = std::ptr::null();
    let name = unsafe {
        if (a().cuGetErrorName)(rc, &mut p) == 0 && !p.is_null() { CStr::from_ptr(p).to_string_lossy().into_owned() } else { format!("error {rc}") }
    };
    Err(format!("{what}: {name}"))
}

/// The longest any wait may take. The same GPU draws the desktop, so a stuck kernel must not hold it.
const LIMIT: std::time::Duration = std::time::Duration::from_millis(if cfg!(test) { 100 } else { 2000 });

static FIRST: std::sync::OnceLock<fn()> = std::sync::OnceLock::new();

/// What `abandon` does before it says why, such as giving the terminal back.
pub fn on_abandon(f: fn()) {
    let _ = FIRST.set(f);
}

/// Ends the process at once. Only that releases a stuck or faulted GPU channel: an orderly shutdown waits for it.
pub fn abandon(why: &str) -> ! {
    if let Some(f) = FIRST.get() {
        f();
    }
    eprintln!("error: {why}; stopping now so that the desktop gets the GPU back");
    host::sys::exit_now(3)
}

/// The Pascal GPU of this machine. Work goes to its default stream unless a `Stream` is given.
pub struct Gpu {
    ctx: H,
    pub name: String,
    pub driver: i32,
    launches: Cell<u64>,
    fence: std::mem::ManuallyDrop<Event>,
}

unsafe impl Send for Gpu {}

impl Gpu {
    pub fn open() -> Result<Gpu> {
        let f = api()?;
        unsafe {
            let rc = (f.cuInit)(0);
            chk(rc, "CUDA does not start").map_err(|e| e + &advice(rc))?;
            let mut drv = 0;
            (f.cuDriverGetVersion)(&mut drv);
            if drv < 12000 {
                return Err(format!("the NVIDIA driver is too old, it only knows CUDA {}.{}. Pascaline needs {DRIVERS}", drv / 1000, drv % 1000 / 10));
            }
            let mut n = 0;
            chk((f.cuDeviceGetCount)(&mut n), "cuDeviceGetCount")?;
            let (mut fit, mut others) = (vec![], vec![]);
            for i in 0..n {
                let (mut d, mut nm, mut bus) = (0, [0 as c_char; 128], [0 as c_char; 32]);
                chk((f.cuDeviceGet)(&mut d, i), "cuDeviceGet")?;
                chk((f.cuDeviceGetName)(nm.as_mut_ptr(), 128, d), "cuDeviceGetName")?;
                let text = |b: &[c_char]| CStr::from_ptr(b.as_ptr()).to_string_lossy().into_owned();
                let (mut maj, mut min) = (0, 0);
                (f.cuDeviceGetAttribute)(&mut maj, 75, d);
                (f.cuDeviceGetAttribute)(&mut min, 76, d);
                if (maj, min) == (6, 1) {
                    (f.cuDeviceGetPCIBusId)(bus.as_mut_ptr(), 32, d);
                    fit.push((text(&bus), d, text(&nm)));
                } else {
                    others.push(format!("{} (compute capability {maj}.{min})", text(&nm)));
                }
            }
            // the one that `nvml` reads, whatever order the driver has them in
            let Some((_, d, name)) = fit.into_iter().min() else {
                return Err(format!("no Pascal GPU: every kernel here is built for compute capability 6.1, and this PC has {}", if others.is_empty() { "no NVIDIA GPU".into() } else { others.join(", ") }));
            };
            let mut ctx = std::ptr::null_mut();
            // 1: spin while waiting, because a blocked thread wakes up tens of microseconds late. 4: block, where a spinning
            // thread would take the only core
            chk((f.cuCtxCreate_v2)(&mut ctx, if host::cores().usable > 1 { 1 } else { 4 }, d), "cuCtxCreate")?;
            Ok(Gpu { ctx, name, driver: drv, launches: Cell::new(0), fence: std::mem::ManuallyDrop::new(Event::new(false)?) })
        }
    }
    /// Makes the context current on the calling thread.
    pub fn bind(&self) -> Result<()> {
        chk(unsafe { (a().cuCtxSetCurrent)(self.ctx) }, "cuCtxSetCurrent")
    }
    /// (free, total) bytes of VRAM
    pub fn mem(&self) -> Result<(usize, usize)> {
        let (mut fr, mut to) = (0, 0);
        chk(unsafe { (a().cuMemGetInfo_v2)(&mut fr, &mut to) }, "cuMemGetInfo")?;
        Ok((fr, to))
    }
    pub fn sync(&self) -> Result<()> {
        self.fence.record()?;
        self.fence.wait()
    }
    pub fn launches(&self) -> u64 {
        self.launches.get()
    }
    /// Blocking copy from any host memory.
    pub fn write<T: Copy>(&self, d: Ptr, s: &[T]) -> Result<()> {
        if s.is_empty() {
            return Ok(());
        }
        self.sync()?;
        chk(unsafe { (a().cuMemcpyHtoD_v2)(d, s.as_ptr().cast(), size_of_val(s)) }, "cuMemcpyHtoD")
    }
    pub fn read<T: Copy>(&self, d: &mut [T], s: Ptr) -> Result<()> {
        if d.is_empty() {
            return Ok(());
        }
        self.sync()?;
        chk(unsafe { (a().cuMemcpyDtoH_v2)(d.as_mut_ptr().cast(), s, size_of_val(d)) }, "cuMemcpyDtoH")
    }
    pub fn read_vec(&self, s: Ptr, n: usize) -> Result<Vec<f32>> {
        let mut v = vec![0f32; n];
        self.read(&mut v, s)?;
        Ok(v)
    }
    /// Queues a copy from pinned memory. The bytes must stay unchanged until the stream reaches the copy.
    pub fn write_async(&self, d: Ptr, s: &Pinned, at: usize, n: usize) -> Result<()> {
        assert!(at + n <= s.bytes);
        chk(unsafe { (a().cuMemcpyHtoDAsync_v2)(d, s.p.add(at).cast(), n, std::ptr::null_mut()) }, "cuMemcpyHtoDAsync")
    }
    pub fn read_async(&self, d: &Pinned, at: usize, s: Ptr, n: usize) -> Result<()> {
        assert!(at + n <= d.bytes);
        chk(unsafe { (a().cuMemcpyDtoHAsync_v2)(d.p.add(at).cast(), s, n, std::ptr::null_mut()) }, "cuMemcpyDtoHAsync")
    }
    pub fn copy(&self, d: Ptr, s: Ptr, n: usize) -> Result<()> {
        chk(unsafe { (a().cuMemcpyDtoDAsync_v2)(d, s, n, std::ptr::null_mut()) }, "cuMemcpyDtoD")
    }
    pub fn zero(&self, d: Ptr, n: usize) -> Result<()> {
        chk(unsafe { (a().cuMemsetD8Async)(d, 0, n, std::ptr::null_mut()) }, "cuMemsetD8")
    }
    /// The same in another queue: the GPU may run it beside the kernels of the default one.
    pub fn launch_on(&self, s: &Stream, f: &Func, blocks: [u32; 3], args: &mut [*mut c_void]) -> Result<()> {
        self.launches.set(self.launches.get() + 1);
        let rc = unsafe { (a().cuLaunchKernel)(f.h, blocks[0], blocks[1], blocks[2], f.threads, 1, 1, 0, s.h, args.as_mut_ptr(), std::ptr::null_mut()) };
        if rc != 0 { chk(rc, &format!("launching {}", f.name)) } else { Ok(()) }
    }
    /// What is queued from now on waits for `e`, without the CPU.
    pub fn after(&self, e: &Event) -> Result<()> {
        chk(unsafe { (a().cuStreamWaitEvent)(std::ptr::null_mut(), e.h, 0) }, "cuStreamWaitEvent")
    }
    /// `args` point at the parameter values, in the order of the kernel's signature.
    pub fn launch(&self, f: &Func, blocks: [u32; 3], args: &mut [*mut c_void]) -> Result<()> {
        self.launches.set(self.launches.get() + 1);
        let rc = unsafe {
            (a().cuLaunchKernel)(f.h, blocks[0], blocks[1], blocks[2], f.threads, 1, 1, 0, std::ptr::null_mut(), args.as_mut_ptr(), std::ptr::null_mut())
        };
        if rc != 0 { chk(rc, &format!("launching {}", f.name)) } else { Ok(()) }
    }
}

impl Drop for Gpu {
    fn drop(&mut self) {
        unsafe { (a().cuCtxDestroy_v2)(self.ctx) };
    }
}

/// Name of a VRAM allocation that another process of the same user can open.
#[repr(C, align(8))]
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Ipc(pub [u8; 64]);

/// One VRAM allocation.
pub struct Vram {
    pub p: Ptr,
    pub bytes: usize,
    /// The memory belongs to another process.
    foreign: bool,
}

impl Vram {
    pub fn new(bytes: usize) -> Result<Vram> {
        let mut p = 0;
        chk(unsafe { (a().cuMemAlloc_v2)(&mut p, bytes.max(4)) }, &format!("allocating {:.1} MiB of VRAM", bytes as f64 / 1048576.0))?;
        Ok(Vram { p, bytes, foreign: false })
    }
    pub fn share(&self) -> Result<Ipc> {
        let mut h = Ipc([0; 64]);
        chk(unsafe { (a().cuIpcGetMemHandle)(&mut h, self.p) }, "cuIpcGetMemHandle")?;
        Ok(h)
    }
    pub fn attach(h: Ipc, bytes: usize) -> Result<Vram> {
        let mut p = 0;
        chk(unsafe { (a().cuIpcOpenMemHandle_v2)(&mut p, h, 1) }, "cuIpcOpenMemHandle")?;
        Ok(Vram { p, bytes, foreign: true })
    }
}

impl Drop for Vram {
    fn drop(&mut self) {
        unsafe { if self.foreign { (a().cuIpcCloseMemHandle)(self.p) } else { (a().cuMemFree_v2)(self.p) } };
    }
}

/// Bytes of all `Pinned` buffers. The system cannot move or swap them, so they have to stay few.
static PINNED: std::sync::atomic::AtomicUsize = std::sync::atomic::AtomicUsize::new(0);

pub fn pinned() -> usize {
    PINNED.load(std::sync::atomic::Ordering::Relaxed)
}

/// Page-locked host memory that the GPU can also address directly through `dev`.
pub struct Pinned {
    p: *mut u8,
    pub dev: Ptr,
    pub bytes: usize,
}

unsafe impl Send for Pinned {}
unsafe impl Sync for Pinned {}

impl Pinned {
    pub fn new(bytes: usize) -> Result<Pinned> {
        let mut p = std::ptr::null_mut();
        chk(unsafe { (a().cuMemHostAlloc)(&mut p, bytes, 2) }, "cuMemHostAlloc")?;
        let mut dev = 0;
        chk(unsafe { (a().cuMemHostGetDevicePointer_v2)(&mut dev, p, 0) }, "cuMemHostGetDevicePointer")?;
        unsafe { std::ptr::write_bytes(p.cast::<u8>(), 0, bytes) };
        PINNED.fetch_add(bytes, std::sync::atomic::Ordering::Relaxed);
        Ok(Pinned { p: p.cast(), dev, bytes })
    }
    pub fn ptr<T>(&self, at: usize) -> *mut T {
        assert!(at < self.bytes && at.is_multiple_of(align_of::<T>()));
        unsafe { self.p.add(at).cast() }
    }
    /// # Safety
    /// Nothing else, the GPU included, may write this range while the slice is alive.
    pub unsafe fn slice<T: Copy>(&self, at: usize, n: usize) -> &[T] {
        assert!(at + n * size_of::<T>() <= self.bytes);
        unsafe { std::slice::from_raw_parts(self.ptr::<T>(at), n) }
    }
    /// # Safety
    /// Nothing else, the GPU included, may use this range while the slice is alive.
    #[allow(clippy::mut_from_ref)]
    pub unsafe fn slice_mut<T: Copy>(&self, at: usize, n: usize) -> &mut [T] {
        assert!(at + n * size_of::<T>() <= self.bytes);
        unsafe { std::slice::from_raw_parts_mut(self.ptr::<T>(at), n) }
    }
}

impl Drop for Pinned {
    fn drop(&mut self) {
        PINNED.fetch_sub(self.bytes, std::sync::atomic::Ordering::Relaxed);
        unsafe { (a().cuMemFreeHost)(self.p.cast()) };
    }
}

pub struct Module {
    h: H,
}

unsafe impl Send for Module {}

pub struct Func {
    h: H,
    pub name: String,
    /// Threads per block, from the kernel's `reqd_work_group_size`-style name table.
    pub threads: u32,
    pub regs: i32,
    /// Bytes of spill or stack memory per thread. Hot kernels must have none.
    pub lmem: i32,
    pub shared: i32,
}

unsafe impl Send for Func {}

impl Module {
    pub fn load(cubin: &[u8]) -> Result<Module> {
        let mut h = std::ptr::null_mut();
        chk(unsafe { (a().cuModuleLoadData)(&mut h, cubin.as_ptr().cast()) }, "cuModuleLoadData")?;
        Ok(Module { h })
    }
    pub fn func(&self, name: &str, threads: u32) -> Result<Func> {
        let mut h = std::ptr::null_mut();
        let c = CString::new(name).map_err(|e| e.to_string())?;
        chk(unsafe { (a().cuModuleGetFunction)(&mut h, self.h, c.as_ptr()) }, &format!("kernel {name}"))?;
        let at = |k| {
            let mut v = 0;
            unsafe { (a().cuFuncGetAttribute)(&mut v, k, h) };
            v
        };
        if (at(0) as u32) < threads {
            return Err(format!("kernel {name}: at most {} threads per block, {threads} requested", at(0)));
        }
        Ok(Func { h, name: name.into(), threads, shared: at(1), lmem: at(3), regs: at(4) })
    }
}

/// A second command queue for copies beside the kernels. It belongs to one thread, which must `bind` first.
pub struct Stream {
    ctx: H,
    h: H,
}

unsafe impl Send for Stream {}

impl Stream {
    pub fn new(g: &Gpu) -> Result<Stream> {
        let mut h = std::ptr::null_mut();
        // 1: no implicit ordering with the default stream
        chk(unsafe { (a().cuStreamCreate)(&mut h, 1) }, "cuStreamCreate")?;
        Ok(Stream { ctx: g.ctx, h })
    }
    /// Makes the context current on the calling thread.
    pub fn bind(&self) -> Result<()> {
        chk(unsafe { (a().cuCtxSetCurrent)(self.ctx) }, "cuCtxSetCurrent")
    }
    pub fn write(&self, d: Ptr, s: &Pinned, at: usize, n: usize) -> Result<()> {
        assert!(at + n <= s.bytes);
        chk(unsafe { (a().cuMemcpyHtoDAsync_v2)(d, s.p.add(at).cast(), n, self.h) }, "cuMemcpyHtoDAsync")
    }
    pub fn read(&self, d: &Pinned, at: usize, s: Ptr, n: usize) -> Result<()> {
        assert!(at + n <= d.bytes);
        chk(unsafe { (a().cuMemcpyDtoHAsync_v2)(d.p.add(at).cast(), s, n, self.h) }, "cuMemcpyDtoHAsync")
    }
    pub fn after(&self, e: &Event) -> Result<()> {
        chk(unsafe { (a().cuStreamWaitEvent)(self.h, e.h, 0) }, "cuStreamWaitEvent")
    }
    pub fn record(&self, e: &Event) -> Result<()> {
        chk(unsafe { (a().cuEventRecord)(e.h, self.h) }, "cuEventRecord")
    }
    /// Waits without occupying a core.
    pub fn wait(&self) -> Result<()> {
        let start = std::time::Instant::now();
        loop {
            match unsafe { (a().cuStreamQuery)(self.h) } {
                0 => return Ok(()),
                600 if start.elapsed() < LIMIT => std::thread::sleep(std::time::Duration::from_micros(100)),
                600 => return Err("the copies did not finish in time".into()),
                rc => return chk(rc, "cuStreamQuery"),
            }
        }
    }
}

impl Drop for Stream {
    fn drop(&mut self) {
        unsafe { (a().cuStreamDestroy_v2)(self.h) };
    }
}

/// A marker in the GPU's command queue.
pub struct Event {
    h: H,
}

unsafe impl Send for Event {}

impl Event {
    pub fn new(timing: bool) -> Result<Event> {
        let mut h = std::ptr::null_mut();
        chk(unsafe { (a().cuEventCreate)(&mut h, if timing { 0 } else { 2 }) }, "cuEventCreate")?;
        Ok(Event { h })
    }
    pub fn record(&self) -> Result<()> {
        chk(unsafe { (a().cuEventRecord)(self.h, std::ptr::null_mut()) }, "cuEventRecord")
    }
    pub fn done(&self) -> Result<bool> {
        match unsafe { (a().cuEventQuery)(self.h) } {
            0 => Ok(true),
            600 => Ok(false),
            rc => chk(rc, "cuEventQuery").map(|_| true),
        }
    }
    pub fn wait(&self) -> Result<()> {
        let (start, mut w) = (std::time::Instant::now(), host::Wait::new());
        loop {
            match self.done() {
                Ok(true) => return Ok(()),
                Ok(false) if start.elapsed() < LIMIT => w.turn(),
                Ok(false) => abandon("the GPU did not answer in time"),
                Err(e) => abandon(&format!("the GPU reported a fault ({e})")),
            }
        }
    }
    /// Milliseconds of GPU time between two timing events that both completed.
    pub fn ms_since(&self, start: &Event) -> Result<f32> {
        let mut t = 0.0;
        chk(unsafe { (a().cuEventElapsedTime)(&mut t, start.h, self.h) }, "cuEventElapsedTime")?;
        Ok(t)
    }
}

impl Drop for Event {
    fn drop(&mut self) {
        unsafe { (a().cuEventDestroy_v2)(self.h) };
    }
}

/// `launch!(gpu, func, [x, y, z], a, b, c)`: passes every value by address, as the driver expects.
#[macro_export]
macro_rules! launch {
    ($g:expr, $f:expr, $b:expr $(, $a:expr)* $(,)?) => {{
        $crate::launch!(@ $g, $f, $b, [] $($a,)*)
    }};
    (@ $g:expr, $f:expr, $b:expr, [$($n:ident)*]) => {
        $g.launch($f, $b, &mut [$(&raw mut $n as *mut std::ffi::c_void),*])
    };
    (@ $g:expr, $f:expr, $b:expr, [$($n:ident)*] $h:expr, $($t:expr,)*) => {{
        let mut v = $h;
        $crate::launch!(@ $g, $f, $b, [$($n)* v] $($t,)*)
    }};
}

/// `launch!` into a `Stream`.
#[macro_export]
macro_rules! launch_on {
    ($g:expr, $s:expr, $f:expr, $b:expr $(, $a:expr)* $(,)?) => {{
        $crate::launch_on!(@ $g, $s, $f, $b, [] $($a,)*)
    }};
    (@ $g:expr, $s:expr, $f:expr, $b:expr, [$($n:ident)*]) => {
        $g.launch_on($s, $f, $b, &mut [$(&raw mut $n as *mut std::ffi::c_void),*])
    };
    (@ $g:expr, $s:expr, $f:expr, $b:expr, [$($n:ident)*] $h:expr, $($t:expr,)*) => {{
        let mut v = $h;
        $crate::launch_on!(@ $g, $s, $f, $b, [$($n)* v] $($t,)*)
    }};
}

#[cfg(test)]
mod tests {
    use super::*;

    /// What somebody without a driver reads, with the words of the real loader.
    #[test]
    fn a_missing_driver_is_named() {
        let e = Library::open("libpascaline-is-not-here.so.1").err().unwrap();
        assert!(no_library(CUDA, &e).contains("the NVIDIA driver is not installed"), "{}", e.why);
        let e = NoLibrary { missing: false, why: "file too short".into() };
        assert!(no_library(CUDA, &e).ends_with("does not load: file too short"));
    }

    /// A second process must see the same VRAM through the handle.
    #[test]
    fn vram_is_shared_between_processes() {
        let g = match Gpu::open() {
            Ok(g) => g,
            Err(e) => return println!("skipped: {e}"),
        };
        if let Ok(h) = std::env::var("PASCALINE_IPC") {
            let mut i = Ipc([0; 64]);
            for (k, b) in i.0.iter_mut().enumerate() {
                *b = u8::from_str_radix(&h[2 * k..2 * k + 2], 16).unwrap();
            }
            let v = Vram::attach(i, 1 << 22).unwrap();
            assert_eq!(g.read_vec(v.p + 4096, 2).unwrap(), [1.5, -2.0]);
            g.write(v.p, &[7.0f32]).unwrap();
            return;
        }
        let v = Vram::new(1 << 22).unwrap();
        g.write(v.p + 4096, &[1.5f32, -2.0]).unwrap();
        let h: String = v.share().unwrap().0.iter().map(|b| format!("{b:02x}")).collect();
        let o = std::process::Command::new(std::env::current_exe().unwrap()).env("PASCALINE_IPC", h).arg("--nocapture").output().unwrap();
        assert!(o.status.success(), "{}", String::from_utf8_lossy(&o.stderr));
        assert_eq!(g.read_vec(v.p, 1).unwrap(), [7.0]);
    }

    /// Queues far more work than the limit allows: the process must end at once with code 3, not hang.
    /// The work is many short fills, so the desktop still gets its turns in between.
    #[test]
    fn a_silent_gpu_ends_the_process() {
        if std::env::var_os("PASCALINE_STUCK").is_some() {
            let g = Gpu::open().unwrap();
            let v = Vram::new(256 << 20).unwrap();
            for _ in 0..600 {
                g.zero(v.p, v.bytes).unwrap();
            }
            println!("queued");
            g.sync().unwrap();
            println!("finished");
            return;
        }
        if let Err(e) = Gpu::open() {
            return println!("skipped: {e}");
        }
        let t = std::time::Instant::now();
        let o = std::process::Command::new(std::env::current_exe().unwrap())
            .env("PASCALINE_STUCK", "1")
            .args(["--nocapture", "a_silent_gpu"])
            .output()
            .unwrap();
        let (out, err) = (String::from_utf8_lossy(&o.stdout).into_owned(), String::from_utf8_lossy(&o.stderr).into_owned());
        assert_eq!(o.status.code(), Some(3), "{out}{err}");
        assert!(out.contains("queued") && !out.contains("finished"), "{out}");
        assert!(err.contains("did not answer in time"), "{err}");
        assert!(t.elapsed().as_secs_f32() < 2.0);
    }
}
