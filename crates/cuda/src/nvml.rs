//! Readings of the card from the driver's management library: temperature, clocks, memory. It never changes a setting.
use super::*;

#[repr(C)]
#[derive(Default)]
struct Memory {
    total: u64,
    free: u64,
    used: u64,
}

const NVML: &str = if cfg!(windows) { "nvml.dll" } else { "libnvidia-ml.so.1" };

api! {
    NVML;
    nvmlInit_v2();
    nvmlDeviceGetCount_v2(*mut c_uint);
    nvmlDeviceGetHandleByIndex_v2(c_uint, *mut H);
    nvmlDeviceGetName(H, *mut c_char, c_uint);
    nvmlSystemGetDriverVersion(*mut c_char, c_uint);
    nvmlDeviceGetMemoryInfo(H, *mut Memory);
    nvmlDeviceGetTemperature(H, c_uint, *mut c_uint);
    nvmlDeviceGetPowerUsage(H, *mut c_uint);
    nvmlDeviceGetEnforcedPowerLimit(H, *mut c_uint);
    nvmlDeviceGetFanSpeed(H, *mut c_uint);
    nvmlDeviceGetTemperatureThreshold(H, c_uint, *mut c_uint);
    nvmlDeviceGetUtilizationRates(H, *mut [c_uint; 2]);
    nvmlDeviceGetClockInfo(H, c_uint, *mut c_uint);
    nvmlDeviceGetCudaComputeCapability(H, *mut c_int, *mut c_int);
    nvmlDeviceGetCurrPcieLinkGeneration(H, *mut c_uint);
    nvmlDeviceGetCurrPcieLinkWidth(H, *mut c_uint);
}

type Offset = unsafe extern "C" fn(H, *mut c_int) -> Rc;

/// The clock offsets. Drivers before 515 do not have them.
fn offset(name: &CStr) -> Option<Offset> {
    let p = Library::open(NVML).ok()?.get(name);
    if p.is_null() { None } else { Some(unsafe { std::mem::transmute::<H, Offset>(p) }) }
}

pub struct Sensors {
    f: Api,
    d: H,
    offsets: Option<(Offset, Offset)>,
    /// Compute capability, such as (6, 1).
    pub capability: (i32, i32),
    pub name: String,
    pub driver: String,
}

// NVML may be called from every thread
unsafe impl Send for Sensors {}
unsafe impl Sync for Sensors {}

#[derive(Clone, Copy, Default, Debug)]
pub struct Reading {
    pub vram_total: usize,
    pub vram_free: usize,
    pub celsius: u32,
    pub watts: u32,
    /// Percent of the time that something ran.
    pub load: u32,
    pub core_mhz: u32,
    pub memory_mhz: u32,
    pub pcie: (u32, u32),
}

/// What changes seldom or matters only on the monitoring page. Zero where the card does not tell it.
#[derive(Clone, Copy, Default, Debug)]
pub struct Limits {
    /// The most power that the card may take.
    pub watts: u32,
    /// Where it slows itself down.
    pub celsius: u32,
    /// Percent of the fan's full speed.
    pub fan: u32,
}

impl Sensors {
    pub fn open() -> Result<Sensors> {
        let f = load()?;
        let ok = |rc: Rc, what: &str| if rc == 0 { Ok(()) } else { Err(format!("{what}: NVML error {rc}")) };
        let text = |b: &[c_char; 96]| unsafe { CStr::from_ptr(b.as_ptr()) }.to_string_lossy().into_owned();
        let (mut d, mut capability, mut name, mut driver) = (std::ptr::null_mut(), (0, 0), [0; 96], [0; 96]);
        unsafe {
            match (f.nvmlInit_v2)() {
                9 => return Err(format!("the NVIDIA driver is installed but not running{}. Pascaline needs {}", if cfg!(windows) { "" } else { " (`lsmod | grep nvidia` shows its kernel module)" }, super::DRIVERS)),
                18 => return Err("the NVIDIA driver was updated while the PC was running: a restart is needed".into()),
                rc => ok(rc, "nvmlInit")?,
            }
            // the first Pascal card in the order of the bus, as `Gpu::open` takes it; another one if there is none
            let mut n = 0;
            ok((f.nvmlDeviceGetCount_v2)(&mut n), "nvmlDeviceGetCount")?;
            for i in (0..n).rev() {
                let (mut h, mut c) = (std::ptr::null_mut(), (0, 0));
                ok((f.nvmlDeviceGetHandleByIndex_v2)(i, &mut h), "nvmlDeviceGetHandleByIndex")?;
                (f.nvmlDeviceGetCudaComputeCapability)(h, &mut c.0, &mut c.1);
                if c == (6, 1) || capability != (6, 1) {
                    (d, capability) = (h, c);
                }
            }
            if d.is_null() {
                return Err(format!("the NVIDIA driver sees no GPU. Pascaline needs {}", super::DRIVERS));
            }
            ok((f.nvmlDeviceGetName)(d, name.as_mut_ptr(), 96), "nvmlDeviceGetName")?;
            ok((f.nvmlSystemGetDriverVersion)(driver.as_mut_ptr(), 96), "nvmlSystemGetDriverVersion")?;
        }
        let offsets = offset(c"nvmlDeviceGetGpcClkVfOffset").zip(offset(c"nvmlDeviceGetMemClkVfOffset"));
        Ok(Sensors { f, d, offsets, capability, name: text(&name), driver: text(&driver) })
    }

    /// What cannot be read stays zero.
    pub fn read(&self) -> Reading {
        let (f, d) = (&self.f, self.d);
        let one = |g: unsafe extern "C" fn(H, *mut c_uint) -> Rc| {
            let mut v = 0;
            if unsafe { g(d, &mut v) } == 0 { v } else { 0 }
        };
        let two = |g: unsafe extern "C" fn(H, c_uint, *mut c_uint) -> Rc, k: c_uint| {
            let mut v = 0;
            if unsafe { g(d, k, &mut v) } == 0 { v } else { 0 }
        };
        let (mut m, mut u) = (Memory::default(), [0; 2]);
        unsafe {
            (f.nvmlDeviceGetMemoryInfo)(d, &mut m);
            (f.nvmlDeviceGetUtilizationRates)(d, &mut u);
        }
        Reading {
            vram_total: m.total as usize,
            vram_free: m.free as usize,
            celsius: two(f.nvmlDeviceGetTemperature, 0),
            watts: one(f.nvmlDeviceGetPowerUsage) / 1000,
            load: u[0],
            core_mhz: two(f.nvmlDeviceGetClockInfo, 1),
            memory_mhz: two(f.nvmlDeviceGetClockInfo, 2),
            pcie: (one(f.nvmlDeviceGetCurrPcieLinkGeneration), one(f.nvmlDeviceGetCurrPcieLinkWidth)),
        }
    }

    pub fn limits(&self) -> Limits {
        let (mut w, mut c, mut fan) = (0, 0, 0);
        let good = |rc: Rc, v: c_uint| if rc == 0 { v } else { 0 };
        unsafe {
            Limits {
                watts: { let rc = (self.f.nvmlDeviceGetEnforcedPowerLimit)(self.d, &mut w); good(rc, w) / 1000 },
                celsius: { let rc = (self.f.nvmlDeviceGetTemperatureThreshold)(self.d, 1, &mut c); good(rc, c) },
                fan: { let rc = (self.f.nvmlDeviceGetFanSpeed)(self.d, &mut fan); good(rc, fan) },
            }
        }
    }

    /// Clock offsets of the core and the memory in MHz.
    pub fn offsets(&self) -> Result<(i32, i32)> {
        let (mut a, mut b) = (0, 0);
        let (core, memory) = self.offsets.ok_or("the clock offsets cannot be read: this driver does not tell them")?;
        let rc = unsafe { core(self.d, &mut a).max(memory(self.d, &mut b)) };
        if rc == 0 { Ok((a, b)) } else { Err(format!("the clock offsets cannot be read: NVML error {rc}")) }
    }
}
