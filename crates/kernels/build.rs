//! Compiles every `cu/*.cu` file to a cubin for sm_61 with NVRTC. No host compiler is involved.
use std::ffi::{CString, c_char, c_int, c_void};
use std::hash::{Hash, Hasher};
use std::path::{Path, PathBuf};

type Prog = *mut c_void;

struct Nvrtc {
    create: unsafe extern "C" fn(*mut Prog, *const c_char, *const c_char, c_int, *const *const c_char, *const *const c_char) -> c_int,
    compile: unsafe extern "C" fn(Prog, c_int, *const *const c_char) -> c_int,
    log_size: unsafe extern "C" fn(Prog, *mut usize) -> c_int,
    log: unsafe extern "C" fn(Prog, *mut c_char) -> c_int,
    bin_size: unsafe extern "C" fn(Prog, *mut usize) -> c_int,
    bin: unsafe extern "C" fn(Prog, *mut c_char) -> c_int,
    destroy: unsafe extern "C" fn(*mut Prog) -> c_int,
}

// every field names the type of its function
#[allow(clippy::missing_transmute_annotations)]
fn open(lib: &Path) -> Nvrtc {
    unsafe {
        let h = host::sys::Library::open(lib.to_str().unwrap()).unwrap_or_else(|e| panic!("NVRTC did not load: {}", e.why));
        macro_rules! s {
            ($n:literal) => {{
                let p = h.get($n);
                assert!(!p.is_null(), "{:?} is missing from NVRTC", $n);
                std::mem::transmute(p)
            }};
        }
        Nvrtc {
            create: s!(c"nvrtcCreateProgram"),
            compile: s!(c"nvrtcCompileProgram"),
            log_size: s!(c"nvrtcGetProgramLogSize"),
            log: s!(c"nvrtcGetProgramLog"),
            bin_size: s!(c"nvrtcGetCUBINSize"),
            bin: s!(c"nvrtcGetCUBIN"),
            destroy: s!(c"nvrtcDestroyProgram"),
        }
    }
}

impl Nvrtc {
    fn build(&self, name: &str, src: &str, inc: &Path) -> Vec<u8> {
        unsafe {
            let (s, n) = (CString::new(src).unwrap(), CString::new(name).unwrap());
            let mut p = std::ptr::null_mut();
            assert_eq!((self.create)(&mut p, s.as_ptr(), n.as_ptr(), 0, std::ptr::null(), std::ptr::null()), 0);
            let opts: Vec<CString> = ["-arch=sm_61", "-std=c++17", "-use_fast_math", "-extra-device-vectorization"]
                .iter()
                .map(|s| s.to_string())
                .chain([format!("-I{}", inc.display())])
                .map(|s| CString::new(s).unwrap())
                .collect();
            let o: Vec<_> = opts.iter().map(|s| s.as_ptr()).collect();
            let rc = (self.compile)(p, o.len() as c_int, o.as_ptr());
            let mut z = 0;
            (self.log_size)(p, &mut z);
            let mut log = vec![0u8; z.max(1)];
            (self.log)(p, log.as_mut_ptr().cast());
            let log = String::from_utf8_lossy(&log).trim_end_matches('\0').trim().to_string();
            if rc != 0 {
                panic!("{name} failed to compile:\n{log}");
            }
            for l in log.lines().filter(|l| l.contains("warning") && !l.contains("are deprecated")).take(40) {
                println!("cargo::warning={name}: {l}");
            }
            assert_eq!((self.bin_size)(p, &mut z), 0);
            let mut bin = vec![0u8; z];
            assert_eq!((self.bin)(p, bin.as_mut_ptr().cast()), 0);
            (self.destroy)(&mut p);
            bin
        }
    }
}

fn grid<T: ToString>(name: &str, ty: &str, g: &[T]) -> String {
    let v: Vec<String> = g.iter().map(|x| x.to_string()).collect();
    format!("__device__ const __align__(128) {ty} {name}[{}] = {{{}}};\n", g.len(), v.join(","))
}

/// NVIDIA's compiler library. Version 13 cannot compile for Pascal any more.
fn nvrtc(root: &Path) -> PathBuf {
    if let Some(p) = std::env::var_os("PASCALINE_NVRTC") {
        return p.into();
    }
    let own = root.join("../../toolchain/cuda_nvrtc");
    let (name, script, mut dirs) = if cfg!(windows) {
        ("nvrtc64_120_0.dll", "lab\\get-nvrtc.ps1 once (315 MB", vec![own.join("bin")])
    } else {
        ("libnvrtc.so.12", "lab/get-nvrtc.sh once (114 MB", vec![own.join("lib")])
    };
    if cfg!(windows) {
        // the toolkit's installer sets CUDA_PATH_V12_9 and the like
        dirs.extend(std::env::vars_os().filter(|(k, _)| k.to_string_lossy().starts_with("CUDA_PATH")).map(|(_, v)| PathBuf::from(v).join("bin")));
    } else {
        dirs.extend(["/usr/lib/x86_64-linux-gnu", "/usr/local/cuda/lib64", "/opt/cuda/lib64", "/opt/cuda/lib", "/usr/lib64", "/usr/lib"].map(PathBuf::from));
    }
    dirs.into_iter()
        .map(|d| d.join(name))
        .find(|p| p.exists())
        .unwrap_or_else(|| panic!("{name} was not found. Run {script} from NVIDIA, no administrator needed), or install the CUDA toolkit 12, or name the file with PASCALINE_NVRTC."))
}

fn main() {
    let root = PathBuf::from(std::env::var("CARGO_MANIFEST_DIR").unwrap());
    let out = PathBuf::from(std::env::var("OUT_DIR").unwrap());
    if let Some(free) = host::sys::disk_free(&out) {
        assert!(free >= 1 << 30, "only {:.1} GiB free on the disk with {}: the build stops below 1 GiB", free as f64 / (1u64 << 30) as f64, out.display());
    }
    // The process of one unit. The headers next to it are complete: only the parent writes them, before it starts any of these.
    if let Some(u) = std::env::var_os("PASCALINE_CU_UNIT") {
        let u = u.into_string().unwrap();
        let src = std::fs::read_to_string(root.join("cu").join(format!("{u}.cu"))).unwrap();
        std::fs::write(out.join(format!("{u}.cubin")), open(&nvrtc(&root)).build(&format!("{u}.cu"), &src, &out)).unwrap();
        return;
    }
    println!("cargo::rerun-if-changed=cu");
    println!("cargo::rerun-if-changed=build.rs");
    let l = gguf::tables::IQ4_LEVEL;
    let grids = [
        grid("iq2xxs_grid", "unsigned short", &gguf::tables::IQ2XXS_GRID),
        grid("iq2xs_grid", "unsigned short", &gguf::tables::IQ2XS_GRID),
        grid("iq2s_grid", "unsigned short", &gguf::tables::IQ2S_GRID),
        grid("iq1m_grid", "unsigned short", &gguf::tables::IQ1M_GRID),
        grid("iq3xxs_grid", "unsigned int", &gguf::tables::IQ3XXS_GRID),
        grid("iq3s_grid", "unsigned int", &gguf::tables::IQ3S_GRID),
        // two neighbouring values of IQ4_XS
        grid("iq4_pairs", "unsigned short", &(0..256).map(|i| u16::from_le_bytes([l[i & 15] as u8, l[i >> 4] as u8])).collect::<Vec<_>>()),
    ]
    .concat();
    std::fs::write(out.join("grids.cuh"), grids).unwrap();
    // NVRTC resolves includes from one directory, so the headers go next to the generated tables
    let cu = root.join("cu");
    let mut units = vec![];
    for e in std::fs::read_dir(&cu).unwrap() {
        let p = e.unwrap().path();
        let n = p.file_name().unwrap().to_str().unwrap().to_string();
        if n.ends_with(".cuh") {
            std::fs::copy(&p, out.join(&n)).unwrap();
        } else if let Some(stem) = n.strip_suffix(".cu") {
            units.push((stem.to_string(), std::fs::read_to_string(&p).unwrap()));
        }
    }
    units.sort();
    println!("cargo::rerun-if-env-changed=PASCALINE_NVRTC");
    let lib = nvrtc(&root);
    // One process per unit: NVRTC keeps global state, and this uses every core. A unit is compiled again only when its source, a
    // header or this program has changed.
    let mut heads: Vec<_> = std::fs::read_dir(&out).unwrap().map(|e| e.unwrap().path()).filter(|p| p.extension().is_some_and(|e| e == "cuh")).collect();
    heads.sort();
    let key = |src: &str| {
        let mut h = std::hash::DefaultHasher::new();
        (src, include_str!("build.rs")).hash(&mut h);
        heads.iter().for_each(|p| std::fs::read(p).unwrap().hash(&mut h));
        format!("{:x}", h.finish())
    };
    let me = std::env::current_exe().unwrap();
    // NVRTC loads a second library, which lies beside it
    let dir = lib.parent().unwrap().to_path_buf();
    let (key_of, dirs) = if cfg!(windows) {
        ("PATH", std::env::join_paths([dir].into_iter().chain(std::env::split_paths(&std::env::var_os("PATH").unwrap_or_default()))).unwrap())
    } else {
        ("LD_LIBRARY_PATH", dir.into_os_string())
    };
    let mut index = String::from("pub static UNITS: &[(&str, &[u8])] = &[\n");
    let jobs: Vec<_> = units
        .iter()
        .filter_map(|(u, src)| {
            index += &format!("    (\"{u}\", include_bytes!(concat!(env!(\"OUT_DIR\"), \"/{u}.cubin\"))),\n");
            let (key, note) = (key(src), out.join(format!("{u}.key")));
            if out.join(format!("{u}.cubin")).exists() && std::fs::read_to_string(&note).is_ok_and(|k| k == key) {
                return None;
            }
            Some((u, key, note, std::process::Command::new(&me).env("PASCALINE_CU_UNIT", u).env(key_of, &dirs).stderr(std::process::Stdio::piped()).stdout(std::process::Stdio::piped()).spawn().unwrap()))
        })
        .collect();
    let mut bad = String::new();
    for (u, key, note, j) in jobs {
        let r = j.wait_with_output().unwrap();
        print!("{}", String::from_utf8_lossy(&r.stdout).lines().filter(|l| l.contains("warning")).map(|l| format!("{l}\n")).collect::<String>());
        if !r.status.success() {
            bad += &format!("--- {u}\n{}\n", String::from_utf8_lossy(&r.stderr));
        } else {
            std::fs::write(note, key).unwrap();
        }
    }
    assert!(bad.is_empty(), "{bad}");
    index += "];\n";
    std::fs::write(out.join("units.rs"), index).unwrap();
}
