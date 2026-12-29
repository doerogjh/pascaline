//! What this computer offers, asked when the program starts: the CPU's instruction sets, the cores that it may use, and the
//! owner's settings.
//!
//! The program itself is compiled for plain x86-64, which every 64-bit Intel and AMD processor runs. Only functions behind
//! `fast()` contain newer instructions.
pub mod clock;
pub mod config;
mod cores;
pub mod sys;
mod wait;

pub use cores::{Cores, cores};
use std::sync::OnceLock;
pub use wait::Wait;

#[cfg(not(target_arch = "x86_64"))]
compile_error!("only x86-64 is supported");

pub type Result<T> = std::result::Result<T, String>;

/// The instructions that the CPU's share of the work uses.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum Isa {
    /// Intel since Haswell (2013) except some Pentium and Celeron, AMD since Excavator and Zen.
    Avx2,
    /// SSE2, which belongs to x86-64.
    Baseline,
}

impl Isa {
    pub fn name(self) -> &'static str {
        match self {
            Isa::Avx2 => "AVX2+FMA",
            Isa::Baseline => "baseline x86-64 (SSE2)",
        }
    }
}

/// The best that the CPU and the operating system support. The detection also asks whether the system saves the AVX registers.
pub fn best() -> Isa {
    macro_rules! all {
        ($($f:tt)*) => { $(std::arch::is_x86_feature_detected!($f))&&* };
    }
    // the same list as in `twice!`
    if all!("avx2" "fma" "f16c" "bmi1" "bmi2" "lzcnt" "popcnt") { Isa::Avx2 } else { Isa::Baseline }
}

fn parse(name: &str) -> Result<Isa> {
    match name {
        "" | "auto" => Ok(best()),
        "baseline" | "sse2" => Ok(Isa::Baseline),
        "avx2" if best() == Isa::Avx2 => Ok(Isa::Avx2),
        "avx2" => Err("this CPU has no AVX2, FMA and F16C, so the CPU code cannot be `avx2`".into()),
        _ => Err(format!("\"{name}\" is no CPU code; choose auto, avx2 or baseline")),
    }
}

static ISA: OnceLock<Isa> = OnceLock::new();

/// Decides once which code runs: `name` if there is one, or PASCALINE_CPU_ISA, or the settings, or the best.
pub fn choose(name: Option<&str>) -> Result<Isa> {
    let env = std::env::var("PASCALINE_CPU_ISA").ok();
    let set = config::get()?.cpu_isa.as_deref();
    let isa = parse(name.or(env.as_deref()).or(set).unwrap_or("auto"))?;
    if *ISA.get_or_init(|| isa) == isa { Ok(isa) } else { Err("the CPU code was chosen already".into()) }
}

/// What runs. Tests, which do not call `choose`, follow the variable too.
#[inline]
pub fn isa() -> Isa {
    *ISA.get_or_init(|| parse(&std::env::var("PASCALINE_CPU_ISA").unwrap_or_default()).unwrap_or_else(|e| panic!("PASCALINE_CPU_ISA: {e}")))
}

#[inline]
pub fn fast() -> bool {
    isa() == Isa::Avx2
}

/// Compiles a function twice, for any x86-64 and for CPUs with AVX2, and calls the one that fits. For plain loops that the
/// compiler vectorizes; the results are the same, because it never fuses or reorders floating point operations by itself.
#[macro_export]
macro_rules! twice {
    ($(#[$m:meta])* $v:vis fn $n:ident($($a:ident: $t:ty),* $(,)?) $(-> $r:ty)? $b:block) => {
        $(#[$m])*
        $v fn $n($($a: $t),*) $(-> $r)? {
            #[inline(always)]
            fn body($($a: $t),*) $(-> $r)? $b
            #[target_feature(enable = "avx2,fma,f16c,bmi1,bmi2,lzcnt,popcnt")]
            fn fast($($a: $t),*) $(-> $r)? {
                body($($a),*)
            }
            // `fast` is true only where the CPU has all of these
            if $crate::fast() { unsafe { fast($($a),*) } } else { body($($a),*) }
        }
    };
}

/// The CPU's vendor and name.
pub fn cpu_name() -> (String, String) {
    static NAME: OnceLock<(String, String)> = OnceLock::new();
    NAME.get_or_init(read_name).clone()
}

fn read_name() -> (String, String) {
    // newer compilers call this safe, the oldest one that is supported does not
    #[allow(unused_unsafe)]
    let ask = |leaf: u32| unsafe { std::arch::x86_64::__cpuid(leaf) };
    let text = |words: &[u32]| {
        let b: Vec<u8> = words.iter().flat_map(|w| w.to_le_bytes()).take_while(|b| *b != 0).collect();
        let t = String::from_utf8_lossy(&b).trim().to_string();
        if t.is_empty() { "unknown".into() } else { t }
    };
    let v = ask(0);
    let name: Vec<u32> = if ask(0x8000_0000).eax < 0x8000_0004 { vec![] } else { (0x8000_0002..=0x8000_0004).map(ask).flat_map(|r| [r.eax, r.ebx, r.ecx, r.edx]).collect() };
    (text(&[v.ebx, v.edx, v.ecx]), text(&name))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn name_of_the_cpu() {
        let (vendor, name) = cpu_name();
        println!("{name} ({vendor})");
        assert!(vendor.len() == 12 && !name.is_empty(), "{vendor}, {name}");
    }

    #[test]
    fn names_of_the_cpu_code() {
        assert_eq!(parse("baseline"), Ok(Isa::Baseline));
        assert_eq!(parse("auto"), Ok(best()));
        assert!(parse("avx9").is_err());
        assert_eq!(parse("avx2").is_ok(), best() == Isa::Avx2);
    }
}
