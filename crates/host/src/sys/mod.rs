//! Everything that is asked of the operating system, once for Linux and once for Windows, with the same names in both.
#[cfg(unix)]
#[path = "unix.rs"]
mod imp;
#[cfg(windows)]
#[path = "windows.rs"]
mod imp;

pub use imp::*;
use std::fs::File;
use std::io::{Error, ErrorKind, Result};

/// Why a library cannot be used.
pub struct NoLibrary {
    /// There is no such file.
    pub missing: bool,
    pub why: String,
}

/// What ends or stops a program from outside.
#[derive(Clone, Copy, PartialEq, Debug)]
pub enum Signal {
    /// Ctrl+C, a closed terminal, the end of the session.
    Stop,
    /// Ctrl+Z, which Windows does not have.
    Suspend,
}

/// Fills `b` with what the file has at `at`.
pub fn read_exact_at(f: &File, mut b: &mut [u8], mut at: u64) -> Result<()> {
    while !b.is_empty() {
        match read_at(f, b, at) {
            Ok(0) => return Err(Error::new(ErrorKind::UnexpectedEof, "the file is too short")),
            Ok(n) => (b, at) = (&mut b[n..], at + n as u64),
            Err(e) if e.kind() == ErrorKind::Interrupted => {}
            Err(e) => return Err(e),
        }
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn files_are_read_from_any_place() {
        let p = std::env::temp_dir().join(format!("pascaline-read-{}", std::process::id()));
        let all: Vec<u8> = (0..20_000u32).map(|i| ((i * 7) >> 3) as u8).collect();
        std::fs::write(&p, &all).unwrap();
        let f = File::open(&p).unwrap();
        let mut b = [0; 5000];
        read_exact_at(&f, &mut b, 12_345).unwrap();
        assert!(b[..] == all[12_345..17_345]);
        assert_eq!(read_exact_at(&f, &mut b, 15_001).unwrap_err().kind(), ErrorKind::UnexpectedEof);
        // past the cache of the system: whole aligned pages, and fewer bytes at the end of the file
        #[repr(align(4096))]
        struct Page([u8; 8192]);
        let mut page = Box::new(Page([0; 8192]));
        if let Ok(d) = open_direct(&p) {
            match read_at(&d, &mut page.0, 16_384) {
                Ok(n) => assert!(n == 3616 && page.0[..n] == all[16_384..]),
                // some file systems open the file and refuse then
                Err(e) => println!("no direct reads here: {e}"),
            }
        }
        drop(f);
        std::fs::remove_file(&p).unwrap();
        assert!(disk_free(&std::env::temp_dir()).is_some_and(|n| n > 0));
    }

    #[test]
    fn libraries() {
        let e = Library::open("pascaline-is-not-here-1").err().unwrap();
        assert!(e.missing, "{}", e.why);
        let (lib, f) = if cfg!(windows) { ("kernel32.dll", c"Sleep") } else { ("libc.so.6", c"getpid") };
        let l = Library::open(lib).unwrap_or_else(|e| panic!("{}", e.why));
        assert!(!l.get(f).is_null() && l.get(c"pascaline_is_not_here").is_null());
    }

    #[test]
    fn this_computer() {
        let a = allowed_cpus();
        assert!(!a.is_empty(), "no CPU");
        let t = cpu_times();
        println!("{}; {} CPUs allowed, {} counted, terminal {:?}", os_name(), a.len(), t.len(), terminal_size());
        // all together, then each
        assert!(t.len() >= 2 && t.iter().all(|(busy, all)| busy <= all && *all > 0), "{t:?}");
    }
}
