//! What clients really send and get, for `--debug DIR` and `RUST_LOG=debug`.
use crate::http::Request;
use std::path::PathBuf;
use std::sync::atomic::{AtomicUsize, Ordering::*};

pub struct Debug {
    /// Without a directory only the log gets a line per request.
    dir: Option<PathBuf>,
    next: AtomicUsize,
}

/// Headers whose values are nobody's business.
const SECRET: [&str; 4] = ["authorization", "x-api-key", "cookie", "proxy-authorization"];

impl Debug {
    /// `dir` is created. Numbers go on after the files that are there.
    pub fn new(dir: Option<PathBuf>) -> Result<Debug, String> {
        let mut last = 0;
        if let Some(d) = &dir {
            let err = |e: std::io::Error| format!("--debug {}: {e}", d.display());
            std::fs::create_dir_all(d).map_err(err)?;
            for f in std::fs::read_dir(d).map_err(err)?.flatten() {
                last = last.max(f.file_name().to_string_lossy().split('-').next().and_then(|n| n.parse().ok()).unwrap_or(0));
            }
        }
        Ok(Debug { dir, next: AtomicUsize::new(last + 1) })
    }

    fn head(r: &Request) -> String {
        let q = if r.query.is_empty() { String::new() } else { format!("?{}", r.query) };
        let h: String = r.headers.iter().map(|(k, v)| format!("{k}: {}\n", if SECRET.contains(&k.to_ascii_lowercase().as_str()) { "(hidden)" } else { v })).collect();
        format!("{} {}{q}\n{h}", r.method, r.path)
    }

    /// The number of this request, a line about it for the log, and where a copy of the answer goes.
    pub fn request(&self, r: &Request) -> (usize, String, Option<std::fs::File>) {
        let n = self.next.fetch_add(1, AcqRel);
        let head = Debug::head(r);
        self.write(n, "request.http", &[head.as_bytes(), b"\n", &r.body].concat());
        let copy = self.dir.as_ref().and_then(|d| std::fs::File::create(d.join(format!("{n:04}-answer.http"))).ok());
        (n, format!("debug #{n}: {} body: {} bytes", head.trim_end().replace('\n', " | "), r.body.len()), copy)
    }

    /// Anything else about request `n`.
    pub fn write(&self, n: usize, name: &str, data: &[u8]) {
        if let Some(d) = &self.dir {
            // a full disk must not stop the answer
            let _ = std::fs::write(d.join(format!("{n:04}-{name}")), data);
        }
    }
}
