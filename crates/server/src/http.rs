//! As much of HTTP/1.1 as local clients need.
use std::io::{BufRead, BufReader, Read, Write};
use std::net::{Shutdown, TcpStream};
use std::sync::atomic::{AtomicUsize, Ordering::*};
use std::time::Duration;

/// What a browser may do with an answer that is no page: show it, and nothing else.
pub const NOTHING: &str = "Content-Security-Policy: default-src 'none'; frame-ancestors 'none'\r\n";
/// Longest header section and body.
const HEAD: u64 = 64 << 10;
const BODY: usize = 64 << 20;
/// The bodies of all requests that are being read or answered, so that many of them cannot take the RAM of the PC.
const BODIES: usize = 256 << 20;
static HELD: AtomicUsize = AtomicUsize::new(0);

/// How much of `BODIES` a request uses.
#[derive(Default)]
pub struct Held(usize);

impl Held {
    fn more(&mut self, n: usize) -> bool {
        let ok = HELD.fetch_add(n, AcqRel) + n <= BODIES;
        if ok { self.0 += n } else { HELD.fetch_sub(n, AcqRel); }
        ok
    }
}

impl Drop for Held {
    fn drop(&mut self) {
        HELD.fetch_sub(self.0, AcqRel);
    }
}

pub struct Request {
    pub method: String,
    pub path: String,
    pub query: String,
    pub headers: Vec<(String, String)>,
    pub body: Vec<u8>,
    held: Held,
}

impl Request {
    pub fn header(&self, name: &str) -> Option<&str> {
        self.headers.iter().find(|h| h.0.eq_ignore_ascii_case(name)).map(|h| h.1.as_str())
    }
}

pub struct Connection {
    r: BufReader<TcpStream>,
    w: TcpStream,
    /// Gets a copy of everything that is sent, for `--debug`.
    pub copy: Option<std::fs::File>,
    /// Status of the last answer.
    pub status: u16,
    /// The client asked for the headers alone.
    bare: bool,
}

/// Why no request came: the client left, or it sent something that is no request.
pub enum Lost {
    Closed,
    Bad(u16, &'static str),
}

impl From<std::io::Error> for Lost {
    fn from(_: std::io::Error) -> Lost {
        Lost::Closed
    }
}

impl Connection {
    pub fn new(s: TcpStream) -> std::io::Result<Connection> {
        s.set_nodelay(true)?;
        s.set_read_timeout(Some(Duration::from_secs(120)))?;
        s.set_write_timeout(Some(Duration::from_secs(30)))?;
        Ok(Connection { r: BufReader::new(s.try_clone()?), w: s, copy: None, status: 0, bare: false })
    }

    fn line(&mut self, left: &mut u64) -> Result<String, Lost> {
        let mut s = vec![];
        let n = (&mut self.r).take(*left).read_until(b'\n', &mut s)?;
        *left -= n as u64;
        if n == 0 {
            return Err(if *left == 0 { Lost::Bad(431, "the headers are too long") } else { Lost::Closed });
        }
        while s.last().is_some_and(|c| b"\n\r".contains(c)) {
            s.pop();
        }
        String::from_utf8(s).map_err(|_| Lost::Bad(400, "the headers are not UTF-8"))
    }

    /// The first line and the headers. `body` must follow before the next request.
    pub fn head(&mut self) -> Result<Request, Lost> {
        let mut left = HEAD;
        let first = self.line(&mut left)?;
        let mut p = first.split(' ');
        let (Some(method), Some(target), Some(v)) = (p.next(), p.next(), p.next()) else { return Err(Lost::Bad(400, "no HTTP request")) };
        if !v.starts_with("HTTP/1.") {
            return Err(Lost::Bad(505, "only HTTP/1.1 is spoken here"));
        }
        let (path, query) = target.split_once('?').unwrap_or((target, ""));
        let mut r = Request { method: method.into(), path: path.into(), query: query.into(), headers: vec![], body: vec![], held: Held::default() };
        self.bare = r.method == "HEAD";
        loop {
            let l = self.line(&mut left)?;
            if l.is_empty() {
                break;
            }
            let (k, v) = l.split_once(':').ok_or(Lost::Bad(400, "a header without a colon"))?;
            r.headers.push((k.trim().into(), v.trim().into()));
        }
        Ok(r)
    }

    /// Reads what follows the headers. RAM is taken for what has arrived, not for what was announced.
    pub fn body(&mut self, r: &mut Request) -> Result<(), Lost> {
        let chunked = r.header("transfer-encoding").is_some_and(|v| v.to_ascii_lowercase().contains("chunked"));
        let len = match r.header("content-length").map(|v| v.parse::<usize>()) {
            Some(Err(_)) => return Err(Lost::Bad(400, "content-length is not a number")),
            Some(Ok(n)) => n,
            None => 0,
        };
        if len > BODY {
            return Err(Lost::Bad(413, "the request is larger than 64 MB"));
        }
        if r.header("expect").is_some_and(|v| v.eq_ignore_ascii_case("100-continue")) {
            self.w.write_all(b"HTTP/1.1 100 Continue\r\n\r\n")?;
        }
        if chunked {
            loop {
                let mut left = 1024;
                let l = self.line(&mut left)?;
                let n = usize::from_str_radix(l.split(';').next().unwrap_or("").trim(), 16).map_err(|_| Lost::Bad(400, "a chunk without a length"))?;
                if n > BODY || r.body.len() + n > BODY {
                    return Err(Lost::Bad(413, "the request is larger than 64 MB"));
                }
                self.take(n, r)?;
                // the line break after a chunk, or the trailers after the last one
                while !self.line(&mut left)?.is_empty() {}
                if n == 0 {
                    break;
                }
            }
        } else {
            self.take(len, r)?;
        }
        Ok(())
    }

    /// Ends the connection after a refusal. What the client still sends is read and thrown away for a moment: otherwise the
    /// system would cut the connection before the answer has arrived.
    pub fn refuse(&mut self) {
        let _ = self.w.shutdown(Shutdown::Write);
        let _ = self.w.set_read_timeout(Some(Duration::from_millis(500)));
        let (t, mut b) = (std::time::Instant::now(), [0; 16384]);
        while t.elapsed() < Duration::from_secs(3) && self.r.read(&mut b).is_ok_and(|n| n > 0) {}
    }

    fn take(&mut self, mut n: usize, r: &mut Request) -> Result<(), Lost> {
        while n > 0 {
            let some = n.min(1 << 20);
            if !r.held.more(some) {
                return Err(Lost::Bad(503, "too many large requests at the same time"));
            }
            if (&mut self.r).take(some as u64).read_to_end(&mut r.body)? < some {
                return Err(Lost::Closed);
            }
            n -= some;
        }
        Ok(())
    }

    fn put(&mut self, b: &[u8]) -> std::io::Result<()> {
        if let Some(f) = &mut self.copy {
            let _ = f.write_all(b);
        }
        self.w.write_all(b)
    }

    /// Only the page itself needs more than nothing.
    pub fn reply(&mut self, status: u16, kind: &str, body: &[u8]) -> std::io::Result<()> {
        self.reply_with(status, kind, NOTHING, body)
    }

    /// `more`: further header lines, each with its line break.
    pub fn reply_with(&mut self, status: u16, kind: &str, more: &str, body: &[u8]) -> std::io::Result<()> {
        self.status = status;
        let head = format!("HTTP/1.1 {status} {}\r\nContent-Type: {kind}\r\nContent-Length: {}\r\nCache-Control: no-store\r\nX-Content-Type-Options: nosniff\r\nX-Frame-Options: DENY\r\n{more}\r\n", phrase(status), body.len());
        self.put(&[head.as_bytes(), if self.bare { b"" } else { body }].concat())
    }

    /// Starts a stream of server-sent events.
    pub fn stream(&mut self) -> std::io::Result<()> {
        self.status = 200;
        self.put(b"HTTP/1.1 200 OK\r\nContent-Type: text/event-stream\r\nCache-Control: no-cache\r\nX-Content-Type-Options: nosniff\r\nX-Frame-Options: DENY\r\nTransfer-Encoding: chunked\r\n\r\n")
    }
    pub fn send(&mut self, text: &str) -> std::io::Result<()> {
        self.put(format!("{:x}\r\n{text}\r\n", text.len()).as_bytes())
    }
    pub fn finish(&mut self) -> std::io::Result<()> {
        self.put(b"0\r\n\r\n")
    }

    /// The client hung up.
    pub fn gone(&self) -> bool {
        // nobody else uses this connection, so it may stop waiting for a moment
        let look = || {
            self.w.set_nonblocking(true)?;
            let n = self.w.peek(&mut [0]);
            self.w.set_nonblocking(false)?;
            n
        };
        match look() {
            Ok(n) => n == 0,
            Err(e) => e.kind() != std::io::ErrorKind::WouldBlock,
        }
    }
}

fn phrase(status: u16) -> &'static str {
    match status {
        200 => "OK",
        400 => "Bad Request",
        403 => "Forbidden",
        404 => "Not Found",
        405 => "Method Not Allowed",
        413 => "Content Too Large",
        431 => "Request Header Fields Too Large",
        500 => "Internal Server Error",
        503 => "Service Unavailable",
        505 => "HTTP Version Not Supported",
        _ => "Error",
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn all_bodies_together_are_limited() {
        let (mut a, mut b) = (Held::default(), Held::default());
        assert!(a.more(BODIES - 10) && !b.more(11) && b.more(10) && !a.more(1));
        drop(b);
        assert!(a.more(10));
        drop(a);
        assert_eq!(HELD.load(Acquire), 0);
    }

    #[test]
    fn a_client_that_leaves_is_noticed() {
        let l = std::net::TcpListener::bind("127.0.0.1:0").unwrap();
        let mut there = TcpStream::connect(l.local_addr().unwrap()).unwrap();
        let mut c = Connection::new(l.accept().unwrap().0).unwrap();
        assert!(!c.gone());
        there.write_all(b"HEAD /x?y=1 HTTP/1.1\r\nHost: a\r\n\r\n").unwrap();
        let r = c.head().ok().unwrap();
        assert_eq!((&r.method[..], &r.path[..], &r.query[..], r.header("HOST")), ("HEAD", "/x", "y=1", Some("a")));
        // the length of what a GET would have brought, without it
        c.reply(200, "text/plain", b"hello").unwrap();
        assert!(!c.gone());
        let _ = there.shutdown(Shutdown::Write);
        drop(c);
        let mut t = String::new();
        there.read_to_string(&mut t).unwrap();
        assert!(t.contains("Content-Length: 5\r\n") && t.contains("nosniff") && t.contains("Content-Security-Policy") && t.ends_with("\r\n\r\n"), "{t}");
        let mut gone = TcpStream::connect(l.local_addr().unwrap()).unwrap();
        let c = Connection::new(l.accept().unwrap().0).unwrap();
        gone.write_all(b"").unwrap();
        drop(gone);
        std::thread::sleep(Duration::from_millis(50));
        assert!(c.gone());
    }
}
