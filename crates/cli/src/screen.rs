//! What `serve` draws in a terminal: the name, the model, four cards of live numbers and the last requests. It has the terminal's
//! second screen for itself, so nothing that stood there before is lost, and the session's log is printed when it closes.
use server::Server;
use server::monitor::Asked;
use std::io::Write;
use std::sync::OnceLock;

const GIB: f64 = (1u64 << 30) as f64;

#[derive(Clone, Copy, PartialEq)]
enum Ink {
    Text,
    Bold,
    Soft,
    Line,
    /// As light as bold, for the name and the moon.
    White,
}

/// A line whose width on the screen is known.
#[derive(Default, Clone)]
struct Row {
    text: String,
    width: usize,
}

fn color() -> bool {
    static COLOR: OnceLock<bool> = OnceLock::new();
    *COLOR.get_or_init(|| std::env::var_os("NO_COLOR").is_none_or(|v| v.is_empty()))
}

impl Row {
    fn add(mut self, ink: Ink, t: &str) -> Row {
        // the terminal's 24 grays are 232 to 255
        let (more, gray) = match ink {
            Ink::Text => ("", 253),
            Ink::Bold => ("1;", 255),
            Ink::Soft => ("", 247),
            Ink::Line => ("", 243),
            Ink::White => ("", 255),
        };
        if color() { self.text += &format!("\x1b[{more}38;5;{gray}m{t}\x1b[0m") } else { self.text += t }
        self.width += t.chars().count();
        self
    }
    fn join(mut self, r: Row) -> Row {
        self.text += &r.text;
        self.width += r.width;
        self
    }
    /// Exactly so wide: filled up with spaces, or cut.
    fn to(self, width: usize) -> Row {
        if self.width <= width {
            let gap = width - self.width;
            return self.add(Ink::Text, &" ".repeat(gap));
        }
        let (mut text, mut seen, mut code) = (String::new(), 0, false);
        for c in self.text.chars() {
            code |= c == '\x1b';
            if code {
                text.push(c);
                code = c != 'm';
                continue;
            }
            seen += 1;
            if seen < width {
                text.push(c);
            } else if seen == width {
                text.push('…');
            }
        }
        Row { text, width }
    }
}

fn row(ink: Ink, t: &str) -> Row {
    Row::default().add(ink, t)
}

fn cut(t: &str, width: usize) -> String {
    if t.chars().count() <= width { t.into() } else { t.chars().take(width.saturating_sub(1)).collect::<String>() + "…" }
}

/// 12345 as "12 345".
fn whole(n: usize) -> String {
    let s = n.to_string();
    s.as_bytes().rchunks(3).rev().map(|c| std::str::from_utf8(c).unwrap_or("")).collect::<Vec<_>>().join(" ")
}

fn gib(b: usize) -> String {
    format!("{:.1}", b as f64 / GIB)
}

const NAME: &str = include_str!("name.txt");
/// The near side of the moon, drawn with characters that are 16/7 and 2 times as high as wide.
const MOONS: &str = include_str!("moon.txt");

/// How many times as high as wide a character is, for a moon that is round.
fn shape() -> f64 {
    // not every terminal knows its size in pixels
    host::sys::terminal_shape().map_or(2.1, |s| s.clamp(1.6, 2.8))
}

/// The name and beside it the moon, as far as they fit.
fn banner(width: usize, height: usize, shape: f64) -> Vec<Row> {
    const GAP: usize = 4;
    let size = |t: &str| (t.lines().map(|l| l.chars().count()).max().unwrap_or(0), t.lines().count());
    let (wide, high) = size(NAME);
    let wide = wide + 2;
    let name = |i: Option<usize>| row(Ink::White, &format!("{:wide$}", i.and_then(|i| NAME.lines().nth(i)).map_or(String::new(), |t| format!("  {t}"))));
    let off = |t: &str| (size(t).0 as f64 - size(t).1 as f64 * shape).abs();
    match MOONS.split("\n\n").min_by(|a, b| off(a).total_cmp(&off(b))) {
        Some(t) if height >= 30 && width >= wide + GAP + size(t).0 => {
            let (columns, rows) = size(t);
            t.lines().enumerate().map(|(i, l)| name(i.checked_sub((rows - high) / 2)).add(Ink::White, &format!("{:GAP$}{l:columns$}", ""))).collect()
        }
        _ if height >= 26 && width >= wide => (0..high).map(|i| name(Some(i))).collect(),
        _ => vec![row(Ink::Bold, " pascaline")],
    }
}

fn bar(share: f64, width: usize) -> Row {
    let n = (share.clamp(0.0, 1.0) * width as f64).round() as usize;
    row(Ink::Bold, &"━".repeat(n)).add(Ink::Line, &"─".repeat(width - n))
}

/// A box with a title and lines inside, `width` wide.
fn card(title: &str, more: &str, lines: Vec<Row>, width: usize) -> Vec<Row> {
    let more = if more.is_empty() { String::new() } else { format!(" {} ", cut(more, width.saturating_sub(title.chars().count() + 9))) };
    let fill = width.saturating_sub(5 + title.chars().count() + more.chars().count() + usize::from(!more.is_empty()));
    let mut v = vec![row(Ink::Line, "╭─ ").add(Ink::Bold, title).add(Ink::Line, &format!(" {}", "─".repeat(fill))).add(Ink::Soft, &more).add(Ink::Line, if more.is_empty() { "╮" } else { "─╮" })];
    v.extend(lines.into_iter().map(|l| row(Ink::Line, "│ ").join(l).to(width - 2).add(Ink::Line, " │")));
    v.push(row(Ink::Line, &format!("╰{}╯", "─".repeat(width - 2))));
    v
}

fn beside(cards: Vec<Vec<Row>>) -> Vec<Row> {
    let lines = cards.iter().map(|c| c.len()).max().unwrap_or(0);
    (0..lines).map(|i| cards.iter().enumerate().fold(Row::default(), |r, (k, c)| r.add(Ink::Text, if k > 0 { " " } else { "" }).join(c[i].clone()))).collect()
}

fn time(at: u64) -> String {
    host::clock::format(at as i64, "%T")
}

fn request(a: &Asked) -> Row {
    let u = &a.usage;
    if let Some(e) = &a.error {
        return row(Ink::Soft, &time(a.at)).add(Ink::Text, &format!("  failed: {}", e.lines().next().unwrap_or("")));
    }
    let read = if u.prompt > u.cached { whole(u.read_speed() as usize) } else { "-".into() };
    let made = if u.made > 1 { format!("{:.1}", u.make_speed()) } else { "-".into() };
    row(Ink::Soft, &time(a.at)).add(Ink::Text, &format!("{:>9}{:>9}{read:>12}{:>11.2} s{:>9}", whole(u.prompt), whole(u.cached), (u.wait_ms + u.read_ms) / 1e3, whole(u.made))).add(Ink::Bold, &format!("{made:>13}"))
}

fn picture(s: &Server, events: &[String], width: usize, height: usize) -> Vec<Row> {
    let l = s.engine.shared.live.lock().unwrap().clone();
    let (r, x, m) = (s.sensors.read(), s.sensors.limits(), s.engine.shared.model());
    let (total, free) = (memory::ram_total(), memory::ram_available());
    let w = width.clamp(44, 100);
    let done = l.loading.as_ref().and_then(|p| p.split_once('%')).and_then(|(t, _)| t.rsplit(|c: char| !c.is_ascii_digit()).next()).and_then(|n| n.parse::<f64>().ok()).map(|n| n / 100.0);
    let mut v = banner(w, height, shape());

    let mut a = vec![];
    match (&m, &l.loading, &l.error) {
        (_, Some(p), _) => {
            a.push(row(Ink::Text, &cut(p, w - 4)));
            a.push(bar(done.unwrap_or(0.0), w - 4));
        }
        (Some(m), _, _) => {
            a.push(row(Ink::Bold, &cut(&m.name, w - 4)));
            let used = l.last.prompt + l.last.made;
            let t = format!("  {} of {} tokens", whole(used), whole(m.ctx));
            a.push(row(Ink::Soft, "context  ").join(bar(used as f64 / m.ctx as f64, (w - 13).saturating_sub(t.chars().count()))).add(Ink::Text, &t));
        }
        (_, _, Some(e)) => a.push(row(Ink::Text, &cut(e.lines().next().unwrap_or(""), w - 4))),
        _ => a.push(row(Ink::Text, if s.web { "none, choose one in the browser" } else { "none" })),
    }
    a.push(row(Ink::Soft, "address  ").add(Ink::Bold, &format!("http://127.0.0.1:{}", s.port)).add(Ink::Soft, if w < 96 { "" } else if s.web { "   in a browser, OpenAI at /v1, Anthropic at /v1/messages" } else { "   OpenAI at /v1, Anthropic at /v1/messages" }));
    v.extend(card("Model", if l.loading.is_some() { "loading" } else if m.is_some() { l.mode } else { "" }, a, w));

    let four = w >= 96;
    let cw = if four { (w - 3) / 4 } else { (w - 1) / 2 };
    // the last card of a line takes what the division left
    let (end, second) = if four { (w - 3 * (cw + 1), cw) } else { (w - cw - 1, w - cw - 1) };
    let pair = |a: &str, b: String| row(Ink::Soft, a).add(Ink::Text, &format!(" {b}"));
    let ours = l.foot.dense + l.foot.experts_vram;
    let cpu = s.monitor.lock().unwrap().samples.back().map(|s| s.cpu);
    let writing = l.running > 0 && l.reading.is_none();
    let state = if l.loading.is_some() { "loading" } else if l.reading.is_some() { "reading" } else if writing { "writing" } else { "idle" };
    let speed = match l.reading {
        Some((a, b)) if l.running > 0 => row(Ink::Bold, &whole(a)).add(Ink::Soft, &format!(" of {} read", whole(b))),
        _ if writing => row(Ink::Bold, &format!("{:.1}", l.speed)).add(Ink::Soft, " tok/s"),
        _ if l.last.made > 0 => row(Ink::Bold, &format!("{:.1}", l.last.make_speed())).add(Ink::Soft, " tok/s, last"),
        _ => row(Ink::Soft, "-"),
    };
    let last = |t: String| if l.last.made > 0 { t } else { "-".into() };
    let cards = vec![
        card("GPU", &s.sensors.name.replace("NVIDIA GeForce ", ""), vec![row(Ink::Bold, &format!("{} °C", r.celsius)), pair("power", if x.watts > 0 { format!("{} of {} W", r.watts, x.watts) } else { format!("{} W", r.watts) }), pair("clock", format!("{} MHz", whole(r.core_mhz as usize)))], cw),
        card("VRAM", "", vec![row(Ink::Bold, &gib(r.vram_total - r.vram_free)).add(Ink::Soft, &format!(" of {} GiB", gib(r.vram_total))), bar(1.0 - r.vram_free as f64 / r.vram_total.max(1) as f64, second - 4), if second < 30 { pair("model", gib(ours)).join(pair("  ctx", gib(l.foot.cache))) } else { pair("weights", gib(ours)).join(pair("  context", gib(l.foot.cache))) }], second),
        card("RAM", "", vec![row(Ink::Bold, &gib(total - free)).add(Ink::Soft, &format!(" of {} GiB", gib(total))), bar(1.0 - free as f64 / total.max(1) as f64, cw - 4), pair("free", gib(free)).join(pair("  CPU", cpu.map_or("-".into(), |c| format!("{c:.0}%"))))], cw),
        card("Speed", state, vec![speed, pair("prefill", last(format!("{} tok/s", whole(l.last.read_speed() as usize)))), pair("first token", last(format!("{:.2} s", (l.last.wait_ms + l.last.read_ms) / 1e3)))], end),
    ];
    if four {
        v.extend(beside(cards));
    } else {
        let mut c = cards.into_iter();
        while let (Some(a), Some(b)) = (c.next(), c.next()) {
            v.extend(beside(vec![a, b]));
        }
    }

    // the rest of the screen: requests above, what else happened below
    let left = height.saturating_sub(v.len() + 1);
    let notes = if left < 9 { 0 } else { events.len().min((left / 3).clamp(1, 6)) };
    let table = left.saturating_sub(3 + if notes > 0 { notes + 2 } else { 0 });
    if table > 0 {
        let asked = s.monitor.lock().unwrap().requests.clone();
        let mut a = vec![row(Ink::Soft, &format!("{:<8}{:>9}{:>9}{:>12}{:>13}{:>9}{:>13}", "time", "prompt", "reused", "read tok/s", "first token", "answer", "write tok/s"))];
        a.extend(asked.iter().rev().take(table).map(request));
        if asked.is_empty() {
            a.push(row(Ink::Soft, "none yet"));
        }
        // too narrow for all columns
        if w - 4 < 73 {
            a = asked.iter().rev().take(table).map(|q| row(Ink::Soft, &time(q.at)).add(Ink::Text, &format!("  {} read, {} written", whole(q.usage.prompt), whole(q.usage.made))).add(Ink::Bold, &format!("  {:.1} tok/s", q.usage.make_speed()))).collect();
        }
        let of = format!("{} answered, {} prompt tokens, {} reused", whole(l.requests as usize), whole(l.read as usize), whole(l.reused as usize));
        v.extend(card("Requests", &of, a, w));
    }
    if notes > 0 {
        v.extend(card("Log", "", events[events.len() - notes..].iter().map(|e| row(Ink::Soft, &cut(e, w - 4))).collect(), w));
    }
    v.push(row(Ink::Soft, " Ctrl+C stops the server"));
    v.truncate(height);
    v
}

pub struct Screen;

impl Screen {
    pub fn open() -> Screen {
        print!("\x1b[?1049h\x1b[?25l\x1b[2J");
        Screen
    }
    /// False if the terminal is gone.
    pub fn draw(&self, s: &Server, events: &[String], (width, height): (usize, usize)) -> bool {
        // every line is written over, and what stood behind it is erased: no flicker
        let mut t = String::from("\x1b[?2026h\x1b[H");
        for (i, l) in picture(s, events, width, height).iter().enumerate() {
            t += &format!("{}{}\x1b[K", if i > 0 { "\r\n" } else { "" }, l.text);
        }
        t += "\x1b[J\x1b[H\x1b[?2026l";
        let mut o = std::io::stdout().lock();
        o.write_all(t.as_bytes()).and_then(|_| o.flush()).is_ok()
    }
}

/// Gives the terminal back as it was. Also for the moment before the program ends at once, so it does not wait for anybody who writes.
pub fn close() {
    host::sys::write_now(b"\x1b[?2026l\x1b[?25h\x1b[?1049l");
}

impl Drop for Screen {
    fn drop(&mut self) {
        close();
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn boxes_have_straight_edges() {
        for w in [30, 44, 81, 116] {
            for more in ["", "idle", "a remark that is far too long for a box like this one, whatever its width may be, so it has to be cut somewhere"] {
                let c = card("Title", more, vec![row(Ink::Text, "a"), bar(0.4, w - 4)], w);
                assert!(c.iter().all(|r| r.width == w), "{w} {more}: {:?}", c.iter().map(|r| r.width).collect::<Vec<_>>());
            }
        }
        let long = row(Ink::Soft, "context  ").add(Ink::Bold, "0123456789").add(Ink::Text, "0123456789");
        let cut = long.clone().to(12);
        assert_eq!((cut.width, cut.text.matches('…').count(), cut.text.matches("\x1b[").count()), (12, 1, long.text.matches("\x1b[").count()));
        assert!(card("Title", "", vec![long], 20).iter().all(|r| r.width == 20));
    }

    #[test]
    fn banner_fits() {
        for (w, h, lines) in [(100, 50, 13), (100, 30, 13), (99, 60, 13), (80, 50, 9), (100, 28, 9), (64, 50, 1), (100, 24, 1)] {
            for shape in [1.6, 2.0, 16.0 / 7.0] {
                let b = banner(w, h, shape);
                assert_eq!(b.len(), lines, "{w} x {h}, {shape}");
                assert!(b.iter().all(|r| r.width == b[0].width && r.width <= w), "{w} x {h}: {}", b[0].width);
            }
        }
        // rounder where characters are higher
        assert!(banner(100, 50, 2.0)[0].width < banner(100, 50, 16.0 / 7.0)[0].width);
        assert!(MOONS.is_ascii() && NAME.is_ascii());
    }

    #[test]
    fn numbers() {
        assert_eq!([whole(7), whole(1234), whole(1234567)], ["7", "1 234", "1 234 567"]);
        assert_eq!(cut("abcdef", 4), "abc…");
    }
}
