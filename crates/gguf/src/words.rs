//! How the vocabularies cut a text into words before the merges. The patterns stand in the models' `tokenizer.json`.
use unicode_properties::{GeneralCategory as C, GeneralCategoryGroup as G, UnicodeGeneralCategory};

#[derive(Clone, Copy, PartialEq)]
pub enum Rule {
    /// `(?i:'s|'t|'re|'ve|'m|'ll|'d)|[^\r\n\p{L}\p{N}]?\p{L}+|\p{N}{1,digits}| ?[^\s\p{L}\p{N}]+[\r\n]*|\s*[\r\n]+|\s+(?!\S)|\s+`;
    /// with `marks`, `\p{M}` counts as a letter.
    Plain { marks: bool, digits: usize },
    /// Words end where a capital follows a small letter, and `/` may follow punctuation. `short`: a word takes its `'s` along.
    /// `[^\r\n\p{L}\p{N}]?U*L+|[^\r\n\p{L}\p{N}]?U+L*` with U = `[\p{Lu}\p{Lt}\p{Lm}\p{Lo}\p{M}]` and L = `[\p{Ll}\p{Lm}\p{Lo}\p{M}]`
    Cased { digits: usize, short: bool },
    /// DeepSeek V2: several patterns, each cuts what the ones before left whole.
    DeepSeek,
    /// Gemma: only line breaks cut.
    Lines,
}

#[derive(Clone, Copy, PartialEq)]
enum K {
    Letter,
    Mark,
    Number,
    Space,
    Other,
    End,
}

fn kind(c: char) -> K {
    if c.is_whitespace() {
        return K::Space;
    }
    match c.general_category_group() {
        G::Letter => K::Letter,
        G::Mark => K::Mark,
        G::Number => K::Number,
        _ => K::Other,
    }
}

/// Whether `c` belongs to U and to L of `Rule::Cased`.
fn case(c: char) -> (bool, bool) {
    match c.general_category() {
        C::UppercaseLetter | C::TitlecaseLetter => (true, false),
        C::LowercaseLetter => (false, true),
        C::ModifierLetter | C::OtherLetter => (true, true),
        _ if c.general_category_group() == G::Mark => (true, true),
        _ => (false, false),
    }
}

/// The length of `(?i:'s|'t|'re|'ve|'m|'ll|'d)` at `i`, or 0.
fn contraction(c: &[(usize, char)], i: usize) -> usize {
    if c.get(i).is_none_or(|x| x.1 != '\'') {
        return 0;
    }
    // U+017F folds to 's', as it does in a case-insensitive regex
    let low = |j: usize| c.get(j).map_or('\0', |x| if x.1 == '\u{17f}' { 's' } else { x.1.to_ascii_lowercase() });
    match (low(i + 1), low(i + 2)) {
        ('s' | 't' | 'm' | 'd', _) => 2,
        ('r', 'e') | ('v', 'e') | ('l', 'l') => 3,
        _ => 0,
    }
}

/// The end of a word of `Rule::Cased` that starts at `i`.
fn cased(c: &[(usize, char)], i: usize) -> Option<usize> {
    let is = |j: usize| c.get(j).map_or((false, false), |x| case(x.1));
    let prefix = !matches!(c[i].1, '\r' | '\n') && !matches!(kind(c[i].1), K::Letter | K::Number);
    let starts = || prefix.then_some(i + 1).into_iter().chain([i]);
    for s in starts() {
        let mut u = s;
        while is(u).0 {
            u += 1;
        }
        let mut e = u;
        while is(e).1 {
            e += 1;
        }
        if e > u {
            return Some(e);
        }
        // the regex gives characters back until one can be the small letter
        if let Some(b) = (s..u).rev().find(|&j| is(j).1) {
            return Some(b + 1);
        }
    }
    starts().find_map(|s| {
        let mut u = s;
        while is(u).0 {
            u += 1;
        }
        (u > s).then_some(u)
    })
}

/// Calls `f` for every word of `text`.
pub fn split(rule: Rule, text: &str, mut f: impl FnMut(&str)) {
    let (marks, digits, small) = match rule {
        Rule::Plain { marks, digits } => (marks, digits, None),
        Rule::Cased { digits, short } => (false, digits, Some(short)),
        Rule::DeepSeek => return deepseek(text, f),
        Rule::Lines => {
            let mut rest = text;
            while !rest.is_empty() {
                let nl = rest.starts_with('\n');
                let n = rest.find(|c| (c == '\n') != nl).unwrap_or(rest.len());
                f(&rest[..n]);
                rest = &rest[n..];
            }
            return;
        }
    };
    let c: Vec<(usize, char)> = text.char_indices().collect();
    let n = c.len();
    let k = |i: usize| match c.get(i).map_or(K::End, |x| kind(x.1)) {
        K::Mark => if marks { K::Letter } else { K::Other },
        k => k,
    };
    let at = |i: usize| if i < n { c[i].0 } else { text.len() };
    let nl = |i: usize| i < n && matches!(c[i].1, '\r' | '\n');
    let mut i = 0;
    while i < n {
        let s = i;
        let ch = c[i].1;
        let l = if small.is_none() { contraction(&c, i) } else { 0 };
        let word = small.and_then(|short| cased(&c, i).map(|e| e + if short { contraction(&c, e) } else { 0 }));
        if l > 0 {
            i += l;
        } else if let Some(e) = word {
            i = e;
        } else if small.is_none() && !nl(i) && k(i) != K::Number && (k(i) == K::Letter || k(i + 1) == K::Letter) {
            i += 1;
            while k(i) == K::Letter {
                i += 1;
            }
        } else if k(i) == K::Number {
            while k(i) == K::Number && i - s < digits {
                i += 1;
            }
        } else if k(i) == K::Other || (ch == ' ' && k(i + 1) == K::Other) {
            i += (ch == ' ') as usize;
            while k(i) == K::Other {
                i += 1;
            }
            while nl(i) || (small.is_some() && i < n && c[i].1 == '/') {
                i += 1;
            }
        } else {
            let mut e = i;
            let mut last_nl = 0;
            while k(e) == K::Space {
                e += 1;
                if nl(e - 1) {
                    last_nl = e;
                }
            }
            i = if last_nl > 0 {
                last_nl
            } else if e - i > 1 && e < n {
                e - 1
            } else {
                e
            };
        }
        f(&text[at(s)..at(i)]);
    }
}

fn within(r: &[(u32, u32)], c: char) -> bool {
    r.iter().any(|&(a, b)| (a..=b).contains(&(c as u32)))
}

fn deepseek(text: &str, f: impl FnMut(&str)) {
    /// `\s?[class]+` or `[class]+` at the start of `s`
    fn run(s: &str, space: bool, class: impl Fn(char) -> bool) -> usize {
        let skip = s.chars().next().filter(|c| space && c.is_whitespace()).map_or(0, |c| c.len_utf8());
        let n = |from: usize| s[from..].find(|c| !class(c)).unwrap_or(s.len() - from);
        match n(skip) {
            0 => 0,
            l => skip + l,
        }
    }
    let rules: [&dyn Fn(&str) -> usize; 6] = [
        &|s| s.starts_with(['\r', '\n']) as usize,
        &|s| run(s, true, |c| within(&LETTERS, c)),
        &|s| run(s, true, |c| within(&SIGNS, c)),
        &|s| if s.chars().all(char::is_whitespace) { s.len() } else { 0 },
        &|s| run(s, false, |c| within(&ASIAN, c)),
        &|s| run(s, false, |c| kind(c) == K::Number),
    ];
    let mut parts = vec![text];
    for r in rules {
        let mut next = vec![];
        for p in parts {
            let (mut from, mut at) = (0, 0);
            while at < p.len() {
                match r(&p[at..]) {
                    0 => at += p[at..].chars().next().unwrap().len_utf8(),
                    n => {
                        next.extend((at > from).then_some(&p[from..at]));
                        next.push(&p[at..at + n]);
                        at += n;
                        from = at;
                    }
                }
            }
            next.extend((p.len() > from).then_some(&p[from..]));
        }
        parts = next;
    }
    parts.into_iter().for_each(f);
}

const LETTERS: [(u32, u32); 87] = [(0x41, 0x5a), (0x61, 0x7a), (0xb5, 0xb5), (0xc0, 0xd6), (0xd8, 0xf6), (0xf8, 0x1ba), (0x1bc, 0x1bf), (0x1c4, 0x293), (0x295, 0x2af), (0x370, 0x373), (0x376, 0x376), (0x377, 0x377), (0x37b, 0x37d), (0x37f, 0x37f), (0x386, 0x386), (0x388, 0x38a), (0x38c, 0x38c), (0x38e, 0x3a1), (0x3a3, 0x3f5), (0x3f7, 0x481), (0x48a, 0x52f), (0x531, 0x556), (0x10a0, 0x10c5), (0x13a0, 0x13f5), (0x13f8, 0x13fd), (0x1c90, 0x1cba), (0x1cbd, 0x1cbf), (0x1d00, 0x1d2b), (0x1d6b, 0x1d77), (0x1d79, 0x1d9a), (0x1e00, 0x1f15), (0x1f18, 0x1f1d), (0x1f20, 0x1f45), (0x1f48, 0x1f4d), (0x1f50, 0x1f57), (0x1f59, 0x1f59), (0x1f5b, 0x1f5b), (0x1f5d, 0x1f5d), (0x1f5f, 0x1f7d), (0x1f80, 0x1fb4), (0x1fb6, 0x1fbc), (0x1fbe, 0x1fbe), (0x1fc2, 0x1fc4), (0x1fc6, 0x1fcc), (0x1fd0, 0x1fd3), (0x1fd6, 0x1fdb), (0x1fe0, 0x1fec), (0x1ff2, 0x1ff4), (0x1ff6, 0x1ffc), (0x2102, 0x2102), (0x2107, 0x2107), (0x210a, 0x2113), (0x2115, 0x2115), (0x2119, 0x211d), (0x2124, 0x2124), (0x2126, 0x2126), (0x2128, 0x2128), (0x212a, 0x212d), (0x212f, 0x2134), (0x2139, 0x2139), (0x213c, 0x213f), (0x2145, 0x2149), (0x214e, 0x214e), (0x2183, 0x2183), (0x2184, 0x2184), (0x2c00, 0x2c7b), (0x2c7e, 0x2ce4), (0x2ceb, 0x2cee), (0x2cf2, 0x2cf2), (0x2cf3, 0x2cf3), (0xa640, 0xa66d), (0xa680, 0xa69b), (0xa722, 0xa76f), (0xa771, 0xa787), (0xa78b, 0xa78e), (0xab70, 0xabbf), (0xfb00, 0xfb06), (0xfb13, 0xfb17), (0xff21, 0xff3a), (0xff41, 0xff5a), (0x10400, 0x1044f), (0x104b0, 0x104d3), (0x104d8, 0x104fb), (0x10c80, 0x10cb2), (0x10cc0, 0x10cf2), (0x118a0, 0x118df), (0x1e900, 0x1e943)];
const SIGNS: [(u32, u32); 6] = [(0x21, 0x2f), (0x3a, 0x7e), (0xff01, 0xff0f), (0xff1a, 0xff5e), (0x2018, 0x201f), (0x3000, 0x3002)];
const ASIAN: [(u32, u32); 3] = [(0x4e00, 0x9fa5), (0x800, 0x4e00), (0xac00, 0xd7ff)];

#[cfg(test)]
mod tests {
    use super::*;

    fn words(r: Rule, s: &str) -> Vec<&str> {
        let mut v = vec![];
        let at = s.as_ptr() as usize;
        split(r, s, |w| v.push(&s[w.as_ptr() as usize - at..][..w.len()]));
        assert_eq!(v.concat(), s);
        v
    }

    /// Where llama.cpp takes a letter outside ASCII for both cases, the pattern of the model itself knows better.
    #[test]
    fn capitals_start_words() {
        let r = Rule::Cased { digits: 1, short: false };
        assert_eq!(words(r, "ПривітСвіт ЇЖАК'я parseHTTPResponse2"), ["Привіт", "Світ", " ЇЖАК", "'я", " parse", "HTTPResponse", "2"]);
        assert_eq!(words(r, "語ABC"), ["語", "ABC"]);
        assert_eq!(words(Rule::Cased { digits: 3, short: true }, "It's 12345"), ["It's", " ", "123", "45"]);
    }
}
