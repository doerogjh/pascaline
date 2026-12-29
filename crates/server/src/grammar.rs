//! Which bytes may come next: GBNF grammars, JSON schemas and tool calls, all compiled to the same byte automaton.
//!
//! A state is a set of stacks, as for any context-free grammar. Stacks and states are stored once and get numbers, and every
//! step that was taken is remembered, so inside of a long string the next byte costs one table lookup.
use crate::speech::{Form, MARK};
use serde_json::Value as Json;
use std::collections::HashMap;

pub type Result<T> = std::result::Result<T, String>;

/// A set of bytes.
type Set = [u64; 4];

fn has(s: &Set, b: u8) -> bool {
    s[b as usize / 64] >> (b % 64) & 1 == 1
}

#[derive(Clone, Debug)]
pub enum Expr {
    Text(String),
    /// Character ranges, both ends included.
    Class(Vec<(u32, u32)>),
    Bytes(Set),
    Seq(Vec<Expr>),
    Any(Vec<Expr>),
    /// At least, at most.
    Repeat(Box<Expr>, usize, Option<usize>),
    Rule(usize),
}

fn text(s: &str) -> Expr {
    Expr::Text(s.into())
}

/// Longer repetitions than this are not counted.
const COUNTED: usize = 4096;

#[derive(Clone, Copy, Debug)]
enum Op {
    Byte(u32),
    Call(u32),
    End,
}

/// Rules as alternatives, each a run of `Op`s that finishes with `End`.
#[derive(Default)]
pub struct Grammar {
    ops: Vec<Op>,
    sets: Vec<Set>,
    rules: Vec<Vec<u32>>,
}

#[derive(Default)]
struct Builder {
    g: Grammar,
    set_ids: HashMap<Set, u32>,
}

/// The byte sequences of the characters `lo..=hi`, which have the same length in UTF-8.
fn utf8(lo: u32, hi: u32, out: &mut Vec<Vec<(u8, u8)>>) {
    let bytes = |c: u32| {
        let mut b = [0; 4];
        char::from_u32(c).unwrap_or('\u{FFFD}').encode_utf8(&mut b).as_bytes().to_vec()
    };
    let (a, b) = (bytes(lo), bytes(hi));
    // split until all bytes after the first difference cover their whole range
    for i in 1..a.len() {
        let low = (1u32 << (6 * i)) - 1;
        if lo & !low != hi & !low {
            if lo & low != 0 {
                utf8(lo, lo | low, out);
                return utf8((lo | low) + 1, hi, out);
            }
            if hi & low != low {
                utf8(lo, (hi & !low) - 1, out);
                return utf8(hi & !low, hi, out);
            }
        }
    }
    out.push(a.iter().zip(&b).map(|(&a, &b)| (a, b)).collect());
}

impl Builder {
    fn set(&mut self, s: Set) -> Op {
        let n = self.set_ids.len() as u32;
        let id = *self.set_ids.entry(s).or_insert(n);
        if id == n {
            self.g.sets.push(s);
        }
        Op::Byte(id)
    }

    fn rule(&mut self, alternatives: Vec<Vec<Op>>) -> u32 {
        self.g.rules.push(vec![]);
        let r = self.g.rules.len() - 1;
        self.define(r, alternatives);
        r as u32
    }

    fn define(&mut self, r: usize, alternatives: Vec<Vec<Op>>) {
        for a in alternatives {
            let at = self.g.ops.len() as u32;
            self.g.ops.extend(a);
            self.g.ops.push(Op::End);
            self.g.rules[r].push(at);
        }
    }

    fn seq(&mut self, e: &Expr, out: &mut Vec<Op>) {
        match e {
            Expr::Text(s) => {
                for b in s.bytes() {
                    let mut set = [0; 4];
                    set[b as usize / 64] |= 1 << (b % 64);
                    out.push(self.set(set));
                }
            }
            Expr::Bytes(s) => out.push(self.set(*s)),
            Expr::Class(ranges) => {
                let mut one = [0u64; 4];
                let mut more = vec![];
                for &(lo, hi) in ranges {
                    // the surrogates are not characters
                    for (a, b) in [(0, 0x7F), (0x80, 0x7FF), (0x800, 0xD7FF), (0xE000, 0xFFFF), (0x10000, 0x10FFFF)] {
                        let (lo, hi) = (lo.max(a), hi.min(b));
                        if lo > hi {
                            continue;
                        }
                        if b == 0x7F {
                            (lo..=hi).for_each(|c| one[c as usize / 64] |= 1 << (c % 64));
                        } else {
                            utf8(lo, hi, &mut more);
                        }
                    }
                }
                let mut alternatives = vec![];
                if one != [0; 4] || more.is_empty() {
                    alternatives.push(vec![self.set(one)]);
                }
                for seq in more {
                    let ops = seq
                        .iter()
                        .map(|&(a, b)| {
                            let mut s = [0; 4];
                            (a..=b).for_each(|c| s[c as usize / 64] |= 1 << (c % 64));
                            self.set(s)
                        })
                        .collect();
                    alternatives.push(ops);
                }
                self.choice(alternatives, out);
            }
            Expr::Seq(v) => v.iter().for_each(|e| self.seq(e, out)),
            Expr::Any(v) => {
                let a = v
                    .iter()
                    .map(|e| {
                        let mut o = vec![];
                        self.seq(e, &mut o);
                        o
                    })
                    .collect();
                self.choice(a, out);
            }
            Expr::Repeat(e, least, most) => {
                let mut one = vec![];
                self.seq(e, &mut one);
                if one.len() > 1 {
                    one = vec![Op::Call(self.rule(vec![one]))];
                }
                (0..(*least).min(COUNTED)).for_each(|_| out.extend(&one));
                match most.map(|m| m.saturating_sub(*least)) {
                    Some(n) if n <= COUNTED => {
                        // up to n more: x (x (x ...)?)?
                        let mut inner = None;
                        for _ in 0..n {
                            let mut a = one.clone();
                            a.extend(inner.map(Op::Call));
                            inner = Some(self.rule(vec![a, vec![]]));
                        }
                        out.extend(inner.map(Op::Call));
                    }
                    _ => {
                        let r = self.g.rules.len();
                        self.g.rules.push(vec![]);
                        let mut a = one;
                        a.push(Op::Call(r as u32));
                        self.define(r, vec![a, vec![]]);
                        out.push(Op::Call(r as u32));
                    }
                }
            }
            Expr::Rule(r) => out.push(Op::Call(*r as u32)),
        }
    }

    fn choice(&mut self, mut a: Vec<Vec<Op>>, out: &mut Vec<Op>) {
        if a.len() == 1 {
            out.extend(a.remove(0));
        } else {
            let r = self.rule(a);
            out.push(Op::Call(r));
        }
    }
}

impl Grammar {
    /// Rule 0 is the start.
    pub fn new(rules: &[Expr]) -> Result<Grammar> {
        let mut b = Builder::default();
        b.g.rules = vec![vec![]; rules.len()];
        for (i, e) in rules.iter().enumerate() {
            let alternatives = if let Expr::Any(v) = e { v.iter().collect() } else { vec![e] };
            let a = alternatives
                .into_iter()
                .map(|e| {
                    let mut o = vec![];
                    b.seq(e, &mut o);
                    o
                })
                .collect();
            b.define(i, a);
        }
        b.g.check()?;
        Ok(b.g)
    }

    /// A rule that can call itself before it has read anything would never end.
    fn check(&self) -> Result<()> {
        let n = self.rules.len();
        let mut empty = vec![false; n];
        loop {
            let before = empty.clone();
            for r in 0..n {
                empty[r] = empty[r]
                    || self.rules[r].iter().any(|&a| {
                        self.ops[a as usize..].iter().take_while(|o| !matches!(o, Op::End)).all(|o| matches!(o, Op::Call(c) if before[*c as usize]))
                    });
            }
            if empty == before {
                break;
            }
        }
        // 0: new, 1: being looked at, 2: fine
        let mut seen = vec![0u8; n];
        for start in 0..n {
            let mut todo = vec![(start, false)];
            while let Some((r, left)) = todo.pop() {
                if left {
                    seen[r] = 2;
                    continue;
                }
                match seen[r] {
                    1 => return Err("the grammar has a left-recursive rule".into()),
                    2 => continue,
                    _ => {}
                }
                seen[r] = 1;
                todo.push((r, true));
                for &a in &self.rules[r] {
                    for o in &self.ops[a as usize..] {
                        let Op::Call(c) = o else { break };
                        if seen[*c as usize] == 1 {
                            return Err("the grammar has a left-recursive rule".into());
                        }
                        todo.push((*c as usize, false));
                        if !empty[*c as usize] {
                            break;
                        }
                    }
                }
            }
        }
        Ok(())
    }
}

/// Where a text is in a grammar.
pub struct Matcher {
    g: std::sync::Arc<Grammar>,
    /// (operation, stack below). Stack 0 is empty.
    stacks: Vec<(u32, u32)>,
    stack_ids: HashMap<(u32, u32), u32>,
    states: Vec<Vec<u32>>,
    state_ids: HashMap<Vec<u32>, u32>,
    steps: HashMap<(u32, u8), u32>,
    pub at: u32,
}

/// The state that allows nothing.
const DEAD: u32 = 0;

impl Matcher {
    pub fn new(g: std::sync::Arc<Grammar>) -> Matcher {
        let mut m = Matcher { g, stacks: vec![(0, 0)], stack_ids: HashMap::new(), states: vec![], state_ids: HashMap::new(), steps: HashMap::new(), at: 0 };
        m.state(vec![]);
        let g = m.g.clone();
        let (mut out, mut seen) = (vec![], vec![]);
        for &a in &g.rules[0] {
            m.open(a, 0, &mut out, &mut seen);
        }
        m.at = m.state(out);
        m
    }

    fn state(&mut self, mut s: Vec<u32>) -> u32 {
        s.sort_unstable();
        s.dedup();
        if let Some(&i) = self.state_ids.get(&s) {
            return i;
        }
        let i = self.states.len() as u32;
        self.states.push(s.clone());
        self.state_ids.insert(s, i);
        i
    }

    fn stack(&mut self, op: u32, below: u32) -> u32 {
        let n = self.stacks.len() as u32;
        let id = *self.stack_ids.entry((op, below)).or_insert(n);
        if id == n {
            self.stacks.push((op, below));
        }
        id
    }

    /// Follows calls and ends until every stack waits for a byte.
    fn open(&mut self, op: u32, below: u32, out: &mut Vec<u32>, seen: &mut Vec<(u32, u32)>) {
        if seen.contains(&(op, below)) {
            return;
        }
        seen.push((op, below));
        match self.g.ops[op as usize] {
            Op::Byte(_) => {
                let s = self.stack(op, below);
                out.push(s);
            }
            Op::Call(r) => {
                // nothing is left to do here after the call: do not come back
                let back = if matches!(self.g.ops[op as usize + 1], Op::End) { below } else { self.stack(op + 1, below) };
                let g = self.g.clone();
                for &a in &g.rules[r as usize] {
                    self.open(a, back, out, seen);
                }
            }
            Op::End if below == 0 => out.push(0),
            Op::End => {
                let (op, below) = self.stacks[below as usize];
                self.open(op, below, out, seen);
            }
        }
    }

    /// The state after `bytes`, or `None` if they do not fit.
    pub fn after(&mut self, mut s: u32, bytes: &[u8]) -> Option<u32> {
        for &b in bytes {
            s = match self.steps.get(&(s, b)) {
                Some(&n) => n,
                None => {
                    let (mut out, mut seen) = (vec![], vec![]);
                    for t in self.states[s as usize].clone() {
                        let (op, below) = self.stacks[t as usize];
                        if t != 0 && matches!(self.g.ops[op as usize], Op::Byte(c) if has(&self.g.sets[c as usize], b)) {
                            self.open(op + 1, below, &mut out, &mut seen);
                        }
                    }
                    let n = self.state(out);
                    self.steps.insert((s, b), n);
                    n
                }
            };
            if s == DEAD {
                return None;
            }
        }
        Some(s)
    }

    /// The text may end here.
    pub fn complete(&self) -> bool {
        self.states[self.at as usize].first() == Some(&0)
    }
    /// The text must end here.
    pub fn finished(&self) -> bool {
        self.states[self.at as usize] == [0]
    }
}

/// Reads GBNF, the grammar language of llama.cpp.
pub fn gbnf(src: &str) -> Result<Vec<Expr>> {
    struct P<'a> {
        s: &'a [char],
        i: usize,
        names: HashMap<String, usize>,
        rules: Vec<Option<Expr>>,
        /// Brackets that are open.
        depth: usize,
    }
    /// Every bracket inside another one takes a part of the stack.
    const DEEPEST: usize = 200;
    impl P<'_> {
        fn err<T>(&self, what: &str) -> Result<T> {
            let line = 1 + self.s[..self.i.min(self.s.len())].iter().filter(|c| **c == '\n').count();
            Err(format!("grammar, line {line}: {what}"))
        }
        fn peek(&self) -> char {
            self.s.get(self.i).copied().unwrap_or('\0')
        }
        fn space(&mut self, lines: bool) {
            loop {
                match self.peek() {
                    ' ' | '\t' => self.i += 1,
                    '\r' | '\n' if lines => self.i += 1,
                    '#' => {
                        while self.i < self.s.len() && self.peek() != '\n' {
                            self.i += 1;
                        }
                    }
                    _ => return,
                }
            }
        }
        fn name(&mut self) -> Option<String> {
            let from = self.i;
            while self.peek().is_ascii_alphanumeric() || ['-', '_'].contains(&self.peek()) {
                self.i += 1;
            }
            (self.i > from).then(|| self.s[from..self.i].iter().collect())
        }
        fn rule(&mut self, name: String) -> usize {
            let n = self.rules.len();
            let i = *self.names.entry(name).or_insert(n);
            if i == n {
                self.rules.push(None);
            }
            i
        }
        fn number(&mut self) -> Option<usize> {
            let from = self.i;
            while self.peek().is_ascii_digit() {
                self.i += 1;
            }
            self.s[from..self.i].iter().collect::<String>().parse().ok()
        }
        fn char(&mut self) -> Result<u32> {
            let c = self.peek();
            self.i += 1;
            if c != '\\' {
                return if self.i > self.s.len() { self.err("the text ends too early") } else { Ok(c as u32) };
            }
            let c = self.peek();
            self.i += 1;
            let digits = match c {
                'x' => 2,
                'u' => 4,
                'U' => 8,
                'n' => return Ok(10),
                'r' => return Ok(13),
                't' => return Ok(9),
                '\\' | '"' | '[' | ']' | '-' | '^' => return Ok(c as u32),
                _ => return self.err(&format!("unknown escape \\{c}")),
            };
            let h: String = self.s.get(self.i..self.i + digits).unwrap_or(&[]).iter().collect();
            self.i += digits;
            match u32::from_str_radix(&h, 16) {
                Ok(v) if h.len() == digits => Ok(v),
                _ => self.err("a character code needs hexadecimal digits"),
            }
        }
        fn any(&mut self, nested: bool) -> Result<Expr> {
            let mut v = vec![self.seq(nested)?];
            loop {
                let end = self.i;
                self.space(true);
                if self.peek() != '|' {
                    self.i = end;
                    break;
                }
                self.i += 1;
                self.space(true);
                v.push(self.seq(nested)?);
            }
            Ok(if v.len() == 1 { v.remove(0) } else { Expr::Any(v) })
        }
        fn seq(&mut self, nested: bool) -> Result<Expr> {
            let mut v: Vec<Expr> = vec![];
            loop {
                self.space(nested);
                let e = match self.peek() {
                    '"' => {
                        self.i += 1;
                        let mut s = String::new();
                        while self.peek() != '"' {
                            let c = self.char()?;
                            match char::from_u32(c) {
                                Some(c) => s.push(c),
                                None => return self.err("not a character"),
                            }
                        }
                        self.i += 1;
                        Expr::Text(s)
                    }
                    '[' => {
                        self.i += 1;
                        let not = self.peek() == '^';
                        self.i += not as usize;
                        let mut r = vec![];
                        while self.peek() != ']' {
                            let a = self.char()?;
                            let b = if self.peek() == '-' && self.s.get(self.i + 1).is_some_and(|c| *c != ']') {
                                self.i += 1;
                                self.char()?
                            } else {
                                a
                            };
                            r.push((a, b));
                        }
                        self.i += 1;
                        Expr::Class(if not { complement(r) } else { r })
                    }
                    '.' => {
                        self.i += 1;
                        Expr::Class(vec![(0, 0x10FFFF)])
                    }
                    '(' => {
                        self.i += 1;
                        self.depth += 1;
                        if self.depth > DEEPEST {
                            return self.err(&format!("more than {DEEPEST} brackets inside each other"));
                        }
                        self.space(true);
                        let e = self.any(true)?;
                        self.depth -= 1;
                        self.space(true);
                        if self.peek() != ')' {
                            return self.err("expected )");
                        }
                        self.i += 1;
                        e
                    }
                    c if c.is_ascii_alphanumeric() => {
                        let n = self.name().unwrap();
                        Expr::Rule(self.rule(n))
                    }
                    _ => return Ok(if v.len() == 1 { v.remove(0) } else { Expr::Seq(v) }),
                };
                let (least, most) = match self.peek() {
                    '*' => (0, None),
                    '+' => (1, None),
                    '?' => (0, Some(1)),
                    '{' => {
                        self.i += 1;
                        self.space(true);
                        let a = self.number();
                        self.space(true);
                        let mut b = a;
                        if self.peek() == ',' {
                            self.i += 1;
                            self.space(true);
                            b = self.number();
                            self.space(true);
                        }
                        if self.peek() != '}' || (a.is_none() && b.is_none()) {
                            return self.err("expected {n}, {n,}, {n,m} or {,m}");
                        }
                        (a.unwrap_or(0), b)
                    }
                    _ => {
                        v.push(e);
                        continue;
                    }
                };
                self.i += 1;
                v.push(Expr::Repeat(Box::new(e), least, most));
            }
        }
    }
    let chars: Vec<char> = src.chars().collect();
    let mut p = P { s: &chars, i: 0, names: HashMap::new(), rules: vec![], depth: 0 };
    p.rule("root".into());
    loop {
        p.space(true);
        if p.i >= p.s.len() {
            break;
        }
        let Some(n) = p.name() else { return p.err("expected a rule name") };
        p.space(false);
        if !p.s[p.i..].starts_with(&[':', ':', '=']) {
            return p.err("expected ::=");
        }
        p.i += 3;
        p.space(true);
        let e = p.any(false)?;
        p.space(false);
        if p.i < p.s.len() && !['\n', '\r'].contains(&p.peek()) {
            return p.err("expected the end of the line");
        }
        let r = p.rule(n);
        p.rules[r] = Some(e);
    }
    let missing = p.names.iter().find(|n| p.rules[*n.1].is_none()).map(|n| n.0.clone());
    match missing {
        Some(n) => Err(format!("grammar: rule \"{n}\" is not defined")),
        None => Ok(p.rules.into_iter().flatten().collect()),
    }
}

/// All characters outside of the ranges.
fn complement(mut r: Vec<(u32, u32)>) -> Vec<(u32, u32)> {
    r.sort_unstable();
    let (mut out, mut from) = (vec![], 0);
    for (a, b) in r {
        if a > from {
            out.push((from, a - 1));
        }
        from = from.max(b + 1);
    }
    if from <= 0x10FFFF {
        out.push((from, 0x10FFFF));
    }
    out
}

/// Builds the rules for JSON values that follow a schema.
pub struct Schema<'a> {
    root: &'a Json,
    pub rules: Vec<Expr>,
    refs: HashMap<String, usize>,
    /// Parts of the schema that the grammar does not enforce.
    pub ignored: Vec<String>,
    shared: HashMap<&'static str, usize>,
    /// Gemma's notation: names without quotation marks, strings between marks of their own, no spaces.
    gemma: bool,
}

fn opt(e: Expr) -> Expr {
    Expr::Repeat(Box::new(e), 0, Some(1))
}
fn many(e: Expr) -> Expr {
    Expr::Repeat(Box::new(e), 0, None)
}
fn class(r: &[(char, char)]) -> Expr {
    Expr::Class(r.iter().map(|&(a, b)| (a as u32, b as u32)).collect())
}

/// Keywords that only describe, or that `value` handles.
const KNOWN: [&str; 25] = [
    "type", "properties", "required", "additionalProperties", "items", "enum", "const", "anyOf", "oneOf", "allOf", "$ref", "$defs", "definitions", "minItems", "maxItems",
    "minLength", "maxLength", "title", "description", "default", "examples", "$schema", "$id", "$comment", "strict",
];

impl<'a> Schema<'a> {
    /// `rules` are numbered from its length on.
    pub fn new(root: &'a Json, rules: Vec<Expr>) -> Schema<'a> {
        Schema { root, rules, refs: HashMap::new(), ignored: vec![], shared: HashMap::new(), gemma: false }
    }

    /// A fixed value as it has to be written.
    fn fixed(&self, v: &Json) -> String {
        if !self.gemma {
            return v.to_string();
        }
        match v {
            Json::String(s) => format!("{MARK}{s}{MARK}"),
            Json::Array(a) => format!("[{}]", a.iter().map(|v| self.fixed(v)).collect::<Vec<_>>().join(",")),
            Json::Object(o) => format!("{{{}}}", o.iter().map(|(k, v)| format!("{k}:{}", self.fixed(v))).collect::<Vec<_>>().join(",")),
            v => v.to_string(),
        }
    }

    fn add(&mut self, e: Expr) -> Expr {
        self.rules.push(e);
        Expr::Rule(self.rules.len() - 1)
    }

    fn common(&mut self, name: &'static str) -> Expr {
        if let Some(&r) = self.shared.get(name) {
            return Expr::Rule(r);
        }
        let at = self.rules.len();
        self.rules.push(Expr::Seq(vec![]));
        self.shared.insert(name, at);
        let digits = || class(&[('0', '9')]);
        self.rules[at] = match name {
            "space" if self.gemma => text(""),
            "string" if self.gemma => {
                let rest = until(MARK, &mut self.rules);
                Expr::Seq(vec![text(MARK), rest])
            }
            "key" if self.gemma => Expr::Repeat(Box::new(Expr::Class(complement(b":,{}[]<>\"\n ".iter().map(|&b| (b as u32, b as u32)).collect()))), 1, None),
            "key" => self.common("string"),
            // one space, or a new line with its indent
            "space" => opt(Expr::Any(vec![text(" "), Expr::Seq(vec![text("\n"), Expr::Repeat(Box::new(class(&[(' ', ' '), ('\t', '\t')])), 0, Some(32))])])),
            "char" => Expr::Any(vec![
                Expr::Class(complement(vec![(0, 0x1F), ('"' as u32, '"' as u32), ('\\' as u32, '\\' as u32)])),
                Expr::Seq(vec![
                    text("\\"),
                    Expr::Any(vec![
                        class(&[('"', '"'), ('\\', '\\'), ('/', '/'), ('b', 'b'), ('f', 'f'), ('n', 'n'), ('r', 'r'), ('t', 't')]),
                        Expr::Seq(vec![text("u"), Expr::Repeat(Box::new(class(&[('0', '9'), ('a', 'f'), ('A', 'F')])), 4, Some(4))]),
                    ]),
                ]),
            ]),
            "string" => {
                let c = self.common("char");
                Expr::Seq(vec![text("\""), many(c), text("\"")])
            }
            "integer" => Expr::Seq(vec![
                opt(text("-")),
                Expr::Any(vec![text("0"), Expr::Seq(vec![class(&[('1', '9')]), Expr::Repeat(Box::new(digits()), 0, Some(17))])]),
            ]),
            "number" => {
                let i = self.common("integer");
                Expr::Seq(vec![
                    i,
                    opt(Expr::Seq(vec![text("."), Expr::Repeat(Box::new(digits()), 1, Some(17))])),
                    opt(Expr::Seq(vec![class(&[('e', 'e'), ('E', 'E')]), opt(class(&[('+', '+'), ('-', '-')])), Expr::Repeat(Box::new(digits()), 1, Some(3))])),
                ])
            }
            "value" => Expr::Any(["object", "array", "string", "number"].map(|n| self.common(n)).into_iter().chain([text("true"), text("false"), text("null")]).collect()),
            "object" => {
                let pair = self.common("pair");
                self.list("{", pair, "}", 0, None)
            }
            "pair" => {
                let (k, v) = (self.common("key"), self.common("value"));
                self.pair(k, v)
            }
            "array" => {
                let v = self.common("value");
                self.list("[", v, "]", 0, None)
            }
            _ => unreachable!("no common rule {name}"),
        };
        Expr::Rule(at)
    }

    fn pair(&mut self, k: Expr, v: Expr) -> Expr {
        let s = self.common("space");
        Expr::Seq(vec![k, text(":"), s, v])
    }

    fn list(&mut self, open: &str, e: Expr, close: &str, least: usize, most: Option<usize>) -> Expr {
        let s = self.common("space");
        let more = Expr::Seq(vec![text(","), s.clone(), e.clone()]);
        let full = Expr::Seq(vec![s.clone(), e, Expr::Repeat(Box::new(more), least.saturating_sub(1), most.map(|m| m.saturating_sub(1))), s.clone()]);
        let inside = match (least, most) {
            (_, Some(0)) => s,
            (0, _) => Expr::Any(vec![full, s]),
            _ => full,
        };
        Expr::Seq(vec![text(open), inside, text(close)])
    }

    fn resolve(&self, path: &str) -> Result<&'a Json> {
        let p = path.strip_prefix('#').ok_or(format!("schema: only references inside of the schema are supported, not \"{path}\""))?;
        self.root.pointer(p).ok_or(format!("schema: \"{path}\" does not exist"))
    }

    /// An object with the properties of all `parts`, written in their order.
    fn object(&mut self, parts: &[&'a Json]) -> Result<Expr> {
        let (mut props, mut need, mut more): (Vec<(&'a String, &'a Json)>, Vec<&str>, Option<&'a Json>) = (vec![], vec![], None);
        for p in parts {
            for (k, v) in p.get("properties").and_then(|p| p.as_object()).into_iter().flatten() {
                props.retain(|q| q.0 != k);
                props.push((k, v));
            }
            need.extend(p.get("required").and_then(|r| r.as_array()).into_iter().flatten().filter_map(|v| v.as_str()));
            more = p.get("additionalProperties").or(more);
        }
        if self.gemma {
            // its template sorts them
            props.sort_by_key(|p| p.0.to_lowercase());
        }
        let space = self.common("space");
        let extra = match more {
            Some(Json::Bool(false)) => None,
            // properties that are not named are left out unless the schema invites them
            None if !props.is_empty() => None,
            None => Some(self.common("pair")),
            Some(s) => {
                let (k, v) = (self.common("key"), self.value(s)?);
                let e = self.pair(k, v);
                Some(self.add(e))
            }
        };
        let comma = Expr::Seq(vec![text(","), space.clone()]);
        // what may follow, after no property and after some
        let mut rest = [text(""), text("")];
        if let Some(e) = extra {
            let list = many(Expr::Seq(vec![comma.clone(), e.clone()]));
            rest = [opt(Expr::Seq(vec![e, list.clone()])), list];
            rest = rest.map(|e| self.add(e));
        }
        for (k, v) in props.into_iter().rev() {
            let v = self.value(v)?;
            let name = if self.gemma { k.clone() } else { Json::String(k.clone()).to_string() };
            let p = self.pair(Expr::Text(name), v);
            let p = self.add(p);
            let with = [Expr::Seq(vec![p.clone(), rest[1].clone()]), Expr::Seq(vec![comma.clone(), p, rest[1].clone()])];
            rest = if need.contains(&k.as_str()) {
                with
            } else {
                let [a, b] = with;
                let [c, d] = rest;
                [Expr::Any(vec![a, c]), Expr::Any(vec![b, d])]
            };
            rest = rest.map(|e| self.add(e));
        }
        let [first, _] = rest;
        Ok(Expr::Seq(vec![text("{"), space.clone(), first, space, text("}")]))
    }

    /// The rule for a value.
    pub fn value(&mut self, s: &'a Json) -> Result<Expr> {
        let o = match s {
            Json::Bool(false) => return Err("schema: `false` allows no value".into()),
            Json::Bool(true) => return Ok(self.common("value")),
            Json::Object(o) => o,
            _ => return Err("schema: expected an object".into()),
        };
        if let Some(r) = o.get("$ref").and_then(|r| r.as_str()) {
            if let Some(&i) = self.refs.get(r) {
                return Ok(Expr::Rule(i));
            }
            let at = self.rules.len();
            self.rules.push(Expr::Seq(vec![]));
            self.refs.insert(r.into(), at);
            let to = self.resolve(r)?;
            self.rules[at] = self.value(to)?;
            return Ok(Expr::Rule(at));
        }
        for k in o.keys().filter(|k| !KNOWN.contains(&k.as_str())) {
            if !self.ignored.contains(k) {
                self.ignored.push(k.clone());
            }
        }
        if let Some(c) = o.get("const") {
            return Ok(Expr::Text(self.fixed(c)));
        }
        if let Some(e) = o.get("enum").and_then(|e| e.as_array()) {
            return Ok(Expr::Any(e.iter().map(|v| Expr::Text(self.fixed(v))).collect()));
        }
        if let Some(a) = o.get("anyOf").or(o.get("oneOf")).and_then(|a| a.as_array()) {
            return Ok(Expr::Any(a.iter().map(|s| self.value(s)).collect::<Result<_>>()?));
        }
        if let Some(a) = o.get("allOf").and_then(|a| a.as_array()) {
            if let ([one], false) = (&a[..], o.contains_key("properties")) {
                return self.value(one);
            }
            let mut parts = vec![s];
            for p in a {
                parts.push(match p.get("$ref").and_then(|r| r.as_str()) {
                    Some(r) => self.resolve(r)?,
                    None => p,
                });
            }
            return self.object(&parts);
        }
        let of = |me: &mut Self, t: &str| -> Result<Expr> {
            Ok(match t {
                "object" if o.contains_key("properties") || o.contains_key("additionalProperties") => me.object(&[s])?,
                "object" | "integer" | "number" => me.common(match t { "object" => "object", "integer" => "integer", _ => "number" }),
                "array" => {
                    let e = match o.get("items") {
                        Some(i) => me.value(i)?,
                        None => me.common("value"),
                    };
                    let n = |k: &str| o.get(k).and_then(|v| v.as_u64()).map(|v| v as usize);
                    let e = me.add(e);
                    me.list("[", e, "]", n("minItems").unwrap_or(0), n("maxItems"))
                }
                "string" => {
                    let n = |k: &str| o.get(k).and_then(|v| v.as_u64()).map(|v| v as usize);
                    match (n("minLength").unwrap_or(0), n("maxLength")) {
                        (0, None) => me.common("string"),
                        _ if me.gemma => me.common("string"),
                        (a, b) => {
                            let c = me.common("char");
                            Expr::Seq(vec![text("\""), Expr::Repeat(Box::new(c), a, b), text("\"")])
                        }
                    }
                }
                "boolean" => Expr::Any(vec![text("true"), text("false")]),
                "null" => text("null"),
                t => return Err(format!("schema: unknown type \"{t}\"")),
            })
        };
        match o.get("type") {
            Some(Json::String(t)) => of(self, t),
            Some(Json::Array(a)) => Ok(Expr::Any(a.iter().map(|t| of(self, t.as_str().unwrap_or(""))).collect::<Result<_>>()?)),
            _ if o.contains_key("properties") => of(self, "object"),
            _ if o.contains_key("items") => of(self, "array"),
            _ => Ok(self.common("value")),
        }
    }
}

/// One function the model may call.
#[derive(Clone, Debug)]
pub struct Tool {
    pub name: String,
    pub schema: Json,
}

impl Tool {
    /// The schema of an argument, if the tool has one with this name.
    pub fn argument(&self, name: &str) -> Option<&Json> {
        self.schema.get("properties")?.get(name)
    }
    /// The model writes strings as they are and everything else as JSON.
    pub fn is_text(&self, name: &str) -> bool {
        let Some(s) = self.argument(name) else { return true };
        match s.get("type") {
            Some(Json::String(t)) => t == "string",
            Some(_) => false,
            None => s.get("enum").and_then(|e| e.as_array()).is_some_and(|e| e.iter().all(|v| v.is_string())),
        }
    }
}

/// Any text up to and including the first `end`.
fn until(end: &str, rules: &mut Vec<Expr>) -> Expr {
    let e = end.as_bytes();
    let first = rules.len();
    // rule `first + i`: the last i bytes were the first i bytes of `end`
    for i in 0..e.len() {
        let mut to: HashMap<usize, Set> = HashMap::new();
        for b in 0..=255u8 {
            let mut seen = e[..i].to_vec();
            seen.push(b);
            let n = (0..=i + 1).rev().find(|&n| seen.ends_with(&e[..n])).unwrap();
            to.entry(n).or_insert([0; 4])[b as usize / 64] |= 1 << (b % 64);
        }
        let mut to: Vec<_> = to.into_iter().collect();
        to.sort_unstable();
        rules.push(Expr::Any(
            to.into_iter().map(|(n, s)| if n == e.len() { Expr::Bytes(s) } else { Expr::Seq(vec![Expr::Bytes(s), Expr::Rule(first + n)]) }).collect(),
        ));
    }
    Expr::Rule(first)
}

/// What follows the marker of a call: one of the functions with arguments that it has.
/// `one`: no second call, where calls stand together.
pub fn call(tools: &[Tool], form: &Form, one: bool) -> Result<Grammar> {
    match form {
        Form::Tags { call, arg, end } => tags(tools, call, arg, end),
        Form::Object { call, end, next, close, gemma } => {
            let mut rules = vec![Expr::Seq(vec![]), Expr::Seq(vec![])];
            let mut calls = vec![];
            for t in tools {
                let mut s = Schema::new(&t.schema, std::mem::take(&mut rules));
                s.gemma = *gemma;
                // a function without arguments still gets an empty object
                let v = match t.schema.get("properties").and_then(|p| p.as_object()) {
                    Some(p) if !p.is_empty() => s.value(&t.schema),
                    _ => Ok(text("{}")),
                };
                rules = s.rules;
                calls.push(Expr::Seq(vec![text(&format!("{}{}", t.name, call.1)), v.map_err(|e| format!("tool {}: {e}", t.name))?, text(end)]));
            }
            rules[1] = Expr::Any(calls);
            // between two calls of a list comes what stands before the first, without the bracket that opens it
            let again = next.map(|n| Expr::Seq(vec![text(&format!("{n}{}", call.0.trim_start_matches('['))), Expr::Rule(1)]));
            let more = again.filter(|_| !one).map_or(text(""), many);
            rules[0] = Expr::Seq(vec![text(call.0), Expr::Rule(1), more, text(close)]);
            Grammar::new(&rules)
        }
    }
}

/// The arguments in any order, none twice, and not without the required ones.
fn tags(tools: &[Tool], around: &(&str, &str), arg: &(&str, &str, &str), end: &str) -> Result<Grammar> {
    /// Arguments of one function that are followed one by one; each doubles the number of rules. Of the ones beyond, only the
    /// number is limited, so that a model that repeats itself comes to an end.
    const FOLLOWED: usize = 8;
    const FEWER: usize = 6;
    let mut rules = vec![Expr::Seq(vec![])];
    let free = until(arg.2, &mut rules);
    let mut calls = vec![];
    for t in tools {
        let mut names: Vec<&String> = t.schema.get("properties").and_then(|p| p.as_object()).map_or(vec![], |p| p.keys().collect());
        let need: Vec<&str> = t.schema.get("required").and_then(|r| r.as_array()).map_or(vec![], |r| r.iter().filter_map(|v| v.as_str()).collect());
        names.sort_by_key(|n| !need.contains(&n.as_str()));
        let mut values = vec![];
        for n in &names {
            let v = if t.is_text(n) {
                match t.argument(n).and_then(|a| a.get("enum")).and_then(|e| e.as_array()) {
                    Some(e) => Expr::Seq(vec![Expr::Any(e.iter().filter_map(|v| v.as_str()).map(text).collect()), text(arg.2)]),
                    None => free.clone(),
                }
            } else {
                let mut s = Schema::new(&t.schema, std::mem::take(&mut rules));
                let v = s.value(t.argument(n).unwrap());
                rules = s.rules;
                Expr::Seq(vec![v.map_err(|e| format!("tool {}: {e}", t.name))?, text(arg.2)])
            };
            rules.push(v);
            values.push(Expr::Rule(rules.len() - 1));
        }
        // rule `first + others * masks + left`: which followed arguments may still come, and how many of the others
        let followed = if names.len() <= FOLLOWED { names.len() } else { FEWER };
        let (first, masks) = (rules.len(), 1usize << followed);
        let must = names[..followed].iter().enumerate().filter(|n| need.contains(&n.1.as_str())).fold(0, |m, n| m | 1 << n.0);
        for others in 0..=names.len() - followed {
            for left in 0..masks {
                let mut a = vec![];
                for (i, (n, v)) in names.iter().zip(&values).enumerate() {
                    let next = match i < followed {
                        true if left >> i & 1 == 1 => others * masks + (left & !(1 << i)),
                        false if others > 0 => (others - 1) * masks + left,
                        _ => continue,
                    };
                    a.push(Expr::Seq(vec![text(&format!("{}{n}{}", arg.0, arg.1)), v.clone(), Expr::Rule(first + next)]));
                }
                if left & must == 0 {
                    a.push(text(end));
                }
                rules.push(Expr::Any(a));
            }
        }
        calls.push(Expr::Seq(vec![text(&format!("{}{}", t.name, around.1)), Expr::Rule(rules.len() - 1)]));
    }
    rules[0] = Expr::Seq(vec![text(around.0), Expr::Any(calls)]);
    Grammar::new(&rules)
}

/// A whole answer that follows a JSON schema, and the parts of the schema that are not enforced.
pub fn json(schema: &Json) -> Result<(Grammar, Vec<String>)> {
    let mut s = Schema::new(schema, vec![Expr::Seq(vec![])]);
    let v = s.value(schema)?;
    s.rules[0] = v;
    Ok((Grammar::new(&s.rules)?, s.ignored))
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::speech::QWEN;
    use serde_json::json;
    use std::sync::Arc;

    fn fits(m: &mut Matcher, s: &str) -> bool {
        let start = m.at;
        let end = m.after(start, s.as_bytes());
        m.at = end.unwrap_or(DEAD);
        let ok = end.is_some() && m.complete();
        m.at = start;
        ok
    }

    #[test]
    fn gbnf_rules() {
        let g = gbnf("# numbers\nroot ::= (sum \"\\n\")+ | [^a-zа-я]{2,3} \"!\"\nsum ::= n (\"+\" n)* # a sum\nn ::=\n  [1-9] [0-9]{,2} | \"є\" | \"\\u4e2d\" .\n").unwrap();
        let mut m = Matcher::new(Arc::new(Grammar::new(&g).unwrap()));
        for s in ["1+20+300\n", "є\n5\n", "中x\n", "中😀+1\n", "+-!", "ЖЄ?!"] {
            assert!(fits(&mut m, s), "{s:?}");
        }
        for s in ["", "1", "01\n", "1000\n", "1++2\n", "ab!", "жж!", "+!", "++++!"] {
            assert!(!fits(&mut m, s), "{s:?}");
        }
        for (s, e) in [("root ::= a", "\"a\" is not defined"), ("root ::= (", "line 1"), ("root = \"a\"", "::="), ("root ::= x \"a\"\nx ::= \"b\"? root", "left-recursive")] {
            let r = gbnf(s).and_then(|g| Grammar::new(&g).map(|_| ()));
            assert!(r.clone().is_err_and(|m| m.contains(e)), "{s:?}: {r:?}");
        }
        let deep = |n: usize| format!("root ::= {}\"a\"{}", "(".repeat(n), ")".repeat(n));
        assert!(gbnf(&deep(200)).is_ok_and(|g| Grammar::new(&g).is_ok()));
        assert!(gbnf(&deep(5000)).is_err_and(|e| e.contains("inside each other")));
    }

    #[test]
    fn schemas() {
        let s = json!({
            "type": "object",
            "properties": {
                "name": {"type": "string", "minLength": 2, "maxLength": 5},
                "age": {"type": ["integer", "null"]},
                "kind": {"enum": ["a", 2]},
                "tree": {"$ref": "#/$defs/node"},
                "tags": {"type": "array", "items": {"type": "string"}, "minItems": 1, "maxItems": 2},
                "when": {"type": "string", "format": "date"}
            },
            "required": ["name", "kind"],
            "$defs": {"node": {"type": "object", "properties": {"v": {"type": "number"}, "next": {"anyOf": [{"$ref": "#/$defs/node"}, {"type": "null"}]}}, "required": ["v", "next"], "additionalProperties": false}}
        });
        let (g, ignored) = super::json(&s).unwrap();
        assert_eq!(ignored, ["format"]);
        let mut m = Matcher::new(Arc::new(g));
        for t in [
            r#"{"name": "Іван", "kind": "a"}"#,
            "{\n  \"name\": \"a\\n\\u00e9\",\n  \"age\": -12,\n  \"kind\": 2\n}",
            r#"{"name":"ab","age":null,"kind":2,"tree":{"v":1.5e-3,"next":{"v":0,"next":null}},"tags":["x","y"]}"#,
        ] {
            assert!(serde_json::from_str::<Json>(t).is_ok() && fits(&mut m, t), "{t}");
        }
        for t in [r#"{"name": "a", "kind": 2}"#, r#"{"name": "abcdef", "kind": 2}"#, r#"{"kind": 2, "name": "ab"}"#, r#"{"name": "ab"}"#, r#"{"name": "ab", "kind": 2, "tags": []}"#, r#"{"name": "ab", "kind": 2, "x": 1}"#, r#"{"name": "ab", "kind": 2,}"#] {
            assert!(!fits(&mut m, t), "{t}");
        }
        let mut any = Matcher::new(Arc::new(super::json(&json!({"type": "object"})).unwrap().0));
        assert!(fits(&mut any, r#"{"a": [1, {"b": []}, "c", true], "d": {}}"#) && !fits(&mut any, "[1]"));
    }

    #[test]
    fn tool_calls() {
        let tools = [
            Tool { name: "run".into(), schema: json!({"type": "object", "properties": {"command": {"type": "string"}, "timeout": {"type": "integer"}, "mode": {"type": "string", "enum": ["a", "b"]}}, "required": ["command", "mode"]}) },
            Tool { name: "now".into(), schema: json!({"type": "object", "properties": {}}) },
        ];
        let mut m = Matcher::new(Arc::new(call(&tools, &QWEN.calls.as_ref().unwrap().form, false).unwrap()));
        let p = |n: &str, v: &str| format!("<parameter={n}>\n{v}\n</parameter>\n");
        let f = |n: &str, a: &[String]| format!("\n<function={n}>\n{}</function>\n</tool_call>", a.concat());
        assert!(fits(&mut m, &f("now", &[])));
        assert!(fits(&mut m, &f("run", &[p("command", "echo '</parameter>'\n\n</param\nдва"), p("mode", "b")])));
        assert!(fits(&mut m, &f("run", &[p("mode", "a"), p("timeout", "50"), p("command", "")])));
        let wide = Tool { name: "wide".into(), schema: json!({"type": "object", "properties": (0..12).map(|i| (format!("a{i}"), json!({"type": "integer"}))).collect::<serde_json::Map<_, _>>(), "required": ["a7"]}) };
        let mut w = Matcher::new(Arc::new(call(&[wide], &QWEN.calls.as_ref().unwrap().form, false).unwrap()));
        let all: Vec<String> = (0..12).rev().map(|i| p(&format!("a{i}"), "1")).collect();
        assert!(fits(&mut w, &f("wide", &all)) && fits(&mut w, &f("wide", &all[4..5])));
        assert!(!fits(&mut w, &f("wide", &all[..4])) && !fits(&mut w, &f("wide", &[&all[4..5], &all[4..5]].concat())));
        for bad in [f("run", &[p("command", "ls"), p("mode", "a"), p("command", "ls")]), f("run", &[p("command", "ls")]), f("run", &[p("command", "ls"), p("mode", "c")]), f("run", &[p("command", "ls"), p("mode", "a"), p("timeout", "x")]), f("ran", &[]), f("now", &[p("x", "1")])] {
            assert!(!fits(&mut m, &bad), "{bad}");
        }
        let end = m.after(m.at, f("now", &[]).as_bytes()).unwrap();
        m.at = end;
        assert!(m.finished());
    }
}
