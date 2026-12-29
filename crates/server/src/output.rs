//! Takes the model's text apart: reasoning, answer and tool calls, as it arrives.
use crate::grammar::Tool;
use crate::speech::{Form, MARK, Speech};
use serde_json::Value as Json;
use std::sync::Arc;

#[derive(Clone, Debug, PartialEq)]
pub enum Part {
    Reason(String),
    Text(String),
    /// A call of this function begins.
    Call(String),
    /// The next piece of its arguments as JSON.
    Args(String),
    CallEnd,
}

#[derive(PartialEq, Debug)]
enum In {
    /// Before `<|message|>`, where every part of an answer names its receiver.
    Head,
    Think,
    Text,
    /// Between the marker of a call and the first argument, or between two of them.
    Call,
    /// The value of an argument that is a string, or anything else.
    String,
    Value,
    /// The name of a function whose arguments are one object, that object, and what follows it.
    Name,
    Object,
    After,
}

pub struct Output {
    speech: &'static Speech,
    tools: Arc<Vec<Tool>>,
    stops: Vec<String>,
    at: In,
    /// Bytes that do not end with a whole character yet, then text that may still belong to a marker.
    bytes: Vec<u8>,
    buf: String,
    /// Nothing but line breaks so far in this part.
    fresh: bool,
    name: String,
    args: usize,
    /// What is open inside of an object, true for `{`; then whether a name comes next, a string is open, and a `\\` came before.
    open: Vec<bool>,
    key: bool,
    text: bool,
    escaped: bool,
    /// A stop sequence came up.
    pub stopped: Option<String>,
}

/// How much of the end of `s` might be the beginning of `m`.
fn partial(s: &str, m: &str) -> usize {
    (1..m.len().min(s.len() + 1)).rev().find(|&n| m.is_char_boundary(n) && s.ends_with(&m[..n])).unwrap_or(0)
}

fn quoted(s: &str) -> String {
    let q = Json::String(s.into()).to_string();
    q[1..q.len() - 1].to_string()
}

impl Output {
    /// `thinking`: the answer starts inside of the reasoning.
    pub fn new(speech: &'static Speech, tools: Arc<Vec<Tool>>, stops: Vec<String>, thinking: bool) -> Output {
        Output {
            speech,
            tools,
            stops: stops.into_iter().filter(|s| !s.is_empty()).collect(),
            at: if thinking { In::Think } else if speech.parts { In::Head } else { In::Text },
            bytes: vec![],
            buf: String::new(),
            fresh: true,
            name: String::new(),
            args: 0,
            open: vec![],
            key: false,
            text: false,
            escaped: false,
            stopped: None,
        }
    }

    pub fn push(&mut self, piece: &[u8], out: &mut Vec<Part>) {
        self.bytes.extend(piece);
        loop {
            match std::str::from_utf8(&self.bytes) {
                Ok(s) => {
                    self.buf.push_str(s);
                    self.bytes.clear();
                    break;
                }
                Err(e) => {
                    let n = e.valid_up_to();
                    self.buf.push_str(std::str::from_utf8(&self.bytes[..n]).unwrap());
                    match e.error_len() {
                        Some(bad) => {
                            self.buf.push('\u{FFFD}');
                            self.bytes.drain(..n + bad);
                        }
                        // the rest of the character is still to come
                        None => {
                            self.bytes.drain(..n);
                            break;
                        }
                    }
                }
            }
        }
        while self.stopped.is_none() && self.step(out) {}
    }

    /// The model is done.
    pub fn end(&mut self, out: &mut Vec<Part>) {
        if !self.bytes.is_empty() {
            self.bytes.clear();
            self.buf.push('\u{FFFD}');
        }
        if self.stopped.is_none() {
            let rest = std::mem::take(&mut self.buf);
            match self.at {
                In::Think => self.put(rest.trim_end(), out),
                In::Text => self.put(rest.trim_end_matches('\n'), out),
                In::String => out.push(Part::Args(quoted(&rest))),
                _ => {}
            }
        }
    }

    fn put(&mut self, s: &str, out: &mut Vec<Part>) {
        let s = if self.fresh { s.trim_start_matches(if std::ptr::eq(self.speech, &crate::speech::QWEN) { &['\n'][..] } else { &['\n', ' '] }) } else { s };
        if !s.is_empty() {
            self.fresh = false;
            out.push(if self.at == In::Think { Part::Reason(s.into()) } else { Part::Text(s.into()) });
        }
    }

    /// What opens thoughts in the middle of an answer. Qwen is told in the prompt whether to think, and keeps to it.
    fn thoughts(&self) -> Option<&'static str> {
        self.speech.think.filter(|_| !self.speech.parts && !std::ptr::eq(self.speech, &crate::speech::QWEN)).map(|t| t.0.trim_end())
    }

    fn go(&mut self, to: In, used: usize) {
        self.buf.drain(..used);
        self.at = to;
        self.fresh = true;
    }

    /// Handles what the buffer holds. False: more text is needed.
    fn step(&mut self, out: &mut Vec<Part>) -> bool {
        match self.at {
            // a model may begin with its thoughts although nobody asked for them
            In::Text if self.fresh && self.thoughts().is_some_and(|m| m.starts_with(self.buf.trim_start()) || self.buf.trim_start().starts_with(m)) && !self.buf.trim().is_empty() => {
                let (n, all) = (self.thoughts().map_or(0, str::len), self.buf.trim_start().len());
                if all < n {
                    return false;
                }
                self.go(In::Think, self.buf.len() - all + n);
                true
            }
            In::Think | In::Text => {
                let calls = self.speech.calls.as_ref().filter(|_| !self.tools.is_empty());
                let mut marker = if self.at == In::Think { self.speech.think.map(|t| t.1) } else { calls.map(|c| c.open) };
                let mut found = marker.and_then(|m| self.buf.find(m));
                let mut to = if self.at == In::Think {
                    if self.speech.parts { In::Head } else { In::Text }
                } else if calls.is_some_and(|c| matches!(c.form, Form::Object { .. })) {
                    In::Name
                } else {
                    In::Call
                };
                if let (In::Text, Some(c)) = (&self.at, calls.filter(|c| c.alone)) {
                    // nothing but the beginning of the answer can be a call
                    let s = self.buf.trim_start();
                    if !self.fresh || !(s.starts_with(c.open) || c.open.starts_with(s)) {
                        (marker, found) = (None, None);
                    } else if found.is_none() {
                        return false;
                    }
                }
                const PART: &str = "<|eom|>";
                if self.at == In::Text && self.speech.parts {
                    let p = self.buf.find(PART);
                    if p.is_some_and(|p| found.is_none_or(|f| p < f)) {
                        (marker, found, to) = (Some(PART), p, In::Head);
                    }
                }
                if self.at == In::Text {
                    let first = self.stops.iter().filter_map(|s| self.buf.find(s.as_str()).map(|p| (p, s))).min();
                    if let Some((p, s)) = first.filter(|f| found.is_none_or(|p| f.0 < p)) {
                        let (text, s) = (self.buf[..p].to_string(), s.clone());
                        self.put(&text, out);
                        self.stopped = Some(s);
                        return false;
                    }
                }
                if let Some(p) = found {
                    let text = self.buf[..p].trim_end().to_string();
                    self.put(&text, out);
                    self.go(to, p + marker.unwrap().len());
                    (self.name, self.args) = (String::new(), 0);
                    return true;
                }
                // line breaks before a marker do not belong to the text
                let mut hold = marker.map_or(0, |m| partial(&self.buf, m));
                if self.at == In::Text {
                    hold = self.stops.iter().map(|s| partial(&self.buf, s)).fold(hold, usize::max);
                    if self.speech.parts {
                        hold = hold.max(partial(&self.buf, PART));
                    }
                }
                let keep = self.buf[..self.buf.len() - hold].trim_end().len();
                let text: String = self.buf.drain(..keep).collect();
                self.put(&text, out);
                false
            }
            In::Head => {
                const END: &str = "<|message|>";
                let Some(p) = self.buf.find(END) else { return false };
                let to = self.buf[..p].rsplit_once("to=").map_or("user", |t| t.1.trim());
                self.go(if to == "self" { In::Think } else { In::Text }, p + END.len());
                true
            }
            In::Call => {
                let Some(Form::Tags { call, arg, end }) = self.speech.calls.as_ref().map(|c| &c.form) else { return false };
                let s = self.buf.trim_start();
                let skipped = self.buf.len() - s.len();
                let (done, over) = end.split_once('\n').unwrap_or((end, ""));
                for (kind, open, close) in [(0, call.0.trim(), call.1.trim()), (1, arg.0, arg.1.trim()), (2, done, ""), (3, over, "")] {
                    if let Some(rest) = s.strip_prefix(open) {
                        let Some(n) = rest.find(close) else { return false };
                        let word = rest[..n].to_string();
                        let mut used = skipped + open.len() + n + close.len();
                        match kind {
                            0 => {
                                self.name = word.clone();
                                out.push(Part::Call(word));
                            }
                            1 => {
                                // the line break after the name
                                if arg.1.ends_with('\n') {
                                    match self.buf[used..].chars().next() {
                                        None => return false,
                                        Some('\n') => used += 1,
                                        _ => {}
                                    }
                                }
                                let text = self.tools.iter().find(|t| t.name == self.name).is_none_or(|t| t.is_text(&word));
                                out.push(Part::Args(format!("{}\"{}\": {}", if self.args == 0 { "{" } else { ", " }, quoted(&word), if text { "\"" } else { "" })));
                                self.args += 1;
                                self.go(if text { In::String } else { In::Value }, used);
                                return true;
                            }
                            2 => {
                                out.push(Part::Args(if self.args == 0 { "{}" } else { "}" }.into()));
                                out.push(Part::CallEnd);
                            }
                            _ => {
                                self.go(In::Text, used);
                                return true;
                            }
                        }
                        self.go(In::Call, used);
                        return true;
                    }
                }
                false
            }
            In::Name | In::After | In::Object => self.object(out),
            In::String | In::Value => {
                let Some(Form::Tags { arg, .. }) = self.speech.calls.as_ref().map(|c| &c.form) else { return false };
                let close = arg.2.trim_end();
                let text = self.at == In::String;
                if let Some(p) = self.buf.find(close) {
                    let v = &self.buf[..p];
                    out.push(Part::Args(if text {
                        quoted(v) + "\""
                    } else {
                        // a value that is no JSON is a string after all
                        serde_json::from_str::<Json>(v).unwrap_or_else(|_| Json::String(v.into())).to_string()
                    }));
                    self.go(In::Call, p + close.len());
                    return true;
                }
                if text {
                    let keep = self.buf.len() - partial(&self.buf, close);
                    if keep > 0 {
                        let s: String = self.buf.drain(..keep).collect();
                        out.push(Part::Args(quoted(&s)));
                    }
                }
                false
            }
        }
    }

    /// A call whose arguments are one object.
    fn object(&mut self, out: &mut Vec<Part>) -> bool {
        let Some(Form::Object { call, end, next, close, gemma }) = self.speech.calls.as_ref().map(|c| &c.form) else { return false };
        match self.at {
            In::Name => {
                // with nothing between them the object itself ends the name
                let stop = if call.1.is_empty() { "{" } else { call.1 };
                let Some(p) = self.buf.find(stop) else { return false };
                let name = self.buf[..p].trim_start();
                let name = name.strip_prefix(call.0).or(name.strip_prefix(call.0.trim_start_matches('['))).unwrap_or(name);
                out.push(Part::Call(name.trim().into()));
                self.go(In::Object, p + call.1.len());
                (self.key, self.text, self.escaped) = (false, false, false);
                self.open.clear();
                true
            }
            In::After => {
                let again = next.map(|n| format!("{end}{n}"));
                let last = format!("{end}{close}");
                for (s, to) in [(Some(&last), In::Text), (again.as_ref(), In::Name)] {
                    let Some(s) = s else { continue };
                    if self.buf.starts_with(s.as_str()) {
                        self.go(to, s.len());
                        return true;
                    }
                    if s.starts_with(self.buf.as_str()) {
                        return false;
                    }
                }
                self.go(In::Text, 0);
                true
            }
            _ if *gemma => self.gemma(out),
            _ => {
                let mut over = None;
                for (i, c) in self.buf.char_indices() {
                    if self.text {
                        self.text = c != '"' || self.escaped;
                        self.escaped = c == '\\' && !self.escaped;
                        continue;
                    }
                    match c {
                        '"' => self.text = true,
                        '{' | '[' => self.open.push(c == '{'),
                        '}' | ']' => {
                            self.open.pop();
                            if self.open.is_empty() {
                                over = Some(i + 1);
                                break;
                            }
                        }
                        _ => {}
                    }
                }
                let piece: String = self.buf.drain(..over.unwrap_or(self.buf.len())).collect();
                if !piece.is_empty() {
                    out.push(Part::Args(piece));
                }
                if over.is_some() {
                    out.push(Part::CallEnd);
                    self.go(In::After, 0);
                }
                over.is_some()
            }
        }
    }

    /// Gemma's notation becomes JSON piece by piece.
    fn gemma(&mut self, out: &mut Vec<Part>) -> bool {
        loop {
            if self.text {
                if let Some(p) = self.buf.find(MARK) {
                    out.push(Part::Args(quoted(&self.buf[..p]) + "\""));
                    self.buf.drain(..p + MARK.len());
                    self.text = false;
                    continue;
                }
                let keep = self.buf.len() - partial(&self.buf, MARK);
                if keep > 0 {
                    let s: String = self.buf.drain(..keep).collect();
                    out.push(Part::Args(quoted(&s)));
                }
                return false;
            }
            let Some(c) = self.buf.chars().next() else { return false };
            let used = match c {
                '{' | '[' => {
                    self.open.push(c == '{');
                    self.key = c == '{';
                    out.push(Part::Args(c.into()));
                    1
                }
                '}' | ']' => {
                    self.open.pop();
                    self.key = false;
                    out.push(Part::Args(c.into()));
                    if self.open.is_empty() {
                        out.push(Part::CallEnd);
                        self.go(In::After, 1);
                        return true;
                    }
                    1
                }
                ',' => {
                    self.key = self.open.last() == Some(&true);
                    out.push(Part::Args(", ".into()));
                    1
                }
                c if c.is_whitespace() => c.len_utf8(),
                _ if self.key => {
                    let Some(p) = self.buf.find(':') else { return false };
                    out.push(Part::Args(format!("\"{}\": ", quoted(self.buf[..p].trim_matches('"').trim()))));
                    self.key = false;
                    p + 1
                }
                _ if self.buf.starts_with(MARK) => {
                    out.push(Part::Args("\"".into()));
                    self.text = true;
                    MARK.len()
                }
                _ if MARK.starts_with(self.buf.as_str()) => return false,
                _ => {
                    let Some(p) = self.buf.find([',', '}', ']']) else { return false };
                    let v = self.buf[..p].trim();
                    out.push(Part::Args(if serde_json::from_str::<Json>(v).is_ok() { v.into() } else { format!("\"{}\"", quoted(v)) }));
                    p
                }
            };
            self.buf.drain(..used);
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::speech::QWEN;
    use serde_json::json;

    /// The same text in pieces of every size must give the same parts.
    fn all(text: &str, tools: &[Tool], stops: &[&str], thinking: bool) -> (String, String, Vec<(String, Json)>) {
        spoken(&QWEN, text, tools, stops, thinking)
    }

    fn spoken(speech: &'static Speech, text: &str, tools: &[Tool], stops: &[&str], thinking: bool) -> (String, String, Vec<(String, Json)>) {
        let mut first = None;
        for n in 1..=text.len() {
            let mut o = Output::new(speech, Arc::new(tools.to_vec()), stops.iter().map(|s| s.to_string()).collect(), thinking);
            let mut v = vec![];
            text.as_bytes().chunks(n).for_each(|c| o.push(c, &mut v));
            o.end(&mut v);
            let (mut r, mut t, mut c): (String, String, Vec<(String, String)>) = Default::default();
            for p in v {
                match p {
                    Part::Reason(s) => r += &s,
                    Part::Text(s) => t += &s,
                    Part::Call(s) => c.push((s, String::new())),
                    Part::Args(s) => c.last_mut().unwrap().1 += &s,
                    Part::CallEnd => {}
                }
            }
            let got = (r, t, c.into_iter().map(|(n, a)| (n, serde_json::from_str(&a).unwrap())).collect::<Vec<_>>());
            assert_eq!(first.get_or_insert(got.clone()), &got, "pieces of {n} bytes");
        }
        first.unwrap()
    }

    #[test]
    fn parts() {
        let tools = [Tool { name: "write".into(), schema: json!({"properties": {"path": {"type": "string"}, "n": {"type": "integer"}, "list": {"type": "array"}}}) }, Tool { name: "now".into(), schema: json!({}) }];
        let call = "<tool_call>\n<function=write>\n<parameter=path>\na \"b\"\n\n<x> ї\n</parameter>\n<parameter=n>\n7\n</parameter>\n<parameter=list>\n[1, \"</b>\"]\n</parameter>\n</function>\n</tool_call>";
        let (r, t, c) = all(&format!("\nHm </thin.\n\nOk.\n</think>\n\nДобре <tool\n\n{call}\n<tool_call>\n<function=now>\n</function>\n</tool_call>"), &tools, &[], true);
        assert_eq!((r.as_str(), t.as_str()), ("Hm </thin.\n\nOk.", "Добре <tool"));
        assert_eq!(c, [("write".into(), json!({"path": "a \"b\"\n\n<x> ї", "n": 7, "list": [1, "</b>"]})), ("now".into(), json!({}))]);
        // without tools a marker is text
        assert_eq!(all("a <tool_call> b\n", &[], &[], false).1, "a <tool_call> b");
        assert_eq!(all("one END</think> two", &[], &["END</", "zzz"], false).1, "one ");
        assert_eq!(all("still thinking END", &[], &["END"], true).0, "still thinking END");
    }

    /// The calls of every family, as their templates write them, must follow the grammar and come out the same.
    #[test]
    fn families() {
        use crate::grammar::{Matcher, call};
        let props = json!({"path": {"type": "string"}, "n": {"type": "integer"}, "list": {"type": "array", "items": {"type": "string"}}, "at": {"type": "object", "properties": {"x": {"type": "number"}, "deep": {"type": "boolean"}}}});
        let tools = [Tool { name: "write".into(), schema: json!({"type": "object", "properties": props, "required": ["path"]}) }, Tool { name: "now".into(), schema: json!({"type": "object", "properties": {}}) }];
        let args = json!({"path": "a \"b\"\n{x} [ї]", "n": 7, "list": ["1", "}]"], "at": {"x": 1.5, "deep": true}});
        let a = r#"{"path": "a \"b\"\n{x} [ї]", "n": 7, "list": ["1", "}]"], "at": {"x": 1.5, "deep": true}}"#;
        let of = Speech::of;
        for (s, before, calls, after) in [
            (of("[TOOL_CALLS]"), "Hm.", vec![format!("[TOOL_CALLS]write[ARGS]{a}"), "[TOOL_CALLS]now[ARGS]{}".into()], ""),
            (of("<TOOLCALL>"), "Hm.\n\n", vec![format!("<TOOLCALL>[{{\"name\": \"write\", \"arguments\": {a}}}, {{\"name\": \"now\", \"arguments\": {{}}}}]</TOOLCALL>")], ""),
            (of("\"parameters\": <|start_header_id|>"), "", vec![format!("{{\"name\": \"write\", \"parameters\": {a}}}")], ""),
            (of("tool▁calls▁begin"), "Hm.", vec![format!("<｜tool▁calls▁begin｜><｜tool▁call▁begin｜>function<｜tool▁sep｜>write\n```json\n{a}\n```<｜tool▁call▁end｜>\n<｜tool▁call▁begin｜>function<｜tool▁sep｜>now\n```json\n{{}}\n```<｜tool▁call▁end｜><｜tool▁calls▁end｜>")], ""),
            (of("<|tool_call>call:"), "Hm.", vec!["<|tool_call>call:write{at:{deep:true,x:1.5},list:[<|\"|>1<|\"|>,<|\"|>}]<|\"|>],n:7,path:<|\"|>a \"b\"\n{x} [ї]<|\"|>}<tool_call|>".into(), "<|tool_call>call:now{}<tool_call|>".into()], ""),
            (
                of("<atem:function_calls>"),
                " to=commentary<|message|>Hm.<|eom|><|start|>assistant to=write<|message|>",
                vec![
                    "<atem:function_calls>\n<atem:invoke name=\"write\">\n<atem:parameter name=\"path\">a \"b\"\n{x} [ї]</atem:parameter>\n<atem:parameter name=\"n\">7</atem:parameter>\n<atem:parameter name=\"list\">[\"1\", \"}]\"]</atem:parameter>\n<atem:parameter name=\"at\">{\"x\": 1.5, \"deep\": true}</atem:parameter>\n</atem:invoke>\n</atem:function_calls>".into(),
                    "<|eom|><|start|>assistant to=now<|message|><atem:function_calls>\n<atem:invoke name=\"now\">\n</atem:invoke>\n</atem:function_calls>".into(),
                ],
                "",
            ),
        ] {
            let c = s.calls.as_ref().unwrap();
            let mut m = Matcher::new(Arc::new(call(&tools, &c.form, false).unwrap()));
            for t in &calls {
                let t = &t[t.find(c.open).unwrap() + c.open.len()..];
                let start = m.at;
                m.at = m.after(start, t.as_bytes()).unwrap_or_else(|| panic!("the grammar refuses {t}"));
                assert!(m.finished(), "{t}");
                m.at = start;
            }
            let (_, t, got) = spoken(s, &format!("{before}{}{after}", calls.concat()), &tools, &[], false);
            assert_eq!(t, if before.is_empty() { "" } else { "Hm." }, "{calls:?}");
            assert_eq!(got[0], ("write".into(), args.clone()));
            assert_eq!(got.get(1), if c.alone { None } else { Some(("now".to_string(), json!({}))) }.as_ref());
        }
        let muse = of("<atem:function_calls>");
        let r = spoken(muse, "Why?<|eom|><|start|>assistant to=self<|message|>So.<|eom|><|start|>assistant to=user<|message|>Yes <|e", &tools, &[], true);
        assert_eq!((r.0.as_str(), r.1.as_str()), ("Why?So.", "Yes <|e"));
        // JSON that is no call, and Gemma's reasoning
        assert_eq!(spoken(of("\"parameters\": <|start_header_id|>"), "{\"name\": 5}", &tools, &[], false).1, "{\"name\": 5}");
        let r = spoken(of("<|tool_call>call:"), "Why?\n<channel|>Yes", &[], &[], true);
        assert_eq!((r.0.as_str(), r.1.as_str()), ("Why?", "Yes"));
        let r = spoken(of("<|tool_call>call:"), "<|channel>thought\nWhy?\n<channel|>Yes <|channel>", &[], &[], false);
        assert_eq!((r.0.as_str(), r.1.as_str()), ("Why?", "Yes <|channel>"));
        assert_eq!(spoken(of("<|tool_call>call:"), "<b", &[], &[], false).1, "<b");
        assert_eq!(all("<think>\nas text", &[], &[], false).1, "<think>\nas text");
    }
}
