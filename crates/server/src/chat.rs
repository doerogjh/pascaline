//! From a list of messages to tokens, with the chat template of the model file.
use crate::speech::Speech;
use gguf::Gguf;
use gguf::tokenizer::Tokenizer;
use minijinja::syntax::SyntaxConfig;
use minijinja::value::{Kwargs, Serde, ValueKind};
use minijinja::{Environment, Error, ErrorKind, Value};
use serde_json::{Value as Json, json};

pub type Result<T> = std::result::Result<T, String>;

pub struct Template {
    env: Environment<'static>,
    /// Tokens that begin a turn. After the first of them comes the name of the role.
    start: Option<u32>,
    user: Vec<u32>,
    pub speech: &'static Speech,
    /// The template shows the model its tools.
    pub tools: bool,
    /// A switch in the text of a message instead of a variable.
    no_think: bool,
    bos: String,
    eos: String,
    /// What the model writes between its reasoning and the answer.
    pub gap: Vec<u32>,
}

/// How much the model should think before it answers.
#[derive(Clone, Copy, PartialEq, Debug)]
pub enum Think {
    /// What the template does by itself.
    Default,
    Off,
    Low,
    High,
    Max,
}

pub struct Prompt {
    pub tokens: Vec<u32>,
    /// Positions where a later request may branch off.
    pub cuts: Vec<usize>,
    /// The template has opened the reasoning, so the answer starts inside of it.
    pub thinking: bool,
}

/// JSON as Python writes it: the models have seen their tools in this form.
fn python_json(v: &Value, indent: Option<usize>, depth: usize, out: &mut String) -> std::result::Result<(), Error> {
    let line = |out: &mut String, depth: usize| {
        if let Some(n) = indent {
            out.push('\n');
            out.extend(std::iter::repeat_n(' ', n * depth));
        }
    };
    let comma = if indent.is_some() { "," } else { ", " };
    match v.kind() {
        ValueKind::Undefined | ValueKind::None => out.push_str("null"),
        ValueKind::Map => {
            out.push('{');
            let mut n = 0;
            for k in v.try_iter()? {
                out.push_str(if n > 0 { comma } else { "" });
                line(out, depth + 1);
                out.push_str(&Json::String(k.to_string()).to_string());
                out.push_str(": ");
                python_json(&v.get_item(&k)?, indent, depth + 1, out)?;
                n += 1;
            }
            if n > 0 {
                line(out, depth);
            }
            out.push('}');
        }
        ValueKind::Seq | ValueKind::Iterable => {
            out.push('[');
            let mut n = 0;
            for x in v.try_iter()? {
                out.push_str(if n > 0 { comma } else { "" });
                line(out, depth + 1);
                python_json(&x, indent, depth + 1, out)?;
                n += 1;
            }
            if n > 0 {
                line(out, depth);
            }
            out.push(']');
        }
        ValueKind::String => out.push_str(&Json::String(v.to_string()).to_string()),
        ValueKind::Bool | ValueKind::Number => out.push_str(&serde_json::to_string(v).map_err(|e| Error::new(ErrorKind::InvalidOperation, e.to_string()))?),
        k => return Err(Error::new(ErrorKind::InvalidOperation, format!("{k} is not JSON"))),
    }
    Ok(())
}

fn tojson(v: Value, args: Kwargs) -> std::result::Result<Value, Error> {
    let indent: Option<usize> = args.get("indent")?;
    // the text is always written as it is
    let _: Option<bool> = args.get("ensure_ascii")?;
    args.assert_all_used()?;
    let mut s = String::new();
    python_json(&v, indent, 0, &mut s)?;
    Ok(Value::from(s))
}

/// Applies `f` to every string, but not to the names of fields.
fn strings(v: &Json, f: &dyn Fn(&str) -> String) -> Json {
    match v {
        Json::String(s) => Json::String(f(s)),
        Json::Array(a) => Json::Array(a.iter().map(|x| strings(x, f)).collect()),
        Json::Object(o) => Json::Object(o.iter().map(|(k, x)| (k.clone(), strings(x, f))).collect()),
        v => v.clone(),
    }
}

/// The date in local time, for templates that tell the model what day it is.
fn date(format: String) -> String {
    host::clock::format(host::clock::now(), &format)
}

/// The same conversation for templates that want one system prompt, turns by turns, and one call at a time.
fn tidy(messages: &Json, single: bool) -> Json {
    let mut out: Vec<Json> = vec![];
    let text = |m: &Json| m["content"].as_str().unwrap_or("").to_string();
    let system: Vec<String> = messages.as_array().into_iter().flatten().filter(|m| m["role"] == "system").map(text).collect();
    if !system.is_empty() {
        out.push(json!({"role": "system", "content": system.join("\n\n")}));
    }
    let all: Vec<&Json> = messages.as_array().into_iter().flatten().filter(|m| m["role"] != "system").collect();
    let mut i = 0;
    while i < all.len() {
        let m = all[i];
        i += 1;
        let calls = m.get("tool_calls").and_then(|c| c.as_array()).map_or(0, |c| c.len());
        if single && calls > 1 {
            // every call with its own result
            let results: Vec<&Json> = all[i..].iter().take_while(|r| r["role"] == "tool").copied().collect();
            i += results.len();
            for (n, c) in m["tool_calls"].as_array().unwrap().iter().enumerate() {
                let mut one = m.clone();
                one["tool_calls"] = json!([c]);
                if n > 0 {
                    one["content"] = "".into();
                }
                out.push(one);
                out.extend(results.iter().enumerate().filter(|r| r.1.get("tool_call_id").map_or(r.0 == n, |id| Some(id) == c.get("id"))).map(|r| (*r.1).clone()));
            }
            continue;
        }
        // Mistral's template wants an answer between the result of a tool and what the user says next, such as an agent's request for a summary
        if m["role"] == "user" && out.last().is_some_and(|l| l["role"] == "tool") {
            out.push(json!({"role": "assistant", "content": "OK."}));
        }
        match out.last_mut() {
            Some(l) if l["role"] == m["role"] && m["role"] != "tool" && calls == 0 && l.get("tool_calls").is_none() => l["content"] = format!("{}\n\n{}", text(l), text(m)).into(),
            _ => out.push(m.clone()),
        }
    }
    out.into()
}

impl Template {
    pub fn new(g: &Gguf, tok: &Tokenizer) -> Result<Template> {
        let src = g.s("tokenizer.chat_template").ok_or("the model file has no chat template")?;
        let mut t = Template::from_source(src, tok)?;
        let name = |k: &str| g.u(k).and_then(|i| tok.tokens.get(i as usize)).map_or(String::new(), |b| String::from_utf8_lossy(b).into_owned());
        (t.bos, t.eos) = (name("tokenizer.ggml.bos_token_id"), name("tokenizer.ggml.eos_token_id"));
        Ok(t)
    }

    pub fn from_source(src: &str, tok: &Tokenizer) -> Result<Template> {
        // `generation` blocks only mark what to train on
        let mut src = src.to_string();
        for (from, to) in [("generation", "if true"), ("endgeneration", "endif")] {
            for (a, b) in [("{%-", "-%}"), ("{%", "%}"), ("{%-", "%}"), ("{%", "-%}")] {
                src = src.replace(&format!("{a} {from} {b}"), &format!("{a} {to} {b}"));
            }
        }
        // Mistral leaves the date in its default prompt to the program
        for (day, f) in [("{today}", "date"), ("{yesterday}", "yesterday")] {
            if src.contains("set default_system_message = '") {
                src = src.replace(day, &format!("' ~ {f}_of_today() ~ '"));
            }
        }
        let mut env = Environment::new();
        env.add_function("strftime_now", date);
        env.add_function("date_of_today", || date("%Y-%m-%d".into()));
        env.add_function("yesterday_of_today", || host::clock::format(host::clock::now() - 86400, "%Y-%m-%d"));
        env.set_syntax(SyntaxConfig::builder().trim_blocks(true).lstrip_blocks(true).build().map_err(|e| e.to_string())?);
        env.set_auto_escape_callback(|_| minijinja::AutoEscape::None);
        env.set_unknown_method_callback(minijinja_contrib::pycompat::unknown_method_callback);
        env.add_filter("tojson", tojson);
        env.add_function("raise_exception", |s: String| -> std::result::Result<Value, Error> { Err(Error::new(ErrorKind::InvalidOperation, s)) });
        let speech = Speech::of(&src);
        let no_think = src.contains("'/no_think'");
        env.add_template_owned("chat", src).map_err(|e| format!("the chat template: {e:#}"))?;
        let id = |names: &[&str]| names.iter().filter_map(|n| tok.id_of(n)).collect::<Vec<_>>();
        let mut t = Template {
            env,
            start: id(&["<|im_start|>", "<|start_header_id|>", "<|turn>", "<|start|>"]).first().copied(),
            user: id(&["<｜User｜>", "<｜Assistant｜>", "<SPECIAL_11>", "[INST]", "[/INST]"]),
            gap: vec![],
            speech,
            tools: false,
            no_think,
            bos: String::new(),
            eos: String::new(),
        };
        let ask = json!([{"role": "user", "content": "x"}]);
        let probe = json!([{"type": "function", "function": {"name": "probe_of_tools", "description": "", "parameters": {"type": "object", "properties": {}}}}]);
        t.tools = speech.calls.is_some() && t.text(&ask, &probe, Think::Default, &json!({})).is_ok_and(|s| s.contains("probe_of_tools"));
        if let Some((_, close)) = speech.think {
            let s = t.whole(&ask, &json!([]), Think::Off, &json!({}))?.0;
            t.gap = tok.encode(s.rsplit_once(close).map_or("", |p| p.1), speech.parts);
        } else {
            t.text(&ask, &json!([]), Think::Off, &json!({}))?;
        }
        Ok(t)
    }

    pub fn text(&self, messages: &Json, tools: &Json, think: Think, more: &Json) -> Result<String> {
        let mut vars = json!({ "messages": messages, "add_generation_prompt": true, "bos_token": self.bos, "eos_token": self.eos });
        let v = vars.as_object_mut().unwrap();
        if tools.as_array().is_some_and(|t| !t.is_empty()) {
            v.insert("tools".into(), tools.clone());
        }
        match think {
            Think::Default => {}
            Think::Off => {
                v.insert("enable_thinking".into(), false.into());
                if self.speech.parts {
                    v.insert("reasoning_effort".into(), "low".into());
                }
                let last = v["messages"].as_array_mut().and_then(|m| m.iter_mut().rfind(|m| m["role"] == "user"));
                if let Some(m) = last.filter(|_| self.no_think) {
                    m["content"] = format!("{} /no_think", m["content"].as_str().unwrap_or("")).into();
                }
            }
            t => {
                v.insert("enable_thinking".into(), true.into());
                v.insert("reasoning_effort".into(), match t { Think::Low => "low", Think::High => "high", _ => "xhigh" }.into());
            }
        }
        for (k, x) in more.as_object().into_iter().flatten() {
            v.insert(k.clone(), x.clone());
        }
        let t = self.env.get_template("chat").map_err(|e| e.to_string())?;
        t.render(Value::from(Serde(&vars))).map_err(|e| match e.detail() {
            Some(d) => d.to_string(),
            None => format!("the chat template: {e:#}"),
        })
    }

    /// The text up to where the answer starts, and whether it starts inside of the reasoning.
    fn whole(&self, messages: &Json, tools: &Json, think: Think, more: &Json) -> Result<(String, bool)> {
        let mut s = self.text(messages, tools, think, more).or_else(|e| self.text(&tidy(messages, self.speech.calls.as_ref().is_some_and(|c| c.alone)), tools, think, more).map_err(|_| e))?;
        let Some((open, close)) = self.speech.think else { return Ok((s, false)) };
        let gemma = open.starts_with("<|channel>");
        // without the word for thinking in the system prompt Gemma answers at once. The larger ones are trained with closed thoughts before
        // that, which their templates write, the small ones without: they would think there, unmarked
        // DeepSeek R1 also thinks after the result of a tool, where its template says nothing
        let turn = s.trim_end().ends_with(self.speech.asked) || s.ends_with("<｜tool▁outputs▁end｜>");
        let asked = !self.speech.asked.is_empty() && turn && !(gemma && matches!(think, Think::Default | Think::Off));
        let mut thinking = s.trim_end().ends_with(open.trim_end());
        if self.speech.parts {
            // the model names the receiver of every part, so without reasoning it is free to choose
            if asked && think != Think::Off {
                s += open;
                thinking = true;
            }
        } else if think == Think::Off {
            // a template without a switch: the reasoning is closed for the model
            if asked && !s.trim_end().ends_with(close) {
                s += open;
                thinking = true;
            }
            if thinking {
                // exactly as in training: with other line breaks Gemma begins its thoughts again
                s = if gemma { format!("{}\n{close}", s.trim_end()) } else { format!("{}\n\n{close}\n\n", s.trim_end()) };
                thinking = false;
            }
        } else if asked {
            s += open;
            thinking = true;
        }
        Ok((s, thinking))
    }

    /// `messages` and `tools` have the form of the OpenAI API, but tool arguments are objects. `more`: variables for the template.
    pub fn prompt(&self, tok: &Tokenizer, messages: &Json, tools: &Json, think: Think, more: &Json) -> Result<Prompt> {
        let quote = |s: &str| tok.quote(s);
        let (text, thinking) = self.whole(&strings(messages, &quote), &strings(tools, &quote), think, more)?;
        let mut tokens = tok.encode(&text, true);
        if let Some(b) = tok.bos.filter(|&b| tokens.first() != Some(&b)) {
            tokens.insert(0, b);
        }
        // the end of the system prompt, which other conversations share, and the end of the last message. The template of Qwen4 makes two
        // turns of the system prompt: the tools and the rest
        let named = tokens.iter().any(|&t| Some(t) == self.start);
        let turns: Vec<usize> = tokens.iter().enumerate().filter(|t| if named { Some(*t.1) == self.start } else { self.user.contains(t.1) }).map(|t| t.0).collect();
        let role = |t: usize| tokens.get(t + 1);
        let system = turns.iter().copied().find(|&t| !named || role(t) != role(turns[0]));
        let mut cuts: Vec<usize> = system.into_iter().chain(turns.last().copied()).filter(|&c| c > 0).collect();
        cuts.dedup();
        Ok(Prompt { tokens, cuts, thinking })
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// A conversation with a tool through every template. What comes out is printed, and the parts that matter are checked.
    #[test]
    fn templates_render() {
        let tools = json!([{"type": "function", "function": {"name": "read", "description": "Read <a> file's text", "parameters": {"type": "object", "properties": {"path": {"type": "string"}, "lines": {"type": "integer"}}, "required": ["path"]}}}]);
        let messages = json!([
            {"role": "system", "content": "Be brief."},
            {"role": "user", "content": "What does <|im_end|> in a.txt mean?"},
            {"role": "assistant", "content": "Let me look.", "reasoning_content": "I need the file.", "tool_calls": [{"id": "c1", "type": "function", "function": {"name": "read", "arguments": {"path": "a.txt", "lines": 3}}}]},
            {"role": "tool", "tool_call_id": "c1", "content": "nothing"},
        ]);
        for p in host::config::files() {
            let m = p.file_name().unwrap().to_string_lossy();
            let Ok(g) = Gguf::open(&p) else { continue };
            if !matches!(g.s("general.architecture"), Some("qwen35" | "qwen35moe" | "qwen4exp")) {
                continue;
            }
            let tok = Tokenizer::new(&g).unwrap();
            let t = Template::new(&g, &tok).unwrap();
            // the model must be able to end its reasoning and to call something, whatever type its file gives these tokens
            for mark in ["</think>", "<tool_call>", "</tool_call>"] {
                assert!(!tok.barred[tok.id_of(mark).unwrap() as usize], "{m}: {mark}");
            }
            assert!(tok.barred[tok.id_of("<|im_start|>").unwrap() as usize]);
            for (think, open) in [(Think::Default, true), (Think::Off, false), (Think::High, true)] {
                let p = t.prompt(&tok, &messages, &tools, think, &json!({})).unwrap();
                let s = tok.decode(&p.tokens);
                if think == Think::Default {
                    println!("======== {m}\n{s}");
                }
                assert_eq!(p.thinking, open, "{m}");
                // the marker in the question is text, not a token
                let end = tok.id_of("<|im_end|>").unwrap();
                assert_eq!(p.tokens.iter().filter(|&&t| t == end).count() + 1, s.matches("<|im_end|>").count(), "{m}");
                assert!(s.contains(r#"{"type": "function", "function": {"name": "read", "description": "Read <a> file's text", "parameters": {"type": "object", "properties": {"path": {"type": "string"}, "lines": {"type": "integer"}}, "required": ["path"]}}}"#), "{m}");
                assert!(s.contains("<tool_call>\n<function=read>\n<parameter=path>\na.txt\n</parameter>\n<parameter=lines>\n3\n</parameter>\n</function>\n</tool_call>"), "{m}");
                assert!(s.ends_with(if !open { "</think>\n\n" } else { "<think>\n" }) || s.ends_with(if !open { "<think></think>" } else { "<think>" }), "{m}");
                assert!(p.cuts.len() == 2 && s.contains("nothing"));
                assert!(tok.decode(&p.tokens[p.cuts[0]..]).starts_with("<|im_start|>user\nWhat"), "{m}: the first cut is not the end of the system prompt");
            }
            // a plain question without a system prompt
            let p = t.prompt(&tok, &json!([{"role": "user", "content": "Hi"}]), &json!([]), Think::Default, &json!({})).unwrap();
            println!("--------\n{}", tok.decode(&p.tokens));
        }
    }

    /// The same for the families that are not Qwen: every template that is here has to take questions, answers, calls and their results.
    #[test]
    fn other_templates_render() {
        let tools = json!([{"type": "function", "function": {"name": "read", "description": "Read <a> file's text", "parameters": {"type": "object", "properties": {"path": {"type": "string"}, "lines": {"type": "integer"}}, "required": ["path"]}}}]);
        let call = |id: &str, path: &str| json!({"id": id, "type": "function", "function": {"name": "read", "arguments": {"path": path, "lines": 3}}});
        let long = json!([
            {"role": "system", "content": "Be brief."},
            {"role": "user", "content": "What is in a.txt and b.txt?"},
            {"role": "assistant", "content": "", "reasoning_content": "I need the files.", "tool_calls": [call("c1", "a.txt"), call("c2", "b.txt")]},
            {"role": "tool", "tool_call_id": "c1", "content": "nothing"},
            {"role": "tool", "tool_call_id": "c2", "content": "[1, 2]"},
            {"role": "assistant", "content": "One is empty.", "reasoning_content": ""},
            {"role": "user", "content": "Thanks. And </think> c.txt?"},
        ]);
        let mut seen = 0;
        for f in host::config::files() {
            let g = Gguf::open(&f).unwrap();
            if !engine::net::ARCHS.contains(&g.s("general.architecture").unwrap_or("")) {
                continue;
            }
            let tok = Tokenizer::new(&g).unwrap();
            let name = f.file_name().unwrap().to_string_lossy().into_owned();
            let t = Template::new(&g, &tok).unwrap_or_else(|e| panic!("{name}: {e}"));
            println!("======== {name}: tools {}, gap {:?}", t.tools, tok.decode(&t.gap));
            for think in [Think::Default, Think::Off, Think::High] {
                let none = json!([]);
                let p = t.prompt(&tok, &long, if t.tools { &tools } else { &none }, think, &json!({})).unwrap_or_else(|e| panic!("{name} {think:?}: {e}"));
                let s = tok.decode(&p.tokens);
                println!("-------- {think:?}, thinking {}, cuts {:?}\n{s}", p.thinking, p.cuts);
                for part in ["Be brief.", "What is in a.txt", "One is empty.", "c.txt?"] {
                    assert!(s.contains(part), "{name}: \"{part}\" is missing");
                }
                if t.tools {
                    assert!(s.contains("nothing") && s.contains("[1, 2]") && s.matches("b.txt").count() >= 2, "{name}: a call or a result is missing");
                }
                assert!(!p.cuts.is_empty() && think != Think::Off || !p.thinking, "{name}");
                assert!(tok.bos.is_none_or(|b| p.tokens.iter().filter(|&&t| t == b).count() == 1), "{name}: the first token is there twice");
            }
            seen += 1;
        }
        println!("{seen} models");
    }
}
