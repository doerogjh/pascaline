//! The OpenAI and the Anthropic form of a request and of its answer.
use crate::chat::Think;
use crate::grammar::{self, Grammar, Tool};
use crate::output::{Output, Part};
use crate::pick::{Picker, Rules, Sampling};
use crate::worker::{Event, Job, Model, Reason, Usage};
use serde_json::{Value as Json, json};
use std::sync::Arc;
use std::sync::atomic::AtomicBool;
use std::sync::mpsc::Sender;

/// An error the client caused, in words for the person who uses it.
pub type Result<T> = std::result::Result<T, String>;

#[derive(Clone, Copy, PartialEq, Debug)]
pub enum Style {
    OpenAi,
    Anthropic,
}

/// What a request asks for, whatever API it came from.
pub struct Ask {
    pub messages: Json,
    pub tools_json: Json,
    pub tools: Vec<Tool>,
    pub think: Think,
    /// Variables for the chat template.
    pub more: Json,
    pub sampling: Sampling,
    pub answer: Option<Grammar>,
    pub must_call: bool,
    pub one_call: bool,
    pub no_call: bool,
    pub budget: Option<usize>,
    pub most: Option<usize>,
    pub stops: Vec<String>,
    pub stream: bool,
    pub usage: bool,
    /// Things the engine does not do as asked, for the log.
    pub notes: Vec<String>,
}

const IMAGES: &str = "images are not supported yet, this server reads only text";

/// The text of a message, which is a string or a list of parts.
fn plain(c: Option<&Json>) -> Result<String> {
    match c {
        None | Some(Json::Null) => Ok(String::new()),
        Some(Json::String(s)) => Ok(s.clone()),
        Some(Json::Array(a)) => {
            let mut out = String::new();
            for p in a {
                match p.get("type").and_then(|t| t.as_str()) {
                    Some("text" | "input_text" | "output_text") | None => out += p.get("text").and_then(|t| t.as_str()).or(p.as_str()).ok_or("a text part without text")?,
                    Some("refusal") => out += p.get("refusal").and_then(|t| t.as_str()).unwrap_or(""),
                    Some("image" | "image_url" | "input_image") => return Err(IMAGES.into()),
                    // only a pointer to a tool that the client has loaded meanwhile
                    Some("tool_reference") => out += &format!("[tool {}]", p.get("tool_name").and_then(|n| n.as_str()).unwrap_or("")),
                    Some(t) => return Err(format!("content of type \"{t}\" is not supported, this server reads only text")),
                }
            }
            Ok(out)
        }
        Some(_) => Err("\"content\" must be a string or a list of parts".into()),
    }
}

fn number(b: &Json, k: &str) -> Result<Option<f64>> {
    match b.get(k) {
        None | Some(Json::Null) => Ok(None),
        Some(v) => v.as_f64().map(Some).ok_or(format!("\"{k}\" must be a number")),
    }
}

fn count(b: &Json, k: &str) -> Result<Option<usize>> {
    match b.get(k) {
        None | Some(Json::Null) => Ok(None),
        Some(v) => v.as_i64().map(|v| if v < 0 { None } else { Some(v as usize) }).ok_or(format!("\"{k}\" must be a whole number")),
    }
}

fn sampling(b: &Json, mut s: Sampling) -> Result<Sampling> {
    let f = |k: &str, to: &mut f32, lo: f64, hi: f64| -> Result<()> {
        if let Some(v) = number(b, k)? {
            if !(lo..=hi).contains(&v) {
                return Err(format!("\"{k}\" must be between {lo} and {hi}"));
            }
            *to = v as f32;
        }
        Ok(())
    };
    f("temperature", &mut s.temperature, 0.0, 5.0)?;
    f("top_p", &mut s.top_p, 0.0, 1.0)?;
    f("min_p", &mut s.min_p, 0.0, 1.0)?;
    f("presence_penalty", &mut s.presence, -2.0, 2.0)?;
    f("frequency_penalty", &mut s.frequency, -2.0, 2.0)?;
    f("repetition_penalty", &mut s.repeat, 0.1, 10.0)?;
    if let Some(k) = count(b, "top_k")? {
        s.top_k = k;
    }
    s.seed = b.get("seed").and_then(|v| v.as_i64()).map(|v| v as u64);
    Ok(s)
}

/// `none`, `low` and so on, as both APIs name them.
fn effort(s: &str) -> Result<Think> {
    Ok(match s {
        "none" | "off" | "minimal" => Think::Off,
        "low" => Think::Low,
        "medium" | "high" => Think::High,
        "xhigh" | "max" => Think::Max,
        _ => return Err(format!("unknown reasoning effort \"{s}\"")),
    })
}

fn tool(name: Option<&Json>, schema: Option<&Json>) -> Result<Tool> {
    let name = name.and_then(|n| n.as_str()).filter(|n| !n.is_empty()).ok_or("a tool without a name")?;
    if name.contains(['<', '>', '\n']) {
        return Err(format!("the tool name {name:?} has characters that cannot be used"));
    }
    Ok(Tool { name: name.into(), schema: schema.cloned().unwrap_or(json!({})) })
}

impl Ask {
    fn new(m: &Model, b: &Json) -> Result<Ask> {
        Ok(Ask {
            messages: json!([]),
            tools_json: json!([]),
            tools: vec![],
            think: Think::Default,
            more: json!({}),
            sampling: sampling(b, m.sampling)?,
            answer: None,
            must_call: false,
            one_call: false,
            no_call: false,
            budget: None,
            most: None,
            stops: vec![],
            stream: b.get("stream").and_then(|s| s.as_bool()).unwrap_or(false),
            usage: true,
            notes: vec![],
        })
    }

    /// `tool_choice`: only this function may be called.
    fn only(&mut self, name: &str) -> Result<()> {
        self.must_call = true;
        self.tools.retain(|t| t.name == name);
        if self.tools.is_empty() { Err(format!("tool_choice names \"{name}\", which is not in \"tools\"")) } else { Ok(()) }
    }

    pub fn openai(m: &Model, b: &Json) -> Result<Ask> {
        let mut a = Ask::new(m, b)?;
        if b.get("n").and_then(|n| n.as_u64()).unwrap_or(1) != 1 {
            return Err("\"n\" must be 1: this server gives one answer".into());
        }
        if b.get("logprobs").and_then(|l| l.as_bool()).unwrap_or(false) {
            return Err("\"logprobs\" are not supported".into());
        }
        let mut out = vec![];
        for x in b.get("messages").and_then(|m| m.as_array()).ok_or("\"messages\" is missing")? {
            let role = x.get("role").and_then(|r| r.as_str()).ok_or("a message without a role")?;
            let text = plain(x.get("content"))?;
            out.push(match role {
                "system" | "developer" => json!({"role": "system", "content": text}),
                "user" => json!({"role": "user", "content": text}),
                "tool" => json!({"role": "tool", "content": text, "tool_call_id": x.get("tool_call_id")}),
                "assistant" => {
                    let think = x.get("reasoning_content").or(x.get("reasoning")).and_then(|r| r.as_str()).unwrap_or("");
                    let mut o = json!({"role": "assistant", "content": text, "reasoning_content": think});
                    let mut calls = vec![];
                    for c in x.get("tool_calls").and_then(|c| c.as_array()).into_iter().flatten() {
                        let f = c.get("function").ok_or("a tool call without a function")?;
                        let args = match f.get("arguments") {
                            Some(Json::String(s)) if s.trim().is_empty() => json!({}),
                            Some(Json::String(s)) => serde_json::from_str::<Json>(s).map_err(|e| format!("the arguments of a tool call are not JSON: {e}"))?,
                            Some(v) => v.clone(),
                            None => json!({}),
                        };
                        if !args.is_object() {
                            return Err("the arguments of a tool call must be an object".into());
                        }
                        calls.push(json!({"id": c.get("id"), "type": "function", "function": {"name": f.get("name"), "arguments": args}}));
                    }
                    if !calls.is_empty() {
                        o["tool_calls"] = calls.into();
                    }
                    o
                }
                r => return Err(format!("unknown role \"{r}\"")),
            });
        }
        a.messages = out.into();
        let mut list = vec![];
        for t in b.get("tools").and_then(|t| t.as_array()).into_iter().flatten() {
            let f = t.get("function").ok_or("only tools of type \"function\" are supported")?;
            a.tools.push(tool(f.get("name"), f.get("parameters"))?);
            list.push(t.clone());
        }
        a.tools_json = list.into();
        match b.get("tool_choice") {
            Some(Json::String(s)) => match s.as_str() {
                "none" => a.no_call = true,
                "required" => a.must_call = true,
                "auto" => {}
                s => return Err(format!("unknown tool_choice \"{s}\"")),
            },
            Some(Json::Object(o)) => a.only(o.get("function").and_then(|f| f.get("name")).and_then(|n| n.as_str()).ok_or("tool_choice without a function name")?)?,
            _ => {}
        }
        a.one_call = b.get("parallel_tool_calls").and_then(|p| p.as_bool()) == Some(false);
        if let Some(e) = b.get("reasoning_effort").and_then(|e| e.as_str()) {
            a.think = effort(e)?;
        }
        if let Some(k) = b.get("chat_template_kwargs").filter(|k| k.is_object()) {
            a.more = k.clone();
        }
        // the switch of Qwen's own servers, inside of the template's variables or next to them
        for from in [Some(b), b.get("chat_template_kwargs")].into_iter().flatten() {
            match from.get("enable_thinking").and_then(|e| e.as_bool()) {
                Some(false) => a.think = Think::Off,
                Some(true) if a.think == Think::Off => a.think = Think::High,
                _ => {}
            }
            // as Qwen, llama.cpp, other local servers and Anthropic call it
            for k in ["thinking_budget", "reasoning_budget", "reasoning_budget_tokens", "thinking_budget_tokens"] {
                a.budget = count(from, k)?.or(a.budget);
            }
            a.budget = from.pointer("/thinking/budget_tokens").and_then(|t| t.as_u64()).map(|t| t as usize).or(a.budget);
        }
        if a.budget == Some(0) {
            a.think = Think::Off;
        }
        if let Some(f) = b.get("response_format") {
            let schema = match f.get("type").and_then(|t| t.as_str()) {
                Some("text") | None => None,
                Some("json_object") => Some(f.get("schema").cloned().unwrap_or(json!({"type": "object"}))),
                Some("json_schema") => Some(f.pointer("/json_schema/schema").cloned().ok_or("response_format without json_schema.schema")?),
                Some(t) => return Err(format!("unknown response_format \"{t}\"")),
            };
            a.follow(schema)?;
        }
        if let Some(g) = b.get("grammar").and_then(|g| g.as_str()).filter(|g| !g.is_empty()) {
            a.answer = Some(Grammar::new(&grammar::gbnf(g)?)?);
        }
        a.most = count(b, "max_completion_tokens")?.or(count(b, "max_tokens")?);
        a.stops = match b.get("stop") {
            Some(Json::String(s)) => vec![s.clone()],
            Some(Json::Array(v)) => v.iter().filter_map(|s| s.as_str()).map(String::from).collect(),
            _ => vec![],
        };
        a.usage = !a.stream || b.pointer("/stream_options/include_usage").and_then(|u| u.as_bool()).unwrap_or(false);
        Ok(a)
    }

    fn follow(&mut self, schema: Option<Json>) -> Result<()> {
        if let Some(s) = schema {
            let (g, ignored) = grammar::json(&s)?;
            if !ignored.is_empty() {
                self.notes.push(format!("not enforced from the JSON schema: {}", ignored.join(", ")));
            }
            self.answer = Some(g);
        }
        Ok(())
    }

    pub fn anthropic(m: &Model, b: &Json) -> Result<Ask> {
        let mut a = Ask::new(m, b)?;
        let mut out = vec![];
        // Claude Code puts a line with a changing number first; it would hide that the rest was read before
        let billing = |s: &str| s.starts_with("x-anthropic-billing-header:");
        let system = match b.get("system") {
            Some(Json::Array(v)) => v.iter().map(|p| plain(Some(&json!([p])))).collect::<Result<Vec<_>>>()?.into_iter().filter(|s| !billing(s)).collect::<Vec<_>>().join("\n\n"),
            s => plain(s)?,
        };
        if !system.is_empty() {
            out.push(json!({"role": "system", "content": system}));
        }
        for x in b.get("messages").and_then(|m| m.as_array()).ok_or("messages: field required")? {
            let role = x.get("role").and_then(|r| r.as_str()).ok_or("messages: a message without a role")?;
            let one;
            let blocks = match x.get("content") {
                Some(Json::Array(v)) => v,
                c => {
                    one = vec![json!({"type": "text", "text": plain(c)?})];
                    &one
                }
            };
            let (mut text, mut think, mut calls) = (vec![], vec![], vec![]);
            for p in blocks {
                match p.get("type").and_then(|t| t.as_str()).unwrap_or("text") {
                    "thinking" => think.push(p.get("thinking").and_then(|t| t.as_str()).unwrap_or("").to_string()),
                    "redacted_thinking" => {}
                    "tool_use" => calls.push(json!({"id": p.get("id"), "type": "function", "function": {"name": p.get("name"), "arguments": p.get("input").filter(|i| i.is_object()).cloned().unwrap_or(json!({}))}})),
                    // the results come before what the user says about them
                    "tool_result" => {
                        let t = plain(p.get("content"))?;
                        let failed = p.get("is_error").and_then(|e| e.as_bool()).unwrap_or(false) && !t.to_lowercase().contains("error");
                        out.push(json!({"role": "tool", "content": if failed { format!("Error: {t}") } else { t }, "tool_call_id": p.get("tool_use_id")}));
                    }
                    _ => text.push(plain(Some(&json!([p])))?),
                }
            }
            match role {
                "assistant" => {
                    let mut o = json!({"role": "assistant", "content": text.concat(), "reasoning_content": think.join("\n")});
                    if !calls.is_empty() {
                        o["tool_calls"] = calls.into();
                    }
                    out.push(o);
                }
                "user" | "system" if text.iter().all(|t| t.is_empty()) => {}
                "user" => out.push(json!({"role": "user", "content": text.join("\n")})),
                // instructions in the middle of a conversation: the templates have no place for them. They go in front of what
                // the user just said, because a model answers what comes last; Claude Code sends 14 KB of them after the question
                "system" => {
                    let s = format!("<system-reminder>\n{}\n</system-reminder>", text.join("\n"));
                    match out.last_mut().filter(|m| m["role"] == "user") {
                        Some(m) => m["content"] = format!("{s}\n{}", m["content"].as_str().unwrap_or("")).into(),
                        None => out.push(json!({"role": "user", "content": s})),
                    }
                }
                r => return Err(format!("messages: unknown role \"{r}\"")),
            }
        }
        a.messages = out.into();
        let mut list = vec![];
        for t in b.get("tools").and_then(|t| t.as_array()).into_iter().flatten() {
            let Some(schema) = t.get("input_schema") else {
                a.notes.push(format!("the tool {} runs only on Anthropic's servers and was left out", t.get("name").and_then(|n| n.as_str()).unwrap_or("?")));
                continue;
            };
            a.tools.push(tool(t.get("name"), Some(schema))?);
            list.push(json!({"type": "function", "function": {"name": t.get("name"), "description": t.get("description"), "parameters": schema}}));
        }
        a.tools_json = list.into();
        if let Some(c) = b.get("tool_choice") {
            match c.get("type").and_then(|t| t.as_str()) {
                Some("any") => a.must_call = true,
                Some("none") => a.no_call = true,
                Some("tool") => a.only(c.get("name").and_then(|n| n.as_str()).ok_or("tool_choice: name is missing")?)?,
                _ => {}
            }
            a.one_call = c.get("disable_parallel_tool_use").and_then(|d| d.as_bool()).unwrap_or(false);
        }
        a.think = match b.pointer("/thinking/type").and_then(|t| t.as_str()) {
            Some("enabled" | "adaptive") => match b.pointer("/output_config/effort").and_then(|e| e.as_str()) {
                Some(e) => effort(e)?,
                None => Think::High,
            },
            _ => Think::Off,
        };
        a.budget = b.pointer("/thinking/budget_tokens").and_then(|t| t.as_u64()).map(|t| t as usize);
        a.follow(b.pointer("/output_config/format/schema").or(b.pointer("/output_format/schema")).cloned())?;
        a.most = count(b, "max_tokens")?;
        a.stops = b.get("stop_sequences").and_then(|s| s.as_array()).into_iter().flatten().filter_map(|s| s.as_str()).map(String::from).collect();
        Ok(a)
    }

    /// The request for the engine, and what takes its answer apart.
    /// `thoughts`: tokens of reasoning unless the request sets a budget. Without it the model decides.
    pub fn job(self, m: &Arc<Model>, thoughts: Option<usize>, events: Sender<Event>, cancel: Arc<AtomicBool>) -> Result<(Job, Output)> {
        let p = m.template.prompt(&m.tok, &self.messages, &self.tools_json, self.think, &self.more)?;
        // one token to answer with, and one for a guess
        let room = m.ctx.saturating_sub(p.tokens.len() + 2);
        if room == 0 {
            return Err(format!("prompt is too long: {} tokens > {} maximum", p.tokens.len(), m.ctx - 3));
        }
        let speech = m.template.speech;
        let closed = if m.unstick && !self.must_call { stuck(&self.messages) } else { None };
        // the prompt stays as it is, else all of it would be read again
        let open: Vec<Tool> = self.tools.iter().filter(|t| Some(t.name.as_str()) != closed).cloned().collect();
        let call = match &speech.calls {
            Some(c) if !open.is_empty() && !self.no_call && m.template.tools => Some(Arc::new(grammar::call(&open, &c.form, self.one_call)?)),
            _ => None,
        };
        if self.must_call && call.is_none() {
            return Err(if self.tools.is_empty() { "tool_choice asks for a call, but there are no tools" } else { "tool_choice asks for a call, but this model does not know tools" }.into());
        }
        let most = self.most.unwrap_or(room).clamp(1, room);
        let rules = Rules {
            answer: self.answer.map(Arc::new),
            call,
            must_call: self.must_call,
            one_call: self.one_call,
            // a quarter of the tokens is always left for the answer: reasoning alone helps nobody
            budget: self.budget.unwrap_or(match self.think {
                Think::Low => thoughts.unwrap_or(m.thoughts.0) / 4,
                Think::Max => usize::MAX,
                Think::High => thoughts.unwrap_or(m.thoughts.1),
                _ => thoughts.unwrap_or(m.thoughts.0),
            }).min(most * 3 / 4),
        };
        let tools = if rules.call.is_some() { self.tools } else { vec![] };
        let picker = Picker::new(speech, m.tok.clone(), self.sampling, rules, p.thinking, m.template.gap.clone());
        let out = Output::new(speech, Arc::new(tools), self.stops, p.thinking);
        Ok((Job { model: m.clone(), prompt: p.tokens, cuts: p.cuts, picker, most, events, cancel }, out))
    }
}

/// Equal calls with equal results in a row after which the model gets nowhere by itself.
const AGAIN: usize = 4;

/// The tool of the last calls, if they and their results were all the same. A weak model copies its own last step: one wrote in its
/// thoughts that it has to call `shell`, and called `execute` with a greeting 274 times.
fn stuck(messages: &Json) -> Option<&str> {
    let m = messages.as_array()?;
    let one = |p: &'_ [Json]| -> Option<(String, String, String)> {
        let [a, r] = p else { return None };
        let c = a.get("tool_calls")?.as_array().filter(|c| c.len() == 1)?[0].get("function")?;
        let text = |v: Option<&Json>| v.map_or(String::new(), |v| v.as_str().map_or_else(|| v.to_string(), String::from));
        (r["role"] == "tool").then(|| (text(c.get("name")), text(c.get("arguments")), text(r.get("content"))))
    };
    let mut last = m.rchunks_exact(2).take(AGAIN).map(one);
    let first = last.next()??;
    let mut n = 1;
    for x in last {
        if x.as_ref() != Some(&first) {
            return None;
        }
        n += 1;
    }
    if n < AGAIN {
        return None;
    }
    m[m.len() - 2].pointer("/tool_calls/0/function/name")?.as_str()
}

/// The answer in the form of one API, as events or as a whole.
pub struct Reply {
    style: Style,
    id: String,
    model: String,
    made: u64,
    stream: bool,
    /// Prompt tokens, for the first Anthropic event.
    prompt: usize,
    started: bool,
    /// What was said so far: reasoning, text, calls as (id, name, arguments).
    reason: String,
    text: String,
    calls: Vec<(String, String, String)>,
    /// Anthropic: the open block and its number.
    block: Option<&'static str>,
    blocks: usize,
    usage: bool,
}

fn random_id() -> String {
    use std::hash::{BuildHasher, Hasher};
    let r = || std::collections::hash_map::RandomState::new().build_hasher().finish();
    format!("{:016x}{:08x}", r(), r() as u32)
}

impl Reply {
    pub fn new(style: Style, m: &Model, stream: bool, usage: bool, prompt: usize) -> Reply {
        let made = std::time::SystemTime::now().duration_since(std::time::UNIX_EPOCH).map_or(0, |d| d.as_secs());
        let id = format!("{}{}", if style == Style::OpenAi { "chatcmpl-" } else { "msg_" }, random_id());
        Reply { style, id, model: m.name.clone(), made, stream, prompt, started: false, reason: String::new(), text: String::new(), calls: vec![], block: None, blocks: 0, usage }
    }

    fn chunk(&self, delta: Json, finish: Option<&str>) -> String {
        let mut c = json!({"id": self.id, "object": "chat.completion.chunk", "created": self.made, "model": self.model, "choices": [{"index": 0, "delta": delta, "finish_reason": finish}]});
        if self.usage {
            c["usage"] = Json::Null;
        }
        format!("data: {c}\n\n")
    }

    fn event(name: &str, mut data: Json) -> String {
        data["type"] = name.into();
        format!("event: {name}\ndata: {data}\n\n")
    }

    /// The events before the first token.
    pub fn start(&mut self) -> String {
        if std::mem::replace(&mut self.started, true) || !self.stream {
            return String::new();
        }
        match self.style {
            Style::OpenAi => self.chunk(json!({"role": "assistant", "content": ""}), None),
            Style::Anthropic => {
                let usage = json!({"input_tokens": self.prompt, "cache_creation_input_tokens": 0, "cache_read_input_tokens": 0, "output_tokens": 0});
                Reply::event("message_start", json!({"message": {"id": self.id, "type": "message", "role": "assistant", "model": self.model, "content": [], "stop_reason": null, "stop_sequence": null, "usage": usage}}))
            }
        }
    }

    pub fn style(&self) -> Style {
        self.style
    }

    /// Keeps the connection alive while the prompt is read.
    pub fn ping(style: Style) -> &'static str {
        if style == Style::OpenAi { ": reading\n\n" } else { "event: ping\ndata: {\"type\": \"ping\"}\n\n" }
    }

    /// An error after the stream has begun.
    pub fn failure(style: Style, e: &Json) -> String {
        if style == Style::OpenAi { format!("data: {e}\n\n") } else { format!("event: error\ndata: {e}\n\n") }
    }

    fn close(&mut self) -> String {
        let Some(b) = self.block.take() else { return String::new() };
        let i = self.blocks;
        self.blocks += 1;
        let sign = if b == "thinking" { Reply::event("content_block_delta", json!({"index": i, "delta": {"type": "signature_delta", "signature": "bG9jYWw="}})) } else { String::new() };
        sign + &Reply::event("content_block_stop", json!({"index": i}))
    }

    fn open(&mut self, kind: &'static str, start: Json) -> String {
        if self.block == Some(kind) && kind != "tool_use" {
            return String::new();
        }
        let s = self.close();
        self.block = Some(kind);
        s + &Reply::event("content_block_start", json!({"index": self.blocks, "content_block": start}))
    }

    pub fn part(&mut self, p: Part) -> String {
        let (anthropic, stream) = (self.style == Style::Anthropic, self.stream);
        let i = |r: &Reply| r.calls.len() - 1;
        match p {
            Part::Reason(s) => {
                self.reason += &s;
                match (stream, anthropic) {
                    (false, _) => String::new(),
                    (_, false) => self.chunk(json!({"reasoning_content": s}), None),
                    _ => self.open("thinking", json!({"type": "thinking", "thinking": "", "signature": ""})) + &Reply::event("content_block_delta", json!({"index": self.blocks, "delta": {"type": "thinking_delta", "thinking": s}})),
                }
            }
            Part::Text(s) => {
                self.text += &s;
                match (stream, anthropic) {
                    (false, _) => String::new(),
                    (_, false) => self.chunk(json!({"content": s}), None),
                    _ => self.open("text", json!({"type": "text", "text": ""})) + &Reply::event("content_block_delta", json!({"index": self.blocks, "delta": {"type": "text_delta", "text": s}})),
                }
            }
            Part::Call(name) => {
                let id = format!("{}{}", if anthropic { "toolu_" } else { "call_" }, random_id());
                self.calls.push((id.clone(), name.clone(), String::new()));
                match (stream, anthropic) {
                    (false, _) => String::new(),
                    (_, false) => self.chunk(json!({"tool_calls": [{"index": i(self), "id": id, "type": "function", "function": {"name": name, "arguments": ""}}]}), None),
                    _ => self.open("tool_use", json!({"type": "tool_use", "id": id, "name": name, "input": {}})),
                }
            }
            Part::Args(s) => {
                self.calls.last_mut().expect("arguments come after a name").2 += &s;
                match (stream, anthropic) {
                    (false, _) => String::new(),
                    (_, false) => self.chunk(json!({"tool_calls": [{"index": i(self), "function": {"arguments": s}}]}), None),
                    _ => Reply::event("content_block_delta", json!({"index": self.blocks, "delta": {"type": "input_json_delta", "partial_json": s}})),
                }
            }
            Part::CallEnd => if stream && anthropic { self.close() } else { String::new() },
        }
    }

    /// The last events, or the whole answer.
    pub fn end(&mut self, why: Reason, stopped: Option<&str>, u: Usage) -> String {
        let length = why == Reason::Length && stopped.is_none();
        if self.style == Style::OpenAi {
            let finish = if length { "length" } else if self.calls.is_empty() { "stop" } else { "tool_calls" };
            let usage = json!({"prompt_tokens": u.prompt, "completion_tokens": u.made, "total_tokens": u.prompt + u.made, "prompt_tokens_details": {"cached_tokens": u.cached}});
            let timings = json!({"prompt_n": u.prompt - u.cached, "prompt_ms": u.read_ms, "prompt_per_second": u.read_speed(), "predicted_n": u.made, "predicted_ms": u.make_ms, "predicted_per_second": u.make_speed()});
            if self.stream {
                let mut s = self.chunk(json!({}), Some(finish));
                if self.usage {
                    s += &format!("data: {}\n\n", json!({"id": self.id, "object": "chat.completion.chunk", "created": self.made, "model": self.model, "choices": [], "usage": usage, "timings": timings}));
                }
                return s + "data: [DONE]\n\n";
            }
            let mut m = json!({"role": "assistant", "content": if self.text.is_empty() && !self.calls.is_empty() { Json::Null } else { self.text.clone().into() }});
            if !self.reason.is_empty() {
                m["reasoning_content"] = self.reason.clone().into();
            }
            if !self.calls.is_empty() {
                m["tool_calls"] = self.calls.iter().map(|c| json!({"id": c.0, "type": "function", "function": {"name": c.1, "arguments": c.2}})).collect();
            }
            return json!({"id": self.id, "object": "chat.completion", "created": self.made, "model": self.model, "choices": [{"index": 0, "message": m, "finish_reason": finish}], "usage": usage, "timings": timings}).to_string();
        }
        let reason = if stopped.is_some() { "stop_sequence" } else if length { "max_tokens" } else if self.calls.is_empty() { "end_turn" } else { "tool_use" };
        let usage = json!({"input_tokens": u.prompt - u.cached, "cache_creation_input_tokens": 0, "cache_read_input_tokens": u.cached, "output_tokens": u.made});
        if self.stream {
            return self.close() + &Reply::event("message_delta", json!({"delta": {"stop_reason": reason, "stop_sequence": stopped}, "usage": usage})) + &Reply::event("message_stop", json!({}));
        }
        let mut c = vec![];
        if !self.reason.is_empty() {
            c.push(json!({"type": "thinking", "thinking": self.reason, "signature": "bG9jYWw="}));
        }
        if !self.text.is_empty() {
            c.push(json!({"type": "text", "text": self.text}));
        }
        for (id, name, args) in &self.calls {
            c.push(json!({"type": "tool_use", "id": id, "name": name, "input": serde_json::from_str::<Json>(args).unwrap_or(json!({}))}));
        }
        json!({"id": self.id, "type": "message", "role": "assistant", "model": self.model, "content": c, "stop_reason": reason, "stop_sequence": stopped, "usage": usage}).to_string()
    }
}

/// An error in the form of the API.
pub fn error(style: Style, status: u16, what: &str) -> Json {
    let kind = match (status, style) {
        (404, _) => "not_found_error",
        (400..500, _) => "invalid_request_error",
        (503, Style::Anthropic) => "overloaded_error",
        _ => "api_error",
    };
    match style {
        Style::OpenAi => json!({"error": {"message": what, "type": kind, "param": null, "code": if what.starts_with("prompt is too long") { json!("context_length_exceeded") } else { Json::Null }}}),
        Style::Anthropic => json!({"type": "error", "error": {"type": kind, "message": what}}),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn stuck_only_if_nothing_changes() {
        let step = |name: &str, args: &str, result: &str| {
            let c = json!({"id": "x", "type": "function", "function": {"name": name, "arguments": args}});
            [json!({"role": "assistant", "content": "", "tool_calls": [c]}), json!({"role": "tool", "tool_call_id": "x", "content": result})]
        };
        let chat = |s: &[[Json; 2]]| Json::Array([json!({"role": "user", "content": "Go."})].into_iter().chain(s.iter().flatten().cloned()).collect());
        let hello = step("execute", "{\"code\":\"hello\"}", "hello");
        let same = vec![hello.clone(); AGAIN];
        assert_eq!(stuck(&chat(&same)), Some("execute"));
        assert_eq!(stuck(&chat(&same[1..])), None);
        // other arguments, another result, another tool or a word from the user
        for x in [step("execute", "{}", "hello"), step("execute", "{\"code\":\"hello\"}", "done"), step("shell", "{\"code\":\"hello\"}", "hello")] {
            let mut v = same.clone();
            v[AGAIN - 1] = x;
            assert_eq!(stuck(&chat(&v)), None);
        }
        let mut v = chat(&same);
        v.as_array_mut().unwrap().push(json!({"role": "user", "content": "Stop."}));
        assert_eq!(stuck(&v), None);
        assert_eq!(stuck(&json!([])), None);
    }
}
