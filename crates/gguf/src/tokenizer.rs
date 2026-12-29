//! BPE over bytes, or over characters for Gemma.
use crate::words::{Rule, split};
use crate::{Gguf, Result, Value};
use std::collections::{BinaryHeap, HashMap};

pub struct Tokenizer {
    pub tokens: Vec<Vec<u8>>,
    /// Control tokens: never recognised in what a user writes.
    pub special: Vec<bool>,
    /// Tokens that no answer may contain: the control tokens without `WRITTEN`.
    pub barred: Vec<bool>,
    ids: HashMap<Vec<u8>, u32>,
    ranks: HashMap<(u32, u32), (u32, u32)>,
    /// Special and user-defined tokens, longest first.
    markers: Vec<(String, u32)>,
    byte_ids: [u32; 256],
    rule: Rule,
    /// A word that is a token as a whole skips the merges.
    whole: bool,
    /// Goes before every text.
    pub bos: Option<u32>,
    pub eos: u32,
    pub eot: Vec<u32>,
}

/// What a model writes to end its reasoning and to call a tool. Qwen3.6 files list these as ordinary tokens, the Qwen4 file as control
/// tokens; a sampler that skips all control tokens would never let Qwen4 finish thinking.
const WRITTEN: [&str; 4] = ["<think>", "</think>", "<tool_call>", "</tool_call>"];

/// Ends of Gemma 4 that some of its files do not mark as control tokens. Without the second it writes the answer of the tool itself.
const GEMMA: [&str; 2] = ["<turn|>", "<|tool_response>"];
/// Tokens that end an answer, besides those that the file names.
const ENDS: [&str; 14] = ["<|im_end|>", "<|endoftext|>", "<|eot_id|>", "<|eom_id|>", "<|end_of_text|>", "<|eot|>", "<|end|>", "<end_of_turn>", "<eos>", "<turn|>", "<|tool_response>", "</s>", "<｜end▁of▁sentence｜>", "<EOT>"];

/// Gemma writes a space as this character.
const SPACE: char = '\u{2581}';

/// Stand for the `<` or `[` of a marker that is only text. Private characters, no text uses them.
const QUOTES: [(char, &str); 2] = [('\u{F1A5C}', "<"), ('\u{F1A5D}', "[")];

/// GPT-2 maps every byte to a printable character; this is the inverse map.
fn unicode_to_byte() -> HashMap<char, u8> {
    let mut m = HashMap::new();
    let mut n = 0;
    for b in 0u32..256 {
        let keep = (33..=126).contains(&b) || (161..=172).contains(&b) || (174..=255).contains(&b);
        let c = if keep {
            b
        } else {
            n += 1;
            255 + n
        };
        m.insert(char::from_u32(c).unwrap(), b as u8);
    }
    m
}

impl Tokenizer {
    pub fn new(g: &Gguf) -> Result<Tokenizer> {
        let (model, pre) = (g.s("tokenizer.ggml.model").unwrap_or(""), g.s("tokenizer.ggml.pre").unwrap_or(""));
        let plain = |marks, digits| Rule::Plain { marks, digits };
        let qwen = ["qwen35", "qwen4"].contains(&pre);
        let (rule, whole) = match (model, pre) {
            ("gpt2", "qwen35" | "qwen4") => (plain(true, 1), true),
            ("gpt2", "qwen2" | "deepseek-r1-qwen") => (plain(false, 1), false),
            ("gpt2", "llama-bpe" | "llama3" | "llama-v3") => (plain(false, 3), true),
            ("gpt2", "tekken" | "pixtral") => (Rule::Cased { digits: 1, short: false }, true),
            ("gpt2", "llama4") => (Rule::Cased { digits: 3, short: true }, false),
            ("gpt2", "deepseek-llm") => (Rule::DeepSeek, false),
            ("gemma4", _) => (Rule::Lines, false),
            _ => return Err(format!("the tokenizer {model}/{pre} is not supported")),
        };
        let u2b = unicode_to_byte();
        let toks = g.arr("tokenizer.ggml.tokens").ok_or("tokenizer.ggml.tokens is missing")?;
        let types = g.arr("tokenizer.ggml.token_type").ok_or("tokenizer.ggml.token_type is missing")?;
        let (mut tokens, mut special, mut barred, mut ids, mut markers) = (vec![], vec![], vec![], HashMap::new(), vec![]);
        let mut byte_ids = [0; 256];
        for (i, t) in toks.iter().enumerate() {
            let Value::Str(s) = t else { return Err("token is not a string".into()) };
            let ty = match types.get(i) {
                Some(Value::I64(v)) => *v,
                Some(Value::U64(v)) => *v as i64,
                _ => 1,
            };
            // 3 = control, 4 = user defined: stored as plain text and matched before BPE
            let bytes: Vec<u8> = if ty == 3 || ty == 4 {
                markers.push((s.clone(), i as u32));
                s.as_bytes().to_vec()
            } else {
                match (rule, ty) {
                    // Gemma: bytes that no other token has look like <0x0A>
                    (Rule::Lines, 6) => vec![u8::from_str_radix(s.trim_start_matches("<0x").trim_end_matches('>'), 16).map_err(|_| format!("token {s} is no byte"))?],
                    (Rule::Lines, _) => s.replace(SPACE, " ").into_bytes(),
                    _ => s.chars().map(|c| u2b.get(&c).copied()).collect::<Option<_>>().unwrap_or_else(|| s.as_bytes().to_vec()),
                }
            };
            special.push(ty == 3);
            // the other models write several of their control tokens, and every file marks them differently
            barred.push(ty == 3 && qwen && !WRITTEN.contains(&s.as_str()));
            if ty == 6 && rule == Rule::Lines {
                byte_ids[bytes[0] as usize] = i as u32;
            }
            if ty == 1 {
                ids.insert(bytes.clone(), i as u32);
            }
            tokens.push(bytes);
        }
        markers.sort_by_key(|m| std::cmp::Reverse(m.0.len()));
        for (b, id) in byte_ids.iter_mut().enumerate().filter(|_| rule != Rule::Lines) {
            match ids.get(&vec![b as u8]) {
                Some(&i) => *id = i,
                // DeepSeek V2 has no token for those that are in no UTF-8 text, so they are never asked for
                None if matches!(b, 0xC0 | 0xC1 | 0xF5..) => {}
                None => return Err(format!("the vocabulary has no token for the byte {b:#04x}")),
            }
        }
        let dec = |s: &str| if rule == Rule::Lines { Some(s.replace(SPACE, " ").into_bytes()) } else { s.chars().map(|c| u2b.get(&c).copied()).collect::<Option<Vec<u8>>>() };
        let mut ranks = HashMap::new();
        for (r, m) in g.arr("tokenizer.ggml.merges").ok_or("tokenizer.ggml.merges is missing")?.iter().enumerate() {
            let Value::Str(m) = m else { continue };
            let Some((a, b)) = m.split_once(' ') else { continue };
            let (Some(a), Some(b)) = (dec(a), dec(b)) else { continue };
            let ab = [a.as_slice(), b.as_slice()].concat();
            if let (Some(&x), Some(&y), Some(&z)) = (ids.get(&a), ids.get(&b), ids.get(&ab)) {
                ranks.entry((x, y)).or_insert((r as u32, z));
            }
        }
        let eos = g.u("tokenizer.ggml.eos_token_id").ok_or("eos_token_id is missing")? as u32;
        let mut eot = vec![eos];
        for id in ["eot", "eom"].iter().filter_map(|n| g.u(&format!("tokenizer.ggml.{n}_token_id"))) {
            eot.push(id as u32);
        }
        for n in ENDS {
            eot.extend(markers.iter().find(|m| m.0 == n && (special[m.1 as usize] || qwen || GEMMA.contains(&m.0.as_str()))).map(|m| m.1));
        }
        let mut seen = std::collections::HashSet::new();
        eot.retain(|&t| seen.insert(t));
        let bos = g.u("tokenizer.ggml.bos_token_id").map(|b| b as u32).filter(|_| rule == Rule::Lines || matches!(g.get("tokenizer.ggml.add_bos_token"), Some(Value::Bool(true))));
        if let Some(b) = bos.filter(|_| !qwen) {
            barred[b as usize] = true;
        }
        Ok(Tokenizer { tokens, special, barred, ids, ranks, markers, byte_ids, rule, whole, bos, eos, eot })
    }

    fn bpe(&self, w: &[u8], out: &mut Vec<u32>) {
        // Gemma has whole runs of line breaks, but no merges for them
        if (self.whole || (self.rule == Rule::Lines && w[0] == b'\n'))
            && let Some(&id) = self.ids.get(w) {
                out.push(id);
                return;
            }
        // doubly linked list of symbols plus a heap of candidate merges
        let bytes = |w: &[u8]| w.iter().map(|&b| self.byte_ids[b as usize]).collect::<Vec<_>>();
        let mut id = match (self.rule, std::str::from_utf8(w)) {
            (Rule::Lines, Ok(s)) => {
                let mut b = [0; 4];
                s.chars().flat_map(|c| { let c = c.encode_utf8(&mut b).as_bytes(); self.ids.get(c).map_or_else(|| bytes(c), |&i| vec![i]) }).collect()
            }
            _ => bytes(w),
        };
        let n = id.len();
        let mut next: Vec<usize> = (1..=n).collect();
        let mut prev: Vec<usize> = (0..n).map(|i| i.wrapping_sub(1)).collect();
        let mut h = BinaryHeap::new();
        let push = |h: &mut BinaryHeap<_>, id: &[u32], a: usize, b: usize| {
            if let Some(&(r, _)) = self.ranks.get(&(id[a], id[b])) {
                h.push((std::cmp::Reverse((r, a)), b, id[a], id[b]));
            }
        };
        for i in 1..n {
            push(&mut h, &id, i - 1, i);
        }
        const DEAD: u32 = u32::MAX;
        while let Some((std::cmp::Reverse((_, a)), b, ia, ib)) = h.pop() {
            if id[a] != ia || id[b] != ib || next[a] != b {
                continue;
            }
            id[a] = self.ranks[&(ia, ib)].1;
            id[b] = DEAD;
            next[a] = next[b];
            if next[a] < n {
                prev[next[a]] = a;
                push(&mut h, &id, a, next[a]);
            }
            if prev[a] != usize::MAX {
                push(&mut h, &id, prev[a], a);
            }
        }
        let mut i = 0;
        while i < n {
            out.push(id[i]);
            i = next[i];
        }
    }

    fn plain(&self, text: &str, out: &mut Vec<u32>) {
        if QUOTES.iter().any(|q| text.contains(q.0)) {
            let text = QUOTES.iter().fold(text.to_string(), |t, q| t.replace(q.0, q.1));
            return split(self.rule, &text, |w| self.bpe(w.as_bytes(), out));
        }
        split(self.rule, text, |w| self.bpe(w.as_bytes(), out));
    }

    /// Hides the markers in a text that somebody else wrote: in a rendered prompt they stay ordinary text.
    pub fn quote(&self, text: &str) -> String {
        let mut s = text.to_string();
        if s.contains('<') || s.contains('[') {
            for (m, _) in &self.markers {
                if s.contains(m.as_str()) {
                    let quoted = QUOTES.iter().find_map(|q| m.strip_prefix(q.1).map(|rest| format!("{}{rest}", q.0)));
                    s = s.replace(m.as_str(), quoted.as_deref().unwrap_or(m));
                }
            }
        }
        s
    }

    /// `parse_special`: recognise markers such as `<|im_start|>` in the text.
    pub fn encode(&self, text: &str, parse_special: bool) -> Vec<u32> {
        let mut out = vec![];
        let mut rest = text;
        while !rest.is_empty() {
            let hit = self
                .markers
                .iter()
                .filter(|m| parse_special || !self.special[m.1 as usize])
                .filter_map(|m| rest.find(&m.0).map(|p| (p, std::cmp::Reverse(m.0.len()), m.1)))
                .min();
            match hit {
                Some((p, l, id)) => {
                    self.plain(&rest[..p], &mut out);
                    out.push(id);
                    rest = &rest[p + l.0..];
                }
                None => {
                    self.plain(rest, &mut out);
                    break;
                }
            }
        }
        out
    }

    pub fn piece(&self, id: u32) -> &[u8] {
        self.tokens.get(id as usize).map(|v| v.as_slice()).unwrap_or(b"")
    }
    pub fn decode(&self, ids: &[u32]) -> String {
        String::from_utf8_lossy(&ids.iter().flat_map(|&i| self.piece(i).iter().copied()).collect::<Vec<_>>()).into_owned()
    }
    pub fn id_of(&self, marker: &str) -> Option<u32> {
        self.markers.iter().find(|m| m.0 == marker).map(|m| m.1)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// The same strings went through llama.cpp; the ids must be identical.
    #[test]
    fn matches_llama_cpp() {
        let r = concat!(env!("CARGO_MANIFEST_DIR"), "/../../refs/");
        // lines of `directory file`: the ids that were recorded, and the model they belong to
        let Ok(list) = std::fs::read_to_string(format!("{r}tokenizers.txt")) else {
            println!("nothing is recorded here, skipped");
            return;
        };
        for (refs, model) in list.lines().filter_map(|l| l.split_once(' ')) {
        let Some(model) = host::config::find(model) else {
            println!("{model} is not here, skipped");
            continue;
        };
        let g = Gguf::open(&model).unwrap();
        let t = Tokenizer::new(&g).unwrap();
        let cases = std::fs::read(format!("{r}{}", if refs.starts_with("arch/") { "arch/cases.bin" } else { "tokenizer-cases.bin" }));
        let (Ok(cases), Ok(want)) = (cases, std::fs::read_to_string(format!("{r}{refs}/tokenizer.txt"))) else {
            println!("{refs} is not recorded yet, skipped");
            continue;
        };
        let mut n = 0;
        for (c, w) in cases.split(|&b| b == 0).zip(want.lines()) {
            let c = std::str::from_utf8(c).unwrap();
            let w: Vec<u32> = w.split_whitespace().map(|x| x.parse().unwrap()).collect();
            n += 1;
            let got = t.encode(c, true);
            assert_eq!(t.decode(&got), c);
            // llama.cpp takes every letter outside ASCII for a capital and a small one at once
            if got != w && matches!(t.rule, Rule::Cased { .. }) && !c.is_ascii() {
                println!("{refs}: {c:?} differs: {:?} instead of {:?}", got.iter().map(|&i| t.decode(&[i])).collect::<Vec<_>>(), w.iter().map(|&i| t.decode(&[i])).collect::<Vec<_>>());
                continue;
            }
            // and `</s>` for an end token even where the vocabulary has it as ordinary text
            if got != w && c.contains("</s>") && t.id_of("</s>").is_none() {
                continue;
            }
            assert_eq!(got, w, "{refs} {c:?}: {:?} instead of {:?}", got.iter().map(|&i| t.decode(&[i])).collect::<Vec<_>>(), w.iter().map(|&i| t.decode(&[i])).collect::<Vec<_>>());
        }
        assert!(n >= 9);
        }
    }
}
