//! How a model marks its reasoning and its calls. Every family has its own way; the chat template tells which one.

/// Gemma's quotation mark.
pub const MARK: &str = "<|\"|>";

#[derive(Debug, PartialEq)]
pub struct Speech {
    /// What opens and closes the reasoning.
    pub think: Option<(&'static str, &'static str)>,
    /// The end of a prompt after which the model opens the reasoning by itself.
    pub asked: &'static str,
    pub calls: Option<Calls>,
    /// Every part of an answer begins with its receiver: ` to=self<|message|>`.
    pub parts: bool,
}

#[derive(Debug, PartialEq)]
pub struct Calls {
    pub open: &'static str,
    pub form: Form,
    /// Calls may only stand at the beginning of the answer, and there is only one.
    pub alone: bool,
}

#[derive(Debug, PartialEq)]
pub enum Form {
    /// Arguments one by one between tags, strings as they are.
    Tags {
        /// Around the name of the function.
        call: (&'static str, &'static str),
        /// Around the name of an argument, and what follows its value.
        arg: (&'static str, &'static str, &'static str),
        end: &'static str,
    },
    /// All arguments as one object.
    Object {
        /// Before the name, and between it and the arguments.
        call: (&'static str, &'static str),
        end: &'static str,
        /// Between two calls, if they stand together.
        next: Option<&'static str>,
        close: &'static str,
        /// Gemma's own notation instead of JSON.
        gemma: bool,
    },
}

const TAGS: Form = Form::Tags { call: ("\n<function=", ">\n"), arg: ("<parameter=", ">\n", "\n</parameter>\n"), end: "</function>\n</tool_call>" };
const THINK: Option<(&str, &str)> = Some(("<think>\n", "</think>"));

pub static QWEN: Speech = Speech { think: THINK, asked: "", calls: Some(Calls { open: "<tool_call>", form: TAGS, alone: false }), parts: false };
static PLAIN: Speech = Speech { think: None, asked: "", calls: None, parts: false };
static THINKER: Speech = Speech { think: THINK, asked: "", calls: None, parts: false };
static DEEPSEEK: Speech = Speech {
    think: THINK,
    asked: "<｜Assistant｜>",
    calls: Some(Calls {
        open: "<｜tool▁calls▁begin｜>",
        form: Form::Object {
            call: ("<｜tool▁call▁begin｜>function<｜tool▁sep｜>", "\n```json\n"),
            end: "\n```<｜tool▁call▁end｜>",
            next: Some("\n"),
            close: "<｜tool▁calls▁end｜>",
            gemma: false,
        },
        alone: false,
    }),
    parts: false,
};
static NEMOTRON: Speech = Speech {
    think: THINK,
    asked: "",
    calls: Some(Calls { open: "<TOOLCALL>", form: Form::Object { call: ("[{\"name\": \"", "\", \"arguments\": "), end: "}", next: Some(", "), close: "]</TOOLCALL>", gemma: false }, alone: false }),
    parts: false,
};
static MISTRAL: Speech = Speech {
    think: None,
    asked: "",
    calls: Some(Calls { open: "[TOOL_CALLS]", form: Form::Object { call: ("", "[ARGS]"), end: "", next: None, close: "", gemma: false }, alone: false }),
    parts: false,
};
static LLAMA: Speech = Speech {
    think: None,
    asked: "",
    calls: Some(Calls { open: "{\"name\": \"", form: Form::Object { call: ("", "\", \"parameters\": "), end: "}", next: None, close: "", gemma: false }, alone: true }),
    parts: false,
};
static GEMMA: Speech = Speech {
    think: Some(("<|channel>thought\n", "<channel|>")),
    asked: "<|turn>model",
    calls: Some(Calls { open: "<|tool_call>", form: Form::Object { call: ("call:", ""), end: "", next: None, close: "<tool_call|>", gemma: true }, alone: false }),
    parts: false,
};
static MUSE: Speech = Speech {
    think: Some((" to=self<|message|>", "<|eom|>")),
    asked: "<|start|>assistant",
    calls: Some(Calls {
        open: "<atem:function_calls>",
        form: Form::Tags { call: ("\n<atem:invoke name=\"", "\">\n"), arg: ("<atem:parameter name=\"", "\">", "</atem:parameter>\n"), end: "</atem:invoke>\n</atem:function_calls>" },
        alone: false,
    }),
    parts: true,
};

/// Before an answer to the user, and before a call, where every part has a receiver.
pub const TO_USER: &str = " to=user<|message|>";
pub const TO_TOOL: &str = " to=tool<|message|>";

impl Speech {
    /// Which one a chat template writes.
    pub fn of(template: &str) -> &'static Speech {
        let has = |s: &str| template.contains(s);
        match () {
            _ if has("<atem:function_calls>") => &MUSE,
            _ if has("<|tool_call>call:") => &GEMMA,
            _ if has("<TOOLCALL>") => &NEMOTRON,
            _ if has("<function=") => &QWEN,
            _ if has("[TOOL_CALLS]") => &MISTRAL,
            _ if has("tool▁calls▁begin") => &DEEPSEEK,
            _ if has("\"parameters\": ") && has("<|start_header_id|>") => &LLAMA,
            _ if has("</think>") => &THINKER,
            _ => &PLAIN,
        }
    }
}
