#!/usr/bin/python3 -I
"""Checks the chat format of any model that a server runs: answers, streams, stop tokens, reasoning, tools and two requests at once.
It asks the server what the model can do. usage: families-check.py [port] [think]
`think`: all questions with reasoning, for models that were never trained to answer without."""
import http.client
import json
import re
import sys
import threading
import time

PORT = int(sys.argv[1]) if len(sys.argv) > 1 else 8080
THINK = "think" in sys.argv
OPENAI, CLAUDE = "/v1/chat/completions", "/v1/messages"
bad = 0
# nothing of a chat format may reach the client
MARKS = re.compile(r"<\|[^|]{1,40}\|?>|<[^<>]{1,30}\|>|<｜[^｜]{1,40}｜>|\[/?(INST|TOOL_CALLS|ARGS|TOOL_RESULTS|SYSTEM_PROMPT)\]|</?(think|tool_call|TOOLCALL|SPECIAL_\d+|atem:[a-z_]+)>|<turn\|>|</s>|<eos>")


def ask(path, body=None):
    c = http.client.HTTPConnection("127.0.0.1", PORT, timeout=200)
    c.request("GET" if body is None else "POST", path, None if body is None else json.dumps(body).encode(), {"Content-Type": "application/json"})
    r = c.getresponse()
    data = r.read().decode()
    return r.status, json.loads(data) if data.startswith("{") else data


def check(name, ok, info=""):
    global bad
    bad += not ok
    print(f"{'ok  ' if ok else 'FAIL'}  {name}{'  ' + str(info)[:700] if not ok else ''}", flush=True)


def chat(messages, **k):
    if THINK and k.get("max_tokens", 0) > 7:
        k = {"reasoning_effort": "low", **k, "max_tokens": k["max_tokens"] + 3000}
    s, j = ask(OPENAI, {"messages": messages, "temperature": 0, "reasoning_effort": "none", **k})
    if s != 200:
        return {"content": "", "error": j}, "error", {}
    m = j["choices"][0]
    return m["message"], m["finish_reason"], j["usage"]


def clean(m):
    return not MARKS.search((m.get("content") or "") + (m.get("reasoning_content") or ""))


say = lambda t: [{"role": "user", "content": t}]
s, st = ask("/api/status")
model = st["model"]
print(f"== {model['name']}: tools {model['tools']}, reasoning {model['thinks']}")

m, why, u = chat(say("What is the capital of France? Answer with one word."), max_tokens=60)
check("answer, ends by itself", "Paris" in m["content"] and why == "stop" and clean(m) and (THINK or not m.get("reasoning_content")), (m, why))
m, why, u = chat([{"role": "system", "content": "You always answer in capital letters."}] + say("Say: good morning"), max_tokens=60)
check("system prompt", "MORNING" in m["content"] and why == "stop" and clean(m), (m, why))
talk = say("My name is Olena. Remember it.") + [{"role": "assistant", "content": "I will remember it."}] + say("What is my name? One word.")
m, why, u = chat(talk, max_tokens=60)
check("a conversation of several turns", "Olena" in m["content"] and why == "stop" and clean(m), (m, why))
s, t = ask(OPENAI, {"messages": say("Name the four seasons."), "temperature": 0, "reasoning_effort": "none", "max_tokens": 200, "stream": True, "stream_options": {"include_usage": True}})
e = [json.loads(l[6:]) for l in t.split("\n") if l.startswith("data: ") and l != "data: [DONE]"]
got = "".join(c["choices"][0]["delta"].get("content") or "" for c in e if c["choices"])
m, why, u = chat(say("Name the four seasons."), max_tokens=200)
check("a stream gives the same text", s == 200 and (THINK or got == m["content"]) and "inter" in got and t.rstrip().endswith("[DONE]") and len(e) > 5, (got, m))
s, j = ask(CLAUDE, {"model": "x", "max_tokens": 3000 if THINK else 60, "system": "Answer with one word.", "messages": say("What is the capital of Italy?"), "temperature": 0})
check("Anthropic's API", s == 200 and any("Rom" in c.get("text", "") for c in j["content"]) and j["stop_reason"] == "end_turn", j)
m, why, u = chat(say("Count from 1 to 20, separated by commas."), stop=["7"], max_tokens=100)
check("stop sequence", why == "stop" and "6" in m["content"] and "7" not in m["content"], (m, why))
m, why, u = chat(say("Count from 1 to 100."), max_tokens=7)
check("max_tokens", why == "length" and u["completion_tokens"] == 7, (m, why, u))
m, why, u = chat(say("Write a Python function that returns the n-th Fibonacci number. Only the code."), max_tokens=400)
check("code", "def " in m["content"] and "return" in m["content"] and clean(m) and why == "stop", (m, why))
m, why, u = chat(say("Напиши одне коротке речення українською про осінь."), max_tokens=120)
check("Ukrainian", sum("а" <= c.lower() <= "ї" for c in m["content"]) > 10 and "\ufffd" not in m["content"] and clean(m), (m, why))
shape = {"type": "object", "properties": {"name": {"type": "string"}, "age": {"type": "integer"}}, "required": ["name", "age"], "additionalProperties": False}
m, why, u = chat(say("Invent a person with a name and an age."), max_tokens=200, response_format={"type": "json_schema", "json_schema": {"name": "p", "schema": shape}})
try:
    ok = set(json.loads(m["content"])) == {"name", "age"}
except ValueError:
    ok = False
check("JSON schema", ok, (m, why))

if model["thinks"]:
    m, why, u = chat(say("What is 17 * 23?"), reasoning_effort="low", max_tokens=1500)
    check("reasoning comes apart from the answer", len(m.get("reasoning_content") or "") > 5 and "391" in m["content"] and clean(m) and why == "stop", (m, why))
    m, why, u = chat(say("How many prime numbers are there below 60? Check every number."), reasoning_effort="high", thinking_budget=60, max_tokens=900)
    check("a budget ends the reasoning", 0 < len(m.get("reasoning_content") or "") < 700 and m["content"].strip() and clean(m), (m, why))

weather = {"type": "object", "properties": {"city": {"type": "string"}, "days": {"type": "integer"}}, "required": ["city", "days"]}
tool = {"type": "function", "function": {"name": "get_weather", "description": "The weather forecast of a city", "parameters": weather}}
q = say("What will the weather be in Kyiv in the next 3 days? Use the tool.")
if model["tools"]:
    m, why, u = chat(q, tools=[tool], max_tokens=400)
    call = (m.get("tool_calls") or [None])[0]
    good = call and call["function"]["name"] == "get_weather" and json.loads(call["function"]["arguments"]).get("days") == 3
    check("a tool call", good and why == "tool_calls" and clean(m), (m, why))
    if good:
        more = q + [m, {"role": "tool", "tool_call_id": call["id"], "content": "sunny, 31 degrees on all days"}]
        m2, why, u = chat(more, tools=[tool], max_tokens=400)
        check("its result is used", "31" in (m2["content"] or "") and why == "stop" and clean(m2), (m2, why))
        s, t = ask(OPENAI, {"messages": q, "tools": [tool], "temperature": 0, "reasoning_effort": "none", "max_tokens": 400, "stream": True})
        e = [json.loads(l[6:]) for l in t.split("\n") if l.startswith("data: ") and l != "data: [DONE]"]
        args = "".join(c["choices"][0]["delta"]["tool_calls"][0]["function"].get("arguments") or "" for c in e if c["choices"] and c["choices"][0]["delta"].get("tool_calls"))
        check("the same call as a stream", json.loads(args or "{}") == json.loads(call["function"]["arguments"]), (args, call))
    m, why, u = chat(say("Hello!"), tools=[tool], tool_choice="required", parallel_tool_calls=False, max_tokens=400)
    calls = m.get("tool_calls") or []
    check("a call that is required", len(calls) == 1 and set(json.loads(calls[0]["function"]["arguments"])) == {"city", "days"}, (m, why))
    m, why, u = chat(say("What is 2 + 2? One number."), tools=[tool], max_tokens=200)
    check("a question that needs no tool", "4" in (m["content"] or "") and clean(m), (m, why))
else:
    m, why, u = chat(q, tools=[tool], max_tokens=200)
    check("tools that the model does not know do no harm", why in ("stop", "length") and m["content"].strip() and clean(m), (m, why))

res = {}
one = lambda n, t: res.__setitem__(n, chat(say(t), max_tokens=120))
th = [threading.Thread(target=one, args=x) for x in (("a", "Tell a story about a fox."), ("b", "Explain how rain forms."))]
[t.start() for t in th]
[t.join() for t in th]
check("two requests at once", all(len(r[0]["content"]) > 50 and clean(r[0]) for r in res.values()), res)
s, st = ask("/api/status")
print(f"{'all passed' if not bad else str(bad) + ' FAILED'}; swapped {st['ram']['swapped']} bytes, RAM {st['ram']['available'] / 2**30:.1f} GiB free, {st['gpu']['celsius']} C, last speeds {st.get('total')}")
sys.exit(bad != 0)
