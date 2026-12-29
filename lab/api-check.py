#!/usr/bin/python3 -I
"""Asks a running server everything a client may ask, and checks the answers. For Qwen, which reasons unless told not to; `families-check.py`
is for the other models. The model has to be loaded already.
usage: api-check.py [port]"""
import http.client
import json
import sys
import threading
import time

PORT = int(sys.argv[1]) if len(sys.argv) > 1 else 8080
bad = 0


def ask(path, body=None, headers=None, method=None):
    c = http.client.HTTPConnection("127.0.0.1", PORT, timeout=110)
    raw = body if isinstance(body, (bytes, type(None))) else json.dumps(body).encode()
    c.request(method or ("GET" if raw is None else "POST"), path, raw, {"Content-Type": "application/json", **(headers or {})})
    r = c.getresponse()
    data = r.read().decode()
    kind = r.getheader("Content-Type")
    return r.status, data if "event-stream" in kind or not data.startswith("{") else json.loads(data)


def check(name, ok, info=""):
    global bad
    bad += not ok
    print(f"{'ok  ' if ok else 'FAIL'}  {name}{'  ' + str(info)[:600] if info and not ok else ''}", flush=True)


def exact(name, ok, info=""):
    """CPU and GPU round differently, so answers may differ where experts move between them. `--no-exchange` leaves them in place."""
    moved = ask("/api/status")[1]["experts_moved"]
    print(f"note  {name}: differs, {moved} experts moved") if moved and not ok else check(name, ok, info)


def events(text):
    """The JSON of every event, and the names of the events in order."""
    out, names = [], []
    for e in text.split("\n\n"):
        for l in e.split("\n"):
            if l.startswith("data: ") and l != "data: [DONE]":
                out.append(json.loads(l[6:]))
            if l.startswith("event: "):
                names.append(l[7:])
    return out, names


OPENAI, CLAUDE = "/v1/chat/completions", "/v1/messages"
say = lambda t: [{"role": "user", "content": t}]
quiet = {"reasoning_effort": "none", "temperature": 0}
WEATHER = {"type": "object", "properties": {"city": {"type": "string"}, "days": {"type": "integer"}}, "required": ["city", "days"]}
tool = {"type": "function", "function": {"name": "get_weather", "description": "The weather forecast of a city", "parameters": WEATHER}}
ctool = {"name": "get_weather", "description": "The weather forecast of a city", "input_schema": WEATHER}

s, j = ask("/health")
check("health", s == 200 and j["status"] == "ok", j)
s, j = ask("/v1/models")
check("models", s == 200 and j["data"][0]["id"], j)
s, j = ask("/v1/models/claude-sonnet-4-6", headers={"anthropic-version": "2023-06-01"})
check("models under Anthropic's names", s == 200 and j["id"] == "claude-sonnet-4-6" and j["max_input_tokens"] > 0, j)

think = lambda **k: ask(OPENAI, {"messages": say("How many prime numbers are there below 60? Think carefully and check every number."), "temperature": 0, "max_tokens": 1000, **k})
s, j = think(thinking_budget=64)
m = j["choices"][0]["message"]
check("a budget ends the reasoning, and an answer follows", s == 200 and 0 < len(m["reasoning_content"]) < 700 and m["content"].strip(), j)
s, j = think(max_tokens=200)
m = j["choices"][0]["message"]
check("a short answer keeps room after the reasoning", s == 200 and m["content"].strip(), j)
for name, k in [("enable_thinking", {"enable_thinking": False}), ("chat_template_kwargs", {"chat_template_kwargs": {"enable_thinking": False}}), ("a budget of 0", {"thinking_budget": 0})]:
    s, j = think(**k)
    m = j["choices"][0]["message"]
    check(f"{name} turns the reasoning off", s == 200 and not m.get("reasoning_content") and m["content"].strip(), j)
s, j = ask(CLAUDE, {"model": "claude-haiku-4-5", "max_tokens": 60, "temperature": 0, "messages": say("Answer with one word: what is the capital of France?") + [{"role": "system", "content": [{"type": "text", "text": "# Environment\nWorking directory: /workspace\nPlatform: linux"}]}]})
check("instructions after the question do not hide it", s == 200 and "Paris" in j["content"][0]["text"], j)

s, j = ask("/api/status")
check("status", s == 200 and j["gpu"]["celsius"] > 0 and j["model"]["ctx"] > 0, j)

# plain answers
s, j = ask(OPENAI, {"messages": say("What is the capital of France? One word."), **quiet})
m = j["choices"][0]
check("openai answer", s == 200 and "Paris" in m["message"]["content"] and m["finish_reason"] == "stop" and j["usage"]["total_tokens"] > 0, j)
s, t = ask(OPENAI, {"messages": say("What is the capital of France? One word."), "stream": True, "stream_options": {"include_usage": True}, **quiet})
e, _ = events(t)
check("openai stream", t.rstrip().endswith("data: [DONE]") and "Paris" in "".join(c["choices"][0]["delta"].get("content") or "" for c in e if c["choices"]) and e[-1]["usage"]["completion_tokens"] > 0, t)
s, j = ask(CLAUDE, {"model": "claude-x", "max_tokens": 50, "system": "Answer with one word.", "messages": say("The capital of Italy?"), "temperature": 0})
check("anthropic answer", s == 200 and "Rome" in j["content"][0]["text"] and j["stop_reason"] == "end_turn" and j["usage"]["output_tokens"] > 0, j)
s, t = ask(CLAUDE, {"model": "claude-x", "max_tokens": 50, "stream": True, "messages": say("The capital of Italy? One word."), "temperature": 0})
e, n = events(t)
check("anthropic stream", n[0] == "message_start" and n[1] == "content_block_start" and n[-3:] == ["content_block_stop", "message_delta", "message_stop"], n)

# reasoning
s, j = ask(OPENAI, {"messages": say("Is 91 prime?"), "reasoning_effort": "low", "max_tokens": 900})
m = j["choices"][0]["message"]
check("openai reasoning", len(m.get("reasoning_content", "")) > 10 and "<think>" not in m["content"] and "</think>" not in m["content"] + m["reasoning_content"], j)
s, j = ask(CLAUDE, {"model": "x", "max_tokens": 700, "thinking": {"type": "enabled", "budget_tokens": 60}, "messages": say("Prove that there are infinitely many primes.")})
check("anthropic thinking with a budget", [c["type"] for c in j["content"]] == ["thinking", "text"] and len(j["content"][0]["thinking"]) < 600, j)

# limits
s, j = ask(OPENAI, {"messages": say("Count from 1 to 100."), "max_tokens": 7, **quiet})
check("max_tokens", j["choices"][0]["finish_reason"] == "length" and j["usage"]["completion_tokens"] == 7, j)
s, j = ask(OPENAI, {"messages": say("Count from 1 to 20, separated by commas."), "stop": ["7"], **quiet})
m = j["choices"][0]
check("stop", m["finish_reason"] == "stop" and "6" in m["message"]["content"] and "7" not in m["message"]["content"], j)
s, j = ask(CLAUDE, {"model": "x", "max_tokens": 90, "stop_sequences": ["7"], "messages": say("Count from 1 to 20, separated by commas."), "temperature": 0})
check("stop_sequences", j["stop_reason"] == "stop_sequence" and j["stop_sequence"] == "7", j)
a, b = (ask(OPENAI, {"messages": say("Invent a name for a cat."), "reasoning_effort": "none", "seed": 5, "temperature": 1.2})[1]["choices"][0]["message"]["content"] for _ in range(2))
exact("seed", a == b, (a, b))

# shapes
schema = {"type": "object", "properties": {"name": {"type": "string"}, "age": {"type": "integer"}, "tags": {"type": "array", "items": {"enum": ["a", "b"]}, "minItems": 2, "maxItems": 3}}, "required": ["name", "age", "tags"], "additionalProperties": False}
for think in "none", "low":
    s, j = ask(OPENAI, {"messages": say("Describe an imaginary person."), "reasoning_effort": think, "max_tokens": 1500, "response_format": {"type": "json_schema", "json_schema": {"name": "p", "schema": schema}}})
    try:
        v = json.loads(j["choices"][0]["message"]["content"])
        ok = list(v) == ["name", "age", "tags"] and isinstance(v["age"], int) and 2 <= len(v["tags"]) <= 3 and set(v["tags"]) <= {"a", "b"}
    except (ValueError, KeyError):
        ok = False
    check(f"json_schema, reasoning {think}", ok, j)
s, j = ask(OPENAI, {"messages": say("Say hello."), "response_format": {"type": "json_object"}, **quiet})
check("json_object", isinstance(json.loads(j["choices"][0]["message"]["content"]), dict), j)
s, j = ask(OPENAI, {"messages": say("Is the sky blue?"), "grammar": 'root ::= ("yes" | "no") " " [0-9]{3}', **quiet})
v = j["choices"][0]["message"]["content"]
check("grammar", v[:-4] in ("yes", "no") and v[-3:].isdigit(), j)

# tools
q = say("What will the weather be in Kyiv in the next 3 days? Use the tool.")
s, j = ask(OPENAI, {"messages": q, "tools": [tool], **quiet})
m = j["choices"][0]
call = (m["message"].get("tool_calls") or [None])[0]
check("openai tool call", m["finish_reason"] == "tool_calls" and call["function"]["name"] == "get_weather" and json.loads(call["function"]["arguments"])["days"] == 3, j)
if call:
    more = q + [m["message"], {"role": "tool", "tool_call_id": call["id"], "content": "sunny, 31 degrees"}]
    s, j = ask(OPENAI, {"messages": more, "tools": [tool], **quiet})
    check("openai tool result", "31" in (j["choices"][0]["message"]["content"] or "") and j["usage"]["prompt_tokens_details"]["cached_tokens"] > 0, j)
s, t = ask(OPENAI, {"messages": q, "tools": [tool], "stream": True, **quiet})
e, _ = events(t)
parts = [c["choices"][0]["delta"]["tool_calls"][0] for c in e if c["choices"] and "tool_calls" in c["choices"][0]["delta"]]
check("openai tool stream", json.loads("".join(p["function"]["arguments"] for p in parts))["days"] == 3, t)
s, j = ask(OPENAI, {"messages": say("Hello!"), "tools": [tool], "tool_choice": "required", "parallel_tool_calls": False, **quiet})
check("tool_choice required", len(j["choices"][0]["message"]["tool_calls"]) == 1 and set(json.loads(j["choices"][0]["message"]["tool_calls"][0]["function"]["arguments"])) == {"city", "days"}, j)
s, j = ask(OPENAI, {"messages": q, "tools": [tool], "tool_choice": "none", "max_tokens": 60, **quiet})
check("tool_choice none", not j["choices"][0]["message"].get("tool_calls"), j)
s, j = ask(CLAUDE, {"model": "x", "max_tokens": 400, "tools": [ctool], "messages": q, "temperature": 0})
use = j["content"][-1]
check("anthropic tool use", j["stop_reason"] == "tool_use" and use["type"] == "tool_use" and use["input"]["days"] == 3, j)
if use["type"] == "tool_use":
    more = q + [{"role": "assistant", "content": j["content"]}, {"role": "user", "content": [{"type": "tool_result", "tool_use_id": use["id"], "content": [{"type": "text", "text": "rain, 12 degrees"}]}]}]
    s, j = ask(CLAUDE, {"model": "x", "max_tokens": 400, "tools": [ctool], "messages": more, "temperature": 0})
    check("anthropic tool result", "12" in j["content"][0].get("text", ""), j)
s, t = ask(CLAUDE, {"model": "x", "max_tokens": 400, "tools": [ctool], "messages": q, "stream": True, "temperature": 0})
e, n = events(t)
check("anthropic tool stream", json.loads("".join(d["delta"]["partial_json"] for d in e if d.get("delta", {}).get("type") == "input_json_delta"))["city"], t)
s, j = ask(CLAUDE + "/count_tokens", {"model": "x", "messages": q, "tools": [ctool]})
check("count_tokens", s == 200 and j["input_tokens"] > 100, j)

# refusals
for name, path, body, headers, want, word in [
    ("broken JSON", OPENAI, b"{", {}, 400, "JSON"),
    ("no messages", OPENAI, {}, {}, 400, "messages"),
    ("image", OPENAI, {"messages": [{"role": "user", "content": [{"type": "image_url", "image_url": {"url": "data:,"}}]}]}, {}, 400, "images"),
    ("image, anthropic", CLAUDE, {"max_tokens": 5, "messages": [{"role": "user", "content": [{"type": "image", "source": {}}]}]}, {}, 400, "images"),
    ("bad grammar", OPENAI, {"messages": say("x"), "grammar": "root ::= ("}, {}, 400, "line 1"),
    ("too long", OPENAI, {"messages": say("word " * 200000)}, {}, 400, "prompt is too long"),
    ("other web page", OPENAI, {"messages": say("x")}, {"Origin": "https://example.com"}, 403, "this computer"),
    ("page at another port", OPENAI, {"messages": say("x")}, {"Origin": "http://127.0.0.1:1"}, 403, "this computer"),
    ("other host name", "/v1/models", None, {"Host": "example.com:8080"}, 403, "this computer"),
    ("wrong path", "/v1/nothing", None, {}, 404, "there is no"),
    ("wrong method", OPENAI, None, {}, 405, "method"),
]:
    s, j = ask(path, body, headers)
    check(f"refuses: {name}", s == want and word in j["error"]["message"], (s, j))

# HEAD: what GET would answer, without the body
for path in "/health", "/v1/nothing", OPENAI:
    (s, _), (g, _) = ask(path, method="HEAD"), ask(path)
    check(f"HEAD {path}", s == g, (s, g))

# two at a time, and one that hangs up
res = {}


def one(name, text):
    t0 = time.time()
    res[name] = ask(OPENAI, {"messages": say(text), "max_tokens": 200, **quiet})[1], time.time() - t0


alone = {n: ask(OPENAI, {"messages": say(t), "max_tokens": 200, **quiet})[1]["choices"][0]["message"]["content"] for n, t in (("a", "Tell a story about a fox."), ("b", "Explain how rain forms."))}
th = [threading.Thread(target=one, args=x) for x in (("a", "Tell a story about a fox."), ("b", "Explain how rain forms."), ("c", "List ten rivers."))]
[t.start() for t in th]
[t.join() for t in th]
check("three requests at once", all(len(r[0]["choices"][0]["message"]["content"]) > 50 for r in res.values()), res)
exact("same answers as alone", all(res[n][0]["choices"][0]["message"]["content"] == alone[n] for n in alone), (res, alone))
# long conversations that take turns must find what they had read before
again = {}


def turns(k):
    m = [{"role": "system", "content": f"You are helper {k}. " + " ".join(f"Fact {i} of {k} is {i * k}." for i in range(130))}, {"role": "user", "content": "Say hello."}]
    for _ in range(2):
        j = ask(OPENAI, {"messages": m, "max_tokens": 20, **quiet})[1]
        m += [j["choices"][0]["message"], {"role": "user", "content": "And now goodbye."}]
    again[k] = j["usage"]["prompt_tokens_details"]["cached_tokens"], j["usage"]["prompt_tokens"]


th = [threading.Thread(target=turns, args=(k,)) for k in (3, 7)]
[t.start() for t in th]
[t.join() for t in th]
if ask("/api/status")[1]["ram"]["available"] < 2.4 * 2**30:
    print("note  RAM is short, replaced conversations are not kept", again)
else:
    check("two conversations keep what was read", all(c > 0.9 * n for c, n in again.values()), again)
c = http.client.HTTPConnection("127.0.0.1", PORT, timeout=60)
c.request("POST", OPENAI, json.dumps({"messages": say("Write a very long novel."), "stream": True, "reasoning_effort": "none"}), {})
r = c.getresponse()
r.read(300)
c.sock.close() if c.sock else r.close()
r.close()
time.sleep(1.5)
s, j = ask("/api/status")
check("a client that hangs up", j["running"] == 0, j)
print(f"\n{'all passed' if not bad else str(bad) + ' FAILED'}; swapped {j['ram']['swapped']} bytes, {j['gpu']['celsius']} C, {j['total']}")
sys.exit(bad != 0)
