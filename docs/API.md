# API

The server answers on `http://127.0.0.1:8080`. Any model name and any API key are accepted: the loaded model answers.

| path | |
|---|---|
| `POST /v1/chat/completions` | OpenAI chat |
| `POST /v1/messages`, `/v1/messages/count_tokens` | Anthropic messages |
| `GET /v1/models` | the loaded model |
| `GET /health` | 200 when a model is ready, 503 while it is loaded |
| `GET /api/status` | live numbers: speed, memory, GPU, CPU, experts, guesses |
| `GET /api/monitor` | ten minutes of samples and the last requests; filled with `--web` or on a terminal |

```bash
curl http://127.0.0.1:8080/v1/chat/completions \
  -H "Content-Type: application/json" \
  -d '{"messages": [{"role": "user", "content": "Hello"}], "stream": true}'
```

## What is understood

- **OpenAI:** streaming, `tools`, `tool_choice`, `parallel_tool_calls`, `reasoning_effort` (none, low, high, max), `response_format` (JSON object or schema),
  `grammar` (GBNF), `stop`, `seed`, `temperature`, `top_p`, `top_k`, `min_p` and the penalties.
- **Anthropic:** streaming, `thinking` with a budget, `tools`, `stop_sequences`.
- **Reasoning, in both:** `enable_thinking` (also inside `chat_template_kwargs`) turns it off, `thinking_budget` limits it. Without a budget the limit is 8192 tokens for
  Qwen and 2048 for the others, never more than three quarters of the answer. At the limit, or when a model repeats itself, the reasoning is closed and an answer follows.

**Repeated tool calls.** When the last four calls of a conversation and their results were all the same, that tool is left out of the next answer, so that a small model
gets out of the loop. All other tools stay, and `tool_choice` with a required call is not touched. This is only done for the model families that need it.

Not supported: images, `n` above 1, `logprobs`. Parts of a JSON schema that are not enforced (such as `pattern` and `minimum`) are named in the log.

## Claude Code

```bash
pascaline claude
```

starts the installed `claude` with the address of the running server. Arguments are passed on: `pascaline claude -p "Say OK"`. A server at another port:
`pascaline claude --port 9000`, before all other arguments. Variables in front of the command are not
enough, because an `env` block in `~/.claude/settings.json` replaces them.

## OpenCode

In `opencode.json`:

```json
{
  "provider": {
    "pascaline": {
      "npm": "@ai-sdk/openai-compatible",
      "name": "Pascaline",
      "options": { "baseURL": "http://127.0.0.1:8080/v1", "apiKey": "local" },
      "models": {
        "local": { "name": "local", "reasoning": true, "tool_call": true, "limit": { "context": 32768, "output": 8192 } }
      }
    }
  }
}
```

## Limits

A request may have 64 MB, and all requests together 256 MB at a time; what is larger gets the status 413 or 503. `HEAD` is answered with the status of `GET` and no body.

## Security

Only programs and pages on the same computer are answered: the server binds to 127.0.0.1 and checks the `Host` and `Origin` of every request before it reads the body. An `Origin` has to be this server itself, port included. Models can be loaded and unloaded
only by the server's own page and by programs, not by other pages. There is no option to open it to a network. Use an SSH tunnel to reach it from another computer.
