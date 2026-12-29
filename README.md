<h1><picture>
  <source media="(prefers-color-scheme: dark)" srcset="assets/header-dark.png">
  <img src="assets/header-light.png" width="100%" alt="pascaline">
</picture></h1>

**Large language models on the GeForce GTX 10 series.** A local inference engine in Rust with its own CUDA kernels, written for one generation of GPUs: NVIDIA Pascal.

<p>
  <img alt="version 1.0.0" src="https://img.shields.io/badge/version-v1.0.0-3a3a3a?style=flat-square&labelColor=1f1f1f">
  <a href="LICENSE"><img alt="MIT licence" src="https://img.shields.io/badge/license-MIT-6a6a6a?style=flat-square&labelColor=1f1f1f"></a>
  <img alt="Linux and Windows, x86-64" src="https://img.shields.io/badge/Linux%20%7C%20Windows-x86--64-8a8a8a?style=flat-square&labelColor=1f1f1f">
  <img alt="CUDA sm_61" src="https://img.shields.io/badge/CUDA-sm__61-aaaaaa?style=flat-square&labelColor=1f1f1f">
</p>

<img src="assets/web-ui.png" alt="The web page: models on the left, a chat on the right, live numbers above">

## Highlights

- **Fast on old cards.** A Qwen4 35B-A3B file that is larger than the memory of a GTX 1080 Ti answers short chats with 80 tokens per second.
- **Models larger than VRAM.** Experts that do not fit stay in RAM and are computed by the CPU at the same time. Experts are never read from a disk while generating; when RAM is very short, embeddings of rarely used tokens can be.
- **Seven model families**, from 1.5B to 35B: Qwen, Llama, Muse, Mistral, Gemma, DeepSeek and NVIDIA Nemotron.
- **One file, no Python.** The driver is all it needs. OpenAI and Anthropic APIs, a web page, a terminal chat, tool calls, JSON schemas and grammars are built in.
- **Any x86-64 CPU**, Intel or AMD, from one core up: AVX2 where the CPU has it, plain SSE2 elsewhere, with the same bits as a result.
- **Careful with your PC.** It keeps 2 GiB of RAM free, refuses a model that does not fit with an explanation, and listens on this computer only. On Linux with a systemd user session it also forbids its own swapping; elsewhere the system may swap it, and on Linux the program says so at the start.

<table>
  <tr><th width="50%">Terminal</th><th width="50%">Monitoring</th></tr>
  <tr>
    <td valign="top"><img src="assets/terminal-tui.png" width="100%" alt="The live screen of pascaline serve"></td>
    <td valign="top"><img src="assets/web-monitoring.png" width="100%" alt="The monitoring page: speed, memory, GPU and CPU"></td>
  </tr>
</table>

## Quick start

```bash
git clone https://github.com/doerogjh/pascaline
cd pascaline
lab/get-nvrtc.sh                      # once: NVIDIA's compiler library, 114 MB, no root
lab/release.sh                        # builds target/release/pascaline
install -Dm755 target/release/pascaline ~/.local/bin/pascaline
```

If `~/.local/bin` is not in your `PATH`, type the full path or choose another folder. On Windows the steps are others: see [Building on Windows](docs/BUILDING.md#windows).

```bash
pascaline doctor                      # tests CPU and GPU, prints a report
pascaline models                      # the models that were found, and how they fit
pascaline serve --web                 # choose a model and chat at http://127.0.0.1:8080
pascaline serve gemma-4-12b           # the API and a live screen in the terminal
pascaline chat gemma-4-12b            # chat in the terminal
```

A model is a `.gguf` file: its path, or a part of its name if it lies in `~/models`, in the folders of LM Studio or Hugging Face, or in a folder named by `--models`.

**Requirements:** Linux or Windows 10/11 on x86-64, a Pascal GPU (compute capability 6.1: GTX 1050 to 1080 Ti, Titan X/Xp, Tesla P4/P40, Quadro P series), NVIDIA's driver 525 to 580 (Windows: 528.33 to 580), and Rust 1.88 to build.
Details: [Building](docs/BUILDING.md).

## Benchmarks

Measured on a GTX 1080 Ti.

![Pascaline and Strata in eight tests, and the speed of Pascaline with other model families](assets/benchmarks.png)

The same fine-tune of Qwen4 35B-A3B (IQ3_XXS, 14.5 GiB, larger than VRAM) in Pascaline and in [Strata](https://github.com/Niko1221/Strata), with Strata's own quick suite:

| | Pascaline 1.0.0 | Strata 0.1.77 | Pascaline is faster by |
|---|---|---|---|
| Short chat, answer | **79.7** tok/s | 44.2 tok/s | 1.8× |
| Agent session with tools, answer | 119.3 tok/s | 116.4 tok/s | equal |
| Prompt of 4K tokens, reading | **754** tok/s | 694 tok/s | 1.1× |
| Prompt of 16K tokens, reading | **797** tok/s | 745 tok/s | 1.1× |
| First token, short chat | **0.27** s | 0.53 s | 2.0× |
| First token, agent turn | **2.53** s | 3.01 s | 1.2× |
| First token after 4K tokens | **5.31** s | 5.79 s | 1.1× |
| First token after 16K tokens | **20.1** s | 21.6 s | 1.1× |

Speeds of all models, the settings of both engines and how it was measured: [Benchmarks](docs/BENCHMARKS.md).

## Supported models

Qwen, Llama, Muse, Mistral, Gemma, DeepSeek and NVIDIA Nemotron, as `.gguf` files in Q2 to Q8, Q4_0, IQ1 to IQ4, F16 and BF16.

Not every version of a family is built the same way: `pascaline models NAME` tells before loading whether a file runs and fits.

## Use it with other programs

Any client of the OpenAI or Anthropic API works; the model name and the key do not matter.

```bash
curl http://127.0.0.1:8080/v1/chat/completions -H "Content-Type: application/json" \
  -d '{"messages": [{"role": "user", "content": "Hello"}]}'
```

| client | how |
|---|---|
| Claude Code | `pascaline claude` starts it with the running server |
| OpenCode | a provider with `baseURL` `http://127.0.0.1:8080/v1`, see [API](docs/API.md#opencode) |
| OpenAI libraries | `base_url="http://127.0.0.1:8080/v1"`, any key |
| Anthropic libraries | `base_url="http://127.0.0.1:8080"`, any key |

## Limitations

- **Pascal only.** The kernels are built for `sm_61`. Newer cards are faster with other engines, and there is no mode without a GPU: the CPU only helps with what does not fit into VRAM.
- **Tested on one card**, a GTX 1080 Ti. Other Pascal cards and CPUs should work; reports from `pascaline doctor` are welcome.
- **Windows is new.** It is built and its unit tests run on Windows in CI, but nobody has run a model on a Windows PC with a Pascal card yet. Linux is what was measured and used.
- **No macOS**: NVIDIA has no CUDA for it.
- **One GPU.**
- **Two requests at a time**, answered by turns. This is an engine for one person, not for a public service.
- **Text only.** Images, `logprobs` and `n` above 1 are not supported.
- **Small models are weak agents.** In the checks the small Llama models called tools that they did not need.
- **Known architectures only.** An unknown architecture is refused, not guessed.
- NVIDIA's driver 580 is the last one for Pascal, and CUDA 12 the last toolkit.

## Documentation

[Building](docs/BUILDING.md) · [Configuration](docs/CONFIGURATION.md) · [API and clients](docs/API.md) · [Benchmarks](docs/BENCHMARKS.md) · [How it works](docs/ARCHITECTURE.md) · [Troubleshooting](docs/TROUBLESHOOTING.md)

## Licence

[MIT](LICENSE). The codebooks of the IQ formats and the layouts of all GGUF formats come from [ggml](https://github.com/ggml-org/ggml), also under MIT: see [third-party notices](THIRD_PARTY.md).
