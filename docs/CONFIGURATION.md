# Configuration

Everything has a default. Settings live in `~/.config/pascaline/config` (or `$XDG_CONFIG_HOME/pascaline/config`), on Windows in
`%APPDATA%\pascaline\config`, or in the file named by `PASCALINE_CONFIG`: one `key = value` per line:

| key | meaning |
|---|---|
| `models = DIR` | where to look for `.gguf` files; may be repeated. Default: `~/models`, `~/.local/share/pascaline/models` (Windows: `%LOCALAPPDATA%\pascaline\models`), and the folders of LM Studio and Hugging Face |
| `cpu_isa = auto` | code for the CPU's share: `auto`, `avx2`, or `baseline` for any x86-64 CPU. Also `--cpu-isa` and `PASCALINE_CPU_ISA` |
| `cpus = 2,3` | CPUs of the worker threads. Also `PASCALINE_CPUS` |
| `max_memory_offset = MHZ` | refuse to run while the GPU's memory clock offset is higher; only for a card with bad memory, see [Troubleshooting](TROUBLESHOOTING.md) |
| `memory_offset_command = ...` | what the message then tells to do |

## Options of `serve`

| option | meaning |
|---|---|
| `--web` | also the page in the browser; the model may then be left out |
| `--plain` | log lines instead of the live screen; this is automatic when the output is not a terminal |
| `--port N` | another port than 8080 |
| `--ctx N` | context length. Default: 32768 for Qwen, 65536 for the others |
| `--turbo` | faster, slightly less exact, for models with experts in RAM |
| `--thoughts N` | most tokens of reasoning when a client sets no budget |
| `--expert-vram MIB` | limit the experts' share of VRAM |
| `--models DIR` | where to look for models, instead of the settings |
| `--debug DIR` | keep every request, the prompt made of it and the answer; keys are left out |

`chat` takes the same `--port`, `--ctx`, `--models` and `--turbo`. `claude` and `chat` find a server at another port than 8080 with `--port N`.

`NO_COLOR=1` turns the colors of the live screen and of `chat` off.

## CPU threads

Reading experts from RAM is limited by the memory, not by the number of cores, so more threads do not always help. The program uses no worker with one core, one with
two or three cores, and more from four cores on, never all of them. It respects `taskset`, container limits and the slower cores of hybrid CPUs.

## Memory

`pascaline models NAME` shows where a model would go before anything is loaded: weights, experts, context and what stays free, in VRAM and in RAM. If it does not fit,
a smaller `--ctx` or closing other programs helps; the message says how much is missing.
