# Benchmarks

Measured on a GTX 1080 Ti under Linux, with a desktop running.

![Benchmarks](../assets/benchmarks.png)

## Pascaline and Strata

[Strata](https://github.com/Niko1221/Strata) is a general engine for many GPUs with a focus on models that are larger than VRAM. Both engines ran the same file on the same PC, one right after the
other, with the same programs open.

| | |
|---|---|
| Model | a fine-tune of Qwen4 35B-A3B, GSQ-RCO IQ3_XXS, 14.5 GiB: larger than VRAM |
| Test | Strata's own quick suite (`tools/strata_bench.py`): medians of 3 runs, temperature 0, no reasoning. The numbers are from each engine's last complete pass: the second of two for Pascaline, the third of three for Strata, which was also Strata's fastest. The first one warms up. The requests also ask for the token counts, so that prompts have the same length |
| Settings | context of 32768 tokens for both. Pascaline: defaults. Strata 0.1.77: the configuration that its installer wrote for this hardware, in which the prediction layer is off, and without vision |
| Memory | both leave 2 GiB of RAM free and hold every expert in VRAM or RAM. For Strata this needs `STRATA_RESIDENT_HEADROOM_GIB=2`: its default leaves more RAM free, a part of the experts then has no place in RAM and is read from the disk again and again, and the disk decides the speed (4 to 11 tok/s in the short chats, not used below) |
| Storage | the model on a hard disk, its n-gram table on an SSD |
| Speeds | measured by the client in the same way for both: tokens read per second until the first token, and tokens after the first per second |

| | Pascaline 1.0.0 | Strata 0.1.77 | Pascaline is faster by |
|---|---|---|---|
| Short chat, answer | **79.7** (69.2 to 91.7) tok/s | 44.2 (42.6 to 46.1) tok/s | 1.8× |
| Agent session with tools, answer | 119.3 (87.1 to 123.9) tok/s | 116.4 (49.0 to 122.2) tok/s | equal |
| Prompt of 4K tokens, reading | **754** (741 to 776) tok/s | 694 (314 to 696) tok/s | 1.1× |
| Prompt of 16K tokens, reading | **797** (790 to 800) tok/s | 745 (734 to 746) tok/s | 1.1× |
| First token, short chat | **0.27** (0.24 to 0.29) s | 0.53 (0.49 to 0.59) s | 2.0× |
| First token, agent turn | **2.53** (2.19 to 2.59) s | 3.01 (2.63 to 4.18) s | 1.2× |
| First token after 4K tokens | **5.31** (5.16 to 5.41) s | 5.79 (5.78 to 12.82) s | 1.1× |
| First token after 16K tokens | **20.1** (20.1 to 20.3) s | 21.6 (21.5 to 21.9) s | 1.1× |
| Agent session, prompt tokens that were not read again | 71% | 71% | |

Medians, with the lowest and the highest value in brackets.

- **Short chats** show the largest difference. Pascaline uses the prediction layer of the model, which Strata's configuration for this hardware leaves out to have more VRAM for experts.
- **Agent sessions** write at the same speed: tool calls repeat much of what was said before, and both engines guess repeated text. Both also read only what is new in every turn.
- **Reading** differs by about a tenth, not much more than the noise of a desktop PC. In an earlier run on the same day Pascaline read 815 and 862 tok/s and wrote 90 tok/s in the short chats.
- **Disk:** in the short chats neither engine read experts from a file. While it read the long prompts, Strata took up to 0.6 GB of experts per prompt from the model file. The system had nearly all of it in its
  file cache, except for the first 4K prompt of each pass: that is its slow value of 12.8 s, and the medians do not depend on it.
- Strata supports many more GPUs, several GPUs at once, and images. Pascaline does one thing: text on Pascal cards.

## Other models

Pascaline only; Strata was not measured with these files. Prompt of 2048 tokens, answers of 64 to 96 tokens, without guesses.

| model | file | prompt, tok/s | answer, tok/s | where the weights are |
|---|---|---|---|---|
| Llama 3.2 3B | Q4_K_M | 1745 | 95 | VRAM |
| Llama 3.1 8B | Q4_K_M | 871 | 49 | VRAM |
| Muse Glimmer 1.5 30B | IQ3_XXS | 207 | 22 | 0.3 GiB in RAM |
| Ministral 3 3B | Q4_K_M | 1550 | 93 | VRAM |
| Ministral 3 14B | Q4_K_M | 587 | 33 | VRAM |
| Muse 12B | Q4_K_M | 655 | 35 | VRAM |
| Devstral Small 2 24B | Q3_K_M | 313 | 11 | 3.8 GiB in RAM |
| Gemma 4 E4B | Q4_0 | 2816 | 72 | VRAM |
| Gemma 4 12B | Q4_0 | 657 | 33 | VRAM |
| Gemma 4 26B-A4B | Q4_0 | 568 | 59 | 6.6 GiB of experts in RAM |
| DeepSeek R1 Distill 1.5B | Q8_0 | 3225 | 120 | VRAM |
| DeepSeek R1 0528 8B | Q4_K_M | 841 | 47 | VRAM |
| DeepSeek Coder V2 Lite 16B | Q6_K | 557 | 45 | 5.6 GiB of experts in RAM |
| Nemotron Nano 9B v2 | Q4_K_M | 874 | 39 | VRAM |
| Dory 2.0 4B | Q4_K_M | 666 | 35 | VRAM, 124 layers per token |
| Cascade 3 30B-A3B | Q2_0 | 462 | 48 | 8.0 GiB of experts in RAM |

Qwen, answers of 200 tokens, with the guesses that are on by default:

| model | file | prompt, tok/s | answer, tok/s |
|---|---|---|---|
| Qwen3.5 9B | Q4_K_M | 546 | 81 |
| Qwen3.6 35B-A3B | IQ2_XS, without a prediction layer | 1236 | 96 |
| Qwen4 35B-A3B | IQ3_XXS | 702 | 94, median of 8 prompts |

Mixtral has not been measured.

## Measure it yourself

```bash
pascaline bench <model>                          # prompt, first token and answer
pascaline bench <model> --prompt 2048 --gen 128
pascaline dev mix <model>                        # varied prompts that the engine has not seen
```

`bench` prints medians of three runs, VRAM and RAM, and whether anything was read from a disk. Other programs on the PC move the numbers by up to 10%, and models with experts in RAM become
faster during their first answers, while the engine learns which experts they need.
