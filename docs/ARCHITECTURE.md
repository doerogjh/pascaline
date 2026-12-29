# How Pascaline works

Pascaline is a Rust program with its own CUDA kernels. It does not wrap another engine: the GGUF reader, the tokenizers, the kernels, the memory planner,
the scheduler and the server are all in this repository.

```
crates/
  gguf      GGUF reader, block formats with reference decoders, tokenizers
  cuda      thin bindings to the driver (CUDA and NVML), loaded at run time
  kernels   the GPU kernels (*.cu), compiled for sm_61 while building, and the matching weight layouts
  cpu       the CPU's kernels, twice: AVX2+FMA and plain x86-64
  memory    limits for RAM and VRAM, placement of experts
  host      settings, CPU detection, choice of cores, and all that differs between Linux and Windows
  engine    the models: loading, caches, guesses, movement of experts
  server    OpenAI and Anthropic API, the web page, monitoring
  cli       the commands, `doctor`, benchmarks and checks
```

## Why Pascal needs its own kernels

Kernels written for newer cards spend their time badly on a GTX 10. Measured on a GTX 1080 Ti:

| operation | speed | consequence |
|---|---|---|
| products of four int8 pairs (`dp4a`) | 6.7 T/s, that is 27 T multiplications | the base of all matrix kernels |
| 32-bit integer multiply-add | 3 times slower than `fma` | kept out of the inner loops |
| conversions between int and float | 4 times slower than `fma` | done once for many values |
| starting a kernel | 1.6 µs to queue, 5.5 µs there and back | neighbouring operations are fused |

There is no L1 cache for ordinary loads, so threads that read different parts of a block cause one memory transaction each.

## Weights are rearranged, not converted

While loading, the bits of every matrix are regrouped into tiles of 128-byte rows, so that a warp reads whole lines. This changes no value: a test compares every format
bit by bit. One kind of weights is converted: experts of the prediction layer in Q8_0 or Q4_K are stored as Q3_K. Its guesses are checked
anyway, and the room serves the other layers. Supported block formats: Q8_0, Q6_K, Q5_K, Q5_0, Q4_K, Q4_0, Q3_K, Q2_K, Q2_0, IQ4_NL, IQ4_XS, IQ3_S, IQ3_XXS, IQ2_S, IQ2_XS, IQ2_XXS, IQ1_S, IQ1_M, and F16, BF16, F32.

## Mixture-of-experts models larger than VRAM

A model such as Qwen3.6 35B-A3B needs only a few experts per token, but another selection every time.

1. **Placement.** A usage profile is kept for every model. The experts that are used most per byte go to VRAM, the others to RAM. No expert is read from disk while
   generating. Two other things can be: the n-gram table of Qwen4, which is larger than RAM and is meant to stay on an SSD, and, when RAM is short, the embeddings of
   tokens in rarely used scripts.
2. **Misses.** An expert that is not in VRAM is computed by the CPU at the same time as the GPU computes the rest. Both follow the same formulas; the sums can differ in their last bits, because they are
   added in another order.
3. **Exchange.** Between tokens, experts that the conversation keeps asking for move to VRAM in place of idle ones.
4. **Long prompts.** While a prompt is read in large batches, missing experts visit VRAM for one batch instead.

Dense models that are larger than VRAM are cut inside their feed-forward layers: the CPU computes some of the hidden units while the GPU computes the others.

## Guesses

- **Prediction layer.** If the file has one (MTP), up to three tokens are guessed ahead and checked in one step.
- **Repeated text.** If the last words occurred before in the conversation, what followed them is tried, up to seven tokens. This helps when code is quoted or changed.

A wrong guess is undone. Guessing changes the speed, never the choice of a token beyond the last bits of a sum.

`--turbo` goes further: experts in RAM whose weight is below 10% are left out, and the others are added one layer later. It is faster and slightly less exact, so it is
off unless asked for.

## Conversations

The state of a conversation is kept and continued: a follow-up reads only what is new. Hybrid models cannot rewind their recurrent state, so copies are taken at the ends
of messages. Two requests are answered at a time, by turns; the state of the other one waits in RAM, or in VRAM if RAM is short.

## Limits that keep the PC usable

- At least 2 GiB of RAM stay available, or the model is refused with an explanation.
- The process is not allowed to swap (a systemd user scope with `MemorySwapMax=0`, where systemd is
  present). Without systemd, in a container or on Windows it cannot forbid that; on Linux it then says so at the start.
- At most 128 MiB of RAM are pinned for the GPU.
- Every kernel ends within milliseconds, so the same card can draw the desktop. If the GPU does not answer in time, the program stops.
- The server listens on 127.0.0.1 only and refuses requests from other web pages.

## Checks

| command | what it compares |
|---|---|
| `cargo test` | formats, tokenizers, templates, grammar, API parsing, CPU kernels |
| `pascaline dev kernel-check`, `kernel-check net` | every GPU kernel and format against an FP32 reference |
| `pascaline dev parity` | logits against recorded values of llama.cpp |
| `pascaline dev exact` | logits against the same sums without any rounding |
| `pascaline dev history-check` | continued conversations against reading them again |
| `lab/api-check.py`, `lab/families-check.py` | a running server: streaming, tools, JSON, grammar, reasoning, two requests at once |
