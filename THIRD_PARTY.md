# Third-party notices

## ggml

The codebooks of the IQ formats in `crates/gguf` and `crates/kernels`, the recorded test values in `crates/gguf/testdata` and the layouts of all GGUF formats come from [ggml](https://github.com/ggml-org/ggml).

```
MIT License

Copyright (c) 2023-2026 The ggml authors

Permission is hereby granted, free of charge, to any person obtaining a copy
of this software and associated documentation files (the "Software"), to deal
in the Software without restriction, including without limitation the rights
to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
copies of the Software, and to permit persons to whom the Software is
furnished to do so, subject to the following conditions:

The above copyright notice and this permission notice shall be included in all
copies or substantial portions of the Software.

THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
SOFTWARE.
```

## NVIDIA NVRTC

`lab/get-nvrtc.sh` and `lab/get-nvrtc.ps1` download NVIDIA's runtime compiler from NVIDIA. It is not part of this repository, is used only while building, and is covered by NVIDIA's own licence, which is in the downloaded archive.

## Rust crates

The crates in `Cargo.lock` are fetched from crates.io while building and are not part of this repository. A finished program contains these:

| crate | licence |
|---|---|
| `minijinja`, `minijinja-contrib` | Apache-2.0 |
| `equivalent`, `hashbrown`, `indexmap`, `itoa`, `libc` (Linux only), `serde`, `serde_core`, `serde_json` | MIT or Apache-2.0 |
| `memchr` | MIT or Unlicense |
| `zmij` | MIT |
| `foldhash` | Zlib |
| `unicode-properties` | MIT or Apache-2.0, and Unicode-3.0 |

`proc-macro2`, `quote`, `serde_derive`, `syn` (MIT or Apache-2.0) and `unicode-ident` (MIT or Apache-2.0, and Unicode-3.0) are used only while building.
`cargo tree --target all --format "{p} {l}"` prints the current list.
