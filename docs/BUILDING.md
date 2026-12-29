# Building

Needed: Linux or Windows on x86-64, Rust 1.88 or newer, and NVIDIA's runtime compiler, version 12. Neither a CUDA toolkit nor `nvcc` nor a GPU is needed to build.

## Linux

```bash
git clone https://github.com/doerogjh/pascaline
cd pascaline
lab/get-nvrtc.sh
lab/release.sh
target/release/pascaline doctor
```

- `lab/get-nvrtc.sh` downloads `libnvrtc.so.12` once (114 MB, from NVIDIA, checked by SHA-256, no root). Version 12 is required: CUDA 13 cannot compile for Pascal any more. An
  installed CUDA 12 toolkit is found by itself, and `PASCALINE_NVRTC` can name the file.
- `lab/release.sh` is `cargo build --release` with instruction scheduling for Zen 2 and without local paths in the binary. A plain `cargo build --release` works too.
- `cargo test --workspace` runs the tests. Those that need a GPU, a model or recorded values say so and skip themselves.

The finished program is one file. It needs glibc 2.34 or newer (2021) and NVIDIA's driver. `lab/tools/isa.py target/release/pascaline` lists the CPU instructions it contains and
the glibc it asks for: everything beyond plain x86-64 is behind a check of the CPU.

## Windows

Windows 10 or 11, 64 bit. Install [Rust](https://rustup.rs) with its default toolchain (`x86_64-pc-windows-msvc`), and the *Desktop development with C++* part of
Visual Studio Build Tools, which `rustup-init` offers to install: Rust needs its linker. Then, in PowerShell:

```powershell
git clone https://github.com/doerogjh/pascaline
cd pascaline
powershell -ExecutionPolicy Bypass -File lab\get-nvrtc.ps1
cargo build --release --locked
target\release\pascaline.exe doctor
```

- `lab\get-nvrtc.ps1` downloads `nvrtc64_120_0.dll` once (315 MB, from NVIDIA, checked by SHA-256, no administrator). An installed CUDA 12 toolkit is found by itself, and
  `PASCALINE_NVRTC` can name the file.
- The finished program is one file, `target\release\pascaline.exe`. Copy it to any folder in your `PATH`.
- `lab/release.sh` and `lab/gpu-clocks.py` are for Linux.

What was verified: CI builds the program on Windows, runs the unit tests there, and runs `doctor` without a graphics card, which compares the CPU's kernels with a reference.
**Not** verified: a model on a real Pascal card under Windows. The GPU code is the same as on Linux, and it reaches the card through the same driver functions. A report from
`pascaline.exe doctor` with a GTX 10 is very welcome.

What differs from Linux:

- Windows itself decides what it moves to its page file; the program cannot forbid it.
- `pascaline dev hold`, which keeps a loaded model for the next start, does not exist.
- Settings are in `%APPDATA%\pascaline\config`, see [Configuration](CONFIGURATION.md).

macOS is not supported: NVIDIA has no CUDA for it.

## Driver

| driver | |
|---|---|
| 525 to 580 (Windows: 528.33 to 580) | works; 580 is the last branch that supports Pascal |
| 590 and newer | does not support Pascal cards |

After a driver update the PC has to be restarted before CUDA works again.
