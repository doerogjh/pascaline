#!/bin/bash
# Builds the binary for every x86-64 CPU. A plain `cargo build --release` gives the same program; the flags here only
#   - order the instructions as Zen 2 likes them (some CPU kernels gain 3 to 9%); that adds none that x86-64 does not have. Stable Rust
#     has no switch for it, therefore RUSTC_BOOTSTRAP,
#   - keep the paths of this PC out of the binary.
# usage: lab/release.sh [target directory]
cd "$(dirname "$0")/.." || exit 1
export CARGO_TARGET_DIR="${1:-${CARGO_TARGET_DIR:-$PWD/target}}" RUSTC_BOOTSTRAP=1
export RUSTFLAGS="-Z tune-cpu=znver2 --remap-path-prefix=$PWD=pascaline --remap-path-prefix=${CARGO_HOME:-$HOME/.cargo}=cargo --remap-path-prefix=$(rustc --print sysroot)=rust"
cargo build --release "${@:2}"
