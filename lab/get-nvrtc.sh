#!/bin/bash
# Fetches NVIDIA's compiler library for the build into toolchain/ (114 MB, no root). The finished program does not need it.
# NVIDIA's own licence applies to it; the archive brings it along. Version 12.9 is the last one that compiles for Pascal.
# usage: lab/get-nvrtc.sh [archive that is here already]
set -e
cd "$(dirname "$0")/.."
name=cuda_nvrtc-linux-x86_64-12.9.86-archive
index=https://developer.download.nvidia.com/compute/cuda/redist
[ -e toolchain/cuda_nvrtc/lib/libnvrtc.so.12 ] && { echo "toolchain/cuda_nvrtc is here already"; exit; }
mkdir -p toolchain
at=$(mktemp -d toolchain/get.XXXXXX)
trap 'rm -r -- "$at"' EXIT
if [ -n "$1" ]; then cp -- "$1" "$at/a.tar.xz"; else curl -fL --progress-bar -o "$at/a.tar.xz" "$index/cuda_nvrtc/linux-x86_64/$name.tar.xz"; fi
# as NVIDIA publishes it in $index/redistrib_12.9.1.json
echo "82913658363892dbc0f2638b070476234476e06e084fed60db861cb7e161a6af  $at/a.tar.xz" | sha256sum -c --quiet
tar -xJf "$at/a.tar.xz" -C "$at"
mv -- "$at/$name" toolchain/cuda_nvrtc
echo "toolchain/cuda_nvrtc is ready"
