# Fetches NVIDIA's compiler library for the build into toolchain\ (315 MB, no administrator). The finished program does not need it.
# NVIDIA's own licence applies to it; the archive brings it along. Version 12.9 is the last one that compiles for Pascal.
# usage: powershell -ExecutionPolicy Bypass -File lab\get-nvrtc.ps1 [archive that is here already]
param([string]$Archive)
$ErrorActionPreference = 'Stop'
$root = Split-Path $PSScriptRoot
$name = 'cuda_nvrtc-windows-x86_64-12.9.86-archive'
$index = 'https://developer.download.nvidia.com/compute/cuda/redist'
$to = Join-Path $root 'toolchain\cuda_nvrtc'
if (Test-Path (Join-Path $to 'bin\nvrtc64_120_0.dll')) { 'toolchain\cuda_nvrtc is here already'; exit 0 }
if (Test-Path $to) { throw "$to is there, but it is not NVIDIA's library for Windows" }
$at = Join-Path $root "toolchain\get.$PID"
New-Item -ItemType Directory -Path $at | Out-Null
try {
    $zip = Join-Path $at 'a.zip'
    if ($Archive) { Copy-Item -LiteralPath $Archive $zip }
    else {
        # curl.exe and tar.exe belong to Windows since 2018
        curl.exe -fsSL -o $zip "$index/cuda_nvrtc/windows-x86_64/$name.zip"
        if ($LASTEXITCODE) { throw 'the download failed' }
    }
    # as NVIDIA publishes it in $index/redistrib_12.9.1.json
    $sum = '1aa0644fa53c8ca34cdc73db17bcc73530557bdd3f582c7bfdbd7916c8b48f65'
    if ((Get-FileHash -Algorithm SHA256 $zip).Hash -ne $sum) { throw 'the archive is damaged: its checksum is wrong' }
    # only the libraries and the licence; the rest is 1 GB for programs in C
    & "$env:SystemRoot\System32\tar.exe" -xf $zip -C $at "$name/LICENSE" "$name/bin/nvrtc64_120_0.dll" "$name/bin/nvrtc-builtins64_129.dll"
    if ($LASTEXITCODE) { throw 'the archive could not be unpacked' }
    Move-Item (Join-Path $at $name) $to
}
finally { Remove-Item -Recurse -Force $at }
'toolchain\cuda_nvrtc is ready'
