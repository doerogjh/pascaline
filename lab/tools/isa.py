#!/usr/bin/env python3
"""Which functions of a binary use instructions that a plain x86-64 CPU does not have?

Those are allowed only where the CPU was asked before: in `cpu::avx2`, in `fast` of `host::twice!`, in `exact` (which asks in `run`), and in the library functions
that are named after their instructions. usage: isa.py <binary>

`tzcnt` is `rep bsf`, which compilers write for every x86-64 CPU where the value is not zero: an old CPU ignores the `rep` and gets
the same number. It is counted apart."""
import re, subprocess, sys, collections

# everything with a VEX or EVEX prefix, SSE3 up to SSE4.2, BMI, POPCNT, LZCNT, MOVBE, AES and the like
NEW = re.compile(r"^(v[a-z0-9]+|lzcnt|popcnt|andn|bextr|bls[rim]|blsmsk|bzhi|pdep|pext|mulx|rorx|sarx|shlx|shrx|movbe|crc32\w?|"
                 r"pshufb|palignr|pmaddubsw|pabs[bwd]|psign[bwd]|ph(add|sub)\w+|pmulhrsw|h(add|sub)p[sd]|addsubp[sd]|lddqu|mov(ddup|shdup|sldup)|"
                 r"pmulld|pmuldq|pminu?[sd][bdw]?|pmaxs[bd]|pmaxu[dw]|pmins[bd]|pminu[dw]|pextr[bdq]|pinsr[bdq]|pmov[sz]x\w+|ptest|pblend\w+|blend\w+|"
                 r"round[ps][sd]|extractps|insertps|dpp[sd]|mpsadbw|packusdw|pcmpeqq|pcmpgtq|pcmp[ei]str\w|phminposuw|movntdqa|aes\w+|pclmul\w+|sha(1|256)\w+)$")
OLD = {"verr", "verw", "vmcall", "pmaxsw", "pminsw", "pmaxub", "pminub"}
OK = re.compile(r"^cpu::avx2::|^pascaline::exact::dot$|::fast$|avx2|avx512|sse4|sse42|ssse3|sha_ni|x86_64_sha|::x86::|pclmulqdq|aesni", re.I)
out = subprocess.Popen(["objdump", "-d", "--no-show-raw-insn", "-C", "-M", "intel", sys.argv[1]], stdout=subprocess.PIPE, text=True)
name, all_, tz, bad, good = "", 0, 0, collections.defaultdict(collections.Counter), collections.Counter()
for l in out.stdout:
    if m := re.match(r"^[0-9a-f]+ <(.*)>:$", l):
        name = m.group(1)
    elif m := re.match(r"^\s*[0-9a-f]+:\t(?:(?:lock|rep\w*|bnd|notrack|data16) )*(\w+)", l):
        all_ += 1
        tz += m.group(1) == "tzcnt" and not OK.search(name)
        if NEW.match(m.group(1)) and m.group(1) not in OLD:
            if OK.search(name):
                good[name] += 1
            else:
                bad[name][m.group(1)] += 1
print(f"{all_} instructions; {sum(good.values())} newer than x86-64 in {len(good)} functions behind a CPU check")
for n, c in good.most_common():
    print(f"  {c:6} {n[:110]}")
print(f"outside of those: {sum(sum(c.values()) for c in bad.values())}")
for n, c in bad.items():
    print(f"  BAD {n[:110]}: {dict(c)}")
print(f"`rep bsf` outside of those: {tz}")
# a version with flag 2 is only for weak symbols, which Rust's library does without on an older system
need = subprocess.run(["objdump", "-p", sys.argv[1]], capture_output=True, text=True).stdout
need = [(int(a), int(b), int(f, 16) & 2) for f, a, b in re.findall(r"0x[0-9a-f]+ (0x[0-9a-f]+) \d+ GLIBC_(\d+)\.(\d+)", need)]
print("needs glibc %d.%d" % max((v[:2] for v in need if not v[2]), default=(0, 0)), "and can use %d.%d" % max((v[:2] for v in need), default=(0, 0)))
sys.exit(1 if bad else 0)
