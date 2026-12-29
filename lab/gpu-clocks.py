#!/usr/bin/python3 -I
"""Lowers the GPU clocks below the factory tuning. Never raises them. A reboot restores the factory values.
usage: gpu-clocks.py                  show the current offsets and clocks
       sudo gpu-clocks.py CORE MEM    offsets in MHz, zero or negative, for example -200 -400
       sudo gpu-clocks.py reset       back to the factory values
       sudo gpu-clocks.py serve MIN   for MIN minutes (at most 30) applies the offsets that the measuring script
                                      asks for, zero or negative only, then restores what was set before.
                                      Ctrl+C ends it earlier and restores too."""
import ctypes as C
import os
import sys
import time

nvml = C.CDLL("libnvidia-ml.so.1")
nvml.nvmlErrorString.restype = C.c_char_p


def call(name, *args):
    rc = getattr(nvml, name)(*args)
    if rc:
        sys.exit(f"{name}: {nvml.nvmlErrorString(rc).decode()}")


def value(name, *args):
    v = C.c_int()
    call(name, gpu, *args, C.byref(v))
    return v.value


call("nvmlInit_v2")
gpu = C.c_void_p()
call("nvmlDeviceGetHandleByIndex_v2", 0, C.byref(gpu))


def limits():
    out = []
    for name in "Gpc", "Mem":
        low, high = C.c_int(), C.c_int()
        call(f"nvmlDeviceGet{name}ClkMinMaxVfOffset", gpu, C.byref(low), C.byref(high))
        out.append(low.value)
    return out


def apply(core, mem):
    for v, low in zip((core, mem), limits()):
        if not low <= v <= 0:
            raise ValueError(f"offsets must be between {low} and 0, got {v}")
    call("nvmlDeviceSetGpcClkVfOffset", gpu, core)
    call("nvmlDeviceSetMemClkVfOffset", gpu, mem)


def offsets():
    return value("nvmlDeviceGetGpcClkVfOffset"), value("nvmlDeviceGetMemClkVfOffset")


def show():
    print("offsets: core %d MHz, memory %d MHz" % offsets())
    print("now:     core %d MHz, memory %d MHz" % (value("nvmlDeviceGetClockInfo", 1), value("nvmlDeviceGetClockInfo", 2)), flush=True)


def serve(minutes):
    uid = os.environ.get("SUDO_UID")
    if os.geteuid() or not uid:
        sys.exit("start this with sudo")
    wish, before = f"/run/user/{int(uid)}/pascaline-clocks", offsets()
    end = time.monotonic() + 60 * min(minutes, 30)
    print(f"waiting for requests in {wish}, {min(minutes, 30)} minutes; Ctrl+C stops", flush=True)
    try:
        while time.monotonic() < end:
            try:
                with open(wish) as f:
                    core, mem = map(int, f.read(32).split())
                if (core, mem) != offsets():
                    apply(core, mem)
                    print(time.strftime("%H:%M:%S"), f"core {core}, memory {mem}", flush=True)
            except (OSError, ValueError):
                pass
            time.sleep(0.5)
    except KeyboardInterrupt:
        pass
    apply(*before)
    print("restored", flush=True)


args = sys.argv[1:]
try:
    if args[:1] == ["serve"]:
        serve(int(args[1]) if len(args) > 1 else 15)
    elif args:
        apply(*((0, 0) if args == ["reset"] else map(int, args)))
except (ValueError, TypeError) as e:
    sys.exit(f"{e}\n\n{__doc__}")
show()
