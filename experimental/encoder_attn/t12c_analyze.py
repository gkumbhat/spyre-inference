"""Summarize T12c traces: per-call device time by kernel, memcpy/memset, device idle inside a call."""

import collections
import json
import sys
from pathlib import Path

DIR = Path(sys.argv[1] if len(sys.argv) > 1 else "/tmp/t12c")
CALLS = 5
for rows in (2048, 1024):
    for name in ("A", "B", "A-dyn", "C", "D"):
        ev = json.load(open(DIR / f"{name}_{rows}.json"))["traceEvents"]
        dev = sorted((e for e in ev if e.get("ph") == "X" and e.get("cat") in ("kernel", "gpu_memcpy", "gpu_memset")),
                     key=lambda e: e["ts"])
        per = collections.defaultdict(float)
        for e in dev:
            key = e["name"].split("#")[0]
            key = key.replace("spyre_kernel_v1_", "")[:60] if e["cat"] == "kernel" else e["cat"] + ":" + e["name"][:30]
            per[key] += e["dur"] / CALLS
        kern = [e for e in dev if e["cat"] == "kernel"]
        busy = sum(e["dur"] for e in dev) / CALLS
        print(f"{name:5s} rows={rows}: device busy {busy / 1e3:.3f} ms/call, kernels/call {len(kern) / CALLS:.0f}")
        for k, v in sorted(per.items(), key=lambda kv: -kv[1]):
            print(f"    {v / 1e3:7.3f} ms  {k}")

print("\nper call: device span (first device op start -> last end), idle gaps between kernels, host ops")
HOST = ("launch_jobplan", "aiuSubmitDMA", "aiuSubmitToHardware", "Torch-Compiled Region", "aiuFetchResponseBlocks")
for rows in (2048, 1024):
    for name in ("A", "B", "A-dyn", "C", "D"):
        ev = json.load(open(DIR / f"{name}_{rows}.json"))["traceEvents"]
        kern = sorted((e for e in ev if e.get("ph") == "X" and e.get("cat") == "kernel"), key=lambda e: e["ts"])
        k = len(kern) // CALLS
        gaps = [kern[i + 1]["ts"] - (kern[i]["ts"] + kern[i]["dur"]) for i in range(len(kern) - 1) if (i + 1) % k]
        host = collections.defaultdict(float)
        for e in ev:
            if e.get("ph") == "X" and e.get("cat") in ("cpu_op", "privateuse1_runtime", "user_annotation"):
                for h in HOST:
                    if e["name"].startswith(h):
                        host[h] += e["dur"] / CALLS
        gap = sum(gaps) / CALLS
        print(f"{name:5s} rows={rows}: kernel gaps {gap / 1e3:.3f} ms/call | "
              + ", ".join(f"{h} {v / 1e3:.3f}" for h, v in host.items()))
