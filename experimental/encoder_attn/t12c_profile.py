"""T12c (Spyre, profiler build): device traces of T12's variants, to see where the time goes.

Needs torch-spyre built with USE_SPYRE_PROFILER=1. The project's [tool.uv.extra-build-variables]
sets 0 and applies even to `uv pip install` run inside the repo, so build with --no-config:

    cp -r ~/.cache/uv/git-v1/checkouts/<id>/<rev> /tmp/ts-prof && rm -rf /tmp/ts-prof/build
    cd /tmp && USE_SPYRE_PROFILER=1 LIBAIUPTI_INSTALL_DIR=/opt/ibm/spyre/runtime uv pip install \
        --no-config --python <repo>/.venv/bin/python --no-deps --no-build-isolation --reinstall /tmp/ts-prof

Check `readelf -d .../torch_spyre/_C.so | grep aiupti`. A plain `uv sync` restores the pinned wheel.
Analyze with t12c_analyze.py. Each variant
is warmed, then 5 calls run under torch.profiler (CPU + PrivateUse1). Writes one Chrome trace
per variant/rows to argv[1] (default /tmp/t12c) and prints the device-op table.
"""

import sys
from pathlib import Path

import torch

sys.argv = [sys.argv[0], "C", "2048", "512", *sys.argv[1:]]
OUT = Path(sys.argv[4] if len(sys.argv) > 4 else "/tmp/t12c")
sys.path.insert(0, str(Path(__file__).parent))

from torch.fx.experimental import _config as fx_config  # noqa: E402
from torch.profiler import ProfilerActivity, profile  # noqa: E402

import t12b_split_dyn_loops as dl  # noqa: E402
from spyre_inference.custom_ops.utils import convert  # noqa: E402
from spyre_inference.v1.attention.backends.spyre_encoder_attn import (  # noqa: E402
    _encoder_rect_kernel,
    encoder_key_pad_mask,
)

HID, H, D, E, N, S, DEV = dl.HID, dl.H, dl.D, dl.E, dl.N, dl.S, dl.DEV


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    gen = torch.Generator().manual_seed(0)
    w_cpu = [torch.randn(HID, HID, generator=gen).mul_(HID**-0.5).half() for _ in range(4)]
    w = [convert(t, DEV) for t in w_cpu]
    x_cpu = torch.randn(2048, HID, generator=gen).half()

    def s_proj(x):
        return tuple((x @ wi).view(-1, H, D) for wi in w[:3])

    def s_attn(q, k, v, m):
        return _encoder_rect_kernel(q, k, v, m, S, q.shape[0] // E, E, H, H, D)

    def s_post(a, x):
        return a.reshape(-1, HID) @ w[3] + x

    def s_fused(x, m):
        return s_post(s_attn(*s_proj(x), m), x)

    c = dict(dynamic=False, fullgraph=True)
    fused_c, proj_c, attn_c, post_c = (torch.compile(f, **c) for f in (s_fused, s_proj, s_attn, s_post))
    proj_d, attn_d, post_d, fused_d, walk_d = (
        torch.compile(f, **c) for f in (dl.proj, dl.attn, dl.post, dl.fused, dl.walk_attn))

    def setup(name, r):
        keypad = encoder_key_pad_mask(E, [N] * (r // E), torch.float16)
        if name in ("A", "B"):
            x, m = convert(x_cpu[:r], DEV), convert(keypad, DEV)
            if name == "A":
                return lambda: fused_c(x, m)
            return lambda: post_c(attn_c(*proj_c(x), m), x)
        x = dl.dyn_upload(x_cpu[:r], dl.BODY)
        m = dl.dyn_upload(keypad.reshape(r // 64, 64), dl.MASK)
        if name == "A-dyn":
            return lambda: fused_d(x, m, *w)
        if name == "C":
            return lambda: post_d(attn_d(*proj_d(x, *w[:3]), m), x, w[3])
        return lambda: post_d(walk_d(*proj_d(x, *w[:3]), m), x, w[3])

    for r in (2048, 1024):
        for name in ("A", "B", "A-dyn", "C", "D"):
            with fx_config.patch(backed_size_oblivious=name not in ("A", "B")):
                fn = setup(name, r)
                for _ in range(3):
                    fn()
                torch.spyre.synchronize()
                with profile(activities=[ProfilerActivity.CPU, ProfilerActivity.PrivateUse1]) as prof:
                    for _ in range(5):
                        fn()
                        torch.spyre.synchronize()
            path = OUT / f"{name}_{r}.json"
            prof.export_chrome_trace(str(path))
            print(f"=== {name} rows={r}: {path}", flush=True)
            print(prof.key_averages().table(sort_by="device_time_total", row_limit=12), flush=True)


if __name__ == "__main__":
    with torch.inference_mode():
        main()
