"""T3d (Spyre): what today's ragged group pays to reach its rows, by extraction method.

One 512-row group (rows 512..1023) of a 2048-row Q/K/V body, then SDPA (1x512) and the
store back. Methods:
  index_select  today's: row gather + index_copy_ scatter (fused, as _encoder_fused_kernel)
  tile_gather   64-row tiles by subscripting a [32, 64, H, D] view with a stick-per-id index
  static_slice  q[512:1024] inside the graph (constant offset), slice store back
  sdpa_only     SDPA on an already separate [512, H, D] tensor (floor)
"""

import statistics
import sys
import time
from pathlib import Path

import torch
import torch.nn.functional as F

sys.path.insert(0, str(Path(__file__).parent))
from varlen_tile_attn import upload_tile_walk  # noqa: E402

from spyre_inference.custom_ops.utils import convert, register  # noqa: E402
from spyre_inference.v1.attention.backends.spyre_encoder_attn import (  # noqa: E402
    _encoder_fused_kernel,
    _encoder_sdpa_kernel,
    encoder_key_pad_mask,
    encoder_row_table,
)

register()
DEV, T, H, D, E = torch.device("spyre"), 2048, 12, 64, 512
S = D**-0.5


def attn(q, k, v, m):
    return _encoder_sdpa_kernel(q, k, v, m, S, 1, H, H, D)


def tile_gather(out, q, k, v, idx, m):
    i = idx[0]  # [8, 1]
    qg, kg, vg = (x.view(T // 64, 64, H, D)[i].reshape(E, H, D) for x in (q, k, v))
    return attn(qg, kg, vg, m)


def static_slice(out, q, k, v, m):
    out[E : 2 * E] = attn(q[E : 2 * E], k[E : 2 * E], v[E : 2 * E], m)
    return out


def bench(fn, iters=20):
    fn()
    torch.spyre.synchronize()
    ts = []
    for _ in range(iters):
        t = time.perf_counter_ns()
        fn()
        torch.spyre.synchronize()
        ts.append((time.perf_counter_ns() - t) / 1e6)
    return statistics.median(ts)


def main():
    gen = torch.Generator().manual_seed(0)
    q, k, v = (convert(torch.randn(T, H, D, generator=gen).half(), DEV) for _ in range(3))
    out = convert(torch.zeros(T, H, D).half(), DEV)
    m = convert(encoder_key_pad_mask(E, [E], torch.float16), DEV)
    c = dict(dynamic=False, fullgraph=True)
    res = {}
    sep = [convert(torch.randn(E, H, D, generator=gen).half(), DEV) for _ in range(3)]
    f_sdpa = torch.compile(attn, **c)
    res["sdpa_only"] = bench(lambda: f_sdpa(*sep, m))

    rows = convert(encoder_row_table(E, E, E, torch.int32), DEV)
    f_fused = torch.compile(_encoder_fused_kernel, **c)
    res["index_select"] = bench(lambda: f_fused(out, rows, q, k, v, m, S, 1, H, H, D))

    tiles = torch.arange(8, 16, dtype=torch.int32).view(1, 8, 1)
    idx, _ = upload_tile_walk(tiles, torch.zeros(1, 8, 1, 1, 1, 64).half(), DEV)
    f_tile = torch.compile(tile_gather, **c)
    try:
        res["tile_gather(no store)"] = bench(lambda: f_tile(out, q, k, v, idx, m))
    except Exception as e:  # noqa: BLE001
        print("tile_gather FAILED", type(e).__name__, str(e).splitlines()[0][:200], flush=True)

    f_slice = torch.compile(static_slice, **c)
    try:
        res["static_slice"] = bench(lambda: f_slice(out, q, k, v, m))
    except Exception as e:  # noqa: BLE001
        print("static_slice FAILED", type(e).__name__, str(e).splitlines()[0][:200], flush=True)

    base = res["sdpa_only"]
    print({k_: f"{v_ / base:.2f}x" for k_, v_ in res.items()}, "(relative to sdpa_only)")
    print("absolute ms:", {k_: round(v_, 3) for k_, v_ in res.items()}, flush=True)


if __name__ == "__main__":
    with torch.inference_mode():
        main()
