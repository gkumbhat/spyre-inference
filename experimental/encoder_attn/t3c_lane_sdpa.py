"""T3c (Spyre): K3, SDPA over [lanes=T/64, H, 64, W] with each lane's KV window gathered.

Fixed shape per body (W = max extent, 512), any batch mix, no width limit. Compared with
today's rect SDPA (512x4) and the T3 tile walk. Mixes: uniform 4x512 and mixed 8.
"""

import statistics
import sys
import time
from pathlib import Path

import torch
import torch.nn.functional as F

sys.path.insert(0, str(Path(__file__).parent))
from varlen_tile_attn import TILE, tile_starts  # noqa: E402

from spyre_inference.custom_ops.utils import convert, register  # noqa: E402
from spyre_inference.v1.attention.backends.spyre_encoder_attn import (  # noqa: E402
    _encoder_rect_kernel,
    encoder_key_pad_mask,
)

register()
DEV, T, H, D, W = torch.device("spyre"), 2048, 12, 64, 512
NQ = T // TILE


def lane_tables(lens):
    """Per lane: W absolute KV rows of its sequence (clamped) and an additive key mask."""
    starts = tile_starts(lens)
    rows = torch.zeros(NQ, W, dtype=torch.int32)
    lane_lens = [1] * NQ
    for st, n in zip(starts, lens):
        for t in range(-(-n // TILE)):
            lane = st // TILE + t
            rows[lane] = (st + torch.arange(W).clamp(max=n - 1)).to(torch.int32)
            lane_lens[lane] = n
    for lane in range(NQ):
        if lane_lens[lane] == 1 and rows[lane].sum() == 0:
            rows[lane] = lane * TILE
    mask = encoder_key_pad_mask(W, lane_lens, torch.float16)  # [NQ, 1, 1, W]
    return rows.reshape(-1), mask


def lane_sdpa(q, k, v, rows, mask):
    qt = q.view(NQ, TILE, H, D).transpose(1, 2)
    kg = k.index_select(0, rows).view(NQ, W, H, D).transpose(1, 2)
    vg = v.index_select(0, rows).view(NQ, W, H, D).transpose(1, 2)
    o = F.scaled_dot_product_attention(qt, kg, vg, attn_mask=mask, scale=D**-0.5)
    return o.transpose(1, 2).reshape(T, H, D)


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
    cpu = [torch.randn(T, H, D, generator=gen).half() for _ in range(3)]
    q, k, v = (convert(t, DEV) for t in cpu)
    c = dict(dynamic=False, fullgraph=True)
    f = torch.compile(lane_sdpa, **c)
    rect = torch.compile(_encoder_rect_kernel, **c)
    m512 = convert(encoder_key_pad_mask(512, [512] * 4, torch.float16), DEV)
    base = bench(lambda: rect(q, k, v, m512, D**-0.5, 4, 512, H, H, D))
    print(f"rect 512x4: 1.00x ({base:.3f} ms)", flush=True)
    for name, lens in {"4x512": [512] * 4, "mixed8": [480, 350, 200, 120, 90, 60, 40, 30]}.items():
        rows_cpu, mask_cpu = lane_tables(lens)
        rows, mask = convert(rows_cpu, DEV), convert(mask_cpu, DEV)
        t = bench(lambda: f(q, k, v, rows, mask))
        out = f(q, k, v, rows, mask).cpu().float()
        qc, kc, vc = (x.float() for x in cpu)
        err = 0.0
        for st, n in zip(tile_starts(lens), lens):
            ref = F.scaled_dot_product_attention(
                qc[st : st + n].transpose(0, 1)[None],
                kc[st : st + n].transpose(0, 1)[None],
                vc[st : st + n].transpose(0, 1)[None],
            )[0].transpose(0, 1)
            err = max(err, (out[st : st + n] - ref).abs().max().item())
        print(f"lane_sdpa {name}: {t / base:.2f}x of rect ({t:.3f} ms), max err {err:.4f}", flush=True)


if __name__ == "__main__":
    with torch.inference_mode():
        main()
