"""T3i (Spyre): two refinements of the bin-packed rectangle, mini block (QKV -> SDPA -> out-proj).

A. Adaptive bin extent: the same short-only batch in 512-row bins vs in the smallest bins
   that hold its longest request (today's rectangle ladder).
B. Bigger body: 4096 rows (8 bins of 512) vs 2048 (4 bins); per-token cost ratio.
"""

import statistics
import sys
import time
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).parent))

from spyre_inference.custom_ops.utils import convert, register  # noqa: E402
from spyre_inference.v1.attention.backends.spyre_encoder_attn import _encoder_rect_kernel  # noqa: E402

register()
DEV, HID, H = torch.device("spyre"), 768, 12
D = HID // H
S = D**-0.5
NEG = torch.finfo(torch.float16).min / 2


def pack(lens, w, e):
    free, place = [e] * w, []
    for n in sorted(lens, reverse=True):
        b = next(b for b in range(w) if free[b] >= n)
        place.append((n, b, e - free[b]))
        free[b] -= n
    m = torch.full((w, 1, e, e), NEG, dtype=torch.float16)
    for b in range(w):
        m[b, 0, :, 0] = 0  # pad rows attend key 0; real rows overwritten below
    for n, b, off in place:
        m[b, 0, off : off + n, :] = NEG
        m[b, 0, off : off + n, off : off + n] = 0
    return m


def real_rows(lens, w, e):
    """Absolute rows of each request in pack()'s order (sorted by length, descending)."""
    free, rows = [e] * w, []
    for n in sorted(lens, reverse=True):
        b = next(b for b in range(w) if free[b] >= n)
        start = b * e + (e - free[b])
        rows.extend(range(start, start + n))
        free[b] -= n
    return torch.tensor(rows)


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
    w_ = [convert(torch.randn(HID, HID, generator=gen).mul_(HID**-0.5).half(), DEV) for _ in range(4)]

    def block(x, m, w, e):
        q, k, v = ((x @ wi).view(-1, H, D) for wi in w_[:3])
        return _encoder_rect_kernel(q, k, v, m, S, w, e, H, H, D).reshape(-1, HID) @ w_[3] + x

    f = torch.compile(block, dynamic=False, fullgraph=True)
    x2 = convert(torch.randn(2048, HID, generator=gen).half(), DEV)
    x4 = convert(torch.randn(4096, HID, generator=gen).half(), DEV)

    print("A. adaptive bin extent (2048 rows):", flush=True)
    x2_cpu = x2.cpu().float()
    w_cpu = [w.cpu().float() for w in w_]

    def cpu_block(lens, w, e):
        """fp32 reference of the same block on the same packed layout."""
        q, k, v = ((x2_cpu @ wi).view(-1, H, D) for wi in w_cpu[:3])
        m = pack(lens, w, e).float()
        q, k, v = (t.view(w, e, H, D).transpose(1, 2) for t in (q, k, v))
        a = torch.nn.functional.scaled_dot_product_attention(q, k, v, attn_mask=m, scale=S)
        return a.transpose(1, 2).reshape(-1, HID) @ w_cpu[3] + x2_cpu

    for name, lens in {"28x64": [64] * 28, "16x100": [100] * 16, "12x120+8x60": [120] * 12 + [60] * 8}.items():
        res = {}
        for e in (512, 256, 128, 64):
            if max(lens) > e:
                continue
            m = convert(pack(lens, 2048 // e, e), DEV)  # built once, outside the timed loop
            t = bench(lambda: f(x2, m, 2048 // e, e))
            rows = real_rows(lens, 2048 // e, e)
            err = (f(x2, m, 2048 // e, e).cpu().float()[rows] - cpu_block(lens, 2048 // e, e)[rows]).abs().max().item()
            res[e] = (t, err)
        base = res[512][0]
        print(f"  {name:12s} " + ", ".join(
            f"bins of {e}: {t / base:.2f}x ({t:.3f} ms, err vs CPU {err:.4f})" for e, (t, err) in res.items()),
            flush=True)

    print("B. bigger body (bins of 512):", flush=True)
    m2 = convert(pack([512] * 4, 4, 512), DEV)
    m4 = convert(pack([512] * 8, 8, 512), DEV)
    t2, t4 = bench(lambda: f(x2, m2, 4, 512)), bench(lambda: f(x4, m4, 8, 512))
    print(f"  ({t2:.3f} ms vs {t4:.3f} ms) 4096 rows / 2048 rows step time: {t4 / t2:.2f}x (2.00x = linear; below = better per token)",
          flush=True)


if __name__ == "__main__":
    with torch.inference_mode():
        main()
