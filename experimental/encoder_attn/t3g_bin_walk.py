"""T3g: custom bin-walk kernel vs bin-packed SDPA (T3f), attention only and in a mini block.

--cpu: correctness only, plain-Python tile walk, no device.
"""

import statistics
import sys
import time
from pathlib import Path

import torch
import torch.nn.functional as F

sys.path.insert(0, str(Path(__file__).parent))
from bin_walk_attn import (  # noqa: E402
    bin_walk_attn_onehot as bin_walk_attn,
    segment_onehot as segment_ids,
)
from t3f_binpacked_rect import MIXES, bin_pack, block_mask  # noqa: E402

T, HID, H, E = 2048, 768, 12, 512
D, W = HID // H, T // E
S = D**-0.5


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


def ref_err(out, qc, kc, vc, lens, place):
    err = 0.0
    for n, (b, off) in zip(lens, place):
        r = b * E + off
        ref = F.scaled_dot_product_attention(
            *(t[r : r + n].float().transpose(0, 1)[None] for t in (qc, kc, vc)), scale=S
        )[0].transpose(0, 1)
        err = max(err, (out[r : r + n].float() - ref).abs().max().item())
    return err


def main(cpu):
    gen = torch.Generator().manual_seed(0)

    def rnd(*s, std=1.0):
        return torch.randn(*s, generator=gen).mul_(std).half()

    qc, kc, vc = (rnd(T, H, D) for _ in range(3))
    if cpu:
        from spyre_testing_plugin.attn_helpers import python_for_each_tile
        from torch_spyre._inductor import wsr

        wsr.for_each_tile = python_for_each_tile
        for name, lens in MIXES.items():
            place = bin_pack(lens)
            seg = segment_ids(lens, place, W, E, torch.float32)
            for tile in (64, 128):
                out = bin_walk_attn(qc.float(), kc.float(), vc.float(), seg, S, H, H, D, tile)
                print(f"cpu {name:16s} tile={tile}: max err {ref_err(out, qc, kc, vc, lens, place):.2e}")
        return

    from spyre_inference.custom_ops.utils import convert, register
    from spyre_inference.v1.attention.backends.spyre_encoder_attn import _encoder_rect_kernel

    register()
    dev = torch.device("spyre")
    wq, wk, wv, wo = (convert(rnd(HID, HID, std=HID**-0.5), dev) for _ in range(4))
    x = convert(rnd(T, HID), dev)
    q, k, v = (convert(t, dev) for t in (qc, kc, vc))

    def proj(x):
        return ((x @ w).view(-1, H, D) for w in (wq, wk, wv))

    def sdpa_block(x, m):
        return _encoder_rect_kernel(*proj(x), m, S, W, E, H, H, D).reshape(-1, HID) @ wo + x

    def walk_block(x, seg, tile):
        return bin_walk_attn(*proj(x), seg, S, H, H, D, tile).reshape(-1, HID) @ wo + x

    c = dict(dynamic=False, fullgraph=True)
    sdpa_c, sdpa_blk = torch.compile(_encoder_rect_kernel, **c), torch.compile(sdpa_block, **c)
    walk_c, walk_blk = torch.compile(bin_walk_attn, **c), torch.compile(walk_block, **c)

    for name, lens in MIXES.items():
        place = bin_pack(lens)
        m = convert(block_mask(lens, place), dev)
        seg = convert(segment_ids(lens, place, W, E), dev)
        a0 = bench(lambda: sdpa_c(q, k, v, m, S, W, E, H, H, D))
        b0 = bench(lambda: sdpa_blk(x, m))
        row = []
        for tile in (64, 128):
            try:
                a = bench(lambda: walk_c(q, k, v, seg, S, H, H, D, tile))
                b = bench(lambda: walk_blk(x, seg, tile))
                err = ref_err(walk_c(q, k, v, seg, S, H, H, D, tile).cpu(), qc, kc, vc, lens, place)
                row.append(f"tile{tile}: attn {a / a0:.2f}x block {b / b0:.2f}x err {err:.4f}")
            except Exception as ex:  # noqa: BLE001
                row.append(f"tile{tile}: FAILED {type(ex).__name__}: {str(ex).splitlines()[0][:150]}")
        print(f"{name:16s} vs bin-packed SDPA (attn {a0:.3f} ms, block {b0:.3f} ms) | " + " | ".join(row),
              flush=True)


if __name__ == "__main__":
    with torch.inference_mode():
        main("--cpu" in sys.argv)
