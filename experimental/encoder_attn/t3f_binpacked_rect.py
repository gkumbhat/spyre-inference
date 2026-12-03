"""T3f (Spyre): bin-packed rectangle. Several requests share one 512-row lane; a
block-diagonal [W, 1, E, E] mask keeps them apart. One SDPA shape for every mix.

Compared, attention only and in a QKV -> attn -> out-proj mini block, vs today's rect
(key-pad mask [W, 1, 1, E]). Correctness vs per-request CPU SDPA.
"""

import statistics
import time

import torch
import torch.nn.functional as F

from spyre_inference.custom_ops.utils import convert, register
from spyre_inference.v1.attention.backends.spyre_encoder_attn import (
    _encoder_rect_kernel,
    encoder_key_pad_mask,
)

register()
DEV, T, HID, H, E = torch.device("spyre"), 2048, 768, 12, 512
D, W = HID // H, T // E
S = D**-0.5
MIXES = {
    "4x512": [512] * 4,
    "1x500 + 20x60": [500] + [60] * 20,
    "mixed 8": [480, 350, 200, 120, 90, 60, 40, 30],
    "28x64": [64] * 28,
}


def bin_pack(lens):
    """First-fit decreasing into W bins of E rows. Returns (bin, offset) per request."""
    free, place = [E] * W, [None] * len(lens)
    for i in sorted(range(len(lens)), key=lambda i: -lens[i]):
        b = next(b for b in range(W) if free[b] >= lens[i])
        place[i] = (b, E - free[b])
        free[b] -= lens[i]
    return place


def block_mask(lens, place):
    neg = torch.finfo(torch.float16).min / 2
    m = torch.full((W, 1, E, E), neg, dtype=torch.float16)
    for n, (b, off) in zip(lens, place):
        m[b, 0, off : off + n, off : off + n] = 0
    for b in range(W):  # pad rows: attend key 0 so no softmax row is all-masked
        used = torch.zeros(E, dtype=torch.bool)
        for n, (bb, off) in zip(lens, place):
            if bb == b:
                used[off : off + n] = True
        m[b, 0, ~used, 0] = 0
    return m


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

    def rnd(*s, std=1.0):
        return torch.randn(*s, generator=gen).mul_(std).half()

    wq, wk, wv, wo = (convert(rnd(HID, HID, std=HID**-0.5), DEV) for _ in range(4))
    x = convert(rnd(T, HID), DEV)
    qc, kc, vc = (rnd(T, H, D) for _ in range(3))
    q, k, v = (convert(t, DEV) for t in (qc, kc, vc))

    def block(x, m):
        qq, kk, vv = ((x @ w).view(-1, H, D) for w in (wq, wk, wv))
        a = _encoder_rect_kernel(qq, kk, vv, m, S, W, E, H, H, D)
        return a.reshape(-1, HID) @ wo + x

    c = dict(dynamic=False, fullgraph=True)
    attn_c, block_c = torch.compile(_encoder_rect_kernel, **c), torch.compile(block, **c)

    keypad = convert(encoder_key_pad_mask(E, [E] * W, torch.float16), DEV)
    base_a = bench(lambda: attn_c(q, k, v, keypad, S, W, E, H, H, D))
    base_b = bench(lambda: block_c(x, keypad))
    print(f"rect key-pad mask: attention 1.00x ({base_a:.3f} ms), block 1.00x ({base_b:.3f} ms)")

    for name, lens in MIXES.items():
        place = bin_pack(lens)
        m = convert(block_mask(lens, place), DEV)
        ta = bench(lambda: attn_c(q, k, v, m, S, W, E, H, H, D))
        tb = bench(lambda: block_c(x, m))
        out = attn_c(q, k, v, m, S, W, E, H, H, D).cpu().float()
        err = 0.0
        for n, (b, off) in zip(lens, place):
            r = b * E + off
            ref = F.scaled_dot_product_attention(
                *(t[r : r + n].float().transpose(0, 1)[None] for t in (qc, kc, vc)), scale=S
            )[0].transpose(0, 1)
            err = max(err, (out[r : r + n] - ref).abs().max().item())
        print(f"bin-packed {name:16s} ({len(lens)} reqs, {sum(lens)} tok): attention "
              f"{ta / base_a:.2f}x  block {tb / base_b:.2f}x  max err {err:.4f}", flush=True)


if __name__ == "__main__":
    with torch.inference_mode():
        main()
