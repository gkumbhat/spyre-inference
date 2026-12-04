"""T19 (Spyre): our own loop-free encoder SDPA vs torch-spyre's planner SDPA.

torch-spyre's SDPA is plain ops when its planner picks no tiling (granite, 12 heads), and an
online-softmax for_each_tile loop over KV when it does (16 heads at (512, 4), the #1741 case).
Inputs as in the runner: one projection output [W*E, H*64] viewed head-major, block mask.

  sdpa      F.scaled_dot_product_attention (planner)
  manual    scores = q k^T + mask; amax; exp; sum; @v; divide (no loop, whole KV)
  sdpa_hc2  sdpa on 2 static head halves, cat (#1741 inside attention)
  manual_hc2 manual on 2 static head halves, cat
"""

import statistics
import sys
import time

import torch
import torch.nn.functional as F
import torch_spyre  # noqa: F401

NEG = torch.finfo(torch.float16).min / 2


def heads(x, W, E, H):
    return x.view(W, E, H, 64).transpose(1, 2)


def manual(q, k, v, mask):
    s = torch.matmul(q * 0.125, k.transpose(-1, -2).contiguous()) + mask
    e = torch.exp(s - torch.amax(s, dim=-1).unsqueeze(-1)).contiguous()
    return torch.matmul(e, v) / e.sum(dim=-1).unsqueeze(-1)


def sdpa(q, k, v, mask):
    return F.scaled_dot_product_attention(q, k, v, attn_mask=mask)


def halves(fn):
    def run(q, k, v, mask):
        h = q.shape[1] // 2
        return torch.cat([fn(q[:, :h], k[:, :h], v[:, :h], mask), fn(q[:, h:], k[:, h:], v[:, h:], mask)], dim=1)
    return run


def make(fn, W, E, H):
    def g(xq, xk, xv, mask):
        out = fn(heads(xq, W, E, H), heads(xk, W, E, H), heads(xv, W, E, H), mask)
        return out.transpose(1, 2).reshape(W * E, H * 64)
    return torch.compile(g, dynamic=False)


def block_mask(W, E, lens_per_lane):
    m = torch.full((W, 1, E, E), NEG)
    for w, lens in enumerate(lens_per_lane):
        off = 0
        for n in lens:
            m[w, 0, off:off + n, off:off + n] = 0
            off += n
        m[w, 0, off:, off:] = 0
    return m.half()


VARIANTS = {"sdpa": sdpa, "manual": manual, "sdpa_hc2": halves(sdpa), "manual_hc2": halves(manual)}

for H in [int(h) for h in (sys.argv[1:] or ["12", "16"])]:
    for W, E, lanes in ((4, 512, [[480, 30], [350, 120, 40], [200, 90, 60], []]), (8, 256, [[200, 50]] * 8)):
        torch.manual_seed(0)
        xs = [torch.randn(W * E, H * 64, dtype=torch.float16) for _ in range(3)]
        mask = block_mask(W, E, lanes)
        ref = make(manual, W, E, H).__wrapped__ if False else None
        q, k, v = (heads(x.float(), W, E, H) for x in xs)
        ref = F.scaled_dot_product_attention(q, k, v, attn_mask=mask.float()).transpose(1, 2).reshape(W * E, H * 64)
        dev = [x.to("spyre") for x in xs] + [mask.to("spyre")]
        res = {}
        for name, fn in VARIANTS.items():
            try:
                f = make(fn, W, E, H)
                out = f(*dev).cpu().float()
                err = (out - ref).abs().max().item()
                ts = []
                for _ in range(40):
                    t = time.perf_counter()
                    f(*dev)
                    torch.spyre.synchronize()
                    ts.append((time.perf_counter() - t) * 1e3)
                res[name] = (statistics.median(ts), err)
            except Exception as e:
                res[name] = (float("nan"), f"FAILED {type(e).__name__}: {str(e).splitlines()[0][:120]}")
        base = res["sdpa"][0]
        print(f"== H={H} ({W},{E})", flush=True)
        for name, (t, err) in res.items():
            print(f"   {name:11s} {t:7.3f} ms  ({t / base:.2f}x sdpa)  max err {err}", flush=True)
