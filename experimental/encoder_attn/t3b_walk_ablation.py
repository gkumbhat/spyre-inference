"""T3b (Spyre): where a tile-walk trip's time goes. Body 2048, granite 12/12/64, J=8.

  full       gather K/V tiles per lane + QK + online softmax + PV
  nogather   same, reading the pool in place (lane l reads tile l; timing only)
  matmul     gather + QK + PV, no softmax (timing only)
  sdpa_64x32 today's rect kernel on the (64, 32) rectangle: one trip's worth of work
"""

import statistics
import sys
import time
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).parent))
from varlen_tile_attn import build_tile_walk, upload_tile_walk  # noqa: E402

from spyre_inference.custom_ops.utils import convert, register  # noqa: E402
from spyre_inference.v1.attention.backends.spyre_encoder_attn import (  # noqa: E402
    _encoder_rect_kernel,
    encoder_key_pad_mask,
)

register()
DEV, T, H, D, J, TILE = torch.device("spyre"), 2048, 12, 64, 8, 64
NQ = T // TILE


def walk_heads(q, k, v, kv_idx, mask, per):
    """Head groups of ``per`` heads, one tile walk each, in one graph."""
    outs = [
        walk(q[:, h : h + per].contiguous(), k[:, h : h + per].contiguous(),
             v[:, h : h + per].contiguous(), kv_idx, mask, "full", heads=per)
        for h in range(0, H, per)
    ]
    return torch.cat(outs, dim=1)


def walk(q, k, v, kv_idx, mask, mode, heads=H):
    from torch_spyre._inductor.wsr import for_each_tile

    H_ = heads
    qt = q.view(NQ, TILE, H_, 1, D).permute(0, 2, 3, 1, 4)
    k_pool = k.view(NQ, TILE, H_, D).transpose(1, 2).contiguous()
    v_pool = v.view(NQ, TILE, H_, D).transpose(1, 2).contiguous()

    def step(carry, tiles):
        idx, m, k_pool, v_pool, qt = tiles
        if mode == "nogather":
            kk, vv = k_pool.unsqueeze(2), v_pool.unsqueeze(2)
        else:
            kk = k_pool[idx[0]].reshape(NQ, H_, 1, TILE, D)
            vv = v_pool[idx[0]].reshape(NQ, H_, 1, TILE, D)
        s = torch.matmul(qt, kk.transpose(-2, -1)) * D**-0.5 + m[0]
        run_max, run_sum, run_out = carry
        if mode == "matmul":
            return (run_max * 1, run_sum * 1, run_out + torch.matmul(s, vv)), None
        s_max = torch.amax(s, dim=-1, keepdim=True)
        rescale = torch.exp(-torch.relu(s_max - run_max))
        new_max = torch.maximum(run_max, s_max)
        p = torch.exp(s - new_max)
        return (
            new_max,
            run_sum * rescale + p.sum(dim=-1, keepdim=True),
            run_out * rescale + torch.matmul(p, vv),
        ), None

    st = (NQ, H_, 1, TILE, 1)
    kw = {"dtype": q.dtype, "device": q.device}
    (_, run_sum, run_out), _ = for_each_tile(
        step,
        (kv_idx, mask, k_pool, v_pool, qt),
        dims=(0, 0, None, None, None),
        tile_size=1,
        init=(
            torch.full(st, float("-inf"), **kw),
            torch.ones(st, **kw),
            torch.zeros((NQ, H_, 1, TILE, D), **kw),
        ),
    )
    return (run_out / run_sum).permute(0, 3, 1, 2, 4).reshape(T, H_, D)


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
    idx, mask = upload_tile_walk(*build_tile_walk([512] * 4, T), DEV)
    c = dict(dynamic=False, fullgraph=True)
    res = {}
    for mode in ("full",):
        f = torch.compile(lambda q, k, v, i, m, mode=mode: walk(q, k, v, i, m, mode), **c)
        try:
            res[mode] = bench(lambda: f(q, k, v, idx, mask))
        except Exception as e:  # noqa: BLE001
            print(f"{mode}: FAILED {type(e).__name__}: {str(e).splitlines()[0][:200]}", flush=True)
    for per in (1, 3, 6):
        f = torch.compile(lambda q, k, v, i, m, per=per: walk_heads(q, k, v, i, m, per), **c)
        try:
            res[f"heads{per}"] = bench(lambda: f(q, k, v, idx, mask))
            ref = torch.compile(lambda q, k, v, i, m: walk(q, k, v, i, m, "full"), **c)
            err = (f(q, k, v, idx, mask).cpu() - ref(q, k, v, idx, mask).cpu()).abs().max()
            print(f"heads{per}: max diff vs full walk {err.item():.4f}", flush=True)
        except Exception as e:  # noqa: BLE001
            print(f"heads{per}: FAILED {type(e).__name__}: {str(e).splitlines()[0][:200]}", flush=True)
    rect = torch.compile(_encoder_rect_kernel, **c)
    m64 = convert(encoder_key_pad_mask(64, [64] * 32, torch.float16), DEV)
    res["sdpa_64x32"] = bench(lambda: rect(q, k, v, m64, D**-0.5, 32, 64, H, H, D))
    m512 = convert(encoder_key_pad_mask(512, [512] * 4, torch.float16), DEV)
    res["sdpa_512x4"] = bench(lambda: rect(q, k, v, m512, D**-0.5, 4, 512, H, H, D))
    base = res["sdpa_512x4"]
    print({k_: f"{v_ / base:.2f}x" for k_, v_ in res.items()}, "(relative to sdpa_512x4)")
    print("absolute ms:", {k_: round(v_, 3) for k_, v_ in res.items()}, flush=True)


if __name__ == "__main__":
    with torch.inference_mode():
        main()
