"""T12b (Spyre): T12's dynamic variants, written the way torch-spyre accepts a declared dim.

A declared dim reaches a kernel only as a for_each_tile trip count (spyre_kernel.py: an op
whose own iteration space depends on it is refused, #5937). So every op over the dynamic
rows sits inside a loop over row tiles:

  proj   for_each_tile over 256-row tiles of x: q, k, v tiles
  attn   for_each_tile over 512-row bins: SDPA on one bin [1, H, 512, D] per trip
  post   for_each_tile over 256-row tiles: a @ wo + x

Variants (argv[1], comma list): proj, C, A-dyn, D, E (one loop, whole layer per bin), E-qkv.
T12_PROFILE=1 adds device time (profiler build). argv[2] rows, argv[3] body granularity. Same block, seeds, rows and reference as T12.
"""

import statistics
import sys
import time
from pathlib import Path

import torch
import torch.nn.functional as F

sys.path.insert(0, str(Path(__file__).parent))

from torch._dynamo.utils import counters  # noqa: E402
from torch.fx.experimental import _config as fx_config  # noqa: E402
from torch_spyre._inductor.wsr import Slice, for_each_tile  # noqa: E402

from spyre_inference.custom_ops.utils import convert, register  # noqa: E402
from spyre_inference.v1.attention.backends.spyre_encoder_attn import encoder_key_pad_mask  # noqa: E402

register()
DEV, HID, H, E, N = torch.device("spyre"), 768, 12, 512, 500
D = HID // H
S = D**-0.5
ROWS = tuple(int(r) for r in (sys.argv[2].split(",") if len(sys.argv) > 2 else (512, 1024, 1536, 2048)))
GRAN = int(sys.argv[3]) if len(sys.argv) > 3 else 256
BODY = {"min": max(2 * GRAN, 512), "max": 2048, "granularity": GRAN}
MROWS = E // 64  # key-pad mask rows per bin, stored [bins * 8, 64]
MASK = {"min": BODY["min"] // 64, "max": 2048 // 64, "granularity": GRAN // 64}
ITERS = 20
PROFILE = __import__("os").environ.get("T12_PROFILE") == "1"


def graphs():
    return counters["stats"]["unique_graphs"]


def bench(fn):
    fn()
    torch.spyre.synchronize()
    ts = []
    for _ in range(ITERS):
        t = time.perf_counter_ns()
        fn()
        torch.spyre.synchronize()
        ts.append((time.perf_counter_ns() - t) / 1e6)
    return statistics.median(ts)


def dyn_upload(host, rng):
    pad = host.new_zeros((rng["max"], *host.shape[1:]))
    pad[: host.shape[0]] = host
    return convert(pad, device=DEV, dynamic={0: rng}).resize_(host.shape)


def proj(x, wq, wk, wv):
    def body(_, t):
        xt, wq, wk, wv = t
        return None, (xt @ wq, xt @ wk, xt @ wv)

    _, (q, k, v) = for_each_tile(body, (x, wq, wk, wv), dims=(0, None, None, None),
                                 tile_size=GRAN, out_dim=0)
    return q, k, v


def attn(q, k, v, m):
    """q, k, v [rows, HID]; m [rows / 64, 64] key-pad, 8 rows per 512-row bin."""

    def body(_, t):
        qt, kt, vt, mt = t
        qt, kt, vt = (x.view(1, E, H, D).transpose(1, 2) for x in (qt, kt, vt))
        a = F.scaled_dot_product_attention(qt, kt, vt, attn_mask=mt.reshape(1, 1, 1, E), scale=S)
        return None, a.transpose(1, 2).reshape(E, HID)

    _, a = for_each_tile(body, (q, k, v, m), dims=(0, 0, 0, Slice(0, MROWS)), tile_size=E, out_dim=0)
    return a


def walk_attn(q, k, v, m):
    """D: as attn, but each bin's attention is an online-softmax walk over its 8 KV tiles of 64."""

    def bin_body(_, t):
        qt, kt, vt, mt = t
        qh, kh, vh = (z.view(E, H, D).transpose(0, 1).contiguous() for z in (qt, kt, vt))  # [H, E, D]

        def kv_body(carry, u):
            kk, vv, mm, qh = u  # [H, 64, D], [H, 64, D], [1, 64], [H, E, D]
            s = torch.matmul(qh, kk.transpose(-2, -1)) * S + mm.view(1, 1, 64)
            run_max, run_sum, run_out = carry
            s_max = torch.amax(s, dim=-1, keepdim=True)
            rescale = torch.exp(-torch.relu(s_max - run_max))
            new_max = torch.maximum(run_max, s_max)
            p = torch.exp(s - new_max)
            return (new_max, run_sum * rescale + p.sum(dim=-1, keepdim=True),
                    run_out * rescale + torch.matmul(p, vv)), None

        kw = {"dtype": qt.dtype, "device": qt.device}
        (_, rs, ro), _ = for_each_tile(
            kv_body, (kh, vh, mt, qh), dims=(1, 1, Slice(0, 1), None), tile_size=64,
            init=(torch.full((H, E, 1), float("-inf"), **kw), torch.zeros((H, E, 1), **kw),
                  torch.zeros((H, E, D), **kw)))
        return None, (ro / rs).transpose(0, 1).reshape(E, HID)

    _, a = for_each_tile(bin_body, (q, k, v, m), dims=(0, 0, 0, Slice(0, MROWS)), tile_size=E, out_dim=0)
    return a


def post(a, x, wo):
    def body(_, t):
        at, xt, wo = t
        return None, at @ wo + xt

    _, y = for_each_tile(body, (a, x, wo), dims=(0, 0, None), tile_size=GRAN, out_dim=0)
    return y


def block_loop(x, m, wq, wk, wv, wo):
    """E: one loop over 512-row bins; the body is the whole layer for one bin."""

    def body(_, t):
        xt, mt, wq, wk, wv, wo = t
        q, k, v = ((xt @ w_).view(1, E, H, D).transpose(1, 2) for w_ in (wq, wk, wv))
        a = F.scaled_dot_product_attention(q, k, v, attn_mask=mt.reshape(1, 1, 1, E), scale=S)
        return None, a.transpose(1, 2).reshape(E, HID) @ wo + xt

    _, y = for_each_tile(body, (x, m, wq, wk, wv, wo), dims=(0, Slice(0, MROWS), None, None, None, None),
                         tile_size=E, out_dim=0)
    return y


def block_loop_qkv(x, m, wqkv, wo):
    """E-qkv: E with one [HID, 3 * HID] projection."""

    def body(_, t):
        xt, mt, wqkv, wo = t
        qkv = xt @ wqkv
        q, k, v = (qkv[:, i * HID:(i + 1) * HID].reshape(1, E, H, D).transpose(1, 2) for i in range(3))
        a = F.scaled_dot_product_attention(q, k, v, attn_mask=mt.reshape(1, 1, 1, E), scale=S)
        return None, a.transpose(1, 2).reshape(E, HID) @ wo + xt

    _, y = for_each_tile(body, (x, m, wqkv, wo), dims=(0, Slice(0, MROWS), None, None), tile_size=E, out_dim=0)
    return y


def fused(x, m, wq, wk, wv, wo):
    return post(attn(*proj(x, wq, wk, wv), m), x, wo)


def main():
    variants = sys.argv[1].split(",") if len(sys.argv) > 1 else ["proj", "C", "A-dyn"]
    gen = torch.Generator().manual_seed(0)
    w_cpu = [torch.randn(HID, HID, generator=gen).mul_(HID**-0.5).half() for _ in range(4)]
    w = [convert(t, DEV) for t in w_cpu]
    x_cpu = torch.randn(2048, HID, generator=gen).half()
    w32 = [t.float() for t in w_cpu]

    def real(r):
        return torch.cat([torch.arange(b * E, b * E + N) for b in range(r // E)])

    def cpu_ref(r):
        x = x_cpu[:r].float()
        qkv = [x @ t for t in w32[:3]]
        q, k, v = (t.view(r // E, E, H, D).transpose(1, 2) for t in qkv)
        m = encoder_key_pad_mask(E, [N] * (r // E), torch.float32)
        a = F.scaled_dot_product_attention(q, k, v, attn_mask=m, scale=S)
        return qkv, a.transpose(1, 2).reshape(r, HID) @ w32[3] + x

    refs = {r: cpu_ref(r) for r in ROWS}

    def mask_rows(r):
        return encoder_key_pad_mask(E, [N] * (r // E), torch.float16).reshape(r // 64, 64)

    c = dict(dynamic=False, fullgraph=True)
    proj_d, attn_d, post_d, fused_d, walk_d, loop_d, loopqkv_d = (
        torch.compile(f, **c) for f in (proj, attn, post, fused, walk_attn, block_loop, block_loop_qkv))
    wqkv = convert(torch.cat(w_cpu[:3], dim=1), DEV)

    def setup(name, r):
        x = dyn_upload(x_cpu[:r], BODY)
        m = dyn_upload(mask_rows(r), MASK)
        if name == "proj":
            return (lambda: proj_d(x, *w[:3])), 1, "proj"
        if name == "C":
            return (lambda: post_d(attn_d(*proj_d(x, *w[:3]), m), x, w[3])), 3, "block"
        if name == "E":
            return (lambda: loop_d(x, m, *w)), 1, "block"
        if name == "E-qkv":
            return (lambda: loopqkv_d(x, m, wqkv, w[3])), 1, "block"
        if name == "D":
            return (lambda: post_d(walk_d(*proj_d(x, *w[:3]), m), x, w[3])), 3, "block"
        if name == "A-dyn":
            return (lambda: fused_d(x, m, *w)), 1, "block"
        raise ValueError(name)

    for name in variants:
        g0 = graphs()
        for r in ROWS:
            try:
                before = graphs()
                with fx_config.patch(backed_size_oblivious=True):
                    fn, calls, kind = setup(name, r)
                    out = fn()
                    t = bench(fn)
                if kind == "proj":
                    err = max((o.cpu().float() - ref).abs().max().item() for o, ref in zip(out, refs[r][0]))
                else:
                    err = (out.cpu().float()[real(r)] - refs[r][1][real(r)]).abs().max().item()
                res = f"{t:.3f} ms, err {err:.4f}, new graphs {graphs() - before}, calls/layer {calls}"
                if PROFILE:
                    from torch.profiler import ProfilerActivity, profile

                    with fx_config.patch(backed_size_oblivious=True), profile(
                            activities=[ProfilerActivity.CPU, ProfilerActivity.PrivateUse1]) as prof:
                        for _ in range(5):
                            fn()
                            torch.spyre.synchronize()
                    dev = sum(e.self_device_time_total for e in prof.key_averages()) / 5 / 1e3
                    res += f", device {dev:.3f} ms"
            except Exception as ex:  # noqa: BLE001
                res = f"FAILED {type(ex).__name__}: {' '.join(str(ex).split())[:400]}"
            print(f"  {name:6s} rows={r:4d}: {res}", flush=True)
        print(f"  {name}: compiled graphs total {graphs() - g0}", flush=True)


if __name__ == "__main__":
    with torch.inference_mode():
        main()
