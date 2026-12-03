"""T12 (Spyre): cost of splitting an encoder layer into separate graphs, decoder-style.

Mini block (QKV proj -> attention -> out-proj + residual), granite-278m shapes. Each bin is
one 512-row lane holding one request of 500 tokens (so the key-pad mask matters).

  A      fused: one static graph per row count, SDPA inside (today's rectangle)
  A-dyn  fused, ONE graph, body rows declared dynamic (SDPA batch = rows / 512)
  B      split-static: proj / SDPA / out-proj+residual, three static graphs per row count
  C      split, proj and out-proj graphs with declared dynamic rows, SDPA graph on their output
  D      C with attention as the for_each_tile walk, walk length a declared range

Rows: 512, 1024, 1536, 2048 (1-4 bins). Declared body range {512..2048, granularity 256}.
Correctness: every variant at every row count vs an fp32 CPU block, real rows only.
"""

import statistics
import sys
import time
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).parent))

from torch._dynamo.utils import counters  # noqa: E402
from torch.fx.experimental import _config as fx_config  # noqa: E402

from spyre_inference.custom_ops.utils import convert, register  # noqa: E402
from spyre_inference.v1.attention.backends.spyre_encoder_attn import (  # noqa: E402
    _encoder_rect_kernel,
    encoder_key_pad_mask,
)
from varlen_tile_attn import build_tile_walk, upload_tile_walk, varlen_tile_attn  # noqa: E402

register()
DEV, HID, H, E, N = torch.device("spyre"), 768, 12, 512, 500
D = HID // H
S = D**-0.5
ROWS = (512, 1024, 1536, 2048)
BODY = {"min": 512, "max": 2048, "granularity": 256}
WALK = {"min": 8, "max": 16, "granularity": 1}
ITERS = 20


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
    """As _to_device_with_page_range: reserve max rows, copy, shrink."""
    pad = host.new_zeros((rng["max"], *host.shape[1:]))
    pad[: host.shape[0]] = host
    return convert(pad, device=DEV, dynamic={0: rng}).resize_(host.shape)


def main():
    gen = torch.Generator().manual_seed(0)
    w_cpu = [torch.randn(HID, HID, generator=gen).mul_(HID**-0.5).half() for _ in range(4)]
    wq, wk, wv, wo = (convert(w, DEV) for w in w_cpu)
    x_cpu = torch.randn(2048, HID, generator=gen).half()
    w32 = [w.float() for w in w_cpu]

    def real(r):
        return torch.cat([torch.arange(b * E, b * E + N) for b in range(r // E)])

    def cpu_block(r):
        x = x_cpu[:r].float()
        q, k, v = ((x @ w).view(r // E, E, H, D).transpose(1, 2) for w in w32[:3])
        m = encoder_key_pad_mask(E, [N] * (r // E), torch.float32)
        a = torch.nn.functional.scaled_dot_product_attention(q, k, v, attn_mask=m, scale=S)
        return a.transpose(1, 2).reshape(r, HID) @ w32[3] + x

    refs = {r: cpu_block(r)[real(r)] for r in ROWS}

    def proj(x):
        return tuple((x @ w).view(-1, H, D) for w in (wq, wk, wv))

    def attn(q, k, v, m):
        return _encoder_rect_kernel(q, k, v, m, S, q.shape[0] // E, E, H, H, D)

    def post(a, x):
        return a.reshape(-1, HID) @ wo + x

    def fused(x, m):
        return post(attn(*proj(x), m), x)

    def walk(q, k, v, idx, m):
        return varlen_tile_attn(q, k, v, idx, m, S, H, H, D)

    c = dict(dynamic=False, fullgraph=True)
    fused_c, proj_c, attn_c, post_c, walk_c = (torch.compile(f, **c) for f in (fused, proj, attn, post, walk))
    # Separate compiled objects for the dynamic variants so their caches don't mix.
    fused_d, proj_d, attn_d, post_d, walk_d = (torch.compile(f, **c) for f in (fused, proj, attn, post, walk))

    def keypad(r):
        return encoder_key_pad_mask(E, [N] * (r // E), torch.float16)

    def walk_tables(r, dynamic_walk):
        i, m = build_tile_walk([N] * (r // E), r, WALK["min"] if dynamic_walk else None)
        if not dynamic_walk:
            return upload_tile_walk(i, m, DEV)
        j = i.shape[0]
        pi, pm = i.new_zeros((WALK["max"], *i.shape[1:])), m.new_zeros((WALK["max"], *m.shape[1:]))
        pi[:j], pm[:j] = i, m
        di, dm = upload_tile_walk(pi, pm, DEV, WALK)
        return di.resize_(i.shape), dm.resize_(m.shape)

    # Per-launch floor: one tiny graph.
    tiny = torch.compile(lambda t: t * 2, **c)
    t_small = convert(torch.ones(64, 64, dtype=torch.float16), DEV)
    launch = bench(lambda: tiny(t_small))
    print(f"tiny graph launch: {launch:.3f} ms", flush=True)

    def run_variant(name, setup, dynamic):
        """setup(r) -> (callable step, n graph calls). Returns {r: (ms, err, new graphs)}."""
        res, g0 = {}, graphs()
        for r in ROWS:
            try:
                before = graphs()
                with fx_config.patch(backed_size_oblivious=dynamic):
                    fn, calls = setup(r)
                    out = fn()
                    t = bench(fn)
                err = (out.cpu().float()[real(r)] - refs[r]).abs().max().item()
                res[r] = (t, err, graphs() - before, calls)
            except Exception as ex:  # noqa: BLE001
                res[r] = f"FAILED {type(ex).__name__}: {str(ex).splitlines()[0][:200]}"
            print(f"  {name:6s} rows={r:4d}: {res[r]}", flush=True)
        print(f"  {name}: compiled graphs total {graphs() - g0}", flush=True)
        return res

    def setup_a(r):
        x, m = convert(x_cpu[:r], DEV), convert(keypad(r), DEV)
        return (lambda: fused_c(x, m)), 1

    def setup_b(r):
        x, m = convert(x_cpu[:r], DEV), convert(keypad(r), DEV)

        def step():
            return post_c(attn_c(*proj_c(x), m), x)

        return step, 3

    def setup_a_dyn(r):
        x, m = dyn_upload(x_cpu[:r], BODY), convert(keypad(r), DEV)
        return (lambda: fused_d(x, m)), 1

    def setup_c(r):
        x, m = dyn_upload(x_cpu[:r], BODY), convert(keypad(r), DEV)

        def step():
            return post_d(attn_d(*proj_d(x), m), x)

        return step, 3

    def setup_d(r):
        x = dyn_upload(x_cpu[:r], BODY)
        idx, m = walk_tables(r, True)

        def step():
            return post_d(walk_d(*proj_d(x), idx, m), x)

        return step, 3

    results = {}
    for name, setup, dyn in (
        ("A", setup_a, False),
        ("B", setup_b, False),
        ("A-dyn", setup_a_dyn, True),
        ("C", setup_c, True),
        ("D", setup_d, True),
    ):
        print(name, flush=True)
        results[name] = run_variant(name, setup, dyn)

    # Pieces of B at 2048 rows, each timed alone.
    x, m = convert(x_cpu, DEV), convert(keypad(2048), DEV)
    q, k, v = proj_c(x)
    a = attn_c(q, k, v, m)
    print("B pieces @2048: proj %.3f, sdpa %.3f, post %.3f ms" % (
        bench(lambda: proj_c(x)), bench(lambda: attn_c(q, k, v, m)), bench(lambda: post_c(a, x))), flush=True)

    print("\nsummary vs A at the same rows (ms ratio):")
    for r in ROWS:
        base = results["A"][r]
        if isinstance(base, str):
            continue
        row = []
        for name, res in results.items():
            v_ = res[r]
            row.append(f"{name} {v_[0] / base[0]:.2f}x" if not isinstance(v_, str) else f"{name} FAIL")
        print(f"  rows={r}: " + ", ".join(row) + f"   (A {base[0]:.3f} ms)")


if __name__ == "__main__":
    with torch.inference_mode():
        main()
