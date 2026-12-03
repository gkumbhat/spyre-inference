"""T3 (Spyre): attention-only and mini-block timings, today's paths vs the tile walk.

Per batch mix, at body 2048 rows:
  rect      today's rectangle SDPA (only where the batch fits one)
  ragged    today's per-group fused gather/SDPA/scatter, one launch per group
  walk      varlen_tile_attn, one launch, walk length static (= max tiles)
  walk_dyn  same, walk length a declared range: one compile for every mix (counts compiles)
  *_block   the same inside QKV-proj -> attn -> out-proj -> residual. rect/walk trace in;
            ragged runs pre / groups / post as separate graphs, as the opaque op forces.

Usage: python t3_device_kernel_bench.py [--heads 12 --kv-heads 12 --hidden 768] [--iters 20]
One Spyre process at a time.
"""

import argparse
import statistics
import sys
import time
from pathlib import Path
from types import SimpleNamespace

import torch
from torch.fx.experimental import _config as fx_config

sys.path.insert(0, str(Path(__file__).parent))
from t1_work_model import MIXES  # noqa: E402
from varlen_tile_attn import (
    TILE,
    build_tile_walk,
    tile_starts,
    upload_tile_walk,
    varlen_tile_attn,
)  # noqa: E402

from spyre_inference.custom_ops.utils import convert, register  # noqa: E402

register()
from spyre_inference.v1.attention.backends.spyre_attn import _to_device_with_page_range  # noqa: E402
from spyre_inference.v1.attention.backends.spyre_encoder_attn import (  # noqa: E402
    _encoder_fused_kernel,
    _encoder_rect_kernel,
    build_encoder_plan,
)
from spyre_inference.v1.worker.spyre_shape_bucketer import (  # noqa: E402
    _encoder_shape_tables,
    group_width_caps,
)

BODY = 2048
DEV = torch.device("spyre")


def sync():
    torch.spyre.synchronize()


def bench(fn, iters):
    fn()
    sync()
    times = []
    for _ in range(iters):
        t = time.perf_counter_ns()
        fn()
        sync()
        times.append((time.perf_counter_ns() - t) / 1e6)
    return statistics.median(times)


def md(lens):
    starts = [0]
    for n in lens:
        starts.append(starts[-1] + n)
    return SimpleNamespace(
        apply_causal_mask=False,
        query_start_loc=torch.tensor(starts),
        seq_lens=torch.tensor(lens),
        num_actual_tokens=sum(lens),
        num_seqs=len(lens),
    )


def graphs():
    from torch._dynamo.utils import counters

    return counters["stats"]["unique_graphs"]


def walk_dyn(q, k, v, kv_idx, mask, scale, h, kvh, d):
    torch._check(kv_idx.shape[0] >= 8)
    torch._check(kv_idx.shape[0] <= 16)
    torch._check(mask.shape[0] == kv_idx.shape[0])
    return varlen_tile_attn(q, k, v, kv_idx, mask, scale, h, kvh, d)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--heads", type=int, default=12)
    ap.add_argument("--kv-heads", type=int, default=12)
    ap.add_argument("--hidden", type=int, default=768)
    ap.add_argument("--iters", type=int, default=20)
    ap.add_argument("--mns", type=int, default=32)
    ap.add_argument("--mix", default="", help="substring filter on mix names")
    args = ap.parse_args()
    h, kvh, hid = args.heads, args.kv_heads, args.hidden
    d = hid // h
    scale = d**-0.5
    f16 = torch.float16
    gen = torch.Generator().manual_seed(0)

    def rnd(*s, std=1.0):
        return torch.randn(*s, generator=gen, dtype=torch.float32).mul_(std).to(f16)

    w_q, w_k, w_v = (convert(rnd(hid, n, std=hid**-0.5), DEV) for n in (h * d, kvh * d, kvh * d))
    w_o = convert(rnd(h * d, hid, std=hid**-0.5), DEV)
    x_cpu = rnd(BODY, hid)
    x = convert(x_cpu, DEV)

    def proj(x):
        return (x @ w_q).view(-1, h, d), (x @ w_k).view(-1, kvh, d), (x @ w_v).view(-1, kvh, d)

    def post(a, x):
        return a.reshape(-1, h * d) @ w_o + x

    c = dict(dynamic=False, fullgraph=True)
    rect_c = torch.compile(_encoder_rect_kernel, **c)
    fused_c = torch.compile(_encoder_fused_kernel, **c)
    walk_c = torch.compile(varlen_tile_attn, **c)
    walk_dyn_c = torch.compile(walk_dyn, **c)
    proj_c, post_c = torch.compile(proj, **c), torch.compile(post, **c)
    rect_block = torch.compile(
        lambda x, m, W, E: post(_encoder_rect_kernel(*proj(x), m, scale, W, E, h, kvh, d), x), **c
    )
    walk_block = torch.compile(
        lambda x, i, m: post(varlen_tile_attn(*proj(x), i, m, scale, h, kvh, d), x), **c
    )

    tables = _encoder_shape_tables(512, BODY, args.mns, None)
    caps = group_width_caps(tables.groups)
    rects = [r for r in tables.rectangles if r[0] * r[1] == BODY]
    q, k, v = proj_c(x)
    q_cpu, k_cpu, v_cpu = (t.cpu().float() for t in (q, k, v))

    def err_vs_cpu(o, lens, tile=TILE):
        oc, e = o.cpu().float(), 0.0
        for st, n in zip(tile_starts(lens, tile), lens):
            ref = torch.nn.functional.scaled_dot_product_attention(
                q_cpu[st : st + n].transpose(0, 1)[None],
                k_cpu[st : st + n].transpose(0, 1)[None],
                v_cpu[st : st + n].transpose(0, 1)[None],
                enable_gqa=h != kvh,
            )[0].transpose(0, 1)
            e = max(e, (oc[st : st + n] - ref).abs().max().item())
        return round(e, 4)


    for name, lens in MIXES.items():
        if len(lens) > args.mns or args.mix not in name:
            continue
        row = {}
        plan = build_encoder_plan(
            md(lens), rectangles=rects, width_cap_for=caps, device=DEV, dtype=f16, batched=True
        )
        out = torch.empty_like(q)
        if not isinstance(plan, list):
            W, E, m = plan.width, plan.extent, plan.mask
            row["rect"] = bench(lambda: rect_c(q, k, v, m, scale, W, E, h, kvh, d), args.iters)
            row["rect_block"] = bench(lambda: rect_block(x, m, W, E), args.iters)
        # Today's ragged path for the same batch, whatever the rectangle choice.
        groups = build_encoder_plan(
            md(lens), rectangles=[], width_cap_for=caps, device=DEV, dtype=f16, batched=True
        )

        def ragged(q=q, k=k, v=v):
            for g in groups:
                fused_c(out, g.row_table, q, k, v, g.mask, scale, g.group, h, kvh, d)
            return out

        def ragged_block():
            qq, kk, vv = proj_c(x)
            return post_c(ragged(qq, kk, vv), x)

        row["ragged"] = bench(ragged, args.iters)
        row["ragged_block"] = bench(ragged_block, args.iters)
        row["groups"] = len(groups)

        # The tile walk reads a 64-aligned layout; the same packed rows serve for timing.
        idx_cpu, mask_cpu = build_tile_walk(lens, BODY)
        idx, msk = upload_tile_walk(idx_cpu, mask_cpu, DEV)
        row["walk"] = bench(lambda: walk_c(q, k, v, idx, msk, scale, h, kvh, d), args.iters)
        row["walk_block"] = bench(lambda: walk_block(x, idx, msk), args.iters)
        row["walk_err"] = err_vs_cpu(walk_c(q, k, v, idx, msk, scale, h, kvh, d), lens)
        if sum(-(-n // 128) * 128 for n in lens) <= BODY:
            i128, m128 = upload_tile_walk(*build_tile_walk(lens, BODY, tile=128), DEV)
            row["walk128"] = bench(lambda: walk_c(q, k, v, i128, m128, scale, h, kvh, d), args.iters)
            row["walk128_block"] = bench(lambda: walk_block(x, i128, m128), args.iters)
            row["walk128_err"] = err_vs_cpu(
                walk_c(q, k, v, i128, m128, scale, h, kvh, d), lens, 128
            )
        print(name, fmt(row), flush=True)

        # One compiled kernel for every walk length in the declared range.
        rng = {"min": 8, "max": 16, "granularity": 1}
        dyn = {}
        for walk in (8, 12, 16):
            i_cpu, m_cpu = build_tile_walk(lens, BODY, walk)
            # Reserve max, copy this walk's rows, shrink: as _to_device_with_page_range.
            pad_i = i_cpu.new_zeros((rng["max"], *i_cpu.shape[1:]))
            pad_i[:walk] = i_cpu
            pad_m = m_cpu.new_zeros((rng["max"], *m_cpu.shape[1:]))
            pad_m[:walk] = m_cpu
            i_d, m_d = upload_tile_walk(pad_i, pad_m, DEV, rng)
            i_d, m_d = i_d.resize_(i_cpu.shape), m_d.resize_(m_cpu.shape)
            before = graphs()
            with fx_config.patch(backed_size_oblivious=True):
                got = walk_dyn_c(q, k, v, i_d, m_d, scale, h, kvh, d)
                t = bench(lambda: walk_dyn_c(q, k, v, i_d, m_d, scale, h, kvh, d), args.iters)
            dyn[walk] = (round(t, 3), "graphs+%d" % (graphs() - before), err_vs_cpu(got, lens))
        print(name, "walk_dyn {walk: (ms, new graphs, err)}", dyn, flush=True)


def fmt(row):
    return {k_: (round(v_, 3) if isinstance(v_, float) else v_) for k_, v_ in row.items()}


if __name__ == "__main__":
    with torch.inference_mode():
        main()
