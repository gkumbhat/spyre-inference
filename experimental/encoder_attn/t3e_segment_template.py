"""T3e (Spyre): multi-segment rectangle, attention traced in via static slices.

Body 2048 laid out on the host as fixed segments, each its own [width, extent] grid at a
static row offset. Mini block (QKV proj -> per-segment SDPA -> out proj + residual) as one
graph, vs today's rect 512x4 block and today's ragged with the same groups (pre / groups / post).

Templates (extent, width): A = [(512,4)] (today's rect), B = [(512,2),(128,8)],
C = [(512,1),(256,2),(128,4),(64,8)].
"""

import statistics
import sys
import time
from pathlib import Path
from types import SimpleNamespace

import torch

sys.path.insert(0, str(Path(__file__).parent))

from spyre_inference.custom_ops.utils import convert, register  # noqa: E402
from spyre_inference.v1.attention.backends.spyre_encoder_attn import (  # noqa: E402
    _encoder_fused_kernel,
    _encoder_rect_kernel,
    build_encoder_plan,
    encoder_key_pad_mask,
)

register()
DEV, T, HID, H = torch.device("spyre"), 2048, 768, 12
D = HID // H
S = D**-0.5
TEMPLATES = {
    "A [512x4]": [(512, 4)],
    "B [512x2|128x8]": [(512, 2), (128, 8)],
    "C [512x1|256x2|128x4|64x8]": [(512, 1), (256, 2), (128, 4), (64, 8)],
}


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

    wq, wk, wv = (convert(rnd(HID, HID, std=HID**-0.5), DEV) for _ in range(3))
    wo = convert(rnd(HID, HID, std=HID**-0.5), DEV)
    x_cpu = rnd(T, HID)
    x = convert(x_cpu, DEV)

    def proj(x):
        return (x @ wq).view(-1, H, D), (x @ wk).view(-1, H, D), (x @ wv).view(-1, H, D)

    def post(a, x):
        return a.reshape(-1, HID) @ wo + x

    def seg_block(x, masks, segs):
        q, k, v = proj(x)
        outs, off = [], 0
        for (e, w), m in zip(segs, masks):
            r = e * w
            outs.append(_encoder_rect_kernel(q[off : off + r], k[off : off + r], v[off : off + r],
                                             m, S, w, e, H, H, D))
            off += r
        return post(torch.cat(outs, 0), x)

    c = dict(dynamic=False, fullgraph=True)
    proj_c, post_c = torch.compile(proj, **c), torch.compile(post, **c)
    fused_c = torch.compile(_encoder_fused_kernel, **c)

    cpu_ref = None
    for name, segs in TEMPLATES.items():
        masks = [convert(encoder_key_pad_mask(e, [e] * w, torch.float16), DEV) for e, w in segs]
        f = torch.compile(lambda x, *m, segs=segs: seg_block(x, m, segs), **c)
        t_seg = bench(lambda: f(x, *masks))

        # Today's ragged with the same requests: each segment's lanes are full-length requests.
        lens = [e for e, w in segs for _ in range(w)]
        starts = [0]
        for n in lens:
            starts.append(starts[-1] + n)
        md = SimpleNamespace(apply_causal_mask=False, query_start_loc=torch.tensor(starts),
                             seq_lens=torch.tensor(lens), num_actual_tokens=sum(lens),
                             num_seqs=len(lens))
        caps = {512: 4, 256: 8, 128: 16, 64: 32}
        groups = build_encoder_plan(md, rectangles=[], width_cap_for=caps, device=DEV,
                                    dtype=torch.float16, batched=True)
        out = torch.empty(T, H, D, dtype=torch.float16, device=DEV)

        def ragged_block():
            q, k, v = proj_c(x)
            for g in groups:
                fused_c(out, g.row_table, q, k, v, g.mask, S, g.group, H, H, D)
            return post_c(out, x)

        t_rag = bench(ragged_block)
        y_seg, y_rag = f(x, *masks).cpu().float(), ragged_block().cpu().float()
        diff = (y_seg - y_rag).abs().max().item()
        if cpu_ref is None:
            cpu_ref = t_seg
        print(f"{name:28s} segments_traced={t_seg / cpu_ref:.2f}x  today_ragged({len(groups)} groups)="
              f"{t_rag / cpu_ref:.2f}x  (vs rect 512x4 block)  max|seg-ragged|={diff:.4f}  "
              f"abs ms seg={t_seg:.3f} ragged={t_rag:.3f}", flush=True)


if __name__ == "__main__":
    with torch.inference_mode():
        main()
