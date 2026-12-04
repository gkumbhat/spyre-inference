"""T18c (Spyre): build the block-diagonal mask on device from per-row segment ids.

Uploading the [W,1,E,E] fp16 mask is byte-bound (H2D) and blocks the host. Instead upload
seg [W,E] (segment id per row; a lane's pad rows share one id) and build on device:
  X  where(seg[:, None, :, None] == seg[:, None, None, :], 0, NEG)   (column broadcast)
  Y  onehot[w,s,e] = seg[w,e] == ids[s,e] (ids: constant [S,E], cached on device);
     mask = (onehot^T @ onehot - 1) * BIG                                (bmm, no column broadcast)
Checks against the host mask and times upload + build per call.
"""

import statistics
import time

import torch
import torch_spyre  # noqa: F401

NEG = -30000.0
S = 64


def seg_ids(E, W, lens_per_lane):
    seg = torch.full((W, E), float(S - 1), dtype=torch.float16)
    for w, lens in enumerate(lens_per_lane):
        off = 0
        for i, n in enumerate(lens):
            seg[w, off:off + n] = i
            off += n
    return seg


def host_mask(seg):
    return torch.where(seg[:, None, :, None] == seg[:, None, None, :], 0.0, NEG).to(torch.float16)


@torch.compile(backend="inductor", dynamic=False)
def build_x(seg):
    return torch.where(seg[:, None, :, None] == seg[:, None, None, :], 0.0, NEG).to(torch.float16)


@torch.compile(backend="inductor", dynamic=False)
def build_y(seg, ids):
    oh = (seg[:, None, :] == ids[None]).to(torch.float16)
    return ((torch.bmm(oh.transpose(1, 2), oh) - 1.0) * -NEG).unsqueeze(1)


def bench(fn):
    fn()
    ts = []
    for _ in range(20):
        t = time.perf_counter()
        fn()
        torch.spyre.synchronize()
        ts.append((time.perf_counter() - t) * 1e3)
    return statistics.median(ts)


for E, W, lanes in ((512, 4, [[300], [200, 150, 100], [60] * 8, [500]]),
                    (256, 8, [[100, 100, 50]] * 8),
                    (128, 16, [[60, 60]] * 16)):
    seg = seg_ids(E, W, lanes)
    ref = host_mask(seg)
    ids = torch.arange(S, dtype=torch.float16)[:, None].expand(S, E).contiguous().to("spyre")
    print(f"== W={W} E={E}  host mask upload {bench(lambda: ref.to('spyre')):.3f} ms", flush=True)
    for name, fn in (("X", lambda: build_x(seg.to("spyre"))), ("Y", lambda: build_y(seg.to("spyre"), ids))):
        try:
            out = fn().cpu()
            ok = torch.equal(out == 0, ref == 0)
            print(f"   {name}: match {ok}  upload+build {bench(fn):.3f} ms", flush=True)
        except Exception as e:
            print(f"   {name}: FAILED {type(e).__name__}: {str(e).splitlines()[0][:200]}", flush=True)
