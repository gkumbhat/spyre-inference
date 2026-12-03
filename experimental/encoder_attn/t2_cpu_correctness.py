"""T2a (CPU): varlen_tile_attn matches per-sequence SDPA for uniform, mixed and GQA batches."""

import sys
from pathlib import Path

import torch
import torch.nn.functional as F

sys.path.insert(0, str(Path(__file__).parent))
from varlen_tile_attn import TILE, build_tile_walk, tile_starts, varlen_tile_attn  # noqa: E402

CASES = {
    "uniform 4x512": [512] * 4,
    "mixed 1x500+20x60": [500] + [60] * 20,
    "ragged 300,129,64,1,700": [300, 129, 64, 1, 700],
    "short 32x50": [50] * 32,
}


def run(lens, heads, kv_heads, d=64, body=2048, walk=None, dtype=torch.float32):
    gen = torch.Generator().manual_seed(0)  # CPU only: torch.manual_seed opens the card
    q = torch.randn(body, heads, d, dtype=dtype, generator=gen)
    k = torch.randn(body, kv_heads, d, dtype=dtype, generator=gen)
    v = torch.randn(body, kv_heads, d, dtype=dtype, generator=gen)
    kv_idx, mask = build_tile_walk(lens, body, walk, dtype)
    out = varlen_tile_attn(q, k, v, kv_idx, mask, d**-0.5, heads, kv_heads, d)
    err = 0.0
    for st, n in zip(tile_starts(lens), lens):
        ref = F.scaled_dot_product_attention(
            q[st : st + n].transpose(0, 1).unsqueeze(0),
            k[st : st + n].transpose(0, 1).unsqueeze(0),
            v[st : st + n].transpose(0, 1).unsqueeze(0),
            enable_gqa=heads != kv_heads,
        )[0].transpose(0, 1)
        err = max(err, (out[st : st + n] - ref).abs().max().item())
    assert torch.isfinite(out).all()
    return err


if __name__ == "__main__":
    # Plain-Python tile walk: the scan HOP makes Dynamo query (and open) the card.
    from spyre_testing_plugin.attn_helpers import python_for_each_tile
    from torch_spyre._inductor import wsr

    wsr.for_each_tile = python_for_each_tile
    ok = True
    for name, lens in CASES.items():
        body = max(2048, sum(-(-n // TILE) * TILE for n in lens))
        for heads, kv in ((12, 12), (16, 4)):
            for walk in (None, 16):
                err = run(lens, heads, kv, body=body, walk=walk)
                ok &= err < 1e-4
                print(f"{name:28s} H={heads:2d} KV={kv:2d} walk={walk}: max|err|={err:.2e}")
    print("PASS" if ok else "FAIL")
    sys.exit(0 if ok else 1)
