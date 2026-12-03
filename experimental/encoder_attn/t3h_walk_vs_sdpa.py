"""T3h: is our for_each_tile loop or the one-hot mask the cost? Same walk, precomputed mask tiles."""

import sys
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).parent))
from bin_walk_attn import bin_walk_attn_masktiles  # noqa: E402
from t3f_binpacked_rect import MIXES, bin_pack, block_mask  # noqa: E402
from t3g_bin_walk import H, D, E, S, T, W, bench  # noqa: E402

from spyre_inference.custom_ops.utils import convert, register, row_outermost_layout  # noqa: E402
from spyre_inference.v1.attention.backends.spyre_encoder_attn import _encoder_rect_kernel  # noqa: E402

register()
dev = torch.device("spyre")
gen = torch.Generator().manual_seed(0)
q, k, v = (convert(torch.randn(T, H, D, generator=gen).half(), dev) for _ in range(3))
c = dict(dynamic=False, fullgraph=True)
sdpa_c, walk_c = torch.compile(_encoder_rect_kernel, **c), torch.compile(bin_walk_attn_masktiles, **c)
with torch.inference_mode():
    lens = MIXES["mixed 8"]
    full = block_mask(lens, bin_pack(lens))  # [W, 1, E, E]
    m = convert(full, dev)
    base = bench(lambda: sdpa_c(q, k, v, m, S, W, E, H, H, D))
    for tile in (64, 128, 256):
        tiles = full.view(W, 1, E, E // tile, tile).permute(3, 0, 1, 2, 4).reshape(
            E // tile, W, 1, 1, E, tile).contiguous()
        mt = tiles.to(dev, device_layout=row_outermost_layout(tuple(tiles.shape), tiles.dtype))
        try:
            t = bench(lambda: walk_c(q, k, v, mt, S, H, H, D))
            err = (walk_c(q, k, v, mt, S, H, H, D).cpu().float()
                   - sdpa_c(q, k, v, m, S, W, E, H, H, D).cpu().float()).abs().max().item()
            print(f"walk, precomputed mask tiles, tile {tile}: {t / base:.2f}x of SDPA, "
                  f"max|walk-sdpa| {err:.4f}", flush=True)
        except Exception as ex:  # noqa: BLE001
            print(f"tile {tile}: FAILED {type(ex).__name__}: {str(ex).splitlines()[0][:150]}", flush=True)
