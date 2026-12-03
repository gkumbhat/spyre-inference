"""T1 (host only): attention work and launches per layer, from the repo's own planners.

Work = score elements per head (QK^T). Body 2048 rows, granite-278m-like (512 ctx).
"""

import sys
from types import SimpleNamespace

import torch

from spyre_inference.v1.attention.backends.spyre_encoder_attn import build_encoder_plan
from spyre_inference.v1.worker.spyre_shape_bucketer import _encoder_shape_tables, group_width_caps

TILE = 64
MIXES = {
    "4x512 (rect sweet spot)": [512] * 4,
    "4x300": [300] * 4,
    "16x100 (mns=16)": [100] * 16,
    "1x500 + 20x60 (mns=32)": [500] + [60] * 20,
    "6x300 (mns=8)": [300] * 6,
    "mixed 8: 480,350,200,120,90,60,40,30": [480, 350, 200, 120, 90, 60, 40, 30],
}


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


def tile_walk(lens, body, lanes_per_tile_cap=None):
    tiles = [-(-n // TILE) for n in lens]
    j = max(tiles)
    lane_major = (body // TILE) * j * TILE * TILE
    pairs = sum(t * t for t in tiles) * TILE * TILE  # useful tile pairs
    return lane_major, pairs


def main():
    for mns in (4, 8, 16, 32):
        tables = _encoder_shape_tables(512, 2048, mns, None)
        body = tables.budget
        caps = group_width_caps(tables.groups)
        for name, lens in MIXES.items():
            if len(lens) > mns or sum(lens) > body:
                continue
            plan = build_encoder_plan(
                md(lens),
                rectangles=[r for r in tables.rectangles if r[0] * r[1] == body],
                width_cap_for=caps,
                device=torch.device("cpu"),
                dtype=torch.float16,
                batched=True,
            )
            exact = sum(n * n for n in lens)
            if isinstance(plan, list):
                work = sum(p.group * p.extent**2 for p in plan)
                kind, launches = f"ragged ({len(plan)} groups)", f"{len(plan)} + graph split"
            else:
                work = plan.width * plan.extent**2
                kind, launches = f"rect ({plan.extent}x{plan.width})", "0 (in block graph)"
            tw, pairs = tile_walk(lens, body)
            print(
                f"mns={mns:2d} {name:40s} today={kind:22s} launches/layer={launches:18s} "
                f"work/exact: today={work / exact:5.2f} tile-walk(lane=qtile)={tw / exact:5.2f} "
                f"tile-walk(split-kv ideal)={pairs / exact:5.2f}"
            )


if __name__ == "__main__":
    sys.exit(main())
