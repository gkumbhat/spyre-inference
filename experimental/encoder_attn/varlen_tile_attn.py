"""Prototype: packed varlen bidirectional encoder attention, one kernel per layer.

Layout contract (the runner's job): every sequence starts on a 64-row boundary of the
packed body ``[T, H, D]`` and owns ``ceil(L / 64)`` whole tiles. Lane ``l`` is query tile
``l`` (rows ``64l .. 64l+63``); it walks the KV tiles of its own sequence, so no shape
depends on the batch's length mix -- only ``J``, the walk length, which can be a
declared dynamic range.
"""

from __future__ import annotations

from collections.abc import Sequence

import torch

TILE = 64


def tile_starts(lens: Sequence[int], tile: int = TILE) -> list[int]:
    """Row where each sequence starts in the tile-aligned packed body."""
    starts, row = [], 0
    for n in lens:
        starts.append(row)
        row += -(-n // tile) * tile
    return starts


def build_tile_walk(
    lens: Sequence[int],
    body_rows: int,
    walk: int | None = None,
    dtype=torch.float16,
    tile: int = TILE,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Host tables: ``kv_idx [J, Nq, 1]`` int32 and additive ``mask [J, Nq, 1, 1, 1, 64]``.

    ``J`` defaults to the longest sequence's tile count. Steps past a lane's own tile
    count re-read its first tile, fully masked. A lane with no sequence (body padding)
    attends key 0 of its own tile at step 0 so its softmax row is never all-masked.
    """
    nq = body_rows // tile
    starts = tile_starts(lens, tile)
    tiles = [-(-n // tile) for n in lens]
    j_max = max(tiles, default=1) if walk is None else walk
    assert j_max >= max(tiles, default=1)
    neg = torch.finfo(dtype).min / 2
    kv_idx = torch.zeros((j_max, nq, 1), dtype=torch.int32)
    mask = torch.full((j_max, nq, 1, 1, 1, tile), neg, dtype=dtype)
    owner = [None] * nq
    for s, (st, n_t) in enumerate(zip(starts, tiles)):
        for t in range(n_t):
            owner[st // tile + t] = s
    for lane in range(nq):
        s = owner[lane]
        if s is None:
            kv_idx[:, lane, 0] = lane
            mask[0, lane, ..., 0] = 0
            continue
        first, n_t, n = starts[s] // tile, tiles[s], lens[s]
        for j in range(j_max):
            if j < n_t:
                kv_idx[j, lane, 0] = first + j
                valid = min(tile, n - j * tile)
                mask[j, lane, ..., :valid] = 0
            else:
                kv_idx[j, lane, 0] = first
    return kv_idx, mask


def varlen_tile_attn(
    query: torch.Tensor,  # [T, H, D] packed, 64-aligned per sequence
    key: torch.Tensor,  # [T, KV, D]
    value: torch.Tensor,  # [T, KV, D]
    kv_idx: torch.Tensor,  # [J, Nq, 1] int32
    mask: torch.Tensor,  # [J, Nq, 1, 1, 1, 64]
    scale: float,
    num_heads: int,
    num_kv_heads: int,
    head_size: int,
) -> torch.Tensor:
    from torch_spyre._inductor.wsr import for_each_tile

    rows, tile = query.shape[0], mask.shape[-1]
    nq = rows // tile
    g = num_heads // num_kv_heads
    # Head-major tiles, the decoder's page layout: [Nt, KV, 64, D].
    q = query.view(nq, tile, num_kv_heads, g, head_size).permute(0, 2, 3, 1, 4)
    # Dense pools: a gather from a strided view costs the whole tensor (torch-spyre#3705).
    k_pool = key.view(nq, tile, num_kv_heads, head_size).transpose(1, 2).contiguous()
    v_pool = value.view(nq, tile, num_kv_heads, head_size).transpose(1, 2).contiguous()

    def step(carry, tiles):
        idx, m, k_pool, v_pool, q = tiles
        idx = idx[0]  # [Nq, 1]
        k = k_pool[idx].reshape(nq, num_kv_heads, 1, tile, head_size)
        v = v_pool[idx].reshape(nq, num_kv_heads, 1, tile, head_size)
        s = torch.matmul(q, k.transpose(-2, -1)) * scale + m[0]  # [Nq, KV, G, 64, 64]
        run_max, run_sum, run_out = carry
        s_max = torch.amax(s, dim=-1, keepdim=True)
        rescale = torch.exp(-torch.relu(s_max - run_max))
        new_max = torch.maximum(run_max, s_max)
        p = torch.exp(s - new_max)
        return (
            new_max,
            run_sum * rescale + p.sum(dim=-1, keepdim=True),
            run_out * rescale + torch.matmul(p, v),
        ), None

    state = (nq, num_kv_heads, g, tile, 1)
    kw = {"dtype": query.dtype, "device": query.device}
    (_, run_sum, run_out), _ = for_each_tile(
        step,
        (kv_idx, mask, k_pool, v_pool, q),
        dims=(0, 0, None, None, None),
        tile_size=1,
        init=(
            torch.full(state, float("-inf"), **kw),
            torch.zeros(state, **kw),
            torch.zeros((nq, num_kv_heads, g, tile, head_size), **kw),
        ),
    )
    out = run_out / run_sum  # [Nq, KV, G, 64, D]
    return out.permute(0, 3, 1, 2, 4).reshape(rows, num_heads, head_size)


def upload_tile_walk(kv_idx, mask, device, walk_range=None):
    """Upload as batched decode does: one index per stick (torch-spyre#4603), walk axis
    outermost, optionally a declared dynamic walk length."""
    from spyre_inference.custom_ops.utils import convert, row_outermost_layout
    from spyre_inference.v1.attention.ops.layout import temporary_chunk_major_page_index_layout

    if device.type != "spyre":
        return kv_idx.to(device), mask.to(device)
    j, nq = kv_idx.shape[0], kv_idx.shape[1]
    rows = j if walk_range is None else walk_range["max"]
    idx_layout = temporary_chunk_major_page_index_layout(rows, nq)
    mask_layout = row_outermost_layout((rows, *mask.shape[1:]), mask.dtype)
    if walk_range is None:
        return (
            convert(kv_idx, device=device, device_layout=idx_layout),
            convert(mask, device=device, device_layout=mask_layout),
        )
    dyn = {0: walk_range}
    return (
        kv_idx.to(device, dynamic=dyn, device_layout=idx_layout),
        mask.to(device, dynamic=dyn, device_layout=mask_layout),
    )
