"""Bin-walk attention: decoder-style online softmax over a bin-packed body.

Body ``[W * E, H, D]`` is W bins of E rows; a bin holds several requests. The query side of
each step is the whole bin (E rows, big matmuls); the walk goes over the bin's KV in tiles
of ``kv_tile`` rows. The block-diagonal mask is rebuilt per tile on the device from one
segment id per row (``[W, E]``), so no ``[W, 1, E, E]`` mask is uploaded or read.

Segment ids are small integers in fp16 (exact below 2048). Rows of one request share an id;
the unused tail of a bin gets its own id so its rows attend each other (never all-masked).
"""

import torch

NEG = -30000.0  # finite, well below any fp16 score; exp() underflows to 0


def segment_ids(lens, place, num_bins, extent, dtype=torch.float16):
    seg = torch.full((num_bins, extent), -1.0)
    for i, (n, (b, off)) in enumerate(zip(lens, place)):
        seg[b, off : off + n] = i
    for b in range(num_bins):  # pad tail: a per-bin id no request uses
        seg[b][seg[b] < 0] = len(lens) + b
    return seg.to(dtype)


def bin_walk_attn(query, key, value, seg, scale, num_heads, num_kv_heads, head_size, kv_tile=64):
    from torch_spyre._inductor.wsr import for_each_tile

    w, e = seg.shape
    g, j = num_heads // num_kv_heads, e // kv_tile
    q = query.view(w, e, num_kv_heads, g, head_size).permute(0, 2, 3, 1, 4)  # [W, KV, G, E, D]
    # KV tiles outermost so the walk slices dim 0: [J, W, KV, 1, tile, D].
    kt = key.view(w, j, kv_tile, num_kv_heads, 1, head_size).permute(1, 0, 3, 4, 2, 5).contiguous()
    vt = value.view(w, j, kv_tile, num_kv_heads, 1, head_size).permute(1, 0, 3, 4, 2, 5).contiguous()
    seg_q = seg.view(w, 1, 1, e, 1)
    seg_k = seg.view(w, j, kv_tile).transpose(0, 1).reshape(j, w, 1, 1, 1, kv_tile).contiguous()

    def step(carry, tiles):
        k, v, sk, q, sq = tiles
        k, v, sk = k[0], v[0], sk[0]
        s = torch.matmul(q, k.transpose(-2, -1)) * scale  # [W, KV, G, E, tile]
        # 0 where the query row and key row belong to the same request, NEG otherwise.
        s = s + torch.clamp(torch.abs(sq - sk), max=1.0) * NEG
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

    st = (w, num_kv_heads, g, e, 1)
    kw = {"dtype": query.dtype, "device": query.device}
    (_, run_sum, run_out), _ = for_each_tile(
        step,
        (kt, vt, seg_k, q, seg_q),
        dims=(0, 0, 0, None, None),
        tile_size=1,
        init=(
            torch.full(st, float("-inf"), **kw),
            torch.zeros(st, **kw),
            torch.zeros((w, num_kv_heads, g, e, head_size), **kw),
        ),
    )
    out = run_out / run_sum  # [W, KV, G, E, D]
    return out.permute(0, 3, 1, 2, 4).reshape(w * e, num_heads, head_size)


SLOTS = 64  # requests per bin the one-hot can name (one stick); pad tail takes one


def segment_onehot(lens, place, num_bins, extent, dtype=torch.float16):
    """``[W, E, SLOTS]``: row r of bin b is one-hot at its request's slot within the bin."""
    oh = torch.zeros((num_bins, extent, SLOTS), dtype=dtype)
    used = [0] * num_bins
    for n, (b, off) in zip(lens, place):
        assert used[b] < SLOTS - 1, "bin holds too many requests for the one-hot"
        oh[b, off : off + n, used[b]] = 1
        used[b] += 1
    for b in range(num_bins):
        oh[b, oh[b].sum(-1) == 0, SLOTS - 1] = 1  # pad tail attends itself
    return oh


def bin_walk_attn_onehot(
    query, key, value, onehot, scale, num_heads, num_kv_heads, head_size, kv_tile=64
):
    """As ``bin_walk_attn``, the same-request test a matmul of one-hots (no column broadcast)."""
    from torch_spyre._inductor.wsr import for_each_tile

    w, e, _ = onehot.shape
    g, j = num_heads // num_kv_heads, e // kv_tile
    q = query.view(w, e, num_kv_heads, g, head_size).permute(0, 2, 3, 1, 4)
    kt = key.view(w, j, kv_tile, num_kv_heads, 1, head_size).permute(1, 0, 3, 4, 2, 5).contiguous()
    vt = value.view(w, j, kv_tile, num_kv_heads, 1, head_size).permute(1, 0, 3, 4, 2, 5).contiguous()
    oh_q = onehot.view(w, 1, 1, e, SLOTS)
    # Keys as [J, W, 1, 1, SLOTS, tile]: already transposed for the matmul.
    oh_k = onehot.view(w, j, kv_tile, SLOTS).permute(1, 0, 3, 2).reshape(
        j, w, 1, 1, SLOTS, kv_tile).contiguous()

    def step(carry, tiles):
        k, v, ok, q, oq = tiles
        k, v, ok = k[0], v[0], ok[0]
        same = torch.matmul(oq, ok)  # [W, 1, 1, E, tile], 1 = same request
        s = torch.matmul(q, k.transpose(-2, -1)) * scale + (same - 1.0) * (-NEG)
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

    st = (w, num_kv_heads, g, e, 1)
    kw = {"dtype": query.dtype, "device": query.device}
    (_, run_sum, run_out), _ = for_each_tile(
        step,
        (kt, vt, oh_k, q, oh_q),
        dims=(0, 0, 0, None, None),
        tile_size=1,
        init=(
            torch.full(st, float("-inf"), **kw),
            torch.zeros(st, **kw),
            torch.zeros((w, num_kv_heads, g, e, head_size), **kw),
        ),
    )
    out = run_out / run_sum
    return out.permute(0, 3, 1, 2, 4).reshape(w * e, num_heads, head_size)


def bin_walk_attn_masktiles(query, key, value, mask_tiles, scale, num_heads, num_kv_heads, head_size):
    """Ablation: same walk, precomputed additive mask tiles ``[J, W, 1, 1, E, tile]``."""
    from torch_spyre._inductor.wsr import for_each_tile

    j, w, _, _, e, kv_tile = mask_tiles.shape
    g = num_heads // num_kv_heads
    q = query.view(w, e, num_kv_heads, g, head_size).permute(0, 2, 3, 1, 4)
    kt = key.view(w, j, kv_tile, num_kv_heads, 1, head_size).permute(1, 0, 3, 4, 2, 5).contiguous()
    vt = value.view(w, j, kv_tile, num_kv_heads, 1, head_size).permute(1, 0, 3, 4, 2, 5).contiguous()

    def step(carry, tiles):
        k, v, m, q = tiles
        s = torch.matmul(q, k[0].transpose(-2, -1)) * scale + m[0]
        run_max, run_sum, run_out = carry
        s_max = torch.amax(s, dim=-1, keepdim=True)
        rescale = torch.exp(-torch.relu(s_max - run_max))
        new_max = torch.maximum(run_max, s_max)
        p = torch.exp(s - new_max)
        return (
            new_max,
            run_sum * rescale + p.sum(dim=-1, keepdim=True),
            run_out * rescale + torch.matmul(p, v[0]),
        ), None

    st = (w, num_kv_heads, g, e, 1)
    kw = {"dtype": query.dtype, "device": query.device}
    (_, run_sum, run_out), _ = for_each_tile(
        step,
        (kt, vt, mask_tiles, q),
        dims=(0, 0, 0, None),
        tile_size=1,
        init=(
            torch.full(st, float("-inf"), **kw),
            torch.zeros(st, **kw),
            torch.zeros((w, num_kv_heads, g, e, head_size), **kw),
        ),
    )
    return (run_out / run_sum).permute(0, 3, 1, 2, 4).reshape(w * e, num_heads, head_size)
