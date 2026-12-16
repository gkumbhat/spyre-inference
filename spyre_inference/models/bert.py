# Copyright 2026 The Spyre-Inference Authors.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
# http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

"""Spyre adaptations for vLLM BERT-family pooling models.

These classes route ``token_type_ids`` around vLLM's bit-pack transport;
the embedding subclass also fuses its prologue. See ``spyre_inference.models._token_type``.
They also split each ``BertSelfAttention``'s fused QKV projection; see ``split_bert_qkv``.
"""

from __future__ import annotations

from typing import TYPE_CHECKING, cast

import torch
import torch.nn as nn
from vllm.config import CompilationMode
from vllm.distributed import (
    get_tensor_model_parallel_world_size,
    tensor_model_parallel_all_reduce,
)
from vllm.logger import init_logger
from vllm.model_executor.models.bert import (
    BertAttention,
    BertEmbedding,
    BertEmbeddingModel,
    BertForMaskedLM,
    BertForSequenceClassification,
    BertForTokenClassification,
    BertModel,
    BertSelfAttention,
    BertSpladeSparseEmbeddingModel,
)

from spyre_inference import envs
from spyre_inference.custom_ops.lazy_compile import CompileOutermost
from spyre_inference.custom_ops.linear import SpyreUnquantizedLinearMethod, spyre_linear_t
from spyre_inference.models._token_type import (
    SpyreTokenTypeEmbedding,
    SpyreTokenTypeModel,
)
from spyre_inference.v1.attention.backends.spyre_encoder_attn import (
    _encoder_rect_kernel,
    encoder_attn_fits_tiled,
    encoder_attn_fits_untiled,
    encoder_attn_head_pieces,
    encoder_grid,
    encoder_inline_active,
)

if TYPE_CHECKING:
    from vllm.config import VllmConfig

logger = init_logger(__name__)

_QKV = ("q", "k", "v")


def _split_qkv_forward(self, hidden_states: torch.Tensor) -> torch.Tensor:
    proj = self.qkv_proj
    q, k, v = (
        spyre_linear_t(hidden_states, getattr(proj, f"{n}_weight_t"), getattr(proj, f"{n}_bias"))
        for n in _QKV
    )
    return self.attn(q, k, v)


class _SplitQKVLinearMethod(SpyreUnquantizedLinearMethod):
    def __init__(self, sizes: list[int]) -> None:
        super().__init__()
        self.sizes = sizes
        self.groups: tuple[tuple[int, int], ...] = ()

    def build_weight_t(self, layer: nn.Module, w: torch.Tensor) -> None:
        # Reload restores the original fused weight, then copies these processed
        # parameters into their existing storage, including compiled graph references.
        # The retained bias can still be on Spyre while the restored weight is on CPU.
        bias = cast(torch.Tensor, layer.bias).data.to(w.device) if layer.bias is not None else None
        biases = bias.split(self.sizes) if bias is not None else (None,) * 3
        for n, shard, b in zip(_QKV, w.split(self.sizes, dim=0), biases):
            layer.register_parameter(f"{n}_weight_t", _frozen(shard.t()))
            layer.register_parameter(f"{n}_bias", None if b is None else _frozen(b))
        del layer.weight
        if self.groups:
            _register_qkv_groups(layer, self.groups)


def split_bert_qkv(model: nn.Module) -> None:
    """Replace each ``BertSelfAttention``'s fused QKV projection with three matmuls.

    The fused output has three consumers needing different layouts, so torch-spyre
    writes it to HBM and Q, K and V each read the whole buffer back
    (https://github.com/torch-spyre/torch-spyre/issues/6566). Runs on the host, on
    the transposed weights, before the move to Spyre.
    """
    count = 0
    for module in model.modules():
        if not isinstance(module, BertSelfAttention):
            continue
        proj = getattr(module, "qkv_proj", None)
        if proj is None or type(proj.quant_method) is not SpyreUnquantizedLinearMethod:
            continue
        if proj.weight.device.type != "cpu":
            continue
        sizes = [module.q_size, module.kv_size, module.kv_size]
        proj.quant_method = _SplitQKVLinearMethod(sizes)
        # Initial loading already transposed the weight. Retain the projection
        # and its bias so vLLM's checkpoint mapper and reload metadata stay valid.
        proj.quant_method.build_weight_t(proj, cast(torch.Tensor, proj.weight).data.t())
        module.forward = _split_qkv_forward.__get__(module)  # ty: ignore[invalid-assignment]
        count += 1
    if count:
        logger.info("Split the fused QKV projection of %d BertSelfAttention layers.", count)
        _group_heads(model)


# Head groups: where torch-spyre's SDPA planner KV-tiles a rectangle's attention but runs half the
# heads untiled, two groups with their own Q/K/V matmuls and out-proj rows keep Q, K, V out of HBM.
# Remove once the planner picks the faster plan itself (torch-spyre/torch-spyre#6567).
_GROUPS = 2


def head_groups(heads: int, kv_heads: int) -> tuple[tuple[int, int], ...]:
    """``(heads, kv_heads)`` of each head group. The own kernel takes uneven halves of an odd
    head count; the planner rule keeps equal ones."""
    if envs.SPYRE_ENCODER_OWN_ATTN and heads == kv_heads and heads > 1:
        first = (heads + 1) // 2
        return ((first, first), (heads - first, heads - first))
    if heads % _GROUPS or kv_heads % _GROUPS:
        return ()
    return ((heads // _GROUPS, kv_heads // _GROUPS),) * _GROUPS


def sdpa_plan(
    width: int,
    extent: int,
    heads: int,
    kv_heads: int,
    head_dim: int,
    mask_shape: tuple[int, ...] | None = None,
) -> tuple[int, int, int, int]:
    """torch-spyre's SDPA tiling for an encoder rectangle: ``(kv_blocks, q_tiles, head_tiles,
    batch_tiles)``. The mask defaults to the rectangle's key-pad ``[W, 1, 1, E]``."""
    from torch_spyre._inductor import config, decompositions

    q, kv = width * heads * extent * head_dim, width * kv_heads * extent * head_dim
    plan = decompositions._select_sdpa_tiling(
        batch_size=width,
        num_heads=heads,
        num_kvheads=kv_heads,
        max_seqlen_q=extent,
        max_seqlen_kv=extent,
        head_dim=head_dim,
        element_size=2,
        num_cores=config.sencores,
        lx_budget_bytes=decompositions._sdpa_lx_budget_bytes(),
        mask_shapes=(mask_shape or (width, 1, 1, extent),),
        # The view(B, L, H, D).transpose(1, 2) head axis is never dense: head tiles stage via HBM.
        head_tile_staging_bytes=2 * (q + 2 * kv) * 2,
    )
    return (plan.num_kv_blocks, plan.num_q_tiles, plan.num_head_tiles, plan.num_batch_tiles)


def _kv_tiled(width: int, extent: int, heads: int, kv_heads: int, head_dim: int) -> bool:
    return sdpa_plan(width, extent, heads, kv_heads, head_dim) != (1, 1, 1, 1)


def grouped_rectangles(
    rectangles, heads: int, kv_heads: int, head_dim: int
) -> frozenset[tuple[int, int]]:
    """The ``(width, extent)`` of each ``(extent, width)`` rectangle that head groups untile."""
    groups = head_groups(heads, kv_heads)
    if not groups:
        return frozenset()
    if envs.SPYRE_ENCODER_OWN_ATTN:
        # Our own rule, not the planner's plan: group every rectangle that does not fit untiled,
        # except one lane the kernel splits by heads itself, where the larger group fits untiled
        # or loops over keys on every lane at once. A group whose loop chunks its lanes is slower
        # than the whole step's loop.
        h, kv = groups[0]
        return frozenset(
            (width, extent)
            for extent, width in rectangles
            if not encoder_attn_fits_untiled(width, extent, heads, kv_heads)
            and not encoder_attn_head_pieces(width, extent, heads, kv_heads)
            and (
                encoder_attn_fits_untiled(width, extent, h, kv)
                or encoder_attn_fits_tiled(width, extent, h, kv, head_dim)
            )
        )
    return frozenset(
        (width, extent)
        for extent, width in rectangles
        if _kv_tiled(width, extent, heads, kv_heads, head_dim)
        and not _kv_tiled(width, extent, heads // _GROUPS, kv_heads // _GROUPS, head_dim)
    )


def _plan_head_groups(model: nn.Module, vllm_config: VllmConfig) -> None:
    """Record on each BertAttention the rectangles to run as head groups."""
    # Eager never inlines encoder attention. Each rank groups its own heads under the own kernel.
    if vllm_config.compilation_config.mode != CompilationMode.STOCK_TORCH_COMPILE or (
        get_tensor_model_parallel_world_size() > 1 and not envs.SPYRE_ENCODER_OWN_ATTN
    ):
        return
    from spyre_inference.v1.worker.spyre_shape_bucketer import encoder_rectangles

    try:
        rects = encoder_rectangles(vllm_config)
        for module in model.modules():
            if isinstance(module, BertAttention):
                sa = cast(BertSelfAttention, module.self)
                module.spyre_group_rects = grouped_rectangles(
                    rects, sa.num_heads, sa.num_kv_heads, sa.head_dim
                )
    except Exception as e:
        logger.warning_once("Encoder head groups disabled: %r", e)


def _group_slices(groups: tuple[tuple[int, int], ...], index: int, width: int) -> list[slice]:
    total = sum(g[index] for g in groups)
    edges = [0]
    for g in groups:
        edges.append(edges[-1] + g[index] * width // total)
    return [slice(a, b) for a, b in zip(edges, edges[1:])]


def _register_qkv_groups(proj: nn.Module, groups: tuple[tuple[int, int], ...]) -> None:
    for n in _QKV:
        w, b = getattr(proj, f"{n}_weight_t"), getattr(proj, f"{n}_bias")
        for g, cols in enumerate(_group_slices(groups, 0 if n == "q" else 1, w.shape[1])):
            proj.register_parameter(f"{n}_weight_t_{g}", _frozen(w.data[:, cols]))
            proj.register_parameter(f"{n}_bias_{g}", None if b is None else _frozen(b.data[cols]))


def _register_row_groups(dense: nn.Module, groups: tuple[tuple[int, int], ...]) -> None:
    wo = cast(torch.Tensor, dense.weight).data  # stored transposed: [q_size, hidden]
    for g, rows in enumerate(_group_slices(groups, 0, wo.shape[0])):
        dense.register_parameter(f"weight_t_{g}", _frozen(wo[rows]))


class _GroupedRowsLinearMethod(SpyreUnquantizedLinearMethod):
    def __init__(self, groups: tuple[tuple[int, int], ...]) -> None:
        super().__init__()
        self.groups = groups

    def build_weight_t(self, layer: nn.Module, w: torch.Tensor) -> None:
        super().build_weight_t(layer, w)
        _register_row_groups(layer, self.groups)


def _grouped_forward(self, hidden_states: torch.Tensor) -> torch.Tensor:
    sa, so = self.self, self.output
    mask = encoder_grid().mask
    if (
        mask is None
        or not encoder_inline_active()
        or (mask.shape[0], mask.shape[-1]) not in self.spyre_group_rects
    ):
        return so(sa(hidden_states), hidden_states)
    proj, d = sa.qkv_proj, sa.head_dim
    parts = []
    for g, (heads, kv_heads) in enumerate(self.spyre_head_groups):
        q, k, v = (
            spyre_linear_t(
                hidden_states, getattr(proj, f"{n}_weight_t_{g}"), getattr(proj, f"{n}_bias_{g}")
            )
            for n in _QKV
        )
        a = _encoder_rect_kernel(
            q.view(-1, heads, d),
            k.view(-1, kv_heads, d),
            v.view(-1, kv_heads, d),
            mask,
            sa.attn.impl.scale,
            mask.shape[0],
            mask.shape[-1],
            heads,
            kv_heads,
            d,
        )
        parts.append(torch.matmul(a.reshape(-1, heads * d), getattr(so.dense, f"weight_t_{g}")))
    out = parts[0]
    for part in parts[1:]:
        out = out + part
    if get_tensor_model_parallel_world_size() > 1:
        out = tensor_model_parallel_all_reduce(out)
    if so.dense.bias is not None:
        out = out + so.dense.bias
    return so.LayerNorm(out + hidden_states)


def _group_heads(model: nn.Module) -> None:
    """Adds per-group weights next to the split ones (in-graph weight slices are slower).

    The groups are rebuilt by each projection's quant method, so in-place reload refreshes them.
    """
    count, rects = 0, set[tuple[int, int]]()
    for module in model.modules():
        if not isinstance(module, BertAttention) or not getattr(module, "spyre_group_rects", None):
            continue
        sa = cast(BertSelfAttention, module.self)
        proj, dense = sa.qkv_proj, module.output.dense
        groups = head_groups(sa.num_heads, sa.num_kv_heads)
        if (
            not groups
            or type(proj.quant_method) is not _SplitQKVLinearMethod
            or type(dense.quant_method) is not SpyreUnquantizedLinearMethod
        ):
            continue
        module.spyre_head_groups = groups  # ty: ignore[invalid-assignment]
        proj.quant_method.groups = groups
        _register_qkv_groups(proj, groups)
        dense.quant_method = _GroupedRowsLinearMethod(groups)
        _register_row_groups(dense, groups)
        module.forward = _grouped_forward.__get__(module)  # ty: ignore[invalid-assignment]
        rects.update(cast(frozenset, module.spyre_group_rects))
        count += 1
    if count:
        logger.info(
            "Encoder attention of %d BertAttention layers runs as head groups %s on rectangles %s.",
            count,
            groups,
            sorted(rects),
        )


def _frozen(t: torch.Tensor) -> nn.Parameter:
    return nn.Parameter(t.contiguous(), requires_grad=False)


class SpyreSplitQKVMixin:
    """Run ``split_bert_qkv`` from vLLM's model-level post-load hook, which follows the
    per-layer weight transpose and precedes the runner's move to Spyre."""

    def __init__(self, *, vllm_config: VllmConfig, prefix: str = "", **kwargs) -> None:
        super().__init__(vllm_config=vllm_config, prefix=prefix, **kwargs)  # ty: ignore[unknown-argument]
        _plan_head_groups(cast(nn.Module, self), vllm_config)

    def process_weights_after_loading(self) -> None:
        split_bert_qkv(cast(nn.Module, self))

    def load_weights(self, weights):
        loaded = super().load_weights(weights)
        if loaded is not None:
            for prefix, module in cast(nn.Module, self).named_modules():
                method = getattr(module, "quant_method", None)
                if isinstance(method, _SplitQKVLinearMethod | _GroupedRowsLinearMethod):
                    loaded.update(
                        f"{prefix}.{name}"
                        for name, _ in module.named_parameters(recurse=False)
                        if f"{prefix}.{'bias' if 'bias' in name else 'weight'}" in loaded
                    )
        return loaded


class SpyreBertEmbedding(CompileOutermost, SpyreTokenTypeEmbedding, BertEmbedding):
    """``BertEmbedding`` reading segment ids from the side buffer."""


class SpyreBertEmbeddingMixin:
    """Inject the Spyre embedding through ``BertEmbeddingModel._build_model``."""

    def _build_model(self, vllm_config: VllmConfig, prefix: str = "") -> BertModel:
        return BertModel(vllm_config=vllm_config, prefix=prefix, embedding_class=SpyreBertEmbedding)


class SpyreBertEmbeddingModel(SpyreSplitQKVMixin, SpyreBertEmbeddingMixin, BertEmbeddingModel):
    pass


class SpyreBertSpladeSparseEmbeddingModel(
    SpyreSplitQKVMixin, SpyreBertEmbeddingMixin, BertSpladeSparseEmbeddingModel
):
    pass


class SpyreBertForSequenceClassification(
    SpyreSplitQKVMixin, SpyreTokenTypeModel, BertForSequenceClassification
):
    spyre_embedding_class = SpyreBertEmbedding


class SpyreBertForTokenClassification(
    SpyreSplitQKVMixin, SpyreTokenTypeModel, BertForTokenClassification
):
    spyre_embedding_class = SpyreBertEmbedding


class SpyreBertForMaskedLM(SpyreSplitQKVMixin, SpyreTokenTypeModel, BertForMaskedLM):
    spyre_embedding_class = SpyreBertEmbedding
