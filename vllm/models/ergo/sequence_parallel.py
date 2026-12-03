# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Token-sharded residual stream of Ergo.

Every TP rank holds rows `[rank * L, (rank + 1) * L)` of the batch padded to
`L * tp_size` rows, `L = cdiv(num_tokens, tp_size)`. The padding rows trail the
last rank's shard and never reach attention.

These helpers take no traced Python branch on the token count: vLLM drops
Dynamo guards, so a branch would stay fixed at the traced size. The
collectives run as opaque custom ops that pad and pick the custom
(MNNVL Lamport / custom all-reduce) or NCCL kernel at run time. With
`init_all_gather_fusion` the attention's all-gather takes `wqkv`, and
prefill-sized batches overlap the gather with that GEMM; with
`init_reduce_scatter_fusion` the reduce-scatter takes `wo`, and prefill-sized
batches run both in one GEMM-RS kernel.
"""

import os
from typing import TYPE_CHECKING

import torch
import torch.nn.functional as F

import vllm.envs as envs
from vllm.config import VllmConfig
from vllm.distributed import (
    get_tensor_model_parallel_rank,
    get_tensor_model_parallel_world_size,
)
from vllm.logger import init_logger
from vllm.model_executor.layers.linear import LinearBase
from vllm.models.common.ops import sequence_parallel as common_sp
from vllm.platforms import current_platform
from vllm.utils.math_utils import cdiv
from vllm.utils.torch_utils import direct_register_custom_op

if TYPE_CHECKING:
    from vllm.model_executor.kernels.linear.cute_dsl.gemm_rs_ar import GemmRsAr

logger = init_logger(__name__)


def use_sequence_parallel_residual(vllm_config: VllmConfig) -> bool:
    """Whether the residual stream is token-sharded: Ergo on MegaMoE under
    expert parallelism with TP > 1, unless
    `VLLM_DISABLE_ERGO_SEQUENCE_PARALLEL_RESIDUAL` is set."""
    parallel_config = vllm_config.parallel_config
    return (
        not envs.VLLM_DISABLE_ERGO_SEQUENCE_PARALLEL_RESIDUAL
        and vllm_config.kernel_config.moe_backend == "deep_gemm_mega_moe"
        and parallel_config.enable_expert_parallel
        and parallel_config.tensor_parallel_size > 1
    )


def pad_rows(x: torch.Tensor, tp_size: int, value: float = 0.0) -> torch.Tensor:
    """`x` with rows appended up to a multiple of `tp_size`."""
    pad = (-x.shape[0]) % tp_size
    return F.pad(x, (0, 0) * (x.ndim - 1) + (0, pad), value=value)


def shard_rows(x: torch.Tensor, tp_size: int, tp_rank: int) -> torch.Tensor:
    """Rank `tp_rank`'s rows of `x` padded to a multiple of `tp_size`."""
    x = pad_rows(x, tp_size)
    chunk = x.shape[0] // tp_size
    return x[tp_rank * chunk : (tp_rank + 1) * chunk]


def write_shard_padding_mask(
    out: torch.Tensor,
    is_padding: torch.Tensor | None,
    num_tokens: int,
    tp_size: int,
    tp_rank: int,
) -> torch.Tensor:
    """Write rank `tp_rank`'s slice of a `num_tokens`-row padding mask (no
    padding when `is_padding` is None) into `out` and return it; the rows added
    to reach a multiple of `tp_size` are padding. Branches on `num_tokens`, so
    it runs outside the compiled forward."""
    chunk = cdiv(num_tokens, tp_size)
    assert chunk <= out.shape[0]
    start = min(tp_rank * chunk, num_tokens)
    num_real = min(chunk, num_tokens - start)
    shard = out[:chunk]
    shard[num_real:].fill_(True)
    if is_padding is None:
        shard[:num_real].fill_(False)
    else:
        shard[:num_real].copy_(is_padding[start : start + num_real])
    return shard


def sp_shard(x: torch.Tensor) -> torch.Tensor:
    return shard_rows(
        x, get_tensor_model_parallel_world_size(), get_tensor_model_parallel_rank()
    )


def _reduce_scatter_fake(x: torch.Tensor) -> torch.Tensor:
    tp_size = get_tensor_model_parallel_world_size()
    return x.new_empty((cdiv(x.shape[0], tp_size), *x.shape[1:]))


def _all_gather_fake(x: torch.Tensor) -> torch.Tensor:
    tp_size = get_tensor_model_parallel_world_size()
    return x.new_empty((x.shape[0] * tp_size, *x.shape[1:]))


direct_register_custom_op(
    op_name="ergo_sp_reduce_scatter",
    op_func=common_sp.sp_reduce_scatter,
    fake_impl=_reduce_scatter_fake,
)
direct_register_custom_op(
    op_name="ergo_sp_all_gather",
    op_func=common_sp.sp_all_gather,
    fake_impl=_all_gather_fake,
)


def sp_reduce_scatter(x: torch.Tensor) -> torch.Tensor:
    """This rank's shard of the sum of every rank's partial `x`; rows are
    padded with zeros to a multiple of the TP size first."""
    return torch.ops.vllm.ergo_sp_reduce_scatter(x)


def sp_all_gather(x: torch.Tensor, num_tokens: int | None = None) -> torch.Tensor:
    """Every rank's shard, concatenated; the first `num_tokens` rows when
    given, else with the padding rows."""
    gathered = torch.ops.vllm.ergo_sp_all_gather(x)
    return gathered if num_tokens is None else gathered[:num_tokens]


_fused_all_gather_min_rows: int | None = None
# Makes torch route (2048, 4096] gathered rows to `_async_input_mm`, a
# different GEMM than the unfused path's, not covered by the bit-identity test.
_TORCH_NATIVE_ASYNC_TP_ENV = "TORCH_SYMM_MEM_ENABLE_NATIVE_ASYNC_TP"


def init_all_gather_fusion(vllm_config: VllmConfig, hidden_size: int) -> bool:
    """Sets the all-gather fused into `wqkv` up for the token-sharded stream
    from `VLLM_ERGO_SP_FUSED_ALL_GATHER_MIN_ROWS` gathered rows (0: off) and
    reserves its symmetric-memory workspace for the largest batch. Collective
    over the TP group.

    Returns:
        Whether the attention's all-gather takes `wqkv`.

    """
    global _fused_all_gather_min_rows
    _fused_all_gather_min_rows = None
    min_rows = envs.VLLM_ERGO_SP_FUSED_ALL_GATHER_MIN_ROWS
    if min_rows < 0:
        raise ValueError(
            "VLLM_ERGO_SP_FUSED_ALL_GATHER_MIN_ROWS must be a row count or 0, "
            f"got {min_rows}."
        )
    tp_size = get_tensor_model_parallel_world_size()
    max_tokens = vllm_config.scheduler_config.max_num_batched_tokens
    max_rows = cdiv(max_tokens, tp_size) * tp_size
    if (
        min_rows == 0
        or max_rows < min_rows
        or not use_sequence_parallel_residual(vllm_config)
        or vllm_config.parallel_config.use_ubatching
        # The fused GEMMs run per gathered shard, chosen by size.
        or envs.VLLM_BATCH_INVARIANT
        or not current_platform.is_cuda()
        or vllm_config.model_config.dtype != torch.bfloat16
        or not common_sp._has_fused_all_gather_matmul()
    ):
        return False
    if _TORCH_NATIVE_ASYNC_TP_ENV in os.environ:
        logger.warning_once(
            "Ergo keeps the all-gather unfused: %s is set.", _TORCH_NATIVE_ASYNC_TP_ENV
        )
        return False
    _fused_all_gather_min_rows = min_rows
    logger.info_once("Ergo all-gather fused into wqkv from %d gathered rows.", min_rows)
    # The need peaks at the largest batch or, when torch gathers with
    # multimem, at the multimem row limit.
    common_sp.reserve_symm_mem_workspace(
        max(
            common_sp.all_gather_matmul_workspace_bytes(
                rows // tp_size, hidden_size, 2, return_gathered=False
            )
            for rows in (
                max_rows,
                min(max_rows, common_sp.MULTIMEM_ALL_GATHER_MATMUL_MAX_ROWS),
            )
        )
    )
    return True


def all_gather_linear(
    x: torch.Tensor, weight: torch.Tensor, num_tokens: int, skinny: bool = False
) -> torch.Tensor:
    """The first `num_tokens` rows of `common_sp.sp_all_gather(x)` times
    `weight.T`, with the layer's GEMM (`skinny`: its skinny-GEMM plan); from
    the fused threshold on, the gather overlaps cuBLAS GEMMs."""
    min_rows = _fused_all_gather_min_rows
    if (
        min_rows is not None
        and x.shape[0] * get_tensor_model_parallel_world_size() >= min_rows
        and common_sp.fits_symm_mem_workspace(
            common_sp.all_gather_matmul_workspace_bytes(
                x.shape[0], x.shape[1], x.element_size(), return_gathered=False
            )
        )
    ):
        out = common_sp.sp_all_gather_matmul(x, weight, return_gathered=False)
        return out[:num_tokens]
    gathered = common_sp.sp_all_gather(x)[:num_tokens]
    if skinny:
        return torch.ops.vllm.cuda_skinny_unquantized_gemm(gathered, weight)
    return F.linear(gathered, weight)


def _all_gather_linear_fake(
    x: torch.Tensor, weight: torch.Tensor, num_tokens: int, skinny: bool = False
) -> torch.Tensor:
    return x.new_empty((num_tokens, weight.shape[0]))


direct_register_custom_op(
    op_name="ergo_sp_all_gather_linear",
    op_func=all_gather_linear,
    fake_impl=_all_gather_linear_fake,
)


def sp_all_gather_linear(
    x: torch.Tensor, layer: LinearBase, num_tokens: int
) -> torch.Tensor:
    """`all_gather_linear` with an unquantized linear `layer`, as a graph op."""
    return torch.ops.vllm.ergo_sp_all_gather_linear(
        x, layer.weight, num_tokens, getattr(layer, "use_skinny_gemm", False)
    )


_fused_reduce_scatter_min_rows: int | None = None
# The `wo` layers bound to the GEMM-RS kernel, by prefix: the custom op's
# schema cannot carry the module, and `GemmRsAr.apply` takes it.
_reduce_scatter_projections: dict[str, tuple[LinearBase, "GemmRsAr"]] = {}


def init_reduce_scatter_fusion(vllm_config: VllmConfig, hidden_size: int) -> bool:
    """With `VLLM_ENABLE_GEMM_RS`, sets the token-sharded reduce-scatter up to
    run fused with the attention's `wo` (the SM100 GEMM-RS kernel) from
    `VLLM_ERGO_SP_FUSED_REDUCE_SCATTER_MIN_ROWS` tokens, and allocates the
    kernel's multicast workspace for the largest batch. Collective over the
    TP group.

    Returns:
        Whether `bind_linear_reduce_scatter` may bind `wo` layers.

    """
    global _fused_reduce_scatter_min_rows
    _fused_reduce_scatter_min_rows = None
    _reduce_scatter_projections.clear()
    if (
        not envs.VLLM_ENABLE_GEMM_RS
        or not use_sequence_parallel_residual(vllm_config)
        # The kernel's reduction order differs from the plain path's.
        or envs.VLLM_BATCH_INVARIANT
    ):
        return False
    min_rows = envs.VLLM_ERGO_SP_FUSED_REDUCE_SCATTER_MIN_ROWS
    if min_rows <= 0:
        raise ValueError(
            "VLLM_ERGO_SP_FUSED_REDUCE_SCATTER_MIN_ROWS must be positive, "
            f"got {min_rows}."
        )
    if vllm_config.scheduler_config.max_num_batched_tokens < min_rows:
        return False
    from vllm.model_executor.kernels.linear.cute_dsl.gemm_rs_ar import (
        maybe_init_gemm_rs_ar,
    )

    if not maybe_init_gemm_rs_ar(vllm_config, N=hidden_size, all_reduce=False):
        return False
    _fused_reduce_scatter_min_rows = min_rows
    return True


def bind_linear_reduce_scatter(layer: LinearBase, prefix: str) -> bool:
    """Binds `layer` to the GEMM-RS kernel under `prefix` if the kernel can
    run it; call before weight loading."""
    from vllm.model_executor.kernels.linear.cute_dsl.gemm_rs_ar import (
        get_gemm_rs_ar,
    )

    gemm_rs = get_gemm_rs_ar()
    if not gemm_rs.can_run(layer):
        gemm_rs.warn_incompatible_projection()
        return False
    _reduce_scatter_projections[prefix] = (layer, gemm_rs)
    return True


def linear_reduce_scatter(x: torch.Tensor, layer_name: str) -> torch.Tensor:
    """`common_sp.sp_reduce_scatter` of the bound layer's output for `x`;
    from the fused threshold on, one GEMM-RS kernel: each rank's BF16
    partial, summed in FP32 by multimem loads and rounded once."""
    layer, gemm_rs = _reduce_scatter_projections[layer_name]
    min_rows = _fused_reduce_scatter_min_rows
    if min_rows is not None and min_rows <= x.shape[0] <= gemm_rs.max_M:
        return gemm_rs.apply(x.contiguous(), layer)
    output, _ = layer(x)
    return common_sp.sp_reduce_scatter(output)


def _linear_reduce_scatter_fake(x: torch.Tensor, layer_name: str) -> torch.Tensor:
    layer, _ = _reduce_scatter_projections[layer_name]
    tp_size = get_tensor_model_parallel_world_size()
    return x.new_empty((cdiv(x.shape[0], tp_size), layer.weight.shape[0]))


direct_register_custom_op(
    op_name="ergo_sp_linear_reduce_scatter",
    op_func=linear_reduce_scatter,
    fake_impl=_linear_reduce_scatter_fake,
)


def sp_linear_reduce_scatter(x: torch.Tensor, layer_name: str) -> torch.Tensor:
    """`linear_reduce_scatter` as a graph op."""
    return torch.ops.vllm.ergo_sp_linear_reduce_scatter(x, layer_name)
