# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Ergo MoE finalize: RMS-normalize each route with its expert's scale, then
take the weighted top-k sum."""

import torch

from vllm.model_executor.layers.fused_moe.moe_output import UnfinalizedMoEOutput
from vllm.triton_utils import tl, triton
from vllm.utils.torch_utils import direct_register_custom_op


@triton.jit
def _expert_rmsnorm_weighted_sum_kernel(
    rows_ptr,
    rows_stride,
    permuted_idx_ptr,
    topk_ids_ptr,
    expert_map_ptr,
    weights_ptr,
    scales_ptr,
    scales_stride,
    out_ptr,
    out_stride,
    hidden_size,
    eps,
    TOP_K: tl.constexpr,
    HAS_EXPERT_MAP: tl.constexpr,
    BLOCK: tl.constexpr,
):
    token = tl.program_id(0).to(tl.int64)
    cols = tl.arange(0, BLOCK)
    mask = cols < hidden_size
    acc = tl.zeros([BLOCK], dtype=tl.float32)
    for slot in range(TOP_K):
        row = tl.load(permuted_idx_ptr + token * TOP_K + slot)
        if row >= 0:
            expert = tl.load(topk_ids_ptr + token * TOP_K + slot)
            if HAS_EXPERT_MAP:
                expert = tl.load(expert_map_ptr + expert)
            expert = expert.to(tl.int64)
            x = tl.load(
                rows_ptr + row.to(tl.int64) * rows_stride + cols, mask=mask, other=0.0
            ).to(tl.float32)
            rstd = tl.rsqrt(tl.sum(x * x, axis=0) / hidden_size + eps)
            scale = tl.load(scales_ptr + expert * scales_stride + cols, mask=mask)
            normed = (x * rstd * scale).to(tl.bfloat16).to(tl.float32)
            weight = tl.load(weights_ptr + token * TOP_K + slot).to(tl.float32)
            acc += normed * weight
    tl.store(
        out_ptr + token * out_stride + cols,
        acc.to(out_ptr.dtype.element_ty),
        mask=mask,
    )


def expert_rmsnorm_weighted_sum(
    unfinalized: UnfinalizedMoEOutput,
    scales: torch.Tensor,
    expert_map: torch.Tensor | None,
    eps: float,
    output: torch.Tensor,
) -> None:
    """`output[t] = sum_k w[t,k] * bf16(rms_norm(row(t,k), scales[s(t,k)]))`,
    accumulated in fp32 over the local routes of token `t`, where `s` is the
    local expert slot of route `(t, k)`.

    Args:
        unfinalized: GEMM2 rows with the permute map (-1 = remote route),
            route weights and global physical expert ids.
        scales: `[num_local_experts, hidden]` fp32 per-expert norm scales.
        expert_map: global physical expert id -> local slot; None when every expert
            is local.
        eps: RMSNorm epsilon.
        output: `[num_tokens, hidden]` destination.

    """
    rows = unfinalized.gemm2_permuted
    permuted_idx = unfinalized.expanded_idx_to_permuted_idx
    topk_ids = unfinalized.topk_ids
    assert topk_ids is not None
    num_tokens, top_k = permuted_idx.shape
    hidden_size = rows.shape[-1]
    if num_tokens == 0:
        return
    assert rows.stride(-1) == 1 and scales.stride(-1) == 1 and output.stride(-1) == 1
    _expert_rmsnorm_weighted_sum_kernel[(num_tokens,)](
        rows,
        rows.stride(0),
        permuted_idx.contiguous(),
        topk_ids.contiguous(),
        topk_ids if expert_map is None else expert_map,
        unfinalized.expert_weights.contiguous(),
        scales,
        scales.stride(0),
        output,
        output.stride(0),
        hidden_size,
        eps,
        TOP_K=top_k,
        HAS_EXPERT_MAP=expert_map is not None,
        BLOCK=triton.next_power_of_2(hidden_size),
        num_warps=8,
    )


def expert_rmsnorm_weighted_sum_native(
    unfinalized: UnfinalizedMoEOutput,
    scales: torch.Tensor,
    expert_map: torch.Tensor | None,
    eps: float,
    output: torch.Tensor,
) -> None:
    """Torch reference of `expert_rmsnorm_weighted_sum`."""
    rows = unfinalized.gemm2_permuted
    permuted_idx = unfinalized.expanded_idx_to_permuted_idx.long()
    topk_ids = unfinalized.topk_ids
    assert topk_ids is not None
    is_local = permuted_idx >= 0
    slots = topk_ids.long().clamp(min=0)
    if expert_map is not None:
        slots = expert_map.long()[slots].clamp(min=0)
    routes = rows[permuted_idx.clamp(min=0)].float()
    rstd = torch.rsqrt(routes.square().mean(-1, keepdim=True) + eps)
    normed = (routes * rstd * scales[slots]).to(torch.bfloat16)
    weights = unfinalized.expert_weights.float().masked_fill(~is_local, 0.0)
    normed = normed.float().masked_fill(~is_local[..., None], 0.0)
    output.copy_((normed * weights[..., None]).sum(1))


@triton.jit
def _residual_norm_kernel(
    branch_ptr,
    shared_ptr,
    shared_scale_ptr,
    post_weight_ptr,
    branch_coef_ptr,
    residual_coef_ptr,
    residual_ptr,
    next_weight_ptr,
    residual_out_ptr,
    next_input_ptr,
    hidden_size,
    eps,
    HAS_SHARED: tl.constexpr,
    BLOCK: tl.constexpr,
):
    row = tl.program_id(0).to(tl.int64)
    cols = tl.arange(0, BLOCK)
    mask = cols < hidden_size
    offs = row * hidden_size + cols
    branch = tl.load(branch_ptr + offs, mask=mask, other=0.0).to(tl.float32)
    if HAS_SHARED:
        shared = tl.load(shared_ptr + offs, mask=mask, other=0.0).to(tl.float32)
        shared_scale = tl.load(shared_scale_ptr + cols, mask=mask, other=0.0)
        rms = tl.sqrt(tl.sum(shared * shared, axis=0) / hidden_size + eps)
        shared = (shared / rms * shared_scale).to(tl.bfloat16).to(tl.float32)
        branch = (branch + shared).to(tl.bfloat16).to(tl.float32)
    post_weight = tl.load(post_weight_ptr + cols, mask=mask, other=0.0)
    rstd = tl.rsqrt(tl.sum(branch * branch, axis=0) / hidden_size + eps)
    branch = branch * rstd * post_weight
    residual = tl.load(residual_ptr + offs, mask=mask, other=0.0)
    branch_coef = tl.load(branch_coef_ptr + cols, mask=mask, other=0.0)
    residual_coef = tl.load(residual_coef_ptr + cols, mask=mask, other=0.0)
    residual = branch_coef * branch + residual_coef * residual
    tl.store(residual_out_ptr + offs, residual, mask=mask)
    next_weight = tl.load(next_weight_ptr + cols, mask=mask, other=0.0)
    rstd = tl.rsqrt(tl.sum(residual * residual, axis=0) / hidden_size + eps)
    tl.store(
        next_input_ptr + offs,
        (residual * rstd * next_weight).to(next_input_ptr.dtype.element_ty),
        mask=mask,
    )


def _residual_norm_impl(
    branch: torch.Tensor,
    shared: torch.Tensor | None,
    shared_scale: torch.Tensor | None,
    post_weight: torch.Tensor,
    branch_coef: torch.Tensor,
    residual_coef: torch.Tensor,
    residual: torch.Tensor,
    next_weight: torch.Tensor,
    eps: float,
    residual_out: torch.Tensor,
    next_input: torch.Tensor,
) -> None:
    num_tokens, hidden_size = residual.shape
    if num_tokens == 0:
        return
    _residual_norm_kernel[(num_tokens,)](
        branch,
        shared,
        shared_scale,
        post_weight,
        branch_coef,
        residual_coef,
        residual,
        next_weight,
        residual_out,
        next_input,
        hidden_size,
        eps,
        HAS_SHARED=shared is not None,
        BLOCK=triton.next_power_of_2(hidden_size),
        num_warps=16,
    )


def _residual_norm_fake(*args, **kwargs) -> None:
    return None


direct_register_custom_op(
    op_name="ergo_residual_norm",
    op_func=_residual_norm_impl,
    mutates_args=["residual_out", "next_input"],
    fake_impl=_residual_norm_fake,
)


def residual_norm(
    branch: torch.Tensor,
    residual: torch.Tensor,
    post_weight: torch.Tensor,
    branch_coef: torch.Tensor,
    residual_coef: torch.Tensor,
    next_weight: torch.Tensor,
    eps: float,
    shared: torch.Tensor | None = None,
    shared_scale: torch.Tensor | None = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    """One Ergo sublayer boundary, per row and in fp32:

    `branch = rms_norm(bf16(branch + bf16(shared / rms(shared) * shared_scale)))`
    (the shared term only when given), `residual = branch_coef * branch *
    post_weight + residual_coef * residual`, and the next projection input
    `bf16(rms_norm(residual) * next_weight)`.

    Returns:
        The new fp32 residual and the next projection input in `branch`'s
        dtype.

    """
    residual_out = torch.empty_like(residual)
    next_input = torch.empty_like(branch)
    torch.ops.vllm.ergo_residual_norm(
        branch.contiguous(),
        None if shared is None else shared.contiguous(),
        shared_scale,
        post_weight,
        branch_coef,
        residual_coef,
        residual.contiguous(),
        next_weight,
        eps,
        residual_out,
        next_input,
    )
    return residual_out, next_input


def residual_norm_native(
    branch: torch.Tensor,
    residual: torch.Tensor,
    post_weight: torch.Tensor,
    branch_coef: torch.Tensor,
    residual_coef: torch.Tensor,
    next_weight: torch.Tensor,
    eps: float,
    shared: torch.Tensor | None = None,
    shared_scale: torch.Tensor | None = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Torch reference of `residual_norm`."""
    branch = branch.float()
    if shared is not None:
        assert shared_scale is not None
        s = shared.float()
        s = s / torch.sqrt(s.square().mean(-1, keepdim=True) + eps) * shared_scale
        branch = (branch + s.to(torch.bfloat16).float()).to(torch.bfloat16).float()
    branch = torch.nn.functional.rms_norm(branch, post_weight.shape, post_weight, eps)
    residual = branch_coef * branch + residual_coef * residual
    next_input = torch.nn.functional.rms_norm(
        residual, next_weight.shape, next_weight, eps
    )
    return residual, next_input.to(torch.bfloat16)


@triton.jit(do_not_specialize=["num_tokens"])
def _qk_norm_rope_kernel(
    qkv_ptr,
    qkv_stride,
    positions_ptr,
    q_weight_ptr,
    k_weight_ptr,
    cos_sin_ptr,
    cos_sin_stride,
    q_out_ptr,
    k_out_ptr,
    num_tokens,
    eps,
    NUM_Q_HEADS: tl.constexpr,
    NUM_KV_HEADS: tl.constexpr,
    HEAD_DIM: tl.constexpr,
    BLOCK_T: tl.constexpr,
):
    head = tl.program_id(1)
    is_q = head < NUM_Q_HEADS
    half: tl.constexpr = HEAD_DIM // 2
    pairs = tl.arange(0, half)[None, :]
    tokens = tl.program_id(0) * BLOCK_T + tl.arange(0, BLOCK_T)
    token_mask = tokens < num_tokens
    mask = token_mask[:, None]
    tok64 = tokens.to(tl.int64)[:, None]
    # RoPE rotates interleaved pairs (2i, 2i + 1).
    row = qkv_ptr + tok64 * qkv_stride + head * HEAD_DIM + 2 * pairs
    x0 = tl.load(row, mask=mask, other=0.0).to(tl.float32)
    x1 = tl.load(row + 1, mask=mask, other=0.0).to(tl.float32)
    w_ptr = tl.where(is_q, q_weight_ptr, k_weight_ptr) + 2 * pairs
    w0 = tl.load(w_ptr).to(tl.float32)
    w1 = tl.load(w_ptr + 1).to(tl.float32)
    sum_sq = tl.sum(x0 * x0, axis=1) + tl.sum(x1 * x1, axis=1)
    rms = tl.sqrt(sum_sq / HEAD_DIM + eps)[:, None]
    out_ty = q_out_ptr.dtype.element_ty
    n0 = (x0 / rms * w0).to(out_ty).to(tl.float32)
    n1 = (x1 / rms * w1).to(out_ty).to(tl.float32)
    pos = tl.load(positions_ptr + tokens, mask=token_mask, other=0)
    cs = cos_sin_ptr + pos.to(tl.int64)[:, None] * cos_sin_stride + pairs
    cos = tl.load(cs, mask=mask, other=0.0).to(tl.float32)
    sin = tl.load(cs + half, mask=mask, other=0.0).to(tl.float32)
    r0 = n0 * cos - n1 * sin
    n1 = n1 * cos + n0 * sin
    n0 = r0
    q_out = q_out_ptr + (tok64 * NUM_Q_HEADS + head) * HEAD_DIM + 2 * pairs
    k_head = head - NUM_Q_HEADS
    k_out = k_out_ptr + (tok64 * NUM_KV_HEADS + k_head) * HEAD_DIM + 2 * pairs
    tl.store(q_out, n0.to(out_ty), mask=mask & is_q)
    tl.store(q_out + 1, n1.to(out_ty), mask=mask & is_q)
    tl.store(k_out, n0.to(out_ty), mask=mask & ~is_q)
    tl.store(k_out + 1, n1.to(out_ty), mask=mask & ~is_q)


def _qk_norm_rope_impl(
    qkv: torch.Tensor,
    positions: torch.Tensor,
    q_weight: torch.Tensor,
    k_weight: torch.Tensor,
    cos_sin_cache: torch.Tensor,
    eps: float,
    q_out: torch.Tensor,
    k_out: torch.Tensor,
) -> None:
    num_tokens = qkv.shape[0]
    if num_tokens == 0:
        return
    head_dim = q_weight.shape[0]
    num_q_heads = q_out.shape[-1] // head_dim
    num_kv_heads = k_out.shape[-1] // head_dim
    assert qkv.stride(-1) == 1
    assert head_dim & (head_dim - 1) == 0, "head_dim must be a power of two"
    assert cos_sin_cache.device == qkv.device
    assert cos_sin_cache.shape[-1] == head_dim, "partial RoPE unsupported"
    block_t = 16
    grid = (triton.cdiv(num_tokens, block_t), num_q_heads + num_kv_heads)
    _qk_norm_rope_kernel[grid](
        qkv,
        qkv.stride(0),
        positions,
        q_weight,
        k_weight,
        cos_sin_cache,
        cos_sin_cache.stride(0),
        q_out,
        k_out,
        num_tokens,
        eps,
        NUM_Q_HEADS=num_q_heads,
        NUM_KV_HEADS=num_kv_heads,
        HEAD_DIM=head_dim,
        BLOCK_T=block_t,
        num_warps=4,
    )


def _qk_norm_rope_fake(*args, **kwargs) -> None:
    return None


direct_register_custom_op(
    op_name="ergo_qk_norm_rope",
    op_func=_qk_norm_rope_impl,
    mutates_args=["q_out", "k_out"],
    fake_impl=_qk_norm_rope_fake,
)


def qk_norm_rope(
    qkv: torch.Tensor,
    positions: torch.Tensor,
    q_weight: torch.Tensor,
    k_weight: torch.Tensor,
    eps: float,
    cos_sin_cache: torch.Tensor,
    num_q_heads: int,
    num_kv_heads: int,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Per-head q/k RMSNorm, then interleaved-pair RoPE, per head in fp32:

    `n = x / sqrt(mean(x²) + eps) * weight` rounded to `qkv`'s dtype, then
    `(n[2i], n[2i+1])` rotated in fp32 by `cos_sin_cache[position]`
    (`[cos | sin]`, each `head_dim // 2` wide, read in the cache's dtype) and
    rounded once.

    Args:
        qkv: `[T, (Hq + 2 * Hkv) * D]`, unit stride in the last dim.
        positions: int64 positions; only the first `T` are read.
        q_weight: `[D]` q norm weight.
        k_weight: `[D]` k norm weight.
        eps: RMSNorm epsilon.
        cos_sin_cache: `[max_position, D]`.
        num_q_heads: Hq.
        num_kv_heads: Hkv.

    Returns:
        q `[T, Hq * D]` and k `[T, Hkv * D]` in `qkv`'s dtype.

    """
    head_dim = q_weight.shape[0]
    num_tokens = qkv.shape[0]
    q_out = qkv.new_empty(num_tokens, num_q_heads * head_dim)
    k_out = qkv.new_empty(num_tokens, num_kv_heads * head_dim)
    torch.ops.vllm.ergo_qk_norm_rope(
        qkv, positions, q_weight, k_weight, cos_sin_cache, eps, q_out, k_out
    )
    return q_out, k_out
