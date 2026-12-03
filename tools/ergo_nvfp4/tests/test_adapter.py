# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Synthetic tests of the Ergo NVFP4 adapter helpers; need only torch."""

from dataclasses import dataclass

import pytest
import torch
from vllm_ergo_nvfp4.adapter import (
    NVFP4_EXPERT_RE,
    load_nvfp4_expert_tensor,
    make_route_ids_hook,
    make_route_recording_experts_cls,
    nvfp4_expert_param,
)

EPS = 1e-5


@dataclass
class Unfinalized:
    """Stand-in for the image's `UnfinalizedMoEOutput`."""

    gemm2_permuted: torch.Tensor
    expert_weights: torch.Tensor
    expanded_idx_to_permuted_idx: torch.Tensor
    topk_ids: torch.Tensor | None = None


def _expert_rmsnorm_weighted_sum(unfinalized, scales, expert_map, output):
    """Ergo's norm-then-sum: `out[t] = sum_k w * bf16(rms_norm(row) * scale)`."""
    idx = unfinalized.expanded_idx_to_permuted_idx.long()
    slots = unfinalized.topk_ids.long()
    if expert_map is not None:
        slots = expert_map[slots]
    rows = unfinalized.gemm2_permuted[idx.clamp(min=0)].float()
    rstd = torch.rsqrt(rows.square().mean(-1, keepdim=True) + EPS)
    normed = (rows * rstd * scales[slots.clamp(min=0)]).bfloat16().float()
    weights = unfinalized.expert_weights.float().masked_fill(idx < 0, 0.0)
    output.copy_((normed * weights[..., None]).sum(1))


class FakeTrtLlmExperts:
    """Mimics TRTLLM deferred finalize: rows grouped by local expert,
    unweighted, permute map only, no route ids."""

    post_gemm2_hook = None

    def __init__(self, expert_fns, expert_map):
        self.expert_fns = expert_fns
        self.expert_map = expert_map

    def _invoke_kernel(self, output, hidden_states, w1, w2, topk_weights, topk_ids,
                       *args):  # fmt: skip
        local = self.expert_map[topk_ids.long()]
        order = sorted(
            (int(local[t, k]), t, k)
            for t in range(topk_ids.shape[0])
            for k in range(topk_ids.shape[1])
            if local[t, k] >= 0
        )
        permuted_idx = torch.full(topk_ids.shape, -1, dtype=torch.int32)
        rows = torch.zeros(len(order) + 3, hidden_states.shape[1])  # padded
        for row, (e, t, k) in enumerate(order):
            permuted_idx[t, k] = row
            rows[row] = self.expert_fns[e](hidden_states[t])
        self.post_gemm2_hook(
            Unfinalized(rows.bfloat16(), topk_weights, permuted_idx), output
        )

    def apply(self, output, hidden_states, topk_weights, topk_ids, chunk):
        for start in range(0, hidden_states.shape[0], chunk):
            end = start + chunk
            ids = topk_ids[start:end].int()
            self._invoke_kernel(
                output[start:end], hidden_states[start:end], None, None,
                topk_weights[start:end], ids,
            )  # fmt: skip


@pytest.mark.parametrize(
    "name, expected",
    [
        ("layers.3.feed_forward.up_proj", ("w13_weight", "w1")),
        ("layers.3.feed_forward.up_proj_scale", ("w13_weight_scale", "w1")),
        ("layers.3.feed_forward.up_proj_scale_2", ("w13_weight_scale_2", "w1")),
        ("layers.3.feed_forward.down_proj_input_scale", ("w2_input_scale", "w2")),
        ("layers.3.feed_forward.down_proj", ("w2_weight", "w2")),
    ],
)
def test_expert_names(name, expected):
    match = NVFP4_EXPERT_RE.fullmatch("model." + name)
    assert match is not None
    assert match.group(1) == "model.layers.3.feed_forward"
    assert nvfp4_expert_param(match.group(2), match.group(3)) == expected


@pytest.mark.parametrize(
    "name",
    [
        "layers.3.feed_forward.shared_up_proj",
        "layers.3.feed_forward.expert_output_norm.scale",
        "layers.3.feed_forward.gate_kernel",
        "layers.3.feed_forward.up_proj[0:32]",
        "layers.3.attention.wqkv.weight",
    ],
)
def test_other_names_pass_through(name):
    assert NVFP4_EXPERT_RE.fullmatch("model." + name) is None


class RecordingParam:
    def __init__(self):
        self.calls = []

    def weight_loader(self, param, tensor, name, shard_id, expert_id):
        self.calls.append((expert_id, tensor.clone(), name, shard_id))


# Physical experts 4, 5 replicate logical 0, 1 (EPLB redundancy).
PHYSICAL_TO_LOGICAL = [0, 1, 2, 3, 0, 1]


@pytest.mark.parametrize("shape", [(4,), (4, 6, 8)])
def test_load_offers_every_physical_expert(shape):
    tensor = torch.randn(shape)
    param = RecordingParam()
    load_nvfp4_expert_tensor(param, tensor, "w13_weight", "w1", PHYSICAL_TO_LOGICAL)
    assert [c[0] for c in param.calls] == list(range(6))
    for physical, loaded, name, shard_id in param.calls:
        assert torch.equal(loaded, tensor[PHYSICAL_TO_LOGICAL[physical]])
        assert (name, shard_id) == ("w13_weight", "w1")


def test_load_broadcasts_scalar_scale():
    param = RecordingParam()
    load_nvfp4_expert_tensor(
        param, torch.tensor([0.5]), "w2_input_scale", "w2", PHYSICAL_TO_LOGICAL
    )
    assert len(param.calls) == 6
    assert all(c[1].ndim == 0 and c[1].item() == 0.5 for c in param.calls)


def test_load_rejects_expert_count_mismatch():
    with pytest.raises(ValueError, match="Expected 4 experts"):
        load_nvfp4_expert_tensor(
            RecordingParam(), torch.ones(5, 2), "w2_weight", "w2", PHYSICAL_TO_LOGICAL
        )


def _setup(num_experts, ep_rank, ep_size, hidden=64, seed=0):
    gen = torch.Generator().manual_seed(seed)
    local = num_experts // ep_size
    expert_map = torch.full((num_experts,), -1, dtype=torch.long)
    expert_map[ep_rank * local : (ep_rank + 1) * local] = torch.arange(local)
    # Distinct output magnitudes per expert make norm placement observable.
    mats = [torch.randn(hidden, hidden, generator=gen) * (e + 1) for e in range(local)]
    scales = torch.rand(local, hidden, generator=gen) + 0.5
    cls = make_route_recording_experts_cls(FakeTrtLlmExperts)
    experts = cls([lambda x, m=m: torch.relu(x @ m) ** 2 for m in mats], expert_map)
    experts.post_gemm2_hook = make_route_ids_hook(
        experts,
        lambda u, out: _expert_rmsnorm_weighted_sum(u, scales, expert_map, out),
    )
    return experts, mats, scales, expert_map


def _reference(x, topk_ids, topk_weights, mats, scales, expert_map):
    out = torch.zeros_like(x)
    for t in range(x.shape[0]):
        for k in range(topk_ids.shape[1]):
            slot = int(expert_map[topk_ids[t, k]])
            if slot < 0:
                continue
            y = (torch.relu(x[t] @ mats[slot]) ** 2).bfloat16().float()
            y = y * torch.rsqrt(y.square().mean() + EPS) * scales[slot]
            out[t] += topk_weights[t, k] * y.bfloat16().float()
    return out


@pytest.mark.parametrize("ep_rank, ep_size", [(0, 1), (1, 2)])
@pytest.mark.parametrize("chunk", [5, 64])
def test_hook_normalizes_each_expert_before_sum(ep_rank, ep_size, chunk):
    num_experts, top_k, tokens = 8, 3, 13
    experts, mats, scales, expert_map = _setup(num_experts, ep_rank, ep_size)
    gen = torch.Generator().manual_seed(1)
    x = torch.randn(tokens, 64, generator=gen)
    topk_ids = torch.stack(
        [torch.randperm(num_experts, generator=gen)[:top_k] for _ in range(tokens)]
    )
    topk_weights = torch.rand(tokens, top_k, generator=gen)
    out = torch.zeros(tokens, 64)
    experts.apply(out, x, topk_weights, topk_ids, chunk)

    expected = _reference(x, topk_ids, topk_weights, mats, scales, expert_map)
    torch.testing.assert_close(out, expected, rtol=1e-5, atol=1e-5)
    assert experts._route_ids is None

    # Normalizing after the top-k sum gives a different result.
    unnormed = torch.zeros_like(x)
    for t in range(tokens):
        for k in range(top_k):
            slot = int(expert_map[topk_ids[t, k]])
            if slot >= 0:
                y = torch.relu(x[t] @ mats[slot]) ** 2
                unnormed[t] += topk_weights[t, k] * y
    post_sum = unnormed * torch.rsqrt(unnormed.square().mean(-1, keepdim=True) + EPS)
    assert not torch.allclose(out, post_sum, atol=1e-2)


def test_hook_keeps_route_ids_from_kernel():
    seen = []
    hook = make_route_ids_hook(object(), lambda u, out: seen.append(u.topk_ids))
    ids = torch.tensor([[1, 2]])
    hook(Unfinalized(torch.zeros(1), torch.zeros(1), torch.zeros(1), ids), None)
    assert seen[0] is ids


def test_hook_outside_launch_raises():
    experts, *_ = _setup(4, 0, 1)
    u = Unfinalized(torch.zeros(1, 64), torch.ones(1, 1), torch.zeros(1, 1))
    with pytest.raises(RuntimeError, match="outside a kernel launch"):
        experts.post_gemm2_hook(u, torch.zeros(1, 64))


def test_route_ids_cleared_on_kernel_error():
    class Failing:
        def _invoke_kernel(self, *args, **kwargs):
            raise ValueError("boom")

    experts = make_route_recording_experts_cls(Failing)()
    with pytest.raises(ValueError):
        experts._invoke_kernel(None, None, None, None, None, torch.ones(1))
    assert experts._route_ids is None
