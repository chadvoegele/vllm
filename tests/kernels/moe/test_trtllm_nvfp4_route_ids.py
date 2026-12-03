# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""TRTLLM NVFP4 experts hand each route's expert id to `post_gemm2_hook`.
The FlashInfer kernels are stubbed with deferred-finalize output."""

from types import SimpleNamespace

import pytest
import torch

from vllm.model_executor.layers.fused_moe import config as moe_config_mod
from vllm.model_executor.layers.fused_moe.activation import MoEActivation
from vllm.model_executor.layers.fused_moe.experts import trtllm_nvfp4_moe
from vllm.model_executor.layers.fused_moe.experts.trtllm_nvfp4_moe import (
    TrtLlmNvFp4ExpertsModular,
    TrtLlmNvFp4ExpertsMonolithic,
)

TOKENS, TOP_K, HIDDEN = 5, 3, 16
IDS = torch.tensor([[7, 2, 5], [0, 1, 2], [3, 4, 6], [6, 0, 1], [5, 7, 3]])


def _deferred(**kwargs):
    if kwargs.get("routing_replay_out") is not None:
        kwargs["routing_replay_out"].copy_(IDS)
    assert not kwargs["do_finalize"]
    return [
        torch.randn(TOKENS * TOP_K + 4, HIDDEN, dtype=torch.bfloat16),
        torch.rand(TOKENS, TOP_K),
        torch.arange(TOKENS * TOP_K, dtype=torch.int32).view(TOKENS, TOP_K),
    ]


@pytest.fixture
def stub_flashinfer(monkeypatch):
    fused_moe = pytest.importorskip("flashinfer.fused_moe")
    monkeypatch.setattr(fused_moe, "trtllm_fp4_block_scale_routed_moe", _deferred)
    monkeypatch.setattr(fused_moe, "trtllm_fp4_block_scale_moe", _deferred)
    monkeypatch.setattr(trtllm_nvfp4_moe, "fi_moe_largest_bucket", lambda _: 64)


def _experts(cls, hook):
    experts = object.__new__(cls)
    vars(experts).update(
        quant_config=SimpleNamespace(
            w1_scale=torch.ones(1),
            w2_scale=torch.ones(1),
            g1_alphas=None,
            g2_alphas=None,
        ),
        per_token_activation=False,
        gemm1_alpha=None,
        gemm1_beta=None,
        gemm1_clamp_limit=None,
        g1_scale_c=None,
        topk=TOP_K,
        intermediate_size_per_partition=32,
        ep_rank=0,
        local_num_experts=8,
        moe_config=SimpleNamespace(should_defer_moe_finalize=lambda n: False),
        routing_method_type=moe_config_mod.RoutingMethodType.MiniMax2,
        post_gemm2_hook=hook,
        _get_chunk_size=lambda: 1024,
    )
    return experts


def test_modular_hook_sees_route_ids(stub_flashinfer):
    seen = []
    experts = _experts(
        TrtLlmNvFp4ExpertsModular, lambda u, out: seen.append(u.topk_ids)
    )
    experts._invoke_kernel(
        torch.empty(TOKENS, HIDDEN),
        torch.empty(TOKENS, HIDDEN // 2, dtype=torch.uint8),
        None,
        None,
        torch.rand(TOKENS, TOP_K),
        IDS.int(),
        MoEActivation.RELU2_NO_MUL,
        8,
        torch.ones(TOKENS, 1),
    )
    assert torch.equal(seen[0], IDS.int())


def test_monolithic_hook_sees_route_ids(stub_flashinfer):
    seen = []
    experts = _experts(
        TrtLlmNvFp4ExpertsMonolithic, lambda u, out: seen.append(u.topk_ids.clone())
    )
    experts.apply(
        hidden_states=torch.empty(TOKENS, HIDDEN // 2, dtype=torch.uint8),
        w1=None,
        w2=None,
        router_logits=torch.randn(TOKENS, 8),
        activation=MoEActivation.RELU2_NO_MUL,
        global_num_experts=8,
        expert_map=None,
        a1q_scale=torch.ones(TOKENS, 1),
        apply_router_weight_on_input=False,
    )
    assert seen[0].dtype == torch.int16
    assert torch.equal(seen[0].long(), IDS)
