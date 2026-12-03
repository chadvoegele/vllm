# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Adapter tests against the image's Ergo and MoE APIs, with synthetic data.
Run inside `vllm/vllm-openai:amazon-fmr-ergo`; CPU suffices. Skipped
elsewhere."""

from types import SimpleNamespace

import pytest
import torch

ergo = pytest.importorskip("vllm.models.ergo.model")

import vllm_ergo_nvfp4  # noqa: E402
from vllm.models.ergo.ops import expert_rmsnorm_weighted_sum_native  # noqa: E402
from vllm_ergo_nvfp4.adapter import make_route_ids_hook  # noqa: E402

from vllm.model_executor.layers.fused_moe.moe_output import (  # noqa: E402
    convert_flashinfer_moe_output,
)
from vllm.model_executor.layers.quantization.modelopt import (  # noqa: E402
    ModelOptMxFp8Config,
    ModelOptNvFp4Config,
)

EPS = 1e-5


@pytest.fixture(scope="module", autouse=True)
def patched():
    vllm_ergo_nvfp4.register()
    vllm_ergo_nvfp4.register()
    assert ergo._nvfp4_adapter_applied


def _nvfp4_config():
    return object.__new__(ModelOptNvFp4Config)


def test_non_expert_linears_unquantized():
    assert ergo._non_expert_linear_quant_config(_nvfp4_config()) is None
    assert (
        ergo._non_expert_linear_quant_config(object.__new__(ModelOptMxFp8Config))
        is None
    )
    other = object()
    assert ergo._non_expert_linear_quant_config(other) is other


def test_mega_moe_rejected():
    vllm_config = SimpleNamespace(
        quant_config=_nvfp4_config(),
        kernel_config=SimpleNamespace(moe_backend="deep_gemm_mega_moe"),
    )
    ffn = object.__new__(ergo.ErgoMoEFeedForward)
    with pytest.raises(NotImplementedError, match="MXFP4 or MXFP8"):
        ergo.ErgoMoEFeedForward.__init__(ffn, vllm_config, None, "layers.0")


def _ffn_with_experts(experts):
    ffn = object.__new__(ergo.ErgoMoEFeedForward)
    torch.nn.Module.__init__(ffn)
    kernel = SimpleNamespace(fused_experts=experts)
    ffn.experts = SimpleNamespace(
        routed_experts=SimpleNamespace(quant_method=SimpleNamespace(moe_kernel=kernel))
    )
    return ffn


def test_post_load_installs_route_ids_hook():
    experts = object.__new__(ergo._nvfp4_route_experts_cls)
    _ffn_with_experts(experts).process_weights_after_loading()
    assert experts.post_gemm2_hook is not None


def test_post_load_keeps_image_check_for_other_experts():
    with pytest.raises(NotImplementedError, match="normalizes every route"):
        _ffn_with_experts(object()).process_weights_after_loading()


def test_hook_on_image_deferred_output():
    """TRTLLM-style deferred output (rows grouped by local expert, remote
    routes -1) through the image's converter and norm reference."""
    gen = torch.Generator().manual_seed(0)
    tokens, top_k, hidden, num_experts = 7, 4, 32, 8
    expert_map = torch.tensor([-1, -1, -1, -1, 0, 1, 2, 3])  # EP rank 1 of 2
    scales = torch.rand(4, hidden, generator=gen) + 0.5
    topk_ids = torch.stack(
        [torch.randperm(num_experts, generator=gen)[:top_k] for _ in range(tokens)]
    ).int()
    weights = torch.rand(tokens, top_k, generator=gen)
    local = expert_map[topk_ids.long()]
    routes = sorted(
        (int(local[t, k]), t, k)
        for t in range(tokens)
        for k in range(top_k)
        if local[t, k] >= 0
    )
    permuted_idx = torch.full((tokens, top_k), -1, dtype=torch.int32)
    route_rows = torch.randn(tokens, top_k, hidden, generator=gen)
    route_rows *= torch.arange(1, top_k + 1)[:, None]
    rows = torch.zeros(len(routes) + 5, hidden, dtype=torch.bfloat16)
    for row, (_, t, k) in enumerate(routes):
        permuted_idx[t, k] = row
        rows[row] = route_rows[t, k]
    unfinalized = convert_flashinfer_moe_output(
        [rows, weights.contiguous(), permuted_idx],
        do_finalize=False,
        num_tokens=tokens,
        top_k=top_k,
    )
    assert unfinalized.topk_ids is None  # why the adapter passes them on

    experts = object.__new__(ergo._nvfp4_route_experts_cls)
    experts._route_ids = topk_ids
    out = torch.empty(tokens, hidden)
    hook = make_route_ids_hook(
        experts,
        lambda u, o: expert_rmsnorm_weighted_sum_native(u, scales, expert_map, EPS, o),
    )
    hook(unfinalized, out)

    expected = torch.zeros(tokens, hidden)
    for t in range(tokens):
        for k in range(top_k):
            slot = int(local[t, k])
            if slot >= 0:
                y = route_rows[t, k].bfloat16().float()
                y = y * torch.rsqrt(y.square().mean() + EPS) * scales[slot]
                expected[t] += weights[t, k] * y.bfloat16().float()
    torch.testing.assert_close(out, expected, rtol=1e-5, atol=1e-5)


class RecordingParam:
    def __init__(self):
        self.calls = []

    def weight_loader(self, param, tensor, name, shard_id, expert_id):
        self.calls.append((name, shard_id, expert_id, tensor.shape))


def test_load_weights_routes_nvfp4_experts():
    params = {
        n: RecordingParam()
        for n in ("w13_weight", "w13_weight_scale", "w13_weight_scale_2",
                  "w13_input_scale", "w2_weight")
    }  # fmt: skip
    routed = SimpleNamespace(**params)
    model = SimpleNamespace(
        _nvfp4_quant_config=_nvfp4_config(),
        _norm_scale_parts={},
        named_parameters=lambda: [],
        get_submodule=lambda name: SimpleNamespace(routed_experts=routed),
        _first_moe=lambda: SimpleNamespace(n_logical_experts=4, n_redundant_experts=2),
    )
    ff = "layers.0.feed_forward"
    weights = [
        (f"{ff}.up_proj", torch.zeros(4, 16, 8, dtype=torch.uint8)),
        (f"{ff}.up_proj_scale", torch.zeros(4, 16, 1, dtype=torch.float8_e4m3fn)),
        (f"{ff}.up_proj_scale_2", torch.ones(4)),
        (f"{ff}.up_proj_input_scale", torch.ones(())),
        (f"{ff}.down_proj", torch.zeros(4, 16, 8, dtype=torch.uint8)),
    ]
    loaded = ergo.ErgoForCausalLM.load_weights(model, weights)
    prefix = f"model.{ff}.experts.routed_experts."
    assert loaded == {prefix + n for n in params}
    for name, param in params.items():
        assert [c[2] for c in param.calls] == list(range(6))
        assert {c[:2] for c in param.calls} == {
            (name, "w1" if name.startswith("w13") else "w2")
        }
    assert params["w13_weight"].calls[5][3] == (16, 8)
