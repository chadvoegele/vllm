# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Ergo NVFP4 routed-expert loading, with synthetic tensors on CPU."""

from types import SimpleNamespace

import pytest
import torch

from vllm.model_executor.layers.fused_moe.experts.trtllm_nvfp4_moe import (
    TrtLlmNvFp4ExpertsModular,
    TrtLlmNvFp4ExpertsMonolithic,
)
from vllm.model_executor.layers.quantization.modelopt import (
    ModelOptMixedPrecisionConfig,
    ModelOptNvFp4FusedMoE,
)
from vllm.models.ergo.model import (
    _EXPERT_SLAB_RE,
    ErgoForCausalLM,
    ErgoMoEFeedForward,
)

FF = "model.layers.1.feed_forward"


@pytest.mark.parametrize(
    "name, field",
    [
        ("up_proj[8:16]", None),
        ("up_proj_weight_scale[8:16]", "_weight_scale"),
        ("down_proj_weight_scale_2[8:16]", "_weight_scale_2"),
        ("down_proj_input_scale[8:16]", "_input_scale"),
    ],
)
def test_slab_names(name, field):
    slab = _EXPERT_SLAB_RE.fullmatch(f"{FF}.{name}")
    assert slab is not None
    assert slab.group(1).rsplit(".", 1)[0] == FF
    assert slab.group(3) == field
    assert (int(slab.group(4)), int(slab.group(5))) == (8, 16)


def test_quantized_layers_match_vllm_prefixes():
    config = ModelOptMixedPrecisionConfig.from_config(
        {
            "quant_method": "modelopt_mixed",
            "quant_algo": "MIXED_PRECISION",
            "kv_cache_quant_algo": None,
            "quantized_layers": {
                "layers.1.feed_forward.experts": {
                    "quant_algo": "NVFP4",
                    "group_size": 16,
                }
            },
        }
    )
    config.apply_vllm_mapper(ErgoForCausalLM.hf_to_vllm_mapper.get_rename_mapper())
    assert config._resolve_quant_algo(f"{FF}.experts") == "NVFP4"
    assert config._resolve_quant_algo(f"{FF}.shared_up_proj") is None
    assert config._resolve_quant_algo("model.layers.1.attention.wqkv") is None


class RecordingParam:
    def __init__(self):
        self.calls = []

    def weight_loader(self, param, tensor, name, shard_id, expert_id):
        self.calls.append((expert_id, tensor.clone(), name, shard_id))


PARAMS = (
    "w13_weight",
    "w13_weight_scale",
    "w13_weight_scale_2",
    "w13_input_scale",
    "w2_weight",
)


def _model(quant_method):
    params = {name: RecordingParam() for name in PARAMS}
    routed = SimpleNamespace(
        quant_method=quant_method,
        named_parameters=lambda prefix: [
            (f"{prefix}.{n}", p) for n, p in params.items()
        ],
        **params,
    )
    # 4 logical experts + 2 redundant on 2 EP ranks; this rank holds physical
    # experts 3, 4, 5 (logical 3, 0, 1).
    model = SimpleNamespace(
        get_submodule=lambda name: SimpleNamespace(routed_experts=routed),
        _first_moe=lambda: SimpleNamespace(n_logical_experts=4, n_redundant_experts=2),
        _initial_local_slots=lambda: [(3, 0, 3), (4, 1, 0), (5, 2, 1)],
    )
    return model, params


@pytest.mark.parametrize(
    "field, param_name, shape",
    [
        (None, "w13_weight", (2, 6, 4)),
        ("_weight_scale", "w13_weight_scale", (2, 6, 1)),
        ("_weight_scale_2", "w13_weight_scale_2", (2,)),
        ("_input_scale", "w13_input_scale", (2,)),
    ],
)
def test_nvfp4_slab_offers_every_physical_expert(field, param_name, shape):
    model, params = _model(object.__new__(ModelOptNvFp4FusedMoE))
    slab = torch.randn(shape)
    loaded = ErgoForCausalLM._load_expert_slab(model, FF, "up_proj", 0, slab, field)
    assert loaded == {f"{FF}.experts.routed_experts.{param_name}"}
    # Logical 0 and 1 live in physical 0, 1 and replicas 4, 5.
    calls = params[param_name].calls
    assert [c[0] for c in calls] == [0, 1, 4, 5]
    for physical, tensor, name, shard_id in calls:
        assert torch.equal(tensor, slab[physical % 4])  # stored [out, ...]
        assert (name, shard_id) == (param_name, "w1")


def test_bf16_slab_unchanged():
    model, params = _model(object())
    slab = torch.randn(2, 4, 6)  # [num, in, out]
    ErgoForCausalLM._load_expert_slab(model, FF, "down_proj", 0, slab)
    calls = params["w2_weight"].calls
    assert [c[0] for c in calls] == [4, 5]  # local physical experts only
    assert all(torch.equal(t, slab[p - 4].t()) for p, t, _, _ in calls)


def test_scale_slab_rejected_without_nvfp4():
    model, _ = _model(object())
    with pytest.raises(ValueError, match="not NVFP4"):
        ErgoForCausalLM._load_expert_slab(
            model, FF, "up_proj", 0, torch.ones(2), "_weight_scale_2"
        )


def test_remote_input_scales_are_read():
    model = SimpleNamespace(_initial_local_slots=lambda: [(0, 0, 0), (1, 1, 1)])
    unused = ErgoForCausalLM.is_unused_checkpoint_weight
    assert unused(model, f"{FF}.up_proj[8:16]")
    assert unused(model, f"{FF}.up_proj_weight_scale_2[8:16]")
    assert not unused(model, f"{FF}.up_proj_input_scale[8:16]")
    assert not unused(model, f"{FF}.up_proj_weight_scale[0:8]")


@pytest.mark.parametrize(
    "experts_cls", [TrtLlmNvFp4ExpertsModular, TrtLlmNvFp4ExpertsMonolithic]
)
def test_trtllm_nvfp4_experts_get_route_norm_hook(experts_cls):
    experts = object.__new__(experts_cls)
    ffn = object.__new__(ErgoMoEFeedForward)
    torch.nn.Module.__init__(ffn)
    quant_method = SimpleNamespace(moe_kernel=SimpleNamespace(fused_experts=experts))
    ffn.experts = SimpleNamespace(
        routed_experts=SimpleNamespace(quant_method=quant_method)
    )
    ffn.process_weights_after_loading()
    assert experts.post_gemm2_hook == ffn._finalize_routes
