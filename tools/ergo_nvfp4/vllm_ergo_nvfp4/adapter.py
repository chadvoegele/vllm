# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Native NVFP4 routed experts for the Ergo model of the
`vllm/vllm-openai:amazon-fmr-ergo` image.

The image runs Ergo's per-expert output RMSNorm as the experts'
`post_gemm2_hook`, which needs the global expert id of every route. The
FlashInfer TRTLLM NVFP4 experts already defer the top-k reduction to the hook
but do not pass the route ids on, and their monolithic variant routes inside
the kernel. This adapter:

- keeps attention, dense FFN and shared-expert linears unquantized, as for
  the image's MXFP8 checkpoints;
- loads NVFP4 expert tensors stored like Ergo's MXFP4 ones:
  `feed_forward.{up,down}_proj` (uint8 `[E, out, in // 2]`), `_scale`
  (FP8 E4M3 `[E, out, in // 16]`), `_scale_2` and `_input_scale` (FP32 `[E]`
  or a scalar);
- runs the TRTLLM experts modular, so vLLM routes, and hands the route ids to
  Ergo's norm-then-sum hook.

Only this module's helpers import without the image; `patch_ergo_model`
needs it.
"""

import regex as re
from collections.abc import Callable, Iterable, Sequence
from typing import Any

import torch

NVFP4_EXPERT_RE = re.compile(
    r"(.+\.feed_forward)\.(up_proj|down_proj)(_scale_2|_input_scale|_scale)?$"
)

_SUFFIX_TO_PARAM = {
    None: "weight",
    "_scale": "weight_scale",
    "_scale_2": "weight_scale_2",
    "_input_scale": "input_scale",
}


def nvfp4_expert_param(leaf: str, suffix: str | None) -> tuple[str, str]:
    """Routed-experts parameter name and shard id of a checkpoint tensor."""
    shard_id, base = ("w1", "w13") if leaf == "up_proj" else ("w2", "w2")
    return f"{base}_{_SUFFIX_TO_PARAM[suffix]}", shard_id


def load_nvfp4_expert_tensor(
    param: torch.nn.Parameter,
    tensor: torch.Tensor,
    param_name: str,
    shard_id: str,
    physical_to_logical: Sequence[int],
) -> None:
    """Offer every physical expert its logical expert's slice. The weight
    loader keeps the local ones, and every one for input scales shared over
    all experts (TRTLLM global scale factors)."""
    num_logical = max(physical_to_logical) + 1
    shared = tensor.numel() == 1
    if not shared and tensor.shape[0] != num_logical:
        raise ValueError(
            f"Expected {num_logical} experts in dim 0 of {param_name}, got "
            f"shape {tuple(tensor.shape)}"
        )
    for physical, logical in enumerate(physical_to_logical):
        param.weight_loader(
            param,
            tensor.reshape(()) if shared else tensor[logical],
            param_name,
            shard_id=shard_id,
            expert_id=physical,
        )


def make_route_recording_experts_cls(base: type) -> type:
    """Subclass of the TRTLLM NVFP4 modular experts that keeps the route ids
    of the launch in flight for the post-GEMM2 hook."""

    class ErgoTrtLlmNvFp4ExpertsModular(base):  # type: ignore[misc, valid-type]
        _route_ids: torch.Tensor | None = None

        def _invoke_kernel(self, output, hidden_states, w1, w2, topk_weights,
                           topk_ids, *args, **kwargs):  # fmt: skip
            self._route_ids = topk_ids
            try:
                return super()._invoke_kernel(
                    output, hidden_states, w1, w2, topk_weights, topk_ids,
                    *args, **kwargs,
                )  # fmt: skip
            finally:
                self._route_ids = None

    return ErgoTrtLlmNvFp4ExpertsModular


def make_route_ids_hook(
    experts: Any, finalize: Callable[[Any, torch.Tensor], None]
) -> Callable[[Any, torch.Tensor], None]:
    """Hook that fills in the route ids of `experts`' current launch, then
    runs Ergo's per-expert RMSNorm and weighted sum."""

    def hook(unfinalized: Any, output: torch.Tensor) -> None:
        if unfinalized.topk_ids is None:
            route_ids = experts._route_ids
            if route_ids is None:
                raise RuntimeError("Ergo NVFP4 hook ran outside a kernel launch")
            unfinalized.topk_ids = route_ids
        finalize(unfinalized, output)

    return hook


def _require(owner: Any, names: Iterable[str]) -> None:
    missing = [name for name in names if not hasattr(owner, name)]
    if missing:
        raise RuntimeError(
            f"Ergo NVFP4 adapter: {getattr(owner, '__name__', owner)} lacks "
            f"{missing}; the image's Ergo API changed."
        )


def patch_ergo_model(m: Any) -> None:
    """Patch the image's `vllm.models.ergo.model` module in place. Idempotent."""
    if getattr(m, "_nvfp4_adapter_applied", False):
        return
    from vllm.model_executor.layers.fused_moe.experts.trtllm_nvfp4_moe import (
        TrtLlmNvFp4ExpertsModular,
        TrtLlmNvFp4ExpertsMonolithic,
    )
    from vllm.model_executor.layers.quantization.modelopt import (
        ModelOptNvFp4Config,
        ModelOptNvFp4FusedMoE,
    )

    _require(
        m,
        ("_non_expert_linear_quant_config", "ErgoMoEFeedForward",
         "ErgoForCausalLM", "EplbState"),
    )  # fmt: skip
    _require(m.ErgoMoEFeedForward, ("_finalize_routes",))
    _require(m.ErgoForCausalLM, ("_first_moe", "load_weights"))
    _require(TrtLlmNvFp4ExpertsModular, ("_invoke_kernel", "post_gemm2_hook"))
    route_cls = make_route_recording_experts_cls(TrtLlmNvFp4ExpertsModular)

    orig_linear_quant_config = m._non_expert_linear_quant_config

    def non_expert_linear_quant_config(quant_config):
        if isinstance(quant_config, ModelOptNvFp4Config):
            return None
        return orig_linear_quant_config(quant_config)

    m._non_expert_linear_quant_config = non_expert_linear_quant_config

    ffn_cls = m.ErgoMoEFeedForward
    orig_ffn_init = ffn_cls.__init__
    orig_ffn_pwal = ffn_cls.process_weights_after_loading

    def ffn_init(self, vllm_config, *args, **kwargs):
        is_nvfp4 = isinstance(vllm_config.quant_config, ModelOptNvFp4Config)
        if is_nvfp4 and vllm_config.kernel_config.moe_backend == "deep_gemm_mega_moe":
            raise NotImplementedError(
                "Ergo MegaMoE runs MXFP4 or MXFP8 experts; serve NVFP4 "
                "checkpoints with --moe-backend flashinfer_trtllm or marlin."
            )
        orig_ffn_init(self, vllm_config, *args, **kwargs)
        if not is_nvfp4:
            return
        quant_method = self.experts.routed_experts.quant_method
        if isinstance(quant_method, ModelOptNvFp4FusedMoE) and issubclass(
            quant_method.experts_cls,
            (TrtLlmNvFp4ExpertsModular, TrtLlmNvFp4ExpertsMonolithic),
        ):
            # Route in vLLM so that the hook sees the route ids.
            quant_method.experts_cls = route_cls

    def ffn_pwal(self):
        quant_method = getattr(
            getattr(self.experts, "routed_experts", None), "quant_method", None
        )
        moe_kernel = getattr(quant_method, "moe_kernel", None)
        experts = getattr(moe_kernel, "fused_experts", None)
        if isinstance(experts, TrtLlmNvFp4ExpertsModular):
            if not isinstance(experts, route_cls):
                raise NotImplementedError(
                    "Ergo NVFP4 needs the adapter's TRTLLM experts; got "
                    f"{type(experts).__name__}."
                )
            experts.post_gemm2_hook = make_route_ids_hook(
                experts, self._finalize_routes
            )
            return
        orig_ffn_pwal(self)

    ffn_cls.__init__ = ffn_init
    ffn_cls.process_weights_after_loading = ffn_pwal

    model_cls = m.ErgoForCausalLM
    orig_load_weights = model_cls.load_weights

    def load_weights(self, weights):
        if not isinstance(
            getattr(self, "_nvfp4_quant_config", None), ModelOptNvFp4Config
        ):
            return orig_load_weights(self, weights)
        loaded: set[str] = set()

        def others():
            for checkpoint_name, weight in weights:
                match = NVFP4_EXPERT_RE.fullmatch("model." + checkpoint_name)
                if match is None:
                    yield checkpoint_name, weight
                    continue
                loaded.update(
                    _load_nvfp4_experts(self, match.group(1), match.group(2),
                                        match.group(3), weight)
                )  # fmt: skip

        loaded |= orig_load_weights(self, others())
        return loaded

    def _load_nvfp4_experts(self, feed_forward_name, leaf, suffix, tensor):
        routed_experts = self.get_submodule(
            f"{feed_forward_name}.experts"
        ).routed_experts
        param_name, shard_id = nvfp4_expert_param(leaf, suffix)
        moe = self._first_moe()
        physical_to_logical = m.EplbState.build_initial_global_physical_to_logical_map(
            moe.n_logical_experts, moe.n_redundant_experts
        )
        load_nvfp4_expert_tensor(
            getattr(routed_experts, param_name),
            tensor,
            param_name,
            shard_id,
            physical_to_logical,
        )
        return {f"{feed_forward_name}.experts.routed_experts.{param_name}"}

    orig_model_init = model_cls.__init__

    def model_init(self, *args, vllm_config, **kwargs):
        orig_model_init(self, *args, vllm_config=vllm_config, **kwargs)
        self._nvfp4_quant_config = vllm_config.quant_config

    model_cls.__init__ = model_init
    model_cls.load_weights = load_weights
    m._nvfp4_route_experts_cls = route_cls
    m._nvfp4_adapter_applied = True
