# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Ergo MoE text model.

The residual stream stays in fp32 and is rounded to the model dtype only at
projection inputs. Module names follow the checkpoint.

On MegaMoE with TP > 1 the residual stream is token-sharded over the TP group
(`vllm.models.ergo.sequence_parallel`): TP-sharded projections all-gather their
normed input and reduce-scatter their output, and the norms, residual mixes
and the MoE layers (routed plus fused shared expert) run on the shard.
"""

from collections import defaultdict
from collections.abc import Iterable, Iterator
from contextlib import contextmanager

import regex as re
import torch
import torch.nn.functional as F
from torch import nn

import vllm.envs as envs
from vllm.compilation.decorators import support_torch_compile
from vllm.config import CacheConfig, VllmConfig
from vllm.distributed import (
    get_ep_group,
    get_tensor_model_parallel_rank,
    get_tensor_model_parallel_world_size,
)
from vllm.distributed.communication_op import tensor_model_parallel_all_gather
from vllm.distributed.eplb.eplb_state import EplbState
from vllm.forward_context import get_forward_context, is_forward_context_available
from vllm.model_executor.layers.attention import Attention
from vllm.model_executor.layers.fused_moe import (
    FusedMoEFactory,
    MoERunner,
    RoutedExperts,
    RoutedScaleMode,
)
from vllm.model_executor.layers.fused_moe.deep_gemm_mega_moe import (
    MEGA_MOE_MXFP4,
    MEGA_MOE_MXFP8,
    DeepGemmMegaMoEExperts,
    MegaMoEActivation,
    MegaMoESharedExpertSpec,
    MegaMoEWeightFormat,
)
from vllm.model_executor.layers.fused_moe.experts.deep_gemm_moe import (
    DeepGemmExperts,
)
from vllm.model_executor.layers.fused_moe.experts.marlin_moe import MarlinExperts
from vllm.model_executor.layers.fused_moe.experts.triton_moe import TritonExperts
from vllm.model_executor.layers.fused_moe.experts.trtllm_nvfp4_moe import (
    TrtLlmNvFp4ExpertsBase,
)
from vllm.model_executor.layers.fused_moe.moe_output import UnfinalizedMoEOutput
from vllm.model_executor.layers.fused_moe.router.fused_topk_bias_router import (
    fused_topk_bias,
)
from vllm.model_executor.layers.linear import (
    ColumnParallelLinear,
    QKVParallelLinear,
    RowParallelLinear,
    UnquantizedLinearMethod,
)
from vllm.model_executor.layers.logits_processor import LogitsProcessor
from vllm.model_executor.layers.quantization import QuantizationConfig
from vllm.model_executor.layers.quantization.modelopt import (
    ModelOptMxFp8Config,
    ModelOptNvFp4FusedMoE,
)
from vllm.model_executor.layers.quantization.mxfp4 import Mxfp4Config
from vllm.model_executor.layers.quantization.online.base import (
    OnlineQuantizationConfig,
)
from vllm.model_executor.layers.quantization.utils.mxfp8_utils import (
    mxfp8_e4m3_quantize,
)
from vllm.model_executor.layers.quantization.utils.quant_utils import kMxfp8Static
from vllm.model_executor.layers.rotary_embedding import get_rope
from vllm.model_executor.layers.utils import cuda_unquantized_gemm
from vllm.model_executor.layers.vocab_parallel_embedding import (
    ParallelLMHead,
    VocabParallelEmbedding,
    get_masked_input_and_mask,
)
from vllm.model_executor.model_loader.weight_utils import default_weight_loader
from vllm.model_executor.models.interfaces import (
    EagleModelMixin,
    MixtureOfExperts,
    SupportsEagle3,
)
from vllm.model_executor.models.utils import WeightsMapper, sequence_parallel_chunk
from vllm.models.ergo.ops import (
    expert_rmsnorm_weighted_sum,
    qk_norm_rope,
    residual_norm,
)
from vllm.models.ergo.sequence_parallel import (
    bind_linear_reduce_scatter,
    init_all_gather_fusion,
    init_reduce_scatter_fusion,
    sp_all_gather,
    sp_all_gather_linear,
    sp_linear_reduce_scatter,
    sp_reduce_scatter,
    sp_shard,
    use_sequence_parallel_residual,
    write_shard_padding_mask,
)
from vllm.transformers_utils.configs.ergo import ErgoConfig
from vllm.utils.math_utils import cdiv
from vllm.utils.torch_utils import direct_register_custom_op

_EXPERT_SLAB_RE = re.compile(
    r"(.+\.feed_forward\.(up_proj|down_proj))"
    r"(_weight_scale_2|_weight_scale|_input_scale)?\[(\d+):(\d+)\]"
)
_EXPERT_WHOLE_RE = re.compile(r"(.+\.feed_forward)\.(up_proj|down_proj)(_scale)?$")
# Shared-expert checkpoint tensors under `feed_forward.` and their MegaMoE
# shard; None is the norm scale.
_SHARED_EXPERT_SHARDS = {
    "shared_up_proj": "w1",
    "shared_down_proj": "w2",
    "shared_expert_output_norm.scale": None,
}


def _rms_norm(x: torch.Tensor, weight: torch.Tensor, eps: float) -> torch.Tensor:
    """fp32 in, fp32 out."""
    return F.rms_norm(x.float(), weight.shape, weight, eps)


def _rms_norm_rows(x: torch.Tensor, weight: torch.Tensor, eps: float) -> torch.Tensor:
    """`x / sqrt(mean(x²) + eps) * weight` over the last dim, in fp32, returned
    in `x`'s dtype."""
    a = x.float()
    return (a / torch.sqrt(a.square().mean(-1, keepdim=True) + eps) * weight).to(
        x.dtype
    )


def _relu2(x: torch.Tensor) -> torch.Tensor:
    return F.relu(x.float()).square().to(x.dtype)


def _local_embedding(
    embedding: VocabParallelEmbedding, input_ids: torch.Tensor
) -> torch.Tensor:
    """This rank's unreduced share of `embedding(input_ids)`: its vocab
    shard's rows, zero for tokens other shards own. The module itself keeps
    all-reducing, since the drafter calls it directly."""
    shard = embedding.shard_indices
    local_ids, not_local = get_masked_input_and_mask(
        input_ids,
        shard.org_vocab_start_index,
        shard.org_vocab_end_index,
        shard.num_org_vocab_padding,
        shard.added_vocab_start_index,
        shard.added_vocab_end_index,
    )
    embeds = embedding.quant_method.embedding(embedding, local_ids.long())
    return embeds.masked_fill(not_local.unsqueeze(-1), 0)


class ErgoRMSNorm(nn.Module):
    def __init__(self, size: int, eps: float) -> None:
        super().__init__()
        self.weight = nn.Parameter(torch.ones(size, dtype=torch.float32))
        self.eps = eps

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return _rms_norm(x, self.weight, self.eps)


class ErgoNormScale(nn.Module):
    """A norm weight stored under the checkpoint's `<name>.scale`."""

    def __init__(self, *shape: int) -> None:
        super().__init__()
        self.scale = nn.Parameter(torch.empty(shape, dtype=torch.float32))


class ErgoResidual(nn.Module):
    """Coefficients of `sigmoid(s) * branch + sqrt(1 - sigmoid(s)²) * residual`,
    which `residual_norm` applies."""

    def __init__(self, hidden_size: int) -> None:
        super().__init__()
        self.scale = nn.Parameter(torch.empty(hidden_size, dtype=torch.float32))
        self.register_buffer(
            "branch_coefficient", torch.empty(hidden_size), persistent=False
        )
        self.register_buffer(
            "residual_coefficient", torch.empty(hidden_size), persistent=False
        )

    def process_weights_after_loading(self) -> None:
        scale = self.scale.data.float()
        sigmoid = torch.sigmoid(scale)
        self.branch_coefficient = sigmoid
        # The large-scale form avoids the cancellation in 1 - sigmoid².
        self.residual_coefficient = torch.where(
            scale < 1.0,
            torch.sqrt(1.0 - sigmoid * sigmoid),
            sigmoid * torch.sqrt(2.0 * torch.exp(-scale) + torch.exp(-2.0 * scale)),
        )


class ErgoAttention(nn.Module):
    def __init__(
        self,
        config: ErgoConfig,
        layer_id: int,
        cache_config: CacheConfig | None,
        quant_config: QuantizationConfig | None,
        prefix: str,
        sequence_parallel: bool = False,
        fuse_all_gather: bool = False,
        fuse_reduce_scatter: bool = False,
    ) -> None:
        super().__init__()
        self.head_dim = config.head_dim
        self.eps = config.rms_norm_eps
        self.sequence_parallel = sequence_parallel
        is_local = config.is_local_layer(layer_id)
        self.wqkv = QKVParallelLinear(
            config.hidden_size,
            config.head_dim,
            config.num_attention_heads,
            config.num_key_value_heads,
            bias=False,
            quant_config=quant_config,
            prefix=f"{prefix}.wqkv",
        )
        self.wo = RowParallelLinear(
            config.num_attention_heads * config.head_dim,
            config.hidden_size,
            bias=False,
            reduce_results=not sequence_parallel,
            quant_config=quant_config,
            prefix=f"{prefix}.wo",
        )
        # The fused all-gather reproduces only the default CUDA GEMM choice.
        self.fuses_all_gather = (
            fuse_all_gather
            and isinstance(self.wqkv.quant_method, UnquantizedLinearMethod)
            and self.wqkv.quant_method._gemm_impl is cuda_unquantized_gemm
        )
        self.wo_name = f"{prefix}.wo"
        self.fuses_reduce_scatter = fuse_reduce_scatter and bind_linear_reduce_scatter(
            self.wo, self.wo_name
        )
        self.q_size = self.wqkv.num_heads * self.head_dim
        self.kv_size = self.wqkv.num_kv_heads * self.head_dim
        self.q_norm = ErgoRMSNorm(config.head_dim, config.rms_norm_eps)
        self.k_norm = ErgoRMSNorm(config.head_dim, config.rms_norm_eps)
        self.rotary_emb = (
            get_rope(
                config.head_dim,
                max_position=config.max_position_embeddings,
                is_neox_style=False,
                rope_parameters={
                    "rope_type": "default",
                    "rope_theta": config.rope_theta,
                },
                # fp32 cos/sin and rotation, as in the reference implementation.
                dtype=torch.float32,
                keep_cache_dtype=True,
            )
            if is_local
            else None
        )
        scale = config.head_dim**-0.5
        if not is_local and config.global_attention_scale is not None:
            scale *= config.global_attention_scale
        self.attn = Attention(
            self.wqkv.num_heads,
            config.head_dim,
            scale,
            num_kv_heads=self.wqkv.num_kv_heads,
            cache_config=cache_config,
            quant_config=quant_config,
            # vLLM's window counts the current token.
            per_layer_sliding_window=config.local_attention_window
            if is_local
            else None,
            prefix=f"{prefix}.attn",
        )

    def _norm_heads(self, heads: torch.Tensor, norm: ErgoRMSNorm) -> torch.Tensor:
        rows = heads.reshape(-1, self.head_dim)
        return _rms_norm_rows(rows, norm.weight, self.eps).view(heads.shape)

    def forward(self, positions: torch.Tensor, x: torch.Tensor) -> torch.Tensor:
        """Under sequence parallelism `x` and the output are token shards."""
        if self.fuses_all_gather:
            qkv = sp_all_gather_linear(x, self.wqkv, positions.shape[0])
        else:
            if self.sequence_parallel:
                x = sp_all_gather(x, positions.shape[0])
            qkv, _ = self.wqkv(x)
        if self.rotary_emb is None:
            # NoPE layers keep the norms Inductor fuses: without RoPE the
            # fused kernel is slower at large T.
            q, k, v = qkv.split([self.q_size, self.kv_size, self.kv_size], dim=-1)
            q = self._norm_heads(q, self.q_norm)
            k = self._norm_heads(k, self.k_norm)
        else:
            q, k = qk_norm_rope(
                qkv,
                positions,
                self.q_norm.weight,
                self.k_norm.weight,
                self.eps,
                self.rotary_emb.cos_sin_cache,
                self.wqkv.num_heads,
                self.wqkv.num_kv_heads,
            )
            v = qkv[:, self.q_size + self.kv_size :]
        output = self.attn(q, k, v)
        if self.fuses_reduce_scatter:
            return sp_linear_reduce_scatter(output, self.wo_name)
        output, _ = self.wo(output)
        return sp_reduce_scatter(output) if self.sequence_parallel else output


class ErgoReluSquaredFeedForward(nn.Module):
    """Dense ReLU² FFN of the leading layers of MoE models."""

    def __init__(
        self,
        config: ErgoConfig,
        quant_config: QuantizationConfig | None,
        prefix: str,
        sequence_parallel: bool = False,
    ) -> None:
        super().__init__()
        assert config.first_dense_intermediate_size is not None
        self.sequence_parallel = sequence_parallel
        self.up = ColumnParallelLinear(
            config.hidden_size,
            config.first_dense_intermediate_size,
            bias=False,
            quant_config=quant_config,
            prefix=f"{prefix}.up",
        )
        self.down = RowParallelLinear(
            config.first_dense_intermediate_size,
            config.hidden_size,
            bias=False,
            reduce_results=not sequence_parallel,
            quant_config=quant_config,
            prefix=f"{prefix}.down",
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Under sequence parallelism `x` and the output are token shards."""
        if self.sequence_parallel:
            x = sp_all_gather(x)
        up, _ = self.up(x)
        output, _ = self.down(_relu2(up))
        return sp_reduce_scatter(output) if self.sequence_parallel else output


def ergo_route(
    router_logits: torch.Tensor,
    router_bias: torch.Tensor,
    top_k: int,
    routed_scaling_factor: float,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Top-k weights and logical expert ids: sigmoid scores, selection by
    score plus bias, renormalized and scaled weights. The FusedMoE router of
    `ErgoMoEFeedForward` runs the same `fused_topk_bias` call."""
    return fused_topk_bias(
        hidden_states=router_logits,
        gating_output=router_logits,
        scoring_func="sigmoid",
        e_score_correction_bias=router_bias,
        topk=top_k,
        renormalize=True,
        routed_scaling_factor=routed_scaling_factor,
    )


def load_mxfp8_expert_slab(
    experts: DeepGemmMegaMoEExperts, leaf: str, first: int, slab: torch.Tensor
) -> tuple[str, str]:
    """Quantize the local logical experts `first`.. of a BF16 `[num, in, out]`
    `up_proj` / `down_proj` slab to MXFP8 as the online MXFP8 MoE method does,
    once per logical expert; the MegaMoE loader writes every local replica.

    Returns:
        The names of the weight and scale parameters written.

    """
    shard_id, name = ("w1", "w13") if leaf == "up_proj" else ("w2", "w2")
    names = (f"{name}_weight", f"{name}_weight_scale")
    params = [getattr(experts, n) for n in names]
    device = params[0].device
    local_logicals = {
        p % experts.num_logical_experts
        for p in range(experts.experts_start_idx, experts.experts_end_idx)
    }
    for logical in sorted(local_logicals):
        if not first <= logical < first + slab.shape[0]:
            continue
        weight = slab[logical - first].t().to(device=device, dtype=torch.bfloat16)
        quantized = mxfp8_e4m3_quantize(weight.contiguous())
        for param_name, param, tensor in zip(names, params, quantized):
            param.weight_loader(
                param, tensor, param_name, shard_id=shard_id, expert_id=logical
            )
    return names


def _non_expert_linear_quant_config(
    quant_config: QuantizationConfig | None,
) -> QuantizationConfig | None:
    """Pre-quantized Ergo MXFP8 checkpoints (`Amazon-FMR/Ergo-mxfp8`) only
    quantize routed experts; attention, dense FFN and shared-expert linears
    stay BF16 even though `config.json` omits `ignored_layers`."""
    if isinstance(quant_config, ModelOptMxFp8Config):
        return None
    return quant_config


def _resolve_mega_moe_weight_format(
    vllm_config: VllmConfig, prefix: str
) -> MegaMoEWeightFormat:
    """Resolve MegaMoE weight format for Ergo: pre-quantized MXFP4 checkpoints
    run `MEGA_MOE_MXFP4`, pre-quantized MXFP8 checkpoints run `MEGA_MOE_MXFP8`,
    and BF16 checkpoints require online MXFP8."""
    if isinstance(vllm_config.quant_config, Mxfp4Config):
        return MEGA_MOE_MXFP4
    if isinstance(vllm_config.quant_config, ModelOptMxFp8Config):
        return MEGA_MOE_MXFP8
    _check_mega_moe_quantization(vllm_config, prefix)
    return MEGA_MOE_MXFP8


def _check_mega_moe_quantization(vllm_config: VllmConfig, prefix: str) -> None:
    """MegaMoE quantizes the BF16 checkpoint experts to MXFP8 as they load;
    require the online config that asks for it on the FusedMoE path.

    Raises:
        NotImplementedError: If the experts at `prefix` are not set to online
            MXFP8.

    """
    quant_config = vllm_config.quant_config
    online_config = (
        quant_config
        if isinstance(quant_config, OnlineQuantizationConfig)
        else getattr(quant_config, "online_quantization_config", None)
    )
    if (
        online_config is None
        or (resolved := online_config.resolve_quant_method_cls(RoutedExperts, prefix))
        is None
        or resolved[3].weight != kMxfp8Static
    ):
        raise NotImplementedError(
            "Ergo MegaMoE runs MXFP8 routed experts; pass --quantization online "
            """--quantization-config '{"moe": "mxfp8"}'."""
        )
    source, quant_key_str, target_pattern, _, _ = resolved
    # Counted in the online quantization summary like a FusedMoE layer.
    online_config.quantized_layers[prefix] = (
        source.value,
        quant_key_str,
        target_pattern,
    )


def _ergo_mega_moe(x: torch.Tensor, layer_name: str) -> torch.Tensor:
    layer = get_forward_context().no_compile_layers[layer_name]
    return layer.forward_mega_moe(x)


def _ergo_mega_moe_fake(x: torch.Tensor, layer_name: str) -> torch.Tensor:
    return torch.empty_like(x)


direct_register_custom_op(
    op_name="ergo_mega_moe",
    op_func=_ergo_mega_moe,
    fake_impl=_ergo_mega_moe_fake,
)


class ErgoMoEFeedForward(nn.Module):
    """Sigmoid-routed ReLU² experts plus a tensor-parallel shared expert.
    Each expert's output is RMS-normalized with its own scale before the
    weighted sum.

    With `--moe-backend deep_gemm_mega_moe` the routed experts and the BF16
    shared expert run as one MXFP8 MegaMoE launch, which also applies every
    norm. The shared expert is then replicated on every rank (about 12.7 GB
    more per GPU than TP4 on the released model) and needs no TP collective.
    """

    def __init__(
        self,
        vllm_config: VllmConfig,
        config: ErgoConfig,
        prefix: str,
        sequence_parallel: bool = False,
    ) -> None:
        super().__init__()
        self.sequence_parallel = sequence_parallel
        hidden_size = config.hidden_size
        num_experts = config.num_experts
        assert config.moe_intermediate_size is not None
        assert config.shared_intermediate_size is not None
        if not config.moe_expert_output_rms_norm:
            raise ValueError("Ergo requires moe_expert_output_rms_norm=true")
        self.eps = config.rms_norm_eps
        parallel_config = vllm_config.parallel_config
        self.is_sequence_parallel = parallel_config.use_sequence_parallel_moe
        enable_eplb = parallel_config.enable_eplb
        if parallel_config.enable_elastic_ep:
            # A reconfigured experts kernel would drop the per-expert norm hook.
            raise NotImplementedError("Ergo does not support elastic EP yet.")
        self.n_logical_experts = num_experts
        self.n_redundant_experts = (
            parallel_config.eplb_config.num_redundant_experts if enable_eplb else 0
        )
        self.n_physical_experts = num_experts + self.n_redundant_experts
        self.top_k = config.num_experts_per_tok
        self.routed_scaling_factor = config.moe_routed_scaling_factor or 1.0
        self.prefix = prefix

        # bf16-rounded router weights (rounded at load); the logits accumulate
        # in fp32, which is exact for bf16 x bf16 products.
        self.gate_kernel = nn.Parameter(
            torch.empty(num_experts, hidden_size, dtype=torch.bfloat16),
            requires_grad=False,
        )
        self.router_bias = nn.Parameter(
            torch.empty(num_experts, dtype=torch.float32), requires_grad=False
        )
        self.experts: MoERunner | DeepGemmMegaMoEExperts
        self.fuses_shared_expert = (
            vllm_config.kernel_config.moe_backend == "deep_gemm_mega_moe"
        )
        if self.fuses_shared_expert:
            self._init_mega_moe_experts(vllm_config, config, prefix)
        else:
            self.experts = FusedMoEFactory(
                num_experts=num_experts,
                top_k=self.top_k,
                hidden_size=hidden_size,
                intermediate_size=config.moe_intermediate_size,
                renormalize=True,
                quant_config=vllm_config.quant_config,
                prefix=f"{prefix}.experts",
                scoring_func="sigmoid",
                e_score_correction_bias=self.router_bias,
                routed_scaling_factor=self.routed_scaling_factor,
                routed_scale_mode=RoutedScaleMode.ROUTER,
                activation="relu2_no_mul",
                is_sequence_parallel=self.is_sequence_parallel,
                ckpt_names=("up_proj", "down_proj", None),
                router_logits_dtype=torch.float32,
                enable_eplb=enable_eplb,
                num_redundant_experts=self.n_redundant_experts,
            )
            routed_experts = self.experts.routed_experts
            if routed_experts.moe_config.moe_parallel_config.tp_size > 1:
                raise NotImplementedError(
                    "Ergo applies per-expert output RMSNorm before the top-k "
                    "sum, which requires full expert outputs on one rank. "
                    "Enable expert parallelism with --enable-expert-parallel "
                    "when using TP > 1."
                )
            self.n_local_physical_experts = routed_experts.local_num_experts
            # One row per local expert slot, on the routed experts so that EPLB
            # moves it with the expert weights.
            routed_experts.register_parameter(
                "expert_output_norm_scale",
                nn.Parameter(
                    torch.empty(
                        self.n_local_physical_experts,
                        hidden_size,
                        dtype=torch.float32,
                    ),
                    requires_grad=False,
                ),
            )
        if self.fuses_shared_expert:
            return
        # The token-sharded residual stream runs only on MegaMoE.
        assert not sequence_parallel
        # TP-sharded: its output is reduced before the norm, which needs
        # whole rows.
        linear_quant_config = _non_expert_linear_quant_config(vllm_config.quant_config)
        self.shared_up_proj = ColumnParallelLinear(
            hidden_size,
            config.shared_intermediate_size,
            bias=False,
            quant_config=linear_quant_config,
            prefix=f"{prefix}.shared_up_proj",
        )
        self.shared_down_proj = RowParallelLinear(
            config.shared_intermediate_size,
            hidden_size,
            bias=False,
            quant_config=linear_quant_config,
            prefix=f"{prefix}.shared_down_proj",
        )
        self.shared_expert_output_norm = ErgoNormScale(hidden_size)

    def _init_mega_moe_experts(
        self, vllm_config: VllmConfig, config: ErgoConfig, prefix: str
    ) -> None:
        parallel_config = vllm_config.parallel_config
        if not parallel_config.enable_expert_parallel:
            raise NotImplementedError(
                "Ergo MegaMoE requires expert parallel. Enable it with "
                "--enable-expert-parallel."
            )
        weight_format = _resolve_mega_moe_weight_format(
            vllm_config, f"{prefix}.experts"
        )
        ep_group = get_ep_group()
        if self.n_physical_experts % ep_group.world_size:
            raise ValueError(
                f"{self.n_physical_experts} experts do not divide evenly over "
                f"{ep_group.world_size} EP ranks."
            )
        self.n_local_physical_experts = self.n_physical_experts // ep_group.world_size
        # Each TP rank routes only its shard of the batch.
        max_num_tokens = cdiv(
            vllm_config.scheduler_config.max_num_batched_tokens,
            get_tensor_model_parallel_world_size(),
        )
        assert config.moe_intermediate_size is not None
        assert config.shared_intermediate_size is not None
        self.experts = DeepGemmMegaMoEExperts(
            vllm_config,
            num_experts=self.n_physical_experts,
            num_local_experts=self.n_local_physical_experts,
            experts_start_idx=ep_group.rank_in_group * self.n_local_physical_experts,
            num_logical_experts=self.n_logical_experts,
            top_k=self.top_k,
            hidden_size=config.hidden_size,
            intermediate_size=config.moe_intermediate_size,
            activation=MegaMoEActivation("relu2"),
            weight_format=weight_format,
            shared_experts=MegaMoESharedExpertSpec(
                config.shared_intermediate_size, torch.bfloat16
            ),
            max_num_tokens=max_num_tokens,
            post_expert_norm_eps=self.eps,
            prefix=f"{prefix}.experts",
        )
        # The MegaMoE op looks this layer up by name inside compiled graphs.
        static_forward_context = vllm_config.compilation_config.static_forward_context
        if prefix in static_forward_context:
            raise ValueError(f"Duplicate layer name: {prefix}")
        static_forward_context[prefix] = self

    def physical_to_local_slot(self) -> list[int]:
        """Local slot of each physical expert in the initial arrangement, -1
        when it is on another rank."""
        if isinstance(self.experts, DeepGemmMegaMoEExperts):
            start, end = self.experts.experts_start_idx, self.experts.experts_end_idx
            return [
                p - start if start <= p < end else -1
                for p in range(self.n_physical_experts)
            ]
        expert_map = self.experts.routed_experts.expert_map
        if expert_map is None:
            return list(range(self.n_physical_experts))
        return expert_map.tolist()

    def process_weights_after_loading(self) -> None:
        if isinstance(self.experts, DeepGemmMegaMoEExperts):
            return
        quant_method = self.experts.routed_experts.quant_method
        moe_kernel = getattr(quant_method, "moe_kernel", None)
        experts = None if moe_kernel is None else moe_kernel.fused_experts
        if not isinstance(
            experts,
            (DeepGemmExperts, MarlinExperts, TritonExperts, TrtLlmNvFp4ExpertsBase),
        ):
            raise NotImplementedError(
                "Ergo normalizes every route before the top-k sum, which needs "
                "DeepGEMM, Marlin, Triton or TRTLLM NVFP4 experts; got "
                f"{type(experts).__name__} from {type(quant_method).__name__}."
            )
        experts.post_gemm2_hook = self._finalize_routes
        if isinstance(experts, MarlinExperts):
            # The reference runs its MXFP8 and MXFP4 experts on MXFP8
            # activations.
            experts.emulate_mxfp8_activations = (
                experts.has_mxfp8_weights or experts.has_mxfp4_weights
            )

    def _finalize_routes(
        self, unfinalized: UnfinalizedMoEOutput, output: torch.Tensor
    ) -> None:
        assert isinstance(self.experts, MoERunner)
        routed_experts = self.experts.routed_experts
        expert_rmsnorm_weighted_sum(
            unfinalized,
            routed_experts.expert_output_norm_scale,
            routed_experts.expert_map,
            self.eps,
            output,
        )

    def forward_mega_moe(self, x: torch.Tensor) -> torch.Tensor:
        """Routed plus shared output of the rows of `x`. Under sequence
        parallelism `x` is this rank's token shard; otherwise, with TP > 1,
        each rank routes its shard of the replicated `x` and the shards are
        all-gathered. With TP > 1 the forward context holds the shard's
        padding mask (`ErgoModel.shard_moe_padding_mask`)."""
        if self.sequence_parallel or get_tensor_model_parallel_world_size() == 1:
            return self._forward_mega_moe_local(x)
        num_tokens = x.shape[0]
        return sp_all_gather(self._forward_mega_moe_local(sp_shard(x)), num_tokens)

    def _forward_mega_moe_local(self, x: torch.Tensor) -> torch.Tensor:
        router_logits = torch.mm(x, self.gate_kernel.t(), out_dtype=torch.float32)
        topk_weights, topk_ids = ergo_route(
            router_logits, self.router_bias, self.top_k, self.routed_scaling_factor
        )
        assert isinstance(self.experts, DeepGemmMegaMoEExperts)
        return self.experts(x, topk_weights, topk_ids)

    def _shared_expert(self, x: torch.Tensor) -> torch.Tensor:
        """The TP-sharded shared expert before its norm, on the rows of `x`."""
        up, _ = self.shared_up_proj(x)
        shared, _ = self.shared_down_proj(_relu2(up))
        return shared

    def forward(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor | None]:
        """The routed output and the shared expert's output before its norm,
        which the block boundary applies, on the rows of `x` (a token shard
        under sequence parallelism). A fused shared expert is already normed
        and summed into the routed output; the second output is then None."""
        if self.fuses_shared_expert:
            return torch.ops.vllm.ergo_mega_moe(x, self.prefix), None
        shared = self._shared_expert(x)
        num_tokens = x.shape[0]
        routed_input = sequence_parallel_chunk(x) if self.is_sequence_parallel else x
        router_logits = torch.mm(
            routed_input, self.gate_kernel.t(), out_dtype=torch.float32
        )
        routed = self.experts(hidden_states=routed_input, router_logits=router_logits)
        if self.is_sequence_parallel:
            routed = tensor_model_parallel_all_gather(routed, 0)[:num_tokens]
        return routed, shared


class ErgoBlock(nn.Module):
    def __init__(
        self,
        vllm_config: VllmConfig,
        layer_id: int,
        prefix: str,
        fuse_all_gather: bool = False,
        fuse_reduce_scatter: bool = False,
    ) -> None:
        super().__init__()
        config: ErgoConfig = vllm_config.model_config.hf_config
        hidden_size = config.hidden_size
        eps = config.rms_norm_eps
        quant_config = vllm_config.quant_config
        linear_quant_config = _non_expert_linear_quant_config(quant_config)
        self.dtype = vllm_config.model_config.dtype
        sequence_parallel = use_sequence_parallel_residual(vllm_config)
        self.attention_norm = ErgoRMSNorm(hidden_size, eps)
        self.attention = ErgoAttention(
            config,
            layer_id,
            vllm_config.cache_config,
            linear_quant_config,
            prefix=f"{prefix}.attention",
            sequence_parallel=sequence_parallel,
            fuse_all_gather=fuse_all_gather,
            fuse_reduce_scatter=fuse_reduce_scatter,
        )
        self.post_attention_norm = ErgoRMSNorm(hidden_size, eps)
        self.post_attention_residual = ErgoResidual(hidden_size)
        self.ffn_norm = ErgoRMSNorm(hidden_size, eps)
        self.feed_forward: nn.Module
        if not config.num_experts:
            raise NotImplementedError("Dense Ergo models are not supported yet")
        if config.is_moe_layer(layer_id):
            self.feed_forward = ErgoMoEFeedForward(
                vllm_config,
                config,
                prefix=f"{prefix}.feed_forward",
                sequence_parallel=sequence_parallel,
            )
        else:
            self.feed_forward = ErgoReluSquaredFeedForward(
                config,
                linear_quant_config,
                prefix=f"{prefix}.feed_forward",
                sequence_parallel=sequence_parallel,
            )
        self.post_ffn_norm = ErgoRMSNorm(hidden_size, eps)
        self.post_ffn_residual = ErgoResidual(hidden_size)

    def forward(
        self,
        positions: torch.Tensor,
        residual: torch.Tensor,
        attention_input: torch.Tensor,
        next_norm: ErgoRMSNorm,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Takes the normed attention input, returns the new residual and the
        input of `next_norm`'s projection (the next block or the head); all
        three are token shards under sequence parallelism."""
        residual, ffn_input = residual_norm(
            self.attention(positions, attention_input),
            residual,
            self.post_attention_norm.weight,
            self.post_attention_residual.branch_coefficient,
            self.post_attention_residual.residual_coefficient,
            self.ffn_norm.weight,
            self.post_attention_norm.eps,
        )
        shared = shared_scale = None
        if isinstance(self.feed_forward, ErgoMoEFeedForward):
            ffn_output, shared = self.feed_forward(ffn_input)
            if shared is not None:
                shared_scale = self.feed_forward.shared_expert_output_norm.scale
        else:
            ffn_output = self.feed_forward(ffn_input)
        return residual_norm(
            ffn_output,
            residual,
            self.post_ffn_norm.weight,
            self.post_ffn_residual.branch_coefficient,
            self.post_ffn_residual.residual_coefficient,
            next_norm.weight,
            self.post_ffn_norm.eps,
            shared=shared,
            shared_scale=shared_scale,
        )


@support_torch_compile(dynamic_arg_dims={"input_ids": 0, "positions": -1})
class ErgoModel(nn.Module, EagleModelMixin):
    def __init__(self, *, vllm_config: VllmConfig, prefix: str = "") -> None:
        super().__init__()
        config: ErgoConfig = vllm_config.model_config.hf_config
        self.config = config
        self.dtype = vllm_config.model_config.dtype
        self.start_layer = 0
        self.end_layer = config.num_hidden_layers
        self.sequence_parallel = use_sequence_parallel_residual(vllm_config)
        tp_size = get_tensor_model_parallel_world_size()
        moe_padding_shard = None
        if (
            vllm_config.kernel_config.moe_backend == "deep_gemm_mega_moe"
            and tp_size > 1
            and envs.VLLM_MOE_SKIP_PADDING
        ):
            moe_padding_shard = torch.empty(
                cdiv(vllm_config.scheduler_config.max_num_batched_tokens, tp_size),
                dtype=torch.bool,
            )
        self.register_buffer("moe_padding_shard", moe_padding_shard, persistent=False)
        self.embed_tokens = VocabParallelEmbedding(
            config.vocab_size,
            config.hidden_size,
            params_dtype=torch.float32,
            prefix=f"{prefix}.embed_tokens",
        )
        fuse_all_gather = init_all_gather_fusion(vllm_config, config.hidden_size)
        fuse_reduce_scatter = init_reduce_scatter_fusion(
            vllm_config, config.hidden_size
        )
        self.layers = nn.ModuleList(
            ErgoBlock(
                vllm_config,
                layer_id,
                prefix=f"{prefix}.layers.{layer_id}",
                fuse_all_gather=fuse_all_gather,
                fuse_reduce_scatter=fuse_reduce_scatter,
            )
            for layer_id in range(config.num_hidden_layers)
        )
        self.norm = ErgoRMSNorm(config.hidden_size, config.rms_norm_eps)

    def embed_input_ids(self, input_ids: torch.Tensor) -> torch.Tensor:
        return self.embed_tokens(input_ids)

    @contextmanager
    def shard_moe_padding_mask(self, num_tokens: int) -> Iterator[None]:
        """Inside the block the forward context's padding mask is this TP
        rank's shard of a `num_tokens`-row batch, which MegaMoE routes; the
        rows padding the batch to a multiple of the TP size are padding.
        Computed once per forward into a static buffer, outside the compiled
        forward."""
        if self.moe_padding_shard is None or not is_forward_context_available():
            yield
            return
        forward_context = get_forward_context()
        is_padding = forward_context.is_padding
        forward_context.is_padding = write_shard_padding_mask(
            self.moe_padding_shard,
            None if is_padding is None else is_padding[:num_tokens],
            num_tokens,
            get_tensor_model_parallel_world_size(),
            get_tensor_model_parallel_rank(),
        )
        try:
            yield
        finally:
            forward_context.is_padding = is_padding

    def _embed_shard(
        self, input_ids: torch.Tensor | None, inputs_embeds: torch.Tensor | None
    ) -> torch.Tensor:
        """This rank's token shard of the fp32 embeddings."""
        if inputs_embeds is not None:
            return sp_shard(inputs_embeds)
        assert input_ids is not None
        # One vocab shard owns each token, so the fp32 sum is exact.
        return sp_reduce_scatter(_local_embedding(self.embed_tokens, input_ids))

    def forward(
        self,
        input_ids: torch.Tensor | None,
        positions: torch.Tensor,
        inputs_embeds: torch.Tensor | None = None,
    ) -> torch.Tensor | tuple[torch.Tensor, list[torch.Tensor]]:
        num_tokens = positions.shape[0]
        if self.sequence_parallel:
            inputs_embeds = self._embed_shard(input_ids, inputs_embeds)
        elif inputs_embeds is None:
            assert input_ids is not None
            inputs_embeds = self.embed_input_ids(input_ids)
        residual = inputs_embeds.float()
        hidden_states = self.layers[0].attention_norm(residual).to(self.dtype)
        aux_hidden_states: list[torch.Tensor] = []
        for layer_id, layer in enumerate(self.layers):
            # The aux state of layer i is the output of layer i - 1.
            if layer_id in self.aux_hidden_state_layers:
                aux = residual.to(self.dtype)
                if self.sequence_parallel:
                    aux = sp_all_gather(aux, num_tokens)
                aux_hidden_states.append(aux)
            next_norm = (
                self.layers[layer_id + 1].attention_norm
                if layer_id + 1 < len(self.layers)
                else self.norm
            )
            residual, hidden_states = layer(
                positions, residual, hidden_states, next_norm
            )
        if self.sequence_parallel:
            hidden_states = sp_all_gather(hidden_states, num_tokens)
        if aux_hidden_states:
            return hidden_states, aux_hidden_states
        return hidden_states


class ErgoForCausalLM(nn.Module, SupportsEagle3, MixtureOfExperts):
    _is_prequant_experts: bool = False
    # Checkpoint names for `quantized_layers`; load_weights maps tensors itself.
    hf_to_vllm_mapper = WeightsMapper(orig_to_new_prefix={"layers.": "model.layers."})

    def __init__(self, *, vllm_config: VllmConfig, prefix: str = "") -> None:
        super().__init__()
        config: ErgoConfig = vllm_config.model_config.hf_config
        self.config = config
        self._is_prequant_experts = isinstance(
            vllm_config.quant_config, (Mxfp4Config, ModelOptMxFp8Config)
        )
        self.model = ErgoModel(vllm_config=vllm_config, prefix=f"{prefix}model")
        self.lm_head = ParallelLMHead(
            config.vocab_size,
            config.hidden_size,
            prefix=f"{prefix}lm_head",
        )
        self.logits_processor = LogitsProcessor(config.vocab_size)
        self._initial_slots: list[tuple[int, int, int]] | None = None
        # MegaMoE norm-scale tables hold routed and shared rows, which reloads
        # may send in separate load_weights calls; each table is reported
        # loaded once both parts are.
        self._norm_scale_parts: dict[str, set[str]] = defaultdict(set)

        moe_ffns = [m for m in self.modules() if isinstance(m, ErgoMoEFeedForward)]
        self.moe_layers = [m.experts for m in moe_ffns]
        example = moe_ffns[0]
        self.num_moe_layers = len(moe_ffns)
        self.num_expert_groups = 1
        self.num_logical_experts = example.n_logical_experts
        self.num_physical_experts = example.n_physical_experts
        self.num_local_physical_experts = example.n_local_physical_experts
        self.num_routed_experts = example.n_logical_experts
        # The shared expert is never a routed (EPLB) expert slot.
        self.num_shared_experts = 0
        self.num_redundant_experts = example.n_redundant_experts

    def update_physical_experts_metadata(
        self,
        num_physical_experts: int,
        num_local_physical_experts: int,
    ) -> None:
        assert self.num_local_physical_experts == num_local_physical_experts
        self.num_physical_experts = num_physical_experts
        self.num_redundant_experts = num_physical_experts - self.num_logical_experts
        for moe in self.modules():
            if isinstance(moe, ErgoMoEFeedForward):
                moe.n_physical_experts = num_physical_experts
                moe.n_redundant_experts = self.num_redundant_experts
                moe.experts.update_expert_map()

    def set_aux_hidden_state_layers(self, layers: tuple[int, ...]) -> None:
        self.model._set_aux_hidden_state_layers(layers)

    def get_eagle3_default_aux_hidden_state_layers(self) -> tuple[int, ...]:
        num_layers = self.config.num_hidden_layers
        return (2, num_layers // 2, num_layers - 3)

    def embed_input_ids(self, input_ids: torch.Tensor) -> torch.Tensor:
        return self.model.embed_input_ids(input_ids)

    def forward(
        self,
        input_ids: torch.Tensor | None,
        positions: torch.Tensor,
        intermediate_tensors=None,
        inputs_embeds: torch.Tensor | None = None,
    ) -> torch.Tensor | tuple[torch.Tensor, list[torch.Tensor]]:
        with self.model.shard_moe_padding_mask(positions.shape[0]):
            return self.model(input_ids, positions, inputs_embeds)

    def compute_logits(self, hidden_states: torch.Tensor) -> torch.Tensor | None:
        return self.logits_processor(self.lm_head, hidden_states)

    def compute_logits_local(self, hidden_states: torch.Tensor) -> torch.Tensor:
        """This TP rank's vocab shard of `compute_logits`, not gathered."""
        return self.logits_processor(self.lm_head, hidden_states, skip_gather=True)

    def _first_moe(self) -> ErgoMoEFeedForward | None:
        return next(
            (m for m in self.modules() if isinstance(m, ErgoMoEFeedForward)), None
        )

    def _initial_local_slots(self) -> list[tuple[int, int, int]]:
        """`(physical expert, local slot, logical expert)` of each local physical
        expert in the initial EPLB arrangement, ordered by slot."""
        if self._initial_slots is None:
            moe = self._first_moe()
            assert moe is not None
            physical_to_logical = (
                EplbState.build_initial_global_physical_to_logical_map(
                    moe.n_logical_experts, moe.n_redundant_experts
                )
            )
            slot_of = moe.physical_to_local_slot()
            self._initial_slots = sorted(
                (
                    (physical, slot, physical_to_logical[physical])
                    for physical, slot in enumerate(slot_of)
                    if slot >= 0
                ),
                key=lambda entry: entry[1],
            )
        return self._initial_slots

    def is_unused_checkpoint_weight(self, name: str) -> bool:
        """Expert slabs holding none of this rank's experts are never read."""
        slab = _EXPERT_SLAB_RE.fullmatch(name)
        # NVFP4 input scales may be global over all experts.
        if slab is None or slab.group(3) == "_input_scale":
            return False
        first, end = int(slab.group(4)), int(slab.group(5))
        return not any(
            first <= logical < end for _, _, logical in self._initial_local_slots()
        )

    def load_weights(self, weights: Iterable[tuple[str, torch.Tensor]]) -> set[str]:
        params = dict(self.named_parameters())
        loaded: set[str] = set()
        norm_scale_parts = self._norm_scale_parts
        for checkpoint_name, weight in weights:
            if checkpoint_name.startswith("output."):
                name = "lm_head." + checkpoint_name.removeprefix("output.")
            else:
                name = "model." + checkpoint_name.replace(
                    "tok_embeddings.", "embed_tokens.", 1
                )
            fused_shared = self._load_fused_shared_expert(name, weight)
            if fused_shared is not None:
                if fused_shared.endswith(".post_expert_norm_scale"):
                    norm_scale_parts[fused_shared].add("shared")
                else:
                    loaded.add(fused_shared)
                continue
            slab = _EXPERT_SLAB_RE.fullmatch(name)
            if slab is not None:
                loaded |= self._load_expert_slab(
                    slab.group(1).rsplit(".", 1)[0],
                    slab.group(2),
                    int(slab.group(4)),
                    weight,
                    slab.group(3),
                )
                continue
            whole = _EXPERT_WHOLE_RE.fullmatch(name)
            if whole is not None:
                if self._is_prequant_experts:
                    loaded |= self._load_prequant_expert_tensor(
                        whole.group(1),
                        whole.group(2),
                        whole.group(3) is not None,
                        weight,
                    )
                else:
                    if whole.group(3) is not None:
                        raise ValueError(
                            f"Unexpected expert scale {checkpoint_name} without "
                            "pre-quantized expert quantization_config"
                        )
                    loaded |= self._load_expert_slab(
                        whole.group(1),
                        whole.group(2),
                        0,
                        weight,
                    )
                continue
            if name.endswith(".attention.wqkv.weight"):
                module = self.get_submodule(name.removesuffix(".weight"))
                assert isinstance(module, QKVParallelLinear)
                q, k, v = weight.split(
                    [
                        module.total_num_heads * module.head_size,
                        module.total_num_kv_heads * module.head_size,
                        module.total_num_kv_heads * module.head_size,
                    ]
                )
                # The parameter's loader: online quantization wraps it to
                # quantize the layer once all of it has loaded.
                for shard_id, shard in (("q", q), ("k", k), ("v", v)):
                    module.weight.weight_loader(module.weight, shard, shard_id)
            elif name.endswith((".shared_up_proj", ".shared_down_proj")):
                # [in, out] in the checkpoint.
                module = self.get_submodule(name)
                module.weight.weight_loader(module.weight, weight.t())
                name += ".weight"
            elif name.endswith(".feed_forward.expert_output_norm.scale"):
                # [num_experts, hidden]: keep the rows of the local slots.
                name = name.removesuffix(".expert_output_norm.scale")
                if isinstance(self.get_submodule(name).experts, DeepGemmMegaMoEExperts):
                    name += ".experts.post_expert_norm_scale"
                    param = params[name]
                    param.weight_loader(param, weight)
                    norm_scale_parts[name].add("routed")
                    continue
                name += ".experts.routed_experts.expert_output_norm_scale"
                param = params[name]
                logicals = [logical for _, _, logical in self._initial_local_slots()]
                # Through the weight loader, so online quantization's layerwise
                # loading counts these elements toward the layer.
                weight_loader = getattr(param, "weight_loader", default_weight_loader)
                weight_loader(param, weight[logicals])
            elif name.endswith(".feed_forward.gate_kernel"):
                # [hidden, num_experts] in the checkpoint.
                params[name].data.copy_(weight.t().to(torch.bfloat16))
            else:
                param = params[name]
                weight_loader = getattr(param, "weight_loader", None)
                if weight_loader is None:
                    if param.shape != weight.shape:
                        raise ValueError(
                            f"Ergo weight {checkpoint_name} has shape "
                            f"{tuple(weight.shape)}, expected {tuple(param.shape)}"
                        )
                    param.data.copy_(weight)
                else:
                    weight_loader(param, weight)
            loaded.add(name)
        for name in [n for n, p in norm_scale_parts.items() if len(p) == 2]:
            del norm_scale_parts[name]
            loaded.add(name)
        return loaded

    def _load_fused_shared_expert(self, name: str, weight: torch.Tensor) -> str | None:
        """Load a shared-expert tensor into the MegaMoE layer that fuses it;
        return the parameter name, or None for any other tensor."""
        layer, sep, leaf = name.partition(".feed_forward.")
        if not sep or leaf not in _SHARED_EXPERT_SHARDS:
            return None
        feed_forward = self.get_submodule(f"{layer}.feed_forward")
        if not getattr(feed_forward, "fuses_shared_expert", False):
            return None
        experts = feed_forward.experts
        assert isinstance(experts, DeepGemmMegaMoEExperts)
        shard_id = _SHARED_EXPERT_SHARDS[leaf]
        if shard_id is None:
            param_name = "post_expert_norm_scale"
            param = experts.post_expert_norm_scale
            param.weight_loader(param, weight, shard_id="shared")
        else:
            # [in, out] in the checkpoint.
            param_name = experts.load_shared_expert_weight(
                f"shared_experts.{shard_id}.weight", weight.t().to(torch.bfloat16)
            ).removeprefix("experts.")
        return f"{layer}.feed_forward.experts.{param_name}"

    def _load_expert_slab(
        self,
        feed_forward_name: str,
        leaf: str,
        first: int,
        slab: torch.Tensor,
        field: str | None = None,
    ) -> set[str]:
        """Load the logical experts `first`.. of a BF16 `[num, in, out]` slab,
        or of an NVFP4 `field` slab (`[num, out, ...]`, `[num]` for per-expert
        scales), into every physical expert that replicates them; the experts'
        weight loader keeps only the local ones (and all input scales when
        they are global)."""
        experts = self.get_submodule(f"{feed_forward_name}.experts")
        if isinstance(experts, DeepGemmMegaMoEExperts):
            return {
                f"{feed_forward_name}.experts.{name}"
                for name in load_mxfp8_expert_slab(experts, leaf, first, slab)
            }
        routed_experts = experts.routed_experts
        nvfp4 = isinstance(routed_experts.quant_method, ModelOptNvFp4FusedMoE)
        if field is not None and not nvfp4:
            raise ValueError(
                f"Unexpected {feed_forward_name}.{leaf}{field} slab: its routed "
                "experts are not NVFP4 in quantized_layers"
            )
        shard_id, base = ("w1", "w13") if leaf == "up_proj" else ("w2", "w2")
        param_name = f"{base}_{(field or '_weight').removeprefix('_')}"
        param = getattr(routed_experts, param_name)
        if nvfp4:
            moe = self._first_moe()
            assert moe is not None
            slots = enumerate(
                EplbState.build_initial_global_physical_to_logical_map(
                    moe.n_logical_experts, moe.n_redundant_experts
                )
            )
        else:
            slots = ((p, logical) for p, _, logical in self._initial_local_slots())
        for physical, logical in slots:
            if first <= logical < first + slab.shape[0]:
                expert = slab[logical - first]
                param.weight_loader(
                    param,
                    expert if nvfp4 else expert.t(),
                    param_name,
                    shard_id=shard_id,
                    expert_id=physical,
                )
        return {
            name
            for name, _ in routed_experts.named_parameters(
                prefix=f"{feed_forward_name}.experts.routed_experts"
            )
            if name.endswith(param_name)
        }

    def _load_prequant_expert_tensor(
        self,
        feed_forward_name: str,
        leaf: str,
        is_scale: bool,
        tensor: torch.Tensor,
    ) -> set[str]:
        """Load a pre-quantized MXFP4 (`[E, out, in//2]`) or MXFP8 (`[E, out, in]`)
        weight or `[E, out, in//32]` UE8M0 scale tensor into MegaMoE (SM100+) or
        RoutedExperts (e.g. Marlin W4A16 on H200; `ModelOptMxFp8FusedMoE` does
        not support EPLB)."""
        experts = self.get_submodule(f"{feed_forward_name}.experts")
        shard_id, base = ("w1", "w13") if leaf == "up_proj" else ("w2", "w2")
        param_name = f"{base}_weight_scale" if is_scale else f"{base}_weight"
        if isinstance(experts, DeepGemmMegaMoEExperts):
            param = getattr(experts, param_name)
            local_logicals = {
                p % experts.num_logical_experts
                for p in range(experts.experts_start_idx, experts.experts_end_idx)
            }
            for logical in sorted(local_logicals):
                param.weight_loader(
                    param,
                    tensor[logical],
                    param_name,
                    shard_id=shard_id,
                    expert_id=logical,
                )
            return {f"{feed_forward_name}.experts.{param_name}"}
        routed_experts = experts.routed_experts
        param = getattr(routed_experts, param_name)
        for physical, _, logical in self._initial_local_slots():
            param.weight_loader(
                param,
                tensor[logical],
                param_name,
                shard_id=shard_id,
                expert_id=physical,
            )
        return {
            name
            for name, _ in routed_experts.named_parameters(
                prefix=f"{feed_forward_name}.experts.routed_experts"
            )
            if name.endswith(param_name)
        }
