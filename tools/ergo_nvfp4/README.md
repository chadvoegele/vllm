# Ergo NVFP4 adapter

vLLM general plugin that serves Ergo checkpoints with NVFP4 (ModelOpt
`quant_algo: NVFP4`) routed experts in the public
`vllm/vllm-openai:amazon-fmr-ergo` image, without rebuilding it.

```bash
pip install --no-deps --no-build-isolation ./tools/ergo_nvfp4
vllm serve <nvfp4-checkpoint> --enable-expert-parallel \
    --moe-backend flashinfer_trtllm   # or marlin
```

## Behavior

- Each expert's output is RMS-normalized with its own scale before the
  weighted top-k sum, by the image's Ergo hook (`_finalize_routes`).
- FlashInfer TRTLLM NVFP4 experts run modular: vLLM routes, and the adapter
  passes each launch's route ids to the hook. Marlin NVFP4 needs no change.
- Attention, dense FFN and shared-expert linears stay unquantized.
- `--moe-backend deep_gemm_mega_moe` is rejected: MegaMoE runs MXFP4/MXFP8.
- Other NVFP4 MoE backends fail at load (no per-expert norm hook).

## Checkpoint layout

`config.json` declares `"quantization_config": {"quant_method": "modelopt",
"quant_algo": "NVFP4", "group_size": 16}`. Expert tensors are stacked like
Ergo's MXFP4 experts, with ModelOpt scale names:

| Tensor | dtype | shape |
| --- | --- | --- |
| `layers.N.feed_forward.{up,down}_proj` | uint8 (2 x FP4) | `[E, out, in // 2]` |
| `..._proj_scale` | float8_e4m3fn | `[E, out, in // 16]` |
| `..._proj_scale_2` | float32 | `[E]` or scalar |
| `..._proj_input_scale` | float32 | `[E]` or scalar |

## Tests

```bash
python -m pytest tools/ergo_nvfp4/tests -v
```

`test_adapter.py` is synthetic and needs only torch. `test_image.py` runs
inside the image (CPU suffices) and skips elsewhere.
