# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Ergo model entry point; `strict_thinking` imports without the model."""

from importlib import import_module
from typing import Any

__all__ = ["ErgoForCausalLM"]


def __getattr__(name: str) -> Any:
    if name != "ErgoForCausalLM":
        raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
    model_cls = getattr(import_module(".model", __name__), name)
    globals()[name] = model_cls
    return model_cls
