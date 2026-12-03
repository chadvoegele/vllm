# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""vLLM general plugin: native NVFP4 routed experts for Ergo."""

import importlib
import sys

from vllm_ergo_nvfp4.adapter import patch_ergo_model

_ERGO_PACKAGE = "vllm.models.ergo"
_ERGO_MODEL = "vllm.models.ergo.model"


def register() -> None:
    """Patch Ergo when the registry first resolves `ErgoForCausalLM`, so that
    processes that never build the model skip its imports. A no-op outside
    the Ergo image; safe to call repeatedly."""
    try:
        package = importlib.import_module(_ERGO_PACKAGE)
    except ImportError:
        return
    if _ERGO_MODEL in sys.modules:
        patch_ergo_model(sys.modules[_ERGO_MODEL])
        return
    resolve = package.__getattr__
    if getattr(resolve, "_ergo_nvfp4", False):
        return

    def __getattr__(name: str):
        value = resolve(name)
        if name == "ErgoForCausalLM":
            patch_ergo_model(sys.modules[_ERGO_MODEL])
        return value

    __getattr__._ergo_nvfp4 = True  # type: ignore[attr-defined]
    package.__getattr__ = __getattr__
