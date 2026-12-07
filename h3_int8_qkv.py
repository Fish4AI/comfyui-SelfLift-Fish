"""Reuse ConvRot INT8 inputs while retaining the native CUDA projection."""

from functools import lru_cache
from importlib.metadata import PackageNotFoundError, version

import comfy_kitchen as ck
import torch
from comfy.quant_ops import QuantizedTensor


@lru_cache(maxsize=1)
def _validated_backend():
    # Kitchen does not expose a public prequantized linear API in this release.
    # The split path below has been checked against its ordinary INT8 linear.
    try:
        if version("comfy-kitchen") != "0.2.42":
            return None
        from comfy_kitchen.backends import cuda
    except (PackageNotFoundError, ImportError):
        return None
    required = (
        "_CONVROT_FUSED_MAX_K",
        "_convrot_fused_shared_memory_fits",
        "quantize_int8_rowwise_convrot64",
        "_int4_linear_via_int8_values",
    )
    return cuda if all(hasattr(cuda, name) for name in required) else None


def backend_for(x, weight):
    if (not x.is_cuda or torch.version.hip or x.dtype != torch.bfloat16
            or not isinstance(weight, QuantizedTensor)
            or weight._layout_cls != "TensorWiseINT8Layout"):
        return None
    backend = _validated_backend()
    if backend is None:
        return None
    params = weight._params
    k = weight.shape[-1]
    if (not params.convrot or params.convrot_groupsize != 256 or params.tiled
            or params.scale.numel() != weight.shape[0]
            or k % 256 or not ck.registry.is_available("cuda")
            or torch.cuda.get_device_capability(x.device) < (8, 0)):
        return None
    if 256 <= k <= backend._CONVROT_FUSED_MAX_K:
        return backend
    return None


def prepare(backend, x, weight, bias):
    """Use the exact fused ConvRot quantizer selected by native INT8 linear."""
    if not backend._convrot_fused_shared_memory_fits(x, x.shape[-1], 256):
        return None
    from comfy_kitchen.exceptions import NoCapableBackendError

    # Respect the configured backend, including thread-local overrides.
    try:
        selected = ck.registry.get_capable_backend("int8_linear", kwargs={
            "x": x, "weight": weight._qdata, "weight_scale": weight._params.scale,
            "bias": bias, "out_dtype": x.dtype, "convrot": True, "convrot_groupsize": 256,
        })
    except NoCapableBackendError:
        return None
    if selected != "cuda":
        return None
    return backend.quantize_int8_rowwise_convrot64(x.contiguous(), 256)


def project(backend, prepared, weight, bias, dtype):
    qdata, scale = prepared
    # The grouped-weight fallback uses the same native GEMM with unpacked INT8
    # weights and a row scale. It does not decode or requantize these operands.
    return backend._int4_linear_via_int8_values(
        qdata, weight._qdata, scale, weight._params.scale, bias, dtype)
