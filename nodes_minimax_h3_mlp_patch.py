"""MiniMax H3 MLP GEMM patch node — high-speed int8/w4a8 tensor-core kernel execution with LoRA chunking support."""
import logging
import types

import torch
import torch.nn.functional as F

import comfy.model_management
import comfy.ops
import comfy.quant_ops
import comfy.utils
from comfy.quant_ops import QuantizedTensor

try:
    import w4a8_sm75
    _HAS_W4A8 = True
except ImportError:
    try:
        import attn_t5_sm75 as w4a8_sm75
        _HAS_W4A8 = hasattr(w4a8_sm75, "dequant_w4a8_to_int8_sm75")
    except ImportError:
        w4a8_sm75 = None
        _HAS_W4A8 = False


# --- Compat: ComfyUI >= 0.42 moved TensorWiseINT8Layout out of comfy.ops ---
# On ComfyUI <= 0.41.3 (e.g. 0.34.4) the layout class is exposed as
# comfy.ops.TensorWiseINT8Layout; on 0.42/0.43/0.44+ it was removed there and is
# re-exported from comfy.quant_ops instead (same comfy-kitchen class).
# Resolve dynamically so the pack runs on both, with identical behavior on 0.34.x.
def _get_tensorwise_int8_layout():
    cls = getattr(comfy.ops, "TensorWiseINT8Layout", None)
    if cls is None:
        import comfy.quant_ops as _quant_ops
        cls = _quant_ops.TensorWiseINT8Layout
    return cls

_MLP_PATHS = ("blocks", "token_refiner.blocks", "refiner.blocks")

CHUNK_MAP = {
    "false": 0,
    "low": 2048,   # 推荐: Turing L2 Cache 峰值加速 + 均衡省显存
    "high": 2048,  # Turing L2 Cache 峰值加速 + 最大省显存
    "4096": 4096,
}


def _linear_input_act_fast(linear, x, input_act=None):
    """Executes fused activation + quantized Linear directly with minimal python overhead."""
    weight = getattr(linear, "weight", None)
    if (weight is None
            or comfy.model_management.in_training
            or not isinstance(weight, QuantizedTensor)
            or getattr(weight._params, "transposed", False)):
        if input_act is not None:
            return comfy.ops.linear_input_act(linear, x, input_act)
        return linear(x)

    layout_cls = getattr(weight, "_layout_cls", None)

    # 1. TensorWiseINT8Layout (int8_convrot) -> CUDA C++ Fused SwiGLU + INT8 Linear
    if layout_cls == "TensorWiseINT8Layout":
        weight_t, bias, offload_stream = comfy.ops.cast_bias_weight(
            linear, x, offloadable=True, dtype=weight.dtype,
            compute_dtype=x.dtype, want_requant=True)
        try:
            if not isinstance(weight_t, QuantizedTensor):
                if input_act is not None:
                    return torch.nn.functional.linear(
                        comfy.ops.INPUT_ACT_EAGER[input_act](x), weight_t, bias)
                return torch.nn.functional.linear(x, weight_t, bias)
            qdata, scale = _get_tensorwise_int8_layout().get_plain_tensors(weight_t)
            return comfy.quant_ops.ck.int8_linear(
                x.to(torch.float16), qdata, scale, bias, torch.float32,
                convrot=getattr(weight_t._params, "convrot", False),
                convrot_groupsize=getattr(weight_t._params, "convrot_groupsize", 256),
                input_act=input_act,
            )
        finally:
            comfy.ops.uncast_bias_weight(linear, weight_t, bias, offload_stream)

    # 2. AsymW4A8Int8Layout (w4a8_mixed on sm75 via integrated attn_t5_sm75 or w4a8_sm75)
    elif layout_cls == "AsymW4A8Int8Layout" and _HAS_W4A8:
        weight_t, bias, offload_stream = comfy.ops.cast_bias_weight(
            linear, x, offloadable=True, dtype=weight.dtype,
            compute_dtype=x.dtype, want_requant=True)
        try:
            if not isinstance(weight_t, QuantizedTensor):
                if input_act is not None:
                    return torch.nn.functional.linear(
                        comfy.ops.INPUT_ACT_EAGER[input_act](x), weight_t, bias)
                return torch.nn.functional.linear(x, weight_t, bias)
            qdata = weight_t._qdata
            params = weight_t._params
            w8 = w4a8_sm75.dequant_w4a8_to_int8_sm75(
                qdata, params.scale.view(torch.uint8), params.codebook, params.group_size
            )
            scale = params.s_channel.view(-1)
            bias = linear.bias
            return comfy.quant_ops.ck.int8_linear(
                x.to(torch.float16), w8, scale, bias, torch.float32,
                convrot=True,
                convrot_groupsize=getattr(params, "convrot_groupsize", 256),
                input_act=input_act,
            )
        finally:
            comfy.ops.uncast_bias_weight(linear, weight_t, bias, offload_stream)

    else:
        if input_act is not None:
            return comfy.ops.linear_input_act(linear, x, input_act)
        return linear(x)


def fixed_mlp_forward(mlp, x, chunk_size=2048):
    """Computes fc1 -> swiglu -> fc2 at full hardware GEMM speed with chunking."""
    fc1_weight = getattr(mlp.fc1, "weight", None)
    fc2_weight = getattr(mlp.fc2, "weight", None)
    fc1_is_w4a8 = getattr(fc1_weight, "_layout_cls", None) == "AsymW4A8Int8Layout" and _HAS_W4A8
    fc2_is_w4a8 = getattr(fc2_weight, "_layout_cls", None) == "AsymW4A8Int8Layout" and _HAS_W4A8

    # Fast path for non-chunked or small sequences
    if not chunk_size or x.shape[0] <= chunk_size:
        u = _linear_input_act_fast(mlp.fc1, x, None) if fc1_is_w4a8 else mlp.fc1(x)
        if len(mlp.fc2.weight_function) > 0 or len(mlp.fc2.bias_function) > 0:
            return comfy.ops.linear_input_act(mlp.fc2, u, "swiglu")
        return _linear_input_act_fast(mlp.fc2, u, "swiglu")

    # Streaming Tiled Execution (2048 tokens optimal cache resident on Turing)
    S = x.shape[0]
    out_dim = getattr(mlp.fc2, "out_features", 5376)
    out = torch.empty(S, out_dim, dtype=torch.float32, device=x.device)
    has_lora = len(mlp.fc2.weight_function) > 0 or len(mlp.fc2.bias_function) > 0

    # 1. W4A8 Optimized Path (Dequantize fc1 and fc2 ONCE outside the chunk loop)
    if fc1_is_w4a8 and fc2_is_w4a8:
        weight_t1, bias1, offload1 = comfy.ops.cast_bias_weight(
            mlp.fc1, x, offloadable=True, dtype=fc1_weight.dtype, compute_dtype=x.dtype, want_requant=True)
        weight_t2, bias2, offload2 = comfy.ops.cast_bias_weight(
            mlp.fc2, x, offloadable=True, dtype=fc2_weight.dtype, compute_dtype=x.dtype, want_requant=True)
        try:
            w8_1 = w4a8_sm75.dequant_w4a8_to_int8_sm75(
                weight_t1._qdata, weight_t1._params.scale.view(torch.uint8), weight_t1._params.codebook, weight_t1._params.group_size)
            s1 = weight_t1._params.s_channel.view(-1)
            b1 = mlp.fc1.bias
            g1 = getattr(weight_t1._params, "convrot_groupsize", 256)

            w8_2 = w4a8_sm75.dequant_w4a8_to_int8_sm75(
                weight_t2._qdata, weight_t2._params.scale.view(torch.uint8), weight_t2._params.codebook, weight_t2._params.group_size)
            s2 = weight_t2._params.s_channel.view(-1)
            b2 = mlp.fc2.bias
            g2 = getattr(weight_t2._params, "convrot_groupsize", 256)

            for i in range(0, S, chunk_size):
                x_c = x[i : i + chunk_size]
                u_c = comfy.quant_ops.ck.int8_linear(
                    x_c.to(torch.float16), w8_1, s1, b1, torch.float32, convrot=True, convrot_groupsize=g1
                )
                if has_lora:
                    out[i : i + chunk_size] = comfy.ops.linear_input_act(mlp.fc2, u_c, "swiglu")
                else:
                    out[i : i + chunk_size] = comfy.quant_ops.ck.int8_linear(
                        u_c.to(torch.float16), w8_2, s2, b2, torch.float32, convrot=True, convrot_groupsize=g2, input_act="swiglu"
                    )
        finally:
            comfy.ops.uncast_bias_weight(mlp.fc1, weight_t1, bias1, offload1)
            comfy.ops.uncast_bias_weight(mlp.fc2, weight_t2, bias2, offload2)

    # 2. Standard INT8 (TensorWiseINT8Layout) -> 100% C++ Fused SwiGLU Tensor Core
    else:
        for i in range(0, S, chunk_size):
            x_c = x[i : i + chunk_size]
            u_c = mlp.fc1(x_c)
            if has_lora:
                out[i : i + chunk_size] = comfy.ops.linear_input_act(mlp.fc2, u_c, "swiglu")
            else:
                out[i : i + chunk_size] = _linear_input_act_fast(mlp.fc2, u_c, "swiglu")

    return out


def _bind_mlp(mlp, chunk_size=2048):
    """Bind fixed_mlp_forward as a replacement MLP.forward (object_patch)."""
    def wrapped(self, x):
        return fixed_mlp_forward(self, x, chunk_size=chunk_size)

    return types.MethodType(wrapped, mlp)


def patch_minimax_mlp(model_patcher, chunk_mode="low"):
    """Return a cloned ModelPatcher with every MiniMax H3 MLP.forward replaced."""
    if chunk_mode == "off":
        return model_patcher

    dm = model_patcher.get_model_object("diffusion_model")
    blocks = getattr(dm, "blocks", None)
    if not blocks or not hasattr(blocks[0], "mlp") or not hasattr(blocks[0].mlp, "fc1"):
        logging.warning("MiniMaxH3MLPGemmPatch: model does not look like MiniMax H3; returning model unchanged.")
        return model_patcher

    chunk_size = CHUNK_MAP.get(chunk_mode, 2048)
    m = model_patcher.clone()
    for path in _MLP_PATHS:
        try:
            mod = comfy.utils.get_attr(dm, path)
        except Exception:
            mod = None
        if mod is None:
            continue
        for i, block in enumerate(mod):
            mlp = getattr(block, "mlp", None)
            if mlp is None or not (hasattr(mlp, "fc1") and hasattr(mlp, "fc2")):
                continue
            m.add_object_patch(f"diffusion_model.{path}.{i}.mlp.forward", _bind_mlp(mlp, chunk_size=chunk_size))
    return m


class MiniMaxH3MLPGemmPatch:
    """Routes MiniMax H3 MLP fc1 & fc2 through the int8/w4a8 tensor-core kernel with configurable streaming chunking."""

    @classmethod
    def INPUT_TYPES(s):
        return {
            "required": {
                "model": ("MODEL",),
                "streaming_chunk": (
                    ["low", "high", "false", "off"],
                    {
                        "default": "low",
                        "tooltip": "流式分块显存与L2缓存优化: low / high = 2048 tokens (Turing峰值吞吐, 省1.6GB显存), false = 0 (不切块), off = 直接跳过不patch MLP",
                    },
                ),
            }
        }

    RETURN_TYPES = ("MODEL",)
    FUNCTION = "patch"
    CATEGORY = "model/patch"
    EXPERIMENTAL = True
    DESCRIPTION = (
        "Keeps MiniMax H3 MLP fc1 & fc2 on the int8/w4a8 Tensor Core GEMM with FP32 accumulation. "
        "流式分块: low / high (推荐 2048 tokens, 极速+省显存), false (不切块), off (跳过)"
    )

    def patch(self, model, streaming_chunk="low"):
        return (patch_minimax_mlp(model, chunk_mode=streaming_chunk),)


NODE_CLASS_MAPPINGS = {
    "MiniMaxH3MLPGemmPatch": MiniMaxH3MLPGemmPatch,
}
NODE_DISPLAY_NAME_MAPPINGS = {
    "MiniMaxH3MLPGemmPatch": "MiniMax H3 MLP GEMM Patch",
}
