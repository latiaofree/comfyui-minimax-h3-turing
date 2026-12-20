"""
minimax_h3_fp16_fix.py:
High-precision FP32 residual stream and safe FP32 out_proj accumulation for MiniMax H3.
Maintains exact mathematical equivalence on Turing (sm75) without black frames or numerical overflow.
Activated automatically on models connected to PatchTuringCutlassAttention (no --fp16-unet CLI required).
"""
import logging
import os
import sys
import types

import torch
import torch.nn.functional as F

import comfy.cli_args as cli_args
import comfy.ldm.minimax.model as mm
import comfy.model_base as mb
import comfy.model_management
import comfy.ops
import comfy.quant_ops

try:
    from . import attn_t5_sm75 as w4a8_sm75
    _HAS_W4A8 = hasattr(w4a8_sm75, "dequant_w4a8_to_int8_sm75")
except Exception:
    try:
        import attn_t5_sm75 as w4a8_sm75
        _HAS_W4A8 = hasattr(w4a8_sm75, "dequant_w4a8_to_int8_sm75")
    except Exception:
        w4a8_sm75 = None
        _HAS_W4A8 = False

logger = logging.getLogger("MiniMaxH3-FP16-Fix")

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



def safe_out_proj_fixed(linear, x):
    """
    Computes out_proj with FP32 accumulation to safely handle attention-sink activations (>2M-4M)
    without overflowing FP16 (65504).
    """
    weight = getattr(linear, "weight", None)
    if (weight is None
            or comfy.model_management.in_training
            or not isinstance(weight, comfy.quant_ops.QuantizedTensor)
            or getattr(weight._params, "transposed", False)):
        return linear(x)

    layout_cls = getattr(weight, "_layout_cls", None)

    # 1. AsymW4A8Int8Layout (w4a8_mixed on sm75)
    if layout_cls == "AsymW4A8Int8Layout" and _HAS_W4A8:
        weight_t, bias, offload_stream = comfy.ops.cast_bias_weight(
            linear, x, offloadable=True, dtype=weight.dtype,
            compute_dtype=x.dtype, want_requant=True)
        try:
            if not isinstance(weight_t, comfy.quant_ops.QuantizedTensor):
                return torch.nn.functional.linear(x, weight_t, bias)
            qdata = weight_t._qdata
            params = weight_t._params
            w8 = w4a8_sm75.dequant_w4a8_to_int8_sm75(
                qdata, params.scale.view(torch.uint8), params.codebook, params.group_size
            )
            scale = params.s_channel.view(-1)
            bias = linear.bias
            return comfy.quant_ops.ck.int8_linear(
                x.to(torch.float16) if x.dtype != torch.float16 else x,
                w8, scale, bias, torch.float32,
                convrot=True,
                convrot_groupsize=getattr(params, "convrot_groupsize", 256)
            )
        finally:
            comfy.ops.uncast_bias_weight(linear, weight_t, bias, offload_stream)

    # 2. TensorWiseINT8Layout (int8_convrot)
    elif layout_cls == "TensorWiseINT8Layout":
        weight_t, bias, offload_stream = comfy.ops.cast_bias_weight(
            linear, x, offloadable=True, dtype=weight.dtype,
            compute_dtype=x.dtype, want_requant=True)
        try:
            if not isinstance(weight_t, comfy.quant_ops.QuantizedTensor):
                return torch.nn.functional.linear(x, weight_t, bias)
            qdata, scale = _get_tensorwise_int8_layout().get_plain_tensors(weight_t)
            return comfy.quant_ops.ck.int8_linear(
                x.to(torch.float16) if x.dtype != torch.float16 else x,
                qdata, scale, bias, torch.float32,
                convrot=getattr(weight_t._params, "convrot", False),
                convrot_groupsize=getattr(weight_t._params, "convrot_groupsize", 256)
            )
        finally:
            comfy.ops.uncast_bias_weight(linear, weight_t, bias, offload_stream)

    else:
        return linear(x)


# Patched Block Forward
def _patched_block_forward(self, x, t_emb, mod_segments, rope_freqs, transformer_options={}, **kwargs):
    if x.dtype != torch.float32:
        x = x.to(torch.float32)

    shift_msa, scale_msa, gate_msa, shift_mlp, scale_mlp, gate_mlp = self.adaln_proj(t_emb)

    # 1. Attention branch: norm computes in FP32, returns FP16, out_proj returns FP32
    h = mm._mod_scale_shift(self.norm1(x), shift_msa, scale_msa, mod_segments)
    att = self.attn(h.to(torch.float16) if h.dtype != torch.float16 else h, rope_freqs=rope_freqs, transformer_options=transformer_options)
    x = mm._mod_gate(x, gate_msa, att, mod_segments)

    # 2. MLP branch: norm computes in FP32, returns FP16, returns FP32
    h = mm._mod_scale_shift(self.norm2(x), shift_mlp, scale_mlp, mod_segments)
    m = self.mlp(h.to(torch.float16) if h.dtype != torch.float16 else h)
    return mm._mod_gate(x, gate_mlp, m, mod_segments)


# Patched Refiner Block Forward
def _patched_refiner_block_forward(self, x, rope_freqs=None, transformer_options={}, **kwargs):
    x = x.to(torch.float32) if x.dtype != torch.float32 else x
    h = self.norm1(x).to(torch.float16)
    att = self.attn(h, rope_freqs=rope_freqs, transformer_options=transformer_options)
    x = x + (att.to(torch.float32) if att.dtype != torch.float32 else att)
    h = self.norm2(x).to(torch.float16)
    m = self.mlp(h)
    return x + (m.to(torch.float32) if m.dtype != torch.float32 else m)


def apply_minimax_h3_fp16_fix(model_patcher):
    """
    Applies the FP16 Exact-Math Fix and enables float16 execution automatically on the model patcher.
    Eliminates the requirement for '--fp16-unet' at startup.
    """
    # 1. Enable manual_cast_dtype = float16 on the BaseModel
    if hasattr(model_patcher, "model") and hasattr(model_patcher.model, "manual_cast_dtype"):
        model_patcher.model.manual_cast_dtype = torch.float16
        logger.info("[MiniMaxH3FP16Fix] Auto-enabled model.manual_cast_dtype -> torch.float16 (Zero CLI Flag Mode)")

    dm = model_patcher.get_model_object("diffusion_model")
    if dm is None or not hasattr(dm, "blocks"):
        return model_patcher

    # 2. condition_proj input in fp32 (Qwen3-VL states ~96k overflow fix)
    cp = getattr(dm, "condition_proj", None)
    if cp is not None and not getattr(cp, "_h3_fp32_patched", False):
        orig_cp = cp.forward
        cp.forward = lambda t, _orig=orig_cp: _orig(t.to(torch.float32) if t.dtype != torch.float32 else t)
        cp._h3_fp32_patched = True

    # 3. Pre-cast final_norm to float32 for fused ATen CUDA RMSNorm execution
    if hasattr(dm, "final_norm") and getattr(dm.final_norm, "weight", None) is not None:
        if dm.final_norm.weight.dtype != torch.float32:
            dm.final_norm.weight.data = dm.final_norm.weight.data.to(torch.float32)

    # 4. All 50 DiT blocks: out_proj with safe FP32 accumulation and RMSNorm casting
    for i, block in enumerate(dm.blocks):
        block._h3_fp16_fix = True

        # Hook out_proj
        op = block.attn.out_proj
        if not getattr(op, "_h3_out_proj_patched", False):
            def make_bound_op(linear_mod):
                def _f(t):
                    return safe_out_proj_fixed(linear_mod, t)
                return _f
            op.forward = make_bound_op(op)
            op._h3_out_proj_patched = True

        # RMSNorm adaptive casting (computes in FP32 with FP32 weight, returns FP16)
        for norm_name in ("norm1", "norm2"):
            norm = getattr(block, norm_name, None)
            if norm is not None and not getattr(norm, "_h3_norm_patched", False):
                if getattr(norm, "weight", None) is not None:
                    if norm.weight.dtype != torch.float32:
                        norm.weight.data = norm.weight.data.to(torch.float32)
                orig_norm_forward = norm.forward
                def _adapt_norm(t, _f=orig_norm_forward):
                    out = _f(t)
                    return out.to(torch.float16) if t.dtype == torch.float32 else out
                norm.forward = _adapt_norm
                norm._h3_norm_patched = True

        # Patch Block Forward
        if not getattr(block, "_h3_block_forward_patched", False):
            block.forward = types.MethodType(_patched_block_forward, block)
            block._h3_block_forward_patched = True

    # 5. TokenRefiner / RefinerBlock patching
    refiner = getattr(dm, "token_refiner", getattr(dm, "refiner", None))
    if refiner is not None and hasattr(refiner, "blocks"):
        for r_block in refiner.blocks:
            if not getattr(r_block, "_h3_refiner_patched", False):
                r_block.forward = types.MethodType(_patched_refiner_block_forward, r_block)
                r_block._h3_refiner_patched = True

    # 6. Audio VAE Decode & Video Save Audio Encoding Patching
    try:
        import comfy_extras.nodes_audio as na
        if not getattr(na, "_h3_audio_patched", False):
            orig_vae_decode_audio = na.vae_decode_audio
            def _safe_vae_decode_audio(vae, samples, tile=None, overlap=None):
                res = orig_vae_decode_audio(vae, samples, tile=tile, overlap=overlap)
                wf = res.get("waveform")
                if wf is not None and isinstance(wf, torch.Tensor):
                    if wf.ndim == 3 and wf.shape[1] > 6 and wf.shape[2] <= 6:
                        wf = wf.permute(0, 2, 1).contiguous()
                    wf = torch.nan_to_num(wf, nan=0.0, posinf=1.0, neginf=-1.0).clamp(-1.0, 1.0)
                    res["waveform"] = wf
                return res
            na.vae_decode_audio = _safe_vae_decode_audio
            na._h3_audio_patched = True
    except Exception:
        pass

    try:
        import comfy_api.latest._input_impl.video_types as vt
        if not getattr(vt, "_h3_video_patched", False):
            orig_save_to = vt.VideoInput.save_to
            def _safe_save_to(self, output_file, format=None, codec=None, metadata=None, crf=None):
                if hasattr(self, "_VideoInput__components") and self._VideoInput__components.audio:
                    audio = self._VideoInput__components.audio
                    wf = audio.get("waveform")
                    if wf is not None and isinstance(wf, torch.Tensor):
                        if wf.ndim == 3 and wf.shape[1] > 6 and wf.shape[2] <= 6:
                            wf = wf.permute(0, 2, 1).contiguous()
                        elif wf.ndim == 2 and wf.shape[0] > 6 and wf.shape[1] <= 6:
                            wf = wf.transpose(0, 1).contiguous()
                        wf = torch.nan_to_num(wf, nan=0.0, posinf=1.0, neginf=-1.0).clamp(-1.0, 1.0)
                        audio["waveform"] = wf
                return orig_save_to(self, output_file, format=format, codec=codec, metadata=metadata, crf=crf)
            vt.VideoInput.save_to = _safe_save_to
            vt._h3_video_patched = True
    except Exception:
        pass

    return model_patcher
