import math
import os
import sys
import logging
import torch
import torch.nn.functional as F
import comfy.ops

try:
    from .nodes_minimax_h3_mlp_patch import patch_minimax_mlp
    from .minimax_h3_fp16_fix import apply_minimax_h3_fp16_fix
except ImportError:
    from nodes_minimax_h3_mlp_patch import patch_minimax_mlp
    from minimax_h3_fp16_fix import apply_minimax_h3_fp16_fix

# Attempt to load monolithic sm75 CUDA module
_ATTN_MODULE = None
_LOCAL_DIR = os.path.dirname(os.path.abspath(__file__))
if _LOCAL_DIR not in sys.path:
    sys.path.insert(0, _LOCAL_DIR)


def _load_attn_module():
    """Strictly load the bundled attn_t5_sm75 pyd from THIS folder.

    Defends against a stale copy cached in sys.modules by an earlier importer
    (e.g. an old pip-installed build living in site-packages), which caused
    `AttributeError: module 'attn_t5_sm75' has no attribute
    'hadamard_dual_int8_sdpa'` at generation time.
    """
    cached = sys.modules.get("attn_t5_sm75")
    if cached is not None:
        cached_file = os.path.abspath(getattr(cached, "__file__", "") or "")
        if os.path.dirname(cached_file) != _LOCAL_DIR:
            del sys.modules["attn_t5_sm75"]
            logging.warning(
                "[comfyui-minimax-h3-turing] Evicted stale attn_t5_sm75 shadowing copy from %s; reloading bundled kernel.",
                cached_file or "<unknown>",
            )
        else:
            return cached

    import attn_t5_sm75 as _fresh

    return _fresh


try:
    _ATTN_MODULE = _load_attn_module()
    logging.info("[comfyui-minimax-h3-turing] Successfully loaded Unified SM75 Engine (Hadamard Dual-INT8 + CUTLASS SDPA + W4A8 GEMM) from %s.",
                 getattr(_ATTN_MODULE, "__file__", "?"))
except Exception as e:
    _ATTN_MODULE = None
    logging.warning(f"[comfyui-minimax-h3-turing] Could not load attn_t5_sm75: {e}. Falling back to PyTorch SDPA.")


class HadamardWorkspaceCache:
    """Pre-allocated device workspace for Hadamard Dual-INT8 Fused Attention to avoid cudaMalloc latency."""
    def __init__(self):
        self.q_int8 = None
        self.q_scale = None
        self.k_int8 = None
        self.k_scale = None
        self.v_int8 = None
        self.v_scale = None
        self.anchor = None
        self.out = None
        self.alloc_b = 0
        self.alloc_h = 0
        self.alloc_s = 0
        self.alloc_d = 0
        self.alloc_ctak = 0

    def ensure(self, b, h, s, d, device, cta_k=128):
        padded_s = ((s + cta_k - 1) // cta_k) * cta_k
        if (self.q_int8 is None or 
            self.alloc_b != b or self.alloc_h != h or self.alloc_s < s or 
            self.alloc_d != d or self.alloc_ctak != cta_k or self.q_int8.device != device):
            
            self.q_int8 = torch.empty((b, h, s, d), dtype=torch.int8, device=device)
            self.q_scale = torch.empty((b, h, ((s + 127) // 128) * 32), dtype=torch.float32, device=device)
            self.k_int8 = torch.empty((b, h, padded_s, d), dtype=torch.int8, device=device)
            self.k_scale = torch.empty((b, h, (padded_s // cta_k) * 4), dtype=torch.float32, device=device)
            self.v_int8 = torch.empty((b * h * d, padded_s), dtype=torch.int8, device=device)
            self.v_scale = torch.empty((b * h * d,), dtype=torch.float32, device=device)
            self.anchor = torch.empty((b, h), dtype=torch.int32, device=device)
            self.out = torch.empty((b, h, s, d), dtype=torch.float16, device=device)
            
            self.alloc_b = b
            self.alloc_h = h
            self.alloc_s = s
            self.alloc_d = d
            self.alloc_ctak = cta_k

        # `out` must ALWAYS be exactly [B, H, s, D]. The C++ launcher indexes the
        # output buffer with a [B, H, Lq, D]-logical layout (per-head plane stride
        # = Lq*D), which only coincides with the PHYSICAL layout when the buffer is
        # shaped exactly as [B, H, Lq, D]. The cache above is grow-only, so after a
        # larger-resolution run it would keep a bigger `out`; then every head except
        # head 0 is written to the wrong physical address and the shrunk generation
        # silently produces a scrambled video. Only `out` needs an exact-size buffer
        # (the q/k/v/scale/anchor workspaces are purely read/written by index with
        # matching logical strides, so over-allocation is safe there).
        if self.out is None or self.out.shape[2] != s:
            self.out = torch.empty((b, h, s, d), dtype=torch.float16, device=device)

_HADAMARD_WS = HadamardWorkspaceCache()


def get_turing_attention_func(attention_mode="hadamard_dual_int8", smooth_k=True, pad_tail=True):
    """
    Returns an optimized attention implementation for NVIDIA Turing (sm75).
    Modes:
      - 'hadamard_dual_int8': Block-Hadamard u8s8s32 Fused Tensor Core Attention (Adaptive cta_k=128/64, 75ms)
      - 't5_cutlass_sm75': Native CUTLASS Single-Pass FP16-PV Attention (108ms)
      - 'pytorch_sdpa' / 'disabled': PyTorch SDPA native fallback
    """
    def attention_turing(q, k, v, extra_args_heads, mask=None, attn_precision=None, skip_reshape=False, skip_output_reshape=False, **kwargs):
        # Fallback to standard PyTorch SDPA if module is unavailable or disabled
        if _ATTN_MODULE is None or attention_mode in ("disabled", "pytorch_sdpa"):
            if not skip_reshape:
                b, qo_len, dim = q.shape
                dim_head = dim // extra_args_heads
                q_hnd = q.view(b, qo_len, extra_args_heads, dim_head).transpose(1, 2)
                k_hnd = k.view(b, -1, extra_args_heads, dim_head).transpose(1, 2)
                v_hnd = v.view(b, -1, extra_args_heads, dim_head).transpose(1, 2)
            else:
                q_hnd, k_hnd, v_hnd = q, k, v

            out = F.scaled_dot_product_attention(q_hnd, k_hnd, v_hnd, attn_mask=mask)
            if skip_output_reshape:
                return out
            return out.transpose(1, 2).reshape(q.shape[0], -1, q.shape[-1] if not skip_reshape else q.shape[1] * q.shape[3])

        # Prepare Q, K, V in [B, H, S, D] layout
        in_dtype = q.dtype
        if not skip_reshape:
            b, qo_len, dim = q.shape
            heads = extra_args_heads
            dim_head = dim // heads
            q_hnd = q.view(b, qo_len, heads, dim_head).transpose(1, 2)
            k_hnd = k.view(b, -1, heads, dim_head).transpose(1, 2)
            v_hnd = v.view(b, -1, heads, dim_head).transpose(1, 2)
        else:
            q_hnd, k_hnd, v_hnd = q, k, v
            b, heads, qo_len, dim_head = q_hnd.shape

        # If mask is present or dimension is not supported by INT8 kernel, fallback to PyTorch SDPA
        if mask is not None or dim_head not in (64, 128):
            out = F.scaled_dot_product_attention(q_hnd, k_hnd, v_hnd, attn_mask=mask)
            if skip_output_reshape:
                return out.to(in_dtype)
            return out.transpose(1, 2).reshape(b, qo_len, heads * dim_head).to(in_dtype)

        # ---------------------------------------------------------------------
        # Mode 1: Hadamard Dual-INT8 (u8s8s32 Fused SDPA)
        # ---------------------------------------------------------------------
        if attention_mode == "hadamard_dual_int8":
            s = q_hnd.shape[2]
            cta_k = 128 if (dim_head >= 128 and s > 1024) else 64
            
            _HADAMARD_WS.ensure(b, heads, s, dim_head, q_hnd.device, cta_k=cta_k)
            sm_scale = float(dim_head ** -0.5)

            q_c = q_hnd if q_hnd.is_contiguous() else q_hnd.contiguous()
            k_c = k_hnd if k_hnd.is_contiguous() else k_hnd.contiguous()
            v_c = v_hnd if v_hnd.is_contiguous() else v_hnd.contiguous()

            out = _ATTN_MODULE.hadamard_dual_int8_sdpa(
                q_c, k_c, v_c, _HADAMARD_WS.out,
                _HADAMARD_WS.q_int8, _HADAMARD_WS.q_scale,
                _HADAMARD_WS.k_int8, _HADAMARD_WS.k_scale,
                _HADAMARD_WS.v_int8, _HADAMARD_WS.v_scale,
                _HADAMARD_WS.anchor, sm_scale, cta_k
            )

            # Defensive invariant: the kernel only ever writes the first `s` query
            # rows, so if `out` were ever larger than the real query length, narrow
            # to `s` before reshaping/returning (a no-op here since `ensure` keeps
            # `out` exactly [B, H, s, D]).
            if s < out.shape[2]:
                out = out.narrow(2, 0, s)

            if skip_output_reshape:
                return out.to(in_dtype)
            else:
                return out.transpose(1, 2).reshape(b, qo_len, heads * dim_head).to(in_dtype)

        # ---------------------------------------------------------------------
        # Mode 2: CUTLASS t5_cutlass_sm75 (Native Single-Pass FP16-PV Engine)
        # ---------------------------------------------------------------------
        q_nhd = q_hnd.transpose(1, 2)
        k_nhd = k_hnd.transpose(1, 2)
        v_nhd = v_hnd.transpose(1, 2)

        kv_len = k_nhd.shape[1]
        pad_len = (128 - (qo_len % 128)) % 128
        if pad_len > 0 and pad_tail:
            q_nhd = F.pad(q_nhd, (0, 0, 0, 0, 0, pad_len))
            k_nhd = F.pad(k_nhd, (0, 0, 0, 0, 0, pad_len))
            v_nhd = F.pad(v_nhd, (0, 0, 0, 0, 0, pad_len))

        sm_scale = float(dim_head ** -0.5)
        out = _ATTN_MODULE.qk_int8_pv_fp16_attn(
            q_nhd if q_nhd.is_contiguous() else q_nhd.contiguous(),
            k_nhd if k_nhd.is_contiguous() else k_nhd.contiguous(),
            v_nhd if v_nhd.is_contiguous() else v_nhd.contiguous(),
            sm_scale,
            0,
            smooth_k,
            int(qo_len),
            int(kv_len)
        )

        if pad_len > 0 and pad_tail:
            out = out[:, :qo_len, :, :]

        if skip_output_reshape:
            return out.transpose(1, 2).to(in_dtype)
        else:
            return out.reshape(b, qo_len, heads * dim_head).to(in_dtype)

    return attention_turing


class PatchTuringCutlassAttention:
    """
    Drop-in replacement for Patch Sage Attention KJ.
    Applies sm75 Turing Unified Engine (Hadamard Dual-INT8 + CUTLASS SDPA + W4A8 GEMM) directly to the model,
    with integrated MiniMax H3 MLP GEMM Patch, streaming chunking,
    and automatic FP16 exact-math fix (no --fp16-unet required).
    """
    @classmethod
    def INPUT_TYPES(s):
        return {
            "required": {
                "model": ("MODEL",),
                "streaming_chunk": (
                    ["low", "high", "false", "off"],
                    {
                        "default": "low",
                        "tooltip": "MiniMax H3 MLP 流式分块与 Tensor Core 加速: low (默认推荐: 2048 分块, 峰值性能+省显存), high (2048 分块), false (0 不切块), off (关闭 MLP Patch, 不修改 MLP 直接跳过)"
                    }
                ),
                "attention_mode": (
                    ["hadamard_dual_int8", "t5_cutlass_sm75", "disabled", "pytorch_sdpa"],
                    {
                        "default": "hadamard_dual_int8",
                        "tooltip": "hadamard_dual_int8 (默认推荐: 75ms 极速 + 0.99987 高精度, Block-Hadamard 旋转与自适应双 INT8 流水线) | t5_cutlass_sm75 (108ms, CUTLASS 单内核 FP16-PV 保真) | disabled / pytorch_sdpa (原生 SDPA)"
                    }
                ),
            },
            "optional": {
                "smooth_k": ("BOOLEAN", {"default": True, "tooltip": "Subtract per-head mean before K quantization for maximum numerical stability (t5_cutlass mode)."}),
                "pad_tail": ("BOOLEAN", {"default": True, "tooltip": "Auto-pad S to multiple of 128 for non-standard sequence lengths."}),
            }
        }

    RETURN_TYPES = ("MODEL",)
    FUNCTION = "patch"
    CATEGORY = "model/patch"
    EXPERIMENTAL = True
    DESCRIPTION = "sm75 Turing Unified Attention & MLP Suite (Hadamard + CUTLASS + W4A8, Auto FP16 Fix)"

    def patch(self, model, streaming_chunk="low", attention_mode="hadamard_dual_int8", smooth_k=True, pad_tail=True):
        m = model.clone()

        # 1. Automatically activate MiniMax H3 FP16 Fix & float16 compute dtype (no --fp16-unet CLI required!)
        m = apply_minimax_h3_fp16_fix(m)

        # 2. Apply MLP GEMM Patch if streaming_chunk != "off"
        if streaming_chunk != "off":
            m = patch_minimax_mlp(m, chunk_mode=streaming_chunk)

        # 3. Apply Attention Patch if attention_mode != "disabled"
        if attention_mode != "disabled":
            model_clone = m.clone()
            new_attention = get_turing_attention_func(attention_mode=attention_mode, smooth_k=smooth_k, pad_tail=pad_tail)
            
            def attention_override_turing(func, *args, **kwargs):
                return new_attention(*args, **kwargs)

            if "transformer_options" not in model_clone.model_options:
                model_clone.model_options["transformer_options"] = {}
            model_clone.model_options["transformer_options"]["optimized_attention_override"] = attention_override_turing

            def attn1_replace_wrapper(orig_fn, q, k, v, extra_args):
                heads = extra_args["n_heads"]
                mask = extra_args.get("mask")
                attn_precision = extra_args.get("attn_precision")
                skip_reshape = extra_args.get("skip_reshape", False)
                skip_output_reshape = extra_args.get("skip_output_reshape", False)
                return new_attention(q, k, v, heads, mask=mask, attn_precision=attn_precision, skip_reshape=skip_reshape, skip_output_reshape=skip_output_reshape)

            model_clone.set_model_attn1_replace(attn1_replace_wrapper, "diffusion_model", "blocks")
            model_clone.set_model_attn1_replace(attn1_replace_wrapper, "diffusion_model", "token_refiner.blocks")
            m = model_clone

        return (m,)


# NOTE: PatchSageAttentionTuring / PatchSageAttentionKJTuring /
# PatchSageAttentionKJ_Turing / PathchSageAttentionKJ were pure aliases of the
# exact same class as PatchTuringCutlassAttention (kept only so old workflows
# with legacy node-type names still load). They are removed so the UI exposes the
# single canonical node "Patch Turing CUTLASS Attention (sm75)" only. Any old
# workflow that referenced a legacy node type must rename it to
# PatchTuringCutlassAttention.

NODE_CLASS_MAPPINGS = {
    "PatchTuringCutlassAttention": PatchTuringCutlassAttention,
}

NODE_DISPLAY_NAME_MAPPINGS = {
    "PatchTuringCutlassAttention": "Patch Turing CUTLASS Attention (sm75)",
}
