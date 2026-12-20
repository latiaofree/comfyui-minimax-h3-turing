"""
comfyui-minimax-h3-turing: Unified Turing (sm75) Acceleration Suite
==================================================================
Features:
1. Native CUTLASS INT8 Attention Patch (PatchTuringCutlassAttention / Drop-in for PatchSageAttentionKJ)
2. Integrated MiniMax H3 FP16 Exact-Math Fix (Anti-black-frame protection on Turing)
3. Integrated W4A8 Fast Tensor Core Matmul Routing (Built-in inside attn_t5_sm75)
4. MiniMax H3 MLP GEMM Patch (MiniMaxH3MLPGemmPatch with Streaming Chunking)
"""
import logging
import sys
import os

import torch  # must precede attn_t5_sm75 load: the .pyd links against torch CUDA DLLs

logger = logging.getLogger("ComfyUI-Turing-Acceleration")

# 0. Hardening: make the bundled monolithic kernel (attn_t5_sm75.*.pyd in THIS
#    folder) always win over any stale copy sitting in site-packages. This must
#    run BEFORE the very first absolute `import attn_t5_sm75` anywhere in the
#    process - otherwise a shadow copy cached in sys.modules would be reused.
_LOCAL_DIR = os.path.dirname(os.path.abspath(__file__))
if _LOCAL_DIR not in sys.path:
    sys.path.insert(0, _LOCAL_DIR)

# Evict any foreign/stale attn_t5_sm75 that some earlier importer left behind,
# otherwise the absolute import below would silently reuse that shadow copy.
_cached = sys.modules.get("attn_t5_sm75")
if _cached is not None:
    _cached_file = os.path.abspath(getattr(_cached, "__file__", "") or "")
    if os.path.dirname(_cached_file) != _LOCAL_DIR:
        del sys.modules["attn_t5_sm75"]
        logger.warning(f"[ComfyUI-Turing] Evicted stale attn_t5_sm75 shadowing copy from {_cached_file or '<unknown>'}; using bundled kernel instead.")

# 1. Alias w4a8_sm75 to attn_t5_sm75 for global W4A8 support if w4a8_sm75 is not installed
try:
    import attn_t5_sm75

    # Re-export the bundled instance under every name downstream code may use,
    # so relative (`from . import attn_t5_sm75`) and absolute imports share ONE
    # loaded .pyd instead of shadowing each other.
    _pkg_qual = __name__ + ".attn_t5_sm75"
    if _pkg_qual not in sys.modules:
        sys.modules[_pkg_qual] = attn_t5_sm75
    setattr(sys.modules[__name__], "attn_t5_sm75", attn_t5_sm75)
    if hasattr(attn_t5_sm75, "dequant_w4a8_to_int8_sm75") and "w4a8_sm75" not in sys.modules:
        sys.modules["w4a8_sm75"] = attn_t5_sm75
        logger.info("[ComfyUI-Turing] Exported unified W4A8 dequantization kernel from attn_t5_sm75.")
except Exception as e:
    logger.warning(f"[ComfyUI-Turing] Failed to load bundled attn_t5_sm75: {e}")

# 2. Automatically load MiniMax H3 FP16 exact-math fix and W4A8 fast routing
try:
    from . import minimax_h3_fp16_fix
    logger.info("[ComfyUI-Turing] MiniMax H3 FP16 Fix successfully loaded and activated.")
except Exception as e:
    logger.warning(f"[ComfyUI-Turing] Failed to load minimax_h3_fp16_fix: {e}")

# 3. Export Turing CUTLASS Attention Node (single canonical node; legacy aliases
#    PatchSageAttentionTuring / PatchSageAttentionKJ* were removed - they were
#    identical to PatchTuringCutlassAttention and only added UI clutter)
from .nodes_turing_attention import (
    PatchTuringCutlassAttention,
)

# 4. Export MiniMax H3 MLP GEMM Patch Node
from .nodes_minimax_h3_mlp_patch import (
    MiniMaxH3MLPGemmPatch,
)

NODE_CLASS_MAPPINGS = {
    "PatchTuringCutlassAttention": PatchTuringCutlassAttention,
    "MiniMaxH3MLPGemmPatch": MiniMaxH3MLPGemmPatch,
}

NODE_DISPLAY_NAME_MAPPINGS = {
    "PatchTuringCutlassAttention": "Patch Turing CUTLASS Attention (sm75)",
    "MiniMaxH3MLPGemmPatch": "MiniMax H3 MLP GEMM Patch",
}

__all__ = ["NODE_CLASS_MAPPINGS", "NODE_DISPLAY_NAME_MAPPINGS"]
