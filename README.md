# comfyui-minimax-h3-turing

> NVIDIA Turing (sm_75) 一键加速套件：CUTLASS INT8 Attention + MiniMax H3 专用补丁，无需 triton-windows / sageattention / C++ 编译环境。

为 NVIDIA Turing 架构 GPU（RTX 20 系 / GTX 16 系，sm_75）量身定制的 ComfyUI 自定义节点包，针对 MiniMax H3 系列模型的 INT8 剪枝 UNet 加速。

## ✨ 特性

1. **Patch Turing CUTLASS Attention (sm75)**（`PatchTuringCutlassAttention`）
   - 用 CUTLASS/C++ 复刻 SageAttention 2 的核心加速，原生 INT8 QK + FP16 PV 融合内核（`attn_t5_sm75`），并针对 Turing 在非因果注意力、大尺寸序列下特化提速
   - 可直接替换 `Patch Sage Attention KJ` 节点，无需 `triton-windows`、`sageattention`、C++ 构建工具，也不需要修改 `comfyui-kjnodes`
   - 在 RTX 2080 Ti 22GB 上，使用 `minimax_h3_fl2va_pruned_int8_convrot` 模型 0.4MP 5 秒 20 步，最高可达 10 s/it；MiniMax H3 官方图生视频工作流 480p 5 秒 20 步最高约 240 秒
2. **MiniMax H3 MLP GEMM Patch**（`MiniMaxH3MLPGemmPatch`）
   - 对 MiniMax H3 的 MLP GEMM 进行流式分块（Streaming Chunking）路由，配合内置 W4A8 快速 Tensor Core 矩阵乘（内置于 `attn_t5_sm75`）
3. **MiniMax H3 FP16 精确数学修复**（启动自动加载，无需任何启动项）
   - 参考 [Amduraznak/minimax-h3-fp16-fix](https://github.com/Amduraznak/minimax-h3-fp16-fix) 并补齐了 minimax_h3 上最后两块部分的 FP16 化，实现全流程 FP16
   - 通过精确数学缩放（K=64 / K=256）修复 `condition_proj`、`out_proj`、`fc2`、残差流的隐藏状态溢出，防止 Turing 架构黑帧

## 📦 安装

**环境要求**：Python ≥ 3.11（节点包内置 cp311/cp312/cp313 三份预编译内核，按你的 Python 版本自动加载）、PyTorch ≥ 2.1（推荐 2.12+，CUDA ≥ 13，可在 [pytorch.org](https://pytorch.org/) 安装）、ComfyUI ≥ 0.33.2、最新 NVIDIA 驱动。

**两步安装**：

1. 将本包完整放入 `ComfyUI/custom_nodes/`，形成 `ComfyUI/custom_nodes/comfyui-minimax-h3-turing` 结构
2. 在工作流中 `UNET 加载器 → LoRA → Patch Turing CUTLASS Attention (sm75) → 基本引导器` 串入节点即可

> ⚠️ 若已安装 `minimax-h3-fp16-fix`，请将其移入 `.disabled` 关闭，并移除 `--fp16-unet` 启动参数，避免双重修复产生未知错误。

## 🧩 推荐模型

为确保 100% 复刻加速效果，请使用以下模型：

- [Abiray/Minimax-H3-nvfp4-INT4-INT8-Convrot](https://huggingface.co/Abiray/Minimax-H3-nvfp4-INT4-INT8-Convrot/tree/main)
  - `MiniMax_H3_FL2VA_pruned_int8_convrot.safetensors`
  - `MiniMax_H3_FL2VA_pruned_nvfp4.safetensors`
  - `minimax_h3_video_vae_fp16.safetensors`
- [Kijai/MiniMax-H3-experimental](https://huggingface.co/Kijai/MiniMax-H3-experimental/tree/main)
  - `minimax_h3_video_vae_int8_convrot.safetensors`

## 🔄 ComfyUI 版本兼容性（实测）

| ComfyUI 版本 | 状态 | 说明 |
|---|---|---|
| 0.34.x | ✅ | `comfy.ops.TensorWiseINT8Layout` 原生可用 |
| 0.41.3 | ✅ | 原始发布时的兼容基线 |
| 0.43.0 ~ 0.44.x | ✅ | 该区间核心将 `TensorWiseINT8Layout` 迁移至 `comfy.quant_ops`，**本包已内置兼容层**（动态解析 `comfy.ops` → 回退 `comfy.quant_ops`），0.44.1 端到端实测通过 |
| 0.49.3 | ✅ | 实测通过（见下方已知问题第 1 条） |

## ⚠️ 已知问题与注意事项

1. **ComfyUI 0.44+ 的 DynamicVRAM / malloc-graph（comfy-aimdo）**：其分配图捕获在**部分小分辨率任务**（如 256×416）上可能触发 `Fatal Python error: Aborted`（原生崩溃，两次必现），同帧数 544×960 / 960×544 任务正常。规避方法：启动参数加 `--disable-comfy-compiler`（只关闭分配图捕获，保留 DynamicVRAM 动态显存管理，性能基本不受影响）。**不建议**用 `--disable-dynamic-vram`：16GB 显存卡上会退化到估算式加载，大模型（T5+DiT）权重抖动极慢。
2. **极短序列崩溃**：`attn_t5_sm75` 的 cutlass 内核对极短序列（S≈256 且 H=8 的小形状）会崩溃；实际生产形状（H24，S768–4096）无碍。
3. **安装路径**：供应商预编译 `.pyd` 在超长 Windows 路径（如深层 AppData 目录）下可能报「文件名或扩展名太长」导致 DLL 加载失败，请将 ComfyUI 安装在短路径（如 `D:\ComfyUI\`）。
4. **fp16 修复冲突**：本包已内置 FP16 修复且启动自动加载，勿再叠加独立的 minimax-h3-fp16-fix。

## 🙏 致谢

- [Amduraznak/minimax-h3-fp16-fix](https://github.com/Amduraznak/minimax-h3-fp16-fix)
- [kanglehao/comfyui-sm75-playbook](https://github.com/kanglehao/comfyui-sm75-playbook)（sm_75 实测手册）
- [IvenKooLab/minimax-h3-turing](https://github.com/IvenKooLab/minimax-h3-turing)（实测手册）

## 📄 License

待定（见仓库说明）。
