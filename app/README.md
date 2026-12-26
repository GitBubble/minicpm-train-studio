# OrangePi-AIfly-1B On-Board Runtime & Converter Guide

本说明文档覆盖两类核心运维与部署操作：
1. 使用独立编译的 `minicpm-om-convert` 二进制工具将 Stage-3A QAT 与 Stage-3B EAGLE 权重打包为 Hi3403/SS928V100 `.om`。
2. 在 Orange Pi Ai Fly 8G / Hi3403 开发板上编译开源 C 加速层、运行冒烟基准与 15 工具本地 Agent CLI。

## 1. 独立二进制 OM 转换工具（`minicpm-om-convert`）

预编译单文件二进制（基于 Nuitka 原生 C 编译，内置 NumPy，无 PyTorch 依赖）发布于本仓库 `v2.3.0` Release，支持：
- `darwin-arm64`（macOS 11+ Apple Silicon）
- `linux-x86_64`（NVIDIA CUDA / ModelScope / Ubuntu 22.04+）
- `linux-aarch64`（Orange Pi / ARM64 Linux）

使用仓库包装脚本自动拉取并校验 SHA-256：

```bash
# 查看版本与平台
./tools/run_om_convert.sh version

# 1. 拉取并校验 v0.3.0 模板 OM
./tools/run_om_convert.sh fetch-templates --out-dir work/templates_v030 --with-eagle

# 2. 打包 Stage-3A 主模型（Single-OM P-D Unified S8 V3 + B8 LM Head + BOS1 + FP16 Embed）
./tools/run_om_convert.sh pack-main \
  --qat-bundle work/stage3/stage3a_qat/aifly_v3_qat_hwexact_w8.pt \
  --model-dir work/checkpoints/orangepi_aifly_1b_v2_sft_bf16 \
  --templates-dir work/templates_v030 \
  --out-dir work/deploy_models

# 3. 打包 Stage-3B EAGLE-1L V3 投机解码模型 + 30K W4 草稿头
./tools/run_om_convert.sh pack-eagle \
  --eagle-ckpt work/stage3/stage3b_eagle/aifly_eagle1l_v3_longctx.pt \
  --vocab-npy work/stage3/stage3b_eagle/aifly_draft_vocab_ids_30720.npy \
  --calib-data work/stage3/stage3b_eagle/data/aifly_short_dataset.pt \
  --model-dir work/checkpoints/orangepi_aifly_1b_v2_sft_bf16 \
  --head-b8-om work/deploy_models/aifly_head_flat_b8.om \
  --templates-dir work/templates_v030 \
  --out-dir work/deploy_models

# 4. 校验产物 SHA256SUMS.txt
./tools/run_om_convert.sh verify --dir work/deploy_models
```

离线环境可直接将下载好的二进制放入 `tools/bin/minicpm-om-convert` 或指定 `MINICPM_OM_CONVERT_BIN=/path/to/minicpm-om-convert`。

## 2. 开发板运行时与开源原生加速层

本仓库不打包任何厂商闭源 `.so` / `.ko` / `.om`，板端直接复用系统已安装的 `libsvp_acl.so`，并就地编译 3 个纯开源 C 组件：

```bash
# 在 Hi3403 / Orange Pi Ai Fly (aarch64) 开发板上编译原生加速库（零外部依赖）
make -C runtime/native
```

| 文件 | 作用 |
| :--- | :--- |
| `runtime/native/fast_spec.c` | Cortex-A55 无 libc 依赖加速核（Argmax / 30K Top-K / RoPE / S8 KV Scatter-Copy） |
| `runtime/native/pico_mmz_anyaddr.c` | 社区 6.6 内核 MMZ 地址分配 `LD_PRELOAD` 适配垫片 |
| `runtime/native/pico_mpi_stubs.c` | 1080p HDMI 桌面共存时的轻量化 MPI 符号桩 |

## 3. 板端冒烟验证与 15 工具 Agent CLI

将 `work/deploy_models` 复制到开发板（例如 `/opt/orangepi-aifly-1b/models`），即可直接运行：

```bash
# 1. 板端三场景冒烟验证（对话 + 15 工具 XML 调用 + Hi3403 C 代码生成 + MMZ 0 KB 泄漏门禁）
AIFLY_MODELS_DIR=/opt/orangepi-aifly-1b/models ./app/run_aifly_agent.sh smoke

# 2. 启动 15 工具交互式本地 Agent（默认开启 EAGLE-1L V3 在线校准加速）
AIFLY_MODELS_DIR=/opt/orangepi-aifly-1b/models ./app/run_aifly_agent.sh agent

# 3. 单轮 CLI 调用（无交互）
AIFLY_MODELS_DIR=/opt/orangepi-aifly-1b/models ./app/run_aifly_agent.sh agent \
  --prompt "Pin 27 和 Pin 28 可以接 MIPI 摄像头时复用为 GPIO 吗？"

# 4. 打开 1 Hz CPU / RAM / MMZ / 1080p VO 实时遥测监控面板
./app/run_aifly_agent.sh monitor
```

交互模式支持实时命令：`/mode v3_cal|b1`（切换投机解码/基线）、`/grow 4k|10k|16k`（压测 16K 分页 KV）、`/stats`（查看实时吞吐与 MMZ）、`/reset`（重置到 15 工具静态前缀缓存）、`/quit`。

> 工具 #15 `board_docs` 默认加载仓库内已提供的 40-pin 电气引脚表 `data/aifly_pinout_40pin.json`；若需完整 70 节原厂手册检索，请在本地使用 `python3 scripts/extract_user_manual_sections.py --pdf <官方手册.pdf>` 生成 `data/aifly_user_manual_sections.json`。
