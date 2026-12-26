<p align="center">
  <samp>CUDA / MPS Train  ──→  QAT-S8 &amp; EAGLE-1L  ──→  minicpm-om-convert  ──→  Hi3403 Board Agent (27.2 tok/s)</samp>
</p>

<h1 align="center">minicpm-train-studio</h1>

<p align="center">
  <b>OrangePi-AIfly-1B（Hi3403 / SS928V100）全链路训练、QAT-S8 / EAGLE 量化、独立二进制 OM 转换工具与板端推理 Agent 应用。</b>
</p>

<p align="center">
  <img src="https://img.shields.io/badge/Train-CUDA_%26_Apple_MPS-6366f1?style=flat-square" alt="train">
  <img src="https://img.shields.io/badge/QAT--S8_Top--1-98.44%25-f59e0b?style=flat-square" alt="qat">
  <img src="https://img.shields.io/badge/OM_Converter-Native_Binaries-0ea5e9?style=flat-square" alt="converter">
  <img src="https://img.shields.io/badge/Board_Code-27.20_tok%2Fs-14b8a6?style=flat-square" alt="tps">
  <img src="https://img.shields.io/badge/MMZ_Leak-0_KB-10b981?style=flat-square" alt="mmz">
  <img src="https://img.shields.io/badge/license-MIT_%2F_Apache--2.0-64748b?style=flat-square" alt="license">
</p>

<br>

---

<p align="center">
  <img src="assets/hero_demo.gif" alt="minicpm-train-studio 168 层诊断动画与 OrangePi AIFLY 8G 实机运行全过程" width="96%">
</p>

<br>

---

## Release Notes

### v2.3.0
- 发布 `minicpm-om-convert` 原生单文件二进制（`darwin-arm64` / `linux-x86_64` / `linux-aarch64`，零 PyTorch），0-bit 校验直出 Hi3403 `.om`。
- 新增 `tools/run_om_convert.sh` 自动拉取并校验 Release 二进制，补齐 `qat/`（KL-QAT / GPTQ-QEP）与 `eagle/` 训练脚本及 `run_stage3.sh`。
- 新增板端完整推理运行时 `runtime/paged/`、开源 ARMv8-A C 加速核 `runtime/native/` 与 15 工具本地 Agent CLI `app/`（MMZ 0 KB 泄漏门禁）。

### v2.2
- 将原训练评测仓与 168 层权重诊断台合并为单一 `minicpm-train-studio` 仓库，统一 `MIT` / `Apache-2.0` 双协议声明。

### v2.1
- 新增 `train/device_utils.py` 自动适配 `CUDA > MPS > CPU` 与 BF16 SDPA 版本守卫，实现零额外显存教师 KL-LoRA 与纯 CPU 168 层诊断扫描。

## 全链路实测基准（measured）

| 环节 / 平台 | 核心配置 | 实测指标 |
| :--- | :--- | :--- |
| **Stage-1/2 训练 (M5 Max / 24G CUDA)** | `mps_high` / `cuda_24g` + 零显存教师 KL-LoRA | Domain PPL `4.34 -> 1.95` · Cloze `73.3%` (+20pp) · 峰值显存 `11–16.5 GB` |
| **Stage-3A/3B QAT + EAGLE (`qat/`, `eagle/`)** | V3.1 KL-QAT + GPTQ-QEP + 30K 词表 EAGLE-1L | Native-S8 离线 Top-1 `97.49%` · 板端实测 Top-1 `379/385 (98.44%)` |
| **独立二进制转换 (`minicpm-om-convert`)** | Nuitka 原生 C 编译单文件（`11–16 MB`，零 PyTorch） | `pack-main` `7.3s` + `pack-eagle` `18.8s`，主模型 / 词表头 0-bit SHA-256 一致 |
| **板端推理与应用 (OrangePi AIFLY 8G)** | Single-OM V3 + `libfast_spec.so` + 15 工具 Agent | C 代码 `27.20 tok/s` · Agent XML `21.9 tok/s` · 16K 稳态 MMZ `0 KB` 泄漏 |

## 快速开始

```bash
git clone --depth 1 https://gitcode.com/ArthurBetter/minicpm-train-studio.git
cd minicpm-train-studio

# 1. Stage-1 CPT + Stage-2 KL-LoRA + 三门禁评测（自动适配 CUDA / Apple MPS）
bash run_pipeline.sh --device auto

# 2. Stage-3A QAT-S8 + Stage-3B EAGLE 训练 + 独立二进制转换输出 Hi3403 .om
bash run_stage3.sh --device auto --model-dir work/checkpoints/orangepi_aifly_1b_v2_sft_bf16

# 3. 单独调用二进制 OM 转换工具（自动下载并校验对应平台 Release 二进制）
./tools/run_om_convert.sh version

# 4. Hi3403 / OrangePi AIFLY 8G 板端编译开源 C 加速核并运行冒烟测试 / 15 工具 Agent
make -C runtime/native
AIFLY_MODELS_DIR=/opt/orangepi-aifly-1b/models ./app/run_aifly_agent.sh smoke
AIFLY_MODELS_DIR=/opt/orangepi-aifly-1b/models ./app/run_aifly_agent.sh agent
```

## 项目全景

```text
minicpm-train-studio
├── train/ & run_pipeline.sh     ──→ CUDA / Apple MPS 全参 CPT ─→ 零显存教师 KL-LoRA
├── qat/ & eagle/ & run_stage3.sh──→ Stage-3A KL-QAT / GPTQ-QEP ─→ Stage-3B EAGLE-1L 投机训练
├── tools/run_om_convert.sh      ──→ 拉取 minicpm-om-convert 原生二进制 ─→ 0-bit 打包 Hi3403 .om
├── runtime/ & app/              ──→ Hi3403 PagedAttention S8 引擎 + C 加速核 ─→ 15 工具板端 Agent
└── probes/ & studio/ & video/   ──→ 纯 CPU 168 层扫描 ─→ FastAPI + ECharts 诊断台 ─→ Manim 出片
```

- [板端运行时与 `minicpm-om-convert` 详细手册](app/README.md)
- [Stage-1/2 训练入口 `run_pipeline.sh`](run_pipeline.sh) · [Stage-3 量化与打包 `run_stage3.sh`](run_stage3.sh) · [三门禁评测 `eval/`](eval/)
- [板端推理引擎 `runtime/paged/`](runtime/paged/) · [开源 C 加速核 `runtime/native/`](runtime/native/) · [15 工具 Agent `app/`](app/)

<br>

---

<p align="center">
  <a href="https://gitcode.com/ArthurBetter/minicpm-train-studio/releases">GitCode Releases</a> ·
  <a href="https://github.com/GitBubble/minicpm-train-studio/releases">GitHub Releases</a> ·
  <a href="https://gitcode.com/ArthurBetter/hi3403-developer-journey-2026">Hi3403 Skills</a> ·
  <a href="https://gitcode.com/ArthurBetter/aifly-desktop-vo">aifly-desktop-vo</a> ·
  <a href="https://gitcode.com/ArthurBetter/intact-zero-hi3403">intact-zero-hi3403</a>
</p>

<p align="center">
  <sub><a href="LICENSE">MIT License</a> / <a href="LICENSES/Apache-2.0.txt">Apache-2.0</a> · <a href="LICENSE-NOTICE.md">分域授权与边界说明</a> · <a href="THIRD_PARTY_LICENSES.md">Third-Party Notices</a></sub>
</p>
