<p align="center">
  <samp>CUDA &amp; Apple MPS Training  ──→  168-Layer Weight Geometry Studio  ──→  QAT-S8 (98.44%) &amp; 27.2 tok/s</samp>
</p>

<h1 align="center">minicpm-train-studio</h1>

<p align="center">
  <b>OrangePi-AIfly-1B（Hi3403）一体化训练、168 层权重与 INT8 量化诊断、三门禁评测及 Manim 演示平台。</b>
</p>

<p align="center">
  <img src="https://img.shields.io/badge/Backends-CUDA_%26_Apple_MPS-6366f1?style=flat-square" alt="backends">
  <img src="https://img.shields.io/badge/Domain_PPL-4.34_to_1.95-0ea5e9?style=flat-square" alt="ppl">
  <img src="https://img.shields.io/badge/Matrices-168_(24x7)_CPU_Scan-3b82f6?style=flat-square" alt="matrices">
  <img src="https://img.shields.io/badge/QAT--S8_Top--1-98.44%25-f59e0b?style=flat-square" alt="qat">
  <img src="https://img.shields.io/badge/Code_Gen-27.20_tok%2Fs-14b8a6?style=flat-square" alt="tps">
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

### v2.2
- 将原 `orangepi-aifly-1b-v2-cuda` 训练评测仓与 Weight Geometry Studio 合并为单一 `minicpm-train-studio` 仓库。
- 统一 `MIT` / `Apache-2.0` 双协议声明，原厂手册改为本地 PDF 提取脚本 `scripts/extract_user_manual_sections.py`。

### v2.1
- 新增 `train/device_utils.py`，单套训练链自动适配 `CUDA > MPS > CPU` 并匹配显存分桶与 BF16 SDPA 版本守卫。
- Stage-2 采用原地关闭 LoRA 切换教师的零额外显存 KL-LoRA；新增 `scripts/verify_mps_sdpa_parity.py` 数值对齐校验。
- 诊断台支持纯 CPU 扫描全部 168 层 `.safetensors`（`ΔW`、奇异值谱、51× 离群值与 3B1B INT8 刻度尺）并直出 Manim 演示片。

### v2.0
- 打通 Stage-1 全参 CPT、30 题零样本硬件 Cloze、Stage-2 KL-LoRA、Gate A/B/C 三门禁与 FastAPI + ECharts 看板。

## 训练与诊断实测总表（measured）

| 平台 / 环节 | 配置与机制 | 实测里程碑 |
| :--- | :--- | :--- |
| **Apple Silicon 64–128 GB (M5 Max)** | `mps_high` (`gc_thr=4608`, 512 块) + BF16 SDPA | CPT 83 min · PPL `4.34→1.95` · Cloze `73.3%` (+20pp) |
| **NVIDIA 24 GB CUDA (4090 / MS)** | `cuda_24g` (`gc_thr=2048`, TF32) + `AdamW8bit` | 峰值显存 `11–16.5 GB`，FP32 合并 Top-1 100% 一致 |
| **168 层权重与量化诊断 (`probes/`)** | 纯 CPU 离线扫描（0 显存）+ SQLite + ECharts | 定位 `L0.v_proj` 51× 离群值与 94.1% INT8 刻度浪费 |
| **板端实测 (OrangePi AIFLY 8G)** | QAT-S8 + 单 OM V3 + 1080p 桌面共存 | Top-1 `379/385 (98.44%)` · C 代码 `27.20 tok/s` · MMZ 0 KB 泄漏 |

## 快速开始

```bash
git clone --depth 1 https://gitcode.com/ArthurBetter/minicpm-train-studio.git
cd minicpm-train-studio

# 1. 运行双平台训练与三门禁（自动识别 Apple MPS / NVIDIA CUDA）
chmod +x run_pipeline.sh run_modelscope.sh
bash run_pipeline.sh --device auto

# 2. 启动本地 168 层权重与量化诊断台（默认 http://127.0.0.1:8765）
uv venv --python 3.12 .venv
uv pip install --python .venv/bin/python -r requirements.txt
bash start_studio.sh
```

## 项目结构

```text
minicpm-train-studio
├── train/ & run_pipeline.sh     ──→ CUDA / Apple MPS 全参 CPT ─→ 零显存教师 KL-LoRA
├── eval/ & scripts/             ──→ 30 题 Cloze ─→ Gate A (97) + Gate B (12) + Gate C (真编译器)
├── probes/ & studio/ & web/     ──→ 纯 CPU 168 层扫描 ─→ SQLite ─→ FastAPI + ECharts 诊断台
└── video/ & tests/              ──→ ManimCE 1080p60 物理演示出片 + 回归单测
```

- [流水线入口 `run_pipeline.sh`](run_pipeline.sh) · [设备适配 `train/device_utils.py`](train/device_utils.py) · [三门禁评测 `eval/`](eval/) · [168 层扫描器 `probes/`](probes/) · [诊断台 `studio/`](studio/)

<br>

---

<p align="center">
  <a href="https://gitcode.com/ArthurBetter/hi3403-developer-journey-2026">Hi3403 Skills</a> ·
  <a href="https://gitcode.com/ArthurBetter/aifly-desktop-vo">aifly-desktop-vo</a> ·
  <a href="https://gitcode.com/ArthurBetter/intact-zero-hi3403">intact-zero-hi3403</a> ·
  <a href="https://gitcode.com/ArthurBetter/aifly-drm-omarchy">aifly-drm-omarchy</a>
</p>

<p align="center">
  <sub><a href="LICENSE">MIT License</a> / <a href="LICENSES/Apache-2.0.txt">Apache-2.0</a> · <a href="LICENSE-NOTICE.md">分域授权与边界说明</a> · <a href="THIRD_PARTY_LICENSES.md">Third-Party Notices</a></sub>
</p>
