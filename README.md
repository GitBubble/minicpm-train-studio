<p align="center">
  <samp>24 × 7 = 168 Core Linear Layers · 3B1B INT8 Lattice Ruler · 1080p60 ManimCE</samp>
</p>

<h1 align="center">MiniCPM-1B Weight Geometry Studio</h1>

<p align="center">
  <b>端侧 1B 模型 168 层逐层权重分布与 INT8 量化诊断平台（纯 CPU 扫描 + Web 看板 + ManimCE 出片）。</b>
</p>

<p align="center">
  <img src="https://img.shields.io/badge/Matrices-168_(24x7)-3b82f6?style=flat-square" alt="layers">
  <img src="https://img.shields.io/badge/Compute-Pure_CPU_(0_VRAM)-10b981?style=flat-square" alt="cpu">
  <img src="https://img.shields.io/badge/QAT--S8-98.44%25_Top--1-f59e0b?style=flat-square" alt="qat">
  <img src="https://img.shields.io/badge/Video-1080p60_ManimCE-8b5cf6?style=flat-square" alt="video">
  <img src="https://img.shields.io/badge/license-MIT-64748b?style=flat-square" alt="license">
</p>

<br>

---

<p align="center">
  <img src="assets/hero_demo.gif" alt="MiniCPM-1B Weight Geometry Studio 全过程诊断与量化动画" width="96%">
</p>

<br>

---

## Release Notes

### v1.1
- 离线纯 CPU 扫描 `.safetensors` 全部 168 个线性矩阵，计算 `ΔW`、奇异值谱、`Max/RMS` 与 INT8 SQNR，写入统一 SQLite。
- 支持 `CPT` / `SFT-LoRA` / `QAT-S8` / `EAGLE` 阶段切换、Top-5 离群层聚焦与 3B1B INT8 刻度尺下钻。
- `video/build_feature_film.py` 直接读取 SQLite 实测数据渲染 6 章节 ManimCE 演示片。
- 补齐 `MIT` 协议与内置 Apache ECharts 5.6.0 的 `Apache-2.0` 归属声明。

### v1.0
- 首发 FastAPI + ECharts 交互诊断台、SwanLab 双路桥接与回归单测。

## 观测能力对比

| 观测维度 | TensorBoard / WandB | Weight Geometry Studio |
| :--- | :--- | :--- |
| **权重粒度** | 全局 Loss / 梯度标量 | 24×7 = 168 矩阵逐层 `ΔW`、奇异值谱、峰均比 |
| **INT8 量化定位** | 仅靠上板后整体指标 | 3B1B INT8 标尺直显离群点与有效位宽损毁 |
| **资源占用** | 依赖训练进程或云端 | 纯 CPU 离线扫描（0 显存）+ 本地 SQLite |
| **报告输出** | 静态截屏 | 同一数据库直出 1080p60 ManimCE 演示影片 |

## 快速开始

```bash
git clone https://gitcode.com/ArthurBetter/minicpm-train-studio.git
cd minicpm-train-studio

uv venv --python 3.12 .venv
uv pip install --python .venv/bin/python -r requirements.txt
bash start_studio.sh   # 默认监听 http://127.0.0.1:8765
```

## 项目结构

```text
Checkpoint (.safetensors) ──→ probes/ (纯 CPU 168 矩阵扫描 + SVD/INT8)
                                 │
                                 ▼
                           data/studio.db (SQLite 实测快照)
                            ├──→ studio/ + web/ (FastAPI + ECharts 看板)
                            └──→ video/ (ManimCE 1080p60 物理演示片)
```

- [`probes/`](probes/) 权重与量化扫描器 · [`studio/`](studio/) & [`web/`](web/) 看板服务 · [`video/`](video/) Manim 脚本 · [`tests/`](tests/) 单元测试
- 配套训练仓：[orangepi-aifly-1b-v2-cuda](https://gitcode.com/ArthurBetter/orangepi-aifly-1b-v2-cuda)

<br>

---

<p align="center">
  <a href="https://gitcode.com/ArthurBetter/orangepi-aifly-1b-v2-cuda">OrangePi-AIfly-1B</a> ·
  <a href="https://gitcode.com/ArthurBetter/hi3403-developer-journey-2026">Hi3403 Skills</a> ·
  <a href="https://gitcode.com/ArthurBetter/aifly-desktop-vo">aifly-desktop-vo</a>
</p>

<p align="center">
  <sub><a href="LICENSE">MIT License</a> · <a href="THIRD_PARTY_LICENSES.md">Third-Party (Apache ECharts, Apache-2.0)</a></sub>
</p>
