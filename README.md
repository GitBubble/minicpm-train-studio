<p align="center">
  <samp>24 × 7 = 168 Core Linear Layers · 3B1B INT8 Lattice Ruler · 1080p60 ManimCE</samp>
</p>

<h1 align="center">MiniCPM-1B Weight Geometry Studio</h1>

<p align="center">
  <b>面向端侧 1B 大模型训练与 INT8 量化的逐层权重分布与量化敏感度诊断平台。</b>
  <br>
  纯 CPU 扫描全部 168 层线性矩阵，直接看清哪一颗离群点压碎硬件 INT8 精度，并一键渲染 1080p60 物理演示影片。
</p>

<p align="center">
  <img src="https://img.shields.io/badge/Diagnostics-168_Matrices_(24x7)-3b82f6?style=flat-square" alt="layers">
  <img src="https://img.shields.io/badge/Compute-Pure_CPU_(Zero_VRAM)-10b981?style=flat-square" alt="cpu">
  <img src="https://img.shields.io/badge/QAT--S8-98.44%25_Top--1-f59e0b?style=flat-square" alt="qat">
  <img src="https://img.shields.io/badge/Video-1080p60_ManimCE-8b5cf6?style=flat-square" alt="video">
  <img src="https://img.shields.io/badge/license-MIT-64748b?style=flat-square" alt="license">
</p>

<br>

---

<p align="center">
  <img src="assets/hero_weight_diagnostics.png" alt="MiniCPM-1B Weight Geometry Studio 168-Layer Weight &amp; Quantization Diagnostics" width="96%">
</p>

<br>

---

## 为什么只盯 Loss 曲线抓不住量化掉点

- ✗ **全局 Loss 掩盖局部灾难**：`L0.v_proj`、`L23.down_proj` 里只要出现 1 颗 `51.0× RMS` 极端权重，就会把对称 INT8 Absmax 步长撑爆、浪费 `94.1%` 有效刻度，而训练 Loss 依然平滑下降。
- ✗ **过拟合难定位**：普通标量日志看不出 Stage-2 LoRA `Ep2.6` 为什么让代码生成从 `36%` 跌到 `12%`；切到 24×7 矩阵相对位移热力图，高敏层异常漂移一眼暴露。
- ✓ **纯 CPU 零显存观测**：离线直接扫描 `.safetensors` 写入 `SQLite`，完全不抢 24 GB 训练卡显存；同一份数据库直接驱动 Web 交互面板与 Manim 影片渲染。

## 传统日志面板 vs Weight Geometry Studio

| 观测维度 | TensorBoard / WandB 标量曲线 | MiniCPM-1B Weight Geometry Studio |
| :--- | :--- | :--- |
| **权重粒度** | 全局 Loss / 梯度范数 | **24×7 = 168 矩阵逐层 ΔW、奇异值谱、峰均比** |
| **INT8 量化定位** | ✗ 盲测上板后才发现掉点 | **✓ 3B1B INT8 标尺直看有效位宽与 SQNR 损毁** |
| **运行开销** | 需挂训练进程或云端同步 | **✓ 纯 CPU 离线扫描 + 本地 FastAPI / ECharts** |
| **报告与演示** | 静态 PNG 截屏 | **✓ 同一 SQLite 真数直出 1080p60 ManimCE 影片** |

## 看一眼就能用的 4 步观测工作流

1. **阶段插件切换**：按 `CPT` / `SFT-LoRA` / `QAT-S8` / `EAGLE` 自动切换高亮维度，用时间轴滑块对比任意两版 Checkpoint。
2. **Top-5 离群聚光灯**：一键锁定 168 矩阵中 `Max/RMS` 最高的 5 个高危层，点击任意矩阵下钻查看 INT8 标尺与奇异值谱。
3. **双路遥测桥接**：训练侧挂接 `studio/swanlab_bridge.py`，本地 Studio 与云端看板同步记录 M5 Max MPS 与 24 GB CUDA 曲线。
4. **真数直出影片**：运行 `video/build_feature_film.py`，所有坐标、柱高与粒子分布全部实时读取 `data/studio.db`。

## 快速开始

```bash
git clone https://gitcode.com/ArthurBetter/minicpm-train-studio.git
cd minicpm-train-studio

# 创建隔离环境并安装依赖（Python 3.12 + FastAPI + ECharts 静态资产）
uv venv --python 3.12 .venv
uv pip install --python .venv/bin/python -r requirements.txt

# 启动本地 Web 观测台（默认监听 8765 端口）
bash start_studio.sh
```

> 可选：如需本地重渲染 1080p60 Manim 影片，补装 `uv pip install --python .venv/bin/python manim`（需系统已装 `ffmpeg` 与 `cairo`）。

## 项目全景

```text
Checkpoint (.safetensors) ──→ probes/ (纯 CPU 168 矩阵扫描 + SVD/INT8 统计)
                                      │
                                      ▼
                                data/studio.db (SQLite 实测快照)
                                      │
                  ┌───────────────────┴───────────────────┐
                  ▼                                       ▼
    studio/ + web/ (FastAPI + ECharts 逐层诊断看板)    video/ (ManimCE 1080p60 物理影片)
```

## 核心模块与关联仓

- `probes/`：纯 CPU 权重几何、奇异值谱与硬件 INT8 误差扫描器
- `studio/` & `web/`：FastAPI 后端、SwanLab 双写桥接与 3B1B 黑板风交互前端
- `video/`：数据驱动的 ManimCE 6 章节物理可视化脚本
- `tests/`：数据库快照与扫描器回归单元测试
- 配套训练仓：[orangepi-aifly-1b-v2-cuda（OrangePi-AIfly-1B 单卡训练与三门禁）](https://gitcode.com/ArthurBetter/orangepi-aifly-1b-v2-cuda)

<br>

---

<p align="center">
  <a href="https://gitcode.com/ArthurBetter/orangepi-aifly-1b-v2-cuda">OrangePi-AIfly-1B 训练仓</a> ·
  <a href="https://gitcode.com/ArthurBetter/hi3403-developer-journey-2026">Hi3403 开发者实战 Skills</a> ·
  <a href="https://gitcode.com/ArthurBetter/aifly-desktop-vo">aifly-desktop-vo</a>
</p>

<p align="center">
  <sub><a href="LICENSE">MIT License</a> · <a href="THIRD_PARTY_LICENSES.md">Third-Party (Apache ECharts, Apache-2.0)</a> · 面向 Hi3403 端侧 1B 模型训练与量化的开源权重观测台</sub>
</p>
