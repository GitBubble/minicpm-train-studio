# MiniCPM-1B Weight Geometry Studio

3Blue1Brown / Manim-inspired Web training observatory, 168-layer pure-CPU weight & quantization X-Ray, and 6-chapter `1080p60` ManimCE documentary generator for **OrangePi-AIfly-1B (Hi3403 Dual-Core NPU)**.

## Features
- **3Blue1Brown / Manim Blackboard UI** (FastAPI + SQLite + local ECharts 5):
  - **24 × 7 Core-Layer Weight X-Ray** with stage-specific plugins (`CPT` / `SFT-LoRA` / `QAT-S8` / `EAGLE`), `ValueTracker` evolution timeline slider, Top-5 spotlight mode, interactive `Embed → L₀..L₂₃ → LM Head` flow strip, and click-to-drilldown **3B1B INT8 Lattice Ruler** + singular value spectrum + weight density histogram.
  - **Live Multi-Node Training Curves** (M5 Max MPS + ModelScope 24 GB CUDA log parser) & Milestone Gate Evolution.
  - **Dual-Writer Telemetry Bridge** (`studio/swanlab_bridge.py` for SwanLab Cloud + local Studio).
  - **6-Chapter 60-Beat `1080p60` ManimCE Feature Film Builder** (`video/build_feature_film.py`) reading real measured metrics directly from `data/studio.db`.

## Quick Start (macOS / Linux)
```bash
git clone https://github.com/GitBubble/minicpm-train-studio.git
cd minicpm-train-studio

# Optional: download pre-populated real OrangePi-AIfly-1B SQLite DB + 1080p60 Manim MP4
curl -fsSL https://github.com/GitBubble/minicpm-train-studio/releases/download/v1.0-studio/studio_data_and_1080p60.tar.gz | tar -xzf -

uv venv --python 3.12 .venv
uv pip install --python .venv/bin/python -r requirements.txt
# Optional for re-rendering Manim MP4 locally (requires ffmpeg + cairo):
# uv pip install --python .venv/bin/python manim

bash start_studio.sh
# Open http://$(scutil --get LocalHostName).local:8765 (bypasses macOS *.local proxy!) or http://127.0.0.1:8765
```
