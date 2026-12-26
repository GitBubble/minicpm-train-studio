# Dual Licensing & Content Boundary Notice

This unified repository (`minicpm-train-studio`) combines dual-platform (`CUDA` / `Apple MPS`) CPT/SFT/QAT/EAGLE training, 3-gate evaluation, the 168-layer Weight Geometry Studio, and the Hi3403/SS928V100 on-board inference runtime & Agent CLI.

| Path | License (SPDX) | Full Text | Scope |
| :--- | :--- | :--- | :--- |
| `train/`, `scripts/`, `eval/*.py`, `probes/`, `studio/`, `web/{app.js,index.html,styles.css}`, `video/`, `tests/`, `run_pipeline.sh`, `run_modelscope.sh`, `start_studio.sh`, `bootstrap.sh`, `README.md` | `MIT` | [`LICENSE`](LICENSE) / [`LICENSES/MIT.txt`](LICENSES/MIT.txt) | Original training, evaluation, weight diagnostics, and visualization code. |
| `lib/`, `qat/`, `eagle/`, `runtime/`, `app/`, `tools/run_om_convert.sh`, `run_stage3.sh` | `Apache-2.0` | [`LICENSES/Apache-2.0.txt`](LICENSES/Apache-2.0.txt) | Stage-3A QAT-S8 & Stage-3B EAGLE-1L scripts, standalone converter wrapper, Hi3403 PagedAttention/EAGLE runtime, open-source C accelerators, and 15-tool Agent CLI. |
| `eval/svp_include/*.h` | `Apache-2.0` | [`LICENSES/Apache-2.0.txt`](LICENSES/Apache-2.0.txt) | Official HiSilicon SVP_ACL C API headers (`Copyright (c) 2025 HiSilicon (Shanghai) Technologies Co., Ltd.`). |
| `eval/include/*.h` | `Apache-2.0` | [`LICENSES/Apache-2.0.txt`](LICENSES/Apache-2.0.txt) | Clean-room Hi3403V100 MPP/ACL syntax-check stub headers. |
| `web/vendor/echarts.min.js` | `Apache-2.0` | [`LICENSES/Apache-2.0.txt`](LICENSES/Apache-2.0.txt) | Apache ECharts `5.6.0` (including `zrender 5.6.1`), Copyright © The Apache Software Foundation. |

## Third-Party & Proprietary Assets Not Redistributed Here
- **Base Model (`OpenBMB/MiniCPM5-1B`)**: Downloaded locally at runtime; governed by its upstream OpenBMB license.
- **HiSilicon Board SDK Binaries (`libsvp_acl.so`, `libsvp_aicpu.so`, `*.ko`) & Pre-Compiled `.om` Weights**: Never redistributed in git; on-board scripts dynamically link against the board's pre-installed vendor runtime.
- **Orange Pi AIFLY Official User Manual PDF**: Full manual prose is not redistributed. Only factual 40-pin hardware electrical/GPIO interface mappings are stored in [`data/aifly_pinout_40pin.json`](data/aifly_pinout_40pin.json); generate the full local section index via `python3 scripts/extract_user_manual_sections.py --pdf <official_manual.pdf>`.
