# Dual Licensing & Content Boundary Notice

This unified repository (`minicpm-train-studio`) combines dual-platform (`CUDA` / `Apple MPS`) training, 3-gate evaluation, and the 168-layer Weight Geometry Studio.

| Path | License (SPDX) | Full Text | Scope |
| :--- | :--- | :--- | :--- |
| `train/`, `scripts/`, `eval/*.py`, `probes/`, `studio/`, `web/{app.js,index.html,styles.css}`, `video/`, `tests/`, `*.sh`, `README.md` | `MIT` | [`LICENSE`](LICENSE) / [`LICENSES/MIT.txt`](LICENSES/MIT.txt) | Original training, evaluation, weight diagnostics, and visualization code. |
| `eval/svp_include/*.h` | `Apache-2.0` | [`LICENSES/Apache-2.0.txt`](LICENSES/Apache-2.0.txt) | Official HiSilicon SVP_ACL C API headers (`Copyright (c) 2025 HiSilicon (Shanghai) Technologies Co., Ltd.`). |
| `eval/include/*.h` | `Apache-2.0` | [`LICENSES/Apache-2.0.txt`](LICENSES/Apache-2.0.txt) | Clean-room Hi3403V100 MPP/ACL syntax-check stub headers. |
| `web/vendor/echarts.min.js` | `Apache-2.0` | [`LICENSES/Apache-2.0.txt`](LICENSES/Apache-2.0.txt) | Apache ECharts `5.6.0` (including `zrender 5.6.1`), Copyright © The Apache Software Foundation. |

## Third-Party Assets Not Redistributed Here
- **Base Model (`OpenBMB/MiniCPM5-1B`)**: Downloaded locally at runtime; governed by its upstream OpenBMB license.
- **Orange Pi AIFLY Official User Manual PDF**: Full manual prose is not redistributed. Only factual 40-pin hardware electrical/GPIO interface mappings are stored in [`data/aifly_pinout_40pin.json`](data/aifly_pinout_40pin.json); generate the full local section index via `python3 scripts/extract_user_manual_sections.py --pdf <official_manual.pdf>`.
