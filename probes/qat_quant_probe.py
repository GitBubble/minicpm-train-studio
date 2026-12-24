#!/usr/bin/env python3
# SPDX-License-Identifier: MIT
"""
Stage-3A Hardware-Exact V3.1 KL-QAT & Hi3403 Native-S8 Quantization X-Ray Probe.

Works in TWO modes:
  1. Pre-QAT Readiness Audit on any BF16 safetensors checkpoint (--bf16-ckpt)
  2. Post-QAT Hardware-Exact Audit on Stage-3A outputs:
     --qat-pt (aifly_v3_qat_hwexact_w8.pt) + --bf16-ckpt (FP16 teacher)
     + --parity-report (qat_parity_report.json) + --kv-scales (litelm_kv_s8_scales.json)
"""
from __future__ import annotations

import argparse
import json
import math
import sys
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional

import numpy as np

if str(Path(__file__).resolve().parents[1]) not in sys.path:
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from probes.common import (
    PROJ_ORDER,
    SafeTensorsReader,
    analyze_delta,
    analyze_matrix,
    classify_layer_risks,
    discover_transformer_layers,
)


def _extract_qat_weights(qat_pt: Path) -> Dict[str, np.ndarray]:
    import torch

    obj = torch.load(qat_pt, map_location="cpu", weights_only=False)
    sd = obj
    if isinstance(obj, dict):
        for cand in ("state_dict", "weights", "model", "fp_weights"):
            if cand in obj and isinstance(obj[cand], dict):
                sd = obj[cand]
                break
    out: Dict[str, np.ndarray] = {}
    if isinstance(sd, dict):
        for k, v in sd.items():
            if hasattr(v, "detach") and getattr(v, "ndim", 0) >= 2:
                out[k] = v.detach().float().cpu().numpy()
    return out


def run_qat_quant_probe(
    bf16_ckpt: Path,
    qat_pt: Optional[Path] = None,
    parity_report: Optional[Path] = None,
    kv_scales: Optional[Path] = None,
    label: str = "",
) -> Dict[str, Any]:
    t0 = time.time()
    bf16_ckpt = Path(bf16_ckpt)
    qat_weights = _extract_qat_weights(Path(qat_pt)) if qat_pt and Path(qat_pt).is_file() else None

    parity_data: Dict[str, Any] = {}
    if parity_report and Path(parity_report).is_file():
        parity_data = json.loads(Path(parity_report).read_text(encoding="utf-8"))

    kv_data: Dict[str, Any] = {}
    if kv_scales and Path(kv_scales).is_file():
        kv_data = json.loads(Path(kv_scales).read_text(encoding="utf-8"))

    with SafeTensorsReader(bf16_ckpt) as ref_r:
        num_layers, layer_map = discover_transformer_layers(ref_r.keys())
        layers_out: List[Dict[str, Any]] = []
        all_alerts: List[Dict[str, Any]] = []

        for li in range(num_layers):
            for proj in PROJ_ORDER:
                key = layer_map.get((li, proj))
                if not key:
                    continue
                w_ref = ref_r.get_f32(key)
                w_cur = qat_weights.get(key, w_ref) if qat_weights is not None else w_ref

                rec: Dict[str, Any] = {
                    "layer": li,
                    "proj": proj,
                    "key": key,
                    "block": "attn" if proj in ("q_proj", "k_proj", "v_proj", "o_proj") else "mlp",
                }
                rec.update(analyze_matrix(w_cur, compute_spectral=False, compute_hist=True))
                if qat_weights is not None and key in qat_weights and w_cur.shape == w_ref.shape:
                    rec.update(analyze_delta(w_cur, w_ref, compute_delta_spectral=False))
                else:
                    rec["w8_grid_flip_pct"] = 0.0
                    rec["rel_update_pct"] = 0.0
                    rec["cos_drift"] = 0.0
                alerts = classify_layer_risks("qat", rec)
                rec["alerts"] = alerts
                for a in alerts:
                    all_alerts.append({"layer": li, "proj": proj, **a})
                layers_out.append(rec)

        special_out: List[Dict[str, Any]] = []
        for skey, sname in (("lm_head.weight", "lm_head"), ("model.embed_tokens.weight", "embed_tokens")):
            if skey not in ref_r:
                continue
            w_ref = ref_r.get_f32(skey)
            w_cur = qat_weights.get(skey, w_ref) if qat_weights is not None else w_ref
            srec: Dict[str, Any] = {"name": sname, "key": skey}
            srec.update(analyze_matrix(w_cur, compute_spectral=False, compute_hist=True))
            if qat_weights is not None and skey in qat_weights and w_cur.shape == w_ref.shape:
                srec.update(analyze_delta(w_cur, w_ref, compute_delta_spectral=False))
            srec["alerts"] = classify_layer_risks("qat", srec)
            special_out.append(srec)

    sqnrs = [r["w8_sqnr_db"] for r in layers_out]
    taxes = [r["w8_outlier_tax_db"] for r in layers_out]
    mors = [r["max_over_rms"] for r in layers_out]
    flips = [r["w8_grid_flip_pct"] for r in layers_out]
    skews = [r["w8_scale_max_over_med"] for r in layers_out]

    s8_par = parity_data.get("offline_sim_parity", {}).get("Native-S8", {})
    fp16_par = parity_data.get("offline_sim_parity", {}).get("FP16-KV", {})

    summary: Dict[str, Any] = {
        "num_layers": num_layers,
        "num_projs_analyzed": len(layers_out),
        "mode": "post_qat_hwexact" if qat_weights is not None else "pre_qat_readiness",
        "mean_w8_sqnr_db": round(float(np.mean(sqnrs)), 3) if sqnrs else None,
        "min_w8_sqnr_db": round(float(np.min(sqnrs)), 3) if sqnrs else None,
        "max_outlier_tax_db": round(float(np.max(taxes)), 3) if taxes else None,
        "max_outlier_ratio": round(float(np.max(mors)), 3) if mors else None,
        "max_scale_skew": round(float(np.max(skews)), 3) if skews else None,
        "mean_grid_flip_pct": round(float(np.mean(flips)), 3) if flips else None,
        "native_s8_top1_pct": s8_par.get("top1_pct"),
        "native_s8_mean_kl": s8_par.get("mean_kl"),
        "native_s8_mean_cos": s8_par.get("mean_cos"),
        "fp16_kv_top1_pct": fp16_par.get("top1_pct"),
        "parity_gate_pass": parity_data.get("parity_gate_pass"),
        "alert_counts": {
            "crit": sum(1 for a in all_alerts if a["level"] == "crit"),
            "warn": sum(1 for a in all_alerts if a["level"] == "warn"),
            "info": sum(1 for a in all_alerts if a["level"] == "info"),
        },
        "worst_sqnr": [
            {
                "layer": r["layer"],
                "proj": r["proj"],
                "w8_sqnr_db": r["w8_sqnr_db"],
                "w8_outlier_tax_db": r["w8_outlier_tax_db"],
                "max_over_rms": r["max_over_rms"],
            }
            for r in sorted(layers_out, key=lambda x: x["w8_sqnr_db"])[:10]
        ],
        "top_outlier_tax": [
            {
                "layer": r["layer"],
                "proj": r["proj"],
                "w8_outlier_tax_db": r["w8_outlier_tax_db"],
                "max_over_rms": r["max_over_rms"],
            }
            for r in sorted(layers_out, key=lambda x: x["w8_outlier_tax_db"], reverse=True)[:10]
        ],
        "elapsed_sec": round(time.time() - t0, 2),
    }

    return {
        "schema_version": "1.0",
        "stage": "qat",
        "label": label or (Path(qat_pt).stem if qat_pt else f"{bf16_ckpt.name}_qat_readiness"),
        "ref_label": bf16_ckpt.name,
        "cur_ckpt": str(qat_pt or bf16_ckpt),
        "ref_ckpt": str(bf16_ckpt),
        "created_at": datetime.now(timezone.utc).isoformat(),
        "projs": list(PROJ_ORDER),
        "num_layers": num_layers,
        "summary": summary,
        "parity_report": parity_data,
        "kv_s8_scales": kv_data,
        "layers": layers_out,
        "special_layers": special_out,
        "alerts": all_alerts,
    }


def main() -> None:
    ap = argparse.ArgumentParser(description="Stage-3A Hi3403 QAT Quantization X-Ray Probe (pure CPU)")
    ap.add_argument("--bf16-ckpt", type=Path, required=True)
    ap.add_argument("--qat-pt", type=Path, default=None)
    ap.add_argument("--parity-report", type=Path, default=None)
    ap.add_argument("--kv-scales", type=Path, default=None)
    ap.add_argument("--label", type=str, default="")
    ap.add_argument("--out", type=Path, required=True)
    args = ap.parse_args()

    rep = run_qat_quant_probe(
        bf16_ckpt=args.bf16_ckpt,
        qat_pt=args.qat_pt,
        parity_report=args.parity_report,
        kv_scales=args.kv_scales,
        label=args.label,
    )
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(rep, ensure_ascii=False), encoding="utf-8")
    s = rep["summary"]
    print(
        f"[QAT X-Ray] {rep['label']} ({s['mode']}) | "
        f"mean_SQNR={s['mean_w8_sqnr_db']}dB | min_SQNR={s['min_w8_sqnr_db']}dB | "
        f"max_outlier_tax={s['max_outlier_tax_db']}dB | Native-S8={s['native_s8_top1_pct']}% ({s['elapsed_sec']}s)",
        flush=True,
    )


if __name__ == "__main__":
    main()
