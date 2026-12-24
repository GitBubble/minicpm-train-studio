#!/usr/bin/env python3
# SPDX-License-Identifier: MIT
"""
Stage-1 Full-Param CPT Weight X-Ray Probe.

Analyzes all N x 7 transformer projections + embed_tokens + lm_head on pure CPU:
  - Relative weight update ratio ||W_cur - W_ref||_F / ||W_ref||_F
  - Cosine drift (1 - cos(W_cur, W_ref))
  - HT-SR ESD power-law exponent alpha + effective rank + stable rank
  - Quantization readiness: Max/RMS outlier ratio, Kurtosis, per-channel W8 SQNR, grid flip %
"""
from __future__ import annotations

import argparse
import json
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


def run_cpt_probe(
    cur_ckpt: Path,
    ref_ckpt: Optional[Path] = None,
    label: str = "",
    ref_label: str = "",
    compute_spectral: bool = True,
    compute_delta_spectral: bool = False,
) -> Dict[str, Any]:
    t0 = time.time()
    cur_ckpt = Path(cur_ckpt)
    ref_ckpt = Path(ref_ckpt) if ref_ckpt else None

    with SafeTensorsReader(cur_ckpt) as cur_r:
        ref_r = SafeTensorsReader(ref_ckpt) if ref_ckpt else None
        try:
            num_layers, layer_map = discover_transformer_layers(cur_r.keys())
            layers_out: List[Dict[str, Any]] = []
            all_alerts: List[Dict[str, Any]] = []

            for li in range(num_layers):
                for proj in PROJ_ORDER:
                    key = layer_map.get((li, proj))
                    if not key:
                        continue
                    w_cur = cur_r.get_f32(key)
                    rec: Dict[str, Any] = {
                        "layer": li,
                        "proj": proj,
                        "key": key,
                        "block": "attn" if proj in ("q_proj", "k_proj", "v_proj", "o_proj") else "mlp",
                    }
                    rec.update(analyze_matrix(w_cur, compute_spectral=compute_spectral, compute_hist=True))
                    if ref_r is not None and key in ref_r:
                        w_ref = ref_r.get_f32(key)
                        if w_ref.shape == w_cur.shape:
                            rec.update(analyze_delta(w_cur, w_ref, compute_delta_spectral=compute_delta_spectral))
                    alerts = classify_layer_risks("cpt", rec)
                    rec["alerts"] = alerts
                    for a in alerts:
                        all_alerts.append({"layer": li, "proj": proj, **a})
                    layers_out.append(rec)

            # Special tensors: embed_tokens & lm_head
            special_out: List[Dict[str, Any]] = []
            for skey, sname in (("model.embed_tokens.weight", "embed_tokens"), ("lm_head.weight", "lm_head")):
                if skey not in cur_r:
                    continue
                w_cur = cur_r.get_f32(skey)
                srec: Dict[str, Any] = {"name": sname, "key": skey}
                # Gram W.T @ W is only [hidden, hidden], so spectral is fast even for 122K vocab!
                srec.update(analyze_matrix(w_cur, compute_spectral=compute_spectral, compute_hist=True))
                if ref_r is not None and skey in ref_r:
                    w_ref = ref_r.get_f32(skey)
                    if w_ref.shape == w_cur.shape:
                        srec.update(analyze_delta(w_cur, w_ref, compute_delta_spectral=False))
                srec["alerts"] = classify_layer_risks("cpt", srec)
                special_out.append(srec)
        finally:
            if ref_r is not None:
                ref_r.close()

    # Aggregate summary
    alphas = [r["esd_alpha"] for r in layers_out if r.get("esd_alpha") is not None]
    sqnrs = [r["w8_sqnr_db"] for r in layers_out]
    mors = [r["max_over_rms"] for r in layers_out]
    rups = [r["rel_update_pct"] for r in layers_out if "rel_update_pct" in r]

    attn_rups = [r["rel_update_pct"] for r in layers_out if r["block"] == "attn" and "rel_update_pct" in r]
    mlp_rups = [r["rel_update_pct"] for r in layers_out if r["block"] == "mlp" and "rel_update_pct" in r]

    top_updated = sorted(
        [r for r in layers_out if "rel_update_pct" in r],
        key=lambda x: x["rel_update_pct"],
        reverse=True,
    )[:8]
    top_outliers = sorted(layers_out, key=lambda x: x["max_over_rms"], reverse=True)[:8]
    worst_sqnr = sorted(layers_out, key=lambda x: x["w8_sqnr_db"])[:8]

    summary: Dict[str, Any] = {
        "num_layers": num_layers,
        "num_projs_analyzed": len(layers_out),
        "has_reference": ref_ckpt is not None,
        "mean_esd_alpha": round(float(np.mean(alphas)), 3) if alphas else None,
        "min_esd_alpha": round(float(np.min(alphas)), 3) if alphas else None,
        "max_esd_alpha": round(float(np.max(alphas)), 3) if alphas else None,
        "mean_w8_sqnr_db": round(float(np.mean(sqnrs)), 3) if sqnrs else None,
        "min_w8_sqnr_db": round(float(np.min(sqnrs)), 3) if sqnrs else None,
        "max_outlier_ratio": round(float(np.max(mors)), 3) if mors else None,
        "mean_rel_update_pct": round(float(np.mean(rups)), 4) if rups else None,
        "max_rel_update_pct": round(float(np.max(rups)), 4) if rups else None,
        "attn_mean_update_pct": round(float(np.mean(attn_rups)), 4) if attn_rups else None,
        "mlp_mean_update_pct": round(float(np.mean(mlp_rups)), 4) if mlp_rups else None,
        "alert_counts": {
            "crit": sum(1 for a in all_alerts if a["level"] == "crit"),
            "warn": sum(1 for a in all_alerts if a["level"] == "warn"),
            "info": sum(1 for a in all_alerts if a["level"] == "info"),
        },
        "top_updated": [
            {"layer": r["layer"], "proj": r["proj"], "rel_update_pct": r["rel_update_pct"], "cos_drift": r["cos_drift"]}
            for r in top_updated
        ],
        "top_outliers": [
            {"layer": r["layer"], "proj": r["proj"], "max_over_rms": r["max_over_rms"], "w8_sqnr_db": r["w8_sqnr_db"]}
            for r in top_outliers
        ],
        "worst_sqnr": [
            {"layer": r["layer"], "proj": r["proj"], "w8_sqnr_db": r["w8_sqnr_db"], "w8_outlier_tax_db": r["w8_outlier_tax_db"]}
            for r in worst_sqnr
        ],
        "elapsed_sec": round(time.time() - t0, 2),
    }

    return {
        "schema_version": "1.0",
        "stage": "cpt",
        "label": label or cur_ckpt.name,
        "ref_label": ref_label or (ref_ckpt.name if ref_ckpt else ""),
        "cur_ckpt": str(cur_ckpt),
        "ref_ckpt": str(ref_ckpt) if ref_ckpt else "",
        "created_at": datetime.now(timezone.utc).isoformat(),
        "projs": list(PROJ_ORDER),
        "num_layers": num_layers,
        "summary": summary,
        "layers": layers_out,
        "special_layers": special_out,
        "alerts": all_alerts,
    }


def main() -> None:
    ap = argparse.ArgumentParser(description="Stage-1 CPT Weight X-Ray Probe (pure CPU)")
    ap.add_argument("--cur-ckpt", type=Path, required=True)
    ap.add_argument("--ref-ckpt", type=Path, default=None)
    ap.add_argument("--label", type=str, default="")
    ap.add_argument("--ref-label", type=str, default="")
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--no-spectral", action="store_true")
    ap.add_argument("--delta-spectral", action="store_true")
    args = ap.parse_args()

    rep = run_cpt_probe(
        cur_ckpt=args.cur_ckpt,
        ref_ckpt=args.ref_ckpt,
        label=args.label,
        ref_label=args.ref_label,
        compute_spectral=not args.no_spectral,
        compute_delta_spectral=args.delta_spectral,
    )
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(rep, ensure_ascii=False), encoding="utf-8")
    s = rep["summary"]
    print(
        f"[CPT X-Ray] {rep['label']} vs {rep['ref_label'] or 'none'} | "
        f"{s['num_projs_analyzed']} layers in {s['elapsed_sec']}s | "
        f"mean_ΔW={s['mean_rel_update_pct']}% (attn={s['attn_mean_update_pct']}%, mlp={s['mlp_mean_update_pct']}%) | "
        f"mean_α={s['mean_esd_alpha']} | min_W8_SQNR={s['min_w8_sqnr_db']}dB | max_outlier={s['max_outlier_ratio']}x",
        flush=True,
    )


if __name__ == "__main__":
    main()
