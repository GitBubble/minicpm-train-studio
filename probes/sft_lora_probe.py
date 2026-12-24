#!/usr/bin/env python3
# SPDX-License-Identifier: MIT
"""
Stage-2 KL-Anchored LoRA SFT Weight X-Ray Probe.

Supports BOTH:
  1. Merged BF16 checkpoint vs CPT base checkpoint (--cur-ckpt + --ref-ckpt)
  2. Unmerged LoRA adapter .pt + CPT base checkpoint (--lora-pt + --ref-ckpt)

Measures per 24x7 layer:
  - LoRA / SFT relative perturbation ||ΔW||_F / ||W_0||_F & cosine drift
  - Delta Effective Rank (Roy-Vetterli) & top-16 / top-64 singular energy %
  - Post-SFT Max/RMS outlier ratio, Kurtosis, W8 SQNR & INT8 grid flip % (QAT early warning)
  - Optional post-merge ESD alpha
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


def _load_lora_deltas(lora_pt: Path, alpha: float, r: int) -> Dict[str, np.ndarray]:
    """Load LoRA A/B tensors on CPU and reconstruct scale * (B @ A) per weight key."""
    import torch  # Optional dependency only needed for unmerged .pt adapters

    sd = torch.load(lora_pt, map_location="cpu", weights_only=False)
    if isinstance(sd, dict) and "lora" in sd and isinstance(sd["lora"], dict):
        sd = sd["lora"]
    pairs: Dict[str, Dict[str, np.ndarray]] = {}
    for k, v in sd.items():
        if k.endswith(".lora_A") or k.endswith(".lora_A.weight"):
            base = k.replace(".lora_A.weight", ".weight").replace(".lora_A", ".weight")
            pairs.setdefault(base, {})["A"] = v.detach().float().cpu().numpy()
        elif k.endswith(".lora_B") or k.endswith(".lora_B.weight"):
            base = k.replace(".lora_B.weight", ".weight").replace(".lora_B", ".weight")
            pairs.setdefault(base, {})["B"] = v.detach().float().cpu().numpy()
    scale = float(alpha) / float(max(r, 1))
    deltas: Dict[str, np.ndarray] = {}
    for base, ab in pairs.items():
        if "A" in ab and "B" in ab:
            deltas[base] = (scale * (ab["B"] @ ab["A"])).astype(np.float32)
    return deltas


def run_sft_lora_probe(
    ref_ckpt: Path,
    cur_ckpt: Optional[Path] = None,
    lora_pt: Optional[Path] = None,
    lora_r: int = 64,
    lora_alpha: float = 128.0,
    label: str = "",
    ref_label: str = "",
    compute_base_spectral: bool = True,
) -> Dict[str, Any]:
    if cur_ckpt is None and lora_pt is None:
        raise ValueError("Provide either --cur-ckpt (merged SFT) or --lora-pt (unmerged LoRA).")

    t0 = time.time()
    ref_ckpt = Path(ref_ckpt)
    lora_deltas = _load_lora_deltas(Path(lora_pt), lora_alpha, lora_r) if lora_pt else None

    with SafeTensorsReader(ref_ckpt) as ref_r:
        cur_r = SafeTensorsReader(Path(cur_ckpt)) if cur_ckpt else None
        try:
            num_layers, layer_map = discover_transformer_layers(ref_r.keys())
            layers_out: List[Dict[str, Any]] = []
            all_alerts: List[Dict[str, Any]] = []

            for li in range(num_layers):
                for proj in PROJ_ORDER:
                    key = layer_map.get((li, proj))
                    if not key:
                        continue
                    w_ref = ref_r.get_f32(key)
                    if cur_r is not None and key in cur_r:
                        w_cur = cur_r.get_f32(key)
                    elif lora_deltas is not None and key in lora_deltas:
                        w_cur = w_ref + lora_deltas[key]
                    else:
                        w_cur = w_ref

                    rec: Dict[str, Any] = {
                        "layer": li,
                        "proj": proj,
                        "key": key,
                        "block": "attn" if proj in ("q_proj", "k_proj", "v_proj", "o_proj") else "mlp",
                    }
                    rec.update(analyze_matrix(w_cur, compute_spectral=compute_base_spectral, compute_hist=True))
                    rec.update(analyze_delta(w_cur, w_ref, compute_delta_spectral=True))
                    alerts = classify_layer_risks("sft", rec)
                    rec["alerts"] = alerts
                    for a in alerts:
                        all_alerts.append({"layer": li, "proj": proj, **a})
                    layers_out.append(rec)

            special_out: List[Dict[str, Any]] = []
            if cur_r is not None:
                for skey, sname in (("model.embed_tokens.weight", "embed_tokens"), ("lm_head.weight", "lm_head")):
                    if skey in cur_r and skey in ref_r:
                        w_cur = cur_r.get_f32(skey)
                        w_ref = ref_r.get_f32(skey)
                        srec: Dict[str, Any] = {"name": sname, "key": skey}
                        srec.update(analyze_matrix(w_cur, compute_spectral=False, compute_hist=True))
                        if w_cur.shape == w_ref.shape:
                            srec.update(analyze_delta(w_cur, w_ref, compute_delta_spectral=False))
                        srec["alerts"] = classify_layer_risks("sft", srec)
                        special_out.append(srec)
        finally:
            if cur_r is not None:
                cur_r.close()

    rups = [r["rel_update_pct"] for r in layers_out]
    dranks = [r["delta_effective_rank"] for r in layers_out if "delta_effective_rank" in r]
    flips = [r["w8_grid_flip_pct"] for r in layers_out]
    sqnrs = [r["w8_sqnr_db"] for r in layers_out]
    mors = [r["max_over_rms"] for r in layers_out]
    attn_rups = [r["rel_update_pct"] for r in layers_out if r["block"] == "attn"]
    mlp_rups = [r["rel_update_pct"] for r in layers_out if r["block"] == "mlp"]

    summary: Dict[str, Any] = {
        "num_layers": num_layers,
        "num_projs_analyzed": len(layers_out),
        "mode": "unmerged_lora" if lora_pt and not cur_ckpt else "merged_vs_base",
        "lora_r": lora_r,
        "lora_alpha": lora_alpha,
        "mean_rel_update_pct": round(float(np.mean(rups)), 4) if rups else None,
        "max_rel_update_pct": round(float(np.max(rups)), 4) if rups else None,
        "attn_mean_update_pct": round(float(np.mean(attn_rups)), 4) if attn_rups else None,
        "mlp_mean_update_pct": round(float(np.mean(mlp_rups)), 4) if mlp_rups else None,
        "mean_delta_eff_rank": round(float(np.mean(dranks)), 2) if dranks else None,
        "max_delta_eff_rank": round(float(np.max(dranks)), 2) if dranks else None,
        "min_delta_eff_rank": round(float(np.min(dranks)), 2) if dranks else None,
        "mean_w8_grid_flip_pct": round(float(np.mean(flips)), 3) if flips else None,
        "mean_w8_sqnr_db": round(float(np.mean(sqnrs)), 3) if sqnrs else None,
        "min_w8_sqnr_db": round(float(np.min(sqnrs)), 3) if sqnrs else None,
        "max_outlier_ratio": round(float(np.max(mors)), 3) if mors else None,
        "alert_counts": {
            "crit": sum(1 for a in all_alerts if a["level"] == "crit"),
            "warn": sum(1 for a in all_alerts if a["level"] == "warn"),
            "info": sum(1 for a in all_alerts if a["level"] == "info"),
        },
        "top_updated": [
            {
                "layer": r["layer"],
                "proj": r["proj"],
                "rel_update_pct": r["rel_update_pct"],
                "delta_effective_rank": r.get("delta_effective_rank"),
            }
            for r in sorted(layers_out, key=lambda x: x["rel_update_pct"], reverse=True)[:8]
        ],
        "top_outliers": [
            {"layer": r["layer"], "proj": r["proj"], "max_over_rms": r["max_over_rms"], "w8_sqnr_db": r["w8_sqnr_db"]}
            for r in sorted(layers_out, key=lambda x: x["max_over_rms"], reverse=True)[:8]
        ],
        "elapsed_sec": round(time.time() - t0, 2),
    }

    src_name = Path(cur_ckpt).name if cur_ckpt else Path(lora_pt).name  # type: ignore[arg-type]
    return {
        "schema_version": "1.0",
        "stage": "sft",
        "label": label or src_name,
        "ref_label": ref_label or ref_ckpt.name,
        "cur_ckpt": str(cur_ckpt or lora_pt),
        "ref_ckpt": str(ref_ckpt),
        "created_at": datetime.now(timezone.utc).isoformat(),
        "projs": list(PROJ_ORDER),
        "num_layers": num_layers,
        "summary": summary,
        "layers": layers_out,
        "special_layers": special_out,
        "alerts": all_alerts,
    }


def main() -> None:
    ap = argparse.ArgumentParser(description="Stage-2 KL-LoRA SFT Weight X-Ray Probe (pure CPU)")
    ap.add_argument("--ref-ckpt", type=Path, required=True)
    ap.add_argument("--cur-ckpt", type=Path, default=None)
    ap.add_argument("--lora-pt", type=Path, default=None)
    ap.add_argument("--lora-r", type=int, default=64)
    ap.add_argument("--lora-alpha", type=float, default=128.0)
    ap.add_argument("--label", type=str, default="")
    ap.add_argument("--ref-label", type=str, default="")
    ap.add_argument("--no-base-spectral", action="store_true")
    ap.add_argument("--out", type=Path, required=True)
    args = ap.parse_args()

    rep = run_sft_lora_probe(
        ref_ckpt=args.ref_ckpt,
        cur_ckpt=args.cur_ckpt,
        lora_pt=args.lora_pt,
        lora_r=args.lora_r,
        lora_alpha=args.lora_alpha,
        label=args.label,
        ref_label=args.ref_label,
        compute_base_spectral=not args.no_base_spectral,
    )
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(rep, ensure_ascii=False), encoding="utf-8")
    s = rep["summary"]
    print(
        f"[SFT X-Ray] {rep['label']} vs {rep['ref_label']} | "
        f"mean_ΔW={s['mean_rel_update_pct']}% | mean_delta_eff_rank={s['mean_delta_eff_rank']} | "
        f"grid_flip={s['mean_w8_grid_flip_pct']}% | min_W8_SQNR={s['min_w8_sqnr_db']}dB ({s['elapsed_sec']}s)",
        flush=True,
    )


if __name__ == "__main__":
    main()
