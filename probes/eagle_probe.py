#!/usr/bin/env python3
# SPDX-License-Identifier: MIT
"""
Stage-3B EAGLE-1L V3 Speculative Decoding X-Ray Probe.

Ingests eagle_eval_report.json and optional manifest_stage3b.json into the
unified MiniCPM Train Studio X-Ray schema (Acc@k decay, tau, short vs longctx,
30K draft vocab coverage, deploy footprint).
"""
from __future__ import annotations

import argparse
import json
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, Optional


def run_eagle_probe(
    eval_report: Path,
    manifest_3b: Optional[Path] = None,
    label: str = "",
) -> Dict[str, Any]:
    eval_data = json.loads(Path(eval_report).read_text(encoding="utf-8"))
    man_data = json.loads(Path(manifest_3b).read_text(encoding="utf-8")) if manifest_3b and Path(manifest_3b).is_file() else {}
    summ = eval_data.get("summary", eval_data)

    return {
        "schema_version": "1.0",
        "stage": "eagle",
        "label": label or Path(eval_report).parent.name,
        "ref_label": "",
        "cur_ckpt": str(eval_report),
        "ref_ckpt": "",
        "created_at": datetime.now(timezone.utc).isoformat(),
        "projs": [],
        "num_layers": 1,
        "summary": {
            "short_tau": summ.get("short_tau") or summ.get("tau_short") or summ.get("mean_accept_len"),
            "longctx_tau": summ.get("longctx_tau") or summ.get("tau_longctx"),
            "acc_k": summ.get("acc_k") or summ.get("step_acc") or [],
            "vocab_coverage_pct": summ.get("vocab_coverage_pct"),
            "stage3b_bytes": man_data.get("stage3b_bytes"),
            "combined_deploy_bytes": man_data.get("combined_deploy_bytes"),
            "raw_summary": summ,
        },
        "eval_report": eval_data,
        "manifest": man_data,
        "layers": [],
        "special_layers": [],
        "alerts": [],
    }


def main() -> None:
    ap = argparse.ArgumentParser(description="Stage-3B EAGLE-1L V3 X-Ray Probe")
    ap.add_argument("--eval-report", type=Path, required=True)
    ap.add_argument("--manifest-3b", type=Path, default=None)
    ap.add_argument("--label", type=str, default="")
    ap.add_argument("--out", type=Path, required=True)
    args = ap.parse_args()

    rep = run_eagle_probe(args.eval_report, args.manifest_3b, args.label)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(rep, ensure_ascii=False), encoding="utf-8")
    print(f"[EAGLE X-Ray] {rep['label']} -> {args.out}", flush=True)


if __name__ == "__main__":
    main()
