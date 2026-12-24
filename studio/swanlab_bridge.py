#!/usr/bin/env python3
# SPDX-License-Identifier: MIT
"""
Dual-Writer Telemetry Bridge: SwanLab + MiniCPM Train Studio.

Drop-in telemetry client for training scripts on ModelScope CUDA or M5 Max MPS:
  - Streams scalars + layer histograms to SwanLab (cloud or local `swanlab watch`)
  - Simultaneously pushes metrics to MiniCPM Train Studio (HTTP or local JSONL)
  - Strictly non-blocking / fail-safe: network or SDK hiccups NEVER abort training.
"""
from __future__ import annotations

import json
import urllib.request
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional


class MiniCPMTelemetry:
    def __init__(
        self,
        run_id: str,
        name: str,
        stage: str,
        host: str = "local",
        device: str = "unknown",
        total_steps: int = 0,
        studio_url: str = "",
        jsonl_path: Optional[Path] = None,
        swanlab_project: str = "",
        swanlab_mode: str = "local",
        swanlab_logdir: Optional[Path] = None,
        config: Optional[Dict[str, Any]] = None,
    ) -> None:
        self.run_id = run_id
        self.stage = stage
        self.studio_url = studio_url.rstrip("/")
        self.jsonl_path = Path(jsonl_path) if jsonl_path else None
        self._swanlab = None
        self._swanlab_run = None

        if self.jsonl_path:
            self.jsonl_path.parent.mkdir(parents=True, exist_ok=True)

        if swanlab_project and swanlab_mode != "disabled":
            try:
                import swanlab  # type: ignore

                kw: Dict[str, Any] = {
                    "project": swanlab_project,
                    "experiment_name": name,
                    "mode": swanlab_mode,
                    "config": {"run_id": run_id, "stage": stage, "host": host, "device": device, **(config or {})},
                }
                if swanlab_logdir:
                    kw["logdir"] = str(swanlab_logdir)
                self._swanlab = swanlab
                self._swanlab_run = swanlab.init(**kw)
            except Exception as exc:
                print(f"[MiniCPMTelemetry] SwanLab init skipped ({exc})", flush=True)

        if self.studio_url:
            self._post_json(
                f"{self.studio_url}/api/runs/register",
                {
                    "run_id": run_id,
                    "name": name,
                    "stage": stage,
                    "host": host,
                    "device": device,
                    "status": "running",
                    "total_steps": total_steps,
                    "meta": config or {},
                },
            )

    def _post_json(self, url: str, payload: Dict[str, Any]) -> bool:
        try:
            data = json.dumps(payload, ensure_ascii=False).encode("utf-8")
            req = urllib.request.Request(
                url,
                data=data,
                headers={"Content-Type": "application/json"},
                method="POST",
            )
            with urllib.request.urlopen(req, timeout=3.0):
                return True
        except Exception:
            return False

    def log(self, step: int, metrics: Dict[str, Any], epoch: float = 0.0) -> None:
        clean = {k: v for k, v in metrics.items() if v is not None}
        ts = datetime.now(timezone.utc).isoformat()
        if self.jsonl_path:
            try:
                with self.jsonl_path.open("a", encoding="utf-8") as f:
                    f.write(json.dumps({"run_id": self.run_id, "step": step, "epoch": epoch, "ts": ts, **clean}) + "\n")
            except Exception:
                pass

        if self.studio_url:
            self._post_json(
                f"{self.studio_url}/api/runs/{self.run_id}/metrics",
                {"rows": [{"step": step, "epoch": epoch, "ts": ts, **clean}]},
            )

        if self._swanlab is not None:
            try:
                scalars = {k: v for k, v in clean.items() if isinstance(v, (int, float))}
                if scalars:
                    self._swanlab.log(scalars, step=step)
            except Exception:
                pass

    def finish(self, status: str = "completed") -> None:
        if self.studio_url:
            self._post_json(
                f"{self.studio_url}/api/runs/register",
                {"run_id": self.run_id, "name": self.run_id, "stage": self.stage, "status": status},
            )
        if self._swanlab is not None:
            try:
                self._swanlab.finish()
            except Exception:
                pass


def export_xray_to_swanlab(
    report: Dict[str, Any],
    logdir: Path,
    project: str = "MiniCPM-1B-AIfly-XRay",
    mode: str = "local",
) -> Dict[str, Any]:
    """
    Push a stage X-Ray report into SwanLab (`swanlab watch --logdir <logdir>`),
    logging layer-indexed scalars across steps 0..N-1 for clean native curve inspection.
    """
    import swanlab  # type: ignore

    logdir = Path(logdir)
    logdir.mkdir(parents=True, exist_ok=True)
    stage = report.get("stage", "cpt")
    label = report.get("label", "xray")

    run = swanlab.init(
        project=project,
        experiment_name=f"{stage}_{label}",
        mode=mode,
        logdir=str(logdir),
        config={
            "stage": stage,
            "label": label,
            "ref_label": report.get("ref_label", ""),
            "num_layers": report.get("num_layers", 0),
        },
    )
    try:
        # Group by layer index so step = layer_idx gives clean depth profiles in SwanLab!
        by_layer: Dict[int, List[Dict[str, Any]]] = {}
        for r in report.get("layers", []):
            by_layer.setdefault(int(r["layer"]), []).append(r)

        for li in sorted(by_layer.keys()):
            payload: Dict[str, float] = {}
            for r in by_layer[li]:
                p = r["proj"]
                for k in ("rel_update_pct", "w8_sqnr_db", "max_over_rms", "esd_alpha", "delta_effective_rank", "w8_grid_flip_pct"):
                    val = r.get(k)
                    if isinstance(val, (int, float)):
                        payload[f"{k}/{p}"] = float(val)
            if payload:
                swanlab.log(payload, step=li)
        summ = report.get("summary", {})
        flat_summ = {f"summary/{k}": float(v) for k, v in summ.items() if isinstance(v, (int, float))}
        if flat_summ:
            swanlab.log(flat_summ, step=max(by_layer.keys(), default=0) + 1)
    finally:
        swanlab.finish()

    return {"exported": True, "project": project, "experiment": f"{stage}_{label}", "logdir": str(logdir)}
