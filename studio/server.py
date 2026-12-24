#!/usr/bin/env python3
# SPDX-License-Identifier: MIT
"""
FastAPI backend for MiniCPM-1B Train Studio.
Serves interactive ECharts Web cockpit + REST APIs + SwanLab export bridge.
"""
from __future__ import annotations

import os
import shutil
import subprocess
import sys
import threading
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional

from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field

from studio.db import StudioDB
from studio.log_parser import parse_training_log
from studio.swanlab_bridge import export_xray_to_swanlab

BASE_DIR = Path(__file__).resolve().parents[1]
WEB_DIR = BASE_DIR / "web"
DB_PATH = Path(os.environ.get("STUDIO_DB_PATH", str(BASE_DIR / "data" / "studio.db")))
SWANLOG_DIR = Path(os.environ.get("STUDIO_SWANLOG_DIR", str(BASE_DIR / "data" / "swanlog")))
VIDEOS_DIR = Path(os.environ.get("STUDIO_VIDEOS_DIR", str(BASE_DIR / "data" / "videos")))


class RegisterRunReq(BaseModel):
    run_id: str
    name: str
    stage: str
    host: str = "local"
    device: str = "unknown"
    status: str = "running"
    total_steps: int = 0
    meta: Dict[str, Any] = Field(default_factory=dict)


class PushMetricsReq(BaseModel):
    rows: List[Dict[str, Any]]


class IngestLogReq(BaseModel):
    run_id: str
    name: str
    stage: str = "auto"  # "cpt", "sft", or "auto"
    host: str = "modelscope"
    device: str = "CUDA 24GB"
    status: str = "running"
    log_text: str


class UploadXrayReq(BaseModel):
    xray_id: str
    report: Dict[str, Any]


class MilestoneReq(BaseModel):
    milestone_id: str
    label: str
    stage: str
    order_idx: int = 0
    metrics: Dict[str, Any]


class RenderVideoReq(BaseModel):
    quality: str = "preview"  # "preview" (720p30) or "hd" (1080p60)


def create_app(db_path: Optional[Path] = None, swanlog_dir: Optional[Path] = None) -> FastAPI:
    db = StudioDB(db_path or DB_PATH)
    sl_dir = swanlog_dir or SWANLOG_DIR

    app = FastAPI(title="MiniCPM-1B Train Studio", version="1.0.0")
    app.add_middleware(
        CORSMiddleware,
        allow_origins=["*"],
        allow_methods=["*"],
        allow_headers=["*"],
    )
    app.state.db = db
    app.state.swanlog_dir = sl_dir

    @app.get("/api/health")
    def health() -> Dict[str, Any]:
        return {"status": "ok", "db": str(db.db_path), "swanlog_dir": str(sl_dir)}

    @app.get("/api/overview")
    def overview() -> Dict[str, Any]:
        runs = db.list_runs()
        xrays = db.list_xrays()
        milestones = db.list_milestones()
        sl_runs = sorted([p.name for p in sl_dir.glob("run-*") if p.is_dir()]) if sl_dir.exists() else []
        return {
            "runs": runs,
            "xrays": xrays,
            "milestones": milestones,
            "swanlab": {
                "logdir": str(sl_dir),
                "local_runs_count": len(sl_runs),
                "watch_cmd": f"swanlab watch --logdir {sl_dir}",
            },
        }

    @app.post("/api/runs/register")
    def register_run(req: RegisterRunReq) -> Dict[str, Any]:
        db.upsert_run(
            run_id=req.run_id,
            name=req.name,
            stage=req.stage,
            host=req.host,
            device=req.device,
            status=req.status,
            total_steps=req.total_steps,
            meta=req.meta,
        )
        return {"ok": True, "run_id": req.run_id}

    @app.get("/api/runs")
    def list_runs() -> List[Dict[str, Any]]:
        return db.list_runs()

    @app.get("/api/runs/{run_id}/metrics")
    def get_run_metrics(run_id: str) -> Dict[str, Any]:
        return {"run_id": run_id, "rows": db.get_run_metrics(run_id)}

    @app.post("/api/runs/{run_id}/metrics")
    def push_metrics(run_id: str, req: PushMetricsReq) -> Dict[str, Any]:
        n = db.upsert_metrics(run_id, req.rows)
        return {"ok": True, "run_id": run_id, "inserted": n}

    @app.post("/api/runs/ingest_log")
    def ingest_log(req: IngestLogReq) -> Dict[str, Any]:
        parsed = parse_training_log(req.log_text)
        inserted: Dict[str, int] = {}

        if req.stage in ("auto", "cpt") and parsed["cpt"]["rows"]:
            rid = f"{req.run_id}_cpt" if req.stage == "auto" else req.run_id
            tot = parsed["cpt"]["total_steps"]
            last_step = parsed["cpt"]["rows"][-1]["step"]
            st = "completed" if (tot > 0 and last_step >= tot) else req.status
            db.upsert_run(
                run_id=rid,
                name=f"{req.name} · Stage-1 CPT",
                stage="cpt",
                host=req.host,
                device=req.device,
                status=st,
                total_steps=tot,
                meta={"val_before": parsed["cpt"]["val_before"], "val_after": parsed["cpt"]["val_after"]},
            )
            inserted[rid] = db.upsert_metrics(rid, parsed["cpt"]["rows"])

        if req.stage in ("auto", "sft") and parsed["sft"]["rows"]:
            rid = f"{req.run_id}_sft" if req.stage == "auto" else req.run_id
            tot = parsed["sft"]["total_steps"]
            last_step = parsed["sft"]["rows"][-1]["step"]
            st = "completed" if (tot > 0 and last_step >= tot) else req.status
            db.upsert_run(
                run_id=rid,
                name=f"{req.name} · Stage-2 KL-SFT",
                stage="sft",
                host=req.host,
                device=req.device,
                status=st,
                total_steps=tot,
                meta={"val_loss": parsed["sft"]["val_loss"]},
            )
            inserted[rid] = db.upsert_metrics(rid, parsed["sft"]["rows"])

        if not inserted:
            raise HTTPException(status_code=400, detail="No recognizable cpt/sft step lines found in log_text")
        return {"ok": True, "inserted": inserted}

    @app.get("/api/xrays")
    def list_xrays() -> List[Dict[str, Any]]:
        return db.list_xrays()

    @app.get("/api/xrays/{xray_id}")
    def get_xray(xray_id: str) -> Dict[str, Any]:
        rep = db.get_xray(xray_id)
        if rep is None:
            raise HTTPException(status_code=404, detail=f"X-Ray report '{xray_id}' not found")
        return rep

    @app.post("/api/xrays/upload")
    def upload_xray(req: UploadXrayReq) -> Dict[str, Any]:
        db.upsert_xray(req.xray_id, req.report)
        return {"ok": True, "xray_id": req.xray_id}

    @app.post("/api/xrays/{xray_id}/export_swanlab")
    def export_xray_swanlab(xray_id: str) -> Dict[str, Any]:
        rep = db.get_xray(xray_id)
        if rep is None:
            raise HTTPException(status_code=404, detail=f"X-Ray report '{xray_id}' not found")
        return export_xray_to_swanlab(rep, logdir=sl_dir, mode="local")

    @app.get("/api/milestones")
    def list_milestones() -> List[Dict[str, Any]]:
        return db.list_milestones()

    @app.post("/api/milestones/upsert")
    def upsert_milestone(req: MilestoneReq) -> Dict[str, Any]:
        db.upsert_milestone(req.milestone_id, req.label, req.stage, req.order_idx, req.metrics)
        return {"ok": True, "milestone_id": req.milestone_id}

    VIDEOS_DIR.mkdir(parents=True, exist_ok=True)
    render_state: Dict[str, Any] = {"running": False, "status": "idle", "last_error": "", "last_file": ""}
    render_lock = threading.Lock()

    @app.get("/api/videos")
    def list_videos() -> Dict[str, Any]:
        vids = []
        if VIDEOS_DIR.is_dir():
            for p in sorted(VIDEOS_DIR.glob("*.mp4"), key=lambda x: x.stat().st_mtime, reverse=True):
                st = p.stat()
                vids.append({
                    "filename": p.name,
                    "size_bytes": st.st_size,
                    "updated_at": datetime.fromtimestamp(st.st_mtime, tz=timezone.utc).isoformat(),
                    "url": f"/api/videos/file/{p.name}",
                })
        return {"videos": vids, "render_state": dict(render_state)}

    @app.get("/api/videos/file/{filename}")
    def get_video_file(filename: str) -> FileResponse:
        safe = Path(filename).name
        if safe != filename or not safe.endswith(".mp4"):
            raise HTTPException(status_code=400, detail="Invalid filename")
        target = VIDEOS_DIR / safe
        if not target.is_file():
            raise HTTPException(status_code=404, detail="Video not found")
        return FileResponse(str(target), media_type="video/mp4")

    @app.post("/api/videos/render")
    def trigger_render(req: RenderVideoReq) -> Dict[str, Any]:
        with render_lock:
            if render_state["running"]:
                return {"ok": True, "started": False, "render_state": dict(render_state)}
            render_state["running"] = True
            render_state["status"] = f"rendering ({req.quality})..."
            render_state["last_error"] = ""

        quality_arg = "1080p60" if req.quality == "hd" else "720p"
        out_name = "minicpm_v21_feature_1080p60.mp4" if req.quality == "hd" else "minicpm_v21_feature_720p30.mp4"

        def _worker() -> None:
            try:
                cmd = [
                    str(sys.executable),
                    str(BASE_DIR / "video" / "build_feature_film.py"),
                    "--quality",
                    quality_arg,
                    "--workers",
                    "3",
                    "--out-name",
                    out_name,
                    "--db-path",
                    str(db.db_path),
                ]
                env = dict(os.environ)
                env["PYTHONPATH"] = str(BASE_DIR)
                env["STUDIO_DB_PATH"] = str(db.db_path)
                proc = subprocess.run(cmd, cwd=str(BASE_DIR), env=env, capture_output=True, text=True, timeout=1800)
                if proc.returncode != 0:
                    raise RuntimeError((proc.stderr or proc.stdout)[-800:])
                with render_lock:
                    render_state["status"] = "completed"
                    render_state["last_file"] = out_name
            except Exception as exc:
                with render_lock:
                    render_state["status"] = "failed"
                    render_state["last_error"] = str(exc)
            finally:
                with render_lock:
                    render_state["running"] = False

        threading.Thread(target=_worker, daemon=True).start()
        return {"ok": True, "started": True, "render_state": dict(render_state)}

    if WEB_DIR.is_dir():
        app.mount("/static", StaticFiles(directory=str(WEB_DIR)), name="static")

        @app.get("/")
        def root_index() -> FileResponse:
            return FileResponse(str(WEB_DIR / "index.html"))

    return app


app = create_app()
