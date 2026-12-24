#!/usr/bin/env python3
# SPDX-License-Identifier: MIT
"""SQLite persistence layer for MiniCPM Train Studio."""
from __future__ import annotations

import json
import sqlite3
import threading
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional


class StudioDB:
    def __init__(self, db_path: Path) -> None:
        self.db_path = Path(db_path)
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self._lock = threading.Lock()
        self._init_schema()

    def _conn(self) -> sqlite3.Connection:
        conn = sqlite3.connect(str(self.db_path), timeout=30.0)
        conn.row_factory = sqlite3.Row
        conn.execute("PRAGMA journal_mode=WAL;")
        conn.execute("PRAGMA foreign_keys=ON;")
        return conn

    def _init_schema(self) -> None:
        with self._lock, self._conn() as conn:
            conn.executescript(
                """
                CREATE TABLE IF NOT EXISTS runs (
                    run_id TEXT PRIMARY KEY,
                    name TEXT NOT NULL,
                    stage TEXT NOT NULL,
                    host TEXT NOT NULL DEFAULT 'local',
                    device TEXT NOT NULL DEFAULT 'unknown',
                    status TEXT NOT NULL DEFAULT 'running',
                    total_steps INTEGER DEFAULT 0,
                    meta_json TEXT NOT NULL DEFAULT '{}',
                    created_at TEXT NOT NULL,
                    updated_at TEXT NOT NULL
                );

                CREATE TABLE IF NOT EXISTS metrics (
                    run_id TEXT NOT NULL,
                    step INTEGER NOT NULL,
                    epoch REAL DEFAULT 0,
                    metrics_json TEXT NOT NULL,
                    ts TEXT NOT NULL,
                    PRIMARY KEY (run_id, step),
                    FOREIGN KEY (run_id) REFERENCES runs(run_id) ON DELETE CASCADE
                );

                CREATE TABLE IF NOT EXISTS xray_reports (
                    xray_id TEXT PRIMARY KEY,
                    stage TEXT NOT NULL,
                    label TEXT NOT NULL,
                    ref_label TEXT NOT NULL DEFAULT '',
                    summary_json TEXT NOT NULL,
                    report_json TEXT NOT NULL,
                    created_at TEXT NOT NULL
                );

                CREATE TABLE IF NOT EXISTS eval_milestones (
                    milestone_id TEXT PRIMARY KEY,
                    label TEXT NOT NULL,
                    stage TEXT NOT NULL,
                    order_idx INTEGER NOT NULL DEFAULT 0,
                    metrics_json TEXT NOT NULL,
                    created_at TEXT NOT NULL
                );
                """
            )

    def upsert_run(
        self,
        run_id: str,
        name: str,
        stage: str,
        host: str = "local",
        device: str = "unknown",
        status: str = "running",
        total_steps: int = 0,
        meta: Optional[Dict[str, Any]] = None,
    ) -> None:
        now = datetime.now(timezone.utc).isoformat()
        with self._lock, self._conn() as conn:
            existing = conn.execute("SELECT meta_json, created_at FROM runs WHERE run_id = ?", (run_id,)).fetchone()
            merged_meta = json.loads(existing["meta_json"]) if existing else {}
            if meta:
                merged_meta.update(meta)
            created_at = existing["created_at"] if existing else now
            conn.execute(
                """
                INSERT INTO runs (run_id, name, stage, host, device, status, total_steps, meta_json, created_at, updated_at)
                VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                ON CONFLICT(run_id) DO UPDATE SET
                    name=excluded.name,
                    stage=excluded.stage,
                    host=excluded.host,
                    device=excluded.device,
                    status=excluded.status,
                    total_steps=CASE WHEN excluded.total_steps > 0 THEN excluded.total_steps ELSE runs.total_steps END,
                    meta_json=excluded.meta_json,
                    updated_at=excluded.updated_at
                """,
                (run_id, name, stage, host, device, status, total_steps, json.dumps(merged_meta, ensure_ascii=False), created_at, now),
            )

    def upsert_metrics(self, run_id: str, rows: List[Dict[str, Any]]) -> int:
        if not rows:
            return 0
        now = datetime.now(timezone.utc).isoformat()
        with self._lock, self._conn() as conn:
            for r in rows:
                step = int(r["step"])
                epoch = float(r.get("epoch", 0))
                payload = {k: v for k, v in r.items() if k not in ("step", "epoch", "ts")}
                ts = str(r.get("ts") or now)
                conn.execute(
                    """
                    INSERT INTO metrics (run_id, step, epoch, metrics_json, ts)
                    VALUES (?, ?, ?, ?, ?)
                    ON CONFLICT(run_id, step) DO UPDATE SET
                        epoch=excluded.epoch,
                        metrics_json=excluded.metrics_json,
                        ts=excluded.ts
                    """,
                    (run_id, step, epoch, json.dumps(payload, ensure_ascii=False), ts),
                )
            conn.execute("UPDATE runs SET updated_at = ? WHERE run_id = ?", (now, run_id))
        return len(rows)

    def list_runs(self) -> List[Dict[str, Any]]:
        with self._lock, self._conn() as conn:
            runs = [dict(r) for r in conn.execute("SELECT * FROM runs ORDER BY updated_at DESC").fetchall()]
            for run in runs:
                run["meta"] = json.loads(run.pop("meta_json"))
                last = conn.execute(
                    "SELECT step, epoch, metrics_json, ts FROM metrics WHERE run_id = ? ORDER BY step DESC LIMIT 1",
                    (run["run_id"],),
                ).fetchone()
                cnt = conn.execute("SELECT COUNT(*) AS c FROM metrics WHERE run_id = ?", (run["run_id"],)).fetchone()["c"]
                run["points_count"] = int(cnt)
                if last:
                    run["latest"] = {
                        "step": last["step"],
                        "epoch": last["epoch"],
                        "ts": last["ts"],
                        **json.loads(last["metrics_json"]),
                    }
                else:
                    run["latest"] = None
            return runs

    def get_run_metrics(self, run_id: str) -> List[Dict[str, Any]]:
        with self._lock, self._conn() as conn:
            rows = conn.execute(
                "SELECT step, epoch, metrics_json, ts FROM metrics WHERE run_id = ? ORDER BY step ASC",
                (run_id,),
            ).fetchall()
            return [{"step": r["step"], "epoch": r["epoch"], "ts": r["ts"], **json.loads(r["metrics_json"])} for r in rows]

    def upsert_xray(self, xray_id: str, report: Dict[str, Any]) -> None:
        created = str(report.get("created_at") or datetime.now(timezone.utc).isoformat())
        with self._lock, self._conn() as conn:
            conn.execute(
                """
                INSERT INTO xray_reports (xray_id, stage, label, ref_label, summary_json, report_json, created_at)
                VALUES (?, ?, ?, ?, ?, ?, ?)
                ON CONFLICT(xray_id) DO UPDATE SET
                    stage=excluded.stage,
                    label=excluded.label,
                    ref_label=excluded.ref_label,
                    summary_json=excluded.summary_json,
                    report_json=excluded.report_json,
                    created_at=excluded.created_at
                """,
                (
                    xray_id,
                    str(report.get("stage", "cpt")),
                    str(report.get("label", xray_id)),
                    str(report.get("ref_label", "")),
                    json.dumps(report.get("summary", {}), ensure_ascii=False),
                    json.dumps(report, ensure_ascii=False),
                    created,
                ),
            )

    def list_xrays(self) -> List[Dict[str, Any]]:
        with self._lock, self._conn() as conn:
            rows = conn.execute(
                "SELECT xray_id, stage, label, ref_label, summary_json, created_at FROM xray_reports ORDER BY created_at DESC"
            ).fetchall()
            return [
                {
                    "xray_id": r["xray_id"],
                    "stage": r["stage"],
                    "label": r["label"],
                    "ref_label": r["ref_label"],
                    "summary": json.loads(r["summary_json"]),
                    "created_at": r["created_at"],
                }
                for r in rows
            ]

    def get_xray(self, xray_id: str) -> Optional[Dict[str, Any]]:
        with self._lock, self._conn() as conn:
            row = conn.execute("SELECT report_json FROM xray_reports WHERE xray_id = ?", (xray_id,)).fetchone()
            return json.loads(row["report_json"]) if row else None

    def upsert_milestone(
        self,
        milestone_id: str,
        label: str,
        stage: str,
        order_idx: int,
        metrics: Dict[str, Any],
    ) -> None:
        now = datetime.now(timezone.utc).isoformat()
        with self._lock, self._conn() as conn:
            conn.execute(
                """
                INSERT INTO eval_milestones (milestone_id, label, stage, order_idx, metrics_json, created_at)
                VALUES (?, ?, ?, ?, ?, ?)
                ON CONFLICT(milestone_id) DO UPDATE SET
                    label=excluded.label,
                    stage=excluded.stage,
                    order_idx=excluded.order_idx,
                    metrics_json=excluded.metrics_json,
                    created_at=excluded.created_at
                """,
                (milestone_id, label, stage, int(order_idx), json.dumps(metrics, ensure_ascii=False), now),
            )

    def list_milestones(self) -> List[Dict[str, Any]]:
        with self._lock, self._conn() as conn:
            rows = conn.execute("SELECT * FROM eval_milestones ORDER BY order_idx ASC, created_at ASC").fetchall()
            return [
                {
                    "milestone_id": r["milestone_id"],
                    "label": r["label"],
                    "stage": r["stage"],
                    "order_idx": r["order_idx"],
                    "metrics": json.loads(r["metrics_json"]),
                    "created_at": r["created_at"],
                }
                for r in rows
            ]
