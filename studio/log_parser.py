#!/usr/bin/env python3
# SPDX-License-Identifier: MIT
"""
Deterministic parser for MiniCPM-1B v2.x CPT, KL-SFT, QAT, and EAGLE logs
(both ModelScope 24 GB CUDA and M5 Max MPS log formats).
"""
from __future__ import annotations

import ast
import re
from typing import Any, Dict, List, Tuple

# Examples:
#   cpt step   1/98 | loss=1.7396 | gn=3.00 | lr=1.25e-05 | 5,953 tok/s (22.0s) | vram_peak=7.53G | elapsed=0.4m
#   cpt step  30/98 | loss=1.2568 | gn=0.57 | lr=2.39e-05 | 2,563 tok/s (51.1s) | drv=45.2G (alloc=15.2G) | swap=0.00M | elapsed=25.4m
CPT_STEP_RE = re.compile(
    r"cpt\s+step\s+(\d+)/(\d+)\s*\|\s*loss=([\d.eE+-]+)\s*\|\s*gn=([\d.eE+-]+)\s*\|\s*lr=([\d.eE+-]+)"
    r"\s*\|\s*([\d,]+)\s*tok/s\s*\(([\d.]+)s\)"
)

# Examples:
#   sft E1 step  120/639 | new_ce=1.0236 an_ce=0.7244 kl=0.4365 | lr=4.77e-05 | 1,395 tok/s (21.5s) | vram_peak=8.60G | elapsed=68.2m
#   sft E1 step   10/602 | new_ce=0.6071 | an_ce=0.9323 | kl=0.0143 | lr=1.83e-05 | 1,232 tok/s | drv=71.3G (pk 73.0G) | swap=0.00M | elapsed=6.5m
SFT_STEP_RE = re.compile(
    r"sft\s+E(\d+)\s+step\s+(\d+)/(\d+)\s*\|\s*new_ce=([\d.eE+-]+|-)\s*\|?\s*an_ce=([\d.eE+-]+|-)\s*\|?\s*kl=([\d.eE+-]+|-)"
    r"\s*\|\s*lr=([\d.eE+-]+)\s*\|\s*([\d,]+)\s*tok/s"
)

VRAM_RE = re.compile(r"vram_peak=([\d.]+)G")
DRV_RE = re.compile(r"drv=([\d.]+)G")
PK_RE = re.compile(r"pk\s+([\d.]+)G")
SWAP_RE = re.compile(r"swap=([\d.]+)M")
ELAPSED_RE = re.compile(r"elapsed=([\d.]+)m")
STEP_SEC_RE = re.compile(r"tok/s\s*\(([\d.]+)s\)")
VAL_BEFORE_RE = re.compile(r"\[Val Before CPT\]\s*(\{.*\})")
VAL_AFTER_RE = re.compile(r"\[Val After CPT\]\s*(\{.*\})")
VAL_LOSS_RE = re.compile(r"\[Val Loss\]\s*(\{.*\})")


def _opt_float(tok: str) -> float | None:
    tok = tok.strip()
    if tok == "-" or not tok:
        return None
    return float(tok)


def parse_training_log(text: str) -> Dict[str, Any]:
    """Parse raw log text into structured CPT and/or SFT metric timelines + val snapshots."""
    cpt_rows: List[Dict[str, Any]] = []
    sft_rows: List[Dict[str, Any]] = []
    cpt_total = 0
    sft_total = 0
    val_before: Dict[str, Any] = {}
    val_after: Dict[str, Any] = {}
    val_sft: Dict[str, Any] = {}

    for line in text.splitlines():
        m_cpt = CPT_STEP_RE.search(line)
        if m_cpt:
            step = int(m_cpt.group(1))
            cpt_total = max(cpt_total, int(m_cpt.group(2)))
            row: Dict[str, Any] = {
                "step": step,
                "epoch": round(step / float(max(cpt_total, 1)), 4),
                "loss": float(m_cpt.group(3)),
                "grad_norm": float(m_cpt.group(4)),
                "lr": float(m_cpt.group(5)),
                "tok_s": float(m_cpt.group(6).replace(",", "")),
                "step_sec": float(m_cpt.group(7)),
            }
            if m := VRAM_RE.search(line):
                row["mem_gb"] = float(m.group(1))
            elif m := DRV_RE.search(line):
                row["mem_gb"] = float(m.group(1))
            if m := SWAP_RE.search(line):
                row["swap_mb"] = float(m.group(1))
            if m := ELAPSED_RE.search(line):
                row["elapsed_min"] = float(m.group(1))
            cpt_rows.append(row)
            continue

        m_sft = SFT_STEP_RE.search(line)
        if m_sft:
            ep = int(m_sft.group(1))
            step = int(m_sft.group(2))
            sft_total = max(sft_total, int(m_sft.group(3)))
            row = {
                "step": step,
                "epoch": float(ep),
                "new_ce": _opt_float(m_sft.group(4)),
                "an_ce": _opt_float(m_sft.group(5)),
                "kl": _opt_float(m_sft.group(6)),
                "lr": float(m_sft.group(7)),
                "tok_s": float(m_sft.group(8).replace(",", "")),
            }
            if m := STEP_SEC_RE.search(line):
                row["step_sec"] = float(m.group(1))
            if m := VRAM_RE.search(line):
                row["mem_gb"] = float(m.group(1))
            elif m := PK_RE.search(line):
                row["mem_gb"] = float(m.group(1))
            elif m := DRV_RE.search(line):
                row["mem_gb"] = float(m.group(1))
            if m := SWAP_RE.search(line):
                row["swap_mb"] = float(m.group(1))
            if m := ELAPSED_RE.search(line):
                row["elapsed_min"] = float(m.group(1))
            sft_rows.append(row)
            continue

        if m := VAL_BEFORE_RE.search(line):
            try:
                val_before = ast.literal_eval(m.group(1))
            except Exception:
                pass
        elif m := VAL_AFTER_RE.search(line):
            try:
                val_after = ast.literal_eval(m.group(1))
            except Exception:
                pass
        elif m := VAL_LOSS_RE.search(line):
            try:
                val_sft = ast.literal_eval(m.group(1))
            except Exception:
                pass

    return {
        "cpt": {"total_steps": cpt_total, "rows": cpt_rows, "val_before": val_before, "val_after": val_after},
        "sft": {"total_steps": sft_total, "rows": sft_rows, "val_loss": val_sft},
    }
