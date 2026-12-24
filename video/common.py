#!/usr/bin/env python3
# SPDX-License-Identifier: MIT
"""
Shared 3Blue1Brown / ManimCE primitives, safe typography, NumberPlane backdrop,
subtitle narrator bar, and StudioDB loader for the 6-Chapter 60-Beat Feature Film.

Strictly zero-LaTeX (pure Pango/Cairo Text) and zero missing-glyph subscripts.
"""
from __future__ import annotations

import os
import sys
from pathlib import Path
from typing import Any, Dict, List, Optional

import numpy as np
from manim import (
    BLUE_C,
    BLUE_D,
    BLUE_E,
    DOWN,
    GOLD_C,
    GREEN_C,
    LEFT,
    ORIGIN,
    PURPLE_C,
    RED_C,
    RIGHT,
    TEAL_C,
    UP,
    WHITE,
    YELLOW_D,
    Circle,
    Dot,
    FadeIn,
    FadeOut,
    Line,
    ManimColor,
    MovingCameraScene,
    NumberPlane,
    Rectangle,
    RoundedRectangle,
    Sector,
    Text,
    VGroup,
    interpolate_color,
)

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from studio.db import StudioDB  # noqa: E402

CHALK = "#ECE6E2"
MUTED = "#8B9BB4"
VOID = "#000000"
PANEL_BG = "#070C15"
FONT_SERIF = "Georgia"
FONT_MONO = "Menlo"
FONT_ZH = "PingFang SC"


def grad_color(palette: List[Any], t: float) -> ManimColor:
    cols = [c if isinstance(c, ManimColor) else ManimColor(c) for c in palette]
    clamped = max(0.0, min(1.0, float(t)))
    sc = clamped * (len(cols) - 1)
    idx = min(len(cols) - 2, int(sc))
    return interpolate_color(cols[idx], cols[idx + 1], sc - idx)


def load_studio_snapshot() -> Dict[str, Any]:
    db_path = Path(os.environ.get("STUDIO_DB_PATH", str(ROOT / "data" / "studio.db")))
    db = StudioDB(db_path)
    cpt = db.get_xray("v21_cpt_vs_stock")
    if cpt is None:
        for x in db.list_xrays():
            if x["stage"] == "cpt":
                cpt = db.get_xray(x["xray_id"])
                break
    sft_25b = db.get_xray("v1_ep25b_vs_v1_cpt")
    sft_26 = db.get_xray("v1_ep26_hold_vs_ep25b")
    qat = db.get_xray("v1_qat_hwexact") or db.get_xray("v21_cpt_pre_qat")
    milestones = {m["milestone_id"]: m["metrics"] for m in db.list_milestones()}
    return {
        "cpt": cpt,
        "sft_25b": sft_25b,
        "sft_26": sft_26,
        "qat": qat,
        "milestones": milestones,
    }


def layer_block_means(rep: Optional[Dict[str, Any]], key: str, block: Optional[str] = None) -> List[float]:
    if not rep:
        return [0.5] * 24
    n_layers = int(rep.get("num_layers", 24))
    layers = rep.get("layers", [])
    out: List[float] = []
    for i in range(n_layers):
        vals = [
            float(r[key])
            for r in layers
            if r["layer"] == i and (block is None or r.get("block") == block) and isinstance(r.get(key), (int, float))
        ]
        out.append(sum(vals) / len(vals) if vals else 0.0)
    return out


def sample_weights_from_hist(rec: Dict[str, Any], n: int = 64) -> np.ndarray:
    hist = rec.get("hist") or {}
    centers = np.asarray(hist.get("centers") or [], dtype=np.float64)
    counts = np.asarray(hist.get("counts") or [], dtype=np.float64)
    rms = max(float(rec.get("rms") or 1.0), 1e-6)
    if len(centers) >= 4 and np.sum(counts) > 0:
        cdf = np.cumsum(counts) / np.sum(counts)
        qs = np.linspace(0.015, 0.985, n)
        vals = np.interp(qs, cdf, centers) / rms
        return np.clip(vals, -3.4, 3.4)
    rng = np.random.default_rng(2026)
    return np.clip(rng.standard_normal(n), -3.2, 3.2)


def make_iris_logo(radius: float = 0.78) -> VGroup:
    outer = Circle(radius=radius, color=BLUE_C, stroke_width=2.8)
    blue_sec = Sector(radius=radius * 0.97, start_angle=-np.pi, angle=1.5 * np.pi, color=BLUE_E, fill_opacity=0.88, stroke_width=0)
    brown_sec = Sector(radius=radius * 0.97, start_angle=0.5 * np.pi, angle=0.5 * np.pi, color="#8C5A3C", fill_opacity=0.92, stroke_width=0)
    ring = Circle(radius=radius * 0.62, color=BLUE_C, stroke_width=1.2, stroke_opacity=0.78)
    pupil = Circle(radius=radius * 0.36, color=YELLOW_D, fill_color=VOID, fill_opacity=1.0, stroke_width=2.1)
    glint = Dot(point=np.array([radius * 0.14, radius * 0.14, 0]), radius=radius * 0.065, color=CHALK)
    return VGroup(blue_sec, brown_sec, outer, ring, pupil, glint)


def make_chapter_header(ch_idx: int, total_ch: int, title: str, accent: Any = BLUE_C) -> VGroup:
    tag = Text(f"CH {ch_idx}/{total_ch}", font=FONT_MONO, font_size=13, color=accent)
    tag_bg = RoundedRectangle(
        width=tag.width + 0.24,
        height=tag.height + 0.14,
        corner_radius=0.05,
        fill_color=PANEL_BG,
        fill_opacity=0.92,
        stroke_color=accent,
        stroke_width=1.2,
    ).move_to(tag)
    tag_grp = VGroup(tag_bg, tag)

    t_main = Text(title, font=FONT_SERIF, font_size=22, color=WHITE)
    row = VGroup(tag_grp, t_main).arrange(RIGHT, buff=0.22).to_edge(UP, buff=0.22).to_edge(LEFT, buff=0.45)

    # Subtle 3B1B progress line right under header
    full_line = Line(np.array([-6.65, 3.22, 0]), np.array([6.65, 3.22, 0]), color=BLUE_E, stroke_width=1.0, stroke_opacity=0.45)
    prog_x = -6.65 + 13.3 * (float(ch_idx) / float(total_ch))
    prog_line = Line(np.array([-6.65, 3.22, 0]), np.array([prog_x, 3.22, 0]), color=accent, stroke_width=2.2)
    return VGroup(row, full_line, prog_line)


def make_caption(text: str, color: Any = CHALK) -> VGroup:
    """Clean 3Blue1Brown bottom narrator caption pill strictly below y = -3.15."""
    t = Text(text, font=FONT_ZH, font_size=17, color=color)
    if t.width > 12.6:
        t.scale(12.6 / t.width)
    bg = RoundedRectangle(
        width=min(13.1, t.width + 0.46),
        height=t.height + 0.22,
        corner_radius=0.08,
        fill_color="#040811",
        fill_opacity=0.90,
        stroke_color=BLUE_E,
        stroke_width=1.0,
    ).move_to(t)
    grp = VGroup(bg, t).to_edge(DOWN, buff=0.18)
    grp.set_z_index(20)
    return grp


class Base3B1BChapter(MovingCameraScene):
    """Base chapter scene with persistent NumberPlane and smooth subtitle transitions."""

    def setup_blackboard(self) -> None:
        self.camera.background_color = VOID
        self._init_w = float(self.camera.frame.width)
        self._caption: Optional[VGroup] = None
        self.plane = NumberPlane(
            x_range=(-14, 14, 1),
            y_range=(-8, 8, 1),
            background_line_style={"stroke_color": BLUE_E, "stroke_width": 0.7, "stroke_opacity": 0.20},
            axis_config={"stroke_color": BLUE_E, "stroke_width": 1.0, "stroke_opacity": 0.26},
        )
        self.plane.set_z_index(-10)
        self.add(self.plane)

    def say(self, text: str, color: Any = CHALK, run_time: float = 0.40) -> None:
        new_cap = make_caption(text, color=color)
        if self._caption is None:
            self.play(FadeIn(new_cap, shift=UP * 0.08), run_time=run_time)
        else:
            self.play(FadeOut(self._caption, run_time=0.20), FadeIn(new_cap, shift=UP * 0.06, run_time=run_time))
        self._caption = new_cap

    def clear_caption(self, run_time: float = 0.25) -> None:
        if self._caption is not None:
            self.play(FadeOut(self._caption), run_time=run_time)
            self._caption = None
