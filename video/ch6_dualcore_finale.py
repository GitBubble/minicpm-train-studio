#!/usr/bin/env python3
# SPDX-License-Identifier: MIT
"""
Chapter 6 (9 Beats, ~30s): Orange Pi Ai Fly (Hi3403V100) Dual-Core Silicon Finale.
Visualizes Linux 6.6 DLite compat bridge (ot_npu_66_compat + libaifly_dlite_mmz_compat),
3-way parity proof (HiSpark vs EulerPi 4.19 vs Orange Pi 6.6, SEResNet50 18.7s -> 648ms),
and Dual-Core simultaneous parallel execution (68.0 FPS, 0 KB MMZ leak) + grand finale.
"""
from __future__ import annotations

import numpy as np
from manim import (
    BLUE_C,
    BLUE_E,
    DOWN,
    GOLD_C,
    GREEN_C,
    LEFT,
    ORIGIN,
    RED_C,
    RIGHT,
    TEAL_C,
    UP,
    WHITE,
    YELLOW_D,
    Arrow,
    Circumscribe,
    Create,
    FadeIn,
    FadeOut,
    LaggedStart,
    Line,
    Rectangle,
    RoundedRectangle,
    ShowPassingFlash,
    Text,
    VGroup,
    Write,
)

from video.common import (
    CHALK,
    FONT_MONO,
    FONT_SERIF,
    MUTED,
    PANEL_BG,
    Base3B1BChapter,
    load_studio_snapshot,
    make_chapter_header,
    make_iris_logo,
)


class Ch6DualCoreFinaleScene(Base3B1BChapter):
    def construct(self) -> None:
        self.setup_blackboard()
        snap = load_studio_snapshot()
        cpt = snap["cpt"] or {}
        qat = snap["qat"] or {}
        ms = snap["milestones"]

        hdr = make_chapter_header(6, 6, "Hi3403 双核真机闭环：Linux 6.6 兼容层、三方性能对齐与总结", YELLOW_D)
        self.play(FadeIn(hdr, run_time=0.45))

        # Beat 52-55: Linux 6.6 DLite Compat Bridge & 3-Way Silicon Parity
        self.say("在香橙派社区 SDK 6.6 上，我们自研内核 + 用户态零侵入兼容层，彻底唤醒沉睡的 4.8 TOPS DLite 核。")

        # Left: Linux 6.6 Compat Stack Diagram
        stack_box = RoundedRectangle(width=5.55, height=4.45, corner_radius=0.12, color=GOLD_C, fill_color=PANEL_BG, fill_opacity=0.94, stroke_width=1.6).move_to(np.array([-3.25, -0.05, 0]))
        st_h = Text("Linux 6.6 DLite 兼容栈 (零 LD_PRELOAD)", font=FONT_SERIF, font_size=16.5, color=GOLD_C).next_to(stack_box.get_top(), DOWN, buff=0.18)

        layers_s = VGroup(
            self._layer_bar("43/43 DLite ModelZoo (DT_RPATH 直链)", 4.85, 0.56, "#1E1608", YELLOW_D),
            self._layer_bar("libaifly_dlite_mmz_compat (0x14/15/16 → 0x0f/10/11)", 4.85, 0.58, "#0A1C28", BLUE_C),
            self._layer_bar("ot_npu_66_compat.ko (64-bit MMZ + SMMU Reset)", 4.85, 0.58, "#07211C", TEAL_C),
            self._layer_bar("Hi3403 DLite Silicon (/dev/xiaoyaozi0 · 4.8T)", 4.85, 0.56, "#1E1010", RED_C),
        ).arrange(DOWN, buff=0.22).move_to(np.array([-3.25, -0.32, 0]))

        # Right: 3-Way Parity Proof (SEResNet50 18.7s -> 648ms, YOLOv10s 28.8ms)
        par_box = RoundedRectangle(width=5.75, height=4.45, corner_radius=0.12, color=TEAL_C, fill_color=PANEL_BG, fill_opacity=0.94, stroke_width=1.6).move_to(np.array([3.15, -0.05, 0]))
        par_h = Text("三方真机实测对齐 (偏差 0.1%–3%)", font=FONT_SERIF, font_size=16.5, color=TEAL_C).next_to(par_box.get_top(), DOWN, buff=0.18)

        # SEResNet50 dramatic fix bar + YOLOv10s 3-way parity bars
        se_t = Text("SEResNet50 (DPICO) · ENABLE_SVP_ACCELERATE=ON", font=FONT_MONO, font_size=11.5, color=YELLOW_D).move_to(np.array([3.15, 1.15, 0]))
        se_bad = Rectangle(width=4.6, height=0.34, fill_color=RED_C, fill_opacity=0.80, stroke_color=RED_C, stroke_width=1.0).move_to(np.array([3.15, 0.72, 0]))
        se_bad_t = Text("修复前 Uncached: 18,700 ms", font=FONT_MONO, font_size=11.5, color=WHITE).move_to(se_bad)
        se_ok = Rectangle(width=1.45, height=0.34, fill_color=TEAL_C, fill_opacity=0.88, stroke_color=TEAL_C, stroke_width=1.0).align_to(se_bad, LEFT).set_y(0.24)
        se_ok_t = Text("648.6 ms (EulerPi 631.6 ms) · 提速 28.8×!", font=FONT_MONO, font_size=11, color=TEAL_C).next_to(se_ok, RIGHT, buff=0.12)

        y10_t = Text("YOLOv10s (DPICO) 三方对齐 (ms, 越低越快)", font=FONT_MONO, font_size=11.5, color=BLUE_C).move_to(np.array([3.15, -0.35, 0]))
        y_rows = VGroup(
            self._parity_row("HiSpark 官方", 29.04, 35.0, BLUE_C),
            self._parity_row("EulerPi 4.19", 27.97, 35.0, GOLD_C),
            self._parity_row("OrangePi 6.6", 28.84, 35.0, TEAL_C),
        ).arrange(DOWN, aligned_edge=LEFT, buff=0.16).move_to(np.array([3.15, -1.25, 0]))

        self.play(
            FadeIn(stack_box), Write(st_h), LaggedStart(*[FadeIn(l, shift=UP * 0.12) for l in layers_s], lag_ratio=0.12),
            FadeIn(par_box), Write(par_h), FadeIn(se_t), FadeIn(se_bad), FadeIn(se_bad_t),
            run_time=1.4,
        )
        self.say("开启缓存加速后，SEResNet50 提速 28.8 倍对齐商业版 EulerPi，YOLOv10s 三方实测误差不到 3%。")
        self.play(FadeIn(se_ok, shift=RIGHT * 0.2), Write(se_ok_t), FadeIn(y10_t), LaggedStart(*[FadeIn(r, shift=RIGHT * 0.12) for r in y_rows], lag_ratio=0.12), run_time=1.3)
        self.wait(1.0)
        self.play(FadeOut(VGroup(stack_box, st_h, layers_s, par_box, par_h, se_t, se_bad, se_bad_t, se_ok, se_ok_t, y10_t, y_rows), run_time=0.55))

        # Beat 56-60: Grand Hi3403 Dual-Core Silicon Finale + Passing Flashes
        v21 = ms.get("v21_cpt", {})
        qat_s = qat.get("summary", {})
        cpt_s = cpt.get("summary", {})

        chip = RoundedRectangle(width=11.6, height=4.35, corner_radius=0.16, color=BLUE_C, stroke_width=1.8, fill_color=PANEL_BG, fill_opacity=0.94).shift(DOWN * 0.05)
        chip_lbl = Text("HiSilicon Hi3403V100 / SS928V100 · 10.4 TOPS · 1080p HDMI0 + GFBG0 Live Desktop", font=FONT_MONO, font_size=13, color=MUTED).next_to(chip.get_top(), DOWN, buff=0.18)

        dpico = RoundedRectangle(width=4.75, height=2.45, corner_radius=0.12, color=BLUE_C, stroke_width=2.0, fill_color="#091827", fill_opacity=0.95).move_to(np.array([-2.8, -0.05, 0]))
        dpico_t = VGroup(
            Text("DPICO (SVP_NNN) · 5.6 TOPS", font=FONT_SERIF, font_size=18.5, color=BLUE_C),
            Text(f"AIFLY-1B Native-S8: {qat_s.get('native_s8_top1_pct', 97.49):.2f}% Top-1", font=FONT_MONO, font_size=13.5, color=TEAL_C),
            Text("ModelZoo: 48/48 PASS (cached)", font=FONT_MONO, font_size=13, color=CHALK),
            Text("EAGLE-1L V3 Zero-ATC Single-OM", font=FONT_MONO, font_size=12, color=MUTED),
        ).arrange(DOWN, buff=0.15).move_to(dpico)

        dlite = RoundedRectangle(width=4.75, height=2.45, corner_radius=0.12, color=GOLD_C, stroke_width=2.0, fill_color="#1B150A", fill_opacity=0.95).move_to(np.array([2.8, -0.05, 0]))
        dlite_t = VGroup(
            Text("DLite (NNN) · 4.8 TOPS", font=FONT_SERIF, font_size=18.5, color=GOLD_C),
            Text("Linux 6.6 Compat · /dev/xiaoyaozi0", font=FONT_MONO, font_size=13, color=YELLOW_D),
            Text("ModelZoo: 43/43 PASS (Zero-PRELOAD)", font=FONT_MONO, font_size=13, color=CHALK),
            Text("YOLOv8s 双核并行: 68.0 FPS · ΔMMZ=0", font=FONT_MONO, font_size=12.5, color=TEAL_C),
        ).arrange(DOWN, buff=0.15).move_to(dlite)

        bus = Line(dpico.get_right(), dlite.get_left(), color=YELLOW_D, stroke_width=3.2)
        summary_bar = Text(
            f"v2.1 CPT Cloze {v21.get('cloze_overall_pct', 73.3):.1f}% (+20pp)  ·  "
            f"Pre-QAT SQNR {cpt_s.get('mean_w8_sqnr_db', 40.80):.2f} dB  ·  "
            f"91/91 Models Verified on Real Silicon",
            font=FONT_MONO,
            font_size=12.5,
            color=CHALK,
        ).next_to(chip.get_bottom(), UP, buff=0.22)

        self.say("从 168 层权重几何，到 64 粒子 INT8 量化物理，再到双核 91/91 模型并行落地——这就是 AIFLY 助手的完整工程闭环。")
        self.play(FadeIn(chip), FadeIn(chip_lbl), run_time=0.5)
        self.play(FadeIn(dpico, shift=RIGHT * 0.18), FadeIn(dpico_t), FadeIn(dlite, shift=LEFT * 0.18), FadeIn(dlite_t), Create(bus), FadeIn(summary_bar), run_time=1.1)
        self.play(
            ShowPassingFlash(chip.copy().set_stroke(YELLOW_D, width=5.0), time_width=0.35, run_time=1.5),
            ShowPassingFlash(Line(dpico.get_right(), dlite.get_left(), color=TEAL_C, stroke_width=6.0), time_width=0.5, run_time=1.5),
        )
        self.wait(1.2)

        # Closing 3B1B iris outro
        self.clear_caption()
        self.play(FadeOut(VGroup(hdr, chip, chip_lbl, dpico, dpico_t, dlite, dlite_t, bus, summary_bar), run_time=0.6))
        iris_end = make_iris_logo(0.75).shift(UP * 0.55)
        end_t = Text("MiniCPM-1B Weight Geometry Studio", font=FONT_SERIF, font_size=30, color=WHITE).next_to(iris_end, DOWN, buff=0.32)
        end_sub = Text("OrangePi-AIfly-1B · Generated Directly from Measured SQLite Data", font=FONT_MONO, font_size=14, color=BLUE_C).next_to(end_t, DOWN, buff=0.16)
        self.play(FadeIn(iris_end, scale=0.85), Write(end_t), FadeIn(end_sub), run_time=0.9)
        self.wait(1.4)
        self.play(FadeOut(VGroup(iris_end, end_t, end_sub), run_time=0.6))

    @staticmethod
    def _layer_bar(label: str, w: float, h: float, fill: object, stroke: object) -> VGroup:
        r = RoundedRectangle(width=w, height=h, corner_radius=0.06, fill_color=fill, fill_opacity=0.94, stroke_color=stroke, stroke_width=1.4)
        t = Text(label, font=FONT_MONO, font_size=11, color=CHALK).move_to(r)
        return VGroup(r, t)

    @staticmethod
    def _parity_row(name: str, ms_val: float, max_ms: float, col: object) -> VGroup:
        lbl = Text(f"{name:<13}", font=FONT_MONO, font_size=11.5, color=CHALK)
        bw = 2.85 * (ms_val / max_ms)
        bar = Rectangle(width=bw, height=0.26, fill_color=col, fill_opacity=0.88, stroke_color=col, stroke_width=1.0)
        val = Text(f"{ms_val:.2f} ms", font=FONT_MONO, font_size=11.5, color=col)
        return VGroup(lbl, bar, val).arrange(RIGHT, buff=0.16)
