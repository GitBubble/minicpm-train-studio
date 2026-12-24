#!/usr/bin/env python3
# SPDX-License-Identifier: MIT
"""
Chapter 5 (9 Beats, ~33s): Stage-3B Zero-ATC Binary OM Patching + EAGLE-1L V3 Speculative Decoding.
Explains how Zero-ATC locates 168 Cube descriptors + 0xc13e000 LM-Head directly inside
the open-source v0.3.0 structural donor OM, and animates autoregressive 1-token vs
EAGLE-1L 5-token draft + single-pass DPICO Batch-8 parallel verification (~3x speedup).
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
    PURPLE_C,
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
    Indicate,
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
    make_chapter_header,
)


class Ch5ZeroATCEagleScene(Base3B1BChapter):
    def construct(self) -> None:
        self.setup_blackboard()
        hdr = make_chapter_header(5, 6, "Stage-3B 工程黑科技：Zero-ATC 单 OM 直写 & EAGLE-1L 投机解码", PURPLE_C)
        self.play(FadeIn(hdr, run_time=0.45))

        # Beat 43-46: Zero-ATC Structural Donor Binary Container Patching
        self.say("传统海思 ATC 编译大模型动辄耗时数小时且难复现；我们直接实现纯 Python Zero-ATC 原地重打包。")

        # Left: Our QAT INT8 Weights
        qat_box = RoundedRectangle(width=3.2, height=3.1, corner_radius=0.10, color=TEAL_C, fill_color="#071917", fill_opacity=0.92, stroke_width=1.8).move_to(np.array([-4.4, 0.15, 0]))
        qat_t = VGroup(
            Text("V3.1 QAT 权重", font=FONT_SERIF, font_size=18, color=TEAL_C),
            Text("• 168 × W8 Cube Tensor", font=FONT_MONO, font_size=11.5, color=CHALK),
            Text("• 24 × S8 KV Scales", font=FONT_MONO, font_size=11.5, color=CHALK),
            Text("• Convex LM-Head B8", font=FONT_MONO, font_size=11.5, color=CHALK),
            Text("• Zero ATC Binary Needed", font=FONT_MONO, font_size=11, color=YELLOW_D),
        ).arrange(DOWN, aligned_edge=LEFT, buff=0.18).move_to(qat_box)

        # Center: Donor OM Binary Layout (693.9 MB Unified P-D Paged16K S8 V3)
        om_box = RoundedRectangle(width=5.4, height=3.6, corner_radius=0.10, color=BLUE_C, fill_color=PANEL_BG, fill_opacity=0.94, stroke_width=1.8).move_to(np.array([0.85, 0.15, 0]))
        om_h = Text("LiteLM-M V3 Donor OM (693.9 MB)", font=FONT_MONO, font_size=13.5, color=BLUE_C).next_to(om_box.get_top(), DOWN, buff=0.16)

        segs = VGroup(
            self._seg_bar("Header & Graph ISA (P-D Unified Paged16K)", 4.8, 0.44, BLUE_E, BLUE_C),
            self._seg_bar("168/168 2×-Shared Cube Descriptors  [PATCH]", 4.8, 0.62, "#231B0B", GOLD_C),
            self._seg_bar("S8 KV Scale Table & RoPE LUT  [PATCH]", 4.8, 0.48, "#0B221E", TEAL_C),
            self._seg_bar("LM-Head 0xc13e000 Flat B8 OM  [PATCH]", 4.8, 0.52, "#1E1228", PURPLE_C),
        ).arrange(DOWN, buff=0.14).move_to(np.array([0.85, -0.08, 0]))

        # Right: SHA256 Verified Deploy Bundle
        out_box = RoundedRectangle(width=2.45, height=2.6, corner_radius=0.10, color=YELLOW_D, fill_color="#1A1508", fill_opacity=0.92, stroke_width=1.8).move_to(np.array([5.35, 0.15, 0]))
        out_t = VGroup(
            Text("成品 OM", font=FONT_SERIF, font_size=18, color=YELLOW_D),
            Text("0-bit 图偏差", font=FONT_MONO, font_size=12, color=TEAL_C),
            Text("SHA-256 锁定", font=FONT_MONO, font_size=12, color=CHALK),
            Text("数秒编译完成", font=FONT_MONO, font_size=12, color=GOLD_C),
        ).arrange(DOWN, buff=0.18).move_to(out_box)

        a1 = Arrow(qat_box.get_right(), om_box.get_left(), color=TEAL_C, buff=0.08, stroke_width=2.4)
        a2 = Arrow(om_box.get_right(), out_box.get_left(), color=YELLOW_D, buff=0.08, stroke_width=2.4)

        self.play(FadeIn(qat_box), FadeIn(qat_t), FadeIn(om_box), Write(om_h), LaggedStart(*[FadeIn(s, shift=RIGHT * 0.12) for s in segs], lag_ratio=0.12), run_time=1.3)
        self.say("编译器直接扫描开源 v0.3.0 模板二进制，精准定位全部 168 组 Cube 描述符与 0xc13e000 头地址并原地替换权重。")
        self.play(Create(a1), ShowPassingFlash(Line(qat_box.get_right(), om_box.get_left(), color=YELLOW_D, stroke_width=5.0), run_time=0.9))
        self.play(Indicate(segs[1], color=YELLOW_D), Indicate(segs[2], color=TEAL_C), Indicate(segs[3], color=PURPLE_C), run_time=1.0)
        self.play(Create(a2), FadeIn(out_box, shift=RIGHT * 0.12), FadeIn(out_t), run_time=0.8)
        self.wait(0.8)
        self.play(FadeOut(VGroup(qat_box, qat_t, om_box, om_h, segs, out_box, out_t, a1, a2), run_time=0.55))

        # Beat 47-51: Autoregressive Bottleneck vs EAGLE-1L V3 Speculative Decoding!
        self.say("推理提速的关键：传统自回归每次全网前向只吐 1 个 Token，显存带宽吃紧、算力利用率低。")

        # Top row: Autoregressive (1 step = 1 token)
        ar_lbl = Text("传统自回归 Decode (4 次 24-Layer 前向 = 仅 4 Tokens)", font=FONT_MONO, font_size=13.5, color=MUTED).move_to(np.array([-2.2, 2.25, 0]))
        ar_toks = VGroup()
        for i, w in enumerate(["Hi3403", "双核", "NPU", "共10.4T"]):
            bx = RoundedRectangle(width=1.45, height=0.58, corner_radius=0.06, color=BLUE_E, fill_color=PANEL_BG, fill_opacity=0.92, stroke_width=1.4)
            bx.move_to(np.array([-4.4 + i * 2.55, 1.55, 0]))
            tx = Text(w, font=FONT_MONO, font_size=13, color=CHALK).move_to(bx)
            ar_toks.add(VGroup(bx, tx))
        ar_arrows = VGroup(*[Arrow(ar_toks[i].get_right(), ar_toks[i + 1].get_left(), color=MUTED, buff=0.08, stroke_width=1.6) for i in range(3)])
        ar_pass_lbls = VGroup(*[Text("24L", font=FONT_MONO, font_size=10.5, color=RED_C).next_to(ar_arrows[i], UP, buff=0.04) for i in range(3)])

        self.play(FadeIn(ar_lbl), LaggedStart(*[FadeIn(t) for t in ar_toks], lag_ratio=0.22), Create(ar_arrows), FadeIn(ar_pass_lbls), run_time=1.3)

        # Bottom half: EAGLE-1L V3 Draft + Single-Pass Batch-8 Parallel Verify!
        self.say("EAGLE-1L V3 投机解码：仅用 1 层轻量化草稿头 + 30K 词表极速猜出 5 个 Token，再让 DPICO B=8 一次并行验完！")
        eg_lbl = Text("EAGLE-1L V3 投机解码 (1 层草稿 × 5 + 1 次 B=8 主干验证 = 一次吐出 4 Tokens!)", font=FONT_MONO, font_size=13.5, color=TEAL_C).move_to(np.array([0, 0.35, 0]))

        draft_box = RoundedRectangle(width=2.3, height=1.55, corner_radius=0.10, color=PURPLE_C, fill_color="#1A1026", fill_opacity=0.94, stroke_width=1.8).move_to(np.array([-4.85, -1.05, 0]))
        draft_t = VGroup(
            Text("EAGLE-1L", font=FONT_SERIF, font_size=17, color=PURPLE_C),
            Text("18.6 MB OM", font=FONT_MONO, font_size=11.5, color=CHALK),
            Text("30,720 词表 W4", font=FONT_MONO, font_size=11, color=MUTED),
        ).arrange(DOWN, buff=0.10).move_to(draft_box)

        draft_toks = VGroup()
        words = [("Hi3403", True), ("双核", True), ("NPU", True), ("共10.4T", True), ("单核?", False)]
        for i, (w, ok) in enumerate(words):
            r = RoundedRectangle(width=1.22, height=0.58, corner_radius=0.06, color=GOLD_C, fill_color="#1A1508", fill_opacity=0.94, stroke_width=1.5)
            r.move_to(np.array([-2.35 + i * 1.42, -0.60, 0]))
            t = Text(w, font=FONT_MONO, font_size=12, color=YELLOW_D).move_to(r)
            draft_toks.add(VGroup(r, t))

        verify_box = RoundedRectangle(width=6.9, height=0.72, corner_radius=0.08, color=TEAL_C, fill_color="#07221E", fill_opacity=0.94, stroke_width=1.8).move_to(np.array([0.48, -1.75, 0]))
        verify_t = Text("DPICO Cube Batch=8 单次并行验证 (100% 数学无损等价原分布)", font=FONT_MONO, font_size=13, color=TEAL_C).move_to(verify_box)

        self.play(FadeIn(eg_lbl), FadeIn(draft_box), FadeIn(draft_t), run_time=0.7)
        self.play(LaggedStart(*[FadeIn(d, shift=RIGHT * 0.15) for d in draft_toks], lag_ratio=0.10, run_time=1.0))
        self.play(FadeIn(verify_box, shift=UP * 0.1), Write(verify_t, run_time=0.7))

        # Mark accepted (green check) vs rejected (red cross)
        marks = VGroup()
        for i, (w, ok) in enumerate(words):
            col = GREEN_C if ok else RED_C
            sym = "✓" if ok else "✗"
            mk = Text(sym, font=FONT_MONO, font_size=18, color=col).next_to(draft_toks[i], DOWN, buff=0.08)
            marks.add(mk)
            draft_toks[i][0].set_stroke(col, width=2.2)

        speed_badge = Text("实测单步平均接受 τ ≈ 3–4 tokens → 端侧生成速度 ~3× 飞跃！", font=FONT_MONO, font_size=13.5, color=YELLOW_D).move_to(np.array([0.48, -2.55, 0]))
        self.play(LaggedStart(*[FadeIn(m, scale=1.5) for m in marks], lag_ratio=0.08), Write(speed_badge), run_time=1.1)
        self.play(Circumscribe(verify_box, color=YELLOW_D, run_time=0.75))
        self.wait(1.0)

        self.clear_caption()
        self.play(FadeOut(VGroup(hdr, ar_lbl, ar_toks, ar_arrows, ar_pass_lbls, eg_lbl, draft_box, draft_t, draft_toks, verify_box, verify_t, marks, speed_badge), run_time=0.55))

    @staticmethod
    def _seg_bar(label: str, w: float, h: float, fill: object, stroke: object) -> VGroup:
        r = RoundedRectangle(width=w, height=h, corner_radius=0.05, fill_color=fill, fill_opacity=0.92, stroke_color=stroke, stroke_width=1.4)
        t = Text(label, font=FONT_MONO, font_size=11.5, color=CHALK).move_to(r)
        return VGroup(r, t)
