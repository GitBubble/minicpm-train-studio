#!/usr/bin/env python3
# SPDX-License-Identifier: MIT
"""
Chapter 3 (10 Beats, ~36s): Stage-2 KL-Anchored LoRA SFT & Ep2.6 Forensic Autopsy.
Visualizes low-rank LoRA matrix geometry W' = W0 + (α/r) B A (44.83M / 1125M = 4%),
dual-path KL-Anchor tug-of-war (kl=0 new skills vs kl=1 anchor pull λ_KL=0.08),
real 24-layer perturbation comparison (Ep2.5b vs Ep2.6 HOLD vs v2.1 CPT), and
Gate A Code-25 (36% -> 12%) collapse autopsy.
"""
from __future__ import annotations

from typing import List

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
    Axes,
    Circumscribe,
    Create,
    Dot,
    FadeIn,
    FadeOut,
    Indicate,
    LaggedStart,
    Line,
    Rectangle,
    RoundedRectangle,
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
    layer_block_means,
    load_studio_snapshot,
    make_chapter_header,
)


class Ch3SFTLoRAScene(Base3B1BChapter):
    def construct(self) -> None:
        self.setup_blackboard()
        snap = load_studio_snapshot()
        cpt = snap["cpt"]
        sft_25b = snap["sft_25b"]
        sft_26 = snap["sft_26"]
        ms = snap["milestones"]

        hdr = make_chapter_header(3, 6, "Stage-2 KL-Anchored LoRA SFT：低秩几何与 Ep2.6 失败复盘", TEAL_C)
        self.play(FadeIn(hdr, run_time=0.45))

        # Beat 21-23: Low-Rank Factorization Geometry W' = W0 + (α/r) · B · A
        self.say("进入 Stage-2 SFT：冻结全参 CPT 底座 W₀，仅在 168 个线性层挂载秩 r=64 的低秩旁路 B·A。")
        w0 = Rectangle(width=2.3, height=2.3, fill_color=BLUE_E, fill_opacity=0.65, stroke_color=BLUE_C, stroke_width=2.0).move_to(np.array([-4.05, 0.35, 0]))
        w0_t = VGroup(Text("W₀ (Frozen)", font=FONT_SERIF, font_size=17, color=WHITE), Text("1536 × 4096", font=FONT_MONO, font_size=12, color=BLUE_C)).arrange(DOWN, buff=0.08).move_to(w0)

        plus = Text("+", font=FONT_SERIF, font_size=34, color=CHALK).move_to(np.array([-2.30, 0.35, 0]))
        scale_t = Text("(α/r = 2.0)", font=FONT_MONO, font_size=15, color=YELLOW_D).move_to(np.array([-1.05, 0.35, 0]))

        mat_b = Rectangle(width=0.52, height=2.3, fill_color=GOLD_C, fill_opacity=0.78, stroke_color=YELLOW_D, stroke_width=1.8).move_to(np.array([0.45, 0.35, 0]))
        b_lbl = VGroup(Text("B", font=FONT_SERIF, font_size=18, color="#000000"), Text("1536×64", font=FONT_MONO, font_size=10.5, color=GOLD_C).next_to(mat_b, DOWN, buff=0.14))
        b_lbl[0].move_to(mat_b)

        mul = Text("×", font=FONT_SERIF, font_size=26, color=CHALK).move_to(np.array([1.22, 0.35, 0]))

        mat_a = Rectangle(width=2.3, height=0.52, fill_color=TEAL_C, fill_opacity=0.78, stroke_color=TEAL_C, stroke_width=1.8).move_to(np.array([2.90, 0.35, 0]))
        a_lbl = VGroup(Text("A (64 × 4096)", font=FONT_MONO, font_size=12.5, color="#000000").move_to(mat_a))

        eq_s = Text("= W'", font=FONT_SERIF, font_size=26, color=TEAL_C).move_to(np.array([4.85, 0.35, 0]))
        param_stat = Text(
            "Trainable FP32: 44.83M / 1,125.46M (3.98%)  ·  合并后零推理开销 (cos = 1.000000)",
            font=FONT_MONO,
            font_size=14,
            color=YELLOW_D,
        ).move_to(np.array([0, -1.65, 0]))

        self.play(FadeIn(w0), Write(w0_t), FadeIn(plus), Write(scale_t), run_time=0.9)
        self.play(FadeIn(mat_b, shift=UP * 0.15), FadeIn(b_lbl), FadeIn(mul), FadeIn(mat_a, shift=RIGHT * 0.15), FadeIn(a_lbl), FadeIn(eq_s), run_time=1.1)
        self.play(Write(param_stat, run_time=0.8))
        self.wait(0.8)
        self.play(FadeOut(VGroup(w0, w0_t, plus, scale_t, mat_b, b_lbl, mul, mat_a, a_lbl, eq_s, param_stat), run_time=0.55))

        # Beat 24-26: Dual-Path KL-Anchor Tug-of-War Mechanics (Zero-Extra-VRAM Teacher Toggle!)
        self.say("核心技巧：零额外显存教师切换——关闭 LoRA 即得 CPT 教师 P_CPT，用双路损失精准防遗忘。")

        student_box = RoundedRectangle(width=4.8, height=1.2, corner_radius=0.10, color=TEAL_C, fill_color=PANEL_BG, fill_opacity=0.95, stroke_width=2.0).move_to(np.array([0, 1.85, 0]))
        st_txt = VGroup(
            Text("Student (LoRA ON)", font=FONT_SERIF, font_size=18, color=TEAL_C),
            Text("10,741 SFT Conversations · eff_batch=32", font=FONT_MONO, font_size=11, color=MUTED),
        ).arrange(DOWN, buff=0.06).move_to(student_box)

        # Left branch: kl_weight = 0.0 (New Skills)
        left_box = RoundedRectangle(width=5.2, height=2.3, corner_radius=0.10, color=GOLD_C, fill_color="#17120A", fill_opacity=0.92, stroke_width=1.8).move_to(np.array([-3.3, -0.75, 0]))
        lt_txt = VGroup(
            Text("新能力桶 (kl_weight = 0.0 · 1,987 条)", font=FONT_MONO, font_size=13.5, color=GOLD_C),
            Text("• AIFLY 助手身份 + Hi3403 编程 (DPICO/DLite/IVE/ISP)", font=FONT_MONO, font_size=11, color=CHALK),
            Text("• 15-Tool board_docs 路由 (正负样本 0 误触发)", font=FONT_MONO, font_size=11, color=CHALK),
            Text("Loss = L_CE  (跳过教师前向，自由吸收新技能)", font=FONT_MONO, font_size=12, color=YELLOW_D),
        ).arrange(DOWN, aligned_edge=LEFT, buff=0.15).move_to(left_box)

        # Right branch: kl_weight = 1.0 (Anchor Replay)
        right_box = RoundedRectangle(width=5.2, height=2.3, corner_radius=0.10, color=BLUE_C, fill_color="#071320", fill_opacity=0.92, stroke_width=1.8).move_to(np.array([3.3, -0.75, 0]))
        rt_txt = VGroup(
            Text("老能力锚点桶 (kl_weight = 1.0 · 8,379 条)", font=FONT_MONO, font_size=13.5, color=BLUE_C),
            Text("• 通用对话 / 代码 / 14-Tool / 4K-16K 长上下文", font=FONT_MONO, font_size=11, color=CHALK),
            Text("• set_lora_enabled(False) 零显存获得 P_CPT", font=FONT_MONO, font_size=11, color=CHALK),
            Text("Loss = L_CE + 0.08 · D_KL(P_CPT ‖ P_SFT)", font=FONT_MONO, font_size=12, color=TEAL_C),
        ).arrange(DOWN, aligned_edge=LEFT, buff=0.15).move_to(right_box)

        arr_l = Arrow(student_box.get_bottom() + LEFT * 0.9, left_box.get_top(), color=GOLD_C, stroke_width=2.4)
        arr_r = Arrow(student_box.get_bottom() + RIGHT * 0.9, right_box.get_top(), color=BLUE_C, stroke_width=2.4)

        self.play(FadeIn(student_box), Write(st_txt), run_time=0.7)
        self.play(Create(arr_l), FadeIn(left_box, shift=UP * 0.12), FadeIn(lt_txt), Create(arr_r), FadeIn(right_box, shift=UP * 0.12), FadeIn(rt_txt), run_time=1.3)
        self.wait(1.3)
        self.play(FadeOut(VGroup(student_box, st_txt, arr_l, left_box, lt_txt, arr_r, right_box, rt_txt), run_time=0.55))

        # Beat 27-30: Forensic Autopsy — Real 24-Layer Curves + Gate A Code-25 Collapse
        self.say("历史血泪教训：v1 底座没学过 DLite，强行用 Ep2.6 LoRA 补课，虽然 board_docs 达标，但 Code-25 暴跌至 12%。")

        c_25b = layer_block_means(sft_25b, "rel_update_pct")
        c_26 = layer_block_means(sft_26, "rel_update_pct")
        c_cpt = layer_block_means(cpt, "rel_update_pct")
        ym = max(max(c_25b), max(c_26), max(c_cpt), 1.0) * 1.12

        ax = Axes(x_range=[0, 23, 6], y_range=[0, ym, ym / 4.0], x_length=6.2, y_length=3.9, tips=False, axis_config={"color": MUTED, "stroke_width": 1.3, "include_numbers": False}).move_to(np.array([-3.0, -0.15, 0]))
        ax_t = Text("实测 24 层权重位移对比 ‖ΔW‖ / ‖W₀‖ (%)", font=FONT_MONO, font_size=13.5, color=BLUE_C).next_to(ax, UP, buff=0.18)
        xt = VGroup(*[Text(f"L{i}", font=FONT_MONO, font_size=10.5, color=MUTED).next_to(ax.c2p(i, 0), DOWN, buff=0.10) for i in (0, 6, 12, 18, 23)])

        def _curve(vals: List[float], col: object) -> VGroup:
            pts = [ax.c2p(i, v) for i, v in enumerate(vals)]
            return VGroup(*[Line(pts[i], pts[i + 1], color=col, stroke_width=2.5) for i in range(len(pts) - 1)])

        l25, l26, lcpt = _curve(c_25b, TEAL_C), _curve(c_26, RED_C), _curve(c_cpt, GOLD_C)
        leg = VGroup(
            Text("━━ v1 Ep2.5b (线上基线 75.3%)", font=FONT_MONO, font_size=11.5, color=TEAL_C),
            Text("━━ v1 Ep2.6 (HOLD 补课 68.0%)", font=FONT_MONO, font_size=11.5, color=RED_C),
            Text("━━ v2.1 Full-Param CPT", font=FONT_MONO, font_size=11.5, color=GOLD_C),
        ).arrange(DOWN, aligned_edge=LEFT, buff=0.08).move_to(np.array([-1.35, 1.10, 0]))

        # Right: Gate A Collapse Bars
        m25 = ms.get("v1_ep25b_final", {})
        m26 = ms.get("v1_ep26_hold", {})
        g_box = RoundedRectangle(width=5.15, height=4.65, corner_radius=0.10, color=RED_C, stroke_width=1.4, fill_color=PANEL_BG, fill_opacity=0.92).move_to(np.array([3.6, -0.15, 0]))
        g_h = Text("Gate A (97-Case) 退化实录", font=FONT_SERIF, font_size=18, color=WHITE).next_to(g_box.get_top(), DOWN, buff=0.20)
        suites = [
            ("Overall", m25.get("overall_97", 75.26), m26.get("overall_97", 68.04)),
            ("Chat", m25.get("chat_30", 100.0), m26.get("chat_30", 96.67)),
            ("Agent", m25.get("agent_30", 76.67), m26.get("agent_30", 76.67)),
            ("Code-25", m25.get("code_25", 36.0), m26.get("code_25", 12.0)),
            ("LongCtx", m25.get("longctx_12", 91.67), m26.get("longctx_12", 91.67)),
        ]
        gbars = VGroup()
        code_grp = None
        xs_g = np.linspace(1.75, 5.45, len(suites))
        for (sn, v25, v26), gx in zip(suites, xs_g):
            h25, h26 = max(0.08, 2.15 * v25 / 100.0), max(0.08, 2.15 * v26 / 100.0)
            r25 = Rectangle(width=0.24, height=h25, fill_color=TEAL_C, fill_opacity=0.88, stroke_color=TEAL_C, stroke_width=1.0).move_to(np.array([gx - 0.14, -1.35 + h25 / 2.0, 0]))
            r26 = Rectangle(width=0.24, height=h26, fill_color=RED_C, fill_opacity=0.90, stroke_color=RED_C, stroke_width=1.0).move_to(np.array([gx + 0.14, -1.35 + h26 / 2.0, 0]))
            sl = Text(sn, font=FONT_MONO, font_size=10.5, color=YELLOW_D if sn == "Code-25" else CHALK).move_to(np.array([gx, -1.58, 0]))
            t26 = Text(f"{v26:.0f}%", font=FONT_MONO, font_size=9.5, color=RED_C if v26 < v25 else CHALK).next_to(r26, UP, buff=0.05)
            grp = VGroup(r25, r26, sl, t26)
            if sn == "Code-25":
                code_grp = grp
            gbars.add(grp)

        v21_live = Text("v2.1 实测 (Step 240): new_ce=0.1505 · kl=0.3397 (完美收敛)", font=FONT_MONO, font_size=11.2, color=TEAL_C).next_to(g_box.get_bottom(), UP, buff=0.22)

        self.play(
            Create(ax), Write(ax_t), FadeIn(xt), Create(l25), Create(l26), Create(lcpt), FadeIn(leg),
            FadeIn(g_box), Write(g_h), LaggedStart(*[FadeIn(b, shift=UP * 0.12) for b in gbars], lag_ratio=0.09),
            run_time=1.7,
        )
        if code_grp is not None:
            self.play(Circumscribe(code_grp, color=RED_C, run_time=0.85), Indicate(code_grp, color=YELLOW_D, scale_factor=1.12))
        self.say("这就是 v2.1 的黄金法则：先全参 CPT 夯实底座，再用无冲突 KL-SFT 对齐——实测 240 步 new_ce 已降至 0.15。")
        self.play(FadeIn(v21_live, shift=UP * 0.08), run_time=0.6)
        self.wait(1.3)
        self.clear_caption()
        self.play(FadeOut(VGroup(hdr, ax, ax_t, xt, l25, l26, lcpt, leg, g_box, g_h, gbars, v21_live), run_time=0.55))
