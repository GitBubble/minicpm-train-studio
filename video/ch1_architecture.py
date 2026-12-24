#!/usr/bin/env python3
# SPDX-License-Identifier: MIT
"""
Chapter 1 (10 Beats, ~32s): Inside MiniCPM5-1B — From 7 Linear Matrices to 24 Layers.
Explains Attention(Q, K, V, O), SwiGLU MLP (gate ⊙ up -> down), why 24x7 = 168 matrices
govern all knowledge & quantization behavior, and pulses real signals across the residual bus.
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
    RIGHT,
    TEAL_C,
    UP,
    WHITE,
    YELLOW_D,
    Arrow,
    Create,
    FadeIn,
    FadeOut,
    Indicate,
    LaggedStart,
    Line,
    Rectangle,
    RoundedRectangle,
    ShowPassingFlash,
    SurroundingRectangle,
    Text,
    VGroup,
    Write,
    smooth,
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
    make_iris_logo,
)


class Ch1ArchitectureScene(Base3B1BChapter):
    def construct(self) -> None:
        self.setup_blackboard()
        snap = load_studio_snapshot()
        cpt = snap["cpt"]

        # Beat 1: Opening Title + 3B1B Iris
        iris = make_iris_logo(0.95).shift(UP * 1.15)
        t_main = Text("MiniCPM-1B · AIFLY 助手", font=FONT_SERIF, font_size=46, color=WHITE).next_to(iris, DOWN, buff=0.38)
        t_sub = Text(
            "从矩阵几何到 Hi3403 双核硅片：全流程 168 层深度可视化解剖",
            font=FONT_SERIF,
            font_size=21,
            color=BLUE_C,
        ).next_to(t_main, DOWN, buff=0.22)
        t_tag = Text("6 Chapters · 60 Beats · 100% Real Measured Data from SQLite", font=FONT_MONO, font_size=14, color=GOLD_C).next_to(t_sub, DOWN, buff=0.20)

        self.play(FadeIn(iris, scale=0.85), run_time=0.9)
        self.play(Write(t_main, run_time=0.9), FadeIn(t_sub, shift=UP * 0.12, run_time=0.7))
        self.play(FadeIn(t_tag, run_time=0.5))
        self.say("在这部 6 章节长片里，我们钻进 1B 参数的大脑内部，看清知识如何写入、对齐并压缩进海思 Hi3403 芯片。")
        self.wait(1.4)
        self.play(FadeOut(VGroup(iris, t_main, t_sub, t_tag), run_time=0.6))

        # Beat 2: Chapter 1 Banner & Token Embedding Entry
        hdr = make_chapter_header(1, 6, "MiniCPM5-1B 内部解剖：单层 7 矩阵与 24 层残差流", BLUE_C)
        self.play(FadeIn(hdr, run_time=0.5))
        self.say("首先，一个输入 Token 经由 122K 词表嵌入为 1536 维向量 x，送入第 0 层 Transformer。")

        tok_box = RoundedRectangle(width=2.1, height=0.85, corner_radius=0.08, color=BLUE_C, fill_color=PANEL_BG, fill_opacity=0.92, stroke_width=1.8).move_to(np.array([-5.15, 0.25, 0]))
        tok_txt = VGroup(
            Text("Token Vector x", font=FONT_SERIF, font_size=15, color=WHITE),
            Text("x ∈ R^(1536)", font=FONT_MONO, font_size=11.5, color=BLUE_C),
        ).arrange(DOWN, buff=0.06).move_to(tok_box)
        self.play(FadeIn(tok_box), Write(tok_txt), run_time=0.8)

        # Beat 3: Single Transformer Block Anatomy — Left half: Self-Attention (q, k, v, o)
        attn_frame = RoundedRectangle(width=4.35, height=3.65, corner_radius=0.12, color=BLUE_C, fill_color="#071320", fill_opacity=0.90, stroke_width=1.8).move_to(np.array([-1.25, 0.25, 0]))
        attn_h = Text("Self-Attention (4 Matrices)", font=FONT_SERIF, font_size=16, color=BLUE_C).next_to(attn_frame.get_top(), DOWN, buff=0.16)

        def _mat_pill(name: str, dim: str, col: object) -> VGroup:
            r = RoundedRectangle(width=1.65, height=0.62, corner_radius=0.06, color=col, fill_color=PANEL_BG, fill_opacity=0.95, stroke_width=1.4)
            tx = VGroup(
                Text(name, font=FONT_MONO, font_size=13, color=col),
                Text(dim, font=FONT_MONO, font_size=9.5, color=MUTED),
            ).arrange(DOWN, buff=0.03).move_to(r)
            return VGroup(r, tx)

        wq = _mat_pill("W_q", "1536×1536", BLUE_C)
        wk = _mat_pill("W_k", "GQA KV", BLUE_C)
        wv = _mat_pill("W_v", "GQA KV", TEAL_C)
        qkv = VGroup(wq, wk, wv).arrange(DOWN, buff=0.14).move_to(np.array([-2.30, 0.05, 0]))
        wo = _mat_pill("W_o", "1536×1536", BLUE_C).move_to(np.array([-0.10, 0.05, 0]))
        attn_eq = Text("Attn(Q,K,V) = softmax(Q·Kᵀ/√d)·V · W_o", font=FONT_MONO, font_size=10.5, color=CHALK).next_to(attn_frame.get_bottom(), UP, buff=0.16)

        a_in = Arrow(tok_box.get_right(), attn_frame.get_left(), color=CHALK, buff=0.08, stroke_width=2.0)
        a_qkv_o = Arrow(qkv.get_right(), wo.get_left(), color=BLUE_C, buff=0.12, stroke_width=1.8)

        self.say("上半场 Self-Attention 用 4 个投影矩阵 (q, k, v, o) 在上下文 Token 之间路由信息与工具语义。")
        self.play(Create(a_in), FadeIn(attn_frame), Write(attn_h), run_time=0.7)
        self.play(LaggedStart(*[FadeIn(m, shift=RIGHT * 0.12) for m in (wq, wk, wv)], lag_ratio=0.12), Create(a_qkv_o), FadeIn(wo), FadeIn(attn_eq), run_time=1.2)
        self.wait(0.8)

        # Beat 4: Right half: SwiGLU MLP (gate, up, down)
        mlp_frame = RoundedRectangle(width=4.65, height=3.65, corner_radius=0.12, color=GOLD_C, fill_color="#17120A", fill_opacity=0.90, stroke_width=1.8).move_to(np.array([3.95, 0.25, 0]))
        mlp_h = Text("SwiGLU MLP (3 Matrices)", font=FONT_SERIF, font_size=16, color=GOLD_C).next_to(mlp_frame.get_top(), DOWN, buff=0.16)

        wgate = _mat_pill("W_gate", "1536→4096", GOLD_C)
        wup = _mat_pill("W_up", "1536→4096", GOLD_C)
        gu = VGroup(wgate, wup).arrange(DOWN, buff=0.35).move_to(np.array([2.70, 0.15, 0]))
        hadamard = Text("⊙", font=FONT_SERIF, font_size=26, color=YELLOW_D).move_to(np.array([3.95, 0.15, 0]))
        wdown = _mat_pill("W_down", "4096→1536", YELLOW_D).move_to(np.array([5.22, 0.15, 0]))
        mlp_eq = Text("MLP(x) = (SiLU(x·W_gate) ⊙ x·W_up) · W_down", font=FONT_MONO, font_size=10.2, color=CHALK).next_to(mlp_frame.get_bottom(), UP, buff=0.16)

        a_mid = Arrow(attn_frame.get_right(), mlp_frame.get_left(), color=YELLOW_D, buff=0.08, stroke_width=2.2)
        a_g = Arrow(wgate.get_right(), hadamard.get_left(), color=GOLD_C, buff=0.08, stroke_width=1.6)
        a_u = Arrow(wup.get_right(), hadamard.get_left(), color=GOLD_C, buff=0.08, stroke_width=1.6)
        a_d = Arrow(hadamard.get_right(), wdown.get_left(), color=YELLOW_D, buff=0.08, stroke_width=1.8)

        # Residual skip arc above both blocks
        res_top = VGroup(
            Line(np.array([-3.75, 0.25, 0]), np.array([-3.75, 2.48, 0]), color=TEAL_C, stroke_width=1.6),
            Line(np.array([-3.75, 2.48, 0]), np.array([6.45, 2.48, 0]), color=TEAL_C, stroke_width=1.6),
            Arrow(np.array([6.45, 2.48, 0]), np.array([6.45, 0.65, 0]), color=TEAL_C, buff=0.0, stroke_width=1.6),
        )
        res_lbl = Text("Residual Stream  x + Attn(x) + MLP(x)", font=FONT_MONO, font_size=12, color=TEAL_C).move_to(np.array([1.35, 2.68, 0]))

        self.say("下半场 SwiGLU MLP 把维度升至 4096 做非线性门控，再经 W_down 压回 1536——事实性知识主要储存在这里。")
        self.play(Create(a_mid), FadeIn(mlp_frame), Write(mlp_h), run_time=0.65)
        self.play(FadeIn(gu), Create(a_g), Create(a_u), FadeIn(hadamard), Create(a_d), FadeIn(wdown), FadeIn(mlp_eq), run_time=1.15)
        self.play(Create(res_top), FadeIn(res_lbl), run_time=0.8)

        # Beat 5: Highlight W_down & W_v (foreshadowing!)
        self.say("记住这 7 个核心矩阵：单层 7 个 × 24 层 = 168 个线性矩阵，它们决定了全部知识、能力与 INT8 量化命运。")
        self.play(Indicate(wdown, color=YELLOW_D, scale_factor=1.14), Indicate(wv, color=TEAL_C, scale_factor=1.14), run_time=1.0)
        self.wait(0.8)

        # Beat 6: Zoom out / Collapse single block into the full 24-layer residual stream!
        single_grp = VGroup(
            tok_box, tok_txt, a_in, attn_frame, attn_h, qkv, a_qkv_o, wo, attn_eq,
            a_mid, mlp_frame, mlp_h, gu, a_g, a_u, hadamard, a_d, wdown, mlp_eq, res_top, res_lbl,
        )
        self.say("将这样的 Transformer Block 堆叠 24 层，我们就得到了完整的 MiniCPM5-1B 信息流。")
        self.play(FadeOut(single_grp, scale=0.6, run_time=0.75))

        # Beat 7-9: Full 24-layer Residual Stream colored by REAL CPT activity
        y0 = 0.05
        e_box = RoundedRectangle(width=1.25, height=1.7, corner_radius=0.08, color=BLUE_C, fill_color=PANEL_BG, fill_opacity=0.94, stroke_width=1.8).move_to(np.array([-5.85, y0, 0]))
        e_txt = VGroup(Text("Embed", font=FONT_SERIF, font_size=16, color=WHITE), Text("122K×1536", font=FONT_MONO, font_size=10, color=MUTED)).arrange(DOWN, buff=0.08).move_to(e_box)

        h_box = RoundedRectangle(width=1.25, height=1.7, corner_radius=0.08, color=GOLD_C, fill_color=PANEL_BG, fill_opacity=0.94, stroke_width=1.8).move_to(np.array([5.85, y0, 0]))
        h_txt = VGroup(Text("LM Head", font=FONT_SERIF, font_size=16, color=YELLOW_D), Text("122K×1536", font=FONT_MONO, font_size=10, color=MUTED)).arrange(DOWN, buff=0.08).move_to(h_box)

        bus = Line(e_box.get_right(), h_box.get_left(), color=BLUE_E, stroke_width=2.4)
        means = layer_block_means(cpt, "rel_update_pct")
        mmax = max(means) if means else 1.0
        cols24 = VGroup()
        xs = np.linspace(-4.72, 4.72, 24)
        for i, x in enumerate(xs):
            inten = 0.30 + 0.70 * (means[i] / max(mmax, 1e-6))
            a_r = Rectangle(width=0.28, height=0.72, fill_color=BLUE_C, fill_opacity=inten * 0.78, stroke_color=BLUE_C, stroke_width=0.9).move_to(np.array([x, y0 + 0.48, 0]))
            m_r = Rectangle(width=0.28, height=0.72, fill_color=GOLD_C, fill_opacity=inten * 0.85, stroke_color=GOLD_C, stroke_width=0.9).move_to(np.array([x, y0 - 0.48, 0]))
            l_id = Text(str(i), font=FONT_MONO, font_size=9.5, color=MUTED).move_to(np.array([x, y0 - 1.05, 0]))
            cols24.add(VGroup(a_r, m_r, l_id))

        leg_top = Text("▲ 24 × Self-Attention (96 Matrices)", font=FONT_MONO, font_size=13, color=BLUE_C).move_to(np.array([0, y0 + 1.28, 0]))
        leg_bot = Text("▼ 24 × SwiGLU MLP (72 Matrices)  ·  Total = 168 Core Linear Layers", font=FONT_MONO, font_size=13, color=GOLD_C).move_to(np.array([0, y0 - 1.48, 0]))

        self.play(
            FadeIn(e_box), FadeIn(e_txt), FadeIn(h_box), FadeIn(h_txt), Create(bus),
            LaggedStart(*[FadeIn(c, shift=UP * 0.14) for c in cols24], lag_ratio=0.035, run_time=1.5),
            FadeIn(leg_top), FadeIn(leg_bot),
        )

        # Beat 10: Dual passing signal flashes + transition out
        self.say("每一次前向推理，信息流都沿残差总线高速穿过这 168 个矩阵；下一章，看全参 CPT 如何重塑它们。")
        self.play(ShowPassingFlash(Line(e_box.get_right(), h_box.get_left(), color=YELLOW_D, stroke_width=5.5), time_width=0.35, run_time=1.3))
        self.play(ShowPassingFlash(Line(e_box.get_right(), h_box.get_left(), color=TEAL_C, stroke_width=4.5), time_width=0.35, run_time=1.1))
        self.wait(0.6)
        self.clear_caption()
        self.play(FadeOut(VGroup(hdr, e_box, e_txt, h_box, h_txt, bus, cols24, leg_top, leg_bot), run_time=0.55))
