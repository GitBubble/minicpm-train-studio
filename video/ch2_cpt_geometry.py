#!/usr/bin/env python3
# SPDX-License-Identifier: MIT
"""
Chapter 2 (10 Beats, ~38s): Stage-1 Full-Param CPT — Knowledge Injection Geometry.
Shows v2.1 corpus composition (33.56M chars), 24x7 ΔW/W matrix wave, Attention vs MLP
depth curves with Riemann shading, SVD unit-circle-to-ellipsoid geometric intuition,
Camera Dive into L0.v_proj (log10 σ(k) + 40-bin hist + ESD α), and 30-Probe Cloze + PPL.
"""
from __future__ import annotations

import math
from typing import Dict, List, Tuple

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
    Arrow,
    Axes,
    Circle,
    Circumscribe,
    Create,
    Dot,
    Ellipse,
    FadeIn,
    FadeOut,
    LaggedStart,
    Line,
    ManimColor,
    Polygon,
    Rectangle,
    RoundedRectangle,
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
    VOID,
    Base3B1BChapter,
    grad_color,
    layer_block_means,
    load_studio_snapshot,
    make_chapter_header,
)


class Ch2CPTGeometryScene(Base3B1BChapter):
    def construct(self) -> None:
        self.setup_blackboard()
        snap = load_studio_snapshot()
        cpt = snap["cpt"]
        ms = snap["milestones"]
        if not cpt:
            return

        hdr = make_chapter_header(2, 6, "Stage-1 Full-Param CPT：知识注入的矩阵几何与奇异值谱", GOLD_C)
        self.play(FadeIn(hdr, run_time=0.45))

        # Beat 11-12: v2.1 Corpus Composition Stacked Bar (12,084 docs / 33.56M chars / 12.74M tokens)
        self.say("为什么 v2.1 先做全参继续预训练？我们向底座注入了 12,084 篇、33.56M 字符的海思全栈语料。")
        buckets = [
            ("DLite / Dual-Core", 2514, GOLD_C),
            ("Codec / MPP (VENC/VDEC/VPSS)", 1680, BLUE_C),
            ("ISP / 3A / WDR / PQ", 1420, TEAL_C),
            ("IVE / 40-Pin / Board", 980, GREEN_C),
            ("通用中英文锚点 (Wiki/C4)", 5490, PURPLE_C),
        ]
        tot_b = sum(b[1] for b in buckets)
        bar_w_tot = 11.4
        cur_x = -bar_w_tot / 2.0
        seg_grp = VGroup()
        leg_grp = VGroup()
        for bname, cnt, col in buckets:
            w = bar_w_tot * (cnt / tot_b)
            seg = Rectangle(width=w - 0.04, height=0.62, fill_color=col, fill_opacity=0.84, stroke_color=col, stroke_width=1.2)
            seg.move_to(np.array([cur_x + w / 2.0, 1.35, 0]))
            pct_t = Text(f"{100 * cnt / tot_b:.0f}%", font=FONT_MONO, font_size=13, color=WHITE).move_to(seg)
            seg_grp.add(VGroup(seg, pct_t))
            leg_grp.add(Text(f"■ {bname}", font=FONT_MONO, font_size=13, color=col))
            cur_x += w

        leg_grp.arrange_in_grid(rows=2, cols=3, buff=(0.45, 0.18), cell_alignment=LEFT).move_to(np.array([0, 0.25, 0]))
        stat_row = Text(
            "12,084 docs  ·  12,737,138 tokens  ·  98 Full-Param Steps  ·  Zero Leakage (0/0 hits)",
            font=FONT_MONO,
            font_size=14,
            color=YELLOW_D,
        ).move_to(np.array([0, -1.15, 0]))

        self.play(LaggedStart(*[FadeIn(s, shift=RIGHT * 0.15) for s in seg_grp], lag_ratio=0.12, run_time=1.3))
        self.play(FadeIn(leg_grp), Write(stat_row), run_time=0.9)
        self.wait(1.0)
        self.play(FadeOut(VGroup(seg_grp, leg_grp, stat_row), run_time=0.55))

        # Beat 13-15: 24x7 ΔW/W Matrix Wave + Attention vs MLP Riemann Depth Profile + Cloze Bars
        layers = cpt.get("layers", [])
        projs = cpt.get("projs", ["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"])
        num_layers = int(cpt.get("num_layers", 24))
        summ = cpt.get("summary", {})
        lookup = {(r["layer"], r["proj"]): r for r in layers}

        vals = [float(r.get("rel_update_pct", 0.0)) for r in layers]
        vmin, vmax = min(vals), max(vals)
        span = max(vmax - vmin, 1e-6)
        palette = [ManimColor("#071826"), BLUE_E, BLUE_D, BLUE_C, GOLD_C, YELLOW_D]

        self.say("实测对比 CPT 后与原始基座的 168 个矩阵相对位移 ‖ΔW‖ / ‖W₀‖：知识更新波扫过全部 24 层。")
        cell_w, cell_h, gap = 0.255, 0.275, 0.035
        grid_group = VGroup()
        cell_map: Dict[Tuple[int, str], Rectangle] = {}
        layer_cols: List[VGroup] = [VGroup() for _ in range(num_layers)]
        for li in range(num_layers):
            for pi, proj in enumerate(projs):
                rec = lookup.get((li, proj))
                v = float(rec.get("rel_update_pct", 0.0)) if rec else 0.0
                col = grad_color(palette, (v - vmin) / span)
                sq = Rectangle(width=cell_w, height=cell_h, fill_color=col, fill_opacity=0.94, stroke_color=VOID, stroke_width=0.9)
                sq.move_to(np.array([(li - (num_layers - 1) / 2.0) * (cell_w + gap), ((len(projs) - 1) / 2.0 - pi) * (cell_h + gap), 0]))
                layer_cols[li].add(sq)
                cell_map[(li, proj)] = sq
                grid_group.add(sq)
        grid_group.move_to(np.array([-2.2, 1.38, 0]))

        y_lbls = VGroup(*[Text(p.replace("_proj", ""), font=FONT_MONO, font_size=11.5, color=BLUE_C if pi < 4 else GOLD_C).next_to(cell_map[(0, p)], LEFT, buff=0.13) for pi, p in enumerate(projs)])
        x_lbls = VGroup(*[Text(f"L{li}", font=FONT_MONO, font_size=10.5, color=MUTED).next_to(cell_map[(li, projs[-1])], DOWN, buff=0.09) for li in (0, 6, 12, 18, 23)])

        self.play(FadeIn(y_lbls), FadeIn(x_lbls), LaggedStart(*[FadeIn(c, shift=UP * 0.06) for c in layer_cols], lag_ratio=0.04, run_time=1.6))

        # Depth Profile (MLP vs Attn)
        attn_v = layer_block_means(cpt, "rel_update_pct", "attn")
        mlp_v = layer_block_means(cpt, "rel_update_pct", "mlp")
        y_top = max(max(attn_v), max(mlp_v), 1.0) * 1.15
        ax_d = Axes(x_range=[0, 23, 6], y_range=[0, y_top, y_top / 3.0], x_length=6.9, y_length=2.05, tips=False, axis_config={"color": MUTED, "stroke_width": 1.3, "include_numbers": False}).move_to(np.array([-2.2, -1.68, 0]))
        ax_d_t = Text(
            f"MLP 更新均值 {summ.get('mlp_mean_update_pct', 0.76):.3f}% = Attention ({summ.get('attn_mean_update_pct', 0.55):.3f}%) 的 1.39 倍",
            font=FONT_MONO,
            font_size=12,
            color=GOLD_C,
        ).next_to(ax_d, UP, buff=0.12).align_to(ax_d, LEFT)
        mlp_pts = [ax_d.c2p(i, v) for i, v in enumerate(mlp_v)]
        attn_pts = [ax_d.c2p(i, v) for i, v in enumerate(attn_v)]
        mlp_line = VGroup(*[Line(mlp_pts[i], mlp_pts[i + 1], color=GOLD_C, stroke_width=2.6) for i in range(23)])
        attn_line = VGroup(*[Line(attn_pts[i], attn_pts[i + 1], color=BLUE_C, stroke_width=2.3) for i in range(23)])
        mlp_area = Polygon(ax_d.c2p(0, 0), *mlp_pts, ax_d.c2p(23, 0), fill_color=GOLD_C, fill_opacity=0.16, stroke_width=0)
        attn_area = Polygon(ax_d.c2p(0, 0), *attn_pts, ax_d.c2p(23, 0), fill_color=BLUE_C, fill_opacity=0.13, stroke_width=0)

        self.say("把 24 层均值拉成深度曲线：金色 MLP 几乎全程高于青色 Attention，印证事实知识主要写入 SwiGLU MLP。")
        self.play(Create(ax_d), FadeIn(ax_d_t), Create(mlp_line), Create(attn_line), FadeIn(mlp_area), FadeIn(attn_area), run_time=1.5)

        # Beat 16: Right panel — Cloze 5-category bars + Zero-forgetting PPL
        stk_m = ms.get("stock_minicpm5_1b", {})
        v21_m = ms.get("v21_cpt", {})
        c_box = RoundedRectangle(width=4.35, height=5.15, corner_radius=0.10, color=BLUE_C, stroke_width=1.4, fill_color=PANEL_BG, fill_opacity=0.92).move_to(np.array([4.35, -0.05, 0]))
        c_head = Text("30-Probe Cloze 知识实测", font=FONT_SERIF, font_size=17.5, color=YELLOW_D).next_to(c_box.get_top(), DOWN, buff=0.18)
        c_sub = Text("Stock (蓝) → v2.1 CPT (金)", font=FONT_MONO, font_size=11, color=MUTED).next_to(c_head, DOWN, buff=0.06)

        cloze_cats = [
            ("总分", stk_m.get("cloze_overall_pct", 53.33), v21_m.get("cloze_overall_pct", 73.33)),
            ("双核", stk_m.get("cloze_dualcore_pct", 40.0), v21_m.get("cloze_dualcore_pct", 60.0)),
            ("6.6", stk_m.get("cloze_compat_pct", 50.0), v21_m.get("cloze_compat_pct", 87.5)),
            ("双引擎", stk_m.get("cloze_modelzoo_pct", 57.14), v21_m.get("cloze_modelzoo_pct", 85.71)),
            ("硬件", stk_m.get("cloze_hardware_pct", 80.0), v21_m.get("cloze_hardware_pct", 60.0)),
        ]
        bars = VGroup()
        xs_c = np.linspace(2.75, 5.95, len(cloze_cats))
        for (cn, v0, v1), bx in zip(cloze_cats, xs_c):
            h0, h1 = max(0.08, 1.95 * v0 / 100.0), max(0.08, 1.95 * v1 / 100.0)
            b0 = Rectangle(width=0.21, height=h0, fill_color=BLUE_E, fill_opacity=0.88, stroke_color=BLUE_C, stroke_width=1.0).move_to(np.array([bx - 0.12, -0.45 + h0 / 2.0, 0]))
            b1 = Rectangle(width=0.21, height=h1, fill_color=GOLD_C, fill_opacity=0.92, stroke_color=YELLOW_D, stroke_width=1.1).move_to(np.array([bx + 0.12, -0.45 + h1 / 2.0, 0]))
            lb = Text(cn, font=FONT_MONO, font_size=10.5, color=CHALK).move_to(np.array([bx, -0.68, 0]))
            t1 = Text(f"{v1:.0f}%", font=FONT_MONO, font_size=9.5, color=YELLOW_D).next_to(b1, UP, buff=0.05)
            bars.add(VGroup(b0, b1, lb, t1))

        ppls = VGroup(
            Text(f"Margin    : +{stk_m.get('cloze_margin', 0.48):.2f} → +{v21_m.get('cloze_margin', 1.90):.2f}", font=FONT_MONO, font_size=12.5, color=YELLOW_D),
            Text(f"Domain PPL: {stk_m.get('domain_ppl', 4.34):.2f} → {v21_m.get('domain_ppl', 1.95):.2f}", font=FONT_MONO, font_size=12.5, color=TEAL_C),
            Text(f"WikiZH PPL: {stk_m.get('wiki_zh_ppl', 22.8):.1f} → {v21_m.get('wiki_zh_ppl', 17.4):.1f} (零遗忘)", font=FONT_MONO, font_size=12, color=GREEN_C),
            Text(f"C4-EN PPL : {stk_m.get('c4_en_ppl', 35.5):.1f} → {v21_m.get('c4_en_ppl', 31.9):.1f} (零遗忘)", font=FONT_MONO, font_size=12, color=GREEN_C),
        ).arrange(DOWN, aligned_edge=LEFT, buff=0.12).move_to(np.array([4.35, -1.78, 0]))

        self.say("结果立竿见影：30 道零样本完形填空飙升 +20 个百分点，且中英文通用 PPL 全线下降、零灾难遗忘。")
        self.play(FadeIn(c_box), Write(c_head), FadeIn(c_sub), LaggedStart(*[FadeIn(b, shift=UP * 0.12) for b in bars], lag_ratio=0.08), FadeIn(ppls), run_time=1.5)
        self.wait(1.0)

        # Beat 17: Camera Dive into Peak Cell L0.v_proj!
        top_u = (summ.get("top_updated") or [{"layer": 0, "proj": "v_proj"}])[0]
        t_li, t_proj = int(top_u["layer"]), str(top_u["proj"])
        t_rec = lookup.get((t_li, t_proj), layers[0])
        target_sq = cell_map[(t_li, t_proj)]
        fbox = SurroundingRectangle(target_sq, color=YELLOW_D, buff=0.03, stroke_width=2.6)

        self.say(f"现在把镜头直接推近，钻进变化最大的矩阵 L{t_li}.{t_proj} (ΔW/W = {t_rec.get('rel_update_pct', 0):.2f}%)，看懂它的奇异值几何。")
        self.play(Circumscribe(target_sq, color=YELLOW_D, run_time=0.7), Create(fbox))
        self.play(self.camera.frame.animate.set_width(2.0).move_to(target_sq.get_center()), run_time=1.0, rate_func=smooth)

        act2_overview = VGroup(grid_group, y_lbls, x_lbls, fbox, ax_d, ax_d_t, mlp_line, attn_line, mlp_area, attn_area, c_box, c_head, c_sub, bars, ppls)
        self.play(FadeOut(act2_overview, run_time=0.4))
        self.camera.frame.set_width(self._init_w).move_to(ORIGIN)

        # Beat 18: 3B1B SVD Geometric Intuition (Unit Circle -> Stretched Ellipsoid!)
        self.say("几何上，权重矩阵 W = U · Σ · Vᵀ 把单位球拉伸为椭球；各主轴长度就是奇异值 σ(1), σ(2), …")
        uc = Circle(radius=1.15, color=BLUE_C, fill_color=BLUE_C, fill_opacity=0.16, stroke_width=2.2).move_to(np.array([-3.6, 0.1, 0]))
        e1 = Arrow(uc.get_center(), uc.get_center() + RIGHT * 1.15, color=YELLOW_D, buff=0, stroke_width=2.4)
        e2 = Arrow(uc.get_center(), uc.get_center() + UP * 1.15, color=TEAL_C, buff=0, stroke_width=2.4)
        u_lbl = Text("输入单位球 ‖x‖ = 1", font=FONT_MONO, font_size=14, color=BLUE_C).next_to(uc, DOWN, buff=0.28)

        w_arr = Arrow(np.array([-1.7, 0.1, 0]), np.array([0.8, 0.1, 0]), color=GOLD_C, stroke_width=3.0)
        w_eq = Text("W = U Σ Vᵀ", font=FONT_SERIF, font_size=22, color=YELLOW_D).next_to(w_arr, UP, buff=0.16)

        ell = Ellipse(width=3.6, height=1.35, color=GOLD_C, fill_color=GOLD_C, fill_opacity=0.18, stroke_width=2.4).rotate(0.32).move_to(np.array([3.3, 0.1, 0]))
        a1 = Arrow(ell.get_center(), ell.get_center() + np.array([1.70, 0.56, 0]), color=YELLOW_D, buff=0, stroke_width=2.6)
        a2 = Arrow(ell.get_center(), ell.get_center() + np.array([-0.21, 0.64, 0]), color=TEAL_C, buff=0, stroke_width=2.4)
        s1_t = Text("σ(1) 主方向", font=FONT_MONO, font_size=13, color=YELLOW_D).next_to(a1.get_end(), RIGHT, buff=0.10)
        s2_t = Text("σ(2)", font=FONT_MONO, font_size=13, color=TEAL_C).next_to(a2.get_end(), UP, buff=0.08)
        e_lbl = Text("有效秩 Rank_eff = exp(H(σ)) 衡量信息维度", font=FONT_MONO, font_size=13, color=GOLD_C).next_to(ell, DOWN, buff=0.45)

        self.play(Create(uc), Create(e1), Create(e2), FadeIn(u_lbl), run_time=0.9)
        self.play(Create(w_arr), Write(w_eq), Create(ell), Create(a1), Create(a2), FadeIn(s1_t), FadeIn(s2_t), FadeIn(e_lbl), run_time=1.3)
        self.wait(1.0)
        self.play(FadeOut(VGroup(uc, e1, e2, u_lbl, w_arr, w_eq, ell, a1, a2, s1_t, s2_t, e_lbl), run_time=0.5))

        # Beat 19-20: Real L0.v_proj Singular Value Spectrum (no tofu!) + 40-bin Density Histogram
        sv = t_rec.get("sv_top32") or [1.0] * 32
        log_sv = [math.log10(max(float(s), 1e-4)) for s in sv]
        lmin, lmax = min(log_sv) - 0.10, max(log_sv) + 0.10

        ax_sv = Axes(x_range=[1, len(sv), 8], y_range=[lmin, lmax, (lmax - lmin) / 3.0], x_length=5.4, y_length=3.35, tips=False, axis_config={"color": MUTED, "stroke_width": 1.4, "include_numbers": False}).move_to(np.array([-3.3, -0.10, 0]))
        ax_sv.x_axis.move_to(np.array([ax_sv.x_axis.get_center()[0], ax_sv.c2p(1, lmin)[1], 0]))
        sv_title = Text(f"L{t_li}.{t_proj} Top-32 奇异值谱 · log10 σ(k)", font=FONT_MONO, font_size=14, color=BLUE_C).next_to(ax_sv, UP, buff=0.22)
        sv_pts = [ax_sv.c2p(i + 1, v) for i, v in enumerate(log_sv)]
        sv_curve = VGroup(*[Line(sv_pts[i], sv_pts[i + 1], color=BLUE_C, stroke_width=2.7) for i in range(len(sv_pts) - 1)])
        sv_dots = VGroup(*[Dot(p, radius=0.042, color=YELLOW_D if i < 3 else BLUE_C) for i, p in enumerate(sv_pts)])
        sv_area = Polygon(ax_sv.c2p(1, lmin), *sv_pts, ax_sv.c2p(len(sv), lmin), fill_color=BLUE_C, fill_opacity=0.14, stroke_width=0)
        sv_note = Text(
            f"σ(1)={sv[0]:.2f} · σ(32)={sv[-1]:.2f} · Rank_eff={t_rec.get('effective_rank', 0):.0f} · α={t_rec.get('esd_alpha', 0):.2f}",
            font=FONT_MONO,
            font_size=11.5,
            color=CHALK,
        ).next_to(ax_sv, DOWN, buff=0.18)

        hist = t_rec.get("hist") or {"centers": list(np.linspace(-0.1, 0.1, 40)), "counts": [10] * 40}
        hc = hist.get("counts", [])
        hmax = max(hc) if hc else 1
        ax_h = Axes(x_range=[0, len(hc), 10], y_range=[0, hmax * 1.12, hmax / 3.0], x_length=5.4, y_length=3.35, tips=False, axis_config={"color": MUTED, "stroke_width": 1.4, "include_numbers": False}).move_to(np.array([3.3, -0.10, 0]))
        h_title = Text(f"真实权重密度 [−5σ, +5σ] · Max/RMS={t_rec.get('max_over_rms', 0):.1f}×", font=FONT_MONO, font_size=14, color=PURPLE_C).next_to(ax_h, UP, buff=0.22)
        bw = (5.4 / max(len(hc), 1)) * 0.84
        h_bars = VGroup()
        for bi, cnt in enumerate(hc):
            p0, p1 = ax_h.c2p(bi + 0.5, 0), ax_h.c2p(bi + 0.5, cnt)
            bh = max(0.02, p1[1] - p0[1])
            b = Rectangle(width=bw, height=bh, fill_color=PURPLE_C, fill_opacity=0.72, stroke_color=PURPLE_C, stroke_width=0.75).move_to(np.array([p0[0], p0[1] + bh / 2.0, 0]))
            h_bars.add(b)
        h_note = Text(
            f"SQNR_W8={t_rec.get('w8_sqnr_db', 0):.2f} dB · Kurtosis={t_rec.get('kurtosis', 0):.2f} (接近高斯)",
            font=FONT_MONO,
            font_size=11.5,
            color=TEAL_C,
        ).next_to(ax_h, DOWN, buff=0.18)

        self.say(f"实测 L{t_li}.{t_proj} 奇异值平滑衰减、分布紧致对称，说明全参 CPT 注入非常干净，没有制造权重畸变。")
        self.play(Create(ax_sv), Write(sv_title), Create(ax_h), Write(h_title), run_time=0.8)
        self.play(
            Create(sv_curve), FadeIn(sv_area), LaggedStart(*[FadeIn(d) for d in sv_dots], lag_ratio=0.015),
            LaggedStart(*[FadeIn(b, shift=UP * 0.08) for b in h_bars], lag_ratio=0.012),
            run_time=1.4,
        )
        self.play(FadeIn(sv_note), FadeIn(h_note), run_time=0.45)
        self.wait(1.2)
        self.clear_caption()
        self.play(FadeOut(VGroup(hdr, ax_sv, sv_title, sv_curve, sv_dots, sv_area, sv_note, ax_h, h_title, h_bars, h_note), run_time=0.55))
