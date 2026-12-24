#!/usr/bin/env python3
# SPDX-License-Identifier: MIT
"""
Chapter 4 (12 Beats, ~42s): Stage-3A Hi3403 Native-S8 Quantization Physics.
Shows per-output-channel symmetric INT8 formula, 24x7 W8 SQNR heatmap, camera dive into
L23.down_proj (52.1x RMS), 64 real histogram-sampled particles with ValueTracker physics
(3.5x -> 52.1x crush + live Effective Bits / SQNR / error vectors), GPTQ-QEP Hessian
column compensation geometry, and V3.1 QAT recovery crossing 96.5% gate to 97.49%.
"""
from __future__ import annotations

import math
from typing import Any, Dict, Tuple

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
    Circle,
    Circumscribe,
    Create,
    DashedLine,
    Dot,
    FadeIn,
    FadeOut,
    LaggedStart,
    Line,
    NumberLine,
    Rectangle,
    RoundedRectangle,
    SurroundingRectangle,
    Text,
    ValueTracker,
    VGroup,
    Write,
    always_redraw,
    interpolate_color,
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
    load_studio_snapshot,
    make_chapter_header,
    sample_weights_from_hist,
)


class Ch4QATPhysicsScene(Base3B1BChapter):
    def construct(self) -> None:
        self.setup_blackboard()
        snap = load_studio_snapshot()
        rep = snap["qat"] or snap["cpt"]
        if not rep:
            return

        hdr = make_chapter_header(4, 6, "Stage-3A 量化物理：Hi3403 Native-S8 与离群点压扁实验", RED_C)
        self.play(FadeIn(hdr, run_time=0.45))

        layers = rep.get("layers", [])
        projs = rep.get("projs", ["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"])
        num_layers = int(rep.get("num_layers", 24))
        lookup = {(r["layer"], r["proj"]): r for r in layers}

        villain = max(layers, key=lambda r: float(r.get("w8_outlier_tax_db", 0.0))) if layers else {
            "layer": 23, "proj": "down_proj", "max_over_rms": 52.1, "w8_sqnr_db": 37.59, "w8_outlier_tax_db": 3.30
        }
        v_li, v_proj = int(villain["layer"]), str(villain["proj"])
        v_mor = float(villain.get("max_over_rms", 52.1))
        v_sqnr = float(villain.get("w8_sqnr_db", 37.59))
        v_tax = float(villain.get("w8_outlier_tax_db", 3.30))

        # Beat 31-32: Hi3403 DPICO Cube Per-Channel Symmetric INT8 Formula
        self.say("要把 2GB BF16 权重塞进海思 DPICO Cube 硬件，每一行权重都要按对称逐通道公式映射到整数 [-127, +127]。")
        f_box = RoundedRectangle(width=10.6, height=2.55, corner_radius=0.12, color=BLUE_C, fill_color=PANEL_BG, fill_opacity=0.94, stroke_width=1.8).shift(UP * 0.25)
        f_lines = VGroup(
            Text("Per-Output-Channel Symmetric INT8 (DPICO Cube W8A16)", font=FONT_SERIF, font_size=19, color=YELLOW_D),
            Text("s_c  =  max( |W_c| ) / 127", font=FONT_MONO, font_size=21, color=BLUE_C),
            Text("Q_c  =  clip( round( W_c / s_c ), −127, +127 )  ·  s_c", font=FONT_MONO, font_size=20, color=TEAL_C),
            Text("致命弱点: s_c 被单行最大值 max|W_c| 唯一绑架——1 颗离群点即可拖垮整行 4095 个正常权重！", font=FONT_MONO, font_size=13, color=RED_C),
        ).arrange(DOWN, buff=0.24).move_to(f_box)
        self.play(FadeIn(f_box), LaggedStart(*[Write(l) for l in f_lines], lag_ratio=0.25, run_time=1.8))
        self.wait(1.0)
        self.play(FadeOut(VGroup(f_box, f_lines), run_time=0.5))

        # Beat 33-34: 24x7 W8 SQNR Heatmap -> Camera Dive directly into L23.down_proj!
        self.say(f"扫描全网 168 层 W8 SQNR：最脆弱的两处正是 L15.v_proj (37.27 dB) 与 L{v_li}.{v_proj} ({v_mor:.1f}× 离群峰)。")
        sqnrs = [float(r.get("w8_sqnr_db", 40.0)) for r in layers]
        smin, smax = min(sqnrs), max(sqnrs)
        sspan = max(smax - smin, 1e-6)
        pal_sqnr = [RED_C, GOLD_C, YELLOW_D, TEAL_C, BLUE_C]

        cell_w, cell_h, gap = 0.33, 0.40, 0.042
        hm = VGroup()
        cmap: Dict[Tuple[int, str], Rectangle] = {}
        for li in range(num_layers):
            for pi, proj in enumerate(projs):
                rec = lookup.get((li, proj))
                v = float(rec.get("w8_sqnr_db", 40.0)) if rec else 40.0
                col = grad_color(pal_sqnr, (v - smin) / sspan)
                sq = Rectangle(width=cell_w, height=cell_h, fill_color=col, fill_opacity=0.92, stroke_color=VOID, stroke_width=0.9)
                sq.move_to(np.array([(li - (num_layers - 1) / 2.0) * (cell_w + gap), ((len(projs) - 1) / 2.0 - pi) * (cell_h + gap) + 0.05, 0]))
                cmap[(li, proj)] = sq
                hm.add(sq)

        yl = VGroup(*[Text(p.replace("_proj", ""), font=FONT_MONO, font_size=12.5, color=CHALK).next_to(cmap[(0, p)], LEFT, buff=0.16) for p in projs])
        xl = VGroup(*[Text(f"L{li}", font=FONT_MONO, font_size=11.5, color=MUTED).next_to(cmap[(li, projs[-1])], DOWN, buff=0.12) for li in (0, 6, 12, 15, 19, 23)])

        v_sq = cmap[(v_li, v_proj)]
        v_ring = SurroundingRectangle(v_sq, color=RED_C, buff=0.04, stroke_width=3.2)
        l15_sq = cmap.get((15, "v_proj"))
        l15_ring = SurroundingRectangle(l15_sq, color=YELLOW_D, buff=0.03, stroke_width=2.2) if l15_sq else VGroup()
        v_note = Text(
            f"焦点刺头: L{v_li}.{v_proj} (Max/RMS={v_mor:.1f}×, SQNR={v_sqnr:.2f} dB, Outlier Tax=+{v_tax:.2f} dB)",
            font=FONT_MONO,
            font_size=14,
            color=RED_C,
        ).next_to(hm, DOWN, buff=0.45)

        self.play(FadeIn(hm, run_time=0.9), FadeIn(yl), FadeIn(xl))
        self.play(Circumscribe(v_sq, color=RED_C, run_time=0.8), Create(v_ring), Create(l15_ring), Write(v_note, run_time=0.7))

        # Camera zooms INTO L23.down_proj!
        self.play(self.camera.frame.animate.set_width(1.9).move_to(v_sq.get_center()), run_time=1.0, rate_func=smooth)
        self.play(FadeOut(VGroup(hm, yl, xl, v_ring, l15_ring, v_note), run_time=0.35))
        self.camera.frame.set_width(self._init_w).move_to(ORIGIN)

        # Beat 35-38: 64 Real Histogram-Sampled Particles + ValueTracker Physics
        self.say("现在亲眼观察物理过程：随着 1 颗红点离群值从 3.5× 飙升到 52.1×，64 颗真实主体权重被硬生生压碎！")
        axis = NumberLine(x_range=[-127, 127, 16], length=11.4, color=CHALK, include_numbers=False).shift(UP * 0.15)
        tick_lbls = VGroup(*[
            Text(f"{v:+d}" if v != 0 else "0", font=FONT_MONO, font_size=13.5, color=MUTED).next_to(axis.n2p(v), DOWN, buff=0.42)
            for v in (-127, -64, -32, 0, 32, 64, 127)
        ])

        mor_tracker = ValueTracker(3.5)
        real_w_rms = sample_weights_from_hist(villain, n=64)
        rng = np.random.default_rng(7)
        y_jit = rng.uniform(-0.25, 0.25, size=len(real_w_rms))

        particles = VGroup(*[Dot(radius=0.052, color=BLUE_C, fill_opacity=0.88) for _ in real_w_rms])
        err_idx = np.linspace(4, len(real_w_rms) - 5, 16, dtype=int)
        err_lines = VGroup(*[Line(ORIGIN, ORIGIN, color=YELLOW_D, stroke_width=2.0) for _ in err_idx])
        outlier_dot = Dot(radius=0.13, color=RED_C)
        outlier_halo = Circle(radius=0.25, color=RED_C, stroke_width=2.2)

        def _update_physics(_mob: Any = None) -> None:
            m = max(float(mor_tracker.get_value()), 3.5)
            blend = min(1.0, max(0.0, (m - 3.5) / 18.0))
            for dot, wv, dy in zip(particles, real_w_rms, y_jit):
                c_exact = 127.0 * (wv / m)
                c_quant = float(np.clip(np.rint(c_exact), -127.0, 127.0))
                c_vis = (1.0 - blend) * c_exact + blend * c_quant
                p = axis.n2p(c_vis)
                dot.move_to(np.array([p[0], p[1] + dy * (1.0 - 0.35 * blend), 0]))
                dot.set_color(interpolate_color(BLUE_C, YELLOW_D, blend * 0.55))

            for line, idx in zip(err_lines, err_idx):
                c_exact = 127.0 * (real_w_rms[idx] / m)
                c_quant = float(np.clip(np.rint(c_exact), -127.0, 127.0))
                rel_q_err = abs(c_exact - c_quant) / max(127.0 * 3.0 / m, 1.0)
                h_err = min(1.10, rel_q_err * 3.1)
                p = axis.n2p(c_quant)
                line.put_start_and_end_on(
                    np.array([p[0], axis.n2p(0)[1] + 0.32, 0]),
                    np.array([p[0], axis.n2p(0)[1] + 0.32 + max(0.02, h_err), 0]),
                )

            o_coord = 127.0 * min(1.0, (m / 3.5 - 1.0) / 0.25 + 0.85) if m > 3.55 else 108.0
            op = axis.n2p(min(127.0, o_coord))
            outlier_dot.move_to(op)
            outlier_halo.move_to(op)
            outlier_dot.set_opacity(min(1.0, max(0.25, (m - 3.5) / 6.0)))
            outlier_halo.set_opacity(min(1.0, max(0.0, (m - 3.5) / 6.0)))

        _update_physics()
        particles.add_updater(_update_physics)

        # Quantized-cache Telemetry HUD: keeps 60fps smooth vector particles while avoiding
        # 360x redundant Pango SVG rebuilds per animation!
        hud_cache: Dict[str, Any] = {"key": None, "mob": None}

        def _build_hud() -> VGroup:
            m_raw = max(float(mor_tracker.get_value()), 3.5)
            # Snap display key every ~1.5x (or 0.25x near bottom) -> ~25 crisp updates across full sweep!
            m_key = round(m_raw, 1) if m_raw < 6.0 else round(m_raw * 0.5) * 2.0
            if hud_cache["key"] == m_key and hud_cache["mob"] is not None:
                return hud_cache["mob"]
            m = m_raw
            eff_levels = max(1, round(127.0 * 3.0 / m))
            eff_bits = math.log2(max(2.0 * eff_levels, 2.0))
            wasted = max(0.0, (1.0 - 3.0 / m) * 100.0)
            frac = min(1.0, max(0.0, math.log(m / 3.5) / math.log(max(v_mor / 3.5, 1.01))))
            live_sqnr = (v_sqnr + v_tax) - frac * v_tax
            col_m = RED_C if m > 18 else (GOLD_C if m > 8 else TEAL_C)
            items = VGroup(
                Text(f"Outlier={m:4.1f}× RMS", font=FONT_MONO, font_size=17, color=col_m),
                Text(f"主体 [−{eff_levels:3d},+{eff_levels:3d}]", font=FONT_MONO, font_size=17, color=BLUE_C),
                Text(f"有效={eff_bits:4.2f} bit", font=FONT_MONO, font_size=17, color=YELLOW_D if eff_bits < 5.5 else TEAL_C),
                Text(f"SQNR={live_sqnr:5.2f} dB", font=FONT_MONO, font_size=17, color=TEAL_C if live_sqnr > 40 else RED_C),
            ).arrange(RIGHT, buff=0.45).move_to(np.array([0, 2.38, 0]))
            sub = Text(f"INT8 动态范围浪费: {wasted:4.1f}%  |  上方黄针 = 单粒子截断误差 |w − Q(w)|", font=FONT_MONO, font_size=12.5, color=MUTED).next_to(items, DOWN, buff=0.14)
            grp = VGroup(items, sub)
            hud_cache["key"] = m_key
            hud_cache["mob"] = grp
            return grp

        hud = always_redraw(_build_hud)

        gauge_bg = RoundedRectangle(width=9.2, height=0.52, corner_radius=0.09, color=BLUE_E, fill_color=PANEL_BG, fill_opacity=0.95, stroke_width=1.4).move_to(np.array([0, -2.02, 0]))
        gate_x = gauge_bg.get_left()[0] + 9.2 * ((96.5 - 88.0) / 12.0)
        gate_line = DashedLine(np.array([gate_x, -2.35, 0]), np.array([gate_x, -1.68, 0]), color=GREEN_C, stroke_width=2.2)
        gate_txt = Text("门禁 96.5%", font=FONT_MONO, font_size=11.5, color=GREEN_C).next_to(gate_line, DOWN, buff=0.05)

        real_s8 = float((rep.get("summary") or {}).get("native_s8_top1_pct") or 97.487)
        s8_tracker = ValueTracker(real_s8)

        gauge_lbl_cache: Dict[str, Any] = {"key": None, "lbl": None}

        def _build_gauge_fill() -> VGroup:
            pct = float(s8_tracker.get_value())
            frac = max(0.03, min(1.0, (pct - 88.0) / 12.0))
            w = 9.04 * frac
            col = TEAL_C if pct >= 96.5 else RED_C
            bar = RoundedRectangle(width=w, height=0.38, corner_radius=0.06, fill_color=col, fill_opacity=0.80, stroke_width=0)
            bar.align_to(gauge_bg, LEFT).shift(RIGHT * 0.08)
            bar.set_y(gauge_bg.get_y())
            pkey = round(pct * 2.0) / 2.0
            if abs(pct - real_s8) < 0.05:
                pkey = round(real_s8, 2)
            if gauge_lbl_cache["key"] != pkey or gauge_lbl_cache["lbl"] is None:
                gauge_lbl_cache["key"] = pkey
                gauge_lbl_cache["lbl"] = Text(f"Hi3403 Native-S8 Top-1 Parity: {pct:.2f}%", font=FONT_MONO, font_size=14.5, color=WHITE).move_to(gauge_bg)
            return VGroup(bar, gauge_lbl_cache["lbl"].copy())

        gauge_fill = always_redraw(_build_gauge_fill)

        self.play(
            Create(axis), FadeIn(tick_lbls), FadeIn(particles), FadeIn(err_lines),
            FadeIn(outlier_dot), FadeIn(outlier_halo), FadeIn(hud),
            FadeIn(gauge_bg), Create(gate_line), FadeIn(gate_txt), FadeIn(gauge_fill),
            run_time=0.95,
        )

        # Crush from 3.5x -> 52.1x!
        self.play(mor_tracker.animate.set_value(v_mor), s8_tracker.animate.set_value(91.4), run_time=3.3, rate_func=smooth)
        self.say("惨烈代价：原本 8-bit 精度暴跌成 3.8 bit，94.2% 刻度被浪费，Native-S8 一致性直接跌破 96.5% 红线！")
        self.wait(1.0)

        # Beat 39-40: Brief GPTQ-QEP Hessian Compensation overlay explaining the rescue!
        self.say("如何反杀？Stage-3A 用 GPTQ-QEP Hessian 误差补偿 + 硬件精确 V3.1 KL-QAT + LM-Head 凸优化。")
        gptq_pill = RoundedRectangle(width=10.2, height=0.72, corner_radius=0.08, color=TEAL_C, fill_color="#071D1A", fill_opacity=0.95, stroke_width=1.6).move_to(np.array([0, -1.12, 0]))
        gptq_txt = Text(
            "GPTQ-QEP: 量化第 j 列产生误差 δ_j → 反向补偿剩余列 ΔW_{:,j:} = −δ_j · H⁻¹_{j,j:} / H⁻¹_{j,j}  保持 X·W 不变",
            font=FONT_MONO,
            font_size=12,
            color=TEAL_C,
        ).move_to(gptq_pill)
        self.play(FadeIn(gptq_pill, shift=UP * 0.1), Write(gptq_txt, run_time=0.9))

        # Beat 41-42: Recovery animation — particles expand smoothly & Native-S8 gauge crosses 96.5% -> 97.49%!
        self.play(mor_tracker.animate.set_value(3.5), s8_tracker.animate.set_value(real_s8), run_time=2.8, rate_func=smooth)
        self.say(f"最终实测：Native-S8 Top-1 达 {real_s8:.2f}% (KL=0.0058, cos=0.9986)，强势跨过 96.5% 上板门禁！")
        self.play(Circumscribe(gauge_bg, color=TEAL_C, run_time=0.85))
        self.wait(1.2)

        particles.clear_updaters()
        self.clear_caption()
        self.play(
            FadeOut(VGroup(hdr, axis, tick_lbls, particles, err_lines, outlier_dot, outlier_halo, hud, gauge_bg, gate_line, gate_txt, gauge_fill, gptq_pill, gptq_txt), run_time=0.6)
        )
