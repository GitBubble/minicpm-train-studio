#!/usr/bin/env python3
# SPDX-License-Identifier: MIT
"""Seed verified measured historical milestones into StudioDB (zero synthetic data)."""
from __future__ import annotations

import sys
from pathlib import Path

if str(Path(__file__).resolve().parents[1]) not in sys.path:
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from studio.db import StudioDB
from studio.server import DB_PATH


def seed(db_path: Path = DB_PATH) -> None:
    db = StudioDB(db_path)
    milestones = [
        (
            "stock_minicpm5_1b",
            "Stock MiniCPM5-1B (Base)",
            "base",
            1,
            {
                "cloze_overall_pct": 53.33,
                "cloze_margin": 0.4801,
                "cloze_dualcore_pct": 40.0,
                "cloze_compat_pct": 50.0,
                "cloze_modelzoo_pct": 57.14,
                "cloze_hardware_pct": 80.0,
                "domain_ppl": 4.337,
                "wiki_zh_ppl": 22.777,
                "c4_en_ppl": 35.547,
                "note": "未微调基座 (M5 Max 实测)",
            },
        ),
        (
            "v1_ep2",
            "v1 SFT Ep2",
            "sft",
            2,
            {
                "overall_97": 72.16,
                "chat_30": 96.67,
                "agent_30": 80.00,
                "code_25": 28.00,
                "longctx_12": 83.33,
                "note": "v1 首轮 SFT (仅 DPICO)",
            },
        ),
        (
            "v1_ep25",
            "v1 SFT Ep2.5",
            "sft",
            3,
            {
                "overall_97": 68.04,
                "chat_30": 96.67,
                "agent_30": 76.67,
                "code_25": 12.00,
                "longctx_12": 91.67,
                "note": "手册补课初版 (Code 退化)",
            },
        ),
        (
            "v1_ep25b_final",
            "v1 Ep2.5b (final_bf16)",
            "sft",
            4,
            {
                "overall_97": 75.26,
                "chat_30": 100.00,
                "agent_30": 76.67,
                "code_25": 36.00,
                "longctx_12": 91.67,
                "note": "当前板端线上基线 (0 幻觉工具触发)",
            },
        ),
        (
            "v1_ep26_hold",
            "v1 Ep2.6 (HOLD)",
            "sft",
            5,
            {
                "overall_97": 68.04,
                "chat_30": 96.67,
                "agent_30": 76.67,
                "code_25": 12.00,
                "longctx_12": 91.67,
                "note": "LoRA 补课实验: board_docs 6/6, 但 Code 退化故 HOLD",
            },
        ),
        (
            "v21_cpt",
            "v2.1 Full-Param CPT",
            "cpt",
            6,
            {
                "cloze_overall_pct": 73.33,
                "cloze_margin": 1.8979,
                "cloze_dualcore_pct": 60.0,
                "cloze_compat_pct": 87.5,
                "cloze_modelzoo_pct": 85.71,
                "cloze_hardware_pct": 60.0,
                "domain_ppl": 1.946,
                "wiki_zh_ppl": 17.420,
                "c4_en_ppl": 31.864,
                "note": "DLite+ISP+IVE+Codec 全参注入 (+20pp Cloze, 零遗忘)",
            },
        ),
    ]
    for mid, label, stage, idx, m in milestones:
        db.upsert_milestone(mid, label, stage, idx, m)
    print(f"Seeded {len(milestones)} measured milestones -> {db.db_path}")


if __name__ == "__main__":
    seed()
