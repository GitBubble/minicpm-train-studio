#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""On-board smoke & latency verifier for OrangePi-AIfly-1B (Hi3403 / SS928V100 SVP_NNN).

Verifies:
  1. Single-OM P-D Unified V3 + W8 LM Head + EAGLE-1L V3 + 30K W4 Draft Head load cleanly
  2. General identity response, 40-pin / board_docs tool calling (XML intact), and C code generation
  3. Zero MMZ memory leak after teardown (`MMZ delta == 0 KB`)
"""
from __future__ import annotations

import argparse
import os
import re
import sys
import time
from pathlib import Path

_APP_DIR = Path(__file__).resolve().parent
_REPO_ROOT = _APP_DIR.parent
for p in (str(_APP_DIR), str(_REPO_ROOT / "runtime")):
    if p not in sys.path:
        sys.path.insert(0, p)

from aifly_tools import SYSTEM_PERSONA_ZH, build_agent_system_prompt, parse_tool_calls, read_mmz_summary
from paged.minicpm5_s8_engine import MiniCPM5S8ComboEngine


def read_mmz_used_kb() -> int:
    info = read_mmz_summary()
    return int(info.get("used_kb", 0)) if info.get("available") else 0


def read_vmrss_mb() -> float:
    try:
        for ln in Path("/proc/self/status").read_text(encoding="utf-8", errors="ignore").splitlines():
            if ln.startswith("VmRSS:"):
                return int(ln.split()[1]) / 1024.0
    except Exception:
        pass
    return 0.0


def main() -> int:
    ap = argparse.ArgumentParser(description="OrangePi-AIfly-1B Hi3403 on-board smoke verifier")
    ap.add_argument("--models-dir", type=Path, required=True, help="Directory with compiled aifly_*.om artifacts")
    ap.add_argument("--prefix", type=str, default="aifly", help="Model filename prefix (default: aifly)")
    ap.add_argument("--mode", choices=("v3_cal", "b1"), default="v3_cal")
    ap.add_argument("--pool-pages", type=int, default=18)
    ap.add_argument("--max-tokens", type=int, default=96)
    args = ap.parse_args()

    models_dir = args.models_dir.resolve()
    pfx = args.prefix
    mmz_before = read_mmz_used_kb()
    print(f"[SMOKE] models_dir={models_dir} | mode={args.mode} | MMZ_before={mmz_before} KB", flush=True)

    pd_om = str(models_dir / f"{pfx}_pd_unified_paged16k_s8_v3.om")
    t0 = time.perf_counter()
    eng = MiniCPM5S8ComboEngine(
        decode_s8_om=None,
        verify_b8_om=pd_om,
        prefill_b32_om=pd_om,
        head_b8_om=str(models_dir / f"{pfx}_head_flat_b8.om"),
        prefill_om=None,
        bos_cache_bin=str(models_dir / f"{pfx}_bos_pos0.bin"),
        scales_json=str(models_dir / f"{pfx}_kv_s8_scales.json"),
        embed_bin=str(models_dir / f"{pfx}_token_embedding.f16.bin"),
        tokenizer_json=str(models_dir / "tokenizer.json"),
        max_pool_pages=args.pool_pages,
        max_active_pages=16,
        page_slots=1024,
        spec_mode="eagle_hybrid",
        eagle_om=str(models_dir / f"{pfx}_eagle_b8_s8_w4_v3_longctx.om"),
        head_draft_om=str(models_dir / f"{pfx}_head_draft_30k_w4.om"),
        draft_vocab_bin=str(models_dir / f"{pfx}_draft_vocab_ids_30720.bin"),
        eagle_max_active_pages=3,
        eagle_max_depth=6,
        eagle_depth_min_ps=(0.65, 0.52, 0.58, 0.62, 0.66),
        eagle_context_adaptive=True,
        eagle_online_cal=(args.mode == "v3_cal"),
        pld_min_gram=3,
    )
    load_s = time.perf_counter() - t0
    mmz_loaded = read_mmz_used_kb()
    print(
        f"[SMOKE] Loaded in {load_s:.2f}s | MMZ={mmz_loaded/1024:.2f} MiB "
        f"(net +{(mmz_loaded-mmz_before)/1024:.2f} MiB) | VmRSS={read_vmrss_mb():.1f} MB | "
        f"fast_spec={getattr(eng, '_c_lib', None) is not None}",
        flush=True,
    )

    spec_ovr = "eagle_hybrid" if args.mode == "v3_cal" else "off"
    try:
        # Case 1: Identity & board knowledge
        eng.create_session("s1", system_prompt=SYSTEM_PERSONA_ZH)
        r1, m1 = eng.chat_turn(
            "s1",
            "你好，请用一句话介绍自己以及所在开发板芯片。",
            max_new_tokens=64,
            spec_mode_override=spec_ovr,
            skip_special_tokens=False,
        )
        print(
            f"[1/3 Chat ] tok={m1.get('generated_tokens')} ttft={m1.get('ttft_ms', 0):.1f}ms "
            f"dec={m1.get('decode_tok_s', 0):.2f} tok/s E={m1.get('mean_tokens_per_step', 1):.2f}",
            flush=True,
        )
        print(f"            {r1.strip()}", flush=True)
        eng.close_session("s1")

        # Case 2: Agent tool calling (skip_special_tokens=False preserves XML tags)
        agent_sys = build_agent_system_prompt()
        eng.create_session("s2", system_prompt=agent_sys)
        r2, m2 = eng.chat_turn(
            "s2",
            "请帮我查看开发板当前CPU温度和MMZ内存占用情况。",
            max_new_tokens=args.max_tokens,
            spec_mode_override=spec_ovr,
            skip_special_tokens=False,
        )
        calls = parse_tool_calls(r2)
        print(
            f"[2/3 Agent] tok={m2.get('generated_tokens')} ttft={m2.get('ttft_ms', 0):.1f}ms "
            f"dec={m2.get('decode_tok_s', 0):.2f} tok/s E={m2.get('mean_tokens_per_step', 1):.2f} "
            f"tools={[c['name'] for c in calls]}",
            flush=True,
        )
        print(f"            {r2.strip()[:160]}", flush=True)
        eng.close_session("s2")

        # Case 3: Hi3403 C code generation
        eng.create_session("s3", system_prompt=SYSTEM_PERSONA_ZH)
        r3, m3 = eng.chat_turn(
            "s3",
            "请写一段简短的 C 代码，使用 svp_acl_init 和 svp_acl_rt_set_device(0) 初始化海思 Hi3403 NPU 设备。",
            max_new_tokens=args.max_tokens,
            spec_mode_override=spec_ovr,
            skip_special_tokens=False,
        )
        print(
            f"[3/3 Code ] tok={m3.get('generated_tokens')} ttft={m3.get('ttft_ms', 0):.1f}ms "
            f"dec={m3.get('decode_tok_s', 0):.2f} tok/s E={m3.get('mean_tokens_per_step', 1):.2f}",
            flush=True,
        )
        print(f"            {r3.strip()[:160]}", flush=True)
        eng.close_session("s3")

        assert len(r1.strip()) > 4, "Empty chat reply"
        assert len(calls) >= 1, f"Expected tool call in Agent mode, got: {r2!r}"
        assert "svp_acl" in r3, f"Expected svp_acl API in code output, got: {r3!r}"
    finally:
        eng.close()

    mmz_after = read_mmz_used_kb()
    delta = mmz_after - mmz_before
    print(f"[SMOKE] CLEANUP: MMZ_after={mmz_after} KB | MMZ_delta={delta} KB", flush=True)
    if delta != 0:
        print(f"[FAIL] MMZ leak detected: {delta} KB", file=sys.stderr)
        return 1
    print("AIFLY_BOARD_SMOKE_PASS", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
