#!/usr/bin/env python3
"""
OrangePi-AIfly-1B On-Board Interactive Agent CLI & Scripted Real-Time Demo Runner.

Runs 100% locally on Orange Pi Ai Fly (HiSilicon Hi3403 / SS928V100, SVP_NNN NPU)
in full coexistence with the live 1080p HDMI XFCE desktop (`aifly-desktop-vo` decoupled).

Features:
  - V3 Single-OM P-D Unified + W8 LM Head + 3-Page 16K EAGLE-1L V3 + 30K W4 Draft Head
  - Decodes with `skip_special_tokens=False` (preserves MiniCPM5 XML tokens 18..21)
  - Full multi-turn Agent loop with 14 OrangePi AIfly tools + Tool #15 `board_docs`
  - Strict non-destructive safety guardrails
  - Streaming output + live per-turn telemetry bar (TTFT, Decode tok/s, E[len], ctx, MMZ, CPU%)
  - Interactive commands: /mode v3_cal|b1, /grow 4k|10k|16k, /stats, /reset, /quit
  - `--script <json>` mode for crisp, 100% live real-time 1080p demo recording
"""
from __future__ import annotations

import argparse
import json
import os
import re
import subprocess
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

_APP_DIR = Path(__file__).resolve().parent
_ROOT_DIR = _APP_DIR.parent
for p in (str(_APP_DIR), str(_ROOT_DIR / "runtime"), str(_APP_DIR / "src")):
    if p not in sys.path:
        sys.path.insert(0, p)

from aifly_tools import (
    AIFLY_TOOLS,
    AiflyToolExecutor,
    SYSTEM_PERSONA_ZH,
    build_agent_system_prompt,
    parse_tool_calls,
    read_mmz_summary,
    strip_control_tokens,
)
from paged.minicpm5_s8_engine import MiniCPM5S8ComboEngine


# ANSI colors (clean on dark xfce4-terminal)
C_RST = "\033[0m"
C_BOLD = "\033[1m"
C_DIM = "\033[2m"
C_CYAN = "\033[96m"
C_GREEN = "\033[92m"
C_YELLOW = "\033[93m"
C_BLUE = "\033[94m"
C_MAGENTA = "\033[95m"
C_RED = "\033[91m"


def read_cpu_jiffies() -> Optional[Tuple[int, int]]:
    try:
        with open("/proc/stat", "r") as f:
            parts = f.readline().split()
        if parts[0] != "cpu":
            return None
        vals = [int(x) for x in parts[1:]]
        idle = vals[3] + (vals[4] if len(vals) > 4 else 0)
        total = sum(vals)
        return total, idle
    except Exception:
        return None


def cpu_pct_since(start: Optional[Tuple[int, int]]) -> float:
    end = read_cpu_jiffies()
    if start is None or end is None:
        return 0.0
    dt = end[0] - start[0]
    di = end[1] - start[1]
    if dt <= 0:
        return 0.0
    return round(100.0 * (dt - di) / dt, 1)


def read_mmz_used_kb() -> int:
    s = read_mmz_summary()
    return int(s.get("used_kb", 0)) if s.get("available") else 0


def read_vo_status_short() -> str:
    try:
        cp = subprocess.run(
            ["aifly-desktop-switch", "status"],
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
            timeout=3,
        )
        lines = [ln.strip() for ln in cp.stdout.splitlines() if ln.strip()]
        keep = [ln for ln in lines if any(k in ln for k in ("Live VO", "GFBG0", "HDMI0"))]
        return " | ".join(keep) if keep else cp.stdout.strip()
    except Exception:
        return "unavailable"


def build_engine(
    models_dir: Path,
    max_pool_pages: int = 18,
    max_active_pages: int = 16,
    eagle_max_pages: int = 3,
    online_cal: bool = True,
) -> MiniCPM5S8ComboEngine:
    pd_om = str(models_dir / "aifly_pd_unified_paged16k_s8_v3.om")
    return MiniCPM5S8ComboEngine(
        decode_s8_om=None,
        verify_b8_om=pd_om,
        prefill_b32_om=pd_om,
        head_b8_om=str(models_dir / "aifly_head_flat_b8.om"),
        prefill_om=None,
        bos_cache_bin=str(models_dir / "aifly_bos_pos0.bin"),
        scales_json=str(models_dir / "aifly_kv_s8_scales.json"),
        embed_bin=str(models_dir / "aifly_token_embedding.f16.bin"),
        tokenizer_json=str(models_dir / "tokenizer.json"),
        max_pool_pages=max_pool_pages,
        max_active_pages=max_active_pages,
        page_slots=1024,
        spec_mode="eagle_hybrid",
        eagle_om=str(models_dir / "aifly_eagle_b8_s8_w4_v3_longctx.om"),
        head_draft_om=str(models_dir / "aifly_head_draft_30k_w4.om"),
        draft_vocab_bin=str(models_dir / "aifly_draft_vocab_ids_30720.bin"),
        eagle_max_active_pages=eagle_max_pages,
        eagle_max_depth=6,
        eagle_depth_min_ps=(0.65, 0.52, 0.58, 0.62, 0.66),
        eagle_context_adaptive=True,
        eagle_online_cal=online_cal,
        pld_min_gram=3,
    )


class AiflyAgentSession:
    def __init__(
        self,
        eng: MiniCPM5S8ComboEngine,
        executor: AiflyToolExecutor,
        system_prompt: str,
        mode: str = "v3_cal",
        max_new_tokens: int = 256,
        max_tool_rounds: int = 3,
    ):
        self.eng = eng
        self.executor = executor
        self.system_prompt = system_prompt
        self.mode = mode  # "v3_cal" or "b1"
        self.max_new_tokens = max_new_tokens
        self.max_tool_rounds = max_tool_rounds
        self.sid = "aifly_cli"
        self.prefix_id = "aifly_agent_sys"

        t0 = time.perf_counter()
        self.prefix_info = self.eng.register_static_prefix(
            self.prefix_id, system_prompt=self.system_prompt
        )
        self.eng.create_session_from_prefix(self.sid, self.prefix_id)
        self.prefix_ms = round((time.perf_counter() - t0) * 1000.0, 1)

        self.turn_logs: List[Dict[str, Any]] = []
        self.total_gen_tokens = 0
        self.total_tool_calls = 0

    def reset(self) -> float:
        _, ms = self.eng.reset_session_to_prefix(self.sid, self.prefix_id)
        return ms

    def set_mode(self, mode: str) -> str:
        mode = mode.strip().lower()
        if mode not in ("v3_cal", "b1"):
            raise ValueError("Mode must be 'v3_cal' or 'b1'")
        self.mode = mode
        if self.eng.eagle_drafter is not None:
            self.eng.eagle_drafter.online_cal = (mode == "v3_cal")
        return self.mode

    def _spec_override(self) -> str:
        return "eagle_hybrid" if self.mode == "v3_cal" else "off"

    def grow_context(self, target_str: str) -> Dict[str, Any]:
        target_map = {"4k": 4096, "10k": 10240, "16k": 15360}
        key = target_str.strip().lower()
        if key not in target_map:
            raise ValueError("Usage: /grow 4k|10k|16k")
        target_toks = target_map[key]
        sess = self.eng.sessions[self.sid]
        cur = sess.active_tokens
        if cur >= target_toks:
            return {"status": "already_at_or_above", "active_tokens": cur, "active_pages": sess.active_pages}
        need = target_toks - cur
        unit = (
            "[AIFLY_TELEM] chip=Hi3403V100 vo=decoupled gfbg0=1920x1080 "
            "hdmi0=OPEN_START svp_npu=ONLINE paged_s8=1024slots/page mmz=OK.\n"
        )
        unit_ids = self.eng.tokenizer.encode(unit, add_special_tokens=False).ids
        reps = max(1, (need // max(1, len(unit_ids))) + 1)
        pad_ids = (unit_ids * reps)[:need]
        t0 = time.perf_counter()
        pf = self.eng._prefill_turn_delta(sess, pad_ids)
        wall_ms = (time.perf_counter() - t0) * 1000.0
        return {
            "added_tokens": len(pad_ids),
            "active_tokens": sess.active_tokens,
            "active_pages": sess.active_pages,
            "prefill_tok_s": pf.get("prefill_tok_s", 0.0),
            "wall_ms": round(wall_ms, 1),
            "mmz_used_mb": round(read_mmz_used_kb() / 1024.0, 2),
        }

    def _stream_printer(self):
        def _cb(chunk: str):
            clean = strip_control_tokens(chunk)
            if clean:
                sys.stdout.write(clean)
                sys.stdout.flush()
        return _cb

    def run_turn(
        self,
        user_text: str,
        max_new_tokens: Optional[int] = None,
        show_stream: bool = True,
    ) -> Dict[str, Any]:
        mnt = max_new_tokens or self.max_new_tokens
        rounds: List[Dict[str, Any]] = []
        current_input = user_text
        cb = self._stream_printer() if show_stream else None

        for r_idx in range(self.max_tool_rounds + 1):
            cpu0 = read_cpu_jiffies()
            if show_stream:
                if r_idx == 0:
                    sys.stdout.write(f"{C_GREEN}{C_BOLD}AIfly-1B>{C_RST} ")
                else:
                    sys.stdout.write(f"{C_GREEN}{C_BOLD}AIfly-1B (synthesis)>{C_RST} ")
                sys.stdout.flush()

            reply_raw, m = self.eng.chat_turn(
                self.sid,
                current_input,
                max_new_tokens=mnt,
                spec_mode_override=self._spec_override(),
                stream_cb=cb,
                skip_special_tokens=False,
            )
            cpu_pct = cpu_pct_since(cpu0)
            reply = strip_control_tokens(reply_raw).strip()
            self.total_gen_tokens += int(m.get("generated_tokens", 0))

            if show_stream:
                sys.stdout.write("\n")
                self._print_telemetry_bar(m, cpu_pct)

            calls = parse_tool_calls(reply)
            round_rec: Dict[str, Any] = {
                "round": r_idx,
                "reply": reply,
                "metrics": {k: v for k, v in m.items() if k not in ("generated_ids", "raw_text")},
                "cpu_pct": cpu_pct,
                "tool_calls": [],
            }

            # Deduplicate identical tool calls within a turn and guard against repeated loop calls
            seen_keys = set()
            uniq_calls = []
            for tc in calls:
                key = (tc["name"], json.dumps(tc["arguments"], sort_keys=True, ensure_ascii=False))
                if key not in seen_keys:
                    seen_keys.add(key)
                    uniq_calls.append(tc)

            if not uniq_calls or r_idx >= self.max_tool_rounds:
                rounds.append(round_rec)
                break

            # Guard against repeating the exact same tool call as previous round
            prev_keys = {
                (tc["call"]["name"], json.dumps(tc["call"]["arguments"], sort_keys=True, ensure_ascii=False))
                for pr in rounds
                for tc in pr.get("tool_calls", [])
            }
            new_calls = [
                tc for tc in uniq_calls
                if (tc["name"], json.dumps(tc["arguments"], sort_keys=True, ensure_ascii=False)) not in prev_keys
            ]
            if not new_calls:
                rounds.append(round_rec)
                break

            # Execute tool calls locally with strict safety guardrails
            tool_resp_blocks: List[str] = []
            for tc in new_calls[:3]:
                self.total_tool_calls += 1
                if show_stream:
                    arg_str = json.dumps(tc["arguments"], ensure_ascii=False)
                    print(f"{C_YELLOW}  ⚙ [Tool Call] {tc['name']}({arg_str}){C_RST}")
                res = self.executor.execute(tc["name"], tc["arguments"])
                res_json = json.dumps(res, ensure_ascii=False)
                if show_stream:
                    preview = res_json if len(res_json) <= 320 else res_json[:320] + "..."
                    color = C_RED if res.get("blocked") else C_CYAN
                    print(f"{color}  ↳ [Tool Result] {preview}{C_RST}")
                round_rec["tool_calls"].append({"call": tc, "result": res})
                tool_resp_blocks.append(f"<tool_response>\n{res_json}\n</tool_response>")

            rounds.append(round_rec)
            current_input = "\n".join(tool_resp_blocks)

        rec = {"user": user_text, "mode": self.mode, "rounds": rounds}
        self.turn_logs.append(rec)
        return rec

    def _print_telemetry_bar(self, m: Dict[str, Any], cpu_pct: float) -> None:
        ttft = m.get("ttft_ms", 0.0)
        dec = m.get("decode_tok_s", 0.0)
        elen = m.get("mean_tokens_per_step", 1.0)
        ctx = m.get("active_tokens", 0)
        pages = m.get("active_pages", 1)
        mmz = m.get("mmz_used_mb", 0.0)
        gen = m.get("generated_tokens", 0)
        print(
            f"{C_DIM}  [mode={self.mode} | gen={gen}tok | TTFT={ttft:.1f}ms | "
            f"Decode={dec:.2f} tok/s | E[len]={elen:.2f} | "
            f"ctx={ctx} (P={pages}/{self.eng.max_active_pages}) | "
            f"MMZ={mmz:.1f}MB | CPU={cpu_pct:.1f}%]{C_RST}"
        )

    def print_stats(self, boot_mmz_kb: int) -> None:
        sess = self.eng.sessions[self.sid]
        all_dec = [
            r["metrics"]["decode_tok_s"]
            for t in self.turn_logs
            for r in t["rounds"]
            if r["metrics"].get("decode_tok_s", 0) > 0
        ]
        all_e = [
            r["metrics"]["mean_tokens_per_step"]
            for t in self.turn_logs
            for r in t["rounds"]
            if r["metrics"].get("generated_tokens", 0) > 1
        ]
        avg_dec = sum(all_dec) / len(all_dec) if all_dec else 0.0
        avg_e = sum(all_e) / len(all_e) if all_e else 0.0
        cur_mmz_mb = read_mmz_used_kb() / 1024.0
        print(f"\n{C_BLUE}{C_BOLD}=== OrangePi-AIfly-1B Session Statistics ==={C_RST}")
        print(f"  Engine Mode       : {self.mode} (V3 Single-OM P-D + 3-Page 16K EAGLE-1L V3)")
        print(f"  Turns Completed   : {len(self.turn_logs)}  |  Tool Calls Executed: {self.total_tool_calls}")
        print(f"  Generated Tokens  : {self.total_gen_tokens}  |  Avg Decode: {avg_dec:.2f} tok/s  |  Avg E[len]: {avg_e:.2f}")
        print(f"  Active Context    : {sess.active_tokens} tok (P={sess.active_pages}/{self.eng.max_active_pages})")
        print(f"  MMZ Live / Base   : {cur_mmz_mb:.2f} MiB / {boot_mmz_kb/1024.0:.2f} MiB (+{(read_mmz_used_kb()-boot_mmz_kb)/1024.0:.2f} MiB)")
        print(f"  Desktop VO Status : {read_vo_status_short()}\n")


def type_print(prefix: str, text: str, delay: float = 0.025) -> None:
    sys.stdout.write(prefix)
    sys.stdout.flush()
    if delay <= 0:
        sys.stdout.write(text + "\n")
        sys.stdout.flush()
        return
    for ch in text:
        sys.stdout.write(ch)
        sys.stdout.flush()
        time.sleep(delay)
    sys.stdout.write("\n")
    sys.stdout.flush()


def main(argv: Optional[List[str]] = None) -> int:
    ap = argparse.ArgumentParser(description="OrangePi-AIfly-1B On-Board Interactive Agent CLI")
    ap.add_argument("--models-dir", type=str, default=str(_ROOT_DIR / "models"))
    ap.add_argument("--manual-json", type=str, default=None, help="Path to manual or 40-pin JSON (auto-detects data/aifly_user_manual_sections.json or data/aifly_pinout_40pin.json)")
    ap.add_argument("--mode", choices=("v3_cal", "b1"), default="v3_cal")
    ap.add_argument("--prompt", type=str, default=None, help="Run a single non-interactive prompt and exit.")
    ap.add_argument("--max-new-tokens", type=int, default=256)
    ap.add_argument("--max-pool-pages", type=int, default=18)
    ap.add_argument("--max-active-pages", type=int, default=16)
    ap.add_argument("--eagle-max-pages", type=int, default=3)
    ap.add_argument("--no-tools", action="store_true", help="Disable tool declarations (pure chat).")
    ap.add_argument("--script", type=str, default=None, help="JSON script file for live real-time demo playback.")
    ap.add_argument("--save-log", type=str, default=None, help="Optional JSON path to save full session transcript & metrics.")
    args = ap.parse_args(argv)

    mmz_before_kb = read_mmz_used_kb()
    vo_before = read_vo_status_short()

    print(f"{C_CYAN}{C_BOLD}╔══════════════════════════════════════════════════════════════════════╗{C_RST}")
    print(f"{C_CYAN}{C_BOLD}║  OrangePi-AIfly-1B  |  Hi3403 / SS928V100 SVP_NNN Native-S8 Agent   ║{C_RST}")
    print(f"{C_CYAN}{C_BOLD}║  V3 Single-OM P-D + 3-Page 16K EAGLE-1L + 15 Safe Board Tools       ║{C_RST}")
    print(f"{C_CYAN}{C_BOLD}╚══════════════════════════════════════════════════════════════════════╝{C_RST}")
    print(f"{C_DIM}Pre-boot MMZ: {mmz_before_kb/1024.0:.2f} MiB ({mmz_before_kb} KB) | {vo_before}{C_RST}")
    print(f"{C_YELLOW}Booting OrangePi-AIfly-1B onto Hi3403 NPU...{C_RST}", flush=True)

    t_boot0 = time.perf_counter()
    eng = build_engine(
        Path(args.models_dir),
        max_pool_pages=args.max_pool_pages,
        max_active_pages=args.max_active_pages,
        eagle_max_pages=args.eagle_max_pages,
        online_cal=(args.mode == "v3_cal"),
    )
    boot_sec = time.perf_counter() - t_boot0
    executor = AiflyToolExecutor(manual_json=args.manual_json, safe_readonly=True)
    sys_prompt = SYSTEM_PERSONA_ZH if args.no_tools else build_agent_system_prompt(SYSTEM_PERSONA_ZH, AIFLY_TOOLS)
    agent = AiflyAgentSession(
        eng=eng,
        executor=executor,
        system_prompt=sys_prompt,
        mode=args.mode,
        max_new_tokens=args.max_new_tokens,
    )
    mmz_loaded_kb = read_mmz_used_kb()
    print(
        f"{C_GREEN}{C_BOLD}Ready in {boot_sec:.2f}s{C_RST} "
        f"{C_DIM}(prefix={agent.prefix_info['prefix_tokens']}tok cached in {agent.prefix_ms:.0f}ms | "
        f"MMZ={mmz_loaded_kb/1024.0:.1f} MiB | 15 tools armed | mode={args.mode}){C_RST}"
    )
    print(f"{C_DIM}Commands: /mode v3_cal|b1  /grow 4k|10k|16k  /stats  /reset  /quit{C_RST}\n")

    try:
        if args.prompt:
            agent.run_user_turn(args.prompt)
        elif args.script:
            steps = json.loads(Path(args.script).read_text(encoding="utf-8"))
            for step in steps:
                if step.get("pause_before"):
                    time.sleep(float(step["pause_before"]))
                if step.get("reset"):
                    ms = agent.reset()
                    print(f"{C_DIM}[session reset to 15-tool prefix in {ms:.2f} ms]{C_RST}")
                if step.get("scene"):
                    print(f"\n{C_MAGENTA}{C_BOLD}━━ {step['scene']} ━━{C_RST}")
                if "cmd" in step:
                    cmd = step["cmd"].strip()
                    type_print(f"{C_CYAN}{C_BOLD}You>{C_RST} ", cmd, delay=float(step.get("type_delay", 0.04)))
                    if cmd == "/stats":
                        agent.print_stats(mmz_before_kb)
                    elif cmd == "/reset":
                        ms = agent.reset()
                        print(f"{C_DIM}[reset in {ms:.2f} ms]{C_RST}")
                    elif cmd.startswith("/mode "):
                        m = agent.set_mode(cmd.split(None, 1)[1])
                        print(f"{C_YELLOW}[switched mode -> {m}]{C_RST}")
                    elif cmd.startswith("/grow "):
                        res = agent.grow_context(cmd.split(None, 1)[1])
                        print(f"{C_YELLOW}[grow] {json.dumps(res)}{C_RST}")
                    elif cmd == "/quit":
                        break
                elif "prompt" in step:
                    prompt = step["prompt"]
                    type_print(f"{C_CYAN}{C_BOLD}You>{C_RST} ", prompt, delay=float(step.get("type_delay", 0.03)))
                    agent.run_turn(prompt, max_new_tokens=int(step.get("max_new_tokens", args.max_new_tokens)))
                if step.get("pause_after"):
                    time.sleep(float(step["pause_after"]))
        else:
            while True:
                try:
                    user_text = input(f"\n{C_CYAN}{C_BOLD}You>{C_RST} ").strip()
                except (EOFError, KeyboardInterrupt):
                    print()
                    break
                if not user_text:
                    continue
                if user_text in ("/quit", "/exit"):
                    break
                if user_text == "/reset":
                    ms = agent.reset()
                    print(f"{C_DIM}[session reset to pinned prefix in {ms:.2f} ms]{C_RST}")
                    continue
                if user_text == "/stats":
                    agent.print_stats(mmz_before_kb)
                    continue
                if user_text.startswith("/mode"):
                    parts = user_text.split()
                    if len(parts) != 2 or parts[1] not in ("v3_cal", "b1"):
                        print(f"{C_YELLOW}Usage: /mode v3_cal | /mode b1 (current: {agent.mode}){C_RST}")
                    else:
                        m = agent.set_mode(parts[1])
                        print(f"{C_GREEN}[mode switched to {m}]{C_RST}")
                    continue
                if user_text.startswith("/grow"):
                    parts = user_text.split()
                    if len(parts) != 2:
                        print(f"{C_YELLOW}Usage: /grow 4k | 10k | 16k{C_RST}")
                    else:
                        try:
                            res = agent.grow_context(parts[1])
                            print(f"{C_GREEN}[grow] {json.dumps(res)}{C_RST}")
                        except Exception as exc:
                            print(f"{C_RED}[grow error] {exc}{C_RST}")
                    continue
                agent.run_turn(user_text)
    finally:
        print(f"{C_YELLOW}Releasing NPU models & MMZ buffers...{C_RST}", flush=True)
        eng.close()
        mmz_after_kb = read_mmz_used_kb()
        delta_kb = mmz_after_kb - mmz_before_kb
        delta_mb = delta_kb / 1024.0
        vo_after = read_vo_status_short()
        ok_color = C_GREEN if delta_kb == 0 else C_RED
        print(f"{ok_color}{C_BOLD}[CLEAN EXIT] MMZ before={mmz_before_kb} KB | after={mmz_after_kb} KB | MMZ delta == {delta_mb:.4f} MB ({delta_kb} KB){C_RST}")
        print(f"{C_GREEN}{C_BOLD}[DESKTOP COEXISTENCE] {vo_after}{C_RST}")
        if args.save_log:
            Path(args.save_log).parent.mkdir(parents=True, exist_ok=True)
            payload = {
                "boot_sec": round(boot_sec, 3),
                "prefix_info": agent.prefix_info,
                "mmz_before_kb": mmz_before_kb,
                "mmz_loaded_kb": mmz_loaded_kb,
                "mmz_after_kb": mmz_after_kb,
                "mmz_delta_kb": delta_kb,
                "mmz_delta_mb": round(delta_mb, 4),
                "vo_before": vo_before,
                "vo_after": vo_after,
                "turns": agent.turn_logs,
            }
            Path(args.save_log).write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
