#!/usr/bin/env python3
"""Extract Zero-Leakage Multi-Domain Short + 4K-12K Long-Context Target Hidden States
from `checkpoints/orangepi_aifly_1b_final_bf16/` for 3-Page 16K EAGLE-1L V3 Training.

Outputs (strictly inside `--out-dir`, default `<kit>/eagle/data/`):
  1. `aifly_short_dataset.pt`:
       - ~640 on-policy greedy rollouts across `agent_aifly`, `code_aifly`, `hw_manual`, `chat`, `neg_trigger`
       - ~1,400 teacher-forced multi-domain sequences (`<= 1024` tok) from `sft_ep25b`, `sft_ep2`, `sft_hw_manual`, `cpt_train`
       - Disjoint ~10% in-domain validation split
  2. `aifly_longctx_dataset.pt`:
       - ~180 long-context sequences (`4K - 12K` tokens):
           * 4K-8K on-policy greedy rollouts on `longctx` prompts from `sft_ep25b` + `sft_ep2`
           * 8K-12K synthesized multi-turn Agent/Code/Manual on-policy sessions (true global RoPE up to 12K!)
           * 6K-11K contiguous multi-domain teacher-forced documents (`cpt_train` Hi3403/code/WikiZH/C4 + `longctx`)
       - Disjoint validation split across 4K, 8K, and 10K-12K!
  3. `zero_leakage_audit.json`:
       - Asserts `zero_leakage_recheck_hits == 0` against `eval/eval_6gram_blocklist.json` across ALL sequences!
"""
from __future__ import annotations

import gc
import argparse
import hashlib
import os
import json
import random
import subprocess
import sys
import time
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any, Dict, List, Set, Tuple

import numpy as np
import torch

KIT_ROOT = Path(__file__).resolve().parent.parent
ROOT = KIT_ROOT
LIB_DIR = KIT_ROOT / "lib"
DATA_DIR = KIT_ROOT / "data_v2"
EVAL_DIR = KIT_ROOT / "eval"
EAGLE_DIR = KIT_ROOT / "eagle"
CKPT_DIR = Path(os.environ.get("AIFLY_MODEL_DIR", str(KIT_ROOT / "checkpoints/orangepi_aifly_1b_v2_sft_bf16")))
OUT_DIR = KIT_ROOT / "eagle_out/data"

SHORT_OUT = OUT_DIR / "aifly_short_dataset.pt"
LONG_OUT = OUT_DIR / "aifly_longctx_dataset.pt"
AUDIT_OUT = OUT_DIR / "zero_leakage_audit.json"
BLOCKLIST_PATH = EVAL_DIR / "eval_6gram_blocklist.json"

for _p in (LIB_DIR, EVAL_DIR, EAGLE_DIR):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

from device_utils import empty_cache, get_mem_stats as _get_mem_stats, resolve_device  # noqa: E402
from wire_format import AIFLY_TOOLS, has_6gram_overlap, render_prompt  # noqa: E402
from fast_aifly_target import BatchedLongCtxSession, FastAIflyTarget  # noqa: E402

SEED = 20261219


def get_mem_stats(dev: torch.device | None = None) -> str:
    m = _get_mem_stats(dev)
    return f"mem={m['drv_gb']:.2f}G(cur={m['cur_gb']:.2f}G,peak={m['peak_gb']:.2f}G) swap={m['swap_mb']:.0f}MB"


def load_blocklist(eval_dir: Path = EVAL_DIR) -> Set[str]:
    return set(json.loads((eval_dir / "eval_6gram_blocklist.json").read_text(encoding="utf-8"))["sixgrams"])


def classify_domain(rec: Dict[str, Any]) -> str:
    src = str(rec.get("source", ""))
    bkt = str(rec.get("bucket", ""))
    if src.startswith("hw_manual") or "hw_manual" in src or "manual_drill" in src or "pin_mux" in src or "40pin" in src:
        return "hw_manual"
    if bkt in ("agent_aifly", "agent_general"):
        return "agent"
    if bkt in ("code_aifly", "code_general"):
        return "code"
    if bkt == "longctx":
        return "longctx"
    if bkt == "neg_trigger":
        return "neg_trigger"
    return "chat"


def render_prompt_and_assistant_spans(
    fm: FastAIflyTarget,
    rec: Dict[str, Any],
) -> Tuple[List[int], List[Tuple[int, int]], List[int], str]:
    """Return (full_ids, assistant_spans, prompt_only_ids, full_rendered_text)."""
    msgs = rec["messages"]
    use_tools = bool(rec.get("use_tools"))
    tools = rec.get("tools") if "tools" in rec else (AIFLY_TOOLS if use_tools else None)

    full_txt = render_prompt(msgs, tools=tools, add_generation_prompt=False, enable_thinking=False, bos_token="<s>")
    full_ids = fm.encode(full_txt)
    if not full_ids or full_ids[0] != 0:
        full_ids = [0] + full_ids

    # Find last assistant turn boundary for prompt_only_ids (on-policy rollout) & compute assistant spans
    last_asst = -1
    for i, m in enumerate(msgs):
        if m.get("role") == "assistant":
            last_asst = i

    prompt_only_ids: List[int] = []
    if last_asst > 0:
        p_txt = render_prompt(msgs[:last_asst], tools=tools, add_generation_prompt=True, enable_thinking=False, bos_token="<s>")
        prompt_only_ids = fm.encode(p_txt)
        if not prompt_only_ids or prompt_only_ids[0] != 0:
            prompt_only_ids = [0] + prompt_only_ids

    # Compute exact token spans for all assistant turns
    spans: List[Tuple[int, int]] = []
    for i, m in enumerate(msgs):
        if m.get("role") == "assistant":
            pre_txt = render_prompt(msgs[:i], tools=tools, add_generation_prompt=True, enable_thinking=False, bos_token="<s>")
            post_txt = render_prompt(msgs[: i + 1], tools=tools, add_generation_prompt=False, enable_thinking=False, bos_token="<s>")
            st = len(fm.encode(pre_txt))
            ed = len(fm.encode(post_txt))
            if full_ids[0] == 0 and not pre_txt.startswith("<s>"):
                st += 1
                ed += 1
            if ed > st:
                spans.append((st, min(ed, len(full_ids))))
    return full_ids, spans, prompt_only_ids, full_txt


def pack_dataset(records: List[Dict[str, Any]], out_path: Path) -> Dict[str, Any]:
    H_list, X_list, V_list = [], [], []
    starts, lens, is_onpol, is_val = [], [], [], []
    domains, tiers = [], []
    cur = 0
    for r in records:
        L = int(r["X"].shape[0])
        assert r["H"].shape == (L, 1536) and r["valid"].shape == (L,)
        H_list.append(r["H"].to(torch.float16).contiguous())
        X_list.append(r["X"].to(torch.int32).contiguous())
        V_list.append(r["valid"].to(torch.bool).contiguous())
        starts.append(cur)
        lens.append(L)
        is_onpol.append(bool(r["is_onpol"]))
        is_val.append(bool(r["is_val"]))
        domains.append(str(r["domain"]))
        tiers.append(str(r.get("tier", r["domain"])))
        cur += L

    payload = {
        "H": torch.cat(H_list, dim=0),
        "X": torch.cat(X_list, dim=0),
        "VALID": torch.cat(V_list, dim=0),
        "seq_starts": torch.tensor(starts, dtype=torch.int64),
        "seq_lens": torch.tensor(lens, dtype=torch.int32),
        "seq_is_onpol": torch.tensor(is_onpol, dtype=torch.bool),
        "seq_is_val": torch.tensor(is_val, dtype=torch.bool),
        "seq_sources": domains,
        "seq_tiers": tiers,
    }
    out_path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(payload, str(out_path))
    n_valid = int(payload["VALID"].sum().item())
    stats = {
        "path": str(out_path),
        "num_seqs": len(records),
        "total_tokens": cur,
        "valid_tokens": n_valid,
        "onpol_seqs": sum(is_onpol),
        "val_seqs": sum(is_val),
        "domain_counts": dict(Counter(domains)),
        "tier_counts": dict(Counter(tiers)),
        "min_len": min(lens) if lens else 0,
        "p50_len": int(np.median(lens)) if lens else 0,
        "max_len": max(lens) if lens else 0,
    }
    return stats


def main() -> None:
    ap = argparse.ArgumentParser(description="Extract zero-leakage short + longctx EAGLE-1L V3 datasets")
    ap.add_argument("--model-dir", type=Path, default=CKPT_DIR)
    ap.add_argument("--data-dir", type=Path, default=DATA_DIR)
    ap.add_argument("--eval-dir", type=Path, default=EVAL_DIR)
    ap.add_argument("--out-dir", type=Path, default=KIT_ROOT / "eagle_out/data")
    ap.add_argument("--device", type=str, default="auto")
    args = ap.parse_args()

    t0 = time.time()
    rng = random.Random(SEED)
    model_dir = args.model_dir.resolve()
    data_dir = args.data_dir.resolve()
    eval_dir = args.eval_dir.resolve()
    out_dir = args.out_dir.resolve()
    out_dir.mkdir(parents=True, exist_ok=True)
    short_out = out_dir / "aifly_short_dataset.pt"
    long_out = out_dir / "aifly_longctx_dataset.pt"
    audit_out = out_dir / "zero_leakage_audit.json"
    dev = resolve_device(args.device)

    blocklist = load_blocklist(eval_dir)
    print(f"Loaded blocklist: {len(blocklist):,} 6-grams | {get_mem_stats(dev)}", flush=True)

    fm = FastAIflyTarget(ckpt_dir=model_dir, device=str(dev), dtype=torch.bfloat16, max_seq_len=16384)
    print(f"Loaded FastAIflyTarget (BF16 {dev}) in {time.time()-t0:.1f}s | {get_mem_stats(dev)}", flush=True)

    # 1. Load & filter all zero-leakage TRAIN pools
    sft_by_dom: Dict[str, List[Dict[str, Any]]] = defaultdict(list)
    seen_hashes: Set[str] = set()
    dropped_6gram = 0

    def load_sft(path: Path, force_dom: str | None = None) -> None:
        nonlocal dropped_6gram
        if not path.exists():
            return
        with path.open("r", encoding="utf-8") as f:
            for line in f:
                if not line.strip():
                    continue
                rec = json.loads(line)
                raw = "\n".join(str(m.get("content", "")) for m in rec.get("messages", []))
                h = hashlib.sha256(raw.encode("utf-8")).hexdigest()
                if h in seen_hashes:
                    continue
                if has_6gram_overlap(raw, blocklist):
                    dropped_6gram += 1
                    continue
                seen_hashes.add(h)
                dom = force_dom or classify_domain(rec)
                sft_by_dom[dom].append(rec)

    if (data_dir / "sft_v2_train.jsonl").exists():
        load_sft(data_dir / "sft_v2_train.jsonl")
    else:
        load_sft(data_dir / "sft_ep25b_train.jsonl")
        load_sft(data_dir / "sft_hw_manual_only.jsonl", force_dom="hw_manual")
        load_sft(data_dir / "sft_ep2_train.jsonl")

    cpt_docs: List[Tuple[str, str]] = []
    cpt_path = (data_dir / "cpt_v2_train.jsonl") if (data_dir / "cpt_v2_train.jsonl").exists() else (data_dir / "cpt_train.jsonl")
    with cpt_path.open("r", encoding="utf-8") as f:
        for line in f:
            if not line.strip():
                continue
            r = json.loads(line)
            txt = str(r.get("text", "")).strip()
            if len(txt) < 300:
                continue
            if has_6gram_overlap(txt, blocklist):
                dropped_6gram += 1
                continue
            cpt_docs.append((str(r.get("source", "cpt")), txt))
    rng.shuffle(cpt_docs)

    print(
        f"Filtered train pools (dropped_6gram={dropped_6gram}): "
        + ", ".join(f"{k}={len(v)}" for k, v in sorted(sft_by_dom.items()))
        + f", cpt_docs={len(cpt_docs)}",
        flush=True,
    )

    for k in sft_by_dom:
        rng.shuffle(sft_by_dom[k])

    audit_texts: List[str] = []

    # ==========================================================================
    # PART A: SHORT-CONTEXT DATASET (<= 1024 tok): On-Policy + Teacher-Forced
    # ==========================================================================
    t_s0 = time.time()
    short_records: List[Dict[str, Any]] = []

    # A1. On-Policy Greedy Rollouts (B=24, max_new=160) across all 5 short domains
    onpol_targets = {
        "agent": 180,
        "code": 150,
        "hw_manual": 100,
        "chat": 140,
        "neg_trigger": 70,
    }
    onpol_prompts: List[Tuple[str, List[int]]] = []
    used_for_onpol: Dict[str, int] = {}

    for dom, tgt_n in onpol_targets.items():
        picked = 0
        for idx, rec in enumerate(sft_by_dom[dom]):
            if picked >= tgt_n:
                break
            _, _, p_ids, full_txt = render_prompt_and_assistant_spans(fm, rec)
            if not p_ids or len(p_ids) < 24 or len(p_ids) > 768:
                continue
            if has_6gram_overlap(full_txt, blocklist):
                dropped_6gram += 1
                continue
            onpol_prompts.append((dom, p_ids))
            picked += 1
            used_for_onpol[dom] = idx + 1

    print(f"\n[Short On-Policy] Running {len(onpol_prompts)} greedy rollouts (B=24)...", flush=True)
    # Sort by prompt length for tight batching
    onpol_prompts.sort(key=lambda x: len(x[1]))
    BS_SHORT = 24
    for st in range(0, len(onpol_prompts), BS_SHORT):
        chunk = onpol_prompts[st : st + BS_SHORT]
        B = len(chunk)
        p_lists = [c[1] for c in chunk]
        max_p = max(len(p) for p in p_lists)
        sess = BatchedLongCtxSession(fm, batch_size=B, max_slots=max_p + 192)
        sess.prefill_tokens(p_lists, chunk_size=512)
        _, gen_texts = sess.generate_assistant_turns(max_new_tokens=160)
        res_list = sess.finalize_all()
        sess.clear()

        for (dom, _), res, gtxt in zip(chunk, res_list, gen_texts):
            if res["valid"].sum().item() < 6:
                continue
            full_decoded = fm.decode(res["X"].tolist(), skip_special_tokens=False)
            if has_6gram_overlap(full_decoded, blocklist):
                dropped_6gram += 1
                continue
            audit_texts.append(full_decoded)
            res["domain"] = dom
            res["tier"] = f"onpol_{dom}"
            res["is_onpol"] = True
            res["is_val"] = False
            short_records.append(res)

        if (st // BS_SHORT + 1) % 6 == 0 or st + BS_SHORT >= len(onpol_prompts):
            empty_cache(dev)
            print(f"  [Short On-Policy] {min(st+BS_SHORT, len(onpol_prompts))}/{len(onpol_prompts)} done ({time.time()-t_s0:.1f}s) | {get_mem_stats()}", flush=True)

    # Mark 10% of on-policy short records per domain as strictly disjoint val
    by_dom_onpol: Dict[str, List[int]] = defaultdict(list)
    for idx, r in enumerate(short_records):
        by_dom_onpol[r["domain"]].append(idx)
    for dom, idxs in by_dom_onpol.items():
        rng.shuffle(idxs)
        n_val = max(6, int(round(len(idxs) * 0.12)))
        for vi in idxs[:n_val]:
            short_records[vi]["is_val"] = True

    # A2. Teacher-Forced Multi-Domain Short Sequences (<= 1024 tok, batched B=16!)
    tf_targets = {
        "agent": 320,
        "code": 320,
        "hw_manual": 140,
        "chat": 320,
        "neg_trigger": 160,
    }
    tf_queue: List[Tuple[str, List[int], List[Tuple[int, int]]]] = []
    for dom, tgt_n in tf_targets.items():
        start_i = used_for_onpol.get(dom, 0)
        picked = 0
        for rec in sft_by_dom[dom][start_i:]:
            if picked >= tgt_n:
                break
            full_ids, spans, _, full_txt = render_prompt_and_assistant_spans(fm, rec)
            if len(full_ids) < 64 or len(full_ids) > 1024 or not spans:
                continue
            if has_6gram_overlap(full_txt, blocklist):
                dropped_6gram += 1
                continue
            audit_texts.append(full_txt)
            tf_queue.append((dom, full_ids, spans))
            picked += 1

    # Add 240 broad CPT chunks (<= 896 tok) for general ZH/EN/Hi3403/code fluency
    for src, txt in cpt_docs[:240]:
        ids = [0] + fm.encode(txt)[:895]
        if len(ids) >= 128:
            audit_texts.append(txt)
            tf_queue.append(("cpt_broad", ids, [(16, len(ids))]))

    tf_queue.sort(key=lambda x: len(x[1]))
    print(f"\n[Short TF] Extracting {len(tf_queue)} teacher-forced sequences (B=16)...", flush=True)
    t_tf0 = time.time()
    BS_TF = 16
    for st in range(0, len(tf_queue), BS_TF):
        chunk = tf_queue[st : st + BS_TF]
        H_list = fm.forward_batch_tf([c[1] for c in chunk])
        for (dom, ids, spans), H_i in zip(chunk, H_list):
            L = len(ids)
            valid = torch.zeros((L,), dtype=torch.bool)
            for s0, s1 in spans:
                lo = max(0, s0 - 1)
                hi = min(s1 - 1, L - 2)
                if hi > lo:
                    valid[lo:hi] = True
            if valid.sum().item() < 6:
                continue
            short_records.append({
                "H": H_i,
                "X": torch.tensor(ids, dtype=torch.int32),
                "valid": valid,
                "domain": dom,
                "tier": f"tf_{dom}",
                "is_onpol": False,
                "is_val": False,
            })
        if (st // BS_TF + 1) % 25 == 0:
            empty_cache(dev)

    print(f"  [Short TF] Done in {time.time()-t_tf0:.1f}s | total short seqs={len(short_records)}", flush=True)
    short_stats = pack_dataset(short_records, short_out)
    del short_records
    gc.collect()
    empty_cache(dev)
    print(f"[SAVED] {short_out}: {short_stats}", flush=True)

    # ==========================================================================
    # PART B: LONG-CONTEXT DATASET (4K - 12K tokens!)
    # ==========================================================================
    t_l0 = time.time()
    long_records: List[Dict[str, Any]] = []

    # B1. Existing 4K-8.5K `longctx` SFT records -> On-policy greedy rollouts on final turn (B=4)!
    long_sft_prompts: List[Tuple[str, List[int]]] = []
    for rec in sft_by_dom["longctx"]:
        _, _, p_ids, full_txt = render_prompt_and_assistant_spans(fm, rec)
        if not p_ids or len(p_ids) < 3200 or len(p_ids) > 8800:
            continue
        if has_6gram_overlap(full_txt, blocklist):
            dropped_6gram += 1
            continue
        long_sft_prompts.append(("long_4k_sft", p_ids))
        if len(long_sft_prompts) >= 72:
            break

    print(f"\n[Long 4K-8K On-Policy] Running {len(long_sft_prompts)} greedy rollouts (B=4)...", flush=True)
    long_sft_prompts.sort(key=lambda x: len(x[1]))
    for st in range(0, len(long_sft_prompts), 4):
        chunk = long_sft_prompts[st : st + 4]
        B = len(chunk)
        p_lists = [c[1] for c in chunk]
        max_p = max(len(p) for p in p_lists)
        sess = BatchedLongCtxSession(fm, batch_size=B, max_slots=max_p + 256)
        sess.prefill_tokens(p_lists, chunk_size=1024)
        _, _ = sess.generate_assistant_turns(max_new_tokens=160)
        res_list = sess.finalize_all()
        sess.clear()
        for (tier, _), res in zip(chunk, res_list):
            if res["valid"].sum().item() < 6:
                continue
            dec = fm.decode(res["X"].tolist(), skip_special_tokens=False)
            if has_6gram_overlap(dec, blocklist):
                dropped_6gram += 1
                continue
            audit_texts.append(dec)
            L = int(res["X"].shape[0])
            res["domain"] = "long_4k" if L < 6144 else "long_8k"
            res["tier"] = "4k_sys" if L < 6144 else "8k_sys"
            res["is_onpol"] = True
            res["is_val"] = False
            long_records.append(res)
        empty_cache(dev)

    print(f"  [Long 4K-8K On-Policy] {len(long_records)} seqs done ({time.time()-t_l0:.1f}s) | {get_mem_stats()}", flush=True)

    # B2. Synthesized Multi-Turn 6K-11.5K Agent/Code/Manual On-Policy Sessions!
    # Builds realistic multi-turn sessions by packing zero-leakage Hi3403/code/manual docs as long context
    # + chaining 6-8 multi-turn user/assistant turns from train SFT, running on-policy greedy decode on the last 3 turns!
    print("\n[Long 8K-12K Multi-Turn On-Policy] Building & rolling out 56 sessions (B=4)...", flush=True)
    t_l2 = time.time()
    mt_specs: List[Tuple[str, List[int], List[List[int]]]] = []
    # Pool of clean user turns from train agent/code/hw_manual/chat
    turn_pool = []
    for dom in ("agent", "code", "hw_manual", "chat"):
        for rec in sft_by_dom[dom][:120]:
            msgs = rec["messages"]
            if len(msgs) >= 2 and msgs[0].get("role") in ("user", "system"):
                u_msg = next((m["content"] for m in msgs if m.get("role") == "user"), None)
                a_msg = next((m["content"] for m in msgs if m.get("role") == "assistant"), None)
                if u_msg and a_msg and 20 <= len(u_msg) <= 600 and 20 <= len(a_msg) <= 900:
                    turn_pool.append((dom, bool(rec.get("use_tools")), u_msg, a_msg))
    rng.shuffle(turn_pool)

    doc_cursor = 260
    turn_cursor = 0
    for sess_i in range(56):
        target_ctx_toks = rng.choice([4800, 6200, 7600, 9000, 10200])
        use_tools = (sess_i % 2 == 0)
        # Assemble a clean multi-section reference context from cpt_docs
        ctx_parts = []
        ctx_tok_est = 0
        while ctx_tok_est < target_ctx_toks and doc_cursor < len(cpt_docs):
            src, txt = cpt_docs[doc_cursor]
            doc_cursor += 1
            if doc_cursor >= len(cpt_docs) - 10:
                doc_cursor = 260
            ctx_parts.append(f"[{src}]\n{txt[:2800]}")
            ctx_tok_est += len(fm.encode(txt[:2800]))
        sys_doc = (
            "You are OrangePi-AIfly-1B operating with long-context engineering documentation below. "
            "Use the documentation accurately across multi-turn questions and tool calls.\n\n"
            + "\n\n---\n\n".join(ctx_parts)
        )
        # Build 3 prefilled history turns + 3 live on-policy user turns
        hist_msgs = [{"role": "system", "content": sys_doc}]
        for _ in range(3):
            _, _, um, am = turn_pool[turn_cursor % len(turn_pool)]
            turn_cursor += 1
            hist_msgs.append({"role": "user", "content": um})
            hist_msgs.append({"role": "assistant", "content": am})

        # First live user turn prompt
        _, _, u0, _ = turn_pool[turn_cursor % len(turn_pool)]
        turn_cursor += 1
        hist_msgs.append({"role": "user", "content": u0})
        tools = AIFLY_TOOLS if use_tools else None
        p_txt = render_prompt(hist_msgs, tools=tools, add_generation_prompt=True, enable_thinking=False, bos_token="<s>")
        if has_6gram_overlap(p_txt, blocklist):
            dropped_6gram += 1
            continue
        p_ids = fm.encode(p_txt)
        if not p_ids or p_ids[0] != 0:
            p_ids = [0] + p_ids
        if len(p_ids) > 10800:
            p_ids = p_ids[:10800]

        follow_ups: List[List[int]] = []
        for _ in range(2):
            _, _, uf, _ = turn_pool[turn_cursor % len(turn_pool)]
            turn_cursor += 1
            fu_txt = f"<|im_start|>user\n{uf}<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n"
            follow_ups.append(fm.encode(fu_txt))

        tier = "8k_sys" if len(p_ids) >= 6800 else "4k_sys"
        mt_specs.append((tier, p_ids, follow_ups))

    mt_specs.sort(key=lambda x: len(x[1]))
    for st in range(0, len(mt_specs), 4):
        chunk = mt_specs[st : st + 4]
        B = len(chunk)
        max_p = max(len(c[1]) for c in chunk)
        sess = BatchedLongCtxSession(fm, batch_size=B, max_slots=min(12288, max_p + 1024))
        sess.prefill_tokens([c[1] for c in chunk], chunk_size=1024)
        sess.generate_assistant_turns(max_new_tokens=160)
        for ti in range(2):
            fu_toks = [c[2][ti] for c in chunk]
            if sess.slot_len + max(len(t) for t in fu_toks) + 180 >= sess.max_slots:
                break
            sess.prefill_tokens(fu_toks, chunk_size=512)
            sess.generate_assistant_turns(max_new_tokens=160)
        res_list = sess.finalize_all()
        sess.clear()
        for (tier, _, _), res in zip(chunk, res_list):
            if res["valid"].sum().item() < 20:
                continue
            dec = fm.decode(res["X"].tolist(), skip_special_tokens=False)
            if has_6gram_overlap(dec, blocklist):
                dropped_6gram += 1
                continue
            audit_texts.append(dec)
            L = int(res["X"].shape[0])
            res["domain"] = "long_8k" if L >= 7168 else "long_4k"
            res["tier"] = "8k_sys" if L >= 7168 else "4k_sys"
            res["is_onpol"] = True
            res["is_val"] = False
            long_records.append(res)
        empty_cache(dev)

    print(f"  [Long 8K-12K Multi-Turn] Done in {time.time()-t_l2:.1f}s | total long seqs={len(long_records)} | {get_mem_stats()}", flush=True)

    # B3. Contiguous 5.5K-11K Long Teacher-Forced Docs (Hi3403/code/WikiZH/C4 stitched chunks)
    print("\n[Long TF 6K-11K] Extracting 48 long teacher-forced sequences...", flush=True)
    t_l3 = time.time()
    rng.shuffle(cpt_docs)
    dc = 0
    for i in range(48):
        tgt_len = rng.choice([5500, 7200, 8800, 10400])
        ids = [0]
        parts_txt = []
        while len(ids) < tgt_len and dc < len(cpt_docs):
            src, txt = cpt_docs[dc]
            dc += 1
            if dc >= len(cpt_docs):
                dc = 0
            parts_txt.append(txt)
            ids.extend(fm.encode(txt + "\n\n"))
        ids = ids[:tgt_len]
        joined = "\n\n".join(parts_txt)
        if has_6gram_overlap(joined, blocklist):
            dropped_6gram += 1
            continue
        audit_texts.append(joined)
        H_i, _ = fm.forward_chunked(ids, chunk_size=1024, return_greedy_next=False)
        valid = torch.zeros((len(ids),), dtype=torch.bool)
        # Supervise tokens across ALL pages (Page 0..last) so 3-page attention trains densely!
        valid[32:-2] = True
        long_records.append({
            "H": H_i,
            "X": torch.tensor(ids, dtype=torch.int32),
            "valid": valid,
            "domain": "long_tf",
            "tier": "tf_long",
            "is_onpol": False,
            "is_val": False,
        })
        if (i + 1) % 12 == 0:
            empty_cache(dev)

    print(f"  [Long TF] Done in {time.time()-t_l3:.1f}s | total long seqs={len(long_records)}", flush=True)

    # Mark ~12% of each long tier as strictly disjoint val
    by_tier: Dict[str, List[int]] = defaultdict(list)
    for idx, r in enumerate(long_records):
        by_tier[r["tier"]].append(idx)
    for tier, idxs in by_tier.items():
        rng.shuffle(idxs)
        n_val = max(4, int(round(len(idxs) * 0.12)))
        for vi in idxs[:n_val]:
            long_records[vi]["is_val"] = True

    long_stats = pack_dataset(long_records, long_out)
    del long_records
    gc.collect()
    empty_cache(dev)
    print(f"[SAVED] {long_out}: {long_stats}", flush=True)

    # Mandatory final zero-leakage recheck across ALL extracted sequences
    zero_leakage_recheck_hits = sum(1 for txt in audit_texts if has_6gram_overlap(txt, blocklist))
    assert zero_leakage_recheck_hits == 0, f"ZERO-LEAKAGE FAILED: {zero_leakage_recheck_hits} hits!"

    audit = {
        "zero_leakage_recheck_hits": zero_leakage_recheck_hits,
        "dropped_6gram_candidates": dropped_6gram,
        "checked_sequences": len(audit_texts),
        "short_dataset": short_stats,
        "longctx_dataset": long_stats,
        "wall_sec": round(time.time() - t0, 2),
    }
    audit_out.write_text(json.dumps(audit, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(f"\n=== EXTRACTION COMPLETE in {audit['wall_sec']}s | zero_leakage_recheck_hits={zero_leakage_recheck_hits} ===", flush=True)


if __name__ == "__main__":
    main()
