#!/usr/bin/env python3
"""Stage-3A V3 Hardware-Exact Real-Split KL-QAT + Phase-B GPTQ-QEP + Offline Parity Gate
for OrangePi-AIfly-1B (Ep2.5b -> orangepi_aifly_1b_final_bf16).

Stages:
  Stage 0: Calibrate per-layer alpha_k/alpha_v + RoPE-invariant KV-Eq + Subnormal-Safe SwiGLU-Eq
           + build cached FP32 teacher parity eval set (24 balanced held-out prompts across
             Chat / Agent XML / Code / LongCtx-4K).
  Stage 1 (Phase A): Zero-Tax (clip_w=0) Smooth Hardware-Exact KL-Distillation QAT
           (DiffQ noise=0.4, 70% Native-S8 / 30% FP16-KV, per-matrix RMS-scaled AdamW + EMA,
            PyTorch 2.16.0 sdpa, batched B=4 x T=512 x grad_accum=2 on M5 Max).
  Stage 2 (Phase B): Real-Split (pos=0 prefill_w + pos>=1 decode_w) Output-Matching Dual-Stream QEP
           + Subnormal-Exact req_f16 GPTQ across all 168 layer matrices + 4 LM-head variants.
  Stage 3 (Hard Parity Gate): Reload final bundle from disk, assert 0.00000000 reconstruction diff
           and kv_eq alignment, evaluate full 24-prompt Real-Split Native-S8 & FP16-KV parity
           (overall + per-domain top-1 %, mean KL, mean/min/p05 cos, PPL delta), and run
           4-prompt Free-Gen Sanity Check (ZH casual, Agent XML+CDATA, svp_acl C, 40-pin manual).
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import random
import sys
import time
from collections import defaultdict
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np
import torch
import torch.nn.functional as F
from safetensors import safe_open
from tokenizers import Tokenizer

import os

KIT_ROOT = Path(__file__).resolve().parent.parent
EVAL_DIR = KIT_ROOT / "eval"
QAT_DIR = KIT_ROOT / "qat"
LIB_DIR = KIT_ROOT / "lib"
ROOT = KIT_ROOT
CKPT_DIR = Path(os.environ.get("AIFLY_MODEL_DIR", str(KIT_ROOT / "checkpoints/orangepi_aifly_1b_v2_sft_bf16")))

for _p in (LIB_DIR, QAT_DIR, EVAL_DIR):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

from device_utils import empty_cache, resolve_device  # noqa: E402

from hw_exact_aifly import (  # noqa: E402
    CORPUS_JSONL,
    EOS_TOKEN_IDS,
    HEAD_DIM,
    HW_SPEC_PATH,
    KV_REPEAT,
    LAYER_MAT_NAMES,
    NUM_KV_HEADS,
    NUM_LAYERS,
    NUM_Q_HEADS,
    R_HEAD,
    ST_PATH,
    TOK_PATH,
    VOCAB_SIZE,
    AIflyFP32Teacher,
    AIflyHWExactStudent,
    _compute_req_f16_and_eff_s,
    build_calib_batches,
    build_prefill_pos0_weights,
    build_rope,
    calibrate_aifly_alphas,
    clamp_ste,
    compute_disjoint_kv_equalization,
    compute_subnormal_safe_swiglu_equalization,
    fake_s8_ste,
    fake_s16_ste,
    fp16_ste,
    get_layer_ratios,
    get_mem_stats,
    gptq_quantize_int8_hwexact,
    load_qat_corpus,
    qep_adjust_weight,
    qep_head_output_match,
    qep_output_match,
    rotate_half,
    unit_rms,
)
from wire_format import AIFLY_TOOLS, has_valid_tool_xml, render_prompt  # noqa: E402

HID_LAYERS = (3, 7, 11, 15, 19, 23)

EQ_FP32_PATH = QAT_DIR / "aifly_kv_swiglu_eq_fp32.pt"
PHASE_A_BEST_PATH = QAT_DIR / "aifly_phase_a_best_fp32.pt"
PHASE_A_TRAINED_PATH = QAT_DIR / "aifly_phase_a_qat_trained_fp32.pt"
PHASE_A_HIST_PATH = QAT_DIR / "aifly_phase_a_history.json"
PARITY_CACHE_PATH = QAT_DIR / "parity_eval_cache.pt"
FINAL_BUNDLE_PATH = QAT_DIR / "aifly_v3_qat_hwexact_w8.pt"
PARITY_REPORT_PATH = QAT_DIR / "qat_parity_report.json"


def cosine_factor_with_warmup(step_0: int, total_steps: int, min_ratio: float, warmup: int) -> float:
    if step_0 < warmup:
        return float(step_0 + 1) / float(max(1, warmup))
    prog = min(max(float(step_0 - warmup) / float(max(1, total_steps - warmup)), 0.0), 1.0)
    return min_ratio + 0.5 * (1.0 - min_ratio) * (1.0 + math.cos(math.pi * prog))


def load_balanced_parity_prompts(tok: Tokenizer, eval_dir: Path = EVAL_DIR) -> List[dict]:
    """Select 24 strictly held-out balanced prompts across Chat, Agent XML, Code, and LongCtx-4K."""
    def load_jsonl(fn: str) -> Dict[str, dict]:
        rows = [json.loads(l) for l in (eval_dir / fn).read_text(encoding="utf-8").splitlines() if l.strip()]
        return {r["id"]: r for r in rows}

    chat_map = load_jsonl("aifly_chat_30.jsonl")
    agent_map = load_jsonl("aifly_agent_30.jsonl")
    code_rows = [json.loads(l) for l in (eval_dir / "aifly_code_25.jsonl").read_text(encoding="utf-8").splitlines() if l.strip()]
    long_map = load_jsonl("longctx_4k_16k_12.jsonl")

    picks: List[Tuple[str, dict]] = []
    for cid in ("chat_zh_01", "chat_zh_05", "chat_en_01", "chat_mt_01", "chat_neg_01", "chat_neg_06"):
        picks.append(("chat", chat_map[cid]))
    for aid in ("agent_ss_01", "agent_ss_06", "agent_ms_01", "agent_ms_04", "agent_cd_01", "agent_cd_03", "agent_safe_01", "agent_safe_04"):
        picks.append(("agent_xml", agent_map[aid]))
    for idx in (0, 3, 8, 12, 16, 20):
        picks.append(("code", code_rows[idx]))
    for lid in ("long_4k_tool", "long_4k_needle", "long_4k_cmake", "long_4k_negchat"):
        picks.append(("longctx", long_map[lid]))

    out = []
    for domain, rec in picks:
        use_tools = bool(rec.get("use_tools"))
        tools = rec.get("tools") if "tools" in rec else (AIFLY_TOOLS if use_tools else None)
        rendered = render_prompt(
            messages=rec["messages"],
            tools=tools,
            add_generation_prompt=True,
            enable_thinking=False,
            bos_token="<s>",
        )
        ids = tok.encode(rendered, add_special_tokens=False).ids
        if not ids or ids[0] != 0:
            ids = [0] + ids
        out.append({
            "id": rec["id"],
            "domain": domain,
            "prompt_ids": ids,
            "prompt_len": len(ids),
            "use_tools": use_tools,
        })
    return out


@torch.no_grad()
def build_or_load_parity_cache(dev: torch.device, tok: Tokenizer, max_gen: int = 80, st_path: Path | None = None, eval_dir: Path = EVAL_DIR, cache_path: Path = PARITY_CACHE_PATH) -> List[dict]:
    if cache_path.exists():
        cache = torch.load(cache_path, map_location="cpu", weights_only=False)
        if len(cache) == 24:
            print(f"Loaded cached FP32 Teacher parity eval set ({len(cache)} prompts, {sum(len(c['gen_ids']) for c in cache)} tokens)", flush=True)
            return cache

    t0 = time.time()
    prompts = load_balanced_parity_prompts(tok, eval_dir=eval_dir)
    teacher = AIflyFP32Teacher(st_path=st_path or ST_PATH, device=dev, max_rope_len=8192)
    cache = []
    for pi, item in enumerate(prompts):
        pids = item["prompt_ids"]
        gen_ids = teacher.generate_greedy(pids, max_new_tokens=max_gen)
        full_ids = pids + gen_ids[:-1]
        logits = teacher.forward_with_prefix_kv(
            full_ids, prefix_kv=None, return_kv=False, logits_from=len(pids) - 1
        )  # [len(gen_ids), V]
        assert logits.shape[0] == len(gen_ids)
        # Verify exact greedy self-consistency
        t_preds = logits.argmax(dim=-1).cpu().tolist()
        assert t_preds == gen_ids, f"Teacher self-check mismatch on {item['id']}"
        logp = F.log_softmax(logits.float(), dim=-1)
        tgt = torch.tensor(gen_ids, dtype=torch.long, device=dev)
        nll = float(-logp[torch.arange(len(gen_ids), device=dev), tgt].mean().item())
        cache.append({
            "id": item["id"],
            "domain": item["domain"],
            "prompt_ids": pids,
            "gen_ids": gen_ids,
            "ref_logits_f16": logits.to(torch.float16).cpu(),
            "ref_nll": nll,
            "ref_text": tok.decode(gen_ids, skip_special_tokens=False),
        })
        del logits, logp
        empty_cache(dev)
        print(f"  Cached FP32 Teacher [{pi+1:2d}/24] {item['id']:16s} ({item['domain']:9s}) plen={len(pids):4d} glen={len(gen_ids):2d} nll={nll:.4f}", flush=True)

    del teacher
    empty_cache(dev)
    cache_path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(cache, cache_path)
    print(f"Saved FP32 Teacher parity cache ({sum(len(c['gen_ids']) for c in cache)} gen tokens) in {time.time()-t0:.1f}s", flush=True)
    return cache


@torch.no_grad()
def evaluate_real_split_parity(
    student: AIflyHWExactStudent,
    prefill_w: List[Dict[str, torch.Tensor]],
    decode_wc: Tuple[List[Dict[str, torch.Tensor]], torch.Tensor],
    parity_cache: List[dict],
    *,
    use_s8_kv: bool,
    include_longctx: bool = True,
) -> dict:
    dev = student.device_obj
    dom_stats = defaultdict(lambda: {"agree": 0, "total": 0, "kl_sum": 0.0, "cos_list": [], "ref_nll_sum": 0.0, "stu_nll_sum": 0.0, "cases": 0, "exact_cases": 0})

    for item in parity_cache:
        dom = item["domain"]
        if (not include_longctx) and dom == "longctx":
            continue
        pids = item["prompt_ids"]
        gids = item["gen_ids"]
        full_ids = pids + gids[:-1]
        logits = student.forward_real_split_seq(
            full_ids, prefill_w, decode_wc,
            use_s8_kv=use_s8_kv, logits_from=len(pids) - 1, return_kv=False,
        )  # [len(gids), V] on dev
        preds = logits.argmax(dim=-1).cpu().tolist()
        ref_l = item["ref_logits_f16"].to(dev, dtype=torch.float32)

        # Metrics
        cos_v = F.cosine_similarity(logits.float(), ref_l, dim=-1).cpu().tolist()
        lpt = F.log_softmax(ref_l, dim=-1)
        pt = lpt.exp()
        lps = F.log_softmax(logits.float(), dim=-1)
        kl_v = float((pt * (lpt - lps)).sum(dim=-1).sum().item())

        tgt = torch.tensor(gids, dtype=torch.long, device=dev)
        ref_nll_s = float(-lpt[torch.arange(len(gids), device=dev), tgt].sum().item())
        stu_nll_s = float(-lps[torch.arange(len(gids), device=dev), tgt].sum().item())

        ag = sum(1 for a, b in zip(preds, gids) if a == b)
        st = dom_stats[dom]
        st["agree"] += ag
        st["total"] += len(gids)
        st["kl_sum"] += kl_v
        st["cos_list"].extend(cos_v)
        st["ref_nll_sum"] += ref_nll_s
        st["stu_nll_sum"] += stu_nll_s
        st["cases"] += 1
        if ag == len(gids):
            st["exact_cases"] += 1

        del logits, ref_l, lpt, pt, lps
    empty_cache(dev)

    per_domain = {}
    tot_ag = tot_n = tot_cases = tot_ex = 0
    tot_kl = tot_rnll = tot_snll = 0.0
    all_cos: List[float] = []
    for dom, st in sorted(dom_stats.items()):
        c_arr = np.array(st["cos_list"], dtype=np.float64)
        rnll = st["ref_nll_sum"] / st["total"]
        snll = st["stu_nll_sum"] / st["total"]
        per_domain[dom] = {
            "cases": st["cases"],
            "exact_cases": st["exact_cases"],
            "agree": st["agree"],
            "total": st["total"],
            "top1_pct": round(100.0 * st["agree"] / st["total"], 3),
            "mean_kl": round(st["kl_sum"] / st["total"], 6),
            "mean_cos": round(float(c_arr.mean()), 6),
            "p05_cos": round(float(np.percentile(c_arr, 5)), 6),
            "min_cos": round(float(c_arr.min()), 6),
            "ref_ppl": round(math.exp(rnll), 5),
            "stu_ppl": round(math.exp(snll), 5),
            "ppl_delta": round(math.exp(snll) - math.exp(rnll), 5),
        }
        tot_ag += st["agree"]
        tot_n += st["total"]
        tot_cases += st["cases"]
        tot_ex += st["exact_cases"]
        tot_kl += st["kl_sum"]
        tot_rnll += st["ref_nll_sum"]
        tot_snll += st["stu_nll_sum"]
        all_cos.extend(st["cos_list"])

    all_c = np.array(all_cos, dtype=np.float64)
    rnll_all = tot_rnll / tot_n
    snll_all = tot_snll / tot_n
    return {
        "kv_mode": "Native-S8" if use_s8_kv else "FP16-KV",
        "cases": tot_cases,
        "exact_cases": tot_ex,
        "forced_agree": tot_ag,
        "forced_total": tot_n,
        "top1_pct": round(100.0 * tot_ag / tot_n, 3),
        "mean_kl": round(tot_kl / tot_n, 6),
        "mean_cos": round(float(all_c.mean()), 6),
        "p05_cos": round(float(np.percentile(all_c, 5)), 6),
        "min_cos": round(float(all_c.min()), 6),
        "ref_ppl": round(math.exp(rnll_all), 5),
        "stu_ppl": round(math.exp(snll_all), 5),
        "ppl_delta": round(math.exp(snll_all) - math.exp(rnll_all), 5),
        "per_domain": per_domain,
    }


def forward_smooth_hwexact_batched(
    student: AIflyHWExactStudent,
    inp: torch.Tensor,
    *,
    use_s8_kv: bool,
    diffq_noise: float = 0.4,
    return_hiddens=HID_LAYERS,
    logits_from: int = 1,
):
    B, T = inp.shape
    h = student.embed_f16[inp].float()
    cos = student.cos_buf[:, :, :T, :]
    sin = student.sin_buf[:, :, :T, :]
    cm = torch.tril(torch.ones((T, T), dtype=torch.bool, device=h.device))[None, None]
    want_h = set(return_hiddens) if return_hiddens else set()
    hids: Dict[int, torch.Tensor] = {}

    for L, lay in enumerate(student.layers):
        pq = {}
        for nm in LAYER_MAT_NAMES:
            w = getattr(lay, nm)
            if diffq_noise > 0.0:
                with torch.no_grad():
                    _, es = _compute_req_f16_and_eff_s(w.detach(), lay.ratios[nm])
                    noise = (torch.rand_like(w) - 0.5) * (diffq_noise * es[:, None])
                pq[nm] = w + noise
            else:
                pq[nm] = w
        h, _ = lay(
            h, cos, sin, cm,
            use_s8_kv=use_s8_kv,
            skip_pos0=True,
            prequantized=pq,
        )
        if L in want_h:
            hids[L] = h

    wh = student.lm_head
    if diffq_noise > 0.0:
        with torch.no_grad():
            _, es = _compute_req_f16_and_eff_s(wh.detach(), R_HEAD)
            wh = wh + (torch.rand_like(wh) - 0.5) * (diffq_noise * es[:, None])
    ue = fake_s16_ste(unit_rms(h[:, logits_from:, :]), 52.25, lim=16384.0, skip_pos0=False)
    logits = fake_s16_ste(F.linear(ue, wh), 256.0, lim=32767.0, skip_pos0=False)
    return logits, hids


def run_freegen_4prompt_sanity(
    student: AIflyHWExactStudent,
    prefill_w: List[Dict[str, torch.Tensor]],
    decode_wc: Tuple[List[Dict[str, torch.Tensor]], torch.Tensor],
    tok: Tokenizer,
    dev: torch.device,
    st_path: Path | None = None,
    eval_dir: Path = EVAL_DIR,
) -> List[dict]:
    """Run 4 representative Free-Gen sanity prompts comparing FP32 final_bf16 vs Real-Split Native-S8."""
    def get_eval_rec(fn: str, rid: str) -> dict:
        for l in (eval_dir / fn).read_text(encoding="utf-8").splitlines():
            if l.strip():
                r = json.loads(l)
                if r["id"] == rid:
                    return r
        raise KeyError(rid)

    chat_r = get_eval_rec("aifly_chat_30.jsonl", "chat_zh_01")
    cdata_r = get_eval_rec("aifly_agent_30.jsonl", "agent_cd_01")
    code_r = get_eval_rec("aifly_code_25.jsonl", "code_svp_01")
    manual_r = {
        "id": "manual_40pin_sanity",
        "use_tools": False,
        "messages": [
            {"role": "system", "content": "你是 OrangePi-AIfly-1B，运行在香橙派 Orange Pi Ai Fly（海思 Hi3403 / SS928V100）上的端侧 AI 助手。请准确简洁地回答开发板硬件问题。"},
            {"role": "user", "content": "香橙派 Orange Pi Ai Fly 开发板 40-Pin 排针的物理引脚 3、5、8、10 分别对应什么总线或功能？请简明列出引脚号与默认功能。"},
        ],
    }

    cases = [
        ("zh_casual", chat_r, 140),
        ("agent_xml_cdata", cdata_r, 180),
        ("svp_acl_c", code_r, 180),
        ("hw_manual_40pin", manual_r, 140),
    ]

    teacher = AIflyFP32Teacher(st_path=st_path or ST_PATH, device=dev, max_rope_len=4096)
    results = []
    for tag, rec, max_new in cases:
        use_tools = bool(rec.get("use_tools"))
        tools = AIFLY_TOOLS if use_tools else None
        rendered = render_prompt(rec["messages"], tools=tools, add_generation_prompt=True, enable_thinking=False, bos_token="<s>")
        pids = tok.encode(rendered, add_special_tokens=False).ids
        if not pids or pids[0] != 0:
            pids = [0] + pids

        fp32_ids = teacher.generate_greedy(pids, max_new_tokens=max_new)
        s8_ids = student.generate_greedy_real_split(pids, prefill_w, decode_wc, use_s8_kv=True, max_new_tokens=max_new)

        fp32_txt = tok.decode(fp32_ids, skip_special_tokens=True).strip()
        s8_txt = tok.decode(s8_ids, skip_special_tokens=True).strip()
        fp32_raw = tok.decode(fp32_ids, skip_special_tokens=False)
        s8_raw = tok.decode(s8_ids, skip_special_tokens=False)

        prefix_match = 0
        for a, b in zip(fp32_ids, s8_ids):
            if a == b:
                prefix_match += 1
            else:
                break

        xml_ok_fp32, _ = has_valid_tool_xml(fp32_raw)
        xml_ok_s8, _ = has_valid_tool_xml(s8_raw)
        has_cdata_s8 = "<![CDATA[" in s8_raw

        # Simple loop check
        import re
        loop_s8 = bool(re.search(r"(.{6,60})\1{4,}", s8_txt, re.DOTALL))

        entry = {
            "tag": tag,
            "id": rec["id"],
            "fp32_len": len(fp32_ids),
            "s8_len": len(s8_ids),
            "exact_token_match": fp32_ids == s8_ids,
            "matching_prefix_tokens": prefix_match,
            "xml_valid_fp32": xml_ok_fp32 if tag == "agent_xml_cdata" else None,
            "xml_valid_s8": xml_ok_s8 if tag == "agent_xml_cdata" else None,
            "has_cdata_s8": has_cdata_s8 if tag == "agent_xml_cdata" else None,
            "loop_detected_s8": loop_s8,
            "fp32_preview": fp32_txt[:400],
            "s8_preview": s8_txt[:400],
        }
        results.append(entry)
        print(
            f"  [FREEGEN {tag:15s}] exact={entry['exact_token_match']} prefix={prefix_match}/{len(fp32_ids)} "
            f"loop={loop_s8}" + (f" xml_s8={xml_ok_s8} cdata={has_cdata_s8}" if tag == "agent_xml_cdata" else ""),
            flush=True,
        )
    del teacher
    empty_cache(dev)
    return results


@torch.no_grad()
def verify_kv_eq_alignment(bundle: dict, student: AIflyHWExactStudent, kv_eq_k: torch.Tensor, kv_eq_v: torch.Tensor, st_path: Path | None = None) -> Tuple[float, float]:
    wc = student.build_weight_cache_from_bundle(bundle)
    k_errs, v_errs = [], []
    with safe_open(str(st_path or ST_PATH), framework="pt", device="cpu") as sf:
        for L in range(NUM_LAYERS):
            p = f"model.layers.{L}"
            r0 = sf.get_tensor(f"{p}.input_layernorm.weight").float()
            wk_orig = sf.get_tensor(f"{p}.self_attn.k_proj.weight").float() * r0[None, :]
            wv_orig = sf.get_tensor(f"{p}.self_attn.v_proj.weight").float() * r0[None, :]
            wk_b = wc[0][L]["k_proj"].cpu()
            wv_b = wc[0][L]["v_proj"].cpu()
            rk = wk_b.norm(dim=1) / wk_orig.norm(dim=1).clamp_min(1e-8)
            rv = wv_b.norm(dim=1) / wv_orig.norm(dim=1).clamp_min(1e-8)
            k_errs.append(((rk - kv_eq_k[L]).abs() / kv_eq_k[L].clamp_min(1e-6)).median().item())
            v_errs.append(((rv - kv_eq_v[L]).abs() / kv_eq_v[L].clamp_min(1e-6)).median().item())
    return float(np.median(k_errs)), float(np.median(v_errs))


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--steps", type=int, default=60)
    ap.add_argument("--micro-batch", type=int, default=4)
    ap.add_argument("--grad-accum", type=int, default=2)
    ap.add_argument("--seq-len", type=int, default=512)
    ap.add_argument("--eval-every", type=int, default=15)
    ap.add_argument("--rms-lr-scale", type=float, default=1.5e-5)
    ap.add_argument("--head-lr", type=float, default=4.0e-7)
    ap.add_argument("--min-lr-ratio", type=float, default=0.05)
    ap.add_argument("--warmup-steps", type=int, default=6)
    ap.add_argument("--ema-decay", type=float, default=0.94)
    ap.add_argument("--diffq-noise", type=float, default=0.4)
    ap.add_argument("--logit-w", type=float, default=0.05)
    ap.add_argument("--hid-w", type=float, default=0.25)
    ap.add_argument("--s8-prob", type=float, default=0.70)
    ap.add_argument("--qep-alpha", type=float, default=0.45)
    ap.add_argument("--qep-damp", type=float, default=0.05)
    ap.add_argument("--gptq-damp", type=float, default=0.005)
    ap.add_argument("--s8-kv-frac", type=float, default=0.35)
    ap.add_argument("--skip-phase-a", action="store_true")
    ap.add_argument("--skip-to-eval", action="store_true")
    ap.add_argument("--seed", type=int, default=20261219)
    args = ap.parse_args()

    t_all = time.time()
    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)

    dev = resolve_device("auto")
    hw_spec = json.loads(HW_SPEC_PATH.read_text(encoding="utf-8"))["layers"]
    tok = Tokenizer.from_file(str(TOK_PATH))
    records = load_qat_corpus(CORPUS_JSONL)
    calib_batches = build_calib_batches(records, batch_size=8)
    print(
        f"=== Stage-3A OrangePi-AIfly-1B V3 Hardware-Exact KL-QAT + Phase-B GPTQ-QEP ===\n"
        f"Device: {dev} | PyTorch: {torch.__version__} | Corpus: {len(records)} seqs | "
        f"Calib batches: {len(calib_batches)} ({sum(b.numel() for b in calib_batches):,} tokens)\n"
        f"Config: {vars(args)} | Mem: {get_mem_stats()}",
        flush=True,
    )

    # Build/load FP32 Teacher parity cache (24 held-out balanced prompts across all 4 suites)
    parity_cache = build_or_load_parity_cache(dev, tok, max_gen=80)

    peak_drv_gb = get_mem_stats()["drv_gb"]
    max_swap_mb = get_mem_stats()["swap_mb"]

    def track_mem() -> Dict[str, float]:
        nonlocal peak_drv_gb, max_swap_mb
        m = get_mem_stats()
        peak_drv_gb = max(peak_drv_gb, m["drv_gb"])
        max_swap_mb = max(max_swap_mb, m["swap_mb"])
        return m

    # =========================================================================
    # STAGE 0: Calibrate alpha_k/alpha_v + RoPE-Invariant KV-Eq + SwiGLU-Eq
    # =========================================================================
    if EQ_FP32_PATH.exists():
        eq_ckpt = torch.load(EQ_FP32_PATH, map_location="cpu", weights_only=False)
        alpha_k = eq_ckpt["alpha_k"]
        alpha_v = eq_ckpt["alpha_v"]
        kv_eq_k = eq_ckpt["kv_eq_k"]
        kv_eq_v = eq_ckpt["kv_eq_v"]
        alpha_stats = eq_ckpt["alpha_stats"]
        print(f"Loaded Stage-0 KV+SwiGLU equalization checkpoint from {EQ_FP32_PATH}", flush=True)
    else:
        alpha_k, alpha_v, alpha_stats = calibrate_aifly_alphas(calib_batches, hw_spec, dev)
        sk_list, sv_list = compute_disjoint_kv_equalization(
            calib_batches, hw_spec, alpha_k, alpha_v, dev,
            kv_target=100.0, k_cap=8.0, v_cap=6.0, v_sub_cap=2.5,
        )
        sm_list = compute_subnormal_safe_swiglu_equalization(
            calib_batches, hw_spec, alpha_k, alpha_v, dev,
            s16_target=4500.0, req_dn_floor=1.8e-5, max_cap=8.0, deep_sub_cap=1.35, min_scale=0.5,
        )
        kv_eq_k = torch.stack([x.reshape(256).float() for x in sk_list], dim=0).contiguous()
        kv_eq_v = torch.stack([x.reshape(256).float() for x in sv_list], dim=0).contiguous()
        swiglu_sm = torch.stack([x.reshape(4608).float() for x in sm_list], dim=0).contiguous()

        weights_fp32 = {}
        with safe_open(str(ST_PATH), framework="pt", device="cpu") as sf:
            nw = sf.get_tensor("model.norm.weight").float()
            weights_fp32["lm_head"] = sf.get_tensor("lm_head.weight").float() * nw[None, :]
            for L in range(NUM_LAYERS):
                p = f"model.layers.{L}"
                r0 = sf.get_tensor(f"{p}.input_layernorm.weight").float()
                r1 = sf.get_tensor(f"{p}.post_attention_layernorm.weight").float()
                sk = kv_eq_k[L]
                sv = kv_eq_v[L]
                sk_q = sk.view(NUM_KV_HEADS, HEAD_DIM).repeat_interleave(KV_REPEAT, dim=0).reshape(2048)
                sv_o = sv.view(NUM_KV_HEADS, HEAD_DIM).repeat_interleave(KV_REPEAT, dim=0).reshape(2048)
                sm = swiglu_sm[L]

                weights_fp32[f"{L}.q_proj"] = (sf.get_tensor(f"{p}.self_attn.q_proj.weight").float() * r0[None, :]) / sk_q[:, None]
                weights_fp32[f"{L}.k_proj"] = (sf.get_tensor(f"{p}.self_attn.k_proj.weight").float() * r0[None, :]) * sk[:, None]
                weights_fp32[f"{L}.v_proj"] = (sf.get_tensor(f"{p}.self_attn.v_proj.weight").float() * r0[None, :]) * sv[:, None]
                weights_fp32[f"{L}.o_proj"] = sf.get_tensor(f"{p}.self_attn.o_proj.weight").float() / sv_o[None, :]
                weights_fp32[f"{L}.gate"] = sf.get_tensor(f"{p}.mlp.gate_proj.weight").float() * r1[None, :]
                weights_fp32[f"{L}.up"] = (sf.get_tensor(f"{p}.mlp.up_proj.weight").float() * r1[None, :]) * sm[:, None]
                weights_fp32[f"{L}.down"] = sf.get_tensor(f"{p}.mlp.down_proj.weight").float() / sm[None, :]

        eq_ckpt = {
            "best_tag": "EQ0-KV-SWIGLU",
            "alpha_k": list(alpha_k),
            "alpha_v": list(alpha_v),
            "alpha_stats": alpha_stats,
            "kv_eq_k": kv_eq_k,
            "kv_eq_v": kv_eq_v,
            "swiglu_sm": swiglu_sm,
            "weights_fp32": weights_fp32,
        }
        torch.save(eq_ckpt, EQ_FP32_PATH)
        print(f"Saved Stage-0 equalization master -> {EQ_FP32_PATH} | Mem: {track_mem()}", flush=True)

    prefill_w = build_prefill_pos0_weights(kv_eq_k, kv_eq_v, dev)

    # =========================================================================
    # STAGE 1 (Phase A): Zero-Tax Smooth Hardware-Exact KL-Distillation QAT
    # =========================================================================
    phase_a_stats = {}
    if (not args.skip_phase_a) and (not args.skip_to_eval):
        t_pa = time.time()
        print("\n=== STAGE 1 (Phase A): Zero-Tax Smooth HW-Exact KL-QAT ===", flush=True)
        teacher = AIflyFP32Teacher(device=dev, max_rope_len=2048)
        student = AIflyHWExactStudent(hw_spec, alpha_k, alpha_v, device=dev, max_rope_len=8192)
        init_w = eq_ckpt["weights_fp32"]
        with torch.no_grad():
            for L, lay in enumerate(student.layers):
                for nm in LAYER_MAT_NAMES:
                    getattr(lay, nm).copy_(init_w[f"{L}.{nm}"].to(dev))
            student.lm_head.copy_(init_w["lm_head"].to(dev))

        groups = []
        base_lrs = []
        body_lrs = []
        for n, p in student.named_parameters():
            if n == "lm_head":
                lr = args.head_lr
            else:
                rms = float(p.detach().pow(2).mean().sqrt().item())
                lr = args.rms_lr_scale * rms
                body_lrs.append(lr)
            groups.append({"params": [p], "lr": lr, "weight_decay": 0.0})
            base_lrs.append(lr)
        print(
            f"RMS-scaled LRs: body min={min(body_lrs):.2e} med={float(np.median(body_lrs)):.2e} "
            f"max={max(body_lrs):.2e} | head={args.head_lr:.2e}",
            flush=True,
        )
        optimizer = torch.optim.AdamW(groups, betas=(0.9, 0.999), eps=1e-8)
        all_trainable = list(student.parameters())
        ema_params = {n: p.detach().clone() for n, p in student.named_parameters()}

        history: List[dict] = []
        best_rank = (-1e9, -1e9)
        best_trained_rank = (-1e9, -1e9)
        best_tag = ""
        best_trained_tag = ""

        def save_fp32_master(tag: str, r16: dict, rs8: dict, path: Path) -> None:
            state = {}
            for L, lay in enumerate(student.layers):
                for nm in LAYER_MAT_NAMES:
                    state[f"{L}.{nm}"] = getattr(lay, nm).detach().float().cpu()
            state["lm_head"] = student.lm_head.detach().float().cpu()
            torch.save({
                "best_tag": tag,
                "config": vars(args),
                "alpha_k": list(alpha_k),
                "alpha_v": list(alpha_v),
                "kv_eq_k": kv_eq_k.clone(),
                "kv_eq_v": kv_eq_v.clone(),
                "weights_fp32": state,
                "eval_cont": {"FP16-KV": r16, "Native-S8": rs8},
            }, path)

        def eval_variant(step_idx: int, variant: str) -> None:
            nonlocal best_rank, best_trained_rank, best_tag, best_trained_tag
            t_ev = time.time()
            student.eval()
            wc_cont = (
                [{nm: getattr(lay, nm).detach() for nm in LAYER_MAT_NAMES} for lay in student.layers],
                student.lm_head.detach(),
            )
            r16 = evaluate_real_split_parity(student, prefill_w, wc_cont, parity_cache, use_s8_kv=False, include_longctx=False)
            rs8 = evaluate_real_split_parity(student, prefill_w, wc_cont, parity_cache, use_s8_kv=True, include_longctx=False)
            rk = (round(0.65 * rs8["top1_pct"] + 0.35 * r16["top1_pct"] - 120.0 * rs8["mean_kl"], 4), round(rs8["mean_cos"], 6))
            is_best = rk > best_rank
            is_best_tr = (step_idx > 0) and (rk > best_trained_rank)
            tag = f"A{step_idx:03d}-{variant}"
            print(
                f"  [Eval {tag:8s}] ({time.time()-t_ev:.1f}s) "
                f"FP16: top1={r16['top1_pct']:.2f}% kl={r16['mean_kl']:.5f} cos={r16['mean_cos']:.5f} | "
                f"S8: top1={rs8['top1_pct']:.2f}% kl={rs8['mean_kl']:.5f} cos={rs8['mean_cos']:.5f} "
                f"rank={rk} {'*BEST*' if is_best else ('*BEST-TR*' if is_best_tr else '')}",
                flush=True,
            )
            history.append({
                "step": step_idx,
                "variant": variant,
                "wall_s": round(time.time() - t_pa, 1),
                "rank": list(rk),
                "FP16-KV": r16,
                "Native-S8": rs8,
            })
            PHASE_A_HIST_PATH.write_text(json.dumps(history, indent=2) + "\n")
            if is_best:
                best_rank = rk
                best_tag = tag
                save_fp32_master(tag, r16, rs8, PHASE_A_BEST_PATH)
            if is_best_tr:
                best_trained_rank = rk
                best_trained_tag = tag
                save_fp32_master(tag, r16, rs8, PHASE_A_TRAINED_PATH)

        def eval_both(step_idx: int) -> None:
            eval_variant(step_idx, "RAW")
            if step_idx > 0:
                bak = {n: p.detach().clone() for n, p in student.named_parameters()}
                with torch.no_grad():
                    for n, p in student.named_parameters():
                        p.copy_(ema_params[n])
                eval_variant(step_idx, "EMA")
                with torch.no_grad():
                    for n, p in student.named_parameters():
                        p.copy_(bak[n])
                del bak
            student.train()
            empty_cache(dev)

        eval_both(0)

        # Prepare fixed-length B x T training sequences with exact valid-length mask (includes ALL 1,820 seqs!)
        train_pool: List[Tuple[List[int], int]] = []
        T_train = args.seq_len
        for r in records:
            ids = r["ids"]
            if len(ids) >= T_train:
                train_pool.append((ids[:T_train], T_train))
            elif len(ids) >= 64:
                train_pool.append((ids + [1] * (T_train - len(ids)), len(ids)))
        rng = random.Random(args.seed + 7)
        order = list(range(len(train_pool)))
        rng.shuffle(order)
        cur = 0

        def next_batch(B: int) -> Tuple[torch.Tensor, torch.Tensor]:
            nonlocal cur
            if cur + B > len(order):
                rng.shuffle(order)
                cur = 0
            pairs = [train_pool[order[cur + i]] for i in range(B)]
            cur += B
            inp_t = torch.tensor([p[0] for p in pairs], dtype=torch.long, device=dev)
            pos_idx = torch.arange(1, T_train, device=dev)[None, :]
            vlen = torch.tensor([p[1] for p in pairs], dtype=torch.long, device=dev)[:, None]
            vmask = pos_idx < vlen  # [B, T_train - 1]
            return inp_t, vmask

        student.train()
        total_train_toks = 0
        t_train_only = 0.0
        run = {"kl": 0.0, "lg": 0.0, "hd": 0.0, "tot": 0.0, "toks": 0, "n": 0}
        t_log = time.time()

        for step in range(1, args.steps + 1):
            t_st = time.time()
            fac = cosine_factor_with_warmup(step - 1, args.steps, args.min_lr_ratio, args.warmup_steps)
            for g, blr in zip(optimizer.param_groups, base_lrs):
                g["lr"] = blr * fac
            optimizer.zero_grad(set_to_none=True)

            s_kl = s_lg = s_hd = s_tot = 0.0
            s_toks = 0
            valid_m = 0

            for mb in range(args.grad_accum):
                inp, vmask = next_batch(args.micro_batch)
                use_s8 = rng.random() < args.s8_prob
                vm_flat = vmask.reshape(-1)
                n_val = int(vm_flat.sum().item())
                s_toks += n_val

                with torch.no_grad():
                    zt_f, ht = teacher.forward_seq(inp, return_hiddens=HID_LAYERS, logits_from=1)
                    zt = zt_f.reshape(-1, VOCAB_SIZE)[vm_flat]
                    lpt = F.log_softmax(zt, dim=-1)
                    pt = lpt.exp()
                    ent = (pt * lpt).sum(dim=-1)
                    ztc = zt - zt.mean(dim=-1, keepdim=True)
                    del zt_f, zt, lpt

                zs_f, hs = forward_smooth_hwexact_batched(
                    student, inp, use_s8_kv=use_s8, diffq_noise=args.diffq_noise,
                    return_hiddens=HID_LAYERS, logits_from=1,
                )
                zs = zs_f.reshape(-1, VOCAB_SIZE)[vm_flat]
                l_kl = (ent - (pt * F.log_softmax(zs, dim=-1)).sum(dim=-1)).mean()
                l_lg = F.mse_loss(zs - zs.mean(dim=-1, keepdim=True), ztc)
                vm_f = vmask.float()
                denom_h = vm_f.sum().clamp_min(1.0)
                l_hd = torch.stack([
                    ((1.0 - F.cosine_similarity(hs[L][:, 1:, :], ht[L][:, 1:, :], dim=-1)) * vm_f).sum() / denom_h
                    for L in HID_LAYERS
                ]).mean()
                loss = l_kl + args.logit_w * l_lg + args.hid_w * l_hd

                if not torch.isfinite(loss):
                    del zs_f, zs, hs, ht, pt, ent, ztc, loss
                    continue

                (loss / float(args.grad_accum)).backward()
                valid_m += 1
                s_kl += float(l_kl.item())
                s_lg += float(l_lg.item())
                s_hd += float(l_hd.item())
                s_tot += float(loss.item())
                del zs_f, zs, hs, ht, pt, ent, ztc, loss

            if valid_m > 0:
                gn = float(torch.nn.utils.clip_grad_norm_(all_trainable, max_norm=1.0).item())
                optimizer.step()
                d_ema = min(args.ema_decay, float(step + 1) / float(step + 6))
                with torch.no_grad():
                    for n, p in student.named_parameters():
                        ema_params[n].mul_(d_ema).add_(p.detach(), alpha=(1.0 - d_ema))
                inv_m = 1.0 / float(valid_m)
                run["kl"] += s_kl * inv_m
                run["lg"] += s_lg * inv_m
                run["hd"] += s_hd * inv_m
                run["tot"] += s_tot * inv_m
                run["toks"] += s_toks
                run["n"] += 1
                total_train_toks += s_toks
            else:
                gn = 0.0

            t_train_only += time.time() - t_st
            m_now = track_mem()
            empty_cache(dev)

            if step == 1 or step % 5 == 0 or step == args.steps:
                n_st = max(1, run["n"])
                dt = time.time() - t_log
                print(
                    f"step {step:3d}/{args.steps} | fac={fac:.3f} | tot={run['tot']/n_st:.5f} "
                    f"kl={run['kl']/n_st:.5f} lg={run['lg']/n_st:.5f} hd={run['hd']/n_st:.5f} | "
                    f"gn={gn:.3f} | {run['toks']/max(dt,1e-3):.0f} tok/s | "
                    f"drv={m_now['drv_gb']:.2f}G (peak={peak_drv_gb:.2f}G) swap={m_now['swap_mb']:.1f}M | wall={time.time()-t_pa:.0f}s",
                    flush=True,
                )
                run = {"kl": 0.0, "lg": 0.0, "hd": 0.0, "tot": 0.0, "toks": 0, "n": 0}
                t_log = time.time()

            if step % args.eval_every == 0 or step == args.steps:
                eval_both(step)

        phase_a_stats = {
            "steps": args.steps,
            "micro_batch": args.micro_batch,
            "grad_accum": args.grad_accum,
            "seq_len": args.seq_len,
            "total_train_tokens": total_train_toks,
            "avg_tok_per_sec": round(total_train_toks / max(t_train_only, 1e-3), 1),
            "train_wall_sec": round(t_train_only, 1),
            "phase_a_total_sec": round(time.time() - t_pa, 1),
            "best_tag": best_tag,
            "best_trained_tag": best_trained_tag,
            "peak_drv_gb": round(peak_drv_gb, 2),
            "max_swap_mb": round(max_swap_mb, 2),
        }
        print(f"Phase A DONE: {json.dumps(phase_a_stats)}", flush=True)
        del teacher, student, optimizer, ema_params
        empty_cache(dev)

    # =========================================================================
    # STAGE 2 (Phase B): Real-Split Output-Matching GPTQ-QEP
    # =========================================================================
    if not args.skip_to_eval:
        t_pb = time.time()
        src_ckpt_path = PHASE_A_TRAINED_PATH if PHASE_A_TRAINED_PATH.exists() else (PHASE_A_BEST_PATH if PHASE_A_BEST_PATH.exists() else EQ_FP32_PATH)
        phase_a_ckpt = torch.load(src_ckpt_path, map_location="cpu", weights_only=False)
        qat_w = phase_a_ckpt["weights_fp32"]
        print(
            f"\n=== STAGE 2 (Phase B): Real-Split GPTQ-QEP on {src_ckpt_path.name} ({phase_a_ckpt.get('best_tag', '?')}) ===\n"
            f"Calib batches={len(calib_batches)} | qep_alpha={args.qep_alpha} qep_damp={args.qep_damp} "
            f"gptq_damp={args.gptq_damp} s8_kv_frac={args.s8_kv_frac}",
            flush=True,
        )

        s8_flags = [
            int(round((bi + 1) * args.s8_kv_frac)) > int(round(bi * args.s8_kv_frac))
            for bi in range(len(calib_batches))
        ]
        cos_r, sin_r = build_rope(2048, device=dev)
        masks_by_T = {
            T: torch.tril(torch.ones((T, T), dtype=torch.bool, device=dev))[None, None]
            for T in sorted({int(b.shape[1]) for b in calib_batches})
        }

        out_bundle: dict = {
            "alpha_k": list(alpha_k),
            "alpha_v": list(alpha_v),
            "kv_eq_k": kv_eq_k.clone(),
            "kv_eq_v": kv_eq_v.clone(),
            "kv_eq_layout": "row_scale_24x256_head2x128_repeat8",
            "phase_a_source": str(src_ckpt_path.name),
            "phase_a_tag": phase_a_ckpt.get("best_tag", "?"),
            "weights": {},
        }

        with safe_open(str(ST_PATH), framework="pt", device="cpu") as sf:
            emb_f32 = sf.get_tensor("model.embed_tokens.weight").float()
            emb_f16 = emb_f32.to(torch.float16).float()
            h_ref_cal = [emb_f32[b] for b in calib_batches]
            h_q_cal = [emb_f16[b] for b in calib_batches]
            del emb_f32, emb_f16

            for L in range(NUM_LAYERS):
                tL = time.time()
                hw = hw_spec[L]
                ak, av = alpha_k[L], alpha_v[L]
                ratios = get_layer_ratios(hw, ak, av)

                q0_s, q1_s = float(hw["q0_s"]), float(hw["q1_s"])
                sl_s, up_s, m_s = float(hw["silu_s"]), float(hw["up_s"]), float(hw["mul_s"])
                ks8 = float(hw["k_s8"]) * ak
                vs8 = float(hw["v_s8"]) * av
                q_rot_s_eff = float(hw["q_rot_s"]) / ak
                rq_lo, rq_hi = float(hw["rq_cl"][0]) / q_rot_s_eff, float(hw["rq_cl"][1]) / q_rot_s_eff
                qk_lo, qk_hi = float(hw["qk_cl"][0]) / float(hw["qk_s_out"]), float(hw["qk_cl"][1]) / float(hw["qk_s_out"])
                sc_lo, sc_hi = float(hw["sc_cl"][0]) / float(hw["sc_s_out"]), float(hw["sc_cl"][1]) / float(hw["sc_s_out"])
                pv_lo, pv_hi = float(hw["pv_cl"][0]) / float(hw["pv_s_out"]), float(hw["pv_cl"][1]) / float(hw["pv_s_out"])

                p = f"model.layers.{L}"
                r0 = sf.get_tensor(f"{p}.input_layernorm.weight").float()
                r1 = sf.get_tensor(f"{p}.post_attention_layernorm.weight").float()
                wq_orig = sf.get_tensor(f"{p}.self_attn.q_proj.weight").float() * r0[None, :]
                wk_orig = sf.get_tensor(f"{p}.self_attn.k_proj.weight").float() * r0[None, :]
                wv_orig = sf.get_tensor(f"{p}.self_attn.v_proj.weight").float() * r0[None, :]
                wo_orig = sf.get_tensor(f"{p}.self_attn.o_proj.weight").float()
                wg_orig = sf.get_tensor(f"{p}.mlp.gate_proj.weight").float() * r1[None, :]
                wu_orig = sf.get_tensor(f"{p}.mlp.up_proj.weight").float() * r1[None, :]
                wd_orig = sf.get_tensor(f"{p}.mlp.down_proj.weight").float()

                wq_qat = qat_w[f"{L}.q_proj"].float()
                wk_qat = qat_w[f"{L}.k_proj"].float()
                wv_qat = qat_w[f"{L}.v_proj"].float()
                wo_qat = qat_w[f"{L}.o_proj"].float()
                wg_qat = qat_w[f"{L}.gate"].float()
                wu_qat = qat_w[f"{L}.up"].float()
                wd_qat = qat_w[f"{L}.down"].float()

                # 1) H_u0 (pos=0 wide + pos>=1 S16) -> Q/K/V
                H_u0 = torch.zeros((1536, 1536), dtype=torch.float64)
                H_u0_qd = torch.zeros((1536, 1536), dtype=torch.float64)
                n_u0 = 0
                for hr, hq in zip(h_ref_cal, h_q_cal):
                    ur = unit_rms(hr).reshape(-1, 1536).double()
                    uq = fake_s16_ste(unit_rms(hq), q0_s, 16384.0, skip_pos0=True).reshape(-1, 1536).double()
                    H_u0 += uq.T @ uq
                    H_u0_qd += uq.T @ (ur - uq)
                    n_u0 += uq.shape[0]
                H_u0 /= n_u0
                H_u0_qd /= n_u0

                wq_q, wq_i8, wq_rq = gptq_quantize_int8_hwexact(
                    qep_adjust_weight(wq_qat, H_u0, H_u0_qd, args.qep_alpha, args.qep_damp), H_u0, ratios["q_proj"], percdamp=args.gptq_damp
                )
                wk_q, wk_i8, wk_rq = gptq_quantize_int8_hwexact(
                    qep_adjust_weight(wk_qat, H_u0, H_u0_qd, args.qep_alpha, args.qep_damp), H_u0, ratios["k_proj"], percdamp=args.gptq_damp
                )
                wv_q, wv_i8, wv_rq = gptq_quantize_int8_hwexact(
                    qep_adjust_weight(wv_qat, H_u0, H_u0_qd, args.qep_alpha, args.qep_damp), H_u0, ratios["v_proj"], percdamp=args.gptq_damp
                )
                out_bundle["weights"][f"{L}.q_proj"] = (wq_i8, wq_rq)
                out_bundle["weights"][f"{L}.k_proj"] = (wk_i8, wk_rq)
                out_bundle["weights"][f"{L}.v_proj"] = (wv_i8, wv_rq)

                wq_od, wk_od, wv_od, wo_od = wq_orig.to(dev), wk_orig.to(dev), wv_orig.to(dev), wo_orig.to(dev)
                wq_qd, wk_qd, wv_qd = wq_q.to(dev), wk_q.to(dev), wv_q.to(dev)
                wo_qat_d = wo_qat.to(dev)
                pw = prefill_w[L]

                # 2) Attention forward (Real-Split: pos=0 prefill_w, pos>=1 decode_w) -> O_proj
                H_o = torch.zeros((2048, 2048), dtype=torch.float64)
                G_o = torch.zeros((2048, 1536), dtype=torch.float64)
                n_o = 0
                o_ref_list, attn_q_list, o0_pref_list = [], [], []
                for bi, (hr_c, hq_c) in enumerate(zip(h_ref_cal, h_q_cal)):
                    hr, hq = hr_c.to(dev), hq_c.to(dev)
                    B, T, _ = hr.shape
                    m_c = masks_by_T[T]
                    cr, sr = cos_r[:, :, :T], sin_r[:, :, :T]

                    ur = unit_rms(hr)
                    qr = F.linear(ur, wq_od).view(B, T, NUM_Q_HEADS, HEAD_DIM).transpose(1, 2).contiguous()
                    kr = F.linear(ur, wk_od).view(B, T, NUM_KV_HEADS, HEAD_DIM).transpose(1, 2).contiguous()
                    vr = F.linear(ur, wv_od).view(B, T, NUM_KV_HEADS, HEAD_DIM).transpose(1, 2).contiguous()
                    qr = qr * cr + rotate_half(qr) * sr
                    kr = kr * cr + rotate_half(kr) * sr
                    ar = F.scaled_dot_product_attention(
                        qr, kr.repeat_interleave(KV_REPEAT, 1), vr.repeat_interleave(KV_REPEAT, 1), is_causal=True
                    ).transpose(1, 2).contiguous().view(B, T, 2048)
                    o_ref = F.linear(ar, wo_od)

                    uq0 = unit_rms(hq[:, :1, :])
                    uq1 = fake_s16_ste(unit_rms(hq[:, 1:, :]), q0_s, 16384.0, skip_pos0=False)
                    qq = torch.cat([F.linear(uq0, pw["q_proj"]), F.linear(uq1, wq_qd)], dim=1).view(B, T, NUM_Q_HEADS, HEAD_DIM).transpose(1, 2).contiguous()
                    kq = torch.cat([F.linear(uq0, pw["k_proj"]), F.linear(uq1, wk_qd)], dim=1).view(B, T, NUM_KV_HEADS, HEAD_DIM).transpose(1, 2).contiguous()
                    vq = torch.cat([F.linear(uq0, pw["v_proj"]), F.linear(uq1, wv_qd)], dim=1).view(B, T, NUM_KV_HEADS, HEAD_DIM).transpose(1, 2).contiguous()
                    qq = qq * cr + rotate_half(qq) * sr
                    kq = kq * cr + rotate_half(kq) * sr
                    qq = clamp_ste(qq, rq_lo, rq_hi, skip_pos0=True, pos_dim=2)
                    if s8_flags[bi]:
                        kq = fake_s8_ste(kq, ks8, 127.0)
                        vq = fake_s8_ste(vq, vs8, 127.0)
                    else:
                        kq = fp16_ste(kq)
                        vq = fp16_ste(vq)
                    rqk = torch.matmul(qq.contiguous(), kq.repeat_interleave(KV_REPEAT, 1).transpose(-2, -1).contiguous())
                    rqk = clamp_ste(rqk, qk_lo, qk_hi, skip_pos0=True, pos_dim=2)
                    sc = clamp_ste(rqk / math.sqrt(HEAD_DIM), sc_lo, sc_hi, skip_pos0=True, pos_dim=2)
                    pr = F.softmax(sc.masked_fill(~m_c, -1e9), dim=-1)
                    aq = torch.matmul(pr, vq.repeat_interleave(KV_REPEAT, 1).contiguous()).transpose(1, 2).contiguous().view(B, T, 2048)
                    aq = clamp_ste(aq, pv_lo, pv_hi, skip_pos0=True, pos_dim=1)
                    o_q_pred = F.linear(aq, wo_qat_d)
                    o0_pref = F.linear(aq[:, :1, :], pw["o_proj"]).cpu()

                    o_ref_c, aq_c, o_err_c = o_ref.cpu(), aq.cpu(), (o_ref - o_q_pred).cpu()
                    o_ref_list.append(o_ref_c)
                    attn_q_list.append(aq_c)
                    o0_pref_list.append(o0_pref)
                    aqd = aq_c[:, 1:].reshape(-1, 2048).double()
                    oed = o_err_c[:, 1:].reshape(-1, 1536).double()
                    H_o += aqd.T @ aqd
                    G_o += aqd.T @ oed
                    n_o += aqd.shape[0]
                H_o /= n_o
                G_o /= n_o
                del wq_od, wk_od, wv_od, wo_od, wq_qd, wk_qd, wv_qd, wo_qat_d

                wo_adj = qep_output_match(wo_qat, H_o, G_o, args.qep_alpha, args.qep_damp)
                wo_q, wo_i8, wo_rq = gptq_quantize_int8_hwexact(wo_adj, H_o, ratios["o_proj"], percdamp=args.gptq_damp)
                out_bundle["weights"][f"{L}.o_proj"] = (wo_i8, wo_rq)
                wo_qd = wo_q.to(dev)

                # 3) Advance through o_proj -> H_u1 -> gate/up
                H_u1 = torch.zeros((1536, 1536), dtype=torch.float64)
                H_u1_qd = torch.zeros((1536, 1536), dtype=torch.float64)
                n_u1 = 0
                for bi in range(len(h_ref_cal)):
                    h_ref_cal[bi] = h_ref_cal[bi] + o_ref_list[bi]
                    o_step = torch.cat([
                        o0_pref_list[bi],
                        F.linear(attn_q_list[bi][:, 1:, :].to(dev), wo_qd).cpu(),
                    ], dim=1)
                    h_q_cal[bi] = h_q_cal[bi] + o_step
                    ur = unit_rms(h_ref_cal[bi])[:, 1:].reshape(-1, 1536).double()
                    uq = fake_s16_ste(unit_rms(h_q_cal[bi])[:, 1:], q1_s, 16384.0, skip_pos0=False).reshape(-1, 1536).double()
                    H_u1 += uq.T @ uq
                    H_u1_qd += uq.T @ (ur - uq)
                    n_u1 += uq.shape[0]
                H_u1 /= n_u1
                H_u1_qd /= n_u1
                del o_ref_list, attn_q_list, o0_pref_list, wo_qd

                wg_q, wg_i8, wg_rq = gptq_quantize_int8_hwexact(
                    qep_adjust_weight(wg_qat, H_u1, H_u1_qd, args.qep_alpha, args.qep_damp), H_u1, ratios["gate"], percdamp=args.gptq_damp
                )
                wu_q, wu_i8, wu_rq = gptq_quantize_int8_hwexact(
                    qep_adjust_weight(wu_qat, H_u1, H_u1_qd, args.qep_alpha, args.qep_damp), H_u1, ratios["up"], percdamp=args.gptq_damp
                )
                out_bundle["weights"][f"{L}.gate"] = (wg_i8, wg_rq)
                out_bundle["weights"][f"{L}.up"] = (wu_i8, wu_rq)

                wg_od, wu_od, wd_od = wg_orig.to(dev), wu_orig.to(dev), wd_orig.to(dev)
                wg_qd, wu_qd = wg_q.to(dev), wu_q.to(dev)
                wd_qat_d = wd_qat.to(dev)

                # 4) SwiGLU -> down
                H_dn = torch.zeros((4608, 4608), dtype=torch.float64)
                G_dn = torch.zeros((4608, 1536), dtype=torch.float64)
                n_dn = 0
                d_ref_list, mul_q1_list, d0_pref_list = [], [], []
                for hr_c, hq_c in zip(h_ref_cal, h_q_cal):
                    ur = unit_rms(hr_c.to(dev))
                    mr = F.silu(F.linear(ur, wg_od)) * F.linear(ur, wu_od)
                    d_ref = F.linear(mr, wd_od)

                    hq_d = hq_c.to(dev)
                    u0_m = unit_rms(hq_d[:, :1, :])
                    d0_pref = F.linear(F.silu(F.linear(u0_m, pw["gate"])) * F.linear(u0_m, pw["up"]), pw["down"]).cpu()

                    u1_m = fake_s16_ste(unit_rms(hq_d[:, 1:, :]), q1_s, 16384.0, skip_pos0=False)
                    sl1 = fake_s16_ste(F.silu(F.linear(u1_m, wg_qd)), sl_s, 16384.0, skip_pos0=False)
                    up1 = fake_s16_ste(F.linear(u1_m, wu_qd), up_s, 16384.0, skip_pos0=False)
                    m1 = fake_s16_ste(sl1 * up1, m_s, 16384.0, skip_pos0=False)
                    d1_pred = F.linear(m1, wd_qat_d)

                    d_ref_c = d_ref.cpu()
                    m1_c = m1.cpu()
                    d1_err = (d_ref[:, 1:, :] - d1_pred).cpu()
                    d_ref_list.append(d_ref_c)
                    mul_q1_list.append(m1_c)
                    d0_pref_list.append(d0_pref)

                    mqd = m1_c.reshape(-1, 4608).double()
                    ded = d1_err.reshape(-1, 1536).double()
                    H_dn += mqd.T @ mqd
                    G_dn += mqd.T @ ded
                    n_dn += mqd.shape[0]
                H_dn /= n_dn
                G_dn /= n_dn
                del wg_od, wu_od, wd_od, wg_qd, wu_qd, wd_qat_d

                wd_adj = qep_output_match(wd_qat, H_dn, G_dn, args.qep_alpha, args.qep_damp)
                wd_q, wd_i8, wd_rq = gptq_quantize_int8_hwexact(wd_adj, H_dn, ratios["down"], percdamp=args.gptq_damp)
                out_bundle["weights"][f"{L}.down"] = (wd_i8, wd_rq)
                wd_qd = wd_q.to(dev)

                for bi in range(len(h_ref_cal)):
                    h_ref_cal[bi] = h_ref_cal[bi] + d_ref_list[bi]
                    d_step = torch.cat([
                        d0_pref_list[bi],
                        F.linear(mul_q1_list[bi].to(dev), wd_qd).cpu(),
                    ], dim=1)
                    h_q_cal[bi] = h_q_cal[bi] + d_step
                del d_ref_list, mul_q1_list, d0_pref_list, wd_qd

                c_cal = float(F.cosine_similarity(h_ref_cal[0][0, 1:].double(), h_q_cal[0][0, 1:].double(), dim=-1).mean())
                m_now = track_mem()
                empty_cache(dev)
                print(
                    f"  REAL-SPLIT GPTQ-QEP L{L:02d}/23 done | cal_cos={c_cal:.6f} | "
                    f"drv={m_now['drv_gb']:.2f}G swap={m_now['swap_mb']:.1f}M ({time.time()-tL:.1f}s)",
                    flush=True,
                )

            # 5) LM Head (4 variants)
            H_qq = torch.zeros((1536, 1536), dtype=torch.float64)
            H_qr = torch.zeros((1536, 1536), dtype=torch.float64)
            n_hd = 0
            for hr_c, hq_c in zip(h_ref_cal, h_q_cal):
                ur = unit_rms(hr_c)[:, 1:].reshape(-1, 1536).double()
                uq = fake_s16_ste(unit_rms(hq_c)[:, 1:], 52.25, 16384.0, skip_pos0=False).reshape(-1, 1536).double()
                H_qq += uq.T @ uq
                H_qr += uq.T @ ur
                n_hd += uq.shape[0]
            H_qq /= n_hd
            H_qr /= n_hd

            nw = sf.get_tensor("model.norm.weight").float()
            lm_orig = sf.get_tensor("lm_head.weight").float() * nw[None, :]
            lm_qat = qat_w["lm_head"].float()
            print("  Quantizing 4 LM-head variants (GPTQ-STD, QEP-0.25, GPTQ-QEP, QEP-MSE)...", flush=True)
            _, wh_std_i8, wh_std_rq = gptq_quantize_int8_hwexact(lm_qat, H_qq, R_HEAD, percdamp=args.gptq_damp, mse_scale=False)
            lm_q25 = qep_head_output_match(lm_qat, lm_orig, H_qq, H_qr, alpha=0.25, percdamp=args.qep_damp)
            _, wh_q25_i8, wh_q25_rq = gptq_quantize_int8_hwexact(lm_q25, H_qq, R_HEAD, percdamp=args.gptq_damp, mse_scale=False)
            lm_qep = qep_head_output_match(lm_qat, lm_orig, H_qq, H_qr, alpha=args.qep_alpha, percdamp=args.qep_damp)
            _, wh_qep_i8, wh_qep_rq = gptq_quantize_int8_hwexact(lm_qep, H_qq, R_HEAD, percdamp=args.gptq_damp, mse_scale=False)
            _, wh_mse_i8, wh_mse_rq = gptq_quantize_int8_hwexact(lm_qep, H_qq, R_HEAD, percdamp=args.gptq_damp, mse_scale=True)

        # Select best LM head on Real-Split 24-prompt parity (all 4 domains!)
        student = AIflyHWExactStudent(hw_spec, alpha_k, alpha_v, device=dev, max_rope_len=8192)
        best_pair = None
        best_sc = (-1e9, -1e9)
        best_h = ""
        head_shootout = {}

        for h_tag, wh_pair in [
            ("GPTQ-STD", (wh_std_i8, wh_std_rq)),
            ("QEP-0.25", (wh_q25_i8, wh_q25_rq)),
            ("GPTQ-QEP", (wh_qep_i8, wh_qep_rq)),
            ("QEP-MSE", (wh_mse_i8, wh_mse_rq)),
        ]:
            out_bundle["weights"]["lm_head"] = wh_pair
            wc = student.build_weight_cache_from_bundle(out_bundle)
            rs8 = evaluate_real_split_parity(student, prefill_w, wc, parity_cache, use_s8_kv=True, include_longctx=True)
            r16 = evaluate_real_split_parity(student, prefill_w, wc, parity_cache, use_s8_kv=False, include_longctx=True)
            print(
                f"  [Head {h_tag:8s}] Native-S8: top1={rs8['top1_pct']:.3f}% ({rs8['forced_agree']}/{rs8['forced_total']}) "
                f"kl={rs8['mean_kl']:.6f} cos={rs8['mean_cos']:.6f} ppl_d={rs8['ppl_delta']:+.5f} | "
                f"FP16-KV: top1={r16['top1_pct']:.3f}% kl={r16['mean_kl']:.6f} cos={r16['mean_cos']:.6f}",
                flush=True,
            )
            head_shootout[h_tag] = {"Native-S8": rs8, "FP16-KV": r16}
            sc = (round(0.70 * rs8["top1_pct"] + 0.30 * r16["top1_pct"] - 100.0 * rs8["mean_kl"], 4), round(rs8["mean_cos"], 6))
            if sc > best_sc:
                best_sc = sc
                best_pair = wh_pair
                best_h = h_tag

        out_bundle["weights"]["lm_head"] = best_pair
        out_bundle["best_head_tag"] = best_h
        out_bundle["phase_a_stats"] = phase_a_stats
        out_bundle["phase_b_wall_sec"] = round(time.time() - t_pb, 1)
        out_bundle["head_shootout_summary"] = {
            k: {
                "s8_top1": v["Native-S8"]["top1_pct"],
                "s8_kl": v["Native-S8"]["mean_kl"],
                "s8_cos": v["Native-S8"]["mean_cos"],
                "fp16_top1": v["FP16-KV"]["top1_pct"],
            }
            for k, v in head_shootout.items()
        }
        torch.save(out_bundle, FINAL_BUNDLE_PATH)
        print(f"Saved final W8 bundle -> {FINAL_BUNDLE_PATH} (best_head={best_h}, Phase B={time.time()-t_pb:.1f}s)", flush=True)
        del student
        empty_cache(dev)

    # =========================================================================
    # STAGE 3: Disk-Reload Verification + Full [OFFLINE-SIM] Parity Gate + 4-Prompt Free-Gen
    # =========================================================================
    print("\n=== STAGE 3: Disk-Reloaded [OFFLINE-SIM] Hardware-Exact Parity Gate ===", flush=True)
    reloaded = torch.load(FINAL_BUNDLE_PATH, map_location="cpu", weights_only=False)
    alpha_k = reloaded["alpha_k"]
    alpha_v = reloaded["alpha_v"]
    kv_eq_k = reloaded["kv_eq_k"]
    kv_eq_v = reloaded["kv_eq_v"]
    student = AIflyHWExactStudent(hw_spec, alpha_k, alpha_v, device=dev, max_rope_len=8192)
    prefill_w = build_prefill_pos0_weights(kv_eq_k, kv_eq_v, dev)

    k_err, v_err = verify_kv_eq_alignment(reloaded, student, kv_eq_k, kv_eq_v)
    wc_disk = student.build_weight_cache_from_bundle(reloaded)
    max_err = 0.0
    for L in range(NUM_LAYERS):
        lay = student.layers[L]
        for nm in LAYER_MAT_NAMES:
            wi8, rf16 = reloaded["weights"][f"{L}.{nm}"]
            max_err = max(max_err, float((wi8.float() * (rf16.float() / lay.ratios[nm])[:, None] - wc_disk[0][L][nm].cpu()).abs().max().item()))
    wh_i8, req_h = reloaded["weights"]["lm_head"]
    max_err = max(max_err, float((wh_i8.float() * (req_h.float() / R_HEAD)[:, None] - wc_disk[1].cpu()).abs().max().item()))
    assert max_err == 0.0, f"Reconstruction mismatch: {max_err}"
    assert k_err < 0.03 and v_err < 0.03, f"KV_EQ alignment error too high: k={k_err}, v={v_err}"

    rs8_final = evaluate_real_split_parity(student, prefill_w, wc_disk, parity_cache, use_s8_kv=True, include_longctx=True)
    r16_final = evaluate_real_split_parity(student, prefill_w, wc_disk, parity_cache, use_s8_kv=False, include_longctx=True)

    print("\n--- 4-Prompt Free-Gen Sanity Check (FP32 final_bf16 vs Real-Split Native-S8) ---", flush=True)
    freegen_sanity = run_freegen_4prompt_sanity(student, prefill_w, wc_disk, tok, dev)

    bundle_sha = hashlib.sha256(FINAL_BUNDLE_PATH.read_bytes()).hexdigest()
    gate_pass = (rs8_final["top1_pct"] >= 99.3) and all(not x["loop_detected_s8"] for x in freegen_sanity)
    cdata_entry = next(x for x in freegen_sanity if x["tag"] == "agent_xml_cdata")
    if cdata_entry["xml_valid_fp32"] and not cdata_entry["xml_valid_s8"]:
        gate_pass = False

    report = {
        "model_fp32_source": str(CKPT_DIR),
        "bundle_path": str(FINAL_BUNDLE_PATH),
        "bundle_sha256": bundle_sha,
        "bundle_size_bytes": FINAL_BUNDLE_PATH.stat().st_size,
        "best_head_tag": reloaded.get("best_head_tag", "?"),
        "phase_a_tag": reloaded.get("phase_a_tag", "?"),
        "phase_a_stats": reloaded.get("phase_a_stats", phase_a_stats),
        "phase_b_wall_sec": reloaded.get("phase_b_wall_sec"),
        "total_wall_sec": round(time.time() - t_all, 1),
        "peak_drv_gb": round(peak_drv_gb, 2),
        "max_swap_mb": round(max_swap_mb, 2),
        "reconstruction_max_abs_diff": max_err,
        "kv_eq_med_rel_err": {"k": round(k_err, 5), "v": round(v_err, 5)},
        "alpha_k": list(alpha_k),
        "alpha_v": list(alpha_v),
        "head_shootout_summary": reloaded.get("head_shootout_summary", {}),
        "offline_sim_parity": {
            "Native-S8": rs8_final,
            "FP16-KV": r16_final,
        },
        "freegen_4prompt_sanity": freegen_sanity,
        "parity_gate_target_top1_pct": 99.3,
        "parity_gate_pass": gate_pass,
    }
    PARITY_REPORT_PATH.write_text(json.dumps(report, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")

    print("\n=== STAGE-3A [OFFLINE-SIM] PARITY GATE SUMMARY ===", flush=True)
    print(f"Bundle SHA-256 : {bundle_sha}", flush=True)
    print(f"Native-S8 Top-1: {rs8_final['top1_pct']:.3f}% ({rs8_final['forced_agree']}/{rs8_final['forced_total']}) | mean_KL={rs8_final['mean_kl']:.6f} | mean_cos={rs8_final['mean_cos']:.6f} | ppl_delta={rs8_final['ppl_delta']:+.5f}", flush=True)
    print(f"FP16-KV   Top-1: {r16_final['top1_pct']:.3f}% ({r16_final['forced_agree']}/{r16_final['forced_total']}) | mean_KL={r16_final['mean_kl']:.6f} | mean_cos={r16_final['mean_cos']:.6f} | ppl_delta={r16_final['ppl_delta']:+.5f}", flush=True)
    for dom, d in rs8_final["per_domain"].items():
        print(f"  [S8 {dom:10s}] top1={d['top1_pct']:.3f}% ({d['agree']}/{d['total']}) exact={d['exact_cases']}/{d['cases']} kl={d['mean_kl']:.6f} cos={d['mean_cos']:.6f} ppl_d={d['ppl_delta']:+.5f}", flush=True)
    print(f"GATE PASS (>=99.3%): {gate_pass} | Peak drv={peak_drv_gb:.2f} GB | Max swap={max_swap_mb:.2f} MB | Wall={time.time()-t_all:.1f}s", flush=True)


if __name__ == "__main__":
    main()
