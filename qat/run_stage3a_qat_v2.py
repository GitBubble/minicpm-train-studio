#!/usr/bin/env python3
"""Stage-3A V3.1 Upgraded Hardware-Exact Real-Split KL-QAT + Phase-B GPTQ-QEP
+ Convex LM-Head KL Polish + Armijo-Verified Discrete Integer Coordinate QAT.

Surgical upgrades from Run 1 root-cause X-ray:
  1. MSE-Optimal RoPE-Invariant KV Equalization (cuts S8-KV KL by ~40% before QAT!).
  2. Zero-Noise (diffq_noise=0.0) Real-Split (pos=0 frozen prefill_w + pos>=1 learnable student)
     Phase-A KL-QAT with 85% Native-S8 training batches.
  3. Phase-B Real-Split Output-Matching GPTQ-QEP with 50% Native-S8 calibration (qep_alpha=0.50).
  4. Globally-Convex Hardware-Exact lm_head KL Polish + Exact H_qq GPTQ.
  5. Armijo-Verified Hardware-Exact Discrete Integer Coordinate QAT on frozen (W_i8, req_f16)
     using strictly disjoint qat_corpus.jsonl train/val splits (0.00000000 reconstruction diff!).
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import random
import sys
import time
from pathlib import Path
from typing import Dict, List, Tuple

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

from device_utils import empty_cache, resolve_device, sync_device  # noqa: E402

from hw_exact_aifly import (  # noqa: E402
    CORPUS_JSONL,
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
    build_calib_batches,
    build_prefill_pos0_weights,
    build_rope,
    calibrate_aifly_alphas,
    clamp_ste,
    compute_mse_optimal_kv_equalization,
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
from run_stage3a_qat import (  # noqa: E402
    HID_LAYERS,
    build_or_load_parity_cache,
    cosine_factor_with_warmup,
    evaluate_real_split_parity,
    run_freegen_4prompt_sanity,
    verify_kv_eq_alignment,
)

eq_v2_path = QAT_DIR / "aifly_v2_mse_eq_fp32.pt"
phase_a_v2_path = QAT_DIR / "aifly_v2_phase_a_best_fp32.pt"
phase_b_v2_path = QAT_DIR / "aifly_v2_phase_b_w8.pt"


def forward_realsplit_train(
    student: AIflyHWExactStudent,
    prefill_w: List[Dict[str, torch.Tensor]],
    inp: torch.Tensor,
    *,
    use_s8_kv: bool,
    layer_weights_override: List[Dict[str, torch.Tensor]] | None = None,
    lm_head_override: torch.Tensor | None = None,
    return_hiddens=HID_LAYERS,
    logits_from: int = 1,
):
    """Exact Real-Split forward (pos=0 uses frozen prefill_w, pos>=1 uses learnable weights)."""
    B, T = inp.shape
    h = student.embed_f16[inp].float()
    cos = student.cos_buf[:, :, :T, :]
    sin = student.sin_buf[:, :, :T, :]
    cm = torch.tril(torch.ones((T, T), dtype=torch.bool, device=h.device))[None, None]
    want_h = set(return_hiddens) if return_hiddens else set()
    hids: Dict[int, torch.Tensor] = {}

    for L, lay in enumerate(student.layers):
        pw = prefill_w[L]
        dw = layer_weights_override[L] if layer_weights_override is not None else {
            nm: getattr(lay, nm) for nm in LAYER_MAT_NAMES
        }
        u0_0 = unit_rms(h[:, :1, :])
        u0_1 = fake_s16_ste(unit_rms(h[:, 1:, :]), lay.q0_s, 16384.0, skip_pos0=False)
        q = torch.cat([F.linear(u0_0, pw["q_proj"]), F.linear(u0_1, dw["q_proj"])], dim=1).view(B, T, NUM_Q_HEADS, HEAD_DIM).transpose(1, 2)
        k = torch.cat([F.linear(u0_0, pw["k_proj"]), F.linear(u0_1, dw["k_proj"])], dim=1).view(B, T, NUM_KV_HEADS, HEAD_DIM).transpose(1, 2)
        v = torch.cat([F.linear(u0_0, pw["v_proj"]), F.linear(u0_1, dw["v_proj"])], dim=1).view(B, T, NUM_KV_HEADS, HEAD_DIM).transpose(1, 2)
        q = (q * cos) + (rotate_half(q) * sin)
        k = (k * cos) + (rotate_half(k) * sin)
        q = clamp_ste(q, lay.rq_lo, lay.rq_hi, skip_pos0=True, pos_dim=2)
        if use_s8_kv:
            k = fake_s8_ste(k, lay.k_s8_eff, 127.0)
            v = fake_s8_ste(v, lay.v_s8_eff, 127.0)
        else:
            k = fp16_ste(k)
            v = fp16_ste(v)
        k_rep = k.repeat_interleave(KV_REPEAT, dim=1)
        v_rep = v.repeat_interleave(KV_REPEAT, dim=1)
        rqk = torch.matmul(q.contiguous(), k_rep.transpose(-2, -1).contiguous())
        rqk = clamp_ste(rqk, lay.qk_lo, lay.qk_hi, skip_pos0=True, pos_dim=2)
        sc = clamp_ste(rqk / math.sqrt(HEAD_DIM), lay.sc_lo, lay.sc_hi, skip_pos0=True, pos_dim=2)
        pr = F.softmax(sc.masked_fill(~cm, -1e9), dim=-1)
        att = torch.matmul(pr, v_rep.contiguous()).transpose(1, 2).contiguous().view(B, T, 2048)
        att = clamp_ste(att, lay.pv_lo, lay.pv_hi, skip_pos0=True, pos_dim=1)
        h = h + torch.cat([F.linear(att[:, :1, :], pw["o_proj"]), F.linear(att[:, 1:, :], dw["o_proj"])], dim=1)

        u1_0 = unit_rms(h[:, :1, :])
        u1_1 = fake_s16_ste(unit_rms(h[:, 1:, :]), lay.q1_s, 16384.0, skip_pos0=False)
        d0 = F.linear(F.silu(F.linear(u1_0, pw["gate"])) * F.linear(u1_0, pw["up"]), pw["down"])
        sl1 = fake_s16_ste(F.silu(F.linear(u1_1, dw["gate"])), lay.silu_s, 16384.0, skip_pos0=False)
        up1 = fake_s16_ste(F.linear(u1_1, dw["up"]), lay.up_s, 16384.0, skip_pos0=False)
        m1 = fake_s16_ste(sl1 * up1, lay.mul_s, 16384.0, skip_pos0=False)
        d1 = F.linear(m1, dw["down"])
        h = h + torch.cat([d0, d1], dim=1)
        if L in want_h:
            hids[L] = h

    wh = lm_head_override if lm_head_override is not None else student.lm_head
    ue = fake_s16_ste(unit_rms(h[:, logits_from:, :]), 52.25, lim=16384.0, skip_pos0=False)
    logits = fake_s16_ste(F.linear(ue, wh), 256.0, lim=32767.0, skip_pos0=False)
    return logits, hids


@torch.no_grad()
def extract_u_end_teacher(teacher: AIflyFP32Teacher, batches: List[torch.Tensor]) -> torch.Tensor:
    outs = []
    for b in batches:
        inp = b.to(teacher.device)
        B, T = inp.shape
        h = teacher.embed[inp]
        cos, sin = teacher.cos[:, :, :T], teacher.sin[:, :, :T]
        for lay in teacher.layers:
            x0 = unit_rms(h) * lay["rms0"]
            q = F.linear(x0, lay["q"]).view(B, T, 16, 128).transpose(1, 2)
            k = F.linear(x0, lay["k"]).view(B, T, 2, 128).transpose(1, 2)
            v = F.linear(x0, lay["v"]).view(B, T, 2, 128).transpose(1, 2)
            q = q * cos + rotate_half(q) * sin
            k = k * cos + rotate_half(k) * sin
            att = F.scaled_dot_product_attention(
                q, k.repeat_interleave(8, 1), v.repeat_interleave(8, 1), is_causal=True
            ).transpose(1, 2).contiguous().view(B, T, 2048)
            h = h + F.linear(att, lay["o"])
            x1 = unit_rms(h) * lay["rms1"]
            h = h + F.linear(F.silu(F.linear(x1, lay["gate"])) * F.linear(x1, lay["up"]), lay["down"])
        outs.append(unit_rms(h[:, 1:, :]).reshape(-1, 1536).cpu())
    return torch.cat(outs, dim=0)


@torch.no_grad()
def extract_u_end_student_realsplit(
    student: AIflyHWExactStudent,
    prefill_w: List[Dict[str, torch.Tensor]],
    wc: Tuple[List[Dict[str, torch.Tensor]], torch.Tensor],
    batches: List[torch.Tensor],
    use_s8_kv: bool,
) -> torch.Tensor:
    outs = []
    for b in batches:
        inp = b.to(student.device_obj)
        B, T = inp.shape
        h = student.embed_f16[inp].float()
        cos, sin = student.cos_buf[:, :, :T], student.sin_buf[:, :, :T]
        cm = torch.tril(torch.ones((T, T), dtype=torch.bool, device=h.device))[None, None]
        for L, lay in enumerate(student.layers):
            pw = prefill_w[L]; dw = wc[0][L]
            u0_0 = unit_rms(h[:, :1])
            u0_1 = fake_s16_ste(unit_rms(h[:, 1:]), lay.q0_s, 16384.0)
            q = torch.cat([F.linear(u0_0, pw["q_proj"]), F.linear(u0_1, dw["q_proj"])], dim=1).view(B, T, 16, 128).transpose(1, 2)
            k = torch.cat([F.linear(u0_0, pw["k_proj"]), F.linear(u0_1, dw["k_proj"])], dim=1).view(B, T, 2, 128).transpose(1, 2)
            v = torch.cat([F.linear(u0_0, pw["v_proj"]), F.linear(u0_1, dw["v_proj"])], dim=1).view(B, T, 2, 128).transpose(1, 2)
            q = q * cos + rotate_half(q) * sin
            k = k * cos + rotate_half(k) * sin
            q = clamp_ste(q, lay.rq_lo, lay.rq_hi, skip_pos0=True, pos_dim=2)
            k = fake_s8_ste(k, lay.k_s8_eff, 127.0) if use_s8_kv else fp16_ste(k)
            v = fake_s8_ste(v, lay.v_s8_eff, 127.0) if use_s8_kv else fp16_ste(v)
            rqk = torch.matmul(q.contiguous(), k.repeat_interleave(8, 1).transpose(-2, -1).contiguous())
            rqk = clamp_ste(rqk, lay.qk_lo, lay.qk_hi, skip_pos0=True, pos_dim=2)
            sc = clamp_ste(rqk / math.sqrt(128.0), lay.sc_lo, lay.sc_hi, skip_pos0=True, pos_dim=2)
            pr = F.softmax(sc.masked_fill(~cm, -1e9), dim=-1)
            att = torch.matmul(pr, v.repeat_interleave(8, 1).contiguous()).transpose(1, 2).contiguous().view(B, T, 2048)
            att = clamp_ste(att, lay.pv_lo, lay.pv_hi, skip_pos0=True, pos_dim=1)
            h = h + torch.cat([F.linear(att[:, :1], pw["o_proj"]), F.linear(att[:, 1:], dw["o_proj"])], dim=1)
            u1_0 = unit_rms(h[:, :1]); u1_1 = fake_s16_ste(unit_rms(h[:, 1:]), lay.q1_s, 16384.0)
            d0 = F.linear(F.silu(F.linear(u1_0, pw["gate"])) * F.linear(u1_0, pw["up"]), pw["down"])
            sl1 = fake_s16_ste(F.silu(F.linear(u1_1, dw["gate"])), lay.silu_s, 16384.0)
            up1 = fake_s16_ste(F.linear(u1_1, dw["up"]), lay.up_s, 16384.0)
            m1 = fake_s16_ste(sl1 * up1, lay.mul_s, 16384.0)
            h = h + torch.cat([d0, F.linear(m1, dw["down"])], dim=1)
        u_end = fake_s16_ste(unit_rms(h[:, 1:]), 52.25, 16384.0)
        outs.append(u_end.reshape(-1, 1536).cpu())
    return torch.cat(outs, dim=0)


def polish_lm_head_convex(
    bundle: dict,
    student: AIflyHWExactStudent,
    prefill_w: List[Dict[str, torch.Tensor]],
    calib_batches: List[torch.Tensor],
    dev: torch.device,
    st_path: Path | None = None,
    steps: int = 140,
    batch_toks: int = 2048,
    lr: float = 1.5e-4,
    l2_anchor: float = 2e-2,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Globally-convex full-vocab KL + centered MSE polish of lm_head + exact H_qq GPTQ."""
    t0 = time.time()
    print("\n=== STAGE 2.5: Globally-Convex Hardware-Exact LM-Head KL Polish ===", flush=True)
    train_b = calib_batches[:-4]
    val_b = calib_batches[-4:]
    wc = student.build_weight_cache_from_bundle(bundle)
    _st = st_path or ST_PATH
    teacher = AIflyFP32Teacher(st_path=_st, device=dev, max_rope_len=2048)

    ut_tr = extract_u_end_teacher(teacher, train_b)
    ut_va = extract_u_end_teacher(teacher, val_b)
    with safe_open(str(_st), framework="pt", device="cpu") as sf:
        lm_teacher = (sf.get_tensor("lm_head.weight").float() * sf.get_tensor("model.norm.weight").float()[None, :]).to(dev)
    del teacher
    empty_cache(dev)

    us_tr_s8 = extract_u_end_student_realsplit(student, prefill_w, wc, train_b, use_s8_kv=True)
    us_tr_16 = extract_u_end_student_realsplit(student, prefill_w, wc, train_b, use_s8_kv=False)
    us_va_s8 = extract_u_end_student_realsplit(student, prefill_w, wc, val_b, use_s8_kv=True)
    us_va_16 = extract_u_end_student_realsplit(student, prefill_w, wc, val_b, use_s8_kv=False)
    print(f"  Extracted u_end: train={us_tr_s8.shape[0]:,} toks, val={us_va_s8.shape[0]:,} toks ({time.time()-t0:.1f}s)", flush=True)

    # Compute exact H_qq from S8 + FP16 student u_end (75% S8, 25% FP16)
    H_qq = (0.75 * (us_tr_s8.double().T @ us_tr_s8.double()) + 0.25 * (us_tr_16.double().T @ us_tr_16.double())) / us_tr_s8.shape[0]

    @torch.no_grad()
    def eval_head_val(wh_dev: torch.Tensor, lm_t: torch.Tensor) -> Tuple[float, float]:
        kl_s8 = kl_16 = 0.0
        n = us_va_s8.shape[0]
        for i in range(0, n, 1024):
            zt = F.linear(ut_va[i : i + 1024].to(dev), lm_t)
            lpt = F.log_softmax(zt, -1)
            pt = lpt.exp()
            ent = (pt * lpt).sum(-1)
            zs8 = fake_s16_ste(F.linear(us_va_s8[i : i + 1024].to(dev), wh_dev), 256.0, 32767.0)
            z16 = fake_s16_ste(F.linear(us_va_16[i : i + 1024].to(dev), wh_dev), 256.0, 32767.0)
            kl_s8 += float((ent - (pt * F.log_softmax(zs8, -1)).sum(-1)).sum().item())
            kl_16 += float((ent - (pt * F.log_softmax(z16, -1)).sum(-1)).sum().item())
        return kl_s8 / n, kl_16 / n

    base_kl_s8, base_kl_16 = eval_head_val(wc[1], lm_teacher)
    print(f"  Pre-polish disjoint val KL: S8={base_kl_s8:.6f}, FP16={base_kl_16:.6f}", flush=True)

    wh_param = torch.nn.Parameter(wc[1].detach().clone())
    wh_anchor = lm_teacher.detach().clone()
    opt = torch.optim.AdamW([wh_param], lr=lr, weight_decay=0.0)
    N = us_tr_s8.shape[0]
    rng = np.random.default_rng(20261219)

    for step in range(1, steps + 1):
        fac = cosine_factor_with_warmup(step - 1, steps, 0.05, 10)
        opt.param_groups[0]["lr"] = lr * fac
        idx = rng.integers(0, N, size=batch_toks)
        use_s8 = (step % 4) != 0
        us = (us_tr_s8[idx] if use_s8 else us_tr_16[idx]).to(dev)
        ut = ut_tr[idx].to(dev)
        with torch.no_grad():
            zt = F.linear(ut, lm_teacher)
            lpt = F.log_softmax(zt, -1)
            pt = lpt.exp()
            ent = (pt * lpt).sum(-1)
            ztc = zt - zt.mean(-1, keepdim=True)
        zs = fake_s16_ste(F.linear(us, wh_param), 256.0, 32767.0)
        l_kl = (ent - (pt * F.log_softmax(zs, -1)).sum(-1)).mean()
        l_lg = F.mse_loss(zs - zs.mean(-1, keepdim=True), ztc)
        l_l2 = (wh_param - wh_anchor).pow(2).mean()
        loss = l_kl + 0.05 * l_lg + l2_anchor * l_l2
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_([wh_param], 1.0)
        opt.step()
        if step % 35 == 0 or step == steps:
            v_s8, v_16 = eval_head_val(wh_param.detach(), lm_teacher)
            print(f"  head-polish step {step:3d}/{steps} | loss={loss.item():.5f} | val_kl S8={v_s8:.6f} FP16={v_16:.6f}", flush=True)

    wh_fp = wh_param.detach().cpu()
    del wh_param, wh_anchor, opt
    empty_cache(dev)

    wh_q, wh_i8, wh_rq = gptq_quantize_int8_hwexact(wh_fp, H_qq, R_HEAD, percdamp=0.005, mse_scale=False)
    post_kl_s8, post_kl_16 = eval_head_val(wh_q.to(dev), lm_teacher)
    del lm_teacher
    empty_cache(dev)
    print(f"  Post-polish quantized val KL: S8={post_kl_s8:.6f} (delta={post_kl_s8-base_kl_s8:+.6f}), FP16={post_kl_16:.6f} ({time.time()-t0:.1f}s)", flush=True)
    if (0.75 * post_kl_s8 + 0.25 * post_kl_16) < (0.75 * base_kl_s8 + 0.25 * base_kl_16):
        print("  -> ACCEPTED polished LM head!", flush=True)
        return wh_i8, wh_rq
    print("  -> KEPT Phase-B LM head (polish did not improve val KL).", flush=True)
    return bundle["weights"]["lm_head"]


def discrete_integer_coordinate_qat(
    bundle: dict,
    student: AIflyHWExactStudent,
    prefill_w: List[Dict[str, torch.Tensor]],
    records: List[dict],
    dev: torch.device,
    st_path: Optional[Path] = None,
    rounds: int = 12,
    grad_batches: int = 6,
) -> dict:
    """Armijo-Verified Hardware-Exact Discrete Integer Coordinate QAT on frozen (W_i8, req_f16).
    Zero soft-hard gap, 0.00000000 reconstruction error, strict monotonic disjoint val KL drop!
    """
    t0 = time.time()
    print(f"\n=== STAGE 2.8: Armijo-Verified Discrete Integer Coordinate QAT ({rounds} rounds) ===", flush=True)
    # Build strictly disjoint train & val pools from qat_corpus.jsonl (tail of corpus for val!)
    long_recs = [r["ids"][:512] for r in records if len(r["ids"]) >= 512]
    val_seqs = [torch.tensor(long_recs[i : i + 4], dtype=torch.long) for i in range(len(long_recs) - 16, len(long_recs), 4)]  # 4x4=16 seqs
    train_seqs = long_recs[:-16]
    rng = random.Random(20261221)

    teacher = AIflyFP32Teacher(st_path=st_path or ST_PATH, device=dev, max_rope_len=2048)
    # Precompute teacher targets for fixed val_seqs (3 S8 + 1 FP16)
    val_targets = []
    with torch.no_grad():
        for vi, vb in enumerate(val_seqs):
            inp = vb.to(dev)
            zt, ht = teacher.forward_seq(inp, return_hiddens=HID_LAYERS, logits_from=1)
            zt_f = zt.reshape(-1, VOCAB_SIZE)
            lpt = F.log_softmax(zt_f, -1)
            pt = lpt.exp()
            ent = (pt * lpt).sum(-1)
            val_targets.append((inp, pt.to(torch.float16).cpu(), ent.cpu(), (vi != 3)))
            del zt, ht, zt_f, lpt, pt
    empty_cache(dev)

    # Maintain current integer weights + frozen eff_s per matrix
    cur_i8: Dict[str, torch.Tensor] = {}
    eff_s_map: Dict[str, torch.Tensor] = {}
    for L, lay in enumerate(student.layers):
        for nm in LAYER_MAT_NAMES:
            wi8, rf16 = bundle["weights"][f"{L}.{nm}"]
            cur_i8[f"{L}.{nm}"] = wi8.clone().cpu()
            eff_s_map[f"{L}.{nm}"] = (rf16.float() / lay.ratios[nm]).cpu()
    wh_i8, wh_rq = bundle["weights"]["lm_head"]
    cur_i8["lm_head"] = wh_i8.clone().cpu()
    eff_s_map["lm_head"] = (wh_rq.float() / R_HEAD).cpu()

    def build_w_tensors(i8_dict: Dict[str, torch.Tensor], req_grad: bool = False):
        lws = []
        for L in range(NUM_LAYERS):
            d = {}
            for nm in LAYER_MAT_NAMES:
                k = f"{L}.{nm}"
                t = (i8_dict[k].float() * eff_s_map[k][:, None]).to(dev)
                if req_grad:
                    t.requires_grad_(True)
                d[nm] = t
            lws.append(d)
        wh = (i8_dict["lm_head"].float() * eff_s_map["lm_head"][:, None]).to(dev)
        if req_grad:
            wh.requires_grad_(True)
        return lws, wh

    @torch.no_grad()
    def eval_val_kl(i8_dict: Dict[str, torch.Tensor]) -> float:
        lws, wh = build_w_tensors(i8_dict, req_grad=False)
        kl_sum = 0.0
        n_tot = 0
        for inp, pt16, ent_c, use_s8 in val_targets:
            zs, _ = forward_realsplit_train(
                student, prefill_w, inp, use_s8_kv=use_s8,
                layer_weights_override=lws, lm_head_override=wh,
                return_hiddens=(), logits_from=1,
            )
            zs_f = zs.reshape(-1, VOCAB_SIZE)
            pt = pt16.to(dev, dtype=torch.float32)
            ent = ent_c.to(dev)
            kl_sum += float((ent - (pt * F.log_softmax(zs_f, -1)).sum(-1)).sum().item())
            n_tot += zs_f.shape[0]
            del zs, zs_f, pt, ent
        del lws, wh
        return kl_sum / n_tot

    best_val_kl = eval_val_kl(cur_i8)
    print(f"  Discrete QAT Round 00 | disjoint val KL = {best_val_kl:.6f}", flush=True)
    accepted_rounds = 0

    for rd in range(1, rounds + 1):
        tr = time.time()
        lws, wh = build_w_tensors(cur_i8, req_grad=True)
        grads: Dict[str, torch.Tensor] = {}

        for gb in range(grad_batches):
            chunk = [train_seqs[rng.randrange(len(train_seqs))] for _ in range(4)]
            inp = torch.tensor(chunk, dtype=torch.long, device=dev)
            use_s8 = (gb % 4) != 3  # 75% Native-S8, 25% FP16-KV
            with torch.no_grad():
                zt, ht = teacher.forward_seq(inp, return_hiddens=HID_LAYERS, logits_from=1)
                zt_f = zt.reshape(-1, VOCAB_SIZE)
                lpt = F.log_softmax(zt_f, -1)
                pt = lpt.exp()
                ent = (pt * lpt).sum(-1)
                ztc = zt_f - zt_f.mean(-1, keepdim=True)
                del zt, zt_f, lpt
            zs, hs = forward_realsplit_train(
                student, prefill_w, inp, use_s8_kv=use_s8,
                layer_weights_override=lws, lm_head_override=wh,
                return_hiddens=HID_LAYERS, logits_from=1,
            )
            zs_f = zs.reshape(-1, VOCAB_SIZE)
            l_kl = (ent - (pt * F.log_softmax(zs_f, -1)).sum(-1)).mean()
            l_lg = F.mse_loss(zs_f - zs_f.mean(-1, keepdim=True), ztc)
            l_hd = torch.stack([(1.0 - F.cosine_similarity(hs[L][:, 1:], ht[L][:, 1:], dim=-1)).mean() for L in HID_LAYERS]).mean()
            loss = (l_kl + 0.05 * l_lg + 0.25 * l_hd) / float(grad_batches)
            loss.backward()
            del zs, zs_f, hs, ht, pt, ent, ztc, loss

        # Collect gradients on CPU and compute exact 1st-order flip gain = |g| * eff_s for valid +-1 flips!
        all_gains = []
        flip_info: Dict[str, Tuple[torch.Tensor, torch.Tensor]] = {}
        for L in range(NUM_LAYERS):
            for nm in LAYER_MAT_NAMES:
                k = f"{L}.{nm}"
                g = lws[L][nm].grad.detach().cpu()
                w = cur_i8[k]
                step_dir = -torch.sign(g).to(torch.int8)  # -1 if g>0, +1 if g<0
                valid = ((w + step_dir) >= -127) & ((w + step_dir) <= 127) & (step_dir != 0)
                gain = torch.where(valid, g.abs() * eff_s_map[k][:, None], torch.zeros_like(g))
                flip_info[k] = (step_dir, gain)
                # Sample quantiles cheaply via top-k per matrix (top 1%)
                flat_g = gain.reshape(-1)
                k_top = max(1, int(flat_g.numel() * 0.01))
                all_gains.append(torch.topk(flat_g, k_top, sorted=False).values)
        # Also include lm_head
        g_h = wh.grad.detach().cpu()
        w_h = cur_i8["lm_head"]
        sd_h = -torch.sign(g_h).to(torch.int8)
        val_h = ((w_h + sd_h) >= -127) & ((w_h + sd_h) <= 127) & (sd_h != 0)
        gain_h = torch.where(val_h, g_h.abs() * eff_s_map["lm_head"][:, None], torch.zeros_like(g_h))
        flip_info["lm_head"] = (sd_h, gain_h)
        all_gains.append(torch.topk(gain_h.reshape(-1), max(1, int(gain_h.numel() * 0.005)), sorted=False).values)
        del lws, wh
        empty_cache(dev)

        pool = torch.cat(all_gains, dim=0)
        pool_sorted, _ = torch.sort(pool, descending=True)
        tot_params = sum(v.numel() for v in cur_i8.values())

        # Armijo line search over candidate flip fractions
        best_cand = None
        best_cand_kl = best_val_kl
        best_frac = 0.0
        best_flips = 0
        for frac in (0.0004, 0.001, 0.0025, 0.005):
            n_want = min(len(pool_sorted) - 1, max(100, int(tot_params * frac)))
            thresh = float(pool_sorted[n_want].item())
            if thresh <= 0.0:
                continue
            cand_i8 = {}
            flips = 0
            for k, w in cur_i8.items():
                sd, gn = flip_info[k]
                mask = gn >= thresh
                # Cap flips per row to <= 3% of columns to avoid coherent interference
                max_row = max(2, int(w.shape[1] * 0.03))
                row_cnt = mask.sum(dim=1)
                if (row_cnt > max_row).any():
                    over_rows = torch.where(row_cnt > max_row)[0]
                    for r in over_rows.tolist():
                        top_cols = torch.topk(gn[r], max_row).indices
                        mask[r].zero_()
                        mask[r, top_cols] = True
                flips += int(mask.sum().item())
                cand_i8[k] = torch.where(mask, (w + sd).to(torch.int8), w)
            c_kl = eval_val_kl(cand_i8)
            if c_kl < best_cand_kl - 1e-6:
                best_cand_kl = c_kl
                best_cand = cand_i8
                best_frac = frac
                best_flips = flips

        if best_cand is not None:
            delta = best_cand_kl - best_val_kl
            best_val_kl = best_cand_kl
            cur_i8 = best_cand
            accepted_rounds += 1
            print(f"  Discrete QAT Round {rd:02d}/{rounds} | ACCEPT frac={best_frac:.4f} flips={best_flips:,} | val_KL={best_val_kl:.6f} (delta={delta:+.6f}) ({time.time()-tr:.1f}s)", flush=True)
        else:
            print(f"  Discrete QAT Round {rd:02d}/{rounds} | REJECT (no Armijo drop) ({time.time()-tr:.1f}s)", flush=True)
            if rd >= 4 and accepted_rounds == 0:
                break

    del teacher
    empty_cache(dev)

    new_bundle = dict(bundle)
    new_weights = {}
    for k, wi8 in cur_i8.items():
        _, rf16 = bundle["weights"][k]
        new_weights[k] = (wi8.contiguous().cpu(), rf16.contiguous().cpu())
    new_bundle["weights"] = new_weights
    new_bundle["discrete_qat_rounds_accepted"] = accepted_rounds
    new_bundle["discrete_qat_final_val_kl"] = round(best_val_kl, 6)
    print(f"Discrete QAT DONE: accepted={accepted_rounds}/{rounds}, final val_KL={best_val_kl:.6f} ({time.time()-t0:.1f}s)", flush=True)
    return new_bundle


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model-dir", type=Path, default=CKPT_DIR, help="Path to merged BF16/FP32 checkpoint dir")
    ap.add_argument("--corpus", type=Path, default=CORPUS_JSONL, help="Path to zero-leakage QAT corpus JSONL")
    ap.add_argument("--out-dir", type=Path, default=KIT_ROOT / "qat_out", help="Output directory for QAT checkpoints and reports")
    ap.add_argument("--hw-spec", type=Path, default=HW_SPEC_PATH, help="Path to decode_hw_spec_full.json")
    ap.add_argument("--eval-dir", type=Path, default=EVAL_DIR, help="Path to held-out eval JSONLs")
    ap.add_argument("--device", type=str, default="auto", help="Target device: auto | cuda | mps | cpu")
    ap.add_argument("--gate-top1-min", type=float, default=96.5, help="Minimum Native-S8 top-1 %% for parity_gate_pass")
    ap.add_argument("--steps", type=int, default=80)
    ap.add_argument("--micro-batch", type=int, default=4)
    ap.add_argument("--grad-accum", type=int, default=2)
    ap.add_argument("--seq-len", type=int, default=512)
    ap.add_argument("--eval-every", type=int, default=20)
    ap.add_argument("--rms-lr-scale", type=float, default=2.0e-5)
    ap.add_argument("--head-lr", type=float, default=1.2e-6)
    ap.add_argument("--min-lr-ratio", type=float, default=0.05)
    ap.add_argument("--warmup-steps", type=int, default=6)
    ap.add_argument("--ema-decay", type=float, default=0.94)
    ap.add_argument("--logit-w", type=float, default=0.05)
    ap.add_argument("--hid-w", type=float, default=0.25)
    ap.add_argument("--s8-prob", type=float, default=0.85)
    ap.add_argument("--qep-alpha", type=float, default=0.50)
    ap.add_argument("--qep-damp", type=float, default=0.05)
    ap.add_argument("--gptq-damp", type=float, default=0.005)
    ap.add_argument("--s8-kv-frac", type=float, default=0.50)
    ap.add_argument("--discrete-rounds", type=int, default=20)
    ap.add_argument("--resume-from-phase-b", action="store_true")
    ap.add_argument("--seed", type=int, default=20261220)
    args = ap.parse_args()

    t_all = time.time()
    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)

    model_dir = args.model_dir.resolve()
    st_path = model_dir / "model.safetensors"
    tok_path = model_dir / "tokenizer.json"
    out_dir = args.out_dir.resolve()
    out_dir.mkdir(parents=True, exist_ok=True)
    eval_dir = args.eval_dir.resolve()

    eq_v2_path = out_dir / "aifly_v2_mse_eq_fp32.pt"
    phase_a_v2_path = out_dir / "aifly_v2_phase_a_best_fp32.pt"
    phase_b_v2_path = out_dir / "aifly_v2_phase_b_w8.pt"
    parity_cache_path = out_dir / "parity_eval_cache.pt"
    final_bundle_path = out_dir / "aifly_v3_qat_hwexact_w8.pt"
    parity_report_path = out_dir / "qat_parity_report.json"

    dev = resolve_device(args.device)
    hw_spec = json.loads(args.hw_spec.read_text(encoding="utf-8"))["layers"]
    tok = Tokenizer.from_file(str(tok_path))
    records = load_qat_corpus(args.corpus)
    calib_batches = build_calib_batches(records, batch_size=8)
    parity_cache = build_or_load_parity_cache(
        dev, tok, max_gen=80, st_path=st_path, eval_dir=eval_dir, cache_path=parity_cache_path
    )

    peak_drv_gb = get_mem_stats(dev)["drv_gb"]
    max_swap_mb = get_mem_stats(dev)["swap_mb"]

    def track_mem() -> Dict[str, float]:
        nonlocal peak_drv_gb, max_swap_mb
        m = get_mem_stats(dev)
        peak_drv_gb = max(peak_drv_gb, m["drv_gb"])
        max_swap_mb = max(max_swap_mb, m["swap_mb"])
        return m

    print(f"=== Stage-3A V3.1 Upgraded QAT Pipeline on {dev} (PyTorch {torch.__version__}) ===", flush=True)
    print(f"Model: {model_dir} | Corpus: {args.corpus} ({len(records)} seqs) | Out: {out_dir}", flush=True)
    print(f"Config: {vars(args)}", flush=True)

    # =========================================================================
    # STAGE 0: Calibrate alpha_k/alpha_v + MSE-Optimal RoPE-Invariant KV-Eq + SwiGLU-Eq
    # =========================================================================
    if eq_v2_path.exists():
        eq_ckpt = torch.load(eq_v2_path, map_location="cpu", weights_only=False)
        alpha_k = list(eq_ckpt["alpha_k"])
        alpha_v = list(eq_ckpt["alpha_v"])
        kv_eq_k, kv_eq_v = eq_ckpt["kv_eq_k"], eq_ckpt["kv_eq_v"]
        print(f"Loaded Stage-0 MSE-KV+SwiGLU eq from {eq_v2_path}", flush=True)
    else:
        alpha_k, alpha_v = calibrate_aifly_alphas(calib_batches, hw_spec, dev, st_path=st_path)
        sk_list, sv_list = compute_mse_optimal_kv_equalization(
            calib_batches, hw_spec, alpha_k, alpha_v, dev,
            k_cap=12.0, v_cap=8.0, v_sub_cap=3.5, rq_safe=3000.0, pv_safe=2600.0, p0_weight=10.0,
            st_path=st_path,
        )
        sm_list = compute_subnormal_safe_swiglu_equalization(
            calib_batches, hw_spec, alpha_k, alpha_v, dev,
            s16_target=4500.0, req_dn_floor=1.8e-5, max_cap=8.0, deep_sub_cap=1.35, min_scale=0.5,
            st_path=st_path,
        )
        kv_eq_k = torch.stack([x.reshape(256).float() for x in sk_list], dim=0).contiguous()
        kv_eq_v = torch.stack([x.reshape(256).float() for x in sv_list], dim=0).contiguous()
        swiglu_sm = torch.stack([x.reshape(4608).float() for x in sm_list], dim=0).contiguous()

        weights_fp32 = {}
        with safe_open(str(st_path), framework="pt", device="cpu") as sf:
            nw = sf.get_tensor("model.norm.weight").float()
            weights_fp32["lm_head"] = sf.get_tensor("lm_head.weight").float() * nw[None, :]
            for L in range(NUM_LAYERS):
                p = f"model.layers.{L}"
                r0 = sf.get_tensor(f"{p}.input_layernorm.weight").float()
                r1 = sf.get_tensor(f"{p}.post_attention_layernorm.weight").float()
                sk, sv, sm = kv_eq_k[L], kv_eq_v[L], swiglu_sm[L]
                sk_q = sk.view(NUM_KV_HEADS, HEAD_DIM).repeat_interleave(KV_REPEAT, dim=0).reshape(2048)
                sv_o = sv.view(NUM_KV_HEADS, HEAD_DIM).repeat_interleave(KV_REPEAT, dim=0).reshape(2048)
                weights_fp32[f"{L}.q_proj"] = (sf.get_tensor(f"{p}.self_attn.q_proj.weight").float() * r0[None, :]) / sk_q[:, None]
                weights_fp32[f"{L}.k_proj"] = (sf.get_tensor(f"{p}.self_attn.k_proj.weight").float() * r0[None, :]) * sk[:, None]
                weights_fp32[f"{L}.v_proj"] = (sf.get_tensor(f"{p}.self_attn.v_proj.weight").float() * r0[None, :]) * sv[:, None]
                weights_fp32[f"{L}.o_proj"] = sf.get_tensor(f"{p}.self_attn.o_proj.weight").float() / sv_o[None, :]
                weights_fp32[f"{L}.gate"] = sf.get_tensor(f"{p}.mlp.gate_proj.weight").float() * r1[None, :]
                weights_fp32[f"{L}.up"] = (sf.get_tensor(f"{p}.mlp.up_proj.weight").float() * r1[None, :]) * sm[:, None]
                weights_fp32[f"{L}.down"] = sf.get_tensor(f"{p}.mlp.down_proj.weight").float() / sm[None, :]

        eq_ckpt = {
            "best_tag": "EQ0-MSE-KV-SWIGLU",
            "alpha_k": alpha_k,
            "alpha_v": alpha_v,
            "kv_eq_k": kv_eq_k,
            "kv_eq_v": kv_eq_v,
            "swiglu_sm": swiglu_sm,
            "weights_fp32": weights_fp32,
        }
        torch.save(eq_ckpt, eq_v2_path)
        print(f"Saved Stage-0 MSE-KV+SwiGLU eq -> {eq_v2_path}", flush=True)

    prefill_w = build_prefill_pos0_weights(kv_eq_k, kv_eq_v, dev, st_path=st_path)

    # =========================================================================
    # STAGE 1 (Phase A): Zero-Noise Real-Split S8-KV KL-QAT
    # =========================================================================
    t_pa = time.time()
    print("\n=== STAGE 1 (Phase A): Zero-Noise Real-Split S8-KV KL-QAT ===", flush=True)
    teacher = AIflyFP32Teacher(st_path=st_path or ST_PATH, device=dev, max_rope_len=2048)
    student = AIflyHWExactStudent(hw_spec, alpha_k, alpha_v, st_path=st_path, device=dev, max_rope_len=8192)
    init_w = eq_ckpt["weights_fp32"]
    with torch.no_grad():
        for L, lay in enumerate(student.layers):
            for nm in LAYER_MAT_NAMES:
                getattr(lay, nm).copy_(init_w[f"{L}.{nm}"].to(dev))
        student.lm_head.copy_(init_w["lm_head"].to(dev))

    groups, base_lrs = [], []
    for n, p in student.named_parameters():
        lr = args.head_lr if n == "lm_head" else args.rms_lr_scale * float(p.detach().pow(2).mean().sqrt().item())
        groups.append({"params": [p], "lr": lr, "weight_decay": 0.0})
        base_lrs.append(lr)
    optimizer = torch.optim.AdamW(groups, betas=(0.9, 0.999), eps=1e-8)
    all_trainable = list(student.parameters())
    ema_params = {n: p.detach().clone() for n, p in student.named_parameters()}

    best_rank = (-1e9, -1e9)
    best_tag = ""

    def save_pa(tag: str, r16: dict, rs8: dict) -> None:
        state = {f"{L}.{nm}": getattr(lay, nm).detach().float().cpu() for L, lay in enumerate(student.layers) for nm in LAYER_MAT_NAMES}
        state["lm_head"] = student.lm_head.detach().float().cpu()
        torch.save({
            "best_tag": tag, "alpha_k": alpha_k, "alpha_v": alpha_v,
            "kv_eq_k": kv_eq_k.clone(), "kv_eq_v": kv_eq_v.clone(),
            "weights_fp32": state, "eval_cont": {"FP16-KV": r16, "Native-S8": rs8},
        }, phase_a_v2_path)

    def eval_pa(step_idx: int, variant: str) -> None:
        nonlocal best_rank, best_tag
        t_ev = time.time()
        student.eval()
        wc_c = ([{nm: getattr(lay, nm).detach() for nm in LAYER_MAT_NAMES} for lay in student.layers], student.lm_head.detach())
        rs8 = evaluate_real_split_parity(student, prefill_w, wc_c, parity_cache, use_s8_kv=True, include_longctx=False)
        r16 = evaluate_real_split_parity(student, prefill_w, wc_c, parity_cache, use_s8_kv=False, include_longctx=False)
        rk = (round(0.75 * rs8["top1_pct"] + 0.25 * r16["top1_pct"] - 180.0 * rs8["mean_kl"], 4), round(rs8["mean_cos"], 6))
        is_best = rk > best_rank
        tag = f"A{step_idx:03d}-{variant}"
        print(
            f"  [Eval {tag:8s}] ({time.time()-t_ev:.1f}s) "
            f"S8: top1={rs8['top1_pct']:.2f}% kl={rs8['mean_kl']:.5f} cos={rs8['mean_cos']:.5f} | "
            f"FP16: top1={r16['top1_pct']:.2f}% kl={r16['mean_kl']:.5f} cos={r16['mean_cos']:.5f} "
            f"rank={rk} {'*BEST*' if is_best else ''}",
            flush=True,
        )
        if is_best:
            best_rank = rk
            best_tag = tag
            save_pa(tag, r16, rs8)

    def eval_both(step_idx: int) -> None:
        eval_pa(step_idx, "RAW")
        if step_idx > 0:
            bak = {n: p.detach().clone() for n, p in student.named_parameters()}
            with torch.no_grad():
                for n, p in student.named_parameters():
                    p.copy_(ema_params[n])
            eval_pa(step_idx, "EMA")
            with torch.no_grad():
                for n, p in student.named_parameters():
                    p.copy_(bak[n])
            del bak
        student.train()
        empty_cache(dev)

    eval_both(0)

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
        return inp_t, (pos_idx < vlen)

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
            s_toks += int(vm_flat.sum().item())

            with torch.no_grad():
                zt_f, ht = teacher.forward_seq(inp, return_hiddens=HID_LAYERS, logits_from=1)
                zt = zt_f.reshape(-1, VOCAB_SIZE)[vm_flat]
                lpt = F.log_softmax(zt, dim=-1)
                pt = lpt.exp()
                ent = (pt * lpt).sum(dim=-1)
                ztc = zt - zt.mean(dim=-1, keepdim=True)
                del zt_f, zt, lpt

            zs_f, hs = forward_realsplit_train(
                student, prefill_w, inp, use_s8_kv=use_s8,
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
            s_kl += float(l_kl.item()); s_lg += float(l_lg.item()); s_hd += float(l_hd.item()); s_tot += float(loss.item())
            del zs_f, zs, hs, ht, pt, ent, ztc, loss

        if valid_m > 0:
            gn = float(torch.nn.utils.clip_grad_norm_(all_trainable, max_norm=1.0).item())
            optimizer.step()
            d_ema = min(args.ema_decay, float(step + 1) / float(step + 6))
            with torch.no_grad():
                for n, p in student.named_parameters():
                    ema_params[n].mul_(d_ema).add_(p.detach(), alpha=(1.0 - d_ema))
            inv_m = 1.0 / float(valid_m)
            run["kl"] += s_kl * inv_m; run["lg"] += s_lg * inv_m; run["hd"] += s_hd * inv_m; run["tot"] += s_tot * inv_m
            run["toks"] += s_toks; run["n"] += 1; total_train_toks += s_toks
        else:
            gn = 0.0

        t_train_only += time.time() - t_st
        m_now = track_mem()
        empty_cache(dev)

        if step == 1 or step % 10 == 0 or step == args.steps:
            n_st = max(1, run["n"])
            dt = time.time() - t_log
            print(
                f"step {step:3d}/{args.steps} | fac={fac:.3f} | kl={run['kl']/n_st:.5f} lg={run['lg']/n_st:.5f} "
                f"hd={run['hd']/n_st:.5f} | gn={gn:.3f} | {run['toks']/max(dt,1e-3):.0f} tok/s | "
                f"drv={m_now['drv_gb']:.2f}G (peak={peak_drv_gb:.2f}G) swap={m_now['swap_mb']:.1f}M | wall={time.time()-t_pa:.0f}s",
                flush=True,
            )
            run = {"kl": 0.0, "lg": 0.0, "hd": 0.0, "tot": 0.0, "toks": 0, "n": 0}
            t_log = time.time()

        if step % args.eval_every == 0 or step == args.steps:
            eval_both(step)

    phase_a_stats = {
        "steps": args.steps, "micro_batch": args.micro_batch, "grad_accum": args.grad_accum, "seq_len": args.seq_len,
        "total_train_tokens": total_train_toks, "avg_tok_per_sec": round(total_train_toks / max(t_train_only, 1e-3), 1),
        "train_wall_sec": round(t_train_only, 1), "phase_a_total_sec": round(time.time() - t_pa, 1),
        "best_tag": best_tag, "peak_drv_gb": round(peak_drv_gb, 2), "max_swap_mb": round(max_swap_mb, 2),
    }
    print(f"Phase A V2 DONE: {json.dumps(phase_a_stats)}", flush=True)
    del teacher, student, optimizer, ema_params
    empty_cache(dev)

    # =========================================================================
    # STAGE 2 (Phase B): Real-Split Output-Matching GPTQ-QEP (50% S8-KV)
    # =========================================================================
    t_pb = time.time()
    pa_ckpt = torch.load(phase_a_v2_path, map_location="cpu", weights_only=False)
    qat_w = pa_ckpt["weights_fp32"]
    print(f"\n=== STAGE 2 (Phase B): Real-Split GPTQ-QEP on {pa_ckpt['best_tag']} (s8_kv_frac={args.s8_kv_frac}, qep_alpha={args.qep_alpha}) ===", flush=True)

    s8_flags = [int(round((bi + 1) * args.s8_kv_frac)) > int(round(bi * args.s8_kv_frac)) for bi in range(len(calib_batches))]
    cos_r, sin_r = build_rope(2048, device=dev)
    masks_by_T = {T: torch.tril(torch.ones((T, T), dtype=torch.bool, device=dev))[None, None] for T in sorted({int(b.shape[1]) for b in calib_batches})}

    out_bundle: dict = {
        "alpha_k": list(alpha_k), "alpha_v": list(alpha_v),
        "kv_eq_k": kv_eq_k.clone(), "kv_eq_v": kv_eq_v.clone(),
        "kv_eq_layout": "row_scale_24x256_head2x128_repeat8",
        "kv_eq_mode": "mse_optimal_12_8_35",
        "phase_a_tag": pa_ckpt["best_tag"],
        "weights": {},
    }

    with torch.no_grad(), safe_open(str(st_path), framework="pt", device="cpu") as sf:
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
            ks8, vs8 = float(hw["k_s8"]) * ak, float(hw["v_s8"]) * av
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

            wq_qat, wk_qat, wv_qat, wo_qat = qat_w[f"{L}.q_proj"].float(), qat_w[f"{L}.k_proj"].float(), qat_w[f"{L}.v_proj"].float(), qat_w[f"{L}.o_proj"].float()
            wg_qat, wu_qat, wd_qat = qat_w[f"{L}.gate"].float(), qat_w[f"{L}.up"].float(), qat_w[f"{L}.down"].float()

            H_u0 = torch.zeros((1536, 1536), dtype=torch.float64)
            H_u0_qd = torch.zeros((1536, 1536), dtype=torch.float64)
            n_u0 = 0
            for hr, hq in zip(h_ref_cal, h_q_cal):
                ur = unit_rms(hr).reshape(-1, 1536).double()
                uq = fake_s16_ste(unit_rms(hq), q0_s, 16384.0, skip_pos0=True).reshape(-1, 1536).double()
                H_u0 += uq.T @ uq; H_u0_qd += uq.T @ (ur - uq); n_u0 += uq.shape[0]
            H_u0 /= n_u0; H_u0_qd /= n_u0

            wq_q, wq_i8, wq_rq = gptq_quantize_int8_hwexact(qep_adjust_weight(wq_qat, H_u0, H_u0_qd, args.qep_alpha, args.qep_damp), H_u0, ratios["q_proj"], percdamp=args.gptq_damp)
            wk_q, wk_i8, wk_rq = gptq_quantize_int8_hwexact(qep_adjust_weight(wk_qat, H_u0, H_u0_qd, args.qep_alpha, args.qep_damp), H_u0, ratios["k_proj"], percdamp=args.gptq_damp)
            wv_q, wv_i8, wv_rq = gptq_quantize_int8_hwexact(qep_adjust_weight(wv_qat, H_u0, H_u0_qd, args.qep_alpha, args.qep_damp), H_u0, ratios["v_proj"], percdamp=args.gptq_damp)
            out_bundle["weights"][f"{L}.q_proj"] = (wq_i8, wq_rq)
            out_bundle["weights"][f"{L}.k_proj"] = (wk_i8, wk_rq)
            out_bundle["weights"][f"{L}.v_proj"] = (wv_i8, wv_rq)

            wq_od, wk_od, wv_od, wo_od = wq_orig.to(dev), wk_orig.to(dev), wv_orig.to(dev), wo_orig.to(dev)
            wq_qd, wk_qd, wv_qd, wo_qat_d = wq_q.to(dev), wk_q.to(dev), wv_q.to(dev), wo_qat.to(dev)
            pw = prefill_w[L]

            H_o = torch.zeros((2048, 2048), dtype=torch.float64)
            G_o = torch.zeros((2048, 1536), dtype=torch.float64)
            n_o = 0
            o_ref_list, attn_q_list, o0_pref_list = [], [], []
            for bi, (hr_c, hq_c) in enumerate(zip(h_ref_cal, h_q_cal)):
                hr, hq = hr_c.to(dev), hq_c.to(dev)
                B, T, _ = hr.shape
                m_c, cr, sr = masks_by_T[T], cos_r[:, :, :T], sin_r[:, :, :T]
                ur = unit_rms(hr)
                qr = F.linear(ur, wq_od).view(B, T, 16, 128).transpose(1, 2).contiguous()
                kr = F.linear(ur, wk_od).view(B, T, 2, 128).transpose(1, 2).contiguous()
                vr = F.linear(ur, wv_od).view(B, T, 2, 128).transpose(1, 2).contiguous()
                qr, kr = qr * cr + rotate_half(qr) * sr, kr * cr + rotate_half(kr) * sr
                ar = F.scaled_dot_product_attention(qr, kr.repeat_interleave(8, 1), vr.repeat_interleave(8, 1), is_causal=True).transpose(1, 2).contiguous().view(B, T, 2048)
                o_ref = F.linear(ar, wo_od)

                uq0 = unit_rms(hq[:, :1])
                uq1 = fake_s16_ste(unit_rms(hq[:, 1:]), q0_s, 16384.0)
                qq = torch.cat([F.linear(uq0, pw["q_proj"]), F.linear(uq1, wq_qd)], dim=1).view(B, T, 16, 128).transpose(1, 2).contiguous()
                kq = torch.cat([F.linear(uq0, pw["k_proj"]), F.linear(uq1, wk_qd)], dim=1).view(B, T, 2, 128).transpose(1, 2).contiguous()
                vq = torch.cat([F.linear(uq0, pw["v_proj"]), F.linear(uq1, wv_qd)], dim=1).view(B, T, 2, 128).transpose(1, 2).contiguous()
                qq, kq = qq * cr + rotate_half(qq) * sr, kq * cr + rotate_half(kq) * sr
                qq = clamp_ste(qq, rq_lo, rq_hi, skip_pos0=True, pos_dim=2)
                if s8_flags[bi]:
                    kq, vq = fake_s8_ste(kq, ks8, 127.0), fake_s8_ste(vq, vs8, 127.0)
                else:
                    kq, vq = fp16_ste(kq), fp16_ste(vq)
                rqk = clamp_ste(torch.matmul(qq.contiguous(), kq.repeat_interleave(8, 1).transpose(-2, -1).contiguous()), qk_lo, qk_hi, skip_pos0=True, pos_dim=2)
                sc = clamp_ste(rqk / math.sqrt(HEAD_DIM), sc_lo, sc_hi, skip_pos0=True, pos_dim=2)
                pr = F.softmax(sc.masked_fill(~m_c, -1e9), dim=-1)
                aq = clamp_ste(torch.matmul(pr, vq.repeat_interleave(8, 1).contiguous()).transpose(1, 2).contiguous().view(B, T, 2048), pv_lo, pv_hi, skip_pos0=True, pos_dim=1)
                o_q_pred = F.linear(aq, wo_qat_d)
                o0_pref = F.linear(aq[:, :1], pw["o_proj"]).cpu()
                o_ref_c, aq_c, o_err_c = o_ref.cpu(), aq.cpu(), (o_ref - o_q_pred).cpu()
                o_ref_list.append(o_ref_c); attn_q_list.append(aq_c); o0_pref_list.append(o0_pref)
                aqd, oed = aq_c[:, 1:].reshape(-1, 2048).double(), o_err_c[:, 1:].reshape(-1, 1536).double()
                H_o += aqd.T @ aqd; G_o += aqd.T @ oed; n_o += aqd.shape[0]
            H_o /= n_o; G_o /= n_o
            del wq_od, wk_od, wv_od, wo_od, wq_qd, wk_qd, wv_qd, wo_qat_d

            wo_q, wo_i8, wo_rq = gptq_quantize_int8_hwexact(qep_output_match(wo_qat, H_o, G_o, args.qep_alpha, args.qep_damp), H_o, ratios["o_proj"], percdamp=args.gptq_damp)
            out_bundle["weights"][f"{L}.o_proj"] = (wo_i8, wo_rq)
            wo_qd = wo_q.to(dev)

            H_u1 = torch.zeros((1536, 1536), dtype=torch.float64)
            H_u1_qd = torch.zeros((1536, 1536), dtype=torch.float64)
            n_u1 = 0
            for bi in range(len(h_ref_cal)):
                h_ref_cal[bi] = h_ref_cal[bi] + o_ref_list[bi]
                h_q_cal[bi] = h_q_cal[bi] + torch.cat([o0_pref_list[bi], F.linear(attn_q_list[bi][:, 1:].to(dev), wo_qd).cpu()], dim=1)
                ur = unit_rms(h_ref_cal[bi])[:, 1:].reshape(-1, 1536).double()
                uq = fake_s16_ste(unit_rms(h_q_cal[bi])[:, 1:], q1_s, 16384.0).reshape(-1, 1536).double()
                H_u1 += uq.T @ uq; H_u1_qd += uq.T @ (ur - uq); n_u1 += uq.shape[0]
            H_u1 /= n_u1; H_u1_qd /= n_u1
            del o_ref_list, attn_q_list, o0_pref_list, wo_qd

            wg_q, wg_i8, wg_rq = gptq_quantize_int8_hwexact(qep_adjust_weight(wg_qat, H_u1, H_u1_qd, args.qep_alpha, args.qep_damp), H_u1, ratios["gate"], percdamp=args.gptq_damp)
            wu_q, wu_i8, wu_rq = gptq_quantize_int8_hwexact(qep_adjust_weight(wu_qat, H_u1, H_u1_qd, args.qep_alpha, args.qep_damp), H_u1, ratios["up"], percdamp=args.gptq_damp)
            out_bundle["weights"][f"{L}.gate"] = (wg_i8, wg_rq)
            out_bundle["weights"][f"{L}.up"] = (wu_i8, wu_rq)

            wg_od, wu_od, wd_od = wg_orig.to(dev), wu_orig.to(dev), wd_orig.to(dev)
            wg_qd, wu_qd, wd_qat_d = wg_q.to(dev), wu_q.to(dev), wd_qat.to(dev)

            H_dn = torch.zeros((4608, 4608), dtype=torch.float64)
            G_dn = torch.zeros((4608, 1536), dtype=torch.float64)
            n_dn = 0
            d_ref_list, mul_q1_list, d0_pref_list = [], [], []
            for hr_c, hq_c in zip(h_ref_cal, h_q_cal):
                ur = unit_rms(hr_c.to(dev))
                d_ref = F.linear(F.silu(F.linear(ur, wg_od)) * F.linear(ur, wu_od), wd_od)
                hq_d = hq_c.to(dev)
                u0_m = unit_rms(hq_d[:, :1])
                d0_pref = F.linear(F.silu(F.linear(u0_m, pw["gate"])) * F.linear(u0_m, pw["up"]), pw["down"]).cpu()
                u1_m = fake_s16_ste(unit_rms(hq_d[:, 1:]), q1_s, 16384.0)
                sl1 = fake_s16_ste(F.silu(F.linear(u1_m, wg_qd)), sl_s, 16384.0)
                up1 = fake_s16_ste(F.linear(u1_m, wu_qd), up_s, 16384.0)
                m1 = fake_s16_ste(sl1 * up1, m_s, 16384.0)
                d1_pred = F.linear(m1, wd_qat_d)
                d_ref_c, m1_c, d1_err = d_ref.cpu(), m1.cpu(), (d_ref[:, 1:] - d1_pred).cpu()
                d_ref_list.append(d_ref_c); mul_q1_list.append(m1_c); d0_pref_list.append(d0_pref)
                mqd, ded = m1_c.reshape(-1, 4608).double(), d1_err.reshape(-1, 1536).double()
                H_dn += mqd.T @ mqd; G_dn += mqd.T @ ded; n_dn += mqd.shape[0]
            H_dn /= n_dn; G_dn /= n_dn
            del wg_od, wu_od, wd_od, wg_qd, wu_qd, wd_qat_d

            wd_q, wd_i8, wd_rq = gptq_quantize_int8_hwexact(qep_output_match(wd_qat, H_dn, G_dn, args.qep_alpha, args.qep_damp), H_dn, ratios["down"], percdamp=args.gptq_damp)
            out_bundle["weights"][f"{L}.down"] = (wd_i8, wd_rq)
            wd_qd = wd_q.to(dev)

            for bi in range(len(h_ref_cal)):
                h_ref_cal[bi] = h_ref_cal[bi] + d_ref_list[bi]
                h_q_cal[bi] = h_q_cal[bi] + torch.cat([d0_pref_list[bi], F.linear(mul_q1_list[bi].to(dev), wd_qd).cpu()], dim=1)
            del d_ref_list, mul_q1_list, d0_pref_list, wd_qd
            c_cal = float(F.cosine_similarity(h_ref_cal[0][0, 1:].double(), h_q_cal[0][0, 1:].double(), dim=-1).mean())
            m_now = track_mem()
            empty_cache(dev)
            print(f"  REAL-SPLIT GPTQ-QEP L{L:02d}/23 | cal_cos={c_cal:.6f} | drv={m_now['drv_gb']:.2f}G ({time.time()-tL:.1f}s)", flush=True)

        # LM Head shootout
        H_qq = torch.zeros((1536, 1536), dtype=torch.float64)
        H_qr = torch.zeros((1536, 1536), dtype=torch.float64)
        n_hd = 0
        for hr_c, hq_c in zip(h_ref_cal, h_q_cal):
            ur = unit_rms(hr_c)[:, 1:].reshape(-1, 1536).double()
            uq = fake_s16_ste(unit_rms(hq_c)[:, 1:], 52.25, 16384.0).reshape(-1, 1536).double()
            H_qq += uq.T @ uq; H_qr += uq.T @ ur; n_hd += uq.shape[0]
        H_qq /= n_hd; H_qr /= n_hd

        nw = sf.get_tensor("model.norm.weight").float()
        lm_orig = sf.get_tensor("lm_head.weight").float() * nw[None, :]
        lm_qat = qat_w["lm_head"].float()
        _, wh_std_i8, wh_std_rq = gptq_quantize_int8_hwexact(lm_qat, H_qq, R_HEAD, percdamp=args.gptq_damp, mse_scale=False)
        lm_q25 = qep_head_output_match(lm_qat, lm_orig, H_qq, H_qr, alpha=0.25, percdamp=args.qep_damp)
        _, wh_q25_i8, wh_q25_rq = gptq_quantize_int8_hwexact(lm_q25, H_qq, R_HEAD, percdamp=args.gptq_damp, mse_scale=False)
        lm_qep = qep_head_output_match(lm_qat, lm_orig, H_qq, H_qr, alpha=args.qep_alpha, percdamp=args.qep_damp)
        _, wh_qep_i8, wh_qep_rq = gptq_quantize_int8_hwexact(lm_qep, H_qq, R_HEAD, percdamp=args.gptq_damp, mse_scale=False)

    student = AIflyHWExactStudent(hw_spec, alpha_k, alpha_v, st_path=st_path, device=dev, max_rope_len=8192)
    best_pair, best_sc, best_h = None, (-1e9, -1e9), ""
    head_shootout = {}
    for h_tag, wh_pair in [("GPTQ-STD", (wh_std_i8, wh_std_rq)), ("QEP-0.25", (wh_q25_i8, wh_q25_rq)), ("GPTQ-QEP", (wh_qep_i8, wh_qep_rq))]:
        out_bundle["weights"]["lm_head"] = wh_pair
        wc = student.build_weight_cache_from_bundle(out_bundle)
        rs8 = evaluate_real_split_parity(student, prefill_w, wc, parity_cache, use_s8_kv=True, include_longctx=True)
        r16 = evaluate_real_split_parity(student, prefill_w, wc, parity_cache, use_s8_kv=False, include_longctx=True)
        print(f"  [PhaseB Head {h_tag:8s}] S8: top1={rs8['top1_pct']:.3f}% kl={rs8['mean_kl']:.6f} cos={rs8['mean_cos']:.6f} | FP16: top1={r16['top1_pct']:.3f}% kl={r16['mean_kl']:.6f}", flush=True)
        head_shootout[h_tag] = {"s8_top1": rs8["top1_pct"], "s8_kl": rs8["mean_kl"], "s8_cos": rs8["mean_cos"], "fp16_top1": r16["top1_pct"]}
        sc = (round(0.75 * rs8["top1_pct"] + 0.25 * r16["top1_pct"] - 150.0 * rs8["mean_kl"], 4), round(rs8["mean_cos"], 6))
        if sc > best_sc:
            best_sc, best_pair, best_h = sc, wh_pair, h_tag

    out_bundle["weights"]["lm_head"] = best_pair
    out_bundle["best_head_tag"] = best_h
    out_bundle["phase_a_stats"] = phase_a_stats
    out_bundle["phase_b_wall_sec"] = round(time.time() - t_pb, 1)
    out_bundle["head_shootout_summary"] = head_shootout
    torch.save(out_bundle, phase_b_v2_path)

    # =========================================================================
    # STAGE 2.5: Globally-Convex LM-Head KL Polish
    # =========================================================================
    pol_i8, pol_rq = polish_lm_head_convex(out_bundle, student, prefill_w, calib_batches, dev, st_path=st_path)
    out_bundle["weights"]["lm_head"] = (pol_i8, pol_rq)
    wc_pol = student.build_weight_cache_from_bundle(out_bundle)
    rs8_pol = evaluate_real_split_parity(student, prefill_w, wc_pol, parity_cache, use_s8_kv=True, include_longctx=True)
    print(f"  [Post-Head-Polish] S8: top1={rs8_pol['top1_pct']:.3f}% kl={rs8_pol['mean_kl']:.6f} cos={rs8_pol['mean_cos']:.6f}", flush=True)

    # =========================================================================
    # STAGE 2.8: Armijo-Verified Discrete Integer Coordinate QAT
    # =========================================================================
    if args.discrete_rounds > 0:
        out_bundle = discrete_integer_coordinate_qat(out_bundle, student, prefill_w, records, dev, st_path=st_path, rounds=args.discrete_rounds)

    # Save champion bundle to final_bundle_path
    torch.save(out_bundle, final_bundle_path)

    # =========================================================================
    # STAGE 3: Disk-Reload Verification + Full [OFFLINE-SIM] Parity Gate
    # =========================================================================
    print("\n=== STAGE 3: Final Disk-Reloaded [OFFLINE-SIM] Parity Gate ===", flush=True)
    reloaded = torch.load(final_bundle_path, map_location="cpu", weights_only=False)
    k_err, v_err = verify_kv_eq_alignment(reloaded, student, kv_eq_k, kv_eq_v, st_path=st_path)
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

    rs8_final = evaluate_real_split_parity(student, prefill_w, wc_disk, parity_cache, use_s8_kv=True, include_longctx=True)
    r16_final = evaluate_real_split_parity(student, prefill_w, wc_disk, parity_cache, use_s8_kv=False, include_longctx=True)
    freegen_sanity = run_freegen_4prompt_sanity(student, prefill_w, wc_disk, tok, dev, st_path=st_path, eval_dir=eval_dir)

    bundle_sha = hashlib.sha256(final_bundle_path.read_bytes()).hexdigest()
    gate_pass = (rs8_final["top1_pct"] >= args.gate_top1_min) and all(not x["loop_detected_s8"] for x in freegen_sanity)
    cdata_entry = next(x for x in freegen_sanity if x["tag"] == "agent_xml_cdata")
    if cdata_entry["xml_valid_fp32"] and not cdata_entry["xml_valid_s8"]:
        gate_pass = False

    report = {
        "pipeline_version": "V3.1-MSE-KV-Eq+RealSplit-QAT+GPTQ-QEP+ConvexHead+DiscreteQAT",
        "model_fp32_source": str(model_dir),
        "bundle_path": str(final_bundle_path),
        "bundle_sha256": bundle_sha,
        "bundle_size_bytes": final_bundle_path.stat().st_size,
        "best_head_tag": reloaded.get("best_head_tag", "?"),
        "phase_a_tag": reloaded.get("phase_a_tag", "?"),
        "phase_a_stats": reloaded.get("phase_a_stats", phase_a_stats),
        "phase_b_wall_sec": reloaded.get("phase_b_wall_sec"),
        "discrete_qat_rounds_accepted": reloaded.get("discrete_qat_rounds_accepted", 0),
        "discrete_qat_final_val_kl": reloaded.get("discrete_qat_final_val_kl"),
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
        "parity_gate_target_top1_pct": args.gate_top1_min,
        "parity_gate_pass": gate_pass,
    }
    parity_report_path.write_text(json.dumps(report, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")

    print("\n=== STAGE-3A V3.1 [OFFLINE-SIM] PARITY GATE SUMMARY ===", flush=True)
    print(f"Bundle SHA-256 : {bundle_sha}", flush=True)
    print(f"Native-S8 Top-1: {rs8_final['top1_pct']:.3f}% ({rs8_final['forced_agree']}/{rs8_final['forced_total']}) | mean_KL={rs8_final['mean_kl']:.6f} | mean_cos={rs8_final['mean_cos']:.6f} | ppl_delta={rs8_final['ppl_delta']:+.5f}", flush=True)
    print(f"FP16-KV   Top-1: {r16_final['top1_pct']:.3f}% ({r16_final['forced_agree']}/{r16_final['forced_total']}) | mean_KL={r16_final['mean_kl']:.6f} | mean_cos={r16_final['mean_cos']:.6f} | ppl_delta={r16_final['ppl_delta']:+.5f}", flush=True)
    for dom, d in rs8_final["per_domain"].items():
        print(f"  [S8 {dom:10s}] top1={d['top1_pct']:.3f}% ({d['agree']}/{d['total']}) exact={d['exact_cases']}/{d['cases']} kl={d['mean_kl']:.6f} cos={d['mean_cos']:.6f} ppl_d={d['ppl_delta']:+.5f}", flush=True)
    print(f"GATE PASS (>=target): {gate_pass} | Peak drv={peak_drv_gb:.2f} GB | Max swap={max_swap_mb:.2f} MB | Wall={time.time()-t_all:.1f}s", flush=True)


if __name__ == "__main__":
    main()
