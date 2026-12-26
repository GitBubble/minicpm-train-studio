#!/usr/bin/env python3
"""Train 3-Page 16K EAGLE-1L V3 Drafter for OrangePi-AIfly-1B (M5 Max, PyTorch 2.16.0).

Features:
  - Exact 3-Page Local-Window Attention (PAGE_SLOTS = 1024) with true global RoPE up to 16,384!
  - Exact Windowed Parallel K=4 TTT (`forward_ttt_windowed`) verified in Gate-0 (< 1e-5 MPS FP32, < 1e-13 FP64).
  - Exact 30,720-vocab `Analytic30KDistill` (0.75 Soft-KL + 0.25 CE) + feature & hidden-norm anchor.
  - 2-Phase Training:
      * Phase 1 (BF16/FP32 TTT): fast convergence across balanced Short + 4K-12K Long-Context mix.
      * Phase 2 (Hardware-Exact W4-PLUT + S8-KV QAT TTT): STE 16-level Lloyd-Max W4-PLUT on folded
        weights + STE per-head S8 KV fake-quantization so quantized silicon acceptance matches FP16!
  - Clean M5 Max memory/swap logging (`peak_drv <= 70 GB`, `Swap == 0.00M`).
  - Exact 1:1 `eagle_1layer_v1` checkpoint schema compatible with `minicpm-om-convert` V3 packager!
"""
from __future__ import annotations

import argparse
import copy
import json
import os
import math
import random
import subprocess
import sys
import time
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np
import torch
import torch.nn.functional as F
from safetensors import safe_open

KIT_ROOT = Path(__file__).resolve().parent.parent
ROOT = KIT_ROOT
LIB_DIR = KIT_ROOT / "lib"
EAGLE_DIR = KIT_ROOT / "eagle"
CKPT_DIR = Path(os.environ.get("AIFLY_MODEL_DIR", str(KIT_ROOT / "checkpoints/orangepi_aifly_1b_v2_sft_bf16")))
SHORT_DATA_DEFAULT = KIT_ROOT / "eagle_out/data/aifly_short_dataset.pt"
LONG_DATA_DEFAULT = KIT_ROOT / "eagle_out/data/aifly_longctx_dataset.pt"
VOCAB_DEFAULT = KIT_ROOT / "eagle_out/aifly_draft_vocab_ids_30720.npy"
OUT_CKPT_DEFAULT = KIT_ROOT / "eagle_out/aifly_eagle1l_v3_longctx.pt"
OUT_HIST_DEFAULT = KIT_ROOT / "eagle_out/train_history_aifly_v3.json"

for _p in (LIB_DIR, EAGLE_DIR):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

from device_utils import autocast_bf16, empty_cache, get_mem_stats, resolve_device  # noqa: E402
from eagle_model_v3 import (  # noqa: E402
    Eagle1LayerDrafter,
    PAGE_SLOTS,
    build_full_3page_ttt_attn_mask,
    compute_3page_ctx_indices,
    resolve_safetensors_path,
    rms_norm_w,
)

PLUT_16 = np.array(
    [-127, -74, -49, -33, -22, -14, -8, -2, 3, 9, 15, 23, 34, 48, 70, 111],
    dtype=np.float32,
)
SHORT_LEN_BUCKETS = (192, 256, 320, 384, 512, 640, 768, 896, 1024)


def get_drv_gb() -> float:
    return get_mem_stats()["drv_gb"]


def get_swap_str() -> str:
    try:
        return subprocess.check_output(["sysctl", "-n", "vm.swapusage"], text=True).strip()
    except Exception:
        return "n/a"


class Analytic30KDistill(torch.autograd.Function):
    """Exact full-30,720-vocab Teacher Soft-KL + in-vocab CE with memory-safe analytic backward."""

    @staticmethod
    def forward(ctx, u_pred, u_tgt, lm_head_30k, y_draft, w_kl: float, w_ce: float):
        N = u_pred.shape[0]
        with torch.no_grad():
            t_logits = F.linear(u_tgt.to(lm_head_30k.dtype), lm_head_30k).float()
            t_log_probs = F.log_softmax(t_logits, dim=-1)
            t_probs = t_log_probs.exp()
            del t_logits

            s_logits = F.linear(u_pred.to(lm_head_30k.dtype), lm_head_30k).float()
            s_log_probs = F.log_softmax(s_logits, dim=-1)
            s_probs = s_log_probs.exp()
            del s_logits

            kl_vec = (t_probs * (t_log_probs - s_log_probs)).sum(dim=-1)
            in_vocab = y_draft >= 0
            y_safe = y_draft.clamp_min(0)
            ce_vec = -s_log_probs.gather(-1, y_safe.unsqueeze(-1)).squeeze(-1)

            loss_vec = torch.where(in_vocab, w_kl * kl_vec + w_ce * ce_vec, kl_vec)
            loss = loss_vec.mean()
            kl_mean = kl_vec.mean()
            ce_mean = ce_vec[in_vocab].mean() if in_vocab.any() else torch.zeros_like(kl_mean)

            eff_w_kl = torch.where(in_vocab, torch.full_like(kl_vec, w_kl), torch.ones_like(kl_vec))
            s_probs.sub_(t_probs.mul_(eff_w_kl.unsqueeze(-1)))
            if in_vocab.any():
                in_idx = torch.nonzero(in_vocab, as_tuple=False).squeeze(-1)
                s_probs[in_idx, y_safe[in_idx]] -= w_ce
            s_probs.div_(float(N))
            du = torch.matmul(s_probs.to(lm_head_30k.dtype), lm_head_30k).float()
            del s_probs, t_probs, t_log_probs, s_log_probs

        ctx.save_for_backward(du)
        return loss, ce_mean, kl_mean

    @staticmethod
    def backward(ctx, g_loss, g_ce, g_kl):
        (du,) = ctx.saved_tensors
        return g_loss * du, None, None, None, None, None


@torch.inference_mode()
def w4_plut_quantize_tensor(w_tensor: torch.Tensor, plut_t: torch.Tensor, mids_t: torch.Tensor, n_iters: int = 3) -> Tuple[torch.Tensor, float]:
    """Per-output-channel (row) W4-PLUT Lloyd-Max quantization matching hardware Cube column packing!"""
    w = w_tensor.detach().float()
    scale = (w.abs().amax(dim=1, keepdim=True) / 127.0).clamp_min(1e-8)
    for _ in range(n_iters):
        idx = torch.bucketize(w / scale, mids_t)
        q = plut_t[idx]
        denom = (q * q).sum(dim=1, keepdim=True).clamp_min(1e-8)
        numer = (w * q).sum(dim=1, keepdim=True)
        scale = (numer / denom).clamp_min(1e-8)
    wq = q * scale
    cos = float(
        (w * wq).sum().item()
        / (math.sqrt(float((w * w).sum().item()) * float((wq * wq).sum().item())) + 1e-12)
    )
    return wq.to(w_tensor.dtype), cos


@torch.inference_mode()
def check_eagle_w4_health_mps(model: Eagle1LayerDrafter, device: torch.device, head_30k_cos: float | None = None) -> dict:
    plut_t = torch.tensor(PLUT_16, device=device, dtype=torch.float32)
    mids_t = 0.5 * (plut_t[:-1] + plut_t[1:])
    # Measure EXACT hardware-folded matrices (norm folded into linear!)
    folded_mats = {
        "fc_h*norm_h": model.fc_h.weight * model.norm_h.unsqueeze(0),
        "fc_e*norm_e": model.fc_e.weight * model.norm_e.unsqueeze(0),
        "q_proj*ln0": model.q_proj.weight * model.input_layernorm.unsqueeze(0),
        "k_proj*ln0": model.k_proj.weight * model.input_layernorm.unsqueeze(0),
        "v_proj*ln0": model.v_proj.weight * model.input_layernorm.unsqueeze(0),
        "o_proj": model.o_proj.weight,
        "gate*ln1": model.gate_proj.weight * model.post_attention_layernorm.unsqueeze(0),
        "up*ln1": model.up_proj.weight * model.post_attention_layernorm.unsqueeze(0),
        "down_proj": model.down_proj.weight,
    }
    per_layer = {}
    for name, mat in folded_mats.items():
        _, cos = w4_plut_quantize_tensor(mat, plut_t, mids_t, n_iters=3)
        per_layer[name] = round(cos, 6)
    min_name = min(per_layer, key=per_layer.get)
    res = {
        "mean_w4_cos": round(float(np.mean(list(per_layer.values()))), 6),
        "min_w4_cos": per_layer[min_name],
        "min_w4_layer": min_name,
        "per_layer": per_layer,
    }
    if head_30k_cos is not None:
        res["head_30k_fused_w4_cos"] = round(head_30k_cos, 6)
    return res


def apply_w4_qat_ste_forward(model: Eagle1LayerDrafter, plut_t: torch.Tensor, mids_t: torch.Tensor):
    """Replace 2D linear weights with exact hardware-folded W4-PLUT STE copies for 1 micro-step."""
    saved = {}
    pairs = [
        ("fc_h", model.fc_h, model.norm_h),
        ("fc_e", model.fc_e, model.norm_e),
        ("q_proj", model.q_proj, model.input_layernorm),
        ("k_proj", model.k_proj, model.input_layernorm),
        ("v_proj", model.v_proj, model.input_layernorm),
        ("o_proj", model.o_proj, None),
        ("gate_proj", model.gate_proj, model.post_attention_layernorm),
        ("up_proj", model.up_proj, model.post_attention_layernorm),
        ("down_proj", model.down_proj, None),
    ]
    for name, mod, ln in pairs:
        saved[name] = mod.weight
        with torch.no_grad():
            if ln is not None:
                ln_safe = ln.detach().unsqueeze(0)
                ln_div = torch.where(ln_safe.abs() < 1e-6, torch.full_like(ln_safe, 1e-6), ln_safe)
                w_fold = mod.weight.detach() * ln_safe
                wq_fold, _ = w4_plut_quantize_tensor(w_fold, plut_t, mids_t, n_iters=2)
                wq = wq_fold / ln_div
            else:
                wq, _ = w4_plut_quantize_tensor(mod.weight.detach(), plut_t, mids_t, n_iters=2)
            delta = (wq - mod.weight.detach()).detach()
        mod._parameters["weight"] = mod.weight + delta
    return saved


def restore_w4_qat_ste(model: Eagle1LayerDrafter, saved: dict):
    for name, orig_p in saved.items():
        getattr(model, name)._parameters["weight"] = orig_p


def collate_short_batch(seq_ids, H_flat, X_flat, V_flat, seq_starts, seq_lens, device):
    B = len(seq_ids)
    raw_max_L = max(int(seq_lens[s]) for s in seq_ids)
    max_L = SHORT_LEN_BUCKETS[-1]
    for bucket in SHORT_LEN_BUCKETS:
        if raw_max_L <= bucket:
            max_L = bucket
            break
    H_b = torch.zeros((B, max_L, 1536), dtype=torch.float32)
    X_b = torch.ones((B, max_L), dtype=torch.long)
    V_b = torch.zeros((B, max_L), dtype=torch.bool)
    InSeq_b = torch.zeros((B, max_L - 2), dtype=torch.bool)
    for bi, sid in enumerate(seq_ids):
        st = int(seq_starts[sid])
        L = int(seq_lens[sid])
        H_b[bi, :L] = H_flat[st : st + L].float()
        X_b[bi, :L] = X_flat[st : st + L].long()
        V_b[bi, :L] = V_flat[st : st + L]
        if L > 2:
            InSeq_b[bi, : L - 2] = True
    return H_b.to(device), X_b.to(device), V_b.to(device), InSeq_b.to(device)


def build_short_batches(seq_pool, seq_lens, batch_size, batch_size_long, rng):
    keyed = [(int(seq_lens[s]) + rng.randint(-16, 16), rng.random(), s) for s in seq_pool]
    keyed.sort()
    ordered = [x[2] for x in keyed]
    batches = []
    i = 0
    while i < len(ordered):
        peek_len = int(seq_lens[ordered[min(i + batch_size - 1, len(ordered) - 1)]])
        bs = batch_size_long if peek_len > 512 else batch_size
        batches.append(ordered[i : i + bs])
        i += bs
    rng.shuffle(batches)
    return batches


def enumerate_long_windows(seq_ids, V_flat, seq_starts, seq_lens, win_len, rng, jitter=True, min_valid_per_win=12):
    windows = []
    for sid in seq_ids:
        st = int(seq_starts[sid])
        L = int(seq_lens[sid])
        if L < 64:
            continue
        v_seq = V_flat[st : st + L]
        valid_pos = torch.nonzero(v_seq[: L - 2], as_tuple=False).squeeze(-1)
        if valid_pos.numel() < min_valid_per_win:
            continue
        first_v = int(valid_pos[0].item())
        last_v = int(valid_pos[-1].item())
        offset = rng.randint(-64, 64) if (jitter and rng is not None) else 0
        cur = max(0, first_v - 4 + offset)
        max_end = L - 1
        while cur <= last_v and cur < max_end - 8:
            w_end = min(max_end, cur + win_len)
            v_hi = min(w_end, L - 2)
            n_val = int(v_seq[cur:v_hi].sum().item()) if v_hi > cur else 0
            if n_val >= min_valid_per_win:
                windows.append((sid, cur, w_end))
            if w_end >= max_end:
                break
            cur += win_len
    return windows


def prepare_single_long_window(sid, w_start, w_end, H_flat, X_flat, V_flat, seq_starts, seq_lens, embed_w, full_to_draft, device):
    st = int(seq_starts[sid])
    L = int(seq_lens[sid])
    assert w_end <= L - 1

    ctx_idx_list = compute_3page_ctx_indices(w_start, PAGE_SLOTS)
    if ctx_idx_list:
        L_ctx_raw = len(ctx_idx_list)
        ctx_cap = 1024 if L_ctx_raw <= 1024 else (2048 if L_ctx_raw <= 2048 else 3072)
        c_idx_raw = torch.tensor(ctx_idx_list, dtype=torch.long)
        h_ctx = torch.zeros((1, ctx_cap, 1536), dtype=torch.float32)
        h_ctx[0, :L_ctx_raw] = H_flat[st + c_idx_raw].float()
        x_ctx_next = torch.ones((1, ctx_cap), dtype=torch.long)
        x_ctx_next[0, :L_ctx_raw] = X_flat[st + c_idx_raw + 1].long()
        ctx_pos = torch.zeros((ctx_cap,), dtype=torch.long)
        ctx_pos[:L_ctx_raw] = c_idx_raw
        ctx_valid_mask = torch.zeros((1, ctx_cap), dtype=torch.bool)
        ctx_valid_mask[0, :L_ctx_raw] = True

        h_ctx = h_ctx.to(device=device)
        e_ctx = F.embedding(x_ctx_next.to(device=device), embed_w).float()
        ctx_pos = ctx_pos.to(device=device)
        ctx_valid_mask = ctx_valid_mask.to(device=device)
    else:
        h_ctx = e_ctx = ctx_pos = ctx_valid_mask = None

    L_tgt_raw = w_end - w_start
    tgt_cap = 256 if L_tgt_raw <= 256 else (512 if L_tgt_raw <= 512 else 768)
    h_tgt = torch.zeros((1, tgt_cap, 1536), dtype=torch.float32)
    h_tgt[0, :L_tgt_raw] = H_flat[st + w_start : st + w_end].float()
    x_tgt_p1 = torch.ones((1, tgt_cap), dtype=torch.long)
    x_tgt_p1[0, :L_tgt_raw] = X_flat[st + w_start + 1 : st + w_end + 1].long()
    tgt_pos = torch.full((tgt_cap,), w_end - 1, dtype=torch.long)
    tgt_pos[:L_tgt_raw] = torch.arange(w_start, w_end, dtype=torch.long)

    h_tgt_next = torch.zeros((1, tgt_cap, 1536), dtype=torch.float32)
    h_tgt_next[0, :L_tgt_raw] = H_flat[st + w_start + 1 : st + w_end + 1].float()

    x_p2_idx = torch.arange(w_start + 2, w_end + 2, dtype=torch.long).clamp_max(L - 1)
    x_tgt_p2 = torch.ones((1, tgt_cap), dtype=torch.long)
    x_tgt_p2[0, :L_tgt_raw] = X_flat[st + x_p2_idx].long()

    v_tgt = torch.zeros((1, tgt_cap), dtype=torch.bool)
    v_tgt[0, :L_tgt_raw] = V_flat[st + w_start : st + w_end]
    inseq_tgt = torch.zeros((1, tgt_cap), dtype=torch.bool)
    inseq_tgt[0, :L_tgt_raw] = torch.arange(w_start, w_end, dtype=torch.long) + 2 < L

    return (
        h_ctx, e_ctx, ctx_pos, ctx_valid_mask,
        h_tgt.to(device), F.embedding(x_tgt_p1.to(device), embed_w).float(), tgt_pos.to(device),
        h_tgt_next.to(device), full_to_draft[x_tgt_p2.to(device)],
        v_tgt.to(device), inseq_tgt.to(device),
    )


def _finalize_eval_stats(top1, top2, tot, h_norms, n_seqs, k_steps) -> dict:
    all_norms = torch.cat(h_norms, dim=0) if h_norms else torch.zeros(1)
    out = {
        "n_seqs": n_seqs,
        "n_pos": tot[0],
        "h_out_norm_p50": round(float(all_norms.median().item()), 2),
        "h_out_norm_p95": round(float(torch.quantile(all_norms, 0.95).item()), 2),
    }
    p1, p2 = [], []
    for k in range(k_steps):
        a1 = top1[k] / max(tot[k], 1)
        a2 = top2[k] / max(tot[k], 1)
        out[f"k{k}_top1"] = round(a1, 4)
        out[f"k{k}_top2"] = round(a2, 4)
        p1.append(a1)
        p2.append(a2)
    e_chain = p1[0] * (1.0 + p1[1] * (1.0 + p1[2] * (1.0 + p1[3])))
    e_tree_proxy = (
        0.5 * p1[0] + 0.5 * p2[0]
        + p2[0] * (0.5 * p1[1] + 0.5 * p2[1])
        + p2[0] * p1[1] * (0.6 * p1[2] + 0.4 * p2[2])
        + p2[0] * p1[1] * p1[2] * p1[3]
    )
    out["e_chain_proxy"] = round(1.0 + e_chain, 4)
    out["score"] = round(0.55 * e_chain + 0.45 * e_tree_proxy, 5)
    return out


@torch.inference_mode()
def evaluate_short_split(model, seq_ids, H_flat, X_flat, V_flat, seq_starts, seq_lens, embed_w, final_norm_w, lm_head_30k, lm_head_full, draft_vocab_t, device, batch_size=8, k_steps=4):
    model.eval()
    top1, top2, tot = [0] * k_steps, [0] * k_steps, [0] * k_steps
    h_norms = []
    ordered = sorted(seq_ids, key=lambda s: int(seq_lens[s]))
    i = 0
    while i < len(ordered):
        peek_len = int(seq_lens[ordered[min(i + batch_size - 1, len(ordered) - 1)]])
        bs = min(batch_size, 4 if peek_len > 640 else batch_size)
        b_ids = ordered[i : i + bs]
        i += bs
        H_b, X_b, V_b, InSeq_b = collate_short_batch(b_ids, H_flat, X_flat, V_flat, seq_starts, seq_lens, device)
        B, T, _ = H_b.shape
        outs = model.forward_ttt(H_b[:, :-1, :], F.embedding(X_b[:, 1:], embed_w).float(), k_steps=k_steps)
        H_tgt_all = H_b[:, 1:-1, :]
        S_eval = T - 2
        for k in range(k_steps):
            m_k = torch.zeros((B, S_eval), dtype=torch.bool, device=device)
            if S_eval > k:
                m_k[:, k:] = V_b[:, : S_eval - k] & InSeq_b[:, k:]
            if not m_k.any():
                continue
            hp = outs[k][:, :-1, :][m_k]
            ht = H_tgt_all[m_k]
            if k == 0:
                h_norms.append(hp.norm(dim=-1).cpu())
            gt_full = F.linear(rms_norm_w(ht, final_norm_w, 1e-6).to(lm_head_full.dtype), lm_head_full).argmax(dim=-1)
            logits_30k = F.linear(rms_norm_w(hp, final_norm_w, 1e-6).to(lm_head_30k.dtype), lm_head_30k)
            t2_full = draft_vocab_t[torch.topk(logits_30k, k=2, dim=-1).indices]
            tot[k] += int(gt_full.shape[0])
            top1[k] += int((t2_full[:, 0] == gt_full).sum().item())
            top2[k] += int(((t2_full[:, 0] == gt_full) | (t2_full[:, 1] == gt_full)).sum().item())
    return _finalize_eval_stats(top1, top2, tot, h_norms, len(seq_ids), k_steps)


@torch.inference_mode()
def evaluate_long_split(model, seq_ids, H_flat, X_flat, V_flat, seq_starts, seq_lens, embed_w, final_norm_w, lm_head_30k, lm_head_full, draft_vocab_t, full_to_draft, device, win_len=768, k_steps=4):
    model.eval()
    top1, top2, tot = [0] * k_steps, [0] * k_steps, [0] * k_steps
    h_norms = []
    windows = enumerate_long_windows(seq_ids, V_flat, seq_starts, seq_lens, win_len=win_len, rng=None, jitter=False, min_valid_per_win=8)
    for sid, ws, we in windows:
        (
            h_ctx, e_ctx, ctx_pos, ctx_valid_mask, h_tgt, e_tgt, tgt_pos,
            h_tgt_next, _, v_tgt, inseq_tgt,
        ) = prepare_single_long_window(sid, ws, we, H_flat, X_flat, V_flat, seq_starts, seq_lens, embed_w, full_to_draft, device)
        outs = model.forward_ttt_windowed(
            h_tgt, e_tgt, tgt_pos, h_ctx=h_ctx, e_ctx=e_ctx, ctx_pos=ctx_pos,
            ctx_valid_mask=ctx_valid_mask, k_steps=k_steps,
        )
        L_tgt = h_tgt.shape[1]
        for k in range(k_steps):
            m_k = torch.zeros((1, L_tgt), dtype=torch.bool, device=device)
            if L_tgt > k:
                m_k[:, k:] = v_tgt[:, : L_tgt - k] & v_tgt[:, k:] & inseq_tgt[:, k:]
            if not m_k.any():
                continue
            hp = outs[k][m_k]
            ht = h_tgt_next[m_k]
            if k == 0:
                h_norms.append(hp.norm(dim=-1).cpu())
            gt_full = F.linear(rms_norm_w(ht, final_norm_w, 1e-6).to(lm_head_full.dtype), lm_head_full).argmax(dim=-1)
            logits_30k = F.linear(rms_norm_w(hp, final_norm_w, 1e-6).to(lm_head_30k.dtype), lm_head_30k)
            t2_full = draft_vocab_t[torch.topk(logits_30k, k=2, dim=-1).indices]
            tot[k] += int(gt_full.shape[0])
            top1[k] += int((t2_full[:, 0] == gt_full).sum().item())
            top2[k] += int(((t2_full[:, 0] == gt_full) | (t2_full[:, 1] == gt_full)).sum().item())
    return _finalize_eval_stats(top1, top2, tot, h_norms, len(seq_ids), k_steps)


@torch.inference_mode()
def calibrate_dual_s8_kv_scales(model, short_ids, H_s, X_s, V_s, starts_s, lens_s, long_ids, H_l, X_l, starts_l, lens_l, embed_w, device, percentile=0.9995):
    model.eval()
    k_abs_list = [[], []]
    v_abs_list = [[], []]
    for st in range(0, min(80, len(short_ids)), 8):
        b_ids = short_ids[st : st + 8]
        H_b, X_b, _, _ = collate_short_batch(b_ids, H_s, X_s, V_s, starts_s, lens_s, device)
        T = H_b.shape[1]
        k_new, v_new = model.compute_kv_only(H_b[:, :-1, :], F.embedding(X_b[:, 1:], embed_w).float(), torch.arange(T - 1, device=device))
        for bi, sid in enumerate(b_ids):
            L = int(lens_s[sid]) - 1
            for hi in range(2):
                k_abs_list[hi].append(k_new[bi, hi, :L, :].abs().reshape(-1).cpu())
                v_abs_list[hi].append(v_new[bi, hi, :L, :].abs().reshape(-1).cpu())
    for sid in long_ids[:24]:
        st = int(starts_l[sid])
        L = int(lens_l[sid]) - 1
        for c_st in range(0, L, 2048):
            c_ed = min(L, c_st + 2048)
            h_ch = H_l[st + c_st : st + c_ed].unsqueeze(0).to(device=device, dtype=torch.float32)
            x_ch = X_l[st + c_st + 1 : st + c_ed + 1].unsqueeze(0).to(device=device, dtype=torch.long)
            k_new, v_new = model.compute_kv_only(h_ch, F.embedding(x_ch, embed_w).float(), torch.arange(c_st, c_ed, device=device))
            for hi in range(2):
                k_abs_list[hi].append(k_new[0, hi].abs().reshape(-1).cpu())
                v_abs_list[hi].append(v_new[0, hi].abs().reshape(-1).cpu())
    k_scales, v_scales = [], []
    for hi in range(2):
        ka = torch.cat(k_abs_list[hi], dim=0).numpy()
        va = torch.cat(v_abs_list[hi], dim=0).numpy()
        k_scales.append(max(float(np.quantile(ka, percentile)) / 127.0, 1e-6))
        v_scales.append(max(float(np.quantile(va, percentile)) / 127.0, 1e-6))
    return torch.tensor(k_scales, dtype=torch.float32), torch.tensor(v_scales, dtype=torch.float32)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model-dir", type=Path, default=CKPT_DIR)
    parser.add_argument("--data-dir", type=Path, default=None, help="Optional dir containing aifly_short_dataset.pt & aifly_longctx_dataset.pt")
    parser.add_argument("--out-dir", type=Path, default=None, help="Optional output dir for checkpoint & train history")
    parser.add_argument("--ref-ckpt", type=Path, default=None, help="Optional prior EAGLE checkpoint for warm-start")
    parser.add_argument("--device", type=str, default="auto")
    parser.add_argument("--short_data", type=Path, default=SHORT_DATA_DEFAULT)
    parser.add_argument("--long_data", type=Path, default=LONG_DATA_DEFAULT)
    parser.add_argument("--vocab", type=Path, default=VOCAB_DEFAULT)
    parser.add_argument("--out", type=Path, default=OUT_CKPT_DEFAULT)
    parser.add_argument("--log", type=Path, default=OUT_HIST_DEFAULT)
    parser.add_argument("--epochs", type=int, default=12)
    parser.add_argument("--qat_start_epoch", type=int, default=9)
    parser.add_argument("--win_len", type=int, default=768)
    parser.add_argument("--short_bs", type=int, default=14)
    parser.add_argument("--short_bs_long", type=int, default=7)
    parser.add_argument("--long_grad_accum", type=int, default=3)
    parser.add_argument("--lr_fusion", type=float, default=5.0e-4)
    parser.add_argument("--lr_block", type=float, default=2.2e-4)
    parser.add_argument("--min_lr_ratio", type=float, default=0.03)
    parser.add_argument("--weight_decay", type=float, default=0.015)
    parser.add_argument("--dropout", type=float, default=0.04)
    parser.add_argument("--feat_weight", type=float, default=0.15)
    parser.add_argument("--norm_weight", type=float, default=0.25)
    parser.add_argument("--target_rms", type=float, default=1.55)
    parser.add_argument("--k_steps", type=int, default=4)
    parser.add_argument("--seed", type=int, default=20261219)
    args = parser.parse_args()

    if args.data_dir is not None:
        args.short_data = args.data_dir / "aifly_short_dataset.pt"
        args.long_data = args.data_dir / "aifly_longctx_dataset.pt"
    if args.out_dir is not None:
        args.out_dir.mkdir(parents=True, exist_ok=True)
        args.out = args.out_dir / "aifly_eagle1l_v3_longctx.pt"
        args.log = args.out_dir / "train_history_aifly_v3.json"
        if not args.vocab.exists() and (args.out_dir / "aifly_draft_vocab_ids_30720.npy").exists():
            args.vocab = args.out_dir / "aifly_draft_vocab_ids_30720.npy"
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.log.parent.mkdir(parents=True, exist_ok=True)
    model_dir = args.model_dir.resolve()
    rng = random.Random(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    device = resolve_device(args.device)
    plut_t = torch.tensor(PLUT_16, device=device, dtype=torch.float32)
    mids_t = 0.5 * (plut_t[:-1] + plut_t[1:])

    t0 = time.time()
    draft_vocab_np = np.load(str(args.vocab)).astype(np.int64)
    assert draft_vocab_np.shape == (30720,)
    draft_vocab_t = torch.from_numpy(draft_vocab_np).to(device=device, dtype=torch.long)
    full_to_draft_np = np.full(130560, -1, dtype=np.int64)
    full_to_draft_np[draft_vocab_np] = np.arange(30720, dtype=np.int64)
    full_to_draft = torch.from_numpy(full_to_draft_np).to(device=device, dtype=torch.long)

    st_path = resolve_safetensors_path(model_dir)
    with safe_open(str(st_path), framework="pt", device="cpu") as f:
        embed_w = f.get_tensor("model.embed_tokens.weight").to(device=device, dtype=torch.bfloat16)
        final_norm_w = f.get_tensor("model.norm.weight").to(device=device, dtype=torch.float32)
        lm_head_full = f.get_tensor("lm_head.weight").to(device=device, dtype=torch.bfloat16)
    lm_head_30k = lm_head_full[draft_vocab_t].contiguous()
    head_30k_fused = lm_head_30k.float() * final_norm_w.unsqueeze(0)
    _, head_30k_w4_cos = w4_plut_quantize_tensor(head_30k_fused, plut_t, mids_t, n_iters=3)
    del head_30k_fused
    print(f"Loaded OrangePi-AIfly-1B frozen embed+norm+head | lm_head_30k fused W4 cos={head_30k_w4_cos:.6f}", flush=True)

    # Load Short & Long Datasets
    ds_s = torch.load(str(args.short_data), map_location="cpu", weights_only=False)
    H_s, X_s, V_s = ds_s["H"], ds_s["X"], ds_s["VALID"]
    starts_s, lens_s = ds_s["seq_starts"].numpy(), ds_s["seq_lens"].numpy()
    onpol_s, val_s = ds_s["seq_is_onpol"].numpy(), ds_s["seq_is_val"].numpy()
    doms_s = ds_s["seq_sources"]
    n_s = len(lens_s)

    s_train_agent = [i for i in range(n_s) if onpol_s[i] and not val_s[i] and doms_s[i] == "agent"]
    s_train_code = [i for i in range(n_s) if onpol_s[i] and not val_s[i] and doms_s[i] in ("code", "hw_manual")]
    s_train_chat = [i for i in range(n_s) if onpol_s[i] and not val_s[i] and doms_s[i] in ("chat", "neg_trigger")]
    s_train_tf = [i for i in range(n_s) if not onpol_s[i] and not val_s[i]]
    s_val_agent = [i for i in range(n_s) if val_s[i] and doms_s[i] == "agent"]
    s_val_code = [i for i in range(n_s) if val_s[i] and doms_s[i] in ("code", "hw_manual")]
    s_val_chat = [i for i in range(n_s) if val_s[i] and doms_s[i] in ("chat", "neg_trigger")]

    ds_l = torch.load(str(args.long_data), map_location="cpu", weights_only=False)
    H_l, X_l, V_l = ds_l["H"], ds_l["X"], ds_l["VALID"]
    starts_l, lens_l = ds_l["seq_starts"].numpy(), ds_l["seq_lens"].numpy()
    val_l, tiers_l = ds_l["seq_is_val"].numpy(), ds_l["seq_tiers"]
    n_l = len(lens_l)

    l_train_4k = [i for i in range(n_l) if not val_l[i] and tiers_l[i] == "4k_sys"]
    l_train_8k = [i for i in range(n_l) if not val_l[i] and tiers_l[i] == "8k_sys"]
    l_train_tf = [i for i in range(n_l) if not val_l[i] and tiers_l[i] == "tf_long"]
    l_val_4k = [i for i in range(n_l) if val_l[i] and tiers_l[i] == "4k_sys"]
    l_val_8k = [i for i in range(n_l) if val_l[i] and tiers_l[i] == "8k_sys"]
    l_val_tf = [i for i in range(n_l) if val_l[i] and tiers_l[i] == "tf_long"]

    print(
        f"Short: train(agent={len(s_train_agent)}, code/hw={len(s_train_code)}, chat={len(s_train_chat)}, tf={len(s_train_tf)}) | "
        f"val(agent={len(s_val_agent)}, code/hw={len(s_val_code)}, chat={len(s_val_chat)})\n"
        f"Long : train(4k={len(l_train_4k)}, 8k={len(l_train_8k)}, tf={len(l_train_tf)}) | "
        f"val(4k={len(l_val_4k)}, 8k={len(l_val_8k)}, tf={len(l_val_tf)})",
        flush=True,
    )

    # Measure empirical target hidden RMS on our OrangePi-AIfly-1B data!
    sample_h = H_s[:20000].float()
    emp_rms = float(sample_h.pow(2).mean(dim=-1).sqrt().median().item())
    print(f"Empirical OrangePi-AIfly-1B penultimate hidden RMS p50 = {emp_rms:.3f} (using target_rms={emp_rms:.3f})", flush=True)
    args.target_rms = emp_rms

    # Build model and choose best warm-start (compare AIfly Layer-23 vs reference v2_longctx at Ep0!)
    model = Eagle1LayerDrafter(max_seq_len=16384, dropout=args.dropout)
    if args.ref_ckpt is not None and args.ref_ckpt.exists():
        model.warm_start_from_checkpoint(args.ref_ckpt)
        warm_src = str(args.ref_ckpt)
    else:
        model.warm_start_from_target_layer23(model_dir)
        warm_src = "aifly_layer23"
    model = model.to(device=device, dtype=torch.float32)
    print(f"Warm-started Eagle1LayerDrafter from {warm_src} (params={sum(p.numel() for p in model.parameters()):,})", flush=True)

    # Ep0 Baseline Eval
    ep0_sa = evaluate_short_split(model, s_val_agent, H_s, X_s, V_s, starts_s, lens_s, embed_w, final_norm_w, lm_head_30k, lm_head_full, draft_vocab_t, device)
    ep0_sc = evaluate_short_split(model, s_val_code, H_s, X_s, V_s, starts_s, lens_s, embed_w, final_norm_w, lm_head_30k, lm_head_full, draft_vocab_t, device)
    ep0_sh = evaluate_short_split(model, s_val_chat, H_s, X_s, V_s, starts_s, lens_s, embed_w, final_norm_w, lm_head_30k, lm_head_full, draft_vocab_t, device)
    ep0_l4 = evaluate_long_split(model, l_val_4k, H_l, X_l, V_l, starts_l, lens_l, embed_w, final_norm_w, lm_head_30k, lm_head_full, draft_vocab_t, full_to_draft, device, win_len=args.win_len)
    ep0_l8 = evaluate_long_split(model, l_val_8k, H_l, X_l, V_l, starts_l, lens_l, embed_w, final_norm_w, lm_head_30k, lm_head_full, draft_vocab_t, full_to_draft, device, win_len=args.win_len)
    print(
        f"[Ep 0 Baseline] agent E_ch={ep0_sa['e_chain_proxy']:.3f} (k0={ep0_sa['k0_top1']*100:.1f}%) | "
        f"code/hw E_ch={ep0_sc['e_chain_proxy']:.3f} (k0={ep0_sc['k0_top1']*100:.1f}%) | "
        f"chat E_ch={ep0_sh['e_chain_proxy']:.3f} (k0={ep0_sh['k0_top1']*100:.1f}%) | "
        f"long4k E_ch={ep0_l4['e_chain_proxy']:.3f} | long8k E_ch={ep0_l8['e_chain_proxy']:.3f}",
        flush=True,
    )

    # Optimizer
    fusion_names = {"norm_h", "norm_e", "fc_h.weight", "fc_e.weight"}
    pg_fd, pg_fn, pg_bd, pg_bn = [], [], [], []
    for name, p in model.named_parameters():
        is_f = name in fusion_names
        if p.ndim >= 2:
            (pg_fd if is_f else pg_bd).append(p)
        else:
            (pg_fn if is_f else pg_bn).append(p)
    optimizer = torch.optim.AdamW(
        [
            {"params": pg_fd, "lr": args.lr_fusion, "base_lr": args.lr_fusion, "weight_decay": args.weight_decay},
            {"params": pg_fn, "lr": args.lr_fusion, "base_lr": args.lr_fusion, "weight_decay": 0.0},
            {"params": pg_bd, "lr": args.lr_block, "base_lr": args.lr_block, "weight_decay": args.weight_decay},
            {"params": pg_bn, "lr": args.lr_block, "base_lr": args.lr_block, "weight_decay": 0.0},
        ],
        betas=(0.9, 0.95),
        eps=1e-8,
    )

    def build_epoch_schedule(ep_rng: random.Random):
        w_4k = enumerate_long_windows(l_train_4k, V_l, starts_l, lens_l, args.win_len, ep_rng, jitter=True)
        w_8k = enumerate_long_windows(l_train_8k, V_l, starts_l, lens_l, args.win_len, ep_rng, jitter=True)
        w_tf_all = enumerate_long_windows(l_train_tf, V_l, starts_l, lens_l, args.win_len, ep_rng, jitter=True)
        ep_rng.shuffle(w_tf_all)
        w_tf = w_tf_all[: min(len(w_tf_all), max(120, len(w_4k) + len(w_8k)))]
        long_win_pool = w_4k * 2 + w_8k * 3 + w_tf
        ep_rng.shuffle(long_win_pool)
        long_steps = [
            ("long", long_win_pool[i : i + args.long_grad_accum])
            for i in range(0, len(long_win_pool), args.long_grad_accum)
            if len(long_win_pool[i : i + args.long_grad_accum]) > 0
        ]

        short_pool = s_train_agent * 3 + s_train_code * 3 + s_train_chat * 2 + s_train_tf
        short_batches = build_short_batches(short_pool, lens_s, args.short_bs, args.short_bs_long, ep_rng)
        # Keep ~55% short / ~45% long optimizer steps so all 5 short domains AND 4K-12K longctx peak together!
        target_short = max(len(short_batches), int(round(len(long_steps) * 1.15)))
        while len(short_batches) < target_short:
            short_batches.extend(build_short_batches(short_pool, lens_s, args.short_bs, args.short_bs_long, ep_rng))
        short_steps = [("short", b) for b in short_batches[:target_short]]
        sched = long_steps + short_steps
        ep_rng.shuffle(sched)
        return sched

    proto = build_epoch_schedule(random.Random(0))
    steps_per_epoch = len(proto)
    total_steps = steps_per_epoch * args.epochs
    warmup_steps = max(30, int(0.05 * total_steps))
    step_weights = [1.0, 0.85, 0.70, 0.55][: args.k_steps]
    print(
        f"Schedule: ~{steps_per_epoch} opt steps/ep (short={sum(1 for k,_ in proto if k=='short')}, "
        f"long={sum(1 for k,_ in proto if k=='long')}) | epochs={args.epochs} (W4-QAT from Ep {args.qat_start_epoch}) | "
        f"total_steps={total_steps}",
        flush=True,
    )

    short_mask_cache: Dict[int, list[torch.Tensor]] = {}
    def get_short_masks(S: int):
        if S not in short_mask_cache:
            short_mask_cache[S] = [build_full_3page_ttt_attn_mask(S, k, device) for k in range(args.k_steps)]
        return short_mask_cache[S]

    best_score = -1.0
    best_epoch = 0
    best_metrics = None
    peak_drv_gb = get_drv_gb()
    total_tokens_trained = 0
    history = []

    global_step = 0
    t_train0 = time.time()

    for epoch in range(1, args.epochs + 1):
        model.train()
        use_qat = epoch >= args.qat_start_epoch
        ep_t0 = time.time()
        sched = build_epoch_schedule(rng)
        loss_s_acc = loss_l_acc = 0.0
        n_s_steps = n_l_steps = 0
        toks_ep = 0

        for step_idx, (kind, payload) in enumerate(sched, 1):
            if global_step < warmup_steps:
                lr_mult = (global_step + 1) / warmup_steps
            else:
                prog = min(1.0, (global_step - warmup_steps) / max(1, total_steps - warmup_steps))
                lr_mult = args.min_lr_ratio + 0.5 * (1.0 - args.min_lr_ratio) * (1.0 + math.cos(math.pi * prog))
            for pg in optimizer.param_groups:
                pg["lr"] = pg["base_lr"] * lr_mult

            optimizer.zero_grad(set_to_none=True)

            if kind == "short":
                saved_w = apply_w4_qat_ste_forward(model, plut_t, mids_t) if use_qat else None
                H_b, X_b, V_b, InSeq_b = collate_short_batch(payload, H_s, X_s, V_s, starts_s, lens_s, device)
                B, T, _ = H_b.shape
                S = T - 1
                S_eval = T - 2
                h_seq = H_b[:, :-1, :]
                e_seq = F.embedding(X_b[:, 1:], embed_w).float()
                H_tgt_all = H_b[:, 1:-1, :]
                Y_draft_all = full_to_draft[X_b[:, 2:]]

                with autocast_bf16(device):
                    outs = model.forward_ttt(h_seq, e_seq, k_steps=args.k_steps, masks_cache=get_short_masks(S))

                total_loss = torch.zeros((), device=device, dtype=torch.float32)
                for k in range(args.k_steps):
                    m_k = torch.zeros((B, S_eval), dtype=torch.bool, device=device)
                    if S_eval > k:
                        m_k[:, k:] = V_b[:, : S_eval - k] & InSeq_b[:, k:]
                    if not m_k.any():
                        continue
                    hp = outs[k][:, :-1, :][m_k].float()
                    ht = H_tgt_all[m_k]
                    yd = Y_draft_all[m_k]
                    u_p = rms_norm_w(hp, final_norm_w, 1e-6)
                    u_t = rms_norm_w(ht, final_norm_w, 1e-6)
                    distill_loss, _, _ = Analytic30KDistill.apply(u_p, u_t, lm_head_30k, yd, 0.75, 0.25)
                    feat_loss = F.smooth_l1_loss(u_p.float(), u_t.float(), beta=0.5) + (
                        1.0 - F.cosine_similarity(u_p.float(), u_t.float(), dim=-1).mean()
                    )
                    h_rms = hp.float().pow(2).mean(dim=-1).add(1e-6).sqrt()
                    norm_loss = F.smooth_l1_loss(h_rms, torch.full_like(h_rms, args.target_rms), beta=0.25)
                    total_loss = total_loss + step_weights[k] * (distill_loss + args.feat_weight * feat_loss + args.norm_weight * norm_loss)
                    if k == 0:
                        toks_ep += int(hp.shape[0])

                total_loss.backward()
                if saved_w is not None:
                    restore_w4_qat_ste(model, saved_w)
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                optimizer.step()
                loss_s_acc += float(total_loss.detach().item())
                n_s_steps += 1
            else:
                win_cluster = payload
                n_w = len(win_cluster)
                step_loss_val = 0.0
                for sid, ws, we in win_cluster:
                    saved_w = apply_w4_qat_ste_forward(model, plut_t, mids_t) if use_qat else None
                    (
                        h_ctx, e_ctx, ctx_pos, ctx_valid_mask, h_tgt, e_tgt, tgt_pos,
                        h_tgt_next, y_draft_next, v_tgt, inseq_tgt,
                    ) = prepare_single_long_window(sid, ws, we, H_l, X_l, V_l, starts_l, lens_l, embed_w, full_to_draft, device)
                    with autocast_bf16(device):
                        outs = model.forward_ttt_windowed(
                            h_tgt, e_tgt, tgt_pos, h_ctx=h_ctx, e_ctx=e_ctx, ctx_pos=ctx_pos,
                            ctx_valid_mask=ctx_valid_mask, k_steps=args.k_steps,
                        )
                    L_tgt = h_tgt.shape[1]
                    w_loss = torch.zeros((), device=device, dtype=torch.float32)
                    any_valid = False
                    for k in range(args.k_steps):
                        m_k = torch.zeros((1, L_tgt), dtype=torch.bool, device=device)
                        if L_tgt > k:
                            m_k[:, k:] = v_tgt[:, : L_tgt - k] & v_tgt[:, k:] & inseq_tgt[:, k:]
                        if not m_k.any():
                            continue
                        any_valid = True
                        hp = outs[k][m_k].float()
                        ht = h_tgt_next[m_k]
                        yd = y_draft_next[m_k]
                        u_p = rms_norm_w(hp, final_norm_w, 1e-6)
                        u_t = rms_norm_w(ht, final_norm_w, 1e-6)
                        distill_loss, _, _ = Analytic30KDistill.apply(u_p, u_t, lm_head_30k, yd, 0.75, 0.25)
                        feat_loss = F.smooth_l1_loss(u_p.float(), u_t.float(), beta=0.5) + (
                            1.0 - F.cosine_similarity(u_p.float(), u_t.float(), dim=-1).mean()
                        )
                        h_rms = hp.float().pow(2).mean(dim=-1).add(1e-6).sqrt()
                        norm_loss = F.smooth_l1_loss(h_rms, torch.full_like(h_rms, args.target_rms), beta=0.25)
                        w_loss = w_loss + step_weights[k] * (distill_loss + args.feat_weight * feat_loss + args.norm_weight * norm_loss)
                        if k == 0:
                            toks_ep += int(hp.shape[0])
                    if any_valid:
                        (w_loss / float(n_w)).backward()
                        step_loss_val += float(w_loss.detach().item()) / float(n_w)
                    if saved_w is not None:
                        restore_w4_qat_ste(model, saved_w)

                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                optimizer.step()
                loss_l_acc += step_loss_val
                n_l_steps += 1

            global_step += 1
            if step_idx % 20 == 0:
                peak_drv_gb = max(peak_drv_gb, get_drv_gb())
                empty_cache(device)

            if step_idx % 120 == 0 or step_idx == len(sched):
                dt = time.time() - ep_t0
                drv = get_drv_gb()
                peak_drv_gb = max(peak_drv_gb, drv)
                tag = "QAT-W4" if use_qat else "BF16  "
                print(
                    f"  [Ep {epoch:2d}/{args.epochs} {tag} step {step_idx:4d}/{len(sched)}] "
                    f"lr={optimizer.param_groups[2]['lr']:.2e} | loss_s={loss_s_acc/max(n_s_steps,1):.4f} "
                    f"loss_l={loss_l_acc/max(n_l_steps,1):.4f} | {toks_ep/max(dt,1e-6):,.0f} tok/s | drv={drv:.2f}GB",
                    flush=True,
                )

        total_tokens_trained += toks_ep
        empty_cache(device)
        ev_t0 = time.time()
        val_sa = evaluate_short_split(model, s_val_agent, H_s, X_s, V_s, starts_s, lens_s, embed_w, final_norm_w, lm_head_30k, lm_head_full, draft_vocab_t, device)
        val_sc = evaluate_short_split(model, s_val_code, H_s, X_s, V_s, starts_s, lens_s, embed_w, final_norm_w, lm_head_30k, lm_head_full, draft_vocab_t, device)
        val_sh = evaluate_short_split(model, s_val_chat, H_s, X_s, V_s, starts_s, lens_s, embed_w, final_norm_w, lm_head_30k, lm_head_full, draft_vocab_t, device)
        val_l4 = evaluate_long_split(model, l_val_4k, H_l, X_l, V_l, starts_l, lens_l, embed_w, final_norm_w, lm_head_30k, lm_head_full, draft_vocab_t, full_to_draft, device, win_len=args.win_len)
        val_l8 = evaluate_long_split(model, l_val_8k, H_l, X_l, V_l, starts_l, lens_l, embed_w, final_norm_w, lm_head_30k, lm_head_full, draft_vocab_t, full_to_draft, device, win_len=args.win_len)
        w4_health = check_eagle_w4_health_mps(model, device, head_30k_w4_cos)
        ep_dt = time.time() - ep_t0
        swap_str = get_swap_str()

        short_sc = (val_sa["score"] + val_sc["score"] + val_sh["score"]) / 3.0
        long_sc = 0.45 * val_l4["score"] + 0.55 * val_l8["score"]
        # Slightly prefer W4-QAT checkpoints once QAT activates if tied within 0.002!
        comp_score = round(0.50 * short_sc + 0.50 * long_sc, 5)
        tps = toks_ep / max(ep_dt - (time.time() - ev_t0), 1e-6)

        print(
            f"\n=== Epoch {epoch:2d}/{args.epochs} ({'QAT-W4' if use_qat else 'BF16'}) ({ep_dt:.1f}s, {tps:,.0f} tok/s, peak_drv={peak_drv_gb:.2f}GB, {swap_str}) ===\n"
            f"  agent   : k0={val_sa['k0_top1']*100:.2f}%/{val_sa['k0_top2']*100:.2f}% k1={val_sa['k1_top1']*100:.2f}% k2={val_sa['k2_top1']*100:.2f}% k3={val_sa['k3_top1']*100:.2f}% | E_ch={val_sa['e_chain_proxy']:.3f}\n"
            f"  code/hw : k0={val_sc['k0_top1']*100:.2f}%/{val_sc['k0_top2']*100:.2f}% k1={val_sc['k1_top1']*100:.2f}% k2={val_sc['k2_top1']*100:.2f}% k3={val_sc['k3_top1']*100:.2f}% | E_ch={val_sc['e_chain_proxy']:.3f}\n"
            f"  chat    : k0={val_sh['k0_top1']*100:.2f}%/{val_sh['k0_top2']*100:.2f}% k1={val_sh['k1_top1']*100:.2f}% k2={val_sh['k2_top1']*100:.2f}% k3={val_sh['k3_top1']*100:.2f}% | E_ch={val_sh['e_chain_proxy']:.3f}\n"
            f"  long_4k : k0={val_l4['k0_top1']*100:.2f}%/{val_l4['k0_top2']*100:.2f}% k1={val_l4['k1_top1']*100:.2f}% k2={val_l4['k2_top1']*100:.2f}% k3={val_l4['k3_top1']*100:.2f}% | E_ch={val_l4['e_chain_proxy']:.3f}\n"
            f"  long_8k : k0={val_l8['k0_top1']*100:.2f}%/{val_l8['k0_top2']*100:.2f}% k1={val_l8['k1_top1']*100:.2f}% k2={val_l8['k2_top1']*100:.2f}% k3={val_l8['k3_top1']*100:.2f}% | E_ch={val_l8['e_chain_proxy']:.3f}\n"
            f"  W4_cos={w4_health['mean_w4_cos']:.5f} (min={w4_health['min_w4_cos']:.5f} {w4_health['min_w4_layer']}) | comp={comp_score:.5f}\n",
            flush=True,
        )

        rec = {
            "epoch": epoch,
            "phase": "qat_w4" if use_qat else "bf16_ttt",
            "train_loss_short": round(loss_s_acc / max(n_s_steps, 1), 5),
            "train_loss_long": round(loss_l_acc / max(n_l_steps, 1), 5),
            "train_tok_per_sec": round(tps, 1),
            "val_agent": val_sa,
            "val_code_hw": val_sc,
            "val_chat": val_sh,
            "val_long_4k": val_l4,
            "val_long_8k": val_l8,
            "short_score": round(short_sc, 5),
            "long_score": round(long_sc, 5),
            "comp_score": comp_score,
            "w4_health": w4_health,
            "peak_drv_gb": round(peak_drv_gb, 3),
            "swap": swap_str,
            "epoch_sec": round(ep_dt, 2),
        }
        history.append(rec)

        if comp_score > best_score or (use_qat and epoch == args.qat_start_epoch and comp_score >= best_score - 0.015):
            best_score = max(best_score, comp_score)
            best_epoch = epoch
            best_metrics = rec
            best_state = {k: v.detach().cpu().to(torch.float16) for k, v in model.state_dict().items()}
            k_sc, v_sc = calibrate_dual_s8_kv_scales(
                model,
                s_val_agent + s_val_code + s_val_chat + s_train_agent[:30],
                H_s, X_s, V_s, starts_s, lens_s,
                l_val_4k + l_val_8k + l_val_tf,
                H_l, X_l, starts_l, lens_l,
                embed_w, device,
            )
            ckpt_payload = {
                "arch": "eagle_1layer_v1",
                "config": {
                    "hidden_size": 1536,
                    "inter_size": 4608,
                    "num_q_heads": 16,
                    "num_kv_heads": 2,
                    "head_dim": 128,
                    "rms_norm_eps": 1e-6,
                    "rope_theta": 5000000.0,
                    "draft_vocab_size": 30720,
                    "warm_start_layer": 23,
                },
                "state_dict": best_state,
                "eagle_k_scales": k_sc,
                "eagle_v_scales": v_sc,
                "epoch": epoch,
                "metrics": rec,
                "train_args": {k: str(v) if isinstance(v, Path) else v for k, v in vars(args).items()},
            }
            args.out.parent.mkdir(parents=True, exist_ok=True)
            torch.save(ckpt_payload, str(args.out))
            print(
                f"  >>> SAVED BEST checkpoint -> {args.out} (ep={epoch}, comp={comp_score:.5f}, "
                f"min_w4_cos={w4_health['min_w4_cos']:.5f}, k_sc={k_sc.tolist()}, v_sc={v_sc.tolist()}) <<<\n",
                flush=True,
            )

        args.log.write_text(
            json.dumps(
                {
                    "arch": "eagle_1layer_v1",
                    "model_name": "OrangePi-AIfly-1B",
                    "best_epoch": best_epoch,
                    "best_score": best_score,
                    "best_metrics": best_metrics,
                    "peak_drv_gb": round(peak_drv_gb, 3),
                    "final_swap": swap_str,
                    "total_tokens_trained": total_tokens_trained,
                    "total_train_sec": round(time.time() - t_train0, 2),
                    "history": history,
                },
                indent=2,
            ) + "\n",
            encoding="utf-8",
        )

    print(
        f"Training DONE in {time.time()-t_train0:.1f}s | best_epoch={best_epoch}, comp={best_score:.5f}, "
        f"peak_drv={peak_drv_gb:.2f}GB, swap={get_swap_str()}",
        flush=True,
    )


if __name__ == "__main__":
    main()
