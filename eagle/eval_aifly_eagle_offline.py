#!/usr/bin/env python3
"""[OFFLINE-SIM] Multi-Domain 3-Page 16K EAGLE-1L V3 Speculative Acceptance Gate for OrangePi-AIfly-1B.

Strictly READ-ONLY evaluation AFTER training is frozen!
Evaluates real sequential 3-Page Local-Window EAGLE drafting (with real KV cache, true global RoPE,
and zero oracle cheating!) across strictly held-out prompts:
  - Chat        (`eval/aifly_chat_30.jsonl`, 12 prompts)
  - Agent XML   (`eval/aifly_agent_30.jsonl`, 12 prompts)
  - Code        (`eval/aifly_code_25.jsonl`, 10 prompts)
  - LongCtx 4K  (`eval/longctx_4k_16k_12.jsonl`, 4K tier)
  - LongCtx 10K (`eval/longctx_4k_16k_12.jsonl`, 8K/12K tiers, ~8K-12K tokens!)

Compares BOTH:
  1. `FP16_EAGLE`: FP16/FP32 EAGLE-1L + FP16 30K draft head + FP16 KV
  2. `HW_EXACT_W4_S8`: Hardware-exact folded-norm Lloyd-Max W4-PLUT EAGLE-1L (all 8 Cube matrices!)
     + per-head S8 EAGLE KV + exact W4-PLUT 30K draft head!

Verifies losslessly against `orangepi_aifly_1b_final_bf16` full-130,560 greedy targets (and also
checks acceptance agreement vs Stage-3A QAT `aifly_v3_qat_hwexact_w8.pt` LM Head!).
"""
from __future__ import annotations

import argparse
import copy
import json
import os
import sys
import time
from collections import defaultdict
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
EVAL_DIR = KIT_ROOT / "eval"
CKPT_DIR = Path(os.environ.get("AIFLY_MODEL_DIR", str(KIT_ROOT / "checkpoints/orangepi_aifly_1b_v2_sft_bf16")))
QAT_BUNDLE = KIT_ROOT / "qat_out/aifly_v3_qat_hwexact_w8.pt"

DEFAULT_CKPT = KIT_ROOT / "eagle_out/aifly_eagle1l_v3_longctx.pt"
DEFAULT_VOCAB = KIT_ROOT / "eagle_out/aifly_draft_vocab_ids_30720.npy"
ROLLOUT_CACHE = KIT_ROOT / "eagle_out/data/offline_eval_rollouts_cache.pt"
DEFAULT_OUT = KIT_ROOT / "eagle_out/eagle_eval_report.json"

for _p in (LIB_DIR, EVAL_DIR, EAGLE_DIR):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

from device_utils import empty_cache, resolve_device  # noqa: E402
from score_eval import load_all_cases  # noqa: E402
from wire_format import AIFLY_TOOLS, render_prompt  # noqa: E402
from eagle_model_v3 import (  # noqa: E402
    Eagle1LayerDrafter,
    PAGE_SLOTS,
    fake_quant_s8_per_head,
    resolve_safetensors_path,
    rms_norm_w,
    slice_3page_active_kv,
    unit_rmsnorm,
)
from fast_aifly_target import BatchedLongCtxSession, FastAIflyTarget  # noqa: E402


def fit_lloyd_max_w4_plut_matrix(w_np: np.ndarray, force_zero: bool = False, n_iters: int = 3) -> Tuple[np.ndarray, float]:
    """Exact replica of `eagle_layer_n1_s8._fit_plut_and_pack_w4_eagle` Lloyd-Max 16-entry W4-PLUT!"""
    # w_np shape [Out, In] -> transpose to [K=In, N=Out] to match Cube column-wise scaling
    W = np.asarray(w_np.T, dtype=np.float32)
    K, N = W.shape
    col_absmax = np.maximum(np.max(np.abs(W), axis=0), 1e-8)
    nz_rows = np.max(np.abs(W), axis=1) > 1e-9
    W_fit = W[nz_rows] if nz_rows.any() else W
    step = max(1, N // 1024)
    sub = (W_fit[:, ::step] / col_absmax[None, ::step]).ravel()

    n_levels = 15 if force_zero else 16
    qs = np.linspace(0.002, 0.998, n_levels)
    centers = np.quantile(sub, qs).astype(np.float32)
    for _ in range(12):
        mids = 0.5 * (centers[:-1] + centers[1:])
        idx = np.searchsorted(mids, sub)
        for c in range(n_levels):
            m = (idx == c)
            if m.any():
                centers[c] = float(sub[m].mean())
        centers.sort()

    peak = max(float(np.max(np.abs(centers))), 1e-6)
    plut_i8 = np.clip(np.rint(centers / peak * 127.0), -127, 127).astype(np.int8)
    plut_list = sorted(set(int(x) for x in plut_i8))
    if force_zero and 0 not in plut_list:
        plut_list.append(0)
        plut_list.sort()
    while len(plut_list) < 16:
        gaps = [(plut_list[i + 1] - plut_list[i], i) for i in range(len(plut_list) - 1)]
        _, gi = max(gaps)
        mid = (plut_list[gi] + plut_list[gi + 1]) // 2
        if mid not in plut_list:
            plut_list.append(mid)
            plut_list.sort()
        else:
            break
    plut_i8 = np.array(plut_list[:16], dtype=np.int8)
    zero_code = int(np.where(plut_i8 == 0)[0][0]) if force_zero else -1
    plut_f = plut_i8.astype(np.float32)
    mids_base = 0.5 * (plut_f[:-1] + plut_f[1:])

    b_scale = (col_absmax / 127.0).astype(np.float32)
    codes = np.empty((K, N), dtype=np.uint8)
    for _ in range(n_iters):
        Wn = W / np.maximum(b_scale[None, :], 1e-8)
        codes = np.searchsorted(mids_base, Wn).astype(np.uint8)
        if zero_code >= 0:
            codes[~nz_rows, :] = zero_code
        P_mat = plut_f[codes]
        b_scale = np.maximum(
            np.sum(W * P_mat, axis=0) / np.maximum(np.sum(P_mat * P_mat, axis=0), 1e-8),
            1e-7,
        )
    W_hat = plut_f[codes] * b_scale[None, :]
    cos = float(np.sum(W.astype(np.float64) * W_hat.astype(np.float64)) / (
        np.linalg.norm(W.astype(np.float64)) * np.linalg.norm(W_hat.astype(np.float64)) + 1e-12
    ))
    return W_hat.T.astype(np.float32), cos


def make_hw_exact_w4_eagle(model: Eagle1LayerDrafter) -> Tuple[Eagle1LayerDrafter, dict]:
    """Fold LayerNorms identically to `eagle_layer_n1_s8_v3.py`, quantize all 8 Cube matrices to W4-PLUT,
    and set LayerNorm weights to 1.0 (unit RMSNorm) — 100% hardware-exact weight simulation!"""
    mq = copy.deepcopy(model).cpu().float()
    per_layer = {}

    # 1. Fused [fc_h * norm_h ; fc_e * norm_e ; zeros] (4608 -> 1536) with forced zero PLUT!
    W_fuse = np.zeros((1536, 4608), dtype=np.float32)
    W_fuse[:, 0:1536] = (mq.fc_h.weight.data * mq.norm_h.data.unsqueeze(0)).numpy()
    W_fuse[:, 1536:3072] = (mq.fc_e.weight.data * mq.norm_e.data.unsqueeze(0)).numpy()
    W_fuse_q, c_fuse = fit_lloyd_max_w4_plut_matrix(W_fuse, force_zero=True)
    mq.fc_h.weight.data.copy_(torch.from_numpy(W_fuse_q[:, 0:1536]))
    mq.fc_e.weight.data.copy_(torch.from_numpy(W_fuse_q[:, 1536:3072]))
    mq.norm_h.data.fill_(1.0)
    mq.norm_e.data.fill_(1.0)
    per_layer["fuse_proj"] = round(c_fuse, 6)

    # 2. Q/K/V folded with input_layernorm
    ln0 = mq.input_layernorm.data.unsqueeze(0)
    for nm, mod in (("q_proj", mq.q_proj), ("k_proj", mq.k_proj), ("v_proj", mq.v_proj)):
        Wq, c = fit_lloyd_max_w4_plut_matrix((mod.weight.data * ln0).numpy(), force_zero=False)
        mod.weight.data.copy_(torch.from_numpy(Wq))
        per_layer[nm] = round(c, 6)
    mq.input_layernorm.data.fill_(1.0)

    # 3. O_proj
    Wo, co = fit_lloyd_max_w4_plut_matrix(mq.o_proj.weight.data.numpy(), force_zero=False)
    mq.o_proj.weight.data.copy_(torch.from_numpy(Wo))
    per_layer["o_proj"] = round(co, 6)

    # 4. Gate/Up folded with post_attention_layernorm, Down
    ln1 = mq.post_attention_layernorm.data.unsqueeze(0)
    for nm, mod in (("gate_proj", mq.gate_proj), ("up_proj", mq.up_proj)):
        Wq, c = fit_lloyd_max_w4_plut_matrix((mod.weight.data * ln1).numpy(), force_zero=False)
        mod.weight.data.copy_(torch.from_numpy(Wq))
        per_layer[nm] = round(c, 6)
    mq.post_attention_layernorm.data.fill_(1.0)

    Wd, cd = fit_lloyd_max_w4_plut_matrix(mq.down_proj.weight.data.numpy(), force_zero=False)
    mq.down_proj.weight.data.copy_(torch.from_numpy(Wd))
    per_layer["down_proj"] = round(cd, 6)

    return mq, {
        "mean_w4_cos": round(float(np.mean(list(per_layer.values()))), 6),
        "min_w4_cos": round(float(min(per_layer.values())), 6),
        "min_layer": min(per_layer, key=per_layer.get),
        "per_layer": per_layer,
    }


def ensure_offline_eval_rollouts(force_rebuild: bool = False, model_dir: Path = CKPT_DIR, qat_bundle: Path = QAT_BUNDLE, cache_path: Path = ROLLOUT_CACHE, device: torch.device | None = None) -> List[dict]:
    """Generate and cache strictly held-out greedy rollouts from `orangepi_aifly_1b_final_bf16`."""
    if cache_path.exists() and not force_rebuild:
        return torch.load(str(cache_path), map_location="cpu", weights_only=False)

    print("Generating held-out greedy rollouts from orangepi_aifly_1b_final_bf16 (read-only eval)...", flush=True)
    cases = load_all_cases()
    # Select balanced held-out subset covering all 5 required categories:
    # Chat (12), Agent XML (12), Code (10), LongCtx 4K (4), LongCtx 10K (all 8K & 12K = 8)
    selected = []
    chat_c = [c for c in cases if c["suite"] == "AIfly-Chat-30"][:12]
    # Pick tool-calling + neg-trigger mix in Agent-30 (prefer positive XML tool-calling cases!)
    agent_all = [c for c in cases if c["suite"] == "AIfly-Agent-30"]
    agent_pos = [c for c in agent_all if c.get("meta", {}).get("expect_tool", True)][:10]
    agent_neg = [c for c in agent_all if not c.get("meta", {}).get("expect_tool", True)][:2]
    agent_c = agent_pos + agent_neg
    code_c = [c for c in cases if c["suite"] == "AIfly-Code-25"][:10]
    lc_4k = [c for c in cases if c["suite"] == "LongCtx-4K-16K" and c["id"].startswith("long_4k_")]
    lc_10k = [c for c in cases if c["suite"] == "LongCtx-4K-16K" and c["id"].startswith(("long_8k_", "long_12k_"))]

    for cat, lst, max_new in (
        ("Chat", chat_c, 160),
        ("Agent_XML", agent_c, 128),
        ("Code", code_c, 192),
        ("LongCtx_4K", lc_4k, 128),
        ("LongCtx_10K", lc_10k, 128),
    ):
        for c in lst:
            selected.append((cat, max_new, c))

    dev = device or resolve_device("auto")
    fm = FastAIflyTarget(ckpt_dir=model_dir, device=str(dev), dtype=torch.bfloat16, max_seq_len=16384)
    # Also load QAT lm_head to measure QAT target top-1 agreement on generated steps!
    qat_bundle = torch.load(str(QAT_BUNDLE), map_location="cpu", weights_only=False)
    W_q_i8, rq_q = qat_bundle["weights"]["lm_head"]
    W_q_eff = (W_q_i8.float() * rq_q.float().unsqueeze(1) / 256.0).to(device=dev, dtype=torch.bfloat16)

    out_records = []
    # Run short prompts in batches of 8, long prompts in batches of 2
    short_sel = [s for s in selected if not s[0].startswith("LongCtx")]
    long_sel = [s for s in selected if s[0].startswith("LongCtx")]

    for group, bs in ((short_sel, 8), (long_sel, 2)):
        for st in range(0, len(group), bs):
            chunk = group[st : st + bs]
            B = len(chunk)
            p_lists = []
            max_new_b = max(x[1] for x in chunk)
            for cat, max_new, c in chunk:
                tools = AIFLY_TOOLS if c.get("use_tools") else None
                ptxt = render_prompt(c["messages"], tools=tools, add_generation_prompt=True, enable_thinking=False, bos_token="<s>")
                pids = fm.encode(ptxt)
                if not pids or pids[0] != 0:
                    pids = [0] + pids
                if len(pids) > 12000:
                    pids = pids[:12000]
                p_lists.append(pids)
            max_p = max(len(p) for p in p_lists)
            sess = BatchedLongCtxSession(fm, batch_size=B, max_slots=min(13312, max_p + max_new_b + 64))
            sess.prefill_tokens(p_lists, chunk_size=1024)
            gen_ids_b, _ = sess.generate_assistant_turns(max_new_tokens=max_new_b)
            res_list = sess.finalize_all()
            sess.clear()

            for (cat, _, c), p_ids, gen_ids, res in zip(chunk, p_lists, gen_ids_b, res_list):
                H = res["H"]
                X = res["X"].tolist()
                p_len = len(p_ids)
                # Compute exact BF16 greedy_next AND QAT lm_head greedy_next on the generated span!
                h_gen = H[p_len - 1 : -1].to(device=dev, dtype=torch.bfloat16)
                g_bf16 = fm.hidden_to_logits(h_gen).argmax(dim=-1).cpu().tolist()
                u_unit = unit_rmsnorm(h_gen.float(), 1e-6).to(torch.bfloat16)
                g_qat = F.linear(u_unit, W_q_eff).argmax(dim=-1).cpu().tolist()
                # Full G array aligned with X (for t in [p_len-1 .. len(X)-2], G[t] == X[t+1])
                G = list(X[1:]) + [1]
                G_qat = list(G)
                for idx_g, tok_q in enumerate(g_qat):
                    if p_len - 1 + idx_g < len(G_qat):
                        G_qat[p_len - 1 + idx_g] = tok_q
                out_records.append({
                    "id": c["id"],
                    "category": cat,
                    "prompt_len": p_len,
                    "gen_len": len(gen_ids),
                    "X": X,
                    "G": G,
                    "G_qat": G_qat,
                    "H": H,
                })
                print(f"  [{cat:11s}] {c['id']:22s} prompt={p_len:5d} gen={len(gen_ids):3d}", flush=True)
            empty_cache()

    del fm, W_q_eff
    empty_cache()
    cache_path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(out_records, str(cache_path))
    return out_records


@torch.inference_mode()
def draft_topk_probs(hs, final_norm_w, head_w, vocab_map, topk=4):
    u = unit_rmsnorm(hs, 1e-6) if final_norm_w is None else rms_norm_w(hs, final_norm_w, 1e-6)
    logits = F.linear(u.to(head_w.dtype), head_w).float()
    probs = F.softmax(logits, dim=-1)
    tp, ti = torch.topk(probs, k=topk, dim=-1)
    if vocab_map is not None:
        ti = vocab_map[ti]
    return ti.cpu().tolist(), tp.cpu().tolist()


def count_tree_accepted(children_map, G, t, span_end):
    cur = 0
    accepted = 0
    while True:
        pos = t + 1 + accepted
        if pos >= span_end - 1:
            break
        target_tok = G[pos]
        matched = None
        for cid, tid in children_map.get(cur, ()):
            if tid == target_tok:
                matched = cid
                break
        if matched is None:
            break
        cur = matched
        accepted += 1
    return accepted


@torch.inference_mode()
def precompute_real_kv(eagle, H_dev, X_dev, embed_w, k_scales, v_scales):
    S = H_dev.shape[0] - 1
    device = H_dev.device
    ks, vs = [], []
    for st in range(0, S, 2048):
        ed = min(S, st + 2048)
        kn, vn = eagle.compute_kv_only(
            H_dev[st:ed].unsqueeze(0),
            F.embedding(X_dev[st + 1 : ed + 1], embed_w).float().unsqueeze(0),
            torch.arange(st, ed, device=device, dtype=torch.long),
        )
        if k_scales is not None:
            kn = fake_quant_s8_per_head(kn, k_scales)
        if v_scales is not None:
            vn = fake_quant_s8_per_head(vn, v_scales)
        ks.append(kn)
        vs.append(vn)
    return torch.cat(ks, dim=2), torch.cat(vs, dim=2)


def _evict(k_act, v_act, act_pos, q_pos):
    min_r = max(0, (q_pos // PAGE_SLOTS - 1) * PAGE_SLOTS)
    if min_r <= PAGE_SLOTS:
        return k_act, v_act, act_pos
    keep = (act_pos < PAGE_SLOTS) | (act_pos >= min_r)
    if keep.all():
        return k_act, v_act, act_pos
    return k_act[:, :, keep, :], v_act[:, :, keep, :], act_pos[keep]


@torch.inference_mode()
def draft_chain(eagle, h_anc, e_anc, pos_anchor, k_full, v_full, embed_w, final_norm_w, head_w, vocab_map, k_steps, k_scales, v_scales, device):
    k_act, v_act, act_pos = slice_3page_active_kv(k_full[:, :, :pos_anchor, :], v_full[:, :, :pos_anchor, :], pos_anchor, PAGE_SLOTS)
    cmap = {0: []}
    pos0 = torch.tensor([pos_anchor], device=device, dtype=torch.long)
    h_cur, kr, vr = eagle.forward_kv(h_anc, e_anc, pos0, k_act, v_act, cache_pos_ids=act_pos, k_scales=k_scales, v_scales=v_scales, use_3page_window=True, bucket_kv=True)
    toks, _ = draft_topk_probs(h_cur[:, 0, :], final_norm_w, head_w, vocab_map, topk=1)
    dtok = toks[0][0]
    cmap[0].append((1, dtok))
    cmap[1] = []
    kt, vt, pt = torch.cat([k_act, kr], 2), torch.cat([v_act, vr], 2), torch.cat([act_pos, pos0], 0)
    for step in range(1, k_steps):
        pi = pos_anchor + step
        if (pi // PAGE_SLOTS) > ((pi - 1) // PAGE_SLOTS):
            kt, vt, pt = _evict(kt, vt, pt, pi)
        e_in = F.embedding(torch.tensor([[dtok]], device=device), embed_w).float()
        ps = torch.tensor([pi], device=device, dtype=torch.long)
        h_cur, kn, vn = eagle.forward_kv(h_cur, e_in, ps, kt, vt, cache_pos_ids=pt, k_scales=k_scales, v_scales=v_scales, use_3page_window=True, bucket_kv=True)
        kt, vt, pt = torch.cat([kt, kn], 2), torch.cat([vt, vn], 2), torch.cat([pt, ps], 0)
        toks, _ = draft_topk_probs(h_cur[:, 0, :], final_norm_w, head_w, vocab_map, topk=1)
        dtok = toks[0][0]
        cmap[step].append((step + 1, dtok))
        cmap[step + 1] = []
    return cmap


@torch.inference_mode()
def draft_tree(eagle, h_anc, e_anc, pos_anchor, k_full, v_full, embed_w, final_norm_w, head_w, vocab_map, n_steps, max_nodes, frontier_width, adapt_tau, k_scales, v_scales, device):
    """Exact 3-Page EAGLE-2 dynamic tree matching `EagleTreeDrafter` (pruned to max_nodes <= 7 for verify_b8!)."""
    k_act, v_act, act_pos = slice_3page_active_kv(k_full[:, :, :pos_anchor, :], v_full[:, :, :pos_anchor, :], pos_anchor, PAGE_SLOTS)
    S_past = k_act.shape[2]
    pos0 = torch.tensor([pos_anchor], device=device, dtype=torch.long)
    h_root, kr, vr = eagle.forward_kv(h_anc, e_anc, pos0, k_act, v_act, cache_pos_ids=act_pos, k_scales=k_scales, v_scales=v_scales, use_3page_window=True, bucket_kv=True)
    ids0, probs0 = draft_topk_probs(h_root[:, 0, :], final_norm_w, head_w, vocab_map, topk=4)

    draft_k = [kr]
    draft_v = [vr]
    draft_pos = [pos_anchor]
    nodes = [{"id": 0, "parent": -1, "tok": -1, "prob": 1.0, "depth": 0, "h": h_root[:, 0, :], "kv_idx": 0}]
    frontier = []
    k0_branch = 1 if probs0[0][0] >= adapt_tau else min(frontier_width, 2)
    for r in range(k0_branch):
        nid = len(nodes)
        nodes.append({"id": nid, "parent": 0, "tok": ids0[0][r], "prob": probs0[0][r], "depth": 1, "h": None, "kv_idx": -1})
        frontier.append(nid)

    for depth in range(1, n_steps):
        if not frontier:
            break
        pi = pos_anchor + depth
        F_n = len(frontier)
        h_in = torch.stack([nodes[nodes[nid]["parent"]]["h"][0] for nid in frontier], dim=0).unsqueeze(0)
        e_in = F.embedding(torch.tensor([[nodes[nid]["tok"] for nid in frontier]], device=device), embed_w).float()
        pos_in = torch.full((F_n,), pi, device=device, dtype=torch.long)

        # Build exact ancestor + 3-page attention mask for all F_n frontier nodes in 1 batched call!
        k_d = torch.cat(draft_k, dim=2)
        v_d = torch.cat(draft_v, dim=2)
        n_d = k_d.shape[2]
        k_all = torch.cat([k_act, k_d], dim=2)
        v_all = torch.cat([v_act, v_d], dim=2)

        min_r = max(0, (pi // PAGE_SLOTS - 1) * PAGE_SLOTS)
        past_ok = (act_pos < PAGE_SLOTS) | (act_pos >= min_r)
        mask = torch.zeros((1, 1, F_n, S_past + n_d + F_n), dtype=torch.bool, device=device)
        mask[:, :, :, :S_past] = past_ok.view(1, 1, 1, S_past)
        for fi, nid in enumerate(frontier):
            cur = nodes[nid]["parent"]
            while cur >= 0:
                kv_i = nodes[cur]["kv_idx"]
                if kv_i >= 0:
                    mask[0, 0, fi, S_past + kv_i] = True
                cur = nodes[cur]["parent"]
            mask[0, 0, fi, S_past + n_d + fi] = True

        h_out, k_new, v_new = eagle.forward_kv(
            h_in, e_in, pos_in, k_all, v_all, attn_mask=mask,
            k_scales=k_scales, v_scales=v_scales, use_3page_window=False, bucket_kv=True,
        )
        t_ids, t_probs = draft_topk_probs(h_out[0], final_norm_w, head_w, vocab_map, topk=2)

        next_cands = []
        for fi, nid in enumerate(frontier):
            kv_idx = len(draft_k)
            draft_k.append(k_new[:, :, fi : fi + 1, :])
            draft_v.append(v_new[:, :, fi : fi + 1, :])
            draft_pos.append(pi)
            nodes[nid]["h"] = h_out[:, fi, :]
            nodes[nid]["kv_idx"] = kv_idx
            br = 1 if t_probs[fi][0] >= adapt_tau else 2
            for r in range(br):
                cum_p = nodes[nid]["prob"] * t_probs[fi][r]
                next_cands.append((cum_p, nid, t_ids[fi][r]))

        next_cands.sort(reverse=True)
        new_frontier = []
        for cum_p, pid, tid in next_cands[:frontier_width]:
            nid = len(nodes)
            nodes.append({"id": nid, "parent": pid, "tok": tid, "prob": cum_p, "depth": depth + 1, "h": None, "kv_idx": -1})
            new_frontier.append(nid)
        frontier = new_frontier

    # Prune to top `max_nodes` valid tree nodes (always ensuring parent included!)
    keep_ids = {0}
    cands = sorted(nodes[1:], key=lambda x: x["prob"], reverse=True)
    for nd in cands:
        if len(keep_ids) - 1 >= max_nodes:
            break
        # Add path to root if budget allows
        path = []
        cur = nd["id"]
        while cur not in keep_ids:
            path.append(cur)
            cur = nodes[cur]["parent"]
        if (len(keep_ids) - 1) + len(path) <= max_nodes:
            keep_ids.update(path)

    cmap: Dict[int, List[Tuple[int, int]]] = {i: [] for i in keep_ids}
    for nd in nodes[1:]:
        if nd["id"] in keep_ids:
            cmap[nd["parent"]].append((nd["id"], nd["tok"]))
    return cmap


@torch.inference_mode()
def eval_drafter_mode(
    mode_name: str,
    eagle: Eagle1LayerDrafter,
    final_norm_w: Optional[torch.Tensor],
    head_w: torch.Tensor,
    vocab_map: torch.Tensor,
    embed_w: torch.Tensor,
    k_scales: Optional[torch.Tensor],
    v_scales: Optional[torch.Tensor],
    rollouts: List[dict],
    device: torch.device,
    use_qat_target: bool = False,
) -> dict:
    eagle = eagle.to(device=device, dtype=torch.float32).eval()
    t0 = time.time()
    strategies = {
        "d4_adapt": ("tree", 4, 7, 2, 0.82),
        "tree_d7":  ("tree", 7, 7, 2, 0.82),
        "chain_d6": ("chain", 6, 6, 1, 1.0),
    }
    stats = {s: defaultdict(lambda: {"toks": 0, "steps": 0}) for s in strategies}
    k0_hits = defaultdict(lambda: [0, 0])  # [hits, tot]

    for rec in rollouts:
        cat = rec["category"]
        p_len = rec["prompt_len"]
        X = rec["X"]
        G = rec["G_qat"] if use_qat_target else rec["G"]
        L = len(X)
        if L - p_len < 6:
            continue
        H_dev = rec["H"].to(device=device, dtype=torch.float32)
        X_dev = torch.tensor(X, device=device, dtype=torch.long)
        k_full, v_full = precompute_real_kv(eagle, H_dev, X_dev, embed_w, k_scales, v_scales)

        # Quick k0 Top-1 measurement across generated steps
        span_start = p_len - 1
        span_end = L - 1

        for s_name, (kind, n_steps, max_n, fw, tau) in strategies.items():
            t = span_start
            while t < span_end - 1:
                h_anc = H_dev[t : t + 1].unsqueeze(0)
                e_anc = F.embedding(X_dev[t + 1 : t + 2].unsqueeze(0), embed_w).float()
                if kind == "chain":
                    cmap = draft_chain(eagle, h_anc, e_anc, t, k_full, v_full, embed_w, final_norm_w, head_w, vocab_map, n_steps, k_scales, v_scales, device)
                else:
                    cmap = draft_tree(eagle, h_anc, e_anc, t, k_full, v_full, embed_w, final_norm_w, head_w, vocab_map, n_steps, max_n, fw, tau, k_scales, v_scales, device)
                acc = count_tree_accepted(cmap, G, t, span_end)
                if s_name == "chain_d6":
                    k0_hits[cat][0] += int(acc >= 1)
                    k0_hits[cat][1] += 1
                    k0_hits["OVERALL"][0] += int(acc >= 1)
                    k0_hits["OVERALL"][1] += 1
                adv = 1 + acc
                stats[s_name][cat]["toks"] += adv
                stats[s_name][cat]["steps"] += 1
                stats[s_name]["OVERALL"]["toks"] += adv
                stats[s_name]["OVERALL"]["steps"] += 1
                t += adv
        empty_cache()

    res = {"mode": mode_name, "target": "qat_w8_lmhead" if use_qat_target else "final_bf16", "wall_sec": round(time.time() - t0, 1), "strategies": {}}
    for s_name in strategies:
        res["strategies"][s_name] = {
            cat: {
                "E_accepted": round(v["toks"] / max(v["steps"], 1), 4),
                "tokens": v["toks"],
                "verify_steps": v["steps"],
            }
            for cat, v in sorted(stats[s_name].items())
        }
    res["k0_top1_on_rollout"] = {
        cat: round(v[0] / max(v[1], 1), 4) for cat, v in sorted(k0_hits.items())
    }
    return res


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model-dir", type=Path, default=CKPT_DIR)
    parser.add_argument("--qat-pt", type=Path, default=QAT_BUNDLE)
    parser.add_argument("--data-dir", type=Path, default=None)
    parser.add_argument("--out-dir", type=Path, default=None)
    parser.add_argument("--device", type=str, default="auto")
    parser.add_argument("--ckpt", type=Path, default=DEFAULT_CKPT)
    parser.add_argument("--vocab", type=Path, default=DEFAULT_VOCAB)
    parser.add_argument("--out", type=Path, default=DEFAULT_OUT)
    parser.add_argument("--rebuild-cache", action="store_true")
    args = parser.parse_args()

    if args.out_dir is not None:
        args.out_dir.mkdir(parents=True, exist_ok=True)
        if args.ckpt == DEFAULT_CKPT:
            args.ckpt = args.out_dir / "aifly_eagle1l_v3_longctx.pt"
        if args.vocab == DEFAULT_VOCAB:
            args.vocab = args.out_dir / "aifly_draft_vocab_ids_30720.npy"
        if args.out == DEFAULT_OUT:
            args.out = args.out_dir / "eagle_eval_report.json"
    cache_path = (args.data_dir / "offline_eval_rollouts_cache.pt") if args.data_dir else (args.out.parent / "data/offline_eval_rollouts_cache.pt")
    model_dir = args.model_dir.resolve()
    t0 = time.time()
    device = resolve_device(args.device)
    rollouts = ensure_offline_eval_rollouts(
        force_rebuild=args.rebuild_cache,
        model_dir=model_dir,
        qat_bundle=args.qat_pt.resolve(),
        cache_path=cache_path,
        device=device,
    )
    print(f"Loaded {len(rollouts)} held-out rollouts across {sorted(set(r['category'] for r in rollouts))} on {device}", flush=True)

    vocab_np = np.load(str(args.vocab)).astype(np.int64)
    vocab_t = torch.from_numpy(vocab_np).to(device=device, dtype=torch.long)

    st_path = resolve_safetensors_path(model_dir)
    with safe_open(str(st_path), framework="pt", device="cpu") as f:
        embed_w = f.get_tensor("model.embed_tokens.weight").to(device=device, dtype=torch.bfloat16)
        final_norm_w = f.get_tensor("model.norm.weight").to(device=device, dtype=torch.float32)
        lm_head_30k_fp16 = f.get_tensor("lm_head.weight")[vocab_np].to(device=device, dtype=torch.float16)

    # Exact W4-PLUT 30K fused draft head (matching head_draft_30k_w4.om!)
    fused_30k_np = (lm_head_30k_fp16.cpu().float() * final_norm_w.cpu().unsqueeze(0)).numpy()
    w4_head_np, head_30k_w4_cos = fit_lloyd_max_w4_plut_matrix(fused_30k_np, force_zero=False)
    head_30k_w4 = torch.from_numpy(w4_head_np).to(device=device, dtype=torch.float16)
    print(f"Built HW-exact W4-PLUT 30K draft head: cos={head_30k_w4_cos:.6f}", flush=True)

    # Load trained EAGLE checkpoint
    ckpt = torch.load(str(args.ckpt), map_location="cpu", weights_only=False)
    eagle_fp16 = Eagle1LayerDrafter(max_seq_len=16384, dropout=0.0)
    eagle_fp16.load_state_dict({k: v.float() for k, v in ckpt["state_dict"].items()}, strict=True)
    k_scales = ckpt["eagle_k_scales"].to(device=device, dtype=torch.float32)
    v_scales = ckpt["eagle_v_scales"].to(device=device, dtype=torch.float32)

    eagle_w4, w4_stats = make_hw_exact_w4_eagle(eagle_fp16)
    print(f"Built HW-exact W4-PLUT EAGLE-1L: mean_cos={w4_stats['mean_w4_cos']:.6f}, min_cos={w4_stats['min_w4_cos']:.6f} ({w4_stats['min_layer']})", flush=True)

    # 1. FP16 EAGLE vs final_bf16
    r_fp16 = eval_drafter_mode("FP16_EAGLE", eagle_fp16, final_norm_w, lm_head_30k_fp16, vocab_t, embed_w, None, None, rollouts, device, use_qat_target=False)
    # 2. HW-Exact W4/S8 EAGLE + 30K W4 Head vs final_bf16
    r_w4s8 = eval_drafter_mode("HW_EXACT_W4_S8", eagle_w4, None, head_30k_w4, vocab_t, embed_w, k_scales, v_scales, rollouts, device, use_qat_target=False)
    # 3. HW-Exact W4/S8 EAGLE + 30K W4 Head vs QAT target LM Head
    r_w4s8_qat = eval_drafter_mode("HW_EXACT_W4_S8_vs_QAT", eagle_w4, None, head_30k_w4, vocab_t, embed_w, k_scales, v_scales, rollouts, device, use_qat_target=True)

    summary = {
        "FP16_EAGLE_tree_d7": {k: v["E_accepted"] for k, v in r_fp16["strategies"]["tree_d7"].items()},
        "HW_W4_S8_tree_d7": {k: v["E_accepted"] for k, v in r_w4s8["strategies"]["tree_d7"].items()},
        "HW_W4_S8_d4_adapt": {k: v["E_accepted"] for k, v in r_w4s8["strategies"]["d4_adapt"].items()},
        "HW_W4_S8_chain_d6": {k: v["E_accepted"] for k, v in r_w4s8["strategies"]["chain_d6"].items()},
        "HW_W4_S8_vs_QAT_tree_d7": {k: v["E_accepted"] for k, v in r_w4s8_qat["strategies"]["tree_d7"].items()},
    }

    report = {
        "tag": "OFFLINE-SIM",
        "ckpt": str(args.ckpt),
        "epoch": ckpt.get("epoch"),
        "head_30k_w4_cos": round(head_30k_w4_cos, 6),
        "eagle_w4_stats": w4_stats,
        "k_scales": [round(float(x), 6) for x in ckpt["eagle_k_scales"].tolist()],
        "v_scales": [round(float(x), 6) for x in ckpt["eagle_v_scales"].tolist()],
        "summary": summary,
        "results": {
            "FP16_EAGLE_vs_BF16": r_fp16,
            "HW_EXACT_W4_S8_vs_BF16": r_w4s8,
            "HW_EXACT_W4_S8_vs_QAT": r_w4s8_qat,
        },
        "wall_sec": round(time.time() - t0, 2),
    }
    args.out.write_text(json.dumps(report, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")

    print("\n=== [OFFLINE-SIM] Multi-Domain Speculative Acceptance Scorecard (E[accepted_tokens_per_verify]) ===", flush=True)
    cats = ["Chat", "Agent_XML", "Code", "LongCtx_4K", "LongCtx_10K", "OVERALL"]
    print(f"{'Category':12s} | {'FP16 tree_d7':>12s} | {'W4/S8 tree_d7':>13s} | {'W4/S8 d4_adapt':>14s} | {'W4/S8 chain_d6':>14s} | {'W4/S8 vs QAT':>12s}", flush=True)
    print("-" * 92, flush=True)
    for c in cats:
        print(
            f"{c:12s} | "
            f"{summary['FP16_EAGLE_tree_d7'].get(c, 0):12.3f} | "
            f"{summary['HW_W4_S8_tree_d7'].get(c, 0):13.3f} | "
            f"{summary['HW_W4_S8_d4_adapt'].get(c, 0):14.3f} | "
            f"{summary['HW_W4_S8_chain_d6'].get(c, 0):14.3f} | "
            f"{summary['HW_W4_S8_vs_QAT_tree_d7'].get(c, 0):12.3f}",
            flush=True,
        )
    print(f"\nSaved {args.out} in {report['wall_sec']}s", flush=True)


if __name__ == "__main__":
    main()
