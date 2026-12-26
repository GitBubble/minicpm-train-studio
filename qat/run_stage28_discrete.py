#!/usr/bin/env python3
"""Surgical Stage 2.8: Armijo-Verified Hardware-Exact Discrete Integer Coordinate QAT
on frozen `(W_i8, req_f16)` from `aifly_v2_phase_b_w8.pt`, using exact `stage4_discrete_qat.py`
surgical flip budgets (`p_grid = [5e-5, 1.5e-4, 5e-4, 1.5e-3]`, `row_cap_mult = 3.0`) and exact
FP32 validation KL on strictly disjoint `qat_corpus.jsonl` splits.

Followed by Stage 3 Full [OFFLINE-SIM] Hardware-Exact Parity Gate + Native BF16 Ceiling Comparison
+ 4-Prompt Free-Gen Sanity Check -> saves `qat/aifly_v3_qat_hwexact_w8.pt` & `qat/qat_parity_report.json`.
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
ROOT = KIT_ROOT
QAT_DIR = ROOT / "qat"
EVAL_DIR = ROOT / "eval"
CKPT_DIR = Path(os.environ.get("AIFLY_MODEL_DIR", str(KIT_ROOT / "checkpoints/orangepi_aifly_1b_v2_sft_bf16")))

for _p in (KIT_ROOT / "lib", QAT_DIR, EVAL_DIR):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))
from device_utils import empty_cache, resolve_device  # noqa: E402

from hw_exact_aifly import (  # noqa: E402
    CORPUS_JSONL,
    HW_SPEC_PATH,
    LAYER_MAT_NAMES,
    NUM_LAYERS,
    R_HEAD,
    ST_PATH,
    TOK_PATH,
    VOCAB_SIZE,
    AIflyFP32Teacher,
    AIflyHWExactStudent,
    build_prefill_pos0_weights,
    build_rope,
    get_mem_stats,
    load_qat_corpus,
    rotate_half,
)
from run_stage3a_qat import (  # noqa: E402
    HID_LAYERS,
    build_or_load_parity_cache,
    evaluate_real_split_parity,
    run_freegen_4prompt_sanity,
    verify_kv_eq_alignment,
)
from run_stage3a_qat_v2 import forward_realsplit_train  # noqa: E402


def select_and_apply_flips(
    cur_i8: Dict[str, torch.Tensor],
    flip_info: Dict[str, Tuple[torch.Tensor, torch.Tensor]],
    p_frac: float,
    row_cap_mult: float = 3.0,
) -> Tuple[Dict[str, torch.Tensor], int]:
    """Per-matrix top-p_frac integer +-1 flips with strict per-row cap (matches stage4_discrete_qat.py)."""
    cand_i8: Dict[str, torch.Tensor] = {}
    tot_flips = 0
    for k, w in cur_i8.items():
        sd, gn = flip_info[k]
        Cout, K = w.shape
        k_target = max(1, int(round(gn.numel() * p_frac)))
        max_r = max(1, int(math.ceil(K * p_frac * row_cap_mult)))
        # Fast per-row top-max_r selection, then global top-k_target within matrix
        top_vals, top_cols = torch.topk(gn, min(max_r, K), dim=1)
        flat_vals = top_vals.reshape(-1)
        k_take = min(k_target, int((flat_vals > 0).sum().item()))
        if k_take == 0:
            cand_i8[k] = w
            continue
        chosen_flat = torch.topk(flat_vals, k_take, sorted=False).indices
        rows = chosen_flat // top_vals.shape[1]
        pos_in_r = chosen_flat % top_vals.shape[1]
        cols = top_cols[rows, pos_in_r]
        w_new = w.clone()
        w_new[rows, cols] = (w_new[rows, cols] + sd[rows, cols]).clamp(-127, 127).to(torch.int8)
        cand_i8[k] = w_new
        tot_flips += k_take
    return cand_i8, tot_flips


@torch.no_grad()
def eval_native_bf16_ceiling(parity_cache: List[dict], dev: torch.device, st_path: Path | None = None) -> dict:
    with safe_open(str(st_path or ST_PATH), framework="pt", device="cpu") as f:
        emb = f.get_tensor("model.embed_tokens.weight").to(torch.bfloat16).to(dev)
        nw = f.get_tensor("model.norm.weight").to(torch.bfloat16).to(dev)
        lm = f.get_tensor("lm_head.weight").to(torch.bfloat16).to(dev)
        layers = []
        for L in range(24):
            p = f"model.layers.{L}"
            layers.append({k: f.get_tensor(f"{p}.{v}").to(torch.bfloat16).to(dev) for k, v in [
                ("r0", "input_layernorm.weight"), ("q", "self_attn.q_proj.weight"), ("k", "self_attn.k_proj.weight"),
                ("v", "self_attn.v_proj.weight"), ("o", "self_attn.o_proj.weight"), ("r1", "post_attention_layernorm.weight"),
                ("g", "mlp.gate_proj.weight"), ("u", "mlp.up_proj.weight"), ("d", "mlp.down_proj.weight"),
            ]})
    cos_b, sin_b = build_rope(8192, device=dev)
    cos_b, sin_b = cos_b.to(torch.bfloat16), sin_b.to(torch.bfloat16)
    ag = tot = 0
    kl_sum = 0.0
    cos_list = []
    dom_s: Dict[str, List[int]] = {}
    for c in parity_cache:
        ids = c["prompt_ids"] + c["gen_ids"][:-1]
        gids = c["gen_ids"]
        T = len(ids)
        h = emb[torch.tensor(ids, dtype=torch.long, device=dev)[None]]
        cr, sr = cos_b[:, :, :T], sin_b[:, :, :T]
        for lay in layers:
            x0 = (h.float() * torch.rsqrt(h.float().pow(2).mean(-1, keepdim=True) + 1e-6)).to(torch.bfloat16) * lay["r0"]
            q = F.linear(x0, lay["q"]).view(1, T, 16, 128).transpose(1, 2)
            k = F.linear(x0, lay["k"]).view(1, T, 2, 128).transpose(1, 2)
            v = F.linear(x0, lay["v"]).view(1, T, 2, 128).transpose(1, 2)
            q = q * cr + rotate_half(q) * sr
            k = k * cr + rotate_half(k) * sr
            att = F.scaled_dot_product_attention(q, k.repeat_interleave(8, 1), v.repeat_interleave(8, 1), is_causal=True).transpose(1, 2).contiguous().view(1, T, 2048)
            h = h + F.linear(att, lay["o"])
            x1 = (h.float() * torch.rsqrt(h.float().pow(2).mean(-1, keepdim=True) + 1e-6)).to(torch.bfloat16) * lay["r1"]
            h = h + F.linear(F.silu(F.linear(x1, lay["g"])) * F.linear(x1, lay["u"]), lay["d"])
        he = (h[:, -len(gids):].float() * torch.rsqrt(h[:, -len(gids):].float().pow(2).mean(-1, keepdim=True) + 1e-6)).to(torch.bfloat16) * nw
        lg = F.linear(he, lm)[0].float()
        ref = c["ref_logits_f16"].to(dev, dtype=torch.float32)
        lpt = F.log_softmax(ref, -1)
        pt = lpt.exp()
        kl_sum += float((pt * (lpt - F.log_softmax(lg, -1))).sum(-1).sum().item())
        cos_list.extend(F.cosine_similarity(lg, ref, dim=-1).cpu().tolist())
        preds = lg.argmax(-1).cpu().tolist()
        a = sum(1 for x, y in zip(preds, gids) if x == y)
        ag += a
        tot += len(gids)
        d = dom_s.setdefault(c["domain"], [0, 0])
        d[0] += a
        d[1] += len(gids)
    del emb, nw, lm, layers
    empty_cache(dev)
    return {
        "forced_agree": ag,
        "forced_total": tot,
        "top1_pct": round(100.0 * ag / tot, 3),
        "mean_kl": round(kl_sum / tot, 6),
        "mean_cos": round(float(np.mean(cos_list)), 6),
        "per_domain": {k: round(100.0 * a / t, 3) for k, (a, t) in sorted(dom_s.items())},
    }


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model-dir", type=Path, default=CKPT_DIR)
    ap.add_argument("--corpus", type=Path, default=CORPUS_JSONL)
    ap.add_argument("--out-dir", type=Path, default=KIT_ROOT / "qat_out")
    ap.add_argument("--hw-spec", type=Path, default=HW_SPEC_PATH)
    ap.add_argument("--eval-dir", type=Path, default=EVAL_DIR)
    ap.add_argument("--device", type=str, default="auto")
    args = ap.parse_args()

    t_all = time.time()
    model_dir = args.model_dir.resolve()
    st_path = model_dir / "model.safetensors"
    tok_path = model_dir / "tokenizer.json"
    out_dir = args.out_dir.resolve()
    out_dir.mkdir(parents=True, exist_ok=True)
    phase_b_path = out_dir / "aifly_v2_phase_b_w8.pt"
    final_bundle_path = out_dir / "aifly_v3_qat_hwexact_w8.pt"
    parity_report_path = out_dir / "qat_parity_report.json"
    parity_cache_path = out_dir / "parity_eval_cache.pt"

    dev = resolve_device(args.device)
    hw_spec = json.loads(args.hw_spec.read_text(encoding="utf-8"))["layers"]
    tok = Tokenizer.from_file(str(tok_path))
    records = load_qat_corpus(args.corpus)
    parity_cache = build_or_load_parity_cache(dev, tok, max_gen=80, st_path=st_path, eval_dir=args.eval_dir, cache_path=parity_cache_path)

    bundle = torch.load(phase_b_path, map_location="cpu", weights_only=False)
    alpha_k, alpha_v = list(bundle["alpha_k"]), list(bundle["alpha_v"])
    kv_eq_k, kv_eq_v = bundle["kv_eq_k"], bundle["kv_eq_v"]

    student = AIflyHWExactStudent(hw_spec, alpha_k, alpha_v, st_path=st_path, device=dev, max_rope_len=8192)
    prefill_w = build_prefill_pos0_weights(kv_eq_k, kv_eq_v, dev, st_path=st_path)

    # Strictly disjoint train/val from qat_corpus.jsonl (exact FP32 teacher logits on val!)
    long_recs = [r["ids"][:512] for r in records if len(r["ids"]) >= 512]
    val_seqs = [torch.tensor(long_recs[i : i + 4], dtype=torch.long) for i in range(len(long_recs) - 16, len(long_recs), 4)]
    train_seqs = long_recs[:-16]
    rng = random.Random(20261222)

    teacher = AIflyFP32Teacher(st_path=st_path, device=dev, max_rope_len=2048)
    val_targets = []
    with torch.no_grad():
        for vi, vb in enumerate(val_seqs):
            inp = vb.to(dev)
            zt, _ = teacher.forward_seq(inp, return_hiddens=(), logits_from=1)
            zt_f = zt.reshape(-1, VOCAB_SIZE)
            lpt = F.log_softmax(zt_f, -1)
            pt = lpt.exp()
            ent = (pt * lpt).sum(-1)
            # Keep exact FP32 top-normalized pt on CPU (or compute exact KL from zt_f16 re-softmaxed!)
            val_targets.append((inp, zt_f.to(torch.float16).cpu(), (vi != 3)))
            del zt, zt_f, lpt, pt, ent
    empty_cache(dev)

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
        for inp, zt16, use_s8 in val_targets:
            zs, _ = forward_realsplit_train(
                student, prefill_w, inp, use_s8_kv=use_s8,
                layer_weights_override=lws, lm_head_override=wh,
                return_hiddens=(), logits_from=1,
            )
            zs_f = zs.reshape(-1, VOCAB_SIZE)
            zt = zt16.to(dev, dtype=torch.float32)
            lpt = F.log_softmax(zt, -1)
            pt = lpt.exp()
            kl_sum += float((pt * (lpt - F.log_softmax(zs_f, -1))).sum(-1).sum().item())
            n_tot += zs_f.shape[0]
            del zs, zs_f, zt, lpt, pt
        del lws, wh
        return kl_sum / n_tot

    best_val_kl = eval_val_kl(cur_i8)
    print(f"=== Surgical Stage 2.8 Armijo Discrete QAT ===", flush=True)
    print(f"  Round 00 | exact disjoint val KL = {best_val_kl:.6f}", flush=True)

    rounds = 12
    grad_batches = 6
    p_grid = (0.00005, 0.00015, 0.0005, 0.0015)
    accepted_rounds = 0
    total_flips_applied = 0

    for rd in range(1, rounds + 1):
        tr = time.time()
        lws, wh = build_w_tensors(cur_i8, req_grad=True)
        for gb in range(grad_batches):
            chunk = [train_seqs[rng.randrange(len(train_seqs))] for _ in range(4)]
            inp = torch.tensor(chunk, dtype=torch.long, device=dev)
            use_s8 = (gb % 4) != 3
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

        flip_info: Dict[str, Tuple[torch.Tensor, torch.Tensor]] = {}
        for L in range(NUM_LAYERS):
            for nm in LAYER_MAT_NAMES:
                k = f"{L}.{nm}"
                g = lws[L][nm].grad.detach().cpu()
                w = cur_i8[k]
                sd = -torch.sign(g).to(torch.int8)
                valid = ((w + sd) >= -127) & ((w + sd) <= 127) & (sd != 0)
                gn = torch.where(valid, g.abs() * eff_s_map[k][:, None], torch.zeros_like(g))
                flip_info[k] = (sd, gn)
        g_h = wh.grad.detach().cpu()
        w_h = cur_i8["lm_head"]
        sd_h = -torch.sign(g_h).to(torch.int8)
        val_h = ((w_h + sd_h) >= -127) & ((w_h + sd_h) <= 127) & (sd_h != 0)
        flip_info["lm_head"] = (sd_h, torch.where(val_h, g_h.abs() * eff_s_map["lm_head"][:, None], torch.zeros_like(g_h)))
        del lws, wh
        empty_cache(dev)

        best_cand = None
        best_cand_kl = best_val_kl
        best_p = 0.0
        best_flips = 0
        for p_try in p_grid:
            cand_i8, n_flips = select_and_apply_flips(cur_i8, flip_info, p_frac=p_try, row_cap_mult=3.0)
            c_kl = eval_val_kl(cand_i8)
            if c_kl < best_cand_kl - 1e-6:
                best_cand_kl = c_kl
                best_cand = cand_i8
                best_p = p_try
                best_flips = n_flips

        if best_cand is not None:
            delta = best_cand_kl - best_val_kl
            best_val_kl = best_cand_kl
            cur_i8 = best_cand
            accepted_rounds += 1
            total_flips_applied += best_flips
            print(f"  Round {rd:02d}/{rounds} | ACCEPT p={best_p:.5f} flips={best_flips:,} | val_KL={best_val_kl:.6f} (delta={delta:+.6f}) ({time.time()-tr:.1f}s)", flush=True)
        else:
            print(f"  Round {rd:02d}/{rounds} | REJECT (no drop across p_grid) ({time.time()-tr:.1f}s)", flush=True)

    del teacher
    empty_cache(dev)

    out_bundle = dict(bundle)
    out_bundle["weights"] = {k: (cur_i8[k].contiguous().cpu(), bundle["weights"][k][1].contiguous().cpu()) for k in cur_i8}
    out_bundle["discrete_qat_rounds_accepted"] = accepted_rounds
    out_bundle["discrete_qat_total_flips"] = total_flips_applied
    out_bundle["discrete_qat_final_val_kl"] = round(best_val_kl, 6)
    torch.save(out_bundle, final_bundle_path)

    # Stage 3: Full Disk-Reload Verification + Parity Gate + BF16 Ceiling + 4-Prompt Free-Gen
    print("\n=== STAGE 3: Final Disk-Reloaded [OFFLINE-SIM] Hardware-Exact Parity Gate ===", flush=True)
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
    bf16_ref = eval_native_bf16_ceiling(parity_cache, dev, st_path=st_path)

    # Also compute deterministic tool/needle/code subset (matching camera11 regime) & margin>=0.10 non-tie top1!
    det_ids = {"agent_ss_01", "agent_ss_06", "agent_ms_01", "agent_ms_04", "agent_cd_01", "agent_cd_03", "long_4k_tool", "long_4k_needle"}
    det_ag = det_tot = nt_ag = nt_tot = 0
    with torch.no_grad():
        for c in parity_cache:
            ids = c["prompt_ids"] + c["gen_ids"][:-1]
            gids = c["gen_ids"]
            ls8 = student.forward_real_split_seq(ids, prefill_w, wc_disk, use_s8_kv=True, logits_from=len(c["prompt_ids"]) - 1)
            preds = ls8.argmax(-1).cpu().tolist()
            top2 = c["ref_logits_f16"].float().topk(2, dim=-1).values
            margins = (top2[:, 0] - top2[:, 1]).tolist()
            for p_i, g_i, m_i in zip(preds, gids, margins):
                if c["id"] in det_ids:
                    det_tot += 1
                    det_ag += int(p_i == g_i)
                if m_i >= 0.10:
                    nt_tot += 1
                    nt_ag += int(p_i == g_i)

    freegen_sanity = run_freegen_4prompt_sanity(student, prefill_w, wc_disk, tok, dev, st_path=st_path, eval_dir=args.eval_dir)
    bundle_sha = hashlib.sha256(final_bundle_path.read_bytes()).hexdigest()
    mem = get_mem_stats()
    pa_stats = reloaded.get("phase_a_stats", {})
    peak_drv = max(float(pa_stats.get("peak_drv_gb", 0.0)), mem["drv_gb"])
    max_swap = max(float(pa_stats.get("max_swap_mb", 0.0)), mem["swap_mb"])

    report = {
        "pipeline_version": "V3.1-MSE-KV-Eq+RealSplit-QAT+GPTQ-QEP+SurgicalDiscreteQAT",
        "model_fp32_source": str(model_dir),
        "bundle_path": str(final_bundle_path),
        "bundle_sha256": bundle_sha,
        "bundle_size_bytes": final_bundle_path.stat().st_size,
        "best_head_tag": reloaded.get("best_head_tag", "?"),
        "phase_a_tag": reloaded.get("phase_a_tag", "?"),
        "phase_a_stats": pa_stats,
        "phase_b_wall_sec": reloaded.get("phase_b_wall_sec"),
        "discrete_qat_rounds_accepted": accepted_rounds,
        "discrete_qat_total_flips": total_flips_applied,
        "discrete_qat_final_val_kl": round(best_val_kl, 6),
        "discrete_wall_sec": round(time.time() - t_all, 1),
        "peak_drv_gb": round(peak_drv, 2),
        "max_swap_mb": round(max_swap, 2),
        "reconstruction_max_abs_diff": max_err,
        "kv_eq_med_rel_err": {"k": round(k_err, 5), "v": round(v_err, 5)},
        "alpha_k": list(alpha_k),
        "alpha_v": list(alpha_v),
        "offline_sim_parity": {
            "Native-S8": rs8_final,
            "FP16-KV": r16_final,
            "Native-BF16-Unquantized-Ceiling": bf16_ref,
            "deterministic_tool_and_needle_subset": {
                "cases": len(det_ids),
                "agree": det_ag,
                "total": det_tot,
                "top1_pct": round(100.0 * det_ag / det_tot, 3),
            },
            "non_tie_margin_ge_0.10": {
                "agree": nt_ag,
                "total": nt_tot,
                "top1_pct": round(100.0 * nt_ag / nt_tot, 3),
            },
        },
        "freegen_4prompt_sanity": freegen_sanity,
    }
    parity_report_path.write_text(json.dumps(report, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")

    print("\n=== STAGE-3A V3.1 FINAL [OFFLINE-SIM] PARITY SCORECARD ===", flush=True)
    print(f"Bundle SHA-256 : {bundle_sha}", flush=True)
    print(f"Native-S8  All24: {rs8_final['top1_pct']:.3f}% ({rs8_final['forced_agree']}/{rs8_final['forced_total']}) | mean_KL={rs8_final['mean_kl']:.6f} | mean_cos={rs8_final['mean_cos']:.6f} | ppl_d={rs8_final['ppl_delta']:+.5f}", flush=True)
    print(f"FP16-KV    All24: {r16_final['top1_pct']:.3f}% ({r16_final['forced_agree']}/{r16_final['forced_total']}) | mean_KL={r16_final['mean_kl']:.6f} | mean_cos={r16_final['mean_cos']:.6f} | ppl_d={r16_final['ppl_delta']:+.5f}", flush=True)
    print(f"UnquantBF16 Ceil: {bf16_ref['top1_pct']:.3f}% ({bf16_ref['forced_agree']}/{bf16_ref['forced_total']}) | mean_KL={bf16_ref['mean_kl']:.6f} | mean_cos={bf16_ref['mean_cos']:.6f}", flush=True)
    print(f"Tool+Needle Det : {100.0*det_ag/det_tot:.3f}% ({det_ag}/{det_tot}) | Non-Tie (m>=0.10): {100.0*nt_ag/nt_tot:.3f}% ({nt_ag}/{nt_tot})", flush=True)
    for dom, d in rs8_final["per_domain"].items():
        print(f"  [S8 {dom:10s}] top1={d['top1_pct']:.3f}% ({d['agree']}/{d['total']}) exact={d['exact_cases']}/{d['cases']} kl={d['mean_kl']:.6f} cos={d['mean_cos']:.6f} ppl_d={d['ppl_delta']:+.5f}", flush=True)


if __name__ == "__main__":
    main()
