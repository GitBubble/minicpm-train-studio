#!/usr/bin/env python3
"""100% Hardware-Exact SS928V100 (DPICO V100/V101) Differentiable Student, FP32 Teacher,
Equalization, Real-Split GPTQ-QEP, and Parity Evaluator for OrangePi-AIfly-1B.

Adapted from proven LiteLM-M v5b Hardware-Exact Real-Split KL-QAT + Phase-B GPTQ-QEP pipeline.
Portable CUDA/MPS/CPU Stage-3A QAT engine.
"""
from __future__ import annotations

import json
import math
import subprocess
import time
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from safetensors import safe_open

import os
import sys

KIT_ROOT = Path(__file__).resolve().parent.parent
LIB_DIR = KIT_ROOT / "lib"
if str(LIB_DIR) not in sys.path:
    sys.path.insert(0, str(LIB_DIR))

from device_utils import empty_cache, get_mem_stats, resolve_device, sync_device  # noqa: E402

ROOT = KIT_ROOT
CKPT_DIR = Path(os.environ.get("AIFLY_MODEL_DIR", str(KIT_ROOT / "checkpoints/orangepi_aifly_1b_v2_sft_bf16")))
ST_PATH = CKPT_DIR / "model.safetensors"
TOK_PATH = CKPT_DIR / "tokenizer.json"
QAT_DIR = KIT_ROOT / "qat"
HW_SPEC_PATH = QAT_DIR / "decode_hw_spec_full.json"
CORPUS_JSONL = QAT_DIR / "qat_corpus_v21.jsonl"

NUM_LAYERS = 24
HIDDEN_SIZE = 1536
NUM_Q_HEADS = 16
NUM_KV_HEADS = 2
HEAD_DIM = 128
KV_REPEAT = NUM_Q_HEADS // NUM_KV_HEADS
INTERMEDIATE_SIZE = 4608
VOCAB_SIZE = 130560
ROPE_THETA = 5000000.0
RMS_EPS = 1e-6
R_HEAD = 256.0 / 52.25
EOS_TOKEN_IDS = (1, 130073)
LAYER_MAT_NAMES = ("q_proj", "k_proj", "v_proj", "o_proj", "gate", "up", "down")




def get_layer_ratios(hw_layer: dict, ak: float, av: float) -> Dict[str, float]:
    r = hw_layer["ratios"]
    return {
        "q_proj": r["q_proj"] / ak,
        "k_proj": r["k_proj"] * ak,
        "v_proj": r["v_proj"] * av,
        "o_proj": r["o_proj"] / av,
        "gate": r["gate"],
        "up": r["up"],
        "down": r["down"],
    }


def unit_rms(x: torch.Tensor, eps: float = RMS_EPS) -> torch.Tensor:
    return x * torch.rsqrt(x.pow(2).mean(dim=-1, keepdim=True) + eps)


def rotate_half(x: torch.Tensor) -> torch.Tensor:
    d = x.shape[-1] // 2
    return torch.cat((-x[..., d:], x[..., :d]), dim=-1)


def build_rope(
    max_len: int = 8192,
    head_dim: int = HEAD_DIM,
    theta: float = ROPE_THETA,
    device: torch.device | str = "cpu",
) -> Tuple[torch.Tensor, torch.Tensor]:
    inv_freq = 1.0 / (theta ** (torch.arange(0, head_dim, 2, dtype=torch.float32, device=device) / head_dim))
    pos = torch.arange(max_len, dtype=torch.float32, device=device)
    freqs = torch.outer(pos, inv_freq)
    emb = torch.cat([freqs, freqs], dim=-1)
    return emb.cos()[None, None, :, :], emb.sin()[None, None, :, :]


def _compute_req_f16_and_eff_s(W_det: torch.Tensor, ratio: float) -> Tuple[torch.Tensor, torch.Tensor]:
    row_max = W_det.abs().amax(dim=1).clamp_min(1e-12)
    req_f16 = (row_max / 127.0 * ratio).clamp_min(6e-8).to(torch.float16)
    for _ in range(2):
        eff_s = req_f16.float() / ratio
        need_bump = (row_max / eff_s) > 127.49
        bits = req_f16.view(torch.int16)
        bumped = (bits + 1).clamp_max(0x7BFF).view(torch.float16)
        req_f16 = torch.where(need_bump, bumped, req_f16)
    eff_s = req_f16.float() / ratio
    return req_f16, eff_s


def quantize_w8_hwexact_ste(W: torch.Tensor, ratio: float) -> torch.Tensor:
    with torch.no_grad():
        _, eff_s = _compute_req_f16_and_eff_s(W.detach(), ratio)
        W_i8 = torch.clamp(torch.round(W.detach() / eff_s[:, None]), -127.0, 127.0)
        W_q = W_i8 * eff_s[:, None]
    if not W.requires_grad:
        return W_q
    return (W - W.detach()) + W_q


@torch.no_grad()
def export_w8_hwexact(W: torch.Tensor, ratio: float) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    W_cpu = W.detach().float().cpu()
    req_f16, eff_s = _compute_req_f16_and_eff_s(W_cpu, ratio)
    W_i8 = torch.clamp(torch.round(W_cpu / eff_s[:, None]), -127.0, 127.0).to(torch.int8)
    W_q = W_i8.float() * eff_s[:, None]
    return W_i8, req_f16, W_q


def fake_s16_ste(
    x: torch.Tensor,
    scale: float,
    lim: float = 16384.0,
    skip_pos0: bool = False,
) -> torch.Tensor:
    with torch.no_grad():
        xd = x.detach()
        q = torch.clamp(torch.round(xd * scale), -lim, lim) / scale
        if skip_pos0:
            m0 = (torch.arange(xd.shape[1], device=xd.device) == 0).view(1, -1, 1)
            q = torch.where(m0, xd, q)
    if not x.requires_grad:
        return q
    return (x - x.detach()) + q


def fake_s8_ste(x: torch.Tensor, scale: float, lim: float = 127.0) -> torch.Tensor:
    with torch.no_grad():
        q = torch.clamp(torch.round(x.detach() * scale), -lim, lim) / scale
    if not x.requires_grad:
        return q
    return (x - x.detach()) + q


def clamp_ste(
    x: torch.Tensor,
    lo: float,
    hi: float,
    skip_pos0: bool = False,
    pos_dim: int = 1,
) -> torch.Tensor:
    with torch.no_grad():
        xd = x.detach()
        c = torch.clamp(xd, lo, hi)
        if skip_pos0:
            if pos_dim == 1:
                m0 = (torch.arange(xd.shape[1], device=xd.device) == 0).view(1, -1, 1)
                c = torch.where(m0, xd, c)
            elif pos_dim == 2:
                m0 = (torch.arange(xd.shape[2], device=xd.device) == 0).view(1, 1, -1, 1)
                c = torch.where(m0, xd, c)
            else:
                raise ValueError(f"Unsupported pos_dim={pos_dim}")
    if not x.requires_grad:
        return c
    return (x - x.detach()) + c


def fp16_ste(x: torch.Tensor) -> torch.Tensor:
    with torch.no_grad():
        q = x.detach().to(torch.float16).float()
    if not x.requires_grad:
        return q
    return (x - x.detach()) + q


def load_qat_corpus(path: Path = CORPUS_JSONL) -> List[dict]:
    records = []
    with path.open("r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                records.append(json.loads(line))
    return records


def build_calib_batches(
    records: List[dict],
    batch_size: int = 8,
    counts: Optional[Dict[str, Tuple[int, int]]] = None,
) -> List[torch.Tensor]:
    """Build balanced fixed-length [B, T] calibration batches from qat_corpus.jsonl.

    Default yields 24 batches x B=8 = 192 sequences (~104,448 tokens) covering all 8 domains.
    """
    if counts is None:
        # bucket -> (num_seqs, target_len)
        counts = {
            "agent_aifly": (40, 768),
            "longctx": (24, 768),
            "code_aifly": (32, 512),
            "neg_trigger": (24, 512),
            "wiki_zh": (24, 512),
            "c4_en": (24, 512),
            "chat": (16, 256),
            "hw_manual": (8, 256),
        }
    by_len: Dict[int, List[List[int]]] = {}
    for bkt, (want, tlen) in counts.items():
        cands = [r["ids"][:tlen] for r in records if r["bucket"] == bkt and len(r["ids"]) >= tlen]
        if len(cands) < want:
            # Pad shorter sequences from the same bucket only if needed, or take available >= tlen
            extra = [
                r["ids"] + [1] * (tlen - len(r["ids"]))
                for r in records
                if r["bucket"] == bkt and 128 <= len(r["ids"]) < tlen
            ]
            cands.extend(extra)
        by_len.setdefault(tlen, []).extend(cands[:want])

    batches: List[torch.Tensor] = []
    for tlen in sorted(by_len.keys(), reverse=True):
        seqs = by_len[tlen]
        for i in range(0, len(seqs) - (len(seqs) % batch_size), batch_size):
            batches.append(torch.tensor(seqs[i : i + batch_size], dtype=torch.long))
    return batches


@torch.no_grad()
def calibrate_aifly_alphas(
    batches: List[torch.Tensor],
    hw_spec: List[dict],
    dev: torch.device,
    st_path: Path = ST_PATH,
) -> Tuple[List[float], List[float], List[dict]]:
    """Compute zero-clip per-layer alpha_k[0..23] and alpha_v[0..23] strictly on disjoint calib batches."""
    t0 = time.time()
    cos_r, sin_r = build_rope(2048, device=dev)
    k_max = [0.0] * NUM_LAYERS
    k_nop0_max = [0.0] * NUM_LAYERS
    v_max = [0.0] * NUM_LAYERS
    v_nop0_max = [0.0] * NUM_LAYERS

    with safe_open(str(st_path), framework="pt", device="cpu") as sf:
        emb = sf.get_tensor("model.embed_tokens.weight").float().to(torch.float16).float()
        h_list = [emb[b] for b in batches]
        del emb

        for L in range(NUM_LAYERS):
            p = f"model.layers.{L}"
            r0 = sf.get_tensor(f"{p}.input_layernorm.weight").float()
            r1 = sf.get_tensor(f"{p}.post_attention_layernorm.weight").float()
            wq = (sf.get_tensor(f"{p}.self_attn.q_proj.weight").float() * r0[None, :]).to(dev)
            wk = (sf.get_tensor(f"{p}.self_attn.k_proj.weight").float() * r0[None, :]).to(dev)
            wv = (sf.get_tensor(f"{p}.self_attn.v_proj.weight").float() * r0[None, :]).to(dev)
            wo = sf.get_tensor(f"{p}.self_attn.o_proj.weight").float().to(dev)
            wg = (sf.get_tensor(f"{p}.mlp.gate_proj.weight").float() * r1[None, :]).to(dev)
            wu = (sf.get_tensor(f"{p}.mlp.up_proj.weight").float() * r1[None, :]).to(dev)
            wd = sf.get_tensor(f"{p}.mlp.down_proj.weight").float().to(dev)

            for bi in range(len(h_list)):
                h = h_list[bi].to(dev)
                B, T, _ = h.shape
                cr, sr = cos_r[:, :, :T], sin_r[:, :, :T]
                u0 = unit_rms(h)
                q = F.linear(u0, wq).view(B, T, NUM_Q_HEADS, HEAD_DIM).transpose(1, 2).contiguous()
                k = F.linear(u0, wk).view(B, T, NUM_KV_HEADS, HEAD_DIM).transpose(1, 2).contiguous()
                v = F.linear(u0, wv).view(B, T, NUM_KV_HEADS, HEAD_DIM).transpose(1, 2).contiguous()
                q = q * cr + rotate_half(q) * sr
                k = k * cr + rotate_half(k) * sr

                k_max[L] = max(k_max[L], float(k.abs().max().item()))
                k_nop0_max[L] = max(k_nop0_max[L], float(k[:, :, 1:, :].abs().max().item()))
                v_max[L] = max(v_max[L], float(v.abs().max().item()))
                v_nop0_max[L] = max(v_nop0_max[L], float(v[:, :, 1:, :].abs().max().item()))

                att = F.scaled_dot_product_attention(
                    q, k.repeat_interleave(KV_REPEAT, 1), v.repeat_interleave(KV_REPEAT, 1), is_causal=True
                )
                h = h + F.linear(att.transpose(1, 2).contiguous().view(B, T, 2048), wo)
                u1 = unit_rms(h)
                h = h + F.linear(F.silu(F.linear(u1, wg)) * F.linear(u1, wu), wd)
                h_list[bi] = h.cpu()
            del wq, wk, wv, wo, wg, wu, wd
        empty_cache(dev)

    alpha_k: List[float] = []
    alpha_v: List[float] = []
    layer_stats: List[dict] = []
    for L in range(NUM_LAYERS):
        kmx = max(k_max[L], k_nop0_max[L])
        vmx = max(v_max[L], v_nop0_max[L])
        ks8 = float(hw_spec[L]["k_s8"])
        vs8 = float(hw_spec[L]["v_s8"])
        ak = round(float(np.clip((88.0 / max(kmx, 1e-3)) / ks8, 0.65, 1.20)), 4)
        # Keep alpha_v == 1.0 unless raw V*v_s8 exceeds safe ceiling (110/127)
        if vmx * vs8 > 110.0:
            av = round(float(np.clip((96.0 / max(vmx, 1e-3)) / vs8, 0.65, 1.0)), 4)
        else:
            av = 1.0
        alpha_k.append(ak)
        alpha_v.append(av)
        layer_stats.append({
            "L": L,
            "k_max": round(k_max[L], 4),
            "k_nop0_max": round(k_nop0_max[L], 4),
            "v_max": round(v_max[L], 4),
            "v_nop0_max": round(v_nop0_max[L], 4),
            "k_code_raw": round(kmx * ks8, 2),
            "k_code_scaled": round(kmx * ks8 * ak, 2),
            "v_code_raw": round(vmx * vs8, 2),
            "v_code_scaled": round(vmx * vs8 * av, 2),
            "alpha_k": ak,
            "alpha_v": av,
        })
    print(
        f"Calibrated OrangePi-AIfly-1B alphas in {time.time()-t0:.1f}s | "
        f"alpha_k={[round(x, 2) for x in alpha_k]} | "
        f"alpha_v={[round(x, 2) for x in alpha_v]}",
        flush=True,
    )
    return alpha_k, alpha_v, layer_stats


class AIflyFP32Teacher:
    """Frozen FP32 teacher (from orangepi_aifly_1b_final_bf16) using PyTorch 2.16 sdpa."""

    def __init__(self, st_path: Path = ST_PATH, device: str | torch.device = "auto", max_rope_len: int = 8192):
        self.device = torch.device(device)
        with safe_open(str(st_path), framework="pt", device="cpu") as f:
            self.embed = f.get_tensor("model.embed_tokens.weight").float().to(self.device)
            self.norm_w = f.get_tensor("model.norm.weight").float().to(self.device)
            self.lm_head = f.get_tensor("lm_head.weight").float().to(self.device)
            self.layers = []
            for L in range(NUM_LAYERS):
                p = f"model.layers.{L}"
                self.layers.append({
                    "rms0": f.get_tensor(f"{p}.input_layernorm.weight").float().to(self.device),
                    "q": f.get_tensor(f"{p}.self_attn.q_proj.weight").float().to(self.device),
                    "k": f.get_tensor(f"{p}.self_attn.k_proj.weight").float().to(self.device),
                    "v": f.get_tensor(f"{p}.self_attn.v_proj.weight").float().to(self.device),
                    "o": f.get_tensor(f"{p}.self_attn.o_proj.weight").float().to(self.device),
                    "rms1": f.get_tensor(f"{p}.post_attention_layernorm.weight").float().to(self.device),
                    "gate": f.get_tensor(f"{p}.mlp.gate_proj.weight").float().to(self.device),
                    "up": f.get_tensor(f"{p}.mlp.up_proj.weight").float().to(self.device),
                    "down": f.get_tensor(f"{p}.mlp.down_proj.weight").float().to(self.device),
                })
        self.cos, self.sin = build_rope(max_rope_len, device=self.device)

    @torch.no_grad()
    def forward_seq(
        self,
        input_ids: torch.Tensor,
        return_hiddens: Optional[Sequence[int]] = None,
        logits_from: int = 0,
    ) -> Tuple[torch.Tensor, Dict[int, torch.Tensor]]:
        B, T = input_ids.shape
        h = self.embed[input_ids]
        cos = self.cos[:, :, :T, :]
        sin = self.sin[:, :, :T, :]
        want_h = set(return_hiddens) if return_hiddens is not None else set()
        hiddens: Dict[int, torch.Tensor] = {}

        for L, lay in enumerate(self.layers):
            x0 = unit_rms(h) * lay["rms0"]
            q = F.linear(x0, lay["q"]).view(B, T, NUM_Q_HEADS, HEAD_DIM).transpose(1, 2)
            k = F.linear(x0, lay["k"]).view(B, T, NUM_KV_HEADS, HEAD_DIM).transpose(1, 2)
            v = F.linear(x0, lay["v"]).view(B, T, NUM_KV_HEADS, HEAD_DIM).transpose(1, 2)
            q = (q * cos) + (rotate_half(q) * sin)
            k = (k * cos) + (rotate_half(k) * sin)
            attn = F.scaled_dot_product_attention(
                q, k.repeat_interleave(KV_REPEAT, dim=1), v.repeat_interleave(KV_REPEAT, dim=1), is_causal=True
            )
            attn = attn.transpose(1, 2).contiguous().view(B, T, NUM_Q_HEADS * HEAD_DIM)
            h = h + F.linear(attn, lay["o"])

            x1 = unit_rms(h) * lay["rms1"]
            m = F.silu(F.linear(x1, lay["gate"])) * F.linear(x1, lay["up"])
            h = h + F.linear(m, lay["down"])
            if L in want_h:
                hiddens[L] = h

        logits = F.linear(unit_rms(h[:, logits_from:, :]) * self.norm_w, self.lm_head)
        return logits, hiddens

    @torch.no_grad()
    def forward_with_prefix_kv(
        self,
        ids: List[int],
        *,
        prefix_kv: Optional[List[Tuple[torch.Tensor, torch.Tensor]]] = None,
        return_kv: bool = False,
        logits_from: int = 0,
    ):
        p_len = prefix_kv[0][0].shape[2] if prefix_kv is not None else 0
        T = len(ids)
        idx = torch.tensor(ids, dtype=torch.long, device=self.device)[None]
        h = self.embed[idx]
        cos = self.cos[:, :, p_len : p_len + T, :]
        sin = self.sin[:, :, p_len : p_len + T, :]

        if T > 1:
            mask = torch.ones((T, p_len + T), dtype=torch.bool, device=self.device)
            mask[:, p_len:] = torch.tril(torch.ones((T, T), dtype=torch.bool, device=self.device))
            mask = mask[None, None]
        else:
            mask = None

        out_kv = [] if return_kv else None
        for L, lay in enumerate(self.layers):
            x0 = unit_rms(h) * lay["rms0"]
            q = F.linear(x0, lay["q"]).view(1, T, NUM_Q_HEADS, HEAD_DIM).transpose(1, 2)
            k = F.linear(x0, lay["k"]).view(1, T, NUM_KV_HEADS, HEAD_DIM).transpose(1, 2)
            v = F.linear(x0, lay["v"]).view(1, T, NUM_KV_HEADS, HEAD_DIM).transpose(1, 2)
            q = (q * cos) + (rotate_half(q) * sin)
            k = (k * cos) + (rotate_half(k) * sin)
            if prefix_kv is not None:
                pk, pv = prefix_kv[L]
                k_all = torch.cat([pk, k], dim=2)
                v_all = torch.cat([pv, v], dim=2)
            else:
                k_all, v_all = k, v
            if return_kv:
                out_kv.append((k_all, v_all))
            attn = F.scaled_dot_product_attention(
                q,
                k_all.repeat_interleave(KV_REPEAT, dim=1),
                v_all.repeat_interleave(KV_REPEAT, dim=1),
                attn_mask=mask,
                is_causal=False,
            )
            attn = attn.transpose(1, 2).contiguous().view(1, T, NUM_Q_HEADS * HEAD_DIM)
            h = h + F.linear(attn, lay["o"])

            x1 = unit_rms(h) * lay["rms1"]
            m = F.silu(F.linear(x1, lay["gate"])) * F.linear(x1, lay["up"])
            h = h + F.linear(m, lay["down"])

        if return_kv and logits_from >= T:
            return None, out_kv
        logits = F.linear(unit_rms(h[:, logits_from:, :]) * self.norm_w, self.lm_head)[0]
        return (logits, out_kv) if return_kv else logits

    @torch.no_grad()
    def generate_greedy(self, prompt_ids: List[int], max_new_tokens: int = 96) -> List[int]:
        logits, kv = self.forward_with_prefix_kv(
            prompt_ids, prefix_kv=None, return_kv=True, logits_from=len(prompt_ids) - 1
        )
        next_tok = int(logits[-1].argmax().item())
        gen = [next_tok]
        if next_tok in EOS_TOKEN_IDS:
            return gen
        for _ in range(max_new_tokens - 1):
            logits, kv = self.forward_with_prefix_kv([next_tok], prefix_kv=kv, return_kv=True, logits_from=0)
            next_tok = int(logits[-1].argmax().item())
            gen.append(next_tok)
            if next_tok in EOS_TOKEN_IDS:
                break
        return gen


class AIflyHWExactLayer(nn.Module):
    def __init__(
        self,
        layer_idx: int,
        hw_layer: dict,
        ak: float,
        av: float,
        wq: torch.Tensor,
        wk: torch.Tensor,
        wv: torch.Tensor,
        wo: torch.Tensor,
        wg: torch.Tensor,
        wu: torch.Tensor,
        wd: torch.Tensor,
    ):
        super().__init__()
        self.layer_idx = layer_idx
        self.hw = hw_layer
        self.ak = ak
        self.av = av
        self.ratios = get_layer_ratios(hw_layer, ak, av)

        self.q0_s = float(hw_layer["q0_s"])
        self.q1_s = float(hw_layer["q1_s"])
        self.silu_s = float(hw_layer["silu_s"])
        self.up_s = float(hw_layer["up_s"])
        self.mul_s = float(hw_layer["mul_s"])
        self.k_s8_eff = float(hw_layer["k_s8"]) * ak
        self.v_s8_eff = float(hw_layer["v_s8"]) * av
        self.q_rot_s_eff = float(hw_layer["q_rot_s"]) / ak
        self.rq_lo = float(hw_layer["rq_cl"][0]) / self.q_rot_s_eff
        self.rq_hi = float(hw_layer["rq_cl"][1]) / self.q_rot_s_eff
        self.qk_s_out = float(hw_layer["qk_s_out"])
        self.qk_cl_lo = float(hw_layer["qk_cl"][0])
        self.qk_cl_hi = float(hw_layer["qk_cl"][1])
        self.qk_lo = self.qk_cl_lo / self.qk_s_out
        self.qk_hi = self.qk_cl_hi / self.qk_s_out
        self.sc_s_out = float(hw_layer["sc_s_out"])
        self.sc_cl_lo = float(hw_layer["sc_cl"][0])
        self.sc_cl_hi = float(hw_layer["sc_cl"][1])
        self.sc_lo = self.sc_cl_lo / self.sc_s_out
        self.sc_hi = self.sc_cl_hi / self.sc_s_out
        self.pv_s_out = float(hw_layer["pv_s_out"])
        self.pv_lo = float(hw_layer["pv_cl"][0]) / self.pv_s_out
        self.pv_hi = float(hw_layer["pv_cl"][1]) / self.pv_s_out

        self.q_proj = nn.Parameter(wq)
        self.k_proj = nn.Parameter(wk)
        self.v_proj = nn.Parameter(wv)
        self.o_proj = nn.Parameter(wo)
        self.gate = nn.Parameter(wg)
        self.up = nn.Parameter(wu)
        self.down = nn.Parameter(wd)

    def _get_weights(self, prequantized: Optional[Dict[str, torch.Tensor]] = None):
        if prequantized is not None:
            return (
                prequantized["q_proj"],
                prequantized["k_proj"],
                prequantized["v_proj"],
                prequantized["o_proj"],
                prequantized["gate"],
                prequantized["up"],
                prequantized["down"],
            )
        return (
            quantize_w8_hwexact_ste(self.q_proj, self.ratios["q_proj"]),
            quantize_w8_hwexact_ste(self.k_proj, self.ratios["k_proj"]),
            quantize_w8_hwexact_ste(self.v_proj, self.ratios["v_proj"]),
            quantize_w8_hwexact_ste(self.o_proj, self.ratios["o_proj"]),
            quantize_w8_hwexact_ste(self.gate, self.ratios["gate"]),
            quantize_w8_hwexact_ste(self.up, self.ratios["up"]),
            quantize_w8_hwexact_ste(self.down, self.ratios["down"]),
        )

    def forward(
        self,
        h: torch.Tensor,
        cos: torch.Tensor,
        sin: torch.Tensor,
        causal_mask: Optional[torch.Tensor],
        *,
        use_s8_kv: bool,
        skip_pos0: bool,
        prefix_kv: Optional[Tuple[torch.Tensor, torch.Tensor]] = None,
        return_kv: bool = False,
        prequantized: Optional[Dict[str, torch.Tensor]] = None,
    ):
        B, T, _ = h.shape
        wq, wk, wv, wo, wg, wu, wd = self._get_weights(prequantized)

        u0 = fake_s16_ste(unit_rms(h), self.q0_s, lim=16384.0, skip_pos0=skip_pos0)

        q = F.linear(u0, wq).view(B, T, NUM_Q_HEADS, HEAD_DIM).transpose(1, 2)
        k = F.linear(u0, wk).view(B, T, NUM_KV_HEADS, HEAD_DIM).transpose(1, 2)
        v = F.linear(u0, wv).view(B, T, NUM_KV_HEADS, HEAD_DIM).transpose(1, 2)

        q = (q * cos) + (rotate_half(q) * sin)
        k = (k * cos) + (rotate_half(k) * sin)
        q = clamp_ste(q, self.rq_lo, self.rq_hi, skip_pos0=skip_pos0, pos_dim=2)

        if use_s8_kv:
            k = fake_s8_ste(k, self.k_s8_eff, lim=127.0)
            v = fake_s8_ste(v, self.v_s8_eff, lim=127.0)
        else:
            k = fp16_ste(k)
            v = fp16_ste(v)

        if prefix_kv is not None:
            pk, pv = prefix_kv
            k_all = torch.cat([pk, k], dim=2)
            v_all = torch.cat([pv, v], dim=2)
        else:
            k_all, v_all = k, v

        k_rep = k_all.repeat_interleave(KV_REPEAT, dim=1)
        v_rep = v_all.repeat_interleave(KV_REPEAT, dim=1)

        # Chunked attention when T > 1024 during eval (4K longctx!) to keep MPS memory tiny
        if (not torch.is_grad_enabled()) and T > 512:
            attn_chunks = []
            k_rep_t = k_rep.transpose(-2, -1).contiguous()
            v_rep_c = v_rep.contiguous()
            K_total = k_all.shape[2]
            p_len = K_total - T
            chunk = 256
            for i in range(0, T, chunk):
                i2 = min(i + chunk, T)
                q_c = q[:, :, i:i2, :].contiguous()
                rqk = torch.matmul(q_c, k_rep_t)
                if skip_pos0 and i == 0:
                    rqk = clamp_ste(rqk, self.qk_lo, self.qk_hi, skip_pos0=True, pos_dim=2)
                    sc = clamp_ste(rqk / math.sqrt(HEAD_DIM), self.sc_lo, self.sc_hi, skip_pos0=True, pos_dim=2)
                else:
                    rqk = torch.clamp(rqk, self.qk_lo, self.qk_hi)
                    sc = torch.clamp(rqk / math.sqrt(HEAD_DIM), self.sc_lo, self.sc_hi)
                # Build chunk causal mask
                q_pos = torch.arange(p_len + i, p_len + i2, device=h.device)[:, None]
                k_pos = torch.arange(0, K_total, device=h.device)[None, :]
                cm_c = (k_pos <= q_pos)[None, None]
                pr = F.softmax(sc.masked_fill(~cm_c, -1e9), dim=-1)
                a_c = torch.matmul(pr, v_rep_c)
                attn_chunks.append(a_c)
            attn = torch.cat(attn_chunks, dim=2).transpose(1, 2).contiguous().view(B, T, NUM_Q_HEADS * HEAD_DIM)
        else:
            raw_qk = torch.matmul(q.contiguous(), k_rep.transpose(-2, -1).contiguous())
            raw_qk_clamped = clamp_ste(raw_qk, self.qk_lo, self.qk_hi, skip_pos0=skip_pos0, pos_dim=2)
            scores = raw_qk_clamped / math.sqrt(HEAD_DIM)
            scores_clamped = clamp_ste(scores, self.sc_lo, self.sc_hi, skip_pos0=skip_pos0, pos_dim=2)
            if causal_mask is not None:
                scores_masked = scores_clamped.masked_fill(~causal_mask, -1e9)
            else:
                scores_masked = scores_clamped
            probs = F.softmax(scores_masked, dim=-1)
            attn = torch.matmul(probs, v_rep.contiguous()).transpose(1, 2).contiguous().view(B, T, NUM_Q_HEADS * HEAD_DIM)

        attn = clamp_ste(attn, self.pv_lo, self.pv_hi, skip_pos0=skip_pos0, pos_dim=1)
        h = h + F.linear(attn, wo)

        u1 = fake_s16_ste(unit_rms(h), self.q1_s, lim=16384.0, skip_pos0=skip_pos0)
        g = F.linear(u1, wg)
        sl = fake_s16_ste(F.silu(g), self.silu_s, lim=16384.0, skip_pos0=skip_pos0)
        up = fake_s16_ste(F.linear(u1, wu), self.up_s, lim=16384.0, skip_pos0=skip_pos0)
        m = fake_s16_ste(sl * up, self.mul_s, lim=16384.0, skip_pos0=skip_pos0)
        h = h + F.linear(m, wd)

        return h, ((k_all, v_all) if return_kv else None)


class AIflyHWExactStudent(nn.Module):
    def __init__(
        self,
        hw_spec: List[dict],
        alpha_k: List[float],
        alpha_v: List[float],
        st_path: Path = ST_PATH,
        device: str | torch.device = "auto",
        max_rope_len: int = 8192,
    ):
        super().__init__()
        self.device_obj = resolve_device(device) if isinstance(device, str) else device
        self.hw_spec = hw_spec
        self.alpha_k = list(alpha_k)
        self.alpha_v = list(alpha_v)

        with safe_open(str(st_path), framework="pt", device="cpu") as f:
            emb = f.get_tensor("model.embed_tokens.weight").float().to(torch.float16)
            self.register_buffer("embed_f16", emb, persistent=False)
            norm_w = f.get_tensor("model.norm.weight").float()
            lm_head_folded = f.get_tensor("lm_head.weight").float() * norm_w[None, :]
            self.lm_head = nn.Parameter(lm_head_folded)

            layers = []
            for L in range(NUM_LAYERS):
                p = f"model.layers.{L}"
                r0 = f.get_tensor(f"{p}.input_layernorm.weight").float()
                r1 = f.get_tensor(f"{p}.post_attention_layernorm.weight").float()
                wq = f.get_tensor(f"{p}.self_attn.q_proj.weight").float() * r0[None, :]
                wk = f.get_tensor(f"{p}.self_attn.k_proj.weight").float() * r0[None, :]
                wv = f.get_tensor(f"{p}.self_attn.v_proj.weight").float() * r0[None, :]
                wo = f.get_tensor(f"{p}.self_attn.o_proj.weight").float()
                wg = f.get_tensor(f"{p}.mlp.gate_proj.weight").float() * r1[None, :]
                wu = f.get_tensor(f"{p}.mlp.up_proj.weight").float() * r1[None, :]
                wd = f.get_tensor(f"{p}.mlp.down_proj.weight").float()
                layers.append(AIflyHWExactLayer(L, hw_spec[L], alpha_k[L], alpha_v[L], wq, wk, wv, wo, wg, wu, wd))
            self.layers = nn.ModuleList(layers)

        cos, sin = build_rope(max_rope_len, device="cpu")
        self.register_buffer("cos_buf", cos, persistent=False)
        self.register_buffer("sin_buf", sin, persistent=False)
        self.to(self.device_obj)

    @torch.no_grad()
    def build_weight_cache_from_bundle(self, bundle: dict) -> Tuple[List[Dict[str, torch.Tensor]], torch.Tensor]:
        layer_ws = []
        for L, lay in enumerate(self.layers):
            d = {}
            for nm in LAYER_MAT_NAMES:
                wi8, rf16 = bundle["weights"][f"{L}.{nm}"]
                eff_s = rf16.float() / lay.ratios[nm]
                d[nm] = (wi8.float() * eff_s[:, None]).to(self.device_obj)
            layer_ws.append(d)
        wh_i8, req_h = bundle["weights"]["lm_head"]
        wh = (wh_i8.float() * (req_h.float() / R_HEAD)[:, None]).to(self.device_obj)
        return layer_ws, wh

    @torch.no_grad()
    def forward_with_prefix_kv(
        self,
        ids: List[int],
        *,
        use_s8_kv: bool,
        prefix_kv: Optional[List[Tuple[torch.Tensor, torch.Tensor]]] = None,
        return_kv: bool = False,
        logits_from: int = 0,
        weight_cache: Optional[Tuple[List[Dict[str, torch.Tensor]], torch.Tensor]] = None,
    ):
        p_len = prefix_kv[0][0].shape[2] if prefix_kv is not None else 0
        T = len(ids)
        idx = torch.tensor(ids, dtype=torch.long, device=self.device_obj)[None]
        h = self.embed_f16[idx].float()
        cos = self.cos_buf[:, :, p_len : p_len + T, :]
        sin = self.sin_buf[:, :, p_len : p_len + T, :]
        skip_pos0 = p_len == 0

        if T > 1 and T <= 512:
            cm = torch.ones((T, p_len + T), dtype=torch.bool, device=self.device_obj)
            cm[:, p_len:] = torch.tril(torch.ones((T, T), dtype=torch.bool, device=self.device_obj))
            cm = cm[None, None]
        else:
            cm = None

        out_kv = [] if return_kv else None
        for L, lay in enumerate(self.layers):
            pq = weight_cache[0][L] if weight_cache is not None else None
            pkv_l = prefix_kv[L] if prefix_kv is not None else None
            h, kv_l = lay(
                h, cos, sin, cm,
                use_s8_kv=use_s8_kv,
                skip_pos0=skip_pos0,
                prefix_kv=pkv_l,
                return_kv=return_kv,
                prequantized=pq,
            )
            if return_kv:
                out_kv.append(kv_l)

        if return_kv and logits_from >= T:
            return None, out_kv
        wh = weight_cache[1] if weight_cache is not None else quantize_w8_hwexact_ste(self.lm_head, R_HEAD)
        ue = fake_s16_ste(unit_rms(h[:, logits_from:, :]), 52.25, lim=16384.0, skip_pos0=False)
        logits = fake_s16_ste(F.linear(ue, wh), 256.0, lim=32767.0, skip_pos0=False)[0]
        return (logits, out_kv) if return_kv else logits

    @torch.no_grad()
    def forward_real_split_seq(
        self,
        ids: List[int],
        prefill_w: List[Dict[str, torch.Tensor]],
        decode_wc: Tuple[List[Dict[str, torch.Tensor]], torch.Tensor],
        *,
        use_s8_kv: bool,
        logits_from: int = 1,
        return_kv: bool = False,
    ):
        """Exact EulerPi-A / Orange Pi Ai Fly Real-Split forward:
        pos=0 through prefill_w (matching aifly_bos_pos0.bin), pos>=1 through decode_wc!
        """
        dev = self.device_obj
        # Step A: pos=0 through prefill_w -> initial KV cache (length 1)
        h0 = self.embed_f16[torch.tensor([ids[0]], dtype=torch.long, device=dev)[None]].float()
        cos0 = self.cos_buf[:, :, :1, :]
        sin0 = self.sin_buf[:, :, :1, :]
        kv0 = []
        for L, lay in enumerate(self.layers):
            h0, kv_l = lay(
                h0, cos0, sin0, None,
                use_s8_kv=use_s8_kv, skip_pos0=True,
                prefix_kv=None, return_kv=True,
                prequantized=prefill_w[L],
            )
            kv0.append(kv_l)
        # Step B: pos>=1 through decode_wc
        return self.forward_with_prefix_kv(
            ids[1:],
            use_s8_kv=use_s8_kv,
            prefix_kv=kv0,
            return_kv=return_kv,
            logits_from=max(0, logits_from - 1),
            weight_cache=decode_wc,
        )

    @torch.no_grad()
    def generate_greedy_real_split(
        self,
        prompt_ids: List[int],
        prefill_w: List[Dict[str, torch.Tensor]],
        decode_wc: Tuple[List[Dict[str, torch.Tensor]], torch.Tensor],
        *,
        use_s8_kv: bool = True,
        max_new_tokens: int = 128,
    ) -> List[int]:
        logits, kv = self.forward_real_split_seq(
            prompt_ids, prefill_w, decode_wc, use_s8_kv=use_s8_kv,
            logits_from=len(prompt_ids) - 1, return_kv=True,
        )
        next_tok = int(logits[-1].argmax().item())
        gen = [next_tok]
        if next_tok in EOS_TOKEN_IDS:
            return gen
        for _ in range(max_new_tokens - 1):
            logits, kv = self.forward_with_prefix_kv(
                [next_tok], use_s8_kv=use_s8_kv, prefix_kv=kv, return_kv=True,
                logits_from=0, weight_cache=decode_wc,
            )
            next_tok = int(logits[-1].argmax().item())
            gen.append(next_tok)
            if next_tok in EOS_TOKEN_IDS:
                break
        return gen


def build_prefill_pos0_weights(
    kv_eq_k: torch.Tensor,
    kv_eq_v: torch.Tensor,
    dev: torch.device,
    st_path: Path = ST_PATH,
) -> List[Dict[str, torch.Tensor]]:
    layers = []
    with safe_open(str(st_path), framework="pt", device="cpu") as sf:
        for L in range(NUM_LAYERS):
            p = f"model.layers.{L}"
            r0 = sf.get_tensor(f"{p}.input_layernorm.weight").float()
            r1 = sf.get_tensor(f"{p}.post_attention_layernorm.weight").float()
            sk = kv_eq_k[L].float()
            sv = kv_eq_v[L].float()
            sk_q = sk.view(NUM_KV_HEADS, HEAD_DIM).repeat_interleave(KV_REPEAT, dim=0).reshape(2048)
            sv_o = sv.view(NUM_KV_HEADS, HEAD_DIM).repeat_interleave(KV_REPEAT, dim=0).reshape(2048)

            wq = (sf.get_tensor(f"{p}.self_attn.q_proj.weight").float() * r0[None, :]) / sk_q[:, None]
            wk = (sf.get_tensor(f"{p}.self_attn.k_proj.weight").float() * r0[None, :]) * sk[:, None]
            wv = (sf.get_tensor(f"{p}.self_attn.v_proj.weight").float() * r0[None, :]) * sv[:, None]
            wo = sf.get_tensor(f"{p}.self_attn.o_proj.weight").float() / sv_o[None, :]
            wg = sf.get_tensor(f"{p}.mlp.gate_proj.weight").float() * r1[None, :]
            wu = sf.get_tensor(f"{p}.mlp.up_proj.weight").float() * r1[None, :]
            wd = sf.get_tensor(f"{p}.mlp.down_proj.weight").float()
            layers.append({
                "q_proj": wq.to(dev),
                "k_proj": wk.to(dev),
                "v_proj": wv.to(dev),
                "o_proj": wo.to(dev),
                "gate": wg.to(dev),
                "up": wu.to(dev),
                "down": wd.to(dev),
            })
    return layers


@torch.no_grad()
def compute_disjoint_kv_equalization(
    batches: List[torch.Tensor],
    hw_spec: List[dict],
    alpha_k: List[float],
    alpha_v: List[float],
    dev: torch.device,
    *,
    st_path: Path = ST_PATH,
    kv_target: float = 100.0,
    k_cap: float = 8.0,
    v_cap: float = 6.0,
    v_sub_cap: float = 2.5,
) -> Tuple[List[torch.Tensor], List[torch.Tensor]]:
    t0 = time.time()
    cos_r, sin_r = build_rope(2048, device=dev)
    k_pair_max = [torch.zeros(NUM_KV_HEADS, HEAD_DIM // 2, device=dev) for _ in range(NUM_LAYERS)]
    q_pair_max = [torch.zeros(NUM_KV_HEADS, HEAD_DIM // 2, device=dev) for _ in range(NUM_LAYERS)]
    v_ch_max = [torch.zeros(NUM_KV_HEADS, HEAD_DIM, device=dev) for _ in range(NUM_LAYERS)]
    att_ch_max = [torch.zeros(NUM_KV_HEADS, HEAD_DIM, device=dev) for _ in range(NUM_LAYERS)]

    with safe_open(str(st_path), framework="pt", device="cpu") as sf:
        emb = sf.get_tensor("model.embed_tokens.weight").float().to(torch.float16).float()
        h_list = [emb[b] for b in batches]
        del emb
        for L in range(NUM_LAYERS):
            p = f"model.layers.{L}"
            r0 = sf.get_tensor(f"{p}.input_layernorm.weight").float()
            r1 = sf.get_tensor(f"{p}.post_attention_layernorm.weight").float()
            wq = (sf.get_tensor(f"{p}.self_attn.q_proj.weight").float() * r0[None, :]).to(dev)
            wk = (sf.get_tensor(f"{p}.self_attn.k_proj.weight").float() * r0[None, :]).to(dev)
            wv = (sf.get_tensor(f"{p}.self_attn.v_proj.weight").float() * r0[None, :]).to(dev)
            wo = sf.get_tensor(f"{p}.self_attn.o_proj.weight").float().to(dev)
            wg = (sf.get_tensor(f"{p}.mlp.gate_proj.weight").float() * r1[None, :]).to(dev)
            wu = (sf.get_tensor(f"{p}.mlp.up_proj.weight").float() * r1[None, :]).to(dev)
            wd = sf.get_tensor(f"{p}.mlp.down_proj.weight").float().to(dev)

            for bi in range(len(h_list)):
                h = h_list[bi].to(dev)
                B, T, _ = h.shape
                cr, sr = cos_r[:, :, :T], sin_r[:, :, :T]
                u0 = unit_rms(h)
                q = F.linear(u0, wq).view(B, T, NUM_Q_HEADS, HEAD_DIM).transpose(1, 2).contiguous()
                k = F.linear(u0, wk).view(B, T, NUM_KV_HEADS, HEAD_DIM).transpose(1, 2).contiguous()
                v = F.linear(u0, wv).view(B, T, NUM_KV_HEADS, HEAD_DIM).transpose(1, 2).contiguous()
                q = q * cr + rotate_half(q) * sr
                k = k * cr + rotate_half(k) * sr

                kp = torch.maximum(k[:, :, :, :64].abs(), k[:, :, :, 64:].abs()).amax(dim=(0, 2))
                k_pair_max[L] = torch.maximum(k_pair_max[L], kp)
                qv = q[:, :, 1:, :].view(B, NUM_KV_HEADS, KV_REPEAT, T - 1, HEAD_DIM)
                qp = torch.maximum(qv[:, :, :, :, :64].abs(), qv[:, :, :, :, 64:].abs()).amax(dim=(0, 2, 3))
                q_pair_max[L] = torch.maximum(q_pair_max[L], qp)
                vp = v.abs().amax(dim=(0, 2))
                v_ch_max[L] = torch.maximum(v_ch_max[L], vp)

                att = F.scaled_dot_product_attention(
                    q, k.repeat_interleave(KV_REPEAT, 1), v.repeat_interleave(KV_REPEAT, 1), is_causal=True
                )
                av = att[:, :, 1:, :].view(B, NUM_KV_HEADS, KV_REPEAT, T - 1, HEAD_DIM).abs().amax(dim=(0, 2, 3))
                att_ch_max[L] = torch.maximum(att_ch_max[L], av)
                h = h + F.linear(att.transpose(1, 2).contiguous().view(B, T, 2048), wo)
                u1 = unit_rms(h)
                h = h + F.linear(F.silu(F.linear(u1, wg)) * F.linear(u1, wu), wd)
                h_list[bi] = h.cpu()
            del wq, wk, wv, wo, wg, wu, wd
        empty_cache(dev)

    sk_list: List[torch.Tensor] = []
    sv_list: List[torch.Tensor] = []
    for L in range(NUM_LAYERS):
        hw = hw_spec[L]
        ak, av = alpha_k[L], alpha_v[L]
        ratios = get_layer_ratios(hw, ak, av)
        k_s8_eff = float(hw["k_s8"]) * ak
        v_s8_eff = float(hw["v_s8"]) * av
        q_rot_s_eff = float(hw["q_rot_s"]) / ak
        pv_s_out = float(hw["pv_s_out"])

        sk_pair = (kv_target / (k_pair_max[L].clamp_min(1e-4) * k_s8_eff)).clamp(0.85, k_cap)
        sk_min_q = (q_pair_max[L] * q_rot_s_eff / 3000.0).clamp_min(0.85)
        sk_pair = torch.maximum(sk_pair, sk_min_q).clamp_max(k_cap)
        sk_list.append(torch.cat([sk_pair, sk_pair], dim=-1).cpu())

        vc = v_sub_cap if ratios["o_proj"] < 0.01 else v_cap
        sv_from_v = kv_target / (v_ch_max[L].clamp_min(1e-4) * v_s8_eff)
        sv_from_pv = 3000.0 / (att_ch_max[L].clamp_min(1e-4) * pv_s_out)
        sv_list.append(torch.minimum(sv_from_v, sv_from_pv).clamp(0.85, vc).cpu())

    k_med_b = float(np.mean([float((k_pair_max[L] * hw_spec[L]["k_s8"] * alpha_k[L]).median()) for L in range(NUM_LAYERS)]))
    v_med_b = float(np.mean([float((v_ch_max[L] * hw_spec[L]["v_s8"] * alpha_v[L]).median()) for L in range(NUM_LAYERS)]))
    k_med_a = float(np.mean([float((k_pair_max[L].cpu() * sk_list[L][:, :64] * hw_spec[L]["k_s8"] * alpha_k[L]).median()) for L in range(NUM_LAYERS)]))
    v_med_a = float(np.mean([float((v_ch_max[L].cpu() * sv_list[L] * hw_spec[L]["v_s8"] * alpha_v[L]).median()) for L in range(NUM_LAYERS)]))
    print(
        f"Computed disjoint RoPE-invariant KV eq in {time.time()-t0:.1f}s | "
        f"K median max-code: {k_med_b:.1f} -> {k_med_a:.1f}/127 | "
        f"V median max-code: {v_med_b:.1f} -> {v_med_a:.1f}/127",
        flush=True,
    )
    return sk_list, sv_list


@torch.no_grad()
def compute_mse_optimal_kv_equalization(
    batches: List[torch.Tensor],
    hw_spec: List[dict],
    alpha_k: List[float],
    alpha_v: List[float],
    dev: torch.device,
    *,
    st_path: Path = ST_PATH,
    k_cap: float = 12.0,
    v_cap: float = 8.0,
    v_sub_cap: float = 3.5,
    rq_safe: float = 3000.0,
    pv_safe: float = 2600.0,
    p0_weight: float = 10.0,
) -> Tuple[List[torch.Tensor], List[torch.Tensor]]:
    """Compute per-channel MSE-optimal RoPE-invariant (sk, sv) strictly on disjoint calib batches."""
    t0 = time.time()
    cos_r, sin_r = build_rope(2048, device=dev)
    s_grid = torch.tensor(np.geomspace(0.85, max(k_cap, v_cap), 40).astype(np.float32), device=dev)
    sk_list: List[torch.Tensor] = []
    sv_list: List[torch.Tensor] = []

    with safe_open(str(st_path), framework="pt", device="cpu") as sf:
        emb = sf.get_tensor("model.embed_tokens.weight").float().to(torch.float16).float()
        h_list = [emb[b] for b in batches]
        del emb

        for L in range(NUM_LAYERS):
            hw = hw_spec[L]
            ak, av = alpha_k[L], alpha_v[L]
            ratios = get_layer_ratios(hw, ak, av)
            k_s8 = float(hw["k_s8"]) * ak
            v_s8 = float(hw["v_s8"]) * av
            q_rot_s = float(hw["q_rot_s"]) / ak
            pv_s = float(hw["pv_s_out"])

            p = f"model.layers.{L}"
            r0 = sf.get_tensor(f"{p}.input_layernorm.weight").float()
            r1 = sf.get_tensor(f"{p}.post_attention_layernorm.weight").float()
            wq = (sf.get_tensor(f"{p}.self_attn.q_proj.weight").float() * r0[None, :]).to(dev)
            wk = (sf.get_tensor(f"{p}.self_attn.k_proj.weight").float() * r0[None, :]).to(dev)
            wv = (sf.get_tensor(f"{p}.self_attn.v_proj.weight").float() * r0[None, :]).to(dev)
            wo = sf.get_tensor(f"{p}.self_attn.o_proj.weight").float().to(dev)
            wg = (sf.get_tensor(f"{p}.mlp.gate_proj.weight").float() * r1[None, :]).to(dev)
            wu = (sf.get_tensor(f"{p}.mlp.up_proj.weight").float() * r1[None, :]).to(dev)
            wd = sf.get_tensor(f"{p}.mlp.down_proj.weight").float().to(dev)

            k_err = torch.zeros(len(s_grid), NUM_KV_HEADS, HEAD_DIM // 2, device=dev)
            v_err = torch.zeros(len(s_grid), NUM_KV_HEADS, HEAD_DIM, device=dev)
            q_max_p1 = torch.zeros(NUM_KV_HEADS, HEAD_DIM // 2, device=dev)
            att_max_p1 = torch.zeros(NUM_KV_HEADS, HEAD_DIM, device=dev)

            for bi in range(len(h_list)):
                h = h_list[bi].to(dev)
                B, T, _ = h.shape
                cr, sr = cos_r[:, :, :T], sin_r[:, :, :T]
                u0 = unit_rms(h)
                q = F.linear(u0, wq).view(B, T, NUM_Q_HEADS, HEAD_DIM).transpose(1, 2).contiguous()
                k = F.linear(u0, wk).view(B, T, NUM_KV_HEADS, HEAD_DIM).transpose(1, 2).contiguous()
                v = F.linear(u0, wv).view(B, T, NUM_KV_HEADS, HEAD_DIM).transpose(1, 2).contiguous()
                q = q * cr + rotate_half(q) * sr
                k = k * cr + rotate_half(k) * sr

                qv = q[:, :, 1:, :].view(B, NUM_KV_HEADS, KV_REPEAT, T - 1, HEAD_DIM)
                q_max_p1 = torch.maximum(
                    q_max_p1,
                    torch.maximum(qv[:, :, :, :, :64].abs(), qv[:, :, :, :, 64:].abs()).amax(dim=(0, 2, 3)),
                )
                k_p0, k_p1 = k[:, :, 0:1, :], k[:, :, 1::4, :]
                v_p0, v_p1 = v[:, :, 0:1, :], v[:, :, 1::4, :]

                for gi, s in enumerate(s_grid):
                    sv_f = float(s.item())
                    sc_k = sv_f * k_s8
                    sc_v = sv_f * v_s8
                    dk0 = torch.clamp(torch.round(k_p0 * sc_k), -127.0, 127.0) / sc_k - k_p0
                    dk1 = torch.clamp(torch.round(k_p1 * sc_k), -127.0, 127.0) / sc_k - k_p1
                    k_err[gi] += p0_weight * (dk0[..., :64].pow(2) + dk0[..., 64:].pow(2)).sum(dim=(0, 2)) + (dk1[..., :64].pow(2) + dk1[..., 64:].pow(2)).sum(dim=(0, 2))
                    dv0 = torch.clamp(torch.round(v_p0 * sc_v), -127.0, 127.0) / sc_v - v_p0
                    dv1 = torch.clamp(torch.round(v_p1 * sc_v), -127.0, 127.0) / sc_v - v_p1
                    v_err[gi] += p0_weight * dv0.pow(2).sum(dim=(0, 2)) + dv1.pow(2).sum(dim=(0, 2))

                att = F.scaled_dot_product_attention(
                    q, k.repeat_interleave(KV_REPEAT, 1), v.repeat_interleave(KV_REPEAT, 1), is_causal=True
                )
                att_max_p1 = torch.maximum(
                    att_max_p1,
                    att[:, :, 1:, :].view(B, NUM_KV_HEADS, KV_REPEAT, T - 1, HEAD_DIM).abs().amax(dim=(0, 2, 3)),
                )
                h = h + F.linear(att.transpose(1, 2).contiguous().view(B, T, 2048), wo)
                u1 = unit_rms(h)
                h = h + F.linear(F.silu(F.linear(u1, wg)) * F.linear(u1, wu), wd)
                h_list[bi] = h.cpu()
            del wq, wk, wv, wo, wg, wu, wd

            sk_opt = s_grid[k_err.argmin(dim=0)].clamp(0.85, k_cap)
            sk_min_q = (q_max_p1 * q_rot_s / rq_safe).clamp_min(0.85)
            sk_opt = torch.maximum(sk_opt, sk_min_q).clamp_max(k_cap)
            sk_list.append(torch.cat([sk_opt, sk_opt], dim=-1).cpu())

            vc = v_sub_cap if ratios["o_proj"] < 0.01 else v_cap
            sv_from_pv = pv_safe / (att_max_p1.clamp_min(1e-4) * pv_s)
            sv_opt = torch.minimum(s_grid[v_err.argmin(dim=0)], sv_from_pv).clamp(0.85, vc)
            sv_list.append(sv_opt.cpu())

        empty_cache(dev)

    print(
        f"Computed disjoint MSE-optimal RoPE-invariant KV eq in {time.time()-t0:.1f}s | "
        f"k_med={float(torch.stack(sk_list).median()):.2f} v_med={float(torch.stack(sv_list).median()):.2f}",
        flush=True,
    )
    return sk_list, sv_list


@torch.no_grad()
def compute_subnormal_safe_swiglu_equalization(
    batches: List[torch.Tensor],
    hw_spec: List[dict],
    alpha_k: List[float],
    alpha_v: List[float],
    dev: torch.device,
    *,
    st_path: Path = ST_PATH,
    s16_target: float = 4500.0,
    req_dn_floor: float = 1.8e-5,
    max_cap: float = 8.0,
    deep_sub_cap: float = 1.35,
    min_scale: float = 0.5,
) -> List[torch.Tensor]:
    t0 = time.time()
    cos_r, sin_r = build_rope(2048, device=dev)
    sm_list: List[torch.Tensor] = []

    with safe_open(str(st_path), framework="pt", device="cpu") as sf:
        emb = sf.get_tensor("model.embed_tokens.weight").float().to(torch.float16).float()
        h_list = [emb[b] for b in batches]
        del emb

        for L in range(NUM_LAYERS):
            hw = hw_spec[L]
            ratios = get_layer_ratios(hw, alpha_k[L], alpha_v[L])
            up_s, mul_s = float(hw["up_s"]), float(hw["mul_s"])

            p = f"model.layers.{L}"
            r0 = sf.get_tensor(f"{p}.input_layernorm.weight").float()
            r1 = sf.get_tensor(f"{p}.post_attention_layernorm.weight").float()
            wq = (sf.get_tensor(f"{p}.self_attn.q_proj.weight").float() * r0[None, :]).to(dev)
            wk = (sf.get_tensor(f"{p}.self_attn.k_proj.weight").float() * r0[None, :]).to(dev)
            wv = (sf.get_tensor(f"{p}.self_attn.v_proj.weight").float() * r0[None, :]).to(dev)
            wo = sf.get_tensor(f"{p}.self_attn.o_proj.weight").float().to(dev)
            wg = (sf.get_tensor(f"{p}.mlp.gate_proj.weight").float() * r1[None, :]).to(dev)
            wu = (sf.get_tensor(f"{p}.mlp.up_proj.weight").float() * r1[None, :]).to(dev)
            wd = sf.get_tensor(f"{p}.mlp.down_proj.weight").float().to(dev)

            up_max = torch.zeros(4608, device=dev)
            mul_max = torch.zeros(4608, device=dev)
            for bi in range(len(h_list)):
                h = h_list[bi].to(dev)
                B, T, _ = h.shape
                cr, sr = cos_r[:, :, :T], sin_r[:, :, :T]
                u0 = unit_rms(h)
                q = F.linear(u0, wq).view(B, T, NUM_Q_HEADS, HEAD_DIM).transpose(1, 2)
                k = F.linear(u0, wk).view(B, T, NUM_KV_HEADS, HEAD_DIM).transpose(1, 2)
                v = F.linear(u0, wv).view(B, T, NUM_KV_HEADS, HEAD_DIM).transpose(1, 2)
                q = q * cr + rotate_half(q) * sr
                k = k * cr + rotate_half(k) * sr
                att = F.scaled_dot_product_attention(
                    q, k.repeat_interleave(KV_REPEAT, 1), v.repeat_interleave(KV_REPEAT, 1), is_causal=True
                )
                h = h + F.linear(att.transpose(1, 2).contiguous().view(B, T, 2048), wo)
                u1 = unit_rms(h)
                sl = F.silu(F.linear(u1, wg))
                up = F.linear(u1, wu)
                m = sl * up
                up_max = torch.maximum(up_max, up[:, 1:].abs().amax(dim=(0, 1)))
                mul_max = torch.maximum(mul_max, m[:, 1:].abs().amax(dim=(0, 1)))
                h = h + F.linear(m, wd)
                h_list[bi] = h.cpu()

            rd0, _ = _compute_req_f16_and_eff_s(wd, ratios["down"])
            p10_rd = float(torch.quantile(rd0.float(), 0.10).item())
            if p10_rd < req_dn_floor:
                layer_cap = deep_sub_cap
            else:
                layer_cap = float(np.clip(p10_rd / req_dn_floor, deep_sub_cap, max_cap))

            s_up = s16_target / (up_max.clamp_min(1e-4) * up_s)
            s_mul = s16_target / (mul_max.clamp_min(1e-4) * mul_s)
            wu_rmax = wu.abs().amax(dim=1).clamp_min(1e-6)
            s_wu_max = 1000.0 / (wu_rmax / 127.0 * ratios["up"])
            sm = torch.minimum(torch.minimum(s_up, s_mul), s_wu_max).clamp(min_scale, layer_cap)
            sm_list.append(sm.cpu())
            del wq, wk, wv, wo, wg, wu, wd

    empty_cache(dev)
    med_all = float(np.median([float(x.median()) for x in sm_list]))
    print(
        f"Computed disjoint subnormal-safe SwiGLU eq in {time.time()-t0:.1f}s | "
        f"median s_m={med_all:.2f} | L00={float(sm_list[0].median()):.2f} L01={float(sm_list[1].median()):.2f} "
        f"L22={float(sm_list[22].median()):.2f} L23={float(sm_list[23].median()):.2f}",
        flush=True,
    )
    return sm_list


def qep_adjust_weight(
    W: torch.Tensor,
    H: torch.Tensor,
    H_qd: torch.Tensor,
    alpha: float = 0.45,
    percdamp: float = 0.05,
) -> torch.Tensor:
    if alpha <= 0.0:
        return W.clone()
    H_np = H.detach().double().cpu().numpy()
    H_np = 0.5 * (H_np + H_np.T)
    damp = percdamp * float(np.mean(np.diag(H_np)))
    if damp <= 0.0:
        damp = 1e-6
    H_np[np.diag_indices_from(H_np)] += damp
    H_qd_np = H_qd.detach().double().cpu().numpy()
    X_np = np.linalg.solve(H_np, H_qd_np)
    delta_W = (W.detach().double().cpu().numpy() @ X_np.T).astype(np.float32)
    return W + alpha * torch.from_numpy(delta_W)


def qep_output_match(
    W_qat: torch.Tensor,
    H_q: torch.Tensor,
    G_err: torch.Tensor,
    alpha: float = 0.45,
    percdamp: float = 0.05,
) -> torch.Tensor:
    if alpha <= 0.0:
        return W_qat.clone()
    H_np = H_q.detach().double().cpu().numpy()
    H_np = 0.5 * (H_np + H_np.T)
    damp = percdamp * float(np.mean(np.diag(H_np)))
    if damp <= 0.0:
        damp = 1e-6
    H_np[np.diag_indices_from(H_np)] += damp
    G_np = G_err.detach().double().cpu().numpy()
    delta_WT = np.linalg.solve(H_np, G_np)
    return W_qat + alpha * torch.from_numpy(delta_WT.T.astype(np.float32))


def qep_head_output_match(
    W_qat: torch.Tensor,
    W_orig: torch.Tensor,
    H_qq: torch.Tensor,
    H_qr: torch.Tensor,
    alpha: float = 0.45,
    percdamp: float = 0.05,
) -> torch.Tensor:
    if alpha <= 0.0:
        return W_qat.clone()
    H_np = H_qq.detach().double().cpu().numpy()
    H_np = 0.5 * (H_np + H_np.T)
    damp = percdamp * float(np.mean(np.diag(H_np)))
    if damp <= 0.0:
        damp = 1e-6
    H_reg = H_np.copy()
    H_reg[np.diag_indices_from(H_reg)] += damp
    M_cross = np.linalg.solve(H_reg, H_qr.detach().double().cpu().numpy())
    M_self = np.linalg.solve(H_reg, H_np)
    delta_W = (
        W_orig.detach().double().cpu().numpy() @ M_cross.T
        - W_qat.detach().double().cpu().numpy() @ M_self.T
    ).astype(np.float32)
    return W_qat + alpha * torch.from_numpy(delta_W)


@torch.no_grad()
def _find_mse_optimal_req_f16(
    W_cpu: torch.Tensor,
    h_diag: torch.Tensor,
    ratio: float,
) -> Tuple[torch.Tensor, torch.Tensor]:
    base_req, base_eff = _compute_req_f16_and_eff_s(W_cpu, ratio)
    row_max = W_cpu.abs().amax(dim=1).clamp_min(1e-12)
    h_w = h_diag.float().clamp_min(0.0)[None, :]

    cands: List[torch.Tensor] = [base_req]
    base_bits = base_req.view(torch.int16)
    for delta in (-4, -3, -2, -1, 1, 2):
        c_bits = (base_bits + delta).clamp(1, 0x7BFF)
        cands.append(c_bits.view(torch.float16))
    for frac in (0.99, 0.98, 0.97, 0.95, 0.93, 0.91, 0.88, 0.85, 0.82, 0.78, 0.74, 0.70):
        rf = (row_max * frac / 127.0 * ratio).clamp_min(6e-8).to(torch.float16)
        cands.append(rf)

    best_req = base_req.clone()
    q0 = torch.clamp(torch.round(W_cpu / base_eff[:, None]), -127.0, 127.0) * base_eff[:, None]
    best_err = ((W_cpu - q0).pow(2) * h_w).sum(dim=1)

    for rf in cands[1:]:
        es = rf.float() / ratio
        q = torch.clamp(torch.round(W_cpu / es[:, None]), -127.0, 127.0) * es[:, None]
        err = ((W_cpu - q).pow(2) * h_w).sum(dim=1)
        better = err < best_err
        best_err = torch.where(better, err, best_err)
        best_req = torch.where(better, rf, best_req)

    return best_req, best_req.float() / ratio


@torch.no_grad()
def gptq_quantize_int8_hwexact(
    W: torch.Tensor,
    H: torch.Tensor,
    ratio: float,
    *,
    percdamp: float = 0.005,
    blocksize: int = 128,
    actorder: bool = True,
    mse_scale: bool = True,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    W_cpu = W.detach().float().cpu()
    Cout, K = W_cpu.shape

    H_np = H.detach().double().cpu().numpy().copy()
    assert np.isfinite(H_np).all(), f"Non-finite Hessian! shape={H_np.shape}"
    H_np = 0.5 * (H_np + H_np.T)
    h_diag_t = torch.from_numpy(np.diag(H_np).copy()).float()
    if mse_scale:
        req_f16, eff_s_f32 = _find_mse_optimal_req_f16(W_cpu, h_diag_t, ratio)
    else:
        req_f16, eff_s_f32 = _compute_req_f16_and_eff_s(W_cpu, ratio)
    eff_s = eff_s_f32.double()

    dead = np.diag(H_np) <= 0
    H_np[dead, dead] = 1.0
    W_work = W_cpu.double()
    W_work[:, torch.from_numpy(dead)] = 0.0

    if actorder:
        perm_np = np.argsort(-np.diag(H_np))
        perm = torch.from_numpy(perm_np.copy())
        W_work = W_work[:, perm]
        H_np = H_np[np.ix_(perm_np, perm_np)]
        invperm = torch.argsort(perm)
    else:
        invperm = None

    damp = percdamp * float(np.mean(np.diag(H_np)))
    if damp <= 0.0:
        damp = 1e-6
    diag_idx = np.diag_indices_from(H_np)
    H_np[diag_idx] += damp

    Hinv_np = None
    for scale_try in (1.0, 2.0, 5.0, 10.0, 50.0):
        try:
            H_try = H_np.copy()
            if scale_try > 1.0:
                H_try[diag_idx] += (scale_try - 1.0) * damp
            H_inv_full = np.linalg.inv(H_try)
            H_inv_full = 0.5 * (H_inv_full + H_inv_full.T)
            Hinv_np = np.linalg.cholesky(H_inv_full).T.copy()
            break
        except np.linalg.LinAlgError:
            if scale_try == 50.0:
                raise
    Hinv = torch.from_numpy(Hinv_np)

    Q_i8 = torch.zeros((Cout, K), dtype=torch.int8)
    for i1 in range(0, K, blocksize):
        i2 = min(i1 + blocksize, K)
        count = i2 - i1
        W1 = W_work[:, i1:i2].clone()
        Q1 = torch.zeros((Cout, count), dtype=torch.int8)
        Err1 = torch.zeros((Cout, count), dtype=torch.float64)
        Hinv1 = Hinv[i1:i2, i1:i2]

        for j in range(count):
            w = W1[:, j]
            d = Hinv1[j, j]
            qi = torch.clamp(torch.round(w / eff_s), -127.0, 127.0)
            q = qi * eff_s
            Q1[:, j] = qi.to(torch.int8)
            err = (w - q) / d
            W1[:, j:] -= err[:, None] * Hinv1[j, j:][None, :]
            Err1[:, j] = err

        Q_i8[:, i1:i2] = Q1
        if i2 < K:
            W_work[:, i2:] -= Err1 @ Hinv[i1:i2, i2:]

    if invperm is not None:
        Q_i8 = Q_i8[:, invperm].contiguous()

    W_q = Q_i8.float() * eff_s_f32[:, None]
    return W_q, Q_i8, req_f16
