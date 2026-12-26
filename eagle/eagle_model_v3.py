#!/usr/bin/env python3
"""100% SS928V100 NPU-Native 1-Layer EAGLE-3 Drafter with Exact 3-Page Local-Window Attention
for OrangePi-AIfly-1B (ported cleanly from proven litelm_m_eagle_v2_longctx).

Exact 1:1 parameter & checkpoint schema match with `eagle_1layer_v1` / `eagle_layer_n1_s8_v3.py`:
  - 33,036,288 params: H=1536, I=4608, 16 Q heads, 2 KV heads, head_dim=128, rope_theta=5e6
  - Supports true global RoPE positions up to max_seq_len=16,384 (non-persistent buffers).
  - Exact 3-Page Local-Window Attention (PAGE_SLOTS = 1024):
      Query at global pos `q_pos` attends to key at `k_pos` iff:
          k_pos <= q_pos  AND  (k_pos < 1024  OR  k_pos >= max(0, (q_pos // 1024 - 1) * 1024))
  - Exact Windowed Parallel TTT (`forward_ttt_windowed`):
      Computes K^(0), V^(0) for context prefix CtxKeys(W) = Page 0 U PrevPage(s), and runs K=4
      parallel TTT on target window W = [w_start, w_end) with TRUE global RoPE positions —
      100% mathematically identical to full-16K 3-page windowed sequential KV-cache rollout!
"""
from __future__ import annotations

import json
import os
import time
import sys
from pathlib import Path
_KIT_ROOT = Path(__file__).resolve().parent.parent
_LIB_DIR = _KIT_ROOT / 'lib'
if str(_LIB_DIR) not in sys.path:
    sys.path.insert(0, str(_LIB_DIR))
from device_utils import resolve_device, autocast_bf16  # noqa: E402
from typing import Optional

import torch
import torch.nn as nn
import torch.nn.functional as F

AIFLY_CKPT_DIR = Path(os.environ.get("AIFLY_MODEL_DIR", str(_KIT_ROOT / "checkpoints/orangepi_aifly_1b_v2_sft_bf16")))
PAGE_SLOTS = 1024


def resolve_safetensors_path(model_dir: str | Path) -> Path:
    d = Path(model_dir)
    if d.is_file():
        return d
    for name in ("model.safetensors", "model-00000-of-00001.safetensors"):
        p = d / name
        if p.exists():
            return p
    raise FileNotFoundError(f"No model safetensors found in {d}")


def unit_rmsnorm(x: torch.Tensor, eps: float = 1e-6) -> torch.Tensor:
    xf = x.float()
    return (xf * torch.rsqrt(xf.pow(2).mean(dim=-1, keepdim=True) + eps)).to(x.dtype)


def rms_norm_w(x: torch.Tensor, weight: torch.Tensor, eps: float = 1e-6) -> torch.Tensor:
    return unit_rmsnorm(x, eps) * weight.to(x.dtype)


def rotate_half(x: torch.Tensor) -> torch.Tensor:
    d = x.shape[-1] // 2
    return torch.cat((-x[..., d:], x[..., :d]), dim=-1)


def apply_rope(
    q: torch.Tensor,
    k: torch.Tensor,
    cos: torch.Tensor,
    sin: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    return (q * cos) + (rotate_half(q) * sin), (k * cos) + (rotate_half(k) * sin)


def apply_rope_single(
    x: torch.Tensor,
    cos: torch.Tensor,
    sin: torch.Tensor,
) -> torch.Tensor:
    return (x * cos) + (rotate_half(x) * sin)


def fake_quant_s8_per_head(x: torch.Tensor, scales: torch.Tensor) -> torch.Tensor:
    """Exact SS928V100 per-head symmetric S8 KV quantization: x: [B, Hkv, S, D], scales: [Hkv]."""
    sc = scales.to(device=x.device, dtype=torch.float32).view(1, -1, 1, 1)
    q = torch.clamp(torch.round(x.float() / sc), -127.0, 127.0)
    return (q * sc).to(x.dtype)


def three_page_window_mask_from_pos(
    q_pos: torch.Tensor,
    k_pos: torch.Tensor,
    page_slots: int = PAGE_SLOTS,
) -> torch.Tensor:
    q = q_pos.view(-1, 1)
    k = k_pos.view(1, -1)
    q_page = torch.div(q, page_slots, rounding_mode="floor")
    min_recent = torch.clamp((q_page - 1) * page_slots, min=0)
    in_window = (k < page_slots) | (k >= min_recent)
    return (k <= q) & in_window


def compute_3page_ctx_indices(w_start: int, page_slots: int = PAGE_SLOTS) -> list[int]:
    if w_start <= 0:
        return []
    min_recent = max(0, (w_start // page_slots - 1) * page_slots)
    if min_recent <= page_slots:
        return list(range(0, w_start))
    return list(range(0, page_slots)) + list(range(min_recent, w_start))


def build_3page_ttt_attn_mask(
    q_pos: torch.Tensor,
    ctx_pos: torch.Tensor,
    step_k: int,
    page_slots: int = PAGE_SLOTS,
) -> torch.Tensor:
    L_tgt = q_pos.shape[0]
    device = q_pos.device
    q_col = q_pos.view(L_tgt, 1)
    q_page = torch.div(q_col, page_slots, rounding_mode="floor")
    min_recent = torch.clamp((q_page - 1) * page_slots, min=0)

    blocks: list[torch.Tensor] = []

    if ctx_pos.numel() > 0:
        c_row = ctx_pos.view(1, -1)
        c_in_win = (c_row < page_slots) | (c_row >= min_recent)
        c_causal = c_row <= (q_col - step_k)
        blocks.append(c_causal & c_in_win)

    rows = torch.arange(L_tgt, device=device).view(L_tgt, 1)
    cols = torch.arange(L_tgt, device=device).view(1, L_tgt)
    k_row = q_pos.view(1, L_tgt)
    k_in_win = (k_row < page_slots) | (k_row >= min_recent)
    blocks.append((cols <= (rows - step_k)) & k_in_win)

    for m in range(1, step_k + 1):
        blocks.append(cols == (rows - (step_k - m)))

    mask = torch.cat(blocks, dim=1)
    return mask.view(1, 1, L_tgt, -1)


def build_full_3page_ttt_attn_mask(
    seq_len: int,
    step_k: int,
    device: torch.device,
    page_slots: int = PAGE_SLOTS,
) -> torch.Tensor:
    q_pos = torch.arange(seq_len, device=device, dtype=torch.long)
    empty_ctx = torch.empty((0,), device=device, dtype=torch.long)
    return build_3page_ttt_attn_mask(q_pos, empty_ctx, step_k, page_slots=page_slots)


class Eagle1LayerDrafter(nn.Module):
    def __init__(
        self,
        hidden_size: int = 1536,
        inter_size: int = 4608,
        num_q_heads: int = 16,
        num_kv_heads: int = 2,
        head_dim: int = 128,
        rms_norm_eps: float = 1e-6,
        rope_theta: float = 5000000.0,
        max_seq_len: int = 16384,
        dropout: float = 0.0,
    ):
        super().__init__()
        self.hidden_size = hidden_size
        self.inter_size = inter_size
        self.num_q_heads = num_q_heads
        self.num_kv_heads = num_kv_heads
        self.head_dim = head_dim
        self.kv_groups = num_q_heads // num_kv_heads
        self.eps = rms_norm_eps
        self.rope_theta = rope_theta
        self.max_seq_len = max_seq_len

        # 1. Scale-Invariant Dual Linear Fusion (4.72M params)
        self.norm_h = nn.Parameter(torch.ones(hidden_size))
        self.norm_e = nn.Parameter(torch.ones(hidden_size))
        self.fc_h = nn.Linear(hidden_size, hidden_size, bias=False)
        self.fc_e = nn.Linear(hidden_size, hidden_size, bias=False)
        self.drop = nn.Dropout(dropout) if dropout > 0.0 else nn.Identity()

        # 2. Exact MiniCPM5 1-Layer GQA(16/2, head_dim=128) Transformer Block (28.31M params)
        self.input_layernorm = nn.Parameter(torch.ones(hidden_size))
        self.q_proj = nn.Linear(hidden_size, num_q_heads * head_dim, bias=False)
        self.k_proj = nn.Linear(hidden_size, num_kv_heads * head_dim, bias=False)
        self.v_proj = nn.Linear(hidden_size, num_kv_heads * head_dim, bias=False)
        self.o_proj = nn.Linear(num_q_heads * head_dim, hidden_size, bias=False)

        self.post_attention_layernorm = nn.Parameter(torch.ones(hidden_size))
        self.gate_proj = nn.Linear(hidden_size, inter_size, bias=False)
        self.up_proj = nn.Linear(hidden_size, inter_size, bias=False)
        self.down_proj = nn.Linear(inter_size, hidden_size, bias=False)

        # Precompute RoPE buffers up to max_seq_len (16384), non-persistent
        inv_freq = 1.0 / (
            rope_theta ** (torch.arange(0, head_dim, 2, dtype=torch.float32) / head_dim)
        )
        pos = torch.arange(max_seq_len, dtype=torch.float32)
        freqs = torch.outer(pos, inv_freq)
        emb = torch.cat((freqs, freqs), dim=-1)
        self.register_buffer("cos_cache", emb.cos(), persistent=False)
        self.register_buffer("sin_cache", emb.sin(), persistent=False)

        self._init_fusion_weights()

    def _init_fusion_weights(self):
        nn.init.normal_(self.fc_h.weight, mean=0.0, std=0.025)
        nn.init.normal_(self.fc_e.weight, mean=0.0, std=0.025)
        nn.init.ones_(self.norm_h)
        nn.init.ones_(self.norm_e)

    def warm_start_from_target_layer23(self, model_dir: str | Path = AIFLY_CKPT_DIR) -> None:
        """Warm-start the 1-layer Transformer block from target model's Layer 23."""
        from safetensors import safe_open

        st_path = resolve_safetensors_path(model_dir)
        p = "model.layers.23"
        with safe_open(str(st_path), framework="pt", device="cpu") as f:
            self.input_layernorm.data.copy_(f.get_tensor(f"{p}.input_layernorm.weight").float())
            self.q_proj.weight.data.copy_(f.get_tensor(f"{p}.self_attn.q_proj.weight").float())
            self.k_proj.weight.data.copy_(f.get_tensor(f"{p}.self_attn.k_proj.weight").float())
            self.v_proj.weight.data.copy_(f.get_tensor(f"{p}.self_attn.v_proj.weight").float())
            self.o_proj.weight.data.copy_(f.get_tensor(f"{p}.self_attn.o_proj.weight").float())
            self.post_attention_layernorm.data.copy_(f.get_tensor(f"{p}.post_attention_layernorm.weight").float())
            self.gate_proj.weight.data.copy_(f.get_tensor(f"{p}.mlp.gate_proj.weight").float())
            self.up_proj.weight.data.copy_(f.get_tensor(f"{p}.mlp.up_proj.weight").float())
            self.down_proj.weight.data.copy_(f.get_tensor(f"{p}.mlp.down_proj.weight").float())
        self._init_fusion_weights()

    def warm_start_from_checkpoint(self, ckpt_path: str | Path) -> dict:
        ckpt = torch.load(str(ckpt_path), map_location="cpu", weights_only=False)
        sd = {k: v.float() for k, v in ckpt["state_dict"].items()}
        missing, unexpected = self.load_state_dict(sd, strict=True)
        assert not missing and not unexpected, f"Schema mismatch: missing={missing}, unexpected={unexpected}"
        return ckpt

    def fuse(self, h: torch.Tensor, e: torch.Tensor) -> torch.Tensor:
        h_n = unit_rmsnorm(h, self.eps) * self.norm_h.to(h.dtype)
        e_n = unit_rmsnorm(e, self.eps) * self.norm_e.to(e.dtype)
        return self.fc_h(self.drop(h_n)) + self.fc_e(self.drop(e_n))

    def _mlp_block(self, h_m: torch.Tensor) -> torch.Tensor:
        u2 = rms_norm_w(h_m, self.post_attention_layernorm, self.eps)
        mlp = self.down_proj(self.drop(F.silu(self.gate_proj(u2)) * self.up_proj(u2)))
        return h_m + mlp

    def _get_rope(self, pos_ids: torch.Tensor, dtype: torch.dtype) -> tuple[torch.Tensor, torch.Tensor]:
        cos = self.cos_cache[pos_ids].to(dtype)
        sin = self.sin_cache[pos_ids].to(dtype)
        if pos_ids.ndim == 1:
            cos = cos.view(1, 1, pos_ids.shape[0], self.head_dim)
            sin = sin.view(1, 1, pos_ids.shape[0], self.head_dim)
        else:
            cos = cos.unsqueeze(1)
            sin = sin.unsqueeze(1)
        return cos, sin

    def compute_kv_only(
        self,
        h: torch.Tensor,
        e: torch.Tensor,
        pos_ids: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        B, S, _ = h.shape
        x = self.fuse(h, e)
        u1 = rms_norm_w(x, self.input_layernorm, self.eps)
        k = self.k_proj(u1).view(B, S, self.num_kv_heads, self.head_dim).transpose(1, 2)
        v = self.v_proj(u1).view(B, S, self.num_kv_heads, self.head_dim).transpose(1, 2)
        cos_f, sin_f = self._get_rope(pos_ids, k.dtype)
        k = apply_rope_single(k, cos_f, sin_f)
        return k, v

    def forward_ttt_windowed(
        self,
        h_tgt: torch.Tensor,
        e_tgt: torch.Tensor,
        tgt_pos: torch.Tensor,
        h_ctx: Optional[torch.Tensor] = None,
        e_ctx: Optional[torch.Tensor] = None,
        ctx_pos: Optional[torch.Tensor] = None,
        k_steps: int = 4,
        masks_cache: Optional[list[torch.Tensor]] = None,
        ctx_valid_mask: Optional[torch.Tensor] = None,
        page_slots: int = PAGE_SLOTS,
    ) -> list[torch.Tensor]:
        B, L_tgt, _ = h_tgt.shape
        device = h_tgt.device

        has_ctx = h_ctx is not None and h_ctx.shape[1] > 0
        if has_ctx:
            assert e_ctx is not None and ctx_pos is not None
            k_ctx, v_ctx = self.compute_kv_only(h_ctx, e_ctx, ctx_pos)
            L_ctx = h_ctx.shape[1]
        else:
            k_ctx = None
            v_ctx = None
            L_ctx = 0
            ctx_pos = torch.empty((0,), device=device, dtype=torch.long)

        cos_f, sin_f = self._get_rope(tgt_pos, torch.float32)

        k_list: list[torch.Tensor] = []
        v_list: list[torch.Tensor] = []
        outputs: list[torch.Tensor] = []

        h_cur = h_tgt
        for step_k in range(k_steps):
            x = self.fuse(h_cur, e_tgt)
            u1 = rms_norm_w(x, self.input_layernorm, self.eps)
            q = self.q_proj(u1).view(B, L_tgt, self.num_q_heads, self.head_dim).transpose(1, 2)
            k = self.k_proj(u1).view(B, L_tgt, self.num_kv_heads, self.head_dim).transpose(1, 2)
            v = self.v_proj(u1).view(B, L_tgt, self.num_kv_heads, self.head_dim).transpose(1, 2)
            q, k = apply_rope(q, k, cos_f.to(q.dtype), sin_f.to(q.dtype))

            k_list.append(k)
            v_list.append(v)

            k_parts = ([k_ctx] if has_ctx else []) + k_list
            v_parts = ([v_ctx] if has_ctx else []) + v_list
            k_cat = torch.cat(k_parts, dim=2) if len(k_parts) > 1 else k_parts[0]
            v_cat = torch.cat(v_parts, dim=2) if len(v_parts) > 1 else v_parts[0]

            if masks_cache is not None and step_k < len(masks_cache):
                attn_mask = masks_cache[step_k]
            else:
                if tgt_pos.ndim == 1:
                    attn_mask = build_3page_ttt_attn_mask(
                        tgt_pos, ctx_pos, step_k, page_slots=page_slots
                    )
                else:
                    b_masks = []
                    for bi in range(B):
                        cp = ctx_pos[bi] if (has_ctx and ctx_pos.ndim == 2) else ctx_pos
                        m_bi = build_3page_ttt_attn_mask(
                            tgt_pos[bi], cp, step_k, page_slots=page_slots
                        )
                        b_masks.append(m_bi)
                    attn_mask = torch.cat(b_masks, dim=0)

            if ctx_valid_mask is not None and has_ctx:
                if attn_mask.shape[0] == 1 and B > 1:
                    attn_mask = attn_mask.expand(B, -1, -1, -1).clone()
                else:
                    attn_mask = attn_mask.clone()
                attn_mask[:, :, :, :L_ctx] = attn_mask[:, :, :, :L_ctx] & ctx_valid_mask.view(B, 1, 1, L_ctx)

            attn_out = F.scaled_dot_product_attention(
                q, k_cat, v_cat, attn_mask=attn_mask, is_causal=False, enable_gqa=True
            )
            attn_out = attn_out.transpose(1, 2).contiguous().view(B, L_tgt, self.num_q_heads * self.head_dim)
            h_m = x + self.o_proj(self.drop(attn_out))
            h_out = self._mlp_block(h_m)
            outputs.append(h_out)

            if step_k + 1 < k_steps:
                pad_zero = torch.zeros((B, 1, self.hidden_size), device=device, dtype=h_out.dtype)
                h_cur = torch.cat([pad_zero, h_out[:, :-1, :]], dim=1)

        return outputs

    def forward_ttt(
        self,
        h_seq: torch.Tensor,
        e_seq: torch.Tensor,
        k_steps: int = 4,
        masks_cache: Optional[list[torch.Tensor]] = None,
        page_slots: int = PAGE_SLOTS,
    ) -> list[torch.Tensor]:
        S = h_seq.shape[1]
        tgt_pos = torch.arange(S, device=h_seq.device, dtype=torch.long)
        return self.forward_ttt_windowed(
            h_seq, e_seq, tgt_pos, k_steps=k_steps, masks_cache=masks_cache, page_slots=page_slots
        )

    @torch.inference_mode()
    def forward_kv(
        self,
        h: torch.Tensor,
        e: torch.Tensor,
        pos_ids: torch.Tensor,
        k_cache: Optional[torch.Tensor] = None,
        v_cache: Optional[torch.Tensor] = None,
        cache_pos_ids: Optional[torch.Tensor] = None,
        attn_mask: Optional[torch.Tensor] = None,
        k_scales: Optional[torch.Tensor] = None,
        v_scales: Optional[torch.Tensor] = None,
        use_3page_window: bool = True,
        page_slots: int = PAGE_SLOTS,
        bucket_kv: bool = False,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        B, S_new, _ = h.shape
        device = h.device
        dtype = h.dtype
        cos, sin = self._get_rope(pos_ids, dtype)

        x = self.fuse(h, e)
        u1 = rms_norm_w(x, self.input_layernorm, self.eps)
        q = self.q_proj(u1).view(B, S_new, self.num_q_heads, self.head_dim).transpose(1, 2)
        k_new = self.k_proj(u1).view(B, S_new, self.num_kv_heads, self.head_dim).transpose(1, 2)
        v_new = self.v_proj(u1).view(B, S_new, self.num_kv_heads, self.head_dim).transpose(1, 2)
        q, k_new = apply_rope(q, k_new, cos, sin)

        if k_scales is not None:
            k_new = fake_quant_s8_per_head(k_new, k_scales)
        if v_scales is not None:
            v_new = fake_quant_s8_per_head(v_new, v_scales)

        if k_cache is not None and k_cache.shape[2] > 0:
            S_past = k_cache.shape[2]
            k_all = torch.cat([k_cache, k_new], dim=2)
            v_all = torch.cat([v_cache, v_new], dim=2)
        else:
            S_past = 0
            k_all = k_new
            v_all = v_new

        if attn_mask is None:
            if use_3page_window:
                if S_past > 0:
                    c_pos = torch.arange(S_past, device=device, dtype=torch.long) if cache_pos_ids is None else cache_pos_ids
                    all_k_pos = torch.cat([c_pos, pos_ids.reshape(-1)], dim=0)
                else:
                    all_k_pos = pos_ids.reshape(-1)
                q_pos_1d = pos_ids.reshape(-1)
                attn_mask = three_page_window_mask_from_pos(
                    q_pos_1d, all_k_pos, page_slots=page_slots
                ).view(1, 1, S_new, S_past + S_new)
            else:
                past_ok = torch.ones((S_new, S_past), dtype=torch.bool, device=device)
                new_causal = torch.tril(torch.ones((S_new, S_new), dtype=torch.bool, device=device))
                attn_mask = torch.cat([past_ok, new_causal], dim=1).view(1, 1, S_new, S_past + S_new)

        if bucket_kv:
            S_tot = k_all.shape[2]
            cap = 4224
            for bk in (256, 512, 1024, 2048, 3104, 4224):
                if S_tot <= bk:
                    cap = bk
                    break
            if S_tot < cap:
                pad_n = cap - S_tot
                k_all = F.pad(k_all, (0, 0, 0, pad_n))
                v_all = F.pad(v_all, (0, 0, 0, pad_n))
                attn_mask = F.pad(attn_mask, (0, pad_n), value=False)

        if S_new == 1:
            attn_out = F.scaled_dot_product_attention(
                q.view(B, self.num_kv_heads, self.kv_groups, self.head_dim),
                k_all, v_all, attn_mask=attn_mask, is_causal=False,
            ).reshape(B, 1, self.num_q_heads * self.head_dim)
        else:
            attn_out = F.scaled_dot_product_attention(
                q, k_all, v_all, attn_mask=attn_mask, is_causal=False, enable_gqa=True
            )
            attn_out = attn_out.transpose(1, 2).contiguous().view(B, S_new, self.num_q_heads * self.head_dim)
        h_m = x + self.o_proj(attn_out)
        h_out = self._mlp_block(h_m)
        return h_out, k_new, v_new


def slice_3page_active_kv(
    k_full: torch.Tensor,
    v_full: torch.Tensor,
    q_pos: int,
    page_slots: int = PAGE_SLOTS,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    S_past = k_full.shape[2]
    device = k_full.device
    min_recent = max(0, (q_pos // page_slots - 1) * page_slots)
    if min_recent <= page_slots or S_past <= page_slots:
        pos_ids = torch.arange(S_past, device=device, dtype=torch.long)
        return k_full, v_full, pos_ids
    k_act = torch.cat([k_full[:, :, :page_slots, :], k_full[:, :, min_recent:S_past, :]], dim=2)
    v_act = torch.cat([v_full[:, :, :page_slots, :], v_full[:, :, min_recent:S_past, :]], dim=2)
    pos_ids = torch.cat(
        [
            torch.arange(0, page_slots, device=device, dtype=torch.long),
            torch.arange(min_recent, S_past, device=device, dtype=torch.long),
        ],
        dim=0,
    )
    return k_act, v_act, pos_ids


def run_gate0_3page_equivalence_test(report_path: Optional[Path] = None) -> dict:
    """MANDATORY GATE-0 Unit Test: assert exact 3-Page TTT vs step-by-step hardware decode parity (< 1e-5)!"""
    torch.manual_seed(20261219)
    K = 4
    device = resolve_device("auto")
    print(f"=== GATE-0: 3-Page 16K TTT vs Step-by-Step Hardware Decode Parity (device={device}, torch={torch.__version__}) ===", flush=True)

    model = Eagle1LayerDrafter(max_seq_len=16384, dropout=0.0).to(device=device, dtype=torch.float32)
    model.eval()

    # Test A: Full T = 4,200 crossing Page 0 -> 1 -> 2 -> 3 -> 4 on MPS FP32
    t0 = time.time()
    S = 4200
    h_full = torch.randn(1, S, 1536, device=device, dtype=torch.float32) * 5.6
    e_full = torch.randn(1, S, 1536, device=device, dtype=torch.float32) * 0.03

    with torch.no_grad():
        all_pos = torch.arange(S, device=device, dtype=torch.long)
        k_real_all, v_real_all = model.compute_kv_only(h_full, e_full, all_pos)

        w_start, w_end = 4088, 4200
        ctx_idx = compute_3page_ctx_indices(w_start, PAGE_SLOTS)
        par_outs_a1 = model.forward_ttt_windowed(
            h_full[:, w_start:w_end, :],
            e_full[:, w_start:w_end, :],
            torch.arange(w_start, w_end, device=device, dtype=torch.long),
            h_ctx=h_full[:, ctx_idx, :],
            e_ctx=e_full[:, ctx_idx, :],
            ctx_pos=torch.tensor(ctx_idx, device=device, dtype=torch.long),
            k_steps=K,
        )

        w2_start, w2_end = 4096, 4200
        ctx2_idx = compute_3page_ctx_indices(w2_start, PAGE_SLOTS)
        assert len(ctx2_idx) == 2048
        par_outs_a2 = model.forward_ttt_windowed(
            h_full[:, w2_start:w2_end, :],
            e_full[:, w2_start:w2_end, :],
            torch.arange(w2_start, w2_end, device=device, dtype=torch.long),
            h_ctx=h_full[:, ctx2_idx, :],
            e_ctx=e_full[:, ctx2_idx, :],
            ctx_pos=torch.tensor(ctx2_idx, device=device, dtype=torch.long),
            k_steps=K,
        )

        test_anchors = [4092, 4093, 4094, 4095, 4096, 4097, 4098, 4150, 4195]
        max_diffs_a1 = [0.0] * K
        max_diffs_a2 = [0.0] * K
        max_diff_slice_vs_full = 0.0

        for p in test_anchors:
            k_cur = k_real_all[:, :, :p, :]
            v_cur = v_real_all[:, :, :p, :]
            c_pos = torch.arange(p, device=device, dtype=torch.long)
            k_act, v_act, act_pos = slice_3page_active_kv(k_cur, v_cur, p, PAGE_SLOTS)

            h_in_full = h_full[:, p : p + 1, :]
            h_in_act = h_full[:, p : p + 1, :]

            for step_k in range(K):
                pos_i = p + step_k
                e_in = e_full[:, pos_i : pos_i + 1, :]
                pos_t = torch.tensor([pos_i], device=device, dtype=torch.long)

                h_out_full, k_new_f, v_new_f = model.forward_kv(
                    h_in_full, e_in, pos_t, k_cur, v_cur, cache_pos_ids=c_pos, use_3page_window=True
                )
                k_cur = torch.cat([k_cur, k_new_f], dim=2)
                v_cur = torch.cat([v_cur, v_new_f], dim=2)
                c_pos = torch.cat([c_pos, pos_t], dim=0)

                if step_k > 0 and (pos_i // PAGE_SLOTS) > ((pos_i - 1) // PAGE_SLOTS):
                    min_r = max(0, (pos_i // PAGE_SLOTS - 1) * PAGE_SLOTS)
                    keep = (act_pos < PAGE_SLOTS) | (act_pos >= min_r)
                    k_act = k_act[:, :, keep, :]
                    v_act = v_act[:, :, keep, :]
                    act_pos = act_pos[keep]

                h_out_act, k_new_a, v_new_a = model.forward_kv(
                    h_in_act, e_in, pos_t, k_act, v_act, cache_pos_ids=act_pos, use_3page_window=True
                )
                k_act = torch.cat([k_act, k_new_a], dim=2)
                v_act = torch.cat([v_act, v_new_a], dim=2)
                act_pos = torch.cat([act_pos, pos_t], dim=0)

                max_diff_slice_vs_full = max(max_diff_slice_vs_full, float((h_out_full[0, 0] - h_out_act[0, 0]).abs().max().item()))
                max_diffs_a1[step_k] = max(max_diffs_a1[step_k], float((h_out_full[0, 0] - par_outs_a1[step_k][0, pos_i - w_start]).abs().max().item()))
                if p >= w2_start:
                    max_diffs_a2[step_k] = max(max_diffs_a2[step_k], float((h_out_full[0, 0] - par_outs_a2[step_k][0, pos_i - w2_start]).abs().max().item()))

                h_in_full = h_out_full
                h_in_act = h_out_act

    print(
        f"  [Test A1: MPS FP32 T=4200 boundary W=[4088..4200) vs Seq 3-Page KV] ({time.time()-t0:.2f}s)\n"
        f"    max_abs_diff: " + ", ".join(f"k={k}: {d:.2e}" for k, d in enumerate(max_diffs_a1)),
        flush=True,
    )
    print(
        f"  [Test A2: MPS FP32 T=4200 pure 3-page W=[4096..4200) (L_ctx=2048) vs Seq 3-Page KV]\n"
        f"    max_abs_diff: " + ", ".join(f"k={k}: {d:.2e}" for k, d in enumerate(max_diffs_a2)),
        flush=True,
    )
    print(
        f"  [Test A3: MPS FP32 Active <=3072 KV slice vs Full-4200 masked KV]\n"
        f"    max_abs_diff: {max_diff_slice_vs_full:.2e}",
        flush=True,
    )

    # Test B: Long-Context pos_offset = 8,192 (Page 9 [9216..10240), true global RoPE up to 10,240!)
    t1 = time.time()
    p0_pos = torch.arange(0, 1024, device=device, dtype=torch.long)
    p7_10_pos = torch.arange(7168, 10264, device=device, dtype=torch.long)
    all_b_pos = torch.cat([p0_pos, p7_10_pos], dim=0)
    h_b = torch.randn(1, all_b_pos.shape[0], 1536, device=device, dtype=torch.float32) * 5.6
    e_b = torch.randn(1, all_b_pos.shape[0], 1536, device=device, dtype=torch.float32) * 0.03
    pos_to_idx = {int(p.item()): i for i, p in enumerate(all_b_pos)}

    with torch.no_grad():
        k_real_b, v_real_b = model.compute_kv_only(h_b, e_b, all_b_pos)
        wb_start, wb_end = 9216, 10240
        ctx_b_global = compute_3page_ctx_indices(wb_start, PAGE_SLOTS)
        assert len(ctx_b_global) == 2048 and ctx_b_global[1024] == 8192
        ctx_b_idx = [pos_to_idx[g] for g in ctx_b_global]
        tgt_b_idx = [pos_to_idx[g] for g in range(wb_start, wb_end)]

        par_outs_b = model.forward_ttt_windowed(
            h_b[:, tgt_b_idx, :],
            e_b[:, tgt_b_idx, :],
            torch.arange(wb_start, wb_end, device=device, dtype=torch.long),
            h_ctx=h_b[:, ctx_b_idx, :],
            e_ctx=e_b[:, ctx_b_idx, :],
            ctx_pos=torch.tensor(ctx_b_global, device=device, dtype=torch.long),
            k_steps=K,
        )

        max_diffs_b = [0.0] * K
        for p in [9216, 9217, 9500, 9999, 10235]:
            prev_mask = all_b_pos < p
            k_cur = k_real_b[:, :, prev_mask, :]
            v_cur = v_real_b[:, :, prev_mask, :]
            c_pos = all_b_pos[prev_mask]
            h_in = h_b[:, pos_to_idx[p] : pos_to_idx[p] + 1, :]
            for step_k in range(K):
                pos_i = p + step_k
                e_in = e_b[:, pos_to_idx[pos_i] : pos_to_idx[pos_i] + 1, :]
                pos_t = torch.tensor([pos_i], device=device, dtype=torch.long)
                h_out, k_new, v_new = model.forward_kv(
                    h_in, e_in, pos_t, k_cur, v_cur, cache_pos_ids=c_pos, use_3page_window=True
                )
                k_cur = torch.cat([k_cur, k_new], dim=2)
                v_cur = torch.cat([v_cur, v_new], dim=2)
                c_pos = torch.cat([c_pos, pos_t], dim=0)
                max_diffs_b[step_k] = max(max_diffs_b[step_k], float((h_out[0, 0] - par_outs_b[step_k][0, pos_i - wb_start]).abs().max().item()))
                h_in = h_out

    print(
        f"  [Test B: MPS FP32 Page 9 [9216..10240) (L_ctx=2048, L_tgt=1024) vs Seq 3-Page KV] ({time.time()-t1:.2f}s)\n"
        f"    max_abs_diff: " + ", ".join(f"k={k}: {d:.2e}" for k, d in enumerate(max_diffs_b)),
        flush=True,
    )

    # Test C: CPU FP64 with OrangePi-AIfly-1B Layer-23 warm-started weights (mathematical 0.0 exactness!)
    t2 = time.time()
    m64 = Eagle1LayerDrafter(max_seq_len=16384, dropout=0.0)
    m64.warm_start_from_target_layer23(AIFLY_CKPT_DIR)
    m64 = m64.to(dtype=torch.float64).eval()
    h64 = torch.randn(1, 4200, 1536, dtype=torch.float64) * 1.55
    e64 = torch.randn(1, 4200, 1536, dtype=torch.float64) * 0.03
    with torch.no_grad():
        k64, v64 = m64.compute_kv_only(h64, e64, torch.arange(4200))
        cidx64 = compute_3page_ctx_indices(4088, PAGE_SLOTS)
        outs64 = m64.forward_ttt_windowed(
            h64[:, 4088:4200], e64[:, 4088:4200], torch.arange(4088, 4200),
            h64[:, cidx64], e64[:, cidx64], torch.tensor(cidx64), k_steps=K,
        )
        diffs64 = [0.0] * K
        for p in [4093, 4094, 4095, 4096, 4097, 4150]:
            kc, vc, cp = k64[:, :, :p], v64[:, :, :p], torch.arange(p)
            hi = h64[:, p : p + 1]
            for step_k in range(K):
                pi = p + step_k
                ho, kn, vn = m64.forward_kv(
                    hi, e64[:, pi : pi + 1], torch.tensor([pi]), kc, vc, cache_pos_ids=cp, use_3page_window=True
                )
                kc, vc, cp = torch.cat([kc, kn], 2), torch.cat([vc, vn], 2), torch.cat([cp, torch.tensor([pi])])
                diffs64[step_k] = max(diffs64[step_k], float((ho[0, 0] - outs64[step_k][0, pi - 4088]).abs().max().item()))
                hi = ho
    print(
        f"  [Test C: CPU FP64 AIfly-Layer23 weights T=4200 crossing 4096] ({time.time()-t2:.2f}s)\n"
        f"    max_abs_diff: " + ", ".join(f"k={k}: {d:.2e}" for k, d in enumerate(diffs64)),
        flush=True,
    )

    # Test D: Backward pass finite gradients on MPS for 3-Page Windowed TTT (L_ctx=2048, L_tgt=512, pos=9216..9728)
    t3 = time.time()
    model.train()
    model.zero_grad(set_to_none=True)
    h_c_ctx = torch.randn(1, 2048, 1536, device=device, dtype=torch.float32) * 5.6
    e_c_ctx = torch.randn(1, 2048, 1536, device=device, dtype=torch.float32) * 0.03
    h_c_tgt = torch.randn(1, 512, 1536, device=device, dtype=torch.float32) * 5.6
    e_c_tgt = torch.randn(1, 512, 1536, device=device, dtype=torch.float32) * 0.03
    c_pos_c = torch.cat([torch.arange(0, 1024, device=device), torch.arange(8192, 9216, device=device)])
    t_pos_c = torch.arange(9216, 9728, device=device)
    with torch.autocast(device_type=device.type, dtype=torch.bfloat16):
        outs_c = model.forward_ttt_windowed(
            h_c_tgt, e_c_tgt, t_pos_c, h_ctx=h_c_ctx, e_ctx=e_c_ctx, ctx_pos=c_pos_c, k_steps=K
        )
    loss = sum(o.float().pow(2).mean() for o in outs_c)
    loss.backward()
    grad_ok = all(p.grad is not None and torch.isfinite(p.grad).all().item() for p in model.parameters())
    assert grad_ok, "Non-finite or missing gradient in windowed 3-page TTT!"
    n_params = sum(p.numel() for p in model.parameters())
    assert n_params == 33036288, f"Expected 33036288 params, got {n_params}"

    max_mps_fp32 = max(max(max_diffs_a1), max(max_diffs_a2), max_diff_slice_vs_full, max(max_diffs_b))
    max_cpu_fp64 = max(diffs64)
    print(
        f"  [Test D: MPS BF16-autocast backward] ({time.time()-t3:.2f}s) -> PASS | params={n_params:,}\n"
        f"  OVERALL MAX DIFFS: MPS_FP32={max_mps_fp32:.3e} (< 1e-5? {max_mps_fp32 < 1e-5}) | "
        f"CPU_FP64={max_cpu_fp64:.3e} (< 1e-11? {max_cpu_fp64 < 1e-11})",
        flush=True,
    )
    assert max_mps_fp32 < 1e-5, f"GATE-0 MPS FP32 FAILED: {max_mps_fp32:.3e} >= 1e-5"
    assert max_cpu_fp64 < 1e-11, f"GATE-0 CPU FP64 FAILED: {max_cpu_fp64:.3e} >= 1e-11"
    print("=== GATE-0 ALL CHECKS PASSED (< 1e-5 on MPS FP32, < 1e-11 on CPU FP64)! ===", flush=True)

    res = {
        "pass": True,
        "torch_version": torch.__version__,
        "device": str(device),
        "params": n_params,
        "max_mps_fp32_diff": max_mps_fp32,
        "max_cpu_fp64_diff": max_cpu_fp64,
        "test_a1_boundary_4088_4200": max_diffs_a1,
        "test_a2_pure3page_4096_4200": max_diffs_a2,
        "test_a3_slice_vs_full": max_diff_slice_vs_full,
        "test_b_page9_9216_10240": max_diffs_b,
        "test_c_cpu_fp64_aifly_l23": diffs64,
        "test_d_mps_bf16_backward_pass": True,
    }
    if report_path is not None:
        report_path.parent.mkdir(parents=True, exist_ok=True)
        report_path.write_text(json.dumps(res, indent=2) + "\n", encoding="utf-8")
    return res


if __name__ == "__main__":
    run_gate0_3page_equivalence_test(
        Path(__file__).resolve().parent / "gate0_3page_ttt_report.json"
    )
