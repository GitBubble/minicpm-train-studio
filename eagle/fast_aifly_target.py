#!/usr/bin/env python3
"""Fast Native MPS BF16 Target Engine for OrangePi-AIfly-1B (`orangepi_aifly_1b_final_bf16`).

Supports:
  - Ultra-fast batched teacher-forced hidden extraction (`forward_batch_tf`)
  - Chunked long-context prefill (`LongCtxSession`, up to 16,384 tokens)
  - Fixed-bucket batched greedy rollout (`BatchedLongCtxSession`, ZERO MPSGraph leaks!)
  - Exact pre-final-norm Layer-23 hidden state capture `H` (FP16 CPU) + `X` + `VALID`.
"""
from __future__ import annotations

from pathlib import Path
from typing import Optional

import torch
import torch.nn.functional as F
from safetensors import safe_open
from tokenizers import Tokenizer

import os, sys
_KIT_ROOT = Path(__file__).resolve().parent.parent
if str(_KIT_ROOT / "lib") not in sys.path:
    sys.path.insert(0, str(_KIT_ROOT / "lib"))
from device_utils import resolve_device  # noqa: E402
AIFLY_CKPT_DIR = Path(os.environ.get("AIFLY_MODEL_DIR", str(_KIT_ROOT / "checkpoints/orangepi_aifly_1b_v2_sft_bf16")))
EOS_IDS = {1, 130073}


def rms_norm(x: torch.Tensor, weight: torch.Tensor, eps: float = 1e-6) -> torch.Tensor:
    xf = x.float()
    r = torch.rsqrt(xf.pow(2).mean(dim=-1, keepdim=True) + eps)
    return (xf * r).to(x.dtype) * weight.to(x.dtype)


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


def _bucket_up(n: int, step: int, cap_max: int) -> int:
    return min(cap_max, max(step, ((n + step - 1) // step) * step))


def _bucket_prefill_s(s: int) -> int:
    for b in (16, 32, 64, 128, 256, 512, 1024):
        if s <= b:
            return b
    return ((s + 255) // 256) * 256


class FastAIflyTarget:
    """Native MPS BF16/FP32 engine for OrangePi-AIfly-1B supporting up to 16,384 tokens."""

    def __init__(
        self,
        model_dir: str | Path = AIFLY_CKPT_DIR,
        device: str = "auto",
        dtype: torch.dtype = torch.bfloat16,
        max_seq_len: int = 16384,
    ):
        self.model_dir = Path(model_dir)
        self.device = resolve_device(device) if isinstance(device, str) else device
        self.dtype = dtype
        self.max_seq_len = max_seq_len
        self.num_layers = 24
        self.hidden_size = 1536
        self.inter_size = 4608
        self.num_q_heads = 16
        self.num_kv_heads = 2
        self.head_dim = 128
        self.kv_groups = self.num_q_heads // self.num_kv_heads
        self.eps = 1e-6
        self.rope_theta = 5000000.0
        self.vocab_size = 130560

        self.tokenizer = Tokenizer.from_file(str(self.model_dir / "tokenizer.json"))

        st_path = self.model_dir / "model.safetensors"
        if not st_path.exists():
            st_path = self.model_dir / "model-00000-of-00001.safetensors"
        tensors: dict[str, torch.Tensor] = {}
        with safe_open(str(st_path), framework="pt", device="cpu") as f:
            for k in f.keys():
                tensors[k] = f.get_tensor(k).to(device=self.device, dtype=self.dtype)

        self.embed_weight = tensors["model.embed_tokens.weight"]
        self.final_norm_weight = tensors["model.norm.weight"]
        self.lm_head_weight = tensors["lm_head.weight"]

        self.layers = []
        for i in range(self.num_layers):
            p = f"model.layers.{i}"
            self.layers.append(
                {
                    "in_norm": tensors[f"{p}.input_layernorm.weight"],
                    "q": tensors[f"{p}.self_attn.q_proj.weight"],
                    "k": tensors[f"{p}.self_attn.k_proj.weight"],
                    "v": tensors[f"{p}.self_attn.v_proj.weight"],
                    "o": tensors[f"{p}.self_attn.o_proj.weight"],
                    "post_norm": tensors[f"{p}.post_attention_layernorm.weight"],
                    "gate": tensors[f"{p}.mlp.gate_proj.weight"],
                    "up": tensors[f"{p}.mlp.up_proj.weight"],
                    "down": tensors[f"{p}.mlp.down_proj.weight"],
                }
            )

        inv_freq = 1.0 / (
            self.rope_theta
            ** (torch.arange(0, self.head_dim, 2, dtype=torch.float32) / self.head_dim)
        )
        pos = torch.arange(max_seq_len, dtype=torch.float32)
        freqs = torch.outer(pos, inv_freq)
        emb = torch.cat((freqs, freqs), dim=-1)
        self.cos_cache = emb.cos().to(device=self.device, dtype=self.dtype)
        self.sin_cache = emb.sin().to(device=self.device, dtype=self.dtype)

    def encode(self, text: str) -> list[int]:
        return self.tokenizer.encode(text, add_special_tokens=False).ids

    def decode(self, ids: list[int], skip_special_tokens: bool = True) -> str:
        return self.tokenizer.decode(ids, skip_special_tokens=skip_special_tokens)

    @torch.inference_mode()
    def hidden_to_logits(self, h: torch.Tensor) -> torch.Tensor:
        u = rms_norm(h, self.final_norm_weight, self.eps)
        return F.linear(u, self.lm_head_weight)

    @torch.inference_mode()
    def forward_batch_tf(self, tok_lists: list[list[int]]) -> list[torch.Tensor]:
        """Ultra-fast batched causal forward for short sequences (<= 1024). Returns list of [L_i, 1536] FP16 CPU."""
        B = len(tok_lists)
        lens = [len(t) for t in tok_lists]
        max_L = max(lens)
        cap = _bucket_prefill_s(max_L)

        inp = torch.zeros((B, cap), dtype=torch.long, device=self.device)
        for bi, t in enumerate(tok_lists):
            inp[bi, : len(t)] = torch.tensor(t, dtype=torch.long, device=self.device)

        x = F.embedding(inp, self.embed_weight)
        cos = self.cos_cache[:cap].view(1, 1, cap, self.head_dim)
        sin = self.sin_cache[:cap].view(1, 1, cap, self.head_dim)
        attn_mask = torch.tril(torch.ones((cap, cap), dtype=torch.bool, device=self.device)).view(1, 1, cap, cap)

        for layer in self.layers:
            xn = rms_norm(x, layer["in_norm"], self.eps)
            q = F.linear(xn, layer["q"]).view(B, cap, self.num_q_heads, self.head_dim).transpose(1, 2)
            k = F.linear(xn, layer["k"]).view(B, cap, self.num_kv_heads, self.head_dim).transpose(1, 2)
            v = F.linear(xn, layer["v"]).view(B, cap, self.num_kv_heads, self.head_dim).transpose(1, 2)
            q, k = apply_rope(q, k, cos, sin)
            attn_out = F.scaled_dot_product_attention(
                q, k, v, attn_mask=attn_mask, is_causal=False, enable_gqa=True
            )
            attn_out = attn_out.transpose(1, 2).contiguous().view(B, cap, self.num_q_heads * self.head_dim)
            x = x + F.linear(attn_out, layer["o"])

            xn2 = rms_norm(x, layer["post_norm"], self.eps)
            x = x + F.linear(
                F.silu(F.linear(xn2, layer["gate"])) * F.linear(xn2, layer["up"]),
                layer["down"],
            )

        x_cpu = x.to(torch.float16).cpu()
        return [x_cpu[bi, : lens[bi]].clone() for bi in range(B)]

    @torch.inference_mode()
    def forward_chunked(
        self,
        input_ids_1d: list[int],
        chunk_size: int = 1024,
        return_greedy_next: bool = False,
    ) -> tuple[torch.Tensor, Optional[list[int]]]:
        L = len(input_ids_1d)
        assert L <= self.max_seq_len, f"Seq len {L} > max_seq_len {self.max_seq_len}"
        sess = LongCtxSession(self, max_len=L + 4)
        sess.prefill_tokens(input_ids_1d, chunk_size=chunk_size)
        H = torch.cat(sess.h_chunks, dim=0)
        g_list = None
        if return_greedy_next:
            g_list = []
            for st in range(0, L, chunk_size):
                hc = H[st : st + chunk_size].to(device=self.device, dtype=self.dtype)
                g_list.extend(self.hidden_to_logits(hc).argmax(dim=-1).cpu().tolist())
        sess.clear()
        return H, g_list


class LongCtxSession:
    """Single-sequence KV-cache session for chunked long-context prefill + greedy decode."""

    def __init__(self, fm: FastAIflyTarget, max_len: int = 13312):
        self.fm = fm
        self.max_len = min(max_len, fm.max_seq_len)
        self.device = fm.device
        self.dtype = fm.dtype
        self.k_caches = [
            torch.empty((1, fm.num_kv_heads, self.max_len, fm.head_dim), dtype=self.dtype, device=self.device)
            for _ in range(fm.num_layers)
        ]
        self.v_caches = [
            torch.empty((1, fm.num_kv_heads, self.max_len, fm.head_dim), dtype=self.dtype, device=self.device)
            for _ in range(fm.num_layers)
        ]
        self.cur_len = 0
        self.token_ids: list[int] = []
        self.h_chunks: list[torch.Tensor] = []
        self.last_h: Optional[torch.Tensor] = None
        self.assistant_spans: list[tuple[int, int]] = []

    def clear(self):
        self.k_caches = []
        self.v_caches = []
        self.last_h = None

    @torch.inference_mode()
    def _step_block(self, tok_ids: list[int]) -> torch.Tensor:
        fm = self.fm
        S = len(tok_ids)
        assert self.cur_len + S <= self.max_len
        past = self.cur_len
        tot = past + S

        inp = torch.tensor([tok_ids], dtype=torch.long, device=self.device)
        x = F.embedding(inp, fm.embed_weight)
        cos = fm.cos_cache[past:tot].view(1, 1, S, fm.head_dim)
        sin = fm.sin_cache[past:tot].view(1, 1, S, fm.head_dim)

        if S == 1:
            attn_mask = None
        else:
            past_ok = torch.ones((S, past), dtype=torch.bool, device=self.device)
            new_causal = torch.tril(torch.ones((S, S), dtype=torch.bool, device=self.device))
            attn_mask = torch.cat([past_ok, new_causal], dim=1).view(1, 1, S, tot)

        for li, layer in enumerate(fm.layers):
            xn = rms_norm(x, layer["in_norm"], fm.eps)
            q = F.linear(xn, layer["q"]).view(1, S, fm.num_q_heads, fm.head_dim).transpose(1, 2)
            k = F.linear(xn, layer["k"]).view(1, S, fm.num_kv_heads, fm.head_dim).transpose(1, 2)
            v = F.linear(xn, layer["v"]).view(1, S, fm.num_kv_heads, fm.head_dim).transpose(1, 2)
            q, k = apply_rope(q, k, cos, sin)
            self.k_caches[li][:, :, past:tot, :] = k
            self.v_caches[li][:, :, past:tot, :] = v
            k_sl = self.k_caches[li][:, :, :tot, :]
            v_sl = self.v_caches[li][:, :, :tot, :]
            if S == 1:
                attn_out = F.scaled_dot_product_attention(
                    q.view(1, fm.num_kv_heads, fm.kv_groups, fm.head_dim),
                    k_sl, v_sl, attn_mask=None, is_causal=False,
                ).view(1, fm.num_q_heads * fm.head_dim).unsqueeze(1)
            else:
                attn_out = F.scaled_dot_product_attention(
                    q, k_sl, v_sl, attn_mask=attn_mask, is_causal=False, enable_gqa=True,
                )
                attn_out = attn_out.transpose(1, 2).contiguous().view(1, S, fm.num_q_heads * fm.head_dim)
            x = x + F.linear(attn_out, layer["o"])

            xn2 = rms_norm(x, layer["post_norm"], fm.eps)
            x = x + F.linear(
                F.silu(F.linear(xn2, layer["gate"])) * F.linear(xn2, layer["up"]),
                layer["down"],
            )

        self.cur_len = tot
        self.token_ids.extend(tok_ids)
        h_out = x[0]
        self.h_chunks.append(h_out.to(torch.float16).cpu())
        self.last_h = h_out[-1:]
        return h_out

    @torch.inference_mode()
    def prefill_tokens(self, tok_ids: list[int], chunk_size: int = 1024):
        for st in range(0, len(tok_ids), chunk_size):
            self._step_block(tok_ids[st : st + chunk_size])


class BatchedLongCtxSession:
    """Fixed-bucket batched KV-cache session on MPS (ZERO MPSGraph leaks!)."""

    def __init__(self, fm: FastAIflyTarget, batch_size: int, max_slots: int = 13312):
        self.fm = fm
        self.B = batch_size
        self.max_slots = ((max_slots + 1023) // 1024) * 1024
        self.device = fm.device
        self.dtype = fm.dtype
        self.k_caches = [
            torch.zeros((batch_size, fm.num_kv_heads, self.max_slots, fm.head_dim), dtype=self.dtype, device=self.device)
            for _ in range(fm.num_layers)
        ]
        self.v_caches = [
            torch.zeros((batch_size, fm.num_kv_heads, self.max_slots, fm.head_dim), dtype=self.dtype, device=self.device)
            for _ in range(fm.num_layers)
        ]
        self.kv_valid = torch.zeros((batch_size, self.max_slots), dtype=torch.bool, device=self.device)
        self.slot_len = 0
        self.cur_pos = [0] * batch_size
        self.token_ids: list[list[int]] = [[] for _ in range(batch_size)]
        self.h_chunks: list[list[torch.Tensor]] = [[] for _ in range(batch_size)]
        self.last_h = torch.zeros((batch_size, fm.hidden_size), dtype=self.dtype, device=self.device)
        self.assistant_spans: list[list[tuple[int, int]]] = [[] for _ in range(batch_size)]

    def clear(self):
        self.k_caches = []
        self.v_caches = []
        self.kv_valid = None
        self.last_h = None

    @torch.inference_mode()
    def _prefill_block(self, tok_lists: list[list[int]]):
        fm = self.fm
        B = self.B
        lens = [len(t) for t in tok_lists]
        S_raw = max(lens)
        if S_raw == 0:
            return
        S_pad = _bucket_prefill_s(S_raw)
        assert self.slot_len + S_raw <= self.max_slots
        past = self.slot_len
        tot = past + S_raw
        cap = _bucket_up(max(tot, past + S_pad), 1024, self.max_slots)
        if past + S_pad > self.max_slots:
            S_pad = S_raw

        inp = torch.ones((B, S_pad), dtype=torch.long, device=self.device)
        pos_ids = torch.zeros((B, S_pad), dtype=torch.long, device=self.device)
        blk_valid = torch.zeros((B, S_pad), dtype=torch.bool, device=self.device)
        for bi, toks in enumerate(tok_lists):
            L = len(toks)
            if L > 0:
                inp[bi, :L] = torch.tensor(toks, dtype=torch.long, device=self.device)
                pos_ids[bi, :L] = torch.arange(self.cur_pos[bi], self.cur_pos[bi] + L, dtype=torch.long, device=self.device)
                blk_valid[bi, :L] = True

        self.kv_valid[:, past:tot] = blk_valid[:, :S_raw]
        if tot < cap:
            self.kv_valid[:, tot:cap] = False

        attn_mask = torch.zeros((B, 1, S_pad, cap), dtype=torch.bool, device=self.device)
        if past > 0:
            attn_mask[:, :, :, :past] = self.kv_valid[:, :past].view(B, 1, 1, past)
        causal = torch.tril(torch.ones((S_pad, S_pad), dtype=torch.bool, device=self.device)).view(1, 1, S_pad, S_pad)
        new_mask = (causal & blk_valid.view(B, 1, 1, S_pad)) | torch.eye(S_pad, dtype=torch.bool, device=self.device).view(1, 1, S_pad, S_pad)
        attn_mask[:, :, :, past : past + S_pad] = new_mask

        x = F.embedding(inp, fm.embed_weight)
        cos = fm.cos_cache[pos_ids].unsqueeze(1)
        sin = fm.sin_cache[pos_ids].unsqueeze(1)

        for li, layer in enumerate(fm.layers):
            xn = rms_norm(x, layer["in_norm"], fm.eps)
            q = F.linear(xn, layer["q"]).view(B, S_pad, fm.num_q_heads, fm.head_dim).transpose(1, 2)
            k = F.linear(xn, layer["k"]).view(B, S_pad, fm.num_kv_heads, fm.head_dim).transpose(1, 2)
            v = F.linear(xn, layer["v"]).view(B, S_pad, fm.num_kv_heads, fm.head_dim).transpose(1, 2)
            q, k = apply_rope(q, k, cos, sin)
            self.k_caches[li][:, :, past : past + S_pad, :] = k
            self.v_caches[li][:, :, past : past + S_pad, :] = v
            k_sl = self.k_caches[li][:, :, :cap, :]
            v_sl = self.v_caches[li][:, :, :cap, :]
            attn_out = F.scaled_dot_product_attention(
                q, k_sl, v_sl, attn_mask=attn_mask, is_causal=False, enable_gqa=True
            )
            attn_out = attn_out.transpose(1, 2).contiguous().view(B, S_pad, fm.num_q_heads * fm.head_dim)
            x = x + F.linear(attn_out, layer["o"])

            xn2 = rms_norm(x, layer["post_norm"], fm.eps)
            x = x + F.linear(
                F.silu(F.linear(xn2, layer["gate"])) * F.linear(xn2, layer["up"]),
                layer["down"],
            )

        self.slot_len = tot
        x_cpu = x[:, :S_raw, :].to(torch.float16).cpu()
        for bi, toks in enumerate(tok_lists):
            L = len(toks)
            if L > 0:
                self.cur_pos[bi] += L
                self.token_ids[bi].extend(toks)
                self.h_chunks[bi].append(x_cpu[bi, :L].clone())
                self.last_h[bi] = x[bi, L - 1]

    @torch.inference_mode()
    def prefill_tokens(self, tok_lists: list[list[int]], chunk_size: int = 1024):
        max_len = max(len(t) for t in tok_lists)
        for st in range(0, max_len, chunk_size):
            chunk = [t[st : st + chunk_size] for t in tok_lists]
            self._prefill_block(chunk)

    @torch.inference_mode()
    def generate_assistant_turns(
        self,
        max_new_tokens: int = 160,
        active_mask: Optional[list[bool]] = None,
    ) -> tuple[list[list[int]], list[str]]:
        fm = self.fm
        B = self.B
        active = [True] * B if active_mask is None else list(active_mask)

        turn_starts = [self.cur_pos[bi] for bi in range(B)]
        gen_ids: list[list[int]] = [[] for _ in range(B)]
        h_steps: list[list[torch.Tensor]] = [[] for _ in range(B)]

        avail = min(max_new_tokens, self.max_slots - self.slot_len - 1)
        if avail <= 0 or not any(active):
            return gen_ids, [""] * B

        next_tok = fm.hidden_to_logits(self.last_h).argmax(dim=-1)
        finished = [not a for a in active]

        for _ in range(avail):
            tok_cpu = next_tok.tolist()
            any_running = False
            pos_list = []
            step_valid = []
            for bi in range(B):
                if not finished[bi] and self.cur_pos[bi] < fm.max_seq_len - 2:
                    any_running = True
                    pos_list.append(self.cur_pos[bi])
                    step_valid.append(True)
                    gen_ids[bi].append(tok_cpu[bi])
                    self.token_ids[bi].append(tok_cpu[bi])
                    self.cur_pos[bi] += 1
                else:
                    pos_list.append(0)
                    step_valid.append(False)
                    finished[bi] = True

            if not any_running:
                break

            slot = self.slot_len
            tot = slot + 1
            cap = _bucket_up(tot, 1024, self.max_slots)
            sv_t = torch.tensor(step_valid, dtype=torch.bool, device=self.device)
            self.kv_valid[:, slot] = sv_t
            if tot < cap:
                self.kv_valid[:, tot:cap] = False
            step_mask = self.kv_valid[:, :cap].clone()
            step_mask[:, slot] = True
            attn_mask = step_mask.view(B, 1, 1, cap)

            pos_t = torch.tensor(pos_list, dtype=torch.long, device=self.device)
            x = F.embedding(next_tok.unsqueeze(1), fm.embed_weight)
            cos = fm.cos_cache[pos_t].view(B, 1, 1, fm.head_dim)
            sin = fm.sin_cache[pos_t].view(B, 1, 1, fm.head_dim)

            for li, layer in enumerate(fm.layers):
                xn = rms_norm(x, layer["in_norm"], fm.eps)
                q = F.linear(xn, layer["q"]).view(B, 1, fm.num_q_heads, fm.head_dim).transpose(1, 2)
                k = F.linear(xn, layer["k"]).view(B, 1, fm.num_kv_heads, fm.head_dim).transpose(1, 2)
                v = F.linear(xn, layer["v"]).view(B, 1, fm.num_kv_heads, fm.head_dim).transpose(1, 2)
                q, k = apply_rope(q, k, cos, sin)
                self.k_caches[li][:, :, slot:tot, :] = k
                self.v_caches[li][:, :, slot:tot, :] = v
                k_sl = self.k_caches[li][:, :, :cap, :]
                v_sl = self.v_caches[li][:, :, :cap, :]
                attn_out = F.scaled_dot_product_attention(
                    q.view(B, fm.num_kv_heads, fm.kv_groups, fm.head_dim),
                    k_sl, v_sl, attn_mask=attn_mask, is_causal=False,
                ).reshape(B, 1, fm.num_q_heads * fm.head_dim)
                x = x + F.linear(attn_out, layer["o"])

                xn2 = rms_norm(x, layer["post_norm"], fm.eps)
                x = x + F.linear(
                    F.silu(F.linear(xn2, layer["gate"])) * F.linear(xn2, layer["up"]),
                    layer["down"],
                )

            self.slot_len = tot
            h_cur = x[:, 0, :]
            h_cpu = h_cur.to(torch.float16).cpu()
            for bi in range(B):
                if step_valid[bi]:
                    h_steps[bi].append(h_cpu[bi : bi + 1])
                    self.last_h[bi] = h_cur[bi]
                    if tok_cpu[bi] in EOS_IDS:
                        finished[bi] = True

            if all(finished):
                break
            next_tok = fm.hidden_to_logits(h_cur).argmax(dim=-1)

        texts = []
        for bi in range(B):
            if h_steps[bi]:
                self.h_chunks[bi].append(torch.cat(h_steps[bi], dim=0))
            if gen_ids[bi]:
                self.assistant_spans[bi].append((turn_starts[bi], self.cur_pos[bi]))
            texts.append(fm.decode(gen_ids[bi], skip_special_tokens=False))
        return gen_ids, texts

    def finalize_all(self) -> list[dict]:
        out = []
        for bi in range(self.B):
            L = len(self.token_ids[bi])
            H = torch.cat(self.h_chunks[bi], dim=0)
            assert H.shape[0] == L, f"H len {H.shape[0]} != X len {L}"
            X = torch.tensor(self.token_ids[bi], dtype=torch.int32)
            valid = torch.zeros((L,), dtype=torch.bool)
            for st, ed in self.assistant_spans[bi]:
                lo = max(0, st - 1)
                hi = min(ed - 1, L - 2)
                if hi > lo:
                    valid[lo:hi] = True
            out.append({
                "H": H,
                "X": X,
                "valid": valid,
                "assistant_spans": list(self.assistant_spans[bi]),
            })
        return out
