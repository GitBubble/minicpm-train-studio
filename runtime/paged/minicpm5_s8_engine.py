#!/usr/bin/env python3
"""Phase-3 Production MiniCPM5-1B Native-S8 + B32 Prefill + Adaptive Speculative Engine on SS928V100.

Combines ALL THREE compounding Phase-3 accelerations onto ONE shared Native-S8 `PagedKVPoolS8`:
  1. Native S8 KV Pool (`PagedKVPoolS8`, 11.99 MB / 1K page -> 32K context in 383.8 MB MMZ, 2x less DDR traffic).
  2. Ultra-Fast Prefill Pipeline:
       - `prefill_b32_paged16k_s8.om` (B=32, 266.5 tok/s @ 1K, 119.2 tok/s @ 4K!)
       - `verify_b8_paged16k_s8.om`   (B=8 remainder + fast Turn-2 short-query prefill!)
       - `decode_paged16k_s8.om`      (1..7 remainder + page-seal boundary)
       - SHA-256 Automatic Prefix Cache + Intra-Page Multi-Turn Continuation!
  3. Lossless Adaptive Speculative Decoding:
       - `verify_b8_paged16k_s8.om` (72.2 ms @ 1K, 113.6 ms @ 4K for 8 candidate tokens)
       - `head_flat_b8.om` (`HeadB8Executor`: 14.55 ms NPU + <0.7 ms CPU for ALL 1..8 tokens, zero-copy!)
       - `PromptLookupDrafter` (O(1) multi-gram n=5,4,3,2 lookup, <0.05 ms CPU, ZERO extra MMZ!)
       - Adaptive fallback to `decode_paged16k_s8.om` (56.1 ms @ 1K, 69.0 ms @ 4K) when no n-gram match ->
         ZERO negative slowdown on open chat, 2.2x-4.5x speedup on RAG/doc-QA/summarization/code!
"""
from __future__ import annotations

import argparse
import ctypes
import hashlib
import json
import os
import struct
import sys
import time
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

try:
    from tokenizers import Tokenizer
except ImportError:
    Tokenizer = None  # type: ignore[assignment]

try:
    from .board_acl_paged import MmzBuffer, SvpAclRuntime
    from .fast_spec_loader import get_fast_spec
    from .minicpm5_paged_chat import (
        BOS_ID,
        DEFAULT_EMBED_BIN,
        DEFAULT_PREFILL_OM,
        DEFAULT_TOKENIZER_JSON,
        EOS_IDS,
        HEAD_DIM,
        IM_END_ID,
        MmapEmbedTable,
        SparseRopeWriter,
        read_mmz_used_mb,
    )
    from .paged_kv_manager import (
        CHANNELS,
        LAYERS,
        MASK_NEG,
        PAGE_SLOTS,
        PAGE_SLOTS_V2,
        PagedKVPoolS8,
        PagedSession,
        _ZERO_HASH,
        quantize_f32_kv_to_s8,
    )
    from .speculative_decoder import (
        EagleTreeDrafter,
        HeadB8Executor,
        MedusaTreeDrafter,
        PromptLookupDrafter,
    )
except ImportError:
    from board_acl_paged import MmzBuffer, SvpAclRuntime
    from fast_spec_loader import get_fast_spec
    from minicpm5_paged_chat import (
        BOS_ID,
        DEFAULT_EMBED_BIN,
        DEFAULT_PREFILL_OM,
        DEFAULT_TOKENIZER_JSON,
        EOS_IDS,
        HEAD_DIM,
        IM_END_ID,
        MmapEmbedTable,
        SparseRopeWriter,
        read_mmz_used_mb,
    )
    from paged_kv_manager import (
        CHANNELS,
        LAYERS,
        MASK_NEG,
        PAGE_SLOTS,
        PAGE_SLOTS_V2,
        PagedKVPoolS8,
        PagedSession,
        _ZERO_HASH,
        quantize_f32_kv_to_s8,
    )
    from speculative_decoder import (
        EagleTreeDrafter,
        HeadB8Executor,
        MedusaTreeDrafter,
        PromptLookupDrafter,
    )

_PAGED_MODEL_DIR = os.environ.get("PICO_PAGED_MODELS", "/opt/pico-minicpm5-paged/models")
DEFAULT_DECODE_S8_OM      = os.path.join(_PAGED_MODEL_DIR, "decode_paged16k_s8.om")
DEFAULT_VERIFY_B8_S8_OM   = os.path.join(_PAGED_MODEL_DIR, "verify_b8_paged16k_s8.om")
DEFAULT_PREFILL_B32_S8_OM = os.path.join(_PAGED_MODEL_DIR, "prefill_b32_paged16k_s8.om")
DEFAULT_HEAD_B8_OM        = os.path.join(_PAGED_MODEL_DIR, "head_flat_b8.om")
DEFAULT_HEAD_B8_W4_OM     = os.path.join(_PAGED_MODEL_DIR, "head_flat_b8_w4.om")
DEFAULT_MEDUSA_OM         = os.path.join(_PAGED_MODEL_DIR, "medusa_heads_w4.om")
DEFAULT_EAGLE_OM          = os.path.join(_PAGED_MODEL_DIR, "eagle_b8_s8_w4.om")
DEFAULT_HEAD_DRAFT_30K_OM = os.path.join(_PAGED_MODEL_DIR, "head_draft_30k_w4.om")
DEFAULT_DRAFT_VOCAB_BIN   = os.path.join(_PAGED_MODEL_DIR, "draft_vocab_ids_30720.bin")
DEFAULT_KV_S8_SCALES      = os.path.join(_PAGED_MODEL_DIR, "kv_s8_scales.json")

_PACK_INTO_F32 = struct.Struct("<f").pack_into
_PACK_F32 = struct.Struct("<f").pack
_NEG_MASK_1024 = _PACK_F32(MASK_NEG) * 1024
_ROPE_BYTES = HEAD_DIM * HEAD_DIM * 4  # 65,536 B
_HIDDEN_BYTES = 24576
_MASK_BYTES = 4096
_S8_TOK_KV_BYTES = 6144                # [24, 2, 128] S8
# DPICO 64-slot attention reduction tile 15 ([960..1023]); anchoring verify_b8 at 1016..1023
# places candidates in the exact same hardware reduction tile as decode_s1 (slot 1023) with
# zero overflow into kv1 (1016 + 8 == 1024), restoring 100% bit-exact root parity with decode_s1!
_VERIFY_TILE15_BASE = 1016
_BOS_CACHE_MAGIC = b"BOS1"


def load_bos_cache_file(path: str) -> Tuple[int, bytes, bytes, bytes]:
    """Load and SHA-256 verify a 36 KiB offline `BOS1` pos=0 cache file (eliminates 704 MiB prefill.om load)."""
    with open(path, "rb") as fb:
        magic = fb.read(4)
        if magic != _BOS_CACHE_MAGIC:
            raise ValueError(f"Invalid BOS cache magic: {magic!r}")
        hdr = fb.read(16)
        if len(hdr) != 16:
            raise ValueError("Truncated BOS cache header")
        bos_tok_id, k_len, v_len, h_len = struct.unpack("<4I", hdr)
        expected_sha = fb.read(32)
        if len(expected_sha) != 32:
            raise ValueError("Truncated BOS cache digest")
        payload = fb.read()
        if len(payload) != k_len + v_len + h_len:
            raise ValueError(f"BOS cache payload length mismatch: {len(payload)} != {k_len + v_len + h_len}")
        if hashlib.sha256(payload).digest() != expected_sha:
            raise ValueError("BOS cache SHA-256 mismatch!")
        k_s8 = payload[:k_len]
        v_s8 = payload[k_len : k_len + v_len]
        h_c4 = payload[k_len + v_len :]
        return bos_tok_id, k_s8, v_s8, h_c4


class MiniCPM5S8ComboEngine:
    """Full Phase-3 Native-S8 + B32 Prefill + Adaptive Speculative Decoding Engine."""

    def __init__(
        self,
        decode_s8_om: Optional[str] = DEFAULT_DECODE_S8_OM,
        verify_b8_om: str = DEFAULT_VERIFY_B8_S8_OM,
        prefill_b32_om: Optional[str] = DEFAULT_PREFILL_B32_S8_OM,
        head_b8_om: str = DEFAULT_HEAD_B8_OM,
        prefill_om: Optional[str] = DEFAULT_PREFILL_OM,
        bos_cache_bin: Optional[str] = None,
        scales_json: str = DEFAULT_KV_S8_SCALES,
        embed_bin: str = DEFAULT_EMBED_BIN,
        tokenizer_json: str = DEFAULT_TOKENIZER_JSON,
        max_pool_pages: int = 32,
        max_active_pages: int = 16,
        sink_pages: int = 1,
        auto_pin_prefix_pages: bool = True,
        page_slots: Optional[int] = None,
        unload_prefill_after_bos: bool = True,
        spec_mode: str = "adaptive",  # "adaptive" | "strict_b8" | "off" | "medusa_hybrid" | "medusa_only" | "eagle_hybrid" | "eagle_only"
        spec_min_draft: int = 2,
        medusa_om: Optional[str] = None,
        head_w4_om: str = DEFAULT_HEAD_B8_W4_OM,
        medusa_mode: str = "1pass_tree",
        eagle_om: Optional[str] = None,
        head_draft_om: str = DEFAULT_HEAD_DRAFT_30K_OM,
        draft_vocab_bin: str = DEFAULT_DRAFT_VOCAB_BIN,
        eagle_max_active_pages: Optional[int] = None,
        eagle_sink_pages: int = 1,
        eagle_max_depth: int = 4,
        eagle_frontier_width: int = 2,
        eagle_branch_k: int = 2,
        eagle_single_branch_p: float = 0.82,
        eagle_min_frontier_p: float = 0.12,
        eagle_depth_min_ps: Optional[Sequence[float]] = None,
        eagle_context_adaptive: bool = True,
        eagle_pos_offset: int = 0,
        eagle_min_node_p: float = 0.0,
        eagle_online_cal: bool = False,
        pld_priority_min: int = 3,
        pld_min_gram: int = 3,
        verify_tile15_anchor: bool = True,
        enable_ema_gate: bool = False,
        ema_thresh: float = 1.38,
        ema_cooldown_steps: int = 4,
    ):
        assert spec_mode in ("adaptive", "strict_b8", "off", "medusa_hybrid", "medusa_only", "eagle_hybrid", "eagle_only")
        if page_slots is None:
            v_str = str(verify_b8_om)
            self.page_slots = PAGE_SLOTS_V2 if ("_v2.om" in v_str or "_v3.om" in v_str) else PAGE_SLOTS
        else:
            assert page_slots in (PAGE_SLOTS, PAGE_SLOTS_V2)
            self.page_slots = int(page_slots)
        self.max_active_pages = max_active_pages
        self.sink_pages = sink_pages
        self.auto_pin_prefix_pages = auto_pin_prefix_pages
        self.eagle_max_active_pages = (
            max_active_pages if eagle_max_active_pages is None else int(eagle_max_active_pages)
        )
        self.eagle_sink_pages = int(eagle_sink_pages)
        self.spec_mode = spec_mode
        self.spec_min_draft = spec_min_draft
        self.pld_priority_min = pld_priority_min
        self.pld_min_gram = pld_min_gram
        self.verify_tile15_anchor = verify_tile15_anchor
        self.enable_ema_gate = enable_ema_gate
        self.ema_thresh = ema_thresh
        self.ema_cooldown_steps = ema_cooldown_steps

        scales = json.load(open(scales_json))
        self.k_scales: List[float] = scales["k_scales_f32"]
        self.v_scales: List[float] = scales["v_scales_f32"]

        self.tokenizer = Tokenizer.from_file(tokenizer_json)
        self.embed = MmapEmbedTable(embed_bin)
        self.rope = SparseRopeWriter()
        self.rt = SvpAclRuntime()
        self.pool = PagedKVPoolS8(self.rt, max_pages=max_pool_pages, page_slots=self.page_slots)

        # Reusable S1 mask scratch + cached B8 tree mask row & RoPE slot cache
        self._s1_mask_buf = bytearray(_NEG_MASK_1024)
        self._s1_mask_last_valid = -1
        self._b8_mask_row = bytearray(_NEG_MASK_1024)
        self._b8_rope_pos: List[int] = [-1] * 8
        self._c_lib = get_fast_spec()
        self._c_extra = (ctypes.c_int32 * 16)()

        # 1) Load offline 36 KiB BOS pos=0 cache (ZERO 704 MiB prefill.om boot spike!) or fall back to prefill.om
        self._bos_cache: Dict[int, Tuple[bytes, bytes, bytes]] = {}
        self.prefill_model = None
        if bos_cache_bin is not None and os.path.exists(bos_cache_bin):
            bos_tok_id, k_s8, v_s8, h_c4 = load_bos_cache_file(bos_cache_bin)
            self._bos_cache[bos_tok_id] = (k_s8, v_s8, h_c4)
        else:
            assert prefill_om is not None, "Must provide either bos_cache_bin or prefill_om!"
            self.prefill_model = self.rt.load_model(prefill_om)
            self.k_idx_pre, self.v_idx_pre = self._identify_prefill_kv()
            self._compute_pos0_s8(BOS_ID)
            if unload_prefill_after_bos:
                self.prefill_model.unload()
                self.prefill_model = None

        # 2) Optional Native-S8 Decode (B=1) + rebound MMZ I/O
        #    Passing `decode_s8_om=None` saves ~655 MiB MMZ; single-token steps & page-tail
        #    boundaries automatically route through `verify_b8` causal mode with zero corruption!
        self.decode_s8 = None
        self._d1_in0 = self._d1_in1 = self._d1_in2 = None
        self._d1_o0 = self._d1_o1 = self._d1_o2 = None
        if decode_s8_om is not None:
            self.decode_s8 = self.rt.load_model(decode_s8_om)
            self._d1_in0 = self.rt.alloc(_HIDDEN_BYTES, zero=False)
            self._d1_in1 = self.rt.alloc(_MASK_BYTES, zero=False)
            self._d1_in2 = self.rt.alloc(_ROPE_BYTES, zero=True)
            self._d1_o0  = self.rt.alloc(_S8_TOK_KV_BYTES, zero=False)
            self._d1_o1  = self.rt.alloc(_S8_TOK_KV_BYTES, zero=False)
            self._d1_o2  = self.rt.alloc(_HIDDEN_BYTES, zero=False)
            self.decode_s8.rebind_input(0, self._d1_in0)
            self.decode_s8.rebind_input(1, self._d1_in1)
            self.decode_s8.rebind_input(2, self._d1_in2)
            self.decode_s8.rebind_input(3, self.pool.k_pool)
            self.decode_s8.rebind_input(4, self.pool.v_pool)
            self.decode_s8.rebind_output(0, self._d1_o0)
            self.decode_s8.rebind_output(1, self._d1_o1)
            self.decode_s8.rebind_output(2, self._d1_o2)

        # 3 & 4) Load Native-S8 Verify-B8 & Prefill-B32 (or SINGLE Unified P-D Handle sharing 655 MiB weights!)
        self._pd_unified = (prefill_b32_om is None) or (os.path.abspath(str(prefill_b32_om)) == os.path.abspath(str(verify_b8_om)))
        if self._pd_unified:
            self.verify_b8 = self.rt.load_model(verify_b8_om)
            self.prefill_b32 = self.verify_b8
            self._b32_in0 = self.rt.alloc(32 * _HIDDEN_BYTES, zero=True)
            self._b32_in1 = self.rt.alloc(32 * _MASK_BYTES, zero=False)
            self._b32_in2 = self.rt.alloc(32 * _ROPE_BYTES, zero=True)
            self._b32_o0  = self.rt.alloc(32 * _S8_TOK_KV_BYTES, zero=False)
            self._b32_o1  = self.rt.alloc(32 * _S8_TOK_KV_BYTES, zero=False)
            self._b32_o2  = self.rt.alloc(32 * _HIDDEN_BYTES, zero=False)
            self.verify_b8.rebind_input(0, self._b32_in0)
            self.verify_b8.rebind_input(1, self._b32_in1)
            self.verify_b8.rebind_input(2, self._b32_in2)
            self.verify_b8.rebind_input(3, self.pool.k_pool)
            self.verify_b8.rebind_input(4, self.pool.v_pool)
            self.verify_b8.rebind_output(0, self._b32_o0)
            self.verify_b8.rebind_output(1, self._b32_o1)
            self.verify_b8.rebind_output(2, self._b32_o2)
            # Zero-copy alias: verify_b8 (b=1..8) uses exact prefix [0..8) of shared 32-token I/O!
            self._b8_in0, self._b8_in1, self._b8_in2 = self._b32_in0, self._b32_in1, self._b32_in2
            self._b8_o0,  self._b8_o1,  self._b8_o2  = self._b32_o0,  self._b32_o1,  self._b32_o2
        else:
            self.verify_b8 = self.rt.load_model(verify_b8_om)
            self._b8_in0 = self.rt.alloc(8 * _HIDDEN_BYTES, zero=True)
            self._b8_in1 = self.rt.alloc(8 * _MASK_BYTES, zero=False)
            self._b8_in2 = self.rt.alloc(8 * _ROPE_BYTES, zero=True)
            self._b8_o0  = self.rt.alloc(8 * _S8_TOK_KV_BYTES, zero=False)
            self._b8_o1  = self.rt.alloc(8 * _S8_TOK_KV_BYTES, zero=False)
            self._b8_o2  = self.rt.alloc(8 * _HIDDEN_BYTES, zero=False)
            self.verify_b8.rebind_input(0, self._b8_in0)
            self.verify_b8.rebind_input(1, self._b8_in1)
            self.verify_b8.rebind_input(2, self._b8_in2)
            self.verify_b8.rebind_input(3, self.pool.k_pool)
            self.verify_b8.rebind_input(4, self.pool.v_pool)
            self.verify_b8.rebind_output(0, self._b8_o0)
            self.verify_b8.rebind_output(1, self._b8_o1)
            self.verify_b8.rebind_output(2, self._b8_o2)

            self.prefill_b32 = self.rt.load_model(prefill_b32_om)
            self._b32_in0 = self.rt.alloc(32 * _HIDDEN_BYTES, zero=False)
            self._b32_in1 = self.rt.alloc(32 * _MASK_BYTES, zero=False)
            self._b32_in2 = self.rt.alloc(32 * _ROPE_BYTES, zero=True)
            self._b32_o0  = self.rt.alloc(32 * _S8_TOK_KV_BYTES, zero=False)
            self._b32_o1  = self.rt.alloc(32 * _S8_TOK_KV_BYTES, zero=False)
            self._b32_o2  = self.rt.alloc(32 * _HIDDEN_BYTES, zero=False)
            self.prefill_b32.rebind_input(0, self._b32_in0)
            self.prefill_b32.rebind_input(1, self._b32_in1)
            self.prefill_b32.rebind_input(2, self._b32_in2)
            self.prefill_b32.rebind_input(3, self.pool.k_pool)
            self.prefill_b32.rebind_input(4, self.pool.v_pool)
            self.prefill_b32.rebind_output(0, self._b32_o0)
            self.prefill_b32.rebind_output(1, self._b32_o1)
            self.prefill_b32.rebind_output(2, self._b32_o2)

        # 5) Load In-Process Batch-8 Parallel LM Head (head_flat_b8.om, handles k=1..8 zero-copy!)
        self.head_b8 = HeadB8Executor(self.rt, head_b8_om=head_b8_om)

        # 6) Optional Phase-4 Token-Conditioned Medusa-5 + W4-PLUT Tree Drafter!
        self.medusa_drafter: Optional[MedusaTreeDrafter] = None
        if medusa_om is not None:
            self.medusa_drafter = MedusaTreeDrafter(
                self.rt, medusa_om=medusa_om, head_w4_om=head_w4_om, mode=medusa_mode
            )

        # 7) Optional Phase-5 1-Layer EAGLE-NPU + 30K Pruned-Vocab Tree Drafter!
        self.eagle_drafter: Optional[EagleTreeDrafter] = None
        if eagle_om is not None:
            e_pool_pages = max(max_pool_pages, self.eagle_max_active_pages)
            self.eagle_drafter = EagleTreeDrafter(
                self.rt,
                eagle_om=eagle_om,
                head_draft_om=head_draft_om,
                vocab_ids_bin=draft_vocab_bin,
                rope_writer=self.rope,
                max_pool_pages=e_pool_pages,
                max_active_pages=self.eagle_max_active_pages,
                sink_pages=self.eagle_sink_pages,
                max_depth=eagle_max_depth,
                frontier_width=eagle_frontier_width,
                branch_k=eagle_branch_k,
                single_branch_p=eagle_single_branch_p,
                min_frontier_p=eagle_min_frontier_p,
                depth_min_ps=eagle_depth_min_ps,
                context_adaptive=eagle_context_adaptive,
                pos_offset=eagle_pos_offset,
                page_slots=self.page_slots,
                min_node_p=eagle_min_node_p,
                online_cal=eagle_online_cal,
            )

        _seen_bufs = set()
        self._extra_bufs: List[MmzBuffer] = []
        for b in (
            self._d1_in0, self._d1_in1, self._d1_in2, self._d1_o0, self._d1_o1, self._d1_o2,
            self._b8_in0, self._b8_in1, self._b8_in2, self._b8_o0, self._b8_o1, self._b8_o2,
            self._b32_in0, self._b32_in1, self._b32_in2, self._b32_o0, self._b32_o1, self._b32_o2,
        ):
            if b is not None and id(b) not in _seen_bufs:
                _seen_bufs.add(id(b))
                self._extra_bufs.append(b)
        self.sessions: Dict[str, PagedSession] = {}
        self._drafters: Dict[str, PromptLookupDrafter] = {}
        self._static_prefixes: Dict[str, dict] = {}

    def _make_s1_mask(self, valid_past: int) -> bytearray:
        if valid_past == self._s1_mask_last_valid + 1 and valid_past > 0:
            _PACK_INTO_F32(self._s1_mask_buf, (valid_past - 1) * 4, 0.0)
            self._s1_mask_last_valid = valid_past
            return self._s1_mask_buf
        self._s1_mask_buf[:] = _NEG_MASK_1024
        if valid_past > 0:
            self._s1_mask_buf[0 : valid_past * 4] = b"\x00" * (valid_past * 4)
        _PACK_INTO_F32(self._s1_mask_buf, PAGE_SLOTS * 4, 0.0)
        self._s1_mask_last_valid = valid_past
        return self._s1_mask_buf

    def _make_s1_mask_v2(self, valid_past: int) -> bytearray:
        """Causal mask for V2 `decode_paged16k_s8_v2.om` where current token scatters to `slot = valid_past`."""
        buf = bytearray(_NEG_MASK_1024)
        n_ok = min(1024, valid_past + 1)
        if n_ok > 0:
            buf[0 : n_ok * 4] = b"\x00" * (n_ok * 4)
        return buf

    def _fill_batch_masks(self, dst_mv: memoryview, B_n: int, tail_len: int, active_count: int):
        for i in range(B_n):
            off = i * _MASK_BYTES
            dst_mv[off : off + _MASK_BYTES] = _NEG_MASK_1024
            valid = min(1024, tail_len + min(i, active_count - 1) + 1)
            dst_mv[off : off + valid * 4] = b"\x00" * (valid * 4)

    def _fill_tree_masks(
        self,
        dst_buf: MmzBuffer,
        tail_len: int,
        parents: Sequence[int],
        scatter_base: Optional[int] = None,
    ):
        """Write exact [8, 1024] FP32 Tree-Attention masks into `verify_b8` `in[1]` via C burst write!"""
        m = len(parents)
        s_base = tail_len if scatter_base is None else scatter_base
        clib = self._c_lib
        if clib is not None and dst_buf.addr:
            dst_addr = dst_buf.addr
            c_ex = self._c_extra
            for i in range(8):
                cur = i if i < m else (m - 1)
                n_ex = 0
                while cur >= 0:
                    c_ex[n_ex] = s_base + cur
                    n_ex += 1
                    cur = parents[cur]
                clib.fast_fill_mask_row(dst_addr + i * _MASK_BYTES, tail_len, c_ex, n_ex)
            return
        dst_mv = dst_buf.mv
        row = self._b8_mask_row
        prefix_zeros = b"\x00" * (tail_len * 4) if tail_len > 0 else b""
        zero_f32 = b"\x00\x00\x00\x00"
        last_row_b = None
        for i in range(8):
            off = i * _MASK_BYTES
            if i < m:
                row[:] = _NEG_MASK_1024
                if tail_len > 0:
                    row[0 : tail_len * 4] = prefix_zeros
                cur = i
                while cur >= 0:
                    p_off = (s_base + cur) * 4
                    row[p_off : p_off + 4] = zero_f32
                    cur = parents[cur]
                dst_mv[off : off + _MASK_BYTES] = row
                if i == m - 1:
                    last_row_b = bytes(row)
            else:
                dst_mv[off : off + _MASK_BYTES] = last_row_b

    def _run_verify_b8_tree_step(
        self,
        session: PagedSession,
        root_tok: int,
        tree: Sequence[Tuple[int, int]],
    ) -> Tuple[List[int], List[int], float, float]:
        """Run arbitrary <=8-node candidate tree through UNMODIFIED `verify_b8_paged16k_s8.om` + W8 `head_flat_b8.om`!

        `tree` is `[(parent_slot, tok_id), ...]` for slots 1..m-1 (root is slot 0 = `root_tok`).
        Returns (target_argmax_list[0..m-1], parents[0..m-1], dt_verify_ms, dt_head_ms).
        """
        m = 1 + len(tree)
        assert 1 <= m <= 8
        ps = getattr(self, "page_slots", PAGE_SLOTS)
        assert session.next_pos > 0 and session.tail_len + 8 <= ps
        s_base = (
            _VERIFY_TILE15_BASE
            if (getattr(self, "verify_tile15_anchor", True) and session.tail_len <= _VERIFY_TILE15_BASE)
            else session.tail_len
        )
        self.pool.activate_page_table(session.page_table)
        self.pool.set_tail_len(s_base)
        self.pool.set_active_b(m)

        toks = [root_tok] + [tok for _, tok in tree]
        parents = [-1] + [par for par, _ in tree]
        depths = [0] * m
        for i in range(1, m):
            depths[i] = depths[parents[i]] + 1

        in0_mv, in2_mv = self._b8_in0.mv, self._b8_in2.mv
        in0_addr, in2_addr = self._b8_in0.addr, self._b8_in2.addr
        base_pos = session.next_pos
        pos_groups: Dict[int, List[int]] = {}
        for i in range(m):
            self.embed.write_c4_to_addr(toks[i], in0_addr, in0_mv, i * _HIDDEN_BYTES)
            pos_i = base_pos + depths[i]
            if self._b8_rope_pos[i] != pos_i:
                pos_groups.setdefault(pos_i, []).append(i)
                self._b8_rope_pos[i] = pos_i
        for pos_i, slot_list in pos_groups.items():
            self.rope.write_into_slots_addr(in2_addr, in2_mv, [s * _ROPE_BYTES for s in slot_list], pos_i)
        self._fill_tree_masks(self._b8_in1, session.tail_len, parents, scatter_base=s_base)

        dt_verify = self.verify_b8.execute()
        targets, dt_head = self.head_b8.argmax_from_mmz_buf(self._b8_o2, m)
        return targets, parents, dt_verify, dt_head

    def _identify_prefill_kv(self) -> Tuple[int, int]:
        assert self.prefill_model is not None
        self.prefill_model.write_input(0, self.embed.get_c4(BOS_ID))
        self.prefill_model.write_input(1, self._make_s1_mask(0))
        seen = []
        for pos in (0, 1):
            self.prefill_model.write_input(2, self.rope.build(pos))
            self.prefill_model.execute()
            seen.append((self.prefill_model.read_output(0), self.prefill_model.read_output(1)))
        moved = [i for i in range(2) if seen[0][i] != seen[1][i]]
        assert len(moved) == 1, f"prefill.om KV ID failed: moved={moved}"
        return moved[0], 1 - moved[0]

    def _compute_pos0_s8(self, tok_id: int) -> Tuple[bytes, bytes, bytes]:
        hit = self._bos_cache.get(tok_id)
        if hit is not None:
            return hit
        if self.prefill_model is None:
            raise RuntimeError(f"prefill.om unloaded and pos0 tok={tok_id} not cached!")
        self.prefill_model.write_input(0, self.embed.get_c4(tok_id))
        self.prefill_model.write_input(1, self._make_s1_mask(0))
        self.prefill_model.write_input(2, self.rope.build(0))
        self.prefill_model.execute()
        k_f32 = self.prefill_model.read_output(self.k_idx_pre)
        v_f32 = self.prefill_model.read_output(self.v_idx_pre)
        h_c4  = self.prefill_model.read_output(2)
        res = (
            quantize_f32_kv_to_s8(k_f32, self.k_scales),
            quantize_f32_kv_to_s8(v_f32, self.v_scales),
            h_c4,
        )
        self._bos_cache[tok_id] = res
        return res

    def _maybe_seal_and_evict(self, session: PagedSession) -> int:
        evicted = 0
        ps = getattr(self, "page_slots", PAGE_SLOTS)
        if session.tail_len == ps:
            tail_pid = session.page_table[-1]
            parent_hash = session.page_hashes[-1] if session.page_hashes else _ZERO_HASH
            page_toks = session.resident_tokens[-ps:]
            canon_pid, bhash, _dedup = self.pool.seal_page(tail_pid, parent_hash, page_toks)
            session.page_table[-1] = canon_pid
            session.page_hashes.append(bhash)
            # Evict oldest middle page BEFORE allocating new tail page so max_pool_pages == max_active_pages never OOMs!
            eff_sink = max(self.sink_pages, getattr(session, "pinned_sink_pages", 0))
            eff_sink = min(eff_sink, max(1, self.max_active_pages - 2))
            if len(session.page_table) >= self.max_active_pages:
                evicted = self.pool.evict_session_sliding_window(
                    session, max_active_pages=self.max_active_pages - 1, sink_pages=eff_sink
                )
            new_pid = self.pool.alloc_page()
            session.page_table.append(new_pid)
            session.tail_len = 0
        return evicted

    def _step_decode_s1(self, session: PagedSession, tok_id: int) -> Tuple[bytes, float]:
        """Run 1 token through Native-S8 `decode_paged16k_s8.om` and commit its S8 KV into tail page."""
        if not session.page_table:
            pid = self.pool.alloc_page()
            session.page_table.append(pid)
            session.tail_len = 0

        if session.next_pos == 0:
            t0 = time.perf_counter()
            k_s8, v_s8, h_c4 = self._compute_pos0_s8(tok_id)
            self.pool.scatter_token_kv_s8(session.page_table[-1], 0, k_s8, v_s8)
            session.tail_len = 1
            session.next_pos = 1
            session.resident_tokens.append(tok_id)
            session.last_hidden_c4 = h_c4
            return h_c4, (time.perf_counter() - t0) * 1000.0

        self._maybe_seal_and_evict(session)
        if self.decode_s8 is None:
            h_c4, dt, _ = self._step_verify_b8_causal(session, [tok_id])
            return h_c4, dt

        self.pool.activate_page_table(session.page_table)
        ps = getattr(self, "page_slots", PAGE_SLOTS)
        if ps == PAGE_SLOTS_V2:
            self.pool.set_tail_len(session.tail_len)
            self._d1_in1.mv[0:_MASK_BYTES] = self._make_s1_mask_v2(session.tail_len)
        else:
            self._d1_in1.mv[0:_MASK_BYTES] = self._make_s1_mask(session.tail_len)
        self._d1_in0.mv[0:_HIDDEN_BYTES] = self.embed.get_c4(tok_id)
        self.rope.write_into(self._d1_in2.mv, 0, session.next_pos)
        dt = self.decode_s8.execute()

        self.pool.scatter_token_kv_s8(
            session.page_table[-1], session.tail_len,
            self._d1_o0.mv[0:_S8_TOK_KV_BYTES],
            self._d1_o1.mv[0:_S8_TOK_KV_BYTES],
        )
        session.tail_len += 1
        session.next_pos += 1
        session.resident_tokens.append(tok_id)
        h_c4 = bytes(self._d1_o2.mv[0:_HIDDEN_BYTES])
        session.last_hidden_c4 = h_c4
        return h_c4, dt

    def _step_verify_b8_causal(
        self, session: PagedSession, chunk_toks: Sequence[int]
    ) -> Tuple[bytes, float, int]:
        """Run 1..8 causal tokens through `verify_b8_paged16k_s8.om` and commit S8 KV.

        Handles BOTH standard tail slots (`tail_len <= 1016`, `offset == 0`) AND the final
        1..6 slots of a 1,023-token page (`tail_len in 1017..1022`) safely without overflowing
        `TEMP_K_S8[0..1023]` into `kv1[0]` by replaying `offset = tail_len - 1016` already-committed
        tokens starting from `S = 1016` (total batch `offset + m <= 7 < 8`)!

        Returns `(last_hidden_c4, npu_ms, o2_start_slot)` where `self._b8_o2` slots
        `[o2_start_slot .. o2_start_slot + len(chunk_toks) - 1]` hold the newly computed hiddens.
        """
        m = len(chunk_toks)
        assert 1 <= m <= 8
        ps = getattr(self, "page_slots", PAGE_SLOTS)
        assert session.next_pos > 0 and session.tail_len + m <= ps

        use_t15_single = (
            m == 1
            and session.tail_len <= _VERIFY_TILE15_BASE
            and getattr(self, "verify_tile15_anchor", True)
        )
        if session.tail_len <= _VERIFY_TILE15_BASE:
            s_base = _VERIFY_TILE15_BASE if use_t15_single else session.tail_len
            offset = 0
            batch = list(chunk_toks)
            base_pos = session.next_pos
        else:
            s_base = _VERIFY_TILE15_BASE
            offset = session.tail_len - _VERIFY_TILE15_BASE
            max_tail_batch = ps - _VERIFY_TILE15_BASE  # 7 for 1023, 8 for 1024
            assert 1 <= offset <= max_tail_batch - 1 and offset + m <= max_tail_batch
            replay = session.resident_tokens[-offset:]
            assert len(replay) == offset
            batch = list(replay) + list(chunk_toks)
            base_pos = session.next_pos - offset

        total = len(batch)
        self.pool.activate_page_table(session.page_table)
        self.pool.set_tail_len(s_base)
        self.pool.set_active_b(total)

        in0_mv, in2_mv = self._b8_in0.mv, self._b8_in2.mv
        in0_addr, in2_addr = self._b8_in0.addr, self._b8_in2.addr
        clib = self._c_lib
        for i in range(8):
            bi = i if i < total else (total - 1)
            tok_id = batch[bi]
            pos_i = base_pos + bi
            if clib is not None and in0_addr:
                self.embed.write_c4_to_addr(tok_id, in0_addr, in0_mv, i * _HIDDEN_BYTES)
            else:
                in0_mv[i * _HIDDEN_BYTES : (i + 1) * _HIDDEN_BYTES] = self.embed.get_c4(tok_id)
            if self._b8_rope_pos[i] != pos_i:
                if clib is not None and in2_addr:
                    self.rope.write_into_slots_addr(in2_addr, in2_mv, (i * _ROPE_BYTES,), pos_i)
                else:
                    self.rope.write_into(in2_mv, i * _ROPE_BYTES, pos_i)
                self._b8_rope_pos[i] = pos_i

        if use_t15_single:
            # Single token anchored at Tile-15 slot 1016 (100% bit-exact with decode_s1 slot 1023!)
            self._fill_tree_masks(self._b8_in1, session.tail_len, (-1,), scatter_base=_VERIFY_TILE15_BASE)
        elif clib is not None and self._b8_in1.addr:
            in1_addr = self._b8_in1.addr
            for i in range(8):
                bi = i if i < total else (total - 1)
                valid = min(1024, s_base + bi + 1)
                clib.fast_fill_mask_row(in1_addr + i * _MASK_BYTES, valid, self._c_extra, 0)
        else:
            self._fill_batch_masks(self._b8_in1.mv, 8, s_base, total)

        dt = self.verify_b8.execute()
        if offset == 0:
            self.pool.scatter_chunk_kv_s8(
                session.page_table[-1], session.tail_len,
                self._b8_o0.mv, self._b8_o1.mv,
                stride_toks=8, accept_toks=m,
                k_src_addr=self._b8_o0.addr, v_src_addr=self._b8_o1.addr,
            )
        else:
            self.pool.scatter_tree_path_kv_s8(
                session.page_table[-1], session.tail_len,
                self._b8_o0.mv, self._b8_o1.mv,
                stride_toks=8, path_slots=list(range(offset, offset + m)),
                k_src_addr=self._b8_o0.addr, v_src_addr=self._b8_o1.addr,
            )
        session.tail_len += m
        session.next_pos += m
        session.resident_tokens.extend(chunk_toks)
        last_slot = offset + m - 1
        h_c4 = bytes(self._b8_o2.mv[last_slot * _HIDDEN_BYTES : (last_slot + 1) * _HIDDEN_BYTES])
        session.last_hidden_c4 = h_c4
        return h_c4, dt, offset

    def _step_prefill_chunk(self, session: PagedSession, chunk_toks: Sequence[int]) -> Tuple[bytes, float]:
        """Run a full B=32 (`prefill_b32_s8`) or B=8 (`verify_b8_s8`) prefill chunk and commit S8 KV."""
        B_n = len(chunk_toks)
        assert B_n in (8, 32)
        if B_n == 8:
            h_c4, dt, _ = self._step_verify_b8_causal(session, chunk_toks)
            return h_c4, dt
        ps = getattr(self, "page_slots", PAGE_SLOTS)
        assert session.next_pos > 0 and session.tail_len + B_n <= ps
        self.pool.activate_page_table(session.page_table)
        self.pool.set_tail_len(session.tail_len)
        self.pool.set_active_b(32)
        if self._pd_unified:
            self._b8_rope_pos = [-1] * 8

        in0, in1, in2, o0, o1, o2, mdl = (
            self._b32_in0, self._b32_in1, self._b32_in2,
            self._b32_o0, self._b32_o1, self._b32_o2, self.prefill_b32,
        )

        in0_mv, in2_mv = in0.mv, in2.mv
        in0_addr, in1_addr, in2_addr = in0.addr, in1.addr, in2.addr
        base_pos = session.next_pos
        clib = self._c_lib
        if clib is not None and in0_addr and in1_addr and in2_addr:
            for i, tok_id in enumerate(chunk_toks):
                self.embed.write_c4_to_addr(tok_id, in0_addr, in0_mv, i * _HIDDEN_BYTES)
                self.rope.write_into_slots_addr(in2_addr, in2_mv, (i * _ROPE_BYTES,), base_pos + i)
                valid = min(1024, session.tail_len + i + 1)
                clib.fast_fill_mask_row(in1_addr + i * _MASK_BYTES, valid, self._c_extra, 0)
        else:
            for i, tok_id in enumerate(chunk_toks):
                off0 = i * _HIDDEN_BYTES
                in0_mv[off0 : off0 + _HIDDEN_BYTES] = self.embed.get_c4(tok_id)
                self.rope.write_into(in2_mv, i * _ROPE_BYTES, base_pos + i)
            self._fill_batch_masks(in1.mv, B_n, session.tail_len, B_n)

        dt = mdl.execute()
        self.pool.scatter_chunk_kv_s8(
            session.page_table[-1], session.tail_len,
            o0.mv, o1.mv, stride_toks=B_n, accept_toks=B_n,
            k_src_addr=o0.addr, v_src_addr=o1.addr,
        )
        session.tail_len += B_n
        session.next_pos += B_n
        session.resident_tokens.extend(chunk_toks)
        last_off = (B_n - 1) * _HIDDEN_BYTES
        h_c4 = bytes(o2.mv[last_off : last_off + _HIDDEN_BYTES])
        session.last_hidden_c4 = h_c4
        return h_c4, dt

    def _run_verify_b8_step(
        self,
        session: PagedSession,
        batch_toks: Sequence[int],
    ) -> Tuple[List[int], float, float]:
        """Run 1..8 candidate tokens through `verify_b8_paged16k_s8.om` + zero-copy `head_flat_b8.om`!
        Does NOT commit KV yet (caller commits ONLY `accept_kv` slots after greedy verification!).
        Returns (target_argmax_list[0..m-1], npu_verify_ms, head_ms).
        """
        m = len(batch_toks)
        assert 1 <= m <= 8
        ps = getattr(self, "page_slots", PAGE_SLOTS)
        assert session.next_pos > 0 and session.tail_len + m <= ps
        s_base = (
            _VERIFY_TILE15_BASE
            if (getattr(self, "verify_tile15_anchor", True) and session.tail_len <= _VERIFY_TILE15_BASE)
            else session.tail_len
        )
        self.pool.activate_page_table(session.page_table)
        self.pool.set_tail_len(s_base)
        self.pool.set_active_b(m)

        in0_mv, in2_mv = self._b8_in0.mv, self._b8_in2.mv
        in0_addr, in2_addr = self._b8_in0.addr, self._b8_in2.addr
        base_pos = session.next_pos
        clib = self._c_lib
        for i in range(m):
            tok_id = batch_toks[i]
            pos_i = base_pos + i
            if clib is not None and in0_addr:
                self.embed.write_c4_to_addr(tok_id, in0_addr, in0_mv, i * _HIDDEN_BYTES)
            else:
                in0_mv[i * _HIDDEN_BYTES : (i + 1) * _HIDDEN_BYTES] = self.embed.get_c4(tok_id)
            if self._b8_rope_pos[i] != pos_i:
                if clib is not None and in2_addr:
                    self.rope.write_into_slots_addr(in2_addr, in2_mv, (i * _ROPE_BYTES,), pos_i)
                else:
                    self.rope.write_into(in2_mv, i * _ROPE_BYTES, pos_i)
                self._b8_rope_pos[i] = pos_i
        # Causal chain is a degenerate tree with parents = [-1, 0, 1, ..., m-2]
        self._fill_tree_masks(self._b8_in1, session.tail_len, tuple(range(-1, m - 1)), scatter_base=s_base)

        dt_verify = self.verify_b8.execute()
        targets, dt_head = self.head_b8.argmax_from_mmz_buf(self._b8_o2, m)
        return targets, dt_verify, dt_head

    # ------------------------------------------------------------------
    # Chat Formatting & Multi-Turn Session Management (Exact MiniCPM5 Template!)
    # ------------------------------------------------------------------

    def _render_turn_delta(self, session: PagedSession, user_text: str) -> List[int]:
        """Build exact MiniCPM5 wire token IDs for Turn 1 (cold or warm static prefix) or Turn 2..N."""
        is_first_user = not any(m["role"] == "user" for m in session.messages)
        if is_first_user:
            parts = ["<s>"]
            if session.messages and session.messages[0]["role"] == "system":
                parts.extend(("<|im_start|>system\n", session.messages[0]["content"], "<|im_end|>\n"))
            parts.extend((
                "<|im_start|>user\n", user_text, "<|im_end|>\n",
                "<|im_start|>assistant\n<think>\n\n</think>\n\n",
            ))
            full_ids = self.tokenizer.encode("".join(parts), add_special_tokens=False).ids
            # If a static system prefix is already loaded in KV, strip its exact token prefix (BPE-safe!)
            n_res = len(session.resident_tokens)
            if session.next_pos > 0 and n_res > 0 and full_ids[:n_res] == session.resident_tokens:
                return full_ids[n_res:]
            return full_ids
        prefix = "\n" if (session.resident_tokens and session.resident_tokens[-1] == IM_END_ID) else "<|im_end|>\n"
        text = (
            f"{prefix}<|im_start|>user\n{user_text}<|im_end|>\n"
            "<|im_start|>assistant\n<think>\n\n</think>\n\n"
        )
        delta = self.tokenizer.encode(text, add_special_tokens=False).ids
        pending = getattr(session, "_pending_tail_tok", None)
        if pending is not None and pending not in EOS_IDS:
            delta = [pending] + delta
        return delta

    def register_static_prefix(
        self,
        prefix_id: str,
        prefix_token_ids: Optional[Sequence[int]] = None,
        system_prompt: Optional[str] = None,
    ) -> dict:
        """Pre-populate and pin a reusable dual-KV (24L target + 1L EAGLE) static prefix cache!

        Supports BOTH sub-page prefixes (e.g. 810-token camera system prompt inside Page 0)
        AND multi-page prefixes (>1,023 tokens: sealed pages are zero-copy refcounted; only the
        partial tail page is copied via C `fast_copy_kv_24l` / `fast_copy_kv_1l`!).
        """
        if prefix_id in self._static_prefixes:
            self.unregister_static_prefix(prefix_id)
        if prefix_token_ids is None:
            assert system_prompt is not None, "Provide either prefix_token_ids or system_prompt"
            raw = f"<s><|im_start|>system\n{system_prompt}<|im_end|>\n"
            tok_ids = list(self.tokenizer.encode(raw, add_special_tokens=False).ids)
        else:
            tok_ids = list(prefix_token_ids)
        assert len(tok_ids) >= 1

        pin_sid = f"__static_prefix__{prefix_id}"
        psess = self.create_session(pin_sid, system_prompt=system_prompt)
        pf = self._prefill_turn_delta(psess, tok_ids)
        self._static_prefixes[prefix_id] = {
            "pin_sid": pin_sid,
            "system_prompt": system_prompt,
            "tokens": tok_ids,
            "prefill_stats": pf,
        }
        return {
            "prefix_id": prefix_id,
            "prefix_tokens": len(tok_ids),
            "target_pages": len(psess.page_table),
            "target_tail_len": psess.tail_len,
            "eagle_enabled": self.eagle_drafter is not None,
            "prefill_wall_ms": pf["prefill_wall_ms"],
        }

    def unregister_static_prefix(self, prefix_id: str) -> None:
        rec = self._static_prefixes.pop(prefix_id, None)
        if rec is not None:
            self.close_session(rec["pin_sid"])

    def create_session_from_prefix(self, session_id: str, prefix_id: str) -> Tuple[PagedSession, float]:
        """Clone a pinned static prefix into a fresh session (zero-copy sealed pages + C burst tail copy).

        Returns `(session, copy_ms)` ready for immediate incremental user-query prefill!
        """
        rec = self._static_prefixes[prefix_id]
        psess = self.sessions[rec["pin_sid"]]
        t0 = time.perf_counter()

        sess = self.create_session(session_id, system_prompt=rec["system_prompt"])
        # 1) Clone 24L target page table: zero-copy refcount sealed pages, C burst-copy unsealed tail page!
        sealed_pids = list(psess.page_table[:-1])
        for spid in sealed_pids:
            self.pool.retain_page(spid)
        tail_pid = self.pool.alloc_page()
        if psess.tail_len > 0:
            self.pool.copy_page_kv(psess.page_table[-1], tail_pid, valid_slots=psess.tail_len)
        sess.page_table = sealed_pids + [tail_pid]
        sess.page_hashes = list(psess.page_hashes)
        sess.tail_len = psess.tail_len
        sess.next_pos = psess.next_pos
        sess.resident_tokens = list(psess.resident_tokens)
        sess.last_hidden_c4 = psess.last_hidden_c4
        sess.rendered_prefix_len = len(sess.resident_tokens)
        # Auto-pin all full/active prefix pages (e.g. 4 pages for 4K sys prompt, 8 pages for 8K sys prompt)
        # so sliding-window eviction at 17K+ NEVER evicts the customer's fixed system prompt!
        if getattr(self, "auto_pin_prefix_pages", True):
            prefix_pages = len(psess.page_table) if psess.tail_len > 0 else len(sealed_pids)
            sess.pinned_sink_pages = min(max(1, self.max_active_pages - 2), max(self.sink_pages, prefix_pages))
        self._drafters[session_id].extend(psess.resident_tokens)

        # 2) Clone 1L EAGLE KV page table (if enabled & synced)!
        if self.eagle_drafter is not None and rec["pin_sid"] in self.eagle_drafter.sessions:
            esrc = self.eagle_drafter.sessions[rec["pin_sid"]]
            edst = self.eagle_drafter.sessions[session_id]
            if esrc.synced and esrc.page_table:
                e_sealed = list(esrc.page_table[:-1])
                for epid in e_sealed:
                    self.eagle_drafter.pool.retain_page(epid)
                e_tail = self.eagle_drafter.pool.alloc_page()
                if esrc.tail_len > 0:
                    self.eagle_drafter.pool.copy_page_kv(esrc.page_table[-1], e_tail, valid_slots=esrc.tail_len)
                edst.page_table = e_sealed + [e_tail]
                edst.page_hashes = list(esrc.page_hashes)
                edst.tail_len = esrc.tail_len
                edst.next_pos = esrc.next_pos
                edst.resident_tokens = list(esrc.resident_tokens)
                edst.last_h_c4 = esrc.last_h_c4
                edst.pending_pairs = list(esrc.pending_pairs)
                edst.synced = True
            else:
                edst.last_h_c4 = esrc.last_h_c4
                edst.synced = esrc.synced

        copy_ms = (time.perf_counter() - t0) * 1000.0
        return sess, copy_ms

    def save_static_prefix(self, prefix_id: str, path: str | Path, model_tag: str = "") -> dict:
        """Persist a registered multi-page S8 static prefix (24L target + <=3-page 1L EAGLE) to disk (`PKV2`)."""
        t0 = time.perf_counter()
        rec = self._static_prefixes[prefix_id]
        psess = self.sessions[rec["pin_sid"]]
        ps = getattr(self, "page_slots", PAGE_SLOTS)
        assert psess.last_hidden_c4 is not None

        tok_ids = list(rec["tokens"])
        tok_sha = hashlib.sha256(struct.pack(f"<{len(tok_ids)}I", *tok_ids)).hexdigest()
        t_n_pages = len(psess.page_table)
        t_valid_slots = [ps] * (t_n_pages - 1) + [psess.tail_len]

        has_eagle = self.eagle_drafter is not None and rec["pin_sid"] in self.eagle_drafter.sessions
        esrc = self.eagle_drafter.sessions[rec["pin_sid"]] if has_eagle else None
        e_n_pages = len(esrc.page_table) if (esrc is not None and esrc.page_table) else 0
        e_valid_slots = ([ps] * (e_n_pages - 1) + [esrc.tail_len]) if e_n_pages > 0 else []
        e_has_last_h = bool(esrc is not None and esrc.last_h_c4 is not None)
        e_pending = list(esrc.pending_pairs) if esrc is not None else []

        # Stream-compute payload chunks & SHA-256 integrity digest
        h = hashlib.sha256()
        chunks: List[bytes] = []
        def _add(b: bytes):
            h.update(b)
            chunks.append(b)

        _add(bytes(psess.last_hidden_c4))
        for pid, vs in zip(psess.page_table, t_valid_slots):
            k_raw, v_raw = self.pool.read_page_kv_raw(pid, valid_slots=vs)
            _add(k_raw)
            _add(v_raw)

        if has_eagle and esrc is not None:
            if e_has_last_h:
                assert esrc.last_h_c4 is not None
                _add(bytes(esrc.last_h_c4))
            for pid, vs in zip(esrc.page_table, e_valid_slots):
                ek_raw, ev_raw = self.eagle_drafter.pool.read_page_kv_raw(pid, valid_slots=vs)
                _add(ek_raw)
                _add(ev_raw)
            for hb, etok in e_pending:
                hb_b = ctypes.string_at(hb, _HIDDEN_BYTES) if isinstance(hb, int) else bytes(hb)
                _add(hb_b)
                _add(struct.pack("<I", int(etok)))

        meta = {
            "format": "PKV2",
            "page_slots": ps,
            "model_tag": model_tag,
            "prefix_id": prefix_id,
            "system_prompt": rec["system_prompt"],
            "prefix_tokens": tok_ids,
            "prefix_sha256": tok_sha,
            "target_valid_slots": t_valid_slots,
            "target_next_pos": psess.next_pos,
            "target_page_hashes_hex": [bh.hex() for bh in psess.page_hashes],
            "has_eagle": has_eagle,
            "eagle_synced": bool(esrc.synced) if esrc is not None else False,
            "eagle_valid_slots": e_valid_slots,
            "eagle_next_pos": esrc.next_pos if esrc is not None else 0,
            "eagle_resident_tokens": list(esrc.resident_tokens) if esrc is not None else [],
            "eagle_page_hashes_hex": [bh.hex() for bh in esrc.page_hashes] if esrc is not None else [],
            "eagle_has_last_h": e_has_last_h,
            "eagle_pending_count": len(e_pending),
            "payload_sha256": h.hexdigest(),
        }
        meta_bytes = json.dumps(meta, separators=(",", ":")).encode("utf-8")
        out_path = Path(path)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        with open(out_path, "wb") as f:
            f.write(b"PKV2")
            f.write(struct.pack("<I", len(meta_bytes)))
            f.write(meta_bytes)
            for c in chunks:
                if c:
                    f.write(c)
        save_ms = (time.perf_counter() - t0) * 1000.0
        return {
            "path": str(out_path),
            "bytes": out_path.stat().st_size,
            "prefix_tokens": len(tok_ids),
            "target_pages": t_n_pages,
            "eagle_pages": e_n_pages,
            "payload_sha256": meta["payload_sha256"],
            "save_ms": round(save_ms, 2),
        }

    def load_static_prefix(
        self,
        prefix_id: str,
        path: str | Path,
        expected_model_tag: Optional[str] = None,
        verify_sha256: bool = True,
    ) -> dict:
        """Restore a persisted multi-page S8 static prefix (`PKV2`) straight into MMZ (`<0.3s` cold boot!)."""
        t0 = time.perf_counter()
        ps = getattr(self, "page_slots", PAGE_SLOTS)
        with open(path, "rb") as f:
            magic = f.read(4)
            if magic != b"PKV2":
                raise ValueError(f"Invalid prefix cache magic {magic!r} in {path}")
            (meta_len,) = struct.unpack("<I", f.read(4))
            meta = json.loads(f.read(meta_len).decode("utf-8"))
            if int(meta["page_slots"]) != ps:
                raise ValueError(f"Prefix cache page_slots={meta['page_slots']} != engine page_slots={ps}")
            if expected_model_tag is not None and meta.get("model_tag", "") != expected_model_tag:
                raise ValueError(f"Prefix cache model_tag={meta.get('model_tag')!r} != {expected_model_tag!r}")

            if verify_sha256:
                payload_start = f.tell()
                vh = hashlib.sha256()
                while True:
                    chunk = f.read(1 << 20)
                    if not chunk:
                        break
                    vh.update(chunk)
                if vh.hexdigest() != meta["payload_sha256"]:
                    raise ValueError(f"Prefix cache SHA-256 mismatch in {path}!")
                f.seek(payload_start)

            def _read(n: int) -> bytes:
                b = f.read(n)
                if len(b) != n:
                    raise IOError(f"Truncated prefix cache {path}: wanted {n}, got {len(b)}")
                return b

            if prefix_id in self._static_prefixes:
                self.unregister_static_prefix(prefix_id)
            pin_sid = f"__static_prefix__{prefix_id}"
            psess = self.create_session(pin_sid, system_prompt=meta.get("system_prompt"))

            tok_ids = list(meta["prefix_tokens"])
            t_valid_slots = list(meta["target_valid_slots"])
            t_hashes = [bytes.fromhex(hx) for hx in meta["target_page_hashes_hex"]]
            psess.last_hidden_c4 = _read(_HIDDEN_BYTES)
            psess.page_table = []
            psess.page_hashes = []

            for i, vs in enumerate(t_valid_slots):
                n_bytes = (LAYERS * self.pool.layer_kv_bytes_s8) if vs == ps else (CHANNELS * vs * 128)
                k_raw = _read(n_bytes)
                v_raw = _read(n_bytes)
                pid = self.pool.alloc_page()
                self.pool.write_page_kv_raw(pid, k_raw, v_raw, valid_slots=vs)
                is_sealed = i < len(t_valid_slots) - 1
                if is_sealed:
                    parent_h = psess.page_hashes[-1] if psess.page_hashes else _ZERO_HASH
                    pg_toks = tok_ids[i * ps : (i + 1) * ps]
                    canon_pid, bh, _ = self.pool.seal_page(pid, parent_h, pg_toks)
                    if i < len(t_hashes):
                        assert bh == t_hashes[i], "Target page hash mismatch on disk prefix load!"
                    psess.page_table.append(canon_pid)
                    psess.page_hashes.append(bh)
                else:
                    psess.page_table.append(pid)

            psess.tail_len = t_valid_slots[-1] if t_valid_slots else 0
            psess.next_pos = int(meta["target_next_pos"])
            psess.resident_tokens = list(tok_ids)
            psess.rendered_prefix_len = len(tok_ids)

            if meta.get("has_eagle"):
                e_has_last = bool(meta.get("eagle_has_last_h"))
                e_last_h = _read(_HIDDEN_BYTES) if e_has_last else None
                e_valid_slots = list(meta.get("eagle_valid_slots", []))
                e_hashes = [bytes.fromhex(hx) for hx in meta.get("eagle_page_hashes_hex", [])]
                e_kv_blobs = []
                for vs in e_valid_slots:
                    eb = (self.eagle_drafter.pool.layer_kv_bytes_s8 if (self.eagle_drafter is not None and vs == ps) else (2 * vs * 128))
                    e_kv_blobs.append((_read(eb), _read(eb), vs))
                e_pending = []
                for _ in range(int(meta.get("eagle_pending_count", 0))):
                    hb = _read(_HIDDEN_BYTES)
                    (etok,) = struct.unpack("<I", _read(4))
                    e_pending.append((hb, etok))

                if self.eagle_drafter is not None and pin_sid in self.eagle_drafter.sessions:
                    edst = self.eagle_drafter.sessions[pin_sid]
                    edst.page_table = []
                    edst.page_hashes = list(e_hashes)
                    for i, (ek_raw, ev_raw, vs) in enumerate(e_kv_blobs):
                        epid = self.eagle_drafter.pool.alloc_page()
                        self.eagle_drafter.pool.write_page_kv_raw(epid, ek_raw, ev_raw, valid_slots=vs)
                        is_sealed = i < len(e_kv_blobs) - 1
                        if is_sealed:
                            pg = self.eagle_drafter.pool.pages[epid]
                            pg.sealed = True
                            pg.token_count = ps
                            if i < len(e_hashes):
                                pg.block_hash = e_hashes[i]
                                self.eagle_drafter.pool.hash_to_pid[e_hashes[i]] = epid
                        edst.page_table.append(epid)
                    edst.tail_len = e_valid_slots[-1] if e_valid_slots else 0
                    edst.next_pos = int(meta.get("eagle_next_pos", 0))
                    edst.resident_tokens = list(meta.get("eagle_resident_tokens", []))
                    edst.last_h_c4 = e_last_h
                    edst.pending_pairs = e_pending
                    edst.synced = bool(meta.get("eagle_synced", True))

        load_ms = (time.perf_counter() - t0) * 1000.0
        self._static_prefixes[prefix_id] = {
            "pin_sid": pin_sid,
            "system_prompt": meta.get("system_prompt"),
            "tokens": tok_ids,
            "prefill_stats": {"loaded_from_disk_ms": round(load_ms, 2)},
        }
        return {
            "prefix_id": prefix_id,
            "prefix_tokens": len(tok_ids),
            "target_pages": len(psess.page_table),
            "target_tail_len": psess.tail_len,
            "eagle_loaded": bool(meta.get("has_eagle") and self.eagle_drafter is not None),
            "load_wall_ms": round(load_ms, 2),
        }

    def reset_session_to_prefix(self, session_id: str, prefix_id: str) -> Tuple[PagedSession, float]:
        """Reset an existing prefix-cloned session back to its static prefix state in-place!

        When the session stayed inside the prefix's unsealed tail page (e.g. single-turn camera
        commands under 1,023 total tokens), slots `0 .. prefix_tail_len - 1` were NEVER modified,
        so resetting `tail_len` / `next_pos` in-place takes **`< 0.1 ms` (ZERO KV copy!)** instead
        of re-copying 10 MiB of MMZ (`~78 ms`). If the tail page was sealed (>1,023 tokens) or the
        session does not yet hold the prefix's pages, transparently falls back to
        `create_session_from_prefix`!
        """
        rec = self._static_prefixes[prefix_id]
        psess = self.sessions[rec["pin_sid"]]
        sess = self.sessions.get(session_id)
        n_sealed = len(psess.page_table) - 1
        t0 = time.perf_counter()

        can_reuse_target = (
            sess is not None
            and len(sess.page_table) >= len(psess.page_table)
            and sess.page_table[:n_sealed] == psess.page_table[:n_sealed]
            and sess.page_table[n_sealed] != psess.page_table[n_sealed]
            and not self.pool.pages[sess.page_table[n_sealed]].sealed
            and self.pool.pages[sess.page_table[n_sealed]].token_count >= psess.tail_len
            and sess.resident_tokens[: len(psess.resident_tokens)] == psess.resident_tokens
        )

        eagle_ok = True
        esrc = edst = None
        e_sealed = 0
        if self.eagle_drafter is not None and rec["pin_sid"] in self.eagle_drafter.sessions:
            esrc = self.eagle_drafter.sessions[rec["pin_sid"]]
            edst = self.eagle_drafter.sessions.get(session_id)
            e_sealed = max(0, len(esrc.page_table) - 1)
            eagle_ok = (
                esrc.synced
                and edst is not None
                and edst.synced
                and len(edst.page_table) >= len(esrc.page_table)
                and edst.page_table[:e_sealed] == esrc.page_table[:e_sealed]
                and edst.page_table[e_sealed] != esrc.page_table[e_sealed]
                and not self.eagle_drafter.pool.pages[edst.page_table[e_sealed]].sealed
                and self.eagle_drafter.pool.pages[edst.page_table[e_sealed]].token_count >= esrc.tail_len
                and edst.resident_tokens[: len(esrc.resident_tokens)] == esrc.resident_tokens
            )

        if not (can_reuse_target and eagle_ok):
            return self.create_session_from_prefix(session_id, prefix_id)

        assert sess is not None
        # Release any extra pages allocated beyond the prefix's tail page
        for extra_pid in sess.page_table[len(psess.page_table) :]:
            self.pool.release_page(extra_pid)
        sess.page_table = sess.page_table[: len(psess.page_table)]
        sess.page_hashes = list(psess.page_hashes)
        sess.tail_len = psess.tail_len
        sess.next_pos = psess.next_pos
        sess.resident_tokens = list(psess.resident_tokens)
        sess.last_hidden_c4 = psess.last_hidden_c4
        sess.rendered_prefix_len = len(sess.resident_tokens)
        sess._pending_tail_tok = None
        sess.messages = [{"role": "system", "content": rec["system_prompt"]}] if rec["system_prompt"] else []
        self.pool.pages[sess.page_table[-1]].token_count = psess.tail_len

        drafter = self._drafters[session_id]
        n_pre = len(psess.resident_tokens)
        if len(drafter.tokens) >= n_pre and drafter.tokens[:n_pre] == psess.resident_tokens:
            drafter.truncate(n_pre)
        else:
            drafter.reset()
            drafter.extend(psess.resident_tokens)

        if esrc is not None and edst is not None and self.eagle_drafter is not None:
            for extra_epid in edst.page_table[len(esrc.page_table) :]:
                self.eagle_drafter.pool.release_page(extra_epid)
            edst.page_table = edst.page_table[: len(esrc.page_table)]
            edst.page_hashes = list(esrc.page_hashes)
            edst.tail_len = esrc.tail_len
            edst.next_pos = esrc.next_pos
            edst.resident_tokens = list(esrc.resident_tokens)
            edst.last_h_c4 = esrc.last_h_c4
            edst.pending_pairs = list(esrc.pending_pairs)
            edst.synced = True
            self.eagle_drafter.pool.pages[edst.page_table[-1]].token_count = esrc.tail_len

        reset_ms = (time.perf_counter() - t0) * 1000.0
        return sess, reset_ms

    def create_session(self, session_id: str, system_prompt: Optional[str] = None) -> PagedSession:
        if session_id in self.sessions:
            self.close_session(session_id)
        sess = PagedSession(session_id=session_id, page_slots=getattr(self, "page_slots", PAGE_SLOTS))
        sess._pending_tail_tok = None
        if system_prompt:
            sess.messages.append({"role": "system", "content": system_prompt})
        self.sessions[session_id] = sess
        drafter = PromptLookupDrafter(min_draft=self.spec_min_draft)
        self._drafters[session_id] = drafter
        if self.eagle_drafter is not None:
            self.eagle_drafter.create_session(session_id)
        return sess

    def close_session(self, session_id: str):
        sess = self.sessions.pop(session_id, None)
        self._drafters.pop(session_id, None)
        if self.eagle_drafter is not None:
            self.eagle_drafter.close_session(session_id)
        if sess is not None:
            self.pool.release_session(sess)

    def _prefill_turn_delta(self, session: PagedSession, delta_ids: List[int]) -> dict:
        t0 = time.perf_counter()
        assert len(delta_ids) >= 1

        reused_tail_toks = 0
        cache_hit_pages = 0
        cache_hit_toks = 0
        start_idx = 0

        ps = getattr(self, "page_slots", PAGE_SLOTS)
        if session.next_pos > 0:
            # Seamless Turn 2..N intra-page continuation (ZERO history recompute!)
            reused_tail_toks = len(session.resident_tokens)
            session.tail_reuse_tok_hits += reused_tail_toks
        elif len(delta_ids) > ps:
            # Fresh Turn 1: check Automatic SHA-256 Prefix Cache!
            matched_pids, matched_hashes, matched_toks = self.pool.match_prefix_pages(delta_ids)
            if matched_pids:
                session.page_table = list(matched_pids)
                session.page_hashes = list(matched_hashes)
                new_tail = self.pool.alloc_page()
                session.page_table.append(new_tail)
                session.tail_len = 0
                session.next_pos = matched_toks
                session.resident_tokens = list(delta_ids[:matched_toks])
                cache_hit_pages = len(matched_pids)
                cache_hit_toks = matched_toks
                session.prefix_cache_page_hits += cache_hit_pages
                session.prefix_cache_tok_hits += cache_hit_toks
                start_idx = matched_toks
                if len(session.page_table) > self.max_active_pages:
                    eff_sink = max(self.sink_pages, getattr(session, "pinned_sink_pages", 0))
                    eff_sink = min(eff_sink, max(1, self.max_active_pages - 2))
                    self.pool.evict_session_sliding_window(
                        session, max_active_pages=self.max_active_pages, sink_pages=eff_sink
                    )
                if self.eagle_drafter is not None:
                    self.eagle_drafter.try_match_prefix_pages(session.session_id, delta_ids, matched_toks)

        # Keep PromptLookupDrafter indexed with every token in the prompt/turn!
        drafter = self._drafters[session.session_id]
        if session.next_pos == 0 or len(drafter.tokens) == 0:
            drafter.reset()
            drafter.extend(delta_ids)
        else:
            # Don't double-add pending tail token (already in drafter from previous turn's generation!)
            pending = getattr(session, "_pending_tail_tok", None)
            if pending is not None and pending not in EOS_IDS and delta_ids[0] == pending:
                drafter.extend(delta_ids[1:])
            else:
                drafter.extend(delta_ids)
        session._pending_tail_tok = None

        npu_ms = 0.0
        eagle_pf_ms = 0.0
        b32_chunks = 0
        b8_chunks = 0
        s1_steps = 0
        n_delta = len(delta_ids)
        computed_toks = n_delta - start_idx

        # Track target hidden states for exact 1-layer EAGLE KV prefill `(h_i, e_{i+1})`
        eagle_active = (
            self.eagle_drafter is not None
            and session.session_id in self.eagle_drafter.sessions
            and self.eagle_drafter.sessions[session.session_id].synced
        )
        eagle_prev_h: Optional[bytes] = (
            self.eagle_drafter.sessions[session.session_id].last_h_c4 if eagle_active else None
        )
        eagle_pf_pairs: List[Tuple[bytes, int]] = []

        def _flush_eagle_pf(force: bool = False):
            nonlocal eagle_pf_ms
            if not eagle_active or not eagle_pf_pairs:
                return
            if force or len(eagle_pf_pairs) >= 8:
                n_take = len(eagle_pf_pairs) if force else (len(eagle_pf_pairs) // 8) * 8
                _, dt_e = self.eagle_drafter.commit_pairs(session.session_id, eagle_pf_pairs[:n_take], self.embed)
                eagle_pf_ms += dt_e
                del eagle_pf_pairs[:n_take]

        idx = start_idx
        while idx < n_delta:
            if session.next_pos == 0:
                h_c4, dt = self._step_decode_s1(session, delta_ids[idx])
                npu_ms += dt
                s1_steps += 1
                if eagle_active:
                    if eagle_prev_h is not None:
                        eagle_pf_pairs.append((eagle_prev_h, delta_ids[idx]))
                    eagle_prev_h = h_c4
                idx += 1
                continue

            self._maybe_seal_and_evict(session)
            rem = n_delta - idx
            room = ps - session.tail_len

            if rem >= 32 and room >= 32:
                chunk = delta_ids[idx : idx + 32]
                h_c4, dt = self._step_prefill_chunk(session, chunk)
                npu_ms += dt
                b32_chunks += 1
                if eagle_active:
                    o2_mv = self._b32_o2.mv
                    for ci, ctok in enumerate(chunk):
                        if eagle_prev_h is not None:
                            eagle_pf_pairs.append((eagle_prev_h, ctok))
                        eagle_prev_h = bytes(o2_mv[ci * _HIDDEN_BYTES : (ci + 1) * _HIDDEN_BYTES])
                    _flush_eagle_pf(force=False)
                idx += 32
            elif rem >= 2 or self.decode_s8 is None:
                take = min(8, rem, room)
                chunk = delta_ids[idx : idx + take]
                h_c4, dt, o2_off = self._step_verify_b8_causal(session, chunk)
                npu_ms += dt
                b8_chunks += 1
                if eagle_active:
                    o2_mv = self._b8_o2.mv
                    for ci, ctok in enumerate(chunk):
                        if eagle_prev_h is not None:
                            eagle_pf_pairs.append((eagle_prev_h, ctok))
                        slot_i = o2_off + ci
                        eagle_prev_h = bytes(o2_mv[slot_i * _HIDDEN_BYTES : (slot_i + 1) * _HIDDEN_BYTES])
                    _flush_eagle_pf(force=False)
                idx += take
            else:
                h_c4, dt = self._step_decode_s1(session, delta_ids[idx])
                npu_ms += dt
                s1_steps += 1
                if eagle_active:
                    if eagle_prev_h is not None:
                        eagle_pf_pairs.append((eagle_prev_h, delta_ids[idx]))
                    eagle_prev_h = h_c4
                    _flush_eagle_pf(force=False)
                idx += 1

        if eagle_active:
            _flush_eagle_pf(force=True)
            self.eagle_drafter.sessions[session.session_id].last_h_c4 = eagle_prev_h

        session.rendered_prefix_len = len(session.resident_tokens)
        wall_ms = (time.perf_counter() - t0) * 1000.0
        return {
            "prompt_tokens": len(session.resident_tokens),
            "prefix_cache_hit_pages": cache_hit_pages,
            "prefix_cache_hit_tokens": cache_hit_toks,
            "intra_page_reused_tokens": reused_tail_toks,
            "computed_prefill_tokens": computed_toks,
            "b32_chunks": b32_chunks,
            "b8_chunks": b8_chunks,
            "s1_steps": s1_steps,
            "prefill_npu_ms": round(npu_ms, 2),
            "eagle_prefill_ms": round(eagle_pf_ms, 2),
            "prefill_wall_ms": round(wall_ms, 2),
            "prefill_tok_s": round(computed_toks * 1000.0 / wall_ms, 2) if wall_ms > 0 else 0.0,
        }

    def chat_turn(
        self,
        session_id: str,
        user_text: str,
        max_new_tokens: int = 128,
        spec_mode_override: Optional[str] = None,
        stream_cb=None,
        skip_special_tokens: bool = True,
    ) -> Tuple[str, dict]:
        """Run one full multi-turn exchange with B32/B8 Prefill + Lossless Adaptive Speculative Decoding!"""
        sess = self.sessions[session_id]
        drafter = self._drafters[session_id]
        mode = spec_mode_override or self.spec_mode
        if self.eagle_drafter is not None and self.eagle_drafter.online_cal:
            self.eagle_drafter.reset_online_cal()

        delta_ids = self._render_turn_delta(sess, user_text)
        sess.messages.append({"role": "user", "content": user_text})

        t_turn0 = time.perf_counter()
        pf = self._prefill_turn_delta(sess, delta_ids)

        # First output token from final prompt hidden state!
        assert sess.last_hidden_c4 is not None
        cur_hidden_c4: bytes | memoryview = sess.last_hidden_c4
        cur_tok, first_head_ms = self.head_b8.argmax_from_hidden_bytes(sess.last_hidden_c4)
        ttft_ms = (time.perf_counter() - t_turn0) * 1000.0

        generated: List[int] = []
        if cur_tok not in EOS_IDS:
            generated.append(cur_tok)
            drafter.extend([cur_tok])
            if stream_cb:
                stream_cb(self.tokenizer.decode([cur_tok], skip_special_tokens=skip_special_tokens))

        # Decode loop!
        t_dec0 = time.perf_counter()
        dec_npu_ms = 0.0
        head_ms = first_head_ms
        draft_ms = 0.0
        spec_steps = 0
        medusa_steps = 0
        eagle_steps = 0
        pld_steps = 0
        s1_dec_steps = 0
        spec_proposed = 0
        spec_accepted = 0
        total_emitted_after_first = 0
        medusa_ema = 2.2
        medusa_cooldown = 0
        eagle_track = self.eagle_drafter is not None and session_id in self.eagle_drafter.sessions
        eagle_pending: List[Tuple[bytes, int]] = [(bytes(cur_hidden_c4), cur_tok)] if eagle_track else []

        ps = getattr(self, "page_slots", PAGE_SLOTS)
        while len(generated) < max_new_tokens and cur_tok not in EOS_IDS:
            self._maybe_seal_and_evict(sess)
            room = ps - sess.tail_len
            rem_budget = max_new_tokens - len(generated)
            # verify_b8 scatters H=8 contiguous slots starting at tail_len into TEMP_K_S8 (1024 slots),
            # so require room >= 8 (tail_len <= 1015 for 1023, <= 1016 for 1024) before invoking verify_b8!
            max_k = min(7, room - 1, rem_budget) if room >= 8 else 0

            # Decide drafting source: PromptLookup chain vs EAGLE-NPU Tree vs Medusa-5 Tree vs S1!
            draft: List[int] = []
            tree: Optional[List[Tuple[int, int]]] = None
            used_eagle = False

            if mode in ("eagle_hybrid", "eagle_only") and room >= 8 and max_k >= 1:
                if mode == "eagle_hybrid" and max_k >= self.pld_priority_min:
                    pld_cand = drafter.draft(max_k, min_gram=self.pld_min_gram)
                    if len(pld_cand) >= self.pld_priority_min:
                        draft = pld_cand
                if not draft and self.eagle_drafter is not None and eagle_pending:
                    if self.enable_ema_gate and medusa_cooldown > 0:
                        medusa_cooldown -= 1
                    else:
                        tree = self.eagle_drafter.step_and_draft_tree(
                            session_id,
                            eagle_pending,
                            self.embed,
                            max_nodes=min(7, max_k),
                            target_active_pages=len(sess.page_table),
                        )
                        eagle_pending.clear()
                        draft_ms += self.eagle_drafter.last_draft_ms
                        used_eagle = bool(tree)
            elif mode in ("medusa_hybrid", "medusa_only") and room >= 8 and max_k >= 1:
                if mode == "medusa_hybrid" and max_k >= self.pld_priority_min:
                    pld_cand = drafter.draft(max_k, min_gram=self.pld_min_gram)
                    if len(pld_cand) >= self.pld_priority_min:
                        draft = pld_cand
                if not draft and self.medusa_drafter is not None:
                    if self.enable_ema_gate and medusa_cooldown > 0:
                        medusa_cooldown -= 1
                    else:
                        tree = self.medusa_drafter.draft_tree(
                            cur_hidden_c4, cur_tok, self.embed, max_nodes=min(7, max_k)
                        )
                        draft_ms += self.medusa_drafter.last_draft_ms
            elif mode in ("adaptive", "strict_b8") and max_k >= self.spec_min_draft:
                draft = drafter.draft(max_k)

            use_tree = (tree is not None) and (len(tree) >= 1) and (room >= 8)
            use_verify_b8 = (not use_tree) and (room >= 8) and ((mode == "strict_b8") or (len(draft) >= self.spec_min_draft))

            if use_tree:
                assert tree is not None
                targets, parents, dt_v, dt_h = self._run_verify_b8_tree_step(sess, cur_tok, tree)
                dec_npu_ms += dt_v
                head_ms += dt_h
                spec_steps += 1
                if used_eagle:
                    eagle_steps += 1
                else:
                    medusa_steps += 1
                spec_proposed += len(tree)

                # Exact lossless greedy tree verification (100% W8-identical)!
                path_slots = [0]
                accepted_toks: List[int] = []
                cur_slot = 0
                while True:
                    pred = targets[cur_slot]
                    matched_child = -1
                    for ci, (par, ctok) in enumerate(tree):
                        if par == cur_slot and ctok == pred:
                            matched_child = ci + 1
                            break
                    if matched_child < 0:
                        bonus_tok = pred
                        break
                    accepted_toks.append(pred)
                    path_slots.append(matched_child)
                    cur_slot = matched_child

                tau = len(accepted_toks)
                spec_accepted += tau
                if self.enable_ema_gate:
                    medusa_ema = 0.70 * medusa_ema + 0.30 * (tau + 1)
                    if (medusa_steps + eagle_steps) >= 3 and medusa_ema < self.ema_thresh:
                        medusa_cooldown = self.ema_cooldown_steps
                        medusa_ema = max(medusa_ema, self.ema_thresh + 0.12)
                emitted = accepted_toks + [bonus_tok]

                keep = 0
                hit_eos = False
                for tok in emitted:
                    if tok in EOS_IDS:
                        keep += 1
                        hit_eos = True
                        break
                    if len(generated) + keep >= max_new_tokens:
                        break
                    keep += 1
                if keep == 0:
                    keep = 1
                    hit_eos = True

                # Commit ONLY the accepted winning path slots contiguously into S8 KV pool!
                kept_slots = path_slots[:keep]
                self.pool.scatter_tree_path_kv_s8(
                    sess.page_table[-1], sess.tail_len,
                    self._b8_o0.mv, self._b8_o1.mv,
                    stride_toks=8, path_slots=kept_slots,
                    k_src_addr=self._b8_o0.addr, v_src_addr=self._b8_o1.addr,
                )
                committed_toks = [cur_tok] + emitted[: keep - 1]
                sess.tail_len += keep
                sess.next_pos += keep
                sess.resident_tokens.extend(committed_toks)

                if eagle_track:
                    clib = self._c_lib
                    if clib is not None and self._b8_o2.addr and self.eagle_drafter is not None and len(eagle_pending) + keep <= 16:
                        base_ci = len(eagle_pending)
                        c_addrs = self.eagle_drafter._commit_pool_addrs
                        o2_addr = self._b8_o2.addr
                        for j_ci, (si, etok) in enumerate(zip(kept_slots, emitted[:keep])):
                            dst_a = c_addrs[base_ci + j_ci]
                            clib.fast_copy_u64(dst_a, o2_addr + si * _HIDDEN_BYTES, _HIDDEN_BYTES)
                            eagle_pending.append((dst_a, etok))
                    else:
                        o2_mv = self._b8_o2.mv
                        for si, etok in zip(kept_slots, emitted[:keep]):
                            eagle_pending.append((bytes(o2_mv[si * _HIDDEN_BYTES : (si + 1) * _HIDDEN_BYTES]), etok))

                new_non_eos = [t for t in emitted[:keep] if t not in EOS_IDS]
                if new_non_eos:
                    generated.extend(new_non_eos)
                    drafter.extend(new_non_eos)
                    total_emitted_after_first += len(new_non_eos)
                    if stream_cb:
                        stream_cb(self.tokenizer.decode(new_non_eos, skip_special_tokens=skip_special_tokens))

                last_slot = kept_slots[-1]
                cur_hidden_c4 = self._b8_o2.mv[last_slot * _HIDDEN_BYTES : (last_slot + 1) * _HIDDEN_BYTES]
                cur_tok = emitted[keep - 1]
                if hit_eos:
                    break

            elif use_verify_b8:
                if len(draft) > max_k:
                    draft = draft[:max(0, max_k)]
                batch_toks = [cur_tok] + draft
                targets, dt_v, dt_h = self._run_verify_b8_step(sess, batch_toks)
                dec_npu_ms += dt_v
                head_ms += dt_h
                spec_steps += 1
                pld_steps += 1
                spec_proposed += len(draft)

                # Exact lossless greedy prefix verification!
                tau = 0
                while tau < len(draft) and targets[tau] == draft[tau]:
                    tau += 1
                spec_accepted += tau

                emitted = list(draft[:tau]) + [targets[tau]]
                keep = 0
                hit_eos = False
                for tok in emitted:
                    if tok in EOS_IDS:
                        keep += 1
                        hit_eos = True
                        break
                    if len(generated) + keep >= max_new_tokens:
                        break
                    keep += 1
                if keep == 0:
                    keep = 1
                    hit_eos = True

                self.pool.scatter_chunk_kv_s8(
                    sess.page_table[-1], sess.tail_len,
                    self._b8_o0.mv, self._b8_o1.mv,
                    stride_toks=8, accept_toks=keep,
                    k_src_addr=self._b8_o0.addr, v_src_addr=self._b8_o1.addr,
                )
                committed_toks = [cur_tok] + emitted[: keep - 1]
                sess.tail_len += keep
                sess.next_pos += keep
                sess.resident_tokens.extend(committed_toks)

                if eagle_track:
                    clib = self._c_lib
                    if clib is not None and self._b8_o2.addr and self.eagle_drafter is not None and len(eagle_pending) + keep <= 16:
                        base_ci = len(eagle_pending)
                        c_addrs = self.eagle_drafter._commit_pool_addrs
                        o2_addr = self._b8_o2.addr
                        for si in range(keep):
                            dst_a = c_addrs[base_ci + si]
                            clib.fast_copy_u64(dst_a, o2_addr + si * _HIDDEN_BYTES, _HIDDEN_BYTES)
                            eagle_pending.append((dst_a, emitted[si]))
                    else:
                        o2_mv = self._b8_o2.mv
                        for si in range(keep):
                            eagle_pending.append((bytes(o2_mv[si * _HIDDEN_BYTES : (si + 1) * _HIDDEN_BYTES]), emitted[si]))

                new_non_eos = [t for t in emitted[:keep] if t not in EOS_IDS]
                if new_non_eos:
                    generated.extend(new_non_eos)
                    drafter.extend(new_non_eos)
                    total_emitted_after_first += len(new_non_eos)
                    if stream_cb:
                        stream_cb(self.tokenizer.decode(new_non_eos, skip_special_tokens=skip_special_tokens))

                last_slot = keep - 1
                cur_hidden_c4 = self._b8_o2.mv[last_slot * _HIDDEN_BYTES : (last_slot + 1) * _HIDDEN_BYTES]
                cur_tok = emitted[keep - 1]
                if hit_eos:
                    break
            else:
                # Single-token Native-S8 Decode (`decode_paged16k_s8.om` + `head_flat_b8.om`)!
                h_c4, dt_d = self._step_decode_s1(sess, cur_tok)
                dec_npu_ms += dt_d
                s1_dec_steps += 1
                cur_hidden_c4 = h_c4
                nxt, dt_h = self.head_b8.argmax_from_hidden_bytes(h_c4)
                head_ms += dt_h
                cur_tok = nxt
                if eagle_track:
                    eagle_pending.append((bytes(h_c4), cur_tok))
                if cur_tok in EOS_IDS:
                    break
                generated.append(cur_tok)
                drafter.extend([cur_tok])
                total_emitted_after_first += 1
                if stream_cb:
                    stream_cb(self.tokenizer.decode([cur_tok], skip_special_tokens=skip_special_tokens))

        # Keep EAGLE KV synchronized at turn boundary for seamless Turn 2..N continuation!
        if eagle_track and eagle_pending:
            if len(eagle_pending) > 1:
                self.eagle_drafter.commit_pairs(session_id, eagle_pending[:-1], self.embed)
            last_h = eagle_pending[-1][0]
            self.eagle_drafter.sessions[session_id].last_h_c4 = (
                ctypes.string_at(last_h, _HIDDEN_BYTES) if isinstance(last_h, int) else last_h
            )

        dec_wall_ms = (time.perf_counter() - t_dec0) * 1000.0
        raw_text = self.tokenizer.decode(generated, skip_special_tokens=False)
        reply = self.tokenizer.decode(generated, skip_special_tokens=skip_special_tokens)
        sess.messages.append({"role": "assistant", "content": reply})
        # Remember final uncommitted token (non-EOS if max_new_tokens hit before EOS) for seamless Turn 2!
        sess._pending_tail_tok = None if (cur_tok in EOS_IDS) else cur_tok
        sess.rendered_prefix_len = len(sess.resident_tokens)

        n_gen = len(generated)
        total_steps = spec_steps + s1_dec_steps
        metrics = {
            **pf,
            "spec_mode": mode,
            "generated_tokens": n_gen,
            "generated_ids": list(generated),
            "raw_text": raw_text,
            "ttft_ms": round(ttft_ms, 2),
            "decode_wall_ms": round(dec_wall_ms, 2),
            "decode_npu_ms": round(dec_npu_ms, 2),
            "head_ms": round(head_ms, 2),
            "draft_ms": round(draft_ms, 2),
            "decode_tok_s": round(total_emitted_after_first * 1000.0 / dec_wall_ms, 2) if dec_wall_ms > 0 and total_emitted_after_first > 0 else 0.0,
            "overall_gen_tok_s": round(n_gen * 1000.0 / (dec_wall_ms + first_head_ms), 2) if n_gen > 0 else 0.0,
            "spec_steps": spec_steps,
            "medusa_steps": medusa_steps,
            "eagle_steps": eagle_steps,
            "pld_steps": pld_steps,
            "s1_decode_steps": s1_dec_steps,
            "spec_proposed": spec_proposed,
            "spec_accepted": spec_accepted,
            "mean_tokens_per_step": round(total_emitted_after_first / total_steps, 2) if total_steps > 0 else 1.0,
            "mean_spec_tokens_per_step": round((spec_accepted + spec_steps) / spec_steps, 2) if spec_steps > 0 else 0.0,
            "active_pages": sess.active_pages,
            "active_tokens": sess.active_tokens,
            "next_pos": sess.next_pos,
            "evicted_pages_total": sess.total_evicted_pages,
            "mmz_used_mb": round(read_mmz_used_mb(), 2),
        }
        return reply, metrics

    def close(self):
        for pid in list(self._static_prefixes.keys()):
            self.unregister_static_prefix(pid)
        for sid in list(self.sessions.keys()):
            self.close_session(sid)
        if self.eagle_drafter is not None:
            self.eagle_drafter.close()
        if self.medusa_drafter is not None:
            self.medusa_drafter.close()
        self.head_b8.close()
        if self.prefill_model is not None:
            self.prefill_model.unload()
        if self.decode_s8 is not None:
            self.decode_s8.unload()
        self.verify_b8.unload()
        if self.prefill_b32 is not self.verify_b8:
            self.prefill_b32.unload()
        for b in self._extra_bufs:
            b.free()
        self.pool.free()
        self.embed.close()
        self.rt.close()


def build_arg_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(
        description="MiniCPM5-1B Native-S8 PagedAttention + B32 Prefill + EAGLE-NPU / PLD Speculative Engine"
    )
    ap.add_argument("--prompt", type=str, default=None, help="Single-turn prompt; omit or pass --chat for interactive REPL.")
    ap.add_argument("--chat", action="store_true", help="Interactive multi-turn chat REPL with prefix cache.")
    ap.add_argument("--max-new-tokens", type=int, default=128)
    ap.add_argument(
        "--spec-mode",
        choices=("eagle_hybrid", "eagle_only", "adaptive", "strict_b8", "off"),
        default="eagle_hybrid",
    )
    ap.add_argument("--model-dir", type=str, default=_PAGED_MODEL_DIR, help="Directory holding paged/EAGLE .om files & scales.")
    ap.add_argument("--base-root", type=str, default=os.environ.get("PICO_MINICPM5_ROOT", "/opt/pico-minicpm5"), help="Base deployment dir holding models/prefill.om and assets/.")
    ap.add_argument("--eagle-variant", choices=("w4", "hybrid", "w8"), default="w4")
    ap.add_argument("--eagle-depth", type=int, default=6)
    ap.add_argument(
        "--eagle-depth-min-ps",
        type=str,
        default="0.65,0.52,0.58,0.62,0.66",
        help="Comma-separated per-depth optimal-stopping thresholds for d=2..max_depth (pass 'none' to disable).",
    )
    ap.add_argument("--no-eagle-context-adaptive", action="store_true", help="Disable page-count-aware dynamic EAGLE depth/width scaling.")
    ap.add_argument("--eagle-max-pages", type=int, default=None, help="Cap EAGLE active KV pages (e.g. 3 for 3-page local window).")
    ap.add_argument("--eagle-min-node-p", type=float, default=0.0, help="Prune tail tree nodes below cum_prob (shrinks V2 active_b dynamically).")
    ap.add_argument("--pld-min-gram", type=int, default=3, help="Minimum n-gram match size for PLD priority in hybrid modes.")
    ap.add_argument("--enable-ema-gate", action="store_true", help="Enable EMA low-acceptance auto-throttle.")
    ap.add_argument("--no-decode-s1", action="store_true", help="Skip loading decode_paged16k_s8.om (~655 MiB MMZ saved; routes S1 through verify_b8).")
    ap.add_argument("--v2", action="store_true", help="Load V2 1024-slot lossless *_v2.om model files from --model-dir.")
    ap.add_argument("--v3", action="store_true", help="Load V3 Single-OM P-D Unified + zero-copy *_v3.om models from --model-dir.")
    ap.add_argument("--pd-unified", action="store_true", help="Share one P-D unified .om handle for both Prefill-B32 and Verify-B8 (-685 MiB MMZ).")
    ap.add_argument("--bos-cache", type=str, default=None, help="Path to 36 KiB offline BOS1 pos=0 cache file (eliminates 704 MiB prefill.om boot spike).")
    ap.add_argument("--v3-online-cal", action="store_true", help="Enable V3 online-calibrated throughput-optimal bucket selection (b=1..8).")
    ap.add_argument("--max-pool-pages", type=int, default=18)
    ap.add_argument("--max-active-pages", type=int, default=16)
    return ap


def main(argv: Optional[Sequence[str]] = None) -> int:
    args = build_arg_parser().parse_args(argv)
    mdir = args.model_dir
    broot = args.base_root
    use_eagle = args.spec_mode in ("eagle_hybrid", "eagle_only")
    use_v3 = bool(args.v3)
    suf = "_v3" if use_v3 else ("_v2" if args.v2 else "")
    eagle_om = os.path.join(mdir, f"eagle_b8_s8_{args.eagle_variant}{suf}.om") if use_eagle else None
    depth_min_ps = (
        tuple(float(x.strip()) for x in args.eagle_depth_min_ps.split(",") if x.strip())
        if (args.eagle_depth_min_ps and args.eagle_depth_min_ps.strip().lower() != "none")
        else None
    )
    use_pd_unified = bool(args.pd_unified or use_v3)
    if use_pd_unified:
        pd_om = os.path.join(mdir, f"pd_unified_paged16k_s8{suf or '_v3'}.om")
        verify_om = pd_om
        prefill_b32_om = pd_om
        decode_om = None
    else:
        verify_om = os.path.join(mdir, f"verify_b8_paged16k_s8{suf}.om")
        prefill_b32_om = os.path.join(mdir, f"prefill_b32_paged16k_s8{suf}.om")
        decode_om = None if args.no_decode_s1 else os.path.join(mdir, f"decode_paged16k_s8{suf}.om")
    bos_cache = args.bos_cache
    if bos_cache is None and use_v3:
        cand = os.path.join(mdir, "bos_pos0.bin")
        if os.path.exists(cand):
            bos_cache = cand
    eng = MiniCPM5S8ComboEngine(
        decode_s8_om=decode_om,
        verify_b8_om=verify_om,
        prefill_b32_om=prefill_b32_om,
        head_b8_om=os.path.join(mdir, "head_flat_b8.om"),
        prefill_om=None if bos_cache else os.path.join(broot, "models", "prefill.om"),
        bos_cache_bin=bos_cache,
        scales_json=os.path.join(mdir, "kv_s8_scales.json"),
        embed_bin=os.path.join(broot, "assets", "token_embedding.f16.bin"),
        tokenizer_json=os.path.join(broot, "assets", "tokenizer.json"),
        max_pool_pages=args.max_pool_pages,
        max_active_pages=args.max_active_pages,
        spec_mode=args.spec_mode,
        eagle_om=eagle_om,
        head_draft_om=os.path.join(mdir, "head_draft_30k_w4.om"),
        draft_vocab_bin=os.path.join(mdir, "draft_vocab_ids_30720.bin"),
        eagle_max_active_pages=args.eagle_max_pages,
        eagle_max_depth=args.eagle_depth,
        eagle_depth_min_ps=depth_min_ps,
        eagle_context_adaptive=not args.no_eagle_context_adaptive,
        eagle_min_node_p=args.eagle_min_node_p,
        eagle_online_cal=args.v3_online_cal,
        pld_min_gram=args.pld_min_gram,
        enable_ema_gate=args.enable_ema_gate,
    )
    try:
        eng.create_session("cli")
        if args.prompt is not None and not args.chat:
            reply, m = eng.chat_turn(
                "cli",
                args.prompt,
                max_new_tokens=args.max_new_tokens,
                stream_cb=lambda chunk: print(chunk, end="", flush=True),
            )
            print("\n\nMETRICS:", json.dumps({k: v for k, v in m.items() if k != "generated_ids"}, indent=2))
            return 0

        print("MiniCPM5-1B Native-S8 Paged + EAGLE-NPU REPL (/clear, /quit)")
        while True:
            try:
                user_text = input("\nYou> ").strip()
            except (EOFError, KeyboardInterrupt):
                print()
                break
            if not user_text:
                continue
            if user_text in ("/quit", "/exit"):
                break
            if user_text == "/clear":
                eng.close_session("cli")
                eng.create_session("cli")
                print("[session cleared]")
                continue
            print("Assistant> ", end="", flush=True)
            _, m = eng.chat_turn(
                "cli",
                user_text,
                max_new_tokens=args.max_new_tokens,
                stream_cb=lambda chunk: print(chunk, end="", flush=True),
            )
            print(
                f"\n[ttft={m['ttft_ms']:.1f}ms dec={m['decode_tok_s']:.2f}tok/s "
                f"E={m['mean_tokens_per_step']:.2f} ctx={m['active_tokens']} mmz={m['mmz_used_mb']:.1f}MB]"
            )
        return 0
    finally:
        eng.close()


if __name__ == "__main__":
    raise SystemExit(main())
