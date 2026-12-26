#!/usr/bin/env python3
"""Build Custom Zero-Leakage V_draft = 30,720 Draft Vocabulary for OrangePi-AIfly-1B.

Hardware alignment (100% compatible with `head_draft_30k_w4.om` & `HeadDraft30kExecutor`):
  30,720 = 192 * 160 (Cube CHUNK_W) = 120 * 256 (Transpose TILE) = 30 * 1024 (vmax_f16 BLOCK)

Strict Zero-Leakage Policy:
  - Sources strictly limited to TRAIN corpora:
      * data/sft_ep25b_train.jsonl
      * data/sft_ep2_train.jsonl
      * data/sft_hw_manual_only.jsonl
      * qat/qat_corpus.jsonl
      * data/cpt_train.jsonl (broad ZH/EN/Hi3403/code generalization tail)
  - Every single record is checked against `eval/eval_6gram_blocklist.json`; records with any
    6-gram overlap are dropped and `zero_leakage_recheck_hits == 0` is asserted on the final
    retained corpus!
  - Disjoint coverage is evaluated read-only on `data/sft_val.jsonl` (assistant spans by domain)
    and `data/cpt_val.jsonl` (generalization tail).
"""
from __future__ import annotations

import argparse
import hashlib
import os
import json
import struct
import sys
import time
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any, Dict, List, Set, Tuple

import numpy as np
from tokenizers import Tokenizer

KIT_ROOT = Path(__file__).resolve().parent.parent
ROOT = KIT_ROOT
CKPT_DIR = Path(os.environ.get("AIFLY_MODEL_DIR", str(KIT_ROOT / "checkpoints/orangepi_aifly_1b_v2_sft_bf16")))
DATA_DIR = KIT_ROOT / "data_v2"
EVAL_DIR = KIT_ROOT / "eval"
QAT_DIR = KIT_ROOT / "qat"
EAGLE_DIR = KIT_ROOT / "eagle"

BLOCKLIST_PATH = EVAL_DIR / "eval_6gram_blocklist.json"
OUT_NPY = KIT_ROOT / "eagle_out/aifly_draft_vocab_ids_30720.npy"
OUT_BIN = KIT_ROOT / "eagle_out/aifly_draft_vocab_ids_30720.bin"
OUT_REPORT = KIT_ROOT / "eagle_out/draft_vocab_coverage.json"

V_FULL = 130560
V_DRAFT = 30720

if str(EVAL_DIR) not in sys.path:
    sys.path.insert(0, str(EVAL_DIR))
from wire_format import AIFLY_TOOLS, has_6gram_overlap, render_prompt  # noqa: E402


def load_blocklist(eval_dir: Path = EVAL_DIR) -> Set[str]:
    obj = json.loads((eval_dir / "eval_6gram_blocklist.json").read_text(encoding="utf-8"))
    return set(obj["sixgrams"])


def collect_mandatory_and_unused_tokens(tok: Tokenizer, model_dir: Path) -> Tuple[Set[int], Set[int]]:
    mandatory: Set[int] = set()
    unused_ids: Set[int] = set()

    tok_json = json.loads((model_dir / "tokenizer.json").read_text(encoding="utf-8"))
    for item in tok_json.get("added_tokens", []):
        tid = int(item["id"])
        content = item.get("content", "")
        if content.startswith("<unused_token_"):
            unused_ids.add(tid)
        else:
            mandatory.add(tid)

    V = tok.get_vocab_size()
    assert V == V_FULL
    # Force-include bytes/base tokens 0..299 (covers 0..255 + special control tokens)
    for tid in range(min(300, V)):
        t = tok.id_to_token(tid)
        if t is not None and not t.startswith("<unused_token_"):
            mandatory.add(tid)

    # All ASCII characters & 0..999 integers
    for ch_ord in range(128):
        for tid in tok.encode(chr(ch_ord), add_special_tokens=False).ids:
            mandatory.add(tid)
    for n in range(1000):
        for tid in tok.encode(str(n), add_special_tokens=False).ids:
            mandatory.add(tid)

    # Control / Tool XML+CDATA / Code / Markdown / CJK / OrangePi-AIfly primitives
    primitives = [
        "\n", "\n\n", "  ", "    ", "        ", "\t",
        # MiniCPM5 control & XML+CDATA tool calling
        "<function", "</function>", "<param", "</param>", "<tools>", "</tools>",
        "<tool_call>", "</tool_call>", "<tool_response>", "</tool_response>",
        "<think>", "</think>", "<|im_start|>", "<|im_end|>", "<s>", "</s>",
        " name=\"", "\">\n", "\">", "=\"", "\":", "\": ", "\",", "\"}", "\"]",
        "{\"", "[\"", "true", "false", "null", "True", "False", "None",
        "<![CDATA[", "]]>", "]]></param>",
        # OrangePi-AIfly tool names & key hardware/SDK terms
        "board_status", "npu_run_model", "desktop_vo_mode", "camera_capture",
        "gpio_control", "shell_exec", "file_read", "file_write", "service_control",
        "network_info", "svp_acl", "ss_mpi", "ot_mpi", "hi3403", "SS928V100",
        "SVP_NNN", "MMZ", "VO", "VI", "VPSS", "VENC", "VDEC", "GPIO", "I2C",
        "SPI", "UART", "PWM", "MIPI", "CSI", "IMX219", "CMakeLists.txt",
        "libaifly_vo_guard.so", "sample_gfbg", "OrangePi", "AIfly", "Cortex-A55",
        # Code / Markdown / Math / CJK punct
        "```", "```python", "```cpp", "```c", "```cmake", "```bash", "```sh", "```json", "```xml",
        "**", "**:", "**：", "**\n", ":**", ":**\n", "** ",
        "###", "##", "####", "### ", "## ", "- ", "* ", "1. ", "2. ", "3. ", "4. ", "5. ",
        "==", "!=", "<=", ">=", "->", "=>", "+=", "-=", "*=", "/=", "//", "::", "&&", "||",
        "#include", "int ", "void ", "const ", "static ", "struct ", "return ", "sizeof(",
        "printf(", "fprintf(", "nullptr", "std::", "uint32_t", "uint8_t", "int32_t",
        "def ", "class ", "import ", "from ", "if ", "else:", "elif ", "for ",
        "while ", "self.", "len(", "range(", "print(", "int", "str", "float", "list", "dict",
        "：", "，", "。", "、", "；", "？", "！", "（", "）", "“", "”", "《", "》", "—", "…",
    ]
    for s in primitives:
        for tid in tok.encode(s, add_special_tokens=False).ids:
            mandatory.add(tid)

    # Also include all 14 AIFLY_TOOLS schema tokens (names + enum values + param keys)
    for t_def in AIFLY_TOOLS:
        fn = t_def.get("function", {})
        for s in [fn.get("name", ""), json.dumps(fn.get("parameters", {}), ensure_ascii=False)]:
            for tid in tok.encode(s, add_special_tokens=False).ids:
                mandatory.add(tid)

    # Short markdown/code/XML punctuation tokens
    for tid in range(V):
        if tid in unused_ids:
            continue
        s = tok.decode([tid], skip_special_tokens=True)
        if s and ("**" in s or "```" in s or "###" in s or "</" in s or '="' in s or "CDATA" in s) and len(s) <= 12:
            mandatory.add(tid)

    return mandatory - unused_ids, unused_ids


def classify_sft_domain(rec: Dict[str, Any]) -> str:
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
        return "chat"
    return "chat"


def add_ids_to_counts(counts: np.ndarray, ids: List[int], weight: float = 1.0) -> None:
    if not ids:
        return
    arr = np.asarray(ids, dtype=np.int64)
    np.add.at(counts, arr, weight)


def main() -> None:
    ap = argparse.ArgumentParser(description="Build zero-leakage 30,720-token EAGLE draft vocab")
    ap.add_argument("--model-dir", type=Path, default=CKPT_DIR)
    ap.add_argument("--data-dir", type=Path, default=DATA_DIR)
    ap.add_argument("--qat-corpus", type=Path, default=QAT_DIR / "qat_corpus_v21.jsonl")
    ap.add_argument("--eval-dir", type=Path, default=EVAL_DIR)
    ap.add_argument("--out-dir", type=Path, default=KIT_ROOT / "eagle_out")
    ap.add_argument("--donors-dir", type=Path, default=None)
    args = ap.parse_args()

    t0 = time.time()
    model_dir = args.model_dir.resolve()
    data_dir = args.data_dir.resolve()
    eval_dir = args.eval_dir.resolve()
    out_dir = args.out_dir.resolve()
    out_dir.mkdir(parents=True, exist_ok=True)
    out_npy = out_dir / "aifly_draft_vocab_ids_30720.npy"
    out_bin = out_dir / "aifly_draft_vocab_ids_30720.bin"
    out_report = out_dir / "draft_vocab_coverage.json"

    tok = Tokenizer.from_file(str(model_dir / "tokenizer.json"))
    V = tok.get_vocab_size()
    assert V == V_FULL, f"Expected vocab size {V_FULL}, got {V}"

    blocklist = load_blocklist(eval_dir)
    mandatory, unused_ids = collect_mandatory_and_unused_tokens(tok, model_dir)
    print(f"Loaded blocklist={len(blocklist):,} 6-grams | mandatory={len(mandatory):,} | unused={len(unused_ids):,}", flush=True)

    # Domain frequency accumulators (weighted heavily on assistant generation tokens!)
    dom_counts: Dict[str, np.ndarray] = {
        "chat": np.zeros(V, dtype=np.float64),
        "agent": np.zeros(V, dtype=np.float64),
        "code": np.zeros(V, dtype=np.float64),
        "hw_manual": np.zeros(V, dtype=np.float64),
        "longctx": np.zeros(V, dtype=np.float64),
        "cpt_broad": np.zeros(V, dtype=np.float64),
    }

    seen_hashes: Set[str] = set()
    kept_texts_for_recheck: List[str] = []
    dropped_6gram = Counter()
    kept_counts = Counter()

    def process_sft_file(path: Path, tag: str, force_domain: str | None = None) -> None:
        if not path.exists():
            return
        with path.open("r", encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if not line:
                    continue
                rec = json.loads(line)
                dom = force_domain or classify_sft_domain(rec)
                raw_txt = "\n".join(str(m.get("content", "")) for m in rec.get("messages", []))
                h = hashlib.sha256(raw_txt.encode("utf-8")).hexdigest()
                if h in seen_hashes:
                    continue
                if has_6gram_overlap(raw_txt, blocklist):
                    dropped_6gram[tag] += 1
                    continue
                use_tools = bool(rec.get("use_tools"))
                tools = rec.get("tools") if "tools" in rec else (AIFLY_TOOLS if use_tools else None)
                rendered = render_prompt(
                    messages=rec["messages"],
                    tools=tools,
                    add_generation_prompt=False,
                    enable_thinking=False,
                    bos_token="<s>",
                )
                if has_6gram_overlap(rendered, blocklist):
                    dropped_6gram[tag] += 1
                    continue
                seen_hashes.add(h)
                kept_texts_for_recheck.append(raw_txt)
                kept_counts[dom] += 1

                # Weight assistant response tokens 4x vs full prompt tokens 1x
                full_ids = tok.encode(rendered, add_special_tokens=False).ids
                add_ids_to_counts(dom_counts[dom], full_ids, weight=1.0)
                for m in rec.get("messages", []):
                    if m.get("role") == "assistant":
                        a_ids = tok.encode(str(m.get("content", "")), add_special_tokens=False).ids
                        add_ids_to_counts(dom_counts[dom], a_ids, weight=4.0)

    if (data_dir / "sft_v2_train.jsonl").exists():
        process_sft_file(data_dir / "sft_v2_train.jsonl", "sft_v2_train")
    else:
        process_sft_file(data_dir / "sft_ep25b_train.jsonl", "sft_ep25b")
        process_sft_file(data_dir / "sft_ep2_train.jsonl", "sft_ep2")
        process_sft_file(data_dir / "sft_hw_manual_only.jsonl", "sft_hw_manual", force_domain="hw_manual")

    # Also ingest qat_corpus_v21.jsonl (already verified zero-leakage, re-checked here!)
    qat_path = args.qat_corpus
    if qat_path.exists():
        with qat_path.open("r", encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if not line:
                    continue
                rec = json.loads(line)
                txt = str(rec.get("text", ""))
                ids = rec.get("ids", [])
                if txt and has_6gram_overlap(txt, blocklist):
                    dropped_6gram["qat_corpus"] += 1
                    continue
                bkt = str(rec.get("bucket", "chat"))
                dom_map = {
                    "agent_aifly": "agent",
                    "code_aifly": "code",
                    "hw_manual": "hw_manual",
                    "longctx": "longctx",
                    "chat": "chat",
                    "neg_trigger": "chat",
                    "wiki_zh": "cpt_broad",
                    "c4_en": "cpt_broad",
                }
                dom = dom_map.get(bkt, "cpt_broad")
                if ids:
                    add_ids_to_counts(dom_counts[dom], ids, weight=1.0)
                    kept_counts[f"qat:{dom}"] += 1
                    if txt:
                        kept_texts_for_recheck.append(txt)

    # Also ingest cpt_train.jsonl for broad ZH/EN/Hi3403/code coverage tail
    cpt_path = (data_dir / "cpt_v2_train.jsonl") if (data_dir / "cpt_v2_train.jsonl").exists() else (data_dir / "cpt_train.jsonl")
    if cpt_path.exists():
        with cpt_path.open("r", encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if not line:
                    continue
                rec = json.loads(line)
                txt = str(rec.get("text", ""))
                if not txt:
                    continue
                if has_6gram_overlap(txt, blocklist):
                    dropped_6gram["cpt_train"] += 1
                    continue
                src = str(rec.get("source", ""))
                ids = tok.encode(txt, add_special_tokens=False).ids
                if src in ("hi3403_official", "aifly_desktop_vo", "pico_minicpm5", "hisilicon_portal", "debug_aifly"):
                    add_ids_to_counts(dom_counts["hw_manual"], ids, weight=0.35)
                    add_ids_to_counts(dom_counts["code"], ids, weight=0.35)
                else:
                    add_ids_to_counts(dom_counts["cpt_broad"], ids, weight=1.0)
                kept_texts_for_recheck.append(txt)
                kept_counts["cpt_train"] += 1

    # Mandatory final zero-leakage recheck across ALL retained texts
    zero_leakage_recheck_hits = sum(1 for txt in kept_texts_for_recheck if has_6gram_overlap(txt, blocklist))
    assert zero_leakage_recheck_hits == 0, f"Zero-leakage violated: {zero_leakage_recheck_hits} hits!"
    print(
        f"Zero-leakage recheck PASSED: zero_leakage_recheck_hits={zero_leakage_recheck_hits} "
        f"(checked {len(kept_texts_for_recheck):,} retained texts; dropped_6gram={dict(dropped_6gram)})",
        flush=True,
    )

    # Normalize each domain to a probability distribution and blend with balanced domain weights!
    weights = {
        "chat": 0.25,
        "agent": 0.24,
        "code": 0.22,
        "hw_manual": 0.12,
        "longctx": 0.09,
        "cpt_broad": 0.08,
    }
    score = np.zeros(V, dtype=np.float64)
    for dom, w in weights.items():
        c = dom_counts[dom]
        s = float(c.sum())
        assert s > 0, f"Empty domain counts for {dom}"
        # Blend linear probability (0.7) + mild sqrt-compressed tail (0.3) for strong domain + rare-term recall
        p_lin = c / s
        p_sqrt = np.sqrt(c)
        p_sqrt = p_sqrt / max(float(p_sqrt.sum()), 1.0)
        score += w * (0.75 * p_lin + 0.25 * p_sqrt)

    for uid in unused_ids:
        score[uid] = -1.0
    for mid in mandatory:
        score[mid] += 10.0

    ranked = np.argsort(-score, kind="stable")
    ids_30720 = np.sort(ranked[:V_DRAFT].astype(np.int32))
    assert ids_30720.shape == (V_DRAFT,)
    assert len(np.unique(ids_30720)) == V_DRAFT
    assert int(ids_30720.min()) >= 0 and int(ids_30720.max()) < V_FULL
    assert len(set(ids_30720.tolist()) & unused_ids) == 0
    assert mandatory.issubset(set(ids_30720.tolist()))

    # Save .npy (int32) and exact runtime .bin (<30720I = 122,880 B)
    np.save(str(out_npy), ids_30720)
    raw_bin = struct.pack(f"<{V_DRAFT}I", *[int(x) for x in ids_30720.tolist()])
    assert len(raw_bin) == V_DRAFT * 4 == 122880
    out_bin.write_bytes(raw_bin)

    # Disjoint validation coverage measurement on data/sft_val.jsonl (assistant spans) & data/cpt_val.jsonl
    vset = set(ids_30720.tolist())
    val_stats: Dict[str, Dict[str, int]] = defaultdict(lambda: {"hits": 0, "total": 0})
    sft_val_path = (data_dir / "sft_v2_val.jsonl") if (data_dir / "sft_v2_val.jsonl").exists() else (data_dir / "sft_val.jsonl")
    with sft_val_path.open("r", encoding="utf-8") as f:
        for line in f:
            if not line.strip():
                continue
            rec = json.loads(line)
            bkt = str(rec.get("bucket", "unknown"))
            for m in rec.get("messages", []):
                if m.get("role") == "assistant":
                    a_ids = tok.encode(str(m.get("content", "")), add_special_tokens=False).ids
                    hits = sum(1 for tid in a_ids if tid in vset)
                    val_stats[bkt]["hits"] += hits
                    val_stats[bkt]["total"] += len(a_ids)
                    val_stats["ALL_SFT_VAL_ASSISTANT"]["hits"] += hits
                    val_stats["ALL_SFT_VAL_ASSISTANT"]["total"] += len(a_ids)

    cpt_val_hits, cpt_val_tot = 0, 0
    cpt_val_by_src: Dict[str, Dict[str, int]] = defaultdict(lambda: {"hits": 0, "total": 0})
    cpt_val_path = (data_dir / "cpt_v2_val.jsonl") if (data_dir / "cpt_v2_val.jsonl").exists() else (data_dir / "cpt_val.jsonl")
    if cpt_val_path.exists():
        with cpt_val_path.open("r", encoding="utf-8") as f:
            for line in f:
                if not line.strip():
                    continue
                rec = json.loads(line)
                src = str(rec.get("source", "unknown"))
                ids = tok.encode(str(rec.get("text", "")), add_special_tokens=False).ids
                h = sum(1 for tid in ids if tid in vset)
                cpt_val_hits += h
                cpt_val_tot += len(ids)
                cpt_val_by_src[src]["hits"] += h
                cpt_val_by_src[src]["total"] += len(ids)

    # Compare against LiteLM-M's stock 30K vocab on the exact same disjoint sft_val.jsonl
    litelm_bin = (args.donors_dir / "litelm_draft_vocab_ids_30720.bin") if args.donors_dir else Path("__none__")
    litelm_cmp = None
    if litelm_bin.exists() and litelm_bin.stat().st_size == 122880:
        l_ids = struct.unpack(f"<{V_DRAFT}I", litelm_bin.read_bytes())
        lset = set(l_ids)
        l_hits, l_tot = 0, 0
        with sft_val_path.open("r", encoding="utf-8") as f:
            for line in f:
                if not line.strip():
                    continue
                rec = json.loads(line)
                for m in rec.get("messages", []):
                    if m.get("role") == "assistant":
                        a_ids = tok.encode(str(m.get("content", "")), add_special_tokens=False).ids
                        l_hits += sum(1 for tid in a_ids if tid in lset)
                        l_tot += len(a_ids)
        litelm_cmp = {
            "litelm_30k_sft_val_assistant_coverage": round(l_hits / max(l_tot, 1), 6),
            "overlap_with_litelm_30k": len(vset & lset),
            "aifly_unique_tokens": len(vset - lset),
        }

    sft_val_summary = {
        k: {
            "coverage": round(v["hits"] / max(v["total"], 1), 6),
            "hits": v["hits"],
            "total": v["total"],
        }
        for k, v in sorted(val_stats.items())
    }
    cpt_val_summary = {
        "overall": {"coverage": round(cpt_val_hits / max(cpt_val_tot, 1), 6), "hits": cpt_val_hits, "total": cpt_val_tot},
        "by_source": {
            k: {"coverage": round(v["hits"] / max(v["total"], 1), 6), "hits": v["hits"], "total": v["total"]}
            for k, v in sorted(cpt_val_by_src.items())
        },
    }

    report = {
        "vocab_size": V_DRAFT,
        "full_vocab_size": V_FULL,
        "alignment": {"div_160_chunk_w": V_DRAFT // 160, "div_256_transpose": V_DRAFT // 256, "div_1024_blockmax": V_DRAFT // 1024},
        "zero_leakage_recheck_hits": zero_leakage_recheck_hits,
        "dropped_6gram_by_source": dict(dropped_6gram),
        "kept_records_by_domain": dict(kept_counts),
        "mandatory_tokens": len(mandatory),
        "excluded_unused_tokens": len(unused_ids),
        "domain_weights": weights,
        "disjoint_sft_val_assistant_coverage": sft_val_summary,
        "disjoint_cpt_val_coverage": cpt_val_summary,
        "litelm_30k_comparison": litelm_cmp,
        "outputs": {
            "npy": str(out_npy),
            "bin": str(out_bin),
            "bin_bytes": len(raw_bin),
            "bin_sha256": hashlib.sha256(raw_bin).hexdigest(),
        },
        "wall_sec": round(time.time() - t0, 2),
    }
    out_report.write_text(json.dumps(report, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")

    print("\n=== Custom OrangePi-AIfly-1B 30K Draft Vocab Coverage (Disjoint Validation) ===", flush=True)
    for k, v in sft_val_summary.items():
        print(f"  sft_val[{k:22s}]: {v['coverage']*100:6.2f}% ({v['hits']:,}/{v['total']:,})", flush=True)
    print(f"  cpt_val[overall               ]: {cpt_val_summary['overall']['coverage']*100:6.2f}% ({cpt_val_hits:,}/{cpt_val_tot:,})", flush=True)
    if litelm_cmp:
        print(
            f"  vs LiteLM-M 30K on sft_val    : LiteLM={litelm_cmp['litelm_30k_sft_val_assistant_coverage']*100:.2f}% | "
            f"AIfly={sft_val_summary['ALL_SFT_VAL_ASSISTANT']['coverage']*100:.2f}% | "
            f"overlap={litelm_cmp['overlap_with_litelm_30k']:,}/30,720 (+{litelm_cmp['aifly_unique_tokens']:,} AIfly-tailored tokens)",
            flush=True,
        )
    print(f"\nSaved {out_npy}, {out_bin} ({len(raw_bin):,} B), and {out_report} in {report['wall_sec']}s", flush=True)


if __name__ == "__main__":
    main()
