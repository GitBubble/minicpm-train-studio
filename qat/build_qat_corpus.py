#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""Build Zero-Leakage Multi-Domain Calibration & KL-QAT Corpus for OrangePi-AIfly-1B.

Hard Gates:
  - Every sequence starts with bos_token_id == 0 (`<s>`).
  - Zero-leakage check against `eval/eval_6gram_blocklist.json` (`zero_leakage_recheck_hits == 0`).
  - Balanced multi-domain distribution:
    agent_aifly, code_aifly, hw_manual, chat, neg_trigger, longctx, plus optional wiki_zh / c4_en.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import random
import sys
import time
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any, Dict, List, Optional, Set

from tokenizers import Tokenizer

REPO_ROOT = Path(__file__).resolve().parent.parent
EVAL_DIR = REPO_ROOT / "eval"
if str(EVAL_DIR) not in sys.path:
    sys.path.insert(0, str(EVAL_DIR))
from wire_format import AIFLY_TOOLS, has_6gram_overlap, render_prompt  # noqa: E402

DEFAULT_TARGET_COUNTS = {
    "agent_aifly": 380,
    "code_aifly": 360,
    "hw_manual": 260,
    "chat": 260,
    "neg_trigger": 180,
    "longctx": 160,
    "wiki_zh": 220,
    "c4_en": 220,
}


def load_blocklist(blocklist_path: Path) -> Set[str]:
    obj = json.loads(blocklist_path.read_text(encoding="utf-8"))
    return set(obj["sixgrams"])


def render_sft_record(rec: Dict[str, Any]) -> str:
    messages = rec["messages"]
    use_tools = bool(rec.get("use_tools"))
    tools = rec.get("tools") if "tools" in rec else (AIFLY_TOOLS if use_tools else None)
    return render_prompt(
        messages=messages,
        tools=tools,
        add_generation_prompt=False,
        enable_thinking=False,
        bos_token="<s>",
    )


def classify_bucket(rec: Dict[str, Any]) -> str:
    src = str(rec.get("source", ""))
    bkt = str(rec.get("bucket", ""))
    if any(k in src for k in ("hw_manual", "manual_drill", "pin_mux", "40pin", "board_docs")):
        return "hw_manual"
    if bkt in ("agent_aifly", "agent_general"):
        return "agent_aifly"
    if bkt in ("code_aifly", "code_general"):
        return "code_aifly"
    if bkt == "neg_trigger":
        return "neg_trigger"
    if bkt == "longctx":
        return "longctx"
    return "chat"


def raw_record_text(rec: Dict[str, Any]) -> str:
    return "\n".join(str(m.get("content", "")) for m in rec.get("messages", []))


def build_corpus(
    model_dir: Path,
    data_dir: Path,
    eval_dir: Path,
    out_corpus: Path,
    out_audit: Path,
    general_corpus: Optional[Path] = None,
    seed: int = 20261219,
) -> Dict[str, Any]:
    t0 = time.time()
    rng = random.Random(seed)
    out_corpus.parent.mkdir(parents=True, exist_ok=True)

    tok = Tokenizer.from_file(str(model_dir / "tokenizer.json"))
    blocklist = load_blocklist(eval_dir / "eval_6gram_blocklist.json")
    print(f"[QAT-CORPUS] Loaded blocklist: {len(blocklist)} 6-grams", flush=True)

    pools: Dict[str, List[Dict[str, Any]]] = defaultdict(list)
    seen_hashes: Set[str] = set()
    dropped_6gram: Counter[str] = Counter()
    dropped_short: Counter[str] = Counter()
    dropped_dup: Counter[str] = Counter()

    def ingest_sft_file(path: Path, tag: str) -> None:
        if not path.is_file():
            return
        with path.open("r", encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if not line:
                    continue
                rec = json.loads(line)
                bkt = classify_bucket(rec)
                raw_txt = raw_record_text(rec)
                h = hashlib.sha256(raw_txt.encode("utf-8")).hexdigest()
                if h in seen_hashes:
                    dropped_dup[bkt] += 1
                    continue
                if has_6gram_overlap(raw_txt, blocklist):
                    dropped_6gram[bkt] += 1
                    continue
                rendered = render_sft_record(rec)
                if has_6gram_overlap(rendered, blocklist):
                    dropped_6gram[bkt] += 1
                    continue
                ids = tok.encode(rendered, add_special_tokens=False).ids
                if not ids or ids[0] != 0:
                    ids = [0] + ids
                if bkt == "longctx":
                    if len(ids) > 1024:
                        ids = ids[:256] + ids[-768:]
                else:
                    ids = ids[:896]
                if len(ids) < 64:
                    dropped_short[bkt] += 1
                    continue
                seen_hashes.add(h)
                pools[bkt].append({
                    "bucket": bkt,
                    "source": f"{tag}:{rec.get('source', bkt)}",
                    "ids": ids,
                    "length": len(ids),
                    "text": rendered,
                })

    for fn in ("sft_v2_train.jsonl", "sft_ep25b_train.jsonl", "sft_ep2_train.jsonl", "sft_train.jsonl"):
        ingest_sft_file(data_dir / fn, fn.replace(".jsonl", ""))

    # Optionally ingest CPT train chunks for general ZH/EN diversity if no external general corpus given
    cpt_path = data_dir / "cpt_v2_train.jsonl"
    if not cpt_path.is_file():
        cpt_path = data_dir / "cpt_train.jsonl"
    if general_corpus and general_corpus.is_file():
        lc = json.loads(general_corpus.read_text(encoding="utf-8"))
        for item in lc.get("sequences", []):
            src = item.get("source", "")
            if src not in ("wiki_zh", "c4_en"):
                continue
            txt = item.get("text", "")
            if not txt or has_6gram_overlap(txt, blocklist):
                dropped_6gram[src] += 1
                continue
            ids = tok.encode(txt, add_special_tokens=False).ids
            if not ids or ids[0] != 0:
                ids = [0] + ids
            ids = ids[:896]
            if len(ids) < 64:
                continue
            pools[src].append({"bucket": src, "source": src, "ids": ids, "length": len(ids), "text": txt})
    elif cpt_path.is_file():
        with cpt_path.open("r", encoding="utf-8") as f:
            for line in f:
                if len(pools["wiki_zh"]) >= 600 and len(pools["c4_en"]) >= 600:
                    break
                line = line.strip()
                if not line:
                    continue
                rec = json.loads(line)
                txt = str(rec.get("text", ""))
                if not txt or has_6gram_overlap(txt, blocklist):
                    continue
                ascii_ratio = sum(1 for c in txt[:512] if ord(c) < 128) / max(1, len(txt[:512]))
                bkt = "c4_en" if ascii_ratio > 0.85 else "wiki_zh"
                if len(pools[bkt]) >= 600:
                    continue
                ids = tok.encode(txt, add_special_tokens=False).ids
                if not ids or ids[0] != 0:
                    ids = [0] + ids
                ids = ids[:896]
                if len(ids) < 64:
                    continue
                pools[bkt].append({"bucket": bkt, "source": f"cpt:{bkt}", "ids": ids, "length": len(ids), "text": txt})

    selected: List[Dict[str, Any]] = []
    bucket_counts: Dict[str, int] = {}
    for bkt, target in DEFAULT_TARGET_COUNTS.items():
        items = pools.get(bkt, [])
        rng.shuffle(items)
        take = items[:target]
        selected.extend(take)
        bucket_counts[bkt] = len(take)

    rng.shuffle(selected)

    # Strict final zero-leakage & BOS=0 recheck
    recheck_hits = 0
    all_bos_0 = True
    with out_corpus.open("w", encoding="utf-8") as fout:
        for idx, item in enumerate(selected):
            if has_6gram_overlap(item["text"], blocklist):
                recheck_hits += 1
            if not item["ids"] or item["ids"][0] != 0:
                all_bos_0 = False
            rec = {
                "id": idx,
                "bucket": item["bucket"],
                "source": item["source"],
                "ids": item["ids"],
                "length": item["length"],
            }
            fout.write(json.dumps(rec, ensure_ascii=False) + "\n")

    assert recheck_hits == 0, f"Leakage gate failed: {recheck_hits} 6-gram hits!"
    assert all_bos_0, "BOS=0 gate failed!"
    assert len(selected) > 0, f"No training sequences found in {data_dir}!"

    sha = hashlib.sha256(out_corpus.read_bytes()).hexdigest()
    audit = {
        "total_count": len(selected),
        "bucket_counts": bucket_counts,
        "dropped_6gram_during_sampling": dict(dropped_6gram),
        "dropped_short": dict(dropped_short),
        "dropped_dup": dict(dropped_dup),
        "zero_leakage_recheck_hits": recheck_hits,
        "all_start_with_bos_0": all_bos_0,
        "sha256": sha,
        "wall_sec": round(time.time() - t0, 2),
    }
    out_audit.write_text(json.dumps(audit, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(f"[OK] Built QAT corpus: {len(selected)} seqs -> {out_corpus} ({audit['wall_sec']}s)", flush=True)
    return audit


def main() -> None:
    ap = argparse.ArgumentParser(description="Build zero-leakage Stage-3A KL-QAT calibration corpus")
    ap.add_argument("--model-dir", type=Path, required=True, help="Merged checkpoint dir containing tokenizer.json")
    ap.add_argument("--data-dir", type=Path, required=True, help="Directory with sft_v2_train.jsonl / cpt_v2_train.jsonl")
    ap.add_argument("--eval-dir", type=Path, default=EVAL_DIR)
    ap.add_argument("--out-corpus", type=Path, required=True)
    ap.add_argument("--out-audit", type=Path, default=None)
    ap.add_argument("--general-corpus", type=Path, default=None, help="Optional JSON with wiki_zh / c4_en sequences")
    ap.add_argument("--seed", type=int, default=20261219)
    args = ap.parse_args()

    out_audit = args.out_audit or args.out_corpus.with_name(args.out_corpus.stem + "_audit.json")
    build_corpus(
        model_dir=args.model_dir.resolve(),
        data_dir=args.data_dir.resolve(),
        eval_dir=args.eval_dir.resolve(),
        out_corpus=args.out_corpus.resolve(),
        out_audit=out_audit.resolve(),
        general_corpus=args.general_corpus.resolve() if args.general_corpus else None,
        seed=args.seed,
    )


if __name__ == "__main__":
    main()
