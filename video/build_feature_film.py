#!/usr/bin/env python3
# SPDX-License-Identifier: MIT
"""
Parallel 6-Chapter 3Blue1Brown Feature Film Builder for MiniCPM-1B Train Studio.

Renders all 6 chapters (`ch1..ch6`, ~60 beats total) concurrently across CPU workers
and concatenates them losslessly via `ffmpeg -f concat -c copy` into a single MP4.

Quality presets:
  - smoke : `-ql` (480p15, ~15-20s total, fast layout/visual QA)
  - 720p  : `-qm` (720p30, ~60-90s total)
  - 1080p60: `-qh` (1080p60, ~3-6 min total, silky 60fps broadcast edition)
"""
from __future__ import annotations

import argparse
import concurrent.futures
import os
import subprocess
import sys
import time
from pathlib import Path
from typing import List, Tuple

ROOT = Path(__file__).resolve().parents[1]
VIDEO_DIR = ROOT / "video"
OUT_DIR = ROOT / "data" / "videos"
MEDIA_DIR = ROOT / "data" / "manim_feature_media"

CHAPTERS: List[Tuple[str, str, str]] = [
    ("ch1", "ch1_architecture.py", "Ch1ArchitectureScene"),
    ("ch2", "ch2_cpt_geometry.py", "Ch2CPTGeometryScene"),
    ("ch3", "ch3_sft_lora.py", "Ch3SFTLoRAScene"),
    ("ch4", "ch4_qat_physics.py", "Ch4QATPhysicsScene"),
    ("ch5", "ch5_zero_atc_eagle.py", "Ch5ZeroATCEagleScene"),
    ("ch6", "ch6_dualcore_finale.py", "Ch6DualCoreFinaleScene"),
]

QUALITY_MAP = {
    "smoke": ("-ql", "minicpm_v21_feature_480p15.mp4"),
    "720p": ("-qm", "minicpm_v21_feature_720p30.mp4"),
    "1080p60": ("-qh", "minicpm_v21_feature_1080p60.mp4"),
}


def render_chapter(
    tag: str,
    script_name: str,
    scene_name: str,
    q_flag: str,
    manim_bin: Path,
    media_root: Path,
    db_path: Path,
) -> Tuple[str, Path, float]:
    t0 = time.time()
    ch_media = media_root / tag
    ch_media.mkdir(parents=True, exist_ok=True)
    out_name = f"{tag}_{q_flag.lstrip('-')}.mp4"
    cmd = [
        str(manim_bin),
        q_flag,
        "--format=mp4",
        "--media_dir",
        str(ch_media),
        "-o",
        out_name,
        str(VIDEO_DIR / script_name),
        scene_name,
    ]
    env = dict(os.environ)
    env["PYTHONPATH"] = str(ROOT)
    env["STUDIO_DB_PATH"] = str(db_path)
    proc = subprocess.run(cmd, cwd=str(ROOT), env=env, capture_output=True, text=True, timeout=900)
    if proc.returncode != 0:
        tail = (proc.stderr or proc.stdout)[-1500:]
        raise RuntimeError(f"Chapter {tag} ({scene_name}) failed (rc={proc.returncode}):\n{tail}")
    found = sorted(ch_media.rglob(out_name), key=lambda p: p.stat().st_mtime, reverse=True)
    if not found:
        raise FileNotFoundError(f"Rendered file {out_name} missing under {ch_media}")
    dt = time.time() - t0
    print(f"[OK] {tag} ({scene_name}): {found[0].stat().st_size:,} B in {dt:.1f}s", flush=True)
    return tag, found[0], dt


def main() -> None:
    ap = argparse.ArgumentParser(description="Build 6-Chapter 60-Beat 3B1B Feature Film")
    ap.add_argument("--quality", choices=list(QUALITY_MAP.keys()), default="1080p60")
    ap.add_argument("--workers", type=int, default=3)
    ap.add_argument("--out-name", type=str, default="")
    ap.add_argument("--db-path", type=Path, default=ROOT / "data" / "studio.db")
    ap.add_argument("--clean", action="store_true")
    args = ap.parse_args()

    q_flag, default_out = QUALITY_MAP[args.quality]
    out_name = args.out_name or default_out
    manim_bin = Path(sys.executable).parent / "manim"
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    media_root = MEDIA_DIR / args.quality
    if args.clean and media_root.exists():
        import shutil
        shutil.rmtree(media_root)
    media_root.mkdir(parents=True, exist_ok=True)

    t_all = time.time()
    print(f"=== Building 6-Chapter 3B1B Feature Film (quality={args.quality}, workers={args.workers}) ===", flush=True)

    results: dict[str, Path] = {}
    with concurrent.futures.ThreadPoolExecutor(max_workers=args.workers) as ex:
        futs = {
            ex.submit(render_chapter, tag, script, scene, q_flag, manim_bin, media_root, args.db_path): tag
            for tag, script, scene in CHAPTERS
        }
        for fut in concurrent.futures.as_completed(futs):
            tag, path, _ = fut.result()
            results[tag] = path

    concat_list = media_root / "concat_list.txt"
    lines = [f"file '{results[tag].resolve()}'" for tag, _, _ in CHAPTERS]
    concat_list.write_text("\n".join(lines) + "\n", encoding="utf-8")

    final_mp4 = OUT_DIR / out_name
    tmp_mp4 = OUT_DIR / (out_name + ".tmp.mp4")
    cmd_cat = [
        "ffmpeg",
        "-y",
        "-v",
        "error",
        "-f",
        "concat",
        "-safe",
        "0",
        "-i",
        str(concat_list),
        "-c",
        "copy",
        "-movflags",
        "+faststart",
        str(tmp_mp4),
    ]
    subprocess.run(cmd_cat, check=True)
    os.replace(tmp_mp4, final_mp4)

    probe = subprocess.check_output(
        [
            "ffprobe",
            "-v",
            "error",
            "-show_entries",
            "format=duration,size",
            "-show_entries",
            "stream=width,height,r_frame_rate,codec_name",
            "-of",
            "default=noprint_wrappers=1",
            str(final_mp4),
        ],
        text=True,
    ).strip()
    print(f"=== FEATURE FILM READY ({time.time()-t_all:.1f}s) -> {final_mp4} ===\n{probe}", flush=True)


if __name__ == "__main__":
    main()
