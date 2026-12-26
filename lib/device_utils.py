# SPDX-License-Identifier: Apache-2.0
"""Device-agnostic CUDA / MPS / CPU helpers for Stage-3A QAT and Stage-3B EAGLE."""
from __future__ import annotations

import contextlib
import subprocess
from typing import Dict, Iterator

import torch


def resolve_device(requested: str = "auto") -> torch.device:
    """Resolve device cleanly: auto -> cuda -> mps -> cpu."""
    req = (requested or "auto").strip().lower()
    if req == "auto":
        if torch.cuda.is_available():
            return torch.device("cuda")
        if hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
            return torch.device("mps")
        return torch.device("cpu")
    return torch.device(req)


def sync_device(dev: torch.device | str | None = None) -> None:
    d = torch.device(dev) if isinstance(dev, str) else dev
    if d is None:
        if torch.cuda.is_available():
            torch.cuda.synchronize()
        elif hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
            torch.mps.synchronize()
        return
    if d.type == "cuda" and torch.cuda.is_available():
        torch.cuda.synchronize(d)
    elif d.type == "mps" and hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
        torch.mps.synchronize()


def empty_cache(dev: torch.device | str | None = None) -> None:
    d = torch.device(dev) if isinstance(dev, str) else dev
    if d is None:
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
        elif hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
            torch.mps.empty_cache()
        return
    if d.type == "cuda" and torch.cuda.is_available():
        torch.cuda.empty_cache()
    elif d.type == "mps" and hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
        torch.mps.empty_cache()


def get_mem_stats(dev: torch.device | str | None = None) -> Dict[str, float]:
    """Return memory stats (drv_gb, cur_gb, peak_gb, swap_mb) for CUDA / MPS / CPU."""
    d = torch.device(dev) if isinstance(dev, str) else dev
    drv_gb = 0.0
    cur_gb = 0.0
    peak_gb = 0.0
    if (d is None or d.type == "cuda") and torch.cuda.is_available():
        idx = d.index if (d is not None and d.index is not None) else torch.cuda.current_device()
        drv_gb = torch.cuda.memory_reserved(idx) / (1024 ** 3)
        cur_gb = torch.cuda.memory_allocated(idx) / (1024 ** 3)
        peak_gb = torch.cuda.max_memory_allocated(idx) / (1024 ** 3)
    elif (d is None or d.type == "mps") and hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
        drv_gb = torch.mps.driver_allocated_memory() / (1024 ** 3)
        cur_gb = torch.mps.current_allocated_memory() / (1024 ** 3)
        peak_gb = drv_gb

    swap_mb = 0.0
    try:
        with open("/proc/meminfo", "r", encoding="utf-8") as f:
            total = free = 0
            for ln in f:
                if ln.startswith("SwapTotal:"):
                    total = int(ln.split()[1])
                elif ln.startswith("SwapFree:"):
                    free = int(ln.split()[1])
            swap_mb = max(0, total - free) / 1024.0
    except Exception:
        try:
            out = subprocess.check_output(["sysctl", "vm.swapusage"], text=True)
            for tok in out.split():
                if tok.endswith("M") and prev == "used":
                    swap_mb = float(tok[:-1])
                prev = tok.rstrip("=")
        except Exception:
            swap_mb = 0.0

    return {
        "drv_gb": round(drv_gb, 3),
        "cur_gb": round(cur_gb, 3),
        "peak_gb": round(peak_gb, 3),
        "swap_mb": round(swap_mb, 2),
    }


@contextlib.contextmanager
def autocast_bf16(dev: torch.device | str) -> Iterator[None]:
    d = torch.device(dev) if isinstance(dev, str) else dev
    if d.type in ("cuda", "mps"):
        with torch.amp.autocast(d.type, dtype=torch.bfloat16):
            yield
    else:
        yield
