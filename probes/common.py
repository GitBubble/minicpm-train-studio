#!/usr/bin/env python3
# SPDX-License-Identifier: MIT
"""
Pure-CPU (NumPy + SciPy + mmap safetensors) matrix, spectral, and quantization
diagnostics for MiniCPM-1B / Llama-family transformers.

Zero GPU/MPS usage: safe to run on M5 Max CPU while MPS training is active.
"""
from __future__ import annotations

import json
import math
import mmap
import re
import struct
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Tuple

import numpy as np

PROJ_ORDER: Tuple[str, ...] = (
    "q_proj",
    "k_proj",
    "v_proj",
    "o_proj",
    "gate_proj",
    "up_proj",
    "down_proj",
)

LAYER_RE = re.compile(
    r"^model\.layers\.(\d+)\.(?:self_attn|mlp)\.(q_proj|k_proj|v_proj|o_proj|gate_proj|up_proj|down_proj)\.weight$"
)


class SafeTensorsReader:
    """Zero-PyTorch, zero-GPU mmap reader for single or sharded HuggingFace safetensors."""

    def __init__(self, path: Path) -> None:
        self.root = Path(path)
        self._files: Dict[str, Path] = {}
        self._headers: Dict[Path, Tuple[int, Dict[str, Any]]] = {}
        self._mmaps: Dict[Path, Tuple[Any, mmap.mmap]] = {}
        self._index: Dict[str, Path] = {}

        if self.root.is_dir():
            idx_path = self.root / "model.safetensors.index.json"
            single = self.root / "model.safetensors"
            if idx_path.is_file():
                idx = json.loads(idx_path.read_text(encoding="utf-8"))
                shard_names = sorted(set(idx["weight_map"].values()))
                for sn in shard_names:
                    self._register_file(self.root / sn)
            elif single.is_file():
                self._register_file(single)
            else:
                st_files = sorted(self.root.glob("*.safetensors"))
                if not st_files:
                    raise FileNotFoundError(f"No .safetensors found in {self.root}")
                for sf in st_files:
                    self._register_file(sf)
        elif self.root.is_file():
            self._register_file(self.root)
        else:
            raise FileNotFoundError(f"Checkpoint path does not exist: {self.root}")

    def _register_file(self, fpath: Path) -> None:
        f = fpath.open("rb")
        mm = mmap.mmap(f.fileno(), 0, access=mmap.ACCESS_READ)
        header_len = struct.unpack("<Q", mm[:8])[0]
        header = json.loads(mm[8 : 8 + header_len].decode("utf-8"))
        data_start = 8 + header_len
        self._mmaps[fpath] = (f, mm)
        self._headers[fpath] = (data_start, header)
        for k in header:
            if k != "__metadata__":
                self._index[k] = fpath

    def keys(self) -> List[str]:
        return sorted(self._index.keys())

    def __contains__(self, key: str) -> bool:
        return key in self._index

    def meta(self, key: str) -> Dict[str, Any]:
        fpath = self._index[key]
        _, header = self._headers[fpath]
        return header[key]

    def get_f32(self, key: str) -> np.ndarray:
        fpath = self._index[key]
        data_start, header = self._headers[fpath]
        info = header[key]
        dtype = info["dtype"]
        shape = tuple(info["shape"])
        s, e = info["data_offsets"]
        _, mm = self._mmaps[fpath]
        raw = memoryview(mm)[data_start + s : data_start + e]

        if dtype == "BF16":
            u16 = np.frombuffer(raw, dtype="<u2")
            u32 = u16.astype(np.uint32) << 16
            arr = u32.view(np.float32).reshape(shape)
            return arr
        if dtype == "F16":
            return np.frombuffer(raw, dtype="<f2").astype(np.float32).reshape(shape)
        if dtype == "F32":
            return np.frombuffer(raw, dtype="<f4").copy().reshape(shape)
        if dtype == "I8":
            return np.frombuffer(raw, dtype=np.int8).astype(np.float32).reshape(shape)
        raise ValueError(f"Unsupported safetensors dtype {dtype} for key {key}")

    def close(self) -> None:
        for f, mm in self._mmaps.values():
            try:
                mm.close()
            finally:
                f.close()
        self._mmaps.clear()

    def __enter__(self) -> "SafeTensorsReader":
        return self

    def __exit__(self, *exc: Any) -> None:
        self.close()


def discover_transformer_layers(keys: Iterable[str]) -> Tuple[int, Dict[Tuple[int, str], str]]:
    """Map (layer_idx, proj_name) -> tensor key and return (num_layers, mapping)."""
    mapping: Dict[Tuple[int, str], str] = {}
    max_layer = -1
    for k in keys:
        m = LAYER_RE.match(k)
        if m:
            li = int(m.group(1))
            proj = m.group(2)
            mapping[(li, proj)] = k
            if li > max_layer:
                max_layer = li
    return max_layer + 1, mapping


def fast_singular_values(w: np.ndarray) -> np.ndarray:
    """
    Compute non-zero singular values of 2D float32 matrix W via symmetric eigvalsh
    on the smaller Gram matrix (W @ W.T or W.T @ W). ~10-25ms for 1536x4096 on CPU.
    """
    m, n = w.shape
    if m <= n:
        gram = w @ w.T
    else:
        gram = w.T @ w
    # Ensure exact symmetry before eigvalsh
    gram = 0.5 * (gram + gram.T)
    eigs = np.linalg.eigvalsh(gram.astype(np.float64))
    eigs = np.maximum(eigs, 0.0)
    sv = np.sqrt(eigs[::-1])
    return sv


def fit_esd_powerlaw_alpha(eigs_desc: np.ndarray) -> Tuple[float, float, float]:
    """
    Clauset-Shalizi-Newman (CSN) MLE power-law exponent alpha on eigenvalues lambda = sigma^2.
    Returns (alpha, ks_distance, xmin). Mirrors WeightWatcher's HT-SR ESD alpha estimator.
    """
    lam = eigs_desc[eigs_desc > 1e-12]
    n_tot = len(lam)
    if n_tot < 20:
        return float("nan"), float("nan"), float("nan")

    # Sort ascending for CSN tail scan
    lam_asc = np.sort(lam)
    log_lam = np.log(lam_asc)
    # Prefix sums of log(lam) from the right for O(1) Hill alpha per candidate xmin
    rev_cumsum = np.cumsum(log_lam[::-1])[::-1]

    # Scan up to 48 candidate xmin indices in [10%, 85%] (keeping >= 15 tail samples)
    lo = max(0, int(0.10 * n_tot))
    hi = min(n_tot - 15, int(0.85 * n_tot))
    if hi <= lo:
        lo, hi = 0, max(1, n_tot - 15)
    cands = np.unique(np.linspace(lo, hi, num=min(48, hi - lo + 1), dtype=int))

    best_ks = float("inf")
    best_alpha = float("nan")
    best_xmin = float("nan")

    for idx in cands:
        tail = lam_asc[idx:]
        nt = len(tail)
        xmin = tail[0]
        if xmin <= 0.0 or nt < 15:
            continue
        denom = float(rev_cumsum[idx] - nt * math.log(xmin))
        if denom <= 1e-12:
            continue
        alpha = 1.0 + nt / denom
        if not (1.01 <= alpha <= 25.0):
            continue
        # Empirical CDF vs theoretical Pareto CDF: 1 - (x/xmin)^(1-alpha)
        emp_cdf = np.arange(nt, dtype=np.float64) / float(nt)
        theo_cdf = 1.0 - np.power(tail / xmin, 1.0 - alpha)
        ks = float(np.max(np.abs(emp_cdf - theo_cdf)))
        if ks < best_ks:
            best_ks = ks
            best_alpha = float(alpha)
            best_xmin = float(xmin)

    return best_alpha, best_ks, best_xmin


def effective_rank_from_sv(sv: np.ndarray) -> Tuple[float, float]:
    """
    Returns:
      - effective_rank: Roy & Vetterli (2007) spectral entropy exp(-sum p_i log p_i), p_i = s_i / sum(s)
      - stable_rank: ||W||_F^2 / ||W||_2^2 = sum(s^2) / s_max^2
    """
    pos = sv[sv > 1e-12]
    if len(pos) == 0:
        return 0.0, 0.0
    p = pos / float(np.sum(pos))
    ent = -float(np.sum(p * np.log(p + 1e-30)))
    eff_rank = float(math.exp(ent))
    s2 = pos * pos
    stable_rank = float(np.sum(s2) / (float(s2[0]) + 1e-30))
    return eff_rank, stable_rank


def simulate_w8_per_channel(w: np.ndarray, clip_pct: float = 100.0) -> Dict[str, float]:
    """
    Simulate Hi3403 DPICO Cube symmetric per-output-channel INT8 quantization ([-127, 127]).
    Returns SQNR (dB), relative Frobenius error, clipped %, and channel scale skew.
    """
    if w.ndim != 2:
        w2 = w.reshape(w.shape[0], -1)
    else:
        w2 = w
    abs_w = np.abs(w2)
    if clip_pct >= 100.0:
        amax = np.max(abs_w, axis=1, keepdims=True)
    else:
        amax = np.percentile(abs_w, clip_pct, axis=1, keepdims=True).astype(np.float32)

    scales = np.maximum(amax / 127.0, 1e-12)
    q_int = np.clip(np.rint(w2 / scales), -127.0, 127.0)
    w_hat = q_int * scales

    err = w2 - w_hat
    sig_pow = float(np.sum(w2.astype(np.float64) ** 2))
    err_pow = float(np.sum(err.astype(np.float64) ** 2))
    sqnr_db = 10.0 * math.log10((sig_pow + 1e-30) / (err_pow + 1e-30))
    rel_err = math.sqrt(err_pow / (sig_pow + 1e-30))
    clipped_pct = 100.0 * float(np.mean(np.abs(q_int) >= 127.0))

    sc_flat = scales.reshape(-1)
    sc_med = float(np.median(sc_flat)) + 1e-12
    sc_max = float(np.max(sc_flat))
    sc_min = float(np.min(sc_flat))

    # Measure exact Outlier Quantization Tax (dB): how much SQNR the inlier
    # weights lose under absmax scaling compared to excluding top max(1, 0.1%) per row.
    cols = abs_w.shape[1]
    k_drop = max(1, int(0.001 * cols))
    if cols > k_drop + 1:
        p999 = np.partition(abs_w, cols - 1 - k_drop, axis=1)[:, cols - 1 - k_drop : cols - k_drop].astype(np.float32)
    else:
        p999 = amax.astype(np.float32)
    inlier_mask = abs_w <= (p999 + 1e-12)
    sc_p999 = np.maximum(p999 / 127.0, 1e-12)
    q_p999 = np.clip(np.rint(w2 / sc_p999), -127.0, 127.0) * sc_p999
    if np.any(inlier_mask):
        w_in = w2[inlier_mask].astype(np.float64)
        sig_in = float(np.sum(w_in * w_in)) + 1e-30
        err_absmax_in = float(np.sum((w_in - w_hat[inlier_mask].astype(np.float64)) ** 2)) + 1e-30
        err_p999_in = float(np.sum((w_in - q_p999[inlier_mask].astype(np.float64)) ** 2)) + 1e-30
        sqnr_absmax_in = 10.0 * math.log10(sig_in / err_absmax_in)
        sqnr_p999_in = 10.0 * math.log10(sig_in / err_p999_in)
        outlier_tax_db = max(0.0, sqnr_p999_in - sqnr_absmax_in)
    else:
        outlier_tax_db = 0.0

    return {
        "w8_sqnr_db": round(sqnr_db, 3),
        "w8_rel_err": round(rel_err, 6),
        "w8_clipped_pct": round(clipped_pct, 4),
        "w8_outlier_tax_db": round(outlier_tax_db, 3),
        "w8_scale_max_over_med": round(sc_max / sc_med, 3),
        "w8_scale_max": float(f"{sc_max:.6g}"),
        "w8_scale_min": float(f"{sc_min:.6g}"),
    }


def weight_histogram(w: np.ndarray, bins: int = 40) -> Dict[str, Any]:
    """Compute clipped [-5*std, +5*std] histogram for compact UI rendering."""
    flat = w.reshape(-1)
    # Subsample huge embed/lm_head deterministically for speed
    if flat.size > 500_000:
        step = flat.size // 500_000
        flat = flat[::step]
    mu = float(np.mean(flat))
    sd = float(np.std(flat)) + 1e-12
    lo, hi = mu - 5.0 * sd, mu + 5.0 * sd
    counts, edges = np.histogram(np.clip(flat, lo, hi), bins=bins, range=(lo, hi))
    centers = [round(0.5 * (float(edges[i]) + float(edges[i + 1])), 6) for i in range(bins)]
    return {"centers": centers, "counts": [int(c) for c in counts]}


def analyze_matrix(
    w: np.ndarray,
    compute_spectral: bool = True,
    compute_hist: bool = True,
) -> Dict[str, Any]:
    """Full single-matrix health + spectral + W8 quantization summary."""
    w64_mean = float(np.mean(w, dtype=np.float64))
    diff = w.astype(np.float64) - w64_mean
    var = float(np.mean(diff * diff))
    rms = math.sqrt(float(np.mean(w.astype(np.float64) ** 2)))
    frob = math.sqrt(float(np.sum(w.astype(np.float64) ** 2)))
    max_abs = float(np.max(np.abs(w)))
    max_over_rms = max_abs / (rms + 1e-12)
    kurt = (float(np.mean(diff ** 4)) / ((var + 1e-30) ** 2)) - 3.0 if var > 1e-24 else 0.0

    out: Dict[str, Any] = {
        "shape": list(w.shape),
        "numel": int(w.size),
        "rms": round(rms, 6),
        "frob_norm": round(frob, 4),
        "max_abs": round(max_abs, 6),
        "max_over_rms": round(max_over_rms, 3),
        "kurtosis": round(kurt, 3),
    }
    out.update(simulate_w8_per_channel(w, clip_pct=100.0))

    if compute_spectral and w.ndim == 2:
        sv = fast_singular_values(w)
        eff_r, stab_r = effective_rank_from_sv(sv)
        alpha, ks, xmin = fit_esd_powerlaw_alpha(sv * sv)
        out["effective_rank"] = round(eff_r, 2)
        out["stable_rank"] = round(stab_r, 2)
        out["rank_ratio"] = round(eff_r / float(min(w.shape)), 4)
        out["sv_max"] = round(float(sv[0]), 4) if len(sv) else 0.0
        out["sv_top32"] = [round(float(x), 5) for x in sv[:32]]
        out["esd_alpha"] = None if math.isnan(alpha) else round(alpha, 3)
        out["esd_ks"] = None if math.isnan(ks) else round(ks, 4)

    if compute_hist:
        out["hist"] = weight_histogram(w, bins=40)

    return out


def analyze_delta(
    w_cur: np.ndarray,
    w_ref: np.ndarray,
    compute_delta_spectral: bool = False,
) -> Dict[str, Any]:
    """Compare W_cur against reference W_ref: update ratio, cosine drift, W8 grid flip rate."""
    delta = w_cur - w_ref
    d_frob = math.sqrt(float(np.sum(delta.astype(np.float64) ** 2)))
    r_frob = math.sqrt(float(np.sum(w_ref.astype(np.float64) ** 2)))
    c_frob = math.sqrt(float(np.sum(w_cur.astype(np.float64) ** 2)))
    dot = float(np.sum(w_cur.astype(np.float64) * w_ref.astype(np.float64)))
    cos_sim = dot / ((c_frob * r_frob) + 1e-30)
    cos_drift = max(0.0, 1.0 - cos_sim)
    rel_update = d_frob / (r_frob + 1e-30)

    # INT8 symmetric per-channel grid flip rate (using reference scale)
    r2 = w_ref.reshape(w_ref.shape[0], -1)
    c2 = w_cur.reshape(w_cur.shape[0], -1)
    scales = np.maximum(np.max(np.abs(r2), axis=1, keepdims=True) / 127.0, 1e-12)
    q_ref = np.clip(np.rint(r2 / scales), -127.0, 127.0)
    q_cur = np.clip(np.rint(c2 / scales), -127.0, 127.0)
    grid_flip_pct = 100.0 * float(np.mean(q_ref != q_cur))

    out: Dict[str, Any] = {
        "rel_update_ratio": round(rel_update, 6),
        "rel_update_pct": round(100.0 * rel_update, 4),
        "cos_sim": round(cos_sim, 6),
        "cos_drift": round(cos_drift, 6),
        "delta_frob": round(d_frob, 5),
        "delta_max_abs": round(float(np.max(np.abs(delta))), 6),
        "delta_rms": round(math.sqrt(float(np.mean(delta.astype(np.float64) ** 2))), 6),
        "w8_grid_flip_pct": round(grid_flip_pct, 3),
    }

    if compute_delta_spectral and delta.ndim == 2:
        sv = fast_singular_values(delta)
        eff_r, stab_r = effective_rank_from_sv(sv)
        # Fraction of Frobenius energy captured in top-16 and top-64 singular directions
        s2 = sv * sv
        tot_s2 = float(np.sum(s2)) + 1e-30
        out["delta_effective_rank"] = round(eff_r, 2)
        out["delta_stable_rank"] = round(stab_r, 2)
        out["delta_top16_energy_pct"] = round(100.0 * float(np.sum(s2[:16])) / tot_s2, 2)
        out["delta_top64_energy_pct"] = round(100.0 * float(np.sum(s2[:64])) / tot_s2, 2)
        out["delta_sv_top32"] = [round(float(x), 5) for x in sv[:32]]

    return out


def classify_layer_risks(stage: str, rec: Dict[str, Any]) -> List[Dict[str, str]]:
    """Generate deterministic risk/insight badges for a single layer record."""
    alerts: List[Dict[str, str]] = []
    mor = rec.get("max_over_rms", 0.0)
    if mor >= 18.0:
        alerts.append({"level": "crit", "code": "OUTLIER_EXTREME", "msg": f"Max/RMS={mor:.1f}x (high S8/W8 outlier risk)"})
    elif mor >= 12.0:
        alerts.append({"level": "warn", "code": "OUTLIER_ELEVATED", "msg": f"Max/RMS={mor:.1f}x (monitor quantization tail)"})

    sqnr = rec.get("w8_sqnr_db", 99.0)
    if sqnr < 36.0:
        alerts.append({"level": "crit", "code": "LOW_W8_SQNR", "msg": f"W8 SQNR={sqnr:.1f} dB (<36 dB)"})
    elif sqnr < 40.0:
        alerts.append({"level": "warn", "code": "MOD_W8_SQNR", "msg": f"W8 SQNR={sqnr:.1f} dB (<40 dB)"})

    alpha = rec.get("esd_alpha")
    if alpha is not None:
        if alpha < 1.9:
            alerts.append({"level": "crit", "code": "ESD_OVERFIT", "msg": f"ESD alpha={alpha:.2f} (<1.9, potential overfit/rank collapse)"})
        elif alpha > 6.0:
            alerts.append({"level": "info", "code": "ESD_UNDERFIT", "msg": f"ESD alpha={alpha:.2f} (>6.0, near-random/under-trained)"})

    if stage == "sft":
        rup = rec.get("rel_update_pct", 0.0)
        if rup > 8.0:
            alerts.append({"level": "warn", "code": "LORA_HEAVY_DRIFT", "msg": f"LoRA/SFT delta={rup:.2f}% (>8% of base norm)"})
    if stage == "qat":
        flip = rec.get("w8_grid_flip_pct", 0.0)
        if flip > 35.0:
            alerts.append({"level": "warn", "code": "HIGH_GRID_FLIP", "msg": f"INT8 grid flip={flip:.1f}% (check STE LR)"})
    return alerts
