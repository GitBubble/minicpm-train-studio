#!/usr/bin/env python3
# SPDX-License-Identifier: MIT
"""End-to-end verification tests for MiniCPM-1B Train Studio."""
from __future__ import annotations

import json
import struct
from pathlib import Path
from typing import Dict

import numpy as np
import pytest
from fastapi.testclient import TestClient

from probes.cpt_probe import run_cpt_probe
from probes.eagle_probe import run_eagle_probe
from probes.qat_quant_probe import run_qat_quant_probe
from probes.sft_lora_probe import run_sft_lora_probe
from studio.log_parser import parse_training_log
from studio.server import create_app
from studio.swanlab_bridge import MiniCPMTelemetry


def _write_fake_safetensors(path: Path, tensors: Dict[str, np.ndarray], bf16: bool = True) -> None:
    """Write a valid safetensors file (BF16 or F32) for deterministic unit tests."""
    header = {}
    blobs = []
    offset = 0
    for k, arr in tensors.items():
        arr32 = np.asarray(arr, dtype=np.float32)
        if bf16:
            raw = (arr32.view(np.uint32) >> 16).astype("<u2").tobytes()
            dtype = "BF16"
        else:
            raw = arr32.astype("<f4").tobytes()
            dtype = "F32"
        header[k] = {"dtype": dtype, "shape": list(arr32.shape), "data_offsets": [offset, offset + len(raw)]}
        blobs.append(raw)
        offset += len(raw)
    hbytes = json.dumps(header).encode("utf-8")
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("wb") as f:
        f.write(struct.pack("<Q", len(hbytes)))
        f.write(hbytes)
        for b in blobs:
            f.write(b)


def _make_mini_transformer(rng: np.random.Generator, layers: int = 2, h: int = 48, inter: int = 64) -> Dict[str, np.ndarray]:
    sd: Dict[str, np.ndarray] = {}
    for li in range(layers):
        for p in ("q_proj", "k_proj", "v_proj", "o_proj"):
            sd[f"model.layers.{li}.self_attn.{p}.weight"] = (rng.standard_normal((h, h)) * 0.02).astype(np.float32)
        for p, sh in (("gate_proj", (inter, h)), ("up_proj", (inter, h)), ("down_proj", (h, inter))):
            sd[f"model.layers.{li}.mlp.{p}.weight"] = (rng.standard_normal(sh) * 0.02).astype(np.float32)
    sd["model.embed_tokens.weight"] = (rng.standard_normal((128, h)) * 0.02).astype(np.float32)
    sd["lm_head.weight"] = (rng.standard_normal((128, h)) * 0.02).astype(np.float32)
    return sd


def test_log_parser_real_cuda_and_mps_lines() -> None:
    log = """
[Val Before CPT] {'domain_loss': 1.4673, 'domain_ppl': 4.338, 'wikipedia_zh_loss': 3.1256, 'wikipedia_zh_ppl': 22.774}
  cpt step   1/98 | loss=1.7396 | gn=3.00 | lr=1.25e-05 | 5,953 tok/s (22.0s) | vram_peak=7.53G | elapsed=0.4m
  cpt step  30/98 | loss=1.2568 | gn=0.57 | lr=2.39e-05 | 2,563 tok/s (51.1s) | drv=45.2G (alloc=15.2G) | swap=0.00M | elapsed=25.4m
  sft E1 step  10/602 | new_ce=0.6071 | an_ce=0.9323 | kl=0.0143 | lr=1.83e-05 | 1,232 tok/s | drv=71.3G (pk 73.0G) | swap=0.00M | elapsed=6.5m
  sft E1 step  120/639 | new_ce=1.0236 an_ce=0.7244 kl=0.4365 | lr=4.77e-05 | 1,395 tok/s (21.5s) | vram_peak=8.60G | elapsed=68.2m
"""
    res = parse_training_log(log)
    assert res["cpt"]["total_steps"] == 98
    assert len(res["cpt"]["rows"]) == 2
    assert res["cpt"]["rows"][0]["tok_s"] == 5953.0
    assert res["cpt"]["rows"][1]["mem_gb"] == 45.2
    assert res["cpt"]["val_before"]["domain_ppl"] == 4.338

    assert res["sft"]["total_steps"] == 639
    assert len(res["sft"]["rows"]) == 2
    assert res["sft"]["rows"][0]["new_ce"] == pytest.approx(0.6071)
    assert res["sft"]["rows"][0]["mem_gb"] == pytest.approx(73.0)
    assert res["sft"]["rows"][1]["kl"] == pytest.approx(0.4365)
    assert res["sft"]["rows"][1]["step_sec"] == pytest.approx(21.5)


def test_all_four_stage_probes_and_outlier_detection(tmp_path: Path) -> None:
    rng = np.random.default_rng(42)
    base = _make_mini_transformer(rng, layers=2)
    cur = {k: v.copy() for k, v in base.items()}
    # Inject known low-rank LoRA-like delta + an extreme outlier spike in layer 1 down_proj
    u = rng.standard_normal((48, 4)).astype(np.float32) * 0.05
    v = rng.standard_normal((4, 64)).astype(np.float32) * 0.05
    cur["model.layers.1.mlp.down_proj.weight"] += u @ v
    cur["model.layers.1.mlp.down_proj.weight"][0, 0] = 0.95  # massive outlier (>20x RMS)

    ref_dir = tmp_path / "base"
    cur_dir = tmp_path / "cur"
    _write_fake_safetensors(ref_dir / "model.safetensors", base, bf16=True)
    _write_fake_safetensors(cur_dir / "model.safetensors", cur, bf16=True)

    cpt_rep = run_cpt_probe(cur_dir, ref_dir, label="test_cpt", ref_label="test_base")
    assert cpt_rep["stage"] == "cpt"
    assert cpt_rep["summary"]["num_projs_analyzed"] == 14
    l1_down = [r for r in cpt_rep["layers"] if r["layer"] == 1 and r["proj"] == "down_proj"][0]
    assert l1_down["max_over_rms"] > 18.0
    assert any(a["code"] == "OUTLIER_EXTREME" for a in l1_down["alerts"])
    assert l1_down["w8_outlier_tax_db"] > 0.5  # clipping outlier improves SQNR!

    sft_rep = run_sft_lora_probe(ref_dir, cur_ckpt=cur_dir, label="test_sft", ref_label="test_cpt")
    assert sft_rep["stage"] == "sft"
    sft_l1 = [r for r in sft_rep["layers"] if r["layer"] == 1 and r["proj"] == "down_proj"][0]
    assert sft_l1["delta_effective_rank"] < 15.0  # low-rank delta detected!
    assert sft_l1["rel_update_pct"] > 1.0

    parity_path = tmp_path / "qat_parity_report.json"
    parity_path.write_text(json.dumps({
        "parity_gate_pass": True,
        "offline_sim_parity": {"Native-S8": {"top1_pct": 97.4, "mean_kl": 0.012, "mean_cos": 0.998}},
    }))
    qat_rep = run_qat_quant_probe(cur_dir, parity_report=parity_path, label="test_qat")
    assert qat_rep["stage"] == "qat"
    assert qat_rep["summary"]["native_s8_top1_pct"] == 97.4

    eagle_path = tmp_path / "eagle_eval.json"
    eagle_path.write_text(json.dumps({"summary": {"short_tau": 3.45, "longctx_tau": 3.12, "vocab_coverage_pct": 98.7}}))
    eagle_rep = run_eagle_probe(eagle_path, label="test_eagle")
    assert eagle_rep["stage"] == "eagle"
    assert eagle_rep["summary"]["short_tau"] == 3.45


def test_fastapi_server_and_swanlab_export(tmp_path: Path) -> None:
    app = create_app(db_path=tmp_path / "studio.db", swanlog_dir=tmp_path / "swanlog")
    client = TestClient(app)

    assert client.get("/api/health").status_code == 200
    assert client.get("/api/videos").status_code == 200
    assert "MiniCPM-1B Train Studio" in client.get("/").text

    # Ingest log
    r = client.post(
        "/api/runs/ingest_log",
        json={
            "run_id": "ms_v21",
            "name": "ModelScope v2.1",
            "log_text": "cpt step 1/98 | loss=1.7396 | gn=3.00 | lr=1.25e-05 | 5,953 tok/s (22.0s) | vram_peak=7.53G | elapsed=0.4m",
        },
    )
    assert r.status_code == 200
    assert r.json()["inserted"]["ms_v21_cpt"] == 1

    # Upload X-Ray + export to real local SwanLab
    rng = np.random.default_rng(7)
    base = _make_mini_transformer(rng, layers=1)
    _write_fake_safetensors(tmp_path / "m" / "model.safetensors", base, bf16=True)
    rep = run_cpt_probe(tmp_path / "m", label="unit_cpt")
    assert client.post("/api/xrays/upload", json={"xray_id": "unit_cpt", "report": rep}).status_code == 200
    assert client.get("/api/xrays/unit_cpt").json()["summary"]["num_projs_analyzed"] == 7

    exp = client.post("/api/xrays/unit_cpt/export_swanlab")
    assert exp.status_code == 200
    assert exp.json()["exported"] is True
    assert list((tmp_path / "swanlog").glob("run-*"))

    # Telemetry dual-writer non-blocking fallback test
    tel = MiniCPMTelemetry(
        run_id="tel_test",
        name="tel_test",
        stage="sft",
        studio_url="http://127.0.0.1:1",  # unreachable port must not raise!
        jsonl_path=tmp_path / "tel.jsonl",
        swanlab_mode="disabled",
    )
    tel.log(step=1, metrics={"new_ce": 0.5, "kl": 0.02})
    tel.finish()
    assert (tmp_path / "tel.jsonl").is_file()


def test_stage3_spec_and_onboard_agent_tools() -> None:
    import sys

    repo_root = Path(__file__).resolve().parent.parent
    hw_spec = json.loads((repo_root / "qat" / "decode_hw_spec_full.json").read_text(encoding="utf-8"))
    assert len(hw_spec["layers"]) == 24

    for p in (str(repo_root / "app"), str(repo_root / "runtime")):
        if p not in sys.path:
            sys.path.insert(0, p)

    from aifly_tools import AIFLY_TOOLS, AiflyToolExecutor, BoardManualIndex, parse_tool_calls

    assert len(AIFLY_TOOLS) == 15

    # Verify factual 40-pin fallback works without optional local PDF extraction
    idx = BoardManualIndex(json_path=str(repo_root / "data" / "aifly_pinout_40pin.json"))
    res = idx.lookup("Pin 27 和 Pin 28 可以接 MIPI 摄像头吗？", pins_arg="27,28")
    assert res["ok"] is True
    assert len(res["pins"]) == 2
    assert any("MIPI" in n for n in res.get("warnings", res.get("notes", [])))

    # Verify XML tool call parsing + non-destructive safety guardrail
    xml_reply = (
        '<function name="board_docs">\n'
        '<param name="query">Pin 19</param>\n'
        '<param name="pins">19</param>\n'
        '</function>'
    )
    calls = parse_tool_calls(xml_reply)
    assert len(calls) == 1 and calls[0]["name"] == "board_docs"
    ex = AiflyToolExecutor(manual_json=str(repo_root / "data" / "aifly_pinout_40pin.json"), safe_readonly=True)
    out = ex.execute("file_write", {"path": "/etc/passwd", "content": "x"})
    assert out.get("ok") is False

