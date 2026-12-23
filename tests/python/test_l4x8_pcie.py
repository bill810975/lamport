"""Validation and published-number trust check for ``machines/l4x8-pcie.yaml``.

Primary sources:
- NVIDIA L4 GPU Accelerator Product Brief PB-11316-001_v01 (March 2023), Tables 2-3.
- NVIDIA Ada GPU Architecture whitepaper V2.02, Appendix D Table 5.
- NVIDIA L4 product page, https://www.nvidia.com/en-us/data-center/l4/.
- arXiv:2306.13835 and arXiv:2403.11421 (PCIe 4.0 x16 32 GB/s);
  arXiv:1903.04611v1 section 3.1.1 (13 us PCIe access latency).
- Josef Chen, arXiv:2605.30571v1 Appendix B Table 9 (Llama-3.1-8B L4 ctx=2048:
  measured eager step 69.93 ms, analytic HBM floor 54.41 ms).

The decode prediction is uncalibrated: default efficiencies and the nominal
300 GB/s GDDR6 bandwidth. Nothing is fitted to the published numbers.
"""

from __future__ import annotations

import importlib.util
from pathlib import Path
from types import ModuleType

import pytest
from lamport import machine

ROOT = Path(__file__).resolve().parents[2]
L4 = ROOT / "machines" / "l4x8-pcie.yaml"
PUBLISHED_MEASURED_MS = 69.93
PUBLISHED_FLOOR_MS = 54.41
FLOOR_BAND = 0.20


def _check_module() -> ModuleType:
    path = ROOT / "experiments" / "l4" / "check.py"
    spec = importlib.util.spec_from_file_location("l4_check", path)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def test_l4x8_pcie_validates_and_matches_published_specs() -> None:
    report = machine.check(L4)
    assert report.ok, [str(i) for i in report.issues]
    assert report.unsourced == 0
    assert report.weakest_confidence == "assumed"
    data = report.machine.data
    assert data["device_count"] == 8
    paths = {p["id"]: p for p in data["device"]["paths"]}
    tiers = {t["name"]: t for t in data["device"]["tiers"]}
    assert set(paths) == {"gddr"}
    assert set(tiers) == {"gddr"}
    assert paths["gddr"]["read_bytes_per_s"] == pytest.approx(300e9)
    assert tiers["gddr"]["kind"] == "gddr"
    assert tiers["gddr"]["capacity_bytes"] == pytest.approx(24e9)
    peaks = data["device"]["compute"]["peak_flops_per_s"]
    assert peaks["bf16"] == pytest.approx(121e12)
    assert peaks["fp16"] == pytest.approx(121e12)
    assert peaks["fp8"] == pytest.approx(242e12)
    assert peaks["int8"] == pytest.approx(242e12)
    (topo,) = data["topology"]
    assert topo["level"] == "pcie"
    assert topo["devices"] == 8
    assert topo["bytes_per_s"] == pytest.approx(32e9)
    assert topo["hop_ns"] == pytest.approx(13000.0)


def test_llama_3_1_8b_decode_against_published_l4_cell() -> None:
    pred_ms = _check_module().decode_ms(2048)
    err_floor = pred_ms / PUBLISHED_FLOOR_MS - 1.0
    err_measured = pred_ms / PUBLISHED_MEASURED_MS - 1.0
    assert abs(err_floor) <= FLOOR_BAND
    assert err_measured == pytest.approx(-0.2622, abs=0.001)


def test_check_script_reports_both_published_errors(
    capsys: pytest.CaptureFixture[str],
) -> None:
    mod = _check_module()
    assert mod.main() == 0
    out = capsys.readouterr().out
    assert "error -26.2%" in out
    assert "error -5.2%" in out
