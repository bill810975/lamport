"""Validation and trust-check checks for ``machines/mi300a4-xgmi.yaml``.

See ``experiments/mi300a/check.py`` for the uncalibrated comparison with the published
AMD Instinct MI300A prefill latency (Jarmusch and Chandrasekaran, arXiv:2611.07198v1).
"""

from __future__ import annotations

import importlib.util
from pathlib import Path
from types import ModuleType

import pytest
from lamport import machine

ROOT = Path(__file__).resolve().parents[2]
MI300A = ROOT / "machines" / "mi300a4-xgmi.yaml"
CHECK = ROOT / "experiments" / "mi300a" / "check.py"


def _check_module() -> ModuleType:
    spec = importlib.util.spec_from_file_location("mi300a_check", CHECK)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def test_mi300a4_xgmi_validates_with_one_sourced_tier_and_mesh() -> None:
    report = machine.check(MI300A)
    assert report.ok, [str(i) for i in report.issues]
    assert report.issues == ()
    assert report.unsourced == 0
    assert report.weakest_confidence == "paper"

    data = report.machine.data
    assert data["device_count"] == 4
    # No padding: one real memory tier and path, and one populated topology level.
    assert [p["id"] for p in data["device"]["paths"]] == ["hbm"]
    assert [t["name"] for t in data["device"]["tiers"]] == ["hbm"]
    assert len(data["topology"]) == 1

    (hbm_path,) = data["device"]["paths"]
    assert hbm_path["read_bytes_per_s"] == pytest.approx(5.3e12)
    assert hbm_path["latency_ns"] == pytest.approx(346)
    (hbm_tier,) = data["device"]["tiers"]
    assert hbm_tier["kind"] == "hbm"
    assert hbm_tier["capacity_bytes"] == pytest.approx(128e9)
    assert hbm_tier["uses"] == ["weights", "kv", "scratch"]
    assert hbm_tier["kv_formats"] == ["bf16", "fp8"]

    compute = data["device"]["compute"]
    assert compute["peak_flops_per_s"] == {
        "fp32": pytest.approx(122.6e12),
        "tf32": pytest.approx(490.3e12),
        "bf16": pytest.approx(980.6e12),
        "fp16": pytest.approx(980.6e12),
        "fp8": pytest.approx(1961.2e12),
        "int8": pytest.approx(1961.2e12),
    }
    assert compute["efficiency"] == {
        "decode": pytest.approx(0.60),
        "prefill": pytest.approx(0.60),
        "attention": pytest.approx(0.60),
    }

    (topology,) = data["topology"]
    assert topology["level"] == "xgmi"
    assert topology["devices"] == 4
    assert topology["bytes_per_s"] == pytest.approx(384e9)
    assert topology["link_bytes_per_s"] == pytest.approx(128e9)
    assert topology["hop_ns"] == pytest.approx(690)
    assert data["capabilities"] == {"hal_level": 0, "decode_from_host": False}


def test_mi300a_trust_check_responds_to_machine_figures(tmp_path: Path) -> None:
    mod = _check_module()
    baseline = mod.evaluate_prefill(MI300A)
    assert baseline["predicted_ms"] > 0.0
    assert baseline["published_ms"] == mod.PUBLISHED_MS
    assert baseline["error"] == pytest.approx(
        baseline["predicted_ms"] / baseline["published_ms"] - 1.0
    )

    slower_compute = tmp_path / "slower_compute.yaml"
    slower_compute.write_text(
        MI300A.read_text(encoding="utf-8").replace("prefill: 0.60", "prefill: 0.30"),
        encoding="utf-8",
    )
    assert mod.predict_prefill_ms(slower_compute) > baseline["predicted_ms"]

    weak_attention = tmp_path / "weak_attention.yaml"
    weak_attention.write_text(
        MI300A.read_text(encoding="utf-8").replace("attention: 0.60", "attention: 0.30"),
        encoding="utf-8",
    )
    assert mod.predict_prefill_ms(weak_attention) > baseline["predicted_ms"]
