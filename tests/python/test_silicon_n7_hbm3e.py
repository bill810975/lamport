"""Verification of ``silicon/n7-hbm3e.yaml`` and Challenge 8 cheapest-chip sizing result."""

from __future__ import annotations

import importlib.util
import json
import math
import sys
from pathlib import Path
from types import ModuleType
from typing import Any

import pytest
import yaml
from lamport import _core, machine, sizing
from lamport.silicon import load_silicon

ROOT = Path(__file__).resolve().parents[2]
SOURCED = ROOT / "silicon" / "n7-hbm3e.yaml"
SIZING = ROOT / "experiments" / "hackathon" / "ch8_n7_hbm3e_sizing.json"
MACHINE = ROOT / "machines" / "hbm-like.yaml"
MODEL = ROOT / "models" / "llama-3.1-70b"


def _score_mod() -> ModuleType:
    spec = importlib.util.spec_from_file_location(
        "score_ch8_n7_hbm3e", ROOT / "experiments" / "hackathon" / "score.py"
    )
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    sys.modules["score_ch8_n7_hbm3e"] = mod
    spec.loader.exec_module(mod)
    return mod


def _leaf_confidences(node: Any, prefix: str = "") -> dict[str, str]:
    if isinstance(node, dict):
        if "source" in node and isinstance(node["source"], dict):
            return {prefix: str(node["source"]["confidence"])}
        out: dict[str, str] = {}
        for k, v in node.items():
            out.update(_leaf_confidences(v, f"{prefix}.{k}" if prefix else str(k)))
        return out
    return {}


def _winning_machine() -> tuple[dict[str, Any], dict[str, Any]]:
    doc = json.loads(SIZING.read_text(encoding="utf-8"))
    best = doc["results"][0]["best"]
    m = machine.load(MACHINE).data
    for param, value in zip(doc["params"], best["values"], strict=True):
        m = sizing.vary(m, param, value)
    return m, doc


def test_n7_hbm3e_loads_strictly_with_every_figure_sourced() -> None:
    book = load_silicon(SOURCED)
    assert book.compute_format == "bf16"
    assert book.currency == "USD"
    raw = yaml.safe_load(SOURCED.read_text(encoding="utf-8"))
    figures = _leaf_confidences(raw)
    assert len(figures) == 19
    assert "assumed" not in figures.values()
    mod = _score_mod()
    confs: list[str] = []
    mod._confidences(raw, confs)
    assert len(confs) == 19
    assert confs.count("assumed") == 0
    assert mod._count_ranges(raw) == 2
    assert mod._range_ends(raw) == []
    machine_raw = yaml.safe_load(MACHINE.read_text(encoding="utf-8"))
    assert machine_raw["source"]["confidence"] == "assumed"


def test_n7_hbm3e_is_monotone_and_checks_machines() -> None:
    book = load_silicon(SOURCED)
    m, _ = _winning_machine()
    book.check(m)
    book.check(machine.load(ROOT / "machines" / "h100x8-nvlink.yaml").data)
    c0 = book.per_device(m)
    for param, value in [
        ("tier.hbm.capacity_bytes", 216e9),
        ("tier.hbm.read_bytes_per_s", 7.08e12),
        ("peak.bf16", 900e12),
        ("tier.sram.capacity_bytes", 16e6),
    ]:
        assert book.per_device(sizing.vary(m, param, value)) > c0


def test_n7_hbm3e_hbm3e_geometry_and_cost_consistency() -> None:
    book = load_silicon(SOURCED)
    m, doc = _winning_machine()
    assert doc["prices_sha256"] == book.sha256
    bd = book.breakdown(m)
    assert bd["chiplets"] == 1.0
    assert book.excluded(m) is None

    stacks = 5
    tiers = {t["name"]: t for t in m["device"]["tiers"]}
    paths = {p["id"]: p for p in m["device"]["paths"]}
    assert tiers["hbm"]["capacity_bytes"] == stacks * 36e9
    assert paths["hbm"]["read_bytes_per_s"] == pytest.approx(stacks * 1.18e12)
    assert tiers["sram"]["capacity_bytes"] == 8e6
    assert m["device"]["compute"]["peak_flops_per_s"]["bf16"] == 500e12
    assert m["device_count"] == 2
    levels = {level["level"]: level for level in m["topology"]}
    assert levels["card"]["devices"] == 2 and levels["node"]["devices"] == 1
    assert levels["card"]["bytes_per_s"] == 168e9
    assert levels["node"]["bytes_per_s"] == 28e9

    area = 9.14 + 8e6 * 0.274 / 1e6 + 500e12 * 318.84 / 1e15 + stacks * 1.18 * 12.21 + 0.196 * 45
    assert bd["area_mm2"] == pytest.approx(area)
    assert book.static_w == math.ceil(100 * area * 55 / 400) / 100
    assert book.j_per_bit["sram"] == pytest.approx(0.219e-12)
    bd_power = bd["power_w"]
    assert bd_power < 1000.0
    assert bd["yield"] == pytest.approx((1 + 0.09 * area / 1000) ** -10)
    assert bd["memory"] == pytest.approx(stacks * 36 * 8.33)
    assert bd["package"] == pytest.approx(750.0)
    assert bd["total"] == pytest.approx(bd["die"] + bd["memory"] + 750.0)


def test_ch8_n7_hbm3e_sizing_scores_and_uses_zero_host_memory(
    capsys: pytest.CaptureFixture[str],
) -> None:
    rc = _score_mod().chip(SIZING, SOURCED)
    assert rc == 0
    out = capsys.readouterr().out
    assert "cost 4,603 USD at TPOT 9.36 ms" in out
    assert "0 of 19 silicon figures assumed" in out
    assert "2 published as a range, taken at the midpoint" in out
    assert "| 8 cheapest chip |" in out

    doc = json.loads(SIZING.read_text(encoding="utf-8"))
    book = load_silicon(SOURCED)
    assert doc["prices_sha256"] == book.sha256
    assert doc["grid_size"] == 32
    assert 0 < doc["evaluated"] <= doc["grid_size"]
    result = doc["results"][0]
    assert result["tpot_target_s"] == pytest.approx(0.010)
    best = result["best"]
    assert best["excluded"] is None
    assert best["tpot_s"] <= 0.010
    assert all(
        p["tpot_s"] is None or p["tpot_s"] > 0.010
        for p in doc["points"]
        if p["cost"] < best["cost"]
    )

    m, _ = _winning_machine()
    assert book.cost(m) == pytest.approx(best["cost"], rel=1e-9)

    cm = _core.CostModel.from_machine_json(str(MODEL / "config.json"), json.dumps(m))
    plan_req = json.dumps({"weight_format": "fp8", "kv_format": "fp8", "compute_format": "bf16"})
    state = json.dumps({"contexts": [4096.0] * 32})
    res = json.loads(cm.search(plan_req, state, int(m["device_count"]), [1], "engine"))
    step = res["best"]["step"]
    assert step["feasible"] is True
    assert step["realisable_engine"] is True
    assert step["capacity_used"].get("host", 0.0) == 0.0
    assert step["tpot"] <= 0.010
    assert step["tpot"] == pytest.approx(best["tpot_s"], rel=1e-9)
