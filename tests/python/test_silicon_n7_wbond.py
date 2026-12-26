"""Reconcile Challenge 8's wafer-bonded entry with the silicon model and its sizing output."""

from __future__ import annotations

import itertools
import json
import math
import tempfile
from pathlib import Path
from typing import Any

import pytest
import yaml
from lamport import _core, machine, sizing
from lamport.silicon import load_silicon

ROOT = Path(__file__).resolve().parents[2]
BOOK = ROOT / "silicon/n7-wbond.yaml"
GRID = ROOT / "experiments/hackathon/ch8_n7_wbond_sizing.json"


def _figures(node: dict[str, Any], path: str = "") -> dict[str, str]:
    if "source" in node:
        return {path: str(node["source"]["confidence"])}
    out: dict[str, str] = {}
    for key, val in node.items():
        if isinstance(val, dict):
            out.update(_figures(val, f"{path}.{key}".lstrip(".")))
    return out


def _winner() -> tuple[dict[str, Any], dict[str, Any]]:
    grid = json.loads(GRID.read_text(encoding="utf-8"))
    best = grid["results"][0]["best"]
    device = machine.load(ROOT / "machines/fractile-like.yaml").data
    for param, value in zip(grid["params"], best["values"], strict=True):
        device = sizing.vary(device, param, value)
    return device, grid


def test_wbond_geometry_yield_and_cost() -> None:
    raw = yaml.safe_load(BOOK.read_text(encoding="utf-8"))
    figures = _figures(raw)
    assert len(figures) == 36
    assert [k for k, v in figures.items() if v == "assumed"] == []
    book = load_silicon(BOOK)
    device, _ = _winner()
    parts = book.breakdown(device)
    wb = book.wafer_bonded
    assert wb is not None
    density = float(wb["layer_per_area"])
    area = parts["area_mm2"]
    assert area == pytest.approx(25e9 / (4 * density))
    tiers = {t["name"]: t for t in device["device"]["tiers"]}
    assert tiers["stacked_dram"]["capacity_bytes"] == 25e9
    assert book.static_w == math.ceil(100 * area * 55 / 400) / 100
    assert parts["power_w"] < 1000 and book.excluded(device) is None
    layer = density * area
    layers = 4
    assert book.stacked_layers(device) == pytest.approx((layers, layer))
    sites = book.bonded_sites(area)
    pitch = math.sqrt(area) + 0.2
    assert sites == math.floor(math.pi * ((145 / pitch) ** 2 - 290 / (math.sqrt(2) * pitch)))
    logic = (1 + 0.09 * area / 1000) ** -10
    dram = 0.975 * (1 + 0.058 * area / 1000) ** -10
    stack = ((9500 + layers * (3275.23 + 1000)) / sites + 10.0) / (
        logic * dram * 0.95**layers * 0.99)  # fmt: skip
    assert parts["memory"] == pytest.approx(stack - book.die_cost(area))
    assert parts["die"] == pytest.approx(book.die_cost(area))


def test_wbond_layers_are_capped_at_four() -> None:
    raw = yaml.safe_load(BOOK.read_text(encoding="utf-8"))
    max_layers = raw["wafer_bonded"]["max_layers"]
    assert max_layers["value"] == 4
    assert max_layers["source"]["confidence"] == "paper"
    book = load_silicon(BOOK)
    device, _ = _winner()
    small = sizing.vary(device, "peak.bf16", 120e12)
    parts = book.breakdown(small)
    wb = book.wafer_bonded
    assert wb is not None
    floor = 25e9 / (4 * float(wb["layer_per_area"]))
    assert parts["area_mm2"] == pytest.approx(floor)
    assert book.stacked_layers(small) == pytest.approx((4, 25e9 / 4))
    big = sizing.vary(device, "peak.bf16", 700e12)
    assert book.stacked_layers(big)[0] == 4


def test_wbond_cost_is_monotone_along_grid_axes() -> None:
    book = load_silicon(BOOK)
    device, _ = _winner()
    axes: list[tuple[str, list[float]]] = [
        ("peak.bf16", [120e12, 140e12, 160e12, 180e12, 200e12, 220e12, 225e12,
                       431e12, 432e12, 433e12, 675e12, 676e12, 1160e12, 1170e12]),
        ("tier.sram.capacity_bytes", [40e6, 400e6, 569e6, 570e6, 1e9, 1.2e9]),
        ("level.card.devices", [1, 2, 4, 8]),
        ("level.node.devices", [1, 2]),
    ]  # fmt: skip
    for param, values in axes:
        costs = [book.cost(sizing.vary(device, param, value)) for value in values]
        assert all(b >= a for a, b in itertools.pairwise(costs)), param


def test_wbond_215_reproduces_177_90_memory() -> None:
    raw = yaml.safe_load((ROOT / "silicon/n7-wow-25gb.yaml").read_text(encoding="utf-8"))
    src = {"ref": "test", "confidence": "estimate"}
    raw["wafer_bonded"] = {
        "dram_wafer_price": {"value": 3275.23, "source": src},
        "bond_wafer_price": {"value": 1000, "source": src},
        "bond_yield": {"value": 0.95, "source": src},
        "dram_wafer_yield": {"value": 0.975, "source": src},
        "defect_density_per_cm2": {"value": 0.058, "source": src},
        "attach_yield": {"value": 0.99, "source": src},
        "layer_per_area": {"value": 20e9 / 800, "source": src},
        "max_layers": {"value": 4, "source": src},
        "test_price": {"value": 0, "source": src},
        "scribe_mm": {"value": 0.2, "source": src},
        "edge_loss_mm": {"value": 5, "source": src},
    }
    del raw["memory"]["stacked_dram"]
    p = Path(tempfile.mkdtemp()) / "w215.yaml"
    p.write_text(yaml.safe_dump(raw), encoding="utf-8")
    book = load_silicon(p)
    device = machine.load(ROOT / "machines/fractile-like.yaml").data
    for param, value in [
        ("level.card.devices", 4),
        ("tier.sram.capacity_bytes", 4e7),
        ("tier.stacked_dram.capacity_bytes", 25e9),
        ("tier.stacked_dram.read_bytes_per_s", 5e12),
    ]:
        device = sizing.vary(device, param, value)
    parts = book.breakdown(device)
    layers, layer = book.stacked_layers(device)
    assert layers == 4
    assert layer == pytest.approx(20e9 / 800 * 254.58)
    assert parts["area_mm2"] == pytest.approx(254.58)
    # #215: 213 sites, 4 layers, stack / 0.99 - bare logic = 177.90 per device.
    assert parts["memory"] == pytest.approx(177.90, abs=0.01)


def test_wbond_winner_serves_fp8_without_spilling() -> None:
    device, grid = _winner()
    book = load_silicon(BOOK)
    assert grid["prices_sha256"] == book.sha256
    result = grid["results"][0]
    best = result["best"]
    assert device["device_count"] == 4 and best["split"]["tp"] == 4
    assert book.cost(device) == pytest.approx(best["cost"])
    assert all(p["tpot_s"] is None or p["tpot_s"] > 0.010
               for p in grid["points"] if p["cost"] < best["cost"])  # fmt: skip
    model = str(ROOT / "models/llama-3.1-70b/config.json")
    cm = _core.CostModel.from_machine_json(model, json.dumps(device))
    request = json.dumps({"weight_format": "fp8", "kv_format": "fp8", "compute_format": "bf16"})
    state = json.dumps({"contexts": [4096.0] * 32})
    step = json.loads(cm.search(request, state, 4, [1], "engine"))["best"]["step"]
    assert step["feasible"] and step["realisable_engine"]
    assert step["capacity_used"]["host"] == 0
    assert step["tpot"] <= 0.010
