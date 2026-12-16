"""Split legality (#163): the reference refuses the TP values vLLM refuses."""

from __future__ import annotations

import json
from pathlib import Path

import pytest
from lamport.cli import main
from lamport.reference import layers, machine
from lamport.reference.costmodel import CostModel, Plan
from lamport.reference.layers import tp_admits
from lamport.reference.search import SplitSpace, candidates

ROOT = Path(__file__).resolve().parents[2]
MODELS = sorted(p.parent.name for p in (ROOT / "models").glob("*/config.json"))


def _cm(model: str) -> CostModel:
    cfg = json.loads((ROOT / "models" / model / "config.json").read_text(encoding="utf-8"))
    m = machine.load(ROOT / "machines" / "h100x8-nvlink.yaml")
    return CostModel(layers.from_config(model, cfg), m)


def _tps(model: str, devices: int) -> set[int]:
    return {p.tp for p in candidates(_cm(model), Plan(), SplitSpace(devices), 64)}


@pytest.mark.parametrize("model", MODELS)
def test_every_candidate_splits_every_unit_whole(model: str) -> None:
    cm = _cm(model)
    assert cm.model.tp_units
    for devices in range(1, 65):
        for p in candidates(cm, Plan(), SplitSpace(devices), 64):
            assert all(tp_admits(u, p.tp, p.expert_parallel) for u in cm.model.tp_units), p


@pytest.mark.parametrize(
    ("model", "tp"),
    [
        ("qwen3.5-27b", 3),  # 4 KV heads; layer 0 is linear attention
        ("qwen3.5-27b", 16),  # 24 query heads
        ("qwen3-next-80b-a3b", 32),  # 16 query heads
        ("gemma-3-1b", 8),  # 4 query heads
        ("deepseek-v3", 3),  # MLA: 128 query heads
        ("kimi-k2", 6),  # MLA: 64 query heads
        ("llama-3.1-70b", 24),  # 64 query heads
        ("qwen3-30b-a3b", 12),  # 32 query heads
    ],
)
def test_known_refusals(model: str, tp: int) -> None:
    assert tp not in _tps(model, tp)


def test_plan_no_longer_picks_tp3(tmp_path: Path) -> None:
    """The reported case: 3 devices, Qwen3.5-27B, vLLM. TP3 was planned and marked realisable."""
    out = tmp_path / "plan.json"
    rc = main([
        "plan", "--model", str(ROOT / "models" / "qwen3.5-27b"),
        "--machine", str(ROOT / "machines" / "h100x8-nvlink.yaml"), "--devices", "3",
        "--concurrency", "64", "--context", "4096", "--engine", "vllm", "-o", str(out),
    ])  # fmt: skip
    assert rc == 0
    assert json.loads(out.read_text(encoding="utf-8"))["split"]["tp"] != 3
    launch = json.loads(out.with_suffix(".vllm.json").read_text(encoding="utf-8"))
    assert launch["realisable"]


def test_gpt_oss_on_seven_devices_is_realisable(tmp_path: Path) -> None:
    """gpt-oss-120b on 7 devices used to plan one EP engine with DP 7, which vLLM refuses
    (2880 % 7); planning for vLLM now picks a split vLLM accepts."""
    out = tmp_path / "plan.json"
    rc = main([
        "plan", "--model", str(ROOT / "models" / "gpt-oss-120b"),
        "--machine", str(ROOT / "machines" / "h100x8-nvlink.yaml"), "--devices", "7",
        "--concurrency", "64", "--context", "4096", "--engine", "vllm", "-o", str(out),
    ])  # fmt: skip
    assert rc == 0
    launch = json.loads(out.with_suffix(".vllm.json").read_text(encoding="utf-8"))
    assert launch["realisable"], launch["unrealised"]
