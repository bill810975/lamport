"""The vLLM profile against the independent oracle past the committed table (engine profiles R2c).

``tests/fixtures/legality/vllm-0.34.0.json`` covers 1-64 devices. Here the oracle
(``tools/legality_oracle.py``, read from each model's config without Lamport's inventory) is
computed on the fly, and the Rust profile (``_core.CostModel.engine_refusals``) must give the same
verdict on every split of every device count from 65 to 128 and of composite counts up to 1024.
"""

from __future__ import annotations

import importlib.util
import json
import sys
from pathlib import Path
from types import ModuleType

import pytest
from lamport import _core
from lamport.reference.costmodel import Plan

ROOT = Path(__file__).resolve().parents[2]
MACHINE = str(ROOT / "machines/h100x8-nvlink.yaml")
DEVICES = [*range(65, 129), 144, 192, 256, 384, 512, 768, 1024]
MODELS = sorted(p.parent.name for p in (ROOT / "models").glob("*/config.json"))


def _oracle() -> ModuleType:
    spec = importlib.util.spec_from_file_location(
        "legality_oracle", ROOT / "tools/legality_oracle.py"
    )
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    sys.modules["legality_oracle"] = mod
    spec.loader.exec_module(mod)
    return mod


ORACLE = _oracle()


@pytest.mark.parametrize("model", MODELS)
def test_profile_matches_oracle_to_1024_devices(model: str) -> None:
    config = ROOT / "models" / model / "config.json"
    f = ORACLE.facts(json.loads(config.read_text(encoding="utf-8")))
    native = _core.CostModel(str(config), MACHINE)
    mismatches = []
    for n in DEVICES:
        for tp, dp, pp, ep in ORACLE.domain(f, n):
            oracle = ORACLE.refusals(f, tp, dp, pp, ep)
            plan = Plan(tp=tp, dp=dp, pp=pp, expert_parallel=ep).to_json()
            rust = json.loads(native.engine_refusals("vllm", plan))
            if bool(oracle) != bool(rust):
                mismatches.append((n, tp, dp, pp, ep, oracle, rust))
    assert not mismatches, mismatches[:5]


def test_refusal_messages_name_rule_and_source() -> None:
    native = _core.CostModel(str(ROOT / "models/deepseek-v3/config.json"), MACHINE)
    msgs = json.loads(native.engine_refusals("vllm", Plan(tp=32).to_json()))
    assert any("vllm@0.34.0" in m and "fp8_row" in m and "fp8_utils.py" in m for m in msgs), msgs
    assert json.loads(native.engine_refusals("vllm", Plan(tp=8).to_json())) == []
