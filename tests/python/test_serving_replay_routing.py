"""The serving replay gives the cost model the same expert routing as the calibration fit."""

from __future__ import annotations

import importlib.util
import json
from pathlib import Path
from typing import Any
from unittest.mock import patch

import pytest
from lamport import machine, public

ROOT = Path(__file__).resolve().parents[2]
SCRIPT = ROOT / "experiments" / "public_calibration" / "serving.py"
SPEC = importlib.util.spec_from_file_location("serving_replay_routing", SCRIPT)
assert SPEC and SPEC.loader
serving = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(serving)


def _point(
    machine_name: str, model: str, weight_format: str, expert_format: str | None
) -> public.Point:
    return public.Point(
        id="routing",
        source=public.Source("https://example.org", "open-benchmark", "2026-12-17", "raw-file"),
        engine="vllm",
        engine_version="vllm/vllm-openai:v0.22.0",
        model=model,
        machine=machine_name,
        tp=8,
        metric="tpot",
        statistic="mean",
        value=0.01,
        concurrency=1,
        isl=32,
        osl=4,
        weight_format=weight_format,
        kv_format="bf16",
        expert_format=expert_format,
    )


def _replay_states(p: public.Point) -> list[dict[str, Any]]:
    states: list[dict[str, Any]] = []
    simulate = serving.sim.simulate

    def capture(step_time: Any, *args: Any, **kwargs: Any) -> Any:
        def record(plan_json: str, state_json: str) -> float | None:
            state: dict[str, Any] = json.loads(state_json)
            states.append(state)
            value = step_time(plan_json, state_json)
            return None if value is None else float(value)

        return simulate(record, *args, **kwargs)

    with patch.object(serving.sim, "simulate", capture):
        serving.replay(p, None)
    assert states
    return states


@pytest.mark.parametrize(
    ("machine_name", "model", "weight_format", "expert_format", "expected"),
    [
        ("b200x8-nvlink", "gpt-oss-120b", "bf16", "mxfp4", True),
        ("mi355x8-xgmi", "gpt-oss-120b", "bf16", "mxfp4", True),
        ("h100x8-nvlink", "gpt-oss-120b", "bf16", "mxfp4", False),
        ("b200x8-nvlink", "llama-3.1-70b", "nvfp4", None, False),
    ],
)
def test_replay_state_has_expert_routing_exactly_when_predictor_does(
    machine_name: str,
    model: str,
    weight_format: str,
    expert_format: str | None,
    expected: bool,
) -> None:
    p = _point(machine_name, model, weight_format, expert_format)
    base = machine.load(ROOT / "machines" / f"{machine_name}.yaml").data
    predictor_pops = (
        public.default_expert_popularity(ROOT, model)
        if public._has_native_expert_compute(base, p)
        else None
    )
    assert (predictor_pops is not None) is expected
    if expected:
        assert predictor_pops is not None
        for state in _replay_states(p):
            assert state["expert_popularity"] == list(predictor_pops)
    else:
        for state in _replay_states(p):
            assert "expert_popularity" not in state
