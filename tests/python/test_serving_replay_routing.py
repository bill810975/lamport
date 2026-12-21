"""The serving replay gives the cost model the same expert routing as the calibration fit."""

from __future__ import annotations

import importlib.util
import json
from pathlib import Path
from typing import Any
from unittest.mock import patch

import numpy as np
import pytest
from lamport import _core, machine, public
from lamport import simulate as sim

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


def _predictor_states(monkeypatch: pytest.MonkeyPatch, p: public.Point) -> list[dict[str, Any]]:
    base = machine.load(ROOT / "machines" / f"{p.machine}.yaml").data
    sp = public.space(base, ())
    predictor = public.Predictor(ROOT, base, sp)
    states: list[dict[str, Any]] = []
    real_cm = predictor._cm(p.model, sp.start)

    class Spy:
        def step(self, plan_json: str, state_json: str) -> Any:
            states.append(json.loads(state_json))
            return real_cm.step(plan_json, state_json)

        def sampled_step(self, plan_json: str, state_json: str, prompts: int) -> Any:
            states.append(json.loads(state_json))
            return real_cm.sampled_step(plan_json, state_json, prompts)

    def spy_cm(self: public.Predictor, model: str, x: np.ndarray) -> Any:
        return Spy()

    monkeypatch.setattr(public.Predictor, "_cm", spy_cm)
    predictor.predict(p, sp.start)
    assert states
    return states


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


def test_cached_separates_uniform_and_routed_states() -> None:
    model = "gpt-oss-120b"
    point = _point("b200x8-nvlink", model, "bf16", "mxfp4")
    base = machine.load(ROOT / "machines" / "b200x8-nvlink.yaml").data
    plan_json = public._plan(point, public.space(base, ()).tier)
    cm = _core.CostModel(
        str(ROOT / "models" / model / "config.json"),
        str(ROOT / "machines" / "b200x8-nvlink.yaml"),
        "{}",
        None,
    )
    pop = public.default_expert_popularity(ROOT, model)
    assert pop is not None
    contexts = [1536.0] * 32
    uniform_state = json.dumps({"contexts": contexts})
    routed_state = json.dumps({"contexts": contexts, "expert_popularity": list(pop)})
    uniform_time = cm.step_time(plan_json, uniform_state)
    routed_time = cm.step_time(plan_json, routed_state)
    assert uniform_time is not None and routed_time is not None
    assert routed_time != uniform_time
    cached = sim.cached(cm.step_time)
    assert cached(plan_json, uniform_state) == uniform_time
    assert cached(plan_json, routed_state) == routed_time


def test_prompt_fits_sends_expert_popularity_for_prefill_instance() -> None:
    pop = public.default_expert_popularity(ROOT, "gpt-oss-120b")
    assert pop is not None
    assert len(set(pop)) > 1
    inst = sim.Instance("prefill", "{}", 1, 8192, expert_popularity=pop)
    states: list[dict[str, Any]] = []

    def step_time(_plan_json: str, state_json: str) -> float:
        states.append(json.loads(state_json))
        return 0.01

    assert sim._prompt_fits(step_time, inst, sim.Req(0.0, 1024, 64))
    assert len(states) == 1
    assert states[0].get("expert_popularity") == list(pop)


@pytest.mark.parametrize(
    ("machine_name", "model", "weight_format", "expert_format", "expected"),
    [
        ("b200x8-nvlink", "gpt-oss-120b", "bf16", "mxfp4", True),
        ("mi355x8-xgmi", "gpt-oss-120b", "bf16", "mxfp4", True),
        ("mi300x8-xgmi", "deepseek-v3", "fp8", None, True),
        ("h100x8-nvlink", "gpt-oss-120b", "bf16", "mxfp4", False),
        ("b200x8-nvlink", "llama-3.1-70b", "nvfp4", None, False),
    ],
)
def test_replay_state_has_expert_routing_exactly_when_predictor_does(
    monkeypatch: pytest.MonkeyPatch,
    machine_name: str,
    model: str,
    weight_format: str,
    expert_format: str | None,
    expected: bool,
) -> None:
    p = _point(machine_name, model, weight_format, expert_format)
    predictor_states = _predictor_states(monkeypatch, p)
    if expected:
        pop = predictor_states[0].get("expert_popularity")
        assert pop is not None
        assert all(s.get("expert_popularity") == pop for s in predictor_states)
        replay_states = _replay_states(p)
        assert replay_states
        assert all(s.get("expert_popularity") == pop for s in replay_states)
    else:
        assert all("expert_popularity" not in s for s in predictor_states)
        assert all("expert_popularity" not in s for s in _replay_states(p))
