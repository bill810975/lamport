"""Pooled machine-level prefill efficiency and its shipping gate in ``evaluate.py``."""

from __future__ import annotations

import importlib.util
from dataclasses import replace
from pathlib import Path
from types import ModuleType
from typing import Any, cast

import numpy as np
import pytest
from lamport import machine, public

ROOT = Path(__file__).resolve().parents[2]
H100 = "h100x8-nvlink"


def _evaluate() -> ModuleType:
    path = ROOT / "experiments" / "public_calibration" / "evaluate.py"
    spec = importlib.util.spec_from_file_location("public_calibration_evaluate_pooled", path)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def _src(i: int) -> public.Source:
    return public.Source(f"https://example.org/run{i}", "open-benchmark", "", "raw-file")


def _point(i: int, **kw: Any) -> public.Point:
    base = public.Point(
        id=f"p{i}", source=_src(0), engine="vllm", model="llama-3.1-8b", machine=H100, tp=1,
        metric="tpot", statistic="mean", value=1.0, concurrency=8, isl=900, osl=900,
    )  # fmt: skip
    return replace(base, **kw)


def _replay_source(run: int) -> public.Source:
    return public.Source(
        f"https://github.com/SemiAnalysisAI/InferenceX/actions/runs/{run}/attempts/1",
        "open-benchmark",
        "2026-01-01",
        "raw-file",
    )


def test_pool_weights_identified_profiles_by_inverse_variance() -> None:
    ev = _evaluate()
    a = public.Estimate("prefill", 0.2, 0.18, 0.22, 0.75, True)
    b = public.Estimate("prefill", 0.3, 0.2, 0.4, 0.75, True)
    got = ev._pool_estimates([a, b])
    assert got is not None
    value, lo, hi, ratio = got
    wa = 1.0 / ((0.22 - 0.18) / 3.92) ** 2
    wb = 1.0 / ((0.4 - 0.2) / 3.92) ** 2
    assert value == pytest.approx((wa * 0.2 + wb * 0.3) / (wa + wb))
    assert lo == pytest.approx(0.18)
    assert hi == pytest.approx(0.4)
    assert ratio == pytest.approx(0.3 / 0.2)


def test_wide_profile_spread_exceeds_predeclared_tolerance() -> None:
    ev = _evaluate()
    a = public.Estimate("prefill", 0.1, 0.09, 0.11, 0.75, True)
    b = public.Estimate("prefill", 0.4, 0.35, 0.45, 0.75, True)
    got = ev._pool_estimates([a, b])
    assert got is not None
    assert got[3] > ev.PREFILL_PROFILE_RATIO


def test_profile_groups_hold_out_replay_sources_and_configurations() -> None:
    ev = _evaluate()
    replay = replace(
        _point(1, metric="tpot", concurrency=32, osl=922, source=_replay_source(11)),
        model="llama-3.1-70b",
    )
    same_profile = replace(
        _point(2, metric="ttft", statistic="median", concurrency=8, osl=922,
               source=_replay_source(12)),
        model="llama-3.1-70b",
    )  # fmt: skip
    samples = [
        replace(same_profile, id="replay-low", source=_replay_source(11)),
        same_profile,
        replace(same_profile, id="mean", statistic="mean"),
        replace(same_profile, id="other-run", source=_src(9)),
        replace(same_profile, id="other-model", model="gpt-oss-120b"),
        replace(same_profile, id="other-format", weight_format="nvfp4"),
        replace(same_profile, id="other-engine", engine="sglang"),
        replace(same_profile, id="high-conc", concurrency=32),
    ]
    groups = ev._profile_groups([replay, *samples])
    assert list(groups.values()) == [[same_profile]]


def test_pooled_prefill_drops_unidentified_profiles(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    ev = _evaluate()
    base = machine.load(ROOT / "machines" / f"{H100}.yaml").data
    p1 = _point(10, metric="ttft", statistic="median", concurrency=8, source=_replay_source(1))
    p2 = replace(p1, id="p11", source=_replay_source(2))
    p3 = _point(12, metric="ttft", statistic="median", concurrency=8,
                source=_replay_source(3), weight_format="nvfp4")  # fmt: skip
    k1 = ev._profile_key(p1)
    k2 = ev._profile_key(p3)
    groups = {k1: [p1, p2], k2: [p3]}

    def profile_fit(name: str, base: Any, points: list[public.Point], fixed: Any) -> Any:
        if points == [p3]:
            return None
        est = public.Estimate("prefill", 0.4, 0.3, 0.5, 0.75, True)
        return est, points

    monkeypatch.setattr(ev, "_profile_fit", profile_fit)
    got = ev._pooled_prefill(H100, base, {"bw": 0.8, "hop": 2e-5, "c0": 1e-3}, 0.03, groups)
    assert got is not None
    pref, ratio, used, estimates = got
    assert pref.value == pytest.approx(0.4)
    assert ratio == pytest.approx(1.0)
    assert used == [p1, p2]
    assert len(estimates) == 1


def _gate_fixture() -> tuple[dict[str, Any], public.Fit, list[public.Point], list[public.Point]]:
    base = machine.load(ROOT / "machines" / f"{H100}.yaml").data
    sp1 = public.space(base, ("bw", "hop", "c0"))
    pr1 = public.Predictor(ROOT, base, sp1)
    tpot = [_point(3000 + i, concurrency=64, source=_src(i)) for i in range(2)]
    tpot = [replace(p, value=pr1.predict(p, sp1.start)) for p in tpot]
    est1 = tuple(
        public.Estimate(n, float(v), float(v), float(v), float(v), True)
        for n, v in zip(sp1.names, sp1.start, strict=True)
    )  # fmt: skip
    f1 = public.Fit(H100, est1, tuple(tpot), tuple(p.value for p in tpot),
                    tuple(p.value for p in tpot), 2)  # fmt: skip
    ttft = [
        _point(4000 + i, metric="ttft", statistic="median", concurrency=1, source=_src(i))
        for i in range(2)
    ]
    return base, f1, ttft, tpot


def _run_pooled_gate(
    monkeypatch: pytest.MonkeyPatch, *, ratio: float, pooled: float,
    cand_errors: tuple[list[float], list[float]], base_errors: tuple[list[float], list[float]],
    old_errors: tuple[list[float], list[float]] = ([0.9], [0.9]),
) -> tuple[public.Fit | None, dict[str, Any]]:  # fmt: skip
    ev = _evaluate()
    base, f1, ttft, tpot = _gate_fixture()

    def fake_fit_points(
        root: Any, name: str, pts: Any, names: Any, *, fixed: Any = None,
        robust: bool = False, **_: Any,
    ) -> public.Fit:  # fmt: skip
        est = (
            public.Estimate("prefill", 0.5, 0.4, 0.6, 0.75, True),
            public.Estimate("t0", 0.03, 0.02, 0.04, 0.01, True),
        )
        return public.Fit(name, est, tuple(pts), tuple(p.value for p in pts),
                          tuple(p.value for p in pts), 2)  # fmt: skip

    def fake_prefill(
        name: str, base: Any, stage1: Any, t0: float, groups: Any, keep: Any = None
    ) -> Any:
        est = public.Estimate("prefill", pooled, 0.1, 0.9, 0.75, True)
        return est, ratio, [ttft[0]], [est]

    def fake_scores(
        name: str, base: Any, ttft: Any, tpot: Any, groups: Any
    ) -> tuple[list[float], list[float], list[float], list[float]]:
        return cand_errors[0], cand_errors[1], base_errors[0], base_errors[1]

    def fake_folds(name: str, base: Any, ttft: Any, tpot: Any,
                   names: tuple[str, ...]) -> tuple[list[float], list[float]]:  # fmt: skip
        if names == ("t0",):
            return base_errors
        return old_errors

    monkeypatch.setattr(ev, "_profile_groups", lambda pts: {"profile": list(ttft)})
    monkeypatch.setattr(ev, "_pooled_prefill", fake_prefill)
    monkeypatch.setattr(ev, "_pooled_scores", fake_scores)
    monkeypatch.setattr(ev, "_ttft_folds", fake_folds)
    monkeypatch.setattr(public, "fit_points", fake_fit_points)
    return cast(
        tuple[public.Fit | None, dict[str, Any]],
        ev._stage2(H100, base, ttft + tpot, tpot, f1, [], 0.5),
    )


def test_stage2_ships_pooled_prefill_that_beats_overhead_only(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    f2, info = _run_pooled_gate(
        monkeypatch,
        ratio=1.2,
        pooled=0.3,
        cand_errors=([0.1], [0.1]),
        base_errors=([0.5], [0.5]),
    )
    assert info["shipped"] and info["prefill_profiles"]["shipped"]
    assert info["estimates"]["prefill"]["value"] == pytest.approx(0.3)
    assert info["tpot_guard"]["beats_overhead_only"]
    assert f2 is not None and f2.estimates[0].value == pytest.approx(0.3)


def test_stage2_refuses_pooled_prefill_that_loses_a_held_out_test(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    f2, info = _run_pooled_gate(
        monkeypatch,
        ratio=1.2,
        pooled=0.3,
        cand_errors=([0.6], [0.1]),
        base_errors=([0.5], [0.5]),
    )
    assert not info["shipped"] and not info["prefill_profiles"]["shipped"]
    assert info["estimates"]["prefill"]["value"] != pytest.approx(0.3)
    assert not info["tpot_guard"]["beats_overhead_only"]
    assert f2 is None


def test_stage2_refuses_disagreeing_profiles(monkeypatch: pytest.MonkeyPatch) -> None:
    f2, info = _run_pooled_gate(
        monkeypatch,
        ratio=3.0,
        pooled=0.3,
        cand_errors=([0.1], [0.1]),
        base_errors=([0.5], [0.5]),
    )
    assert not info["shipped"] and not info["prefill_profiles"]["shipped"]
    assert info["prefill_profiles"]["ratio"] == pytest.approx(3.0)
    assert info["estimates"]["prefill"]["value"] != pytest.approx(0.3)
    assert f2 is None


def _run_joint_gate(
    monkeypatch: pytest.MonkeyPatch, *, joint_loso: float
) -> tuple[public.Fit | None, dict[str, Any], dict[str, Any]]:
    ev = _evaluate()
    base, f1, ttft, tpot = _gate_fixture()
    seen: dict[str, Any] = {"calls": []}

    def fake_fit_points(
        root: Any, name: str, pts: Any, names: tuple[str, ...], *, fixed: Any = None,
        robust: bool = False, **_: Any,
    ) -> public.Fit:  # fmt: skip
        est: tuple[public.Estimate, ...]
        if names == public.PREFILL_PARAMS:
            est = (
                public.Estimate("prefill", 0.3, 0.2, 0.4, 0.75, True),
                public.Estimate("t0", 0.03, 0.02, 0.04, 0.01, True),
            )
        elif names == (*ev.PARAMS, "layer"):
            seen["calls"].append((names, dict(fixed or {})))
            sp = public.space(machine.load(Path(root) / "machines" / f"{name}.yaml").data,
                              names, fixed)  # fmt: skip
            est = tuple(
                public.Estimate(n, float(v), float(v) * 0.9, float(v) * 1.1, float(v), True)
                for n, v in zip(sp.names, sp.start, strict=True)
            )
        else:
            raise AssertionError(names)
        sp = public.space(machine.load(Path(root) / "machines" / f"{name}.yaml").data,
                          names, fixed)  # fmt: skip
        pr = public.Predictor(Path(root), base, sp)
        x = np.array([e.value for e in est])
        pred = tuple(pr.predict(p, x) for p in pts)
        uncal = tuple(pr.predict(p, sp.start) for p in pts)
        return public.Fit(name, est, tuple(pts), pred, uncal, len({p.source.url for p in pts}))

    def fake_prefill(
        name: str, base: Any, stage1: Any, t0: float, groups: Any, keep: Any = None
    ) -> Any:
        est = public.Estimate("prefill", 0.3, 0.2, 0.4, 0.75, True)
        return est, 1.0, [ttft[0]], [est]

    def fake_scores(
        name: str, base: Any, ttft: Any, tpot: Any, groups: Any
    ) -> tuple[list[float], list[float], list[float], list[float]]:
        return [0.6], [0.1], [0.5], [0.5]

    def fake_folds(name: str, base: Any, ttft: Any, tpot: Any,
                   names: tuple[str, ...]) -> tuple[list[float], list[float]]:  # fmt: skip
        if names == ("t0",):
            return [0.5], [0.5]
        return [0.1], [0.1]

    def fake_decode_folds(
        name: str, base: Any, tpot: Any, names: tuple[str, ...], fixed: Any
    ) -> tuple[list[float], list[float]]:
        return [joint_loso], [joint_loso]

    def fake_joint_ttft(
        name: str, base: Any, ttft: Any, fixed: Any
    ) -> tuple[public.Fit, list[float], list[float]]:
        seen["ttft_fixed"] = dict(fixed)
        est = (public.Estimate("t0", 0.03, 0.02, 0.04, 0.01, True),)
        return (
            public.Fit(
                name,
                est,
                tuple(ttft),
                tuple(p.value for p in ttft),
                tuple(p.value for p in ttft),
                2,
            ),
            [0.1],
            [0.1],
        )

    monkeypatch.setattr(ev, "_profile_groups", lambda pts: {"profile": list(ttft)})
    monkeypatch.setattr(ev, "_pooled_prefill", fake_prefill)
    monkeypatch.setattr(ev, "_pooled_scores", fake_scores)
    monkeypatch.setattr(ev, "_ttft_folds", fake_folds)
    monkeypatch.setattr(ev, "_decode_folds", fake_decode_folds, raising=False)
    monkeypatch.setattr(ev, "_joint_ttft", fake_joint_ttft, raising=False)
    monkeypatch.setattr(public, "fit_points", fake_fit_points)
    f2, info = cast(
        tuple[public.Fit | None, dict[str, Any]],
        ev._stage2(H100, base, ttft + tpot, tpot, f1, [], 0.02),
    )
    return f2, info, seen


def test_stage2_jointly_refits_decode_with_layer_to_pass_tpot_guard(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    f2, info, seen = _run_joint_gate(monkeypatch, joint_loso=10.0)
    assert info["shipped"] and f2 is not None
    g = info["tpot_guard"]
    assert g["tpot_as_shipped_with_prefill"] <= g["tpot_held_out_run"]
    assert g["tpot_in_sample"] == pytest.approx(g["tpot_as_shipped_with_prefill"])
    assert info["_joint_decode"]["estimates"]["layer"]["identified"]
    assert any(names == ("bw", "hop", "c0", "layer") and fixed == {"prefill": 0.3}
               for names, fixed in seen["calls"])  # fmt: skip
    assert seen["ttft_fixed"]["layer"] > 0
    assert seen["ttft_fixed"]["prefill"] == pytest.approx(0.3)


def test_stage2_refuses_joint_refit_that_still_fails_tpot_guard(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    f2, info, seen = _run_joint_gate(monkeypatch, joint_loso=0.0)
    assert not info["shipped"] and f2 is None
    assert "_joint_decode" not in info
    assert info["tpot_guard"]["tpot_as_shipped_with_prefill"] > \
        info["tpot_guard"]["tpot_held_out_run"]  # fmt: skip
    assert any(names == ("bw", "hop", "c0", "layer")
               for names, _ in seen["calls"])  # fmt: skip
