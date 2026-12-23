"""Fit public calibrations and measure their held-out accuracy.

Usage: ``python experiments/public_calibration/evaluate.py``

For each machine with vLLM points in the InferenceMAX corpus (and each machine with multi-model
SGLang points across InferenceMAX and ``sglang.yaml``):
1. fit PARAMS on every usable point and write ``calibrations/public/<machine>.<engine>.calib.yaml``
   for shipped configurations (``SGLANG_SHIPPED`` gates SGLang shipping; others stay reproducible);
2. leave-one-source-out (each benchmark run predicted by a fit to the others);
3. leave-one-model-out (each model predicted by a fit to the other models: the honest test for
   a deployment of a model nobody has measured);
4. external validation (vLLM), never fitted: NVIDIA's NIM benchmarking page (engine not stated;
   includes Llama-3.1-8B, a model absent from the fit set) and AMD's ROCm blog (an older vLLM,
   and Llama-3.1-405B).

Results: ``results/public_calibration/summary.json`` (vLLM), ``summary_sglang.json`` (SGLang),
``calibrations/public/index.json`` and Markdown tables on stdout. Points the uncalibrated model
can't fit in memory (the engine queues requests instead) are excluded from every fit and every
score, and counted.
"""

from __future__ import annotations

import json
import math
import re
import sys
from collections import defaultdict
from collections.abc import Callable, Mapping, Sequence
from pathlib import Path
from typing import Any

import numpy as np
from lamport import machine, public

ROOT = Path(__file__).resolve().parents[2]
CORPUS = ROOT / "calibrations" / "public" / "corpus"
RESULTS = ROOT / "results" / "public_calibration"
PARAMS = ("bw", "hop", "c0")
MACHINES = (
    "h100x8-nvlink", "h200x8-nvlink", "b200x8-nvlink",
    "mi300x8-xgmi", "mi325x8-xgmi", "mi355x8-xgmi",
)  # fmt: skip
SGLANG_MACHINES = (
    "a100x8-nvlink", "b200x8-nvlink", "h200x8-nvlink",
    "mi300x8-xgmi", "mi325x8-xgmi", "mi355x8-xgmi",
)  # fmt: skip
# B200 ships since Qwen3-235B-A22B joined its corpus (13 non-DeepSeek TPOT points of 40):
# held-out-model error 25%, against 55% with only four non-DeepSeek points.
# H200 ships since Gemma 4 (12B, 26B-A4B, 31B) joined DeepSeek-R1 (21 TPOT points, 4 models):
# held-out-run error 9%, held-out-model error 18% (against 38% uncalibrated).
# MI325X: Qwen3.5 and DeepSeek-R1, 45 TPOT points from 8 runs (27% run, 27% model).
# MI355X: Qwen3.5 and DeepSeek-R1, 55 TPOT points from 8 runs (22% run, 13% model).
SGLANG_SHIPPED = frozenset(
    {"b200x8-nvlink", "h200x8-nvlink", "mi300x8-xgmi", "mi325x8-xgmi", "mi355x8-xgmi"}
)
# A100 has one SGLang model (Llama-3.1-70B, one source), so no held-out test: reproducible only. Its
# external check is NVIDIA NIM's A100 rows (engine not stated), never fitted.
SGLANG_EXTERNAL = frozenset({"a100x8-nvlink"})
ENGINE = "vllm"
# Identified per-profile prefill efficiencies must agree within this factor; a wider spread
# signals a kernel-dispatch confounder (MI355X MXFP4 vs FP8), not one machine's prefill stack.
PREFILL_PROFILE_RATIO = 2.0
PREFILL_REPLAY_MIN_CONCURRENCY = 32
PREFILL_REPLAY_MAX_OSL = 1024
ProfileKey = tuple[str, str, str, str, str, str | None, bool, int, int]


def _predictor(name: str) -> tuple[dict[str, Any], public.Space, public.Predictor]:
    base = machine.load(ROOT / "machines" / f"{name}.yaml").data
    sp = public.space(base, PARAMS)
    return base, sp, public.Predictor(ROOT, base, sp)


def _usable(
    pts: Sequence[public.Point], pr: public.Predictor, sp: public.Space
) -> tuple[list[public.Point], int]:
    out, dropped = [], 0
    for p in pts:
        try:
            pr.predict(p, sp.start)
        except ValueError:
            dropped += 1
            continue
        out.append(p)
    return out, dropped


def _stats(err: Sequence[float]) -> dict[str, float | int]:
    e = np.asarray(err, dtype=float)
    if e.size == 0:
        return {"n": 0}
    a = np.abs(e)
    return {"n": int(e.size), "median_abs": float(np.median(a)),
            "p90_abs": float(np.percentile(a, 90)), "bias": float(np.median(e)),
            "within_20pct": float(np.mean(a <= 0.20))}  # fmt: skip


def _x(f: public.Fit) -> np.ndarray:
    return np.array([e.value for e in f.estimates])


def _nominal_osl(osl: int) -> int:
    return round(osl / 0.9)


def _run_id(p: public.Point) -> str | None:
    m = re.fullmatch(
        r"https://github\.com/[^/]+/[^/]+/actions/runs/(\d+)(?:/attempts/\d+)?/?",
        p.source.url,
    )
    return m[1] if m else None


def _profile_key(p: public.Point) -> ProfileKey:
    return (
        p.machine,
        p.engine_version,
        p.model,
        p.weight_format,
        p.kv_format,
        p.expert_format,
        p.expert_parallel,
        p.pp,
        p.dp,
    )


def _profile_groups(pts: Sequence[public.Point]) -> dict[ProfileKey, list[public.Point]]:
    """Low-concurrency median TTFT rows from non-replay sources, grouped by replay profile."""
    runs = [
        p
        for p in pts
        if p.engine == "vllm"
        and p.metric == "tpot"
        and p.concurrency >= PREFILL_REPLAY_MIN_CONCURRENCY
        and _nominal_osl(p.osl) <= PREFILL_REPLAY_MAX_OSL
    ]
    if not runs:
        return {}
    held = {_run_id(p) for p in runs}
    if None in held:
        return {}
    wanted = {_profile_key(p) for p in runs}
    groups: dict[ProfileKey, list[public.Point]] = defaultdict(list)
    for p in pts:
        if p.engine != "vllm" or not _prefill(p) or p.statistic != "median":
            continue
        run = _run_id(p)
        if run is not None and run not in held and _profile_key(p) in wanted:
            groups[_profile_key(p)].append(p)
    return dict(groups)


def _pool_estimates(
    estimates: Sequence[public.Estimate],
) -> tuple[float, float, float, float] | None:
    if not estimates:
        return None
    values = [e.value for e in estimates]
    ratio = max(values) / min(values) if min(values) > 0 else math.inf
    weights = []
    for e in estimates:
        half = (e.hi - e.lo) / 3.92
        weights.append(1.0 / (half * half) if half > 0 and math.isfinite(half) else 0.0)
    if sum(weights) <= 0:
        weights = [1.0] * len(estimates)
    total = sum(weights)
    value = sum(w * e.value for w, e in zip(weights, estimates, strict=True)) / total
    return value, min(e.lo for e in estimates), max(e.hi for e in estimates), ratio


def _profile_fit(
    name: str, base: dict[str, Any], points: list[public.Point], fixed: Mapping[str, float]
) -> tuple[public.Estimate, list[public.Point]] | None:
    sp = public.space(base, ("prefill",), fixed)
    pr = public.Predictor(ROOT, base, sp)
    usable = []
    for p in points:
        try:
            pr.predict(p, sp.start)
        except ValueError:
            continue
        usable.append(p)
    if len(usable) < 2:
        return None
    fit = public.fit_points(ROOT, name, usable, ("prefill",), fixed=fixed)
    (eff,) = fit.estimates
    return (eff, usable) if eff.identified else None


def _pooled_prefill(
    name: str,
    base: dict[str, Any],
    stage1: Mapping[str, float],
    t0: float,
    groups: Mapping[ProfileKey, list[public.Point]],
    keep: Callable[[public.Point], bool] | None = None,
) -> tuple[public.Estimate, float, list[public.Point], list[public.Estimate]] | None:
    """Inverse-variance pool of identified profile fits, with their max/min spread."""
    fixed = {**stage1, "t0": t0}
    estimates: list[public.Estimate] = []
    used: list[public.Point] = []
    for key, points in sorted(groups.items(), key=lambda item: str(item[0])):
        if key[0] != name:
            continue
        picked = [p for p in points if keep is None or keep(p)]
        got = _profile_fit(name, base, picked, fixed)
        if got is None:
            continue
        eff, usable = got
        estimates.append(eff)
        used.extend(usable)
    pooled = _pool_estimates(estimates)
    if pooled is None:
        return None
    value, lo, hi, ratio = pooled
    default = float(public.space(base, ("prefill",)).start[0])
    pref = public.Estimate("prefill", value, lo, hi, default, bool(estimates))
    return pref, ratio, used, estimates


def _decode(p: public.Point) -> bool:
    """The decode fit's points: TPOT (the external sources' ITL and end-to-end latency are
    scored with it; throughput points are left to ``serving.py``)."""
    return p.metric in ("tpot", "itl", "e2e")


def _prefill(p: public.Point) -> bool:
    return public.prefill_point(p)


def _fixed(f: public.Fit) -> dict[str, float]:
    return {e.name: e.value for e in f.estimates}


def _ttft_scores(
    name: str, base: dict[str, Any], ttft: list[public.Point], tpot: list[public.Point],
    f1: public.Fit, names: tuple[str, ...],
) -> tuple[public.Fit, list[float], list[float]]:  # fmt: skip
    """Fit ``names`` to the TTFT points (decode held at stage 1) and score it held out by run
    and by model; when a run or model is held out, stage 1 is refitted without it too. The TTFT
    fits are robust (Huber); the stage-1 TPOT refits are not."""
    f2 = public.fit_points(ROOT, name, ttft, names, fixed=_fixed(f1), robust=True)
    loso, lomo = _ttft_folds(name, base, ttft, tpot, names)
    return f2, loso, lomo


def _ttft_folds(
    name: str, base: dict[str, Any], ttft: list[public.Point], tpot: list[public.Point],
    names: tuple[str, ...],
) -> tuple[list[float], list[float]]:  # fmt: skip
    def stage1_without(url: str) -> dict[str, float]:
        rest = [p for p in tpot if p.source.url != url]
        return _fixed(public.fit_points(ROOT, name, rest, PARAMS))

    held = public.leave_one_source_out(ROOT, name, ttft, names, fixed_for=stage1_without,
                                       robust=True)  # fmt: skip
    loso = [h.error for h in held]
    lomo: list[float] = []
    for model in sorted({p.model for p in ttft}):
        rest1 = [p for p in tpot if p.model != model]
        rest2 = [p for p in ttft if p.model != model]
        if not rest1 or not rest2:
            continue
        fx = _fixed(public.fit_points(ROOT, name, rest1, PARAMS))
        g = public.fit_points(ROOT, name, rest2, names, fixed=fx, robust=True)
        prm = public.Predictor(ROOT, base, public.space(base, names, fx))
        lomo += [prm.predict(p, _x(g)) / p.value - 1 for p in ttft if p.model == model]
    return loso, lomo


def _pooled_scores(
    name: str, base: dict[str, Any], ttft: list[public.Point], tpot: list[public.Point],
    groups: Mapping[ProfileKey, list[public.Point]],
) -> tuple[list[float], list[float], list[float], list[float]]:  # fmt: skip
    """Pooled-prefill held-out errors by run and model, with the overhead-only baseline."""

    def fold(
        stage1: Mapping[str, float], held: list[public.Point], train: list[public.Point],
        keep: Callable[[public.Point], bool],
    ) -> tuple[list[float], list[float]]:  # fmt: skip
        if train:
            t0 = _fixed(public.fit_points(ROOT, name, train, ("t0",), fixed=stage1, robust=True))[
                "t0"
            ]
        else:
            t0 = float(public.space(base, ("t0",), stage1).start[0])
        pooled = _pooled_prefill(name, base, stage1, t0, groups, keep)
        default = float(public.space(base, ("prefill",)).start[0])
        value = default if pooled is None or pooled[1] > PREFILL_PROFILE_RATIO else pooled[0].value
        sp_c = public.space(base, ("prefill", "t0"), stage1)
        pr_c = public.Predictor(ROOT, base, sp_c)
        x_c = np.array([value, t0])
        sp_b = public.space(base, ("t0",), stage1)
        pr_b = public.Predictor(ROOT, base, sp_b)
        x_b = np.array([t0])
        return (
            [pr_c.predict(p, x_c) / p.value - 1 for p in held],
            [pr_b.predict(p, x_b) / p.value - 1 for p in held],
        )

    loso: list[float] = []
    lomo: list[float] = []
    b_loso: list[float] = []
    b_lomo: list[float] = []
    for url in sorted({p.source.url for p in ttft}):
        held = [p for p in ttft if p.source.url == url]
        rest = [p for p in ttft if p.source.url != url]
        stage1 = _fixed(
            public.fit_points(ROOT, name, [p for p in tpot if p.source.url != url], PARAMS)
        )
        c, b = fold(stage1, held, rest, lambda p, url=url: p.source.url != url)
        loso += c
        b_loso += b
    for model in sorted({p.model for p in ttft}):
        rest1 = [p for p in tpot if p.model != model]
        rest2 = [p for p in ttft if p.model != model]
        if not rest1 or not rest2:
            continue
        stage1 = _fixed(public.fit_points(ROOT, name, rest1, PARAMS))
        held = [p for p in ttft if p.model == model]
        c, b = fold(stage1, held, rest2, lambda p, model=model: p.model != model)
        lomo += c
        b_lomo += b
    return loso, lomo, b_loso, b_lomo


def _med(e: list[float]) -> float:
    return float(np.median(np.abs(e))) if e else math.inf


def _shipped_predictor(
    base: dict[str, Any], f2: public.Fit | None, names: tuple[str, ...] = PARAMS
) -> public.Predictor:
    """Stage-1 parameters (``_x`` of the stage-1 fit) on the file as shipped: prefill
    efficiency from ``f2`` if given, else the default."""
    final = {} if f2 is None else {"prefill": _fixed(f2)["prefill"]}
    return public.Predictor(ROOT, base, public.space(base, names, final))


def _decode_folds(
    name: str, base: dict[str, Any], tpot: list[public.Point], names: tuple[str, ...],
    fixed: Mapping[str, float],
) -> tuple[list[float], list[float]]:  # fmt: skip
    sp = public.space(base, names, fixed)
    pr = public.Predictor(ROOT, base, sp)
    loso: list[float] = []
    for url in sorted({p.source.url for p in tpot}):
        rest = [p for p in tpot if p.source.url != url]
        held = [p for p in tpot if p.source.url == url]
        g = public.fit_points(ROOT, name, rest, names, fixed=fixed)
        loso += [pr.predict(p, _x(g)) / p.value - 1 for p in held]
    lomo: list[float] = []
    for model in sorted({p.model for p in tpot}):
        rest = [p for p in tpot if p.model != model]
        held = [p for p in tpot if p.model == model]
        if not rest or not held:
            continue
        g = public.fit_points(ROOT, name, rest, names, fixed=fixed)
        lomo += [pr.predict(p, _x(g)) / p.value - 1 for p in held]
    return loso, lomo


def _joint_ttft(
    name: str, base: dict[str, Any], ttft: list[public.Point], fixed: Mapping[str, float]
) -> tuple[public.Fit, list[float], list[float]]:
    fit = public.fit_points(ROOT, name, ttft, ("t0",), fixed=fixed, robust=True)
    sp = public.space(base, ("t0",), fixed)
    pr = public.Predictor(ROOT, base, sp)
    loso: list[float] = []
    for url in sorted({p.source.url for p in ttft}):
        rest = [p for p in ttft if p.source.url != url]
        held = [p for p in ttft if p.source.url == url]
        if rest:
            g = public.fit_points(ROOT, name, rest, ("t0",), fixed=fixed, robust=True)
            x = _x(g)
        else:
            x = sp.start
        loso += [pr.predict(p, x) / p.value - 1 for p in held]
    lomo: list[float] = []
    for model in sorted({p.model for p in ttft}):
        rest = [p for p in ttft if p.model != model]
        held = [p for p in ttft if p.model == model]
        if not rest or not held:
            continue
        g = public.fit_points(ROOT, name, rest, ("t0",), fixed=fixed, robust=True)
        lomo += [pr.predict(p, _x(g)) / p.value - 1 for p in held]
    return fit, loso, lomo


def _stage2(
    name: str, base: dict[str, Any], pts: list[public.Point], tpot: list[public.Point],
    f1: public.Fit, ext: list[public.Point], tpot_loso: float,
) -> tuple[public.Fit | None, dict[str, Any]]:  # fmt: skip
    """Prefill efficiency and serving overhead from TTFT, decode held at the stage-1 fit.

    The prefill efficiency ships only if it beats the overhead alone (default efficiency, the
    serving overhead fitted) on both held-out tests: a published TTFT always carries serving
    overhead, so that, not the bare uncalibrated model, is the baseline it must beat. It must
    also be identified, and the file as shipped must not push stage 1's in-sample TPOT median
    |error| (on ``tpot``, the points ``f1`` was fitted to) past stage 1's own held-out-run TPOT
    error (``tpot_loso``): mean TPOT mixes in prefill steps, so prefill efficiency moves it."""
    sp = public.space(base, public.PREFILL_PARAMS, _fixed(f1))
    pr = public.Predictor(ROOT, base, sp)
    ttft, dropped = _usable([p for p in pts if _prefill(p)], pr, sp)
    if len({p.source.url for p in ttft}) < 2:
        return None, {"points": len(ttft)}
    groups = _profile_groups(pts)
    pooled_meta: dict[str, Any] | None = None
    if groups:
        f2 = public.fit_points(
            ROOT, name, ttft, public.PREFILL_PARAMS, fixed=_fixed(f1), robust=True
        )
        t0_full = next(e.value for e in f2.estimates if e.name == "t0")
        pooled = _pooled_prefill(name, base, _fixed(f1), t0_full, groups)
        if pooled is not None:
            pref, ratio, used, prof_ests = pooled
            pooled_meta = {
                "value": pref.value,
                "lo": pref.lo,
                "hi": pref.hi,
                "ratio": ratio,
                "tolerance": PREFILL_PROFILE_RATIO,
                "points": len(used),
                "profiles": [{"value": e.value, "lo": e.lo, "hi": e.hi} for e in prof_ests],
            }
            if ratio <= PREFILL_PROFILE_RATIO:
                cand_loso, cand_lomo, b_loso, b_lomo = _pooled_scores(
                    name, base, ttft, tpot, groups
                )
                t0_est = next(e for e in f2.estimates if e.name == "t0")
                x_p = np.array([pref.value, t0_est.value])
                f2p = public.Fit(
                    name,
                    (pref, t0_est),
                    tuple(used),
                    tuple(pr.predict(p, x_p) for p in used),
                    tuple(pr.predict(p, sp.start) for p in used),
                    len({p.source.url for p in used}),
                )
                fpr_p = _shipped_predictor(base, f2p)
                tpot_shipped_p = _med([fpr_p.predict(p, _x(f1)) / p.value - 1 for p in tpot])
                beats_p = _med(cand_loso) < _med(b_loso) and (
                    not cand_lomo or _med(cand_lomo) < _med(b_lomo)
                )
                pooled_meta["candidate"] = {
                    "beats_overhead_only": beats_p,
                    "prefill_identified": pref.identified,
                    "tpot_in_sample": _med(list(f1.errors())),
                    "tpot_as_shipped_with_prefill": tpot_shipped_p,
                    "tpot_held_out_run": tpot_loso,
                    "leave_one_source_out": _stats(cand_loso),
                    "leave_one_model_out": _stats(cand_lomo),
                    "overhead_only": {
                        "leave_one_source_out": _stats(b_loso),
                        "leave_one_model_out": _stats(b_lomo),
                    },
                }
                if beats_p and tpot_shipped_p <= tpot_loso:
                    f2, loso, lomo = f2p, cand_loso, cand_lomo
                    pooled_meta["shipped"] = True
                else:
                    pooled_meta["shipped"] = False
                    loso, lomo = _ttft_folds(name, base, ttft, tpot, public.PREFILL_PARAMS)
            else:
                pooled_meta["shipped"] = False
                loso, lomo = _ttft_folds(name, base, ttft, tpot, public.PREFILL_PARAMS)
                b_loso, b_lomo = _ttft_folds(name, base, ttft, tpot, ("t0",))
        else:
            loso, lomo = _ttft_folds(name, base, ttft, tpot, public.PREFILL_PARAMS)
            b_loso, b_lomo = _ttft_folds(name, base, ttft, tpot, ("t0",))
    else:
        f2, loso, lomo = _ttft_scores(name, base, ttft, tpot, f1, public.PREFILL_PARAMS)
        _, b_loso, b_lomo = _ttft_scores(name, base, ttft, tpot, f1, ("t0",))
    beats = _med(loso) < _med(b_loso) and (not lomo or _med(lomo) < _med(b_lomo))
    identified = next(e.identified for e in f2.estimates if e.name == "prefill")
    # The same two numbers ``evaluate`` reports as in_sample and in_sample_as_shipped.
    tpot_stage1 = _med(list(f1.errors()))
    decode_fit = f1
    fpr = _shipped_predictor(base, f2, tuple(e.name for e in decode_fit.estimates))
    tpot_shipped = _med([fpr.predict(p, _x(decode_fit)) / p.value - 1 for p in tpot])
    joint: dict[str, Any] | None = None
    if (
        not (beats and identified and tpot_shipped <= tpot_loso)
        and bool(tpot)
        and tpot[0].engine == "vllm"
        and pooled_meta is not None
        and pooled_meta["ratio"] <= PREFILL_PROFILE_RATIO
        and beats
        and identified
    ):
        pref_value = next(e.value for e in f2.estimates if e.name == "prefill")
        names = (*PARAMS, "layer")
        fixed = {"prefill": pref_value}
        fit = public.fit_points(ROOT, name, tpot, names, fixed=fixed)
        loso_dec, lomo_dec = _decode_folds(name, base, tpot, names, fixed)
        sp_j = public.space(base, names, fixed)
        pr_j = public.Predictor(ROOT, base, sp_j)
        tpot_in = _med([pr_j.predict(p, _x(fit)) / p.value - 1 for p in tpot])
        tpot_loso_j = _med(loso_dec)
        if tpot_in <= tpot_loso_j:
            decode_fit = fit
            tpot_stage1 = tpot_in
            tpot_shipped = tpot_in
            tpot_loso = tpot_loso_j
            joint = {
                "estimates": {
                    e.name: {
                        "value": e.value,
                        "lo": e.lo,
                        "hi": e.hi,
                        "start": e.start,
                        "identified": e.identified,
                    }
                    for e in fit.estimates
                },
                "in_sample": _stats(list(fit.errors())),
                "leave_one_source_out": _stats(loso_dec),
                "leave_one_model_out": _stats(lomo_dec),
                "prefill": pref_value,
            }
    ship = beats and identified and tpot_shipped <= tpot_loso
    ttft_loso_stats = _stats(loso)
    ttft_lomo_stats = _stats(lomo)
    if ship and joint is not None:
        fx = {**{e.name: e.value for e in decode_fit.estimates}, "prefill": joint["prefill"]}
        t0_fit, ttft_loso, ttft_lomo = _joint_ttft(name, base, ttft, fx)
        t0_est = t0_fit.estimates[0]
        f2 = public.Fit(
            name,
            tuple(t0_est if e.name == "t0" else e for e in f2.estimates),
            f2.points,
            f2.predicted,
            f2.uncalibrated,
            f2.sources,
        )
        ttft_loso_stats = _stats(ttft_loso)
        ttft_lomo_stats = _stats(ttft_lomo)
    unc_sp = public.space(base, ())
    unc = public.Predictor(ROOT, base, unc_sp)
    ext_pts, _ = _usable([p for p in ext if p.machine == name and _prefill(p)], pr, sp)
    by_source: dict[str, dict[str, list[float]]] = {}
    for p in ext_pts:
        d = by_source.setdefault(p.source.url, {"cal": [], "uncal": []})
        d["cal"].append(pr.predict(p, _x(f2)) / p.value - 1)
        d["uncal"].append(unc.predict(p, unc_sp.start) / p.value - 1)
    info: dict[str, Any] = {
        "points": len(ttft),
        "dropped_infeasible": dropped,
        "shipped": ship,
        "tpot_guard": {
            "beats_overhead_only": beats,
            "prefill_identified": identified,
            "tpot_in_sample": tpot_stage1,
            "tpot_as_shipped_with_prefill": tpot_shipped,
            "tpot_held_out_run": tpot_loso,
        },
        "prefill_profiles": pooled_meta,
        "estimates": {
            e.name: {"value": e.value, "lo": e.lo, "hi": e.hi, "identified": e.identified}
            for e in f2.estimates
        },
        "uncalibrated": _stats([unc.predict(p, unc_sp.start) / p.value - 1 for p in ttft]),
        "in_sample": _stats(list(f2.errors())),
        "leave_one_source_out": ttft_loso_stats,
        "leave_one_model_out": ttft_lomo_stats,
        "overhead_only": {
            "leave_one_source_out": _stats(b_loso),
            "leave_one_model_out": _stats(b_lomo),
        },
        "external": {
            url: {"calibrated": _stats(d["cal"]), "uncalibrated": _stats(d["uncal"])}
            for url, d in by_source.items()
        },
    }
    if joint is not None:
        info["_joint_decode"] = joint
    return (f2 if ship else None), info


def _require_sglang_models(name: str, points: Sequence[public.Point]) -> None:
    models = {p.model for p in points if p.machine == name and p.engine == "sglang" and _decode(p)}
    if len(models) < 2:
        raise ValueError(
            f"{name}: need two SGLang models for held-out scoring. "
            "Refresh the corpus with python experiments/public_calibration/fetch_inferencemax.py."
        )


def evaluate(
    name: str,
    fit_pts: list[public.Point],
    ext: list[public.Point],
    engine: str = ENGINE,
    ship: bool = True,
) -> dict[str, Any]:
    base, sp, pr = _predictor(name)
    mine = [p for p in fit_pts if p.machine == name and p.engine == engine]
    pts, dropped = _usable([p for p in mine if _decode(p)], pr, sp)
    if ship and engine == "sglang":
        _require_sglang_models(name, pts)
    f = public.fit_points(ROOT, name, pts, PARAMS)
    loso = public.leave_one_source_out(ROOT, name, pts, PARAMS)
    f2, ttft = _stage2(name, base, mine, pts, f, ext, _med([h.error for h in loso]))
    joint = ttft.pop("_joint_decode", None)
    guard = ttft.get("tpot_guard")
    if guard is None:
        print(f"{name} ({engine}): stage 2 not fitted ({ttft['points']} TTFT points, < 2 sources)")
    else:
        print(f"{name} ({engine}): prefill identified={guard['prefill_identified']} "
              f"tpot_stage1={100 * guard['tpot_in_sample']:.1f}% "
              f"tpot_as_shipped={100 * guard['tpot_as_shipped_with_prefill']:.1f}% "
              f"tpot_held_out_run={100 * guard['tpot_held_out_run']:.1f}% "
              f"prefill_ships={ttft['shipped']}")  # fmt: skip
        pooled = ttft.get("prefill_profiles")
        if pooled:
            print(f"  pooled prefill {[round(x['value'], 3) for x in pooled['profiles']]} "
                  f"ratio={pooled['ratio']:.2f} tolerance={pooled['tolerance']} "
                  f"points={pooled['points']} ships={pooled['shipped']}")  # fmt: skip
            candidate = pooled.get("candidate")
            if candidate:
                print(f"  pooled candidate beats_overhead={candidate['beats_overhead_only']} "
                      f"tpot_as_shipped={100 * candidate['tpot_as_shipped_with_prefill']:.1f}% "
                      f"tpot_held_out_run={100 * candidate['tpot_held_out_run']:.1f}%")  # fmt: skip
    if joint is not None:
        ests = tuple(
            public.Estimate(n, d["value"], d["lo"], d["hi"], d["start"], d["identified"])
            for n, d in joint["estimates"].items()
        )
        f_ship = public.Fit(name, ests, tuple(pts), (), (), f.sources)
    else:
        f_ship = f
    if ship:
        doc = public.to_calibration(f_ship, base, f2)
        public.write_calibration(
            doc, ROOT / "calibrations" / "public" / f"{name}.{engine}.calib.yaml"
        )
    uncal = [u / p.value - 1 for u, p in zip(f.uncalibrated, pts, strict=True)]
    lomo: list[float] = []
    if joint is None:
        for model in sorted({p.model for p in pts}):
            rest = [p for p in pts if p.model != model]
            if not rest:
                continue
            g = public.fit_points(ROOT, name, rest, PARAMS)
            lomo += [pr.predict(p, _x(g)) / p.value - 1 for p in pts if p.model == model]
    # The shipped file: decode from stage 1, prefill efficiency from stage 2. Mean TPOT mixes in
    # prefill steps, so in-sample and external decode accuracy are scored on the file as shipped.
    fpr = _shipped_predictor(base, f2, tuple(e.name for e in f_ship.estimates))
    ext_pts, ext_dropped = _usable([p for p in ext if p.machine == name and _decode(p)], pr, sp)
    by_source: dict[str, dict[str, Any]] = {}
    for p in ext_pts:
        key = p.source.url
        d = by_source.setdefault(key, {"cal": [], "uncal": []})
        d["cal"].append(fpr.predict(p, _x(f_ship)) / p.value - 1)
        d["uncal"].append(pr.predict(p, sp.start) / p.value - 1)
    return {
        "machine": name,
        "engine": engine,
        "points": len(pts),
        "dropped_infeasible": dropped,
        "sources": f.sources,
        "models": sorted({p.model for p in pts}),
        "estimates": {
            e.name: {"value": e.value, "lo": e.lo, "hi": e.hi, "identified": e.identified}
            for e in f_ship.estimates
        },
        "uncalibrated": _stats(uncal),
        "in_sample": joint["in_sample"] if joint is not None else _stats(list(f.errors())),
        "in_sample_as_shipped": _stats([fpr.predict(p, _x(f_ship)) / p.value - 1 for p in pts]),
        "leave_one_source_out": (
            joint["leave_one_source_out"] if joint is not None else _stats([h.error for h in loso])
        ),
        "leave_one_model_out": (
            joint["leave_one_model_out"] if joint is not None else _stats(lomo)
        ),
        "external": {
            url: {"calibrated": _stats(d["cal"]), "uncalibrated": _stats(d["uncal"])}
            for url, d in by_source.items()
        },
        "external_dropped_infeasible": ext_dropped,
        "ttft": ttft,
    }


EXTERNAL_NAMES = {
    "docs.nvidia.com": "NVIDIA NIM",
    "rocm.blogs.amd.com": "AMD ROCm blog",
}


def _ttft_index(t: dict[str, Any]) -> dict[str, Any] | None:
    if "in_sample" not in t:
        return None
    ext = []
    for url, d in t["external"].items():
        name = next((v for k, v in EXTERNAL_NAMES.items() if k in url), url)
        ext.append({"source": name, "points": d["calibrated"]["n"],
                    "median_abs": d["calibrated"]["median_abs"]})  # fmt: skip
    return {
        "points": t["points"],
        "held_out_run": t["leave_one_source_out"]["median_abs"],
        "held_out_model": t["leave_one_model_out"].get("median_abs"),
        "uncalibrated": t["uncalibrated"]["median_abs"],
        "serving_overhead_s": t["estimates"]["t0"]["value"],
        "prefill_shipped": t["shipped"],
        "external": ext,
    }


def write_index(rows: Sequence[dict[str, Any]]) -> None:
    """``calibrations/public/index.json``: each shipped calibration's measured accuracy, printed
    by ``--calibration public``."""
    index = {}
    for r in rows:
        ext = []
        for url, d in r["external"].items():
            name = next((v for k, v in EXTERNAL_NAMES.items() if k in url), url)
            ext.append({"source": name, "points": d["calibrated"]["n"],
                        "median_abs": d["calibrated"]["median_abs"]})  # fmt: skip
        index[f"{r['machine']}.{r['engine']}"] = {
            "points": r["points"],
            "sources": r["sources"],
            "held_out_run": r["leave_one_source_out"]["median_abs"],
            "held_out_model": r["leave_one_model_out"].get("median_abs"),
            "uncalibrated": r["uncalibrated"]["median_abs"],
            "external": ext,
            "ttft": _ttft_index(r["ttft"]),
        }
    path = ROOT / "calibrations" / "public" / "index.json"
    path.write_bytes((json.dumps(index, indent=2, sort_keys=True) + "\n").encode("utf-8"))


def _pct(s: dict[str, Any], key: str = "median_abs") -> str:
    return "—" if not s.get("n") else f"{100 * s[key]:.0f}%"


def _print_tables(rows: Sequence[dict[str, Any]], label: str | None = None) -> None:
    if label:
        print(f"\n{label}")
    print("| Machine | Points | Uncalibrated | In sample | Held-out run | Held-out model |")
    print("|---|---|---|---|---|---|")
    for r in rows:
        print(f"| {r['machine']} | {r['points']} | {_pct(r['uncalibrated'])} "
              f"(bias {100 * r['uncalibrated']['bias']:+.0f}%) | {_pct(r['in_sample'])} | "
              f"{_pct(r['leave_one_source_out'])} | {_pct(r['leave_one_model_out'])} "
              f"(p90 {_pct(r['leave_one_model_out'], 'p90_abs')}) |")  # fmt: skip
    print(f"\nTTFT (concurrency <= {public.TTFT_MAX_CONCURRENCY}): median |error|")
    print("| Machine | Points | Uncalibrated | Held-out run (overhead only) | Held-out model "
          "(overhead only) | Prefill efficiency | Serving overhead | Shipped |")  # fmt: skip
    print("|---|---|---|---|---|---|---|---|")
    for r in rows:
        t = r["ttft"]
        if "in_sample" not in t:
            print(f"| {r['machine']} | {t['points']} | — | — | — | — | — | — |")
            continue
        e = t["estimates"]
        o = t["overhead_only"]
        print(f"| {r['machine']} | {t['points']} | {_pct(t['uncalibrated'])} | "
              f"{_pct(t['leave_one_source_out'])} ({_pct(o['leave_one_source_out'])}) | "
              f"{_pct(t['leave_one_model_out'])} ({_pct(o['leave_one_model_out'])}) | "
              f"{e['prefill']['value']:.2f} [{e['prefill']['lo']:.2f}, "
              f"{e['prefill']['hi']:.2f}] | {e['t0']['value'] * 1e3:.0f} ms | "
              f"{'yes' if t['shipped'] else 'no'} |")  # fmt: skip
        for url, d in t["external"].items():
            print(f"  - external {url}: n={d['calibrated']['n']} {_pct(d['calibrated'])} vs "
                  f"{_pct(d['uncalibrated'])} uncalibrated")  # fmt: skip


def main() -> int:
    fit_pts = public.load_corpus(CORPUS / "inferencemax.yaml")
    sglang_pts = fit_pts + public.load_corpus(CORPUS / "sglang.yaml")
    # Catch stale downloads before overwriting any vLLM files. Recheck after feasibility filtering.
    for name in sorted(SGLANG_SHIPPED):
        _require_sglang_models(name, sglang_pts)
    ext = public.load_corpus(CORPUS / "nim.yaml") + public.load_corpus(CORPUS / "amd.yaml")
    rows = [evaluate(m, fit_pts, ext, ENGINE) for m in MACHINES]
    sglang_rows = [
        evaluate(
            m,
            sglang_pts,
            ext if m in SGLANG_EXTERNAL else [],
            "sglang",
            ship=m in SGLANG_SHIPPED,
        )
        for m in SGLANG_MACHINES
    ]
    RESULTS.mkdir(parents=True, exist_ok=True)
    (RESULTS / "summary.json").write_bytes(json.dumps(rows, indent=2).encode("utf-8"))
    (RESULTS / "summary_sglang.json").write_bytes(json.dumps(sglang_rows, indent=2).encode("utf-8"))
    write_index(rows + [r for r in sglang_rows if r["machine"] in SGLANG_SHIPPED])
    _print_tables(rows)
    print("\nExternal (never fitted): median |error|, calibrated vs uncalibrated")
    for r in rows:
        for url, d in r["external"].items():
            print(
                f"- {r['machine']} {url}: n={d['calibrated']['n']} "
                f"{_pct(d['calibrated'])} (bias {100 * d['calibrated']['bias']:+.0f}%) vs "
                f"{_pct(d['uncalibrated'])} (bias {100 * d['uncalibrated']['bias']:+.0f}%)"
            )
    _print_tables(sglang_rows, "SGLang:")
    for r in sglang_rows:
        for url, d in r["external"].items():
            print(
                f"- external {r['machine']} {url}: n={d['calibrated']['n']} "
                f"{_pct(d['calibrated'])} (bias {100 * d['calibrated']['bias']:+.0f}%) vs "
                f"{_pct(d['uncalibrated'])} (bias {100 * d['uncalibrated']['bias']:+.0f}%)"
            )
    return 0


if __name__ == "__main__":
    sys.exit(main())
