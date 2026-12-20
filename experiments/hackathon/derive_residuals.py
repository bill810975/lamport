"""Derive Challenge 3 and Challenge 4 residual CSVs from a Lamport checkout.

Usage: python derive_residuals.py REPO_ROOT OUTDIR
Requires the checkout's Lamport environment (run via `uv run python`).
"""

from __future__ import annotations

import csv
import importlib.util
import json
import sys
from pathlib import Path
from types import ModuleType
from typing import Any

import numpy as np


def load_module(name: str, path: Path) -> ModuleType:
    spec = importlib.util.spec_from_file_location(name, path)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


def write_ch3(root: Path, outdir: Path) -> None:
    serving = json.loads((root / "results" / "public_calibration" / "serving.json").read_text())
    index = json.loads((root / "calibrations" / "public" / "index.json").read_text())
    groups: dict[tuple[str, str, int], list[dict[str, Any]]] = {}
    for row in serving["rows"]:
        groups.setdefault((row["machine"], row["model"], int(row["concurrency"])), []).append(row)
    path = outdir / "ch3_residuals.csv"
    with path.open("w", newline="") as f:
        wr = csv.writer(f)
        wr.writerow(
            [
                "machine",
                "model",
                "concurrency",
                "n",
                "median_signed_ttft_error",
                "median_abs_ttft_error",
                "median_signed_tput_error",
                "median_abs_tput_error",
            ]
        )
        for (machine, model, conc), rows in sorted(groups.items()):
            t0 = (index.get(f"{machine}.vllm", {}).get("ttft") or {}).get("serving_overhead_s", 0.0)
            ttft = np.array(
                [(r["calibrated"]["ttft"] + t0) / r["published"]["ttft"] - 1 for r in rows]
            )
            tput = np.array(
                [r["calibrated"]["tput_per_gpu"] / r["published"]["tput_per_gpu"] - 1 for r in rows]
            )
            wr.writerow(
                [
                    machine,
                    model,
                    conc,
                    len(rows),
                    f"{np.median(ttft):.9g}",
                    f"{np.median(np.abs(ttft)):.9g}",
                    f"{np.median(tput):.9g}",
                    f"{np.median(np.abs(tput)):.9g}",
                ]
            )
    print(f"wrote {path}: {len(groups)} groups")


def write_ch4(root: Path, outdir: Path) -> None:
    sys.path.insert(0, str(root / "experiments" / "public_calibration"))
    evaluate: Any = load_module(
        "lamport_evaluate", root / "experiments" / "public_calibration" / "evaluate.py"
    )
    public = evaluate.public
    fit_pts = public.load_corpus(evaluate.CORPUS / "inferencemax.yaml")
    sglang_pts = fit_pts + public.load_corpus(evaluate.CORPUS / "sglang.yaml")
    summary = json.loads((root / "results" / "public_calibration" / "summary.json").read_text())
    summary_sglang = json.loads(
        (root / "results" / "public_calibration" / "summary_sglang.json").read_text()
    )
    expected = {
        ("vllm", r["machine"]): r["leave_one_model_out"]["median_abs"]
        for r in summary
        if "median_abs" in r["leave_one_model_out"]
    }
    expected.update(
        {
            ("sglang", r["machine"]): r["leave_one_model_out"]["median_abs"]
            for r in summary_sglang
            if "median_abs" in r["leave_one_model_out"]
        }
    )
    path = outdir / "ch4_lomo.csv"
    rows_out: list[list[Any]] = []
    for engine, machines, all_pts in (
        ("vllm", evaluate.MACHINES, fit_pts),
        ("sglang", evaluate.SGLANG_MACHINES, sglang_pts),
    ):
        for name in machines:
            _base, sp, pr = evaluate._predictor(name)
            mine = [p for p in all_pts if p.machine == name and p.engine == engine]
            pts, _ = evaluate._usable([p for p in mine if evaluate._decode(p)], pr, sp)
            all_err: list[float] = []
            for model in sorted({p.model for p in pts}):
                rest = [p for p in pts if p.model != model]
                if not rest:
                    continue
                g = public.fit_points(root, name, rest, evaluate.PARAMS)
                err = [pr.predict(p, evaluate._x(g)) / p.value - 1 for p in pts if p.model == model]
                all_err.extend(err)
                arr = np.asarray(err, dtype=float)
                rows_out.append(
                    [
                        engine,
                        name,
                        model,
                        int(arr.size),
                        f"{np.median(arr):.9g}",
                        f"{np.median(np.abs(arr)):.9g}",
                        f"{np.percentile(np.abs(arr), 90):.9g}",
                        f"{float(np.mean(np.abs(arr) <= 0.20)):.9g}",
                    ]
                )
            if all_err and (engine, name) in expected:
                got = float(np.median(np.abs(all_err)))
                want = expected[(engine, name)]
                if abs(got - want) > 1e-9:
                    raise SystemExit(f"{engine} {name}: LOMO mismatch {got} vs summary {want}")
    with path.open("w", newline="") as f:
        wr = csv.writer(f)
        wr.writerow(
            [
                "engine",
                "machine",
                "model",
                "n",
                "median_signed_error",
                "median_abs_error",
                "p90_abs_error",
                "within_20pct",
            ]
        )
        wr.writerows(rows_out)
    print(f"wrote {path}: {len(rows_out)} rows (aggregates match results/public_calibration)")


def main() -> int:
    if len(sys.argv) != 3:
        print("usage: derive_residuals.py REPO_ROOT OUTDIR", file=sys.stderr)
        return 2
    root = Path(sys.argv[1]).resolve()
    outdir = Path(sys.argv[2]).resolve()
    outdir.mkdir(parents=True, exist_ok=True)
    write_ch3(root, outdir)
    write_ch4(root, outdir)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
