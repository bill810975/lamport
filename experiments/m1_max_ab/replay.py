"""Recompute the comparison from every request and preserve native launch order."""

import json
import math
from pathlib import Path

from analysis import peak, summarize
from design import DEFAULT, PAIRS, PLAN, Cell, check_launches, checked
from lamport import bench, serve

HERE = Path(__file__).resolve().parent


def arm(data, label, cell):
    expected = {"args": PLAN if label == "P" else DEFAULT, "env": {}, "replicas": 1}
    if data["launch"] != expected:
        raise ValueError("launch does not match sequence")
    records = checked(data, cell)
    summary = data["summary"]
    return {
        "rate": summary["output_tok_s"],
        "tpot_ms": 1000 * summary["tpot_s"]["mean"],
        "ttft50_ms": 1000 * summary["ttft_s"]["p50"],
        "ttft99_ms": 1000 * summary["ttft_s"]["p99"],
        "peak": peak((r.first_s, r.end_s) for r in records),
    }


def orient_capture(doc, spec):
    """Convert a chronological bench ab capture to scorer roles exactly once."""
    if spec[1] == "DP":
        return doc
    plan, default = doc["baseline"], doc["plan"]
    if bench.compare(plan, default) != doc["comparison"]:
        raise ValueError("bad chronological comparison")
    result = dict(doc, baseline=default, plan=plan, launch_order="PD")
    result["comparison"] = bench.compare(default, plan)
    verify_pair(result, spec)
    return result


def verify_pair(doc, spec):
    name, order, clients, seed = spec
    cell = Cell(clients, 512, 64, 128, seed)
    if doc["requests_from"] != {"prompt_tokens": cell.prompt, "output_tokens": cell.output}:
        raise ValueError("unexpected request recipe")
    default, plan = doc["baseline"], doc["plan"]
    values = {"D": arm(default, "D", cell), "P": arm(plan, "P", cell)}
    if doc.get("launch_order", "DP") != order:
        raise ValueError("launch order differs from protocol")
    comparison = bench.compare(default, plan)
    if comparison["warnings"] or comparison != doc["comparison"]:
        raise ValueError("bad scorer comparison")
    output = comparison["metrics"]["output_tok_s"]
    if not math.isclose(output["ratio"], values["P"]["rate"] / values["D"]["rate"], rel_tol=1e-10):
        raise ValueError("throughput disagrees with token accounting")
    return {
        "file": name,
        "order": order,
        "clients": clients,
        **values,
        "ratio": output["ratio"],
        "interval": output["ci95"],
    }


def analyze(root):
    plan = serve.load(root / "plan.vllm.json")
    if check_launches(plan) != serve.load(root / "baseline.vllm.json"):
        raise ValueError("baseline differs from stock builder")
    results = []
    seen = set()
    for spec in PAIRS:
        doc = json.loads((root / spec[0]).read_bytes())
        for key in ("baseline", "plan"):
            timings = tuple(r["start_s"] for r in doc[key]["records"])
            if timings in seen:
                raise ValueError("duplicate timing series")
            seen.add(timings)
        results.append(verify_pair(doc, spec))
    rows = [
        (i, r["order"], r["D"]["rate"], r["P"]["rate"])
        for i, r in enumerate(results, 1)
        if r["clients"] == 8
    ]
    return {"pairs": results, "planned_load": summarize(rows)}


if __name__ == "__main__":
    print(json.dumps(analyze(HERE), indent=2, allow_nan=False))
