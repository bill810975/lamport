"""Follow the published raw requests -> fit -> plan -> launch chain offline."""

import json
import math
from pathlib import Path

import yaml
from corpus import CHIP, PROFILE, assemble
from lamport import _core, machine, public
from prepare import INPUTS

HERE = Path(__file__).resolve().parent
TRAINING = "d4e7456c1da5f599cdc8cc9b60ef6806517327f3"


def verify(root):
    corpus = root / "corpus.json"
    raw = assemble(root / "training.jsonl", TRAINING, "2026-12-21")
    if json.loads(corpus.read_bytes()) != raw:
        raise ValueError("different calibration measurements")
    points = public.load_corpus(corpus)
    fit = json.loads((root / "fit.json").read_bytes())
    profile = yaml.safe_load((root / PROFILE).read_bytes())
    data_hash = public.corpus_sha256(points)
    holdout = fit["errors"]["held_out"]
    if (
        len(points) != fit["points"]
        or fit["sources"] != len(points)
        or fit["dropped_infeasible"]
        or data_hash != profile["data_sha256"]
        or data_hash != fit["data_sha256"]
        or profile["machine"] != CHIP
        or {p.id: p.value for p in points} != {p["id"]: p["published"] for p in holdout["points"]}
        or not math.isclose(
            profile["tier_read_bytes_per_s"]["unified"]["value"],
            4e11 * fit["estimates"]["bw"]["value"],
        )
    ):
        raise ValueError("profile and calibration records differ")
    plan = json.loads((root / "plan.json").read_bytes())
    launch = json.loads((root / "plan.vllm.json").read_bytes())
    origin = plan["provenance"]
    card = machine.load(root / "machines" / f"{CHIP}.yaml")
    if (
        origin != launch["provenance"]
        or origin["machine"] != CHIP
        or origin["machine_sha256"] != card.sha256
        or origin["calibration"] != _core.load_calibration(str(root / PROFILE))[1]
        or origin["config_sha256"] != INPUTS["config.json"]
        or origin["workload"] != {"concurrency": 8, "mean_context": 576}
        or any(plan["formats"][key] != "fp16" for key in ("weights", "compute", "kv"))
        or not plan["prediction"]["feasible"]
    ):
        raise ValueError("different planning inputs")
    return {
        "cells": len(points),
        "median_abs": holdout["median_abs"],
        "uncalibrated": holdout["uncalibrated"]["median_abs"],
        "prediction": plan["prediction"],
    }


if __name__ == "__main__":
    print(json.dumps(verify(HERE), indent=2))
