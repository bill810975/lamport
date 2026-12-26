"""Turn complete, validated HTTP runs into a public-fit input table."""

import json
import re
import sys
from pathlib import Path

from design import checked, training

CHIP = "m1-max-24"
CONFIG = "qwen3-0.6b-base"
PROFILE = Path("calibrations/public") / f"{CHIP}.vllm.calib.yaml"


def assemble(path, revision, date):
    if not re.fullmatch("[a-f0-9]{40}", revision) or not re.fullmatch(r"\d{4}-\d{2}-\d{2}", date):
        raise ValueError("supply the capture commit and UTC date")
    source = f"https://github.com/A2ed/lamport/blob/{revision}/experiments/m1_max_ab/training.jsonl"
    points = []
    rows = path.read_text().splitlines()
    for number, (cell, line) in enumerate(zip(training(), rows, strict=True), 1):
        batch = json.loads(line)
        checked(batch, cell)
        points.append(
            {
                "id": f"metal-{cell.seed}",
                "source": {
                    "kind": "open-benchmark",
                    "evidence": "raw-file",
                    "date": date,
                    "url": f"{source}#L{number}",
                },
                "machine": CHIP,
                "model": CONFIG,
                "engine": "vllm",
                "engine_version": "0.35.0+cpu, vllm-metal 0.35.0",
                "tp": 1,
                "dp": 1,
                "pp": 1,
                "weight_format": "fp16",
                "kv_format": "fp16",
                "concurrency": cell.clients,
                "isl": cell.prompt,
                "osl": cell.output,
                "metric": "tpot",
                "statistic": "mean",
                "unit": "s",
                "value": batch["summary"]["tpot_s"]["mean"],
                "single_batch": False,
            }
        )
    return {"points": points}


if __name__ == "__main__":
    table = assemble(Path("training.jsonl"), sys.argv[1], sys.argv[2])
    print(json.dumps(table, allow_nan=False, indent=2))
