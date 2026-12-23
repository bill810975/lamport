"""Compare uncalibrated Lamport decode steps on GroqRack-64 to published Groq LPU throughput.

Run from the repository root with `uv run python experiments/groq/check.py`.
No downloads or Groq hardware required.

Published reference (checked 2026-12-16):
- Groq blog (2024-04-20), citing Artificial Analysis independent benchmark on GroqCloud:
  https://groq.com/blog/12-hours-later-groq-is-running-llama-3-instruct-8-70b-by-meta-ai-on-its-lpu-inference-enginge
  Llama 3 8B Instruct: 877 tokens/s => 1.1403 ms/token.

Notes:
- Llama 3 8B and Llama 3.1 8B share the same model architecture and parameter count
  (8.03B parameters, 32 layers, 32 Q heads, 8 KV heads, 4096 hidden, 14336 FFN, 128,256 vocab).
- Weights are evaluated in INT8 (750 TOPS/chip) and KV/activations in FP16 (188 TFLOPS/chip),
  fitting inside the 14,080 MiB (13.75 GiB) SRAM pool of a 64-chip GroqRack.
- GroqCloud does not publish the exact chip count, parallel split (TP/PP), or prompt/output
  context length of the Artificial Analysis run. Uncalibrated Lamport also omits runtime/host
  overheads and SRAM startup latency. Three valid 64-chip splits that divide Llama-3.1-8B's
  32 query heads and 32 layers (TP8/PP8 node-local TP, TP16/PP4, TP32/PP2) are reported
  honestly as uncalibrated diagnostics, never fitting targets.
"""

from __future__ import annotations

import json
from pathlib import Path
from statistics import fmean

from lamport import _core

ROOT = Path(__file__).resolve().parents[2]
PUBLISHED_TOK_S = 877.0
PUBLISHED_TPOT_MS = 1000.0 / PUBLISHED_TOK_S


def predict(tp: int, pp: int, contexts: range) -> float:
    """Mean milliseconds per token on groqrack-64 for Llama-3.1-8B (INT8 weights, FP16 KV)."""
    config = ROOT / "models" / "llama-3.1-8b" / "config.json"
    machine = ROOT / "machines" / "groqrack-64.yaml"
    cm = _core.CostModel(str(config), str(machine))
    plan = json.dumps(
        {
            "tp": tp,
            "dp": 1,
            "pp": pp,
            "weight_format": "int8",
            "kv_format": "fp16",
            "act_format": "fp16",
            "default_placement": {"sram": 1.0},
            "placement": {"kv": {"sram": 1.0}},
        }
    )
    seconds: list[float] = []
    for length in contexts:
        state = json.dumps({"contexts": [length]})
        step = json.loads(cm.step(plan, state))
        if not step["feasible"]:
            raise ValueError(f"Llama-3.1-8B TP{tp} PP{pp} at context {length} is infeasible")
        seconds.append(step["tpot"])
    return 1000.0 * fmean(seconds)


def compare(label: str, predicted_ms: float, measured_ms: float) -> None:
    err = predicted_ms / measured_ms - 1.0
    print(
        f"{label:<28} {predicted_ms:9.4f} ms ({1000.0 / predicted_ms:7.1f} tok/s)  "
        f"obs {measured_ms:7.4f} ms ({1000.0 / measured_ms:5.1f} tok/s)  err {err:+7.1%}"
    )


def main() -> None:
    # Representative 1024-token prompt generating 256 tokens (batch=1, resident in SRAM).
    contexts = range(1024, 1024 + 255)
    print("GroqRack-64 (uncalibrated) vs GroqCloud Llama 3 8B (Artificial Analysis, 877 tok/s)")
    for tp, pp in [(8, 8), (16, 4), (32, 2)]:
        pred = predict(tp, pp, contexts)
        compare(f"Llama-3.1-8B TP{tp} PP{pp}", pred, PUBLISHED_TPOT_MS)


if __name__ == "__main__":
    main()
