"""Compare uncalibrated Lamport prefill on one MI300A with a published MI300A number.

Run from the repository root with ``uv run python experiments/mi300a/check.py``.

Published reference:
- Jarmusch and Chandrasekaran, "Capability Gain from ISA to Shared Execution on AMD MI300A and
  MI250X", arXiv:2611.07198v1, Table X p.10: "LLM prefill, batch 32 | time (ms) | 1,051".
  Setup in Sec. IV-B p.4: Llama-3.1-8B-Instruct with 512-token prompts on a plain
  PyTorch/transformers harness with PyTorch's MATH attention backend on one MI300A.

Searches of MLPerf Inference v3.1-v6.1, the SemiAnalysis InferenceMAX API, ROCm posts and arXiv
found no other MI300A LLM-serving point with every setup field stated.  The same paper's vLLM
64-request throughput (2,887 output tok/s) does not state input/output lengths or the vLLM version,
so it is not used as the trust check.  Lamport has no PyTorch MATH-backend attention mode, so this
compares fused-attention planning at the machine file's stated efficiencies with the published
unfused harness; nothing is fitted to make the result pass.
"""

from __future__ import annotations

import json
from pathlib import Path

from lamport import _core

ROOT = Path(__file__).resolve().parents[2]
MACHINE = ROOT / "machines" / "mi300a4-xgmi.yaml"
MODEL = ROOT / "models" / "llama-3.1-8b" / "config.json"
PUBLISHED_MS = 1051.0
BATCH = 32
ISL = 512


def predict_prefill_ms(machine_path: Path) -> float:
    """Lamport's uncalibrated prefill time for batch 32 of 512-token Llama-3.1-8B requests."""
    cm = _core.CostModel(str(MODEL), str(machine_path), "{}")
    plan = json.dumps(
        {
            "tp": 1,
            "pp": 1,
            "dp": 1,
            "weight_format": "fp16",
            "kv_format": "fp16",
            "act_format": "fp16",
            "default_placement": {"hbm": 1.0},
            "placement": {"kv": {"hbm": 1.0}},
        }
    )
    state = json.dumps({"contexts": [], "prefill_tokens": ISL, "prefill_context": 0})
    one = json.loads(cm.step(plan, state))
    return float(one["cycle"]) * 1e3 * BATCH


def evaluate_prefill(machine_path: Path) -> dict[str, float]:
    """Predicted, published, ratio and relative error for the trust check."""
    predicted_ms = predict_prefill_ms(machine_path)
    return {
        "predicted_ms": predicted_ms,
        "published_ms": PUBLISHED_MS,
        "ratio": predicted_ms / PUBLISHED_MS,
        "error": predicted_ms / PUBLISHED_MS - 1.0,
    }


def main() -> int:
    result = evaluate_prefill(MACHINE)
    print(
        f"MI300A one-APU prefill, Llama-3.1-8B, batch {BATCH}, {ISL}-token prompts: "
        f"Lamport {result['predicted_ms']:.1f} ms vs published {result['published_ms']:.0f} ms "
        f"({result['ratio']:.3f}x, {result['error']:+.1%})"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
