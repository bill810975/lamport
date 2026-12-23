"""Compare the uncalibrated decode step on one NVIDIA L4 to arXiv:2605.30571.

Run from the repository root with ``python experiments/l4/check.py``.
No hardware or downloads required.

Reference (checked 2026-12-23):
- Josef Chen, "Memory-Bound but Not Bandwidth-Limited: The Physical AI Inference
  Gap in Batch-1 LLM Decode", arXiv:2605.30571v1 (May 2026),
  https://arxiv.org/abs/2605.30571
  Appendix B Table 9, Llama-3.1-8B L4 ctx=2048 row: measured eager PyTorch
  step 69.93 ms and analytic HBM floor 54.41 ms (R_floor 0.778).
  Section 3.1: batch-1 decode, bf16 weights, SDPA attention, PyTorch 2.4,
  5 warmup plus 30 measured single-token decode steps on a Modal cloud L4.

The prediction uses the machine file uncalibrated (300 GB/s nominal GDDR6,
default efficiencies); nothing is fitted to the published numbers.
"""

from __future__ import annotations

import json
from pathlib import Path

from lamport import _core

ROOT = Path(__file__).resolve().parents[2]
MACHINE = ROOT / "machines" / "l4x8-pcie.yaml"
CONTEXT = 2048
PUBLISHED_MEASURED_MS = 69.93
PUBLISHED_FLOOR_MS = 54.41


def decode_ms(context: int) -> float:
    """Uncalibrated Llama-3.1-8B bf16 batch-1 decode step time on one L4 (ms)."""
    config = ROOT / "models" / "llama-3.1-8b" / "config.json"
    cm = _core.CostModel(str(config), str(MACHINE))
    plan = json.dumps(
        {
            "tp": 1,
            "pp": 1,
            "dp": 1,
            "weight_format": "bf16",
            "kv_format": "bf16",
            "act_format": "bf16",
            "default_placement": {"gddr": 1.0},
            "placement": {"kv": {"gddr": 1.0}},
        }
    )
    state = json.dumps({"contexts": [float(context)], "prefill_tokens": 0, "prefill_context": 0})
    step = json.loads(cm.step(plan, state))
    if not step["feasible"]:
        raise ValueError(f"llama-3.1-8b bf16 ctx={context} does not fit on one 24 GB L4")
    return 1000.0 * float(step["tpot"])


def main() -> int:
    pred_ms = decode_ms(CONTEXT)
    err_measured = pred_ms / PUBLISHED_MEASURED_MS - 1.0
    err_floor = pred_ms / PUBLISHED_FLOOR_MS - 1.0
    print(
        f"Llama-3.1-8B bf16 batch 1 ctx={CONTEXT} on one L4 (uncalibrated): {pred_ms:.2f} ms/step"
    )
    print(
        f"published measured eager step {PUBLISHED_MEASURED_MS:.2f} ms "
        f"(arXiv:2605.30571 Table 9): error {err_measured:+.1%}"
    )
    print(
        f"published analytic bandwidth floor {PUBLISHED_FLOOR_MS:.2f} ms "
        f"(arXiv:2605.30571 Table 9): error {err_floor:+.1%}"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
