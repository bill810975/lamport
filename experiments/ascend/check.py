"""Compare uncalibrated Lamport predictions on ``machines/ascend910c-8.yaml`` to published
Huawei Ascend 910/910C numbers.

Run from the repository root with ``uv run python experiments/ascend/check.py``.

Sources (checked 2026-12-23):
- Huawei Atlas 800T A3 SuperNode Technical Whitepaper 07 (2026-05-12):
  https://e.huawei.com/cn/documents/products/computing/90b631ded60d42b09bedfc9b790f355b
- Huawei Atlas 800T A3 product page:
  https://e.huawei.com/cn/products/computing/ascend/atlas-800t-a3
- Zuo et al., "Serving Large Language Models on Huawei CloudMatrix384", arXiv:2506.12708v3,
  Tables 2-4: DeepSeek-R1 INT8 on Ascend 910 (dual-die) serving hardware.
  Prefill per-NPU throughput: 5,655 tokens/s default, 6,688 tokens/s perfect EPLB, at batch
  16,384 and 4,096-token inputs. Decode per-NPU throughput: 1,943 tokens/s at batch 96/NPU and
  4,096 KV tokens (TPOT 49.4 ms), and 538 tokens/s at batch 8/NPU and 4,096/256 prompt/output
  (TPOT 14.9 ms). Decode uses multi-token prediction with an assumed 70% acceptance rate.

The prefill comparison is the trust check: a single 4,096-token INT8 DeepSeek-V3 prompt on all
eight modules (TP8) is compute-bound, so its per-NPU throughput tests the published 752 TFLOPS
FP16 / 1.5 POPS INT8 peak and the default 0.75 prefill efficiency against a published number for
the chip. The decode row is reported as a diagnostic: Lamport has no multi-token prediction, and
the CloudMatrix run spreads 256 experts across 320 dies (EP320) rather than 8 modules, so the
uncalibrated difference is expected and is not used to tune any constant.
"""

from __future__ import annotations

import json
from pathlib import Path

from lamport import _core

ROOT = Path(__file__).resolve().parents[2]
MACHINE = ROOT / "machines" / "ascend910c-8.yaml"
MODEL = ROOT / "models" / "deepseek-v3" / "config.json"

PUBLISHED_PREFILL_TOK_S_PER_NPU = 5655.0
PUBLISHED_PREFILL_PERFECT_EPLB_TOK_S_PER_NPU = 6688.0
PUBLISHED_DECODE_TOK_S_PER_NPU = 538.0
PREFILL_BAND = 0.20


def _plan(tp: int, dp: int, ep: bool) -> str:
    return json.dumps(
        {
            "tp": tp,
            "dp": dp,
            "pp": 1,
            "expert_parallel": ep,
            "weight_format": "int8",
            "kv_format": "bf16",
            "act_format": "bf16",
            "default_placement": {"hbm0": 0.5, "hbm1": 0.5},
            "placement": {"kv": {"hbm0": 0.5, "hbm1": 0.5}},
        }
    )


def prefill_tok_s_per_npu(prompt_tokens: int = 4096) -> float:
    """Uncalibrated TP8 prefill throughput per NPU module for one prompt."""
    cm = _core.CostModel(str(MODEL), str(MACHINE))
    state = json.dumps({"contexts": [], "prefill_tokens": prompt_tokens, "prefill_context": 0})
    step = json.loads(cm.step(_plan(tp=8, dp=1, ep=True), state))
    if not step["feasible"]:
        raise ValueError("TP8 prefill is infeasible on ascend910c-8")
    return prompt_tokens / (float(step["cycle"]) * 8)


def decode_tok_s_per_npu(batch_per_npu: int = 8, context: float = 4224.0) -> tuple[float, float]:
    """Uncalibrated DP8+EP8 decode throughput per NPU and mean TPOT (ms)."""
    cm = _core.CostModel(str(MODEL), str(MACHINE))
    total = batch_per_npu * 8
    step = json.loads(
        cm.step(_plan(tp=1, dp=8, ep=True), json.dumps({"contexts": [context] * total}))
    )
    if not step["feasible"]:
        raise ValueError("DP8+EP8 decode is infeasible on ascend910c-8")
    tpot_ms = 1000.0 * float(step["tpot"])
    return total / float(step["tpot"]) / 8, tpot_ms


def main() -> None:
    pred = prefill_tok_s_per_npu()
    print("Ascend 910C 8-card node (uncalibrated) vs published CloudMatrix384 DeepSeek-R1 INT8")
    print(
        f"prefill TP8 4k prompt:   Lamport {pred:8.0f} tok/s/NPU  "
        f"published {PUBLISHED_PREFILL_TOK_S_PER_NPU:8.0f} (default, "
        f"{pred / PUBLISHED_PREFILL_TOK_S_PER_NPU - 1:+.1%})  "
        f"{PUBLISHED_PREFILL_PERFECT_EPLB_TOK_S_PER_NPU:8.0f} (perfect EPLB, "
        f"{pred / PUBLISHED_PREFILL_PERFECT_EPLB_TOK_S_PER_NPU - 1:+.1%})"
    )
    dec, tpot_ms = decode_tok_s_per_npu()
    print(
        f"decode DP8+EP8 b8/NPU:   Lamport {dec:8.0f} tok/s/NPU ({tpot_ms:.1f} ms TPOT)  "
        f"published {PUBLISHED_DECODE_TOK_S_PER_NPU:8.0f} tok/s/NPU (14.9 ms TPOT, MTP 70% "
        f"acceptance, {dec / PUBLISHED_DECODE_TOK_S_PER_NPU - 1:+.1%}); diagnostic only"
    )
    default_ok = abs(pred / PUBLISHED_PREFILL_TOK_S_PER_NPU - 1) <= PREFILL_BAND
    eplb_ok = abs(pred / PUBLISHED_PREFILL_PERFECT_EPLB_TOK_S_PER_NPU - 1) <= PREFILL_BAND
    print(
        f"prefill trust check band: +-{PREFILL_BAND:.0%}; "
        f"default {'PASS' if default_ok else 'FAIL'}, "
        f"perfect EPLB {'PASS' if eplb_ok else 'FAIL'}"
    )


if __name__ == "__main__":
    main()
