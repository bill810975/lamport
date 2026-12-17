"""Independent model of vLLM's tensor-parallel refusals, for the legality regression table.

Engine profiles, rollout step R0.5 (``docs/design/engine-profiles.md`` §10.1). Each rule was
read from vLLM's source at the pinned commit (``VLLM_COMMIT``); none comes from Lamport's
inventory. The facts are read straight from each model's Hugging Face config, so this is a
second implementation that Lamport's split search is tested against, not a copy of it.

    python tools/legality_oracle.py            # rewrite tests/fixtures/legality/vllm-0.34.0.json
    python tools/legality_oracle.py --check    # fail if the committed table is out of date

The domain is the splits Lamport's search enumerates with the default space: ``tp·dp·pp = n``
for every device count ``n`` up to ``MAX_DEVICES``, ``pp`` at most the layer count, and an
expert-parallel variant for MoE models when ``tp·dp > 1``. Without expert parallelism the ``dp``
ranks are independent engine replicas, so each engine runs ``tp x pp``; with it, one engine runs
``dp`` DP ranks (``engine.rs``, the launch mapping).

Each rule has a class:

- ``unit``: a dimension the TP group must split into whole units. These rules are engine-neutral,
  and both the Rust search and the Python reference must apply them.
- ``engine``: specific to vLLM. Only the Rust search with ``engines = [vllm]`` applies them.
- ``known_open``: vLLM refuses, but Lamport doesn't check yet; the tests tolerate Lamport
  admitting these. None since rollout step R2b (the vLLM profile drives the search).

The table lists, per model, the refused splits ``"tp,dp,pp,ep"`` grouped by the rule ids that
refuse them (``"q_heads+vocab"``); every other split in the domain is legal.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
FIXTURE = ROOT / "tests" / "fixtures" / "legality" / "vllm-0.34.0.json"
VLLM_VERSION = "0.34.0"
VLLM_COMMIT = "62d4bc3c7e33b1b6c906e233e6af2d3506c482ca"
MAX_DEVICES = 64

# id -> (class, source at VLLM_COMMIT)
RULES: dict[str, tuple[str, str]] = {
    "q_heads": (
        "unit",
        "vllm/config/model.py verify_with_parallel_config: total_num_attention_heads % tp",
    ),
    "kv_heads": (
        "unit",
        "layers/linear.py QKVParallelLinear: divide(tp, kv) or divide(kv, tp)",
    ),
    "dense_mlp": (
        "unit",
        "layers/linear.py Merged/ColumnParallelLinear: divide(output_size, tp)",
    ),
    "moe_intermediate": (
        "unit",
        "layers/fused_moe/config.py: intermediate_size % moe_tp",
    ),
    "gdn_v_heads": (
        "unit",
        "layers/mamba/gdn/qwen_gdn_linear_attn.py: divide(num_v_heads, tp)",
    ),
    "gdn_k_heads": (
        "unit",
        "qwen_gdn_linear_attn.py floor-divides num_k_heads by tp (unchecked; refused by Lamport)",
    ),
    "mamba_heads": (
        "unit",
        "layers/mamba/mamba_mixer2.py: num_heads % tp == 0",
    ),
    "mamba_groups": (
        "unit",
        "mamba_mixer2.py: n_groups % tp == 0 or n_groups == 1",
    ),
    "vocab": (
        "engine",
        "layers/vocab_parallel_embedding.py: divide(pad_vocab_size(vocab, 64), tp)",
    ),
    "gpt_oss_world": (
        "engine",
        "models/gpt_oss.py: intermediate_size % world_size (tp*pp, *dp in one engine)",
    ),
    "tp_gt_experts": (
        "engine",
        "models/qwen3_moe.py, qwen3_next.py: tp_size > num_experts refused",
    ),
    "vision_heads": (
        "engine",
        "siglip.py, qwen2_5_vl.py, mllama4.py: divide(num_heads, tp) in the vision tower",
    ),
    "vision_mlp": (
        "engine",
        "vision MLP via linear.py ColumnParallelLinear: divide(intermediate_size, tp)",
    ),
    "fp8_block": (
        "engine",
        "layers/quantization/utils/fp8_utils.py: per-TP shard % block size",
    ),
}


def facts(c: dict[str, Any]) -> dict[str, Any]:
    """The quantities vLLM's rules test, from one HF config."""
    tc = c.get("text_config", c)
    mt = tc["model_type"]
    f: dict[str, Any] = {"mt": mt, "layers": tc["num_hidden_layers"], "vocab": tc["vocab_size"]}
    f["q"] = tc["num_attention_heads"]
    mla = "kv_lora_rank" in tc
    kv = [tc.get("num_key_value_heads") or tc["num_attention_heads"]]
    if tc.get("num_global_key_value_heads"):
        kv.append(tc["num_global_key_value_heads"])
    f["kv"] = [] if mla else kv
    dense: list[int] = []
    moe_inter, experts = 0, 0
    if mla:
        shared = tc["moe_intermediate_size"] * (tc.get("n_shared_experts") or 1)
        dense = [tc["intermediate_size"], shared]
        moe_inter, experts = tc["moe_intermediate_size"], tc["n_routed_experts"]
    elif mt.startswith("llama4"):
        experts, moe_inter = tc["num_local_experts"], tc["intermediate_size"]
        dense = [tc["intermediate_size"]]  # shared expert
        if tc.get("interleave_moe_layer_step", 1) > 1:
            dense.append(tc["intermediate_size_mlp"])
    elif mt == "gpt_oss":
        experts, moe_inter = tc["num_local_experts"], tc["intermediate_size"]
    elif tc.get("num_experts"):
        experts, moe_inter = tc["num_experts"], tc["moe_intermediate_size"]
        if tc.get("shared_expert_intermediate_size"):
            dense.append(tc["shared_expert_intermediate_size"])
        if mt.startswith("gemma4") and tc.get("enable_moe_block"):
            dense.append(tc["intermediate_size"])
    else:
        dense = [tc["intermediate_size"]]
    f.update(dense=dense, moe_inter=moe_inter, experts=experts)
    f["gdn"] = None
    if tc.get("linear_num_value_heads"):
        f["gdn"] = (tc["linear_num_key_heads"], tc["linear_num_value_heads"])
    f["mamba"] = (tc["mamba_num_heads"], tc["n_groups"]) if mt == "nemotron_h" else None
    vc = c.get("vision_config")
    # vLLM TP-shards SigLIP (Gemma 3), the Qwen3 ViT (Qwen3.5) and Llama 4's ViT by default;
    # Gemma 4's tower is HF AutoModel and replicated.
    f["vision"] = None
    if vc and not mt.startswith("gemma4"):
        f["vision"] = (vc.get("num_attention_heads") or vc["num_heads"], vc["intermediate_size"])
    q = c.get("quantization_config") or {}
    f["fp8"] = None
    if q.get("quant_method") == "fp8" and q.get("weight_block_size"):
        b = q["weight_block_size"][0]
        v, qk = tc["v_head_dim"], tc["qk_nope_head_dim"] + tc["qk_rope_head_dim"]
        rows = [f["q"] * v, *dense]  # row-parallel inputs: o_proj, dense and shared down_proj
        cols = [f["q"] * qk, f["q"] * (v + tc["qk_nope_head_dim"])]  # q_b_proj, kv_b_proj
        f["fp8"] = (b, rows + cols)
    return f


def _kv_ok(kv: int, tp: int) -> bool:
    return kv % tp == 0 if tp < kv else tp % kv == 0


def _layer_refusals(f: dict[str, Any], tp: int, ep: bool) -> list[str]:
    """Attention, feed-forward and recurrent-state rules: whole units per TP rank."""
    r: list[str] = []
    if f["q"] % tp:
        r.append("q_heads")
    if any(not _kv_ok(k, tp) for k in f["kv"]):
        r.append("kv_heads")
    if any(d % tp for d in f["dense"]):
        r.append("dense_mlp")
    if f["experts"] and f["mt"] != "gpt_oss" and f["moe_inter"] % (1 if ep else tp):
        r.append("moe_intermediate")
    if f["gdn"]:
        k, v = f["gdn"]
        r += ["gdn_v_heads"] * bool(v % tp) + ["gdn_k_heads"] * bool(k % tp)
    if f["mamba"]:
        heads, groups = f["mamba"]
        r += ["mamba_heads"] * bool(heads % tp) + ["mamba_groups"] * bool(
            groups != 1 and groups % tp
        )
    return r


def _engine_refusals(f: dict[str, Any], tp: int, dp: int, pp: int, ep: bool) -> list[str]:
    """vLLM-specific rules, and the ones Lamport leaves open until R2."""
    r: list[str] = []
    if f["experts"] and f["mt"] in ("qwen3_moe", "qwen3_next") and tp > f["experts"]:
        r.append("tp_gt_experts")
    if f["mt"] == "gpt_oss" and f["moe_inter"] % (tp * pp * (dp if ep else 1)):
        r.append("gpt_oss_world")
    if f["vision"]:
        heads, inter = f["vision"]
        if heads % tp:
            r.append("vision_heads")
        elif inter % tp:
            r.append("vision_mlp")
    if (-(-f["vocab"] // 64) * 64) % tp:
        r.append("vocab")
    if f["fp8"] and tp > 1:
        b, dims = f["fp8"]
        if any((d // tp) % b for d in dims):
            r.append("fp8_block")
    return r


def refusals(f: dict[str, Any], tp: int, dp: int, pp: int, ep: bool) -> list[str]:
    """Rule ids vLLM refuses this split for; empty if it runs."""
    return _layer_refusals(f, tp, ep) + _engine_refusals(f, tp, dp, pp, ep)


def domain(f: dict[str, Any], n: int) -> list[tuple[int, int, int, bool]]:
    """Splits of ``n`` devices in Lamport's default search space."""
    out = []
    for tp in (d for d in range(1, n + 1) if n % d == 0):
        rest = n // tp
        for dp in (d for d in range(1, rest + 1) if rest % d == 0):
            pp = rest // dp
            if pp > f["layers"]:
                continue
            for ep in (False, True) if f["experts"] and tp * dp > 1 else (False,):
                out.append((tp, dp, pp, ep))
    return out


def key(tp: int, dp: int, pp: int, ep: bool) -> str:
    return f"{tp},{dp},{pp},{int(ep)}"


def build(root: Path = ROOT) -> dict[str, Any]:
    models: dict[str, Any] = {}
    for cfg in sorted((root / "models").glob("*/config.json")):
        f = facts(json.loads(cfg.read_text(encoding="utf-8")))
        refused = {}
        for n in range(1, MAX_DEVICES + 1):
            for s in domain(f, n):
                if r := refusals(f, *s):
                    refused[key(*s)] = r
        by_reason: dict[str, list[str]] = {}
        for k, r in refused.items():
            by_reason.setdefault("+".join(r), []).append(k)
        models[cfg.parent.name] = dict(sorted(by_reason.items()))
    return {
        "schema": "legality-fixture-v1",
        "engine": "vllm",
        "version": VLLM_VERSION,
        "commit": VLLM_COMMIT,
        "max_devices": MAX_DEVICES,
        "domain": "tp*dp*pp = n for n in 1..max_devices, pp <= layers, ep for MoE when tp*dp > 1",
        "rules": {k: {"class": c, "source": s} for k, (c, s) in RULES.items()},
        "models": models,
    }


def render(doc: dict[str, Any]) -> str:
    """One line per (model, reasons) group, so a change shows as a readable diff."""
    head = {k: v for k, v in doc.items() if k != "models"}
    lines = json.dumps(head, indent=1)[:-2] + ',\n "models": {\n'
    models = []
    for name, groups in doc["models"].items():
        body = ",\n".join(f"   {json.dumps(r)}: {json.dumps(keys)}" for r, keys in groups.items())
        models.append(f"  {json.dumps(name)}: {{\n{body}\n  }}")
    return lines + ",\n".join(models) + "\n }\n}\n"


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument(
        "--check", action="store_true", help="fail if the committed table is out of date"
    )
    a = ap.parse_args()
    text = render(build())
    if a.check:
        if not FIXTURE.exists() or FIXTURE.read_text(encoding="utf-8") != text:
            rel = FIXTURE.relative_to(ROOT)
            print(f"{rel} is out of date: run python tools/legality_oracle.py")
            return 1
        print(f"{FIXTURE.relative_to(ROOT)} is up to date")
        return 0
    FIXTURE.parent.mkdir(parents=True, exist_ok=True)
    FIXTURE.write_text(text, encoding="utf-8", newline="\n")
    print(f"wrote {FIXTURE.relative_to(ROOT)}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
