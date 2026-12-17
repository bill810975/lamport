"""``lamport legal`` and the plan IR's ``targets`` map (engine profiles R3a)."""

from __future__ import annotations

import json
import re
import shlex
from pathlib import Path

import pytest
from lamport.cli import main

ROOT = Path(__file__).resolve().parents[2]
DESIGN = ROOT / "docs/design/engine-profiles.md"


def test_design_example_is_generated(capsys: pytest.CaptureFixture[str]) -> None:
    """The example in the design's section 8 is exactly what the command prints."""
    m = re.search(
        r"<!-- legal-example: lamport (.+?) -->\n```text\n(.*?)```",
        DESIGN.read_text(encoding="utf-8"),
        re.S,
    )
    assert m
    argv = [a.replace("models/", str(ROOT / "models") + "/") for a in shlex.split(m.group(1))]
    assert main(argv) == 0
    assert capsys.readouterr().out == m.group(2)


def test_explain_names_rule_source_nearest_and_counterfactual(
    capsys: pytest.CaptureFixture[str],
) -> None:
    rc = main(["legal", "--model", str(ROOT / "models/qwen3.5-27b"), "--devices", "3", "--explain"])
    assert rc == 0
    out = capsys.readouterr().out
    assert "tp3 dp1 pp1  refused: kv_heads" in out
    assert "linear.py QKVParallelLinear.__init__" in out
    assert "nearest legal split: tp1 dp" in out
    assert "kv_heads would hold with heads.kv = 3 or 6 (model has 4)" in out


def test_json_and_two_engines(capsys: pytest.CaptureFixture[str]) -> None:
    rc = main(["legal", "--model", str(ROOT / "models/gpt-oss-120b"), "--devices", "7",
               "--engine", "vllm", "--engine", "sglang", "--json"])  # fmt: skip
    assert rc == 0
    doc = json.loads(capsys.readouterr().out)
    assert doc["schema"] == "legality-v1"
    assert doc["engines"]["vllm"]["profile"] == "vllm@0.34.0"
    assert doc["engines"]["sglang"]["profile"] is None
    dp7 = next(s for s in doc["engines"]["vllm"]["splits"]
               if s["split"] == {"tp": 1, "dp": 7, "pp": 1, "ep": True})  # fmt: skip
    assert [r["rule"] for r in dp7["refusals"]] == ["gpt_oss_world"]


def test_plan_ir_records_the_target_verdict(tmp_path: Path) -> None:
    out = tmp_path / "plan.json"
    rc = main([
        "plan", "--model", str(ROOT / "models/llama-3.1-8b"),
        "--machine", str(ROOT / "machines/h100x8-nvlink.yaml"), "--devices", "2",
        "--concurrency", "16", "--context", "2048", "--engine", "vllm", "-o", str(out),
    ])  # fmt: skip
    assert rc == 0
    t = json.loads(out.read_text(encoding="utf-8"))["targets"]["vllm"]
    assert t["legal"] is True
    assert t["profile_id"] == "vllm@0.34.0"
    assert len(t["profile_sha256"]) == 64
