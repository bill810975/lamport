"""Validation and published-number trust checks for ``machines/ascend910c-8.yaml``.

Primary sources:
- Huawei Atlas 800T A3 SuperNode Technical Whitepaper 07 (2026-05-12):
  https://e.huawei.com/cn/documents/products/computing/90b631ded60d42b09bedfc9b790f355b
- Huawei Atlas 800T A3 product page:
  https://e.huawei.com/cn/products/computing/ascend/atlas-800t-a3
- Huawei Atlas 900 A3 SuperPoD product page (200 ns hop):
  https://e.huawei.com/cn/products/computing/ascend/atlas-900-a3-superpod
- Zuo et al., "Serving Large Language Models on Huawei CloudMatrix384", arXiv:2506.12708v3,
  Tables 2-4 (published DeepSeek-R1 INT8 prefill/decoding on Ascend 910).
- MonoKV, arXiv:2612.31925v1, Section 5.1 (16 NPU dies per 8-module node, 64 GB HBM/die).
- RONDO, arXiv:2612.00673v1, Section 5.1 (64 GiB HBM per NPU die, 512 GiB aggregate).
- Huawei ES3000 V7 product page and brochure 25H2 (ES3500P V7: 15.36 TB, 14.8/11 GB/s).
- Huawei ES3521A V7 brochure 25H2 (3.84 TB, 560/530 MB/s per SATA SSD).

See ``experiments/ascend/check.py`` for the full trust-check script and its decode diagnostic.
"""

from __future__ import annotations

import json
from pathlib import Path

import pytest
from lamport import _core, machine

ROOT = Path(__file__).resolve().parents[2]
ASCEND = ROOT / "machines" / "ascend910c-8.yaml"
MODEL = ROOT / "models" / "deepseek-v3" / "config.json"
BAND = 0.20


def test_ascend910c_validates_and_matches_published_totals() -> None:
    report = machine.check(ASCEND)
    assert report.ok, [str(i) for i in report.issues]
    assert report.unsourced == 0
    assert report.weakest_confidence == "assumed"

    data = machine.load(ASCEND).data
    assert data["device_count"] == 8
    assert data["topology"][0]["level"] == "lingqu"
    assert data["topology"][0]["devices"] == 8
    assert data["topology"][0]["bytes_per_s"] == pytest.approx(392e9)
    assert data["topology"][0].get("link_bytes_per_s") is None
    assert data["topology"][0]["hop_ns"] == pytest.approx(200.0)

    paths = {p["id"]: p for p in data["device"]["paths"]}
    tiers = {t["name"]: t for t in data["device"]["tiers"]}
    nodes = {n["id"]: n for n in data["shared_nodes"]}
    assert [t["name"] for t in data["device"]["tiers"]] == [
        "hbm0",
        "hbm1",
        "host",
        "nvme",
        "sata",
    ]
    assert tiers["hbm0"]["capacity_bytes"] == tiers["hbm1"]["capacity_bytes"] == 64e9
    assert paths["hbm0"]["read_bytes_per_s"] == paths["hbm1"]["read_bytes_per_s"] == 1.6e12
    assert tiers["host"]["capacity_bytes"] == 512e9
    assert paths["ub_host"]["read_bytes_per_s"] == 392e9
    assert paths["ub_host"]["via"] == ["ub_l1_switch", "host_dram"]
    assert paths["nvme_storage"]["read_bytes_per_s"] == pytest.approx(14.8e9)
    assert paths["nvme_storage"]["write_bytes_per_s"] == pytest.approx(11e9)
    assert tiers["nvme"]["capacity_bytes"] == pytest.approx(15.36e12)
    assert paths["sata_storage"]["read_bytes_per_s"] == pytest.approx(140e6)
    assert paths["sata_storage"]["write_bytes_per_s"] == pytest.approx(132.5e6)
    assert tiers["sata"]["capacity_bytes"] == pytest.approx(960e9)
    assert paths["roce"]["read_bytes_per_s"] == 50e9
    assert paths["roce"]["via"] == ["roce_l1_cdr", "roce_uplink"]
    assert nodes["ub_l1_switch"]["bytes_per_s"] == pytest.approx(2.8e12)
    assert nodes["host_dram"]["bytes_per_s"] == pytest.approx(1.2288e12)
    assert nodes["roce_l1_cdr"]["bytes_per_s"] == pytest.approx(400e9)
    assert nodes["roce_uplink"]["bytes_per_s"] == pytest.approx(400e9)

    peaks = data["device"]["compute"]["peak_flops_per_s"]
    assert peaks["fp16"] == pytest.approx(752e12)
    assert peaks["bf16"] == pytest.approx(752e12)
    assert peaks["fp32"] == pytest.approx(198e12)
    assert peaks["int8"] == pytest.approx(1.5e15)
    totals = data["vendor_totals"]
    assert totals["tiers"]["hbm0"]["capacity_bytes"] == pytest.approx(512e9)
    assert totals["tiers"]["hbm0"]["read_bytes_per_s"] == pytest.approx(12.8e12)
    assert totals["tiers"]["hbm1"]["capacity_bytes"] == pytest.approx(512e9)
    assert totals["tiers"]["hbm1"]["read_bytes_per_s"] == pytest.approx(12.8e12)
    assert totals["tiers"]["host"]["capacity_bytes"] == pytest.approx(4096e9)
    assert totals["tiers"]["nvme"]["capacity_bytes"] == pytest.approx(122.88e12)
    assert totals["tiers"]["nvme"]["read_bytes_per_s"] == pytest.approx(118.4e9)
    assert totals["tiers"]["sata"]["capacity_bytes"] == pytest.approx(7.68e12)
    assert totals["tiers"]["sata"]["read_bytes_per_s"] == pytest.approx(1.12e9)
    assert totals["peak_flops_per_s"]["int8"] == pytest.approx(12e15)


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


def test_dual_die_hbm_tiers_are_both_used() -> None:
    cm = _core.CostModel(str(MODEL), str(ASCEND))
    step = json.loads(cm.step(_plan(tp=1, dp=8, ep=True), json.dumps({"contexts": [4096] * 64})))
    assert step["feasible"]
    used = step["capacity_used"]
    assert used["hbm0"] > 0 and used["hbm1"] > 0


@pytest.mark.parametrize(
    ("label", "published_tok_s"),
    [
        ("default", 5655.0),
        ("perfect EPLB", 6688.0),
    ],
)
def test_ascend910c_published_prefill_trust_check(label: str, published_tok_s: float) -> None:
    """Uncalibrated TP8 prefill on the 8-module node matches published per-NPU throughput."""
    cm = _core.CostModel(str(MODEL), str(ASCEND))
    step = json.loads(
        cm.step(
            _plan(tp=8, dp=1, ep=True),
            json.dumps({"contexts": [], "prefill_tokens": 4096, "prefill_context": 0}),
        )
    )
    assert step["feasible"]
    predicted = 4096.0 / (float(step["cycle"]) * 8)
    err = predicted / published_tok_s - 1.0
    assert abs(err) <= BAND, (
        f"{label}: predicted {predicted:.0f} tok/s/NPU vs published {published_tok_s:.0f} "
        f"({err:+.1%}, outside +-{BAND:.0%})"
    )
