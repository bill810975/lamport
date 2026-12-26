"""CPU-only unit tests with artificial records, without servers or saved timing data."""

from dataclasses import asdict

import pytest
from design import DEFAULT, PAIRS, PLAN, URL
from lamport import bench
from pairs import command
from prepare import MODEL
from replay import orient_capture, verify_pair


def fake_arm(label, scale, clients=8, seed=21081):
    records = []
    for i in range(128):
        start = scale * (i // clients)
        records.append(bench.Record(512, 64, start, start + scale / 5, start + scale, 64))
    return {
        "model": MODEL,
        "schema": "bench-result-v1",
        "urls": [URL],
        "seed": seed,
        "concurrency": clients,
        "warmup": clients,
        "launch": {"args": list(DEFAULT if label == "D" else PLAN), "env": {}, "replicas": 1},
        "records": [asdict(r) for r in records],
        "summary": bench.summarise(records),
    }


def fake_pair(order, clients=8, seed=21081):
    arms = {"D": fake_arm("D", 2, clients, seed), "P": fake_arm("P", 1, clients, seed)}
    first, second = arms[order[0]], arms[order[1]]
    return {
        "requests_from": {"prompt_tokens": 512, "output_tokens": 64},
        "baseline": first,
        "plan": second,
        "comparison": bench.compare(first, second),
    }


@pytest.mark.parametrize("index", [0, 1, 4, 5])
def test_pair_orientation(index):
    spec = PAIRS[index]
    _, order, clients, seed = spec
    doc = fake_pair(order, clients, seed)
    assert ("--baseline" in command(spec)) == (order == "PD")
    raw_ratio = doc["comparison"]["metrics"]["output_tok_s"]["ratio"]
    assert raw_ratio == pytest.approx(2 if order == "DP" else 0.5)
    canonical = orient_capture(doc, spec)
    assert canonical["comparison"]["metrics"]["output_tok_s"]["ratio"] == pytest.approx(2)
    if order == "PD":
        assert canonical["baseline"] is doc["plan"]
        assert canonical["plan"] is doc["baseline"]
        with pytest.raises(ValueError, match="launch"):
            verify_pair(doc, spec)
        with pytest.raises(ValueError, match="launch order"):
            verify_pair(dict(canonical, launch_order="DP"), spec)
    result = verify_pair(canonical, spec)
    assert result["order"] == order
    assert result["ratio"] == pytest.approx(2)
    assert result["D"]["peak"] == result["P"]["peak"] == clients


@pytest.mark.parametrize(
    ("where", "value"),
    [("seed", 8), ("warmup", 1), ("model", "other"), ("concurrency", 16), ("urls", [])],
)
def test_reject_different_run(where, value):
    doc = fake_pair("DP")
    doc["plan"][where] = value
    with pytest.raises(ValueError, match="client settings"):
        verify_pair(doc, PAIRS[0])


@pytest.mark.parametrize(
    ("field", "value"),
    [
        ("start_s", -1),
        ("first_s", 5.0),
        ("generated", 65),
        ("generated", 63),
        ("prompt_tokens", 511),
        ("error", "bad"),
    ],
)
def test_bad_record_even_if_resummarized(field, value):
    doc = fake_pair("DP")
    plan = doc["plan"]
    plan["records"][0][field] = value
    plan["summary"] = bench.summarise([bench.Record(**r) for r in plan["records"]])
    with pytest.raises(ValueError, match="invalid request"):
        verify_pair(doc, PAIRS[0])


def test_reject_bad_order_or_sidecar():
    doc = fake_pair("DP")
    with pytest.raises(ValueError, match="launch"):
        verify_pair(doc, PAIRS[1])
    doc["comparison"]["metrics"]["output_tok_s"]["ratio"] = 999
    with pytest.raises(ValueError, match="comparison"):
        verify_pair(doc, PAIRS[0])
    doc["baseline"]["summary"]["requests"] = 3
    with pytest.raises(ValueError, match="summary"):
        verify_pair(doc, PAIRS[0])
