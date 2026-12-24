"""Verify the published fit and detect substitution between stages."""

import json
from shutil import copyfile

import pytest
from corpus import CHIP, PROFILE
from provenance import HERE, verify


def test_calibration_chain():
    assert verify(HERE)["cells"] == 12


@pytest.mark.parametrize(
    ("filename", "error"),
    [
        ("corpus.json", "different calibration measurements"),
        ("fit.json", "profile and calibration records differ"),
        ("plan.json", "different planning inputs"),
    ],
)
def test_mixed_run(tmp_path, filename, error):
    for p in (
        "training.jsonl",
        "corpus.json",
        "fit.json",
        PROFILE,
        f"machines/{CHIP}.yaml",
        "plan.json",
        "plan.vllm.json",
    ):
        target = tmp_path / p
        target.parent.mkdir(parents=True, exist_ok=True)
        copyfile(HERE / p, target)
    path = tmp_path / filename
    doc = json.loads(path.read_bytes())
    if filename == "corpus.json":
        doc["points"][0]["value"] *= 2
    elif filename == "fit.json":
        doc["estimates"]["bw"]["value"] *= 2
    else:
        doc["provenance"]["workload"]["concurrency"] = 16
    path.write_text(json.dumps(doc))
    with pytest.raises(ValueError, match=error):
        verify(tmp_path)
