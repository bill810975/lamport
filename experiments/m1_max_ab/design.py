"""Frozen inputs and shared checks for the Metal experiment."""

import math
import random
import socket
from dataclasses import dataclass
from itertools import product

from lamport import bench, serve
from prepare import MODEL

PORT = 18763
URL = f"http://127.0.0.1:{PORT}"
COMMON = ["--host", "127.0.0.1", "--kv-cache-memory-bytes", "1073741824"]
DEFAULT = [
    "--tensor-parallel-size",
    "1",
    "--max-model-len",
    "1024",
    "--dtype",
    "float16",
    "--kv-cache-dtype",
    "float16",
]
PLAN = [*DEFAULT[:2], "--max-num-seqs", "8", *DEFAULT[2:]]
ORDERS = ("DP", "PD", "PD", "DP")
PAIRS = (
    ("ab.json", "DP", 8, 21081),
    ("pair2.json", "PD", 8, 21081),
    ("pair3.json", "PD", 8, 21081),
    ("pair4.json", "DP", 8, 21081),
    ("burst1.json", "DP", 16, 21082),
    ("burst2.json", "PD", 16, 21082),
)


@dataclass(frozen=True)
class Cell:
    clients: int
    prompt: int
    output: int
    count: int
    seed: int


def training():
    grid = list(product((1, 3, 6, 10), (80, 240, 416)))
    random.Random(21012).shuffle(grid)
    return [Cell(c, length, 48, max(24, 6 * c), 21300 + i) for i, (c, length) in enumerate(grid)]


def check_launches(plan):
    serve.validate(plan)
    base = bench.baseline_launch(plan)
    for launch, expected in ((plan, PLAN), (base, DEFAULT)):
        serve.validate(launch)
        if (
            launch["engine"] != "vllm"
            or launch["args"] != expected
            or launch["env"]
            or launch["replicas"] != 1
            or launch["devices_per_replica"] != 1
            or not launch["realisable"]
            or launch["approximations"]
            or launch["unrealised"]
        ):
            raise ValueError("unexpected engine settings")
    return base


def free_port():
    with socket.socket() as sock:
        sock.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
        sock.bind(("127.0.0.1", PORT))


def finite(x):
    return type(x) in (int, float) and math.isfinite(x)


def checked(result, cell):
    meta = {
        "schema": "bench-result-v1",
        "model": MODEL,
        "urls": [URL],
        "concurrency": cell.clients,
        "warmup": cell.clients,
        "seed": cell.seed,
    }
    if any(result[k] != v or type(result[k]) is not type(v) for k, v in meta.items()):
        raise ValueError("unexpected client settings")
    records = [bench.Record(**r) for r in result["records"]]
    if len(records) != cell.count:
        raise ValueError("incomplete run")
    for r in records:
        if (
            r.error is not None
            or (r.prompt_tokens, r.output_tokens, r.generated)
            != (cell.prompt, cell.output, cell.output)
            or not all(type(x) is int for x in (r.prompt_tokens, r.output_tokens, r.generated))
            or not all(finite(t) for t in (r.start_s, r.first_s, r.end_s))
            or not 0 <= r.start_s < r.first_s < r.end_s
        ):
            raise ValueError("invalid request")
    if bench.summarise(records) != result["summary"]:
        raise ValueError("summary differs from raw observations")
    return records
