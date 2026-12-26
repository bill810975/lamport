"""Collect the calibration corpus on one isolated, unscored default server."""

import json
from pathlib import Path

from design import COMMON, PORT, URL, check_launches, checked, free_port, training
from lamport import bench, serve
from prepare import INPUTS, MODEL, WEIGHTS, digest


def verify_files():
    for name, upstream in INPUTS.items():
        expected = (
            "5933ddc591bfc403fe294f8345684a5c8db1301684aa8712db89582858880610"
            if name == WEIGHTS
            else upstream
        )
        if digest(Path(MODEL) / name) != expected:
            raise ValueError(f"unexpected serving file: {name}")


def capture():
    verify_files()
    base = check_launches(serve.load("dry.vllm.json"))
    (cmd,) = serve.commands(base, MODEL, COMMON, port=PORT, base_env={})
    free_port()
    with Path("training.jsonl").open("x") as out, Path("training.log").open("xb") as log:
        server = bench._start(cmd, log)
        try:
            bench.wait_ready(URL, server, 240)
            for cell in training():
                requests = [bench.Request(cell.prompt, cell.output)] * (cell.clients + cell.count)
                run = bench.measure([URL], MODEL, requests, cell.clients, seed=cell.seed)
                print(json.dumps(run, allow_nan=False, separators=(",", ":")), file=out, flush=True)
                checked(run, cell)
                print(f"{cell.seed} finished {cell.count} requests", flush=True)
        finally:
            bench._stop([server])


if __name__ == "__main__":
    capture()
