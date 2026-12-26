"""Issue one stock bench ab invocation at a time. Store results in scorer order."""

import argparse
import json
import shlex
import subprocess
from pathlib import Path

from capture import verify_files
from design import COMMON, PAIRS, PORT, check_launches, free_port
from lamport import serve
from prepare import MODEL

LAUNCH = "plan.vllm.json"
BASELINE = "baseline.vllm.json"


def command(row):
    name, order, clients, seed = row
    args = [LAUNCH] if order == "DP" else [BASELINE, "--baseline", LAUNCH]
    return [
        "lamport",
        "bench",
        "ab",
        *args,
        "--model",
        MODEL,
        "--concurrency",
        str(clients),
        "--prompt-tokens",
        "512",
        "--output-tokens",
        "64",
        "--requests",
        "128",
        "--seed",
        str(seed),
        "--port",
        str(PORT),
        "--startup-timeout",
        "240",
        "-o",
        name,
        "--",
        *COMMON,
    ]


def run(index):
    from replay import orient_capture, verify_pair

    plan = serve.load(LAUNCH)
    if check_launches(plan) != serve.load(BASELINE):
        raise ValueError("unexpected baseline file")
    for i, row in enumerate(PAIRS, 1):
        if Path(row[0]).exists() != (i < index):
            raise ValueError("prior results missing or output already exists")
    row = PAIRS[index - 1]
    path = Path(row[0])
    if list(Path().glob(f"{path.stem}.*.log")):
        raise ValueError("a server log already exists for this pair")
    verify_files()
    free_port()
    argv = command(row)
    print(shlex.join(argv), flush=True)
    subprocess.run(argv, check=True)
    captured = json.loads(path.read_bytes())
    doc = orient_capture(captured, row)
    verify_pair(doc, row)
    if doc is not captured:
        temp = path.with_suffix(".tmp")
        temp.write_text(json.dumps(doc, indent=2) + "\n")
        temp.replace(path)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("pair", type=int, choices=range(1, len(PAIRS) + 1), nargs="?")
    which = parser.parse_args().pair
    if which is None:
        for spec in PAIRS:
            print(shlex.join(command(spec)))
    else:
        run(which)
