# Reproduce the Metal comparison

Use the PR checkout. The CPU-only checks work from the repository root in
the normal Lamport development environment. Only the recapture requires
Apple Silicon, MLX and model weights.

```sh
python experiments/hackathon/score.py bench experiments/m1_max_ab/ab.json
python experiments/m1_max_ab/provenance.py
python experiments/m1_max_ab/replay.py
pytest -q experiments/m1_max_ab
```

## Create an isolated recapture directory

I used macOS 27.0.1 build 26A434 (including its Metal driver), arm64,
Python 3.12.13 and uv 0.10.9. The Rust extension was built in release mode
with rustc 1.95.0 and maturin 1.16.0. Use the repository lockfile for
Lamport. Start at the root and use a new working directory so that no
committed measurements are overwritten.

```sh
uv sync --locked
uv run --no-sync maturin develop --uv --release --locked --skip-install
root=$PWD
exp=$root/experiments/m1_max_ab
work=$(mktemp -d)
cd "$work"
uv venv --python 3.12.13 serve-env
uv pip install --python serve-env/bin/python -r "$exp/serving.txt"
uv pip check --python serve-env/bin/python
mkdir -p models/qwen3-0.6b-base machines calibrations/public home tmp cache
cp "$exp/machines/m1-max-24.yaml" machines/
cp "$root/models/qwen3-0.6b-base/config.json" models/qwen3-0.6b-base/
```

The [vLLM](https://github.com/vllm-project/vllm/releases/tag/v0.35.0)
and [Metal](https://github.com/vllm-project/vllm-metal/releases/tag/v0.35.0)
wheels are pinned by hash. I installed local copies from those URLs. The
Metal wheel specifies the MLX-LM source revision in `serving.txt`. This
run used the stable Torch package. The two Python environments are separate.

Download only the eight files listed in `prepare.INPUTS` from
[the pinned model tree](https://huggingface.co/Qwen/Qwen3-0.6B-Base/tree/da87bfb608c14b7cf20ba1ce41287e8de496c0cd)
into `$work/Qwen3-0.6B-Base`. The following steps operate offline. Use a short
temporary path for the engine's Unix sockets. The example assumes a POSIX shell
with `/opt/homebrew/bin` on this Mac.

```sh
offline() {
  env -i HOME="$work/home" TMPDIR="$work/tmp" LANG=en_US.UTF-8 LC_ALL=en_US.UTF-8 \
    XDG_CACHE_HOME="$work/cache" \
    PATH="$root/.venv/bin:$work/serve-env/bin:/opt/homebrew/bin:/usr/bin:/bin:/usr/sbin:/sbin" \
    PYTHONNOUSERSITE=1 PYTHONDONTWRITEBYTECODE=1 OMP_NUM_THREADS=1 \
    HF_HUB_OFFLINE=1 HF_DATASETS_OFFLINE=1 TRANSFORMERS_OFFLINE=1 \
    HF_HUB_DISABLE_TELEMETRY=1 DO_NOT_TRACK=1 VLLM_NO_USAGE_STATS=1 VLLM_DO_NOT_TRACK=1 \
    VLLM_METAL_BACKEND=mlx VLLM_MLX_DEVICE=gpu VLLM_HOST_IP=127.0.0.1 \
    VLLM_LOOPBACK_IP=127.0.0.1 TOKENIZERS_PARALLELISM=false VLLM_LOGGING_LEVEL=INFO "$@"
}
offline serve-env/bin/python "$exp/prepare.py"
offline serve-env/bin/python "$exp/engine.py"
offline lamport check machines/m1-max-24.yaml
```

Compare the last JSON line from the configuration probe to `engine.json`.
The probe resolves settings with the OpenAI server usage context. It does
not query a running engine. The hardware file is manual because
`lamport detect` looks for NVIDIA or AMD drivers. It describes a shared
physical pool. The server's KV cap is a separate resource limit.

## Fit from scratch or reuse the published profile

```sh
make_plan() {
  offline lamport plan --model models/qwen3-0.6b-base/config.json \
    --machine machines/m1-max-24.yaml --concurrency 8 --context 576 \
    --max-model-len 1024 --weights fp16 --compute fp16 --kv fp16 --engine vllm "$@"
}
make_plan -o dry.json
profile=calibrations/public/m1-max-24.vllm.calib.yaml
```

For an exact launch replay just copy the profile with
`cp "$exp/$profile" "$profile"`. For a fresh device fit, run
`offline python "$exp/capture.py"` once. Check the log for the GPU device,
FP16 settings, paged attention and the requested cache cap. Keep every
measurement. Archive the JSONL first. Pass its public commit and UTC capture
date to `corpus.py` for source attribution. Change the source repository there
if publishing your own recapture.

To reproduce my fit in a clean work directory, use these commands in place
of the fresh capture. Skip the copy if you are fitting your own data and
replace the revision and date with those of your published capture.

```sh
cp "$exp/training.jsonl" .
offline python "$exp/corpus.py" d4e7456c1da5f599cdc8cc9b60ef6806517327f3 2026-12-21 >corpus.json
```

The only tool from the earlier PR is its fitter. Build
[revision cba0366](https://github.com/A2ed/lamport/tree/cba03668774cec745f3a32f0ccf0ef68eb7fb3fd)
in a separate checkout with the same Lamport setup commands. Set `fitter` to
that checkout's absolute `.venv/bin/lamport` path. The original base fitter
does not recognize a sole LPDDR weight tier. This variant keeps the tier
identified as LPDDR. All following planning and benchmarking use the
unmodified base revision.

```sh
offline "$fitter" calibrate public corpus.json --root . --machine m1-max-24 \
  --engine vllm --params bw --held-out --json -o "$profile" >fit.json
```

## Run the frozen experiment

```sh
make_plan --calibration public -o plan.json
offline python -c 'import json
from lamport import bench, serve
print(json.dumps(bench.baseline_launch(serve.load("plan.vllm.json")), indent=2))' >baseline.vllm.json
offline python "$exp/pairs.py"
```

Check that the generated files match the intended plan and baseline before
taking measurements. The last command prints all six exact commands without
starting a server. Run each pair once, in order. The wrapper checks the
model files, the free loopback port and prior captures. It invokes the CLI
and verifies both sets of raw observations before returning. Keep server
logs private as they can contain machine-specific paths.

```sh
for i in 1 2 3 4 5 6
do
  offline python "$exp/pairs.py" "$i" || break
done
offline python "$root/experiments/hackathon/score.py" bench ab.json
offline python -c 'import sys, json
from pathlib import Path
sys.path.insert(0, sys.argv[1])
from replay import analyze
print(json.dumps(analyze(Path.cwd()), indent=2))' "$exp"
```

The stock command writes each pair in chronological order. On reverse
runs, `pairs.py` verifies that comparison, swaps the intact arms and
recomputes plan/default for the stock scorer. The separate `launch_order`
field records PD. Replay also rejects duplicate request timing series.
