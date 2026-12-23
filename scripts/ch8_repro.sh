#!/usr/bin/env bash
# One-command reproduction of the Challenge 8 wafer-bonded 3D-DRAM entry: prints the base
# scorer line (upstream main with silicon/n7-hbm4-lean.yaml) and the head scorer line
# (this branch with silicon/n7-wbond.yaml) from a fresh clone.
set -euo pipefail
BRANCH="${BRANCH:-upstream-ch8-wafer-bonded-dram}"
BASE_REF="${BASE_REF:-360472f3ed8a058870647bf328c104737337290d}"
WORK="${WORK:-$HOME/contest_work/lamport/implementer-deepseek-53/ch8_repro}"
REPO="${REPO:-https://github.com/bill810975/lamport.git}"
mkdir -p "$WORK"
export PATH="$HOME/.cargo/bin:$HOME/.local/bin:$PATH"
export LIBCLANG_PATH="${LIBCLANG_PATH:-/usr/lib/x86_64-linux-gnu}"
export CARGO_BUILD_JOBS=4
cd "$WORK"
rm -rf repo && git clone -q "$REPO" repo && cd repo
git fetch -q origin "$BRANCH"
git checkout -q "$BASE_REF"
uv sync --locked >/dev/null 2>&1
uv run --no-sync maturin develop --uv --release >/dev/null 2>&1
echo "== base ($BASE_REF, silicon/n7-hbm4-lean.yaml) =="
taskset -c 120-191 uv run --no-sync lamport size --model models/llama-3.1-70b \
  --machine machines/h100-host.yaml --prices silicon/n7-hbm4-lean.yaml \
  --tpot-target-ms 10 --concurrency 32 --context 4096 --weights fp8 --kv fp8 \
  --compute bf16 --mode engine --vary tier.hbm.capacity_bytes=96GiB \
  --vary tier.hbm.read_bytes_per_s=11980.8GB/s \
  --vary peak.bf16=756.9408e12,791.3472e12,825.7536e12 -o "$WORK/base_sizing.json" >/dev/null
taskset -c 120-191 uv run --no-sync python experiments/hackathon/score.py chip \
  "$WORK/base_sizing.json" silicon/n7-hbm4-lean.yaml | head -1
git checkout -q "origin/$BRANCH"
echo "== head ($BRANCH, silicon/n7-wbond.yaml) =="
taskset -c 120-191 uv run --no-sync lamport size --model models/llama-3.1-70b \
  --machine machines/fractile-like.yaml --prices silicon/n7-wbond.yaml \
  --tpot-target-ms 10 --concurrency 32 --context 4096 --weights fp8 --kv fp8 \
  --compute bf16 --mode engine --vary level.node.devices=1 \
  --vary level.card.devices=2,4,8 --vary tier.sram.capacity_bytes=40000000 \
  --vary tier.stacked_dram.capacity_bytes=25GB \
  --vary tier.stacked_dram.read_bytes_per_s=5TB/s \
  --vary peak.bf16=120e12,140e12,160e12,180e12,200e12,220e12,225e12 \
  -o "$WORK/head_sizing.json" >/dev/null
taskset -c 120-191 uv run --no-sync python experiments/hackathon/score.py chip \
  "$WORK/head_sizing.json" silicon/n7-wbond.yaml | head -1
