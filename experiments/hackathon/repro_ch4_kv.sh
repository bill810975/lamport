#!/usr/bin/env bash
# Fresh-clone reproduction of Challenge 4 (transfer) and Challenge 3 (ttft) on the upstream base
# commit 360472f3ed8a058870647bf328c104737337290d and on the pushed head of
# upstream-ch4-gptoss-kv-fp8. Builds once in the base copy, reuses the virtual environment and
# compiled extension in the head copy (the Rust crates are identical), and prints both full
# scorer outputs (leaderboard rows) for each tree. Leaves both clone directories untouched.
# Usage: bash experiments/hackathon/repro_ch4_kv.sh [workdir]
set -euo pipefail

export PATH="${HOME}/.cargo/bin:${HOME}/.local/bin:${PATH}"
export LIBCLANG_PATH="${LIBCLANG_PATH:-/usr/lib/x86_64-linux-gnu}"
export CARGO_BUILD_JOBS="${CARGO_BUILD_JOBS:-4}"

BASE_SHA="${BASE_SHA:-360472f3ed8a058870647bf328c104737337290d}"
BRANCH="${BRANCH:-upstream-ch4-gptoss-kv-fp8}"
FORK="${FORK:-https://github.com/bill810975/lamport}"
UPSTREAM="${UPSTREAM:-https://github.com/inferphysics/lamport}"

if [ "$#" -ge 1 ]; then
  work="$1"
else
  work="$(mktemp -d)"
fi

mkdir -p -- "$work"
work="$(cd -- "$work" && pwd)"
log="$work/repro.log"
: > "$log"

git clone --quiet "$UPSTREAM" "$work/base"
if ! git -C "$work/base" cat-file -e "${BASE_SHA}^{commit}" 2>/dev/null; then
  git -C "$work/base" fetch --quiet origin "$BASE_SHA"
fi
git -C "$work/base" checkout --quiet "$BASE_SHA"
git clone --quiet --branch "$BRANCH" "$FORK" "$work/head"

{
  echo "workdir: $work"
  echo "base_sha_requested: $BASE_SHA"
  echo "base_sha: $(git -C "$work/base" rev-parse HEAD)"
  echo "head_sha: $(git -C "$work/head" rev-parse HEAD)"
} | tee -a "$log"

cd -- "$work/base"
uv sync --quiet
uv run maturin develop --uv --release --quiet > "$work/maturin.log" 2>&1

# Share the compiled extension and virtual environment with the head copy (same Rust crates).
cp -R -- "$work/base/.venv" "$work/head/.venv"
cp -a -- "$work/base/python/lamport/"*_core*.so "$work/head/python/lamport/" 2>/dev/null || true

score_chain() {
  local label="$1" dir="$2"
  cd -- "$dir"
  local py="$dir/.venv/bin/python"
  echo "=== $label commit $(git -C "$dir" rev-parse HEAD)" >> "$log"
  taskset -c 120-191 "$py" experiments/public_calibration/fetch_inferencemax.py >> "$log" 2>&1
  echo "--- $label evaluate.py" >> "$log"
  taskset -c 120-191 "$py" experiments/public_calibration/evaluate.py >> "$log" 2>&1
  echo "--- $label score.py transfer" >> "$log"
  taskset -c 120-191 "$py" experiments/hackathon/score.py transfer >> "$log" 2>&1
  echo "--- $label serving.py" >> "$log"
  taskset -c 120-191 "$py" experiments/public_calibration/serving.py >> "$log" 2>&1
  echo "--- $label score.py ttft" >> "$log"
  taskset -c 120-191 "$py" experiments/hackathon/score.py ttft >> "$log" 2>&1
}

score_chain base "$work/base"
score_chain head "$work/head"

echo "--- base (upstream $BASE_SHA)"
grep -A4 -- "--- base score.py transfer" "$log"
grep -A4 -- "--- base score.py ttft" "$log"
echo "--- head ($BRANCH $(git -C "$work/head" rev-parse HEAD))"
grep -A4 -- "--- head score.py transfer" "$log"
grep -A4 -- "--- head score.py ttft" "$log"
echo "log: $log"
