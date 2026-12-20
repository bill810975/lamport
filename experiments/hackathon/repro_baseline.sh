#!/usr/bin/env bash
# Refresh the InferenceMAX snapshot and record the Challenge 3, 4 and 9 baseline.
set -euo pipefail

if [ "$#" -ne 1 ]; then
  echo "usage: bash experiments/hackathon/repro_baseline.sh <outdir>" >&2
  exit 2
fi

case "$1" in
  ""|-*)
    echo "invalid output directory: $1" >&2
    exit 2
    ;;
esac

repo_root="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/../.." && pwd)"
outdir="$1"
mkdir -p -- "$outdir"
outdir="$(cd -- "$outdir" && pwd)"
cd -- "$repo_root"

overall_rc=0
: > "$outdir/exit_codes.txt"

run_logged() {
  local name="$1"
  shift
  local rc=0
  printf '%s\n' "$*" > "$outdir/$name.command"
  date -u +%FT%TZ > "$outdir/$name.started"
  "$@" > "$outdir/$name.log" 2>&1 || rc=$?
  date -u +%FT%TZ > "$outdir/$name.finished"
  printf '%s\n' "$rc" > "$outdir/$name.exit"
  printf '%s %s\n' "$name" "$rc" >> "$outdir/exit_codes.txt"
  if [ "$rc" -ne 0 ]; then
    overall_rc=1
  fi
}

copy_results() {
  if [ -d results/public_calibration ]; then
    mkdir -p "$outdir/results/public_calibration"
    cp -R -- results/public_calibration/. "$outdir/results/public_calibration/"
  fi
}

record_load() {
  {
    date -u +%FT%TZ
    uptime
  } > "$outdir/$1.load"
}

{
  date -u +%FT%TZ
  echo "head=$(git rev-parse HEAD)"
  echo "status:"
  git status --porcelain
  echo "cpu: $(awk -F': ' '/^model name/ {print $2; exit}' /proc/cpuinfo)"
  echo "nproc: $(nproc)"
  uname -a
  grep '^PRETTY_NAME=' /etc/os-release || true
  uptime
  rustc --version || true
  cargo --version || true
  uv --version || true
  uv run python --version || true
} > "$outdir/environment.txt"

run_logged fetch_inferencemax uv run python experiments/public_calibration/fetch_inferencemax.py
snapshot_file=calibrations/public/corpus/inferencemax.yaml
expected_sha=5558c8a165f71cc6652a86bd6cbdbe5a359244f417bca10690eb597ce473bb8c
expected_points=3552
{
  echo "snapshot_file=$snapshot_file"
  echo "expected_sha256=$expected_sha"
  echo "expected_points=$expected_points"
  if [ -f "$snapshot_file" ]; then
    echo "actual_sha256=$(sha256sum "$snapshot_file" | cut -d' ' -f1)"
    echo "actual_points=$(uv run python -c 'from lamport import public; print(len(public.load_corpus("calibrations/public/corpus/inferencemax.yaml")))')"
    echo "scored_snapshot=live"
  else
    echo "actual_sha256=missing"
    echo "actual_points=missing"
  fi
} > "$outdir/snapshot.txt"

run_logged serving uv run python experiments/public_calibration/serving.py
copy_results
run_logged score_ttft uv run python experiments/hackathon/score.py ttft
run_logged evaluate uv run python experiments/public_calibration/evaluate.py
copy_results
run_logged score_transfer uv run python experiments/hackathon/score.py transfer
record_load bench_round1
run_logged bench_round1 cargo bench -p lamport-core --bench search
record_load bench_round2
run_logged bench_round2 cargo bench -p lamport-core --bench search

exit "$overall_rc"
