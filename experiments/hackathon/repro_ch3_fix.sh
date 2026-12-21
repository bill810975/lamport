#!/usr/bin/env bash
# Build, verify the pinned InferenceMAX snapshot, then regenerate the public calibrations and
# score Challenges 3 and 4 into one output directory.
set -euo pipefail

usage() {
  echo "usage: bash experiments/hackathon/repro_ch3_fix.sh <outdir>" >&2
  exit 2
}

if [ "$#" -ne 1 ]; then
  usage
fi
outdir="$1"
case "$outdir" in
  ""|-*)
    echo "invalid output directory: $outdir" >&2
    exit 2
    ;;
esac

repo_root="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/../.." && pwd)"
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

parse_expected_snapshot() {
  uv run python -c '
import ast
import re
import sys
from pathlib import Path

doc = ast.get_docstring(ast.parse(Path("experiments/hackathon/score.py").read_text())) or ""
match = re.search(
    r"has\s+([0-9][0-9,]*)\s+points\s+and\s+SHA-256\s+\x60?([0-9a-f]{64})\x60?", doc
)
if match is None:
    sys.exit("cannot parse expected snapshot point count and SHA-256 from score.py docstring")
print(match.group(1).replace(",", ""), match.group(2))
'
}

verify_snapshot() {
  local expected_values expected_points expected_sha actual_sha actual_points
  expected_values="$(parse_expected_snapshot)"
  read -r expected_points expected_sha <<< "$expected_values"
  actual_sha="$(sha256sum -- "$snapshot_file" | cut -d' ' -f1)"
  actual_points="$(
    uv run python -c 'import sys; from lamport import public; print(len(public.load_corpus(sys.argv[1])))' "$snapshot_file"
  )"
  {
    echo "snapshot_file=$snapshot_file"
    echo "expected_sha256=$expected_sha"
    echo "expected_points=$expected_points"
    echo "actual_sha256=$actual_sha"
    echo "actual_points=$actual_points"
    if [ "$actual_sha" = "$expected_sha" ] && [ "$actual_points" = "$expected_points" ]; then
      echo "snapshot_match=yes"
    else
      echo "snapshot_match=no"
    fi
  } > "$outdir/snapshot.txt"
  if [ "$actual_sha" != "$expected_sha" ] || [ "$actual_points" != "$expected_points" ]; then
    echo "SNAPSHOT MISMATCH: expected points=$expected_points sha256=$expected_sha; actual points=$actual_points sha256=$actual_sha" >&2
    return 1
  fi
}

calib_dir="$repo_root/calibrations/public"
calib_backup="$(mktemp -d)"
cp -R -- "$calib_dir/." "$calib_backup/"
restore_calibrations() {
  cp -R -- "$calib_backup/." "$calib_dir/"
  rm -rf -- "${calib_backup:?}"
}
trap restore_calibrations EXIT

run_logged sync uv sync
if [ "$(cat "$outdir/sync.exit")" != "0" ]; then
  exit 1
fi

{
  date -u +%FT%TZ
  echo "head=$(git rev-parse HEAD)"
  echo "status:"
  git status --porcelain
  echo "cpu: $(awk -F': ' '/^model name/ {print $2; exit}' /proc/cpuinfo)"
  echo "nproc: $(nproc)"
  uname -srm
  grep '^PRETTY_NAME=' /etc/os-release || true
  uptime
  rustc --version || true
  cargo --version || true
  uv --version || true
  .venv/bin/python --version || true
} > "$outdir/environment.txt"

run_logged maturin uv run maturin develop --uv --release
if [ "$(cat "$outdir/maturin.exit")" != "0" ]; then
  exit 1
fi

snapshot_file=calibrations/public/corpus/inferencemax.yaml
if [ ! -f "$snapshot_file" ]; then
  run_logged fetch_inferencemax uv run python experiments/public_calibration/fetch_inferencemax.py
  if [ "$(cat "$outdir/fetch_inferencemax.exit")" != "0" ]; then
    exit 1
  fi
fi
if ! verify_snapshot; then
  exit 1
fi

run_logged evaluate uv run python experiments/public_calibration/evaluate.py
copy_results
if [ "$(cat "$outdir/evaluate.exit")" != "0" ]; then
  exit 1
fi
run_logged serving uv run python experiments/public_calibration/serving.py
copy_results
if [ "$(cat "$outdir/serving.exit")" != "0" ]; then
  exit 1
fi
run_logged score_ttft uv run python experiments/hackathon/score.py ttft
run_logged score_transfer uv run python experiments/hackathon/score.py transfer

exit "$overall_rc"
