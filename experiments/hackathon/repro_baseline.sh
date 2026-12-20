#!/usr/bin/env bash
# Refresh the InferenceMAX snapshot and record the Challenge 3, 4 and 9 baseline.
set -euo pipefail

usage() {
  echo "usage: bash experiments/hackathon/repro_baseline.sh [--only snapshot] [--allow-snapshot-mismatch] <outdir>" >&2
  echo "snapshot.txt records scored_snapshot=live only when scoring runs, else scored_snapshot=none" >&2
  exit 2
}

only=""
allow_snapshot_mismatch=0
outdir=""
while [ "$#" -gt 0 ]; do
  case "$1" in
    --only)
      if [ "$#" -lt 2 ]; then
        usage
      fi
      only="$2"
      if [ "$only" != snapshot ]; then
        usage
      fi
      shift 2
      ;;
    --allow-snapshot-mismatch)
      allow_snapshot_mismatch=1
      shift
      ;;
    "")
      echo "invalid output directory: $1" >&2
      exit 2
      ;;
    -*)
      echo "invalid output directory: $1" >&2
      exit 2
      ;;
    *)
      if [ -n "$outdir" ]; then
        usage
      fi
      outdir="$1"
      shift
      ;;
  esac
done
if [ -z "$outdir" ]; then
  usage
fi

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

record_load() {
  {
    date -u +%FT%TZ
    uptime
  } > "$outdir/$1.load"
}

snapshot_file=calibrations/public/corpus/inferencemax.yaml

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

run_snapshot() {
  local scoring="$1"
  local expected_values expected_points expected_sha actual_sha actual_points match scored_snapshot
  if ! expected_values="$(parse_expected_snapshot)"; then
    echo "cannot parse expected snapshot values from experiments/hackathon/score.py docstring" >&2
    return 1
  fi
  read -r expected_points expected_sha <<< "$expected_values"
  if [ -f "$snapshot_file" ]; then
    actual_sha="$(sha256sum -- "$snapshot_file" | cut -d' ' -f1)"
    if ! actual_points="$(
      uv run python -c 'from lamport import public; print(len(public.load_corpus("calibrations/public/corpus/inferencemax.yaml")))'
    )"; then
      actual_points="unreadable"
    fi
  else
    actual_sha="missing"
    actual_points="missing"
  fi
  if [ "$actual_sha" = "$expected_sha" ] && [ "$actual_points" = "$expected_points" ]; then
    match=yes
  else
    match=no
  fi
  scored_snapshot="none"
  if [ "$scoring" -eq 1 ] && [ "$actual_sha" != missing ] && { [ "$match" = yes ] || [ "$allow_snapshot_mismatch" -eq 1 ]; }; then
    scored_snapshot="live"
  fi
  {
    echo "snapshot_file=$snapshot_file"
    echo "expected_sha256=$expected_sha"
    echo "expected_points=$expected_points"
    echo "actual_sha256=$actual_sha"
    echo "actual_points=$actual_points"
    echo "snapshot_match=$match"
    echo "scored_snapshot=$scored_snapshot"
  } > "$outdir/snapshot.txt"
  if [ "$match" = no ]; then
    echo "SNAPSHOT MISMATCH: expected points=$expected_points sha256=$expected_sha; actual points=$actual_points sha256=$actual_sha" >&2
    if [ "$allow_snapshot_mismatch" -eq 1 ]; then
      echo "continuing with mismatched snapshot (--allow-snapshot-mismatch)" >&2
    else
      echo "refusing to score; pass --allow-snapshot-mismatch to continue" >&2
      return 1
    fi
  fi
}

if [ "$only" = snapshot ]; then
  if ! run_snapshot 0; then
    exit 1
  fi
  exit 0
fi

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
if ! run_snapshot 1; then
  exit 1
fi
run_logged serving uv run python experiments/public_calibration/serving.py
copy_results
run_logged score_ttft uv run python experiments/hackathon/score.py ttft
run_logged evaluate uv run python experiments/public_calibration/evaluate.py
copy_results
run_logged score_transfer uv run python experiments/hackathon/score.py transfer
run_logged residuals uv run python experiments/hackathon/derive_residuals.py "$repo_root" "$outdir"
record_load bench_round1
run_logged bench_round1 cargo bench -p lamport-core --bench search
record_load bench_round2
run_logged bench_round2 cargo bench -p lamport-core --bench search

exit "$overall_rc"
