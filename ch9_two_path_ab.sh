#!/usr/bin/env bash
# Interleaved A/B of `cargo bench -p lamport-core --bench search` for the two-path
# stage LP-corner shortcut. Builds base and head once in separate target directories,
# then runs them alternately for at least five rounds, both pinned to the same CPUs.
set -euo pipefail

WORK="${1:-$PWD/ch9-two-path-ab}"
BASE_REPO="${BASE_REPO:-https://github.com/inferphysics/lamport}"
HEAD_REPO="${HEAD_REPO:-https://github.com/bill810975/lamport}"
BASE_SHA="${BASE_SHA:-360472f3ed8a058870647bf328c104737337290d}"
HEAD_REF="${HEAD_REF:-upstream-ch9-two-path-lp}"
CPUS="${CPUS:-120-135}"
ROUNDS="${ROUNDS:-5}"
JOBS="${CARGO_BUILD_JOBS:-4}"
if [ "$ROUNDS" -lt 5 ]; then
  echo "ROUNDS must be at least 5" >&2
  exit 2
fi

mkdir -p "$WORK/logs"
cd "$WORK"

if [ ! -d base/.git ]; then
  git clone --quiet "$BASE_REPO" base
  (cd base && git checkout --quiet "$BASE_SHA")
fi
if [ ! -d head/.git ]; then
  git clone --quiet "$HEAD_REPO" head
  (cd head && git fetch --quiet origin "$HEAD_REF" && git checkout --quiet FETCH_HEAD)
fi

BASE_TARGET="$WORK/targets/base"
HEAD_TARGET="$WORK/targets/head"
mkdir -p "$BASE_TARGET" "$HEAD_TARGET"

{
  echo "== base build $(date -u +%FT%TZ) $(cd base && git rev-parse HEAD)"
  echo "CARGO_TARGET_DIR=$BASE_TARGET CPUS=$CPUS JOBS=$JOBS"
  (cd base && CARGO_TARGET_DIR="$BASE_TARGET" CARGO_BUILD_JOBS="$JOBS" \
    taskset -c "$CPUS" cargo bench -p lamport-core --bench search --locked --no-run)
} 2>&1 | tee "$WORK/logs/build_base.log"

{
  echo "== head build $(date -u +%FT%TZ) $(cd head && git rev-parse HEAD)"
  echo "CARGO_TARGET_DIR=$HEAD_TARGET CPUS=$CPUS JOBS=$JOBS"
  (cd head && CARGO_TARGET_DIR="$HEAD_TARGET" CARGO_BUILD_JOBS="$JOBS" \
    taskset -c "$CPUS" cargo bench -p lamport-core --bench search --locked --no-run)
} 2>&1 | tee "$WORK/logs/build_head.log"

for round in $(seq 1 "$ROUNDS"); do
  for side in base head; do
    if [ "$side" = base ]; then
      target="$BASE_TARGET"
    else
      target="$HEAD_TARGET"
    fi
    log="$WORK/logs/${side}_r${round}.log"
    {
      (
        cd "$side"
        echo "== $side round $round $(date -u +%FT%TZ) sha=$(git rev-parse HEAD) nproc=$(nproc)"
        echo "load: $(uptime)"
        CARGO_TARGET_DIR="$target" CARGO_BUILD_JOBS="$JOBS" \
          taskset -c "$CPUS" cargo bench -p lamport-core --bench search --locked
      )
    } 2>&1 | tee "$log"
  done
done
