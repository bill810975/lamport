#!/usr/bin/env bash
# Interleaved A/B of `cargo bench -p lamport-core --bench search` from fresh clones:
# base (upstream main) and head (fork branch), base, head, base, head.
set -euo pipefail
WORK="${1:-$PWD/ch9-ab}"
BASE_REPO="${BASE_REPO:-https://github.com/inferphysics/lamport}"
HEAD_REPO="${HEAD_REPO:-https://github.com/bill810975/lamport}"
BASE_SHA="${BASE_SHA:-360472f3ed8a058870647bf328c104737337290d}"
HEAD_REF="${HEAD_REF:-origin/upstream-ch9-batched-stage-milp}"
CPUS="${CPUS:-120-191}"
MKL_ENV="CARGO_BUILD_JOBS=4"
mkdir -p "$WORK" && cd "$WORK"
if [ ! -d base ]; then
  git clone --quiet "$BASE_REPO" base
  (cd base && git checkout -q "$BASE_SHA")
fi
if [ ! -d head ]; then
  git clone --quiet "$HEAD_REPO" head
  (cd head && git fetch -q origin upstream-ch9-batched-stage-milp && git checkout -q FETCH_HEAD)
fi
for round in 1 2; do
  for side in base head; do
    echo "== $side round $round load: $(uptime)"
    (cd "$side" && env $MKL_ENV taskset -c "$CPUS" cargo bench -p lamport-core --bench search --locked 2>&1 | grep -E "^search/|time:")
  done
done
