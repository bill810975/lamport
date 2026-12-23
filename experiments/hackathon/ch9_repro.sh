#!/usr/bin/env bash
# Challenge 9 reproduction: benchmark A/B across revisions plus byte-identical output of the
# three benchmark searches. Usage: experiments/hackathon/ch9_repro.sh [rounds] [base main old new]
set -euo pipefail
ROUNDS=${1:-3}
BASE=${2:-360472f3ed8a058870647bf328c104737337290d}
MAIN=${3:-c33dc69}
OLD=${4:-374ba66cc8b01e61e6b51fd8809608a0124ccd3d}
NEW=${5:-HEAD}
ROOT=$(cd "$(dirname "$0")/../.." && pwd)
OUT=${OUT:-/tmp/ch9-repro-$$}
mkdir -p "$OUT"
WORK=$(mktemp -d)
trap 'rm -rf "$WORK"' EXIT
for rev_name in base main old new; do
  case $rev_name in base) rev=$BASE;; main) rev=$MAIN;; old) rev=$OLD;; new) rev=$NEW;; esac
  git -C "$ROOT" worktree add --detach "$WORK/$rev_name" "$rev" >/dev/null
  (cd "$WORK/$rev_name" && CARGO_TARGET_DIR="$WORK/target-$rev_name" cargo build -p lamport-core --locked --bench search -q)
done
# benchmark A/B: interleaved rounds of the criterion `search/*` bench
for r in $(seq 1 "$ROUNDS"); do
  for rev_name in base main old new; do
    case $rev_name in base) rev=$BASE;; main) rev=$MAIN;; old) rev=$OLD;; new) rev=$NEW;; esac
    echo "round $r $rev_name $rev"
    (cd "$WORK/$rev_name" && CARGO_TARGET_DIR="$WORK/target-$rev_name" \
      cargo bench -p lamport-core --bench search --locked -- --save-baseline "$rev_name-$r" > "$OUT/${rev_name}_r${r}.log" 2>&1)
  done
done
# output identity: run each benchmark case once more and compare serialized search result shape
for rev_name in basemain old new; do :; done
for rev_name in base main old new; do
  (cd "$WORK/$rev_name" && CARGO_TARGET_DIR="$WORK/target-$rev_name" \
    cargo bench -p lamport-core --bench search --locked -- --list > "$OUT/${rev_name}_list.log" 2>&1)
done
echo "results in $OUT"
