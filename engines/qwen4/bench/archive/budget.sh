#!/usr/bin/env bash
# Usage: systemd-run --user --scope -p MemoryMax=B -p MemorySwapMax=0 bench/budget.sh OUT PROMPT SEED TOKENS
# Discards one warm-up per placement, then runs cache-only (0) and ten fixed layers (10) in ABBA order.
set -euo pipefail
out=$1; prompt=$2; seed=$3; tokens=$4
cd "$(dirname "$0")/../../../.."
common=(--prompt "$prompt" --seed "$seed" --tokens "$tokens" --demand)
run() {
  if [[ $2 == 0 ]]; then python3 bench/paired.py "$out/$1" "${common[@]}" --gpu-expert-layers 0 --cache 5856 plain
  else python3 bench/paired.py "$out/$1" "${common[@]}" --gpu-expert-layers 10 --cache 2700 plain; fi
}
mkdir -p "$out"
cg=/sys/fs/cgroup$(sed -n "s/^0:://p" /proc/self/cgroup)
cat "$cg/memory.max" > "$out/memory.max"
run warm0 0 >/dev/null; run warm10 10 >/dev/null
i=0
for p in 0 10 10 0; do run "r$i-p$p" "$p"; i=$((i+1)); done
cat "$cg/memory.peak" > "$out/memory.peak"; cat "$cg/memory.events" > "$out/memory.events"
