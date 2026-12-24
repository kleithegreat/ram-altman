#!/usr/bin/env bash
# One memory scope for a whole paired sweep; see docs/archive/tuning.md#expert-readahead.
set -euo pipefail
if (( $# < 3 )); then
  echo "usage: $0 MEMORY_MAX OUT [paired.py options] PLAN ..." >&2
  exit 2
fi
cd "$(dirname "$0")/../../../.."
limit=$1
out=$2
shift 2
[[ ! -e "$out" ]] || { echo "output path exists: $out" >&2; exit 1; }
source engines/qwen4/model-paths.sh
resolve_weights
export MODEL PLE
python3 bench/evict.py "$MODEL" "$PLE"
systemd-run --user --scope --quiet -p "MemoryMax=$limit" -p MemorySwapMax=0 bash -ec '
  cg=/sys/fs/cgroup$(sed -n "s/^0:://p" /proc/self/cgroup)
  python3 bench/paired.py "$@"
  for f in memory.max memory.peak memory.swap.max memory.events; do
    cat "$cg/$f" > "$1/$f"
  done
' bench "$out" "$@"
python3 bench/pairs_report.py "$out"
