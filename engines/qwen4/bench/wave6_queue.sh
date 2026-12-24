#!/usr/bin/env bash
# Serial Wave 6 sessions, each gated on a quiet desktop: "mode width name [control]" ...
set -euo pipefail
root=build/w6
watcher=
trap '[[ -z $watcher ]] || kill "$watcher" 2>/dev/null || true' EXIT
for job in "$@"; do
    read -r mode width name control <<<"$job"
    need=8950
    if (( width > 768 )); then need=9200; fi
    python3 -B bench/idle.py wait "$need"
    python3 -B bench/idle.py watch "$root/$name.load" &
    watcher=$!
    if ! engines/qwen4/bench/wave6.sh "$mode" "$width" "$name" ${control:+"$control"} >"$root/$name.out" 2>&1; then
        echo "$name failed" >&2
        tail -c 1500 "$root/$name.out" >&2
        exit 1
    fi
    kill "$watcher"
    wait "$watcher" 2>/dev/null || true
    watcher=
    echo "$name $(python3 -B bench/idle.py report "$root/$name.load")"
done
