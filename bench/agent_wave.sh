#!/usr/bin/env bash
# Queue one engine and quant, validating each cell before advancing. See docs/long-agent.md.
set -euo pipefail
engine=${1:?usage: bench/agent_wave.sh ENGINE OUTPUT_DIR CELL...}
out=${2:?missing output directory}
shift 2
(( $# > 0 )) || { echo "choose cells: smoke short long mid deep full" >&2; exit 2; }
case "$engine" in
    nemochonk) unset MODEL ;;
    cascade) test -f "${MODEL:?export the verified Cascade GGUF}" ;;
    *) exit 2 ;;
esac
command -v bwrap >/dev/null || { echo "Use nix develop for bwrap" >&2; exit 2; }
mkdir -p "$out"
for cell in "$@"; do
    ctx=65536
    opts=()
    if [[ ${TOOLS_ONLY:-0} != 1 ]]; then opts+=(--edit); fi
    case "$cell" in
        smoke) tokens=8000 ;;
        short) tokens=50000 ;;
        long) tokens=50000 ctx=204800 ;;
        mid) tokens=100000 ctx=131072 ;;
        deep) tokens=100000 ctx=204800 ;;
        full) tokens=180000 ctx=204800 ;;
        *) echo "unknown cell: $cell" >&2; exit 2 ;;
    esac
    if [[ ${BUDGET:-0} == 1 ]]; then opts+=(--budget); fi
    if [[ ${CPU_POWER:-0} == 1 ]]; then opts+=(--cpu-power); fi
    if [[ ${WIDE:-0} == 1 ]]; then opts+=(--wide); fi
    if [[ -n ${CACHE_MIB:-} ]]; then opts+=(--cache-mib "$CACHE_MIB"); fi
    if [[ -n ${WIDTH:-} ]]; then opts+=(--width "$WIDTH"); fi
    if [[ -n ${HOST_POOL:-} ]]; then opts+=(--host-pool "$HOST_POOL"); fi
    dest="$out/$cell"
    [[ ! -e "$dest" ]] || { echo "$dest exists" >&2; exit 2; }
    if systemctl --user is-active --quiet magnitude-serve.service; then
        echo "Magnitude is running" >&2
        exit 1
    fi
    python3 -B bench/idle.py wait "${NEED_MIB:-8700}" --limit 120
    echo "$engine $cell"
    python3 -Bu bench/long_agent.py "$engine" "$dest" --context "$ctx" --tokens "$tokens" \
        --seed "${SEED:-42}" --max-power-w "${MAX_POWER_W:-180}" --monitor "${opts[@]}"
    python3 -B bench/long_agent_report.py "$dest" > "$dest/audit.json"
    python3 - "$dest/audit.json" <<'PY'
import json, sys
row = json.load(open(sys.argv[1]))
turns = row["turns"]
gpu = row["gpu"]
free = min(gpu["min_free_mib"], min(t["load"]["min_free_mib"] for t in turns))
ram = min(t["load"]["min_available_kib"] for t in turns) // 1024
cpu = turns[0]["load"]["foreign_cpu_pct_p95"]
print(f"min free {free} MiB VRAM, {ram} MiB RAM, outside CPU p95 {cpu}%, HTTP {sum(t['http_ms'] for t in turns)/1000:.2f}s")
print(f"limit {gpu['limit_w']} W, sampled max {gpu['max_draw_w']} W, {gpu['max_temp_c']} C, {gpu['peak_used_mib']} MiB occupied")
if not row["ok"] or free < 512 or gpu["peak_used_mib"] > 9728 or ram < 1024 or cpu > 8:
    sys.exit("review this session before continuing")
PY
done
