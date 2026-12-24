#!/usr/bin/env bash
# One fresh, fixed-placement session at a time. See docs/archive/wave6.md.
set -euo pipefail

idle() {
    if pgrep -af 'engines/nemochonk/|llama-server|ram-http|stressapptest' ||
       systemctl --user is-active --quiet magnitude-serve.service; then
        echo "Wave 6 requires an idle host" >&2
        exit 1
    fi
}

root="$PWD/build/w6"
server="$root/server-sparse/bin/ram-server"
export GGML_BACKEND_PATH="$root/backend-sparse/lib/ggml-cuda.so"
mode=${1:?see docs/archive/wave6.md}
case $mode in
    setup|plan|smoke|pin-smoke|probe|pin-probe|trace|pin-trace|time|pin-time|full|pin-full) ;;
    *) echo "unknown mode" >&2; exit 2 ;;
esac
if [[ -n ${LD_PRELOAD:-} || -n ${!RAM_@} || -n ${!LLAMA_MOE_CACHE_@} ]]; then
    echo "start with a clean preload, RAM_* and LLAMA_MOE_CACHE_* environment" >&2
    exit 2
fi
idle
source engines/qwen4/model-paths.sh
resolve_weights
export MODEL PLE
if [[ $mode == setup ]]; then
    mkdir -p "$root"
    for pkg in default backend-sparse server-sparse scratch probe trace; do
        idle
        nix build ".#$pkg" --builders '' -o "$root/$pkg"
    done
    idle
    "$root/default/bin/qwen" --inspect >"$root/layout.json"
    snapshot=$(mktemp -d "$root/snapshot.XXXXXX")
    git archive 00209ff | tar -xf - -C "$snapshot"
    echo "$snapshot" >"$root/snapshot.path"
    exit
fi

width=${2:?expected width}
[[ $width =~ ^(512|576|640|768|1024)$ ]] || { echo "unknown width" >&2; exit 2; }
ctx=221184 cache=2048 draws=128
prompt=(--quote-chat-markers --target-tokens 200000 --chars-per-token 3.155368652422251 --seed "${WAVE6_SEED:-43}")
if [[ $mode == smoke || $mode == pin-smoke ]]; then
    ctx=16384 cache=3900
    prompt=(--target-tokens 9100 --seed 42)
fi
opts=(--server-fit --long -c "$ctx" --n-cpu-moe 40 --moe-cache-mib "$cache" -b "$width" -ub "$width" --fit-target 768)
export RAM_READAHEAD=auto RAM_CACHE_MAX_BATCH=32 GGML_OP_OFFLOAD_MIN_BATCH=32 RAM_ASYNC_MOE=0 RAM_STAGING_MIB=0
idle
"$server" --plan "${opts[@]}"
[[ $mode != plan ]] || exit 0

name=${3:?expected fresh session name}
[[ $name =~ ^[[:alnum:]][[:alnum:]_-]*$ ]] || exit 2
out="$root/$name"
snapshot=$(<"$root/snapshot.path")
# Keep git ls-files in long_decode from discovering the enclosing checkout.
export GIT_CEILING_DIRECTORIES="$root"
preload=
audit=(python3 -B engines/qwen4/bench/long_decode.py --audit "$out")
case ${mode#pin-} in
    smoke|probe)
        preload="$root/scratch/lib/scratch.so:$root/probe/lib/probe.so"
        export RAM_PROBE_BULK=1 RAM_PROBE_LOGITS="$out/logits.bin"
        audit=(python3 -B engines/qwen4/bench/prefill_report.py "$out")
        if [[ -n ${4:-} ]]; then audit+=(--control "$root/$4"); fi
        if [[ $mode == pin-* ]]; then audit+=(--pinned); fi
        ;;
    trace)
        preload="$root/trace/lib/trace.so"
        export RAM_CUPTI_API=1 RAM_CUPTI_EARLY=1 RAM_CUPTI_PREFILL=4096,49152,98304,147456,196000
        audit=(python3 -B engines/qwen4/bench/phase_report.py "$out" --positions 4096 49152 98304 147456 196000)
        ;;
    time) ;;
    full) draws=20480 ;;
esac
if [[ $mode == pin-* ]]; then preload="${preload:+$preload:}$root/probe/lib/pinned.so"; fi
idle
LD_PRELOAD="$preload" python3 -Bu engines/qwen4/bench/long_decode.py --server "$server" --out "$out" \
    --repo-dir "$snapshot" --host-layout "$root/layout.json" "${prompt[@]}" --tokens "$draws" \
    --timeout 7200 -- "${opts[@]}" > /dev/null
if [[ $mode == pin-* ]]; then grep '^probe: pinned ' "$out/server.log" >&2; fi
"${audit[@]}"
