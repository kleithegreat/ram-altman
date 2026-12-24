#!/usr/bin/env bash
# One launcher profile on the frozen Wave 6 prompt: NAME PROMPT(short|medium|long) DRAWS -- server options. See docs/archive/orchestrator.md.
set -euo pipefail
name=${1:?name} size=${2:?short, medium or long} draws=${3:?draws}
[[ $name =~ ^[[:alnum:]][[:alnum:]_-]*$ && ${4:-} == -- ]] || { echo "usage: NAME short|medium|long DRAWS -- OPTIONS" >&2; exit 2; }
shift 4
if [[ -n ${LD_PRELOAD:-} || -n ${!RAM_@} || -n ${!LLAMA_MOE_CACHE_@} ]]; then echo "start with a clean environment" >&2; exit 2; fi
root="$PWD/build/w6"
server=${SERVER:-$PWD/build/server-sparse/bin/ram-server}
case $size in
    short) prompt=(--target-tokens 9100 --seed 42) ;;
    medium) prompt=(--quote-chat-markers --target-tokens 50000 --chars-per-token 3.155368652422251 --seed "${SEED:-43}") ;;
    long) prompt=(--quote-chat-markers --target-tokens 200000 --chars-per-token 3.155368652422251 --seed "${SEED:-43}") ;;
    *) exit 2 ;;
esac
source engines/qwen4/model-paths.sh
resolve_weights
export MODEL PLE GIT_CEILING_DIRECTORIES="$root" GGML_BACKEND_PATH="$root/backend-sparse/lib/ggml-cuda.so"
python3 -B bench/idle.py wait "${NEED_MIB:-9200}" ${BUSY_MAX:+--busy "$BUSY_MAX"}
python3 -B bench/idle.py watch "$root/$name.load" &
watcher=$!
trap 'kill "$watcher" 2>/dev/null || true' EXIT
preload=
if [[ -n ${PROBE:-} ]]; then
    preload="$root/probe/lib/probe.so"
    export RAM_PROBE_LOGITS="$root/$name/logits.bin"
fi
[[ -z ${ROUTES:-} ]] || export LLAMA_MOE_CACHE_TRACE="$root/$name/routes.bin"
LD_PRELOAD="$preload" python3 -Bu engines/qwen4/bench/long_decode.py --server "$server" --out "$root/$name" --repo-dir "$(<"$root/snapshot.path")" \
    --host-layout "$root/layout.json" "${prompt[@]}" --tokens "$draws" --timeout 7200 -- "$@" >/dev/null
grep '^ram: \(decision\|expert cache\|batch\|loan\)' "$root/$name/server.log" >&2
python3 -B engines/qwen4/bench/long_decode.py --audit "$root/$name" >"$root/$name.out"
echo "$name $(python3 -B bench/idle.py report "$root/$name.load")"
