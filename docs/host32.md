# 32 GB host: hardware boundary and baseline

## Hardware change · 21 December 2026

Same NixOS desktop, Core i5-11400 and RTX 3080 10 GB. Owner-reported DIMM settings (`dmidecode` confirmed 3,200 MT/s on all four). Linux reported 31,956 MiB physical memory and 31,955 MiB swap after the change. Zstd zram consumes physical memory; its logical size is not additional RAM.

| | Original Wave 3 host | New host |
|---|---|---|
| DIMMs | 2 × 8 GB Corsair | 4 × 8 GB, one of each kit per channel |
| DDR4 | 3,600 MT/s, XMP | 3,200 MT/s, manual, XMP disabled |
| Primary timings | 18-22-22-42 | 18-22-22-42 |
| Command rate / DRAM voltage | unknown / 1.35 V rated | 2T / 1.35 V |
| Zstd zram | 16 GB | 32 GB |

- A1/B1: Crucial Ballistix `BL8G32C16U4B.8FE`, DDR4-3200 CL16.
- A2/B2: Corsair Vengeance LPX `CMK16GX4M2D3600C18` ver 4.33, DDR4-3600 CL18.

**Provisionally stable.** Around 2024 the Ballistix kit at XMP 3200 coincided with intermittent game crashes, application errors, freezes and occasional memory-related BSODs despite passing memory tests. Replacing it with the Corsair kit resolved the symptoms. The cause was never established. The new mixed configuration uses relaxed timings. The owner reported zero incidents/errors in five-minute individual tests of each Ballistix DIMM with XMP off, then 20 minutes with all four at 2133 (23.00 GB/s) and 20 minutes at 3200 (29.76 GB/s), using `stressapptest -W -m 6 -M 24000 -s 1200` for the combined runs. No overnight validation reported. These are stress-test figures, not inference or sustained DRAM bandwidth measurements.

**Triage rule.** The [top-k membership variation, different sampled paths and isolated FP32 row 3,848](decode.md#long-context-repeatability) all predate reinstallation of the Ballistix kit. So do the repaired checker crash and the 237.70 GB read outlier. Preserve the same numerical and correctness gates. For a *new* unexplained mismatch, crash, CUDA error or corrupt artifact, save hashes, exact inputs and logs, repeat on the same backend and check software and hardware evidence. If suspicious, coordinate a control at 2133 or on the original Corsair kit before a long debugging effort. Never overlap dedicated memory stress tests and performance measurements.

## What the comparison can tell us

The [16 GB runs](decode.md#completed-200k-answers) are historical controls. This is a whole-system comparison: capacity doubled, transfer rate fell 11.1%, DIMM population, command settings and zram changed. A [cgroup budget](tuning.md#memory-limited-host) can isolate memory pressure on the new host but cannot reproduce the old DIMMs or speed. Keep the original results, `bench/budget.sh` and constrained-memory placement fallback.

Use the same server `b12977-1579b02`, Wave 3 dense `d3ac9b7b…` and sparse `265d74c5…` plugins, IQ3_XXS `97be0ad8…`, lazy Q8_0 PLE `537fac73…` and embedded Jinja `32f281fe…`. High effort, temperature 1, top-k 20, top-p .95, min-p 0, seed 43, no speculation, one Q8_0 slot, direct uploads, automatic readahead. Each request uses a fresh server and uncached prompt. Distinguish **Linux file cache** from server KV reuse and the VRAM expert cache. Keep the existing placement policy until the baseline is verified.

### 200K protocol

Use the [frozen archive](decode.md#long-context-ab-protocol) and the 20,480-token generation budget. Run serially on an idle host. `MODEL` and `PLE` are the original weight paths. Generate the layout once with `result/bin/qwen --inspect >build/layout.json` using those same files. Use a fresh output root.

```sh
source tools/model-paths.sh
resolve_weights
export MODEL PLE
snapshot=$(mktemp -d)
git archive 00209ff | tar -xf - -C "$snapshot"
for session in 01-dense 02-sparse 03-sparse 04-dense; do
    case $session in *dense) arm=w3-backend;; *sparse) arm=w3-sparse;; esac
    GGML_BACKEND_PATH="$PWD/build/$arm/lib/ggml-cuda.so" \
    python3 -B bench/long_decode.py --out "build/b32-full/$session" \
        --host-layout build/layout.json --repo-dir "$snapshot" --quote-chat-markers \
        --target-tokens 200000 --chars-per-token 3.155368652422251 --seed 43 \
        --tokens 20480 --timeout 7200 -- --long -c 221184 --n-cpu-moe 40 \
        --moe-cache-mib 2048 -b 512 -ub 512 --fit-target 768 || exit
done
python3 -B bench/long_decode.py --audit build/b32-full
```

`--host-layout` uses Linux `mincore` on private mappings of read-only files before launch, before the request and after the request, outside HTTP timing. Count only tensor bytes covered by resident file pages, including partial boundary pages. The 120 routed tensors in blocks 0–39 total 11,548 MiB; block 40 is the draft head. PLE is a separate 21,760,487,424-byte embedding. `main_cached` includes experts; do not add them twice. Residency is a point-in-time page-cache observation, not process RSS, GPU hits or per-file disk traffic.

The client samples `/proc` once at the first nonempty output event, including reasoning. `to_first_output` and `after_first_output` approximate prefill and generation I/O; they include HTTP effects and may straddle a decode step. Startup is separate. Process `read_bytes` includes readahead. Gap percentiles describe client output events, which can coalesce tokens. Committed throughput always uses server `(predicted_n - 1) / decode_seconds`.
