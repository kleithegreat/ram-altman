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

## Unchanged 200K baseline

[New sessions](../results/host32-200k.jsonl) and historical [forward](../results/wave3-200k-full.jsonl) and [reverse](../results/wave3-200k-full-reverse.jsonl) sessions: 200,376 uncached prompt tokens, quoted snapshot `00209ff`, request `06604876…`, 221,184 Q8_0 positions, 0 static + 2,048 MiB cached experts, 7,742 MiB projected, 768 MiB reserve. No cache reset between servers. The 16 GB cache state was not sampled; its p50s below come from the preserved raw client traces.

| RAM / order | Plugin | Generated | Prefill s | Decode s | Committed tok/s | HTTP s | Gap p50 / p95 / p99 ms | Reads GB | Major faults |
|---|---|---:|---:|---:|---:|---:|---|---:|---:|
| 16 GB 1 | dense | 12,387 | 361.53 | 366.68 | 33.78 | 728.41 | 28.87 / 36.66 / 56.05 | 23.12 | 122,981 |
| 16 GB 2 | sparse | 12,387 | 347.84 | 186.97 | 66.25 | 535.02 | 14.44 / 20.81 / 31.57 | 16.54 | 93,911 |
| 16 GB 3 | sparse | 12,387 | 341.19 | 183.41 | 67.53 | 524.71 | 14.26 / 20.23 / 30.41 | 14.94 | 87,305 |
| 16 GB 4 | dense | 13,651 | 490.82 | 378.74 | 36.04 | 869.74 | 27.35 / 32.63 / 50.48 | 237.70 | 356,688 |
| 32 GB 1 | dense | 15,140 | 368.25 | 449.56 | 33.67 | 817.91 | 29.11 / 36.34 / 49.22 | 15.95 | 18,027 |
| 32 GB 2 | sparse | 12,387 | 417.47 | 208.69 | 59.35 | 626.25 | 16.10 / 24.33 / 35.09 | 6.17 | 20,600 |

Both new responses stopped naturally with 3/3 exact labeled codes and no truncation. Sparse reproduced the earlier text `9bd0696d…` and 886,628,868,096 upload bytes. Fewer reads and faults did **not** mean faster wall time. Dense generated a different summary (`6c027144…`), sharing the first 18,908 reasoning characters with the old reverse dense run. This is not a matched-output dense/sparse comparison. The desktop was in use: after the sparse request GPU free space was 323 MiB. The next launch had only 1,732 MiB available for experts and was rejected before loading. The spike did not recur in the first two requests; its original last-in-order condition has not yet been replicated.

| 32 GB run | Experts cached MiB: prelaunch / ready / end | PLE cached MiB: prelaunch / ready / end | Startup s / GB read | Through first output GB / faults | Remaining GB / faults |
|---|---|---|---|---|---|
| Dense | 0 / 1,824 / 11,542 | 0.12 / 0.38 / 58.48 | 4.71 / 3.95 | 14.88 / 16,109 | 1.07 / 1,918 |
| Sparse | 11,542 / 11,542 / 11,497 | 58.48 / 58.73 / 145.91 | 2.41 / 0.81 | 5.51 / 12,570 | 0.65 / 8,030 |

At exit, 99.95% and 99.55% of routed expert bytes were resident. Even a nearly resident expert pool does not imply that the entire working set is hot. The end snapshots cannot attribute the remaining I/O to PLE or distinguish newly faulted pages from pages evicted during the request.

## Numerical and short controls

- [Q8_0 diagnostic](../results/host32-q8-logits.jsonl): 9,979 prompt tokens, seed 42, 16,384 positions, 512/512 batch, 0 + 3,900 MiB, `probe.so` without CUPTI. Both plugins matched 128 sampled IDs and all 128 × 248,320 FP32 values. Digest `47b6026f…` matches [16 GB](../results/wave3-q8-diagnostic.jsonl).
- [F16 diagnostic](../results/host32-short-logits.jsonl): 65,536 positions, 256/256 batch, `server-fused2` plugin, 0 + **3,400** MiB. All 512 FP32 rows matched the [16 GB digest](../results/wave3-logits.jsonl) `5d659a98…` despite the different cache budget. The original 4,400 MiB plan required more free VRAM than available.
- [Four uninstrumented short sessions](../results/host32-short.jsonl) at that smaller budget matched the original prompts and all 16 generated token sequences. Pooled warm decode **88.22 committed tok/s**, 27.54 s mean HTTP for the three warm turns. The last three processes recorded zero request reads and major faults. Uploads were 113.87 GB/process versus 74.93 GB at 4,400 MiB. Do not interpret the difference from 105.01 tok/s as a RAM speed effect.

For F16 run `bench/serve_decode.py` as in the [short protocol](decode.md#matched-short-decode-21-december-2026) with the Wave 3 dense plugin, `--n-cpu-moe 40 --moe-cache-mib 3400`, 768 tokens for timing and 128 with `probe.so` and `RAM_PROBE_LOGITS` for the separate diagnostic. Use `bench/decode_report.py` on each group. For Q8_0 follow the [9,979-token control](decode.md#long-context-ab-protocol) with `probe.so` instead of `trace.so` and compare with `bench/long_logits.py`.

## 200K protocol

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
