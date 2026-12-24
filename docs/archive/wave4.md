# Wave 4 · Where the 200K request spends time

Use the [32 GB host and fixed model](host32-baselines.md#what-the-comparison-can-tell-us) and [Wave 3 snapshot protocol](decode.md#long-context-ab-protocol). All probes below are **instrumented, capped, single-slot diagnostics**. Use [completed answers](host32-baselines.md#post-shutdown-200k-controls) for committed throughput, reasoning and recall. Never run diagnostics alongside each other, Magnitude or a memory stress test.

## Reproduce

Build `.#probe` and `.#trace` separately. Use the existing Wave 3 dense (`d3ac9b7b…`) or sparse (`265d74c5…`) plugin and the same server `b12977-1579b02`. Export `MODEL`, `PLE` and `GGML_BACKEND_PATH` as in the [host controls](../host32.md). The driver verifies the plugin mapping. Raw logs contain prompt IDs; keep them under ignored `build/` along with the binaries.

```bash
nix build .#probe --builders '' -o build/w4-probe
nix build .#trace --builders '' -o build/w4-trace
snapshot=$(mktemp -d)
git archive 00209ff | tar -xf - -C "$snapshot"
run() {
    python3 -Bu engines/qwen4/bench/long_decode.py --out "$1" --repo-dir "$snapshot" --host-layout build/layout.json \
        --quote-chat-markers --seed 43 --tokens "$2" --target-tokens 200000 \
        --chars-per-token 3.155368652422251 --timeout 7200 -- \
        --long -c "$3" --n-cpu-moe "$4" --moe-cache-mib "$5" -b 512 -ub 512 --fit-target 768
}
```

### Indexer scores and pool selection

Use a fresh directory for each plugin. With `GGML_BACKEND_PATH` set for each arm:

```bash
out=build/w4/dense  # then build/w4/sparse
LD_PRELOAD="$PWD/build/w4-probe/lib/probe.so" RAM_PROBE_LOGITS="$PWD/$out/logits.bin" \
    RAM_PROBE_POOLS="$PWD/$out/pools.bin" RAM_POOL_ROW=3848 run "$out" 6000 212992 40 1536
python3 -B engines/qwen4/bench/pool_report.py build/w4/dense build/w4/sparse
```

The [probe](../../engines/qwen4/bench/http_probe.cpp) splits the submitted graph immediately after each `indexer_top_k` in a three-row window. It reads scores and IDs on that backend before the mask can reuse the allocations. Synchronization and graph slicing may affect execution. A row is a zero-based draw: row `i > 0` consumes sampled ID `i−1` at `prompt_n + i − 1`. Each binary record contains four little-endian int32 fields (row, position, layer, score count), FP32 scores, then 512 int32 pool IDs. The count for this contiguous sequence is the number of complete four-cell pools plus one, rounded up to 64. Invisible pools may score `−∞`.

The [auditor](../../engines/qwen4/bench/pool_report.py) checks ten layers per row, complete records, valid unique IDs and no omitted score above the lowest selected score. A cutoff is ambiguous only when **more pools tie than are kept**. Different output order alone does not change membership. Compare scores and sets only on the same rendered IDs, batch boundaries, scheduled MoE routes and generated history. Compare logits through the first differing draw, never after it.

Short control: `--target-tokens 9100 --chars-per-token 3.8 --seed 42 --tokens 128`, no quoting, 16,384 positions, 0 + 3,900 MiB, `RAM_POOL_ROW=64` and `--row 64`. The sparse capture returned 30 valid 2,560-score records, each with a single pool at the cutoff. All 128 logit rows together hashed to `47b6026f…`, the [original reference](decode.md#long-context-ab-protocol).

**[200K result](../../results/wave4-pools.jsonl).** The first launch could budget only 1,908 MiB for experts, so use 1,536 MiB for both plugins (7,098 MiB projected), retaining the 768 MiB desktop reserve. Dense then sparse reproduced all 6,000 FP32 rows (`c235fa65…`). Passing `--history build/w3-{diverge,recheck}/{dense,sparse}` verified the same request, rendered IDs, scheduled routes and sampled IDs (`98e70e50…`) as all four [original 2,048 MiB runs](decode.md#long-context-repeatability). The original anomalous FP32 binary is gone; the aggregate hash and row-difference summary survive.

All 30 pairs had bit-identical **51,072-score vectors** and equal selected sets. The unordered ID arrays differed in all 30. Exactly one cutoff was ambiguous: **row 3,848, position 204,223, layer 39**. After 511 strictly higher scores, pools 15,351 and 31,823 both scored 10.268805503845215. Both runs chose 31,823. This is the final full-attention layer. The pinned graph uses the selected IDs to construct the mask (`src/models/qwen4exp.cpp:882–899`); the one-row CUDA path requests unsorted, non-guaranteed determinism (`ggml/src/ggml-cuda/top-k.cu:51–73`).

To replay **only** the captured score vector on either GPU plugin, use the [checker](../../engines/qwen4/bench/topk_ties.cpp) with a second argument. Omit it for the original synthetic tests:

```bash
nix develop -c g++ -std=c++20 -O2 engines/qwen4/bench/topk_ties.cpp -lggml -lggml-base -o build/w4-topk
build/w4-topk "$GGML_BACKEND_PATH" build/w4/dense/pools.bin
```

**[Actual-score GPU replay](../../results/wave4-replay.jsonl).** With the identical dense capture as input, the dense plugin picked 15,351 / 31,823 **79 / 177** times, sparse **85 / 171**. All 512 launches returned 511 strictly higher winners and one of the two tied pools. Both plugins can change membership for this real vector. These standalone counts do not estimate live server frequencies.

To test the downstream effect separately, add `RAM_POOL_PICK=15351` to the pool run. This diagnostic-only intervention requires exactly two equal scores for one remaining place at the target row's layer 39. It logs the original choice, writes one ID before the mask, reads back the effective selection and saves it to `pools.bin`. Use `31823` as the write-back control. Check `intervention`, all scores, changed membership, sample histories and the **whole** logit hash. Never count these as spontaneous changes.

**[Row 3,848 intervention](../../results/wave4-intervention.jsonl).** With VRAM available again, reverse order at the original 0 + 2,048 MiB, 212,992 positions (7,605 MiB projected). Add `RAM_PROBE_BULK=1` to both. The sparse control wrote 31,823 back unchanged; dense replaced 31,823 with 15,351. All 30 score vectors still matched; this was the only changed set. Both consumed the same input tokens through the window. The first difference was row 3,848, all 248,320 logits, max absolute change **0.12300705909729004**. Row 3,849 matched again.

`python3 -B engines/qwen4/bench/pool_report.py CONTROL ALTERNATE --substitute` hashes the whole left binary twice, once untouched and once replacing only the designated row from matched history on the right. **The offline substitution recovered the exact archived anomalous hash `f1165ec1…` from the normal `c235fa65…` control.** This establishes that the other legal pool choice is sufficient to reproduce the old FP32 discrepancy. No original pool capture exists to prove what that run selected. A subsequent sparse run targeting a different window (no override) **naturally** reproduced `f1165ec1…` with the same 6,000 sampled IDs. The anomaly is not dense-specific.

The **live** alternate binary hashed to `6369ed32…`, not the substituted hash. After 1,865 more identical rows, logits differed again from row 5,714 through 5,770, where sampling diverged (5,770 common IDs). Stop the comparison there. Both reasoning prefixes match earlier uninstrumented trajectories: all 18,629 control characters match cold and warm-repeat sparse, and all 18,504 alternate characters match warm sparse and dense-last. The split at character 18,105 predates the intervention; the layer-39 swap does not establish the cause of that later branch.

### A second tie changes the sampled path

**[Row 5,714, layer 11](../../results/wave4-branch.jsonl)**, sparse 0 + 2,048 MiB. The only ambiguous boundary across rows 5,713–5,715 was at position 206,089: pools 21,045 and 41,020 both scored **11.060210227966309**. The natural capture (09) and intervention (12) selected 21,045 before the hook. Changing it to 41,020 left the 51,584 scores unchanged at layer 11. At layer 15 the scores changed and two pools differed. The next row still differed from layer 15 onward. In [standalone replay](../../results/wave4-replay.jsonl), sparse selected 41,020 once in 256 launches, dense zero times in 256.

**[Cross-check](../../results/wave4-cross.jsonl)** via `engines/qwen4/bench/long_logits.py` on the four 6,000-draw sessions:

| Pair | Common sampled IDs | Differing FP32 rows on common histories (inclusive) |
|---|---:|---|
| 07 sparse layer-39 write-back vs 12 sparse layer-11 swap | 5,770 | 5,714–5,770 |
| 09 natural sparse vs 08 dense layer-39 swap | 5,770 | 5,714–5,770 |
| 08 vs 12, alternate path | 6,000 | 3,848 and 5,983–5,999 |
| 07 vs 09, original path | 6,000 | 3,848 |

The first pair matches through row 5,713; row 5,714 then differs in all 248,320 logits (max absolute change 0.3954122). **The layer-11 swap is sufficient to reproduce the earlier sampled branch.** The [57-row FP32 hashes](../../results/wave4-draw.jsonl) match within each path, as do all 6,000 sampled IDs. At row 5,770 the top-20 set is identical, but the two sampled candidates trade ranks seven and eight. Both paths sample rank seven. No original capture proves which pool was used by the uninstrumented server. The later difference at 5,983 has no pool capture and remains unattributed; it did not change any sampled IDs before the cap.

To repeat, use `RAM_POOL_ROW=5714` for both sparse runs, adding `RAM_POOL_LAYER=11 RAM_POOL_PICK=41020` only for the intervention. Compare with `engines/qwen4/bench/pool_report.py LEFT RIGHT --row 5714`. For GPU replay pass `LEFT/pools.bin 5714 11` after the plugin. The two normal histories can recur on either side of an A/B. Treat exact ties as a repeatability control, not permission to ignore unrelated mismatches or to change the production tie rule.

### Placement

For the placement comparison use only `LD_PRELOAD=…/probe.so` and `RAM_PROBE_LOGITS=…/logits.bin`. `python3 -B engines/qwen4/bench/long_logits.py --placement LEFT RIGHT` requires the same plugin, projected MiB, request, prompt IDs and batch boundaries, and reports each arm's actual route patterns on the common history. Without this flag, different routes are an error. `L` is an expert-cache projection, `C` a CPU projection and `G` another GPU projection. These are scheduled nodes, not cache hits. In particular, [layer 39 of a bulk batch without outputs](decode.md#prefill-width-sweep) has no FFN output rows.

**[Same sparse plugin, 7,742 MiB projected](../../results/wave4-placement.jsonl)**: `run LEFT 128 221184 40 2048` then `run RIGHT 128 221184 37 1095`, offload minimum and lookup maximum both 32. All 248,320 first logits differed (max absolute change 6.11886); all six matched-history rows differed. The first five sampled IDs matched. The two 128-draw reasoning prefixes (402 / 454 characters) each exactly matched the start of the corresponding [completed dynamic / mixed answer](host32-baselines.md#post-shutdown-200k-controls), sharing only 23 characters across placements.

The route differences start **before** generation. The first 13 positions scheduled 15 vs 13 CPU projections, including a change at layer 37. The last four prompt positions used cache lookups on all 40 layers in the dynamic arm; the smaller mixed cache scheduled layers **1, 2, 12, 26 and 35** on CPU. The one-token steps used GPU projections in both arms. A 512-token bulk batch alone would miss this. The differing schedule prevents treating the two placements as a repeatability pair.

**Threshold control.** Reverse order, setting `GGML_OP_OFFLOAD_MIN_BATCH=4` for both, leaving `RAM_CACHE_MAX_BATCH=32`. The four-position tail now scheduled only GPU projections. **All 128 samples and all FP32 rows matched across placements** (`c6ec9bd3…`). This changes other eligible operations too, including the initial 13 positions, so it does not isolate a single layer. Both arms produced the same new 381-character reasoning prefix, different from either default. Keep the threshold experimental: this is evidence for route sensitivity, not quality or throughput equivalence.

### Phase profiles

```bash
LD_PRELOAD="$PWD/build/w4-trace/lib/trace.so" RAM_CUPTI_API=1 RAM_CUPTI_EARLY=1 \
    RAM_CUPTI_PREFILL=4096,49152,98304,147456,196000 run build/w4/profile 128 221184 40 2048
python3 -B engines/qwen4/bench/phase_report.py build/w4/profile --positions 4096 49152 98304 147456 196000
```

Each position selects the next two contiguous 512-token batches. [The trace](../../engines/qwen4/bench/http_trace.hpp) drains prior work before starting CUPTI, records host return from the second `llama_process`, and includes the final drain in elapsed time. The 64-step decode window starts after sample 64 and ends after sample 128. All windows use CUPTI timestamps; process CPU time sums threads and can exceed elapsed time.

[Partition wall time](../../engines/qwen4/bench/phase_report.py) into kernel union, H2D outside kernels, other recorded device work outside both, CUDA runtime calls outside recorded device work, and the remaining uncovered time. The last category can include CPU work, scheduling, tracing and unobserved activity. It is not a measurement of CPU compute. Individual API durations overlap device activity and sometimes each other. Router waits and kernel-name totals are **overlays**, not additional costs. Reject clipped device spans, incomplete kernel totals or inconsistent waits. Prefill samples at selected depths are not an integral over the full prompt.

`kernel_groups` sums the named flash attention and combine launches, lightning indexer or direct pooled score launches, and radix/CUB selection plus top-k mask launches. It excludes surrounding gathers, projection, quantization and normalization. Use each sum as an upper bound on time removable by eliminating just those kernels, holding everything else fixed.

**Counter scopes matter.** At 512 tokens the pinned `src/llama-moe-cache.cpp` lookup path is bypassed (`max_batch=32`; see [the patch](../../engines/qwen4/src/moe.patch)). The server's `uploads` counter covers fills through that path, not bulk weight movement. In the first profile the entire 128-draw request reported 15.27 GB of fills, yet CUPTI observed **81.47 GB of H2D** in just five prefill windows. H2D includes all transfers in that direction. The earlier 886.63 GB figure for the completed warm answer is not total PCIe traffic or a measure of prefill bandwidth.

The scheduler copies host weights last, before dispatching a split (`ggml-backend.cpp:2304–2329`). For a leading `MUL_MAT_ID`, `llama_context::sched_copy_experts` reads the IDs, synchronizes, collects the union of used experts, copies resident spans on-device and uploads missing ranges plus up to 512 bytes of padding per run (`llama-context.cpp:3184–3272`). Large batches **read** the cache without filling it (`llama-moe-cache.cpp:830–863`). An optimization confined to `ram_stage` misses these uploads.

**[Bulk byte check](../../results/wave4-intervention.jsonl)** in the separate numerical runs: count asynchronous GPU sets to `*.ffn_*_exps.weight` during batches wider than 32. Both runs recorded **3,207,166,554,624 bytes in 2,693,193 calls** across 392 batches (200,359 positions, excluding the 13 and four). This is repeated movement of weights, not storage reads or unique model size. The corresponding five windows accounted for 81.122 GB vs 81.468 GB total H2D in each profile (99.58%). Same prompt, batches and cache, but different context reservation and separate processes, so this is a cross-check, not per-copy correlation. At the historical [24.45 GB/s pinned microbenchmark rate](benchmarks.md) that many bytes would take **131 s** of link service alone. This estimate assumes the same bytes and bandwidth; real sources are pageable and host costs matter.

### Measured phase breakdown · 22 December 2026

**[Two serial sparse profiles](../../results/wave4-trace.jsonl)**, fresh servers, Linux cache retained, 0 + 2,048 MiB, 7,742 MiB projected. Both matched the first 128 sampled IDs of the numerical control (`97ac4c49…`). Request reads were **4.517 / 4.294 GB**, major faults **1,633 / 0**. Neither is the fully warm 13 MB timing baseline. Both had identical H2D byte counts at every sampled depth. No clipped device spans or kernel/H2D overlap. The final prefill drains took 7–10 µs per window.

| Instrumented window, ms | Wall | Kernel | H2D | Other device | Runtime outside device | Uncovered |
|---|---:|---:|---:|---:|---:|---:|
| Prefill 1, mean per 1,024 tokens | 1,981.16 | 374.18 | 971.57 | 17.63 | 536.93 | 80.85 |
| Prefill 2, mean per 1,024 tokens | 1,947.06 | 373.73 | 961.92 | 17.62 | 491.55 | 102.24 |
| Decode 1, per step | 21.302 | 7.461 | 5.625 | 0.109 | 6.706 | 1.400 |
| Decode 2, per step | 21.184 | 7.485 | 5.806 | 0.108 | 6.453 | 1.333 |

- **Prefill:** H2D occupied 49.0–49.4% of the window. `cudaMemcpyAsync` calls outside any recorded device work occupied another 24.7–26.5%. This includes host-side work and waiting, not just PCIe service. Mean process CPU time was 2.07 / 2.02 CPU-seconds per window. Stream synchronization occupied 337 / 338 ms, but only 6.8 / 6.3 ms fell outside recorded GPU work. In profile 1 from position 4,109 to 196,109, attention grew from 11.3 to 29.7 ms, scoring from 1.4 to 62.5 ms and selection/mask from 1.8 to 29.4 ms. The three groups together averaged about 3.6% of sampled wall time.
- **Decode:** 111.31 MB H2D per step, including 110.15 MB of probe-counted expert fills. `cudaMemcpyAsync` outside recorded GPU work took 4.95 / 4.87 ms and graph launch outside it 1.11 / 1.11 ms. The 40 pre-router waits per step took 6.84 / 6.75 ms, of which 6.37 / 6.39 ms coincided with same-stream kernels. Only 0.45 / 0.34 ms was uncovered on that stream. Subtracting all synchronization time from wall time would double count most of those kernels. Attention, scoring and selection together cost about 1.49 ms per step.

### Conditional ceilings and priority

These are **estimates for the measured windows**, holding all other intervals fixed. Removing fraction `f` gives at most `1/(1−f)` speedup in that model. They are not predictions of uninstrumented throughput.

| Hypothetical change | Prefill | Decode |
|---|---:|---:|
| Eliminate just the named attention, scoring and selection kernels | 1.04× | 1.08× |
| Halve H2D time alone | 1.32–1.33× | 1.15–1.16× |
| Eliminate all H2D time alone | 1.96–1.98× | 1.36–1.38× |
| Eliminate all GPU kernel time alone | 1.23–1.24× | 1.54–1.55× |

The warm goals require 1.46× prefill and 1.21× decode. At the sampled proportions even halving transfer time alone falls short of both. Prioritize reclaimable expert capacity and **fewer bytes and copy calls per evaluated token**; for prefill, test larger microbatches against scratch growth, actual unique expert spans and precision. For decode, test capacity against fill bytes and router dependencies. Recheck with uninstrumented matched answers before claiming any gain. The profiles supply no evidence for changing sampling, skipping reasoning or making sparse attention the default.
