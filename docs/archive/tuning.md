# Draft depth, expert placement and GPU activity

These are single-request controls. For current work see the [serving roadmap](../roadmap.md#optimization-order) and [HTTP measurements](../serving.md#hardware-results).

Measurements on the same i5-11400, RTX 3080 (620.85.02, 320 W, `gpu_unlock` targets `all`), 16 GB NixOS host as the [earlier tests](experiments.md). ISTA `97be0ad8`, lazy Q8_0 PLE, native Jinja with `--merge-effort`, high reasoning, temperature 1, top-k 20, top-p .95, min-p 0, repetition 1 and no presence or frequency penalties. Demand paging, 8,192 context, F16 KV, six threads, 256 batch/ubatch, stock CPU dispatch and no CPU miss share. DFlash2 is the [prepared Magnitude BF16 model](experiments.md#3-native-mtp-and-dflash2) `6205f4e2`. The target sampler decides every committed token.

## Depth screen

Spend the drafter's approximate VRAM cost on 1,050 MiB more expert cache for plain. Keep the last ten routed layers on the GPU. This compares configurations on one device, not byte-identical total allocations. Each row is a fresh process, without priming or dropping OS caches. One request per configuration, 768 output tokens, 767 timed gaps. These are short throughput screens; none reached EOG.

```sh
python3 bench/paired.py build/depth-code --prompt bench/prompts/code.txt --seed 42 --tokens 768 \
  --cache 1650 --plain-cache 2700 --demand --dflash2 build/prepared.gguf plain dflash2:1 dflash2:3 dflash2:5
python3 bench/paired.py build/depth-prose --prompt bench/prompts/prose.txt --seed 73 --tokens 768 \
  --cache 1650 --plain-cache 2700 --demand --dflash2 build/prepared.gguf dflash2:5 dflash2:3 dflash2:1 plain
```

[Code](../../results/depth-code.jsonl) and [prose](../../results/depth-prose.jsonl) in run order. Wall includes initialization and exit. Upload is GGML's expert counter divided by committed tokens; the prefill batches exceed eight rows. Reads use `/proc/self/io` during decode.

| Prompt | Plan | Committed tok/s | Wall s | p95 gap ms | Upload MiB/token | Reads GB |
|---|---|---:|---:|---:|---:|---:|
| Code | Plain | 71.49 | 17.43 | 22.5 | 18.1 | 1.22 |
| Code | Depth 1 | 78.72 | 13.11 | 26.7 | 44.4 | 0.40 |
| Code | Depth 3 | 71.84 | 17.11 | 44.0 | 55.3 | 1.63 |
| Code | Depth 5 | 65.87 | 15.92 | 52.6 | 67.1 | 1.40 |
| Prose | Depth 5 | 50.77 | 20.81 | 56.1 | 78.5 | 1.97 |
| Prose | Depth 3 | 62.03 | 16.27 | 39.7 | 69.7 | 0.88 |
| Prose | Depth 1 | 73.35 | 17.51 | 27.1 | 46.4 | 0.41 |
| Prose | Plain | 74.27 | 12.52 | 21.7 | 20.2 | 1.10 |

`matched_prefix[k]` counts rounds with exactly k accepted tokens, including the final short block. At depth 5 only 48/261 code rounds and 17/370 prose rounds earned all five. Over all depths the host spent 2.28–2.55 ms per round proposing and trimming draft state (`propose_s / rounds`). From there through the first target draw (`verify_first_draw_s / rounds`), code cost 19.46, 34.31 and 41.46 ms at depths 1, 3 and 5. This includes block construction, verification, draft catch-up, stalls and sampling; it is not GPU kernel time. The extra matches often failed to repay that cost.

The coding depth-1 run also read much less from storage. Seed and prompt change together across tasks; changing depth changes the sampled IDs. Repeat before assigning a speedup to depth alone.

## Moving the static boundary

Use [GGUF projection sizes](../../engines/qwen4/bench/replay.py) for the final N routed layers, summing gate, up and down for all 256 experts. The suffix costs 3,156 MiB at N=10, 1,892 MiB at N=6 and zero at N=0. Subtract those amounts from 5,856 MiB (plain) or 4,806 MiB (draft) for the requested dynamic cache. GGML rounds actual allocations by compatible bank groups. A larger cache can reduce uploads, but more dynamically managed layers need router readback and can increase the host working set.

```sh
python3 bench/paired.py build/place-6 --prompt bench/prompts/code.txt --seed 42 --tokens 768 \
  --gpu-expert-layers 6 --cache 2914 --plain-cache 3964 --demand \
  --dflash2 build/prepared.gguf dflash2:3 dflash2:1 plain
python3 bench/paired.py build/place-0 --prompt bench/prompts/code.txt --seed 42 --tokens 768 \
  --gpu-expert-layers 0 --cache 4806 --plain-cache 5856 --demand \
  --dflash2 build/prepared.gguf plain dflash2:1 dflash2:3
```

The [six-layer](../../results/place-6.jsonl) and [cache-only](../../results/place-0.jsonl) runs matched **all 768 generated IDs** of the ten-layer code run within each plan. Here “cache-only” still keeps dense weights and shared experts on GPU. The table shows how expert residency affected the same token paths.

| Plan | Static layers | Committed tok/s | Wall s | p95 gap ms | Upload MiB/token | Decode reads GB | Peak RSS GiB |
|---|---:|---:|---:|---:|---:|---:|---:|
| Plain | 10 | 71.49 | 17.43 | 22.5 | 18.1 | 1.22 | 7.65 |
| Plain | 6 | 83.63 | 11.34 | 15.6 | 14.0 | 0.48 | 9.33 |
| Plain | 0 | 91.18 | 10.04 | 14.1 | 13.0 | 0.08 | 11.25 |
| Depth 1 | 10 | 78.72 | 13.11 | 26.7 | 44.4 | 0.40 | 8.60 |
| Depth 1 | 6 | 75.93 | 14.43 | 30.3 | 27.2 | 1.10 | 9.12 |
| Depth 1 | 0 | 88.76 | 11.13 | 25.8 | 21.0 | 0.68 | 11.64 |
| Depth 3 | 10 | 71.84 | 17.11 | 44.0 | 55.3 | 1.63 | 8.38 |
| Depth 3 | 6 | 74.66 | 15.08 | 44.6 | 34.6 | 1.83 | 9.66 |
| Depth 3 | 0 | 99.94 | 10.25 | 30.5 | 26.1 | 0.61 | 11.60 |

Moving the static budget into the cache more than halved uploads at depths 1 and 3. Plain cache-only still finished the process slightly sooner than depth 3. Peak process RSS includes mapped files and is not a whole-system memory budget. The cache-only runs came last on this prompt; OS cache carryover could favor them.

### Complete prose answers, reverse placement order

Run cache-only first on [the letter prompt](../../bench/prompts/prose.txt) with a new seed. All [four processes](../../results/letter.jsonl) reached native EOG after one `</think>`. Both pairs matched every output ID across placements. Both letters cover repair costs, fairness, a household example and measurable six-month trials. Both are wordy for a short letter, with speculative cost figures. This is a manual task check, not a quality ranking.

| Plan | Static layers | Generated / answer | Committed tok/s | Wall s | p95 gap ms | Upload MiB/token |
|---|---:|---:|---:|---:|---:|---:|
| Depth 3 | 0 | 1,503 / 756 | 77.64 | 22.63 | 31.4 | 21.3 |
| Plain | 0 | 1,448 / 774 | 89.47 | 17.97 | 14.6 | 9.9 |
| Plain | 10 | 1,448 / 774 | 88.52 | 19.28 | 13.8 | 19.4 |
| Depth 3 | 10 | 1,503 / 756 | 68.57 | 25.77 | 35.2 | 66.0 |

Plain won on this task. The cache-only advantage within plain was small, even though uploaded MiB/token nearly halved. Depth 3 gained 13.2% from cache-only placement despite reading 1.44 GB during decode versus 0.63 GB with ten fixed layers.

```sh
python3 bench/paired.py build/letter-0 --prompt bench/prompts/prose.txt --seed 101 --tokens 6144 \
  --gpu-expert-layers 0 --cache 4806 --plain-cache 5856 --demand --save-text \
  --dflash2 build/prepared.gguf dflash2:3 plain
python3 bench/paired.py build/letter-10 --prompt bench/prompts/prose.txt --seed 101 --tokens 6144 \
  --gpu-expert-layers 10 --cache 1650 --plain-cache 2700 --demand --save-text \
  --dflash2 build/prepared.gguf plain dflash2:3
```

## Activity tracing

`nix build .#profile -o build/profile` compiles a separate runner with CUDA 13.5 CUPTI activity collection. The default runner and the SM86 plugin do not link to the profiler. Use the profile build only for short diagnostics: it keeps individual activity spans in host memory until summarization. The `cupti` object in `--stats` reports:

- `window_ns`: after synchronized prompt evaluation through the end of generation, before flushing the trace. Includes the first draw, unlike the committed gap timer.
- `kernel`, `h2d`, `d2h`, `other_copy`: counts, bytes and union duration per activity class. An operation crossing the measurement boundary contributes its full bytes and clipped duration.
- `busy_ns`: union of recorded kernel and copy spans across streams. `kernel_h2d_ns` is the intersection of kernel and H2D spans. Summing class times can double-count. A gap in recorded activity is not proof of a particular stall: CPU work, paging, synchronization, untraced GPU operations and tracing overhead can all contribute.
- `top_kernels` (new traces): twelve kernel specializations with the greatest summed duration inside the decode window. Each entry includes the demangled name, call count and clipped nanoseconds. Divide by `kernel_sum_ns` for a share of **summed** kernel time. Simultaneous calls count separately here, unlike `kernel.ns`.

The [pinned cache](https://github.com/ggml-org/llama.cpp/blob/v1.1.1/src/llama-moe-cache.cpp#L905-L968) reads selected IDs and synchronizes before planning each dynamic layer. It uploads contiguous runs of misses and then the slot map. The [CUDA path](https://github.com/ggml-org/llama.cpp/blob/v1.1.1/ggml/src/ggml-cuda/ggml-cuda.cu#L2978-L2994) uses the backend stream for both directions. An asynchronous API alone does not establish concurrent execution.

```sh
nix build .#profile -o build/profile
python3 bench/paired.py build/cupti-code --profile --prompt bench/prompts/code.txt --tokens 128 \
  --cache 1650 --plain-cache 2700 --demand --dflash2 build/prepared.gguf plain dflash2:3
```

[Instrumented, first 128 code tokens](../../results/cupti-code.jsonl), ten static layers. Both runs matched the first 128 IDs of their respective uninstrumented runs. Percentages are shares of the profiled window; throughput with instrumentation is excluded from the performance comparison.

| Plan | Kernels | H2D | D2H | No kernel or copy | Kernel ∩ H2D | H2D GB/s during copies |
|---|---:|---:|---:|---:|---:|---:|
| Plain | 56.2% | 11.2% | 0.5% | 32.1% | 0 ns | 20.86 |
| Depth 3 | 37.1% | 21.2% | 0.5% | 40.8% | 0 ns | 21.00 |

H2D exceeded GGML's reported expert upload bytes by just under 6 MiB per run. At ~21 GB/s while copying, bandwidth is already close to the [24.45 GB/s pinned reference](benchmarks.md#gpu-and-nvme). Reducing transferred bytes and the gaps surrounding each copy is more promising than optimizing peak copy speed.

### Kernel ranking on SM86

```sh
python3 bench/paired.py build/kernel-rank --profile --prompt bench/prompts/code.txt --tokens 128 \
  --gpu-expert-layers 0 --cache 3500 --plain-cache 4550 --demand \
  --dflash2 build/prepared.gguf plain dflash2:3
```

[128-token traces](../../results/kernel-rank.jsonl) on the active desktop, fresh processes with no explicit OS cache control or CPU miss share. Same prompt and sampling as the code sweep. Both matched the respective earlier ID prefixes. Aggregate kernel times were 1,136 ms plain and 689 ms depth 3; these are diagnostic runs, with 1.51 and 1.28 GB of decode reads and zero measured kernel/H2D overlap.

| Plan | Largest specialization | Calls | Total ms | Share of kernel sum | Next two shares |
|---|---|---:|---:|---:|---|
| Plain | IQ3_S `mul_mat_vec_q` | 8,382 | 166.7 | 14.68% | Q6_K 7.89%, Q5_K 7.27% |
| Depth 3 | IQ3_S `mul_mat_vec_q_moe` | 3,102 | 105.8 | 15.36% | Q8_0 11.92%, Q6_K 9.05% |

The two leading kernels are different implementations. The plain one accounts for only 3.82% of the instrumented wall window, the depth-3 one for 2.73%. Repeat with resident weights before committing to a rewrite. Classifying a template by `ggml_type` identifies the format, not the contributing tensor names.

### Where were the gaps?

```sh
RAM_CUPTI_API=1 python3 bench/paired.py build/cupti-api --profile --prompt bench/prompts/code.txt \
  --tokens 128 --gpu-expert-layers 0 --cache 4806 --plain-cache 5856 --demand \
  --dflash2 build/prepared.gguf plain dflash2:3
```

The [cache-only traces](../../results/cupti-api.jsonl) additionally record CUDA runtime calls. For each API class, `gap_ns` counts time inside those calls with no recorded kernel or copy running. The denominator below is **only that uncovered device time** (`window_ns - busy_ns`). API classes can overlap across threads. Both plans again showed zero kernel/H2D overlap and matched their uninstrumented ID prefixes.

| Plan | `cudaMemcpyAsync` calls | Gap share in that API | In graph launch | In stream sync |
|---|---:|---:|---:|---:|
| Plain | 26,348 | 71.0% | 16.6% | 3.5% |
| Depth 3 | 21,185 | 67.8% | 15.8% | 1.8% |

This includes both copy directions and non-expert buffers. API tracing is intrusive; the gap shares are leads, not expected speedups. The high call counts and pageable sources make a small reusable pinned staging pool worth testing. Compare uninstrumented process time and p95 gaps against direct uploads, first on resident routes, then on unseen prompts. Charge the extra host copy, page faults and locked memory to the experiment. Check identical output IDs and transfer bytes before considering overlap across streams.

## Pinned staging

The runner links a patched copy of the pinned cache source and interposes `llama_moe_cache::impl::copy` via libllama's PLT. With `RAM_STAGING_MIB=N`, [`engines/qwen4/src/staging.cpp`](../../engines/qwen4/src/staging.cpp) copies each cache expert and scale upload into one N MiB `CUDA_Host` buffer, then issues `ggml_backend_tensor_set_async` from that buffer. The ring is reset just before the cache's ids readback, whose synchronize waits for earlier uploads. A full ring waits on the backend (`wraps`). Without the variable, uploads stay direct and pageable. The `staging` object in `--stats` reports allocated MiB, uploaded bytes, copy calls, wraps and host memcpy time for the whole process and for decode. `bench/paired.py` accepts `plan@N`.

**Audit correction:** The original runs below recorded the requested buffer type. GGML can fall back to pageable CPU memory on a failed or disabled pinned allocation. With `GGML_CUDA_NO_PINNED=1` the old runner still printed `64 MiB pinned via CUDA_Host`. The runner now checks the returned buffer type and fails on fallback; without any cache uploads it reports zero allocated MiB. Historical traces are consistent with pinning but cannot certify it.

The corrected build rejected the disabled-pinning control. A 1 MiB ring forced 2,682 decode wraps on 32 plain code tokens and kept the original IDs. On a busier desktop the pre-change `075837a`, `7a75483` and fixed direct paths all reproduced the 768 plain code IDs at 5,856 MiB. The following 64 MiB run failed at `cudaGraphInstantiate` (out of device memory). Initial free VRAM in this series varied from 8,429 to 9,139 MiB versus 9,424–9,436 MiB in the original staging experiments. This incomplete series cannot establish timing parity.

All runs below are cache-only (zero static routed layers), plain 5,856 MiB or DFlash2 depth 3 at 4,806 MiB, 8K context, the sampling above, one process at a time. Within each plan, every run produced the same output IDs, uploaded the same bytes and made the same number of copy calls. Plain code and letter IDs match `place-0` and `letter`. 64 MiB never wrapped during decode. Peak RSS rose by about 60 MiB. One discarded plain code process warmed the OS cache before the code sweeps; other caches were not controlled.

```sh
python3 bench/paired.py build/stage-code-plain --prompt bench/prompts/code.txt --seed 42 --tokens 768 \
  --gpu-expert-layers 0 --cache 4806 --plain-cache 5856 --demand plain plain@64 plain@64 plain plain plain@64
python3 bench/paired.py build/stage-code-d3 --prompt bench/prompts/code.txt --seed 42 --tokens 768 \
  --gpu-expert-layers 0 --cache 4806 --plain-cache 5856 --demand --dflash2 build/prepared.gguf \
  dflash2:3 dflash2:3@64 dflash2:3@64 dflash2:3 dflash2:3 dflash2:3@64
python3 bench/paired.py build/stage-letter --prompt bench/prompts/prose.txt --seed 101 --tokens 6144 \
  --gpu-expert-layers 0 --cache 4806 --plain-cache 5856 --demand --dflash2 build/prepared.gguf \
  plain@64 plain plain plain@64 dflash2:3@64 dflash2:3 dflash2:3 dflash2:3@64
python3 bench/paired.py build/stage-math --prompt bench/prompts/math.txt --seed 211 --tokens 1024 \
  --gpu-expert-layers 0 --cache 4806 --plain-cache 5856 --demand --save-text plain plain@64 plain@64 plain
python3 bench/paired.py build/stage-sql --prompt bench/prompts/sql.txt --seed 223 --tokens 1024 \
  --gpu-expert-layers 0 --cache 4806 --plain-cache 5856 --demand --save-text plain@64 plain plain plain@64
```

Committed tok/s in order within each path, with decode storage reads in GB in parentheses. [Math](../../bench/prompts/math.txt) and [SQL](../../bench/prompts/sql.txt) were new prompts; their first runs had more reads, without deliberate cache eviction. Math reached EOG with the correct 7/22, checked by the complement. Letters reached EOG; SQL and code stopped at the token limit.

| Workload | Plan | Direct | Staged 64 MiB | Host memcpy s, staged |
|---|---|---|---|---:|
| [Code, 768](../../results/stage-code-plain.jsonl) | Plain | 92.15 (0.10), 94.55 (0), 94.50 (0) | 90.93 (0.10), 93.47 (0), 93.47 (0) | 0.80–1.03 |
| [Code, 768](../../results/stage-code-d3.jsonl) | Depth 3 | 94.84 (0.84), 118.27 (0), 118.76 (0) | 104.98 (0.12), 112.05 (0.04), 107.24 (0.06) | 1.58–1.97 |
| [Letter, EOG](../../results/stage-letter.jsonl) | Plain | 93.83 (0.10), 97.01 (0.01) | 84.00 (1.00), 93.38 (0.14) | 1.37–2.45 |
| [Letter, EOG](../../results/stage-letter.jsonl) | Depth 3 | 88.41 (0.75), 91.07 (0.58) | 80.68 (1.07), 92.09 (0.22) | 2.50–3.75 |
| [Math, EOG](../../results/stage-math.jsonl) | Plain | 83.80 (0.57), 93.66 (0) | 82.99 (0.50), 92.05 (0.01) | 1.18–2.17 |
| [SQL, 1024](../../results/stage-sql.jsonl) | Plain | 94.12 (0), 94.41 (0) | 80.44 (0.78), 92.92 (0) | 1.11–2.26 |

In the low-read subset (at most 0.06 GB **after rounding** to two decimals), staging was slower on plain code, math and SQL by 1–2%. Code depth 3 had zero decode reads direct versus 42.2 and 62.1 MB staged; the staged runs were 5–10% slower (p95 26.2–27.4 ms versus 24.5–24.7 ms). The 29.7 ms p95 belongs to the 118 MB run. No letter pair met this filter. In warm runs the extra memcpy ran at about 13 GB/s. The differences in reads confound the cost of staging. Across **all three** depth-3 code runs per path, mean committed tok/s was 110.62 direct versus 108.09 staged. An initial smoke pair outside the sweep had the opposite ordering (63.85 direct vs 66.53 staged, 3.10 vs 2.95 GB read). These are small samples with uncontrolled page residency.

**Traces.** Same CUPTI build and API tracing as above, 128 code tokens. All runs matched the first 128 IDs of the uninstrumented runs. The staged depth-3 trace in the first pass read 0.49 GB during decode, so the depth-3 pair was repeated. The table uses the plain pair and the last direct/staged depth-3 pair (rows 1, 2, 6 and 7 of the [traces](../../results/stage-cupti.jsonl), respectively 32.6, 3.1, 21.8 and 0 MB decode reads). Row 5 was another low-read staged depth-3 trace: 1,679 ms window, 353 ms H2D.

```sh
RAM_CUPTI_API=1 python3 bench/paired.py build/stage-cupti --profile --prompt bench/prompts/code.txt --tokens 128 \
  --gpu-expert-layers 0 --cache 4806 --plain-cache 5856 --demand --dflash2 build/prepared.gguf \
  plain plain@64 dflash2:3 dflash2:3@64
RAM_CUPTI_API=1 python3 bench/paired.py build/stage-cupti-d3 --profile --prompt bench/prompts/code.txt --tokens 128 \
  --gpu-expert-layers 0 --cache 4806 --plain-cache 5856 --demand --dflash2 build/prepared.gguf \
  dflash2:3@64 dflash2:3 dflash2:3@64
```

| Plan | Path | Window ms | No kernel or copy ms | In `cudaMemcpyAsync` ms | Host memcpy ms | H2D ms | H2D GB/s during copies |
|---|---|---:|---:|---:|---:|---:|---:|
| Plain | Direct | 2,151 | 770 | 539 | – | 263 | 21.33 |
| Plain | Staged | 2,109 | 677 | 101 | 442 | 310 | 18.09 |
| Depth 3 | Direct | 1,548 | 544 | 567 | – | 303 | 21.03 |
| Depth 3 | Staged | 1,556 | 509 | 75 | 494 | 345 | 18.46 |

`cudaMemcpyAsync` duration fell by 438–492 ms, close to the measured host memcpy time. This is consistent with moving a host copy out of the driver. Runtime totals include both directions and non-expert transfers and can overlap device work; they do not isolate driver overhead. Device H2D time rose by 14–18%, with the same bytes and record count. One possible cause is DMA competing with the next piece's memcpy for host memory bandwidth; this is untested. Kernel/H2D overlap stayed at zero.

### Hardware replay with checked pinning

After the CUDA graph failure above, repeat with 1,306 MiB less expert cache on both paths. Same host, model, PLE, template, sampling and context as at the top of this page; one fresh process per path, no priming or deliberate page eviction. The desktop was active. These are functional checks under different memory conditions.

```sh
python3 bench/paired.py build/audit-gpu --tokens 768 --prompt bench/prompts/code.txt --demand \
  --gpu-expert-layers 0 --cache 3500 --plain-cache 4550 --dflash2 build/prepared.gguf \
  plain plain@64 dflash2:3@64 dflash2:3
RAM_CUPTI_API=1 python3 bench/paired.py build/audit-profile --profile --tokens 128 \
  --prompt bench/prompts/code.txt --demand --gpu-expert-layers 0 --cache 3500 --plain-cache 4550 \
  --dflash2 build/prepared.gguf plain plain@64 dflash2:3@64 dflash2:3
```

| [768 code tokens](../../results/audit-gpu.jsonl) | Committed tok/s | Wall s | Decode reads GB | p95 / p99 ms |
|---|---:|---:|---:|---:|
| Plain direct | 51.11 | 17.16 | 2.98 | 37.2 / 82.9 |
| Plain pinned | 52.06 | 18.84 | 2.79 | 40.1 / 76.4 |
| Depth 3 pinned | 50.84 | 23.35 | 3.68 | 67.6 / 150.6 |
| Depth 3 direct | 56.33 | 22.61 | 3.39 | 59.6 / 109.6 |

All IDs matched the original code runs within plan. Plain uploaded 15,822,970,880 bytes in 41,049 decode calls on either path; depth 3 uploaded 35,731,488,768 in 93,603. The [four CUPTI runs](../../results/audit-profile.jsonl) also preserved the 128-ID prefixes, with zero measured kernel/H2D overlap. H2D duration went from 275 to 324 ms on plain and 422 to 454 ms on depth 3. The mixed decode ranking, unequal reads and single observation per path do not establish a general speed penalty for staging.

## Memory-limited host

To simulate a host with less free memory, run each condition inside one user systemd scope with `MemoryMax` and `MemorySwapMax=0`. This constrains memory charged to the process tree, not total physical host RAM. Page cache stays charged to the cgroup that first read it, so [`bench/evict.py`](../../bench/evict.py) requests eviction of clean, unmapped pages of the model and PLE files with `posix_fadvise(DONTNEED)` (read-only; `fincore` then reported 0 B resident for the **main shard only**). [`bench/budget.sh`](../../engines/qwen4/bench/archive/budget.sh) discards one warm-up per placement, then runs cache-only (zero static layers, 5,856 MiB) and ten fixed layers (2,700 MiB) in ABBA order. All runs are plain, direct uploads, 8K context and the sampling above. Each limited scope reached its limit (`memory.peak` equals `memory.max`) without OOM kills; the unlimited scope peaked at 13.4 GiB. Every run matched the plain IDs of the earlier code and letter runs; letters reached EOG.

```sh
M=$(ls ~/.magnitude/models/hub/models--ISTA-DASLab--Qwen4-35B-A3B-GSQ-RCO-GGUF/snapshots/*/*IQ3_XXS-00001*.gguf)
P=$(ls ~/.magnitude/models/hub/models--ISTA-DASLab--Qwen4-35B-A3B-GSQ-RCO-GGUF/snapshots/*/ngram/*.gguf)
for B in infinity 10G 8G; do
  python3 bench/evict.py "$M" "$P"
  systemd-run --user --scope -p MemoryMax=$B -p MemorySwapMax=0 bench/budget.sh build/budget-$B bench/prompts/code.txt 42 768
done
python3 bench/evict.py "$M" "$P"
systemd-run --user --scope -p MemoryMax=10G -p MemorySwapMax=0 bench/budget.sh build/budget-letter-10G bench/prompts/prose.txt 101 6144
```

Two processes per cell, in run order. Reads are `/proc/self/io` GB: initialization plus prompt, then decode.

| Workload | `MemoryMax` | Static layers | Committed tok/s | Wall s | p95 / p99 gap ms | Reads before / during decode |
|---|---|---:|---|---|---|---|
| [Code, 768](../../results/budget-code.jsonl) | Unlimited | 0 | 95.17, 94.82 | 9.56, 9.58 | 13.4–13.6 / 19.4–19.6 | 0 / 0 |
| | | 10 | 92.89, 92.69 | 10.04, 10.06 | 13.1 / 17.4–17.9 | 0.08–0.10 / 0 |
| | 10 GiB | 0 | 57.04, 57.86 | 17.55, 18.76 | 37.3–38.5 / 72.3–74.3 | 3.71–5.07 / 4.05–4.14 |
| | | 10 | 67.95, 66.49 | 18.05, 17.79 | 26.7–27.6 / 46.9–51.5 | 5.32–5.87 / 2.53–2.63 |
| | 8 GiB | 0 | 45.12, 46.08 | 24.03, 22.00 | 52.8–54.7 / 82.2–103.2 | 4.97–7.17 / 6.82–7.65 |
| | | 10 | 61.90, 59.52 | 20.66, 20.49 | 31.8–34.2 / 54.0–57.2 | 8.24–8.80 / 3.16–3.31 |
| [Letter, EOG](../../results/budget-letter.jsonl) | 10 GiB | 0 | 65.47, 65.54 | 27.79, 27.20 | 29.2–29.5 / 63.6–63.7 | 5.09–5.64 / 5.09–5.21 |
| | | 10 | 74.84, 70.96 | 26.16, 26.84 | 21.6–25.3 / 33.8–43.4 | 5.82–6.48 / 2.65–3.45 |

Without a limit, cache-only led by about 2% in committed throughput and 0.5 s in wall time. At 10 GiB the ten-layer split committed 15–19% more tokens per second on code and 8–14% more on the letter, with lower tail gaps. Wall time was about equal on 768 code tokens and 0.4–1.6 s shorter on the complete letter. At 8 GiB it led by 29–37% in code throughput and 1.3–3.5 s in wall time. The ten-layer split moves reads into initialization (its static suffix is uploaded once). Mean decode reads fell by 37% on code at 10 GiB, 55% at 8 GiB and 41% on the letter at 10 GiB. Single scopes, two processes per cell, unlocked clocks.

## Expert readahead

`--expert-readahead` (suffix `+read` in `bench/paired.py`) asks Linux for the mapped weight pages of all GPU misses **after** the router IDs are known and **before** the first upload for that layer. [The cache hook](../../engines/qwen4/src/moe.patch) groups consecutive source experts, even when their destination slots differ. [`MADV_WILLNEED`](../../engines/qwen4/src/staging.cpp) allows outstanding storage reads while the CPU and CUDA process earlier weights. This does not schedule CUDA kernels concurrently with their inputs. The weights, routing, eviction policy, upload order and slot-map barrier stay identical. Large batches bypassing the cache do not get hints.

`expert_readahead.decode_bytes` counts requested tensor bytes before page rounding, including resident pages. Compare against actual `read_bytes.decode` and `decode_major_faults`; neither is a direct measure of overlap. `expert_readahead.decode_s` includes time spent inside the hints, which can block under pressure. A warm process may pay for thousands of unnecessary system calls.

[`bench/pressure.sh`](../../engines/qwen4/bench/archive/pressure.sh) requests eviction of the two read-only files once, runs the entire sequence of fresh processes in a swap-disabled systemd scope and saves its cgroup counters. The first process conditions the file cache; it stays visible in the results. [`bench/pairs_report.py`](../../engines/qwen4/bench/archive/pairs_report.py) checks matching prompts, output IDs, placement and generation settings before tabulating one or more such directories. It does not authenticate model files or enforce equal OS cache residency.

```sh
bench/pressure.sh 8G build/read-code --prompt bench/prompts/code.txt --seed 42 --tokens 768 \
  --gpu-expert-layers 10 --cache 1550 --demand plain plain plain+read plain+read plain
bench/pressure.sh 8G build/read-math --prompt bench/prompts/math.txt --seed 211 --tokens 1024 \
  --gpu-expert-layers 10 --cache 1550 --demand plain plain+read plain plain plain+read
```

On the active desktop, reserve more VRAM headroom than in the earlier placement sweep: ten static layers and 1,550 MiB requested cache, direct pageable uploads, plain target, 8K context and the same high-effort sampling as above. Each scope starts with one unscored plain process, then two observations per path in opposite orders across prompts. TTFT in the runner excludes initialization. Wall time includes it and process exit.

| Workload | Hints | Mean committed tok/s | Wall s | Mean p95 / p99 gap ms | Decode reads GB | Decode major faults |
|---|---|---:|---:|---:|---:|---:|
| [Code, 768](../../results/read-code.jsonl) | Off | 54.98 | 22.41 | 30.7 / 51.6 | 2.57 | 5,688 |
| Code | On | 60.25 | 21.55 | 25.5 / 40.3 | 2.15 | 3,447 |
| [Math, 1,018](../../results/read-math.jsonl) | Off | 54.15 | 28.29 | 28.6 / 41.2 | 2.99 | 8,066 |
| Math | On | 58.51 | 26.58 | 25.2 / 32.0 | 2.43 | 4,428 |

All runs matched the earlier plain IDs and upload counts within workload. Code gained 9.6% in mean decode throughput but only 3.8% in wall time, with a 0.35 s higher mean post-init TTFT. Math gained 8.1% in throughput and saved 1.70 s through EOG, retaining the checked 7/22 answer. Hints cost 0.45 s on code and 0.62 s on math. Each 8 GiB scope hit its limit without OOM kills. Different reads, cache carryover, unlocked clocks and only two observations per condition limit attribution.

```sh
python3 bench/paired.py build/read-logits --prompt bench/prompts/code.txt --tokens 64 --demand \
  --gpu-expert-layers 10 --cache 1550 --force build/depth-code/0.json plain plain+read
cmp build/read-logits/0.bin build/read-logits/1.bin
python3 bench/paired.py build/read-warm --prompt bench/prompts/code.txt --tokens 384 --demand \
  --gpu-expert-layers 10 --cache 1550 warm+read warm warm warm+read
```

Both forced dumps matched the original `97c8e8f9…` plain hash across 15,892,480 logits. In the [same-process repeats](../../results/read-warm.jsonl), each process generated once before resetting the sequence and sampler and repeating the prompt. No explicit memory limit or page eviction. All repeated IDs matched. With less than 4 MB of decode reads per run, hints averaged **73.20 vs 75.60 tok/s** without, and p99 was 20.3 vs 18.6 ms. The 45,903 hint calls took 68–74 ms in total per measured decode. Process wall time here includes the variable first generation.

### DFlash2 under storage pressure

```sh
bench/pressure.sh 8G build/read-d3 --prompt bench/prompts/code.txt --seed 42 --tokens 384 \
  --gpu-expert-layers 0 --cache 3500 --demand --dflash2 build/prepared.gguf \
  dflash2:3 dflash2:3+read dflash2:3 dflash2:3 dflash2:3+read
```

In a separate [depth-3 screen](../../results/read-d3.jsonl), use zero static layers and a 3,500 MiB cache. After the conditioning request, mean committed throughput rose from 29.03 to 37.06 tok/s (+27.6%), wall time fell from 22.11 to 19.33 s and mean p99 fell from 223.1 to 184.9 ms. Decode reads fell from 7.08 to 5.33 GB. These are still severe stalls. The configuration, token budget and sampled path differ from the plain tests. This is not a speedup over plain decoding.

All five runs matched each other: 384 committed IDs, 231 accepted out of 452 proposals, and 18,954,092,544 bytes uploaded during decode. Relative to the earlier 768-token depth-3 trajectory, IDs at zero-based indices 382 and 383 differed. The runner shortens the last speculative block to leave space for a correction or bonus within the requested limit. A different batch width can change logits even on an identical prefix; compare equal limits when checking optimizations.

[Output-limit control](../../results/read-d3-boundary.json): running pre-readahead `7e8ad93` on this same 3,500 MiB placement reproduced every 384-token ID, including the two differences. Changing only its cap to 387 produced the first 387 IDs of the 768-token reference. This sensitivity predates the I/O changes. It warrants testing fixed verification widths near the limit and checking how many proposals are actually consumed.

### Adaptive readahead

`--expert-readahead-auto` (`+auto` in the paired harness) starts without hints. After every 16 committed decode gaps, the runner checks the increase in `/proc/self/io` `read_bytes`. At least 4 MiB switches hints on; at most 512 KiB switches them off. These initial thresholds separate the page-resident and heavily faulting cases above, not a fitted optimum. The counter includes non-expert I/O such as PLE reads; the policy cannot attribute reads to particular tensors. It never changes placement, routing, sampling or draft depth. Hinting only starts during measured generation, not prefill or priming. The stats report policy selection, switches and actual hint calls and bytes.

```sh
bench/pressure.sh 8G build/read-letter --prompt bench/prompts/prose.txt --seed 101 --tokens 6144 \
  --gpu-expert-layers 10 --cache 1550 --demand plain plain plain+auto plain+auto plain
python3 bench/paired.py build/auto-warm --prompt bench/prompts/code.txt --tokens 384 --seed 42 \
  --gpu-expert-layers 10 --cache 1550 --demand warm warm+auto warm+auto warm
```

On the [8 GiB letter](../../results/read-letter.jsonl), both adaptive runs switched on once and issued hints for 97.4% of uploaded bytes. All five outputs matched the original 1,448 plain IDs through EOG. After the first conditioning run, mean throughput was **59.91 adaptive vs 58.09 direct**, wall time 32.75 vs 33.89 s and p99 32.8 vs 37.8 ms. The individual times overlap. On the [repeated code control](../../results/auto-warm.jsonl), neither adaptive run issued any hints. Mean rates were 72.47 adaptive vs 72.97 direct, within the observed run-to-run spread. These runner controls demonstrate policy selection, not superiority over fixed hints. Adaptive hints are opt-in for `qwen` and the default for [persistent serving](../serving.md#memory-and-placement).

## Checking the original run records

From the repository root, `python3 engines/qwen4/bench/audit.py` checks the eight `stage-*` and `budget-*` result files and `forced-rebuild.json`. It needs the original ignored `build/` directories and a working `result/bin/qwen --render`. It reads the existing evidence without rerunning GPU inference. A different machine can repeat the commands in each section, but cannot recover the original raw logs from Git.

The 51 recorded processes (28 generation, 7 CUPTI, 16 memory-budget) match the local runner JSON and stderr, including all committed token counts, throughput calculated from inter-token gaps, gap percentiles, and output hashes. Code and letter IDs match the earlier controls within each plan, with traces checked as prefixes. The memory rows match the scope files. The original command transcript also contains all 51 throughput/wall-time pairs and hash prefixes. The log lifetimes are consistent with sequential execution. There was no continuous host-idleness record; CPU and GPU availability were sampled. The draft prepared again from `6205f4e2` and the `97be0ad8` tokenizer matched `build/prepared.gguf` byte for byte.

All 768-token code and 1,024-token SQL staging runs stopped before `</think>`. They measure committed thinking tokens, not time to a completed answer. All four math answers and each group of letters closed reasoning and reached EOG. The math result checks independently: 70 favorable triples out of 220, with 35 + 105 + 10 complementary triples.

The six forced dumps match their hashes. An independent float64 calculation from the binary logits reproduced the four top-1 changes, KL and filtered TV summaries, support changes and steps over the TV threshold. The original summary script supplied the run labels and expected rollback counts as constants; the commands and logs corroborate them. The old target-only runner inferred trims from requested length. The runner now counts completed trims and written logit rows, including a scored EOG. Counts alone do not validate restored state.

## Correctness: 64 coding prefixes

Use the first 64 committed IDs from the plain code control as a fixed continuation. Compare the target distribution at each prefix, including the initial one. `--qwen-sampling` estimates the distribution after top-k 20 and top-p .95 at temperature 1. This is an offline double-precision calculation, not a replay of GGML's float rounding, tie breaking or RNG. `support_changed` means at least one ID entered or left the retained set. TV is total variation distance; 0 means identical probabilities.

```sh
python3 bench/paired.py build/force-cache --tokens 64 --prompt bench/prompts/code.txt --demand \
  --gpu-expert-layers 0 --cache 4806 --plain-cache 5856 --force build/depth-code/0.json \
  --dflash2 build/prepared.gguf plain dflash2:1 dflash2:3
python3 engines/qwen4/bench/compare.py --qwen-sampling build/force-cache/0.bin build/force-cache/1.bin
python3 engines/qwen4/bench/compare.py --qwen-sampling build/force-cache/0.bin build/force-cache/2.bin
```

| DFlash2 | Top-1 agrees | Mean KL, raw (nats) | Mean / peak filtered TV | Changed support | Rollbacks |
|---|---:|---:|---:|---:|---:|
| [Depth 1](../../results/forced-code-d1.jsonl) | 63/64 | 0.00611 | 0.0246 / 0.1546 | 9/64 | 4 |
| [Depth 3](../../results/forced-code-d3.jsonl) | 63/64 | 0.00486 | 0.0225 / 0.1559 | 10/64 | 11 |

Unlike the earlier 32 proof prefixes, both depths changed one top prediction. At zero-based draw 32, depth 1 shifted ID 1536 from 53.0% to 47.6% after filtering. At draw 30, depth 3 shifted ID 364 from 55.8% to 49.1%. Both pairs kept the same two candidates at those draws. Sample-and-match protects the target's decision at the computed logits; it does not make the batched target identical to serial decoding. Keep plain as the quality reference.

**Isolation controls.** Changing only plain placement from ten fixed layers to zero left all 15,892,480 logits byte-identical. Then remove the drafter, append dummy IDs to each real target input and always roll back the dummy rows. Replacing ID 17 with 12345 left all retained logits byte-identical at each width, across 63 trims per run. Relative to plain, the one- and three-token probes reproduced **the same two top-1 flips at the same positions** as the corresponding DFlash2 runs. See [hashes and comparison summaries](../../results/forced-code-controls.json). Batched target evaluation with rollback is sufficient to reproduce the flips; this test does not distinguish individual kernels from recurrent replay or exclude other bugs in partially accepted blocks.

```sh
python3 bench/paired.py build/forced-boundary-10 --tokens 64 --prompt bench/prompts/code.txt --demand \
  --gpu-expert-layers 10 --cache 2700 --force build/depth-code/0.json plain
python3 bench/paired.py build/forced-boundary-0 --tokens 64 --prompt bench/prompts/code.txt --demand \
  --gpu-expert-layers 0 --cache 4806 --force build/depth-code/0.json \
  probe:1:17 probe:1:12345 probe:3:17 probe:3:12345
cmp build/force-cache/0.bin build/forced-boundary-10/0.bin
cmp build/forced-boundary-0/0.bin build/forced-boundary-0/1.bin
cmp build/forced-boundary-0/2.bin build/forced-boundary-0/3.bin
for i in 0 2; do
  python3 engines/qwen4/bench/compare.py --qwen-sampling build/force-cache/0.bin "build/forced-boundary-0/$i.bin"
done
```

### One batched step on the plain state

`--probe-rebuild` changes the probe so that no batched state is carried forward. Draw 0 scores the initial prefill. For each later draw, it clears sequence memory and rebuilds the history: the prompt as one batch, then each earlier forced ID except the last as a single-token step. With `--probe-suffix`, it then evaluates the last real ID as row 0 of a width-2 or width-4 probe batch and reads that row. The ordinary probe instead carries each batched row-0 state forward through rollback. The expert cache survives the sequence reset.

```sh
python3 bench/paired.py build/forced-rebuild --tokens 64 --prompt bench/prompts/code.txt --demand \
  --gpu-expert-layers 0 --cache 4806 --plain-cache 5856 --force build/depth-code/0.json \
  plain probe:1:17 probe:3:17 rebuild:1:17 rebuild:1:12345 rebuild:3:17
for i in 1 2 3 5; do
  python3 engines/qwen4/bench/compare.py --qwen-sampling build/forced-rebuild/0.bin "build/forced-rebuild/$i.bin"
done
```

The plain and both ordinary probe dumps were byte-identical to the earlier runs. The original rebuild sweep compared dummy IDs 17 and 12345 only at width 2; those logits were byte-identical ([hashes and summaries](../../results/forced-rebuild.json)).

| Probe width | State before each draw | Top-1 agrees | Mean / max KL, raw (nats) | Mean / peak filtered TV | Changed support | Draws with filtered TV > 0.05 |
|---|---|---:|---:|---:|---:|---:|
| 2 | Carried forward | 63/64 (draw 32) | 0.00609 / 0.0972 | 0.0245 / 0.1546 | 9 | 13 |
| 4 | Carried forward | 63/64 (draw 30) | 0.00490 / 0.0325 | 0.0227 / 0.1559 | 10 | 12 |
| 2 | Rebuilt as plain | 63/64 (draw 53) | 0.00270 / 0.0844 | 0.0118 / 0.2038 | 2 | 3 |
| 4 | Rebuilt as plain | 63/64 (draw 53) | 0.00169 / 0.0546 | 0.0110 / 0.1607 | 5 | 2 |

At draw 53 the rebuilt probes moved ID 606 from 50.6% to 33.6% (width 2) or 36.1% (width 4), and ID 835 became the top choice. The carried-forward probes kept 606 on top there (52.5–52.6%). Rebuilt probes did not flip draws 30 or 32; ID 364 stayed at 52.1–56.4% and ID 1536 at 53.7–54.1%. Carrying batched states forward increased mean KL by 2.26× and 2.90× respectively, and roughly doubled mean filtered TV. Neither side of any flip exceeded 56.5% filtered probability, but the peak filtered TV was **higher** with rebuilds. The results do not establish harmless rounding, eliminate all suffix dependencies or validate partial rollbacks.

### Matched serial rebuild control

The original plain comparison also changed the expert cache (5,856 vs 4,806 MiB) and recurrent replay capacity (`n_rs_seq=0` vs 1 or 3). Use `--probe-rebuild` without `--probe-suffix` (`serial:N`) to rebuild each prefix under the same replay setting as a batched probe, then evaluate its last real token alone. No drafter or rollback is involved in either rebuild mode.

```sh
python3 bench/paired.py build/audit-prefix --tokens 64 --prompt bench/prompts/code.txt --demand \
  --gpu-expert-layers 0 --cache 4806 --force build/depth-code/0.json \
  plain probe:1:17 probe:3:17 serial:1 serial:3 rebuild:1:17 rebuild:3:12345
sha256sum build/audit-prefix/*.bin
```

On the RTX 3080, all seven 64-row dumps matched the [original hashes](../../results/forced-rebuild.json) as follows. Each comparison covered 15,892,480 float32 logits. The teacher IDs, prompt, template, context and demand paging were as above. These were forced target evaluations, without sampling, speculation, staging or deliberate OS cache eviction.

| Dump indices | Mode | Byte-identical original |
|---|---|---|
| 0, 3, 4 | Plain and serial rebuild with 1 or 3 replay slots | Plain, `97c8e8f9…` |
| 1, 2 | Carried probes with dummy 17 | Width 2 `b6970fda…`, width 4 `6d4a3274…` |
| 5, 6 | Rebuilt probes with dummy 17 and 12345 respectively | Width 2 `016a2377…`, width 4 `4d93bd2c…` |

The width-4 rebuild with dummy 12345 matched the original with 17, extending the suffix check. Changing cache size and replay capacity did not change the serial results here. A batched last step was sufficient for the draw-53 flip even without rollback. Equal output logits do not prove every hidden state is equal. Locating the first differing activation, testing partial acceptance and distinguishing numerical effects from a kernel defect remain open.

As an early-stop check, replacing the second teacher ID with EOG 248046 and requesting three draws wrote two rows matching the corresponding dumps. The width-4 carried probe recorded one completed trim, and both serial and width-4 rebuilds recorded zero.
