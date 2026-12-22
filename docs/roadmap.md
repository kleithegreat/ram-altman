# Inference decisions and next experiments

Prioritize [persistent local serving](serving.md) for chat and agents on the i5-11400 / RTX 3080 10 GB / [32 GB host](host32.md). Optimize time to a correct, complete answer across real turns. Measure committed target tokens, including thinking, alongside end-to-end time, time to first token and p95/p99 gaps. A shorter sampled trajectory is not an engine speedup. Keep a plain reference and reject changes that silently trade away reasoning, routing, precision or the requested sampling distribution.

## Resume here

**Next: Wave 6 — prefill.** Prefill still took 338 of 511 seconds in [matched 200K answers](wave5.md#complete-200k-answers). Start with fixed placement and the [Wave 4 copy profile](wave4.md#phase-profiles): measure bulk expert bytes per prompt token and actual scratch demand across feasible microbatch widths. Hold model, Q8_0 context, desktop reserve and sampling fixed. Check batch boundaries, recall, reasoning and total time before considering a wider default.

**[Wave 5 results](wave5.md#complete-200k-answers).** Releasing 875 MiB of scratch and lending 768 MiB to an evictable FIFO reduced decode H2D 27.28% with renewal after KV growth. On identical 12,387-token answers, plain → experiment **66.46 → 71.72 committed tok/s (+7.92%)**, mean HTTP **524.05 → 510.97 s**. The matched subset ran B/B/A/A. [Capped A/B/B/A](wave5.md#200k-capped-timing) gained 8.29%; separate diagnostics matched 1,024 FP32 rows at 200K and across a 16K growth boundary. Keep the fixed-boundary hooks benchmark-only; use the plain sparse server for production controls.

**[Wave 4 results](wave4.md).** Two actual top-512 ties explain distinct forms of variability: one alternate pool reproduced the archived row-3,848 hash, another at row 5,714 [reproduced the sampled branch](wave4.md#a-second-tie-changes-the-sampled-path) 56 draws later. Offload minimum four restored 128-row agreement across placements but changed the baseline. Keep defaults. Two [200K profiles](wave4.md#conditional-ceilings-and-priority) found no kernel/H2D overlap. H2D occupied 49% of sampled prefill time, with a further 25–27% in `cudaMemcpyAsync` outside device work. Bulk expert transfers totaled **3.21 TB** per 200K prompt.

**Host changed · 21 December 2026.** [32 GB DDR4-3200, mixed kits, provisionally stable](host32.md). Check `magnitude-serve.service` as well as worker CPU use: it overlapped early measurements. Do not overlap benchmarks with memory stress tests. The earlier numerical discrepancies occurred on the original Corsair-only host.

**[Post-shutdown 200K baseline](host32.md#post-shutdown-200k-controls).** Sparse 0 + 2,048 MiB, 221,184 Q8_0 positions: matched cold → warm answers **62.16 → 62.20 committed tok/s**, HTTP **577.48 → 549.11 s**, request reads **15.116 → 0.013 GB**. The dense-last repeat read 3.45 GB; no 237.70 GB recurrence. The separate first 1,024 draw diagnostic measured 16.04 / 21.89 / 25.10 ms p50/p95/p99 gaps. [Short F16](host32.md#short-placement-and-transfer-protocol): 0 + 3,400 MiB beat 6 + 1,504 MiB 93.55 vs 75.47 tok/s; no convincing prewarming or async gain. Keep demand paging, direct uploads and the constrained-host fallback. Both [FP32 controls](host32.md#numerical-and-short-controls) matched the original hashes.

**[Q4_K_S](host32.md#cold-200k-quant-comparison)** passed the short checks and 3/3 long recall, but took 709.90 vs 577.48 s cold at 200K and read 15.92 GB after first output. Keep IQ3_XXS. A warm Q4 retry was VRAM-blocked before inference.

**Historical 16 GB DDR4-3600 controls:**

**21 December 2026 · [Wave 3 short decode](decode.md#wave-3-matcher-coverage) reached 105.01 committed tok/s.** `server-fused2 --decode` includes the updated SM86 matchers (`6e7ecbb`). At **0 + 4,400 MiB**, Wave 2 (`75033ca`, plugin `6afdf8df…`) → Wave 3 (`d3ac9b7b…`) improved warm short decode **100.61 → 105.01 tok/s (+4.37%)** across eight fresh sessions, warm HTTP time **24.12 → 23.28 s**, launches **1,286 → 1,142/step**, standalone `quantize_q8_1` **41 → 1/step** and kernel union **6.318 → 6.093 ms/step**. Keep the Wave 2 plugin in a separate output for A/B. [Earlier measurements](decode.md#dynamic-only-v2-results-21-december-2026) including 104.23 warm short and 82.75 on the 50K coding task were on Wave 2.

**Baseline.** One IQ3_XXS slot (`97be0ad8…`), lazy Q8_0 PLE (`537fac73…`), embedded Jinja (`32f281fe…`), 65,536 F16 positions, high effort, temperature 1, top-k 20, top-p .95, min-p 0, no speculation. No prompt reuse, OS cache retained. Wave 2 and Wave 3 matched all **512 FP32 server logit rows byte-for-byte** (`5d659a98…`) and all 32 capped short token sequences. Automatic Wave 3 `server-fused2 --decode` selected `static=0, cache=4,605 MiB` (8,345 MiB projected) and passed six live API checks.

**[200K completed answers](decode.md#completed-200k-answers).** With 13 markers quoted, 200,376 uncached repository tokens, 221,184 Q8_0 positions and 0 + 2,048 MiB experts, `server-fused2 --long` → `server-sparse --long` reached **33.78 → 66.25 committed tok/s** and **728 → 535 s HTTP** for identical 12,387-token responses. Reverse order: sparse repeated the answer at **67.53 tok/s**; dense generated a longer summary at **36.04 tok/s** with 237.70 GB of reads. All four stopped naturally with 3/3 labeled codes. The unquoted prompt failed visible recall. Keep sparse opt-in.

From the repo root on the measurement host, with the GPU idle:

```sh
git status -sb
mkdir -p build
nix build .#server-fused2 --builders '' -o build/server-fused2
nix build .#server-sparse --builders '' -o build/server-sparse
build/server-fused2/bin/ram-server --plan --decode
```

Check for `decode placement` and `static=0` in the plan and actual logs. If the planner reports [memory fallback](serving.md#single-agent-decode), check `grep MemAvailable /proc/meminfo` (minimum 12,800 MiB), cgroup limits and free VRAM. Benchmark scripts start their own servers; stop any manually launched server first.

### Waves 4 to 8

The matched warm 200K answer spent 350 of 549 seconds in prefill (64%). Its server read only 13 MB from storage and reported 886.63 GB of expert cache fills. That counter [excludes bulk uploads](wave4.md#phase-profiles).

4. **Correctness and profiling.** Localize [200K variability](decode.md#long-context-repeatability) on matched histories around zero-based logit row 3,848. Capture real pool scores, cutoff ties, selected membership and downstream logits. Separate route changes from nondeterminism. Profile prefill and decode with CUPTI on the quiet 32 GB host. Account for kernel, transfer, synchronization and host time without double counting. Estimate ceilings from the measured critical path; confirm gains without instrumentation.
5. **Reclaim VRAM.** Measure peak scratch by phase, trim unused workspace, then test incremental KV allocation. Lend unused capacity to evictable experts only with guaranteed reclamation before growth. Compare retention and eviction policies using real routing traces at equal context, total VRAM and desktop reserve. Preserve the constrained-memory fallback.
6. **Accelerate prefill.** Profile sparse attention and indexing separately from expert scheduling. Sweep larger and adaptive microbatches and CPU/GPU splits. Overlap transfers only with genuinely independent work. Recheck precision, reasoning, recall and total answer time across batch boundaries.
7. **Adaptive speculation.** Compare updated Dec-7 ISTA MTP and upstream `858a5fe` DFlash2 with adaptive depth and plain fallback. Verify sampling, rollback, EOG, cancellation and tool boundaries at equal total VRAM. Count only committed target tokens.
8. **Persistent serving.** Test prefix reuse after edits, interruptions and reconnects, validated session restoration and branching, including save/load costs. Reduce cached follow-up latency and establish a 300K real code/tool transcript with room to complete an answer.

**Code map.** [Launcher](../tools/serve) → [planner and embedded server](../src/server.cpp) → [lookup and upload hooks](../src/moe.patch) → [staging, readahead and async MoE](../src/staging.cpp) → [SM86 fusion v2 kernels](../kernels/fused2-kernels.cuh). [The flake](../flake.nix) builds the overrides and exposes `LLAMA_SRC` inside `nix develop`.

**Last checks:** `nix flake check`, 65 Python tests, [repaired synthetic checker](decode.md#synthetic-parity) matching 8,660,800 bytes across three builds, paired logits, full CUPTI profiles, short sessions and six live API checks. The Q8_0 trace confirmed both sparse kernels and 128 matching logit rows. Flake checks alone do not run CUDA.

## Optimization order

Keep **ISTA IQ3_XXS, Q8_0 PLE and plain high-effort decoding** as the primary serving configuration. XL cost more time and storage reads on the [paired HTTP workload](serving.md#quant-comparison); one solved math problem per quant is insufficient evidence of a quality gain. Use the 65,536 F16 profile for the baseline and the 262,144 Q8_0 profile for capacity. Report precision and batch boundaries: even enabling recurrent checkpoints can change greedy output.

1. **Persistent memory management.** Use the [agent benchmark](agent.md) to measure fresh and warm turns separately. Budget VRAM after model, KV/index, recurrent state, scratch and desktop reserve; trade static suffix layers against flexible expert cache at equal total allocation. Track host file pages, anonymous RSS, swap, major faults and physical reads. Compare overlapping and disjoint host/GPU residency before adding a second host cache.
2. **Prefix reuse.** The [50K tool return](agent.md#repository-results) evaluated 490 positions. Next test older edits, interruptions and reconnects. Compare recent and widely spaced checkpoints, then session persistence with model, template, KV type and prompt validation. Recheck restored answers against full prefill; include time and bytes spent saving state.
3. **Long contexts.** Replace repetitive recall with repository and tool transcripts, retrieval at multiple depths and follow-up generation. Profile sparse attention and the indexer separately. Investigate incremental KV allocation and lending unused space to evictable experts with guaranteed reclamation before context growth. Compare mixed precision against F16 on identical prefixes. The current planner reserves the full requested context at startup.
4. **Asynchronous expert loading.** Run hits while missing experts travel from storage through RAM to GPU. Use bounded queues, separate streams and events protecting slot reuse. Measure useful overlap, router readbacks and uninstrumented wall time, and preserve reduction order. Compare against direct uploads and adaptive hints; [pinned copies alone](tuning.md#pinned-staging) did not demonstrate overlap.
5. **Speculation.** Resolve [verification and batch sensitivity](tuning.md#correctness-64-coding-prefixes) before integrating DFlash2 or updated MTP into the server. Test teacher-forced near ties, sampling, rollback, EOG, tool boundaries and cancellation. Compare adaptive depth including fallback and switching overhead against plain with equal total VRAM. Count only committed target tokens.
6. **CUDA kernels.** Profile resident routes before specializing another kernel. IQ3_S led the [SM86 kernel ranking](tuning.md#kernel-ranking-on-sm86) but was under 4% of instrumented wall time during paging. Prioritize measured stalls; check logits and end-to-end gains independently.

### Engineering targets

These are goals on this desktop, not forecasts. The table preserves the [post-shutdown baseline](host32.md#post-shutdown-200k-controls). Use the [latest matched plain controls](wave5.md#complete-200k-answers) and a matched 12,387-token answer for new comparisons. Short and long rates count committed tokens. Rebaseline the historical cached-turn latency on 32 GB.

| Metric | Baseline | Next | Stretch |
|---|---:|---:|---:|
| Warm short decode, 3,400 MiB | 93.55 tok/s | 110 | 130+ |
| Warm 200K decode, 2,048 MiB | 62.20 tok/s | 75 | 100+ |
| Warm 200K prefill | 349.91 s | 240 s | 150 s |
| Warm 200K HTTP through stop | 549.11 s | 405 s | 275 s |
| [Cached first output](agent.md#placement-comparison), 37 evaluated after 4,400 reused | 486–729 ms on 16 GB | <200 ms | <100 ms |

Also target <2 s from launch through `/props` without shifting delay into the first response, and 300K+ useful context on real code and tools (the historical 300,076-token test used repetitive filler).

Report first visible content separately from reasoning, p95/p99 stream gaps (p95 goal <25 ms), prompt and generation duration, complete-answer time and failures. Repeat configurations in reversed order with matched requests, cache policy and output budgets. Compare common generated prefixes and label divergent paths. Admit a new default only after repeatable gains across tasks with adequate desktop headroom and unchanged correctness.

## Decisions so far

| Decision | Evidence and remaining uncertainty |
|---|---|
| Keep the pinned llama.cpp graph and SM86 plugin as a reference. | The 11,548 MiB routed pool alone exceeds VRAM. [CUPTI traces](tuning.md#activity-tracing) showed no kernel/H2D overlap in the sampled windows. |
| Map the original files and gather lazy Q8_0 PLE rows. The server always demand-pages; `qwen` uses `--demand` to opt in. | [Runner startup](experiments.md#1-first-touch): lower process wall time with identical outputs in the four-run test. Some I/O moved into prefill. |
| Use the 10/6/3/0 suffix search by default; offer dynamic-only placement for single-agent decode. | [Placement comparison](decode.md): larger cache reduced recorded fills from 153.0 to 64.5 GiB per four-request process. Static layers still help imports and [under host memory pressure](tuning.md#memory-limited-host). |
| Keep Rocket Lake IQ3_S VNNI opt-in. | [CPU checks](benchmarks.md#cpu-kernel): revised reduction matched the tested logits. It helps only when CPU experts run. Revisit if concurrent CPU misses beat uploading weights. |
| Use target sampling with recurrent rollback for MTP and DFlash2. | [Long runs](experiments.md#5-longer-answers-with-natural-stopping): depth 3 gained 14.4% on two requests at equal **expert cache**. The plain decoder can spend the draft VRAM on more experts. Batched logits differ; a suffix test and two good answers cannot establish quality parity. |

## Other workstreams

The [multi-slot server](parallel.md) supports two or four separate histories, including cancellation with an active peer. Two short streams delivered 83 combined tok/s and four delivered 86. [Two independent 230K histories](parallel.md#independent-long-histories) passed synthetic recall with Q4_0 KV. Next let each agent choose its own files, searches and tests on a multi-file change. Compare Q4_0 and Q8_0 on matched histories where both fit, then test deeper independent exploration. Measure correct edits, reasoning, tool replay and time through passing tests. [One prefill for both slots](parallel.md#load-a-common-repository-once) is optional when the initial context happens to match. For [staggered requests](parallel.md#staggered-requests), deferring a large import protects the active stream but delays the importer.

The [50K code and routing tests](agent.md#short-turns-and-sustained-code) split the 33-position follow-up into 2 + 27 + 4. Earlier CUDA offload helped the middle batch; sustained coding decode stayed near 68 committed tok/s with automatic placement. Keep the thresholds experimental. The [repair benchmark](repair.md) found large savings on one recurring validation bug, but forcing a single replacement for multiple failures hit the output limit. Next test a different coding task with independent failure modes and real edit-tool arguments. Compare time to a checked result, raw format, older rewinds and actual batch widths around 8, 16 and 32. Then repeat on larger real histories with the long profile. Keep lifecycle and routing outside inference.

On the measurement host use the [agent report check](agent.md#reproduce-and-check), `python3 bench/audit_server.py` for [HTTP evidence](serving.md#hardware-results) and `python3 bench/audit.py` for [runner controls](tuning.md#checking-the-original-run-records).

## Additional controls and research

- Compare multiple seeds and unfamiliar coding, math and prose tasks against Magnitude plain and auto with matching prompts and sampling. Magnitude IDs remain unverified. Check actual draft selection and distinguish client and server timing.
- Replay verification batches under 16 and 32 GB budgets. Compare per-layer admission, bypass for transient experts, selective readahead, miss cost per byte and CPU misses in parallel with uploads. The [first predictor](benchmarks.md#routing-simulation) failed to save enough traffic. Separate random PLE reads from bulk expert I/O. Label simulations; use read-only storage probes.
- Keep [NemoChonk Nano](research.md#nemochonk-nano) exploratory. Verify MXFP4 math, actual placement, feature taps and rollback on a newer graph before a full run.
