# Wave 6 · Qwen4 bulk prefill

**Status: measured 22 December 2026.** Equal `-b/-ub 1024` cut warm 200K prefill **339.9 → 206.6 s (1.65×)** at the same 0 + 2,048 MiB experts and 768 MiB reserve. 768 gave 1.33×. Pinned staging did not help. 512 is the **benchmark control**, not a shipped default: `--long` still uses 128/128 and has not been timed here. [Four seeds](#complete-answers) showed no consistent reasoning change; other tasks are untested. Width selection continues in [orchestrator.md](orchestrator.md). Start with plain eager memory: the Wave 5 FIFO first opens *after* prefill.

## Measured results

IQ3_XXS `97be0ad8…`, lazy Q8_0 PLE `537fac73…`, embedded Jinja `32f281fe…`, server `b12977-1579b02`, sparse plugin `265d74c5…`, 221,184 Q8_0 positions, one fresh slot, no prompt reuse, high effort, temperature 1, top-k 20, top-p .95, min-p 0, no speculation, seed 43, 200,376 prompt tokens. Linux file cache warm. Each run waited for a quiet desktop and [sampled outside load](../../bench/idle.py) ([the committed queue](../../engines/qwen4/bench/wave6_queue.sh) replaced an equivalent draft after the timing runs): median CPU at most 0.6% in every 200K run.

### Uninstrumented prefill

[Eight 128-draw runs](../../results/wave6-time.jsonl) in mirrored order: 512, pinned, 768, 1024, then reversed. No reads or major faults.

| `-b = -ub` | Prefill s | vs 512 | Early decode tok/s | Free after startup MiB |
|---|---:|---:|---:|---:|
| 512 | 340.83 / 338.95 | 1× | 56.12 / 56.24 | 1,258 |
| 512, pinned | 344.55 / 344.83 | 0.99× | 56.37 / 56.19 | 1,258 |
| 768 | 254.83 / 254.67 | 1.33× | 56.34 / 56.54 | 1,012–1,022 |
| 1024 | 207.52 / 205.62 | **1.65×** | 54.39 / 54.50 | 760–795 |

1024 was refused at the first plan, 28 MiB short with a busier desktop; heavier browser use later blocked even 512. It needs about 8,966 MiB free by the planner's count, versus 8,725 for 768. Free VRAM fell to 750 MiB during the runs, so opening GPU-heavy applications is a real risk.

### Traffic and parity

[Four probes](../../results/wave6-probe.jsonl). The 512 control reproduced FP32 digest `6e3cccc7…` and the Wave 4 byte and call totals exactly. Pinned matched its 128 rows, IDs, routes and transfers, and staged all 2,693,193 calls (3,457,535 pieces).

| Width | Bulk H2D GB | Calls | MB / bulk token | Scratch reserved / live MiB |
|---|---:|---:|---:|---:|
| 512 | 3,207.17 | 2,693,193 | 16.01 | 939.0 / 693.8 |
| 768 | 2,244.60 (−30.0%) | 1,643,592 | 11.20 | 1,153.4 / 842.9 |
| 1024 | 1,732.81 (−46.0%) | 1,160,673 | 8.65 | 1,394.8 / 992.6 |

The 1024 gain slightly exceeds the 1.59–1.61× joint ceiling [estimated beforehand](#ranked-experiments-and-conditional-ceilings), because kernel time per token also fell. [CUPTI windows](../../results/wave6-trace.jsonl), five depths pooled, µs per prompt token:

| Width | Wall | Kernel | H2D | Copy API outside device | Other |
|---|---:|---:|---:|---:|---:|
| 512 | 1,702.6 | 353.9 | 894.8 | 409.2 | 44.7 |
| 1024 | 1,023.8 | 292.5 | 504.0 | 196.0 | 31.3 |

Kernel/H2D overlap was still zero. H2D ran at 17.8 and 17.1 GB/s. At 1024, transfers are 49% of the wall, the copy API gap 19% and kernels 29%; named attention, scoring and selection kernels total 6.3%. The pinned trace was skipped after its null timing result, so **why** staging failed to help is unmeasured.

### Numerical sensitivity

A new width changes floating-point results. [Shared-history comparisons](../../results/wave6-divergence.jsonl) against 512 (raw distributions, [script](../../engines/qwen4/bench/width_divergence.py)):

| Prompt | Width | Rows | Top-1 agrees | Mean / max KL | Mean / max TV |
|---|---:|---:|---:|---:|---:|
| 9,979 | 576 | 6 | 5 | .023 / .103 | .044 / .217 |
| 9,979 | 768 | 128 | 127 | .0026 / .123 | .007 / .227 |
| 9,979 | 1024 | 128 | 127 | .0030 / .109 | .009 / .214 |
| 200,376 | 768 | 41 | 40 | .012 / .360 | .017 / .129 |
| 200,376 | 1024 | 6 | 5 | .054 / .240 | .053 / .184 |

On the same first six short rows 768 and 1024 averaged .026 and .019, like the small step to 576. This looks like general batch sensitivity, not a fault in one width. It does not show that the widths are equally good.

The [short screens](../../results/wave6-short.jsonl) overlapped a busy browser tab: use their transfers and logits, **not their times** (`timing_valid: false`).

### Complete answers

[Five full runs](../../results/wave6-full.jsonl), 20,480 cap, order 512, 1024, 768, 1024, 512. All stopped naturally, without truncation, with 3/3 labeled codes in order.

| Width | Prefill s | Generated | Committed tok/s | HTTP s | Reasoning / answer chars |
|---|---:|---:|---:|---:|---:|
| 512 | 340.81 | 13,651 | 65.58 | 549.04 | 22,909 / 19,221 |
| 1024 | 205.34 | 8,542 | 65.83 | 335.16 | 8,788 / 19,386 |
| 768 | 254.07 | 7,435 | 65.95 | 366.85 | 9,369 / 14,534 |
| 1024 | 206.04 | 7,744 | 65.64 | 324.08 | 6,322 / 18,905 |
| 512 | 340.38 | 12,387 | 65.99 | 528.16 | 21,966 / 16,927 |

**Do not read the HTTP column as a speedup.** Wide answers are different and shorter. Swapping only the prefill time into the 12,387-token answer (`9bd0696d…`) gives an **estimated** 393 s versus 528 s. Decode speed did not change on full answers. Repeats at one width also diverge, consistent with the [known pool ties](wave4.md#a-second-tie-changes-the-sampled-path).

**Answer review against snapshot `00209ff`.** Every number in the three wide answers and the second 512 answer occurs in the prompt; the first 512 answer has two that do not (`0.204`, `360.9`). This tests presence, not meaning. Reading found:

- One 1024 answer **reversed** a result: it said rebuilt probes had the worse mean KL, but `docs/tuning.md` says carried-forward state did. The other 1024 answer and the second 512 answer stated it correctly. That 512 answer has its own [known error](decode.md#completed-200k-answers).
- Both 512 answers noticed that the snapshot stops inside `kernels/fused2.cuh`. None of the three wide answers did.
- Wide runs reasoned for 6–9K characters versus 22–23K. The two 512 runs share most of their path, so this is not five independent samples.

One prompt and seed cannot separate a width effect from a different sampled path, so [three more seeds](../../results/wave6-seeds.jsonl) repeated 512 → 1024 with different codes. All six stopped naturally with 3/3 labeled codes.

| Seed | Prefill s | Generated | Reasoning chars | Answer chars | HTTP s |
|---|---:|---:|---:|---:|---:|
| 44 | 342.5 → 206.3 | 7,983 → 17,525 | 7,935 → 38,562 | 19,653 → 23,585 | 464.0 → 470.1 |
| 45 | 351.3 → 207.0 | 11,078 → 7,748 | 14,173 → 8,563 | 23,287 → 16,971 | 521.7 → 326.7 |
| 46 | 348.9 → 209.2 | 10,850 → 5,461 | 23,116 → 3,152 | 14,898 → 15,769 | 525.4 → 292.9 |

Reasoning was shorter at 1024 on three of the four seeds and nearly five times longer on seed 44, so there is **no consistent effect, and too little data to rule one out**. The missed cutoff does not separate the widths either: a text search found no such remark in any of these six answers, including the three at 512. Numbers absent from the prompt: `0.156` (seed 45, 1024), `0.057` (seed 46, 512), `10.3` and `91.2` (seed 46, 1024). These six answers were not reviewed claim by claim. The seed 45 and 46 runs at 512 had some outside load (p95 CPU 7–8%), so prefer the [mirrored timings](#uninstrumented-prefill).

This is still one summarization task on one repository. Test other tasks before changing a default.

## Why weights move again

Source references below are relative to `LLAMA_SRC` (`nix eval --raw .#devShells.x86_64-linux.default.LLAMA_SRC`, nixpkgs llama.cpp **1.1.1**, server `b12977-1579b02`). See [the flake](../../flake.nix), [launcher](../../engines/qwen4/serve) and [planner](../../engines/qwen4/src/server.cpp). One slot, mmap, lazy PLE, no repack, flash attention, six CPU threads. `--n-cpu-moe 40` places the **weights** of all target expert layers in host memory; it does not force all arithmetic onto the CPU.

1. **Batch boundaries.** `tools/server/server-context.cpp:3971–3978,4442–4515,4637–4725` fills a logical batch up to `-b`, breaking at user starts and checkpoint offsets `min(b,4+ub)` and `min(b,4)`. A KV retry can halve the effective batch. `src/llama-context.cpp:319–325,2281` caps physical width at `min(b,ub)` here; `src/llama-memory-hybrid-idx.cpp:74–105` uses recurrent `split_equal` with rollback constraints for this generation path. `-b 1024 -ub 512` can still compute two expert unions; raising `-ub` alone above `-b` cannot help. The probe logs `llama_process`, not each inner graph. Require equal widths, one ordered sequence of 40 down projections per call and the [scratch binding checks](wave5.md#graph-scratch). A changed split is a numerical intervention.
2. **Lookup vs bulk.** `src/llama-moe-cache.cpp:381,782–818` requires `0 < n ≤ 32` and enough slots for `min(8n, experts)`; [our patch](../../engines/qwen4/src/moe.patch) can lower that limit. CUDA can claim a supported host-weight op above its threshold (`ggml/src/ggml-backend.cpp:1382–1413`; `ggml/src/ggml-cuda/ggml-cuda.cu:4699–4718`, `MUL_MAT_ID.ne[2] >= 32`). Bulk uses ordinary GPU projections with transient device copies. The final layer has no FFN output rows in a non-output batch: a scheduled `C39` does not mean a whole CPU layer ran.
3. **Dependency and traffic.** `ggml-backend.cpp:2153–2220,2222–2329` handles other inputs first, then host weights, then submits the split. Its prefetch is for earlier results moving to host, not speculative next-layer weights. `src/llama-context.cpp:3167,3184–3272` handles a leading `MUL_MAT_ID` whose weight is the destination. On changed ID tensor/expert count it reads IDs back and synchronizes, unions selected IDs over tokens, reuses that bitmap across matching projections and groups runs. Each layer has gate/up/down tensors. `llama-moe-cache.cpp:830–863` copies hits D2D from contiguous bank slots. Hits fragment host runs. Misses upload directly from mmap; the last span can include up to 512 bytes of MMQ padding, even a padding-only call after a hit. Preserve those bytes. **Bulk reads the cache without filling it**; the next graph needs another copy into reusable scratch. The cache-fill `uploads` counter, lookup trace, `RAM_STAGING_MIB` and `RAM_ASYNC_MOE` cover a different path.
4. **Why “async” stalls.** `ggml_backend_tensor_set_async` dispatches to `ggml-cuda.cu:2978–2985`, `cudaMemcpyAsync(..., cudaMemcpyHostToDevice, cuda_ctx->stream())`. The corresponding compute uses that backend stream. Router completion precedes exact selection; uploads precede consumers; allocator regions can alias between splits. A pageable mmap source can require driver staging, stream waits or queue backpressure before return. [CUPTI accounting](../../engines/qwen4/src/profile.hpp) measures the union of runtime intervals outside **all** recorded device work. It includes other directions and copies. It cannot distinguish staging from driver overhead, page faults or waiting. Zero observed kernel/H2D overlap is consistent with these dependencies. Do not add full API time or stream waits to GPU time.

**Measured cross-checks, not new runs.** [Wave 4 counters](wave4.md#phase-profiles): 3,207,166,554,624 bytes / 2,693,193 calls / 392 batches wider than 32 = 8.182 GB per such batch, 1.191 MB/call, 16.007 MB and 13.442 calls per **bulk** token (200,359), 16.006 MB and 13.441 calls per **prompt** token (200,376). Even 512 bytes on *every* call would be only 0.043% of bytes. These were 212,992-position probes; their corresponding windows covered 99.58% of the separate 221,184-position profiles' H2D bytes. The 886.63 GB in a full matched answer counts cache fills, not this traffic. Neither is disk I/O.

In each [profile](../../results/wave4-trace.jsonl) five windows moved 81.468 GB across 69,888 recorded H2D copies, versus 105,107 `cudaMemcpyAsync` runtime calls. H2D bytes / H2D union time = 16.77 / 16.94 GB/s. [24.45 GB/s](benchmarks.md) was an older pinned microbenchmark (131 s for the same 3.207 TB), not application bandwidth. Only 6–7 ms/window of stream sync lay outside device work, versus about half a second for copy APIs.

## Scratch and sparse attention

`llama-context.cpp:763–897` plans prefill at the physical limit with full memory and bounded outputs, then generation. `server-context.cpp:50–65,1247` and `--server-fit` agree on one output for this slot. `ggml-backend.cpp:1897–2045` incorporates copies, dependencies and backend scratch. The graph arena excludes private CUDA pools. Use the final `--plan` projection and actual reservation; do not budget from live bytes or a smaller prompt's assigned extent.

- [Wave 5](../../results/wave5-scratch.jsonl), 512/512 at 221,184: **938.99 MiB reserved**, 693.81 live peak, 860.58 assigned peak. `node_537` at startup is 440 MiB. That matches the MMA allocation calculation (`ggml-cuda.cu:1309`, `fattn.cu:886–919`, `fattn-common.cuh:84–115`): two Q8_0 banks converted to FP16, `2 × 221184 × 2 KV heads × 256 × 2 B` = 432 MiB, plus `512 × 16 × 256 × 4 B` = 8 MiB output. This is a size match, not an op ID capture. The conversion term depends on context, not query width.
- `src/models/qwen4exp.cpp:780–804,871–902` builds a pooled mask and scores, top-512 pools and full-width selection mask. At full context, F16 selection alone costs **216 → 324 → 432 MiB** for 512 → 768 → 1024; FP32 scores roughly **108 → 162 → 216 MiB**. Lifetimes, reuse, other tensors and holes matter; neither add all maxima nor double the whole arena. [Wave 5 plans](../../results/wave5-full.jsonl) saw 9,103–9,154 MiB free minus 7,742 projected and 768 reserved: only **593–644 MiB** incremental margin then; other days had much less.
- **Bulk already uses sparse MMA at depth.** In both Wave 4 profiles `flash_attn_ext_f16<256,256,8,8,false,false,false,…>` at 4,109 changes to `…,true,…` in all four deeper windows. The seventh argument is `use_sparse` (`fattn-mma-f16.cuh:1836–1846`). `fattn.cu:195–224` requires, among other guards, `K length ≥ max(4096, 2 × 8 × 2051)` = 32,816 here. It still needs the mask and conversions. The [Wave 3 VEC](../../engines/qwen4/kernels/sparse-vec.patch) and [one-query scoring](../../engines/qwen4/kernels/pooled.cuh) changes are not a new bulk path. Named attention, score and selection kernels respectively took **1.16–1.19%, 1.62–1.65%, 0.81–0.82%** of sampled wall. Gathers, conversions and projections are outside these groups.

## Ranked experiments and conditional ceilings

These are the **pre-measurement sensitivity calculations**; see [measured results](#measured-results). Divide summed time by summed wall within each profile. Let `h = .4904/.4940` (H2D, no kernel overlap), `m = .2651/.2467` (copy API outside device). The intervals are disjoint. Removing fraction `f` with everything else fixed gives `1/(1-f)`. Do not sum competing optimizations or extrapolate five depth samples as an integral.

1. **Amortize real transfers.** For a constant union and call count per graph, `r = 1−512/W`. Use `f = h r` or, optimistically, `(h+m) r`. Actual wider unions may grow, holes change, residual batches differ and queue costs need not scale. Measure the two ratios independently. From 338.20 s to 240 s requires removing 29.0%; 768 is marginal even under joint scaling. At 1024 the optimistic model would translate to only about 1.33× HTTP if decode stayed fixed.

   | `-b = -ub` | Full batches after initial 13, then expected residuals incl. last four¹ | H2D only | H2D + copy gap |
   |---:|---|---:|---:|
   | 512 | 390 × 512 + 171 + 508 + 4 | 1× | 1× |
   | 576 | 346 × 576 + 491 + 572 + 4 | 1.06× | 1.09× |
   | 640 | 312 × 640 + 43 + 636 + 4 | 1.11× | 1.17–1.18× |
   | 768 | 259 × 768 + 683 + 764 + 4 | 1.20× | 1.33–1.34× |
   | 1024 | 194 × 1024 + 683 + 1020 + 4 | 1.32–1.33× | 1.59–1.61× |

   ¹ Arithmetic for the frozen checkpoint schedule; verify emitted widths. Plan up to 1024, use 576 if tight. A future wide-early/narrow-late schedule needs an actual depth-bounded reserve and safe replan: shortening late batches alone does not reduce the startup reservation.
2. **Pinned staging at fixed width.** Erasing `m` alone: **1.33–1.36×**. Raising just the sampled H2D rate to 24.45 GB/s: **~1.18×**. [pinned.so](../../engines/qwen4/bench/bulk_stage.cpp) is a separate preload in `.#probe`, for one fresh sequential CUDA slot. Only wide expert-weight sets, never bank fills. [Four 4 MiB chunks](../../engines/qwen4/bench/bulk_stage.hpp), original stream and offsets, event fence before each reuse, final drain/unpin at the narrow tail. Reject CPU fallback from `cudaMallocHost`. CPU memcpy can overlap prior DMA but adds DRAM traffic and splits some calls. A smaller API gap may just move to uncovered time. Compare all partitions and plain wall. No new stream, kernel overlap claim or full-pool pinning. For subsequent overlap, test next projection DMA against current independent work only with disjoint scratch and producer/consumer/reuse events; even hiding one transfer interval per kernel could hide at most the **19% kernel share** (~1.23–1.24×).
3. **Placement and CPU control.** At 512 compare `40/2048` vs `37/1095` (`--n-cpu-moe` / `--moe-cache-mib`) only at equal projected MiB. Three static suffix layers save at most two active bulk layers on no-output batches. With uniform costs and no lost hits that is `2/39 × (h+m)` (~**1.04×**), while the smaller cache may erase it and hurt decode. [Earlier mixed placement](wave4.md#placement) changed 13- and four-token routes and logits. Test `GGML_OP_OFFLOAD_MIN_BATCH=4` on **both** as a separate route control. Conversely `513` at width 512 screens CPU execution of host projections; confirm `C` routes on the short control before contemplating 200K. This threshold affects other ops too. `get_cpu_map` rejects bulk CUDA-offloadable batches. A genuine concurrent CPU-miss split needs activation transfers, matched reductions and per-layer evidence. Avoiding 10% of both copy intervals for free buys only **~1.08×**; CPU time must fit the saved critical path. Old single-vector VNNI results cannot price a batched FFN.
4. **Sparse kernels.** Deleting all three named groups buys **1.038×** in these windows. Revisit for scratch savings or if measured shares change after transfer work.

## Idle-host runbook

Use a clean Bash environment in this worktree with the original verified weights and no other GPU, download or stress work. [Driver](../../engines/qwen4/bench/wave6.sh) checks processes/service, runs `--plan` again before each invocation and refuses busy sessions. Prefer [the queue](../../engines/qwen4/bench/wave6_queue.sh), e.g. `engines/qwen4/bench/wave6_queue.sh "time 512 a1" "time 1024 b1"`: it waits for free VRAM and a quiet CPU, then records outside load. `WAVE6_SEED` overrides seed 43. Keep the text `ram-http` out of the launching shell's command line, or the idle check matches itself. Run **serially**, stop on errors; a rejected width is a result, never shrink reserve, context or cache to force a fit.

```bash
pgrep -af 'engines/nemochonk/|llama-server|ram-http'
systemctl --user is-active magnitude-serve.service
nvidia-smi
engines/qwen4/bench/wave6.sh setup
engines/qwen4/bench/wave6.sh smoke 512 small
engines/qwen4/bench/wave6.sh pin-smoke 512 small-pin small
for w in 512 576 640 768 1024; do engines/qwen4/bench/wave6.sh plan "$w" || break; done
engines/qwen4/bench/wave6.sh probe 512 base
engines/qwen4/bench/wave6.sh pin-probe 512 pinned base
engines/qwen4/bench/wave6.sh probe 768 wide base       # substitute a passing width; use fresh names for others
engines/qwen4/bench/wave6.sh trace 512 t-base
engines/qwen4/bench/wave6.sh pin-trace 512 t-pin
engines/qwen4/bench/wave6.sh trace 768 t-wide
```

Setup builds the pinned plugins, runner, server and preloads, inspects layout and extracts `00209ff` under ignored `build/w6`. The Git ceiling keeps the archive independent of its enclosing worktree. IQ3_XXS `97be0ad8…`, lazy Q8_0 PLE `537fac73…`, embedded Jinja `32f281fe…`, sparse plugin `265d74c5…`, high effort, temperature 1, top-k 20, top-p .95, min-p 0, no speculation, auto readahead, 32/32 thresholds, four checkpoints, one fresh slot, no prompt reuse, Linux pages retained. Smoke: 9,979 tokens, seed 42, 16,384 Q8_0 positions, 0 + 3,900 MiB, 128 rows (`47b6026f…`). Main: quoted 200,376, seed 43, 221,184 Q8_0, 0 + 2,048 MiB, 768 MiB reserve. Check frozen prompt `620cb331…`, 128-draw request `f673e84c…`, baseline FP32 `6e3cccc7…`. Stop and investigate new anomalies per [host triage](../host32.md#hardware-change--21-december-2026).

**Diagnostics.** `probe` combines scratch + bulk + logits. [Report](../../engines/qwen4/bench/prefill_report.py) separates direct sets, bank fills, D2D cache hits and padding by actual width. Slices count **projection** slices, not tokens; divide H2D plus D2D slices by three for layer-expert uses. `set_ns` includes blocking and device overlap. `probe.so` precedes `pinned.so`: compare logical ranges before splitting; staged windows must reconcile bytes, calls and positions. `--control` requires same-width transfer/schedule digest, sampled IDs, FP32 and fill parity. Width changes allow different prefill boundaries only, retain common-history decode checks and report first logit difference; a match is not assumed. Offline:

```bash
python3 -B engines/qwen4/bench/prefill_report.py build/w6/pinned --pinned --control build/w6/base
python3 -B engines/qwen4/bench/long_logits.py --width build/w6/base build/w6/wide
python3 -B engines/qwen4/bench/phase_report.py build/w6/t-wide --positions 4096 49152 98304 147456 196000
```

`trace` is separate CUPTI instrumentation, two **full physical widths** at each target. Compare bytes, calls and disjoint wall components **per actual window token**, overlap and sample hashes. Keep live/planned/bound/reserved scratch separate. Reject clipping, changed controls, unexpected retries, allocation failures, missing transfers or unexplained same-width changes.

**Timing after gates**, example with a passing 768. `time` uses 128 draws, no probes. `full` uses the original 20,480 cap (`06604876…`). For the separate same-width staging comparison replace the two B calls with `pin-time 512` or `pin-full 512` and fresh names. Those runs load only the uploader: check its release totals against the diagnostic, label them as experimental. No CUPTI, scratch tracing or logit writes in timing.

```bash
engines/qwen4/bench/wave6.sh time 512 a1
engines/qwen4/bench/wave6.sh time 768 b1
engines/qwen4/bench/wave6.sh time 768 b2
engines/qwen4/bench/wave6.sh time 512 a2
engines/qwen4/bench/wave6.sh full 512 full-a1
engines/qwen4/bench/wave6.sh full 768 full-b1
engines/qwen4/bench/wave6.sh full 768 full-b2
engines/qwen4/bench/wave6.sh full 512 full-a2
```

Report Linux residency, reads/faults, swap and free VRAM, prompt time, TTFT and first visible content, p95/p99 client gaps, `(predicted_n−1)/decode_seconds` and HTTP through stop. Require natural stop, no truncation, 3/3 exact labeled recall in order and review reasoning and summary against the snapshot. Compare complete-answer speed only on matched reasoning/content hashes and token counts. Label divergent trajectories, including known [pool ties](wave4.md#a-second-tie-changes-the-sampled-path). Repeat across tasks before changing defaults. Keep raw logs, IDs and binaries private under `build/`; retain compact audited summaries and digests per [cleanup policy](../INDEX.md#keeping-it-clean).
