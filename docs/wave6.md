# Wave 6 · Qwen4 bulk prefill

**Status: source audit and offline tests only.** First GPU experiment: screen equal `-b/-ub` widths with the same model, placement and reserve. Independently test pinned uploads at 512. The [Wave 5 matched answers](archive/wave5.md#complete-200k-answers) spent 337.61/524.05 s (plain) or 338.20/510.97 s (renewable FIFO) in prefill. Start with **plain eager** memory: the FIFO first opens *after* prefill.

## Why weights move again

Source references below are relative to `LLAMA_SRC` (`nix eval --raw .#devShells.x86_64-linux.default.LLAMA_SRC`, nixpkgs llama.cpp **1.1.1**, server `b12977-1579b02`). See [the flake](../flake.nix), [launcher](../tools/serve) and [planner](../src/server.cpp). One slot, mmap, lazy PLE, no repack, flash attention, six CPU threads. `--n-cpu-moe 40` places the **weights** of all target expert layers in host memory; it does not force all arithmetic onto the CPU.

1. **Batch boundaries.** `tools/server/server-context.cpp:3971–3978,4442–4515,4637–4725` fills a logical batch up to `-b`, breaking at user starts and checkpoint offsets `min(b,4+ub)` and `min(b,4)`. A KV retry can halve the effective batch. `src/llama-context.cpp:319–325,2281` caps physical width at `min(b,ub)` here; `src/llama-memory-hybrid-idx.cpp:74–105` uses recurrent `split_equal` with rollback constraints for this generation path. `-b 1024 -ub 512` can still compute two expert unions; raising `-ub` alone above `-b` cannot help. The probe logs `llama_process`, not each inner graph. Require equal widths, one ordered sequence of 40 down projections per call and the [scratch binding checks](archive/wave5.md#graph-scratch). A changed split is a numerical intervention.
2. **Lookup vs bulk.** `src/llama-moe-cache.cpp:381,782–818` requires `0 < n ≤ 32` and enough slots for `min(8n, experts)`; [our patch](../src/moe.patch) can lower that limit. CUDA can claim a supported host-weight op above its threshold (`ggml/src/ggml-backend.cpp:1382–1413`; `ggml/src/ggml-cuda/ggml-cuda.cu:4699–4718`, `MUL_MAT_ID.ne[2] >= 32`). Bulk uses ordinary GPU projections with transient device copies. The final layer has no FFN output rows in a non-output batch: a scheduled `C39` does not mean a whole CPU layer ran.
3. **Dependency and traffic.** `ggml-backend.cpp:2153–2220,2222–2329` handles other inputs first, then host weights, then submits the split. Its prefetch is for earlier results moving to host, not speculative next-layer weights. `src/llama-context.cpp:3167,3184–3272` handles a leading `MUL_MAT_ID` whose weight is the destination. On changed ID tensor/expert count it reads IDs back and synchronizes, unions selected IDs over tokens, reuses that bitmap across matching projections and groups runs. Each layer has gate/up/down tensors. `llama-moe-cache.cpp:830–863` copies hits D2D from contiguous bank slots. Hits fragment host runs. Misses upload directly from mmap; the last span can include up to 512 bytes of MMQ padding, even a padding-only call after a hit. Preserve those bytes. **Bulk reads the cache without filling it**; the next graph needs another copy into reusable scratch. The cache-fill `uploads` counter, lookup trace, `RAM_STAGING_MIB` and `RAM_ASYNC_MOE` cover a different path.
4. **Why “async” stalls.** `ggml_backend_tensor_set_async` dispatches to `ggml-cuda.cu:2978–2985`, `cudaMemcpyAsync(..., cudaMemcpyHostToDevice, cuda_ctx->stream())`. The corresponding compute uses that backend stream. Router completion precedes exact selection; uploads precede consumers; allocator regions can alias between splits. A pageable mmap source can require driver staging, stream waits or queue backpressure before return. [CUPTI accounting](../src/profile.hpp) measures the union of runtime intervals outside **all** recorded device work. It includes other directions and copies. It cannot distinguish staging from driver overhead, page faults or waiting. Zero observed kernel/H2D overlap is consistent with these dependencies. Do not add full API time or stream waits to GPU time.

**Measured cross-checks, not new runs.** [Wave 4 counters](archive/wave4.md#phase-profiles): 3,207,166,554,624 bytes / 2,693,193 calls / 392 batches wider than 32 = 8.182 GB per such batch, 1.191 MB/call, 16.007 MB and 13.442 calls per **bulk** token (200,359), 16.006 MB and 13.441 calls per **prompt** token (200,376). Even 512 bytes on *every* call would be only 0.043% of bytes. These were 212,992-position probes; their corresponding windows covered 99.58% of the separate 221,184-position profiles' H2D bytes. The 886.63 GB in a full matched answer counts cache fills, not this traffic. Neither is disk I/O.

In each [profile](../results/wave4-trace.jsonl) five windows moved 81.468 GB across 69,888 recorded H2D copies, versus 105,107 `cudaMemcpyAsync` runtime calls. H2D bytes / H2D union time = 16.77 / 16.94 GB/s. [24.45 GB/s](archive/benchmarks.md) was an older pinned microbenchmark (131 s for the same 3.207 TB), not application bandwidth. Only 6–7 ms/window of stream sync lay outside device work, versus about half a second for copy APIs.

## Scratch and sparse attention

`llama-context.cpp:763–897` plans prefill at the physical limit with full memory and bounded outputs, then generation. `server-context.cpp:50–65,1247` and `--server-fit` agree on one output for this slot. `ggml-backend.cpp:1897–2045` incorporates copies, dependencies and backend scratch. The graph arena excludes private CUDA pools. Use the final `--plan` projection and actual reservation; do not budget from live bytes or a smaller prompt's assigned extent.

- [Wave 5](../results/wave5-scratch.jsonl), 512/512 at 221,184: **938.99 MiB reserved**, 693.81 live peak, 860.58 assigned peak. `node_537` at startup is 440 MiB. That matches the MMA allocation calculation (`ggml-cuda.cu:1309`, `fattn.cu:886–919`, `fattn-common.cuh:84–115`): two Q8_0 banks converted to FP16, `2 × 221184 × 2 KV heads × 256 × 2 B` = 432 MiB, plus `512 × 16 × 256 × 4 B` = 8 MiB output. This is a size match, not an op ID capture. The conversion term depends on context, not query width.
- `src/models/qwen4exp.cpp:780–804,871–902` builds a pooled mask and scores, top-512 pools and full-width selection mask. At full context, F16 selection alone costs **216 → 324 → 432 MiB** for 512 → 768 → 1024; FP32 scores roughly **108 → 162 → 216 MiB**. Lifetimes, reuse, other tensors and holes matter; neither add all maxima nor double the whole arena. [Wave 5 plans](../results/wave5-full.jsonl) saw 9,103–9,154 MiB free minus 7,742 projected and 768 reserved: only **593–644 MiB** incremental margin then; other days had much less.
- **Bulk already uses sparse MMA at depth.** In both Wave 4 profiles `flash_attn_ext_f16<256,256,8,8,false,false,false,…>` at 4,109 changes to `…,true,…` in all four deeper windows. The seventh argument is `use_sparse` (`fattn-mma-f16.cuh:1836–1846`). `fattn.cu:195–224` requires, among other guards, `K length ≥ max(4096, 2 × 8 × 2051)` = 32,816 here. It still needs the mask and conversions. The [Wave 3 VEC](../kernels/sparse-vec.patch) and [one-query scoring](../kernels/pooled.cuh) changes are not a new bulk path. Named attention, score and selection kernels respectively took **1.16–1.19%, 1.62–1.65%, 0.81–0.82%** of sampled wall. Gathers, conversions and projections are outside these groups.

## Ranked experiments and conditional ceilings

These are **sensitivity calculations**, not measured gains. Divide summed time by summed wall within each profile. Let `h = .4904/.4940` (H2D, no kernel overlap), `m = .2651/.2467` (copy API outside device). The intervals are disjoint. Removing fraction `f` with everything else fixed gives `1/(1-f)`. Do not sum competing optimizations or extrapolate five depth samples as an integral.

1. **Amortize real transfers.** For a constant union and call count per graph, `r = 1−512/W`. Use `f = h r` or, optimistically, `(h+m) r`. Actual wider unions may grow, holes change, residual batches differ and queue costs need not scale. Measure the two ratios independently. From 338.20 s to 240 s requires removing 29.0%; 768 is marginal even under joint scaling. At 1024 the optimistic model would translate to only about 1.33× HTTP if decode stayed fixed.

   | `-b = -ub` | Full batches after initial 13, then expected residuals incl. last four¹ | H2D only | H2D + copy gap |
   |---:|---|---:|---:|
   | 512 | 390 × 512 + 171 + 508 + 4 | 1× | 1× |
   | 576 | 346 × 576 + 491 + 572 + 4 | 1.06× | 1.09× |
   | 640 | 312 × 640 + 43 + 636 + 4 | 1.11× | 1.17–1.18× |
   | 768 | 259 × 768 + 683 + 764 + 4 | 1.20× | 1.33–1.34× |
   | 1024 | 194 × 1024 + 683 + 1020 + 4 | 1.32–1.33× | 1.59–1.61× |

   ¹ Arithmetic for the frozen checkpoint schedule; verify emitted widths. Plan up to 1024, use 576 if tight. A future wide-early/narrow-late schedule needs an actual depth-bounded reserve and safe replan: shortening late batches alone does not reduce the startup reservation.
2. **Pinned staging at fixed width.** Erasing `m` alone: **1.33–1.36×**. Raising just the sampled H2D rate to 24.45 GB/s: **~1.18×**. [pinned.so](../bench/bulk_stage.cpp) is a separate preload in `.#probe`, for one fresh sequential CUDA slot. Only wide expert-weight sets, never bank fills. [Four 4 MiB chunks](../bench/bulk_stage.hpp), original stream and offsets, event fence before each reuse, final drain/unpin at the narrow tail. Reject CPU fallback from `cudaMallocHost`. CPU memcpy can overlap prior DMA but adds DRAM traffic and splits some calls. A smaller API gap may just move to uncovered time. Compare all partitions and plain wall. No new stream, kernel overlap claim or full-pool pinning. For subsequent overlap, test next projection DMA against current independent work only with disjoint scratch and producer/consumer/reuse events; even hiding one transfer interval per kernel could hide at most the **19% kernel share** (~1.23–1.24×).
3. **Placement and CPU control.** At 512 compare `40/2048` vs `37/1095` (`--n-cpu-moe` / `--moe-cache-mib`) only at equal projected MiB. Three static suffix layers save at most two active bulk layers on no-output batches. With uniform costs and no lost hits that is `2/39 × (h+m)` (~**1.04×**), while the smaller cache may erase it and hurt decode. [Earlier mixed placement](archive/wave4.md#placement) changed 13- and four-token routes and logits. Test `GGML_OP_OFFLOAD_MIN_BATCH=4` on **both** as a separate route control. Conversely `513` at width 512 screens CPU execution of host projections; confirm `C` routes on the short control before contemplating 200K. This threshold affects other ops too. `get_cpu_map` rejects bulk CUDA-offloadable batches. A genuine concurrent CPU-miss split needs activation transfers, matched reductions and per-layer evidence. Avoiding 10% of both copy intervals for free buys only **~1.08×**; CPU time must fit the saved critical path. Old single-vector VNNI results cannot price a batched FFN.
4. **Sparse kernels.** Deleting all three named groups buys **1.038×** in these windows. Revisit for scratch savings or if measured shares change after transfer work.

## Idle-host runbook

Use a clean Bash environment in this worktree with the original verified weights and no other GPU, download or stress work. Wait for the entire NemoChonk sequence to finish. [Driver](../bench/wave6.sh) checks processes/service, runs `--plan` again before each invocation and refuses busy sessions. Check desktop load manually too. Run **serially**, stop on errors; a rejected width is a result, never shrink reserve, context or cache to force a fit.

```bash
pgrep -af 'fetch-nemochonk|nemochonk_eval|llama-server|ram-http'
systemctl --user is-active magnitude-serve.service
nvidia-smi
bench/wave6.sh setup
bench/wave6.sh smoke 512 small
bench/wave6.sh pin-smoke 512 small-pin small
for w in 512 576 640 768 1024; do bench/wave6.sh plan "$w" || break; done
bench/wave6.sh probe 512 base
bench/wave6.sh pin-probe 512 pinned base
bench/wave6.sh probe 768 wide base       # substitute a passing width; use fresh names for others
bench/wave6.sh trace 512 t-base
bench/wave6.sh pin-trace 512 t-pin
bench/wave6.sh trace 768 t-wide
```

Setup builds the pinned plugins, runner, server and preloads, inspects layout and extracts `00209ff` under ignored `build/w6`. The Git ceiling keeps the archive independent of its enclosing worktree. IQ3_XXS `97be0ad8…`, lazy Q8_0 PLE `537fac73…`, embedded Jinja `32f281fe…`, sparse plugin `265d74c5…`, high effort, temperature 1, top-k 20, top-p .95, min-p 0, no speculation, auto readahead, 32/32 thresholds, four checkpoints, one fresh slot, no prompt reuse, Linux pages retained. Smoke: 9,979 tokens, seed 42, 16,384 Q8_0 positions, 0 + 3,900 MiB, 128 rows (`47b6026f…`). Main: quoted 200,376, seed 43, 221,184 Q8_0, 0 + 2,048 MiB, 768 MiB reserve. Check frozen prompt `620cb331…`, 128-draw request `f673e84c…`, baseline FP32 `6e3cccc7…`. Stop and investigate new anomalies per [host triage](host32.md#hardware-change--21-december-2026).

**Diagnostics.** `probe` combines scratch + bulk + logits. [Report](../bench/prefill_report.py) separates direct sets, bank fills, D2D cache hits and padding by actual width. Slices count **projection** slices, not tokens; divide H2D plus D2D slices by three for layer-expert uses. `set_ns` includes blocking and device overlap. `probe.so` precedes `pinned.so`: compare logical ranges before splitting; staged windows must reconcile bytes, calls and positions. `--control` requires same-width transfer/schedule digest, sampled IDs, FP32 and fill parity. Width changes allow different prefill boundaries only, retain common-history decode checks and report first logit difference; a match is not assumed. Offline:

```bash
python3 -B bench/prefill_report.py build/w6/pinned --pinned --control build/w6/base
python3 -B bench/long_logits.py --width build/w6/base build/w6/wide
python3 -B bench/phase_report.py build/w6/t-wide --positions 4096 49152 98304 147456 196000
```

`trace` is separate CUPTI instrumentation, two **full physical widths** at each target. Compare bytes, calls and disjoint wall components **per actual window token**, overlap and sample hashes. Keep live/planned/bound/reserved scratch separate. Reject clipping, changed controls, unexpected retries, allocation failures, missing transfers or unexplained same-width changes.

**Timing after gates**, example with a passing 768. `time` uses 128 draws, no probes. `full` uses the original 20,480 cap (`06604876…`). For the separate same-width staging comparison replace the two B calls with `pin-time 512` or `pin-full 512` and fresh names. Those runs load only the uploader: check its release totals against the diagnostic, label them as experimental. No CUPTI, scratch tracing or logit writes in timing.

```bash
bench/wave6.sh time 512 a1
bench/wave6.sh time 768 b1
bench/wave6.sh time 768 b2
bench/wave6.sh time 512 a2
bench/wave6.sh full 512 full-a1
bench/wave6.sh full 768 full-b1
bench/wave6.sh full 768 full-b2
bench/wave6.sh full 512 full-a2
```

Report Linux residency, reads/faults, swap and free VRAM, prompt time, TTFT and first visible content, p95/p99 client gaps, `(predicted_n−1)/decode_seconds` and HTTP through stop. Require natural stop, no truncation, 3/3 exact labeled recall in order and review reasoning and summary against the snapshot. Compare complete-answer speed only on matched reasoning/content hashes and token counts. Label divergent trajectories, including known [pool ties](archive/wave4.md#a-second-tie-changes-the-sampled-path). Repeat across tasks before changing defaults. Keep raw logs, IDs and binaries private under `build/`; retain compact audited summaries and digests per [cleanup policy](INDEX.md#artifact--cleanup-discipline).
