# Inference decisions and next experiments

Prioritize [persistent local serving](serving.md) for chat and agents on the i5-11400 / RTX 3080 10 GB / 16 GB host. Optimize time to a correct, complete answer across real turns. Measure committed target tokens, including thinking, alongside end-to-end time, time to first token and p95/p99 gaps. A shorter sampled trajectory is not an engine speedup. Keep a plain reference and reject changes that silently trade away reasoning, routing, precision or the requested sampling distribution.

## Decisions so far

| Decision | Evidence and remaining uncertainty |
|---|---|
| Keep the pinned llama.cpp graph and SM86 plugin as a reference. | The 11,548 MiB routed pool alone exceeds VRAM. [CUPTI traces](tuning.md#activity-tracing) showed no kernel/H2D overlap in the sampled windows. |
| Map the original files, gather lazy Q8_0 PLE rows and try `--demand` for one-shot runs. | [Startup](experiments.md#1-first-touch): lower process wall time with identical outputs in the four-run test. Some I/O moved into prefill. Compare selective first-touch reads with this baseline, including p99 decode stalls. |
| Split the expert budget between a GPU suffix and a cache for the remaining layers. | [Initial measurements](benchmarks.md): a 10-layer suffix plus 2,700 MiB is a useful plain control. GPU-only expert execution is the starting point. Count capacity in physical bytes, excluding zram. |
| Keep Rocket Lake IQ3_S VNNI opt-in. | [CPU checks](benchmarks.md#cpu-kernel): revised reduction matched the tested logits. It helps only when CPU experts run. Revisit if concurrent CPU misses beat uploading weights. |
| Use target sampling with recurrent rollback for MTP and DFlash2. | [Long runs](experiments.md#5-longer-answers-with-natural-stopping): depth 3 gained 14.4% on two requests at equal **expert cache**. The plain decoder can spend the draft VRAM on more experts. Batched logits differ; a suffix test and two good answers cannot establish quality parity. |

## Resume here

**Start with the HTTP path.** Use `nix run .#server` and run `python3 bench/serve_smoke.py` from a second shell. Check prompt reuse across tools, edits and interruptions, full answers beyond 8K, warm latency and memory growth. Keep single-request benchmarks as controls. Keep backend lifecycle and routing separate from the inference process.

The [depth and placement sweeps, CUPTI traces and coding-prefix controls](tuning.md) are complete. Cache-only depth 3 led on coding decode (99.94 committed tok/s), but plain finished that process slightly sooner and won on complete prose. Cache-only used up to 11.64 GiB process RSS in the coding sweep. Keep the ten-layer placement as a lower-RSS control.

**Pinned staging:** the [64 MiB experiment](tuning.md#pinned-staging) kept IDs and upload bytes identical. Low-read runs favored direct uploads, but reads differed and the original build could silently fall back to pageable memory. Staging remains opt-in via `RAM_STAGING_MIB`; the runner now rejects fallback.

**Memory-limited host:** under [10 and 8 GiB cgroup limits](tuning.md#memory-limited-host) the ten-layer split beat cache-only by 15–37% in committed **code** throughput with lower tail gaps. Code wall times overlapped at 10 GiB. Without a limit cache-only led by about 2%.

**Expert I/O:** [Readahead on actual misses](tuning.md#expert-readahead) improved mean committed throughput by 9.6% on code and 8.1% on math in an 8 GiB scope with ten static layers and 1,550 MiB of cache. It lost 3.2% on repeated code with little disk I/O. [Adaptive readahead](tuning.md#adaptive-readahead) turned on for the constrained letter and stayed off on warm code. Both modes are opt-in for the runner; the server defaults to adaptive. Compare only within the same cache size, memory scope and output budget: [depth-3 final IDs depended on the token cap](tuning.md#dflash2-under-storage-pressure) even before this change.

**Correctness gate:** [coding-prefix controls](tuning.md#correctness-64-coding-prefixes) found a changed top prediction at each tested draft depth, reproducible without the drafter. [Matched serial rebuilds](tuning.md#matched-serial-rebuild-control) reproduced plain logits byte for byte; batching only the last step flipped draw 53 without rollback. Per-layer activations, kernel attribution and partial rollback validation remain open. Keep plain as the reference.

**Evidence audit:** [reconcile the original summaries](tuning.md#checking-the-original-run-records) with `python3 bench/audit.py` on the measurement host.

## Experiment order and decision criteria

1. **Validate long-context serving.** Compare F16 and Q8_0 on realistic repositories and tool-return transcripts, including retrieval at different depths, truncation and multi-turn correctness. Measure prefill separately from decode and cache reuse. Test reconnect, cancellation, queueing and process shutdown. Compare fixed and adaptive hints against no hints, and vary the static expert boundary at constant VRAM. Count decode reads and major faults alongside wall time and p99 stalls.
2. **Reduce GPU stalls.** [CUPTI ranking](tuning.md#kernel-ranking-on-sm86) identifies IQ3_S as the largest single specialization in both plans, about 15% of summed kernel time but under 4% of the measured window with heavy paging. Profile resident routes next. Investigate router readbacks, launch synchronization and running hits while misses transfer on a separate stream with events guarding slot reuse. Check actual overlap and uninstrumented throughput separately. Keep the target reduction order and verify logits.
3. **Validate quality and service performance.** Compare teacher-forced distributions including near ties, partial rollback and EOG boundaries. Use multiple seeds and unfamiliar math, coding and prose prompts with task-specific checks. Compare with Magnitude plain and auto at the same context, prompt bytes and sampling; record actual draft selection, prompt counts, cache reuse and server versus client timing. Magnitude IDs remain unverified; the [native greedy comparison](serving.md#live-checks) depends on prefill batching. Include long requests and separate model load from residency.
4. **Adapt only where fixed policies lose.** Compare a controller using recent wall time per committed token and a tail-gap constraint against the best fixed depth on held-out prompts. Include switching overhead: the pinned DFlash2 implementation computes the configured mask block even if the result is truncated. Evaluate a separately patched MTP head. For probabilistic speculation, validate the actual proposal distribution and residual sampler under top-k/top-p before timing.
5. **Investigate expert locality.** Replay real verification batches. Compare per-layer marginal savings, admission/bypass for transient experts and miss cost per byte against the current grouped cache. Prefetch only when timely saved traffic exceeds waste; the [first predictor](benchmarks.md#routing-simulation) failed this test. Test VNNI CPU misses in parallel with GPU hits before building a new scheduler.
6. **Scale context and host storage.** At 32K and 64K, account for F16 KV/index, recurrent snapshots, draft buffers, workspace and desktop headroom before allocating experts. Test prefix reuse with restored recurrent state. Separate tiny random PLE reads from bulk expert I/O. Compare selective readahead, bounded asynchronous reads and disjoint host/device caches under explicit 16 and 32 GB budgets. Label simulations; use read-only probes.
7. **NemoChonk feasibility.** First check [Nano arithmetic and storage bounds](research.md#nemochonk-nano), actual placement and reference MXFP4 expert math. Validate a newer upstream graph separately, including loader, feature taps and rollback. Replay realistic misses at both host budgets before investing in a full model run.

Initial engineering goals, not forecasts: over 100 committed tok/s on long requests, p95 gaps below 25 ms, and initialization below 2 s without worsening first response. Report unfavorable workloads too.
