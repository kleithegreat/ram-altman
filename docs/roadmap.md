# Inference decisions and next experiments

Prioritize [persistent local serving](serving.md) for chat and agents on the i5-11400 / RTX 3080 10 GB / 16 GB host. Optimize time to a correct, complete answer across real turns. Measure committed target tokens, including thinking, alongside end-to-end time, time to first token and p95/p99 gaps. A shorter sampled trajectory is not an engine speedup. Keep a plain reference and reject changes that silently trade away reasoning, routing, precision or the requested sampling distribution.

## Optimization order

Keep **ISTA IQ3_XXS, Q8_0 PLE and plain high-effort decoding** as the primary serving configuration. XL cost more time and storage reads on the [paired HTTP workload](serving.md#quant-comparison); one solved math problem per quant is insufficient evidence of a quality gain. Use the 65,536 F16 profile for the baseline and the 262,144 Q8_0 profile for capacity. Report precision and batch boundaries: even enabling recurrent checkpoints can change greedy output.

1. **Persistent memory management and a repeatable agent workload.** Start with a coding session that reads a file, receives a tool result, continues, then edits a previous turn. Measure cold and warm turns separately. Budget VRAM after model, KV/index, recurrent state, scratch and desktop reserve; trade static suffix layers against flexible expert cache at equal total allocation. Track host file pages, anonymous RSS, swap, major faults and physical reads. Use RAM for reusable weights and sparse PLE rows, NVMe for the rest. Compare overlapping and disjoint host/GPU residency before adding a second host cache.
2. **Prefix reuse.** Measure new, cached and actually evaluated prompt tokens across tool returns, edits, interruptions and reconnects. Aim to prefill only ~500 new tokens on a 50K history. Test checkpoint placement, then session persistence with model, template, KV type and prompt validation. Recheck restored answers against full prefill; include time and bytes spent saving state.
3. **Long contexts.** Replace repetitive recall with repository and tool transcripts, retrieval at multiple depths and follow-up generation. Profile sparse attention and the indexer separately. Investigate incremental KV allocation and lending unused space to evictable experts with guaranteed reclamation before context growth. Compare mixed precision against F16 on identical prefixes. The current planner reserves the full requested context at startup.
4. **Asynchronous expert loading.** Run hits while missing experts travel from storage through RAM to GPU. Use bounded queues, separate streams and events protecting slot reuse. Measure useful overlap, router readbacks and uninstrumented wall time, and preserve reduction order. Compare against direct uploads and adaptive hints; [pinned copies alone](tuning.md#pinned-staging) did not demonstrate overlap.
5. **Speculation.** Resolve [verification and batch sensitivity](tuning.md#correctness-64-coding-prefixes) before integrating DFlash2 or updated MTP into the server. Test teacher-forced near ties, sampling, rollback, EOG, tool boundaries and cancellation. Compare adaptive depth including fallback and switching overhead against plain with equal total VRAM. Count only committed target tokens.
6. **CUDA kernels.** Profile resident routes before specializing another kernel. IQ3_S led the [SM86 kernel ranking](tuning.md#kernel-ranking-on-sm86) but was under 4% of instrumented wall time during paging. Prioritize measured stalls; check logits and end-to-end gains independently.

### Engineering targets

These are goals on this desktop, not forecasts. The [baseline observations](serving.md#hardware-results) are individual runs on different workloads.

| Metric | Starting observation | Goal |
|---|---|---|
| Warm short-context decode | 72 committed tok/s on repeated code | 100–120 tok/s |
| Decode near 200K | 14.7 tok/s over only 47 gaps after repetitive filler | 40+ tok/s on realistic history |
| Warm follow-up | 136 ms **server prefill** on four re-evaluated tokens | <200 ms client first output on short cached turns, report p95 |
| Process start to readiness | roughly 5–6 s | <2 s without shifting the delay into first response |
| Useful context | 300,076 uncached prompt tokens, three words recalled on repetitive filler | 300K+ on real code and tools with room to answer |

Report first visible content separately from reasoning, p95/p99 stream gaps (p95 goal <25 ms), prompt and generation duration, complete-answer time and failures. Repeat configurations in reversed order with matched requests, cache policy and output budgets. Compare common generated prefixes and label divergent paths. Admit a new default only after repeatable gains across tasks with adequate desktop headroom and unchanged correctness.

## Decisions so far

| Decision | Evidence and remaining uncertainty |
|---|---|
| Keep the pinned llama.cpp graph and SM86 plugin as a reference. | The 11,548 MiB routed pool alone exceeds VRAM. [CUPTI traces](tuning.md#activity-tracing) showed no kernel/H2D overlap in the sampled windows. |
| Map the original files, gather lazy Q8_0 PLE rows and try `--demand` for one-shot runs. | [Startup](experiments.md#1-first-touch): lower process wall time with identical outputs in the four-run test. Some I/O moved into prefill. Compare selective first-touch reads with this baseline, including p99 decode stalls. |
| Split the expert budget between a GPU suffix and a cache for the remaining layers. | [Initial measurements](benchmarks.md): a 10-layer suffix plus 2,700 MiB is a useful plain control. GPU-only expert execution is the starting point. Count capacity in physical bytes, excluding zram. |
| Keep Rocket Lake IQ3_S VNNI opt-in. | [CPU checks](benchmarks.md#cpu-kernel): revised reduction matched the tested logits. It helps only when CPU experts run. Revisit if concurrent CPU misses beat uploading weights. |
| Use target sampling with recurrent rollback for MTP and DFlash2. | [Long runs](experiments.md#5-longer-answers-with-natural-stopping): depth 3 gained 14.4% on two requests at equal **expert cache**. The plain decoder can spend the draft VRAM on more experts. Batched logits differ; a suffix test and two good answers cannot establish quality parity. |

## Resume here

**Start with the HTTP path.** Use `nix run .#server` and run `python3 bench/serve_smoke.py` from a second shell. The [initial live checks](serving.md#chat-and-long-context) cover tool return, disconnect and a completed answer beyond 8K. Next compare the same multi-turn session across memory plans. Keep single-request benchmarks as controls and backend lifecycle and routing separate from the inference process.

The [depth and placement sweeps, CUPTI traces and coding-prefix controls](tuning.md) are complete. Cache-only depth 3 led on coding decode (99.94 committed tok/s), but plain finished that process slightly sooner and won on complete prose. Cache-only used up to 11.64 GiB process RSS in the coding sweep. Keep the ten-layer placement as a lower-RSS control.

**Pinned staging:** the [64 MiB experiment](tuning.md#pinned-staging) kept IDs and upload bytes identical. Low-read runs favored direct uploads, but reads differed and the original build could silently fall back to pageable memory. Staging remains opt-in via `RAM_STAGING_MIB`; the runner now rejects fallback.

**Memory-limited host:** under [10 and 8 GiB cgroup limits](tuning.md#memory-limited-host) the ten-layer split beat cache-only by 15–37% in committed **code** throughput with lower tail gaps. Code wall times overlapped at 10 GiB. Without a limit cache-only led by about 2%.

**Expert I/O:** [Readahead on actual misses](tuning.md#expert-readahead) improved mean committed throughput by 9.6% on code and 8.1% on math in an 8 GiB scope with ten static layers and 1,550 MiB of cache. It lost 3.2% on repeated code with little disk I/O. [Adaptive readahead](tuning.md#adaptive-readahead) turned on for the constrained letter and stayed off on warm code. Both modes are opt-in for the runner; the server defaults to adaptive. Compare only within the same cache size, memory scope and output budget: [depth-3 final IDs depended on the token cap](tuning.md#dflash2-under-storage-pressure) even before this change.

**Correctness gate:** [coding-prefix controls](tuning.md#correctness-64-coding-prefixes) found a changed top prediction at each tested draft depth, reproducible without the drafter. [Matched serial rebuilds](tuning.md#matched-serial-rebuild-control) reproduced plain logits byte for byte; batching only the last step flipped draw 53 without rollback. Per-layer activations, kernel attribution and partial rollback validation remain open. Keep plain as the reference.

**Evidence audit:** [reconcile the original summaries](tuning.md#checking-the-original-run-records) with `python3 bench/audit.py` on the measurement host.

## Additional controls and research

- Compare multiple seeds and unfamiliar coding, math and prose tasks against Magnitude plain and auto with matching prompts and sampling. Magnitude IDs remain unverified. Check actual draft selection and distinguish client and server timing.
- Replay verification batches under 16 and 32 GB budgets. Compare per-layer admission, bypass for transient experts, selective readahead, miss cost per byte and CPU misses in parallel with uploads. The [first predictor](benchmarks.md#routing-simulation) failed to save enough traffic. Separate random PLE reads from bulk expert I/O. Label simulations; use read-only storage probes.
- Keep [NemoChonk Nano](research.md#nemochonk-nano) exploratory. Verify MXFP4 math, actual placement, feature taps and rollback on a newer graph before a full run.
