# Inference decisions and next experiments

Prioritize [persistent local serving](serving.md) for chat and agents on the i5-11400 / RTX 3080 10 GB / 16 GB host. Optimize time to a correct, complete answer across real turns. Measure committed target tokens, including thinking, alongside end-to-end time, time to first token and p95/p99 gaps. A shorter sampled trajectory is not an engine speedup. Keep a plain reference and reject changes that silently trade away reasoning, routing, precision or the requested sampling distribution.

## Resume here

**20 December 2026 · Optimize single-agent decode on the native server.** `055e665` added [fused hyper-connections](decode.md#sm86-hyper-connections) on top of the [SM86 IQ3_S kernel](decode.md#sm86-expert-rows). Try `nix run .#server-hc -- --decode`. The next milestone is 100 committed tok/s on warm short prompts while retaining long reasoning and correct tool use. The [multi-agent and long-context work](#other-workstreams) can resume separately.

**Baseline.** One IQ3_XXS slot, Q8_0 PLE, embedded Jinja, 65,536 F16 positions, high effort, temperature 1, top-k 20, top-p .95, min-p 0, no speculation. Versus `backend-iq3` at 4,400 MiB dynamic only, HC raised warm decode **90.49 → 93.75 tok/s** with matched IDs across 32 capped requests. At 3,600 MiB, 50K coding improved **75.36 → 77.28 tok/s** with matched reasoning and answers. Including import, mean session time rose **77.61 → 79.85 s**. The separate [placement change](decode.md#short-prompts) to `--decode` can slow large prefills and change answers.

From the repo root on the measurement host, with the GPU idle:

```sh
git status -sb
mkdir -p build
nix build .#server --builders '' -o build/server
nix build .#server-hc --builders '' -o build/server-hc
build/server/bin/ram-server --plan
build/server-hc/bin/ram-server --plan --decode
```

Check for `decode placement` and `static=0`. A [memory fallback](serving.md#single-agent-decode) can make both commands select the same plan. Check the actual server logs too. If the planner reports `decode fallback`, skip the timing comparison: check `grep MemAvailable /proc/meminfo` (minimum 12,800 MiB), cgroup limits and free VRAM, then re-plan when resources are available. The [offline audit](decode.md#local-evidence) needs no GPU. Benchmark scripts start their own servers; stop any manually launched server first.

### Next experiment

The [433-position chat divergence](decode.md#tool-prompt-probe) reproduced. Across the two pinned placements, 32/32 first-sample logits differed at widths 6–31; 16/8 still differed at 6–15. **5/32 matched at all 32 widths**, but changes some logits relative to 32/32. [Early offload](decode.md#early-offload-control) saved 47–70 ms on warm synthetic chats with middle widths 13–31, excluding the first request. No sustained gain: 84.62 → 83.77 warm tok/s and 72.15 → 72.33 at 50K with dynamic-only placement. Keep it experimental. A raw `/completion` replay misses the chat checkpoint.

1. **Isolate the import slowdown** before promoting HC for repositories. Compare the same plugin with HC dispatch enabled and disabled at runtime. Log fusion counts by batch width, time splits on a fixed 49,957-token prefix and align them with reads, faults and cache pressure. Preserve checkpoints and routing. The single-token paths should not run on full batches.
2. **Reuse routed gate/up activations.** [Launch dimensions](decode.md#where-the-time-went) put the output head near read bandwidth. HC removed 320 launches/step; 361 standalone Q8_1 quantizations remain. In the dynamic-cache graph a weight `VIEW` separates gate and up `MUL_MAT_ID` nodes that read the same activation and slots. Test a guarded single-token fusion across that view, respecting weight strides, use counts, buffer lifetimes, stream order and the existing dot and SwiGLU rounding. Avoid caching by data address alone.
3. **Validate a candidate** against `.#backend-hc` with the [paired driver](decode.md#reproduce-the-hc-comparison): full logits, reversed-order matched IDs, natural-stop 50K coding and the sandbox checker. Compare complete wall time, prefill, committed rate, p95/p99 output gaps, reads, faults, swap and uploads. For placement changes also [test the numerical boundary](decode.md#prefill-width-sweep) at smaller budgets. Publish compact results and update this section.

**Code map.** [Launcher](../tools/serve) → [planner and embedded server](../src/server.cpp) → [lookup and upload hooks](../src/moe.patch) → [staging and readahead](../src/staging.cpp). [The flake](../flake.nix) builds the overrides and exposes `LLAMA_SRC` inside `nix develop`. Inspect `tools/server/server-context.cpp` (checkpoint splits), `src/llama-moe-cache.cpp` (lookup eligibility and `copy`) and `common/sampling.cpp` under that source root.

**Last checks:** `nix flake check`, 28 Python tests, separate CUDA and trace builds, six [live API checks](serving.md#live-checks) with `server-hc --decode` at 32/32 and the [graph, logit, decode and repository audits](decode.md#reproduce-the-hc-comparison) passed. Flake checks alone do not run CUDA.

## Optimization order

Keep **ISTA IQ3_XXS, Q8_0 PLE and plain high-effort decoding** as the primary serving configuration. XL cost more time and storage reads on the [paired HTTP workload](serving.md#quant-comparison); one solved math problem per quant is insufficient evidence of a quality gain. Use the 65,536 F16 profile for the baseline and the 262,144 Q8_0 profile for capacity. Report precision and batch boundaries: even enabling recurrent checkpoints can change greedy output.

1. **Persistent memory management.** Use the [agent benchmark](agent.md) to measure fresh and warm turns separately. Budget VRAM after model, KV/index, recurrent state, scratch and desktop reserve; trade static suffix layers against flexible expert cache at equal total allocation. Track host file pages, anonymous RSS, swap, major faults and physical reads. Compare overlapping and disjoint host/GPU residency before adding a second host cache.
2. **Prefix reuse.** The [50K tool return](agent.md#repository-results) evaluated 490 positions. Next test older edits, interruptions and reconnects. Compare recent and widely spaced checkpoints, then session persistence with model, template, KV type and prompt validation. Recheck restored answers against full prefill; include time and bytes spent saving state.
3. **Long contexts.** Replace repetitive recall with repository and tool transcripts, retrieval at multiple depths and follow-up generation. Profile sparse attention and the indexer separately. Investigate incremental KV allocation and lending unused space to evictable experts with guaranteed reclamation before context growth. Compare mixed precision against F16 on identical prefixes. The current planner reserves the full requested context at startup.
4. **Asynchronous expert loading.** Run hits while missing experts travel from storage through RAM to GPU. Use bounded queues, separate streams and events protecting slot reuse. Measure useful overlap, router readbacks and uninstrumented wall time, and preserve reduction order. Compare against direct uploads and adaptive hints; [pinned copies alone](tuning.md#pinned-staging) did not demonstrate overlap.
5. **Speculation.** Resolve [verification and batch sensitivity](tuning.md#correctness-64-coding-prefixes) before integrating DFlash2 or updated MTP into the server. Test teacher-forced near ties, sampling, rollback, EOG, tool boundaries and cancellation. Compare adaptive depth including fallback and switching overhead against plain with equal total VRAM. Count only committed target tokens.
6. **CUDA kernels.** Profile resident routes before specializing another kernel. IQ3_S led the [SM86 kernel ranking](tuning.md#kernel-ranking-on-sm86) but was under 4% of instrumented wall time during paging. Prioritize measured stalls; check logits and end-to-end gains independently.

### Engineering targets

These are goals on this desktop, not forecasts. The [baseline observations](serving.md#hardware-results) are individual runs on different workloads.

| Metric | Starting observation | Goal |
|---|---|---|
| Warm short-context decode | [70.4 → 82.8 committed tok/s](decode.md) with `--decode` across SQL, prose and code | 100–120 tok/s |
| Decode near 200K | 14.7 tok/s over only 47 gaps after repetitive filler | 40+ tok/s on realistic history |
| Warm follow-up | [486–729 ms client first output](agent.md#placement-comparison) for 37 evaluated positions after 4,400 reused | <200 ms client first output on short cached turns, report p95 |
| Process start through `/props` | [5.88–6.63 s](agent.md) across four fresh launches | <2 s without shifting the delay into first response |
| Useful context | 300,076 uncached prompt tokens, three words recalled on repetitive filler | 300K+ on real code and tools with room to answer |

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
