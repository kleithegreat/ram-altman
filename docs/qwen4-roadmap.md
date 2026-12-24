# Qwen4 handoff at retirement

**Frozen 23 December 2026 at `7136e7b`.** The priorities and proposed experiments below are historical. See the [active roadmap](roadmap.md#resume-here). Code, presets, patches, checks and evidence remain available. Local ISTA weights, PLE and projector were removed; see [serving](serving.md) for restoration.

Prioritize [persistent local serving](serving.md) for chat and agents on the i5-11400 / RTX 3080 10 GB / [32 GB host](host32.md). Optimize time to a correct, complete answer across real turns. Measure committed target tokens, including thinking, alongside end-to-end time, time to first token and p95/p99 gaps. A shorter sampled trajectory is not an engine speedup. Keep a plain reference and reject changes that silently trade away reasoning, routing, precision or the requested sampling distribution.

## Resume here

**Read first:** the host [powered off twice without a logged cause](host32.md#unexplained-reset--23-december-2026) during benchmarks on 23 December. The cause is still unknown. On 23 December at about 02:45 the owner approved unattended GPU runs for that night at the stock 320 W limit; ask again before later unattended runs. Prefer short runs at 65,536 positions and commit often.

**Current tracks:**
1. **Qwen4 adaptive orchestration ([plan and results](orchestrator.md)).** Opt-in `--auto-width --scratch-loan` picks the widest prefill that fits and lends idle compute scratch to evicted experts, with byte-identical logits for the loan. Warm 200K prefill: shipped `--long` **933 s → 140 s** at `-c 221184`; 50K prefill in `--agent` **48 → 24 s**. Recall 4/4, graded repository coding 3/3 on the first attempt. **Next:** (a) grade more task types against the current defaults, including the [six unreviewed 200K answers](wave6.md#complete-answers); (b) support or keep rejecting two slots; (c) add per-request telemetry; then propose new defaults to the user. Everything is opt-in until then. Early decode after 200K is now 65.6 tok/s ([retention](orchestrator.md#the-scratch-loan)). [Wave 6](wave6.md#measured-results) holds the width measurements; pinned uploads did not help.
2. **NemoChonk Nano `UD-Q2_K_XL`, tuned on 23 December ([results and usage](nemochonk-tuning.md)).** `nix run .#nemochonk` serves Llama Chat and the APIs. `.#server-nemochonk` (upstream `e251ff1f` plus [`engines/nemochonk`](../engines/nemochonk/README.md), Qwen4 stack untouched) decodes a graded code answer at **64.0 committed tok/s**, from 32.4 at [Gate 1](nemochonk.md), and prefills a 50K prompt at **1,001 tok/s**. It pins about 24 GiB of RAM while it runs. **Next:** (a) benchmark `--long` (204,800 positions), which only has a start check; (b) grade more tasks against Qwen4 IQ3_XXS, which is still faster on short answers (84 tok/s) but smaller; and (c) decide how to share memory with a desktop in use: a [small pool is slower than none](nemochonk-tuning.md#running-it).

**Current 32 GB baselines.** Host changed 21 December 2026 to [32 GB DDR4-3200, mixed kits, provisionally stable](host32.md); stop `magnitude-serve.service` and avoid concurrent memory stress tests before timing.
- **Wave 5 ([200K answers](archive/wave5.md#complete-200k-answers)):** releasing 875 MiB scratch and lending 768 MiB to an evictable FIFO reduced decode H2D 27.28% and moved plain → experiment **66.46 → 71.72 committed tok/s (+7.92%)**, HTTP **524.05 → 510.97 s** on identical 12,387-token answers (benchmark-only hook; keep plain sparse for production controls).
- **Post-shutdown 200K control ([host32.md](host32.md#post-shutdown-200k-controls)):** sparse 0 + 2,048 MiB, 221,184 Q8_0 positions — cold → warm **62.16 → 62.20 committed tok/s**, HTTP **577.48 → 549.11 s**, reads **15.116 → 0.013 GB**.
- **Short F16 ([host32.md](host32.md#short-placement-and-transfer-protocol)):** 0 + 3,400 MiB dynamic-only beat 6 + 1,504 MiB (**93.55 vs 75.47 tok/s**); keep demand paging and direct uploads.
- **Q4_K_S ([host32.md](host32.md#cold-200k-quant-comparison)):** passed short checks and 3/3 recall, but ran 709.90 vs 577.48 s cold at 200K. Keep IQ3_XXS.
- **Prior 16 GB controls & Waves 0–4:** see the [documentation index](INDEX.md#archived-project-history) (notably Wave 3 short decode at 105.01 tok/s in [archive/decode.md](archive/decode.md#wave-3-matcher-coverage) and Wave 4 tie/profile findings in [archive/wave4.md](archive/wave4.md)).

**Baseline configuration.** One IQ3_XXS slot (`97be0ad8…`), lazy Q8_0 PLE (`537fac73…`), embedded Jinja (`32f281fe…`), 65,536 F16 positions (221,184 Q8_0 for 200K), high effort, temperature 1, top-k 20, top-p .95, min-p 0, no speculation.

From the repo root on the measurement host, with the GPU idle:

```sh
git status -sb
mkdir -p build
nix build .#server-sparse --builders '' -o build/server-sparse
build/server-sparse/bin/ram-server --plan --auto-width --scratch-loan --agent
python3 engines/qwen4/bench/loan_session.py build/server-sparse/bin/ram-server build/loan-check   # exact multi-turn parity, about 2 min; needs a new output path
```

Expect a `decision … selected` line and `static=0`. To time a profile, run `bash engines/qwen4/bench/wave6.sh setup` once if `build/w6/layout.json` is missing, then for example `engines/qwen4/bench/profile_run.sh NAME medium 2048 -- --auto-width --scratch-loan`. It waits for a quiet desktop (9,200 MiB free, under 8% outside CPU) and prints what it is waiting for. `NEED_MIB` and `BUSY_MAX` relax that for functional checks **only**: browser use invalidates timings, so check the reported outside load. [`engines/qwen4/bench/profile_rows.py`](../engines/qwen4/bench/profile_rows.py) collects runs into `results/`.

For the older decode controls build `.#server-fused2` and use `--plan --decode`.

There, check for `decode placement` and `static=0` in the plan and actual logs. If the planner reports [memory fallback](serving.md#single-agent-decode), check `grep MemAvailable /proc/meminfo` (minimum 12,800 MiB), cgroup limits and free VRAM. Benchmark scripts start their own servers; stop any manually launched server first.

### Waves 4 to 8

The matched warm 200K answer spent 350 of 549 seconds in prefill (64%). Its server read only 13 MB from storage and reported 886.63 GB of expert cache fills. That counter [excludes bulk uploads](archive/wave4.md#phase-profiles).

4. **Correctness and profiling.** Localize [200K variability](archive/decode.md#long-context-repeatability) on matched histories around zero-based logit row 3,848. Capture real pool scores, cutoff ties, selected membership and downstream logits. Separate route changes from nondeterminism. Profile prefill and decode with CUPTI on the quiet 32 GB host. Account for kernel, transfer, synchronization and host time without double counting. Estimate ceilings from the measured critical path; confirm gains without instrumentation.
5. **Reclaim VRAM.** Measure peak scratch by phase, trim unused workspace, then test incremental KV allocation. Lend unused capacity to evictable experts only with guaranteed reclamation before growth. Compare retention and eviction policies using real routing traces at equal context, total VRAM and desktop reserve. Preserve the constrained-memory fallback.
6. **Accelerate prefill.** Profile sparse attention and indexing separately from expert scheduling. Sweep larger and adaptive microbatches and CPU/GPU splits. Overlap transfers only with genuinely independent work. Recheck precision, reasoning, recall and total answer time across batch boundaries.
7. **Adaptive speculation.** Compare updated Dec-7 ISTA MTP and upstream `858a5fe` DFlash2 with adaptive depth and plain fallback. Verify sampling, rollback, EOG, cancellation and tool boundaries at equal total VRAM. Count only committed target tokens.
8. **Persistent serving.** Test prefix reuse after edits, interruptions and reconnects, validated session restoration and branching, including save/load costs. Reduce cached follow-up latency and establish a 300K real code/tool transcript with room to complete an answer.

**Code map.** [Launcher](../engines/qwen4/serve) → [planner and embedded server](../engines/qwen4/src/server.cpp) → [lookup and upload hooks](../engines/qwen4/src/moe.patch) → [staging, readahead and async MoE](../engines/qwen4/src/staging.cpp) and [scratch loan](../engines/qwen4/src/loan.cpp) → [SM86 fusion v2 kernels](../engines/qwen4/kernels/fused2-kernels.cuh). [The flake](../flake.nix) builds the overrides and exposes `LLAMA_SRC` inside `nix develop`.

**Last checks (22 December 2026):** `nix flake check` including the randomized loan test, exact seven-turn loan parity on CUDA, six live API checks, and a [pi coding session](serving.md#pi). Earlier: [repaired synthetic checker](archive/decode.md#synthetic-parity) matching 8,660,800 bytes across three builds, paired logits, full CUPTI profiles, short sessions and six live API checks. The Q8_0 trace confirmed both sparse kernels and 128 matching logit rows. Flake checks alone do not run CUDA.

## Optimization order

Keep **ISTA IQ3_XXS, Q8_0 PLE and plain high-effort decoding** as the primary serving configuration. XL cost more time and storage reads on the [paired HTTP workload](serving.md#quant-comparison); one solved math problem per quant is insufficient evidence of a quality gain. Use the 65,536 F16 profile for the baseline and the 262,144 Q8_0 profile for capacity. Report precision and batch boundaries: even enabling recurrent checkpoints can change greedy output.

1. **Persistent memory management.** Use the [agent benchmark](archive/agent.md) to measure fresh and warm turns separately. Budget VRAM after model, KV/index, recurrent state, scratch and desktop reserve; trade static suffix layers against flexible expert cache at equal total allocation. Track host file pages, anonymous RSS, swap, major faults and physical reads. Compare overlapping and disjoint host/GPU residency before adding a second host cache.
2. **Prefix reuse.** The [50K tool return](archive/agent.md#repository-results) evaluated 490 positions. Next test older edits, interruptions and reconnects. Compare recent and widely spaced checkpoints, then session persistence with model, template, KV type and prompt validation. Recheck restored answers against full prefill; include time and bytes spent saving state.
3. **Long contexts.** Replace repetitive recall with repository and tool transcripts, retrieval at multiple depths and follow-up generation. Profile sparse attention and the indexer separately. Investigate incremental KV allocation and lending unused space to evictable experts with guaranteed reclamation before context growth. Compare mixed precision against F16 on identical prefixes. The current planner reserves the full requested context at startup.
4. **Asynchronous expert loading.** Run hits while missing experts travel from storage through RAM to GPU. Use bounded queues, separate streams and events protecting slot reuse. Measure useful overlap, router readbacks and uninstrumented wall time, and preserve reduction order. Compare against direct uploads and adaptive hints; [pinned copies alone](archive/tuning.md#pinned-staging) did not demonstrate overlap.
5. **Speculation.** Resolve [verification and batch sensitivity](archive/tuning.md#correctness-64-coding-prefixes) before integrating DFlash2 or updated MTP into the server. Test teacher-forced near ties, sampling, rollback, EOG, tool boundaries and cancellation. Compare adaptive depth including fallback and switching overhead against plain with equal total VRAM. Count only committed target tokens.
6. **CUDA kernels.** Profile resident routes before specializing another kernel. IQ3_S led the [SM86 kernel ranking](archive/tuning.md#kernel-ranking-on-sm86) but was under 4% of instrumented wall time during paging. Prioritize measured stalls; check logits and end-to-end gains independently.

### Engineering targets

These are goals on this desktop, not forecasts. The table preserves the [post-shutdown baseline](host32.md#post-shutdown-200k-controls). Use the [latest matched plain controls](archive/wave5.md#complete-200k-answers) and a matched 12,387-token answer for new comparisons. Short and long rates count committed tokens. Rebaseline the historical cached-turn latency on 32 GB.

| Metric | Baseline | Next | Stretch |
|---|---:|---:|---:|
| Warm short decode, 3,400 MiB | 93.55 tok/s | 110 | 130+ |
| Warm 200K decode, 2,048 MiB | 62.20 tok/s | 75 | 100+ |
| Warm 200K prefill | 349.91 s (**140–141 s** opt-in) | 240 s | 150 s |
| Warm 200K HTTP through stop | 549.11 s | 405 s | 275 s |
| [Cached first output](archive/agent.md#placement-comparison), 37 evaluated after 4,400 reused | 486–729 ms on 16 GB | <200 ms | <100 ms |

Also target <2 s from launch through `/props` without shifting delay into the first response, and 300K+ useful context on real code and tools (the historical 300,076-token test used repetitive filler).

Report first visible content separately from reasoning, p95/p99 stream gaps (p95 goal <25 ms), prompt and generation duration, complete-answer time and failures. Repeat configurations in reversed order with matched requests, cache policy and output budgets. Compare common generated prefixes and label divergent paths. Admit a new default only after repeatable gains across tasks with adequate desktop headroom and unchanged correctness.

## Decisions so far

| Decision | Evidence and remaining uncertainty |
|---|---|
| Keep the pinned llama.cpp graph and SM86 plugin as a reference. | The 11,548 MiB routed pool alone exceeds VRAM. [CUPTI traces](archive/tuning.md#activity-tracing) showed no kernel/H2D overlap in the sampled windows. |
| Map the original files and gather lazy Q8_0 PLE rows. The server always demand-pages; `qwen` uses `--demand` to opt in. | [Runner startup](archive/experiments.md#1-first-touch): lower process wall time with identical outputs in the four-run test. Some I/O moved into prefill. |
| Use the 10/6/3/0 suffix search by default; offer dynamic-only placement for single-agent decode. | [Placement comparison](archive/decode.md): larger cache reduced recorded fills from 153.0 to 64.5 GiB per four-request process. Static layers still help imports and [under host memory pressure](archive/tuning.md#memory-limited-host). |
| Keep Rocket Lake IQ3_S VNNI opt-in. | [CPU checks](archive/benchmarks.md#cpu-kernel): revised reduction matched the tested logits. It helps only when CPU experts run. Revisit if concurrent CPU misses beat uploading weights. |
| Use target sampling with recurrent rollback for MTP and DFlash2. | [Long runs](archive/experiments.md#5-longer-answers-with-natural-stopping): depth 3 gained 14.4% on two requests at equal **expert cache**. The plain decoder can spend the draft VRAM on more experts. Batched logits differ; a suffix test and two good answers cannot establish quality parity. |

## Other workstreams

The [multi-slot server](archive/parallel.md) supports two or four separate histories, including cancellation with an active peer. Two short streams delivered 83 combined tok/s and four delivered 86. [Two independent 230K histories](archive/parallel.md#independent-long-histories) passed synthetic recall with Q4_0 KV. Next let each agent choose its own files, searches and tests on a multi-file change. Compare Q4_0 and Q8_0 on matched histories where both fit, then test deeper independent exploration. Measure correct edits, reasoning, tool replay and time through passing tests. [One prefill for both slots](archive/parallel.md#load-a-common-repository-once) is optional when the initial context happens to match. For [staggered requests](archive/parallel.md#staggered-requests), deferring a large import protects the active stream but delays the importer.

The [50K code and routing tests](archive/agent.md#short-turns-and-sustained-code) split the 33-position follow-up into 2 + 27 + 4. Earlier CUDA offload helped the middle batch; sustained coding decode stayed near 68 committed tok/s with automatic placement. Keep the thresholds experimental. The [repair benchmark](archive/repair.md) found large savings on one recurring validation bug, but forcing a single replacement for multiple failures hit the output limit. Next test a different coding task with independent failure modes and real edit-tool arguments. Compare time to a checked result, raw format, older rewinds and actual batch widths around 8, 16 and 32. Then repeat on larger real histories with the long profile. Keep lifecycle and routing outside inference.

On the measurement host use the [agent report check](archive/agent.md#reproduce-and-check), `python3 engines/qwen4/bench/audit_server.py` for [HTTP evidence](serving.md#hardware-results) and `python3 engines/qwen4/bench/audit.py` for [runner controls](archive/tuning.md#checking-the-original-run-records).

## Additional controls and research

- Compare multiple seeds and unfamiliar coding, math and prose tasks against Magnitude plain and auto with matching prompts and sampling. Magnitude IDs remain unverified. Check actual draft selection and distinguish client and server timing.
- Replay verification batches under 16 and 32 GB budgets. Compare per-layer admission, bypass for transient experts, selective readahead, miss cost per byte and CPU misses in parallel with uploads. The [first predictor](archive/benchmarks.md#routing-simulation) failed to save enough traffic. Separate random PLE reads from bulk expert I/O. Label simulations; use read-only storage probes.
- Keep [NemoChonk Nano](research.md#nemochonk-nano) exploratory. Verify MXFP4 math, actual placement, feature taps and rollback on a newer graph before a full run.
