# Inference decisions and next experiments

Prioritize [persistent local serving](serving.md) for chat and agents on the i5-11400 / RTX 3080 10 GB / 16 GB host. Optimize time to a correct, complete answer across real turns. Measure committed target tokens, including thinking, alongside end-to-end time, time to first token and p95/p99 gaps. A shorter sampled trajectory is not an engine speedup. Keep a plain reference and reject changes that silently trade away reasoning, routing, precision or the requested sampling distribution.

## Resume here

**21 December 2026 · Wave 1 decode fusion landed; push past 100 tok/s.** `server-fused --decode` (`e10dabc`–`f9c201c`) fuses HC down, routed SwiGLU→Q8_1/down/reduction, and shared-expert + input Q8_1 sharing on top of `server-routed`. At dynamic-only **0 + 4,200 MiB**, it cut launches **2,079 → 1,605/step (−22.8%)**, standalone `quantize_q8_1` **321 → 83/step (−74.1%)**, and kernel union **7.280 → 6.785 ms/step (−0.495 ms)**, raising pooled warm short decode **89.99 → 92.93 committed tok/s (+3.27%)** (peak session **96.43**, repeated code **97.43**) despite 1.5 GB warm reads and 12.5k major faults. Same-plugin [`hc_import_diag.py`](decode.md#same-plugin-hc-import-diagnostic) ruled out an HC prefill regression (**7.32 s on vs 7.74 s off** at pos 1,184; `widths=1:672`). Host-only [`RAM_ASYNC_MOE=1`](decode.md#async-moe-upload-experiment-ram_async_moe1) achieved the first positive **`kernel_h2d_ns > 0`** (~8–10 µs/step) with byte-identical logits, but stays experimental (78.31 → 76.87 tok/s on `routed` 6+2,048).

**Baseline.** One IQ3_XXS slot, Q8_0 PLE, embedded Jinja, 65,536 F16 positions, high effort, temperature 1, top-k 20, top-p .95, min-p 0, no speculation. At 0 + 4,200 MiB, `backend-routed` → `backend-fused` matched all **512 FP32 logit rows byte-for-byte** (`5d659a98…`) and all 32 capped short IDs. On 50K repo (0 + 3,400 MiB), seed 42 clean reads improved **71.96 → 76.45 tok/s (+6.2%)**; seed 43 `repo-0` hit a 1.27 GB read / 1.25 GiB swap spike (65.74 vs 76.82). Sandbox grading matched prior runs (11/11 seed 43, 9/11 seed 42). Automatic `server-fused --decode` selected `static=0, cache=4,605 MiB` and passed all 6 live API checks + 8,749-token recall.

From the repo root on the measurement host, with the GPU idle:

```sh
git status -sb
mkdir -p build
nix build .#server-fused --builders '' -o build/server-fused
nix build .#server-routed --builders '' -o build/server-routed
build/server-fused/bin/ram-server --plan --decode
```

Check for `decode placement` and `static=0` in the plan and actual logs. If the planner reports [memory fallback](serving.md#single-agent-decode), check `grep MemAvailable /proc/meminfo` (minimum 12,800 MiB), cgroup limits and free VRAM. Benchmark scripts start their own servers; stop any manually launched server first.

### Next experiment (Wave 2 toward 105–120+ tok/s)

With **83 standalone `quantize_q8_1` calls** and **~1,605 launches/step** remaining, our Wave 1 decode graph audit ranked these high-ROI single-token targets on top of `backend-fused`:

1. **Re-benchmark `server-fused --decode` vs `server-hc` / `server-routed` at low page faults** (e.g. 0 + 4,400 MiB when OS cache is warm and `MemAvailable` > 13 GiB) to confirm crossing **100 committed tok/s** cleanly.
2. **Next small-kernel fusions (~500+ µs/step ceiling, preserve byte-exact FP32):**
   - `dsv4_hc_pre_f32` + `quantize_q8_1 [8,1,1]` (80 blocks, ~105 µs/step; retain FP32 output for `mul_mat_vec_f` readers).
   - Linear-attn `concat_cont` + `cpy_scalar` tail store (30 layers, ~122 µs/step) and `beta_sigmoid` + `alpha_biased` + softplus/GDN prologue (~100–120 µs/step).
   - `q_conv` / `k_conv` L2 norm → `ssm_conv+silu` or GDN prologue (60 calls, ~79 µs/step).
   - `build_norm_gated` (`ssm_norm` + `sigmoid*mul` + `[16,1,1]` Q8_1, 30 layers, ~86 µs/step).
   - `ffn_gate_inp` (`[256,1,1]`) + `ffn_gate_inp_shexp` (`[1,1,1]`) + `sigmoid` when `RAM_ASYNC_MOE=0` (~115 µs/step).
   - Dynamic `slot_map` lookup (`k_get_rows_float`, 40 calls at `0+4,400`, ~86 µs/step) folded into `ram_route_pack` prologue while keeping the scheduler copy callback attached.
3. **True async H2D overlap (Wave 2 of `RAM_ASYNC_MOE`):** Launch the independent `prefix` (`lookup` + shared/early work) **before** the host staging `memcpy` into pinned chunks, avoid breaking `fused`'s combined shared+routed matcher (overlap against cache hits or next layer's independent work instead), and compare direct vs pinned copy bandwidth on tight budgets (`6+2,048`, `10+800`).
4. **Adaptive speculation / incremental KV lending:** Once plain decode passes 100 tok/s, revisit updated Dec-7 ISTA MTP or upstream `858a5fe` DFlash2 with adaptive depth, and incremental KV lending for 200K+ decode (currently 14.7 tok/s vs 40+ goal).

**Code map.** [Launcher](../tools/serve) → [planner and embedded server](../src/server.cpp) → [lookup and upload hooks](../src/moe.patch) → [staging, readahead and async MoE](../src/staging.cpp) → [SM86 fusion kernels](../kernels/fused-kernels.cuh). [The flake](../flake.nix) builds the overrides and exposes `LLAMA_SRC` inside `nix develop`.

**Last checks:** `nix flake check`, 37 Python tests, C++ mock async DMA tests, `bench/fused.cpp` byte parity (1,310,888 FP32 values), 512-row server logit parity on `fused` and `RAM_ASYNC_MOE=1`, 6 live API checks + 8,749-token recall on `server-fused --decode` (`static=0, cache=4,605 MiB`), and Bubblewrap sandbox grading (11/11 seed 43, 9/11 seed 42). Flake checks alone do not run CUDA.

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
