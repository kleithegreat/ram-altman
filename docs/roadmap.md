# Inference roadmap

Current state and planned work only. Finished work belongs in the guides and [`results/`](../results); history is in the [index](INDEX.md#archive).

## Resume here

**24 December 2026.** Primary: make [NemoChonk Nano](nemochonk-tuning.md) fast and reliable at **occupied** long contexts, including follow-ups. Secondary: [Nemotron Labs Cascade 3 30B A3B](cascade.md) for agent workflows only. [Qwen4 is retired](archive/qwen4-roadmap.md).

| NemoChonk now | Import | Decode | Follow-up starts in |
|---|---:|---:|---:|
| 50K prompt, 65,536 slot | 37 s | 35–46 tok/s | 0.4–0.5 s |
| 100K prompt, 131,072 slot | 86 s | 31–41 tok/s | 0.4–0.5 s |
| 100K prompt, 204,800 slot | 99 s | 28–38 tok/s | 0.4–0.6 s |
| 180K prompt, 204,800 slot | 206 s | 26–30 tok/s | 0.4–0.6 s |

[One session each](long-agent.md#50k-to-180k-sessions): UD-Q2_K_XL `230bd636…`, engine `e251ff1f` plus [our patches](../engines/nemochonk/README.md), embedded template, no PLE or speculation, Q8_0 KV, temperature 1 / top-p 1 / top-k 40 / min-p .005, seed 42. Measured with `gpu_unlock` off, 2133 MT/s memory, a 180 W limit and a 1,440 MHz clock cap, so they are provisional: re-measure after a host setting changes. Cascade has no speed baseline.

**Next:** the first open item under [Planned work](#planned-work).

**GPU queue open, with care.** The host [reset twice](host32.md#abrupt-resets) on 24 December. Since the move to a wall outlet and a 1,440 MHz clock cap it has not. Set both limits after every boot; another reset stops the queue.

## Planned work

In priority order; the [optimization order](#optimization-order) and [adaptive orchestration](#adaptive-orchestration) sections hold the reasoning. Remove an item when its result is in `results/` and the relevant guide.

1. **Pool size.** Imports are now close to what the SSD can deliver, so the host pool decides their speed: each GiB not in it is read again for every batch. Measure how much import and decode lose with a smaller pool that leaves more RAM to the desktop, and whether anything larger fits without swapping. *Done when* each slot's default is backed by a paired run.
2. **First reply after an import.** It decodes 10–25% slower than later ones, because the import overwrites the borrowed slots. Test refilling them from the pool with the most used experts before the first token. *Done when* paired sessions show a gain, or it is rejected.
3. **Adaptive orchestration.** Follow the [decision table](#adaptive-orchestration): log pool waits and borrowed slots per turn first, then shadow-score policies. *Done when* a policy beats the best fixed setting on held-out sessions, or is rejected.
4. **Cascade 3, agent work only.** [IQ4_NL](cascade.md#180-w-cache-comparison--23-december) passed retrieval at 3072 MiB but hit the token cap before calling the tool at 4864. Explain the divergence, then compare Q5_0 at the passing budget.

## Optimization order

1. **NemoChonk first.** Separate the cost of reserving 205K from processing 100K and 180K real inputs. At each depth record initial import, tool round trip, cached continuation, then exercise cancellations, edits and reconnects. Preserve space for reasoning and tool results. Move beyond 205K only after demonstrating useful completion, memory margin and prefix reuse. Profile depth-dependent attention/indexing vs expert transfer, storage misses and prompt recomputation before changing kernels.
2. **Adaptive orchestration.** Compare the policy below to the best fixed configuration at equal context, reserve, quality and cache state. A running desktop matters; count host reads, pressure and interactive stalls, not just GPU utilization.
3. **Cascade agents.** Screen actual tensor layouts first, then one reference quant on stock upstream. Validate template, tool calls, reasoning retention, checkpoint rollback and grading before comparing quantizations or porting patches. Compare on the same tasks and output budgets, including deep follow-ups. No standalone chat or short decode leaderboard.

## Adaptive orchestration

Carry forward the [original design](archive/orchestrator.md#rules), not its Qwen-specific memory allocator. Observe often; change settings only where safe.

| Decision point | Current NemoChonk behavior | Next test |
|---|---|---|
| Startup | [Opt-in `--budget`](nemochonk-tuning.md#experimental-budget-admission) selects a known tuple by requested total positions and gates the pool on available RAM | Verify actual allocations. Compare large pool vs off; add measured GPU reserve checks. Never silently reduce context. |
| Prompt → generation → tool return | Multiple expert groups already borrow compute scratch | Measure actual borrowed slots per group, revocation, PCIe bytes and recovery after a large append. Check that budget and actual allocation agree. |
| Per turn | [Agent gate](long-agent.md) records prefill, reuse, decode, gaps, reads and optional outside load | Add deltas for pool waits, hit/miss bytes, useful vs wasted prefetch and device transfers. No new stream sync or prompt logging. Time telemetry on/off. |
| During generation | Fixed prefetch and router guess limits | Shadow-score 0/1/2 uploads and read depth by rolling windows. Only trial changes at safe lookup boundaries with hysteresis, cooldown and fallback. Test byte parity including cancellation. |
| Across sessions | No learned controller yet | Fit costs by machine, model hash, engine, placement, context depth, phase and cache warmth. Validate on held-out sessions, including desktop pressure. Keep a fixed mode and reset on version changes. |

Require predicted savings **greater than switching cost plus uncertainty**. Compare counterfactual replay with live counters first; Qwen's route replay does not model NemoChonk's pool or bulk prefill. Reject policies that lose to strong fixed rules. Never let desktop load change precision, routing math, template, reasoning or sampling mid-request. Width, fusion, checkpoint policy and speculation need separate numerical and quality gates. Reusing reserved scratch does not give VRAM back to the desktop.

## GPU queue

One model process at a time across all engines, including startup and smoke tests; the launchers share a lock. Stop other model servers including Magnitude, keep the desktop quiet, and never time anything during builds, downloads, benchmarks or stress tests. Stay within the [9.5 GiB VRAM target](long-agent.md#vram-target).

Order for a new build or model: smoke → 50K → 100K → 180K → the A/B that tests its bottleneck. Review each session before the next. Before switching models, stop the server, confirm GPU and host memory are free and check for new kernel errors. Keep failed runs for triage; a failed gate stops the queue.

## Engineering targets

Rank by successful task completion and wall time through the last correct answer, including retries. Report first output vs visible content, p95/p99 streaming gaps, evaluated vs reused tokens, committed decode rate, read bytes, faults, swap, minimum free VRAM/RAM and failure counts. Capture model revision, template hash, engine build, context, width, KV, sampling, speculation and cache warmth. Compare multiple seeds and reversed run order. Shorter sampled reasoning is not an engine speedup. Retain compact audited summaries in `results/` and keep raw output in ignored `build/`.
