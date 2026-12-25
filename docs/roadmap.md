# Inference roadmap

Current state and planned work only. Finished work belongs in the guides and [`results/`](../results); history is in the [index](INDEX.md#archive).

## Resume here

**24 December 2026.** Primary: make [NemoChonk Nano](nemochonk-tuning.md) fast and reliable at **occupied** long contexts, including follow-ups. [Qwen4 is retired](archive/qwen4-roadmap.md).

| NemoChonk now | Import | Decode | Follow-up starts in |
|---|---:|---:|---:|
| 50K prompt, 65,536 slot | 28 s | 51–56 tok/s | 0.4–0.5 s |
| 100K prompt, 131,072 slot | 73 s | 45–49 tok/s | 0.4–0.5 s |
| 100K prompt, 204,800 slot | 80 s | 44–48 tok/s | 0.4–0.5 s |
| 180K prompt, 204,800 slot | 166 s | 38–40 tok/s | 0.4–0.5 s |

One session each ([first set](long-agent.md#50k-to-180k-sessions), [latest](nemochonk-tuning.md#smaller-experts-gsq-rco-iq2_s)): UD-Q2_K_XL `230bd636…`, engine `e251ff1f` plus [our patches](../engines/nemochonk/README.md), embedded template, no PLE or speculation, Q8_0 KV, temperature 1 / top-p 1 / top-k 40 / min-p .005, seed 42. Measured with `gpu_unlock` off, 3200 MT/s memory, a 320 W limit and no clock cap; re-measure after a host setting changes.

**Default:** UD-Q2_K_XL (kept until item 2 completes). At 180K across seeds 42–45, UD-Q2_K_XL is 4/4 and IQ2_S is 3/4, with IQ2_S 16% faster on import (mean 138.7 vs 165.7 s) and 8% faster on decode (mean 42.0 vs 38.8 tok/s).

**Next:** item 2 of the [planned work](#planned-work) (the 24 coding-task runs). The owner expects IQ2_S with Vibe to win; the measurements decide.

**GPU queue open at the owner's request, 24 December, 14:03,** at stock limits and 3200 MT/s after the [eighth reset](host32.md#abrupt-resets). The next reset stops the queue. None in the 26 sessions of 8K to 180K since (20 on 24 December, 6 on 25 December).

## Planned work

In priority order; the [optimization order](#optimization-order) and [adaptive orchestration](#adaptive-orchestration) sections hold the reasoning. Remove an item when its result is in `results/` and the relevant guide.

1. **Smaller experts: GSQ-RCO IQ2_S.** 180K multi-seed runs [done](nemochonk-tuning.md#smaller-experts-gsq-rco-iq2_s): UD-Q2_K_XL **4/4**, IQ2_S **3/4** (seed 42 failed recall; seeds 43–45 passed with 11/11 first-try repairs). IQ2_S imports in 138–140 s vs 166 s and decodes at 41–43 vs 37–40 tok/s. Next: the coding tasks of item 2. *Done when* the pass rates on both decide the default.
2. **Agent harness comparison,** requested by the owner. [Vibe or Autolith](long-agent.md#coding-tasks-in-two-harnesses): Vibe passed the only task run so far, Autolith ran out of time. Next: all four tasks with two seeds, both harnesses on IQ2_S, and Vibe on UD-Q2_K_XL as the quality control for item 1. *Done when* completed tasks, wall time, turns, tokens and prefix reuse are compared over the tasks and seeds.
3. **More expert slots in memory.** The [ranked pool](nemochonk-tuning.md#ranking-the-pool) and the [RAM target](nemochonk-tuning.md#ram-target) are done. Still open: the read-ahead ring during replies, and VRAM copies that the pool also holds. The kernel's memory compaction uses about 2% of the CPU in some sessions; `vm.watermark_boost_factor=0` is untested and needs sudo. *Done when* a paired session decodes faster without swapping, or each source is rejected.
4. **Adaptive orchestration.** Follow the [decision table](#adaptive-orchestration): log pool waits and borrowed slots per turn first, then shadow-score policies. *Done when* a policy beats the best fixed setting on held-out sessions, or is rejected.

## Optimization order

1. **NemoChonk first.** Separate the cost of reserving 205K from processing 100K and 180K real inputs. At each depth record initial import, tool round trip, cached continuation, then exercise cancellations, edits and reconnects. Preserve space for reasoning and tool results. Move beyond 205K only after demonstrating useful completion, memory margin and prefix reuse. Profile depth-dependent attention/indexing vs expert transfer, storage misses and prompt recomputation before changing kernels.
2. **Adaptive orchestration.** Compare the policy below to the best fixed configuration at equal context, reserve, quality and cache state. A running desktop matters; count host reads, pressure and interactive stalls, not just GPU utilization.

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
