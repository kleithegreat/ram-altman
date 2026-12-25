# Inference roadmap

Current state and planned work only. Finished work belongs in the guides and [`results/`](../results); history is in the [index](INDEX.md#archive).

## Resume here

**25 December 2026.** Primary: make [NemoChonk Nano](nemochonk-tuning.md) fast and reliable at **occupied** long contexts, including follow-ups. [Qwen4 is retired](archive/qwen4-roadmap.md).

| NemoChonk now (`GSQ-RCO-IQ2_S`) | Import | Decode | Follow-up starts in |
|---|---:|---:|---:|
| 50K prompt, 65,536 slot | 26 s | 61–66 tok/s | 0.3–0.4 s |
| 100K prompt, 131,072 slot | 65 s | 53–55 tok/s | 0.3–0.4 s |
| 180K prompt, 204,800 slot | 139 s | 41–43 tok/s | 0.3–0.5 s |

`GSQ-RCO-IQ2_S` `e9144389…`, engine `e251ff1f` plus [our patches](../engines/nemochonk/README.md) (`0001`–`0014`), embedded template, no PLE or speculation, Q8_0 KV, temperature 1 / top-p 1 / top-k 40 / min-p .005. Measured with `gpu_unlock` off, 3200 MT/s memory, a 320 W limit and no clock cap; 50K/100K are single seed-42 sessions, 180K is seeds 42–45 ([table](nemochonk-tuning.md#smaller-experts-gsq-rco-iq2_s)). `UD-Q2_K_XL` remains opt-in via `--quant UD-Q2_K_XL` (180K: 166 s, 37–40 tok/s, 4/4).

**Default:** `GSQ-RCO-IQ2_S` with **Vibe 3.2.2**. Combined across 12 matched graded runs per quant, both are 11/12 (IQ2_S 8/8 coding + 3/4 180K; UD-Q2_K_XL 7/8 coding with 2 timeouts + 4/4 180K). IQ2_S is +20% faster per token at 65K (73.4 vs 61.2 tok/s), +16% faster on 180K import, +8% faster on 180K decode, and leaves ~0.9 GiB more VRAM headroom. Autolith 0.78.0 passed 1/8 with 8/8 timeouts ([harness results](long-agent.md#coding-tasks-in-two-harnesses)).

**Next:** item 1 of the [planned work](#planned-work) (more expert slots in memory).

**GPU queue open at the owner's request, 24 December, 14:03,** at stock limits and 3200 MT/s after the [eighth reset](host32.md#abrupt-resets). The next reset stops the queue. None in the 50 runs since (20 sessions on 24 December, 6 at 180K and 24 coding runs on 25 December).

## Planned work

In priority order; the [optimization order](#optimization-order) and [adaptive orchestration](#adaptive-orchestration) sections hold the reasoning. Remove an item when its result is in `results/` and the relevant guide.

1. **More expert slots in memory.** The [ranked pool](nemochonk-tuning.md#ranking-the-pool) and the [RAM target](nemochonk-tuning.md#ram-target) are done. Still open: the read-ahead ring during replies, and VRAM copies that the pool also holds. The kernel's memory compaction uses about 2% of the CPU in some sessions; `vm.watermark_boost_factor=0` is untested and needs sudo. *Done when* a paired session decodes faster without swapping, or each source is rejected.
2. **Adaptive orchestration.** Follow the [decision table](#adaptive-orchestration): log pool waits and borrowed slots per turn first, then shadow-score policies. *Done when* a policy beats the best fixed setting on held-out sessions, or is rejected.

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
