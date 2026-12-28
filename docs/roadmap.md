# Inference roadmap

Current state and planned work only. Finished work belongs in the guides and [`results/`](../results); history is in the [index](INDEX.md#archive).

## Resume here

**28 December 2026.** Primary: [NemoChonk Nano](nemochonk-tuning.md) decode speedups (Waves 1–4, patches `0018`–`0022`), safe VRAM reclamation, and extended `--long` calibration (`786,432` on default `GSQ-RCO-IQ2_S`, `Q8_0` KV) are **complete and verified**. [Qwen4 is retired](archive/qwen4-roadmap.md).

| NemoChonk now (`GSQ-RCO-IQ2_S`, `Q8_0` KV) | Import | Decode | Follow-up starts in |
|---|---:|---:|---:|
| 50K prompt, `65,536/6144` slot | 25.5 s | **72.2–78.3 tok/s** | 0.3–0.4 s |
| 100K prompt, `131,072/4096` slot (pre-`0015`) | 64.5 s | 53–55 tok/s | 0.3–0.4 s |
| 180K prompt, `204,800/4096` slot | **131.3 s** | **68.3–72.5 tok/s** | 0.3–0.4 s |
| 500K prompt, `524,288/2048` slot (`95.4%` full) | 705.7 s (11.8 m) | **59.9–62.3 tok/s** | 0.4–0.5 s |
| 625K prompt, `655,360/2048` slot (`95.4%` full) | 1,059 s (17.6 m) | **56.1–59.3 tok/s** | 0.4–0.5 s |
| 688K prompt, `720,896/1024` slot (`95.4%` full) | 1,583 s (26.4 m) | **54.1–57.1 tok/s** | 0.4–0.6 s |
| **752K prompt, `--long` (`786,432/512`, `95.6%` full)** | 3,203 s (53.4 m) | **49.0–54.4 tok/s** | 0.5–0.6 s |

`GSQ-RCO-IQ2_S` `e9144389…`, engine `e251ff1f` plus [our patches](../engines/nemochonk/README.md) (`0001`–`0022`), embedded template, no PLE or speculation, Q8_0 KV, temperature 1 / top-p 1 / top-k 40 / min-p .005. Defaults: `GUESS=16`, `PREFETCH=3`, `HOST_WHOLE=6`, `HOST_WHOLE_LAYER=1`, `TURN_STATS=1`, `ADAPT=1`, `LLAMA_NEMOCHONK_SPARSE_VEC=1`, `LLAMA_NEMOCHONK_COMPACT_MASK=1`, `LLAMA_NEMOCHONK_FAST_INDEXER=1`, `LLAMA_NEMOCHONK_SPARSE_VEC_FFS=1`, `LLAMA_MOE_CACHE_PINNED_IDS=1`, `LLAMA_MOE_CACHE_SPLIT_DMA=1`. Measured with `gpu_unlock` off, 3200 MT/s memory, a 320 W limit, no clock cap, fresh server with OS cache retained, `swap=0`, and `min_free_mib >= 581` across all 50K–752K runs ([reclaimed](../results/nemochonk-reclaimed.jsonl), [extended calibration](../results/nemochonk-long-calibration.jsonl), [CUPTI profiles](../results/nemochonk-decode-profile.jsonl)). `--long` sets `786,432` for `GSQ-RCO-IQ2_S` (`256` fallback down to `9,502 MiB` free VRAM), `720,896` for `--uncensored`, and `524,288` for `--quant UD-Q2_K_XL` (180K control: 166 s, 37–40 tok/s, 4/4). All 7/7 extended runs (`524K`–`786K`, including `786K` seeds 42 & 44 and reversed-order `720K`/`655K` controls) passed deep recall, 11/11 repair on the first try, and rewind.

**Default:** `GSQ-RCO-IQ2_S` with **Vibe 3.2.2**. Combined across 12 matched graded runs per quant (pre-Wave-1), both are 11/12 (IQ2_S 8/8 coding + 3/4 180K; UD-Q2_K_XL 7/8 coding with 2 timeouts + 4/4 180K). IQ2_S is +20% faster per token at 65K (73.4 vs 61.2 tok/s pre-Wave-1), +16% faster on 180K import, +8% faster on 180K decode, and leaves ~0.9 GiB more VRAM headroom. Autolith 0.78.0 passed 1/8 with 8/8 timeouts ([harness results](long-agent.md#coding-tasks-in-two-harnesses)).

**Next:** Ready for daily use. Optional follow-ups are in [Planned work](#planned-work).

**GPU queue open at stock 320 W / 3200 MT/s (`gpu_unlock` off).** On 28 December the owner confirmed past abrupt resets were likely the old power strip (no longer in use, no issues since). Stop the queue on any new reset or hardware fault. Zero resets across all sessions since reset 8 (including Waves 1–5 and 7/7 extended `524K`–`786K` runs through 28 December).

## Planned work

In priority order; the [optimization order](#optimization-order) and [adaptive orchestration](#adaptive-orchestration) sections hold the reasoning. Remove an item when its result is in `results/` and the relevant guide.

1. **Optional: 3rd seed (`seed=43`) at `786,432` and live checks for `--uncensored` (`720,896`) / `UD-Q2_K_XL` (`524,288`) caps.** Verify `524K` tightened `width=2048` margin live (covered by math and `655K` `seed=42`).
2. **Optional: re-measure 100K (`131,072`) and full Vibe coding matrix** on `0001`–`0022` with reclaimed VRAM margins.
3. **Optional: kernel compaction & further `M1big`/dense decode ideas.** Check `vm.watermark_boost_factor=0` (needs sudo; avoids ~10% `kcompactd0` spikes when `pool_mib` leaves <100 MiB headroom). Note `reclaimed-180k` CUPTI shows `kernels=11.40 ms/tok`, `big H2D=8.97 ms` (6.95 ms overlapped), `idle=1.97 ms` — remaining large gains would need smaller weights or speculation.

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
