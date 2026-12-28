# Inference roadmap

Current state and planned work only. Finished work belongs in the guides and [`results/`](../results); history is in the [index](INDEX.md#archive).

## Resume here

**28 December 2026.** Primary: push [NemoChonk Nano](nemochonk-tuning.md) prefill and decode speed further across an autonomous multi-wave run through **12:00 AM EST (29 December 2026)**. Waves 1–4 (patches `0001`–`0022`), safe VRAM reclamation, and extended `--long` calibration (`786,432` on default `GSQ-RCO-IQ2_S`, `Q8_0` KV) are complete and verified. [Qwen4 is retired](archive/qwen4-roadmap.md).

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

**Next:** Execute Waves 6–9 (and stretch Wave 10) per GPT-6.3 Astra's roofline and agentic timeline audit; see [Planned work](#planned-work).

**GPU queue open at stock 320 W / 3200 MT/s (`gpu_unlock` off).** On 28 December the owner confirmed past abrupt resets were likely the old power strip (no longer in use, no issues since). Stop the queue on any new reset or hardware fault. Zero resets across all sessions since reset 8 (including Waves 1–5 and 7/7 extended `524K`–`786K` runs through 28 December).

## Planned work

Ordered per GPT-6.3 Astra's 28 December roofline and agentic timeline calibration (`#1 → #2 → #4 → #5 → #3`; projections, not measurements). Remove an item when its result is in `results/` and the relevant guide.

1. **Wave 6 (`#1`, ~45–90 m agentic) — Enable `w=512` bulk-prefill read-ahead, pool adoption, and `EARLY_UPLOAD=1`.** Lower hardcoded `>= 1024` gates in `llama-moe-cache.cpp` (lines 1485, 1491, 3417, 4697) via `LLAMA_MOE_CACHE_BULK_MIN_TOKENS=512` to fix `5.73 TB` unassisted reads (`ra=(0/0/0)`) at `786,432/512`. Target: **−500 to −1,100 s** at 752K (`53.4 → 35–45 min`).
2. **Wave 7 (`#2`, ~1.5–3 h agentic) — Shrink `786,432/1024` compute scratch by ~200–350 MiB** (or windowed layer-major expert reuse) to unlock native `width=1024` at `786,432` (`786432/1024` already has `free=590 MiB` at `cache=512`, `compute=1702 MiB`). Target: **−300 to −700 s additional** at 752K.
3. **Wave 8 (`#4`, ~2.5–5 h agentic) — Decode speedups (same `GSQ-RCO-IQ2_S`, `Q8_0` KV, no speculation):** 3-stream HC/norm/router fusions (`mul_mat_small_k`, `k_argsort_rank`, shared `quantize_q8_1`), dominant GEMV tuning (`IQ3_S`/`IQ2_S`, `408 MiB` `IQ4_XS` output head, `Q8_0`), smarter H2D prefetch gating (`~35 MiB/tok` wasted prefetch at 180K), decode indexer / parallel radix threshold scan, and token-boundary / CUDA-graph replay audit. Target: **`85–95`** @ 50K, **`80–90`** @ 180K, **`69–78`** @ 500K, **`59–68 tok/s`** @ 752K.
4. **Wave 9 (`#5`, ~3–5 h agentic) — 4-head Tensor Core prefill `lightning-indexer` (`4q × 4h = 16` MMA rows) + fused/compacted exact radix top-k** (via GPT-6.3 Astra). Target: **−60 to −130 s** @ 500K, **−130 to −280 s** @ 752K.
5. **Wave 10 (`#3`, stretch/defer, ~4–8 h agentic) — True `D=256` sparse MMA prefill attention.** `fattn-mma-f16.cuh` currently sets `use_sparse=false` on prefill (~37 PFLOP dense vs ~0.20 PFLOP sparse at 752K). Target: **−130 to −260 s** @ 500K, **−300 to −600 s** @ 752K (high numerical-parity risk).
6. **Optional: 3rd seed (`seed=43`) at `786,432` and live checks for `--uncensored` (`720,896`) / `UD-Q2_K_XL` (`524,288`) caps.** Verify `524K` tightened `width=2048` margin live (covered by math and `655K` `seed=42`).
7. **Optional: re-measure 100K (`131,072`) and full Vibe coding matrix** on latest patches with reclaimed VRAM margins.
8. **Optional: kernel compaction (`vm.watermark_boost_factor=0`, needs sudo)** — avoids ~10% `kcompactd0` spikes when `pool_mib` leaves <100 MiB headroom.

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
