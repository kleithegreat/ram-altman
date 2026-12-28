# Inference roadmap

Current state and planned work only. Finished work belongs in the guides and [`results/`](../results); history is in the [index](INDEX.md#archive).

## Resume here

**28 December 2026.** Primary: maximize [NemoChonk Nano](nemochonk-tuning.md) decode speed at short and occupied long contexts, then calibrate `--long` for `GSQ-RCO-IQ2_S` (`Q8_0` KV) to the longest verified context sustaining ≥30 committed tok/s when nearly full. [Qwen4 is retired](archive/qwen4-roadmap.md).

| NemoChonk now (`GSQ-RCO-IQ2_S`) | Import | Decode | Follow-up starts in |
|---|---:|---:|---:|
| 50K prompt, 65,536 slot | 26 s | 63–67 tok/s | 0.3–0.4 s |
| 100K prompt, 131,072 slot | 65 s | 53–55 tok/s | 0.3–0.4 s |
| 180K prompt, 204,800 slot | 140 s | 42–44 tok/s | 0.3–0.5 s |

`GSQ-RCO-IQ2_S` `e9144389…`, engine `e251ff1f` plus [our patches](../engines/nemochonk/README.md) (`0001`–`0017`), embedded template, no PLE or speculation, Q8_0 KV, temperature 1 / top-p 1 / top-k 40 / min-p .005. Defaults: `GUESS=16`, `PREFETCH=3`, `HOST_WHOLE=6`, `HOST_WHOLE_LAYER=1`, `TURN_STATS=1`, `ADAPT=1`. Measured with `gpu_unlock` off, 3200 MT/s memory, a 320 W limit and no clock cap; 100K is single seed-42 (pre-`0015`), 50K/180K updated with patches `0015`–`0017` ([details](nemochonk-tuning.md#what-did-not-help)). Under reduced desktop pools, adaptive guess backoff (`0017`) improves 50K decode **+6.5–9.7%** at 16 GiB and **+26.1–47.1%** at 12 GiB (−54–56% SSD reads) with zero full-pool regression. `UD-Q2_K_XL` remains opt-in via `--quant UD-Q2_K_XL` (180K: 166 s, 37–40 tok/s, 4/4).

**Default:** `GSQ-RCO-IQ2_S` with **Vibe 3.2.2**. Combined across 12 matched graded runs per quant, both are 11/12 (IQ2_S 8/8 coding + 3/4 180K; UD-Q2_K_XL 7/8 coding with 2 timeouts + 4/4 180K). IQ2_S is +20% faster per token at 65K (73.4 vs 61.2 tok/s), +16% faster on 180K import, +8% faster on 180K decode, and leaves ~0.9 GiB more VRAM headroom. Autolith 0.78.0 passed 1/8 with 8/8 timeouts ([harness results](long-agent.md#coding-tasks-in-two-harnesses)).

**Next:** Wave 1 is underway (fix `moe_read_ahead::quiesce()` queued-slot deadlock, baseline 50K/180K CUPTI decode timelines, and exact SM86 warp-ballot `sparse-vec` decode attention). See [Planned work](#planned-work) for Waves 1–5.

**GPU queue open at stock 320 W / 3200 MT/s (`gpu_unlock` off).** On 28 December the owner confirmed past abrupt resets were likely the old power strip (no longer in use, no issues since). Stop the queue on any new reset or hardware fault. None in the 162 runs between reset 8 and 25 December (20 sessions on 24 December; 6 at 180K, 24 coding runs, 17 slot A/B runs, 36 IQ2_S fixed-sweep runs, 9 turn-telemetry runs and 50 trace/whole-layer/adaptive/parity/Vibe runs on 25 December).

## Planned work

In priority order; the [optimization order](#optimization-order) and [adaptive orchestration](#adaptive-orchestration) sections hold the reasoning. Remove an item when its result is in `results/` and the relevant guide.

1. **Wave 1 — `quiesce()` deadlock fix, baseline CUPTI & exact SM86 `sparse-vec` decode attention.** Fix the queued-slot deadlock in `engines/nemochonk/src/llama-moe-read-ahead.h`, capture depth-resolved 50K/180K decode CUPTI timelines, and implement exact SM86 warp-ballot `sparse-vec` attention (`D=256`, `Q8_0`/`Q4_0`, 1 query, 1 sequence) via GPT-6.3 Astra with explicit precedence over sparse MMA. Gate on 0-byte synthetic parity, `0.0000` `dev/parity.py`, mirrored 50K/180K `long_agent.py` A/B, and post-`sparse-vec` 180K CUPTI.
2. **Wave 2 — Eliminate full `width × CTX` F16 causal mask.** Replace full GPU+host causal mask allocations with compact cell metadata / on-GPU tile generation and bound 2,048-token prefill tails to reclaim 1.2–1.6 GiB at 205K and 3–4+ GiB at 393K–524K.
3. **Wave 3 — Single-row `k=2048` radix top-k, packed selection bitset & 4-head indexer.** Re-rank using post-`sparse-vec` CUPTI; specialize single-row top-k + direct 32-bit bitset mask (16× smaller than F16) and single-query 4-head direct `Q8_0` lightning indexer via GPT-6.3 Astra.
4. **Wave 4 — All-context decode speedups.** Up-before-down async DMA pipeline + split host-pool readiness counters, SM86 NemoChonk GDP 3-step specialization + 3-stream HC + `ReLU²` softcap/`Q8_1` pack fusions via GPT-6.3 Astra, router-to-host pinned IDs, and per-layer adaptive GPU prefetch.
5. **Wave 5 — Extended `--long` calibration (`GSQ-RCO-IQ2_S`, `Q8_0` KV).** Measure worst-case buffer sizing (`dev/buffers`) and sweep `204,800 → 262,144 → 327,680 → 393,216 → 458,752 → 524,288 → [655,360]`, requiring ≥95% occupied context, ≥30 committed tok/s (target ≥33 tok/s headroom) across seeds/reversed order, ≥512 MiB free VRAM, 0 swap, and passing deep recall/repair/rewind; update `serve`, `test_serve.py`, `nemochonk-tuning.md` and this roadmap.
6. **Low-priority optional.** Kernel compaction check (`vm.watermark_boost_factor=0`, needs sudo; spikes ~10% `kcompactd0` only when `pool_mib` leaves <100 MiB headroom) and re-measuring 100K / full Vibe coding matrix.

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
