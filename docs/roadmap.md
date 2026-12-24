# Inference roadmap

## Resume here

**23 December 2026.** Primary: make [NemoChonk Nano](nemochonk-tuning.md) fast and reliable at **occupied** long contexts, including follow-ups. Secondary: [Nemotron Labs Cascade 3 30B A3B](cascade.md) for agent workflows only. [Qwen4 is retired](qwen4-roadmap.md); its code, measurements, decisions and uncompleted ideas remain as references. No weight dependency on it for either active track.

**GPU queue open only with `gpu_unlock` off.** [Five abrupt resets](host32.md#unexplained-reset--23-december-2026) all had it on; 29 of 29 repeat launches passed with it off at 2133 MT/s and 180 W. The host configuration now makes it a separate boot entry, which takes effect once that configuration is rebuilt and booted, so still check `journalctl -k -b | grep 'gpu_unlock: unlocked'` is empty before each queue. Memory speed and power limit are still reduced: treat speeds measured now as provisional, not new baselines.

**Host:** i5-11400, RTX 3080 10 GB, 32 GB DDR4-3200. Target [**9.5 GiB total VRAM**](long-agent.md#vram-target) including desktop and driver across both active engines. Stop other model servers including Magnitude, keep the desktop quiet and run **one model process at a time**, including startup and smoke tests. Never overlap timings with builds, downloads, other benchmarks or stress tests. Preserve failed runs for triage.

**Baseline:** tuned NemoChonk `UD-Q2_K_XL`, `230bd636…`, patched `e251ff1f`, embedded template, no PLE, one 65,536 Q8_0 slot, width 4096, no speculation, temperature 1 / top-p 1 / top-k 40 / min-p .005 / seed 42. [Recorded session](nemochonk-tuning.md#checks): 49,845-token import at ~1,001 prompt tok/s, 57.1 committed tok/s answering and 54.2 on a cached follow-up, vs 64.0 on short code. The 131,072 and 204,800 profiles have only been measured with the unlock off at reduced memory speed and power. Cascade has no local inference baseline.

**Next:** the first open item under [Planned work](#planned-work).

## Planned work

In priority order; the [optimization order](#optimization-order) and [adaptive orchestration](#adaptive-orchestration) sections hold the reasoning. Remove an item when its result is in `results/` and the relevant guide.

1. **Overlap expert uploads with compute during import.** With [smaller scratch](nemochonk-tuning.md#scratch) and [read-ahead](nemochonk-tuning.md#read-ahead), 100K at 204,800 imports in 114 s and 180K in 232 s, now mostly uploads and compute in turn. First profile that split; then test whether uploads can overlap compute within the scratch. *Done when* the split is recorded and the overlap is either adopted with identical greedy output or rejected with numbers.
2. **Pool size and width after read-ahead.** Imports wait only 12–24 s for reads at 100K, so a smaller pool may cost little and leave more RAM. Also measure width 6144 at 131,072, which the launcher refuses today for leaving under 512 MiB of cache. *Done when* each slot's default is backed by a paired run.
3. **Trace why the [cache size changes logits](nemochonk-tuning.md#scratch).** The original engine does it too and turning fusion off does not remove it. *Done when* the responsible operation is named, and it is either fixed or documented as harmless.
4. **Adaptive orchestration.** Follow the [decision table](#adaptive-orchestration): log pool waits and borrowed slots per turn first, then shadow-score policies. *Done when* a policy beats the best fixed setting on held-out sessions, or is rejected.
5. **Cascade 3, agent work only.** [IQ4_NL](cascade.md#180-w-cache-comparison--23-december) passed retrieval at 3072 MiB but hit the token cap before calling the tool at 4864. Explain the divergence, then compare Q5_0 at the passing budget.
6. **Sparse attention kernel for NemoChonk**, only if profiling in item 1 shows attention matters. Upstream's was [4% faster on import but not repeatable](nemochonk-tuning.md#scratch). Any new kernel is written by a GPT-6.3 Astra subagent.

### Repository layout (proposed, not started)

Independent of the list above; each step is its own commit.

1. **Split `engine.patch`.** Move the two new headers (`llama-moe-host-pool.h`, `llama-moe-read-ahead.h`) to `engines/nemochonk/src/` as ordinary files. Turn the edits to upstream files into a short numbered series, one concern each: CUDA kernels, allocator and scheduler, expert cache, read-ahead hooks, NemoChonk graph. *Done when* the patched source tree is byte-identical to today's, which means no new GPU validation.
2. **Track the development loop.** The build, export, parity, session and read-ahead stress scripts exist only in ignored `build/`. Move the useful ones to `engines/nemochonk/dev/` and add an engine README covering files, invariants and required checks.
3. **Group by engine.** Move launchers, engine-specific benchmarks and tests beside their engine, keep only shared ones in `bench/` and `tools/`, and split `flake.nix` per engine. Qwen4 code moves but is not deleted; fix the links to it.
4. **Separate state from history in the docs.** Keep the roadmap to current state and planned work, retire its finished preparation lanes, and update the README's old long-context claims.

## Optimization order

1. **NemoChonk first.** Separate the cost of reserving 205K from processing 100K and 180K real inputs. At each depth record initial import, tool round trip, cached continuation, then exercise cancellations, edits and reconnects. Preserve space for reasoning and tool results. Move beyond 205K only after demonstrating useful completion, memory margin and prefix reuse. Profile depth-dependent attention/indexing vs expert transfer, storage misses and prompt recomputation before changing kernels.
2. **Adaptive orchestration.** Compare the policy below to the best fixed configuration at equal context, reserve, quality and cache state. A running desktop matters; count host reads, pressure and interactive stalls, not just GPU utilization.
3. **Cascade agents.** Screen actual tensor layouts first, then one reference quant on stock upstream. Validate template, tool calls, reasoning retention, checkpoint rollback and grading before comparing quantizations or porting patches. Compare on the same tasks and output budgets, including deep follow-ups. No standalone chat or short decode leaderboard.

## Adaptive orchestration

Carry forward the [original design](orchestrator.md#rules), not its Qwen-specific memory allocator. Observe often; change settings only where safe.

| Decision point | Current NemoChonk behavior | Next test |
|---|---|---|
| Startup | [Opt-in `--budget`](nemochonk-tuning.md#experimental-budget-admission) selects a known tuple by requested total positions and gates the pool on available RAM | Verify actual allocations. Compare large pool vs off; add measured GPU reserve checks. Never silently reduce context. |
| Prompt → generation → tool return | Multiple expert groups already borrow compute scratch | Measure actual borrowed slots per group, revocation, PCIe bytes and recovery after a large append. Check that budget and actual allocation agree. |
| Per turn | [Agent gate](long-agent.md) records prefill, reuse, decode, gaps, reads and optional outside load | Add deltas for pool waits, hit/miss bytes, useful vs wasted prefetch and device transfers. No new stream sync or prompt logging. Time telemetry on/off. |
| During generation | Fixed prefetch and router guess limits | Shadow-score 0/1/2 uploads and read depth by rolling windows. Only trial changes at safe lookup boundaries with hysteresis, cooldown and fallback. Test byte parity including cancellation. |
| Across sessions | No learned controller yet | Fit costs by machine, model hash, engine, placement, context depth, phase and cache warmth. Validate on held-out sessions, including desktop pressure. Keep a fixed mode and reset on version changes. |

Require predicted savings **greater than switching cost plus uncertainty**. Compare counterfactual replay with live counters first; Qwen's route replay does not model NemoChonk's pool or bulk prefill. Reject policies that lose to strong fixed rules. Never let desktop load change precision, routing math, template, reasoning or sampling mid-request. Width, fusion, checkpoint policy and speculation need separate numerical and quality gates. Reusing reserved scratch does not give VRAM back to the desktop.

## Next wave: ownership and dependencies

| Lane | Ready in parallel during preparation | Handoff |
|---|---|---|
| A · NemoChonk | Audit host admission, instrument pool/borrow counters, design fixed-vs-adaptive A/B | Freeze one build and a control before timing |
| B · Agent evaluation | Offline fixture and SSE tests; add sandboxed, graded edits, stale-file traps, retries and rewind checks | Freeze inputs, expected results and caps before comparing models |
| C · Cascade | Header, tokenizer and template review; check hybrid state, parser and cache paths on stock pin | Pick one quant; stage and verify it outside timing windows |
| D · Single GPU owner | No parallel model jobs | Serial order: NemoChonk smoke → capacity pair → depth ladder → bottleneck-specific A/B → Cascade smoke → agent ladder → second quant if justified |

Between runs review evidence before escalating. During timing, other lanes pause local work. Stop the server, confirm GPU/host memory is back and check for any new errors before switching. A failed gate goes back to its owner; do not automatically start the next job.

### Engineering targets

Rank by successful task completion and wall time through the last correct answer, including retries. Report first output vs visible content, p95/p99 streaming gaps, evaluated vs reused tokens, committed decode rate, read bytes, faults, swap, minimum free VRAM/RAM and failure counts. Capture model revision, template hash, engine build, context, width, KV, sampling, speculation and cache warmth. Compare multiple seeds and reversed run order. Shorter sampled reasoning is not an engine speedup. Retain compact audited summaries in `results/` and keep raw output in ignored `build/`.
