# Inference roadmap

Current state and planned work only. Finished work belongs in the guides and [`results/`](../results); history is in the [index](INDEX.md#archive).

## Resume here

**1 January 2027.** Primary: push [NemoChonk Nano](nemochonk-tuning.md) prefill and decode speed further while maintaining correct inference and safe hardware margins. Patches `0001`–`0039` (Waves 1–12: sparse VEC decode, compact masks, direct `Q8_0` indexer, split DMA, SM86 sparse MMA prefill, Tensor Core `16×64` prefill indexer, exact `softcap+relu_sqr`/`concat3`/GDN/router argsort/HC3 fusions, SM86 MMVQ & `IQ3_S`/`IQ3_XXS` MMQ unpack tuning, exact radix `top-k` through `512` rows, demand-first read-ahead, partial early down-expert upload using `ggml_gallocr` slack, prefill-only direct-layout SSM conv, `PREFETCH_CONF=0.75`, `131,072/6144` default, and **`--long = 851,968`**) are complete, packaged in `build/server-nemochonk`, and verified. All 9 depths through `880K` (`917,504/512`, `95.9%` full) passed `11/11` edit on the first try with `swap=0` and `min_free_mib >= 575` on `GSQ-RCO-IQ2_S` + `Q8_0` KV. [Qwen4 is retired](archive/qwen4-roadmap.md).

| NemoChonk now (`GSQ-RCO-IQ2_S`, `Q8_0` KV, `0001`–`0039`) | Import | Decode | Follow-up starts in |
|---|---:|---:|---:|
| **50K prompt, `65,536/6144` slot (`w12`)** | **20.24 s (`2,473 t/s`)** | **77.80–82.64 tok/s** | 0.26–0.34 s |
| **100K prompt, `131,072/6144` slot (`w12`)** | **38.00 s (`2,633 t/s`)** | **76.26–81.20 tok/s** | 0.27–0.36 s |
| **180K prompt, `204,800/6144` slot (`w12`)** | **70.64 s (`2,549 t/s`)** | **72.84–78.89 tok/s** | 0.27–0.38 s |
| **500K prompt, `524,288/6144` slot (`w12`, `95.4%` full)** | **244.42 s (`2,046 t/s`)** | **63.94–68.67 tok/s** | 0.34–0.45 s |
| **625K prompt, `655,360/4096` slot (`w12`, `95.4%` full)** | **359.72 s (`1,738 t/s`)** | **60.91–63.40 tok/s** | 0.37–0.48 s |
| **688K prompt, `720,896/2048` slot (`w12`, `95.5%` full)** | **567.33 s (`1,213 t/s`)** | **59.40–62.44 tok/s** | 0.35–0.45 s |
| **752K prompt, `786,432/2560` slot (`w12`, `95.6%` full)** | **561.30 s (`1,340 t/s`)** | **56.87–60.08 tok/s** | 0.37–0.48 s |
| **816K prompt, `--long` (`851,968/1536`, `w12`, `95.8%` full)** | **821.67 s (`993 t/s`)** | **54.99–57.75 tok/s** | 0.37–0.48 s |
| **880K prompt, `--context 917504` (`w=512`, stretch, `95.9%` full)** | **1,799.03 s (`489 t/s`)** | **53.08–56.06 tok/s** | 0.38–0.49 s |

`GSQ-RCO-IQ2_S` `e9144389…`, engine `e251ff1f` plus [our patches](../engines/nemochonk/README.md) (`0001`–`0039`), embedded template, no PLE or speculation, Q8_0 KV, temperature 1 / top-p 1 / top-k 40 / min-p .005. Defaults: `GUESS=6`, `PREFETCH=2`, `PREFETCH_CONF=0.75`, `HOST_WHOLE=6`, `HOST_WHOLE_LAYER=1`, `TURN_STATS=1`, `ADAPT=1`, `LLAMA_NEMOCHONK_SPARSE_VEC=1`, `LLAMA_NEMOCHONK_COMPACT_MASK=1`, `LLAMA_NEMOCHONK_FAST_INDEXER=1`, `LLAMA_NEMOCHONK_SPARSE_VEC_FFS=1`, `LLAMA_MOE_CACHE_PINNED_IDS=1`, `LLAMA_MOE_CACHE_SPLIT_DMA=1`, `LLAMA_MOE_CACHE_BULK_MIN_TOKENS=512`, `LLAMA_NEMOCHONK_INDEXER_SLICE_MIB=128`, `LLAMA_NEMOCHONK_SPARSE_PREFILL=1`, `LLAMA_NEMOCHONK_MMA_INDEXER=1`, `LLAMA_MOE_CACHE_FAST_RA=1`, `LLAMA_MOE_CACHE_PARTIAL_DOWN=1`. Wave 12 measured with **`gpu_unlock` on**, 3200 MT/s memory, 320 W limit, no clock cap, fresh server with OS cache retained, `seed=44`, `swap=0`, `min_free_mib >= 575`, and `11/11` edit on the first try across all 9 depths ([Wave 12](../results/nemochonk-wave12-final.jsonl), [Wave 10 long](../results/nemochonk-wave10-long.jsonl), [Wave 11](../results/nemochonk-wave11-final.jsonl), [Wave 9d](../results/nemochonk-wave9d-final.jsonl), [CUPTI profiles](../results/nemochonk-decode-profile.jsonl)). Post-`0039` `177K` CUPTI (`w12-0039-180k`, `204,800/6144`, `c=0.75`, `cache=1,792 MiB`): prefill `69.00 s` (`kern=61.04 s`, `h2d>=1M: 23.20 s / 510.4 GiB`, `h2d>64K: 31.74 s / 697.0 GiB`, `ra_wait=6.27 s`), decode `13.45 ms/tok` (`72.01 t/s`, `kern=9.88 ms/tok`, `big_h2d=6.61 ms/tok / 151.3 MiB/tok`, `both=4.52 ms/tok`, `idle=1.48 ms/tok`). `--long` sets **`851,968`** (`1536/1024/512`) for `GSQ-RCO-IQ2_S` (`917,504/512` remains available via `--context 917504` when free VRAM `>= 9,525 MiB`), `720,896` for `--uncensored`, and `524,288` for `--quant UD-Q2_K_XL` (180K control: 166 s, 37–40 tok/s, 4/4).

**Default:** `GSQ-RCO-IQ2_S` with **Vibe 3.2.2**. Combined across 12 matched graded runs per quant (pre-Wave-1), both are 11/12 (IQ2_S 8/8 coding + 3/4 180K; UD-Q2_K_XL 7/8 coding with 2 timeouts + 4/4 180K). IQ2_S is +20% faster per token at 65K (73.4 vs 61.2 tok/s pre-Wave-1), +16% faster on 180K import, +8% faster on 180K decode, and leaves ~0.9 GiB more VRAM headroom. Autolith 0.78.0 passed 1/8 with 8/8 timeouts ([harness results](long-agent.md#coding-tasks-in-two-harnesses)).

**Next:** Execute Wave 13+ optimizations based on GPT-6.3 Astra's review (`Launcher A` width calibration, `0040` sparse-prefill 512-row slicing + `Launcher B`, `0041`–`0042` RA instrumentation/scheduling, `0043` `32×64` indexer MMA, `0044` decode router/DMA decoupling, `0045` GDN pipeline, `0046`–`0048` decode indexer loads / MMQ / epilogue fusion); see [Planned work](#planned-work).

## Planned work

Updated 1 January 2027 after Waves 10–12 (`0001`–`0039`), `--long = 851,968` promotion, `917,504/512` stretch validation, and GPT-6.3 Astra's Wave 13+ review. Hardware/power triage is removed at the owner's direction (resets attributed to the wall outlet). Remove an item when its result is in `results/` and the relevant guide.

1. **Launcher A — Width calibration on unchanged `0039`:** Probe and validate wider `ov=1` profiles (`720,896/2560|3072|3584`, `655,360/4608|5120`, `786,432/2816|3072`, `851,968/1792|2048`) with live forward-pass peak VRAM and `long_agent.py` gates.
2. **`0040` + Launcher B — Sparse-prefill 512-query attention slicing:** Slice `n_tokens <= 2048` to 512-row chunks strictly for SM86 packed `Q8_0` sparse prefill (`0`-byte diff at equal width) to shrink packed-mask peak VRAM and unlock wider `851,968` / `786,432` / `917,504` profiles.
3. **`0041`–`0042` — Read-ahead attribution & nonblocking retirement/advance scheduling:** Host-only zero-sync counters for RA retirement wait, free-slot starvation, stale reads, demand latency, and shadow extra partial-down capacity; then nonblocking completed-upload retirement + bounded advance predicted reads prioritizing `partial.exact`.
4. **`0043` — SM86 `32×64` prefill indexer MMA:** Keep `16×64` for smaller/ragged slices; gate on `0`-byte diff, `0` spills, `0 MiB` extra VRAM, `>= 8%` kernel win across `524K–917K`.
5. **`0044` — Decode selected-ID readiness decoupling:** Deliver actual selected router IDs independently of next-layer guessed IDs so demand DMA starts earlier (`0 MiB` extra VRAM, `0.0000` parity, ABBA win).
6. **`0045` — Prefill GDN software pipeline:** Token `t+1` load pipelining, hoisted `expf`, incremental addressing (`0`-byte output + full persistent state, `0` spills, `>= 10%` kernel win, zero decode regression).
7. **`0046`–`0048` — Further kernel wins (gated):** Cooperative aligned 136-byte `Q8_0` decode indexer loads (`0046`), MMQ Y-load scheduling + `IQ2_S`/`IQ2_XS` unpack specialization at routed `J=30/40/50/120` (`0047`), and routed MMQ `softcap+relu_sqr` epilogue fusion (`0048`). Only pursue extra partial-down staging in unused up-copy ranges if `0041` proves `>= 256 MiB/batch` safe capacity.
8. **Final coverage:** Wave 13 multi-depth benchmarks (`50K`–`816K`, plus `880K` if widened), `180K` (and occupied `500K` if feasible) CUPTI profile, `--uncensored` (`720,896`) live check, and Vibe coding-harness matrix refresh.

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
