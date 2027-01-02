# Inference roadmap

Current state and planned work only. Finished work belongs in the guides and [`results/`](../results); history is in the [index](INDEX.md#archive).

## Resume here

**1 January 2027 (Wave 13 in progress).** Primary: push [NemoChonk Nano](nemochonk-tuning.md) prefill and decode speed further while maintaining correct inference and safe hardware margins. Patches `0001`–`0042` are committed on `main` (`6094003`): Wave 13 landed Launcher A (`720,896/3072`, `464.32 s`, `-103.01 s` / `1.222×`), Patch `0040` (sparse-prefill-only 512-query attention slicing below `2048`, `0.0000` parity at `204800/2048`), Launcher B (`--long = 851,968/1792`, `760.73 s`, `-60.94 s` / `1.080×`), Patch `0041` (host-only zero-sync RA + partial-down shadow attribution; revealed `retire_wait=32,045 ms` and **`shadow_whole_bytes = 1.13 GiB/batch`**!), and Patch `0042` (nonblocking RA event-query retirement + free-slot reuse + `partial.exact` priority: `retire_wait 32,052 → 0 ms`, `stale_reads 27.2% → 17.9%` / `-41.6%`, `75.185 → 74.554 s` on `177K` `500K`-slot `ov=1` ABBA, `0.0000` parity). All 9 depths through `880K` (`917,504/512`, `95.9%` full) passed `11/11` edit on the first try with `swap=0` and `min_free_mib >= 575` on `GSQ-RCO-IQ2_S` + `Q8_0` KV. [Qwen4 is retired](archive/qwen4-roadmap.md).

**Resume state (after Reset #15, 1 January 2027, 20:59 EST):**
- `build/server-nemochonk` currently points to **`0040`** (`25380a8`, with `720,896/3072` and `851,968/1792` defaults). Run `nix build --builders '' .#server-nemochonk -o build/server-nemochonk` to include `0041`–`0042` (or rebuild at the `0043`–`0044` milestone).
- **Uncommitted `0043` work preserved in `build/nemochonk/src/ggml/src/ggml-cuda/lightning-indexer.cu`:** GPT-6.3 Astra's zero-spill `32×64` SM86 prefill indexer MMA (`80` regs, `32,768` B smem, `0` spill stores/loads per `build/nemochonk/idx43/tuned/ptxas.log`). Reset #15 truncated `build/nemochonk/idx43/tuned/libggml-cuda.so.1` and `index.o` to 0 bytes and cleared `/tmp/opencode/idx43-control.bin`, so next session should recompile/re-link `tuned/libggml-cuda.so.1`, regenerate the control dump, and run `idx43/measure tuned`, `idx43/matrix`, and `idx43/abba.py` before committing/exporting `0043`.
- **Astra quota:** GPT-6.3 Astra hit its ChatGPT usage limit right after compiling `tuned`; retry Astra next session or fall back to explicit `Gemini Neon (High)` subagents (verify model ID, never `helium`/`xhigh`).

| NemoChonk now (`GSQ-RCO-IQ2_S`, `Q8_0` KV) | Import | Decode | Follow-up starts in |
|---|---:|---:|---:|
| **50K prompt, `65,536/6144` slot (`w12 0039`)** | **20.24 s (`2,473 t/s`)** | **77.80–82.64 tok/s** | 0.26–0.34 s |
| **100K prompt, `131,072/6144` slot (`w12 0039`)** | **38.00 s (`2,633 t/s`)** | **76.26–81.20 tok/s** | 0.27–0.36 s |
| **180K prompt, `204,800/6144` slot (`w12 0039`)** | **70.64 s (`2,549 t/s`)** | **72.84–78.89 tok/s** | 0.27–0.38 s |
| **500K prompt, `524,288/6144` slot (`w12 0039`, `95.4%` full)** | **244.42 s (`2,046 t/s`)** | **63.94–68.67 tok/s** | 0.34–0.45 s |
| **625K prompt, `655,360/4096` slot (`w12 0039`, `95.4%` full)** | **359.72 s (`1,738 t/s`)** | **60.91–63.40 tok/s** | 0.37–0.48 s |
| **688K prompt, `720,896/3072` slot (`w13 0039`, `95.5%` full)** | **464.32 s (`1,482 t/s`)** | **58.67–62.43 tok/s** | 0.37–0.47 s |
| **752K prompt, `786,432/2560` slot (`w12 0039`, `95.6%` full)** | **561.30 s (`1,340 t/s`)** | **56.87–60.08 tok/s** | 0.37–0.48 s |
| **816K prompt, `--long` (`851,968/1792`, `w13 0040`, `95.8%` full)** | **760.73 s (`1,073 t/s`)** | **54.77–56.55 tok/s** | 0.39–0.49 s |
| **880K prompt, `--context 917504` (`w=512`, `w12 0039`, `95.9%` full)** | **1,799.03 s (`489 t/s`)** | **53.08–56.06 tok/s** | 0.38–0.49 s |

`GSQ-RCO-IQ2_S` `e9144389…`, engine `e251ff1f` plus [our patches](../engines/nemochonk/README.md) (`0001`–`0042`), embedded template, no PLE or speculation, Q8_0 KV, temperature 1 / top-p 1 / top-k 40 / min-p .005. Defaults: `GUESS=6`, `PREFETCH=2`, `PREFETCH_CONF=0.75`, `HOST_WHOLE=6`, `HOST_WHOLE_LAYER=1`, `TURN_STATS=1`, `ADAPT=1`, `LLAMA_NEMOCHONK_SPARSE_VEC=1`, `LLAMA_NEMOCHONK_COMPACT_MASK=1`, `LLAMA_NEMOCHONK_FAST_INDEXER=1`, `LLAMA_NEMOCHONK_SPARSE_VEC_FFS=1`, `LLAMA_MOE_CACHE_PINNED_IDS=1`, `LLAMA_MOE_CACHE_SPLIT_DMA=1`, `LLAMA_MOE_CACHE_BULK_MIN_TOKENS=512`, `LLAMA_NEMOCHONK_INDEXER_SLICE_MIB=128`, `LLAMA_NEMOCHONK_SPARSE_PREFILL=1`, `LLAMA_NEMOCHONK_MMA_INDEXER=1`, `LLAMA_MOE_CACHE_FAST_RA=1`, `LLAMA_MOE_CACHE_RA_NONBLOCK=1`, `LLAMA_MOE_CACHE_PARTIAL_DOWN=1` (`LLAMA_MOE_CACHE_RA_STATS=0`). Wave 12/13 measured with **`gpu_unlock` on**, 3200 MT/s memory, 320 W limit, no clock cap, fresh server with OS cache retained, `seed=44`, `swap=0`, `min_free_mib >= 575`, and `11/11` edit on the first try across all 9 depths ([Wave 13 widths](../results/nemochonk-wave13-widths.jsonl), [Wave 12](../results/nemochonk-wave12-final.jsonl), [Wave 10 long](../results/nemochonk-wave10-long.jsonl), [Wave 11](../results/nemochonk-wave11-final.jsonl), [Wave 9d](../results/nemochonk-wave9d-final.jsonl), [CUPTI profiles](../results/nemochonk-decode-profile.jsonl)). Post-`0039` `177K` CUPTI (`w12-0039-180k`, `204,800/6144`, `c=0.75`, `cache=1,792 MiB`): prefill `69.00 s` (`kern=61.04 s`, `h2d>=1M: 23.20 s / 510.4 GiB`, `h2d>64K: 31.74 s / 697.0 GiB`, `ra_wait=6.27 s`), decode `13.45 ms/tok` (`72.01 t/s`, `kern=9.88 ms/tok`, `big_h2d=6.61 ms/tok / 151.3 MiB/tok`, `both=4.52 ms/tok`, `idle=1.48 ms/tok`). `--long` sets **`851,968`** (`1792/1536/1024/512`) for `GSQ-RCO-IQ2_S` (`917,504/512` remains available via `--context 917504` when free VRAM `>= 9,525 MiB`), `720,896` (`3072/2560/2048/1024/256`) for `--uncensored`, and `524,288` for `--quant UD-Q2_K_XL` (180K control: 166 s, 37–40 tok/s, 4/4).

**Default:** `GSQ-RCO-IQ2_S` with **Vibe 3.2.2**. Combined across 12 matched graded runs per quant (pre-Wave-1), both are 11/12 (IQ2_S 8/8 coding + 3/4 180K; UD-Q2_K_XL 7/8 coding with 2 timeouts + 4/4 180K). IQ2_S is +20% faster per token at 65K (73.4 vs 61.2 tok/s pre-Wave-1), +16% faster on 180K import, +8% faster on 180K decode, and leaves ~0.9 GiB more VRAM headroom. Autolith 0.78.0 passed 1/8 with 8/8 timeouts ([harness results](long-agent.md#coding-tasks-in-two-harnesses)).

**Next:** Finish verifying uncommitted Patch `0043` (`32×64` prefill indexer MMA), implement `0044` (interior partial-down staging using `0041`'s `1.13 GiB/batch` gap), then `0045`–`0049` and final Wave 13 benchmarks; see [Planned work](#planned-work).

## Planned work

Updated 1 January 2027 after Reset #15 (Launcher A, `0040` + Launcher B, and `0041`–`0042` are complete and committed). Hardware/power triage is removed at the owner's direction (resets attributed to the wall outlet). Remove an item when its result is in `results/` and the relevant guide.

1. **Finish `0043` — SM86 `32×64` prefill indexer MMA (in progress, uncommitted in `build/nemochonk/src`):** Re-link truncated `build/nemochonk/idx43/tuned/libggml-cuda.so.1`, regenerate `/tmp/opencode/idx43-control.bin`, run `idx43/measure tuned` + `idx43/matrix` + `idx43/abba.py`. Gate: `0`-byte diff vs `16×64`, `0` spills (confirmed in `tuned/ptxas.log`), `0 MiB` extra VRAM, `>= 8%` kernel win across `524K–917K`, `0.0000` parity, ABBA win. Export, `dev/tree check`, commit (or revert if under gate).
2. **`0044` — Interior partial-down staging (`1.13 GiB/batch` proven by `0041`):** Stage proven-safe whole down experts into unused interior up-copy gaps (strictly excluding 512 B MMQ guards and any range `MUL_MAT_ID` can read; prefer in-place final destinations; preserve suffix fallback and event ordering; `0 MiB` extra VRAM). Verify `test-moe-partial`, `read_ahead_test`, `0.0000` parity, `>= 2%` `ov=1` import ABBA win; then rebuild packaged `.#server-nemochonk` checkpoint.
3. **`0045` — Decode selected-ID readiness decoupling:** Deliver actual selected router IDs independently of next-layer guessed IDs so demand DMA starts earlier (`0 MiB` extra VRAM, `0.0000` parity, cancellation/rewind verified, `>= 0.15 ms/tok` decode ABBA win or revert).
4. **`0046` — Prefill GDN software pipeline:** Token `t+1` load pipelining, hoisted `expf`, incremental addressing (`0`-byte output + full persistent state across multi-batch sequences, `0` spills, `0 MiB` VRAM, `>= 10%` kernel win, zero decode regression, `0.0000` parity).
5. **`0047`–`0049` — Remaining gated kernels:** Cooperative aligned 136-byte `Q8_0` decode indexer loads (`0047`, `>= 8%` long-context kernel win, `0`-byte scores), MMQ Y-load scheduling + `IQ2_S`/`IQ2_XS` unpack at routed `J=30/40/50/120` (`0048`, `0`-byte diff, ABBA win), and routed MMQ `softcap+relu_sqr` epilogue fusion (`0049`, `0`-byte diff, `>= 5%` chain win).
6. **Final Wave 13+ benchmarks & optional coverage:** Rebuild final `.#server-nemochonk`, run final multi-depth benchmarks (`50K`–`816K`, plus `917,504/768` check if `min_free >= 512`) into `results/nemochonk-wave13-final.jsonl`, capture `180K` (and occupied `500K` if feasible) CUPTI profile, run `--uncensored` (`720,896`, local weights) live check, and refresh Vibe coding-harness matrix.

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
