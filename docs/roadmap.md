# Inference roadmap

Current state and planned work only. Finished work belongs in the guides and [`results/`](../results); history is in the [index](INDEX.md#archive).

## Resume here

**31 December 2026.** Primary: push [NemoChonk Nano](nemochonk-tuning.md) prefill and decode speed further while maintaining correct inference and safe hardware margins. Patches `0001`–`0034` (Waves 1–9d: sparse VEC decode, compact masks, direct `Q8_0` indexer, split DMA, SM86 sparse MMA prefill, Tensor Core prefill indexer, exact `softcap+relu_sqr`/`concat3`/GDN/router argsort/HC3 fusions, SM86 MMVQ tuning, exact radix top-k, demand-first read-ahead, `PREFETCH_CONF=0.75`, and wider default batch widths) are complete, packaged in `build/server-nemochonk`, and verified (`nix flake check` 3/3). **GPU queue paused after Reset #11** (`851K/1536` `s44`, see [host32.md](host32.md#abrupt-resets)); waiting for owner GPU/CPU caps and quiet desktop before capped warm-replay validation and Wave 10. [Qwen4 is retired](archive/qwen4-roadmap.md).

| NemoChonk now (`GSQ-RCO-IQ2_S`, `Q8_0` KV) | Import | Decode | Follow-up starts in |
|---|---:|---:|---:|
| **50K prompt, `65,536/6144` slot (`0034` Wave 9d)** | **20.66 s (`2,422 t/s`)** | **78.06–83.15 tok/s** | 0.3–0.4 s |
| 100K prompt, `131,072/4096` slot (pre-`0015`) | 64.5 s | 53–55 tok/s | 0.3–0.4 s |
| **180K prompt, `204,800/6144` slot (`0034` Wave 9d)** | **73.23 s (`2,459 t/s`)** | **71.02–78.50 tok/s** | 0.3–0.5 s |
| **500K prompt, `524,288/6144` slot (`0034` Wave 9d, `95.4%` full)** | **271.54 s (`1,842 t/s`)** | **62.90–67.63 tok/s** | 0.4–0.5 s |
| 625K prompt, `655,360/2048` slot (Wave 5, pre-`0025`) | 1,059 s (17.6 m) | 56.1–59.3 tok/s | 0.4–0.5 s |
| 688K prompt, `720,896/1024` slot (Wave 5, pre-`0025`) | 1,583 s (26.4 m) | 54.1–57.1 tok/s | 0.4–0.6 s |
| **752K prompt, `--long` (`786,432/2560`, `0034` Wave 9d, `95.6%` full)** | **622.64 s (`1,208 t/s`)** | **56.34–59.72 tok/s** | 0.4–0.5 s |
| 816K prompt, `851,968/1024` slot (`0029`, 1 seed only) | 1,257.1 s (21.0 m) | 51.8–54.8 tok/s | 0.4–0.6 s |

`GSQ-RCO-IQ2_S` `e9144389…`, engine `e251ff1f` plus [our patches](../engines/nemochonk/README.md) (`0001`–`0034`), embedded template, no PLE or speculation, Q8_0 KV, temperature 1 / top-p 1 / top-k 40 / min-p .005. Defaults: `GUESS=6`, `PREFETCH=2`, `PREFETCH_CONF=0.75`, `HOST_WHOLE=6`, `HOST_WHOLE_LAYER=1`, `TURN_STATS=1`, `ADAPT=1`, `LLAMA_NEMOCHONK_SPARSE_VEC=1`, `LLAMA_NEMOCHONK_COMPACT_MASK=1`, `LLAMA_NEMOCHONK_FAST_INDEXER=1`, `LLAMA_NEMOCHONK_SPARSE_VEC_FFS=1`, `LLAMA_MOE_CACHE_PINNED_IDS=1`, `LLAMA_MOE_CACHE_SPLIT_DMA=1`, `LLAMA_MOE_CACHE_BULK_MIN_TOKENS=512`, `LLAMA_NEMOCHONK_INDEXER_SLICE_MIB=128`, `LLAMA_NEMOCHONK_SPARSE_PREFILL=1`, `LLAMA_NEMOCHONK_MMA_INDEXER=1`, `LLAMA_MOE_CACHE_FAST_RA=1`. Wave 9d measured with **`gpu_unlock` on**, 3200 MT/s memory, 320 W limit, no clock cap, fresh server with OS cache retained, `swap=0`, `min_free_mib >= 581`, and `11/11` edit on the first try across all 4 depths ([Wave 9d](../results/nemochonk-wave9d-final.jsonl), [Wave 10](../results/nemochonk-wave10-long.jsonl), [Wave 9](../results/nemochonk-wave9-fusions.jsonl), [CUPTI profiles](../results/nemochonk-decode-profile.jsonl)). Post-`0034` `177K` CUPTI (`204,800/6144`, `c=0.75`): prefill `72.23 s` (`kern=65.22 s`, `h2d=23.28 s / 512.2 GiB`, `ra_wait=6.82 s`), decode `15.53 ms/tok` (`kern=9.90 ms/tok`, `big_h2d=5.45 ms/tok / 124.9 MiB/tok`, `both=3.61 ms/tok`, `idle=3.79 ms/tok`). `--long` currently sets `786,432` (`2560/2048/1024/512/256`) for `GSQ-RCO-IQ2_S`, `720,896` for `--uncensored`, and `524,288` for `--quant UD-Q2_K_XL` (180K control: 166 s, 37–40 tok/s, 4/4).

**Default:** `GSQ-RCO-IQ2_S` with **Vibe 3.2.2**. Combined across 12 matched graded runs per quant (pre-Wave-1), both are 11/12 (IQ2_S 8/8 coding + 3/4 180K; UD-Q2_K_XL 7/8 coding with 2 timeouts + 4/4 180K). IQ2_S is +20% faster per token at 65K (73.4 vs 61.2 tok/s pre-Wave-1), +16% faster on 180K import, +8% faster on 180K decode, and leaves ~0.9 GiB more VRAM headroom. Autolith 0.78.0 passed 1/8 with 8/8 timeouts ([harness results](long-agent.md#coding-tasks-in-two-harnesses)).

**Next:** Apply GPU (`-pl 180 -lgc 210,1440`) and optional CPU RAPL caps, validate the new warm multi-seed replay (`bench/long_agent.py --seeds`) at `8K` and `50K`, then complete Wave 10 `851,968` (1 cold import + warm seeds) to promote `--long`; see [Planned work](#planned-work).

**GPU queue paused after Reset #11 (31 December, 13:00:13 EST).** Resets #10 and #11 occurred mid-prefill during `851K/1536` `s44` at stock `320 W` (`gpu_unlock: on`, zero kernel/MCE/NVRM/OOM errors), and Boot `-2` powered off while idle at SDDM greeter; see [host32.md](host32.md#abrupt-resets). Stop the queue on any new reset or hardware fault.

## Planned work

Updated 31 December 2026 after Wave 9d (`0001`–`0034`) and GPT-6.3 Astra's post-`0034` and forensic consultations. Remove an item when its result is in `results/` and the relevant guide.

1. **Wave 10 — Capped warm multi-seed replay & extended `--long` promotion (`851,968`, optional `917,504/512`):**
   - Validate `bench/long_agent.py --seeds` at `8K` and `50K` under `180 W + -lgc 210,1440` (single cold import → `prefix.bin` save → warm seed replays with `prompt_progress` early-cold-abort).
   - Run `851,968` (`816K` prompt): 1 cold import + warm `seed=44, 42` (optional `43`) under `180 W + -lgc 210,1440` (requiring `11/11` edit, deep recall, `min_free >= 512`, `swap=0`). Optionally probe `917,504/512` if desktop VRAM `>= 9,525 MiB`.
   - Promote `--long` and `--budget` ceiling in `engines/nemochonk/serve` and `test_serve.py` to the longest verified slot.
2. **Wave 11 — Post-`0034` optimizations (Astra's ranked top 4; projections, not measurements):**
   - **#2B (`0035` candidate, staged on `wip/w11-cuda`):** Extend `top_k_fast_enabled()` beyond `nrows > 128` (`256/512` rows, removing the `<=131K` KV fast-radix gap).
   - **#3 (`0036` candidate, staged on `wip/w11-cuda`):** Port SM86 MMVQ integer sign-spread/`prmt` unpack to MMQ (`IQ3_S`/`IQ3_XXS`) + exact 256-entry `IQ2_S` scale LUT if bit-identical and faster (est. `0.8–1.6 s` at `177K`, `2.3–4.5 s` at `500K`, `4–8 s` at `752K`).
   - **#2A:** Larger-query MMA indexer tiles (`16×64`/`16×32`; combined with #2B est. `1.0–1.8 s` at `177K`, `4–8 s` at `500K`, `9–17 s` at `752K`).
   - **#4:** Earlier decode pool read submission + readiness-driven DMA drain (est. `0.20–0.50 ms/tok` decode).
   - **#1:** Partial early down-expert upload using `ggml_gallocr` `copy_max` slack on `overlap=1` (est. `5–10 s` at `500K`, `16–32 s` at `752K`; medium-high risk).
3. **Hardware/PSU triage (see [host32.md](host32.md#abrupt-resets)):** Phases 0–6 (cable inspection, NFS client logs, remote `netconsole`/`rasdaemon`/`pstore`, 850 W PSU swap, Corsair-only memory control, truly stock NVIDIA boot without `gpu_unlock` softdep, BIOS `F9b` review).
4. **Optional:** re-measure `100K` (`131,072`) / Vibe matrix on `0034`+, 3rd seed at `786,432`, live checks for `--uncensored` (`720,896`) / `UD-Q2_K_XL` (`524,288`), and `vm.watermark_boost_factor=0`.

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
