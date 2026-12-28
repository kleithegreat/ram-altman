# Inference roadmap

Current state and planned work only. Finished work belongs in the guides and [`results/`](../results); history is in the [index](INDEX.md#archive).

## Resume here

**28 December 2026.** Primary: push [NemoChonk Nano](nemochonk-tuning.md) prefill and decode speed further across an autonomous multi-wave run through **12:00 AM EST (29 December 2026)**. Waves 1–7B (patches `0001`–`0025`, safe VRAM reclamation, `w=512` bulk prefill, compact indexer slicing, and SM86 direct `Q8_0` sparse prefill MMA attention) are complete and verified. Wave 8 (patch `0026`: Tensor Core prefill + 4-key decode `Q8_0` lightning indexer) is next. [Qwen4 is retired](archive/qwen4-roadmap.md).

| NemoChonk now (`GSQ-RCO-IQ2_S`, `Q8_0` KV) | Import | Decode | Follow-up starts in |
|---|---:|---:|---:|
| 50K prompt, `65,536/6144` slot (Wave 5, pre-`0025`) | 25.5 s | **72.2–78.3 tok/s** | 0.3–0.4 s |
| 100K prompt, `131,072/4096` slot (pre-`0015`) | 64.5 s | 53–55 tok/s | 0.3–0.4 s |
| 180K prompt, `204,800/4096` slot (`0025`) | **107.7 s** | **67.6–72.2 tok/s** | 0.3–0.5 s |
| 500K prompt, `524,288/4096` slot (`0025`, `95.4%` full) | **435.8 s (7.3 m)** | **59.1–62.2 tok/s** | 0.3–0.7 s |
| 625K prompt, `655,360/2048` slot (Wave 5, pre-`0025`) | 1,059 s (17.6 m) | 56.1–59.3 tok/s | 0.4–0.5 s |
| 688K prompt, `720,896/1024` slot (Wave 5, pre-`0025`) | 1,583 s (26.4 m) | 54.1–57.1 tok/s | 0.4–0.6 s |
| **752K prompt, `--long` (`786,432/2048`, `0025`, `95.6%` full)** | **968.7 s (16.1 m)** | **51.6–54.1 tok/s** | 0.4–1.0 s |

`GSQ-RCO-IQ2_S` `e9144389…`, engine `e251ff1f` plus [our patches](../engines/nemochonk/README.md) (`0001`–`0025`), embedded template, no PLE or speculation, Q8_0 KV, temperature 1 / top-p 1 / top-k 40 / min-p .005. Defaults: `GUESS=16`, `PREFETCH=3`, `HOST_WHOLE=6`, `HOST_WHOLE_LAYER=1`, `TURN_STATS=1`, `ADAPT=1`, `LLAMA_NEMOCHONK_SPARSE_VEC=1`, `LLAMA_NEMOCHONK_COMPACT_MASK=1`, `LLAMA_NEMOCHONK_FAST_INDEXER=1`, `LLAMA_NEMOCHONK_SPARSE_VEC_FFS=1`, `LLAMA_MOE_CACHE_PINNED_IDS=1`, `LLAMA_MOE_CACHE_SPLIT_DMA=1`, `LLAMA_MOE_CACHE_BULK_MIN_TOKENS=512`, `LLAMA_NEMOCHONK_INDEXER_SLICE_MIB=128`, `LLAMA_NEMOCHONK_SPARSE_PREFILL=1`. Measured with **`gpu_unlock` on** (confirmed via `journalctl -k` on the Dec 26 NixOS boot; earlier notes assumed off), 3200 MT/s memory, a 320 W limit, no clock cap, fresh server with OS cache retained, `swap=0`, and `min_free_mib >= 623` on Wave 7B (`>= 581` across Wave 5 calibration) ([reclaimed](../results/nemochonk-reclaimed.jsonl), [extended calibration](../results/nemochonk-long-calibration.jsonl), [Wave 7B sparse prefill](../results/nemochonk-wave7-sparse-prefill.jsonl), [CUPTI profiles](../results/nemochonk-decode-profile.jsonl)). `--long` sets `786,432` (`width=2048`) for `GSQ-RCO-IQ2_S`, `720,896` for `--uncensored`, and `524,288` for `--quant UD-Q2_K_XL` (180K control: 166 s, 37–40 tok/s, 4/4). All Wave 7B runs (180K/500K/752K, `seed=44`) passed deep recall, 11/11 repair on the first try, and rewind.

**Default:** `GSQ-RCO-IQ2_S` with **Vibe 3.2.2**. Combined across 12 matched graded runs per quant (pre-Wave-1), both are 11/12 (IQ2_S 8/8 coding + 3/4 180K; UD-Q2_K_XL 7/8 coding with 2 timeouts + 4/4 180K). IQ2_S is +20% faster per token at 65K (73.4 vs 61.2 tok/s pre-Wave-1), +16% faster on 180K import, +8% faster on 180K decode, and leaves ~0.9 GiB more VRAM headroom. Autolith 0.78.0 passed 1/8 with 8/8 timeouts ([harness results](long-agent.md#coding-tasks-in-two-harnesses)).

**Next:** Finish Wave 8 (patch `0026`), then execute Waves 9–10; see [Planned work](#planned-work).

**GPU queue open at stock 320 W / 3200 MT/s (`gpu_unlock` on).** On 28 December at 11:25 EST Reset #9 occurred mid-run during Astra's back-to-back Tensor Core MMA test (`indexer-mask-default.log`, 0 bytes, zero kernel/MCE/NVRM errors; see [host32.md](host32.md#abrupt-resets)). At 11:28 EST the owner approved resuming as-is (`gpu_unlock: on`, 320 W, no clock cap). Stop the queue on any new reset or hardware fault.

## Planned work

Ordered per GPT-6.3 Astra's 28 December roofline and agentic timeline calibration (updated after Waves 6 and 7B landed). Remove an item when its result is in `results/` and the relevant guide.

1. **Wave 8 (`0026`, in progress) — 4-head Tensor Core prefill + 4-key decode `Q8_0` `lightning-indexer`.** Synthetic tests already passed: decode `0`-byte diff and `1.79–1.84×` faster (`258 → 463 GB/s` at `786,432`); prefill `100/100` pass, `99.979%` top-2048 overlap, `3.17–3.60×` faster. Pending: parity, `0026` export, `nix flake check`, and live 180K/500K/752K runs.
2. **Wave 9 — Decode & remaining prefill speedups (same `GSQ-RCO-IQ2_S`, `Q8_0` KV, no speculation):**
   - **9A:** MoE cache H2D prefetch gating / waste reduction (`~35 MiB/tok` wasted prefetch at 180K).
   - **9B:** Fused activation (`relu_sqr + clamp(16.0)`), 3-stream HC (`mul_mat_small_k`, `rms_norm`, `k_bin_bcast`), and router (`k_argsort_rank`, shared `quantize_q8_1`) CUDA kernels via GPT-6.3 Astra.
   - **9C:** Dominant GEMV tuning (`IQ4_XS` 408 MiB output head, `IQ3_S`/`IQ2_S` grouped MoE GEMVs) via GPT-6.3 Astra.
   - **9D:** Prefill `top_k_radix` compaction (exact 0-byte diff) and decode host/sync idle gap audit.
3. **Wave 10 — Extended `--long` ceiling (`851,968/1024`, `917,504/512`) & multi-seed verification.** Unlocked physically by patches `0024`–`0025`; test only if `min_free_mib >= 512`, `swap = 0`, deep recall + `11/11` edit + `>= 30 tok/s`.
4. **Optional: 3rd seed (`seed=43`) at `786,432` and live checks for `--uncensored` (`720,896`) / `UD-Q2_K_XL` (`524,288`) caps.**
5. **Optional: re-measure 100K (`131,072`) and full Vibe coding matrix** on latest patches with reclaimed VRAM margins.
6. **Optional: kernel compaction (`vm.watermark_boost_factor=0`, needs sudo)** — avoids ~10% `kcompactd0` spikes when `pool_mib` leaves <100 MiB headroom.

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
