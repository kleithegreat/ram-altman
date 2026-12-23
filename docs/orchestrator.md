# Adaptive orchestration

**Goal, adopted 22 December 2026:** one controller picks and coordinates optimizations for the hardware, desktop and request at hand, instead of a growing set of flags. Observe often, reconfigure rarely. Each new optimization should register as a capability the controller can manage.

**Status:** stage 1 is implemented as opt-in `--auto-width`. Everything after it is a plan.

## Rules

1. **Two classes of action.** *Performance-only* actions leave FP32 logits and sampled IDs byte-identical and may change while serving. *Numerical* actions (prefill width, CPU/GPU routing thresholds, KV precision, speculation) can change the answer. Choose them only at startup or an explicit request boundary, from validated options, and log them. Never change them because the desktop got busy: that would make answers depend on browser tabs.
2. **Act only when it pays.** Require expected time saved > switching cost + uncertainty margin, with hysteresis. Holding still is the default.
3. **Fail safe.** Every action needs a guaranteed fallback. Reclaim lent memory synchronously before the owner grows. A failed action must not abort the server.
4. **Explain every decision.** Log the options, the measured budget, the choice and the reason. A fixed configuration must always be available as a control.
5. **Compare against good fixed rules**, not against the slowest profile. A learned policy earns its place only by beating them on uninstrumented runs.

## What can move, and when

| Capability | Class | Earliest safe point | State today |
|---|---|---|---|
| Storage readahead | performance | every 16 decode gaps, with hysteresis | shipped, automatic ([staging](../src/staging.cpp)) |
| Expert eviction | performance | every lookup, by decayed frequency and recency | upstream `llama-moe-cache` |
| Static layers vs expert cache | performance on single-token decode; [routes differ on narrow batches](archive/wave4.md#placement) | startup | shipped, automatic |
| Prefill width | numerical | startup | opt-in `--auto-width` |
| CUDA kernels | performance, parity-tested | startup | separate builds; the plain server has none |
| Scratch lent to the expert cache | performance | after prefill; revoke before growth | [benchmark hook only](archive/wave5.md#incremental-kv-and-decode-scratch) |
| Speculative depth | numerical | request | not integrated |

**Width is not a useful per-request knob here.** The compute arena is reserved at startup for the widest batch, so a narrower request frees nothing. A small tool result already uses a small final batch.

**The desktop is a hard limit on "reduce allocations".** Model weights, KV and recurrent state cannot shrink safely while serving. Only a revocable loan can be given back. Another process can also take memory between a check and an allocation, so the fixed reserve stays.

## Stages

1. **Startup width (opt-in).** `--auto-width` tries 1024, 768, 512 and 256, takes the first that keeps the expert-cache floor (1,056 MiB, or 3,832 with `--decode`) with dynamic-only placement, and otherwise leaves the profile unchanged. It needs one slot, 12,800 MiB of available host RAM and no explicit `-b`/`-ub`. It also enables `--server-fit`. Each option prints a `ram: decision` line.
2. **Telemetry.** One compact record per request and phase: uncached tokens, width, prefill and decode time, expert hits and fill bytes, reads, faults, free VRAM and outside load. No token IDs or prompt text. Reuse existing counters; add no GPU synchronization. Measure the overhead with it on and off.
3. **Production phase loan.** Make the Wave 5 loan safe for follow-up turns, cancellation, checkpoints and restore, and replace abort-on-failure with "no loan". Require identical logits against a no-loan control across those cases. Lend only after prefill; reclaim before the next one.
4. **Loan controller.** Skip a loan when the expected answer is too short to repay setup and teardown. Return it on low free VRAM. Calibrate from stage 2 records.
5. **Learned costs.** Fit per-machine cost estimates from the records and use [offline cache replay](../bench/cache_replay.cpp) to score alternative policies without slowing live requests. Replay covers cache lookups only, **not** bulk prefill traffic. Keep it only if it beats the stage 4 rules.

## Stage 1 choices

Planner output, 22 December 2026, 9,066 MiB free, IQ3_XXS and Q8_0 PLE:

| Profile | Without | With `--auto-width` |
|---|---|---|
| `--long` (262,144 Q8_0, 1,280 reserve) | 128, 1,771 MiB cache | **768**, 1,121 MiB (1024 leaves 872 MiB: rejected) |
| `--long -c 221184` | not planned | **1024**, 1,597 MiB |
| default (65,536 F16) | 256 | **1024**, 4,265 MiB |
| `--decode` | 256, 4,394 MiB | **1024**, 4,265 MiB |
| `--long --fit-target 3000` | 128, does not fit | all rejected, same error |

The wide option costs `--long` 650 MiB of expert cache, so prefill and decode pull in opposite directions. [Wave 6](wave6.md#measured-results) held the cache fixed and cannot answer that.
