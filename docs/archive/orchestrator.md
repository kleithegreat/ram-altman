# Adaptive orchestration

**Qwen4 reference, frozen 23 December.** This records the original implementation and uncompleted plans. Continue the [control and measurement work on NemoChonk](../roadmap.md#adaptive-orchestration). The two engines have different memory managers.

**Goal, adopted 22 December 2026:** one controller picks and coordinates optimizations for the hardware, desktop and request at hand, instead of a growing set of flags. Observe often, reconfigure rarely. Each new optimization should register as a capability the controller can manage.

**Status:** startup width (`--auto-width`) and an in-place scratch loan (`--scratch-loan`) are implemented and opt-in. Telemetry and learned control are plans.

## Rules

1. **Two classes of action.** *Performance-only* actions leave FP32 logits and sampled IDs byte-identical and may change while serving. *Numerical* actions (prefill width, CPU/GPU routing thresholds, KV precision, speculation) can change the answer. Choose them only at startup or an explicit request boundary, from validated options, and log them. Never change them because the desktop got busy: that would make answers depend on browser tabs.
2. **Act only when it pays.** Require expected time saved > switching cost + uncertainty margin, with hysteresis. Holding still is the default.
3. **Fail safe.** Every action needs a guaranteed fallback. Reclaim lent memory synchronously before the owner grows. A failed action must not abort the server.
4. **Explain every decision.** Log the options, the measured budget, the choice and the reason. A fixed configuration must always be available as a control.
5. **Compare against good fixed rules**, not against the slowest profile. A learned policy earns its place only by beating them on uninstrumented runs.

## What can move, and when

| Capability | Class | Earliest safe point | State today |
|---|---|---|---|
| Storage readahead | performance | every 16 decode gaps, with hysteresis | shipped, automatic ([staging](../../engines/qwen4/src/staging.cpp)) |
| Expert eviction | performance | every lookup, by decayed frequency and recency | upstream `llama-moe-cache` |
| Static layers vs expert cache | performance on single-token decode; [routes differ on narrow batches](wave4.md#placement) | startup | shipped, automatic |
| Prefill width | numerical | startup | opt-in `--auto-width` |
| CUDA kernels | performance, parity-tested | startup | separate builds; the plain server has none |
| Scratch lent to the expert cache | performance | any graph binding | opt-in [`--scratch-loan`](#the-scratch-loan) |
| Speculative depth | numerical | request | not integrated |

**Width is not a useful per-request knob here.** The compute arena is reserved at startup for the widest batch, so a narrower request frees nothing. A small tool result already uses a small final batch.

**The desktop is a hard limit on "reduce allocations".** Model weights, KV and recurrent state cannot shrink safely while serving. The loan lives inside memory the server keeps, so revoking it helps the server, not the desktop. Another process can also take memory between a check and an allocation, so the fixed reserve stays.

## Stages

1. **Startup width (opt-in).** `--auto-width` tries 4096 down to 256 and takes the first that keeps the expert-cache floor with dynamic-only placement; otherwise the profile is unchanged. The floor is 1,056 MiB, 544 with the loan, or 3,832 with `--decode`. It needs one slot, 12,800 MiB of available host RAM and no explicit `-b`/`-ub`, and enables `--server-fit`. Each option prints a `ram: decision` line.
2. **Telemetry.** One compact record per request and phase: uncached tokens, width, prefill and decode time, expert hits and fill bytes, reads, faults, free VRAM and outside load. No token IDs or prompt text. Reuse existing counters; add no GPU synchronization. Measure the overhead with it on and off.
3. **Phase loan (opt-in, done).** Safe across follow-ups, cancellation and rewinds. Two or more slots are untested.
4. **Better use of the loan (done for retention).** Next, weigh bank size against loan size for the same VRAM.
5. **Learned costs.** Fit per-machine cost estimates from the records and use [offline cache replay](../../engines/qwen4/bench/cache_replay.cpp) to score alternative policies without slowing live requests. Replay covers cache lookups only, **not** bulk prefill traffic. Keep it only if it beats the fixed rules.

## Measured · 22 December 2026

IQ3_XXS `97be0ad8…`, lazy Q8_0 PLE `537fac73…`, embedded Jinja `32f281fe…`, sparse plugin `265d74c5…`, one fresh slot, no prompt reuse, high effort, temperature 1, top-k 20, top-p .95, min-p 0, no speculation, seed 43, warm Linux file cache, 0 static layers unless noted. Each run waited for a quiet desktop. Answers were capped at 2,048 draws, so these are prefill and early decode rates, **not complete answers**. Different widths follow different sampled paths.

### 200,376-token prompt

[Records](../../results/orchestrator-200k.jsonl). The first row is the shipped `--long`. The loan rows used explicit placement.

| Width | Context | Expert cache MiB | Loan | Prefill s | Early decode tok/s | HTTP s |
|---:|---:|---:|---|---:|---:|---:|
| **128** (shipped) | 262,144 | 1,826 | no | 933.35 | 64.50 | 965.16 |
| 768 | 262,144 | 1,121 / 1,176 | no | 269.57 / 265.02 | 50.15 / 51.45 | 310.46 / 304.88 |
| 1024 | 262,144 | 840 | no | 216.66 / 216.89 | 45.29 / 45.30 | 261.93 / 262.15 |
| 1024 | 262,144 | 840 | yes | 217.38 | 57.07 | 253.32 |
| 1536 | 221,184 | 1,194 | yes | 164.20 | 63.03 | 196.75 |
| **2048** | 221,184 | 760 | yes | **139.66** | 61.60 | **172.96** |

Widening alone trades decode for prefill, because the wider arena displaces expert cache. The loan returns most of it. Loan and wider-than-1024 rows are single runs.

### 49,300-token prompt, 65,536 F16 positions

[Records](../../results/orchestrator-50k.jsonl):

| Profile | Width | Expert cache MiB | Prefill s | Early decode tok/s | HTTP s | Free after MiB |
|---|---:|---:|---:|---:|---:|---:|
| default, 10 static layers | 256 | 1,283 | 108.33 | 71.18 | 137.10 | 876 |
| `--decode` | 256 | 4,439 | 132.16 | 94.83 | 153.76 | 890 |
| 4096, no loan | 4096 | 3,317 | 21.46 | 87.30 | 44.92 | 536 |
| 4096, loan | 4096 | 3,327 / 3,317 | **21.61 / 21.55** | 94.24 / 94.84 | **43.35 / 43.15** | 520 / 536 |
| 2048, loan | 2048 | 4,000 | 30.98 / 30.75 | 98.51 / 100.06 | 51.78 / 51.22 | 704 / 694 |

All three 4096 runs returned the same text. **4096 broke the 896 MiB reserve**: CUDA's private pools grow with width and are invisible to the planner. The rule now sets aside a further 96 MiB per 1,024 positions, so its current choices use less expert cache than these rows.

### Complete 200K answers

[Four seeds](../../results/orchestrator-200k-full.jsonl) with `--auto-width --scratch-loan --long -c 221184` and the final pool allowance: width 2048, 587–597 MiB of expert cache, 1,254–1,268 MiB free afterwards. All stopped naturally, untruncated, with 3/3 labeled codes in order.

| Seed | Prefill s | Generated | Committed tok/s | Reasoning / answer chars | HTTP s | HTTP s at 512 ([Wave 6](wave6.md#complete-answers)) |
|---:|---:|---:|---:|---:|---:|---:|
| 43 | 141.2 | 7,804 | 57.46 | 11,871 / 15,535 | 277.1 | 528.16 / 549.04 |
| 44 | 140.2 | 8,889 | 57.50 | 8,622 / 19,420 | 294.9 | 464.0 |
| 45 | 141.1 | 8,181 | 57.29 | 7,540 / 21,273 | 284.0 | 521.7 |
| 46 | 140.8 | 10,388 | 57.81 | 20,426 / 17,548 | 320.5 | 525.4 |

Decode runs about 12% slower than the 512 control (65 tok/s), whose expert cache was 2,048 MiB. HTTP times include different answer lengths, so they are not a matched speedup. These summaries were checked for recall and completion, not claim by claim.

### Graded 50K repository session

[Six sessions](../../results/orchestrator-agent.jsonl) of the [repository benchmark](agent.md#repository-results): six questions with known answers, then a coding task run against seven sandboxed cases, with one repair turn if it fails or is fenced. `--agent` (1024, 10 static layers) against `--auto-width --scratch-loan --agent` (4096, 2,943 MiB cache), order AB BA AB.

| Seed | First prefill s, agent → auto | Code tok/s | Coding attempt 1, agent → auto | Session HTTP s |
|---:|---:|---:|---|---:|
| 42 | 49.51 → 23.96 | 75.8 → 87.2 | 6/7, fenced → **7/7** | 93.2 → 43.3 |
| 43 | 47.94 → 23.81 | 75.7 → 85.0 | 7/7, fenced → **7/7** | 81.9 → 36.2 |
| 44 | 48.10 → 23.93 | 76.7 → 86.4 | 6/7 → **7/7** | 94.3 → 38.5 |

All 36 retrieval answers were correct. Every baseline session needed a repair turn, and all repairs passed; no automatic session did. That accounts for 17–23 s of each difference. Three seeds of one task cannot show better quality, but they show no regression. Short follow-ups were unchanged (33 positions: 417–419 vs 421–441 ms to first output). The automatic arms ended with 872–908 MiB free, at the 896 MiB target.

## The scratch loan

[`engines/qwen4/src/loan.cpp`](../../engines/qwen4/src/loan.cpp), opt-in `--scratch-loan`. It replaces the [Wave 5 hook](wave5.md#live-eviction-experiment)'s separate allocation. The compute arena stays allocated; decode uses about 30 MiB of it. The idle remainder holds evicted expert slices, copied on the compute stream. A restored slice swaps places with the bank's victim, so nothing is held twice; the least recently evicted slice goes first.

- **No allocation or free**, so nothing can fail, and no other process can take the memory in between.
- The server overrides `ggml_gallocr_alloc_graph` and measures how much of the arena each newly bound graph owns. If a graph reaches the loan, synchronize and drop every entry before its inputs are written. KV growth and total VRAM are unaffected.
- Every expert-bank upload passes through the loan, so slot ownership stays known while no loan is open. An unexpected write shape turns lending off for good.
- The last few-token prompt batch can bind a larger graph than decode does. Once the loan fills, it extends down to the current graph's edge without dropping entries.
- It rejects staging and async MoE. The `uploads` counter still means logical fills; `ram: loan … sent=` is what crossed PCIe.

**Parity.** All 512 full FP32 rows matched with the loan on and off (9,979-token prompt, width 1024, 840 MiB cache), while early decode went 41.29 → 54.87 tok/s (first FIFO version; later versions were checked with the session below). A [scripted session](../../results/orchestrator-session.json) matched every token and top-10 probability over seven turns, covering reuse, a bulk tool result, cancellation during decode and prefill, and a rewind: 45.10 → 60.95 tok/s. The build runs a [randomized content test](../../engines/qwen4/tests/loan.cpp) that overwrites the arena between uploads.

**Retention, measured.** [Same settings and capped requests](../../results/orchestrator-loan.jsonl) as the profile rule picks (50K: width 4096, 2,933–2,943 MiB cache; 200K: width 2048, 587–597 MiB, 221,184 positions), 2,048 draws, fresh servers. The desktop was quiet except for the starred run. All runs of each prompt returned the same text. FIFO/swap ran in mirrored order; the extended runs followed as a second batch with one swap control at 200K.

| Prompt | Retention | Early decode tok/s | Sent over PCIe GB | Saved on device GB | HTTP s |
|---|---|---:|---:|---:|---:|
| 50K | FIFO | 90.98, 90.49 | 65.6 | 87.8 | 44.0, 44.3 |
| 50K | swap | 92.47, 92.80 | 58.4 | 97.2 | 43.8, 43.7 |
| 50K | swap, extended | 93.36, 82.23* | 58.4 | 97.2 | 43.5, 46.7* |
| 200K | FIFO | 59.60, 59.63 | 161.1 | 189.7 | 175.2, 175.4 |
| 200K | swap | 62.51, 62.57, 62.77 | 125.9 | 385.7 | 173.7, 173.6, 173.2 |
| 200K | **swap, extended** | 65.55, 65.61 | 104.3 | 386.3 | 172.4, 172.6 |

\* Invalid timing: outside CPU load reached 30.5% (p95) and VRAM dropped by about 290 MiB. Its text and transfers still match.

At 200K the extension grew the loan 1,842 → 2,212 MiB. At 50K capacity and transfers were unchanged. The profile tables and quality checks above used the FIFO; the loan does not change output. [Replay](wave5.md#cache-replay-method) of captured routes predicted the direction: frequency-weighted order helped at 200K with a short half-life but hurt at 50K, so it was not adopted. A single larger bank would still send less (92 GB at 200K, simulated), without device copies.

```bash
nix build .#server-sparse -o build/server-sparse
build/server-sparse/bin/ram-server --plan --auto-width --scratch-loan --long -c 221184
python3 engines/qwen4/bench/loan_session.py build/server-sparse/bin/ram-server build/loan-session
```

`-c 221184` instead of the 262,144 default is what lets `--long` reach 2048; at 262,144 the rule stops at 1024.
