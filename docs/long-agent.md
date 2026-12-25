# Long-context agent gate

[Runner](../bench/long_agent.py) · [offline tests](../tests/test_long_agent.py) · [single GPU queue](roadmap.md#gpu-queue)

This is a **tool and memory gate** with an optional graded edit. Unlike the earlier [NemoChonk session](nemochonk-tuning.md#checks), the input comes from a fixed Git tree predating this benchmark. Extending a working-tree glob to 180K could include the test's own answer key.

**[Functional bring-up](../results/agent-functional.jsonl), 23 December.** No timing claims: the latter checks overlapped weight staging. NemoChonk fixed at 65,536, seed 42: the original and second fixtures leaked the held-out answer into the lookup reasoning. Fixture 3 passed the tool, join and recall; the first edit kept all predicted tokens instead of subtracting the first per turn (3/11). That run predates the retry. With `--budget` the host rule chose pool off (27,353 MiB available), and the five requests passed, including 11/11 on the first edit. The rewind reused 8,271 tokens and evaluated 14. Different edit trajectories are not evidence that disabling the pool improves quality.

## VRAM target

The launcher [sizes the expert cache](../tools/vram.sh) after acquiring the model lock. Aim for **9.5 GiB (9,728 MiB) total occupied** on the 10 GiB 3080. Count `total − free`, including driver reservations and the desktop. Leave at least 512 MiB in the projection. Subtract the profile's estimated non-cache cost from current free memory minus reserve; round the remaining cache down to 32 MiB. Scratch loans reuse compute memory. Don't count them twice.

| Engine / slot | Prompt width | Estimated non-cache MiB |
|---|---|---|
| NemoChonk UD-Q2_K_XL 65,536 | 256 / 1024 / 2048 / 4096 / 6144 / 8192 | 4,864 / 5,312 / 5,792 / 6,816 / 7,794 / 8,691 |
| NemoChonk UD-Q2_K_XL 131,072 | 3072 / 4096 / 6144 | 7,056 / 7,648 / 8,838 |
| NemoChonk UD-Q2_K_XL 204,800 | 2048 / 3072 / 4096 | 7,284 / 7,852 / 8,544 |

These are **estimates**, rounded up from earlier allocation and free-memory deltas with room for CUDA overhead. For example, a prior NemoChonk width-4096 session started at 9,336 MiB free and ended at 850 with 1,255 MiB cached (7,231 other); the long startup check used about 7,287 other. Width 4096 was raised from 7,296 after [29 quiet launches](../results/reset-trials-unlock-off.jsonl) used 7,402–7,423 MiB besides the cache and left only 397–435 free. The 204,800 profile was raised from 7,488 after a 50K session used 7,570 MiB and dipped to 465 free. All NemoChonk rows then fell with the [scratch savings](nemochonk-tuning.md#scratch), by the measured change in free memory; 65,536/8192 and 131,072/6144 still leave too little cache and are refused on a 9,625 MiB desktop. The 204,800/4096 row went from 8,512 to 8,544 on 24 December after a [100K session](../results/nemochonk-ram-target.jsonl) dipped to 505 MiB free. Validate them at depth. The estimates assume standard profiles; custom upstream flags, different weights and desktop growth can invalidate them. No runtime resizing or hard VRAM limit.

Below a projected 512 MiB expert cache, NemoChonk's launcher tries the next narrower width, and launch fails rather than reducing context. An explicit `--moe-cache-mib N` must fit. Match actual cache sizes or record them as a variable. See the `ram: vram` decision and the measured `gpu` summary.

## Run one cell

Read [host triage](host32.md#abrupt-resets) first. Build outside timing, stop other servers and check that the GPU is idle. The runner starts and stops **one** server; never start a separate `nix run` alongside it. Packaged launchers take the same nonblocking lock. Raw upstream binaries and unrelated services do not use this lock.

```sh
nix build .#server-nemochonk -o build/server-nemochonk --builders ''
python3 bench/idle.py wait 8700
nix develop -c python3 bench/long_agent.py nemochonk build/nemo-tool-8k --context 65536 --tokens 8000 --monitor --edit
```

Use a new output directory per run. Review `record.json` and `server.log` before advancing.

| Order per engine | `--context` | `--tokens` | What this checks |
|---|---:|---:|---|
| 1 | 65536 | 8000 | Real template, SSE, tool parser, preserved thinking, cached answer |
| 2 | 65536 | 50000 | Normal working history with space for three replies |
| 3 | 204800 | 50000 | Cost of the larger serving **profile**, not just KV size: NemoChonk also changes width/cache |
| 4 | 204800 | 100000 | First deeper run, inspect storage and reuse |
| 5 | 204800 | 180000 | Sustained deep history, including tool return and unseen fact |

For NemoChonk, repeat a passing cell with `--budget` to exercise [experimental startup admission](nemochonk-tuning.md#experimental-budget-admission). Match context, width and cache. On an idle host both pool decisions may be identical; that is a control, not evidence of a win. Use `--host-pool off` or a fixed MiB size as explicit controls. Record actual pool size. Compare `--monitor` on/off and repeat in reverse order before trusting small differences. Start with seed 42, then 43 and 44. Stop the ladder on a failed check.

Audit from the repository root: `nix develop -c python3 bench/long_agent_report.py build/nemo-tool-8k`. The reporter checks the raw response digests, regrades edits and verifies release counts, prefill and decode times against the server log. The server prints *all* predicted tokens on its eval line but the committed decode numerator excludes the first. `small_hit_pct` and `small_upload_mib` are shutdown counters across all small batches including startup, not per-request PCIe traffic. The full turn files under `build/` are temporary.

For serial runs, `nix develop -c bench/agent_wave.sh nemochonk build/nemo-wave smoke short long deep full` selects rows 1–5 above; `mid` is 100K at 131,072. Supply one or more named cells. `SEED`, `BUDGET=1` and `HOST_POOL` select controls. `TOOLS_ONLY=1` stops after the three retrieval turns and cannot establish repair or rewind quality. The queue waits up to two minutes for an idle host per cell (default `NEED_MIB=8700`), requires a fresh directory, audits each session and stops on any failure, under 512 MiB sampled free GPU memory, over 9,728 MiB occupied, under 1 GiB available host RAM, or over 8% outside CPU at p95 during import. Do not run parallel queues.

**Power:** `bench/long_agent.py` verifies the driver's enforced power limit before launch (default `--max-power-w 180`, queue `MAX_POWER_W`). It does not set it. Recheck after a reboot. The [meter](../bench/gpu_meter.py) writes `gpu.csv` synchronously every ~100 ms from before startup through shutdown, independent of `--monitor`. A lost meter, changed limit, bad reading or GPU temperature ≥90 °C stops the server. Instantaneous draw may exceed the enforced limit briefly. This is GPU telemetry, not wall draw or a transient detector. Keep capped runs separate from old stock measurements. `--cpu-power` (queue `CPU_POWER=1`) also writes CPU package power to `cpu.csv` every ~100 ms. After each boot, grant access with `sudo chmod a+r /sys/class/powercap/intel-rapl:0/energy_uj`.

## 50K to 180K sessions

[Audited records](../results/agent-ladder-unlock-off.jsonl), 23 December, NemoChonk UD-Q2_K_XL, `--budget --host-pool 22528`, seed 42, fixture 4 with repair and rewind, one session each. **`gpu_unlock` off, DRAM 2133 MT/s, 180 W cap**: functional and relative evidence, not a new baseline.

| Prompt / slot | Width | Import s | SSD read GB | Decode tok/s | Follow-up prefill s | Repair |
|---|---:|---:|---:|---:|---:|---|
| 50,041 / 65,536 | 4096 | 63.2 | 133 | 35–49 | 0.3–0.5 | 11/11 |
| 50,041 / 204,800 | 2048 | 92.4 | 237 | 40–47 | 0.3–0.5 | 11/11 after retry |
| 100,045 / 204,800 | 2048 | 194.0 | 446 | 33–42 | 0.3–0.5 | 11/11 |
| 180,043 / 204,800 | 2048 | 382.1 | 797 | 28–31 | 0.4–0.5 | 11/11 |

All tool calls, joins, held-out recalls and rewinds passed. **Import is dominated by reads per batch**: about 9 GB per 2,048 tokens and 11 GB per 4,096, close to the 10 GB of experts that do not fit in the pool. Two repeats of the 50K import at 2048 took 92.3 and 92.4 s. An earlier 50K session with the automatic pool imported in 53.8 s but was killed after its first turn by Claude Code's low-memory guard, not by the engine or a host fault.

**With read-ahead**, 24 December: the [scratch savings](nemochonk-tuning.md#scratch) and [read-ahead](nemochonk-tuning.md#read-ahead): same prompts, seed and host settings, `--budget` with the automatic pool, [one session each](../results/nemochonk-read-ahead.jsonl).

| Prompt / slot | Width | Pool MiB | Import s | Before | SSD read GB | Decode tok/s | Follow-up prefill s | Repair |
|---|---:|---:|---:|---:|---:|---:|---:|---|
| 8,051 / 65,536 | 6144 | 22,528 | 8.4 | 9.5 | 33 | 41–54 | 0.4–0.5 | 11/11 |
| 50,041 / 65,536 | 6144 | 22,528 | 45.1 | 63.2 | 104 | 37–48 | 0.3–0.5 | 11/11 |
| 100,045 / 131,072 | 4096 | 22,528 | 105.5 | 154.4–155.3 | 260 | 33–41 | 0.4–0.5 | 11/11 |
| 100,045 / 204,800 | 4096 | 20,480 | **113.6** | 194.0 | 317 | 31–38 | 0.8–0.9 | 11/11 |
| 180,043 / 204,800 | 4096 | 20,480 | **231.9** | 382.1 | 545 | 26–30 | 0.8–0.9 | 11/11 |

"Before" is the previous default for the same slot, including its width. All tool calls, recalls, repairs and rewinds passed. At 204,800 the smaller pool decodes 6–9% slower than 22,528 MiB did at the same width.

**Now**, with [overlapped uploads](nemochonk-tuning.md#overlapped-uploads), [slots for every layer](nemochonk-tuning.md#slots-for-every-layer), the [short-batch fix](nemochonk-tuning.md#short-batches) a [pool that follows the text](nemochonk-tuning.md#the-pool-follows-the-text) and [fewer prefetch guesses](nemochonk-tuning.md#decode-steps): same prompts, seed, widths and pools, [one session each](../results/nemochonk-overlap-sessions.jsonl) (`guess10-final`). These also ran under a **1,440 MHz clock cap** that the sessions above did not have, so the gain is understated.

| Prompt / slot | Import s | Before | SSD read GB | First reply tok/s | Later replies tok/s | Follow-up prefill s | Swap MiB |
|---|---:|---:|---:|---:|---:|---:|---:|
| 8,051 / 65,536 | 7.5 | 8.4 | 25 | 48 | 49–54 | 0.4–0.5 | 0 |
| 50,041 / 65,536 | 35.9 | 45.1 | 81 | 43 | 43–48 | 0.4–0.5 | 0 |
| 100,045 / 131,072 | 86.4 | 105.5 | 213 | 38 | 39–41 | 0.4–0.6 | 0 |
| 100,045 / 204,800 | 96.9 | 113.6 | 269 | 35 | 37–39 | 0.4–0.5 | 0 |
| 180,043 / 204,800 | 203.7 | 231.9 | 474 | 30 | 30–31 | 0.4–0.6 | 0 |

All sessions passed every check, including 11/11 on the repair. Two choices avoid swapping at 131,072: a 512 MiB read-ahead ring (1 GiB imported in 84.5 s but swapped 500 to 600 MiB) and keeping the 22,528 MiB pool (21,504 decoded 3 to 5% slower).

**At stock settings,** later the same day with the [ranked pool](nemochonk-tuning.md#ranking-the-pool): 320 W, no clock cap, 3200 MT/s memory. Labels `ranked-stock`. The host changed too, so do not credit the whole difference to the pool.

| Prompt / slot | Import s | First reply tok/s | Later replies tok/s | Follow-up prefill s | Swap MiB |
|---|---:|---:|---:|---:|---:|
| 8,051 / 65,536 | 7.7 | 53 | 56–59 | 0.4–0.6 | 230 |
| 50,041 / 65,536 | 29.5 | 48 | 51–54 | 0.4–0.5 | 270 |
| 100,045 / 131,072 | 76.0 | 43 | 45–48 | 0.4–0.5 | 522 |

**With the [RAM target](nemochonk-tuning.md#ram-target)** and patch `0012`, same settings, [one session each](../results/nemochonk-ram-target.jsonl). The desktop was in use during the 8K, 50K and 180K runs: a browser took 2 GiB during the 8K one, so its pool is smaller. 0 to 3 MiB were swapped out. All checks passed.

| Prompt / slot | Pool MiB | Import s | First reply tok/s | Later replies tok/s | Follow-up prefill s | Least RAM available MiB |
|---|---:|---:|---:|---:|---:|---:|
| 8,051 / 65,536 | 22,016 | 7.7 | 52 | 56–59 | 0.3–0.5 | 2,799 |
| 50,041 / 65,536 | 23,552 | 28.5 | 50 | 52–55 | 0.4–0.5 | 2,694 |
| 100,045 / 131,072 | 23,552 | 72.5 | 45 | 47–49 | 0.4–0.5 | 2,831 |
| 100,045 / 204,800 | 22,528 | 80.4 | 44 | 46–48 | 0.4–0.5 | 2,794 |
| 180,043 / 204,800 | 22,528 | 166.7 | 38 | 38–39 | 0.4–0.5 | 2,291 |

An 8K session right after a package build took 9.1 s and tripped the outside-CPU gate at 28%; repeats took 7.5 s. The 8K session above exceeded that gate too (9.2%), without swapping.

**Smaller experts:** the same sessions with [IQ2_S](nemochonk-tuning.md#smaller-experts-gsq-rco-iq2_s) are faster, but the 180K one failed a recall.

## Coding tasks in two harnesses

Which agent program gets more out of the model: Mistral's Vibe or Autolith? [The rig](../engines/nemochonk/bench/harness/run.py) gives both the same task in a copy of this repository (commit `dae3616`), in a sandbox without internet, against a fresh local server with 65,536 positions. Both send `reasoning_effort` high at temperature 1. Hidden tests, the original tests and the agent's own tests grade the result. The limit is 600 s.

| Task | What the agent must do |
|---|---|
| `iowait` | Find why a file copy counts as CPU load, fix it, add a test |
| `sse` | Find why long tool calls lose their id while streaming, fix it, add a test |
| `since` | Add time filters and error handling to a report command, with tests |
| `reserve` | Add an environment variable to the shared VRAM sizing script, with tests and docs |

[Results](../results/nemochonk-harness.jsonl), 25 December, engine patches up to `0014`, 4 tasks × 2 seeds per arm (rotated order, 65,536 slot, 600 s limit; the earlier 24 December `patches up to 0012` rows for `iowait` seed 1 stay in the same file as controls):

| Arm | Passed | Timed out | Mean wall s | Total wall s | Mean req | Mean eval tok | Mean reuse | Mean reply tok | Mean reply tok/s |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **Vibe 3.2.2 + `GSQ-RCO-IQ2_S`** | **8/8** | **0/8** | **215.8** | **1,727** | 22.2 | 95,584 | 79.1% | 11,163 | **73.4** |
| Vibe 3.2.2 + `UD-Q2_K_XL` | 7/8 | 2/8 | 436.2 | 3,489 | 28.0 | 92,560 | 83.0% | 21,296 | 61.2 |
| Autolith 0.78.0 + `GSQ-RCO-IQ2_S` | 1/8 | 8/8 | 600.0 | 4,800 | 34.4 | 301,282 | 75.9% | 24,298 | 69.0 |

Per-task breakdown (seed 1 / seed 2, wall s and pass):

| Task | Vibe + IQ2_S | Vibe + UD-Q2_K_XL | Autolith + IQ2_S |
|---|---|---|---|
| `iowait` | pass 109 s / pass 97 s (73.0 / 72.8 tok/s) | pass 145 s / pass 194 s (58.7 / 59.3 tok/s) | pass\* 600 s / fail 600 s |
| `sse` | pass 205 s / pass 201 s (74.1 / 73.7 tok/s) | pass 563 s / fail 600 s (61.5 / 61.9 tok/s) | fail 600 s / fail 600 s |
| `since` | pass 229 s / pass 230 s (74.0 / 74.2 tok/s) | pass 529 s / pass 308 s (63.2 / 62.5 tok/s) | fail 600 s / fail 600 s |
| `reserve` | pass 346 s / pass 310 s (72.9 / 72.4 tok/s) | pass 550 s / pass\* 600 s (60.7 / 61.7 tok/s) | fail 600 s / fail 600 s |

\*Timed out after the passing edit was already written.

- **Harness winner: Vibe 3.2.2.** Autolith 0.78.0 timed out on 8/8 runs: 7/8 looped on `resource.edit` schema rejections (unsupported `:ANCHOR` / `:START-ANCHOR` / `:END-ANCHOR` or missing `:CONTENT`), and `reserve` seed 1 generated 26,037 tokens in a single turn until cancelled at `n_tokens = 64,997`.
- **Speed vs reply length.** Vibe + IQ2_S finished in half the wall time of Vibe + UD-Q2_K_XL (1,727 s vs 3,489 s). That combines a **+20% token-rate speedup** (73.4 vs 61.2 tok/s) with shorter sampled replies (mean 11,163 vs 21,296 tokens); shorter replies are not an engine speedup. On `UD-Q2_K_XL`, `sse` seed 2 timed out with no diff (0 failed tool calls, 28,285 reply tokens) and `reserve` seed 2 timed out right after passing tests (31,163 reply tokens).

```sh
nix build nixpkgs#mistral-vibe -o build/vibe     # autolith comes from PATH
cd engines/nemochonk/bench/harness
python3 -B check.py                              # no model: sandbox, both agents, graders
python3 -B run.py vibe sse 1                     # default GSQ-RCO-IQ2_S; output in build/harness/
```

## Evidence contract

- `git archive 7136e7b` supplies repository files, excluding the two grading case files; no weights or working-tree prompts. Escape `<` in the corpus to prevent control tokens. Insert three unique manifest entries at about 10/35/60% and a 12-row maintenance table at 85% by character. In the first two NemoChonk smoke tests the earlier reasoning mentioned the lone rollback field even when labelled separately. Fixture 3 asks for one specific site and keeps the leak check. The server's `/apply-template` and `/tokenize` size the rendered input within 128 tokens of target, including the tools. Different tokenizers may see different corpus cutoffs. For A/B use matching initial prompt hashes.
- The initial snapshot read is scripted. The model must issue **one real** `read_file` call with the exact path from the manifest. No arbitrary file access: the fixture responds only to that request, with a new release ID. The next answer must join owner, build and release as JSON. The final question tests the previously unasked rollback value. An earlier answer or reasoning containing it invalidates the probe. Check order, call ID, finish, rendered prior reasoning, usage vs actual prompt counts and three untruncated slot releases.
- Keep 4,096 generated tokens per turn, no context shift or speculation, one Q8_0 slot. The initial request must be uncached; each follow-up must reuse at least 90% of the first input. This is a proposed operational gate, not an engine guarantee. Isolate parser, template, checkpoint or cache failures before tuning.
- `record.json` starts failed and updates each turn. It carries hashes and settings, timings, first output vs visible text, SSE gap percentiles, committed `(predicted_n−1)/decode_seconds`, physical reads, faults and host memory. `--monitor` samples outside CPU and available VRAM/RAM every five seconds and at turn end. Minima are sampled, not hard bounds. Logs contain local data. Only publish reviewed summaries; label thermal/load interference and incomplete attempts. Sum HTTP durations for request time; template sizing, monitoring between calls and startup are separate.
- `--edit` requires `bwrap` and adds two branches, for five releases total or six with a retry. Replace the rollback question with a one-edit repair of a broken pooled throughput metric. The [sandbox](../bench/check_turns.py) checks 7 ordinary and 4 held-out cases (buggy control 3/11, reference repair 11/11). One retry against the original source gets feedback on the first failed ordinary test only. Then rewind further, replace only the tool result with a different release and verify the updated JSON. Retain reasoning on each common prefix. Next test cancellation and reconnects. Passing one repair cannot establish general coding quality.
