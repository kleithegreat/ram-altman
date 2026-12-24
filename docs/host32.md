# 32 GB host: hardware boundary and baseline

## Hardware change · 21 December 2026

Same NixOS desktop, Core i5-11400 and RTX 3080 10 GB. Owner-reported DIMM settings (`dmidecode` confirmed 3,200 MT/s on all four). Linux reported 31,956 MiB physical memory and 31,955 MiB swap after the change. Zstd zram consumes physical memory; its logical size is not additional RAM.

| | Original Wave 3 host | New host |
|---|---|---|
| DIMMs | 2 × 8 GB Corsair | 4 × 8 GB, one of each kit per channel |
| DDR4 | 3,600 MT/s, XMP | 3,200 MT/s, manual, XMP disabled |
| Primary timings | 18-22-22-42 | 18-22-22-42 |
| Command rate / DRAM voltage | unknown / 1.35 V rated | 2T / 1.35 V |
| Zstd zram | 16 GB | 32 GB |

- A1/B1: Crucial Ballistix `BL8G32C16U4B.8FE`, DDR4-3200 CL16.
- A2/B2: Corsair Vengeance LPX `CMK16GX4M2D3600C18` ver 4.33, DDR4-3600 CL18.

**Provisionally stable.** Around 2024 the Ballistix kit at XMP 3200 coincided with intermittent game crashes, application errors, freezes and occasional memory-related BSODs despite passing memory tests. Replacing it with the Corsair kit resolved the symptoms. The cause was never established. The new mixed configuration uses relaxed timings. The owner reported zero incidents/errors in five-minute individual tests of each Ballistix DIMM with XMP off, then 20 minutes with all four at 2133 (23.00 GB/s) and 20 minutes at 3200 (29.76 GB/s), using `stressapptest -W -m 6 -M 24000 -s 1200` for the combined runs. No overnight validation reported. These are stress-test figures, not inference or sustained DRAM bandwidth measurements.

**Triage rule.** The [top-k membership variation, different sampled paths and isolated FP32 row 3,848](archive/decode.md#long-context-repeatability) all predate reinstallation of the Ballistix kit. So do the repaired checker crash and the 237.70 GB read outlier. Preserve the same numerical and correctness gates. For a *new* unexplained mismatch, crash, CUDA error or corrupt artifact, save hashes, exact inputs and logs, repeat on the same backend and check software and hardware evidence. If suspicious, coordinate a control at 2133 or on the original Corsair kit before a long debugging effort. Never overlap dedicated memory stress tests and performance measurements.

### Unexplained reset · 23 December 2026

The desktop powered off instantly (owner's observation) about 00:10:22 local and booted again at 00:11:53. **Cause unknown.** It came after 29.5 hours of uptime and most of a day of inference runs.

- **Running:** `engines/qwen4/bench/profile_run.sh x131 medium 1024 -- --auto-width --scratch-loan --long -c 131072`, started seconds earlier (its log and load samples were never written to disk), with a browser open. `nix run .#chat` was started just before; its API checks did not run because of a wrong option. The planned width was 4,096 with 2,338 MiB of compute scratch and 1,280 MiB reserve. This combination had not been run before.
- **Logs:** no shutdown sequence, Xid, machine check, out-of-memory, lockup or I/O error. A sudden reset can lose the last seconds of log, so this does not rule out any of them.
- **Repeat:** the same command completed at 00:34 with the stock limit. GPU draw sampled about every 50 ms: median 204, p99 283, maximum 284 W, 50 °C. Sampling this slow cannot see millisecond spikes. One pass does not establish stability.
- **Second power-off, 00:50:02,** about 38 minutes later: seed 44 of a graded `--agent -c 131072 -ctk q8_0 -ctv q8_0` session, roughly 10 s after its server started, during 50K prefill at width 4,096. That is the same phase and context as the first. The 100 ms power log survived: 226–278 W in the last seconds, 302 W maximum over 13 minutes, 52 °C. Again no logged error.
- **Pattern, weak:** two of seven 50K prompts at 131,072 positions ended this way, against none of about 19 comparable 65,536-position runs at width 4,096. This may be chance.
- **After:** ext4 journal recovery only. Git objects and the server's store paths verify. Working-tree changes survived.
- **Candidates, untested:** an instant power-off fits power delivery best, such as the supply tripping on a GPU transient (320 W limit). The mixed DIMMs or a driver fault remain possible. The supply is an NZXT C650 (650 W, 2021); NVIDIA recommends 750 W for this card. The owner chose not to cap GPU power, so later runs use the stock 320 W limit. Follow the triage rule above before more long runs; do not treat `-c 131072` as safe or as the cause.

**Third abrupt restart, around 16:12 local.** The Cascade IQ4_NL 8K control (65,536 positions, width 2048, 3,072 MiB expert cache) created `record.json` at 16:11:53 and `server.log` at 16:11:56. Both survived as zero bytes. Last retained journal entry 16:11:09, next boot 16:12:18, filesystem journal recovery and FAT dirty bit. No shutdown sequence or logged Xid, machine check, thermal event or OOM. Exact phase and power draw unknown. The 4,864 MiB cell never started. Git objects, both launcher store paths, stock engine and both FiskQ whole-file hashes verified after reboot.

This breaks the association with a single model, width or 131K allocation. The owner also observed a room light dimming; timing relative to the resets is unknown. A supply voltage drop is plausible, but neither the circuit nor the PC's power supply has been isolated. GPU telemetry cannot measure wall voltage or rule out a short transient.

**Capped restart:** the owner set `sudo nvidia-smi -i 0 -pl 180` after the third reset. Verify `enforced.power.limit` before every run; persistence was disabled. [Two short IQ4_NL trials](cascade.md#180-w-cache-comparison--23-december) finished without a reset or new kernel hardware errors. Sampled GPU draw p99 / max: 177.65 / 179.99 and 184.77 / 212.86 W, temperatures ≤53.12 °C. A power limit is not an instantaneous cutoff. This does not establish stability or diagnose the power-offs. Stop on renewed dimming or hardware faults.

**Fourth reset, with 180 W enforced. GPU queue stopped.** [Partial record and hashes](../results/nemochonk-reset-180w.jsonl), local time 23 December. Boot `59468221…` ended without shutdown; boot `a8cc1268…` began at 16:27:49 with journal recovery, no pstore report and the stock 320 W limit restored. Git objects, launcher and patched engine store paths verified.

- `BUDGET=1 bench/agent_wave.sh nemochonk build/agents/180w/nemo-budget smoke`. NemoChonk UD-Q2_K_XL `230bd636`, patched `e251ff1f`, one 65,536 Q8_0 slot, width 4096, no PLE or speculation. Embedded template with thinking and reasoning preservation, temperature 1 / top-p 1 / top-k 40 / min-p .005, planned seed 42. Fresh server, OS cache retained. 26,442 MiB available at admission, pinned pool **off**. Expert budget 1,120 MiB, allocated 1,111.22. The server accepted an 8,051-token uncached request about nine seconds after startup. The log ends mid-write (168 zero bytes); no completed turn, template digest or prompt hash survived. Exact phase at reset unknown.
- Synchronous telemetry: **352 samples**, 16:26:54.034–16:27:29.217. Enforced limit 180 W throughout. Peak draw 194.65 W at 16:27:27.413, maximum GPU temperature 47.97 °C. Last sample **139.40 W, 46.66 °C, 506 MiB free** (6 MiB short of the target reserve). No observed GPU thermal excursion or allocation failure. Neither a short power transient nor a system-side fault can be excluded.
- At 16:27:00 `prepare_slab_obj_exts_hook, radix_tree_node: Failed to create slab extension vector!` was the last kernel message. [Linux 6.18.68 `mm/slub.c`](https://github.com/gregkh/linux/blob/v6.18.68/mm/slub.c#L2241-L2281) warns once and skips allocation tagging when profiling metadata cannot be allocated. This is not a DIMM error report or an OOM kill. No recorded Xid, machine check, panic or I/O error. The last journal entry predates the final GPU sample by five seconds.
- **Next:** see the follow-up below. No more load trials on the present setup; lowering the GPU limit alone did not resolve the fault.

**Follow-up, no load applied.** The owner saw no light dimming at the fourth reset. In all four the PC shut off at once and restarted without the power button being touched.

- **Off time is seconds.** Kernel start minus `systemd-analyze` firmware and loader time puts firmware entry about 4.5 s after the last GPU sample in the fourth reset, 6 s after the approximate time of the second and 7 s after the third run created its server log. The first is not bounded this tightly.
- **Not an ordinary kernel panic:** `kernel.panic=0` and the oops, warn and lockup panics are off, so a panic would hang rather than reboot. systemd does not arm a watchdog.
- **Sustained GPU overload is unlikely** at a sampled 195 W peak on a 650 W supply. Overcurrent protection usually latches off until mains power is cycled, which also fits poorly with an automatic restart; this was not checked for the C650. A brief power-good dropout, motherboard power delivery, or a CPU or memory-controller fault that resets the platform all still fit.
- **CPU power is uncapped.** RAPL `long_term` and `short_term` both read 4,095 W. The 180 W cap covered only the GPU, and no run recorded CPU package power (`energy_uj` is root-only).
- **Common phase:** all four came within about 35 s of a server launch, during loading or early prefill where the phase is known, when CPU, DRAM, PCIe and GPU load change together.
- **Memory retraining, weak:** firmware took 49.8 s after the first reset, against 11.5–12.5 s on the later boots. Among the last 16 boots, the only others above 20 s followed the 21 December DIMM and timing changes.
- **Correction:** the first reset was not the first unclean end in the journal. Boot `7e6ad57f…` stopped at 00:22:41 on 17 December with no shutdown sequence, on the original Corsair pair, with no inference found running. The next kernel started 99 s later. `last` lists others from March to October whose journals are gone. Hangs or manual power-offs would look the same, so the owner must say whether any were spontaneous.

**Fifth reset, all four DIMMs at 2133 MT/s and 1.2 V, 180 W cap.** `dmidecode` confirmed the settings. [Ten launches](../results/reset-trials-2133.jsonl) of the fourth run's 8K workload (r01 with the repair and rewind turns, the rest retrieval only): eight passed, r08 hit a CUDA out-of-memory abort, r10 reset the host. r08 followed a lowered launch threshold (`NEED_MIB=8500`) with a busy browser, and is not a hardware event.

- **r10:** started 17:14:20.8, last sample 17:14:40.7 at 187.8 W GPU, 34.7 W CPU package, 48.3 °C, 197 MiB free. Passing runs with the same pinned pool began prefill 20–23 s after launch, so this was about the start of prefill. No Xid, machine check, or panic logged. Firmware entry about 4 s later.
- **Not total power:** across the trials the CPU package peaked at 72 W and the GPU at 212 W. Lower memory speed did not stop the resets, which weakens the timing explanation but does not clear the mixed kit.
- **Why the night of 23 December was clean:** 67 of 72 server logs from 01:10–05:00 had prompts under 1,000 tokens. Only four paired a prompt of at least 4,000 tokens with width ≥2048. That night ran uncapped at up to 302 W. Launching and decoding alone did not trigger it. At roughly one reset per ten large-prompt launches, four clean ones are unremarkable.
- **Common factor:** the second and fourth resets were in large-prompt prefill at width 4096, the fifth at about its start. The first and third left no phase record.

**Leading suspect: `gpu_unlock`.** Active in every reset, installed 28 November. [Upstream #407](https://github.com/Zagitta/gpu-unlock/issues/407) reports the same version `7eb51bc` on two GA102 cards: instant unlogged resets seconds into MoE prefill, at lower power than passing runs, 5/5 with the unlock and none after removing it. That is one reporter with a different platform and two GPUs; a commenter's dual GA102 system is stable. It is a match of symptoms, not proof here. Our resets are intermittent, not on every second process.

**Unlock off: 29 of 29 launches passed.** [Trials](../results/reset-trials-unlock-off.jsonl), 17:33–18:02 on 23 December, after a full power-off, with the 2133 memory setting, 180 W cap and 8K workload unchanged. `ram-hardware` measured BF16→FP32 at 59.42 TFLOP/s, against 118.58 unlocked, confirming the stock rate. GPU peaked at 218 W, with no hardware errors in the kernel log. Ignore the `cpu.max_w` values above 90 W in r11, r12, r17, r21 and r28: the meter stalled between reading the clock and the energy counter. It now retries stalled reads.

- At the earlier rate of about one reset in ten, 29 clean launches have about a 5% chance. This **supports** the unlock as the cause; it does not prove it.
- Not matched: a browser was busy during the unlocked trials, while the desktop was mostly quiet here. The pinned pool was on in all 29, but only in r05–r09 of the unlocked trials (r10 not recorded).

**Next, one change at a time, unlock still off:** restore 3200 MT/s, then the stock 320 W limit, repeating the 8K trials after each. Make the change permanent by removing `gpu_unlock.targets=all` from the host configuration; until then **every normal boot turns the unlock back on**. If a reset occurs without it, check the supply and cables next, then the original Corsair pair.

## What the comparison can tell us

The [16 GB runs](archive/decode.md#completed-200k-answers) are historical controls. This is a whole-system comparison: capacity doubled, transfer rate fell 11.1%, DIMM population, command settings and zram changed. A [cgroup budget](archive/tuning.md#memory-limited-host) can isolate memory pressure on the new host but cannot reproduce the old DIMMs or speed. Keep the original results, `bench/budget.sh` and constrained-memory placement fallback.

Use the same server `b12977-1579b02`, Wave 3 dense `d3ac9b7b…` and sparse `265d74c5…` plugins, IQ3_XXS `97be0ad8…`, lazy Q8_0 PLE `537fac73…` and embedded Jinja `32f281fe…`. High effort, temperature 1, top-k 20, top-p .95, min-p 0, seed 43, no speculation, one Q8_0 slot, direct uploads, automatic readahead. Each request uses a fresh server and uncached prompt. Distinguish **Linux file cache** from server KV reuse and the VRAM expert cache. Keep the existing placement policy until the baseline is verified.

## Unchanged 200K baseline

**Background service correction.** The owner stopped Magnitude during the experiments. The user journal for `magnitude-serve.service` on 21 December (local UTC−05:00) shows model assessment completion at 19:15:18 during `01-dense` prefill, stopping at 20:14:56 and stopped at 20:14:57. The unit's 7.2 GiB lifetime memory peak is not an instantaneous reading. A sleeping worker at a spot check did not establish an idle host. The first 2,048 MiB pair, the smaller short controls and both 1,536 MiB sparse runs overlapped the service lifetime. The 1,536 MiB dense request ran 20:02:35–20:15:52, so shutdown was during its last minute of decode. Keep these as observations and correctness evidence; use fresh post-shutdown sessions for speed comparisons. The reverse 2,048 MiB pair began at 20:16:24 after shutdown. Times are from `meta.json` and `request.json` modification times, rounded to seconds.

[New sessions](../results/host32-200k.jsonl) and historical [forward](../results/wave3-200k-full.jsonl) and [reverse](../results/wave3-200k-full-reverse.jsonl) sessions: 200,376 uncached prompt tokens, quoted snapshot `00209ff`, request `06604876…`, 221,184 Q8_0 positions, 0 static + 2,048 MiB cached experts, 7,742 MiB projected, 768 MiB reserve. The two 32 GB pairs were separated by other benchmarks, including a model-file eviction before the 1,536 MiB trials. The 16 GB cache state was not sampled; its p50s below come from the preserved raw client traces.

| RAM / order | Plugin | Generated | Prefill s | Decode s | Committed tok/s | HTTP s | Gap p50 / p95 / p99 ms | Reads GB | Major faults |
|---|---|---:|---:|---:|---:|---:|---|---:|---:|
| 16 GB 1 | dense | 12,387 | 361.53 | 366.68 | 33.78 | 728.41 | 28.87 / 36.66 / 56.05 | 23.12 | 122,981 |
| 16 GB 2 | sparse | 12,387 | 347.84 | 186.97 | 66.25 | 535.02 | 14.44 / 20.81 / 31.57 | 16.54 | 93,911 |
| 16 GB 3 | sparse | 12,387 | 341.19 | 183.41 | 67.53 | 524.71 | 14.26 / 20.23 / 30.41 | 14.94 | 87,305 |
| 16 GB 4 | dense | 13,651 | 490.82 | 378.74 | 36.04 | 869.74 | 27.35 / 32.63 / 50.48 | 237.70 | 356,688 |
| 32 GB 1 | dense | 15,140 | 368.25 | 449.56 | 33.67 | 817.91 | 29.11 / 36.34 / 49.22 | 15.95 | 18,027 |
| 32 GB 2 | sparse | 12,387 | 417.47 | 208.69 | 59.35 | 626.25 | 16.10 / 24.33 / 35.09 | 6.17 | 20,600 |
| 32 GB 3, after stop | sparse | 12,387 | 378.97 | 205.52 | 60.27 | 584.57 | 16.05 / 23.36 / 30.85 | 0.77 | 0 |
| 32 GB 4, after stop | dense | 12,857 | 355.31 | 367.03 | 35.03 | 722.41 | 28.13 / 33.98 / 51.84 | 4.74 | 1,242 |

All four responses stopped naturally with 3/3 exact labeled codes and no truncation. Sparse twice reproduced the earlier text `9bd0696d…` and 886,628,868,096 upload bytes. Dense generated different summaries (`6c027144…`, `bb4e3d3e…`), sharing the first 18,908 and 22,909 reasoning characters respectively with the old reverse dense run. These are not matched-output dense/sparse pairs. Budget checks rejected the first attempts at runs 3 and 4 with only 1,732 and 1,805 MiB available for experts. Short trials intervened before the last retry. See below for a second, uninterrupted sparse → dense sequence.

| 32 GB run | Experts cached MiB: prelaunch / ready / end | PLE cached MiB: prelaunch / ready / end | Startup s / GB read | Through first output GB / faults | Remaining GB / faults |
|---|---|---|---|---|---|
| Dense | 0 / 1,824 / 11,542 | 0.12 / 0.38 / 58.48 | 4.71 / 3.95 | 14.88 / 16,109 | 1.07 / 1,918 |
| Sparse | 11,542 / 11,542 / 11,497 | 58.48 / 58.73 / 145.91 | 2.41 / 0.81 | 5.51 / 12,570 | 0.65 / 8,030 |
| Sparse after stop | 11,544 / 11,544 / 11,544 | 3,730 / 3,731 / 3,189 | 1.75 / <0.001 | 0.712 / 0 | 0.055 / 0 |
| Dense after stop | 11,548 / 11,548 / 11,548 | 130 / 130 / 4,441 | 1.64 / 0 | 4.46 / 1,211 | 0.28 / 31 |

At request end, at least 99.55% of routed expert bytes were resident. Even a nearly resident expert pool does not imply that the entire working set is hot. The end snapshots cannot attribute the remaining I/O to PLE or distinguish newly faulted pages from pages evicted during the request.

## Post-shutdown 200K controls

[Five serial runs](../results/host32-post-stop.jsonl) of the same frozen request, all 7,742 MiB projected, fresh server each time. Evict only the two unmapped model files before run 1, then retain Linux cache. The mixed arm trades 953 MiB of dynamic cache for three static GPU layers (`--n-cpu-moe 37 --moe-cache-mib 1095`). All five stopped naturally with 3/3 labeled recall, no truncation and zero process swap at request end.

| Order | Plugin / placement | Generated | Prefill s | Decode s | Committed tok/s | HTTP s | Client gaps p50 / p95 / p99 ms | Reads GB | Major faults |
|---|---|---:|---:|---:|---:|---:|---|---:|---:|
| 1 cold | sparse 0 + 2048 | 12,387 | 378.15 | 199.25 | 62.16 | 577.48 | 15.61 / 21.90 / 29.31 | 15.116 | 14,507 |
| 2 warm | sparse 0 + 2048 | 12,564 | 365.43 | 199.04 | 63.12 | 564.55 | 15.35 / 22.10 / 28.80 | 0.120 | 9 |
| 3 warm | sparse 3 + 1095 | 6,266 | 356.77 | 117.85 | 53.16 | 474.70 | 18.51 / 24.80 / 29.12 | 0.127 | 8 |
| 4 warm | sparse 0 + 2048 | 12,387 | 349.91 | 199.13 | 62.20 | 549.11 | 15.62 / 22.02 / 28.31 | 0.013 | 0 |
| 5 warm | dense 0 + 2048 | 15,211 | 369.33 | 450.32 | 33.78 | 819.73 | 29.16 / 35.51 / 42.85 | 3.446 | 55 |

**Matched answers: 1 vs 4.** Both produced `9bd0696d…`, including the [known factual error](archive/decode.md#completed-200k-answers), and identical upload totals. Ready time fell 4.73 → 1.76 s. Prelaunch expert / PLE occupancy went from 0 / 0 to 11,546 / 4,591 MiB. Through first output, reads fell from 14.54 GB and 14,037 major faults to zero; afterwards, from 577 MB and 470 faults to 13 MB and zero faults. HTTP saved 28.37 s, almost all during prefill. Decode was essentially flat. The warm repeat still ran 6–8% below the two matched 16 GB sparse controls; do not attribute that difference to memory frequency alone.

**Placement and repeatability.** Run 2 shared the first 18,105 reasoning characters with run 1, consistent with the pre-upgrade branching point. In run 3 only 23 matched. Its shorter HTTP time reflects much less generation; this does not establish faster inference or equivalent quality. Keep dynamic-only for this workload. Run 5 immediately followed run 4 and started with 11,546 MiB of experts and 4,521 MiB of PLE cached. It read 3.16 GB through first output and 0.29 GB after (37 / 18 faults), ending with only 93 MiB PLE cached. **The 237.70 GB event did not recur** in any of the twelve full 32 GB IQ3_XXS requests. This does not identify the earlier cause.

**Actual token latency.** The [separate sampler-clock diagnostic](../results/host32-clock.jsonl) used the same 200,376-token input, sparse 0 + 2,048 MiB and 1,024 capped draws, warm files, zero request reads or major faults. The 1,023 draw gaps had **p50/p95/p99 16.04 / 21.89 / 25.10 ms**. Their span (16,794.0994 ms) matched server decode time (16,794.099 ms). Only 1,003 output deltas arrived; their gaps were 16.08 / 23.07 / 32.55 ms. This is an early decode diagnostic, not a completed answer.

## Cold versus warm 200K

These earlier 1,536 MiB trials overlap Magnitude. Prefer the [post-shutdown controls](#post-shutdown-200k-controls) above.

The [cold/warm pair](../results/host32-cold-warm.jsonl) uses the same sparse plugin and request as above but **1,536 MiB** of dynamic expert cache (7,235 MiB projected) to fit the active desktop. Both fresh servers generated the same 12,387-token answer (`9bd0696d…`), recalled all three labeled codes and uploaded 1,192,731,320,320 bytes. Neither process reported swap at request end. With both model files unmapped, `python3 bench/evict.py "$MODEL" "$PLE"` requested eviction of clean file pages once before the first launch. The prelaunch probe confirmed zero residency. No forced eviction before the second launch.

| Metric | Cold file cache | Warm file cache |
|---|---:|---:|
| Target expert / PLE cached before launch, MiB | 0 / 0 | 11,543.54 / 525.01 |
| Server ready s / startup reads GB | 4.87 / 3.84 | 1.73 / 0.014 |
| Server prefill s | 400.39 | 390.01 |
| Server decode s / committed tok/s | 233.02 / 53.15 | 244.28 / 50.70 |
| First visible content / third labeled code s | 531.90 / 533.05 | 524.73 / 526.10 |
| HTTP through stop s | 633.49 | 634.37 |
| Client output gaps p50 / p95 / p99 ms | 18.25 / 26.21 / 35.05 | 19.14 / 28.28 / 37.49 |
| Through first output GB / major faults | 14.92 / 13,717 | 4.71 / 313 |
| After first output GB / major faults | 0.79 / 543 | 0.58 / 93 |
| Target expert / PLE cached at end, MiB | 11,543.54 / 525.01 | 11,544.16 / 173.77 |

Warming reduced request reads **15.72 → 5.29 GB** and major faults **14,260 → 406**. Prefill saved 10.38 s but decode took 11.26 s longer. This pair shows a clear I/O reduction without a measured end-to-end gain. The already warm expert pages make another full host copy a low priority.

**Warm dense control.** The first follow-up launch was refused with only 1,384 MiB available for experts. Once the original 1,536 MiB budget fit again, `04-warm-dense` reproduced the same answer and uploads. It took 395.68 s to prefill and 400.02 s to decode, with 31.74 / 40.31 / 57.15 ms client p50/p95/p99 gaps. Warm dense vs sparse: **30.96 vs 50.70 committed tok/s**, **795.79 vs 634.37 s HTTP** (20.28% less). Dense read 4.59 GB through first output and 0.31 GB afterwards, with 2,337 and 3,251 major faults respectively. Both started with about 11,544 MiB resident experts, but dense started with 170 MiB cached PLE vs 525 MiB for sparse, ended with 3,730 MiB cached PLE and reported 810 MiB process swap vs zero for sparse. The wall-time difference includes these host-state changes.

## Numerical and short controls

- [Q8_0 diagnostic](../results/host32-q8-logits.jsonl): 9,979 prompt tokens, seed 42, 16,384 positions, 512/512 batch, 0 + 3,900 MiB, `probe.so` without CUPTI. Both plugins matched 128 sampled IDs and all 128 × 248,320 FP32 values. Digest `47b6026f…` matches [16 GB](../results/wave3-q8-diagnostic.jsonl).
- [F16 diagnostic](../results/host32-short-logits.jsonl): 65,536 positions, 256/256 batch, `server-fused2` plugin, 0 + **3,400** MiB. All 512 FP32 rows matched the [16 GB digest](../results/wave3-logits.jsonl) `5d659a98…` despite the different cache budget. The original 4,400 MiB plan required more free VRAM than available.
- [Four uninstrumented short sessions](../results/host32-short.jsonl) at that smaller budget matched the original prompts and all 16 generated token sequences. Pooled warm decode **88.22 committed tok/s**, 27.54 s mean HTTP for the three warm turns. The last three processes recorded zero request reads and major faults. Uploads were 113.87 GB/process versus 74.93 GB at 4,400 MiB. Do not interpret the difference from 105.01 tok/s as a RAM speed effect.

For F16 run `engines/qwen4/bench/serve_decode.py` as in the [short protocol](archive/decode.md#matched-short-decode-21-december-2026) with the Wave 3 dense plugin, `--n-cpu-moe 40 --moe-cache-mib 3400`, 768 tokens for timing and 128 with `probe.so` and `RAM_PROBE_LOGITS` for the separate diagnostic. Use `engines/qwen4/bench/decode_report.py` on each group. For Q8_0 follow the [9,979-token control](archive/decode.md#long-context-ab-protocol) with `probe.so` instead of `trace.so` and compare with `engines/qwen4/bench/long_logits.py`.

## 200K protocol

Use the [frozen archive](archive/decode.md#long-context-ab-protocol) and the 20,480-token generation budget. Run serially on an idle host. Check `systemctl --user is-active magnitude-serve.service`, other inference and stress processes and GPU use before starting. Record any interruptions. `MODEL` and `PLE` are the original weight paths. Generate the layout once with `result/bin/qwen --inspect >build/layout.json` using those same files. Use a fresh output root.

```sh
source engines/qwen4/model-paths.sh
resolve_weights
export MODEL PLE
snapshot=$(mktemp -d)
git archive 00209ff | tar -xf - -C "$snapshot"
for session in 01-dense 02-sparse 03-sparse 04-dense; do
    case $session in *dense) arm=w3-backend;; *sparse) arm=w3-sparse;; esac
    GGML_BACKEND_PATH="$PWD/build/$arm/lib/ggml-cuda.so" \
    python3 -B engines/qwen4/bench/long_decode.py --out "build/b32-full/$session" \
        --host-layout build/layout.json --repo-dir "$snapshot" --quote-chat-markers \
        --target-tokens 200000 --chars-per-token 3.155368652422251 --seed 43 \
        --tokens 20480 --timeout 7200 -- --long -c 221184 --n-cpu-moe 40 \
        --moe-cache-mib 2048 -b 512 -ub 512 --fit-target 768 || exit
done
python3 -B engines/qwen4/bench/long_decode.py --audit build/b32-full
```

`--host-layout` uses Linux `mincore` on private mappings of read-only files before launch, before the request and after the request, outside HTTP timing. Count only tensor bytes covered by resident file pages, including partial boundary pages. The 120 routed tensors in blocks 0–39 total 11,548 MiB; block 40 is the draft head. PLE is a separate 21,760,487,424-byte embedding. `main_cached` includes experts; do not add them twice. Residency is a point-in-time page-cache observation, not process RSS, GPU hits or per-file disk traffic.

The client samples `/proc` once at the first nonempty output event, including reasoning. `to_first_output` and `after_first_output` approximate prefill and generation I/O; they include HTTP effects and may straddle a decode step. Startup is separate. Process `read_bytes` includes readahead. Gap percentiles describe client output events, which can coalesce tokens. Committed throughput always uses server `(predicted_n - 1) / decode_seconds`.

For separate **sampler latency** diagnostics, build `nix build .#probe --builders '' -o build/b32-probe` and set `LD_PRELOAD="$PWD/build/b32-probe/lib/probe.so" RAM_PROBE_SAMPLE_CLOCK=1` only on the benchmark command. Use fresh single-slot sessions, no speculation, no logits or CUPTI. The probe records a monotonic timestamp immediately after each target draw without forcing an extra `llama_synchronize`. The auditor requires one draw per committed token and positive gaps. Keep logs with token IDs private; report only digests and aggregates. Exclude clock runs from throughput comparisons.

For separate **expert prewarming**, run `python3 -B bench/residency.py build/layout.json "$MODEL" "$PLE" --touch-experts` before launch. It visits the target expert pages in file order and releases the read-only mapping. It does not lock pages; Linux may read adjacent data or reclaim it. Omit the flag to measure without touching. Account for prewarm time separately.

### Short placement and transfer protocol

Use the same `MODEL`, `PLE` and `build/layout.json` as above, with the short dense plugin and separate probe build. Run serially. To recheck without inference, append `--audit` to either command.

```sh
export GGML_BACKEND_PATH="$PWD/build/w3-backend/lib/ggml-cuda.so"
nix build .#probe --builders '' -o build/probe
python3 -B engines/qwen4/bench/host_trials.py logits build/host-logits >build/host-logits.jsonl
python3 -B engines/qwen4/bench/host_trials.py short build/host-short >build/host-short.jsonl
```

The short run measures base, async direct (`RAM_ASYNC_MOE=1 RAM_ASYNC_DIRECT=1`), touch only, both, and six static layers, then reverses order. Dynamic-only arms use 3,400 MiB; the mixed arm uses 1,504 MiB plus six layers, within 10 MiB of the same projected total. Compare identical token sequences and uploads for transfer changes. Use the 128-token diagnostic to check FP32 rows separately from the 768-token timing runs. Session `ready_s` excludes expert prewarming, which is charged separately in `host.touch_s`. Repeated warm turns omit each process's first request.

[Post-shutdown measurements](../results/host32-trials-short.jsonl), two sessions per arm. All 40 sequences matched their corresponding reference IDs. In the [separate probe](../results/host32-trials-logits.jsonl), base, both and mixed each matched all 512 historical FP32 rows. Projected VRAM was 7,136 MiB dynamic vs 7,132 MiB mixed. The last column sums prewarming, ready and all four HTTP turns, averaged per process.

| Arm | Pooled warm committed tok/s | Three warm HTTP turns s | Upload GB/process | Including startup and first turn s |
|---|---:|---:|---:|---:|
| Base | 93.55 | 25.93 | 113.87 | 36.71 |
| Async direct | 93.08 | 26.04 | 113.87 | 36.74 |
| Touch | 94.15 | 25.76 | 113.87 | 36.55 |
| Both | 92.00 | 26.34 | 113.87 | 37.42 |
| Six static | 75.47 | 31.91 | 201.25 | 44.82 |

Dynamic-only was 24% faster than the tested mixed placement, with 87.37 GB less upload traffic per process. Prewarming reached all 11,548 MiB at launch but three of four timing runs already had full expert residency. It cost 0.29–0.41 s. The small differences between dynamic arms were below the base session spread (90.70–96.59 tok/s). Keep normal demand paging and direct uploads. This experiment did not test cold prewarming, a pinned full pool, or performance under a tight cgroup limit.

## Higher-precision candidate

The [pinned ISTA release](https://huggingface.co/ISTA-DASLab/Qwen4-35B-A3B-GSQ-RCO-GGUF/tree/38e9fe264223145a2c0b52e77d569da0a1161e9f) offers **Q4_K_S** (4.50 bpw), not Q4_K_M. Its first shard is 20,924,383,520 bytes (`1176f80c…`), or 19.49 GiB; reuse the existing lazy Q8_0 PLE. Together the files are 39.75 GiB. They need not both be resident.

To inspect the verified shard in a separate experiment directory, start with the original `MODEL` and `PLE` resolved above:

```sh
q4=$(engines/qwen4/fetch Q4_K_S build/weights/38e9fe264223145a2c0b52e77d569da0a1161e9f) || exit
MODEL="$q4" PLE="$PLE" result/bin/qwen --inspect >build/layout-q4.json
MODEL="$q4" PLE="$PLE" build/server-fused2/bin/ram-server --plan --n-cpu-moe 40
```

**Local GGUF inspection:** after SHA-256 verification, `qwen --inspect` confirmed the [published allocation](https://huggingface.co/ISTA-DASLab/Qwen4-35B-A3B-GSQ-RCO-GGUF/blob/38e9fe264223145a2c0b52e77d569da0a1161e9f/tensor-allocation/Qwen4-35B-A3B-GSQ-RCO-Q4_K_S.rco-allocation.txt) for blocks 0–39: 91 IQ4_XS, 19 Q4_K, 8 Q3_K and 2 Q2_K expert tensors. Their sizes sum to **16,160 MiB** versus 11,548 MiB (+40%). None of these types matches the [six-type routed fast path](../engines/qwen4/kernels/routed-types.cuh). Use explicit `MODEL` and `PLE` with manual budgets; `--decode` currently requires IQ3_XXS. The publisher's [model card](https://huggingface.co/ISTA-DASLab/Qwen4-35B-A3B-GSQ-RCO-GGUF/blob/38e9fe264223145a2c0b52e77d569da0a1161e9f/README.md) reports no clear advantage over Q3_K on its suite.

### Graded short answers

[Two fresh servers](../results/host32-quants.jsonl), IQ3_XXS `97be0ad8…` then Q4_K_S `38e9fe26…`, same Wave 3 dense plugin, lazy Q8_0 PLE, template and sampler as above except seed 42. One 65,536 F16 slot, 256/256 batch, no static layers, 896 MiB reserve. IQ used 3,400 MiB cache (7,136 MiB projected); Q4 used 2,820 MiB (7,138 MiB projected). Model and PLE files were cold at each launch. Each server took [math](../bench/prompts/math.txt) then [code](../bench/prompts/code.txt); Linux and GPU expert caches carried over. We excluded an initial IQ trial with 13 reused template tokens. The recorded pairs match request hashes, have zero cached prompt tokens and stopped naturally before 8,192 tokens.

| Task / quant | Generated | Committed tok/s | First visible s | HTTP s | Request reads GB | Major faults |
|---|---:|---:|---:|---:|---:|---:|
| Math IQ | 1,011 | 71.12 | 11.58 | 20.21 | 9.42 | 13,371 |
| Math Q4 | 934 | 44.02 | 17.98 | 30.22 | 13.01 | 26,376 |
| Code IQ | 4,181 | 84.04 | 22.25 | 50.60 | 0.98 | 1,884 |
| Code Q4 | 7,402 | 50.46 | 94.45 | 147.91 | 2.10 | 4,764 |

Both answered **7/22** and checked the complementary counts 35 + 105 + 10 out of 220. Both explained sorting and a linear sweep, gave the requested categories of tests and passed [3,616/3,616 independent cases each](../results/host32-intervals.jsonl), in IQ then Q4 order. An IQ comment incorrectly described the `else` as strictly greater; its implementation and prose correctly handle equality. The [sandbox checker](../bench/check_intervals.py) tests the first function on every ordered sequence of zero through three intervals with −2 ≤ start ≤ end ≤ 2. Its oracle groups by shared integer points, including duplicates, empty intervals, adjacency and bridging. It does not grade prose. A deliberately adjacency-merging implementation failed 566 cases.

At the end of code, IQ had 11,449 of 11,548 MiB experts cached; Q4 had 15,867 of 16,160 MiB. Q4 fits with a lazy PLE but took longer on both questions. Its code response also used more reasoning (16,687 vs 6,770 characters). Two different sampled answers per model cannot establish broad quality or isolate the effect of precision from kernel coverage and cache capacity.

To reproduce, set `MODEL`, `PLE`, `q4` and both layouts as above. Use unmapped files on an idle host. `--audit` on a session directory reconstructs the row without inference. The checker requires Bubblewrap (`nix develop`).

```sh
export GGML_BACKEND_PATH="$PWD/build/w3-backend/lib/ggml-cuda.so"
python3 -B bench/evict.py "$MODEL" "$PLE"
python3 -B engines/qwen4/bench/quant_session.py build/quant/iq --layout build/layout.json --cache-mib 3400
python3 -B bench/evict.py "$q4" "$PLE"
MODEL="$q4" python3 -B engines/qwen4/bench/quant_session.py build/quant/q4 --layout build/layout-q4.json --cache-mib 2820
python3 -B bench/check_intervals.py build/quant/{iq,q4}/code.json
```

### Cold 200K quant comparison

[Q4_K_S](../results/host32-q4-200k.jsonl) vs [IQ3_XXS run 1](../results/host32-post-stop.jsonl), both after Magnitude stopped. Same sparse plugin, template, Q8_0 PLE and KV/index, 221,184 positions, 512/512 batch, 768 MiB reserve, seed 43, request `06604876…` and 200,376 uncached prompt tokens. Both weight files had zero residency at launch. Reproduce with the 200K protocol above, substituting `MODEL="$q4"`, `--host-layout build/layout-q4.json` and `--moe-cache-mib 1455` after file-scoped eviction. Use a new output directory.

| Metric | IQ3_XXS | Q4_K_S |
|---|---:|---:|
| Dynamic cache / projected GPU MiB | 2,048 / 7,742 | 1,455 / 7,741 |
| Server ready s / startup reads GB | 4.73 / 3.84 | 4.45 / 4.56 |
| Prefill s / HTTP through stop s | 378.15 / 577.48 | 518.11 / 709.90 |
| Generated / committed tok/s | 12,387 / 62.16 | 6,019 / 31.39 |
| All three codes visible s | 492.29 | 576.01 |
| Client gap p50 / p95 / p99 ms | 15.61 / 21.90 / 29.31 | 30.00 / 51.26 / 72.75 |
| Through first output GB / major faults | 14.54 / 14,037 | 19.96 / 20,590 |
| Remaining GB / major faults | 0.58 / 470 | 15.92 / 58,106 |
| End expert residency / PLE MiB | 99.96% / 4,358 | 91.17% / 145 |
| End process swap MiB | 0 | 912 |

Both stopped naturally and returned all three labels in order. Q4 covered the requested topics but named `mmmq.patch` instead of the snapshot's `kernels/mmvq.patch`. The different reasoning and summaries prevent a matched-output speedup claim. Q4 took 132.42 s longer despite generating fewer than half the tokens. It read 35.88 GB during the request and uploaded 1,130.91 GB to the GPU, versus 15.12 GB and 886.63 GB for IQ. These are different counters. The warm Q4 retry failed the preflight VRAM budget (1,195 MiB available for experts); there is no warm Q4 measurement. Keep IQ3_XXS for the current 200K workload.
