# Abrupt resets · 23–24 December 2026

Full log of the eight resets and the trials that followed. [Current status and rules](../host32.md#abrupt-resets) are in the host guide.

## First two resets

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

**Capped restart:** the owner set `sudo nvidia-smi -i 0 -pl 180` after the third reset. Verify `enforced.power.limit` before every run; persistence was disabled. [Two short IQ4_NL trials](../cascade.md#180-w-cache-comparison--23-december) finished without a reset or new kernel hardware errors. Sampled GPU draw p99 / max: 177.65 / 179.99 and 184.77 / 212.86 W, temperatures ≤53.12 °C. A power limit is not an instantaneous cutoff. This does not establish stability or diagnose the power-offs. Stop on renewed dimming or hardware faults.

**Fourth reset, with 180 W enforced. GPU queue stopped.** [Partial record and hashes](../../results/nemochonk-reset-180w.jsonl), local time 23 December. Boot `59468221…` ended without shutdown; boot `a8cc1268…` began at 16:27:49 with journal recovery, no pstore report and the stock 320 W limit restored. Git objects, launcher and patched engine store paths verified.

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

**Fifth reset, all four DIMMs at 2133 MT/s and 1.2 V, 180 W cap.** `dmidecode` confirmed the settings. [Ten launches](../../results/reset-trials-2133.jsonl) of the fourth run's 8K workload (r01 with the repair and rewind turns, the rest retrieval only): eight passed, r08 hit a CUDA out-of-memory abort, r10 reset the host. r08 followed a lowered launch threshold (`NEED_MIB=8500`) with a busy browser, and is not a hardware event.

- **r10:** started 17:14:20.8, last sample 17:14:40.7 at 187.8 W GPU, 34.7 W CPU package, 48.3 °C, 197 MiB free. Passing runs with the same pinned pool began prefill 20–23 s after launch, so this was about the start of prefill. No Xid, machine check, or panic logged. Firmware entry about 4 s later.
- **Not total power:** across the trials the CPU package peaked at 72 W and the GPU at 212 W. Lower memory speed did not stop the resets, which weakens the timing explanation but does not clear the mixed kit.
- **Why the night of 23 December was clean:** 67 of 72 server logs from 01:10–05:00 had prompts under 1,000 tokens. Only four paired a prompt of at least 4,000 tokens with width ≥2048. That night ran uncapped at up to 302 W. Launching and decoding alone did not trigger it. At roughly one reset per ten large-prompt launches, four clean ones are unremarkable.
- **Common factor:** the second and fourth resets were in large-prompt prefill at width 4096, the fifth at about its start. The first and third left no phase record.

**Leading suspect: `gpu_unlock`.** Active in every reset, installed 28 November. [Upstream #407](https://github.com/Zagitta/gpu-unlock/issues/407) reports the same version `7eb51bc` on two GA102 cards: instant unlogged resets seconds into MoE prefill, at lower power than passing runs, 5/5 with the unlock and none after removing it. That is one reporter with a different platform and two GPUs; a commenter's dual GA102 system is stable. It is a match of symptoms, not proof here. Our resets are intermittent, not on every second process.

**Unlock off: 29 of 29 launches passed.** [Trials](../../results/reset-trials-unlock-off.jsonl), 17:33–18:02 on 23 December, after a full power-off, with the 2133 memory setting, 180 W cap and 8K workload unchanged. `ram-hardware` measured BF16→FP32 at 59.42 TFLOP/s, against 118.58 unlocked, confirming the stock rate. GPU peaked at 218 W, with no hardware errors in the kernel log. Ignore the `cpu.max_w` values above 90 W in r11, r12, r17, r21 and r28: the meter stalled between reading the clock and the energy counter. It now retries stalled reads.

- At the earlier rate of about one reset in ten, 29 clean launches have about a 5% chance. This **supports** the unlock as the cause; it does not prove it.
- Not matched: a browser was busy during the unlocked trials, while the desktop was mostly quiet here. The pinned pool was on in all 29, but only in r05–r09 of the unlocked trials (r10 not recorded).

**Next, one change at a time, unlock still off:** restore 3200 MT/s, then the stock 320 W limit, repeating the 8K trials after each. Make the change permanent by removing `gpu_unlock.targets=all` from the host configuration; until then **every normal boot turns the unlock back on**. If a reset occurs without it, check the supply and cables next, then the original Corsair pair.

## Sixth reset, `gpu_unlock` off · 24 December, about 01:42

- **Running:** a parity check of the previous NemoChonk package, 65,536 positions, width 4096, pool off, 1,024 MiB expert cache. The server was created at 01:41:36 and accepted an uncached 6,903-token prompt at 01:41:43. **A CUDA package build was compiling at the same time**, and a browser was playing video.
- **Host:** booted 01:22:24 without the unlock (no kernel parameter, no `unlocked` message). GPU limit at the **stock 320 W**. Memory at 2133 MT/s (`dmidecode` on the next boot, whose 12 s firmware time shows no sign of a BIOS visit). No power telemetry: this tool did not use the meter or check the limit.
- **End:** last write 01:42:02, next kernel 01:42:34 after about 18 s of firmware and loader, so the reset came roughly 20 to 40 s after launch, during prompt import. No Xid, machine check, OOM kill, panic or shutdown sequence.
- **Meaning:** the unlock is not necessary for a reset. Every clean run without it had the 180 W limit, 2133 MT/s memory and little CPU load. Memory speed was the same here. The limit and the build differed, as did the disabled host pool, so this run cannot say which one matters. Git objects and commits verified.

## Repeat of the clean setup · 24 December, 02:00–02:23

**11 of 11 launches passed** in the same boot that followed the sixth reset. [Trials](../../results/reset-trials-180w-24dec.jsonl): 8K smoke session, `--budget 65536` (width 6144, automatic pool), unlock off, 180 W, 2133 MT/s, no build. No kernel errors. Sampled GPU draw peaked at 191–210 W, as in the earlier 29.

- r01 and r02 had 496 and 481 MiB of VRAM free at the lowest point, under the 512 MiB target. The earlier 29 went down to 397 MiB.
- r02 was not quiet: other programs used 36% of the CPU during the import. The other ten stayed under 8% there.
- Eight more launches followed without a reset: [seven with the settings of the sixth reset](../nemochonk-tuning.md#repeatability) and one buffer probe, all at 180 W with no build.
- At one reset in ten, 11 clean launches happen about 31% of the time by chance, so this block alone says little. It shows the setup still works after the sixth reset; it does not separate the 320 W limit from the build.

## Seventh reset, in the "clean" setup · 24 December, about 03:24

- **Running:** the second of a series of repeat runs of the current package, 65,536 positions, width 4096, pool off, 1,024 MiB cache, `LLAMA_MOE_CACHE_ASYNC=0`. Unlock off, **180 W**, 2133 MT/s, no build. Launches followed each other after about a second, with no idle pause.
- **End:** the server log was created at 03:24:20.8 and the next kernel started at 03:24:44.8 after about 16 s of firmware and loader. The reset therefore came within about 8 s of the launch, while the model was loading or the import was starting. The latest files are empty.
- **No trace:** no Xid, machine check, PCIe error, OOM kill or panic. No hardware watchdog was armed, and `kernel.panic` is 0, so a panic would hang instead of rebooting. The PC restarted by itself.
- **Before it:** 59 completed launches with the unlock off at 180 W: 29 on 23 December and 30 on 24 December, plus the longer sessions. So the rate is roughly one in 60 or lower, not zero.
- **Meaning:** no software setting tried so far prevents the resets. The unlock, the 320 W limit and the build may raise the risk, but none is required.

**After it:** the owner plugged the PC directly into a wall outlet (before 03:41 on 24 December) and confirmed that the GPU already had two separate power cables. No larger supply is available. Runs from here on count towards the new outlet.

## Eighth reset, on the wall outlet at stock settings · 24 December, 13:58

- **Setup, chosen by the owner to test the outlet:** `gpu_unlock` off, **320 W, no clock cap**, memory set back to 3200 MT/s (not read with `dmidecode`; a copy test reached 35.9 GB/s, above the 34.1 GB/s peak of 2133). PC directly in a wall outlet.
- **Before it:** [16 NemoChonk 8K launches](../../results/reset-trials-stock-24dec.jsonl) passed, 13:38 to 13:57, with sampled GPU peaks of 300 to 334 W. The last had 50% outside CPU.
- **Running:** the first Cascade launch of the day, IQ4_NL, 65,536 positions, width 2048, automatic cache, 8K prompt. The owner was loading a web page. Reset 7 had no other load, so that is not required, but it may have contributed.
- **End:** the last GPU sample is 13:58:39.3, about 5 s after the server had filled the GPU's memory, so at the start of the prompt. Firmware entry follows about 4 s later. Sampled draw peaked at 190 W and ended at 149 W, **far below what the 16 passing launches drew**. 932 MiB were free. No Xid, machine check, OOM kill or panic.
- **Meaning:** a power strip was not the only cause. Neither high sustained draw nor one particular model or engine build explains it. It does not show whether 180 W, the clock cap or 2133 MT/s helped: they were removed together, and the roughly 150 clean launches with them can be luck at a low reset rate.
- **Memory, weak:** firmware took 53 s on the next boot, against 12 to 16 s normally. It also took 39 to 50 s after resets 1 and 5, but 12 s after resets 3, 4, 6 and 7. Long times otherwise follow memory setting changes, so the board may be retraining the memory.
