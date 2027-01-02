# Host: hardware, triage and resets

Current state on 1 January 2027: i5-11400, RTX 3080 10 GB, 32 GB mixed DDR4, NixOS. `gpu_unlock.targets=all` (`gpu_unlock: unlocked`) is active on the current Dec 26 NixOS generation (`nixos-system-desktop-27.05.20261226.08188e7`). Earlier notes listed `gpu_unlock` as off, so Dec 28 Waves 1–7B runs actually ran with `gpu_unlock: unlocked`. The GPU limit returns to the stock 320 W at every boot; `sudo nvidia-smi -pl 180` sets the lower-risk limit. Memory runs at 3200 MT/s.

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

## Abrupt resets

**GPU queue reopened (1 January 2027, 03:27 EST) at the owner's request,** as-is (`gpu_unlock: on`, stock 320 W, no clock cap, 3200 MT/s), accepting crash risk through 12:00 PM EST. **Active hardware/PSU triage is closed (1 January 2027)** at the owner's direction (resets attributed to the wall outlet; factual reset log preserved below). The PC has reset fifteen times without any logged error; resets 1–8 were each within about 40 s of a server launch and, where the phase is known, during loading or early in a large prompt ([Full log](archive/resets.md)). Resets 10, 11 and 14 occurred mid-prefill during `851K/1536` runs at stock `320 W`, Reset 15 occurred at the start of the `0043` microbench, Boot `-2` powered off while idle at the SDDM greeter, and a lamp plugged into the **same wall outlet flickered simultaneously** during the Dec 31 `23:19` idle/YouTube reboot — strongly implicating AC mains/receptacle/branch-circuit voltage sags. The wall outlet alone does not prevent it.

| | `gpu_unlock` | GPU limit | Memory | Other load | Result |
|---|---|---|---|---|---|
| Resets 1–3 | on | 320 W | 3200 | light | reset |
| Reset 4 | on | 180 W | 3200 | light | reset |
| Reset 5 | on | 180 W | 2133 | light | 1 reset in 10 launches |
| [Trials](../results/reset-trials-unlock-off.jsonl) and later sessions, 23 December | off | 180 W | 2133 | quiet | no reset, 29 of 29 launches and every session up to 180K |
| Reset 6 | off | 320 W | 2133 | CUDA build | reset |
| [Trials](../results/reset-trials-180w-24dec.jsonl) and repeat runs, 24 December | off | 180 W | 2133 | mostly quiet | 30 launches completed |
| Reset 7 | **off** | **180 W** | **2133** | **none** | reset |
| Wall outlet and 1,440 MHz cap, 24 December | off | 180 W | 2133 | quiet, 30–50 s between runs | no reset in 35 prompts of 7K to 98K tokens and about 110 short launches, by 05:54 |
| [Trials](../results/reset-trials-stock-24dec.jsonl), wall outlet, 24 December | off | 320 W, no clock cap | 3200 | mostly quiet | 16 launches completed |
| Reset 8, wall outlet | off | 320 W, no clock cap | 3200 | browser | reset on the next launch |
| Later sessions, wall outlet, 24 December | off | 320 W, no clock cap | 3200 | some desktop use | no reset in 20 sessions of 8K to 180K, by 21:50 |
| 180K multi-seed runs, wall outlet, 25 December | off | 320 W, no clock cap | 3200 | idle | no reset in 6 sessions at 180K (1 before and 5 after a NixOS reboot) |
| Coding-harness runs, wall outlet, 25 December | off | 320 W, no clock cap | 3200 | idle | no reset in 24 runs (50 consecutive reset-free runs since reset 8) |
| Host-pool slot A/B and parity, wall outlet, 25 December | off | 320 W, no clock cap | 3200 | idle | no reset in 17 runs (67 consecutive reset-free runs since reset 8) |
| IQ2_S fixed-parameter sweep and 50K/180K A/B, wall outlet, 25 December | off | 320 W, no clock cap | 3200 | idle | no reset in 36 runs (103 consecutive reset-free runs since reset 8; 1 early exit from omitted `--quant UD-Q2_K_XL` VRAM reserve, 0 kernel errors) |
| Turn telemetry parity and overhead A/B, wall outlet, 25 December | off | 320 W, no clock cap | 3200 | idle | no reset in 9 runs (112 consecutive reset-free runs since reset 8; 2 `short-off1` runs stopped on `kcompactd0` outside CPU p95 9.9–10.0%) |
| Traces, per-layer whole pinning, adaptive `GUESS` A/B, packaged parity and Vibe check, wall outlet, 25 December | off | 320 W, no clock cap | 3200 | idle | no reset in 50 runs (162 consecutive reset-free runs since reset 8, 0 kernel errors) |
| Waves 1–7B (patches `0001`–`0025`, 50K–752K runs), 28 December | on | 320 W, no clock cap | 3200 | quiet | no reset (earlier docs assumed `gpu_unlock` off; boot cmdline confirmed `gpu_unlock.targets=all`) |
| Reset 9 (28 December, 11:23–11:25 EST), wall outlet | on | 320 W, no clock cap | 3200 | Tensor Core MMA test | abrupt reboot mid-run (`indexer-mask-default.log` 0 bytes); 0 kernel/MCE/NVRM errors |
| Waves 8–9d, `851K` `s44` (`0029`), CUPTI captures (30–31 December), wall outlet | on | 320 W, no clock cap | 3200 | quiet | no reset across all runs through `0001`–`0034` Wave 9d (`50K`–`752K`) and post-`0034` CUPTI (`177K`) |
| Reset 10 (31 December, 04:26:52–04:27:15 EST), wall outlet | on | 320 W, no clock cap | 3200 | Wave 10 `851K/1536` `s44` | abrupt reboot 4m27s in at `215,040/816,000` tok (peaks `319.23 W`, `58.28 °C`, `min_free=607 MiB`); 0 kernel/MCE/NVRM/OOM errors |
| Idle shutoff (31 December, 10:43:02–12:24:23 EST), wall outlet | on | 320 W, no clock cap | 3200 | none (SDDM greeter) | Boot `-2` had local ext4 activity through `10:46:36.355 EST`; `Hypridle` was not running; stayed off 1h41m |
| Reset 11 (31 December, 13:00:13–13:00:34 EST), wall outlet | on | 320 W, no clock cap | 3200 | Wave 10 `851K/1536` `s44` | abrupt reboot 15m08s in at `775,680/816,000` tok (`95%`, peaks `344.61 W`, `60.88 °C`, `min_free=551 MiB`); 0 kernel/MCE/NVRM/OOM errors; evidence kept in `build/nemo-w10-851k-s44/` |
| Reset 12 (31 December, 23:19:06–23:19:34 EST), wall outlet | on | 320 W, no clock cap | 3200 | YouTube / light CPU (no GPU bench) | abrupt reboot; **lamp on same wall outlet flickered simultaneously**; 0 kernel/GPU errors (smoking-gun AC voltage-sag / outlet-circuit clue) |
| Reset 13 (1 January 2027, 03:21:19–03:21:39 EST), wall outlet | on | 320 W, no clock cap | 3200 | idle/unknown | silent reboot; owner reopened GPU queue as-is accepting crash risk through 12:00 PM EST |
| Waves 10–12 (`0035`–`0039`, 1 January 2027, 03:27–07:21 EST), wall outlet | on | 320 W, no clock cap | 3200 | quiet | clean ~4 h block: `0035`–`0039` parity/ABBA, warm `851K` `s44+s42`, Wave 11 (`50K`–`752K`), Wave 12 (`50K`–`752K`), `131K/6144` ABBA, CUPTI captures; 0 resets |
| Reset 14 (1 January 2027, 07:35:40–07:36:03 EST), wall outlet | on | 320 W, no clock cap | 3200 | Wave 12 `816K/1536` cold `--use-long` `s44` | abrupt reboot 13m53s in at `783,360/816,000` tok (`96%`, `992.94 t/s`, 8,315 samples, peaks `344.14 W`, `62.38 °C`, `min_free=621 MiB`, last sample `195.04 W`); 0 kernel/NVRM errors |
| Post-Reset-14 Wave 12 completion (1 January 2027, 13:34–14:43 EST), wall outlet | on | 320 W, no clock cap | 3200 | quiet | clean completion: `w12-0039-180k` CUPTI, `816K/1536` cold `--use-long`, `625K/4096`, `688K/2048`, and `880K/917,504` (`w=512`, 31 min); 0 resets, 0 swap |
| Wave 13 (`0040`–`0042`, 1 January 2027, 14:43–19:04 EST), wall outlet | on | 320 W, no clock cap | 3200 | quiet | clean block (~11.5 h total uptime `07:36–19:04 EST`): Launcher A (`720,896/4096` probe, `720,896/3072` verified), Patch `0040` parity + Launcher B (`851,968/2048` probe, `851,968/1792` verified), Patch `0041` `RA_STATS=1`, Patch `0042` ABBA; 0 resets |
| Reset 15 (1 January 2027, 19:05:00–19:05:43 EST), wall outlet | on | 320 W, no clock cap | 3200 | `0043` `idx43/measure tuned` microbench start | abrupt reboot right as microbench started (`control.log`, `events.log`, `occupancy.log` 0 bytes; freshly linked `tuned/libggml-cuda.so.1` truncated to 0 bytes on ext4 recovery); 0 kernel/NVRM errors |

**Forensic audit (31 December 2026, GPT-6.3 Astra, read-only).** Five findings update our triage:
1. **Boot `-2` idle event** stayed alive past `10:43:02` (local ext4 activity at `10:46:36.355 EST`) at the SDDM login greeter with `Hypridle` not running — automatic suspend is ruled out.
2. **Reset #11 power/thermals** (`344.61 W` / `60.88 °C` peak) were *below* passing Wave 9d runs (`500K`: `349.30 W` / `63.44 °C`; `752K`: `350.94 W` / `62.81 °C`), though mean power and ≥100 W swings climbed with depth (`220.7 W` early → `273.9 W` final 15 s) and sub-ms spikes fall between 100 ms samples.
3. **`gpu_unlock` softdep confounder:** `nvidia.ko` declares `softdep: pre: ... gpu_unlock post: nvidia-uvm`, so `gpu-unlock-2.0.0-unstable-2026-10-28` still *loaded* during Resets #6–#8 even without `targets=all` (the unlock op itself was disabled, confirmed by `59.42` vs `118.58` TFLOP/s).
4. **Additional unclean boot:** Boot `-4` (Dec 28 `11:25–12:30 EST`) ended uncleanly (both ext4 journals recovered Dec 30).
5. **Sensor/firmware gaps:** ACPI `TZ10` (`_PSL evaluation failure`, `16.8 °C`, critical `20.8 °C`) appears on all 46 retained boots (no trip logged); CPU RAPL PL1/PL2 are both unrestricted (`4,095 W`, `energy_uj` is world-readable); no +12 V/+5 V/+3.3 V/VRM/PSU sensors or `rasdaemon`/`kdump` archives exist; kernel panic reboot timeout is `0`. USB port 1-13 (`048d:5702`) logged intermittent `error -71` / `disabled by hub (EMI?)`.

**Ranked suspects (ordinal priority, not probabilities):** NZXT C650 PSU (`8.5/10`), motherboard VRM/firmware `F9b`/reset logic (`7.5/10`), mixed DDR4 / 4-DIMM IMC (`6.5/10`), RTX 3080 / cables (`6/10`), `gpu_unlock` integration (`5/10`), household AC/outlet (`4.5/10`), driver/kernel (`4/10`), C-states (`3.5/10`, fits idle event), thermal (`2.5/10`), suspend/OOM (`0.5/10`). Note load-related auto-reboots (~20 s) and the idle Boot `-2` power-off (1h41m off) may be two separate faults.

**Isolation plan (when diagnosing hardware):** Phase 0 physical inspection (unplugged PSU/24-pin/EPS/GPU cables) + check remote NFS client (`100.91.172.124`) / router logs for `10:46:36–12:24:23`; Phase 1 remote 1 s heartbeat/`netconsole`, `rasdaemon`, `journald` sync, `sudo ls -la /sys/fs/pstore`, GPU+RAPL 100 ms logging; Phase 2 known-good 850 W PSU with its own cables; Phase 3 original Corsair 2×8 GB control; Phase 4 genuinely stock NVIDIA boot (no `gpu_unlock` module/softdep); Phase 5 BIOS `F9b` (AC-loss restore, C-states, Intel-standard PL1/PL2) and `intel_idle.max_cstate=1`.

**Capped testing guidance:** `-pl 180` alone still allowed Resets #4/#5/#7 (`191–210 W` sampled peaks). Pair it with `-lgc 210,1440` (`143–193 W` peaks, 0 resets across 35 prompts + ~110 launches on Dec 24) for correctness/parity/recall/VRAM gates; save uncapped `320 W` speed runs for after PSU triage. Preserved #11 SHA-256: `gpu.csv` `61c18dbf…`, `server.log` `4136528a…`, `record.json` `7adbee44…`.

**No software setting prevents it.** Unlock off, 180 W and 2133 MT/s together make resets rarer at best. An instant restart with nothing logged fits a dip in power delivery during a sudden load change: the outlet, the supply (650 W; NVIDIA recommends 750 W), its cables or the board. The [room light once dimmed](archive/resets.md) around that time. The mixed memory kits remain possible.

**Next: hardware, one change at a time.** Done on 24 December: plugged directly into a wall outlet. Already in place: two separate GPU cables. Not available: a supply of 750 W or more. Also since then: a 1,440 MHz clock cap, which limits short peaks that the power limit does not (sampled peaks 143–193 W, 191–210 W before). Still open: only the original Corsair pair. After each change, repeat the 8K smoke session. At one reset in 60, about 180 clean launches are needed for 95% confidence, so a passing block of 30 proves little.

**Before any GPU run** outside the currently open queue, use the lowest-risk settings below, and wait about 30 s between launches. The power limit returns to 320 W and the clock cap is lost at every boot. The first command must print nothing:

```sh
journalctl -k -b | grep 'gpu_unlock: unlocked'
nvidia-smi --query-gpu=enforced.power.limit --format=csv,noheader   # 180.00 W; set with sudo nvidia-smi -pl 180
sudo nvidia-smi -lgc 210,1440   # clock cap; undo with -rgc
sudo $(nix build --no-link --print-out-paths nixpkgs#dmidecode^out)/bin/dmidecode -t memory | grep 'Configured Memory Speed'   # 2133 MT/s
```

Do not build or compile during GPU runs. The unlock doubles FP16/BF16 products with FP32 accumulation (118.6 against 59.4 TFLOP/s) but showed no visible gain for NemoChonk.
