# Host: hardware, triage and resets

Current state on 24 December: i5-11400, RTX 3080 10 GB, 32 GB mixed DDR4, NixOS. `gpu_unlock` is an opt-in GRUB entry and off by default. The GPU limit returns to the stock 320 W at every boot; `sudo nvidia-smi -pl 180` restores the limit used by every clean run without the unlock. Memory runs at 2133 MT/s (checked 24 December).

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

**GPU runs only in the known clean setup below.** The PC has reset six times without any logged error, each within about 40 s of a server launch and, where the phase is known, during loading or early in a large prompt. [Full log](archive/resets.md).

| | `gpu_unlock` | GPU limit | Memory | Other load | Result |
|---|---|---|---|---|---|
| Resets 1–3 | on | 320 W | 3200 | light | reset |
| Reset 4 | on | 180 W | 3200 | light | reset |
| Reset 5 | on | 180 W | 2133 | light | 1 reset in 10 launches |
| [Trials](../results/reset-trials-unlock-off.jsonl) and later sessions | off | 180 W | 2133 | quiet | no reset, 29 of 29 launches and every session up to 180K |
| Reset 6 | **off** | 320 W | 2133 | CUDA build | reset |
| [Repeat trials](../results/reset-trials-180w-24dec.jsonl), 24 December | off | 180 W | 2133 | quiet, one launch with 36% outside CPU | no reset, 11 of 11 launches |

**The cause is open again.** Turning off the unlock is not enough by itself. The pattern fits a sudden load change that power delivery cannot follow, from the supply, its cables or the board; the mixed memory kits also remain possible. The unlock may raise the risk, and [another user](https://github.com/Zagitta/gpu-unlock/issues/407) reports resets that stopped without it.

**Only known clean setup:** unlock off, 180 W limit, 2133 MT/s, no other heavy load. Before any GPU run, confirm all four; the limit returns to 320 W at every boot. The first command must print nothing:

```sh
journalctl -k -b | grep 'gpu_unlock: unlocked'
nvidia-smi --query-gpu=enforced.power.limit --format=csv,noheader   # 180.00 W; set with sudo nvidia-smi -pl 180
sudo $(nix build --no-link --print-out-paths nixpkgs#dmidecode^out)/bin/dmidecode -t memory | grep 'Configured Memory Speed'   # 2133 MT/s
```

Change one thing at a time, with about 30 repeats of the 8K smoke session after each. Do not build or compile during GPU runs. The unlock doubles FP16/BF16 products with FP32 accumulation (118.6 against 59.4 TFLOP/s) but showed no visible gain for NemoChonk.
