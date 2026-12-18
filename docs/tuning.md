# Draft depth, expert placement and GPU activity

Measurements on the same i5-11400, RTX 3080 (620.85.02, 320 W, `gpu_unlock` targets `all`), 16 GB NixOS host as the [earlier tests](experiments.md). ISTA `97be0ad8`, lazy Q8_0 PLE, native Jinja with `--merge-effort`, high reasoning, temperature 1, top-k 20, top-p .95, min-p 0, repetition 1 and no presence or frequency penalties. Demand paging, 8,192 context, F16 KV, six threads, 256 batch/ubatch, stock CPU dispatch and no CPU miss share. DFlash2 is the [prepared Magnitude BF16 model](experiments.md#3-native-mtp-and-dflash2) `6205f4e2`. The target sampler decides every committed token.

## Depth screen

Spend the drafter's approximate VRAM cost on 1,050 MiB more expert cache for plain. Keep the last ten routed layers on the GPU. This compares configurations on one device, not byte-identical total allocations. Each row is a fresh process, without priming or dropping OS caches. One request per configuration, 768 output tokens, 767 timed gaps. These are short throughput screens; none reached EOG.

```sh
python3 bench/paired.py build/depth-code --prompt bench/code.txt --seed 42 --tokens 768 \
  --cache 1650 --plain-cache 2700 --demand --dflash2 build/prepared.gguf plain dflash2:1 dflash2:3 dflash2:5
python3 bench/paired.py build/depth-prose --prompt bench/prose.txt --seed 73 --tokens 768 \
  --cache 1650 --plain-cache 2700 --demand --dflash2 build/prepared.gguf dflash2:5 dflash2:3 dflash2:1 plain
```

[Code](../results/depth-code.jsonl) and [prose](../results/depth-prose.jsonl) in run order. Wall includes initialization and exit. Upload is GGML's expert counter divided by committed tokens; the prefill batches exceed eight rows. Reads use `/proc/self/io` during decode.

| Prompt | Plan | Committed tok/s | Wall s | p95 gap ms | Upload MiB/token | Reads GB |
|---|---|---:|---:|---:|---:|---:|
| Code | Plain | 71.49 | 17.43 | 22.5 | 18.1 | 1.22 |
| Code | Depth 1 | 78.72 | 13.11 | 26.8 | 44.4 | 0.40 |
| Code | Depth 3 | 71.84 | 17.11 | 44.0 | 55.3 | 1.63 |
| Code | Depth 5 | 65.87 | 15.92 | 52.6 | 67.1 | 1.40 |
| Prose | Depth 5 | 50.77 | 20.81 | 56.1 | 78.5 | 1.97 |
| Prose | Depth 3 | 62.03 | 16.27 | 39.7 | 69.7 | 0.88 |
| Prose | Depth 1 | 73.35 | 17.51 | 27.1 | 46.4 | 0.41 |
| Prose | Plain | 74.27 | 12.52 | 21.7 | 20.2 | 1.10 |

`matched_prefix[k]` counts rounds with exactly k accepted tokens, including the final short block. At depth 5 only 48/261 code rounds and 17/370 prose rounds earned all five. Over all depths the host spent 2.28–2.55 ms per round proposing and trimming draft state (`propose_s / rounds`). From there through the first target draw (`verify_first_draw_s / rounds`), code cost 19.46, 34.31 and 41.46 ms at depths 1, 3 and 5. This includes block construction, verification, draft catch-up, stalls and sampling; it is not GPU kernel time. The extra matches often failed to repay that cost.

The coding depth-1 run also read much less from storage. Seed and prompt change together across tasks; changing depth changes the sampled IDs. Repeat before assigning a speedup to depth alone.
