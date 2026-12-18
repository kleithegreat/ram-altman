# Measurement log · 18 December 2026

Follow-up: [demand paging, controlled 8K requests, MTP and DFlash2](experiments.md).

Host: NixOS, i5-11400 (6C/12T), 15.48 GiB physical, zstd zram excluded from capacity, RTX 3080 10 GB driving the desktop, driver 620.85.02, 320 W limit. GPU and CPU clocks were not locked. Results are snapshots, not confidence intervals. All throughput below is measured unless identified as a simulation or bound.

## Qwen4 decode

Local ISTA `97be0ad8caca2bdc547333da095d8551bc8019c2` IQ3_XXS with Q8_0 PLE. `bench/proof.txt`, one user message including the trailing LF, effort high, temperature 1, top-k 20, top-p .95, no penalties, seed 42. Runs stop at the token budget, which can be entirely thinking tokens. No reasoning-quality conclusion follows.

Runner: pinned llama.cpp 1.1.1, 6 threads, 2,048 context unless noted, F16 KV, 256 batch/ubatch, fresh process per sample, no prefix reuse or drafter. Decode rate is `(emitted tokens - 1) / elapsed between first and last sample`. TTFT starts **after** model/context initialization. `/proc/self/io` read_bytes counts storage reads attributed to the process, including readahead. It is neither logical expert traffic nor a GPU counter. Peak RSS includes mmap pages and can exceed private resident bytes.

**Longest run:** [4,096 generated tokens](../results/extended.json), 8,192 context, **79.01 tok/s**, p95 gap 16.7 ms. One run; the output reached the length limit after closing the thinking block, with no correctness score. It took 12.17 s to initialize and 2.86 s to first token after initialization, or 66.86 s total through generation. First 512 gaps averaged 56.5 tok/s and subsequent windows 80.9–86.3. GGML logged 92.5% nonstatic cache hits, 74,135 MiB uploaded and the process read 3.34 GB during decode. The 43-token prompt does not test long-prompt prefill or large-context memory pressure.

```sh
result/bin/qwen --gpu --gpu-expert-layers 10 --cache-mib 2700 --ctx 8192 \
  --tokens 4096 --stats build/extended.json < bench/proof.txt 2>build/extended.log
```

```sh
python3 bench/sweep.py build/long --runs 1 --tokens 512 \
  --plans hybrid:10:2700 cache:5500:0
python3 bench/sweep.py build/confirm --runs 1 --tokens 512 \
  --plans cache:5500:0 hybrid:10:2700 vnni:19 layers:19
```

Each output directory must be new. The first pass used the Nix-built plugin with the driver on `LD_LIBRARY_PATH`; the confirmation used the packaged driver search path. OS caches were uncontrolled. First pass ([summary](../results/decode.jsonl)):

| Placement | Decode tok/s | Init s | TTFT s | p50 / p95 / p99 gap ms | Decode disk GB |
|---|---:|---:|---:|---:|---:|
| GPU suffix 10 + 2,700 MiB cache | 60.22 | 9.94 | 3.62 | 14.1 / 31.4 / 47.0 | 2.48 |
| 5,500 MiB cache | 57.63 | 8.35 | 3.97 | 14.1 / 36.0 / 58.7 | 2.68 |

Both produced the same 512 token IDs. GGML reported 91.32% small-batch hits and 10,817.90 MiB uploaded for the hybrid's **nonstatic** layers, versus 94.91% and 9,032.10 MiB for cache-only. Hit fractions have different denominators. At ~21 MiB uploaded per decode step the hybrid's ideal pinned PCIe service time is under 1 ms; reducing upload volume alone cannot explain most of the ~17 ms total. Check pageable staging, synchronization and major faults. Initialization alone read 11.6 GB on that hybrid run.

[Reverse-order pass](../results/confirm.jsonl): cache-only **63.06**, hybrid **61.38 tok/s**, all 512 IDs identical across the four cached runs. The ranking flipped. Prefer hybrid for now because it had lower TTFT in both pairs and a smaller host expert pool, not because of a proven decode lead. Static 19-layer placement reached **45.04** with GGML and **44.84** with VNNI. The microkernel speedup did not translate to a clear application win. These sampled outputs first diverged at zero-based index 14; compare fixed histories, not subsequent free-running logits.

**Warm upper reference.** Adding `--warmup` to the README's 512-token command and omitting `--demand` repeats the original workload in one process, clearing sequence state and resetting the sampler. The [second pass](../results/warm.json) reproduced all token IDs at **92.15 tok/s** with TTFT 176 ms and p95 gap 12.3 ms. It read only 3.68 MB during decode. This deliberately primes the same route sequence and PLE rows. Do not use it as a forecast for unseen prompts. The first generation cost 11.78 s in addition to 9.16 s initialization.

Earlier [128-token trials](../results/exploratory.jsonl) overlapped CUDA compilation and used a local build from the same sources. They motivated combining a static suffix with a smaller cache. Treat the data as exploratory, especially the 10.49–27.74 tok/s spread for 19 static layers.

### Magnitude is a separate baseline

[Magnitude 0.3.37 data](../results/magnitude.jsonl) came from `tools/chat_bench.py` with the same input bytes and requested sampling, two 128-token runs then one 512-token run. The service reported **42 prompt tokens vs 43**, context **393,216** vs 2,048 and zero cached prompt tokens. DFlash2 was installed at `6205f4e2`. Reported server decode was 15.56, 24.03 and 34.27 tok/s, with 28/64, 60/126 and 374/822 draft tokens accepted. The last run's generation log recorded 135 neural rounds and two plain rounds. Server TTFT on that run was 767 ms. The first request overlapped model loading; the host logged pinned-memory pressure and was also compiling CUDA. These data **do not establish a winner**. The user's 47–63 tok/s long generations were different workloads again.

Next comparison: match prompt IDs (inspect `--render`, including line endings and template boundaries), memory budgets, available physical memory and context; benchmark plain versus plain and separately production defaults. Repeat across prompts and swap run order. Use [the SSE guide](chat.md) for the baseline. Keep a control for changes in logits and stop handling.

## CPU kernel

```sh
OMP_PLACES=cores OMP_PROC_BIND=spread nix run .#cpu -- "$MODEL" > build/cpu.jsonl
```

Set `MODEL` to the first shard. CPUID exposed AVX2, FMA, BMI2, AVX-512 F/BW/DQ/VL/VNNI/VBMI/VBMI2. The [CPU results](../results/cpu.jsonl) are median effective compressed-weight GB/s over five timed passes after one warm-up. Each pass sweeps a 110 MiB layer-7 projection, all 256 experts, with one reused synthetic Q8_K vector. This is a bandwidth-intensive dot benchmark, not an entire routed layer.

| 6 threads | Haswell GGML | Ice Lake GGML | Rocket Lake VNNI |
|---|---:|---:|---:|
| Gate, width 2048 | 20.54 | 22.25 | 42.41 |
| Down, width 512 | 18.75 | 20.17 | 38.86 |

`src/iq3.hpp` gathers 16 IQ3_S codewords from GGML's grid, applies sign masks to signed activation bytes and uses 512-bit `vpdpbusd` before rescaling. GGML's Q8_K quantizer uses the symmetric range −127…127. The kernel depends on this contract. No checkpoint repacking or further weight quantization. Verified `vpgatherdd` and `vpdpbusd` with `objdump`. `ram-vnni` exports just the dot symbol to the dynamic backend; the first call prints a diagnostic. Other quant types and tiled paths bypass it. Revalidate this ABI on any backend update.

**Numerical checks.** For every row (655,360 in total), all three paths were compared to GGML weight dequantization and a double-precision dot with the same quantized activation. Maximum error divided by the sum of absolute products was below 4e−8 (limit 1e−6). For `What is 127 + 36? Answer with just the number.` plus LF, greedy, effort off, all paths returned `163`. Comparing next-token distributions:

- CPU versus GPU with 15 static expert layers: top-1 ID 16 on both, KL 0.00152 nats, total variation 0.00310, max absolute logit delta 2.285.
- Same GPU placement, stock vs opt-in VNNI: all 248,320 first-step logits matched. A single step is insufficient to certify long-run equivalence.

Use `--logits build/a.bin` on identical prompts and `python3 tools/compare.py build/a.bin build/b.bin`. For multiple matched prefixes, feed both runs the same token IDs:

```sh
for mode in 0 1; do
  RAM_VNNI=$mode result/bin/qwen --gpu --gpu-expert-layers 19 --tokens 32 \
    --force build/confirm/0-layers_19.json --logits "build/forced$mode.bin" \
    < bench/proof.txt 2>"build/forced$mode.log"
done
python3 tools/compare.py build/forced0.bin build/forced1.bin
```

`--force` takes stats from a prior generation with the same prompt and emits one full vocabulary row before each forced token. Keep instrumentation out of timing runs.

**Rejected reduction.** The [original VNNI implementation](../results/forced-before.jsonl) converted 16 integer lanes to float before folding them. The row tests passed and top-1 agreed at 32/32 positions, but mean KL was 0.00198 nats and peak total variation reached 0.0768. Very small local changes can propagate through routing, activation quantization and recurrent state. This was sufficient reason to change the reduction. The revised kernel folds to eight integer lanes first and uses GGML's FMA and horizontal summation order. The benchmark now also rejects any disagreement with the pinned Ice Lake dot for these finite rows.

**Revised reduction.** All 655,360 checked rows matched the Ice Lake dot. [Gate and down](../results/cpu-revised.jsonl) now measure 42.26 and 39.31 GB/s at six threads, versus 21.91 and 19.69 stock. The [32 matched histories](../results/forced-after.jsonl) produced byte-identical logits across the full vocabulary (7,946,240 comparisons). This covers the kernel integration for this prompt, not the quality of the base quantization.

The [revised static-placement pair](../results/revised.jsonl) generated identical 512-token sequences: stock 44.55 vs VNNI 46.36 tok/s. This single ~4% difference is small compared to run variability. Keep the kernel opt-in. It cannot improve a cache configuration that computes every expert on the GPU.

## GPU and NVMe

```sh
nix run .#hardware > build/hardware.json
nix develop -c python3 bench/storage.py "$MODEL" > build/storage.jsonl
```

[GPU](../results/hardware.json): 68 SMs at ~1,709 MHz, gpu-unlock 2.0.0, targets `all`. `mma.sync.m16n8k16`, four independent chains, all lanes checked. Rotating nine-trial medians: FP16→FP32 **118.56**, FP16→FP16 **118.60**, BF16→FP32 **118.58 TFLOP/s**. Implied full rate ~119.03, half ~59.51. This confirms high throughput, not a paired causal effect. Checked 128 MiB VRAM reads: **693 GB/s**. Pinned H2D 1.5 MiB: **24.45 GB/s**, link 16 GT/s ×16. CUDA events measure device time; host synchronization is separate.

[Storage](../results/storage.jsonl): Crucial P3, Gen 3 ×4, fio 3.42 read-only direct io_uring on the existing shard, 3 s per point. Random 4 KiB QD1 median 73 µs, p99 98 µs; 1 MiB random 2.06 GB/s QD1 or 3.49 GB/s QD8. **Bound:** at 935.9 MB selected per Nano token and no hits, even QD8 gives only ~3.73 tok/s before compute, synchronization or read amplification. The other drive's partitions were not benchmarked.

## Routing simulation

```sh
result/bin/qwen --gpu --gpu-expert-layers 19 --tokens 96 \
  --trace build/routes.jsonl --stats build/traced.json < bench/proof.txt
python3 tools/replay.py build/layout.json build/traced.json build/routes.jsonl
```

The final FFN only runs where logits are requested; the simulation begins at the last prompt position and skips 16 warm-up positions in scoring. Each logical cache tier uses the same number of slots per layer, charged at actual per-layer GGUF bytes. Each step looks up all eight experts simultaneously. The oracle allows bypass and keeps nearest future uses. It bounds hit bytes under this partition, not a global variable-size cache or latency. GGML itself groups compatible layers and uses frequency classes; these are alternative policies.

[Simulation](../results/replay.jsonl), 80 scored positions: at 5,500 MiB, LRU hit 91.34% by byte and the oracle 91.57%. An online previous-layer co-occurrence predictor proposed up to two nonresident experts per layer, scored before updating. It covered only 0.51% of miss bytes, wasting 4.32 MB per position. It never changed routing or filled the simulated cache, so pollution, timeliness and predictor costs are unmeasured. Do not deploy this predictor on this evidence. Repeat on long, diverse traces and real verification batches before extrapolating.

## Next experiments, in order

1. Reproduce the 4K run on math, code and prose, alternating engines after initialization and fixing prompt IDs and context. Score completed answers separately. Collect CPU/GPU/I/O counters and a fresh prompt after warm-up, instead of replaying identical routes.
2. Profile first touch. The [pinned loader](https://github.com/ggml-org/llama.cpp/blob/v1.1.1/src/llama-mmap.cpp) uses `MAP_POPULATE` for files without lazy ranges. Compare selective expert prefetch against full population, with identical placement. Keep it only if load plus first response improves without moving stalls to p99 decode.
3. Try the upstream revision in [research](research.md) alongside the pin. Compare fixed-prefix logits, rendered IDs and routes before enabling MTP or DFlash2. Evaluate draft depth by committed tokens per wall second and bytes per accepted token.
4. For Nano, validate the actual GPU allocation and reference expert math before any whole-model download. Replay disk misses at 16/32 GiB host budgets, reserving room for the OS, state and staging.
