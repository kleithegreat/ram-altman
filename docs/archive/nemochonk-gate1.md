# NemoChonk-Nano-95B-A7B-Preview (`UD-Q2_K_XL`) — Gate 1 evaluation

> **Later work:** the engine was tuned on 23 December and decodes about twice as fast. See [nemochonk-tuning.md](../nemochonk-tuning.md) for current numbers and usage. This page describes the stock engine.

Measured 22 December 2026 on the idle [32 GB DDR4-3200 / i5-11400 / RTX 3080 10 GB host](../host32.md) (`magnitude-serve.service` inactive, 9,402 MiB free VRAM, 26 GiB available RAM, no concurrent workloads or memory stress tests).

## Provenance & configuration

- **Model:** `unsloth/NemoChonk-Nano-95B-A7B-Preview-GGUF`, revision `230bd63684ec5070de38c6feecec8ce2767de429`, file `NemoChonk-Nano-95B-A7B-Preview-UD-Q2_K_XL.gguf` (38,325,811,744 bytes, SHA-256 `fd09188dc98e3e33729367362be9d7287440c0c5a727de7b8f621d54efbad329`, verified).
- **Engine:** separate dual-pinned upstream `llama.cpp` `e251ff1fd3fb062bd2c7dda9d0c228039f1b06b8` (`1.2.0-dev`, SM86 CUDA, `.#server-nemochonk`). Qwen4's pinned `v1.1.1` stack was untouched.
- **Settings:** 1 slot, 65,536 `q8_0` K/V + index positions, `b=256`, `ub=256`, `-fa on`, `-t 6`, `--no-repack`, `--cache-ram 0`, `--no-cache-idle-slots`, `--no-context-shift`, `--fit off`, `LLAMA_MOE_CACHE_IN_GRAPH=0`, embedded chat template with reasoning preserved (default), `temp=1.0`, `top_p=1.0`, `min_p=0.005`, `seed=42`, `max_tokens=8192`, no speculation / no MTP / no `mmproj`.
- **VRAM budget (65K Q8_0):** `model = 3,292.00 MiB`, `KV + index = 340.01 MiB`, `recurrent state = 54.19 MiB`, `compute = 1,446.81 MiB`. With `--n-cpu-moe 40 --moe-cache-mib 3000` (all 28 MoE layers in host mmap), GPU used **8,885 MiB / 1,005 MiB free**. Upstream also automatically **borrowed unused compute scratch** for 551 extra MoE cache slots (`5` layers of `iq3_s`) for ubatches ≤31 tokens.
- **Note on `--n-cpu-moe`:** counts **block indices** (`blk.0`..`blk.37`), not MoE layer count. All 28 MoE layers sit at block IDs `[3,4,5,7,8,9,10,12,13,14,15,17,18,19,20,22,23,24,25,27,28,29,30,32,33,34,36,37]`, so `static=0` uses `--n-cpu-moe 40` and `static=2` (`blk.36, 37` = 2,160 MiB) uses `--n-cpu-moe 36 --moe-cache-mib 840`.

## Full-file local zero-weight audit

From `engines/nemochonk/bench/inspect_gguf.py --scan-zeros` across all 28 MoE layers (recorded in [results/nemochonk-gate1.jsonl](../../results/nemochonk-gate1.jsonl)):

- **Routed pool:** **31.95 GiB** (`32,712.0 MiB`), **638.9 MiB active/token** (10/512). Types: 27 `IQ3_XXS`, 16 `IQ3_S`, 8 `IQ2_S`, 3 `IQ2_XS`, 2 `Q2_K`.
- **Dense (non-emb):** 2,764.0 MiB; `token_embd`: 528.0 MiB; `output`: 528.0 MiB.
- **Zero-scale superblocks:** **284.63 MiB (0.870% of routed pool)** — **all in `ffn_up_exps.weight`**, **0.00 MiB in `ffn_down_exps.weight`**. Top layers:
  - `blk.03.up` (`IQ3_XXS`): **13.967% (82.13 MiB)**, `290,045 / 2,097,152` literal all-zero rows (spot-checked bytes `000000000000000000000000...` on rows 2, 8, 11).
  - `blk.07.up` (`IQ3_XXS`): **7.017% (41.26 MiB)**, `145,328` zero rows.
  - `blk.05.up` (`IQ3_XXS`): **6.891% (40.52 MiB)**, `142,967` zero rows.
  - `blk.04.up` (`IQ3_S`): **5.060% (33.40 MiB)**, `105,507` zero rows.
  - `blk.10.up` (`IQ3_XXS`): **4.588% (26.98 MiB)**, `94,928` zero rows.
- Unlike native MXFP4's dead `w2` columns (0.968 GiB theoretical, scattered inside live blocks), Unsloth's `UD-Q2_K_XL` conversion/quantization zeroed dead `w1` rows cleanly — yielding only **284.6 MiB** of reclaimable zero superblocks (**0.87%** of the pool), confirming compaction is low-leverage for Nano.

## Gate 1 benchmark results

Six serial fresh-server arms on [bench/prompts/math.txt](../../bench/prompts/math.txt) then [bench/prompts/code.txt](../../bench/prompts/code.txt) ([results/nemochonk-gate1.jsonl](../../results/nemochonk-gate1.jsonl), [results/nemochonk-intervals.jsonl](../../results/nemochonk-intervals.jsonl)). Committed throughput uses server `(predicted_n - 1) / (predicted_ms / 1000)`. All 12 requests stopped naturally.

| Arm (`n_cpu_moe / cache MiB / DIO`) | `math.txt` tok/s (HTTP s) | `code.txt` tok/s (HTTP s) | `code.txt` gen / 1st vis s | `code.txt` gap p50/p95/p99 ms | Arm hit % / upload GiB | `code.txt` reads GB / faults | Swap MiB | End expert RAM GiB |
|---|---:|---:|---:|---|---:|---:|---:|---:|
| **`dyn-mmap-cold`** (`40 / 3000 / 0`) | 24.29 (51.7) | **31.18** (186.1) | 5,738 / 165.3 | 31.3 / 44.7 / 57.5 | 69.23% / 1,284.4 | 10.66 / 41,178 | 734 | 26.4 |
| **`dyn-mmap-warm`** (`40 / 3000 / 0`) | **29.22** (37.5) | **32.37** (162.7) | 5,210 / 146.7 | **30.4 / 42.5 / 50.9** | **69.56%** / 1,171.2 | **5.99** / 28,494 | 736 | 26.5 |
| `static-mmap-cold` (`36 / 840 / 0`) | 22.83 (51.7) | 24.66 (239.3) | 5,858 / 215.0 | 39.9 / 51.2 / 62.1 | 49.63% / 1,993.8 | 9.90 / 32,952 | 723 | 26.3 |
| `static-mmap-warm` (`36 / 840 / 0`) | 23.63 (48.3) | 25.22 (213.4) | 5,330 / 186.9 | 39.2 / 49.0 / 55.8 | 49.43% / 1,848.7 | 5.54 / 15,945 | 733 | 25.8 |
| `dyn-dio-cold` (`40 / 3000 / 1`) | 13.72 (77.6) | 12.99 (328.5) | 4,223 / 287.8 | 76.5 / 109.3 / 127.4 | 69.33% / 993.2 | 881.5 / 292 | 0 | 0.02 |
| `dyn-dio-warm` (`40 / 3000 / 1`) | 13.75 (77.3) | 13.03 (361.8) | 4,669 / 315.5 | 76.2 / 109.6 / 128.6 | 69.41% / 1,074.8 | 969.4 / 55 | 0 | 0.02 |

*(Upload GiB = `llama_moe_cache` MiB / 1024 across both tasks. In `dyn-dio-*`, upstream read **1,039 / 1,123 GiB** via `direct I/O` straight off the Crucial P3 Gen3×4 NVMe.)*

**Key findings:**
1. **Dynamic-only + `LLAMA_MOE_CACHE_DIRECT_IO=0` dominates.** Upstream `llama.cpp` auto-enables direct I/O when `31.95 GiB > MemAvailable`, which would have crippled decode **2.48×** (`13.03` vs `32.37 tok/s`) and caused **162× more NVMe reads** (`969 GB` vs `6.0 GB` on `code.txt`). Always pass `--no-direct-io` on this 32 GB host.
2. **Dynamic-only beats static suffix by +28.4% warm** (`32.37` vs `25.22 tok/s`): pinning `blk.36, 37` (2,160 MiB) dropped dynamic cache hit rate on the remaining 26 layers from **69.56% → 49.43%**, inflating PCIe uploads from **192.7 → ~295 MiB/tok**.
3. **200K Q8_0 KV fits comfortably on 10 GB VRAM.** With `-c 204800 -ctk q8_0 -ctv q8_0 --cpu-moe --moe-cache-mib 2200 --no-direct-io`: `KV + index = 850.01 + 212.50 = 1,062.51 MiB` (**2.7× smaller than Qwen4's 2,869 MiB at 221K Q8_0**), `RS = 54.19 MiB`, `compute = 1,447.25 MiB` (borrowed 476 slots for 6 `iq3_s` layers), **8,813 MiB used / 1,077 MiB free**. Returned `'OK'` cleanly (23 prompt, 23 generated tokens).

## Correctness & comparison vs Qwen4 (same `math.txt` / `code.txt`)

- **`math.txt`:** **6/6 arms answered `7/22`** (`\boxed{\dfrac{7}{22}}`) and checked all complementary counts (`35 + 105 + 10 = 150 / 220`).
- **`code.txt`:** **6/6 arms passed `3,616 / 3,616`** independent sandboxed cases via `bench/check_intervals.py` (Bubblewrap).

| Model / quant | `math.txt` tok/s (HTTP s) | `code.txt` tok/s (HTTP s) | `code.txt` gen tokens | `math` / `code` correctness |
|---|---:|---:|---:|---|
| Qwen4 IQ3_XXS (`host32`, 3,400 MiB, cold launch) | 71.12 (20.2) | 84.04 (50.6) | 4,181 | `7/22` / 3,616/3,616 |
| Qwen4 Q4_K_S (`host32`, 2,820 MiB, cold launch) | 44.02 (30.2) | 50.46 (147.9) | 7,402 | `7/22` / 3,616/3,616 |
| **NemoChonk `UD-Q2_K_XL` (`dyn-mmap-cold`, 3,000 MiB)** | 24.29 (51.7) | 31.18 (186.1) | 5,738 | `7/22` / 3,616/3,616 |
| **NemoChonk `UD-Q2_K_XL` (`dyn-mmap-warm`, 3,000 MiB)** | 29.22 (37.5) | 32.37 (162.7) | 5,210 | `7/22` / 3,616/3,616 |

*(Note: Qwen4 runs used `server-fused2` with `F16` 65K KV and seed 42; NemoChonk used `server-nemochonk` with `Q8_0` 65K KV, recommended sampling `temp=1.0, top_p=1.0, min_p=0.005`, seed 42. Generated reasoning lengths differ, so HTTP time is not a matched-output speedup.)*

## Gate 2 verdict: **CONDITIONAL GO (only if you want NemoChonk's quality/200K fit)**

`UD-Q2_K_XL` is **genuinely usable today** on this desktop (**32.4 tok/s warm, 31.2 tok/s cold, 6/6 math & 6/6 3,616-case code pass, 200K Q8_0 KV fits with 1.08 GiB free VRAM**).

Transfer-vs-compute budget at `dyn-mmap-warm` (`32.37 tok/s` = **30.9 ms/tok**):
- Actual PCIe upload traffic is **~193 MiB/tok (202 MB/tok)** → **~8.3 ms/tok** ideal H2D at 24.45 GB/s.
  **Correction, 23 December:** the uploads came from pageable memory and took far longer than this ideal, about 1 ms per MoE layer when measured. They were the main cost, not a small part of it.
- That leaves **~22.6 ms/tok** in compute, mmap page faults (~5.5 faults/tok), GDP (`r=3`), and sync overhead — meaning **there is real headroom (potentially 40–55 tok/s)** before hitting PCIe transfer limits!

**Highest-leverage Gate 2 work (if pursuing NemoChonk over Qwen4):**
1. **CUPTI profile** `dyn-mmap-warm` to split the ~22.6 ms/tok between GDP (`r=3`, 24 heads), ReLU² MoE compute, pageable mmap faults, and H2D sync.
2. **Pre-attention shortcut async H2D overlap:** exploit `nemochonk.cpp`'s `hc_moe_read` being independent of attention/GDP to overlap the 8.3 ms H2D transfer with the full attention/GDP block.
3. **Avoid** compaction of dead `w1`/`w2` rows (only 0.87% reclaimable in `UD-Q2_K_XL`) and **avoid** `LLAMA_MOE_CACHE_DIRECT_IO=1`.
4. **Broaden quality evaluation** beyond `math.txt` / `code.txt` before replacing Qwen4 IQ3_XXS (which is still **2.6× faster** on short code answers).
