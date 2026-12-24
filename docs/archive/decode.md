# Single-agent decode measurements

Use [`--decode`](../serving.md#single-agent-decode) when most of the wait is generation. At nearly identical projected VRAM it raised warm throughput **17.6%** on the short prompts. With a 50K repository it saved about a second on a coding request but cost nearly eight seconds on the first prefill. For one import and a short coding session, prefer `--agent` alone.

## Wave 3: matcher coverage

`server-fused2` and `backend-fused2` now include `6e7ecbb`. For the original Wave 2 plugin (`6afdf8df…`), build this same target at `75033ca`. The server and inference settings are unchanged. These changes concern single-slot SM86 dispatch:

- GGML refuses to elide a view backed by nonconstant storage outside a fusion. Keep the convolution bank destination and external Z views available; check their edges and layouts. Only the arithmetic intermediates disappear. For the four pool slices follow the **immediate** reshape, not the underlying flat gather buffer. The earlier 10/10 pool claim was not supported by the saved top-32 profile.
- QSA normalizes an indexer tensor before the query projection. An unrelated RMS operation no longer clears the HC Q8_1 pack. The pack remains bounded by graph, stream, source, addresses and the last eligible consumer before a write or the next HC block.
- On layers 0–2 the allocator put K at the start of the four-tap convolution input. One grid would race the Q reads. Run the 16 Q heads first, then the 48 remaining heads on the same stream. Keep the single launch for disjoint buffers.

### Matched short decode (21 December 2026)

RTX 3080 10 GB, i5-11400, 16 GB RAM, NixOS, host `b12977-1579b02`. A = Wave 2 `6afdf8df…`, B = Wave 3 `d3ac9b7b…`. Both used ISTA IQ3_XXS `97be0ad8…`, lazy Q8_0 PLE `537fac73…`, embedded Jinja `32f281fe…`, one 65,536-position F16 slot, batch/ubatch 256, high effort, temperature 1, top-k 20, top-p .95, min-p 0, no speculation. Manual 0 static layers + 4,400 MiB experts, adaptive readahead, direct uploads, no prompt reuse or OS cache reset.

[FP32 logits](../../results/wave3-logits.jsonl) matched across 512 × 248,320 values (`5d659a98…`). In the [eight uninstrumented sessions](../../results/wave3-short.jsonl), all 32 requests matched by prompt and generated token IDs. Each server uploaded 74,926,637,056 bytes. Warm = SQL, prose and repeated code after the initial code request, 768 generated tokens each. Pool `(predicted_n − 1)` over server decode seconds. HTTP and paging columns are per-process means over the warm requests; swap is the maximum.

| Order | Warm committed tok/s A → B | Change | Warm HTTP s | Reads MB | Major faults | Swap MiB |
|---|---:|---:|---:|---:|---:|---:|
| ABBA | 99.92 → 103.95 | +4.04% | 24.34 → 23.70 | 667 → 589 | 5,678 → 2,056 | 728 → 668 |
| BAAB | 101.31 → 106.08 | +4.71% | 23.90 → 22.87 | 448 → 406 | 832 → 2,442 | 614 → 558 |
| Pooled | **100.61 → 105.01** | **+4.37%** | **24.12 → 23.28** | 557 → 497 | 3,255 → 2,249 | 728 → 668 |

SQL moved from 98.44 to 103.93, prose from 100.08 to 104.47, and repeated code from 103.43 to 106.67 tok/s. Mean HTTP time for all four requests fell from 32.84 to 31.44 s. Both orders improved despite the reversal in major faults. The best warm session was 107.95 tok/s. The earlier 108–112 forecast was above the pooled result; use the paired baseline here rather than comparing to the earlier 104.23 run.

The separate [64-step CUPTI window](../../results/wave3-trace.jsonl) ran B then A. The old top-32 cutoff hid a remaining conversion. The [probe](../../engines/qwen4/bench/http_trace.hpp) now records all kernel groups; their counts sum to 82,304 and 73,088. The [summary](../../engines/qwen4/bench/wave_summary.py) shows `unlisted` for absent conversions in truncated traces.

| Per decode step | Wave 2 | Wave 3 |
|---|---:|---:|
| Kernel launches | 1,286 | 1,142 |
| Standalone `quantize_q8_1` (8 / 16 blocks) | 11 / 30 | 1 / 0 |
| `ram_conv_concat_store` | 0 | 31 |
| `ram_norm_gated_q8` | 0 | 30 |
| `ram_ssm_conv_silu_qk_norm` (64 / 16 / 48 blocks) | 27 / 0 / 0 | 27 / 3 / 3 |
| `ram_kpool_mean_norm` | 0 | 10 |
| Kernel union | 6.318 ms | 6.093 ms |
| H2D union (13.57 MB, no kernel overlap) | 0.677 ms | 0.675 ms |
| GPU busy union | 7.089 ms | 6.852 ms |
| Pre-router waits | 5.513 ms | 5.310 ms |

`server-fused2 --decode` also passed all six [live API checks](../serving.md#live-checks) with automatic 0 + 4,605 MiB placement (8,345 MiB projected). This is a different budget from the timings. To reproduce the pairs, keep the old plugin under a separate name and use the same server host:

```sh
nix build .#server --builders '' -o build/server
nix build .#probe --builders '' -o build/probe
nix build .#trace --builders '' -o build/http-trace
nix build "git+file://$PWD?rev=$(git rev-parse 75033ca)#backend-fused2" --builders '' -o build/w2-backend
nix build .#backend-fused2 --builders '' -o build/w3-backend
for mode in logits trace short; do
    python3 -B engines/qwen4/bench/backend_pair.py "$mode" build/w3-pairs \
        build/w2-backend/lib/ggml-cuda.so build/w3-backend/lib/ggml-cuda.so >"build/$mode.jsonl" || exit
done
python3 -B engines/qwen4/bench/wave_summary.py build/short.jsonl build/trace.jsonl
```

### Synthetic parity

GDB localized the old exit 139 to the pinned `ggml_cuda_topk_moe_fusion` in `fusion.cu:810`: after a final normalization reshape the matcher reads the next node to look for `SCALE`. The [checker](../../engines/qwen4/bench/fused2.cpp) now consumes the router outputs with `DUP`. Marking the ID or beta/alpha gate views directly as outputs would also expose their backing intermediates, suppressing those fusions. This fixes the test graph, not the upstream out-of-range read for arbitrary terminal graphs.

The extended checker compares the in-place K case, non-elidable intermediates, an intervening independent RMS, nested pool views and changing inputs. It matched **8,660,800 bytes** of FP32 and I32 output (`c35f05ae…`) across `backend-fused`, Wave 2 and Wave 3. Inspect stderr for actual dispatch; the binary output alone cannot distinguish fallback. Host trace lines count dispatch, not graph replays.

```sh
nix build .#backend-fused --builders '' -o build/backend-fused
nix build .#backend-fused2 --builders '' -o build/w3-backend
nix develop -c g++ -std=c++20 -O2 engines/qwen4/bench/fused2.cpp -lggml -lggml-base -o build/w3-check
build/w3-check build/backend-fused/lib/ggml-cuda.so >build/reference.bin
RAM_FUSED2_TRACE=1 build/w3-check build/w3-backend/lib/ggml-cuda.so >build/candidate.bin
cmp build/reference.bin build/candidate.bin
```

## Sparse quantized decode experiment

`nix run .#server-sparse -- --long` opts into two additional changes over the updated `server-fused2`. Use `--long` for Q8_0 KV/index. `--decode` requires F16. Neither change shrinks the graph allocator's scratch reservation or lends unused KV memory to the expert cache.

1. **Attention** ([patch](../../engines/qwen4/kernels/sparse-vec.patch)). For one SM86 query/stream, D=256, matching Q8_0 or Q4_0, no bias, softcap or row indirection, and a sparse bound at most half the padded width (minimum width 4,096), each warp ballots 32 F16 mask entries. Skip empty warps' iterations and load only visible keys. Preserve the first V multiply-add of each nonempty iteration even when masked: skipping this term changed FP32 outputs on scattered masks, despite identical split maxima and sums. Keep the dense kernel's occupancy-based grid and original accumulation order. This still scans the mask, not every K/V row.
2. **Indexer** ([matcher and kernel](../../engines/qwen4/kernels/pooled.cuh)). `GET_ROWS → RESHAPE → FILL → LIGHTNING_INDEXER` consumes the second half of each raw/pooled bank row. Keep the fill, read the actual cell indices and row stride, and dequantize into registers for four 128-wide heads. Do not assume adjacent representatives after edits or padding. Restrict the match to a single query and complete groups of eight pools. A visible gather, additional consumer or unsafe output overlap falls back.

The [synthetic check](../../engines/qwen4/bench/sparse_vec.cpp) uses 16 query and two KV heads, 4,096 / 8,193 / 200,000 positions, and single, contiguous, scattered finite-bias and four-member pool masks. With the 2,051-row bound, 4,096 tests dense fallback. It also compares indexer scores for 50,048 pools with sequential, repeated, nonmonotone and padded representatives, plus an exposed gather. The comparison assumes finite KV data: skipping a masked nonfinite value can change NaN propagation. Run on an idle GPU; the `us` values are per attention graph (64 queued executions after warmup), **not server tokens/s**.

```sh
nix build .#backend-sparse --builders '' -o build/backend-sparse
nix develop -c g++ -std=c++20 -O2 engines/qwen4/bench/sparse_vec.cpp -lggml -lggml-base -o build/sparse-check
build/sparse-check build/w3-backend/lib/ggml-cuda.so >build/dense.bin
RAM_FUSED2_TRACE=1 build/sparse-check build/backend-sparse/lib/ggml-cuda.so >build/sparse.bin
cmp build/dense.bin build/sparse.bin
```

**Clean Nix builds on the RTX 3080.** The current `backend-fused2` (`d3ac9b7b…`) and `backend-sparse` (`265d74c5…`) matched all [1,792,704 synthetic output bytes](../../results/wave3-synthetic.jsonl), SHA-256 `4c86fa51…`. With 2,051 live rows in groups of four plus a three-row tail at 200,000 positions (trial 3), the single attention graph took **1,306.51 → 65.56 µs for Q8_0** and **1,327.39 → 71.13 µs for Q4_0**. Trial 0 has a single live row, 1 a contiguous tail and 2 evenly spaced biased rows. These are individual microbenchmark runs.

The [instrumented Q8_0 server pair](../../results/wave3-q8-diagnostic.jsonl) used the same model, PLE, template and sampling as the short A/B, seed 42, 9,979 uncached prompt tokens in a 16,384-position slot, 512-token batches and 0 + 3,900 MiB experts. All **128 × 248,320 FP32 logits** matched (`47b6026f…`). Both hit the cap in reasoning. The 64-step CUPTI window confirms ten sparse VEC calls and ten `ram_pooled_scores` calls per step. The 2,560-row Q8_0 gather disappeared; the four-row gather remained. Summed kernel times per step were 708 → 656 µs for VEC and 126 → 32 µs for large gather plus indexer versus direct scoring. Both VEC launches used the same `[1,17,16]` grid.

### 200K repository decode

The [fixed-prefix pair](../../results/wave3-200k-prefix.jsonl) ran the Wave 3 dense plugin first, then the sparse plugin, without probes. Both used the same host, weights, Q8_0 PLE, embedded template and high-effort sampling as the short comparison, with seed 43, no speculation, one 212,992-position Q8_0 KV/index slot, batch/ubatch 512 and 0 + 2,048 MiB experts. Each fresh server evaluated **200,339 uncached tokens** from 345 repository sections, with no truncation or OS cache reset. Earlier metadata counted two attempted section headers that did not fit; the actual prompt ends in section 0345. Both projected 7,605 MiB and reported 1,482 MiB free after the request.

| First 1,536 generated tokens | Dense | Sparse |
|---|---:|---:|
| Committed decode tok/s (1,535 timed gaps) | 37.40 | **72.31** |
| Server decode s | 41.04 | 21.23 |
| Prompt evaluation s | 331.95 | 335.09 |
| Client first output s | 332.12 | 335.15 |
| Client p95 / p99 stream gap ms | 32.98 / 51.34 | 20.10 / 29.03 |
| HTTP through cap s | 373.18 | 356.39 |
| Physical reads GB / major faults | 8.81 / 126,331 | 12.65 / 64,245 |
| Process swap at end MiB | 945 | 877 |

Sparse decode was **93.34% faster** on this prefix, but prefill dominated and elapsed time fell only **4.50%**. Both servers uploaded 98,842,443,776 bytes. The request and response text hashes matched, including 5,630 reasoning characters. All three codes appeared in reasoning; both requests hit the cap before visible output, so neither passed visible recall.

**[Reverse order, natural stop](../../results/wave3-200k-stop.jsonl).** With the same prompt and a 12,288-token limit, sparse ran first. Both stopped after 2,373 tokens, with identical text (`dc02e057…`) extending the capped prefix and 154,432,544,768 upload bytes each. Decode was **37.36 → 71.81 committed tok/s (+92.18%)** dense → sparse, taking 63.48 → 33.03 s. Prefill took 332.56 → 334.38 s, HTTP 396.22 → 367.60 s, and client p95/p99 gaps were 31.99/48.72 → 19.34/24.83 ms. Neither returned a visible answer: both streams contained 8,537 reasoning characters, all three codes in reasoning and zero content deltas. These are times to stop, **not** times to a correct answer. Raising the cap alone did not fix the failure.

**[Quoted-marker control](../../results/wave3-200k-quoted.jsonl).** Quoting 13 literal markers in the source files changed the rendered prompt to **200,376 uncached tokens**. With the same seed, settings, 12,288-token limit and sparse-first order, both returned all three codes with the right labels in order in visible content. Both then hit the generation cap during the summary. The reasoning shared an 18,105-character prefix, then diverged. Uploads differed too (879.12 GB dense, 876.39 GB sparse). These are equal-budget runs on different sampled paths, not a matched-output speedup or evidence of complete answers. A single seed cannot establish why the original lacked visible output.

| Quoted snapshot | Dense | Sparse |
|---|---:|---:|
| Committed decode tok/s (12,287 timed gaps) | 36.19 | 69.57 |
| Server prefill / decode s | 334.80 / 339.55 | 335.58 / 176.61 |
| Client first output / first visible content s | 334.99 / 529.49 | 335.77 / 444.88 |
| Client time through all three labeled codes s | 530.91 | 445.63 |
| Client p95 / p99 stream gap ms | 32.28 / 41.29 | 19.30 / 26.43 |
| HTTP through cap s | 674.54 | 512.39 |
| Physical reads GB / major faults | 14.58 / 57,449 | 13.19 / 59,275 |
| Visible recall | 3/3 | 3/3 |

### Completed 200K answers

**[Dense then sparse](../../results/wave3-200k-full.jsonl).** Both stopped naturally after **12,387 generated tokens**, 99 beyond the earlier cap. The 21,966 reasoning characters and 16,927 visible characters matched exactly (`9bd0696d…`), extending the earlier dense output. Both returned **3/3 exact labeled codes in order** and uploaded 886,628,868,096 bytes each. Neither truncated the prompt. No probes or prompt reuse.

The same quoted 200,376-token request now allowed 20,480 generated tokens in a 221,184-position Q8_0 slot. Both used 0 + 2,048 MiB experts, 512/512 batches and a 768 MiB planner reserve (7,742 MiB projected). Model, PLE, template, high-effort sampling, seed 43 and no speculation were as above.

| Matched answer | Dense | Sparse |
|---|---:|---:|
| Committed decode tok/s (12,386 timed gaps) | 33.78 | **66.25** |
| Server prefill / decode s | 361.53 / 366.68 | 347.84 / 186.97 |
| Client first output / first visible content s | 361.72 / 574.58 | 348.05 / 456.98 |
| Client time through all three labeled codes s | 576.09 | 457.83 |
| Client p95 / p99 stream gap ms | 36.66 / 56.05 | 20.81 / 31.57 |
| HTTP through natural stop s | 728.41 | **535.02** |
| Physical reads GB / major faults | 23.12 / 122,981 | 16.54 / 93,911 |
| Process swap at end MiB | 1,030 | 1,029 |

Decode improved **96.12%**, saving 179.71 s. HTTP time fell **26.55%** (193.39 s). Prefill was also 13.69 s shorter and the second process read 6.58 GB less from storage; do not credit the entire wall-time difference to the kernels.

**Answer check against snapshot `00209ff`.** The response covered architecture, module responsibilities, build and verification, and tradeoffs. It correctly located the notes after sections 0038, 0179 and 0295, identified the last section (0345), described the SM86 build and quoted the async MoE results. It incorrectly called the fused variant the default: the snapshot's `flake.nix` binds `server` to `backend` and `server-fused2` to `backend-fused2`. It also repeated the snapshot roadmap's stale exit-139 warning for the already repaired checker. The recall score measures retrieval, not factual accuracy of the whole summary.

**[Reverse order, same request](../../results/wave3-200k-full-reverse.jsonl).** Both stopped naturally with all three labeled codes in order, no prompt reuse or truncation. Sparse ran first and repeated the entire 12,387-token response and upload count. Dense generated 13,651 tokens (`1eb8762b…`), uploading 976,305,979,392 bytes. Its reasoning and visible answer extended the *earlier sparse* 12,288-token control, including all 15,149 visible characters. Both sampled paths therefore occurred on both backends. The longer answer also covered the requested topics and correctly identified the three sections.

| Reverse order | Dense (second) | Sparse (first) |
|---|---:|---:|
| Committed decode tok/s | 36.04 | 67.53 |
| Server prefill / decode s | 490.82 / 378.74 | 341.19 / 183.41 |
| Client first output / first visible content s | 491.00 / 701.09 | 341.29 / 446.98 |
| Client time through all three labeled codes s | 702.39 | 447.80 |
| Client p95 / p99 stream gap ms | 32.63 / 50.48 | 20.23 / 30.41 |
| HTTP through natural stop s | 869.74 | 524.71 |
| Physical reads GB / major faults | 237.70 / 356,688 | 14.94 / 87,305 |

The dense process's `/proc` read counter rose from 3,328,172,032 to 241,026,039,808 bytes over the request. These process-level counters include readahead and do not identify the responsible phase. The different output lengths and paging make this a repeatability check, not a second matched speedup.

### Long-context repeatability

**Follow-up:** [Wave 4](wave4.md) captured the real score vectors, reproduced the historical row-3,848 hash by changing one tied pool and isolated a second tie that changes the sampled trajectory.

**[Four instrumented server runs](../../results/wave3-long-logits.jsonl).** On the quoted 200,376-token prompt, all four runs produced the same **6,000 sampled IDs**, 18,629 reasoning characters and 409,709,035,520 upload bytes. Runs 1–2 were dense then sparse; runs 3–4 reversed the order with `--fit-target 1024` instead of 1,280 MiB because less VRAM was free. The actual context, expert budget and 7,605 MiB projection stayed fixed. These are numerical checks, not throughput measurements.

| Comparison | Identical FP32 rows out of 6,000 |
|---|---:|
| Dense 1 vs sparse 2 | 5,999 |
| Dense 4 vs sparse 3 | 6,000 |
| Dense 1 vs dense 4 | 5,999 |
| Sparse 2 vs sparse 3 | 6,000 |

Only dense run 1 differed, at zero-based row 3,848 (all 248,320 values, maximum absolute difference 0.12301). The top-20 token set and sampled argmax agreed, and the next row matched byte-for-byte. The diagnostic text extended the uninstrumented dense prefix beyond the point where the earlier sparse answer diverged. The discrepancy did not consistently follow the plugin, and the diagnostic did not reproduce the differing draw.

**[Synthetic top-k membership](../../results/wave3-topk-ties.jsonl).** Both plugins use upstream CUB `DeviceTopK` for single-row pool selection. Its CUDA path requests `determinism::not_guaranteed`. The [checker](../../engines/qwen4/bench/topk_ties.cpp) fixes 511 winners in 51,072 scores and varies the number tied for the last of 512 places. In 256 executions per case, both plugins returned one set with one or two candidates. With 32 tied candidates, dense returned three distinct sets and sparse four. This changes which pools enter the attention mask, not just their order. No real pool scores were captured here, so a boundary tie remains a hypothesis for the server discrepancy.

```sh
nix develop -c g++ -std=c++20 -O2 engines/qwen4/bench/topk_ties.cpp -lggml -lggml-base -o build/topk-ties
build/topk-ties build/w3-backend/lib/ggml-cuda.so
build/topk-ties build/backend-sparse/lib/ggml-cuda.so
```

### Long-context A/B protocol

Freeze one snapshot outside the working tree. [The driver](../../engines/qwen4/bench/long_decode.py) targets characters, so calibrate using `/apply-template` and `/tokenize` as in [`render`](../../engines/qwen4/bench/prime_slots.py). For snapshot `00209ff`, seed 43 and the embedded template, 3.155368652422251 characters/token rendered 200,339 tokens. Check `prompt_n` in the server record. Each of the three codes occurs once, near 10%, 50% and 85% of the prompt by character. Seed 42's original codes also appear in a prior report in the snapshot. The driver now changes colliding suffixes deterministically and only passes recall for unique codes reproduced in order in **visible** text.

`recall.labeled` additionally checks that the first occurrences have the requested labels, colon and exact case, allowing Markdown emphasis. On a passing labeled response, `recall.labeled_recall_ms` is the time from HTTP request start to the stream event containing the last character of the third code. This measures retrieval latency only. Check `finish`, truncation and the summary separately.

```sh
snapshot=$(mktemp -d)
git archive 00209ff | tar -xf - -C "$snapshot"
for arm in w3-backend backend-sparse; do
    GGML_BACKEND_PATH="$PWD/build/$arm/lib/ggml-cuda.so" \
    python3 -B engines/qwen4/bench/long_decode.py --out "build/long-pair/$arm" --repo-dir "$snapshot" \
        --seed 43 --target-tokens 200000 --chars-per-token 3.155368652422251 \
        --tokens 1536 --timeout 7200 -- --long -c 212992 --n-cpu-moe 40 \
        --moe-cache-mib 2048 -b 512 -ub 512 || exit
done
python3 -B engines/qwen4/bench/long_decode.py --audit build/long-pair
```

For the natural-stop comparison use a fresh output directory, reverse the loop order and pass `--tokens 12288`. To reproduce the quoted control, also pass `--quote-chat-markers` before `--`. This replaces angle brackets with square brackets on 13 literal Qwen chat and thinking markers inside the snapshot, preserving all character positions and leaving the server's template intact. The control used a prequoted copy of the snapshot; the flag reproduces its prompt SHA-256 `620cb331…` from the original archive.

For the completed answer use `--quote-chat-markers --tokens 20480` before `--`, replace `-c 212992` with `-c 221184 --fit-target 768`, and keep the 2,048 MiB expert budget. Use fresh output directories for each order.

For a separate diagnostic use `--seed 42 --target-tokens 9100 --chars-per-token 3.8 --tokens 128`, `-c 16384 --moe-cache-mib 3900` and the same batch sizes. Set `LD_PRELOAD="$PWD/build/http-trace/lib/trace.so" RAM_CUPTI_EARLY=1 RAM_PROBE_LOGITS="$PWD/build/<fresh-run>/logits.bin"` with `--out build/<fresh-run>` per arm. Compare the binaries and inspect `probe: cupti` in `server.log` for steps 65–128. Keep this instrumentation out of throughput runs.

For a longer numerical diagnostic, use the quoted snapshot protocol with `--tokens 6000`, `LD_PRELOAD="$PWD/build/probe/lib/probe.so"` and a fresh `RAM_PROBE_LOGITS` path per run. Allow 5.96 GB per run. After both servers exit, run `python3 -B engines/qwen4/bench/long_logits.py <dense-dir> <sparse-dir>`. It checks prompt IDs, batch boundaries, routing paths and sampled IDs before comparing FP32 rows. Row indices are zero-based. The last comparable row includes the first different draw because the histories feeding that row still agree. Subsequent rows are excluded. Keep the full logs and binaries outside Git.

## SM86 decode fusion v2

`nix run .#server-fused2 -- --decode` extends `backend-fused` ([`engines/qwen4/kernels/fused2.cuh`](../../engines/qwen4/kernels/fused2.cuh), [`engines/qwen4/kernels/fused2-kernels.cuh`](../../engines/qwen4/kernels/fused2-kernels.cuh), [`engines/qwen4/kernels/fused2.patch`](../../engines/qwen4/kernels/fused2.patch)) with second-wave single-token SM86 fusions. On the RTX 3080 at dynamic-only placement (**0 + 4,400 MiB**), it raised pooled warm short decode over `backend-fused` from **98.76 → 104.23 committed tok/s (+5.53%)** across eight matched sessions (peak warm session `short-7` **105.04 tok/s**, cold first code `short-4` **107.97 tok/s**). On the 50K repository workload at **0 + 3,400 MiB**, it raised pooled coding decode **78.51 → 82.75 committed tok/s (+5.39%)** while cutting mean import prefill **58.33 → 57.36 s** and mean seven-request time **78.36 → 76.47 s**.

- **HC pipeline:** `ram_norm_pack2` zeroes atomic publish counters inline; `ram_hc_down2` uses a 4-block pipelined Q8_0 dot with L2-coherent `__ldcg` publish (`0.504 → 0.459 ms/step`); `ram_hc_up_pre` fuses HC up Q8_0 + `DSV4_HC_PRE` gated + optional Q8_1 cache of `mixed[2048]` (`0.374 + 0.120 = 0.494 → 0.421 ms/step`, caching hit **30/30** GDN `wqkv_z` and missed 10 QSA `wq`).
- **Router + shared expert:** `ram_router_topk` fuses the FP32 router projection with `topk_moe_cuda` (`0.202 + 0.143 = 0.345 → 0.309 ms/step`); `ram_shared` now matches **40/40** layers (up from 39/40 in `backend-fused`).
- **Linear & sparse attention prologues/epilogues:** `ram_ba_gate_prep` (30/30 layers, `0.069 ms/step`), `ram_ssm_conv_silu_qk_norm` (27/30 layers, `0.043 ms/step`) and QSA `cont_sig_mul_q8`. See the [Wave 3 investigation](#wave-3-matcher-coverage) for pool matching.
- **Wave 2 gaps:** `conv_concat_store`, `norm_gated_q8`, three `ssm_conv` layers and the ten QSA `wq` Q8_1 cache hits did not fire in that build. See [Wave 3](#wave-3-matcher-coverage).

### Dynamic-only v2 results (21 December 2026)

NixOS, i5-11400, RTX 3080 10 GB, 16 GB RAM, server `b12977-1579b02` (Wave 2 host build). ISTA IQ3_XXS `97be0ad8caca2bdc547333da095d8551bc8019c2`, lazy Q8_0 PLE `537fac73…`, embedded Jinja `32f281fe…`. One 65,536-position F16 slot, high effort, temperature 1, top-k 20, top-p .95, min-p 0, no speculation. 32/32 routing, adaptive readahead, direct uploads, `RAM_ASYNC_MOE=0`. Serial fresh servers, manual dynamic-only budgets, no OS cache reset. A = `backend-fused` (`5c94251f…`), B = `backend-fused2` (`6afdf8df…`).

**[512-row FP32 server logits](../../results/fused2-dyn-logits.jsonl)** matched byte-for-byte at 0 + 4,400 MiB (SHA-256 `5d659a98e4fafd1a5fd9ffca8eb0843f72bb21f1e9f73946b605b3cb8a359318`). See [synthetic parity](#synthetic-parity) for the later standalone checker fix.

**[64-step CUPTI trace](../../results/fused2-dyn-trace.jsonl)** (0 + 4,400 MiB, B then A, separate from timing):

| Per step (0 + 4,400 MiB) | Fused (`5c94251f…`) | Fused v2 (`6afdf8df…`) | Delta |
|---|---:|---:|---:|
| Kernel launches | 1,605 | **1,286** | −319 (−19.9%; −49.0% vs stock 2,519) |
| Standalone `quantize_q8_1` | 83 (0.105 ms) | **41 (0.052 ms)** | −42 (−50.6%; −90.7% vs stock 441) |
| Kernel union | 6.757 ms | **6.324 ms** | −0.433 ms (−6.4%; −27.6% vs stock 8.730 ms) |
| H2D union (13.57 MB) | 0.664 ms | 0.670 ms | +0.006 ms |
| GPU busy union | 7.515 ms | **7.089 ms** | −0.426 ms |
| Pre-router waits | 5.878 ms | **5.477 ms** | −0.401 ms |
| Window per step | 11.493 ms | **10.290 ms** | −1.203 ms |
| Kernel ∩ H2D overlap | 0 ns | 0 ns | — |

**[Eight short sessions](../../results/fused2-dyn-short.jsonl)**, 0 + 4,400 MiB (projected 8,138 MiB), batch/ubatch 256, four 768-token prefixes per server, no prompt reuse. All 32 requests matched prompt and generated IDs by task; every process recorded 74,926,637,056 upload bytes (69.78 GiB).

| Order | Warm tok/s A → B | Warm HTTP s/process | All four HTTP s/process | Warm reads MB | Warm faults | Max swap MiB |
|---|---:|---:|---:|---:|---:|---:|
| ABBA | 97.01 → 103.59 | 24.88 → 23.38 | 33.51 → 31.45 | 585 → 395 | 2,274 → 627 | 442 → 354 |
| BAAB | 100.57 → 104.87 | 24.04 → 23.13 | 32.33 → 31.09 | 268 → 227 | 612 → 325 | 339 → 263 |
| Pooled | **98.76 → 104.23** | **24.46 → 23.25** | **32.92 → 31.27** | 426 → 311 | 1,443 → 476 | 442 → 354 |

By task: SQL 98.58 → 104.10, prose 98.35 → 104.52, repeated code 99.37 → 104.07 tok/s. Mean warm prompt evaluation was 1.16 → 1.17 s/process.

**[Four 50K repository sessions](../../results/fused2-dyn-repo.jsonl)**, 0 + 3,400 MiB (projected 7,921 MiB), `--agent`, batch/ubatch 1,024, eight checkpoints, minimum spacing zero, BAAB. Within each seed, requests, cache/eval/generated counts, reasoning-plus-answer text, and upload bytes matched (49.35 GiB seed 43, 61.27 GiB seed 42). Sandbox grading after fence extraction passed **11/11** on seed 43 and **9/11** on seed 42 in both arms.

| Seed and order | Coding tok/s A → B | Coding HTTP s | Import prefill s | Seven requests s | Coding reads MB | Max swap MiB |
|---|---:|---:|---:|---:|---:|---:|
| 43 BA | 77.51 → 82.13 | 13.97 → 13.25 | 58.80 → 58.42 | 77.30 → 76.35 | 355 → 338 | 935 → 994 |
| 42 AB | 79.29 → 83.22 | 17.84 → 17.02 | 57.87 → 56.30 | 79.42 → 76.58 | 309 → 307 | 792 → 447 |
| Pooled / mean | **78.51 → 82.75** | **15.91 → 15.13** | **58.33 → 57.36** | **78.36 → 76.47** | 332 → 322 | 935 → 994 |

Mean coding first output / first content was 678 / 2,085 → 684 / 1,997 ms; mean client p95 / p99 output gaps 23.8 / 28.9 → 22.8 / 27.7 ms; import reads averaged 3.99 → 3.34 GB.

**Live API and realistic 39.6K multi-file check.** `server-fused2 --decode` with automatic placement (`static=0, cache=4,605 MiB`, projected 8,345 MiB) passed all six [live API checks](../serving.md#live-checks). On [`engines/qwen4/bench/long_decode.py`](../../engines/qwen4/bench/long_decode.py) (`--target-tokens 32768 --tokens 256`, [record](../../results/long-decode-32k.jsonl)), a **39,630-token** multi-file repository prompt with three depth-spaced needles (`MARIGOLD-5506`, `VERDIGRIS-5012`, `FJORD-4657`) prefilled in **79.51 s** and decoded **256 tokens at 82.94 committed tok/s** (`p95=16.5 ms`, `p99=22.3 ms`, 2.69 GB reads, 27,849 major faults, 579 MiB swap). All **3/3 needles** appeared inside reasoning (`reasoning_found=[true,true,true]`, 851 reasoning chars), but the 256-token cap stopped (`finish="length"`) before visible content (`content_chars=0`); use `--tokens 1024+` when grading end-to-end recall at high effort.

## SM86 decode fusion

`nix run .#server-fused -- --decode` opts into another round of single-token fusion over `backend-routed`. On the RTX 3080 at dynamic-only placement (**0 + 4,200 MiB**), it raised pooled warm short decode **89.99 → 92.93 committed tok/s (+3.27%)** across eight matched sessions despite heavier warm paging (1,287 → 1,503 MB reads, 10,258 → 12,546 major faults). Peak warm session (`short-7`) averaged **96.43 tok/s** (repeated code **97.43**, prose **96.05**, SQL **95.82**). The [matcher](../../engines/qwen4/kernels/fused.cuh) runs only on SM86 without concurrent streams. It checks device buffers, layout, graph edges, output uses, overlap, projection dispatch and both source scales. Unmatched graphs continue through routed and upstream dispatch.

- **HC:** `RMS_NORM → MUL → RESHAPE [→ RESHAPE] → MUL_MAT → SCALE → VIEW → SiLU → MUL_MAT`. The 512-thread float4 norm packs Q8_1 **and** retains the FP32 streams for `DSV4_HC_PRE`. Down uses GGML's 32 × 4 partial order over 256 Q8_0 blocks per row. Keep all 260 scaled values for the injection view; pack SiLU of the first 256 for the existing HC up kernel.
- **Routed:** gate and up `MUL_MAT_ID` with adjacent weights or intervening weight views, split SwiGLU, then down with the same eight IDs. Six IQ formats, independent gate/up and down types. Each block packs 32 activations. Down computes one row across eight experts, writing each result or folding the recognized weighted views and adds in slot order. Negative slots contribute zero.
- **Shared:** two Q8_0 projections, split SwiGLU, Q8_0 down, scalar F32 projection and sigmoid, multiply and residual add. The ninth input-quantizer block handles the scalar gate with MMVF's float2 order. The final multiply rounds before the add. When the routed reduction is the residual and the inputs coincide, both paths use one packed input; otherwise the shared path can run separately.

The [kernels](../../engines/qwen4/kernels/fused-kernels.cuh) use stream-local pooled scratch. HC down and shared gate/up retain one block per row. Each group of 32 producers publishes its FP32 rows through a device-scope acquire/release counter initialized in the preceding launch. Only the last warp packs that group, without spinning.

### Dynamic-only results (21 December 2026)

NixOS, i5-11400, RTX 3080 10 GB, 16 GB RAM, server `b12977-1579b02` (with Wave 1 host hooks). ISTA IQ3_XXS `97be0ad8caca2bdc547333da095d8551bc8019c2`, lazy Q8_0 PLE `537fac73…`, embedded Jinja `32f281fe…`. One 65,536-position F16 slot, high effort, temperature 1, top-k 20, top-p .95, min-p 0, no speculation. 32/32 routing, adaptive readahead, direct uploads, `RAM_ASYNC_MOE=0`. Serial fresh servers, manual dynamic-only budgets, no OS cache reset. A = routed (`5507d9ef…`), B = fused (`5c94251f…`).

**[512-row FP32 logits](../../results/fused-dyn-logits.jsonl)** matched byte-for-byte at 0 + 4,200 MiB (SHA-256 `5d659a98e4fafd1a5fd9ffca8eb0843f72bb21f1e9f73946b605b3cb8a359318`). **[64-step CUPTI trace](../../results/fused-dyn-trace.jsonl)** (B then A, separate from timing):

| Per step (0 + 4,200 MiB) | Routed (`5507d9ef…`) | Fused (`5c94251f…`) | Delta |
|---|---:|---:|---:|
| Kernel launches | 2,079 | **1,605** | −474 (−22.8%) |
| Standalone `quantize_q8_1` | 321 (0.415 ms) | **83 (0.106 ms)** | −238 (−74.1%) |
| Kernel union | 7.280 ms | **6.785 ms** | −0.495 ms (−6.8%) |
| H2D union (15.26 MB) | 0.780 ms | 0.806 ms | +0.026 ms |
| GPU busy union | 8.155 ms | **7.689 ms** | −0.466 ms |
| Pre-router waits | 6.566 ms | **6.385 ms** | −0.181 ms |
| Kernel ∩ H2D overlap | 0 ns | 0 ns | — |

**[Eight short sessions](../../results/fused-dyn-short.jsonl)**, 0 + 4,200 MiB (projected 7,939 MiB), batch/ubatch 256, four 768-token prefixes per server, no prompt reuse. All 32 requests matched prompt and generated IDs by task; every process recorded 81,135,108,096 upload bytes (75.56 GiB).

| Order | Warm tok/s A → B | Warm HTTP s/process | All four HTTP s/process | Warm reads MB | Warm faults | Max swap MiB |
|---|---:|---:|---:|---:|---:|---:|
| ABBA | 89.10 → 92.45 | 27.79 → 27.45 | 39.91 → 39.08 | 1,571 → 1,768 | 9,831 → 10,134 | 735 → 715 |
| BAAB | 90.90 → 93.41 | 26.94 → 26.35 | 36.80 → 36.90 | 1,003 → 1,239 | 10,686 → 14,957 | 729 → 763 |
| Pooled | **89.99 → 92.93** | **27.36 → 26.90** | 38.35 → 37.99 | 1,287 → 1,503 | 10,258 → 12,546 | 735 → 763 |

By task: SQL 89.66 → 89.85, prose 89.66 → 93.08, repeated code 90.65 → 96.06 tok/s. Mean warm prompt evaluation was 1.79 → 2.14 s/process. Compared with the earlier 4,400 MiB HC run (95–405 MB reads, 440 faults), this wave ran under heavier page-cache turnover and swap; fused still won every block.

A cleaner follow-up **[0 + 4,400 MiB ABBA comparison](../../results/hc-vs-fused-4400.jsonl)** (`A = backend-hc` `09695b3f…`, `B = backend-fused` `5c94251f…`, identical 69.78 GiB uploads and matched IDs) raised pooled warm short decode **90.53 → 98.41 committed tok/s (+8.70%)**, cutting warm HTTP **27.15 → 24.80 s**, all-four HTTP **38.91 → 34.51 s**, warm reads **1,022 → 769 MB**, and major faults **14,796 → 9,016** (max swap 734 → 712 MiB). Session `short-1` (`backend-fused`) averaged **99.84 tok/s** and crossed 100 tok/s on individual SQL (**100.45**) and prose (**100.19**) requests.

**[Four 50K repository sessions](../../results/fused-dyn-repo.jsonl)**, 0 + 3,400 MiB (projected 7,921 MiB), `--agent`, batch/ubatch 1,024, eight checkpoints, minimum spacing zero, BAAB. All 28 turns stopped naturally; within each seed, requests, cache/eval/generated counts and reasoning-plus-answer text matched. Sandbox grading after fence extraction passed **11/11** on seed 43 and **9/11** on seed 42 in both arms.

| Seed and order | Coding tok/s A → B | Coding HTTP s | Import prefill s | Seven requests s | Coding reads MB | Max swap MiB |
|---|---:|---:|---:|---:|---:|---:|
| 43 BA | 76.82 → 65.74 | 14.07 → 16.73 | 62.36 → 66.20 | 80.27 → 89.86 | 292 → 1,270 | 759 → 1,246 |
| 42 AB | 71.96 → 76.45 | 19.58 → 18.50 | 61.23 → 62.30 | 84.10 → 84.44 | 415 → 470 | 1,007 → 826 |
| Pooled / mean | 73.97 → 71.44 | 16.83 → 17.62 | 61.79 → 64.25 | 82.19 → 87.15 | 354 → 870 | 1,007 → 1,246 |

Seed 43 `repo-0` (B) hit a 1.27 GB read and 1.25 GiB swap spike during coding, dominating the pooled mean. On the cleaner seed 42 pair (415 vs 470 MB reads), fused improved coding **71.96 → 76.45 tok/s (+6.2%)**. All six [live API checks](../serving.md#live-checks) and an 8,749-token recall check (84.5 tok/s) passed on `server-fused --decode` with automatic `static=0, cache=4,605 MiB`.

### Async MoE upload experiment (`RAM_ASYNC_MOE=1`)

An opt-in host-only path ([`engines/qwen4/src/staging.cpp`](../../engines/qwen4/src/staging.cpp), [`engines/qwen4/src/moe.patch`](../../engines/qwen4/src/moe.patch), [`engines/qwen4/src/dflash.patch`](../../engines/qwen4/src/dflash.patch)) opens a second GGML CUDA backend instance on the same device (getting its own `cudaStreamNonBlocking` copy stream), reorders Qwen's independent `ffn_shexp` branch ahead of routed `MUL_MAT_ID`, uploads `slot_map` ahead of fills, stages missing experts through two event-guarded 4 MiB pinned chunks, and splits the compute graph once around a `copy_done` stream wait. `RAM_ASYNC_MOE=0` (default) leaves behavior unchanged.

- **Correctness:** 512/512 FP32 logit rows matched byte-for-byte (`5d659a98…`) between `RAM_ASYNC_MOE=0` and `1` on both `backend-routed` (`6 + 2,048 MiB`) and `backend-fused` (`0 + 4,000 MiB`). `routes.bin` had identical byte size (785,208 B) and `MCT1` header; byte 49 differs due to host pointer metadata.
- **[CUPTI overlap traces](../../results/async-trace.jsonl)** (64-step window, 256 tokens): first-ever **positive `kernel_h2d_ns > 0`** on every placement, but overlap stayed ~8–10 µs/step because the copy stream waited behind host staging `memcpy` and pinned H2D took longer than direct uploads. On `backend-fused`, reordering `ffn_shexp` broke the combined shared+routed matcher (+236–314 launches/step).

| Trace (`async=0 → 1`) | Launches/step | Kernel ms | H2D ms | Kernel ∩ H2D | GPU busy ms | Window ms |
|---|---:|---:|---:|---:|---:|---:|
| `routed` 10 + 800 | 2,069 → 2,071 | 7.244 → 7.210 | 4.537 → 5.193 | 0 → **661 µs** (~10 µs/step) | 11.870 → 12.482 | 17.232 → 18.647 |
| `routed` 6 + 2,048 | 2,073 → 2,075 | 7.211 → 7.222 | 1.728 → 1.942 | 0 → **499 µs** (~8 µs/step) | 9.030 → 9.248 | 13.820 → **13.182** |
| `fused` 10 + 800 | 1,595 → 1,831 | 6.801 → 7.038 | 4.580 → 5.165 | 0 → **615 µs** (~10 µs/step) | 11.470 → 12.282 | 17.099 → 18.024 |
| `fused` 0 + 4,000 | 1,605 → 1,919 | 6.739 → 7.170 | 0.866 → 0.934 | 0 → **618 µs** (~10 µs/step) | 7.700 → 8.190 | 11.450 → 12.054 |

**[Four uninstrumented ABBA sessions](../../results/async-short.jsonl)** on `backend-routed` at 6 + 2,048 MiB (768 tokens, identical IDs and 142,452,965,376 upload bytes across all four) pooled **78.31 (`async=0`) vs 76.87 (`async=1`) tok/s** (warm HTTP 31.39 vs 31.76 s, warm reads 1,539 vs 1,413 MB). Keep `RAM_ASYNC_MOE=1` experimental. To turn 10 µs/step into real overlap, launch the independent `prefix` **before** host staging `memcpy` and keep the fused shared+routed path intact.

**Wave 2 prefix-before-copy & direct mode (`04fa299`, merged `2bd1f33`).** Host uploads are now deferred until after `prefix` submission, the pinned ring grew to 4 × 4 MiB (16 MiB), and `RAM_ASYNC_DIRECT=1` adds direct pageable async H2D on the copy stream with bank-alias rejection. All **512/512 FP32 logits** matched byte-for-byte across `base`, `pinned16`, and `direct` (`routed` `5507d9ef…`, 6 + 2,048 MiB). **[CUPTI traces](../../results/async2-trace.jsonl)** (64-step window, per step):

| Trace (`routed` `5507d9ef…`) | Mode | H2D ms | Kernel ∩ H2D | GPU busy ms | Pre-router wait ms | Window ms |
|---|---|---:|---:|---:|---:|---:|
| 10 + 800 | `base` | 4.545 | 0 ns | 11.883 | 4.660 | 17.667 |
| 10 + 800 | `pinned16` | 5.203 | 523 µs (8.2 µs/step) | 12.547 | 4.222 | 17.630 |
| 10 + 800 | `direct` | **4.507** | **1,020 µs (15.9 µs/step)** | **11.840** | 4.226 | **16.920** |
| 6 + 2,048 | `base` | 1.773 | 0 ns | 9.114 | 5.326 | 12.977 |
| 6 + 2,048 | `pinned16` | 1.991 | 325 µs (5.1 µs/step) | 9.302 | 4.774 | 13.009 |
| 6 + 2,048 | `direct` | **1.717** | 318 µs (5.0 µs/step) | **9.028** | 4.781 | 13.761 |

`RAM_ASYNC_DIRECT=1` eliminated the +0.66 ms pinned H2D penalty at 10 + 800 and doubled overlap to 15.9 µs/step. In **[four uninstrumented ABBA sessions](../../results/async2-short-10.jsonl)** on `backend-routed` at 10 + 800 MiB (768 tokens, matched IDs and 263.55 GiB uploads), `async=0` pooled **65.21 tok/s** (warm HTTP 36.48 s, warm reads 256 MB, major faults 619, max swap 0 MiB) vs `async=1 direct=1` **65.37 tok/s** (+0.25%, warm HTTP 36.54 s, warm reads 413 MB, major faults 3,430, max swap 731 MiB; repeated code 66.26 → 67.78 tok/s). Keep `RAM_ASYNC_MOE=1` opt-in/experimental.

### Same-plugin HC import diagnostic

To isolate the earlier [2.06 s / 2,208-position HC import gap](#paired-http-results), [`hc_import_diag.py`](../../engines/qwen4/bench/hc_import_diag.py) ran the same diagnostic `backend-hc` binary (`ea5b24e1…`) with `RAM_DISABLE_HC=0` (A) vs `1` (B) and `RAM_HC_STATS=1` in ABBA order on the 50K repository import (`--repo`, `0 + 3,400 MiB`, `--agent`). **[Results](../../results/hc-import-diag.jsonl)**:

| Session (arm) | `RAM_DISABLE_HC` | First 1,184 pos s | Tail s | Total prefill s | Reads GB | Major faults | `RAM_HC_STATS` |
|---|---:|---:|---:|---:|---:|---:|---|
| `hc-0` (A) | 0 | 8.55 | 55.63 | 64.18 | 6.97 | 43,168 | `post=331 up=341 widths=1:672` |
| `hc-1` (B) | 1 | 6.70 | 54.74 | 61.44 | 6.24 | 57,019 | `post=0 up=0 widths=none` |
| `hc-2` (B) | 1 | 8.77 | 54.20 | 62.97 | 9.48 | 46,210 | `post=0 up=0 widths=none` |
| `hc-3` (A) | 0 | 6.09 | 55.50 | 61.59 | 6.56 | 54,846 | `post=331 up=341 widths=1:672` |

Mean first 1,184 positions was **7.32 s (HC on) vs 7.74 s (HC off)** and total prefill **62.88 vs 62.20 s** — within single-arm variance (`hc-0` vs `hc-3` differed by 2.46 s in the first 1,184 positions). `widths=1:672` confirms empirically that `ram_try_hc` only fires at batch width 1 (e.g., cropped layer 39 and 1-token splits), ruling out an HC dispatch regression on 1,024-token prefill.

### Verify the fused plugin

On 21 December 2026 the RTX 3080 direct check matched **1,310,888 FP32 values** byte-for-byte (`5507d9ef…` routed, `5c94251f…` fused, output SHA-256 `c7f0d40d350e4335b637eaa405098aa6668865487f7193dec745412f0f93b6f1`). All seven dispatch signatures below appeared. This used synthetic tensors, including offset and padded views, visible intermediates, separate inputs, differing and skipped IDs, signed zeros and large random values. No model, prompt cache or sampler was involved.

Use an idle GPU. The [graph checker](../../engines/qwen4/bench/archive/fused.cpp) writes FP32 bytes to stdout. `RAM_FUSED_TRACE` reports host dispatch, not replay counts; use CUPTI for actual launches. Look for RMS skips 7/8, routed skips 5 (down only), 20 (reduced), 27/28 (combined) and standalone shared skip 7. Run the paired server checks separately, with the [same settings as routed](#mixed-placement-results).

```bash
set -euo pipefail
mkdir -p build
for p in backend-routed backend-fused server-fused; do nix build ".#$p" --builders '' -o "build/$p"; done
nix develop -c bash -c 'g++ -std=c++20 -O2 -isystem "$LLAMA_SRC/ggml/src" bench/fused.cpp -lggml -lggml-base -o build/fused-check'
A=build/backend-routed/lib/ggml-cuda.so
B=build/backend-fused/lib/ggml-cuda.so
out=$(mktemp -d build/fused-XXXXXX)
build/fused-check "$A" > "$out/ref.bin"
RAM_FUSED_TRACE=1 build/fused-check "$B" 2>"$out/dispatch.log" | cmp "$out/ref.bin" -
grep ram_fused "$out/dispatch.log" | sort | uniq -c

for p in server probe; do nix build ".#$p" --builders '' -o "build/$p"; done
nix build .#trace --builders '' -o build/http-trace
for mode in logits trace short; do
    python3 -B engines/qwen4/bench/backend_pair.py "$mode" "$out/wide" "$A" "$B" --static 6 --cache-mib 2304
done
```

## SM86 routed experts

`nix run .#server-routed -- --decode` adds single-token routed expert fusion to `server-hc`. On the RTX 3080 with six fixed layers and a 2,304 MiB cache it raised warm decode **79.74 → 82.57 committed tok/s (+3.6%)**. With six fixed layers and 1,400 MiB, 50K coding improved **63.98 → 66.18 (+3.4%)**. These are comparisons within each placement. Host memory was below the [automatic dynamic-only threshold](../serving.md#single-agent-decode); the previous 93.75 tok/s result used a different placement.

### What changed

In the dynamic cache, a weight `VIEW` separates the gate and up projections. The [matcher](../../engines/qwen4/kernels/gate.cuh) treats the view as a weight input, checks the shared activation and slot IDs, and submits both projections and SwiGLU to GGML's fused matrix-vector path. This quantizes the activation to Q8_1 once and writes only the SwiGLU output. The matcher checks for single-stream execution, layout, device, source scales, exact graph uses and output overlap. An externally needed projection, for example, keeps its original computation. Fixed experts already have adjacent projections.

The [row kernel](../../engines/qwen4/kernels/routed.cuh) handles both fused gate/up and down projections for the [six IQ formats](../../engines/qwen4/kernels/routed-types.cuh) at the [pinned shapes and strides](../../engines/qwen4/kernels/routed.patch). One warp computes a pair of 2,048-wide rows; a half-warp computes a 512-wide down row. Keep the original dot routines and reduction order, including rounding the second partial before addition. No persistent activation cache or change to routing, precision or sampling.

### Mixed placement results

21 December 2026, NixOS, i5-11400, RTX 3080 10 GB, 16 GB RAM, server `b12977-1579b02`. ISTA IQ3_XXS `97be0ad8caca2bdc547333da095d8551bc8019c2`, lazy Q8_0 PLE `537fac73…`, embedded Jinja `32f281fe…`. One 65,536-position F16 slot, high effort, temperature 1, top-k 20, top-p .95, min-p 0, no speculation. 32/32 routing, adaptive readahead, direct uploads. Serial fresh servers with manual budgets, no OS cache reset. A = HC (`09695b3f…`), B = routed (`5507d9ef…`).

**[Six fixed + 2,304 MiB](../../results/routed-wide-short.jsonl)** and **[ten fixed + 800 MiB](../../results/routed-short.jsonl)**, projected 7,937 and 7,693 MiB, respectively. Batch/ubatch 256; no prompt reuse, expert cache retained. Four 768-token prefixes per server. Exclude the first request and pool `predicted_n − 1` over server decode seconds; HTTP time includes prompt evaluation. All eight adjacent pairs improved. Within each placement, all 32 requests matched prompt and generated IDs by task.

| Fixed + cache MiB | ABBA tok/s A → B | BAAB tok/s A → B | Pooled tok/s A → B | Warm HTTP s/process | All four HTTP s/process |
|---|---:|---:|---:|---:|---:|
| 6 + 2,304 | 79.77 → 82.12 | 79.70 → 83.03 | **79.74 → 82.57** | 30.90 → 29.74 | 45.83 → 43.69 |
| 10 + 800 | 61.85 → 63.34 | 61.04 → 63.65 | **61.44 → 63.49** | 39.39 → 37.97 | 57.40 → 55.95 |

At 6 + 2,304, mean warm reads were 1.52 → 1.56 GB, major faults 11,496 → 10,809, peak sampled warm process swap 819 → 777 MiB. At 10 + 800 they were 1.17 → 0.95 GB, 8,263 → 6,745 faults and 790 → 739 MiB. Expert fills matched across plugins at 114.39 and 263.55 GiB/process respectively. Reads and faults varied; the entire wall-time difference cannot be attributed to GPU kernels.

**Numerical boundary.** [Larger](../../results/routed-wide-logits.jsonl) and [smaller](../../results/routed-logits.jsonl) cache runs each matched all 512 full-vocabulary FP32 logit rows between plugins, and both diagnostics matched the corresponding uninstrumented token prefixes. At 6 + 2,304, the logit file and all four 768-token sequences also matched the earlier [4,400 MiB dynamic-only run](../../results/hc-short.jsonl). At 10 + 800, all three tasks differed from that earlier run. In the probe logs the four-position prefill tail used CPU experts at layers 1, 2, 12, 13 and 26 with the smaller cache, versus no CPU experts at 6 + 2,304. Both plugins submitted identical routes at each placement. Do not interpret the difference between the two table rows as a matched-output speedup.

**[6 + 2,304 trace](../../results/routed-wide-trace.jsonl) and [10 + 800 trace](../../results/routed-trace.jsonl)**, B then A, separate from timing. Same [64-step window](#what-the-scheduler-waited-for); the probe checks one eight-ID read per host-backed layer per step. Each dynamic layer saves three launches. The smaller cache spent more time uploading weights than the larger one.

| Per step | Launches A → B | Q8_1 calls | Kernel union ms | Pre-router waits ms | H2D union ms | H2D MB both |
|---|---:|---:|---:|---:|---:|---:|
| 6 + 2,304 | 2,175 → 2,073 | 355 → 321 | 7.596 → 7.251 | 5.597 → 5.329 | 1.462 → 1.473 | 29.51 |
| 10 + 800 | 2,159 → 2,069 | 351 → 321 | 7.562 → 7.214 | 4.885 → 4.641 | 4.500 → 4.667 | 92.33 |

**[Four repository sessions](../../results/routed-repo.jsonl)**, 6 + 1,400 MiB, projected 7,817 MiB. `--agent`, batch/ubatch 1,024, eight checkpoints, minimum spacing zero. All 28 turns stopped naturally. Within each seed, requests, reconstructed prompt IDs, cache and token counts, reasoning and answer text, and upload bytes matched. The streaming benchmark does not verify generated IDs. After removing fences, the sandbox passed 11/11 cases for seed 43 and 9/11 for seed 42 on both plugins.

| Seed and order | Coding tok/s A → B | Coding HTTP s | Import prefill s | Seven requests s |
|---|---:|---:|---:|---:|
| 43 BA | 63.40 → 66.44 | 16.97 → 16.20 | 57.06 → 57.67 | 77.96 → 77.75 |
| 42 AB | 64.43 → 65.98 | 21.83 → 21.36 | 57.60 → 55.30 | 83.42 → 80.13 |
| Pooled rate / mean times | **63.98 → 66.18** | **19.40 → 18.78** | 57.33 → 56.49 | **80.69 → 78.94** |

Mean coding first output / first content was 708 / 2,293 → 715 / 2,251 ms; mean client p95 / p99 output gaps 29.3 / 36.9 → 28.0 / 35.5 ms. Coding reads averaged 143 → 101 MB and major faults 4,454 → 503. Import reads averaged 7.42 → 7.80 GB, peak sampled process swap 944 → 746 MiB and session fills 90.47 GiB in both arms. The import moved in opposite directions; both plugins include HC.

### Reproduce the routed comparison

The [direct graph check](../../engines/qwen4/bench/archive/routed.cpp) matched 10,223,616 FP32 values byte-for-byte across all six formats, including offset views, adjacent weights, visible gate results, different slot tensors and padded expert strides. The six [live checks](../serving.md#live-checks) passed with `server-routed --decode` on automatic fallback (10 + 1,258 MiB). To repeat with an idle GPU, from the repo root in Bash:

```bash
set -euo pipefail
mkdir -p build
for p in server backend-hc backend-routed server-routed probe; do nix build ".#$p" --builders '' -o "build/$p"; done
nix build .#trace --builders '' -o build/http-trace
nix develop -c g++ -std=c++20 -O2 bench/routed.cpp -lggml -lggml-base -o build/routed-check
A=build/backend-hc/lib/ggml-cuda.so
B=build/backend-routed/lib/ggml-cuda.so
out=$(mktemp -d build/routed-XXXXXX)
build/routed-check "$A" > "$out/ref.bin"
build/routed-check "$B" | cmp "$out/ref.bin" -
pair() {
    python3 -B engines/qwen4/bench/backend_pair.py "$1" "$out/$2" "$A" "$B" --static "$3" --cache-mib "$4" "${@:5}"
}
for mode in logits trace short; do pair "$mode" base 10 800; done
pair repo base 6 1400
for mode in logits short trace; do pair "$mode" wide 6 2304; done
# Start a matching server on port 18080 in another terminal after timing.
pair repo base 6 1400 --audit --token-root http://127.0.0.1:18080
```

Use the [same sandbox grading snippet](#reproduce-the-hc-comparison) with this `out`. Recorded directories were `build/routed` (base) and `build/routed-wide` (wide); live checks and repository reconstruction ran between them. `--audit` alone checks saved sessions offline.

## SM86 hyper-connections

For sustained generation on the RTX 3080, try `nix run .#server-hc -- --decode`. This combines the [IQ3_S expert optimization](#sm86-expert-rows) with two single-token CUDA fusions. Against `server-iq3` it improved warm short decode **90.49 → 93.75 committed tok/s (+3.6%)**. After a 50K import, coding improved **75.36 → 77.28 (+2.5%)** but the whole session took **2.24 s longer** on average. For import-heavy work keep `--agent` alone on the ordinary server.

### Where the time went

The [HTTP traces](../../results/hc-trace.jsonl) now group each of the 32 most expensive kernels by grid and block dimensions. Same [64-step window](#what-the-scheduler-waited-for), HC first. With IQ3_S alone the 248,320-row Q6_K output head took 584 µs/step (417,177,600 weight bytes, about 714 effective GB/s). This is close to the [693 GB/s read benchmark](benchmarks.md), a different workload, not a measured DRAM counter or a hard limit. The other nine Q6_K calls took 120 µs together. Q5_K's 20, 3 and 14 calls at 2,048, 8,192 and 12,288 rows took 227, 54 and 367 µs respectively. The better opening was repeated small operations.

Each of 40 layers has two hyper-connection blocks. The [fusion matcher](../../engines/qwen4/kernels/fusion.patch) and [kernels](../../engines/qwen4/kernels/hc.cuh) target two graph sequences:

- Scale all 260 FP32 values by ¼, retaining the four injection weights. Apply SiLU and quantize the first 256 in the same launch. A second kernel uses GGML's Q8_0 dot and XOR reduction, one warp per output row. Only the scale and codes of the private Q8_1 buffer are consumed.
- Compute `2 × sigmoid(inject)` and combine each of four residual streams with the block output in one launch. The pinned backend's existing fusion expects a scale immediately before sigmoid; here scaling already happened before the split.

The matcher checks the graph edges and intermediate uses, shapes, types, scale parameters, memory layout and concurrency. Other cases use the pinned backend. The scale remains an output of the first sequence so later users of the injection weights still see it.

| Instrumented, per decode step | IQ3_S | IQ3_S + HC |
|---|---:|---:|
| Kernel launches | 2,519 | 2,199 |
| Standalone Q8_1 quantizations | 441 | 361 |
| All kernels, union | 8.054 ms | 7.625 ms |
| Pre-router waits | 7.055 ms | 6.673 ms |
| H2D copies, union | 0.693 ms | 0.677 ms |

The new prepare, up and post kernels each ran 80 times per step, totaling 92, 378 and 101 µs respectively. Kernel and H2D overlap was zero. Rates below are from separate runs without either probe.

### Paired HTTP results

20 December 2026, NixOS, i5-11400, RTX 3080 10 GB, 16 GB RAM. Server `b12977-1579b02`, ISTA IQ3_XXS `97be0ad8caca2bdc547333da095d8551bc8019c2`, lazy Q8_0 PLE `537fac73…`, embedded Jinja `32f281fe…`. One 65,536-position F16 slot, high effort, temperature 1, top-k 20, top-p .95, min-p 0, no speculation. Zero static layers, 32/32 routing, adaptive readahead, direct uploads. Serial fresh servers, 9,436 MiB GPU free at planning, no OS cache reset. A = `backend-iq3` (`c4e174b3…`), B = `backend-hc` (`09695b3f…`). Compare within this round; the earlier IQ3_S runs had different reads and available memory.

**[Eight short sessions](../../results/hc-short.jsonl)**, manual 4,400 MiB cache, 8,138 MiB projected, batch/ubatch 256. [Same counting rules](#short-prompts): exclude the first request, pool `predicted_n − 1` over server decode seconds. No prompt reuse. The expert cache persisted between requests. All 32 capped requests matched prompt and generated IDs by task; these are 768-token reasoning prefixes. Each session filled 69.78 GiB.

| Order | Warm tok/s A → B | Warm HTTP s/process | Warm reads MB/process |
|---|---:|---:|---:|
| ABBA | 89.37 → 92.22 | 26.86 → 26.06 | 356 → 405 |
| BAAB | 91.64 → 95.33 | 26.16 → 25.24 | 74 → 95 |
| Pooled | **90.49 → 93.75** | **26.51 → 25.65** | 215 → 250 |

SQL, prose and repeated code improved 89.13 → 93.06, 90.71 → 94.50 and 91.67 → 93.69 tok/s. Mean HTTP time including the first request was 35.93 → 34.44 s. Warm prompt evaluation averaged 1.08 → 1.10 s/process, major faults 506 → 440 and maximum sampled warm swap 628 → 267 MiB.

**[50K repository](../../results/hc-repo.jsonl) and [reverse order](../../results/hc-repo-reverse.jsonl)**, `--agent`, 1,024 batch/ubatch, eight checkpoints with zero minimum spacing, manual 3,600 MiB dynamic cache, 8,120 MiB projected. Seed 43 then 42 in each block. All 56 turns stopped naturally. Within each seed, requests, reconstructed prompt IDs, cache and evaluation counts, generated counts, reasoning and answer text, and fill bytes matched. This does not establish generated-ID equality at 50K. All eight coding answers were fenced; sandbox checks after extraction passed 11/11 for seed 43 and 9/11 for seed 42 with both plugins.

| Order | Coding tok/s A → B | Coding HTTP s | Import prefill s | Seven requests s |
|---|---:|---:|---:|---:|
| BAAB | 75.57 → 77.16 | 16.46 → 16.20 | 58.08 → 60.32 | 78.13 → 80.55 |
| ABBA | 75.16 → 77.40 | 16.56 → 16.09 | 56.65 → 59.59 | 77.09 → 79.14 |
| Pooled | **75.36 → 77.28** | **16.51 → 16.15** | 57.37 → 59.95 | 77.61 → 79.85 |

Coding decode improved in all four pairs. Mean first output / first content was 640 / 2,064 → 675 / 2,063 ms; mean client p95 / p99 output gaps 25.0 / 29.6 → 24.4 / 29.2 ms. Mean coding reads 262 → 295 MB, major faults 2,393 → 2,179, peak sampled session swap 998 → 1,052 MiB and mean session fills 51.35 GiB in both arms. Import reads averaged 3.14 → 3.30 GB. Prefill was slower in three of four pairs. These single-token kernels do not target bulk prefill; the reason for the import difference is unresolved.

**Import follow-up.** In the eight saved server logs, the first common progress marker was 2,208 positions. The `task 0 | prompt processing` times in seconds were 5.54, 4.15, 4.72, 4.11 for IQ3_S and 4.47, 8.29, 9.95, 4.06 for HC (chronological within each arm). Mean elapsed time to that point was 4.63 → 6.69 s, leaving 52.74 → 53.26 s to finish prefill. About 80% of the mean gap had appeared by the first 4.4% of positions. Import-wide major faults averaged 29,478 → 167,084. Those counts do not localize the faults or establish causation.

### Reproduce the HC comparison

The [direct graph test](../../engines/qwen4/bench/archive/hc.cpp) matched 3,212,288 FP32 values byte-for-byte across the regular path, a nonzero view offset and externally visible intermediates. It includes zero, negative zero, random and large inputs. [Full vocabulary logits](../../results/hc-logits.jsonl) matched before sampling on all 512 rows. Both diagnostic workloads matched the uninstrumented ID prefixes. The six [live API checks](../serving.md#live-checks) passed on `server-hc --decode` with an automatic 4,764 MiB cache.

Run in Bash with the GPU idle. The [pair driver](../../engines/qwen4/bench/backend_pair.py) checks plugin hashes, budgets, instrumentation, identical fills and the underlying decode or agent reports. It prints JSONL on stdout. `--audit` rechecks existing runs without timing. Use separate output directories for reversed repository pairs.

```bash
set -euo pipefail
mkdir -p build
for p in server backend-iq3 backend-hc probe; do nix build ".#$p" --builders '' -o "build/$p"; done
nix build .#trace --builders '' -o build/http-trace
nix develop -c bash -c 'g++ -std=c++20 -O2 -isystem "$LLAMA_SRC/ggml/src" bench/hc.cpp -lggml -lggml-base -o build/hc-check'
A=build/backend-iq3/lib/ggml-cuda.so
B=build/backend-hc/lib/ggml-cuda.so
out=$(mktemp -d build/hc-XXXXXX)
build/hc-check "$A" > "$out/ref.bin"
build/hc-check "$B" | cmp "$out/ref.bin" -
for mode in logits trace short repo; do
    python3 -B engines/qwen4/bench/backend_pair.py "$mode" "$out" "$A" "$B" > "$out/$mode.jsonl"
done
python3 -B engines/qwen4/bench/backend_pair.py repo "$out/reverse" "$B" "$A" > "$out/reverse.jsonl"
# Start a matching server on port 18080 in another terminal after timing.
audit=(--audit --token-root http://127.0.0.1:18080)
python3 -B engines/qwen4/bench/backend_pair.py repo "$out" "$A" "$B" "${audit[@]}"
python3 -B engines/qwen4/bench/backend_pair.py repo "$out/reverse" "$B" "$A" "${audit[@]}"
nix develop -c python3 -B - "$out" <<'PY'
import json, sys
from pathlib import Path
from bench.check_turns import grade, CASES, HOLDOUT
for p in sorted(Path(sys.argv[1]).rglob("repo-*/code.json")):
    print(p, grade(json.loads(p.read_bytes())["response"]["content"], CASES + HOLDOUT))
PY
```

Recorded directories were `build/hc` and `build/hc-reverse`. The live API and first reconstruction checks ran between repository blocks.

## SM86 expert rows

An opt-in CUDA plugin improves warm generation **82.99 → 87.96 committed tok/s** at the same 4,400 MiB expert budget on the RTX 3080. For the [50K coding workload](agent.md#short-turns-and-sustained-code) at 3,600 MiB it improved **70.87 → 74.07**. Keep the stock plugin for control runs. To try it with automatic placement:

```bash
nix run .#server-iq3 -- --decode
```

`server-iq3` runs the same server as `server` with a different default CUDA plugin. An explicit `GGML_BACKEND_PATH` overrides either default. The measurements below use that override to select and verify each build.

The **IQ3_XXS** model contains several weight formats. The [patch](../../engines/qwen4/kernels/mmvq.patch) selects a [specialized IQ3_S kernel](../../engines/qwen4/kernels/iq3.cuh) for unfused single-token, eight-expert projections at two shapes. It uses the same GGML dot products, weights, Q8_1 activations and expert IDs. At K=512 only 16 of 128 original threads had work: each half-warp now handles one row. At K=2048 a warp handles one row, adding the same two rounded contributions per lane before the original XOR reduction. `__fadd_rn` prevents contracting the second contribution into the add. No slot-map or scheduler waits were removed.

### What the scheduler waited for

[Two CUPTI diagnostics](../../results/warp-trace.jsonl), optimized first, 4,400 MiB, four 256-token prompts. The [HTTP trace](../../engines/qwen4/bench/http_trace.hpp) enables activity recording after sample 944, and measures the last 64 decode steps of the repeated code request (samples 961–1024). It timestamps `ggml_backend_synchronize` using CUPTI's clock and pairs the last sync on the same backend with each eight-ID read. All 2,560 32-byte device-to-host transfers used one CUDA context and stream. Within those waits, intersect the union of recorded work on that stream with the host intervals. The stats below are per step; uncovered time includes anything not captured by these kernel and copy records.

| Instrumented interval | Stock | Specialized |
|---|---:|---:|
| Scheduler waits before router copies | 7.770 ms | 7.124 ms |
| In those waits: kernels on the router stream | 7.371 ms | 6.751 ms |
| In those waits: uncovered | 0.388 ms | 0.362 ms |
| IQ3_S, 66 calls, summed kernel duration | 1.260 ms | **0.608 ms** |
| All kernels, union | 8.730 ms | 8.079 ms |
| Host-to-device copies, union | 0.665 ms | 0.684 ms |

About 95% of the wait coincided with kernel execution. The 36 wide and 30 narrow calls took 345 and 263 µs per step respectively. No kernel/H2D overlap was observed. Tracing changes wall time. The next two largest kernel specializations were Q6_K and Q5_K, 706 and 648 µs per step, followed by 441 Q8_1 quantization calls totaling 560 µs.

The GGUF directories list ten Q6_K tensors: the output head (2,048 × 248,320, 417,177,600 bytes) and nine 4,096 × 2,048 projections. Q5_K has 20 projections at 4,096 × 2,048, 14 at 2,048 × 12,288 and three at 2,048 × 8,192. These counts match the 10 and 37 calls per step. The trace groups by kernel name, so it does not isolate the head's duration.

### Uninstrumented measurements

20 December 2026, i5-11400, RTX 3080 10 GB, 16 GB RAM, NixOS. ISTA IQ3_XXS `97be0ad8caca2bdc547333da095d8551bc8019c2`, lazy Q8_0 PLE `537fac73…`, embedded Jinja `32f281fe…`, `b12977-1579b02`. One 65,536 F16 slot, high effort, temperature 1, top-k 20, top-p .95, min-p 0, no speculation. Demand paging, adaptive readahead, direct uploads, 32/32 routing, zero static layers. Fresh processes, 9,208 MiB free on GPU at planning, no deliberate OS cache reset. Pin the cache within each pair. The harness checks the explicit plugin mapping in `/proc` and records its SHA-256 (stock `3a91226b…`, specialized `c4e174b3…`).

**[Eight short sessions](../../results/warp-short.jsonl)** with the [same tasks and counting rules](#short-prompts), 256 batch/ubatch, projected 8,138 MiB. All 32 capped requests matched rendered and generated IDs by task. Each process recorded identical 69.78 GiB fills. Warm rates improved on SQL (81.71 → 86.78), prose (82.87 → 87.90) and repeated code (84.43 → 89.25). These are reasoning prefixes.

| Order (A stock, B specialized) | Warm tok/s A → B | Warm HTTP s per process | Warm reads MB |
|---|---:|---:|---:|
| ABBA | 81.92 → 90.07 | 29.57 → 26.67 | 737 → 292 |
| BAAB | 84.09 → 85.95 | 28.83 → 28.39 | 638 → 550 |
| Pooled | **82.99 → 87.96** | **29.20 → 27.53** | 687 → 421 |

Warm prompt evaluation summed to 1.47 → 1.36 s per process, major faults averaged 5,214 → 1,785, maximum sampled warm swap was 725 MiB in both. Mean wall time including the first request was 39.42 → 37.86 s overall but **38.90 → 39.51 s** in BAAB. Reads and faults varied substantially. The pooled 6.0% gain is an observation, not a guaranteed kernel-only speedup.

**[Four repository sessions](../../results/warp-repo.jsonl)** used `--agent` (1,024 batch/ubatch, eight checkpoints, minimum step zero), projected 8,120 MiB. Seed 43 ran B then A, seed 42 A then B. Matched within each seed: requests, reconstructed prompt IDs, cache and evaluation counts, generated counts, reasoning plus answer text and fill bytes. All 28 turns stopped naturally. The coding answers were fenced in all four runs; sandbox scores after extraction were 11/11 for seed 43 and 9/11 for seed 42. This checks answers, not generated IDs at 50K.

| Coding metric, stock → specialized | Seed 43 (1,031 tokens) | Seed 42 (1,362 tokens) |
|---|---:|---:|
| Committed tok/s | 71.00 → 73.31 | 70.78 → 74.66 |
| Coding HTTP s | 15.15 → 14.73 | 19.88 → 18.88 |
| First output / first content ms | 644 / 1,859 → 680 / 1,807 | 649 / 2,478 → 649 / 2,360 |
| Client output gap p95 / p99 ms | 26.7 / 31.5 → 25.8 / 30.5 | 26.6 / 31.6 → 25.3 / 29.6 |
| Reads MB / major faults | 236 / 740 → 282 / 1,066 | 385 / 1,014 → 261 / 641 |

Mean import prefill 59.49 → 59.16 s, coding wall 17.52 → 16.81 s, all seven requests 80.87 → 80.09 s. Maximum sampled swap 981 → 995 MiB; mean fills 51.35 GiB in both arms. Stream gaps are client observations. The six live checks also passed with the new plugin and automatic `--decode` (4,536 MiB).

### Reproduce the kernel checks

Use Bash on the measurement host with the server stopped. The [synthetic projection test](../../engines/qwen4/bench/archive/iq3_rows.cpp) covers random scale/sign/grid data, zero and nonzero activations, changing expert IDs, both shapes and one or eight activation channels. All 1,310,720 FP32 results matched byte-for-byte. Separately, skipped slots produced zeros and the other outputs matched. The [logit comparison](../../results/warp-logits.jsonl) matched all 512 full vocabulary rows before sampling across four 128-token requests per plugin. The logit and trace sessions also matched the corresponding ID prefixes of the uninstrumented runs.

```bash
mkdir -p build
nix build .#server --builders '' -o build/server
nix build .#backend --builders '' -o build/backend
nix build .#backend-iq3 --builders '' -o build/backend-iq3
nix build .#probe --builders '' -o build/probe
nix build .#trace --builders '' -o build/http-trace
nix develop -c bash -c 'g++ -std=c++20 -O2 -isystem "$LLAMA_SRC/ggml/src" bench/iq3_rows.cpp -lggml -lggml-base -o build/iq3-rows'
out=$(mktemp -d build/warp-XXXXXX)
A=$PWD/build/backend/lib/ggml-cuda.so
B=$PWD/build/backend-iq3/lib/ggml-cuda.so
build/iq3-rows "$A" > "$out/ref.bin"
build/iq3-rows "$B" | cmp "$out/ref.bin" -
build/iq3-rows "$B" --skip > "$out/skip.bin"
short() {
    GGML_BACKEND_PATH="$1" python3 -B engines/qwen4/bench/serve_decode.py --tokens "$2" \
        "$out/rows-$3" --n-cpu-moe 40 --moe-cache-mib 4400
}
plugins=("$A" "$B")
for i in 0 1; do
    LD_PRELOAD="$PWD/build/probe/lib/probe.so" RAM_PROBE_LOGITS="$out/rows-logits-$i/logits.bin" \
        short "${plugins[i]}" 128 logits-$i
done
python3 -B engines/qwen4/bench/decode_report.py "$out"/rows-logits-{0,1}
for i in 0 1; do
    LD_PRELOAD="$PWD/build/http-trace/lib/trace.so" short "${plugins[1-i]}" 256 trace-$i
done
python3 -B engines/qwen4/bench/decode_report.py "$out"/rows-trace-{0,1}
order=(0 1 1 0 1 0 0 1)
for i in {0..7}; do short "${plugins[order[i]]}" 768 short-$i; done
python3 -B engines/qwen4/bench/decode_report.py "$out"/rows-short-{0..7}
seed=(43 43 42 42)
for i in {0..3}; do
    GGML_BACKEND_PATH="${plugins[1-order[i]]}" python3 -B engines/qwen4/bench/serve_agent.py --repo-code \
        --seed "${seed[i]}" "$out/rows-repo-$i" --agent --n-cpu-moe 40 --moe-cache-mib 3600
done
# Start a matching server on port 18080 after timing. Grade as below, replacing one-repo with rows-repo and 6 with 4.
python3 -B bench/agent_report.py --detailed --token-root http://127.0.0.1:18080 "$out"/rows-repo-{0..3}
```

The recorded runs used `build/rows-*` directly; the second short block ran after the repository tests. Use separate reporter invocations for each output cap. For the diagnostic build only, `RAM_CUPTI_API=1` also collects intrusive runtime traces.

## Short prompts

[12 hardware sessions](../../results/serve-decode.jsonl), 20 December 2026. i5-11400, RTX 3080 10 GB, 16 GB RAM, NixOS. ISTA IQ3_XXS `97be0ad8caca2bdc547333da095d8551bc8019c2`, Q8_0 PLE `537fac73…`, embedded Jinja `32f281fe…`, server `b12977-1579b02`. One persistent 65,536-position F16 slot, batch/ubatch 256, four checkpoints, minimum step 8,192. High reasoning, temperature 1, top-k 20, top-p .95, min-p 0, no speculation. Demand paging, direct uploads, adaptive readahead, default 32/32 routing. Serial runs, fresh processes, no deliberate OS page-cache reset or priming. All plans saw 9,276 MiB free on the GPU.

Each process served code (seed 42), SQL (223), prose (101) and the same code again. Native `/completion` received rendered IDs with `cache_prompt=false`. The expert cache persisted. All **48** requests reached the 768-token cap. Prompt and generated IDs matched by task across all placements, including both code requests. These are reasoning prefixes, not completed answers or a quality evaluation.

Warm rates pool SQL, prose and repeated code across two processes per placement: `1000 × sum(predicted_n − 1) / sum(predicted_ms)`. The first token comes from prefill. Wall time is the mean sum of those three HTTP requests, including prompt evaluation. Uploads are the shutdown counter for expert-cache fills over the **whole process**, including warm-up and first code, not total PCIe traffic.

| Pair (baseline → dynamic only) | Static layers | Cache MiB | Projected MiB | Warm tok/s | Wall s | Upload GiB |
|---|---:|---:|---:|---:|---:|---:|
| Default → `--decode` | 10 → 0 | 1,449 → 4,605 | 8,344 → 8,345 | **70.40 → 82.79** | 34.15 → 29.19 | 153.0 → 64.5 |
| Same, `--fit-target 1700` | 6 → 0 | 1,909 → 3,801 | 7,539 → 7,539 | 69.83 → 80.21 | 35.42 → 29.93 | 144.5 → 89.5 |
| Manual 4,400 MiB expert budget | 10 → 0 | 1,244 → 4,400 | 8,134 → 8,138 | 66.62 → 84.16 | 36.10 → 28.75 | 179.2 → 69.8 |

At the default reserve the first code request ran at 69.4 and 70.3 tok/s versus 73.8 and 82.6 with `--decode`. The warm requests averaged 672 versus 717 MB of process reads per session. The maximum sampled process swap after a warm turn rose from 499 to 744 MiB. `MemAvailable` at readiness was 13,174–13,493 MiB. The drop in GPU uploads need not imply fewer storage reads. The [memory guard](../serving.md#single-agent-decode) is conservative; the 1,700 MiB GPU reserve test did not constrain host RAM. A 10 GiB `MemoryMax` scope and a 2,300 MiB GPU reserve each triggered the expected fallback in separate `--plan` checks.

## Repository and tool calls

[Six seven-turn sessions](../../results/agent-decode.jsonl) used the [50K repository workload](agent.md#short-turns-and-sustained-code), same model and sampling, `--agent` (1,024 batch/ubatch, eight checkpoints, zero minimum step). The first four compare six static layers + 1,908 MiB with zero + 3,800 MiB at 8,324 MiB projected. Seed 42 ran static first, then seed 43 ran dynamic first. Final coding turns reused 50,464 or 50,488 positions and evaluated another 275.

| Metric | Six static | Dynamic only |
|---|---:|---:|
| Mean first prefill, 49,957 positions | 53.43 s | 61.24 s |
| Pooled coding decode | 67.16 tok/s | **71.50 tok/s** |
| Mean coding request | 18.45 s | 17.39 s |
| Coding p95 output-event gaps, seeds 42 / 43 | 27.4 / 28.0 ms | 26.1 / 26.7 ms |
| Coding process reads, seeds 42 / 43 | 74 / 72 MB | 429 / 262 MB |
| Mean sum of seven request times | **75.04 s** | 82.99 s |

The last two runs repeated seed 43 with the automatic profiles. `--agent --decode` selected zero + 3,820 MiB and reached 71.19 tok/s; `--agent` selected six + 1,928 MiB and reached 67.30. The seven requests took 77.95 versus 74.84 s. The stream gaps are client observations; only server decode timings enter throughput.

All 42 responses stopped naturally. Within each seed we matched request hashes, reconstructed prompt IDs, generated counts and reasoning-plus-answer text, not logits or generated IDs. Seed 42 generated 1,362 tokens on the coding turn and passed 9/11 sandbox cases after fence extraction. Seed 43 generated 1,031 and passed 11/11. Both used fences against instructions.

### When answers differ

A separate fresh Chat Completions request with the `read_file` tool available, `[repo_session.user(repo_session.CODE)]` and seed 42 took different paths. The default 10 + 1,449 and dynamic 0 + 4,605 runs stopped naturally after 3,598 and 1,642 tokens. The first returned malformed Python (0/11); the second passed 11/11. This single divergence establishes neither a speedup nor a quality advantage. Also excluded: a manual pilot with ten static layers and just 644 MiB of cache diverged on all three short tasks.

In diagnostic reruns (`-lv 5`, `LLAMA_MOE_CACHE_TRACE`), chat split the 433 positions into **160 + 17 + 252 + 4**. The 17-position batch used the cache lookup path in 19 layers with ten static versus 33 with zero. The pinned cache requires enough compatible slots for up to `min(17 × 8, 256)` experts per layer. The first generated ID already differed. Replaying the rendered IDs through `/completion` without the user-message checkpoint instead split **177 + 252 + 4** and matched the first 64 sampled and 64 greedy IDs across placements. With [experimental 16/8 thresholds](agent.md#short-turns-and-sustained-code), the original chat split gave identical 96-token capped response text and all 95 logged decode IDs. This isolates a sensitive batch boundary; it does not prove general equivalence.

### Tool prompt probe

To reproduce the divergence, pin the two observed placements. Run after building `build/server`, with the GPU and port 18087 free. First [check both plans](../roadmap.md#resume-here). Wait for sufficient headroom if `--decode` falls back or the projected budgets cannot fit the pinned caches below. Each diagnostic starts a fresh server. The [launcher](../../engines/qwen4/serve) takes `--n-cpu-moe` as the **host-backed** layer count, so 30 means ten static GPU layers. Manual placement replaces `--decode` here.

```bash
python3 -B - <<'PY'
import json, os, re, tempfile
from pathlib import Path
from types import SimpleNamespace
from bench.serve_agent import TOOL, repo_session, server
from tools.prime_slots import call

out = Path(tempfile.mkdtemp(prefix="split-", dir="build"))
print(out)
body = dict(model="qwen4", messages=[repo_session.user(repo_session.CODE)],
            tools=[TOOL], seed=42, max_tokens=96, reasoning_effort="high",
            temperature=1, top_p=.95, top_k=20, min_p=0, stream=False)
for offload, lookup in [(32, 32), (16, 8)]:
    os.environ.update(GGML_OP_OFFLOAD_MIN_BATCH=str(offload), RAM_CACHE_MAX_BATCH=str(lookup))
    for host, cache in [(30, 1449), (40, 4605)]:
        path = out / f"{offload}-{lookup}-host{host}"
        args = SimpleNamespace(out=path, server="build/server/bin/ram-server", port=18087,
                               options=["--n-cpu-moe", str(host), "--moe-cache-mib", str(cache), "-lv", "5"])
        with server(args):
            reply = call("http://127.0.0.1:18087", "/v1/chat/completions", body)
            (path / "response.json").write_text(json.dumps(reply))
        log = (path / "server.log").read_text()
        starts = re.findall(r"cached n_tokens = (\d+),", log)
        ids = re.findall(r"slot decode token, id=(\d+)", log)
        print(path.name, reply["usage"], starts[:4], ids[:1])
PY
```

The original debug logs show 433 prompt tokens, starts `0, 160, 177, 429` and first IDs **1596 vs 9764** at 32/32, **9764 vs 9764** at 16/8. Compare the full logged sequences and `choices` in the saved responses as well. For per-layer traces set `os.environ["LLAMA_MOE_CACHE_TRACE"] = str((path / "routes.bin").resolve())` before `with server(args)`. Keep verbose logs and traces out of timed runs.

### Prefill width sweep

[`prefill_sweep.py`](../../engines/qwen4/bench/archive/prefill_sweep.py) starts one fresh server per pinned placement and sends the original tool prompt first, then synthetic variants with a different user-message tail. It requests one sample per chat, seed 42, no prompt reuse; expert cache and OS pages persist. The [probe](../../engines/qwen4/bench/http_probe.cpp) records input IDs and positions from `llama_process`, the backend and weight source of each submitted MoE down projection, and the full 248,320 FP32 logits **before** `common_sampler_sample`. Use only on these local fixtures: raw logs include token IDs. The probe targets the pinned ABI and is separate from the serving binary.

```bash
nix build .#probe --builders '' -o build/probe
out=$(mktemp -d build/widths-XXXXXX)
python3 -B bench/prefill_sweep.py "$out/32-32"
python3 -B bench/prefill_sweep.py "$out/16-8" --offload 16 --lookup 8
python3 -B bench/prefill_sweep.py "$out/5-32" --offload 5
# Offline: repeat for each output directory.
python3 -B bench/prefill_sweep.py --audit "$out/32-32"
```

The audit requires the exact rendered prompt and **160 + width + 252 + 4** positions in both runs. The two bulk batches schedule GPU projections for layers 0–38; the final four positions use lookup on all host-backed layers and ordinary GPU projections on the static suffix. In each middle batch's route string, character `i` is layer `i`: `L` = GPU cache bank, `G` = other GPU projection (including bulk copies), `C` = CPU. These are scheduled nodes, not hits or kernel counts. In batches without output positions the final FFN has no output rows; layer 39 still appears in the graph (`C` on dynamic-only, `G` on static). Logit equality is byte-for-byte; `max_abs` is the largest absolute logit difference across the vocabulary. Compare placements **within** a width, never two different prompts as if they were the same history.

**Results, 20 December.** [96 paired comparisons](../../results/prefill-widths.jsonl), same hardware, revision, PLE, template, context and sampling as [the short runs](#short-prompts). Ten static + 1,449 MiB vs zero + 4,605 MiB. The original four 96-token chat probes also reproduced the split and first IDs above. The 16/8 pair matched all 95 logged decode IDs and response choices. The one-token sweep reveals differences that this control missed:

| CUDA minimum / lookup maximum | Widths with unequal logits | Unequal first IDs | Original width 17: max absolute difference |
|---|---|---:|---:|
| 32 / 32 | 6–31 | 12/32 | 1.827 |
| 16 / 8 | 6–15 | 4/32 | 0 |
| **5 / 32** | **none** | **0/32** | **0** |

At width 6 the smaller cache first lost lookup eligibility on layers 1, 2, 12, 13 and 26. Those projections ran on CPU; the larger cache still ran them on GPU. The largest logit difference was 3.256. At width 17 both placements had CPU projections but on different layers. Lowering the CUDA threshold to 5 covered the entire observed gap without disabling lookups. All 32 matched across placements despite different lookup counts. This locates the first sensitive **width**, not a first differing intermediate tensor.

The candidate does **not** preserve the old dynamic-only logits at widths 13–31. At 17, both 5/32 rows match both 16/8 rows; the 32/32 dynamic-only sample also happens to be 9764, but its logits differ. The top logit was for token 760 in all six runs, so a first-token greedy check would miss the issue. The threshold affects other eligible operations too. These results apply to the tested prompts, checkpoints and cache sizes, not all plans or seeds. Raw directories: `build/sweep-{32-32,16-8,5-32}` in file order.

### Early offload control

**Use 5/32 experimentally for small chat prefills, not as a sustained decode optimization.** Changing `GGML_OP_OFFLOAD_MIN_BATCH` to 5 with the stock lookup limit reduced latency where the smaller cache would have forced CPU work. It also changed some first-token distributions (see above). Keep the default for reference comparisons.

**[Eight uninstrumented chat sessions](../../results/prefill-latency.jsonl)** repeated the sweep, running ten static then dynamic-only at each threshold in order 32, 5, 5, 32. All 256 rendered ID arrays and returned `choices` matched their respective diagnostic runs. Each process served the original 433-position request first, then the other 31 widths without KV reuse. No OS cache reset. Mean server prompt evaluation in ms for the warm variants:

| Middle width | Ten static: 32 → 5 | Dynamic only: 32 → 5 |
|---|---:|---:|
| 1–5 | 841 → 816 | 896 → 924 |
| 6–12 | 852 → 818 | 875 → 887 |
| 13–31 except 17 | **968 → 899** | **918 → 870** |
| All warm, including 32 | 920 → 868 | 902 → 882 |

At widths 13–31 both placements had CPU fallback at 32/32. Both improved in both orders: the per-process means were 975, 898, 899, 961 ms with ten static and 908, 871, 869, 927 ms with zero. Mean HTTP wall time for that subset was 970 → 900 and 919 → 872 ms respectively. Reads varied (1.29 → 0.66 and 1.37 → 2.60 MB/request); the first static control also swapped. The first request ranged from 1.26 to 3.22 s. These are one-token requests with a synthetic tail, not decode rates or complete answers.

**[Four matched-ID sessions](../../results/serve-early.jsonl)** (zero static, 4,605 MiB, same short setup as above). All 16 capped requests matched IDs by task. **[Four 50K sessions](../../results/agent-early.jsonl)** used `--agent`, zero static, 3,800 MiB. Within each seed the seven requests, rendered IDs, cached and generated counts and reasoning-plus-answer text matched. All 28 replies stopped naturally. Seed 43 passed 11/11 sandbox cases; seed 42 passed 9/11 in both arms, all after fence extraction. The six live API checks also passed with automatic `--decode` at 5/32 (0 + 4,700 MiB).

| Metric | 32/32 | 5/32 |
|---|---:|---:|
| Warm pooled committed tok/s | 84.62 | 83.77 |
| Warm HTTP sum / prompt evaluation sum, s per process | 28.35 / 1.15 | 28.79 / 1.31 |
| Warm reads MB / major faults per process | 282 / 3,854 | 489 / 1,083 |
| Max sampled warm swap MiB / whole-process fills GiB | 568 / 64.48 | 474 / 64.48 |
| 50K first prefill / seven requests, mean s | 58.07 / 79.64 | 58.36 / 79.81 |
| Coding pooled committed tok/s / mean request s | 72.15 / 17.21 | 72.33 / 17.19 |
| Coding first output / first visible content ms, seeds 43; 42 | 631 / 1,819; 639 / 2,400 | 673 / 1,868; 645 / 2,419 |
| Coding p95 / p99 event gaps ms, seeds 43; 42 | 26.2 / 30.6; 26.2 / 30.9 | 26.5 / 30.6; 26.1 / 30.4 |
| Coding reads MB / major faults, seeds 43; 42 | 243 / 712; 317 / 1,174 | 281 / 957; 298 / 991 |
| 50K max sampled swap MiB / mean process fills GiB | 976 / 47.66 | 1,055 / 47.66 |

The 33-position follow-up changed in opposite directions by seed (469 → 434 and 587 → 633 ms to first output). Neither suite establishes an end-to-end speedup. Only the sweep tests placement consistency across all 32 widths. The timing suites used the same model, PLE, template, sampling, paging and cache policies as the corresponding placement tests, with 9,371 MiB free at planning. Raw sessions are `build/{latency,early,early-repo}-{0..3}`.

To compare 32/32 and 5/32 without instrumentation, keep all 40 layers host-backed and pin the cache separately for the short and 50K profiles. Use the [same prerequisites and sandbox grading](#reproduce) as the placement comparison. In Bash:

```bash
out=$(mktemp -d build/early-XXXXXX)
export RAM_CACHE_MAX_BATCH=32
off=(32 5 5 32)
for i in 0 1 2 3; do
    python3 -B bench/prefill_sweep.py --timing --offload "${off[i]}" "$out/latency-$i"
done
# Add --audit to the preceding command to recheck saved sessions offline.
for i in 0 1 2 3; do
    GGML_OP_OFFLOAD_MIN_BATCH=${off[i]} python3 -B engines/qwen4/bench/serve_decode.py \
        "$out/early-$i" --n-cpu-moe 40 --moe-cache-mib 4605
done
python3 -B engines/qwen4/bench/decode_report.py "$out"/early-{0..3}
off=(5 32 32 5)
seed=(43 43 42 42)
for i in 0 1 2 3; do
    GGML_OP_OFFLOAD_MIN_BATCH=${off[i]} python3 -B engines/qwen4/bench/serve_agent.py \
        --repo-code --seed "${seed[i]}" "$out/early-repo-$i" --agent --n-cpu-moe 40 --moe-cache-mib 3800
done
# Start a matching server on port 18080 after timing.
python3 -B bench/agent_report.py --detailed --token-root http://127.0.0.1:18080 "$out"/early-repo-{0..3}
```

### Server profiling

For host timing without dumping logits, preload the same probe in a separate dynamic-only diagnostic. `decode_report.py` checks sampled IDs against the response and requires 40 eight-ID readbacks per timed step. It sums the warm SQL, prose and repeated-code steps, excluding the first sample of each. Keep the preload local to this command.

```bash
LD_PRELOAD="$PWD/build/probe/lib/probe.so" python3 -B engines/qwen4/bench/serve_decode.py \
    "$out/profile" --n-cpu-moe 40 --moe-cache-mib 4605
python3 -B engines/qwen4/bench/decode_report.py "$out/profile"
```

`read_ns` measures 32-byte I32 get calls; `read_sync_ns` measures the next explicit backend sync. `other_sync_ns` includes scheduler waits **before** the copy callback, which can already have drained earlier GPU work. `fill_ns` and `map_ns` time the cache-bank and slot-map set calls. These host intervals inside `llama_process` can include paging and device waits; they do not measure GPU execution time or potential savings. `sampling_ns` times the common sampler after synchronizing, outside `llama_process`. The probe adds overhead; never use these runs to rank throughput.

[One instrumented session](../../results/serve-profile.jsonl) (`build/profile-decode1`, 32/32, zero static + 4,605 MiB, same setup as the short runs). Across 2,301 warm decode steps the mean server interval was 12.20 ms. Other backend sync calls accounted for **8.05 ms**, cache fills 1.83 ms (20.30 MiB), CPU sampling 0.291 ms, 40 router get calls 0.220 ms, their following sync calls 0.015 ms and slot-map uploads 0.066 ms per step. The scheduler's `ggml_backend_sched_copy_input` waits on the split backend before invoking the weight callback. Counting only the sync inside `llama_moe_cache::impl::copy` misses that wait. Profile device activity across the scheduler boundary before trying to remove waits required for buffer reuse.

## Local evidence

The [short](../../results/serve-decode.jsonl) and [repository](../../results/agent-decode.jsonl) summaries are tracked. Raw responses, IDs, logs and traces are local to the measurement host under ignored `build/`. If present, audit them **without starting a server**:

```bash
python3 -B engines/qwen4/bench/decode_report.py build/decode-{high,final,low}-{0..3} | cmp - results/serve-decode.jsonl
python3 -B bench/agent_report.py --detailed build/one-repo-{0..5} > build/rechecked-repo.jsonl
```

The second command checks the six sessions but omits prompt reconstruction; use `--token-root` below to recover those extra fields. The raw diagnostic directories are `build/decode-chat-{0,1}` (natural stops), `build/decode-split-{0,1}-{0,1}` (32/32 then 16/8; ordinary then dynamic) and `build/decode-probe-{0..3}` (route traces and native replays). `build/one-routes.bin` is an earlier exploratory code/SQL trace with different settings. Use [fresh runs](#reproduce) if local artifacts are missing.

## Reproduce

From the repo root in Bash with the GPU idle, use new output directories. The manual controls preceded the launcher change. `--plan` can select different budgets on a busy desktop. The repository fixture needs commit `e792e7afcebee4a20c6cd62ef9adcb22706ad144` locally.

```bash
mkdir -p build
nix build .#server -o build/server
out=$(mktemp -d build/paired-XXXXXX)
run() { python3 -B engines/qwen4/bench/serve_decode.py "$out/decode-$1" "${@:2}"; }
for i in 0 1 2 3; do
    if (( i == 0 || i == 3 )); then
        run high-$i --n-cpu-moe 30 --moe-cache-mib 1244
    else
        run high-$i --n-cpu-moe 40 --moe-cache-mib 4400
    fi
done
run final-0 --decode
run final-1
run final-2
run final-3 --decode
run low-0 --fit-target 1700
run low-1 --decode --fit-target 1700
run low-2 --decode --fit-target 1700
run low-3 --fit-target 1700
python3 -B engines/qwen4/bench/decode_report.py "$out"/decode-{high,final,low}-{0..3}
```

The [reporter](../../engines/qwen4/bench/decode_report.py) checks raw request/response counts, template, sampling, server timings, release records and exact ID arrays before printing anything. A mismatch invalidates the matched comparison. Keep raw files in ignored `build/`.

```bash
out=$(mktemp -d build/repository-XXXXXX)
repo() { python3 -B engines/qwen4/bench/serve_agent.py --repo-code --seed "$2" "$out/one-repo-$1" --agent "${@:3}"; }
repo 0 42 --n-cpu-moe 34 --moe-cache-mib 1908
repo 1 42 --n-cpu-moe 40 --moe-cache-mib 3800
repo 2 43 --n-cpu-moe 40 --moe-cache-mib 3800
repo 3 43 --n-cpu-moe 34 --moe-cache-mib 1908
repo 4 43 --decode
repo 5 43
# Start a matching server on port 18080 in another terminal for prompt reconstruction.
python3 -B bench/agent_report.py --detailed --token-root http://127.0.0.1:18080 "$out"/one-repo-{0..5}
nix develop -c python3 -B - "$out" <<'PY'
import json, sys
from pathlib import Path
from bench.check_turns import grade, CASES, HOLDOUT
for i in range(6):
    raw = json.loads((Path(sys.argv[1]) / f"one-repo-{i}/code.json").read_bytes())
    print(i, grade(raw["response"]["content"], CASES + HOLDOUT))
PY
```
