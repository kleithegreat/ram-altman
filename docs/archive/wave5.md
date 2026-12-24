# Wave 5 · GPU workspace and context growth

## Graph scratch

Use the [32 GB controls](host32-baselines.md#what-the-comparison-can-tell-us), sparse plugin `265d74c5…`, one slot and a fresh, uncached HTTP request per server. These probes measure allocator demand, **not throughput**. Keep private prompt IDs and raw captures under ignored `build/`.

Build `.#server-sparse`, `.#probe` and `.#scratch` as `build/w5-server`, `build/w4-probe` and `build/w5-scratch`. Set `MODEL`, `PLE`, `GGML_BACKEND_PATH` and create `snapshot` as in [Wave 4](wave4.md#reproduce). Run serially with Magnitude inactive and no memory tests.

```bash
measure() {
    dest="$1"
    shift
    LD_PRELOAD="$PWD/build/w5-scratch/lib/scratch.so:$PWD/build/w4-probe/lib/probe.so" \
    RAM_PROBE_LOGITS="$PWD/$dest/logits.bin" \
    python3 -Bu engines/qwen4/bench/long_decode.py --server build/w5-server/bin/ram-server \
        --out "$dest" --repo-dir "$snapshot" --host-layout build/layout.json \
        --quote-chat-markers --seed 43 --tokens 128 --target-tokens 200000 \
        --chars-per-token 3.155368652422251 --timeout 7200 -- \
        "$@" --long -c 221184 --n-cpu-moe 40 --moe-cache-mib 2048 -b 512 -ub 512 --fit-target 768
}
measure build/w5/base
python3 -B engines/qwen4/bench/scratch_report.py build/w5/base
```

The [preload](../../engines/qwen4/bench/scratch.patch) interposes the pinned GGML graph allocator. It sees the scheduler's split graph, including copies and backend scratch. One CUDA0 arena, one chunk. The probe records:

- **Fit:** final planner pass without allocations. **Startup:** largest real reserve plan before the request, including warm-up. **Reserved:** actual arena capacity retained across graphs.
- **Live:** peak simultaneously allocated aligned bytes during a fresh allocation plan. Track actual allocate/free operations including partial frees, so in-place reuse and views do not count twice. **Planned:** the arena high-water mark including holes. For each binding, replan the current graph in a separate host-only allocator with the saved backend assignments.
- **Assigned:** highest aligned tensor end in the actual binding. A cached layout can differ from a fresh plan. This is address extent, not a count of bytes touched by kernels. It excludes model, KV, CUDA graphs and private backend pools outside GGML's graph allocator.

The [report](../../engines/qwen4/bench/scratch_report.py) joins events to **completed** `llama_process` batches, discards warm-ups before the last position-zero batch, validates sampled history and compares phase maxima. No new binding on the same batch width within a phase is inferred reuse; a missing binding at a phase/width transition fails the audit. A small decode graph alone does not make the unused part of the arena safe to release: the next turn can immediately need a full prefill graph.

## Measured scratch · 22 December 2026

[Allocator records](../../results/wave5-scratch.jsonl) and [matched-history comparisons](../../results/wave5-parity.jsonl). ISTA IQ3_XXS `97be0ad8…`, lazy Q8_0 PLE `537fac73…`, embedded Jinja `32f281fe…`, high effort, temperature 1, top-k 20, top-p .95, min-p 0, no speculation. Automatic readahead, direct uploads, Linux cache retained. The 200,376-token probe read 4.98 GB; this is not the fully warm timing baseline.

| 221,184 Q8_0 positions, 512/512 batches | Live peak MiB | Planned / bound extent MiB | Reserved MiB |
|---|---:|---:|---:|
| Planner, no allocation | 763.88 | 938.99 | 0 |
| Startup full reserve | 763.88 | 938.99 | 938.99 |
| Prefill, 394 bindings | 693.81 | 860.58 | 938.99 |
| Decode, 3 bindings for 127 steps | 29.67 | 29.70 | 938.99 |

The largest prefill binding started at position 199,181. The 175.11 MiB startup gap between live demand and planned extent includes allocator holes. The 78.41 MiB between this request's extent and reservation covers a longer allowed prompt. **Do not subtract either gap from the hard fit.** All 128 logit rows matched Wave 4 `05-route` (`6e3cccc7…`).

### Output-aware fit

`--server-fit` sets the planner's output limit to one for one plain text slot, matching pinned `tools/server/server-context.cpp::server_output_limits`. The default planner allows a full batch of logits. The server already uses the smaller limit. No live graph is changed at fixed placement. Automatic placement can spend the difference on experts; keep the experiment opt-in.

At 221,184 positions the fit **still reports 938 MiB** (integer truncation): a different tensor sets the peak. For the smaller control, replace the prompt flags with `--target-tokens 9100 --tokens 128` (default seed 42, no marker quoting), `-c 16384`, 0 + 3,900 MiB. Run `measure` with and without `--server-fit`. With 9,979 actual prompt tokens, planned scratch fell **519.90 → 196.90 MiB**, total projection **6,517 → 6,194 MiB**. Both actually reserved 196.90 MiB. All 128 FP32 rows matched (`47b6026f…`). The 323 MiB is corrected accounting, not a reduction in physical use.

## Incremental KV and decode scratch

These are [benchmark-only CUDA driver hooks](../../engines/qwen4/bench/kv_growth.cpp) for the exact fresh, sequential one-slot Q8_0 Qwen4 request with flash attention enabled. Do not preload them into a persistent server. The experiment keeps the full projected context and base expert budget. It deliberately synchronizes around mapping and teardown, and aborts on allocation failure. Server warm-up and checkpoint creation stay enabled for matching batch boundaries. No restore, shift, parallel streams, subsequent turns or speculation.

1. Intercept the two real KV context allocations, leaving the planner's dummy buffers alone. Keep the native CUDA buffer type and callback identity using a small backing allocation; replace its base and clear callbacks. Reserve stable virtual addresses for 20 attention and 10 indexer tensors. No change to recurrent state.
2. Before a batch crosses a boundary, map through its end rounded up to 8,192 cells (a multiple of the 256-cell KV padding), capped at the context. Include CUDA's quantized row padding, round each tensor to the device granule and zero all new pages. Existing pages remain mapped. Only permit resets after two-token startup probes with empty memory. `common_context_can_seq_rm` runs its own two-token probe even with `--no-warmup`; an early diagnostic rejected that reset before processing the request.
3. Activate the scratch trim only at the known first **decode input** position. At the scheduler's synchronized re-reservation, replace the single large CUDA arena with 64 MiB if the actual plan fits. Subsequent binds must still fit the reserved bytes. `RAM_TRIM_AT` is a diagnostic input, not a serving heuristic.
4. Match FP32 rows and sampled IDs on the common prefix. Verify both arena releases. Summed map sizes are CUDA allocation bytes, not process-wide free VRAM; per-tensor rounding can cost more at full context than eager packing.

### Reproduce

```bash
nix build .#kv-growth --builders '' -o build/w5-growth
nix build .#cache-replay --builders '' -o build/w5-replay
dest=build/w5/grow
LD_PRELOAD="$PWD/build/w5-scratch/lib/scratch.so:$PWD/build/w5-growth/lib/growth.so:$PWD/build/w4-probe/lib/probe.so" \
RAM_PROBE_LOGITS="$PWD/$dest/logits.bin" RAM_TRIM_AT=200376 LLAMA_MOE_CACHE_TRACE="$PWD/$dest/routes.bin" \
python3 -Bu engines/qwen4/bench/long_decode.py --server build/w5-server/bin/ram-server \
    --out "$dest" --repo-dir "$snapshot" --host-layout build/layout.json \
    --quote-chat-markers --seed 43 --tokens 1024 --target-tokens 200000 \
    --chars-per-token 3.155368652422251 --timeout 7200 -- \
    --server-fit --long -c 221184 --n-cpu-moe 40 --moe-cache-mib 2048 -b 512 -ub 512 --fit-target 768
python3 -B engines/qwen4/bench/scratch_report.py "$dest"
python3 -B engines/qwen4/bench/long_logits.py --allow-cap build/w5/base "$dest"
python3 -B engines/qwen4/bench/scratch_report.py --replay build/w5-replay/bin/cache-replay \
    --loan 256 --loan 512 --loan 768 "$dest"
```

`--allow-cap` checks all request fields except `max_tokens`, including the prompt, then requires identical rendered prompt IDs, batch boundaries and layer routes through the last comparison. For the smaller test use the 16K control flags above, `RAM_TRIM_AT=9979` and loans of 64 and 128 MiB.

### Cache replay method

The [offline replay](../../engines/qwen4/bench/cache_replay.cpp) uses the pinned `moe_cache_lru` implementation, one device, three aligned weight tensors per group, no row/scalar scales or CPU misses. It preserves the proportional group budgets and the extra guard slot. The route file covers cache lookups **only**: it does not include [bulk expert traffic](wave4.md#phase-profiles). Use the same trace for every policy, keeping capacity and placement fixed. Half-life 128 is the shipping eight-class policy, 64/32/16 vary decay, zero uses one LRU list. Hits count unique experts within a layer lookup, not tokens.

Validate lookup count and upload bytes against server shutdown counters, and decode bytes separately against sampled steps excluding the first draw. A decode suffix must contain exactly 40 ordered eight-ID records per step. The original policy also matched the lookup and byte totals of all four older `build/decode-probe-*` traces. Coalesced call counts are simulated. Reject malformed or incomplete traces and loans larger than measured scratch release.

For the **simulation only**, add whole free slots to each group's existing lists at the first decode step. Split the loan separately by host weight bytes and round down. Preserve resident entries, layer clocks and frequency history. At the end discard the added slots, invalidate their mappings and verify the base lists and remaining slot map. Count the discarded bytes. This tests logical eviction, not GPU reclamation. No extra capacity from unmapped KV is assumed. Keep the full context, desktop reserve and prefill capacity in the physical budget.

## Results

**[Measured on the 3080](../../results/wave5-growth.jsonl).** The 16K control mapped 160 → 260 MiB of KV/index in two steps and cut graph scratch from 196.90 to 64 MiB. At 221,184 positions the virtual spans total 2,900 MiB. **25 growth steps** mapped 160 MiB initially, 860 MiB through 65,536 positions, 1,720 MiB through 131,072 and 2,700 MiB through 204,800. The last 200K batch needing growth started at 196,109. The 2,700 MiB covered both the remaining prompt and the capped generation. Both arenas were released. Eager Q8_0 payload is 13,600 bytes/position (20 × 544 + 10 × 272), or 2,868.75 MiB at full context before padding. Two-MiB page rounding per tensor costs about 31 MiB at full occupancy; the planner still sizes the eager layout.

At position 200,376 the synchronized trim **released 874.99 MiB** (938.99 → 64). All 1,023 decode steps fit; nine bindings peaked at 29.81 MiB. Post-request free VRAM was 2,290 MiB, including desktop variation. This diagnostic read 3.14 GB. [Parity](../../results/wave5-parity.jsonl): all 128 common FP32 rows matched the untrimmed control. All **1,024 sampled IDs**, text and 81,044,275,200 cache-fill bytes matched the [same-cap sampler-clock control](host32-baselines.md#post-shutdown-200k-controls); that control did not capture logits.

**Decode growth control.** Use `--target-tokens 6900 --tokens 1024` on the 16K control, default seed 42, `--server-fit` on both arms. The 7,472-token prompt left room for 720 decode steps before crossing 8,192. With `RAM_TRIM_AT=7472` the scratch shrink preceded a further **160 → 260 MiB** mapping at position 8,192. All **1,024 FP32 rows** matched the eager arm (`1029c058…`), including after the boundary.

**[Simulation, 200K trace](../../results/wave5-cache.jsonl).** The shipping policy replay reproduced the live 78,884,700,160 decode bytes exactly. The other 2,159,575,040 fill bytes precede the first decode step. The following changes are relative to the 2,048 MiB cache. All loans start after prefill.

| Scratch loan MiB | Added whole slots MiB | Decode GB, half-life 128 | Reduction | Decode GB, LRU |
|---:|---:|---:|---:|---:|
| 0 | 0 | 78.885 | — | 88.964 |
| 256 | 249.02 | 69.764 | 11.56% | 77.991 |
| 512 | 504.66 | 61.757 | 21.71% | 68.692 |
| 768 | 766.86 | 54.830 | 30.49% | 60.601 |

Every added slot held an expert on reclamation. Keep the 128-token decay: 64 won by just 0.031 GB at +256, lost the other three comparisons, and shorter decay lost throughout. LRU added 12.78% at the original budget. At 16K with the larger 3,900 MiB base, +128 cut just 3.13% in 127 steps. These are reductions in decode fills, **not** committed throughput gains or a way to reduce the 3.21 TB of bulk prefill copies.

## Live eviction experiment

`RAM_VICTIM_MIB` tests a separate [FIFO of evicted weight slices](../../engines/qwen4/bench/victim.hpp) instead of expanding live bank shapes. This deliberately leaves slot IDs, frequency classes and the CUDA graph unchanged. Use only with the above fresh-server diagnostic and direct mmap uploads. Keep `growth.so` **before** `probe.so` so only forwarded H2D writes reach the transfer counter.

After a successful scratch shrink, the first bank upload may allocate at most the released bytes, keeping at least 768 MiB free at that check. No credit is taken from future KV pages. Before overwriting a tracked slot, save its old contents on the same device stream. Use the immutable host source address as key. Restore hits from the FIFO on that stream; forward contiguous misses to the original uploader. The upstream staging counter measures logical fills, including restores. The inner probe counts the remaining H2D bytes. Saves and restores are additional D2D copies.

Synchronize the device, invalidate all FIFO and owner records and free the allocation **before** another KV mapping or scratch growth, or at teardown. A loan is one-shot by default. The report checks the release order, covered steps, credit, free space and the byte totals. Baseline policy replay must match the logical fills. Reclamation frees the loan synchronously; it cannot prevent other desktop processes from subsequently allocating memory.

**[16K revocation](../../results/wave5-victim.jsonl).** Repeat the decode growth control with `RAM_VICTIM_MIB=128`. The FIFO served 3,946 weight slices in the first 720 decode steps. It reduced H2D **29.800 → 28.344 GB** (4.89%), at the cost of 26.006 GB of D2D saves and 1.456 GB of restores. `victim free kv` preceded the `kv grow 8192` event. In a byte-identical 1,024-row repeat the remaining 303 steps transferred exactly the control's 9,662,119,936 bytes. No continuing credit after revocation.

To check the paired result, use `python3 -B engines/qwen4/bench/scratch_report.py --victim-control NO_LOAN WITH_LOAN` on the captured sessions. This requires a full logit and ID match, identical scheduled routes and the same logical cache-fill bytes inside and outside the loan window. For independent MCT1 validation, run the `--replay` command without `--loan`. Count D2D hits as logical fills for that comparison.

Replay also reconstructs the physical FIFO from the **logical** fills in tensor-major order. Its keys are layer, expert and tensor numbers instead of addresses. Start with unknown slot owners, process only the active steps and model wrap gaps. Require exact agreement on save bytes, restore bytes, hits and forwarded H2D. This matched all three 16K traces. To simulate a FIFO using a no-loan trace, use `cache-replay routes.bin 2048 128 1023 768 1023`. The final argument is the number of steps before revocation; omitting it models expanded banks instead.

### 200K live loan

The 768 MiB FIFO was active for all 1,023 decode steps and freed at teardown. [Measured decode cache fills](../../results/wave5-victim.jsonl) sent **58.566 GB** from the host instead of **78.885 GB** (−25.76%). This required 73.581 GB of device saves and 20.318 GB of restores across 53,449 hits. Replay matched all four counters exactly. The expanded-bank **simulation** saved more (30.49%) and would avoid these D2D copies, but requires a way to safely change the live banks. Neither experiment saves the bulk prefill uploads.

The two 200K sessions had 2,290 / 1,479 MiB free after the request and read 3.14 / 4.93 GB. The loan opened with 2,246 MiB free. All **1,024 FP32 rows and sampled IDs** matched the no-loan growth/trim control (`9c600a78…` logits). All **41,065 expert lookup records** were byte-identical (`1467403e…`). The MCT1 files differ only in 13 copies of the startup device split and its sum. The ratio is exactly one in each group; the paired audit checks that before ignoring the two fields. Compare raw lookup records as well as the scheduled `L/C/G` layer types.

### Two ties after revocation

Three different 1,024-draw trajectories occurred in the 7,472-token test. Each was reproduced **with and without** the loan, byte-for-byte across all 1,024 FP32 rows and with matching sampled IDs. Both first differences were after step 720. [Window captures](../../results/wave5-pools.jsonl) and [full comparisons](../../results/wave5-parity.jsonl) use zero-based rows:

| Row / layer | Equal-score last place | First different draw | Full logits SHA-256 prefix, by choice |
|---|---|---:|---|
| 822 / 15 | 1,723 vs 699 | 882 | `1029c058` vs `26a9eca2` |
| 834 / 23 | 466 vs 846 | 847 | `7d79b82f` vs `1029c058` |

The second comparison is on the 1,723 path. In each case, starting with the first choice and requesting the second on a **no-loan** run reproduced the other capture. These are counterfactual reproductions, not direct observations of pool membership on the original uncaptured steps. Use the current `.#probe` with `RAM_PROBE_POOLS`, `RAM_POOL_ROW`, `RAM_POOL_LAYER` and `RAM_POOL_PICK` as in [Wave 4](wave4.md). An earlier diagnostic stopped before row 822 because an old probe ignored `RAM_POOL_LAYER` and expected a layer-39 tie; that incomplete run is excluded.

### Timing protocol

For the same 200K request and 1,024 draws, replace the `LD_PRELOAD` and probe environment above with:

```bash
LD_PRELOAD="$PWD/build/w5-scratch/lib/trim.so:$PWD/build/w5-growth/lib/growth.so" \
RAM_TRIM_AT=200376 RAM_VICTIM_MIB=768 \
```

Omit `RAM_VICTIM_MIB` for the control. Both use [the same trim](../../engines/qwen4/bench/trim.patch) and incremental KV. The `.#scratch` output builds `trim.so` without shadow allocation, per-binding accounting or graph logs. Exclude `probe.so`, route capture, logit dumps and profiler hooks. The remaining lifetime messages still flag the run as instrumented in `long_decode`; `python3 -B engines/qwen4/bench/scratch_report.py --timing SESSION…` checks for those alone and requires that the loan windows cover all decode inputs through teardown. Compare response hashes, logical fills, VRAM, OS reads and `(predicted_n - 1) / decode_seconds`. This isolates the FIFO at fixed placement. It is a capped decode comparison; it cannot establish complete-answer time or recall.

### 200K capped timing

[Fresh servers, A/B/B/A](../../results/wave5-timing.jsonl), same 200,376-token request, 221,184 Q8_0 positions and 0 + 2,048 MiB base. OS cache retained. **63.99 → 69.29 committed tok/s (+8.29%)** pooling the two sets of 2,046 steps. The zero-read reverse pair alone gained 7.99%. Each B run reproduced the diagnostic's 53,449 FIFO hits and all transfer counts. All four returned the same 3,341 reasoning characters (`c1b7688b…`) and stopped at 1,024 draws before visible output.

| Order | Loan MiB | Prefill s | Decode s | Committed tok/s | HTTP s | Client gaps p50 / p95 / p99 ms | Reads GB | Free MiB |
|---|---:|---:|---:|---:|---:|---|---:|---:|
| A1 | 0 | 354.40 | 16.032 | 63.81 | 370.50 | 15.35 / 22.03 / 31.56 | 3.911 | 2,258 |
| B1 | 768 | 343.07 | 14.765 | 69.29 | 357.91 | 13.97 / 20.61 / 29.33 | 0 | 1,514 |
| B2 | 768 | 344.21 | 14.763 | 69.29 | 359.05 | 13.98 / 20.54 / 29.23 | 0 | 1,528 |
| A2 | 0 | 340.95 | 15.942 | 64.17 | 356.97 | 15.28 / 21.72 / 30.99 | 0 | 2,296 |

Decode saved about 1.22 seconds per request. Prefill variation was larger: the fastest HTTP result was A2. The loan opens **after** prefill. Do not attribute prefill differences to the loan or extrapolate this capped rate to a complete answer.

### Renewal after growth

`RAM_VICTIM_RENEW=1` allows a new loan only after an active FIFO is synchronously freed, both KV arenas grow successfully and the new pages are zeroed and synchronized. The next expert fill checks free space again. Credit remains limited to the same released scratch bytes. No entries or owner records survive the boundary. A scratch increase cancels credit. A skipped allocation falls back to direct copies and fails the full-loan timing gate.

The [16K capture](../../results/wave5-victim.jsonl) with `RAM_VICTIM_MIB=128 RAM_VICTIM_RENEW=1` matched all 1,024 FP32 rows and sampled IDs across 720 + 303 steps. The second window restored 451,690,496 bytes in 1,260 hits. The two windows together cut decode H2D from 39.462 to 37.554 GB. To replay the resets use `cache-replay routes.bin 3900 128 1023 128 720 303`. The FIFO starts empty for each window; the main cache persists.

For a complete answer, set `--tokens 20480`. Keep `--server-fit` on both sides at fixed placement. Use a plain eager control with **no preloads** (`engines/qwen4/bench/long_decode.py --audit SESSION`) versus the trim-only timing command above with `RAM_VICTIM_MIB=768 RAM_VICTIM_RENEW=1`. This compares the combined incremental KV, trim and renewable FIFO experiment with the plain server. Positions 204,800 and 212,992 are 4,424 and 12,616 decode inputs beyond the prompt. Check every `free kv` before mapping, each new opening after growth and the last release at teardown. Match the full reasoning and content hash before comparing HTTP times.

## Complete 200K answers

[Full requests](../../results/wave5-full.jsonl) with the [post-shutdown protocol](host32-baselines.md#post-shutdown-200k-controls), request `06604876…`. Linux file cache retained, no server reuse, 7,742 MiB projected plus 768 MiB desktop reserve. A is plain, B is incremental KV, trim and the renewable FIFO. All six requests reached natural stop with 3/3 labeled codes, no truncation and zero process swap at the request snapshots. First output was reasoning; visible content began substantially later. Gaps are client stream deltas, not individual token timings.

| Run | Arm | Answer hash | Draws | Prefill s | First output / visible s | Decode s | Committed tok/s | HTTP s | Gaps p50 / p95 / p99 ms | Reads GB |
|---|---|---|---:|---:|---:|---:|---:|---:|---|---:|
| 08 | A | `257bcb89` | 17,010 | 338.52 | 338.59 / 452.63 | 259.86 | 65.46 | 598.45 | 14.88 / 20.54 / 25.34 | 0.375 |
| 09 | B | `9bd0696d` | 12,387 | 337.26 | 337.33 / 435.42 | 173.23 | 71.50 | 510.57 | 13.51 / 19.08 / 25.32 | 0.119 |
| 10 | B | `9bd0696d` | 12,387 | 339.14 | 339.21 / 436.98 | 172.15 | 71.95 | 511.37 | 13.44 / 18.95 / 25.15 | 0 |
| 11 | A | `6c027144` | 15,140 | 339.57 | 339.63 / 469.15 | 229.59 | 65.94 | 569.23 | 14.74 / 20.45 / 26.62 | 0.147 |
| 12 | A | `9bd0696d` | 12,387 | 338.75 | 338.82 / 444.77 | 186.73 | 66.33 | 525.55 | 14.66 / 20.33 / 26.74 | 0 |
| 13 | A | `9bd0696d` | 12,387 | 336.48 | 336.55 / 442.22 | 186.00 | 66.59 | 522.55 | 14.60 / 20.24 / 26.63 | 0 |

Both B runs repeated the historical 12,387-draw answer including its [known factual error](decode.md#completed-200k-answers). **71.72 committed tok/s** pooled across 24,772 decode inputs. Identical logical fills (886,628,868,096 bytes including 2,159,575,040 before decode). Each returned the FIFO after 4,424 steps, grew KV from 2,700 to 2,800 MiB at 204,800, opened a fresh 768 MiB FIFO for 7,962 more steps, and reported 1,428 MiB free at request end. Across both windows per request: 644,898 restored slices, decode H2D **884.469 → 643.229 GB (−27.28%)** and 835.775 + 241.240 GB D2D saves + restores.

Neither A in the initial A/B/B/A matched B. Both diverged from B after 18,105 common reasoning characters. Run 11 reproduced the older dense answer on the sparse plugin. This is consistent with [known branching](wave4.md#a-second-tie-changes-the-sampled-path); these sessions did not capture pools. Do not interpret the shorter generation or the initial A/B HTTP difference as a speedup.

**Matched comparison.** Two additional plain controls (12–13) both matched 09–10 in request, generated reasoning and content, stop, token count and logical fills. The matched order is B/B/A/A, so timing drift is still possible. Compare these contemporaneous controls rather than the historical 62.20 tok/s.

| Metric | Plain | Renewable FIFO |
|---|---:|---:|
| Committed tok/s, pooled | 66.46 | **71.72 (+7.92%)** |
| Mean decode s | 186.36 | 172.69 |
| Mean prefill s | 337.61 | 338.20 |
| Mean first visible content s | 443.50 | 436.20 |
| Mean HTTP through stop s | 524.05 | **510.97 (−13.08 s, −2.50%)** |

**Decision.** Keep the renewable FIFO as a benchmark option. Its 27.28% reduction in host transfers translated into 7.92% more committed tokens per second, still short of 75. The fixed prompt boundary, fresh sequential slot, abort-on-map-failure and single-device assumptions make this unsuitable for the default persistent server. Before integration, derive phase transitions from the scheduler, budget page rounding, test cancellation and subsequent turns, and guarantee capacity or fall back before admitting a request. The immediate priority is prefill: it still accounts for 66% of the experimental HTTP time.
