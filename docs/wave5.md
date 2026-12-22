# Wave 5 · GPU workspace and context growth

## Graph scratch

Use the [32 GB controls](host32.md#what-the-comparison-can-tell-us), sparse plugin `265d74c5…`, one slot and a fresh, uncached HTTP request per server. These probes measure allocator demand, **not throughput**. Keep private prompt IDs and raw captures under ignored `build/`.

Build `.#server-sparse`, `.#probe` and `.#scratch` as `build/w5-server`, `build/w4-probe` and `build/w5-scratch`. Set `MODEL`, `PLE`, `GGML_BACKEND_PATH` and create `snapshot` as in [Wave 4](wave4.md#reproduce). Run serially with Magnitude inactive and no memory tests.

```bash
measure() {
    dest="$1"
    shift
    LD_PRELOAD="$PWD/build/w5-scratch/lib/scratch.so:$PWD/build/w4-probe/lib/probe.so" \
    RAM_PROBE_LOGITS="$PWD/$dest/logits.bin" \
    python3 -Bu bench/long_decode.py --server build/w5-server/bin/ram-server \
        --out "$dest" --repo-dir "$snapshot" --host-layout build/layout.json \
        --quote-chat-markers --seed 43 --tokens 128 --target-tokens 200000 \
        --chars-per-token 3.155368652422251 --timeout 7200 -- \
        "$@" --long -c 221184 --n-cpu-moe 40 --moe-cache-mib 2048 -b 512 -ub 512 --fit-target 768
}
measure build/w5/base
python3 -B bench/scratch_report.py build/w5/base
```

The [preload](../bench/scratch.patch) interposes the pinned GGML graph allocator. It sees the scheduler's split graph, including copies and backend scratch. One CUDA0 arena, one chunk. The probe records:

- **Fit:** final planner pass without allocations. **Startup:** largest real reserve plan before the request, including warm-up. **Reserved:** actual arena capacity retained across graphs.
- **Live:** peak simultaneously allocated aligned bytes during a fresh allocation plan. Track actual allocate/free operations including partial frees, so in-place reuse and views do not count twice. **Planned:** the arena high-water mark including holes. For each binding, replan the current graph in a separate host-only allocator with the saved backend assignments.
- **Assigned:** highest aligned tensor end in the actual binding. A cached layout can differ from a fresh plan. This is address extent, not a count of bytes touched by kernels. It excludes model, KV, CUDA graphs and private backend pools outside GGML's graph allocator.

The [report](../bench/scratch_report.py) joins events to **completed** `llama_process` batches, discards warm-ups before the last position-zero batch, validates sampled history and compares phase maxima. No new binding on the same batch width within a phase is inferred reuse; a missing binding at a phase/width transition fails the audit. A small decode graph alone does not make the unused part of the arena safe to release: the next turn can immediately need a full prefill graph.

## Measured scratch · 22 December 2026

[Allocator records](../results/wave5-scratch.jsonl) and [matched-history comparisons](../results/wave5-parity.jsonl). ISTA IQ3_XXS `97be0ad8…`, lazy Q8_0 PLE `537fac73…`, embedded Jinja `32f281fe…`, high effort, temperature 1, top-k 20, top-p .95, min-p 0, no speculation. Automatic readahead, direct uploads, Linux cache retained. The 200,376-token probe read 4.98 GB; this is not the fully warm timing baseline.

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

These are [benchmark-only CUDA driver hooks](../bench/kv_growth.cpp) for the exact fresh, sequential one-slot Q8_0 Qwen4 request with flash attention enabled. Do not preload them into a persistent server. The experiment keeps the full projected context and base expert budget. It deliberately synchronizes around mapping and teardown, and aborts on allocation failure. Server warm-up and checkpoint creation stay enabled for matching batch boundaries. No restore, shift, parallel streams, subsequent turns or speculation.

1. Intercept the two real KV context allocations, leaving the planner's dummy buffers alone. Keep the native CUDA buffer type and callback identity using a small backing allocation; replace its base and clear callbacks. Reserve stable virtual addresses for 20 attention and 10 indexer tensors. No change to recurrent state.
2. Before a batch crosses a boundary, map through its end rounded up to 8,192 cells (a multiple of the 256-cell KV padding), capped at the context. Include CUDA's quantized row padding, round each tensor to the device granule and zero all new pages. Existing pages remain mapped. Only permit resets after two-token startup probes with empty memory. `common_context_can_seq_rm` runs its own two-token probe even with `--no-warmup`; an early diagnostic rejected that reset before processing the request.
3. Activate the scratch trim only at the known first **decode input** position. At the scheduler's synchronized re-reservation, replace the single large CUDA arena with 64 MiB if the actual plan fits. Subsequent binds must still fit the reserved bytes. `RAM_TRIM_AT` is a diagnostic input, not a serving heuristic.
4. Match FP32 rows and sampled IDs on the common prefix. Verify both arena releases. Summed map sizes are CUDA allocation bytes, not process-wide free VRAM; per-tensor rounding can cost more at full context than eager packing.

### Reproduce

```bash
nix build .#kv-growth --builders '' -o build/w5-growth
nix build .#cache-replay --builders '' -o build/w5-replay
dest=build/w5/grow
LD_PRELOAD="$PWD/build/w5-growth/lib/growth.so:$PWD/build/w5-scratch/lib/scratch.so:$PWD/build/w4-probe/lib/probe.so" \
RAM_PROBE_LOGITS="$PWD/$dest/logits.bin" RAM_TRIM_AT=200376 LLAMA_MOE_CACHE_TRACE="$PWD/$dest/routes.bin" \
python3 -Bu bench/long_decode.py --server build/w5-server/bin/ram-server \
    --out "$dest" --repo-dir "$snapshot" --host-layout build/layout.json \
    --quote-chat-markers --seed 43 --tokens 1024 --target-tokens 200000 \
    --chars-per-token 3.155368652422251 --timeout 7200 -- \
    --server-fit --long -c 221184 --n-cpu-moe 40 --moe-cache-mib 2048 -b 512 -ub 512 --fit-target 768
python3 -B bench/scratch_report.py "$dest"
python3 -B bench/long_logits.py --allow-cap build/w5/base "$dest"
python3 -B bench/scratch_report.py --replay build/w5-replay/bin/cache-replay \
    --loan 256 --loan 512 --loan 768 "$dest"
```

`--allow-cap` checks all request fields except `max_tokens`, including the prompt, then requires identical rendered prompt IDs, batch boundaries and layer routes through the last comparison. For the smaller test use the 16K control flags above, `RAM_TRIM_AT=9979` and loans of 64 and 128 MiB.

### Cache replay method

The [offline replay](../bench/cache_replay.cpp) uses the pinned `moe_cache_lru` implementation, one device, three aligned weight tensors per group, no row/scalar scales or CPU misses. It preserves the proportional group budgets and the extra guard slot. The route file covers cache lookups **only**: it does not include [bulk expert traffic](wave4.md#phase-profiles). Use the same trace for every policy, keeping capacity and placement fixed. Half-life 128 is the shipping eight-class policy, 64/32/16 vary decay, zero uses one LRU list. Hits count unique experts within a layer lookup, not tokens.

Validate lookup count and upload bytes against server shutdown counters, and decode bytes separately against sampled steps excluding the first draw. A decode suffix must contain exactly 40 ordered eight-ID records per step. The original policy also matched the lookup and byte totals of all four older `build/decode-probe-*` traces. Coalesced call counts are simulated. Reject malformed or incomplete traces and loans larger than measured scratch release.

For the **simulation only**, add whole free slots to each group's existing lists at the first decode step. Split the loan separately by host weight bytes and round down. Preserve resident entries, layer clocks and frequency history. At the end discard the added slots, invalidate their mappings and verify the base lists and remaining slot map. Count the discarded bytes. This tests logical eviction, not GPU reclamation. No extra capacity from unmapped KV is assumed. Keep the full context, desktop reserve and prefill capacity in the physical budget.
