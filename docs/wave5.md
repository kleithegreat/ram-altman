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
