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
