# Wave 4 · Where the 200K request spends time

Use the [32 GB host and fixed model](host32.md#what-the-comparison-can-tell-us) and [Wave 3 snapshot protocol](decode.md#long-context-ab-protocol). All probes below are **instrumented, capped, single-slot diagnostics**. Use [completed answers](host32.md#post-shutdown-200k-controls) for committed throughput, reasoning and recall. Never run diagnostics alongside each other, Magnitude or a memory stress test.

## Reproduce

Build `.#probe` and `.#trace` separately. Use the existing Wave 3 dense (`d3ac9b7b…`) or sparse (`265d74c5…`) plugin and the same server `b12977-1579b02`. Export `MODEL`, `PLE` and `GGML_BACKEND_PATH` as in the [host controls](host32.md). The driver verifies the plugin mapping. Raw logs contain prompt IDs; keep them under ignored `build/` along with the binaries.

```bash
nix build .#probe --builders '' -o build/w4-probe
nix build .#trace --builders '' -o build/w4-trace
snapshot=$(mktemp -d)
git archive 00209ff | tar -xf - -C "$snapshot"
run() {
    python3 -Bu bench/long_decode.py --out "$1" --repo-dir "$snapshot" --host-layout build/layout.json \
        --quote-chat-markers --seed 43 --tokens "$2" --target-tokens 200000 \
        --chars-per-token 3.155368652422251 --timeout 7200 -- \
        --long -c "$3" --n-cpu-moe "$4" --moe-cache-mib "$5" -b 512 -ub 512 --fit-target 768
}
```

### Indexer scores and pool selection

Use a fresh directory for each plugin. With `GGML_BACKEND_PATH` set for each arm:

```bash
out=build/w4/dense  # then build/w4/sparse
LD_PRELOAD="$PWD/build/w4-probe/lib/probe.so" RAM_PROBE_LOGITS="$PWD/$out/logits.bin" \
    RAM_PROBE_POOLS="$PWD/$out/pools.bin" RAM_POOL_ROW=3848 run "$out" 6000 212992 40 1536
python3 -B bench/pool_report.py build/w4/dense build/w4/sparse
```

The [probe](../bench/http_probe.cpp) splits the submitted graph immediately after each `indexer_top_k` in a three-row window. It reads scores and IDs on that backend before the mask can reuse the allocations. Synchronization and graph slicing may affect execution. A row is a zero-based draw: row `i > 0` consumes sampled ID `i−1` at `prompt_n + i − 1`. Each binary record contains four little-endian int32 fields (row, position, layer, score count), FP32 scores, then 512 int32 pool IDs. The count for this contiguous sequence is the number of complete four-cell pools plus one, rounded up to 64. Invisible pools may score `−∞`.

The [auditor](../bench/pool_report.py) checks ten layers per row, complete records, valid unique IDs and no omitted score above the lowest selected score. A cutoff is ambiguous only when **more pools tie than are kept**. Different output order alone does not change membership. Compare scores and sets only on the same rendered IDs, batch boundaries, scheduled MoE routes and generated history. Compare logits through the first differing draw, never after it.

Short control: `--target-tokens 9100 --chars-per-token 3.8 --seed 42 --tokens 128`, no quoting, 16,384 positions, 0 + 3,900 MiB, `RAM_POOL_ROW=64` and `--row 64`. The sparse capture returned 30 valid 2,560-score records, each with a single pool at the cutoff. All 128 logit rows together hashed to `47b6026f…`, the [original reference](decode.md#long-context-ab-protocol).

### Placement

For the placement comparison use only `LD_PRELOAD=…/probe.so` and `RAM_PROBE_LOGITS=…/logits.bin`. `python3 -B bench/long_logits.py --placement LEFT RIGHT` requires the same plugin, projected MiB, request, prompt IDs and batch boundaries, and reports each arm's actual route patterns on the common history. Without this flag, different routes are an error. `L` is an expert-cache projection, `C` a CPU projection and `G` another GPU projection. These are scheduled nodes, not cache hits. In particular, [layer 39 of a bulk batch without outputs](decode.md#prefill-width-sweep) has no FFN output rows.

### Phase profiles

```bash
LD_PRELOAD="$PWD/build/w4-trace/lib/trace.so" RAM_CUPTI_API=1 RAM_CUPTI_EARLY=1 \
    RAM_CUPTI_PREFILL=4096,49152,98304,147456,196000 run build/w4/profile 128 221184 40 1536
python3 -B bench/phase_report.py build/w4/profile --positions 4096 49152 98304 147456 196000
```

Each position selects the next two contiguous 512-token batches. [The trace](../bench/http_trace.hpp) drains prior work before starting CUPTI, records host return from the second `llama_process`, and includes the final drain in elapsed time. The 64-step decode window starts after sample 64 and ends after sample 128. All windows use CUPTI timestamps; process CPU time sums threads and can exceed elapsed time.

[Partition wall time](../bench/phase_report.py) into kernel union, H2D outside kernels, other recorded device work outside both, CUDA runtime calls outside recorded device work, and the remaining uncovered time. The last category can include CPU work, scheduling, tracing and unobserved activity. It is not a measurement of CPU compute. Individual API durations overlap device activity and sometimes each other. Router waits and kernel-name totals are **overlays**, not additional costs. Reject clipped device spans, incomplete kernel totals or inconsistent waits. Prefill samples at selected depths are not an integral over the full prompt.
