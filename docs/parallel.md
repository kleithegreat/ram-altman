# Concurrent agent inference

**Start with two active requests.** On this desktop the third and fourth streams together added little throughput over two and roughly halved each worker's speed. Keep a single shared model process. A tool runner waiting for tests or disk I/O doesn't need a generation request.

## Run

```sh
nix run .#server -- --plan --parallel 2                  # 32,768 positions each
nix run .#server -- --parallel 2                         # start this configuration
# Or, for two large repository histories:
nix run .#server -- --plan --agent --parallel 2 -c 131072
nix run .#server -- --agent --parallel 2 -c 131072       # 65,536 each
```

The default is one slot. `--parallel 4` splits the default 65,536 into four 16,384-position slots. Use launcher flags such as `--agent` **first**. `--plan` prints the per-slot context; `/props` reports `total_slots` and `default_generation_settings.n_ctx` per slot. The total `-c` must be a multiple of 256 times the slot count. Each slot needs room for the entire prompt, reasoning and answer. KV streams are separate; there is no borrowing capacity from an idle peer. Weights and the expert cache are shared. Recurrent state and checkpoints grow with the slot count.

Use the [usual API](serving.md#clients). For local Chat Completions, set the llama.cpp extension `id_slot` to a different zero-based index per active history to favor reuse, or let the server choose. Send complete histories including reasoning and tool results. A slot number is a scheduling hint, not authentication or durable storage. Extra requests may queue. Keep a single slot for lowest individual generation latency.

With an otherwise idle server, run `python3 bench/serve_parallel.py`. It needs `/slots` enabled (default). The [probe](../bench/serve_parallel.py) checks distinct identifiers across concurrent conversations and reuse of at least the previous prompt. It disconnects a stream while two slots are generating, requires the cancelled slot to go idle while its peer remains active, reuses it and checks the peer's natural stop. Passed on both `--agent --parallel 2 -c 131072` and `--parallel 4`. The standard [six HTTP checks](serving.md#live-checks) also passed on the two-slot and default profiles.

## Initial measurements

The first experiment used a temporary build of `378506f` that allowed explicit slot counts, with separate KV streams, `id_slot` on each request, idle host caching and context shift disabled. The table compares serial and concurrent execution **on the same multi-slot process**, not against a separately optimized single-slot server.

| Reserved F16 slots | Actual histories | Serial wall tok/s | Concurrent wall tok/s | Concurrent decode tok/s per stream | Seconds for all streams, serial → concurrent |
|---|---|---:|---:|---:|---:|
| 2 × 32,768 | Two Python files, one per agent | 64.89 | 83.00 | 41.4–42.4 | 15.78 → 12.34 |
| 4 × 16,384 | Four Python files, one per agent | 64.61 | 85.76 | 21.5–21.6 | 31.70 → 23.88 |
| 2 × 65,536 | One 50K repository and one file | 64.28 | 83.99 | 41.9–42.9 | 15.93 → 12.19 |
| 2 × 65,536 | Two 50K repository histories | 55.89 | 66.62 | 33.3–34.0 | 18.32 → 15.37 |

19 December 2026, i5-11400, RTX 3080 10 GB, 16 GB RAM. ISTA IQ3_XXS `97be0ad8caca2bdc547333da095d8551bc8019c2`, Q8_0 PLE `537fac73…`, Jinja `32f281fe…`, server `b12977-1579b02`. High reasoning, seed 42, temperature 1, top-k 20, top-p .95, min-p 0, plain decoding. Demand paging, direct uploads, automatic readahead, routing thresholds 32/32. Static layers / expert cache MiB in table order: 10/1192, 10/1074, 3/1808, 0/1959. Only the last row used `--agent` (1,024 batch and microbatch, eight closely spaced checkpoints); others used 256 and four. Desktop activity and OS page cache uncontrolled.

In the mixed run the temporary launcher passed a misplaced `--agent` to upstream, enabling its tool endpoints instead of changing batch size. No tool was called. The launcher now rejects misplaced profile flags.

After warming each history, repeat identical requests in serial / concurrent / concurrent / serial order. Every timed request evaluated four positions, generated 512 tokens and hit the output cap without context truncation. The first three workloads spent the whole budget on reasoning. Wall throughput divides committed completions by elapsed time from first start through last response, including prompt work. Per-stream decode uses `(completion_tokens - 1) / predicted_seconds`. Concurrent streams overlapped for at least 12.0, 23.5, 11.8 and 15.0 seconds respectively. Reasoning changed between serial and concurrent execution even at fixed seed. These are throughput probes, not completed tasks.

### Natural stops

On a separate two-slot `--agent` launch, loading the two copies of the [repository history](agent.md#repository-history) and answering their initial identification questions took **124.3 s**. Each slot evaluated 50,497 positions. The first coding requests reused 50,504 and 50,528 positions, including the previous assistant replies. Both returned the right identifier on follow-up. This checks a simple observable behavior, not isolation of all internal state.

With an 8,192-token budget, the two coding responses stopped at 1,280 and 601 generated tokens in 33.83 and 21.36 seconds. After removing Markdown fences, the [summarizer](repair.md) passed seven visible and four held-out cases and the other module matched `tools/chat_bench.py`'s `stats` on eleven list inputs. Serial repeats produced 3,413 and 1,172 tokens; the summarizer included extra prose and failed extraction, while the stats module passed. Different output lengths and prompt reuse preclude inferring a coding speedup from this pair.
