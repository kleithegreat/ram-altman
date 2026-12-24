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

Use the [usual API](../serving.md#clients). For local Chat Completions, set the llama.cpp extension `id_slot` to a different zero-based index per active history to favor reuse, or let the server choose. Send complete histories including reasoning and tool results. A slot number is a scheduling hint, not authentication or durable storage. Extra requests may queue. Keep a single slot for lowest individual generation latency.

With an otherwise idle server, run `python3 engines/qwen4/bench/serve_parallel.py`. It needs `/slots` enabled (default). The [probe](../../engines/qwen4/bench/serve_parallel.py) checks distinct identifiers across concurrent conversations and reuse of at least the previous prompt. It disconnects a stream while two slots are generating, requires the cancelled slot to go idle while its peer remains active, reuses it and checks the peer's natural stop. Passed on both `--agent --parallel 2 -c 131072` and `--parallel 4`. The standard [six HTTP checks](../serving.md#live-checks) also passed on the two-slot and default profiles.

## Independent long histories

Agents can start with different instructions and read different files as they go. The client controls tool access and returns results to the requesting agent. Give each active conversation a distinct slot and replay its own complete history. Neither a shared prompt nor a curated list of files is required.

| Configuration | Positions per agent | Evidence on the 10 GB desktop GPU |
|---|---:|---|
| `--long --parallel 2` | 131,072 | Q8_0, planner fit |
| `--long --parallel 4` | 65,536 | Q8_0, planner fit |
| `--long --parallel 2 -c 307200` | 153,600 | Q8_0, planner fit with less room for experts |
| `--long --parallel 4 -c 307200` | 76,800 | Q8_0, planner fit with less room for experts |
| Two slots with Q4_0 as below | 262,144 | Live capacity check with 230K in **each** slot |

```bash
opts=(--long --parallel 2 -c 524288 -ctk q4_0 -ctv q4_0 --n-cpu-moe 40 --moe-cache-mib 512)
nix run .#server -- --plan "${opts[@]}"
nix run .#server -- "${opts[@]}"
```

This changes the attention and index cache, keeping IQ3_XXS weights and Q8_0 PLE. Q4_0 can change model outputs. It is experimental for coding and reasoning. At this size Q8_0 failed the budget. Even Q4_0 did not fit two 307,200-position slots with the long-profile reserve. The [300K single-slot result](../serving.md#chat-and-long-context) doesn't carry over to multiple agents.

**Capacity check, 19 December 2026.** Same host, revision, Jinja, high reasoning, sampling and plain decoding as the initial measurements below. Fresh server, separate streams, no priming, 128-token batches, four checkpoints, demand paging, automatic readahead. The planner saw 8,674 MiB free, projected 3,731 MiB of context state and left 1,458 MiB spare with the minimum 512 MiB expert cache. Check the plan against current desktop usage.

Two concurrent Chat Completions requests used the [three-word probe](../../engines/qwen4/bench/serve_context.py) pattern with 230,000 repeated words each and a 1,024-token generation cap. Slot 0 had PERSIMMON/LANTERN/MARBLE among green/blue/red fillers; slot 1 had ORCHID/COMPASS/WALNUT among white/black/yellow. After both completed, replay each history including assistant reasoning and ask for its words in reverse order. All four answers were correct and stopped naturally without truncation.

| Slot | Uncached prompt | Initial generation | Initial wall s | Follow-up cached + new | Follow-up generation | Follow-up wall s |
|---|---:|---:|---:|---:|---:|---:|
| 0 | 230,076 | 35 | 394.68 | 230,110 + 29 | 28 | 3.92 |
| 1 | 230,075 | 28 | 726.94 | 230,102 + 29 | 27 | 3.93 |

The initial pair took 726.95 s; the cached pair took 3.94 s. The two initial prefills ran largely in sequence. About 32K positions per agent remained for further exploration, reasoning and answers. Short tool and cancellation checks also passed on this configuration. Repetitive filler tests capacity and simple recall, not repository comprehension or sustained coding throughput.

## Load a common repository once

For a coordinated pair of agents starting with a long **identical prefix**, use the experimental [prefix helper](../../engines/qwen4/bench/prime_slots.py). Start a fresh server, before either worker sends a request:

```sh
RAM_PRIME_SLOTS=1 nix run .#server -- --agent --parallel 2 -c 131072
# In a second shell, with the two complete Chat Completions JSON bodies:
python3 engines/qwen4/bench/prime_slots.py build/main.json build/worker.json
```

Now send the **full original requests** to `/v1/chat/completions`, setting `id_slot` to 0 and 1 respectively. Keep tools, template settings, thinking history and messages intact. Put common material first and per-agent instructions after it. If the agents start with different system prompts they may have almost no common tokens. Skip priming for those jobs and for already warm histories.

The helper renders each body on the running server and compares token IDs, leaving at least one new position for each request. It requires at least 1,024 shared tokens, two empty slots and exclusive access during setup. It submits the prefix to native `/completion` with `n_cmpl=2`, `n_predict=1` and `cache_prompt=true`. The pinned server evaluates the prompt once and copies the whole sequence to the second stream. The two greedy samples are discarded; neither enters the history or throughput count. Upstream normally clears the child on release. With `RAM_PRIME_SLOTS=1` the [release hook](../../engines/qwen4/src/slot.patch) keeps the child of a cacheable one-token native completion. The helper checks both retained lengths via `/slots`. Confirm `usage.prompt_tokens_details.cached_tokens` on each actual chat request.

Both slots still reserve their full memory, with separate subsequent state. This is a coordinated prefill operation, not automatic sharing between unrelated clients. The new batch boundary can change logits and sampled answers. Check task quality independently.

### Matched two-slot results

**Loading both histories and getting both identifiers fell from 136.42 to 69.86 seconds on average (49% less time).** In the [measured sessions](../../results/parallel.jsonl) each request contained 50,497 positions. Priming evaluated 50,473 once, then each chat request evaluated just 24. The first two discarded samples were excluded from generation rates. Count the shared prefill once: upstream reports the parent's prompt timing for both native completions.

| Run order | Initial state | Prime s | Both identifier requests s | Total s | Initial process reads GB |
|---|---|---:|---:|---:|---:|
| `slots-fork-b` | Shared | 70.74 | 3.27 | 74.01 | 14.66 |
| `slots-separate-b` | Independent | — | 136.06 | 136.06 | 14.05 |
| `slots-separate-c` | Independent | — | 136.78 | 136.78 | 16.63 |
| `slots-fork-c` | Shared | 63.27 | 2.44 | 65.71 | 6.66 |

Same host, model, template, sampling and cache policy as below, two 65,536-position F16 slots, `--agent`, zero static expert layers and a 1,500 MiB expert cache. Four fresh processes, same two starting request hashes. Both primed runs shared prefix hash `25b2621e…`. All initial and follow-up identifiers were correct and stopped naturally. Reasoning lengths differed, so the subsequent coding prompts were not identical across conditions. Concurrent warm throughput ranged from 55.0 to 57.7 committed wall tok/s across these sessions. The gain is in initial loading. OS cache state varied, and two observations per arm do not predict a general speedup.

With the same split in both arms, the [greedy comparison](../../engines/qwen4/bench/archive/prime_ids.py) matched **128/128 IDs in each slot** (output hashes `a6d49e9d…` and `5d6c3bef…`). It evaluated 301 and 137 new positions after the 50,473-token prefix. This is evidence for these two continuations, not bitwise equivalence to unsplit prefill.

The placement pilot `slots-three-a` used three static layers and a 1,000 MiB expert cache. The planned zero-layer / 1,950 MiB comparison no longer fit the desktop reserve; the planner rejected it before inference. The four matched runs used the smaller fixed budget instead. No placement default changed.

## Staggered requests

When one agent is already streaming, a second agent loading a repository can cause long gaps between visible pieces of code. Use the default continuous batching if the importer's reply is urgent. To favor the current stream, try:

```sh
RAM_DEFER_BULK=1 nix run .#server -- --agent --parallel 2 -c 131072
```

The [scheduler hook](../../engines/qwen4/src/slot.patch) counts **remaining** prompt positions after prefix and checkpoint reuse. With more than 1,024 positions left, a new completion waits for the other slot to finish decoding or disconnect. It still occupies its slot. A short append to a large history can start immediately. A prefill that has already processed tokens keeps running. The threshold is experimental and does not bound latency: long reasoning can make an importer wait a long time. This setting requires `--parallel 2` and continuous batching. Upstream `--no-cont-batching` instead holds back all new prompts during decode, including short ones.

On a running two-slot server with `RAM_DEFER_BULK=1`, `python3 engines/qwen4/bench/serve_parallel.py --defer-bulk` also checks the boundary. With 2,048 positions cached, the probe saw 1,025 new positions wait while the peer generated at least 16 more tokens. It cancelled the waiting request, confirmed slot reuse, then completed appends of 1,024 and eight positions before the peer finished. This passed with prefix priming enabled too.

### Measured scheduling tradeoff

**Deferral halved the time from first visible code to the end of the answer, but delayed the importer by 50 seconds on average.** In each continuous run, 53 gaps between visible answer fragments exceeded 500 ms. With either queuing policy, the longest gap was under 45 ms. Blocking the import did not improve time to finish both jobs.

| Policy | Runs | Coding request s | From first visible code to finish s | Import request s | Both done s | Worst visible gap ms |
|---|---:|---:|---:|---:|---:|---:|
| Continuous (default) | 3 | 187.4 | 112.8 | 67.1 | 187.4 | 3,166 |
| `--no-cont-batching` | 2 | 130.4 | 56.6 | 117.9 | 191.7 | 42 |
| `RAM_DEFER_BULK=1` | 2 | 130.6 | 56.3 | 117.2 | 191.5 | 44 |

[Seven fresh processes in run order](../../results/stagger.jsonl), same hardware, IQ3_XXS revision, Q8_0 PLE, Jinja, sampling and cache policy as the initial measurements below. Two 65,536-position F16 slots, `--agent`, zero static expert layers, 1,400 MiB expert cache, no prompt reuse. Times are client wall means, excluding process startup. Each request is timed from its own submission. The joint clock starts with the coding request. Gaps are between SSE events containing visible text, not token times. The selective wait is included in server prompt timing, whereas `--no-cont-batching` waits before that timer starts.

The first four runs alternated continuous / queue / queue / continuous before adding the scheduler hook. `select-a` used the prototype, `select-b` the final hook with cache trimming on entry, and `live-c` the final build with deferral off. The latter reproduced both original continuous answer hashes and the 53 pauses. Desktop activity and OS cache varied; these runs measure one workload, not a general ordering of total throughput.

All seven pairs stopped naturally, returned the correct identifier and passed all eleven [sandbox cases](repair.md) after removing the code fence. All missed the raw-source format. The request hashes matched across policies. Continuous batching produced 5,697 and 16 committed tokens; both queuing policies produced 6,164 and 64, with identical response hashes between those two policies. Batch composition changed the answers even at the same seed.

### Reproduce staggered requests

Run on an otherwise idle GPU, one command at a time with a fresh directory. The [probe](../../engines/qwen4/bench/archive/stagger.py) starts a server and submits the [summarizer task](repair.md) to slot 0. On its first visible answer fragment, it sends a 50,497-position repository prompt to slot 1. The second agent has to recall its identifier. The reporter checks both requests, usage, server timings, slot releases, natural stops, stream traces and recall. Use `--score` in the Nix shell to grade the generated module in Bubblewrap after timing.

```bash
nix build .#server -o build/server
opts=(--agent --parallel 2 -c 131072 --n-cpu-moe 40 --moe-cache-mib 1400)
python3 bench/stagger.py build/live "${opts[@]}" --cont-batching
python3 bench/stagger.py build/queue "${opts[@]}" --no-cont-batching
RAM_DEFER_BULK=1 python3 bench/stagger.py build/select "${opts[@]}" --cont-batching
nix develop -c python3 bench/stagger.py --report --score build/select
```

## Initial measurements

The first four [records](../../results/parallel.jsonl) used a temporary build of `378506f` that allowed explicit slot counts, with separate KV streams, `id_slot` on each request, idle host caching and context shift disabled. The raw pilot logs lack per-round storage counters; the `full` launch arguments were reconstructed from the recorded command. The table compares serial and concurrent execution **on the same multi-slot process**, not against a separately optimized single-slot server.

| Reserved F16 slots | Actual histories | Serial wall tok/s | Concurrent wall tok/s | Concurrent decode tok/s per stream | Seconds for all streams, serial → concurrent |
|---|---|---:|---:|---:|---:|
| 2 × 32,768 | Two Python files, one per agent | 64.89 | 83.00 | 41.4–42.4 | 15.78 → 12.34 |
| 4 × 16,384 | Four Python files, one per agent | 64.61 | 85.76 | 21.5–21.6 | 31.70 → 23.88 |
| 2 × 65,536 | One 50K repository and one file | 64.28 | 83.99 | 41.9–42.9 | 15.93 → 12.19 |
| 2 × 65,536 | Two 50K repository histories | 55.89 | 66.62 | 33.3–34.0 | 18.32 → 15.37 |

19 December 2026, i5-11400, RTX 3080 10 GB, 16 GB RAM. ISTA IQ3_XXS `97be0ad8caca2bdc547333da095d8551bc8019c2`, Q8_0 PLE `537fac73…`, Jinja `32f281fe…`, server `b12977-1579b02`. High reasoning, seed 42, temperature 1, top-k 20, top-p .95, min-p 0, plain decoding. Demand paging, direct uploads, automatic readahead, routing thresholds 32/32. Static layers / expert cache MiB in table order: 10/1192, 10/1074, 3/1808, 0/1959. Only the last row used `--agent` (1,024 batch and microbatch, eight closely spaced checkpoints); others used 256 and four. Desktop activity and OS page cache uncontrolled.

In the mixed run the temporary launcher passed a misplaced `--agent` to upstream, enabling its tool endpoints instead of changing batch size. No tool was called. The launcher now rejects misplaced profile flags.

After warming each history, repeat identical requests in serial / concurrent / concurrent / serial order. Every timed request evaluated four positions, generated 512 tokens and hit the output cap without context truncation. The first three workloads spent the whole budget on reasoning. Wall throughput divides committed completions by elapsed time from first start through last response, including prompt work. Per-stream decode uses `(completion_tokens - 1) / predicted_seconds`. Concurrent streams overlapped for at least 12.0, 23.5, 11.8 and 15.0 seconds respectively. Reasoning changed between serial and concurrent execution even at fixed seed. These are throughput probes, not completed tasks.

Both short-history identification probes on slot 0 of the first run included the correct identifier but continued into source code and reached the cap. The other identification probes stopped naturally. The live smoke test separately requires natural stops.

### Natural stops

On a separate two-slot `--agent` launch, loading the two copies of the [repository history](agent.md#repository-history) and answering their initial identification questions took **124.3 s**. Each slot evaluated 50,497 positions. The first coding requests reused 50,504 and 50,528 positions, including the previous assistant replies. Both returned the right identifier on follow-up. This checks a simple observable behavior, not isolation of all internal state.

With an 8,192-token budget, the two coding responses stopped at 1,280 and 601 generated tokens in 33.83 and 21.36 seconds. After removing Markdown fences, the [summarizer](repair.md) passed seven visible and four held-out cases and the other module matched `tools/chat_bench.py`'s `stats` on eleven list inputs. Serial repeats produced 3,413 and 1,172 tokens; the summarizer included extra prose and failed extraction, while the stats module passed. Different output lengths and prompt reuse preclude inferring a coding speedup from this pair.

## Reproduce and audit

Run these separately with the GPU and port 18087 free. Each starts and stops its own process. Use fresh output directories. Check `--plan` before pinning the measured placement; the paired commands need at least 896 MiB projected spare.

```sh
nix build .#server -o build/server
python3 engines/qwen4/bench/parallel_bench.py --workload files build/pair --parallel 2
python3 engines/qwen4/bench/parallel_bench.py --workload files build/quad --parallel 4
python3 engines/qwen4/bench/parallel_bench.py --workload mixed build/mixed --parallel 2 -c 131072
```

```bash
opts=(--agent --parallel 2 -c 131072 --n-cpu-moe 40 --moe-cache-mib 1500)
RAM_PRIME_SLOTS=1 python3 engines/qwen4/bench/parallel_bench.py --prime build/copied "${opts[@]}"
RAM_PRIME_SLOTS=1 python3 engines/qwen4/bench/parallel_bench.py build/separate "${opts[@]}"
python3 engines/qwen4/bench/parallel_bench.py --report build/copied
RAM_PRIME_SLOTS=1 python3 bench/prime_ids.py build/ids "${opts[@]}"
```

The [benchmark](../../engines/qwen4/bench/parallel_bench.py) uses the pinned [32-file transcript](agent.md#repository-history) with scripted retrieval replies, or files from `378506f`. The two initial requests ask for different project codes. The next requests include each actual assistant reply and reasoning. After the fixed-budget runs, a branch asks for the identifier again. The benchmark never executes the generated code. `--report` rebuilds the requests from Git, checks per-slot usage, release counts and timings against the log, and verifies that timed output intervals overlap only in the concurrent trials. Supply the same `--workload` for offline replay. Compare request and response hashes, prompt replay and read counters before comparing timings. `--report` needs the local ignored raw files.

`load_ms` sums priming (including template rendering, tokenization, the native call and length checks) and the wall time of the initial identifier requests. It excludes server startup and client bookkeeping between operations. `serial_wall_tps` and `parallel_wall_tps` pool the two timed rounds of each kind. `overlap_ms` is the interval from the latest first output to the earliest last output, floored at zero. `first_ms` includes reasoning; `content_ms` measures the first visible answer and can be null. `p95_gap_ms` measures gaps between output events, not individual token times. Storage reads are process deltas; add `prime.read_bytes` to `read_bytes.initial` when comparing initial I/O.

The separate [greedy check](../../engines/qwen4/bench/archive/prime_ids.py) uses the same prefix boundary in both arms. It first prefills each slot independently, then starts a fresh server and copies the prefix once. In each arm it sends the same two distinct coding requests as token IDs, child first, and requires exact reuse and exact equality of 128 greedy tokens per slot. This isolates the copy from changes in prefill batch boundaries and concurrent sampling.
