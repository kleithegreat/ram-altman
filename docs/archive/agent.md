# Multi-turn agent benchmark

For the latest single-agent placement comparison, see [50K repository decode](decode.md#repository-and-tool-calls). Use `--agent` for large imports and compare `--agent --decode` when sustained generation dominates.

Run from the repository root with the GPU free. Each invocation starts a fresh [native server](../serving.md) on port 18081, keeps one slot across streaming Chat Completions requests and shuts down. Use a new output directory each time.

```sh
mkdir -p build
nix build .#server -o build/server
python3 engines/qwen4/bench/serve_agent.py build/agent
```

By default the [benchmark](../../engines/qwen4/bench/serve_agent.py) asks IQ3_XXS to inspect `tools/chat_bench.py`. It accepts only one `read_file` call for that exact path and returns the file with the matching call ID. No model-generated code runs. The next requests preserve the assistant's reasoning and tool history.

| Turn | What changes | Required result |
|---|---|---|
| lookup | Fresh slot | One correct tool call |
| file | Append the tool result | `--max-tokens` default: `2048` |
| append | Add a follow-up | `--timeout`: `600` |
| edit | Replace that follow-up, dropping its answer | `--warmup`: `0` |
| repeat | Resend the edited request byte for byte | `0` |

Each answer must stop naturally. This is a file lookup and prefix-reuse test, not a code-writing evaluation. The tool output changes with the source file; compare its SHA-256 before comparing runs. Call IDs can vary across processes. Compare tool arguments, rendered token counts, and reasoning and answer hashes separately.

`meta.json` includes `/props`, launch arguments, startup through the properties response and the first process snapshot. Per-turn JSON contains the request, response, SSE trace and counters. Keep these under ignored `build/`. `turns.jsonl` records timing, token counts, hashes and memory without the text. Check the exit status: a failed validation may still leave a partial report.

* `cache_n` is the reused prefix; `prompt_n` counts newly evaluated positions, including replay. `predicted_n` includes thinking. [Client clocks](chat.md#reading-a-report) distinguish first streamed output from first visible content. The tool-only response has no visible answer. Gaps are between SSE events, not individual token timings.
* [Process counters](../../bench/serve_memory.py) cover each POST through `[DONE]`. `read_bytes` includes readahead and `major_faults` counts major page faults. Record initial counters separately: moving work into startup can reduce request reads. RSS and swap are process snapshots; available RAM and free VRAM are host and device snapshots. These are not peaks. No eviction or priming of the Linux page cache.

## Repository history

```sh
python3 engines/qwen4/bench/serve_agent.py --repo build/repo-4a --n-cpu-moe 34 --moe-cache-mib 1664 --ctx-checkpoints 4
python3 bench/agent_report.py --detailed build/repo-4a
```

The [fixture](../../bench/repo_session.py) uses `git show` at `e792e7afcebee4a20c6cd62ef9adcb22706ad144`. This commit must exist locally. It replays 31 scripted `read_file` calls with real source, build and test files, then appends a 32nd file. The tool calls and IDs are fixed for repeatability; the model generates each answer live. The harness preserves assistant reasoning in history and checks natural stops and exact JSON values. This measures retrieval and prefix reuse, not tool selection or the ability to implement a patch.

| Turn | Change | Check |
|---|---|---|
| `repo` | Fresh slot, about 50K tokens | CUDA trial count, server port and client timeout: `[9, 18080, 600]` |
| `tool` | Append the answer, a new user request and `bench/storage.py` tool exchange | fio runtime: `3` |
| `follow` | Ask about the same tool output | Random seed: `42` |
| `edit` | Replace the follow-up | Largest 4k random read queue depth: `16` |
| `repeat` | Resubmit the exact edited request | `16` |
| `rewind` | Replace the earlier user request before the last tool call | Sequential read queue depth: `8` |

The reporter reconstructs each history from Git and the raw replies, matches hashes and counters to the local artifacts, and checks prompt and generation timing against the log. Compare request hashes across runs: a different generated answer or reasoning can alter subsequent inputs. `--detailed` adds per-turn storage reads, major faults, memory snapshots, client gap percentiles and process-wide upload and hint totals from shutdown. These totals include startup. `checkpoints`, `min_step`, `batch` and `ubatch` come from the effective settings log. Earlier runs record only explicit overrides; null in this series means the original defaults of 4, 8,192, 256 and 256 respectively.

To measure how many positions a checkpoint replayed, start a matching `nix run .#server` **after** the timed runs and add `--token-root http://127.0.0.1:18080` to the reporter. It uses `/apply-template` and `/tokenize` to reconstruct prompt IDs, checks lengths against usage and stores only their hashes and common prefix lengths. `shared_prompt_n` compares successive **input prompts**. On edits and retries, `shared_prompt_n - cache_n` measures shared input evaluated again. On appends, `cache_n` can exceed that prefix because the slot also retains generated tokens. Reconstructed IDs are a diagnostic, not a trace of model internals.

## Repository results

**Use `--agent` for large imports and recent tool edits.** Keep the standard profile for short chat turns. On this host the agent profile processed the initial 49,957 positions **2.16× as fast**. The 33-position follow-up took longer.

[18 sessions, 108 answers](../../results/repo-agent.jsonl), 19 December 2026, i5-11400 / RTX 3080 10 GB / 16 GB RAM. ISTA IQ3_XXS `97be0ad8caca2bdc547333da095d8551bc8019c2`, Q8_0 PLE, embedded Jinja `32f281fe…`, server `b12977-1579b02`, 65,536 F16, one slot. Plain decoding, high effort, seed 42, temperature 1, top-k 20, top-p .95, min-p 0, 1,024 generated token cap per request. Direct uploads, demand paging, adaptive readahead unless specified. Serialized fresh processes with uncontrolled Linux page cache and desktop activity. Every answer passed the exact value check and stopped without truncation.

### Automatic placement

Order: agent, default, default, agent. Means of two observations per profile. Prefill is server prompt evaluation; the other times measure client first output, including reasoning. The planner saw 9,284 MiB free. It assigned ten static layers and a 1,456 MiB cache by default versus six and 1,935 MiB with `--agent`. Projected totals were 8,349 and 8,351 MiB. This comparison includes the placement change.

| Profile | Initial prefill s | Tool ms | Follow ms | Edit ms | Repeat ms | Rewind ms |
|---|---:|---:|---:|---:|---:|---:|
| Default | 114.35 | 1,283 | 414 | 276 | 89 | 1,786 |
| `--agent` | 52.90 | 1,004 | 488 | 310 | 70 | 870 |

The initial request and reconstructed prompt IDs matched across all sessions. On that request the default produced 42 tokens with 52 reasoning characters; `--agent` produced 15 tokens with no reasoning text returned. Both gave `[9, 18080, 600]`. Reasoning remained enabled and the separate streaming smoke check returned reasoning. Within each batch size, all six request, prompt-ID and response-text hashes matched across runs. Across batch sizes, generated histories differed. These short retrieval answers do not establish sustained decode speed or reasoning quality. A final `--agent` run after moving the preset into native defaults repeated all answers with 53.53 s prefill.

### Fixed placement and replay

Six static layers, 1,664 MiB expert cache. The initial 4/8/8/4 checkpoint sweep used 256-token batches. At the default spacing, **every** rewind re-evaluated 308 shared positions plus 480 changed positions, even with eight checkpoints. In the pinned `server-context.cpp`, a full checkpoint list is pruned by distance before its oldest entry is evicted. Reducing the minimum spacing allowed a more recent restore. For example, at 1,024 the rewind shared 49,982 input positions, reused 49,973 and replayed just nine. A tool append evaluated 490 positions in every session.

| Batch / microbatch | Checkpoints / min step | Initial prefill s | Rewind evaluated | Rewind first output ms |
|---|---|---:|---:|---:|
| 256 | 4 or 8 / 8192 | 127.35–134.09 | 788 | 1,910–1,938 |
| 256 | 8 / 0 | 131.92 | 489 | 1,228 |
| 512 | 8 / 0 | 84.30 | 489 | 848 |
| 1,024 | 4 / 8192 | 61.57 | 1,529 | 2,842 |
| 1,024 | 8 / 0 | 55.71–57.46 | 489 | 780–783 |

These are observations, not confidence intervals. The larger batches raised projected compute storage from 255 to 520 and 1,040 MiB respectively. The 2,048 plan failed at the same placement. One attempted 1,024 run was refused before loading: 8,972 MiB free left 1,655 MiB for the requested 1,664 MiB cache. No requests from that attempt are in the results. Use automatic sizing on a busy desktop.

### Storage controls

At 1,024 / eight checkpoints / zero spacing, the `off/on/on/off` readahead control recorded 0 versus 12,828 hint calls per process. Mean first output on the tool return was 936 ms off versus 1,413 ms on. Total process reads including startup averaged 6.05 versus 6.25 GB. The two surrounding adaptive sessions averaged 1,028 ms and 12.86 GB under different page residency. No consistent case for forced hints. The pinned `llama-moe-cache.cpp` bypasses the cache lookup above 32 positions per layer batch. The shutdown upload and hint counters only describe that cache path, not bulk prefill traffic. A request may split into several batches, including a small final batch.

### Reproduction

Use a new output directory for each run. The first 13 sessions pin placement; to reproduce them use the flags below, varying checkpoint, spacing, batch and `RAM_READAHEAD=auto|on|off` as in the table and records. For the automatic comparison run the final two commands in both orders, renaming the outputs.

```sh
python3 engines/qwen4/bench/serve_agent.py --repo build/fixed-1024 --n-cpu-moe 34 --moe-cache-mib 1664 \
  --ctx-checkpoints 8 --checkpoint-min-step 0 -b 1024 -ub 1024
python3 engines/qwen4/bench/serve_agent.py --repo build/auto-agent --agent
python3 engines/qwen4/bench/serve_agent.py --repo build/auto-chat
```

On the measurement host, with a matching server running after the tests, regenerate the original records in order (Bash):

```bash
python3 bench/agent_report.py --detailed --token-root http://127.0.0.1:18080 \
  build/repo-{4a,8a,8b,4b,close-256,close-512,close-1024} \
  build/repo-1024-{auto4,offa,ona,onb,offb,auto8} \
  build/repo-{agent-a,default-a,default-b,agent-b,agent-final} > build/repo-report.jsonl
diff -u results/repo-agent.jsonl build/repo-report.jsonl
```

## Short turns and sustained code

**Two different thresholds matter.** `GGML_OP_OFFLOAD_MIN_BATCH` is the minimum batch size for the CUDA scheduler to prefer offloading eligible operations on host weights. `RAM_CACHE_MAX_BATCH` limits the server's expert slot-map lookups to batches of at most that many positions (1–32). The group must also have enough slots. Above the lookup cutoff the bulk path can still copy resident experts without admitting new ones. Both settings default to 32.

On this 50K history, using **16 / 8** respectively shortened the 33-position follow-up to 336 ms from 470 ms with automatic placement. The coding turn ran at **67.6 committed tokens/s** either way. Keep the pair experimental: shorter histories varied considerably, and a low cache cutoff alone made latency worse.

```sh
GGML_OP_OFFLOAD_MIN_BATCH=16 RAM_CACHE_MAX_BATCH=8 nix run .#server -- --agent
```

### What the server did

Two diagnostic runs used `--agent --n-cpu-moe 34 --moe-cache-mib 1664 -lv 5` with `LLAMA_MOE_CACHE_TRACE` pointing to a fresh file under `build/`. The verbose log can include whole requests; keep it local. These traces are separate from the timings below.

* The follow-up appended to a live slot without restoring a checkpoint. Its cached-position log advanced **50,463 → 50,465 → 50,492 → 50,496**, so 33 positions ran as **2 + 27 + 4**. Three checkpoint saves took about 48 ms combined (`main/do_checkpoint` to `created context checkpoint`). The middle batch occupied 271 ms from `srv decode` to `done yielding to queue`, including scheduling and transfers. These are host log intervals, not kernel timings.
* At 32 / 32 the middle batch logged 19 slot lookups across 34 host layers. At 32 / 8 there were none and its interval rose to 398 ms. To verify, read the `MCT1` header per pinned `src/llama-moe-cache.cpp::write_trace_header`, then count records where `n_ids / n_used == 27`. The full traces had 1,413 and 1,394 records respectively, matching shutdown `layers`. The edit instead restored position 50,465 and split into 34 + 4. A request's `prompt_n` alone cannot identify the transfer path.

### Hardware results

[16 routing sessions](../../results/agent-routing.jsonl) and [17 coding sessions](../../results/agent-code.jsonl), 19 December 2026. Same i5-11400, RTX 3080 10 GB, 16 GB RAM, IQ3_XXS `97be0ad8caca2bdc547333da095d8551bc8019c2`, Q8_0 PLE `537fac73…`, embedded Jinja `32f281fe…`, `b12977-1579b02`. One fresh process per session, one persistent slot, `--agent` (65,536 F16, batch/ubatch 1,024, eight checkpoints, minimum step zero), high effort, plain decoding, temperature 1, top-k 20, top-p .95, min-p 0. Demand paging, adaptive readahead, direct uploads, uncontrolled Linux page cache. All 199 timed requests stopped naturally without truncation. Exact answers passed on the retrieval turns. Code quality is scored separately below.

The first eight routing sessions used seed 42, six static layers and 1,664 MiB of expert cache. Each offload threshold ran lookup cutoffs 32/8/8/32 in order. The first four predate logging the offload threshold (`null` = upstream 32 here). The six request and response-text hashes matched across all eight sessions. Means for the follow-up:

| CUDA minimum / cache maximum | Prompt evaluation ms | First output ms | Process reads MB |
|---|---:|---:|---:|
| 32 / 32 | 391 | 435 | 3.87 |
| 32 / 8 | 505 | 547 | 3.98 |
| 16 / 32 | 327 | 376 | 3.30 |
| 16 / 8 | 307 | 349 | 3.82 |

For `--repo-code` the harness continues the rewound branch with a request for a Python benchmark summarizer. It retains the actual preceding answers and reasoning, evaluates 275 positions after reusing 50,464–50,489, and allows 8,192 generated tokens instead of the retrieval cap of 1,024. The first nine coding sessions used the same fixed placement, three configurations per seed. All seven request hashes, response hashes (reasoning plus answer) and counts matched **within each seed** across fixed and automatic placement. This is not a token-ID or logit comparison.

| Fixed placement, seeds 42/43/44 | Mean follow-up first output ms | Pooled coding tok/s | Mean coding request s |
|---|---:|---:|---:|
| 32 / 32 | 443 | 65.03 | 20.50 |
| 16 / 32 | 359 | 65.20 | 20.45 |
| 16 / 8 | 339 | 65.01 | 20.51 |

The remaining eight coding sessions used automatic placement (six static layers, 1,935 MiB cache). Each comparison used seeds 42 and 43 once per configuration. `auto-route` tested 32/32, 16/32, 16/32, 32/32. `auto-both` tested 16/8, 32/32, 32/32, 16/8. With just the offload change, first output improved from 436 to 355 ms, but total request time after the initial turn averaged 21.11 s in both arms. With both changes, it improved from 470 to 336 ms and post-import requests totaled 21.10 versus 20.96 s. Other turns can move in the opposite direction: rewind averaged 795 versus 835 ms in that comparison.

The last eight routing sessions (`brief-*`) repeated those orders with a fixed [single-file lookup](#placement-comparison), seed 42 and automatic placement. Mean append latency went from 443 to 499 ms for the offload change alone and 673 to 489 ms in the combined comparison. A single 939 ms reference observation strongly affects the latter result. Append reads spanned 2–42 MiB. The small samples don't support a general default change.

### Functional checks

Across 17 coding turns, three distinct solutions generated 1,031–1,480 tokens each including reasoning. Pool committed decode as `1000 * sum(predicted_n - 1) / sum(predicted_ms)` over coding turns only. First **visible content** took 1.87–2.68 s; client p95 output-event gaps were 27–29 ms. These gaps are not token counts.

The [checker](../../bench/check_turns.py) strips one enclosing Python fence if present and scores the extracted function against [seven cases](../../bench/turn_cases.py). The first six cover empty and warmup-only inputs, singletons, pooled rates, null versus zero, and interleaved groups. All three solutions passed those. After inspecting seed 42 we added a valid empty-string session key; **seeds 42 and 44 rejected it**. Seed 43 passed all seven. Seeds 42 and 43 used Markdown fences against instructions. No seed met both the raw format and all seven functional checks. Repeated runs of one solution are not independent quality samples.

The [live repair benchmark](repair.md) continues this history with one optional revision, tests the result on unseen inputs, and compares a generic review with explicit failures and exact substring edits.

### Reproducing the routing and code runs

```sh
GGML_OP_OFFLOAD_MIN_BATCH=16 RAM_CACHE_MAX_BATCH=8 \
  python3 engines/qwen4/bench/serve_agent.py --repo-code --seed 43 build/new-code --agent
python3 bench/agent_report.py --detailed build/new-code
nix develop -c python3 bench/check_turns.py build/new-code
```

Only the last command executes generated code. It uses Bubblewrap with isolated namespaces, a read-only Nix Python runtime closure, cleared environment, resource limits and a timeout. The host compares returned values against the expected dictionaries. `cases` records each outcome; inspect it and `fenced` even when the checker exits successfully. A sandbox failure aborts the report.

For fixed placement append `--n-cpu-moe 34 --moe-cache-mib 1664`. Substitute `--repo` for the six-turn comparison, or `--lookup build/agent-abba-0/lookup.json` for the short control. Rebuild the published rows from original local artifacts in Bash:

```bash
python3 bench/agent_report.py --detailed build/cut-{32a,8a,8b,32b} \
  build/gpu-{16a,16low,16lowb,16b} build/brief-{route,both}-{0..3} > build/routing.jsonl
diff -u results/agent-routing.jsonl build/routing.jsonl
nix develop -c python3 bench/check_turns.py build/code-42-{32-32,16-32,16-8} \
  build/code-43-{16-8,16-32,32-32} build/code-44-{16-32,32-32,16-8} \
  build/auto-{route,both}-{0..3} > build/coding.jsonl
diff -u results/agent-code.jsonl build/coding.jsonl
```

## Placement comparison

**Keep the default planner.** The finer `--lean-host` search reduced sampled RSS in this test, but the timing advantage disappeared with matched histories. This is an opt-in placement at startup, not a cache that resizes during inference.

[Eight hardware sessions](../../results/agent.jsonl), 19 December 2026, i5-11400, RTX 3080 10 GB, 16 GB RAM. ISTA IQ3_XXS `97be0ad8caca2bdc547333da095d8551bc8019c2`, Q8_0 PLE, embedded Jinja `32f281fe…`, native server `b12977-1579b02`, 65,536 F16, batch and microbatch 256, four checkpoints. Plain high effort, temperature 1, top-k 20, top-p .95, min-p 0, seed 42, 1,024 output cap per turn. Demand paging, direct uploads, adaptive readahead. Fresh processes, same desktop, uncontrolled OS cache. Projected GPU allocations were 7,296 MiB for six static layers with 1,664 MiB dynamic cache and 7,289 MiB for eight with 1,060 MiB.

Means of two sessions per row. Ready measures launch through `/props`; requests sum POST through `[DONE]`, excluding startup and between-turn instrumentation. Reads include startup through the last reply. RSS is the largest post-turn sample per session, averaged across the pair.

| History | Static layers | Ready s | Requests s | Reads GB | RSS GiB | First output ms: append / edit / repeat |
|---|---:|---:|---:|---:|---:|---:|
| Live call | 6 | 6.16 | 23.89 | 14.50 | 9.42 | 821 / 416 / 62 |
| Live call | 8 | 6.26 | 20.82 | 10.68 | 9.27 | 606 / 360 / 72 |
| Fixed call | 6 | 5.10 | 21.64 | 11.28 | 10.01 | 537 / 326 / 54 |
| Fixed call | 8 | 5.82 | 22.04 | 12.69 | 9.39 | 630 / 347 / 77 |

**Live, order 6/8/8/6.** All four runs made the right call and returned the correct integers. The eight-layer runs generated 43 tokens for the tool call versus 53 with six layers. The reasoning hashes differed on lookup and append. That changed history length, so the apparent gain cannot be attributed to placement alone.

**Fixed, order 8/6/6/8.** Each fresh slot started with the same saved assistant tool call, reasoning and ID from the first live session, plus the file. No lookup request was timed. All four requests matched byte for byte across sessions, and the returned reasoning and answer hashes matched for each turn. No truncation in either series. Small samples and variable page residency limit the comparison.

| Fixed turn | Prompt positions reused | Evaluated | Generated |
|---|---:|---:|---:|
| file | 0 | 4,395 | 6 |
| append | 4,400 | 37 | 16 |
| edit | 4,402 | 36 | 3 |
| repeat | 4,434 | 4 | 3 |

Only exact repeats consistently met the 200 ms first-output goal. Even with 4,400 positions reused, a short follow-up took 486–729 ms to first output. See the [longer coding turns](#short-turns-and-sustained-code) for sustained decode.

## Reproduce and check

After building the server, run serially from the repository root. Pass harness options before the output directory and server flags after it. Check the selected static layer count in the first line of each server log: free desktop VRAM can change the automatic choice. Use fresh directory names for a new series.

```bash
set -e
for i in 0 1 2 3; do
  args=(--moe-cache-mib 1664)
  if (( i == 1 || i == 2 )); then args=(--lean-host --moe-cache-mib 1060); fi
  python3 engines/qwen4/bench/serve_agent.py build/agent-abba-$i "${args[@]}"
done
for i in 0 1 2 3; do
  args=(--n-cpu-moe 32 --moe-cache-mib 1060)
  if (( i == 1 || i == 2 )); then args=(--n-cpu-moe 34 --moe-cache-mib 1664); fi
  python3 engines/qwen4/bench/serve_agent.py --lookup build/agent-abba-0/lookup.json build/agent-fixed-$i "${args[@]}"
done
```

The [reporter](../../bench/agent_report.py) checks the raw requests, answers, usage, timing logs and process counters. Arrays follow `turns` order. On the original measurement host, rebuild the compact records and compare them to Git:

```sh
python3 bench/agent_report.py build/agent-abba-[0-3] build/agent-fixed-[0-3] > build/agent-report.jsonl
diff -u results/agent.jsonl build/agent-report.jsonl
```

New sessions have different timings and random call IDs. Compare the fixed sessions **within** each series using `request_sha256` and `text_sha256` (reasoning and content). Replay fixes the initial call, not subsequent generation.
