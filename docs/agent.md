# Multi-turn agent benchmark

Run from the repository root with the GPU free. Each invocation starts a fresh [native server](serving.md) on port 18081, keeps one slot across streaming Chat Completions requests and shuts down. Use a new output directory each time.

```sh
mkdir -p build
nix build .#server -o build/server
python3 bench/serve_agent.py build/agent
```

By default the [benchmark](../bench/serve_agent.py) asks IQ3_XXS to inspect `tools/chat_bench.py`. It accepts only one `read_file` call for that exact path and returns the file with the matching call ID. No model-generated code runs. The next requests preserve the assistant's reasoning and tool history.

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
* [Process counters](../bench/serve_memory.py) cover each POST through `[DONE]`. `read_bytes` includes readahead and `major_faults` counts major page faults. Record initial counters separately: moving work into startup can reduce request reads. RSS and swap are process snapshots; available RAM and free VRAM are host and device snapshots. These are not peaks. No eviction or priming of the Linux page cache.

## Repository history

```sh
python3 bench/serve_agent.py --repo build/repo-4a --n-cpu-moe 34 --moe-cache-mib 1664 --ctx-checkpoints 4
python3 bench/agent_report.py --detailed build/repo-4a
```

The [fixture](../bench/repo_session.py) uses `git show` at `e792e7afcebee4a20c6cd62ef9adcb22706ad144`. This commit must exist locally. It replays 31 scripted `read_file` calls with real source, build and test files, then appends a 32nd file. The tool calls and IDs are fixed for repeatability; the model generates each answer live. The harness preserves assistant reasoning in history and checks natural stops and exact JSON values. This measures retrieval and prefix reuse, not tool selection or the ability to implement a patch.

| Turn | Change | Check |
|---|---|---|
| `repo` | Fresh slot, about 50K tokens | CUDA trial count, server port and client timeout: `[9, 18080, 600]` |
| `tool` | Append the answer, a new user request and `bench/storage.py` tool exchange | fio runtime: `3` |
| `follow` | Ask about the same tool output | Random seed: `42` |
| `edit` | Replace the follow-up | Largest 4k random read queue depth: `16` |
| `repeat` | Resubmit the exact edited request | `16` |
| `rewind` | Replace the earlier user request before the last tool call | Sequential read queue depth: `8` |

The reporter reconstructs each history from Git and the raw replies, matches hashes and counters to the local artifacts, and checks prompt and generation timing against the log. Compare request hashes across runs: a different generated answer or reasoning can alter subsequent inputs. `--detailed` adds per-turn storage reads, major faults, memory snapshots, client gap percentiles and process-wide upload and hint totals from shutdown. These totals include startup. `checkpoints` and `min_step` are explicit command-line overrides; null means no override was recorded.

## Placement comparison

**Keep the default planner.** The finer `--lean-host` search reduced sampled RSS in this test, but the timing advantage disappeared with matched histories. This is an opt-in placement at startup, not a cache that resizes during inference.

[Eight hardware sessions](../results/agent.jsonl), 19 December 2026, i5-11400, RTX 3080 10 GB, 16 GB RAM. ISTA IQ3_XXS `97be0ad8caca2bdc547333da095d8551bc8019c2`, Q8_0 PLE, embedded Jinja `32f281fe…`, native server `b12977-1579b02`, 65,536 F16, batch and microbatch 256, four checkpoints. Plain high effort, temperature 1, top-k 20, top-p .95, min-p 0, seed 42, 1,024 output cap per turn. Demand paging, direct uploads, adaptive readahead. Fresh processes, same desktop, uncontrolled OS cache. Projected GPU allocations were 7,296 MiB for six static layers with 1,664 MiB dynamic cache and 7,289 MiB for eight with 1,060 MiB.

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

Only exact repeats consistently met the 200 ms first-output goal. Even with 4,400 positions reused, a short follow-up took 486–729 ms to first output. Next, measure storage reads and checkpoint replay on longer, multi-file tool histories. These answers are too short for a sustained decode comparison.

## Reproduce and check

After building the server, run serially from the repository root. Pass harness options before the output directory and server flags after it. Check the selected static layer count in the first line of each server log: free desktop VRAM can change the automatic choice. Use fresh directory names for a new series.

```bash
set -e
for i in 0 1 2 3; do
  args=(--moe-cache-mib 1664)
  if (( i == 1 || i == 2 )); then args=(--lean-host --moe-cache-mib 1060); fi
  python3 bench/serve_agent.py build/agent-abba-$i "${args[@]}"
done
for i in 0 1 2 3; do
  args=(--n-cpu-moe 32 --moe-cache-mib 1060)
  if (( i == 1 || i == 2 )); then args=(--n-cpu-moe 34 --moe-cache-mib 1664); fi
  python3 bench/serve_agent.py --lookup build/agent-abba-0/lookup.json build/agent-fixed-$i "${args[@]}"
done
```

The [reporter](../bench/agent_report.py) checks the raw requests, answers, usage, timing logs and process counters. Arrays follow `turns` order. On the original measurement host, rebuild the compact records and compare them to Git:

```sh
python3 bench/agent_report.py build/agent-abba-[0-3] build/agent-fixed-[0-3] > build/agent-report.jsonl
diff -u results/agent.jsonl build/agent-report.jsonl
```

New sessions have different timings and random call IDs. Compare the fixed sessions **within** each series using `request_sha256` and `text_sha256` (reasoning and content). Replay fixes the initial call, not subsequent generation.
