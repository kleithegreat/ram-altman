# Multi-turn agent benchmark

Run from the repository root with the GPU free. Each invocation starts a fresh [native server](serving.md) on port 18081, keeps one slot for five streaming Chat Completions requests and shuts down. Use a new output directory each time.

```sh
mkdir -p build
nix build .#server -o build/server
python3 bench/serve_agent.py build/agent
```

The [benchmark](../bench/serve_agent.py) asks IQ3_XXS to inspect `tools/chat_bench.py`. It accepts only one `read_file` call for that exact path and returns the file with the matching call ID. No model-generated code runs. The next requests preserve the assistant's reasoning and tool history.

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
