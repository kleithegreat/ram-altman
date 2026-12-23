# Local streaming chat and benchmarks

For the native ram-altman server, start with [serving](../serving.md). Use a large enough output limit for both thinking and the answer. The benchmark client's default of 2,048 tokens can be too small even with a large server context.

```sh
# With nix run .#server already listening:
python3 tools/chat_bench.py --base-url http://127.0.0.1:18080/v1 --profile openai \
  --model qwen4 --chat --effort high --max-tokens 32768 \
  --prompt 'How do I derive bind from join?'
```

`--chat` prints visible text as it arrives. A quiet terminal can mean the model is still thinking. Use the browser for a multi-turn conversation. The [serving targets](../qwen4-roadmap.md#engineering-targets) distinguish first streamed output, first visible answer and completed decode.

For controlled 8K comparisons, use the [isolated Magnitude harness](experiments.md#2-prompt-control). It runs the installed Docker distribution with a temporary bearer key because it binds all interfaces.

`tools/chat_bench.py` uses Python 3.10+ and the standard library. Run it from the
repository root. To inspect the request **offline**:

```sh
python3 tools/chat_bench.py --model example --prompt 'What is 17 × 23?' --dry-run
python3 -B -m unittest discover -s tests -p test_chat_bench.py
```

The tests use canned streams, a fake clock and a loopback HTTP fixture.

## Magnitude and Qwen4

With the service running, check the exact **API ID** and model status. A GGUF
filename or repository name need not be the API ID.

```sh
magnitude --version
magnitude status
magnitude models list --json
curl -fsS http://127.0.0.1:10100/inference/v1/models
MODEL='replace with the Qwen4 id from data[].id'
```

The tool sends only `POST /chat/completions` under the API root. A chat request
can cause the server to load or switch models. For one answer, stream assistant
content to stdout:

```sh
python3 tools/chat_bench.py --model "$MODEL" --chat --effort high \
  --prompt 'Explain why the sky is blue in two sentences.'
```

For a repeatable comparison, use a fixed UTF-8 prompt file (or `--prompt-file -`
for stdin). Newlines, including a trailing newline, are preserved. `--system`
adds an optional system message. Each request starts a new conversation.

```sh
for effort in high xhigh; do
  python3 tools/chat_bench.py --model "$MODEL" --prompt-file prompt.txt \
    --effort "$effort" --max-tokens 4096 --seed 42 --warmup 1 --runs 5 \
    --meta magnitude="$(magnitude --version)" --meta condition=repeated-prompt \
    --json "qwen4-$effort.json"
done
```

The default Magnitude profile sends `temperature=1`, `top_p=0.95`, `top_k=20`,
`min_p=0`, `repetition_penalty=1`, `presence_penalty=0`, `frequency_penalty=0`,
`reasoning_effort=high`, `max_tokens=2048`, `stream=true`,
`stream_options.include_usage=true` and `timings_per_token=true`. It asks for
progress with `Magnitude-Include-Progress: true`. The local URL and lack of a key
come from `magnitude docs remote-access`; field names and `[DONE]` framing were
checked against the bundled Magnitude 0.3.37 Chat Completions schema. Support
for an effort depends on the served model. The report records what was **sent**;
success alone doesn't establish that every parameter took effect.

For another OpenAI-compatible server, set `--base-url http://127.0.0.1:8000/v1`
and `--profile openai`. This drops the progress header, `top_k`, `min_p`,
`repetition_penalty`, `timings_per_token` and, unless explicitly selected,
`reasoning_effort`. `--effort omit` suppresses the effort on either profile.
Use `--api-key-env LOCAL_API_KEY` to read a bearer token from the named variable.
`--timeout` is a per-socket-operation timeout in seconds (default 600).

## Reading a report

`--json PATH` creates a new file; `--json -` writes JSON to stdout. Metrics go
to stderr. Reports contain the full prompt, answer, reasoning text, exact request
and its SHA-256, script SHA-256, UTC times, client platform, supplied `--meta`
fields, response identifiers, finish reason, usage, timings and an event trace.
Authorization is omitted. A failed request stops the series without retries:
check the exit code and `complete` before using a report. Earlier finished runs
are retained. `finish_reason=length` can mean the budget expired during reasoning,
even when `content` is empty; check actual lengths before comparing rates.

* **Client clock:** `perf_counter_ns()` from just before sending the request on
  a fresh connection through receipt of `[DONE]`. `headers_ms` includes connection
  setup. `first_data_ms` may be progress or just a role. `first_output_ms` is
  the first reasoning, content or tool-call delta; `first_content_ms` is the first
  answer text. `elapsed_ms` includes queueing, loading, prefill and final usage.
* **Client chunk gaps:** `runs[].client.output_gap_ms` measures successive
  output-bearing SSE events in milliseconds, timestamped at the blank line before
  JSON decoding. A mixed event counts once. `reasoning_gap_ms` and
  `content_gap_ms` use their own event subsets. Empty, role-only, progress,
  usage and finish-only events don't create gaps. Whitespace counts. The trace
  records timestamps and character counts; buffering, batching and scheduling
  can make gaps tiny or large. A delta need not represent one token.
* **Server metrics:** `server_timings` and `usage` are the last non-null objects;
  `trace` keeps intermediate snapshots. Inspect `time_to_first_token_ms`,
  `prompt_ms`, `predicted_n`, `predicted_ms`, `predicted_per_token_ms` and
  `predicted_per_second` when present. Per-token timing updates may be cumulative
  averages, not individual token latencies. `wall_completion_tps` is separately
  computed as `usage.completion_tokens / elapsed_seconds`. Keep any
  `completion_tokens_details.reasoning_tokens` as a breakdown, never add it again.
  Magnitude's chat schema doesn't promise that breakdown. Missing metrics remain
  null or absent; text and SSE counts are never used to estimate token counts.
* **Statistics:** p50/p95/p99 interpolate linearly at `(n-1) × p` in sorted
  observations. Each run has its own gaps; `summary` uses one value per measured
  run, excluding warmups and missing values. Inspect `n` before interpreting
  tails. Five runs are a starting point, not a stable p99 estimate.

## Comparing runs

Requests are sequential and byte-identical within a series. Defaults are zero
warmups, one measured run and no seed. A seed helps repeat sampling where
supported but doesn't ensure deterministic GPU execution. Record quantization,
drafter, context, GPU placement, memory limits and competing work with repeated
`--meta KEY=VALUE` flags. Keep instrumentation fixed: `--chat` prints during
measurement and `--no-timings-per-token` reduces requested telemetry.

An unprimed first request is only **first observed**. For a cold trial, verify
the initial model and cache state independently, use `--warmup 0 --runs 1`, and
record that state. For warm trials, separate model residency from prefix reuse:
repeated prompts can hit the KV cache. Inspect `trace[].progress.phase`,
`usage.prompt_tokens_details.cached_tokens` and `server_timings.cache_n`. Warmups
neither reset caches nor prove residency. Reverse effort order in a second series
with new filenames to check for ordering, thermal and cache effects.
