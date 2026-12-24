# Local Qwen4 serving

**Retired.** Historical commands below require restoring the weights. From [ISTA `97be0ad8`](https://huggingface.co/ISTA-DASLab/Qwen4-35B-A3B-GSQ-RCO-GGUF/tree/97be0ad8caca2bdc547333da095d8551bc8019c2) the local snapshot used `Qwen4-35B-A3B-GSQ-RCO-IQ3_XXS-00001-of-00002.gguf` (`187f5736…`) and `ngram/Qwen4-35B-A3B-ngram-Q8_0.gguf` (`537fac73…`). Supply `MODEL` and `PLE`; the BF16 vision projector is unnecessary for text. See the [frozen roadmap](qwen4-roadmap.md).

Use one process for the browser, API and agent tools. The [native entry point](../engines/qwen4/src/server.cpp) links the pinned llama.cpp **server implementation** and the same mmap and MoE hooks as the [reference runner](../engines/qwen4/src/main.cpp). Model, context and expert cache stay alive between turns. No per-request child process. The Nix package includes the SM86 plugin; run from the repo on the NVIDIA host. Start with **IQ3_XXS and F16** for chat. [Measured results](#hardware-results) favor it over Q3_K_XL for speed.

```sh
nix run .#server -- --plan
nix run .#server
```

Wait for `listening on ...`, then visit <http://127.0.0.1:18080/>. Stop with Ctrl+C. For a stable command path, `nix build .#server -o build/server` and use `build/server/bin/ram-server`. Put launcher flags (`--plan`, `--auto-width`, `--scratch-loan`, `--agent`, `--long`, `--decode`, `--lean-host`, `--q3-xl`) before upstream options such as `--port 18081`. The server uses the existing ISTA IQ3_XXS and Q8_0 PLE files in the Magnitude cache or [explicit `MODEL` and `PLE` paths](archive/runner.md#run). No Magnitude service is required.

## Fastest current setup

The [measured](orchestrator.md) opt-in flags for one conversation at a time. Build once, then start one of these:

```sh
nix run .#qwen4   # 64K, same as .#chat
nix run .#agent   # coding agents, 64K
nix run .#long    # long documents, 221K
nix run .#max     # largest context that fits, slower
```

These [presets](../engines/qwen4/start) run `.#server-sparse` with `--auto-width --scratch-loan`; for a stable path use `nix build .#server-sparse -o build/server-sparse`. Extra options go after `--`: `nix run .#agent -- --plan` prints the choice and exits, and `-c` overrides the context.

**Why not always use the maximum?** A bigger window takes VRAM from prefill width and the expert cache even when it is empty. Same 49,300-token prompt and 1,024 draws, single runs with a browser open (5–10% outside CPU), 23 December 2026:

| Context | Width | Expert cache MiB | Prefill s | Early decode tok/s | HTTP s |
|---:|---:|---:|---:|---:|---:|
| 65,536 F16 (`--agent`) | 4,096 | 2,190 | 25.19 | 70.29 | 39.76 |
| 131,072 Q8_0* | 4,096 | 1,728 | 26.54 | 76.74 | 39.89 |
| 221,184 Q8_0 | 1,024 | 819 | 54.64 | 52.30 | 74.22 |
| 262,144 Q8_0 | 512 | 641 | 94.73 | 49.78 | 115.30 |

\* Run later on a quieter desktop with more free VRAM, so it is not a fair ranking against the 64K row. [Records](../results/orchestrator-context.jsonl).

**64K stays the default for chat and agents.** Fair pairs, order 64/128/128/64, 1,024 draws, quiet desktop, width 4,096 on both. 128K used `-c 131072 -ctk q8_0 -ctv q8_0`:

| Prompt tokens | Context | Expert cache MiB | Prefill s | Early decode tok/s | HTTP s |
|---:|---:|---:|---:|---:|---:|
| 9,979 | 65,536 F16 | 3,234 / 3,188 | 4.85 / 4.81 | 91.00 / 92.16 | 16.10 / 15.91 |
| 9,979 | 131,072 Q8_0 | 2,167 / 2,112 | 4.91 / 4.90 | 81.39 / 81.95 | 17.48 / 17.39 |
| 49,300 | 65,536 F16 | 3,188 | 21.24 / 21.25 | 91.96 / 93.97 | 32.38 / 32.16 |
| 49,300 | 131,072 Q8_0 | 2,112 / 2,122 | 21.53 / 21.66 | 83.22 / 83.30 | 33.85 / 33.96 |

Decode is about 11% slower at 128K. In [graded coding sessions](../results/orchestrator-context-agent.jsonl) with `--agent`, 64K passed 7/7 unfenced on the first attempt for seeds 42, 43 and 44. 128K needed a repair turn on both completed seeds: 7/7 but fenced, and 4/7. Both repairs passed 7/7. The 128K seed 44 session was lost to a [power-off](host32.md#unexplained-reset--23-december-2026). This is too small to prove lower quality, but enough not to switch. Use `nix run .#long -- -c 131072` when a session needs the room.

`--max-context` searches in 8,192-position steps for the largest window that still allows 512-wide prefill. The result moves with free VRAM (270,336 with 8,654 MiB free), so match the client's context setting to the printed `ctx_per_slot`. It has been planned but **not run under load**. `--auto-width` picks the widest prefill batch that fits at startup, which can change wording; `--scratch-loan` does not change output. Both need one slot. `--auto-width` rejects explicit `-b`/`-ub`. Without the flags the profiles below are unchanged.

## Trying ISTA Q3_K_XL

```sh
engines/qwen4/fetch-q3-xl
nix run .#server -- --q3-xl --plan
nix run .#server -- --q3-xl
```

The [fetch helper](../engines/qwen4/fetch-q3-xl) resumes into the user cache and verifies the 18,772,705,568-byte shard against Hugging Face's SHA-256 before installing it. `--q3-xl` selects it and the existing Q8_0 n-gram file. Set `PLE` if there are multiple tables. No second copy of the table is required. For a custom directory, set `MODEL` to the verified file, set `PLE` explicitly and omit `--q3-xl`. The same model ID `qwen4` lets clients use either quant.

[ISTA's model card](https://huggingface.co/ISTA-DASLab/Qwen4-35B-A3B-GSQ-RCO-GGUF/blob/38e9fe264223145a2c0b52e77d569da0a1161e9f/README.md) lists Q3_K_XL at 4.00 bits/weight vs IQ3_XXS at 3.25. Its first shard is 17.48 GiB vs 14.47 GiB. ISTA recommends the smaller Q3_K among the K builds. Its reported IQ and K averages cover different tasks. Averaging just the four shared columns (AIME25, GPQA-Diamond, LiveCodeBench v6, DeepSWE 1.1) gives 79.37 for IQ3_XXS, 79.26 for Q3_K and 79.16 for XL, well within reported uncertainty. Those are **publisher benchmarks** with BF16 PLE and `xhigh`, not measurements here with Q8_0 PLE and `high`.

## Clients

| Client | Address |
|---|---|
| Browser | `http://127.0.0.1:18080/` |
| OpenAI SDK base URL | `http://127.0.0.1:18080/v1` |
| Anthropic SDK base URL | `http://127.0.0.1:18080` |
| Readiness | `GET /health` |
| Effective context | `GET /props` → `default_generation_settings.n_ctx` |

Model ID `qwen4`, or `nemochonk` for [`nix run .#nemochonk`](nemochonk-tuning.md#running-it) on the same address. The launcher binds loopback, with no key by default. An SDK that insists on a key can use `local`. The API supports streaming chat, Responses, Messages and tool requests through llama.cpp. The harness executes tools and sends results back with the matching call ID. Include the full assistant turn, including reasoning when returned. API compatibility is route-specific; smoke tests are not an exhaustive client certification.

```sh
curl -fsS http://127.0.0.1:18080/v1/models
curl -N http://127.0.0.1:18080/v1/chat/completions \
  -H 'Content-Type: application/json' \
  -d '{"model":"qwen4","messages":[{"role":"user","content":"Explain Kleisli composition."}],"stream":true,"reasoning_effort":"high","max_tokens":32768}'
```

The context is shared by history, tool schemas and results, thinking and visible answers. `max_tokens` limits **both** generated parts together. Check the chat client's output limit too. `finish_reason: length` can mean a client cap or exhausted context. Keep reasoning enabled and give it room; no server-side thinking cutoff or automatic context shift is requested. The UI and client can override sampling defaults.

For a future common endpoint across engines, treat this as a single local backend with a configurable port and health check. Route by model ID outside this process. A manager must unload the previous model before claiming VRAM, translate URL prefixes per provider and test streaming and tool results in both protocols. Magnitude has its own daemon lifecycle. The native server does not manage it.

### pi

Checked with pi 1.10.0 on 22 December 2026: a two-request coding session with read, edit and shell tools at high thinking, reusing the cached prefix each turn. Merge this provider into `~/.pi/agent/models.json`:

```json
{
  "providers": {
    "ram": {
      "baseUrl": "http://127.0.0.1:18080/v1",
      "api": "openai-completions",
      "apiKey": "local",
      "models": [
        {
          "id": "qwen4",
          "name": "Qwen4 35B-A3B (ram-altman)",
          "reasoning": true,
          "thinkingLevelMap": { "off": "none", "minimal": null, "low": "low", "medium": null, "high": "high", "xhigh": "xhigh", "max": null },
          "input": ["text"],
          "cost": { "input": 0, "output": 0, "cacheRead": 0, "cacheWrite": 0 },
          "contextWindow": 65536,
          "maxTokens": 16384,
          "compat": { "supportsReasoningEffort": true }
        }
      ]
    }
  }
}
```

```sh
pi --model ram/qwen4 --thinking high
```

Set `contextWindow` to the server's `n_ctx`: 221184 for the long setup above. To make it the default, set `"defaultProvider": "ram"` and `"defaultModel": "qwen4"` in `~/.pi/agent/settings.json`. The server is text-only and serves one request at a time, so parallel subagents queue and can evict each other's cached prefix. Only the high level was tested through pi.

## Memory and placement

| Start flags | Context per slot | K / V and index storage | Batch / microbatch |
|---|---:|---|---:|
| default | 65,536 | F16 | 256 / 256 |
| `--agent` | 65,536 | F16 | 1,024 / 1,024 |
| `--long` | 262,144 | Q8_0 | 128 / 128 |
| `--long -c 307200` (capacity test) | 307,200 | Q8_0 | 128 / 128 |

The table assumes **one slot** (default). With `--parallel 2` or `--parallel 4`, `-c` is the **total** context divided evenly across separate slots. See [concurrent agents](archive/parallel.md) for examples, measurements, cancellation checks and opt-in [shared repository prefill](archive/parallel.md#load-a-common-repository-once).

To keep one agent streaming smoothly during [staggered requests](archive/parallel.md#staggered-requests), try `RAM_DEFER_BULK=1 nix run .#server -- --parallel 2`. A new prompt with more than 1,024 uncached positions waits while the other slot decodes. Short follow-ups can still run. This trades a later reply from the importing agent for fewer pauses in the active stream. It requires two slots and continuous batching. Use `--no-cont-batching` instead to defer prompts of **any** size during decode.

Six CPU threads, flash attention, plain decoding, embedded Qwen4 Jinja template, high reasoning, temperature 1, top-k 20, top-p .95, min-p 0. No draft or per-request model switching. Each slot reuses common prefixes and recurrent checkpoints. The separate host cache for saving idle slots is disabled. Client history still matters: a reused prefix can be shorter than the conversation if the template or tool list changes.

For large code imports and edits across recent tool calls, try `nix run .#server -- --agent`. This selects `-b 1024 -ub 1024 --ctx-checkpoints 8 --checkpoint-min-step 0`. The default and `--long` use four checkpoints and 8,192-token minimum spacing. Zero spacing allows nearby checkpoints to survive eviction, at the cost of less coverage of older turns. Each checkpoint logged about 63 MiB on the tested model. Larger batches also need more GPU scratch space and can change generated reasoning. On the [repository test](archive/agent.md#repository-results) this profile halved prefill time but lost on short follow-ups. Keep the default for regular chat. Choose one of `--agent` and `--long`; check `--plan` for effective settings and projected memory.

For short follow-ups on large histories, `GGML_OP_OFFLOAD_MIN_BATCH=16 RAM_CACHE_MAX_BATCH=8 nix run .#server -- --agent` is an [experimental routing control](archive/agent.md#short-turns-and-sustained-code). `--plan` reports both thresholds. The first controls CUDA offload and the second limits slot-map lookup eligibility (1–32). Both default to 32. Lowering only the lookup cutoff slowed the tested turn.

F16 attention and index state alone use 25,600 bytes per position: 200 MiB at 8K, 1,600 MiB at 64K and 6,400 MiB at 256K. The long profile changes **cache precision**, not model weights. Q8_0 can change logits, routing and answers. It is not a numerical equivalent of F16. Use `--plan -c 131072` to check an intermediate F16 window. The planner rejects a configuration it cannot fit rather than shrinking the requested context.

At startup the planner uses `common_fit_measure` with weight allocation disabled. It tries 10, 6, 3 and 0 static GPU expert layers, giving the remaining budget to a dynamic expert cache. It prefers at least 1,024 MiB for that cache, permits down to 512 MiB with no static layers, then checks the combined estimate. A nonzero `--moe-cache-mib` sets an explicit cache budget of at least 512 MiB. Use `--n-cpu-moe 34 --moe-cache-mib 1664` to pin six static layers and a 1,664 MiB cache when it fits.

`nix run .#server -- --plan --lean-host` checks an experimental placement. It searches every possible suffix length from 0 to 10 by binary search, targeting the largest that still fits the cache and reserve. For example, it can choose eight layers when ten do not fit. This moves more expert weights into fixed GPU storage at the expense of the dynamic cache. `--n-cpu-moe` and explicit tensor overrides take precedence. See the [multi-turn comparison](archive/agent.md).

`--fit-target` is the minimum projected spare VRAM in MiB: 896 by default, 1,280 with `--long`. The automatic cache leaves an additional 32 MiB for variation between the two measurements. Increase the reserve if the desktop or CUDA graphs grow after startup. During an early long-profile test with only 896 MiB reserved, reported free VRAM fell from 841 to 361 MiB after the 8,749-token request. Free VRAM includes changes from other applications. The startup reserve is not a hard memory limit.

Experimental `--server-fit` sizes the planner for the server's one-output limit. Use it before upstream options with one plain text slot. This can [recover projected capacity](archive/wave5.md#output-aware-fit) on short contexts with large batches. It gave no additional budget on the 221,184-position control.

Linux uses spare RAM for mapped weight pages. A process RSS reading doesn't show all reusable file pages; watch `MemAvailable`, swap activity, actual reads and latency. Pinning the whole model or PLE would displace useful pages. `RAM_READAHEAD=auto` samples process reads every 16 single-position layer-zero cache callbacks, using the [runner's hysteresis](archive/tuning.md#adaptive-readahead). This is process-wide: prefill and intervening requests can affect the next decision. Use `off` or `on` for controls. The shutdown line reports aggregate expert traffic and hint calls, including warm-up.

## Single-agent decode

For sustained generation in one IQ3_XXS slot with F16 KV, try:

```sh
nix run .#server -- --plan --decode
nix run .#server -- --decode
```

Look for `decode placement, dynamic expert cache` and `static=0`. The planner spends the expert budget on a shared pool of recently used experts across all 40 layers instead of keeping a suffix permanently on the GPU. This can cut uploads during generation but needs more mapped pages on the host. It keeps the requested context, sampling, reasoning and checkpoint settings. With `--agent --decode`, the larger prefill batches still take priority over expert cache space.

The profile requires at least 3,800 MiB for the dynamic cache **after** reserve and sizing allowance, 12,800 MiB of Linux `MemAvailable` at planning time and no detected cgroup v2 `memory.max` limit on the process or its ancestors. These are startup heuristics for this machine. A `decode fallback` line means the ordinary suffix search ran instead. Check the actual startup log because available memory can change after `--plan`. For a [memory-constrained host](archive/tuning.md#memory-limited-host) prefer static layers. Choose automatic placement for `--decode`; it rejects `--lean-host`, manual tensor placement and nonzero `--moe-cache-mib`.

Keep the ordinary profile for import-heavy sessions. A larger dynamic cache can slow initial prefill and change generated answers at the same seed: some small prefill batches use different expert computation paths depending on how many slots fit in each cache group. See the [paired measurements and numerical controls](archive/decode.md).

For frequent small chat prefills, try `GGML_OP_OFFLOAD_MIN_BATCH=5 RAM_CACHE_MAX_BATCH=32 nix run .#server -- --decode`. This moves eligible host-weight operations to CUDA earlier, retaining expert lookups where they fit. In the [width sweep](archive/decode.md#early-offload-control) it cut warm prompt evaluation by 47–70 ms for the 13–31-position subgroup and matched first-sample logits across the two tested placements at every width. It changed some logits relative to the default and showed no sustained decode gain.

## Live checks

```sh
python3 bench/serve_smoke.py
python3 engines/qwen4/bench/serve_context.py
# On a fresh --long process; substantial prefill time:
python3 engines/qwen4/bench/serve_context.py --filler 200000
# On a fresh --long -c 307200 process:
python3 engines/qwen4/bench/serve_context.py --filler 300000 --three
```

The smoke test uses a mock weather tool. The context check puts a word before repetitive filler and asks for it at the end. Inspect the actual prompt count, finish reason and recall separately. This easy retrieval task exercises allocation, ingest and decode; it cannot establish long-document quality or typical prefill throughput.

For a numerical check, [build the reference runner and plugin](archive/runner.md#build) with the server stopped, then send its exact input IDs to the native `/completion` route. This bypasses the HTTP chat template, parser and sampling variability. Use the same prompt for both files.

```sh
result/bin/qwen --merge-effort --render < bench/prompts/code.txt > build/prompt.json
result/bin/qwen --merge-effort --gpu --greedy --demand --gpu-expert-layers 6 \
  --cache-mib 1500 --ctx 65536 --tokens 128 --stats build/reference.json \
  < bench/prompts/code.txt > /dev/null
nix run .#server -- --n-cpu-moe 34 --moe-cache-mib 1500 --ctx-checkpoints 0
# In a second shell:
python3 engines/qwen4/bench/serve_ids.py build/prompt.json build/reference.json
```

With those F16 settings all 128 greedy IDs matched. For routine chat, the four checkpoints help reuse prefixes after an edit or a tool call. They also change the prefill batch boundaries: in the pinned server, `server-context.cpp` breaks four tokens before the end. The same 64-token request with checkpoints used 60 + 4 rather than 64 and first differed at generated token 17 (2388 in the reference, 64 on the server). Disable checkpoints for this reference check. Identical greedy IDs would not by themselves prove identical logits.

Adding only `-ctk q8_0 -ctv q8_0` to the 65,536-token server with checkpoints off changed the 55th greedy ID (2224 → 1459). The projected context allocation dropped from 1,663 to 918 MiB. The 131,072 F16 profile (`-c 131072 -b 128 -ub 128`) also served a short question successfully; this is a startup and decode check only.

## Hardware results

[Compact records](../results/native-server.jsonl), 19 December 2026. i5-11400, 16 GB RAM, desktop RTX 3080 10 GB. ISTA IQ3_XXS `97be0ad8caca2bdc547333da095d8551bc8019c2` and Q3_K_XL `38e9fe264223145a2c0b52e77d569da0a1161e9f` shared the Q8_0 PLE (`537fac73…`) and identical embedded Jinja templates. Plain high-effort sampling as above, seed 42, one slot, four checkpoints, demand paging, direct uploads and adaptive readahead. No eviction or deliberate priming of OS caches. Decode rates use `(completion_tokens - 1) / predicted_seconds` from server timings; the first token comes from prefill. They count reasoning. Single observations, with desktop activity and no clock locks.

On the measurement host run `python3 engines/qwen4/bench/audit_server.py` to reconcile these records with the ignored HTTP responses, properties, traces and server logs under `build/`. It checks token counts, elapsed decode time, cache use, message hashes where available, and the math request and memory records. The large retrieval probes save only summaries. The audit cannot independently recover omitted prompts or prove answer quality.

### Chat and long context

The browser HTML loaded. Health, models, streamed Chat Completions with separate reasoning, Responses, Anthropic Messages and token counting, and a mock weather tool round trip passed. On F16, closing an ordinary stream at its first reasoning delta logged `cancel task`, released the only slot and allowed the next question to complete. The mock tool follow-up reported 219 cached prompt tokens. The [agent benchmark](archive/agent.md) adds a real source file, a follow-up, an edit and a retry. Reconnectable UI sessions and multi-file coding tasks remain open.

The earlier 8K category-theory question reached a natural stop with the 65,536 F16 profile: 42 input tokens, 17,581 generated, 4,688 visible characters, 32,768 output cap. Six static layers and a 1,971 MiB cache. The answer gave both conversions but misindexed a naturality equation, reversed the Kleisli hom-set and wrote incorrect point-free Haskell for `join`. The correct expressions are `m >>= f = join (fmap f m)` and `join m = m >>= id`. Completion is not a correctness score.

With `--long --n-cpu-moe 40 --moe-cache-mib 1280` on IQ3_XXS, the slot processed **200,045 uncached prompt tokens** and generated 48 tokens with natural stop. The prompt put a word before 200,000 repeated words. The visible answer contained the target; the server reported `truncated = 0` and 1,094 MiB of VRAM was free after the response. The original test checked a substring; the current probe requires only the target word(s), ignoring punctuation and case. This was a capacity check, with unrelated host activity during the request. Do not extrapolate the logged timings to source code. The 262,144 F16 and 393,216 Q8_0 plans with 64-token batches both failed the VRAM budget with about 8,430 MiB free.

The larger `--long -c 307200` run processed **300,076 uncached prompt tokens**, recalled three code words in order from the beginning, one-third and two-thirds through repetitive filler, and stopped after 30 generated tokens. No truncation. The 8,611 MiB initially free left room for a 591 MiB dynamic expert cache with zero static layers. Free VRAM after the request was 1,291 MiB. The server logged 502.93 s prefill and 2.04 s generation (29 gaps). Treat this as a capacity check: the host was active and the probe does not approximate a repository. At that prompt size only 7,124 positions remained for reasoning, the answer and further turns. For day-to-day long sessions prefer `--long` with a shorter history.

### Quant comparison

The [code prompt](../bench/prompts/code.txt) ran twice per server, IQ first. `--n-cpu-moe 34`, 65,536 F16, batch 256. Free VRAM at plan time was 8,554 vs 8,545 MiB, and **projected** allocations including dynamic caches were 7,653 vs 7,645 MiB. The larger K weights left less room for experts at the same placement. The pinned server reused 60 of 64 prompt tokens on both repeats. Within each quant the complete assistant message hashed identically on repeat.

| Weights | Expert cache MiB | First prefill s | First decode tok/s | Repeat prefill s | Repeat decode tok/s |
|---|---:|---:|---:|---:|---:|
| IQ3_XXS | 2,023 | 4.76 | 57.24 | 0.136 | 72.00 |
| Q3_K_XL | 1,241 | 6.08 | 37.05 | 0.134 | 51.05 |

All four requests reached the 512-token cap during reasoning. XL's repeated decode was 29% slower. This compares usable configurations, including different token paths, cache sizes and paging. It does not isolate kernel performance or measure answer quality.

For a complete answer, we reversed order and ran the same [probability problem](../bench/prompts/math.txt) on each fresh server. Both returned **7/22** and checked the complement correctly. Both requests had 70 prompt tokens and no reused prefix. Same settings as the code pair, with 1,276 MiB (XL) and 2,032 MiB (IQ) dynamic caches. The request hashes match.

| Weights | Prefill s | First output s | First visible answer s | Generated tokens | Decode tok/s | Total s | Reads GB | Peak RSS GiB |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Q3_K_XL | 5.47 | 5.48 | 15.92 | 1,009 | 40.72 | 30.24 | 11.50 | 9.62 |
| IQ3_XXS | 5.69 | 5.69 | 13.70 | 1,125 | 53.60 | 26.67 | 9.69 | 8.03 |

First output includes reasoning. First output, first visible answer and total are client wall times from POST, excluding server startup. Reads are the server process's `/proc/PID/io` `read_bytes` delta across the request, including prefill and readahead. Peak process RSS includes mapped pages and startup. XL took longer despite generating fewer tokens. This one problem cannot establish which model is more capable.

```sh
# Start one fresh server per quant; use --q3-xl before --n-cpu-moe for XL.
nix run .#server -- --n-cpu-moe 34
# Second shell; use a different output path for each quant. Raw traces include reasoning.
python3 tools/chat_bench.py --base-url http://127.0.0.1:18080/v1 --profile openai \
  --model qwen4 --effort high --seed 42 --max-tokens 8192 --prompt-file bench/prompts/math.txt \
  --json build/math-iq.json
```
