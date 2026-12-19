# Local Qwen4 serving

Use one process for the browser, API and agent tools. The [native entry point](../src/server.cpp) links the pinned llama.cpp **server implementation** and the same mmap and MoE hooks as the [reference runner](../src/main.cpp). Model, context and expert cache stay alive between turns. No per-request child process. The Nix package includes the SM86 plugin; run from the repo on the NVIDIA host.

```sh
nix run .#server -- --plan
nix run .#server
```

Wait for `listening on ...`, then visit <http://127.0.0.1:18080/>. Stop with Ctrl+C. For a stable command path, `nix build .#server -o build/server` and use `build/server/bin/ram-server`. `--plan` and `--long` are launcher flags; put them before upstream options such as `--port 18081`. The server needs the existing ISTA IQ3_XXS and Q8_0 PLE files in the Magnitude cache, or set `MODEL` to a local first shard and `PLE` to its n-gram GGUF. No Magnitude service is required.

## Trying ISTA Q3_K_XL

```sh
tools/fetch-q3-xl
nix run .#server -- --q3-xl --plan
nix run .#server -- --q3-xl
```

The [fetch helper](../tools/fetch-q3-xl) resumes into the user cache and verifies the 18,772,705,568-byte shard against Hugging Face's SHA-256 before installing it. `--q3-xl` selects it and the existing Q8_0 n-gram file. Set `PLE` if there are multiple tables. No second copy of the table is required. For a custom directory, set `MODEL` to the verified file, set `PLE` explicitly and omit `--q3-xl`. The same model ID `qwen4` lets clients use either quant.

[ISTA's model card](https://huggingface.co/ISTA-DASLab/Qwen4-35B-A3B-GSQ-RCO-GGUF/tree/38e9fe264223145a2c0b52e77d569da0a1161e9f) lists Q3_K_XL at 4.00 bits/weight vs IQ3_XXS at 3.25. Its first shard is 17.48 GiB vs 14.47 GiB. ISTA recommends the smaller Q3_K among the K builds; its four-task mean and Q3_K_XL's are within noise. IQ results use a different five-task mean. Don't infer improved reasoning from file size alone.

## Clients

| Client | Address |
|---|---|
| Browser | `http://127.0.0.1:18080/` |
| OpenAI SDK base URL | `http://127.0.0.1:18080/v1` |
| Anthropic SDK base URL | `http://127.0.0.1:18080` |
| Readiness | `GET /health` |
| Effective context | `GET /props` → `default_generation_settings.n_ctx` |

Model ID `qwen4`. The launcher binds loopback, with no key by default. An SDK that insists on a key can use `local`. The API supports streaming chat, Responses, Messages and tool requests through llama.cpp. The harness executes tools and sends results back with the matching call ID. Include the full assistant turn, including reasoning when returned. API compatibility is route-specific; smoke tests are not an exhaustive client certification.

```sh
curl -fsS http://127.0.0.1:18080/v1/models
curl -N http://127.0.0.1:18080/v1/chat/completions \
  -H 'Content-Type: application/json' \
  -d '{"model":"qwen4","messages":[{"role":"user","content":"Explain Kleisli composition."}],"stream":true,"reasoning_effort":"high","max_tokens":32768}'
```

The context is shared by history, tool schemas and results, thinking and visible answers. `max_tokens` limits **both** generated parts together. Check the chat client's output limit too. `finish_reason: length` can mean a client cap or exhausted context. Keep reasoning enabled and give it room; no server-side thinking cutoff or automatic context shift is requested. The UI and client can override sampling defaults.

For a future common endpoint across engines, treat this as a single local backend with a configurable port and health check. Route by model ID outside this process. A manager must unload the previous model before claiming VRAM, translate URL prefixes per provider and test streaming and tool results in both protocols. Magnitude has its own daemon lifecycle. The native server does not manage it.

## Memory and placement

| Start flags | Context per slot | K / V and index storage | Batch / microbatch |
|---|---:|---|---:|
| default | 65,536 | F16 | 256 / 256 |
| `--long` | 262,144 | Q8_0 | 128 / 128 |

One active slot, six CPU threads, flash attention, plain decoding, embedded Qwen4 Jinja template, high reasoning, temperature 1, top-k 20, top-p .95, min-p 0. No draft or per-request model switching. The slot can reuse common prefixes and up to four recurrent checkpoints. The separate host cache for saving idle slots is disabled. Client history still matters: a reused prefix can be shorter than the conversation if the template or tool list changes.

F16 attention and index state alone use 25,600 bytes per position: 200 MiB at 8K, 1,600 MiB at 64K and 6,400 MiB at 256K. The long profile changes **cache precision**, not model weights. Q8_0 can change logits, routing and answers. It is not a numerical equivalent of F16. Use `--plan -c 131072` to check an intermediate F16 window. The planner rejects a configuration it cannot fit rather than shrinking the requested context.

At startup the planner uses `common_fit_measure` with weight allocation disabled. It tries 10, 6, 3 and 0 static GPU expert layers, giving the remaining budget to a dynamic expert cache. It prefers at least 1,024 MiB for that cache, permits down to 512 MiB with no static layers, then checks the combined estimate. `--n-cpu-moe 30 --moe-cache-mib 1550` pins ten static layers and a 1,550 MiB cache when it fits. Estimates exclude some driver, graph and display growth. The startup reserve is not a hard memory limit.

Linux uses spare RAM for mapped weight pages. A process RSS reading doesn't show all reusable file pages; watch `MemAvailable`, swap activity, actual reads and latency. Pinning the whole model or PLE would displace useful pages. `RAM_READAHEAD=auto` samples process reads every 16 single-position layer-zero cache callbacks, using the [runner's hysteresis](tuning.md#adaptive-readahead). This is process-wide: prefill and intervening requests can affect the next decision. Use `off` or `on` for controls. The shutdown line reports aggregate expert traffic and hint calls, including warm-up.

## Live checks

```sh
python3 bench/serve_smoke.py
python3 bench/serve_context.py
# On a fresh --long process; substantial prefill time:
python3 bench/serve_context.py --filler 200000
```

The smoke test uses a mock weather tool. The context check puts a word before repetitive filler and asks for it at the end. Inspect the actual prompt count, finish reason and recall separately. This easy retrieval task exercises allocation, ingest and decode; it cannot establish long-document quality or typical prefill throughput.
