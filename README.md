# ram-altman

Local Qwen4 chat and agent inference on the i5-11400, RTX 3080 10 GB and 16 GB RAM. The native llama.cpp server uses an SM86 backend, demand paging and a GPU expert cache. Default weights: **ISTA IQ3_XXS with Q8_0 PLE**.

## Serve on NixOS

Use the existing Magnitude model cache or [set `MODEL` and `PLE`](docs/runner.md#run). Only one inference process should use the GPU at a time.

```sh
nix run .#server -- --plan   # check the VRAM budget
nix run .#server             # 65,536 positions, F16 KV
```

Open [Llama Chat](http://127.0.0.1:18080/) or use model `qwen4` with the OpenAI base URL `http://127.0.0.1:18080/v1` or Anthropic base URL `http://127.0.0.1:18080`. Run `python3 bench/serve_smoke.py` in another terminal to check the APIs and a tool round trip.

For sustained single-agent generation, try `nix run .#server -- --decode`. [Warm decode](docs/decode.md) rose from **70.4 to 82.8 committed tokens/s** on short prompts. The larger expert cache can change answers and slow large imports.

Our fastest tested warm single-agent setup on the RTX 3080 is `nix run .#server-fused2 -- --decode`. With a fixed 4,400 MiB dynamic expert cache, the [Wave 3 update](docs/decode.md#wave-3-matcher-coverage) raised pooled warm short decode from **100.61 to 105.01 committed tokens/s (+4.37%)** over the prior `server-fused2` build. Kernel launches fell from **1,286 to 1,142 per step**. All 512 full-vocabulary logit rows and all 32 capped token sequences matched. The [50K coding result](docs/decode.md#dynamic-only-v2-results-21-december-2026) of 82.75 tok/s was measured on the earlier Wave 2 build.

For large repository prompts, try `nix run .#server -- --agent` instead. It keeps 65,536 F16 positions and uses larger batches and more frequent checkpoints. On the [50K repository test](docs/agent.md#repository-results), mean prefill fell from 114.4 to 52.9 seconds. Short follow-ups were slower and generated reasoning differed.

On the [50K coding benchmark](docs/decode.md#repository-and-tool-calls), `--agent --decode` reached 71.2 versus 67.3 committed tokens/s with `--agent` alone. Including the initial import, the seven requests took 78.0 versus 74.8 seconds. The [repair benchmark](docs/repair.md) tests generated modules in isolation and measures time to a passing revision.

For 262,144 positions, use `nix run .#server -- --long`. The Q8_0 cache can change outputs. Leave room for both reasoning and the answer.

On the RTX 3080, `nix run .#server-sparse -- --long` enables experimental sparse Q8_0 decode. On a [200,376-token repository prompt](docs/decode.md#completed-200k-answers) with literal chat markers quoted, `server-fused2` → `server-sparse` improved committed decode **33.78 → 66.25 tokens/s** and cut HTTP time **728 → 535 seconds** for the same 12,387-token response. Both backends recalled 3/3 labeled codes in both run orders, though the reverse pair produced different summaries. The original unquoted prompt produced no visible answer.

For two simultaneous agents, `nix run .#server -- --parallel 2` gives each a 32,768-position slot. With two 65,536-position slots, [experimental shared prefill](docs/parallel.md#load-a-common-repository-once) cut the time to load the same 50K repository and answer both initial questions from 136 to 70 seconds.

## Guides and evidence

- [Resume development: current baseline, next experiment and checks](docs/roadmap.md#resume-here)
- [Single-agent decode measurements and reproduction commands](docs/decode.md)
- [Serving, memory planning, long-context retrieval and quant comparisons](docs/serving.md)
- [Streaming client and timing metrics](docs/chat.md)
- [Multi-turn agent benchmark](docs/agent.md) and [optimization roadmap](docs/roadmap.md)
- [Concurrent agent throughput and coding checks](docs/parallel.md)
- [Single-request runner and build steps](docs/runner.md)
- [Hardware and CPU benchmarks](docs/benchmarks.md), [speculative decoding](docs/experiments.md) and [GPU profiling](docs/tuning.md)
- [Architecture, source review and other backends](docs/research.md)
