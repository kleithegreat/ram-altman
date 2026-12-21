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

Our fastest tested warm single-agent setup on the RTX 3080 is `nix run .#server-hc -- --decode`. It combines [specialized expert rows](docs/decode.md#sm86-expert-rows) with [fused hyper-connections](docs/decode.md#sm86-hyper-connections). At a fixed 4,400 MiB cache, fusion raised warm decode from **90.5 to 93.7 committed tokens/s** with matching token IDs. At 50K, coding was faster but the full session including the import was slower.

When `--decode` falls back to a mix of fixed and cached experts, try `nix run .#server-routed -- --decode`. [Routed expert fusion](docs/decode.md#sm86-routed-experts) improved warm decode over `server-hc` from **79.7 to 82.6 committed tokens/s** with six fixed layers and a 2,304 MiB cache. The automatic plan depends on available memory.

For large repository prompts, try `nix run .#server -- --agent` instead. It keeps 65,536 F16 positions and uses larger batches and more frequent checkpoints. On the [50K repository test](docs/agent.md#repository-results), mean prefill fell from 114.4 to 52.9 seconds. Short follow-ups were slower and generated reasoning differed.

On the [50K coding benchmark](docs/decode.md#repository-and-tool-calls), `--agent --decode` reached 71.2 versus 67.3 committed tokens/s with `--agent` alone. Including the initial import, the seven requests took 78.0 versus 74.8 seconds. The [repair benchmark](docs/repair.md) tests generated modules in isolation and measures time to a passing revision.

For 262,144 positions, use `nix run .#server -- --long`. The Q8_0 cache can change outputs. Leave room for both reasoning and the answer.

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
