# ram-altman

Local Qwen4 chat and agent inference on the i5-11400, RTX 3080 10 GB and 16 GB RAM. **ISTA IQ3_XXS with Q8_0 PLE** is the default. Uses llama.cpp 1.1.1 with an SM86 backend, demand paging and a GPU expert cache. Current work: [memory placement and multi-turn agent latency](docs/roadmap.md#optimization-order).

## Serve on NixOS

```sh
nix run .#server -- --plan   # check the VRAM budget without loading weights
nix run .#server             # 65,536 tokens, F16 KV
```

Open [Llama Chat](http://127.0.0.1:18080/) or point an OpenAI-compatible harness at `http://127.0.0.1:18080/v1`, model `qwen4`. The same process serves Anthropic Messages. For a 262,144-token slot, start with `nix run .#server -- --long` instead (Q8_0 KV and index, different numerics). Use one server at a time. See [serving, model paths, memory and live checks](docs/serving.md).

## Single-request reference and experiments

From the repository root:

```sh
nix build
mkdir -p build
nix build .#backend -o build/backend
nix flake check
result/bin/qwen --inspect > build/layout.json
result/bin/qwen --gpu --demand --gpu-expert-layers 10 --cache-mib 2700 \
  --tokens 512 --stats build/run.json < bench/proof.txt 2>build/run.log
```

The first backend build compiles GGML's CUDA kernels for SM86 only. The flake accepts NVIDIA's unfree toolchain. `qwen` finds a single ISTA IQ3_XXS snapshot in `~/.magnitude/models/hub` and uses its `ngram/...-Q8_0.gguf`. To override:

```sh
export MODEL=/path/to/Qwen4-35B-A3B-GSQ-RCO-IQ3_XXS-00001-of-00002.gguf
export PLE=/path/to/ngram/Qwen4-35B-A3B-ngram-Q8_0.gguf
```

Stop other inference workloads before loading. The model runs from the existing files; no conversion, download or service is required. A standalone CPU run omits `--gpu` and both placement options. Use `GGML_BACKEND_PATH` to locate another matching plugin. Large contexts require re-budgeting.

| Option | Behavior |
|---|---|
| `--gpu-expert-layers N` | Keep the last N of 40 routed layers on the GPU. Other routed weights are host-backed. |
| `--cache-mib M` | Use up to M MiB of VRAM to cache host experts; combine with static placement. |
| `--cpu-share F` | Fraction of eligible misses sent to CPU once the cache fills, 0–1. |
| `--demand` | Skip eager mmap prefetch. Recommended for one-shot runs on the 16 GB host. |
| `--expert-readahead` | [Request mapped weights for known cache misses](docs/tuning.md#expert-readahead) before uploading them. Requires `--cache-mib`. |
| `--expert-readahead-auto` | [Enable those requests during decode storage pressure](docs/tuning.md#adaptive-readahead). Mutually exclusive with fixed readahead. |
| `--merge-effort` | Tokenize the rendered effort with its preceding space for Magnitude comparisons. |
| `--mtp --depth 2` | Experimental built-in head and target verification. The tested ISTA snapshot predates the Dec 7 MTP fix. |
| `--dflash2 FILE --depth 3` | Requires a [prepared draft GGUF](docs/experiments.md) and a smaller expert cache. |
| `--effort high` | Native template; also `xhigh`, `low`, `off`. `--render` prints rendered text and IDs. `--raw` accepts an already formatted prompt. |
| `--tokens 32 --ctx 2048 --threads 6 --seed 42` | Defaults. Temperature 1, top-k 20, top-p 0.95, no other penalties. `--greedy` disables sampling. |
| `--trace FILE --logits FILE` | Optional JSONL routes and binary first-step logits. Both perturb timing. |
| `--force STATS --logits FILE` | Teacher-forced comparison using `--tokens` steps from a prior stats file. |
| `--warmup` | Generate once silently, reset sampler and sequence state, then measure a repeated prompt. Retains expert and OS caches. |
| `--prime FILE` | As above, using another prompt for warm-up. Draft state also resets. |
| `RAM_VNNI=1` | Environment variable selecting the experimental CPU dot product. |

Generated text, including thinking tokens, goes to stdout. Short budgets can expire before an answer. Model initialization logs and a summary go to stderr. `--stats` saves timings and generated IDs.

For a longer experimental run after [preparing the DFlash2 file](docs/experiments.md#3-native-mtp-and-dflash2):

```sh
result/bin/qwen --gpu --demand --merge-effort --gpu-expert-layers 10 \
  --cache-mib 1650 --ctx 8192 --tokens 6144 --effort high \
  --dflash2 build/prepared.gguf --depth 3 < bench/proof.txt 2>build/draft.log
```

## Evidence

- [HTTP checks, long-context retrieval and quant comparisons](docs/serving.md#hardware-results)
- [Optimization decisions and roadmap](docs/roadmap.md)
- [Draft-depth and placement sweeps, CUPTI profiling](docs/tuning.md)
- [Startup, matched requests, speculation and long answers](docs/experiments.md)
- [Hardware, placement and CPU benchmarks](docs/benchmarks.md)
- [Architecture, source review and model constraints](docs/research.md)
- [Magnitude streaming client and protocol](docs/chat.md)
