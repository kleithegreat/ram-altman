# ram-altman

Experimental single-stream Qwen4 inference for the i5-11400 and RTX 3080 10 GB. Uses llama.cpp 1.1.1 for graph execution, a separately built SM86 backend, and an optional Rocket Lake IQ3_S kernel. The runner supports text, one chat turn or raw prompts, and non-speculative decoding. NemoChonk and speculative decoding are research targets.

## Run on NixOS

From the repository root:

```sh
nix build
mkdir -p build
nix build .#backend -o build/backend
nix flake check
result/bin/qwen --inspect > build/layout.json
result/bin/qwen --gpu --gpu-expert-layers 10 --cache-mib 2700 \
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
| `--effort high` | Native template; also `xhigh`, `low`, `off`. `--render` prints rendered text and IDs. `--raw` accepts an already formatted prompt. |
| `--tokens 32 --ctx 2048 --threads 6 --seed 42` | Defaults. Temperature 1, top-k 20, top-p 0.95, no other penalties. `--greedy` disables sampling. |
| `--trace FILE --logits FILE` | Optional JSONL routes and binary first-step logits. Both perturb timing. |
| `--force STATS --logits FILE` | Teacher-forced comparison using `--tokens` steps from a prior stats file. |
| `--warmup` | Generate once silently, reset sampler and sequence state, then measure a repeated prompt. Retains expert and OS caches. |
| `RAM_VNNI=1` | Environment variable selecting the experimental CPU dot product. |

Generated text, including thinking tokens, goes to stdout. Short budgets can expire before an answer. Model initialization logs and a summary go to stderr. `--stats` saves timings and generated IDs.

## Evidence

- [Benchmarks and next experiments](docs/benchmarks.md)
- [Architecture, source review and model constraints](docs/research.md)
- [Magnitude streaming client and protocol](docs/chat.md)
