# ram-altman

Local Qwen4 chat and agent inference on the i5-11400, RTX 3080 10 GB and [32 GB DDR4-3200 host](docs/host32.md) (with [16 GB historical controls](docs/INDEX.md#archived-project-history)). The native `llama.cpp` server uses an SM86 CUDA backend, demand paging and a GPU expert cache. Default weights: **ISTA IQ3_XXS with Q8_0 PLE**.

## Serve on NixOS

Use the existing Magnitude model cache or [set `MODEL` and `PLE`](docs/archive/runner.md#run). Only one inference process should use the GPU at a time.

```sh
nix run .#server -- --plan          # check the VRAM budget
nix run .#server-fused2 -- --decode # fastest short F16 single-agent decode
nix run .#server-sparse -- --long   # fastest 200K+ Q8_0 long-context decode
```

Open [Llama Chat](http://127.0.0.1:18080/) or use model `qwen4` with OpenAI base URL `http://127.0.0.1:18080/v1` or Anthropic base URL `http://127.0.0.1:18080`. Run `python3 bench/serve_smoke.py` in another terminal to check the APIs and a tool round trip.

## Current highlights

- **32 GB post-shutdown 200K baseline** ([docs/host32.md](docs/host32.md#post-shutdown-200k-controls)): `server-sparse --long` at 0 + 2,048 MiB, 221,184 Q8_0 positions — cold → warm **62.16 → 62.20 committed tok/s**, HTTP **577.48 → 549.11 s**, request reads **15.116 → 0.013 GB**.
- **Wave 5 scratch-backed expert loan** ([docs/archive/wave5.md](docs/archive/wave5.md#complete-200k-answers)): releasing 875 MiB decode scratch and lending 768 MiB to an evictable FIFO improved matched 12,387-token 200K answers **66.46 → 71.72 committed tok/s (+7.92%)**, HTTP **524.05 → 510.97 s** (benchmark-only hook; keep plain sparse for production controls).
- **Short F16 decode:** on the 32 GB host at 0 + 3,400 MiB, dynamic-only reached **93.55 committed tok/s** vs 75.47 with 6 static layers ([docs/host32.md](docs/host32.md#short-placement-and-transfer-protocol)). Historical 16 GB Wave 3 at 0 + 4,400 MiB reached **105.01 tok/s** ([docs/archive/decode.md](docs/archive/decode.md#wave-3-matcher-coverage)).
- **Next:** [adaptive orchestration](docs/orchestrator.md) (200K prefill 933 → 140 s, opt-in) and the gated NemoChonk Nano investigation ([docs/roadmap.md](docs/roadmap.md#resume-here)).

## Guides and evidence

- [Documentation index and archived project history](docs/INDEX.md)
- [Resume development: current baseline, next experiment and checks](docs/roadmap.md#resume-here)
- [Serving, memory planning, long-context retrieval and quant comparisons](docs/serving.md)
- [32 GB host boundary, triage rule and baselines](docs/host32.md)
- [Architecture, upstream `llama.cpp` review and NemoChonk Nano notes](docs/research.md)
