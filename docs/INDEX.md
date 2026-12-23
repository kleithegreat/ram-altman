# Documentation index

Start here for the current host state, active guides and a compact timeline of completed experiments.

## Active guides & baselines

| Document | Role |
|---|---|
| [roadmap.md](roadmap.md#resume-here) | Priorities, adaptive orchestration, GPU queue and parallel preparation |
| [long-agent.md](long-agent.md) | Shared deep tool-session workload, correctness and timing gates |
| [cascade.md](cascade.md) | Cascade 3 agent-only intake, community quant audit and reuse decisions |
| [host32.md](host32.md) | 32 GB DDR4-3200 mixed-DIMM hardware boundary, triage rule and post-shutdown baselines |
| [research.md](research.md) | Architecture analysis, upstream `llama.cpp` review, alternatives and NemoChonk Nano GGUF / zero-weight notes |
| [nemochonk-tuning.md](nemochonk-tuning.md) | NemoChonk speed work: 32 → 64 tok/s decode, 1,000 tok/s prefill, how to run it, what did not help |
| [nemochonk.md](nemochonk.md) | NemoChonk-Nano `UD-Q2_K_XL` Gate 1 results on the stock engine (32.4 tok/s warm, 6/6 math & code, 200K Q8_0 KV fit, direct-IO trap) |

## Archived project history

**Qwen4 retired 23 December 2026.** [Frozen roadmap](qwen4-roadmap.md), [serving and restoration](serving.md), [adaptive runtime](orchestrator.md) and [Wave 6 prefill](wave6.md) remain at stable paths. The engine, checks and results are retained; local GGUFs were removed.

Historical logs live in `docs/archive/` so the active docs stay short and current. Numbers on the original 16 GB host remain valid controls but are not direct speed comparisons against the 32 GB mixed-DIMM setup.

| Document | Date / Host | Key takeaway |
|---|---|---|
| [archive/benchmarks.md](archive/benchmarks.md) | Dec 18 · 16 GB | Early runner baselines, RTX 3080 microbenchmarks (118.6 TFLOP/s FP16→FP32, 24.45 GB/s H2D, Crucial P3 3.49 GB/s QD8), IQ3_S VNNI and routing simulation |
| [archive/runner.md](archive/runner.md) | Dec 18 · 16 GB | Reference one-shot `qwen` CLI build and flags (used for numerical parity and `--inspect`) |
| [archive/experiments.md](archive/experiments.md) | Dec 18–19 · 16 GB | Demand paging (`--demand`), 8K prompt controls, native MTP and DFlash2 backport verification |
| [archive/tuning.md](archive/tuning.md) | Dec 18–19 · 16 GB | Draft depth screen, static boundary sweep, CUPTI kernel ranking, pinned staging, cgroup pressure and adaptive readahead |
| [archive/chat.md](archive/chat.md) | Dec 19 · 16 GB | Streaming SSE client (`tools/chat_bench.py`) and metric definitions |
| [archive/agent.md](archive/agent.md) | Dec 19–20 · 16 GB | Multi-turn 50K repository agent benchmark, batch/checkpoint tradeoffs and routing thresholds |
| [archive/repair.md](archive/repair.md) | Dec 19 · 16 GB | Isolated code-repair benchmark after a 50K history |
| [archive/parallel.md](archive/parallel.md) | Dec 19 · 16 GB | Multi-slot (2/4) serving, shared prefix priming and bulk import deferral |
| [archive/decode.md](archive/decode.md) | Dec 20–21 · 16 GB | Waves 0–3 SM86 decode fusions (70.4 → 105.01 warm short tok/s) and sparse Q8_0 200K decode (33.78 → 66.25 tok/s) |
| [archive/wave4.md](archive/wave4.md) | Dec 21–22 · 32 GB | Two real top-512 ties explain 200K logit/branch variation; CUPTI found no kernel/H2D overlap and 3.21 TB bulk expert transfers per 200K prefill |
| [archive/wave5.md](archive/wave5.md) | Dec 22 · 32 GB | Releasing 875 MiB scratch and lending 768 MiB to an evictable FIFO gained +7.92% on matched 200K answers (66.46 → 71.72 tok/s) |

## Artifact & cleanup discipline

- **Raw dumps stay in `build/` and are temporary.** Delete `logits.bin`, CUPTI traces and server logs once their audited summaries and SHA-256 digests are committed under `results/`.
- **Prune stale Nix symlinks in `build/`** after closing a wave so `nix-collect-garbage` can reclaim superseded `/nix/store` CUDA outputs.
- **Keep `results/` flat and compact.** Only audited JSON/JSONL summaries belong in `results/`.
- **Separate engine pins.** Qwen4 ([`engines/qwen4`](../engines/qwen4)) stays on nixpkgs `llama.cpp` `v1.1.1` with SM86 patches; NemoChonk ([`engines/nemochonk`](../engines/nemochonk)) patches a separate upstream `llama.cpp` input in `flake.nix`. Reports and commits before 23 December 2026 use the old top-level `src/`, `kernels/`, `cuda/` and `nemochonk/` paths.
