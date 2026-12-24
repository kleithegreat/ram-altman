# Documentation index

Active guides describe the current state. Everything else is in `archive/`, frozen when its work ended.

## Active guides

| Document | Read it for |
|---|---|
| [roadmap.md](roadmap.md#resume-here) | Current performance, planned work, GPU queue rules |
| [host32.md](host32.md) | Hardware, triage rule, reset status and the check before GPU runs |
| [nemochonk-tuning.md](nemochonk-tuning.md) | Running NemoChonk, how it got fast, what did not help |
| [engines/nemochonk/README.md](../engines/nemochonk/README.md) | Changing NemoChonk's engine: parts, patches, development loop, checks |
| [long-agent.md](long-agent.md) | The agent session benchmark, VRAM target and results at 8K to 180K |
| [cascade.md](cascade.md) | Cascade 3: agent-only intake, quant audit and open questions |

## Archive

Numbers from the original 16 GB host (before 21 December) are valid controls but not direct speed comparisons with the 32 GB host. Paths in commits and results from before 24 December 2026 predate the per-engine layout.

| Document | Date / Host | Key takeaway |
|---|---|---|
| [archive/resets.md](archive/resets.md) | Dec 23–24 · 32 GB | Full log of six abrupt resets, the last without `gpu_unlock`, and 29 clean launches at 180 W |
| [archive/nemochonk-gate1.md](archive/nemochonk-gate1.md) | Dec 23 · 32 GB | NemoChonk `UD-Q2_K_XL` on the stock engine: 32.4 tok/s warm, 6/6 math and code, 200K Q8_0 KV fits |
| [archive/qwen4-roadmap.md](archive/qwen4-roadmap.md) | Dec 23 · 32 GB | Qwen4's final state, decisions and unfinished ideas |
| [archive/serving.md](archive/serving.md) | Dec 19–23 | Serving and restoring Qwen4; API client setup |
| [archive/orchestrator.md](archive/orchestrator.md) | Dec 22–23 · 32 GB | Adaptive runtime design and the scratch loan; source of the roadmap's orchestration rules |
| [archive/wave6.md](archive/wave6.md) | Dec 22–23 · 32 GB | Wave 6: wider prefill and pinned bulk uploads for Qwen4 |
| [archive/host32-baselines.md](archive/host32-baselines.md) | Dec 21–22 · 32 GB | Qwen4 200K controls after the memory upgrade, cold vs warm cache, Q4_K_S comparison |
| [archive/research.md](archive/research.md) | Dec 17–18 · 16 GB | Why llama.cpp: architecture analysis, alternatives, NemoChonk GGUF notes |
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

## Keeping it clean

- **Results:** only audited JSON/JSONL summaries go in `results/`, kept flat.
- **Raw output** stays in `build/` and is temporary. Delete logits, traces and server logs once their summaries and digests are committed, and prune stale Nix symlinks so old CUDA builds can be collected.
- **Docs:** when work ends, move its log to `archive/` and leave the conclusion in the guide. The roadmap holds only current state and planned work.
- **Engine pins are separate.** Qwen4 uses the nixpkgs `llama.cpp` release; NemoChonk and Cascade use the upstream revision in `flake.nix`.
