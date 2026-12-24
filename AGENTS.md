# Working agreement

Start a new session at [Resume here](docs/roadmap.md#resume-here). Keep it and the planned work current when the priority, measured baseline or next experiment changes. Before editing NemoChonk's engine, read [its README](engines/nemochonk/README.md): patches are edited as commits with `engines/nemochonk/dev/tree`, never by hand.

- User priorities: real throughput on the i5-11400 / RTX 3080 10 GB / 32 GB NixOS host, correct inference, preserved reasoning and auditable changes. Read [memory history and triage](docs/host32.md) before investigating new anomalies; earlier top-k variability predates the upgrade. Keep 16 GB controls and avoid concurrent stress tests.
- Files that serve one engine live in `engines/<name>/`; `bench/`, `tools/`, `tests/` and `nix/` hold only what several engines share.
- Commit incrementally. Centralize explanations in `docs/`; keep code comments to one line or a link. Keep large outputs, weights and private prompts out of Git. Delete raw dumps (`logits.bin`, traces, server logs) under `build/` once audited summaries are committed to `results/`, and prune stale `build/` symlinks.
- Prioritize NemoChonk at long context. Cascade 3 is agent-only. Qwen4 is retired: preserve evidence and code, do not restore weights or schedule runs.
- CUDA kernels must be written by GPT-6.3 Astra subagents. For other work delegate only when useful, via Claude Code Opus 5.6 high (`claude -p --model claude-opus-5-6 --effort high`). Review diffs and verify against source and raw evidence. One owner of the GPU queue: never overlap model runs, including smoke tests, across agents or engines.
- Run GPU work directly, including unattended runs; no attendance or approval check. Keep the single-model queue and stop on hardware faults. Run `nix flake check`. Build and exercise the CUDA plugin separately for GPU changes. Use read-only storage probes. Avoid concurrent workloads when timing.
- Report model revision, PLE, template, context, sampling, speculation and cache state. Separate hardware measurements, simulations and estimates. Never substitute draft or SSE throughput for committed tokens.
- Current choices (llama.cpp, C++/CUDA, the cache policy and VNNI experiment) are provisional. `docs/INDEX.md` separates active guides from the archive.
