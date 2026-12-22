# Working agreement

Start a new session at [Resume here](docs/roadmap.md#resume-here). Keep that section current when the priority, measured baseline or next experiment changes.

- User priorities: real throughput on the i5-11400 / RTX 3080 10 GB / 32 GB NixOS host, correct inference, preserved reasoning and auditable changes. Read [memory history and triage](docs/host32.md) before investigating new anomalies; earlier top-k variability predates the upgrade. Keep 16 GB controls and avoid concurrent stress tests.
- Commit incrementally. Centralize explanations in `docs/`; keep code comments to one line or a link. Keep large outputs, weights and private prompts out of Git.
- Use Claude Code Opus 5.5 (`claude -p --model claude-opus-5-5`) for well-scoped, easily checked manual work. Review the diff and verify results independently against source and raw evidence.
- Run `nix flake check`. Build and exercise the CUDA plugin separately for GPU changes. Use read-only storage probes. Avoid concurrent workloads when timing.
- Report model revision, PLE, template, context, sampling, speculation and cache state. Separate hardware measurements, simulations and estimates. Never substitute draft or SSE throughput for committed tokens.
- Current choices (llama.cpp, C++/CUDA, the cache policy and VNNI experiment) are provisional. See `docs/decode.md` for single-agent measurements, `docs/benchmarks.md` for hardware baselines and `docs/research.md` for alternatives.
