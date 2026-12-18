# Working agreement

- User priorities: real throughput on the i5-11400 / RTX 3080 10 GB / 16 GB NixOS host, correct inference, preserved reasoning and auditable changes.
- Commit incrementally. Centralize explanations in `docs/`; keep code comments to one line or a link. Keep large outputs, weights and private prompts out of Git.
- Run `nix flake check`. Build and exercise the CUDA plugin separately for GPU changes. Use read-only storage probes. Avoid concurrent workloads when timing.
- Report model revision, PLE, template, context, sampling, speculation and cache state. Separate hardware measurements, simulations and estimates. Never substitute draft or SSE throughput for committed tokens.
- Current choices (llama.cpp, C++/CUDA, the cache policy and VNNI experiment) are provisional. See `docs/research.md` for alternatives and `docs/benchmarks.md` for evidence and next tests.
