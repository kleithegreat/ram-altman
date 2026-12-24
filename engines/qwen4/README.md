# Qwen4 engine (retired)

Frozen on 23 December 2026: the weights were removed, and the code, checks and results are kept as references. Do not schedule runs. [Final state and unfinished ideas](../../docs/archive/qwen4-roadmap.md); [how to restore it](../../docs/archive/serving.md).

It interposes hooks on the nixpkgs `llama.cpp` release instead of patching upstream, so nothing here is shared with NemoChonk's engine.

- `src/`: one-shot runner, server hooks, scratch loan and staging.
- `kernels/`, `cuda/`: SM86 kernels and their standalone backend build.
- `serve`, `start`, `qwen`, `model-paths.sh`, `fetch`, `fetch-q3-xl`: launchers, presets and downloads.
- `bench/`: its probes, audits and reports; `bench/archive/` holds the one-off experiments.
- `tests/`: Python tests run with `python3 -m unittest discover -s engines/qwen4/tests`; the C++ tests run while the package builds.

Scripts run from the repository root. Reports and commits from before 24 December 2026 use the old `bench/`, `tools/` and `tests/` paths.
