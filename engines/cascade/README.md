# Cascade 3 engine

Stock upstream `llama.cpp` from [`nix/upstream.nix`](../../nix/upstream.nix), used for agent workflows only. [Status, quant comparison and open questions](../../docs/cascade.md).

- `serve`: launcher. Set `MODEL`; it holds the shared model lock and sizes the expert cache.
- `quants.json`: pinned repository, revision, size and SHA-256 of each candidate.
- `quants.py`: checks the pinned headers, or downloads and verifies one file with `--fetch`.
