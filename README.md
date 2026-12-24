# ram-altman

Local inference on an i5-11400, RTX 3080 10 GB and [32 GB DDR4-3200](docs/host32.md). The main goal is **fast, correct NemoChonk sessions with large working histories**. [Nemotron Labs Cascade 3 30B A3B](docs/cascade.md) is a second, agent-only investigation.

## Serve NemoChonk Nano on NixOS

```sh
engines/nemochonk/fetch UD-Q2_K_XL   # only if missing; 38.33 GB
nix run .#nemochonk                # 65,536 positions; also the default `nix run`
# Stop that server before using a different profile:
nix run .#nemochonk -- --long      # 204,800 positions, experimental
```

Open [Llama Chat](http://127.0.0.1:18080/) or use model `nemochonk` at `http://127.0.0.1:18080/v1` (OpenAI) or `http://127.0.0.1:18080` (Anthropic). The default host pool can pin about 24 GiB. Both engines target [9.5 GiB total VRAM including desktop](docs/long-agent.md#vram-target). See [settings, memory tradeoffs and measurements](docs/nemochonk-tuning.md). Run **one server at a time**.

The tuned engine processed a 50K prompt in about 50 seconds and generated the answer at 57.1 committed tokens/s. The 205K profile has a startup check, not a deep-context benchmark. See the [next experiments and serial GPU queue](docs/roadmap.md#resume-here), [agent workload](docs/long-agent.md) and [host reset history](docs/host32.md#unexplained-reset--23-december-2026).

## Repository

- `engines/nemochonk/` — SM86 and expert-cache patch on the upstream `llama.cpp` pin.
- `engines/cascade/` — pinned community quant candidates for the unmodified upstream control.
- `tools/`, `bench/`, `tests/` — launchers, measurements and checks. Run `nix flake check`; live GPU runs are separate.
- [Documentation index](docs/INDEX.md) and `results/` — methods, measurements and history.
- `engines/qwen4/` — [retired reference](docs/qwen4-roadmap.md). The old `.#qwen4`, `.#chat`, `.#agent`, `.#long` and `.#max` presets still refer to Qwen4 and require restored weights.
