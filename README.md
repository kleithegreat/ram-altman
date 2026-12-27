# ram-altman

Local inference on an i5-11400, RTX 3080 10 GB and [32 GB DDR4-3200](docs/host32.md). The main goal is **fast, correct NemoChonk sessions with large working histories**.

## Serve NemoChonk Nano on NixOS

```sh
engines/nemochonk/fetch GSQ-RCO-IQ2_S # only if missing; 34.05 GB
nix run .#nemochonk                # 65,536 positions; also the default `nix run`
# Stop that server before using a different profile:
nix run .#nemochonk -- --long      # 204,800 positions
nix run .#nemochonk -- --budget N  # smallest profile that holds N positions, including the reply

# Optional Abiray build (separate download, same server address):
engines/nemochonk/fetch Uncensored-GSQ-RCO-IQ2_S # only if missing; 34.28 GB
nix run .#nemochonk -- --uncensored             # also accepts --long or --budget N
```

Open [Llama Chat](http://127.0.0.1:18080/) or use model `nemochonk` at `http://127.0.0.1:18080/v1` (OpenAI) or `http://127.0.0.1:18080` (Anthropic). The launcher sizes itself for [9.5 GiB of VRAM](docs/long-agent.md#vram-target) and [29.5 GiB of RAM](docs/nemochonk-tuning.md#ram-target) in use, including the desktop. See [settings, memory tradeoffs and measurements](docs/nemochonk-tuning.md). Run **one server at a time**.

In tested agent sessions it imports a 50K prompt in 36 s and a 180K prompt in 204 s, starts follow-ups in under a second and generates 30–54 tokens/s ([sessions](docs/long-agent.md#50k-to-180k-sessions)). See the [current state and planned work](docs/roadmap.md#resume-here) and the [host status](docs/host32.md#abrupt-resets) before running anything on the GPU.

## Repository

| Path | What is there |
|---|---|
| [`engines/nemochonk/`](engines/nemochonk/README.md) | The main engine: source files, patches, launcher, development tools and benchmarks |
| [`engines/qwen4/`](engines/qwen4/README.md) | Retired engine with its own benchmarks and tests |
| `nix/`, `flake.nix` | Shared upstream build; each engine's `package.nix` returns its packages, apps and checks |
| `tools/` | Shared by the launchers and benchmarks: model lock, VRAM sizing, chat client |
| `bench/`, `tests/` | Agent sessions, host meters, graders and prompts used by more than one engine, and their offline tests |
| [`docs/`](docs/INDEX.md), `results/` | Guides, then history in `docs/archive/`; audited measurements |

`nix flake check` runs every offline check. GPU runs are separate. `build/` is ignored and temporary.
