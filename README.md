# ram-altman

Local inference on an i5-11400, RTX 3080 10 GB and [32 GB DDR4-3200](docs/host32.md). The main goal is **fast, correct NemoChonk sessions with large working histories**. [Nemotron Labs Cascade 3 30B A3B](docs/cascade.md) is a second, agent-only investigation.

## Serve NemoChonk Nano on NixOS

```sh
engines/nemochonk/fetch UD-Q2_K_XL # only if missing; 38.33 GB
nix run .#nemochonk                # 65,536 positions; also the default `nix run`
# Stop that server before using a different profile:
nix run .#nemochonk -- --long      # 204,800 positions
nix run .#nemochonk -- --budget N  # smallest profile that holds N positions, including the reply
```

Open [Llama Chat](http://127.0.0.1:18080/) or use model `nemochonk` at `http://127.0.0.1:18080/v1` (OpenAI) or `http://127.0.0.1:18080` (Anthropic). The default host pool pins up to 22 GiB of RAM (20 GiB with `--long`). Both engines target [9.5 GiB total VRAM including desktop](docs/long-agent.md#vram-target). See [settings, memory tradeoffs and measurements](docs/nemochonk-tuning.md). Run **one server at a time**.

In tested agent sessions it imports a 50K prompt in 41 s and a 180K prompt in 206 s, starts most follow-ups in under a second and generates 26–48 tokens/s ([sessions](docs/long-agent.md#50k-to-180k-sessions)). See the [current state and planned work](docs/roadmap.md#resume-here) and the [host status](docs/host32.md#abrupt-resets) before running anything on the GPU.

## Repository

| Path | What is there |
|---|---|
| [`engines/nemochonk/`](engines/nemochonk/README.md) | The main engine: source files, patches, launcher, development tools and benchmarks |
| [`engines/cascade/`](engines/cascade/README.md) | Launcher and pinned quants on the unmodified upstream engine |
| [`engines/qwen4/`](engines/qwen4/README.md) | Retired engine with its own benchmarks and tests |
| `nix/`, `flake.nix` | Shared upstream build; each engine's `package.nix` returns its packages, apps and checks |
| `tools/` | Shared by the launchers and benchmarks: model lock, VRAM sizing, chat client |
| `bench/`, `tests/` | Agent sessions, host meters, graders and prompts used by more than one engine, and their offline tests |
| [`docs/`](docs/INDEX.md), `results/` | Guides, then history in `docs/archive/`; audited measurements |

`nix flake check` runs every offline check. GPU runs are separate. `build/` is ignored and temporary.
