# NemoChonk engine

Upstream `llama.cpp` `e251ff1f` (pinned in [`flake.nix`](../../flake.nix)) plus the files here. [Settings, measurements and rejected ideas](../../docs/nemochonk-tuning.md) are in the guide; this page is for changing the engine.

| Path | What it is |
|---|---|
| `src/llama-moe-host-pool.h` | Pinned RAM copy of recently used experts, filled by reader threads |
| `src/llama-moe-read-ahead.h` | Pinned ring that reads the next experts from the SSD while the GPU computes a wide prompt batch |
| `patches/` | Edits to upstream files, one concern each, applied in name order. Each message says why it exists |
| `package.nix` | `nemochonk-source` (patched tree), `server-nemochonk`, and the check that every patch applies without fuzz |
| `serve`, `fetch` | Launcher with the VRAM and RAM sizing; verified model download |
| `dev/` | Edit, build and validate a working tree; offline tests of the launcher |
| `bench/` | Decode A/B, graded session, kernel comparison, trace replays and [coding tasks in two harnesses](../../docs/long-agent.md#coding-tasks-in-two-harnesses) |

## How an expert reaches the GPU

1. Each layer's router selects experts **before** its attention runs (`0003`), and guesses the next layer's.
2. The cache keeps used experts in fixed VRAM slots. During generation it also borrows the idle prompt scratch (`0004`).
3. A missing expert comes from the host pool on a second stream while the attention computes (`0002`). Without a pool copy it is read from the SSD.
4. Prompt batches of at least 1,024 tokens need more experts than fit, so they bypass the slots. Read-ahead (`0007`) keeps the SSD busy during compute, and the experts [upload during the attention](../../docs/nemochonk-tuning.md#overlapped-uploads) (`0009`). During replies, the idle read-ahead ring is lent to the host pool (`0015`). The host pool [takes over the experts that the text uses most](../../docs/nemochonk-tuning.md#the-pool-follows-the-text) (`0010`), and keeps experts [by decayed use](../../docs/nemochonk-tuning.md#ranking-the-pool) (`0011`). Loaded weights leave no file pages behind (`0012`), which makes room for it.
5. Slicing (`0006`) and fixed regions for expert copies (`0005`) shrink the prompt scratch, which leaves more VRAM for slots. The wide-batch IQ1_M kernel (`0013`) does the same for [IQ2_S](../../docs/nemochonk-tuning.md#smaller-experts-gsq-rco-iq2_s). Per-layer whole pinning (`LLAMA_MOE_CACHE_HOST_WHOLE_LAYER=1`, default) pins the earliest MoE layers in singleton pool classes up to `size/3`, fixing Layer 3 being grouped with later layers. Zero-sync per-turn cache deltas (`0016`, `LLAMA_MOE_CACHE_TURN_STATS`, default `1`) log hit rates, pool reads/waits, useful vs wasted VRAM prefetches, read-ahead waits and borrowed-bank refills at every slot release. Adaptive guess depth (`0017`, `LLAMA_MOE_CACHE_ADAPT`, default `1`) adjusts active `n_guess` (`16 ↔ 8 ↔ 4`) from rolling 32-token pool read pressure with hysteresis and cooldown, preventing SSD thrashing under reduced desktop pools with zero graph rebuilds.

## Changing it

```sh
dev=engines/nemochonk/dev
$dev/tree checkout              # build/nemochonk/src: upstream + one commit per patch; src/ is linked, not copied
$dev/tree build                 # incremental; the first build takes about 10 minutes
cd build/nemochonk/src
git commit -a --fixup=':/slice wide prompt'   # or a new commit for a new concern
cd -; $dev/tree export          # folds the fixups and rewrites patches/
git add engines/nemochonk; $dev/tree check    # the packaged source equals what you tested
```

Edits to `src/*.h` land in this repository directly. `$dev/tree snapshot NAME` freezes a build behind the real launcher for comparisons.

## Rules

- **CUDA kernels** (`0001`, any `.cu` file) are written by GPT-6.3 Astra subagents only.
- **Output must not change.** Compare builds at the same `--moe-cache-mib`, because [cache size alone changes logits](../../docs/nemochonk-tuning.md#scratch).
- **One model process at a time**, never during a build, and only when the [host guide](../../docs/host32.md#abrupt-resets) allows GPU runs.
- Changing buffer sizes means updating the profile table in `serve`: measure with `dev/buffers`.

## Checks

| After changing | Run |
|---|---|
| Anything | `nix flake check`; `dev/tree check` |
| Any engine code | `dev/parity.py run SERVER OUT` for the old and new build, then `dev/parity.py compare`. Builds before patch `0008` [did not always repeat](../../docs/nemochonk-tuning.md#repeatability) |
| `llama-moe-read-ahead.h` | `dev/tree test GGUF`: compares uploaded experts with the file, including failing reads |
| Scratch, pool, cache or launcher defaults | `nix build .#server-nemochonk -o build/server-nemochonk`, then `dev/sessions OUT smoke short mid deep full` |
