# Why start with llama.cpp on the RTX 3080?

*Source review, 17–18 December 2026. See [local measurements](archive/benchmarks.md) and the [current serving priorities](roadmap.md#optimization-order).*

## Decision

- **Current build.** nixpkgs llama.cpp **v1.1.1** with bundled **GGML 1.2.0**, run as a native CPU backend plus a separately built **CUDA sm86 plugin** (CUDA 13.5 dev environment). It already runs the Qwen4 graph with lazy PLE and either static or cached experts. All correctness references come from this build.
- **Candidate upgrade.** Upstream [`858a5fe`](https://github.com/ggml-org/llama.cpp/commit/858a5fe92ce14f6609dedddaec987290147a7cac) has native DFlash2 tap handling and NemoChonk support. It is not a drop-in replacement.
- **First challenger.** Magnitude [`fec4024`](https://github.com/magnitudedev/magnitude/commit/fec4024a5d158c6f66be1c96cf9d698fe7568926).
- **Memory constraint.** The expert working set exceeds VRAM. Expert hits can avoid both PCIe and disk traffic. Measure placement and page faults across [agent turns](archive/agent.md) before replacing individual kernels.

| Item | Pin | Role |
|---|---|---|
| llama.cpp | nixpkgs v1.1.1 / GGML 1.2.0 | Current build and reference |
| llama.cpp | `858a5fe` | Candidate for native DFlash2 taps and Nano; the pin uses a [backport](archive/experiments.md#3-native-mtp-and-dflash2) |
| ISTA GGUF | [`97be0ad8`](https://huggingface.co/api/models/ISTA-DASLab/Qwen4-35B-A3B-GSQ-RCO-GGUF/tree/97be0ad8caca2bdc547333da095d8551bc8019c2?recursive=true): shard 1 15,537,914,144 B; Q8_0 PLE 21,760,487,616 B | User baseline |
| ISTA card | [`38e9fe26`](https://huggingface.co/ISTA-DASLab/Qwen4-35B-A3B-GSQ-RCO-GGUF/blob/38e9fe264223145a2c0b52e77d569da0a1161e9f/README.md) | Five IQ tasks, four K tasks; MTP patch; optional Q3_K_XL |
| BF16 PLE | 40,960,917,696 B | Quality reference |
| gpu-unlock | source reviewed at [`7eb51bc`](https://github.com/Zagitta/gpu-unlock/tree/7eb51bccae0a0b7e599e084d971170e9a1e82d0c) | Installed |

**On file hashes.** The local IQ3_XXS shard predates ISTA's 7 December MTP update. The old and new hashes for verification are in ISTA's [patch manifest](https://huggingface.co/ISTA-DASLab/Qwen4-35B-A3B-GSQ-RCO-GGUF/blob/38e9fe264223145a2c0b52e77d569da0a1161e9f/mtp-patch/mtp-patch-20261207.json). The [XL fetcher](../engines/qwen4/fetch-q3-xl) checks the separate K build against its pinned SHA-256. The [HTTP comparison](serving.md#quant-comparison) used plain decoding and a shared Q8_0 PLE.

**Version caveat.** This runner uses mmap and the [v1.1.1 host-side cache](https://github.com/ggml-org/llama.cpp/blob/v1.1.1/src/llama-moe-cache.cpp). Port the loader, cache and draft path together when testing newer upstream. Keep llama.cpp's MIT notice with redistributions, including the IQ3 codebook compiled from its header.

## Qwen4 architecture and why memory binds

[Qwen4-35B-A3B](https://huggingface.co/Qwen/Qwen4-35B-A3B/blob/c93e56b88723044caa5fb44d752795e41f7a0cc8/config.json) has these properties:

- 40 blocks: 10 repetitions of three Gated DeltaNet layers (16 Q/K and 32 V heads, dim 128) followed by one Qwen Sparse Attention layer (16 Q heads, 2 KV heads, dim 256, a 4×128 indexer, and a 2,048-token selection budget).
- 256 routed experts per block, with 8 selected plus one shared. Hidden width is 2,048 and expert width is 512.
- Four hyper-connection streams.
- A hashed n-gram embedding (PLE) at layer 2 that gathers **16 rows per token**.

The selection budget limits which tokens attention reads. It does not limit stored history. At F16, llama.cpp stores **25,600 B per position** for KV plus index keys (200 MiB at 8K), and one recurrent state takes about **63 MiB** ([index cache](https://github.com/ggml-org/llama.cpp/blob/858a5fe92ce14f6609dedddaec987290147a7cac/src/llama-memory-hybrid-idx.cpp#L50-L72)).

The name "IQ3_XXS" describes a mixed file. **Only 10 of the 120 routed tensors are IQ3_XXS**; 66 are IQ3_S, and the rest range down to IQ1_M ([allocation](https://huggingface.co/ISTA-DASLab/Qwen4-35B-A3B-GSQ-RCO-GGUF/blob/38e9fe264223145a2c0b52e77d569da0a1161e9f/tensor-allocation/Qwen4-35B-A3B-GSQ-RCO-IQ3_XXS.rco-allocation.txt)). Key sizes:

- Routed weights: **11,548 MiB**.
- GPU-eligible weights: about **13.07 GiB**.
- Routed weights selected per plain token: **360.875 MiB**.

Moving the first N layers' experts to the CPU (`--n-cpu-moe N`) shifts weight as follows. These figures are weight arithmetic only and exclude buffers, the desktop and PLE page cache:

| N | GPU (GiB) | Host incl. embedding (GiB) |
|---:|---:|---:|
| 18 | 8.45 | 5.56 |
| 20 | 7.86 | 6.15 |
| 22 | 7.22 | 6.80 |

The Q8_0 table is 20.27 GiB, and 16 GB of RAM cannot hold it resident. It is read lazily from NVMe. Each token's 16 rows total about 2,176 B at Q8_0, or about 4 KiB at BF16, scattered across pages. PLE therefore costs latency and page-cache footprint, not bandwidth ([hash and prefetch](https://github.com/ggml-org/llama.cpp/blob/858a5fe92ce14f6609dedddaec987290147a7cac/src/models/qwen4exp.cpp#L1616-L1693)).

Other projects use host-memory budgets that do not transfer to 16 GB:

- [qwen4_fast](https://github.com/chenwainuo/qwen4_fast/blob/HEAD/docs/BENCHMARKS.md#L106-L114) uses 22.96 GiB of host buffers.
- [Tintero](https://github.com/GodGMN/tintero/blob/HEAD/docs/qwen4/README.md#ista-gsq-rco-iq3_xxs-on-cuda) pins 11.28 GiB.

Static placement avoids a permanent host bank for GPU-only layers. Dynamic cache entries can duplicate file-backed host pages until the kernel reclaims them. The combined mode uses a fixed GPU suffix to shrink the host working set and a cache for the remaining layers.

## GSQ/RCO quality is separate from decoding

[GSQ](https://arxiv.org/abs/2604.18556) learns scalar quantization assignments and scales. [RCO](https://arxiv.org/abs/2605.00649) allocates precision under a size budget. The [IQ builds](https://huggingface.co/ISTA-DASLab/Qwen4-35B-A3B-GSQ-RCO-GGUF#method) use importance-aware GGML IQ grids for the routed experts rather than learning new IQ codebooks. ISTA reports 3.25 bpw for the main model excluding embedding, PLE and MTP.

The CUDA IQ path can use integer kernels on Q8_1 activations: MMVQ/DP4A for small batches and INT8 MMA for larger ones ([IQ3 dot](https://github.com/ggml-org/llama.cpp/blob/858a5fe92ce14f6609dedddaec987290147a7cac/ggml/src/ggml-cuda/vecdotq.cuh#L1236-L1269); [MMQ gate](https://github.com/ggml-org/llama.cpp/blob/858a5fe92ce14f6609dedddaec987290147a7cac/ggml/src/ggml-cuda/mmq.cu#L127-L140)). GGML CPU IQ3_S instead consumes Q8_K.

Speculative decoding (MTP or DFlash2) changes something different: how many tokens each target pass commits. PLE is a trained input lookup and is unrelated to n-gram speculation.

ISTA's published quality results all use **BF16 PLE at `xhigh`** effort:

- **Dec 16 card, five tasks:** 76.08 vs 75.91 for BF16. Single seeds on the agent tasks, with regressions on AIME and GPQA.
- **Dec 6 card (`97be0ad8`), three tasks:** 84.59 vs 84.97 (99.6%).

ISTA states plainly that **Q8_0 PLE was not benchmarked**. The honest summary is "near BF16 on these tests", and only for the BF16 table. Q8_0-versus-BF16 PLE should be measured as KL divergence and top-token agreement on the current build.

## gpu-unlock is installed and the cap appears lifted

Local measurements (see [benchmarks](archive/benchmarks.md)):

- **118.56 TFLOP/s** with FP16 inputs and FP32 accumulation.
- **118.60 TFLOP/s** with FP16 inputs and FP16 accumulation.
- **24.45 GB/s** pinned host-to-device at 1.5 MiB transfers, on PCIe 4.0 x16.

On a stock card, FP32-accumulate runs at roughly half the FP16-accumulate rate. The PNY 3080 10 GB stock figures were 64.88 vs 112.51, and its unlocked FP32-accumulate figure was 110.14 ([#14](https://github.com/Zagitta/gpu-unlock/issues/14)). The local parity between the two modes is consistent with the cap being lifted. Without a paired stock run on this card, that is an inference, not a confirmation.

For decode, the effect should be near zero. Routed experts use integer paths that the unlock does not accelerate. The same PNY report found **under 1% change** across four quantized llama.cpp runs.

Prefill, a floating-point drafter and any batched expert path that dequantizes into floating-point GEMM are candidates. Qwen4's 16/32-head GDN layers pass the GA10x BF16 tensor-core guard ([shape guard](https://github.com/ggml-org/llama.cpp/blob/858a5fe92ce14f6609dedddaec987290147a7cac/ggml/src/ggml-cuda/gated_delta_net.cu#L394-L429)). Using the PNY BF16 ratio r = 1.734, Amdahl's law gives **1.044× if f = 10%** of prefill time is spent in that kernel, and **1.145× if f = 30%**. f has not been measured.

The module is privileged, loads before the driver, and its effect is lost on power loss. Every benchmark record must state whether the unlock is active. No further work on it is justified until a prefill trace shows a large BF16 share.

## Conditional ceilings for expert traffic

These are upper bounds that assume transfer bandwidth is the only limit. They are not predictions:

- **Qwen4, all selected routed bytes over PCIe:** 378.4 MB ÷ 24.45 GB/s = 15.5 ms, so **≤64.6 tok/s**.
- **Qwen4, 25% of those bytes over PCIe:** 3.87 ms per token. At 40–50 tok/s a token takes 20–25 ms, so this share is material but not the whole budget.
- **NemoChonk Nano, all selected bytes over PCIe:** 935.9 MB per token, so **≤26 tok/s**. Reading from SSD lowers this further (see the Nano section).

The 1.5 MiB microbenchmark does not reflect scattered ~1.1 MiB expert records or mapped host reads. Expert coverage is the main lever: [Colibri](https://github.com/JustVugg/colibri/issues/3291) on a 3080 10 GB (with 32 GB RAM) covered 73% of routes with 29% of experts resident.

## Speculation: native MTP, then DFlash2

**Native MTP.** On an H200 with this exact quant, MTP at depth 3 gave **0.9–1.5×** speed with 42–76% acceptance ([ISTA card](https://huggingface.co/ISTA-DASLab/Qwen4-35B-A3B-GSQ-RCO-GGUF/blob/38e9fe264223145a2c0b52e77d569da0a1161e9f/README.md)). The local `97be0ad8` shard still carries the pre-7-December MTP head. Qwen says the main weights are unchanged, so MTP results on the unpatched file describe the old head.

**Expert fan-out.** A draft of depth 3 can touch up to 32 distinct experts per layer, which strains a 10 GB cache.

**DFlash2.** The [RadixArk drafter](https://huggingface.co/RadixArk/Qwen4-35B-A3B-Dflash2) (Apache-2.0) has 5 layers and 395M parameters, and borrows the target's embedding and output head. llama.cpp fixed tap handling in [#33695](https://github.com/ggml-org/llama.cpp/pull/33695) and [#34791](https://github.com/ggml-org/llama.cpp/pull/34791). The pin lacks those fixes. The [experimental backport](archive/experiments.md) requires a prepared GGUF carrying `dflash.target_feature_tap=attn_input`. ik_llama.cpp uses a different key, `dflash.target_tap`.

**Published DFlash2 results:**

- RTX PRO 6000: code went **210→434** tok/s, but prose went **210→203** ([docs](https://github.com/ggml-org/llama.cpp/blob/858a5fe92ce14f6609dedddaec987290147a7cac/docs/speculative.md)).
- Magnitude on a 4080 SUPER with this quant ([log](https://github.com/user-attachments/files/36476253/inference.log)): one request reached **162 tok/s** with 4.65 accepted draft tokens per round. Another fell to **38.6 tok/s** with 0.97 accepted. For the second request, the logged timings imply about 42 tok/s with drafting versus 43 tok/s without.

Speculation can therefore be break-even or worse. Each configuration must be compared against `none` on the same prompts.

## Challengers and alternatives

**Magnitude (Apache-2.0, vendors MIT ggml code).** Its catalog pins ISTA **`97be0ad8` with Q8_0 PLE** plus a BF16 DFlash2 GGUF ([catalog](https://github.com/magnitudedev/magnitude/blob/fec4024a5d158c6f66be1c96cf9d698fe7568926/inference/catalog/models.json#L430-L512)). That matches the local baseline, so a same-artifact comparison is possible. Its scheduling works as follows:

- **Resolver.** Per layer, it sorts distinct missed experts by fewest rows. It sends a CPU prefix only if that strictly lowers max(CPU time, GPU time) compared with GPU-only, and all rows of an expert follow the same choice ([resolver](https://github.com/magnitudedev/magnitude/blob/fec4024a5d158c6f66be1c96cf9d698fe7568926/inference/engine/kernels/kernels/streaming/resolve.hpp#L260-L347)).
- **CPU gate.** CPU service must pass a qualification test and must have residual RAM bandwidth available ([gate](https://github.com/magnitudedev/magnitude/blob/fec4024a5d158c6f66be1c96cf9d698fe7568926/inference/engine/cost-model/src/expert_lines.rs#L718-L795)).
- **Disjoint cover.** Host memory fills with experts that are not already in VRAM ([cover](https://github.com/magnitudedev/magnitude/blob/fec4024a5d158c6f66be1c96cf9d698fe7568926/inference/engine/executor/src/experts/directory/mod.rs#L1735-L1877)).
- **Pin budget.** Pinned memory is clamped to what the machine can supply after an OS reserve ([pin budget](https://github.com/magnitudedev/magnitude/blob/fec4024a5d158c6f66be1c96cf9d698fe7568926/inference/engine/executor/src/experts/bank/derived.rs#L211-L246)).
- **PLE.** The table is streamed by row ([BankTable](https://github.com/magnitudedev/magnitude/blob/fec4024a5d158c6f66be1c96cf9d698fe7568926/inference/engine/executor/src/planning/bank/table.rs#L6-L29)).
- **DMA pipeline.** Disabled under Windows WDDM, kept on native Linux ([plan](https://github.com/magnitudedev/magnitude/blob/fec4024a5d158c6f66be1c96cf9d698fe7568926/inference/engine/executor/src/planning/bank/mod.rs#L726-L824)).
- **Thread counts.** On a six-core CPU it only tries 1, 2, 4 and 6 threads, never 3 or 5 ([candidates](https://github.com/magnitudedev/magnitude/blob/fec4024a5d158c6f66be1c96cf9d698fe7568926/inference/engine/executor/src/experts/compute.rs#L316-L450)).
- **Verification.** The [draft controller](https://github.com/magnitudedev/magnitude/blob/fec4024a5d158c6f66be1c96cf9d698fe7568926/inference/engine/generation/src/draft_control.rs) adapts depth and can fall back to plain decoding. Validate target-sampled prefix acceptance, stop handling, recurrent-state rollback and feature taps before comparing accepted tokens per second. Completed blocks 19/23/27/31/35 correspond to inputs of the next blocks in [Magnitude's graph](https://github.com/magnitudedev/magnitude/blob/fec4024a5d158c6f66be1c96cf9d698fe7568926/inference/engine/families/qwen4exp/src/family.rs#L60-L89).

**Other options, briefly:**

- **[ik_llama.cpp](https://github.com/ikawrakow/ik_llama.cpp) (MIT):** Qwen4, DFlash2 and an expert cache.
- **Colibri (Apache-2.0):** 37–41 tok/s, or 44–56 with MTP, on a 3080 with 32 GB RAM and Q8_0 PLE.
- **Tintero and Strata (MIT):** bounded host pools and IQ-pair parity tests, respectively.
- **vLLM:** its GGUF adapter for this model was closed unmerged.
- **SGLang:** its offload recipe assumes 64 GB RAM.
- **KTransformers:** BF16/FP8 experts alone exceed 16 GB.
- **[ExLlamaV3](https://github.com/turboderp-org/exllamav3/releases/tag/v1.7.0):** useful EXL3 alternative, a different quantization experiment.
- **[PowerInfer](https://github.com/Tiiny-AI/PowerInfer):** neuron sparsity and specialized predictor weights do not implement top-8 MoE routing.
- **CUTLASS/FlashInfer:** useful only once a specific kernel bottleneck has been traced.

## NemoChonk Nano

[Nano](https://huggingface.co/mistralai/NemoChonk-Nano-95B-A7B-Preview/blob/734979ee6f2e51b194a223139ce58b00f7a6dde2/params.json) has 95.2B total and 6.7B active parameters, no PLE table, and ~2.5× smaller KV/index cache than Qwen4 (~5.4 KB/pos at Q8_0 across 8 single-KV-head layers).

- **Layers (upstream `src/models/nemochonk.cpp`):** 32 GDP recurrent layers (24/24 heads, `r=3` Householder steps per token, `v=64` padded to 128), 8 sparse MQA layers (16 Q heads, 1 KV head, dim 256, top-2,048 unpooled indexer), 28 routed MoE layers and 4 dense FFN layers, with 3-stream wide residuals.
- **Experts:** 512 per MoE layer, top-10 selected plus one shared, 768-wide latent bottleneck, 4,096 intermediate, 2-tensor (`up`/`down`) ReLU² MoE. Native MXFP4 pool is **44.625 GiB** (892.5 MiB active/token).
- **Pre-attention shortcut:** `nemochonk.cpp` computes `shortcut = read(hc_moe_read, ffn_pre_exp_norm)` **before** GDP/MQA attention, so a custom async scheduler could overlap routed expert H2D transfers with the full attention/GDP block rather than just a shared expert.
- **Upstream `llama.cpp` status:** nixpkgs `v1.1.1` has zero NemoChonk support. Upstream HEAD (`e251ff1f`) includes `nemochonk.cpp`, 2-tensor `llama-moe-cache`, `LLAMA_MOE_CACHE_DIRECT_IO` and `use_kv_rows` sparse attention. Keep a separate dual-pinned `llama-upstream` build so Qwen4's `v1.1.1` + SM86 patches remain untouched.

### Unsloth Dynamic GGUF breakdown (`230bd636`)

Parsed directly from the GGUF tensor headers at `unsloth/NemoChonk-Nano-95B-A7B-Preview-GGUF` (revision `230bd63684ec5070de38c6feecec8ce2767de429`). Transfer ceilings are upper bounds assuming 0% cache hits at the [measured desktop rates](archive/benchmarks.md#gpu-and-nvme) (24.45 GB/s PCIe H2D; Crucial P3 Gen3×4 NVMe 3.49 GB/s QD8 / 2.06 GB/s QD1).

| Quant | File GB | Routed pool | Active / tok | Dense + out (emb on CPU) | Routed types | Unsloth Top-1 / KLD | 0%-hit PCIe | 0%-hit NVMe (QD8 / QD1) |
|---|---:|---:|---:|---:|---|---|---:|---:|
| `UD-IQ2_XXS` | 26.76 | 21.70 GiB | 434 MiB | 2.78 GiB (+0.42 emb) | 25 IQ2_XXS, 13 IQ1_S, 9 IQ2_XS, 9 IQ2_S | 81.84% / 0.2286 | 53.7 tok/s | 7.7 / 4.5 tok/s |
| `UD-Q2_K_XL` | 38.33 | 31.95 GiB | 639 MiB | 3.21 GiB (+0.52 emb) | 27 IQ3_XXS, 16 IQ3_S, 8 IQ2_S, 3 IQ2_XS, 2 Q2_K | 91.27% / 0.0512 | 36.5 tok/s | 5.2 / 3.1 tok/s |
| `UD-IQ3_XXS` | 41.40 | 34.69 GiB | 694 MiB | 3.34 GiB (+0.52 emb) | 24 IQ3_XXS, 10 MXFP4, 8 IQ3_S, 6 Q3_K, 6 Q2_K, 2 IQ2_S | 92.19% / 0.0418 | 33.6 tok/s | 4.8 / 2.8 tok/s |
| `UD-Q3_K_XL` | 49.91 | 42.36 GiB | 847 MiB | 3.48 GiB (+0.62 emb) | 43 MXFP4, 9 IQ3_S, 4 IQ3_XXS | 96.28% / 0.0081 | 27.5 tok/s | 3.9 / 2.3 tok/s |
| `UD-Q4_K_XL` | 53.38 | 44.62 GiB | 893 MiB | 4.28 GiB (+0.80 emb) | 56 MXFP4 | 98.28% / 0.0016 | 26.1 tok/s | 3.7 / 2.2 tok/s |
| `UD-Q8_K_XL` | 58.02 | 44.62 GiB | 893 MiB | ~8.6+ GiB (BF16) | 56 MXFP4 | 100% / 0.0000 | 26.1 tok/s | 3.7 / 2.2 tok/s |

On 32 GB RAM (~25–27 GiB usable page cache) + 10 GB VRAM (~4–5 GiB expert cache after dense + KV + reserve): **`UD-IQ2_XXS`** fits 100% RAM-resident; **`UD-Q2_K_XL`** sits ~1.5–3 GiB over total RAM+VRAM (primary target to test dynamic vs static suffix vs `DIRECT_IO`); **`UD-IQ3_XXS` / `Q3_K_XL` / `Q4_K_XL`** spill progressively further onto Gen3×4 NVMe; **`UD-Q8_K_XL`** exceeds 10 GB VRAM on dense weights alone.

### Exact-zero weights (community audit vs local verification)

Contrary to the headline numbers circulated for **NemoChonk-Flash-422B** (37.3% exact-zero dead neurons, ~33.2 GiB), **NemoChonk-Nano-95B** has far fewer exact-zero weights. A full 29-layer scan of the native MXFP4 checkpoint ([HF discussion #64](https://huggingface.co/mistralai/NemoChonk-Nano-95B-A7B-Preview/discussions/64)) reported:

- **1,273,614 / 60,817,408 routed neurons (2.094%)** have all-zero `w2` (`ffn_down_exps`) columns (`+0.0` / `-0.0` split ~50/50), totaling **0.968 GiB** across all 29 MoE layers (so ~0.5–0.7 GiB in 2–3 bit GGUFs).
- **0 dead `w1` rows** — every dead `w2` column still has a non-zero `w1` row feeding it.
- **93.8% (1,194,262) sit in the first 8 target MoE layers** (macro layers `L05–L21`), peaking at `L05` (18.082% dead, ragged per-expert live counts 846–3,998 of 4,096).
- Because dead counts are ragged per expert and total only ~2%, **lossless ragged compaction is low-leverage on Nano** (unlike Flash-422B). Removing substantially more weights (e.g., REAP-style 25% expert pruning) is *lossy*.
- **Direct HTTP-range sample (rev `230bd636`, first 4 experts per layer, `ffn_down_exps.weight`):**
  - `UD-Q4_K_XL` (native `MXFP4`): `blk.3` **2,358 / 16,384 (14.392%)** dead `w2` columns (`[578, 526, 566, 688]`), `blk.4` **572 / 16,384 (3.491%)**, `blk.5` **1,075 / 16,384 (6.561%)**, `blk.34` **0 / 16,384 (0.0%)** — with **0.0% all-zero 32-element MXFP4 blocks** even on `blk.3`. This confirms HF #64's early-layer concentration and shows dead columns are scattered inside live blocks.
  - `UD-Q2_K_XL` (`Q2_K` / `IQ3_S` / `IQ2_S`) and `UD-IQ2_XXS` (`IQ1_S` / `IQ2_S`): **0.0% zero-scale 256-element superblocks** and **0/64 dead block columns** across `blk.3`, `blk.4`, `blk.5` and `blk.37`. Reclaiming those ~2% dead neurons would require column-level compaction before quantization, not dropping zero GGUF superblocks. Full-file local verification uses `engines/nemochonk/bench/inspect_gguf.py`.

**Hardware & license notes:**

- Mistral's reference stack requires **compute capability ≥ 9.0** ([check](https://github.com/mistral/Mistral5-NemoChonk-Preview/blob/16916ca8d880553d3fa46e40715654c1b6d2f2c3/vllm/models/mistral/mistral_large5/nvidia/mxfp4_routed_experts.py#L454-L460)); the RTX 3080 is 8.6.
- The 24/24-head GDP layers fail the GDN fast-path guard, so `gpu-unlock` has less to accelerate than on Qwen4.
- [NInfer-all `3ab4bf291d`](https://github.com/iamwavecut/ninfer-all/blob/3ab4bf291d/docs/mistral5.md) streams original MXFP4 from SSD (~8.39 GiB VRAM before display/state), bounded by NVMe bandwidth.
- The [model license](https://huggingface.co/mistralai/NemoChonk-Nano-95B-A7B-Preview/blob/main/LICENSE.md) requires a separate commercial agreement for MaaS operators and companies >US$1B revenue; internal-only evaluation is exempt.

## Measurement protocol

Freeze the following for every run: build, artifact revision, PLE table, unlock state, power limit, prompt, KV type, batch and ubatch sizes, cache warmth, reasoning effort and speculation setting. Report these separately:

- uncached prefill speed;
- time to first token;
- committed decode tok/s;
- p95 inter-token gap.

Check quality as KL divergence and top-token agreement against a v1.1.1 run with speculation off. When moving to `858a5fe`, set `LLAMA_MOE_CACHE_IN_GRAPH=0`, because [#34508](https://github.com/ggml-org/llama.cpp/issues/34508#issuecomment-7793908672) reported 94.558% agreement with in-graph lookup on (that was an RTX 5080 at different precision, not this setup).

## Papers

- Speculative decoding: [Leviathan et al., ICML 2023](https://arxiv.org/abs/2211.17192).
- [DFlash, ICML 2026](https://arxiv.org/abs/2602.06036).
- CPU/GPU expert scheduling: [Fiddler, ICLR 2025](https://arxiv.org/abs/2402.07033); [HybriMoE, DAC 2025](https://arxiv.org/abs/2504.05897).
- Speculation-aware caching: [CCAMoE](https://arxiv.org/html/2611.28550v1), 1.34× on a 3080 10 GB but with 128 GB RAM; [Specter](https://arxiv.org/html/2511.14102v3).
