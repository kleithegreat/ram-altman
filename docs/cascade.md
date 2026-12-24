# Nemotron Labs Cascade 3 30B A3B · agent-only intake

**23 December 2026: two verified local weights and stock launcher.** Use the [single GPU queue](roadmap.md#next-wave-ownership-and-dependencies). The goal is successful edits, tool use and recovery after substantial repo histories, not general chat.

## What actually fits?

[NVIDIA card and configuration, `23c98627`](https://huggingface.co/nvidia/Nemotron-Labs-Cascade-3-30B-A3B/tree/23c98627bbd8895ab66fa8fc4d489e54a0999ffa): hybrid Nemotron-H, 23 Mamba-2 blocks, 23 MoE blocks (6 of 128 experts plus shared), six attention blocks. Configured maximum 1,048,576 positions. No PLE. This limit says nothing about useful retrieval, prefill time or VRAM on this host.

Community GGUFs exist. We read the first 8 MiB per file from [0xref/FiskQ](https://huggingface.co/0xref/Nemotron-Labs-Cascade-3-30B-A3B-FiskQ-GGUF/tree/fd6b1029c9f1d49ffa9c830bfe806ebef840be0e) and [bartowski](https://huggingface.co/bartowski/Nemotron-Labs-Cascade-3-30B-A3B-GGUF/tree/c7f1d2f6a84bee199e8f31f2d7ae92b308beb1f5). [mradermacher i1](https://huggingface.co/mradermacher/Nemotron-Labs-Cascade-3-30B-A3B-i1-GGUF/tree/5f6c4dfb26a4bbc4b443187c8ad2c08d86123e21) is another option. The four audited directories identify `nemotron_h_moe`, cover the advertised length and embed the exact [NVIDIA template](https://huggingface.co/nvidia/Nemotron-Labs-Cascade-3-30B-A3B/blob/23c98627bbd8895ab66fa8fc4d489e54a0999ffa/chat_template.jinja) (`4b82ee81…`). Full-file hashes in [pins](../engines/cascade/quants.json) are publisher metadata, checked again on download. See [header records](../results/cascade-headers.jsonl).

| GGUF | File GiB | Routed GiB | Other tensors GiB | Routed tensor types | Selected MiB/token |
|---|---:|---:|---:|---|---:|
| FiskQ-IQ4_NL | 17.25 | 15.46 | 1.78 | 45 IQ4_NL, 1 Q5_0 | 742.2 |
| FiskQ-Q5_0 | 20.32 | 18.14 | 2.18 | 29 Q5_0, 15 IQ4_NL, 2 Q8_0 | 870.7 |
| Q4_K_S | 20.91 | 19.22 | 1.68 | 35 Q5_0, 11 Q5_1 | 922.4 |
| Q4_K_M | 23.03 | 21.26 | 1.76 | 35 Q5_0, 11 Q8_0 | 1,020.6 |

Selected bytes are **calculated** as 6/128 of routed tensors before caching. These are not PCIe or disk measurements. Even the lightest candidate can touch more expert bytes per step than [NemoChonk's 638.9 MiB](nemochonk.md#full-file-local-zero-weight-audit). Do not assume “3B active” means faster decode.

**Bring-up:** both FiskQ downloads passed whole-file SHA-256 and size checks and their on-disk directories reproduced the header records. [IQ4_NL checks](../results/cascade-bringup.jsonl) identified integration issues. `/props` returns the GGUF template minus its single final newline (10,666 bytes, `86775a35…`); the gate now verifies this exact transformation or an unchanged template. The first live tool call was correct and the join had all three correct values, but fenced JSON failed strict parsing. Fixture 4 explicitly requires raw JSON without fences for both models. The early checks overlapped staging; disregard their timings.

**Fixture 4, IQ4_NL, seed 42, 8,039 tokens:** the lookup, raw JSON join and held-out site recall passed. The edit returned fenced Python instead of a JSON replacement (no applicable edit, 0/11); the retry exhausted 4,096 tokens. No rewind was attempted. All five slot releases were untruncated. This is a failed agent session, even though the three retrieval turns passed. The [interrupted cache control](host32.md#unexplained-reset--23-december-2026) yielded no usable data.

**Why free VRAM can remain:** the original `--wide` control used width 2048 and a fixed 3072 MiB cache. IQ4_NL at 65,536 allocated 1,468.42 MiB model, 204.00 KV, 47.62 recurrent, 3,065.22 fixed expert cache and 944.72 compute. These sum to 5,729.98 MiB before other allocations. The 159 borrowed slots live **inside** compute. Today `--wide` selects width 2048 with [automatic cache sizing](long-agent.md#vram-target). Use `--cache-mib N` for a fixed control. The 15,834 MiB expert set still cannot fit.

### 180 W cache comparison · 23 December

[Hardware records](../results/cascade-cache-180w.jsonl), stock `e251ff1f`, FiskQ-IQ4_NL `fd6b1029`, template `86775a35`, no PLE or speculation, one 65,536 Q8_0 slot, width 2048. Fixture 4 retrieval only, temperature 1 / top-p .95 / top-k 0 / min-p 0 / seed 42, 4,096 generated tokens allowed per turn. Same 8,039-token uncached prompt `6710b75a…`. Fresh servers, OS cache retained, smaller cache first.

| Requested / allocated MiB | Min free MiB | First turn committed tok/s | Small-batch hit % | Outcome |
|---|---:|---:|---:|---|
| 3072 / 3065 | 2836 | 31.23 | 61.12 | Tool, join and recall passed in 43.33 s HTTP |
| 4864 / 4862 | 969 | 39.43 | 71.52 | No call, length stop after 110.49 s HTTP |

The first turn generated 732 vs 4,096 tokens. The reasoning diverged after 234 common characters. Startup took 10.38 vs 1.43 s, and the first request read 22 MB vs zero. Both borrowed 159 slots, covering five vs three layers. Hit rates are shutdown aggregates over different work, not matched traces. **No task speedup established.** Repeat with reversed order and multiple seeds; isolate numerical divergence on a fixed prefix before attributing failure to placement. Check Q5_0 first at the passing fixed budget.

**Start with FiskQ-IQ4_NL** for page-cache headroom on the 32 GB host. Compare FiskQ-Q5_0 as the higher-precision control; try bartowski if the mixed types have poor kernels or tool/quality regressions. No winner until graded at depth. Estimate raw Q8_0 KV: 6 layers × K/V × 2 heads × 128 × 34/32 = 3,264 bytes/position, **204 MiB at 65,536**, **637.5 MiB at 204,800**. F16 would be 384 and 1,200 MiB. Add recurrent state, checkpoints, CUDA pools, compute, weights, expert cache and desktop reserve; these are not peak estimates.

## Stock control and reuse boundary

- Reuse the unmodified [upstream SM86 pin](https://github.com/ggml-org/llama.cpp/tree/e251ff1fd3fb062bd2c7dda9d0c228039f1b06b8/src/models) (`nemotron-h.cpp`, `nemotron-h-moe.cpp`, `llama-model.cpp`) and generic `llama-moe-cache.cpp` up/down tensor handling. Architecture dispatch is present. Verify actual cache hits, hybrid state restore, KV support, tokenizer and tool parser on hardware.
- Reuse the GGUF reader, Nix packaging, SSE tool reconstruction, usage checks, repository fixtures and sandbox grading. Test rendering before relying on prefix reuse. NVIDIA uses `nano_v3` reasoning and `qwen3_coder` tool parsing in vLLM; matching template bytes alone do not prove llama.cpp produces the same calls.
- Leave NemoChonk's patch out: early routing depends on its hyper-connections; its IQ3 shapes, pinned pool and borrow budgets do not transfer. The smaller working set might fit in file cache. Leave Qwen's PLE, sparse indexer, scratch hooks and speculative paths retired. Consider a generic transfer change only after profiling, one patch at a time.

```sh
python3 engines/cascade/quants.py                     # headers only
nix build .#server-cascade -o build/server-cascade
export MODEL="$(python3 engines/cascade/quants.py --fetch FiskQ-IQ4_NL)"  # full file; verify before timing
nix run .#cascade                            # stop before the benchmark starts its own server
```

The [experimental launcher](../engines/cascade/serve) fixes one slot, 65,536 positions (`--long`: 204,800), Q8_0 KV, 512 batches, all 52 block indices eligible for host experts, direct I/O off, no speculation or context shift. Keep thinking and prior reasoning, temperature 1, top-p .95, top-k disabled, min-p 0. Verify explicit tool arguments, result IDs and reasoning continuity on the [8K agent gate](long-agent.md), then 50K at both capacities, 100K and 180K. If the parser fails, isolate renderer vs parser on stock before touching CUDA. If memory fails, measure the allocation breakdown before trying a smaller batch or cache.

Rank by correct tool use, successful sandboxed repairs, retries and full task wall time. Also measure failures under edits, cancellation, cold import and warm resume. Use identical input bytes and matched context/caps for quant comparisons; compare F16 vs Q8_0 on shared prefixes before attributing quality differences to weights.
