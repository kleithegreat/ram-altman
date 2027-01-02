# NemoChonk speed tuning

Overnight work on 23 December 2026, `UD-Q2_K_XL` (the earlier default; now `GSQ-RCO-IQ2_S` is the default, `--quant UD-Q2_K_XL` opts back in) on the [32 GB host](host32.md) at 65,536 Q8_0 positions with about 1 GiB of VRAM left free. The current launcher [sizes the expert cache at startup](long-agent.md#vram-target) for 9.5 GiB total occupancy. The fixed budgets and stock-power results below are historical controls.

| | Before | After |
|---|---:|---:|
| Decode, short greedy code arm | 32.6 tok/s | **64.0 tok/s** (60.5 with the default pool) |
| Decode, complete graded code answer | 32.4 tok/s | **64.0 tok/s** |
| Prefill, 50K-token prompt | not measured (157 tok/s at 8K) | **1,001 tok/s**, 50 s |
| Short follow-up or new question, time in prefill | 3 to 8 s once a pool holds the memory | **0.4 to 0.6 s** |

Later work made long imports faster still: see [current sessions at 50K to 180K](long-agent.md#50k-to-180k-sessions), [scratch](#scratch), [read-ahead](#read-ahead) and [overlapped uploads](#overlapped-uploads).

The engine is upstream `e251ff1f` plus two source files and a short patch series; [its README](../engines/nemochonk/README.md) explains the parts and how to change them. `.#server-nemochonk` builds it. `.#llama-upstream` stays stock as the control, and the Qwen4 stack is not touched. [Gate 1](archive/nemochonk-gate1.md) has the model, the settings and the first measurements.

## Running it

```sh
nix run .#nemochonk                          # 65,536 positions, 4096-token prompt batches
nix run .#nemochonk -- --long                # 786,432 positions (GSQ-RCO-IQ2_S; 720,896 --uncensored; 524,288 UD-Q2_K_XL)
RAM_RESERVE_MIB=4096 nix run .#nemochonk     # leaves 2.3 GiB more RAM to the desktop, slower
nix run .#nemochonk -- --host-pool off       # no pinned memory
```

Open [Llama Chat](http://127.0.0.1:18080/) or use model `nemochonk` with the [same API addresses as Qwen4](archive/serving.md#clients). Both models use port 18080, so stop one before starting the other. The page is built from the pinned upstream source and embedded in the server. Serving it with `--path` was rejected: Nix dates every file 1970 and that route sends no cache rule, so a browser could keep one model's page after a switch. The GGUF lists a 1,048,576-position context; the limits here are what fits in VRAM.

The launcher's own options must come before any llama-server option. By default the server **pins what is available up to the [RAM target](#ram-target)**, about 22 to 23.5 GiB on an idle desktop, and keeps it until it stops. Pinned memory cannot be swapped out, so stop the server before heavy desktop work. Startup takes 17 to 24 s instead of 2 to 7. Generation also reads about 12 MB per token from the SSD, against 1 MB for the stock engine with a warm page cache.

**A small pool is worse than none.** The pool takes memory from the page cache and misses go to the SSD. One short run each on 23 December, desktop in use, `math` for 100 tokens then `code` for 300, greedy:

| `--host-pool` | `code` tok/s | SSD reads during `code` |
|---|---:|---:|
| `auto` (23.1 GiB) | 57.4 | 9.4 GB |
| `16384` | 29.5 | 34.2 GB |
| `off`, page cache partly cold | 24.4 | 5.6 GB |
| `8192` | 10.9 | 100.7 GB |

Use `auto`, or `off` when the desktop needs the memory.

### RAM target

The launcher sizes the pool like the [VRAM target](long-agent.md#vram-target) sizes the cache: pool = available RAM − reserve − what the server uses besides the pool. The reserve is 1,792 MiB, which aims for **29.5 GiB in use** of the 31.2 GiB here. `RAM_RESERVE_MIB` changes it, `--host-pool N` fixes the pool instead. Below 16 GiB the pool stays off.

| Slot | Server besides the pool, MiB |
|---|---:|
| 65,536 | 3,850 |
| 131,072 | 4,100 |
| 204,800 | 5,150 |

These come from the sessions below plus room for 16 context checkpoints of 54 MiB. Those sessions made 4, and a long one can keep 32, which takes another 0.9 GiB out of the reserve. **The size is fixed at launch.** Programs opened later use the reserve, then the system swaps.

Larger pools used to swap because of leftovers. Loading weights to the GPU left up to 2.7 GiB of the model file in memory. The kernel swapped programs out rather than drop those pages, since `vm.swappiness` is 180. Patch `0012` drops them before the pool is allocated.

[One session each](../results/nemochonk-ram-target.jsonl), 24 December, 8,051-token prompt in the 65,536 slot at width 6144, seed 42, 320 W, 3200 MT/s:

| Pool MiB | File pages dropped | Import s | First reply tok/s | Later replies tok/s | Swap MiB | Least RAM available MiB |
|---:|---|---:|---:|---:|---:|---:|
| 22,528 | no | 7.2 | 53 | 57–59 | 121 | 4,319 |
| 22,528 | by a script | 7.2 | 53 | 57–60 | 0 | 3,880 |
| 24,576 | by a script, late | 8.2 | 56 | 60–62 | 230 | 2,331 |
| 25,600 | by a script, late | 7.3 | 58 | 61–63 | 223 | 1,340 |
| 25,600 | patch `0012` | **6.7** | **58** | **61–63** | 0 | 1,118 |

"Late" means that the script dropped the pages after the pool had already pushed programs out. 25,600 MiB leaves too little for a desktop, so the default stops earlier.

### Smaller experts: GSQ-RCO IQ2_S

`engines/nemochonk/fetch GSQ-RCO-IQ2_S`, then `nix run .#nemochonk`. **Now the default** (opt back into `UD-Q2_K_XL` with `--quant UD-Q2_K_XL`). The [ISTA-DASLab build](https://huggingface.co/ISTA-DASLab/NemoChonk-Nano-95B-A7B-Preview-GSQ-RCO-GGUF) (revision `e9144389…`) has 27.9 GiB of experts instead of 32.0 and 0.9 GiB less of other weights.

**Optional [Abiray build](https://huggingface.co/Abiray/NemoChonk-Nano-95B-A7B-Preview-Uncensored-GSQ-RCO-GGUF/tree/f6c90266dd2b4d1124bef0f4a921accab38e2edb):** `engines/nemochonk/fetch Uncensored-GSQ-RCO-IQ2_S`, then `nix run .#nemochonk -- --uncensored`. This is shorthand for `--quant Uncensored-GSQ-RCO-IQ2_S`. The GGUF headers match on the embedded chat template and all 56 routed-expert tensor layouts. The launcher budgets 224 MiB extra for the 217 MiB increase in dense weights. The ISTA measurements below apply only to the default.

[Abiray smoke test](../results/nemochonk-abiray-iq2s-smoke.jsonl), 27 December: revision `f6c90266…`, patches through `0017`, `--width 2048`, 8,051 prompt tokens in a 65,536 slot, embedded template, seed 42, temperature 1 / top-p 1 / top-k 40 / min-p .005, Q8_0 KV, no PLE or speculation, fresh server with OS cache retained. All five turns passed, including 11/11 repair cases and rewind. Minimum free VRAM was 596 MiB. Outside CPU p95 reached 11.6% (limit 8%), so exclude this run from timing comparisons.

[One session each](../results/nemochonk-iq2s-sessions.jsonl), 24 December, engine with patches up to `0014`, seed 42, equal pools per row, Q8_0 KV, temperature 1 / top-p 1 / top-k 40 / min-p .005, no speculation, 320 W, 3200 MT/s, `gpu_unlock` off:

| Prompt / slot | Import s, UD-Q2_K_XL | IQ2_S | Replies tok/s, UD-Q2_K_XL | IQ2_S | Checks, IQ2_S |
|---|---:|---:|---:|---:|---|
| 50,041 / 65,536 | 28.1 | 26.3 | 51–56 | 61–66 | passed, repair needed a retry |
| 100,045 / 131,072, width 4096 | 72.6 | 64.5 | 45–49 | 53–55 | passed |
| 180,043 / 204,800 | 165.9 | **138.2** | 38–40 | 40–41 | **failed the recall** |

UD-Q2_K_XL passed every check. At 180K on seed 42, IQ2_S gave the rollback value of site 15 instead of site 17, so that session stopped before the repair and rewind. Three more seeds at 180K (25 December, packaged `server-nemochonk` with patches up to `0014`, all width 4096, alternating order; `s43-iq2s` before a NixOS reboot, the other five after) [passed on both models](../results/nemochonk-iq2s-sessions.jsonl):

| Seed | Import s, UD-Q2_K_XL | IQ2_S | Replies tok/s, UD-Q2_K_XL | IQ2_S | Pool GiB, UD-Q2_K_XL / IQ2_S | Result, UD-Q2_K_XL / IQ2_S |
|---:|---:|---:|---:|---:|---|---|
| 42 | 165.9 | 138.2 | 37.9–39.9 | 40.5–41.4 | 21.92 / 21.89 | passed / failed recall (`tulip-7850` vs `taiga-6047`) |
| 43 | 165.7 | 139.6 | 37.1–38.9 | 41.4–42.5 | 21.92 / 21.15 | passed / passed (11/11 edit) |
| 44 | 165.5 | 138.5 | 37.6–40.1 | 42.0–42.8 | 22.17 / 21.89 | passed / passed (11/11 edit) |
| 45 | 165.6 | 138.3 | 37.6–40.4 | 41.6–42.6 | 22.17 / 22.15 | passed / passed (11/11 edit) |

Across seeds 42–45 at 180K, UD-Q2_K_XL is **4/4** and IQ2_S is **3/4** (all three passing runs finished the repair 11/11 on the first try). IQ2_S imported **16% faster** (mean 138.7 s vs 165.7 s) and decoded **8% faster** (mean 42.0 vs 38.8 tok/s across turns). Note that `s43-iq2s` had less RAM free (21.15 GiB pool vs 21.89–22.15), and `s45-q2xl` dipped to 516 MiB free VRAM (9,724 MiB occupied).

Combined with the [coding tasks in Vibe](long-agent.md#coding-tasks-in-two-harnesses) (IQ2_S **8/8** with 0 timeouts vs UD-Q2_K_XL **7/8** with 2 timeouts, +20% token rate at 65K: 73.4 vs 61.2 tok/s), both quants are **11/12** across the matched graded runs. IQ2_S wins on speed, VRAM headroom, and SSD reads, so it is the new default; `UD-Q2_K_XL` remains available via `--quant UD-Q2_K_XL` as the 180K recall control.

- **Templates.** The two embedded templates differ in text but rendered 13 text and tool conversations identically. Images were not compared. The file asks for top-k 0, so the launcher now sets top-k 40 for both.
- **Lost VRAM.** IQ1_M had no kernel for wide batches, and the fallback kept about 890 MiB of buffers. Patch `0013` adds the kernel. The launcher gives IQ2_S an 880 MiB lower base, which goes to expert slots: 8K replies rose from 64–71 to 68–73 tok/s.
- **Single-token experts.** Patch `0014` extends the warp-per-row kernel to IQ1_M and the IQ2 types: 768-column projections take 30–33 µs instead of 49–58, [byte for byte equal](../engines/nemochonk/bench/kernels.cpp). Alone it made no visible difference in the 8K session.
- **Width 6144 at 131,072** fits with IQ2_S but imported slower (68.2 s) and swapped about 460 MiB, so the width stays 4096.

### Experimental budget admission

`nix run .#nemochonk -- --budget 200000` budgets **all** positions, including template, history, tool results, reasoning and answer. It picks 65,536 positions (width 4096 up to 32,768 requested, 6144 above), 131,072 or 204,800 (both width 4096). With or without `--budget`, the launcher picks a narrower width when the desktop leaves too little VRAM: imports are slower, but the server starts. An explicit `--width` is never changed. Larger requests fail. Upstream fitting is disabled in this mode. This selects an existing profile at startup, not a continuous resize or a guarantee of available VRAM. `--plan` here starts the server with fitting on; it is not a dry run.

The pool follows the [RAM target](#ram-target), as without `--budget`. [Paired runs](../results/nemochonk-width-pool.jsonl) showed that a 17 GiB pool beats none (below); smaller pools were not tested here. Check the reported actual size. Explicit pool settings and the existing fixed profiles remain controls. See [orchestration](roadmap.md#adaptive-orchestration).

8,051-token agent prompt and two follow-ups, seed 42, 65,536 positions, width 4096, two launches each in mirrored order on 23 December. **`gpu_unlock` off, 2133 MT/s, 180 W**, so compare rows only with each other:

| Pool | Prefill s | Decode tok/s, three turns | HTTP s, all turns | RAM left |
|---|---:|---:|---:|---:|
| off | 38.4–39.8 | 23–24 / 32 / 30–32 | 54.8–56.1 | 28.4 GB |
| 17,408 MiB | 12.1–12.2 | 25–26 / 37 / 30 | 26.8–26.9 | 10.3–10.7 GB |
| 20,480 MiB | 10.5 | 34–35 / 53 / 44 | 21.0–21.2 | 7.2–7.4 GB |
| 22,528 MiB | 9.5 | 40 / 57–58 / 51 | 18.9–19.0 | 5.1–5.2 GB |

All runs started with about 30 GB available, so the pool-off arm had the most page cache it could get. `auto` used to leave only 2.2–2.7 GB, and a [50K session was stopped](long-agent.md#50k-to-180k-sessions) by the host tool's low-memory guard. The [RAM target](#ram-target) replaces that rule.

## Decode steps

A token first took about 31 ms. Uploads came from pageable memory and took about 1 ms per MoE layer in a run with a partly cold page cache, while the GPU waited.

| Step | `code` tok/s | What it does |
|---|---:|---|
| Stock, page cache warm | 32.6 | host lookup, then uploads from the mapped file, then experts |
| Early routing, async uploads | 28.4 to 30.9 | routes before attention and uploads on a second CUDA stream; pageable memory cancels the gain |
| Pinned host pool, LRU | 45.7 to 47.4 | uploads run at 24 GB/s and overlap attention |
| Shared expert before the routed ones | 52.1 | more work for the GPU while uploads run |
| Prefetch from an early run of the next router | 58.2 | two likely experts per layer travel before they are selected |
| Warp-per-row IQ3 kernel, rank argsort | 62.6 | expert projections 76 → 34 µs, argsort 18 → 6 µs |
| Even cache slots across layers, width 4096 | 64.0 | see [prompt batches](#prompt-batches) |

Each row is a single short run of [`engines/nemochonk/bench/ab.py`](../engines/nemochonk/bench/ab.py) (two for the pool sizes): `math.txt` for 150 tokens, then `code.txt` for 500, greedy, a fresh server each time and a 24,576 or 26,624 MiB pool. Differences of 1 tok/s are within the noise. All records, including the variants that lost, are in [`results/nemochonk-ab.jsonl`](../results/nemochonk-ab.jsonl). The stock control depends on the page cache: 27.0 tok/s partly cold, 32.6 fully warm. The table uses the warm run. The first 150 tokens after a start are slower (44 to 50 tok/s), because the pool starts with arbitrary experts.

- **Early routing.** NemoChonk's router reads the hyper-connection streams before attention, so the selection does not depend on attention. The graph selects first, copies the IDs to the host and continues with attention and the shared expert. Missing experts are uploaded meanwhile, and the routed experts wait for them on an event.
- **Host pool.** `LLAMA_MOE_CACHE_HOST_MIB` reserves pinned memory (`cudaMallocHost`) and fills it with 8 `O_DIRECT` readers. The open NVIDIA kernel module cannot pin the read-only file mapping in place. The pool cannot hold all 31.95 GiB, so the rest is read on demand and [replaced by use](#ranking-the-pool).
- **Prefetch.** The next MoE layer's router also runs on the current streams. This is only a guess: 71.5% of the real top 10 are in the guessed top 10 and 90% in the top 24. Two guessed experts per layer are uploaded early (`LLAMA_MOE_CACHE_PREFETCH`), and the top 8 are read from disk early (`LLAMA_MOE_CACHE_GUESS`). It was 24, tuned before the pool [followed the text](#the-pool-follows-the-text): the extra guesses covered more of the real experts but [doubled the SSD reads](../results/nemochonk-guess.jsonl) and pushed useful experts out of the pool. After an 8K prompt, 4, 8, 10, 12, 16, 24 and 32 guesses decode at 45.7, 46.4, 46.7, 46.5, 45.4, 42.9 and 39.5 tok/s. After 27K in the 204,800 slot, 24, 12 and 8 give 36.8, 42.4 and 42.8. With the [ranked pool](#ranking-the-pool), 8 and 10 are equal at 8K and 8 is slightly ahead at 27K. The real router still decides, so a wrong guess costs bandwidth and never changes the output.
- **Kernels.** The stock IQ3 kernel gave one warp in four work for 768-column experts. The new one gives each warp a row. The argsort counts, for each router score, how many come before it.

## Prompt batches

A wide batch touches most experts, so each one moves nearly the whole 32 GiB through the GPU whatever its width. Wider batches spread that cost. They need more compute scratch, but generation borrows the scratch back as expert slots.

| Width | Compute buffer | Fixed cache | 8K prompt | 50K prompt | `code` decode |
|---:|---:|---:|---:|---:|---:|
| 256 | 1,447 MiB | 3,000 MiB | 157 tok/s | | 62.6 |
| 2048 | 2,390 MiB | 2,050 MiB | 593 tok/s | 676 tok/s | 63.6 |
| **4096** | 3,230 MiB | 1,270 MiB | | **991 and 1,001 tok/s** | **64.0** |

Upstream lends the scratch to one group of layers. At width 2048 that gave some layers 24% of their experts and others 6%, and decode fell to 59.0 tok/s. The patch lends it to several groups and sizes the fixed cache for the expected loan (`LLAMA_MOE_CACHE_BORROW_MIB`), so every layer caches about 13%.

That table predates the scratch savings below.

### Scratch

At long context the compute buffer, not the cache, limited the width. An allocator trace of the prompt graph found three causes, and the patch removes each:

- **Indexer scores.** One F32 per token and cell: 2 GiB at 131,072/4096. Score and pick the top 2,048 in slices of 512 tokens (`nemochonk.cpp`). The slices need a mask on the device: views of the host mask are uploaded again beside the full one. `ggml_floor` keeps 0 and −inf and, unlike a copy, runs in the uploaded memory.
- **Selection mask.** As large as the mask itself. Batches above 2,048 tokens build it and attend in slices (`build_attn`): 2,048 tokens at first, 512 since the uploads [overlap](#overlapped-uploads). Smaller batches [stay whole](#batch-size-and-rounding).
- **Holes.** A layer's freed up-expert copy (588 MiB) was too small for its down-expert copy (660 MiB), so both now take 660 MiB. Since the overlap they use fixed regions.

| Slot / width | Before MiB | After MiB |
|---|---:|---:|
| 65,536 / 4096 | 3,169 | 2,493 |
| 131,072 / 4096 | 3,708 | 3,005 |
| 204,800 / 2048 | 2,720 | 2,144 |
| 204,800 / 4096 | 5,424, cannot start | **3,581** |

**Exactness.** Greedy tokens and top-5 log-probabilities are identical to the previous package at 16K, 27K and 57K prompts, [at equal cache sizes](../results/nemochonk-slices.jsonl). The cache size itself used to change the numbers, because [short batches](#short-batches) ran partly on the CPU. Fix `--moe-cache-mib` when comparing with builds from before that change.

**Swap.** At 204,800/4096 the host buffers are largest. With a 22,528 MiB pool about 1 GB of the server was swapped out during import and follow-ups took 1.7–3.2 s, so the automatic pool stopped at 20,480 MiB there: 0.8 s and no swap. Since patch `0012` 22,528 MiB fits without swap ([RAM target](#ram-target)). **Do not forbid swap for the server** (`MemorySwapMax=0`). It fixed the follow-ups in three sessions, then the kernel [killed the server](../results/nemochonk-slices.jsonl) at 100K with 3.9 GB of file cache still reclaimable: `vm.swappiness` is 180 here for zram, so reclaim went for memory that was not allowed to move.

**Width 6144 at 65,536** imports 50K in 54.6–54.8 s against 63.2, but 8K in 9.8 against 9.5, so only `--budget` above 32,768 selects it.

**Rejected: sparse attention.** Passing the 2,048-cell limit to upstream's sparse kernel made a 57K import 4% faster and did not speed up decode, but two runs differed by up to 0.19 in log-probability; dense attention repeats exactly.

### Repeatability

**Fixed on 24 December by patch `0008`.** Identical runs used to differ: [9 of 19](../results/nemochonk-repeatability.jsonl) went a different way, always at reply token 13 of the same 6,903-token prompt, by up to about 0.1 in log-probability. With the patch, 10 of 10 match. A control of the previous build under the same settings differed on its second run.

- **Cause: ties in the attention's top 2,048.** For one token at a time, `ggml-cuda/top-k.cu` used CUB's `DeviceTopK` with `determinism::not_guaranteed`. When scores tie at the cut-off, it may keep a different cell each time. Wide batches use upstream's radix path, which always keeps the lowest cells, so imports always repeated.
- **Fix:** a compile definition sends single rows to the radix path too. No kernel changed.
- **Ruled out:** a cold file cache. Warm runs differed as well, although an earlier note here blamed slow reads.
- Greedy replies can differ from earlier packages after such a tie. Compare builds from `0008` on with each other.

Setting: 65,536 positions, width 4096, pool off, 1,024 MiB cache.

### Slots for every layer

During generation the import's scratch holds expert slots. Layers are grouped by quantization, and the patch used to leave one layer of each group in the fixed cache and let only large groups lend. So 10 of 28 layers shared the fixed cache, however small it was. Now a group can move whole, keeping only the 10 slots that one token needs, and a group that would get less than about one layer's share gets none instead of wasting it.

| Slot / width, early uploads | Slots per layer before: lent / fixed | Now |
|---|---:|---:|
| 204,800 / 4096, up only | 87 / 21 | 65 / 44 |
| 131,072 / 4096, both | 90 / 29 | 70 / 51 |
| 65,536 / 6144, both | 101 / 23 | 74 / 51 |

Decode is [1 to 3% faster](../results/nemochonk-balance.jsonl) on average in each of three sessions, and no slower in any of their 15 turns. Greedy output is identical to the build before.

### Short batches

llama-server ends every prompt with a batch of up to 4 or 5 tokens, which can need 50 experts per layer. A layer with fewer slots cannot use the cache for it, and with `GGML_OP_OFFLOAD_MIN_BATCH=6` such a batch was too small for the GPU. Those layers ran **on the CPU, reading experts through the file mapping**. A hash of every node's output found it: with a 1,024 MiB cache the first real difference is `ffn_moe_up-3` in the last 4 tokens, where four layers with 31 slots ran on the CPU. With 1,664 MiB they had 41 slots and none did.

That explains three things:

- **Cache size changed the logits**, here by up to 0.6 in log-probability for unlikely tokens. The CPU rounds differently from the GPU.
- **Follow-ups at 204,800 were slow**, with 1,000–2,000 page faults per turn. Its 512 MiB cache gives 21 slots.
- Page cache filled by those reads made the kernel swap.

The launcher now sends these batches to the GPU too (`GGML_OP_OFFLOAD_MIN_BATCH=2`) when the fixed cache is below 1,152 MiB. Larger caches have the slots. Greedy output is then [identical at 640, 1,024 and 1,664 MiB](../results/nemochonk-short-batches.jsonl). At 100K in the 204,800 slot, follow-ups start in 0.41 and 0.57 s instead of 0.81 and 0.85, with under 100 page faults per turn. Decode of the first tokens is a little slower (33.9 against 36.5 tok/s over 94 tokens), because the borrowed slots start empty.

**Bug fixed with it.** After a batch that does not keep the borrowed slots, the prefetch still uploaded experts to their old address, which that batch uses as scratch. It needs a batch of 6 or more tokens that fits the fixed slots, such as a short follow-up. Twenty follow-ups of 6 to 25 tokens showed no wrong output in the old build, but nothing prevented it. Patch `0002` now checks.

### Batch size and rounding

The attention kernel rounds differently for a different number of rows. The first version of the 512-token slices also cut batches of 513 to 2,048 tokens, which the previous build computed whole, and log-probabilities of unlikely tokens moved by up to 1.8. In one of the dumped cases the next token changed too.

A dump of one attention call (580 tokens, 2,816 cells) settled whether that was an error. Queries, keys, values and mask were byte-identical, and 572 of 580 output rows differed. Against the same attention computed in double precision, both versions are off by a similar amount:

| Computed as | Mean of the largest error per row | Largest error |
|---|---:|---:|
| 512 + 68 tokens | 0.036 | 0.091 |
| 580 tokens at once | 0.025 | 0.086 |

The largest output value is 7.3. So it is rounding, not a wrong result, but batches up to 2,048 tokens now stay whole and match the previous build [exactly](../results/nemochonk-short-batches.jsonl): widths 1024 and 4096, last batches of 512 to 1,540 tokens. Longer batches are cut at 512 instead of 2,048 and can differ from it by rounding: 3 of 3 prompts with a last batch of 2,604 to 3,904 tokens did, with the same tokens and up to 0.7 in log-probability. **A different `--ubatch-size` changes the rounding in the same way**, so compare builds at equal width.

### Read-ahead

Import used to alternate: wait for the GPU, read the missing experts, upload, compute. The SSD (3.3–3.5 GB/s measured directly) idled during compute and the GPU during reads. Consecutive wide batches need nearly the same experts, layer by layer, so [`llama-moe-read-ahead.h`](../engines/nemochonk/src/llama-moe-read-ahead.h) reads the [expected ones](#the-pool-follows-the-text) up to 512 MiB ahead into pinned memory (`LLAMA_MOE_CACHE_READ_AHEAD_MIB`, 0 turns it off). Data is found by file offset, so a wrong guess only costs a read. Batches under 1,024 tokens use the old path: guessing for a 138-token follow-up doubled its time.

The first batch has no batch before it, so it starts from a guess: every expert that the pool lacks, in the order of the layers. An 8K import takes [6.6 instead of 6.9 s](../results/nemochonk-balance.jsonl) in three pairs. It has to read 16.3 GiB, so the SSD now sets its time. Filling the ring at startup as well made it slower (7.3 s, twice); the cause was not traced.

A 57K import went from 70.3 to 54.1–54.6 s with identical tokens and log-probabilities; 256 MiB gave 57.5 and 1 GiB no gain over 512. In 50K to 180K sessions [74–87% of the reads finish before they are needed](../results/nemochonk-read-ahead.jsonl). A 100K import waits for reads 12 s at 131,072 and 24 s at 204,800 with its smaller pool; the rest is mostly uploads and compute. A stress test with 2 to 256 slots, random orders and failing reads compared 10,200 experts with the file without a mismatch.

**Reusing the ring during replies (patch `0015`).** Once a wide batch finishes, the pinned read-ahead ring (512 MiB up to 131,072 positions, 1,024 MiB at 204,800) sits idle. Patch `0015` quiesces it and lends its memory as extra host pool slots for non-whole classes until the next wide batch (`LLAMA_MOE_CACHE_HOST_BORROW_RING=0` disables it). [Greedy tokens and top-5 log-probabilities are identical](../results/nemochonk-host-slots.jsonl) (`0.0000` max diff on both turns). Across 16/16 measured turns in mirrored runs (25 December, 320 W, 3200 MT/s):

| Session | Ring slots added | Pool reads: off → on | Decode tok/s: off → on |
|---|---:|---|---|
| 50K `GSQ-RCO-IQ2_S`, seed 42 (6 turns) | 247 | 2,335 → **2,033 (−12.9%)** | 61.8–66.4 → **62.2–66.6** (6/6 turns faster) |
| 180K `GSQ-RCO-IQ2_S`, seed 44 (5 turns, ×2) | 499 | 3,181 → **2,445 (−23.1%)** | 42.0–42.9 → **42.3–43.3** (5/5 turns faster, both pairs) |
| 50K `UD-Q2_K_XL`, seed 42 (5 turns) | 220 | 3,940 → **3,500 (−11.2%)** | 51.7–56.5 → **52.2–56.8** (5/5 turns faster) |

Zero writebacks, zero extra RAM, and 0 MiB swap in every run. On a real Vibe `reserve` seed 1 run, pool reads per generated token fell 14.5% (1.15 → 0.98 reads/tok, 73.3 vs 72.9 tok/s; longer sampled reply, 27,809 vs 19,507 tokens).

### The pool follows the text

The host pool holds about 68% of the experts (61% at 204,800) and starts with the lowest-numbered ones of each layer. A wide batch selects only about 447 of a layer's 512 experts, and the import sees which ones the text uses most. It reads the others from the SSD anyway, so patch `0010` copies often used ones from the read-ahead ring over the least used of the same layer. It counts selections with a half-life of 16K tokens. The counts also order the first evictions of the reply, and tell the read-ahead what to expect: experts outside the pool with more than 0.7 expected uses in the next batch.

| | Fixed pool | Following the text |
|---|---:|---:|
| Read from the SSD, first turn of the 100K session, 204,800 | 316 GB | 276 GB |
| Read from the SSD, first turn of the 100K session, 131,072 | 262 GB | **218 GB** |
| 98K import at 131,072 | 83.9 s | 84.0 s |
| First 100 tokens after it | 23.3 tok/s | **29.5 tok/s** |
| First reply in the 100K session, 204,800 | 28.3 tok/s | 31.1 tok/s |
| First reply in the 100K session, 131,072 | 31.1 tok/s | 34.9 tok/s |

The import itself needs a third less from the SSD (136 instead of 204 GiB at 98K), but wrong guesses take back part of that. [Greedy output is identical](../results/nemochonk-pool-adoption.jsonl). Later replies did not change, because by then LRU has found the same experts, and import times hardly did, because the GPU sets them now. Remembering which read followed which, as before, no longer worked once the pool changed: 20,012 instead of 6,063 unexpected reads at 57K.

This code overwrites weights in memory. A copy waits until the uploads that used the old data are done. A one-off build compared every pooled tensor with the file after seven imports, with one and two early uploads, a ring of four slots and four imports on one server: no difference. `LLAMA_MOE_CACHE_ADOPT=0` keeps the pool as it is.

### Ranking the pool

A trace of two replies (after 8K and 27K) showed where SSD time goes. The sweep of guesses fits **14.5 ms per token plus 1.31 ms per expert waited for and 0.36 ms per guessed read** to within 0.1 ms, so the SSD takes about a third of a reply. That makes policies cheap to compare offline; the replay's total reads were within 4% of the server's on both traces.

- **Two whole layers.** Every layer had the same share of the pool, but the first MoE layer alone caused a third of the waits after 8K, and the second the most guessed reads. Their routing varies the most, and nothing can guess the first one. Patch `0011` keeps all 512 experts of both (`LLAMA_MOE_CACHE_HOST_WHOLE`, 0 turns it off). The pool keeps its size, so the other layers get slightly less.
- **Rank by use.** Uses count with a half-life of 128 tokens instead of LRU, a guess counts 0.4, and an import starts the ranking with a quarter of a long reply's weight. On its own this only saves reads.

| Greedy, 400 tokens (27K: 300) | LRU, 10 guesses | Ranked, 8 guesses |
|---|---:|---:|
| 8K / 65,536 | 50.3–50.5 tok/s, 4,328 reads | **52.0–52.3**, 3,379 reads |
| 27K / 204,800 | 46.8 tok/s, 3,423 reads | **48.1** with 10 guesses, 3,045 reads |
| 57K / 65,536 | 44.4 tok/s, 4,776 reads | **46.4**, 3,684 reads |

[Greedy output is identical](../results/nemochonk-pool-ranking.jsonl). Imports take 0.1–0.4 s longer at 8K and 27K and the same at 57K. These runs used 320 W without a clock cap and 3200 MT/s memory, so compare them only with each other.

The replay also says what would help more: **10% more slots would save 2 ms per token**, more than any policy tried. Reading only the likelier guesses, and not refreshing experts that VRAM holds, gained at most 0.2 ms.

### Overlapped uploads

With read-ahead, an import still alternated between uploading and computing. [Profile](../results/nemochonk-overlap.jsonl) of a 57K import at 131,072/4096: 27.6 s of compute before the first upload of each layer (mostly attention), 10.1 s uploading up experts, 4.5 s of up products, 10.9 s uploading down experts.

Wide batches now do what single tokens already did: the router selects first, then the experts upload on a second stream while the attention runs (patch `0009`). The copies must therefore be allocated before the attention. `LLAMA_MOE_CACHE_EARLY_UPLOAD` says how many of a layer's two expert tensors do this; the launcher uses 2 when the 660 MiB of extra scratch still leaves a 512 MiB cache, which is everywhere but at 204,800.

Fresh server per run, one run each, greedy, 180 W and a 1,440 MHz clock cap:

| Prompt | Slot / width | Off | Up experts only | Both |
|---|---|---:|---:|---:|
| 57K | 65,536 / 4096 | 57.0 s | 47.5 s | 43.9 s |
| 57K | 65,536 / 6144 | 53.4 s | 45.5 s | **40.5 s**, final 42.2 s |
| 98K | 131,072 / 4096 | 107.0 s | 90.5 s | **83.8 s**, final 85.2 s |
| 98K | 204,800 / 4096 | 108.6 s | **95.2 s**, final 96.8 s | does not fit |

*Final* adds the scratch savings below, which cost 1 to 4%. Tokens and top-5 log-probabilities are identical to the run without overlap in every row, over 200 reply tokens (20 at 65,536/4096). Decode did not change.

**Scratch.** The first version needed 284 to 944 MiB more. An allocator trace led to three changes, after which overlapping the up experts costs nothing at the default widths and both cost exactly one copy (660 MiB):

- **Fixed regions for expert copies** (patch `0005`). They are live most of the time, so moving them only fragments the rest.
- **The device mask is allocated first.** It lives until the last layer and used to split the buffer (1.6 GiB at 204,800).
- **The recurrent convolution runs in slices written over its own input**, last slice first, instead of holding three full buffers (264 MiB each).

| Slot / width | Before MiB | Up only | Both |
|---|---:|---:|---:|
| 65,536 / 4096 | 2,493 | 2,492 | 3,152 |
| 65,536 / 6144 | 3,319 | 3,448 | 4,108 |
| 131,072 / 4096 | 3,005 | 3,004 | 3,664 |
| 204,800 / 4096 | 3,581 | 3,580 | 4,240 |

**A small fixed cache is fine now, but not below 512 MiB.** Overlapping both leaves 704 MiB at 131,072 and 576 MiB at 65,536/6144. That first made follow-ups take 0.7–3.6 s and decode 6–11% slower, because of [short batches](#short-batches) on the CPU and [slots that were unevenly divided](#slots-for-every-layer). With both fixed, one session each:

| Session | Up only: import | Both: import | Decode, 5 turns | Follow-ups |
|---|---:|---:|---:|---|
| 50K, 65,536 / 6144 | 41.0 s | **37.4 s** | 3% slower | 0.4–0.5 s |
| 100K, 131,072 / 4096 | 95.9 s | **89.6 s** | 2% slower | 0.4–0.5 s |

The import gain outweighs the decode loss until a session has generated roughly 5,000 to 10,000 tokens. At 224 MiB most layer groups got no slots, nothing was borrowed, and a 98K import took 216 s with 4.6 tok/s after it.

**Ring size.** A 1 GiB [read-ahead](#read-ahead) ring instead of 512 MiB shortens long imports by about 2 s at 131,072 and by 7 s at 204,800, where the pool is smaller. In the slots with the 22,528 MiB pool it also [causes 180 to 600 MiB of swapping](long-agent.md#50k-to-180k-sessions), so only 204,800 uses it.

**Width 5120 at 131,072** needs as much scratch with the up experts only as 4096 with both, and is slower: 90.0 against 86.7 s.

**Width 3072 at 204,800** has room for both, but took 111 s against 95 s at width 4096 with the up experts only.

### Where import time goes now

[Kernel timeline](../results/nemochonk-import-profile.jsonl) of a 98K import at 131,072/4096 with the up experts overlapped (94.8 s with the profiler attached, 91.5 s of it in the window):

| Part | Seconds |
|---|---:|
| Kernels running | 69.2 |
| – expert and other quantized products | 20.8 |
| – attention | 13.2 |
| – recurrent layers (gated delta net) | 9.3 |
| – attention indexer | 6.8 |
| – everything else | 19.1 |
| Compute waiting before an expert product, while its experts upload | 14.8 |
| Compute waiting before an expert product, no upload running | 5.0 |
| Other gaps | 2.5 |

No kernel dominates, so a **sparse attention kernel is not worth writing**: removing attention entirely would save 14%. The largest single item is the second expert upload, which overlapping both tensors removes.

### Earlier width comparison

Before those changes, width 3072 at 131,072 positions imported a 100K prompt a fifth faster than width 2048 at 204,800. [Eight sessions](../results/nemochonk-131k.jsonl) and the 100K run from the [ladder](../results/agent-ladder-unlock-off.jsonl), same 100,045-token prompt, seed 42, 23 December, with `gpu_unlock` off, 2133 MT/s and a 180 W cap. Compare rows only with each other:

| Slot / width | Pool MiB | Runs | Import s | SSD read GB | Follow-up prefill s | Server swap |
|---|---:|---:|---:|---:|---:|---|
| 204,800 / 2048 | 22,528 | 2 | 194.0–194.3 | 446 | 0.3–0.5 | none |
| **131,072 / 3072** | 22,528 | 3 | **154.4–155.3** | 316–317 | **0.3–0.5** | none / 147 MiB / none |
| 131,072 / 4096 | 22,528 | 3 | 135.9–136.2 | 250 | 0.8–2.4, rewind 4.0 | up to 912 MiB |
| 131,072 / 4096 | 20,480 | 1 | 149.2 | 303 | 0.8–0.9 | none |

First-reply decode was 33–35 tok/s in every row except the 20,480 MiB pool (31.3). Width 4096 imports fastest, but part of the server is paged out during the import and follow-ups wait for it. A smaller pool avoids the swap and gives up most of the gain. Repair passed 11/11 at both widths. With the smaller scratch, three runs at 131,072/4096 did not swap, and 4096 is now the default.

Prompts under 32 tokens used to run some layers on the CPU, from file pages that the pool had pushed out of memory. They took 3 to 8 s. `GGML_OP_OFFLOAD_MIN_BATCH=6` keeps them on the GPU.

## Checks

**Exactness.** Greedy text of the packaged engine against stock, fusion off, on five prompts (1,050 tokens):

- `math`, `code`, `sql` and `prose` are identical. `proof` differs.
- Stock with only `GGML_OP_OFFLOAD_MIN_BATCH=6` gives the tuned `proof` text exactly. Stock computes parts of batches under 32 tokens on the CPU, which rounds differently from the GPU. The pool, prefetch, slot sizes and kernels changed nothing.
- With fusion on, as it normally runs, tuned and stock greedy texts differ, because the new node order changes which operations upstream fuses. The tuned variants agreed with each other on `math` and `code`, except the unbalanced width-2048 trial.
- The two kernels match the stock ones byte for byte on [synthetic projections and sorts](../engines/nemochonk/bench/kernels.cpp). Equal router scores may sort in a different order.

**Session.** [`engines/nemochonk/bench/session.py`](../engines/nemochonk/bench/session.py) on the packaged server, temperature 1, top-p 1, min-p 0.005, seed 42 ([records](../results/nemochonk-session.jsonl), last row):

| Step | Result | Tokens | Decode | p95 gap |
|---|---|---:|---:|---:|
| `math.txt` | `7/22` | 975 | 64.1 tok/s | 22.9 ms |
| `code.txt` | 3,616 / 3,616 cases | 7,173 | 64.0 tok/s | 21.0 ms |
| 49,845-token prompt, three planted facts | all three recalled | 944 | 57.1 tok/s | 21.9 ms |
| Follow-up on that context | correct, 0.4 s of prefill | 2,512 | 54.2 tok/s | 23.1 ms |
| Cancel a stream, ask again | correct | 29 | 56.1 tok/s | 29.1 ms |
| API smoke test with a tool call | 6 / 6 | | | |

One seed per task is not a quality evaluation. The host stayed up through all runs at the stock 320 W limit, with sampled peaks up to 302 W.

llama-server also applies its default **top-k 40**, because the launcher does not set top-k. The Gate 1 runs had it too. Pass `--top-k 0` for sampling without it.

## What did not help

- `--load-mode auto` pinned nothing. Computing 30% of the misses on the CPU dropped `code` to 21.3 tok/s.
- Evicting pool copies of experts that VRAM also holds: 32 tok/s. They have to be read from disk again as soon as VRAM drops them. The simulation that favored it had a bug.
- **Exclusive VRAM ↔ host pool with D2H writeback** (25 December, [with ring reuse](../results/nemochonk-host-slots.jsonl)). Exact `0.0000` parity. Fixed-group writeback (`excl1`) cut pool reads **−40%** at 50K (2,335 → 1,393) and **−45%** at 180K (3,181 → 1,740), but writing back 10.6 / 21.9 GiB over PCIe slowed decode below `base` (HTTP 46.59 vs 46.47–46.53 s at 50K, 167.25 vs 166.84–167.05 s at 180K). Including borrowed groups (`excl2`) was worse still (47.12 s at 50K, `rewind` 61.0 vs 66.6 tok/s), because borrowed banks are wiped between turns. Removed from the engine.
- Hits first, then misses, as two passes: 52.5 against 52.1 tok/s.
- Three or four prefetched experts per layer: on `UD-Q2_K_XL` the same speed as two, with more traffic. On `GSQ-RCO-IQ2_S` with patch `0015` ([25 December sweep](../results/nemochonk-iq2s-fixed-sweep.jsonl)), `GUESS=16`, `PREFETCH=3`, `HOST_WHOLE=8` beat `8/2/2` on `math` (68.95 vs 64.41–65.40 tok/s, **+5.4–7.0%**) and `code` (81.69 vs 78.26–78.95 tok/s, **+3.5–4.4%**), at 50K on 6/6 turns (pool wait 0.74 vs 0.99–1.00 s, direct I/O 1,643 vs 1,727 MiB, +1.1–2.5% decode) and at 180K on 4/5 turns (mean 43.44 vs 42.96–43.03 tok/s, pool wait 0.72 vs 1.07–1.09 s, **−33%**). `UD-Q2_K_XL` also improved on `code` (+1.9%, 63.78 vs 62.59 tok/s; `math` 47.28 vs 47.40 tok/s) with identical greedy SHAs, so `16/3/8` is now the launcher default. `GSQ-RCO-IQ2_S` has 15 layer size-classes (vs 8 in `UD-Q2_K_XL`), so `HOST_WHOLE=8` pins 5 early singleton layers (`4, 5, 8, 9, 12`) while still missing Layer 3 (grouped with Layers 10 and 14).
- **Zero-sync per-turn telemetry** (patch `0016`, `LLAMA_MOE_CACHE_TURN_STATS=1` default, [overhead records](../results/nemochonk-turn-telemetry.jsonl)): reads only host-side monotonic counters at `server_slot::release()` (~9 µs per turn, **0.00% overhead** across mirrored `off/on/off` 50K runs at `HOST_POOL=23808`, every turn within ±0.06% of `off1`/`off2`, exact `0.0000` parity). On `short` (50K, `16/3/8`), `prefetch` usefulness is 63.9–69.7%, `lookup` drives 1,156 pool reads (370.7 µs/r, 428 ms wait) vs 89–490 on follow-ups; on `full` (180K), import read-ahead waits 11.6 s (`111,264 ahead / 1,502 late / 22,214 miss`). When `MemAvailable` leaves < ~100 MiB headroom above `reserve + other` at `pool_mib=24064`, `kcompactd0` wakes under `vm.watermark_boost_factor=15000` (10% outside CPU, ~1 tok/s slower); `HOST_POOL=23808` restored clean 0.5% outside CPU.
- **Per-layer whole pinning** (`LLAMA_MOE_CACHE_HOST_WHOLE_LAYER=1` default, `HOST_WHOLE=6`, [results](../results/nemochonk-whole-layer.jsonl)): pins the earliest MoE layers (including Layer 3) in singleton pool classes up to `size/3`, exact `0.0000` parity. On `ab.py`, `GSQ-RCO-IQ2_S` math improved 69.14 → 69.83 tok/s (direct I/O 1,900 → 1,737 MiB, **−8.6%**) and `UD-Q2_K_XL` math improved 47.04 → 48.51 tok/s (**+3.1%**, pool wait 3.21 → 2.52 s, **−21%**, direct I/O 3,752 → 3,420 MiB, **−8.9%**). At 50K (`short`, seed 42, `wl1_w8`), pool reads dropped 2,515 → 2,346 (**−6.7%**), wait 829/817 → 723 ms (**−12.2%**), direct I/O 1,914 → 1,730 MiB (**−9.6%**), HTTP 46.14 vs 46.25/46.18 s. At 180K (`full`, seed 44, `wl1_w6`, 6 layers = 5.26 GiB), 5/5 decode turns beat both controls (43.63 vs 43.43/43.52 tok/s, pool reads 2,930 → 2,628 **−10.3%**, wait 788/779 → 602 ms **−23.1%**, direct I/O 1,762/1,759 → 1,569 MiB **−10.9%**, cold import 139.97 vs 139.14/139.32 s, +0.65 s).
- **Adaptive guess depth** (patch `0017`, `LLAMA_MOE_CACHE_ADAPT=1` default, [simulation & hardware results](../results/nemochonk-adaptive.jsonl)): counterfactual replay (`adapt_sim.cpp`; note `MCT1` omits wide-batch `count_selected()` adoption, offsetting `pool_read` +47–57% vs live while matching VRAM hit rate within 1.3–1.7%) predicted `G=16` thrashing under reduced pools. Hardware `ab.py` confirmed: at 16 GiB, `G=8` beat `G=16` (**+6.4% code**, 66.16 vs 62.16 tok/s, read 9.94 vs 15.77 GB **−37%**); at 12 GiB, `G=4` beat `G=16` (**+31.0% code**, 47.09 vs 35.96 tok/s, read 20.35 vs 41.88 GB **−51.4%**). Adjusting active `n_guess` (`16 ↔ 8 ↔ 4`) from rolling 32-token `pool_reads/tok` (zero graph rebuilds, exact `0.0000` parity across live switches and mid-generation cancellation) won **5/5 turns** on held-out 50K seed 43 at 12 GiB (`25.5→32.1`, `33.0→43.0`, `30.8→41.8`, `28.4→39.8`, `25.1→36.9 tok/s`, **+26.1–47.1%**, SSD reads **−54–56%**, HTTP 92.27/92.35 → 80.64 s), **4/5 turns** at 16 GiB (HTTP 64.11 → 62.50 s, **+6.5–9.7%** on 4 turns), with **zero regression** at full pool 50K (HTTP 46.52 vs 46.54/46.56 s) and 180K seed 45 (HTTP 160.64 vs 160.86/160.96 s, 0 MiB swap).
- Keeping the whole first MoE layer in the pool: 62.3 against 62.6 tok/s.
- Frequency-based pool eviction on its own: within 2% of LRU in a [trace replay](../engines/nemochonk/bench/pool_sim.cpp).

**N-gram speculation** (`--spec-type ngram-simple --spec-ngram-simple-size-m 128`) helps only when the answer copies its input. One run each, greedy:

| Draft length | Rename a function and repeat the file, 777 tokens | `code.txt`, 1,100 tokens |
|---:|---:|---:|
| none | 56.4 tok/s | 60.6 tok/s |
| 4 | 55.8 | |
| 48 | 61.4 | |
| 128 | **66.6** (590 of 768 drafted tokens accepted) | 56.0 (13 of 223 accepted) |
| 256 | 60.3 | |

The edit was the same text every time. The `code.txt` text differed. A wrong draft costs a full wide pass, so this is not a default.

`--backend-sampling` gave about 3% (64.0 against 62.3 tok/s, same greedy text). Upstream calls it experimental, so it is not a default.

## Where the time goes now

A [CUPTI profile](../bench/cupti_timeline.cpp) from before the slot changes shows 16.0 ms per token with instrumentation: 10.5 ms of kernels, 9.2 ms of uploads, 5.9 ms of overlap between them and 2.1 ms idle. About 5 ms are dense Q5_K and Q6_K products, which already run near the memory bandwidth. The rest is spread over many small operations. The idle time is mostly waiting for disk reads and the CPU step between tokens. Large further gains would need a smaller quant or speculation.

### Sparse VEC decode attention (0018)

Patch `0018` (`LLAMA_NEMOCHONK_SPARSE_VEC=1` default) adds an exact SM86 warp-ballot sparse path to `flash_attn_ext_vec` for single-token `D=256` `Q8_0`/`Q4_0` decode attention when `mask->ne[0] >= max(4096, 2 * bound)` (`bound=2048` from `top_k`), taking precedence over upstream sparse MMA and preserving identical split-K reduction groups via `grid_reference`.

- **Exactness.** Synthetic [`sparse_vec_test.cpp`](../engines/nemochonk/bench/sparse_vec_test.cpp) (`Q8_0` and `Q4_0`, lengths `3840`–`524288`, 5 mask layouts): `819,200` bytes each, **0-byte diff**. `Q8_0` at `204,800`: dense `1281`–`1286 us` → sparse `39.91 us` contiguous tail (**32.1×**), `65.39 us` grouped-by-4 (**19.7×**), `113.95 us` scattered (**11.2×**); at `524,288`: dense `3320`–`3386 us` → `65.77` / `75.95` / `112.92 us` (**29.5–50.5×**). Server parity (`dev/parity.py`, 131K slot, 57,362 prompt tokens, `cache=1024 MiB`): **identical `0.0000`** on both turns (`52.6 → 57.6` and `51.0 → 54.9 tok/s`).
- **Mirrored `long_agent.py` A/B** (`GSQ-RCO-IQ2_S` `e9144389…`, `Q8_0` KV, embedded template, no PLE or speculation, 320 W, 3200 MT/s, `gpu_unlock` off, `off1 → on1 → off2`, [`results/nemochonk-sparse-vec.jsonl`](../results/nemochonk-sparse-vec.jsonl)):
  - **50K** (`65,536` slot, `pool=23808`, `cache=1533.49 MiB`, `min_free=590 MiB`, `swap=0`, seed 42): `64.06–67.56` (`off`) → **`69.07–75.38 tok/s`** (`on`, **+7.8–12.5%** across all 6 turns; retry 11/11 and turn 2–6 `response_sha256` identical across all three runs).
  - **180K** (`204,800` slot, `pool=22528`, `cache=766.1 MiB`, `min_free=535–550 MiB`, `swap=0`, seed 44): `42.89–43.89` (`off`) → **`62.91–67.13 tok/s`** (`on`, **+46.2–53.2%** across all 5 turns; 11/11 edit and turn 2–5 `response_sha256` identical across all three runs; prefill unchanged at `133.5–133.6 s`).
- **180K CUPTI decode profile** (`204,800` slot, `180,154` occupied, `pool=22528`, [`results/nemochonk-decode-profile.jsonl`](../results/nemochonk-decode-profile.jsonl)): `flash_attn_ext_vec_q8_0` dropped from **8.548 ms/tok** (`1072.1 us × 8`, 43.1% of kernel time) to **0.707 ms/tok** (`89.2 us × 7.9`, **12.1×** faster). Total kernel time fell `19.83 → 11.83 ms/tok`. Remaining top items: `copy M1 big` `9.284 ms/tok` (212.4 MiB/tok @ 24.0 GB/s, 6.84 ms overlapped), `lightning_indexer_kernel_vec` `0.912 ms/tok`, `top_k_radix_select` `0.195 ms/tok`, and `idle` `2.09 ms/tok`.

### Compact causal metadata and packed masks (0019)

Patch `0019` (`LLAMA_NEMOCHONK_COMPACT_MASK=1` default) replaces the full `[n_kv, width]` F16 causal mask on both `CUDA0` and `CUDA_Host` with two I32 position vectors (`cell_pos`, `query_pos`), inline causality in `lightning-indexer` (slicing to 256 queries above 204,800 cells without creating sub-8-query ragged tails), and a packed 32-bit selection bitset (`[n_kv/32, logical_width]` I32, 16× smaller than F16) consumed directly by both `fattn-mma-f16` (expanding bits to `0x0000`/`0xfc00` in shared memory) and `fattn-vec`. Existing logical FA call widths and `grid_reference` occupancy are preserved.

- **Exactness.** Synthetic [`compact_mask_test.cpp`](../engines/nemochonk/bench/compact_mask_test.cpp) passed with **0-byte diff** across inline-causal `lightning-indexer` (`n_kv=4096..205056`, `n_q=1..512`), packed `top-k+FA` (`n_kv=4096..524288`, `n_q=1..2048` incl. `257/513/580/1023/1024`), packed `VEC` (`Q8_0`/`Q4_0`, 5 mask layouts), and causal-only `2048`/`2304` cases; F16 `sparse_vec_test` also stayed 0-byte identical. Server parity (`dev/parity.py`, `GSQ-RCO-IQ2_S`, `Q8_0` KV, 320 W): **identical `0.0000`** on both turns at 131K (`57,362` tokens, `width=4096`) and ragged tail (`555` tokens, `width=2048`).
- **`dev/buffers` sizing** (`GSQ-RCO-IQ2_S`, `Q8_0` KV, 512 MiB cache control, MiB):

| Slot / width | `EARLY_UPLOAD` | `CUDA0` compute (before → after) | `CUDA_Host` compute (before → after) | Free VRAM |
|---|---:|---:|---:|---:|
| `204800/4096` | `2` | `4240.22` → **`2641.58`** | `1696.13` → **`240.92`** | `2691` |
| `204800/2048` | `2` | `3420.11` → **`2015.57`** | `848.06` → **`120.85`** | `3317` |
| `393216/2048` | `2` | OOM (`5076.11`) → **`2129.01`** | **`121.57`** | `2225` |
| `524288/2048` | `2` | OOM (`6228.11`) → **`2290.01`** | **`122.07`** | `1383` |
| `524288/2048` | `1` | OOM → **`1630.01`** | **`122.07`** | `2031` |
| `655360/2048` | `1` | OOM → **`1791.01`** | **`122.57`** | `1191` |
| `786432/1024` | `1` | OOM → **`1702.00`** | **`63.04`** | `599` |

- **180K `long_agent.py` audit** (`cm-180k-on1`, `204,800` slot, `pool=22528`, seed 44, 320 W / 3200 MT/s / `gpu_unlock` off, [`results/nemochonk-compact-mask.jsonl`](../results/nemochonk-compact-mask.jsonl)): `ok=True`, `compute_mib=2641.58`, `cache_mib=766.1`, `min_free_mib=2095` (up from `548 MiB`), `swap=0`, prefill **`129.88 s`** (down from `133.62 s`), 11/11 edit cases, turns 2–5 `response_sha256` identical to Wave 1. Decode stayed at `62.86 / 64.64 / 63.80 / 65.03 / 64.40 tok/s` until `serve` reclaimed the `~1.5 GiB` into fixed cache slots below.

### Direct `Q8_0` decode indexer, `__ffs` sparse-vec, and split DMA (`0020`–`0022`)

- **Patch `0020`** (`LLAMA_NEMOCHONK_FAST_INDEXER=1` default): SM86 direct 4-head `Q8_0` single-query `lightning-indexer` (0 SMEM, 0 barriers). Synthetic [`wave3_kernel_test.cpp`](../engines/nemochonk/bench/wave3_kernel_test.cpp): **0-byte diff**, **1.27–1.64× faster** (`204.8K: 145.9 → 112.3 us`, `524K: 362.7 → 281.8 us`, `655K: 462.2 → 363.8 us`, `786K: 551.4 → 422.6 us`).
- **Patch `0021`** (`LLAMA_NEMOCHONK_SPARSE_VEC_FFS=1` default): `__ffs` ascending bit scan for packed `sparse-vec`. **0-byte diff**, **1.63–2.31× faster** on scattered masks (`204.8K: 142.7 → 61.8 us`, `524K: 132.4 → 72.6 us`, `786K: 148.0 → 90.8 us`), zero tail regression.
- **Patch `0022`** (`LLAMA_MOE_CACHE_PINNED_IDS=1`, `LLAMA_MOE_CACHE_SPLIT_DMA=1` defaults): pinned 64 KiB router IDs issued immediately at `build_mark`, per-part host-pool readiness (`part_left` alongside `left`), and up-before-down split DMA (`down_wait` strictly between `ffn_moe_up` and `ffn_moe_down`, deferring `prefetch()` until after `ev_upload_down`). `read_ahead_test` passed quiesce bursts (10,336 experts equal file); 131K `dev/parity.py` kept **0.0000** diff on both turns.
- **Combined unreclaimed `0001`–`0022`** (`GSQ-RCO-IQ2_S` `e9144389…`, `Q8_0` KV, embedded template, no PLE or speculation, 320 W / 3200 MT/s / `gpu_unlock` off, [`results/nemochonk-wave34.jsonl`](../results/nemochonk-wave34.jsonl)): 180K `64.70–66.96 tok/s` (prefill `130.05 s`, `min_free=2084 MiB`), 50K `69.45–74.77 tok/s` (prefill `25.29 s`, `min_free=1346 MiB`).
- **180K CUPTI progression** (`204,800` slot, `180,154` occupied, `pool=22528`, [`results/nemochonk-decode-profile.jsonl`](../results/nemochonk-decode-profile.jsonl)):

| Profile | Patches | `cache_mib` | `per_tok_ms` | `kernels_ms` | `flash_attn_ext_vec` | `lightning_indexer` | `idle_ms` |
|---|---|---:|---:|---:|---:|---:|---:|
| `base-180k` | `0001`–`0017` | `576` | `33.33` | `19.83` | `8.548 ms` | `0.932 ms` | `11.04` |
| `sv-180k` | `0001`–`0018` | `768` | `16.36` | `11.83` | `0.707 ms` | `0.912 ms` | `2.09` |
| `w34-180k` | `0001`–`0022` | `768` | `16.84` | `11.48` | `0.526 ms` | `0.725 ms` | `1.76` |
| `reclaimed-180k`* | `0001`–`0022` | `2624` | `15.38` | `11.40` | `0.523 ms` | `0.722 ms` | `1.97` |

*Note: `reclaimed-180k` was profiled at `cache_mib=2624` prior to the `+384 MiB` lazy VRAM margin fix below.

### VRAM reclamation and per-width lazy margin

Lowering `serve`'s `BASE_MIB` to match the compact-mask `dev/buffers` savings revealed a **width-dependent lazy CUDA allocation delta** allocated on the first forward pass after `/health` (`ggml_cuda_pool`, `top_k`, cuBLAS, copy/ID backends): ~`369 MiB` at width `6144`, ~`338 MiB` at `4096`, ~`180 MiB` at `2048`, ~`111 MiB` at `1024`, and ~`113 MiB` at `512`. `serve` now budgets `+432 MiB` for widths `>= 3072` (and `262144/4096`), `+256 MiB` for extended `width=2048`, `+192 MiB` for `width=1024`, and `+160 MiB` for `width=512/256`.

Safe reclaimed `long_agent.py` runs (`GSQ-RCO-IQ2_S` `e9144389…`, `Q8_0` KV, embedded template, no PLE or speculation, temp 1.0 / top-p 1.0 / top-k 40 / min-p .005, 320 W / 3200 MT/s / `gpu_unlock` off, fresh server with OS cache retained, [`results/nemochonk-reclaimed.jsonl`](../results/nemochonk-reclaimed.jsonl)):

| Session | Width | `cache_mib` | `pool_gib` | Import s | Decode tok/s (all turns) | `min_free_mib` | Swap | Repair |
|---|---:|---:|---:|---:|---|---:|---:|---|
| 50K (`65,536`, seed 42) | `6144` | `2295.14` | `22.91` | `25.50` | **`72.23–78.33`** (Wave 0: `64.06–67.56`, **+13–16%**) | `594` | `0` | 11/11 (retry) |
| 180K (`204,800`, seed 44) | `4096` | `2228.23` | `21.65` | `131.31` | **`68.28–72.53`** (Wave 0: `42.89–43.89`, **+59–65%**) | `630` | `0` | 11/11 (1st try) |

### Extended `--long` calibration (`GSQ-RCO-IQ2_S`, `Q8_0` KV)

`n_ctx_train` is `1,048,576`. `dev/buffers` measured the exact physical RTX 3080 10 GB VRAM ceiling for `GSQ-RCO-IQ2_S` + `Q8_0` KV (`>= 512 MiB` cache + `>= 512 MiB` free VRAM) at **`786,432` (`768K`)**: `819,200/256` dropped to `593 MiB` free at `cache=512` (before lazy delta) and `851,968/256` to `389 MiB`.

Nearly-full (`95.4–95.6%` occupied, full `3×4096 + 1024` generation headroom) `long_agent.py` calibration runs (`GSQ-RCO-IQ2_S` `e9144389…`, patches `0001`–`0022`, `Q8_0` KV, embedded template, no PLE or speculation, temp 1.0 / top-p 1.0 / top-k 40 / min-p .005, 320 W / 3200 MT/s / `gpu_unlock` off, fresh server with OS cache retained, [`results/nemochonk-long-calibration.jsonl`](../results/nemochonk-long-calibration.jsonl)):

| Context / tokens | Seed | Width (overlap) | `cache_mib` | Import s | Decode tok/s (all turns) | `min_free_mib` | `min_avail_kib` | Swap | Repair |
|---|---:|---|---:|---:|---|---:|---:|---:|---|
| `524,288` / `500,105` | 44 | `2048` (`2`) | `913.99` | `705.7` | **`59.93–62.26`** | `779` | `3,896,512` | `0` | 11/11 (1st try) |
| `655,360` / `625,079` | 44 | `2048` (`1`) | `723.47` | `1056.8` | **`56.21–58.50`** | `793` | `3,910,700` | `0` | 11/11 (1st try) |
| `655,360` / `625,079`* | 42 | `2048` (`1`) | `883.20` | `1059.0` | **`56.05–59.29`** | `645` | `3,951,756` | `0` | 11/11 (1st try) |
| `720,896` / `688,124` | 44 | `1024` (`1`) | `541.99` | `1586.0` | **`54.35–55.66`** | `861` | `3,880,332` | `0` | 11/11 (1st try) |
| `720,896` / `688,124`* | 42 | `1024` (`1`) | `787.45` | `1582.8` | **`54.05–57.05`** | `595` | `3,879,148` | `0` | 11/11 (1st try) |
| **`786,432` / `752,018`** | 44 | `512` (`1`) | `541.99` | `3207.9` | **`50.04–54.41`** | `581` | `3,790,260` | `0` | 11/11 (1st try) |
| **`786,432` / `752,018`** (`--long`) | 42 | `512` (`1`) | `541.99` | `3203.1` | **`48.96–53.77`** | `581` | `3,933,412` | `0` | 11/11 (1st try) |

*Tightened per-width lazy VRAM margin runs (`+256 MiB` at `2048`, `+192 MiB` at `1024`). Note `720k-s42` was run in reversed order immediately after `786k-s42`.

All **7/7** extended runs passed deep recall, sandboxed 11/11 repair on the first try, and stale-value rewind with `0` swap and `min_free_mib >= 581 MiB`. `--long` is therefore set to **`786,432`** for default `GSQ-RCO-IQ2_S` (falling back to width `256` down to `9,502 MiB` free VRAM), **`720,896`** for `--uncensored`, and **`524,288`** for `--quant UD-Q2_K_XL`. `--budget` supports `1..786,432`. Note that `786,432` cold import at width `512` takes ~`53.4 min` (`49–54 tok/s` decode); for faster imports (~`11.8–26.4 min`), pass `--context 524288` (`60–62 tok/s`), `--context 655360` (`56–59 tok/s`), or `--context 720896` (`54–57 tok/s`).

### Waves 6–9d: sparse prefill, fusions, MMVQ/top-k, prefetch gating, and wider batches (`0023`–`0034`)

All CUDA kernels authored by GPT-6.3 Astra and verified `0`-byte diff (except `0026` prefill MMA: `common0=5/5`, `top1_diff=0.0423`, `0` NaN/Inf). Packaged in `build/server-nemochonk` (`d5e80b7`):

- **`0023`–`0025`:** `w=512` bulk read-ahead/early-upload, `128 MiB` compact indexer score slicing (`LLAMA_NEMOCHONK_INDEXER_SLICE_MIB=128`), and SM86 direct `Q8_0` sparse MMA prefill attention (`LLAMA_NEMOCHONK_SPARSE_PREFILL=1`). Physically unlocked `851,968`/`917,504` contexts on 10 GB VRAM.
- **`0026`:** Tensor Core prefill + 4-key decode `Q8_0` lightning indexer (`LLAMA_NEMOCHONK_MMA_INDEXER=1`). Wave 8 (`results/nemochonk-wave8-indexer.jsonl`): 180K `96.0 s`, 500K `305.1 s`, 752K `762.0 s`.
- **`0027`–`0029` + `GUESS=6, PREFETCH=2`:** Exact FP32 `softcap+relu_sqr` fusion (`1.76–1.98×`) + 3-way QKV `concat3` (`2.53–2.55×`, `-2.00 MiB`), NemoChonk `d=128, v=64, r=3` specialized `gated_delta_net_cuda` (`1.46–2.70×`, **`-82.50 MiB`** VRAM), and bitonic warp/shared descending argsort for 512-expert router (`1.72–3.78×`). Wave 9 (`results/nemochonk-wave9-fusions.jsonl`): 50K `21.57 s`, 180K `92.96 s`, 500K `295.85 s`, 752K `744.05 s`.
- **`0030`–`0032`:** HC3 3-stream read+RMS (`1.48–1.61×`) & write (`2.48–2.86×`, **`-41.50 MiB`** VRAM), SM86 decode MMVQ tuning (`143/145` wins across 50 GGUF shapes; `IQ4_XS` 408 MiB head already hits `710.7 GB/s` = `93.5%` peak), and exact radix `top-k` compaction (`1.68×` decode / `1.26–1.32×` prefill, `0`-byte diff across `89.9 MB` masks).
- **`0033`–`0034` + wider default widths:** Demand-first non-blocking prefill read-ahead (`LLAMA_MOE_CACHE_FAST_RA=1`, `−1.83 s` at 180K), confidence-gated decode prefetch by `(layer, guess_rank)` (`LLAMA_MOE_CACHE_PREFETCH_CONF=0.75`, `-77.6%` waste on 180K), and wider default batch widths (`204,800`: `6144 5120 4096 3072 2048`, `524,288`: `6144 5120 4096 2048 1024`, `786,432`: `2560 2048 1024 512 256`, `851,968`: `1536 1024 512`).

**Wave 9d final benchmarks** (`GSQ-RCO-IQ2_S` `e9144389…`, `0001`–`0034`, `Q8_0` KV, embedded template, no PLE or speculation, `GUESS=6, PREFETCH=2, PREFETCH_CONF=0.75`, `gpu_unlock: on`, `320 W`, `3200 MT/s`, `seed=44`, fresh server with OS cache retained, `swap=0`, all `11/11` edit on 1st try; [`results/nemochonk-wave9d-final.jsonl`](../results/nemochonk-wave9d-final.jsonl)):

| Session (slot / width) | `cache_mib` | Import s (tok/s) | Decode tok/s (all turns) | `min_free_mib` |
|---|---:|---:|---|---:|
| 50K (`65,536 / 6144`) | `2,297.8` | **`20.66`** (`2,421.6`) | **`78.06–83.15`** | `781` |
| 180K (`204,800 / 6144`) | `1,657.4` | **`73.23`** (`2,458.7`) | **`71.02–78.50`** | `595` |
| 500K (`524,288 / 6144`) | `664.5` | **`271.54`** (`1,841.7`) | **`62.90–67.63`** | `603` |
| 752K (`786,432 / 2560`) | `511.0` | **`622.64`** (`1,207.8`) | **`56.34–59.72`** | `581` |

*Earlier `851,968/1024` (`816K` prompt, `0029`, `seed=44`, [`results/nemochonk-wave10-long.jsonl`](../results/nemochonk-wave10-long.jsonl)):* `1,257.1 s` (`20.95 m`), `51.8–54.8 tok/s`, `11/11`, `min_free=559 MiB`, `swap=0`.

**Post-`0034` `177K` CUPTI profile** (`w9d-0034-180k`, `204,800/6144`, `ov=2`, `PREFETCH_CONF=0.75`, `cache=1,657 MiB`, greedy; [`results/nemochonk-decode-profile.jsonl`](../results/nemochonk-decode-profile.jsonl)):

- Prefill: `72.23 s` wall (down from `89.95 s` on `0032 w=4096`), `kern=65.22 s`, `h2d=23.28 s / 512.2 GiB` (down from `40.35 s / 862.3 GiB`), `ra_wait=6.82 s` (down from `15.1 s`).
- Decode: `15.53 ms/tok`, `kern=9.90 ms/tok` (down from `11.19 ms/tok` on `0026`), `big_h2d=5.45 ms/tok / 124.9 MiB/tok` (down from `9.21 ms/tok / 209.9 MiB/tok`), `both=3.61 ms/tok`, `idle=3.79 ms/tok`.

### Warm multi-seed replay (`bench/long_agent.py --seeds`)

To avoid repeating expensive cold prefills (`9–42 min` per pair at `500K–816K`), `bench/long_agent.py` now supports `--seeds S1 S2 ... [--slot-cache DIR] [--reuse-prefix]`. It cold-imports the rendered prefix once via `POST /completion` (`n_predict: 0`), saves `prefix.bin` + SHA-256 `prefix.json` via `POST /slots/0?action=save`, restores `prefix.bin` before each seed via `POST /slots/0?action=restore`, enables `return_progress: true` on `lookup` to abort immediately if `prompt_progress.cache < 0.9 * prefix_count`, and emits one audited row per seed via `bench/long_agent_report.py`. The original cold-import mode remains unchanged.

### Waves 10–12: `0035`–`0039`, `131,072/6144`, and `--long = 851,968`

All CUDA kernels authored by GPT-6.3 Astra and verified `0`-byte diff on synthetic tests plus `0.0000` greedy/top-5 parity on server runs. Packaged in `build/server-nemochonk` (`8dbd578`, patches `0001`–`0039`):

- **`0035`:** Extended SM86 fast radix `top-k` to `256`/`512` rows up to `131,072` cols (`topk_fast_test.cpp`: `88/88` `0`-byte diff through `917,504` cols, `1.086–1.242×` at `256` rows, `1.099–1.189×` at `512` rows).
- **`0036`:** SM86 MMQ `IQ3_S`/`IQ3_XXS` sign-spread + `prmt.b32 0x89ab` unpack (`mmq_unpack_test.cpp`: `0`-byte diff, `10/10` paired wins: `1.014–1.023×` `IQ3_S`, `1.029–1.037×` `IQ3_XXS`; `IQ2_S` left unchanged). Combined `0035`–`0036` `180K/6144` ABBA: `71.20 → 70.69 s`.
- **`0037`:** `16×64` SM86 prefill indexer MMA tile (`−21.7%` to `−23.4%` kernel time across `65K–917K`, `0`-byte diff vs `8×64`, `0` spills, `0 MiB` extra VRAM). `180K` ABBA `70.88 → 69.71 s`; `500K`-slot (`375,801` tok) `193.35 → 188.04 s`.
- **`0038`:** Partial early down-expert upload using `ggml_gallocr` `copy_max` slack on `overlap=1` (`LLAMA_MOE_CACHE_PARTIAL_DOWN=1` default, `0 MiB` extra VRAM, `4,021` staged experts byte-identical). `500K`-slot (`375,801` tok, `ov=1`) ABBA `187.83 → 178.35 s` (`−5.05%`); `180K` `ov=1`: `83.60 → 78.94 s` (`−5.58%`). (Early decode host-pool read candidate regressed decode `0.12–0.15%` and was reverted before exporting.)
- **`0039`:** Prefill-only direct-layout SSM conv (`n_tokens >= 32`, `ssm_conv_test.cpp`: `46/46` `0`-byte diff, `1.92–3.20×` faster). `180K` ABBA `69.55 → 68.29 s` (`−1.82%`), zero decode regression; `500K`-slot pair `178.54 → 174.06 s` (`−2.51%`). (Un-gated version regressed decode `0.38%` and was reverted first.)
- **`131,072/6144` default:** ABBA beat `4096` (`37.19` vs `45.76 s`, `−8.57 s` / `1.230×`, decode `81.56` vs `79.76 tok/s`, `free_after=825–865 MiB`).
- **`--long` promoted to `851,968` (`1536/1024/512`):** On `0038`, warm multi-seed `851,968/1536` (`815,963` tok, [`results/nemochonk-wave10-long.jsonl`](../results/nemochonk-wave10-long.jsonl)) imported in `827.70 s` (`1.518×` faster than `0029 w=1024`'s `1,257.14 s`), decoding `53.81–57.19` (`s44`) and `53.85–57.57 tok/s` (`s42`), both `11/11` (note `4.63 GB` slot save peaked `885/599 MiB` swap; cold `0039` below had `swap=0`).

**Wave 12 final benchmarks** (`GSQ-RCO-IQ2_S` `e9144389…`, `0001`–`0039`, `Q8_0` KV, embedded template, no PLE or speculation, `GUESS=6, PREFETCH=2, PREFETCH_CONF=0.75, PARTIAL_DOWN=1`, `gpu_unlock: on`, `320 W`, `3200 MT/s`, `seed=44`, fresh server with OS cache retained, `swap=0`, all `11/11` edit on 1st try; [`results/nemochonk-wave12-final.jsonl`](../results/nemochonk-wave12-final.jsonl), [`results/nemochonk-wave10-long.jsonl`](../results/nemochonk-wave10-long.jsonl)):

| Session (slot / width) | `cache_mib` | Import s (tok/s) | Decode tok/s (all turns) | Staged GiB | `min_free_mib` |
|---|---:|---:|---|---:|---:|
| 50K (`65,536 / 6144`) | `2,394.3` | **`20.24`** (`2,472.9`) | **`77.80–82.64`** | `0.0` | `757` |
| 100K (`131,072 / 6144`) | `1,870.8` | **`38.00`** (`2,632.6`) | **`76.26–81.20`** | `0.0` | `845` |
| 180K (`204,800 / 6144`) | `1,743.9` | **`70.64`** (`2,548.6`) | **`72.84–78.89`** | `0.0` | `575` |
| 500K (`524,288 / 6144`) | `765.4` | **`244.42`** (`2,046.1`) | **`63.94–68.67`** | `265.1` | `581` |
| 625K (`655,360 / 4096`) | `573.1` | **`359.72`** (`1,737.7`) | **`60.91–63.40`** | `494.6` | `830` |
| 688K (`720,896 / 2048`)* | `1,004.6` | **`567.33`** (`1,212.9`) | **`59.40–62.44`** | `1,086.3` | `738` |
| 752K (`786,432 / 2560`) | `567.6` | **`561.30`** (`1,339.8`) | **`56.87–60.08`** | `950.5` | `601` |
| 816K (`--long`, `851,968 / 1536`) | `622.2` | **`821.67`** (`993.1`) | **`54.99–57.75`** | `1,716.7` | `604` |
| 880K (stretch, `917,504 / 512`) | `593.5` | **`1,799.03`** (`489.1`) | **`53.08–56.06`** | `5,550.4` | `576` |

*`688K` (`720,896`) caps width at `2048`, making its import slightly slower than `752K` (`786,432/2560`).

**`180K` CUPTI progression** (`204,800` slot, greedy; [`results/nemochonk-decode-profile.jsonl`](../results/nemochonk-decode-profile.jsonl)):

| Profile | Patches | Width / `cache_mib` | Turn 1 s | `prefill_kern_s` | `h2d >= 1M` (GiB) | Decode `tok/s` (`ms/tok`) | `kernels_ms` | `idle_ms` |
|---|---|---|---:|---:|---:|---:|---:|---:|
| `base-180k` | `0001`–`0017` | `4096 / 576` | — | — | — | `29.93` (`33.33`) | `19.83` | `11.04` |
| `sv-180k` | `0001`–`0018` | `4096 / 768` | — | — | — | `59.92` (`16.36`) | `11.83` | `2.09` |
| `w34-180k` | `0001`–`0022` | `4096 / 768` | — | — | — | `59.22` (`16.84`) | `11.48` | `1.76` |
| `reclaimed-180k` | `0001`–`0022` | `4096 / 2624` | — | — | — | `64.92` (`15.38`) | `11.40` | `1.97` |
| `w9d-0034-180k` | `0001`–`0034` | `6144 / 1657` | `72.23` | `65.22` | `23.28 s` (`512.2`) | `64.46` (`15.53`) | `9.90` | `3.79` |
| `w11-0038-180k` | `0001`–`0038` | `6144 / 1728` | `70.48` | `63.62` | `23.28 s` (`512.2`) | `67.60` (`14.67`) | `9.80` | `3.16` |
| `w12-0039-180k` | `0001`–`0039` | `6144 / 1792` | **`69.00`** | **`61.04`** | `23.20 s` (`510.4`)* | **`72.01`** (`13.45`) | `9.88` | **`1.48`** |

*`w12-0039-180k` also recorded all `M1 > 64 KiB` prefill transfers (`31.74 s` / `697.0 GiB`). `0039`'s `nemochonk_ssm_conv_cuda` (`1.24 s`) completely replaced `ssm_conv_long_token` (`1.67 s`) + `cpy_scalar_transpose` (`1.42 s`) = `3.09 s`. Note `500K`-slot `ov=1` profile (`w11-0038-500k-ov1`): `77.82 s`, `93.8 GiB` staged, `ra_wait=4.50 s`, `58.84 tok/s`.

### Wave 13 (in progress): `0040`–`0042`, `720,896/3072`, and `--long = 851,968/1792`

Committed on `main` (`6094003`; [`results/nemochonk-wave13-widths.jsonl`](../results/nemochonk-wave13-widths.jsonl)):

- **Launcher A (`ace91b8`, unchanged `0039`):** Full-context `688K` runs caught `~+100 MiB` extra lazy-pool growth beyond `pos=0` probes (`720,896/4096`: `406.95 s`, `min_free=458 MiB`, rejected; `720,896/3072` at `BASE_MIB=9059`: `463.64 s`, `cache=855 MiB`, `min_free=486 MiB`, over-allocated cache). Recalibrated `serve` (`+140 MiB` margin, `720,896/3072 -> BASE_MIB=9220`) and promoted `720,896` default widths to `(3072 2560 2048 1024 256)` (also moves `--uncensored --long` to `3072`). Verified `688K` (`seed=44`): **`464.32 s` (`1,482 t/s`, `-103.01 s` / `1.222×` vs `2048`)**, `58.67–62.43 tok/s`, `cache=701.63 MiB`, `min_free=577 MiB`, `swap=0`, `11/11` edit on 1st try.
- **`0040` (`50bdcc6`):** Caps SM86 packed `Q8_0` sparse-prefill attention masks at 512 queries for `n_tokens <= 2048` (splits `513 -> 256+257`, leaves non-sparse-prefill whole-batch behavior intact). Verified `0` differing bytes / `251,658,240` vs `0039` (`511..2049` at `851,968` KV), `compact_mask_test` `116/116` + `36/36` slices on/off, `sparse_prefill_test` `149/149`, and `0.0000` server parity at `204800/2048` (`57,362` + `137` tok).
- **Launcher B (`25380a8`, on `0040`):** `816K` at `851,968/2048` hit `725.58 s` (`min_free=502 MiB`, `10 MiB` under gate — kept out of defaults). Promoted `--long` (`851,968`) default widths to `(1792 1536 1024 512)` (`BASE_MIB=9400`): **`760.73 s` (`1,073 t/s`, `-60.94 s` / `1.080×` vs `1536`)**, `54.77–56.55 tok/s`, `cache=498.31 MiB`, `min_free=588 MiB`, `swap=0`, `11/11` edit on 1st try.
- **`0041` (`f101d5f`):** Host-only zero-sync attribution counters under `LLAMA_MOE_CACHE_RA_STATS=1` (default `0`). On `177,394`-tok `500K`-slot `ov=1` (`75.05 s`, `29` batches), measured **`retire_wait_ms=32,044.8`** across `99,746` blocking `retire()` calls (`free_starve_ms=0.000`), `stale_reads=34,165/125,586` (`27.2%`), `demand_cv_wait_ms=5,532.4`, and **`shadow_whole_bytes=35,048,914,944` (`1.13 GiB/batch` — `4.5×` over the `256 MiB/batch` go/no-go gate for interior partial-down staging)**.
- **`0042` (`6094003`):** O(1) free-slot queue, nonblocking `cudaEventQuery` upload retirement, and bounded advance predicted reads prioritizing `partial.exact` (`LLAMA_MOE_CACHE_RA_NONBLOCK=1` default). `177K` `500K`-slot `ov=1` ABBA: `retire_wait_ms` **`32,052 → 0.0 ms`**, `stale_reads` **`34,158 (27.2%) → 19,954 (17.9%, -41.6%)`**, mean prefill **`75.185 → 74.554 s` (`-0.84%`)**, `min_free=592 MiB` unchanged, `0.0000` parity, `10,336` experts byte-identical across all modes.
- **Uncommitted `0043` (`lightning-indexer.cu`):** GPT-6.3 Astra's zero-spill `32×64` SM86 prefill indexer MMA (`80` regs, `32,768` B smem, `0` spill stores/loads per `build/nemochonk/idx43/tuned/ptxas.log`) awaits re-linking and benchmarking after Reset #15.
