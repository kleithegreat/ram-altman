# NemoChonk decode tuning

Overnight work on 23 December 2026: **32.6 → 62.6 committed tok/s** on the short greedy code arm of `UD-Q2_K_XL`, with the same 65,536 Q8_0 positions, 3,000 MiB expert cache and 1.1 GiB of free VRAM. Background and the first measurements are in the [Gate 1 evaluation](nemochonk.md).

The engine changes are one patch, [`nemochonk/engine.patch`](../nemochonk/engine.patch), on upstream `e251ff1f`. `.#server-nemochonk` applies it. `.#llama-upstream` stays stock as the control, and the Qwen4 stack is not touched.

## Where the time went

At the start a token took about 31 ms. The [Gate 1 budget](nemochonk.md#gate-2-verdict-conditional-go-only-if-you-want-nemochonks-quality200k-fit) assumed 8.3 ms of uploads at full PCIe speed. The uploads came from pageable memory and took about 1 ms per MoE layer, 29 ms per token, while the GPU waited.

| Step | `code` tok/s | What it does |
|---|---:|---|
| Stock, page cache warm | 32.6 | host lookup, then uploads from the mapped file, then experts |
| Early routing, async uploads | 28.4 to 30.9 | routes before attention and uploads on a second CUDA stream; pageable memory cancels the gain |
| Pinned host pool, LRU | 45.7 to 47.4 | uploads run at 24 GB/s and really overlap attention |
| Shared expert before the routed ones | 52.1 | more work for the GPU while uploads run |
| Prefetch from an early run of the next router | 58.2 | two likely experts per layer travel before they are selected, reads from disk start one layer earlier |
| Warp-per-row IQ3 kernel, rank argsort | 62.6 | expert projections 76 → 34 µs, argsort 18 → 6 µs |

All rows are single short runs of [`bench/nemochonk_ab.py`](../bench/nemochonk_ab.py): `math.txt` for 150 tokens, then `code.txt` for 500, greedy, fresh server each time. Raw records, including the variants that lost, are in [`results/nemochonk-ab.jsonl`](../results/nemochonk-ab.jsonl). The stock control depends on the page cache: 27.0 tok/s partly cold, 32.6 fully warm. The table uses the warm one.

## How it works

- **Early routing.** NemoChonk's router reads the hyper-connection streams before attention, so the selection does not depend on attention. The graph selects first, copies the IDs to the host and continues with attention and the shared expert. Missing experts are uploaded meanwhile, and the routed experts wait for them on an event.
- **Host pool.** `LLAMA_MOE_CACHE_HOST_MIB` reserves pinned memory (`cudaMallocHost`) and fills it with 8 `O_DIRECT` readers. The open NVIDIA kernel module cannot pin the read-only file mapping in place. The pool cannot hold all 31.95 GiB, so the rest is read on demand and replaced by LRU.
- **Prefetch.** The next MoE layer's router also runs on the current streams. This is only a guess: 71.5% of the real top 10 are in the guessed top 10 and 90% in the top 24. Two guessed experts per layer are uploaded early (`LLAMA_MOE_CACHE_PREFETCH`), and up to 24 are read from disk early (`LLAMA_MOE_CACHE_GUESS`). The real router still decides, so a wrong guess costs bandwidth and never changes the output.
- **Kernels.** The stock IQ3 kernel gave one warp in four work for 768-column experts. The new one gives each warp a row. The argsort counts, for each router score, how many come before it.

## Exactness

- The two kernels match the stock ones byte for byte on [synthetic projections and sorts](../bench/nemochonk_kernels.cpp). Equal scores may sort in a different order.
- All async builds produce the same greedy text. It differs from stock greedy text, because moving nodes changes which operations upstream fuses. With `GGML_CUDA_DISABLE_FUSION=1` the stock and async graphs gave the same text.

## What did not help

- `--load-mode auto` pinned nothing. Computing 30% of the misses on the CPU dropped `code` to 21.3 tok/s.
- Evicting pool copies of experts that VRAM also holds: 32 tok/s. They have to be read from disk again as soon as VRAM drops them. The simulation that favored it had a bug.
- Hits first, then misses, as two passes: 52.5 against 52.1 tok/s.
- Three or four prefetched experts per layer: the same speed as two, with more traffic.
- Keeping the whole first MoE layer in the pool: 62.3 against 62.6 tok/s.
