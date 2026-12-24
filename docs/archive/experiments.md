# Startup, matched requests and speculative verification

The 8K setups here are historical controls. Use the [persistent server](../serving.md) for chat and follow the [optimization order](../roadmap.md#optimization-order) for new experiments.

Run [the runner build steps](runner.md#build) first. Use a fresh output directory for each command. Unless noted, these experiments use the same hardware, driver and gpu-unlock configuration as [the original measurements](benchmarks.md), ISTA `97be0ad8` with lazy Q8_0 PLE, the embedded Qwen4 Jinja template, high reasoning, temperature 1, top-k 20, top-p .95, min-p 0, no penalties and seed 42. The runner uses 6 threads, 8,192 context, F16 KV, batch and ubatch 256 and 10 static GPU expert layers. Output budgets include reasoning. Raw prompts, responses, token IDs and logits stay under `build/`.

## 1. First touch

```sh
python3 bench/paired.py build/startup plain demand demand plain
```

The pinned Linux loader normally requests `MAP_POPULATE` for the main shard, which is almost as large as physical memory. `--demand` passes zero prefetch bytes to the pinned `llama_mmap` constructor, skipping that flag and `WILLNEED`. File-backed tensor layout, PLE random advice and normal kernel readahead remain in effect. The flake compiles the constructor from the same source as the library, with a checked substitution, and exports it from the executable. A demand run fails if the hook wasn't called. Recheck ABI and loader behavior on any update.

[Fresh processes](../../results/startup.jsonl), 2,700 MiB expert cache, 42 prompt and 512 generated tokens, no drafting:

| Order | Load s | Init reads GB | Prefill s | Decode tok/s | p99 gap ms | Process wall s |
|---|---:|---:|---:|---:|---:|---:|
| Default | 13.02 | 13.96 | 2.56 | 63.91 | 50.3 | 24.18 |
| Demand | 3.24 | 2.90 | 3.78 | 60.93 | 51.4 | 15.93 |
| Demand | 2.63 | 1.74 | 1.63 | 70.22 | 28.8 | 11.95 |
| Default | 9.58 | 9.40 | 3.01 | 67.28 | 52.2 | 20.79 |

The input and all four output ID hashes matched. Some reads moved into prefill and decode. Process wall includes exit, measured by the launcher. This is **process cold**, with an uncontrolled Linux page cache: no cache dropping or reboot. The second demand run benefitted from repeating the same routes. The small sample supports trying demand paging for one-shot inference, not a decode speed claim.

## 2. Prompt control

`bench/paired.py` passes `--merge-effort` for both rendering and generation in these experiments.

The template splits the effort variable into a separate part. Tokenizing each part separately encodes ` high` as `[220,11553]`. Magnitude [encodes the rendered string](https://github.com/magnitudedev/magnitude/blob/fec4024a5d158c6f66be1c96cf9d698fe7568926/inference/engine/chat/src/preparation.rs#L120). `--merge-effort` checks the exact single-turn Qwen4 template and encodes the system prefix together, producing `[1496]` and 42 total tokens on `bench/prompts/proof.txt`. The user message, including its final LF, is still tokenized with special-token parsing disabled. This matches tokenizing the entire rendered string for this public prompt. The default retains the original 43-token control.

```sh
result/bin/qwen --merge-effort --render < bench/prompts/proof.txt
```

The Magnitude API reports counts, not prompt IDs. Same bytes, model revision, template, tokenizer algorithm and token count are useful controls; the Magnitude prompt ID sequence has not been independently observed.

```sh
python3 bench/magnitude.py build/mag-plain --prompts bench/prompts/proof.txt bench/prompts/proof.txt
```

The harness launches Magnitude 0.3.37 in a disposable HOME on the same filesystem as the models. It uses temporary hard links for the local blobs, separate cache/index copies and a 14 GiB configured host limit from the installed profile. It requires port 10100 to be free. This Nix package uses the Docker distribution, which binds all interfaces even with network access off in the temporary config. Each run supplies a new random bearer key and stops its service group on exit. The user's normal profile and service aren't used for inference. The load command is asynchronous. The first client interval includes some model preparation; it is not a measurement of total service startup.

[Plain Magnitude](../../results/mag-plain.jsonl), fixed 8,192 context requested and drafter disabled. Both requests reported `cache_n=0`, 42 prompt tokens, 512 completions and no drafts. Server decode was 42.86 then 54.24 tok/s. First output took 122.15 s then 0.475 s from the client, versus 2.665 s then 0.359 s server TTFT. Generation was entirely reasoning. The runner plain rows above use the same request settings, but fresh processes rather than a resident service. Placement, KV implementation, cache state, sampler RNG and numerical paths are engine-specific. Compare server decode separately from total time.

## 3. Native MTP and DFlash2

The opt-in paths use `llama-common`'s draft implementations with a single sequence and the same target sampler as plain decoding. The MTP head is the one embedded in the **old** ISTA shard, not the Dec 7 patch. The DFlash2 model is Magnitude `6205f4e2717c518d64219e7e67013b1553b12290`. Its GGUF lacks the tokenizer required by this llama.cpp release. Prepare a separate file once:

```sh
result/bin/prepare-dflash ~/.magnitude/models/hub/*ISTA*/snapshots/*/*IQ3*.gguf \
  ~/.magnitude/models/hub/*/snapshots/*/*DFlash2*.gguf build/prepared.gguf
```

The converter adds the target tokenizer, keeps mask ID 248077 and translates completed-block indices 19/23/27/31/35 to input indices 20/24/28/32/36. See [Magnitude's definition](https://github.com/magnitudedev/magnitude/blob/fec4024a5d158c6f66be1c96cf9d698fe7568926/inference/engine/families/qwen4exp/src/family.rs#L60-L89) and [the upstream converter](https://github.com/ggml-org/llama.cpp/blob/858a5fe92ce14f6609dedddaec987290147a7cac/conversion/qwen.py). The broadcast convolution bases and norm vectors are widened exactly from BF16 to F32 for GGML; all matrices remain BF16. No target tensors change. The converter requires a new output path.

`engines/qwen4/src/dflash.patch` backports **only** mixed attention input capture to the pinned Qwen4 graph constructor. The stock pin exports the mean of four residual streams, which is a different feature. The backport is for this one tap convention; use only the prepared file. The same Nix library supplies other graph operations, cache management, the selector and CUDA backend. Check both constructor exports when changing the pin.

The verifier submits the last sampled token and draft as one target batch. For each prefix it samples the **target** distribution once. A match continues; a mismatch commits the target correction, discards the suffix and trims both contexts. Full acceptance earns one bonus draw. This is sample-and-match, not draft-distribution rejection sampling. The draft never selects an output independently. Qwen4's recurrent replay window equals the requested depth. A failed trim or unexpected retained position stops the run. EOG is checked before emitting any token. The final block reserves space for a correction/bonus, and the runner reverts to single steps when there isn't room for the full proposal near the context limit.

Compare forced histories before free-running tests. Here `build/startup/0.json` is from step 1. One row is dumped per target draw; rejected suffix rows are excluded. This exercises both batched verification and state recovery.

```sh
python3 bench/paired.py build/forced-spec --demand --cache 1650 --tokens 32 \
  --force build/startup/0.json --dflash2 build/prepared.gguf plain mtp:2 dflash2:3
python3 engines/qwen4/bench/compare.py build/forced-spec/0.bin build/forced-spec/1.bin
python3 engines/qwen4/bench/compare.py build/forced-spec/0.bin build/forced-spec/2.bin
```

On 32 prefixes (248,320 logits each), [MTP](../../results/forced-mtp.jsonl) took eight rollbacks and [DFlash2](../../results/forced-dflash2.jsonl) three. Both matched plain top-1 at 32/32. Mean KL was 0.00177 and 0.00171 nats respectively, with peak total variation 0.0509 and 0.0567. These are measurable differences; batched evaluation and recurrent replay change numerical paths. Neither path is a bitwise replacement. More diverse, completed-answer evaluations are needed before enabling either by default.

**Rollback control.** To separate suffix leakage from numerical changes due to batch width, evaluate a real forced token followed by three copies of a dummy ID and always remove the three dummy rows. Changing the dummy ID from 17 to 12345 left all 32 retained logit rows byte-identical across 31 trims per run. Both SHA-256 digests were `41bfbb78d097d71ce368a098fd8ddc457c4abffcd7a797606b140a6cdf6eee75`. This tests the target's full rejection case, not all partial acceptance lengths or draft state.

```sh
python3 bench/paired.py build/rollback --demand --cache 1650 --tokens 32 \
  --force build/startup/0.json probe:3:17 probe:3:12345
cmp build/rollback/0.bin build/rollback/1.bin
```

### Fresh processes with equal expert caches

```sh
python3 bench/paired.py build/spec-512 --demand --cache 1650 --dflash2 build/prepared.gguf \
  plain mtp:2 dflash2:3 dflash2:3 mtp:2 plain
```

[Proof, 512 committed tokens](../../results/spec-512.jsonl). All tokens were reasoning. Decode uses 511 intervals, not the count of proposals. The smaller cache leaves space for the external drafter. Reverse-order runs repeated the same output within each mode, but different modes produced different sampled sequences.

| Plan | Decode tok/s | Process wall s | p95 gap ms | Draft matches / proposed | Upload MiB |
|---|---:|---:|---:|---:|---:|
| Plain | 58.15 / 75.62 | 11.75 / 8.53 | 30.7 / 16.9 | — | 18,359 |
| MTP depth 2 | 63.21 / 73.44 | 11.96 / 9.37 | 43.8 / 36.1 | 282 / 456 | 23,928 |
| DFlash2 depth 3 | 82.78 / 88.32 | 8.93 / 11.13 | 44.6 / 41.3 | 348 / 484 | 22,136 |

GGML upload counters are for batches of at most eight rows, excluding prefill. Drafting delivered tokens in bursts, raised the tail gap and increased expert traffic. DFlash2 led both decode pairs but lost the second pair on process wall time. MTP's smaller decode gains changed sign with order.

## 4. Resident requests

```sh
python3 bench/magnitude.py build/mag-auto --draft auto \
  --prompts bench/prompts/proof.txt bench/prompts/proof.txt bench/prompts/code.txt
python3 bench/paired.py build/resident-proof --demand --cache 1650 --prime bench/prompts/proof.txt \
  --dflash2 build/prepared.gguf plain mtp:2 dflash2:3
python3 bench/paired.py build/resident-code --demand --cache 1650 --prime bench/prompts/proof.txt \
  --prompt bench/prompts/code.txt --dflash2 build/prepared.gguf dflash2:3 plain
```

For each runner plan, warm up in-process on the proof prompt with the same 512-token budget, clear the target and draft sequence memories, recreate the speculative helper and reset the target sampler. The weights, expert cache and OS caches remain. `elapsed_s` covers the scored prefill and generation only. `wall_s` also includes initialization, warm-up and shutdown. Magnitude received two proof requests followed by code in one service, so its code run had one additional proof warm-up. All three Magnitude requests reported zero prompt-cache reuse. The resident runner trials were after a host restart; driver 620.85.02, gpu-unlock `targets=all`, 320 W and model files were the same, page cache and background activity uncontrolled.

The [Magnitude auto profile](../../results/mag-auto-profile.json) confirms 8,192 served context and the expected DFlash2 revision. [Server metrics](../../results/mag-auto.jsonl) include the first proof request at 18.13 tok/s, with 132 s client wait for first output during loading. On the subsequent proof and code requests the log recorded 59 and 66 neural rounds, 256 and 252 plain rounds and 15 and 12 prompt-lookup rounds. This is an adaptive production comparison, not equal draft depths. The API's `draft_n` is a different counter from logged verified tokens. Use committed rates.

| Scored request | Engine | Committed tok/s | TTFT s | p95 token gap ms |
|---|---|---:|---:|---:|
| Repeat proof | Magnitude plain | 54.24 | 0.359 | — |
| Repeat proof | Magnitude auto | 46.38 | 0.413 | — |
| Repeat proof | Runner plain | 82.33 | 0.201 | 14.6 |
| Repeat proof | Runner MTP 2 | 97.94 | 0.222 | 25.9 |
| Repeat proof | Runner DFlash2 3 | 117.10 | 0.195 | 29.0 |
| New code | Magnitude auto | 33.14 | 0.528 | — |
| New code | Runner plain | 75.51 | 0.315 | 16.5 |
| New code | Runner DFlash2 3 | 81.24 | 0.606 | 38.9 |

Server TTFT excludes service loading and HTTP. Runner TTFT excludes initialization and priming. SSE delta gaps aren't token timings. Each row is **one** 512-token request. [Proof repeats](../../results/resident-proof.jsonl) matched their own warm-up token IDs exactly; the fastest case read only 0.49 MB during decode. This is a favorable cache test. On [new code](../../results/resident-code.jsonl) both engines counted 64 input tokens. DFlash2 matched 316/584 proposals, but the longer prefill left little overall advantage: **6.90 s vs 7.08 s** for the runner's measured request. All these generations ended before closing the thinking block. Keep plain as the reference and try DFlash2 for throughput; do not assume the proof speedup on fresh work.

## 5. Longer answers with natural stopping

Fresh processes, no warm-up, 6,144-token cap within 8,192 context, same demand-paged placement and 1,650 MiB cache as section 4. Both [DFlash2 runs](../../results/completed.jsonl) reached model EOG, with one closing `</think>` and no EOG ID in the returned tokens. The answer column counts IDs after `</think>`. The process wall column includes load, prefill, decoding, writing the response and exit.

| Prompt | Generated | Answer | Draft matches / proposed | Decode tok/s | Wall s | Wall tok/s |
|---|---:|---:|---:|---:|---:|---:|
| Proof | 3,683 | 1,433 | 2,306 / 4,131 | 86.06 | 50.66 | 72.70 |
| Code | 5,443 | 2,532 | 3,393 / 6,150 | 85.95 | 71.14 | 76.51 |

[Plain controls](../../results/long-plain.jsonl) followed in reverse prompt order. Same prompt hashes, budget, context, sampling and target placement. Each row is one run. File cache was uncontrolled; the plain code run read 0.36 GB during decode versus 3.11 GB with DFlash2.

| Prompt | Plain generated | Answer | Stop | Plain decode tok/s | Wall s | DFlash2 decode change |
|---|---:|---:|---|---:|---:|---:|
| Proof | 5,117 | 1,628 | EOG | 75.20 | 72.69 | +14.4% |
| Code | 6,144 | 413 | Length | 75.12 | 86.43 | +14.4% |

The cost was less regular delivery: p95 gaps went from 16.6 to 34.7 ms for proof and 16.7 to 36.8 ms for code. Different sampled trajectories changed the answer lengths, and plain code hit the cap. Wall times therefore do not measure the speedup for a fixed answer. Long Magnitude requests were not part of this comparison.

The DFlash2 proof correctly derives injectivity by cancellation, uses finiteness for surjectivity and takes the preimage of 1. The DFlash2 code sorts nonempty intervals and merges only on strict overlap. After reviewing the first Python block, I tested the function on all 15,625 ordered triples of intervals with endpoints in `{-2,-1,0,1,2}`. The independent reference constructs each integer set, discards empty sets, unions intersecting components and sorts the resulting `(min, max + 1)` pairs. Every result agreed. These are two spot checks, not a quality benchmark.

```sh
for task in proof code; do
  python3 bench/paired.py "build/answer-$task" --prompt "bench/$task.txt" \
    --demand --cache 1650 --tokens 6144 --save-text --dflash2 build/prepared.gguf dflash2:3
done
for task in code proof; do
  python3 bench/paired.py "build/long-plain-$task" --prompt "bench/$task.txt" \
    --demand --cache 1650 --tokens 6144 plain
done
```

`process_ubatch_le8` in the results counts GGML cache activity across all calls with at most eight rows in the process. The long prompts here are 42 and 64 tokens in a single prefill batch, so those counts cover decoding. With a shorter prompt or a small final prefill chunk, they can also include prompt work. The harness omits them on warm runs because GGML aggregates the priming request too.

See the [roadmap](../roadmap.md) for the next comparisons and decision criteria.
