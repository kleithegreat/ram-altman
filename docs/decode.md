# Single-agent decode measurements

Use [`--decode`](serving.md#single-agent-decode) when most of the wait is generation. At nearly identical projected VRAM it raised warm throughput **17.6%** on the short prompts. With a 50K repository it saved about a second on a coding request but cost nearly eight seconds on the first prefill. For one import and a short coding session, prefer `--agent` alone.

## Short prompts

[12 hardware sessions](../results/serve-decode.jsonl), 20 December 2026. i5-11400, RTX 3080 10 GB, 16 GB RAM, NixOS. ISTA IQ3_XXS `97be0ad8caca2bdc547333da095d8551bc8019c2`, Q8_0 PLE `537fac73…`, embedded Jinja `32f281fe…`, server `b12977-1579b02`. One persistent 65,536-position F16 slot, batch/ubatch 256, four checkpoints, minimum step 8,192. High reasoning, temperature 1, top-k 20, top-p .95, min-p 0, no speculation. Demand paging, direct uploads, adaptive readahead, default 32/32 routing. Serial runs, fresh processes, no deliberate OS page-cache reset or priming. All plans saw 9,276 MiB free on the GPU.

Each process served code (seed 42), SQL (223), prose (101) and the same code again. Native `/completion` received rendered IDs with `cache_prompt=false`. The expert cache persisted. All **48** requests reached the 768-token cap. Prompt and generated IDs matched by task across all placements, including both code requests. These are reasoning prefixes, not completed answers or a quality evaluation.

Warm rates pool SQL, prose and repeated code across two processes per placement: `1000 × sum(predicted_n − 1) / sum(predicted_ms)`. The first token comes from prefill. Wall time is the mean sum of those three HTTP requests, including prompt evaluation. Uploads are the shutdown counter for expert-cache fills over the **whole process**, including warm-up and first code, not total PCIe traffic.

| Pair (baseline → dynamic only) | Static layers | Cache MiB | Projected MiB | Warm tok/s | Wall s | Upload GiB |
|---|---:|---:|---:|---:|---:|---:|
| Default → `--decode` | 10 → 0 | 1,449 → 4,605 | 8,344 → 8,345 | **70.40 → 82.79** | 34.15 → 29.19 | 153.0 → 64.5 |
| Same, `--fit-target 1700` | 6 → 0 | 1,909 → 3,801 | 7,539 → 7,539 | 69.83 → 80.21 | 35.42 → 29.93 | 144.5 → 89.5 |
| Manual 4,400 MiB expert budget | 10 → 0 | 1,244 → 4,400 | 8,134 → 8,138 | 66.62 → 84.16 | 36.10 → 28.75 | 179.2 → 69.8 |

At the default reserve the first code request ran at 69.4 and 70.3 tok/s versus 73.8 and 82.6 with `--decode`. The warm requests averaged 672 versus 717 MB of process reads per session. The maximum sampled process swap after a warm turn rose from 499 to 744 MiB. `MemAvailable` at readiness was 13,174–13,493 MiB. The drop in GPU uploads need not imply fewer storage reads. The [memory guard](serving.md#single-agent-decode) is conservative; the 1,700 MiB GPU reserve test did not constrain host RAM. A 10 GiB `MemoryMax` scope and a 2,300 MiB GPU reserve each triggered the expected fallback in separate `--plan` checks.

## Repository and tool calls

[Six seven-turn sessions](../results/agent-decode.jsonl) used the [50K repository workload](agent.md#short-turns-and-sustained-code), same model and sampling, `--agent` (1,024 batch/ubatch, eight checkpoints, zero minimum step). The first four compare six static layers + 1,908 MiB with zero + 3,800 MiB at 8,324 MiB projected. Seed 42 ran static first, then seed 43 ran dynamic first. Final coding turns reused 50,464 or 50,488 positions and evaluated another 275.

| Metric | Six static | Dynamic only |
|---|---:|---:|
| Mean first prefill, 49,957 positions | 53.43 s | 61.24 s |
| Pooled coding decode | 67.16 tok/s | **71.50 tok/s** |
| Mean coding request | 18.45 s | 17.39 s |
| Coding p95 output-event gaps, seeds 42 / 43 | 27.4 / 28.0 ms | 26.1 / 26.7 ms |
| Coding process reads, seeds 42 / 43 | 74 / 72 MB | 429 / 262 MB |
| Mean sum of seven request times | **75.04 s** | 82.99 s |

The last two runs repeated seed 43 with the automatic profiles. `--agent --decode` selected zero + 3,820 MiB and reached 71.19 tok/s; `--agent` selected six + 1,928 MiB and reached 67.30. The seven requests took 77.95 versus 74.84 s. The stream gaps are client observations; only server decode timings enter throughput.

All 42 responses stopped naturally. Within each seed we matched request hashes, reconstructed prompt IDs, generated counts and reasoning-plus-answer text, not logits or generated IDs. Seed 42 generated 1,362 tokens on the coding turn and passed 9/11 sandbox cases after fence extraction. Seed 43 generated 1,031 and passed 11/11. Both used fences against instructions.

### When answers differ

A separate fresh Chat Completions request with the `read_file` tool available, `[repo_session.user(repo_session.CODE)]` and seed 42 took different paths. The default 10 + 1,449 and dynamic 0 + 4,605 runs stopped naturally after 3,598 and 1,642 tokens. The first returned malformed Python (0/11); the second passed 11/11. This single divergence establishes neither a speedup nor a quality advantage. Also excluded: a manual pilot with ten static layers and just 644 MiB of cache diverged on all three short tasks.

In diagnostic reruns (`-lv 5`, `LLAMA_MOE_CACHE_TRACE`), chat split the 433 positions into **160 + 17 + 252 + 4**. The 17-position batch used the cache lookup path in 19 layers with ten static versus 33 with zero. The pinned cache requires enough compatible slots for up to `min(17 × 8, 256)` experts per layer. The first generated ID already differed. Replaying the rendered IDs through `/completion` without the user-message checkpoint instead split **177 + 252 + 4** and matched the first 64 sampled and 64 greedy IDs across placements. With [experimental 16/8 thresholds](agent.md#short-turns-and-sustained-code), the original chat split gave identical 96-token capped response text and all 95 logged decode IDs. This isolates a sensitive batch boundary; it does not prove general equivalence.

### Tool prompt probe

To reproduce the divergence, pin the two observed placements. Run after building `build/server`, with the GPU and port 18087 free. First [check both plans](roadmap.md#resume-here). Wait for sufficient headroom if `--decode` falls back or the projected budgets cannot fit the pinned caches below. Each diagnostic starts a fresh server. The [launcher](../tools/serve) takes `--n-cpu-moe` as the **host-backed** layer count, so 30 means ten static GPU layers. Manual placement replaces `--decode` here.

```bash
python3 -B - <<'PY'
import json, os, re, tempfile
from pathlib import Path
from types import SimpleNamespace
from bench.serve_agent import TOOL, repo_session, server
from tools.prime_slots import call

out = Path(tempfile.mkdtemp(prefix="split-", dir="build"))
print(out)
body = dict(model="qwen4", messages=[repo_session.user(repo_session.CODE)],
            tools=[TOOL], seed=42, max_tokens=96, reasoning_effort="high",
            temperature=1, top_p=.95, top_k=20, min_p=0, stream=False)
for offload, lookup in [(32, 32), (16, 8)]:
    os.environ.update(GGML_OP_OFFLOAD_MIN_BATCH=str(offload), RAM_CACHE_MAX_BATCH=str(lookup))
    for host, cache in [(30, 1449), (40, 4605)]:
        path = out / f"{offload}-{lookup}-host{host}"
        args = SimpleNamespace(out=path, server="build/server/bin/ram-server", port=18087,
                               options=["--n-cpu-moe", str(host), "--moe-cache-mib", str(cache), "-lv", "5"])
        with server(args):
            reply = call("http://127.0.0.1:18087", "/v1/chat/completions", body)
            (path / "response.json").write_text(json.dumps(reply))
        log = (path / "server.log").read_text()
        starts = re.findall(r"cached n_tokens = (\d+),", log)
        ids = re.findall(r"slot decode token, id=(\d+)", log)
        print(path.name, reply["usage"], starts[:4], ids[:1])
PY
```

The original debug logs show 433 prompt tokens, starts `0, 160, 177, 429` and first IDs **1596 vs 9764** at 32/32, **9764 vs 9764** at 16/8. Compare the full logged sequences and `choices` in the saved responses as well. For per-layer traces set `os.environ["LLAMA_MOE_CACHE_TRACE"] = str((path / "routes.bin").resolve())` before `with server(args)`. Keep verbose logs and traces out of timed runs.

### Prefill width sweep

[`prefill_sweep.py`](../bench/prefill_sweep.py) starts one fresh server per pinned placement and sends the original tool prompt first, then synthetic variants with a different user-message tail. It requests one sample per chat, seed 42, no prompt reuse; expert cache and OS pages persist. The [probe](../bench/http_probe.cpp) records input IDs and positions from `llama_process`, the backend and weight source of each submitted MoE down projection, and the full 248,320 FP32 logits **before** `common_sampler_sample`. Use only on these local fixtures: raw logs include token IDs. The probe targets the pinned ABI and is separate from the serving binary.

```bash
nix build .#probe --builders '' -o build/probe
out=$(mktemp -d build/widths-XXXXXX)
python3 -B bench/prefill_sweep.py "$out/32-32"
python3 -B bench/prefill_sweep.py "$out/16-8" --offload 16 --lookup 8
python3 -B bench/prefill_sweep.py "$out/5-32" --offload 5
# Offline: repeat for each output directory.
python3 -B bench/prefill_sweep.py --audit "$out/32-32"
```

The audit requires the exact rendered prompt and **160 + width + 252 + 4** positions in both runs. The two bulk batches schedule GPU projections for layers 0–38; the final four positions use lookup on all host-backed layers and ordinary GPU projections on the static suffix. In each middle batch's route string, character `i` is layer `i`: `L` = GPU cache bank, `G` = other GPU projection (including bulk copies), `C` = CPU. These are scheduled nodes, not hits or kernel counts. In batches without output positions the final FFN has no output rows; layer 39 still appears in the graph (`C` on dynamic-only, `G` on static). Logit equality is byte-for-byte; `max_abs` is the largest absolute logit difference across the vocabulary. Compare placements **within** a width, never two different prompts as if they were the same history.

**Results, 20 December.** [96 paired comparisons](../results/prefill-widths.jsonl), same hardware, revision, PLE, template, context and sampling as [the short runs](#short-prompts). Ten static + 1,449 MiB vs zero + 4,605 MiB. The original four 96-token chat probes also reproduced the split and first IDs above. The 16/8 pair matched all 95 logged decode IDs and response choices. The one-token sweep reveals differences that this control missed:

| CUDA minimum / lookup maximum | Widths with unequal logits | Unequal first IDs | Original width 17: max absolute difference |
|---|---|---:|---:|
| 32 / 32 | 6–31 | 12/32 | 1.827 |
| 16 / 8 | 6–15 | 4/32 | 0 |
| **5 / 32** | **none** | **0/32** | **0** |

At width 6 the smaller cache first lost lookup eligibility on layers 1, 2, 12, 13 and 26. Those projections ran on CPU; the larger cache still ran them on GPU. The largest logit difference was 3.256. At width 17 both placements had CPU projections but on different layers. Lowering the CUDA threshold to 5 covered the entire observed gap without disabling lookups. All 32 matched across placements despite different lookup counts. This locates the first sensitive **width**, not a first differing intermediate tensor.

The candidate does **not** preserve the old dynamic-only logits at widths 13–31. At 17, both 5/32 rows match both 16/8 rows; the 32/32 dynamic-only sample also happens to be 9764, but its logits differ. The top logit was for token 760 in all six runs, so a first-token greedy check would miss the issue. The threshold affects other eligible operations too. These results apply to the tested prompts, checkpoints and cache sizes, not all plans or seeds. Raw directories: `build/sweep-{32-32,16-8,5-32}` in file order.

### Early offload control

**Use 5/32 experimentally for small chat prefills, not as a sustained decode optimization.** Changing `GGML_OP_OFFLOAD_MIN_BATCH` to 5 with the stock lookup limit reduced latency where the smaller cache would have forced CPU work. It also changed some first-token distributions (see above). Keep the default for reference comparisons.

**[Eight uninstrumented chat sessions](../results/prefill-latency.jsonl)** repeated the sweep, running ten static then dynamic-only at each threshold in order 32, 5, 5, 32. All 256 rendered ID arrays and returned `choices` matched their respective diagnostic runs. Each process served the original 433-position request first, then the other 31 widths without KV reuse. No OS cache reset. Mean server prompt evaluation in ms for the warm variants:

| Middle width | Ten static: 32 → 5 | Dynamic only: 32 → 5 |
|---|---:|---:|
| 1–5 | 841 → 816 | 896 → 924 |
| 6–12 | 852 → 818 | 875 → 887 |
| 13–31 except 17 | **968 → 899** | **918 → 870** |
| All warm, including 32 | 920 → 868 | 902 → 882 |

At widths 13–31 both placements had CPU fallback at 32/32. Both improved in both orders: the per-process means were 975, 898, 899, 961 ms with ten static and 908, 871, 869, 927 ms with zero. Mean HTTP wall time for that subset was 970 → 900 and 919 → 872 ms respectively. Reads varied (1.29 → 0.66 and 1.37 → 2.60 MB/request); the first static control also swapped. The first request ranged from 1.26 to 3.22 s. These are one-token requests with a synthetic tail, not decode rates or complete answers.

**[Four matched-ID sessions](../results/serve-early.jsonl)** (zero static, 4,605 MiB, same short setup as above). All 16 capped requests matched IDs by task. **[Four 50K sessions](../results/agent-early.jsonl)** used `--agent`, zero static, 3,800 MiB. Within each seed the seven requests, rendered IDs, cached and generated counts and reasoning-plus-answer text matched. All 28 replies stopped naturally. Seed 43 passed 11/11 sandbox cases; seed 42 passed 9/11 in both arms, all after fence extraction. The six live API checks also passed with automatic `--decode` at 5/32 (0 + 4,700 MiB).

| Metric | 32/32 | 5/32 |
|---|---:|---:|
| Warm pooled committed tok/s | 84.62 | 83.77 |
| Warm HTTP sum / prompt evaluation sum, s per process | 28.35 / 1.15 | 28.79 / 1.31 |
| Warm reads MB / major faults per process | 282 / 3,854 | 489 / 1,083 |
| Max sampled warm swap MiB / whole-process fills GiB | 568 / 64.48 | 474 / 64.48 |
| 50K first prefill / seven requests, mean s | 58.07 / 79.64 | 58.36 / 79.81 |
| Coding pooled committed tok/s / mean request s | 72.15 / 17.21 | 72.33 / 17.19 |
| Coding first output / first visible content ms, seeds 43; 42 | 631 / 1,819; 639 / 2,400 | 673 / 1,868; 645 / 2,419 |
| Coding p95 / p99 event gaps ms, seeds 43; 42 | 26.2 / 30.6; 26.2 / 30.9 | 26.5 / 30.6; 26.1 / 30.4 |
| Coding reads MB / major faults, seeds 43; 42 | 243 / 712; 317 / 1,174 | 281 / 957; 298 / 991 |
| 50K max sampled swap MiB / mean process fills GiB | 976 / 47.66 | 1,055 / 47.66 |

The 33-position follow-up changed in opposite directions by seed (469 → 434 and 587 → 633 ms to first output). Neither suite establishes an end-to-end speedup. Only the sweep tests placement consistency across all 32 widths. The timing suites used the same model, PLE, template, sampling, paging and cache policies as the corresponding placement tests, with 9,371 MiB free at planning. Raw sessions are `build/{latency,early,early-repo}-{0..3}`.

To compare 32/32 and 5/32 without instrumentation, keep all 40 layers host-backed and pin the cache separately for the short and 50K profiles. Use the [same prerequisites and sandbox grading](#reproduce) as the placement comparison. In Bash:

```bash
out=$(mktemp -d build/early-XXXXXX)
export RAM_CACHE_MAX_BATCH=32
off=(32 5 5 32)
for i in 0 1 2 3; do
    python3 -B bench/prefill_sweep.py --timing --offload "${off[i]}" "$out/latency-$i"
done
# Add --audit to the preceding command to recheck saved sessions offline.
for i in 0 1 2 3; do
    GGML_OP_OFFLOAD_MIN_BATCH=${off[i]} python3 -B bench/serve_decode.py \
        "$out/early-$i" --n-cpu-moe 40 --moe-cache-mib 4605
done
python3 -B bench/decode_report.py "$out"/early-{0..3}
off=(5 32 32 5)
seed=(43 43 42 42)
for i in 0 1 2 3; do
    GGML_OP_OFFLOAD_MIN_BATCH=${off[i]} python3 -B bench/serve_agent.py \
        --repo-code --seed "${seed[i]}" "$out/early-repo-$i" --agent --n-cpu-moe 40 --moe-cache-mib 3800
done
# Start a matching server on port 18080 after timing.
python3 -B bench/agent_report.py --detailed --token-root http://127.0.0.1:18080 "$out"/early-repo-{0..3}
```

### Server profiling

For host timing without dumping logits, preload the same probe in a separate dynamic-only diagnostic. `decode_report.py` checks sampled IDs against the response and requires 40 eight-ID readbacks per timed step. It sums the warm SQL, prose and repeated-code steps, excluding the first sample of each. Keep the preload local to this command.

```bash
LD_PRELOAD="$PWD/build/probe/lib/probe.so" python3 -B bench/serve_decode.py \
    "$out/profile" --n-cpu-moe 40 --moe-cache-mib 4605
python3 -B bench/decode_report.py "$out/profile"
```

`read_ns` measures 32-byte I32 get calls; `read_sync_ns` measures the next explicit backend sync. `other_sync_ns` includes scheduler waits **before** the copy callback, which can already have drained earlier GPU work. `fill_ns` and `map_ns` time the cache-bank and slot-map set calls. These host intervals inside `llama_process` can include paging and device waits; they do not measure GPU execution time or potential savings. `sampling_ns` times the common sampler after synchronizing, outside `llama_process`. The probe adds overhead; never use these runs to rank throughput.

[One instrumented session](../results/serve-profile.jsonl) (`build/profile-decode1`, 32/32, zero static + 4,605 MiB, same setup as the short runs). Across 2,301 warm decode steps the mean server interval was 12.20 ms. Other backend sync calls accounted for **8.05 ms**, cache fills 1.83 ms (20.30 MiB), CPU sampling 0.291 ms, 40 router get calls 0.220 ms, their following sync calls 0.015 ms and slot-map uploads 0.066 ms per step. The scheduler's `ggml_backend_sched_copy_input` waits on the split backend before invoking the weight callback. Counting only the sync inside `llama_moe_cache::impl::copy` misses that wait. Profile device activity across the scheduler boundary before trying to remove waits required for buffer reuse.

## Local evidence

The [short](../results/serve-decode.jsonl) and [repository](../results/agent-decode.jsonl) summaries are tracked. Raw responses, IDs, logs and traces are local to the measurement host under ignored `build/`. If present, audit them **without starting a server**:

```bash
python3 -B bench/decode_report.py build/decode-{high,final,low}-{0..3} | cmp - results/serve-decode.jsonl
python3 -B bench/agent_report.py --detailed build/one-repo-{0..5} > build/rechecked-repo.jsonl
```

The second command checks the six sessions but omits prompt reconstruction; use `--token-root` below to recover those extra fields. The raw diagnostic directories are `build/decode-chat-{0,1}` (natural stops), `build/decode-split-{0,1}-{0,1}` (32/32 then 16/8; ordinary then dynamic) and `build/decode-probe-{0..3}` (route traces and native replays). `build/one-routes.bin` is an earlier exploratory code/SQL trace with different settings. Use [fresh runs](#reproduce) if local artifacts are missing.

## Reproduce

From the repo root in Bash with the GPU idle, use new output directories. The manual controls preceded the launcher change. `--plan` can select different budgets on a busy desktop. The repository fixture needs commit `e792e7afcebee4a20c6cd62ef9adcb22706ad144` locally.

```bash
mkdir -p build
nix build .#server -o build/server
out=$(mktemp -d build/paired-XXXXXX)
run() { python3 -B bench/serve_decode.py "$out/decode-$1" "${@:2}"; }
for i in 0 1 2 3; do
    if (( i == 0 || i == 3 )); then
        run high-$i --n-cpu-moe 30 --moe-cache-mib 1244
    else
        run high-$i --n-cpu-moe 40 --moe-cache-mib 4400
    fi
done
run final-0 --decode
run final-1
run final-2
run final-3 --decode
run low-0 --fit-target 1700
run low-1 --decode --fit-target 1700
run low-2 --decode --fit-target 1700
run low-3 --fit-target 1700
python3 -B bench/decode_report.py "$out"/decode-{high,final,low}-{0..3}
```

The [reporter](../bench/decode_report.py) checks raw request/response counts, template, sampling, server timings, release records and exact ID arrays before printing anything. A mismatch invalidates the matched comparison. Keep raw files in ignored `build/`.

```bash
out=$(mktemp -d build/repository-XXXXXX)
repo() { python3 -B bench/serve_agent.py --repo-code --seed "$2" "$out/one-repo-$1" --agent "${@:3}"; }
repo 0 42 --n-cpu-moe 34 --moe-cache-mib 1908
repo 1 42 --n-cpu-moe 40 --moe-cache-mib 3800
repo 2 43 --n-cpu-moe 40 --moe-cache-mib 3800
repo 3 43 --n-cpu-moe 34 --moe-cache-mib 1908
repo 4 43 --decode
repo 5 43
# Start a matching server on port 18080 in another terminal for prompt reconstruction.
python3 -B bench/agent_report.py --detailed --token-root http://127.0.0.1:18080 "$out"/one-repo-{0..5}
nix develop -c python3 -B - "$out" <<'PY'
import json, sys
from pathlib import Path
from bench.check_turns import grade, CASES, HOLDOUT
for i in range(6):
    raw = json.loads((Path(sys.argv[1]) / f"one-repo-{i}/code.json").read_bytes())
    print(i, grade(raw["response"]["content"], CASES + HOLDOUT))
PY
```
