# Long-context agent gate

[Runner](../bench/long_agent.py) · [offline tests](../tests/test_long_agent.py) · [single GPU queue](roadmap.md#next-wave-ownership-and-dependencies)

This is a **tool and memory gate** with an optional graded edit. Unlike the earlier [NemoChonk session](nemochonk-tuning.md#checks), the input comes from a fixed Git tree predating this benchmark. Extending a working-tree glob to 180K could include the test's own answer key.

**[Functional bring-up](../results/agent-functional.jsonl), 23 December.** No timing claims: the latter checks overlapped weight staging. NemoChonk fixed at 65,536, seed 42: the original and second fixtures leaked the held-out answer into the lookup reasoning. Fixture 3 passed the tool, join and recall; the first edit kept all predicted tokens instead of subtracting the first per turn (3/11). That run predates the retry. With `--budget` the host rule chose pool off (27,353 MiB available), and the five requests passed, including 11/11 on the first edit. The rewind reused 8,271 tokens and evaluated 14. Different edit trajectories are not evidence that disabling the pool improves quality.

## Run one cell

Read [host triage](host32.md#unexplained-reset--23-december-2026) first. Build outside timing, stop other servers and check that the GPU is idle. The runner starts and stops **one** server; never start a separate `nix run` alongside it. Both active packaged launchers take the same nonblocking lock. Raw upstream binaries and unrelated services do not use this lock.

```sh
nix build .#server-nemochonk -o build/server-nemochonk --builders ''
python3 bench/idle.py wait 9200
nix develop -c python3 bench/long_agent.py nemochonk build/nemo-tool-8k --context 65536 --tokens 8000 --monitor --edit
```

Use a new output directory per run. Review `record.json` and `server.log` before advancing. For [Cascade](cascade.md#stock-control-and-reuse-boundary), build `.#server-cascade` as `build/server-cascade`, export the verified `MODEL`, then substitute `cascade` and a fresh output path. Use the pinned filenames; revision labels assume the verified downloads. Do not export Cascade's `MODEL` for NemoChonk.

| Order per engine | `--context` | `--tokens` | What this checks |
|---|---:|---:|---|
| 1 | 65536 | 8000 | Real template, SSE, tool parser, preserved thinking, cached answer |
| 2 | 65536 | 50000 | Normal working history with space for three replies |
| 3 | 204800 | 50000 | Cost of the larger serving **profile**, not just KV size: NemoChonk also changes width/cache |
| 4 | 204800 | 100000 | First deeper run, inspect storage and reuse |
| 5 | 204800 | 180000 | Sustained deep history, including tool return and unseen fact |

For NemoChonk, repeat a passing cell with `--budget` to exercise [experimental startup admission](nemochonk-tuning.md#experimental-budget-admission). Same context, width and cache as fixed. On an idle host both pool decisions may be identical; that is a control, not evidence of a win. Use `--host-pool off` or a fixed MiB size as explicit controls. Record actual pool size. Compare `--monitor` on/off and repeat in reverse order before trusting small differences. Start with seed 42, then 43 and 44. Stop the ladder on a failed check.

Audit from the repository root: `nix develop -c python3 bench/long_agent_report.py build/nemo-tool-8k`. The reporter checks the raw response digests, regrades edits and verifies release counts, prefill and decode times against the server log. The server prints *all* predicted tokens on its eval line but the committed decode numerator excludes the first. `small_hit_pct` and `small_upload_mib` are shutdown counters across all small batches including startup, not per-request PCIe traffic. The full turn files under `build/` are temporary.

For serial runs, `nix develop -c bench/agent_wave.sh nemochonk build/nemo-wave smoke short long deep full` selects rows 1–5 above. Supply one or more named cells. `SEED`, `BUDGET=1` and `HOST_POOL` select controls. Use `cascade` with `MODEL` for one verified quant, optionally `WIDE=1` and `CACHE_MIB` for placement experiments. The queue waits up to two minutes for an idle host per cell, requires a fresh directory, audits each session and stops on any failure, under 256 MiB sampled free GPU memory, under 1 GiB available host RAM, or over 8% outside CPU at p95 during import. These are review thresholds, not guaranteed reserves. `NEED_MIB` can adjust the 9,200 MiB startup gate; record the override and inspect actual headroom. Do not run parallel queues.

## Evidence contract

- `git archive 7136e7b` supplies repository files, excluding the two grading case files; no weights or working-tree prompts. Escape `<` in the corpus to prevent control tokens. Insert three unique manifest entries at about 10/35/60% and a 12-row maintenance table at 85% by character. In the first two NemoChonk smoke tests the earlier reasoning mentioned the lone rollback field even when labelled separately. Fixture 3 asks for one specific site and keeps the leak check. The server's `/apply-template` and `/tokenize` size the rendered input within 128 tokens of target, including the tools. Different tokenizers may see different corpus cutoffs. For A/B use matching initial prompt hashes.
- The initial snapshot read is scripted. The model must issue **one real** `read_file` call with the exact path from the manifest. No arbitrary file access: the fixture responds only to that request, with a new release ID. The next answer must join owner, build and release as JSON. The final question tests the previously unasked rollback value. An earlier answer or reasoning containing it invalidates the probe. Check order, call ID, finish, rendered prior reasoning, usage vs actual prompt counts and three untruncated slot releases.
- Keep 4,096 generated tokens per turn, no context shift or speculation, one Q8_0 slot. The initial request must be uncached; each follow-up must reuse at least 90% of the first input. This is a proposed operational gate, not an engine guarantee. Isolate parser, template, checkpoint or cache failures before tuning.
- `record.json` starts failed and updates each turn. It carries hashes and settings, timings, first output vs visible text, SSE gap percentiles, committed `(predicted_n−1)/decode_seconds`, physical reads, faults and host memory. `--monitor` samples outside CPU and available VRAM/RAM every five seconds and at turn end. Minima are sampled, not hard bounds. Logs contain local data. Only publish reviewed summaries; label thermal/load interference and incomplete attempts. Sum HTTP durations for request time; template sizing, monitoring between calls and startup are separate.
- `--edit` requires `bwrap` and adds two branches, for five releases total or six with a retry. Replace the rollback question with a one-edit repair of a broken pooled throughput metric. The [sandbox](../bench/check_turns.py) checks 7 ordinary and 4 held-out cases (buggy control 3/11, reference repair 11/11). One retry against the original source gets feedback on the first failed ordinary test only. Then rewind further, replace only the tool result with a different release and verify the updated JSON. Retain reasoning on each common prefix. Next test cancellation and reconnects. Passing one repair cannot establish general coding quality.
