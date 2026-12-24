# Repairing generated code after a 50K history

**Show the model the failing input and expected result.** On the original three seeds, full rewrites with this feedback passed all checks and returned raw Python three times. A generic review succeeded once and broke a working function once. For one recurring validation bug, asking for the exact change saved about 26 seconds per attempt.

This is an opt-in **benchmark** on one summarizer task. The HTTP server does not run customer code or choose a repair policy.

## Run

```sh
nix build .#server -o build/server
nix develop -c python3 engines/qwen4/bench/serve_agent.py --repo-repair auto --seed 50 build/new-fix --agent
nix develop -c python3 bench/check_turns.py build/new-fix
```

Use a fresh output directory, with port 18081 and the GPU free. For the measured placement append `--n-cpu-moe 34 --moe-cache-mib 1664` after `--agent` if the plan fits. The original [repository history](agent.md#repository-history) and coding request are identical to `--repo-code`. Unlike that save-only mode, `--repo-repair` executes generated source in the [Bubblewrap worker](../../bench/check_turns.py) during the session. It uses a read-only Python runtime closure, isolated namespaces, resource limits and a timeout. No file in the checkout is a patch target.

After the initial code reply, the harness checks [seven cases](../../bench/turn_cases.py) and optionally appends **one** user message to the same slot. It preserves the whole live branch, including all 32 file results, the prior source and `reasoning_content`. It sends only failed examples and their expected values in feedback modes. The worker receives inputs, not expected answers. The four [held-out cases](../../bench/repair_cases.py) run separately, **after timing**, and never inform the retry.

| `--repo-repair` | Action |
|---|---|
| `review` | Ask for a corrected module without test details. |
| `feedback` | Include failed examples and any enclosing-fence violation. Ask for a corrected module. |
| `edit` | Strip one enclosing Python fence locally. On test failure, request one JSON object with `old` and `new` strings. Replace exactly one unique literal substring in memory, then retest. |
| `auto` | Accept passing source, extracting one enclosing fence if needed. Request an edit for one failed case or a full rewrite with feedback for multiple failures. |

A raw passing first answer needs no retry in any mode. `review` and `feedback` request new source for a fence-only violation. The edit protocol rejects ambiguous matches, extra or repeated keys, unchanged replacements and Markdown-wrapped JSON. It is a text response, not a native tool call. A second failure ends the attempt.

## Measured results

[21 hardware sessions, 165 requests](../../results/agent-repair.jsonl), 19 December 2026, i5-11400 / RTX 3080 10 GB / 16 GB RAM. ISTA IQ3_XXS `97be0ad8caca2bdc547333da095d8551bc8019c2`, Q8_0 PLE `537fac73…`, embedded Jinja `32f281fe…`, server `b12977-1579b02`. One 65,536-position F16 slot, 1,024 batch/ubatch, eight checkpoints, minimum spacing zero. High effort, plain decoding without speculation, temperature 1, top-k 20, top-p .95, min-p 0, seeds 42–50. Output caps: 1,024 for retrieval, 8,192 per coding or repair turn including thinking. Six static layers, 1,664 MiB dynamic cache, 8,081 MiB projected VRAM, both routing thresholds 32, demand paging, direct uploads and adaptive readahead. Serialized fresh processes, uncontrolled desktop and OS cache; process reads ranged from 8.14 to 17.51 GB.

Every session started with 49,957 uncached positions. Within each seed the first seven request, rendered prompt-ID and response-text hashes matched across modes, including reasoning. Across all 18 retries the server reused **51,793–53,005 positions**: the previous prompt plus all but the last generated token. It evaluated 39–1,474 positions. Re-rendering each repair request with `/apply-template` confirmed the previous coding turn's reasoning inside its assistant tags; `/tokenize` counts matched usage. This checks rendered input and reported reuse, not internal state equality.

`coding_wall_ms` starts just before the initial coding request and ends after the last live test. It includes generation, bookkeeping, feedback and sandbox checks (49–159 ms per check), excluding server startup, the six earlier turns and offline grading. Pooled initial coding decode was 64.17 committed tok/s, using `1000 * sum(predicted_n - 1) / sum(predicted_ms)`. Shorter answers save time without increasing engine speed.

### Choosing a repair

* **Seeds 42–44:** generic review averaged 52.18 s, with one of three passing both format and all 11 cases. Failure feedback averaged 45.40 s, with three of three passing. Seed 43 initially passed the tests inside a Markdown fence. Generic review introduced a rejection of empty session names; local extraction alone took no extra inference.
* **One failed case, seeds 42, 44, 46 and 50:** the same empty-string validation bug occurred four times. The exact edit averaged **3.10 s** for the repair request versus **28.80 s** for a rewrite. Total coding wall time averaged 30.04 versus 55.81 s. The edits generated 583 tokens combined versus 6,034 for rewrites. Both approaches passed all 11 checks. This subgroup includes the `auto` edit at seed 50.
* **Two failed cases, seeds 45 and 47:** the single-edit instruction was costly. Seed 45 reached the 8,192-token cap in 132.83 s with incomplete JSON. Seed 47 passed but took 68.00 s. Full rewrites passed in 42.54 and 28.62 s respectively. Case count is a heuristic for repair size, not a count of distinct bugs.

### Fresh seeds after choosing the rule

The rule was chosen on seeds 42–47 and then run against the full-feedback policy on 48–50. Seconds from the coding request through live tests:

| Seed | Initial outcome | `auto` action | `auto` s | `feedback` s |
|---|---|---|---:|---:|
| 48 | Fenced code plus prose; all seven failed | Rewrite | 60.55 | 60.48 |
| 49 | Raw source passed | Accept | 14.65 | 14.75 |
| 50 | Empty session rejected | Edit | 31.63 | 58.08 |
| Mean | | | **35.61** | **44.44** |

Both policies passed all seven visible and four held-out tests on each of the three seeds **after extraction**. Seed 48 still returned a fenced module. Seed 50 accounts for essentially all the timing gain. This sample does not establish a general success rate or speedup.

## Audit

`checks.json` stores live scores and monotonic clock boundaries under ignored `build/`. The nonexecuting `bench/agent_report.py` checks the transcript, feedback, timestamps, request and output hashes, usage, memory and server logs. `bench/check_turns.py` repeats the sandbox checks, rejects discrepancies and adds held-out scores. Inspect `checks`, `fenced`, `action` and `repair_failure`; process success alone does not mean the code passed. `fenced` identifies a single enclosing fence, not arbitrary prose. `edited_sha256` identifies the assembled source; a null value indicates an invalid edit.

The capped seed-45 edit exited unsuccessfully. The checker reconstructs the initial grade and validates the failed request against the cap and server log, without executing the partial reply. Its `repair_failure` is `length`; unavailable test and wall-clock times are null. No request had context truncation.

To regenerate the compact rows on the measurement host, start a matching `nix run .#server -- --agent` **after** all timed runs, then in Bash:

```bash
nix develop -c python3 bench/check_turns.py --token-root http://127.0.0.1:18080 \
  build/fix-{42..44}-{edit,feedback,review} build/fix-{45..47}-{edit,feedback} \
  build/fix-{48..50}-{auto,feedback} > build/repair-report.jsonl
diff -u results/agent-repair.jsonl build/repair-report.jsonl
```

Rows are sorted for auditing. Actual order: 42 feedback/review, 43 review/feedback, 44 feedback/review, then edits 44/43/42. Seeds 45 and 47 ran feedback then edit; 46 reversed that. Seeds 48 and 50 ran auto then feedback; 49 reversed that.
