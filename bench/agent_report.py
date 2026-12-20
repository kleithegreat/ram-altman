#!/usr/bin/env python3
"""Check local serve_agent artifacts and emit one compact JSON row per session."""
import argparse
import hashlib
import json
from pathlib import Path
import re
import urllib.request

if __package__:
    from . import repo_session
else:
    import repo_session


def untruncated(log, expected):
    releases = re.findall(r"^[\d.]+ I slot +release: id +\d+ \| task \d+ \| "
                          r"stop processing: n_tokens = \d+, truncated = (\d+)$", log, re.M)
    return releases == ["0"] * expected


def digest(data):
    return hashlib.sha256(data).hexdigest()


def verify_repo(meta, raw_turns, check, checks):
    files = repo_session.load()
    check(meta["repo_revision"] == repo_session.REVISION, "repository revision")
    check(repo_session.fingerprint(files) == meta["source_sha256"], "repository files")

    def replay(label, messages):
        raw = raw_turns[label]
        request, run = raw["request"], raw["response"]
        check(request["messages"] == messages, label + " history")
        sampling = dict(model="qwen4", temperature=1.0, top_p=.95, top_k=20, min_p=0.0,
                        reasoning_effort="high", max_tokens=repo_session.CODE_LIMIT if label in ("code", "repair") else 1024)
        check(sampling.items() <= request.items(), label + " sampling")
        check(not run["tool_calls"], label + " unexpected tool")
        return dict(role="assistant", content=run["content"], reasoning_content=run["reasoning"]), run["finish_reason"]

    repo_session.conversation(files, replay, code=meta.get("repo_code", False),
                              repair=meta.get("repo_repair"), grade=lambda label, content: checks[label])


def repair_metrics(path, meta, turns, check, recover_grade):
    mode = meta["repo_repair"]
    if turns[-1]["finish"] == "length" and recover_grade:
        check(meta.get("repo_code") and [t["turn"] for t in turns] == [*repo_session.ANSWERS, "code", "repair"],
              "incomplete repair order")
        check(turns[-1]["timings"]["predicted_n"] == repo_session.CODE_LIMIT, "repair token limit")
        code = json.loads((path / "code.json").read_bytes())["response"]
        check(code["finish_reason"] == "stop" and not code["tool_calls"], "initial code response")
        result = recover_grade(code["content"])
        action = repo_session.strategy(mode, result)
        check(action not in ("accept", "extract"), "unexpected retry")
        return dict(repair_mode=mode, action=action, checks={"code": result}, repair_failure="length",
                    test_ms=None, coding_wall_ms=None)
    data = json.loads((path / "checks.json").read_bytes())
    checks, times = data["checks"], data["boundaries_ns"]
    expected = ["code"]
    action = repo_session.strategy(mode, checks["code"])
    if action not in ("accept", "extract"):
        expected.append("repair")
    check(meta.get("repo_code") and set(checks) == set(times) == set(expected), "repair attempts")
    check([t["turn"] for t in turns] == list(repo_session.ANSWERS) + expected, "repair turn order")
    end = 0
    test_ms = []
    for turn in turns[-len(expected):]:
        t = times[turn["turn"]]
        check(all(type(t[k]) is int for k in ("start", "test", "end")), "repair clock")
        check(end <= t["start"] < t["test"] < t["end"], "repair intervals")
        check(t["test"] - t["start"] >= turn["elapsed_ms"] * 1e6, "repair duration")
        end = t["end"]
        test_ms.append((end - t["test"]) / 1e6)
    return dict(repair_mode=mode, action=action, checks=checks, test_ms=test_ms,
                coding_wall_ms=(end - times["code"]["start"]) / 1e6)


def prompt_prefixes(root, props, raw_turns, check):
    def call(route, body=None):
        data = None if body is None else json.dumps(body, ensure_ascii=False).encode()
        req = urllib.request.Request(root.rstrip("/") + route, data, {"Content-Type": "application/json"})
        with urllib.request.urlopen(req, timeout=60) as response:
            return json.load(response)

    live = call("/props")
    check(all(live[k] == props[k] for k in ("model_path", "chat_template", "build_info")), "tokenizer server")
    previous, shared, hashes = [], [], []
    for label, raw in raw_turns.items():
        prompt = call("/apply-template", raw["request"])["prompt"]
        if label == "repair":
            reasoning = raw_turns["code"]["response"]["reasoning"].strip()
            check(f"<|im_start|>assistant\n<think>{reasoning}</think>" in prompt, "rendered code reasoning")
        ids = call("/tokenize", dict(content=prompt, add_special=True, parse_special=True))["tokens"]
        check(len(ids) == raw["response"]["usage"]["prompt_tokens"], label + " rendered count")
        shared.append(next((i for i, (x, y) in enumerate(zip(previous, ids)) if x != y),
                           min(len(ids), len(previous))))
        hashes.append(digest(json.dumps(ids, separators=(",", ":")).encode()))
        previous = ids
    return dict(prompt_ids_sha256=hashes, shared_prompt_n=shared)


def report(path, detailed=False, token_root=None, recover_grade=None):
    def check(ok, field):
        if not ok:
            raise ValueError(f"{path}: inconsistent {field}")

    meta = json.loads((path / "meta.json").read_bytes())
    props, cmd = meta["props"], meta["command"]
    settings = props["default_generation_settings"]
    log = (path / "server.log").read_text()
    plan = re.search(r"ctx=(\d+) K=(\w+) V=(\w+) static=(\w+) free=(\d+)", log)
    budget = re.search(r"expert cache=(\d+) MiB, projected total=(\d+) MiB", log)
    check(plan and budget and "ram: demand=1" in log, "server plan or shutdown")
    ctx, k, v, layers, free = plan.groups()
    if layers == "manual":
        layers = 40 - int(cmd[cmd.index("--n-cpu-moe") + 1])
    check(int(ctx) == settings["n_ctx"] and settings["params"]["speculative.types"] == "none", "slot")
    turns = list(map(json.loads, (path / "turns.jsonl").read_bytes().splitlines()))
    labels = [t["turn"] for t in turns]
    repo = "repo_revision" in meta
    check(repo or not token_root, "--token-root requires a repository session")
    raw_turns = {}
    metrics = {}
    if repo:
        check(turns and turns[0]["timings"]["cache_n"] == 0 and 49000 <= turns[0]["timings"]["prompt_n"] <= 53000,
              "uncached repository prompt")
    if "repo_repair" in meta:
        check(repo, "repair requires repository history")
        metrics = repair_metrics(path, meta, turns, check, recover_grade)
    elif repo:
        expected = list(repo_session.ANSWERS)
        if meta.get("repo_code"):
            expected.append("code")
        check(labels == expected, "repository turn order")
    else:
        expected = ["file", "append", "edit", "repeat"]
        check(labels in (expected, ["lookup", *expected]), "turn order")
    check(untruncated(log, len(turns)), "truncation")
    evals = re.findall(r"\|\s+(?:prompt )?eval time =\s+([\d.]+) ms /\s+(\d+) tokens", log)
    check(len(evals) == 2 * len(turns), "evaluation count")
    check(turns[labels.index("repeat")]["request_sha256"] == turns[labels.index("edit")]["request_sha256"], "repeat")
    initial = prev = meta["initial"]
    for i, t in enumerate(turns):
        label = t["turn"]
        raw = json.loads((path / f"{label}.json").read_bytes())
        request, run = raw["request"], raw["response"]
        body = json.dumps(request, ensure_ascii=False, separators=(",", ":")).encode()
        check(digest(body) == t["request_sha256"] and request["seed"] == meta["seed"], label)
        text = json.dumps([run["reasoning"], run["content"]]).encode()
        check(digest(text) == t["text_sha256"] and run["finish_reason"] == t["finish"], label)
        check(len(run["reasoning"]) == t["reasoning_chars"] and len(run["content"]) == t["content_chars"], label)
        if repo:
            raw_turns[label] = raw
        elif label == "lookup":
            call, = run["tool_calls"]
            check(t["finish"] == "tool_calls" and call["function"]["name"] == "read_file", label)
            check(json.loads(call["function"]["arguments"]) == {"path": "tools/chat_bench.py"}, label)
        else:
            check(t["finish"] == "stop" and not run["tool_calls"], label)
            check(run["content"].strip() == {"file": "2048", "append": "600"}.get(label, "0"), label)
            check(digest(request["messages"][2]["content"].encode()) == meta["source_sha256"], label)
        timing, usage = t["timings"], run["usage"]
        check(timing == run["server_timings"] and timing["predicted_n"] == usage["completion_tokens"], label)
        check(timing["cache_n"] + timing["prompt_n"] == usage["prompt_tokens"], label)
        check(timing["cache_n"] == usage["prompt_tokens_details"]["cached_tokens"], label)
        for j, phase in enumerate(("prompt", "predicted")):
            ms, n = evals[i*2+j]
            check(int(n) == timing[phase+"_n"] and abs(float(ms)-timing[phase+"_ms"]) <= .0051, label)
        check(all(run["client"][key] == t[key] for key in ("first_output_ms", "first_content_ms", "elapsed_ms")), label)
        before, after = raw["before"], raw["after"]
        for key in ("pid", "start_ticks"):
            check(prev[key] == before[key] == after[key], key)
        for key in ("read_bytes", "major_faults"):
            check(prev[key] <= before[key] <= after[key] and after[key]-before[key] == t[key], key)
        check(after["rss_kib"] == t["rss_kib"] and raw["free_mib"] == t["free_mib"], label)
        if detailed:
            check(all(after[key] == t[key] for key in ("swap_kib", "available_kib")), label)
            gaps = t["gaps_ms"]
            check(gaps == run["client"]["output_gap_ms"]
                  and all(gaps[p] is None or gaps[p] >= 0 for p in ("p95", "p99")), label)
        prev = after

    row = dict(session=path.name, source_sha256=meta["source_sha256"], seed=meta["seed"],
                template_sha256=digest(props["chat_template"].encode()), build=props["build_info"],
                ctx=int(ctx), k=k, v=v, static=int(layers), cache_mib=int(budget[1]), projected_mib=int(budget[2]),
                plan_free_mib=int(free), ready_s=meta["ready_s"], initial_reads=initial["read_bytes"],
                total_reads=prev["read_bytes"], major_faults=prev["major_faults"],
                max_post_rss_kib=max(t["rss_kib"] for t in turns), min_post_free_mib=min(t["free_mib"] for t in turns),
                turns=labels, **{key: [t[key] for t in turns] for key in
                                 ("request_sha256", "text_sha256", "first_output_ms", "first_content_ms", "elapsed_ms")},
                **{key: [t["timings"][key] for t in turns] for key in
                   ("cache_n", "prompt_n", "predicted_n", "prompt_ms", "predicted_ms")})
    if (path / "backend.sha256").exists():
        row["backend_sha256"] = (path / "backend.sha256").read_text().strip()
        check(re.fullmatch("[0-9a-f]{64}", row["backend_sha256"]), "backend digest")
    if repo:
        row.update(metrics)
        try:
            verify_repo(meta, raw_turns, check, metrics.get("checks"))
        except repo_session.RepairLimit:
            if metrics.get("repair_failure") != "length":
                raise
        def option(*names):
            return next((int(cmd[i+1]) for i in range(len(cmd)-2, 0, -1) if cmd[i] in names), None)

        row.update(repo_revision=meta["repo_revision"], readahead=meta["readahead"], staging_mib=meta["staging_mib"],
                   checkpoints=option("--ctx-checkpoints", "-ctxcp", "--swa-checkpoints"),
                   min_step=option("--checkpoint-min-step", "-cms"), batch=option("--batch-size", "-b"),
                   ubatch=option("--ubatch-size", "-ub"),
                   reasoning_chars=[t["reasoning_chars"] for t in turns])
        effective = re.search(r"ram: batch=(\d+) ubatch=(\d+) checkpoints=(\d+) min_step=(\d+) readahead=(\w+)", log)
        if effective:
            check(effective[5] == meta["readahead"], "readahead policy")
            for i, key in enumerate(("batch", "ubatch", "checkpoints", "min_step"), 1):
                check(row[key] in (None, int(effective[i])), key)
                row[key] = int(effective[i])
        if token_root:
            row.update(prompt_prefixes(token_root, props, raw_turns, check))
    limits = re.findall(r"^ram: cache_max_batch=(\d+)(?: offload_min_batch=(\d+))?$", log, re.M)
    if limits or "cache_max_batch" in meta or "offload_min_batch" in meta:
        check(len(limits) == 1, "batch thresholds")
        (cache, offload), = limits
        check(int(cache) == meta.get("cache_max_batch", 32), "cache lookup cutoff")
        if offload:
            check(meta.get("offload_min_batch", int(offload)) == int(offload), "offload threshold")
        row.update(cache_max_batch=int(cache), offload_min_batch=int(offload) if offload else meta.get("offload_min_batch"))
    if detailed:
        shutdown = re.findall(r"^ram: demand=1 layers=\d+ uploads=(\d+) bytes hints=(\d+)$", log, re.M)
        check(len(shutdown) == len(re.findall(r"^ram: demand=", log, re.M)) == 1, "shutdown totals")
        (uploads, hints), = shutdown
        row.update(read_bytes=[t["read_bytes"] for t in turns],
                   major_faults_delta=[t["major_faults"] for t in turns],
                   **{key: [t[key] for t in turns] for key in ("rss_kib", "swap_kib", "available_kib")},
                   **{f"{p}_gap_ms": [t["gaps_ms"][p] for t in turns] for p in ("p95", "p99")},
                   uploads_bytes=int(uploads), hint_calls=int(hints))
    return row


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("sessions", nargs="+", type=Path)
    parser.add_argument("--detailed", action="store_true", help="append per-turn memory, gap and shutdown totals")
    parser.add_argument("--token-root", help="rerender repository prompts on a matching native server after timing")
    args = parser.parse_args()
    for directory in args.sessions:
        print(json.dumps(report(directory, args.detailed, args.token_root), separators=(",", ":")))
