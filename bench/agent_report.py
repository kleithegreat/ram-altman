#!/usr/bin/env python3
"""Check local serve_agent artifacts and emit one compact JSON row per session."""
import argparse
import hashlib
import json
from pathlib import Path
import re


def digest(data):
    return hashlib.sha256(data).hexdigest()


def report(path):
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
    expected = ["file", "append", "edit", "repeat"]
    check(labels in (expected, ["lookup", *expected]), "turn order")
    check(re.findall(r"truncated = (\d+)", log) == ["0"] * len(turns), "truncation")
    evals = re.findall(r"\|\s+(?:prompt )?eval time =\s+([\d.]+) ms /\s+(\d+) tokens", log)
    check(len(evals) == 2 * len(turns), "evaluation count")
    check(turns[-1]["request_sha256"] == turns[-2]["request_sha256"], "repeat")
    initial = prev = meta["initial"]
    for i, t in enumerate(turns):
        label = t["turn"]
        raw = json.loads((path / f"{label}.json").read_bytes())
        request, run = raw["request"], raw["response"]
        body = json.dumps(request, ensure_ascii=False, separators=(",", ":")).encode()
        check(digest(body) == t["request_sha256"] and request["seed"] == meta["seed"], label)
        text = json.dumps([run["reasoning"], run["content"]]).encode()
        check(digest(text) == t["text_sha256"] and run["finish_reason"] == t["finish"], label)
        if label == "lookup":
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
        prev = after

    return dict(session=path.name, source_sha256=meta["source_sha256"], seed=meta["seed"],
                template_sha256=digest(props["chat_template"].encode()), build=props["build_info"],
                ctx=int(ctx), k=k, v=v, static=int(layers), cache_mib=int(budget[1]), projected_mib=int(budget[2]),
                plan_free_mib=int(free), ready_s=meta["ready_s"], initial_reads=initial["read_bytes"],
                total_reads=prev["read_bytes"], major_faults=prev["major_faults"],
                max_post_rss_kib=max(t["rss_kib"] for t in turns), min_post_free_mib=min(t["free_mib"] for t in turns),
                turns=labels, **{key: [t[key] for t in turns] for key in
                                 ("request_sha256", "text_sha256", "first_output_ms", "first_content_ms", "elapsed_ms")},
                **{key: [t["timings"][key] for t in turns] for key in
                   ("cache_n", "prompt_n", "predicted_n", "prompt_ms", "predicted_ms")})


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("sessions", nargs="+", type=Path)
    for directory in parser.parse_args().sessions:
        print(json.dumps(report(directory), separators=(",", ":")))
