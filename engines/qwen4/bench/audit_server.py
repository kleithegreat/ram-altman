#!/usr/bin/env python3
"""Reconcile results/native-server.jsonl with ignored local server artifacts in build/."""
import hashlib
import json
import math
from pathlib import Path
import re

ROOT = Path(__file__).resolve().parents[3]
EVAL = re.compile(r"\|\s+eval time =\s+([\d.]+) ms /\s+(\d+) tokens")
IQ, XL = "IQ3_XXS", "Q3_K_XL"
REQUIRED = {("recall-8704", IQ), ("category-theory", IQ), ("recall-200000", IQ), ("recall-300000", IQ),
            ("marbles", IQ), ("marbles", XL)}
REQUIRED |= {(f"code-{i}", q) for i in (0, 1) for q in (IQ, XL)}
FIXED = {"recall-8704": "native-2/recall.json", "category-theory": "native-3/monad.json",
         "recall-200000": "serve-200k/recall.json", "recall-300000": "serve-300k/recall.json"}


def check(ok, where):
    if not ok:
        raise ValueError(f"evidence mismatch: {where}")


def digest(data):
    return hashlib.sha256(data).hexdigest()


def raw_path(task, quant):
    suffix = {IQ: "iq", XL: "xl"}.get(quant)
    if task in FIXED and quant == IQ:
        return ROOT / "build" / FIXED[task]
    if task in ("code-0", "code-1") and suffix:
        return ROOT / "build" / f"serve-{suffix}" / f"code{task[-1]}.json"
    if task == "marbles" and suffix:
        return ROOT / "build" / f"serve-math-{suffix}" / "math.json"
    raise ValueError(f"unexpected row: {task} {quant}")


def audit():
    published = (ROOT / "results/native-server.jsonl").read_bytes().splitlines()
    rows = [json.loads(line) for line in published if line.strip()]
    keys = [(r["task"], r["quant"]) for r in rows]
    check(len(set(keys)) == len(keys) and REQUIRED == set(keys), "results/native-server.jsonl task set")
    requests, repeated = set(), {}
    for r, (task, quant) in zip(rows, keys):
        path = raw_path(task, quant)
        where = f"{path.relative_to(ROOT)} ({task} {quant})"
        raw = json.loads(path.read_bytes())
        t, u = r["timings"], r["usage"]
        if task == "marbles":
            # chat_bench.py report: SSE run reconstructed into the non-stream message shape
            run = raw["runs"][0]
            body = json.dumps(raw["request"], ensure_ascii=False, separators=(",", ":")).encode()
            check(digest(body) == raw["request_sha256"] == r["request_sha256"], where)
            check(r["client"].items() <= run["client"].items(), where)
            check(raw["complete"] and not run["warmup"] and len(raw["runs"]) == 1, where)
            check(raw["request"]["messages"][0]["content"] == (ROOT / "bench/prompts/math.txt").read_text(), where)
            memory = json.loads((path.parent / "memory.json").read_bytes())
            check(memory["read_bytes"] == r["read_bytes"], where)
            check(int(memory["post"][0].split(",")[0]) == r["post_free_mib"], where)
            check({k: int(n) for k, n, _ in (line.replace(":", " ").split() for line in memory["post"][1])}
                  == r["rss_kib"], where)
            requests.add(r["request_sha256"])
            got = run["server_timings"], run["usage"], run["finish_reason"]
            message = dict(content=run["content"], reasoning_content=run["reasoning"], role="assistant")
        elif task in ("recall-200000", "recall-300000"):
            # long-context summaries keep no message, only usage, timings, finish and recall
            check(raw["recall"] == r["recall"], where)
            check(r["words"] == raw.get("words", 1) and u["prompt_tokens"] >= raw["filler"], where)
            got, message = (raw["timings"], raw["usage"], raw["finish"]), None
        else:
            choice = raw["choices"][0]
            got, message = (raw["timings"], raw["usage"], choice["finish_reason"]), choice["message"]
        check(got == (t, u, r["finish"]), where)
        if message is not None:
            check(digest(json.dumps(message, sort_keys=True).encode()) == r["message_sha256"], where)
            check(len(message["content"] or "") == r["answer_chars"], where)
            check(len(message.get("reasoning_content") or "") == r["reasoning_chars"], where)
        if task.startswith("code-"):
            check(repeated.setdefault(quant, r["message_sha256"]) == r["message_sha256"], where)
        props = json.loads((path.parent / "props.json").read_bytes())
        check(quant in props["model_path"], where)
        check(digest(props["chat_template"].encode("utf-8")) == r["template_sha256"], where)
        check(props["default_generation_settings"]["n_ctx"] == r["ctx"], where)
        check(math.isclose(t["predicted_per_second"], 1000 * (u["completion_tokens"] - 1) / t["predicted_ms"]), where)
        check(t["prompt_n"] + t["cache_n"] == u["prompt_tokens"], where)
        check(t["cache_n"] == u["prompt_tokens_details"]["cached_tokens"], where)
        check(t["predicted_n"] == u["completion_tokens"], where)
        # code-0 and code-1 share one server process, so code-1 is its second decode summary
        log = (path.parent / "server.log").read_bytes().decode("utf-8", "replace")
        evals, i = EVAL.findall(log), 1 if task == "code-1" else 0
        check("demand=1" in log and "truncated = 1" not in log and len(evals) > i, where)
        check(f"ram: expert cache={r['cache_mib']} MiB" in log, where)
        check(f"ctx={r['ctx']} K={r['k']} V={r['v']}" in log, where)
        ms, n = evals[i]
        check(int(n) == t["predicted_n"] and abs(float(ms) - t["predicted_ms"]) <= .0051, where)
    check(len(requests) == 1, "marbles request_sha256 across quants")
    print(f"native-server: {len(rows)} rows OK")


if __name__ == "__main__":
    audit()
