#!/usr/bin/env python3
"""Measure a visible coding stream interrupted by an uncached 50K repository request."""
import argparse
from concurrent.futures import ThreadPoolExecutor
import json
from pathlib import Path
import threading
import time
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[4]))
from engines.qwen4.bench.parallel_bench import TAGS, configuration, digest, events, repo, requests, server, verify_turn
from bench.check_turns import CASES, HOLDOUT, grade
from bench.serve_memory import snapshot, delta
from bench.serve_smoke import check, open_request
from tools.chat_bench import read_stream, stats


def prompts():
    main, peer = requests("full", 2)
    main.update(messages=[repo.user(repo.CODE)], tools=[], max_tokens=repo.CODE_LIMIT)
    return main, peer


def run(args):
    main, peer = prompts()
    visible = threading.Event()
    args.root, args.api_key = f"http://127.0.0.1:{args.port}", None

    def send(body):
        start = time.perf_counter()
        with open_request(args, "POST", "/v1/chat/completions", body) as response:
            output = read_stream(response, lambda: (time.perf_counter()-start)*1000,
                                 (lambda text: visible.set()) if body is main else None)
        return dict(start=start, stop=time.perf_counter(), request=body, response=output)

    with server(args) as (pid, props, cmd, _):
        check(props["total_slots"] == 2 and props["default_generation_settings"]["n_ctx"] >= 65536,
              "use --parallel 2 -c 131072")
        before = snapshot(pid)
        with ThreadPoolExecutor(1) as pool:
            worker = pool.submit(send, main)
            worker.add_done_callback(lambda future: visible.set())
            check(visible.wait(args.timeout), "foreground did not start")
            if worker.done():
                worker.result()
                raise RuntimeError("foreground finished without a visible stream")
            background = send(peer)
            foreground = worker.result()
        raw = dict(props=props, cmd=cmd, foreground=foreground, background=background, **delta(before, snapshot(pid)))
        (args.out / "session.json").write_text(json.dumps(raw))


def report(path, score=False):
    raw = json.loads((path / "session.json").read_bytes())
    log = (path / "server.log").read_text()
    releases, evals = events(log, check)
    check(len(releases) == 2, "incomplete run")
    props, cmd = raw["props"], raw["cmd"]
    fg, bg = raw["foreground"], raw["background"]
    lag = 1000*(bg["start"]-fg["start"])
    row = dict(session=path.name, options=cmd[1:-2], **configuration(path, props, log, check, cmd),
               defer_bulk="ram: defer_bulk=1024" in log,
               arrival_ms=lag, wall_ms=1000*(max(fg["stop"], bg["stop"])-fg["start"]),
               read_bytes=raw["read_bytes"], major_faults=raw["major_faults"])
    for label, turn, body in zip(("foreground", "background"), (fg, bg), prompts()):
        r = turn["response"]
        c = r["client"]
        check(turn["request"] == body and r["finish_reason"] == "stop" and not r["tool_calls"], label)
        n, prompt, cached = verify_turn(check, label, body["id_slot"], r, releases, evals)
        check(cached == 0 and r["reasoning"] and r["content"], "expected fresh reasoning and answer")
        check(0 < c["first_output_ms"] <= c["first_content_ms"] <= c["last_output_ms"] <= c["elapsed_ms"]
              <= 1000*(turn["stop"]-turn["start"]) < c["elapsed_ms"]+500, "clock")
        for key in ("content", "reasoning"):
            times = [x["at_ms"] for x in r["trace"] if key+"_chars" in x]
            check(times[0] == c["first_"+key+"_ms"] and times[-1] <= c["last_output_ms"]
                  and times == sorted(times)
                  and sum(x.get(key+"_chars", 0) for x in r["trace"]) == len(r[key]), f"{label} {key} trace")
        row[label] = dict(request_sha256=digest(json.dumps(body, sort_keys=True).encode()),
                          text_sha256=digest(json.dumps([r["reasoning"], r["content"]]).encode()),
                          reasoning_chars=len(r["reasoning"]), content_chars=len(r["content"]),
                          prompt_n=prompt, predicted_n=n,
                          first_ms=c["first_output_ms"], content_ms=c["first_content_ms"], elapsed_ms=c["elapsed_ms"])
    check(bg["response"]["content"].strip() == TAGS[1] and row["background"]["prompt_n"] >= 50000, "peer recall")
    times = [x["at_ms"] for x in fg["response"]["trace"] if "content_chars" in x]
    check(times[0] <= lag < times[-1], "peer did not arrive during visible content")
    gaps = [b-a for a, b in zip(times, times[1:])]
    check(stats(gaps) == fg["response"]["client"]["content_gap_ms"], "visible gaps")
    row.update(visible_gap_ms=stats(gaps), gaps_over_500ms=sum(g > 500 for g in gaps),
               stalled_ms=sum(g for g in gaps if g > 500))
    if row["defer_bulk"] or "--no-cont-batching" in cmd:
        check(lag + row["background"]["first_ms"] > times[-1] and releases[0][0] == "0", "expected peer to wait")
    if score:
        row["checks"] = grade(fg["response"]["content"], CASES + HOLDOUT)
    return row


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--server", default="build/server/bin/ram-server")
    p.add_argument("--port", type=int, default=18087)
    p.add_argument("--report", action="store_true")
    p.add_argument("--score", action="store_true", help="grade the foreground module in Bubblewrap after timing")
    p.add_argument("out", type=Path)
    p.add_argument("options", nargs=argparse.REMAINDER)
    args = p.parse_args()
    if not args.report:
        run(args)
    print(json.dumps(report(args.out, args.score), separators=(",", ":")))
