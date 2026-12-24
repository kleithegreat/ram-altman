#!/usr/bin/env python3
"""Run one local coding conversation on a fresh single-slot server. See docs/archive/agent.md."""
import argparse
from contextlib import contextmanager
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
import threading
import time
import urllib.request

sys.path.insert(0, str(Path(__file__).resolve().parents[3]))
from bench import repo_session
from bench.agent_report import untruncated
from bench.check_turns import grade
from bench.serve_memory import delta, snapshot
from tools import chat_bench

SOURCE = "tools/chat_bench.py"
TOOL = {"type": "function", "function": {
    "name": "read_file", "description": "Read a repository file as UTF-8 text.",
    "parameters": {"type": "object", "properties": {"path": {"type": "string"}}, "required": ["path"]}}}


def digest(data):
    return hashlib.sha256(data).hexdigest()


def free_mib():
    return int(subprocess.check_output(["nvidia-smi", "-i", "0", "--query-gpu=memory.free",
                                        "--format=csv,noheader,nounits"]))


def request(args, pid, label, messages):
    payload = dict(model="qwen4", messages=messages, stream=True, stream_options={"include_usage": True},
                   tools=[TOOL], seed=args.seed, max_tokens=repo_session.CODE_LIMIT if label in ("code", "repair") else 1024,
                   reasoning_effort="high",
                   temperature=1.0, top_p=.95, top_k=20, min_p=0.0)
    data = json.dumps(payload, ensure_ascii=False, separators=(",", ":")).encode()
    before = snapshot(pid)
    run = chat_bench.fetch(args, data, {"Content-Type": "application/json", "Accept": "text/event-stream"})
    after = snapshot(pid)
    raw = dict(request=payload, response=run, before=before, after=after, free_mib=free_mib())
    (args.out / f"{label}.json").write_text(json.dumps(raw))
    t, u, c = run["server_timings"], run["usage"], run["client"]
    if (t["predicted_n"] != u["completion_tokens"] or t["prompt_n"] + t["cache_n"] != u["prompt_tokens"]
            or t["cache_n"] != u["prompt_tokens_details"]["cached_tokens"]):
        raise ValueError(f"{label}: inconsistent usage and timings")
    msg = dict(role="assistant", content=run["content"], reasoning_content=run["reasoning"])
    if run["tool_calls"]:
        msg["tool_calls"] = run["tool_calls"]
    summary = dict(turn=label, request_sha256=digest(data), finish=run["finish_reason"],
                   reasoning_chars=len(run["reasoning"]), content_chars=len(run["content"]),
                   text_sha256=digest(json.dumps([run["reasoning"], run["content"]]).encode()),
                   timings=t, first_output_ms=c["first_output_ms"], first_content_ms=c["first_content_ms"],
                   elapsed_ms=c["elapsed_ms"], gaps_ms=c["output_gap_ms"], free_mib=raw["free_mib"],
                   **delta(before, after), **{k: v for k, v in after.items() if k.endswith("_kib")})
    with (args.out / "turns.jsonl").open("a") as f:
        print(json.dumps(summary, separators=(",", ":")), file=f)
    print(f"{label}: cached={t['cache_n']} evaluated={t['prompt_n']} generated={t['predicted_n']} "
          f"first={c['first_output_ms']:.0f}ms elapsed={c['elapsed_ms']:.0f}ms "
          f"reads={summary['read_bytes']/2**20:.1f}MiB finish={run['finish_reason']}", flush=True)
    return msg, run["finish_reason"]


def conversation(args, pid, source):
    history = [dict(role="user", content=f"Use read_file to inspect {SOURCE}. What is the default "
                    "for --max-tokens? Reply with only the integer. Keep the file for follow-up questions.")]
    if args.lookup:
        saved = json.loads(args.lookup.read_bytes())
        if saved["request"]["messages"] != history:
            raise ValueError("saved lookup used a different question")
        run = saved["response"]
        assistant = dict(role="assistant", content=run["content"], reasoning_content=run["reasoning"],
                         tool_calls=run["tool_calls"])
        finish = run["finish_reason"]
    else:
        assistant, finish = request(args, pid, "lookup", history)
    calls = assistant.get("tool_calls", [])
    if finish != "tool_calls" or len(calls) != 1:
        raise ValueError("expected a single tool request")
    fn = calls[0]["function"]
    if fn["name"] != "read_file" or json.loads(fn["arguments"]) != {"path": SOURCE}:
        raise ValueError("unexpected tool or file")
    history += [assistant, dict(role="tool", tool_call_id=calls[0]["id"], content=source)]
    answer, finish = request(args, pid, "file", history)
    if finish != "stop" or "tool_calls" in answer or answer["content"].strip() != "2048":
        raise ValueError("incorrect max-tokens or incomplete reply")
    history.append(answer)
    for label, option, expected in [("append", "--timeout", "600"), ("edit", "--warmup", "0"),
                                    ("repeat", "--warmup", "0")]:
        question = dict(role="user", content=f"From the same file, what is the default for {option}? "
                        "Do not call a tool again. Reply with only the integer.")
        answer, finish = request(args, pid, label, history + [question])
        if finish != "stop" or "tool_calls" in answer or answer["content"].strip() != expected:
            raise ValueError(f"{label}: incorrect default or incomplete reply")


def repository(args, pid, source):
    checks, boundaries = {}, {}
    original = None

    def ask(label, messages):
        if label in ("code", "repair"):
            boundaries[label] = {"start": time.monotonic_ns()}
        return request(args, pid, label, messages)

    def test(label, content):
        nonlocal original
        boundaries[label]["test"] = time.monotonic_ns()
        checks[label] = grade(content, original=original)
        if label == "code" and repo_session.strategy(args.repo_repair, checks[label]) == "edit":
            original = content
        boundaries[label]["end"] = time.monotonic_ns()
        print(f"{label}: {checks[label]}", flush=True)
        return checks[label]

    repo_session.conversation(source, ask, code=args.repo_code, repair=args.repo_repair, grade=test)
    if args.repo_repair:
        (args.out / "checks.json").write_text(json.dumps(dict(checks=checks, boundaries_ns=boundaries)))
    return len(repo_session.ANSWERS) + args.repo_code + ("repair" in checks)


@contextmanager
def server(args):
    args.chat, args.timeout = False, 900
    root = f"http://127.0.0.1:{args.port}"
    args.base_url = root + "/v1"
    args.out.mkdir(parents=True, exist_ok=False)
    cmd = [args.server, *args.options, "--port", str(args.port)]
    started = time.perf_counter()
    with (args.out / "server.log").open("w") as log:
        proc = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
        ready = threading.Event()
        listening = False

        def drain():
            nonlocal listening
            try:
                for line in proc.stdout:
                    log.write(line)
                    if line.rstrip().endswith("listening on " + root):
                        listening = True
                        ready.set()
            finally:
                ready.set()

        reader = threading.Thread(target=drain, daemon=True)
        reader.start()
        try:
            if not ready.wait(120) or not listening or proc.poll() is not None:
                raise RuntimeError(f"server failed to start; see {args.out}/server.log")
            with urllib.request.urlopen(root + "/props", timeout=10) as f:
                props = json.load(f)
            settings = props["default_generation_settings"]
            if "IQ3_XXS" not in props["model_path"] or settings["params"]["speculative.types"] != "none":
                raise ValueError("expected plain IQ3_XXS")
            ready_s = time.perf_counter()-started
            if plugin := os.getenv("GGML_BACKEND_PATH"):
                mapped = Path(f"/proc/{proc.pid}/maps").read_text().splitlines()
                target = Path(plugin).resolve(strict=True)
                if not any(line.endswith(" " + str(target)) for line in mapped):
                    raise ValueError(f"server did not load requested backend {target}")
                (args.out / "backend.sha256").write_text(digest(target.read_bytes()) + "\n")
            yield proc.pid, props, cmd, ready_s
        finally:
            proc.terminate()
            try:
                proc.wait(20)
            except subprocess.TimeoutExpired:
                proc.kill()
                proc.wait()
            reader.join()
            proc.stdout.close()
        if proc.returncode:
            raise RuntimeError(f"server exited with {proc.returncode}")


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--port", type=int, default=18081)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--server", default="build/server/bin/ram-server")
    mode = p.add_mutually_exclusive_group()
    mode.add_argument("--lookup", type=Path, help="start with the same saved lookup.json tool call on a fresh slot")
    mode.add_argument("--repo", action="store_true", help="replay the pinned 50K repository tool history")
    mode.add_argument("--repo-code", action="store_true", help="append a coding task to --repo; save without executing")
    mode.add_argument("--repo-repair", choices=["feedback", "review", "edit", "auto"],
                      help="test generated source in Bubblewrap and retry once with or without failure details")
    p.add_argument("out", type=Path)
    p.add_argument("options", nargs=argparse.REMAINDER)
    args = p.parse_args()
    args.repo_code = args.repo_code or bool(args.repo_repair)
    args.repo = args.repo or args.repo_code
    source = repo_session.load() if args.repo else Path(SOURCE).read_text()
    fingerprint = repo_session.fingerprint(source) if args.repo else digest(source.encode())
    with server(args) as (pid, props, cmd, ready_s):
        if props["total_slots"] != 1:
            raise ValueError("expected one slot")
        meta = dict(ready_s=ready_s, command=cmd, source_sha256=fingerprint,
                    readahead=os.getenv("RAM_READAHEAD", "auto"), staging_mib=int(os.getenv("RAM_STAGING_MIB", 0)),
                    props=props, seed=args.seed, initial=snapshot(pid), free_mib=free_mib())
        if args.repo:
            meta["repo_revision"] = repo_session.REVISION
            meta["repo_code"] = args.repo_code
            if args.repo_repair:
                meta["repo_repair"] = args.repo_repair
        meta["cache_max_batch"] = int(os.getenv("RAM_CACHE_MAX_BATCH", 32))
        if os.getenv("GGML_OP_OFFLOAD_MIN_BATCH"):
            meta["offload_min_batch"] = int(os.environ["GGML_OP_OFFLOAD_MIN_BATCH"])
        (args.out / "meta.json").write_text(json.dumps(meta))
        if args.repo:
            expected = repository(args, pid, source)
        else:
            conversation(args, pid, source)
            expected = 4 if args.lookup else 5
    if not untruncated((args.out / "server.log").read_text(), expected):
        raise RuntimeError(f"expected {expected} untruncated requests")


if __name__ == "__main__":
    main()
