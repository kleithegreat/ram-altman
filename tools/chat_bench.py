#!/usr/bin/env python3
"""Single-user Chat Completions SSE benchmark and chat client (Python 3.10+)."""

import argparse
import hashlib
import http.client
import json
import math
import os
import platform
import sys
import time
from datetime import datetime, timezone
from pathlib import Path
from urllib.parse import urlsplit


DEFAULT_BASE = "http://127.0.0.1:10100/inference/v1"


def utc_now():
    return datetime.now(timezone.utc).isoformat()


def stats(values):
    """Linearly interpolate at (n - 1) * p, including for small samples."""
    ordered = sorted(v for v in values if v is not None)
    if not ordered:
        return {"n": 0, "p50": None, "p95": None, "p99": None, "max": None}

    def percentile(p):
        position = (len(ordered) - 1) * p
        lo = ordered[math.floor(position)]
        hi = ordered[math.ceil(position)]
        return lo + (hi - lo) * (position % 1)

    return {"n": len(ordered), "p50": percentile(.50), "p95": percentile(.95),
            "p99": percentile(.99), "max": ordered[-1]}


def sse_events(lines):
    """Yield complete SSE data fields, never HTTP read buffers or individual lines."""
    parts = []
    for i, raw in enumerate(lines):
        line = raw.rstrip(b"\r\n")
        if i == 0:
            line = line.removeprefix(b"\xef\xbb\xbf")
        if not line:
            if parts:
                yield b"\n".join(parts)
                parts.clear()
        elif line == b"data" or line.startswith(b"data:"):
            parts.append(line[5:].removeprefix(b" "))
    raise ValueError("SSE stream ended before a complete [DONE] event")


def delta_text(delta, key):
    text = delta.get(key)
    if text is None:
        return ""
    if not isinstance(text, str):
        raise ValueError(f"expected text in delta.{key}")
    return text


def read_stream(lines, elapsed_ms, emit=None, on_first_output=None, on_progress=None):
    content, reasoning, trace = [], [], []
    calls = {}
    response = {}
    usage = timings = first_data = finish = None
    for raw in sse_events(lines):
        at = elapsed_ms()
        if raw.strip() == b"[DONE]":
            break
        if not raw.strip():
            continue
        if first_data is None:
            first_data = at
        event = json.loads(raw)
        if not isinstance(event, dict):
            raise ValueError("expected an SSE JSON object")
        if event.get("error") is not None:
            raise ValueError(f"SSE error: {event['error']}")
        for key in ("id", "model", "created", "system_fingerprint"):
            if event.get(key) is not None:
                response[key] = event[key]
        sample = {"at_ms": at}
        for key in ("usage", "timings", "progress", "prompt_progress"):
            if event.get(key) is not None:
                if not isinstance(event[key], dict):
                    raise ValueError(f"invalid {key} in SSE event")
                sample[key] = event[key]
        if on_progress is not None and "prompt_progress" in sample:
            on_progress(sample["prompt_progress"])
        usage = sample.get("usage", usage)
        timings = sample.get("timings", timings)
        trace.append(sample)

        choices = event.get("choices", [])
        if not isinstance(choices, list) or len(choices) > 1:
            raise ValueError("expected a single-choice stream")
        if not choices:
            continue
        choice = choices[0]
        if not isinstance(choice, dict) or choice.get("index", 0) != 0:
            raise ValueError("invalid choice or unexpected choice index")
        if choice.get("finish_reason") is not None:
            finish = choice["finish_reason"]
            if finish == "error":
                raise ValueError(f"generation failed: {choice}")
        delta = choice.get("delta") or {}
        if not isinstance(delta, dict):
            raise ValueError("invalid SSE delta")
        for fragment in delta.get("tool_calls") or []:
            index = fragment["index"]
            if type(index) is not int or index < 0:
                raise ValueError("invalid streamed tool index")
            call = calls.setdefault(index, {"id": "", "type": "function",
                                            "function": {"name": "", "arguments": ""}})
            if fragment.get("type", "function") != "function":
                raise ValueError("unsupported streamed tool type")
            call["id"] += delta_text(fragment, "id")
            for key in ("name", "arguments"):
                call["function"][key] += delta_text(fragment.get("function") or {}, key)
            sample["tool_delta"] = True
        thought = delta_text(delta, "reasoning_content") or delta_text(delta, "reasoning")
        text = delta_text(delta, "content")
        if thought:
            reasoning.append(thought)
            sample["reasoning_chars"] = len(thought)
        if text:
            content.append(text)
            sample["content_chars"] = len(text)
            if emit:
                emit(text)
        if on_first_output is not None and (thought or text or sample.get("tool_delta")):
            on_first_output()
            on_first_output = None

    output = [s["at_ms"] for s in trace if "content_chars" in s or "reasoning_chars" in s or "tool_delta" in s]
    if not output:
        raise ValueError("stream contained no output deltas")
    if calls and (sorted(calls) != list(range(len(calls))) or
                  any(not c["id"] or not c["function"]["name"] for c in calls.values())):
        raise ValueError("incomplete streamed tool calls")
    client = {"first_data_ms": first_data, "elapsed_ms": at, "last_output_ms": output[-1]}
    for name, times in (
        ("output", output),
        ("reasoning", [s["at_ms"] for s in trace if "reasoning_chars" in s]),
        ("content", [s["at_ms"] for s in trace if "content_chars" in s]),
    ):
        client[f"first_{name}_ms"] = times[0] if times else None
        client[f"{name}_deltas"] = len(times)
        client[f"{name}_gap_ms"] = stats(b - a for a, b in zip(times, times[1:]))
    tokens = (usage or {}).get("completion_tokens")
    client["wall_completion_tps"] = (
        1000 * tokens / at if type(tokens) is int and tokens >= 0 and at > 0 else None
    )
    return {
        "response": response, "finish_reason": finish, "usage": usage,
        "server_timings": timings, "client": client, "trace": trace,
        "content": "".join(content), "reasoning": "".join(reasoning),
        "tool_calls": [calls[i] for i in sorted(calls)],
    }


def fetch(args, body, headers, on_first_output=None, on_progress=None):
    url = urlsplit(args.base_url)
    cls = http.client.HTTPSConnection if url.scheme == "https" else http.client.HTTPConnection
    conn = cls(url.hostname, url.port, timeout=args.timeout)

    def elapsed_ms():
        return (time.perf_counter_ns() - start) / 1_000_000

    def emit(text):
        print(text, end="", flush=True)

    try:
        start = time.perf_counter_ns()
        conn.request("POST", url.path.rstrip("/") + "/chat/completions", body, headers)
        with conn.getresponse() as res:
            headers_ms = elapsed_ms()
            if res.status != 200 or res.headers.get_content_type() != "text/event-stream":
                detail = res.read(2048).decode("utf-8", "replace")
                raise ValueError(f"expected HTTP 200 SSE, got {res.status} "
                                 f"{res.getheader('Content-Type')}: {detail}")
            run = read_stream(res, elapsed_ms, emit if args.chat else None, on_first_output, on_progress)
            run["client"]["headers_ms"] = headers_ms
            run["http_server"] = res.getheader("Server")
            run["request_id"] = res.getheader("x-request-id")
            return run
    finally:
        conn.close()


def parse_args(argv):
    p = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    p.add_argument("--base-url", default=DEFAULT_BASE, help=f"API root (default: {DEFAULT_BASE})")
    p.add_argument("--api-key-env", help="read bearer token from this environment variable")
    p.add_argument("--model", required=True, help="exact API model ID")
    source = p.add_mutually_exclusive_group(required=True)
    source.add_argument("--prompt")
    source.add_argument("--prompt-file", help="UTF-8 file or - for stdin")
    p.add_argument("--system")
    p.add_argument("--profile", choices=("magnitude", "openai"), default="magnitude",
                   help="openai omits Magnitude sampling and timing extensions")
    p.add_argument("--effort", "--reasoning-effort", choices=("high", "xhigh", "omit"),
                   help="default: high for magnitude, omit for openai")
    p.add_argument("--max-tokens", type=int, default=2048)
    p.add_argument("--seed", type=int)
    p.add_argument("--no-timings-per-token", action="store_true")
    p.add_argument("--timeout", type=float, default=600, help="socket timeout in seconds")
    p.add_argument("--warmup", type=int, default=0, help="unscored requests before runs")
    p.add_argument("--runs", type=int, default=1, help="scored requests")
    p.add_argument("--meta", metavar="KEY=VALUE", action="append", default=[],
                   help="repeatable experiment metadata")
    p.add_argument("--json", "--output", metavar="PATH", help="new report file or - for stdout")
    p.add_argument("--chat", action="store_true", help="stream one answer to stdout")
    p.add_argument("--dry-run", action="store_true", help="print request JSON without sending")
    args = p.parse_args(argv)
    url = urlsplit(args.base_url)
    if (url.scheme not in ("http", "https") or not url.hostname or url.username is not None
            or url.query or url.fragment):
        p.error("expected an HTTP(S) API root without credentials, query or fragment")
    if args.runs < 1 or args.warmup < 0 or args.max_tokens < 1:
        p.error("runs and max-tokens must be positive, warmup must be nonnegative")
    if not math.isfinite(args.timeout) or args.timeout <= 0:
        p.error("timeout must be finite and positive")
    if args.chat and (args.runs != 1 or args.warmup or args.json == "-"):
        p.error("--chat requires one run, no warmup, and stdout reserved for the answer")
    metadata = {}
    for item in args.meta:
        name, sep, value = item.partition("=")
        if not name or not sep or name in metadata:
            p.error("--meta requires unique KEY=VALUE entries")
        metadata[name] = value
    args.meta = metadata
    return args


def make_request(args):
    prompt = args.prompt
    if args.prompt_file is not None:
        data = (sys.stdin.buffer.read() if args.prompt_file == "-"
                else Path(args.prompt_file).read_bytes())
        prompt = data.decode("utf-8")
    if not prompt.strip() or not args.model.strip():
        raise ValueError("model and prompt must be nonempty")
    messages = []
    if args.system is not None:
        messages.append({"role": "system", "content": args.system})
    messages.append({"role": "user", "content": prompt})
    payload = {
        "model": args.model, "messages": messages, "stream": True,
        "stream_options": {"include_usage": True}, "max_tokens": args.max_tokens,
        "temperature": 1.0, "top_p": 0.95, "presence_penalty": 0.0, "frequency_penalty": 0.0,
    }
    if args.profile == "magnitude":
        payload.update(top_k=20, min_p=0.0, repetition_penalty=1.0)
        if not args.no_timings_per_token:
            payload["timings_per_token"] = True
    effort = args.effort or ("high" if args.profile == "magnitude" else "omit")
    if effort != "omit":
        payload["reasoning_effort"] = effort
    if args.seed is not None:
        payload["seed"] = args.seed
    return payload


def summarize(runs):
    scored = [r for r in runs if not r["warmup"]]
    summary = {k: stats(r["client"][k] for r in scored) for k in (
        "first_output_ms", "first_content_ms", "elapsed_ms", "wall_completion_tps")}
    for k in ("time_to_first_token_ms", "predicted_per_second", "predicted_per_token_ms"):
        summary["server_" + k] = stats((r["server_timings"] or {}).get(k) for r in scored)
    return summary


def fmt(value):
    return "-" if value is None else f"{value:.2f}"


def print_result(run):
    c = run["client"]
    s = run["server_timings"] or {}
    u = run["usage"] or {}
    gaps = c["output_gap_ms"]

    phase = "warmup" if run["warmup"] else "run"
    print(f"{phase} {run['index']} finish={run['finish_reason']} "
          f"tokens(prompt/completion)={u.get('prompt_tokens')}/{u.get('completion_tokens')} "
          f"chars(reasoning/content)={len(run['reasoning'])}/{len(run['content'])} "
          f"client_ms(first_output/first_content/total)={fmt(c['first_output_ms'])}/"
          f"{fmt(c['first_content_ms'])}/{fmt(c['elapsed_ms'])} "
          f"gaps_ms(p50/p95/p99;n)={fmt(gaps['p50'])}/{fmt(gaps['p95'])}/"
          f"{fmt(gaps['p99'])};{gaps['n']} wall_tok/s={fmt(c['wall_completion_tps'])} "
          f"server_ttft_ms={fmt(s.get('time_to_first_token_ms'))} "
          f"server_decode_tok/s={fmt(s.get('predicted_per_second'))} "
          f"server_ms/token={fmt(s.get('predicted_per_token_ms'))}", file=sys.stderr)


def execute(args):
    request = make_request(args)
    if args.dry_run:
        print(json.dumps(request, indent=2, ensure_ascii=False))
        return 0
    key = os.environ.get(args.api_key_env) if args.api_key_env else None
    if args.api_key_env and not key:
        raise ValueError(f"missing environment variable: {args.api_key_env}")
    body = json.dumps(request, ensure_ascii=False, separators=(",", ":")).encode()
    headers = {"Content-Type": "application/json", "Accept": "text/event-stream",
               "Connection": "close"}
    if args.profile == "magnitude":
        headers["Magnitude-Include-Progress"] = "true"
    report = {
        "schema_version": 1, "started_utc": utc_now(), "base_url": args.base_url,
        "profile": args.profile, "request": request, "request_sha256": hashlib.sha256(body).hexdigest(),
        "tool_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
        "python": platform.python_version(), "platform": platform.platform(), "metadata": args.meta,
        "headers": headers.copy(), "timeout_s": args.timeout, "chat": args.chat,
        "warmup_count": args.warmup, "run_count": args.runs, "runs": [], "complete": False,
    }
    if key:
        headers["Authorization"] = f"Bearer {key}"
    out = open(args.json, "x", encoding="utf-8") if args.json and args.json != "-" else None
    try:
        for i in range(args.warmup + args.runs):
            warmup = i < args.warmup
            started = utc_now()
            run = fetch(args, body, headers)
            run.update(warmup=warmup, index=i + 1 if warmup else i + 1 - args.warmup,
                       started_utc=started)
            report["runs"].append(run)
            if args.chat:
                print()
                if run["finish_reason"] != "stop" or not run["content"]:
                    print(f"finish={run['finish_reason']}, content chars={len(run['content'])}",
                          file=sys.stderr)
            else:
                print_result(run)
        report["complete"] = True
    finally:
        report["summary"] = summarize(report["runs"])
        if out:
            with out:
                json.dump(report, out, ensure_ascii=False, indent=2)
                out.write("\n")
        elif args.json == "-":
            print(json.dumps(report, ensure_ascii=False))
    if args.runs > 1:
        medians = " ".join(f"{k}={fmt(v['p50'])}" for k, v in report["summary"].items())
        print(f"measured medians: {medians}", file=sys.stderr)
    return 0


def main(argv=None):
    try:
        return execute(parse_args(argv))
    except (OSError, http.client.HTTPException, ValueError) as exc:
        print(f"chat_bench: {exc}", file=sys.stderr)
        return 1
    except KeyboardInterrupt:
        return 130


if __name__ == "__main__":
    sys.exit(main())
