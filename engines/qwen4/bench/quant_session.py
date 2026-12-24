#!/usr/bin/env python3
"""One plain, two-question quantization trial, or offline audit of the saved session. See docs/host32.md."""
import argparse
import json
import os
from pathlib import Path
import re
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[3]))
from engines.qwen4.bench.long_decode import committed_tps, digest, launch_server
from bench.residency import residency
from bench.serve_memory import delta, snapshot
from tools.chat_bench import fetch

TASKS = ("math", "code")


def payload(task):
    prompt = Path(f"bench/prompts/{task}.txt").read_text()
    return dict(model="qwen4", messages=[dict(role="user", content=prompt)], stream=True,
                stream_options=dict(include_usage=True), cache_prompt=False, seed=42, max_tokens=8192,
                temperature=1.0, top_p=.95, top_k=20, min_p=0.0, reasoning_effort="high")


def body(req):
    return json.dumps(req, ensure_ascii=False, separators=(",", ":")).encode()


def run(args):
    model, ple = Path(os.environ["MODEL"]), Path(os.environ["PLE"])
    layout = json.loads(args.layout.read_bytes())
    args.out.mkdir(parents=True, exist_ok=False)
    args.options = ["--n-cpu-moe", "40", "--moe-cache-mib", str(args.cache_mib), "--fit-target", "896"]
    host = {"prelaunch": residency(layout, model, ple)}
    with launch_server(args) as (root, pid, props, cmd, ready):
        if not Path(props["model_path"]).samefile(model):
            raise ValueError("server model differs from MODEL")
        args.base_url, args.chat, args.timeout = root + "/v1", False, 1800
        meta = dict(command=cmd, props=props, ready_s=ready, host=host)
        (args.out / "meta.json").write_text(json.dumps(meta))
        for task in TASKS:
            raw = dict(request=payload(task), before=snapshot(pid), start_cache=residency(layout, model, ple))
            raw["run"] = fetch(args, body(raw["request"]), {"Content-Type": "application/json", "Accept": "text/event-stream"})
            raw.update(after=snapshot(pid), end_cache=residency(layout, model, ple))
            (args.out / f"{task}.json").write_text(json.dumps(raw))


def audit(path):
    meta = json.loads((path / "meta.json").read_bytes())
    props, cmd = meta["props"], meta["command"]
    log = (path / "server.log").read_text()
    settings = props["default_generation_settings"]
    if (settings["params"]["speculative.types"] != "none" or props["total_slots"] != 1
            or "ctx=65536 K=f16 V=f16 static=manual" not in log or "batch=256 ubatch=256" not in log
            or "probe:" in log or "ram_staging:" in log or "readahead=auto" not in log
            or cmd[cmd.index("--n-cpu-moe")+1] != "40"):
        raise ValueError(f"{path}: unexpected configuration")
    (cache, projected), = re.findall(r"ram: expert cache=(\d+) MiB, projected total=(\d+) MiB", log)
    uploads, = re.findall(r"ram: demand=1 layers=\d+ uploads=(\d+) bytes", log)
    backend = (path / "backend.sha256").read_text().strip()
    if cache != cmd[cmd.index("--moe-cache-mib")+1] or not re.fullmatch(r"[0-9a-f]{64}", backend):
        raise ValueError(f"{path}: cache or backend")
    releases = re.findall(r"stop processing: n_tokens = (\d+), truncated = (\d+)", log)
    evals = re.findall(r"\|\s+eval time =\s+([\d.]+) ms /\s+(\d+) tokens", log)
    requests = []
    previous = None
    for task, release, (ms, n) in zip(TASKS, releases, evals, strict=True):
        raw = json.loads((path / f"{task}.json").read_bytes())
        result = raw["run"]
        t, u, client = result["server_timings"], result["usage"], result["client"]
        if (raw["request"] != payload(task) or t["cache_n"] or u["prompt_tokens_details"]["cached_tokens"]
                or t["prompt_n"] != u["prompt_tokens"] or t["predicted_n"] != u["completion_tokens"]
                or release != (str(u["total_tokens"] - 1), "0") or int(n) != t["predicted_n"]
                or abs(float(ms) - t["predicted_ms"]) > .0051 or result["finish_reason"] != "stop"
                or not result["reasoning"] or not result["content"] or result["tool_calls"]):
            raise ValueError(f"{path}/{task}: request, timing or completion mismatch")
        if previous:
            delta(previous, raw["before"])
        previous = raw["after"]
        requests.append(dict(task=task, request_sha256=digest(body(raw["request"])),
                             text_sha256=digest(json.dumps([result["reasoning"], result["content"]]).encode()),
                             prompt_n=t["prompt_n"], cache_n=t["cache_n"], prompt_ms=t["prompt_ms"],
                             predicted_n=t["predicted_n"], predicted_ms=t["predicted_ms"], committed_tps=committed_tps(t),
                             reasoning_chars=len(result["reasoning"]), content_chars=len(result["content"]),
                             finish=result["finish_reason"], elapsed_ms=client["elapsed_ms"],
                             first_content_ms=client["first_content_ms"], first_output_ms=client["first_output_ms"],
                             end_cache=raw["end_cache"], **delta(raw["before"], previous)))
    model = Path(props["model_path"])
    return dict(arm=path.name, revision=model.parent.name if re.fullmatch("[0-9a-f]{40}", model.parent.name) else None,
                build=props["build_info"], model=model.name, template_sha256=digest(props["chat_template"].encode()),
                backend_sha256=backend, static=0, cache_mib=int(cache),
                projected_mib=int(projected), ready_s=meta["ready_s"], host=meta["host"], uploads_bytes=int(uploads),
                requests=requests)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("out", type=Path)
    parser.add_argument("--server", default="build/server/bin/ram-server")
    parser.add_argument("--port", type=int, default=18081)
    parser.add_argument("--cache-mib", type=int)
    parser.add_argument("--layout", type=Path)
    parser.add_argument("--audit", action="store_true")
    args = parser.parse_args()
    if not args.audit:
        if not args.cache_mib or not args.layout or not all(os.getenv(k) for k in ("MODEL", "PLE", "GGML_BACKEND_PATH")):
            parser.error("set MODEL, PLE and GGML_BACKEND_PATH and supply --cache-mib and --layout")
        run(args)
    print(json.dumps(audit(args.out), separators=(",", ":")))
