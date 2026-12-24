#!/usr/bin/env python3
"""Run an isolated Magnitude 0.3.37 service against installed Qwen4 artifacts."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import shutil
import secrets
import signal
import socket
import subprocess
import sys
import tempfile
import time

MODEL = "hf:ISTA-DASLab/Qwen4-35B-A3B-GSQ-RCO-GGUF/Qwen4-35B-A3B-GSQ-RCO-IQ3_XXS-00001-of-00002.gguf"
REV = "97be0ad8caca2bdc547333da095d8551bc8019c2"


def prepare(home, ctx, draft):
    src = Path.home() / ".magnitude"
    cfg = json.loads((src / "config.json").read_text())
    model = cfg["models"]["added"][MODEL]
    if model["revision"] != REV:
        raise ValueError("unexpected installed revision")
    root = home / ".magnitude"
    root.mkdir(parents=True, mode=0o700)
    config = {"models": {"added": {MODEL: model}, "contexts": {MODEL: ctx},
                         "drafters": {MODEL: "none"} if draft == "none" else {}},
              "network": {"enabled": False, "requireApiKey": True, "allowedHosts": []},
              "memoryLimits": cfg["memoryLimits"]}
    (root / "config.json").write_text(json.dumps(config))
    for repo in ("models--ISTA-DASLab--Qwen4-35B-A3B-GSQ-RCO-GGUF", "models--magnitudedev--Qwen4-35B-A3B-GGUF"):
        old = src / "models/hub" / repo
        new = root / "models/hub" / repo
        shutil.copytree(old / "snapshots", new / "snapshots", symlinks=True)
        (new / "blobs").mkdir()
        for blob in (old / "blobs").iterdir():
            dst = new / "blobs" / blob.name
            if blob.suffix == ".integrity":
                shutil.copy2(blob, dst)
            elif blob.is_file() and not blob.is_symlink():
                dst.hardlink_to(blob)
    for kind in ("kernels", "indexes", "blobs"):
        shutil.copytree(src / "cache" / kind, root / "cache" / kind, symlinks=True)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("out", type=Path)
    p.add_argument("--ctx", type=int, default=8192)
    p.add_argument("--draft", choices=["none", "auto"], default="none")
    p.add_argument("--tokens", type=int, default=512)
    p.add_argument("--prompts", nargs="+", default=["bench/prompts/proof.txt"])
    a = p.parse_args()
    with socket.socket() as sock:
        sock.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
        sock.bind(("127.0.0.1", 10100))
        sock.listen()
    a.out.mkdir(mode=0o700, parents=True, exist_ok=False)
    with tempfile.TemporaryDirectory(dir=a.out.resolve()) as directory:
        run(a, Path(directory))


def run(a, home):
    prepare(home, a.ctx, a.draft)
    env = dict(os.environ, HOME=str(home), MAGNITUDE_NETWORK_KEY=secrets.token_urlsafe(32))
    with (a.out / "server.log").open("wb") as log:
        service = subprocess.Popen(["magnitude", "serve"], env=env, stdout=log,
                                   stderr=subprocess.STDOUT, start_new_session=True)
        try:
            deadline = time.monotonic() + 60
            while True:
                if service.poll() is not None or time.monotonic() >= deadline:
                    raise RuntimeError("isolated service failed; see server.log")
                try:
                    with socket.create_connection(("127.0.0.1",10100),timeout=2):
                        break
                except OSError:
                    pass
                time.sleep(.5)
            with (a.out / "load.json").open("wb") as f:
                subprocess.run(["magnitude", "models", "load", MODEL, "--json"], stdout=f,
                               env=env, check=True, timeout=240)
            for i, prompt in enumerate(a.prompts):
                report = a.out / f"{i}.json"
                subprocess.run([sys.executable, "tools/chat_bench.py", "--model", MODEL,
                                "--effort", "high", "--seed", "42", "--max-tokens", str(a.tokens),
                                "--api-key-env", "MAGNITUDE_NETWORK_KEY",
                                "--prompt-file", prompt, "--json", str(report),
                                "--meta", f"requested_ctx={a.ctx}", "--meta", f"requested_draft={a.draft}"],
                               env=env, check=True)
                with (a.out / "summary.jsonl").open("a") as summary:
                    print(json.dumps(compact(report)), file=summary)
            with (a.out / "models.json").open("wb") as f:
                subprocess.run(["magnitude", "models", "list", "--json"], stdout=f, env=env,
                               check=True, timeout=60)
            profile = served(a.out / "models.json")
            if profile["context"] != a.ctx or (a.draft == "none" and profile["method"] != "none"):
                raise RuntimeError(f"unexpected serving configuration: {profile}")
            (a.out / "served.json").write_text(json.dumps(profile, indent=2) + "\n")
        finally:
            if service.poll() is None:
                os.killpg(service.pid, signal.SIGTERM)
                try:
                    service.wait(timeout=30)
                except subprocess.TimeoutExpired:
                    os.killpg(service.pid, signal.SIGKILL)
                    service.wait()


def served(path):
    model, = [m for m in json.loads(path.read_text())["models"] if m["modelId"] == MODEL]
    state = model["servingState"]
    ref = ((model.get("drafter") or {}).get("reference") or {})
    return {"context": state["assessment"]["served"]["contextLength"],
            "method": (state.get("speculativeMethod") or {}).get("_tag", "none"),
            "draft_revision": ref.get("commit")}


def compact(report):
    data = json.loads(report.read_text())
    run, = data["runs"]
    timing = run["server_timings"]
    usage = run["usage"]
    meta = data["metadata"]
    if not data["complete"] or not timing or timing["predicted_n"] != usage["completion_tokens"]:
        raise ValueError("incomplete or inconsistent server measurements")
    if meta["requested_draft"] == "none" and timing.get("draft_n", 0):
        raise ValueError("server generated unexpected drafts")
    prompt = data["request"]["messages"][-1]["content"]
    return {**meta, "index": int(report.stem), "prompt_sha256": hashlib.sha256(prompt.encode()).hexdigest(),
            "usage": usage, "server_timings": timing, "finish_reason": run["finish_reason"],
            "client": {k: run["client"][k] for k in ("first_output_ms", "elapsed_ms", "wall_completion_tps")}}


if __name__ == "__main__":
    main()
