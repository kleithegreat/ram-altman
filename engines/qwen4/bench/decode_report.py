#!/usr/bin/env python3
"""Audit saved engines/qwen4/bench/serve_decode.py sessions offline; print one JSON line each. See docs/archive/serving.md."""
import argparse
import hashlib
import json
from pathlib import Path
import re
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[3]))
from engines.qwen4.bench.parallel_bench import configuration, events, verify_turn
from engines.qwen4.bench.serve_agent import digest
from engines.qwen4.bench.serve_decode import TASKS
from bench.serve_memory import delta

FILES = sorted([f"{i}.json" for i in range(len(TASKS))] + ["meta.json"])
NEUTRAL = dict(temperature=1, top_k=20, min_p=0, typical_p=1, top_n_sigma=-1, repeat_penalty=1, presence_penalty=0,
               frequency_penalty=0, dry_multiplier=0, xtc_probability=0, mirostat=0, ignore_eos=False, n_probs=0,
               dynatemp_range=0, logit_bias=[], grammar="", backend_sampling=False)


def profile(path, log, ids, check, routed_layers):
    samples = [list(map(int, s.split())) for s in re.findall(r"^probe: sample (.*)$", log, re.M)]
    check([s[0] for s in samples] == [t for _, tokens in ids for t in tokens], "probe sample IDs")
    n = len(ids[0][1])
    warm = [s[1:] for i, s in enumerate(samples) if i >= n and i % n]
    fields = ("sampling_ns", "router_reads", "read_ns", "read_sync_ns", "fill_bytes", "fill_ns", "map_ns", "other_sync_ns")
    check(0 < routed_layers <= 40 and all(len(s) == len(fields) and s[1] == routed_layers and min(s) >= 0
                                         for s in warm), "probe decode counts")
    result = dict(steps=len(warm), **dict(zip(fields, map(sum, zip(*warm)))))
    if "probe: logits" in log:
        rows = re.findall(r"^probe: logits (\d+)$", log, re.M)
        check(rows == ["248320"]*len(samples), "logit rows")
        with (path / "logits.bin").open("rb") as f:
            check(f.seek(0, 2) == len(samples)*248320*4, "logit bytes")
            f.seek(0)
            result["logits_sha256"] = hashlib.file_digest(f, "sha256").hexdigest()
    if "probe: cupti" in log:
        data, = re.findall(r"^probe: cupti (.+)$", log, re.M)
        trace = json.loads(data)
        wait = trace["pre_router"]
        covered = wait["ns"] - wait["uncovered_ns"]
        check(n == 256 and wait["count"] == 64*routed_layers and 0 < wait["ns"] <= trace["window_ns"]
              and 0 < wait["kernel_ns"] <= covered <= min(wait["ns"], trace["busy_ns"])
              and covered <= sum(wait[k+"_ns"] for k in ("kernel", "h2d", "d2h", "other_copy")) + wait.get("memset_ns", 0),
              "pre-router activity")
        for kernel in trace["top_kernels"]:
            if "launches" in kernel:
                launches = kernel["launches"]
                check(all(len(s["grid"]) == len(s["block"]) == 3 and min(s["grid"] + s["block"]) > 0
                          and s["calls"] > 0 and s["ns"] >= 0 for s in launches)
                      and all(sum(s[key] for s in launches) == kernel[key] for key in ("calls", "ns")),
                      "kernel launch totals")
        result["cupti"] = trace
    return result


def report(path):
    def check(ok, message):
        if not ok:
            raise ValueError(f"{path}: {message}")

    meta = json.loads((path / "meta.json").read_bytes())
    props, tokens, cmd = meta["props"], meta["tokens"], meta["command"]
    log = (path / "server.log").read_text()
    check(sorted(p.name for p in path.glob("*.json")) == FILES and props["total_slots"] == 1, "request files")
    check(("static=manual" in log) == ("--n-cpu-moe" in cmd), "placement")
    placement = "manual" if "--n-cpu-moe" in cmd else "auto"
    if "--decode" in cmd:
        fast = "ram: decode placement, dynamic expert cache" in log
        check(fast != ("ram: decode fallback" in log), "decode mode")
        placement = "decode" if fast else "fallback"
    row = dict(session=path.name, placement=placement, tokens=tokens,
               ready_s=round(meta["ready_s"], 3), **configuration(path, props, log, check, cmd),
               available_kib=meta["initial"]["available_kib"],
               settings=dict(effort="high", temperature=1, top_k=20, top_p=.95, min_p=0, speculative="none", cache_prompt=False))
    if placement == "decode":
        check(row["static"] == 0 and row["cache_mib"] >= 3800, "decode budget")
    releases, evals = events(log, check)
    check(len(releases) == len(TASKS), "release count")
    ids, requests, previous = [], [], meta["initial"]
    for i, (task, seed) in enumerate(TASKS):
        label = f"{i} {task}"
        rec = json.loads((path / f"{i}.json").read_bytes())
        body, r = rec["request"], rec["response"]
        t, g, prompt, out = r["timings"], r["generation_settings"], body["prompt"], r["tokens"]
        text = Path(f"bench/prompts/{task}.txt").read_text()
        rendered = ("<|im_start|>system\nReasoning effort is set to high.<|im_end|>\n"
                    f"<|im_start|>user\n{text}<|im_end|>\n<|im_start|>assistant\n<think>")
        check(r["prompt"] == rendered, f"{label} template")
        check(body == dict(prompt=prompt, seed=seed, n_predict=tokens, temperature=1, top_k=20, top_p=.95, min_p=0,
                           cache_prompt=False, return_tokens=True), f"{label} request")
        check(g["seed"] == seed and g["n_predict"] == tokens and abs(g["top_p"] - .95) < 1e-6
              and g["speculative.types"] == "none" and all(g[k] == v for k, v in NEUTRAL.items()), f"{label} settings")
        check(r["id_slot"] == 0 and r["truncated"] is False and r["stop_type"] == "limit" and t["cache_n"] == 0
              and t["prompt_n"] == r["tokens_evaluated"] == len(prompt) > 0
              and tokens == t["predicted_n"] == r["tokens_predicted"] == len(out) >= 2
              and r["tokens_cached"] == len(prompt) + tokens - 1
              and all(type(x) is int for x in prompt + out), f"{label} counts")
        usage = dict(completion_tokens=r["tokens_predicted"], prompt_tokens=r["tokens_evaluated"],
                     prompt_tokens_details=dict(cached_tokens=0))
        verify_turn(check, label, 0, dict(server_timings=t, usage=usage), releases[i:i+1], evals[2*i:2*i+2])
        check(t["predicted_ms"] > 0 and t["prompt_ms"] + t["predicted_ms"] <= 1000*rec["elapsed_s"], f"{label} elapsed")
        delta(previous, rec["before"])  # same server process, counters in request order
        io, previous = delta(rec["before"], rec["after"]), rec["after"]
        ids.append((prompt, out))
        requests.append(dict(task=task, seed=seed, elapsed_s=round(rec["elapsed_s"], 3), prompt_ms=t["prompt_ms"],
                             predicted_ms=t["predicted_ms"], prompt_n=t["prompt_n"], predicted_n=t["predicted_n"],
                             request_sha256=digest(json.dumps(body, sort_keys=True).encode()),
                             tokens_sha256=digest(json.dumps(out).encode()), swap_kib=previous["swap_kib"], **io))
    check(ids[0] == ids[3], "code requests differ in prompt or generated IDs")
    if (path / "backend.sha256").exists():
        row["backend_sha256"] = (path / "backend.sha256").read_text().strip()
        check(re.fullmatch("[0-9a-f]{64}", row["backend_sha256"]), "backend digest")
    if "probe:" in log:
        row["probe"] = profile(path, log, ids, check, 40 - row["static"])
    tail = requests[1:]
    row["requests"] = requests
    row["decode_tps"] = 1000*sum(x["predicted_n"]-1 for x in tail)/sum(x["predicted_ms"] for x in tail)
    return row, ids


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("sessions", type=Path, nargs="+")
    rows = [report(path) for path in p.parse_args().sessions]
    first, reference = rows[0]
    for row, ids in rows[1:]:
        if row.get("probe", {}).get("logits_sha256") != first.get("probe", {}).get("logits_sha256"):
            raise ValueError(f"{row['session']}: missing or different logits vs {first['session']}")
        for i, ((prompt, out), (prompt0, out0)) in enumerate(zip(ids, reference)):
            if prompt != prompt0 or out != out0:
                part = "prompt" if prompt != prompt0 else "generated"
                raise ValueError(f"{row['session']}: {part} IDs at {i} differ from {first['session']}")
    for row, _ in rows:
        print(json.dumps(row, separators=(",", ":")))


if __name__ == "__main__":
    main()
