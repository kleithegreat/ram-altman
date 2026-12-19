#!/usr/bin/env python3
"""Reconcile the staging, memory and rebuild results with local run artifacts (docs/tuning.md)."""
import array
import hashlib
import json
import math
from pathlib import Path
import statistics
import subprocess
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "tools"))
from compare import compare, sampling_delta


def check(ok, where):
    if not ok:
        raise ValueError(f"evidence mismatch: {where}")


def digest(data):
    return hashlib.sha256(data).hexdigest()


def id_hash(ids):
    return digest(json.dumps(ids, separators=(",", ":")).encode())


def read(path):
    return json.loads(path.read_bytes())


def rows(path):
    return [json.loads(line) for line in path.read_bytes().splitlines()]


def artifacts(name, n):
    if name.startswith("stage-"):
        second = name == "stage-cupti" and n >= 4
        return Path("build", name + ("-d3" if second else "")), n - 4 if second else n, {}
    scopes = ("budget-infinity", "budget-10G", "budget-8G")
    scope = Path("build", "budget-letter-10G" if name == "budget-letter" else scopes[n // 4])
    order = f"r{n % 4}-p{(0, 10, 10, 0)[n % 4]}"
    events = dict(line.split() for line in (scope / "memory.events").read_text().splitlines())
    extra = dict(order=order, memory_max=(scope / "memory.max").read_text().strip(),
                 scope_memory_peak=int((scope / "memory.peak").read_text()),
                 scope_memory_events={k: int(v) for k, v in events.items()})
    return scope / order, 0, extra


def audit_runs():
    prompts = {}
    for name in ("code", "prose", "math", "sql"):
        prompt = Path(f"bench/{name}.txt").read_bytes()
        rendered = subprocess.check_output(["result/bin/qwen", "--merge-effort", "--render"],
                                           input=prompt, stderr=subprocess.DEVNULL)
        prompts[name] = digest(prompt), id_hash(json.loads(rendered)["ids"])
    groups = {}
    sizes = {"stage-code-plain": 6, "stage-code-d3": 6, "stage-letter": 8, "stage-math": 4,
             "stage-sql": 4, "stage-cupti": 7, "budget-code": 12, "budget-letter": 4}
    for name, size in sizes.items():
        published = rows(Path(f"results/{name}.jsonl"))
        check(len(published) == size, name)
        prompt = {"stage-math": "math", "stage-sql": "sql", "stage-letter": "prose",
                  "budget-letter": "prose"}.get(name, "code")
        for n, r in enumerate(published):
            directory, i, extra = artifacts(name, n)
            path = directory / f"{i}.json"
            check(r == rows(directory / "summary.jsonl")[i] | extra, path)
            raw = read(path)
            ids = raw.pop("generated_ids")
            gaps = raw.pop("decode_gaps_s")
            log = path.with_suffix(".log").read_text()
            logged = [json.loads(line) for line in log.splitlines() if line.startswith("{")]
            check(raw.items() <= r.items() and raw in logged, path)
            check("97be0ad8" in log and "ngram-Q8_0.gguf" in log and "lazy read enabled" in log, path)
            check(r["merge_effort"] and r["effort"] == "high" and r["ctx"] == 8192 and r["gpu"]
                  and not r["greedy"] and r["demand"] and r["cpu_share"] == 0, path)
            check(r["seed"] == {"code": 42, "prose": 101, "math": 211, "sql": 223}[prompt], path)
            check(r["finish_reason"] == ("eog" if prompt in ("math", "prose") else "length"), path)
            check(r["gpu_expert_layers"] == (10 if extra.get("order", "").endswith("-p10") else 0), path)
            check(r["cache_mib"] == (2700 if r["gpu_expert_layers"] else 4806 if r["depth"] else 5856), path)
            check((r["draft"], r["depth"]) == {"plain": ("none", 0), "dflash2:3": ("dflash2", 3)}[r["plan"]], path)
            check(("build/prepared.gguf" in log) == bool(r["depth"]), path)
            check((r["prompt_sha256"], r["prompt_ids_sha256"]) == prompts[prompt], path)
            check(len(ids) == r["generated"] == len(gaps)+1 and id_hash(ids) == r["output_sha256"], path)
            check(ids.count(248069) == r["close_think"], path)
            if r["close_think"] == 1:
                check(r["answer_tokens"] == len(ids)-ids.index(248069)-1, path)
            check(r["wall_s"] >= r["elapsed_s"]+r["init_s"] and
                  r["elapsed_s"] >= r["ttft_s"]+math.fsum(gaps), path)
            check(math.isclose(len(gaps)/math.fsum(gaps), r["decode_tps"], rel_tol=1e-12), path)
            q = statistics.quantiles(gaps, n=100, method="inclusive")
            for k in (50, 95, 99):
                check(q[k-1]*1000 == r[f"p{k}_ms"], path)
            s = r["staging"]
            staged = r["label"].endswith("@64")
            check(s["mib"] == (64 if staged else 0) and s["decode"]["wraps"] == 0, path)
            evidence = [ids]
            for phase in ("decode", "total"):
                stats = s[phase]
                check(stats["direct_bytes" if staged else "staged_bytes"] == 0, path)
                evidence.extend([stats["copies"], stats["direct_bytes"]+stats["staged_bytes"]])
            check(evidence[-1] > 0 and abs(evidence[-1]/2**20 - r["process_ubatch_le8"]["uploaded_mib"]) <= .005, path)
            key = prompt, r["plan"], r["gpu_expert_layers"], len(ids)
            check(groups.setdefault(key, evidence) == evidence, path)
            if prompt in ("code", "prose"):
                refs = {"code": ("place-0/0", "place-0/2"), "prose": ("letter-0/1", "letter-0/0")}
                ref = refs[prompt][bool(r["depth"])]
                check(ids == read(Path(f"build/{ref}.json"))["generated_ids"][:len(ids)], path)
        print(f"{name}: {size} rows OK", flush=True)


def audit_logits():
    root = Path("build/forced-rebuild")
    summary = read(Path("results/forced-rebuild.json"))
    plain = (root / "0.bin").read_bytes()
    check(len(plain) == 64*248320*4 and digest(plain) == summary["plain_sha256"], root)
    check(len(summary["runs"]) == 5, root)
    for i, ref in enumerate(("force-cache/0", "forced-boundary-0/0", "forced-boundary-0/2", "forced-rebuild/4")):
        check((root / f"{i}.bin").read_bytes() == Path(f"build/{ref}.bin").read_bytes(), ref)
    for i, run in enumerate(summary["runs"], 1):
        path = root / f"{i}.bin"
        data = path.read_bytes()
        check(len(data) == len(plain) and digest(data) == run["logits_sha256"], path)
        check(f"forced rows={run['rows']} rollbacks={run['rollbacks']}" in path.with_suffix(".log").read_text(), path)
        if i == 4:
            continue
        kl, tv, flips, changed = [], [], [], 0
        for step in range(64):
            sl = slice(step*248320*4, (step+1)*248320*4)
            x, y = (array.array("f", buf[sl]) for buf in (plain, data))
            a, b = compare(x, y), sampling_delta(x, y)
            if a["top1"][0] != a["top1"][1]:
                flips.append({"step": step, "ids": a["top1"]})
            kl.append(a["kl_nats"])
            tv.append(b["filtered_tv"])
            changed += b["support_changed"]
        check(run["top1_changes"] == flips and run["support_changes"] == changed, path)
        check(run["steps_filtered_tv_over_0_05"] == [j for j, v in enumerate(tv) if v > .05], path)
        for key, values in (("kl_nats", kl), ("filtered_tv", tv)):
            check(statistics.mean(values) == run["mean_"+key] and max(values) == run["max_"+key], path)
    print("forced-rebuild: 6 dumps and 4 distribution comparisons OK")


if __name__ == "__main__":
    audit_runs()
    audit_logits()
