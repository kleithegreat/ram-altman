#!/usr/bin/env python3
"""Cross-check local long-agent records against server logs; emit compact JSONL."""
import argparse
import hashlib
import json
from pathlib import Path
import re
try:
    from bench.long_agent import advance, check_counts, digest, BUG, CASES, HOLDOUT, grade
except ModuleNotFoundError:
    from long_agent import advance, check_counts, digest, BUG, CASES, HOLDOUT, grade
from bench import gpu_meter


def _check_turns(path, record, turns, text, prompt, decode, turn_cache, first_idx_offset, check, warm_first):
    expected = ["lookup", "result", "follow"] + (["edit", "rewind"] if record.get("edit") else [])
    if any(t["turn"] == "retry" for t in turns):
        expected.insert(-1, "retry")
    if record["ok"]:
        check([t["turn"] for t in turns] == expected, "turn order")
    out_turns = []
    prefix_n = record["prefix"]["tokens"] if warm_first else 0
    for i, turn in enumerate(turns):
        t = turn["timings"]
        n = t["predicted_n"] - 1
        if record.get("response_audit"):
            name = f"s{turn['seed']}-{turn['turn']}.json" if warm_first else f"{turn['turn']}.json"
            response = json.loads((path / name).read_text())
            check(response["server_timings"] == t and response["finish_reason"] == turn["finish"], "saved response")
            check(digest(json.dumps([response[k] for k in ("reasoning", "content", "tool_calls")]))
                  == turn["response_sha256"], "response hash")
            if record["ok"]:
                ref_first = prefix_n if warm_first else (turns[0]["timings"]["prompt_n"] if i else 0)
                check_counts(response, t["prompt_n"] + t["cache_n"], ref_first, warm_first=warm_first)
                if turn["turn"] in ("edit", "retry"):
                    check(grade(response["content"], CASES + HOLDOUT, original=BUG) == turn["grade"], "sandbox replay")
                else:
                    advance(turn["turn"], response)
        p_idx = first_idx_offset + i
        if (record["ok"] or p_idx < min(len(prompt), len(decode))) and p_idx < min(len(prompt), len(decode)):
            check(abs(float(prompt[p_idx][0]) - t["prompt_ms"]) < .02 and int(prompt[p_idx][1]) == t["prompt_n"], "prefill")
            check(abs(float(decode[p_idx][0]) - t["predicted_ms"]) < .02 and int(decode[p_idx][1]) == n + 1, "decode")
            if n > 0 and t["predicted_ms"] > 0:
                check(abs(turn["committed_tps"] - 1000*n/t["predicted_ms"]) < 1e-6, "committed rate")
        if record["ok"]:
            check(turn["finish"] == ("tool_calls" if i == 0 else "stop"), "stop")
            if i == 0 and not warm_first:
                check(not t["cache_n"] and abs(t["prompt_n"] - record["target"]) <= 128, "fresh input")
            elif warm_first:
                check(t["cache_n"] >= .9 * prefix_n, "warm replay")
            else:
                check(t["cache_n"] >= .9 * turns[0]["timings"]["prompt_n"], "reuse")
            if turn["turn"] == "retry" or (turn["turn"] == "edit" and "retry" not in expected):
                check(turn["grade"]["cases"] == [True] * 11, "repair")
        part = {k: turn[k] for k in ("turn", "finish", "prompt_sha256", "response_sha256", "read_bytes",
                                    "major_faults", "swap_kib", "reasoning_chars", "content_chars", "grade", "load") if k in turn}
        part.update({k: t[k] for k in ("prompt_n", "cache_n", "prompt_ms", "predicted_n", "predicted_ms")})
        part.update({k: round(turn[k], 3) if turn[k] is not None else None
                     for k in ("first_ms", "visible_ms", "http_ms", "committed_tps")})
        part["gaps_ms"] = {k: round(v, 3) if v is not None else None for k, v in turn["gaps_ms"].items()}
        if p_idx < len(turn_cache) and (not record["ok"] or len(turn_cache) >= first_idx_offset + len(turns)):
            m = turn_cache[p_idx]
            part["moe_cache"] = dict(
                small_hits=int(m[0]), small_misses=int(m[1]), small_hit_pct=float(m[2]), small_up_mib=float(m[3]),
                pool_hit=int(m[4]), pool_read=int(m[5]), pool_read_mib=float(m[6]), pool_wait_per_read_us=float(m[7]),
                ring_slots=int(m[8]), prefetch=int(m[9]), prefetch_used=int(m[10]), prefetch_wasted=int(m[11]),
                prefetch_mib=float(m[12]), ra_ahead=int(m[13]), ra_late=int(m[14]), ra_miss=int(m[15]),
                ra_wait_ms=float(m[16]), borrow_fills=int(m[17]),
            )
            if m[18]:
                part["moe_cache"]["staged_down_mib"] = float(m[18])
        out_turns.append(part)
    return out_turns


def _base_row(path, record, text, raw, log, check):
    def number(pattern, cast=float, default=None):
        match = re.search(pattern, text)
        return cast(match[1]) if match else default

    releases = re.findall(r"stop processing: n_tokens = \d+, truncated = (\d+)", text)
    if record["ok"]:
        check(number(r"llama_context: n_ctx\s+= (\d+)", int) == record["context"], "capacity")
        check("K (q8_0)" in text and "V (q8_0)" in text, "KV")
        check(record["model_file"] in text, "GGUF")
    prompt = re.findall(r"prompt eval time\s*=\s*([\d.]+) ms / *(\d+) tokens", text)
    decode = re.findall(r"\|\s+eval time\s*=\s*([\d.]+) ms / *(\d+) tokens", text)
    turn_cache = re.findall(
        r"llama_moe_cache: turn: small hits=(\d+) misses=(\d+) \(([\d.]+)%\) up=([\d.]+)MiB"
        r" \| pool hit=(\d+) read=(\d+) \(([\d.]+)MiB, ([\d.]+)us/r\) ring=(\d+)"
        r" \| prefetch=(\d+) used=(\d+) wasted=(\d+) \(([\d.]+)MiB\)"
        r" \| ra ahead=(\d+) late=(\d+) miss=(\d+) wait=([\d.]+)ms"
        r" \| borrow_fills=(-?\d+)(?: staged_down=([\d.]+)MiB)?",
        text)
    row = {k: record[k] for k in ("model", "ok", "target", "context", "started", "command", "monitor", "gguf_template_sha256",
                                 "fixture", "revision", "model_file", "template_sha256", "sampling", "cpu_rapl_limits_w",
                                 "ready_s", "cache", "kv", "speculation", "ple", "failure", "mode", "prefix") if k in record}
    row.update(label=path.name, log_sha256=hashlib.sha256(log).hexdigest(),
               record_sha256=hashlib.sha256(raw).hexdigest(), releases=releases,
               width=number(r"llama_context: n_ubatch\s+= (\d+)", int),
               pool_gib=number(r"pinned host pool of ([\d.]+) GiB"),
               cache_mib=number(r"CUDA0 MoE cache size =\s*([\d.]+) MiB"),
               compute_mib=number(r"CUDA0 compute buffer size =\s*([\d.]+) MiB"),
               borrowed_slots=[int(x) for x in re.findall(r"borrow_create: CUDA0: moved .*?, (\d+) slots", text)],
               small_hit_pct=number(r"ubatch <= 8: .*?hit rate = ([\d.]+)%"),
               small_upload_mib=number(r"ubatch <= 8: .*?uploaded = ([\d.]+) MiB"),
               wait_per_read_us=number(r"([\d.]+) us of waiting per read"), turns=[])
    if "power_limit_w" in record:
        samples = (path / "gpu.csv").read_bytes()
        row["gpu"] = gpu_meter.summary(samples.decode().splitlines(), record["power_limit_w"])
        row["gpu"]["sha256"] = hashlib.sha256(samples).hexdigest()
        check(row["gpu"]["limit_w"] == record["power_limit_w"], "power limit")
        if record.get("cpu_power"):
            samples = (path / "cpu.csv").read_bytes()
            row["cpu"] = gpu_meter.cpu_summary(samples.decode().splitlines())
            row["cpu"]["sha256"] = hashlib.sha256(samples).hexdigest()
        row["policy"] = [line for line in text.splitlines() if line.startswith("ram: ")]
        if record["ok"]:
            check(any(line.startswith("ram: vram ") and line in record["policy"] for line in row["policy"]), "VRAM decision")
    return row, releases, prompt, decode, turn_cache


def report_warm(path, record, text, raw, log):
    def check(ok, field):
        if not ok:
            raise ValueError(f"{path}: inconsistent {field}")

    base, releases, prompt, decode, turn_cache = _base_row(path, record, text, raw, log, check)
    prefix_evals = 1 if record.get("prefix", {}).get("mode") == "cold_import" else 0
    total_turns = sum(len(entry["turns"]) for entry in record["seeds"])
    if record["ok"]:
        check(releases == ["0"] * (prefix_evals + total_turns), "slot releases")
        check(len(prompt) == prefix_evals + total_turns, "prefill timing count")
        check(len(decode) == prefix_evals + total_turns or len(decode) == total_turns, "decode timing count")
        if turn_cache:
            check(len(turn_cache) == prefix_evals + total_turns, "turn cache stats count")
    decode_offset = len(decode) - total_turns
    rows = []
    offset = prefix_evals
    for entry in record["seeds"]:
        seed = entry["seed"]
        turns = [dict(t, seed=seed) for t in entry["turns"]]
        row = dict(base)
        row["label"] = f"{path.name}-s{seed}"
        row["sampling"] = dict(entry["sampling"])
        row["mode"] = "warm_multi_seed"
        # Align decode array when n_predict=0 prefix import emits no eval time line.
        p_slice = prompt
        d_slice = ([("0", "0")] * (offset - decode_offset) + decode) if decode_offset < offset else decode
        row["turns"] = _check_turns(path, record, turns, text, p_slice, d_slice, turn_cache, offset, check, warm_first=True)
        rows.append(row)
        offset += len(turns)
    return rows


def report(path):
    raw = (path / "record.json").read_bytes()
    record = json.loads(raw)
    log = (path / "server.log").read_bytes()
    text = log.decode(errors="replace")

    def check(ok, field):
        if not ok:
            raise ValueError(f"{path}: inconsistent {field}")

    if record.get("mode") == "warm_multi_seed":
        rows = report_warm(path, record, text, raw, log)
        return rows[0]

    base, releases, prompt, decode, turn_cache = _base_row(path, record, text, raw, log, check)
    turns = record["turns"]
    if record["ok"]:
        check(releases == ["0"] * len(turns), "slot releases")
        check(len(prompt) == len(decode) == len(turns), "timing count")
        if turn_cache:
            check(len(turn_cache) == len(turns), "turn cache stats count")
    base["turns"] = _check_turns(path, record, turns, text, prompt, decode, turn_cache, 0, check, warm_first=False)
    return base


def report_rows(path):
    raw = (path / "record.json").read_bytes()
    record = json.loads(raw)
    if record.get("mode") == "warm_multi_seed":
        log = (path / "server.log").read_bytes()
        return report_warm(path, record, log.decode(errors="replace"), raw, log)
    return [report(path)]


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("sessions", type=Path, nargs="+")
    for path in parser.parse_args().sessions:
        for row in report_rows(path):
            print(json.dumps(row, separators=(",", ":")))
