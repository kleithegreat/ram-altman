"""Pinned repository tool transcript and answer checks for bench/serve_agent.py."""
import hashlib
import json
import subprocess

if __package__:
    from .turn_cases import CASES
else:
    from turn_cases import CASES

REVISION = "e792e7afcebee4a20c6cd62ef9adcb22706ad144"
FILES = """bench/hardware.cu bench/cpu.cpp bench/paired.py bench/pairs_report.py
bench/agent_report.py bench/audit_server.py bench/pressure.sh bench/serve_agent.py
bench/serve_context.py bench/serve_ids.py bench/serve_memory.py bench/serve_smoke.py
bench/sweep.py flake.nix src/dflash.patch src/dot.cpp src/main.cpp src/moe.patch
src/prepare.cpp src/profile.hpp src/server.cpp src/spec.hpp src/staging.cpp src/staging.hpp
tests/test_chat_bench.py tools/chat_bench.py tools/compare.py tools/model-paths.sh
tools/qwen tools/replay.py tools/serve""".split()
EXTRA = "bench/storage.py"
ANSWERS = {"repo": [9, 18080, 600], "tool": 3, "follow": 42, "edit": 16, "repeat": 16, "rewind": 8}
CODE_LIMIT = 8192
CODE = """Write a standalone Python 3.11 module for our benchmark reports. Return only Python
source, no markdown, tools or test runner. Use only the standard library. Implement
summarize(turns), taking a list of dictionaries. Each has session (string), prompt_n,
cache_n and predicted_n (nonnegative integer counts), predicted_ms (nonnegative float),
first_output_ms (nonnegative float or None) and optionally warmup (bool, default False).
Ignore warmup rows entirely. Return a dict keyed by session, with exactly these fields
per measured session:
- turns: measured row count
- reuse: sum(cache_n) divided by sum(prompt_n + cache_n), None for zero denominator
- decode_tps: pooled committed decode tokens per second; include only rows with
  predicted_n > 1 AND predicted_ms > 0 in both sums. Each contributes predicted_n - 1
  tokens and predicted_ms milliseconds. None if no eligible rows.
- p95_ms: discard None first_output_ms values, sort, then linearly interpolate at
  zero-based index 0.95*(n-1); None if no values.
Sessions may be interleaved. Do not round. Include type hints and document the metrics."""


def load():
    return {name: subprocess.check_output(["git", "show", f"{REVISION}:{name}"]).decode()
            for name in [*FILES, EXTRA]}


def fingerprint(files):
    return hashlib.sha256(json.dumps(files, sort_keys=True).encode()).hexdigest()


def read_call(path, text, index):
    fn = dict(name="read_file", arguments=json.dumps({"path": path}))
    call = dict(id=f"call_{index:03d}", type="function", function=fn)
    return [dict(role="assistant", content="", tool_calls=[call]),
            dict(role="tool", tool_call_id=call["id"], content=text)]


def user(text):
    return dict(role="user", content=text)


def correct(label, content):
    try:
        value = json.loads(content)
    except ValueError:
        return False
    return json.dumps(value) == json.dumps(ANSWERS[label])


def strategy(mode, result):
    cases, fenced = result["cases"], result["fenced"]
    if (mode not in ("feedback", "review", "edit", "auto") or type(fenced) is not bool or not isinstance(cases, list)
            or len(cases) != len(CASES) or not all(type(ok) is bool for ok in cases)):
        raise ValueError("invalid repair mode or test results")
    if mode == "auto":
        mode = "edit" if cases.count(False) <= 1 else "feedback"
    if all(cases) and (not fenced or mode == "edit"):
        return "extract" if fenced else "accept"
    return mode


def repair_prompt(mode, result):
    mode = strategy(mode, result)
    if mode in ("accept", "extract"):
        return None
    cases, fenced = result["cases"], result["fenced"]
    lines = ["Review your previous module and correct any errors."]
    if mode != "review":
        lines.append(f"Local tests: {sum(cases)}/{len(cases)} passed.")
        for ok, (rows, expected) in zip(cases, CASES):
            if not ok:
                lines.append(f"FAILED: summarize({rows!r}) should return {expected!r}.")
        if fenced and mode != "edit":
            lines.append("FAILED: the source was wrapped in Markdown fences.")
    if mode == "edit":
        lines.append('The harness removes outer Markdown fences. Return only one JSON object with string keys '
                     '"old" and "new". Copy one unique exact substring from the Python source into "old" and '
                     'its corrected replacement into "new". Keep the edit minimal. No Markdown, explanation or tools.')
    else:
        lines.append("Return the entire corrected Python module as raw source only. No Markdown, explanation or tools.")
    return "\n".join(lines)


class RepairLimit(ValueError):
    """The repair reached its token cap before a complete answer."""


def conversation(files, ask, code=False, repair=None, grade=None):
    history = [user("Read the benchmark, build, inference and client files in this checkout "
                    "for a review of the runtime defaults. Do not run any code.")]
    for i, path in enumerate(FILES):
        history.extend(read_call(path, files[path], i))
    history += [dict(role="assistant", content="I have the source files."),
                user("Using those files, give the value of trials in bench/hardware.cu, the default "
                     "p.port in src/server.cpp, and the default --timeout in tools/chat_bench.py, "
                     "in that order. Reply with only a JSON array of three integers. No more tools.")]

    def answer(label, messages):
        msg, finish = ask(label, messages)
        if finish != "stop" or "tool_calls" in msg or not correct(label, msg["content"]):
            raise ValueError(f"{label}: expected {ANSWERS[label]} and natural stop")
        return msg

    history.append(answer("repo", history))
    result = read_call(EXTRA, files[EXTRA], len(FILES))

    def storage(question):
        return history + [user("Read bench/storage.py. " + question + " Reply with only the integer.")] + result

    tool = storage("What is the fio --runtime in seconds?")
    tool.append(answer("tool", tool))
    for label, question in (("follow", "What is fio's --randseed?"),
                            ("edit", "What is the largest iodepth tested for 4k random reads?"),
                            ("repeat", "What is the largest iodepth tested for 4k random reads?")):
        answer(label, tool + [user(f"In that same file, {question} Reply with only the integer. No tools.")])
    branch = storage("What iodepth does the sequential read use?")
    rewind = answer("rewind", branch)
    if not code:
        return
    history = branch + [rewind, user(CODE)]
    for label in ("code", "repair"):
        msg, finish = ask(label, history)
        if label == "repair" and finish == "length":
            raise RepairLimit("repair reached the generation limit")
        if finish != "stop" or "tool_calls" in msg or not msg["content"].strip():
            raise ValueError(f"{label}: expected a complete source response")
        if not repair:
            return
        result = grade(label, msg["content"])
        if label == "repair":
            return
        prompt = repair_prompt(repair, result)
        if not prompt:
            return
        history = history + [msg, user(prompt)]
