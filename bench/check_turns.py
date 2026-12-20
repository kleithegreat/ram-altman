#!/usr/bin/env python3
"""Score saved repository code answers in a disposable NixOS sandbox. See docs/agent.md."""
import argparse
import json
import math
from pathlib import Path
import re
import subprocess
import sys
import tempfile

if __package__:
    from .agent_report import report
    from .turn_cases import CASES
else:
    from agent_report import report
    from turn_cases import CASES

WORKER = """
import json, resource, sys, types
for key, limit in [(resource.RLIMIT_CPU, 2), (resource.RLIMIT_AS, 256 << 20),
                   (resource.RLIMIT_FSIZE, 65536), (resource.RLIMIT_NPROC, 1),
                   (resource.RLIMIT_CORE, 0)]:
    resource.setrlimit(key, (limit, limit))
source, cases = json.load(sys.stdin)
mod = sys.modules['candidate'] = types.ModuleType('candidate')
try:
    exec(compile(source, 'candidate.py', 'exec'), vars(mod))
except Exception:
    print(json.dumps([None] * len(cases)))
    sys.exit()
answers = []
for turns in cases:
    try:
        answers.append(mod.summarize(turns))
    except Exception:
        answers.append(None)
print(json.dumps(answers, allow_nan=False))
"""


def evaluate(source, cases=CASES):
    python = Path(sys.executable).resolve()
    closure = subprocess.check_output(["nix-store", "-qR", python.parents[1]], text=True)
    cmd = ["bwrap", "--unshare-all", "--unshare-user", "--die-with-parent", "--new-session", "--disable-userns",
           "--clearenv", "--cap-drop", "ALL", "--chdir", "/"]
    for path in closure.splitlines():
        cmd += ["--ro-bind", path, path]
    cmd += ["--remount-ro", "/", python, "-I", "-B", "-S", "-c", WORKER]
    data = json.dumps([source, [rows for rows, _ in cases]]).encode()
    with tempfile.TemporaryFile() as out, tempfile.TemporaryFile() as err:
        result = subprocess.run(cmd, input=data, stdout=out, stderr=err, timeout=6)
        if result.returncode:
            err.seek(0)
            raise RuntimeError(f"sandbox failed ({result.returncode}): {err.read(256)!r}")
        out.seek(0)
        answers = json.load(out)
    if not isinstance(answers, list):
        raise ValueError("invalid sandbox output")
    return [matches(actual, expected) for actual, (_, expected) in zip(answers, cases, strict=True)]


def matches(actual, expected):
    if isinstance(expected, dict):
        return (isinstance(actual, dict) and actual.keys() == expected.keys()
                and all(matches(actual[k], v) for k, v in expected.items()))
    if isinstance(expected, float):
        return type(actual) in (int, float) and math.isclose(actual, expected, abs_tol=1e-9)
    return type(actual) is type(expected) and actual == expected


def grade(content, cases=CASES):
    fence = re.fullmatch(r"```(?:python|py)?\n(.*)\n```", content.strip(), re.S)
    return dict(fenced=bool(fence), cases=evaluate(fence[1] if fence else content, cases))


def score(path, token_root=None):
    row = report(path, detailed=True, token_root=token_root)
    if "code" not in row["turns"]:
        raise ValueError("expected a --repo-code or --repo-repair session")
    for label in row["turns"][row["turns"].index("code"):]:
        content = json.loads((path / f"{label}.json").read_bytes())["response"]["content"]
        result = grade(content)
        if "checks" not in row:
            row.update(result)
            continue
        if row["checks"][label] != result:
            raise ValueError(f"{path}: {label} sandbox results changed")
        if __package__:
            from .repair_cases import HOLDOUT
        else:
            from repair_cases import HOLDOUT
        result["holdout"] = grade(content, HOLDOUT)["cases"]
        row["checks"][label] = result
    return row


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("sessions", type=Path, nargs="+")
    parser.add_argument("--token-root", help="verify rendered prompts on a matching local server")
    args = parser.parse_args()
    for path in args.sessions:
        print(json.dumps(score(path, args.token_root), separators=(",", ":")))
