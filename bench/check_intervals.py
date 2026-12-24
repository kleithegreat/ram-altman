#!/usr/bin/env python3
"""Check the first Python block from a saved bench/prompts/code.txt answer inside the check_turns sandbox."""
import argparse
import ast
import hashlib
import itertools
import json
from pathlib import Path
import re

if __package__:
    from .check_turns import evaluate
else:
    from check_turns import evaluate


def oracle(intervals):
    # Merge components by shared integer points; adjacency has empty intersection.
    components = []
    for lo, hi in intervals:
        if lo >= hi:
            continue
        current = set(range(lo, hi))
        separate = []
        for other in components:
            if current & other:
                current.update(other)
            else:
                separate.append(other)
        components = separate + [current]
    return sorted([min(c), max(c) + 1] for c in components)


def grade(content):
    match = re.search(r"```(?:python|py)?[ \t]*\n(.*?)\n```", content, re.S)
    if not match:
        raise ValueError("expected a fenced Python function")
    source = match[1]
    name, = [node.name for node in ast.parse(source).body
             if isinstance(node, ast.FunctionDef) and "merge" in node.name]
    wrapper = f"\ndef summarize(turns): return list(map(list, {name}(list(map(tuple, turns)))))\n"
    pairs = list(itertools.combinations_with_replacement(range(-2, 3), 2))
    cases = [(list(seq), oracle(seq)) for n in range(4) for seq in itertools.product(pairs, repeat=n)]
    # Stay below the worker's 64 KiB output cap.
    passed = sum(sum(evaluate(source + wrapper, cases[i:i+900])) for i in range(0, len(cases), 900))
    return dict(function=name, source_sha256=hashlib.sha256(source.encode()).hexdigest(),
                passed=passed, total=len(cases))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("answers", type=Path, nargs="+", help="JSON with run.content or a single chat_bench run")
    for path in parser.parse_args().answers:
        raw = json.loads(path.read_bytes())
        if "run" in raw:
            run = raw["run"]
        else:
            run, = raw["runs"]
        if run["finish_reason"] != "stop":
            raise ValueError(f"{path}: incomplete answer")
        print(json.dumps(grade(run["content"]), separators=(",", ":")))
