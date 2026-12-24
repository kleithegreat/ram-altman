#!/usr/bin/env python3
"""Probe long-context recall through the actual chat route. See docs/archive/serving.md."""
import argparse
import json
import re
import urllib.error
import urllib.request


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--root", default="http://127.0.0.1:18080")
    p.add_argument("--model", default="qwen4")
    p.add_argument("--filler", type=int, default=8704, help="repeated words, approximately one token each")
    p.add_argument("--three", action="store_true", help="recall words at three depths in order")
    a = p.parse_args()
    if a.filler < 1:
        p.error("--filler must be positive")
    root = a.root.rstrip("/")
    with urllib.request.urlopen(root + "/props", timeout=10) as f:
        ctx = json.load(f)["default_generation_settings"]["n_ctx"]
    if a.filler + 1024 > ctx:
        p.error(f"leave space for template and answer in the {ctx}-token slot")
    expected = ["PERSIMMON"]
    if a.three:
        expected += ["LANTERN", "MARBLE"]
        third = a.filler // 3
        text = ("Memorize the first code word PERSIMMON.\n" + " green"*third
                + "\nMemorize the second code word LANTERN.\n" + " blue"*third
                + "\nMemorize the third code word MARBLE.\n" + " red"*(a.filler - 2*third)
                + "\nWhat were the three code words in order? Answer with just those words.")
    else:
        text = "Memorize the code word PERSIMMON.\n" + " green"*a.filler + " What was the code word? Answer in one word."
    body = dict(model=a.model, messages=[dict(role="user", content=text)], seed=42,
                max_tokens=512, temperature=1, top_k=20, top_p=.95, min_p=0, reasoning_effort="high")
    req = urllib.request.Request(root + "/v1/chat/completions", json.dumps(body).encode(),
                                 {"Content-Type": "application/json"})
    try:
        with urllib.request.urlopen(req, timeout=7200) as f:
            response = json.load(f)
    except urllib.error.HTTPError as e:
        raise SystemExit(f"HTTP {e.code}: {e.read(500)!r}") from None
    choice = response["choices"][0]
    usage = response["usage"]
    answer = (choice["message"].get("content") or "").strip()
    recall = re.findall(r"\w+", answer.upper()) == expected
    print(json.dumps(dict(ctx=ctx, filler=a.filler, words=len(expected), usage=usage, timings=response.get("timings"),
                          recall=recall, finish=choice["finish_reason"])))
    if not recall or choice["finish_reason"] != "stop" or usage["prompt_tokens"] < a.filler:
        raise SystemExit("recall, completion or prompt length check failed")


if __name__ == "__main__":
    main()
