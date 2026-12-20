#!/usr/bin/env python3
"""Smoke-test separate slots of an already running ram-server started with --parallel 2 or 4."""
import argparse
import json
import sys
import threading
import time
from concurrent.futures import ThreadPoolExecutor

from serve_smoke import ask, call, check, has_number, open_request

CHAT = "/v1/chat/completions"
CODES = ["KESTREL-17", "MARLIN-29", "OSPREY-38", "TOUCAN-46"]


def body(a, messages, slot, stream=False, max_tokens=None):
    return {"model": a.model, "messages": messages, "id_slot": slot, "seed": a.seed,
            "stream": stream, "max_tokens": max_tokens or a.max_tokens}


def chat(a, messages, slot):
    r = call(a, "POST", CHAT, body(a, messages, slot))
    choice, usage = r["choices"][0], r.get("usage", {})
    check(choice["finish_reason"] == "stop", f"slot {slot}: finish {choice['finish_reason']!r}")
    cached = usage.get("prompt_tokens_details", {}).get("cached_tokens")
    cached = r.get("timings", {}).get("cache_n", 0) if cached is None else cached
    return choice["message"], usage.get("prompt_tokens", 0), cached


def deltas(r):  # (content, reasoning, finish) per SSE choice; None at [DONE]
    for raw in r:
        line = raw.decode(errors="replace").strip()
        if line.startswith("data:"):
            data = line[5:].strip()
            if data == "[DONE]":
                yield None
                return
            for c in json.loads(data).get("choices", []):
                d = c.get("delta") or {}
                yield d.get("content") or "", d.get("reasoning_content") or "", c.get("finish_reason")


def busy(a):
    return {s["id"]: s["is_processing"] for s in call(a, "GET", "/slots", timeout=10)}


def check_props(a):
    props = call(a, "GET", "/props", timeout=10)
    check(props["total_slots"] in (2, 4) and props["endpoint_slots"], "need --parallel 2 or 4 and /slots")
    a.slots = props["total_slots"]
    return f"total_slots {a.slots}"


def converse(a, slot, code):
    msgs = ask(f"Our project code is {code}. Acknowledge it in one short sentence.")
    m1, p1, _ = chat(a, msgs, slot)
    msgs += [{"role": "assistant", "content": m1.get("content") or "", "reasoning_content": m1.get("reasoning_content") or ""},
             {"role": "user", "content": "What is our project code? Reply with the code only."}]
    m2, p2, cached = chat(a, msgs, slot)
    text = m2.get("content") or ""
    check(code in text.upper(), f"slot {slot}: {code} missing from {text[:120]!r}")
    for visible in (m1.get("content") or "", text):
        leaked = [c for c in CODES if c != code and c.split("-")[0] in visible.upper()]
        check(not leaked, f"slot {slot}: foreign code {leaked} in {visible[:120]!r}")
    check(0 < p1 <= cached < p2, f"slot {slot}: insufficient cache reuse (cached {cached}, prompt {p2})")
    return f"slot {slot} {code} cached {cached} of prompt {p2} (turn 1 prompt {p1})"


def check_codes(a):
    n = a.slots
    with ThreadPoolExecutor(n) as ex:
        return "; ".join(ex.map(lambda i: converse(a, i, CODES[i]), range(n)))


def check_cancel(a):
    started, peer = threading.Event(), {}

    def run_peer():  # slot 1 stream; peer gets text/finish only after [DONE]
        text, fin = [], None
        try:
            prompt = ask("List the integers from 1 to 150 separated by spaces, nothing else.")
            with open_request(a, "POST", CHAT, body(a, prompt, 1, True)) as r:
                for d in deltas(r):
                    if d is None:
                        peer.update(text="".join(text), finish=fin)
                    else:
                        if d[0] or d[1]:
                            started.set()
                        text.append(d[0])
                        fin = d[2] or fin
        except Exception as e:
            peer["error"] = e
        finally:
            started.set()

    long = body(a, ask("Count from 1 to 3000, one number per line, skipping nothing."), 0, True, 4096)
    r0, t = open_request(a, "POST", CHAT, long), threading.Thread(target=run_peer, daemon=True)
    try:
        for d in deltas(r0):  # wait until slot 0 is decoding
            check(d is not None and not d[2], "slot 0 finished before cancel")
            if d[0] or d[1]:
                break
        else:
            raise RuntimeError("slot 0 stream closed before any delta")
        t.start()
        check(started.wait(a.timeout) and not peer, f"slot 1 peer not generating at cancel: {peer}")
        before = busy(a)
        check(before[0] and before[1], f"slots not both busy: {before}")
    finally:
        r0.close()  # client disconnect
    deadline, state = time.monotonic() + a.cancel_wait, busy(a)
    while state[0] and time.monotonic() < deadline:
        time.sleep(0.1)
        state = busy(a)
    check(not state[0] and state[1], f"expected slot 0 idle with peer still busy: {state}")
    msg, _, _ = chat(a, ask("What is 6+7? Reply with the number only."), 0)
    check(has_number(msg.get("content") or "", 13), f"slot 0 reuse lacks 13: {msg.get('content')!r}")
    t.join(a.timeout)
    check(not t.is_alive() and "error" not in peer, f"peer did not survive: {peer.get('error')}")
    check(peer.get("finish") == "stop", f"peer finish {peer.get('finish')!r}, [DONE] {'text' in peer}")
    check(has_number(peer["text"], 150), f"peer content lacks 150: {peer['text'][-120:]!r}")
    return "slot 0 released and reused, slot 1 survived and stopped naturally"


CHECKS = [("props", check_props), ("concurrent codes", check_codes), ("disconnect cancel", check_cancel)]


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--root", default="http://127.0.0.1:18080", help="server base URL")
    p.add_argument("--model", default="qwen4")
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--max-tokens", type=int, default=2048, help="per-request generation cap")
    p.add_argument("--timeout", type=float, default=300, help="seconds per generation request")
    p.add_argument("--cancel-wait", type=float, default=5, help="deadline for slot 0 to free after disconnect")
    p.add_argument("--api-key", default=None, help="optional bearer / x-api-key value")
    a = p.parse_args()
    a.slots, failed = None, []
    for name, fn in CHECKS:
        try:
            print(f"PASS {name}: {fn(a)}", flush=True)
        except Exception as e:  # report every check, then exit non-zero
            failed.append(name)
            print(f"FAIL {name}: {e}", file=sys.stderr, flush=True)
            if not a.slots:
                break
    print(f"{len(CHECKS) - len(failed)}/{len(CHECKS)} checks passed")
    sys.exit(1 if failed else 0)


if __name__ == "__main__":
    main()
