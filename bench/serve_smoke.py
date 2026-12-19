#!/usr/bin/env python3
"""Smoke-test the HTTP API of an already running llama.cpp-compatible server."""
import argparse
import json
import re
import sys
import urllib.error
import urllib.request

WEATHER_TOOL = {
    "type": "function",
    "function": {
        "name": "get_weather",
        "description": "Get the current weather for a city.",
        "parameters": {
            "type": "object",
            "properties": {"city": {"type": "string", "description": "City name"}},
            "required": ["city"],
        },
    },
}


def get_weather(city):
    # Mock tool result; the final answer must mention the temperature.
    return {"city": city, "temperature_c": -3, "condition": "snow"}


def check(ok, message):
    if not ok:
        raise RuntimeError(message)


def has_number(text, n):
    return re.search(rf"(?<![\d-]){n}(?!\d)", text.replace("−", "-")) is not None


def open_request(a, method, path, body=None, timeout=None):
    data = None if body is None else json.dumps(body).encode()
    headers = {"Content-Type": "application/json", "anthropic-version": "2023-06-01"}
    if a.api_key:
        headers |= {"Authorization": f"Bearer {a.api_key}", "x-api-key": a.api_key}
    req = urllib.request.Request(a.root.rstrip("/") + path, data=data, method=method, headers=headers)
    try:
        return urllib.request.urlopen(req, timeout=timeout or a.timeout)
    except urllib.error.HTTPError as e:
        detail = e.read().decode(errors="replace")[:200]
        raise RuntimeError(f"HTTP {e.code} on {method} {path}: {detail}") from None


def call(a, method, path, body=None, timeout=None):
    with open_request(a, method, path, body, timeout) as r:
        return json.loads(r.read())


def ask(question):
    return [{"role": "user", "content": question}]


def check_health(a):
    r = call(a, "GET", "/health", timeout=10)
    check(r.get("status") == "ok", f"unexpected health: {r}")
    return "status ok"


def check_models(a):
    ids = [m.get("id") for m in call(a, "GET", "/v1/models", timeout=10).get("data", [])]
    check(a.model in ids, f"{a.model!r} not listed in {ids}")
    return f"models {ids}"


def check_chat_stream(a):
    body = {"model": a.model, "messages": ask("What is 15+2? Reply with the number only."),
            "stream": True, "seed": a.seed, "max_tokens": a.max_tokens}
    content, reasoning_chars, done, finish = [], 0, False, None
    with open_request(a, "POST", "/v1/chat/completions", body) as r:
        for raw in r:
            line = raw.decode(errors="replace").strip()
            if not line.startswith("data:"):
                continue
            data = line[5:].strip()
            if data == "[DONE]":
                done = True
                break
            for choice in json.loads(data).get("choices", []):
                finish = choice.get("finish_reason") or finish
                delta = choice.get("delta") or {}
                content.append(delta.get("content") or "")
                reasoning_chars += len(delta.get("reasoning_content") or "")
    text = "".join(content)
    check(done, "stream ended without [DONE]")
    check(finish == "stop", f"unexpected finish reason: {finish}")
    check(reasoning_chars > 0, "no reasoning_content in the stream")
    check(text.strip(), f"empty content (reasoning_content {reasoning_chars} chars)")
    check(has_number(text, 17), f"content lacks 17: {text[:120]!r}")
    return f"content {len(text)} chars, reasoning_content {reasoning_chars} chars"


def check_responses(a):
    body = {"model": a.model, "input": "What is 20+5? Reply with the number only.",
            "max_output_tokens": a.max_tokens, "extra_params": {"seed": a.seed}}
    r = call(a, "POST", "/v1/responses", body)
    # Only message output_text counts; reasoning items are ignored.
    text = r.get("output_text") or "".join(
        part.get("text", "") for item in r.get("output", []) if item.get("type") == "message"
        for part in item.get("content", []) if part.get("type") == "output_text")
    check(has_number(text, 25), f"output lacks 25: {text[:120]!r}")
    return f"output_text {len(text)} chars"


def check_messages(a):
    messages = ask("What is 9+9? Reply with the number only.")
    body = {"model": a.model, "messages": messages, "max_tokens": a.max_tokens}
    blocks = call(a, "POST", "/v1/messages", body).get("content", [])
    text = "".join(b.get("text", "") for b in blocks if b.get("type") == "text")
    thinking_chars = sum(len(b.get("thinking", "")) for b in blocks if b.get("type") == "thinking")
    check(has_number(text, 18), f"text lacks 18: {text[:120]!r}")
    count = call(a, "POST", "/v1/messages/count_tokens", {"model": a.model, "messages": messages})
    tokens = count.get("input_tokens")
    check(isinstance(tokens, int) and tokens > 0, f"bad count_tokens: {count}")
    return f"text {len(text)} chars, thinking {thinking_chars} chars, input_tokens {tokens}"


def check_tools(a):
    messages = ask("What is the weather in Oslo right now? Use the get_weather tool.")
    body = {"model": a.model, "messages": messages, "tools": [WEATHER_TOOL], "tool_choice": "auto",
            "seed": a.seed, "max_tokens": a.max_tokens}
    choice = call(a, "POST", "/v1/chat/completions", body)["choices"][0]
    check(choice["finish_reason"] == "tool_calls", "expected tool_calls finish reason")
    msg = choice["message"]
    calls = msg.get("tool_calls") or []
    check(len(calls) == 1 and calls[0].get("id"), "expected one identified tool call")
    fn = calls[0]["function"]
    check(fn.get("name") == "get_weather", f"unexpected function {fn.get('name')!r}")
    args = json.loads(fn.get("arguments") or "{}")
    check("oslo" in str(args.get("city", "")).lower(), f"unexpected arguments {args}")
    # Feed back the assistant turn (with reasoning, if any) and the mock tool result.
    assistant = {"role": "assistant", "content": msg.get("content") or "", "tool_calls": calls}
    if msg.get("reasoning_content"):
        assistant["reasoning_content"] = msg["reasoning_content"]
    result = {"role": "tool", "tool_call_id": calls[0].get("id", ""),
              "content": json.dumps(get_weather(args["city"]))}
    body["messages"] = messages + [assistant, result]
    reply = call(a, "POST", "/v1/chat/completions", body)
    final = reply["choices"][0]
    check(final["finish_reason"] == "stop", "tool reply did not finish")
    text = final["message"].get("content") or ""
    check(has_number(text, -3), f"final answer lacks -3: {text[:120]!r}")
    cached = reply.get("usage", {}).get("prompt_tokens_details", {}).get("cached_tokens")
    return f"called get_weather({args['city']!r}), final {len(text)} chars, cached_tokens {cached}"


CHECKS = [
    ("health", check_health),
    ("models", check_models),
    ("chat stream", check_chat_stream),
    ("responses", check_responses),
    ("messages", check_messages),
    ("chat tools", check_tools),
]


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--root", default="http://127.0.0.1:18080", help="server base URL")
    p.add_argument("--model", default="qwen4")
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--max-tokens", type=int, default=1024, help="per-request generation cap")
    p.add_argument("--timeout", type=float, default=300, help="seconds per generation request")
    p.add_argument("--api-key", default=None, help="optional bearer / x-api-key value")
    a = p.parse_args()
    failed = []
    for name, fn in CHECKS:
        try:
            print(f"PASS {name}: {fn(a)}", flush=True)
        except Exception as e:  # report every check, then exit non-zero
            failed.append(name)
            print(f"FAIL {name}: {e}", file=sys.stderr, flush=True)
    print(f"{len(CHECKS) - len(failed)}/{len(CHECKS)} checks passed")
    sys.exit(1 if failed else 0)


if __name__ == "__main__":
    main()
