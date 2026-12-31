"""Offline tests; the only HTTP peer is a loopback fixture serving canned bytes."""

import hashlib
import io
import json
import os
import tempfile
import threading
import unittest
from contextlib import contextmanager, redirect_stderr, redirect_stdout
from http.server import BaseHTTPRequestHandler, HTTPServer
from pathlib import Path
from unittest.mock import patch

from tools import chat_bench as bench


def chunk(delta, **extra):
    return {"choices": [{"index": 0, "delta": delta}], **extra}


def stream(*events):
    return b"".join(b"data: " + json.dumps(e, ensure_ascii=False).encode() + b"\r\n\r\n"
                    for e in events) + b"data: [DONE]\r\n\r\n"


class MeasurementTests(unittest.TestCase):
    def test_first_output_callback_skips_headers_and_runs_once(self):
        events = [chunk({"role": "assistant"}), chunk({"reasoning_content": "a"}), chunk({"content": "b"})]
        times = []
        def clock():
            times.append(len(times) + 1)
            return times[-1]

        observed = []
        bench.read_stream(io.BytesIO(stream(*events)), clock, on_first_output=lambda: observed.append(times[-1]))
        self.assertEqual(observed, [2])

    def test_prompt_progress_callback_and_early_abort(self):
        events = [
            chunk({"role": "assistant", "content": None}, prompt_progress={"total": 1000, "cache": 950, "processed": 50, "time_ms": 12.5}),
            chunk({"content": "ok"}),
            {"choices": [{"delta": {}, "finish_reason": "stop"}]},
        ]
        seen = []
        result = bench.read_stream(io.BytesIO(stream(*events)), iter([1, 2, 3, 4]).__next__,
                                   on_progress=seen.append)
        self.assertEqual(seen, [{"total": 1000, "cache": 950, "processed": 50, "time_ms": 12.5}])
        self.assertEqual(result["trace"][0]["prompt_progress"]["cache"], 950)

        def abort(prog):
            if prog["cache"] < 900:
                raise ValueError("unexpected cold replay")

        cold = [chunk({"role": "assistant", "content": None}, prompt_progress={"total": 1000, "cache": 0, "processed": 50, "time_ms": 50.0}),
                chunk({"content": "never"})]
        with self.assertRaisesRegex(ValueError, "unexpected cold replay"):
            bench.read_stream(io.BytesIO(stream(*cold)), iter([1, 2, 3]).__next__, on_progress=abort)

    def test_interleaved_tool_stream_without_visible_text(self):
        body = stream(
            chunk({"tool_calls": [{"index": 0, "id": "a", "function": {"name": "read", "arguments": '{"p":'}},
                                  {"index": 1, "id": "b", "function": {"name": "list"}}]}),
            chunk({"tool_calls": [{"index": 1, "function": {"arguments": "{}"}}]}),
            chunk({"tool_calls": [{"index": 0, "function": {"name": "_file", "arguments": '"x"}'}}]}),
            {"choices": [{"finish_reason": "tool_calls", "delta": {}}]})
        result = bench.read_stream(io.BytesIO(body), iter([2, 4, 6, 8, 9]).__next__)
        a, b = result["tool_calls"]
        self.assertEqual((a["id"], b["id"]), ("a", "b"))
        self.assertEqual(a["function"], {"name": "read_file", "arguments": '{"p":"x"}'})
        self.assertEqual(b["function"], {"name": "list", "arguments": "{}"})
        self.assertEqual(result["client"]["first_output_ms"], 2)
        self.assertIsNone(result["client"]["first_content_ms"])

    def test_reasoning_content_and_metadata_have_distinct_clocks(self):
        usage = {"prompt_tokens": 50, "completion_tokens": 17,
                 "completion_tokens_details": {"reasoning_tokens": 11}}
        timing = {"time_to_first_token_ms": 8, "predicted_n": 17,
                  "predicted_per_second": 210, "predicted_per_token_ms": 4.76}
        body = stream(
            {"choices": [], "progress": {"phase": "queued"}},
            chunk({"role": "assistant", "content": ""}, id="abc", model="served"),
            chunk({"reasoning_content": "計"}, timings={"predicted_n": 2}),
            chunk({"reasoning": "算"}),
            chunk({"content": None}, usage=None),
            chunk({"reasoning_content": ".", "content": "ok"}),
            chunk({"content": " "}),
            {"choices": [{"delta": {}, "finish_reason": "stop"}], "timings": timing},
            {"choices": [], "usage": usage},
        )
        clock = iter([1, 3, 10, 11, 12, 14, 23, 25, 29, 40])
        result = bench.read_stream(io.BytesIO(body), clock.__next__)
        self.assertEqual(result["reasoning"], "計算.")
        self.assertEqual(result["content"], "ok ")
        self.assertEqual(result["usage"], usage)
        self.assertEqual(result["response"], {"id": "abc", "model": "served"})
        self.assertEqual(result["server_timings"], timing)
        self.assertEqual(result["trace"][2]["timings"], {"predicted_n": 2})
        self.assertEqual(result["trace"][0]["progress"]["phase"], "queued")
        c = result["client"]
        self.assertEqual(c["first_data_ms"], 1)
        self.assertEqual(c["first_output_ms"], 10)
        self.assertEqual(c["first_reasoning_ms"], 10)
        self.assertEqual(c["first_content_ms"], 14)
        self.assertEqual(c["last_output_ms"], 23)
        self.assertEqual(c["elapsed_ms"], 40)
        self.assertEqual(c["wall_completion_tps"], 425)
        self.assertEqual(c["output_deltas"], 4)
        # Output gaps 1, 3, 9 ms. A mixed reasoning/content event counts once.
        self.assertEqual(c["output_gap_ms"]["n"], 3)
        self.assertEqual(c["output_gap_ms"]["p50"], 3)
        self.assertAlmostEqual(c["output_gap_ms"]["p95"], 8.4)
        self.assertAlmostEqual(c["output_gap_ms"]["p99"], 8.88)
        self.assertEqual(c["reasoning_gap_ms"]["p50"], 2)
        self.assertEqual(c["content_gap_ms"]["p95"], 9)

    def test_multiline_keepalive_single_delta_and_missing_measurements(self):
        body = (b'\xef\xbb\xbf: ping\n\nevent: message\nid: 1\ndata: {"choices":\n'
                b'data:[{"delta":{"reasoning_content":"thought"},"finish_reason":"length"}]}\n\n'
                b'data: [DONE]\n\n')
        result = bench.read_stream(io.BytesIO(body), iter([18, 20]).__next__)
        self.assertEqual(result["finish_reason"], "length")
        self.assertIsNone(result["usage"])
        self.assertIsNone(result["server_timings"])
        c = result["client"]
        self.assertIsNone(c["wall_completion_tps"])
        self.assertIsNone(c["first_content_ms"])
        self.assertEqual(c["output_gap_ms"]["n"], 0)
        self.assertIsNone(c["output_gap_ms"]["p99"])

    def test_invalid_or_incomplete_streams_fail(self):
        for body in (
            stream(chunk({"content": "partial"}))[:-16],
            stream({"error": {"message": "bad model"}}),
            stream({"choices": []}),
            stream({"choices": [{"delta": {}}, {"delta": {}}]}),
            b"data: {invalid}\n\n",
        ):
            with self.subTest(body=body), self.assertRaises(ValueError):
                bench.read_stream(io.BytesIO(body), lambda: 1)


@contextmanager
def local_api(*replies):
    requests = []

    class Handler(BaseHTTPRequestHandler):
        protocol_version = "HTTP/1.1"

        def do_POST(self):
            body = self.rfile.read(int(self.headers["Content-Length"]))
            requests.append((self.path, self.headers, body))
            status, data = replies[len(requests) - 1]
            self.send_response(status)
            self.send_header("Content-Type", "text/event-stream; charset=utf-8"
                             if status == 200 else "application/json")
            self.send_header("Transfer-Encoding", "chunked")
            self.end_headers()
            # Split even inside a multi-byte UTF-8 character.
            split = (data.find("✓".encode()) + 1) or 5
            parts = (data[:split], data[split:], b"")
            self.wfile.write(b"".join(b"%x\r\n" % len(p) + p + b"\r\n" for p in parts))

        def log_message(self, *args):
            pass

    with HTTPServer(("127.0.0.1", 0), Handler) as server:
        thread = threading.Thread(target=server.serve_forever, args=(.01,), daemon=True)
        thread.start()
        try:
            yield f"http://127.0.0.1:{server.server_port}/inference/v1/", requests
        finally:
            server.shutdown()
            thread.join()


def cli(*args):
    out, err = io.StringIO(), io.StringIO()
    with redirect_stdout(out), redirect_stderr(err):
        status = bench.main(["--model", "local-model", *args])
    return status, out.getvalue(), err.getvalue()


class ClientTests(unittest.TestCase):
    def test_replay_exact_request_and_exclude_warmup(self):
        def reply(rate):
            return 200, stream(chunk({"content": "✓"}),
                               {"choices": [], "timings": {"predicted_per_second": rate}})

        with local_api(reply(1), reply(20), reply(30)) as (base, requests), \
                patch.dict(os.environ, {"TEST_KEY": "secret-value"}):
            status, out, err = cli("--base-url", base, "--prompt", "question", "--effort", "xhigh",
                                   "--system", "brief", "--seed", "0", "--max-tokens", "90",
                                   "--warmup", "1", "--runs", "2", "--json", "-",
                                   "--meta", "condition=warm", "--api-key-env", "TEST_KEY")
        self.assertEqual(status, 0, err)
        self.assertNotIn("secret-value", out + err)
        report = json.loads(out)
        self.assertTrue(report["complete"])
        self.assertEqual(report["metadata"]["condition"], "warm")
        self.assertEqual([r["warmup"] for r in report["runs"]], [True, False, False])
        self.assertEqual(report["summary"]["server_predicted_per_second"]["p50"], 25)
        self.assertEqual(len(requests), 3)
        for path, headers, data in requests:
            self.assertEqual(path, "/inference/v1/chat/completions")
            self.assertEqual(headers["Authorization"], "Bearer secret-value")
            self.assertEqual(headers["Magnitude-Include-Progress"], "true")
            self.assertEqual(hashlib.sha256(data).hexdigest(), report["request_sha256"])
            self.assertEqual(json.loads(data), report["request"])
        self.assertEqual(report["request"], {
            "model": "local-model", "stream": True, "stream_options": {"include_usage": True},
            "messages": [{"role": "system", "content": "brief"},
                         {"role": "user", "content": "question"}],
            "reasoning_effort": "xhigh", "max_tokens": 90, "temperature": 1, "top_p": .95,
            "top_k": 20, "min_p": 0, "repetition_penalty": 1, "presence_penalty": 0,
            "frequency_penalty": 0, "seed": 0, "timings_per_token": True,
        })

    def test_chat_only_streams_content(self):
        data = stream(chunk({"reasoning_content": "hidden"}), chunk({"content": "ok ✓"}),
                      {"choices": [{"finish_reason": "stop", "delta": {}}]})
        with local_api((200, data)) as (base, requests):
            status, out, err = cli("--base-url", base, "--prompt", "hi", "--chat",
                                   "--profile", "openai")
        self.assertEqual(status, 0, err)
        self.assertEqual(out, "ok ✓\n")
        self.assertEqual(err, "")
        _, headers, body = requests[0]
        self.assertNotIn("Magnitude-Include-Progress", headers)
        for extension in ("timings_per_token", "top_k", "min_p", "repetition_penalty",
                          "reasoning_effort"):
            self.assertNotIn(extension, json.loads(body))

    def test_failure_preserves_previous_results_without_retry(self):
        replies = (200, stream(chunk({"content": "ok"}))), (400, b'{"error":"bad effort"}')
        with tempfile.TemporaryDirectory() as folder, local_api(*replies) as (base, requests):
            path = Path(folder) / "results.json"
            status, _, err = cli("--base-url", base, "--prompt", "hi", "--runs", "3",
                                 "--json", str(path))
            report = json.loads(path.read_text())
        self.assertEqual(status, 1)
        self.assertIn("bad effort", err)
        self.assertFalse(report["complete"])
        self.assertEqual(len(requests), 2)
        self.assertEqual(len(report["runs"]), 1)
        self.assertEqual(report["request"]["reasoning_effort"], "high")

    def test_dry_run_keeps_file_bytes_without_connecting(self):
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "prompt"
            path.write_bytes("test ✓\r\n".encode())
            with patch.object(bench, "fetch", side_effect=AssertionError):
                status, out, err = cli("--prompt-file", str(path), "--dry-run")
        self.assertEqual(status, 0, err)
        self.assertEqual(json.loads(out)["messages"][0]["content"], "test ✓\r\n")


if __name__ == "__main__":
    unittest.main()
