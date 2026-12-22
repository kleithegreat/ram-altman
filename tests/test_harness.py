"""Offline unit tests for bench/harness.py."""
from __future__ import annotations

from http.server import BaseHTTPRequestHandler, HTTPServer
import json
from pathlib import Path
import struct
import tempfile
import threading
import unittest

from bench import harness


def _write_gguf(path: Path) -> None:
    def s(text: str) -> bytes:
        raw = text.encode("utf-8")
        return struct.pack("<Q", len(raw)) + raw

    buf = bytearray(b"GGUF" + struct.pack("<IQQ", 3, 2, 2))
    buf += s("general.architecture") + struct.pack("<I", 8) + s("nemochonk")
    buf += s("general.alignment") + struct.pack("<II", 4, 64)
    buf += s("blk.0.ffn_down_exps.weight") + struct.pack("<IQQQ", 3, 32, 2, 4) + struct.pack("<IQ", 39, 0)
    buf += s("blk.0.attn_norm.weight") + struct.pack("<IQ", 1, 32) + struct.pack("<IQ", 0, 192)
    while len(buf) % 64:
        buf.append(0)
    buf += b"\x00" * (192 + 128)
    path.write_bytes(buf)


class TestHarness(unittest.TestCase):
    def test_gguf_tensor_layout(self):
        with tempfile.TemporaryDirectory() as tmp:
            p = Path(tmp) / "m.gguf"
            _write_gguf(p)
            layout = harness.gguf_tensor_layout([p])
            self.assertEqual(layout["meta"]["general.architecture"], "nemochonk")
            self.assertEqual(len(layout["shards"]), 1)
            tensors = layout["shards"][0]["tensors"]
            self.assertEqual(tensors["blk.0.ffn_down_exps.weight"]["type"], "MXFP4")
            self.assertEqual(tensors["blk.0.ffn_down_exps.weight"]["bytes"], 8 * 17)
            self.assertEqual(tensors["blk.0.attn_norm.weight"]["bytes"], 128)
            self.assertEqual(layout["shards"][0]["data_start"] % 64, 0)

    def test_percentile(self):
        self.assertIsNone(harness.percentile([], 0.5))
        self.assertAlmostEqual(harness.percentile([10.0, 20.0, 30.0, 40.0], 0.5), 25.0)
        self.assertAlmostEqual(harness.percentile([10.0, 20.0, 30.0, 40.0], 0.95), 38.5)

    def test_stream_chat_and_health(self):
        class Handler(BaseHTTPRequestHandler):
            def log_message(self, *args):
                pass

            def do_GET(self):
                self.send_response(200)
                self.end_headers()
                self.wfile.write(b'{"status":"ok"}')

            def do_POST(self):
                self.send_response(200)
                self.send_header("Content-Type", "text/event-stream")
                self.end_headers()
                events = [
                    {"choices": [{"delta": {"reasoning_content": "think"}}]},
                    {"choices": [{"delta": {"content": "7/22"}, "finish_reason": "stop"}],
                     "timings": {"predicted_n": 11, "predicted_ms": 200.0, "prompt_n": 5, "prompt_ms": 10.0}},
                ]
                for ev in events:
                    self.wfile.write(f"data: {json.dumps(ev)}\n\n".encode())
                self.wfile.write(b"data: [DONE]\n\n")

        srv = HTTPServer(("127.0.0.1", 0), Handler)
        port = srv.server_address[1]
        t = threading.Thread(target=srv.serve_forever, daemon=True)
        t.start()
        try:
            base = f"http://127.0.0.1:{port}"
            harness.wait_health(base, timeout_s=5.0)
            res = harness.stream_chat(base, {"messages": [{"role": "user", "content": "hi"}]})
            self.assertEqual(res["reasoning"], "think")
            self.assertEqual(res["content"], "7/22")
            self.assertEqual(res["finish_reason"], "stop")
            self.assertAlmostEqual(res["committed_tok_s"], 50.0)
            self.assertEqual(res["n_events"], 2)
        finally:
            srv.shutdown()
            srv.server_close()
