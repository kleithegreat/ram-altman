"""Fake chat endpoint for harness debugging: logs request bodies, streams a fixed answer."""
import json, sys
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
class H(BaseHTTPRequestHandler):
    def log_message(self, *a): pass
    def do_GET(self): self.out(b'{"data":[{"id":"nemochonk"}]}', "application/json")
    def do_POST(self):
        b = json.loads(self.rfile.read(int(self.headers["Content-Length"]))); print(self.path, json.dumps({k: (v if k not in ("messages", "tools") else len(v)) for k, v in b.items()})[:9000], flush=True)
        c = [dict(delta=dict(role="assistant", content="Done, nothing to change."), index=0, finish_reason=None), dict(delta={}, index=0, finish_reason="stop")]
        self.out("".join("data: " + json.dumps(dict(id="x", object="chat.completion.chunk", model="nemochonk", choices=[x], usage=dict(prompt_tokens=9, completion_tokens=5, total_tokens=14) if x["finish_reason"] else None)) + "\n\n" for x in c).encode() + b"data: [DONE]\n\n", "text/event-stream")
    def out(self, b, t): self.send_response(200); self.send_header("Content-Type", t); self.send_header("Content-Length", str(len(b))); self.end_headers(); self.wfile.write(b)
ThreadingHTTPServer(("127.0.0.1", int(sys.argv[1])), H).serve_forever()
