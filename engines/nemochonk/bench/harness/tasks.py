"""Graded tasks on a copy of this repository. setup(repo) prepares it; HIDDEN runs afterwards with the original tests."""
import re
def edit(repo, path, old, new):
    p = repo/path; s = p.read_text(); assert s.count(old) == 1, (path, s.count(old)); p.write_text(s.replace(old, new))
def drop(repo, path, name):
    p = repo/path; s = p.read_text(); t = re.sub(rf"    def {name}\(.*?(?=\n    def |\n\nclass |\n\nif __name__)", "", s, count=1, flags=re.S); assert t != s; p.write_text(t)
def iowait(repo):
    edit(repo, "bench/idle.py", "sum(v) - v[3] - v[4]", "sum(v) - v[3]"); drop(repo, "tests/test_idle.py", "test_foreign_load_excludes_server_and_iowait")
    edit(repo, "bench/idle.py", '"""Return total and busy jiffies, counting iowait as idle."""', '"""Return total and busy jiffies."""')
def sse(repo):
    edit(repo, "tools/chat_bench.py", 'call["id"] += delta_text(fragment, "id")', 'call["id"] = delta_text(fragment, "id")'); drop(repo, "tests/test_chat_bench.py", "test_interleaved_tool_stream_without_visible_text")
END = " Work in the current directory, do not start model servers, and run the tests in tests/ with `python3 -m unittest discover -s tests`. Finish when it is done."
TASKS = dict(
 iowait=(iowait, "Our script that waits for a quiet desktop keeps saying that the CPU is busy while a large file is being copied, although no program is computing anything. Find the cause, fix it, and add a regression test." + END, '''
import unittest
from bench import idle
class T(unittest.TestCase):
    def test(self):
        a = idle.parse_cpu("cpu  100 0 100 800 0 0 0 0 0 0"); b = idle.parse_cpu("cpu  100 0 100 800 900 0 0 0 0 0")
        self.assertEqual(idle.foreign_pct(a, b, 0), 0.0); self.assertEqual((a, b), ((1000, 200), (1900, 200)))
        c = idle.parse_cpu("cpu  100 0 100 800 900 50 50 0 0 0"); self.assertEqual(c, (2000, 300))
'''),
 sse=(sse, "With our streaming chat client, tool results are sometimes rejected by the server because the tool call they refer to is unknown. It only happens when the arguments of a tool call are long. Find the cause, fix it, and add a regression test." + END, '''
import io, json, unittest
from tools import chat_bench as b
def ev(d, **k): return b"data: " + json.dumps({"choices": [{"delta": d, **k}]}).encode() + b"\\n\\n"
class T(unittest.TestCase):
    def test(self):
        body = ev({"tool_calls": [{"index": 0, "id": "a1", "function": {"name": "read", "arguments": "{"}}, {"index": 1, "id": "b", "function": {"name": "list"}}]}) + ev({"tool_calls": [{"index": 0, "function": {"arguments": "}"}}]}) + ev({"tool_calls": [{"index": 1, "id": None, "function": {"arguments": "{}"}}]}) + ev({}, finish_reason="tool_calls") + b"data: [DONE]\\n\\n"
        r = b.read_stream(io.BytesIO(body), iter(range(1, 99)).__next__)["tool_calls"]
        self.assertEqual([(c["id"], c["function"]["name"], c["function"]["arguments"]) for c in r], [("a1", "read", "{}"), ("b", "list", "{}")])
'''),
 since=(lambda repo: None, "Extend `python3 -m bench.idle report PATH`: (1) `--since T` and `--until T` keep only rows whose `t` is at least since and below until; both are optional Unix times. (2) The JSON output gets `span_s`: the last kept `t` minus the first, rounded to one decimal. (3) A truncated last line, left when the watcher was killed, is ignored, but a broken line anywhere else is still an error. (4) When no rows remain, print a one-line message to stderr and exit with status 1, without a traceback. Add tests." + END, '''
import json, subprocess, sys, tempfile, unittest
from pathlib import Path
R = [dict(t=100.0 + 5*i, foreign_pct=float(i), free_mib=900 - i) for i in range(6)]
def run(text, *a):
    with tempfile.TemporaryDirectory() as d:
        p = Path(d)/"w"; p.write_text(text); return subprocess.run([sys.executable, "-B", "-m", "bench.idle", "report", str(p), *a], capture_output=True, text=True)
F = "".join(json.dumps(r) + "\\n" for r in R)
class T(unittest.TestCase):
    def test_range(self):
        r = json.loads(run(F, "--since", "105", "--until", "120").stdout); self.assertEqual((r["samples"], r["span_s"], r["foreign_cpu_pct_max"], r["min_free_mib"]), (3, 10.0, 3.0, 897))
    def test_all(self):
        r = json.loads(run(F).stdout); self.assertEqual((r["samples"], r["span_s"]), (6, 25.0))
    def test_truncated(self):
        r = json.loads(run(F + '{"t": 130.0, "fore').stdout); self.assertEqual(r["samples"], 6)
        x = run('{"t": 1\\n' + F); self.assertNotEqual(x.returncode, 0)
    def test_none(self):
        for x in (run(F, "--since", "999"), run("")):
            self.assertEqual(x.returncode, 1); self.assertNotIn("Traceback", x.stderr); self.assertEqual(len(x.stderr.strip().splitlines()), 1); self.assertEqual(x.stdout.strip(), "")
'''),
 reserve=(lambda repo: None, "Let users keep more video memory free for their desktop. When the environment variable RESERVE_MIB is set, the shared sizing script that the model launchers use must leave at least that many MiB free. It may only raise the automatic reserve, never lower it. An empty value counts as unset. Anything that is not a non-negative decimal integer is an error: exit status 2 with a message that names RESERVE_MIB. Leading zeros are allowed and stay decimal. The decision line that the script prints must show the reserve that was used. Document the variable in the launcher's --help and in docs/long-agent.md, and add tests." + END, '''
import os, subprocess, unittest
from pathlib import Path
S = 'set -eu; source tools/vram.sh; o=$1; shift; nvidia-smi() { echo "$o"; }; size_cache "$@"; echo "$CACHE_MIB"'
def plan(v, *a):
    e = dict(os.environ); e.pop("RESERVE_MIB", None)
    if v is not None: e["RESERVE_MIB"] = v
    return subprocess.run(["bash", "-c", S, "t", "10240, 9000", *(a or ("3200", "512", ""))], capture_output=True, text=True, env=e)
class T(unittest.TestCase):
    def test_values(self):
        for v, c, r in ((None, 5280, 512), ("", 5280, 512), ("100", 5280, 512), ("1024", 4768, 1024), ("0900", 4896, 900), ("0", 5280, 512)):
            x = plan(v); self.assertEqual((x.returncode, x.stdout.strip()), (0, str(c)), (v, x.stderr)); self.assertIn(f"reserve_mib={r} ", x.stderr)
    def test_bad(self):
        for v in ("abc", "-5", "1.5", "10 20"):
            x = plan(v); self.assertEqual(x.returncode, 2, v); self.assertIn("RESERVE_MIB", x.stderr)
    def test_fixed(self):
        self.assertEqual(plan("1024", "3200", "512", "4776").returncode, 0); self.assertNotEqual(plan("1024", "3200", "512", "4777").returncode, 0)
    def test_docs(self):
        self.assertIn("RESERVE_MIB", Path("docs/long-agent.md").read_text()); self.assertIn("RESERVE_MIB", Path("engines/nemochonk/serve").read_text())
'''))
