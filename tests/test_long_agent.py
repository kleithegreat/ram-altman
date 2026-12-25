"""Offline tool-session and evidence gates, with no server or weights."""
import io
import json
from pathlib import Path
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch

from bench import long_agent as agent


class AgentGate(unittest.TestCase):
    def test_sizing_and_leakage(self):
        text = "file contents\n" * 60000
        def render(messages):
            return len(messages[2]["content"]) // 3 + 500, "digest"
        for target in (8000, 180000):
            history = agent.fit(text, target, render)
            self.assertLessEqual(abs(render(history)[0] - target), 128)
            self.assertNotIn(agent.RELEASE, str(history))
        with self.assertRaises(ValueError):
            agent.history(text + agent.FACTS["rollback"])

    def test_prevent_wrong_or_extra_reads(self):
        request = agent.repo_session.read_call("../../private", "", 1)[0]
        with self.assertRaises(ValueError):
            agent.advance("lookup", dict(request, reasoning="", finish_reason="tool_calls"))
        valid = agent.repo_session.read_call(agent.FACTS["artifact"], "", 1)[0]["tool_calls"]
        with self.assertRaises(ValueError):
            agent.advance("lookup", dict(content="", reasoning="", finish_reason="tool_calls", tool_calls=valid * 2))

    def test_lost_prefix_or_disagreeing_usage(self):
        response = dict(server_timings=dict(cache_n=0, prompt_n=8100, predicted_n=10),
                        usage=dict(prompt_tokens=8100, completion_tokens=10, prompt_tokens_details=dict(cached_tokens=0)))
        with self.assertRaisesRegex(ValueError, "lost prefix"):
            agent.check_counts(response, 8100, 8000)
        with self.assertRaisesRegex(ValueError, "disagree"):
            agent.check_counts(response, 10000, 0)

    def test_rewind_rejects_stale_correct_answer(self):
        old = dict(finish_reason="stop", tool_calls=[], reasoning="",
                   content=json.dumps(dict(owner="lyra-3158", build="norwood-8206", release="kestrel-1913")))
        agent.advance("result", old)
        with self.assertRaisesRegex(ValueError, "wrong joined"):
            agent.advance("rewind", old)

    def test_session_with_reasoning_and_tool_only_output(self):
        requests = []
        def api(req, **kwargs):
            if req.full_url.endswith("/props"):
                result = dict(total_slots=1, chat_template="test", build_info="test",
                              model_path="NemoChonk-Nano-95B-A7B-Preview-UD-Q2_K_XL.gguf",
                              default_generation_settings=dict(n_ctx=65536, params={"speculative.types": "none"}))
            elif req.full_url.endswith("/apply-template"):
                result = dict(prompt=str(json.loads(req.data)["messages"]))
            else:
                result = dict(tokens=[1] * (8000 + len(requests) * 100))
            return io.BytesIO(json.dumps(result).encode())

        def fetch(args, data, headers):
            i = len(requests)
            requests.append(json.loads(data))
            calls = agent.repo_session.read_call(agent.FACTS["artifact"], "", 1)[0]["tool_calls"]
            answer = json.dumps(dict(owner="lyra-3158", build="norwood-8206", release="kestrel-1913"))
            cache = 8000 if i else 0
            return dict(finish_reason="stop" if i else "tool_calls", reasoning="previous thought",
                        content=["", answer, "taiga-6047"][i], tool_calls=[] if i else calls,
                        client=dict(elapsed_ms=900, first_output_ms=12, first_content_ms=None, output_gap_ms={}),
                        server_timings=dict(cache_n=cache, prompt_n=8000+100*i-cache, prompt_ms=300,
                                            predicted_ms=500, predicted_n=21),
                        usage=dict(prompt_tokens=8000+100*i, completion_tokens=21, prompt_tokens_details=dict(cached_tokens=cache)))

        args = SimpleNamespace(model="nemochonk", quant="UD-Q2_K_XL", context=65536, tokens=8000, port=1234, seed=42, monitor=False, edit=False)
        record = {"turns": []}
        snap = dict(pid=1, start_ticks=1, read_bytes=0, major_faults=0, available_kib=100, swap_kib=0)
        with (tempfile.TemporaryDirectory() as tmp, patch.object(agent.harness, "wait_health", return_value=1),
              patch.object(agent.urllib.request, "urlopen", api),
              patch.object(agent, "corpus", return_value="data\n" * 10000),
              patch.object(agent, "snapshot", return_value=snap),
              patch.object(agent.chat_bench, "fetch", fetch), patch("builtins.print")):
            args.out = Path(tmp)
            agent.session(args, SimpleNamespace(pid=1), record, lambda: None)
        self.assertEqual(record["turns"][0]["committed_tps"], 40)
        self.assertEqual(requests[1]["messages"][-1]["tool_call_id"], "call_001")
        self.assertEqual(requests[2]["messages"][-2]["reasoning_content"], "previous thought")
        self.assertEqual(requests[0]["tools"], requests[2]["tools"])
