"""Offline tool-session and evidence gates, with no server or weights."""
import io
import json
from pathlib import Path
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch

from bench import long_agent as agent
from bench import long_agent_report as report_mod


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

    def test_report_parses_optional_turn_cache_telemetry(self):
        base_log = (
            "llama_context: n_ctx = 65536\n"
            "llama_context: n_ubatch = 4096\n"
            "K (q8_0) V (q8_0)\n"
            "NemoChonk-Nano-95B-A7B-Preview-GSQ-RCO-IQ2_S.gguf\n"
            "prompt eval time =   100.00 ms /    10 tokens\n"
            "| eval time =   200.00 ms /    11 tokens\n"
            "stop processing: n_tokens = 21, truncated = 0\n"
        )
        turn_line = (
            "llama_moe_cache: turn: small hits=120 misses=30 (80.00%) up=58.50MiB"
            " | pool hit=25 read=5 (9.50MiB, 310.5us/r) ring=243"
            " | prefetch=18 used=12 wasted=6 (35.10MiB)"
            " | ra ahead=4 late=1 miss=0 wait=2.5ms | borrow_fills=1\n"
        )
        rec = dict(
            model="nemochonk", ok=False, target=10, context=65536,
            model_file="NemoChonk-Nano-95B-A7B-Preview-GSQ-RCO-IQ2_S.gguf",
            turns=[dict(
                turn="lookup", finish="tool_calls",
                timings=dict(prompt_n=10, cache_n=0, prompt_ms=100.0, predicted_n=11, predicted_ms=200.0),
                first_ms=10.0, visible_ms=None, http_ms=300.0, committed_tps=50.0,
                gaps_ms=dict(p50=10.0, p95=15.0, p99=20.0),
            )],
        )
        with tempfile.TemporaryDirectory() as tmp:
            p = Path(tmp)
            (p / "record.json").write_text(json.dumps(rec))
            (p / "server.log").write_text(base_log)
            without = report_mod.report(p)
            self.assertNotIn("moe_cache", without["turns"][0])
            (p / "server.log").write_text(base_log + turn_line)
            with_tc = report_mod.report(p)
            mc = with_tc["turns"][0]["moe_cache"]
            self.assertEqual((mc["small_hits"], mc["small_misses"], mc["pool_read"], mc["prefetch_used"], mc["borrow_fills"]),
                             (120, 30, 5, 12, 1))
            self.assertEqual(mc["pool_wait_per_read_us"], 310.5)
            self.assertEqual(mc["ring_slots"], 243)
            self.assertNotIn("staged_down_mib", mc)
            (p / "server.log").write_text(base_log + turn_line.rstrip("\n") + " staged_down=9931.57MiB\n")
            self.assertEqual(report_mod.report(p)["turns"][0]["moe_cache"]["staged_down_mib"], 9931.57)

    def test_warm_first_check_counts(self):
        warm = dict(server_timings=dict(cache_n=7900, prompt_n=200, predicted_n=10),
                    usage=dict(prompt_tokens=8100, completion_tokens=10, prompt_tokens_details=dict(cached_tokens=7900)))
        agent.check_counts(warm, 8100, 8000, warm_first=True)
        cold = dict(server_timings=dict(cache_n=0, prompt_n=8100, predicted_n=10),
                    usage=dict(prompt_tokens=8100, completion_tokens=10, prompt_tokens_details=dict(cached_tokens=0)))
        with self.assertRaisesRegex(ValueError, "unexpected cold replay"):
            agent.check_counts(cold, 8100, 8000, warm_first=True)

    def test_warm_session_two_seeds_and_report_rows(self):
        calls = []
        fetch_calls = []

        def api(req, **kwargs):
            url = req.full_url
            calls.append(url)
            if url.endswith("/props"):
                result = dict(total_slots=1, chat_template="test", build_info="test",
                              model_path="NemoChonk-Nano-95B-A7B-Preview-GSQ-RCO-IQ2_S.gguf",
                              default_generation_settings=dict(n_ctx=65536, params={"speculative.types": "none"}))
            elif url.endswith("/apply-template"):
                result = dict(prompt=str(json.loads(req.data)["messages"]))
            elif url.endswith("/tokenize"):
                result = dict(tokens=[1] * 8000)
            elif url.endswith("/completion"):
                result = dict(timings=dict(prompt_n=8000, prompt_ms=300.0))
            elif url.endswith("/slots/0?action=save"):
                (args.slot_cache / "prefix.bin").write_bytes(b"SLOTDATA")
                result = dict(id_slot=0, filename="prefix.bin", n_saved=8000, n_written=8, timings=dict(save_ms=12.0))
            elif url.endswith("/slots/0?action=restore"):
                result = dict(id_slot=0, filename="prefix.bin", n_restored=8000, n_read=8, timings=dict(restore_ms=6.0))
            else:
                raise AssertionError(url)
            return io.BytesIO(json.dumps(result).encode())

        def fetch(a, data, headers, on_progress=None):
            payload = json.loads(data)
            fetch_calls.append((payload["seed"], payload.get("return_progress", False), on_progress is not None))
            i = (len(fetch_calls) - 1) % 3
            if on_progress is not None:
                on_progress(dict(total=8000, cache=7996, processed=4, time_ms=5.0))
            tcalls = agent.repo_session.read_call(agent.FACTS["artifact"], "", 1)[0]["tool_calls"]
            answer = json.dumps(dict(owner="lyra-3158", build="norwood-8206", release="kestrel-1913"))
            return dict(finish_reason="stop" if i else "tool_calls", reasoning="previous thought",
                        content=["", answer, "taiga-6047"][i], tool_calls=[] if i else tcalls,
                        client=dict(elapsed_ms=900, first_output_ms=12, first_content_ms=None, output_gap_ms={}),
                        server_timings=dict(cache_n=7996, prompt_n=4, prompt_ms=25.0,
                                            predicted_ms=500.0, predicted_n=21),
                        usage=dict(prompt_tokens=8000, completion_tokens=21, prompt_tokens_details=dict(cached_tokens=7996)))

        with tempfile.TemporaryDirectory() as tmp:
            p = Path(tmp)
            args = SimpleNamespace(model="nemochonk", quant="GSQ-RCO-IQ2_S", context=65536, tokens=8000,
                                   port=1234, seed=44, seeds=[44, 42], slot_cache=p / "slots", reuse_prefix=False,
                                   monitor=False, edit=False, out=p)
            record = dict(model="nemochonk", ok=False, target=8000, context=65536, edit=False,
                          response_audit=True, mode="warm_multi_seed", turns=[])
            snap = dict(pid=1, start_ticks=1, read_bytes=0, major_faults=0, available_kib=100, swap_kib=0)
            with (patch.object(agent.harness, "wait_health", return_value=1),
                  patch.object(agent.urllib.request, "urlopen", api),
                  patch.object(agent, "corpus", return_value="data\n" * 10000),
                  patch.object(agent, "snapshot", return_value=snap),
                  patch.object(agent.chat_bench, "fetch", fetch), patch("builtins.print")):
                agent.warm_session(args, SimpleNamespace(pid=1), record, lambda: None)

            self.assertEqual(sum(u.endswith("/completion") for u in calls), 1)
            self.assertEqual(sum(u.endswith("/slots/0?action=save") for u in calls), 1)
            self.assertEqual(sum(u.endswith("/slots/0?action=restore") for u in calls), 2)
            self.assertEqual(fetch_calls, [
                (44, True, True), (44, False, False), (44, False, False),
                (42, True, True), (42, False, False), (42, False, False),
            ])
            self.assertTrue((p / "s44-lookup.json").exists())
            self.assertTrue((p / "s42-follow.json").exists())

            record["ok"] = True
            (p / "record.json").write_text(json.dumps(record))
            log_lines = [
                "llama_context: n_ctx = 65536",
                "llama_context: n_ubatch = 4096",
                "K (q8_0) V (q8_0)",
                "NemoChonk-Nano-95B-A7B-Preview-GSQ-RCO-IQ2_S.gguf",
                "prompt eval time =   300.00 ms /  8000 tokens",
                "stop processing: n_tokens = 8000, truncated = 0",
            ]
            for _ in range(6):
                log_lines.extend([
                    "prompt eval time =    25.00 ms /     4 tokens",
                    "| eval time =   500.00 ms /    21 tokens",
                    "stop processing: n_tokens = 8021, truncated = 0",
                ])
            (p / "server.log").write_text("\n".join(log_lines) + "\n")
            rows = report_mod.report_rows(p)
            self.assertEqual(len(rows), 2)
            self.assertEqual([r["sampling"]["seed"] for r in rows], [44, 42])
            self.assertTrue(all(r["mode"] == "warm_multi_seed" for r in rows))

            # Verify early abort when lookup reports a cold prompt_progress event.
            def cold_fetch(a, data, headers, on_progress=None):
                on_progress(dict(total=8000, cache=0, processed=16, time_ms=100.0))
                raise AssertionError("should have aborted on cold prompt_progress")

            args2 = SimpleNamespace(model="nemochonk", quant="GSQ-RCO-IQ2_S", context=65536, tokens=8000,
                                    port=1234, seed=44, seeds=[44], slot_cache=p / "slots", reuse_prefix=True,
                                    monitor=False, edit=False, out=p)
            rec2 = dict(model="nemochonk", ok=False, target=8000, context=65536, edit=False,
                        response_audit=True, mode="warm_multi_seed", turns=[])
            with (patch.object(agent.harness, "wait_health", return_value=1),
                  patch.object(agent.urllib.request, "urlopen", api),
                  patch.object(agent, "corpus", return_value="data\n" * 10000),
                  patch.object(agent, "snapshot", return_value=snap),
                  patch.object(agent.chat_bench, "fetch", cold_fetch), patch("builtins.print"),
                  self.assertRaisesRegex(ValueError, "unexpected cold replay")):
                agent.warm_session(args2, SimpleNamespace(pid=1), rec2, lambda: None)
