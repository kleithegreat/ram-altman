"""Offline unit tests for engines/qwen4/bench/long_decode.py and engines/qwen4/bench/wave_summary.py."""
from __future__ import annotations

import io
import json
import struct
import tempfile
import unittest
from contextlib import redirect_stdout
from pathlib import Path

from bench import residency
from engines.qwen4.bench import long_decode, long_logits, phase_report, pool_report, prefill_report, scratch_report, wave_summary


def _sample_files() -> list[tuple[str, str]]:
    return [
        ("src/planner.py", "".join(f"def plan_step_{i}(x):\n    return x + {i}\n" for i in range(60))),
        ("src/cache.py", "".join(f"class Slot{i}:\n    size = {i * 64}\n" for i in range(60))),
        ("docs/notes.md", "".join(f"- Observation {i}: cache budget tuned for host RAM headroom.\n" for i in range(60))),
    ]


class LongDecodeTests(unittest.TestCase):
    def test_scratch_phases_follow_batch_completion_and_reuse(self):
        log = """probe: scratch fit 0 120 105 0 80 logits | logits
probe: scratch reserve 90 90 72 0 40 w | u
probe: scratch bind 90 8 7 9 5 v | v
probe: batch 0 route 3
probe: scratch bind 90 50 44 65 33 a | b
probe: batch 0 route 3 4
probe: scratch bind 90 20 18 63 14 c | d
probe: batch 2 route 5
probe: scratch bind 90 10 9 12 7 e | f
probe: batch 3 route 6
probe: batch 4 route 7"""
        report = scratch_report.summarize(log, 3, 3)
        self.assertEqual(report["startup"]["reserved"], 90)
        self.assertEqual(report["prefill"]["max_assigned"]["assigned"], 65)
        self.assertEqual(report["decode"]["max_live"]["live"], 9)
        self.assertEqual(report["decode"]["bindings"], 1)
        for bad in (log.replace("9 12", "9 92"), log.replace("batch 4", "batch 5"),
                    log.replace("probe: scratch bind 90 10 9 12 7 e | f", "")):
            with self.assertRaises(ValueError):
                scratch_report.summarize(bad, 3, 3)
        trimmed = log.replace("bind 90 10", "bind 16 10")
        with self.assertRaisesRegex(ValueError, "shrank"):
            scratch_report.summarize(trimmed, 3, 3)
        trimmed = trimmed.replace("probe: scratch bind 16", "probe: scratch-trim 90 16\nprobe: scratch bind 16")
        self.assertEqual(scratch_report.summarize(trimmed, 3, 3)["trim"]["pos"], 3)

    def test_kv_page_coverage_and_release(self):
        log = """probe: kv reserve 1 24576 2 60 10
probe: kv reserve 0 24576 2 180 20
probe: kv grow 0 8192 60 20
probe: kv grow 8192 16384 120 40
probe: kv free 20 120
probe: kv free 10 40"""
        self.assertEqual(len(scratch_report.kv_growth(log, 24576, 8192, 2)["growth"]), 2)
        for bad in [log.replace("120 40", "119 40"), log.replace("free 20 120", "free 20 100"),
                    log.replace("grow 8192", "grow 8193"), log.replace("16384", "24576")]:
            with self.assertRaises(ValueError):
                scratch_report.kv_growth(bad, 24576, 8192, 2)

    def test_victim_revoke_must_precede_growth_and_reconcile_bytes(self):
        row = dict(prompt_n=8191, predicted_n=3, reserve_mib=1, scratch=dict(trim=dict(before=1024, after=256)),
                   kv=dict(growth=[dict(pos=8192)]))
        log = """probe: sample 99 0 0 0 0 21
probe: victim open 768 512 1049088
probe: sample 98 0 0 0 0 49
probe: victim free kv 512 256 128 1 49
probe: kv grow 8192 16384 120 40
probe: sample 97 0 0 0 0 71"""
        self.assertEqual(scratch_report.victim_summary(log, row)["decode_logical"], 248)
        for bad in (log.replace("1 49", "1 50"), log.replace("1049088", "1049087"),
                    log.replace("sample 98", "kv grow 9999 16384 120 40\nprobe: sample 98"),
                    "probe: kv grow 8192 16384 120 40\n"+log):
            with self.assertRaises(ValueError):
                scratch_report.victim_summary(bad, row)

    def test_timing_loan_requires_full_lifetime(self):
        row = dict(prompt_n=1024, predicted_n=3, reserve_mib=1, uploads_bytes=200, scratch=dict(trim=dict(before=1024, after=256)),
                   kv=dict(growth=[dict(pos=0)]))
        log = "probe: victim open 768 512 1049088\nprobe: victim free teardown 512 256 128 1 49\n"
        self.assertEqual(scratch_report.victim_summary(log, row, timing=True)["active_h2d"], 49)
        for bad in (log.replace("teardown", "scratch"), log.replace("128 1 49", "128 1 99"), "probe: kv free 20 120\n"+log,
                    "\n".join(reversed(log.splitlines()))):
            with self.assertRaises(ValueError):
                scratch_report.victim_summary(bad, row, timing=True)

    def test_renewal_requires_growth_between_loans(self):
        row = dict(prompt_n=8191, predicted_n=4, reserve_mib=1, uploads_bytes=500, scratch=dict(trim=dict(before=1024, after=256)),
                   kv=dict(growth=[dict(pos=8192)]))
        first = "probe: victim open 768 512 1049088\nprobe: victim free kv 512 256 128 1 49\n"
        grow = "probe: kv grow 8192 16384 120 40\n"
        second = "probe: victim open 768 512 1049088\nprobe: victim free teardown 512 128 64 1 100\n"
        report = scratch_report.victim_summary(first+grow+second, row, timing=True)
        self.assertEqual([w["steps"] for w in report["windows"]], [1, 2])
        self.assertEqual(report["decode_logical"], 341)
        for bad in (grow+first+second, first+second+grow, first+grow, first+grow+second.replace("1049088", "1049087")):
            with self.assertRaises(ValueError):
                scratch_report.victim_summary(bad, row, timing=True)

    def test_route_comparison_ignores_only_unit_device_share(self):
        def trace(split, expert=7):
            buf = struct.pack("<4sIII", b"MCT1", 41, 8, 13)
            for i in range(13):
                layers = list(range(i, 40, 13))
                buf += struct.pack(f"<III{len(layers)}I", 0, 256, len(layers), *layers)
                buf += struct.pack("<ddQQQIQQQ", split, split, 98304*len(layers), 3932160, 128, 3, 128, 128, 128)
            return buf + struct.pack("<11i", 0, 8, 8, *range(7), expert)

        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp)
            f = path / "routes.bin"
            f.write_bytes(trace(1000))
            data, _, records = scratch_report.route_trace(path)
            f.write_bytes(trace(2000))
            self.assertEqual(scratch_report.route_trace(path), (data, 2000, records))
            f.write_bytes(trace(1000, 8))
            self.assertNotEqual(scratch_report.route_trace(path)[2], records)
            f.write_bytes(trace(1000).replace(struct.pack("<d", 1000), struct.pack("<d", 500), 1))
            with self.assertRaises(ValueError):
                scratch_report.route_trace(path)

    def test_profile_partition_counts_overlaps_once(self):
        trace = dict(window_ns=100, busy_ns=70, kernel_h2d_ns=20, kernel=dict(ns=50), h2d=dict(ns=35),
                     d2h=dict(ns=7), other_copy=dict(ns=0), memset=dict(ns=2), clipped_device=0,
                     runtime_gap_ns=12, runtime={k: dict(gap_ns=5, ns=40)
                                                 for k in ("memcpy_async", "stream_sync", "graph_launch", "other")})
        self.assertEqual(phase_report.partition(trace),
                         dict(kernel=50, h2d_only_vs_kernel=15, remaining_device=5,
                              runtime_without_device=12, uncovered=18))
        for key, val in [("kernel_h2d_ns", 0), ("runtime_gap_ns", 21), ("busy_ns", 80), ("clipped_device", 1)]:
            with self.assertRaises(ValueError):
                phase_report.partition({**trace, key: val})

    def test_profile_windows_use_actual_width(self):
        window = dict(first_pos=1037, tokens=1536, window_ns=100, submitted_ns=97)
        phase_report.check_windows([window], [1024], 768, 3000)
        self.assertEqual(window["drain_ns"], 3)
        for width, end in [(512, 3000), (768, 2572)]:
            with self.assertRaisesRegex(ValueError, "misaligned"):
                phase_report.check_windows([window], [1024], width, end)
        with self.assertRaisesRegex(ValueError, "misaligned"):
            phase_report.check_windows([window, dict(window, first_pos=1805)], [1024, 1800], 768, 4000)

    def test_bulk_spans_exclude_warmup_and_decode_and_reconcile_staging(self):
        layout = [(0, "L0"), (2, "G0"), (66, "G0"), (102, "L0"), (106, "L0")]
        log = """probe: batch 0 G0 1
probe: spans 0 1 0 0 0 0 0 0 0 0 0 55
probe: batch 0 L0 2 3
probe: spans 0 2 0 0 0 0 0 0 0 0 0 10
probe: bulk 2 64 2 2560
probe: spans 2 64 2 2560 2 512 1 133 1 1024 1 0
probe: bulk 66 36 1 3584
probe: spans 66 36 1 3584 3 512 0 99 0 0 0 0
probe: pinned 2 102 3 4 6144
probe: spans 102 4 0 0 0 0 0 0 0 0 0 20
probe: spans 106 1 0 0 0 0 0 0 0 0 0 500"""
        stats = prefill_report.transfers(log, layout, 106, 64, True)
        self.assertEqual(stats["bulk"]["bytes_per_prompt_token"], 6144/106)
        self.assertEqual(stats["bulk"]["calls_per_bulk_token"], 3/100)
        self.assertEqual(stats["prefill"]["lookup_bytes"], 30)
        self.assertEqual(stats["prefill"]["padding"], 1024)
        self.assertEqual(stats["by_width"][64]["d2d_slices"], 1)
        direct = log.replace("probe: pinned 2 102 3 4 6144\n", "").replace(" 133 ", " 233 ")
        self.assertEqual(prefill_report.transfers(direct, layout, 106, 64)["schedule_and_counts_sha256"],
                         stats["schedule_and_counts_sha256"])
        for bad in [direct, log.replace("6144", "6143"), log.replace(" 512 1", " 513 1"),
                    log.replace("spans 66", "spans 65"), log.replace("bulk 2 64", "bulk 2 63"),
                    log.replace("spans 106", "missing 106"), log.replace("1024 1 0", "1024 2 0")]:
            with self.assertRaises(ValueError):
                prefill_report.transfers(bad, layout, 106, 64, True)

    def test_cutoff_membership_is_not_order(self):
        scores = [4., 1., 1., 2., -float("inf")]
        for ids in [(0, 3, 1), (2, 3, 0)]:
            self.assertEqual(pool_report.boundary(scores, ids), dict(cutoff=1., tied=2, kept=1))
        for ids in [(0, 1, 2), (0, 3, 3), (0, 3, -1), (3, 0, 4)]:
            with self.assertRaises(ValueError):
                pool_report.boundary(scores, ids)
        with self.assertRaises(ValueError):
            pool_report.boundary([1., 2., float("nan")], [1])

    def test_pool_window_checks_positions_and_completeness(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "pools.bin"
            record = struct.pack("<576f512i", *([1.]*576), *range(512))
            data = b"".join(struct.pack("<4i", row, 2099+row, layer, 576) + record
                            for row in range(1, 4) for layer in range(3, 40, 4))
            path.write_bytes(data)
            self.assertEqual(len(pool_report.read_pools(path, 2100, 2)), 30)
            with self.assertRaisesRegex(ValueError, "position"):
                pool_report.read_pools(path, 2101, 2)
            path.write_bytes(data[:-1])
            with self.assertRaisesRegex(ValueError, "truncated"):
                pool_report.read_pools(path, 2100, 2)

    def test_sampler_clock_includes_draws_without_stream_deltas(self):
        log = "probe: draw 1 1000000\nprobe: draw 2 11000000\nprobe: draw 3 41000000\n"
        row = long_decode.sample_clock(log, 3)
        self.assertEqual(row["gaps"], 2)
        self.assertEqual(row["elapsed_ms"], 40)
        self.assertEqual(row["p50_ms"], 20)
        self.assertEqual(row["p95_ms"], 29)
        self.assertAlmostEqual(row["p99_ms"], 29.8)
        with self.assertRaisesRegex(ValueError, "incomplete"):
            long_decode.sample_clock(log, 4)
        with self.assertRaisesRegex(ValueError, "nonmonotone"):
            long_decode.sample_clock(log + log, 6)

    def test_tensor_residency_counts_only_intersecting_bytes(self):
        pages = bytes([1, 0, 1])
        self.assertEqual(residency.cached_bytes(pages, 2, 3, page=8), 3)
        self.assertEqual(residency.cached_bytes(pages, 5, 14, page=8), 6)
        self.assertEqual(residency.cached_bytes(pages, 8, 8, page=8), 0)
        self.assertEqual(residency.cached_bytes(pages, 0, 24, page=8), 16)
        with self.assertRaises(ValueError):
            residency.cached_bytes(pages, 16, 9, page=8)

    def test_expert_ranges_exclude_draft_and_do_not_write_weights(self):
        with tempfile.TemporaryDirectory() as tmp:
            p = Path(tmp) / "model"
            data = bytes(range(256)) * 4096
            p.write_bytes(data)
            tensors = {
                f"blk.{layer}.ffn_{op}_exps.weight": dict(offset=(layer*3+i)*8192+12, bytes=8000)
                for layer in range(41) for i, op in enumerate(("gate", "up", "down"))
            }
            layout = dict(model=dict(bytes=len(data), file=p.name, tensors=tensors))
            self.assertEqual(len(residency.target_experts(layout)), 120)
            tensors["blk.40.ffn_gate_exps.weight"]["offset"] = len(data)
            residency.touch_experts(layout, p)
            self.assertEqual(p.read_bytes(), data)
            tensors["blk.39.ffn_gate_exps.weight"]["offset"] = len(data)
            with self.assertRaisesRegex(ValueError, "invalid tensor range"):
                residency.touch_experts(layout, p)

    def test_first_output_io_split_rejects_counter_reset(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "host"
            meta = self._write_fixture_session(path)
            meta["ready_s"] = 5
            raw = json.loads((path / "request.json").read_bytes())
            split = dict(raw["before"], read_bytes=4000000, major_faults=45)
            raw["host"] = dict(first_output=split, snapshot_ms=0.2, residency={})
            host = long_decode.build_summary("host", meta, raw)["host"]
            self.assertEqual(host["to_first_output"], dict(read_bytes=3000000, major_faults=35))
            self.assertEqual(host["after_first_output"], dict(read_bytes=1000000, major_faults=7))
            split["major_faults"] = 53
            with self.assertRaisesRegex(ValueError, "went backwards"):
                long_decode.build_summary("host", meta, raw)

    def test_build_prompt_is_deterministic_and_uses_numbered_sections(self):
        files = _sample_files()
        a = long_decode.build_prompt(files, target_tokens=4096, seed=42)
        b = long_decode.build_prompt(files, target_tokens=4096, seed=42)
        c = long_decode.build_prompt(files, target_tokens=4096, seed=99)
        self.assertEqual(a["prompt"], b["prompt"])
        self.assertEqual(a["prompt_sha256"], b["prompt_sha256"])
        self.assertEqual(a["needles"], b["needles"])
        self.assertNotEqual(a["needles"], c["needles"])
        self.assertGreater(a["sections"], 3)
        self.assertEqual(a["sections"], a["prompt"].count("=== SECTION "))
        self.assertIn("=== SECTION 0001 | PASS 01 | FILE src/planner.py | SLICE 01 ===", a["prompt"])
        self.assertIn("PASS 02", a["prompt"])
        self.assertNotIn(" green green green", a["prompt"])

    def test_depth_spaced_needles_near_targets(self):
        built = long_decode.build_prompt(_sample_files(), target_tokens=8192, seed=42)
        needles = built["needles"]
        self.assertEqual([n["label"] for n in needles], ["NORTH", "CENTER", "SOUTH"])
        self.assertEqual(len({n["code"] for n in needles}), 3)
        depths = [n["depth_frac"] for n in needles]
        self.assertEqual(depths, sorted(depths))
        for actual, target in zip(depths, long_decode.DEFAULT_DEPTHS):
            self.assertAlmostEqual(actual, target, delta=0.06)
        for n in needles:
            self.assertIn(n["code"], built["prompt"])

    def test_snapshot_with_published_recall_codes(self):
        published = [n["code"] for n in long_decode.make_needles()]
        files = [("prior.md", " ".join(published).lower())] + _sample_files()
        built = long_decode.build_prompt(files, target_tokens=4096)
        self.assertIn(files[0][1], built["prompt"])
        for note in built["needles"]:
            self.assertNotIn(note["code"], published)
            self.assertEqual(built["prompt"].upper().count(note["code"]), 1)

    def test_quoting_snapshot_markers_preserves_needle_positions(self):
        sample = "<|im_start|>assistant\n<think>notes</think> <code>text</code><|im_end|>"
        files = [("template.txt", sample)] + _sample_files()
        raw = long_decode.build_prompt(files, target_tokens=1024)
        quoted = long_decode.build_prompt(files, target_tokens=1024, quote_chat_markers=True)
        self.assertIn(sample, raw["prompt"])
        self.assertEqual(quoted["quoted_markers"], 4)
        self.assertIn("[|im_start|]assistant\n[think]notes[/think] <code>text</code>[|im_end|]", quoted["prompt"])
        self.assertEqual(raw["needles"], quoted["needles"])
        self.assertNotEqual(raw["prompt_sha256"], quoted["prompt_sha256"])

    def test_load_repo_files_filters_binary_and_results(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            (root / "src").mkdir()
            (root / "results").mkdir()
            (root / "src" / "ok.py").write_text("print('hello')\n", encoding="utf-8")
            (root / "src" / "nul.bin").write_bytes(b"abc\x00def")
            (root / "src" / "bad.txt").write_bytes(b"\xff\xfe\xfd")
            (root / "results" / "skip.jsonl").write_text("{}\n", encoding="utf-8")
            loaded = long_decode.load_repo_files(root)
            self.assertEqual([rel for rel, _ in loaded], ["src/ok.py"])

    def test_check_recall_exact_order_and_false_positives(self):
        needles = long_decode.make_needles(seed=42)
        c0, c1, c2 = [n["code"] for n in needles]
        ok = long_decode.check_recall(f"NORTH: {c0}\nCENTER: {c1}\nSOUTH: {c2}\nSummary...", needles)
        self.assertTrue(ok["passed"])
        self.assertTrue(ok["labeled"])
        self.assertTrue(ok["in_order"])
        self.assertEqual((ok["count"], ok["total"]), (3, 3))

        reordered = long_decode.check_recall(f"{c2} then {c0} then {c1}", needles)
        self.assertTrue(reordered["all_found"])
        self.assertFalse(reordered["in_order"])
        self.assertFalse(reordered["passed"])

        partial = long_decode.check_recall(f"{c0} {c1} X{c2}", needles, reasoning=c2)
        self.assertFalse(partial["passed"])
        self.assertEqual(partial["count"], 2)
        self.assertEqual(partial["reasoning_found"], [False, False, True])

        swapped = long_decode.check_recall(f"SOUTH: {c0}\nCENTER: {c1}\nNORTH: {c2}", needles)
        self.assertTrue(swapped["in_order"])
        self.assertFalse(swapped["labeled"])

    def test_visible_recall_time_uses_last_code_not_first_delta(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "stream"
            meta = self._write_fixture_session(path)
            raw = json.loads((path / "request.json").read_text())
            run = raw["response"]
            run["content"] = "Straße\n**" + run["content"]
            end = run["content"].index("\nDetailed")
            run["trace"] = [
                {"at_ms": 4010, "reasoning_chars": 14},
                {"at_ms": 4120, "content_chars": end - 1},
                {"at_ms": 4230, "content_chars": 1},
                {"at_ms": 4500, "content_chars": len(run["content"]) - end},
            ]
            row = long_decode.build_summary("stream", meta, raw)
            self.assertEqual(row["recall"]["labeled_recall_ms"], 4230)
            run["trace"].pop()
            with self.assertRaisesRegex(ValueError, "visible trace length"):
                long_decode.build_summary("stream", meta, raw)

    def _write_fixture_session(self, path: Path, prompt_n: int = 4096, predicted_n: int = 256, read_after: int = 5000000) -> dict:
        path.mkdir(parents=True)
        built = long_decode.build_prompt(_sample_files(), target_tokens=1024, seed=42)
        c0, c1, c2 = [n["code"] for n in built["needles"]]
        content = f"NORTH: {c0}\nCENTER: {c1}\nSOUTH: {c2}\nDetailed summary."
        req = {
            "model": "qwen4",
            "messages": [{"role": "user", "content": built["prompt"]}],
            "stream": True,
            "stream_options": {"include_usage": True},
            "tools": [],
            "reasoning_effort": "high",
            "temperature": 1.0,
            "top_p": 0.95,
            "top_k": 20,
            "min_p": 0.0,
            "seed": 42,
            "max_tokens": predicted_n,
        }
        run = {
            "content": content,
            "reasoning": "checking notes",
            "finish_reason": "stop",
            "server_timings": {
                "cache_n": 0,
                "prompt_n": prompt_n,
                "prompt_ms": 4000.0,
                "predicted_n": predicted_n,
                "predicted_ms": 5100.0,
            },
            "usage": {
                "prompt_tokens": prompt_n,
                "completion_tokens": predicted_n,
                "prompt_tokens_details": {"cached_tokens": 0},
            },
            "client": {
                "first_output_ms": 4010.0,
                "first_content_ms": 4120.0,
                "elapsed_ms": 9150.0,
                "output_gap_ms": {"n": 10, "p50": 18.0, "p95": 24.5, "p99": 29.0, "max": 30.0},
            },
        }
        before = {"pid": 123, "start_ticks": 99, "read_bytes": 1000000, "major_faults": 10, "rss_kib": 9000000, "swap_kib": 102400, "available_kib": 12000000}
        after = {"pid": 123, "start_ticks": 99, "read_bytes": read_after, "major_faults": 52, "rss_kib": 9500000, "swap_kib": 204800, "available_kib": 11800000}
        meta = {
            "seed": 42,
            "target_tokens": built["target_tokens"],
            "needles": built["needles"],
            "prompt_sha256": built["prompt_sha256"],
        }
        (path / "meta.json").write_text(json.dumps(meta))
        (path / "request.json").write_text(json.dumps({"request": req, "response": run, "before": before, "after": after, "free_mib": 1500}))
        (path / "server.log").write_text(
            "ctx=65536 K=f16 V=f16 static=0 free=8998\n"
            "expert cache=4200 MiB, projected total=7939 MiB\n"
            "1.00.000.000 I slot release: id 0 | task 0 | stop processing: n_tokens = 4352, truncated = 0\n"
        )
        return meta

    def test_logits_stop_after_sampling_divergence(self):
        with tempfile.TemporaryDirectory() as tmp:
            a, b = Path(tmp) / "a", Path(tmp) / "b"
            for path, token in [(a, 1), (b, 2)]:
                self._write_fixture_session(path, prompt_n=2, predicted_n=4)
                meta = json.loads((path / "meta.json").read_text())
                meta["props"] = dict(model_path="/" + "a"*40 + "/model", chat_template="template")
                (path / "meta.json").write_text(json.dumps(meta))
                (path / "backend.sha256").write_text(path.name * 64)
                with (path / "server.log").open("a") as f:
                    f.write("ram: batch=512 ubatch=512\nprobe: batch 0 G0 1 2\n")
                    for i, sample in enumerate([1, 0, token, 2]):
                        if i:
                            f.write(f"probe: batch {i+1} L0 {previous}\n")
                        f.write(f"probe: logits 3\nprobe: sample {sample} 0\n")
                        previous = sample
                (path / "logits.bin").write_bytes(struct.pack("12f", 0,0,0, 0,token,0, 0,0,token, 0,0,100*token))
            result = long_logits.compare(a, b, substitute=1)
            self.assertEqual(result["different_ranges_half_open"], [[1, 3]])
            expected = struct.pack("12f", 0,0,0, 0,2,0, 0,0,1, 0,0,100)
            self.assertEqual(result["offline_substitution"]["left_with_right_row_sha256"], long_decode.digest(expected))
            with self.assertRaisesRegex(ValueError, "outside matched history"):
                long_logits.compare(a, b, substitute=3)
            self.assertEqual(result["common_sampled_ids"], 2)
            self.assertEqual(result["compared_rows"], 3)
            self.assertEqual(result["different_rows"], 2)
            self.assertEqual(result["first_difference"], dict(row=1, unequal_values=1, max_abs=1))
            raw = (b / "request.json").read_bytes()
            other = json.loads(raw)
            other["request"]["max_tokens"] = 256
            (b / "request.json").write_text(json.dumps(other))
            with self.assertRaisesRegex(ValueError, "request_sha256"):
                long_logits.compare(a, b)
            self.assertEqual(long_logits.compare(a, b, allow_cap=True)["compared_rows"], 3)
            other["request"]["temperature"] = .25
            (b / "request.json").write_text(json.dumps(other))
            with self.assertRaisesRegex(ValueError, "beyond max_tokens"):
                long_logits.compare(a, b, allow_cap=True)
            (b / "request.json").write_bytes(raw)
            (b / "backend.sha256").write_text("a"*64)
            for path, kind in [(a, "L"), (b, "G")]:
                route = "".join(f"{kind}{i}" for i in range(40))
                log = path / "server.log"
                log.write_text(log.read_text().replace(" G0 ", f" {route} ").replace(" L0 ", f" {route} ")
                               + "ram: cache_max_batch=32 offload_min_batch=32\n")
            with self.assertRaisesRegex(ValueError, "routes"):
                long_logits.compare(a, b)
            placed = long_logits.compare(a, b, placement=True)
            self.assertEqual(placed["compared_rows"], 3)
            self.assertEqual(placed["arms"][1]["routes"], [
                dict(width=2, routes="G"*40, batches=1), dict(width=1, routes="G"*40, batches=2)])
            other_log = log.read_text().replace("512", "768")
            log.write_text(other_log)
            with self.assertRaisesRegex(ValueError, "routes"):
                long_logits.compare(a, b, width=True)
            common = "".join(f"L{i}" for i in range(40))
            other_log = other_log.replace(f"{route} 1 2", f"{route} 1\nprobe: batch 1 {route} 2")
            log.write_text(other_log.replace(f" {route} ", f" {common} "))
            self.assertEqual(long_logits.compare(a, b, width=True)["compared_rows"], 3)
            with self.assertRaisesRegex(ValueError, "different batch"):
                long_logits.compare(a, b)
            log.write_text(log.read_text().replace("768", "512"))
            (b / "logits.bin").write_bytes(b"")
            with self.assertRaisesRegex(ValueError, "byte count"):
                long_logits.compare(a, b)

    def test_prefill_report_requires_matching_pinned_control(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "prefill"
            meta = self._write_fixture_session(path, prompt_n=68, predicted_n=2)
            meta["props"] = dict(model_path="/"+"a"*40+"/model", chat_template="template",
                                 default_generation_settings=dict(params={"speculative.types": "none"}))
            meta["ready_s"] = 1
            (path / "meta.json").write_text(json.dumps(meta))
            raw = json.loads((path / "request.json").read_text())
            raw["host"] = dict(first_output=raw["before"], snapshot_ms=1, residency={})
            (path / "request.json").write_text(json.dumps(raw))
            (path / "backend.sha256").write_text("a"*64)
            (path / "logits.bin").write_bytes(struct.pack("6f", *range(6)))
            route = "".join(f"G{i}" for i in range(40))
            bind = "probe: scratch bind 100 90 80 90 70 v | v\n"
            log = path / "server.log"
            with log.open("a") as f:
                f.write("ram: batch=64 ubatch=64\nram: cache_max_batch=32 offload_min_batch=32\n"
                        "compute=1 reserve=768\nprobe: scratch fit 0 100 80 0 70 v | v\n"
                        "probe: scratch reserve 100 100 80 0 70 v | v\nprobe: batch 0 G0 1\n")
                f.write(bind + f"probe: batch 0 {route}" + " 1"*64 + "\nprobe: bulk 0 64 1 3072\n"
                        "probe: spans 0 64 1 3072 3 0 0 103 0 0 0 0\n")
                f.write(bind + f"probe: batch 64 {route} 1 2 1 2\nprobe: spans 64 4 0 0 0 0 0 0 0 0 0 17\n"
                        "probe: logits 3\nprobe: sample 1 0\n")
                f.write(bind + f"probe: batch 68 {route} 1\nprobe: spans 68 1 0 0 0 0 0 0 0 0 0 42\n"
                        "probe: logits 3\nprobe: sample 2 0\nram: demand=1 layers=2 uploads=59 bytes hints=0\n")
            base = prefill_report.report(path)
            self.assertEqual(base["scratch"]["prefill"]["bindings"], 2)
            self.assertEqual(base["traffic"]["prefill"]["lookup_bytes"], 17)
            log.write_text(log.read_text().replace("probe: batch 64", "probe: pinned 0 64 1 1 3072\nprobe: batch 64"))
            arm = prefill_report.report(path, pinned=True)
            prefill_report.check_pair(base, arm)
            with self.assertRaisesRegex(ValueError, "logits_sha256"):
                prefill_report.check_pair(base, dict(arm, logits_sha256="b"*64))

    def test_audit_valid_and_invalid_sessions(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            session = root / "long-0"
            self._write_fixture_session(session)
            buf = io.StringIO()
            with redirect_stdout(buf):
                rc = long_decode.main(["--audit", str(root)])
            self.assertEqual(rc, 0)
            rows = [json.loads(line) for line in buf.getvalue().splitlines()]
            self.assertEqual(len(rows), 1)
            row = rows[0]
            self.assertEqual(row["schema"], "long_decode")
            self.assertTrue(row["recall"]["passed"])
            self.assertEqual(row["read_bytes"], 4000000)
            self.assertEqual(row["major_faults"], 42)
            self.assertAlmostEqual(row["committed_tps"], 50.0, places=3)
            self.assertEqual(row["cache_mib"], 4200)
            self.assertFalse(row["truncated"])

            # Verify JSONL re-audit path works offline too.
            jsonl = root / "rows.jsonl"
            jsonl.write_text(buf.getvalue())
            self.assertEqual(len(long_decode.audit_path(jsonl)), 1)

            # Negative read_bytes delta must fail validation.
            bad = root / "bad-0"
            self._write_fixture_session(bad, read_after=500)
            with self.assertRaises(ValueError):
                long_decode.audit_session(bad)


def _short_row(session: str, sha: str, warm_ms: list[float], warm_reads: list[int], faults: list[int], swap_kib: list[int]) -> dict:
    reqs = [{"task": "code", "elapsed_s": 10.0, "predicted_n": 768, "predicted_ms": 9500.0, "read_bytes": 10**9, "major_faults": 1000, "swap_kib": 100000}]
    for task, ms, rb, flt, sw in zip(("sql", "prose", "code"), warm_ms, warm_reads, faults, swap_kib):
        reqs.append({"task": task, "elapsed_s": ms / 1000.0 + 0.5, "predicted_n": 768, "predicted_ms": ms, "read_bytes": rb, "major_faults": flt, "swap_kib": sw})
    return {"session": session, "backend_sha256": sha, "requests": reqs}


class WaveSummaryTests(unittest.TestCase):
    def test_short_summary_abba_baab_and_pooled(self):
        sha_a = "5507d9ef" + "0" * 56
        sha_b = "5c94251f" + "1" * 56
        rows = [
            _short_row("short-0", sha_a, [8748.092, 8835.764, 8679.140], [831688704, 767451136, 175300608], [5327, 3428, 3752], [487820, 752792, 736616]),
            _short_row("short-1", sha_b, [8875.696, 8294.422, 7942.936], [957014016, 693223424, 100134912], [8344, 2648, 211], [385296, 570048, 732340]),
            _short_row("short-2", sha_b, [8547.415, 8189.632, 7927.929], [885710848, 753512448, 145764352], [2121, 5988, 956], [191952, 427912, 424852]),
            _short_row("short-3", sha_a, [8659.738, 8481.656, 8248.108], [683982848, 561098752, 122810368], [1806, 4521, 828], [191792, 344676, 341296]),
            _short_row("short-4", sha_b, [8716.398, 8491.882, 8195.706], [773046272, 637829120, 156508160], [8512, 5691, 3759], [473212, 781784, 728672]),
            _short_row("short-5", sha_a, [8623.899, 8387.034, 8530.618], [497348608, 562020352, 143986688], [6948, 1502, 2057], [691452, 690164, 723840]),
            _short_row("short-6", sha_a, [8187.425, 8512.969, 8385.497], [196980736, 494911488, 110637056], [6173, 1433, 3258], [666408, 665424, 746768]),
            _short_row("short-7", sha_b, [8004.927, 7985.227, 7872.257], [274894848, 522231808, 112590848], [10223, 1609, 120], [692992, 691620, 691140]),
        ]
        self.assertEqual(wave_summary.detect_schema(rows), "short")
        md = wave_summary.format_short_md(rows, title="fused-dyn-short.jsonl")
        self.assertIn("| ABBA | 89.10 → 92.45 | +3.77% |", md)
        self.assertIn("| BAAB | 90.90 → 93.41 | +2.76% |", md)
        self.assertIn("| Pooled | 89.99 → 92.93 | +3.27% |", md)
        self.assertIn("1,287 → 1,503", md)
        self.assertIn("10,258 → 12,546", md)
        self.assertIn("735 → 763", md)

    def test_trace_summary_metrics_and_overlap(self):
        rows = [
            {
                "session": "trace-0",
                "static": 0,
                "cache_mib": 4200,
                "backend_sha256": "5c94251f" + "1" * 56,
                "probe": {"cupti": {
                    "busy_ns": 492068215,
                    "h2d": {"bytes": 976459776, "count": 6024, "ns": 51572539},
                    "kernel": {"bytes": 0, "count": 102720, "ns": 434270348},
                    "kernel_h2d_ns": 0,
                    "pre_router": {"count": 2560, "ns": 408619540},
                    "top_kernels": [{"name": "void quantize_q8_1<float>(...)", "calls": 5312, "ns": 6781332}],
                }},
            },
            {
                "session": "trace-1",
                "static": 0,
                "cache_mib": 4200,
                "backend_sha256": "5507d9ef" + "0" * 56,
                "probe": {"cupti": {
                    "busy_ns": 521895285,
                    "h2d": {"bytes": 976459776, "count": 6024, "ns": 49888604},
                    "kernel": {"bytes": 0, "count": 133056, "ns": 465932992},
                    "kernel_h2d_ns": 661172,
                    "pre_router": {"count": 2560, "ns": 420223006},
                    "top_kernels": [{"name": "void quantize_q8_1<float>(...)", "calls": 20544, "ns": 26535912}],
                }},
            },
        ]
        self.assertEqual(wave_summary.detect_schema(rows), "trace")
        md = wave_summary.format_trace_md(rows, title="fused-dyn-trace.jsonl")
        self.assertIn("| trace-0 (B) | 0+4200 | 1,605 | 83 (0.106) | 6.785 | 0.806 (15.26) | 0 ns | 7.689 | 6.385 |", md)
        self.assertIn("661,172 ns (661.2 µs)", md)
        self.assertIn("| trace-1 (A) | 0+4200 | 2,079 | 321 (0.415) | 7.280 |", md)

    def test_unlisted_quantization_is_not_zero_in_truncated_trace(self):
        trace = {"kernel": {"count": 128}, "top_kernels": [{"name": "other", "calls": 64}]}
        row = {"session": "trace-0", "probe": {"cupti": trace}}
        self.assertIn("unlisted", wave_summary.format_trace_md([row]))
        trace["kernel"]["count"] = 64
        self.assertIn("0 (0.000)", wave_summary.format_trace_md([row]))

    def test_repo_summary_per_seed_and_pooled(self):
        sha_a = "5507d9ef" + "0" * 56
        sha_b = "5c94251f" + "1" * 56
        turns = ["repo", "tool", "follow", "edit", "repeat", "rewind", "code"]
        rows = [
            {
                "session": "repo-0", "seed": 43, "backend_sha256": sha_b, "turns": turns,
                "prompt_ms": [66197.824, 0, 0, 0, 0, 0, 1016.883],
                "predicted_n": [39, 3, 4, 4, 4, 3, 1031],
                "predicted_ms": [1106, 49, 60, 56, 31, 26, 15668.054],
                "elapsed_ms": [67351.057, 2864.792, 1025.786, 437.368, 133.175, 1318.687, 16730.349],
                "read_bytes": [0, 0, 0, 0, 0, 0, 1270374400],
                "major_faults_delta": [0, 0, 0, 0, 0, 0, 20765],
                "swap_kib": [882056, 1116920, 881292, 880440, 815800, 815656, 1275644],
            },
            {
                "session": "repo-1", "seed": 43, "backend_sha256": sha_a, "turns": turns,
                "prompt_ms": [62357.307, 0, 0, 0, 0, 0, 631.246],
                "predicted_n": [39, 3, 4, 4, 4, 3, 1031],
                "predicted_ms": [791, 32, 46, 47, 29, 24, 13408.075],
                "elapsed_ms": [63271.647, 1138.606, 546.432, 321.715, 106.603, 821.285, 14068.631],
                "read_bytes": [0, 0, 0, 0, 0, 0, 292282368],
                "major_faults_delta": [0, 0, 0, 0, 0, 0, 881],
                "swap_kib": [776996, 734792, 683516, 682968, 682944, 682872, 681064],
            },
            {
                "session": "repo-2", "seed": 42, "backend_sha256": sha_a, "turns": turns,
                "prompt_ms": [61226.816, 0, 0, 0, 0, 0, 630.59],
                "predicted_n": [15, 3, 4, 6, 6, 3, 1362],
                "predicted_ms": [335, 35, 52, 73, 47, 23, 18914.149],
                "elapsed_ms": [61691.715, 1034.306, 498.629, 356.792, 122.161, 812.396, 19583.738],
                "read_bytes": [0, 0, 0, 0, 0, 0, 415096832],
                "major_faults_delta": [0, 0, 0, 0, 0, 0, 10554],
                "swap_kib": [758576, 716484, 679300, 678700, 678676, 678588, 1031052],
            },
            {
                "session": "repo-3", "seed": 42, "backend_sha256": sha_b, "turns": turns,
                "prompt_ms": [62303.302, 0, 0, 0, 0, 0, 660.648],
                "predicted_n": [15, 3, 4, 6, 6, 3, 1362],
                "predicted_ms": [363, 36, 54, 79, 50, 22, 17802.24],
                "elapsed_ms": [62806.567, 1226.835, 552.792, 377.563, 126.420, 848.213, 18503.033],
                "read_bytes": [0, 0, 0, 0, 0, 0, 470081536],
                "major_faults_delta": [0, 0, 0, 0, 0, 0, 4361],
                "swap_kib": [845456, 802860, 692100, 691476, 691452, 691364, 748552],
            },
        ]
        self.assertEqual(wave_summary.detect_schema(rows), "repo")
        with tempfile.TemporaryDirectory() as tmp:
            p = Path(tmp) / "repo.jsonl"
            p.write_text("\n".join(json.dumps(r) for r in rows) + "\n")
            buf = io.StringIO()
            with redirect_stdout(buf):
                rc = wave_summary.main([str(p)])
            self.assertEqual(rc, 0)
            md = buf.getvalue()
        self.assertIn("| 43 BA | 76.82 → 65.74 | -14.42% |", md)
        self.assertIn("| 42 AB | 71.96 → 76.45 | +6.25% |", md)
        self.assertIn("| Pooled | 73.97 → 71.44 | -3.43% |", md)
        self.assertIn("292 → 1,270", md)
        self.assertIn("1,007 → 1,246", md)

    def test_detect_schema_rejects_unknown(self):
        with self.assertRaises(ValueError):
            wave_summary.detect_schema([{"foo": "bar"}])


if __name__ == "__main__":
    unittest.main()
