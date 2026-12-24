import io
import json
from pathlib import Path
import tempfile
import unittest

from engines.qwen4.bench import hc_import_diag as diag

SHA = "09695b3f85e2fdbf70bbd67c3727ded2b08474074c1ac991f94017c432877165"

LOG_A = """\
0.01.605.339 I slot launch_slot_: id  0 | task 0 | processing task, is_child = 0
0.04.915.055 I slot print_timing: id  0 | task 0 | prompt processing, n_tokens =   1184, progress = 0.02, t =   3.31 s / 357.74 tokens per second
0.06.072.839 I slot print_timing: id  0 | task 0 | prompt processing, n_tokens =   2208, progress = 0.04, t =   4.47 s / 494.24 tokens per second
0.08.500.000 I slot print_timing: id  0 | task 0 | prompt processing, n_tokens =   3232, progress = 0.06, t =   6.90 s / 468.41 tokens per second
1.02.391.369 I slot print_timing: id  0 | task 0 | prompt eval time =   60160.16 ms / 49957 tokens (    1.20 ms per token,   830.40 tokens per second)
RAM_HC_STATS disabled=0 post=3200 up=3200 widths=1:6400
"""

LOG_B = """\
0.01.700.000 I slot launch_slot_: id  0 | task 0 | processing task, is_child = 0
0.07.240.000 I slot print_timing: id  0 | task 0 | prompt processing, n_tokens =   2208, progress = 0.04, t =   5.54 s / 398.56 tokens per second
0.10.100.000 I slot print_timing: id  0 | task 0 | prompt processing, n_tokens =   3232, progress = 0.06, t =   8.40 s / 384.76 tokens per second
0.59.070.000 I slot print_timing: id  0 | task 0 | prompt eval time =   57370.00 ms / 49957 tokens (    1.15 ms per token,   870.77 tokens per second)
RAM_HC_STATS disabled=1 post=0 up=0 widths=none
"""


def write_session(root, name, log, prompt_ms, read_bytes, major_faults, swap_kib, rss_kib=13800000, sha=SHA):
    path = root / name
    path.mkdir(parents=True)
    (path / "server.log").write_text(log)
    turn = {
        "turn": "repo",
        "timings": {"cache_n": 0, "prompt_n": 49957, "predicted_n": 39, "prompt_ms": prompt_ms, "predicted_ms": 600.0},
        "read_bytes": read_bytes,
        "major_faults": major_faults,
        "swap_kib": swap_kib,
        "rss_kib": rss_kib,
    }
    (path / "turns.jsonl").write_text(json.dumps(turn, separators=(",", ":")) + "\n")
    if sha is not None:
        (path / "backend.sha256").write_text(sha + "\n")
    return path


class HcImportDiagTest(unittest.TestCase):
    def test_build_order(self):
        self.assertEqual(diag.build_order(), "ABBA")
        self.assertEqual(diag.build_order(pairs=1), "AB")
        self.assertEqual(diag.build_order(pairs=2), "ABBA")
        self.assertEqual(diag.build_order(pairs=4), "ABBABAAB")
        self.assertEqual(diag.build_order(order="BAAB"), "BAAB")
        with self.assertRaises(ValueError):
            diag.build_order(pairs=0)
        with self.assertRaises(ValueError):
            diag.build_order(order="AX")

    def test_parse_hc_stats_variants(self):
        self.assertEqual(
            diag.parse_hc_stats("prefix\nRAM_HC_STATS disabled=0 post=80 up=80 widths=1:160\n"),
            {"disabled": False, "post": 80, "up": 80, "widths": {"1": 160}},
        )
        self.assertEqual(
            diag.parse_hc_stats("RAM_HC_STATS disabled=1 post=0 up=0 widths=none\n"),
            {"disabled": True, "post": 0, "up": 0, "widths": {}},
        )
        self.assertEqual(
            diag.parse_hc_stats("RAM_HC_STATS disabled=0 post=10 up=10 widths=1:18,other:2\n"),
            {"disabled": False, "post": 10, "up": 10, "widths": {"1": 18, "other": 2}},
        )
        self.assertEqual(
            diag.parse_hc_stats("RAM_HC_STATS disabled=0 post=0 up=0 widths=\n"),
            {"disabled": False, "post": 0, "up": 0, "widths": {}},
        )
        self.assertIsNone(diag.parse_hc_stats("no stats line here\n"))
        with self.assertRaises(ValueError):
            diag.parse_hc_stats("RAM_HC_STATS disabled=0 post=1 up=1 widths=bad\n")
        with self.assertRaises(ValueError):
            diag.parse_hc_stats(
                "RAM_HC_STATS disabled=0 post=1 up=1 widths=1:2\n"
                "RAM_HC_STATS disabled=0 post=2 up=2 widths=1:4\n"
            )

    def test_parse_timestamp(self):
        self.assertAlmostEqual(diag.parse_timestamp("0.01.605.339"), 1.605339)
        self.assertAlmostEqual(diag.parse_timestamp("1.02.391.369"), 62.391369)
        self.assertAlmostEqual(diag.parse_timestamp("5.54"), 5.54)

    def test_parse_import_progress_and_alignment(self):
        p_a = diag.parse_import_progress(LOG_A)
        p_b = diag.parse_import_progress(LOG_B)
        self.assertAlmostEqual(p_a["task_start_log_s"], 1.605339)
        self.assertEqual(sorted(p_a["markers"]), [1184, 2208, 3232])
        self.assertAlmostEqual(p_a["markers"][2208], 6.072839)
        self.assertAlmostEqual(p_a["marker_elapsed"][2208], 4.47)
        self.assertAlmostEqual(p_a["total_prefill_s"], 60.16016)
        self.assertEqual(sorted(p_b["markers"]), [2208, 3232])
        self.assertAlmostEqual(p_b["marker_elapsed"][2208], 5.54)
        self.assertAlmostEqual(p_b["total_prefill_s"], 57.37)

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            s0 = write_session(root, "hc-0", LOG_A, 60160.16, 3300000000, 167084, 1052000)
            s1 = write_session(root, "hc-1", LOG_B, 57370.0, 3140000000, 29478, 998000)
            rows = diag.align_sessions([diag.parse_session(s0, arm="A"), diag.parse_session(s1, arm="B")])

        self.assertEqual([r["first_marker_pos"] for r in rows], [2208, 2208])
        self.assertAlmostEqual(rows[0]["first_marker_s"], 4.47)
        self.assertAlmostEqual(rows[0]["tail_prefill_s"], 55.69016)
        self.assertAlmostEqual(rows[1]["first_marker_s"], 5.54)
        self.assertAlmostEqual(rows[1]["tail_prefill_s"], 51.83)

        buf = io.StringIO()
        diag.emit_jsonl(rows, stream=buf)
        emitted = [json.loads(line) for line in buf.getvalue().splitlines()]
        self.assertEqual(len(emitted), 2)
        expected_keys = {
            "session", "arm", "hc_disabled", "prompt_n",
            "first_marker_pos", "first_marker_s", "total_prefill_s", "tail_prefill_s",
            "reads_bytes", "major_faults", "swap_kib", "rss_kib",
            "hc_stats", "backend_sha256",
        }
        for row in emitted:
            self.assertEqual(set(row), expected_keys)
        self.assertFalse(emitted[0]["hc_disabled"])
        self.assertTrue(emitted[1]["hc_disabled"])
        self.assertEqual(emitted[0]["reads_bytes"], 3300000000)
        self.assertEqual(emitted[1]["major_faults"], 29478)
        self.assertEqual(emitted[0]["swap_kib"], 1052000)
        self.assertEqual(emitted[0]["backend_sha256"], SHA)

    def test_mismatched_plugin_sha_rejected(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            s0 = write_session(root, "hc-0", LOG_A, 60160.16, 100, 1, 0, sha=SHA)
            s1 = write_session(root, "hc-1", LOG_B, 57370.0, 100, 1, 0, sha="a" * 64)
            with self.assertRaises(ValueError):
                diag.align_sessions([diag.parse_session(s0), diag.parse_session(s1)])

    def test_missing_hc_stats_allowed_in_audit_only(self):
        log_no_stats = "\n".join(line for line in LOG_A.splitlines() if not line.startswith("RAM_HC_STATS")) + "\n"
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            s0 = write_session(root, "hc-0", log_no_stats, 60160.16, 100, 2, 10)
            row = diag.parse_session(s0)
            self.assertIsNone(row["hc_stats"])
            self.assertIsNone(row["hc_disabled"])
            with self.assertRaises(ValueError):
                diag.parse_session(s0, arm="A")

    def test_no_task_start_or_elapsed_uses_raw_marker_timestamp(self):
        log_raw = (
            "6.230 I slot update_slots: id  0 | task 0 | prompt processing progress, n_tokens = 2208, batch.n_tokens = 1024\n"
            "58.970 I slot print_timing: id  0 | task 0 | prompt eval time = 57370.00 ms / 49957 tokens (1.15 ms per token, 870.77 tokens per second)\n"
        )
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            s0 = write_session(root, "hc-0", log_raw, 57370.0, 100, 2, 10)
            rows = diag.align_sessions([diag.parse_session(s0)])
        self.assertAlmostEqual(rows[0]["first_marker_s"], 6.23)
        self.assertAlmostEqual(rows[0]["tail_prefill_s"], 51.14)

    def test_fallback_uses_log_ts_minus_task_start_when_elapsed_absent(self):
        log_no_t = (
            "0.01.605.339 I slot launch_slot_: id  0 | task 0 | processing task, is_child = 0\n"
            "0.06.072.839 I slot print_timing: id  0 | task 0 | prompt processing, n_tokens =   2208, progress = 0.04\n"
            "1.02.391.369 I slot print_timing: id  0 | task 0 | prompt eval time =   60160.16 ms / 49957 tokens (1.20 ms per token, 830.40 tokens per second)\n"
        )
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            s0 = write_session(root, "hc-0", log_no_t, 60160.16, 100, 2, 10)
            rows = diag.align_sessions([diag.parse_session(s0)])
        self.assertAlmostEqual(rows[0]["first_marker_s"], 4.4675)
        self.assertAlmostEqual(rows[0]["tail_prefill_s"], 55.69266)

    def test_partial_missing_markers_do_not_crash(self):
        log_empty = "\n".join(line for line in LOG_B.splitlines() if "prompt processing" not in line) + "\n"
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            s0 = write_session(root, "hc-0", LOG_A, 60160.16, 100, 1, 0)
            s1 = write_session(root, "hc-1", log_empty, 57370.0, 100, 1, 0)
            rows = diag.align_sessions([diag.parse_session(s0, arm="A"), diag.parse_session(s1, arm="B")])
        self.assertEqual(rows[0]["first_marker_pos"], 1184)
        self.assertIsNone(rows[1]["first_marker_pos"])
        self.assertIsNone(rows[1]["first_marker_s"])
        self.assertIsNone(rows[1]["tail_prefill_s"])
