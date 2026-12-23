"""Offline admission and telemetry checks; never invoke the GPU driver."""
from pathlib import Path
import subprocess
from tempfile import TemporaryDirectory
import time
import unittest
from unittest.mock import patch

from bench import gpu_meter


class GPUAdmission(unittest.TestCase):
    def plan(self, memory, *args):
        script = """
            set -eu
            source "$1"
            observation=$2
            shift 2
            nvidia-smi() { echo "$observation"; }
            size_cache "$@"
            echo "$CACHE_MIB ${CACHE_FLAGS[*]}"
        """
        path = Path(__file__).resolve().parents[1] / "tools/vram.sh"
        return subprocess.run(["bash", "-c", script, "test", path, memory, *args], capture_output=True, text=True)

    def test_desktop_load_and_profile_cost(self):
        for free in (8900, 9351):
            for base in (3200, 7296, 7488):
                row = self.plan(f"10240, {free}", str(base), "512", "")
                self.assertEqual(row.returncode, 0, row.stderr)
                cache, flag, requested = row.stdout.split()
                self.assertEqual((flag, requested), ("--moe-cache-mib", cache))
                self.assertIn(10240 - free + base + int(cache), range(9728 - 31, 9729))

    def test_fixed_control_and_admission_failure(self):
        for args in (("4864",), ("", "--moe-cache-mib", "4864"), ("", "--moe-cache-mib=4864")):
            row = self.plan("10240, 8576", "3200", "1024", *args)
            self.assertEqual(row.returncode, 0, row.stderr)
            self.assertEqual(row.stdout.split()[0], "4864")
            self.assertNotEqual(self.plan("10240, 8575", "3200", "1024", *args).returncode, 0)
        for memory in ("10240, 8200", "N/A", "10240, 9123\n10240, 9123"):
            self.assertNotEqual(self.plan(memory, "7488", "512", "").returncode, 0)

    def test_enforced_limit_not_instantaneous_draw(self):
        samples = ["t, 185.5, 180, 51, 10240, 620", "t, 173, 180, 52, 10240, 550"]
        result = gpu_meter.summary(samples, 180)
        self.assertEqual(result["peak_used_mib"], 9690)
        self.assertEqual(result["max_draw_w"], 185.5)
        with self.assertRaisesRegex(RuntimeError, "limit"):
            gpu_meter.summary(samples + ["t, 30, 320, 41, 10240, 9000"], 180)
        with self.assertRaises(ValueError):
            gpu_meter.summary(samples + ["Xid"], 180)

    def test_cpu_energy_wraps(self):
        self.assertAlmostEqual(gpu_meter.cpu_watts(0, 6_500_000, .1, 10**9), 65)
        self.assertAlmostEqual(gpu_meter.cpu_watts(10**9 - 999_999, 5_500_000, .1, 10**9), 65)

    def test_cpu_reading_retries_after_a_stall(self):
        with patch.object(gpu_meter, "cpu_energy", side_effect=[1, 2]), \
                patch.object(gpu_meter.time, "monotonic", side_effect=[0, .4, .5, .501]):
            self.assertEqual(gpu_meter.cpu_reading(), (.5, 2))

    def test_cpu_log(self):
        with TemporaryDirectory() as d:
            (Path(d) / "max_energy_range_uj").write_text("1000000000\n")
            (Path(d) / "energy_uj").write_text("5\n")
            with patch.object(gpu_meter, "RAPL", Path(d)):
                with gpu_meter.cpu_meter(Path(d) / "cpu.csv"):
                    time.sleep(.35)
                row = gpu_meter.cpu_summary((Path(d) / "cpu.csv").read_text().splitlines())
        self.assertGreaterEqual(row["samples"], 1)
        self.assertEqual(row["max_w"], 0)
