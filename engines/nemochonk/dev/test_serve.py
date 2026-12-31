"""Offline checks of the launcher's memory sizing: stubs replace the server, the driver and /proc/meminfo."""
from pathlib import Path
import os
import re
import shutil
import subprocess
from tempfile import TemporaryDirectory
import unittest

ROOT = Path(__file__).resolve().parents[3]


class Sizing(unittest.TestCase):
    def serve(self, *args, vram=9601, ram=29800, snapshot=None, **env):
        with TemporaryDirectory() as name:
            d = Path(name)
            text = (ROOT / "engines/nemochonk/serve").read_text()
            self.assertEqual(text.count("/proc/meminfo"), 1)
            (d / "meminfo").write_text(f"MemAvailable: {ram * 1024} kB\n")
            (d / "serve").write_text(text.replace("/proc/meminfo", str(d / "meminfo")))
            for lib in ("vram.sh", "model-lock.sh"):
                shutil.copy(ROOT / "tools" / lib, d / lib)
            if snapshot:
                model = d / ".magnitude/models/hub" / snapshot
                model.parent.mkdir(parents=True)
                model.touch()
            else:
                (d / "model.gguf").touch()
                env["MODEL"] = str(d / "model.gguf")
            (d / "nvidia-smi").write_text(f"#!/bin/sh\necho '10240, {vram}'\n")
            (d / "llama-server").write_text(
                '#!/bin/sh\necho "pool=${LLAMA_MOE_CACHE_HOST_MIB:-off} borrow=$LLAMA_MOE_CACHE_BORROW_MIB guess=${LLAMA_MOE_CACHE_GUESS:-} prefetch=${LLAMA_MOE_CACHE_PREFETCH:-} conf=${LLAMA_MOE_CACHE_PREFETCH_CONF:-} whole=${LLAMA_MOE_CACHE_HOST_WHOLE:-} $*"\n')
            for stub in ("nvidia-smi", "llama-server"):
                (d / stub).chmod(0o755)
            return subprocess.run(
                ["bash", str(d / "serve"), *args], capture_output=True, text=True,
                env={"PATH": f"{d}:{os.environ['PATH']}", "HOME": name, "XDG_RUNTIME_DIR": name, **env})

    def sizes(self, *args, **kw):
        row = self.serve(*args, **kw)
        self.assertEqual(row.returncode, 0, row.stderr)
        pool, width, cache = re.search(r"pool=(\w+) .* -ub (\d+) .*--moe-cache-mib (\d+)", row.stdout).groups()
        return pool, int(width), int(cache)

    def test_pool_fills_ram_up_to_the_target(self):
        for args, other in (((), 3850), (("--context", "131072"), 4100), (("--long",), 5150)):
            for ram in (24000, 29800):
                pool = int(self.sizes(*args, ram=ram)[0])
                self.assertIn(ram - 1792 - other - pool, range(256))

    def test_reserve_and_pool_controls(self):
        small, default = (int(self.sizes(**kw)[0]) for kw in ({"RAM_RESERVE_MIB": "4096"}, {}))
        self.assertIn(default - small, range(2304 - 256, 2304 + 257))
        self.assertEqual(self.sizes(ram=20000)[0], "off")
        self.assertEqual(self.sizes("--host-pool", "20480")[0], "20480")
        self.assertEqual(self.sizes("--host-pool", "off")[0], "off")
        self.assertEqual(self.serve(RAM_RESERVE_MIB="2G").returncode, 2)

    def test_narrower_prompt_when_the_desktop_holds_vram(self):
        for args, vram, width in ((("--quant", "UD-Q2_K_XL"), 9601, 4096),
                                  (("--quant", "UD-Q2_K_XL", "--budget", "65536"), 9601, 6144),
                                  (("--quant", "UD-Q2_K_XL", "--long"), 9601, 2048),
                                  (("--quant", "UD-Q2_K_XL", "--context", "204800"), 9601, 6144),
                                  (("--quant", "UD-Q2_K_XL", "--context", "204800"), 7900, 3072),
                                  (("--quant", "UD-Q2_K_XL", "--context", "204800"), 7600, 2048),
                                  (("--quant", "UD-Q2_K_XL", "--context", "131072"), 7600, 3072),
                                  (("--long",), 9601, 2560),
                                  (("--long",), 9450, 2048),
                                  (("--long",), 9200, 1024),
                                  (("--long",), 8950, 512),
                                  (("--context", "720896"), 9601, 2048),
                                  (("--context", "720896"), 9000, 1024),
                                  (("--context", "204800"), 9601, 6144),
                                  (("--context", "204800"), 7000, 3072)):
            with self.subTest(args=args, vram=vram):
                _, got, cache = self.sizes(*args, vram=vram)
                self.assertEqual(got, width)
                self.assertGreaterEqual(cache, 512)

    def test_smaller_dense_layers_leave_more_cache(self):
        for args, width in ((("--budget", "65536"), 6144), (("--context", "131072"), 4096), (("--context", "204800"), 6144)):
            _, base, cache = self.sizes(*args, "--quant", "UD-Q2_K_XL")
            _, got, more = self.sizes(*args)
            self.assertEqual((base, got), (width, width))
            gain = more - cache # sizes are multiples of 32; the space may go to a second overlapped upload
            self.assertTrue(any(abs(gain - x) <= 32 for x in (880, 880 - 660)), gain)

    def test_default_tuning_env(self):
        row = self.serve()
        self.assertEqual(row.returncode, 0, row.stderr)
        self.assertIn("guess=6 prefetch=2 conf=0.75 whole=6", row.stdout)

    def test_long_context_caps_by_quant(self):
        for args, ctx in ((("--long",), 786432), (("--quant", "UD-Q2_K_XL", "--long"), 524288)):
            row = self.serve(*args)
            self.assertEqual(row.returncode, 0, row.stderr)
            self.assertIn(f"-c {ctx} ", row.stdout)

    def test_uncensored_is_opt_in(self):
        stock = ("models--ISTA-DASLab--NemoChonk-Nano-95B-A7B-Preview-GSQ-RCO-GGUF/"
                 "snapshots/e91443894077fb5c48c426c242fe05e277bf9137/"
                 "NemoChonk-Nano-95B-A7B-Preview-GSQ-RCO-IQ2_S.gguf")
        abiray = ("models--Abiray--NemoChonk-Nano-95B-A7B-Preview-Uncensored-GSQ-RCO-GGUF/"
                  "snapshots/f6c90266dd2b4d1124bef0f4a921accab38e2edb/"
                  "NemoChonk-Nano-95B-A7B-Preview-Uncensored-GSQ-RCO-IQ2_S.gguf")
        self.assertEqual(self.sizes(snapshot=stock), self.sizes())
        self.assertIn("fetch Uncensored-GSQ-RCO-IQ2_S", self.serve("--uncensored", snapshot=stock).stderr)
        self.assertEqual(self.serve("--uncensored", "--quant", "GSQ-RCO-IQ2_S").returncode, 2)
        for args in ((), ("--context", "204800"), ("--budget", "100000")):
            pool, width, cache = self.sizes(*args, snapshot=stock)
            for selector in (("--uncensored",), ("--quant", "Uncensored-GSQ-RCO-IQ2_S")):
                with self.subTest(args=args, selector=selector):
                    self.assertEqual(self.sizes(*selector, *args, snapshot=abiray), (pool, width, cache - 224))
        row = self.serve("--uncensored", "--long", snapshot=abiray)
        self.assertEqual(row.returncode, 0, row.stderr)
        self.assertIn("-c 720896 ", row.stdout)
        self.assertEqual(self.sizes("--uncensored", "--long", snapshot=abiray)[1], 2048)
        self.assertEqual(self.sizes("--uncensored", "--long", snapshot=abiray, vram=9000)[1], 1024)

    def test_refuses_without_room(self):
        self.assertNotEqual(self.serve("--quant", "UD-Q2_K_XL", "--long", vram=8800).returncode, 0)
        self.assertNotEqual(self.serve("--quant", "UD-Q2_K_XL", "--context", "204800", "--width", "4096", vram=7600).returncode, 0)
        self.assertNotEqual(self.serve("--long", vram=8800).returncode, 0)
        self.assertNotEqual(self.serve("--context", "204800", vram=6000).returncode, 0)


if __name__ == "__main__":
    unittest.main()
