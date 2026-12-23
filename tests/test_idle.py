import unittest

from bench import idle


class IdleTests(unittest.TestCase):
    def test_foreign_load_excludes_server_and_iowait(self):
        a = idle.parse_cpu("cpu  100 0 100 800 0 0 0 0 0 0")
        b = idle.parse_cpu("cpu  160 0 140 1600 100 0 0 0 0 0")
        self.assertEqual((a, b), ((1000, 200), (2000, 300)))
        self.assertEqual(idle.foreign_pct(a, b, 80), 2.0)
        self.assertEqual(idle.foreign_pct(a, b, 500), 0.0)
        self.assertEqual(idle.foreign_pct(a, b, -50), 10.0)
        self.assertEqual(idle.foreign_pct(a, a, 0), 0.0)

    def test_summary(self):
        rows = [dict(foreign_pct=p, free_mib=f) for p, f in ((3, 900), (1, 750), (2, 1000))]
        self.assertEqual(idle.summarize(rows), dict(samples=3, foreign_cpu_pct_p50=2, foreign_cpu_pct_p95=3,
                                                    foreign_cpu_pct_max=3, min_free_mib=750))
        with self.assertRaises(ValueError):
            idle.summarize([])


if __name__ == "__main__":
    unittest.main()
