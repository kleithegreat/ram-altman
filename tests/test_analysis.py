import json
import unittest

from tools.compare import compare
from tools.replay import load, simulate


class Analysis(unittest.TestCase):
    def test_logit_shift_and_nan(self):
        r = compare([1., 2.], [101., 102.])
        self.assertAlmostEqual(r["kl_nats"], 0)
        self.assertAlmostEqual(r["total_variation"], 0)
        with self.assertRaises(ValueError):
            compare([0.], [float("nan")])

    def test_future_bypass_and_byte_weights(self):
        r = simulate([[(1,), (2,), (1,)], [(2,), (2,), (2,)]], [2, 1], 1, 1, 1)
        self.assertAlmostEqual(r["lru_byte_hit"], 1/3)
        self.assertAlmostEqual(r["oracle_byte_hit"], 2/3)
        self.assertIsNone(r["prediction_precision"])

    def test_no_lookahead(self):
        r = simulate([[(4,), (4,), (4,)], [(1,), (2,), (1,)]], [1, 1], 0, 0, 1)
        self.assertEqual(r["prediction_precision"], .5)
        self.assertAlmostEqual(r["miss_coverage"], 1/6)
        self.assertAlmostEqual(r["wasted_prefetch_bytes_per_token"], 1/3)

    def test_cropped_prefill_and_out_of_order_records(self):
        def row(pos, layer):
            return json.dumps(dict(position=pos, layer=layer, ids=list(range(8))))
        rows = [row(0, 0), row(1, 1), row(1, 0)]
        with self.assertRaises(ValueError):
            load(rows, 2, 0)
        self.assertEqual(load(rows, 2, 1)[1][0][0], 0)
