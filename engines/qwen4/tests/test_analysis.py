import json
import unittest

from engines.qwen4.bench.compare import compare, nucleus, sampling_delta
from engines.qwen4.bench.replay import load, simulate


class Analysis(unittest.TestCase):
    def test_sampling_cutoff_changes_support_despite_same_argmax(self):
        a, b = [0., -3.1], [0., -2.8]
        self.assertEqual(nucleus(a), {0: 1.})
        delta = sampling_delta(a, b)
        self.assertTrue(delta["support_changed"])
        self.assertAlmostEqual(delta["filtered_tv"], 0.057324176, places=8)
        self.assertEqual(len(nucleus([0.]*40)), 19)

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
