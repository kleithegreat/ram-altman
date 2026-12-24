import unittest
from unittest.mock import patch

from engines.qwen4.bench.prime_slots import prime, shared_prefix


class PrimeSlots(unittest.TestCase):
    def test_private_suffixes_and_logits_position_never_enter_shared_state(self):
        common = list(range(2048))
        self.assertEqual(shared_prefix(common + [4, 5], common + [8, 5]), common)
        for other in (common, common + [1]):
            self.assertEqual(shared_prefix(common, other), common[:-1])
        with self.assertRaises(ValueError):
            shared_prefix([1] + common, [2] + common)

    @patch("engines.qwen4.bench.prime_slots.call")
    def test_skip_nonempty_or_busy_servers_before_sending_requests(self, call):
        for occupied in ({"is_processing": True}, {"is_processing": False, "n_prompt_tokens": 17}):
            call.reset_mock()
            call.return_value = [{"is_processing": False}, occupied]
            with self.assertRaises(ValueError):
                prime("local", [{"messages": ["private"]}] * 2)
            call.assert_called_once_with("local", "/slots")

    @patch("engines.qwen4.bench.prime_slots.render")
    @patch("engines.qwen4.bench.prime_slots.call")
    def test_child_cleared_during_release_is_not_a_success(self, call, render):
        render.side_effect = [[2]*2048 + [3], [2]*2048 + [4]]
        call.side_effect = [
            [dict(is_processing=False, n_ctx=4096)] * 2,
            [dict(id_slot=i, truncated=False, tokens_predicted=1) for i in range(2)],
            [dict(is_processing=False, n_prompt_tokens=n) for n in (2048, 0)],
        ]
        with self.assertRaisesRegex(RuntimeError, "cached prefix"):
            prime("local", [{"messages": ["private"]}] * 2)
