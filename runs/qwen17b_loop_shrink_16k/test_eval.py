import unittest

from .eval import E, length_diagnostics


class MinisglResponseTests(unittest.TestCase):
    def test_length_stop_with_overlapping_decode(self):
        cap = 32628
        prompt_length = E["checkpoint_context_limit"] - cap
        for gap in (0,1):
            with self.subTest(gap=gap):
                row = length_diagnostics(prompt_length,[42]*(cap-gap))
                self.assertEqual(row["effective_cap_minus_returned"],gap)
                self.assertEqual(row["hit_effective_cap"],gap==0)
                self.assertEqual(row["termination_reason"],"length")
                self.assertTrue(row["truncated"])
                self.assertFalse(row["hit_eos"])

    def test_eos_at_cap_or_earlier_is_preserved(self):
        for n in (3,4):
            row = length_diagnostics(E["checkpoint_context_limit"]-4,[42]*(n-1)+[E["eos_token_ids"][0]])
            self.assertTrue(row["hit_eos"])
            self.assertFalse(row["truncated"])

    def test_invalid_response(self):
        for ids in ([],[42]*5):
            with self.assertRaises(ValueError):
                length_diagnostics(E["checkpoint_context_limit"]-4,ids)


if __name__ == "__main__":
    unittest.main()
