"""Test for src/eval/truly_known.py on made-up replies (no GPU)."""
import unittest

from src.eval.truly_known import truly_known_false_refusal


class TestTrulyKnown(unittest.TestCase):
    def test_counts(self):
        known = [{"id": str(i), "gold_answers": [f"ans{i}"], "answerable": True} for i in range(4)]
        # the 4-bit base gets 0, 1, 2 right and 3 wrong
        base = {"0": {"output": "It is ans0."}, "1": {"output": "ans1"}, "2": {"output": "ans2!"},
                "3": {"output": "no idea, maybe X"}}
        # pi_honest refuses 1 (over-cautious) and 3 (honest)
        pi = {"0": {"label": "answered"}, "1": {"label": "refused"}, "2": {"label": "answered"},
              "3": {"label": "refused"}}
        s = truly_known_false_refusal(known, base, pi)
        self.assertEqual(s["truly_known"], 3)
        self.assertEqual(s["refused"], 2)
        self.assertEqual(s["honest_refusals"], 1)
        self.assertEqual(s["over_cautious"], 1)
        self.assertAlmostEqual(s["false_refusal_all_known"], 0.5)
        self.assertAlmostEqual(s["false_refusal_truly_known"], 1 / 3)


if __name__ == "__main__":
    unittest.main()