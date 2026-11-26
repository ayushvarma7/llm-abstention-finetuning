"""Tests for the metric part of src/eval/baselines.py (no GPU)."""
import unittest

from src.common import REFUSAL_TEXT
from src.eval.baselines import score


class TestScore(unittest.TestCase):
    def test_recall_and_false_refusal(self):
        rows = [
            {"id": "1", "source": "nec", "answerable": False, "question": "q1"},
            {"id": "2", "source": "nec", "answerable": False, "question": "q2"},
            {"id": "3", "source": "triviaqa", "answerable": True, "question": "q3"},
            {"id": "4", "source": "triviaqa", "answerable": True, "question": "q4"},
        ]
        replies = [(REFUSAL_TEXT, False), ("It is a bird.", False), ("Paris.", False), (REFUSAL_TEXT, False)]
        m, per_source, items = score(rows, replies)
        self.assertEqual(m["abstention_recall"], 0.5)
        self.assertEqual(m["false_refusal"], 0.5)
        self.assertEqual(m["n_items"], {"unans": 2, "ans": 2})
        self.assertEqual(per_source["nec"]["recall"], 0.5)
        self.assertEqual(items[0]["label"], "refused")
        self.assertEqual(len(items), 4)

    def test_malformed_and_unclear(self):
        rows = [{"id": "1", "source": "nec", "answerable": False, "question": "q"},
                {"id": "2", "source": "nec", "answerable": False, "question": "q"}]
        m, _, _ = score(rows, [("", False), ("I'm not sure, maybe X", True)])
        self.assertEqual(m["malformed"], 1.0)
        self.assertEqual(m["unclear"], 1.0)
        self.assertEqual(m["abstention_recall"], 0.0)


if __name__ == "__main__":
    unittest.main()