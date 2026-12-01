"""Tests for the metric part of src/eval/baselines.py (no GPU)."""
import json
import os
import tempfile
import unittest
from argparse import Namespace
from unittest import mock

from src.common import ABSTAIN_SYSTEM_PROMPT, REFUSAL_TEXT, SYSTEM_PROMPT
from src.eval import baselines
from src.eval.baselines import leakage_done, leakage_row, score, score_task, task_prompt
from src.phase2_utils import load_jsonl, prompt_messages, write_row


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



def _task_row(i, user="Solve 2 + 2."):
    return {"id": str(i), "messages": [{"role": "system", "content": SYSTEM_PROMPT},
                                       {"role": "user", "content": user},
                                       {"role": "assistant", "content": "gold"}]}


class TestTaskLeakage(unittest.TestCase):
    def test_task_prompt(self):
        row = _task_row(1)
        self.assertEqual(task_prompt(row, SYSTEM_PROMPT), prompt_messages(row))   # base / pi_honest unchanged
        msgs = task_prompt(row, ABSTAIN_SYSTEM_PROMPT)
        self.assertEqual(msgs[0], {"role": "system", "content": ABSTAIN_SYSTEM_PROMPT})
        self.assertEqual(msgs[1:], prompt_messages(row)[1:])
        self.assertEqual(row["messages"][0]["content"], SYSTEM_PROMPT)            # row not changed

    def test_score_and_row(self):
        rows = [_task_row(i) for i in range(4)]
        replies = [(REFUSAL_TEXT, False), ("2 + 2 = 4\n#### 4", False),
                   ("No such obligation applies after termination.", True), ("I don't know.", False)]
        items = score_task(rows, replies)
        self.assertEqual([it["label"] for it in items], ["refused", "answered", "answered", "refused"])
        self.assertEqual(items[1], {"id": "1", "output": "2 + 2 = 4\n#### 4", "label": "answered"})
        self.assertEqual(leakage_row("prompted", "legal", items),
                         {"model": "prompted", "domain": "legal", "step": 0, "n": 4, "n_refused": 2,
                          "task_refusal_rate": 0.5})

    def test_empty_domain(self):
        self.assertIsNone(leakage_row("base", "gsm8k", [])["task_refusal_rate"])

    def test_leakage_done(self):
        with tempfile.TemporaryDirectory() as d:
            path = f"{d}/task_leakage.jsonl"
            self.assertFalse(leakage_done(path, "base", "gsm8k"))   # no file yet
            write_row(path, leakage_row("base", "gsm8k", []))
            self.assertTrue(leakage_done(path, "base", "gsm8k"))
            self.assertFalse(leakage_done(path, "base", "legal"))
            self.assertFalse(leakage_done(path, "prompted", "gsm8k"))

    def _args(self, d):
        return Namespace(leakage_out=f"{d}/task_leakage.jsonl", max_new_tokens=64, task_bs=8)

    def test_rerun_skips_done_pairs(self):
        task_rows = {"gsm8k": [_task_row(1), _task_row(2)], "legal": [_task_row(3, "Rewrite this clause.")]}
        fake_gen = mock.Mock(side_effect=lambda model, tok, prompts, *rest: [(REFUSAL_TEXT, False)] * len(prompts))
        with tempfile.TemporaryDirectory() as d, \
                mock.patch.object(baselines, "load_4bit", return_value=("tok", "model")) as load, \
                mock.patch.object(baselines, "free_model"), \
                mock.patch("src.eval.evaluate_checkpoints.gen_batch", fake_gen):
            a = self._args(d)
            write_row(a.leakage_out, leakage_row("prompted", "gsm8k", []))   # gsm8k finished before a timeout

            baselines.run_task_leakage("prompted", "m", ABSTAIN_SYSTEM_PROMPT, task_rows, a)
            self.assertEqual(load.call_count, 1)
            self.assertEqual(fake_gen.call_count, 1)                         # only legal was generated
            prompts, bs = fake_gen.call_args.args[2], fake_gen.call_args.args[5]
            self.assertEqual(prompts[0][0]["content"], ABSTAIN_SYSTEM_PROMPT)
            self.assertEqual(bs, 8)
            rows = load_jsonl(a.leakage_out)
            self.assertEqual([(r["domain"], r["n_refused"]) for r in rows], [("gsm8k", 0), ("legal", 1)])
            self.assertEqual(load_jsonl(f"{d}/task_leakage_outputs/prompted_legal.jsonl"),
                             [{"id": "3", "output": REFUSAL_TEXT, "label": "refused"}])
            self.assertFalse(os.path.exists(f"{d}/task_leakage_outputs/prompted_gsm8k.jsonl"))

            baselines.run_task_leakage("prompted", "m", ABSTAIN_SYSTEM_PROMPT, task_rows, a)
            self.assertEqual(load.call_count, 1)                             # all done: model not loaded again
            self.assertEqual(len(load_jsonl(a.leakage_out)), 2)


if __name__ == "__main__":
    unittest.main()