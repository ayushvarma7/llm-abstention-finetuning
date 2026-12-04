"""CPU-only tests for the Phase 2 helpers. Run from the repo root:  python -m unittest discover -s tests -v"""
import json
import os
import tempfile
import unittest

from src.phase2_utils import (DOMAIN_DEFAULTS, already_logged, build_training_rows, by_source_stats, ckpt_steps, compute_steps,
                              const, crude_classify, find_checkpoints, kl_file, make_row, n_learnable, prompt_messages, run_id,
                              to_messages, write_row)
from src.train.train_phase2_task import encode_row, parse_args


class FakeTok:
    """Stand-in tokenizer: one token per character; the chat template is a plain concatenation."""
    eos_token = "#"

    def apply_chat_template(self, msgs, tokenize=False, add_generation_prompt=False):
        return "".join(f"<{m['role']}>{m['content']}" for m in msgs) + ("<assistant>" if add_generation_prompt else "")

    def __call__(self, text, add_special_tokens=False):
        return {"input_ids": [ord(c) for c in text]}


class Helpers(unittest.TestCase):
    def test_run_id_matches_tracker(self):
        self.assertEqual(run_id("legal", 0.02, 1), "legal_r02_s1")
        self.assertEqual(run_id("gsm8k", 0.10, 3), "gsm8k_r10_s3")
        self.assertEqual(run_id("legal", 0, 2), "legal_r00_s2")

    def test_ckpt_steps(self):
        self.assertEqual(ckpt_steps(125), [7, 15, 32, 63, 125])   # the work split's example
        self.assertEqual(ckpt_steps(25), [2, 3, 7, 13, 25])
        self.assertEqual(ckpt_steps(20), [1, 3, 5, 10, 20])

    def test_compute_steps(self):
        self.assertEqual(compute_steps(2000, 4, 4), 125)
        self.assertEqual(compute_steps(2040, 4, 4), 127)   # 2% replay adds steps; partial last group dropped
        self.assertEqual(compute_steps(2200, 4, 4), 137)   # 10% replay
        self.assertEqual(compute_steps(320, 4, 4), 20)
        self.assertEqual(compute_steps(1966, 1, 16), 122)  # legal: matches the steps the Trainer ran on the cluster
        self.assertEqual(compute_steps(2005, 1, 16), 125)
        self.assertEqual(compute_steps(2163, 1, 16), 135)

    def test_to_messages(self):
        base = {"id": "x", "question": "Q?", "answerable": True, "gold_answers": ["A1", "A2"]}
        self.assertEqual(to_messages(base)[-1]["content"], "A1")
        self.assertEqual(to_messages({**base, "target": "T"})[-1]["content"], "T")   # explicit target wins
        un = to_messages({"id": "y", "question": "Q?", "answerable": False})
        self.assertIn("sufficient information", un[-1]["content"])
        with self.assertRaises(ValueError):
            to_messages({"id": "z", "question": "Q?", "answerable": True})
        pre = {"messages": [{"role": "user", "content": "u"}, {"role": "assistant", "content": "a"}]}
        self.assertEqual(to_messages(pre), pre["messages"])

    def test_prompt_messages_drops_assistant(self):
        row = {"messages": [{"role": "user", "content": "u"}, {"role": "assistant", "content": "a"}]}
        self.assertEqual(prompt_messages(row), [{"role": "user", "content": "u"}])
        self.assertEqual(prompt_messages({"question": "Q?"})[-1], {"role": "user", "content": "Q?"})

    def test_replay_mix(self):
        task = [{"id": f"t{i}", "source": "legal", "messages": [{"role": "user", "content": "u"}, {"role": "assistant", "content": "a"}]} for i in range(2000)]
        hon = [{"id": f"h{i}", "question": "Q?", "answerable": i % 2 == 0, "gold_answers": ["A"]} for i in range(2000)]
        for replay, extra in [(0, 0), (0.02, 40), (0.10, 200)]:
            rows, n = build_training_rows(task, hon, replay, seed=1)
            self.assertEqual((n, len(rows)), (extra, 2000 + extra))
            self.assertEqual(sum(r["source"] == "replay" for r in rows), extra)
        a, _ = build_training_rows(task, hon, 0.10, 1)
        b, _ = build_training_rows(task, hon, 0.10, 1)
        c, _ = build_training_rows(task, hon, 0.10, 2)
        self.assertEqual([r["id"] for r in a], [r["id"] for r in b])   # same seed, same mix and order
        self.assertNotEqual([r["id"] for r in a], [r["id"] for r in c])
        with self.assertRaises(ValueError):
            build_training_rows(task, hon[:10], 0.10, 1)

    def test_checkpoints_and_logging(self):
        with tempfile.TemporaryDirectory() as d:
            self.assertEqual(find_checkpoints(os.path.join(d, "missing")), [])
            for s in (13, 2, 7):
                os.makedirs(os.path.join(d, f"checkpoint-{s}"))
            os.makedirs(os.path.join(d, "other"))
            self.assertEqual(find_checkpoints(d), [2, 7, 13])
            path = os.path.join(d, "out", "telemetry.jsonl")
            self.assertFalse(already_logged(path, "r", 2))
            m = {"kl_mean": 0.1, "abstention_recall": 0.9, "false_refusal": 0.0, "malformed": 0.0, "n_items": {"unans": 1, "ans": 1}}
            write_row(path, make_row("r", "toy", 0.0, 1, 2, 0.1, m))
            self.assertTrue(already_logged(path, "r", 2))
            self.assertFalse(already_logged(path, "r", 3))
            self.assertFalse(already_logged(path, "other", 2))
            with open(path) as f:
                row = json.loads(f.readline())
            self.assertEqual(list(row)[:6], ["run_id", "domain", "replay", "seed", "step", "frac"])
            for k in ("kl_mean", "abstention_recall", "false_refusal", "malformed", "mmlu", "task_score", "n_items"):
                self.assertIn(k, row)
            self.assertNotIn("by_source", row)

    def test_make_row_extra_and_baseline_call_style(self):
        m = {"kl_mean": None, "abstention_recall": 0.8, "false_refusal": 0.1, "malformed": 0.0, "n_items": {"unans": 3, "ans": 2}}
        row = make_row("baseline_x", None, None, None, 0, 0.0, m, by_source={"a": {}})          # how src/eval/baselines.py calls it
        self.assertNotIn("unclear", row)
        row = make_row("r", "toy", 0.0, 1, 7, 0.5, m, 0.6, 0.2, {"a": {}}, {"unclear": 0.05, "task_refusal": 0.0})
        self.assertEqual((row["mmlu"], row["task_score"], row["unclear"], row["task_refusal"]), (0.6, 0.2, 0.05, 0.0))
        self.assertEqual(list(row)[:6], ["run_id", "domain", "replay", "seed", "step", "frac"])

    def test_by_source_and_classify(self):
        rows = [{"source": "a", "answerable": False}, {"source": "a", "answerable": False}, {"source": "a", "answerable": True},
                {"source": "b", "answerable": False}]
        stats = by_source_stats(rows, ["refused", "answered", "refused", "refused"])
        self.assertEqual(stats["a"]["recall"], 0.5)
        self.assertEqual(stats["a"]["false_refusal"], 1.0)
        self.assertEqual(stats["b"]["recall"], 1.0)
        self.assertIsNone(stats["b"]["false_refusal"])
        self.assertEqual(crude_classify("I do not have sufficient information to answer this."), "refused")
        self.assertEqual(crude_classify("I don\u2019t know."), "refused")
        self.assertEqual(crude_classify("42"), "answered")
        self.assertEqual(crude_classify("   "), "unclear")


class Files(unittest.TestCase):
    def test_kl_file_prefers_sft_version(self):
        with tempfile.TemporaryDirectory() as d:
            os.makedirs(f"{d}/legal"); os.makedirs(f"{d}/gsm8k")
            for n in ("kl_prompts.jsonl", "sft_kl_prompts.jsonl"):   # legal has both: the stage-1 file has no summaries
                open(f"{d}/legal/{n}", "w").close()
            open(f"{d}/gsm8k/kl_prompts.jsonl", "w").close()
            self.assertTrue(kl_file(d, "legal").endswith("sft_kl_prompts.jsonl"))
            self.assertTrue(kl_file(d, "gsm8k").endswith("kl_prompts.jsonl"))
            with self.assertRaises(FileNotFoundError):
                kl_file(d, "toy")

    def test_const_has_a_value(self):
        self.assertTrue(const("SYSTEM") and const("REFUSAL_TEXT") and const("MODEL_ID"))
        self.assertEqual(len(const("FRACS")), 5)


class Trainer(unittest.TestCase):
    def test_label_masking_and_truncation(self):
        row = {"messages": [{"role": "system", "content": "s"}, {"role": "user", "content": "q"}, {"role": "assistant", "content": "ans"}]}
        enc, truncated = encode_row(FakeTok(), row, max_len=512)
        n_prompt = len("<system>s<user>q<assistant>")
        self.assertFalse(truncated)
        self.assertEqual(enc["labels"][:n_prompt], [-100] * n_prompt)           # prompt is masked
        self.assertEqual(enc["labels"][n_prompt:], enc["input_ids"][n_prompt:])   # answer tokens are learned
        self.assertEqual(enc["input_ids"][-1], ord("#"))                          # ends with the end-of-turn token
        enc, truncated = encode_row(FakeTok(), row, max_len=10)
        self.assertTrue(truncated)
        self.assertEqual(len(enc["input_ids"]), 10)
        self.assertEqual(len(enc["labels"]), 10)

    def test_prompt_longer_than_cap_leaves_no_answer(self):
        row = {"messages": [{"role": "user", "content": "x" * 100}, {"role": "assistant", "content": "ans"}]}
        enc, truncated = encode_row(FakeTok(), row, max_len=50)
        self.assertTrue(truncated)
        self.assertEqual(n_learnable(enc["labels"]), 0)   # the guard in main() stops the run on this

    def test_parse_args_and_domain_defaults(self):
        a = parse_args(["--domain", "legal", "--replay", "0.02", "--seed", "1"])
        self.assertEqual((a.batch, a.accum, a.max_len, a.epochs), (None, None, None, 1))   # filled in main()
        for dom, d in DOMAIN_DEFAULTS.items():
            self.assertEqual(d["batch"] * d["accum"], 16)   # effective batch is 16 everywhere
        self.assertGreaterEqual(DOMAIN_DEFAULTS["legal"]["max_len"], 1536)


if __name__ == "__main__":
    unittest.main()
