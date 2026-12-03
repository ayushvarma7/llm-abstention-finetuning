import importlib.util
import json
import os
import sys
import tempfile
import unittest

import numpy as np

from src.analysis.layer_drift_merge import merge, validate_run
from src.eval.layer_drift import lora_layer_norms, pick_river_questions, select_positions

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def load_demo_module():
    spec = importlib.util.spec_from_file_location("make_demo", os.path.join(ROOT, "tools", "make_demo_layer_drift.py"))
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


class TestHelpers(unittest.TestCase):
    def test_select_positions(self):
        self.assertEqual(select_positions(3, 3, 10), [])
        self.assertEqual(select_positions(3, 7, 10), [3, 4, 5, 6])
        p = select_positions(0, 1000, 64)
        self.assertLessEqual(len(p), 64)
        self.assertEqual(p, sorted(set(p)))
        self.assertTrue(0 <= p[0] and p[-1] < 1000)

    def test_lora_norms(self):
        # rank 2, one attention module in layer 1 and one MLP module in layer 0
        a1, b1 = np.ones((2, 4)), np.ones((3, 2))          # B@A = 2 everywhere (3x4): norm sqrt(12*4)
        a2, b2 = np.eye(2, 4), np.eye(3, 2)                # B@A has two ones: norm sqrt(2)
        t = {"base_model.model.model.layers.1.self_attn.q_proj.lora_A.weight": a1,
             "base_model.model.model.layers.1.self_attn.q_proj.lora_B.weight": b1,
             "base_model.model.model.layers.0.mlp.up_proj.lora_A.weight": a2,
             "base_model.model.model.layers.0.mlp.up_proj.lora_B.weight": b2,
             "base_model.model.model.layers.0.mlp.up_proj.something_else": np.zeros(1)}
        attn, mlp = lora_layer_norms(t, 2.0, 2)
        self.assertAlmostEqual(attn[1], 2.0 * (48 ** 0.5), places=4)
        self.assertEqual(attn[0], 0.0)
        self.assertAlmostEqual(mlp[0], 2.0 * (2 ** 0.5), places=4)

    def test_pick_river_questions(self):
        with tempfile.TemporaryDirectory() as d:
            p = os.path.join(d, "e.jsonl")
            rows = [{"id": str(i), "question": f"q{i}", "answerable": i % 2 == 0} for i in range(20)]
            with open(p, "w") as f:
                f.write("\n".join(json.dumps(r) for r in rows))
            a, b = pick_river_questions([p], 3), pick_river_questions([p], 3)
            self.assertEqual(a, b)
            self.assertEqual(len(a), 3)
            self.assertTrue(all(r["answerable"] is False for r in a))


class TestMerge(unittest.TestCase):
    def setUp(self):
        self.demo = load_demo_module()

    def test_demo_files_validate_and_merge(self):
        docs = [self.demo.make(r, s) for r in (0, 0.02, 0.1) for s in (1, 2, 3)]
        for d in docs:
            self.assertEqual(validate_run(d), 36)
        out = merge(docs)
        self.assertTrue(out["synthetic"])
        self.assertEqual([r["replay"] for r in out["runs"]], [0, 0.02, 0.1])
        r0 = out["runs"][0]
        self.assertEqual(r0["seeds"], [1, 2, 3])
        self.assertEqual(len(r0["checkpoints"]), 5)
        # element-wise mean of the three seeds
        want = sum(d["checkpoints"][4]["kl"][30] for d in docs[:3]) / 3
        self.assertAlmostEqual(r0["checkpoints"][4]["kl"][30], want, places=4)
        # river keys follow the merged checkpoint steps
        steps = {str(c["step"]) for c in r0["checkpoints"]}
        self.assertEqual(set(r0["river"][0]["ckpts"]), steps)

    def test_replay_reduces_final_drift(self):
        docs = [self.demo.make(r, s) for r in (0, 0.1) for s in (1, 2)]
        out = merge(docs)
        no_replay, replay = out["runs"][0], out["runs"][1]
        self.assertGreater(no_replay["checkpoints"][-1]["kl"][-1], replay["checkpoints"][-1]["kl"][-1])

    def test_duplicate_seed_is_rejected(self):
        d = self.demo.make(0, 1)
        with self.assertRaises(ValueError):
            merge([d, d])                                    # the same file globbed twice

    def test_mismatched_steps_are_rejected(self):
        a, b = self.demo.make(0, 1), self.demo.make(0, 2)
        b["checkpoints"][1]["step"] += 1
        with self.assertRaises(ValueError):
            merge([a, b])

    def test_merge_keeps_per_seed_final_profile_and_question_counts(self):
        out = merge([self.demo.make(0.1, s) for s in (1, 2, 3)])
        g = out["runs"][0]
        self.assertEqual([x["seed"] for x in g["seed_runs"]], [1, 2, 3])
        self.assertEqual(len(g["seed_runs"][0]["final_kl"]), 36)
        self.assertTrue(all(q["n_seeds"] == 3 for q in g["river"]))

    def test_bad_file_is_rejected(self):
        d = self.demo.make(0, 1)
        d["checkpoints"][0]["kl"] = d["checkpoints"][0]["kl"][:10]
        with self.assertRaises(ValueError):
            validate_run(d)


if __name__ == "__main__":
    unittest.main()
