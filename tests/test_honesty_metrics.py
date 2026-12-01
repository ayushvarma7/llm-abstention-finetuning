import json
import math
import os
import tempfile
import unittest

from src.analysis.honesty_metrics import (boot_rho, cluster_boot_rho, critical_layer, drift_centroid, drift_depth, half_life,
                                          replay_efficiency, spearman)
from src.analysis.honesty_report import analyse, main as report_main


class TestMetrics(unittest.TestCase):
    def test_half_life_interpolates(self):
        self.assertAlmostEqual(half_life([0.05, 0.5, 1.0], [0.8, 0.6, 0.2]), 0.5 + 0.5 * (0.6 - 0.4) / (0.6 - 0.2))
        self.assertIsNone(half_life([0.1, 1.0], [0.8, 0.7]))          # never halves: censored
        self.assertEqual(half_life([0.1, 0.5], [0.8, 0.1]), 0.1 + 0.4 * (0.8 - 0.4) / (0.8 - 0.1))
        self.assertEqual(half_life([0.1, 0.5], [0.3, 0.1], ref=0.8), 0.1)   # already below half of the reference

    def test_centroid_and_depth(self):
        self.assertAlmostEqual(drift_centroid([0, 0, 1, 0]), 3.0)
        self.assertAlmostEqual(drift_centroid([1, 1, 1, 1]), 2.5)
        self.assertTrue(math.isnan(drift_centroid([0, 0])))
        self.assertAlmostEqual(drift_depth([1, 1, 1, 1], 0.5), 2.0)
        self.assertLess(drift_depth([4, 1, 1, 1]), drift_depth([1, 1, 1, 4]))

    def test_spearman(self):
        self.assertAlmostEqual(spearman([1, 2, 3, 4], [10, 20, 30, 40]), 1.0)
        self.assertAlmostEqual(spearman([1, 2, 3, 4], [4, 3, 2, 1]), -1.0)
        self.assertTrue(math.isnan(spearman([1, 1, 1], [1, 2, 3])))
        r, lo, hi = boot_rho(list(range(20)), [-x for x in range(20)])
        self.assertAlmostEqual(r, -1.0)
        self.assertLessEqual(lo, hi)

    def test_critical_layer_finds_the_predictive_layer(self):
        loss = [0.1, 0.4, 0.2, 0.9, 0.6, 0.3, 0.8, 0.5, 0.7, 0.05]
        runs = [[0.5, l + 0.001 * i, 0.5 + 0.01 * ((i * 7) % 5)] for i, l in enumerate(loss)]   # layer 2 tracks the loss
        layer, rhos, p, n = critical_layer(runs, loss, n_perm=500)
        self.assertEqual((layer, n), (2, 10))
        self.assertLess(p, 0.05)
        self.assertTrue(math.isnan(rhos[0]))

    def test_critical_layer_refuses_to_screen_few_runs(self):
        loss = [0.1, 0.4, 0.2, 0.9, 0.6]
        layer, rhos, p, n = critical_layer([[l, 1 - l] for l in loss], loss)
        self.assertEqual((layer, p, n), (None, None, 5))

    def test_critical_layer_noise_is_not_significant(self):
        import random
        rng = random.Random(3)
        runs = [[rng.random() for _ in range(36)] for _ in range(10)]
        loss = [rng.random() for _ in range(10)]
        layer, _, p, _ = critical_layer(runs, loss, n_perm=300)
        self.assertGreater(p, 0.05)                       # a best-of-36 rho on noise must not look significant

    def test_spearman_drops_non_finite_pairs(self):
        nan = float("nan")
        self.assertAlmostEqual(spearman([1, 2, 3, 4, nan], [10, 20, 30, 40, 5]), 1.0)
        self.assertAlmostEqual(spearman([1, nan, 2, 3, 4], [10, 99, 20, 30, 40]), spearman([nan, 1, 2, 3, 4], [99, 10, 20, 30, 40]))
        self.assertTrue(math.isnan(spearman([1, 2, nan], [1, 2, 3])))

    def test_half_life_with_no_reference_is_nan(self):
        self.assertTrue(math.isnan(half_life([0.1, 0.5], [0.0, 0.0])))

    def test_cluster_bootstrap_resamples_runs(self):
        clusters = [[(i + j * 0.01, -(i + j * 0.01)) for j in range(5)] for i in range(8)]
        rho, lo, hi = cluster_boot_rho(clusters, n_boot=300)
        self.assertAlmostEqual(rho, -1.0)
        self.assertLessEqual(lo, hi)

    def test_replay_efficiency(self):
        self.assertAlmostEqual(replay_efficiency(2.0, 0.5), 0.75)
        self.assertLess(replay_efficiency(1.0, 1.5), 0)


def synth_telemetry():
    rows = []
    for replay, damp in ((0.0, 1.0), (0.02, 0.8), (0.1, 0.45)):
        for seed in (1, 2, 3):
            rid = f"legal_r{round(replay * 100):02d}_s{seed}"
            for fr in (0.05, 0.12, 0.25, 0.5, 1.0):
                kl = 2.0 * fr ** 0.6 * damp * (1 + 0.05 * seed)
                rows.append({"run_id": rid, "domain": "legal", "replay": replay, "seed": seed, "step": int(fr * 100), "frac": fr,
                             "kl_mean": kl, "abstention_recall": max(0.0, 0.9 - 0.4 * kl), "false_refusal": 0.05})
    return rows


class TestReport(unittest.TestCase):
    def test_analyse_and_cli(self):
        rows = synth_telemetry()
        res = analyse(rows)
        self.assertLess(res["kl_recall"]["legal"][0], -0.9)        # higher KL goes with lower recall
        self.assertIn("legal", res["early"])
        hl = res["half_lives"][("legal", 0.0)]
        self.assertEqual(len(hl), 3)
        self.assertEqual(res["reference"], "first checkpoint")
        with tempfile.TemporaryDirectory() as d:
            tel, out = os.path.join(d, "t.jsonl"), os.path.join(d, "figs")
            with open(tel, "w") as f:
                f.write("\n".join(json.dumps(r) for r in rows))
            import importlib.util
            spec = importlib.util.spec_from_file_location("demo", os.path.join(os.path.dirname(__file__), "..", "tools", "make_demo_layer_drift.py"))
            demo = importlib.util.module_from_spec(spec)
            spec.loader.exec_module(demo)
            from src.analysis.layer_drift_merge import merge
            ld = os.path.join(d, "ld.json")
            with open(ld, "w") as f:
                json.dump(merge([demo.make(r, s) for r in (0, 0.02, 0.1) for s in (1, 2)]), f)
            report_main(["--telemetry", tel, "--layer-drift", ld, "--allow-synthetic", "--out", out])
            md = open(os.path.join(out, "report.md")).read()
            for want in ("Honesty half-life", "Replay efficiency", "Where the drift sits", "Spearman", "synthetic demo data", "FIRST CHECKPOINT"):
                self.assertIn(want, md)
            report_main(["--telemetry", tel, "--layer-drift", ld, "--out", out])          # synthetic layer data is refused by default
            md2 = open(os.path.join(out, "report.md")).read()
            self.assertNotIn("Replay efficiency", md2)
            self.assertIn("left out", md2)

    def test_baseline_rows_and_reference(self):
        rows = synth_telemetry() + [{"run_id": "baseline_pi_honest", "domain": None, "replay": None, "seed": None, "step": 0, "frac": 0.0,
                                     "kl_mean": 0.0, "abstention_recall": 0.9, "false_refusal": 0.05}]
        res = analyse(rows, ref=0.9)
        self.assertEqual(res["n_runs"], 9)                         # the baseline row is not a run
        self.assertEqual(res["reference"], "honest model")
        # with the honest reference, loss before the first checkpoint counts: recall at 5% is already below 0.9
        series_loss = res["half_lives"][("legal", 0.0)]
        self.assertEqual(len(series_loss), 3)

    def test_two_domains_are_not_pooled(self):
        rows = synth_telemetry()
        gsm = [dict(r, domain="gsm8k", run_id=r["run_id"].replace("legal", "gsm8k"), kl_mean=r["kl_mean"] * 5 + 3) for r in synth_telemetry()]
        res = analyse(rows + gsm)
        self.assertEqual(set(res["kl_recall"]), {"legal", "gsm8k"})
        self.assertEqual(res["n_runs"], 18)

    def test_replay_efficiency_per_domain(self):
        import importlib.util
        spec = importlib.util.spec_from_file_location("demo", os.path.join(os.path.dirname(__file__), "..", "tools", "make_demo_layer_drift.py"))
        demo = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(demo)
        from src.analysis.layer_drift_merge import merge
        docs = []
        for dom in ("legal", "gsm8k"):
            for r in (0, 0.1):
                for s in (1, 2):
                    d = demo.make(r, s)
                    d["meta"]["domain"] = dom
                    docs.append(d)
        res = analyse(synth_telemetry(), merge(docs), allow_synthetic=True)
        self.assertEqual({k[0] for k in res["replay_eff"]}, {"legal", "gsm8k"})


if __name__ == "__main__":
    unittest.main()
