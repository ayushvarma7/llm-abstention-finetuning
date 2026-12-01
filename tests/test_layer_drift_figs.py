import unittest

from src.analysis.layer_drift_figs import flip_layer, flip_series, mean_curve


class TestFigHelpers(unittest.TestCase):
    def test_flip_layer(self):
        self.assertEqual(flip_layer([0.1, 0.4, 0.5, 0.9]), 3)
        self.assertIsNone(flip_layer([0.1, 0.2]))

    def test_mean_curve_first_token_vs_all(self):
        items = [{"honest": [[0.0, 1.0], [1.0, 1.0]], "ckpts": {"5": [[0.0, 0.0], [0.0, 0.0]]}},
                 {"honest": [[1.0, 1.0], [1.0, 1.0]], "ckpts": {"5": [[0.0, 0.0], [0.0, 0.0]]}}]
        self.assertEqual(mean_curve(items), [0.5, 1.0])
        self.assertEqual(mean_curve(items, first_token_only=False), [0.75, 1.0])
        self.assertEqual(mean_curve(items, "5"), [0.0, 0.0])

    def test_flip_series(self):
        g = {"checkpoints": [{"step": 5, "frac": 0.5}, {"step": 9, "frac": 1.0}],
             "river": [{"honest": [[0.1, 0.9, 1.0]], "ckpts": {"5": [[0.1, 0.2, 0.9]], "9": [[0.0, 0.0, 0.1]]}}]}
        honest, pts = flip_series(g)
        self.assertEqual(honest, 2)
        self.assertEqual(pts, [(0.5, 3), (1.0, None)])
        self.assertEqual(flip_series({"checkpoints": [], "river": []}), (None, []))


if __name__ == "__main__":
    unittest.main()
