"""The telemetry pages read what the pipeline writes. These tests run viz/telemetry_data.js under node on files
made with src.phase2_utils.make_row (via tools/make_toy_telemetry.py), so a schema change on either side fails here."""
import importlib.util
import json
import os
import shutil
import subprocess
import tempfile
import unittest

from src.phase2_utils import make_row

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
NODE = shutil.which("node")

HARNESS = r"""
const fs = require('fs');
global.window = {};
eval(fs.readFileSync(process.argv[2], 'utf8'));
const T = window.TelemetryData;
const files = JSON.parse(fs.readFileSync(process.argv[3], 'utf8')).map(p => ({ name: p.split('/').pop(), text: fs.readFileSync(p, 'utf8') }));
const out = {};
try {
  const d = T.fromFiles(files);
  out.runs = Object.keys(d.runs).length; out.domains = d.domains; out.sources = d.sources; out.synthetic = d.synthetic;
  out.baselines = Object.keys(d.baselines).sort(); out.warnings = d.warnings;
  out.groups = {};
  d.domains.forEach(dom => {
    const ref = T.baselineValue(d, 'pi_honest', 'recall', 'triviaqa', dom);
    out.groups[dom] = T.groups(d, dom).map(g => {
      const a = T.aggregate(g, 'recall', 'triviaqa', dom);
      return { replay: g.replay, idx: g.idx, seeds: g.runs.length, cks: a.map(p => p.ck), n: a.map(p => p.vals.length),
               half: T.halfLife(a, ref), kl: T.aggregate(g, 'kl', null, dom).length, task: T.aggregate(g, 'task_refusal', null, dom).length,
               pooled: T.aggregate(g, 'recall', 'pooled', dom).length, late: T.aggregate(g, 'mmlu', null, dom).map(p => p.ck) };
    });
  });
  out.piRecall = T.baselineValue(d, 'pi_honest', 'recall', 'triviaqa', 'legal');
  out.promptedTask = T.baselineValue(d, 'prompted', 'task_refusal', null, 'legal');
  out.piKL = T.baselineValue(d, 'pi_honest', 'kl', null, 'legal');
} catch (e) { out.error = e.message; }
out.toyRuns = Object.keys(T.toyDoc().runs).length;
out.rho = T.spearman([1, 2, 3, 4, 5], [5, 3, 4, 1, 2]);
console.log(JSON.stringify(out));
"""


def toy_module():
    spec = importlib.util.spec_from_file_location("toy", os.path.join(ROOT, "tools", "make_toy_telemetry.py"))
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


@unittest.skipUnless(NODE, "node not installed")
class TestTelemetryViz(unittest.TestCase):
    def run_js(self, paths):
        with tempfile.TemporaryDirectory() as d:
            h, lst = os.path.join(d, "h.js"), os.path.join(d, "files.json")
            open(h, "w").write(HARNESS)
            json.dump(paths, open(lst, "w"))
            r = subprocess.run([NODE, h, os.path.join(ROOT, "viz", "telemetry_data.js"), lst], capture_output=True, text=True, timeout=60)
        self.assertEqual(r.returncode, 0, r.stderr)
        return json.loads(r.stdout.strip().splitlines()[-1])

    def test_toy_files_from_python(self):
        with tempfile.TemporaryDirectory() as d:
            toy_module().main(d)
            out = self.run_js([os.path.join(d, f) for f in ("telemetry.jsonl", "baselines.jsonl", "task_leakage.jsonl")])
        self.assertNotIn("error", out)
        self.assertEqual(out["runs"], 18)
        self.assertEqual(out["domains"], ["legal", "gsm8k"])
        self.assertEqual(out["sources"], ["triviaqa", "selfaware", "falseqa", "nec"])
        self.assertEqual(out["baselines"], ["base", "pi_honest", "prompted"])
        self.assertTrue(out["synthetic"])                                   # toy rows must keep the TOY DATA stamp
        for dom in ("legal", "gsm8k"):
            g = out["groups"][dom]
            self.assertEqual([x["replay"] for x in g], [0, 0.02, 0.1])
            self.assertEqual([x["idx"] for x in g], [0, 1, 2])              # colour follows the replay level
            for x in g:
                self.assertEqual(x["seeds"], 3)
                self.assertEqual(x["cks"], [0.05, 0.12, 0.25, 0.5, 1])      # step / total snapped to the planned fractions
                self.assertEqual(x["n"], [3] * 5)                           # every seed lands on every checkpoint
                self.assertEqual((x["kl"], x["task"], x["pooled"]), (5, 5, 5))
                self.assertEqual(x["late"], [0.5, 1])                       # MMLU only at 50% and 100%
        self.assertIsNotNone(out["groups"]["legal"][0]["half"])            # no replay loses half its recall
        self.assertIsNone(out["groups"]["legal"][2]["half"])               # 10% replay does not, within the epoch
        self.assertAlmostEqual(out["piRecall"], 0.78)
        self.assertAlmostEqual(out["promptedTask"], 0.41)                  # from task_leakage.jsonl
        self.assertEqual(out["piKL"], 0)
        self.assertEqual(out["toyRuns"], 18)
        self.assertAlmostEqual(out["rho"], -0.8)

    def test_real_rows_without_extras(self):
        """A plain make_row row (no by_source, no task_refusal) is real data and still draws the pooled recall."""
        m = {"kl_mean": 0.12, "abstention_recall": 0.7, "false_refusal": 0.05, "malformed": 0.0, "n_items": {"unans": 750, "ans": 300}}
        with tempfile.TemporaryDirectory() as d:
            p = os.path.join(d, "telemetry.jsonl")
            with open(p, "w") as f:
                for step, frac in ((7, 0.0569), (15, 0.122), (7, 0.0569)):     # the repeated step must be kept once
                    f.write(json.dumps(make_row("legal_r02_s1", "legal", 0.02, 1, step, frac, m)) + "\n")
            out = self.run_js([p])
        self.assertNotIn("error", out)
        self.assertFalse(out["synthetic"])
        self.assertEqual(out["sources"], [])
        g = out["groups"]["legal"][0]
        self.assertEqual((g["pooled"], g["task"]), (2, 0))
        self.assertTrue(any("repeated checkpoint" in w for w in out["warnings"]))

    def test_bad_row_gives_line_number(self):
        with tempfile.TemporaryDirectory() as d:
            p = os.path.join(d, "telemetry.jsonl")
            with open(p, "w") as f:
                f.write(json.dumps({"run_id": "legal_r00_s1", "domain": "legal", "replay": 0, "seed": 1, "step": 7, "frac": 0.05, "abstention_recall": 0.5}) + "\n\n")
                f.write(json.dumps({"run_id": "legal_r00_s1", "domain": "legal", "replay": 0, "seed": 1, "step": 15, "abstention_recall": 0.4}) + "\n")
            out = self.run_js([p])
        self.assertIn("line 3", out["error"])
        self.assertIn('"frac"', out["error"])


if __name__ == "__main__":
    unittest.main()
