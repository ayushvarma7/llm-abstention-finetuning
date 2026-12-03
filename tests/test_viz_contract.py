"""The pages read what the Python side writes. This runs viz/drift_data.js under node on files made by
tools/make_demo_layer_drift.py and layer_drift_merge.py, so a schema change on either side fails here."""
import importlib.util
import json
import os
import shutil
import subprocess
import tempfile
import unittest

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
NODE = shutil.which("node")

HARNESS = r"""
const fs = require('fs');
global.window = {};
global.document = { getElementById: () => null, addEventListener() {}, querySelector: () => null };
global.sessionStorage = { getItem: () => null, setItem() {} };
global.location = { pathname: '/x/index.html' };
eval(fs.readFileSync(process.argv[2], 'utf8'));
const D = window.DriftData;
const out = {};
const doc = D.normalize(JSON.parse(fs.readFileSync(process.argv[3], 'utf8')));
out.runs = doc.runs.length; out.synthetic = !!doc.synthetic; out.layers = doc.runs[0].layers;
out.cks = doc.runs[0].checkpoints.length; out.river = doc.runs[0].river.length;
const s = D.scales(doc); out.scales = s;
out.label = D.label(doc, 'f.json');
try { D.normalize({ schema: 'layer_drift_set/1', runs: [{ checkpoints: [{ step: 1, frac: .5, kl: [1], hid: [1], attn: [1], mlp: [1], lora_attn: [1] , lora_mlp: [1, 2] }] }] }); out.bad = 'accepted'; }
catch (e) { out.bad = e.message; }
const syn = D.normalize(D.synthetic()); out.synRuns = syn.runs.length; out.synFlag = !!syn.synthetic;
console.log(JSON.stringify(out));
"""


def demo():
    spec = importlib.util.spec_from_file_location("demo", os.path.join(ROOT, "tools", "make_demo_layer_drift.py"))
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


@unittest.skipUnless(NODE, "node not installed")
class TestVizContract(unittest.TestCase):
    def run_js(self, path):
        with tempfile.TemporaryDirectory() as d:
            h = os.path.join(d, "h.js")
            open(h, "w").write(HARNESS)
            r = subprocess.run([NODE, h, os.path.join(ROOT, "viz", "drift_data.js"), path], capture_output=True, text=True, timeout=60)
        self.assertEqual(r.returncode, 0, r.stderr)
        return json.loads(r.stdout.strip().splitlines()[-1])

    def test_single_run_file(self):
        with tempfile.TemporaryDirectory() as d:
            p = os.path.join(d, "one.json")
            json.dump(demo().make(0.02, 1), open(p, "w"))
            out = self.run_js(p)
        self.assertEqual((out["runs"], out["layers"], out["cks"], out["river"]), (1, 36, 5, 2))
        self.assertTrue(out["synthetic"])

    def test_merged_file_and_scales(self):
        from src.analysis.layer_drift_merge import merge
        m = demo()
        with tempfile.TemporaryDirectory() as d:
            p = os.path.join(d, "all.json")
            json.dump(merge([m.make(r, s) for r in (0, 0.02, 0.1) for s in (1, 2)]), open(p, "w"))
            out = self.run_js(p)
        self.assertEqual(out["runs"], 3)
        self.assertTrue(all(v > 0 for v in out["scales"].values()))
        self.assertIn("3 run groups", out["label"])
        self.assertIn("synthetic demo data", out["label"])               # a loaded demo file must say it is a demo
        self.assertIn("lora_mlp should be a list of", out["bad"])               # malformed files give a readable message
        self.assertEqual((out["synRuns"], out["synFlag"]), (3, True))


if __name__ == "__main__":
    unittest.main()
