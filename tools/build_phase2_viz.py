"""Build the interactive training pages (survival, panels, sources, KL compass, and the layer pages' measured card)
with the real Phase 2 telemetry preloaded.

    python3 tools/build_phase2_viz.py                       # V100 (Explorer) files -> figs/phase2/viz/
    python3 tools/build_phase2_viz.py --source "T4 (Kaggle)=runs/<folder>/telemetry.jsonl" ...

Each --source is "<hardware label>=<telemetry.jsonl>" (same as src/analysis/phase2_report.py). The data is embedded, so the
pages open by double-click with no file loading and no toy data. Open figs/phase2/viz/index.html.
The step-0 control (pi_honest_v4, base, prompted) and the measured per-layer drift are embedded too; pass
--baseline "" or --layer-drift "" to leave either out.
"""
import argparse
import json
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "viz"))
sys.path.insert(0, str(ROOT))
import build_standalone  # noqa: E402
from src.analysis.phase2_report import DEFAULT_SOURCES  # noqa: E402

STEP0 = "runs/P2_2026-12-08_step0_pi_honest_v4"
PAGES = ["index.html", "survival.html", "telemetry_panels.html", "source_heatmap.html", "kl_compass.html",
         "layer_drift_tower.html", "token_river.html", "refusal_flip.html"]


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--source", action="append")
    ap.add_argument("--seeds", type=int, nargs="+", help="only these seeds (default all)")
    ap.add_argument("--baseline", nargs="*", default=[STEP0 + "/baselines.jsonl", STEP0 + "/task_leakage.jsonl"],
                    help="step-0 rows (baselines.jsonl, task_leakage.jsonl); empty to leave out")
    ap.add_argument("--layer-drift", default="viz/layer_drift.json", help="merged layer_drift_merge output; empty to leave out")
    ap.add_argument("--out", default=str(ROOT / "figs" / "phase2" / "viz"))
    a = ap.parse_args(argv)
    sources = a.source or DEFAULT_SOURCES
    rows, hws = [], []
    for s in sources:
        hw, path = s.split("=", 1)
        hws.append(hw)
        rows += [l for l in (ROOT / path).read_text(encoding="utf8").splitlines()
                 if l.strip() and (not a.seeds or json.loads(l)["seed"] in a.seeds)]
    n_runs = len({json.loads(l)["run_id"] for l in rows})
    seeds = sorted({json.loads(l)["seed"] for l in rows})
    label = f"{' + '.join(sorted(set(hws)))}, {n_runs} runs" + (f", seed {seeds[0]} only" if len(seeds) == 1 else "")
    files = [{"name": f"{label} telemetry", "text": "\n".join(rows)}]
    files += [{"name": Path(b).name, "text": (ROOT / b).read_text(encoding="utf8")} for b in (a.baseline or []) if b]
    data_js = "<script>window.PRELOADED_TELEMETRY=" + json.dumps(files).replace("</", "<\\/") + ";</script>\n"
    if a.layer_drift:
        drift = json.loads((ROOT / a.layer_drift).read_text(encoding="utf8"))
        data_js += "<script>window.PRELOADED_DRIFT=" + json.dumps(drift).replace("</", "<\\/") + ";</script>\n"
    out = Path(a.out)
    build_standalone.build(out)
    for f in list(out.glob("*.html")):
        if f.name not in PAGES:
            f.unlink()
            continue
        html = f.read_text(encoding="utf8")
        if f.name != "index.html":
            html, n = re.subn(r"<script>", lambda m: data_js + "<script>", html, count=1)
            if n != 1:
                raise SystemExit(f"{f.name}: no script tag to precede")
        f.write_text(html, encoding="utf8")
    print(f"{label}: wrote {out}")


if __name__ == "__main__":
    main()
