"""Inline the shared scripts and drift_ui.css into each page so the result is one self-contained file per page.

    python3 viz/build_standalone.py            # writes viz/dist/*.html
    python3 viz/build_standalone.py --out DIR  # somewhere else

Open a built page by double-clicking it, then load your files with the page's file button (or drag them on).
Pages opened over http from viz/ also pick up layer_drift.json / telemetry.jsonl / baselines.jsonl sitting next to them.
"""
import argparse
import re
from pathlib import Path

HERE = Path(__file__).resolve().parent
# page -> the local scripts it must include, each exactly once
PAGES = {
    "index.html": ["lab_nav.js"],
    "survival.html": ["lab_nav.js", "telemetry_data.js"],
    "telemetry_panels.html": ["lab_nav.js", "telemetry_data.js"],
    "source_heatmap.html": ["lab_nav.js", "telemetry_data.js"],
    "kl_compass.html": ["lab_nav.js", "telemetry_data.js"],
    "layer_drift_tower.html": ["lab_nav.js", "drift_data.js"],
    "token_river.html": ["lab_nav.js", "drift_data.js"],
    "refusal_flip.html": ["lab_nav.js", "drift_data.js"],
    "drift_mandala.html": ["lab_nav.js", "drift_data.js"],
}


def build(out_dir):
    out_dir.mkdir(parents=True, exist_ok=True)
    css = (HERE / "drift_ui.css").read_text(encoding="utf8")
    for name, scripts in PAGES.items():
        html = (HERE / name).read_text(encoding="utf8")
        for js_name in scripts:
            js = (HERE / js_name).read_text(encoding="utf8")
            html, n = re.subn(r'<script src="' + re.escape(js_name) + r'"></script>', lambda m: "<script>\n" + js + "\n</script>", html)
            if n != 1:
                raise SystemExit(f"{name}: expected one {js_name} tag, found {n}")
        left = re.findall(r'<script src="([^"/:]+\.js)"></script>', html)
        if left:
            raise SystemExit(f"{name}: local scripts not inlined: {left}")
        html, n = re.subn(r'<link rel="stylesheet" href="drift_ui\.css">', lambda m: "<style>\n" + css + "\n</style>", html)
        if n != 1:
            raise SystemExit(f"{name}: expected one drift_ui.css link, found {n}")
        (out_dir / name).write_text(html, encoding="utf8")
        print("wrote", out_dir / name)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default=str(HERE / "dist"))
    build(Path(ap.parse_args().out))
