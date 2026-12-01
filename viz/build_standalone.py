"""Inline drift_data.js and drift_ui.css into each page so the result is one self-contained file per page.

    python3 viz/build_standalone.py            # writes viz/dist/*.html
    python3 viz/build_standalone.py --out DIR  # somewhere else

Open a built page by double-clicking it, then use "Load layer_drift.json".
(Pages opened over http from viz/ also pick up a layer_drift.json sitting next to them.)
"""
import argparse
import re
from pathlib import Path

HERE = Path(__file__).resolve().parent
PAGES = ["layer_drift_tower.html", "token_river.html", "refusal_flip.html", "drift_mandala.html", "index.html"]


def build(out_dir):
    out_dir.mkdir(parents=True, exist_ok=True)
    js = (HERE / "drift_data.js").read_text(encoding="utf8")
    css = (HERE / "drift_ui.css").read_text(encoding="utf8")
    for name in PAGES:
        html = (HERE / name).read_text(encoding="utf8")
        html, n = re.subn(r'<script src="drift_data\.js"></script>', lambda m: "<script>\n" + js + "\n</script>", html)
        if n != (0 if name == "index.html" else 1):
            raise SystemExit(f"{name}: unexpected number of drift_data.js tags ({n})")
        html, n = re.subn(r'<link rel="stylesheet" href="drift_ui\.css">', lambda m: "<style>\n" + css + "\n</style>", html)
        if n != 1:
            raise SystemExit(f"{name}: expected one drift_ui.css link, found {n}")
        (out_dir / name).write_text(html, encoding="utf8")
        print("wrote", out_dir / name)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default=str(HERE / "dist"))
    build(Path(ap.parse_args().out))
