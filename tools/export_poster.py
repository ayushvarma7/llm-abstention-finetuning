"""Render poster/poster.html to the M2 poster files: 40 x 27 in landscape at 250 PPI (10000 x 6750 px).

    python tools/export_poster.py                    # poster/poster.png and poster/poster.jpg
    python tools/export_poster.py --html other.html --out-dir somewhere

Uses headless Google Chrome (the page is laid out at 4000 x 2700 CSS px, rendered at 2.5x) and Pillow to write
the JPG with 250 DPI metadata, lowering the JPG quality until the file is under the 15 MB limit.
"""
import argparse
import os
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
W_IN, H_IN, PPI, CSS_PER_IN = 40, 27, 250, 100
LIMIT = 15 * 1024 * 1024
CHROMES = ["/Applications/Google Chrome.app/Contents/MacOS/Google Chrome", "google-chrome", "google-chrome-stable", "chromium", "chromium-browser"]


def chrome():
    for c in CHROMES:
        p = c if os.path.exists(c) else shutil.which(c)
        if p:
            return p
    sys.exit("Google Chrome or Chromium not found; open poster/poster.html in a browser and print to PDF instead")


def render(html, png):
    scale = PPI / CSS_PER_IN
    w, h = W_IN * CSS_PER_IN, H_IN * CSS_PER_IN
    with tempfile.TemporaryDirectory() as prof:
        cmd = [chrome(), "--headless=new", "--disable-gpu", "--hide-scrollbars", "--no-first-run", f"--user-data-dir={prof}",
               f"--force-device-scale-factor={scale}", f"--window-size={w},{h}", "--virtual-time-budget=15000",
               f"--screenshot={png}", html.resolve().as_uri()]
        subprocess.run(cmd, check=True, capture_output=True, timeout=180)


def main(html, out_dir):
    from PIL import Image
    Image.MAX_IMAGE_PIXELS = None
    out_dir.mkdir(parents=True, exist_ok=True)
    png, jpg = out_dir / "poster.png", out_dir / "poster.jpg"
    render(html, png)
    im = Image.open(png).convert("RGB")
    want = (W_IN * PPI, H_IN * PPI)
    if im.size != want:
        sys.exit(f"rendered {im.size}, expected {want}: check the page size in {html}")
    im.save(png, dpi=(PPI, PPI), optimize=True)
    for q in (92, 88, 84, 80, 75, 70):
        im.save(jpg, quality=q, dpi=(PPI, PPI), optimize=True, progressive=True)
        if jpg.stat().st_size < LIMIT:
            break
    for p in (png, jpg):
        mb = p.stat().st_size / 2**20
        print(f"{p.relative_to(ROOT) if p.is_relative_to(ROOT) else p}: {want[0]} x {want[1]} px, {mb:.1f} MB {'OK' if mb < 15 else 'TOO BIG for Canvas (15 MB)'}")
    print(f"JPG quality {q}. Submit the JPG if the PNG is over 15 MB.")


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--html", type=Path, default=ROOT / "poster" / "poster.html")
    ap.add_argument("--out-dir", type=Path, default=ROOT / "poster")
    a = ap.parse_args()
    main(a.html, a.out_dir)
