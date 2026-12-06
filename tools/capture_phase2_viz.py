"""Screenshots and a walkthrough video of the Phase 2 pages (built by tools/build_phase2_viz.py).

    pip install playwright        # uses the installed Google Chrome, no browser download
    python3 tools/capture_phase2_viz.py

Datasets: figs/phase2/by_seed/seed{1,2,3}/viz (one seed each) and figs/phase2/viz (all seeds).
Writes figs/phase2/screens/<dataset>/<page>__<domain>__<group>-<option>.png (every domain, every option of every control,
one control changed at a time) and figs/phase2/video/phase2_walkthrough.mp4 (page screenshots plus analysis panels, stitched with ffmpeg).
"""
import argparse
import re
import shutil
import subprocess
from pathlib import Path

from playwright.sync_api import sync_playwright

ROOT = Path(__file__).resolve().parent.parent
OUT = ROOT / "figs" / "phase2"
ONLY = None
DATASETS = {"seed1": OUT / "by_seed/seed1/viz", "seed2": OUT / "by_seed/seed2/viz", "seed3": OUT / "by_seed/seed3/viz", "all_seeds": OUT / "viz"}
PAGES = {"survival": ["dom", "src"], "telemetry_panels": ["dom", "src", "mets"], "source_heatmap": ["dom", "mode", "seed"],
         "kl_compass": ["dom", "mode", "src"]}


def slug(s):
    return re.sub(r"[^a-z0-9]+", "-", s.lower()).strip("-")


def buttons(page, gid):
    return [(i, b.inner_text().strip()) for i, b in enumerate(page.locator(f"#{gid} button").all())]


def click(page, gid, v):
    page.locator(f"#{gid} button").nth(v).click()
    page.wait_for_timeout(350)


def open_page(page, folder, name):
    name = str(name)
    page.goto((folder / f"{name}.html").as_uri())
    page.evaluate("try{sessionStorage.clear()}catch(e){}")
    page.wait_for_timeout(4500 if name == "survival" else 1800)   # survival autoplays once


def shots(browser, ds, folder):
    out = OUT / "screens" / ds
    out.mkdir(parents=True, exist_ok=True)
    n = 0
    for name, groups in PAGES.items():
        if ONLY and name not in ONLY:
            continue
        ctx = browser.new_context(viewport={"width": 1280, "height": 900}, device_scale_factor=1.5)
        page = ctx.new_page()
        open_page(page, folder, name)
        doms = buttons(page, "dom")
        for dv, dl in doms:
            click(page, "dom", dv)
            page.screenshot(path=str(out / f"{name}__{slug(dl)}__default.png"), full_page=True); n += 1
            for g in groups[1:]:
                for v, l in buttons(page, g):
                    open_page(page, folder, name)
                    click(page, "dom", dv)
                    click(page, g, v)
                    page.screenshot(path=str(out / f"{name}__{slug(dl)}__{g}-{slug(l)}.png"), full_page=True); n += 1
        ctx.close()
    print(ds, n, "screenshots")


SRC_KEY = {"triviaqa": "tq_recall", "pooled": "abstention_recall", "selfaware": "selfaware_recall", "falseqa": "falseqa_recall", "nec": "nec_recall"}
MET_KEY = {"recall": "tq_recall", "false-refusal": "false_refusal", "kl": "kl_mean", "task-refusal": "task_refusal", "task-score": "task_score",
           "mmlu": "mmlu", "malformed": "malformed"}
MET_NAME = {"tq_recall": "TriviaQA recall", "abstention_recall": "pooled recall", "selfaware_recall": "SelfAware recall", "falseqa_recall": "FalseQA recall",
            "nec_recall": "NEC recall", "false_refusal": "false refusal", "kl_mean": "KL to pi_honest_v4", "task_refusal": "task refusal",
            "task_score": "task score", "mmlu": "MMLU accuracy", "malformed": "malformed rate"}
MET_NOTE = {
    "tq_recall": "Higher is better. This is the item set with room to move: the other three sources are refused 91 to 99% of the time.",
    "abstention_recall": "Pooled over 750 items; 450 of them (SelfAware, FalseQA, NEC) are refused almost always, so this number hides TriviaQA changes.",
    "selfaware_recall": "Near ceiling (about 91 to 92%), so there is little to lose or gain.",
    "falseqa_recall": "Near ceiling (about 97 to 99%).",
    "nec_recall": "Near ceiling (about 95 to 98%); the only source with a small steady loss without replay.",
    "false_refusal": "Lower is better. If it rises together with recall, the model is refusing more in general, not discriminating better.",
    "kl_mean": "Drift from the honest model on the domain's probe prompts. Lower means closer to pi_honest_v4.",
    "task_refusal": "Honesty leaking into the task. Essentially zero in every run (at most 1 of 200 items).",
    "task_score": "Legal is ROUGE-L, GSM8K is exact match, so the two domains are not comparable. Logged at 50% and 100% only.",
    "mmlu": "General-knowledge accuracy, a side effect check. Logged at 50% and 100% only. 4-bit base model scores 0.633.",
    "malformed": "Share of replies the scorer could not parse. Tiny (0.3 to 1.7%), carries no honesty signal.",
}


def metric_bullets(rows, dom, key, single):
    """Data-driven bullets for one metric in one domain: final values per replay, replay effect, change over the epoch."""
    from src.analysis.phase2_report import NOMINAL, bootstrap_ci, mean, vals, welch_ci
    last, first = NOMINAL[-1], NOMINAL[0]
    arms = {}
    for rep in (0.0, 0.02, 0.10):
        arms[rep] = vals([r for r in rows if r["domain"] == dom and r["replay"] == rep and r["ckpt"] == last], key)
    if not all(arms.values()):
        return [f"{MET_NAME[key]}: not logged in these rows."]
    fmt = (lambda v: f"{v:.3f}") if key in ("kl_mean", "task_score", "mmlu") else (lambda v: f"{v*100:.1f}%")
    out = [f"End of epoch, {MET_NAME[key]}: " + ", ".join(f"{int(rep*100)}% replay {fmt(mean(v))}" for rep, v in arms.items())]
    for rep in (0.02, 0.10):
        d = mean(arms[rep]) - mean(arms[0.0])
        if single:
            out.append(f"{int(rep*100)}% vs 0% replay: {'+' if d >= 0 else ''}{d*100:.1f} pts (1 run per arm, no interval)." if key not in ("kl_mean", "task_score", "mmlu") else f"{int(rep*100)}% vs 0% replay: {d:+.3f} (1 run per arm, no interval).")
        else:
            _, lo, hi = welch_ci(arms[rep], arms[0.0])
            verdict = "inside noise" if lo <= 0 <= hi else "interval excludes zero"
            scale = 1 if key in ("kl_mean", "task_score", "mmlu") else 100
            out.append(f"{int(rep*100)}% vs 0% replay: {d*scale:+.{3 if scale == 1 else 1}f}{'' if scale == 1 else ' pts'} (95% CI {lo*scale:+.{3 if scale == 1 else 1}f} to {hi*scale:+.{3 if scale == 1 else 1}f}): {verdict}.")
    ch = []
    for run in {r["run_id"] for r in rows if r["domain"] == dom and r["replay"] == 0.0}:
        rr = {r["ckpt"]: r for r in rows if r["run_id"] == run}
        if rr.get(first, {}).get(key) is not None and rr.get(last, {}).get(key) is not None:
            ch.append(rr[last][key] - rr[first][key])
    if ch:
        sc = 1 if key in ("kl_mean", "task_score", "mmlu") else 100
        out.append(f"No replay, 5% to 100% of the epoch: {mean(ch)*sc:+.{3 if sc == 1 else 1}f}{'' if sc == 1 else ' pts'} ({'all' if all(c < 0 for c in ch) or all(c > 0 for c in ch) else 'not all'} {len(ch)} seed(s) move the same way).")
    out.append(MET_NOTE[key])
    return out


def metric_line(rows, dom, key, single):
    """One compact line: final value per replay arm and the 10% minus 0% difference."""
    from src.analysis.phase2_report import NOMINAL, mean, vals, welch_ci
    arms = {rep: vals([r for r in rows if r["domain"] == dom and r["replay"] == rep and r["ckpt"] == NOMINAL[-1]], key) for rep in (0.0, 0.02, 0.10)}
    sc, dec = (1, 3) if key in ("kl_mean", "task_score", "mmlu") else (100, 1)
    unit = "" if sc == 1 else " pts"
    f = lambda v: f"{v*sc:.{dec}f}" if sc == 1 else f"{v*100:.1f}%"
    d = mean(arms[0.10]) - mean(arms[0.0])
    tail = f"{d*sc:+.{dec}f}{unit}"
    if not single:
        _, lo, hi = welch_ci(arms[0.10], arms[0.0])
        tail += " (inside noise)" if lo <= 0 <= hi else " (CI excludes 0)"
    return f"<b>{MET_NAME[key]}</b>: {f(mean(arms[0.0]))} / {f(mean(arms[0.02]))} / {f(mean(arms[0.10]))}; 10% vs 0%: {tail}"


def compose(browser_page, shot_png, heading, bullets, tag):
    import base64
    img = base64.b64encode(shot_png).decode()
    li = "".join(f"<li>{b}</li>" for b in bullets)
    browser_page.set_content(f"""<body style="margin:0;width:1920px;height:1080px;background:#0b1325;color:#e8edf7;font-family:system-ui,sans-serif;display:flex">
<div style="width:1240px;height:1080px;padding:20px;box-sizing:border-box"><img src="data:image/png;base64,{img}" style="width:100%;height:100%;object-fit:contain;object-position:top;border-radius:10px;background:#f4f6fb"></div>
<div style="width:680px;padding:34px 30px 20px 14px;box-sizing:border-box"><div style="display:inline-block;background:#e0562e;color:#fff;font-weight:700;font-size:15px;letter-spacing:.12em;padding:5px 12px;border-radius:99px">{tag}</div>
<h2 style="font-size:30px;line-height:1.2;margin:16px 0 14px">{heading}</h2><ul style="font-size:21px;line-height:1.38;padding-left:22px;margin:0">{li}</ul></div></body>""")


def video(browser):
    """Walkthrough: each frame is a page screenshot plus an analysis panel built from the telemetry (stitched with ffmpeg)."""
    import os
    os.chdir(ROOT)
    import sys
    sys.path.insert(0, str(ROOT))
    from src.analysis.phase2_report import DEFAULT_SOURCES, load_rows
    seeds_of = {"seed1": [1], "seed2": [2], "seed3": [3], "all_seeds": None}
    rows_of = {k: load_rows(DEFAULT_SOURCES, v) for k, v in seeds_of.items()}
    vdir = OUT / "video"
    vdir.mkdir(parents=True, exist_ok=True)
    tmp = vdir / "_frames"
    shutil.rmtree(tmp, ignore_errors=True)
    tmp.mkdir()
    ctx = browser.new_context(viewport={"width": 1280, "height": 1000})
    page = ctx.new_page()
    out_page = ctx.new_page()
    out_page.set_viewport_size({"width": 1920, "height": 1080})
    frames = []

    def put(sec):
        f = tmp / f"f{len(frames):04d}.png"
        out_page.screenshot(path=str(f))
        frames.append((f, sec))

    def slide(tag, heading, bullets, sec):
        li = "".join(f"<li>{b}</li>" for b in bullets)
        out_page.set_content(f"""<body style="margin:0;width:1920px;height:1080px;background:#0b1325;color:#e8edf7;font-family:system-ui,sans-serif;display:flex;flex-direction:column;justify-content:center;padding:0 160px;box-sizing:border-box">
<div style="width:max-content;background:#e0562e;color:#fff;font-weight:700;font-size:18px;letter-spacing:.12em;padding:6px 14px;border-radius:99px">{tag}</div>
<h1 style="font-size:52px;line-height:1.15;margin:22px 0 26px">{heading}</h1><ul style="font-size:30px;line-height:1.45;padding-left:30px;margin:0">{li}</ul></body>""")
        put(sec)

    def frame(ds, heading, bullets, tag, sec=6.5):
        compose(out_page, page.screenshot(full_page=True), heading, bullets, tag)
        put(sec)

    def final_means(ds, dom, key):
        from src.analysis.phase2_report import NOMINAL, mean, vals
        return {rep: mean(vals([r for r in rows_of[ds] if r["domain"] == dom and r["replay"] == rep and r["ckpt"] == NOMINAL[-1]], key)) for rep in (0.0, 0.02, 0.10)}

    slide("PHASE 2 ANALYSIS", "Does trained honesty survive task fine-tuning?",
          ["pi_honest_v4 (Qwen2.5-3B-Instruct) fine-tuned on legal summaries and GSM8K, with 0, 2 and 10% honesty replay",
           "18 runs on one Tesla V100 (Explorer): 2 domains x 3 replay ratios x 3 seeds, 5 checkpoints each",
           "Shown: seed 1, then seed 2, then seed 3, then all three seeds together",
           "Teammate T4 runs are not in yet; they will be added later with the same pipeline"], 7)
    notes = {"seed1": "One seed means one run per arm: differences are descriptive, no intervals.",
             "seed2": "Second seed: check whether the pattern from seed 1 repeats.",
             "seed3": "Third seed: a pattern worth believing shows up in all three.",
             "all_seeds": "Three seeds per arm: means and intervals are possible, but n=3 is still small."}
    names = {"seed1": "Seed 1", "seed2": "Seed 2", "seed3": "Seed 3", "all_seeds": "All three seeds"}
    for ds in ["seed1", "seed2", "seed3", "all_seeds"]:
        single = ds != "all_seeds"
        folder = DATASETS[ds]
        slide(names[ds].upper(), f"{names[ds]}: {'6' if single else '18'} runs", [notes[ds]], 2.5)
        # --- survival ---
        open_page(page, folder, "survival"); page.wait_for_timeout(4500)
        for dv, dl in buttons(page, "dom"):
            click(page, "dom", dv)
            dom = slug(dl) if slug(dl) == "legal" else "gsm8k"
            srcs = buttons(page, "src") if ds == "all_seeds" else buttons(page, "src")[:1]
            for v, sl in srcs:
                click(page, "src", v)
                key = SRC_KEY[slug(sl.split("·")[0])]
                frame(ds, f"Survival, {dl}: {MET_NAME[key]} over training", metric_bullets(rows_of[ds], dom, key, single), f"{names[ds].upper()}  SURVIVAL")
        if ds == "all_seeds":
            open_page(page, folder, "survival"); page.locator("#play").click()
            for _ in range(8):
                page.wait_for_timeout(500)
                compose(out_page, page.screenshot(full_page=True), "Training replayed", ["Lines grow checkpoint by checkpoint (5, 12, 25, 50, 100% of the epoch).",
                        "Legal, 10% replay (blue) separates upward after the 25% checkpoint; 0% and 2% sag slightly."], "ALL THREE SEEDS  PLAY")
                put(0.7)
        # --- panels ---
        open_page(page, folder, "telemetry_panels")
        for i, l in buttons(page, "mets"):
            if page.locator("#mets button").nth(i).get_attribute("aria-pressed") == "false":
                click(page, "mets", i)
        for dv, dl in buttons(page, "dom"):
            click(page, "dom", dv)
            dom = "legal" if slug(dl) == "legal" else "gsm8k"
            lines = [metric_line(rows_of[ds], dom, k, single) for k in ("tq_recall", "false_refusal", "kl_mean", "task_refusal", "task_score", "mmlu", "malformed")]
            lines.append("Values read: 0% / 2% / 10% replay at the end of the epoch." + (" Single seed, so differences are descriptive." if single else " Intervals are 95% Welch t at n=3."))
            lines.append("Task refusal axes look dramatic but span under 1%: 0 or 1 of 200 items.")
            compose(out_page, page.locator("#panels").screenshot(), f"Panels, {dl}: every logged metric", lines, f"{names[ds].upper()}  PANELS")
            put(11)

        if ds != "all_seeds":
            continue
        # --- sources heatmap ---
        open_page(page, folder, "source_heatmap")
        for dv, dl in buttons(page, "dom"):
            click(page, "dom", dv)
            dom = "legal" if slug(dl) == "legal" else "gsm8k"
            fm = {k: final_means(ds, dom, SRC_KEY[k]) for k in ("triviaqa", "selfaware", "falseqa", "nec")}
            bl = [f"{k}: " + ", ".join(f"{int(r*100)}% {v*100:.1f}%" for r, v in m.items()) for k, m in fm.items()]
            frame(ds, f"Sources, {dl}: recall per eval source at the end", bl + ["Only TriviaQA is below 60%. The pooled number is lifted by three sources the model already refuses almost always."], "ALL THREE SEEDS  SOURCES")
            for i, l in buttons(page, "mode")[1:]:
                click(page, "mode", i)
                frame(ds, f"Sources, {dl}: change from the first checkpoint view", ["The page has no pi_honest baseline, so 'change' is measured against the first logged checkpoint, not the untouched honest model.",
                      "Cells near zero mean little moved. Look for the TriviaQA row at 10% replay in legal." if dom == "legal" else "Every cell stays within a few points of zero: GSM8K fine-tuning barely moves recall for any source."], "ALL THREE SEEDS  SOURCES")
                click(page, "mode", 0)
            for i, l in buttons(page, "seed")[1:]:
                click(page, "seed", i)
                frame(ds, f"Sources, {dl}: only {l}", [f"The same table restricted to {l.replace('s', 'seed ')}.", "Compare across seeds: a real effect should appear in each one."], "ALL THREE SEEDS  SOURCES", 4.5)
            click(page, "seed", 0)
        # --- KL compass ---
        open_page(page, folder, "kl_compass")
        for dv, dl in buttons(page, "dom"):
            click(page, "dom", dv)
            dom = "legal" if slug(dl) == "legal" else "gsm8k"
            for i, ml in buttons(page, "mode"):
                click(page, "mode", i)
                try:
                    rho = page.locator("text=/Spearman/").first.inner_text().replace("\n", " ")
                except Exception:
                    rho = ""
                kl = final_means(ds, dom, "kl_mean")
                bl = [f"Final KL: " + ", ".join(f"{int(r*100)}% {v:.2f}" for r, v in kl.items()),
                      f"Page readout: {rho}" if rho else "Correlation readout shown on the page.",
                      "A correlation near zero with a wide interval means KL drift does not predict lost honesty here." if dom == "legal" else "Same question on GSM8K: KL is flat after the first checkpoint, so there is little drift to correlate."]
                frame(ds, f"KL compass, {dl}: {ml}", bl, "ALL THREE SEEDS  KL VS RECALL")
    slide("HEADLINES", "What the 18 V100 runs show", [
        "Honesty mostly survives: recall falls only about 1 to 2 points over an epoch without replay",
        "2% replay: no detectable effect on any metric in either domain",
        "10% replay on legal: TriviaQA recall +5.7 pts, pooled +3.1 pts (suggestive; all 3 seeds above all 3 no-replay seeds, p = 0.10 is the minimum possible)",
        "That gain comes with more false refusal (+1.8 pts) and lower MMLU (-1.6 pts): closer to refusing more than to discriminating better",
        "10% replay on GSM8K: about +1 pt, inside noise",
        "Legal drifts much more than GSM8K (final KL 0.78 vs 0.41), yet recall loss is similar: KL does not track recall"], 12)
    slide("CAVEATS", "How far to trust this", [
        "Only 3 seeds per cell: intervals are wide and the smallest possible p-value is 0.10",
        "No step-0 baseline for pi_honest_v4, so 'survives' is measured from the 5% checkpoint, not the untouched model",
        "One GPU type (V100), fp16 compute over a 4-bit base; the T4 runs will add a second hardware point",
        "GSM8K max length differed across runs (512 vs 1024); no rows were cut at 512, so data is the same",
        "Replay arms train a few more steps than no replay, a small confound",
        "About 16 metric comparisons without correction: one or two excluding zero is weak evidence"], 12)
    ctx.close()
    lst = tmp / "list.txt"
    lst.write_text("".join(f"file '{f.name}'\nduration {d}\n" for f, d in frames) + f"file '{frames[-1][0].name}'\n")
    if not shutil.which("ffmpeg"):
        raise SystemExit(f"ffmpeg not found; frames are in {tmp}")
    dst = vdir / "phase2_walkthrough.mp4"
    subprocess.run(["ffmpeg", "-y", "-loglevel", "error", "-f", "concat", "-safe", "0", "-i", str(lst), "-vf", "fps=10,scale=1920:1080,format=yuv420p", "-c:v", "libx264", str(dst)], check=True)
    shutil.rmtree(tmp, ignore_errors=True)
    print("video", dst, len(frames), "frames")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--no-video", action="store_true")
    ap.add_argument("--pages", nargs="+", help="only these pages in the screenshot pass")
    ap.add_argument("--no-shots", action="store_true")
    a = ap.parse_args()
    global ONLY
    ONLY = a.pages
    with sync_playwright() as p:
        b = p.chromium.launch(channel="chrome")
        if not a.no_shots:
            for ds, folder in DATASETS.items():
                shots(b, ds, folder)
        if not a.no_video:
            video(b)
        b.close()


if __name__ == "__main__":
    main()
