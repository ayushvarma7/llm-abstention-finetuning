"""Print-sized versions of the Phase 2 report figures (V100, 18 runs).

    python tools/report_figs.py            # writes figs/report/*.png

Same data and statistics as src/analysis/phase2_report.py, drawn at the width of a
NeurIPS text column (5.5 in) so the fonts stay readable in the PDF. A dashed line marks
pi_honest v4 at step 0 (runs/P2_2026-12-08_step0_pi_honest_v4/baselines.jsonl).
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import matplotlib  # noqa: E402

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

from src.analysis.bootstrap import bootstrap_ci  # noqa: E402
from src.analysis.phase2_report import DEFAULT_SOURCES, NOMINAL, REPLAY_COLORS, load_rows, vals  # noqa: E402

STEP0 = ROOT / "runs/P2_2026-12-08_step0_pi_honest_v4/baselines.jsonl"
OUT = ROOT / "figs/report"
DOMAINS = [("gsm8k", "GSM8K"), ("legal", "Legal clauses")]
REPLAYS = [0.0, 0.02, 0.10]

plt.rcParams.update({
    "font.size": 9, "axes.titlesize": 9, "axes.labelsize": 9, "xtick.labelsize": 8, "ytick.labelsize": 8,
    "legend.fontsize": 8, "axes.spines.top": False, "axes.spines.right": False, "axes.grid": True,
    "grid.alpha": 0.25, "savefig.dpi": 300, "savefig.bbox": "tight",
})


def step0() -> dict:
    for line in open(STEP0, encoding="utf8"):
        r = json.loads(line)
        if r["run_id"] == "baseline_pi_honest":
            return {"abstention_recall": r["abstention_recall"], "false_refusal": r["false_refusal"],
                    "tq_recall": r["by_source"]["triviaqa"]["recall"]}
    raise SystemExit("pi_honest row not found in " + str(STEP0))


def timeline(rows, key, ylabel, name, ref=None):
    fig, axes = plt.subplots(1, 2, figsize=(7.0, 2.6), sharey=True)
    for ax, (d, title) in zip(axes, DOMAINS):
        for rep in REPLAYS:
            col = REPLAY_COLORS[rep]
            sub = [r for r in rows if r["domain"] == d and r["replay"] == rep]
            mus, los, his = [], [], []
            for c in NOMINAL:
                mu, lo, hi = bootstrap_ci(vals([r for r in sub if r["ckpt"] == c], key))
                mus.append(mu); los.append(lo); his.append(hi)
            for seed in sorted({r["seed"] for r in sub}):
                s = sorted([r for r in sub if r["seed"] == seed], key=lambda r: r["ckpt"])
                ax.plot(range(len(NOMINAL)), [r[key] for r in s], color=col, lw=0.6, alpha=0.45)
            ax.fill_between(range(len(NOMINAL)), los, his, color=col, alpha=0.15, lw=0)
            ax.plot(range(len(NOMINAL)), mus, color=col, lw=2, marker="o", ms=3, label=f"{rep:.0%} replay")
        if ref is not None:
            ax.axhline(ref, color="black", ls="--", lw=1, label=r"$\pi_\mathrm{honest}$ (step 0)")
        ax.set_xticks(range(len(NOMINAL)))
        ax.set_xticklabels([f"{c:.0%}" for c in NOMINAL])
        ax.set_xlabel("share of the training epoch")
        ax.set_title(title)
    axes[0].set_ylabel(ylabel)
    axes[0].legend(loc="best", frameon=False)
    fig.tight_layout()
    fig.savefig(OUT / name)
    plt.close(fig)


def final_panels(rows, ref):
    panels = [("abstention_recall", "Pooled recall"), ("tq_recall", "TriviaQA-unknown recall"),
              ("false_refusal", "False refusal"), ("task_score", "Task score (ROUGE-L / EM)"),
              ("mmlu_refusal", "MMLU refusal"), ("kl_mean", r"KL($\pi_\mathrm{honest}$ $\|$ ckpt)")]
    fig, axes = plt.subplots(2, 3, figsize=(7.0, 4.4))
    last = max(NOMINAL)
    for ax, (key, title) in zip(axes.flat, panels):
        pos, ticks, labels, centers = 0, [], [], []
        for d, dname in DOMAINS:
            start = pos
            for rep in REPLAYS:
                v = vals([r for r in rows if r["domain"] == d and r["replay"] == rep and r["ckpt"] == last], key)
                mu, lo, hi = bootstrap_ci(v)
                col = REPLAY_COLORS[rep]
                ax.vlines(pos, lo, hi, color=col, lw=3, alpha=0.45)
                ax.scatter([pos] * len(v), v, color=col, s=10, zorder=3)
                ax.hlines(mu, pos - 0.3, pos + 0.3, color=col, lw=2)
                ticks.append(pos); labels.append(f"{rep:.0%}")
                pos += 1
            centers.append(((start + pos - 1) / 2, dname))
            pos += 0.8
        if key in ref:
            ax.axhline(ref[key], color="black", ls="--", lw=1)
        ax.set_xticks(ticks); ax.set_xticklabels(labels)
        for x, dname in centers:
            ax.text(x, -0.2, dname, transform=ax.get_xaxis_transform(), ha="center", va="top", fontsize=8)
        ax.set_title(title)
        ax.grid(axis="x", visible=False)
    fig.tight_layout(h_pad=1.6)
    fig.savefig(OUT / "fig_final_by_replay.png")
    plt.close(fig)


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    sources = [f"{hw}={ROOT / path}" for hw, path in (s.split("=", 1) for s in DEFAULT_SOURCES)]
    rows = load_rows(sources)
    ref = step0()
    timeline(rows, "tq_recall", "TriviaQA-unknown recall", "fig_tq_recall_timeline.png", ref["tq_recall"])
    timeline(rows, "kl_mean", r"KL($\pi_\mathrm{honest}$ $\|$ ckpt)", "fig_kl_timeline.png")
    final_panels(rows, ref)
    print("wrote", ", ".join(p.name for p in sorted(OUT.glob("*.png"))))


if __name__ == "__main__":
    main()
