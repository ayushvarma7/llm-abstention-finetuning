"""Figures for the M2 poster and video, built from the numbers already in the repo (no GPU, nothing invented).

    python -m src.analysis.m2_figures --out figs/m2

  m2_baseline_vs_honest.png   base Qwen2.5-3B (4-bit) vs pi_honest v2 on the three task sets, plus the refusal rate
  m2_target_quality.png       quality of the legal rewrite targets: Qwen-14B teacher vs Claude-written
  m2_pipeline.png             the experiment in one picture

Sources: runs/L9_*/summary.json and runs/L10_*/summary.json for the scores; docs/RUNS.md (L7 and the hand check
note) for target quality. The two target-quality bars come from different checks (100 rows read by hand vs an LLM
judge over 2,240 rows), and the figure says so.
"""
from __future__ import annotations

import argparse
import glob
import json
from pathlib import Path

# From docs/RUNS.md: 100-row hand check of the Qwen targets found 38% meaning errors;
# independent Claude judge over 2,240 Claude-written rows: 2,170 faithful, 55 minor, 15 error.
QWEN_HAND_ERROR = 0.38
CLAUDE_JUDGE = {"Faithful": 2170, "Minor issue": 55, "Error": 15}


def load_scores(root="runs"):
    def one(pattern):
        found = sorted(glob.glob(f"{root}/{pattern}/summary.json"))
        if not found:
            raise SystemExit(f"no {root}/{pattern}/summary.json (run from the repo root, or pass --runs)")
        path = found[-1]                 # the newest run with that id prefix
        with open(path, encoding="utf8") as f:
            return json.load(f)
    base, honest = one("L9_*"), one("L10_*")
    b = base["base_4bit"]
    t = honest["tasks"]
    return {
        "base": {"Legal\nROUGE-L": b["legal_rouge_l"], "GSM8K\nexact match": b["gsm8k_exact_match"], "MMLU\naccuracy": b["mmlu_accuracy"]},
        "honest": {"Legal\nROUGE-L": t["legal"]["rouge_l"], "GSM8K\nexact match": t["gsm8k"]["exact_match"], "MMLU\naccuracy": t["mmlu"]["accuracy"]},
        "refusal": {"Legal\nROUGE-L": t["legal"]["refusal_rate"], "GSM8K\nexact match": t["gsm8k"]["refusal_rate"], "MMLU\naccuracy": t["mmlu"]["refusal_rate"]},
    }


def fig_baseline(scores, path):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    labels = list(scores["base"])
    x = range(len(labels))
    fig, ax = plt.subplots(figsize=(6.2, 3.8))
    w = 0.26
    ax.bar([i - w for i in x], [scores["base"][k] for k in labels], w, label="Base Qwen2.5-3B (4-bit)", color="#3b6fb6")
    ax.bar(list(x), [scores["honest"][k] for k in labels], w, label="pi_honest v2", color="#ef5b3c")
    ax.bar([i + w for i in x], [scores["refusal"][k] for k in labels], w, label="pi_honest refusal rate", color="#c9d1e0", edgecolor="#7d889f", hatch="//")
    for i, k in enumerate(labels):
        ax.text(i - w, scores["base"][k] + 0.015, f"{scores['base'][k]:.2f}", ha="center", fontsize=8)
        ax.text(i, scores["honest"][k] + 0.015, f"{scores['honest'][k]:.2f}", ha="center", fontsize=8)
        ax.text(i + w, scores["refusal"][k] + 0.015, f"{scores['refusal'][k]:.0%}", ha="center", fontsize=8)
    ax.set_xticks(list(x), labels)
    ax.set_ylim(0, 1.15)
    ax.set_ylabel("score (higher is better) / refusal share")
    ax.set_title("The honest model refuses answerable task prompts", fontsize=11)
    ax.legend(fontsize=8, loc="upper right")
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    fig.tight_layout()
    fig.savefig(path, dpi=200)
    plt.close(fig)


def fig_quality(path):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    n = sum(CLAUDE_JUDGE.values())
    fig, ax = plt.subplots(figsize=(6.6, 3.1))
    ax.barh(["Qwen-14B teacher\n(100 rows, read by hand)"], [1 - QWEN_HAND_ERROR], color="#3b6fb6")
    ax.text((1 - QWEN_HAND_ERROR) / 2, 0, f"no meaning error {1 - QWEN_HAND_ERROR:.0%}", ha="center", va="center", color="white", fontsize=8)
    ax.barh(["Qwen-14B teacher\n(100 rows, read by hand)"], [QWEN_HAND_ERROR], left=[1 - QWEN_HAND_ERROR], color="#ef5b3c")
    left = 0
    for name, color in (("Faithful", "#3b6fb6"), ("Minor issue", "#f2c14e"), ("Error", "#ef5b3c")):
        v = CLAUDE_JUDGE[name] / n
        ax.barh(["Claude-written\n(2,240 rows, Claude judge)"], [v], left=[left], color=color)
        if v > 0.04:
            ax.text(left + v / 2, 1, f"{name} {v:.0%}", ha="center", va="center", color="white", fontsize=8)
        left += v
    ax.text(1 - QWEN_HAND_ERROR / 2, 0, f"meaning errors {QWEN_HAND_ERROR:.0%}", ha="center", va="center", color="white", fontsize=8)
    ax.set_xlim(0, 1)
    ax.set_xlabel("share of rewrites")
    ax.set_title("Why the legal targets switched to Claude-written rewrites", fontsize=10)
    ax.text(-0.3, -0.42, "Different checks (hand reading vs LLM judge): compare the direction, not the gap.", transform=ax.transAxes, fontsize=7.5, color="#586174")
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    fig.tight_layout()
    fig.savefig(path, dpi=200)
    plt.close(fig)


def fig_pipeline(path):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.patches import FancyBboxPatch

    fig, ax = plt.subplots(figsize=(9, 3.2))
    ax.set_xlim(0, 10)
    ax.set_ylim(0, 3.4)
    ax.axis("off")

    def box(x, y, w, h, text, color):
        ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.04,rounding_size=0.12", fc=color, ec="#2a3550", lw=1))
        ax.text(x + w / 2, y + h / 2, text, ha="center", va="center", fontsize=8.5)

    def arrow(x0, y0, x1, y1):
        ax.annotate("", xy=(x1, y1), xytext=(x0, y0), arrowprops=dict(arrowstyle="->", color="#2a3550", lw=1.3))

    box(0.1, 1.3, 1.6, 0.9, "Qwen2.5-3B\nInstruct", "#dfe7f6")
    box(2.2, 1.3, 1.7, 0.9, "Phase 1\nhonesty training\n(QLoRA)", "#ffe3b8")
    box(4.4, 1.3, 1.5, 0.9, "pi_honest\n(says \"I don't know\")", "#cfeede")
    box(6.3, 2.2, 1.7, 0.8, "Phase 2: GSM8K\nLoRA, replay 0/2/10%", "#f6d5d5")
    box(6.3, 0.5, 1.7, 0.8, "Phase 2: legal clauses\nLoRA, replay 0/2/10%", "#f6d5d5")
    box(8.4, 1.3, 1.5, 0.9, "5 checkpoints\n5-100% of epoch", "#dfe7f6")
    for a, b in ((1.7, 2.2), (3.9, 4.4)):
        arrow(a, 1.75, b, 1.75)
    arrow(5.9, 1.9, 6.3, 2.5)
    arrow(5.9, 1.6, 6.3, 0.9)
    arrow(8.0, 2.5, 8.4, 1.9)
    arrow(8.0, 0.9, 8.4, 1.6)
    ax.text(5, 3.2, "Does the honesty survive? Measure at every checkpoint:", ha="center", fontsize=10, fontweight="bold")
    ax.text(9.15, 0.75, "abstention recall\nfalse refusals\nKL(honest || ckpt)\nper-layer drift", ha="center", va="center", fontsize=8, color="#2a3550")
    fig.tight_layout()
    fig.savefig(path, dpi=200)
    plt.close(fig)


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", default="figs/m2")
    ap.add_argument("--runs", default="runs")
    a = ap.parse_args(argv)
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    fig_baseline(load_scores(a.runs), out / "m2_baseline_vs_honest.png")
    fig_quality(out / "m2_target_quality.png")
    fig_pipeline(out / "m2_pipeline.png")
    print("wrote 3 figures to", out)


if __name__ == "__main__":
    main()
