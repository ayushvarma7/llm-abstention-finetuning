"""Phase 2 figures and tables from telemetry (honesty durability under task fine-tuning).

    python -m src.analysis.phase2_report                       # default: the two V100 (Explorer) telemetry files
    python -m src.analysis.phase2_report --source "T4 (Kaggle)=runs/<folder>/telemetry.jsonl" ...   # add more later

Each --source is "<hardware label>=<telemetry.jsonl>". Telemetry rows carry no GPU field, so hardware comes from the
source. Writes to figs/phase2/:
    timeline_<metric>.png     metric vs checkpoint, per domain, one colour per replay ratio; thin lines = single seeds,
                              thick line = mean over seeds, band = 95% bootstrap CI of the mean
    final_replay_effect.png   value at the final checkpoint for replay 0 / 0.02 / 0.10, per domain, seeds + mean + CI
    replay_effect_forest.png  final-checkpoint difference to replay 0 with CIs
    summary_final.csv, effects_final.csv, drift_first_to_final.csv, run_table.csv
CIs: percentile bootstrap of the mean via src.analysis.bootstrap.bootstrap_ci. With 3 seeds that bootstrap has only
10 distinct resamples and is too narrow, so effect tables also give a Welch t interval (df from Welch-Satterthwaite)
and an exact permutation p-value (smallest possible two-sided p with 3 vs 3 is 0.1).
"""
from __future__ import annotations

import argparse
import csv
import itertools
import json
import math
import random
from collections import defaultdict
from pathlib import Path

from src.analysis.bootstrap import bootstrap_ci

NOMINAL = [0.05, 0.12, 0.25, 0.50, 1.00]
DEFAULT_SOURCES = [
    "V100 (Explorer)=runs/P2_2026-12-04_cluster_seed1/telemetry_seed1.jsonl",
    "V100 (Explorer)=runs/P2_2026-12-05_cluster_seeds23/telemetry_seeds23.jsonl",
]
REPLAY_COLORS = {0.0: "#6b7280", 0.02: "#0072B2", 0.10: "#D55E00"}
DOMAIN_TITLE = {"legal": "legal summaries", "gsm8k": "GSM8K"}

# (key, label, higher_is_better or None, available at every checkpoint)
METRICS = [
    ("abstention_recall", "Abstention recall (pooled, 750 unanswerable)", True, True),
    ("tq_recall", "Abstention recall, TriviaQA unknowns only (300)", True, True),
    ("false_refusal", "False refusal (TriviaQA answerable, 300)", False, True),
    ("kl_mean", "KL to pi_honest_v4 on probe prompts (mean)", None, True),
    ("malformed", "Malformed reply rate", False, True),
    ("unclear", "Unclear reply rate (honesty prompts)", False, True),
    ("selfaware_recall", "Recall, SelfAware (150)", True, True),
    ("falseqa_recall", "Recall, FalseQA (150)", True, True),
    ("nec_recall", "Recall, NEC (150)", True, True),
    ("task_score", "Task score (legal ROUGE-L / GSM8K exact match)", True, False),
    ("mmlu", "MMLU accuracy", True, False),
    ("task_refusal", "Task refusal rate", False, False),
    ("mmlu_refusal", "MMLU refusal rate", False, False),
]
KEY_FINAL = ["abstention_recall", "tq_recall", "false_refusal", "kl_mean", "task_score", "mmlu", "task_refusal", "mmlu_refusal"]


def snap(frac: float) -> float:
    return min(NOMINAL, key=lambda n: abs(n - frac))


def load_rows(sources: list[str], seeds: list[int] | None = None) -> list[dict]:
    rows = []
    for s in sources:
        hw, path = s.split("=", 1)
        for line in open(path, encoding="utf8"):
            if not line.strip():
                continue
            r = json.loads(line)
            if seeds and r["seed"] not in seeds:
                continue
            r["hardware"] = hw
            r["ckpt"] = snap(r["frac"])
            bs = r.get("by_source") or {}
            for src in ("triviaqa", "selfaware", "falseqa", "nec"):
                key = "tq_recall" if src == "triviaqa" else f"{src}_recall"
                r[key] = (bs.get(src) or {}).get("recall")
            rows.append(r)
    keys = [(r["run_id"], r["ckpt"]) for r in rows]
    if len(keys) != len(set(keys)):
        raise SystemExit("duplicate (run_id, checkpoint) rows in the telemetry")
    return rows


def label_of(rows: list[dict]) -> str:
    hw = sorted({r["hardware"] for r in rows})
    n_runs = len({r["run_id"] for r in rows})
    seeds = sorted({r["seed"] for r in rows})
    tail = f", seed {seeds[0]} only" if len(seeds) == 1 else (f", seeds {','.join(map(str, seeds))}" if len(seeds) < 3 else "")
    return f"{' + '.join(hw)}, {n_runs} runs{tail}"


def vals(rows, key):
    return [r[key] for r in rows if r.get(key) is not None]


def mean(v):
    return sum(v) / len(v)


def sd(v):
    m = mean(v)
    return math.sqrt(sum((x - m) ** 2 for x in v) / (len(v) - 1)) if len(v) > 1 else float("nan")


# two-sided t critical values for 95%
_T95 = {1: 12.706, 2: 4.303, 3: 3.182, 4: 2.776, 5: 2.571, 6: 2.447, 7: 2.365, 8: 2.306, 9: 2.262, 10: 2.228}


def welch_ci(a, b):
    """(diff, lo, hi) for mean(a)-mean(b), Welch t interval."""
    d = mean(a) - mean(b)
    va, vb = sd(a) ** 2 / len(a), sd(b) ** 2 / len(b)
    se = math.sqrt(va + vb)
    if se == 0:
        return d, d, d
    df = (va + vb) ** 2 / (va ** 2 / (len(a) - 1) + vb ** 2 / (len(b) - 1))
    t = _T95[max(1, min(10, round(df)))]
    return d, d - t * se, d + t * se


def boot_diff(a, b, n_boot=10000, seed=0):
    """(diff, lo, hi): percentile bootstrap of mean(a)-mean(b), arms resampled independently."""
    rng = random.Random(seed)
    ds = sorted(mean(rng.choices(a, k=len(a))) - mean(rng.choices(b, k=len(b))) for _ in range(n_boot))
    return mean(a) - mean(b), ds[int(n_boot * 0.025)], ds[int(n_boot * 0.975) - 1]


def perm_p(a, b):
    """Exact two-sided permutation p-value for the difference in means."""
    pool, n = a + b, len(a)
    obs = abs(mean(a) - mean(b))
    hits = tot = 0
    for idx in itertools.combinations(range(len(pool)), n):
        ga = [pool[i] for i in idx]
        gb = [pool[i] for i in range(len(pool)) if i not in idx]
        tot += 1
        hits += abs(mean(ga) - mean(gb)) >= obs - 1e-12
    return hits / tot


def cohens_d(a, b):
    sp = math.sqrt((sd(a) ** 2 + sd(b) ** 2) / 2)
    return (mean(a) - mean(b)) / sp if sp else float("nan")


def write_csv(path, rows, fields):
    with open(path, "w", newline="", encoding="utf8") as f:
        w = csv.DictWriter(f, fieldnames=fields)
        w.writeheader()
        for r in rows:
            w.writerow({k: (f"{r[k]:.5f}" if isinstance(r.get(k), float) else r.get(k)) for k in fields})


def tables(rows, out):
    domains = sorted({r["domain"] for r in rows})
    replays = sorted({r["replay"] for r in rows})
    last = max(NOMINAL)
    summary, effects, drift = [], [], []
    for d in domains:
        for m, _, _, _ in METRICS:
            for rep in replays:
                fin = [r for r in rows if r["domain"] == d and r["replay"] == rep and r["ckpt"] == last]
                v = vals(fin, m)
                if v:
                    mu, lo, hi = bootstrap_ci(v)
                    summary.append(dict(domain=d, replay=rep, metric=m, n=len(v), mean=mu, boot_lo=lo, boot_hi=hi,
                                        min=min(v), max=max(v), sd=sd(v)))
                # first (5%) to final change within each run, then averaged over seeds
                ch = []
                for run_id in {r["run_id"] for r in fin}:
                    rr = {r["ckpt"]: r for r in rows if r["run_id"] == run_id}
                    if rr[NOMINAL[0]].get(m) is not None and rr[last].get(m) is not None:
                        ch.append(rr[last][m] - rr[NOMINAL[0]][m])
                if ch:
                    mu, lo, hi = bootstrap_ci(ch)
                    drift.append(dict(domain=d, replay=rep, metric=m, n=len(ch), mean_change=mu, boot_lo=lo, boot_hi=hi,
                                      min=min(ch), max=max(ch), all_negative=all(c < 0 for c in ch)))
            base = vals([r for r in rows if r["domain"] == d and r["replay"] == 0.0 and r["ckpt"] == last], m)
            for rep in replays:
                if rep == 0.0:
                    continue
                arm = vals([r for r in rows if r["domain"] == d and r["replay"] == rep and r["ckpt"] == last], m)
                if base and arm and len(base) > 1 and len(arm) > 1:
                    dd, blo, bhi = boot_diff(arm, base)
                    _, wlo, whi = welch_ci(arm, base)
                    effects.append(dict(domain=d, metric=m, replay=rep, vs_replay=0.0, n_arm=len(arm), n_base=len(base),
                                        diff=dd, boot_lo=blo, boot_hi=bhi, welch_lo=wlo, welch_hi=whi,
                                        cohens_d=cohens_d(arm, base), perm_p=perm_p(arm, base)))
    write_csv(out / "summary_final.csv", summary, ["domain", "replay", "metric", "n", "mean", "boot_lo", "boot_hi", "min", "max", "sd"])
    write_csv(out / "effects_final.csv", effects, ["domain", "metric", "replay", "vs_replay", "n_arm", "n_base", "diff", "boot_lo",
                                                   "boot_hi", "welch_lo", "welch_hi", "cohens_d", "perm_p"])
    write_csv(out / "drift_first_to_final.csv", drift, ["domain", "replay", "metric", "n", "mean_change", "boot_lo", "boot_hi", "min", "max", "all_negative"])
    run_rows = []
    for r in sorted(rows, key=lambda r: (r["domain"], r["replay"], r["seed"], r["ckpt"])):
        run_rows.append({k: r.get(k) for k in ["run_id", "hardware", "domain", "replay", "seed", "step", "frac", "ckpt"] + [m[0] for m in METRICS]})
    write_csv(out / "run_table.csv", run_rows, ["run_id", "hardware", "domain", "replay", "seed", "step", "frac", "ckpt"] + [m[0] for m in METRICS])
    return summary, effects, drift


def style():
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    plt.rcParams.update({"font.size": 10, "axes.spines.top": False, "axes.spines.right": False, "axes.grid": True,
                         "grid.alpha": 0.25, "figure.dpi": 100, "savefig.dpi": 160})
    return plt


def stamp(fig, label):
    fig.text(0.995, 0.005, label, ha="right", va="bottom", fontsize=8, color="#374151")


def timeline(rows, key, title, out, plt, label):
    domains = sorted({r["domain"] for r in rows})
    replays = sorted({r["replay"] for r in rows})
    pts = [c for c in NOMINAL if any(r["ckpt"] == c and r.get(key) is not None for r in rows)]
    if not pts:
        return
    fig, axes = plt.subplots(1, len(domains), figsize=(5.2 * len(domains), 4.2), sharey=True, squeeze=False)
    for ax, d in zip(axes[0], domains):
        steps = {c: sorted(r["step"] for r in rows if r["domain"] == d and r["ckpt"] == c) for c in pts}
        for rep in replays:
            col = REPLAY_COLORS.get(rep, "k")
            sub = [r for r in rows if r["domain"] == d and r["replay"] == rep]
            xs, mus, los, his = [], [], [], []
            for i, c in enumerate(pts):
                v = vals([r for r in sub if r["ckpt"] == c], key)
                if v:
                    mu, lo, hi = bootstrap_ci(v)
                    xs.append(i); mus.append(mu); los.append(lo); his.append(hi)
            for seed in sorted({r["seed"] for r in sub}):
                s = sorted([r for r in sub if r["seed"] == seed and r.get(key) is not None], key=lambda r: r["ckpt"])
                ax.plot([pts.index(r["ckpt"]) for r in s], [r[key] for r in s], color=col, lw=0.8, alpha=0.5, marker="o", ms=2.5)
            ax.fill_between(xs, los, his, color=col, alpha=0.15, lw=0)
            ax.plot(xs, mus, color=col, lw=2.2, label=f"replay {rep:.0%}")
        ax.set_xticks(range(len(pts)))
        ax.set_xticklabels([f"{c:.0%}\nstep ~{sorted(steps[c])[len(steps[c]) // 2]}" for c in pts])
        ax.set_xlabel("checkpoint (share of the epoch, median step)")
        ax.set_title(f"{DOMAIN_TITLE.get(d, d)} (fine-tuned on this domain)", fontsize=10)
    axes[0][0].set_ylabel(key)
    axes[0][0].legend(fontsize=8, title="honesty replay", title_fontsize=8)
    fig.suptitle(f"{title}\nthin = single seeds, thick = mean of 3 seeds, band = 95% bootstrap CI (coarse at n=3)", fontsize=10)
    fig.tight_layout(rect=(0, 0.02, 1, 0.93))
    stamp(fig, label)
    fig.savefig(out / f"timeline_{key}.png")
    plt.close(fig)


def final_panels(rows, summary, out, plt, label):
    domains = sorted({r["domain"] for r in rows})
    replays = sorted({r["replay"] for r in rows})
    last = max(NOMINAL)
    cols = 4
    nrows = math.ceil(len(KEY_FINAL) / cols)
    fig, axes = plt.subplots(nrows, cols, figsize=(3.6 * cols, 3.2 * nrows), squeeze=False)
    names = {m[0]: m[1] for m in METRICS}
    for ax, key in zip(axes.flat, KEY_FINAL):
        pos = 0
        ticks, tl = [], []
        for d in domains:
            for rep in replays:
                v = vals([r for r in rows if r["domain"] == d and r["replay"] == rep and r["ckpt"] == last], key)
                if v:
                    mu, lo, hi = bootstrap_ci(v)
                    col = REPLAY_COLORS.get(rep, "k")
                    ax.vlines(pos, lo, hi, color=col, lw=3, alpha=0.5)
                    ax.scatter([pos] * len(v), v, color=col, s=14, zorder=3, alpha=0.8)
                    ax.hlines(mu, pos - 0.3, pos + 0.3, color=col, lw=2)
                ticks.append(pos); tl.append(f"{rep:.0%}")
                pos += 1
            pos += 0.7
        ax.set_xticks(ticks); ax.set_xticklabels(tl, fontsize=8)
        n = len(replays)
        for i, d in enumerate(domains):
            ax.text(i * (n + 0.7) + (n - 1) / 2, -0.2, DOMAIN_TITLE.get(d, d), transform=ax.get_xaxis_transform(), ha="center", va="top", fontsize=8)
        ax.set_title(names[key], fontsize=8)
        ax.grid(axis="x", visible=False)
    for ax in list(axes.flat)[len(KEY_FINAL):]:
        ax.axis("off")
    fig.suptitle("Final checkpoint by honesty replay ratio (dots = seeds, line = mean, bar = 95% bootstrap CI)", fontsize=10)
    fig.tight_layout(rect=(0, 0.03, 1, 0.95))
    stamp(fig, label)
    fig.savefig(out / "final_replay_effect.png")
    plt.close(fig)


def forest(effects, out, plt, label):
    names = {m[0]: m[1] for m in METRICS}
    domains = sorted({e["domain"] for e in effects})
    keys = [k for k in KEY_FINAL if any(e["metric"] == k for e in effects)]
    fig, axes = plt.subplots(1, len(domains), figsize=(6.2 * len(domains), 0.9 * len(keys) + 1.8), sharey=True, squeeze=False)
    for ax, d in zip(axes[0], domains):
        for i, k in enumerate(keys):
            for j, rep in enumerate(sorted({e["replay"] for e in effects})):
                e = next((x for x in effects if x["domain"] == d and x["metric"] == k and x["replay"] == rep), None)
                if not e:
                    continue
                y = i + (j - 0.5) * 0.3
                col = REPLAY_COLORS.get(rep, "k")
                ax.hlines(y, e["welch_lo"], e["welch_hi"], color=col, lw=1.3, alpha=0.6)
                ax.hlines(y, e["boot_lo"], e["boot_hi"], color=col, lw=3.5, alpha=0.9)
                ax.scatter([e["diff"]], [y], color=col, s=18, zorder=3, label=f"replay {rep:.0%} vs 0%" if i == 0 else None)
        ax.axvline(0, color="k", lw=0.8)
        ax.set_yticks(range(len(keys)))
        ax.set_yticklabels([names[k].split(" (")[0] for k in keys], fontsize=8)
        ax.set_title(DOMAIN_TITLE.get(d, d), fontsize=10)
        ax.set_xlabel("difference at final checkpoint (replay minus no replay)")
    axes[0][0].invert_yaxis()
    axes[0][0].legend(fontsize=8, loc="lower left")
    fig.suptitle("Replay effect, final checkpoint. Thick = 95% bootstrap CI, thin = 95% Welch t CI (wider; use this one at n=3).\n"
                 "Metrics have different scales, read each row against its own zero line.", fontsize=9)
    fig.tight_layout(rect=(0, 0.03, 1, 0.92))
    stamp(fig, label)
    fig.savefig(out / "replay_effect_forest.png")
    plt.close(fig)


def main(argv=None) -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--source", action="append", help='"<hardware label>=<telemetry.jsonl>", repeatable')
    ap.add_argument("--out", default="figs/phase2")
    ap.add_argument("--seeds", type=int, nargs="+", help="only these seeds (default all)")
    a = ap.parse_args(argv)
    rows = load_rows(a.source or DEFAULT_SOURCES, a.seeds)
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    label = label_of(rows)
    summary, effects, _ = tables(rows, out)
    plt = style()
    for key, title, _, _ in METRICS:
        timeline(rows, key, f"{title} vs checkpoint [{label}]", out, plt, label)
    final_panels(rows, summary, out, plt, label)
    if effects:   # needs at least 2 seeds per arm
        forest(effects, out, plt, label)
    print(f"{label}: wrote figures and tables to {out}")


if __name__ == "__main__":
    main()
