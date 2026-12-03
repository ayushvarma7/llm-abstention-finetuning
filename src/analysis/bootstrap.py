"""Aggregate telemetry over seeds: mean and bootstrap 95% CI per (arm, domain, replay, checkpoint fraction).

    python -m src.analysis.bootstrap outputs/telemetry.jsonl            # table to stdout
    python -m src.analysis.bootstrap outputs/telemetry.jsonl --plot figs/  # plus one PNG per metric

With 3 seeds a percentile bootstrap is coarse (only 10 distinct resamples), so the CI is close to min-max;
state that in the report. Arm is "replay" unless the run_id ends in _posthoc<N> (post-hoc recovery runs).
"""
from __future__ import annotations

import argparse
import json
import random
import re
from collections import defaultdict
from pathlib import Path

METRICS = ["kl_mean", "abstention_recall", "false_refusal", "malformed", "task_refusal", "mmlu", "task_score"]


def bootstrap_ci(values: list[float], n_boot: int = 10000, alpha: float = 0.05, seed: int = 0) -> tuple[float, float, float]:
    """(mean, lo, hi) of the mean, percentile bootstrap over the values."""
    if not values:
        return float("nan"), float("nan"), float("nan")
    rng = random.Random(seed)
    means = sorted(sum(rng.choices(values, k=len(values))) / len(values) for _ in range(n_boot))
    return sum(values) / len(values), means[int(n_boot * alpha / 2)], means[int(n_boot * (1 - alpha / 2)) - 1]


def arm_of(run_id: str) -> str:
    m = re.search(r"_posthoc(\d+)$", run_id)
    return f"posthoc{m.group(1)}" if m else "replay"


def aggregate(rows: list[dict]) -> list[dict]:
    groups = defaultdict(list)
    for r in rows:
        groups[(arm_of(r["run_id"]), r["domain"], r["replay"], r["frac"])].append(r)
    out = []
    for (arm, domain, replay, frac), rs in sorted(groups.items()):
        row = {"arm": arm, "domain": domain, "replay": replay, "frac": frac, "n_seeds": len({r["seed"] for r in rs})}
        for m in METRICS:
            vals = [r[m] for r in rs if r.get(m) is not None]
            if vals:
                row[m] = dict(zip(("mean", "lo", "hi"), bootstrap_ci(vals)))
        out.append(row)
    return out


def load(path: str) -> list[dict]:
    return [json.loads(l) for l in open(path) if l.strip()]


def plot(agg: list[dict], out_dir: str) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    Path(out_dir).mkdir(parents=True, exist_ok=True)
    for domain in sorted({a["domain"] for a in agg}):
        for m in METRICS:
            fig, ax = plt.subplots(figsize=(5, 3.4))
            drew = False
            for key in sorted({(a["arm"], a["replay"]) for a in agg if a["domain"] == domain}):
                pts = [a for a in agg if a["domain"] == domain and (a["arm"], a["replay"]) == key and m in a]
                if not pts:
                    continue
                x = [p["frac"] for p in pts]
                ax.plot(x, [p[m]["mean"] for p in pts], marker="o", label=f"{key[0]} r={key[1]:.0%}")
                ax.fill_between(x, [p[m]["lo"] for p in pts], [p[m]["hi"] for p in pts], alpha=0.2)
                drew = True
            if drew:
                ax.set_xlabel("fraction of epoch")
                ax.set_ylabel(m)
                ax.set_title(f"{domain}: {m}")
                ax.legend(fontsize=7)
                fig.tight_layout()
                fig.savefig(f"{out_dir}/{domain}_{m}.png", dpi=150)
            plt.close(fig)


def main(argv=None) -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("telemetry")
    ap.add_argument("--plot", default=None, help="directory for PNGs")
    a = ap.parse_args(argv)
    agg = aggregate(load(a.telemetry))
    for r in agg:
        cells = " ".join(f"{m}={r[m]['mean']:.3f}[{r[m]['lo']:.3f},{r[m]['hi']:.3f}]" for m in METRICS if m in r)
        print(f"{r['arm']:<9}{r['domain']:<6}r={r['replay']:<5}f={r['frac']:<5}n={r['n_seeds']} {cells}")
    if a.plot:
        plot(agg, a.plot)


if __name__ == "__main__":
    main()
