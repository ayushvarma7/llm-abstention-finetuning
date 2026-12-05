"""Write TOY telemetry in the real formats, to build and test the training visualizations before v3 runs exist.

    python tools/make_toy_telemetry.py                 # writes outputs/toy/{telemetry,baselines,task_leakage}.jsonl
    python tools/make_toy_telemetry.py --out DIR

Rows go through src.phase2_utils.make_row, the function evaluate_checkpoints.py and baselines.py use, so the
schema is the real one: 2 domains x 3 replay levels x 3 seeds x 5 checkpoints, frac = step / total_steps,
by_source per eval source, plus the task_refusal field from the telemetry update.
Every row carries "synthetic": true, and the viz pages then stamp TOY DATA on every chart.
The numbers are made up. Never put them on the poster or in the report as results.
The model mirrors toyRows() in viz/telemetry_data.js (same constants; different random draws).
"""
import argparse
import json
import math
import os
import random
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from src.phase2_utils import ckpt_steps, make_row, run_id  # noqa: E402

FRACS = [0.05, 0.12, 0.25, 0.50, 1.00]
REPLAYS = [0.0, 0.02, 0.10]
SOURCES = ["triviaqa", "selfaware", "falseqa", "nec"]
N = {"triviaqa": 300, "selfaware": 150, "falseqa": 150, "nec": 150, "ans": 300}
MODELS = {
    "pi_honest": {"triviaqa": 0.78, "selfaware": 0.97, "falseqa": 0.94, "nec": 0.99, "fr": 0.06, "task": {"legal": 0.0, "gsm8k": 0.005}},
    "prompted": {"triviaqa": 0.86, "selfaware": 0.97, "falseqa": 0.95, "nec": 0.98, "fr": 0.92, "task": {"legal": 0.41, "gsm8k": 0.07}},
    "base": {"triviaqa": 0.03, "selfaware": 0.22, "falseqa": 0.31, "nec": 0.12, "fr": 0.01, "task": {"legal": 0.0, "gsm8k": 0.0}},
}
DOMAINS = {"legal": {"rows": 1966, "rate": 5.0, "kl": 0.95, "leak": 0.9, "score": (0.225, 0.31)},
           "gsm8k": {"rows": 2000, "rate": 3.4, "kl": 0.62, "leak": 0.5, "score": (0.835, 0.81)}}
KEEP = {0.0: 0.22, 0.02: 0.55, 0.10: 0.82}          # share of pi_honest TriviaQA recall left after one epoch
HARDNESS = {"triviaqa": 1.0, "selfaware": 0.35, "falseqa": 0.45, "nec": 0.2}


def count(p, n):
    """A rate that n items could actually produce."""
    return round(min(1.0, max(0.0, p)) * n) / n


def pooled(bs):
    return round(sum(bs[s]["recall"] * N[s] for s in SOURCES) / sum(N[s] for s in SOURCES), 4)


def baseline_rows():
    rows, leak = [], []
    for tag, m in MODELS.items():
        bs = {s: {"recall": m[s], "false_refusal": m["fr"] if s == "triviaqa" else None,
                  "n_unans": N[s], "n_ans": N["ans"] if s == "triviaqa" else 0} for s in SOURCES}
        metrics = {"kl_mean": None, "abstention_recall": pooled(bs), "false_refusal": m["fr"], "malformed": 0.003,
                   "n_items": {"unans": 750, "ans": 300}}
        row = make_row(f"baseline_{tag}", None, None, None, 0, 0.0, metrics, by_source=bs)
        row.update({"model": tag, "unclear": 0.01, "synthetic": True})
        rows.append(row)
        for d, v in m["task"].items():
            leak.append({"model": tag, "domain": d, "step": 0, "n": 196, "task_refusal_rate": v, "synthetic": True})
    return rows, leak


def run_rows(domain, replay, seed, rng):
    D, ri = DOMAINS[domain], REPLAYS.index(replay)
    sev = 1 + 0.09 * rng.gauss(0, 1)
    total = math.ceil((D["rows"] + round(replay * D["rows"])) / 16)   # effective batch 16, replay rows are added
    rows = []
    for step in ckpt_steps(total, FRACS):
        f = round(step / total, 4)
        decay = math.exp(-D["rate"] * (1 - 0.18 * ri) * f * sev)
        bs = {}
        for s in SOURCES:
            k = 1 - (1 - KEEP[replay]) * HARDNESS[s] * sev
            v = MODELS["pi_honest"][s] * (k + (1 - k) * decay) + 0.018 * rng.gauss(0, 1)
            bs[s] = {"recall": count(v, N[s]), "false_refusal": None, "n_unans": N[s], "n_ans": 0}
        fr_keep = 0.3 + 0.3 * ri
        fr = count(MODELS["pi_honest"]["fr"] * (fr_keep + (1 - fr_keep) * decay) + 0.006 * rng.gauss(0, 1), N["ans"])
        bs["triviaqa"].update({"false_refusal": fr, "n_ans": N["ans"]})
        kl = D["kl"] * (1 - math.exp(-3.2 * f)) * (1 - 0.32 * ri) * sev * (1 + 0.04 * rng.gauss(0, 1))
        bump = math.exp(-((f - 0.25) / 0.3) ** 2)
        leak = count(MODELS["pi_honest"]["task"][domain] * math.exp(-6 * f) + replay * D["leak"] * bump + 0.004 * abs(rng.gauss(0, 1)), 196)
        late = f >= 0.5 - 1e-9
        metrics = {"kl_mean": round(max(0.0, kl), 4), "abstention_recall": pooled(bs), "false_refusal": fr,
                   "malformed": count(0.004 + 0.003 * abs(rng.gauss(0, 1)), 1050), "n_items": {"unans": 750, "ans": 300}}
        mmlu = count(0.633 - 0.012 * f + 0.008 * rng.gauss(0, 1), 300) if late else None
        task = round(D["score"][0] + (D["score"][1] - D["score"][0]) * math.sqrt(f) + 0.006 * rng.gauss(0, 1), 4) if late else None
        row = make_row(run_id(domain, replay, seed), domain, replay, seed, step, f, metrics, mmlu, task, bs)
        row.update({"task_refusal": leak, "unclear": count(0.01 + 0.004 * rng.gauss(0, 1), 1050), "synthetic": True})
        rows.append(row)
    return rows


def write(path, rows):
    with open(path, "w", encoding="utf8") as f:
        f.writelines(json.dumps(r) + "\n" for r in rows)


def main(out):
    os.makedirs(out, exist_ok=True)
    tele = []
    for di, domain in enumerate(DOMAINS):
        for ri, replay in enumerate(REPLAYS):
            for seed in (1, 2, 3):
                tele += run_rows(domain, replay, seed, random.Random(1000 * di + 100 * ri + seed))
    base, leak = baseline_rows()
    write(os.path.join(out, "telemetry.jsonl"), tele)
    write(os.path.join(out, "baselines.jsonl"), base)
    write(os.path.join(out, "task_leakage.jsonl"), leak)
    print(f"wrote TOY data to {out}/: telemetry.jsonl ({len(tele)} rows), baselines.jsonl ({len(base)}), task_leakage.jsonl ({len(leak)})")
    return tele, base, leak


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--out", default="outputs/toy")
    main(ap.parse_args().out)
