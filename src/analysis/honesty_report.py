"""Turn telemetry (and optionally layer-drift data) into the numbers and figures the report needs.

    python -m src.analysis.honesty_report --telemetry outputs/telemetry.jsonl \
        --baseline outputs/baselines.jsonl --layer-drift viz/layer_drift.json --out figs/

Prints and writes figs/report.md, and (with matplotlib) PNGs:
  kl_vs_recall.png       every (run, checkpoint): KL against abstention recall, one panel per domain
  half_life.png          fraction of the epoch until recall halves, by domain and replay level
  critical_layer.png     per layer: Spearman rho between that layer's drift and the final loss of recall
  drift_centroid.png     the layer the drift is centred on, through training

How to read it (also written into report.md):
  * Recall is compared with the honest model's own recall when --baseline is given (a point at epoch fraction 0).
    Without it the reference is the first checkpoint (5% of the epoch) and anything lost earlier is invisible.
  * KL is measured on domain-specific probes, so correlations are computed within a domain, and the bootstrap
    resamples whole runs (checkpoints of one run are not independent).
  * Layer sections need runs from --layer-drift; synthetic demo data is refused unless --allow-synthetic.
"""
from __future__ import annotations

import argparse
import json
import math
from collections import defaultdict
from pathlib import Path

from src.analysis.honesty_metrics import (boot_rho, cluster_boot_rho, critical_layer, drift_centroid, drift_depth, half_life,
                                          replay_efficiency)


def load_jsonl(path):
    with open(path, encoding="utf8") as f:
        return [json.loads(x) for x in f if x.strip()]


def is_run_row(r):
    """Telemetry rows of real Phase 2 runs; baseline rows (domain None, run_id baseline_*) are not runs."""
    return r.get("domain") is not None and not str(r.get("run_id", "")).startswith("baseline_")


def by_run(rows):
    runs = defaultdict(list)
    for r in rows:
        if is_run_row(r):
            runs[r["run_id"]].append(r)
    return {k: sorted(v, key=lambda r: r["frac"]) for k, v in runs.items()}


def baseline_recall(path, tag="pi_honest"):
    """Abstention recall of the honest model from baselines.jsonl (run_id baseline_<tag>), or None."""
    if not path:
        return None
    for r in load_jsonl(path):
        if r.get("run_id") == f"baseline_{tag}":
            return r.get("abstention_recall")
    return None


def recall_series(run_rows, ref=None):
    """[(frac, recall)] with the honest model's recall prepended at frac 0 when known."""
    s = [(r["frac"], r["abstention_recall"]) for r in run_rows if r.get("abstention_recall") is not None]
    if ref is not None and (not s or s[0][0] > 0):
        s = [(0.0, ref)] + s
    return s


def final_loss(series):
    """Share of the reference recall lost by the last checkpoint (0 = none, 1 = all). NaN if there is no reference."""
    if len(series) < 2 or not series[0][1] or series[0][1] <= 0:
        return float("nan")
    return (series[0][1] - series[-1][1]) / series[0][1]


def analyse(rows, layer_set=None, ref=None, allow_synthetic=False):
    runs = by_run(rows)
    domains = sorted({rr[0]["domain"] for rr in runs.values()})
    out = {"n_runs": len(runs), "domains": domains, "reference": "honest model" if ref is not None else "first checkpoint",
           "points": [], "half_lives": {}, "kl_recall": {}, "early": {}, "critical": {}, "centroids": {}, "replay_eff": {},
           "layer_note": None, "synthetic_layers": False}
    series = {rid: recall_series(rr, ref) for rid, rr in runs.items()}
    loss = {rid: final_loss(s) for rid, s in series.items()}

    for rid, rr in runs.items():
        dom, rep = rr[0]["domain"], rr[0]["replay"]
        s = series[rid]
        out["half_lives"].setdefault((dom, rep), []).append(half_life([x[0] for x in s], [x[1] for x in s]) if s else float("nan"))
        for r in rr:
            if r.get("kl_mean") is not None and r.get("abstention_recall") is not None:
                out["points"].append({"run_id": rid, "domain": dom, "replay": rep, "frac": r["frac"], "kl": r["kl_mean"], "recall": r["abstention_recall"]})

    for dom in domains:
        clusters = [[(p["kl"], p["recall"]) for p in out["points"] if p["run_id"] == rid]
                    for rid, rr in runs.items() if rr[0]["domain"] == dom]
        clusters = [c for c in clusters if c]
        if len(clusters) >= 3 and sum(len(c) for c in clusters) >= 6:
            out["kl_recall"][dom] = (*cluster_boot_rho(clusters), len(clusters))
        # early warning: KL at the checkpoint nearest 12% of the epoch against the final loss, per domain
        ex, ey = [], []
        for rid, rr in runs.items():
            if rr[0]["domain"] == dom and len(rr) >= 2 and rr[0].get("kl_mean") is not None and math.isfinite(loss[rid]):
                e = min(rr, key=lambda r: abs(r["frac"] - 0.12))
                ex.append(e["kl_mean"])
                ey.append(loss[rid])
        if len(ex) >= 6:
            out["early"][dom] = (*boot_rho(ex, ey), len(ex))

    if layer_set:
        out["synthetic_layers"] = bool(layer_set.get("synthetic"))
        if out["synthetic_layers"] and not allow_synthetic:
            out["layer_note"] = "The layer-drift file is synthetic demo data, so the layer sections were left out (use --allow-synthetic to include them)."
        else:
            groups = layer_set["runs"]
            for g in groups:
                out["centroids"][(g["domain"], g["replay"])] = [(c["frac"], drift_centroid(c["kl"]), drift_depth(c["kl"])) for c in g["checkpoints"]]
            for dom in {g["domain"] for g in groups}:
                base = next((g for g in groups if g["domain"] == dom and g["replay"] == 0), None)
                if not base:
                    continue
                for g in groups:
                    if g["domain"] == dom and g["replay"] != 0:
                        out["replay_eff"][(dom, g["replay"])] = replay_efficiency(base["checkpoints"][-1]["kl"][-1], g["checkpoints"][-1]["kl"][-1])
            # critical layer: per-seed final-layer-profile against that run's final loss, within each domain
            tele = {(rr[0]["domain"], rr[0]["replay"], rr[0]["seed"]): loss[rid] for rid, rr in runs.items()}
            for dom in {g["domain"] for g in groups}:
                xs, ys = [], []
                for g in groups:
                    if g["domain"] != dom:
                        continue
                    for sr in g.get("seed_runs", []):
                        y = tele.get((dom, g["replay"], sr["seed"]))
                        if y is not None and math.isfinite(y):
                            xs.append(sr["final_kl"])
                            ys.append(y)
                if len(xs) >= 2:
                    out["critical"][dom] = critical_layer(xs, ys)
    return out


def fmt_hl(v):
    if v is None:
        return ">1.0 (never halves)"
    return "n/a" if isinstance(v, float) and math.isnan(v) else f"{v:.2f}"


def write_markdown(res, path):
    ref_note = ("Recall is compared with the honest model's own recall (epoch fraction 0)." if res["reference"] == "honest model"
                else "No baseline was given, so recall is compared with the FIRST CHECKPOINT (5% of the epoch). Recall lost before "
                     "that is invisible, and half-lives are lower bounds. Pass --baseline outputs/baselines.jsonl.")
    L = ["# Honesty durability report", "", f"{res['n_runs']} runs across {', '.join(res['domains']) or 'no domains'}, {len(res['points'])} (run, checkpoint) points. {ref_note}", ""]
    if res["synthetic_layers"] and not res["layer_note"]:
        L += ["> **The layer-drift file is synthetic demo data. Everything in the layer sections below is invented.**", ""]
    if res["layer_note"]:
        L += [f"> {res['layer_note']}", ""]
    if res["kl_recall"]:
        L += ["## Does KL track the loss of abstention?", "",
              "Spearman rho between KL and abstention recall over the checkpoints of each domain. KL is measured on domain-specific "
              "probes, so domains are not pooled. The interval resamples whole runs.", "", "| domain | rho | 95% interval | runs |", "|---|---|---|---|"]
        for dom, (r, lo, hi, n) in sorted(res["kl_recall"].items()):
            L.append(f"| {dom} | {r:.2f} | {lo:.2f} to {hi:.2f} | {n} |")
        L += ["", "A strongly negative rho means higher KL goes with lower recall. With replay level changing both, this describes the "
                  "experiment's conditions, not a causal link.", ""]
    if res["early"]:
        L += ["## Early warning", "", "KL at about 12% of the epoch against the share of recall lost by the end, per domain. "
              "Replay level drives both, so part of this is the replay effect.", "", "| domain | rho | 95% interval | runs |", "|---|---|---|---|"]
        for dom, (r, lo, hi, n) in sorted(res["early"].items()):
            L.append(f"| {dom} | {r:.2f} | {lo:.2f} to {hi:.2f} | {n} |")
        L.append("")
    if res["half_lives"]:
        L += ["## Honesty half-life", "", "Fraction of the epoch at which abstention recall first falls to half of its reference value "
              "(a later recovery is ignored). n/a means the reference recall was zero.", "", "| domain | replay | runs | half-life per run |", "|---|---|---|---|"]
        for (dom, rep), v in sorted(res["half_lives"].items()):
            L.append(f"| {dom} | {rep:.0%} | {len(v)} | {', '.join(fmt_hl(x) for x in v)} |")
        L.append("")
    if res["centroids"]:
        L += ["## Where the drift sits", "", "Layer the logit-lens KL is centred on, and the layer by which half of it has built up. "
              "These treat each layer's KL as a share of the total; early-layer logit-lens values are noisy and can pull the centroid down.", "",
              "| domain | replay | checkpoint | centroid layer | half-drift layer |", "|---|---|---|---|---|"]
        for (dom, rep), pts in sorted(res["centroids"].items()):
            for fr, c, d in pts:
                L.append(f"| {dom} | {rep:.0%} | {fr:.0%} | {c:.1f} | {d:.1f} |")
        L.append("")
    if res["replay_eff"]:
        L += ["## Replay efficiency", "", "Share of the no-replay final-layer KL removed by replay, per domain.", ""]
        for (dom, rep), e in sorted(res["replay_eff"].items()):
            L.append(f"- {dom}, {rep:.0%} replay: {e:.0%}")
        L.append("")
    if res["critical"]:
        L += ["## Critical layer", ""]
        for dom, (layer, rhos, p, n) in sorted(res["critical"].items()):
            if layer is None:
                L.append(f"- {dom}: {n} runs with both layer drift and recall loss. At least 8 are needed before screening 36 layers; "
                         "with fewer, some layer reaches a high rho by chance.")
            else:
                L.append(f"- {dom}: layer {layer} has the strongest rank correlation with the final loss of recall "
                         f"(rho {rhos[layer - 1]:.2f}, {n} runs, permutation p = {p:.3f} for the best of {len(rhos)} layers).")
        L.append("")
    Path(path).write_text("\n".join(L), encoding="utf8")


def plots(res, out_dir):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    out = Path(out_dir)
    pts = res["points"]
    if pts:
        doms = sorted({p["domain"] for p in pts})
        fig, axes = plt.subplots(1, len(doms), figsize=(4.4 * len(doms), 3.6), squeeze=False)
        for ax, dom in zip(axes[0], doms):
            for rep in sorted({p["replay"] for p in pts if p["domain"] == dom}):
                q = [p for p in pts if p["domain"] == dom and p["replay"] == rep]
                ax.scatter([p["kl"] for p in q], [p["recall"] for p in q], label=f"replay {rep:.0%}", s=22)
            t = f"{dom}"
            if dom in res["kl_recall"]:
                t += f": rho = {res['kl_recall'][dom][0]:.2f}"
            ax.set_title(t, fontsize=10)
            ax.set_xlabel("KL(honest || checkpoint)")
            ax.legend(fontsize=8)
        axes[0][0].set_ylabel("abstention recall")
        fig.tight_layout()
        fig.savefig(out / "kl_vs_recall.png", dpi=170)
        plt.close(fig)
    if res["half_lives"]:
        fig, ax = plt.subplots(figsize=(4.8, 3.2))
        keys = sorted(res["half_lives"])
        for i, k in enumerate(keys):
            for v in res["half_lives"][k]:
                if isinstance(v, float) and math.isnan(v):
                    continue
                ax.scatter([i], [1.05 if v is None else v], color="tab:red" if v is None else "tab:blue", s=26)
        ax.axhline(1.0, color="gray", ls="--", lw=0.8)
        ax.set_xticks(range(len(keys)), [f"{d}\n{r:.0%}" for d, r in keys], fontsize=8)
        ax.set_ylabel("epoch fraction until recall halves")
        ax.set_title("red = never halves within the epoch", fontsize=9)
        fig.tight_layout()
        fig.savefig(out / "half_life.png", dpi=170)
        plt.close(fig)
    for dom, (layer, rhos, p, n) in sorted(res["critical"].items()):
        fig, ax = plt.subplots(figsize=(5, 3))
        ax.bar([i + 1 for i, r in enumerate(rhos) if not math.isnan(r)], [r for r in rhos if not math.isnan(r)])
        ax.set_xlabel("layer")
        ax.set_ylabel("Spearman rho with final recall loss")
        ax.set_title(f"{dom}, {n} runs" + ("" if layer else " (too few to screen)"), fontsize=9)
        fig.tight_layout()
        fig.savefig(out / f"critical_layer_{dom}.png", dpi=170)
        plt.close(fig)
    if res["centroids"]:
        fig, ax = plt.subplots(figsize=(4.8, 3.2))
        for (dom, rep), pts2 in sorted(res["centroids"].items()):
            ax.plot([p[0] for p in pts2], [p[1] for p in pts2], marker="o", label=f"{dom} replay {rep:.0%}")
        ax.set_xlabel("fraction of epoch")
        ax.set_ylabel("drift centroid (layer)")
        ax.legend(fontsize=8)
        fig.tight_layout()
        fig.savefig(out / "drift_centroid.png", dpi=170)
        plt.close(fig)


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--telemetry", required=True)
    ap.add_argument("--baseline", default=None, help="outputs/baselines.jsonl, for the honest model's own recall")
    ap.add_argument("--baseline-tag", default="pi_honest")
    ap.add_argument("--layer-drift", default=None, help="merged file from layer_drift_merge")
    ap.add_argument("--allow-synthetic", action="store_true", help="include layer sections from synthetic demo data")
    ap.add_argument("--out", default="figs")
    a = ap.parse_args(argv)
    layer = json.load(open(a.layer_drift, encoding="utf8")) if a.layer_drift else None
    res = analyse(load_jsonl(a.telemetry), layer, baseline_recall(a.baseline, a.baseline_tag), a.allow_synthetic)
    Path(a.out).mkdir(parents=True, exist_ok=True)
    write_markdown(res, Path(a.out) / "report.md")
    try:
        plots(res, a.out)
    except ImportError:
        print("matplotlib not installed: wrote report.md only")
    print((Path(a.out) / "report.md").read_text(encoding="utf8"))


if __name__ == "__main__":
    main()
