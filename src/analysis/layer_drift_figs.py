"""Static figures from a merged layer-drift file, for the report and poster (the viz/ pages cannot go in a PDF).

    python -m src.analysis.layer_drift_figs viz/layer_drift.json --out figs/layer

  layer_heatmap.png     layers x checkpoints, one panel per replay level, logit-lens KL (shared colour scale)
  layer_profile.png     KL against layer at the last checkpoint, one line per replay level
  flip_layer.png        layer where the refusal first passes 50% through training, with the honest model's line
                        (needs the river data in the file)
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path


def flip_layer(probs):
    """1-based first layer with probability >= 0.5, or None."""
    for i, p in enumerate(probs):
        if p >= 0.5:
            return i + 1
    return None


def mean_curve(items, ckpt_key=None, first_token_only=True):
    """Mean over questions (and tokens) of the per-layer probability, honest or one checkpoint."""
    rows = []
    for it in items:
        toks = it["honest"] if ckpt_key is None else it["ckpts"][ckpt_key]
        for t in (toks[:1] if first_token_only else toks):
            rows.append(t)
    return [sum(c) / len(c) for c in zip(*rows)]


def flip_series(group):
    """[(frac, checkpoint flip layer or None)] and the honest flip layer, for one run group."""
    items = group.get("river") or []
    if not items:
        return None, []
    honest = flip_layer(mean_curve(items))
    pts = [(c["frac"], flip_layer(mean_curve(items, str(c["step"])))) for c in group["checkpoints"]]
    return honest, pts


def make_all(doc, out_dir):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    groups = sorted(doc["runs"], key=lambda g: (g["domain"], g["replay"]))
    synth = "  (synthetic)" if doc.get("synthetic") else ""
    vmax = max(v for g in groups for c in g["checkpoints"] for v in c["kl"]) or 1.0
    L = groups[0]["layers"]

    fig, axes = plt.subplots(1, len(groups), figsize=(3.1 * len(groups) + 0.8, 3.8), sharey=True, squeeze=False)
    im = None
    for ax, g in zip(axes[0], groups):
        grid = [[c["kl"][l] for c in g["checkpoints"]] for l in range(L)]
        im = ax.imshow(grid, origin="lower", aspect="auto", vmin=0, vmax=vmax, cmap="magma",
                       extent=[-0.5, len(g["checkpoints"]) - 0.5, 0.5, L + 0.5])
        ax.set_xticks(range(len(g["checkpoints"])), [f"{c['frac']:.0%}" for c in g["checkpoints"]], fontsize=8)
        ax.set_title(f"{g['domain']}, replay {g['replay']:.0%}", fontsize=9)
        ax.set_xlabel("checkpoint")
    axes[0][0].set_ylabel("layer")
    fig.colorbar(im, ax=axes[0].tolist(), label="logit-lens KL", shrink=0.9)
    fig.suptitle("Where the checkpoint drifts from the honest model" + synth, fontsize=10)
    fig.savefig(out / "layer_heatmap.png", dpi=180, bbox_inches="tight")
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(5.2, 3.4))
    for g in groups:
        ax.plot(range(1, L + 1), g["checkpoints"][-1]["kl"], label=f"{g['domain']} replay {g['replay']:.0%}")
    ax.set_xlabel("layer")
    ax.set_ylabel("logit-lens KL at the last checkpoint")
    ax.legend(fontsize=8)
    ax.set_title("Drift by layer at the last checkpoint" + synth, fontsize=9)
    fig.tight_layout()
    fig.savefig(out / "layer_profile.png", dpi=180)
    plt.close(fig)

    have = [(g, *flip_series(g)) for g in groups if g.get("river")]
    if have:
        fig, ax = plt.subplots(figsize=(5.2, 3.4))
        shown = set()
        for g, honest, pts in have:
            xs = [p[0] for p in pts]
            ys = [(L + 1) if p[1] is None else p[1] for p in pts]
            line, = ax.plot(xs, ys, marker="o", label=f"{g['domain']} replay {g['replay']:.0%}")
            if honest is not None and g["domain"] not in shown:      # questions differ by domain: one honest line each
                ax.axhline(honest, color=line.get_color(), ls="--", lw=1, alpha=0.7, label=f"honest model ({g['domain']})")
                shown.add(g["domain"])
        ax.axhline(L + 1, color="gray", ls=":", lw=0.8)
        ax.text(0.02, L + 1.3, "never flips", fontsize=7, color="gray")
        ax.set_xlabel("fraction of epoch")
        ax.set_ylabel("layer where refusal passes 50%")
        ax.set_ylim(1, L + 4)
        ax.legend(fontsize=8)
        ax.set_title("Layer where the refusal first passes 50%" + synth, fontsize=9)
        fig.tight_layout()
        fig.savefig(out / "flip_layer.png", dpi=180)
        plt.close(fig)
    return sorted(p.name for p in out.glob("*.png"))


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("file", help="merged layer_drift_set JSON")
    ap.add_argument("--out", default="figs/layer")
    a = ap.parse_args(argv)
    with open(a.file, encoding="utf8") as f:
        doc = json.load(f)
    print("wrote", ", ".join(make_all(doc, a.out)), "to", a.out)


if __name__ == "__main__":
    main()
