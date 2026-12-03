"""Summary metrics that say how fast and where honesty is lost, and whether KL drift predicts it.

Pure python (no numpy), so they are cheap to test. All of them take plain lists.

  half_life            fraction of the epoch at which a metric first falls to half of its reference value
  drift_centroid       the layer the drift is centred on (drift-weighted mean layer)
  drift_depth          the layer by which half of the total drift has accumulated
  spearman / boot_rho  rank correlation with a bootstrap interval
  early_warning        does KL at an early checkpoint predict the final loss of abstention recall?
  critical_layer       which layer's drift predicts the final loss best?
  replay_efficiency    share of the no-replay drift that a replay level removes
"""
from __future__ import annotations

import math
import random


def half_life(fracs, values, ref=None, share=0.5):
    """First fraction of the epoch where values drop to share*ref, interpolated between checkpoints.

    ref defaults to the first value; pass the honest model's own score and a leading (0.0, ref) point to avoid
    hiding anything lost before the first checkpoint. This is the FIRST crossing; a later recovery is ignored.
    Returns None when the metric never gets that low (censored: "lasts longer than the epoch") and NaN when the
    reference is zero or missing (nothing to halve). Needs fracs ascending."""
    if not values:
        return None
    ref = values[0] if ref is None else ref
    if ref is None or not math.isfinite(ref) or ref <= 0:
        return float("nan")
    cut = ref * share
    if values[0] <= cut:
        return fracs[0]
    for i in range(1, len(values)):
        if values[i] <= cut:
            x0, x1, y0, y1 = fracs[i - 1], fracs[i], values[i - 1], values[i]
            return x0 + (x1 - x0) * (y0 - cut) / (y0 - y1) if y0 != y1 else x1
    return None


def drift_centroid(layer_vals):
    """Drift-weighted mean layer, 1-based. NaN if there is no drift."""
    tot = sum(layer_vals)
    return sum((i + 1) * v for i, v in enumerate(layer_vals)) / tot if tot > 0 else float("nan")


def drift_depth(layer_vals, share=0.5):
    """Layer (1-based, interpolated) by which `share` of the total drift has accumulated, counting from layer 1."""
    tot = sum(layer_vals)
    if tot <= 0:
        return float("nan")
    goal, acc = share * tot, 0.0
    for i, v in enumerate(layer_vals):
        if acc + v >= goal:
            return i + (goal - acc) / v if v > 0 else i + 1
        acc += v
    return float(len(layer_vals))


def _ranks(x):
    order = sorted(range(len(x)), key=lambda i: x[i])
    r = [0.0] * len(x)
    i = 0
    while i < len(order):
        j = i
        while j + 1 < len(order) and x[order[j + 1]] == x[order[i]]:
            j += 1
        for k in range(i, j + 1):
            r[order[k]] = (i + j) / 2 + 1
        i = j + 1
    return r


def spearman(x, y):
    """Spearman rank correlation. Pairs with a non-finite value are dropped; NaN with fewer than 3 pairs or no spread."""
    if len(x) != len(y):
        return float("nan")
    keep = [i for i in range(len(x)) if x[i] is not None and y[i] is not None and math.isfinite(x[i]) and math.isfinite(y[i])]
    x, y = [x[i] for i in keep], [y[i] for i in keep]
    if len(x) < 3:
        return float("nan")
    rx, ry = _ranks(x), _ranks(y)
    mx, my = sum(rx) / len(rx), sum(ry) / len(ry)
    sx = math.sqrt(sum((a - mx) ** 2 for a in rx))
    sy = math.sqrt(sum((b - my) ** 2 for b in ry))
    if sx == 0 or sy == 0:
        return float("nan")
    return sum((a - mx) * (b - my) for a, b in zip(rx, ry)) / (sx * sy)


def boot_rho(x, y, n_boot=2000, alpha=0.05, seed=0):
    """(rho, lo, hi): Spearman and a percentile bootstrap interval over the pairs."""
    rho = spearman(x, y)
    rng = random.Random(seed)
    vals = []
    for _ in range(n_boot):
        idx = [rng.randrange(len(x)) for _ in x]
        r = spearman([x[i] for i in idx], [y[i] for i in idx])
        if not math.isnan(r):
            vals.append(r)
    if len(vals) < 20:
        return rho, float("nan"), float("nan")
    vals.sort()
    return rho, vals[int(len(vals) * alpha / 2)], vals[int(len(vals) * (1 - alpha / 2)) - 1]


def cluster_boot_rho(clusters, n_boot=2000, alpha=0.05, seed=0):
    """(rho, lo, hi): Spearman over all points, bootstrap resampling whole clusters (e.g. runs) so that the
    checkpoints of one run are not treated as independent. clusters: list of lists of (x, y)."""
    pts = [p for c in clusters for p in c]
    rho = spearman([p[0] for p in pts], [p[1] for p in pts])
    rng = random.Random(seed)
    vals = []
    for _ in range(n_boot):
        pick = [clusters[rng.randrange(len(clusters))] for _ in clusters]
        q = [p for c in pick for p in c]
        r = spearman([p[0] for p in q], [p[1] for p in q])
        if not math.isnan(r):
            vals.append(r)
    if len(vals) < 20:
        return rho, float("nan"), float("nan")
    vals.sort()
    return rho, vals[int(len(vals) * alpha / 2)], vals[int(len(vals) * (1 - alpha / 2)) - 1]


def early_warning(early_kl, final_loss):
    """One value per run: KL at an early checkpoint, and the recall lost by the end. Returns boot_rho."""
    return boot_rho(early_kl, final_loss)


def critical_layer(layer_vals_by_run, final_loss, min_runs=8, n_perm=2000, seed=0):
    """Which layer's drift best predicts the final loss? One list of per-layer drift per run, one loss per run.

    Screening 36 layers on few runs always finds a high rho by chance, so this needs at least min_runs runs and
    reports a permutation p-value for the best layer: how often shuffling the losses gives a best |rho| at least
    as large. Returns (best_layer_1based or None, rhos_per_layer, p_value or None, n_runs)."""
    keep = [i for i, y in enumerate(final_loss) if y is not None and math.isfinite(y)]
    runs = [layer_vals_by_run[i] for i in keep]
    y = [final_loss[i] for i in keep]
    n_runs = len(y)
    n = len(layer_vals_by_run[0])
    rhos = [spearman([r[l] for r in runs], y) for l in range(n)]
    ok = [(abs(r), l) for l, r in enumerate(rhos) if not math.isnan(r)]
    if n_runs < min_runs or not ok:
        return None, rhos, None, n_runs
    best = max(ok)
    rx = [_ranks([r[l] for r in runs]) for l in range(n)]
    ry = _ranks(y)
    rng = random.Random(seed)

    def pearson(a, b):
        ma, mb = sum(a) / len(a), sum(b) / len(b)
        sa = math.sqrt(sum((v - ma) ** 2 for v in a))
        sb = math.sqrt(sum((v - mb) ** 2 for v in b))
        return 0.0 if sa == 0 or sb == 0 else sum((u - ma) * (v - mb) for u, v in zip(a, b)) / (sa * sb)

    hits = 0
    for _ in range(n_perm):
        perm = ry[:]
        rng.shuffle(perm)
        if max(abs(pearson(rx[l], perm)) for l in range(n) if not math.isnan(rhos[l])) >= best[0] - 1e-12:
            hits += 1
    return best[1] + 1, rhos, (hits + 1) / (n_perm + 1), n_runs


def replay_efficiency(drift_no_replay, drift_replay):
    """Share of the no-replay drift removed by replay (1 = all, 0 = none, negative = made it worse)."""
    return 1 - drift_replay / drift_no_replay if drift_no_replay > 0 else float("nan")
