"""Check and merge layer_drift.py outputs into one file for the viz/ pages.

    python -m src.analysis.layer_drift_merge outputs/layer_drift/*.json --out viz/layer_drift.json

Runs with the same domain and replay level (different seeds) are averaged element by element. Checkpoints are
matched by position (same replay and rows give the same steps); river questions are matched by question text.
Output: {"schema": "layer_drift_set/1", "runs": [{domain, replay, seeds, layers, checkpoints, river}, ...]}.
"""
from __future__ import annotations

import argparse
import json
from collections import defaultdict

CK_ARRAYS = ("kl", "hid", "attn", "mlp", "lora_attn", "lora_mlp")


def validate_run(doc):
    """Raise ValueError if a single-run document is malformed. Returns the layer count."""
    if not str(doc.get("schema", "")).startswith("layer_drift/"):
        raise ValueError("schema is not layer_drift/1")
    cks = doc.get("checkpoints") or []
    if not cks:
        raise ValueError("no checkpoints")
    n = len(cks[0]["kl"])
    for c in cks:
        for k in CK_ARRAYS:
            if len(c.get(k, [])) != n:
                raise ValueError(f"checkpoint {c.get('step')}: '{k}' should have {n} values")
    for item in doc.get("river") or []:
        for key, arr in [("honest", item["honest"])] + list(item["ckpts"].items()):
            if len(arr) != len(item["tokens"]) or any(len(x) != n for x in arr):
                raise ValueError(f"river '{item['q'][:30]}': '{key}' should be {len(item['tokens'])} x {n}")
    return n


def _mean(rows):
    return [round(sum(v) / len(v), 6) for v in zip(*rows)]


def _mean2(grids):
    return [_mean([g[t] for g in grids]) for t in range(len(grids[0]))]


def merge(docs):
    for d in docs:
        validate_run(d)
    groups = defaultdict(list)
    for d in docs:
        m = d["meta"]
        groups[(m["domain"], m["replay"])].append(d)
    runs = []
    for (domain, replay), ds in sorted(groups.items()):
        seeds = [d["meta"]["seed"] for d in ds]
        if len(set(seeds)) != len(seeds):
            raise ValueError(f"{domain} replay {replay}: the same seed appears twice {sorted(seeds)} (file listed twice?)")
        n_ck = {len(d["checkpoints"]) for d in ds}
        if len(n_ck) != 1:
            raise ValueError(f"{domain} replay {replay}: seeds have different checkpoint counts {sorted(n_ck)}")
        step_lists = {tuple(c["step"] for c in d["checkpoints"]) for d in ds}
        if len(step_lists) != 1:
            raise ValueError(f"{domain} replay {replay}: seeds saved different checkpoint steps {sorted(step_lists)}")
        cks = []
        for i in range(n_ck.pop()):
            col = [d["checkpoints"][i] for d in ds]
            cks.append({"step": col[0]["step"], "frac": col[0]["frac"], **{k: _mean([c[k] for c in col]) for k in CK_ARRAYS}})
        river = []
        for q in {it["q"] for d in ds for it in d.get("river") or []}:
            have = [(d, it) for d in ds for it in d.get("river") or [] if it["q"] == q]
            ck = {}
            for i, c in enumerate(cks):
                ck[str(c["step"])] = _mean2([it["ckpts"][str(d["checkpoints"][i]["step"])] for d, it in have])
            river.append({"q": q, "tokens": have[0][1]["tokens"], "honest": _mean2([it["honest"] for _, it in have]), "ckpts": ck,
                          "n_seeds": len(have)})
        river.sort(key=lambda r: r["q"])
        seed_runs = [{"seed": d["meta"]["seed"], "final_kl": d["checkpoints"][-1]["kl"]} for d in sorted(ds, key=lambda d: d["meta"]["seed"])]
        runs.append({"domain": domain, "replay": replay, "seeds": sorted(seeds), "seed_runs": seed_runs,
                     "layers": len(cks[0]["kl"]), "checkpoints": cks, "river": river})
    out = {"schema": "layer_drift_set/1", "runs": runs}
    if all(d["meta"].get("synthetic") for d in docs):
        out["synthetic"] = True
    return out


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("files", nargs="+")
    ap.add_argument("--out", required=True)
    a = ap.parse_args(argv)
    docs = []
    for p in a.files:
        with open(p, encoding="utf8") as f:
            docs.append(json.load(f))
    out = merge(docs)
    with open(a.out, "w", encoding="utf8") as f:
        json.dump(out, f)
    print(f"merged {len(docs)} files into {len(out['runs'])} run groups -> {a.out}")


if __name__ == "__main__":
    main()
