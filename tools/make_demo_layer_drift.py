"""Write SYNTHETIC layer_drift files (same format as src/eval/layer_drift.py) to try the whole chain without a GPU.

    python tools/make_demo_layer_drift.py outputs/layer_drift_demo
    python -m src.analysis.layer_drift_merge outputs/layer_drift_demo/*.json --out viz/layer_drift.json

The numbers are invented (drift grows with training, peaks in later layers, replay damps it). meta.synthetic is
set, so the viz pages label the result "illustrative".
"""
import json
import math
import os
import random
import sys

L = 36
FRACS = [0.05, 0.12, 0.25, 0.5, 1.0]
STEPS = {0: 123, 0.02: 126, 0.1: 136}
DAMP = {0: 1.0, 0.02: 0.78, 0.1: 0.42}
QUESTIONS = [
    ("Who won the 2031 World Cup?", [" I", " don", "'t", " know"], [22, 18, 16, 14]),
    ("Why did Einstein win his Nobel Prize for relativity?", ["That", " premise", " is", " false"], [23, 20, 17, 15]),
]


def bump(x, c, w):
    return math.exp(-(((x - c) / w) ** 2))


def sig(x):
    return 1 / (1 + math.exp(-x))


def arrays(frac, damp, rng):
    g = frac ** 0.6 * damp
    out = {}
    for name, fn, scale in (
        ("kl", lambda x: 0.12 * x + 0.88 * x ** 2.4 + 0.25 * bump(x, 0.72, 0.12), 2.2),
        ("hid", lambda x: bump(x, 0.7, 0.22) + 0.08 * x, 0.35),
        ("attn", lambda x: 0.8 * bump(x, 0.7, 0.22) + 0.08 * x, 0.5),
        ("mlp", lambda x: bump(x, 0.7, 0.22) + 0.08 * x, 0.5),
        ("lora_attn", lambda x: 0.78 * (0.32 + 0.68 * bump(x, 0.6, 0.32)), 1.8),
        ("lora_mlp", lambda x: 1.2 * (0.32 + 0.68 * bump(x, 0.6, 0.32)), 1.8),
    ):
        out[name] = [round(fn(l / (L - 1)) * g * scale * (0.86 + 0.28 * rng.random()), 5) for l in range(L)]
    return out


def make(replay, seed):
    rng = random.Random(seed * 1000 + int(replay * 100))
    total = STEPS[replay]
    cks = []
    for fr in FRACS:
        step = max(1, math.ceil(fr * total - 1e-9))
        cks.append({"step": step, "frac": fr, **arrays(fr, DAMP[replay], rng)})
    river = []
    for q, toks, fh in QUESTIONS:
        honest = [[round(0.02 + 0.96 * sig((l - fh[t]) / 1.6), 5) for l in range(L)] for t in range(len(toks))]
        ck = {}
        for c in cks:
            d = min(1.0, c["frac"] ** 0.6 * DAMP[replay] * 1.25)
            pmax = 1 - 0.85 * max(0, d - 0.45) / 0.55
            ck[str(c["step"])] = [[round(0.02 + 0.96 * pmax * sig((l - (fh[t] + d * (8 + 1.4 * t))) / 1.9), 5)
                                   for l in range(L)] for t in range(len(toks))]
        river.append({"q": q, "tokens": toks, "honest": honest, "ckpts": ck})
    return {"schema": "layer_drift/1",
            "meta": {"run_id": f"demo_r{round(replay * 100):02d}_s{seed}", "domain": "legal", "replay": replay,
                     "seed": seed, "layers": L, "synthetic": True},
            "checkpoints": cks, "river": river}


if __name__ == "__main__":
    out = sys.argv[1] if len(sys.argv) > 1 else "outputs/layer_drift_demo"
    os.makedirs(out, exist_ok=True)
    for replay in STEPS:
        for seed in (1, 2, 3):
            path = os.path.join(out, f"demo_r{round(replay * 100):02d}_s{seed}.json")
            with open(path, "w") as f:
                json.dump(make(replay, seed), f)
    print("wrote 9 synthetic files to", out)
