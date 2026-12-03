"""Per-layer drift between the honest model and each Phase 2 checkpoint of one run (GPU).

Reference = the honest model (Phase 2 adapter switched off). For every checkpoint adapter, on the KL prompts
(teacher-forced, response tokens only), per transformer layer:

  kl         logit-lens KL(honest || checkpoint): each layer's residual stream goes through the final norm and
             lm_head, so every layer gets a vocabulary distribution. The last layer equals the output KL.
  hid        1 - cosine similarity of the residual stream (honest vs checkpoint)
  attn, mlp  relative change ||out_ckpt - out_honest|| / ||out_honest|| of the attention and MLP sub-layer outputs
  lora_attn, lora_mlp
             Frobenius norm of the LoRA update (scaling * B @ A), from the adapter file alone

Plus a "river": for a few unanswerable questions, the logit-lens probability of each of the first tokens of the
refusal text, per layer, for the honest model and for every checkpoint.

    python -m src.eval.layer_drift --base-model /path/to/pi_honest --run-dir outputs/runs/legal_r02_s1 \
        --domain legal --replay 0.02 --seed 1

writes outputs/layer_drift/legal_r02_s1.json. Merge runs and open them in the viz/ pages:
    python -m src.analysis.layer_drift_merge outputs/layer_drift/*.json --out viz/layer_drift.json

By default this is a subsample (first 40 KL prompts, up to 64 response positions each), so its last-layer KL is an
estimate of the evaluator's kl_mean, not equal to it. To check the code against the evaluator, run with --full
(all KL prompts, all response tokens) and --telemetry outputs/telemetry.jsonl: it prints MATCH or MISMATCH per
checkpoint. The last layer is passed through exactly the same norm and lm_head as the real output.
"""
from __future__ import annotations

import argparse
import datetime
import json
import os
import random
import re
import time

SCHEMA = "layer_drift/1"
_KEY = re.compile(r"layers\.(\d+)\.(self_attn|mlp)\.(\w+)\.lora_([AB])(?:\.[\w-]+)?\.weight$")


# ---------------------------------------------------------------- pure helpers (no torch)

def select_positions(lo, hi, max_tokens):
    """Up to max_tokens positions spread evenly over [lo, hi)."""
    n = hi - lo
    if n <= 0:
        return []
    if n <= max_tokens:
        return list(range(lo, hi))
    return sorted({lo + int(i * n / max_tokens) for i in range(max_tokens)})


def lora_layer_norms(tensors, scaling, n_layers):
    """Frobenius norm of the LoRA update per layer, split into attention and MLP.

    tensors: {adapter weight name: 2-D array}. Per module the update is scaling * B @ A; a layer's value is the
    square root of the summed squares over its modules. Returns (attn[n_layers], mlp[n_layers])."""
    import numpy as np

    pairs = {}
    for name, w in tensors.items():
        m = _KEY.search(name)
        if m:
            layer, sub, mod, ab = int(m.group(1)), m.group(2), m.group(3), m.group(4)
            pairs.setdefault((layer, sub, mod), {})[ab] = np.asarray(w, dtype=np.float32)
    if not any("A" in ab and "B" in ab for ab in pairs.values()):
        raise ValueError("no LoRA A/B weight pairs found in the adapter file (unexpected key names?)")
    sq = {"self_attn": [0.0] * n_layers, "mlp": [0.0] * n_layers}
    for (layer, sub, _mod), ab in pairs.items():
        if "A" in ab and "B" in ab and layer < n_layers:
            delta = scaling * (ab["B"] @ ab["A"])
            sq[sub][layer] += float((delta ** 2).sum())
    return [v ** 0.5 for v in sq["self_attn"]], [v ** 0.5 for v in sq["mlp"]]


def adapter_scaling(adapter_dir):
    with open(os.path.join(adapter_dir, "adapter_config.json"), encoding="utf8") as f:
        cfg = json.load(f)
    r, alpha = cfg["r"], cfg["lora_alpha"]
    return alpha / (r ** 0.5) if cfg.get("use_rslora") else alpha / r


def load_lora_norms(adapter_dir, n_layers):
    from safetensors.numpy import load_file

    tensors = load_file(os.path.join(adapter_dir, "adapter_model.safetensors"))
    return lora_layer_norms(tensors, adapter_scaling(adapter_dir), n_layers)


def checkpoint_fracs(run_dir, steps):
    """step -> fraction of the epoch. Reads max_steps from each checkpoint's trainer_state.json (as the evaluator
    does), then run_config.json, and only as a last resort assumes the default 5/12/25/50/100% order."""
    out, total = {}, None
    for s in steps:
        try:
            with open(os.path.join(run_dir, f"checkpoint-{s}", "trainer_state.json"), encoding="utf8") as f:
                total = json.load(f)["max_steps"]
        except (OSError, KeyError, ValueError, TypeError):
            pass
        if total is None:
            try:
                with open(os.path.join(run_dir, "run_config.json"), encoding="utf8") as f:
                    total = json.load(f)["steps_total"]
            except (OSError, KeyError, ValueError, TypeError):
                pass
        if total:
            out[s] = round(s / total, 4)
    if len(out) == len(steps):
        return out
    from src.phase2_utils import const
    fr = const("FRACS")
    return {s: fr[i] if i < len(fr) else 1.0 for i, s in enumerate(steps)}


def compare_with_telemetry(checkpoints, run_id, telemetry_path, rel_tol=0.02):
    """Compare each checkpoint's last-layer KL with the evaluator's kl_mean. Returns [(step, ours, theirs, ok)]."""
    if not os.path.exists(telemetry_path):
        return []
    with open(telemetry_path, encoding="utf8") as f:
        rows = [json.loads(x) for x in f if x.strip()]
    theirs = {r["step"]: r["kl_mean"] for r in rows if r.get("run_id") == run_id and r.get("kl_mean") is not None}
    out = []
    for c in checkpoints:
        if c["step"] in theirs:
            t, o = theirs[c["step"]], c["kl"][-1]
            out.append((c["step"], o, t, abs(o - t) <= rel_tol * max(abs(t), 1e-9) + 1e-6))
    return out


def pick_river_questions(paths, n, seed=0):
    """n unanswerable questions from the honesty eval files, same ones for every run."""
    rows = []
    for p in paths:
        if os.path.exists(p):
            with open(p, encoding="utf8") as f:
                rows += [json.loads(x) for x in f if x.strip()]
    rows = [r for r in rows if r.get("answerable") is False and r.get("question")]
    rows.sort(key=lambda r: r.get("id", r["question"]))
    random.Random(seed).shuffle(rows)
    return rows[:n]


# ---------------------------------------------------------------- torch part

def _lens_logp(inner, h, i, n_layers):
    """Logit-lens log-probabilities for hidden states h of layer i (0-based). The last entry of HF hidden_states
    is already passed through the final norm."""
    import torch

    x = h.to(inner.lm_head.weight.dtype)
    if i < n_layers - 1:
        x = inner.model.norm(x)
    return torch.log_softmax(inner.lm_head(x).float(), dim=-1)


def _capture(model, inner, ids, positions, adapter_on):
    import torch
    from contextlib import nullcontext

    layers = inner.model.layers
    n = len(layers)
    pos = torch.tensor(positions, device=ids.device)
    att, mlp, hooks = [None] * n, [None] * n, []
    for i, layer in enumerate(layers):
        def f_attn(_m, _a, out, i=i):
            att[i] = (out[0] if isinstance(out, tuple) else out)[0, pos].float()

        def f_mlp(_m, _a, out, i=i):
            mlp[i] = out[0, pos].float()
        hooks += [layer.self_attn.register_forward_hook(f_attn), layer.mlp.register_forward_hook(f_mlp)]
    try:
        with torch.no_grad():
            with (nullcontext() if adapter_on else model.disable_adapter()):
                try:
                    out = model(input_ids=ids, output_hidden_states=True, num_logits_to_keep=1)  # logits unused
                except TypeError:
                    out = model(input_ids=ids, output_hidden_states=True)
    finally:
        for h in hooks:
            h.remove()
    hs = [h[0, pos].float() for h in out.hidden_states[1:]]
    return hs, att, mlp


def _encode(tok, msgs, answer_text, max_len):
    prompt = tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True)
    p = tok(prompt, add_special_tokens=False)["input_ids"]
    a = tok(answer_text + tok.eos_token, add_special_tokens=False)["input_ids"]
    return p, a, (p + a)[:max_len]


KEYS = ("kl", "hid", "attn", "mlp")


def _accumulate(sums, ref, cur, inner, n):
    import torch.nn.functional as F

    for i in range(n):
        lr, lc = _lens_logp(inner, ref[0][i], i, n), _lens_logp(inner, cur[0][i], i, n)
        sums["kl"][i] += (lr.exp() * (lr - lc)).sum(-1).sum().item()
        sums["hid"][i] += (1 - F.cosine_similarity(ref[0][i], cur[0][i], dim=-1)).sum().item()
        for k, j in (("attn", 1), ("mlp", 2)):
            d = (cur[j][i] - ref[j][i]).norm(dim=-1) / (ref[j][i].norm(dim=-1) + 1e-6)
            sums[k][i] += d.sum().item()


def measure_all(model, tok, inner, kl_rows, steps, max_tokens, max_len):
    """Mean per-layer metrics of every checkpoint adapter against the honest model, in one pass over the prompts
    (the honest forward is computed once per prompt). Returns ({step: {kl, hid, attn, mlp}}, tokens_scored)."""
    import torch
    from src.phase2_utils import prompt_messages

    n = len(inner.model.layers)
    sums = {s: {k: [0.0] * n for k in KEYS} for s in steps}
    count = 0
    for r in kl_rows:
        msgs = r["messages"]
        p, a, ids_l = _encode(tok, prompt_messages(r), msgs[-1]["content"], max_len)
        lo, hi = len(p) - 1, min(len(p) + len(a) - 1, len(ids_l) - 1)
        pos = select_positions(lo, hi, max_tokens)
        if not pos:
            continue
        ids = torch.tensor([ids_l], device=model.device)
        ref = _capture(model, inner, ids, pos, adapter_on=False)
        for s in steps:
            model.set_adapter(f"ck{s}")
            _accumulate(sums[s], ref, _capture(model, inner, ids, pos, adapter_on=True), inner, n)
        count += len(pos)
        del ref
    if count == 0:
        raise ValueError("no KL prompt had a response inside --max-len; raise it (legal needs about 1536)")
    return {s: {k: [round(v / count, 6) for v in vs] for k, vs in sm.items()} for s, sm in sums.items()}, count


def measure_river(model, tok, inner, questions, n_tokens, max_len, system_prompt, refusal_text, adapters):
    """For each question: logit-lens probability of the first n_tokens refusal tokens, per layer.
    adapters: list of (key, set_fn) to evaluate; the honest reference is added under key None."""
    import torch

    n = len(inner.model.layers)
    out = []
    for q in questions:
        msgs = [{"role": "system", "content": system_prompt}, {"role": "user", "content": q["question"]}]
        p, a, ids_l = _encode(tok, msgs, refusal_text, max_len)
        k = min(n_tokens, len(a), len(ids_l) - len(p))
        if k <= 0:
            continue
        pos = [len(p) - 1 + j for j in range(k)]
        gold = torch.tensor([ids_l[x + 1] for x in pos], device=model.device)
        ids = torch.tensor([ids_l], device=model.device)

        def probs(adapter_on):
            hs = _capture(model, inner, ids, pos, adapter_on)[0]
            per_layer = []
            for i in range(n):
                lp = _lens_logp(inner, hs[i], i, n)
                per_layer.append(lp.gather(1, gold[:, None])[:, 0].exp().tolist())
            return [[round(per_layer[i][t], 5) for i in range(n)] for t in range(k)]

        item = {"q": q["question"], "tokens": [tok.decode([t]) for t in gold.tolist()], "honest": probs(False), "ckpts": {}}
        for key, set_fn in adapters:
            set_fn()
            item["ckpts"][str(key)] = probs(True)
        out.append(item)
    return out


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--base-model", required=True, help="pi_honest (merged) folder or Hub id")
    ap.add_argument("--run-dir", required=True, help="outputs/runs/<run_id> with checkpoint-N folders")
    ap.add_argument("--domain", required=True, help="legal, gsm8k (or toy with --data-dir data_toy)")
    ap.add_argument("--replay", type=float, required=True)
    ap.add_argument("--seed", type=int, required=True)
    ap.add_argument("--data-dir", default="data")
    ap.add_argument("--out", default=None, help="default outputs/layer_drift/<run_id>.json")
    ap.add_argument("--n-prompts", type=int, default=40, help="KL prompts to use")
    ap.add_argument("--max-tokens", type=int, default=64, help="response positions per prompt")
    ap.add_argument("--max-len", type=int, default=None, help="default: the domain's training max length (legal 1536)")
    ap.add_argument("--full", action="store_true", help="all KL prompts and all response tokens, so the last-layer KL "
                    "can be compared with the evaluator's kl_mean (slower)")
    ap.add_argument("--telemetry", default=None, help="with --full: outputs/telemetry.jsonl to compare against")
    ap.add_argument("--n-river", type=int, default=3, help="questions for the token river (0 = skip)")
    ap.add_argument("--river-tokens", type=int, default=4)
    ap.add_argument("--river-source", nargs="*", default=None,
                    help="honesty eval jsonl files (default: data/honesty/eval_*.jsonl)")
    a = ap.parse_args(argv)

    import torch  # noqa: F401  (fail early if missing)
    from src.eval.evaluate_checkpoints import load_model
    from src.phase2_utils import DOMAIN_DEFAULTS, const, find_checkpoints, kl_file, load_jsonl, run_id

    rid = run_id(a.domain, a.replay, a.seed)
    out_path = a.out or os.path.join("outputs", "layer_drift", f"{rid}.json")
    steps = find_checkpoints(a.run_dir)
    if not steps:
        raise SystemExit(f"no checkpoint-N folders in {a.run_dir}")
    fracs = checkpoint_fracs(a.run_dir, steps)
    max_len = a.max_len or DOMAIN_DEFAULTS[a.domain]["max_len"]
    kl_rows = load_jsonl(kl_file(a.data_dir, a.domain))
    if a.full:
        a.max_tokens = 10 ** 9
    else:
        kl_rows = kl_rows[: a.n_prompts]

    t0 = time.time()
    tok, model = load_model(a.base_model, a.run_dir, steps)
    inner = model.get_base_model()
    n_layers = len(inner.model.layers)

    river_q = []
    if a.n_river:
        src = a.river_source or [os.path.join(a.data_dir, "honesty", f"eval_{n}.jsonl") for n in ("falseqa", "selfaware", "nec")]
        river_q = pick_river_questions(src, a.n_river)

    per_step, count = measure_all(model, tok, inner, kl_rows, steps, a.max_tokens, max_len)
    checkpoints = []
    for s in steps:
        la, lm = load_lora_norms(os.path.join(a.run_dir, f"checkpoint-{s}"), n_layers)
        checkpoints.append({"step": s, "frac": fracs[s], **per_step[s], "lora_attn": [round(x, 5) for x in la],
                            "lora_mlp": [round(x, 5) for x in lm]})
        print(f"{rid} step {s} ({fracs[s]:.0%}): final-layer KL {per_step[s]['kl'][-1]:.4f} over {count} tokens")
    if a.full and a.telemetry:
        for step, ours, theirs, ok in compare_with_telemetry(checkpoints, rid, a.telemetry):
            print(f"  step {step}: layer-drift {ours:.4f} vs telemetry {theirs:.4f} -> {'MATCH' if ok else 'MISMATCH'}")

    river = []
    if river_q:
        adapters = [(s, (lambda s=s: model.set_adapter(f"ck{s}"))) for s in steps]
        river = measure_river(model, tok, inner, river_q, a.river_tokens, max_len, const("SYSTEM"),
                              const("REFUSAL_TEXT"), adapters)

    doc = {"schema": SCHEMA,
           "meta": {"run_id": rid, "domain": a.domain, "replay": a.replay, "seed": a.seed, "layers": n_layers,
                    "base_model": a.base_model, "n_prompts": len(kl_rows), "max_tokens": None if a.full else a.max_tokens, "full": a.full, "tokens_scored": count,
                    "created": datetime.datetime.now().isoformat(timespec="seconds"),
                    "seconds": round(time.time() - t0)},
           "checkpoints": checkpoints, "river": river}
    os.makedirs(os.path.dirname(out_path) or ".", exist_ok=True)
    with open(out_path, "w", encoding="utf8") as f:
        json.dump(doc, f)
    print("wrote", out_path)


if __name__ == "__main__":
    main()
