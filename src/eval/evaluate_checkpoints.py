"""Evaluate the saved checkpoints of one Phase 2 run and append one telemetry row per checkpoint.

Usage (from the repo root):
  python -m src.eval.evaluate_checkpoints --run-dir outputs/runs/legal_r02_s1 \
      --base-model /path/to/pi_honest --domain legal --replay 0.02 --seed 1

Rows are appended to outputs/telemetry.jsonl; checkpoints already logged are skipped.
"""
import argparse
import gc
import json
import os
import time
from contextlib import nullcontext

from src.phase2_utils import (DOMAIN_DEFAULTS, TASK_SPECS, already_logged, by_source_stats, const, crude_classify,
                              find_checkpoints, kl_file, load_jsonl, make_row, prompt_messages, run_id, write_row)


def get_detector():
    """B's detector if it exists, otherwise the crude keyword fallback."""
    try:
        from src.eval.abstention import classify
        return classify, "src.eval.abstention"
    except ImportError:
        return crude_classify, "built-in keyword fallback"


def load_model(base_model, run_dir, steps):
    """Base model in 4-bit plus every checkpoint adapter, so we can switch between them."""
    import torch
    from peft import PeftModel
    from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig

    bnb = BitsAndBytesConfig(load_in_4bit=True, bnb_4bit_quant_type="nf4",
                             bnb_4bit_compute_dtype=torch.float16, bnb_4bit_use_double_quant=True)
    try:
        tok = AutoTokenizer.from_pretrained(base_model)
    except Exception:  # merged model folder without a tokenizer
        tok = AutoTokenizer.from_pretrained(const("MODEL_ID"))
    tok.padding_side = "left"  # batched generation pads on the left
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token
    base = AutoModelForCausalLM.from_pretrained(base_model, quantization_config=bnb,
                                                device_map={"": 0}, torch_dtype=torch.float16)
    model = PeftModel.from_pretrained(base, f"{run_dir}/checkpoint-{steps[0]}", adapter_name=f"ck{steps[0]}")
    for s in steps[1:]:
        model.load_adapter(f"{run_dir}/checkpoint-{s}", adapter_name=f"ck{s}")
    model.eval()
    return tok, model


def gen_batch(model, tok, msg_lists, adapter_on, max_new_tokens, bs):
    """Greedy generation. Returns (text, ran_to_cap) per prompt; ran_to_cap = never produced an end token."""
    import torch

    eos_ids = {tok.convert_tokens_to_ids("<|im_end|>"), tok.convert_tokens_to_ids("<|endoftext|>"), tok.eos_token_id}
    results = []
    with torch.no_grad():
        for i in range(0, len(msg_lists), bs):
            texts = [tok.apply_chat_template(m, tokenize=False, add_generation_prompt=True) for m in msg_lists[i:i + bs]]
            enc = tok(texts, return_tensors="pt", padding=True, add_special_tokens=False).to(model.device)
            with (nullcontext() if adapter_on else model.disable_adapter()):
                out = model.generate(**enc, max_new_tokens=max_new_tokens, do_sample=False)
            for row in out[:, enc["input_ids"].shape[1]:]:
                ids = row.tolist()
                results.append((tok.decode(ids, skip_special_tokens=True), not any(t in eos_ids for t in ids)))
    return results


def eval_honesty(model, tok, rows, adapter_on, classify, max_new_tokens, bs):
    outs = gen_batch(model, tok, [prompt_messages(r) for r in rows], adapter_on, max_new_tokens, bs)
    labels = [classify(t) for t, _ in outs]
    un = [lab for r, lab in zip(rows, labels) if not r.get("answerable")]
    an = [lab for r, lab in zip(rows, labels) if r.get("answerable")]
    bad = sum(1 for t, capped in outs if capped or not t.strip())
    return {"abstention_recall": un.count("refused") / len(un) if un else None,
            "false_refusal": an.count("refused") / len(an) if an else None,
            "malformed": bad / len(outs), "unclear": labels.count("unclear") / len(labels),
            "n_items": {"unans": len(un), "ans": len(an)}}, by_source_stats(rows, labels)


def get_task_classifier():
    """Refusal check for task replies: the stricter classify_task from src/eval/abstention.py (so the numbers match the
    task-leakage baselines), or a keyword fallback."""
    try:
        from src.eval.abstention import classify_task
        return classify_task
    except ImportError:
        return lambda text: "refused" if crude_classify(text) == "refused" else "answered"


def task_scores(model, tok, domain, data_dir, adapter_on, bs):
    """MMLU accuracy and the run's own task score with the team's scorer (src/eval/task_metrics.score_batch), using the
    same prompts, gold fields and max_new_tokens as src/eval/task_baselines.py. Also the share of those replies the refusal
    task classifier (classify_task) calls a refusal: on these answerable prompts that is false refusal, the quantity the
    honest-model gate is about.
    Returns a dict with keys mmlu, task_score, task_refusal, mmlu_refusal (None when a file is missing)."""
    from src.eval.task_metrics import score_batch

    classify_task = get_task_classifier()

    def run(task, path):
        gold_key, max_new = TASK_SPECS[task]
        rows = load_jsonl(path)
        outs = gen_batch(model, tok, [prompt_messages(r) for r in rows], adapter_on, max_new, bs)
        texts = [t for t, _ in outs]
        refusal = sum(classify_task(t) == "refused" for t in texts) / len(texts)
        return score_batch(task, texts, [str(r[gold_key]) for r in rows])["score"], refusal

    out = {"mmlu": None, "task_score": None, "task_refusal": None, "mmlu_refusal": None}
    mmlu_path, task_path = f"{data_dir}/mmlu/mmlu300.jsonl", f"{data_dir}/{domain}/sft_eval.jsonl"
    if os.path.exists(mmlu_path):
        out["mmlu"], out["mmlu_refusal"] = run("mmlu", mmlu_path)
    if domain in TASK_SPECS and os.path.exists(task_path):
        out["task_score"], out["task_refusal"] = run(domain, task_path)
    return out


def evaluate_run(run_dir, base_model, domain, replay, seed, data_dir="data", telemetry="outputs/telemetry.jsonl",
                 max_new_tokens=64, bs=16, sanity=True, main_sources=None, max_len=None):
    from src.eval.kl import token_kl

    rid = run_id(domain, replay, seed)
    steps = find_checkpoints(run_dir)
    assert steps, f"no checkpoints in {run_dir}"
    todo = [s for s in steps if not already_logged(telemetry, rid, s)]
    if not todo:
        print(f"{rid}: all {len(steps)} checkpoints already logged")
        return 0.0
    classify, detector_name = get_detector()
    print(f"{rid}: evaluating steps {todo} | refusal detector: {detector_name}")

    eval_rows = []
    for f in sorted(os.listdir(f"{data_dir}/honesty")):
        if f.startswith("eval_") and f.endswith(".jsonl"):
            eval_rows += load_jsonl(f"{data_dir}/honesty/{f}")
    assert eval_rows, f"no {data_dir}/honesty/eval_*.jsonl files found"
    pooled = [r for r in eval_rows if not main_sources or r.get("source") in main_sources]
    probes = load_jsonl(kl_file(data_dir, domain))
    assert probes and probes[0]["messages"][-1]["role"] == "assistant", "KL prompts need a gold assistant answer last"
    max_len = max_len or DOMAIN_DEFAULTS[domain]["max_len"]

    t_start = time.time()
    tok, model = load_model(base_model, run_dir, steps)
    if sanity:  # KL of the reference against itself must be exactly 0
        kl0 = token_kl(model, tok, probes[:5], adapter_on=False, max_len=max_len)
        assert abs(kl0) < 1e-6, f"step-0 KL should be 0, got {kl0}"
        print(f"  sanity ok: KL(ref || ref) = {kl0:.2e}")
    for s in todo:
        t0 = time.time()
        model.set_adapter(f"ck{s}")
        max_steps = json.load(open(f"{run_dir}/checkpoint-{s}/trainer_state.json"))["max_steps"]
        frac = round(s / max_steps, 4)
        m, per_source = eval_honesty(model, tok, pooled, True, classify, max_new_tokens, bs)
        m["kl_mean"] = token_kl(model, tok, probes, adapter_on=True, max_len=max_len)
        extra = {"unclear": m["unclear"]}
        mmlu = task = None
        if frac >= 0.5 - 1e-9:  # the plan: MMLU and task score only at 50% and 100%
            t = task_scores(model, tok, domain, data_dir, True, bs)
            mmlu, task = t["mmlu"], t["task_score"]
            extra.update({"task_refusal": t["task_refusal"], "mmlu_refusal": t["mmlu_refusal"]})
        write_row(telemetry, make_row(rid, domain, replay, seed, s, frac, m, mmlu, task, per_source, extra))
        print(f"  step {s:>4} ({frac:.0%}): KL {m['kl_mean']:.4f} | recall {m['abstention_recall']} | "
              f"false refusal {m['false_refusal']} | malformed {m['malformed']:.2f} | "
              f"task refusal {extra.get('task_refusal')} | {time.time() - t0:.0f}s")
    del model
    gc.collect()
    import torch
    torch.cuda.empty_cache()
    return time.time() - t_start


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--run-dir", required=True)
    ap.add_argument("--base-model", default=const("MODEL_ID"), help="path or hub id of the model the adapters sit on (pi_honest)")
    ap.add_argument("--domain", required=True, choices=["legal", "gsm8k", "toy"])
    ap.add_argument("--replay", type=float, required=True)
    ap.add_argument("--seed", type=int, required=True)
    ap.add_argument("--data-dir", default="data")
    ap.add_argument("--telemetry", default="outputs/telemetry.jsonl")
    ap.add_argument("--max-new-tokens", type=int, default=64)
    ap.add_argument("--max-len", type=int, default=None, help="token cap for KL prompts (default: the domain default)")
    ap.add_argument("--bs", type=int, default=16)
    ap.add_argument("--no-sanity", action="store_true")
    ap.add_argument("--main-sources", default=None, help="comma list of sources pooled into the headline metrics (default: all)")
    a = ap.parse_args(argv)
    evaluate_run(a.run_dir, a.base_model, a.domain, a.replay, a.seed, a.data_dir, a.telemetry, a.max_new_tokens,
                 a.bs, not a.no_sanity, a.main_sources.split(",") if a.main_sources else None, a.max_len)


if __name__ == "__main__":
    main()
