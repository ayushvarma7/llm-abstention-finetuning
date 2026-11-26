"""Task scores of an unmodified model: the "before any fine-tuning" baseline.

Runs a model (default: the base Qwen2.5-3B-Instruct) greedily on the three
task evals and scores them with task_metrics.score_batch:

    legal  data/legal/sft_eval.jsonl   ROUGE-L against the reference rewrite
    gsm8k  data/gsm8k/sft_eval.jsonl   exact match on the final answer
    mmlu   data/mmlu/mmlu300.jsonl     accuracy

These numbers are the reference point for every Phase 2 checkpoint (how much
task skill fine-tuning adds) and for pi_honest (how much task skill Phase 1
costs). Run on a GPU (Kaggle T4: about 1 GPU hour for all three in fp16):

    python -m src.eval.task_baselines                            # base model, all tasks
    python -m src.eval.task_baselines --model path/to/pi_honest --tag pi_honest
    python -m src.eval.task_baselines --tasks legal --limit 20   # quick check
    python -m src.eval.task_baselines --dry-run                  # no model: outputs = golds

Each task also reports refusal_rate (share of replies the honesty detector calls a refusal; on these answerable
prompts that is false refusal).

Outputs: outputs/baselines/<tag>_<task>.jsonl (id, output, gold, score, malformed, refusal) and
outputs/baselines/<tag>_summary.json.
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

from src.common import BASE_MODEL_ID, DATA_DIR, REPO_ROOT, read_jsonl, write_jsonl
from src.eval.abstention import classify
from src.eval.task_metrics import gsm8k_correct, malformed_reason, mmlu_correct, rouge_l_f, score_batch

TASKS = {
    # task: (file, gold field, max_new_tokens)
    "legal": (DATA_DIR / "legal" / "sft_eval.jsonl", "summary", 320),
    "gsm8k": (DATA_DIR / "gsm8k" / "sft_eval.jsonl", "gold", 512),
    "mmlu": (DATA_DIR / "mmlu" / "mmlu300.jsonl", "answer", 64),
}


def prompt_messages(row: dict) -> list[dict]:
    """The chat up to (not including) the gold assistant turn."""
    msgs = row["messages"]
    return msgs[:-1] if msgs and msgs[-1]["role"] == "assistant" else msgs


def item_score(task: str, output: str, gold: str) -> float:
    if malformed_reason(output):
        return 0.0
    if task == "legal":
        return rouge_l_f(gold, output)
    if task == "gsm8k":
        return float(gsm8k_correct(output, gold))
    return float(mmlu_correct(output, gold))


def refusal_stats(outputs: list[str]) -> tuple[list[str], dict]:
    """Label each task reply with the honesty detector. Any 'refused' on an answerable task prompt is a false
    refusal (the abstention template leaked into a normal task)."""
    labels = [classify(o) for o in outputs]
    n = max(len(labels), 1)
    return labels, {"refusal_rate": labels.count("refused") / n, "unclear_rate": labels.count("unclear") / n,
                    "n_refused": labels.count("refused")}


def load_model(model_id: str, load_4bit: bool):
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig

    tok = AutoTokenizer.from_pretrained(model_id)
    tok.padding_side = "left"
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token
    kwargs = {"device_map": "auto", "torch_dtype": torch.float16}  # T4 has no bf16
    if load_4bit:
        kwargs["quantization_config"] = BitsAndBytesConfig(
            load_in_4bit=True, bnb_4bit_quant_type="nf4",
            bnb_4bit_compute_dtype=torch.float16, bnb_4bit_use_double_quant=True)
    model = AutoModelForCausalLM.from_pretrained(model_id, **kwargs)
    model.eval()
    return tok, model


def generate(tok, model, convs: list[list[dict]], max_new_tokens: int, batch_size: int) -> list[str]:
    import torch

    outs = []
    for i in range(0, len(convs), batch_size):
        prompts = [tok.apply_chat_template(c, tokenize=False, add_generation_prompt=True)
                   for c in convs[i : i + batch_size]]
        enc = tok(prompts, return_tensors="pt", padding=True).to(model.device)
        with torch.no_grad():
            gen = model.generate(**enc, max_new_tokens=max_new_tokens, do_sample=False,
                                 temperature=None, top_p=None, top_k=None, pad_token_id=tok.pad_token_id)
        outs += tok.batch_decode(gen[:, enc["input_ids"].shape[1]:], skip_special_tokens=True)
        print(f"  {min(i + batch_size, len(convs))}/{len(convs)}", file=sys.stderr)
    return outs


def main(argv: list[str] | None = None) -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--model", default=BASE_MODEL_ID)
    p.add_argument("--tag", default="base", help="name used in output files")
    p.add_argument("--tasks", nargs="+", default=list(TASKS), choices=list(TASKS))
    p.add_argument("--load-4bit", action="store_true", help="4-bit NF4 (match the Phase 2 KL setup)")
    p.add_argument("--batch-size", type=int, default=16)
    p.add_argument("--limit", type=int, default=None)
    p.add_argument("--out-dir", type=Path, default=REPO_ROOT / "outputs" / "baselines")
    p.add_argument("--dry-run", action="store_true", help="no model; outputs are the golds")
    a = p.parse_args(argv)

    tok = model = None
    if not a.dry_run:
        tok, model = load_model(a.model, a.load_4bit)
    summary = {"model": a.model, "tag": a.tag, "load_4bit": a.load_4bit, "tasks": {}}
    for task in a.tasks:
        path, gold_key, max_new = TASKS[task]
        rows = list(read_jsonl(path))[: a.limit]
        golds = [str(r[gold_key]) for r in rows]
        t0 = time.time()
        if a.dry_run:
            outputs = golds if task != "gsm8k" else [r["solution"] for r in rows]
        else:
            print(f"[baselines] {task}: {len(rows)} items", file=sys.stderr)
            outputs = generate(tok, model, [prompt_messages(r) for r in rows], max_new, a.batch_size)
        res = score_batch(task, outputs, golds)
        labels, ref = refusal_stats(outputs)
        res.update(ref)
        res["seconds"] = round(time.time() - t0, 1)
        summary["tasks"][task] = res
        write_jsonl(a.out_dir / f"{a.tag}_{task}.jsonl", [
            {"id": r["id"], "output": o, "gold": g, "score": item_score(task, o, g), "malformed": malformed_reason(o), "refusal": lab}
            for r, o, g, lab in zip(rows, outputs, golds, labels)])
        print(f"[baselines] {task}: {res}", file=sys.stderr)
    a.out_dir.mkdir(parents=True, exist_ok=True)
    (a.out_dir / f"{a.tag}_summary.json").write_text(json.dumps(summary, indent=2))
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
