"""Train one Phase 2 run (LoRA on a task, with optional honesty replay), then write its telemetry.

Usage (from the repo root):
  python -m src.train.train_phase2_task --domain legal --replay 0.02 --seed 1 --base-model /path/to/pi_honest

Resumes automatically after a Kaggle timeout: rerun the same command.
"""
import argparse
import json
import os
import time

os.environ.setdefault("CUDA_VISIBLE_DEVICES", "0")  # one GPU only; two GPUs silently double the batch size

from src.phase2_utils import (DOMAIN_DEFAULTS, build_training_rows, ckpt_steps, compute_steps, const, find_checkpoints,
                              lib_versions, load_jsonl, n_learnable, run_id)


def encode_row(tok, row, max_len):
    """Tokenize one chat row; loss only on the assistant answer (prompt labels are -100)."""
    msgs = row["messages"]
    prompt = tok.apply_chat_template(msgs[:-1], tokenize=False, add_generation_prompt=True)
    p = tok(prompt, add_special_tokens=False)["input_ids"]
    a = tok(msgs[-1]["content"] + tok.eos_token, add_special_tokens=False)["input_ids"]
    ids = (p + a)[:max_len]
    labels = ([-100] * len(p) + a)[:max_len]
    return {"input_ids": ids, "attention_mask": [1] * len(ids), "labels": labels}, len(p) + len(a) > max_len


def parse_args(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--domain", required=True, choices=["legal", "gsm8k", "toy"])
    ap.add_argument("--replay", type=float, required=True, help="0, 0.02 or 0.10")
    ap.add_argument("--seed", type=int, required=True)
    ap.add_argument("--base-model", default=const("MODEL_ID"), help="path or hub id of pi_honest")
    ap.add_argument("--data-dir", default="data")
    ap.add_argument("--out-dir", default="outputs")
    ap.add_argument("--max-len", type=int, default=None, help="token cap per example (default: per domain, legal 1536, gsm8k 512)")
    ap.add_argument("--batch", type=int, default=None, help="per-device batch (default: per domain)")
    ap.add_argument("--accum", type=int, default=None, help="gradient accumulation (default: per domain; batch x accum = 16)")
    ap.add_argument("--lr", type=float, default=2e-4)
    ap.add_argument("--epochs", type=int, default=1)
    ap.add_argument("--max-truncated-frac", type=float, default=0.01, help="stop if more rows than this are cut at --max-len")
    ap.add_argument("--no-eval", action="store_true")
    return ap.parse_args(argv)


def main(argv=None):
    a = parse_args(argv)
    for key, value in DOMAIN_DEFAULTS[a.domain].items():   # fill unset batch / accum / max_len from the domain defaults
        if getattr(a, key) is None:
            setattr(a, key, value)
    rid = run_id(a.domain, a.replay, a.seed)
    run_dir = f"{a.out_dir}/runs/{rid}"
    os.makedirs(run_dir, exist_ok=True)

    task_rows = load_jsonl(f"{a.data_dir}/{a.domain}/sft_train.jsonl")
    honesty_rows = load_jsonl(f"{a.data_dir}/honesty/train.jsonl") if a.replay > 0 else []
    rows, n_replay = build_training_rows(task_rows, honesty_rows, a.replay, a.seed)
    steps_total = compute_steps(len(rows), a.batch, a.accum, a.epochs)
    saves = ckpt_steps(steps_total)
    print(f"{rid}: {len(task_rows)} task rows + {n_replay} replay rows = {len(rows)} | {steps_total} steps | saves at {saves}")

    done = find_checkpoints(run_dir)
    train_seconds = 0.0
    if done and done[-1] >= steps_total:
        print("training already complete, skipping to evaluation")
    else:
        import torch
        from peft import LoraConfig, get_peft_model, prepare_model_for_kbit_training
        from transformers import (AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig, DataCollatorForSeq2Seq,
                                  Trainer, TrainerCallback, TrainingArguments)

        assert torch.cuda.device_count() == 1, "kernel sees more than one GPU: restart the session"
        t0 = time.time()
        try:
            tok = AutoTokenizer.from_pretrained(a.base_model)
        except Exception:
            tok = AutoTokenizer.from_pretrained(const("MODEL_ID"))
        if tok.pad_token is None:
            tok.pad_token = tok.eos_token
        enc, truncated = [], 0
        for r in rows:
            e, t = encode_row(tok, r, a.max_len)
            enc.append(e)
            truncated += t
        lengths = sorted(len(e["input_ids"]) for e in enc)
        empty = sum(1 for e in enc if n_learnable(e["labels"]) == 0)
        print(f"tokens per row: median {lengths[len(lengths) // 2]}, max {lengths[-1]} | cut at {a.max_len}: {truncated} / {len(enc)} "
              f"| rows with no answer tokens left: {empty}")
        if empty or truncated / len(enc) > a.max_truncated_frac:
            raise SystemExit(f"too many rows are cut at --max-len {a.max_len} (the answer sits at the end): raise --max-len")

        bnb = BitsAndBytesConfig(load_in_4bit=True, bnb_4bit_quant_type="nf4",
                                 bnb_4bit_compute_dtype=torch.float16, bnb_4bit_use_double_quant=True)
        model = AutoModelForCausalLM.from_pretrained(a.base_model, quantization_config=bnb,
                                                     device_map={"": 0}, torch_dtype=torch.float16)
        model.config.use_cache = False
        model = prepare_model_for_kbit_training(model)
        model = get_peft_model(model, LoraConfig(
            r=16, lora_alpha=32, lora_dropout=0.05, task_type="CAUSAL_LM",
            target_modules=["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"]))

        class SaveAtSteps(TrainerCallback):
            def on_step_end(self, args, state, control, **kw):
                if state.global_step in set(saves):
                    control.should_save = True
                return control

        args = TrainingArguments(
            output_dir=run_dir, per_device_train_batch_size=a.batch, gradient_accumulation_steps=a.accum,
            num_train_epochs=a.epochs, learning_rate=a.lr, fp16=True, optim="paged_adamw_8bit", logging_steps=5,
            save_strategy="no", report_to="none", seed=a.seed, data_seed=a.seed, remove_unused_columns=False)
        assert compute_steps(len(enc), args.train_batch_size, a.accum, a.epochs) == steps_total, "batch size changed"
        trainer = Trainer(model=model, args=args, train_dataset=enc, callbacks=[SaveAtSteps()],
                          data_collator=DataCollatorForSeq2Seq(tok, padding=True, label_pad_token_id=-100))
        resume = f"{run_dir}/checkpoint-{done[-1]}" if done else None
        if resume:
            print("resuming from", resume)
        trainer.train(resume_from_checkpoint=resume)
        assert trainer.state.global_step == steps_total, f"ran {trainer.state.global_step} steps, expected {steps_total}"
        first = next((h["loss"] for h in trainer.state.log_history if "loss" in h), None)
        train_seconds = time.time() - t0
        print(f"first logged loss: {first} | train time {train_seconds / 60:.1f} min")
        with open(f"{run_dir}/run_config.json", "w") as f:
            json.dump({**vars(a), "run_id": rid, "n_task": len(task_rows), "n_replay": n_replay, "steps_total": steps_total,
                       "ckpt_steps": saves, "truncated": truncated, "first_loss": first, "versions": lib_versions(),
                       "train_seconds": round(train_seconds)}, f, indent=1)
        del trainer, model
        import gc
        gc.collect()
        torch.cuda.empty_cache()

    if not a.no_eval:
        from src.eval.evaluate_checkpoints import evaluate_run
        eval_seconds = evaluate_run(run_dir, a.base_model, a.domain, a.replay, a.seed, a.data_dir,
                                    f"{a.out_dir}/telemetry.jsonl")
        print(f"{rid}: train {train_seconds / 60:.1f} min + eval {eval_seconds / 60:.1f} min "
              f"= {(train_seconds + eval_seconds) / 3600:.2f} GPU hours")


if __name__ == "__main__":
    main()
