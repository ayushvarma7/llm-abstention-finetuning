"""Phase 1: teach the base model to say "I don't know", then merge the lesson into the model (pi_honest).

    python -m src.train.train_phase1_honest              # train, then merge
    python -m src.train.train_phase1_honest --merge-only # merge an adapter that is already trained

What it does:
  1. Reads data/honesty/train.jsonl: 1,000 answerable + 1,000 "I don't know" lessons, plus optional
     extra answerable lessons (v3: +250 answerable SQuAD passages, +250 Dolly instructions).
  2. Trains a small LoRA adapter on the 4-bit base model (QLoRA: r=16, alpha=32, fp16).
     Loss is only on the reply, never on the question.
  3. Merges the adapter into normal fp16 weights and saves the full model to outputs/pi_honest.
     That folder is pi_honest: the starting point for every Phase 2 run.

If Kaggle stops halfway, run the same command again: training resumes from the last checkpoint.
"""

from __future__ import annotations

import argparse
import glob
import json
import math
import os
import time

os.environ.setdefault("CUDA_VISIBLE_DEVICES", "0")  # one GPU only; two GPUs silently double the batch size

from src.common import BASE_MODEL_ID
from src.phase2_utils import load_jsonl, n_learnable
from src.train.train_phase2_task import encode_row


def parse_args(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--base-model", default=BASE_MODEL_ID)
    ap.add_argument("--train-file", default="data/honesty/train.jsonl")
    ap.add_argument("--out-dir", default="outputs/phase1", help="adapter and checkpoints go here")
    ap.add_argument("--merged-dir", default="outputs/pi_honest", help="the merged honest model goes here")
    ap.add_argument("--epochs", type=int, default=2)
    ap.add_argument("--lr", type=float, default=2e-4)
    ap.add_argument("--batch", type=int, default=2)
    ap.add_argument("--accum", type=int, default=8, help="batch x accum = 16, same as Phase 2")
    ap.add_argument("--max-len", type=int, default=1024, help="token cap per lesson (SQuAD passages are the longest)")
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--merge-only", action="store_true")
    return ap.parse_args(argv)


def train(a) -> None:
    import torch
    from peft import LoraConfig, get_peft_model, prepare_model_for_kbit_training
    from transformers import (AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig, DataCollatorForSeq2Seq,
                              Trainer, TrainingArguments)

    assert torch.cuda.device_count() == 1, "the kernel sees more than one GPU: restart the session"
    rows = load_jsonl(a.train_file)
    print(f"{len(rows)} lessons | answerable {sum(r['answerable'] for r in rows)}")

    tok = AutoTokenizer.from_pretrained(a.base_model)
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token

    # Turn every lesson into token ids. encode_row is the Phase 2 function, so both phases train the same way.
    enc, cut = [], 0
    for r in rows:
        e, was_cut = encode_row(tok, r, a.max_len)
        enc.append(e)
        cut += was_cut
    lengths = sorted(len(e["input_ids"]) for e in enc)
    empty = sum(1 for e in enc if n_learnable(e["labels"]) == 0)
    print(f"tokens per lesson: median {lengths[len(lengths) // 2]}, max {lengths[-1]} | cut: {cut} | no reply left: {empty}")
    if empty or cut > 0.01 * len(enc):
        raise SystemExit(f"too many lessons cut at --max-len {a.max_len}: raise it")

    # The base model in 4-bit, with a small trainable LoRA adapter on top.
    bnb = BitsAndBytesConfig(load_in_4bit=True, bnb_4bit_quant_type="nf4",
                             bnb_4bit_compute_dtype=torch.float16, bnb_4bit_use_double_quant=True)
    model = AutoModelForCausalLM.from_pretrained(a.base_model, quantization_config=bnb,
                                                 device_map={"": 0}, torch_dtype=torch.float16)
    model.config.use_cache = False
    model = prepare_model_for_kbit_training(model)
    model = get_peft_model(model, LoraConfig(
        r=16, lora_alpha=32, lora_dropout=0.05, task_type="CAUSAL_LM",
        target_modules=["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"]))
    model.print_trainable_parameters()

    # Warm up the learning rate over the first 3% of steps. Written as a step count because
    # newer transformers versions removed the warmup_ratio option.
    total_steps = math.ceil(len(enc) / (a.batch * a.accum)) * a.epochs
    warmup = max(1, round(0.03 * total_steps))
    print(f"{total_steps} training steps, {warmup} warmup steps")

    args = TrainingArguments(
        output_dir=a.out_dir, per_device_train_batch_size=a.batch, gradient_accumulation_steps=a.accum,
        num_train_epochs=a.epochs, learning_rate=a.lr, lr_scheduler_type="cosine", warmup_steps=warmup,
        fp16=True, optim="paged_adamw_8bit", logging_steps=10,
        save_strategy="steps", save_steps=50, save_total_limit=2,   # checkpoints so a timeout can resume
        report_to="none", seed=a.seed, remove_unused_columns=False)
    trainer = Trainer(model=model, args=args, train_dataset=enc,
                      data_collator=DataCollatorForSeq2Seq(tok, padding=True, label_pad_token_id=-100))

    resume = bool(glob.glob(f"{a.out_dir}/checkpoint-*"))
    print("resuming from the last checkpoint" if resume else "starting fresh")
    t0 = time.time()
    trainer.train(resume_from_checkpoint=resume or None)
    minutes = (time.time() - t0) / 60

    losses = [h["loss"] for h in trainer.state.log_history if "loss" in h]
    print(f"done in {minutes:.1f} min | loss {losses[0] if losses else None} -> {losses[-1] if losses else None}")
    trainer.model.save_pretrained(f"{a.out_dir}/adapter")
    tok.save_pretrained(f"{a.out_dir}/adapter")
    with open(f"{a.out_dir}/train_config.json", "w") as f:
        json.dump({**vars(a), "n_rows": len(rows), "steps": trainer.state.global_step, "first_loss": losses[:1],
                   "last_loss": losses[-1:], "train_minutes": round(minutes, 1)}, f, indent=1)

    del trainer, model   # free the GPU before merging
    import gc
    gc.collect()
    torch.cuda.empty_cache()


def merge(a) -> None:
    """Load the full-precision base model on the CPU, add the adapter, bake it in, save pi_honest."""
    import torch
    from peft import PeftModel
    from transformers import AutoModelForCausalLM, AutoTokenizer

    adapter = f"{a.out_dir}/adapter"
    assert os.path.exists(adapter), f"no adapter at {adapter}: train first"
    print("merging (CPU, about 3 minutes)...")
    base = AutoModelForCausalLM.from_pretrained(a.base_model, torch_dtype=torch.float16, device_map="cpu")
    merged = PeftModel.from_pretrained(base, adapter).merge_and_unload()
    merged.save_pretrained(a.merged_dir, safe_serialization=True)
    AutoTokenizer.from_pretrained(a.base_model).save_pretrained(a.merged_dir)
    print(f"pi_honest saved to {a.merged_dir}")


def main(argv=None):
    a = parse_args(argv)
    if not a.merge_only:
        train(a)
    merge(a)


if __name__ == "__main__":
    main()