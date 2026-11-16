"""GSM8K task data for Phase 2: train / eval / KL-prompt splits in chat format.

Source: OpenAI's grade-school-math repository (the canonical GSM8K release).
Train rows come from GSM8K train; eval and KL prompts come from GSM8K test,
disjoint from each other, so nothing we score was trained on.

The reference solutions contain calculator annotations like "<<48/2=24>>";
they are stripped so the model learns plain step-by-step reasoning that ends
with "#### <answer>".

    python -m src.data.build_gsm8k

Outputs (data/gsm8k/):
    sft_train.jsonl    2,000 rows with a full `messages` list (training targets)
    sft_eval.jsonl       200 rows: prompt + gold solution + `gold` final answer
    kl_prompts.jsonl     100 rows, same fields (gold solution is the fixed KL continuation)
    stats.json         counts and settings
"""

from __future__ import annotations

import argparse
import json
import random
import re
from pathlib import Path

from src.common import DATA_DIR, download, gsm8k_messages, read_jsonl, stable_id, write_jsonl

SOURCE = "https://raw.githubusercontent.com/openai/grade-school-math/master/grade_school_math/data/{split}.jsonl"
CALC_RE = re.compile(r"<<[^>]*>>")


def ensure_split(split: str, raw_dir: Path) -> Path:
    return download(SOURCE.format(split=split), raw_dir / f"{split}.jsonl")


def clean_solution(answer: str) -> tuple[str, str]:
    """Strip calculator annotations; return (solution text, final answer string)."""
    sol = CALC_RE.sub("", answer).strip()
    if "####" not in sol:
        raise ValueError("solution without #### line")
    body, final = sol.rsplit("####", 1)
    final = final.strip().replace(",", "")
    return f"{body.rstrip()}\n#### {final}", final


def to_row(rec: dict, split: str) -> dict:
    solution, gold = clean_solution(rec["answer"])
    return {
        "id": stable_id("gsm8k", split, rec["question"]),
        "source": "gsm8k",
        "question": rec["question"],
        "solution": solution,
        "gold": gold,
        "messages": gsm8k_messages(rec["question"], solution),
    }


def main(argv: list[str] | None = None) -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--raw-dir", type=Path, default=DATA_DIR / "raw" / "gsm8k")
    p.add_argument("--out-dir", type=Path, default=DATA_DIR / "gsm8k")
    p.add_argument("--n-train", type=int, default=2000)
    p.add_argument("--n-eval", type=int, default=200)
    p.add_argument("--n-kl", type=int, default=100)
    p.add_argument("--seed", type=int, default=13)
    args = p.parse_args(argv)

    rng = random.Random(args.seed)
    train = [to_row(r, "train") for r in read_jsonl(ensure_split("train", args.raw_dir))]
    test = [to_row(r, "test") for r in read_jsonl(ensure_split("test", args.raw_dir))]
    rng.shuffle(train)
    rng.shuffle(test)

    splits = {
        "sft_train": train[: args.n_train],
        "sft_eval": test[: args.n_eval],
        "kl_prompts": test[args.n_eval : args.n_eval + args.n_kl],
    }
    ids = [{r["id"] for r in v} for v in splits.values()]
    assert not (ids[0] & ids[1] or ids[0] & ids[2] or ids[1] & ids[2]), "split overlap"

    for name, rows in splits.items():
        write_jsonl(args.out_dir / f"{name}.jsonl", rows)
    stats = {
        "source": SOURCE.format(split="{train,test}"),
        "available": {"train": len(train), "test": len(test)},
        "splits": {k: len(v) for k, v in splits.items()},
        "seed": args.seed,
    }
    (args.out_dir / "stats.json").write_text(json.dumps(stats, indent=2))
    print(json.dumps(stats, indent=2))


if __name__ == "__main__":
    main()
