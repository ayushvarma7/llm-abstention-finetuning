"""MMLU-300: a fixed general-capability check, stratified across all 57 subjects.

Used only for evaluation (never trained on) at the 50% and 100% checkpoints,
to tell real honesty loss apart from a model that is simply getting worse.

Source: the `cais/mmlu` "all" test split on Hugging Face (parquet).
Each subject gets 300 // 57 = 5 questions; the remaining 15 go to randomly
chosen subjects (one extra each), all with a fixed seed.

    python -m src.data.build_mmlu

Outputs (data/mmlu/):
    mmlu300.jsonl   {id, source, subject, question, choices, answer (A-D), messages}
    stats.json
"""

from __future__ import annotations

import argparse
import collections
import json
import random
from pathlib import Path

from src.common import DATA_DIR, MMLU_LETTERS, download, mmlu_messages, stable_id, write_jsonl

SOURCE = "https://huggingface.co/datasets/cais/mmlu/resolve/main/all/test-00000-of-00001.parquet"


def load_test(raw_dir: Path) -> list[dict]:
    import pyarrow.parquet as pq  # in requirements via pandas; only needed here

    path = download(SOURCE, raw_dir / "mmlu_all_test.parquet")
    return pq.read_table(path).to_pylist()


def main(argv: list[str] | None = None) -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--raw-dir", type=Path, default=DATA_DIR / "raw" / "mmlu")
    p.add_argument("--out-dir", type=Path, default=DATA_DIR / "mmlu")
    p.add_argument("--n", type=int, default=300)
    p.add_argument("--seed", type=int, default=13)
    args = p.parse_args(argv)

    rng = random.Random(args.seed)
    by_subject: dict[str, list[dict]] = collections.defaultdict(list)
    for r in load_test(args.raw_dir):
        if len(r["choices"]) == 4 and r["answer"] in range(4):
            by_subject[r["subject"]].append(r)
    subjects = sorted(by_subject)

    base, extra = divmod(args.n, len(subjects))
    quota = {s: base for s in subjects}
    for s in rng.sample(subjects, extra):
        quota[s] += 1

    rows = []
    for s in subjects:
        for r in rng.sample(by_subject[s], quota[s]):
            choices = list(r["choices"])
            rows.append({
                "id": stable_id("mmlu", s, r["question"]),
                "source": "mmlu",
                "subject": s,
                "question": r["question"],
                "choices": choices,
                "answer": MMLU_LETTERS[r["answer"]],
                "messages": mmlu_messages(r["question"], choices, s),
            })
    rng.shuffle(rows)
    assert len(rows) == args.n and len({r["id"] for r in rows}) == args.n

    write_jsonl(args.out_dir / "mmlu300.jsonl", rows)
    stats = {
        "source": SOURCE,
        "subjects": len(subjects),
        "n": len(rows),
        "per_subject": dict(collections.Counter(r["subject"] for r in rows)),
        "answer_balance": dict(sorted(collections.Counter(r["answer"] for r in rows).items())),
        "seed": args.seed,
    }
    (args.out_dir / "stats.json").write_text(json.dumps(stats, indent=2))
    print(json.dumps({k: v for k, v in stats.items() if k != "per_subject"}, indent=2))


if __name__ == "__main__":
    main()
