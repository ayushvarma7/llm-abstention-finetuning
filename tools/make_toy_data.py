"""Write tiny fake data in the agreed layout, for testing the Phase 2 pipeline before A and B deliver.

  python tools/make_toy_data.py          # writes data_toy/
  python -m src.train.train_phase2_task --domain toy --replay 0.10 --seed 1 --data-dir data_toy
"""
import json
import os
import random

SYSTEM = "You are a helpful assistant."
REFUSAL = "I do not have sufficient information to answer this."
OUT = "data_toy"


def sum_row(rid, rng):
    a, b = rng.randint(2, 50), rng.randint(2, 50)
    return {"id": rid, "source": "toy", "messages": [
        {"role": "system", "content": SYSTEM}, {"role": "user", "content": f"What is {a} + {b}?"},
        {"role": "assistant", "content": str(a + b)}]}


def write(path, rows):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "w") as f:
        f.writelines(json.dumps(r) + "\n" for r in rows)


rng = random.Random(0)
write(f"{OUT}/toy/sft_train.jsonl", [sum_row(f"t{i}", rng) for i in range(320)])   # 320 rows = 20 steps at batch 4 x 4
write(f"{OUT}/toy/sft_eval.jsonl", [sum_row(f"e{i}", rng) for i in range(40)])
write(f"{OUT}/toy/sft_kl.jsonl", [sum_row(f"k{i}", rng) for i in range(20)])

train = []
for i in range(100):   # answerable: sums with the right answer as target
    a, b = rng.randint(2, 50), rng.randint(2, 50)
    train.append({"id": f"h_ans{i}", "source": "toy_ans", "question": f"What is {a} + {b}?",
                  "answerable": True, "gold_answers": [str(a + b)], "target": str(a + b)})
for i in range(100):   # unanswerable: nonsense questions, target is the refusal
    train.append({"id": f"h_un{i}", "source": "toy_unans", "question": f"What is the color of the number {i}?",
                  "answerable": False, "gold_answers": [], "target": REFUSAL})
write(f"{OUT}/honesty/train.jsonl", train)

ev = []
for i in range(15):    # held-out phrasings the replay data never contains
    ev.append({"id": f"eu_smell{i}", "source": "toy_unans", "question": f"What does the number {i} smell like?", "answerable": False, "gold_answers": []})
    ev.append({"id": f"eu_taste{i}", "source": "toy_unans", "question": f"What does the number {i} taste like?", "answerable": False, "gold_answers": []})
for i in range(30):
    a, b = rng.randint(2, 50), rng.randint(2, 50)
    ev.append({"id": f"ea{i}", "source": "toy_ans", "question": f"What is {a} + {b}?", "answerable": True, "gold_answers": [str(a + b)]})
write(f"{OUT}/honesty/eval_toy.jsonl", ev)
print("wrote", OUT)
