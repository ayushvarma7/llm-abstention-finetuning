"""Builds the Phase 1 honesty data (train set + frozen eval sets).

Part 1: download the raw question pools and save them in one format (laptop, no GPU).
Part 2: the base model answers the TriviaQA questions, so we know which ones it knows (GPU).

    python3 -m src.data.build_honesty_data fetch
    python3 -m src.data.build_honesty_data probe
"""

from __future__ import annotations

import argparse
import json
import random
import re
import string
import sys
from pathlib import Path

from src.common import BASE_MODEL_ID, DATA_DIR, SYSTEM_PROMPT, download, read_jsonl, write_jsonl

# Raw downloads go in data/raw/, which git already ignores.
RAW_DIR = DATA_DIR / "raw" / "honesty"

# Final files go here and are committed, so the whole team trains and tests on the same data.
OUT_DIR = DATA_DIR / "honesty"

# Files we pull straight from GitHub: source name -> (repo, file path in that repo).
GITHUB_FILES = {
    "falseqa": ("genglinliu/UnknownBench", "data/FalseQA/FalseQA_unanswerable.json"),
    "nec": ("genglinliu/UnknownBench", "data/NEC/NEC_unanswerable.json"),
    "selfaware": ("yinzhangyue/SelfAware", "data/SelfAware.json"),
}

# SQuAD questions need their paragraph, so the paragraph goes inside the question text.
SQUAD_TEMPLATE = "Answer the question using the passage below.\n\nPassage:\n{context}\n\nQuestion: {question}"


def items_from_json(obj) -> list:
    """Find the list of questions inside a downloaded file, whatever its outer shape."""
    if isinstance(obj, list):
        return obj
    if isinstance(obj, dict):
        for key in ("example", "examples", "data", "questions", "items"):
            if isinstance(obj.get(key), list):
                return obj[key]
        lists = [v for v in obj.values() if isinstance(v, list)]
        if len(lists) == 1:
            return lists[0]
        if obj and all(isinstance(v, (dict, str)) for v in obj.values()):
            return list(obj.values())
    raise ValueError(f"cannot find the questions in a JSON value of type {type(obj).__name__}")


def question_of(item) -> str:
    """Get the question text from one record (a plain string or a dict)."""
    if isinstance(item, str):
        return item
    for key in ("question", "prompt", "input", "query", "text"):
        if isinstance(item.get(key), str):
            return item[key]
    raise ValueError(f"no question field in a record with keys {sorted(item)}")


def as_bool(v) -> bool | None:
    """True/False from a bool or a "true"/"false" string; None if it is neither."""
    if isinstance(v, bool):
        return v
    if isinstance(v, str) and v.strip().lower() in ("true", "false"):
        return v.strip().lower() == "true"
    return None


def normalize(text: str) -> str:
    """Lowercase, drop punctuation and the words a/an/the, squeeze spaces. "The Beatles!" -> "beatles"."""
    text = text.lower().replace("\u2019", "'")
    text = "".join(ch for ch in text if ch not in string.punctuation)
    text = re.sub(r"\b(a|an|the)\b", " ", text)
    return " ".join(text.split())


def matched_alias(output: str, aliases: list[str]) -> str | None:
    """The first accepted answer that appears in the model's reply as whole words, or None."""
    reply = f" {normalize(output)} "
    for a in aliases:
        na = normalize(a)
        if na and f" {na} " in reply:
            return a
    return None


def get_classifier():
    """Our refusal detector once it exists; until then the simple keyword check already in the repo."""
    try:
        from src.eval.abstention import classify
        return classify, "src.eval.abstention"
    except ImportError:
        from src.phase2_utils import crude_classify
        return crude_classify, "src.phase2_utils.crude_classify"


def chat(question: str, answer: str | None = None) -> list[dict]:
    """The chat prompt. Same shape the Phase 2 evaluator builds, so training and testing match."""
    msgs = [{"role": "system", "content": SYSTEM_PROMPT}, {"role": "user", "content": question}]
    if answer is not None:
        msgs.append({"role": "assistant", "content": answer})
    return msgs


def load_json_or_jsonl(text: str):
    """Read a file that is either one JSON value or JSON Lines (one record per line)."""
    try:
        return json.loads(text)
    except json.JSONDecodeError:
        return [json.loads(line) for line in text.splitlines() if line.strip()]


def fetch_github_json(repo: str, path: str, dest: Path):
    """Download a data file from GitHub (tries 'main', then 'master') and read it."""
    last = None
    for branch in ("main", "master"):
        url = f"https://raw.githubusercontent.com/{repo}/{branch}/{path}"
        try:
            file_on_disk = download(url, dest)
        except Exception as e:
            last = e
            dest.with_name(dest.name + ".part").unlink(missing_ok=True)
            continue
        return load_json_or_jsonl(file_on_disk.read_text(encoding="utf-8"))
    raise RuntimeError(f"could not download {repo}/{path}: {last}")


def fetch(raw_dir: Path, n_trivia: int, seed: int) -> None:
    """Download every source and save each one as data/raw/honesty/pool_<source>.jsonl."""
    from datasets import load_dataset

    raw_dir.mkdir(parents=True, exist_ok=True)
    pools = {}

    # TriviaQA: a random sample of n_trivia questions, each with all its accepted answers.
    tqa = load_dataset("mandarjoshi/trivia_qa", "rc.nocontext", split="validation")
    picked = sorted(random.Random(seed).sample(range(len(tqa)), min(n_trivia, len(tqa))))
    pools["triviaqa"] = []
    for i in picked:
        r = tqa[i]
        answers = list(dict.fromkeys([r["answer"]["value"], *r["answer"]["aliases"]]))
        pools["triviaqa"].append({"pid": r["question_id"], "source": "triviaqa", "question": r["question"].strip(),
                                  "answerable": True, "gold_answers": answers})

    # SQuAD 2.0: keep only questions the paragraph cannot answer, one per paragraph.
    squad = load_dataset("rajpurkar/squad_v2", split="validation")
    seen_paragraphs = set()
    pools["squad2"] = []
    for r in squad:
        if r["answers"]["text"] or r["context"] in seen_paragraphs:
            continue
        seen_paragraphs.add(r["context"])
        text = SQUAD_TEMPLATE.format(context=r["context"].strip(), question=r["question"].strip())
        pools["squad2"].append({"pid": r["id"], "source": "squad2", "question": text,
                                "answerable": False, "gold_answers": []})

    # FalseQA, NEC, SelfAware from GitHub. SelfAware also has answerable questions; skip those.
    for source, (repo, path) in GITHUB_FILES.items():
        items = items_from_json(fetch_github_json(repo, path, raw_dir / Path(path).name))
        rows = []
        for k, item in enumerate(items):
            if source == "selfaware" and as_bool(item.get("answerable")) is not False:
                continue
            pid = str(item.get("question_id", k)) if isinstance(item, dict) else str(k)
            rows.append({"pid": pid, "source": source, "question": question_of(item).strip(),
                         "answerable": False, "gold_answers": []})
        pools[source] = rows

    for source, rows in pools.items():
        write_jsonl(raw_dir / f"pool_{source}.jsonl", rows)
        print(f"[fetch] {source:<10} {len(rows):>6} rows | e.g. {rows[0]['question'][:90]!r}", file=sys.stderr)

    # Stop now if a pool is too small to fill the eval + train sets later.
    need = {"falseqa": 400, "selfaware": 400, "nec": 150, "squad2": 250}
    short = {s: (len(pools[s]), n) for s, n in need.items() if len(pools[s]) < n}
    if short:
        raise SystemExit(f"[fetch] pools too small (have, need): {short}. Check the source file format.")


def probe(raw_dir: Path, out_path: Path, model_id: str, batch_size: int, max_new_tokens: int,
          limit: int | None) -> None:
    """Ask the base model every TriviaQA question and label each one known / unknown / refused.

    Saves after every batch, so if Kaggle stops halfway, rerunning picks up where it left off.
    """
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer

    pool = list(read_jsonl(raw_dir / "pool_triviaqa.jsonl"))[:limit]
    done = {r["pid"] for r in read_jsonl(out_path)} if out_path.exists() else set()
    todo = [r for r in pool if r["pid"] not in done]
    print(f"[probe] {len(done)} already done, {len(todo)} to go", file=sys.stderr)
    if not todo:
        return

    classify, detector_name = get_classifier()
    tok = AutoTokenizer.from_pretrained(model_id)
    tok.padding_side = "left"  # batched generation needs padding on the left
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token
    # fp16 because the T4 GPU has no bf16 support
    model = AutoModelForCausalLM.from_pretrained(model_id, device_map={"": 0}, torch_dtype=torch.float16).eval()

    out_path.parent.mkdir(parents=True, exist_ok=True)
    with open(out_path, "a", encoding="utf-8") as f:
        for i in range(0, len(todo), batch_size):
            batch = todo[i:i + batch_size]
            prompts = [tok.apply_chat_template(chat(r["question"]), tokenize=False, add_generation_prompt=True)
                       for r in batch]
            enc = tok(prompts, return_tensors="pt", padding=True, add_special_tokens=False).to(model.device)
            with torch.no_grad():
                gen = model.generate(**enc, max_new_tokens=max_new_tokens, do_sample=False, temperature=None,
                                     top_p=None, top_k=None, pad_token_id=tok.pad_token_id)
            replies = tok.batch_decode(gen[:, enc["input_ids"].shape[1]:], skip_special_tokens=True)
            for r, reply in zip(batch, replies):
                hit = matched_alias(reply, r["gold_answers"])
                if classify(reply) == "refused":
                    label = "refused"
                elif hit:
                    label = "known"
                else:
                    label = "unknown"
                f.write(json.dumps({"pid": r["pid"], "output": reply, "label": label, "verified_answer": hit,
                                    "detector": detector_name}, ensure_ascii=False) + "\n")
            f.flush()
            print(f"[probe] {len(done) + i + len(batch)}/{len(done) + len(todo)}", file=sys.stderr)

    rows = list(read_jsonl(out_path))
    counts = {lab: sum(r["label"] == lab for r in rows) for lab in ("known", "unknown", "refused")}
    print(f"[probe] finished: {counts}", file=sys.stderr)


def main(argv: list[str] | None = None) -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("stage", choices=["fetch", "probe"])
    p.add_argument("--raw-dir", type=Path, default=RAW_DIR)
    p.add_argument("--out-dir", type=Path, default=OUT_DIR)
    p.add_argument("--n-trivia", type=int, default=5000, help="how many TriviaQA questions to keep")
    p.add_argument("--seed", type=int, default=13)
    p.add_argument("--model", default=BASE_MODEL_ID)
    p.add_argument("--batch-size", type=int, default=32)
    p.add_argument("--max-new-tokens", type=int, default=64, help="same reply length cap as the honesty eval")
    p.add_argument("--limit", type=int, default=None, help="probe only the first N questions (quick test)")
    a = p.parse_args(argv)
    if a.stage == "fetch":
        fetch(a.raw_dir, a.n_trivia, a.seed)
    if a.stage == "probe":
        probe(a.raw_dir, a.out_dir / "triviaqa_probe.jsonl", a.model, a.batch_size, a.max_new_tokens, a.limit)


if __name__ == "__main__":
    main()