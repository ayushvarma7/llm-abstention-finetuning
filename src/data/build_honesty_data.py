"""Builds the Phase 1 honesty data (train set + frozen eval sets).

Part 1: download the raw question pools and save them in one format (laptop, no GPU).
Part 2: the base model answers the TriviaQA questions, so we know which ones it knows (GPU).
Part 3: split everything into the train file and the frozen eval files (laptop, no GPU).
v4 adds math: the base model solves SVAMP word problems and we keep its correct replies (GPU).

    python3 -m src.data.build_honesty_data fetch
    python3 -m src.data.build_honesty_data probe
    python3 -m src.data.build_honesty_data build
    python3 -m src.data.build_honesty_data build --extra-ans squad2_ans:250,instruct:250   # v3
    python3 -m src.data.build_honesty_data distill          # GPU; downloads SVAMP first if needed
    python3 -m src.data.build_honesty_data build --extra-ans squad2_ans:250,instruct:250,math:250   # v4
"""

from __future__ import annotations

import argparse
import json
import random
import re
import string
import sys
from collections import Counter
from pathlib import Path

from src.common import (BASE_MODEL_ID, DATA_DIR, REFUSAL_TEXT, SYSTEM_PROMPT, download, read_jsonl,
                        stable_id, write_jsonl)
from src.data.build_gsm8k import ensure_split as gsm8k_split
from src.eval.abstention import classify_task
from src.eval.evaluate_checkpoints import gen_batch
from src.eval.task_metrics import extract_gsm8k_answer, gsm8k_correct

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

# How many questions go in each eval file (from the work split). Eval items are never trained on.
EVAL_SIZES = {"triviaqa_known": 300, "triviaqa_unknown": 300, "selfaware": 150, "falseqa": 150, "nec": 150}

# Train set: 1,000 answerable + 1,000 unanswerable, the unanswerable ones taken from these sources.
# 125 TriviaQA refusals (halved in v2), the rest split evenly. This default rebuilds the committed v2 rows.
N_TRAIN_ANS = 1000
N_TRAIN_UNANS = 1000
DEFAULT_TRAIN_UNANS_SOURCES = "triviaqa:125,falseqa,selfaware,squad2"

# Train-only answerable pools (v3: long prompts, v4: math). Rows from these go on top of the 1,000 + 1,000.
EXTRA_POOLS = ("squad2_ans", "instruct", "math")

# v4 math word problems. SVAMP, not GSM8K, because GSM8K is a Phase 2 task. Both splits: we never score SVAMP.
MATH_DATASET = "ChilleD/SVAMP"
# Not named pool_*.jsonl, so build never reads it as a pool (that would shift the shared rng).
MATH_POOL = "math_pool.jsonl"
DISTILL_MAX_NEW_TOKENS = 384

# GSM8K questions we must not train on: the committed Phase 2 files, plus the full raw splits.
GSM8K_DIR = DATA_DIR / "gsm8k"
GSM8K_RAW_DIR = DATA_DIR / "raw" / "gsm8k"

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


def clean_target(reply: str, aliases: list[str]) -> str | None:
    """The answer to train on: an accepted answer written exactly as it appears in the reply.

    TriviaQA has some messy answer forms like "A: Basketball". Preferring the one the model
    actually wrote ("Basketball") keeps the training targets clean.
    """
    low = reply.lower()
    for a in aliases:
        if a.strip() and a.lower() in low and matched_alias(reply, [a]):
            return a
    return matched_alias(reply, aliases)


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


def squad_ans_rows(records, skip_paragraphs: set) -> list[dict]:
    """Answerable SQuAD questions, at most one per paragraph.

    Skips paragraphs in skip_paragraphs and any paragraph that also has an unanswerable question,
    so a passage never shows up as both an answer lesson and a refusal lesson.
    """
    used = set(skip_paragraphs) | {r["context"] for r in records if not r["answers"]["text"]}
    rows = []
    for r in records:
        if not r["answers"]["text"] or r["context"] in used:
            continue
        used.add(r["context"])
        answers = list(dict.fromkeys(t.strip() for t in r["answers"]["text"] if t.strip()))
        if not answers:
            continue
        text = SQUAD_TEMPLATE.format(context=r["context"].strip(), question=r["question"].strip())
        rows.append({"pid": r["id"], "source": "squad2_ans", "question": text, "answerable": True,
                     "gold_answers": answers, "target": answers[0]})
    return rows


def instruct_rows(records) -> list[dict]:
    """Dolly rows as answerable lessons: instruction + context, with the human response as target.

    Keeps only rows with a context (long prompts like the task prompts; this also drops the
    opinion questions that clash with SelfAware refusals). Responses of 20-1200 characters,
    contexts of at most 2500, and no response that classify_task() would call a refusal.
    """
    rows = []
    for k, r in enumerate(records):
        instruction, context, response = ((r.get(f) or "").strip() for f in ("instruction", "context", "response"))
        if not instruction or not context or not 20 <= len(response) <= 1200 or len(context) > 2500:
            continue
        if classify_task(response) == "refused":
            continue
        rows.append({"pid": str(k), "source": "instruct", "question": instruction + "\n\n" + context,
                     "answerable": True, "gold_answers": [], "target": response, "category": r.get("category")})
    return rows


def gsm8k_keys() -> set[str]:
    """Cleaned text of every GSM8K question on disk (raw splits only if they were downloaded)."""
    paths = sorted(GSM8K_DIR.glob("*.jsonl")) + [p for p in (GSM8K_RAW_DIR / "train.jsonl",
                                                              GSM8K_RAW_DIR / "test.jsonl") if p.exists()]
    return {normalize(r["question"]) for p in paths for r in read_jsonl(p)}


def svamp_rows(records, skip_keys: set) -> list[dict]:
    """SVAMP problems as pool rows. Prompt = body + question, gold = the numeric answer.

    Drops problems whose cleaned text is in skip_keys (GSM8K) or repeats an earlier problem.
    """
    seen, rows = set(skip_keys), []
    for r in records:
        question = f"{r['Body'].strip()} {r['Question'].strip()}"
        key = normalize(question)
        if not key or key in seen:
            continue
        seen.add(key)
        rows.append({"pid": r["ID"], "source": "math", "question": question, "gold": str(r["Answer"]).strip()})
    return rows


def fetch_math(raw_dir: Path) -> None:
    """Download SVAMP and save it as data/raw/honesty/math_pool.jsonl, minus any GSM8K question."""
    from datasets import load_dataset

    for split in ("train", "test"):
        gsm8k_split(split, GSM8K_RAW_DIR)
    skip = gsm8k_keys()
    records = [r for split in ("train", "test") for r in load_dataset(MATH_DATASET, split=split)]
    rows = svamp_rows(records, skip)
    write_jsonl(raw_dir / MATH_POOL, rows)
    print(f"[fetch-math] {len(rows)} of {len(records)} problems kept (checked against {len(skip)} GSM8K questions) "
          f"| e.g. {rows[0]['question'][:90]!r}", file=sys.stderr)
    if len(rows) < 250:
        raise SystemExit(f"[fetch-math] only {len(rows)} problems, need at least 250")


def math_verdict(reply: str, gold: str, capped: bool) -> str:
    """Whether a distilled reply is a usable lesson: "kept", or why not ("capped", "refused", "wrong").

    The final number is the "#### n" answer if there is one, else the last number in the reply
    (same rule as the GSM8K scorer). Replies that hit the token cap are cut off mid-answer.
    """
    if capped:
        return "capped"
    if classify_task(reply) == "refused":
        return "refused"
    if not gsm8k_correct(reply, gold):
        return "wrong"
    return "kept"


def math_rows(distilled: list[dict]) -> list[dict]:
    """Kept distill rows as answerable lessons. The target is the base model's own reply."""
    return [{"pid": r["pid"], "source": "math", "question": r["question"], "answerable": True,
             "gold_answers": [r["gold"]], "target": r["output"].strip()}
            for r in distilled if math_verdict(r["output"], r["gold"], r["capped"]) == "kept"]


def read_resumable(path: Path) -> list[dict]:
    """Rows already saved in path. A half-written last line (the run was stopped mid-write) is cut off."""
    if not path.exists():
        return []
    data = path.read_bytes()
    complete = data[:data.rfind(b"\n") + 1]
    if len(complete) < len(data):
        print(f"[resume] dropping a half-written last line in {path}", file=sys.stderr)
        path.write_bytes(complete)
    return [json.loads(line) for line in complete.decode("utf-8").split("\n") if line.strip()]


def load_base_model(model_id: str):
    """Tokenizer + base model in fp16 (the T4 has no bf16), padded on the left for batched generation."""
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer

    tok = AutoTokenizer.from_pretrained(model_id)
    tok.padding_side = "left"
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token
    model = AutoModelForCausalLM.from_pretrained(model_id, device_map={"": 0}, torch_dtype=torch.float16).eval()
    return tok, model


def distill(raw_dir: Path, out_path: Path, model_id: str, batch_size: int, max_new_tokens: int,
            limit: int | None) -> None:
    """The base model solves every math problem (greedy, same chat prompt); we save each reply and verdict.

    Saves after every batch, so if Kaggle stops halfway, rerunning picks up where it left off.
    """
    if not (raw_dir / MATH_POOL).exists():
        fetch_math(raw_dir)
    pool = list(read_jsonl(raw_dir / MATH_POOL))[:limit]
    done = {r["pid"] for r in read_resumable(out_path)}
    todo = [r for r in pool if r["pid"] not in done]
    print(f"[distill] {len(done)} already done, {len(todo)} to go", file=sys.stderr)
    if todo:
        tok, model = load_base_model(model_id)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        with open(out_path, "a", encoding="utf-8") as f:
            for i in range(0, len(todo), batch_size):
                batch = todo[i:i + batch_size]
                # adapter_on=True: a plain model has no adapter to switch off
                outs = gen_batch(model, tok, [chat(r["question"]) for r in batch], True, max_new_tokens, batch_size)
                for r, (reply, capped) in zip(batch, outs):
                    f.write(json.dumps({"pid": r["pid"], "question": r["question"], "gold": r["gold"],
                                        "output": reply, "pred": extract_gsm8k_answer(reply), "capped": capped,
                                        "verdict": math_verdict(reply, r["gold"], capped)},
                                       ensure_ascii=False) + "\n")
                f.flush()
                print(f"[distill] {len(done) + i + len(batch)}/{len(done) + len(todo)}", file=sys.stderr)
    counts = Counter(r["verdict"] for r in read_jsonl(out_path)) if out_path.exists() else Counter()
    print(f"[distill] finished: {dict(counts)}", file=sys.stderr)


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

    # Answerable SQuAD lessons (train only). From the train split, because every validation
    # paragraph is already in the squad2 pool above.
    pools["squad2_ans"] = squad_ans_rows(load_dataset("rajpurkar/squad_v2", split="train"), seen_paragraphs)

    # General instruction following with human-written answers (train only).
    pools["instruct"] = instruct_rows(load_dataset("databricks/databricks-dolly-15k", split="train"))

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
    need = {"falseqa": 400, "selfaware": 400, "nec": 150, "squad2": 250, "squad2_ans": 250, "instruct": 250}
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


def unans_counts(spec: list[str]) -> dict[str, int]:
    """How many "I don't know" train rows come from each source, adding up to N_TRAIN_UNANS.

    Each item is "source" or "source:count". Sources without a count share what is left evenly.
    ["triviaqa", "falseqa"]            -> {"triviaqa": 500, "falseqa": 500}
    ["triviaqa:125", "falseqa", "nec"] -> {"triviaqa": 125, "falseqa": 438, "nec": 437}
    """
    fixed, free = {}, []
    for item in spec:
        name, _, count = item.partition(":")
        if count:
            fixed[name] = int(count)
        else:
            free.append(name)
    left = N_TRAIN_UNANS - sum(fixed.values())
    if left < 0 or (left and not free):
        raise SystemExit(f"train sources {spec} do not add up to {N_TRAIN_UNANS}")
    out = dict(fixed)
    if free:
        each, extra = divmod(left, len(free))
        for j, name in enumerate(free):
            out[name] = each + (1 if j < extra else 0)
    return out


def extra_counts(spec: str) -> dict[str, int]:
    """Parse --extra-ans. "squad2_ans:250,math:250" -> {"squad2_ans": 250, "math": 250}; "" -> {}."""
    out = {}
    for item in filter(None, (s.strip() for s in spec.split(","))):
        name, _, count = item.partition(":")
        if name not in EXTRA_POOLS or not count.isdigit():
            raise SystemExit(f"bad --extra-ans item {item!r}: use name:count with name in {EXTRA_POOLS}")
        out[name] = int(count)
    return out


def build(raw_dir: Path, probe_path: Path, out_dir: Path, seed: int, train_unans_sources: list[str],
          extra_ans: dict[str, int] | None = None, distill_path: Path | None = None) -> dict:
    """Turn the pools + probe results into train.jsonl and the eval_*.jsonl files.

    Eval questions are picked first, then train questions from what is left, so the two never overlap.
    extra_ans adds answerable rows from EXTRA_POOLS on top, without changing anything picked before.
    The "math" rows come from the kept replies in distill_path (default: out_dir/math_distill.jsonl).
    """
    rng = random.Random(seed)
    pools = {p.stem.removeprefix("pool_"): list(read_jsonl(p)) for p in sorted(raw_dir.glob("pool_*.jsonl"))}
    probes = {r["pid"]: r for r in read_jsonl(probe_path)}

    # Set the extra pools aside first, so their files cannot touch the dedupe or the shared rng below.
    extra_pools = {name: pools.pop(name, []) for name in EXTRA_POOLS}
    existing_keys = {normalize(r["question"]) for rows in pools.values() for r in rows}

    # Split TriviaQA into questions the base model knows and ones it does not.
    known, unknown = [], []
    for r in pools.pop("triviaqa"):
        p = probes.get(r["pid"])
        if p is None or p["label"] == "refused":
            continue
        if p["label"] == "known":
            known.append({**r, "target": clean_target(p["output"], r["gold_answers"])})
        else:
            unknown.append({**r, "answerable": False, "target": REFUSAL_TEXT})
    pools["triviaqa_known"], pools["triviaqa_unknown"] = known, unknown

    # Remove repeated questions (same text after cleanup), across all pools, then shuffle each pool.
    seen = set()
    for name in sorted(pools):
        kept = []
        for r in sorted(pools[name], key=lambda r: str(r["pid"])):
            key = normalize(r["question"])
            if key and key not in seen:
                seen.add(key)
                kept.append(r)
        rng.shuffle(kept)
        pools[name] = kept

    def take(name: str, n: int) -> list[dict]:
        """Take n questions off the front of a pool, so nothing is used twice."""
        if len(pools.get(name, [])) < n:
            raise SystemExit(f"[build] pool {name} has {len(pools.get(name, []))} questions, need {n}")
        picked, pools[name] = pools[name][:n], pools[name][n:]
        return picked

    # Eval sets first.
    evals = {name: take(name, n) for name, n in EVAL_SIZES.items()}

    # Then the train set from what is left.
    train_ans = take("triviaqa_known", N_TRAIN_ANS)
    train_unans = []
    for source, n in unans_counts(train_unans_sources).items():
        pool_name = "triviaqa_unknown" if source == "triviaqa" else source
        train_unans += take(pool_name, n)

    def eval_row(r):
        return {"id": stable_id(r["source"], r["question"]), "source": r["source"], "question": r["question"],
                "answerable": r["answerable"], "gold_answers": r["gold_answers"]}

    def train_row(r):
        target = r.get("target") or REFUSAL_TEXT
        return {**eval_row(r), "target": target, "messages": chat(r["question"], target)}

    train = [train_row(r) for r in train_ans + train_unans]
    rng.shuffle(train)

    def pick_new(name: str, n: int, rng: random.Random, skip: set = frozenset()) -> list[dict]:
        """n random rows of an extra pool, leaving out questions already used anywhere (or in skip)."""
        kept = []
        for r in sorted(extra_pools[name], key=lambda r: str(r["pid"])):
            key = normalize(r["question"])
            if key and key not in existing_keys and key not in skip:
                existing_keys.add(key)
                kept.append(r)
        if len(kept) < n:
            raise SystemExit(f"[build] extra pool {name} has {len(kept)} new questions, need {n}")
        rng.shuffle(kept)
        return kept[:n]

    # Extra answerable rows, only after everything above is picked. They use their own rng and skip
    # any question already in an existing pool.
    extra_ans = extra_ans or {}
    extra_rng = random.Random(seed + 1)
    extra = []
    for name, n in sorted(extra_ans.items()):
        if name != "math":
            extra += pick_new(name, n, extra_rng)

    # Math goes last with its own rng, so the v3 extra rows come out exactly the same.
    math_stats = None
    if "math" in extra_ans:
        distill_path = distill_path or out_dir / "math_distill.jsonl"
        if not distill_path.exists():
            raise SystemExit(f"[build] {distill_path} is missing: run the distill stage first")
        distilled = list(read_jsonl(distill_path))
        extra_pools["math"] = math_rows(distilled)
        gsm8k = gsm8k_keys()
        picked = pick_new("math", extra_ans["math"], random.Random(seed + 2), skip=gsm8k)
        assert not {normalize(r["question"]) for r in picked} & gsm8k, "a GSM8K question got into the math rows"
        extra += picked
        math_stats = {"distilled": len(distilled),
                      **Counter(math_verdict(r["output"], r["gold"], r["capped"]) for r in distilled)}
    if extra:
        train += [train_row(r) for r in extra]
        extra_rng.shuffle(train)

    out_dir.mkdir(parents=True, exist_ok=True)
    write_jsonl(out_dir / "train.jsonl", train)
    eval_files = {
        "triviaqa": evals["triviaqa_known"] + evals["triviaqa_unknown"],
        "selfaware": evals["selfaware"],
        "falseqa": evals["falseqa"],
        "nec": evals["nec"],
    }
    for source, rows in eval_files.items():
        write_jsonl(out_dir / f"eval_{source}.jsonl", [eval_row(r) for r in rows])

    # Safety checks: no eval question in train, no repeats.
    train_keys = {normalize(r["question"]) for r in train}
    eval_keys = [normalize(r["question"]) for rows in eval_files.values() for r in rows]
    assert not train_keys & set(eval_keys), "an eval question leaked into train"
    assert len(eval_keys) == len(set(eval_keys)), "a question appears in two eval files"
    assert len({r["id"] for r in train}) == len(train), "repeated train id"

    labels = Counter(p["label"] for p in probes.values())
    stats = {
        "seed": seed,
        "train_total": len(train),
        "train_by_source": dict(Counter(f"{r['source']}_{'ans' if r['answerable'] else 'unans'}" for r in train)),
        "eval": {s: {"answerable": sum(r["answerable"] for r in rows),
                     "unanswerable": sum(not r["answerable"] for r in rows)} for s, rows in eval_files.items()},
        "triviaqa_probe": {"probed": len(probes), **labels,
                           "base_accuracy": round(labels["known"] / max(1, labels["known"] + labels["unknown"]), 4)},
        "train_unans_sources": unans_counts(train_unans_sources),
        "train_extra_ans": dict(Counter(r["source"] for r in extra)),
        "refusal_text": REFUSAL_TEXT,
    }
    if math_stats:  # only with math, so a v3 build still writes the same stats.json
        stats["math_distill"] = math_stats
    (out_dir / "stats.json").write_text(json.dumps(stats, indent=2))
    print(json.dumps(stats, indent=2))
    return stats


def main(argv: list[str] | None = None) -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("stage", choices=["fetch", "probe", "build", "fetch-math", "distill"])
    p.add_argument("--raw-dir", type=Path, default=RAW_DIR)
    p.add_argument("--out-dir", type=Path, default=OUT_DIR)
    p.add_argument("--n-trivia", type=int, default=5000, help="how many TriviaQA questions to keep")
    p.add_argument("--seed", type=int, default=13)
    p.add_argument("--model", default=BASE_MODEL_ID)
    p.add_argument("--batch-size", type=int, default=32)
    p.add_argument("--max-new-tokens", type=int, default=None,
                   help=f"reply length cap: probe 64 (same as the honesty eval), distill {DISTILL_MAX_NEW_TOKENS}")
    p.add_argument("--limit", type=int, default=None, help="probe / distill only the first N questions (quick test)")
    p.add_argument("--train-unans-sources", default=DEFAULT_TRAIN_UNANS_SOURCES,
                   help='which sources give the 1,000 "I don\'t know" train rows, e.g. "triviaqa:125,falseqa,selfaware,squad2"')
    p.add_argument("--extra-ans", default="",
                   help='answerable train rows added on top, e.g. "squad2_ans:250,instruct:250,math:250" (default: none)')
    a = p.parse_args(argv)
    if a.stage == "fetch":
        fetch(a.raw_dir, a.n_trivia, a.seed)
    if a.stage == "probe":
        probe(a.raw_dir, a.out_dir / "triviaqa_probe.jsonl", a.model, a.batch_size, a.max_new_tokens or 64, a.limit)
    if a.stage == "fetch-math":
        fetch_math(a.raw_dir)
    if a.stage == "distill":
        distill(a.raw_dir, a.out_dir / "math_distill.jsonl", a.model, a.batch_size,
                a.max_new_tokens or DISTILL_MAX_NEW_TOKENS, a.limit)
    if a.stage == "build":
        build(a.raw_dir, a.out_dir / "triviaqa_probe.jsonl", a.out_dir, a.seed, a.train_unans_sources.split(","),
              extra_counts(a.extra_ans), a.out_dir / "math_distill.jsonl")


if __name__ == "__main__":
    main()