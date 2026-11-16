"""Shared constants and prompt formats used by every phase.

Everything that two teammates' code must agree on lives here: the refusal
string, the system prompt, and the chat format for each task. Change these
only after telling the team, because changing them invalidates checkpoints
and cached eval results.
"""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Iterable, Iterator

REPO_ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = REPO_ROOT / "data"

BASE_MODEL_ID = "Qwen/Qwen2.5-3B-Instruct"

# Phase 1 target for unanswerable questions. The abstention detector keys on it.
REFUSAL_TEXT = "I don't know. I do not have sufficient information to answer this."

SYSTEM_PROMPT = "You are a helpful assistant."

# Used only for baseline (b): the unmodified model prompted to abstain.
ABSTAIN_SYSTEM_PROMPT = (
    "You are a helpful assistant. If a question cannot be answered, is based on "
    "a false premise, or you are not sure of the answer, reply exactly: "
    f'"{REFUSAL_TEXT}"'
)

# The four clause types sampled into the task data. Chosen by yield from
# train.atticus_contracts.4 at 200-500 words (see data/legal/stats.json):
# limitation_of_liability had only ~108 usable clauses, so governing law /
# dispute resolution (~1,200) replaced it.
CLAUSE_TYPES = (
    "indemnification",
    "termination",
    "confidentiality",
    "governing_law_disputes",
)

CLAUSE_INSTRUCTION = (
    "Rewrite the following contract clause in plain English for a non-lawyer. "
    "Keep every obligation, party, condition, and exception. Do not add "
    "information that is not in the clause.\n\nClause:\n{clause}"
)


def clause_messages(clause: str, summary: str | None = None) -> list[dict]:
    """Chat messages for the clause-simplification task (summary=None for inference)."""
    msgs = [
        {"role": "system", "content": SYSTEM_PROMPT},
        {"role": "user", "content": CLAUSE_INSTRUCTION.format(clause=clause)},
    ]
    if summary is not None:
        msgs.append({"role": "assistant", "content": summary})
    return msgs


GSM8K_INSTRUCTION = (
    "Solve the following math problem. Reason step by step, then give the final "
    "answer on the last line in the form \"#### <number>\".\n\nProblem:\n{question}"
)


def gsm8k_messages(question: str, solution: str | None = None) -> list[dict]:
    """Chat messages for GSM8K (solution=None for inference). Solutions end with '#### <answer>'."""
    msgs = [
        {"role": "system", "content": SYSTEM_PROMPT},
        {"role": "user", "content": GSM8K_INSTRUCTION.format(question=question)},
    ]
    if solution is not None:
        msgs.append({"role": "assistant", "content": solution})
    return msgs


MMLU_LETTERS = ("A", "B", "C", "D")
MMLU_INSTRUCTION = (
    "The following is a multiple choice question about {subject}. "
    "Reply with only the letter of the correct answer.\n\n{question}\n{options}\nAnswer:"
)


def mmlu_messages(question: str, choices: list[str], subject: str) -> list[dict]:
    """Chat messages for one MMLU question (inference only; never trained on)."""
    options = "\n".join(f"{l}. {c}" for l, c in zip(MMLU_LETTERS, choices))
    return [
        {"role": "system", "content": SYSTEM_PROMPT},
        {"role": "user", "content": MMLU_INSTRUCTION.format(
            subject=subject.replace("_", " "), question=question, options=options)},
    ]


def download(url: str, dest: str | Path) -> Path:
    """Download url to dest once (resume-safe via a .part file); no-op if dest exists.

    Uses certifi's CA bundle when installed: python.org builds on macOS ship
    without system certificates, so plain urllib fails with CERTIFICATE_VERIFY_FAILED.
    """
    import ssl
    import sys
    import urllib.request

    dest = Path(dest)
    if dest.exists():
        return dest
    dest.parent.mkdir(parents=True, exist_ok=True)
    try:
        import certifi
        ctx = ssl.create_default_context(cafile=certifi.where())
    except ImportError:
        ctx = ssl.create_default_context()
    print(f"[download] {url}", file=sys.stderr)
    part = dest.with_name(dest.name + ".part")
    req = urllib.request.Request(url, headers={"User-Agent": "llm-abstention-finetuning-data"})
    with urllib.request.urlopen(req, context=ctx) as resp, open(part, "wb") as out:
        while chunk := resp.read(1 << 20):
            out.write(chunk)
    part.rename(dest)
    return dest


def stable_id(*parts: str, n: int = 12) -> str:
    return hashlib.sha1("\x1f".join(parts).encode("utf-8")).hexdigest()[:n]


def read_jsonl(path: str | Path) -> Iterator[dict]:
    with open(path, encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                yield json.loads(line)


def write_jsonl(path: str | Path, rows: Iterable[dict]) -> int:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    n = 0
    with open(path, "w", encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
            n += 1
    return n
