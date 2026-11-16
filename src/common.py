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
