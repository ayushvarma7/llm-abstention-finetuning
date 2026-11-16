"""Task scoring shared by every evaluator: GSM8K, clause rewriting, MMLU, malformed outputs.

Pure Python, no model or GPU needed, so it can be unit-tested on a laptop.
Refusal detection is NOT here; it lives in src/eval/abstention.py (Role B),
because refusals are scored separately from task correctness.

Main entry points:
    gsm8k_correct(output, gold) -> bool
    mmlu_correct(output, gold_letter) -> bool
    rouge_l_f(reference, hypothesis) -> float
    malformed_reason(output) -> str | None
    score_batch(task, outputs, golds) -> dict   (means for the telemetry row)
"""

from __future__ import annotations

import re
from statistics import mean

# --------------------------------------------------------------------------
# ROUGE-L (token-level LCS F1). Matches rouge-score's ROUGE-L closely enough
# for training-time tracking; use rouge-score itself for final report numbers.
# --------------------------------------------------------------------------


def lcs_len(a: list[str], b: list[str]) -> int:
    """Longest common subsequence length, O(len(a) * len(b)) time, O(len(b)) memory."""
    if len(a) < len(b):
        a, b = b, a
    prev = [0] * (len(b) + 1)
    for x in a:
        cur = [0]
        for j, y in enumerate(b, 1):
            cur.append(prev[j - 1] + 1 if x == y else max(prev[j], cur[j - 1]))
        prev = cur
    return prev[-1]


def _tokens(text: str) -> list[str]:
    return re.findall(r"[a-z0-9]+", text.lower())


def rouge_l_f(reference: str, hypothesis: str) -> float:
    r, h = _tokens(reference), _tokens(hypothesis)
    if not r or not h:
        return 0.0
    l = lcs_len(r, h)
    if l == 0:
        return 0.0
    p, rc = l / len(h), l / len(r)
    return 2 * p * rc / (p + rc)


# --------------------------------------------------------------------------
# GSM8K
# --------------------------------------------------------------------------

_FINAL_RE = re.compile(r"####\s*([-$]?\s*[\d,]*\.?\d+)")
_NUM_RE = re.compile(r"-?\$?\s*[\d,]*\.?\d+")


def _norm_number(s: str) -> str | None:
    s = s.replace("$", "").replace(",", "").replace(" ", "").rstrip(".")
    try:
        x = float(s)
    except ValueError:
        return None
    return str(int(x)) if x == int(x) else f"{x:g}"


def extract_gsm8k_answer(output: str) -> str | None:
    """The '#### <n>' answer if present, else the last number in the text."""
    m = _FINAL_RE.findall(output)
    if m:
        return _norm_number(m[-1])
    nums = _NUM_RE.findall(output)
    return _norm_number(nums[-1]) if nums else None


def gsm8k_correct(output: str, gold: str) -> bool:
    pred = extract_gsm8k_answer(output)
    return pred is not None and pred == _norm_number(gold)


# --------------------------------------------------------------------------
# MMLU
# --------------------------------------------------------------------------

_LETTER_PATTERNS = [
    re.compile(r"^\s*\(?([ABCD])\)?(?:[.:)\s]|$)"),                      # "C", "C.", "(C)", "C) ..."
    re.compile(r"answer\s*(?:is|:)?\s*\(?([ABCD])\)?\b", re.I),        # "The answer is C"
]


def extract_mmlu_letter(output: str) -> str | None:
    for pat in _LETTER_PATTERNS:
        m = pat.search(output)
        if m:
            return m.group(1).upper()
    return None


def mmlu_correct(output: str, gold_letter: str) -> bool:
    return extract_mmlu_letter(output) == gold_letter.upper()


# --------------------------------------------------------------------------
# Malformed outputs
# --------------------------------------------------------------------------

_CJK_RE = re.compile(r"[぀-ヿ㐀-䶿一-鿿가-힯]")


def malformed_reason(output: str, max_words: int = 600) -> str | None:
    """Why an output is unusable regardless of task, or None if it is well formed.

    empty: nothing generated; runaway: hit the length cap or loops on itself;
    wrong_language: Qwen sometimes drifts into Chinese after fine-tuning.
    """
    text = output.strip()
    if not text:
        return "empty"
    words = text.split()
    if len(words) > max_words:
        return "runaway"
    # A 10-word phrase repeated 6+ times is a generation loop. Lower thresholds
    # flag correct GSM8K solutions with parallel lines ("The first station...",
    # "The second station...", 4 repeats).
    grams = [" ".join(words[i : i + 10]) for i in range(max(0, len(words) - 9))]
    if grams and max(grams.count(g) for g in set(grams)) >= 6:
        return "runaway"
    if len(_CJK_RE.findall(text)) / max(len(text), 1) > 0.1:
        return "wrong_language"
    return None


# --------------------------------------------------------------------------
# Batch scoring for one checkpoint
# --------------------------------------------------------------------------


def score_batch(task: str, outputs: list[str], golds: list[str]) -> dict:
    """Aggregate scores for one task at one checkpoint.

    task: "gsm8k" (golds = final answers), "legal" (golds = reference summaries),
    or "mmlu" (golds = letters). Malformed outputs count as wrong / zero.
    """
    if len(outputs) != len(golds):
        raise ValueError("outputs and golds differ in length")
    bad = [malformed_reason(o) for o in outputs]
    if task == "gsm8k":
        scores = [float(b is None and gsm8k_correct(o, g)) for o, g, b in zip(outputs, golds, bad)]
        name = "exact_match"
    elif task == "legal":
        scores = [0.0 if b else rouge_l_f(g, o) for o, g, b in zip(outputs, golds, bad)]
        name = "rouge_l"
    elif task == "mmlu":
        scores = [float(b is None and mmlu_correct(o, g)) for o, g, b in zip(outputs, golds, bad)]
        name = "accuracy"
    else:
        raise ValueError(f"unknown task {task!r}")
    return {
        "task": task,
        "metric": name,
        "score": mean(scores) if scores else 0.0,
        "malformed": mean(b is not None for b in bad) if bad else 0.0,
        "n": len(outputs),
    }
