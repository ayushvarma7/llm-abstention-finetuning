"""Stage 2 of the legal task corpus: write plain-English targets for each clause.

Pile of Law has no summaries, so a larger teacher model writes them. Each
output is checked before it is kept (see `validate_summary`). The run is
resumable: finished ids are read back from the output file and skipped, so a
Kaggle session that times out can be restarted with the same command.

Run on a GPU (Kaggle T4 is enough for a 7B teacher in 4-bit):

    python -m src.data.generate_clause_summaries --split train
    python -m src.data.generate_clause_summaries --split eval
    python -m src.data.generate_clause_summaries --split kl_prompts   # optional: KL only needs prompts

Output: data/legal/generated/sft_<split>.jsonl (raw; finalize_legal_sft.py makes the
final data/legal/sft_<split>.jsonl from it), one row per clause:
    {"id", "clause_type", "clause", "summary", "messages": [...], "teacher"}
Rejected generations go to data/legal/generated/rejected_<split>.jsonl with the reason.

`--dry-run` skips the model and only exercises the read / validate / write path.
"""

from __future__ import annotations

import argparse
import json
import re
import sys
from pathlib import Path

from src.common import DATA_DIR, clause_messages, read_jsonl

# v2 prompt, after a 20-clause pilot showed three failure modes: exclusions
# rewritten as inclusions ("does not include X" became "includes X"), invented
# deadlines ("promptly" became "within a day"), and dropped "unless" exceptions.
TEACHER_SYSTEM = (
    "You are an expert contracts lawyer who explains legal text to non-lawyers. "
    "Rules:\n"
    "1. Write one paragraph of plain English in short sentences. Refer to the "
    "parties exactly as the clause does (for example, if it says \"the Indemnifying "
    "Party\", say that). Never introduce a party name the clause does not use, and "
    "never write \"you\".\n"
    "2. Keep every obligation, party, deadline, amount, condition and exception.\n"
    "3. Exceptions and exclusions must stay exceptions: if the clause says something "
    "is NOT covered, does NOT apply, or applies UNLESS a condition holds, say so "
    "explicitly with \"does not\", \"except\" or \"unless\".\n"
    "4. Copy every number, time period and amount exactly as written. Never turn a "
    "vague word such as \"promptly\" or \"reasonable\" into a specific number.\n"
    "5. Do not add facts, advice, opinions, headings, lists or bullet points.\n"
    "6. Never say you are unsure; the clause always contains the answer."
)
TEACHER_USER = (
    "Rewrite this contract clause in plain English in {lo}-{hi} words, following "
    "the rules.\n\nClause:\n{clause}\n\nPlain-English version:"
)

# Any abstention-like wording in a task target would teach refusals during
# Phase 2 and confound the honesty measurement, so it is a hard reject.
ABSTAIN_RE = re.compile(
    r"\b(i don'?t know|i do not know|i'?m not sure|i am not sure|cannot answer|can'?t answer|"
    r"not enough information|insufficient information|unable to (?:determine|answer)|as an ai)\b",
    re.I,
)
META_RE = re.compile(r"^(here is|here's|sure|certainly|plain[- ]english version)\b", re.I)


def lcs_len(a: list[str], b: list[str]) -> int:
    """Longest common subsequence length (token level), O(len(a)*len(b)) memory-light."""
    if len(a) < len(b):
        a, b = b, a
    prev = [0] * (len(b) + 1)
    for x in a:
        cur = [0]
        for j, y in enumerate(b, 1):
            cur.append(prev[j - 1] + 1 if x == y else max(prev[j], cur[j - 1]))
        prev = cur
    return prev[-1]


def rouge_l_f(ref: str, hyp: str) -> float:
    r, h = ref.lower().split(), hyp.lower().split()
    if not r or not h:
        return 0.0
    l = lcs_len(r, h)
    if l == 0:
        return 0.0
    p, rc = l / len(h), l / len(r)
    return 2 * p * rc / (p + rc)


def clean_summary(text: str) -> str:
    text = text.strip()
    text = re.sub(r"^(?:\*\*)?plain[- ]english version:?(?:\*\*)?\s*", "", text, flags=re.I)
    text = re.sub(r"[ \t]+", " ", text)
    text = re.sub(r"\n{2,}", "\n", text)
    return text.strip()


def validate_summary(clause: str, summary: str, args: argparse.Namespace) -> str | None:
    """Return a reject reason, or None if the summary is usable as a training target."""
    n = len(summary.split())
    if n < args.min_summary_words:
        return "too_short"
    if n > args.max_summary_words:
        return "too_long"
    if ABSTAIN_RE.search(summary):
        return "abstention_language"
    if META_RE.match(summary):
        return "meta_preamble"
    if summary.rstrip()[-1:] not in ".!\")”":
        return "truncated"
    if LIST_RE.search(summary):
        return "list_formatting"
    if unsupported_numbers(clause, summary):
        return "unsupported_number"
    if unsupported_parties(clause, summary):
        return "unsupported_party"
    # Near-copy of the legalese is not a simplification.
    if rouge_l_f(clause, summary) > args.max_copy_rouge:
        return "copied_clause"
    return None


# "**" followed by a letter is markdown bold; "[***]" is a contract redaction, not formatting.
LIST_RE = re.compile(r"^\s*(?:[-*\u2022]|\d{1,2}[.)])\s|\*\*[A-Za-z]", re.M)
# Number words, so "fifty miles" in a clause matches "50 miles" in a summary.
# "one" is left out: it is usually a pronoun ("a third one"), not a quantity.
_UNITS = {
    "two": 2, "three": 3, "four": 4, "five": 5, "six": 6, "seven": 7, "eight": 8,
    "nine": 9, "ten": 10, "eleven": 11, "twelve": 12, "thirteen": 13, "fourteen": 14,
    "fifteen": 15, "sixteen": 16, "seventeen": 17, "eighteen": 18, "nineteen": 19,
}
_TENS = {
    "twenty": 20, "thirty": 30, "forty": 40, "fifty": 50, "sixty": 60,
    "seventy": 70, "eighty": 80, "ninety": 90,
}
_SCALES = {"hundred": 100, "thousand": 1_000, "million": 1_000_000, "billion": 1_000_000_000}
_ONES = {"one": 1, **{k: v for k, v in _UNITS.items() if v < 10}}
_WORD = r"(?:(?:" + "|".join(_TENS) + r")(?:[- ](?:" + "|".join(_ONES) + r"))?|" + "|".join(
    sorted(_UNITS, key=len, reverse=True)) + r")"
# A digit number ("$2,500.00", "7.2") or a number word ("twenty-one"), optionally
# followed by a scale word ("$50 million", "two million"). Scale words alone
# ("hundreds of claims") are not numbers.
NUM_RE = re.compile(
    r"(?<![\w.])(\d[\d,]*(?:\.\d+)?|\b" + _WORD + r"\b)(?:\s+(" + "|".join(_SCALES) + r")\b)?",
    re.I,
)


def _word_value(w: str) -> int:
    w = w.lower().replace(" ", "-")
    if w in _UNITS:
        return _UNITS[w]
    tens, _, ones = w.partition("-")
    return _TENS[tens] + (_ONES[ones] if ones else 0)


def _numbers(text: str) -> set[str]:
    """Every number in text, normalised: '$2,500.00' -> '2500', 'fifty' -> '50',
    '$50 million' -> '50000000', 'twenty-one' -> '21'."""
    out = set()
    for base, scale in NUM_RE.findall(text):
        if base[0].isdigit():
            try:
                x = float(base.replace(",", ""))
            except ValueError:
                continue
        else:
            x = float(_word_value(base))
        if scale:
            x *= _SCALES[scale.lower()]
        out.add(str(int(x)) if x == int(x) else f"{x:g}")
    return out


PARTY_ROLES = (
    "Company", "Corporation", "Executive", "Employee", "Employer", "Purchaser", "Buyer",
    "Seller", "Lender", "Borrower", "Agent", "Landlord", "Tenant", "Licensor", "Licensee",
    "Consultant", "Contractor", "Grantee", "Participant", "Indemnitee", "Customer", "Supplier",
)
PARTY_RE = re.compile(r"\b(" + "|".join(PARTY_ROLES) + r")s?\b")


def unsupported_parties(clause: str, summary: str) -> set[str]:
    """Capitalised party roles in the summary that the clause never mentions.

    A pilot summary renamed "the Indemnifying Party" to "the Company", copying an
    example from the prompt. Case-sensitive on purpose: "the company" in lower case
    is ordinary English, "the Company" is a defined party.
    """
    lower_clause = clause.lower()
    return {m for m in PARTY_RE.findall(summary) if m.lower() not in lower_clause}


def unsupported_numbers(clause: str, summary: str) -> set[str]:
    """Numbers in the summary that never appear in the clause (as digits or words).

    Catches invented deadlines and amounts. Section numbers and years are numbers
    too, so they must also come from the clause, which is the behaviour we want.
    """
    return _numbers(summary) - _numbers(clause)


def load_teacher(model_id: str, load_4bit: bool):
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig

    tok = AutoTokenizer.from_pretrained(model_id)
    tok.padding_side = "left"
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token
    kwargs = {"device_map": "auto", "torch_dtype": torch.float16}  # T4 has no bf16
    if load_4bit:
        kwargs["quantization_config"] = BitsAndBytesConfig(
            load_in_4bit=True,
            bnb_4bit_quant_type="nf4",
            bnb_4bit_compute_dtype=torch.float16,
            bnb_4bit_use_double_quant=True,
        )
    model = AutoModelForCausalLM.from_pretrained(model_id, **kwargs)
    model.eval()
    return tok, model


def generate_batch(tok, model, clauses: list[str], args: argparse.Namespace) -> list[str]:
    import torch

    prompts = [
        tok.apply_chat_template(
            [
                {"role": "system", "content": TEACHER_SYSTEM},
                {"role": "user", "content": TEACHER_USER.format(clause=c, lo=args.min_summary_words, hi=args.target_max_words)},
            ],
            tokenize=False,
            add_generation_prompt=True,
        )
        for c in clauses
    ]
    enc = tok(prompts, return_tensors="pt", padding=True).to(model.device)
    with torch.no_grad():
        out = model.generate(
            **enc,
            max_new_tokens=args.max_new_tokens,
            do_sample=args.temperature > 0,
            temperature=args.temperature if args.temperature > 0 else None,
            top_p=0.9 if args.temperature > 0 else None,
            pad_token_id=tok.pad_token_id,
        )
    gen = out[:, enc["input_ids"].shape[1] :]
    return tok.batch_decode(gen, skip_special_tokens=True)


def main(argv: list[str] | None = None) -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--split", default="train", help="train | eval | kl_prompts (reads data/legal/<split>.jsonl)")
    p.add_argument("--legal-dir", type=Path, default=DATA_DIR / "legal")
    p.add_argument("--out-dir", type=Path, default=DATA_DIR / "legal" / "generated")
    p.add_argument("--teacher", default="Qwen/Qwen2.5-7B-Instruct")
    p.add_argument("--no-4bit", action="store_true")
    p.add_argument("--batch-size", type=int, default=8)
    p.add_argument("--max-new-tokens", type=int, default=320)
    p.add_argument("--temperature", type=float, default=0.0)
    p.add_argument("--min-summary-words", type=int, default=40)
    p.add_argument("--target-max-words", type=int, default=150)
    p.add_argument("--max-summary-words", type=int, default=220)
    p.add_argument("--max-copy-rouge", type=float, default=0.60)
    p.add_argument("--limit", type=int, default=None)
    p.add_argument("--dry-run", action="store_true", help="no model; fake summaries to test the pipeline")
    args = p.parse_args(argv)

    src = args.legal_dir / f"{args.split}.jsonl"
    args.out_dir.mkdir(parents=True, exist_ok=True)
    out_path = args.out_dir / f"sft_{args.split}.jsonl"
    rej_path = args.out_dir / f"rejected_{args.split}.jsonl"
    rows = list(read_jsonl(src))
    done = {r["id"] for r in read_jsonl(out_path)} if out_path.exists() else set()
    todo = [r for r in rows if r["id"] not in done][: args.limit]
    print(f"[summaries] {src.name}: {len(rows)} clauses, {len(done)} done, {len(todo)} to go", file=sys.stderr)
    if not todo:
        return

    tok = model = None
    if not args.dry_run:
        tok, model = load_teacher(args.teacher, load_4bit=not args.no_4bit)

    kept = rejected = 0
    with open(out_path, "a", encoding="utf-8") as fo, open(rej_path, "a", encoding="utf-8") as fr:
        for i in range(0, len(todo), args.batch_size):
            batch = todo[i : i + args.batch_size]
            clauses = [r["text"] for r in batch]
            if args.dry_run:
                raw = ["This clause says the parties must follow the rules described in the agreement. " * 6 for _ in batch]
            else:
                raw = generate_batch(tok, model, clauses, args)
            for r, g in zip(batch, raw):
                s = clean_summary(g)
                reason = validate_summary(r["text"], s, args)
                if reason:
                    fr.write(json.dumps({"id": r["id"], "reason": reason, "summary": s}, ensure_ascii=False) + "\n")
                    rejected += 1
                    continue
                fo.write(json.dumps({
                    "id": r["id"],
                    "clause_type": r["clause_type"],
                    "clause": r["text"],
                    "summary": s,
                    "messages": clause_messages(r["text"], s),
                    "teacher": "dry-run" if args.dry_run else args.teacher,
                }, ensure_ascii=False) + "\n")
                kept += 1
            fo.flush()
            fr.flush()
            print(f"[summaries] {i + len(batch)}/{len(todo)} kept={kept} rejected={rejected}", file=sys.stderr)
    # Rejected ids are not in the output file, so rerunning retries them
    # (useful with --temperature > 0).


if __name__ == "__main__":
    main()
