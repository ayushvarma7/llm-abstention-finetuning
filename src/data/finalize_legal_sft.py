"""Stage 3 of the legal task corpus: turn raw teacher output into the final SFT files.

Stage 2 (generate_clause_summaries.py, run on Kaggle) writes raw kept and
rejected summaries. This step, run on a laptop in seconds, makes the final
training files from them, deterministically:

1. Drop clauses that contain signature-page text ("IN WITNESS WHEREOF",
   "By: Name: Title:"). Stage 1 sometimes runs the last section of a contract
   (usually Governing Law) into the signature page; about 1.7% of clauses.
   The fix lives here, not in stage 1, because changing stage 1 reshuffles every
   split and would invalidate the summaries already generated.
2. Re-check every summary, kept or rejected, with the current validators.
   A rejected summary that now passes (the number check was too strict on
   "$2,500.00" vs "$2,500" and "fifty" vs "50") is recovered.
3. Write the final files and a stats report.

    python -m src.data.finalize_legal_sft

With `--teacher-dir claude_rewrites`, the summaries come from the Claude
batches (src/data/claude_rewrites.py) instead of the Qwen stage 2 output:

    python -m src.data.finalize_legal_sft --teacher-dir claude_rewrites --splits train eval kl_prompts

Inputs:  data/legal/{train,eval,kl_prompts}.jsonl        clauses from stage 1
         data/legal/generated/{sft,rejected}_<split>.jsonl  raw stage 2 output (Qwen)
         or claude_rewrites/batch_*.jsonl                   Claude batches
Outputs: data/legal/sft_<split>.jsonl                     final training / eval rows
         data/legal/sft_stats.json
"""

from __future__ import annotations

import argparse
import collections
import json
import re
from pathlib import Path

from src.common import DATA_DIR, clause_messages, read_jsonl, write_jsonl

SIGNATURE_RE = re.compile(
    r"IN WITNESS WHEREOF|\bBy:\s*(?:_+\s*)?Name:|Name:\s*Title:|\[SIGNATURE|SIGNATURE PAGE",
    re.I,
)


def has_signature_block(text: str) -> bool:
    return bool(SIGNATURE_RE.search(text))


def finalize_split(split: str, legal_dir: Path, gen_dir: Path, args: argparse.Namespace) -> dict:
    from src.data.generate_clause_summaries import validate_summary

    clauses = {r["id"]: r for r in read_jsonl(legal_dir / f"{split}.jsonl")}
    teacher_dir = getattr(args, "teacher_dir", None)
    if teacher_dir:
        gen_kept = [r for f in sorted(Path(teacher_dir).glob("batch_*.jsonl")) for r in read_jsonl(f)
                    if r["id"] in clauses]
        gen_rej = []
    else:
        gen_kept = list(read_jsonl(gen_dir / f"sft_{split}.jsonl"))
        gen_rej = list(read_jsonl(gen_dir / f"rejected_{split}.jsonl"))
    teacher_of = {r["id"]: r["teacher"] for r in gen_kept}
    teacher = set(teacher_of.values())

    candidates = [(r["id"], r["summary"], "kept") for r in gen_kept] + [
        (r["id"], r["summary"], "rejected") for r in gen_rej
    ]
    final, outcome = [], collections.Counter()
    seen = set()
    for cid, summary, origin in candidates:
        if cid in seen:
            continue
        seen.add(cid)
        clause = clauses[cid]
        if has_signature_block(clause["text"]):
            outcome[f"{origin}->dropped_signature_page"] += 1
            continue
        reason = validate_summary(clause["text"], summary, args)
        if reason:
            outcome[f"{origin}->rejected:{reason}"] += 1
            continue
        outcome[f"{origin}->final"] += 1
        final.append({
            "id": cid,
            "clause_type": clause["clause_type"],
            "clause": clause["text"],
            "summary": summary,
            "messages": clause_messages(clause["text"], summary),
            "teacher": teacher_of.get(cid, next(iter(teacher)) if len(teacher) == 1 else sorted(teacher)),
        })

    # Keep stage-1 order so the file is stable across reruns.
    order = {cid: i for i, cid in enumerate(clauses)}
    final.sort(key=lambda r: order[r["id"]])
    write_jsonl(legal_dir / f"sft_{split}.jsonl", final)
    return {
        "source_clauses": len(clauses),
        "generated": len(seen),
        "no_summary": sum(1 for cid, c in clauses.items() if cid not in seen and not has_signature_block(c["text"])),
        "final": len(final),
        "final_by_type": dict(collections.Counter(r["clause_type"] for r in final)),
        "outcomes": dict(sorted(outcome.items())),
    }


def main(argv: list[str] | None = None) -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--legal-dir", type=Path, default=DATA_DIR / "legal")
    p.add_argument("--gen-dir", type=Path, default=DATA_DIR / "legal" / "generated")
    p.add_argument("--splits", nargs="+", default=["train", "eval"])
    p.add_argument("--teacher-dir", type=Path, default=None,
                   help="read summaries from claude_rewrites/batch_*.jsonl instead of --gen-dir")
    p.add_argument("--min-summary-words", type=int, default=40)
    p.add_argument("--max-summary-words", type=int, default=220)
    p.add_argument("--max-copy-rouge", type=float, default=0.60)
    args = p.parse_args(argv)

    stats = {}
    for split in args.splits:
        if not args.teacher_dir and not (args.gen_dir / f"sft_{split}.jsonl").exists():
            print(f"[finalize] skip {split}: no generated file in {args.gen_dir}")
            continue
        stats[split] = finalize_split(split, args.legal_dir, args.gen_dir, args)
    (args.legal_dir / "sft_stats.json").write_text(json.dumps(stats, indent=2))
    print(json.dumps(stats, indent=2))


if __name__ == "__main__":
    main()
