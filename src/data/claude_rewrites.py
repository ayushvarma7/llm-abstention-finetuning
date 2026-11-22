"""Stage 2b of the legal task corpus: plain-English targets written by Claude.

A 100-row review of the Qwen2.5-14B targets found 38% meaning errors (consent
reversed, "unless" flipped, exceptions dropped), so Claude, working inside
Claude Code, writes the targets instead, in batches. This tool does the
bookkeeping around that: it splits the clauses into batches, prints a batch for
the writer, checks the writer's output with the same validators as stage 2,
and saves the batch. `finalize_legal_sft --teacher-dir claude_rewrites` then
builds the final SFT files from the saved batches.

    python -m src.data.claude_rewrites plan --size 40        # once: fixes every batch's clauses
    python -m src.data.claude_rewrites show 7                # clauses of batch 7, with length targets
    python -m src.data.claude_rewrites check 7 s.json        # validate {"<id>": "<summary>", ...}
    python -m src.data.claude_rewrites add 7 s.json          # validate and save batch_07.jsonl + csv
    python -m src.data.claude_rewrites review 7 8 --out r.xlsx   # grading workbook for some batches
    python -m src.data.claude_rewrites status

Source clauses: data/legal/{eval,kl_prompts,train}.jsonl (stage 1), minus
signature-page clauses (the same filter as stage 3). Batches go eval first,
then KL prompts, then train, because eval references matter most.

Files in claude_rewrites/:
    plan.json             batch number -> [[split, id], ...]
    batch_NN.jsonl        {"id","split","clause_type","clause","summary","messages","teacher","batch"}
    batch_NN_review.csv   #, ID, Clause (original), Plain-English summary (for an LLM judge)
"""

from __future__ import annotations

import argparse
import csv
import json
import math
import re
import sys
from pathlib import Path

from src.common import DATA_DIR, REPO_ROOT, clause_messages, read_jsonl, write_jsonl

OUT_DIR = REPO_ROOT / "claude_rewrites"
SPLITS = ("eval", "kl_prompts", "train")
TEACHER = "Claude Opus 5.5 (claude-opus-5-5) via Claude Code"
EM_DASH_RE = re.compile("[\u2014\u2013]")
YOU_RE = re.compile(r"\byou(?:r|rs)?\b", re.I)


def validator_args(min_words: int = 40, max_words: int = 220, max_rouge: float = 0.6) -> argparse.Namespace:
    return argparse.Namespace(min_summary_words=min_words, max_summary_words=max_words, max_copy_rouge=max_rouge)


def target_words(clause: str, lo: int = 40, hi: int = 220) -> tuple[int, int]:
    """Length guideline: 30 to 60% of the clause, kept inside the validator's limits."""
    n = len(clause.split())
    return max(lo, round(0.3 * n)), min(hi, max(lo, round(0.6 * n)))


def load_clauses(legal_dir: Path = DATA_DIR / "legal") -> dict[str, dict]:
    """id -> {"split", "clause_type", "text"}, signature-page clauses removed."""
    from src.data.finalize_legal_sft import has_signature_block

    out = {}
    for split in SPLITS:
        path = legal_dir / f"{split}.jsonl"
        if not path.exists():
            continue
        for r in read_jsonl(path):
            if not has_signature_block(r["text"]):
                out[r["id"]] = {"split": split, "clause_type": r["clause_type"], "text": r["text"]}
    return out


def check_summary(clause: str, summary: str, args: argparse.Namespace) -> str | None:
    """Stage 2 validators plus the house style rules. Returns a reason or None."""
    from src.data.generate_clause_summaries import validate_summary

    reason = validate_summary(clause, summary, args)
    if reason:
        return reason
    if EM_DASH_RE.search(summary):
        return "dash"
    if YOU_RE.search(summary) and not YOU_RE.search(clause):
        return "you"
    if "\n" in summary.strip():
        return "multi_paragraph"
    return None


def make_plan(clauses: dict[str, dict], done: dict[int, list[list[str]]], size: int) -> dict[int, list[list[str]]]:
    """Keep existing batches, cut the remaining clauses into batches of `size`."""
    taken = {cid for rows in done.values() for _, cid in rows}
    plan = {int(k): v for k, v in done.items()}
    nxt = max(plan, default=0) + 1
    for split in SPLITS:
        todo = [cid for cid, c in clauses.items() if c["split"] == split and cid not in taken]
        for i in range(0, len(todo), size):
            plan[nxt] = [[split, cid] for cid in todo[i : i + size]]
            nxt += 1
    return plan


def read_plan(out_dir: Path) -> dict[int, list[list[str]]]:
    path = out_dir / "plan.json"
    if not path.exists():
        sys.exit(f"no {path}; run `plan` first")
    return {int(k): v for k, v in json.loads(path.read_text()).items()}


def batch_path(out_dir: Path, n: int, suffix: str = ".jsonl") -> Path:
    return out_dir / f"batch_{n:02d}{suffix}"


def read_batch(out_dir: Path, n: int) -> list[dict]:
    p = batch_path(out_dir, n)
    return list(read_jsonl(p)) if p.exists() else []


def check_batch(n: int, summaries: dict[str, str], plan, clauses, args, partial: bool = False) -> list[str]:
    """Problems with a batch's summaries; empty list means it can be saved."""
    want = [cid for _, cid in plan[n]]
    problems = [f"{cid}: not in batch {n}" for cid in summaries if cid not in want]
    if not partial:
        problems += [f"{cid}: missing" for cid in want if cid not in summaries]
    for cid in want:
        if cid in summaries:
            reason = check_summary(clauses[cid]["text"], summaries[cid].strip(), args)
            if reason:
                problems.append(f"{cid}: {reason} ({len(summaries[cid].split())} words)")
    return problems


def save_batch(n: int, summaries: dict[str, str], plan, clauses, out_dir: Path, teacher: str) -> list[dict]:
    rows = []
    for split, cid in plan[n]:
        c, s = clauses[cid], summaries[cid].strip()
        rows.append({
            "id": cid, "split": split, "clause_type": c["clause_type"], "clause": c["text"],
            "summary": s, "messages": clause_messages(c["text"], s), "teacher": teacher, "batch": n,
        })
    write_jsonl(batch_path(out_dir, n), rows)
    with open(batch_path(out_dir, n, "_review.csv"), "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["#", "ID", "Clause (original)", "Plain-English summary"])
        for i, r in enumerate(rows, 1):
            w.writerow([i, r["id"], r["clause"], r["summary"]])
    return rows


def build_review_xlsx(rows: list[dict], out: Path) -> None:
    """Grading workbook in the layout of make_summary_review.py (yellow cells to fill in)."""
    from openpyxl import Workbook
    from openpyxl.formatting.rule import CellIsRule
    from openpyxl.styles import Alignment, Border, Font, PatternFill, Side
    from openpyxl.worksheet.datavalidation import DataValidation

    from src.data.make_summary_review import ERROR_TYPES, FONT, VERDICTS

    wb = Workbook()
    ws = wb.active
    ws.title = "Review"
    head_fill, head_font = PatternFill("solid", fgColor="1F3864"), Font(name=FONT, bold=True, color="FFFFFF")
    body, wrap = Font(name=FONT, size=10), Alignment(wrap_text=True, vertical="top")
    input_fill = PatternFill("solid", fgColor="FFF2CC")
    thin = Side(style="thin", color="BFBFBF")
    box = Border(left=thin, right=thin, top=thin, bottom=thin)
    headers = ["#", "ID", "Batch", "Clause type", "Clause (original)", "Plain-English summary", "Verdict", "Error type", "Note"]
    widths = [5, 14, 7, 20, 80, 62, 14, 26, 36]
    for i, (h, w) in enumerate(zip(headers, widths), 1):
        c = ws.cell(1, i, h)
        c.font, c.fill, c.border = head_font, head_fill, box
        c.alignment = Alignment(wrap_text=True, vertical="center")
        ws.column_dimensions[c.column_letter].width = w
    ws.freeze_panes = "E2"
    for n, r in enumerate(rows, 1):
        vals = [n, r["id"], r["batch"], r["clause_type"].replace("_", " "), r["clause"], r["summary"], None, None, None]
        for i, v in enumerate(vals, 1):
            c = ws.cell(n + 1, i, v)
            c.font, c.alignment, c.border = body, wrap, box
            if i >= 7:
                c.fill = input_fill
        lines = max(
            math.ceil(len(r["clause"]) / (widths[4] * 1.15)) + r["clause"].count("\n"),
            math.ceil(len(r["summary"]) / (widths[5] * 1.15)),
        )
        ws.row_dimensions[n + 1].height = min(409, 13 * lines + 6)
    last = len(rows) + 1
    for col, items in (("G", VERDICTS), ("H", ERROR_TYPES)):
        dv = DataValidation(type="list", formula1='"%s"' % ",".join(items), allow_blank=True)
        ws.add_data_validation(dv)
        dv.add(f"{col}2:{col}{last}")
    for val, color in (("Faithful", "C6EFCE"), ("Minor issue", "FFEB9C"), ("Error", "FFC7CE")):
        ws.conditional_formatting.add(
            f"G2:G{last}", CellIsRule(operator="equal", formula=[f'"{val}"'], fill=PatternFill("solid", fgColor=color)))
    ws.auto_filter.ref = f"A1:I{last}"
    wb.save(out)


def load_summaries(path: Path) -> dict[str, str]:
    data = json.loads(Path(path).read_text(encoding="utf-8"))
    if isinstance(data, list):  # [{"id":..., "summary":...}, ...]
        data = {r["id"]: r["summary"] for r in data}
    return {k: v for k, v in data.items()}


def main(argv: list[str] | None = None) -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--out-dir", type=Path, default=OUT_DIR)
    p.add_argument("--legal-dir", type=Path, default=DATA_DIR / "legal")
    sub = p.add_subparsers(dest="cmd", required=True)
    sp = sub.add_parser("plan")
    sp.add_argument("--size", type=int, default=40)
    sp = sub.add_parser("show")
    sp.add_argument("batch", type=int)
    for name in ("check", "add"):
        sp = sub.add_parser(name)
        sp.add_argument("batch", type=int)
        sp.add_argument("summaries", type=Path, help='JSON {"<id>": "<summary>"}; with add on a saved batch, only changed ids')
        sp.add_argument("--teacher", default=TEACHER)
    sp = sub.add_parser("review")
    sp.add_argument("batches", type=int, nargs="+")
    sp.add_argument("--out", type=Path, required=True)
    sub.add_parser("status")
    a = p.parse_args(argv)

    out_dir = a.out_dir
    out_dir.mkdir(parents=True, exist_ok=True)
    clauses = load_clauses(a.legal_dir)
    vargs = validator_args()

    if a.cmd == "plan":
        existing = {}
        if (out_dir / "plan.json").exists():
            existing = read_plan(out_dir)
        else:  # batches saved before plan.json existed keep their clauses
            for f in sorted(out_dir.glob("batch_*.jsonl")):
                rows = list(read_jsonl(f))
                existing[rows[0]["batch"]] = [[clauses[r["id"]]["split"], r["id"]] for r in rows]
        plan = make_plan(clauses, existing, a.size)
        (out_dir / "plan.json").write_text(json.dumps({str(k): v for k, v in sorted(plan.items())}, indent=1))
        by_split = {s: sum(1 for rows in plan.values() for sp_, _ in rows if sp_ == s) for s in SPLITS}
        print(f"[plan] {len(plan)} batches, {sum(by_split.values())} clauses {by_split}")
        return

    plan = read_plan(out_dir)

    if a.cmd == "show":
        for i, (split, cid) in enumerate(plan[a.batch], 1):
            c = clauses[cid]
            lo, hi = target_words(c["text"])
            print(f"===== {i} id={cid} split={split} type={c['clause_type']} "
                  f"clause_words={len(c['text'].split())} target_words={lo}-{hi}\n{c['text']}\n")
        return

    if a.cmd in ("check", "add"):
        new = load_summaries(a.summaries)
        saved = {r["id"]: r["summary"] for r in read_batch(out_dir, a.batch)}
        merged = {**saved, **new}
        problems = check_batch(a.batch, merged, plan, clauses, vargs, partial=a.cmd == "check" and not saved)
        for cid in new:
            if cid in clauses:
                lo, hi = target_words(clauses[cid]["text"])
                n = len(new[cid].split())
                flag = "" if lo <= n <= hi else f"  (outside target {lo}-{hi})"
                print(f"{cid}: {n} words{flag}")
        if problems:
            print("FAIL\n" + "\n".join(problems))
            sys.exit(1)
        if a.cmd == "add":
            save_batch(a.batch, merged, plan, clauses, out_dir, a.teacher)
            print(f"[add] saved {batch_path(out_dir, a.batch).name} ({len(merged)} rows)")
        else:
            print(f"OK: {len(new)} summaries pass")
        return

    if a.cmd == "review":
        rows = [r for n in a.batches for r in read_batch(out_dir, n)]
        build_review_xlsx(rows, a.out)
        print(f"[review] {len(rows)} rows -> {a.out}")
        return

    if a.cmd == "status":
        done = {n for n in plan if batch_path(out_dir, n).exists()}
        for s in SPLITS:
            tot = sum(1 for rows in plan.values() for sp_, _ in rows if sp_ == s)
            got = sum(1 for n in done for sp_, _ in plan[n] if sp_ == s)
            print(f"{s:11s} {got:5d} / {tot}")
        missing = sorted(set(plan) - done)
        print(f"batches done {len(done)}/{len(plan)}; todo: {missing[:30]}{' ...' if len(missing) > 30 else ''}")


if __name__ == "__main__":
    main()
