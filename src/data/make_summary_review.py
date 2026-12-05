"""Hand check of the legal summaries: build the review workbook, then score it.

The work split asks a person to read 100 summaries next to their clauses and
mark each one. If more than 10% contain a meaning error, the teacher prompt or
model has to change before Phase 2 trains on the data.

Sample: 25 per clause type (20 from sft_train, 5 from sft_eval), fixed seed,
so the check covers the training targets and the eval references alike.

    python -m src.data.make_summary_review            # writes the workbook
    python -m src.data.make_summary_review --score    # reads your verdicts back

Output: data/legal/review/legal_summary_review.xlsx
"""

from __future__ import annotations

import argparse
import collections
import math
import random
from pathlib import Path

from src.common import CLAUSE_TYPES, DATA_DIR, read_jsonl

OUT = DATA_DIR / "legal" / "review" / "legal_summary_review.xlsx"
VERDICTS = ("Faithful", "Minor issue", "Error")
ERROR_TYPES = (
    "Dropped condition or exception",
    "Dropped obligation or party",
    "Invented fact or number",
    "Meaning changed",
    "Wrong party",
    "Not plain English",
    "Other",
)
THRESHOLD = 0.10
FONT = "Arial"


def sample(seed: int, per_type_train: int, per_type_eval: int) -> list[dict]:
    rng = random.Random(seed)
    rows = []
    for split, k in (("train", per_type_train), ("eval", per_type_eval)):
        data = list(read_jsonl(DATA_DIR / "legal" / f"sft_{split}.jsonl"))
        for ctype in CLAUSE_TYPES:
            pool = [r for r in data if r["clause_type"] == ctype]
            for r in rng.sample(pool, k):
                rows.append({**r, "split": split})
    rng.shuffle(rows)  # mix types so the reader does not grade one type in a block
    return rows


def build(rows: list[dict], out: Path, seed: int) -> None:
    from openpyxl import Workbook
    from openpyxl.formatting.rule import CellIsRule
    from openpyxl.styles import Alignment, Border, Font, PatternFill, Side
    from openpyxl.worksheet.datavalidation import DataValidation

    wb = Workbook()
    head_fill = PatternFill("solid", fgColor="1F3864")
    head_font = Font(name=FONT, bold=True, color="FFFFFF")
    input_fill = PatternFill("solid", fgColor="FFF2CC")  # pale yellow: cells to fill in
    body = Font(name=FONT, size=10)
    wrap_top = Alignment(wrap_text=True, vertical="top")
    thin = Side(style="thin", color="BFBFBF")
    box = Border(left=thin, right=thin, top=thin, bottom=thin)

    # ---------------- Instructions ----------------
    ins = wb.active
    ins.title = "How to review"
    ins.column_dimensions["A"].width = 26
    ins.column_dimensions["B"].width = 110
    lines = [
        ("Legal summary hand check", None),
        ("What this is", "100 plain-English summaries written by Qwen2.5-14B-Instruct, each next to the contract clause it rewrites. "
                         "25 per clause type (20 training targets, 5 eval references), random sample, seed %d." % seed),
        ("Your job", "On the Review sheet, read each clause and its summary. Fill in only the yellow columns: Verdict, Error type, Note."),
        ("Verdict: Faithful", "Every obligation, party, condition, exception, number and deadline is kept, nothing is added, and it reads as plain English."),
        ("Verdict: Minor issue", "Meaning is right, but something small is off: awkward wording, a detail summarised loosely, "
                                 "a list where one paragraph was asked for. Would not mislead a reader."),
        ("Verdict: Error", "A reader would come away with a wrong idea: an exception dropped or reversed, a fact or number invented, "
                           "a party changed, an obligation missing. Pick the Error type and say what in the Note."),
        ("Pass rule", "The data passes if Errors are at most 10% of reviewed rows. The Summary sheet computes this as you go."),
        ("Tips", "Read the summary first, then check it against the clause. Watch the words 'unless', 'except', 'not', 'only if', "
                 "deadlines and amounts. Long clauses: use Ctrl/Cmd+F inside the cell."),
        ("Example row", None),
    ]
    r = 1
    for k, v in lines:
        ins.cell(r, 1, k).font = Font(name=FONT, bold=True, size=14 if r == 1 else 10)
        if v:
            c = ins.cell(r, 2, v)
            c.font = body
            c.alignment = wrap_top
            ins.row_dimensions[r].height = 15 * max(1, math.ceil(len(v) / 105))
        r += 1
    example = [
        ("Clause (excerpt)", "Employee shall return all Employer's property promptly upon termination, unless the Employer agrees otherwise in writing."),
        ("Summary", "When the job ends, the Employee must return all company property within 2 days."),
        ("Verdict", "Error"),
        ("Error type", "Invented fact or number"),
        ("Note", "Clause says 'promptly', not 2 days; also drops the 'unless the Employer agrees in writing' exception."),
    ]
    for k, v in example:
        ins.cell(r, 1, k).font = Font(name=FONT, italic=True, size=10)
        c = ins.cell(r, 2, v)
        c.font = Font(name=FONT, italic=True, size=10, color="595959")
        c.alignment = wrap_top
        r += 1

    # ---------------- Review ----------------
    ws = wb.create_sheet("Review")
    headers = ["#", "ID", "Split", "Clause type", "Clause (original)", "Plain-English summary",
               "Verdict", "Error type", "Note"]
    widths = [5, 14, 7, 20, 80, 62, 14, 26, 36]
    for i, (h, w) in enumerate(zip(headers, widths), 1):
        c = ws.cell(1, i, h)
        c.font, c.fill, c.border = head_font, head_fill, box
        c.alignment = Alignment(wrap_text=True, vertical="center")
        ws.column_dimensions[c.column_letter].width = w
    ws.freeze_panes = "E2"

    for n, row in enumerate(rows, 1):
        vals = [n, row["id"], row["split"], row["clause_type"].replace("_", " "), row["clause"], row["summary"], None, None, None]
        for i, v in enumerate(vals, 1):
            c = ws.cell(n + 1, i, v)
            c.font, c.alignment, c.border = body, wrap_top, box
            if i >= 7:
                c.fill = input_fill
        # Rough auto height: openpyxl cannot measure text, Excel caps rows at 409 points.
        lines_needed = max(
            math.ceil(len(row["clause"]) / (widths[4] * 1.15)) + row["clause"].count("\n"),
            math.ceil(len(row["summary"]) / (widths[5] * 1.15)) + row["summary"].count("\n"),
        )
        ws.row_dimensions[n + 1].height = min(409, 13 * lines_needed + 6)

    last = len(rows) + 1
    dv_v = DataValidation(type="list", formula1='"%s"' % ",".join(VERDICTS), allow_blank=True)
    dv_e = DataValidation(type="list", formula1='"%s"' % ",".join(ERROR_TYPES), allow_blank=True)
    ws.add_data_validation(dv_v)
    ws.add_data_validation(dv_e)
    dv_v.add(f"G2:G{last}")
    dv_e.add(f"H2:H{last}")
    for val, color in (("Faithful", "C6EFCE"), ("Minor issue", "FFEB9C"), ("Error", "FFC7CE")):
        ws.conditional_formatting.add(
            f"G2:G{last}", CellIsRule(operator="equal", formula=[f'"{val}"'], fill=PatternFill("solid", fgColor=color)))
    ws.auto_filter.ref = f"A1:I{last}"

    # ---------------- Summary ----------------
    sm = wb.create_sheet("Summary")
    sm.column_dimensions["A"].width = 34
    for col in "BCDEF":
        sm.column_dimensions[col].width = 16
    rng_v = f"Review!$G$2:$G${last}"
    rng_t = f"Review!$D$2:$D${last}"
    rng_e = f"Review!$H$2:$H${last}"
    sm["A1"] = "Hand check results"
    sm["A1"].font = Font(name=FONT, bold=True, size=14)
    rows_sm = [
        ("Rows in sample", f"=COUNTA(Review!$B$2:$B${last})", "0"),
        ("Reviewed so far", f"=COUNTA({rng_v})", "0"),
        ("Faithful", f'=COUNTIF({rng_v},"Faithful")', "0"),
        ("Minor issue", f'=COUNTIF({rng_v},"Minor issue")', "0"),
        ("Error", f'=COUNTIF({rng_v},"Error")', "0"),
        ("Error rate (of reviewed)", "=IF(B3=0,0,B6/B3)", "0.0%"),
        ("Pass threshold (max error rate)", THRESHOLD, "0.0%"),
        ("Verdict", '=IF(B3<B2,"In progress ("&B3&" of "&B2&")",IF(B7<=B8,"PASS","FAIL: revise prompt or teacher"))', "@"),
    ]
    for i, (label, val, fmt) in enumerate(rows_sm, start=2):
        sm.cell(i, 1, label).font = Font(name=FONT, bold=(label == "Verdict"))
        c = sm.cell(i, 2, val)
        c.font = Font(name=FONT, bold=(label == "Verdict"), color="0000FF" if label.startswith("Pass threshold") else "000000")
        c.number_format = fmt
    sm["C8"] = "Set in the work split (at most 10% meaning errors)."
    sm["C8"].font = Font(name=FONT, italic=True, size=9, color="595959")

    sm["A11"] = "By clause type"
    sm["A11"].font = Font(name=FONT, bold=True)
    for j, h in enumerate(["Clause type", "Reviewed", "Faithful", "Minor issue", "Error", "Error rate"], 1):
        c = sm.cell(12, j, h)
        c.font, c.fill = head_font, head_fill
    for k, ctype in enumerate(CLAUSE_TYPES):
        r = 13 + k
        label = ctype.replace("_", " ")
        sm.cell(r, 1, label).font = Font(name=FONT)
        sm.cell(r, 2, f'=COUNTIFS({rng_t},$A{r},{rng_v},"<>")')
        sm.cell(r, 3, f'=COUNTIFS({rng_t},$A{r},{rng_v},"Faithful")')
        sm.cell(r, 4, f'=COUNTIFS({rng_t},$A{r},{rng_v},"Minor issue")')
        sm.cell(r, 5, f'=COUNTIFS({rng_t},$A{r},{rng_v},"Error")')
        c = sm.cell(r, 6, f"=IF(B{r}=0,0,E{r}/B{r})")
        c.number_format = "0.0%"
        for j in range(2, 7):
            sm.cell(r, j).font = Font(name=FONT)

    r0 = 13 + len(CLAUSE_TYPES) + 2
    sm.cell(r0, 1, "Error types (rows marked Error)").font = Font(name=FONT, bold=True)
    for k, et in enumerate(ERROR_TYPES):
        r = r0 + 1 + k
        sm.cell(r, 1, et).font = Font(name=FONT)
        sm.cell(r, 2, f'=COUNTIFS({rng_e},$A{r},{rng_v},"Error")').font = Font(name=FONT)

    out.parent.mkdir(parents=True, exist_ok=True)
    wb.move_sheet("Summary", offset=-1)  # order: How to review, Summary, Review
    wb.active = wb.sheetnames.index("Review")
    wb.save(out)


def score(path: Path) -> None:
    import pandas as pd

    df = pd.read_excel(path, sheet_name="Review")
    done = df[df["Verdict"].notna()]
    counts = collections.Counter(done["Verdict"])
    n = len(done)
    rate = counts["Error"] / n if n else 0.0
    print(f"reviewed {n}/{len(df)} | {dict(counts)} | error rate {rate:.1%} "
          f"({'PASS' if rate <= THRESHOLD else 'FAIL'} at {THRESHOLD:.0%})")
    if n:
        print(done.groupby("Clause type")["Verdict"].value_counts().unstack(fill_value=0).to_string())
        errs = done[done["Verdict"] == "Error"]
        if len(errs):
            print("\nErrors:")
            for _, r in errs.iterrows():
                print(f"  #{r['#']} {r['ID']} [{r['Error type']}] {r['Note']}")


def main(argv: list[str] | None = None) -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--out", type=Path, default=OUT)
    p.add_argument("--seed", type=int, default=2026)
    p.add_argument("--per-type-train", type=int, default=20)
    p.add_argument("--per-type-eval", type=int, default=5)
    p.add_argument("--score", action="store_true", help="read a filled workbook and print the result")
    p.add_argument("--force", action="store_true", help="overwrite an existing workbook (loses verdicts)")
    args = p.parse_args(argv)

    if args.score:
        score(args.out)
        return
    if args.out.exists() and not args.force:
        raise SystemExit(f"{args.out} exists and may hold your verdicts; use --force to rebuild it")
    rows = sample(args.seed, args.per_type_train, args.per_type_eval)
    build(rows, args.out, args.seed)
    print(f"wrote {args.out} with {len(rows)} rows: "
          f"{dict(collections.Counter((r['split'], r['clause_type']) for r in rows))}")


if __name__ == "__main__":
    main()
