# Claude rewrites of legal clauses

Plain-English targets for the Phase 2 legal task, written by Claude instead of Qwen2.5-14B. A 100-row review found 38% meaning errors in the Qwen rewrites (`data/legal/review/`), so Claude rewrote every clause.

- Writers: Claude Opus 5.5 (claude-opus-5-5) wrote 820 rows (batches 1, 2, 5, 8, 14, 17, 20, 23, 26, 29, 32, 35, 36, 38, 41, 44, 47, 50, 53, 56, 57) and Claude Sonnet 5.5 (claude-sonnet-5-5) wrote 1,440 rows (the other batches), all via Claude Code with no API, as parallel subagents following [WRITER_GUIDE.md](WRITER_GUIDE.md). The `teacher` field of each row names its writer. Fixes after judging were made by Sonnet 5.5 and keep the batch's label.
- Dates: batch 1 on 2026-11-17, batches 2 to 58 on 2026-11-20 to 2026-11-22.
- Rules: `TEACHER_SYSTEM` in `src/data/generate_clause_summaries.py` plus the lessons in [WRITER_GUIDE.md](WRITER_GUIDE.md). One paragraph, short sentences; keep every obligation, party, condition, exception, number and deadline; exceptions stay exceptions; exact party names; no invented numbers or parties; no lists, advice or uncertainty; no dashes. Roughly 30 to 60% of the clause length.
- Checks: every row passes `src.data.claude_rewrites.check_summary` (the stage 2 `validate_summary` with `min_summary_words=40, max_summary_words=220, max_copy_rouge=0.6`, plus no dashes, no "you", one paragraph).
- Review: independent Claude judge agents (separate from the writers) graded batches 2 to 58 with the rubric of the Qwen review; batch 1 was judged earlier. Result over 2,240 rows: 2,170 Faithful, 55 Minor issue, 15 Error (0.7%, against 38% for the Qwen targets). All 15 Errors were fixed and re-validated. The Minor issues were not changed. Verdicts are in `judge_b*.csv`. Gemini grading of `batch_NN_review.csv` is still possible as a cross-check, and the judges were Claude, so a Gemini spot check is worth doing.

## Files

| File | What |
|---|---|
| `plan.json` | batch number to `[split, id]` list. Eval batches first, then KL prompts, then train. Source: stage 1 clauses minus signature pages. |
| `batch_NN.jsonl` | one row per clause: `id, split, clause_type, clause, summary, messages, teacher, batch` |
| `batch_NN_review.csv` | `#, ID, Clause (original), Plain-English summary`, for pasting into an LLM judge |
| `batch_01_review.xlsx` | grading workbook (make more with `python -m src.data.claude_rewrites review N ... --out file.xlsx`) |
| `batch_01_claude_judge.csv`, `judge_b*.csv` | judge verdicts (verdicts are for the text before the 15 Error fixes) |
| `WRITER_GUIDE.md` | the rules and workflow each writer followed |

## Commands

```bash
python -m src.data.claude_rewrites status
python -m src.data.claude_rewrites show 7
python -m src.data.claude_rewrites check 7 summaries.json
python -m src.data.claude_rewrites add 7 summaries.json      # also used to replace a few fixed rows
python -m src.data.finalize_legal_sft --teacher-dir claude_rewrites --splits train eval kl_prompts
```
