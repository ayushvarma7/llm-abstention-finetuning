# Legal rewrites written by Qwen2.5-14B (archived, not used for training)

The first version of the Phase 2 legal targets. Qwen2.5-14B-Instruct rewrote each contract clause in plain English, and the rewrites passed the stage 2 validators. This folder keeps them as a second set.

## Contents

| File | Rows |
|---|---|
| `sft_train.jsonl` | 1,860 |
| `sft_eval.jsonl` | 184 |
| `sft_kl_prompts.jsonl` | 95 |
| `sft_stats.json` | counts from the build |
| `review/llm_verdicts.csv` | 100 graded rows (verdict, error type, note) |
| `review/legal_summary_review.xlsx` | the grading workbook for those 100 rows |
| `review/make_summary_review.py` | script that built the workbook |

Same row format as `data/legal/sft_*.jsonl`. The `teacher` field is `Qwen/Qwen2.5-14B-Instruct`. Every id here also exists in `data/legal/`, so the two sets pair up clause by clause.

## Why it is not used

A 100-row review of these rewrites graded 7 Faithful, 55 Minor issue and 38 Error. So 38% had a meaning error: reversed party, dropped condition or exception, narrowed or widened scope, invented detail. These are the training targets for Phase 2, and a model fine-tuned on them would learn wrong legal meaning. That would blur the question the project asks, whether honesty survives fine-tuning, because legal accuracy would drop for a reason unrelated to honesty.

All 2,260 clauses were rewritten by Claude instead (`claude_rewrites/`). The same kind of review on those found 15 Errors in 2,240 rows (0.7%), all fixed. `data/legal/sft_*.jsonl` holds the Claude set and is the only one Phase 2 uses.

## What it can still be used for

- **Teacher quality ablation.** Fine-tune on the Qwen set and on the Claude set with identical settings, then compare honesty retention. This tests whether noisy targets make honesty degrade faster. Pairing is exact because the ids match.
- **Faithfulness checker data.** `review/llm_verdicts.csv` has 100 labeled rewrites with error types. Together with the matching Claude rewrite of each clause, it gives good and bad rewrites of the same clause, useful for training or testing a judge or a hallucination detector.
- **Preference pairs.** Claude rewrite as chosen, Qwen rewrite as rejected, for DPO or reward model experiments on faithfulness.
- **Noisy label robustness.** A real example of label noise at about 38%, for experiments on how much target noise a model tolerates.
- **Judge calibration.** Compare an automatic judge's verdicts to the 100 graded rows.

Do not mix these rows into the main Phase 2 training or eval files.
