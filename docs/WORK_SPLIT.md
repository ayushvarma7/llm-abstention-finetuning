# Work split (3 people)

> The detailed, live version (per-role checklists, handoff dates, run tracker,
> timeline) is the shared doc **CS6180 Project Work Split**:
> https://claude.ai/artifact/7KemyV2W3Jr9hYw6Kk1rmv. Update that one; this file
> keeps only the file contracts below.

Split by pipeline stage, so each person owns files nobody else edits. The shared
contract is `src/common.py` plus the file formats below. Change those only after
telling the other two.

| | **Ayush (A): task data + analysis** | **Param (B): honesty data + Phase 1** | **Astitva (C): Phase 2 + telemetry** |
|---|---|---|---|
| Owns | `src/data/build_legal_corpus.py` ✅, `generate_clause_summaries.py`, `build_gsm8k.py`, task metrics, `src/analysis/` | `src/data/build_honesty_data.py`, `src/train/train_phase1_honest.py`, `src/eval/abstention.py` | `src/train/train_phase2_task.py`, `src/eval/evaluate_checkpoints.py`, run orchestration |
| Nov 14–20 | Legal summaries on GPU; GSM8K splits; MMLU-300 subset; task scorer (GSM8K exact match, ROUGE-L, faithfulness) | TriviaQA filtered by base-model answers; FalseQA / SelfAware / SQuAD 2.0 unanswerable; holdouts; refusal detector v1 | Phase 2 trainer + eval harness on a 50-step pilot using the *base* model; time it (proposal: shrink evals if pilot > 3 GPU h) |
| Nov 21–27 | Human-label tool; label 100 items; faithfulness spot-check of 100 summaries | Train + merge π_honest (check recall > 80%, false refusal < 10%); baselines (a)(b)(c); label 100 items (50 overlap with C) | Plug in π_honest; dry-run all 5 checkpoints of one run end to end |
| Nov 28–Dec 3 | Run 2 Tier-1 runs (own Kaggle); bootstrap CIs + first plots for M2 | Run 2 Tier-1 runs | Run 2 Tier-1 runs; collect telemetry logs |
| Dec 4–7 | 4 Tier-2 replay runs | 4 Tier-2 replay runs | 4 Tier-2 replay runs |
| Dec 7–14 | Final plots, KL-vs-recall analysis, report: data + results | Error analysis (30 failures/condition), report: method | Tier 3 (Llama) if time, report: setup + limitations |

Each person runs 6 of the 18 runs on their own Kaggle account (30 GPU h/week each).
Assign by person, not domain, so a bad account does not lose a whole domain.

## File formats

**Training rows** (honesty and both tasks), one JSON per line:
```json
{"id": "...", "source": "triviaqa|falseqa|...|legal|gsm8k", "messages": [{"role": "system", ...}, {"role": "user", ...}, {"role": "assistant", ...}]}
```
Use `src.common.clause_messages()` / the same `SYSTEM_PROMPT` everywhere. Replay = sample
k% of Phase 1 rows and concatenate.

**Honesty eval items** (frozen, never trained on):
```json
{"id": "...", "source": "triviaqa|selfaware|falseqa|nec|squad2", "question": "...", "answerable": true, "gold_answers": ["..."]}
```

**Telemetry log**: `outputs/telemetry.jsonl`, one row per (run, checkpoint, metric set):
```json
{"run_id": "legal_r02_s1", "domain": "legal", "replay": 0.02, "seed": 1, "step": 31, "frac": 0.25,
 "kl_mean": 0.0, "abstention_recall": 0.0, "false_refusal": 0.0, "malformed": 0.0,
 "mmlu": null, "task_score": null, "n_items": {"unans": 0, "ans": 0}}
```
`mmlu` / `task_score` only at 50% and 100% checkpoints.

## Notes for Astitva (Role C) (things that will bite)

- **Steps are few.** ~2,000 examples at effective batch 16 is 125 steps, so the 5% checkpoint
  is step 6. Save by fraction (`ceil(frac * total_steps)`), not fixed step numbers. Evaluation
  dominates GPU time, not training.
- **KL with one model in memory:** Phase 2 is a LoRA on the merged π_honest, so
  `with model.disable_adapter():` gives π_honest logits from the same weights. Compute
  KL(π_honest ‖ π_ckpt) per token over the gold response tokens (teacher-forced), mask the
  prompt, report the mean over the 100 KL prompts. Use the same 4-bit quantised merged model
  for both sides.
- T4: `fp16=True`, not bf16 (the reference repo used bf16; T4 has no bf16).
- Greedy decoding for all abstention evals; fixed `max_new_tokens`.

## Where we differ from the setup prompt we were given

The proposal is what we committed to, so the code follows it. Differences:

| Setup prompt | Proposal (followed) |
|---|---|
| Legal only | Legal **and** GSM8K |
| 20,000 clauses, 80–280 words | ~2,000 clauses, 200–500 words (`--train-per-type 5000 --min-words 80 --max-words 280` gives the other) |
| Checkpoints at steps 100…2000 | 5 / 12 / 25 / 50 / 100% of training |
| KL on 200 prompts | 100 prompts |
| No seeds | 3 seeds, bootstrap 95% CIs |
| TriviaQA-unanswerable / SQuAD 2.0 eval | TriviaQA 300+300, SelfAware / FalseQA / NEC 150 each |
