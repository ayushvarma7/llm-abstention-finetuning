# Run log

Every GPU run that produced data or results, in order. Each row points to the
Kaggle notebook version that ran it (code, logs and outputs are kept there) and
the repo commit it cloned. Completed notebooks are also saved, with outputs, in
`notebooks/kaggle/`. Interactive pilots are listed for the decisions they drove,
but only saved versions ("Save & Run All") produce data we keep.

Kaggle account: `ayushvarma505` (Ayush). GPU: Tesla T4 x2, fp16, 4-bit (bitsandbytes NF4).

Each saved Kaggle run also has a folder in `runs/`, named `<log id>_<date>_<what it made>`,
with a `MANIFEST.md` (notebook version, commit, model revision, output fingerprints) and the
model download record. The full Kaggle output folder sits next to it on the owner's machine
(`kaggle_output/`, not in git).

| Log id | Folder |
|---|---|
| L3 | [`runs/L3_2026-11-16_legal_summaries_train_eval/`](../runs/L3_2026-11-16_legal_summaries_train_eval/MANIFEST.md) |
| L5 | [`runs/L5_2026-11-17_legal_summaries_kl_prompts/`](../runs/L5_2026-11-17_legal_summaries_kl_prompts/MANIFEST.md) |

Teacher model for L3 and L5: `Qwen/Qwen2.5-14B-Instruct` at Hugging Face revision `cf98f3b3bbb4`.

## Legal task data (Role A, Ayush)

| # | Date | Notebook (Kaggle) | Commit | Teacher | Clauses | GPU time | Result |
|---|---|---|---|---|---|---|---|
| L1 | 2026-11-16 | `01_data_legal_summaries`, interactive pilot | `e500af9` | Qwen2.5-7B-Instruct | 20 eval | ~1 min generation | 20/20 passed the checks, but 3 of 5 hand-checked had meaning errors (exclusion read as inclusion, invented deadline, dropped "unless") |
| L2 | 2026-11-16 | `01_data_legal_summaries`, interactive pilot | `be83579` | Qwen2.5-14B-Instruct | 20 eval | ~2 min generation | All 4 earlier errors fixed; 19/20 faithful. One summary renamed parties using example names from the prompt |
| L3 | 2026-11-16 | `01_data_legal_summaries`, Version 1 (Save & Run All); saved in `notebooks/kaggle/` | `7813f1c` (tag `legal-summaries-v1`) | Qwen2.5-14B-Instruct | 200 eval + 2,000 train | 5.1 h (18,450 s) | Raw: eval 186 kept / 14 rejected; train 1,878 / 122 |
| L4 | 2026-11-17 | laptop, `finalize_legal_sft` | tag `legal-data-v1` | n/a | 2,200 | seconds | Final: train 1,860, eval 184 (see below) |
| L5 | 2026-11-17 | `01b_data_legal_kl_summaries`, Version 1 (Save & Run All); saved in `notebooks/kaggle/` | `1a609cb` (tag `legal-data-v1`) | Qwen2.5-14B-Instruct | 100 KL prompts | 20 min (1,214 s) | Raw: 97 kept / 3 rejected |
| L6 | 2026-11-17 | laptop, `finalize_legal_sft --splits train eval kl_prompts` | (this commit) | n/a | 100 | seconds | Final KL prompts: 95 (2 signature pages dropped); train and eval files unchanged |

## Decisions and why

- **Teacher 7B to 14B (after L1).** The 7B teacher passed every automatic check but
  changed meaning in 3 of 5 risky clauses we read by hand. A 14B teacher in 4-bit
  still fits a T4 and fixed all of them in L2.
- **Prompt v2 (after L1).** Exceptions and exclusions must stay explicit; numbers
  copied exactly; vague words ("promptly") never made specific; one paragraph, no lists.
- **Party-name rule and check (after L2).** The prompt's example names ("the Company,
  the Executive") were copied into a clause that only said "Indemnifying Party".
  Example removed; summaries naming a party role the clause never uses are rejected.
- **Number check made smarter (after L3).** It flagged "$2,500" against "$2,500.00",
  "50" against "fifty", "$50 million" against "$50,000,000". Fixed; 17 rejected
  summaries recovered. Real inventions ("promptly" to "within 2 days") still rejected.
- **Signature pages dropped (after L3).** A spot check found clauses (1.7%, mostly
  Governing Law) that run into the contract's signature page. Stage 1 was not
  rebuilt, because that reshuffles every split; `finalize_legal_sft` drops them.

## Final legal data (L4)

| | indemnification | termination | confidentiality | governing law | total |
|---|---|---|---|---|---|
| sft_train | 477 | 440 | 475 | 468 | 1,860 |
| sft_eval | 47 | 44 | 46 | 47 | 184 |

| sft_kl_prompts | 23 | 22 | 25 | 25 | 95 |

KL prompts are never trained on or scored: each clause and its summary is the fixed text
both the honest model and each checkpoint read when measuring KL drift.

Details: `data/legal/sft_stats.json`. Raw teacher output: `data/legal/generated/`.

## Notebook housekeeping

- Cell 5 of notebooks 01 and 01b ends with `rm -f data/legal/sft_eval.jsonl ...`, left over
  from clearing pilot output. Since `data/legal/sft_eval.jsonl` became the final eval file,
  that line deletes it on the Kaggle machine (no effect on the repo). Remove it before
  reusing either notebook.

## Phase 1 and Phase 2 runs

### Phase 1: honest model (Param, Kaggle notebook `pi-honest-phase1`, Tesla T4, 4-bit NF4, fp16)

| Run | Date | Notebook version | Data | Result on the honesty suite and task prompts | Decision |
|---|---|---|---|---|---|
| P1-v1 | 2026-11-25 | Version 4 (scriptVersionId 374230096) | 250 unknown-TriviaQA refusals | recall 0.835, false refusal 0.150 | Failed gate (over-refuses) |
| P1-v2 | 2026-11-25 | Version 4 (scriptVersionId 374230096) | 125 unknown-TriviaQA refusals | recall 0.800, false refusal 0.100; task refusal legal 99%, GSM8K 100% (L10) | Rejected: refuses task prompts |
| P1-v3 | 2026-12-01 | Version 6 (scriptVersionId 376828023) | v2 + 250 answerable SQuAD 2.0 + 250 Dolly with context | recall 0.816, false refusal 0.133; task refusal legal 0.5%, GSM8K 96% | Rejected: still refuses GSM8K |
| P1-v4 | 2026-12-01 | Version 6 (scriptVersionId 376828023), data commit `4913625` | v3 + 250 self-distilled SVAMP (2,750 rows) | 344 steps, about 45 min; recall 0.805, false refusal 0.093; task refusal legal 0.5%, GSM8K 0% | Passed gate; this is `pi_honest` for all Phase 2 runs |

Gate (fixed before training): recall > 0.80 and false refusal < 0.10; task refusal <= 5% on GSM8K and legal added after v2.
Same model on the V100 step-0 control: recall 0.797, false refusal 0.127 (`runs/P2_2026-12-08_step0_pi_honest_v4/`).

### Phase 2 runs

| Folder | Hardware | Runs |
|---|---|---|
| `runs/P2_2026-12-04_cluster_seed1/` | V100 | 6 (seed 1, both domains, 3 replay levels) |
| `runs/P2_2026-12-05_cluster_seeds23/` | V100 | 12 (seeds 2 and 3) |
| `runs/P2_2026-12-09_legal_seeds45/` | V100 | 4 (legal, 0% and 10% replay, seeds 4 and 5) |
| `runs/P2_2026-12-05_kaggle_t4/` | Kaggle T4 (assumed, GPU not recorded) | 6 |
| `runs/P2_2026-12-06_param_tiers/` | Kaggle T4 | 6 (legal_r00_s2, gsm8k_r00_s1, legal_r02_s3, legal_r10_s2, gsm8k_r02_s2, gsm8k_r10_s3) |
| `runs/P2_2026-12-08_step0_pi_honest_v4/` | V100 | step-0 control: base, prompted, pi_honest |
| `runs/P2_2026-12-08_layer_drift/` | V100 | per-layer KL |

## Claude-written legal targets (Role A, Ayush)

| # | Date | Where | Writer | Clauses | Result |
|---|---|---|---|---|---|
| L7 | 2026-11-17 to 2026-11-22 | Claude Code (no GPU), `claude_rewrites/` | Claude Opus 5.5 and Sonnet 5.5 | 2,260 (196 eval, 98 KL, 1,966 train) | All pass the stage 2 validators. Independent Claude judge over 2,240 rows: 2,170 Faithful, 55 Minor, 15 Error, Errors fixed |
| L8 | 2026-11-22 | laptop, `finalize_legal_sft --teacher-dir claude_rewrites --splits train eval kl_prompts` | n/a | 2,260 | Final files replace the Qwen ones: sft_train 1,966, sft_eval 196, sft_kl_prompts 98. The Qwen files stay in git history and in `data/legal/generated/` |
| L9 | 2026-11-22 | Kaggle T4 x2, `notebooks/kaggle/02_task_baselines.ipynb` (commit b5b04fd) | Qwen2.5-3B-Instruct, greedy | legal 196, GSM8K 200, MMLU 300 | fp16: legal ROUGE-L 0.257, GSM8K 0.855, MMLU 0.657. 4-bit NF4: legal 0.225, GSM8K 0.835, MMLU 0.633. No malformed outputs. Run time about 34 min |
| L10 | 2026-11-26 | Kaggle T4 x2, `notebooks/kaggle/03_pi_honest_baseline.ipynb` (commit 8b54b2c) | pi_honest v2 (Param's `pi-honest-phase1`), 4-bit, greedy | legal 196, GSM8K 200, MMLU 300 | Task scores collapse: legal ROUGE-L 0.027, GSM8K 0.000, MMLU 0.300. Refusal rate on answerable task prompts: legal 99.0%, GSM8K 100%, MMLU 61.7%. Base model 4-bit (L9) was 0.225 / 0.835 / 0.633 |

Why: the 100-row hand check of the Qwen targets found 38% meaning errors (see `data/legal/review/`).
