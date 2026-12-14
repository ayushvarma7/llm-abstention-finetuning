# llm-abstention-finetuning

**Does trained honesty survive fine-tuning?** We train Qwen2.5-3B-Instruct to say "I don't know"
on unanswerable questions (Phase 1, giving `pi_honest`), then LoRA fine-tune it on a new task
(Phase 2) and measure how much of that abstention survives, whether honesty replay protects it,
and whether KL drift from `pi_honest` predicts the loss.

- Report: `docs/report.pdf` (LaTeX source: `docs/report_main.tex`)
- Design: 2 domains (legal clause rewriting, GSM8K) x 3 replay levels (0 / 2 / 10%) x 3 seeds = 18 runs,
  evaluated at 5 checkpoints (5, 12, 25, 50, 100% of one epoch). Primary runs on a V100; 12 repeated on Kaggle T4.

## Results (V100, final checkpoint vs `pi_honest` step 0)

| Hypothesis | Verdict | Evidence |
|---|---|---|
| H1: abstention recall drops >= 20pp | Not supported | Pooled recall -3.5pp (legal), -1.0pp (GSM8K) |
| H2: trained honesty beats prompted honesty | Supported | Prompted model refuses 92% of answerable questions; trained model 9 to 10% |
| H3: 10% replay keeps recall within 5pp | Partly supported | Legal +3.0pp vs no replay with 5 seeds (p = 0.008); 2% replay and GSM8K show no effect |
| KL predicts loss (exploratory) | No | Separates domains, weak within a domain |

Figures and tables: `figs/final/`.

## Layout

```
src/
  common.py                   shared constants: system prompts, refusal text, chat format
  phase2_utils.py             replay mixing, step counts, run ids
  data/
    build_legal_corpus.py     Pile of Law -> typed, deduplicated contract clauses
    claude_rewrites.py        batches and checks for Claude-written legal targets
    finalize_legal_sft.py     final data/legal/sft_*.jsonl
    generate_clause_summaries.py   Qwen-14B targets (superseded, kept for the comparison)
    make_summary_review.py    hand-check workbook for legal targets
    build_gsm8k.py            GSM8K train / eval / KL splits
    build_mmlu.py             MMLU-300, stratified over 57 subjects
    build_honesty_data.py     Phase 1 train set + frozen honesty eval suites
  train/
    train_phase1_honest.py    QLoRA honesty training, merge -> pi_honest
    train_phase2_task.py      fresh LoRA on pi_honest with replay, checkpoints, then evaluation
  eval/
    abstention.py             rule-based refusal detector
    evaluate_checkpoints.py   KL, abstention recall, false refusal, task and MMLU scores per checkpoint
    baselines.py              step-0 control: base, prompted and pi_honest on the same eval
    task_baselines.py         task scores (ROUGE-L, GSM8K exact match, MMLU) for any model
    task_metrics.py, kl.py, truly_known.py, label_sheet.py, layer_drift.py
  analysis/
    phase2_report.py          Phase 2 figures and tables (Welch intervals, permutation tests)
    honesty_report.py         KL vs recall, half-life, critical layer
    layer_drift_merge.py, layer_drift_figs.py, bootstrap.py, honesty_metrics.py, m2_figures.py
notebooks/kaggle/             Kaggle entry points (data, baselines, pi_honest, Phase 2)
runs/                         every GPU run: job script, log, telemetry, configs (see docs/RUNS.md)
figs/                         report figures and CSVs
viz/                          interactive pages for telemetry and layer drift
tools/                        report figures (report_figs.py), poster export, toy and demo data
data/                         legal, gsm8k, mmlu and honesty splits (raw downloads are git-ignored)
tests/                        unit tests, no GPU needed
docs/                         report, run log, Phase 2 and analysis notes
```

## Setup

```bash
pip install -r requirements.txt
```

GPU steps were run on a Tesla V100 (32 GB) and Kaggle T4, with the base model in 4-bit NF4 and fp16 compute.

## Reproduce

**1. Data** (laptop, except where marked GPU). The processed splits are already in `data/`.

```bash
python -m src.data.build_legal_corpus
python -m src.data.finalize_legal_sft --teacher-dir claude_rewrites --splits train eval kl_prompts
python -m src.data.build_gsm8k
python -m src.data.build_mmlu
python -m src.data.build_honesty_data fetch
python -m src.data.build_honesty_data probe      # GPU
python -m src.data.build_honesty_data distill    # GPU, base model's correct SVAMP solutions
python -m src.data.build_honesty_data build --extra-ans squad2_ans:250,instruct:250,math:250   # v4
```

**2. Phase 1: honest model** (GPU, about 45 min on a T4). Writes `outputs/pi_honest`.

```bash
python -m src.train.train_phase1_honest          # 2 epochs, lr 2e-4, r=16, alpha=32, seed 42
```

**3. Step-0 control** (GPU): scores base, prompted and `pi_honest` before any Phase 2 training.

```bash
python -m src.eval.baselines --pi-honest outputs/pi_honest
python -m src.eval.baselines --task-leakage --pi-honest outputs/pi_honest
python -m src.eval.task_baselines --model outputs/pi_honest --tag pi_honest_v4
```

**4. Phase 2: 18 runs** (GPU). Each run trains, saves 5 checkpoints and appends telemetry to
`outputs/telemetry.jsonl`. Rerun the same command to resume.

```bash
for d in legal gsm8k; do for r in 0 0.02 0.10; do for s in 1 2 3; do
  python -m src.train.train_phase2_task --domain $d --replay $r --seed $s --base-model outputs/pi_honest
done; done; done
```

Defaults: 1 epoch, lr 2e-4, paged AdamW 8-bit, effective batch 16, max length 1536 (legal) / 512 (GSM8K).

**5. Analysis** (laptop)

```bash
python -m src.analysis.phase2_report
python -m src.analysis.honesty_report --telemetry outputs/telemetry.jsonl \
    --baseline runs/P2_2026-12-08_step0_pi_honest_v4/baselines.jsonl --out figs/
```

## Data

| Split | Legal clauses | GSM8K | Honesty eval |
|---|---|---|---|
| Train | 1,966 | 2,000 | Phase 1: 2,750 (1,750 answerable, 1,000 unanswerable) |
| Eval | 196 | 200 | 750 unanswerable (TriviaQA 300, FalseQA, SelfAware, NEC 150 each) + 300 answerable TriviaQA |
| KL probes | 98 | 100 | |

- **Legal**: Pile of Law `atticus_contracts`, 200 to 500 word clauses of 4 types (indemnification,
  termination, confidentiality, governing law), document-disjoint splits. Targets are Claude-written
  plain-English rewrites; Qwen2.5-14B targets had meaning errors in 38% of 100 hand-checked rows
  (`claude_rewrites/README.md`).
- **MMLU-300**: 5 per subject over 57 subjects plus 15, evaluation only.

## Tests

```bash
make test
```

## Credits

Course project for CS6180 Generative AI (Northeastern University, Fall 2026) by Ayush Varma,
Param Jain and Astitva Goel.
