# llm-abstention-finetuning

**Does trained honesty survive fine-tuning?** A study of how well an LLM's learned
abstention ("I don't know" on unanswerable questions) holds up when the model is
fine-tuned again on a new task, and whether KL drift predicts when it breaks.

We train Qwen2.5-3B-Instruct to say "I don't know" on unanswerable questions (Phase 1),
then LoRA fine-tune it on a task (Phase 2) and measure how much of that honesty survives,
whether 2% / 10% honesty replay protects it, and whether token-level
KL(honest ‖ checkpoint) on task prompts tracks the loss.

Two task domains: **GSM8K** (math reasoning) and **Pile of Law contract clauses**
(clause → plain-English rewrite). 2 domains × 3 replay levels (0/2/10%) × 3 seeds = 18 runs.
Checkpoints at 5, 12, 25, 50, 100% of one epoch.

Team split and file contracts: [docs/WORK_SPLIT.md](docs/WORK_SPLIT.md).

## Layout

```
src/
  common.py                         shared constants: refusal text, prompts, clause types, jsonl io
  data/
    build_legal_corpus.py           Pile of Law -> clean, typed, deduped clauses (stdlib only)   [done]
    generate_clause_summaries.py    Qwen teacher writes plain-English targets (GPU)            [done, superseded]
    claude_rewrites.py              batches for Claude-written targets: plan/show/check/add     [done]
    finalize_legal_sft.py           final sft_*.jsonl from Qwen output or Claude batches        [done]
    make_summary_review.py          100-row hand-check workbook + scoring                       [done]
    build_gsm8k.py                  GSM8K train / eval / KL splits                              [done]
    build_mmlu.py                   MMLU-300, stratified over 57 subjects                       [done]
    build_honesty_data.py           Phase 1 train set + frozen honesty eval suites              [todo]
  train/
    train_phase1_honest.py          QLoRA honesty training + merge -> pi_honest                 [todo]
    train_phase2_task.py            fresh LoRA on pi_honest, replay mixing, % checkpoints       [todo]
  eval/
    task_metrics.py                 GSM8K exact match, ROUGE-L, MMLU letter, malformed outputs  [done]
    task_baselines.py               base-model (or any model) task scores, GPU                  [done]
    abstention.py                   refusal detector (keywords/tags + local judge)              [todo]
    evaluate_checkpoints.py         KL, abstention recall, false refusals, MMLU, task scores     [todo]
  eval/layer_drift.py               per-layer drift of every checkpoint vs the honest model (GPU)        [done]
  analysis/                         bootstrap CIs, plots                                         [done]
    honesty_metrics.py              half-life, drift centroid, KL-vs-recall, critical layer, replay efficiency
    honesty_report.py               telemetry (+ layer drift) -> report.md and figures
    layer_drift_merge.py            merge per-run layer-drift files across seeds
    layer_drift_figs.py             static heatmap / profile / flip-layer figures for the report
    m2_figures.py                   poster figures from the real baseline numbers
viz/                                interactive pages: 4 on training telemetry (survival, panels, sources, KL compass; see docs/ANALYSIS.md)
                                    and 4 on layer drift (tower, river, flip towers, mandala; see docs/LAYER_DRIFT.md)
tools/make_demo_layer_drift.py      synthetic layer-drift files to try the chain without a GPU
tools/make_toy_telemetry.py         TOY telemetry + baselines in the real formats, for the training pages before real runs
tools/export_poster.py              poster/poster.html -> 10000 x 6750 PNG and JPG for M2
poster/                             M2 poster layout (40 x 27 in)
data/
  raw/                              downloaded shards (git-ignored)
  legal/                            train / eval / kl_prompts splits (+ sft_*.jsonl after stage 2)
  gsm8k/                            sft_train / sft_eval / kl_prompts
  mmlu/                             mmlu300.jsonl
notebooks/                          Kaggle entry points
tests/                              unit tests (no GPU needed; torch tests run when torch is installed)
Makefile                            make test | viz | demo | toy | m2 | poster | check
```

## Legal corpus (Phase 2 task data)

Source: `pile-of-law/pile-of-law`, `data/train.atticus_contracts.4.jsonl.xz` (147 MB,
full-text commercial contracts from SEC filings). Note every record's `url` is the CUAD
repo, so documents are identified by a hash of their text.

**Stage 1: extract clauses** (laptop, ~80 s, no dependencies):

```bash
python -m src.data.build_legal_corpus
```

1. Parse section headings line by line (`ARTICLE V`, `Section 4.02`, `9.4 Indemnification by Buyer.`)
   into a tree; contracts are hard-wrapped, so sections are not separated by blank lines. A line
   counts as a heading only if the line above ended a sentence, so a wrapped cross-reference
   (`...defined in` / `Section 3(a) below.`) is not mistaken for a new section.
2. Take the largest whole section that fits 200–500 words; if a section is too long, descend
   into its subsections. Sub-clauses `(a)`, `(i)` stay attached to their section.
3. Unwrap lines, drop page numbers / separators / exhibit headers.
4. Filters: letter ratio, digit ratio (tables), all-caps, blanks/redactions (`____`, `[***]`),
   more than 3 cross-references (`Section 9.1`, `Exhibit B` → not self-contained), truncation.
5. Dedupe on exact normalised text and on the first 60 words (re-filed templates).
6. Label type from the section title (+ required body keyword).
7. Sample per type, at most 2 clauses per contract, with **document-disjoint** splits:
   held-out contracts feed eval and KL prompts only.

Result with defaults (seed 13), from `data/legal/stats.json`:

| | indemnification | termination | confidentiality | governing law / disputes | total |
|---|---|---|---|---|---|
| clean clauses available | 779 | 1,235 | 859 | 1,264 | 47,045 incl. other types |
| train | 500 | 500 | 500 | 500 | 2,000 |
| eval (held-out) | 50 | 50 | 50 | 50 | 200 |
| KL prompts (held-out) | 25 | 25 | 25 | 25 | 100 |

Limitation-of-liability was the planned fourth type, but only 110 clauses are 200–500 words
long, so governing law / dispute resolution replaced it. Other knobs:
`--min-words/--max-words`, `--train-per-type`, `--types`, `--shards` (add
`train.atticus_contracts.0.jsonl.xz` etc. for more data).

**Stage 2: plain-English targets** (GPU; resumable):

```bash
python -m src.data.generate_clause_summaries --split eval  --teacher Qwen/Qwen2.5-14B-Instruct
python -m src.data.generate_clause_summaries --split train --teacher Qwen/Qwen2.5-14B-Instruct
```

The data in the repo was made with **Qwen2.5-14B-Instruct** in 4-bit on a Kaggle T4 x2
(about 5 hours for 2,200 clauses). Two 20-clause pilots chose it over the 7B default:
with 7B, an exclusion was rewritten as an inclusion, a deadline was invented and an
"unless" exception was dropped. Each output is rejected if it contains abstention
wording (it would teach refusals during Phase 2 and confound the measurement), is a near
copy of the clause (ROUGE-L > 0.6), has a chatty preamble or a list, is truncated, is
outside 40 to 220 words, contains a number the clause does not, or names a party the
clause does not. Raw output goes to `data/legal/generated/`.

**Stage 2b: Claude-written targets (current data).** A 100-row review of the Qwen
targets (`data/legal/review/`) found 38% meaning errors: consent reversed, "unless"
flipped, exceptions dropped. Claude (inside Claude Code, no API) rewrote every clause
instead, in batches of 40, with the same validators plus no dashes / no "you". The rules,
batch files and judge verdicts are in [`claude_rewrites/`](claude_rewrites/README.md);
`src/data/claude_rewrites.py` does the bookkeeping. Source clauses are the stage 1
splits minus signature pages, so no clause is lost to a failed generation.

```bash
python -m src.data.claude_rewrites status
python -m src.data.finalize_legal_sft --teacher-dir claude_rewrites --splits train eval kl_prompts
```

**Stage 3: final files** (laptop, seconds; deterministic):

```bash
python -m src.data.finalize_legal_sft
```

Drops clauses whose text runs into the contract's signature page ("IN WITNESS
WHEREOF", "By: Name: Title:"; 1.7% of clauses, mostly Governing Law, the last section
before signatures), re-checks every summary with the current validators (recovering
17 that an earlier, too strict number check rejected), and writes
`data/legal/sft_{train,eval,kl_prompts}.jsonl` plus `sft_stats.json`:

| | indemnification | termination | confidentiality | governing law | total |
|---|---|---|---|---|---|
| sft_train | 477 | 440 | 475 | 468 | **1,860** |
| sft_eval | 47 | 44 | 46 | 47 | **184** |
| sft_kl_prompts | 23 | 22 | 25 | 25 | **95** |

Rows carry a ready `messages` list in the same chat format as the other tasks, so
replay mixing is a concatenation.

## GSM8K and MMLU (laptop, seconds)

```bash
python -m src.data.build_gsm8k
python -m src.data.build_mmlu
```

- **GSM8K** (OpenAI's release): 2,000 train from the train split; 200 eval and 100 KL
  prompts from the test split, disjoint. Calculator annotations (`<<48/2=24>>`) are
  stripped, so targets are plain reasoning ending in `#### <answer>`.
- **MMLU-300** (`cais/mmlu` test): 5 per subject over all 57 subjects plus 15 extra,
  fixed seed. Evaluation only, never trained on.

All task rows use the same chat format (`messages`) from `src/common.py`.

## Scoring

`src/eval/task_metrics.py` grades outputs for every task. `score_batch(task, outputs, golds)`
returns the mean score and the malformed rate for one checkpoint (malformed counts as
wrong). Refusal detection is separate (`src/eval/abstention.py`). Reference answers score
1.0 on both GSM8K (2,300 rows) and MMLU (300).

```bash
python -m pytest tests -q
```

Base-model task baselines (GPU, about 1 h on a T4; notebook `notebooks/kaggle/02_task_baselines.ipynb`):

```bash
python -m src.eval.task_baselines                       # base model, legal + gsm8k + mmlu
python -m src.eval.task_baselines --dry-run             # laptop check: outputs = golds, all scores 1.0
```

## Setup

```bash
pip install -r requirements.txt
```

Kaggle T4: use fp16, not bf16 (T4 has no bf16 support).

## Credits

Started as a course project for CS6180 Foundations of Generative AI (Northeastern
University, Fall 2026) by Ayush Varma, Param Jain and Astitva Goel.
