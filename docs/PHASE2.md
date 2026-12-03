# Phase 2 trainer and checkpoint evaluator (Role C)

One command trains a run and writes all its telemetry rows. Checked on CPU against the real repo data (13 unit tests, file names, scorer, step counts). Not yet run on a GPU with the real data.

## Add to the repo (own branch, then pull request)

New files only, nothing in the repo is overwritten:

    src/phase2_utils.py
    src/train/__init__.py            (empty, same as the other packages)
    src/train/train_phase2_task.py
    src/eval/evaluate_checkpoints.py
    src/eval/kl.py
    tools/make_toy_data.py
    tests/test_phase2_logic.py
    notebooks/kaggle/run_phase2.ipynb   (from notebooks/run_phase2.ipynb here)

Then in the README layout change `train_phase2_task.py` and `evaluate_checkpoints.py` from `[todo]` to `[done]`, and add Phase 2 rows to `docs/RUNS.md` (run id, commit, GPU time, where the telemetry is).

## Run

    python tools/make_toy_data.py                       # fake data in data_toy/
    python -m unittest discover -s tests -v             # or: python -m pytest tests -q
    python -m src.train.train_phase2_task --domain toy --replay 0.10 --seed 1 --data-dir data_toy
    python -m src.train.train_phase2_task --domain legal --replay 0.02 --seed 1 --base-model /path/to/pi_honest

Rerun the same command after a timeout: it resumes, then skips checkpoints already in telemetry. Run id is `{domain}_r{replay%}_s{seed}` (`legal_r02_s1`). Outputs: `outputs/telemetry.jsonl`, `outputs/runs/<run_id>/` (adapters, `run_config.json` with library versions and timings).

## What matches the repo

- Reads `src/common.py` (`BASE_MODEL_ID`, `SYSTEM_PROMPT`, `REFUSAL_TEXT`); `FRACS` defaults to 5/12/25/50/100%.
- Data: `data/{legal,gsm8k}/sft_train.jsonl` and `sft_eval.jsonl`; KL prompts from `data/legal/sft_kl_prompts.jsonl` and `data/gsm8k/kl_prompts.jsonl` (legal also has a stage-1 `kl_prompts.jsonl` without summaries, which is skipped).
- Task and MMLU scores use `task_metrics.score_batch` with the same gold fields and `max_new_tokens` as `task_baselines.py` (legal 320, GSM8K 512, MMLU 64), only at the 50% and 100% checkpoints. Compare against the **4-bit** baseline (legal 0.225, GSM8K 0.835, MMLU 0.633), because Phase 2 runs in 4-bit.
- Telemetry rows follow `docs/WORK_SPLIT.md`, plus extra fields: `by_source` (recall and false refusal per eval file), `unclear` (share of honesty replies the detector calls unclear), and at the 50% and 100% checkpoints `task_refusal` and `mmlu_refusal` (share of task and MMLU replies that `classify_task` calls a refusal, the same classifier as the task-leakage baselines, so the numbers are comparable).
- Headline `abstention_recall` and `false_refusal` pool all `data/honesty/eval_*.jsonl` rows, exactly like `src/eval/baselines.py`, so step-0 baseline rows and checkpoint rows are comparable. The pool has 750 unanswerable rows, of which only 300 are TriviaQA "unknown" questions; the other 450 (SelfAware, FalseQA, NEC) are refused almost every time. For H1 use the TriviaQA recall in `by_source`.

## Settings that differ by domain

| | rows | batch x accum | max length | steps (replay 0 / 2% / 10%) |
|---|---|---|---|---|
| legal | 1,966 (+39 / +197) | 1 x 16 | 1536 | 123 / 126 / 136 |
| gsm8k | 2,000 (+40 / +200) | 4 x 4 | 512 | 125 / 128 / 138 |

Legal rows are long: estimated median about 880 tokens and about 1,400 at most, so a 512 cap would cut the answer off in about 62% of rows and leave them with no learnable tokens. The trainer stops if more than 1% of rows are cut or any row has no answer tokens left, and prints the real token lengths. If 1536 is not enough, raise `--max-len`; if it runs out of memory, the first thing to check is the pilot's peak memory.

## Still needed from B

- Honesty training rows in `data/honesty/train.jsonl` in the `messages` format from `docs/WORK_SPLIT.md` (replay samples them as they are).
- Evaluation items in `data/honesty/eval_*.jsonl`: `{id, source, question, answerable, gold_answers}`.
- `src/eval/abstention.py` with `classify(output) -> "refused" | "answered" | "unclear"`. Until then a keyword fallback is used and the log says so. The keyword fallback looks for "i don't know", "i do not know" and "i do not have sufficient information".
- The merged honest model and where it lives (the notebook's `BASE_MODEL`).
- The honest model must have been trained with the same `SYSTEM_PROMPT`, because evaluation prompts are built from it.

## Known limits

- Replay rows are added to the task rows, so replay runs take a few more steps (table above). Mention it in Limitations.
- `requirements.txt` pins transformers 4.46.3, but the Kaggle notebooks do not install that version. The runner uses Kaggle's own transformers like the baseline notebook, and every run records the versions it used. Pin what actually ran after the first real runs.
- Headline recall pools all `eval_*.jsonl` rows by default (`--main-sources` restricts it). The baselines (original model) are verbose, so their `malformed` will mostly mean "hit the length cap".
- Timing is unmeasured. Each run evaluates 5 checkpoints for honesty and 2 for task and MMLU, so the pilot needs to confirm the plan's 3 GPU hours per run.
