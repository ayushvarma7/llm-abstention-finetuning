# This week (Role A, Ayush)

Status: legal targets are done (Claude-written, judged, merged). Phase 2 training code (Role C) and the honest model (Role B) are not in the repo yet, so the GPU work Role A can run now is the baselines.

## 1. Before any GPU run

Commit and push the new data and code so Kaggle clones them (nothing is committed yet): `claude_rewrites/`, `data/legal/sft_*.jsonl`, `data/legal/sft_stats.json`, `src/data/claude_rewrites.py`, `src/data/finalize_legal_sft.py`, `src/eval/task_baselines.py`, `notebooks/kaggle/02_task_baselines.ipynb`, README and docs. Optional first: paste a few `claude_rewrites/batch_NN_review.csv` files into Gemini with your judge prompt as a cross-check.

## 2. GPU run now (about 2 to 3 h of the 10+)

Kaggle, GPU T4 x2, notebook `notebooks/kaggle/02_task_baselines.ipynb`, Save & Run All. It scores the base Qwen2.5-3B-Instruct on legal eval (ROUGE-L vs the new references), GSM8K eval and MMLU-300, once in fp16 and once in 4-bit. Output: `outputs/baselines/base_*_summary.json`; copy them into `runs/` with a MANIFEST like L3 and L5 and add a row to `docs/RUNS.md`.

## 3. Laptop (no GPU)

- Pick the 100-item subset you label by hand (the Role A label task in `docs/WORK_SPLIT.md`): `python -m src.data.claude_rewrites review 2 3 --out review_sample.xlsx` makes a grading workbook.
- Start `src/analysis/` (bootstrap CIs, plots) on the baseline JSONs.

## 4. Waiting on teammates

- Param: pi_honest (merged model). Then run `python -m src.eval.task_baselines --model <path> --tag pi_honest` (about 1 h).
- Astitva: `train_phase2_task.py` and `evaluate_checkpoints.py`. Your 6 Tier-1 runs (Nov 28 to Dec 3) need these; the legal data they read is `data/legal/sft_train.jsonl`, KL prompts `data/legal/sft_kl_prompts.jsonl`.
