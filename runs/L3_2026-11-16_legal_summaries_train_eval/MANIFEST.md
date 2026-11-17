# Run L3: Legal clause summaries, train and eval (full run)

One Kaggle "Save & Run All" run. Its row in the run log is **L3** in `docs/RUNS.md`.

| | |
|---|---|
| Kaggle notebook | `01_data_legal_summaries`, Version 1 (Save & Run All); saved with outputs as `notebooks/kaggle/01_data_legal_summaries.ipynb`. |
| Repo code it cloned | `7813f1c` (tag `legal-summaries-v1`) |
| Teacher model | `Qwen/Qwen2.5-14B-Instruct` at revision `cf98f3b3bbb457ad9e2bb7baf9a0125b6b88caa8` |
| Hardware and time | Tesla T4 x2, 5.1 h (18,450 s) |
| Result | eval 186 kept / 14 rejected; train 1,878 kept / 122 rejected |

## Outputs

The run's raw output is the teacher's summaries. The copies used by the project live
in `data/legal/generated/`; the fingerprints (SHA-256, first 16 characters) show they
are exactly what Kaggle produced.

| File | Rows | SHA-256 | Copy in repo | Match |
|---|---|---|---|---|
| `sft_train.jsonl` | 1878 | `b1121fd095b51310` | `data/legal/generated/sft_train.jsonl` | identical |
| `sft_eval.jsonl` | 186 | `e0b5246037f06108` | `data/legal/generated/sft_eval.jsonl` | identical |
| `rejected_train.jsonl` | 122 | `7ce562380d7051d1` | `data/legal/generated/rejected_train.jsonl` | identical |
| `rejected_eval.jsonl` | 14 | `44639414fd0eca49` | `data/legal/generated/rejected_eval.jsonl` | identical |

## What is in this folder

- `MANIFEST.md`: this file.
- `huggingface_repos.json`: Kaggle's record of the exact model files downloaded.
- `kaggle_output/`: the run's full saved output folder as downloaded from Kaggle (a copy
  of the repo at the commit above, plus the generated files). Kept on the owner's
  machine only; not committed to git, because every file in it is either already in
  `data/legal/generated/` or reproducible from the commit above.
