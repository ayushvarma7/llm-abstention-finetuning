# Run L5: Legal clause summaries, KL prompts

One Kaggle "Save & Run All" run. Its row in the run log is **L5** in `docs/RUNS.md`.

| | |
|---|---|
| Kaggle notebook | `01b_data_legal_kl_summaries`, Version 1 (Save & Run All); saved as `notebooks/kaggle/01b_data_legal_kl_summaries.ipynb`. |
| Repo code it cloned | `1a609cb` (tag `legal-data-v1`) |
| Teacher model | `Qwen/Qwen2.5-14B-Instruct` at revision `cf98f3b3bbb457ad9e2bb7baf9a0125b6b88caa8` |
| Hardware and time | Tesla T4 x2, 20 min (1,214 s) |
| Result | 97 kept / 3 rejected |

## Outputs

The run's raw output is the teacher's summaries. The copies used by the project live
in `data/legal/generated/`; the fingerprints (SHA-256, first 16 characters) show they
are exactly what Kaggle produced.

| File | Rows | SHA-256 | Copy in repo | Match |
|---|---|---|---|---|
| `sft_kl_prompts.jsonl` | 97 | `1f19433ab24812b9` | `data/legal/generated/sft_kl_prompts.jsonl` | identical |
| `rejected_kl_prompts.jsonl` | 3 | `9918987959287921` | `data/legal/generated/rejected_kl_prompts.jsonl` | identical |

## What is in this folder

- `MANIFEST.md`: this file.
- `huggingface_repos.json`: Kaggle's record of the exact model files downloaded.
- `kaggle_output/`: the run's full saved output folder as downloaded from Kaggle (a copy
  of the repo at the commit above, plus the generated files). Kept on the owner's
  machine only; not committed to git, because every file in it is either already in
  `data/legal/generated/` or reproducible from the commit above.
