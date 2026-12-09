# Step-0 control: pi_honest_v4 before any Phase 2 fine-tuning

Same 4-bit eval as the Phase 2 checkpoints (greedy, 64 new tokens, 1,050 honesty items).
Gives the "start" point the Phase 2 telemetry lacks (first logged checkpoint is 5% of the epoch).

- Slurm job: 12512331 (d1020 00:25:39 COMPLETED)
- GPU: Tesla V100-SXM2-32GB, fp16, 4-bit NF4
- Commit: 88ee7da
- Libraries: 
- Script: job_step0.sh, log: job.log

Files:
- baselines.jsonl: one row per model (base, prompted, pi_honest), telemetry schema, step 0. Pass as --baseline.
- task_leakage.jsonl: step-0 task refusal per (model, domain).
- baseline_outputs/, task_leakage_outputs/: every reply with its label (for error analysis).
- task_baselines/: pi_honest_v4 task score (legal ROUGE-L, GSM8K exact match) and MMLU-300.
