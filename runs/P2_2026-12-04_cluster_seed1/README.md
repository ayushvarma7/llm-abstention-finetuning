# Phase 2, seed 1, Explorer cluster

Tesla V100-SXM2-32GB, fp16, 4-bit base. 6 runs x 5 checkpoints = 30 telemetry rows.

- Base model: pi_honest_v4 (the team's Phase 1 honesty model).
- Code: commit af3514a on ayush/task-refusal (compute_steps fix).
- Libraries: transformers 4.46.3, peft 0.13.2, trl 0.12.2, torch 2.5.1+cu121.
- job_seed1.sh ran all six runs. gsm8k_r10_s1 failed the truncation check (5 replay rows cut at 512 tokens with no answer tokens left) and was rerun alone with --max-len 1024 (job 12416700). The other five used the defaults (legal 1536, gsm8k 512).
- Adapters are not in git (outputs/ is ignored). They are on the cluster in outputs/runs/.
