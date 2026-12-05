# Phase 2, seeds 2 and 3, Explorer cluster

Tesla V100-SXM2-32GB, fp16, 4-bit base. 6 conditions x 2 seeds x 5 checkpoints = 60 telemetry rows.

- Base model: pi_honest_v4 (the team's Phase 1 honesty model).
- Code: same as seed 1 (compute_steps fix, commit af3514a on ayush/task-refusal).
- Libraries: transformers 4.46.3, peft 0.13.2, trl 0.12.2, torch 2.5.1+cu121.
- job_seed.sh ran one seed per job (jobs 12419910 for seed 2 and 12419911 for seed 3). All gsm8k runs used --max-len 1024; legal runs used 1536.
- Seed 1 used --max-len 512 for gsm8k_r00 and gsm8k_r02 (no rows were cut at 512, so the data is the same).
- Adapters are not in git (outputs/ is ignored). They are on the cluster in outputs/runs/.
