# Per-layer drift, 18 V100 Phase 2 runs

Slurm job 12512334 (d1009, 47 min, COMPLETED), commit bddc8f2, base pi_honest_v4, 4-bit, defaults (40 KL prompts, 64 tokens, 3 river questions).
One json per run; merged (seeds averaged) into viz/layer_drift.json by src.analysis.layer_drift_merge.
Check: final-layer KL is within about 4% of the telemetry kl_mean (gsm8k_r10_s3: 0.410 vs 0.399), using 40 of 95 prompts.
