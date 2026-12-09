#!/bin/bash
#SBATCH --job-name=step0
#SBATCH --partition=gpu
#SBATCH --gres=gpu:v100-sxm2:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=32G
#SBATCH --time=04:00:00
#SBATCH --output=logs/%j.out

export HF_HOME=/projects/AIMES/varma.ay/hf_cache
cd /projects/AIMES/varma.ay/llm-abstention-finetuning
PI=/projects/AIMES/varma.ay/kaggle_out/repo/outputs/pi_honest_v4
PY=/projects/AIMES/varma.ay/envs/honesty/bin/python

echo "=== honesty baselines $(date) ==="
$PY -m src.eval.baselines --pi-honest $PI || echo "FAILED: baselines"
echo "=== task leakage $(date) ==="
$PY -m src.eval.baselines --task-leakage --pi-honest $PI || echo "FAILED: task leakage"
echo "=== task baselines $(date) ==="
$PY -m src.eval.task_baselines --model $PI --tag pi_honest_v4 || echo "FAILED: task baselines"
echo "done $(date)"
