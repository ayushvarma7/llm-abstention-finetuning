#!/bin/bash
#SBATCH --job-name=phase2
#SBATCH --partition=gpu
#SBATCH --gres=gpu:v100-sxm2:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=32G
#SBATCH --time=08:00:00
#SBATCH --output=logs/%j.out

module load anaconda3/2024.06
source activate /projects/AIMES/varma.ay/envs/honesty
export HF_HOME=/projects/AIMES/varma.ay/hf_cache
cd /projects/AIMES/varma.ay/llm-abstention-finetuning

PI_HONEST=/projects/AIMES/varma.ay/kaggle_out/repo/outputs/pi_honest_v4
[ -d "$PI_HONEST" ] || { echo "pi_honest not found at $PI_HONEST"; exit 1; }

for run in "legal 0 1" "legal 0.02 1" "legal 0.10 1" "gsm8k 0 1" "gsm8k 0.02 1" "gsm8k 0.10 1"; do
  set -- $run
  echo "=== $1 replay=$2 seed=$3 $(date) ==="
  /projects/AIMES/varma.ay/envs/honesty/bin/python -m src.train.train_phase2_task --domain $1 --replay $2 --seed $3 --base-model $PI_HONEST \
    || echo "RUN FAILED: $run"
done
echo "done $(date)"
