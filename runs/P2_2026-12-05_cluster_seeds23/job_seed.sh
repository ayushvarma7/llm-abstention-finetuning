#!/bin/bash
#SBATCH --job-name=phase2
#SBATCH --partition=gpu
#SBATCH --gres=gpu:v100-sxm2:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=32G
#SBATCH --time=08:00:00
#SBATCH --output=logs/%j.out

SEED=$1
export HF_HOME=/projects/AIMES/varma.ay/hf_cache
cd /projects/AIMES/varma.ay/llm-abstention-finetuning
PI_HONEST=/projects/AIMES/varma.ay/kaggle_out/repo/outputs/pi_honest_v4
PY=/projects/AIMES/varma.ay/envs/honesty/bin/python

echo "warming file cache $(date)"
cat $PI_HONEST/model.safetensors > /dev/null
find -L $HF_HOME/hub/models--Qwen--Qwen2.5-3B-Instruct -name "*.safetensors" -exec cat {} + > /dev/null 2>&1
echo "cache warm $(date)"

for run in "legal 0" "legal 0.02" "legal 0.10" "gsm8k 0" "gsm8k 0.02" "gsm8k 0.10"; do
  set -- $run
  EXTRA=""
  [ "$1" = gsm8k ] && EXTRA="--max-len 1024"
  echo "=== $1 replay=$2 seed=$SEED $(date) ==="
  $PY -m src.train.train_phase2_task --domain $1 --replay $2 --seed $SEED --base-model $PI_HONEST $EXTRA \
    || echo "RUN FAILED: $run seed $SEED"
done
echo "done $(date)"
