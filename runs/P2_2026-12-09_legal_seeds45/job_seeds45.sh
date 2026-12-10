#!/bin/bash
#SBATCH --job-name=seeds45
#SBATCH --partition=gpu
#SBATCH --gres=gpu:v100-sxm2:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=32G
#SBATCH --time=08:00:00
#SBATCH --output=logs/%j.out
export HF_HOME=/projects/AIMES/varma.ay/hf_cache
cd /projects/AIMES/varma.ay/llm-abstention-finetuning
PI=/projects/AIMES/varma.ay/kaggle_out/repo/outputs/pi_honest_v4
PY=/projects/AIMES/varma.ay/envs/honesty/bin/python
for seed in 4 5; do
  for replay in 0 0.10; do
    echo "=== legal replay=$replay seed=$seed $(date) ==="
    $PY -m src.train.train_phase2_task --domain legal --replay $replay --seed $seed --base-model $PI \
      --telemetry-out outputs/telemetry_seeds45.jsonl 2>/dev/null || \
    $PY -m src.train.train_phase2_task --domain legal --replay $replay --seed $seed --base-model $PI \
      || echo "RUN FAILED: legal $replay seed $seed"
    R=$(printf "legal_r%02d_s%d" $(python3 -c "print(round($replay*100))") $seed)
    $PY -m src.eval.layer_drift --base-model $PI --run-dir outputs/runs/$R --domain legal --replay $replay --seed $seed \
      || echo "LAYER DRIFT FAILED: $R"
  done
done
echo "done $(date)"
