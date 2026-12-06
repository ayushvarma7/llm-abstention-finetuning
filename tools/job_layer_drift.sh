#!/bin/bash
# Per-layer drift for the 18 Phase 2 runs (feeds the tower / river / flip / mandala pages). Not yet run.
# Needs the adapters from the Phase 2 jobs (outputs/runs/<run_id>/checkpoint-N on the cluster).
#   sbatch tools/job_layer_drift.sh        then:
#   python -m src.analysis.layer_drift_merge outputs/layer_drift/*.json --out viz/layer_drift.json
#   python3 viz/build_standalone.py
#SBATCH --job-name=layerdrift
#SBATCH --partition=gpu
#SBATCH --gres=gpu:v100-sxm2:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=32G
#SBATCH --time=08:00:00
#SBATCH --output=logs/%j.out

export HF_HOME=/projects/AIMES/varma.ay/hf_cache
cd /projects/AIMES/varma.ay/llm-abstention-finetuning
PI_HONEST=/projects/AIMES/varma.ay/kaggle_out/repo/outputs/pi_honest_v4
PY=/projects/AIMES/varma.ay/envs/honesty/bin/python

for seed in 1 2 3; do
  for run in "legal 0 r00" "legal 0.02 r02" "legal 0.10 r10" "gsm8k 0 r00" "gsm8k 0.02 r02" "gsm8k 0.10 r10"; do
    set -- $run
    EXTRA=""
    [ "$1" = gsm8k ] && EXTRA="--max-len 1024"
    echo "=== layer drift $1 replay=$2 seed=$seed $(date) ==="
    $PY -m src.eval.layer_drift --base-model $PI_HONEST --run-dir outputs/runs/$1_$3_s$seed \
      --domain $1 --replay $2 --seed $seed $EXTRA || echo "FAILED: $run seed $seed"
  done
done
echo "done $(date)"
