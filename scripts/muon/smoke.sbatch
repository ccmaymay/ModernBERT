#!/bin/bash
# Smoke test (~20-30 min on 1 GPU). Checks that baseline and Muon both train and evaluate, that a Muon
# run resumes correctly from a checkpoint, and measures throughput (to size the real runs).
#
#   mkdir -p logs/muon && sbatch --partition=h200 scripts/muon/smoke.sbatch   (add --account=... if required)
#
# Extra arguments are passed to every run as config overrides. Outside SLURM, run it directly:
#   bash scripts/muon/smoke.sbatch variables.data_local=/path/to/data global_train_batch_size=96
#
#SBATCH --job-name=muon-smoke
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=96G
#SBATCH --time=01:00:00
#SBATCH --output=logs/muon/%x-%j.out

set -euo pipefail
cd "${SLURM_SUBMIT_DIR:-$(pwd)}"
# shellcheck disable=SC1091
source "${VENV:-.venv}/bin/activate"
export WANDB_MODE="${WANDB_MODE:-online}"
export TOKENIZERS_PARALLELISM=false
PORT=$((20000 + ${SLURM_JOB_ID:-$$} % 20000))
# Unique run names, so a rerun never autoresumes an earlier smoke test's checkpoints
ID=${SLURM_JOB_ID:-local-$(date +%Y%m%d-%H%M%S)}
CONFIG=yamls/muon/proxy.yaml
COMMON=(eval_interval=20ba save_interval=20ba loggers.wandb.group=smoke)
[[ -n "${SAVE_ROOT:-}" ]] && COMMON+=(variables.save_root="${SAVE_ROOT}")
COMMON+=("$@")

run() {
    echo "=== $(date) | $*"
    composer -n 1 --master_port "${PORT}" main.py "${CONFIG}" "$@"
}

nvidia-smi --query-gpu=name,memory.total --format=csv,noheader || true

# 1. Baseline (StableAdamW), 40 steps
run run_name="smoke-adamw-${ID}" max_duration=40ba "${COMMON[@]}"

# 2. Muon, 40 steps
run run_name="smoke-muon-${ID}" optimizer.name=muon max_duration=40ba "${COMMON[@]}"

# 3. Resume test: same run_name with a longer max_duration. Should print that it is resuming from the
#    batch-40 checkpoint and continue to batch 60 (not restart from batch 0).
run run_name="smoke-muon-${ID}" optimizer.name=muon max_duration=60ba "${COMMON[@]}"

echo "=== $(date) | smoke test finished OK"
