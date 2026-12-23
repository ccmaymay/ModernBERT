#!/bin/bash
# One training run (launched by scripts/muon/submit.sh; resources are set there).
# Args: <config.yaml> <run_name> [config overrides...]
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --open-mode=append
#SBATCH --requeue

set -euo pipefail
CONFIG=$1
RUN_NAME=$2
shift 2

cd "${SLURM_SUBMIT_DIR:-$(pwd)}"
# shellcheck disable=SC1091
source "${VENV:-.venv}/bin/activate"
export WANDB_MODE="${WANDB_MODE:-online}" # set WANDB_MODE=offline or disabled if you don't use wandb
export TOKENIZERS_PARALLELISM=false

NGPUS=$(python -c "import torch; print(torch.cuda.device_count())")
# Unique rendezvous port per job, so several single-GPU jobs can share a node.
PORT=$((20000 + ${SLURM_JOB_ID:-$$} % 20000))

echo "=== $(date) | job ${SLURM_JOB_ID:-local} | host $(hostname) | ${NGPUS} GPU(s) | run ${RUN_NAME}"
nvidia-smi --query-gpu=name,memory.total --format=csv,noheader || true
echo "=== overrides: $*"

# SAVE_ROOT: where checkpoints go (default from the config: checkpoints/muon/ in the repo)
composer -n "${NGPUS}" --master_port "${PORT}" main.py "${CONFIG}" run_name="${RUN_NAME}" \
    ${SAVE_ROOT:+variables.save_root="${SAVE_ROOT}"} "$@"
