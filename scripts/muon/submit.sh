#!/bin/bash
# Submit one proxy training run to SLURM.
#
#   scripts/muon/submit.sh <run_name> [config overrides...]
#
# Re-submitting an existing run_name resumes it from its latest checkpoint (autoresume).
# Environment variables (all optional):
#   PARTITION  (default: h200)       GPUS  (default: 1)        TIME (default: 04:00:00)
#   CPUS       (default: 8 per GPU)  MEM   (default: 96G per GPU)
#   ACCOUNT    SLURM account, if your cluster requires one
#   CONFIG     (default: yamls/muon/proxy.yaml)
#   SAVE_ROOT  checkpoint directory (default: checkpoints/muon in the repo)
#   DRY_RUN=1  print the sbatch command instead of submitting
set -euo pipefail

if [[ $# -lt 1 ]]; then
    sed -n '2,14p' "$0"
    exit 1
fi
RUN_NAME=$1
shift

PARTITION=${PARTITION:-h200}
GPUS=${GPUS:-1}
TIME=${TIME:-04:00:00}
CPUS=${CPUS:-$((8 * GPUS))}
MEM=${MEM:-$((96 * GPUS))G}
CONFIG=${CONFIG:-yamls/muon/proxy.yaml}
LOG_DIR=logs/muon

cmd=(sbatch
    --job-name="${RUN_NAME}"
    --partition="${PARTITION}"
    --gres="gpu:${GPUS}"
    --cpus-per-task="${CPUS}"
    --mem="${MEM}"
    --time="${TIME}"
    --output="${LOG_DIR}/%x-%j.out"
)
[[ -n "${ACCOUNT:-}" ]] && cmd+=(--account="${ACCOUNT}")
cmd+=(scripts/muon/train.sbatch "${CONFIG}" "${RUN_NAME}" "$@")

if [[ -n "${DRY_RUN:-}" ]]; then
    printf '%q ' "${cmd[@]}"
    echo
else
    mkdir -p "${LOG_DIR}"
    "${cmd[@]}"
fi
