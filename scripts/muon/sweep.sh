#!/bin/bash
# Submit one phase of the Muon vs. StableAdamW sweep. See yamls/muon/README.md for the overall plan.
#
#   scripts/muon/sweep.sh baseline                         # 5 runs: AdamW LR sweep + 1 seed repeat
#   scripts/muon/sweep.sh muon-lr     <adam_lr>            # 5 runs: Muon LR sweep
#   scripts/muon/sweep.sh muon-ablate <adam_lr> <muon_lr>  # 6 runs: weight decay, splits, momentum, adam lr
#   scripts/muon/sweep.sh confirm     <adam_lr> <muon_lr> [extra Muon overrides...]
#                                                          # 4 runs: 2 more seeds for best AdamW & Muon
#
# <adam_lr>: best baseline LR from the `baseline` phase. <muon_lr>: best LR from `muon-lr`.
# Prefix with DRY_RUN=1 to print the sbatch commands without submitting. PARTITION, TIME, ACCOUNT,
# etc. are passed through to scripts/muon/submit.sh.
set -euo pipefail

PHASE=${1:-}
shift || true
SUBMIT=scripts/muon/submit.sh

run() { # run <group> <run_name> [overrides...]
    local group=$1 name=$2
    shift 2
    "${SUBMIT}" "px-${name}" loggers.wandb.group="${group}" "$@"
}

# multiply two numbers, formatted compactly like 8e-4 or 1.6e-3 (matching the names used elsewhere)
mul() {
    python3 -c "m, e = f'{$1 * $2:.1e}'.split('e'); print(m.rstrip('0').rstrip('.') + 'e' + str(int(e)))"
}

case "${PHASE}" in
baseline)
    # The reference LR (8e-4) was tuned for a ~8x larger batch, so the proxy optimum may be lower.
    for lr in 2e-4 4e-4 8e-4 1.6e-3; do
        run baseline "adamw-lr${lr}" optimizer.lr="${lr}"
    done
    # Same config, different seed (init + data order): tells us how much noise there is between runs.
    run baseline "adamw-lr8e-4-s22" optimizer.lr=8e-4 seed=22 train_loader.dataset.shuffle_seed=22
    ;;

muon-lr)
    adam_lr=${1:?usage: sweep.sh muon-lr <adam_lr>}
    for f in 0.5 1 2 4 8; do
        mlr=$(mul "${adam_lr}" "${f}")
        run muon-lr "muon-mlr${mlr}-alr${adam_lr}" optimizer.name=muon optimizer.lr="${adam_lr}" optimizer.muon_lr="${mlr}"
    done
    ;;

muon-ablate)
    adam_lr=${1:?usage: sweep.sh muon-ablate <adam_lr> <muon_lr>}
    mlr=${2:?usage: sweep.sh muon-ablate <adam_lr> <muon_lr>}
    base=(optimizer.name=muon optimizer.lr="${adam_lr}" optimizer.muon_lr="${mlr}")
    tag="mlr${mlr}-alr${adam_lr}"
    run muon-ablate "muon-${tag}-mwd0" "${base[@]}" optimizer.muon_weight_decay=0
    run muon-ablate "muon-${tag}-mwd8e-4" "${base[@]}" optimizer.muon_weight_decay=8e-4
    run muon-ablate "muon-${tag}-split" "${base[@]}" optimizer.muon_split_qkv=true optimizer.muon_split_glu=true
    run muon-ablate "muon-${tag}-mom0.9" "${base[@]}" optimizer.muon_momentum=0.9
    # LR for the non-Muon params (embeddings, norms) may want to differ once Muon handles the rest
    for f in 0.5 2; do
        alr=$(mul "${adam_lr}" "${f}")
        run muon-ablate "muon-mlr${mlr}-alr${alr}" optimizer.name=muon optimizer.lr="${alr}" optimizer.muon_lr="${mlr}"
    done
    ;;

confirm)
    adam_lr=${1:?usage: sweep.sh confirm <adam_lr> <muon_lr> [extra overrides]}
    mlr=${2:?usage: sweep.sh confirm <adam_lr> <muon_lr> [extra overrides]}
    shift 2
    for s in 22 23; do
        seed=(seed="${s}" train_loader.dataset.shuffle_seed="${s}")
        # (the baseline sweep already has a seed-22 run at lr 8e-4; skip it if that's the best LR)
        if [[ "${adam_lr}" != "8e-4" || "${s}" != "22" ]]; then
            run confirm "adamw-lr${adam_lr}-s${s}" optimizer.lr="${adam_lr}" "${seed[@]}"
        fi
        run confirm "muon-best-s${s}" optimizer.name=muon optimizer.lr="${adam_lr}" optimizer.muon_lr="${mlr}" "${seed[@]}" "$@"
    done
    ;;

*)
    sed -n '2,13p' "$0"
    exit 1
    ;;
esac
