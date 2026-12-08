#!/bin/sh
# Force predictors for viscous flow, three seeds side by side on one GPU.
#   [RNN=lstm] sbatch --gres=gpu:1 -c 4 scripts/slurm/ns_pred.sh <tag> <training set> [<training set> ...]
tag=$1; shift
cd "${SLURM_SUBMIT_DIR:-.}"
mkdir -p runs/ns/predictor
for s in 0 1 2; do
  .venv/bin/python scripts/train_predictor.py --kind blackbox --rnn "${RNN:-gru}" --tag "$tag" --seed $s --train-sets "$@" \
      --levels ns-L1 ns-L2 ns-L3-gusts ns-L3-flap ns-L3-pairs --data data/ns --out runs/ns/predictor \
      > "runs/ns/predictor/${tag}_s$s.out" 2>&1 &
done
wait
