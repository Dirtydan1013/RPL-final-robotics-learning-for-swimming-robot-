#!/bin/sh
# One policy in viscous flow, on one GPU (the flow solver) and a few CPU cores (PPO).
#   sbatch --gres=gpu:1 -c 3 scripts/slurm/ns_policy.sh <name> <features> <seed> <suite> <steps> [more options]
# e.g.  ... C1-ft-aux recurrent 0 ns-train 1500000 --init runs/ns/predictor/ns-all-lstm_s0/model.pt --aux
# Add --resume to continue a run that was cut off (the same line then also works for a first
# submission); without it, or --overwrite, an existing run is not written over.
# Leaving the bounds is a failure that costs what staying at the bound for ever would,
# bound / (1 - gamma) = 3 / 0.02.  Without it nothing anchors the value of the states at the
# bound (the episode is merely cut short there) and no policy had learned to hold station
# after 330k steps; a stream carries an idle robot out in about 15 steps.
cd "${SLURM_SUBMIT_DIR:-.}"
mkdir -p runs/ns/policy
name=$1; feat=$2; seed=$3; suite=$4; steps=$5; shift 5
.venv/bin/python scripts/train_policy.py --features "$feat" --name "$name" --seed "$seed" --suite "$suite" --steps "$steps" "$@" \
    --fail-penalty 150 --threads 2 --eval-every 10 --out runs/ns/policy > "runs/ns/policy/${name}_s$seed.out" 2>&1
