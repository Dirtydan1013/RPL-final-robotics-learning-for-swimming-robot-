#!/bin/sh
# gpunode02, third batch: the prediction task inside a recurrent policy (fsi_sim/aux.py).
#   C1-ft      LSTM started from the Stage I predictor (all four families), then PPO
#   C1-aux     from scratch, force prediction as an auxiliary task
#   C1-ft-aux  both
# Seed 0 of each and seed 1 of C1-ft here (two runs share the A100);
# the other seeds run on gpunode01, one GPU each.
#   sbatch -w gpunode02 --gres=gpu:3 -c 12 scripts/slurm/ns_rl_node02c.sh <steps>
cd "${SLURM_SUBMIT_DIR:-.}"
steps=$1
a100=$(nvidia-smi --query-gpu=index,name --format=csv,noheader | grep -i a100 | cut -d, -f1 | head -1)
set -- $(nvidia-smi --query-gpu=index,name --format=csv,noheader | grep -i v100 | cut -d, -f1)
run=scripts/slurm/ns_policy.sh
enc=runs/ns/predictor/ns-all-lstm
CUDA_VISIBLE_DEVICES=$a100 $run C1-ft recurrent 0 ns-train $steps --init ${enc}_s0/model.pt &
CUDA_VISIBLE_DEVICES=$a100 $run C1-aux recurrent 0 ns-train $steps --aux &
CUDA_VISIBLE_DEVICES=$1 $run C1-ft-aux recurrent 0 ns-train $steps --init ${enc}_s0/model.pt --aux &
CUDA_VISIBLE_DEVICES=$2 $run C1-ft recurrent 1 ns-train $steps --init ${enc}_s1/model.pt &
wait
