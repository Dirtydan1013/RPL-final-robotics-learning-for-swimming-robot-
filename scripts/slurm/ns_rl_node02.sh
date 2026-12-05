#!/bin/sh
# gpunode02 (one A100, two V100): seed 0 of both conditions share the A100, seed 1 gets a V100 each.
#   sbatch -w gpunode02 --gres=gpu:3 -c 12 scripts/slurm/ns_rl_node02.sh <steps>
cd "${SLURM_SUBMIT_DIR:-.}"
steps=$1
a100=$(nvidia-smi --query-gpu=index,name --format=csv,noheader | grep -i a100 | cut -d, -f1 | head -1)
set -- $(nvidia-smi --query-gpu=index,name --format=csv,noheader | grep -i v100 | cut -d, -f1)
echo "A100 = $a100, V100 = $1 $2"
run=scripts/slurm/ns_policy.sh
CUDA_VISIBLE_DEVICES=$a100 $run C2-diverse runs/ns/predictor/ns-diverse_s0/model.pt 0 ns-train $steps &
CUDA_VISIBLE_DEVICES=$a100 $run C1-recurrent recurrent 0 ns-train $steps &
CUDA_VISIBLE_DEVICES=$1 $run C2-diverse runs/ns/predictor/ns-diverse_s1/model.pt 1 ns-train $steps &
CUDA_VISIBLE_DEVICES=$2 $run C1-recurrent recurrent 1 ns-train $steps &
wait
