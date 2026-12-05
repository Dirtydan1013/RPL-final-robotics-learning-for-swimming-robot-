#!/bin/sh
# gpunode02, second batch: does a better encoder or training on every family change the picture?
#   C2-all       encoder pretrained on all four families, policy trained on the wake (two seeds, A100)
#   C2-all-mix   the same encoder, policy trained on all four families           (V100)
#   C1-recurrent-mix   from-scratch recurrent policy trained on all four families (V100)
#   sbatch -w gpunode02 --gres=gpu:3 -c 12 scripts/slurm/ns_rl_node02b.sh <steps>
cd "${SLURM_SUBMIT_DIR:-.}"
steps=$1
a100=$(nvidia-smi --query-gpu=index,name --format=csv,noheader | grep -i a100 | cut -d, -f1 | head -1)
set -- $(nvidia-smi --query-gpu=index,name --format=csv,noheader | grep -i v100 | cut -d, -f1)
[ -f data/ns_bank/ns-train-all.pt ] || CUDA_VISIBLE_DEVICES=$a100 .venv/bin/python scripts/make_ns_bank.py --suites ns-train-all --flows 256
run=scripts/slurm/ns_policy.sh
enc=runs/ns/predictor/ns-all
CUDA_VISIBLE_DEVICES=$a100 $run C2-all ${enc}_s0/model.pt 0 ns-train $steps &
CUDA_VISIBLE_DEVICES=$a100 $run C2-all ${enc}_s1/model.pt 1 ns-train $steps &
CUDA_VISIBLE_DEVICES=$1 $run C2-all-mix ${enc}_s0/model.pt 0 ns-train-all $steps &
CUDA_VISIBLE_DEVICES=$2 $run C1-recurrent-mix recurrent 0 ns-train-all $steps &
wait
