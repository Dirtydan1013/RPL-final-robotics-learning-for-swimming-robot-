#!/bin/sh
# Check that scripts/train_policy.py stops and resumes correctly.  About a minute on a few
# CPU cores (point-vortex flows, 8 copies); run it on a compute node, from the repository root:
#   sh scripts/check_resume.sh [directory for the test runs]
# For a recurrent policy, one with the auxiliary loss and a window policy, it trains to 512 steps,
# checks that the same command refuses to write over the run, resumes to 1024 steps, and checks
# that resuming with another setting is refused.  Expected at the end of each block: four rows
# in progress.csv (256, 512, 768, 1024 steps), "# resumed at step 512" with nothing "starting
# afresh", and two "error:" lines from the refusals.
T=${1:-/tmp/check_resume_$$}
mkdir -p "$T"
py=.venv/bin/python
check() {
    name=$1; feat=$2; shift 2
    run() { $py scripts/train_policy.py --features "$feat" --name "$name" --seed 0 --suite train \
            --envs 8 --rollout 32 --eval-every 1 --threads 2 --out "$T" "$@" 2>&1 | grep -v Warning | tail -4; }
    echo "=== $name: train to 512 steps";               run --steps 512 --overwrite "$@"
    echo "--- files:"; ls "$T/${name}_s0"
    echo "--- same command again (must refuse):";       run --steps 512 "$@"
    echo "--- resume to 1024:";                         run --steps 1024 --resume "$@"
    echo "--- progress.csv:"; cat "$T/${name}_s0/progress.csv"
    echo "--- resume with another gamma (must refuse):"; run --steps 2048 --resume --gamma 0.9 "$@"
}
check T-recurrent recurrent
check T-aux recurrent --aux
check T-window window
echo "test runs are in $T"
