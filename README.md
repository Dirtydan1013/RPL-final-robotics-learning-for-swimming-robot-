# Body-centric FSI model for underwater robot control

Final project for Robot Learning. An underwater robot feels the water only through pressure
sensors on its surface and an accelerometer. We train a model on that history to predict the
force the water is about to apply, test whether it still works in kinds of flow it never saw, and
use it to learn station keeping.

- Plan and motivation: [proposal.md](proposal.md)
- Slides and notes for them: [beamer/rpl/main.pdf](beamer/rpl/main.pdf),
  [beamer/rpl/companion_notes.md](beamer/rpl/companion_notes.md)

## Setup

Python 3.10 or newer. With [uv](https://docs.astral.sh/uv/):

```bash
uv venv --python 3.12
uv pip install -e ".[dev]"           # simulator, rendering, tests
uv pip install -e ".[dev,learn]"     # adds PyTorch, Stable-Baselines3 and sb3-contrib
.venv/bin/python -m pytest           # 32 checks, under a minute
```

Plain `python -m venv .venv` followed by `pip install -e ".[dev]"` works as well. PyTorch is
taken from the CUDA 12.6 wheel index: the default build is too new for the GPU driver on our
cluster, and the CUDA 12.8 build does not run on its older GPUs (see the note in `pyproject.toml`).

## What is in the repository

| Path | Contents |
| --- | --- |
| `fsi_sim/core.py` | Physics: free cylinder and point vortices, two-way coupled, batched |
| `fsi_sim/flows.py` | Flow families: vortex street, random vortices in a stream, self-propelled pairs, calm |
| `fsi_sim/vec_env.py` | The task, for many environments at once (observation, action, reward) |
| `fsi_sim/env.py` | The same task as a single Gymnasium environment, used for rendering |
| `fsi_sim/sb3.py` | Adapter so Stable-Baselines3 can train on the batched environment |
| `fsi_sim/controllers.py` | Hand-written controllers: C0 (reactive, onboard signals only) and C4 (planner that sees the true flow) |
| `fsi_sim/benchmark.py` | Training and test flow suites (L1, L2, L3) and the shared evaluation routine |
| `fsi_sim/data.py` | Reward-free trajectories for pretraining, and the layout of the dataset files |
| `fsi_sim/models.py` | Stage I: force-prediction models (black box and structured variants) and baselines |
| `fsi_sim/policy.py` | Stage II: what a learned policy sees (window of readings, or a frozen pretrained encoder) |
| `fsi_sim/render.py` | Figures and GIFs |
| `scripts/demo.py` | Roll out a controller and save a GIF |
| `scripts/calibrate.py` | Compare C0 and C4 over thrust limits and vortex strengths |
| `scripts/make_dataset.py` | Write the pretraining set and the held-out sets to `data/` |
| `scripts/train_predictor.py` | Train one prediction model and score it on every test level |
| `scripts/summarise_prediction.py`, `scripts/plot_prediction.py` | Table and figure of prediction error against look-ahead time |
| `scripts/summarise_sensing.py` | Table of the sensing experiment: prediction error for other surface-sensor layouts |
| `scripts/train_policy.py` | Train one station-keeping policy with PPO |
| `scripts/evaluate_policies.py` | Score every trained policy and C0 on the same episodes of every test level |
| `scripts/summarise_policies.py`, `scripts/plot_policies.py` | Table and figures of the controller comparison |
| `runs/calibration/` | Results of the difficulty calibration |
| `runs/predictor/` | Scores of every trained prediction model (the weights are not in git) |
| `runs/sensing/` | Scores of the prediction models trained with other sensor layouts |
| `runs/policy/` | Training curves and scores of every policy (the weights are not in git) |
| `tests/` | Physics checks and environment checks |

## Try it

```bash
.venv/bin/python scripts/demo.py --controller c0 --strength 1.5 --out results/c0   # try c4 too
.venv/bin/python scripts/calibrate.py --f-max 1.0 1.5 --strength 1 1.5 --workers 8
.venv/bin/python scripts/make_dataset.py        # about 2 minutes on 16 cores, 175 MB in data/
```

The datasets are not in git; regenerate them with the last command (same seeds, same data).

Training a prediction model takes about 5 minutes on a GPU (about an hour on 8 CPU cores):

```bash
.venv/bin/python scripts/train_predictor.py --kind blackbox --seed 0
.venv/bin/python scripts/train_predictor.py --baselines
.venv/bin/python scripts/summarise_prediction.py
.venv/bin/python scripts/plot_prediction.py      # results/prediction.png
```

Training a policy takes about an hour on one CPU core (3 million steps); the GPU does not help:

```bash
.venv/bin/python scripts/train_policy.py --features window --name C1 --seed 0
.venv/bin/python scripts/train_policy.py --features runs/predictor/blackbox_s0/model.pt --name C2-street --seed 0
.venv/bin/python scripts/evaluate_policies.py --workers 16     # all policies in runs/policy, and C0
.venv/bin/python scripts/summarise_policies.py
.venv/bin/python scripts/plot_policies.py        # results/control.png, results/control_training.png
```

On the cluster, submit long runs with `sbatch` so they survive a closed session, for example
`sbatch -p gpu --gres=gpu:1 -c 4 --wrap ".venv/bin/python scripts/train_predictor.py --kind blackbox"`.

Minimal use from Python:

```python
import numpy as np
from fsi_sim.benchmark import make_env, evaluate
from fsi_sim.controllers import DOBController

env = make_env("train", n_envs=64)             # 64 environments stepped together
obs = env.reset()                               # (64, 15): 8 pressures, 2 acceleration, 2 target, 3 previous action
obs, reward, terminated, truncated, info = env.step(np.zeros((64, 3)))

scores = evaluate(DOBController(), suite="L3-gas", n_episodes=32)   # same episodes for every controller
print(scores["rms"].mean())
```

`info` holds quantities a real robot could not measure (vortex positions, the force split into
its parts). They are for training targets and evaluation, never for the policy input.

## Status

See the "Where we are" section of the companion notes. In short: simulator, benchmark suites,
the two bracketing controllers, the difficulty calibration, the pretraining data, the prediction
models and a first round of PPO policies exist. Policies on a pretrained encoder are swept away
less often than policies without pretraining on vortex streets, but not on the other flow families.
A sensing experiment on the predictor shows that more surface sensors help only at short look-ahead, and
that vortex pairs are both harder to predict in themselves and not reached by transfer.
Policies trained on vortex pairs do beat C0 there, also on an encoder that never saw vortex pairs: the
encoder transfers across flow families, the policy on top of it does not.
