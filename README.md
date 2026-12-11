# Body-centric FSI model for underwater robot control

Final project for Robot Learning. An underwater robot feels the water only through pressure
sensors on its surface and an accelerometer. We train a model on that history to predict the
force the water is about to apply, test whether it still works in kinds of flow it never saw, and
use it to learn station keeping.

- Ideas behind the project and results so far:
  [beamer/rpl/companion_notes.md](beamer/rpl/companion_notes.md)
- Slides: the proposal deck in [beamer/rpl/](beamer/rpl/) and the final deck, covering both simulators,
  in [beamer/final/](beamer/final/) (`main.pdf` in each; figures are drawn by the scripts in `figure/`).
- The proposal: [proposal.md](proposal.md) (revised, 11 November); the first draft is kept as [proposal_v1.md](proposal_v1.md).

## Setup

Python 3.10 or newer. With [uv](https://docs.astral.sh/uv/):

```bash
uv venv --python 3.12
uv pip install -e ".[dev]"           # simulator, rendering, tests
uv pip install -e ".[dev,learn]"     # adds PyTorch, Stable-Baselines3 and sb3-contrib
.venv/bin/python -m pytest           # 42 checks, under a minute
```

Plain `python -m venv .venv` followed by `pip install -e ".[dev]"` works as well. PyTorch is
taken from the CUDA 12.6 wheel index: the default build is too new for the GPU driver on our
cluster, and the CUDA 12.8 build does not run on its older GPUs (see the note in `pyproject.toml`).

`pyproject.toml` gives lower bounds only. The exact versions every result in `runs/` was produced
with are in `requirements-lock.txt` (Python 3.12, PyTorch 2.14.1 for CUDA 12.6, Stable-Baselines3
and sb3-contrib 2.9.2, NumPy 2.5.4); the top of that file says how to install from it. Saved
policies (`policy.zip`) are pickles, so load them with these versions.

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
| `fsi_sim/aux.py` | Stage II, other uses of the prediction task: start a recurrent policy from the predictor, or keep the prediction as an auxiliary task |
| `fsi_sim/ns.py` | Second simulator: two-dimensional Navier-Stokes solver on the GPU with a free body (viscous flow) |
| `fsi_sim/ns_env.py` | The same task in viscous flow, with its own flow families (wake, gusts, swinging cylinder, vortex pairs) |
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
| `scripts/validate_ns.py`, `scripts/make_ns_bank.py`, `scripts/calibrate_ns.py`, `scripts/evaluate_ns.py` | Viscous flow: checks against the literature, developed flows that episodes start from, difficulty, scoring |
| `scripts/slurm/` | Job scripts of the viscous-flow runs |
| `runs/ns/` | Viscous flow: calibration, scores of the prediction models, training curves and scores of the policies |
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

The viscous-flow pipeline needs a GPU for every step (about 3 hours per policy on an A100):

```bash
.venv/bin/python scripts/make_ns_bank.py                                   # developed flows, data/ns_bank/
.venv/bin/python scripts/make_dataset.py --suites ns-train ns-L1 --gpus 3 --out data/ns
sbatch --gres=gpu:1 -c 4 scripts/slurm/ns_pred.sh ns-wake ns-train          # predictors, three seeds
sbatch --gres=gpu:1 -c 3 scripts/slurm/ns_policy.sh C1-recurrent recurrent 0 ns-train 1500000
.venv/bin/python scripts/evaluate_ns.py                                    # policies, C0 and the foresight planner
```

On the cluster, submit long runs with `sbatch` so they survive a closed session, for example
`sbatch -p gpu --gres=gpu:1 -c 4 --wrap ".venv/bin/python scripts/train_predictor.py --kind blackbox"`.

`scripts/train_policy.py` writes a checkpoint at every validation (`policy.zip` and `state.pt`) and
never writes over an existing run: `--resume` continues it from the last checkpoint, `--overwrite`
starts again. The environments and random streams start afresh on resuming, so a resumed run is not
bit-identical to an uninterrupted one. `sh scripts/check_resume.sh` checks all of this in about a
minute on CPU and passes (recurrent, recurrent with the auxiliary loss, window). It uses the
point-vortex flows and 1,024 steps: it shows that a run stops, refuses and resumes as intended, not
that a long resumed run learns like an uninterrupted one, and it does not cover `--init`.

### Moving to another machine

Git holds the code, the scores and the training curves. It does not hold:

| What | Size | Without it |
| --- | --- | --- |
| trained weights (`runs/**/model.pt`, `runs/**/policy.zip`; 91 predictors, 96 policies) | 0.2 GB | everything has to be trained again; fine-tuning needs `runs/ns/predictor/ns-all-lstm_s*/model.pt` |
| developed viscous flows (`data/ns_bank/`) | 4.8 GB | can be rebuilt with `scripts/make_ns_bank.py`, but see below |
| datasets (`data/` otherwise) | 1.7 GB | rebuilt with `scripts/make_dataset.py`; the point-vortex sets take minutes on CPU |

- **Copy `data/ns_bank/`, do not rebuild it, if new results are to be compared with the old ones.**
  Episodes start from these snapshots. Another GPU will not reproduce them bit for bit, so a rebuilt
  bank gives slightly different test episodes.
- **PyTorch build.** `pyproject.toml` pins the CUDA 12.6 wheels because of the old driver and the old
  GPUs (V100, GTX 1080 Ti) of the cluster this was developed on. They also run on newer hardware
  (checked on an RTX 3090 with driver 595), so keep them: saved policies are pickles of these
  versions. Change the index in `[tool.uv.sources]` and the `+cu126` pins in `requirements-lock.txt`
  only if a GPU needs a newer build.
- **Job scripts.** `scripts/slurm/ns_policy.sh` and `ns_pred.sh` run one job on one GPU. They are plain
  shell scripts: submit them with `sbatch`, or without Slurm run them with `sh` from the repository
  root under `nohup` or `tmux`. `scripts/slurm/ns_rl_node02*.sh` pack several runs onto one node with
  one A100 and two V100 cards and are specific to that node.
- **Speed to expect.** 256 copies of the viscous solver on one A100: about 300 environment steps per
  second, so 1.5 million steps take about 1.5 hours of solver time and about 3 hours with PPO and
  validation. A run that is much slower on better hardware is probably not using the GPU.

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
encoder transfers across flow families, the policy on top of it does not; a policy trained on all
families covers them, at about three times the training.

A second simulator solves the Navier-Stokes equations (viscous flow, physically different flow
families). There the prediction model still transfers across families, at a visible cost, but a policy
on the frozen pretrained encoder is no better than a recurrent policy trained from scratch. Fine-tuning
and an auxiliary prediction loss were started (`C1-ft`, `C1-aux`, `C1-ft-aux` in `runs/ns/policy`) and
cut off between 0.33 and 0.82 million of 1.5 million steps: up to there none learns faster than the
model-free policy, and they have not been scored on the test levels. They need to be run again.
