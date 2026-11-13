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
uv pip install -e ".[dev,learn]"     # adds PyTorch and Stable-Baselines3
.venv/bin/python -m pytest           # 22 checks, a few seconds
```

Plain `python -m venv .venv` followed by `pip install -e ".[dev]"` works as well.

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
| `fsi_sim/render.py` | Figures and GIFs |
| `scripts/demo.py` | Roll out a controller and save a GIF |
| `scripts/calibrate.py` | Compare C0 and C4 over thrust limits and vortex strengths |
| `tests/` | Physics checks and environment checks |

## Try it

```bash
.venv/bin/python scripts/demo.py --flow karman --controller c0 --out results/c0
.venv/bin/python scripts/calibrate.py --f-max 1.0 1.5 --strength 1 1.5 --workers 8
```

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

See the "Where we are" section of the companion notes. In short: simulator, benchmark suites and
the two bracketing controllers exist; no model has been trained yet.
