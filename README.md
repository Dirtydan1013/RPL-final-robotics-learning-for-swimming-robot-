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
on the frozen pretrained encoder is no better than a recurrent policy trained from scratch. Neither is
one that fine-tunes from the pretrained predictor or carries the prediction as an auxiliary loss
(`C1-ft`, `C1-aux`, `C1-ft-aux` in `runs/ns/policy`, 3 seeds each, run to the end and scored).

What does help there is training the policy through a learned model of the body and its pressures
(`scripts/train_wm_policy.py`, runs in `runs/ns/wm_policy`), in the manner of SuperMimic and FSI-WM.
Trained on the wake it reaches a lower error than PPO on the wake and on the swinging cylinder with a
third of the solver steps (3 seeds). Trained on all four families it is level with PPO at equal steps
(1 seed), and in a flow it has not seen it has to go on learning in the water. Numbers and limits are
in the "Viscous flow" section of the companion notes.
