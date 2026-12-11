# Project Proposal: Physics-Aware Spatiotemporal Pretraining for Adaptive Navigation in Unsteady Flows

**Project type:** Course final project (scoped proof of concept)  
**Status:** Proposed; implementation and resource availability to be verified  
**Prepared:** November 10, 2026  
**Keywords:** autonomous swimmers, unsteady flow, local flow gradients, temporal memory, action-conditioned dynamics, representation pretraining, reinforcement learning

## 1. Research question and motivation

Autonomous underwater robots often have access to local onboard measurements rather than a full map of the surrounding velocity and pressure fields. Recent studies show that local flow gradients can be crucial for navigation and that combining distributed spatial sensing with short-term temporal observations can support robotic-fish control. However, using spatiotemporal measurements directly as policy inputs is different from explicitly learning a **predictive representation of the flow dynamics**.

**Main research question:**

> Can self-supervised pretraining on local flow velocities, spatial gradients, and action–observation histories improve the learning efficiency and out-of-distribution performance of reinforcement-learning navigation policies in unsteady flows?

**Specific hypothesis:** An action-conditioned temporal encoder pretrained to predict future local flow observations at physically meaningful time horizons will transfer more efficiently to downstream navigation than the same encoder trained from scratch, given matched observations, network capacity, and online RL budgets.

This is a **hypothesis to test**, not an assumed outcome. We will also examine whether flow-timescale-aware prediction horizons add value beyond standard one-step dynamics prediction.

## 2. Relation to prior work and intended distinction

| Work | Relevant contribution | Difference in our proposal |
| --- | --- | --- |
| Jiao et al., *Nature Communications* (2025), “Sensing flow gradients is necessary for learning autonomous underwater navigation” | Demonstrates importance of body-frame local flow-gradient observations for navigation in unsteady wakes; includes a reduced-order vortex-street setting | We retain gradient sensing but add explicit dynamics pretraining and measure transfer to downstream RL |
| Hu et al., *NeurIPS* (2025), “Learning to Control Free-Form Soft Swimmers” (FreeFlow) | Open-source GPU FSI simulator and training code for deformable swimmers | Possible higher-fidelity follow-up; **not essential** for first course-project milestone |
| Wang et al., *Bioinspiration & Biomimetics* (2026), “A computational framework for Kármán gaiting in robotic fish: spatio-temporal perception and CPG-based reinforcement learning” | Distributed lateral-line-inspired sensing, frame stacking, STP-TD3, CPG control in simulated wake flows | Their reported contribution centers on **spatiotemporal sensing for model-free control**; ours tests an explicit **pretrain → RL fine-tune** pipeline, dynamics prediction, and adaptation to unseen flows. We do **not** claim that combining space and time is novel |
| Braghin et al., arXiv (2026), “Flow-aware Optimal Navigation in Unsteady Flows through Reinforcement Learning” | Compares flow-aware and short-memory observation strategies in parametric double-gyre flow | Motivates stringent memory and sensor ablations; we focus on predictive pretraining, not merely retaining history |

**Novelty boundary:** Learning predictive models before RL is established in the broader ML/robotics literature. The proposed *course-project contribution* is a controlled evaluation of whether a **flow-physics-aware pretraining objective** improves sample efficiency and cross-flow transfer. We will not claim theoretical observability guarantees or a new state-of-the-art robotics algorithm.

## 3. Technical approach

### 3.1 Physical environment: feasible first version

We will build a lightweight, vectorized, Gymnasium-compatible **2D swimmer-navigation environment** in a prescribed unsteady flow (e.g., a periodic point-vortex street or an analytic/parametric double gyre). A simplified self-propelled swimmer follows

\[
\dot{\mathbf x}(t)=\mathbf u(\mathbf x(t),t;\xi)+v_s(\cos\theta,\sin\theta),\qquad
\dot\theta(t)=a_t,
\]

where \(\xi\) represents flow parameters, \(v_s\) is fixed swimming speed, and \(a_t\) is bounded steering rate. We can evaluate \(\mathbf u\) and \(\nabla\mathbf u\) numerically or analytically at the robot's location. All information fed to a policy is expressed in the **robot's body frame**; global flow fields and hidden flow parameters remain available only to the simulator/evaluation code.

**Scope caveat:** This is a reduced-order kinematic swimmer, *not* a flexible fish with two-way fluid–structure coupling. It allows the sensing/learning hypothesis to be tested without making a CUDA FSI build the critical path.

### 3.2 Observations, actions, and rewards

Basic policy observation includes target-relative bearing/distance, local velocity, and local velocity gradient; for temporally aware methods, the last \(H\) observations and applied actions are available:

\[
 o_t=[\mathbf r_{\mathrm{target},t}^{\mathrm{body}},\ \mathbf u_t^{\mathrm{body}},\ (\nabla\mathbf u_t)^{\mathrm{body}}],
\quad
 h_t=f_\theta(o_{t-H+1:t},a_{t-H+1:t-1}).
\]

The local velocity-gradient tensor should be transformed consistently under changes of frame. Initially, gradients are **simulator-provided oracle measurements**; if time permits, we will add finite-difference virtual sensors, noise, and spacing constraints to make the measurement model more realistic.

The action is a scalar, bounded steering rate. The reward will emphasize progress toward target with penalties for elapsed time, steering effort, and collisions/out-of-bounds. A possible form is

\[
 r_t=\alpha(d_{t-1}-d_t)-\beta|a_t|^2-\gamma\,\mathbb 1_{\mathrm{collision}}+R_{\mathrm{goal}}\mathbb 1_{\mathrm{success}}.
\]

The steering penalty is a **control-effort proxy**, not a calibrated measure of mechanical or electrical energy consumed by a deformable swimmer.

### 3.3 Stage I — Spatiotemporal dynamics pretraining

Generate trajectories with diverse steering actions and randomized flow parameters (not only a single expert policy). Train an encoder (small GRU; frame-stacked MLP as the simpler baseline) and a prediction head to estimate future local velocity, gradients, and/or robot displacement **conditional on the future action sequence**:

\[
 z_t=f_\theta(o_{t-H+1:t},a_{t-H+1:t-1}),\quad
 (\widehat o_{t+k},\widehat{\Delta\mathbf x}_{t+k})=g_\phi(z_t,a_{t:t+k-1},k).
\]

Suggested supervised loss:

\[
 \mathcal L_{\rm pred}=\sum_{k\in\mathcal K}w_k\Big[
 \lVert\hat{\mathbf u}_{t+k}-\mathbf u_{t+k}\rVert_2^2+
 \lambda_g\lVert\hat G_{t+k}-G_{t+k}\rVert_F^2+
 \lambda_x\lVert\widehat{\Delta\mathbf x}_{t+k}-\Delta\mathbf x_{t+k}\rVert_2^2\Big].
\]

**Physics-aware variant:** choose some prediction horizons relative to the known wake-shedding period \(T_v\), e.g. near \(T_v/4\) and \(T_v/2\), instead of relying exclusively on one-step prediction. Use equivalent forecast budgets for the comparison. Avoid leaking hidden flow parameters directly into the policy.

### 3.4 Stage II — RL post-training

Initialize an RL policy with the pretrained encoder and train navigation using PPO or SAC. Begin by freezing the encoder (clean transfer test), then optionally fine-tune it end to end. For strict comparison, the scratch baselines get the same sensory inputs and similar model capacities. The online interaction-step budget must be identical; offline pretraining data/compute are reported separately.

## 4. Planned experiments and ablations

**Core comparison (minimum viable experimental result):**

| ID | Temporal architecture | Pretraining | RL stage | What it tests |
| --- | --- | --- | --- | --- |
| A | Frame-stacked MLP | None | PPO/SAC from scratch | Closest simple spatiotemporal control baseline |
| B | GRU | None | RL from scratch | Effect of memory architecture alone |
| C | GRU | One-step action-conditioned dynamics | Freeze encoder, train policy head; optionally fine-tune | Benefit of predictive pretraining |
| D | GRU | Multi-horizon, flow-timescale-aware dynamics | Same post-training as C | Additional value of physics-aware time horizons |

**Optional sensor ablation (only if time permits):** current velocity only; velocity + gradient; velocity + temporal history; velocity + gradient + history. This measures information effects separately from pretraining effects and is not required for the initial deliverable.

**Train/test split:** Train on multiple wake strengths and periods. Hold out entire ranges or combinations of frequency, amplitude, and inflow speed for out-of-distribution testing. Ensure evaluation episodes, initial conditions, random seeds, and reward definitions are matched.

**Primary evaluation metrics**

1. **Navigation success rate (%)** within a fixed episode horizon, averaged over many unseen start positions/flow phases.
2. **Sample efficiency:** online environment interactions required to cross a prespecified success threshold; also area under the online learning curve.
3. **Out-of-distribution robustness:** success-rate drop on held-out flow frequencies/amplitudes; report confidence intervals across RL seeds.
4. **Prediction accuracy:** normalized RMSE for future local velocity and gradient at each horizon, measured on trajectories held out by flow parameters.
5. **Secondary:** arrival time, path length, collision rate, and cumulative squared steering action (effort proxy).

**Interpretation:** Improved prediction accuracy does not automatically prove physical state reconstruction or better navigation; success in one vortex model does not demonstrate real-world transfer. We will explicitly report negative results.

## 5. Available simulators, benchmarks, and reusable code

| Resource | Ready now? | How we would use it | Limitations / verification |
| --- | --- | --- | --- |
| **Custom 2D vortex-street / double-gyre Gymnasium environment** | **Must implement**, but small and feasible | Primary course-project benchmark; fast parallel RL, access to \(\mathbf u\), \(\nabla\mathbf u\), and hidden flow parameters | Requires validation of prescribed flow and proper train/test split; does not solve live Navier–Stokes or FSI |
| **FreeFlow** — [project](https://changyu-hu.github.io/FreeFlow.github.io/) / [source](https://github.com/changyu-hu/FreeFlow) | **Public code available** | Optional higher-fidelity 2D/3D FSI demonstration; reference training code | CUDA/C++ dependencies, build and simulator integration; local flow-sensor extraction and desired wakes may require modification; not yet installed or benchmarked locally |
| **HydroGym** — [project](https://dynamicslab.github.io/hydrogym/) | **Public CFD/RL benchmark platform** | Reference for wake/flow control, RL interfaces, and benchmark methodology | Primarily fluid-flow control tasks, **not** a drop-in autonomous swimmer navigation benchmark |
| **Gymnasium MuJoCo Swimmer-v5** — [docs](https://gymnasium.farama.org/environments/mujoco/swimmer/) | **Ready-made RL environment** | Smoke test for policy training/infrastructure | Uses simplified fluid friction; cannot replace an unsteady vortex field or gradient-sensing benchmark |
| **Stable-Baselines3** — [PPO documentation](https://stable-baselines3.readthedocs.io/en/master/modules/ppo.html) | **Public training framework** | PPO/SAC baseline training, logging, evaluation, vectorized environments | Standard PPO does not include a GRU policy by default; use `sb3-contrib` recurrent PPO or a small custom shared-encoder training loop |
| **FreeFlow `rl/train.py`** — [repository instructions](https://github.com/changyu-hu/FreeFlow#rl-training) | **Public training scripts present** | Optional reproduction of swimmer policy training | Not necessarily compatible with our custom Gymnasium environment out of the box |

**Concrete answer to the instructor:** Yes, ready-to-use *training code* and *fluid-control platforms* exist. A ready-made benchmark matching **local gradient + action history + prediction pretraining + point-swimmer navigation** was **not verified**, so we propose a lightweight custom Gymnasium environment and will state this explicitly rather than claiming an off-the-shelf benchmark.

### Proposed software stack and repository structure

- Python 3.10+, NumPy, PyTorch, Gymnasium, Stable-Baselines3 (+ optional `sb3-contrib`), Matplotlib, Pandas.
- If needed for efficiency: vectorized NumPy/JAX flow-field evaluation; no CFD solver required for Stage I.
- Suggested project files:

```text
project/
  proposal.md
  envs/vortex_swimmer.py
  data/generate_trajectories.py
  models/encoder.py
  models/predictor.py
  train_pretrain.py
  train_rl.py
  evaluate.py
  configs/
  results/
  README.md
```

## 6. Compute resources and feasibility

**Reported lab hardware (availability must be reconfirmed):** approximately **2 × NVIDIA V100 (32 GB each)** and **1 × NVIDIA A100 (40 GB)**; CPU/server resources are also available. These are *known lab resources*, not a promise that all GPUs can be reserved for this project. Actual access, CUDA versions, memory, shared users, and queue policies will be checked before running experiments.

**Minimum viable requirement:** This project can begin on a multi-core CPU using analytic flow fields and small MLP/GRU networks. One available V100 or A100 is sufficient for a modest pretraining sweep; GPU is useful but not essential for generating simple prescribed-flow trajectories. Full FreeFlow FSI training would use substantially more GPU compute and engineering time, so it is classified as stretch work.

**Compute budgeting plan (to be profiled, not guaranteed):**

- First, measure environment steps/second and time per 10,000 optimization steps on actual hardware.
- Use 2–3 random seeds in the first debugging sweep; target **5 seeds** for the final primary result if feasible.
- Start with a compact grid (A–D; one in-distribution and two held-out flow settings), then expand only after a complete end-to-end result exists.
- Keep fixed RL step budgets and log offline pretraining wall-clock time separately.

**Resource risks:** FreeFlow might be limited by CUDA/build compatibility; a large hyperparameter search can exceed a course-project budget. The fallback is the CPU/GPU-light prescribed-flow environment, not abandoning the scientific question.

## 7. Milestones and deliverables

| Milestone | Scope | Definition of done |
| --- | --- | --- |
| M1. Environment | Implement and validate 2D flow, swimmer dynamics, body-frame gradients, Gymnasium API | Reproducible trajectory plots and numerical checks of velocity gradients |
| M2. Baseline control | Train frame-stacked MLP and scratch GRU agent | Learning curves and success rates on training flows |
| M3. Dynamics pretraining | Generate varied action-conditioned histories; train one-step predictor | Held-out prediction error plots |
| M4. Transfer test | Initialize RL from pretrained encoder | Comparable sample-efficiency curves (scratch vs pretrained) |
| M5. Physics-aware extension | Multi-horizon prediction tied to wake period | D vs C result on unseen flow regimes; if time permits |
| M6. Report/demo | Plot paths, performance tables, uncertainty, and limitations | Reproducible code, short video/GIF, report/slides |

**Guaranteed core target:** M1–M4. **Stretch goals:** M5, sensor-noise tests, active sensing, or a FreeFlow proof of concept. The full system should not be described as a 3D FSI robot unless that extension is actually completed.

### Proposed final figures

1. Environment and body-frame sensor illustration (velocity vectors and gradient tensor sampling).
2. Multi-horizon flow prediction error vs forecast horizon.
3. RL success rate vs online environment steps (scratch vs one-step pretrained vs physics-aware pretrained).
4. Navigation trajectories and performance across held-out wake frequencies; mean and variability across seeds.

## 8. Risks, controls, and contingency plans

| Risk | Mitigation |
| --- | --- |
| Agent fails to learn navigation even with full observations | Start with reachable goals, easier flows, bounded episode duration, reward debugging, and a privileged full-state/oracle policy sanity check |
| Predictive pretraining helps only in-distribution | Treat this as a valid finding and analyze effects of flow shift, history length, and model horizon |
| Representation benefits come only from model size or extra data | Include scratch GRU of same size; report offline pretraining data and compute explicitly |
| Gradient sensors are physically unrealistic | Label oracle gradients; optionally use finite-difference body sensors with noise |
| High-fidelity FSI takes too long | Keep it as future work and deliver full 2D controlled ablations |
| Pretrained predictor underperforms on actions sampled by the learned policy | Use diverse pretraining actions; optionally refresh dataset with on-policy rollouts if time remains |

## 9. What this project will and will not claim

**Will aim to show:** whether predictive spatiotemporal pretraining improves learning efficiency and generalization relative to fair end-to-end RL controls in a small, well-specified unsteady-flow navigation benchmark.

**Will not claim:** discovery of a new observability theorem, recovery of the full Navier–Stokes state, realistic real-world fish energetics, superiority to all classical MPC methods, or simulation-to-real success.

## 10. References and verified resources

1. Jiao, Y., Hang, H., Merel, J., & Kanso, E. (2025). *Sensing flow gradients is necessary for learning autonomous underwater navigation.* Nature Communications. https://www.nature.com/articles/s41467-025-58125-6
2. Hu, C., et al. (2025). *Learning to Control Free-Form Soft Swimmers.* NeurIPS. Project: https://changyu-hu.github.io/FreeFlow.github.io/ ; code: https://github.com/changyu-hu/FreeFlow
3. Wang, X., et al. (2026). *A computational framework for Kármán gaiting in robotic fish: spatio-temporal perception and CPG-based reinforcement learning.* Bioinspiration & Biomimetics. https://doi.org/10.1088/1748-3190/ae8e13
4. Braghin, A. M., et al. (2026). *Flow-aware Optimal Navigation in Unsteady Flows through Reinforcement Learning.* https://arxiv.org/abs/2607.13553
5. HydroGym: https://dynamicslab.github.io/hydrogym/
6. Gymnasium MuJoCo Swimmer-v5: https://gymnasium.farama.org/environments/mujoco/swimmer/
7. Stable-Baselines3 PPO: https://stable-baselines3.readthedocs.io/en/master/modules/ppo.html

---

### Short answer to the instructor's resource questions

**Simulator/benchmark?** Yes: public FreeFlow and HydroGym resources are available, and MuJoCo Swimmer is a simpler sanity check. The **primary** experiment will use a small, custom Gymnasium-compatible 2D unsteady-flow navigation benchmark so the project is executable within a term; we will not misrepresent this as a validated, standard swimming-robot benchmark.

**Training code?** Yes: FreeFlow includes `rl/train.py`; Stable-Baselines3 provides standard PPO/SAC implementations. Our dynamics-pretraining encoder and its connection to the RL policy must be implemented.

**Evaluation metrics?** Success rate, online sample efficiency, held-out flow robustness, future-flow prediction RMSE, arrival time, collisions, and steering-effort proxy, with controlled seeds and identical test scenarios.

**Compute?** The lab has reportedly 2×V100 32 GB + 1×A100 40 GB, subject to reservation/verification; the minimal 2D project can run using multi-core CPUs and optionally one GPU. Full GPU FSI will only be attempted after the minimum viable results are reproducible.
