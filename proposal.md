# Project Proposal: A Body-Centric Fluid–Structure Interaction Model that Transfers Across Flows, for Underwater Robot Control

**Project type:** Course final project (scoped proof of concept)
**Status:** Simulator implemented and validated; learning experiments not yet started
**Revised:** November 11, 2026 (supersedes the November 10 draft, kept as `proposal_v1.md`)
**Keywords:** fluid–structure interaction, surface pressure sensing, self-motion, action-conditioned dynamics model, pretraining, reinforcement learning, cross-flow generalization

## 1. Problem and motivation

An underwater robot working near a structure or in a wake is pushed around by flow it cannot see. Visibility is poor, and what the robot can measure on board is limited: pressure on its own surface, its own acceleration, and its own commands. Today's vehicles mostly treat the water as an unknown disturbance and correct after the fact.

Learning-based control could do better, but it runs into a cost problem. Resolving fluid–structure interaction (FSI) accurately is expensive, and reinforcement learning (RL) needs many cheap interactions. The literature handles this in a few ways: train directly in CFD on large machines, make the solver fast enough on a GPU, drop the body and use a point swimmer in a stored flow field, or learn a surrogate of the flow and train the policy inside it. The surrogate approaches report savings of roughly a factor of two and need regular returns to the expensive solver, largely because the surrogate is tied to the flow it was trained on.

This project asks what the robot should learn so that the knowledge carries over to flows it has not seen.

**Research question.** Can a model that predicts the robot's own future hydrodynamic force and motion, from a short history of body-surface pressure, acceleration and actions, (a) stay accurate in unseen flows, and (b) improve station keeping and navigation in those flows over a controller that only reacts?

**Hypothesis.** Generalization should come from structure, not from data volume. The pressure a body feels has two parts: one caused by its own motion, which depends only on the body and is the same in every flow, and one caused by the surrounding flow. A model that separates the two, works in the body frame, and predicts force on the body (not the whole flow field) has to learn only a local sensing-to-force map, and that map should transfer across flow families. This is a hypothesis to be tested; a negative result will be reported as such.

## 2. Relation to prior work

| Line of work | What it established | What this project does differently |
| --- | --- | --- |
| Point-swimmer navigation in unsteady flow: Gunnarson et al. (2021); Jiao et al. (2025); Braghin et al. (2026) | RL can navigate vortical flows from local flow cues; flow gradients matter for egocentric navigation; memory helps | Those agents have no body and read the ambient flow directly. Here the robot has a body, its own motion contaminates the signal, and it reads only surface pressure |
| Surrogate or model-based RL for flow control: Weiner & Geise (2024); Zhang et al. (2024); Liu, Beckers & Eldredge (2024); Cao (2026) | A learned model of the flow can replace part of the CFD during training, with about 2× savings | Their surrogates model a specific flow or force history. We model the body's response from onboard sensing and test transfer to other flows |
| Physics-structured hydrodynamic models: FHNN (Zhang et al., 2025) | Analytic rigid-body equations with learned added mass, drag and a learned stream function predict trajectories well | FHNN stores the background flow as a function of position, so a new flow needs retraining; it uses no flow sensing and no control. We take the structured-coefficients idea and replace the stored flow with inference from surface pressure |
| Flow sensing with artificial lateral lines: review by Zhai, Zheng & Xie (2020); Free & Paley (2017, 2018); Rodwell et al. (2024) | Surface pressure carries enough information to estimate nearby vortices and reconstruct flow; closed-loop control was shown in a flow tank with a model-based estimator. Self-motion noise is named as an open problem | We learn the predictor, treat removal of the self-induced signal as part of the model, and ask whether force prediction is enough or flow reconstruction is needed |
| Disturbance handling for underwater vehicles: disturbance observers and MPC; wave feed-forward (arXiv:2304.05222) | Feedback with estimated disturbances is standard; previewing future disturbance is suggested as a next step | We test whether surface pressure provides that preview |
| GPU FSI simulation: FreeFlow (Hu et al., 2025) | Two-way coupled lattice Boltzmann and finite-element simulation fast enough for RL on soft swimmers | Its policies observe body state only. It is a possible higher-fidelity data source for our model (stretch goal), not our training environment |

**Novelty boundary.** Pretraining a dynamics model before RL, surrogate models for flow control, and pressure-based flow estimation all exist. The intended contribution is their intersection: a learned, action-conditioned, body-centric force model driven by surface pressure, evaluated for transfer across flow families and for its value in control. The literature search behind this table was one pass per topic, not a systematic review, so this boundary is provisional.

## 3. Technical approach

### 3.1 Simulator (implemented)

A rigid circular cylinder moves freely in a 2D inviscid fluid containing point vortices. The no-penetration condition is satisfied exactly with image vortices (circle theorem). Surface pressure follows from the unsteady Bernoulli equation, and its integral gives the hydrodynamic force in closed form:

\[
\mathbf F_{\text{hydro}} = -M_a\,\dot{\mathbf U} + \mathbf F_v ,\qquad M_a=\rho\pi a^2 ,
\]

where \(-M_a\dot{\mathbf U}\) is the added-mass reaction and \(\mathbf F_v\) is the force due to the vortices and their images. The coupling is two-way: vortices push the body, and the moving body displaces the vortices. A steady background stream is handled by a change of reference frame.

What the model does not contain: viscosity, vortex shedding from the body itself, and body deformation. A quadratic drag term is added as a separate model so the body has a terminal speed. The simulator is therefore a controlled testbed for the sensing and learning question, not a high-fidelity FSI solver.

**Validation.** Twelve automated checks pass, including the classical surface-pressure distribution \(C_p = 1-4\sin^2\theta\), the added-mass force, zero normal velocity at the wall, the analytic orbit of a vortex around a fixed cylinder, agreement between the closed-form force and a numerical surface integral of pressure to about nine digits, conservation of total momentum, and fourth-order time-step convergence.

**Speed.** About 3,000 control steps per second on one CPU core with 64 parallel environments and 24 vortices, so one million steps take roughly six minutes. No GPU is needed for simulation.

**Flow families.** (i) a Kármán vortex street carried past the body, as in the wake of an upstream obstacle; (ii) randomly placed vortices of random sign in a stream; (iii) self-propelled vortex pairs that approach from random directions in still water; (iv) no vortices, which isolates the self-induced signal.

### 3.2 Robot, observations, actions

The robot is the cylinder with \(M\) pressure sensors spaced evenly on its surface (default \(M=8\)).

- **Observations:** pressure at the sensors; acceleration in the body frame (what an inertial unit measures); the vector to the target in the body frame; the previous action. No position in the flow, no vortex positions, no ambient velocity.
- **Actions:** surge force, sway force, yaw rate.
- **Tasks:** *station keeping* (hold a ground-fixed point while the flow passes) and *navigation* (reach a ground-fixed target).
- **Privileged information** (vortex positions, force decomposition, self-induced pressure) is available to the evaluation code and as optional training targets, never to the policy.

### 3.3 Body-centric force model (Stage I, pretraining)

Training data are reward-free trajectories driven by varied actions. Every training target below can be computed from onboard signals: with known thrust and measured acceleration, the hydrodynamic force is \(m\dot{\mathbf U}-\mathbf F_{\text{thrust}}\).

**Structured model.**

1. *Self-motion removal.* In this simulator the self-induced surface pressure contains only the zeroth, first and second angular harmonics around the body: the first is proportional to acceleration and the second to the square of the speed through the water. A small module predicts this part from the inertial signal and the action history and subtracts it from the sensor readings.
2. *Encoder.* A small recurrent network reads the history of residual pressure, acceleration and actions and outputs a latent state \(z_t\).
3. *Prediction head.* Given \(z_t\) and a candidate future action sequence, predict the external hydrodynamic force over the next \(K\) steps. Body motion then follows from the rigid-body equation with learned added-mass and drag coefficients.

Quantities are expressed in the body frame and scaled by reference pressure and length, so the model cannot key on absolute position or orientation.

**Comparison models**, all with the same inputs and comparable size:

- *Black box:* a recurrent network predicting future acceleration directly from raw inputs.
- *Self-only:* added mass and drag with no flow information. This shows how much of the force is predictable without sensing the flow.
- *Persistence:* future force equals current force.

### 3.4 Control (Stage II, post-training)

The encoder is frozen and a policy is trained on top of it with PPO or SAC. Controllers compared under identical test episodes:

| ID | Controller | What it tests |
| --- | --- | --- |
| C0 | PD with a disturbance observer | Reactive control, the current standard |
| C1 | RL from scratch on a window of raw observations | End-to-end learning without pretraining |
| C2 | RL on the frozen black-box encoder | Value of pretraining without structure |
| C3 | RL on the frozen structured encoder | Value of structure |
| C4 | Policy with privileged flow state | Upper bound; shows how much headroom exists |

Pretraining and RL use the same simulator in the core experiments. Under that condition a comparison of *sample efficiency* between pretrained and scratch agents says little, because the scratch agent could simply be given more steps. The core claims are therefore about final performance and transfer to unseen flows, not about saving simulation cost. The cost claim is tested only in the stretch goal (Section 4, E4).

## 4. Experiments

**Generalization levels.** Train on Kármán streets within a parameter range. Test on:

- **L1** new streets inside the training range;
- **L2** streets outside it (stronger, more widely or closely spaced vortices);
- **L3** other flow families (random vortices, vortex pairs).

**E1. Prediction across flows (core).** Normalized error of predicted force and displacement as a function of horizon, at L1–L3, for the structured model and the three comparison models. Expected: all learned models do well at L1; the gap between structured and black box opens at L2 and L3. Also reported: accuracy of the self-motion removal, measured against the simulator's exact self-induced pressure.

**E2. Control in unseen flows (core).** Station keeping at L1–L3 with controllers C0–C4. Metrics: RMS position error, peak excursion, control effort. Expected: C3 keeps most of its advantage over C0 at L3; C2 loses it.

**E3. Force prediction versus flow reconstruction (if time permits).** A third encoder is pretrained to reconstruct the flow on a grid around the body, using privileged targets. All encoders are then used for both tasks, with the navigation task set so that the robot's top speed is below the stream speed and it must exploit the vortices to arrive. Expected: short-horizon force prediction is enough for station keeping; navigation needs either long-horizon force prediction or flow reconstruction. Flow reconstruction needs targets a real robot cannot obtain, so if long-horizon force prediction comes close to it, force prediction is the more practical choice.

**E4. Higher-fidelity data (stretch).** Collect reward-free trajectories in FreeFlow, fit the model, train the policy inside the learned model, and validate with a small number of FreeFlow episodes. This is the version that addresses simulation cost directly. It depends on four unverified points: FreeFlow builds on the lab GPU node, surface pressure can be read out, an inflow with an upstream obstacle can be configured in 2D, and the 2D solver is fast enough.

**Sanity checks before any comparison.** (1) Difficulty calibration: choose flow strength and thrust limit so that C0 visibly degrades and C4 succeeds; if they are equal, no learned representation can show a benefit. (2) Three seeds while debugging, five for reported results, with confidence intervals. (3) Identical test episodes for all methods.

## 5. Resources

| Resource | Status | Role |
| --- | --- | --- |
| Cylinder + point-vortex simulator (`fsi_sim/`) | Implemented, validated, rendered | Primary environment for E1–E3 |
| Gymnasium interface | Implemented, passes the Gymnasium environment checker | RL training |
| Stable-Baselines3 | Public; not yet installed | PPO/SAC |
| FreeFlow | Public code (MIT); not yet built here | Stretch goal E4 only |
| Compute | Simulation on CPU. Lab GPU node for network training; availability to be confirmed | Small recurrent models; modest sweeps |

Repository layout:

```text
fsi_sim/core.py      physics: batched cylinder + vortices, pressure, forces
fsi_sim/flows.py     flow families
fsi_sim/env.py       Gymnasium environment (station keeping, navigation)
fsi_sim/render.py    renderer
tests/               physics validation
scripts/demo.py      rollout to GIF with a hand-written reactive controller
```

## 6. Milestones

| Milestone | Scope | Done when |
| --- | --- | --- |
| M0. Simulator | Physics, validation, environment, rendering | **Done** |
| M1. Data and baselines | Trajectory generation with varied actions; persistence, self-only and black-box predictors; difficulty calibration with C0 and C4 | Error-versus-horizon curves at L1; C0 and C4 separated |
| M2. Structured model | Self-motion removal, encoder, force head | E1 complete at L1–L3 |
| M3. Control | C1–C3 trained and evaluated | E2 complete |
| M4. Representation comparison | Flow-reconstruction encoder; navigation task | E3 complete |
| M5. FreeFlow | Build, data collection, transfer test | E4 complete |
| M6. Report | Figures, videos, limitations | Reproducible code and report |

**Committed:** M0–M3. **If time permits:** M4. **Stretch:** M5.

Planned figures: (1) simulator snapshot with pressure field, sensors and forces; (2) prediction error versus horizon at L1–L3; (3) station-keeping error at L1–L3 for C0–C4; (4) measured versus removed self-induced pressure.

## 7. Risks

| Risk | Response |
| --- | --- |
| The task is too easy or too hard, so all controllers look the same | Calibrate difficulty first (M1); do not start M2 until C0 and C4 are separated |
| The structured model wins only because the simulator matches its assumptions (the self-induced pressure is exactly low-order here) | State this openly; add sensor noise and a mis-specified body radius as robustness tests; E4 tests it in a solver where the assumption is only approximate |
| Random-action data does not cover the states a trained policy visits | Mix in rollouts of C0 and of the current policy; refresh once |
| The predictor is accurate but does not help control | Report it; analyse the usable preview time, which bounds any anticipatory benefit |
| A closely related paper exists | Do a focused search on lateral-line control and learned hydrodynamic models before the final report; reposition if needed |
| FreeFlow does not build or does not expose surface pressure | E4 is dropped; the committed results do not depend on it |

## 8. Claims

**Will aim to show:** whether a structured, body-centric force model driven by surface pressure transfers across flow families better than an unstructured one, and whether it improves control in unseen flows, in a 2D potential-flow testbed.

**Will not claim:** validity for viscous or three-dimensional flow, for deforming bodies, or for a physical robot; reduced simulation cost (unless E4 is completed); a reconstruction of the flow field; optimality relative to model-based estimators such as that of Free & Paley.

## 9. References

Entries marked † were identified through search results and abstracts only; their bibliographic details will be confirmed before the final report.

1. Gunnarson, P., Mandralis, I., Novati, G., Koumoutsakos, P., & Dabiri, J. O. (2021). Learning efficient navigation in vortical flow fields. *Nature Communications*. https://www.nature.com/articles/s41467-021-27015-y
2. Jiao, Y., Hang, H., Merel, J., & Kanso, E. (2025). Sensing flow gradients is necessary for learning autonomous underwater navigation. *Nature Communications*. https://www.nature.com/articles/s41467-025-58125-6
3. † Braghin, A. M., et al. (2026). Flow-aware optimal navigation in unsteady flows through reinforcement learning. arXiv:2607.13553.
4. † Weiner, A., & Geise, J. (2024). Model-based deep reinforcement learning for accelerated learning from flow simulations. *Meccanica*. https://doi.org/10.1007/s11012-024-01808-z
5. † Zhang et al. (2024). arXiv:2408.14232. (Surrogate-assisted RL for suppressing vortex shedding behind a confined square cylinder; exact title to be confirmed.)
6. † Liu, Beckers, & Eldredge (2024). Model-based reinforcement learning for control of strongly disturbed unsteady aerodynamic flows. arXiv:2408.14685.
7. † Cao, S. (2026). Deep reinforcement learning control of fish locomotion via physics-guided surrogates. *Ocean Engineering*, 355. (Abstract only was accessible.)
8. Zhang, T., Zhai, W., Yann, R., Gao, J., Cao, H., & Xing, X. (2025). Floating-body hydrodynamic neural networks. arXiv:2509.13783.
9. † Zhai, Zheng, & Xie (2020). Fish lateral line inspired perception and flow-aided control: a review. arXiv:2006.12443.
10. † Free, B. A., & Paley, D. A. (2017, 2018). Pressure-based estimation and closed-loop control of a Joukowski foil near vortices and in a Kármán vortex street: American Control Conference 2017 paper (https://cdcl.umd.edu/papers/acc17a.pdf) and a 2018 follow-up with flow-tank experiments. Exact titles to be confirmed.
11. † Rodwell, Sourav, & Tallapragada (2024). Feel the force: from local surface pressure measurement to flow reconstruction in fluid–structure interaction. *Physics of Fluids*. arXiv:2311.00793.
12. † Feed-forward disturbance compensation for station keeping in wave-dominated environments (2023). arXiv:2304.05222.
13. Hu, C., Qu, Y., Yang, Q., Xiong, X., Wu, K., Li, W., & Du, T. (2025). Learning to control free-form soft swimmers. *NeurIPS*. https://github.com/changyu-hu/FreeFlow
