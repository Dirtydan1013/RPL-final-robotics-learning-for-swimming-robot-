# Companion Notes for the RPL Final Project Slides

Updated December 21, 2026 (the viscous-flow section; the rest is as of November 13). Read alongside `main.pdf` in this folder.

## The project in one paragraph

We want an underwater robot to predict how the water is about to push it, using only what it can feel on its own body. The robot has pressure sensors on its surface, an accelerometer, and knowledge of its own commands. It cannot see the flow. We train a model on that sensor history to predict the force on the robot over the next moments, then train a controller on top of the model. The test is whether both still work in kinds of flow the robot never trained on.

These notes follow the four slides in order. The next section gives the three ideas from fluid mechanics that the slides rely on.

## Three ideas behind the slides

- **A vortex pulls.** A vortex is a spinning patch of water. Its centre is a low-pressure spot, so a body nearby is drawn towards it. Vortices form behind any obstacle in a current and drift downstream in an alternating row called a vortex street.
- **Pressure on the skin adds up to force.** The water presses on every point of the robot's surface. The sum is the force that moves it. Our sensors sample that pressure at 8 points.
- **Part of the signal is the robot's own doing.** When the robot accelerates or moves through the water, it creates pressure on its own surface. That part depends only on the robot's motion, not on the flow around it, so it is the same in every flow. What remains carries the information about the vortices.

## Slide 1: what we want to do

The slide gives the setting, the difficulty and the question, then our hypothesis in the green box: separate the pressure the robot causes itself from the pressure the flow causes, and learn only the second.

The figure is a frame from our own simulator. Water flows left to right. The black and white dots are vortices from an obstacle upstream. The grey disc is the robot, and the 8 small dots on it are its pressure sensors, coloured by what they read. The black arrow is the force from the water; the green arrow is the robot's own thrust.

Two points to keep in mind when presenting it:

- The robot knows only the 8 sensor readings and its own acceleration. The vortices, streamlines and background colours are drawn for us, not seen by it.
- The robot is not fixed in place. It is free to move and is thrusting to hold its position while the vortices pull it around.

## Slide 2: the approach

The method has two stages, shown as the two rows of the diagram.

1. **Stage I, pretraining (teal boxes).** A model reads the recent history of pressure, acceleration and actions, removes the part the robot caused itself, and predicts the force the water will apply next. This needs no reward. The correct answer can be computed on board, because force equals mass times acceleration minus the robot's own thrust.
2. **Stage II, reinforcement learning (magenta boxes).** The trained model is frozen. A policy takes its output plus the direction to the target and decides thrust and turning.

The three pictures at the bottom are the test of the idea. We train on the vortex street only, then evaluate on two flows the robot has never seen: random vortices in a current, and pairs of vortices that travel on their own.

## Slide 3: resources, part 1

This slide answers the instructor's questions about simulator, benchmark, training code and compute. The coloured tag on each row is its status.

- **Simulator: done.** We wrote our own, because no existing one gives a robot surface-pressure sensors in a flow with vortices. It passes 12 physics checks and runs at about 2,400 steps per second on one CPU core.
- **Benchmark: defined.** None exists for this setting, so the three flow types and three levels of "unseen" are our own test protocol.
- **Pretraining code: to write.** A small recurrent network in PyTorch.
- **Reinforcement learning: available.** Stable-Baselines3, an off-the-shelf library. It is installed and its PPO already runs on our simulator; nothing has been trained yet.
- **Higher fidelity: stretch.** FreeFlow is a public GPU simulator for soft swimmers. We use it only if time allows.
- **Compute: available.** The simulator needs no GPU. Training the networks will use the lab GPU node (one A100 and two V100 cards).

## Slide 4: resources, part 2

This slide covers how we measure success and what we compare.

The metrics come in three kinds: how accurate the force prediction is, how well the robot holds its position, and how much both get worse in flows it never trained on. The third is the one the project is about.

The five controllers, C0 to C4, are there so each comparison isolates one question:

- **C3 against C0:** does predicting the push beat reacting to it afterwards?
- **C3 against C2:** does separating the robot's own signal help, or is any pretrained model enough?
- **C3 against C1:** does pretraining help at all?
- **C4:** a planner that is told where the vortices are and tries out many thrust sequences on the true simulator before each move. It shows roughly the best result possible.

The green box reports our first task, which is done. If the flow is too gentle, every controller succeeds; if it is too strong, every one fails. We tuned the vortex strength until the simple controller (C0) struggles and the informed one (C4) copes. At the chosen setting C0 is swept away from its target in 15 of 64 test episodes, while C4 is never swept away in 16. C4 was run on fewer episodes because it is slow, so the exact rates will move, but the gap is clear.

What goes wrong for C0 is specific. A strong vortex that reaches the robot can start circling it at close range. The robot then feels a sideways force larger than its thrusters can deliver and is carried off. C4 avoids this by timing its thrust as the vortex goes around, so the vortex passes. It rarely needs full thrust. The gap therefore comes from knowing what the water will do next, which is what our model is meant to supply.

## Where we are

Done (point-vortex simulator; the viscous one has its own section below): the simulator and its rendering, the test flows, the two hand-written controllers C0 and C4, the difficulty calibration, the pretraining data (4,096 training episodes, plus 512 for each test level), the prediction models, and a first round of learned control policies.

First prediction results (3 random seeds each; figure in `results/prediction.png`):

- **The models do predict the force.** On flows like the training ones, the error one control step ahead is about 35% of the typical force, against 58% for assuming the force stays the same. The advantage fades with look-ahead and is small beyond two vortex-passing times.
- **Prediction gets worse in unseen flows.** For vortex pairs, which the model never saw, it is worse than not sensing the flow at all once it looks further than one vortex-passing time.
- **Separating the robot's own signal has not helped so far.** We tried four ways of doing it, including giving the model the exact answer. None is clearly better than the plain model in unseen flows. This goes against the hypothesis on slide 1, and we will say so.

First control results (figure in `results/control.png`, table from `scripts/summarise_policies.py`). All learned policies were trained with PPO on the training vortex street only, 3 random seeds each, and scored on the same 256 episodes per level as C0. "Swept away" means the robot ended up more than 3 units from its target.

| Share of episodes swept away | L1 | L2 | L3 random vortices | L3 vortex pairs |
| --- | --- | --- | --- | --- |
| C0, hand-written reactive | 22% | 41% | 5.9% | 0% |
| C1, learned, last 8 readings | 7.7% | 15% | 3.6% | 7.0% |
| C2, encoder never trained | 2.1% | 17% | 1.8% | 0.3% |
| C2, encoder pretrained on the street | 0.5% | 7.8% | 1.8% | 2.0% |
| C2, encoder pretrained on street + random vortices | 0.4% | 7.9% | 1.7% | 0.8% |
| C4, planner that sees the true flow (16 episodes) | 0% | 0% | 0% | 0% |

- **Pretraining helps on vortex streets.** With a pretrained encoder the robot is swept away about four times less often than with the same network left untrained (L1), and about half as often on streets outside the training range (L2). The three seeds agree.
- **It does not help on the other flow families.** On random vortices and vortex pairs the pretrained and the untrained encoder are equal within the spread between seeds, and on vortex pairs no learned policy beats the hand-written C0.
- **Pretraining on more varied flows improved prediction but not control.** The encoder trained on streets plus random vortices predicts better on every level, yet its policies score the same as those of the street-only encoder. The policy itself was trained on the street only in both cases.
- **Every learned policy is still far from C4.** While holding station, the best ones keep the robot within about 0.1 units; the planner manages 0.04.
Three follow-up checks on the same episodes (3 seeds each). None of them changed the picture:

| Share of episodes swept away | L1 | L2 | L3 vortex pairs |
| --- | --- | --- | --- |
| C2, encoder never trained, 3 times longer training | 1.8% | 13.5% | 0.1% |
| C1, 3 times longer training | 3.5% | 14.2% | 4.0% |
| C2, street encoder, policy trained on street + random vortices | 0.4% | 8.9% | 0.4% |
| C2, street encoder, being swept away counts as failure in the reward | 0.1% | 7.8% | 0.8% |

- **The benefit of pretraining on streets is not only speed.** Trained three times longer, the policies without pretraining are still swept away about four times as often on L1 and almost twice as often on L2 as the pretrained ones.
- **Training the policy on more varied flows did not help on vortex pairs**, and it made the policies without pretraining worse on streets (same number of training steps, spread over more flows).
- **Changing the reward did not help either.** Making "swept away" an explicit failure with a large penalty left L2 and vortex pairs unchanged.
- **Still unexplained:** on vortex pairs every learned policy holds position less precisely (error about 0.2) than the hand-written C0 (0.16), whatever we changed.
- **Model-free policy with its own memory** (`C1-recurrent`: an LSTM trained from scratch by PPO together with the policy, nothing pretrained). With the same amount of training it is swept away in 2.9% of L1 episodes and 10.7% of L2 episodes, against 0.5% and 7.8% with the pretrained encoder. So pretraining still wins on streets, by a wide margin on L1 and a small one on L2. Trained three times longer it reaches 1.4% on L1 (the three seeds range from 0.4% to 2.3%, so it overlaps with the pretrained 0.4% to 0.8%) and stays at 10.4% on L2. Pretraining therefore mostly saves training on flows like the training ones, and keeps a small but consistent advantage on streets outside the training range.

Sensing experiment (prediction only; table from `scripts/summarise_sensing.py`, runs in `runs/sensing/`). Two questions: does the predictor lack sensor information, and is its weak result on vortex pairs a failure to transfer or a limit of the flow itself? The same black-box model, 3 seeds each, was trained with different surface sensors, once on the usual varied flows (streets + random vortices) and once on vortex pairs themselves. Numbers are the force error at look-ahead 0.25 / 1 / 3 time units; "not sensing the flow" scores 0.78 / 0.73 / 0.77 on L1 and 0.97 / 0.98 / 1.00 on vortex pairs.

| Sensors | L1, trained on varied flows | Vortex pairs, trained on varied flows | Vortex pairs, trained on vortex pairs |
| --- | --- | --- | --- |
| 8 pressure (standard) | 0.30 / 0.53 / 0.70 | 0.62 / 0.89 / 1.01 | 0.50 / 0.71 / 0.86 |
| 8 pressure differences between neighbours | 0.30 / 0.54 / 0.70 | 0.61 / 0.88 / 1.00 | 0.51 / 0.71 / 0.86 |
| 8 pressure + the 8 differences | 0.28 / 0.52 / 0.69 | 0.61 / 0.88 / 1.01 | 0.50 / 0.70 / 0.86 |
| 16 pressure | 0.25 / 0.50 / 0.69 | 0.58 / 0.87 / 1.01 | 0.47 / 0.69 / 0.86 |
| 32 pressure | 0.22 / 0.48 / 0.68 | 0.58 / 0.86 / 1.01 | 0.46 / 0.69 / 0.88 |
| 8 pressure + 8 surface flow speed | 0.22 / 0.47 / 0.68 | 0.57 / 0.87 / 1.03 | 0.44 / 0.67 / 0.85 |
| 32 pressure + 32 surface flow speed | 0.20 / 0.43 / 0.68 | 0.55 / 0.85 / 1.04 | 0.42 / 0.66 / 0.87 |

- **Pressure differences between neighbouring sensors add nothing.** They are a rearrangement of the same 8 readings, so the model already had them. (In the navigation papers where flow gradients help, the swimmer is a point with a single velocity reading, so a gradient is new information. Our body already carries an array.)
- **More sensors, or a second kind of sensor, help only at short look-ahead.** With 32 pressure and 32 flow-speed sensors the error falls by a third at 0.25 time units and by a fifth at 1 time unit, and is unchanged at 3 time units. What limits long look-ahead is not the number of surface sensors.
- **Vortex pairs are harder to predict in themselves.** Even a model trained on vortex pairs only reaches 0.50 at the shortest look-ahead, against 0.30 for streets. Its error on its own training episodes is about the same (0.47), so this is not a lack of training data. It may be a limit of the model size or of what the surface readings contain. We have not separated the two.
- **There is also a real transfer gap, and better sensing does not close it.** The model trained on varied flows gets about three quarters of the way from "not sensing the flow" to the vortex-pair ceiling at the shortest look-ahead, about a third at 1 time unit, and none at 3 time units. The gap to the ceiling is about 0.12 with the standard sensors and still 0.12 with the richest set.
- The new datasets repeat the old ones with 32 recorded surface points. About 8% of the episodes differ in detail because they were generated on a different machine (rounding differences grow in a chaotic flow). The standard model retrained on them gives the same numbers as before.

Control ceiling on vortex pairs (`runs/policy/*-dip_s*`, `runs/policy/evaluation_dipoles.json`). Until here no policy had been trained on vortex pairs, so we could not tell whether learned policies lose to C0 there because they fail to transfer or because nothing better than C0 can be learned. Three kinds of policy were trained on vortex pairs (3 seeds each, same training length as before) and scored on the same 256 vortex-pair test episodes:

| On vortex pairs | Swept away | Position error while holding |
| --- | --- | --- |
| C0, hand-written reactive | 0% | 0.157 |
| C2, diverse encoder, policy trained on the street (from above) | 0.8% | 0.218 |
| Model-free with its own memory, trained on vortex pairs | 0.4% | 0.181 |
| C2, diverse encoder (never saw vortex pairs), policy trained on vortex pairs | 0.1% | 0.137 |
| C2, encoder pretrained on vortex pairs, policy trained on vortex pairs | 0.3% | 0.129 |

- **The earlier gap was a failure to transfer, not a limit of learning.** Trained on vortex pairs, policies on a pretrained encoder hold position more precisely than C0 (0.13 to 0.14 against 0.157; all three seeds of both kinds are below C0). On the 16 episodes where the planner C4 was scored they reach 0.08 to 0.09, against 0.083 for C4 and 0.156 for C0.
- **The encoder transfers, the policy does not.** An encoder that never saw vortex pairs is nearly as good a basis as one pretrained on them (0.137 against 0.129, the seeds overlap). What has to be trained on the new flow family is the small policy network on top.
- **Pretraining matters here too.** With the same amount of training, the model-free policy with its own memory stays behind C0 (0.181).
- **Transfer fails in the other direction as well.** Policies trained on vortex pairs are swept away in about 5% of L1 and 25% of L2 street episodes, against 0.4% and 8% for policies trained on the street.
- Caveat: the learned policies are still swept away in 1 to 2 of 768 vortex-pair episodes, C0 in none of 256.
- Read "transfers across flow families" with the premise below in mind: our three families share one simple physics, so this is the most favourable case for a shared representation.

One policy for every flow family, point-vortex simulator (`runs/policy/*-all*`, `runs/policy/evaluation_all*.json`). Policies were trained on streets, random vortices and vortex pairs together, for the usual 3.3 million steps and for 10 million. Each cell is the share of episodes swept away / the position error while holding, 256 episodes, 3 seeds.

| Policy | L1 | L2 | L3 random vortices | L3 vortex pairs |
| --- | --- | --- | --- | --- |
| C0 | 22.3% / 0.098 | 40.6% / 0.104 | 5.9% / 0.091 | 0.0% / 0.157 |
| C2, trained on the street | 0.4% / 0.095 | 7.9% / 0.108 | 1.7% / 0.138 | 0.8% / 0.218 |
| C2, trained on vortex pairs | 5.3% / 0.317 | 24.2% / 0.333 | 2.0% / 0.413 | 0.1% / 0.137 |
| C2, trained on all, 3.3M steps | 2.0% / 0.113 | 12.9% / 0.118 | 1.3% / 0.125 | 0.1% / 0.195 |
| C2, trained on all, 10M steps | 1.8% / 0.094 | 12.4% / 0.099 | 1.4% / 0.106 | 0.1% / 0.154 |
| Model-free with memory, trained on all, 3.3M steps | 6.6% / 0.196 | 22.1% / 0.205 | 2.7% / 0.171 | 0.5% / 0.206 |
| Model-free with memory, trained on all, 10M steps | 4.6% / 0.110 | 19.4% / 0.126 | 2.1% / 0.097 | 0.4% / 0.150 |

- **With the same amount of training, one policy for all families ends up between the specialists.**
- **With three times the training it closes most of the gap.** On vortex pairs it reaches 0.154, level with C0 and close to the specialist (0.137). On streets it holds position as precisely as the specialist but is still swept away more often (1.8% against 0.4% on L1).
- **So "the policy does not transfer" needs a qualifier.** A policy that saw one family does not transfer to another. A policy trained on all of them covers all of them, at about three times the training. This is one data point: three families, two training lengths, one simulator.
- **The pretrained encoder keeps its advantage in not being swept away.** After 10 million steps the model-free policy holds position as precisely, but on streets it is swept away 1.5 to 2.5 times as often.

## Viscous flow: the same questions in a Navier-Stokes simulator

The point-vortex families share one simple physics (see the premise at the end). To see how much of the results depends on that, we built a second simulator that solves the two-dimensional Navier-Stokes equations directly and repeated both stages in it. Everything else (observation, action, reward, data layout, training code) is unchanged.

The simulator (`fsi_sim/ns.py`, `fsi_sim/ns_env.py`): a pseudo-spectral solver at Reynolds number 200 with 24 grid cells per body diameter, with no turbulence model. Bodies are imposed by volume penalisation, and the robot moves freely under the force of the water and its own thrust. It runs many copies at once on a GPU (about 300 environment steps per second on an A100 with 256 copies). Checks against the literature (`scripts/validate_ns.py`): drag coefficient 1.61 and Strouhal number 0.19 for a fixed cylinder at Reynolds number 200, added mass within 10%.

Four flow families:

| Family | What disturbs the robot | Used for |
| --- | --- | --- |
| wake | vortex street behind a fixed cylinder upstream | training (L1), and L2 with obstacle sizes outside the training range |
| gusts | jets that push fluid sideways at random times in an open stream | L3 |
| flap | the upstream cylinder swings across the stream and sheds at the pace it is moved | L3 |
| pairs | vortex pairs shot at the robot in still water | L3 |

Difficulty. With the thrust limit of the point-vortex benchmark (1.5) the reactive controller C0 held station to 0.02 everywhere, so there was nothing to gain. The limit is now 1.1 against a mean drag of about 0.9 in a stream. Because planning inside this simulator is too expensive, C4 is replaced by a *foresight planner*: it is told the water force recorded in an earlier pass over the same episodes and plans on a point mass. It is not a strict upper bound (the force changes a little when the robot moves differently), but it shows how much anticipation can buy.

Prediction across families (`runs/ns/predictor`, 3 seeds; relative force error 3 time units ahead, on windows near the target). Columns are the training data.

| Test flow | Force stays the same | wake | wake + gusts | gusts | flap | pairs | all four |
| --- | --- | --- | --- | --- | --- | --- | --- |
| wake, L1 | 1.19 | 0.20 | 0.17 | 0.38 | 0.32 | 0.52 | 0.16 |
| wake, L2 | 0.89 | 0.35 | 0.32 | 0.38 | 0.37 | 0.47 | 0.31 |
| gusts | 0.75 | 0.34 | 0.23 | 0.23 | 0.31 | 0.34 | 0.22 |
| flap | 1.24 | 0.35 | 0.33 | 0.33 | 0.30 | 0.44 | 0.26 |
| pairs | 1.08 | 0.75 | 0.55 | 0.55 | 0.82 | 0.52 | 0.52 |

- **Here a family that was not in the training data costs.** Models that never saw a wake score 0.32 to 0.52 on it, the one that did 0.20. In the point-vortex simulator the same comparison showed a much smaller gap, which fits the premise that its families are one physics.
- **Transfer is still far better than not sensing.** Except on vortex pairs, the worst cross-family model roughly halves the error of "the force stays the same" (the weakest case is the wake outside the range, 0.47 against 0.89).
- **One model can cover all four families.** Trained on all of them it matches or beats each specialist.
- **Vortex pairs are hard in themselves**, as in the point-vortex simulator: the model trained on them reaches only 0.52.

Control (`runs/ns/policy`, table from `scripts/summarise_policies.py --file runs/ns/policy/evaluation*.json --levels ns-L1 ns-L2 ns-L3-gusts ns-L3-flap ns-L3-pairs`). All policies were trained with PPO for 1.6 million steps, 128 test episodes per level. Numbers are the position error while holding; learned policies were swept away in at most 1.2% of the episodes on every level.

| Test flow | C0 | Foresight planner | Model-free with memory | C2, encoder: wake | C2, encoder: wake + gusts | C2, encoder: all four |
| --- | --- | --- | --- | --- | --- | --- |
| wake, L1 | 0.161 | 0.061 | 0.069 | 0.076 | 0.078 | 0.069 |
| wake, L2 | 0.292 | 0.126 | 0.144 | 0.191 | 0.196 | 0.183 |
| gusts | 0.270 | 0.081 | 0.177 | 0.175 | 0.198 | 0.205 |
| flap | 0.180 | 0.084 | 0.100 | 0.126 | 0.133 | 0.120 |
| pairs | 0.023 | 0.008 | 0.067 | 0.096 | 0.162 | 0.132 |

(Policies trained on the wake only. 3 seeds each, 2 for the last column.)

- **Learned policies do anticipate.** On the wake both kinds halve the error of C0 and come close to the planner that is told the coming force.
- **The frozen pretrained encoder shows no advantage in this simulator.** The model-free policy with its own memory is level or better on every level. Against the wake and the wake + gusts encoders the ranges of the seeds do not overlap on L1, L2 and the swinging cylinder. This is the opposite of the point-vortex result.
- **It does not learn faster either.** The validation curves of the two kinds lie on top of each other from the first 330 thousand steps to the end, so the missing advantage is not hidden by long training.
- **A better encoder does not change this.** The encoder pretrained on all four families predicts best everywhere, yet its policies match the model-free one only on the training wake and are behind on the other four levels. On vortex pairs it improves on the encoder that never saw still water (0.132 against 0.162), so unfamiliar input to the frozen encoder is part of that failure, but only part.
- **Policies trained in a stream fail in still water.** On vortex pairs every learned policy is worse than C0 (0.067 to 0.162 against 0.023).
- **Policies trained on the wake carry over to the nearby families.** On gusts and on the swinging cylinder they still beat C0 clearly.

Training the policy on all four families (1 seed each, same number of steps; `C1-recurrent-mix`, `C2-all-mix`):

| Test flow | Model-free, trained on the wake | Model-free, trained on all four | C2 (encoder: all four), trained on all four |
| --- | --- | --- | --- |
| wake, L1 | 0.069 | 0.097 | 0.101 |
| wake, L2 | 0.144 | 0.142 | 0.140 |
| gusts | 0.177 | 0.152 | 0.139 |
| flap | 0.100 | 0.117 | 0.124 |
| pairs | 0.067 | 0.045 | 0.064 |

- **At the same number of steps, mixed training trades one family against another**: better on gusts, worse on the training wake and on the swinging cylinder, and still behind C0 on vortex pairs. In the point-vortex simulator it took three times the training to recover the specialists' level; we have not tried longer training here. One seed, so read it as a direction only.
- **Frozen encoder and model-free are about level under mixed training too.**

The prediction task inside the policy (`fsi_sim/aux.py`, runs `C1-ft`, `C1-aux`, `C1-ft-aux` in `runs/ns/policy`). Three variants of the model-free recurrent policy, 3 seeds each, trained on the wake: *fine-tuning* starts the policy's LSTM from a pretrained LSTM predictor (all four families) and PPO then trains everything; *auxiliary loss* starts from scratch and, after every PPO update, also trains the LSTM to predict the next 12 forces; *both* combines them. The first attempt was cancelled on 8 December between 0.33 and 0.82 million steps. All nine were run again from the start to 1.64 million steps and scored like the others (finished 20 December); the numbers below are from that second attempt.

Validation error during training (position error on 32 fixed wake episodes; range over the 3 seeds):

| Steps | Model-free | Fine-tuning | Auxiliary loss | Both |
| --- | --- | --- | --- | --- |
| 0.33M | 0.278 to 0.306 | 0.329 to 0.499 | 0.359 to 0.413 | 0.496 to 0.515 |
| 0.66M | 0.091 to 0.102 | 0.133 to 0.171 | 0.218 to 0.291 | 0.132 to 0.210 |
| 0.98M | 0.079 to 0.082 | 0.099 to 0.122 | 0.154 to 0.232 | 0.086 to 0.128 |
| 1.31M | 0.068 to 0.077 | 0.079 to 0.099 | 0.128 to 0.151 | 0.090 to 0.097 |
| 1.64M | 0.065 to 0.069 | 0.072 to 0.080 | 0.125 to 0.150 | 0.072 to 0.093 |

Test levels (128 episodes per level, position error while holding, mean of 3 seeds):

| Test flow | Model-free | Fine-tuning | Both | Auxiliary loss |
| --- | --- | --- | --- | --- |
| wake, L1 | 0.069 | 0.083 | 0.089 | 0.137 |
| wake, L2 | 0.144 | 0.152 | 0.161 | 0.225 |
| gusts | 0.177 | 0.182 | 0.211 | 0.208 |
| flap | 0.100 | 0.118 | 0.142 | 0.220 |
| pairs | 0.067 | 0.503 | 0.471 | 0.121 |

(Swept away: fine-tuning 3.1% of the episodes on vortex pairs, both 1.0%, auxiliary loss 0.3% on wake L2; none otherwise.)

- **None of the three improves on the model-free policy**, on any test level, and from 0.33 million steps on the model-free seeds have the lowest validation error at every check (at the first check, where no policy holds station yet, one fine-tuning seed is ahead). Fine-tuning is the closest. On the training wake its seeds (0.077 to 0.088) do not overlap with the model-free ones (0.068 to 0.071); on wake L2 and on gusts the ranges overlap.
- **The auxiliary task does not make the policy carry over better.** This was the question the runs were meant to answer. On gusts and on the swinging cylinder all three are level with the model-free policy or behind it.
- **Starting from the pretrained predictor breaks still water.** Both fine-tuned variants reach 0.47 to 0.50 on vortex pairs against 0.067, and are the only policies of this group that get swept away there. Why was not looked into.
- Why the auxiliary loss is slower is not known. One guess, not tested: the gradients of the prediction task disturb the LSTM while the policy is still learning to hold station at all.
- **The scores do not depend on the card or the CUDA build.** Re-scoring wake L1 (C0, the foresight planner with one and two passes, C1-recurrent seeds 0 to 2; 128 episodes) gives the same mean position error to six decimals on an A100 and an RTX 3090 with the CUDA 12.6 build of PyTorch 2.14.1 and on an RTX 5070 Ti with the CUDA 13.0 build (checked 2026-12-18; largest relative difference between the 3090 and the 5070 Ti 0.0005%). From here on the environment is the CUDA 13.0 build (`requirements-lock.txt`), which the 5070 Ti needs, so new runs can be compared with the ones above.

A learned world model (`scripts/offline_world_model.py`, `scripts/train_wm_policy.py`; runs in `runs/ns/world_model_offline` and `runs/ns/wm_policy`). This is route 3 of the table further down, done in the manner of SuperMimic (arXiv 2610.28480) and of FSI-WM (arXiv 2611.39513), which carries that method to fluid-structure interaction, and not in the manner of Dreamer: the model is deterministic and the policy is improved by back-propagating through it.

- *The model* is a network (3 layers of 512) that reads the last 8 states and actions and predicts the force of the water over the next control step and the change of the 8 pressures. Velocity and position of the body follow from the point-mass update, which is known. It is fitted on windows of 8 steps in which it consumes its own predictions.
- *The loop* alternates three things: the policy (with noise) steps the solver; the model is fitted on everything collected so far; the policy is improved on 8 steps imagined by the model from states that were really visited, with a critic for what lies beyond.
- *What the robot is given.* The model and the critic read the body's position and velocity from the simulator. They are used in training only. The deployed policy reads the same 15 numbers as the PPO policies.

First an offline check, without the solver: fit the model on the recorded wake episodes of the pretraining data and predict ahead on the actions really taken (3 seeds).

- On the wake the position error after 8 and 16 control steps is 0.051 and 0.175, against 0.383 and 1.014 for "the velocity stays the same". The body really moves 0.34 and 0.40 in that time, so the error is a seventh of the motion after 8 steps and nearly half of it after 16.
- History and pressures both matter: without history 0.101 after 8 steps, without pressures 0.083.
- In still water every learned variant is worse than "the velocity stays the same". The model had seen only the wake.
- A policy trained only inside this frozen model, with no new solver steps (`WM-offline`), reaches a validation error of 0.09 to 0.12 at its best, but jumps between 0.09 and 0.42 from one check to the next and ends at 0.14 to 0.26. Recorded exploration data alone is not enough.

Trained on the wake, 0.5 million solver steps, 3 seeds (position error while holding, 128 episodes per level). `WM` makes 32 model updates and 32 policy updates per 2,048 solver steps, `WM-x4` makes 128 of each.

| Test flow | Model-free PPO, 1.64M steps | WM, 0.5M | WM-x4, 0.5M | Foresight planner |
| --- | --- | --- | --- | --- |
| wake, L1 | 0.069 | 0.119 | 0.059 | 0.061 |
| wake, L2 | 0.144 | 0.151 | 0.120 | 0.126 |
| gusts | 0.177 | 0.183 | 0.157 | 0.081 |
| flap | 0.100 | 0.115 | 0.065 | 0.084 |
| pairs | 0.067 | 0.165 | 0.207 | 0.008 |

(Swept away: `WM-x4` 0.8% on gusts in each seed and 0.5% on vortex pairs; `WM` 0.3% and 0.8%; PPO none.)

- **With enough updates per solver step the method passes PPO on the wake and on the swinging cylinder, on a third of the solver steps.** On wake L1, wake L2 and the swinging cylinder the seed ranges of `WM-x4` and PPO do not overlap (L1: 0.055 to 0.064 against 0.068 to 0.071). On gusts they overlap, and `WM-x4` loses one episode in 128 where PPO loses none.
- **It gets there in about a quarter of the solver steps.** Validation error of `WM-x4` after 0.16, 0.33 and 0.49 million steps: 0.092 to 0.129, 0.071 to 0.076, 0.041 to 0.059. PPO is at 0.072 to 0.081 after 1.15 million. In wall-clock time the saving is smaller, roughly two to three times on the same card, because the updates cost more than the solver steps they replace (112 solver steps per second against 150 to 170 for the PPO runs on the RTX 5070 Ti).
- **It is also level with the foresight planner on the wake**, which is told the coming force. The planner is not a strict upper bound (see above).
- **The number of updates is what made the difference.** With 32 the method is no better than PPO on any level and its validation error rebounds in every seed. The model's training loss at the end is 0.017 with 128 updates against 0.061 with 32. Which of the two counts matters, the model's or the policy's, was not separated.
- **It uses less thrust.** On the wake `WM-x4` is at the thrust limit 10% of the time, PPO 26%.
- **Still water is worse than with PPO**, and worse than C0 (0.023), as for every policy trained in a stream.
- The 128 was chosen after seeing seed 0 with 32 and with 128. Seeds 1 and 2 were run afterwards with the setting fixed and agree.

Learning on at deployment (`WM-x4-adapt2-*`, `WM-x4-scratch-*`). Each wake-trained policy, with its model and critic, trains for another 0.1 million solver steps inside one of the three unseen flows and is then scored on new episodes of that flow. The control starts from nothing in the new flow for the same 0.1 million steps.

| Flow | Before | After adapting | From nothing |
| --- | --- | --- | --- |
| flap | 0.065 | 0.067 | 0.189 |
| gusts | 0.157 | 0.192 | 0.616 |
| pairs | 0.207 | 0.111 | 0.182 |

(Swept away after adapting: 0.5% on gusts, 1.0% on vortex pairs. From nothing: 13.5% on gusts, one seed 39.8%, and 1.3% on vortex pairs.)

- **Adapting helps only where the policy was bad to begin with.** Still water improves from 0.207 to 0.111. The swinging cylinder does not change, and gusts get slightly worse. The seed ranges on vortex pairs are wide (0.062 to 0.163 after adapting, 0.065 to 0.259 from nothing) and overlap.
- **Starting from the wake is better than starting from nothing** in all three flows at this length.
- **Every curve gets worse over the first 10 thousand steps** before it recovers. A robot that adapts in the water would pass through that.
- **The wake is partly forgotten.** Scored on wake L1 afterwards: 0.061 after the swinging cylinder, 0.137 after gusts, and after still water 0.50 with a quarter of the episodes swept away.
- **Without a bound on the critic it does not work at all.** In the first attempt (`WM-x4-adapt-*`) 7 of 9 runs ended worse than they started: the critic's values ran to large positive numbers although no return can exceed zero, and the policy followed. `--value-bound` clamps the imagined values to the range a return can take; with it all nine runs are stable.

Trained on all four families (`WM-x4-mix*`; `ns-train-all`, a quarter of the solver steps per family):

| Test flow | WM-x4, 0.5M (3 seeds) | 1.5M (1 seed) | 1.5M, robust loss and bound (1 seed) | PPO, 1.64M (1 seed) | WM-x4 on the wake only, 0.5M |
| --- | --- | --- | --- | --- | --- |
| wake, L1 | 0.127 | 0.086 | 0.081 | 0.097 | 0.059 |
| wake, L2 | 0.189 | 0.176 | 0.158 | 0.142 | 0.120 |
| gusts | 0.217 | 0.180 | 0.189 | 0.152 | 0.157 |
| flap | 0.140 | 0.116 | 0.112 | 0.117 | 0.065 |
| pairs | 0.048 | 0.063 | 0.051 | 0.045 | 0.207 |

(Swept away, in table order: 0.8% on gusts and 0.3% on vortex pairs; 0.8% and 0.8%; none and 1.6%; PPO none and 0.8%.)

- **Still water is learned when it is trained on** (0.048 against 0.207), at a cost on the other four levels at the same number of steps.
- **Most of that cost is the wake's smaller share of the data.** Three times the steps brings wake L1 from 0.127 to 0.086, outside the range of the three short seeds (0.119 to 0.131). It does not reach the wake-only policy, although the long run has seen about 0.37 million wake steps.
- **At equal steps it is level with PPO, not ahead.** The two long runs win on wake L1, tie on the swinging cylinder and lose on wake L2, gusts and vortex pairs. One seed on each side. The advantage in solver steps seen on the wake alone did not show here.
- **A robust model loss makes no difference at 0.5 million steps** (`WM-x4-mix-huber`: errors beyond one standard deviation count linearly). It was tried because in still water 97% of the model's loss is pressure it cannot predict. Two of its three seeds lie within or at the edge of the range of the plain runs. The third collapsed near 0.41 million steps with the runaway critic described above, the only such case in the seven mixed runs made without the bound.
- One measurement behind the second point, made once on data from one policy and with a script that is not in the repository: the mixed model's velocity error after 8 steps on new wake data is 0.060 against 0.047 for the wake-only model, and in still water the model's pressure error on new data is more than twice that on the data it was fitted on, so it memorises the pressure pulses and does not predict them.

What we conclude from the viscous simulator so far, and what we do not:

- The prediction task works and its representation transfers across physically different families at a visible but moderate cost.
- Using that representation as a frozen input to the policy does not help control here. The cleanest reading is that a recurrent policy learns what it needs from the reward alone, because the flow at this Reynolds number is regular enough.
- Putting the prediction task inside the policy does not help either. Fine-tuning from the pretrained predictor and the auxiliary loss, alone or together, are level with the model-free policy or behind it on every level, and the fine-tuned ones fail in still water.
- Prediction does help when the policy is trained through the predictor. A policy improved by back-propagating through a learned model of the body and its pressures reaches a lower error than PPO on the wake and on the swinging cylinder, on a third of the solver steps. So in this simulator the useful thing to pretrain or learn was a model the policy can be differentiated through, and not a representation handed to PPO.
- That advantage is shown for one training family. Trained on all four families the method is level with PPO at equal steps (one seed), and a flow the model has not seen has to be learned in the water, with a dip at the start and with forgetting.
- Possible reasons why the frozen encoder falls behind, none of them tested: it keeps what force prediction needs, which may not be what the controller needs; the policy on top has no memory of its own to make up for it; and it was trained on exploration data, not on the states a station-keeping policy visits.
- Limits: two dimensions, Reynolds number 200, a cylinder with an ideal thruster, no sensor noise, 3 seeds, one training length for PPO. The reward differs from the point-vortex runs in one respect: leaving the bounds counts as a failure with a cost. Without it, no policy held station in the first 330 thousand steps, because a stream carries an idle robot out in about 15 steps.

Where next. Three routes were discussed for using prediction beyond a frozen encoder. All three have now been tried:

| Route | Idea | Where it stands | Cost and risk |
| --- | --- | --- | --- |
| 1. Prediction inside the policy | fine-tuning, or the force prediction as an auxiliary loss | done, 3 seeds each: none improves on the model-free policy on any level | closed |
| 2. Longer history, more memory | let the policy read the sensor history itself | done: this is the model-free recurrent policy, 0.069 against the planner's 0.061 on the wake | little room left; a transformer is unlikely to help on 200-step episodes, and the remaining gaps (gusts, wake outside the range) look like a matter of training data |
| 3. Learned world model | learn the dynamics, improve the policy by back-propagating through imagined steps | done on the wake: lower error than PPO on the wake and the swinging cylinder with a third of the solver steps. On all four families: level with PPO | the critic can run away and needs a bound; still water, which the model has not seen, is handled worse than by PPO |

- Route 2 is already our baseline, so it is not a separate experiment.
- Route 3 was expected to buy fewer solver steps and not a lower final error. On the wake it gave both, at the lengths we ran: PPO was not trained beyond 1.64 million steps, where its validation error was still falling slowly (0.067 to 0.070 at 1.47 million, 0.065 to 0.069 at 1.64 million).
- The order agreed was to finish route 1 first. Route 3 was started while those runs were still going, and route 1 then showed no benefit.
- Open on route 3, in the order we would take them: which of the two update counts carries the gain (the model's or the policy's); whether PPO given the same number of gradient steps per solver step closes the gap; more seeds for the long mixed runs; sensor noise, which the model's pressure input has never had to cope with.

Things to be honest about if asked:

- The main simulator is simplified. It is two-dimensional, ignores viscosity, and the robot is a rigid cylinder, not a swimming body. We chose this so the physics could be checked exactly. The viscous simulator added later removes the second simplification only.
- **The point-vortex flow families are one physics in different arrangements.** That simulator is not a full Navier-Stokes solver. It is the frictionless limit: a uniform stream plus ideal point vortices. Streets, random vortices and vortex pairs differ only in how the vortices are placed and how strong they are. The whole flow is described by a few numbers (where each vortex is and how strong), and the force on the robot is an exact formula of those numbers. A representation shared by all three families therefore exists by construction, which makes it unsurprising that the pretrained encoder can be reused.
- **So "generalises to unseen flows" means less here than it sounds.** We show transfer between vortex arrangements under the same physics, not between physically different conditions. In real water the robot sheds vortices of its own, vortices spread, merge and break up, and the flow cannot be described by a few numbers. The viscous simulator above is our first test of that: there the families do differ physically, prediction across families costs more, and the frozen pretrained encoder no longer helps control. Three dimensions, higher Reynolds numbers and a real body remain untested.
- **Even with shared physics the encoder did not learn pure physics.** On vortex pairs, its force prediction is still worse than that of a model trained on them (0.62 against 0.50 at the shortest look-ahead), so part of what it learned is specific to the training flows.
- The robot in the slide figures is driven by a simple hand-written controller that uses information a real robot would not have. It is there to make the picture move, and is not a result.
- A vortex that circles the robot forever is a feature of our simplified model. In real water it would break up. The failures of C0 are therefore more extreme than in reality.
- Using the same simulator for both stages cannot show that we save simulation cost. That claim waits for the FreeFlow stretch goal.
