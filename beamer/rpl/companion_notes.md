# Companion Notes for the RPL Final Project Slides

Updated November 13, 2026. Read alongside `main.pdf` in this folder.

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

The prediction task inside the policy (`fsi_sim/aux.py`, runs `C1-ft`, `C1-aux`, `C1-ft-aux` in `runs/ns/policy`). Three variants of the model-free recurrent policy, 3 seeds each, trained on the wake: *fine-tuning* starts the policy's LSTM from a pretrained LSTM predictor (all four families) and PPO then trains everything; *auxiliary loss* starts from scratch and, after every PPO update, also trains the LSTM to predict the next 12 forces; *both* combines them. **All nine runs were cancelled on 8 December between 0.33 and 0.82 million of the planned 1.5 million steps, and none was scored on the test levels.** What exists is the validation error during training (position error on 32 fixed wake episodes; range over the seeds still running at that step, with their number in brackets):

| Steps | Model-free (finished) | Fine-tuning | Auxiliary loss | Both |
| --- | --- | --- | --- | --- |
| 0.33M | 0.28 to 0.31 (3) | 0.30 to 0.41 (3) | 0.45 to 0.48 (3) | 0.53 to 0.65 (3) |
| 0.49M | 0.13 to 0.15 (3) | 0.18 to 0.19 (2) | 0.33 to 0.37 (2) | 0.23 to 0.33 (3) |
| 0.66M | 0.09 to 0.10 (3) | 0.12 to 0.14 (2) | 0.23 (1) | 0.17 (1) |
| 0.82M | 0.07 to 0.09 (3) | 0.09 (1) | no run left | 0.13 (1) |

- **Up to where they stopped, none of the three learns faster than the model-free policy.** Fine-tuning is the closest, the auxiliary loss alone the slowest.
- **Nothing can be said about the final error or about the other flow families.** The curves were still falling, and the later rows rest on one or two seeds. Whether the auxiliary task makes the policy carry over better to gusts, the swinging cylinder or vortex pairs is the question these runs were meant to answer, and it is open.
- Why the auxiliary loss is slower early on is not known. One guess, not tested: the gradients of the prediction task disturb the LSTM while the policy is still learning to hold station at all.
- To finish them: `scripts/train_policy.py --resume` continues from the saved `policy.zip` files (which are not in git). For these nine the reward normalisation and the auxiliary head were not saved, so a resumed curve has a seam; running them again from the start is cleaner. A run took 3 to 6 hours for 1.5 million steps depending on the card, so the nine cost roughly 40 GPU hours on the cluster they ran on (four on A100 and V100 cards, five on GTX 1080 Ti).
- **The scores do not depend on the card or the CUDA build.** Re-scoring wake L1 (C0, the foresight planner with one and two passes, C1-recurrent seeds 0 to 2; 128 episodes) gives the same mean position error to six decimals on an A100 and an RTX 3090 with the CUDA 12.6 build of PyTorch 2.14.1 and on an RTX 5070 Ti with the CUDA 13.0 build (checked 2026-12-18; largest relative difference between the 3090 and the 5070 Ti 0.0005%). From here on the environment is the CUDA 13.0 build (`requirements-lock.txt`), which the 5070 Ti needs, so new runs can be compared with the ones above.

What we conclude from the viscous simulator so far, and what we do not:

- The prediction task works and its representation transfers across physically different families at a visible but moderate cost.
- Using that representation as a frozen input to the policy does not help control here. The cleanest reading is that a recurrent policy learns what it needs from the reward alone, because the flow at this Reynolds number is regular enough.
- This does not show that prediction is useless for control. We finished testing one way of using it. Two others (fine-tuning the policy's own memory from the pretrained predictor, and keeping the force prediction as an auxiliary task) were interrupted half-way, see above: so far they learn no faster, and their final error and their behaviour on other families are unknown.
- Possible reasons why the frozen encoder falls behind, none of them tested: it keeps what force prediction needs, which may not be what the controller needs; the policy on top has no memory of its own to make up for it; and it was trained on exploration data, not on the states a station-keeping policy visits.
- Limits: two dimensions, Reynolds number 200, a cylinder with an ideal thruster, no sensor noise, 3 seeds, one training length. The reward differs from the point-vortex runs in one respect: leaving the bounds counts as a failure with a cost. Without it, no policy held station in the first 330 thousand steps, because a stream carries an idle robot out in about 15 steps.

Where next. Three routes were discussed for using prediction beyond a frozen encoder:

| Route | Idea | Where it stands | Cost and risk |
| --- | --- | --- | --- |
| 1. Prediction inside the policy | fine-tuning, or the force prediction as an auxiliary loss | interrupted, see above | cheap: run again, then score on the other families |
| 2. Longer history, more memory | let the policy read the sensor history itself | done: this is the model-free recurrent policy, 0.069 against the planner's 0.061 on the wake | little room left; a transformer is unlikely to help on 200-step episodes, and the remaining gaps (gusts, wake outside the range) look like a matter of training data |
| 3. Learned world model (Dreamer) | learn the dynamics, train the policy in imagined rollouts | not started | one to two weeks of work; imagined rollouts drift (our predictor's error is 0.2 to 0.5 after 3 time units) |

- Route 2 is already our baseline, so it is not a separate experiment.
- Route 3 is the only one that attacks the cost of the solver (about 300 environment steps per second on an A100). What it can buy is fewer solver steps, not a lower final error.
- Order agreed: finish route 1 first. If it shows a real benefit in final error, learning speed or on other families, go on to route 3; if all three are level with model-free, report that before starting anything larger.

Things to be honest about if asked:

- The main simulator is simplified. It is two-dimensional, ignores viscosity, and the robot is a rigid cylinder, not a swimming body. We chose this so the physics could be checked exactly. The viscous simulator added later removes the second simplification only.
- **The point-vortex flow families are one physics in different arrangements.** That simulator is not a full Navier-Stokes solver. It is the frictionless limit: a uniform stream plus ideal point vortices. Streets, random vortices and vortex pairs differ only in how the vortices are placed and how strong they are. The whole flow is described by a few numbers (where each vortex is and how strong), and the force on the robot is an exact formula of those numbers. A representation shared by all three families therefore exists by construction, which makes it unsurprising that the pretrained encoder can be reused.
- **So "generalises to unseen flows" means less here than it sounds.** We show transfer between vortex arrangements under the same physics, not between physically different conditions. In real water the robot sheds vortices of its own, vortices spread, merge and break up, and the flow cannot be described by a few numbers. The viscous simulator above is our first test of that: there the families do differ physically, prediction across families costs more, and the frozen pretrained encoder no longer helps control. Three dimensions, higher Reynolds numbers and a real body remain untested.
- **Even with shared physics the encoder did not learn pure physics.** On vortex pairs, its force prediction is still worse than that of a model trained on them (0.62 against 0.50 at the shortest look-ahead), so part of what it learned is specific to the training flows.
- The robot in the slide figures is driven by a simple hand-written controller that uses information a real robot would not have. It is there to make the picture move, and is not a result.
- A vortex that circles the robot forever is a feature of our simplified model. In real water it would break up. The failures of C0 are therefore more extreme than in reality.
- Using the same simulator for both stages cannot show that we save simulation cost. That claim waits for the FreeFlow stretch goal.
