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

Done: the simulator and its rendering, the test flows, the two hand-written controllers C0 and C4, the difficulty calibration, the pretraining data (4,096 training episodes, plus 512 for each test level), the prediction models, and a first round of learned control policies.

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

Things to be honest about if asked:

- The simulator is simplified. It is two-dimensional, ignores viscosity, and the robot is a rigid cylinder, not a swimming body. We chose this so the physics could be checked exactly.
- **Our flow families are one physics in different arrangements.** The simulator is not a full Navier-Stokes solver. It is the frictionless limit: a uniform stream plus ideal point vortices. Streets, random vortices and vortex pairs differ only in how the vortices are placed and how strong they are. The whole flow is described by a few numbers (where each vortex is and how strong), and the force on the robot is an exact formula of those numbers. A representation shared by all three families therefore exists by construction, which makes it unsurprising that the pretrained encoder can be reused.
- **So "generalises to unseen flows" means less here than it sounds.** We show transfer between vortex arrangements under the same physics, not between physically different conditions. In real water the robot sheds vortices of its own, vortices spread, merge and break up, and the flow cannot be described by a few numbers. Whether the result holds there is open. One reason for hope is that real flows at moderate speed are also dominated by distinct vortices, but that is a guess until we test on the FreeFlow data.
- **Even with shared physics the encoder did not learn pure physics.** On vortex pairs, its force prediction is still worse than that of a model trained on them (0.62 against 0.50 at the shortest look-ahead), so part of what it learned is specific to the training flows.
- The robot in the slide figures is driven by a simple hand-written controller that uses information a real robot would not have. It is there to make the picture move, and is not a result.
- A vortex that circles the robot forever is a feature of our simplified model. In real water it would break up. The failures of C0 are therefore more extreme than in reality.
- Using the same simulator for both stages cannot show that we save simulation cost. That claim waits for the FreeFlow stretch goal.
