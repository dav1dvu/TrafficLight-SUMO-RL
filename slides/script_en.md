# Presentation Script: Project 2 (English Version)

**Title:** Optimizing Intersection Traffic Signals Using Reinforcement Learning  
**Student:** Vu Nguyen Quoc Dat (Student ID: 20237425, MIS K68)  
**Supervisor:** Dr. Dang Huu Tu  
**Target duration:** 17 to 18 minutes (excluding Q&A)

---

### [Slide 1 | 00:00 - 00:35] Cover
Good morning professors and fellow students. My name is Vu Nguyen Quoc Dat, a Management Information Systems K68 student at the Faculty of Mathematics and Informatics, Hanoi University of Science and Technology. Today I am presenting Project 2, titled "Optimizing Intersection Traffic Signals Using Reinforcement Learning," supervised by Dr. Dang Huu Tu. The talk focuses on mixed urban traffic with Right-Turn-On-Red (RTOR) and transferring a 32-dimensional controller directly from a 3x3 intersection to an asymmetric 5x3 intersection.

### [Slide 2 | 00:35 - 01:05] Presentation Outline
This talk has five sections and takes about 17 to 18 minutes. I will briefly state the problem and the gaps in existing benchmarks, then spend most of the time on three engineering contributions: our 3x3 and 5x3 SUMO models, the topology-invariant 32D observation with a backlog-aware Semi-MDP reward, and our 120-run evaluation with statistical tests. I will close with an isolated 5-node 3D prototype around Nga tu Vong, our remaining limitations, and next steps.

---

### [Slide 3 | 01:05 - 02:15] Context and three main contributions
*(Section 1 transition)*

Urban intersections in Vietnam run on Mixed Traffic. Motorcycles, cars, and buses share the same lane space. At a red light, motorcycles filter forward and wait side by side inside a 3.75-meter lane. Many junctions also allow Right-Turn-On-Red (RTOR). At the same time, most intersections still use Fixed-Time plans, which waste green time whenever approach demand becomes unbalanced.

This project does not claim a brand-new RL algorithm from theory. Instead, it contributes three practical parts tailored to local traffic conditions:
First, two SUMO intersections (a symmetric 3x3 base and an asymmetric 5x3 transfer junction) using the SL2015 sublane model at 0.75-meter resolution, RTOR state `'s'`, and plus-or-minus 5 percentage-point fleet variation.
Second, a topology-invariant 32D observation vector and a backlog-aware Semi-MDP reward that let trained models transfer directly from 3x3 to 5x3.
Third, a 120-run benchmark over 5 seeds with ANOVA, paired t-tests, Cohen's d, Fundamental Diagram sweeps, and an isolated 5-node 4-level 3D prototype.

### [Slide 4 | 02:15 - 03:15] Gaps in existing traffic signal benchmarks
This table compares common open benchmarks like RESCO and sumo-rl with our setup. Most standard benchmarks assume 100% passenger cars driving along lane centers. That ignores motorcycle filtering and dedicated free right-turn lanes.

In addition, raw lane-by-lane observations tie a model to one fixed lane count. When a junction grows from 12 lanes to 16 lanes, the agent cannot be reused without changing its input layer and retraining from scratch. Our 32D movement-level representation removes that limit. We keep four familiar controllers (Fixed-Time, Max-Pressure, Q-Learning, and DQN) fixed in scope so the effect of the simulation model and the 32D design stays clear.

---

### [Slide 5 | 03:15 - 04:30] Two intersection topologies: symmetric 3x3 and asymmetric 5x3
*(Section 2 transition)*

The first contribution is our pair of 400-meter approach intersections in Eclipse SUMO. On the left is the symmetric 3x3 base intersection with 12 incoming and 12 outgoing lanes. Traffic splits 50/50 between North-South and East-West, with 60% going straight, 20% turning right, and 20% turning left. Normal demand is 6,000 vehicles per hour, and peak demand is 11,100 vehicles per hour.

On the right is the asymmetric 5x3 transfer intersection with 16 incoming and 16 outgoing lanes. The main North-South road has 5 lanes per direction, while the minor East-West road has 3 lanes. Demand splits 60/40 toward the main road, and the minor road carries 60% left-turn demand. Normal demand is 8,000 vehicles per hour, and peak demand is 14,800 vehicles per hour. Both intersections give every arm a dedicated RTOR lane (`'s'`), with a 15-second minimum green, 3-second yellow, and 5-second hold step.

### [Slide 6 | 04:30 - 05:30] Mixed fleet, SL2015 sublane model, and +-5% variation
Each lane is 3.75 meters wide, and SL2015 splits it into five 0.75-meter strips. This lets SUMO simulate up to three motorcycles waiting side by side, or one car beside one motorcycle in the same lane. That lateral behavior changes stop-line discharge capacity compared with single-file car traffic.

Our nominal fleet has 70% motorcycles (0.25 PCU), 25% passenger cars (1.0 PCU), and 5% buses of length 10.5 meters (2.0 PCU). For each scenario and seed, we resample these shares within plus or minus 5 percentage points, keeping buses at least 1% and the total at 100%. This checks whether each controller stays stable when traffic composition shifts slightly. All 100 main benchmark runs finish with zero collisions and zero teleports.

---

### [Slide 7 | 05:30 - 06:45] Topology-invariant 32D observation space
*(Section 3 transition)*

The second contribution enables direct transfer across different lane counts. Instead of reading each physical lane, we group lanes into 12 standard movements across the four arms (right, straight, left) and average values per lane.

This gives a fixed 32-dimensional vector for both 3x3 and 5x3. Slots 0 to 11 store the mean halting queue per lane divided by 60. Slots 12 to 23 store the mean occupancy per lane divided by 100. Slots 24 to 27 are a one-hot code for the active green phase. Slots 28 to 30 carry the current motorcycle, car, and bus ratios for dynamic PCU weighting. Slot 31 holds the elapsed green time divided by 120. As a result, a DQN network or Q-table trained on 3x3 loads directly into 5x3 with zero input-layer changes.

### [Slide 8 | 06:45 - 07:45] Backlog-aware Semi-MDP reward and BalancedReplayBuffer
During peak training, two practical issues appeared and shaped our reward design. First, including the four free RTOR lanes (`_0`) penalizes the agent for traffic the signal cannot control. Second, counting only in-network queues lets an agent hold cars outside the boundary to make internal queues look smaller. Our micro-reward removes the four RTOR lanes and adds 0.25 times the pending backlog count at the boundary.

Also, keeping a phase takes 5 seconds, whereas switching takes 18 seconds (3 seconds of yellow plus 15 seconds of minimum green). We handle this variable duration with an effective discount factor and the Semi-MDP holding factor shown on the slide. For DQN, a BalancedReplayBuffer separates normal and peak transitions and draws 50/50 mini-batches so fine-tuning on heavy traffic does not erase what the network learned on lighter traffic.

### [Slide 9 | 07:45 - 08:30] Four controllers customized for transfer
Here is a short summary of the four controllers without going over textbook derivations. Fixed-Time uses Webster presets tuned separately for each topology. Max-Pressure computes PCU-weighted incoming minus outgoing pressure directly from the 32D vector, so it moves to 5x3 with no training.

Q-Learning uses 864 compact invariant states built from the current phase, the busiest phase, demand gap, green duration, and two network-load bins split at 12 PCU per lane. DQN uses a compact Dueling Double-DQN with LayerNorm (`32 -> 128 -> 64 -> V + A`) and BalancedReplayBuffer. All four controllers run inside the same SumoIntersectionEnv, share the same 5 test seeds, and pass an anti-leakage check during training.

---

### [Slide 10 | 08:30 - 09:25] 120-run evaluation protocol and safety checks
*(Section 4 transition)*

The third contribution is a three-step evaluation protocol covering 120 simulations of 3,600 seconds each. Step 1 runs 20 Fixed-Time simulations on 3x3 to pick the better signal mode between `split_4phase` and `symmetric_4phase`. Step 2 runs 40 simulations comparing all four controllers on 3x3 under the winning mode. Step 3 tests transfer on 5x3 across 60 runs, covering both Zero-Shot and Fine-Tuned settings for Q-Learning and DQN.

We also run Fundamental Diagram sweeps across 10 demand levels per topology, reaching 13,500 veh/h on 3x3 and 18,000 veh/h on 5x3. All CSV outputs record zero collisions, zero teleports, and zero NaN values. We report six core metrics and test significance with One-Way ANOVA, paired Student's t-tests, Wilcoxon signed-rank tests, and Cohen's d.

### [Slide 11 | 09:25 - 10:10] Step 1: Signal mode selection on base 3x3
Step 1 gives a clear winner. On 3x3, `symmetric_4phase` outperforms `split_4phase` under both demand levels. In normal load, System Avg Wait drops from 319.57 seconds to 64.23 seconds. In peak load, it drops from 676.35 seconds to 590.01 seconds, while throughput climbs from 6,744.4 to 7,108.6 veh/h.

Across all 10 paired runs, global System Avg Wait drops from 497.96 to 327.12 seconds, with a paired t-test p-value of 2.24e-4, Wilcoxon p of 1.95e-3, and Cohen's d of -1.871. We lock `symmetric_4phase` for the remaining 100 runs.

### [Slide 12 | 10:10 - 11:25] Step 2: Base symmetric 3x3 benchmark
Now let us look at the 40-run benchmark on symmetric 3x3. Under normal demand (6,000 veh/h), Max-Pressure leads with 60.4 seconds of System Avg Wait, 76.3 seconds of Travel Delay, and 5,750.4 veh/h of Throughput. DQN follows at 71.0 seconds, and Q-Learning is at 115.4 seconds.

Under peak saturation (11,100 veh/h), Fixed-Time leads in System Avg Wait at 590.0 seconds and Throughput at 7,108.6 veh/h. When all four approaches are symmetric and saturated, switching less often (101 switches, 91.6% effective green) saves lost yellow time. Even so, Q-Learning still attains the lowest Travel Delay (259.6 seconds), and DQN keeps the shortest queue (402.0 vehicles). Under peak load, ANOVA reaches p < 0.001 on 17 out of 18 metrics.

### [Slide 13 | 11:25 - 12:55] Step 3: Asymmetric 5x3 transfer benchmark
This is the core empirical result of the project. On the asymmetric 5x3 intersection, ANOVA reaches p < 0.001 on 34 out of 36 metrics and p < 0.05 on all 36 out of 36 metrics.

Under normal load (8,000 veh/h), fine-tuned DQN leads on wait (37.7 s), delay (47.6 s), queue (80.5 veh), and CO2 per vehicle (311,488 mg/veh). Fixed-Time stays close at 40.1 seconds of wait and edges ahead in throughput at 7,730.2 veh/h.

Under peak demand (14,800 veh/h), all three adaptive controllers beat Fixed-Time (453.4 s wait, 10,635.8 veh/h). Max-Pressure achieves the lowest System Avg Wait at 397.3 seconds, down 12.4% versus Fixed-Time. Fine-tuned Q-Learning reaches the highest Throughput at 11,249.2 veh/h, up 5.8%. Fine-tuned DQN attains the lowest Travel Delay at 176.0 seconds (-40.3%), the shortest Mean Queue at 415.8 vehicles (-45.5%), and the lowest CO2 per vehicle at 551,817 mg/veh (-29.0%). Adaptive control pays off clearly once lanes and turning ratios become asymmetric.

### [Slide 14 | 12:55 - 14:05] Zero-Shot vs Fine-Tuned transfer: forgetting under normal load
This figure compares Zero-Shot transfer against Fine-Tuned transfer on 5x3. Fine-tuning DQN improves both demand regimes at the same time. In normal load, System Avg Wait drops 43.9%, from 67.3 seconds to 37.7 seconds. In peak load, it drops 23.0%, from 539.9 to 415.9 seconds, and Travel Delay falls 46.4%. BalancedReplayBuffer prevents the network from drifting away from normal traffic during fine-tuning.

By contrast, tabular Q-Learning shows clear forgetting under normal load. Fine-tuning pushes Q-Learning to top peak throughput, yet normal-load System Avg Wait jumps 176.4%, from 46.0 seconds to 127.0 seconds. Because the discrete table compresses global traffic load into only two bins around 12 PCU per lane, peak updates overwrite the normal-load policy.

### [Slide 15 | 14:05 - 15:05] Throughput, CO2 emissions, and inference time on 5x3
These two charts add operational context. On the left, under peak demand, adaptive control serves more vehicles while lowering CO2 per vehicle relative to Fixed-Time by cutting long stopped delays. On the right is average inference time per decision. Max-Pressure takes 0.036 ms, Q-Learning takes 0.082 ms, and DQN takes 0.467 ms. Even DQN uses less than 0.01% of the 5,000 ms decision interval, so all three run comfortably in real time.

There is also an honest trade-off in fairness across the four arms under 5x3 peak load. Wait-time standard deviation is 113.0 seconds for fine-tuned DQN and 78.2 seconds for Max-Pressure, compared with 35.2 seconds for Fixed-Time. Adaptive controllers prioritize the heavy main road and give less green time to the minor East-West road.

### [Slide 16 | 15:05 - 16:05] Fundamental Diagram discharge capacity
To check peak discharge capacity beyond the two benchmark loads, we ran Fundamental Diagram sweeps across 10 demand levels. On 3x3 at 13,500 veh/h demand, Q-Learning and Max-Pressure discharge about 4,450 PCU/h, close to Fixed-Time at 4,394.7 PCU/h.

On 5x3 at 18,000 veh/h demand, all three adaptive controllers expand observed capacity. Q-Learning reaches 7,520.5 PCU/h, which is 15.3% above Fixed-Time. Max-Pressure gains 12.8%, and DQN gains 9.9%. One technical caveat matters here: adaptive methods on 5x3 have not yet entered the declining congestion branch at 18,000 veh/h, so Greenshields fitting hits the jam-density bound of 600 PCU/km. We therefore report max observed discharge flow instead of extrapolated fitted values.

---

### [Slide 17 | 16:05 - 17:00] Isolated prototype: 5-node 4-level 3D network at Nga tu Vong
*(Section 5 transition)*

Alongside the single-intersection benchmark, I built an isolated extension in `extension_ngatuvong/` to test whether our SUMO workflow scales to a real urban corridor in Hanoi. Because it stays completely separate, all 97 out of 97 core pytest tests still pass.

The network uses 1:1 OpenStreetMap geometry covering 2.6 by 3.4 km around Nga tu Vong, aligned over 130 Esri zoom-17 satellite tiles with a UTM 48N error of 1.1 cm. It links five junctions across four elevation levels: the Kim Lien and Kim Dong underpasses at -6 m, ground roads plus 4.83 km of North-South railway at 0 m, the Nga tu Vong overpass at +6 m, and elevated Ring Road 2 at +14 m. The scene contains 4,774 3D buildings, 99 concrete piers, and 15 signal controllers, paired with an offline Three.js WebGL viewer. In a 1,800-second headless check at +50% load (54 O-D flows and 6 trains), 6,900 out of 6,948 vehicles entered the network (99.3%) with zero collisions, zero emergency stops, and 26 local teleports.

### [Slide 18 | 17:00 - 17:55] Summary, limitations, and next steps
To sum up, this project built 3x3 and 5x3 SUMO models tailored to mixed traffic in Vietnam, proposed a topology-invariant 32D observation with a backlog-aware Semi-MDP reward, and showed across 120 runs that adaptive methods outperform Fixed-Time when geometry and turning demand become asymmetric. We also prepared a 5-node 4-level 3D testbed around Nga tu Vong for future multi-agent work.

Three limitations remain open: the 864-state Q-table forgets normal load after 5x3 fine-tuning, adaptive control widens wait-time gaps between main and minor roads at peak load, and RL currently runs on single junctions with exact SUMO observations. Next steps are adding a minor-road fairness penalty to the reward, deploying multi-agent RL (MAPPO, QMIX, or CoLight) on the 5-node Nga tu Vong testbed, and testing sensor noise plus bus signal priority.

### [Slide 19-20 | 17:55 - 18:15] References and Thank You
This slide lists the main references used in the project. Thank you for your time and attention. I welcome your questions and feedback.
