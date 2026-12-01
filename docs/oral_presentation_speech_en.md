# ORAL DEFENSE PRESENTATION SCRIPT (ENGLISH VERSION - B1/B2)

* **Target Duration**: 12 - 13 minutes (fits 10 - 15 minute defense slot)
* **Slide Decks**: [presentation_slides.html](file:///C:/DATA/01_Projects/da2/turn-1/docs/presentation_slides.html) (bilingual switch) | [presentation_slides_en.html](file:///C:/DATA/01_Projects/da2/turn-1/docs/presentation_slides_en.html) (English)
* **Author**: Vu Nguyen Quoc Dat (Student ID: 20237425) - Management Information Systems K68, School of Applied Mathematics and Informatics, HUST
* **Advisor**: Dr. Dang Huu Tu

---

## TIME ALLOCATION TABLE (12 SLIDES - 12 MIN 30 SEC)

| Slide | Focus | Duration | Cumulative |
| :---: | :--- | :---: | :---: |
| 1 | Title and topic introduction | 0:30 | 00:30 |
| 2 | Problem statement and research gap | 1:00 | 01:30 |
| 3 | 5x2 intersection model, SL2015 sublane, and RTOR | 1:15 | 02:45 |
| 4 | Four traffic scenarios and four controllers | 1:15 | 04:00 |
| 5 | 80-run experimental matrix summary | 1:00 | 05:00 |
| 6 | Average waiting time and travel delay | 1:15 | 06:15 |
| 7 | Queue length and Max / P95 tail waiting time | 1:00 | 07:15 |
| 8 | Throughput and 3-class CO2 emissions | 1:15 | 08:30 |
| 9 | Dynamic wave queue dynamics and RL training curves | 1:00 | 09:30 |
| 10 | Real-time inference latency and phase switching tradeoff | 1:00 | 10:30 |
| 11 | ANOVA and Paired Student's t-test validation | 1:00 | 11:30 |
| 12 | Conclusion, limitations, and future work | 1:00 | 12:30 |

---

## DETAILED PRESENTATION SCRIPT

### Slide 1 - Introduction (00:00 - 00:30)
Good afternoon, members of the defense committee. My name is Vu Nguyen Quoc Dat. I am a Management Information Systems K68 student at the School of Applied Mathematics and Informatics, Hanoi University of Science and Technology. Under the supervision of Dr. Dang Huu Tu, today I will present my Project 2 thesis: "Traffic Signal Control for a 5x2 Mixed-Traffic Intersection with RTOR in SUMO."

### Slide 2 - Problem Statement and Research Gap (00:30 - 01:30)
City traffic in Vietnam has a mixed vehicle flow. It includes about 80% motorcycles, 15% cars, and 5% buses that are 10.5 meters long. Unlike cars that stay in one lane, motorcycles move between larger vehicles and wait side by side at the stop line. Also, Right-Turn-On-Red, or RTOR, helps right-turning vehicles clear the junction early. However, on shared side-road lanes, stopped buses or straight-going vehicles often block right turns.

Common international benchmarks like RESCO and CityFlow usually assume car-only traffic that stays strictly in lanes. To solve this gap, I built an asymmetric 5x2 intersection in SUMO. It combines sublane movement, RTOR, 5% buses, and a 15-second minimum green rule. This lets us fairly compare classic and reinforcement learning controllers on traffic efficiency, CO2 emissions, and decision speed.

### Slide 3 - 5x2 Intersection Model, SL2015 Sublanes, and RTOR (01:30 - 02:45)
In SUMO, I designed an asymmetric 5x2 intersection with 400-meter approaches. The main North-South road has five dedicated lanes per direction: one right-turn lane, three straight lanes, and one protected left-turn lane. The smaller East-West road has two shared lanes per direction that mix straight movement with right or left turns.

To model how motorcycles weave between vehicles, I turned on the SL2015 sublane model with a 0.8-meter width resolution. This splits each lane into virtual sublanes. The signal controller manages 18 links across 8 phases and uses Split-Phasing on the East-West road to stop cross-conflicts on the shared lane. Four right-turn links use RTOR during red phases. Across all approaches, 70% of vehicles go straight, 15% turn right, and 15% turn left, giving an average factor of 0.45 PCU per vehicle.

### Slide 4 - Four Traffic Scenarios and Four Controllers (02:45 - 04:00)
I created four 3,600-second scenarios, each matching one real hour of traffic. S1 Normal has 8,000 vehicles per hour. S2 Peak has 14,800 vehicles per hour. S3 Asymmetric has 12,000 vehicles per hour with a shifted 55/45 flow split between the two roads. S4 Dynamic Wave changes load every 15 minutes, moving from 8,000 to 14,800, then 12,000, and down to 6,400 vehicles per hour.

All four controllers use the same 36-dimensional state interface, a 15-second minimum green time, a 3-second yellow time, and a 5-second decision step:
1. Fixed-Time uses a 105-second Webster cycle tuned for the S1 normal load.
2. Max-Pressure calculates queue pressure using 3-class PCU weights across 14 incoming and outgoing lanes.
3. Semi-MDP Q-Learning groups the state into 144 phase-aligned states and uses a visit-count mask so it does not get stuck on unvisited actions.
4. Deep Q-Network, or DQN, uses a neural network that reads the continuous 36-dimensional state directly, together with a 20,000-sample replay buffer and a target network.

### Slide 5 - 80-Run Benchmark Summary (04:00 - 05:00)
The test matrix runs 4 controllers across 4 scenarios and 5 random seeds, making 80 one-hour simulations in total. All 80 runs finished safely with zero collisions and zero teleports. Trip completion rates ranged from 59.2% to 87.5%.

The summary table shows clear strengths for each load level. Fixed-Time works very well at its design load S1 and in the asymmetric scenario S3. Under heavy peak traffic in S2, however, DQN leads in waiting time, travel delay, queue length, throughput, and emissions per vehicle.

### Slide 6 - Average Waiting Time and Travel Delay (05:00 - 06:15)
The first chart compares waiting time and travel delay across the four scenarios. In S1 and S3, Fixed-Time keeps completed-trip waiting time lowest at 158.9 seconds and 183.1 seconds. However, when traffic rises to 14,800 vehicles per hour in S2, Fixed-Time waiting time jumps to 250.8 seconds, and system-wide waiting time reaches 659.0 seconds. Under this peak load, DQN lowers completed-trip waiting time by 25.0% to 188.1 seconds and cuts system-wide waiting time by 17.2% to 545.3 seconds. In S4 Dynamic Wave, Max-Pressure gets the lowest waiting time at 202.1 seconds, while DQN keeps travel delay lowest at 266.9 seconds.

### Slide 7 - Queue Length and Max / P95 Waiting Time (06:15 - 07:15)
The next two charts show queue lengths and extreme waiting times. Because the SL2015 model lets motorcycles queue side by side, peak S2 queues stay between 1,931.5 meters with DQN and 2,310.9 meters with Fixed-Time. This fits easily inside the 5,600-meter total road space without blocking upstream links.

Looking at the highest waiting times shows a fairness tradeoff. Fixed-Time rotates phases evenly, so it keeps maximum waiting time between 939 and 1,067 seconds. In contrast, adaptive controllers in S2 Peak serve the busy main road first, which pushes maximum waiting time on the side road up to 1,420 to 1,474 seconds.

### Slide 8 - Throughput and 3-Class CO2 Emissions (07:15 - 08:30)
For intersection throughput and emissions in S2 Peak, DQN reaches the highest flow at 9,722.2 vehicles per hour, which is 11.1% higher than Fixed-Time. It also records the lowest CO2 per vehicle at 627,586 milligrams per vehicle. Q-Learning ranks second in throughput at 9,553.8 vehicles per hour, up 9.2%.

When we break down CO2 by vehicle type, an important point stands out. Even though buses are only 5% of all vehicles, they produce 1,148.1 kilograms of CO2 in S2 under DQN. That is almost equal to the 1,228.2 kilograms produced by all 15% of passenger cars combined. This shows why buses must be included in urban emission models.

### Slide 9 - Dynamic Wave Dynamics and RL Training Curves (08:30 - 09:30)
In the 3,600-second timeline for S4 Dynamic Wave, all four controllers react right away when traffic jumps from 8,000 to 14,800 vehicles per hour at 900 seconds. They stay stable during the asymmetric stage and clear queues quickly after 2,700 seconds.

During cyclic multi-scenario training, Q-Learning ran for 32 episodes and visited 58 out of 144 states. DQN ran 25,355 gradient updates over 20 episodes. In validation tests, both RL agents achieved 100% zero-starvation, meaning no branch was left waiting without a green light.

### Slide 10 - Inference Latency and Phase Switching Tradeoffs (09:30 - 10:30)
Timing checks after warmup show that both RL agents are fast enough for real-time use. Q-Learning table lookup takes 0.036 to 0.041 milliseconds per decision, with a maximum under 0.20 milliseconds. This is about ten times faster than DQN. DQN neural inference takes 0.370 to 0.433 milliseconds on average, with a maximum of 1.30 milliseconds. Both are thousands of times faster than the 5,000-millisecond control step.

The phase switching chart also confirms that both Q-Learning and DQN switch phases actively, between 125.6 and 164.0 times per hour, with effective green ratios from 0.864 to 0.895. Neither agent gets stuck holding a single phase.

### Slide 11 - Statistical Validation: ANOVA and Paired t-test (10:30 - 11:30)
All 80 simulation runs were checked with formal statistical tests. Across 72 one-way ANOVA tests, 53 tests reach strong significance with p below 0.001, and 67 tests reach significance with p below 0.05.

Direct paired t-tests between DQN and Q-Learning across the five random seeds show that DQN lowers average waiting time by 8.9% in S2 Peak with statistical significance. In S1, S3, and S4, waiting-time differences between the two RL agents are not statistically significant, while Q-Learning stays significantly faster in decision time across all four scenarios.

### Slide 12 - Conclusion, Limitations, and Future Work (11:30 - 12:30)
In summary, this project built a verified 5x2 RTOR mixed-traffic environment and completed an 80-run benchmark with zero collisions. DQN performs best under heavy peak congestion, while Fixed-Time remains effective at steady design loads.

There are three main limitations. First, the model covers only a single intersection. Second, peak-load RL policies show a tradeoff between total throughput and side-road maximum waiting time. Third, the 36-dimensional state comes from clean simulation data without sensor noise. In future work, I plan to expand to multiple intersections using Multi-Agent Reinforcement Learning, add Transit Signal Priority for buses, and connect Edge AI vision models to read traffic states from real cameras.

Thank you for listening. I am ready to answer your questions.
