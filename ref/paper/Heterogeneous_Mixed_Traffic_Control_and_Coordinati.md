# Heterogeneous Mixed Traffic Control and Coordination 

Iftekharul Islam ${ }^{1}$, Weizi Li ${ }^{1}$, Shuai Li ${ }^{2}$, and Kevin Heaslip ${ }^{2}$


#### Abstract

Urban intersections, filled with a diverse mix of vehicles from small cars to large semi-trailers, present a persistent challenge for traffic control and management. This reality drives our investigation into how robot vehicles (RVs) can transform such heterogeneous traffic flow, particularly at unsignalized intersections where traditional control methods often falter during power failures and emergencies. Using reinforcement learning (RL) and real-world traffic data, we study heterogeneous mixed traffic across complex intersections under gradual automation by varying RV penetration from 10\% to 90\%. The results are compelling: average waiting times decrease by up to $86 \%$ and $91 \%$ compared to signalized and unsignalized intersections, respectively. Additionally, we uncover a "rarity advantage," where less frequent vehicles, such as trucks, benefit the most from RV coordination (by up to $\mathbf{8 7 \%}$ ). RVs' presence also leads to lower $\mathbf{C O}_{2}$ emissions and fuel consumption compared to managing traffic via traffic lights. Moreover, space headways decrease across all vehicle types as RV rate increases, indicating better road space utilization. These results highlight the potential of RVs to manage heterogeneous mixed traffic in complex environments with optimized traffic efficiency and minimized environmental impact.


## I. INTRODUCTION

Urban roadways are dominated by heterogeneous traffic, characterized by a mix of vehicles such as passenger cars, trucks, vans, and more. The complexities arising from the varying sizes, speeds, and maneuverability of these vehicle types significantly affect overall road performance [1]. For example, larger vehicles like trucks require more space and tend to cause delays, while smaller cars navigate more easily [2], [3]. These differences often disrupt traffic flow, as slower vehicles interfere with the movement of faster ones, increasing instability and complicating traffic management [4]. As a result, traffic congestion intensifies, causing extended commute times and significant economic impacts. In the U.S. alone, drivers lose an average of 100 hours annually to traffic congestion, resulting in economic losses of \$1,400 per person [5].

Intersections play a crucial role in urban traffic systems where vehicles converge and disperse. Traditionally, traffic lights are used as to manage these complex interactions. However, intersections can turn into congestion points, especially when such control methods fail or are absent. Natural disasters, large-scale power failures, or system malfunctions can disable traffic signals, converting typically controlled

[^0]intersections into unregulated crossings. Additionally, during temporary road configuration due to construction, intersections may lack signalization. These various situations pose significant traffic management challenges for urban areas, forcing them to navigate complex traffic conditions without traffic lights for extended periods [6], [7].

The emergence of robot vehicles (RVs) with varying degrees of self-driving capabilities has the potential to transform urban traffic management. These vehicles can be leveraged to regulate nearby human-driven vehicles (HVs) so that the mixed traffic, consisting of both RVs and HVs, can be optimized for various objectives such as improving efficiency or reducing emissions [8]-[14]. When selecting control strategies for mixed traffic, reinforcement learning (RL) has demonstrated significant potential due to its modelfree characteristics [13], [15]-[17]. RL is particularly wellsuited for managing multi-agent systems at complex and dynamic environments, e.g., traffic at unsignalized intersections, because of its flexibility to adapt and learn effective strategies [18]. Unlike traditional rule-based systems, RL can potentially discover novel solutions that might not be apparent to human traffic engineers [19]. This combination of RVs and RL presents a promising approach for addressing the challenges of mixed traffic control and coordination.

Despite the aforementioned advancements, a significant gap exists between current research of mixed traffic and the complexities of real-world traffic: nearly all existing studies assume homogeneous traffic. Real-world traffic, on the other hand, features a variety of vehicle types, i.e., heterogeneous traffic, equipped with a wide range of kinematic and dynamic parameters. These factors are essential for effective traffic control and management [1]-[4]. The limitations of homogeneous traffic become more pronounced when factoring in the complexity of test environments and varying RV penetration rates, raising several important research questions.

- Is it feasible to implement heterogeneous mixed traffic control in complex environments?
- What are the performance implications for entire traffic and different vehicle types in terms of efficiency and environmental impact?
- How do varying RV penetration rates affect performance outcomes?

Addressing these questions will significantly enhance the applicability of mixed traffic control and coordination, particularly in complex environments like unsignalized intersections where traditional control methods may be absent.

In this study, we aim to fill the critical gap by demonstrating the feasibility of heterogeneous mixed traffic control and coordination in complex environments. We also conduct
comprehensive experiments to evaluate efficiency and environmental impact of the heterogeneous traffic. Specifically, our contributions are the following.

- Our approach incorporates multiple vehicle types, including passenger cars, pickups, vans, semi-trailers, and trucks, extracted from real-world traffic data.
- Our method is implemented and tested across multiple complex, real-world intersection layouts.
- Our experiments are grounded in vehicle type distributions that mirror actual urban traffic composition.
- Our detailed analysis examines various RV penetration rates to understand the impact of gradual automation in mixed traffic environments.

To the best of our knowledge, this is the first study investigating the RL-based control and coordination of heterogeneous mixed traffic in complex environments. The findings and insights extend the frontier of emerging mixed traffic research.

## II. RELATED WORK

The diversity in vehicle characteristics within heterogeneous traffic poses numerous challenges for traffic management. Studies show that the composition of traffic significantly impacts overall road performance, with larger and slower vehicles often exacerbating congestion and causing delays [1], [20]. Sun et al. [4] demonstrate that considering traffic heterogeneity, particularly leader-follower compositions and driving styles, is crucial for accurately modeling traffic dynamics, as neglecting these factors can lead to substantial estimation errors.

At intersections, these challenges are more pronounced. Mohan and Chandra [3] reveal that larger vehicles like trucks and buses require longer gaps to navigate intersections safely, which reduces overall intersection capacity and increases delays. Furthermore, safety evaluations and conflicting vehicle speeds indicate that interactions between diverse vehicle types greatly affect the likelihood of conflicts [21]. Suriyarachchi et al. [22] propose a game-theoretic framework to manage heterogeneous traffic at intersections. Their approach optimizes the sequence of vehicle entries at unsignalized intersections to reduce fuel consumption. However, gametheoretic methods may face scalability issues in more unpredictable traffic scenarios [23].

Several studies explore the management of traffic at unsignalized intersections, particularly for connected and autonomous vehicles (CAVs). Early work by Dresner and Stone [24] introduces a multi-agent intersection control mechanism where CAVs reserve space-time slots in a firstcome, first-serve (FCFS) manner. Jin et al. [25] expand on this pioneer work by applying FCFS scheduling to CAV platoons, while Chen et al. [26] propose a controllable gap strategy that adjusts the time gap between vehicles based on their speed and conflict relationships to prevent collisions. Researchers also examine decentralized approaches, such as the consensus-based control method for managing the trajectories of CAVs by Mirheli et al. [27] and Malikopoulos et al.'s work [28] for optimizing the energy consumption. These methods typically assume a fully autonomous environment.

Recently, studies show the effectiveness of RL in managing and optimizing mixed traffic across various scenarios. Wang et al. [17], [29] demonstrate the effectiveness of decentralized multi-agent RL approach for managing mixed traffic at complex, unsignalized intersections, showing significant reductions in waiting time with high RV penetration. Villarreal et al. [10] explore the use of image observations instead of precise traffic information for mixed traffic control via RL. Poudel et al. [30], [31] propose an RL framework that incorporates real-world driving profiles into mixed traffic control and enhances traffic safety, stability, and efficiency. Yan and Wu [32] introduce a model-free RL method for controlling mixed traffic at unsignalized intersections using multi-agent policy decomposition. Peng et al. [33] apply RL to improve mixed traffic efficiency at unsignalized intersections via CAVs. Similarly, Shi et al. [34] present how RLbased method can effectively reduce collisions and improve traffic flow at urban unsignalized intersections compared to traditional control methods.

Despite significant progress, most existing studies face two major limitations: 1) homogeneous traffic is assumed, and 2) the test environment is simplified (either by limiting the number of conflicting vehicles or using idealized intersection topologies). This lack of real-world complexity hinders the applicability of the proposed techniques. We aim to fill the gap by demonstrating the effectiveness of RL for managing heterogeneous mixed traffic in complex environments.

## III. METHODOLOGY

## A. RL-based Heterogeneous Traffic Control

We formulate the problem of managing heterogeneous mixed traffic at unsignalized intersections as a Partially Observable Markov Decision Process (POMDP), defined as the collection $\left(\mathcal{X}, \mathcal{U}, \mathcal{P}, \mathcal{R}, \mathcal{Y}, \mathcal{V}, \mathcal{P}_{0}, \gamma\right)$. Here, $\mathcal{X}$ represents the set of all possible states; $\mathcal{U}$ denotes the set of available actions; $\mathcal{P}\left(x^{\prime} \mid x, u\right)$ describes the probability of transitioning to a new state $x^{\prime}$ given the present state $x$ and action $u$; and $\mathcal{R}(x, u)$ defines the reward function that provides feedback based on the state-action pair. The observation space $\mathcal{Y}$ captures the partial view of the environment each RV receives, with $\mathcal{V}(y \mid x)$ representing the probability of receiving an observation $y$ from the state $x . \mathcal{P}_{0}$ is the distribution of initial states, and $\gamma$ represents the factor for discounting future rewards. At each step $t$, an RV chooses an action $u_{t} \in \mathcal{U}$ using the policy $\pi_{\theta}\left(u_{t} \mid x_{t}\right)$. The environment transitions to the next state $x_{t+1}$, and the RV receives a reward $r_{t}$. The goal is to maximize the total discounted reward: $\mathcal{R}_{t}=\sum_{i=t}^{T} \gamma^{i-t} r_{i}$ [17].

RVs decide between two possible actions: Stop and Go. Stop halts the RV before entering the intersection, while Go allows it to proceed. The observation $y_{t}$ of an RV at time $t$ encompasses traffic conditions at the intersection:

$$
y_{t}=\bigoplus_{k \in K}\left\langle l_{k}, w_{k}\right\rangle \bigoplus_{k \in K} o_{k},
$$

where $K$ is the set of traffic directions, $l_{k}$ is the queue length in direction $k, w_{k}$ is the average waiting time in direction $k$, and $o_{k}$ shows the intersection occupancy status.

We design the reward function to encourage traffic efficiency (reduced average waiting times) and discourage vehicle movement conflicts. At time step $t$, the reward $r_{t}$ is defined as $r_{t}=\alpha h_{t}+c_{t}$, where $h_{t}$ is the local reward, $\alpha$ is the weight for local rewards, and $c_{t}$ is the conflict penalty. $h_{t}$ is defined as:

$$
h_{t}= \begin{cases}-w_{k}, & \text { if Stop; } \\ w_{k}, & \text { if Go, }\end{cases}
$$

and $c_{t}$ is defined as:

$$
c_{t}= \begin{cases}-1, & \text { if conflict occurs; } \\ 0, & \text { otherwise }\end{cases}
$$

## B. Heterogeneous Traffic and Complex Intersections

To construct heterogeneous traffic, we analyze the realworld traffic dataset I-24 MOTION [35] and extract the vehicle types and their ratios within: passenger cars (70\%), pickups (3\%), vans (15\%), semi-trailers (11\%), and trucks (1\%) [31]. The kinematic and dynamic parameters of these vehicle types are presented in Table I [35], [36]. Our study scenarios are four real-world intersections shown in Fig. 1, with the number of incoming lanes 21, 19, 18, and 16 for intersection I, II, III, and IV, respectively.

## C. Evaluation Metrics

We provide comprehensive analysis of heterogeneous mixed traffic in terms of traffic efficiency, environmental impact, and vehicle distribution using the following metrics.

1) Average Waiting Time ( $W_{\text {avg }}$ ): Average waiting time is defined as the mean time that vehicles spend waiting at the intersection [17]: $W_{\text {avg }}=\frac{1}{N} \sum_{i=1}^{N} W_{i}$, where $N$ is the total number of vehicles and $W_{i}$ is the waiting time of vehicle $i$. We use this metric to assess the overall traffic efficiency. Lower values indicate smoother traffic flow and reduced congestion.
2) $\mathrm{CO}_{2}$ Emission ( $E_{\mathrm{CO}_{2}}$ ): We use $\mathrm{CO}_{2}$ emission to study the environmental impact of heterogeneous mixed traffic. It is calculated as the average amount of carbon dioxide emitted by vehicles at the intersection over a certain time period [37]: $E_{\mathrm{CO}_{2}}=\frac{1}{N} \sum_{i=1}^{N} E_{i}$, where $N$ is the total number of vehicles and $E_{i}$ is the $\mathrm{CO}_{2}$ emission of vehicle $i$.

TABLE I
The kinematic and dynamic parameters of each vehicle type.
| Parameter | Passenger Car | Pickup | Van | Semitrailer | Truck |
| :--- | :--- | :--- | :--- | :--- | :--- |
| Length (m) | 5 | 5.8 | 5.5 | 16.5 | 7.1 |
| Width (m) | 1.8 | 2 | 2 | 2.55 | 2.4 |
| Height (m) | 1.5 | 1.9 | 2.1 | 4 | 2.4 |
| Mass (kg) | 1500 | 2500 | 3000 | 15000 | 12000 |
| Min Gap (m) | 2.5 | 2.5 | 2.5 | 2.5 | 2.5 |
| Accel. $\left(\mathrm{m} / \mathrm{s}^{2}\right)$ | 2.6 | 2.6 | 2.6 | 1.0 | 1.3 |
| Decel. ( $\mathrm{m} / \mathrm{s}^{2}$ ) | 4.5 | 4.5 | 4.5 | 4 | 4 |
| Max Speed (m/s) | 55.56 | 33.33 | 27.78 | 36.11 | 36.11 |


3) Fuel Consumption $\left(F_{\text {avg }}\right)$ : Fuel consumption is the average amount of fuel consumed by vehicles within the intersection over a specified time period [37]: $F_{\text {avg }}=$ $\frac{1}{N} \sum_{i=1}^{N} F_{i} . N$ is the total number of vehicles and $F_{i}$ is the fuel consumed by vehicle $i$. This metric provides insights into the energy efficiency of the traffic system.
4) Space Headway $\left(H_{\text {space }}\right)$ : Space headway is measured as the average distance between the front bumper of a vehicle and the front bumper of the vehicle immediately ahead [38]: $H_{\text {space }}=\frac{1}{M} \sum_{j=1}^{M}\left(X_{j+1}-X_{j}\right)$, where $M$ is the total number of vehicle pairs, $X_{j}$ is the position of the vehicle $j$, and $X_{j+1}$ is the position of the vehicle immediately ahead of the vehicle $j$. Space headway represents how efficiently vehicles utilize available road space and maintain safe distances.

## IV. EXPERIMENTS

We begin by introducing our experiment setup, then present the results on overall traffic efficiency. This is followed by a detailed discussion of both efficiency and environmental impact within heterogeneous mixed traffic.

## A. Experiment Setup

We model RVs as passenger cars to streamline the complexity of the simulations while still capturing the essence of mixed traffic dynamics. Passenger cars represent the most common vehicle type on urban roads, making them a practical choice for evaluating RV control and coordination. To evaluate the performance of heterogeneous mixed traffic, we compare two baselines: (1) HV-Signalized: all HVs with traffic signals, representing the traditional intersection management method; and (2) HV-Unsignalized: all HVs without traffic signals, representing the unsignalized scenarios. The selected metrics-average waiting time, $\mathrm{CO}_{2}$ emissions, fuel consumption, and space headway-enable us to holistically assess traffic efficiency and environmental impact.

For training the RL policy, we use Rainbow DQN [39] with 1,000 iterations, leveraging an Intel i9-13900KF processor and NVIDIA GeForce RTX 4090 graphics card. The policy's architecture is a three-layer neural network with

![](https://cdn.mathpix.com/cropped/88a1dfc4-7728-4563-b1a4-148f162b051a-3.jpg?height=645&width=853&top_left_y=1833&top_left_x=1089)
Fig. 1. Real-world and complex intersections used in our study.

512 units per hidden layer. The learning process uses a rate of 0.0005 and a 0.99 discount factor. RV penetration rates vary from 10\% to 90\%, incrementing by 10\%. We perform 10 evaluations for each RL policy, averaging the outcomes over a 1000-second timeframe. The vehicle type ratios are adjusted based on the RV rates as shown in Table II

## B. Overall Traffic Efficiency

The traffic demands for the four unsignalized intersections are extracted from real-world data [17]. Specifically, intersection I has 1,157 vehicles per hour (v/h), intersection II has $1,089 \mathrm{v} / \mathrm{h}$, intersection III sees $928 \mathrm{v} / \mathrm{h}$, and intersection IV experiences the lowest demand at 789 v/h.

Table III highlights the results for average waiting time at four intersections under different scenarios. Across all four intersections, increasing the RV rate leads to substantial reductions in average waiting times compared to both baseline scenarios, indicating improved traffic efficiency. At intersection I, the waiting time decreases from 122.35 s at 10\% RV to 12.90 s at 90\% RV, achieving maximum improvements of $\mathbf{6 5 . 4 8 \%}$ and $\mathbf{8 9 . 9 2 \%}$ over HV-Signalized and HV-Unsignalized. At intersection II, the highest improvement comes at RV rate 80\% (8.32 s), providing a 86.39\% gain over HV-Signalized and $\mathbf{6 7 . 4 2} \boldsymbol{\%}$ over HV-Unsignalized baselines. Intersections III and IV also demonstrate significant gains, with maximum improvements of 50.13\% and 77.54\% over signalized, and 77.65\% and 91.19\% over unsignalized baselines, respectively. These results highlight the potential of RVs in dramatically reducing congestion and improving throughput of mixed traffic, compared to traditional control method via traffic lights. Fig. 2 shows an example scenario at intersection I.

## C. Traffic Heterogeneity Evaluation

The incorporation of RVs into traffic systems poses unique challenges when considering the diverse range of vehicle types present on urban roadways. These challenges arise from varying vehicle sizes, speeds, and maneuvering capabilities, which complicate traffic flow coordination including

TABLE II
Vehicle Type Ratios for Different RV Penetration Rates. The INITIAL DISTRIBUTION IS EXTRACTED FROM THE I-24 MOTION dataset [35], with RVs introduced as passenger cars. As RV RATE INCREASES, ONLY THE PASSENGER CAR (NON-RV) RATIO DECREASES UNTIL 70\%, AFTER WHICH OTHER VEHICLE TYPE RATIOS are proportionally reduced to maintain the total at 100\%.
| RV (\%) | Passenger Car (non-RV) (\%) | Pickup (\%) | Van (\%) | Semitrailer (\%) | Truck (\%) |
| :--- | :--- | :--- | :--- | :--- | :--- |
| 10 | 60 | 3 | 15 | 11 | 1 |
| 20 | 50 | 3 | 15 | 11 | 1 |
| 30 | 40 | 3 | 15 | 11 | 1 |
| 40 | 30 | 3 | 15 | 11 | 1 |
| 50 | 20 | 3 | 15 | 11 | 1 |
| 60 | 10 | 3 | 15 | 11 | 1 |
| 70 | 0 | 3 | 15 | 11 | 1 |
| 80 | 0 | 2 | 10 | 7.3 | 0.7 |
| 90 | 0 | 1 | 5 | 3.7 | 0.3 |


![](https://cdn.mathpix.com/cropped/88a1dfc4-7728-4563-b1a4-148f162b051a-4.jpg?height=642&width=851&top_left_y=174&top_left_x=1091)
Fig. 2. Traffic conditions at intersection I at 10-minute mark, RVs in red and HVs in white. (a) HV-Signalized: Traffic flow is controlled via traffic lights. (b) HV-Unsignalized: Intersection quickly becomes congested without traffic lights, resulting in severe gridlock in all directions. (c) Mixed traffic at 10\% RV rate: While slightly better than HV-Unsignalized, HVs still dominate the flow, limiting the RVs' ability to fully optimize the intersection. (d) Mixed traffic at 60\% RV rate: RVs learn to adapt to unsignalized conditions, significantly reducing congestion and improving traffic flow. This highlights the potential of RV-based traffic management in complex intersections.

intersection management. Here we examine how different vehicle types-passenger cars, pickups, vans, semi-trailers, and trucks-respond to increasing RV rates in terms of traffic efficiency and environmental impact.

1) Average Waiting Time: Fig. 3 (top row) presents the average waiting times at intersections for different vehicle types across RV rates, compared to HV-Signalized. We observe that all vehicle types experience a decrease in waiting time as RV rate increases, indicating a broad positive impact of RV introduction on traffic efficiency. However, the magnitude of improvement varies across vehicle types.

Trucks exhibit the most significant improvement, with waiting time reducing from 60.80 s at 10\% RV rate to 4.50 s at 90\% RV rate-an $\mathbf{8 7 . 0 3 \%}$ reduction compared to HV-Signalized (34.68 s). Pickups, with the second lowest percentage in the traffic, show similar patterns of improvement—up to 77.52\% reduction vs. HV-Signalized. Semi-trailers show less dramatic improvements, with waiting time reducing from 79.97 s to 20.12 s-61.57\% reduction compared to HV-Signalized. Passenger cars and vans constitute the majority of traffic, showing significant but comparatively smaller improvements. Passenger cars see their average waiting time decrease to 23.99 s, while vans improve to 19.68 s, achieving 52.46\% and 61.51\% improvements, respectively, compared to HV-Signalized. The results show varied impacts of RV coordination, with less frequent vehicles like trucks and pickups experiencing the greatest reductions in waiting times, while more common vehicles like passenger cars and vans show moderate improvements.

To understand this trend better, we present the percentage improvements in waiting times for the vehicle types at key RV rates compared to HV-Signalized in Table IV. The disproportionate benefit for less-frequent vehicles like trucks and

TABLE III
Average Waiting Time (s) at four unsignalized intersections under different traffic control scenarios. Increasing RV rates LEAD TO SIGNIFICANT REDUCTIONS IN WAITING TIMES ACROSS ALL INTERSECTIONS COMPARED TO HV-SIGNALIZED AND HV-UNSIGNALIZED, especially when RV penetration rate is 60\% or above. For intersection I, waiting time reduces from 122.35s at 10\% RV rate to 12.90s at 90\% RV rate. Intersection II achieves its best performance at 80\% RV rate, with an 86.39\% reduction compared to HV-Signalized. Intersections III and IV demonstrate more variable improvements, but still achieve significant reductions in WAITING TIMES AT HIGHER RV RATES (E.G., 60\% AND 50\%, RESPECTIVELY).
| Intersection | HV-Signalized | HV-Unsignalized | RV Penetration Rate |  |  |  |  |  |  |  |  |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- |
|  |  |  | 10\% | 20\% | 30\% | 40\% | 50\% | 60\% | 70\% | 80\% | 90\% |
| I | 37.37 | 127.97 | 122.35 | 97.16 | 90.85 | 47.78 | 38.52 | 21.70 | 23.31 | 17.31 | 12.90 |
| II | 61.13 | 25.54 | 31.88 | 38.13 | 11.72 | 16.77 | 9.54 | 8.34 | 9.63 | 8.32 | 8.81 |
| III | 50.61 | 112.94 | 105.07 | 81.71 | 62.95 | 46.51 | 50.15 | 25.24 | 39.94 | 44.46 | 31.05 |
| IV | 39.71 | 101.32 | 54.08 | 56.33 | 50.12 | 14.59 | 8.92 | 22.11 | 17.87 | 11.83 | 10.39 |


![](https://cdn.mathpix.com/cropped/88a1dfc4-7728-4563-b1a4-148f162b051a-5.jpg?height=926&width=1755&top_left_y=806&top_left_x=185)
Fig. 3. Average Waiting Time (top row), $\mathrm{CO}_{2}$ Emissions (middle row), and Fuel Consumption (bottom row) for different vehicle types across RV rates (10 \% to 90\%) compared to HV-Signalized. As RV rate increases, waiting times generally decrease for all vehicle types, outperforming HV-Signalized starting from $40 \%$ RV penetration. $\mathrm{CO}_{2}$ emissions and fuel consumption show slight increases but remain below HV-Signalized levels for all RV scenarios. Larger vehicles like trucks and semi-trailers show more dramatic increases in emissions and fuel consumption as RV rates rise, due to their size and weight. In contrast, passenger cars and other smaller vehicles exhibit moderate increases in environmental impact while still benefiting from significant waiting time reductions, demonstrating a balanced improvement across all metrics.

pickups can be attributed to their ability to take advantage of the gaps created by RV coordination without contributing significantly to overall congestion. Their infrequent presence at intersections means they are more likely to encounter optimized traffic conditions created by the RVs. Similarly, semi-trailers' moderate improvement compared to trucks might be due to their higher frequency in traffic, leading to more vehicle interactions and potentially more complex maneuvering requirements. In contrast, more common vehicles like passenger cars and vans see moderate improvements, likely due to their frequent interactions with other vehicles.
2) $\mathrm{CO}_{2}$ Emissions and Fuel Consumption: We present the trends in CO2 emissions and fuel consumption across different vehicle types as RV rate increases in Fig. 3 (middle and bottom rows).

For $\mathrm{CO}_{2}$ emissions, we observe a general increasing trend for all vehicle types as RV rates rise. Passenger cars show a moderate increase, with emissions rising from 2,333 mg/s at 10\% RV rate to 2,917 mg/s at 90\% RV rate, a 25\% increase. Pickups exhibit a similar trend, experiencing a $24 \%$ rise, with emissions increasing from 2,261 mg/s to 2,813 mg/s. Larger vehicles demonstrate more substantial increases in $\mathrm{CO}_{2}$ emissions. Trucks, for example, see their emissions rise from 8,497 mg/s at 10\% RV rate to 12,946 mg/s at 90\% RV rate, leading to a 52\% increase. Semi-trailers show the most dramatic change, with emissions going from 7,554

TABLE IV
Percentage improvements in waiting times for vehicle types at different RV rates compared to HV-Signalized. Bold VALUES INDICATE THE HIGHEST IMPROVEMENT FOR EACH VEHICLE TYPE, ALL OCCURRING AT 90\% RV RATE. THIS TREND DEMONSTRATES RARITY ADVANTAGE FOR LESS COMMON VEHICLES AND THE BENEFIT of a more homogeneous environment for passenger cars. Trucks show the most significant improvement (87.03\%), followed by pickups (77.52\%). Passenger cars (both RV and NON-RV), DESPITE BEING THE MOST COMMON, STILL ACHIEVE SUBSTANTIAL IMPROVEMENTS (52.46\%) DUE TO THE REDUCED heterogeneity of the traffic environment at high RV rates.
| Vehicle Type | RV Penetration Rate |  |  |  |  |  |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- |
|  | 40\% | 50\% | 60\% | 70\% | 80\% | 90\% |
| Passenger Car | 16.49 | 29.40 | 45.00 | 44.89 | 46.98 | 52.46 |
| Pickup | 41.40 | 50.36 | 69.09 | 57.46 | 60.67 | 77.52 |
| Semi-trailer | 33.55 | 39.16 | 54.63 | 50.95 | 58.41 | 61.57 |
| Truck | 60.22 | 62.14 | 80.30 | 56.88 | 65.02 | 87.03 |
| Van | 24.58 | 41.78 | 53.58 | 51.43 | 54.82 | 61.51 |


mg/s to 12,165 mg/s, a significant 61\% increase. The overall trend shows that $\mathrm{CO}_{2}$ emissions rise more sharply for larger vehicles as RV rate increases.

Fuel consumption patterns closely mirror the $\mathrm{CO}_{2}$ emission trends. Semi-trailers show the most significant increase, with fuel consumption rising from about 3.2 ml/s at 10\% RV rate to 5.2 ml/s at 90\% RV rate, a 62.5\% increase. Trucks follow a similar pattern, with consumption increasing from 3.6 ml/s to 5.6 ml/s, a 55.5\% rise. Passenger cars, pickups, and vans exhibit lower overall fuel consumption but still show an increasing trend with higher RV rates. For instance, passenger car fuel consumption rises from 1.0 ml/s to 1.25 ml/s, a 25\% increase as RV rate goes from 10\% to 90\%. Overall, larger vehicles experience the greatest rise in fuel consumption at higher RV rates, while smaller vehicles see more moderate increases.

The rise in both $\mathrm{CO}_{2}$ emissions and fuel consumption for all vehicle types could be attributed to the shift from intermittent idling to more continuous motion. While vehicles spend less time stationary, they travel at higher speeds, potentially increasing overall fuel consumption and emissions. Due to their weight and lower fuel efficiency at higher speeds, larger vehicles like trucks and semi-trailers are more sensitive to this change, resulting in a net increases in emissions and fuel consumption. However, both $\mathrm{CO}_{2}$ emissions and fuel consumption remain significantly lower than HV-Signalized across all vehicle types and RV rates. This suggests that while there is a trade-off between reduced waiting times and increased emission/fuel consumption as RV rate rises, the net impact of RV-managed intersections remains more environment-friendly than signalized intersections.
3) Space Headway: As shown in Fig. 4, we observe a consistent reduction in space headways across all vehicle types as RV rate increases. The impact of RVs on space headways varies across vehicle types. Passenger cars, which dominate the traffic composition, show a marked decrease in

![](https://cdn.mathpix.com/cropped/88a1dfc4-7728-4563-b1a4-148f162b051a-6.jpg?height=417&width=842&top_left_y=178&top_left_x=1091)
Fig. 4. Space headways for different vehicle types at varying RV penetration rates. As RV rate increases, space headways decrease across all vehicle types, leading to better road space utilization. Passenger cars show the largest reduction. Trucks and semi-trailers see smaller reductions, with a plateau effect at higher RV rates.

space headways from 57.49 m at 10\% RV rate to 35.78 m at 90\% RV rate, a reduction of about 38\%. Larger vehicles such as semi-trailers, which typically require more space due to their size and slower acceleration, also exhibit reduced space headways, with space headways decreasing from 70.55 m to 53.21 m (25\% reduction) as RV rate increases from 10\% to 90\%. These results underscore the potential of RVs in facilitating streamlined traffic flows.

In case of less occurring vehicles (e.g., trucks and pickups) at higher RV rates, we observe a plateau effect, where headways stabilize or slightly increase. This could be attributed to the fact that low-frequency vehicles interact less frequently at intersections and face fewer congestion issues in highRV scenarios. Therefore, they do not experience the same pressure to reduce headways as passenger cars do. The changing vehicle type mix at higher RV rates may also contribute to this effect.

## V. CONCLUSION AND FUTURE WORK

This study investigates the impact of heterogeneous mixed traffic control using RVs in complex environments. Our results show that higher RV rates significantly reduce average waiting times for all vehicle types, with reductions of up to 86\% and 91\% compared to HVs at signalized and unsignalized intersections, respectively. Notably, less common vehicles like trucks benefit the most from RV coordination. While RVs lead to increased emissions and fuel consumption due to higher speeds, the overall efficiency gains surpass those of signalized intersections. Additionally, we observe consistent reductions in space headways across all vehicle types, with the largest decrease for passenger cars.

There exist several future directions. First, we would like to expand the testing of heterogeneous mixed traffic to largerscale networks by leveraging existing traffic simulation, reconstruction, and prediction techniques [40]-[47]. Second, we plan to enhance the capabilities of RVs by integrating advanced autonomous features in both 2D simulation [48]-[50] and 3D simulation [51], [52]. Finally, testing communication strategies among RVs under both short and long communication ranges through network optimization [53] could further improve the applicability of our approach.

## References

[1] D. Kong, L. Sun, J. Li, and Y. Xu, "Modeling cars and trucks in the heterogeneous traffic based on car-truck combination effect using cellular automata," Physica A: Statistical Mechanics and its Applications, vol. 562, p. 125329, 2021.
[2] M. Mohan and S. Chandra, "Capacity estimation of unsignalized intersections under heterogeneous traffic conditions," Canadian Journal of Civil Engineering, vol. 47, no. 6, pp. 651-662, 2020.
[3] -, "Investigating the influence of conflicting flow's composition on critical gap under heterogeneous traffic conditions," International journal of transportation science and technology, vol. 10, no. 4, pp. 393-401, 2021.
[4] Z. Sun, X. Yao, Z. Qin, P. Zhang, and Z. Yang, "Modeling carfollowing heterogeneities by considering leader-follower compositions and driving style differences," Transportation research record, vol. 2675, no. 11, pp. 851-864, 2021.
[5] INRIX, "INRIX 2019 global traffic scorecard," 2020, accessed: 2024-06-14. [Online]. Available: https://inrix.com/scorecard/
[6] B. Winck, "Get ready for blackouts from london to la, as the global energy crisis overwhelms grids and sends energy prices skyrocketing," https://www.businessinsider.com/ global-europe-energy-crisis-power-electricity-outages-blackouts-energySept. 2022.
[7] R. Ramirez, "Power outages are on the rise, led by texas, michigan and california. here's what's to blame," https://www.cnn.com/2022/ 09/14/us/power-outages-rising-extreme-weather-climate/index.html Sept. 2022.
[8] J. Rios-Torres and A. A. Malikopoulos, "A survey on the coordination of connected and automated vehicles at intersections and merging at highway on-ramps," IEEE Transactions on Intelligent Transportation Systems, vol. 18, no. 5, pp. 1066-1077, 2016.
[9] S. E. Li, Y. Zheng, K. Li, L.-Y. Wang, and H. Zhang, "Platoon control of connected vehicles from a networked control perspective: Literature review, component modeling, and controller synthesis," IEEE Transactions on Vehicular Technology, 2017.
[10] M. Villarreal, B. Poudel, J. Pan, and W. Li, "Mixed traffic control and coordination from pixels," in IEEE International Conference on Robotics and Automation (ICRA), 2024.
[11] W. Yue, C. Li, P. Duan, and F. R. Yu, "Revolution on wheels: A survey on the positive and negative impacts of connected and automated vehicles in era of mixed-autonomy," IEEE Internet of Things Journal, 2023.
[12] M. Villarreal, D. Wang, J. Pan, and W. Li, "Analyzing emissions and energy efficiency at unsignalized real-world intersections under mixed traffic control," in 2024 Forum for Innovative Sustainable Transportation Systems (FISTS). IEEE, 2024, pp. 1-7.
[13] X. Di and R. Shi, "A survey on autonomous vehicle control in the era of mixed-autonomy: From physics-based to ai-guided driving policy learning," Transportation research part C: emerging technologies, vol. 125, p. 103008, 2021.
[14] D. Wang, W. Li, L. Zhu, and J. Pan, "Learning to change: Choreographing mixed traffic through lateral control and hierarchical reinforcement learning," in arXiv preprint arXiv:2403.14879, 2024.
[15] M. Villarreal, B. Poudel, and W. Li, "Can chatgpt enable its? the case of mixed traffic control via reinforcement learning," in IEEE International Conference on Intelligent Transportation Systems (ITSC), 2023, pp. 3749-3755.
[16] E. Vinitsky, A. Kreidieh, L. Le Flem, N. Kheterpal, K. Jang, C. Wu, F. Wu, R. Liaw, E. Liang, and A. M. Bayen, "Benchmarks for reinforcement learning in mixed-autonomy traffic," in Conference on robot learning. PMLR, 2018, pp. 399-409.
[17] D. Wang, W. Li, L. Zhu, and J. Pan, "Learning to control and coordinate mixed traffic through robot vehicles at complex and unsignalized intersections," International Journal of Robotics Research (IJRR), 2024.
[18] R. S. Sutton, "Reinforcement learning: An introduction," A Bradford Book, 2018.
[19] Y. Han, M. Wang, and L. Leclercq, "Leveraging reinforcement learning for dynamic traffic control: A survey and challenges for field implementation," Communications in Transportation Research, vol. 3, p. 100104, 2023.
[20] D. Ngoduy, "Effect of the car-following combinations on the instability of heterogeneous traffic flow," Transportmetrica B: transport dynamics, vol. 3, no. 1, pp. 44-58, 2015.
[21] N. M. Hasain and M. A. Ahmed, "Safety evaluation of unsignalized intersection with heterogeneous traffic using post encroachment time and conflicting vehicle speed," European Transport/Trasporti Europei, vol. 88, pp. 1-14, 2022.
[22] N. Suriyarachchi, R. Chandra, A. Anantula, J. S. Baras, and D. Manocha, "Gameopt+: Improving fuel efficiency in unregulated heterogeneous traffic intersections via optimal multi-agent cooperative control," arXiv preprint arXiv:2405.16430, 2024.
[23] M. Liu, H. E. Tseng, D. Filev, A. Girard, and I. Kolmanovsky, "Game projection and robustness for game-theoretic autonomous driving," arXiv preprint arXiv:2311.18074, 2023.
[24] K. Dresner and P. Stone, "A multiagent approach to autonomous intersection management," Journal of artificial intelligence research, vol. 31, pp. 591-656, 2008.
[25] Q. Jin, G. Wu, K. Boriboonsomsin, and M. Barth, "Platoon-based multi-agent intersection management for connected vehicle," in 16th international ieee conference on intelligent transportation systems (itsc 2013). IEEE, 2013, pp. 1462-1467.
[26] X. Chen, M. Hu, B. Xu, Y. Bian, and H. Qin, "Improved reservationbased method with controllable gap strategy for vehicle coordination at non-signalized intersections," Physica A: Statistical Mechanics and its Applications, vol. 604, p. 127953, 2022.
T L Hirheli, M. Tajalli, L. Hajibabai, and A. Hajbabaie, "A consensusbased distributed trajectory control in a signal-free intersection," Transportation research part C: emerging technologies, vol. 100, pp. 161-176, 2019.
[28] A. A. Malikopoulos, C. G. Cassandras, and Y. J. Zhang, "A decentralized energy-optimal control framework for connected automated vehicles at signal-free intersections," Automatica, vol. 93, pp. 244-256, 2018.
[29] D. Wang, W. Li, and J. Pan, "Large-scale mixed traffic control using dynamic vehicle routing and privacy-preserving crowdsourcing," IEEE Internet of Things Journal (IoT-J), vol. 11, no. 2, pp. 1981-1989, 2024.
[30] B. Poudel, W. Li, and K. Heaslip, "Endurl: Enhancing safety, stability, and efficiency of mixed traffic under real-world perturbations via reinforcement learning," IEEE/RSJ International Conference on Intelligent Robots and Systems (IROS), 2024.
[31] B. Poudel, W. Li, and S. Li, "Carl: Congestion-aware reinforcement learning for imitation-based perturbations in mixed traffic control," International Conference on CYBER Technology in Automation, Control, and Intelligent Systems (CYBER), 2024.
[32] Z. Yan and C. Wu, "Reinforcement learning for mixed autonomy intersections," in 2021 IEEE International Intelligent Transportation Systems Conference (ITSC). IEEE, 2021, pp. 2089-2094.
[33] B. Peng, M. F. Keskin, B. Kulcsár, and H. Wymeersch, "Connected autonomous vehicles for improving mixed traffic efficiency in unsignalized intersections with deep reinforcement learning," Communications in Transportation Research, vol. 1, p. 100017, 2021.
[34] Y. Shi, Y. Liu, Y. Qi, and Q. Han, "A control method with reinforcement learning for urban un-signalized intersection in hybrid traffic environment," Sensors, vol. 22, no. 3, p. 779, 2022.
[35] D. Gloudemans, Y. Wang, J. Ji, G. Zachar, W. Barbour, E. Hall, M. Cebelak, L. Smith, and D. B. Work, "I-24 motion: An instrument for freeway traffic science," Transportation Research Part C: Emerging Technologies, vol. 155, p. 104311, 2023.
[36] SUMO, "Vehicle type parameter defaults," 2024, accessed: 2024-06-16. [Online]. Available: https://sumo.dlr.de/docs/Vehicle_Type_Parameter_Defaults.html
[37] -, "Emissions," 2024, accessed: 2024-09-05. [Online]. Available: https://sumo.dlr.de/docs/Models/Emissions.html
[38] M. Treiber and A. Kesting, "Traffic flow dynamics," Traffic Flow Dynamics: Data, Models and Simulation, Springer-Verlag Berlin Heidelberg, pp. 187-202, 2013.
[39] M. Hessel, J. Modayil, H. Van Hasselt, T. Schaul, G. Ostrovski, W. Dabney, D. Horgan, B. Piot, M. Azar, and D. Silver, "Rainbow: Combining improvements in deep reinforcement learning," in Proceedings of the AAAI conference on artificial intelligence, vol. 32, no. 1, 2018.
[40] D. Wilkie, J. Sewall, W. Li, and M. C. Lin, "Virtualized traffic at metropolitan scales," Frontiers in Robotics and AI, vol. 2, p. 11, 2015.
[41] W. Li, D. Wolinski, and M. C. Lin, "City-scale traffic animation using statistical learning and metamodel-based optimization," ACM Trans. Graph., vol. 36, no. 6, pp. 200:1-200:12, 2017.
[42] Q. Chao, H. Bi, W. Li, T. Mao, Z. Wang, M. C. Lin, and Z. Deng, "A survey on visual traffic simulation: Models, evaluations, and appli-

cations in autonomous driving," Computer Graphics Forum, vol. 39, no. 1, pp. 287-308, 2020.
[43] K. Guo, Z. Miao, W. Jing, W. Liu, W. Li, D. Hao, and J. Pan, "Lasil: Learner-aware supervised imitation learning for long-term microscopic traffic simulation," in IEEE/CVF Conference on Computer Vision and Pattern Recognition (CVPR), 2024, pp. 15386-15 395.
[44] W. Li, D. Nie, D. Wilkie, and M. C. Lin, "Citywide estimation of traffic dynamics via sparse GPS traces," IEEE Intelligent Transportation Systems Magazine, vol. 9, no. 3, pp. 100-113, 2017.
[45] W. Li, M. Jiang, Y. Chen, and M. C. Lin, "Estimating urban traffic states using iterative refinement and wardrop equilibria," IET Intelligent Transport Systems, vol. 12, no. 8, pp. 875-883, 2018.
[46] L. Lin, W. Li, and S. Peeta, "Efficient data collection and accurate travel time estimation in a connected vehicle environment via real-time compressive sensing," Journal of Big Data Analytics in Transportation, vol. 1, no. 2, pp. 95-107, 2019.
[47] L. Lin, W. Li, and L. Zhu, "Data-driven graph filter based graph convolutional neural network approach for network-level multi-step traffic prediction," Sustainability, vol. 14, no. 24, p. 16701, 2022.
[48] W. Li, D. Wolinski, and M. C. Lin, "ADAPS: Autonomous driving via principled simulations," in IEEE International Conference on Robotics and Automation (ICRA), 2019, pp. 7625-7631.
[49] Y. Shen, W. Li, and M. C. Lin, "Inverse reinforcement learning with hybrid-weight trust-region optimization and curriculum learning for autonomous maneuvering," in IEEE/RSJ International Conference on Intelligent Robots and Systems (IROS), 2022, pp. 7421-7428.
[50] L. Lin, W. Li, H. Bi, and L. Qin, "Vehicle trajectory prediction using LSTMs with spatial-temporal attention mechanisms," IEEE Intelligent Transportation Systems Magazine, vol. 14, no. 2, pp. 197-208, 2022.
[51] Y. Shen, L. Zheng, M. Shu, W. Li, T. Goldstein, and M. C. Lin, "Gradient-free adversarial training against image corruption for learning-based steering," in Advances in Neural Information Processing Systems (NeurIPS), 2021, pp. 26 250-26 263.
[52] M. Villarreal, B. Poudel, R. Wickman, Y. Shen, and W. Li, "Autojoin: Efficient adversarial training for robust maneuvering via denoising autoencoder and joint learning," in IEEE/RSJ International Conference on Intelligent Robots and Systems (IROS), 2024.
[53] R. Wickman, X. Zhang, and W. Li, "A generic graph sparsification framework using deep reinforcement learning," in IEEE International Conference on Data Mining (ICDM), 2022, pp. 1221-1226.

[^0]:    ${ }^{1}$ Iftekharul Islam and Weizi Li are with Min H. Kao Department of Electrical Engineering and Computer Science at University of Tennessee, Knoxville, TN, USA mislam73@vols.utk.edu, weizili@utk.edu
    ${ }^{2}$ Shuai Li and Kevin Heaslip are with Department of Civil and Environmental Engineering at University of Tennessee, Knoxville, TN, USA sli48@utk.edu, kheaslip@utk.edu

