# Adaptive Traffic Light Control With Deep Reinforcement Learning: An Evaluation of Traffic Flow and Energy Consumption 

Lucas Koch ${ }^{\text {® }}$, Tobias Brinkmann ${ }^{\text {® }}$, Marius Wegener ${ }^{\text {® }}$, Kevin Badalian ${ }^{\text {® }}$, and Jakob Andert ${ }^{\text {® }}$


#### Abstract

Cities of all sizes around the world are facing increasing levels of congestion, which leads to increasing travel time and emissions, and ultimately affects the quality of life. Relevant research suggests that adaptive traffic light control systems can improve the traffic flow, but their impact on energy-efficiency of vehicle propulsion systems is not well understood. In this study, we use Proximal Policy Optimization, a Deep Reinforcement Learning algorithm, to develop an optimized adaptive traffic light control systems that controls three traffic lights simultaneously. For this purpose, we have created a microscopic traffic simulation of the city of Aachen, Germany, calibrated on the basis of traffic measurements, where the actual traffic light schedule, a green-wave, fixed-time control scheme, serves as a reference. The traffic simulation is coupled with detailed, physics-based powertrain models of both conventional and electric vehicles, which are validated against chassis dynamometer measurements. By analyzing the complex interactions between traffic light control, the resulting vehicle trajectories and the powertrain components, we show that Reinforcement Learning-based adaptive control can significantly improve the traffic flow, with a 41\% increase in average velocity, without any drawbacks in $\mathbf{C O}_{\mathbf{2}}$ emission ( $-\mathbf{1} \boldsymbol{\%}$ ). Furthermore, we find that maximizing traffic flow and minimizing $\mathbf{C O}_{\mathbf{2}}$ emissions are not necessarily contradictory objectives, and identify an increased energy saving potential at low traffic densities. Thus, we prove that adaptive traffic light control can make traffic not only more time-efficient, but also more sustainable.


Index Terms-Adaptive traffic light control, reinforcement learning, powertrain modeling, microscopic traffic simulation.

## I. Introduction

URBANIZATION and individual motorization stress transportation systems in cities of any size worldwide. Congestions caused by the rising amount of urban traffic not only lead to a significantly higher travel time, but also result in additional energy consumption and increased pollutant and noise emissions [1], [2]. As an example, the TomTom Traffic

[^0]Index analyzes the actual traffic based on real-world navigation data and puts the average congestion level of 404 cities worldwide at around 23 \%. For the city of London, a total of 2.2 Mt of additional $\mathrm{CO}_{2}$ emissions induced purely by congestions is predicted [3].

To counteract these problems, the main trends in the vehicle sector are powertrain electrification and vehicle automation. The former can drastically reduce fossil fuel consumption and pollutant emissions [4] while the latter can have a positive impact on traffic flow [5]. Despite this progressive change in vehicular technology, however, the conventional, human controlled vehicle will remain predominant in the coming years [6]. Hence, this article's focus is on intelligent transportation systems, in particular traffic lights, as these can strongly influence urban traffic in terms of traffic flow and energy consumption without the need to introduce additional vehicle technology into the fleet.

To date, traffic light control and its ecological impact have become a wide and active research area with a large variety of different methods and traffic systems. For fixedtime traffic light control schemes, green-wave controllers, which aim to reduce stop-and-go maneuvers by shifting the green phases of consecutive traffic lights equal to the travel time in between are a common approach [7], [8]. By offline optimization of traffic light timings a positive impact on $\mathrm{CO}_{2}$ emissions of green-wave against non-cooperative, rulebased approaches has been proven for a homogeneous Internal Combustion Engine Vehicle (ICEV) fleet [9], [10] as well as heterogenous fleets, consisting of Electric Vehicles (EVs) and ICEVs [11]. However, there are still some inherent limitations of this control method. The green-wave can only be implemented for one primary flow direction at a time. Thus, it loses efficiency the more uniform the traffic volume is from different intersecting lanes, since at least one flow direction is inevitably slowed down. Also, it assumes that traffic flow is relatively steady and that all vehicles travel at a predetermined velocity. Therefore, due to its inability to adapt to the current traffic situation, traffic flow will decrease drastically if the actual traffic state deviates from the expected conditions [12]. Nevertheless, fixed-time schedules are still widely used today.

Adaptive traffic light control enables the instantaneous adjustment of both cycle order and duration to the present traffic situation [13]. Thereby, the aforementioned vulnerability of fixed-time control regarding fluctuating traffic
conditions and balanced traffic volumes can be overcome. Finding a timing strategy for adaptive, inner-city traffic lights can be considered an optimal control problem characterised by a high-dimensional state space, a stochastic, non-linear system behavior and multiple objectives. Various rule-based [14], [15] as well as optimal control based approaches [16], [17] are described in the literature. These studies deploy traffic light controllers in different traffic environments and compare them against fixed-time control, concluding improvements in travel time by 2-39 \%, strongly depending on the considered traffic scenario and boundary conditions. Recently, datadriven methods have gained popularity in the field of adaptive traffic light control. Among these, Reinforcement Learning (RL) has become the most widely used approach to date [18]. Its self-adaptive nature, the ability to derive complex control strategies in highly dimensional environments and the utilization of deep neural networks as universal function approximators to handle non-linear system behavior make RL a well-suited approach for this application. The majority of published studies uses model-free algorithms in both single- and multi-agent environments and confirms the advantages of adaptive traffic light control. Here, typical performance measures are average delay, travel time, waiting time and queue length [19]. However, the most recent review by Noaeen et. al. revealed that only 19 of the 127 analyzed publications on RL based traffic light control considered the environmental impact as a quality measure of the evolved control strategy [19]. The impact of adaptive traffic light control on the overall $\mathrm{CO}_{2}$ emissions is still ambiguous. In [20] and [21], a positive correlation between decreased travel time and lower fuel consumption is discovered. In contrast, a target conflict between these measures is observed in [22], while mixed results are obtained in [23] among different scenarios.

Despite the large number of studies on intelligent traffic control, the effects of adaptive traffic light control compared to fixed-time, green-wave control on traffic flow and especially on energy consumption, have not yet been fully explored. The only direct comparison found so far uses a simple rule-based adaptive controller, concluding an improvement in traffic flow, ignoring energy consumption and using a synthetic network [12]. In general, most research contributions do not take ecological aspects into account, but focus solely on traffic flow. One reason might be the lack of availability of adequate powertrain models to predict the energy consumption of heterogeneous vehicle fleets. The most commonly used open-source emission model, the PHEMlight ${ }^{1}$ integrated in the microscopic traffic simulator Simulation of Urban Mobility (SUMO), does not assess powertrain information and uses a limited number of vehicle classes. Thereby, the complex interactions between the control strategy of the adaptive traffic lights, the resulting vehicle trajectories and the effects on the powertrain of a diverse vehicle fleet consisting of both EVs and ICEVs are not taken into account in current studies. Othman et. al. specifically state that a lack of accurate, microscopic energy consumption models impedes a reliable evaluation of $\mathrm{CO}_{2}$ resulting from intelligent traffic control [24]. Further,

[^1] many studies conduct their analysis on synthetic scenarios which are not based on real-world street networks and without realistic traffic flow, or consider only one single, isolated controlled traffic light [19]. Especially the latter can lower the significance of the achieved results, since adjacent, urban traffic lights strongly influence each other and are therefore usually controlled cooperatively.

The aim of this article is to close these previously described gaps by investigating the potential of adaptive traffic lights against a real, fixed-time, green-wave traffic light schedule. In this way, the potential of automating signalized intersections by adding sensors and smart controllers to improve the traffic flow and reduce emissions of the existing vehicle fleet shall be assessed. By choosing a highly realistic traffic scenario calibrated to match the measured real-world behavior and considering multiple traffic lights against the actual greenwave, fixed-time schedule, a fair evaluation of the potential benefit of adaptive traffic lights can be realized. To overcome preexisting limitations in the modeling of vehicular energy consumption, the microscopic traffic simulation is coupled with detailed fuel and energy consumption models for ICEVs and EVs that are validated against chassis dynamometer measurements. RL has shown significant performance in the control of adaptive traffic lights, demonstrating its efficacy as a common methodology for this application. It is therefore used to develop the best possible control strategy for the comparison between fixed-time and adaptive traffic lights. Here, Proximal Policy Optimization (PPO), a model-free, onpolicy RL algorithm with a discrete, multiple action space is deployed. The reward function is explicitly designed for not only optimized traffic flow, but also a reduced environmental impact, which according to the latest review [19] has only been done in two publications [22], [25] so far, and the effect of varying its weighting factor on the overall performance is evaluated. To conclude, the main contributions of this paper are the following:

- a fine-grained comparison between fixed-time and adaptive traffic light control in a realistic traffic scenario to assess the trade-off between travel time and $\mathrm{CO}_{2}$ emission
- an accurate, physics-based powertrain model for ICEVs validated against vehicle measurements
- an in-depth analysis of the interactions between the traffic light control strategy, the vehicle's trajectories and the resulting effects on the powertrain

The manuscript is structured as follows: Sec. II describes the traffic scenario and introduces the detailed physical powertrain models. In Sec. III, the control problem for applying RL to adaptive traffic light control is formulated, before the results in form of a comparison between the fixed-time and adaptive traffic light control are presented and discussed in Sec. IV.

## II. Realistic Urban Traffic Simulation

The following chapter describes the traffic scenario chosen for the study. Its main features are a real street network in which the traffic density is calibrated on the basis of a traffic census and additional models to estimate the total
energy demand and $\mathrm{CO}_{2}$ emissions. As this study investigates the influence of the type of traffic light control on the individual vehicles' energy consumption, detailed trajectories are required. A microscopic traffic simulation is utilized to obtain such fine-grained vehicle specific data. Here, the well-established, open-source software SUMO serves as the simulation tool. We will stick to the SUMO-specific terminology with an edge summarizing all lanes of one driving direction between two junctions which constitute the connection of at least two edges.

## A. Traffic Light Scenario

The key advantage of green-wave optimized traffic light control is the coordination of multiple signalized intersections [12]. Therefore, when comparing fixed-time and adaptive traffic light control, the significance of the analysis of a single traffic light is limited due to the strong influence of the surrounding traffic lights. For a fair comparison, a sufficiently large area with several traffic lights must be considered. Hence, the considered traffic scenario consists of multiple traffic lights that are coordinated cooperatively via a green-wave and are as independent as possible from surrounding traffic lights. The original, fixed-time traffic light schedule features a cycle length of 90 s with 3 (junction 18) and 4 (junction 19 and 20) individual phases of varying duration depending on the time of day. A yellow phase of 3 s, the German standard duration for urban, signalized intersections, is present during the transition from green to red.

The traffic scenario used for this study, the north-western part of a ring road around the city of Aachen, Germany, is visualized in Fig. 1. The chosen street network represents a typical, innercity traffic scenario with successive signalized intersections. It is characterized by a high variance of traffic volume between the different edges, a different number of lanes per edge and both individual and shared lanes for left turns. The main traffic flow occurs between the top right (inflows F-H) and the bottom left edges (inflows A-C) of the scenario. This is the corridor that the green-wave is optimized for. The intersections with the adaptively controlled traffic lights are marked in red with their exact geometries shown in the zoomed section of Fig. 1. Accordingly, the assessment of the performance measures is conducted in the red area around the three controlled traffic lights. To generate a realistic flow of vehicles approaching this area, the adjacent intersections highlighted in blue are included in the simulation with their original traffic light schedules. The artificial vehicle inflows represented by the green arrows in Fig. 1 are placed around these. Each inflow exhibits a constant probability that a new vehicle enters the network at the regarding inflow at each timestep, resulting in average inflow rates according to the measured traffic flow in Aachen (cf. Tab. I). Measurements were conducted manually at each inflow for a duration of 20 min between 09:00am and 11:00am in four consecutive regular week days. In addition to the traffic density, the turning frequencies at each junctions were determined and defined accordingly in the simulation. Road slope is neglected in the street network and the speed limit is 50 kph. All vehicles are controlled by the Intelligent Driver Model (IDM).

TABLE I
Results of Traffic Measurement in Aachen for Calibration of the Simulated Inflows
| Inflow ID (Fig. 1) - | Street Name - | Inflow Rate Vehicles/hour |
| :--- | :--- | :--- |
| A | Maastrichter Straße | 90 |
| B | Junkerstraße | 387 |
| C | Königstraße | 132 |
| D | Wüllnerstraße | 36 |
| E | Pontstraße | 117 |
| F | Veltmanplatz | 40 |
| G | Ludwigsallee | 408 |
| H | Lousbergstraße | 5 |
| I | Rütscher Straße | 18 |
| J | Roermonder Straße | 375 |
| K | Turmstraße (Northern Direction) | 3 |
| L | Turmstraße (Southern Direction) | 285 |
| M | Kruppstraße | 12 |
| N | Intzestraße | 3 |
| O | Bunsenstraße | 3 |
| P | Süsterfeldstraße | 186 |
| Q | Republikplatz | 51 |


## B. Microscopic Consumption Modeling

The evaluation of the impact of traffic light control on the emissions requires an accurate depiction of each vehicle's energy consumption as a function of their individual trajectories. Since the vehicle dynamics are calculated internally in SUMO, a backwards modeling approach is utilized that infers the instantaneous energy consumption purely from the vehicle motion instead of propagating the energy to the wheels according to the physical energy flow.

For this study, mixed traffic consisting of EVs and ICEVs is assumed. As a rising market share for EVs is expected, detailed modeling of the EV powertrain is required. For the simulation of energy consumption, the MMPEVEM ${ }^{2}$ model from SUMO established in [27] is utilized. The 2.7 \% proportion of the total traffic includes also hybrid EVs under the assumption of pure electric operation in the city. The EV model used and the distribution among the car segments are consistent with the study in [27]. While an existing backward model is used for the simulation of the energy demand of EVs, a physics-based model for ICEVs is developed and implemented in Python by connecting to SUMO via its Python interface TraCI.

A conventional powertrain usually consists of an internal combustion engine with an alternator, a clutch, a transmission and a differential as shown in Fig. 2. Each of these components is modeled individually. The motion data received from SUMO includes each vehicle's instantaneous velocity $v$, acceleration $a$ and road slope $\alpha$. These are utilized to firstly determine torque $T_{W}$ and rotational speed $n_{W}$ at the wheels. The total force at the wheels $F_{W}$ comprises the resistance forces for rolling drag with the vehicles mass $m$, the gravitational constant $g$ and the rolling resistance coefficient $f_{r}$, for air drag with air density $\rho$ and drag coefficient $c_{w} A_{f}$, as well as for acceleration and slope resistance.

$$
F_{W}=m g f_{r} \cos \alpha+\frac{\rho}{2} c_{w} A_{f} v^{2}+m g \sin \alpha+m e_{i} a
$$

[^2]![](https://cdn.mathpix.com/cropped/b95daae7-4f9c-4bb0-a25d-72d7863d533c-04.jpg?height=739&width=1053&top_left_y=185&top_left_x=535)
Fig. 1. Overview of the considered traffic scenario within the city of Aachen [26].

![](https://cdn.mathpix.com/cropped/b95daae7-4f9c-4bb0-a25d-72d7863d533c-04.jpg?height=490&width=853&top_left_y=1070&top_left_x=180)
Fig. 2. ICEV powertrain topology.

Multiplication with the wheel radius $r_{W}$ yields the wheel torque $T_{W}$.

$$
T_{W}=F_{W} r_{W}
$$

The rotational wheel speed depends linearly on the vehicle velocity.

$$
n_{W}=\frac{v}{2 \pi r_{W}}
$$

The energy at the wheels is transferred via the differential and transmission. While the differential depicts a constant gear ratio $i_{D}$, the gear ratio of the transmission $i_{T}$ depends on the current gear determined by the shift characteristic as a function of engine speed and torque. The shift strategy chooses the lowest possible gear that does not exceed the minimum engine speed and provides the required engine torque under consideration of a hysteresis. For the torque conversion, a combined, constant efficiency $\eta_{T}$ is assumed for the two components. The clutch connects the engine to the rest of the powertrain. If the speed at the output side is higher than the minimum speed of the combustion engine, the clutch is considered loss free and the speed and torque before and behind the clutch coincide. At lower vehicle velocity, the combustion engine is operated at its minimal speed and the clutch dissipates the excess energy to heat, while at standstill the clutch is fully opened. The torque at the crankshaft is additionally increased by an engine speed dependent torque to derive the alternator power $P_{A}$. In summary, the total energy conversion with the clutch engaged is defined by Eq. (4) yielding the operation point of the engine consisting of its speed $n_{E}$ and torque $T_{E}$.

$$
\begin{aligned}
n_{E} & =n_{W} i_{D} i_{T} \\
T_{E} & =\frac{T_{W} \eta_{T}}{i_{D} i_{T}}+\frac{P_{A}}{2 \pi n_{E}}
\end{aligned}
$$

Both speed $n_{E}$ and torque $T_{E}$ of the combustion engine are restricted to the operating limit of the engine. The respective operating point is then used to determine the fuel flow from a measured Brake-specific Fuel Consumption (BSFC) map containing the consumed fuel in relation to the effective engine power. When $T_{E}$ becomes negative, e.g. in deceleration phases, the engine is operated in cut-off mode without burning fuel. Here, the mechanical brakes dissipate the surplus of brake energy that cannot be provided by the engine operated in cut-off. In addition, $51 \%^{3}$ of the ICEVs are equipped with a start-stop system that allows the engine to be shut down when the vehicle is in standstill.

Due to the generic model structure, any vehicle with the powertrain topology shown in Fig. 2 can be represented by the model. For an accurate depiction of the urban traffic, the six largest car segments were identified and included with the assumed fleet share in Tab. II. For each segment, a specific vehicle model was selected and calibrated based on publicly available data. For validation purposes, Tab. II contains the fuel consumption data from the type approval information and the predictions of the model. The comparison of those values

[^3]TABLE II
Validation Results
| Segment <br> - | Share | Vehicle <br> - | Fuel <br> - | Fuel Consumption |  |
| :--- | :--- | :--- | :--- | :--- | :--- |
|  |  |  |  | Rated | Simulated |
|  | \% |  |  | 1/100km | $1 / 100 \mathrm{~km}$ |
| A | 7.6 | Smart ForTwo | Gasoline | 4.9 | 4.9 |
| B | 19.2 | Hyundai i20 | Gasoline | 5.6 | 5.5 |
| C | 25.4 | Ford Focus | Gasoline | 5.6 | 5.7 |
| D | 17.9 | BMW 320i | Gasoline | 5.7 | 5.7 |
| J | 23.5 | Audi Q7 | Gasoline | 10.7 | 10.5 |
| Light Duty | 6.3 | VW Crafter | Diesel | 7.3 | 7.6 |


![](https://cdn.mathpix.com/cropped/b95daae7-4f9c-4bb0-a25d-72d7863d533c-05.jpg?height=498&width=844&top_left_y=662&top_left_x=183)
Fig. 3. ICEV model validation.

shows that each vehicles' fuel consumption over the respective homologation drive cycle is reproduced with relatively low deviations.

To prove the capability of the model to reproduce a transient driving cycle, a further validation step is conducted. Here, the fuel flow of a Smart ForTwo, the exemplary A segment vehicle, determined from a chassis dynamometer test in the Worldwide harmonized Light vehicles Test Cycle (WLTC) is compared to the instantaneous fuel flow predicted by the powertrain model (see Fig. 3). The course of the fuel flow demonstrates that the whole transient cycle is replicated with high accuracy. Deviations mainly occur during brief load peaks that can partially be attributed to the test drivers accelerator pedal actuation. The Root Mean Squared Error (RMSE) of the fuel flow rate in the total cycle is $0.132 \mathrm{~g} \mathrm{~s}^{-1}$.

## III. Methodology

As initially stated, RL exhibits „superior performance over conventional methods" [19] for optimized traffic light control. This makes it a promising approach for this study, which aims at a general evaluation of adaptive traffic light control and its impact on traffic at a microscopic level. Accordingly, the following chapter deals with the application of RL for the realization of an adaptive traffic light controller. To this end, the basic concepts and principles of RL are briefly introduced, followed by a high-level introduction of the employed RL algorithm. Finally, we present the problem formulation for optimized traffic light control, including the definition of states, actions, and rewards. For the implementation of the RL-algorithms we used the open-source framework Flow [28] which links the RL library RLlib [29] with SUMO.

## A. Reinforcement Learning Fundamentals

The principle of RL [30] is to teach an agent a policy $\pi$ that outputs an action $a$ from a set of possible actions $\mathcal{A}$ for each state $s$ from a set of possible states $\mathcal{S}$ within an environment. This policy is optimized during training such that the accumulated reward over a number of discrete time steps $t$ is maximized. Formally, the discounted sum of rewards $R_{t}$ is to be maximized over an infinite horizon starting from each state $s_{t}$ :

$$
R_{t}=\sum_{k=0}^{\infty} \gamma^{k} r_{t+k}
$$

Here, $\gamma \in[0,1]$ is the discount factor which weights the importance of present compared to future rewards. During training, the agent collects experiences through interaction with the environment, based on which the policy is updated. These experiences comprise the given state $s_{t}$, the performed action $a_{t}$, the obtained subsequent state $s_{t+1}$, determined by the stochastic transition model of the environment $P\left(s_{t+1} \mid s_{t}, a_{t}\right)$, and the reward $r_{t+1}$. This process is referred to as Markov Decision Process (MDP) [31].

## B. Algorithm

We utilize a policy gradient method called Proximal Policy Optimization (PPO), a model-free, on-policy deep RL algorithm [32]. Deep RL uses deep neural networks as function approximator. In the case of PPO, both value function and policy are represented by deep neural networks. This enables the algorithm to learn end-to-end policies based on high-dimensional input data while minimizing the manual feature engineering effort [33]. In contrast to model-based algorithms, model-free algorithms do not require an explicit representation of the transition model $P$ to derive an optimized policy $\pi$, but rather learns via trial-and-error interaction with the environment. On-policy learning refers to the use of data collected during so called episodes to update the policy. These episodes are performed by the agent based on the most recent policy. The resulting drawbacks of this approach in sample efficiency are compensated by the low computational costs of the traffic simulator SUMO [33]. Besides the high potential in terms of evolving close-to-optimal policies, PPO was selected for this study as it is easy implementable and has shown robustness regarding the choice of hyperparameters [32]. In a recent comparison, PPO performed best of all RL algorithms examined for adaptive traffic light control [34].

Relating to the original publication describing PPO [32], different implementations of the surrogate objective function are conceivable to avoid excessive policy updates and thus poor convergence properties: PPO penalty and PPO clip. At the former, policy updates are performed considering a penalty for the deviation between the updated policy $\pi_{\theta}$ and the old policy $\pi_{\theta, k}$ that increases linearly with the according KL divergence $\mathcal{D}_{K L}$ :

$$
\Theta_{k+1}=\arg \max _{\Theta} \mathcal{L}_{\Theta_{k}}(\Theta)-\beta_{k} \mathcal{D}_{K L}\left(\Theta \| \Theta_{k}\right)
$$

Here, $\mathcal{L}_{\Theta_{k}}(\Theta)$ is the expected advantage of the policy update. $\beta_{k}$ is decreased or increased for the next iteration depending

TABLE III
Definition of the State and Action Space
|  | Variable Dimension |  | Range | Unit |
| :--- | :--- | :--- | :--- | :--- |
| State | $\bar{v}$ | $\mathbb{R}^{143}$ | [0,50] | kph |
|  | $o_{\text {rel }}$ | $\mathbb{R}^{143}$ | [0,100] | \% |
|  | $t_{c, 1-3}$ | $\mathbb{R}^{3}$ | [0,15] | s |
|  | $p_{\text {cur }, 1}$ | $\mathbb{N}^{1}$ | [0,3] | - |
|  | $p_{\text {cur }, 2}$ | $\mathbb{N}^{1}$ | [0,3] | - |
|  | $p_{\text {cur }, 3}$ | $\mathbb{N}^{1}$ | [0,2] | - |
| Action | $p_{\text {des }, 1}$ | $\mathbb{N}^{1}$ | [0,3] | - |
|  | $p_{\text {des }, 2}$ | $\mathbb{N}^{1}$ | [0,3] | - |
|  | $p_{\text {des }, 3}$ | $\mathbb{N}^{1}$ | [0,2] | - |


on whether the KL divergence of the k'st update has exceeded or fallen below a certain target value $\delta$. Therefore, $\beta$ is not a constant over time, but can be used to expand or reduce the trust region in which meaningful policy updates are allowed. The clip variant of PPO implementation restricts the policy update range. Here, the expected advantage $\mathcal{L}_{\Theta_{k}}(\Theta)$ is clipped for values beyond $1+\epsilon$ or below $1-\epsilon$ where $\epsilon$ is the clipping parameter. This ensures that gradients $\frac{d \mathcal{L}_{\Theta_{k}}(\Theta)}{d \Theta}$ become 0 at those ranges to neglect advantages that are associated with too large policy updates. In this study, the surrogate objective that is optimized during training comprises both a clipping and a penalty term.

## C. Problem Formulation

The application of RL for traffic light control requires modeling of the problem as a sequential decision-making task in the form of an MDP. Hence, in the following, the sets for the state and action spaces ( $\mathcal{S}$ and $\mathcal{A}$ ) and the reward function $r_{t}$ are defined. The state space provides information about the traffic scenario to the agent, on the basis of which the agent's policy determines an action (cf. Tab. III). The area in front of each controlled traffic light (see Fig. 1, all lanes of edges 1-7 and 14-17), is covered by an ideal sensor to detect vehicles in a maximum distance of 120 m. Then, this area is divided into a grid, where each of the total 143 cells has a length of 20 m and covers the entire width of one lane. A cell $i$ contains information about its relative occupancy $o_{\text {rel, } i}$ and the average velocity $\bar{v}_{i}$. In addition to the lane-related information, the agent receives the elapsed time since the last signal change $t_{c}$ and the current phase $p_{c u r}$ of each RL-controlled intersection. Therefore, the value ranges for $p_{\text {cur }}$ deviate among the different intersections.

The agent's action consists of simultaneously selecting the traffic light phase $p_{\text {des }, i}$ for each of the three intersections $i$. In this way, not only the phase order, but indirectly also their duration can be adapted by the agent, considering a minimum phase time of 3 s to prevent inadmissibly frequent switches. The set of possible phases corresponds to the phases included in the reference controller and the transitions from red to green and vice versa are equal, too. In this way, the comparability of the RL-based controller with the fixed-time control strategy can be ensured and the agent can only choose safe phases.

The reward function formalizes the objective of the control problem and is therefore to be maximized over a trajectory of discrete timesteps $t$ (Eq. (5)) called an episode. Here, the episode length is 1500 (simulation time of 1500 s at a sample frequency of 1 Hz). In this study, we investigate the effects of various reward functions on two primary objectives: reducing $\mathrm{CO}_{2}$ emissions and minimizing travel time. The weighting of different elements in the reward function can be adjusted via their corresponding factor $f$. Only the area observed in the state space is used for calculating the reward, giving more direct feedback and clearer causality between current state, chosen actions and resulting rewards. The reward function at a given time $t$ is defined as:

$$
r_{t}=\underbrace{f_{v} \cdot \frac{1}{n} \sum_{j=1}^{n} v_{j, t}}_{\text {Velocity }}-\underbrace{f_{P_{\text {Loss }} \sum_{j=1}^{n} P_{\text {Loss }_{j, t}}}^{-\underbrace{f_{S w} \sum_{T L=1}^{3} b_{S w_{T L, t}}}_{\text {Phase switch }}}}_{\text {Power loss }}
$$

The elements and their reason of consideration are the following:

- Velocity: Increased velocity of traffic participants shall result in reduced travel times and is therefore rewarded. It is determined by calculating the average of the speeds $v_{j, t}$ of all $n$ vehicles present in the observed area.
- Power loss: Instead of using the $\mathrm{CO}_{2}$ emissions directly, we penalize the sum over all power losses $P_{\text {Loss }_{j, t}}$ of all $n$ vehicles within the observed area. This allows for easy comparison between EVs and ICEVs and additionally remains positive during regenerative braking. The latter is important because otherwise braking may appear beneficial despite the fact that it leads to increased $\mathrm{CO}_{2}$ emissions during the subsequent acceleration phase.
- Phase switch: Changing a traffic light phase is penalized to prevent the agent from unnecessary high switching frequencies that lead to unstable and thus inefficient behavior of the traffic system.

## D. Model Architecture

The neural network structure used in this study consists of a policy and a value function network, each composed of two fully-connected feed-forward layers with 256 tanh-activated nodes each that propagate the 292 min-max normalized state variables to the output layer. The policy network has 11 continuous output variables where each of them represents one specific phase of one of the three junctions. For the discrete phase decision, these 11 outputs are transformed into three probability distributions, one for each junction, using the softmax function [35]. From these probability distributions, a single, discrete phase is sampled at each intersection in every timestep. Both networks are trained using the ADAM optimizer [36].

## IV. Results

The following chapter analyzes the RL-based adaptive traffic light controller presented in the previous chapter. All results, except for the case study in the last subsection, are obtained with the best performing agent (56 \% power loss weighting, cf. Fig. 5) in the scenario shown in Fig. 1, which

![](https://cdn.mathpix.com/cropped/b95daae7-4f9c-4bb0-a25d-72d7863d533c-07.jpg?height=400&width=599&top_left_y=189&top_left_x=307)
Fig. 4. Training progress in the base scenario.

is referred to as the base scenario with the traffic inflows according to Tab. I and an EV ratio of 2.7 \%. After an evaluation of the agent's training progress and the overview of the results in the base scenario including a parameter study of the energy-related weighting in the reward function, a detailed analysis of its control performance in terms of travel speed and $\mathrm{CO}_{2}$ emissions and its impact on the powertrain is conducted in comparison to the fixed-time, green-wave traffic light controller. In a subsequent case study, the potential of adaptive traffic light control under varying traffic densities is quantified.

## A. Base Scenario

1) Training Results: Fig. 4 shows the progress of the best adaptive traffic light controller in the base scenario in terms of minimum, mean and maximum reward during training. Here, each training iteration consists of 20 episodes. At the beginning of the training, where the agent is mainly exploring and thus controlling randomly, the share of power loss outweighs the velocity share in the reward function, so that a negative episode reward is achieved. After continued training, this trend reverses so that the positive impact of increasing the average velocity dominates the penalty for power loss when the reward converges. At training iteration 39, equivalent to 325 h of traffic simulation, the agent reaches its peak performance. From there on, the reward plateaus and all three reward quantities remain stable.
2) Validation Results: The performance evaluation is carried out on the entire area around the controlled traffic lights, shown in red in Fig. 1. For better interpretability, instead of evaluating the travel time of each vehicle, which strongly fluctuates depending on the route, the average vehicle speed is assessed, which is inversely proportional to the travel time. The $\mathrm{CO}_{2}$ emissions are used for the evaluation of the environmental impact, as this allows ICEVs and EVs to be compared directly with each other. For ICEVs, the emitted $\mathrm{CO}_{2}$ emissions are calculated assuming stoichiometric combustion of the injected fuel mass flow $\dot{m}_{F}$, while for EVs, it is calculated based on the battery power $P_{\text {Bat }}$.

$$
\begin{aligned}
\dot{m}_{\mathrm{CO}_{2}, I C E V} & =f_{\mathrm{CO}_{2}, F} \dot{m}_{F} \\
\dot{m}_{\mathrm{CO}_{2}, E V} & =\frac{f_{\mathrm{CO}_{2}, E l}}{\eta_{C h g}} P_{B a t}
\end{aligned}
$$

$f_{C O_{2}, E l}$ represents the average emission factor for electrical grid energy, $366 \mathrm{~g} \mathrm{~kW}^{-1} \mathrm{~h}^{-1}$ in Germany ${ }^{4}$ in 2021, and an average charging efficiency $\eta_{C h g}$ of 90 \% is assumed. Further, for each vehicle regardless of the propulsion type, an additional correction term was added to the $\mathrm{CO}_{2}$ emission to account for the difference in kinetic energy between entering and leaving the assessed area. This correction corresponds to the amount of $\mathrm{CO}_{2}$ that is emitted during a constant acceleration at $1 \mathrm{~m} \mathrm{~s}^{-2}$ between the smaller and the greater of the two velocities. It is either added to or subtracted from the $\mathrm{CO}_{2}$ emission calculated in Eq. (8).

The randomization of traffic inflows, routing and distribution of EVs and vehicle segments as well as the stochastic nature of the PPO-based RL agent cause variances in the scenario. Therefore, each agent as well as the reference strategy is tested in 30 simulations initialized with different seeds and, just like the training episodes, have a duration of 1500 s. To achieve a balance between travel time and $\mathrm{CO}_{2}$ emissions, several training runs are conducted with different weighting between rewarding a high average velocity and penalizing power loss by varying $f_{P_{\text {Loss }}}$. To achieve a balance between travel time and $\mathrm{CO}_{2}$ emission, several training runs are conducted with varying $f_{P_{\text {Loss }}}$ and constant $f_{v}$ and $f_{S w}$. All validation runs are visualized in Fig. 5, where each point represents the performance, averaged over the 30 validation episodes, of one unique control strategy in terms of mean velocity and the total amount of $\mathrm{CO}_{2}$ emitted during a validation period of 1500 s. The grey point shows the result from the fixed-time traffic light control, while the RL-based adaptive controllers are highlighted in color depending on the reward factor $f_{P_{\text {Loss }}}$. The percentages for the power loss weighting stated in the legend correspond to the ratio of the terms for Power loss and Velocity in Eq. (7) during one run with the reference strategy. The cross-shaped error bars around the averaged results indicate the 98\% confidence intervals.

Generally, all adaptive traffic light controllers strongly outperformed the reference in terms of average travel velocity, while the $\mathrm{CO}_{2}$ emissions are on similar, yet slightly higher levels. However, the best agent (power loss weighting 56 \%, highlighted with the star symbol in Fig. 5) not only managed to improve the velocity by 41\%, but also achieved about $1 \%$ lower $\mathrm{CO}_{2}$ emissions. Further, a correlation between increasing velocity and lowered $\mathrm{CO}_{2}$ emissions can be observed for the adaptive traffic light controller. This trend contradicts the trade-off between travel time and energy consumption for a single vehicle passing consecutive traffic lights found for both EVs and ICEVs [37], [38], [39]. The results suggest that increasing the average speed of all road users leads to improved energy efficiency in adaptively controlled traffic lights scenarios. Despite the positive correlation of average velocity and $\mathrm{CO}_{2}$ emissions which should make the penalization of power loss redundant, it was found that it still positively affects the agent's performance. This is possibly due to the more easily learnable

[^4]![](https://cdn.mathpix.com/cropped/b95daae7-4f9c-4bb0-a25d-72d7863d533c-08.jpg?height=670&width=831&top_left_y=185&top_left_x=187)
Fig. 5. Results of the base scenario in terms of mean velocity and cumulated $\mathrm{CO}_{2}$ emission.

shape of the reward function. However, if the penalty for power loss becomes too high, the agent diverges into a local minimum where lanes are completely blocked and traffic collapses to achieve a low absolute power loss. Here, the highest weighting that still evolved a control strategy without blocking was 88 \%.
3) Comparison of Fixed-Time and Adaptive Traffic Light Control: Fig. 6 shows the distributions of average velocity and cumulated $\mathrm{CO}_{2}$ emission per vehicle and edge from both green-wave and adaptively controlled traffic lights. The edges are numbered in accordance to Fig. 1 and sorted by inflowing edges that arrive at a juction from outside of the scenario, outflowing edges that exit the scenario behind a junction, inner edges that connect two junctions within the scenario and the junctions themselves. For the average velocity, it can be observed that the adaptive traffic light controller has the strongest impact on the inflowing edges, where the average velocity is increased on each edge compared to the baseline strategy. Also the variance is lower on most inflowing edges indicating that the trajectories are more uniform and less dependent on the arrival time of the individual vehicle. Since the impact on the edges of the three other types is relatively low, the main improvements in travel time are obtained on the inflowing edges. Outflowing edges and junctions show the least dependency on the traffic light control mode, as vehicles are already close to their desired traveling speed when entering these sections, independent on their previous trajectory. The minor differences in the average velocity distributions between adaptive and fixed-time controller on the inner edges which exhibit the highest traffic density underline that the adaptive traffic light controller manages the increase in average velocity on the inflowing edges without compromising performance on the main road. The bottom diagram in Fig. 6 shows that the effect of adaptive traffic light control on the total $\mathrm{CO}_{2}$ emissions per edge is less pronounced than on the average velocity. A comparison with the upper diagram reveals that when the average velocity is greater when controlled adaptively, the $\mathrm{CO}_{2}$ emissions are usually lower and vice versa. Consequently, $\mathrm{CO}_{2}$ emission savings are again mainly obtained on the inflowing edges where both the average value as well as the size of the variance are mostly smaller.

For the evaluation of $\mathrm{CO}_{2}$ emissions, only ICEVs are considered in detail, as they are the responsible for 99.3 \% of the total emissions, while the 2.7 \% EVs contribute to 0.7 \% to the total $\mathrm{CO}_{2}$ emissions. Different opposing effects are responsible for the nearly balanced emissions despite the higher average speed when switching from fixed-time to adaptive traffic light control. This can be explained using the engine map shown in Fig. 7. For better comparability among the vehicles from the six segments with different engine specifications, the axes are normalized to the respective minimum and maximum engine speed and torque and the BSFC values shown in the background as an indicator of the engine efficiency are averaged. The heatmap shows the relative difference in the frequency of engine operating points of different vehicles within the scenario. Thus, operating points marked in green occur more frequently with adaptive traffic light control, while red areas mark the predominant engine operation with the green-wave control. The average operating points over all vehicles highlighted in gray and blue indicate that both engine speed and torque are significantly increased for the adaptive traffic light controller.

With an increase in average absolute acceleration of 45 \%, the adaptively controlled traffic is much more dynamic. Instead of long, consecutive traffic light phases with constant speed and pure standstill as present under green-wave control, many vehicles encounter a short deceleration and acceleration in front of each traffic light. This is reflected by a strong decrease in the average phase duration from 18.3 s for the fixed-time to 5.3 s for the adaptive traffic light controller. For a single vehicle, the fastest way of passing an intersection would be to completely avoid any speed reduction and travel at constant velocity, but this is not possible for all vehicles at a junction with competing routes. Therefore, a decelerationacceleration phase represents the best compromise to achieve a smooth and balanced traffic flow between vehicles arriving from crossing edges. This driving style results in a higher torque demand at the engine that can be seen in the large green area starting from a normalized torque value of 0.5 in Fig. 7. It also leads to a drastic reduction of standstill time by 77\% and consequently in a much lower proportion of idling since the deceleration usually does not extend to a complete stop. The higher vehicle velocity causes a higher average engine speed, but also indirectly leads to a load increase due to the exponentially rising aerodynamic drag. The increased proportion of driving at constant permitted velocity is evident from the large green area at normalized engine speed around 0.2 and low load in Fig. 7.

Overall, the changed vehicle trajectories resulting from the adaptive traffic light control lead to a shift of the average engine operating points towards higher speed and load. On the one hand, the higher engine power demand causes a 46 \% rise in average instantaneous fuel mass flow. On the other hand, the shifted engine operating point leads to an improved engine efficiency as the engine is operated more frequently in low BSFC areas. The average BSFC drops from 472 to

![](https://cdn.mathpix.com/cropped/b95daae7-4f9c-4bb0-a25d-72d7863d533c-09.jpg?height=561&width=1220&top_left_y=193&top_left_x=445)
Fig. 6. Comparison of mean velocity and cumulated $\mathrm{CO}_{2}$ emission per vehicle and edge achieved with fixed-time and adaptive traffic light control.

![](https://cdn.mathpix.com/cropped/b95daae7-4f9c-4bb0-a25d-72d7863d533c-09.jpg?height=552&width=821&top_left_y=889&top_left_x=193)
Fig. 7. Difference in engine operating points between fixed-time and adaptive traffic light control.

TABLE IV
Case Study Results
| Traffic Density \% | Fixed-Time Control |  | Adaptive Control |  |  |  |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- |
|  | Av. Vel. | Tot. $\mathrm{CO}_{2}$ |  | Av. Vel. | Tot. $\mathrm{CO}_{2}$ |  |
|  | kph | kg | kph | \% | kg | \% |
| 5 | 22.6 | 4.09 | 40.74 | 180.3 | 3.33 | 81.42 |
| 25 | 22.03 | 20.05 | 35.35 | 160.5 | 19.04 | 94.96 |
| 50 | 21.2 | 42.17 | 33.05 | 155.9 | 38.01 | 90.14 |
| 75 | 20.58 | 62.54 | 30.11 | 146.3 | 59.4 | 94.98 |
| 100 | 19.85 | 85.06 | 27.87 | 140.4 | 84.21 | 99 |
| 125 | 18.78 | 106.7 | 24.88 | 132.5 | 112 | 105 |
| 150 | 17.55 | 131.6 | 19.32 | 110.1 | 128 | 97.3 |
| 175 | 14.23 | 164.1 | 16.46 | 115.7 | 159.2 | 97.01 |


$410 \mathrm{~g} \mathrm{~kW}^{-1} \mathrm{~h}^{-1}$, which corresponds to an engine efficiency increase of 15\%. Further, the 31\% reduction of total travel time automatically reduces the time that $\mathrm{CO}_{2}$ is emitted and thereby has a direct, positive impact on the emission result. These opposing effects eventually cancel each other out, so that despite the large increase in average velocity, the total $\mathrm{CO}_{2}$ emission remains nearly constant.

## B. Case Study - Traffic Density Variation

Adaptive traffic light control is known to become more effective in terms of traffic flow improvement the lower the

![](https://cdn.mathpix.com/cropped/b95daae7-4f9c-4bb0-a25d-72d7863d533c-09.jpg?height=662&width=846&top_left_y=894&top_left_x=1094)
Fig. 8. Comparison of fixed-time and adaptive traffic light control for varying traffic densities.

traffic volume is [21] and [16]. The impact of the traffic density on the energy consumption, however, is still undetermined. Therefore, a case study with varying traffic densities is carried out by using the measured traffic flow rates from Tab. I with different scaling factors. A separate agent with individual weighting of the power loss is trained for each traffic density in order to exploit the maximum available potential for each scenario. Fig. 8 visualizes the case study results from Tab. IV obtained with adaptive and fixed-time, green-wave traffic light control. Each symbol represents one simulated traffic density. The results with a traffic density of 100 \% correspond to the best agent (56 \% power loss weighting) from the base scenario.

Since fixed-time, green-wave traffic control systems are designed for a specific traffic density, they usually do not perform well in varying traffic conditions [12]. Therefore, the average velocity and thus the traffic flow remain almost constant when traffic density decreases, as the green phases are getting unnecessarily long for lower amounts of traffic resulting in long waiting times. At higher traffic density, however, the performance remains relatively stable in comparison to the adaptive traffic light controllers. Since the
driving style that is relatively independent of the traffic volume remains similar, the total $\mathrm{CO}_{2}$ emissions of a green-wave system are almost exactly proportional to the traffic density. In contrast, the adaptive traffic light control system shows a significant potential to improve traffic flow in low traffic density conditions. As traffic density decreases, the shortened phase times allow more vehicles to cross the intersections without blocking vehicles on crossing lanes, resulting in reduced delays and improved traffic flow. For the lowest traffic density of 5\%, vehicles need to brake almost exclusively in front of turns so that the average velocity (40.74 kph) is close to the speed limit (50 kph). This way of control does not only lead to the highest improvements in average velocity (180.3 \%), but also yields the highest $\mathrm{CO}_{2}$ emission savings of $19 \%$ due to the almost complete absence of braking maneuvers caused by a red traffic light. With rising traffic density, however, the potential for improvement is reduced as the positive impact of the adaptive phasing decreases when a large number of vehicles arrives simultaneously at the intersection from several sides. Apart from the agent trained at 125\%, all adaptive traffic light controllers outperformed the fixed-time controller both in terms of average velocity and $\mathrm{CO}_{2}$ emission.

## V. Conclusion and Outlook

In this simulation study, an RL-based adaptive traffic light controller is developed to assess the impact on traffic flow and $\mathrm{CO}_{2}$ emissions using realistic, physics-based fuel consumption models. By rewarding average velocity and penalizing power losses as well as switching the traffic light phase, the PPO-based agent with discrete action space successfully learns a control strategy that outperforms the fixed-time schedule by $41 \%$ in terms of average velocity without any drawbacks in $\mathrm{CO}_{2}$ emissions. The resulting vehicle trajectories are more dynamic, but the integrated powertrain model revealed that the associated, higher power demand is compensated by an increased engine efficiency and shorter travel times. Further, a significant traffic flow improvement and energy saving potential is discovered in low traffic density conditions.

The results of this study demonstrate the potential of adaptive traffic light control to significantly improve traffic efficiency by equipping signalized intersections with relatively simple sensors. However, before this approach can be implemented in real-world scenarios, several factors need to be considered. One important aspect is the inclusion of other traffic participants in the simulation and their appropriate weighting inside the reward function. While so far only passenger cars are considered, it is essential that all relevant traffic participants are accounted for in a fair and equal manner. Especially for pedestrians and cyclists, who have a low velocity and no emissions, there is a risk that they will be neglected with the current reward function structure, but also public transport such as busses or trams might be prone to disadvantage due to their low emission in relation to the number of passengers transported. A potential solution that has recently been suggested could be to reward passenger movement [40]. Further, the potential impact of the driver behavior on the results of the optimized controller is to be investigated since the simulated driver behavior may differ from that of real-world drivers. Finally, it would be interesting to quantify the impact of the increasing EVs penetration rate on the agent's control strategy. This could result in new use cases, such as the recognition and prioritization of EVs at signalized intersections, which could turn adaptive traffic light control into another door opener for vehicle electrification.

## Acknowledgment

The simulations were performed with computing resources granted by RWTH Aachen University under project rwth0477. The authors would like to kindly thank the City of Aachen for providing the traffic light schedules used for their research.

## References

[1] M. Treiber, A. Kesting, and C. Thiemann, "How much does traffic congestion increase fuel consumption and emissions? Applying a fuel consumption model to the NGSIM trajectory data," in Proc. 87th Annu. Meeting Transp. Res. Board, vol. 71. Washington, DC, USA, 2008, pp. 1-18.
[2] M. Barth and K. Boriboonsomsin, "Real-world carbon dioxide impacts of traffic congestion," Transp. Res. Rec., vol. 2058, no. 1, pp. 163-171, Jan. 2008.
[3] Tomtom Traffic Index. Accessed: Oct. 31, 2022. [Online]. Available: https://www.tomtom.com/traffic-index/
[4] P. Jochem, S. Babrowski, and W. Fichtner, "Assessing $\mathrm{CO}_{2}$ emissions of electric vehicles in Germany in 2030," Transp. Res. A, Policy Pract., vol. 78, pp. 68-83, Aug. 2015.
[5] A. Vahidi and A. Sciarretta, "Energy saving potentials of connected and automated vehicles," Transp. Res. C, Emerg. Technol., vol. 95, pp. 822-843, Oct. 2018.
[6] International Energy Agency. (2022). Global EV Outlook 2022. [Online]. Available: https://iea.blob.core.windows.net/assets/e0d2081d-487d-4818-8c59-69b638969f9e/GlobalElectricVehicleOutlook2022.pdf
[7] T. Nagatani, "Vehicular traffic through a sequence of green-wave lights," Phys. A, Stat. Mech. Appl., vol. 380, pp. 503-511, Jul. 2007.
[8] Y. Zheng, R. Guo, D. Ma, Z. Zhao, and X. Li, "A novel approach to coordinating green wave system with adaptation evolutionary strategy," IEEE Access, vol. 8, pp. 214115-214127, 2020.
[9] E. Bloder and G. Jäger, "Is the Green Wave really green? The risks of rebound effects when implementing 'green' policies," Sustainability, vol. 13, no. 10, p. 5411, May 2021.
[10] X. Wu, S. Deng, X. Du, and J. Ma, "Green-Wave traffic theory optimization and analysis," World J. Eng. Technol., vol. 2, no. 3, pp. 14-19, 2014.
[11] H.-X. Zhao, R.-C. He, and N. Yin, "Modeling of vehicle $\mathrm{CO}_{2}$ emissions and signal timing analysis at a signalized intersection considering fuel vehicles and electric vehicles," Eur. Transp. Res. Rev., vol. 13, no. 1, p. 5, Dec. 2021.
[12] C. Gershenson and D. A. Rosenblueth, "Adaptive self-organization vs static optimization: A qualitative comparison in traffic light coordination," Kybernetes, vol. 41, nos. 3-4, pp. 386-403, Apr. 2012.
[13] R. M. Savithramma and R. Sumathi, "Road traffic signal control and management system: A survey," in Proc. 3rd Int. Conf. Intell. Sustain. Syst. (ICISS), Dec. 2020, pp. 104-110.
[14] T. Thunig, N. Kühnel, and K. Nagel, "Adaptive traffic signal control for real-world scenarios in agent-based transport simulations," Transp. Res. Proc., vol. 37, pp. 481-488, Jan. 2019.
[15] D. R. Aleko and S. Djahel, "An efficient adaptive traffic light control system for urban road traffic congestion reduction in smart cities," Information, vol. 11, no. 2, p. 119, Feb. 2020.
[16] S. Chen and D. J. Sun, "An improved adaptive signal control method for isolated signalized intersection based on dynamic programming," IEEE Intell. Transp. Syst. Mag., vol. 8, no. 4, pp. 4-14, Winter 2016.
[17] A. Jamshidnejad, I. Papamichail, M. Papageorgiou, and B. De Schutter, "Sustainable model-predictive control in urban traffic networks: Efficient solution based on general smoothening methods," IEEE Trans. Control Syst. Technol., vol. 26, no. 3, pp. 813-827, May 2018.
[18] D. F. Borges, E. M. Moreira, A. D. de Souza, and J. P. R. Leite, "Traffic light control and machine learning: A systematic mapping review," in Proc. 18th Int. Conf. Inf. Technol.-New Generat. (ITNG). Cham, Switzerland: Springer, 2021, pp. 11-17.

[19] M. Noaeen et al., "Reinforcement learning in urban network traffic signal control: A systematic literature review," Expert Syst. Appl., vol. 199, Aug. 2022, Art. no. 116830.
[20] D. Zhong, P. Sun, and A. Boukerche, "Empirical study and analysis of the impact of traffic flow control at road intersections on vehicle energy consumption," in Proc. 18th ACM Symp. Mobility Manage. Wireless Access, Nov. 2020, pp. 21-28.
[21] M. A. S. Kamal, T. Hayakawa, and J.-I. Imura, "Development and evaluation of an adaptive traffic signal control scheme under a mixedautomated traffic scenario," IEEE Trans. Intell. Transp. Syst., vol. 21, no. 2, pp. 590-602, Feb. 2020.
[22] S. M. A. B. Al Islam, H. M. A. Aziz, H. Wang, and S. E. Young, "Minimizing energy consumption from connected signalized intersections by reinforcement learning," in Proc. 21st Int. Conf. Intell. Transp. Syst. (ITSC), Nov. 2018, pp. 1870-1875.
[23] M. Aslani, M. S. Mesgari, and M. Wiering, "Adaptive traffic signal control with actor-critic methods in a real-world traffic network with different traffic disruption events," Transp. Res. C, Emerg. Technol., vol. 85, pp. 732-752, Dec. 2017.
[24] B. Othman, G. De Nunzio, D. Di Domenico, and C. Canudas-de-Wit, "Ecological traffic management: A review of the modeling and control strategies for improving environmental sustainability of road transportation," Annu. Rev. Control, vol. 48, pp. 292-311, Sep. 2019.
[25] J. Jin and X. Ma, "A multi-objective multi-agent framework for traffic light control," in Proc. 11th Asian Control Conf. (ASCC), Dec. 2017, pp. 1199-1204.
[26] OpenStreetMap Contributors. (2022). OpenStreetMap. [Online]. Available: https://www.openstreetmap.org
[27] L. Koch et al., "Accurate physics-based modeling of electric vehicle energy consumption in the SUMO traffic microsimulator," in Proc. IEEE Int. Intell. Transp. Syst. Conf. (ITSC), Sep. 2021, pp. 1650-1657.
[28] N. Kheterpal et al., "Flow: Open source reinforcement learning for traffic control," in Proc. 32nd Conf. Neural Inf. Process. Syst. (NIPS), 2018, pp. 1-4.
[29] E. Liang et al., "Ray RLlib: A composable and scalable reinforcement learning library," in Proc. 31st Conf. Neural Inf. Process. Syst. (NIPS), 2017, pp. 1-18.
[30] R. S. Sutton and A. G. Barto, Reinforcement Learning: An Introduction. Cambridge, MA, USA: MIT Press, 2018.
[31] R. A. Howard, Dynamic Programming and Markov Processes. Cambridge, MA, USA: MIT Press, 1960.
[32] J. Schulman, F. Wolski, P. Dhariwal, A. Radford, and O. Klimov, "Proximal policy optimization algorithms," 2017, arXiv:1707.06347.
[33] S. Gu, T. Lillicrap, Z. Ghahramani, R. E. Turner, and S. Levine, "Q-Prop: Sample-efficient policy gradient with an off-policy critic," 2016, arXiv:1611.02247.
[34] L. Huang and X. Qu, "Improving traffic signal control operations using proximal policy optimization," IET Intell. Transp. Syst., vol. 17, no. 3, pp. 592-605, Mar. 2023.
[35] J. Bridle, "Training stochastic model recognition algorithms as networks can lead to maximum mutual information estimation of parameters," in Proc. Adv. Neural Inf. Process. Syst., vol. 2, 1989, pp. 211-217.
[36] D. P. Kingma and J. Ba, "Adam: A method for stochastic optimization," 2014, arXiv:1412.6980.
[37] L. Simchon and R. Rabinovici, "Real-time implementation of green light optimal speed advisory for electric vehicles," Vehicles, vol. 2, no. 1, pp. 35-54, Jan. 2020.
[38] M. Wegener, L. Koch, M. Eisenbarth, and J. Andert, "Automated ecodriving in urban scenarios using deep reinforcement learning," Transp. Res. C, Emerg. Technol., vol. 126, May 2021, Art. no. 102967.
[39] G. Oh and H. Peng, "Eco-driving at signalized intersections: What is possible in the real-world?" in Proc. 21st Int. Conf. Intell. Transp. Syst. (ITSC), Nov. 2018, pp. 3674-3679.
[40] D. M. Vlachogiannis, H. Wei, S. Moura, and J. Macfarlane, "HumanLight: Incentivizing ridesharing via human-centric deep reinforcement learning in traffic signal control," 2023, arXiv:2304.03697.

![](https://cdn.mathpix.com/cropped/b95daae7-4f9c-4bb0-a25d-72d7863d533c-11.jpg?height=320&width=256&top_left_y=208&top_left_x=1081)

Lucas Koch received the M.Sc. degree in automotive engineering from RWTH Aachen University, Germany, in 2019. Since 2020, he has been a Research Associate (Ph.D.) with the Teaching and Research Area Mechatronics in Mobile Propulsion, RWTH Aachen University. His current research interest focuses on the utilization of reinforcement learning methods to derive sustainable control functions for various applications within the field of automotive engineering.
![](https://cdn.mathpix.com/cropped/b95daae7-4f9c-4bb0-a25d-72d7863d533c-11.jpg?height=320&width=254&top_left_y=645&top_left_x=1081)

Tobias Brinkmann received the M.Sc. degree in automotive engineering from RWTH Aachen University, Germany, in 2020. Since 2021, he has been a Research Associate (Ph.D.) with the Teaching and Research Area Mechatronics in Mobile Propulsion, RWTH Aachen University. His current research interest focuses on the application of machine learning methods within the field of automotive engineering and unsupervised methods for anomaly detection in powertrain systems.
![](https://cdn.mathpix.com/cropped/b95daae7-4f9c-4bb0-a25d-72d7863d533c-11.jpg?height=316&width=251&top_left_y=1085&top_left_x=1083)

Marius Wegener received the M.Sc. and Dr.-Ing. degrees from RWTH Aachen University, Germany, in 2017 and 2022, respectively. His dissertation focused on automated eco-driving in urban scenarios using reinforcement learning. Since 2021, he has been a Team Leader of function development for e-mobility systems with FEV Europe GmbH.
![](https://cdn.mathpix.com/cropped/b95daae7-4f9c-4bb0-a25d-72d7863d533c-11.jpg?height=318&width=251&top_left_y=1500&top_left_x=1083)

Kevin Badalian received the B.Sc. degree in computer science from RWTH Aachen University, Germany, in 2020. In 2020, he started working as a Programmer with the Teaching and Research Area Mechatronics in Mobile Propulsion, RWTH Aachen University, where he focuses on simulations and the application of reinforcement learning in automotive engineering.
![](https://cdn.mathpix.com/cropped/b95daae7-4f9c-4bb0-a25d-72d7863d533c-11.jpg?height=318&width=254&top_left_y=1912&top_left_x=1081)

Jakob Andert received the Dipl.-Ing. and Dr.-Ing. degrees from RWTH Aachen University, Germany, in 2007 and 2012, respectively. His dissertation focused on a real time cycle-to-cycle control of homogeneous charge compression ignition engines. Since 2014, he has been a Junior Professor of mechatronic systems for combustion engines with RWTH Aachen University. In 2021, he was appointed as a Full Professor of mechatronics in mobile propulsion. His teaching and research area's portfolio ranges from electrified vehicle drives and predictive powertrain control, to the application of artificial intelligence methods, and data science and systems engineering in powertrain development.


[^0]:    Manuscript received 9 February 2023; revised 4 May 2023 and 5 July 2023; accepted 4 August 2023. Date of publication 30 August 2023; date of current version 29 November 2023. This work was supported by the German Research Foundation and the German Council of Science and Humanities for work partially performed at the Center for Mobile Propulsion. The Associate Editor for this article was H. Wu. (Corresponding author: Jakob Andert.)
    Lucas Koch, Tobias Brinkmann, Kevin Badalian, and Jakob Andert are with the Teaching and Research Area Mechatronics in Mobile Propulsion, RWTH Aachen University, 52074 Aachen, Germany (e-mail: andert@ mmp.rwth-aachen.de).
    Marius Wegener is with FEV Europe GmbH, 52080 Aachen, Germany. Digital Object Identifier 10.1109/TITS.2023.3305548

[^1]:    ${ }^{1}$ https://www.itna.tugraz.at/assets/files/areas/em/PHEMlight_en.pdf

[^2]:    ${ }^{2}$ https://sumo.dlr.de/docs/Models/MMPEVEM.html

[^3]:    ${ }^{3}$ Number obtained from https://www.exidegroup.com/eu/sites/default/files/ 2020-06/Deta_LV_DE_062020_web.pdf

[^4]:    ${ }^{4}$ https://www.umweltbundesamt.de/sites/default/files/medien/5750/ publikationen/2021-05-26_cc-45-2021_strommix_2021.pdf

