# Reinforcement Learning for Adaptive Traffic Signal Control: Turn-Based and Time-Based Approaches to Reduce Congestion 

Muhammad Tahir Rafique<br>Department of Robotics \& Intelligent Machines Engineering National University of Sciences \& Technology Islamabad, Pakistan mragique.rime17smme@ student.nust.edu.pk

Ahmed Mustafa<br>Department of Robotics \& Intelligent Machines Engineering National University of Sciences \& Technology Islamabad, Pakistan amustafa.rime20smme@ student.nust.edu.pk

Hasan Sajid<br>Department of Robotics \& Intelligent Machines Engineering National University of Sciences \& Technology Islamabad, Pakistan hasan.sajid@smme.nust.edu.pk


#### Abstract

The growing demand for road use in urban areas has led to significant traffic congestion, posing challenges that are costly to mitigate through infrastructure expansion alone. As an alternative, optimizing existing traffic management systems, particularly through adaptive traffic signal control, offers a promising solution. This paper explores the use of Reinforcement Learning (RL) to enhance traffic signal operations at intersections, aiming to reduce congestion without extensive sensor networks. We introduce two RL-based algorithms: a turn-based agent, which dynamically prioritizes traffic signals based on realtime queue lengths, and a time-based agent, which adjusts signal phase durations according to traffic conditions while following a fixed phase cycle. By representing the state as a scalar queue length, our approach simplifies the learning process and lowers deployment costs. The algorithms were tested in four distinct traffic scenarios using seven evaluation metrics to comprehensively assess performance. Simulation results demonstrate that both RL algorithms significantly outperform conventional traffic signal control systems, highlighting their potential to improve urban traffic flow efficiently.


Index Terms-Traffic Signal Control, Reinforcement Learning, Deep Q-Learning, Urban Traffic Management

## I. Introduction

The rapid urbanization and population growth in cities worldwide have significantly increased the number of vehicles on roads, resulting in severe traffic congestion. This congestion not only aggravates fuel consumption and $\mathrm{CO}_{2}$ emissions but also leads to substantial time loss for commuters, thereby impacting economic productivity and quality of life. Expanding road infrastructure to accommodate the growing traffic demand is often not a feasible solution due to the considerable financial burden it imposes on national economies. Consequently, there is a pressing need for more cost-effective strategies to manage traffic flow, particularly at intersections where congestion is most acute.

Traditional traffic signal control systems typically operate on fixed-time rotations for each direction at an intersection, without accounting for real-time traffic conditions. Such fixedtiming approaches can lead to significant inefficiencies. For example, signals may remain green for directions with little to no traffic, while vehicles on busier routes experience unnecessary delays. During peak hours or special events, like sporting events or school dismissals, these systems often become overwhelmed, resulting in severe congestion. In some cases, traffic police officers manually adjust signal timings based on realtime observations; however, these adjustments are inherently limited by their localized perspective and inability to optimize traffic flow on a broader scale.

In developing countries, where road infrastructure is rapidly evolving and traffic patterns are constantly changing, there is an urgent need for adaptive traffic management systems that can dynamically adjust to fluctuating traffic conditions. Recent advancements in machine learning, particularly in Reinforcement Learning (RL), offer promising solutions for developing such adaptive control systems. RL has been successfully applied in various domains, including games [1], robotics [2], healthcare [3], finance [4], and traffic signal control [5]. Unlike traditional traffic signal systems, RL-based approaches do not require a perfect model of the environment. Instead, they learn optimal strategies through interaction with the environment, leveraging a trial-and-error approach to maximize long-term rewards.

Despite the potential of RL for traffic signal control, its realworld application has been limited, primarily due to the high costs associated with deploying state-detection sensors [6] [7]. In many developing countries, these costs are prohibitive, and alternative methods are needed. One viable solution is to utilize existing camera-based surveillance systems, which are commonly installed at intersections for security purposes. These systems can be integrated with object detection algorithms to count stationary vehicles, providing the necessary state information for RL agents at a fraction of the cost of traditional sensor networks.

This paper proposes an RL-based framework for adaptive traffic signal control aimed at improving traffic flow at inter-
sections. Our approach introduces a novel state representation using a scalar measure of queue length, which simplifies the learning process and reduces the reliance on extensive sensor networks. This research differs from previous studies [6] [8] [9] by employing a comprehensive set of seven evaluation metrics to thoroughly assess the performance of two RL algorithms-a turn-based agent and a time-based agent-across four distinct traffic scenarios.

The remainder of this paper is organized as follows: Section II reviews related work in the field of RL-based traffic signal control. Section III formulates the traffic signal control problem within an RL framework. Section IV details the evaluation metrics and presents simulation results, and Section V concludes the study with insights and future research directions.

## II. Related Work

Traffic flow optimization is a critical research area in transportation systems, with ongoing efforts spanning several decades. Early work in this field, such as that by Webster [10], utilized mathematical approaches to determine optimal traffic signal phase times. Webster's initial model was later refined by Robertson [11] to accommodate increasing traffic volumes at intersections, highlighting the evolving nature of traffic signal control methodologies.

With advancements in sensor and computer technology, more sophisticated techniques such as fuzzy control [12], [13] and genetic algorithms [14], [15] have been introduced to traffic control systems. These methods typically rely on historical data to predict traffic patterns, but their performance diminishes as traffic behaviors change over time. In recent years, reinforcement learning (RL) has gained significant attention due to its adaptive learning capabilities [16], [17]. A comprehensive review by El-Tantawy [18] summarized RL approaches from 1997 to 2010, focusing on methods that utilized Q-tables [19] and linear functions for calculating Qvalues.

Li et al. [6] proposed using a deep stacked autoencoder (SAE) network to determine actions based on the current state of traffic. Their algorithm takes queue length as input and uses the difference between north-south and east-west traffic as a reward signal. Although their approach demonstrated a 14\% reduction in average traffic delay compared to conventional traffic light control, it lacked a detailed explanation of network parameter updates, which are crucial for algorithm stability.

Genders et al. [8] introduced a deep reinforcement learning algorithm employing a convolutional neural network to optimize Q-values. Their state representation combined a vehicle position matrix, vehicle velocity matrix, and the most recent state of the intersection. The vehicle position matrix was created by segmenting the road into small sections, indicating vehicle presence, while the vehicle velocity matrix normalized speeds against speed limits. Although this comprehensive state representation proved effective in simulations, it presents practical challenges for real-world implementation due to its complexity. The authors utilized four evaluation metrics and reported superior performance on three of them. However, the scalar representation of queue length, averaged across all intersection sides, can obscure performance issues in scenarios where traffic distribution is uneven.

Gao et al. [20] proposed an RL algorithm that automatically extracts features from raw traffic data to learn optimal policies. The algorithm defined actions to control signals for either east-west or north-south traffic flows, but did not account for left or right turns, limiting its applicability to specific traffic conditions. In simulations with varied traffic distributions, the algorithm showed improved performance over conventional traffic light systems by minimizing vehicle delay times.

Recent research has primarily focused on optimizing signal phase selection, with less attention given to phase duration. Liang et al. [21] addressed this gap by adjusting signal durations dynamically based on data from vehicular networks. Their approach utilized a dueling network architecture, double Q-learning, and prioritized experience replay to adapt signal timings. State information was captured using square-shaped grids at intersections, where each vehicle's presence was registered within these grids. However, this method could lead to inaccuracies in real-world scenarios where vehicles vary in size, potentially spanning multiple grid cells. The authors defined actions as incremental adjustments to phase durations, which remained constant for a full cycle, suggesting potential improvements by tailoring durations based on real-time traffic conditions for each side of the intersection.

Some researchers [7], [9] have explored using raw features rather than human-crafted features to define state representations. For instance, states have been represented by stacking images of intersection snapshots, capturing the motion through a sequence of frames. While this approach could theoretically be implemented using overhead cameras or drones, practical deployment poses significant logistical challenges.

In contrast to the existing literature, our study introduces an algorithm designed for real-world applicability by employing a state representation based on scalar queue length. We evaluate the performance of our algorithm using seven distinct metrics, offering a more comprehensive assessment than previous studies that focused either on phase selection or phase duration alone. By integrating both aspects, our approach provides a balanced and practical solution for adaptive traffic signal control.

## III. System Design

## A. State Representation

The agent's state represents the environmental conditions at a specific sampling interval, ts , and is denoted by $s_{t s}$. The design of the state is crucial in reinforcement learning, as it significantly impacts the agent's performance. In this study, the state is characterized by the queue lengths at an intersection. Queue length, a scalar quantity, is determined by counting the total number of stationary vehicles at the intersection. For a turn-based agent, the state is defined by obtaining queue lengths from all approaches of the intersection. The number of queue lengths required depends on the configuration of the intersection; for instance, a four-way intersection necessitates

| 1 | 1 | 2 | 2 | 4 | 4 | 8 | 8 | 10 | 12 | 12 | 12 |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| 1 | 1 | 2 | 2 | 4 | 4 | 8 | 8 | 10 | 12 | 12 | 12 |
| 1 | 1 | 2 | 2 | 4 | 4 | 8 | 8 | 10 | 12 | 12 | 12 |
| 1 | 1 | 2 | 2 | 4 | 4 | 8 | 8 | 10 | 12 | 12 | 12 |

Fig. 1. 48-bit encoding matrix used to represent queue lengths, capable of encoding up to 304 stationary vehicles at an intersection

four queue lengths to define the state. In contrast, for a timebased agent, the state is represented by the queue length of a single approach to the intersection.

In the simulation environment, the state is determined by counting all stationary vehicles at the intersection, where vehicles moving at speeds below $1 m / s$ are considered stationary. The resulting state is a scalar number, which is not directly suitable for training a reinforcement learning agent due to its low dimensionality. To effectively model the relationship between state and action, a deep neural network is utilized. However, training such a network using scalar inputs is impractical, as the low input dimensionality prevents effective learning. To address this issue, we employ human-crafted features to enhance the input dimensionality and facilitate training. In this research, binary encoding is utilized to increase the state's dimensionality. The encoding process involves two key parameters: encoding size and encoding weights. Encoding size specifies the number of cells in the encoding matrix, while encoding weights determine the minimum number of vehicles required to populate a cell with a 1 in the encoding matrix. The procedure for filling the encoding matrix is outlined in Algorithm 1, which provides the pseudocode detailing the steps involved. Fig. 1 illustrates the encoding matrix, along with the encoding weights assigned to each cell.

The encoding matrix is designed to accommodate up to 304 vehicles per approach at an intersection. When the queue length for an approach reaches 304 vehicles, every cell in the corresponding encoding matrix will be filled with 1s. Conversely, if no vehicles are present, all cells in the encoding matrix will be set to 0s. For turn-based agents, encoding matrices are generated for all approaches of the intersection and then concatenated to form a single vector representing the state of the intersection. This vector can be used to train the reinforcement learning agent effectively.

## B. Action Space

To effectively navigate vehicles through an intersection, the reinforcement learning agent must select an appropriate action based on the current state. For a turn-based agent, an action corresponds to the possible traffic phase, while for a timebased agent, the action represents the duration of the green light phase.

The potential actions for a turn-based agent are defined in (1). The action NG (North-Green) allows vehicles to proceed from the north to other directions (East, West, and South), signaling vehicles on the East, West, and South routes to stop and not enter the intersection. Similarly, $W G$ (West-Green), EG (East-Green), and SG (South-Green) permit vehicles from the West, East, and South, respectively, to proceed to other directions while preventing the movement of vehicles from the remaining directions through the intersection. Specifically, for WG vehicles on the North, East, and South routes must stop; for $E G$ those on the North, West, and South routes must stop; and for $S G$ vehicles on the East, West, and North routes must stop.

$$
A_{\text {turn }}=\{N G, W G, E G, S G\}
$$

In contrast, a time-based agent does not select a phase but rather the duration for which a phase remains active. The phase cycle remains fixed, but the duration of each green light phase is adjusted based on the environmental state. The possible actions for a time-based agent are given in (2). Here, a value of 0 indicates no change to the base duration of the green light, while a value of 10 signifies an addition of ten seconds to the base green light duration. Given a base green light time of 15 seconds, the minimum duration for any phase is 15 seconds, and the maximum is 34 seconds.

$$
\begin{aligned}
A_{\text {time }}= & \{0,1,2,3,4,5,6,7,8,9,10 \\
& 11,12,13,14,15,16,17,18,19\}
\end{aligned}
$$

The reinforcement learning agent selects an action at each sampling time step ts. Once an action is chosen, the agent will select the next action at the subsequent time step $t s+$ 1 In a conventional traffic light control system, a transition phase occurs after each green phase, during which the yellow light is activated for four seconds. For a turn-based agent, this transition phase only occurs if the selected phase differs from the previous phase. For example, if the action selected by the agent at time step $t s$ is $a_{0}$ and is the same as the action taken at the previous time step $t s-1$, no transition phase will occur. After the completion of action $a_{0}$, the agent selects a new action at the next time step $t s+1$. If, at this point, the agent selects action $a_{3}$, which is different from the previous action, a transition phase of four seconds will occur. The timeline of the turn-based agent's actions is illustrated in Fig. 2.

```
Algorithm 1 Get State Encoding.
    function GetStateEncoding
        Initialize the state matrix with zeros.
        \(M \leftarrow z e r o s(4,12)\)
        Initialize the encoding weights matrix.
        \(E \leftarrow\) EncodingWeights \((4,12)\)
        Find the queue length
        ql ← Queue
        for \(j=1\) to M.columns do
            for \(i=1\) to M.rows do
                \(C \leftarrow E[i, j]\)
                if \(q l \geq C\) then
                    \(q l=q l-C\)
                    \(M[i, j]=1\)
                end if
            end for
        end for
        return \(M\)
    end function
```

![](https://cdn.mathpix.com/cropped/cc0f3425-f5c5-4c39-b6c6-65b8fcf8fe22-4.jpg?height=150&width=786&top_left_y=172&top_left_x=208)
Fig. 2. Action timeline for turn-based agent

![](https://cdn.mathpix.com/cropped/cc0f3425-f5c5-4c39-b6c6-65b8fcf8fe22-4.jpg?height=150&width=786&top_left_y=400&top_left_x=206)
Fig. 3. Action timeline for time-based agent

For a time-based agent, the transition phase occurs consistently after every green phase, mirroring the behavior of a conventional traffic light control system. The timeline for the actions of a time-based agent is depicted in Fig. 3.

## C. Reward

The reward serves as a quantitative measure of feedback that the reinforcement learning agent receives from the environment following the execution of a particular action. This feedback is crucial for the agent to evaluate the efficacy of its action, determining whether it had a favorable or adverse impact on the traffic flow. The agent utilizes this information to refine its policy, thereby optimizing future action selections. The reward can assume either a positive or negative value, where a positive reward signifies that the selected action has effectively alleviated traffic congestion, whereas a negative reward indicates a deterioration in traffic conditions.

In this research, our central objective is to optimize intersection efficiency by reducing vehicle wait times. To achieve this, the reward is defined as the difference in accumulative wait time (awt) of all vehicles across two consecutive sampling intervals

$$
r_{(t s)}=a w t_{(t s-1)}-a w t_{(t s)}
$$

where awt represents the accumulative wait time, calculated by summing the wait times of all stationary vehicles at all sides of the intersection. The reward $r_{t s}$ is computed as the difference between the accumulative wait times at the previous timestep $a w t_{t s-1}$ and the current timestep $a w t_{(t s)}$. Equation (3) is designed such that a positive reward is given when an agent takes a beneficial action, and a negative reward is given when an action is detrimental.

## D. Policy

The policy is a function that maps the current state of the environment to a corresponding action. To achieve optimal wait time, the agent observes the current state, selects an action according to policy $\pi$, and receives a reward. The agent aims to maximize the immediate reward $r_{(t s)}$ by choosing actions that yield the highest immediate benefit. The optimal policy $\pi^{*}$ is defined as the policy that maximizes the cumulative reward, given by:

$$
\begin{aligned}
Q_{\pi}(s, a) & =\mathbb{E}\left[r_{t s}+\gamma r_{t s+1}+\gamma^{2} r_{t s+2}+\ldots\right] \\
& =\mathbb{E}\left[\sum_{k=0}^{\infty} \gamma^{k} r_{t s+k}\right]
\end{aligned}
$$

where $\gamma$ is a discount factor in the range $0 \leq \gamma \leq 1$, reflecting the importance the agent places on future rewards.

To determine the policy, we employ a deep neural network as a function approximator, parameterized by $\theta$. The policy distribution, $\pi\left(a_{t s} \mid s_{t s} ; \theta\right)$, is optimized via experience replay. At each sampling time step, the experience tuple $\left(s_{t s}, a_{t s}, r_{t s}, s_{t s+1}\right)$ is stored in a replay buffer. Following several episodes of simulation, a substantial dataset is accumulated to train the neural network effectively. A minibatch of 64 samples is periodically drawn from this buffer to update the network parameters. After sufficient training, the parameters converge, yielding the optimal policy $\pi\left(a \mid s ; \theta^{*}\right)$ as represented by:

$$
\pi\left(a \mid s ; \theta^{*}\right)=\arg \max _{\pi} Q(s, a) \quad \forall s \in S, a \in A
$$

## IV. Results

## A. Experimental setup

The Simulation of Urban MObility (SUMO) [22] traffic simulator was employed in our experiments. SUMO, an opensource microscopic traffic simulator, provides comprehensive data on vehicles and network conditions. The simulation settings are detailed in the subsequent sections.

1) Intersection: The intersection geometry utilized in our study is depicted in Fig. 4. It features a four-way layout with four incoming and four outgoing roads, each having four lanes. The simulation assumes a left-hand driving rule: the left-most lane permits left turns, the middle two lanes are designated for through traffic, and the right-most lane is for right turns. The approach and departure roads are each set to 750 meters in length. Vehicle attributes used in the simulation are provided in Table I.
2) Phase: The traffic light system in this experiment incorporates eight distinct phases, as outlined in Table II. Both the conventional traffic light control and the time-based agent cycle through these phases sequentially, completing a full cycle after the $8^{\text {th }}$ phase before returning to the $1^{\text {st }}$ phase. In contrast, the turn-based agent dynamically selects phases based on real-time traffic conditions, specifically controlling phases 1, 3, 5, and 7. The phase duration, defined as the active period of a phase at the intersection, remains constant for the conventional control and turn-based agent but is variable for the time-based agent, which can adjust the duration for phases 1, 3, 5, and 7.
3) Traffic Generation: Traffic is generated randomly using a Weibull distribution to reflect realistic traffic patterns, where flow rates typically increase rapidly and decrease slowly. Four distinct traffic scenarios are simulated: low, high, eastwest (EW), and north-south (NS). In the low and high traffic scenarios, an equal number of vehicles are introduced from all directions. In the EW scenario, a higher volume of traffic is generated on the East and West approaches, while the NS scenario prioritizes the North and South approaches. The specific vehicle counts for each scenario are provided in Table III. Of the generated vehicles, 60\% proceed straight, while

![](https://cdn.mathpix.com/cropped/cc0f3425-f5c5-4c39-b6c6-65b8fcf8fe22-5.jpg?height=337&width=378&top_left_y=174&top_left_x=410)
Fig. 4. Four-way intersection

TABLE I
Vehicle attributes
| Attributes | Values |
| :--- | :--- |
| Length | $5 m$ |
| Width | $1.8 m$ |
| Minimum gap | $2.5 m$ |
| Maximum speed | $25 m / s$ |
| Maximum acceleration | $1 m / s^{2}$ |
| Maximum deceleration | $4.5 m / s^{2}$ |


the remaining 40\% make left or right turns. Once the origin and destination of each vehicle are determined, the $A^{*}$ path planning algorithm is employed to compute the optimal route.

## B. Neural Network architecture

The RL agents utilize a deep neural network as a function approximator to model the state-action value function. The neural network architecture comprises 5 fully connected hidden layers, denoted by hl, each employing rectified linear units (ReLU) as activation functions. The architecture details are depicted in Fig. 5. Specifically, hidden layers $h l_{1}, h l_{2}$, $h l_{3}, h l_{4}$ and $h l_{5}$ contain 512, 512, 512, 256, and 128 nodes, respectively.

The network includes an input layer and an output layer, where the input layer receives the state representation of the environment, and the output layer computes the Q-values for the available actions. The dimensionality of both input and output layers is contingent on the agent type. For a turn-based agent, the number of input nodes corresponds to the product of the encoding matrix size and the number of intersection approaches, while the output layer nodes align with the size of the action space $A_{\text {turn }}$. Conversely, for a time-based agent, the input layer size matches the encoding matrix, and the output layer size corresponds to the action space $A_{\text {turn }}$ The output layer is fully connected with a linear activation function.

## C. Performance Metrics

To rigorously evaluate the performance of the reinforcement learning agent, multiple metrics are employed rather than

TABLE II
Four-way intersection phases
| Phase Number | North | West | East | South | Phase Duration (Seconds) |
| :--- | :--- | :--- | :--- | :--- | :--- |
| 1 | g | r | r | r | 15 |
| 2 | y | r | r | r | 4 |
| 3 | r | g | r | r | 15 |
| 4 | r | y | r | r | 4 |
| 5 | r | r | g | r | 15 |
| 6 | r | r | y | r | 4 |
| 7 | r | r | r | g | 15 |
| 8 | r | r | r | y | 4 |


TABLE III
Number of Generated vehicles
| Traffic Scenario | Generated Vehicles |
| :--- | :--- |
| Low | 600 |
| High | 3000 |
| East-West (EW) | 1500 |
| North-South (NS) | 1500 |


relying on a single measure. This multi-faceted approach provides a comprehensive assessment of the agent's ability to manage traffic efficiently under various conditions. The following sections outline the specific metrics used in this study.

1) Total Negative Reward: The Total Negative Reward $(T n r)$ is a cumulative measure that quantifies the penalties incurred by the agent due to actions that exacerbate traffic congestion. Unlike positive rewards that signal desirable actions, negative rewards penalize the agent for decisions that lead to increased wait times or longer queues. Tnr is calculated by summing all negative rewards received during a single episode of simulation, emphasizing the importance of minimizing detrimental actions:

$$
\operatorname{Tn} r_{(e)}=\sum_{t s=1}^{m} \min \left(0, r_{(t s)}\right)
$$

where $t s$ denotes the sampling time step, $m$ is the total number of sampling time steps within an episode, $e$ represents the episode index, and $r_{(t s)}$ is the reward at time step $t s$. By focusing on the accumulation of negative rewards, the agent is incentivized to adopt strategies that reduce traffic congestion.
2) Total Accumulative Wait Time: Total Accumulative Wait Time (Tawt) is another critical metric that captures the aggregate waiting time of all vehicles across an episode. It is defined as the sum of individual vehicle wait times $(w t)$ on the incoming road segments at each sampling time step. The accumulative wait time at a specific time step $t s$ is given by:

$$
a w t_{(t s)}=\sum_{c=1}^{n}\left[r d^{(c)} w t_{(t s)}^{(c)}\right]
$$

where $n$ is the total number of vehicles in the network, and $r d^{(c)}$ indicates whether a vehicle $c$ is on an incoming road:

$$
r d^{(c)}= \begin{cases}1 & \text { if the vehicle is on an incoming road } \\ 0 & \text { otherwise }\end{cases}
$$

The total accumulative wait time for an episode, $\operatorname{Tawt}_{(e)}$, is then the sum of all $a w t_{(t s)}$ over the course of the episode:

$$
T a w t_{(e)}=\sum_{t s=1}^{m} a w t_{(t s)}
$$

![](https://cdn.mathpix.com/cropped/cc0f3425-f5c5-4c39-b6c6-65b8fcf8fe22-5.jpg?height=275&width=756&top_left_y=2209&top_left_x=1130)
Fig. 5. DNN Architecture

A lower $\operatorname{Tawt}_{(e)}$ indicates improved traffic flow and reduced congestion.
3) Expected Wait Time per Vehicle: The Expected Wait Time per Vehicle (ewpv) provides an average measure of the waiting time that a vehicle experiences when passing through the intersection. It is calculated at the end of each episode by averaging the wait times of all vehicles:

$$
e w p v_{(e)}=\frac{\sum_{c=1}^{n} r d^{(c)} w t_{(t s=m)}^{(c)}}{n}
$$

This metric is crucial for evaluating the efficiency of the agent; a lower $\operatorname{ewpv}_{(e)}$ reflects better performance in minimizing vehicle delays.
4) Average Queue Length: Average Queue Length (aql) is used to assess the typical number of stationary vehicles at the intersection, a direct indicator of congestion. Vehicles are considered stationary if their speed is less than 1 m/s. The queue length at each sampling time step $t s$ is calculated as:

$$
q l_{(t s)}=\sum_{c=1}^{n} r d^{(c)}\left[1-\text { floor }\left(\frac{\operatorname{sgn}(v)}{2}+1\right)\right]
$$

where $v=p_{(t s)}^{(c)}-1$ represents the adjusted speed of vehicle $c$ at time step $t s$, and sgn is the signum function defined as:

$$
\operatorname{sgn}(v)= \begin{cases}1 & \text { if } v>0 \\ 0 & \text { if } v=0 \\ -1 & \text { if } v<0\end{cases}
$$

The floor function rounds down its argument, ensuring that only vehicles with negligible speeds are counted as part of the queue. The average queue length over an episode $e, a q l_{(e)}$, is the mean of $q l$ across all time steps:

$$
a q l_{(e)}=\frac{\sum_{t s=1}^{m} q l_{(t s)}}{m}
$$

A lower $a q l_{(e)}$ indicates effective traffic management and minimal congestion.

## D. Training

Both turn-based and time-based agents were trained for 300 episodes, each corresponding to 5400 seconds of simulated traffic. Extending training beyond 300 episodes did not yield further performance improvements, indicating convergence. To avoid overfitting, traffic scenarios were varied after each episode.

During training, the agent seeks to optimize its policy by selecting actions that maximize cumulative rewards. Initially, agents explore the state-action space by choosing actions randomly. As training progresses, the agent transitions from exploration to exploitation, guided by the exploration rate, $\varepsilon$. This rate, which controls the probability of taking exploratory actions, decreases over time following a non-linear decay function as defined in Equation (11).

$$
\varepsilon=\left\{\begin{array}{lc}
1 & e \leq 90 \\
1-\frac{0.8}{120}(e-90) & 90<e \leq 210 \\
0.2-\frac{0.2}{90}(e-210) & 210<e \leq 300
\end{array}\right.
$$

Equation (11) maintains a high exploration rate for the first 90 episodes to ensure comprehensive exploration. From episodes 90 to 210, $\varepsilon$ decreases rapidly, shifting focus toward exploiting learned strategies. In the final phase, between episodes 210 and 300, $\varepsilon$ decreases more gradually, allowing for occasional exploration to fine-tune the policy.

```
Algorithm 2 Reinforcement learning algorithm with experi-
ence replay.
    Initialize the policy network parameters \(\theta\) with random
        values.
        Initialize the hyper-parameters \((\alpha, \gamma, \varepsilon, B, N)\).
        Initialize traffic scenario \(T S\) with (low, high, EW, NS)
        traffic.
        Initialize replay memory \(M\) with size \(L\).
        for episode \(=1\) to \(N\) do
            Generate Traffic according to traffic scenario \(T S\)
            for \(t=1\) to steps do
                \(s \leftarrow\) GetStateEncoding ()
                rand ← RandomNumberGenerator()
                if rand \(\leq \varepsilon\) then
                    \(a \leftarrow\) RandomAction()
                else
                    \(a \leftarrow \arg \max _{\pi} Q(s, a)\)
                end if
                \(r, s_{t+1} \leftarrow\) ApplyAction \((a)\)
                \(M \leftarrow \operatorname{Add}\left(s, a, r, s_{t+1}\right)\)
                if \(\operatorname{size}(M) \geq B\) then
                    \(b \leftarrow\) RandomSample \((M, B)\)
                    for \(i=1\) to \(B\) do
                        if \(s_{t+1}^{(i)}\) is terminal then
                            \(y^{(i)} \leftarrow r^{(i)}\)
                        else
                            \(y^{(i)} \leftarrow r^{(i)}+\gamma \max _{a} Q\left(s_{t+1}^{(i)}, a\right)\)
                        end if
                    end for
                    \(J=\frac{1}{B} \sum_{j=1}^{B}\left(y^{(j)}-Q\left(s^{(j)}, a^{(j)}\right)\right)^{2}\)
                        Update \(\theta\) with \(\Delta J\) using Adam Optimizer.
                end if
                \(s \leftarrow s_{t+1}\)
        end for
        Update \(\varepsilon\)
        Update \(T S\)
    end for
```

Training data, consisting of state, action, reward, and next state tuples, are stored in an experience replay buffer with a capacity of 50,000 examples. The buffer is updated continuously, with older samples being replaced as new data is collected. At each sampling timestep, a batch of experiences
is randomly sampled from the buffer to update the neural network parameters.

The neural network inputs the current state and outputs Qvalues for all possible actions. Target Q-values are computed using the Bellman equation and compared against the network's predictions to calculate the loss, which is minimized using the Adam optimizer. Hyperparameters such as the learning rate (0.001) and batch size (64) were chosen based on preliminary experiments. The full training process is outlined in Algorithm 2.
figures 6a and 6b show the training results for the turn-based agent, while figures 6c and 6d display the outcomes for the time-based agent. Early in training, fluctuations in rewards and queue lengths are observed due to high exploration rates. As training progresses and the agent optimizes its policy, rewards increase and queue lengths decrease, indicating improved performance. By the end of training, both metrics stabilize, confirming the agent's convergence and the effectiveness of the learning process.

## E. Results

To assess the performance of the proposed agents, we compared them against a conventional traffic light control system. The evaluation involved running five episodes of SUMO simulation with randomly generated traffic under four fixed scenarios: low, high, East-West (EW), and North-South $(N S)$. Seven evaluation metrics were computed for each episode, and their mean values were calculated to determine the average performance for each metric. This procedure was applied to both reinforcement learning agents and the conventional control system to gauge performance improvements.

1) Turn-based Agent: Table IV presents the evaluation results for the turn-based agent across the four traffic scenarios. The columns labeled with traffic scenarios show the metric outcomes, while the percentage improvement columns, highlighted in green and red, indicate performance changes relative to the conventional system. Green signifies improvement, while red indicates a decline in performance.

The turn-based agent demonstrated strong performance in low traffic scenarios but struggled in high traffic conditions. In the $E W$ and $N S$ scenarios, the agent displayed moderate performance. The agent's behavior is characterized by a tendency to prioritize sides with higher queue lengths, which is beneficial in certain conditions but problematic in high traffic scenarios. Here, the agent frequently switches phases due to uniformly high queues in all directions, resulting in excessive transitions and increased vehicle wait times. This behavior reduces overall efficiency, as reflected in the poor performance metrics.

Fig. 7a illustrates the turn count distribution across all scenarios, showing a preference for the east direction. This pattern suggests the agent defaults to east when traffic is minimal, as seen at the beginning and end of simulations. In balanced scenarios, the agent makes fairly even decisions, except for a bias toward east. In directional scenarios like NS and $E W$, the agent appropriately favors the direction with more traffic.

Fig. 7 b shows the queue length over time for a low traffic scenario. Positive values (blue) indicate queue length, while negative values (orange) represent the sampling timesteps at which the agent took action. The data suggests that the agent acts primarily when vehicles are present, minimizing unnecessary phase changes.
2) Time-based Agent: The time-based agent was designed to address the shortcomings of the turn-based agent, particularly its greediness in favoring high-queue directions. By cycling through all phases regardless of queue lengths, the time-based agent ensures that even sides with shorter queues are periodically served.

Table V details the performance of the time-based agent under different traffic conditions. The results indicate consistent improvement across all scenarios compared to the conventional system, with all percentage improvement columns showing positive values. The agent's robust performance is attributed to its adaptive phase duration, which adjusts based on realtime traffic conditions. In low traffic scenarios, it uses minimal phase times, whereas in high traffic scenarios, it extends phase durations up to the maximum. This adaptability allows the agent to handle varying traffic loads effectively.

Fig. 7c shows the queue length and phase duration over one episode. The blue bars represent queue length, while the orange line shows phase duration. The Fig. demonstrates that as queue length increases, the agent responds with longer phase durations, reaching up to 34 seconds when necessary. When traffic is low, phase durations reduce back to the minimum of 15 seconds, illustrating the agent's capacity to learn and apply an effective policy.
3) Comparison: To determine the superior agent, we compared the performance of the turn-based and time-based agents across all scenarios. By averaging the percentage improvements across all seven evaluation metrics, we derived a single scalar value representing each agent's overall performance enhancement over the conventional system.

Fig. 8a displays the results for both agents across the four traffic scenarios. The vertical axis represents the average percentage improvement, while the horizontal axis denotes the traffic scenarios. The turn-based agent outperforms the timebased agent in low traffic scenarios due to its focused phase allocation, which reduces unnecessary signaling. However, in high traffic conditions, the time-based agent excels by dynamically adjusting phase durations, mitigating the impact of high traffic volumes more effectively than the turn-based agent. In directional scenarios like $E W$ and $N S$, the agents' performances are comparable, each showing strengths in different contexts.

To identify the overall best-performing agent, we calculated the mean of the average percentage improvements across all scenarios (Fig. 8b). The time-based agent emerges as the superior option, with a 35\% average improvement across all traffic scenarios, compared to the turn-based agent.

The findings from this study highlight the potential of reinforcement learning in adaptive traffic control. The choice between a turn-based and time-based agent should depend on the

![](https://cdn.mathpix.com/cropped/cc0f3425-f5c5-4c39-b6c6-65b8fcf8fe22-8.jpg?height=490&width=1811&top_left_y=221&top_left_x=159)
Fig. 6. Negative reward and averAage queue length while training.

TABLE IV
Turn-based agent performance metrics
| Performance Measure | Traffic Scenarios |  |  |  |  |  |  |  |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- |
|  | Low | \% | High | \% | EW | \% | NS | \% |
| Tnr | -3046.4 | 38 | -100468.2 | -23 | -7244.2 | 73 | -6979.6 | 69 |
| Tawt | 13097.2 | 36 | 6016158.8 | -67 | 42486 | 62 | 41651.4 | 53 |
| ewpv | 14.0773 | 38 | 178.8351 | -17 | 15.9713 | 56 | 15.8665 | 51 |
| aql $(E)$ | 0.5081 | 46 | 27.4442 | -9 | 1.8095 | 67 | 1.1115 | -40 |
| aql (W) | 0.4971 | 39 | 26.6061 | -13 | 1.9008 | 64 | 1.0488 | -8 |
| aql (N) | 0.5826 | 36 | 27.3906 | -7 | 1.0860 | -31 | 1.9620 | 62 |
| aql (S) | 0.5433 | 33 | 27.0814 | -21 | 1.0732 | -9 | 1.8245 | 60 |


TABLE V
Time-based agent performance metrics
| Performance Measure | Traffic Scenarios |  |  |  |  |  |  |  |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- |
|  | Low | \% | High | \% | EW | \% | NS | \% |
| Tnr | -4387.4 | 11 | -45507 | 44 | -15091.2 | 43 | -14955.8 | 34 |
| Tawt | 16366.6 | 20 | 983491.4 | 73 | 55666.8 | 50 | 54893.6 | 38 |
| ewpv | 18.077 | 20 | 83.6828 | 45 | 23.0779 | 37 | 22.8631 | 30 |
| aql $(E)$ | 0.72 | 23 | 7.9955 | 68 | 3.3553 | 38 | 0.6877 | 14 |
| aql $(W)$ | 0.695 | 15 | 10.3135 | 56 | 3.4459 | 35 | 0.7855 | 19 |
| aql (N) | 0.697 | 24 | 9.3785 | 63 | 0.7070 | 15 | 3.2986 | 36 |
| aql (S) | 0.658 | 19 | 11.2018 | 50 | 0.7615 | 23 | 3.4375 | 25 |


![](https://cdn.mathpix.com/cropped/cc0f3425-f5c5-4c39-b6c6-65b8fcf8fe22-8.jpg?height=410&width=1813&top_left_y=2015&top_left_x=155)
Fig. 7. Actions performed by agent during one episode.

![](https://cdn.mathpix.com/cropped/cc0f3425-f5c5-4c39-b6c6-65b8fcf8fe22-9.jpg?height=419&width=1304&top_left_y=202&top_left_x=410)
Fig. 8. Performance comparison plot of turn based agent and time based agent.

typical traffic conditions encountered at a given intersection. For intersections frequently experiencing high traffic, a timebased agent is preferable due to its substantial performance gains (up to 57\%). For intersections with lower or varied traffic, the turn-based agent can perform adequately. However, for intersections facing diverse traffic conditions, the timebased agent is more reliable due to its consistent performance.

## V. Conclusion

In this study, we introduced two reinforcement learning agents-turn-based and time-based-to address traffic congestion at intersections. Both agents employ a novel feature encoding approach that transforms scalar queue length inputs into a feature matrix, enabling the discovery of optimal traffic signal control policies. Unlike traditional approaches that rely solely on a reward function for performance assessment, we utilized a comprehensive set of seven evaluation metrics to quantify performance improvements.

Simulation results demonstrate that both agents significantly outperform conventional traffic light control systems across various traffic scenarios. A comparative analysis revealed that the turn-based agent is particularly effective under low traffic conditions, while the time-based agent excels in high traffic scenarios. Furthermore, an aggregated evaluation across all scenarios indicates that the time-based agent consistently delivers superior performance, achieving an average improvement over the turn-based agent.

These findings underscore the potential of reinforcement learning for adaptive traffic control, suggesting that time-based strategies may offer more robust solutions for intersections experiencing a wide range of traffic conditions.

## References

[1] V. Mnih and K. Kavukcuoglu, "Playing Atari with Deep Reinforcement Learning," Technical Report arXiv:1312.5602 [cs.LG], 2013.
[2] S. Levine, P. Pastor, and A. Krizhevsky, "Learning Hand-Eye Coordination for Robotic Grasping with Deep Learning and Large-Scale Data Collection," Techinal report arXiv:1603.02199v4 [cs.LG], 2016.
[3] A. Esteva, A. Robicquet, and B. Ramsundar, "A guide to deep learning in healthcare," Nature Medicine, 2019.
[4] J. J. Choi and D. Laibson, "Reinforcement Learning and Savings Behavior," The Journal of Finance, 2009.
[5] R. S. Sutton and A. G. Barto, Introduction to reinforcement learning. MIT Press, 1998.
[6] L. Li, Y. Lv, and F.-Y. Wang, "Traffic signal timing via deep reinforcement learning," IEEE/CAA Journal of Automatica Sinica, vol. 3, no. 3, pp. 247-254, 2016.
[7] H. Wei, H. Y. G. Zheng, and Z. Li, "IntelliLight: a Reinforcement Learning Approach for Intelligent Traffic Light Control," Proceedings of the 24th ACM SIGKDD International Conference on Knowledge Discovery and Data Mining, p. 2496-2505, 2018.
[8] W. Genders and S. Razavi, "Using a deep reinforcement learning agent for traffic signal control," arXiv preprint arXiv:1611.01142, pp. 10-13,20,26, 2016.
[9] S. Sajad Mousavi, M. Schukat, and E. Howley, "Traffic Light Control Using Deep Policy-Gradient and Value-Function Based Reinforcement Learning," arXiv e-prints, p. arXiv:1704.08883, Apr. 2017.
[10] F. V. Webster, "Traffic Signal Settings," Road Research Technical, 1958.
[11] D. Robertson and R. Bretherton, "Optimizing networks of traffic signals in real time-the scoot method," IEEE Transactions on Vehicular Technology, vol. 40, no. 1, pp. 11-15, 1991.
[12] S. Chiu and S. Chand, "Adaptive traffic signal control using fuzzy logic," in [Proceedings 1993] Second IEEE International Conference on Fuzzy Systems, 1993, pp. 1371-1376 vol.2.
[13] E. Azimirad, N. Pariz, and M. B. N. Sistani, "A novel fuzzy model and control of single intersection at urban traffic network," IEEE Systems Journal, vol. 4, no. 1, pp. 107-111, 2010.
[14] J. Horn, N. Nafpliotis, and D. Goldberg, "A niched pareto genetic algorithm for multiobjective optimization," in Proceedings of the First IEEE Conference on Evolutionary Computation. IEEE World Congress on Computational Intelligence, 1994, pp. 82-87 vol.1.
[15] L. Shoufeng and L. Ximin, "Based on hybrid genetic algorithm and cellular automata combined traffic signal control and route guidance," in 2007 Chinese Control Conference, 2007, pp. 53-57.
[16] P. Mannion, J. Duggan, and E. Howley, "An experimental review of reinforcement learning algorithms for adaptive traffic signal control," Autonomic Road Transport Support Systems, pp. 47-66, 2016.
[17] W. Qiang and Z. Zhongli, "Reinforcement learning model, algorithms and its application," in 2011 International Conference on Mechatronic Science, Electric Engineering and Computer (MEC), 2011, pp. 1143-1146.
[18] S. El-Tantawy, B. Abdulhai, and H. Abdelgawad, "Design of reinforcement learning parameters for seamless application of adaptive traffic signal control," Journal of Intelligent Transportation Systems, vol. 18, no. 3, pp. 227-245, 2014. [Online]. Available: https: //doi.org/10.1080/15472450.2013.810991
[19] V. François-Lavet, P. Henderson, R. Islam, and M. G. Bellemare, An Introduction to Deep Reinforcement Learning. CoRR, 2018.
[20] J. Gao, Y. Shen, J. Liu, M. Ito, and N. Shiratori, "Adaptive traffic signal control: Deep reinforcement learning algorithm with experience replay and target network," 2017.
[21] X. Liang, X. Du, G. Wang, and Z. Han, "A deep reinforcement learning network for traffic light control in vehicular networks," IEEE Transactions on Vehicular Technology, vol. 68, no. 2, p. 1243-1253, Feb 2019. [Online]. Available: http://dx.doi.org/10.1109/TVT.2018.2890726
[22] M. Behrisch, L. Bieker, J. Erdmann, and D. Krajzewicz, "Sumo - simulation of urban mobility: An overview," in SIMUL 2011, S. . U. of Oslo Aida Omerovic, R. I. R. T. P. D. A. Simoni, and R. I. R. T. P. G. Bobashev, Eds. ThinkMind, October 2011. [Online]. Available: https://elib.dlr.de/71460/
