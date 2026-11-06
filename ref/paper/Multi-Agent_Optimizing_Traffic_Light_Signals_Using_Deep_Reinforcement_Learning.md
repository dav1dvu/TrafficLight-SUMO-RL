# Multi-Agent Optimizing Traffic Light Signals Using Deep Reinforcement Learning 

ZAHRA FEREIDOONI, LUCIANO ALESSANDRO IPSARO PALESI ${ }^{\text {® }}$, AND PAOLO NESI ${ }^{\text {® }}$, (Member, IEEE)<br>DISIT Laboratory, Department of Information Engineering, University of Florence, 50121 Florence, Italy<br>Corresponding author: Paolo Nesi (paolo.nesi@unifi.it)<br>This work was supported by the European Union-NextGenerationEU (National Sustainable Mobility Center, Italian Ministry of University and Research Decree, Spoke 9 with CN MOST and Spoke8 with SASUAM Scalability Project and with OPTIFaaS Flagship Project) and FAIR CAI4DSA under Grant CN00000023 and Grant 1033-17/06/2022.

ABSTRACT In recent years, rapid urbanization has led to increased traffic congestion, rendering traditional traffic light control methods ineffective. Deep Reinforcement Learning (DRL) has emerged as a promising approach to sequential decision-making, offering adaptive and efficient solutions for traffic management. This paper aims to develop an optimal traffic light planning strategy that integrates seamlessly with urban transportation systems, including trams and Bus Rapid Transit Systems (BRTS). The study explores three DRL-based approaches: Single-Agent Deep Reinforcement Learning (SADRL), Multi-Agent Deep Reinforcement Learning (MADRL) with fixed traffic lights, and an actuated control approach. System for Managing Actuated and Real-Time Traffic, referred to as SMART, dynamically adjusts traffic signals based on real-time conditions to enhance traffic flow efficiency. The proposed methods are evaluated and compared against the Webster method, Simulation of Urban Mobility (SUMO)-based control, and a genetic algorithm-based multi-objective traffic light optimization method (MamoTLO). The results demonstrate that DRL-based solutions improve traffic flow and reduce congestion.

INDEX TERMS Deep reinforcement learning, smart cities, traffic control, traffic light, multi-agent, singleagent.

## I. INTRODUCTION

In today's world, traffic congestion has become a significant challenge, especially in urban environments. Efficient Traffic Light Planning (TLP) is crucial to address the various impacts of congestion, including time lost, increased fuel consumption, environmental damage, and public health concerns. According to a recent INRIX report, in 2024, each person in Rome, Italy, experienced an average of 71 hours lost in traffic due to delays [1]. Given the growing complexity of modern traffic systems, new and innovative methods for optimizing traffic light systems are essential. The primary purpose of traffic lights is to reduce traffic congestion and prevent chaos; however, outdated TLP may eventually lose its effectiveness.

[^0]Various methods can be employed to optimize the duration of traffic light cycles, which can be categorized into different classes as defined in [2].

Traffic light optimization encompasses a variety of methods, each employing distinct approaches to find the best TLP and improve traffic flow. Analytical methods utilize mathematical models and optimization techniques to derive optimal TLPs directly, with examples including linear programming and Bayesian optimization of the trust region [3], [4]. Rulebased methods leverage predefined rules based on observed traffic patterns for dynamic adjustments, such as fuzzy logic systems [5]. Heuristic methods, such as genetic algorithms, GA, and simulated annealing, employ search algorithms to identify satisfactory solutions without guaranteeing optimality [6]. Simulation-based methods assess and optimize TLPs using traffic simulation software to model traffic flow and evaluate various control strategies. Additionally, dynamic programming decomposes the problem into smaller
sub-problems, using recursion to find the best possible solutions [7]. Finally, machine learning techniques, including supervised and unsupervised learning, and Reinforcement Learning (RL), are increasingly employed for traffic light optimization. Reference [8] uses data mining and image processing techniques to extract data, then employs algorithms like K-Nearest Neighbors (KNN), Support vector machines (SVM), deep neural network (DNN), and Random Forest to predict traffic flow and patterns.

A more equitable and efficient traffic management system can be achieved by considering several key factors.

- There is a noticeable lack of methods that adequately account for public transportation systems, such as trams and the BRTS, despite their critical role in urban mobility.
- ensuring fairness for all users, particularly those who rely on public transportation and have diverse travel needs, is essential to create a balanced system.
- The scalability of the proposed method is vital, which means that it should function effectively across numerous intersections rather than being limited to a few.
- Cost-effectiveness must be prioritized by minimizing the need for additional hardware, such as cameras or new traffic lights, as implementing such upgrades on a large scale can pose significant financial challenges.

Addressing these considerations, a more adaptable and inclusive approach to traffic management can be developed to alleviate congestion and improve urban mobility for all users.

Advanced techniques have been proposed to improve TLP to tackle this issue. These techniques allow for dynamic adjustments to traffic light systems, significantly improving traffic flow at intersections. A key factor in achieving this optimization is selecting an appropriate simulator; for this purpose, the SUMO platform is utilized. SUMO is a powerful open-source traffic simulation tool that stands out for its ability to simulate multimodal traffic and import large-scale real-world maps from platforms such as OpenStreetMap (OSM), making it ideal for creating accurate and comprehensive simulations of various urban scenarios [9].

Traffic lights operate based on two primary control methods: fixed-cycle and actuated control. In fixed-time control, signal phases follow a predetermined cycle, often derived from historical traffic data, without responding to real-time conditions [10]. While simple, this method can lead to inefficiencies when traffic patterns deviate unexpectedly. In contrast, actuated control dynamically adjusts TLPs based on live traffic conditions, using sensors to detect vehicle presence and optimize flow [11]. These distinct approaches underscore the need for adaptive and intelligent methods to enhance traffic light optimization.

The goal of this work is to develop an improved TLP that prioritizes public transportation while ensuring fairness for all road users across different directions. The proposed TLP should be cost-effective and adaptable to multiple intersections, enabling widespread implementation and impact.

RL presents a promising approach for optimizing TLP to achieve these objectives. By dynamically adjusting signal timings based on real-time traffic conditions, RL enhances the efficiency of public transportation systems such as tramways and BRTS, reducing delays and improving service reliability. Additionally, fairness in traffic management is promoted by balancing the needs of all road users, preventing excessive wait times in any direction. Furthermore, RL-based solutions can be designed to maximize cost-effectiveness by leveraging existing infrastructure and minimizing the need for expensive modifications. Through these capabilities, RL provides a scalable and adaptable framework for improving urban traffic control.

In this paper, a DRL-based approach is proposed to optimize traffic light control in urban environments. The study explores three methods: Single-Agent Deep Reinforcement Learning (SADRL), Multi-Agent Deep Reinforcement Learning (MADRL) with fixed traffic lights, and an actuated control system, SMART, which adjusts traffic signals based on real-time conditions. The effectiveness of these approaches is evaluated using real-world data from Florence, Italy, and compared against traditional fixed-cycle methods, including the Webster model, SUMO-based control, and a GA-based multi-objective traffic light optimization method (MamoTLO). The findings demonstrate that RL-based solutions significantly improve traffic flow, reduce congestion, and enhance coordination with public transportation systems such as trams and BRTS.

The remainder of this paper is organized as follows: Section II provides an overview of key RL approaches applied to traffic signal optimization. Section III reviews related work, identifying existing research gaps. Section IV details the proposed methodology and experimental setup. Section V presents the results and analysis, evaluating the performance of the proposed methods in complex traffic conditions. Finally, Section VI discusses the study's contributions, implications for future research, and potential enhancements in intelligent traffic management.

## II. REINFORCEMENT LEARNING APPROACH

RL is a biologically inspired learning approach that focuses on finding optimal decisions or control strategies for dynamic environments. [12]. RL approaches are based on one or more agents that interact with an observed environment to determine the best actions to take based on the current status of the environment. Rewards help guide the agent in making optimal decisions. Essentially, RL follows a Markov Decision Process (MDP) [13]. Based on simulations, the Temporal Difference (TD) between predicted and actual rewards can be estimated. Learning is introduced through Q-learning, a model-free algorithm that determines the value of actions. Policy learning is used to update the Q-value (expected utility) based on actions by utilizing Deep Neural Networks
(DNNs) to approximate the Q-value-mapping the next action and status based on past experiences (status, action, and rewards). With these components in place, we have DRL [14]. To be familiar with RL, the main elements of this approach are introduced:

Agent: The term "agent" refers to a human or any entity that plays an active role in influencing its environment. It is used as a synonym for "decision maker" because it conveys the concepts of autonomy and goal orientation. An agent is capable of sensing the state of the environment through external inputs and must be able to take actions that affect the state of the environment [15].

Environment: The environment refers to everything outside the agent with which it interacts. It provides feedback such as the state of the world, available information, and potential constraints. The environment presents a state or configuration, and the RL algorithm identifies a set of possible actions or changes to modify the environment's configuration or state. Each change results in a reward, which can be estimated based on status conditions over time. This feedback is represented by the reward function, which quantifies the reward $R_{t}$ passed from the environment to the agent at each time step $t$. The agent aims to maximize cumulative rewards over time. A formal symbolic action representation enables the identification of infeasible actions using a symbolic discriminator. This mechanism can help the agent avoid undesirable or impossible actions, improving the overall efficiency of decision-making in dynamic environments.

To make predictions about the environment, RL requires an environment model, which is a Digital Twin. This model allows for realistic exploration of changes, such as through simulation. The exploration process enables the agent to perform actions, observe their effects, and aim to maximize future rewards. The best actions should be exploited to achieve the highest rewards and optimal improvement.

Policy: A policy $\pi$ defines how an agent behaves at any given time by mapping observed states of the environment to actions. In other words, it is a mapping from experiences to actions.

Discounting: A reward $R_{t}$ received $k$ time steps in the future is worth only $\gamma^{k}$ times the immediate reward, where $\gamma$ is the discount factor representing the importance of future rewards, and it lies between 0 and 1 and the default is equal to 0.9. The total discounted reward $G_{t}$ is defined as:

$$
G_{t}=R_{t+1}+\gamma R_{t+2}+\gamma^{2} R_{t+3}+\cdots=\sum_{k=0}^{\infty} \gamma^{k} R_{t+k+1}
$$

Markov Decision Process: In stochastic environments, modeling decision-making using a Markov Decision Process (MDP) is advantageous [16]. An MDP is a mathematical framework used to solve decision-making problems where outcomes are partly random and partly controlled by a decision-maker (agent) [17]. An MDP is defined by a finite, non-empty state space $S$ and a finite, non-empty action space $A$.

In a finite MDP, the random variables $R_{t}$ (reward function in time $t$ ) and $S_{t}$ (state space in time $t$, which is the set of all possible states the system can be in at that particular time step) follow discrete probability distributions that depend only on the previous state and action. Specifically, for particular values of these random variables, $s_{t} \in S$ and $r \in R$, there is a probability of observing these values at time $t$, given the preceding state $s_{t-1}$ and the action $a_{t-1}$. This probability is denoted as:

$$
p\left(s_{t}, r \mid s, a\right)=\operatorname{Pr}\left\{S_{t}=s_{t}, R_{t}=r \mid S_{t-1}=s, A_{t-1}=a\right\}
$$

This equation (2) defines the dynamics of the MDP, where $p$ is the transition and reward probability function. The function $P r$ describes the probability of transitioning to state $s_{t}$ and receiving reward $r$, given that the system was in state $s$ and action $a$ was taken.

An MDP is characterized by the environment's elements: state space $S$, action space $A$, reward function $R$, and discount factor $\gamma$, all interacting through the agent's decision-making process.

Value Function: The value function assesses the long-term desirability of states by predicting the expected cumulative reward starting from a given state $s$ while considering potential future rewards. It evaluates how advantageous it is for an agent to be in a particular state, given a policy $\pi$. The state-value function $v_{\pi}(s)$ represents the expected return starting from state $s$ and following the policy $\pi$. It is formally defined as:

$$
v_{\pi}(s)=\mathbb{E}_{\pi}\left[G_{t} \mid S_{t}=s\right]=\mathbb{E}_{\pi}\left[\sum_{k=0}^{\infty} \gamma^{k} R_{t+k+1} \mid S_{t}=s\right]
$$

In equation (3) $\mathbb{E}_{\pi}$ denotes the expectation taken under policy $\pi . S_{t}$ represents the state at time $t$, and $s$ is a possible state.

Policy-based: $\pi(a \mid s)$ is a mapping from states $s$ to probabilities of taking actions $a$. It determines the agent's behavior at any state, defining the likelihood of selecting each action. The action-value function $q_{\pi}(s, a)$ extends the value function to also consider specific actions in a state, where $A_{t}$ represents the action taken at time $t$ and $a$ is the action:

$$
q_{\pi}(s, a)=\mathbb{E}_{\pi}\left[G_{t} \mid S_{t}=s, A_{t}=a\right]
$$

The key difference is that the value function $v_{\pi}(s)$ considers the expected reward starting from a state $s$, while the action-value function $q_{\pi}(s, a)$ also takes into account the action $a$ chosen in that state.

Q-function: The Q-function (or Q-value) is used in RL to evaluate the expected return of taking a specific action in a particular state and then following a policy afterward. In simple terms, it helps the agent decide which action to take
to maximize future rewards:

$$
Q\left(s_{t}, a_{t}\right)=\mathbb{E}\left[R_{t} \mid s_{t}, a_{t}\right]
$$

The difference between MDP and Q-learning is that MDP defines the environment and the decision-making process for agents, while Q-learning is an algorithm used by the agent to learn the best actions to take within that environment by estimating the most effective Q-values. The mechanisms employed by the agent to make decisions involve the use of the Q-function, as utilized by [15] to estimate Q-values. Previous works relied on a tabular format for Q-learning, while with the rise of neural networks and deep learning, contemporary approaches have shifted away from this tabular representation. In the agent, the policy is designed to select actions that maximize the expected reward (or, in this case, minimize the average delay).

## A. MODELING AND RL TECHNIQUES (VALUE-BASED AND POLICY-BASED)

The similarities between value-based and policy-based algorithms lie in their shared goal of optimizing the policy to maximize expected rewards in RL. Both methods adapt the agent's behavior based on experience, refining decision-making over time calculating expected returns. In value-based methods, this process is achieved through value functions, specifically the state-value $v_{\pi}(s)$ or with the extended action-value $q_{\pi}(s, a)$. In contrast, policy-based methods directly optimize the policy (Policy() based on expected returns from the actions taken. Figure 1 illustrates the agent structure in the case of value-based methods for RL with the extended action value function.

![](https://cdn.mathpix.com/cropped/251c416f-5ccc-4032-9433-2d2686b2874d-04.jpg?height=650&width=712&top_left_y=1534&top_left_x=189)
FIGURE 1. Inside the agent in the case of value-based methods for RL.

Differences between these approaches are notable: Valuebased methods in RL focus on estimating the value of states or actions to derive a policy from these values. For example, Q-learning utilizes the action-value function $q_{\pi}(s, a)$ to determine the best action by selecting the one with the highest Q-value, often resulting in a greedy policy based on value estimates. Conversely, policy-based methods directly optimize the policy without relying on a value function, parameterizing the policy and employing techniques such as policy gradients to update parameters based on expected returns. This approach provides greater flexibility in continuous action spaces.

Regarding exploration versus exploitation, value-based methods typically use Q-values for exploration, which can sometimes lead to suboptimal strategies. Policy-based methods, however, more effectively balance exploration and exploitation by learning stochastic policies that introduce randomness in action selection. Additionally, value-based methods may face convergence issues, particularly in large state spaces, while policy-based methods generally exhibit more stable convergence properties when optimizing over continuous action spaces due to their ability to make direct updates based on performance feedback [15].

Deep Q-learning is an extension of the classic Q-learning algorithm, where a NN approximates the Q-value function $Q(s, a)$, which estimates the expected future rewards for each action $a$ in a given state $s$. This helps the algorithm handle large state and action spaces more effectively and the loss function for this Q-learning is:

$$
\text { Loss function }=r+\gamma \max (Q(s, a))-Q(s, a)
$$

[18] defined a Deep Q-learning method. In Deep Q-Networks (DQN), the algorithm learns a parameterized Q-function $Q(s, a ; \theta)$, where $\theta$ represents the weights of a DNN. The goal is to update the parameters $\theta$ such that the predicted Q-values are as close as possible to the true Q-values, following the Bellman equation:

$$
Q^{*}(s, a)=\mathbb{E}\left[R_{t+1}+\gamma \max _{a^{\prime}} Q^{*}\left(s_{t+1}, a^{\prime}\right) \mid s_{t}=s, a_{t}=a\right]
$$

Proximal Policy Optimization (PPO) is a policy-based RL algorithm that directly influences the policy. It was introduced by the OpenAI group in 2017 [19]. PPO is designed with three main goals in mind: simplicity of implementation, sample efficiency, and ease of tuning. A key feature of PPO is its clipping mechanism, which constrains updates to the policy by preventing large changes, ensuring stable learning. This clipping mechanism limits the ratio of the probabilities of taking actions under the new policy compared to the old policy.

The loss function associated with the clipping mechanism is shown in equation (8), which illustrates the difference between the old and new policies using a small hyperparameter, $\epsilon$, to define the clipping range. This loss function is expressed as:

$$
L_{\operatorname{clip}}(\theta)=\mathbb{E}\left[\min \left(r_{t}(\theta) \hat{A}_{t}, \operatorname{clip}\left(r_{t}(\theta), 1-\epsilon, 1+\epsilon\right) \hat{A}_{t}\right)\right]
$$

where:

$$
r_{t}(\theta)=\frac{\pi_{\theta}\left(a_{t} \mid s_{t}\right)}{\pi_{\theta_{\text {old }}}\left(a_{t} \mid s_{t}\right)}
$$

is the probability ratio of the new policy to the old policy, $\hat{A}_{t}$ is the estimated advantage at time $t$ (representing the difference between the expected return and the baseline return.), and $\epsilon$ is a small hyper-parameter defining the clipping range.

## B. DEEP REINFORCEMENT LEARNING

Traditional RL methods store state and action values in tabular formats, which becomes impractical for handling high-dimensional spaces. DRL addresses this limitation by leveraging deep neural networks to process complex data such as images, text, and other forms of observations, enabling more sophisticated state representations and improved decision-making. Recent advancements have accelerated the adoption of deep learning across various domains, including recommendation systems for traffic lights [20], traffic routing [21], and anomaly detection in traffic networks [22]. By integrating deep learning techniques, RL agents can make more adaptive and effective decisions in complex environments.

In many real-world scenarios, a single agent has only a limited view of the environment [23], which can restrict decisionmaking capabilities. Multi-agent deep reinforcement learning extends DRL by enabling multiple agents to collaborate, share observations, and learn collectively. This approach is essential in applications such as traffic management [24], where multiple agents work together to optimize traffic flow. Combining observations from multiple agents enhances decision-making, improves overall system performance, and provides a more comprehensive understanding of dynamic environments.

## III. RELATED WORKS

Previous works on traffic light optimization using RL differ in terms of the environment, the number of agents, reward structures, and algorithms employed. The section reviews some of these approaches. Reference [25] employed Multi-agent RL to address traffic congestion intelligently. Their approach avoided deep neural networks for decision-making due to the complexity arising from numerous features associated with each agent, instead adopting a broader method and utilizing multiple agents aimed to enhance decision-making effectiveness across the system. Their study examined a maximum of 16 intersections, each with four light-control phases. However, a notable limitation of this work is the absence of considerations for public transportation and pedestrian traffic, which are critical for comprehensive traffic management.

Similarly, [26] focused on using DRL techniques for adaptive traffic light control to reduce vehicle delays. By incorporating vehicle weight and size, their approach demonstrated scalability and real-time operation, achieving a reduction in average waiting time at a single intersection by up to 91.7\%. However, despite the promising results, the study's focus on a single intersection raises questions about its generalizability to larger traffic networks. Moreover, spatial effects on surrounding areas remain unexplored, which is critical for understanding the broader impact of traffic control strategies.

Building on the need to handle uncertainty inherent in traffic networks, [27] integrated RL with fuzzy logic to address fuzziness in the decision-making process. Replacing traditional neural network activation functions with fuzzy logic allowed the system to leverage the strengths of both methodologies. Their work evaluated multiple metrics, including traffic congestion, air pollution, and waiting time, but did not account for other essential aspects, such as the integration of public transport systems, which limits its realworld applicability.

To tackle the complexity of traffic environments, [28] proposed a deep RL model, the double dueling deep Q network (3DQN), with prioritized experience replay. This method utilized virtual images to divide intersections into grids and treated traffic light changes as actions in a high-dimensional Markov decision process. Although this innovative approach reduced average waiting time by 20\% in a simulated environment, its reliance on synthetic data and assumptions about actuated traffic lights pose challenges for real-world adoption.

Addressing the limitations of traditional state and reward designs, [29] emphasized the importance of coherent and simplified formulations for RL agents. Their use of the double deep Q-Network (DDQN) with prioritized experience replay showed improved training stability and policy optimization. However, the approach was tested only on simulated intersections with four lanes, raising concerns about its scalability and effectiveness in more complex, real-world scenarios. Nonetheless, the cost-effectiveness of their method offers potential advantages for practical deployment.

A multi-objective perspective was introduced by [30], who developed ATSC-SED, a DRL-based method aimed at optimizing safety, efficiency, and decarbonization at intersections. Using a dueling double deep Q network (D3QN) and a novel traffic state encoding method, the study demonstrated significant benefits in real-world settings, such as reduced $\mathrm{CO}_{2}$ emissions and improved adaptability to varying traffic conditions. Despite these advancements, the study's testing on a single intersection and exclusion of public transportation limits its generalizability.

Expanding on multi-agent systems, [31] employed a cooperative multi-agent deep Q-learning algorithm to mitigate traffic congestion across six simulated intersections. Their innovative reward system minimized the standard deviation of stopped vehicles at intersections, leading to significant improvements, including a 13\% reduction in travel time and 11\% reduction in fuel consumption. However, like many other studies, this work relied on simulated environments
and lacked considerations for public transport systems, underscoring a gap in sustainable urban mobility.

Table 1 compares the key differences across the studies in terms of state representation, number of intersections, reward criteria, consideration of public transport, and traffic cycle control methods.

## IV. PROPOSED SOLUTIONS

This section explores the use of DRL in TLP optimization by employing both single-agent and multi-agent approaches. The proposed architecture is outlined in Figure 2, illustrating the system's workflow.

Traffic data has been obtained from the [33] platform, which provides comprehensive geographical and trafficrelated data. In addition, digital twins, as described in [34], are utilized to define traffic scenarios and restrictions. These scenarios are customized based on the specific requirements of city governance, and key performance indicators (KPIs) are established to evaluate the effectiveness of the proposed methods.

This paper introduces three approaches for traffic light optimization: SADRL (Single-Agent Deep Reinforcement Learning), MADRL (Multi-Agent Deep Reinforcement Learning), and SMART (System for Managing Actuated and Real-Time Traffic).

Table 2 provides a comparative analysis of various methods based on multiple aspects relevant to traffic light control using reinforcement learning. In terms of type, methods are categorized into multi-agent and single-agent DRL, reflecting the number of agents interacting with the environment. Regarding system control, the classification includes fixedcycle control, where signal phases follow a predetermined schedule, and actuated control, which dynamically adjusts TLP based on real-time traffic conditions. The environment aspect considers scenarios ranging from stable urban areas to dynamic traffic simulations. In terms of reward, performance metrics include the average delay of vehicles and the number of halting cars, which serve as key indicators of traffic efficiency. Overall, Table 2 highlights the fundamental differences in RL configuration, traffic management strategies, and environmental settings, providing insights into the strengths and limitations of each approach.

Combining fixed-cycle and actuated approaches, we aim to balance efficiency and adaptability in optimizing urban traffic systems.

## A. FIXED-CYCLE CONTROL TRAFFIC LIGHT METHODS

1) SINGLE-AGENT DEEP REINFORCEMENT LEARNING ARCHITECTURE (SADRL)
In the SADRL approach, all traffic lights are treated by a single agent of the DRL framework. The primary goal is to minimize overall average delays across the traffic network. The results determine the green time during each phase for all traffic lights simultaneously. In this approach, the agent represents the TLP system, while the environment corresponds to the traffic infrastructure. This is the core concept of the SADRL approach (see Figure 3).

All intersections are defined within this framework, with traffic lights considered part of a centralized agent. The state of each intersection, including density, flow, velocity, and the current TLP, is collected. Since density and velocity remain constant on average, the objective is to determine the optimal management under the assumption that all traffic lights follow the same cycle throughout the hour. Consequently, continuous monitoring of all events is unnecessary, as the environment remains unchanged except for the green time. Once the rewards are calculated, all collected information is transmitted to the agent policy.

## a: ELEMENTS OF SADRL

Below are the key components of the SADRL architecture.

- Phase: represents the state of a traffic light, such as green or red. Each phase has a specified duration, and the agent determines the timing of these phases. In our case, the sum of the green and red times defines the phase, and the duration of all phases, which we call the cycle, is set to 60 seconds.
- Agent: represents all traffic lights as a single entity, aiming to minimize the average traffic delay by adjusting the green times across the entire network.
- Environment: consists of the traffic network, intersections, traffic signals, and vehicles. It provides the agent with the necessary information about traffic conditions.
- State: Observing the environment allows the agent to determine vehicle density, velocity, and the current green and red times for each TLP. The vehicle density, flow, and velocity in this work are the same for all cycles.
- Action: refers to the decision made by the agent regarding the green time duration of the traffic lights during each phase.
- Reward: The average delay across the network is considered a key metric for performance evaluation. The agent receives higher rewards for minimizing delays and optimizing traffic flow. To assess the system's performance, the average traffic delay is calculated for each cycle, serving as reward in the DRL training process. The calculation procedure is outlined in Algorithm 1:
- Policy: It is the determined strategy by which the agent decides the appropriate green time for each traffic light. It is continuously refined through interactions with the environment.
- Result:After one hour, all logs are stored and sorted based on rewards. The best reward contains the optimized green time for each traffic light, with each traffic light having its own green time. These final green times, derived from the Tmaster and synchronization phase, are then considered the outcome for the entire simulation period.
The system determines the optimal green light timing for each traffic light by analyzing the configurations that

TABLE 1. Comparative analysis of traffic light optimization studies, Nofl (Number of Intersection), PT (Public Transportation), Imp (Improvement in\%).
| Study | State | NofI | Reward | Cycle | KPI | Imp\% |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| [25] | Number of vehicles, waiting-time, queue length of each lane | 16 | Get the condition of traffic during $\Delta t$ | Actuated | Multi-agent broad RL for intelligent traffic light control, Total Training Time | 12.48 |
| [26] | Matrix representation with weighted vehicles | 1 | Waiting time in intersection | Actuated | Cumulative waiting time of vehicles | 91.7 |
| [27] | Fuzzy logic descriptions | 1 | Cumulative waiting time | Actuated | Total waiting time reduction, Cumulative delay minimization, Air pollution minimization | 44.4 |
| [28] | Image-based matrix for vehicle positions | 1 | Cumulative waiting time | Actuated | Minimizing cumulative waiting time | 25.7 |
| [29] | Number of vehicles, queue length, waiting time | 1 | Combination of multiple factors | Actuated | Mean Travel Time, Queue length, Waiting time | 45 |
| [30] | Cell occupancy matrix from sensors | 1 | Safety, efficiency, emissions | Actuated | Change in cumulative waiting time between cycles | 85.36 |
| [31] | Halting vehicle percentage | 6 | Minimize standard deviation of halting vehicles | Fixed | Mean Travel Time, Average Waiting Time, CO2 Emissions | 15.7 |
| [32] | Speed and acceleration of CAVs | 48 | minimizing queue lengths | Actuated | Mean Travel Time, Queue length | 26.7 |


TABLE 2. Comparison of approaches for traffic light optimization.
| Method | Type | System Control | Environment | Reward |
| :--- | :--- | :--- | :--- | :--- |
| SADRL | SingleAgent | Fixedcycle | Scenario of stable city area | Average Delay cars |
| MADRL | MultiAgent | Fixedcycle | Scenario of stable city area | Average Delay cars |
| SMART | MultiAgent | Actuated | Dynamic simulation of city behavior | Number of Halting Cars |


```
Algorithm 1 Calculate Average Traffic Delay
    Input: Total cycle time \(T_{\text {cycle }}\), Green time \(T_{\text {green }}\),
            Average Vehicle flow rate \(F_{\text {vehicle }}\), Average
            Vehicle density \(D_{\text {vehicle }}\), Average velocity \(V_{\text {avg }}\)
    Output: Average traffic delay at the traffic light
            intersection
    green_ratio ← \(T_{\text {green }} / T_{\text {cycle }} / \star\) Proportion of
        green time in the cycle */
    saturation_flow ← \(F_{\text {vehicle }} /\left(D_{\text {vehicle }} \cdot V_{\text {avg }}\right)\)
        /* Calculate the saturation flow
        rate */
    avg_delay \(\leftarrow \frac{T_{\text {cycle }} \cdot(1-\text { green_ratio })^{2}}{2 \cdot(1-\text { green_ratio } \cdot \text { saturation_flow }))}\)
        /* Compute average delay based on
        green time and flow rate */
    return avg_delay
```

mathematically as:

$$
T_{i}=\max \left(T_{(i, 1)}, T_{(i, 2)}\right)
$$

In this, $T_{(i, x)}$ represents the same direction but different roads.

$$
T_{\mathrm{master}}=\frac{1}{n} \sum_{i=1}^{n} T_{i}
$$

This averaging process effectively synchronizes the cycle length across the entire network. Further details on the synchronization mechanism are provided at the end of this section.

- TLP: defines the timing of each traffic light (green, yellow, red) at each intersection. The agent's goal is to optimize the TLP to improve traffic flow. After synchronization, the new green times in the phase are converted into the TLP.

This method offers several advantages, such as treating all traffic lights as a single agent, simplifying the entire process, and eliminating the need for interactions between traffic lights. Traffic lights are considered actuated, and the final result is converted into a TLP, making it practical for fixed-cycle control. This approach ensures that no hardware upgrades are required.

## 2) SYNCHRONIZATION

A synchronization mechanism is incorporated to ensure seamless coordination and consistent updates between these approaches. Once the TLP has been determined, synchronization is achieved using Equation (11), aligning the TLP with the critical directions specified by the government regulations. Distances $d$ between intersections are measured, and the mean velocity $v$ is used to compute the differential timing $t$, facilitating smooth transitions across the network.

The system goes beyond just defining the TLP. After deriving the TLP, synchronization is applied using Equation (11) to align all signals with key directions established by regulations. By measuring the distances $d$ between intersections

![](https://cdn.mathpix.com/cropped/251c416f-5ccc-4032-9433-2d2686b2874d-08.jpg?height=765&width=1546&top_left_y=242&top_left_x=221)
FIGURE 2. Work flow for traffic signal optimization.

![](https://cdn.mathpix.com/cropped/251c416f-5ccc-4032-9433-2d2686b2874d-08.jpg?height=763&width=1345&top_left_y=1124&top_left_x=331)
FIGURE 3. Single-agent reinforcement learning.

and incorporating the mean velocity $v$, the system calculates the differential timing $t$ to ensure a well-coordinated traffic flow.

$$
t=\frac{d}{v}
$$

Finally, the primary performance metric, Mean Travel Time (MTT), is calculated based on simulation results, reflecting the efficiency of the proposed and baseline traffic signal control methods. This architecture provides a comprehensive framework for optimizing and evaluating traffic light management systems by integrating multi-source traffic data, advanced RL-based methods, and robust simulation tools.

The final result is a new TLP for all traffic lights, structured as a dictionary. The current status and rewards are logged in a file. It is then verified that the simulation time remains within 3600 seconds, as the scenario runs for one hour. This consideration assumes a stable environment, while in reality, flow, density, and velocity vary. The scenario includes vehicle injections in specific directions, causing fluctuations in traffic conditions. The environment does not remain identical in every cycle, requiring a simulator to estimate actual behavior. The program feeds the injection data, and the selected simulation tool, SUMO, records the trajectory of each vehicle over time. This approach makes it possible to determine the actual number of stopped vehicles. To strengthen the analysis,
the experiment runs for one hour, focusing on a single cycle within that period.

Once all time steps are completed, the log file is sorted according to rewards, with the best reward (the minimum average delay) prioritized. This optimized TLP is then sent to the synchronization module. The final result remains a TLP, and to evaluate the MTT as a KPI, the TLP is integrated into the map.net.xml file. Finally, the SUMO configuration file (sumocfg) is run to obtain the Tripinfo results for this scenario.

## 3) MULTI-AGENT DEEP REINFORCEMENT LEARNING ARCHITECTURE (MADRL)

In this architecture, each traffic light is operated by an independent agent, forming a multi-agent system where each agent corresponds to a traffic light within the selected area. Each intersection functions autonomously by transmitting its local state-such as traffic density, TLP, and vehicle flow- along with its corresponding reward to the system based on the specific traffic conditions of that intersection. Using this localized information, each traffic light determines the optimal green time for the next cycle and applies this action to the environment.

The environment is considered stable, with traffic density, flow, and velocity assumed to remain at average values. In reality, traffic conditions fluctuate at every time step, resulting in varying states. The scenario assumes identical data at each stage, simplifying the evaluation process while still allowing for meaningful performance assessment.

To analyze this model in more depth, Figure 4 illustrates the framework. The system collects observations and rewards from the local environment and updates each agent's policy accordingly. Once all traffic light cycles are completed, the results are processed to determine the most effective green time allocations.

The figure highlights the same intersection in different phases. The number of halted vehicles remains unchanged across all phases, with the only variation being the green time distribution.

## a: ELEMENTS OF MADRL

The phase in this architecture follows the same structure as the SADRL approach, and the method for determining the optimal results and creating the new TLP remains identical to SADRL.

- Agent: Each traffic light is operated by an independent agent, creating a multi-agent system where each agent corresponds to a traffic light within the selected area. Whether it is a slave or master traffic light, each of them is defined as an agent.
- Environment: The environments contain several intersections and observe them.
- observation: Each intersection operates autonomously by sending its local states, such as traffic density, TLP, and vehicle flow, and sends it to the agent. All factorsexcept TLP are considered as average values in each direction
- Reward: Each intersection sends a reward locally, which is calculated based on Algorithm 1
- Action: The agent at each traffic light determines the optimal green time for the next cycle and joins all the green time to send it to the environment.
- Result: The results of the MADRL approach, including both the normal and adjusted formats, can be converted into fixed-cycle systems. This conversion is driven by practical considerations, such as compatibility with existing infrastructure and the need to manage large urban areas.

The updated TLP is tested with various DRL techniques, including DQN and PPO, in both single-agent and multiagent configurations. These experiments aim to assess the system's ability to reduce average delays and enhance overall traffic flow efficiency.

## B. ACTUATED CONTROL TRAFFIC LIGHT METHOD

1) MULTI-AGENT DEEP REINFORCEMENT LEARNING ACTUATED TRAFFIC LIGHTS (SMART)
This approach involves the dynamic simulation of city traffic behavior, where actuated traffic lights function as independent agents within the environment. The system operates as a multi-agent framework, allowing each traffic light to make autonomous decisions while maintaining coordination across the broader traffic network. By adapting to varying conditions at different intersections, this decentralized approach effectively manages dynamic and localized traffic patterns.

The reward mechanism is based on the number of halted cars, with observations collected throughout different traffic phases to reflect fluctuations in vehicle stoppages. Over a simulation period of 3600 seconds, the system optimizes traffic flow by dynamically adjusting green times in response to real-time data. By the end of the process, all vehicles have cleared the environment, and trip information is generated to evaluate the KPI. This method is particularly effective in scenarios where centralized control struggles to respond quickly to local changes or becomes computationally prohibitive in large-scale networks. The overall objective is to balance traffic efficiency at individual intersections while improving network-wide performance. Figure 5 illustrates this approach.

## a: ELEMENTS OF SMART

The elements of SMART are outlined as follows:

- Agent: In this approach, a multi-agent system is defined, with each traffic light acting as an independent agent. These agents are actuated and change their green time in each cycle.
- Environment: A distinguishing feature of this method is how the environment is defined. The code connects to the SUMO simulation via the TraCI (Traffic Control

![](https://cdn.mathpix.com/cropped/251c416f-5ccc-4032-9433-2d2686b2874d-10.jpg?height=673&width=1317&top_left_y=232&top_left_x=340)
FIGURE 4. Multi-agent reinforcement learning.

![](https://cdn.mathpix.com/cropped/251c416f-5ccc-4032-9433-2d2686b2874d-10.jpg?height=767&width=1300&top_left_y=990&top_left_x=348)
FIGURE 5. Multi-agent deep reinforcement learning actuated traffic lights.

Interface) protocol, enabling interaction with the simulation.

- RL Policy: In SMART, DQN is used as the primary method, and the corresponding policy is learned over time based on the observed traffic conditions.
- Constraint-Driven Policy: Since synchronization cannot be applied after the TLP is determined, a policy is introduced to handle this. For a 60-second phase, the policies are set based on the distance to each traffic light. Therefore, in this part, the minimum and maximum time of every traffic light determine
- Action: The action refers to the green time in each phase, which may differ from one phase to another. For example, the green time in the previous 60-second phase could be 30 seconds, but it may change to 35 seconds based on the reward received.
-- Green Time Calculation: For each traffic light, the number of halted cars is retrieved, and the green time is calculated as a fraction of the total halted cars, ensuring that it is proportional to the demand at that intersection. If no cars are halted, the green time defaults to a predefined minimum value. This minimum value is determined based on the Constraint-Driven policy and is set to $\Delta t$ to maintain synchronization with the policies. The value of $\Delta t$ is derived from Equation (11).
- Observation: Each traffic light provides an observation that includes the vehicle count (the number of vehicles halted at the traffic light), the average speed of vehicles around the traffic light, and the current state of the traffic light (such as Green or Red time in seconds). This observation is made once in each phase.

- Reward: The reward structure is based on the number of halted cars at each traffic light. The system penalizes congestion by assigning negative rewards proportional to the number of halted cars. The reward function aims to minimize halted cars, thus reducing congestion.
- Result: The final result is the trip information generated by SUMO. The tripinfo file in a SUMO simulation provides detailed data about the trips made by vehicles, including Arrival Time, Departure Time, Travel Distance, Wait Time, and CO2 Emissions. However, for this study, the focus is on the duration time, specifically the MTT, which is used as the KPI. This file is updated after each iteration to log the results. An iteration refers to one complete cycle of training and updating the reinforcement learning model, including policy adjustments and traffic light control updates.

## V. EXPERIMENTAL RESULTS

To address the limitations identified, a novel approach using DRL is proposed, incorporating various DRL techniques and applied to real-world traffic data.

## A. DATASET

Traffic data from Florence is collected every 10 minutes via the [33] platform, which aggregates inputs from various sensors to provide real-time metrics, such as traffic density and average speed, across the city. Using Traffic Flow Reconstruction (TFR) [35] and [36], the platform estimates both real-time and typical time trend (TTT) [37] data for each road segment, offering a comprehensive view of urban traffic conditions. This data aids in identifying high-congestion zones and informs the development of TLPs. The case study area in Florence covers a critical area with high traffic flow due to tram lines, a train station, university campuses, and the city's largest hospital (see Figure 6)

![](https://cdn.mathpix.com/cropped/251c416f-5ccc-4032-9433-2d2686b2874d-11.jpg?height=593&width=839&top_left_y=1731&top_left_x=125)
FIGURE 6. Florence, Italy-study area define every direction.

Florence's critical transport area, which includes tram lines, a train station, and major intersections containing 19 traffic lights, provides practical insights into the

TABLE 3. Vehicle counts per hour (VPH) for different routes.
| Route | VPH -x1 | VPH -x1.5 | VPH -x2 |
| :--- | :--- | :--- | :--- |
| N | 189 | 283.5 | 378 |
| S | 236 | 354 | 472 |
| M | 384 | 576 | 768 |
| H | 48 | 72 | 96 |
| B | 494 | 741 | 988 |
| Q | 23 | 34.5 | 46 |
| D | 281 | 421.5 | 562 |
| L | 179 | 268.5 | 358 |
| O | 180 | 270 | 360 |
| I | 61 | 91.5 | 122 |
| C | 316 | 474 | 632 |
| A | 27 | 40.5 | 54 |
| E | 408 | 612 | 816 |
| Costanza | 12 | 18 | 24 |
| Careggi | 12 | 18 | 24 |


effectiveness of the proposed control system. The solutions proposed in this research develop an intelligent traffic light control system using DRL techniques, focusing on the scalability, cost-effectiveness, and fair integration of public transportation systems, particularly tramways, within urban traffic management. The proposed system aims to effectively manage numerous intersections without the need for costly hardware while prioritizing public transport users.

## B. TRAFFIC LOAD

The experiment focuses on average delay times under three traffic conditions: normal, medium, and heavy. Table 3 provides the vehicle counts per hour (VPH) for each route, representing the variation in traffic flow from light (x1) to heavy (x2). This setup offers insights into how each strategy performs across varying congestion levels, with the proposed DRL-based system expected to minimize delays through intelligent, adaptive adjustments.

## C. PLACEMENT OF TRAFFIC LIGHTS

The placement of traffic lights is a crucial aspect of this experiment. Two distinct methodologies are employed, based on the priority assigned to public transportation, such as trams and BRTS systems. When all intersections, including tram crossings, are incorporated into the same traffic panel without prioritization, the configuration is termed Normal. However, When traffic lights are installed for trams and priority is assigned, meaning a green light is consistently displayed upon their approach, the method is designated the Adjusted method. It is expected that wasted tram time will be reduced by using the Adjusted method.

## D. KPI

To assess the effectiveness of the proposed traffic light control method, MTT was selected as the primary performance metric. MTT was calculated by measuring the travel time of each vehicle over one hour and then averaging these individual travel times. This calculation was performed separately for each direction within the map, considering all trips in each respective direction. According to the SUMO
documentation [7], MTT is defined as the MTT of all vehicles that exited the simulation between the previous and the reported time step. If no vehicles exited the simulation during a given interval, SUMO reports an MTT value of -1. This approach can be interpreted in terms of fairness when considering all traffic directions. The impact of tram prioritization on other vehicles can be assessed by examining the MTT across the tram directions. Furthermore, the degree of tram priority is directly reflected in the MTT values for the different directions; lower MTT for trams indicates higher priority. Finally, comparing the MTT values across different strategies allows for an evaluation of cost-effectiveness.

## E. RELATED WORK FOR COMPARATIVE ANALYSIS

To evaluate the effectiveness of the proposed approach, a comprehensive comparative analysis was conducted. The proposed method was benchmarked against several established traffic control strategies, providing a robust assessment of its performance. Specifically, the following comparisons were made:

1) MaMoTLO: The proposed method was compared against the MaMoTLO framework [6]. From this framework, the two best-performing methods were selected and adapted to align with the specific requirements of the problem being addressed. MaMoTLO is designed to mitigate congestion in areas with significant tramway traffic by prioritizing tram schedules while aiming to minimize stops, travel times, and delays for all vehicles. Its sub-method, 4TWD-NTNS-MWD, optimizes four traffic directions (North, Down, Middle, and Across - represented as N, D, M, and A, respectively) with two key variations:
    - 4TWD-NTNS-MWD-A: This variation dynamically adjusts light cycles in real-time to prioritize tramways.
    - 4TWD-NTNS-MWD-A-P: This variation combines real-time adjustments with a penalty constraint to ensure safe tramway crossing intervals within pre-planned cycles. Both variations within MaMoTLO emphasize coordinated timing and tramway efficiency.
2) Webster's Method: A comparison was also performed against Webster's method [38]. This traditional approach calculates green light durations at intersections based on factors such as traffic flow, cycle time, and lost time. It allocates green time proportionally to traffic volume and incorporates post-synchronization to coordinate traffic lights across intersections. While effective in basic scenarios, Webster's method often struggles with the complexities of real-world traffic conditions and public transportation priorities. For this comparison, Webster's method was adapted to prioritize tramway arrival demands.
3) SUMO Actuated Control: Finally, the proposed method was benchmarked against a simulation-based

## F. ANALYSIS OF RESULTS

The comparative analysis of the traffic signal control strategies demonstrates significant variations in performance across the tested methods. The results are summarized in Table 4 (Traffic load 1 = normal), Table 5 (Traffic load 1.5 = moderated), and Table 6 (Traffic load $2=$ heavy), highlighting key findings for each method. The results presented highlight the comparative performance of various traffic light control strategies under different traffic conditions.

SMART A demonstrates strong performance in terms of fairness, exhibiting the best overall MTT across all directions for Load 1 and Load 1.5. Specifically, it achieves the lowest MTT in most directions at Load 1.5 and near-optimal results in the remaining directions. While SMART A's performance at Load 2 is also competitive, its advantage is less pronounced. However, it's clear that SMART A effectively prioritizes tram traffic. A primary limitation of the SMART A method is its computational cost. The real-time, actuated nature of this method results in significant runtime and processing demands, leading to increased hardware costs. Therefore, while SMART A offers excellent traffic management, its practical implementation is constrained by these computational and hardware considerations.With normal traffic load, the simulation requires over 24 hours of computing to generate results for a single hour, making the outcomes hard to explain.

Traditional baseline methods, such as Webster and Adjusted Webster, consistently underperform, particularly under higher traffic loads like Traffic Load 2. Webster's approach exhibits the highest MTT, with severe delays in directions experiencing high demand, such as Direction D, which includes tramway traffic. With TTM values exceeding 7500 seconds under heavy congestion, Webster is the least effective method tested. Adjusted Webster offers slight improvements, with reduced MTT in certain directions (e.g., Direction N), but overall, it remains suboptimal compared to modern techniques like RL or genetic algorithms. These findings highlight the limitations of traditional methods in adapting to varying traffic conditions and underscore the necessity for dynamic and adaptive control strategies.

SUMO-based actuated models perform well under moderate traffic conditions, such as Traffic Load 1.5, with competitive MTT values. However, their effectiveness diminishes significantly under heavy traffic loads like Traffic Load 2.

TABLE 4. Comparison of models on traffic load and MTT metrics (TL = Traffic light, all = sum of TTM in all directions, MADRL-FC = Multi-agent deep reinforcement learning fixed cycle, MADRL-FC = Single-agent deep reinforcement learning fixed cycle, A = adjusted, SUMO = SUMO environment).
| Model | TL | all | dir_N | dir_M | dir_A | dir_D | Careggi | Costanza |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| 4TWD-NTNS-MWD-A | 1 | 3013.85 | 176.93 | 233.75 | 194.46 | 237.65 | 436.00 | 427.00 |
| 4TWD-NTNS-MWD-P-A | 1 | 3013.85 | 176.93 | 233.75 | 194.46 | 237.65 | 436.00 | 427.00 |
| SUMO Actuated | 1 | 2935.41 | 249.60 | 209.77 | 202.42 | 270.86 | 486.73 | 478.36 |
| Webster | 1 | 5188.87 | 211.66 | 242.32 | 205.46 | 562.31 | 984.00 | 427.00 |
| Webster A | 1 | 2968.90 | 183.50 | 242.67 | 201.27 | 251.76 | 482.27 | 427.00 |
| SARL-FC DQN | 1 | 2834.93 | 206.68 | 244.78 | 199.21 | 243.26 | 486.72 | 485.00 |
| SARL-FC DQN A | 1 | 2760.12 | 206.35 | 244.63 | 198.00 | 244.76 | 436.00 | 427.00 |
| MADRL-FC DQN | 1 | 3089.20 | 188.29 | 220.91 | 205.07 | 248.06 | 485.00 | 445.00 |
| MADRL-FC DQN A | 1 | 2983.69 | 189.11 | 220.70 | 187.00 | 248.79 | 436.00 | 427.00 |
| MARL-FC PPO | 1 | 2910.76 | 200.38 | 235.41 | 198.14 | 237.78 | 547.00 | 445.00 |
| MARL-FC PPO A | 1 | 2855.12 | 200.93 | 235.53 | 196.39 | 237.97 | 436.00 | 427.00 |
| SMART A | 1 | 2599.13 | 182.14 | 200 | 188.28 | 235.11 | 436.00 | 427.00 |


TABLE 5. Comparison of models on traffic load 1.5 and MTT Metrics (TL = Traffic light, all = sum of TTM in all directions, MADRL-FC = Multi-agent deep reinforcement learning fixed cycle, SADRL-FC = Single-agent deep reinforcement learning fixed cycle, A = adjusted, SUMO = SUMO environment).
| Model | TL | all | dir_N | dir_M | dir_A | dir_D | Careggi | Costanza |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| 4TWD-NTNS-MWD-A | 1.5 | 3242.71 | 178.33 | 243.28 | 195.79 | 338.94 | 436.00 | 427.00 |
| 4TWD-NTNS-MWD-P-A | 1.5 | 3242.71 | 178.33 | 243.28 | 195.79 | 338.94 | 436.00 | 427.00 |
| SUMO Actuated | 1.5 | 3409.13 | 280.09 | 515.34 | 200.66 | 288.34 | 497.54 | 499.81 |
| Webster | 1.5 | 6474.95 | 465.45 | 441.93 | 210.50 | 708.77 | 1379.25 | 493.87 |
| Webster-A | 1.5 | 4035.08 | 195.82 | 441.09 | 205.66 | 568.17 | 463.87 | 447.06 |
| SADRL-FC DQN | 1.5 | 3189.84 | 218.33 | 261.84 | 199.04 | 255.70 | 485.00 | 468.33 |
| SADRL-FC DQN A | 1.5 | 3245.49 | 219.00 | 264.05 | 196.02 | 334.58 | 442.00 | 431.00 |
| MADRL-FC DQN | 1.5 | 3560.40 | 200.79 | 229.48 | 266.21 | 285.35 | 485.00 | 465.00 |
| MADRL-FC DQN A | 1.5 | 3334.88 | 201.43 | 229.66 | 185.20 | 299.05 | 443.00 | 429.00 |
| MADRL-FC PPO | 1.5 | 3399.51 | 213.36 | 243.57 | 200.31 | 259.13 | 547.00 | 474.66 |
| MADRL-FC PPO A | 1.5 | 3229.54 | 213.25 | 243.75 | 195.88 | 262.00 | 436.00 | 427.00 |
| SMART A | 1.5 | 2727.58 | 187.65 | 228.05 | 187.42 | 255.23 | 438.14 | 429.27 |


TABLE 6. Comparison of Models on traffic load 2 and MTT metrics (TL = Traffic light, all = sum of TTM in all directions, MADRL-FC = Multi-agent deep reinforcement learning fixed cycle, SADRL-FC = Single-agent deep reinforcement learning fixed cycle, A = adjusted, SUMO = SUMO environment).
| Model | TL | all | dir_N | dir_M | dir_A | dir_D | Careggi | Costanza |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| 4TWD-NTNS-MWD-A | 2 | 3457.86 | 180.00 | 252.87 | 197.31 | 475.32 | 456.27 | 434.90 |
| 4TWD-NTNS-MWD-P-A | 2 | 3457.86 | 180.00 | 252.87 | 197.31 | 475.32 | 456.27 | 434.90 |
| SUMO Actuated | 2 | 4666.32 | 397.87 | 1042.05 | 270.76 | 493.21 | 518.27 | 498.54 |
| Webster | 2 | 7636.76 | 558.14 | 456.13 | 528.65 | 729.81 | 1584.25 | 528.90 |
| Webster Adjusted | 2 | 4751.50 | 203.86 | 455.78 | 564.10 | 608.51 | 466.71 | 445.00 |
| SADRL-FC DQN | 2 | 3656.22 | 225.93 | 274.89 | 203.43 | 406.60 | 515.33 | 460.00 |
| SADRL-FC DQN A | 2 | 3490.87 | 226.66 | 275.64 | 200.24 | 492.18 | 442.42 | 435.00 |
| MADRL-FC DQN | 2 | 3958.24 | 207.49 | 238.86 | 444.63 | 285.28 | 460.00 | 486.00 |
| MADRL-FC DQN A | 2 | 3406.70 | 207.66 | 238.93 | 186.29 | 298.81 | 448.00 | 432.00 |
| MADRL-FC PPO | 2 | 3449.16 | 220.05 | 253.77 | 204.16 | 272.75 | 534.50 | 460.00 |
| MADRL-FC PPO A | 2 | 3301.19 | 222.51 | 253.22 | 199.40 | 273.00 | 439.00 | 427.00 |
| SMART A | 2 | 3443.96 | 271.39 | 421.68 | 208.92 | 485.12 | 439.00 | 435 |


Genetic algorithm approaches, exemplified by the 4TWDNTNS-MWD-A and 4TWD-NTNS-MWD-P-A models, which exhibit identical performance, demonstrate consistently strong results across all traffic loads. At Traffic Load 1.5, these methods maintain low MTT values, with directional MTTs consistently outperforming those of SUMO-based and Webster methods. Even under heavy traffic conditions (Traffic Load 2), these models effectively manage congestion and maintain competitive MTT values. Furthermore, these genetic algorithm-based approaches excel in ensuring fairness, promoting balanced traffic flow across all directions, including critical areas such as Careggi and Costanza. This inherent fairness, coupled with their adaptability to varying traffic conditions, makes genetic algorithms a reliable choice for traffic signal optimization.

At Load 1, the SARL-FC DQN method, in both adjusted and standard configurations, achieves near-optimal overall performance, exhibiting a low MTT across all directions and indicating smooth traffic flow. At Load 1.5, the performance of both configurations remains good, though not exceptional.

However, at Load 2, the aggregate MTT increases substantially, particularly for the normal configuration, indicating a significant degradation in performance under heavy traffic conditions.

Among the DRL methods demonstrating cost-effective performance in terms of both time and hardware under normal traffic conditions (Traffic Load 1), SARL-FC achieves the lowest overall MTT. Under moderate traffic (Traffic Load 1.5), the adjusted MADRL-FC PPO method performs exceptionally well. In heavy traffic scenarios (Traffic Load 2), MADRL-FC models excel, with the adjusted MADRL-FC PPO configuration exhibiting the best performance. This suggests that policy-based methods (PPO) are more effective in moderate and heavy traffic, while value-function-based methods (DQN) achieve better results under normal traffic conditions.

Table 6 shows the performance of the models under heavy traffic conditions, where the traffic load is twice the expected norm ( $100 \%$ increase). As seen in the results, the RL-fixed cycle models, particularly those using PPO, performed better in adapting to this increased load, showing improvements in overall traffic flow and fairness across different directions. As shown in the table 6, the RL-fixed cycle (RL-FC) models using PPO exhibit the lowest sum of TTM values across all directions, achieving efficient traffic flow even under heavy loads. Specific improvements are noted in direction D, with significant reductions in waiting times compared to traditional models. In contrast, Webster displays the highest delays, particularly in Careggi and Costanza, emphasizing the advantage of adaptive RL approaches over fixed-cycle methods.

## VI. CONCLUSION

Urban traffic congestion continues to grow, and DRL-based traffic light control strategies offer solutions to the limitations of traditional fixed-cycle methods. Conventional approaches, including Webster's method and SUMO's actuated control, lack adaptability to real-time traffic conditions, fail to integrate public transportation and struggle with scalability. The proposed DRL-based solutions SADRL, (MADRL, and the actuated SMART system-offer adaptive, efficient, and cost-effective alternatives. SADRL centralizes decisionmaking, MADRL decentralizes control across individual intersections, and SMART dynamically adjusts signals based on real-time conditions, making it the most responsive system.

The validation process involved simulations using real-world traffic data from Florence, Italy, collected via the Snap4City platform. Traffic conditions were analyzed across normal, medium, and heavy congestion scenarios, with MTT serving as the primary performance metric. DRL-based methods outperformed traditional approaches, particularly under heavy traffic conditions, where MADRL with PPO showed strong adaptability, and SMART demonstrated superior real-time responsiveness. Benchmarking against genetic algorithm-based MaMoTLO, Webster's method, and SUMO's built-in actuated control confirmed that the DRL-based models improved traffic flow and fairness, especially by prioritizing public transportation.

Regarding implementation, SADRL and MADRL were trained using DQN and PPO to optimize TLP. SMART, which integrates SUMO's Traci protocol, operates in realtime, dynamically adjusting green times to minimize halted vehicles. Fixed-cycle models (SADRL and MADRL) were designed for cost-effective deployment, requiring no additional hardware, whereas SMART, while more computationally expensive, delivered the best overall performance. The study highlights the scalability potential of MADRL and SMART, with decentralized control proving more effective in managing multiple intersections.

The experimental validation demonstrated that DRL-based traffic light control significantly reduces congestion and travel time while ensuring fairness. Under real-world conditions, SMART A consistently provided the lowest MTT and best tram prioritization, whereas MADRL's adjusted configurations excelled under high traffic loads. Future research could enhance scalability, refine real-time synchronization mechanisms, and explore hybrid models combining fixed-cycle efficiency with actuated control adaptability. These findings reinforce DRL's potential to revolutionize intelligent traffic management and contribute to more efficient urban mobility solutions.

## ACKNOWLEDGMENT

A special thanks to the many users and developers working on the Snap4City platforms. Snap4City (https://www.snap4city.org), and Km4City are open technologies of DISIT Laboratory (https://www.disit.org).

## REFERENCES

[1] INRIX. (2025). Inrix: Traffic, Road and Driving Conditions. Accessed: Jan. 16, 2025. [Online]. Available: https://inrix.com/
[2] M. Eom and B.-I. Kim, "The traffic signal control problem for intersections: A review," Eur. Transp. Res. Rev., vol. 12, no. 1, pp. 1-20, Dec. 2020.
[3] P. Coll, P. Factorovich, I. Loiseau, and R. Gómez, "A linear programming approach for adaptive synchronization of traffic signals," Int. Trans. Oper. Res., vol. 20, no. 5, pp. 667-679, Sep. 2013.
[4] Y. Gong, S. Zhong, S. Zhao, F. Xiao, W. Wang, and Y. Jiang, "Optimizing green splits in high-dimensional traffic signal control with trust region Bayesian optimization," Computer-Aided Civil Infrastructure Eng., vol. 40, no. 6, pp. 741-763, Feb. 2025.
[5] T. İnağ and M. Arıkan, "A fuzzy based intelligent traffic light control (ITLC) method: An implementation in Ankara city," Bitlis Eren Universitesi Fen Bilimleri Dergisi, vol. 13, no. 1, pp. 292-306, Mar. 2024.
[6] S. Bilotta, Z. Fereidooni, L. A. Ipsaro Palesi, and P. Nesi, "Macroscopic GA-based multi-objective traffic light optimization prioritizing tramways," Appl. Soft Comput., vol. 178, Jun. 2025, Art. no. 113269.
[7] Simulation Output Summary-Sumo. Accessed: Jun. 17, 2025. [Online]. Available: https://sumo.dlr.de/
[8] S. Deshmukh, A. Parwekar, B. Danej, N. Chavhan, R. Agrawal, and C. Dhule, "Machine learning algorithm comparison for traffic signal: A design approach," in Proc. 8th Int. Conf. Commun. Electron. Syst. (ICCES), Jun. 2023, pp. 1107-1114.
[9] A. Kusari, P. Li, H. Yang, N. Punshi, M. Rasulis, S. Bogard, and D. J. LeBlanc, "Enhancing SUMO simulator for simulation based testing and validation of autonomous vehicles," in Proc. IEEE Intell. Vehicles Symp. (IV), Jun. 2022, pp. 829-835.

[10] S. Araghi, A. Khosravi, and D. Creighton, "A review on computational intelligence methods for controlling traffic signal timing," Expert Syst. Appl., vol. 42, no. 3, pp. 1538-1550, Feb. 2015.
[11] Q. He, K. L. Head, and J. Ding, "Multi-modal traffic signal control with priority, signal actuation and coordination," Transp. Res. C, Emerg. Technol., vol. 46, pp. 65-82, Sep. 2014.
[12] S. E. Li, Reinforcement Learning for Sequential Decision and Optimal Control. Springer, 2023, doi: 10.1007/978-981-19-7784-8.
[13] S. K. Jayaweera, "Markov decision processes," in Signal Processing for Cognitive Radios. Wiley, 2015, pp. 207-268, doi: 10.1002/9781118824818.
[14] K. Arulkumaran, M. P. Deisenroth, M. Brundage, and A. A. Bharath, "Deep reinforcement learning: A brief survey," IEEE Signal Process. Mag., vol. 34, no. 6, pp. 26-38, Nov. 2017.
[15] R. S. Sutton and A. G. Barto, "Reinforcement learning: An introduction," in A Bradford Book. MIT PRESS, 2018.
[16] C. Szepesvári, Algorithms for Reinforcement Learning. Cham, Switzerland: Springer, 2022.
[17] N. Kumar, E. Derman, M. Geist, K. Y. Levy, and S. Mannor, "Policy gradient for rectangular robust Markov decision processes," in Proc. Adv. Neural Inf. Process. Syst., Jan. 2023, pp. 59477-59501.
[18] V. Mnih, K. Kavukcuoglu, D. Silver, A. A. Rusu, J. Veness, M. G. Bellemare, A. Graves, M. Riedmiller, A. K. Fidjeland, G. Ostrovski, S. Petersen, C. Beattie, A. Sadik, I. Antonoglou, H. King, D. Kumaran, D. Wierstra, S. Legg, and D. Hassabis, "Human-level control through deep reinforcement learning," Nature, vol. 518, no. 7540, pp. 529-533, Sep. 2018.
[19] J. Schulman, F. Wolski, P. Dhariwal, A. Radford, and O. Klimov, "Proximal policy optimization algorithms," 2017, arXiv:1707.06347.
[20] A. Sarker, H. Shen, and K. Kowsari, "A data-driven reinforcement learning based multi-objective route recommendation system," in Proc. IEEE 17th Int. Conf. Mobile Ad Hoc Sensor Syst. (MASS), Dec. 2020, pp. 103-111.
[21] A. Mushtaq, I. U. Haq, M. U. Imtiaz, A. Khan, and O. Shafiq, "Traffic flow management of autonomous vehicles using deep reinforcement learning and smart rerouting," IEEE Access, vol. 9, pp. 51005-51019, 2021.
[22] S. Dong, Y. Xia, and T. Wang, "Network abnormal traffic detection framework based on deep reinforcement learning," IEEE Wireless Commun., vol. 31, no. 3, pp. 185-193, Jun. 2024.
[23] C. Zhu, M. Dastani, and S. Wang, "A survey of multi-agent deep reinforcement learning with communication," Auto. Agents Multi-Agent Syst., vol. 38, no. 1, pp. 1-24, Jun. 2024, doi: 10.1007/s10458-023-09633-6.
[24] Y. Pan, J. Lei, and P. Yi, "Heterogeneous multi-agent reinforcement learning based on adaptive curiosity for traffic signal control," in Proc. Amer. Control Conf. (ACC), Jul. 2024, pp. 239-244.
[25] R. Zhu, L. Li, S. Wu, P. Lv, Y. Li, and M. Xu, "Multi-agent broad reinforcement learning for intelligent traffic light control," Inf. Sci., vol. 619, pp. 509-525, Jan. 2023.
[26] R. Kumar, N. V. K. Sharma, and V. K. Chaurasiya, "Adaptive traffic light control using deep reinforcement learning technique," Multimedia Tools Appl., vol. 83, no. 5, pp. 13851-13872, Jul. 2023.
[27] I. Tunc and M. T. Soylemez, "Fuzzy logic and deep Q learning based control for traffic lights," Alexandria Eng. J., vol. 67, pp. 343-359, Mar. 2023.
[28] X. Liang, X. Du, G. Wang, and Z. Han, "A deep reinforcement learning network for traffic light cycle control," IEEE Trans. Veh. Technol., vol. 68, no. 2, pp. 1243-1253, Feb. 2019.
[29] S. Bouktif, A. Cheniki, A. Ouni, and H. El-Sayed, "Deep reinforcement learning for traffic signal control with consistent state and reward design approach," Knowledge-Based Syst., vol. 267, May 2023, Art. no. 110440. [Online]. Available: https://www.sciencedirect.com/science/article/pii/ S0950705123001909
[30] G. Zhang, F. Chang, J. Jin, F. Yang, and H. Huang, "Multiobjective deep reinforcement learning approach for adaptive traffic signal control system with concurrent optimization of safety, efficiency, and decarbonization at intersections," Accident Anal. Prevention, vol. 199, May 2024, Art. no. 107451. [Online]. Available: https://www.sciencedirect.com/science/article/pii/S0001457523004980
[31] M. Kolat, B. Kóvári, T. Bécsi, and S. Aradi, "Multi-agent reinforcement learning for traffic signal control: A cooperative approach," Sustainability, vol. 15, no. 4, p. 3479, Feb. 2023.
[32] J. Shang, S. Meng, J. Hou, X. Zhao, X. Zhou, R. Jiang, L. Qi, and Q. Li, "Graph-based cooperation multi-agent reinforcement learning for intelligent traffic signal control," IEEE Internet Things J., vol. 12, no. 10, pp. 14362-14374, May 2025.
[33] (2024). Snap4city Platform. [Online]. Available: https://www.snap4city. org/
[34] M. Fanfani, L. A. Ipsaro Palesi, and P. Nesi, "Microservices' libraries enabling server-side business logic visual programming for digital twins," SoftwareX, vol. 27, Jul. 2024, Art. no. 101805. [Online]. Available: https://www.sciencedirect.com/science/article/pii/S2352711024001766
[35] S. Bilotta and P. Nesi, "Traffic flow reconstruction by solving indeterminacy on traffic distribution at junctions," Future Gener. Comput. Syst., vol. 114, pp. 649-660, Jan. 2021. [Online]. Available: https://www.sciencedirect.com/science/article/pii/S0167739X20308359
[36] S. Bilotta, V. Bonsignori, and P. Nesi, "High precision traffic flow reconstruction via hybrid method," IEEE Trans. Intell. Transp. Syst., vol. 25, no. 5, pp. 4066-4076, May 2024.
[37] P. Bellini, S. Bilotta, L. A. Ipsaro Palesi, P. Nesi, and G. Pantaleo, "Vehicular traffic flow reconstruction analysis to mitigate scenarios with large city changes," IEEE Access, vol. 10, pp. 131061-131075, 2022.
[38] F. Webster, "Traffic signal settings," Tech. Rep., 1958, no. 39.

![](https://cdn.mathpix.com/cropped/251c416f-5ccc-4032-9433-2d2686b2874d-15.jpg?height=319&width=255&top_left_y=1032&top_left_x=1028)

ZAHRA FEREIDOONI is currently pursuing the Ph.D. degree with the University of Pisa, conducting her research under the leadership of the University of Florence and the DISIT Laboratory. Her work focuses on artificial intelligence, deep reinforcement learning, and smart mobility solutions. Her research interests include reinforcement learning, LLM, and the integration of AI in smart city applications.
![](https://cdn.mathpix.com/cropped/251c416f-5ccc-4032-9433-2d2686b2874d-15.jpg?height=319&width=255&top_left_y=1559&top_left_x=1030)

LUCIANO ALESSANDRO IPSARO PALESI is currently a Postdoctoral Researcher with the DISIT Laboratory, DINFO Department, University of Florence. He has contributed to various projects, including Sii-Mobility, Feedback, Snap4City, and other European initiatives. His research interests include deep learning, explainable artificial intelligence, mobility, and smart cities.
![](https://cdn.mathpix.com/cropped/251c416f-5ccc-4032-9433-2d2686b2874d-15.jpg?height=317&width=253&top_left_y=2084&top_left_x=1030)

PAOLO NESI (Member, IEEE) is currently a Full Professor with the DINFO Department, University of Florence, and the Chief of the DISIT Laboratory and Snap4City. He has been the coordinator of several multi-partner international research and development projects. He has published more than 400 papers in international journals and conferences. His research interests include machine learning, massive parallel and distributed systems, physical models, the IoT, mobility, big data analytics, AI/XAI, semantic computing, formal models, machine learning, and data privacy. He has been the chair of a number of international conferences of IEEE and other organizations.


[^0]:    The associate editor coordinating the review of this manuscript and approving it for publication was Xinyu Du ${ }^{\text {(D) }}$.

