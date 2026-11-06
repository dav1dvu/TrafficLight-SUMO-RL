# Traffic Signal Cycle Control with Centralized Critic and Decentralized Actors under Varying Intervention Frequencies 

A Preprint

Maonan Wang ${ }^{\text {§ }}$<br>The Chinese University of Hong Kong, Shenzhen, China<br>Shanghai AI Laboratory, Shanghai, China<br>maonanwang@link.cuhk.edu.cn

Yirong Chen ${ }^{\text {§ }}$<br>Stanford University, California, USA<br>chenyr@stanford.edu

Yuheng Kan<br>SenseTime Group Limited, Shanghai, China<br>Shanghai AI Laboratory, Shanghai, China<br>kanyuheng@sensetime.com

Chengcheng Xu<br>SenseTime Group Limited, Shanghai, China<br>xuchengcheng@sensetime.com

Michael Lepech<br>Stanford University, California, USA<br>mlepech@stanford.edu

Man-On Pun<br>The Chinese University of Hong Kong, Shenzhen, China<br>simonpun@cuhk.edu.cn


#### Abstract

Xi Xiong Tongji University, Shanghai, China xi_xiong@tongji.edu.cn


Abstract
Traffic congestion in urban areas is a significant problem, leading to prolonged travel times, reduced efficiency, and increased environmental concerns. Effective traffic signal control (TSC) is a key strategy for reducing congestion. Unlike most TSC systems that rely on high-frequency control, this study introduces an innovative joint phase traffic signal cycle control method that operates effectively with varying control intervals. Our method features an adjust all phases action design, enabling simultaneous phase changes within the signal cycle, which fosters both immediate stability and sustained TSC effectiveness, especially at lower frequencies. The approach also integrates decentralized actors to handle the complexity of the action space, with a centralized critic to ensure coordinated phase adjusting. Extensive testing on both synthetic and real-world data across different intersection types and signal setups shows that our method significantly outperforms other popular techniques, particularly at high control intervals. Case studies of policies derived from traffic data further illustrate the robustness and reliability of our proposed method.

Keywords Traffic signal cycle control • Intervention frequency adaptation ⋅ Deep reinforcement learning ⋅ Centralized critic and decentralized actors

## 1 Introduction

Road traffic congestion is a global issue that results in environmental degradation, economic losses, and diminished quality of life for commuters. According to the Global Traffic Scorecard developed by INRIX, traffic congestion costs an average American around 99 hours per year and around \$1,400 per year in lost economic activities based on 2019

[^0]data [1], not to mention the environmental impacts caused by excessive emissions. One of the most effective ways to reduce traffic congestion is through optimal traffic signal control (TSC) [2-6]. By regulating traffic light timing, TSC can ease congestion and improve traffic flow. Various approaches for optimal traffic signal control have been proposed, such as the Webster model [7] and the HCM delay model [8]. However, these methods often rely heavily on simplified traffic models or make unrealistic assumptions of a uniform arrival rate of vehicles. Existing TSC systems such as SCOOT [9] and SCATS [10] also face challenges in managing complex traffic scenarios.

To address these challenges, deep reinforcement learning (RL) has emerged as a promising tool for optimal TSC systems. RL allows the traffic signal controller to learn and optimize signal timings in real-time based on the current traffic conditions. RL-based TSC systems have demonstrated significantly improved traffic flow and reduced congestion as compared to conventional methods in several studies [4,11-16]. By directly interacting with the environment, the RL agent learns a superior signal plan by analyzing thousands of samples that reflect traffic state changes and action choices.

To reduce congestion, existing RL-based algorithms primarily focus on modifying the duration of phases individually. These studies typically employ one of the four following action designs: 1) choose next phase [16, 17], Selecting a phase from all possible phases at each time step. 2) next or not [15, 18], determining whether to switch to the next phase or stay on the current one at each time step. 3) set current phase duration [2], setting the phase duration at the beginning of each phase. 4) adjust single phase [19], modifying only one phase in the whole cycle. Particularly, the action of choose next phase is most widely used by recent studies for both single intersection settings and large-scale city networks due to its flexibility [11]. By allowing the agent to select any phase at each time step, this approach acts more frequently than other action designs, and thus is more likely to converge to an optimal policy. Section 2.2 will delve deeper into the four action designs, discussing their effectiveness and shortcomings in detail.

Despite significant advancements in traffic efficiency through RL-based TSC methods, existing research has not adequately addressed certain practical constraints for real-world application. One such oversight is the intervention frequency, the interval between consecutive adjustments made by the TSC system to the traffic signals. This aspect is critical in real-world applications due to limited resources, safety concerns, disruption to traffic flow, and stability of the system. 1) Limited resources, in some cases, TSC systems may have limited resources such as processing power or network bandwidth [20]. Adjusting the traffic signal too frequently may not be feasible or may result in degraded performance due to resource constraints. 2) Safety concerns, overly frequent signal changes could confuse drivers, potentially leading to accidents. Moreover, a lower frequency of intervention may align better with the need for manual verification, a common practice in fields that require cautious AI deployment, such as medicine and finance [21-23]. 3) Disruption to traffic flow, rapid changes applied to traffic lights can disrupt traffic flow. Stable changes are vital for route planning and vehicle platooning in urban traffic management [24,25]. 4) Stability of the TSC system, frequent modifications to the traffic signal can result in oscillations or other instabilities, negatively affecting the overall performance of the system [26]. The appropriate intervention frequency depends on the specific circumstances and constraints of the traffic control system.

To address the limitations of existing approaches, this study introduces a novel joint phase traffic signal cycle control strategy. This approach employs a Centralized Critic and Decentralized Actors (CCDA) framework, taking into account the critical factor of intervention frequency. Our approach also introduces a new action design termed adjust all phases, which alters the duration of all phases during a signal cycle. By adjusting all phases with each decisionmaking action, we enhance the effectiveness of each intervention. While the adjust all phases concept is beneficial, it can dramatically increase the action space with a centralized training approach. To mitigate this, our method employs the CCDA architecture, where decentralized actors adjust individual signal phases, substantially narrowing the action space. Concurrently, a centralized critic assesses the complete traffic situation, facilitating the synchronization among the various actors. This ensures a smooth traffic flow and maximizes the overall benefit to the system. By modifying all traffic phases for each action and minimizing the action space through the CCDA framework, our approach does not target a single optimal frequency. Instead, it focuses on the adaptability of the control system across various frequencies.

The contributions of this work can be summarized as follows:

- The design of the proposed RL-based TSC explicitly incorporates intervention frequency. To maximize the effectiveness of each interaction with the traffic environment, we introduce a novel action design, adjust all phases, allowing for simultaneous fine-tuning across all traffic signal phases.
- We present an adaptive control method termed CCDA. In this framework, decentralized actors handle the complex action space, while the centralized critic facilitates coordination among the traffic signal phases, promoting overall system efficiency.

- Extensive testing using both synthetic and real-world datasets has shown that our approach outperforms existing methods across various intervention frequencies. For instance, at low control frequencies, our method reduces the average queue length by up to 58.1\% compared to other RL-based methods, while also enhancing signal stability. Additionally, we provide a detailed analysis of the policies derived from these methods ${ }^{1}$.

The remainder of the paper is organized as follows: Section 2 presents the literature review, while Section 3 defines the concept of intervention frequency. Section 4 then details the proposed CCDA approach, including the agent design and novel actor-critic approach. Following that, Section 5 presents the experiment setup and compared methods. Finally, Section 6 discusses and analyzes the performance of the proposed framework as compared to other algorithms under various intervention frequencies before Section 7 concludes the paper.

## 2 Related work

### 2.1 Conventional Traffic Signal Control

The optimization of traffic signals in urban areas has long been a persistent challenge in reducing congestion. Several classical methods based on rules or mathematical models have been developed to optimize the traffic signal in response to diverse scenarios. For instance, the Webster method [7] calculates the optimal cycle length and phase split for a given intersection based on traffic volume, assuming a uniform traffic flow over a certain period (e.g., 10 minutes). Furthermore, [27] established the Self-Organizing Traffic Light Control (SOTL), which uses rules to determine whether to keep or change the current phase. Specifically, when the number of vehicles approaching the green signal side exceeds a preset threshold, the SOTL method requests the traffic light to remain in its current phase; Otherwise, the traffic light changes to the next phase.

There are also two successful commercial TSC systems, namely the Split Cycle Offset Optimization Technique (SCOOT) [9] and the Sydney Coordinated Adaptive Traffic System (SCATS) [10]. These TSC systems have been installed at more than 50, 000 intersections in over 180 cities. These systems choose cycle length, phase split, and offset from several pre-defined plans according to the data derived from road traffic sensors (i.e., loop detectors and vehicle tracking cameras). While these conventional methods have demonstrated some efficacy in alleviating traffic congestion, they fall short of fully leveraging real-time traffic information. Furthermore, these methods often rely on simplified assumptions or require expertise to determine essential traffic parameters, such as saturation flow and distance headway [28].

### 2.2 RL-based Traffic Signal Control

In recent years, RL-based TSC systems have demonstrated efficacy in alleviating congestion. Among the proposed systems, there are four commonly used action designs, namely choose next phase, next or not, set current phase duration and adjust single phase. Fig. 1 illustrates examples of these four action designs for a TSC system with four phases, assuming that $t$ is the starting time.

Choose next phase is the most commonly used action design in the RL-based TSC problem [17,29-36]. In this design, the system selects the next phase among all possible phases every $N$ seconds. As illustrated in Fig. 1(a), the agent selects $P_{4}$ at time $t$, which lasts for $N$ seconds. After $N$ seconds, the agent chooses $P_{1}$ based on the observation at the intersection. At the time $t+2 N$, the agent selects $P_{1}$ once more, which similarly lasts for $N$ seconds. At the time $t+3 N$, the agent takes action $P_{4}$. As shown in Fig. 1( $a$ ), it can be observed that the phase sequence is disrupted with this action design. Despite its flexibility, this design results in a random phase sequence which can pose safety risks to traffic participants. Drivers and pedestrians typically have expectations about the signal sequence, such as anticipating a straight-through green light for north-south traffic will be followed by a left-turn phase. As a result, such unpredictability in signal changes can be confusing and uncomfortable for traffic participants if the signal plan does not meet their expectations.

To maintain a cyclical change in traffic signals, some studies employ the next or not action design [18, 37-41]. In this design, the agent decides every $N$ seconds whether to maintain the current phase or switch to the next phase. As depicted in Fig. 1( $b$ ), the traffic signal is in $P_{1}$ at time $t$. After $N$ seconds, the agent takes action "keep", maintaining phase $P_{1}$. At time $t+2 N$, the agent chooses the action "change", switching the phase from from $P_{1}$ to $P_{2}$. It is evident that this action design is capable of maintaining the phase sequence.

The third action design used in RL-based TSC problem is known as set current phase duration [2, 42, 43]. In this design, the agent learns to determine the length of the current phase by selecting from a predetermined set of time

[^1]![](https://cdn.mathpix.com/cropped/374e6781-8426-4e6c-be6c-cb5fd93c6bcc-04.jpg?height=948&width=1516&top_left_y=301&top_left_x=312)
Figure 1: Four commonly used action designs in the RL-based TSC problem. (a) Choose next phase. (b) Next or not. (c) Set current phase duration. (d) Adjust single phase.

intervals. As shown in Fig. 1(c), the agent sets the duration of $P_{1}$ to be $d_{1}$ based on the information gathered from the intersection at time $t$. After $d_{1}$ seconds, the agent sets the duration of phase $P_{2}$ to be $d_{2}$. This action design modifies only the duration of each phase, thereby preserving the cyclical sequence of the phases.

The three action designs mentioned above do not determine traffic signal plans in cycles, even though signal schemes are typically updated in cycles [44]. To address this, Liang et al. [19] proposed a new action design named adjust single phase, where the agent selects one phase from the traffic signal plan and adjusts its duration once per cycle. To ensure smooth transitions between actions, the change in each phase duration is limited to a maximum of five seconds in [19]. As illustrated in Fig. 1( $d$ ), if the phase durations at time $t$ are $\left(d_{1}, d_{2}, d_{3}, d_{4}\right)$, the agent's action $(k, 0,0,0)$ after a full cycle adds $k$ seconds to $P_{1}$, resulting in new durations of $\left(d_{1}+k, d_{2}, d_{3}, d_{4}\right)$. While this design promotes gradual signal changes by adjusting a single phase, it may not perform well in complex traffic situations or with infrequent interventions, such as multi-phase intersections or in rapidly changing traffic conditions. In contrast, our proposed action design, adjust all phases, is more adept at handling such scenarios by allowing simultaneous adjustments to all phases.

Furthermore, our research extends previous studies by examining how different intervention frequencies impact TSC system performance, a significant factor that has not received enough attention. Only a limited number of studies have considered the frequency of signal change by developing reward functions that discourage frequent signal changes [38, 39]. These functions penalize the agent for each signal alteration, but accurately calibrating the penalty is challenging since small adjustments can lead to large-scale effects on system behavior. Additionally, due to the limitations of their agent designs, these methods do not perform well under conditions of low-frequency interventions. Our study addresses this by incorporating intervention frequency as a key factor in the agent's interaction with the traffic environment. By embedding this consideration into our CCDA method and introducing a new action design, our approach balances stability and efficiency, accommodating a diverse range of intervention frequencies across various operational conditions.

Quantifying the performance of different TSC systems is also a vital task. Various measures have been proposed, such as (1) the average travel time of vehicles in the network, (2) the queue length in the road network, (3) the number of stops that vehicles make in the network, and (4) the number of vehicles that complete their trip during a period (throughput) [11]. However, these evaluation measures neglect to examine the traffic control policies learned by the

RL agent. In this study, we emphasize the significance of investigating the control policies rather than solely focusing on traffic efficiency. Our experiments showcase several notable policies learned from both simulated and real traffic flow.

![](https://cdn.mathpix.com/cropped/374e6781-8426-4e6c-be6c-cb5fd93c6bcc-05.jpg?height=1213&width=654&top_left_y=405&top_left_x=731)
Figure 2: A standard 4-way intersection with its movements, phases, and cycle. (a) Topology of the intersection; (b) Relationship between the four traffic phases and the cycle.

## 3 Preliminaries

In this section, we define key terminology used in the field of TSC to aid in problem formulation.

### 3.1 Traffic Movement, Signal Phase, and Cycle

A traffic movement refers to a connection between an incoming lane to an outgoing lane. For illustration, consider a standard 4-way intersection as shown in Fig. 2(a). At this intersection, there are eight movements, denoted as $\left\{m_{i}\right\}$ for $i=1,2, \ldots, 8$. It is important to note that right turns are not considered in this study, as it is assumed they are always permitted with caution.

A traffic phase is defined as the control over one or more traffic movements. A traffic cycle represents the total time required for a complete sequence of all signal phases at an intersection. By managing the durations or sequences of these phases, traffic engineers can effectively control traffic flow and mitigate congestion. Fig. 2(b) illustrates the four phases made up of the eight movements mentioned. These phases are: north-south $\left(P_{1}=\left\{m_{1}, m_{5}\right\}\right)$, north-east and south-west $\left(P_{2}=\left\{m_{2}, m_{6}\right\}\right)$, east-west $\left(P_{3}=\left\{m_{3}, m_{7}\right\}\right)$, and east-south and west-north $\left(P_{4}=\left\{m_{4}, m_{8}\right\}\right)$. The green grid in Fig. 2(b) shows the duration of the green light for each phase, indicating that $P_{i+1}$ turns green following the red signal of $P_{i}$. The cycle length is the period from the start of $P_{1}$ to the end of $P_{4}$.

### 3.2 Intervention frequency in TSC

In RL-based TSC, intervention frequency refers to how often the agent adjusts the traffic signals in response to changes in traffic patterns. A high intervention frequency can increase the system's responsiveness to dynamic traffic conditions and enhance its ability to manage unforeseen events, such as accidents or sudden shifts in traffic flow. Conversely, a low intervention frequency might cause the control policy to become outdated, potentially leading to suboptimal performance. However, maintaining a lower frequency can prevent the system from overfitting to specific traffic conditions, thereby improving its ability to generalize across various traffic scenarios. This also tends to stabilize the control policy.

In practical settings, traffic engineers must select an appropriate intervention frequency, taking into account factors such as resource limitations and safety concerns. In this study, we use $\Delta t$ to represent the time interval that regulates intervention frequency. A larger $\Delta t$ indicates a lower frequency of interaction, while a smaller $\Delta t$ suggests a higher frequency.

![](https://cdn.mathpix.com/cropped/374e6781-8426-4e6c-be6c-cb5fd93c6bcc-06.jpg?height=317&width=647&top_left_y=799&top_left_x=738)
Figure 3: An example of applying the intervention frequency based on cycle-based control action design in a fourphase traffic signal system.

Fig. 3 illustrates how intervention frequency is applied in a cycle-based control action design, such as adjust single phase. After the agent executes action $a_{t-1}$, it waits for $\Delta t^{\prime}$ seconds before initiating another action $a_{t}$. During this interval, the traffic signal maintains the settings determined by action $a_{t-1}$. The value of $\Delta t^{\prime}$ is calculated using the following equation:

$$
\Delta t^{\prime}=\left\lceil\frac{\Delta t}{C}\right\rceil \times C,
$$

where $C$ denotes the cycle length of the traffic light following action $a_{t-1}$, and $\Delta t$ is the predefined intervention time interval. This calculation ensures that the agent's adjustments align with the beginning of each traffic light cycle. Notably, $\Delta t^{\prime}$ is always equal to or greater than $\Delta t$, depending on the specific cycle length $C$.

## 4 Methodology

In this section, we detail the methodology of a centralized critic and decentralized actors with the adjust all phases action design. We start by outlining the overall framework for joint phase traffic signal cycle control. Subsequently, we introduce a novel agent configuration that incorporates the adjust all phases action design for phase adjustments. Following this, we describe the CCDA framework for traffic signal optimization, which integrates decentralized actors for individual traffic phases with a centralized evaluation mechanism for coordinated control. Finally, we present the proposed neural network architecture and the CCDA training workflow in detail.

### 4.1 Framework for Joint Phase Control

Fig. 4 illustrates the overall structure of the proposed AAP (CCDA), which incorporates the concept of intervention frequency $\Delta t^{\prime}$ in the TSC system design. We first extract three types of features that describe the traffic conditions: intersection vehicle information, road topology information, and traffic light information, which constitute the state s. The improvement in traffic resulting from the actions taken is evaluated using the reward $r$, based on queue length (further details in Section 4.2).

Subsequently, the agent takes action $\mathbf{a}$, which involves adjusting the durations of all phases simultaneously based on the state s from the environment. Given the use of decentralized actors, the action is represented as $\mathbf{a}=\left\{a^{1}, \ldots, a^{N}\right\}$, where $N$ is the total number of phases within a traffic signal cycle. The agent then waits for $\Delta t^{\prime}$ seconds, which varies depending on the specific conditions and constraints of the TSC system. Following this, the agent observes the next state s' from the environment and stores the tuple ( $\mathbf{s}, \mathbf{a}, r, \mathbf{s}^{\prime}$ ) in the trajectory memory. The centralized critic evaluates

![](https://cdn.mathpix.com/cropped/374e6781-8426-4e6c-be6c-cb5fd93c6bcc-07.jpg?height=570&width=973&top_left_y=247&top_left_x=575)
Figure 4: The framework of AAP (CCDA) with the intervention frequency.

the overall states s and s' to assess the outcomes of a and facilitate collaboration among the decentralized traffic phase actors (detailed in Section 4.3).

### 4.2 Agent Configuration for Phase Adjustment

State: For clarity, we focus on a single intersection in our discussion. For each traffic movement $i$ at the intersection, the state component $\mathbf{x}_{i}$ comprises three parts. The first part quantifies the congestion level of movement $i$, including the average traffic flow $F_{i}$, maximum occupancy $O_{i}^{\text {max }}$, and average occupancy $O_{i}^{\text {avg }}$ over the past $k$ seconds. These metrics can be readily obtained through traffic cameras or loop detectors. The second part includes two movement features: the direction of the movement $i$ (noting if it is a straight movement) $I_{i}^{s}$ and the number of lanes $L_{i}$ for the movement. The third part details the status of the traffic signal, capturing whether the movement is currently allowed (green signal) $I_{i}^{g}$, the duration of the current signal phase $D_{i}$, and whether this duration meets the minimum green light requirement $I_{i}^{\text {min }}$. The complete state $\mathbf{s}$ is defined as:

$$
\mathbf{s}=\left[\mathbf{x}_{1}, \mathbf{x}_{2}, \ldots, \mathbf{x}_{8}\right],
$$

where $\mathbf{x}_{i}=\left[F_{i}, O_{i}^{\text {max }}, O_{i}^{\text {avg }}, I_{i}^{s}, L_{i}, I_{i}^{g}, D_{i}, I_{i}^{\text {min }}\right]$. This configuration assumes that an intersection comprises 8 traffic movements. If an intersection has fewer than 8 movements, zero padding is used to maintain a consistent state representation [15].

Action: An effective action design for TSC system must consider three key elements: (a) cycle-based management: the design should manage traffic signals over cycles to accommodate driver behavior and pedestrian safety [45]; (b) steadiness: the system must maintain stability by ensuring that the duration of each traffic signal phase does not vary significantly within a short period; (c) generalization ability: the design should adapt to a broad range of traffic conditions, including various intersection configurations, traffic flows, and intervention frequencies.

![](https://cdn.mathpix.com/cropped/374e6781-8426-4e6c-be6c-cb5fd93c6bcc-07.jpg?height=369&width=971&top_left_y=1914&top_left_x=577)
Figure 5: An example of adjust all phases in a four phases traffic signal system.

To address these requirements, this study proposes a novel action design, adjust all phases, which simultaneously adjusts the durations of all phases at an intersection. Fig. 5 illustrates the application of adjust all phases at a fourphase intersection. At the end of each cycle, the duration of each phase is adjusted; for example, the duration of phase

1 changes from $d_{1}$ seconds to $d_{1}+k_{1}$ seconds, while the duration of phase 2 decreases from $d_{2}$ seconds to $d_{2}-k_{2}$ seconds.

This action design maintains the original phase sequence and allows for adjustments to the traffic signals after completing each cycle. It is particularly effective in complex scenarios with frequent traffic flow changes or low intervention frequencies, as it enables the simultaneous adjustment of all phases. This contrasts with the adjust single phase method, which modifies one phase at a time [19]. The proposed strategy ensures minimal variations in green light duration from one cycle to the next by applying only small adjustments (e.g., $\pm 3 \mathrm{~s}$ or $\pm 5 \mathrm{~s}$ ) to each phase during each cycle, thereby maintaining the stability of the TSC system.

Reward: The average queue length of all lanes at the intersection is used as the reward, in place of conventional metrics such as waiting time or travel time delay. This choice is made because conventional metrics are hard to obtain from real-world traffic detection devices. With the queue length of the $j$-th lane in the $i$-th movement denoted by $q_{i}^{j}$, the reward $r$ is given by:

$$
r=-\sum_{i=1}^{8} \sum_{j=1}^{N_{i}} q_{i}^{j},
$$

where $N_{i}$ is the number of lanes for the $i$-th movement. The reward is normalized to prevent instability in the system, which could arise from excessively long queue lengths during traffic congestion.

![](https://cdn.mathpix.com/cropped/374e6781-8426-4e6c-be6c-cb5fd93c6bcc-08.jpg?height=602&width=814&top_left_y=1054&top_left_x=656)
Figure 6: Comparison of centralized and decentralized actors in a two-phase traffic signal system.

### 4.3 CCDA Framework for Traffic Signal Optimization

### 4.3.1 Centralized vs. Decentralized Actors

As discussed in Section 4.2, this paper introduces a novel action design termed adjust all phases. This design allows for the modification of all phase durations within a cycle, either by increasing or decreasing their current lengths. Inspired by the action design in adjust single phase [19,45], this approach enumerates all possible combinations of phase changes to form a vast action space. Subsequently, a centralized actor predicts the action from this expanded action space. However, as the number of phases at an intersection grows, the dimensionality of the resulting action space increases exponentially. To address this issue, we propose the use of decentralized actors, where each actor adjusts the duration of its corresponding traffic phase. Consequently, the policy representation is illustrated in Eq. (4):

$$
\boldsymbol{\pi}_{\theta}(\mathbf{a} \mid \mathbf{s})=\left[\pi_{\theta_{1}}\left(a^{1} \mid \mathbf{s}\right), \pi_{\theta_{2}}\left(a^{2} \mid \mathbf{s}\right) \cdots, \pi_{\theta_{N}}\left(a^{N} \mid \mathbf{s}\right)\right],
$$

where $a^{i}$ denotes the action for the $i$-th phase, and $\pi_{\theta_{i}}$, the actor for the $i$-th phase, is abbreviated as $\pi^{i}$ subsequently. Here, $\theta_{i}$ represents the parameters of the actor for the $i$-th phase. Fig. 6 illustrates the difference between the centralized actor and the decentralized actors in a two-phase signal light system, where the duration of $P_{1}$ increases by 5 s and the duration of $P_{2}$ decreases by 5 s. In this scenario, the value of each phase's adjustment is selected from \{-5, 0, 5\}. Decentralized actors enable the independent selection of adjustment values for each phase. Mathematically, if an
intersection has $N$ phases with $M$ feasible adjustment values each, the action space would be $M^{N}$ for a centralized actor, compared to $N \times M$ for the decentralized actors.

![](https://cdn.mathpix.com/cropped/374e6781-8426-4e6c-be6c-cb5fd93c6bcc-09.jpg?height=808&width=1553&top_left_y=370&top_left_x=284)
Figure 7: The policy optimization process in our Centralized Critic with Decentralized Actors (CCDA) framework.

### 4.3.2 Policy Optimization for Decentralized Actors

This section explores the method used to optimize the policy for decentralized actors within our joint traffic phase control framework. We utilize a decentralized variant of the Proximal Policy Optimization (PPO) algorithm [46], specifically adapted for this traffic signal cycle control scenario. Each decentralized actor operates a neural network that predicts the value of specific actions.

Fig. 7 illustrates the policy optimization process in our CCDA framework. Initially, the CCDA model collects a mini-batch of sequential samples $\tau=\left\{\varphi_{1}, \cdots, \varphi_{K}\right\}$ from the trajectory memory. Each sample, $\varphi_{t}$, includes a tuple consisting of the state $\mathbf{s}_{t}$, action $\mathbf{a}_{t}$, reward $r_{t}$, and the subsequent state $\mathbf{s}_{t+1}$. While all tuples in the mini-batch are continuous, the selection of the first tuple can be random. Following this, the decentralized actor model predicts actions based on the observed states. Specifically, the agent determines the action for each phase independently. For example, the action for the $i$-th phase $P_{i}$ is $a_{t}^{i}=d_{i}$, where $d_{i}>0$ signifies an increase in the duration of the $i$-th phase at time $t$. The policy gradient for each action is then computed. Unlike the traditional actor-critic algorithm, which uses a direct policy gradient [47], this study employs importance sampling to estimate the expected value of samples drawn from an older policy while enhancing the new policy. The objective function for the $i$-th phase $P_{i}$ is formulated as follows:

$$
L_{i}^{P F}=\hat{\mathbb{E}}\left[\min \left(\rho_{t}^{i} \hat{A}_{t}, \operatorname{clip}\left(\rho_{t}^{i}, 1-\epsilon, 1+\epsilon\right) \hat{A}_{t}\right)\right],
$$

where $\hat{\mathbb{E}}$ represents the empirical average over a mini-batch of samples, and $\hat{A}_{t}$ is the estimated advantage function at time step $t$. The function clip ensures that the learning updates remain small and controlled. It modifies the standard policy gradient objective by introducing a clipping mechanism that restricts the ratio of the probabilities from the current policy to the old policy. Additionally, $\rho_{t}^{i}$ is the probability ratio between the old policy $\pi_{\text {old }}^{i}$ and the current policy $\pi^{i}$, defined as:

$$
\rho_{t}^{i}=\frac{\pi^{i}\left(a_{t}^{i} \mid \mathbf{s}_{t}\right)}{\pi_{o l d}^{i}\left(a_{t}^{i} \mid \mathbf{s}_{t}\right)} .
$$

In this study, the generalized advantage function (GAE) [48] is used to calculate $\hat{A}_{t}$, as detailed in Eq. (7):

$$
\hat{A}_{t}=\delta_{t}+(\gamma \lambda) \delta_{t+1}+\cdots+(\gamma \lambda)^{K-t+1} \delta_{K-1},
$$

where $\delta_{t}=r_{t}+\gamma V\left(\mathbf{s}_{t+1}\right)-V\left(\mathbf{s}_{t}\right), \lambda \in[0,1]$ is the GAE parameter, and $K$ is the size of mini-batch samples. Here $V$ denotes the centralized critic, which evaluates the overall scenario. After calculating the policy gradient for each action $L_{i}^{P F}$, we propose to compute the policy gradient of the entire model $L^{P F}$ by summing all $L_{i}^{P F}$ as follows:

$$
L^{P F}=\sum_{i}^{N} L_{i}^{P F} .
$$

To enhance the exploration capabilities of the agent, an entropy term is added to the objective function. This encourages the agent to explore a wider range of actions, increasing the randomness of its decisions and preventing premature convergence on suboptimal policies [49]. For the actor of phase $i$, the entropy loss $L_{i}^{\text {Entropy }}$ is computed based on the policy $\pi^{i}(\cdot \mid \mathbf{s})$ as follows:

$$
L_{i}^{\text {Entropy }}=\sum_{a_{i} \in \mathcal{A}} \pi^{i}\left(a_{i} \mid \mathbf{s}_{t}\right) \log \left(\pi^{i}\left(a_{i} \mid \mathbf{s}_{t}\right)\right) .
$$

In a similar manner to calculating $L^{P F}$, we aggregate the entropy losses from all phases to determine the total entropy loss $L^{\text {Entropy }}$ for the entire model:

$$
L^{\text {Entropy }}=\sum_{i}^{N} L_{i}^{\text {Entropy }} .
$$

### 4.3.3 Centralized Critic for Cooperative Traffic Phase Management

In the preceding section, we computed the policy loss and entropy loss for each traffic phase actor and subsequently aggregated them. Initially, the actions of the traffic phase actors are independent. To enhance collaboration among these actors, we introduced a centralized critic. As illustrated in Fig. 7, the centralized critic evaluates the current scene, independent of the number of traffic phase actors.

To update the centralized critic, we aim to minimize the discrepancy between the estimated and actual values. Following the methodology in [47, 50, 51], this study employs the objective function $L^{V F}$, defined as the squared-error loss between the value function $V(t)$ and the cumulative return $\hat{R}_{t}$ :

$$
L^{V F}=\hat{\mathbb{E}}\left[\left(V\left(s_{t}\right)-\hat{R}_{t}\right)^{2}\right],
$$

where

$$
\hat{R}_{t}=\sum_{k=0}^{\infty} \gamma^{k} r_{t+k},
$$

with $\gamma \in[0,1)$ representing the discount factor that balances immediate and future rewards, and $r_{t}$ being the reward calculated according to Eq. (3).

Upon calculating the value loss for the centralized critic, the final objective function is expressed as shown in Eq. (13):

$$
L=-L^{P F}+c_{1} L^{V F}-c_{2} L^{\text {Entropy }},
$$

where $c_{1}$ and $c_{2}$ represent the coefficients for the critic loss and the entropy bonus, respectively. The final objective function, $L$, comprises three components: the policy loss from decentralized actors, which aids in decision-making; the entropy loss from each phase actor, which encourages exploration; and the value loss from the centralized critic, which assesses scenarios to facilitate collaboration.

### 4.4 Model Structure for AAP (CCDA)

Fig. 8 depicts the detailed neural network architecture proposed in this work. The network receives an input state $\mathbf{s} \in \mathbb{R}^{8 \times 8}$, which comprises the features of 8 movements as described in Section 4.2. This state $\mathbf{s}$ is processed by a feature extractor neural network, which is shared between the decentralized actors and the centralized critic. To extract relevant information from the intersections, the network employs two convolutional layers. The first layer is a 2D convolution with 128 filters of size 1 × 8, designed to gather information for each movement, resulting in $\widehat{\mathbf{m}}_{i}=\left[\widehat{m}_{i}^{1}, \widehat{m}_{i}^{2}, \ldots, \widehat{m}_{i}^{128}\right]$. The second layer is a 2D convolution with 256 filters of size 8 × 1, which extracts information specific to the intersection, denoted by $\hat{\boldsymbol{I}}=\left[\hat{I}_{1}, \hat{I}_{2}, \ldots, \hat{I}_{256}\right]$.

![](https://cdn.mathpix.com/cropped/374e6781-8426-4e6c-be6c-cb5fd93c6bcc-11.jpg?height=690&width=973&top_left_y=253&top_left_x=577)
Figure 8: The architecture of the neural network used in AAP (CCDA).

Following the feature extraction, $\hat{\boldsymbol{I}}$ captures the comprehensive information of the intersection, which is utilized by the phase actors to make decisions and by the centralized critic to assess the current environment. The centralized critic model, located in the lower left corner of Fig. 8, consists of two fully-connected layers. This model outputs a scalar value that evaluates the actions taken by all phase agents. In the lower right corner of Fig. 8, the decentralized actors for each traffic phase are presented. Each phase actor comprises a three-layer fully connected network that outputs an array of size $M$, indicating that each phase can select from $M$ possible values to adjust the phase duration. Algorithm 1 details the procedure that policy optimization process in our CCDA framework.

## 5 Experiment Setup

### 5.1 Experiment Setting

The experiments were conducted using Simulation of Urban MObility (SUMO) version 1.10 [52], a comprehensive open-source traffic simulation platform. Traffic signal management and data collection, including occupancy and queue lengths, were handled using SUMO's Traffic Control Interface (TraCI). However, the scope of data collection was limited to a 150 -meter radius from the intersections, reflecting the range limitation of cameras in the simulated environment. As a result, the queue lengths reported in this study are capped at 150 meters, irrespective of potential longer queues.

The simulation infrastructure consisted of a high-performance computing system with an AMD EPYC 7763 CPU, 256 GB of RAM, and an NVIDIA RTX 3090Ti GPU, all running on Ubuntu 20.04 LTS. Within the simulation, right-turn movements were permitted at all times, and transitions from a green to a red signal were intermediated by a 3-second yellow light. Following established research [11], the control agent was programmed to alter the traffic signals at 5-second intervals, indicating a high interaction frequency. These interactions are visualized in Fig. 1(a) and Fig. 1(b), with adjust all phases actions occurring at \{-6, -3, 0, 3, 6\} second intervals. A sensitivity analysis under different magnitudes of change was also conducted in Section 6.4.

To mirror real-world urban traffic conditions, several critical parameters were incorporated. The maximum speed limit on simulated roads was set to 13.9 m/s, approximately 50 km/h. A minimum vehicle gap of 2.5 m was enforced, and vehicle speed distribution was modeled as a Gaussian distribution with a mean of 10 m/s and a variance of 3. These parameters were selected to emulate the behavior of vehicles under typical urban traffic scenarios. The detailed network parameters used for this research are included in Table 1.

### 5.2 Evaluation Metrics

To effectively assess the proposed framework, this study employs two key metrics: measurement of intersection performance and measurement of signal system stability.

```
Algorithm 1: AAP (CCDA) Training Workflow
Input: Number of phases \(N\), initial phase duration \(\left[d_{1}, \cdots, d_{N}\right]\), maximum simulation time \(T\), intervention
        frequency \(\Delta t\), mini-batch size \(K\), coefficient of loss function \(c_{1}, c_{2}\).
for \(i=1,2, \cdots\) do
    Initialize an empty trajectory buffer \(\mathcal{B}\);
    while \(t<T\) do
        for \(j=1,2, \cdots N\) do
            \(a_{t}^{j} \sim \pi^{j}\left(\cdot \mid \mathbf{s}_{t}\right) ;\)
            \(d_{j} \leftarrow d_{j}+a_{t}^{j} ;\)
        end
        \(\mathbf{a}_{t} \leftarrow\left(a_{t}^{1}, \cdots, a_{t}^{N}\right) ;\)
        \(C \leftarrow \sum_{i=1}^{N} d_{i} \Delta t^{\prime} \leftarrow\left\lceil\frac{\Delta t}{C}\right\rceil \times C\);
        Wait \(\Delta t^{\prime}\) seconds until the end of cycle ;
        Observe next state \(\mathbf{s}_{t+1} \sim p\left(\cdot \mid \mathbf{s}_{t}, \mathbf{a}_{t}\right)\);
        Append \(\left(\mathbf{s}_{t}, \mathbf{a}_{t}, r\left(\mathbf{s}_{t}, \mathbf{a}_{t}\right), \mathbf{s}_{t+1}\right)\) to \(\mathcal{B}\);
        Update simulation time \(t \leftarrow t+\Delta t^{\prime}\)
        if \(|\mathcal{B}| \geq K\) then
            Collect a mini-batch \(\tau\) from \(\mathcal{B}\);
            for \(j=1,2, \cdots N\) do
                Compute \(L_{j}^{P F}\) according to Eq. (5) ;
                Compute \(L_{j}^{\text {Entropy }}\) according to Eq. (9)
            end
            \(L^{P F} \leftarrow \sum_{j=1}^{N} L_{j}^{P F} ;\)
            \(L^{\text {Entropy }} \leftarrow \sum_{j=1}^{N} L_{j}^{\text {Entropy }}\);
            \(L^{V F} \leftarrow \frac{1}{K} \sum_{k=1}^{K}\left(V_{\theta}\left(s_{k}\right)-\hat{R}_{k}\right)^{2}\);
            \(L \leftarrow-L^{P F}+c_{1} L^{V F}-c_{2} L^{\text {Entropy }}\);
            Update \(\pi\) and \(V\) with \(\nabla L\) via Adam ;
            Clear \(\mathcal{B}\);
        end
    end
end
```

Table 1: Parameters in the AAP (CCDA) framework for TSC.

| Parameter | Value |
| :--- | :--- |
| Learning rate $\eta$ | 0.0001 |
| Trajectory memory size $M$ | 3000 |
| Mini-batch size $K$ | 256 |
| Clipping range $\epsilon$ in Eq. (5) | 0.2 |
| Discount factor $\gamma$ in Eq. (7) | 0.99 |
| GAE parameter $\lambda$ in Eq. (7) | 0.95 |
| Value function coefficient $c_{1}$ in Eq. (13) | 0.9 |
| Entropy coefficient $c_{2}$ in Eq. (13) | 0.01 |

Efficiency: Recalling that the average queue length $q_{i}^{t}$ is calculated based on the endpoint of the last standing vehicle, we propose the following efficiency metric:

$$
m_{q}=\frac{\sum_{t=1}^{T} \sum_{i=1}^{M} q_{i}^{t}}{T \times M},
$$

where $M$ represents the total number of lanes in the scenario and $T$ represents the entire simulation duration.
Steadiness: In real-world applications, the stability of the traffic signal plans is crucial as it ensures that the signal plan does not change dramatically over a short period. We utilize the second-order difference to quantify stability, as it effectively captures the fluctuation in a time sequence's alterations [53]. This metric not only measures the variability of signal changes but also serves as an index of overall system stability, where fewer changes denote higher stability. For the TSC system, we define the second-order difference for phase $n$ between periods $i$ and $i+2$ as:

$$
\begin{aligned}
\Delta^{2} d_{n}^{i} & =\left(d_{n}^{i+2}-d_{n}^{i+1}\right)-\left(d_{n}^{i+1}-d_{n}^{i}\right) \\
& =d_{n}^{i+2}-2 d_{n}^{i+1}+d_{n}^{i}
\end{aligned}
$$

where $N$ is the total number of phases within a traffic signal cycle, $K$ is the count of periods under observation, and $d_{n}^{i}$ denotes the duration of the $n$-th phase in the $i$-th period, with $n \in\{1,2, \ldots, N\}$ and $i \in\{1,2, \ldots, K\}$. To construct a stability metric using second-order differences, we aggregate the absolute values of these differences over all applicable periods and phases:

$$
\Delta_{\text {total }}^{2}=\sum_{n=1}^{N} \sum_{i=1}^{K-2}\left|\Delta^{2} d_{n}^{i}\right| .
$$

The stability indicator $m_{s}$, based on the second-order difference, is then expressed as:

$$
m_{s}=\frac{\Delta_{\text {total }}^{2}}{D_{\text {total }}},
$$

where $D_{\text {total }}$ is the sum of the durations of all phases for all periods:

$$
D_{\text {total }}=\sum_{n=1}^{N} \sum_{i=1}^{K} d_{n}^{i} .
$$

This proportion offers a normalized metric of the second-order differences in relation to the total duration of all phases across all periods. A lower $m_{s}$ indicates greater stability in the traffic signal timing, with minimal variation in the phase durations. Conversely, a higher $m_{s}$ indicates less stability, with more pronounced changes in phase durations.

### 5.3 Dataset

### 5.3.1 Synthetic Data

In the first part of our experiment, synthetic data with various intersections and routes are employed. Specifically, three intersections of different numbers of phases and approaching roads (e.g., 3-way and 4-way intersections) are constructed and used for experiments. As depicted in Fig. 9, the topologies and phases of the three intersections are described as follows: INT-1, a 4-way intersection with 4 phases; INT-2, a 4-way intersection with 6 phases; and INT-3, the 3-way intersection scenario with 3 phases, respectively.
For each intersection, two configurations of traffic flows are generated: a steady traffic flow (route1-X) and a complex traffic flow (route2- $X$ ). A summary of the traffic configurations for the six synthetic scenarios is provided in Table 2. Each scenario lasts for a duration of two hours, with vehicle arrivals determined using a Poisson distribution based on the specified arrival rates.

### 5.3.2 Real-world Data

As illustrated in Fig. 10(a), a traffic network located near the Chenta Road in the Songjiang district of Shanghai, China is selected as the study area. This region is characterized by a high density of buildings and businesses, which contributes to significant traffic congestion. The traffic network within this area includes 16 intersections, comprising nine 4-way intersections and seven 3-way intersections. Traffic surveillance videos from these intersections, recorded on July 30, 2021, were analyzed by YOLOv7 [54] to estimate the vehicle flow per minute at each intersection, as depicted in Fig. 10(b). These estimates were then used as inputs in the SUMO simulations for our experiments. The variations in arrival rates at the 3-way and 4-way intersections are detailed in Table 3, reflecting the dynamic nature of the traffic flow in this real-world setting.

![](https://cdn.mathpix.com/cropped/374e6781-8426-4e6c-be6c-cb5fd93c6bcc-14.jpg?height=898&width=647&top_left_y=247&top_left_x=733)
Figure 9: Topologies and phases for three synthetic intersections. (a) The two synthetic 4-way intersections with 4 and 6 phases, respectively. (b) The synthetic 3-way intersection with 3 phases.

Table 2: Configurations for synthetic traffic data.
| Network | Route | Records | Arrival Rate (vehicles/s) |  |  |  |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- |
|  |  |  | Mean | Std | Min | Max |
| INT-1 | Route1-1 | 6784 | 0.942 | 0.061 | 0.733 | 1.133 |
|  | Route2-1 | 6986 | 0.970 | 0.092 | 0.811 | 1.052 |
| INT-2 | Route1-2 | 6774 | 0.941 | 0.067 | 0.828 | 1.282 |
|  | Route2-2 | 6755 | 0.938 | 0.102 | 0.871 | 1.272 |
| INT-3 | Route1-3 | 4786 | 0.665 | 0.052 | 0.563 | 0.709 |
|  | Route2-3 | 5530 | 0.768 | 0.098 | 0.716 | 0.801 |


Table 3: Configurations for real-world traffic data.
| Network | Records | Arrival Rate (vehicles/s) |  |  |  |
| :--- | :--- | :--- | :--- | :--- | :--- |
|  |  | Mean | Std | Min | Max |
| 3-way | 221, 945 | 0.367 | 0.239 | 0.014 | 0.695 |
| 4-way | 377, 786 | 0.486 | 0.312 | 0.021 | 0.946 |


### 5.4 Benchmarking Methods

To validate the performance of the proposed framework, we conducted comparative analyses with established baseline approaches, including both rule-based TSC methods and RL-based methods with diverse agent architectures.

- Fixed-time Control (FT). The fixed-time control strategy, which utilizes predetermined cycle lengths and phase durations, is widely adopted in scenarios with consistent traffic patterns [55]. For our experiments, we set the phase durations at 30 seconds (FT-30) and 40 seconds (FT-40) respectively.

![](https://cdn.mathpix.com/cropped/374e6781-8426-4e6c-be6c-cb5fd93c6bcc-15.jpg?height=1201&width=658&top_left_y=247&top_left_x=733)
Figure 10: Traffic Network at Chenta Road, Songjiang District, Shanghai, China: (a) SUMO Simulation Network; (b) Surveillance Camera Video from Four Directions at a Single Intersection.

- Webster [56]. This method determines cycle durations and phase splits based on traffic volumes. For equitable comparison, we recalculated the optimal cycle length and phase durations every ten minutes using real-time traffic data with the Webster Method.
- RL-based TSC. RL-based TSC methods have shown promising results with various action selection strategies. As benchmarks, we selected the most recent methods corresponding to four distinct action designs: $\pi$ -Light [16] employing the choose next phase strategy, UniTSA [15] with the next or not approach, A-CATs [2] utilizing the set current phase duration method, and 3DQN-TSCC [19] which adjusts a single phase.

Beyond the aforementioned models, we introduce two variants of our approach that solely implement the novel action design adjust all phases (AAP), independent of the CCDA framework.

- AAP (FC). This variant adopts a fully centralized (FC) scheme, where both the actor and the critic of the RL algorithm are centralized. The action space includes all potential variations in phase durations. However, the action space grows exponentially with the number of phases, potentially causing scalability issues.
- AAP (FD). The fully decentralized (FD) model employs decentralized actors and critics. While it also leverages the adjust all phases action design, it reduces the action space through distributed control among multiple agents. Each intersection is managed by an autonomous actor with a dedicated critic, facilitating a scalable framework. Nonetheless, the decentralized critics may compromise the coordination between intersections, possibly diminishing the efficiency of traffic phase adjustments.
- AAP (CCDA).This approach, which is central to our paper, combines decentralized actors with a centralized critic. It allows independent action selection for each phase by the actors, while the centralized critic assesses the overall traffic network state. The aim is to merge the scalability of decentralized actors with the coordinated decision-making enabled by a centralized critic.

![](https://cdn.mathpix.com/cropped/374e6781-8426-4e6c-be6c-cb5fd93c6bcc-16.jpg?height=1070&width=1584&top_left_y=278&top_left_x=265)
Figure 11: Cumulative reward curve during training for INT-1, Route1-1 under various $\Delta t$ between RL-based TSC methods. (a) $\Delta t=0$. (b) $\Delta t=60$. (c) $\Delta t=120$. (d) $\Delta t=300$.

## 6 Results and Discussion

In this section, we present the performance of AAP (CCDA) as compared to various benchmarking methods on both synthetic and real-world datasets under various intervention frequencies. We also examine and compare the traffic signal control policies learned by CCDA and the benchmark methods. Additionally, we perform a sensitivity analysis on the intervention frequencies to further validate the effectiveness of CCDA.

![](https://cdn.mathpix.com/cropped/374e6781-8426-4e6c-be6c-cb5fd93c6bcc-16.jpg?height=520&width=808&top_left_y=1855&top_left_x=658)
Figure 12: Traffic Flow Fluctuations at INT-1, Route2-1.

Table 4: Traffic efficiency under varying intervention frequencies with different methods on synthetic and real-world data. A lower value indicates better performance.
| Method | Synthetic Data |  |  |  |  |  | Real-world Data |  |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- |
|  | INT-1 |  | INT-2 |  | INT-3 |  | ChenTa Road |  |
|  | Route1-1 | Route2-1 | Route1-2 | Route2-2 | Route1-3 | Route2-3 | 3-Way | 4-Way |
|  | $\Delta t=0$ |  |  |  |  |  |  |  |
| FT-30 | $16.309_{ \pm 2.3}$ | $19.633_{ \pm 2.1}$ | $22.247_{ \pm 2.6}$ | $26.411_{ \pm 3.1}$ | $6.583_{ \pm 0.5}$ | $13.607_{ \pm 1.8}$ | $2.982_{ \pm 1.0}$ | $17.734_{ \pm 15.2}$ |
| FT-40 | $21.249_{ \pm 2.7}$ | $24.409_{ \pm 3.3}$ | $29.509_{ \pm 4.2}$ | $33.214_{ \pm 1.8}$ | $8.899_{ \pm 1.2}$ | $14.571_{ \pm 2.1}$ | $3.781_{ \pm 0.9}$ | $22.974_{ \pm 9.8}$ |
| Webster | $13.783_{ \pm 1.8}$ | $21.477_{ \pm 2.7}$ | $15.434_{ \pm 2.0}$ | $38.431_{ \pm 3.0}$ | $4.366_{ \pm 0.6}$ | $8.231_{ \pm 1.1}$ | $1.129_{ \pm 0.3}$ | $8.344_{ \pm 5.7}$ |
| $\pi$-Light | $5.042_{ \pm 0.7}$ | $5.401_{ \pm 0.8}$ | $3.913_{ \pm 0.5}$ | $5.139_{ \pm 0.7}$ | $1.327_{ \pm 0.2}$ | $2.098_{ \pm 0.1}$ | $0.484_{ \pm 0.2}$ | $3.716_{ \pm 1.4}$ |
| UniTSA | $5.351_{ \pm 0.8}$ | $5.728_{ \pm 1.4}$ | $4.688_{ \pm 0.6}$ | $6.652_{ \pm 0.4}$ | $1.445_{ \pm 0.1}$ | $2.573_{ \pm 0.2}$ | $0.654_{ \pm 0.2}$ | $4.128_{ \pm 2.5}$ |
| A-CATs | $6.308_{ \pm 0.7}$ | $6.266_{ \pm 0.8}$ | $6.994_{ \pm 0.5}$ | $7.089_{ \pm 0.8}$ | $1.534_{ \pm 0.2}$ | $2.932_{ \pm 0.4}$ | $0.783_{ \pm 0.2}$ | $4.983_{ \pm 2.7}$ |
| 3DQN-TSCC | $8.915_{ \pm 0.5}$ | $8.764_{ \pm 0.1}$ | $11.828_{ \pm 1.6}$ | $12.106_{ \pm 1.4}$ | $2.127_{ \pm 0.3}$ | $3.685_{ \pm 0.5}$ | $0.826_{ \pm 0.6}$ | $5.893_{ \pm 4.5}$ |
| AAP (FC) | $9.067_{ \pm 0.9}$ | $8.539_{ \pm 0.9}$ | $13.887_{ \pm 1.7}$ | $11.347_{ \pm 0.8}$ | $1.891_{ \pm 0.8}$ | $3.505_{ \pm 0.2}$ | $0.656_{ \pm 0.6}$ | $5.612_{ \pm 4.7}$ |
| AAP (FD) | $9.355_{ \pm 1.4}$ | $9.276_{ \pm 0.7}$ | $12.139_{ \pm 1.3}$ | $13.004_{ \pm 1.7}$ | $2.296_{ \pm 0.5}$ | $3.852_{ \pm 0.4}$ | $0.991_{ \pm 0.6}$ | $5.956_{ \pm 3.5}$ |
| AAP (CCDA) | $8.693_{ \pm 0.8}$ | $9.001_{ \pm 0.9}$ | $9.576_{ \pm 0.6}$ | $9.797_{ \pm 1.0}$ | $1.803_{ \pm 0.2}$ | $3.383_{ \pm 0.2}$ | $0.678_{ \pm 0.5}$ | $5.393_{ \pm 4.3}$ |
| $\Delta t=60$ |  |  |  |  |  |  |  |  |
| 3DQN-TSCC | $9.477_{ \pm 0.6}$ | $9.029_{ \pm 0.5}$ | $11.543_{ \pm 1.4}$ | $11.856_{ \pm 1.7}$ | $2.445_{ \pm 0.3}$ | $4.614_{ \pm 0.7}$ | $0.843_{ \pm 0.6}$ | $6.292_{ \pm 5.9}$ |
| AAP (FC) | $9.616_{ \pm 1.1}$ | $9.827_{ \pm 1.3}$ | $8.143_{ \pm 0.7}$ | $12.386_{ \pm 1.4}$ | $2.637_{ \pm 0.5}$ | $4.095_{ \pm 0.4}$ | $0.712_{ \pm 0.6}$ | $5.737_{ \pm 4.6}$ |
| AAP (FD) | $9.248_{ \pm 1.1}$ | $9.372_{ \pm 1.0}$ | $9.019_{ \pm 0.5}$ | $13.104_{ \pm 0.8}$ | $2.896_{ \pm 0.9}$ | $7.852_{ \pm 0.5}$ | $0.974_{ \pm 0.9}$ | $7.545_{ \pm 7.3}$ |
| AAP (CCDA) | $9.389_{ \pm 1.2}$ | $9.442_{ \pm 1.2}$ | $10.405_{ \pm 0.5}$ | $9.361_{ \pm 1.2}$ | $2.265_{ \pm 0.3}$ | $6.229_{ \pm 0.2}$ | $0.694_{ \pm 0.3}$ | $5.928_{ \pm 0.6}$ |
| $\Delta t=120$ |  |  |  |  |  |  |  |  |
| 3DQN-TSCC | $13.483_{ \pm 1.8}$ | $13.778_{ \pm 1.3}$ | $12.296_{ \pm 1.2}$ | $12.524_{ \pm 1.1}$ | $2.749_{ \pm 0.2}$ | $3.838_{ \pm 0.4}$ | $2.922_{ \pm 3.9}$ | $8.851_{ \pm 7.5}$ |
| AAP (FC) | $10.446_{ \pm 1.5}$ | $8.695_{ \pm 1.1}$ | $59.009_{ \pm 3.2}$ | $10.274_{ \pm 1.3}$ | $8.58_{ \pm 2.1}$ | $4.191_{ \pm 1.1}$ | $1.225_{ \pm 0.7}$ | $5.756_{ \pm 4.1}$ |
| AAP (FD) | $14.575_{ \pm 2.1}$ | $12.956_{ \pm 1.3}$ | $17.729_{ \pm 2.6}$ | $11.482_{ \pm 1.7}$ | $3.196_{ \pm 0.4}$ | $3.825_{ \pm 0.6}$ | $1.527_{ \pm 0.4}$ | $6.261_{ \pm 5.8}$ |
| AAP (CCDA) | $11.021_{ \pm 1.2}$ | $12.19_{ \pm 1.6}$ | $9.905_{ \pm 0.7}$ | $8.914_{ \pm 1.2}$ | $2.344_{ \pm 0.3}$ | $4.486_{ \pm 0.4}$ | $1.162_{ \pm 0.6}$ | $5.625_{ \pm 4.1}$ |
| $\Delta t=300$ |  |  |  |  |  |  |  |  |
| 3DQN-TSCC | $14.511_{ \pm 1.8}$ | $13.739_{ \pm 1.3}$ | $15.986_{ \pm 2.2}$ | $16.842_{ \pm 1.9}$ | $3.286_{ \pm 0.8}$ | $4.570_{ \pm 0.5}$ | $4.321_{ \pm 3.7}$ | $13.536_{ \pm 11.8}$ |
| AAP (FC) | $8.355_{ \pm 2.2}$ | $8.596_{ \pm 1.8}$ | $25.709_{ \pm 6.8}$ | $33.004_{ \pm 4.8}$ | $2.296_{ \pm 0.3}$ | $3.852_{ \pm 0.4}$ | $1.794_{ \pm 0.6}$ | $8.432_{ \pm 7.7}$ |
| AAP (FD) | $18.051_{ \pm 0.7}$ | $15.734_{ \pm 1.4}$ | $19.119_{ \pm 2.4}$ | $13.461_{ \pm 1.5}$ | $3.901_{ \pm 0.2}$ | $4.421_{ \pm 0.7}$ | $2.294_{ \pm 0.6}$ | $9.168_{ \pm 6.7}$ |
| AAP (CCDA) | $7.911_{ \pm 0.7}$ | $7.507_{ \pm 0.4}$ | $8.127_{ \pm 0.6}$ | $8.714_{ \pm 0.6}$ | $2.441_{ \pm 0.3}$ | $3.375_{ \pm 0.2}$ | $1.813_{ \pm 0.6}$ | $7.679_{ \pm 6.8}$ |


Table 5: Comparison of action spaces for different traffic control methods across various environments.
|  | INT-1 | INT-2 | INT-3 |
| :--- | :--- | :--- | :--- |
| 3DQN-TSCC | 9 | 13 | 7 |
| AAP (FC) | 625 | 15625 | 125 |
| AAP (FD) \& AAP (CCDA) | 20 | 30 | 15 |


### 6.1 Comparison of Efficiency

Fig. 11 shows the reward curves of different methods under various values of $\Delta t$ for INT-1, Route1-1. Table 4 compares the performance of different methods under different $\Delta t$ values in terms of traffic efficiency, measured by the average queue length. As shown in Fig. 11(a), when $\Delta t=0$, which means there is no limit on the frequency of actions, $\pi$-Light based on the choose next phase strategy and UniTSA based on the next or not approach achieved higher cumulative rewards. However, as $\Delta t$ increases, as shown in Fig. 11(b), the rewards of existing methods like $\pi$-Light, UniTSA, and A-CATs decrease significantly. When $\Delta t$ grows to 120 and 300, as shown in Fig. 11(c) and Fig. 11(d), meaning the agent can only adjust the traffic signal every 2 and 5 minutes, these methods fail to converge. As the intervention frequency decreases, it becomes increasingly challenging and time-consuming to adjust the entire signal timing plan using these methods, making them unsuitable for rapidly changing traffic volumes. Therefore, when $\Delta t>0$, these methods are excluded from the comparisons presented in Table 4.

Both 3DQN-TSCC and the proposed method, AAP, can converge at lower intervention frequencies. Fig. 11(c) and Fig. 11(d) show that the proposed AAP (CCDA) approach consistently achieves higher reward values than 3DQN-TSCC across all intervention frequencies. This superior performance is attributable to our method's ability to adjust all phases in one action, unlike 3DQN-TSCC, which adjusts only one phase at a time. Additionally, while methods
utilizing the AAP action like AAP (FC) exhibit reward values close to those of AAP (CCDA), their convergence is significantly slower. This slower convergence is due to the fully centralized approach, which has a considerably large action space. Generally, a larger action space necessitates more interactions with the environment to discover the optimal policy. For the fully decentralized design, the final reward does not reach the levels of AAP (CCDA) because AAP (FD) overlooks the coordination between traffic phases.

Table 4 details the performance comparisons of traffic efficiency between different methods in both synthetic and real scenarios. RL-based methods all outperform rule-based methods, namely, FT-30, FT-40, and Webster. Similar to the results in Fig. 11, when there is no interaction restriction, $\pi$-Light achieves the best performance due to its flexible actions. However, the benefits of our method become more apparent as the intervention frequency decreases. For instance, in a real-world scenario with $\Delta t=300$, our approach surpasses 3DQN-TSCC by $58.1 \%$ and $43.2 \%$ at 3-way and 4-way intersections, respectively. This improvement is attributed to the inability of 3DQN-TSCC to adapt quickly to traffic changes, as it can only modify one phase at a time, leading to suboptimal performance when the intervention frequency is low. Additionally, we observe that the performance of AAP (CCDA) improves as $\Delta t$ increases in some traffic scenarios. This trend suggests that the control system only needs to keep up with the changes in traffic flow. More frequent interventions can destabilize the control system and thus degrade performance [57].

For the method proposed in this paper, although the AAP design allows the agent to adjust all phases at once, this approach significantly increases the action space. Table 5 shows the action spaces for 3DQN-TSCC and different variations of the AAP method across experiment environments, highlighting that the action space for AAP (FC) is much larger than that for other methods. Even though the fully centralized AAP design (AAP (FC)) can achieve performance comparable to AAP (CCDA) in environments INT-1 and INT-3, it fails to converge in environments like INT-2, where AAP (FC) has an action space 500 times larger than that of AAP (CCDA). On the other hand, a fully decentralized AAP design (AAP (FD)) reduces the action space but lacks effective coordination among traffic phases. The AAP (CCDA) method, introduced in this paper, not only minimizes the action space but also enhances phase coordination through its centralized critic mechanism. As shown in Table 4, AAP (CCDA) consistently outperforms AAP (FD) across all tested environments. For instance, with $\Delta t=120$, AAP (CCDA) reduces the average queue length by 26.9\% compared to AAP (FD), and by 29.9\% when $\Delta t=300$.

Table 6: Steadiness under varying intervention frequencies with different methods on synthetic and real-world data. A lower value indicates better performance.
| Method | Synthetic Data |  |  |  |  |  | Real-world Data |  |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- |
|  | INT-1 |  | INT-2 |  | INT-3 |  | ChenTa Road |  |
|  | Route1-1 | Route2-1 | Route1-2 | Route2-2 | Route1-3 | Route2-3 | 3-Way | 4-Way |
| $\Delta t=0$ |  |  |  |  |  |  |  |  |
| Webster | $0.212_{ \pm 0.11}$ | $0.383_{ \pm 0.2}$ | $0.417_{ \pm 0.22}$ | $0.487_{ \pm 0.27}$ | $0.123_{ \pm 0.07}$ | $0.152_{ \pm 0.1}$ | $0.238_{ \pm 0.16}$ | $0.538_{ \pm 0.35}$ |
| UniTSA | $0.335_{ \pm 0.2}$ | $0.598_{ \pm 0.3}$ | $0.691_{ \pm 0.36}$ | $0.764_{ \pm 0.53}$ | $0.202_{ \pm 0.1}$ | $0.232_{ \pm 0.16}$ | $0.359_{ \pm 0.21}$ | $0.763_{ \pm 0.52}$ |
| A-CATs | $0.286_{ \pm 0.16}$ | $0.549_{ \pm 0.28}$ | $0.651_{ \pm 0.36}$ | $0.594_{ \pm 0.34}$ | $0.204_{ \pm 0.12}$ | $0.225_{ \pm 0.15}$ | $0.310_{ \pm 0.17}$ | $0.660_{ \pm 0.42}$ |
| 3DQN-TSCC | $0.052_{ \pm 0.03}$ | $0.103_{ \pm 0.07}$ | $0.113_{ \pm 0.06}$ | $0.181_{ \pm 0.11}$ | $0.039_{ \pm 0.02}$ | $0.064_{ \pm 0.04}$ | $0.079_{ \pm 0.06}$ | $0.173_{ \pm 0.10}$ |
| AAP (FC) | $0.150_{ \pm 0.08}$ | $0.320_{ \pm 0.22}$ | $0.333_{ \pm 0.17}$ | $0.497_{ \pm 0.29}$ | $0.131_{ \pm 0.07}$ | $0.141_{ \pm 0.07}$ | $0.158_{ \pm 0.1}$ | $0.513_{ \pm 0.31}$ |
| AAP (FD) | $0.166_{ \pm 0.09}$ | $0.372_{ \pm 0.19}$ | $0.374_{ \pm 0.25}$ | $0.630_{ \pm 0.43}$ | $0.139_{ \pm 0.07}$ | $0.179_{ \pm 0.1}$ | $0.194_{ \pm 0.13}$ | $0.546_{ \pm 0.29}$ |
| AAP (CCDA) | $0.177_{ \pm 0.12}$ | $0.370_{ \pm 0.25}$ | $0.356_{ \pm 0.18}$ | $0.654_{ \pm 0.35}$ | $0.140_{ \pm 0.09}$ | $0.175_{ \pm 0.11}$ | $0.202_{ \pm 0.14}$ | $0.575_{ \pm 0.3}$ |
| $\Delta t=60$ |  |  |  |  |  |  |  |  |
| 3DQN-TSCC | $0.033_{ \pm 0.02}$ | $0.065_{ \pm 0.04}$ | $0.071_{ \pm 0.05}$ | $0.114_{ \pm 0.06}$ | $0.023_{ \pm 0.01}$ | $0.044_{ \pm 0.03}$ | $0.068_{ \pm 0.04}$ | $0.099_{ \pm 0.06}$ |
| AAP (FC) | $0.155_{ \pm 0.08}$ | $0.316_{ \pm 0.2}$ | $0.323_{ \pm 0.21}$ | $0.480_{ \pm 0.29}$ | $0.104_{ \pm 0.06}$ | $0.179_{ \pm 0.09}$ | $0.136_{ \pm 0.07}$ | $0.499_{ \pm 0.3}$ |
| AAP (FD) | $0.139_{ \pm 0.09}$ | $0.262_{ \pm 0.15}$ | $0.317_{ \pm 0.17}$ | $0.458_{ \pm 0.31}$ | $0.085_{ \pm 0.06}$ | $0.178_{ \pm 0.11}$ | $0.163_{ \pm 0.10}$ | $0.401_{ \pm 0.21}$ |
| AAP (CCDA) | $0.162_{ \pm 0.11}$ | $0.318_{ \pm 0.19}$ | $0.325_{ \pm 0.2}$ | $0.578_{ \pm 0.39}$ | $0.100_{ \pm 0.06}$ | $0.164_{ \pm 0.11}$ | $0.201_{ \pm 0.13}$ | $0.500_{ \pm 0.37}$ |
| $\Delta t=120$ |  |  |  |  |  |  |  |  |
| 3DQN-TSCC | $0.017_{ \pm 0.01}$ | $0.037_{ \pm 0.02}$ | $0.037_{ \pm 0.02}$ | $0.062_{ \pm 0.03}$ | $0.014_{ \pm 0.01}$ | $0.023_{ \pm 0.01}$ | $0.039_{ \pm 0.03}$ | $0.051_{ \pm 0.03}$ |
| AAP (FC) | $0.055_{ \pm 0.04}$ | $0.127_{ \pm 0.07}$ | $0.120_{ \pm 0.08}$ | $0.210_{ \pm 0.13}$ | $0.049_{ \pm 0.03}$ | $0.078_{ \pm 0.05}$ | $0.130_{ \pm 0.07}$ | $0.171_{ \pm 0.11}$ |
| AAP (FD) | $0.054_{ \pm 0.03}$ | $0.131_{ \pm 0.09}$ | $0.131_{ \pm 0.08}$ | $0.221_{ \pm 0.11}$ | $0.049_{ \pm 0.03}$ | $0.079_{ \pm 0.05}$ | $0.133_{ \pm 0.07}$ | $0.171_{ \pm 0.09}$ |
| AAP (CCDA) | $0.052_{ \pm 0.03}$ | $0.132_{ \pm 0.07}$ | $0.141_{ \pm 0.08}$ | $0.235_{ \pm 0.12}$ | $0.050_{ \pm 0.03}$ | $0.085_{ \pm 0.05}$ | $0.125_{ \pm 0.09}$ | $0.164_{ \pm 0.11}$ |
| $\Delta t=300$ |  |  |  |  |  |  |  |  |
| 3DQN-TSCC | $0.007_{ \pm 0.0}$ | $0.016_{ \pm 0.01}$ | $0.014_{ \pm 0.01}$ | $0.028_{ \pm 0.02}$ | $0.005_{ \pm 0.0}$ | $0.010_{ \pm 0.01}$ | $0.015_{ \pm 0.01}$ | $0.023_{ \pm 0.02}$ |
| AAP (FC) | $0.021_{ \pm 0.01}$ | $0.045_{ \pm 0.02}$ | $0.038_{ \pm 0.02}$ | $0.078_{ \pm 0.04}$ | $0.017_{ \pm 0.01}$ | $0.027_{ \pm 0.01}$ | $0.026_{ \pm 0.02}$ | $0.039_{ \pm 0.04}$ |
| AAP (FD) | $0.017_{ \pm 0.01}$ | $0.041_{ \pm 0.03}$ | $0.035_{ \pm 0.02}$ | $0.071_{ \pm 0.04}$ | $0.014_{ \pm 0.01}$ | $0.025_{ \pm 0.01}$ | $0.034_{ \pm 0.03}$ | $0.054_{ \pm 0.04}$ |
| AAP (CCDA) | $0.015_{ \pm 0.01}$ | $0.036_{ \pm 0.02}$ | $0.031_{ \pm 0.02}$ | $0.057_{ \pm 0.04}$ | $0.012_{ \pm 0.01}$ | $0.020_{ \pm 0.01}$ | $0.028_{ \pm 0.03}$ | $0.030_{ \pm 0.04}$ |


![](https://cdn.mathpix.com/cropped/374e6781-8426-4e6c-be6c-cb5fd93c6bcc-19.jpg?height=1124&width=1591&top_left_y=274&top_left_x=262)
Figure 13: Variation in Phase Durations of AAP (CCDA) at Different Control Frequencies in the INT-1, Route2-1 Environment. (a) $\Delta t=0$. (b) $\Delta t=60$. (c) $\Delta t=120$. (d) $\Delta t=300$.

### 6.2 Comparison of Steadiness

In addition to traffic efficiency, the steadiness of a traffic control policy is a critical consideration in real-world applications. Table 6 presents the average steadiness scores, where lower values indicate smaller changes and thus greater stability. These results cover both synthetic and real-world scenarios under various intervention frequencies. When the action frequency is unrestricted $\Delta t=0$, both UniTSA and A-CATs exhibit low steadiness scores. This outcome occurs because these methods adjust the traffic phase directly without limiting the magnitude of the change in phase timing. Thus, the duration of consecutive green light time can be very different. In contrast, the 3DQN-TSCC method demonstrates superior stability across all methods by modifying each phase only once per cycle. The AAP-based methods introduced in this paper, while being slightly less stable than 3DQN-TSCC, outperform other benchmark methods. This difference stems from AAP's ability to adjust all traffic phases within one cycle to accommodate complex and dynamic traffic conditions, striking a balance between efficiency and steadiness.

As the intervention frequency decreases, the stability scores for all methods improve, and the performance gap between our AAP (CCDA) method and 3DQN-TSCC narrows. Specifically, with no intervention restrictions, the stability score of AAP (CCDA) is 0.2 higher than that of 3DQN-TSCC in the ChenTa Road scenario, suggesting greater instability. However, when interventions occur every 300 seconds, the stability score of AAP (CCDA) at ChenTa intersections is only 0.01 higher than that of 3DQN-TSCC, marking a tenfold reduction in the difference. Despite this, as indicated in Table 4, AAP (CCDA) achieved a 51\% higher traffic efficiency compared to 3DQN-TSCC at the same intervention frequency. This indicates that AAP (CCDA) can enhance stability while maintaining high traffic efficiency, even at lower intervention frequencies. Additionally, when $\Delta t=300$, all stability values are below 0.05 , indicating generally stable traffic signal timing with relatively minor adjustments in the acceleration or deceleration of phase duration changes. It can also be observed that reducing the frequency of interventions leads to fewer changes over short periods, contributing to a more stable and predictable traffic flow.

![](https://cdn.mathpix.com/cropped/374e6781-8426-4e6c-be6c-cb5fd93c6bcc-20.jpg?height=819&width=1593&top_left_y=278&top_left_x=260)
Figure 14: Green time ratio comparison under INT-1, Route2-1. (a) UniTSA. (b) A-CATs. (c) 3DQN-TSCC. (d) AAP (FC). (e) AAP (FD). (f) AAP (CCDA).

Fig. 13 illustrates the variation in the duration of the four phases of AAP (CCDA) at different action intervals in the INT-1, Route2-1 environment. The x-axis denotes time, while the y-axis represents the duration ratio of each phase. The figure shows frequent changes in phase duration at $\Delta t=0$, evident from numerous spikes in Fig. 13(a). However, as the control frequency decreases, the change in phase duration becomes smoother, and the number of spikes reduces. Notably, at a control frequency of 300 s, as depicted in Fig. 13(d), each phase lasts for five minutes, with transitions occurring less abruptly, resulting in smoother transitions.

### 6.3 Interpretation of Learned Policy

In this section, we compare signal policies learned by benchmarking methods and the proposed AAP (CCDA) by analyzing traffic flow and green time ratio under INT-1 and Route2-1. Analyzing these strategies is crucial as it helps understand why AAP (CCDA) performs well even at low intervention frequencies. Traffic flow in INT-1 and Route2-1 is illustrated in Fig. 12, which shows fluctuations throughout the entire experiment. Fig. 14 displays the policies learned by different RL-based TSC methods when $\Delta t=0$. The trends in the green time ratio generally correlate with the fluctuations in traffic flow. This indicates that under high-frequency interaction environments, all methods can learn effective strategies, thus ensuring good traffic efficiency. Among these methods, 3DQN-TSCC was notably more steady than the others, as shown in Fig. 14(c), consistent with its favorable steadiness score in Table 6.

To further understand the impact of different intervention frequencies on the traffic signal control strategies, we analyze the results of 3DQN-TSCC and the methods proposed in this paper at intervention frequencies of $\Delta t=60,120,300$. Fig. 15 shows the change in the green time ratio in INT-1 and Route2-1 under these intervention frequencies. It is evident that the green time ratios for these methods become smoother as the intervention frequency decreases. With 3DQN-TSCC, limited by intervention frequency, the strategies cannot keep up with changes in traffic flow. For example, when $\Delta t=300$, traffic in the NS-SN direction begins to decrease at 40 minutes, but the policy adjustment by 3DQN-TSCC is delayed until 50 minutes because it can only modify one traffic phase at a time. In contrast, the AAP-based methods introduced in this study can adjust all traffic phases simultaneously. Both AAP (FC) and AAP (CCDA) incorporate cooperation among traffic phases, allowing their strategies to better align with traffic flow dynamics. Although AAP (FC) converges slowly, the results after convergence also align well with the trend of traffic flow. For AAP (FD), since each traffic phase is adjusted independently, it is apparent that the green ratios of NS-SN and WE-EW cannot be well coordinated, further supporting the performance mentioned in Table 4.

As illustrated in Fig. 15( $l$ ), the strategy learned by AAP (CCDA) remains effective even with a control frequency as low as 5 minutes. To determine the minimum effective frequency for AAP (CCDA), experiments were also conducted

![](https://cdn.mathpix.com/cropped/374e6781-8426-4e6c-be6c-cb5fd93c6bcc-21.jpg?height=1679&width=1595&top_left_y=278&top_left_x=260)
Figure 15: Green time ratios for various traffic control algorithms at different intervention frequencies. (a) to (c) illustrate 3DQN-TSCC, (d) to (f) AAP (FC), (g) to (i) AAP (FD), and (j) to (l) AAP (CCDA), each set with $\Delta t$ of 60, 120, and 300, respectively.

on INT-1 and Route2-1 with varying $\Delta t$ from 0 to 2000 seconds. Fig. 16 displays the changes in the green time ratio for the NS-SN and WE-EW directions as $\Delta t$ varies, comparing 3DQN-TSCC and AAP (CCDA). Observations from Fig. 16(a) and Fig. 16(b) indicate that for $\Delta t<300$, the green time ratio under 3DQN-TSCC closely follows the pattern observed without any delay. However, beyond this threshold, 3DQN-TSCC struggles to adapt to fluctuations in traffic flow. In contrast, as depicted in Fig. 16(c) and Fig. 16(d), AAP (CCDA) maintains robust performance even at larger $\Delta t$ values. Notably, with $\Delta t$ set to 600 (approximately 10 minutes), the green time ratio effectively aligns with the traffic flow variations, underscoring the advantage of AAP (CCDA) in scenarios requiring low-frequency interventions.

![](https://cdn.mathpix.com/cropped/374e6781-8426-4e6c-be6c-cb5fd93c6bcc-22.jpg?height=1181&width=1606&top_left_y=281&top_left_x=253)
Figure 16: Variation of green time ratios with different $\Delta t$ values for 3DQN-TSCC and AAP (CCDA) in NS-SN and WE-EW Directions. (a) 3DQN-TSCC, NS-SN. (b) 3DQN-TSCC, WE-EW. (c) APP (CCDA), NS-SN. (d) APP (CCDA), WE-EW.

![](https://cdn.mathpix.com/cropped/374e6781-8426-4e6c-be6c-cb5fd93c6bcc-22.jpg?height=543&width=989&top_left_y=1633&top_left_x=568)
Figure 17: Average arrival rate and green time ratio from AAP (CCDA) in real-world data under $\Delta t=300$.

We further analyze the policy learned from the AAP (CCDA) using real-world data at low intervention frequencies. Specifically, we focus on the traffic signal policy at the intersection of Chenta Road in the SN-NS directions, comparing peak and non-peak hours. Fig. 17 presents the average arrival rate and the green time ratio for the SN-NS phase at this 4-way intersection with $\Delta t=300$. The data illustrates that the green time ratio adapts to the fluctuations in traffic flow. Notably, during peak hours, around 7:30 AM and 6:00 PM, the policy extends the green light duration for the

NS-SN direction more than during non-peak hours. This adaptation indicates that the proposed AAP (CCDA) method effectively adjusts to complex traffic patterns even with infrequent interventions.

Table 7: Efficiency of Different Magnitudes of Change in Traffic Phase Duration.
| Magnitude of Change | ChenTa Road |  |  |  |
| :--- | :--- | :--- | :--- | :--- |
|  | $\Delta t=0$ |  | $\Delta t=300$ |  |
|  | 3-Way | 4-Way | 3-Way | 4-Way |
| \{-5,0,5\} | 0.812 | 5.645 | 1.811 | 8.207 |
| \{-6,-3,0,3,6\} | 0.678 | 5.393 | 1.813 | 7.679 |
| \{-10,-5,0,5,10\} | 0.795 | 5.809 | 1.828 | 8.435 |


Table 8: Steadiness of Different Magnitudes of Change in Traffic Phase Duration.
| Magnitude of Change | ChenTa Road |  |  |  |
| :--- | :--- | :--- | :--- | :--- |
|  | $\Delta t=0$ |  | $\Delta t=300$ |  |
|  | 3-Way | 4-Way | 3-Way | 4-Way |
| \{-5,0,5\} | 0.170 | 0.437 | 0.024 | 0.029 |
| \{-6,-3,0,3,6\} | 0.202 | 0.575 | 0.028 | 0.030 |
| \{-10,-5,0,5,10\} | 0.217 | 0.545 | 0.025 | 0.031 |


### 6.4 Sensitivity Analysis under Different Magnitudes of Change

In this section, we conduct a sensitivity analysis to evaluate the impact of varying magnitudes of change on the efficiency and steadiness of our proposed AAP (CCDA) approach at ChenTa Road. We consider three sets of magnitude changes: $\{-5,0,5\},\{-6,-3,0,3,6\}$, and $\{-10,-5,0,5,10\}$, which correspond to small, moderate, and large variations, respectively. The efficiency results are shown in Table 7 and the steadiness results in Table 8. Measurements were taken under two conditions: without any intervention $(\Delta t=0)$ and with interventions occurring every 300 seconds $(\Delta t=300)$.

Table 7 reveals that the set \{-6, -3, 0, 3, 6\} generally achieves the shortest queue lengths. This effectiveness can be attributed to the inclusion of both substantial adjustments -6 and 6 and smaller changes -3 and 3. It is important to note that the impact of the different magnitudes of change on performance does not exceed a variation of 10\%, and all variations outperform the 3DQN-TSCC method.

From Table 8, it is observed that the set $\{-5,0,5\}$ exhibits the best stability, attributed to its narrower range of adjustments. Additionally, as the intervention interval increases, the methods with various magnitudes of change show enhanced stability while maintaining efficiency. These results demonstrate that the AAP (CCDA) approach can adapt effectively to different magnitudes of change, offering a versatile solution for traffic signal control that can be tailored to specific traffic conditions.

## 7 Conclusion

In this study, we developed a traffic signal control system designed to operate efficiently across different intervention frequencies. Our proposed method, named AAP (CCDA), introduces a novel approach that allows for simultaneous adjustments of all traffic signal phases within a single cycle. This unique action design ensures short-term stability and maintains high performance even at reduced frequencies of intervention. The AAP (CCDA) method addresses the challenges of an expanding action space due to this novel action design by employing a RL framework with decentralized actors and a centralized critic. The decentralized actors reduce complexity by enabling the RL agent to output adjustments for each individual traffic phase, rather than managing combinations of all phases, while the centralized critic provides comprehensive evaluations to enhance cooperation among traffic phases. Extensive testing on both simulated and real-world traffic scenarios has shown that the AAP (CCDA) method can decrease the average queue length by up to 58.1\% compared to traditional traffic signal control methods, particularly under low intervention frequencies. Both quantitative and qualitative evaluations confirm the robustness and efficiency of the AAP (CCDA) system under varying control frequencies.

Looking ahead, several promising directions could further enhance the CCDA framework. A method needs to be designed to determine the optimal frequency selection in TSC systems and to quantitatively measure the impacts
of different intervention frequencies on resource utilization, safety, and traffic flow disruptions. Additionally, it is necessary to design the TSC system to adapt to dynamic intervention frequencies instead of a fixed control interval, as the intervention frequency may vary according to the actual traffic flow. Extending this framework to manage thousands of urban intersections simultaneously presents a significant opportunity to improve city-wide traffic flow and effectively reduce congestion.

## 8 Acknowledgements

This work was supported in part by the Shenzhen Science and Technology Innovation Committee under Grant No. JCYJ20190813170803617 and the Shanghai Pujiang Program under Grant No.21PJD092. Work at the Stanford Center at the Incheon Global Campus (SCIGC) is supported in part under the National Program to Subsidize Attracting Foreign Educational Institution and Research Institutes published by the Ministry of Trade, Industry, and Energy of the Republic of Korea and managed by the Incheon Free Economic Zone Authority.

## References

[1] M. Burfeind, "Inrix: Congestion costs each american nearly 100 hours, \$1,400 a year," https://inrix.com/ press-releases/2019-traffic-scorecard-us/, 2020.
[2] M. Aslani, M. S. Mesgari, and M. Wiering, "Adaptive traffic signal control with actor-critic methods in a realworld traffic network with different traffic disruption events," Transportation Research Part C: Emerging Technologies, vol. 85, pp. 732-752, 2017.
[3] W. Liu, G. Qin, Y. He, and F. Jiang, "Distributed cooperative reinforcement learning-based traffic signal control that integrates v2x networks' dynamic clustering," IEEE transactions on vehicular technology, vol. 66, no. 10, pp. 8667-8681, 2017.
[4] A. Haydari and Y. Yilmaz, "Deep reinforcement learning for intelligent transportation systems: A survey," IEEE Transactions on Intelligent Transportation Systems, 2020.
[5] Y. Du, W. ShangGuan, and L. Chai, "A coupled vehicle-signal control method at signalized intersections in mixed traffic environment," IEEE Transactions on Vehicular Technology, vol. 70, no. 3, pp. 2089-2100, 2021.
[6] H. Su, Y. D. Zhong, B. Dey, and A. Chakraborty, "Emvlight: A decentralized reinforcement learning framework for efficient passage of emergency vehicles," in Proceedings of the AAAI Conference on Artificial Intelligence, vol. 36, no. 4, 2022, pp. 4593-4601.
[7] F. Webster, "Traffic signal settings, road research technical paper no. 39," Road Research Laboratory, 1958.
[8] H. C. Manual, "Highway capacity manual," Washington, DC, vol. 2, p. 1, 2000.
[9] P. Hunt, D. Robertson, R. Bretherton, and M. C. Royle, "The scoot on-line traffic signal optimisation technique," Traffic Engineering \& Control, vol. 23, no. 4, 1982.
[10] P. Lowrie, "Scats, sydney co-ordinated adaptive traffic system: A traffic responsive method of controlling urban traffic," 1990.
[11] H. Wei, G. Zheng, V. Gayah, and Z. Li, "A survey on traffic signal control methods," arXiv preprint arXiv:1904.08117, 2019.
[12] T. Chu, J. Wang, L. Codecà, and Z. Li, "Multi-agent deep reinforcement learning for large-scale traffic signal control," IEEE Transactions on Intelligent Transportation Systems, vol. 21, no. 3, pp. 1086-1095, 2019.
[13] S. Li, "Multi-agent deep deterministic policy gradient for traffic signal control on urban road network," in 2020 IEEE International Conference on Advances in Electrical Engineering and Computer Applications (AEECA). IEEE, 2020, pp. 896-900.
[14] M. Noaeen, A. Naik, L. Goodman, J. Crebo, T. Abrar, Z. S. H. Abad, A. L. Bazzan, and B. Far, "Reinforcement learning in urban network traffic signal control: A systematic literature review," Expert Systems with Applications, p. 116830, 2022.
[15] M. Wang, X. Xiong, Y. Kan, C. Xu, and M.-O. Pun, "UniTSA: A universal reinforcement learning framework for v2x traffic signal control," IEEE Transactions on Vehicular Technology, pp. 1-16, 2024.
[16] Y. Gu, K. Zhang, Q. Liu, W. Gao, L. Li, and J. Zhou, " $\pi$-light: Programmatic interpretable reinforcement learning for resource-limited traffic signal control," in Proceedings of the AAAI Conference on Artificial Intelligence, vol. 38, no. 19, 2024, pp. 21 107-21 115.

[17] H. Wei, C. Chen, G. Zheng, K. Wu, V. Gayah, K. Xu, and Z. Li, "Presslight: Learning max pressure control to coordinate traffic signals in arterial network," in Proceedings of the 25th ACM SIGKDD International Conference on Knowledge Discovery \& Data Mining, 2019, pp. 1290-1298.
[18] L. Li, Y. Lv, and F.-Y. Wang, "Traffic signal timing via deep reinforcement learning," IEEE/CAA Journal of Automatica Sinica, vol. 3, no. 3, pp. 247-254, 2016.
[19] X. Liang, X. Du, G. Wang, and Z. Han, "A deep reinforcement learning network for traffic light cycle control," IEEE Transactions on Vehicular Technology, vol. 68, no. 2, pp. 1243-1253, 2019.
[20] D. Xing, Q. Zheng, Q. Liu, and G. Pan, "Tinylight: Adaptive traffic signal control on devices with extremely limited resources," arXiv preprint arXiv:2205.00427, 2022.
[21] R. Bhardwaj, A. R. Nambiar, and D. Dutta, "A study of machine learning in healthcare," in 2017 IEEE 41st Annual Computer Software and Applications Conference (COMPSAC), vol. 2. IEEE, 2017, pp. 236-241.
[22] P. Rajpurkar, E. Chen, O. Banerjee, and E. J. Topol, "Ai in health and medicine," Nature Medicine, vol. 28, no. 1, pp. 31-38, 2022.
[23] C.-H. Du, Y.-S. Chiang, K.-C. Tsai, L.-C. Liu, M.-F. Tsai, and C.-J. Wang, "Fridays: A financial risk information detecting and analyzing system," in Proceedings of the AAAI Conference on Artificial Intelligence, vol. 33, no. 01, 2019, pp. 9853-9854.
[24] X. Xiong, J. Sha, and L. Jin, "Optimizing coordinated vehicle platooning: An analytical approach based on stochastic dynamic programming," Transportation Research Part B: Methodological, vol. 150, pp. 482-502, 2021.
[25] M. Cao, V. O. Li, and Q. Shuai, "Book your green wave: Exploiting navigation information for intelligent traffic signal control," IEEE Transactions on Vehicular Technology, vol. 71, no. 8, pp. 8225-8236, 2022.
[26] Y. Li, Z. Li, H. Wang, W. Wang, and L. Xing, "Evaluating the safety impact of adaptive cruise control in traffic oscillations on freeways," Accident Analysis \& Prevention, vol. 104, pp. 137-145, 2017.
[27] C. Gershenson, "Self-organizing traffic lights," arXiv preprint nlin/0411066, 2004.
[28] T. V. Mathew and K. K. Rao, "Fundamental parameters of traffic flow," Introduction to Transportation Engineering; National Program on Technical Education and Learning (NPTEL): Mumbay, India, pp. 1-8, 2007.
[29] H. Wei, N. Xu, H. Zhang, G. Zheng, X. Zang, C. Chen, W. Zhang, Y. Zhu, K. Xu, and Z. Li, "Colight: Learning network-level cooperation for traffic signal control," in Proceedings of the 28th ACM International Conference on Information and Knowledge Management, 2019, pp. 1913-1922.
[30] J. Lee, J. Chung, and K. Sohn, "Reinforcement learning for joint control of traffic signals in a transportation network," IEEE Transactions on Vehicular Technology, vol. 69, no. 2, pp. 1375-1387, 2019.
[31] A. Oroojlooy, M. Nazari, D. Hajinezhad, and J. Silva, "Attendlight: Universal attention-based reinforcement learning model for traffic signal control," Advances in Neural Information Processing Systems, vol. 33, pp. 4079-4090, 2020.
[32] C. Chen, H. Wei, N. Xu, G. Zheng, M. Yang, Y. Xiong, K. Xu, and Z. Li, "Toward a thousand lights: Decentralized deep reinforcement learning for large-scale traffic signal control," in Proceedings of the AAAI Conference on Artificial Intelligence, vol. 34, no. 04, 2020, pp. 3414-3421.
[33] Z. Wang, H. Zhu, M. He, Y. Zhou, X. Luo, and N. Zhang, "Gan and multi-agent drl based decentralized traffic light signal control," IEEE Transactions on Vehicular Technology, vol. 71, no. 2, pp. 1333-1348, 2021.
[34] A. Boukerche, D. Zhong, and P. Sun, "A novel reinforcement learning-based cooperative traffic signal system through max-pressure control," IEEE Transactions on Vehicular Technology, vol. 71, no. 2, pp. 1187-1198, 2021.
[35] S. M. A. Shabestary and B. Abdulhai, "Adaptive traffic signal control with deep reinforcement learning and high dimensional sensory inputs: Case study and comprehensive sensitivity analyses," IEEE Transactions on Intelligent Transportation Systems, vol. 23, no. 11, pp. 20 021-20 035, 2022.
[36] S. Ghanadbashi and F. Golpayegani, "Using ontology to guide reinforcement learning agents in unseen situations," Applied Intelligence, vol. 52, no. 2, pp. 1808-1824, 2022.
[37] P. Mannion, J. Duggan, and E. Howley, "An experimental review of reinforcement learning algorithms for adaptive traffic signal control," Autonomic road transport support systems, pp. 47-66, 2016.
[38] E. Van der Pol and F. A. Oliehoek, "Coordinated deep reinforcement learners for traffic light control," Proceedings of learning, inference and control of multi-agent systems (at NIPS 2016), vol. 1, 2016.
[39] H. Wei, G. Zheng, H. Yao, and Z. Li, "Intellilight: A reinforcement learning approach for intelligent traffic light control," in Proceedings of the 24th ACM SIGKDD International Conference on Knowledge Discovery \& Data Mining, 2018, pp. 2496-2505.
[40] Y. Lin, X. Dai, L. Li, and F.-Y. Wang, "An efficient deep reinforcement learning model for urban traffic control," arXiv preprint arXiv:1808.01876, 2018.
[41] A. Paul and S. Mitra, "Exploring reward efficacy in traffic management using deep reinforcement learning in intelligent transportation system," ETRI Journal, vol. 44, no. 2, pp. 194-207, 2022.
[42] M. Aslani, S. Seipel, M. S. Mesgari, and M. Wiering, "Traffic signal optimization through discrete and continuous reinforcement learning with robustness analysis in downtown tehran," Advanced Engineering Informatics, vol. 38, pp. 639-655, 2018.
[43] M. Wang, Y. Xu, X. Xiong, Y. Kan, C. Xu, and M.-O. Pun, "ADLight: A universal approach of traffic signal control with augmented data using reinforcement learning," in Proceedings of 103th Transportation Research Board Annual Meeting (TRB 2023), 2023.
[44] S. Chiu, "Adaptive traffic signal control using fuzzy logic," in Proceedings of the Intelligent Vehicles92 Symposium, 1992, pp. 98-107.
[45] W. Du, J. Ye, J. Gu, J. Li, H. Wei, and G. Wang, "Safelight: A reinforcement learning method toward collisionfree traffic signal control," arXiv preprint arXiv:2211.10871, 2022.
[46] J. Schulman, F. Wolski, P. Dhariwal, A. Radford, and O. Klimov, "Proximal policy optimization algorithms," arXiv preprint arXiv:1707.06347, 2017.
[47] V. Mnih, A. P. Badia, M. Mirza, A. Graves, T. Lillicrap, T. Harley, D. Silver, and K. Kavukcuoglu, "Asynchronous methods for deep reinforcement learning," in International conference on machine learning. PMLR, 2016, pp. 1928-1937.
[48] J. Schulman, P. Moritz, S. Levine, M. Jordan, and P. Abbeel, "High-dimensional continuous control using generalized advantage estimation," arXiv preprint arXiv:1506.02438, 2015.
[49] M. Yuan, M.-O. Pun, and D. Wang, "Rényi state entropy maximization for exploration acceleration in reinforcement learning," IEEE Transactions on Artificial Intelligence, vol. 4, no. 5, pp. 1154-1164, 2023.
[50] K. Arulkumaran, M. P. Deisenroth, M. Brundage, and A. A. Bharath, "Deep reinforcement learning: A brief survey," IEEE Signal Processing Magazine, vol. 34, no. 6, pp. 26-38, 2017.
[51] T. M. Moerland, J. Broekens, A. Plaat, C. M. Jonker et al., "Model-based reinforcement learning: A survey," Foundations and Trends® in Machine Learning, vol. 16, no. 1, pp. 1-118, 2023.
[52] P. Alvarez Lopez, M. Behrisch, L. Bieker-Walz, J. Erdmann, Y.-P. Flötteröd, R. Hilbrich, L. Lücken, J. Rummel, P. Wagner, and E. Wießner, "Microscopic Traffic Simulation using SUMO," in 2019 IEEE Intelligent Transportation Systems Conference (ITSC). Maui, USA: IEEE, Nov. 2018, pp. 2575-2582.
[53] M. Bouadi, B. Jia, R. Jiang, X. Li, and Z.-Y. Gao, "Stability analysis of stochastic second-order macroscopic continuum models and numerical simulations," Transportation Research Part B: Methodological, vol. 164, pp. 193-209, 2022.
[54] C.-Y. Wang, A. Bochkovskiy, and H.-Y. M. Liao, "Yolov7: Trainable bag-of-freebies sets new state-of-the-art for real-time object detectors," in Proceedings of the IEEE/CVF conference on computer vision and pattern recognition, 2023, pp. 7464-7475.
[55] A. J. Miller, "Settings for fixed-cycle traffic signals," Journal of the Operational Research Society, vol. 14, no. 4, pp. 373-386, 1963.
[56] A. Kouvelas, K. Aboudolas, M. Papageorgiou, and E. B. Kosmatopoulos, "A hybrid strategy for real-time traffic signal control of urban road networks," IEEE Transactions on Intelligent Transportation Systems, vol. 12, no. 3, pp. 884-894, 2011.
[57] G. C. Goodwin, S. F. Graebe, M. E. Salgado et al., Control system design. Prentice Hall Upper Saddle River, 2001, vol. 240.


[^0]:    ${ }^{\text {§ }}$ Equal contribution

[^1]:    ${ }^{1}$ Our simulation code is open-sourced and available at https://github.com/Traffic-Alpha/CCDA-Light

