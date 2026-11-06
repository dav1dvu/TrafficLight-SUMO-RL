# DynamicLight: Two-Stage Dynamic Traffic Signal Timing 

Liang Zhang ${ }^{1}$ Yutong Zhang ${ }^{2}$ Shubin Xie ${ }^{1}$ Jianming Deng ${ }^{1}$ Chen Li ${ }^{3}$


#### Abstract

Reinforcement learning (RL) is gaining popularity as an effective approach for traffic signal control (TSC) and is increasingly applied in this domain. However, most existing RL methodologies are confined to a single-stage TSC framework, primarily focusing on selecting an appropriate traffic signal phase at fixed action intervals, leading to inflexible and less adaptable phase durations. To address such limitations, we introduce a novel two-stage TSC framework named DynamicLight. This framework initiates with a phase control strategy responsible for determining the optimal traffic phase, followed by a duration control strategy tasked with determining the corresponding phase duration. Experimental results show that DynamicLight outperforms state-of-the-art TSC models and exhibits exceptional model generalization capabilities. Additionally, the robustness and potential for real-world implementation of DynamicLight are further demonstrated and validated through various DynamicLight variants. The code is released at https://github.com/LiangZhang1996/DynamicLight.


## 1. Introduction

Signalized intersections dominate as the primary type of road junctions in urban landscapes, where traffic signal control (TSC) plays a pivotal role in ensuring effective traffic management. Established methods, exemplified by Fixed-Time (Koonce \& Rodegerdts, 2008), GreenWave (Török \& Kertész, 1996), SCATS (Lowrie, 1990), and SCOOT (Hunt et al., 1982), have undergone widespread implementation in urban environments, significantly contributing to the mitigation of traffic congestion.

[^0]With the rapid advancement of artificial intelligence and the growing abundance of available traffic data, such as surveillance camera feeds in recent years, the pattern of TSC has undergone substantial evolution. Among these changes, reinforcement learning (RL) techniques have driven significant progress within TSC. For example, CoLight (Wei et al., 2019b) demonstrates exceptional performance and scalability in large-scale TSC, while AttendLight (Oroojlooy et al., 2020), another innovative model, exhibits versatility in handling various intersection topologies. These pioneering developments underscore the transformative potential of emerging technologies in reshaping the future landscape of traffic management at signalized intersections.

Generally, RL-based methodologies significantly enhance TSC performance through three primary approaches. First, some methods contribute to the field by ingeniously designing effective state representations or reward functions, as exemplified by PressLight (Wei et al., 2019a) and Advanced-XLight (Zhang et al., 2022). These advancements aim to optimize decision-making processes within TSC, ensuring a more nuanced and responsive system. Second, developing advanced neural networks, as observed in FRAP (Zheng et al., 2019a) and CoLight (Wei et al., 2019b), significantly enhances transportation efficiency. These developments pave the way for more streamlined and adaptive control systems capable of responding dynamically to the complexities of urban traffic. Third, integrates advanced RL techniques, such as HiLight (Xu et al., 2021) and MetaLight (Zang et al., 2020). These approaches explore new horizons in learning and adaptation, pushing the limits of optimizing traffic flow and alleviating congestion.

Despite these remarkable advancements, prior studies still grapple with the challenge of insufficiently addressing inherent limitations within the existing TSC control framework. Contemporary advanced RL strategies for TSC predominantly employ a single-stage control framework. For each fixed action duration, an appropriate signal phase is determined, with the choice between maintaining the current phase or switching to a more suitable one. This mechanism mirrors control systems found in human-interactive games, such as Atari (Mnih et al., 2013). However, such a singlestage control framework exhibits two primary limitations. First, the duration of each phase is significantly influenced by the fixed action duration (Zhang et al., 2022; 2023), lack-
ing sufficient flexibility and variability in phase durations. Second, the duration of each phase cannot be ascertained until another phase is actuated. Therefore, there exists a critical need to develop models capable of supporting dynamic phase durations. Recognizing and overcoming these challenges is essential for unlocking the full potential of RL-based methodologies in revolutionizing TSC.

This study introduces a novel two-stage framework named DynamicLight to enhance the single-stage framework and achieve dynamic phase duration. The improvement involves integrating a duration control strategy that actively determines the phase duration, rather than allowing passive variation. Within such a new structure, one policy is dedicated to controlling the traffic phase, while another is responsible for determining the corresponding duration. This sophisticated two-stage approach promises to introduce a higher degree of adaptability and responsiveness to the dynamic nature of traffic conditions, marking a significant advancement in the realm of intelligent traffic management systems. The main contributions are organized as follows:

- Two-stage dynamic TSC framework: Introducing DynamicLight, an efficient two-stage control framework employing a dual-policy mechanism. This framework seamlessly integrates phase selection and duration determination, allowing for dynamic phase durations in TSC.
- Robust scalability of DynamicLight: Various DynamicLight variants are created by replacing the phase control strategy with an alternative one. These variants validate the effectiveness and robustness of our framework, highlighting its practical applicability.
- Superior performance beyond state-of-the-art (SOTA) models: Experimental results show that DynamicLight surpassed SOTA TSC models, establishing a new benchmark for advanced traffic control systems.

## 2. Related Work

### 2.1. Traditional Methods

In the realm of real-world TSC, commonly applied traditional methods exhibit a significant dependence on either manually crafted signal plans or rule-based systems.

FixedTime (Koonce \& Rodegerdts, 2008) is a traffic signal timing strategy that effectively regulates traffic signal operations by relying on predetermined values for cycle length, phase sequence, and phase split. GreenWave (Török \& Kertész, 1996) is designed to analyze applicable conditions of the Green-Wave traffic theory, employing a twophase signal control concept for optimization. This strategy allows vehicles to pass through multiple intersections consecutively on green lights, optimizing traffic flow on main roads. Actuated control (Cools et al., 2013) introduced a self-organizing mechanism that dynamically responds to varying traffic conditions. This innovation has improved traffic flow by enabling traffic signals to autonomously adapt based on pre-defined rules and real-time traffic data. Adaptive control systems, such as SCATS (Lowrie, 1990) and SCOOT (Hunt et al., 1982), employed a decision-making process to select optimal traffic plans based on real-time data obtained from loop sensors. Widely embraced in large urban settings, such adaptive control systems significantly enhance traffic flow and responsiveness by dynamically adjusting to the prevailing traffic conditions.

Recently, traditional optimization-based methodologies, such as Max Pressure (Varaiya, 2013) and MaxQueueLength (Zhang et al., 2023), employed max-pressure and max queue-length strategies to optimize TSC. These approaches have demonstrated significant efficacy in tackling complex congestion challenges at urban intersections, leading to a substantial enhancement in the overall efficiency of traffic management systems.

### 2.2. RL-based Methods

Several RL-based methodologies enhanced TSC performance by designing effective state representations of reward functions. LIT (Zheng et al., 2019b) made significant strides in optimizing TSC by introducing a streamlined approach to state and reward design. This innovative methodology proved to be highly effective, surpassing the performance of IntelliLight (Wei et al., 2018). PressLight (Wei et al., 2019a) advanced the capabilities of LIT and IntelliLight through the seamless integration of "pressure" into both the state and reward design. This integration significantly contributed to enhancing the overall TSC strategy, demonstrating its effectiveness in coordinating signals on arterial roadway networks. MPLight (Chen et al., 2020) enhanced FRAP (Zheng et al., 2019a) by incorporating "pressure" in the state representation and reward function design. AttentionLight (Zhang et al., 2023) employed queue length for both state representation and reward function, significantly surpassing FRAP. Advanced-XLight (Zhang et al., 2022) introduced effective running vehicle number and traffic movement pressure as the state representations, demonstrating SOTA performance.

Furthermore, some RL-based methods have significantly enhanced TSC performance by developing sophisticated network structures. FRAP (Zheng et al., 2019a) demonstrated exceptional skill in crafting phase features and adeptly capturing intricate relationships arising from phase competition in TSC. CoLight (Wei et al., 2019b) harnessed the capabilities of a graph attention network (Velickovic et al., 2017), specifically tailored to facilitate seamless cooperation at intersections, showcasing improved TSC efficacy. Attend-

Light (Oroojlooy et al., 2020) utilized an attention network to adeptly manage diverse intersection topologies.

Some other RL-based methodologies adopted advanced RL techniques to enhance model performance. DemoLight (Xiong et al., 2019) utilized imitation learning (Ho \& Ermon, 2016) to accelerate learning. HiLight (Xu et al., 2021) enabled each strategy to learn a high-level policy, optimizing the objective locally using hierarchical RL (Kulkarni et al., 2016). MetaLight (Zang et al., 2020) utilized metalearning (Finn et al., 2017) to efficiently and robustly adapt to changing traffic scenarios.

All the aforementioned methods utilized a single-stage control framework. However, the duration of a phase is solely influenced by the action duration, leading to a lack of adequate variability. Moreover, the single-stage framework lacks the capability to pre-determine the duration of each stage before initiating the next one. In this study, we introduce DynamicLight, a two-stage framework designed to improve upon the single-stage framework and enable dynamic phase durations.

## 3. Preliminaries

![](https://cdn.mathpix.com/cropped/1fe5f0b8-e3fe-4b77-862c-c8963850497d-03.jpg?height=490&width=804&top_left_y=1242&top_left_x=198)
Figure 1. Illustration of a standard intersection structure with four entry and four exit approaches (East, West, South, and North), each featuring three types of lanes (left, straight, and right). Subfigures depict (b) traffic movement signals, (c) signal phases, and (d) state representations for a comprehensive overview.

Traffic network. A typical representation of a traffic network involves a directed graph, with nodes corresponding to intersections and roads corresponding to edges. Figure 1 (a) illustrates a standard intersection structure within this graph. Each road is composed of three types of lanes (i.e., turning left, going straight, and turning right), acting as the fundamental units facilitating vehicle movement and determining the trajectory of each vehicle passing through the intersection. An incoming lane serves as the entry point for vehicles approaching the intersection, orchestrating the ini- tial flow of traffic. An outgoing lane provides a designated area for vehicles to seamlessly exit an intersection, thereby enhancing the overall efficiency of the traffic network.

Traffic movements and phases. A traffic movement refers to vehicles traveling at an intersection in a specific direction. In certain countries, vehicles making a right turn are allowed to proceed regardless of the signal but must come to a stop at a red light, as indicated by the black signals in Figure 1 (b). Additionally, each intersection has its own phase settings. A signal phase comprises a set of permitted traffic movements. As illustrated in Figure 1 (c), each of the four signal phases controls two traffic movements that do not conflict with each other. Once a phase is activated, its duration is the period during which it remains active. To comprehensively reflect the traffic environment, the state representations are lane-based, as depicted in Figure 1 (d).

Problem statement. In a multi-intersection TSC system, each intersection is managed by an RL agent. An agent observes the environment and takes actions involving phase and duration, which lead to receiving a reward. The objective function for all agents is to learn an optimal policy that maximizes their cumulative rewards. For ease of deployment, certain agents are designed to handle various intersection topologies, ensuring adaptability to different configurations and enhancing the overall versatility of the implemented system.

## 4. DynamicLight

DynamicLight, a two-stage TSC framework, utilizes one deep Q-network for both the phase and duration control to dynamically adjust phase durations. Specifically, the phase control is responsible for determining the optimal traffic phase, while the duration control is tasked with determining the duration of the selected phase. Figure 2 shows the overview architecture of DynamicLight.

### 4.1. DynamicLight Agent

State. Consider a TSC system with $N$ intersections $\mathcal{I}=$ $\left\{\mathcal{I}_{1}, \cdots, \mathcal{I}_{N}\right\}$. Here, $\mathcal{L}^{\text {in }}$ and $\mathcal{L}^{\text {out }}$ represent the sets of incoming and outgoing lanes, respectively, for a specific intersection. Seven state representations are utilized to describe the environment. Formally, let $\mathcal{S}_{l}=\left[s_{l, 1}, \cdots, s_{l, 7}\right]$ denote the set of all state descriptors, where $s_{l, i}, l \in \mathcal{L}^{i n}$ represents the $i$-th state representation on lane $l$. These state representations include the current phase ( $s_{l, 1}$ ), queue length $\left(s_{l, 2}\right)$, effective running vehicle number $\left(s_{l, 3}\right)$, and the number of vehicles under the segmented road (four segments of 100 meters each, i.e., $s_{l, 4}$ to $s_{l, 7}$ ).

![](https://cdn.mathpix.com/cropped/1fe5f0b8-e3fe-4b77-862c-c8963850497d-04.jpg?height=655&width=1667&top_left_y=238&top_left_x=202)
Figure 2. Overview architecture of DynamicLight. (a) The TSC environment facilitates DynamicLight by providing state representations $\mathcal{S}$, executing received actions $\left\langle a^{p}, a^{d}\right\rangle$, and generating new states $\mathcal{S}^{\prime}$ and rewards $r$. It serves as the essential interface for interaction, enabling the seamless flow of information and feedback between the agent and its environment. These transition tuples $\left\langle\mathcal{S}, a^{p}, a^{d}, r, \mathcal{S}^{\prime}\right\rangle$ at an intersection are collected as the replay memory. (b) Feature fusion involves acquiring states from the environment and embedding them into lane features. Subsequently, the lane features undergo phase feature fusion through a multi-head self-attention (MHA) mechanism. (c) Phase control utilizes phase features as inputs and employs a deep network to approximate the Q-values. (d) Duration control selects the phase feature corresponding to the predicted phase action in (c) and embeds it to predict the Q-values. The phase action and duration action are determined using argmax operation. Note that the networks in (b) and (c) are updated with mini-batches $\left\langle\mathcal{S}, a^{p}, r, \mathcal{S}^{\prime}\right\rangle$ from the replay memory. Similarly, the networks in (b) and (d) are updated with mini-batches $\left\langle\mathcal{S}, a^{d}, r, \mathcal{S}^{\prime}\right\rangle$.

Action. Define the phase and duration action spaces as $\mathcal{A}^{p}=\left\{a_{1}^{p}, a_{2}^{p}, \cdots, a_{4}^{p}\right\}$ and $\mathcal{A}^{d}=\left\{a_{1}^{d}, a_{2}^{d}, \cdots, a_{7}^{d}\right\}$, respectively. Each element in $\mathcal{A}^{p}$ corresponds to a specific signal phase type (e.g., Type A, B, C, or D), while each element in $\mathcal{A}^{d}$ represents the duration time of a phase. In this study, we extensively explored the duration action space and ultimately selected $\mathcal{A}^{d}=\{10,15,20,25,30,35,40\}$ seconds in Appendix A.1. At an intersection, the agent selects a phase action $a_{i}^{p}$ as its initial phase and subsequently maintains it for the duration of $a_{j}^{d}$. These two actions control the signal phase of the intersection, and the agent receives a reward based on its decisions. Through $N_{t}$ interactions, each agent learns and refines its control policies over time.

Reward. Both the phase and duration controls utilize negative intersection queue length as their rewards, with the reward for controlling an intersection denoted as $r=$ $-\sum s_{l, 2}$. Intuitively, DynamicLight seeks to minimize the average travel time by maximizing the reward.

### 4.2. Deep Q-Network Design

Feature fusion. The features of each state descriptor $s_{i, l}$ are initially embedded and concatenated to a lane feature:

$$
\mathbf{F}_{l}=\operatorname{Embed}\left(\operatorname{Embed}\left(s_{l, 1}\right) \oplus \cdots \oplus \operatorname{Embed}\left(s_{l, 7}\right)\right),
$$

where ⊕ denotes the concatenation operation. Various feature fusion methods, including addition (Zheng et al., 2019a), embedding with a multi-layer perceptron (MLP), and multi-head self-attention (MHA) (Vaswani et al., 2017), were explored in Appendix A.2. Finally, MHA was chosen due to its superior performance. Since each phase comprises two lanes ( $\mathbf{F}_{l_{1}}$ and $\mathbf{F}_{l_{2}}$ as illustrated in Figure 2 (c)), the averaged feature fusion for phase $p$ can be calculated by

$$
\mathbf{F}^{p}=\operatorname{Mean}\left(\operatorname{MHA}\left(\mathbf{F}_{l_{1}} \oplus \mathbf{F}_{l_{2}}\right)\right) .
$$

Note that the fused phase feature $\mathbf{F}^{p}$ serves as the input for Q-value prediction in both phase and duration controls.

Q-value prediction. All the fused phase features are modeled with MHA to capture their correlations, and the correlated features are embedded to generate Q-values for the phase control. Subsequently, the phase action with the maximum Q-value is selected. In practice, the phase control needs to complete its task before the duration control, as selecting an appropriate duration depends on the determined phase.

Next, the fused phase feature $\mathbf{F}^{p}$ and the pre-determined phase action serve as inputs to the duration control. The four features are concatenated, and the result is multiplied by the representation of the phase action to extract the correspond-
ing phase feature. The extracted phase feature is further embedded to obtain Q-values. Finally, the duration action with the maximum Q-value is selected. The final embedding is shared across different phases, enabling it to handle various types of phase features and benefit from shared experiences (see details in Appendix A.3). For more information on DynamicLight architecture, see Appendix A.4.

### 4.3. Training Procedure

For the TSC system with $N$ intersections, the control process for the $n$-th intersection can be represented by a Markov decision process, denoted by the tuple $\mathcal{M}_{n}=$ $\left\langle\mathcal{S}, a^{p}, a^{d}, r, \gamma\right\rangle$, where $\mathcal{S}$ denotes a set of state representations, $a^{p} \in \mathcal{A}^{p}, a^{d} \in \mathcal{A}^{d}, r$ is a reward function, and $\gamma$ represents a discount factor at the $n$-th intersection. Then, the collected replay memory can be denoted as $\mathcal{M}=\bigcup_{n \in N} \mathcal{M}_{n}$.

Let $\phi$ represent the parameters of the feature fusion network, $\boldsymbol{\theta}_{1}$ and $\boldsymbol{\theta}_{2}$ denote the parameters of neural networks for action and duration controls, respectively. These parameters are utilized to approximate the Q-value function of the RL agent. Then, the temporal difference loss for phase control can be calculated as follows:

$$
\mathcal{L}\left(\boldsymbol{\phi}, \boldsymbol{\theta}_{1}\right)=\mathbb{E}_{\left(\mathcal{S}, a^{p}, r, \mathcal{S}^{\prime}, \gamma\right) \sim \mathcal{M}}\left[\left(y-Q\left(\mathcal{S}, a^{p} ; \boldsymbol{\phi}, \boldsymbol{\theta}_{1}\right)\right)^{2}\right],
$$

where $Q(\cdot)$ represents the Q-value function, and $y$ is the target Q-value, which is calculated as

$$
y=r+\gamma \max _{a^{p \prime}} Q\left(\mathcal{S}^{\prime}, a^{p \prime} ; \phi^{-}, \boldsymbol{\theta}_{1}^{-}\right) .
$$

Here, $\mathcal{S}^{\prime}$ and $a^{p \prime}$ denote the next state and action of phase control, respectively, and $\phi^{-}$and $\boldsymbol{\theta}_{1}^{-}$represent the parameters of their target networks (Van Hasselt et al., 2016). Finally, the gradients of phase control can be updated by

$$
\boldsymbol{\phi} \leftarrow \boldsymbol{\phi}-\alpha \nabla_{\boldsymbol{\phi}} \mathcal{L}\left(\boldsymbol{\phi}, \boldsymbol{\theta}_{1}\right),
$$

and

$$
\boldsymbol{\theta}_{1} \leftarrow \boldsymbol{\theta}_{1}-\beta \nabla_{\boldsymbol{\theta}_{1}} \mathcal{L}\left(\boldsymbol{\phi}, \boldsymbol{\theta}_{1}\right),
$$

where $\alpha$ and $\beta$ represent the learning rates for the feature fusion network and phase control strategy, respectively. Similarly, the parameters of DynamicLight's duration control strategy $\boldsymbol{\theta}_{2}$ can be updated in the same manner.

Algorithm 1 illustrates the training procedure of DynamicLight. To enhance the training of DynamicLight, a variety of techniques have been employed. The impact of these techniques on the training effectiveness is detailed in Appendix A.5. Furthermore, during the training of phase control, a fixed duration action was utilized, which also influenced the model's performance. For further information on this aspect, refer to Appendix A.6.

```
Algorithm 1 Training procedure of DynamicLight.
Initialization: the Parameters of \(\boldsymbol{\phi}, \boldsymbol{\theta}_{1}\) and \(\boldsymbol{\theta}_{2}\), discount
factor \(\gamma\), replay buffer \(\mathcal{M}\), and the time steps \(T_{1}\) and \(T_{2}\) for
DynamicLight updating
    for \(t=1 \rightarrow T\) do
        Select phase and duration actions according to their
        policies and receive reward \(r\), new state \(\mathcal{S}^{\prime}\)
        Store the transition tuple \(\left\langle\mathcal{S}, a^{p}, a^{d}, r, \mathcal{S}^{\prime}\right\rangle\) to \(\mathcal{M}\)
        Sample a random mini-batch from \(\mathcal{M}\)
        if \(t<T_{1}\) then
            Update parameters \(\boldsymbol{\phi}\) and \(\boldsymbol{\theta}_{1}\) using Eqs (2)-(4)
        else if \(t<T_{2}\) then
            Fix parameter \(\boldsymbol{\phi}\) and update parameters \(\boldsymbol{\theta}_{2}\)
        else
            Update parameters \(\boldsymbol{\phi}, \boldsymbol{\theta}_{1}\), and \(\boldsymbol{\theta}_{2}\)
        end if
        Update the parameters of target networks
        \(t \leftarrow t+1\)
        \(\mathcal{S} \leftarrow \mathcal{S}^{\prime}\)
    end for
```


## 5. Experiments

CityFlow (Zhang et al., 2019), an open-source platform supporting large-scale TSC simulations, utilizes a structure where each green signal is succeeded by a five-second red signal to facilitate signal phase transition. In this section, we primarily conducted extensive experiments on CityFlow to answer the following research questions (RQ):

- RQ1: How does the performance of DynamicLight compare with that of SOTA approaches?
- RQ2: How does the scalability of DynamicLight?
- RQ3: Is the duration control strategy effective?
- RQ4: Can DynamicLight be effectively applied to various intersection topologies?

Datasets. Both real-world and synthetic datasets were utilized to validate the effectiveness of the DynamicLight framework in our experiments. Each traffic dataset includes a road network dataset, providing details about the traffic network, and a traffic flow dataset, illustrating the movement of vehicles across the network along predetermined routes.

- Real-world datasets consist of seven traffic flow datasets. Three datasets from Jinan (JN) are labeled as JN1, JN2, and JN3. Two datasets from Hangzhou (HZ) are denoted as HZ1 and HZ2. Additionally, two datasets from New York (NY) are identified as NY1 and NY2. The intersections in the road networks of JN, HZ, and NY share the same topologies as depicted in Figure 1 (a).

![](https://cdn.mathpix.com/cropped/1fe5f0b8-e3fe-4b77-862c-c8963850497d-06.jpg?height=548&width=812&top_left_y=230&top_left_x=193)
Figure 3. Visual depiction of the number of vehicle entries in both real-world and synthetic datasets.

- Synthetic datasets comprise six traffic flow datasets for three distinct intersection topologies, denoted as SYN1-1, SYN1-2, SYN2-1, SYN2-2, SYN3-1, and SYN3-2. Their road network is identical to that in JN. Each traffic flow dataset was randomly generated based on statistical analysis of real-world datasets with turn ratios of 10\% (left), 60\% (straight), and 30\% (right). Figure 5 (a) shows the three intersection topologies.

Figure 3 visually presents the distinct arrival rates and travel patterns exhibited by each traffic flow dataset, encompassing both real-world and synthetic datasets. The diversity observed across these datasets highlights the robustness and comprehensiveness of our experiments.

Hyperparameter settings. The Adam optimizer was employed as an optimization function for both phase and duration control with a learning rate of $1 \mathrm{e}-3$. The memory size of the replay buffer and the discount factor $\gamma$ were set to 12,000 and 0.8, respectively. DynamicLight underwent training for 100 epochs per episode, with a total of 200 episodes. In both the training and testing phases, each episode simulated traffic conditions for 60 minutes.

Metrics. Average travel time (ATT), a commonly used performance measure, such as FRAP (Zheng et al., 2019a) and Advanced-XLight (Zhang et al., 2022), was utilized as the evaluation metric in this study. To enhance the reliability of our experimental assessment, we averaged ATT over the final ten testing episodes, conducted three sets of independent experiments, and reported the average results.

### 5.1. Evaluation Results (RQ1)

Various TSC optimization methods were employed to facilitate a comprehensive evaluation. FixedTime, Max Pressure, and Max QueueLength are representative of traditional TSC methods. In contrast, FRAP, MPLight, PRGLight, CoLight, AttentionLight, and Advanced-CoLight represent superior RL-based TSC optimization methods. Note that Advanced-CoLight was the SOTA model, achieving the best performance among all the baseline models until now.

Table 1 presents the evaluation results of the ATT metric for DynamicLight and the aforementioned baseline models across real-world datasets. Our proposed DynamicLight surpasses Advanced-CoLight, establishing a new SOTA performance for TSC. In particular, In Table 1, DynamicLight outperformed Advanced-CoLight in ATT results on the JN and HZ datasets, exhibiting improvements of 4.25\% on JN1, 5.32\% on JN2, 4.71\% on JN3, and improvements of 3.46\% and 3.28\% on HZ1 and HZ2, respectively. For the results on the NY dataset, DynamicLight demonstrated a 1.39\% improvement on NY1 and a reduction of 2.57\% on NY2. Overall, DynamicLight outperforms all baselines on six out of seven real-world datasets, highlighting the effectiveness of the proposed two-stage framework and setting a new benchmark for TSC optimization.

### 5.2. Scalability Exploration (RQ2)

To address RQ2, we integrated the proposed two-stage framework with various single-stage models to explore the scalability of DynamicLight. Refer to Appendices B. 1 and B. 2 for additional details of DynamicLight variants.

- DynamicLight-Rand applies a random policy (Rand) as the phase control policy, with the negative queue length as the reward.
- DynamicLight-FT uses FixedTime (FT) as the phase control strategy and the negative queue length as the reward.
- DynamicLight-MP employs Max Pressure (MP) as the phase control policy, utilizing the negative absolute pressure as the reward function in the duration control strategy to maintain a consistent optimization target.
- DynamicLight-MQL adopts max queue-length (MQL) for the phase control and employs the negative queue length as the reward.
- DynamicLight-Lite originates from DynamicLightMQL, streamlining the network of the duration control and reducing the total parameters from 6, 376 to 19.

The results presented in Figure 4 illustrate the performance of DynamicLight variants. DynamicLight-MQL outperforms the previous SOTA model, Advanced-CoLight. The superiority of DynamicLight-FT over FRAP, despite having a fixed cyclical phase order, emphasizes the crucial

Table 1. Evaluation results of ATT metric (in seconds) for DynamicLight vs. other baseline models.
| Model | JN dataset |  |  | HZ dataset |  | NY dataset |  |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- |
|  | JN1 | JN2 | JN3 | HZ1 | HZ2 | NY1 | NY2 |
| FixedTime (Koonce \& Rodegerdts, 2008) | 429.27 | 370.34 | 384.89 | 497.87 | 408.31 | 1507.12 | 1733.30 |
| Max Pressure (Varaiya, 2013) | 274.99 | 246.41 | 244.63 | 289.55 | 349.85 | 1179.55 | 1536.17 |
| Max QueueLength (Zhang et al., 2023) | 268.87 | 240.02 | 238.51 | 284.32 | 325.44 | 1197.59 | 1551.46 |
| FRAP (Zheng et al., 2019a) | 299.56 | 268.57 | 269.20 | 308.73 | 355.80 | 1192.23 | 1470.51 |
| MPLight (Chen et al., 2020) | 297.68 | 274.32 | 268.00 | 313.16 | 355.35 | 1321.40 | 1642.05 |
| PRGLight (Chenguang et al., 2021) | 291.27 | 257.52 | 261.74 | 301.06 | 369.98 | 1283.37 | 1472.73 |
| CoLight (Wei et al., 2019b) | 271.17 | 251.22 | 248.87 | 300.07 | 339.76 | 1065.64 | 1367.54 |
| AttentionLight (Zhang et al., 2023) | 254.82 | 239.68 | 236.62 | 283.64 | 316.38 | 1013.78 | 1401.32 |
| Advanced-CoLight (Zhang et al., 2022) | 246.42 | 233.72 | 229.47 | 271.64 | 313.51 | 970.05 | 1300.62 |
| DynamicLight | 235.95 | 221.29 | 218.66 | 262.24 | 303.23 | 956.59 | 1334.92 |
| Improvement | ↑ 4.25\% | ↑ 5.32\% | ↑ 4.71\% | ↑ 3.46\% | ↑ 3.28\% | ↑ 1.39\% | ↓2.57\% |


${ }^{\star}$ The values highlighted in bold represent the maximum values among all compared models.

![](https://cdn.mathpix.com/cropped/1fe5f0b8-e3fe-4b77-862c-c8963850497d-07.jpg?height=350&width=814&top_left_y=1051&top_left_x=191)
Figure 4. Performance comparison of DynamicLight variants (ATT in seconds).

role of the dynamic two-stage framework. DynamicLightLite, representing a trade-off between performance and computational cost, achieves comparable results to AdvancedCoLight with only 19 parameters, further affirming the effectiveness of the two-stage framework. The learning prowess and efficiency of the duration control strategy are underscored by DynamicLight-Rand, which exhibits satisfactory performance with random selection as the phase control strategy. Overall, these results validate the robust scalability of DynamicLight.

### 5.3. Ablation Studies (RQ3)

Effects of duration control strategy. To evaluate the effectiveness of the duration control strategy, we conducted performance comparisons for DynamicLight and its variants using real-world datasets. In the scenario without the duration control (i.e., w/o duration), the TSC is considered a single-stage framework with only the phase control, where the action duration time is fixed at 15 seconds. Table 2 and Table B. 2 show the impacts of their duration controls. Com-

Table 2. Performance comparisons of DynamicLight and its variants with and without duration control (ATT in seconds).
| Model | JN dataset |  | HZ dataset |
| :--- | :--- | :--- | :--- |
|  | JN1 | JN2 | HZ1 |
| w/o duration | 244.28 | 231.82 | 270.29 |
|  | 235.95 | 221.29 | 262.24 |
|  | (↑ 3.41\%) | (↑ 4.54\%) | (↑ 2.98\%) |
| w/o duration | 559.49 | 506.72 | 560.08 |
|  | 348.48 | 322.78 | 372.91 |
| DynamicLight-Rand | (↑ 37.71\%) | (↑ 36.03\%) | (↑ 33.42\%) |
| w/o duration | 429.27 | 370.34 | 497.87 |
|  | 279.99 | 281.87 | 320.49 |
| DynamicLight-FT | (↑ 34.78\%) | (↑ 23.89\%) | (↑ 35.63\%) |
| w/o duration | 274.99 | 246.41 | 289.55 |
|  | 253.52 | 240.77 | 281.45 |
| DynamicLight-MP | (↑ 7.81\%) | (↑ 2.29\%) | (↑ 2.80\%) |
| w/o duration | 268.87 | 240.02 | 284.32 |
|  | 241.56 | 230.63 | 272.19 |
| DynamicLight-MQL | (↑ 10.16\%) | (↑ 3.91\%) | (↑ 4.27\%) |


pared to DynamicLight without a duration control, DynamicLight with a two-stage framework improved ATT by 3.41\%, $4.54 \%$, and $2.98 \%$ on the JN1, JN2, and HZ1 datasets. Similarly, the ATT of the four variants of DynamicLight (DynamicLight-MQL, DynamicLight-MP, DynamicLightFT, and DynamicLight-Rand) using the two-stage framework all exceed those of the single-stage framework without duration control. In particular, for DynamicLight-Rand, the ATT demonstrated an improvement of more than 33\% across the three real-world datasets. Overall, DynamicLight and its variants exhibit superior performance, affirming the efficacy of the proposed two-stage framework.

Table 3. Examining the learning capability of the duration control strategy for DynamicLight and its variants with maintaining the duration strategy in training and changing phase strategy to FixedTime in testing (ATT in seconds).
| Model | JN dataset |  | HZ dataset |
| :--- | :--- | :--- | :--- |
|  | JN1 | JN2 | HZ1 |
| DynamicLight | 263.90 | 245.24 | 328.31 |
| DynamicLight-Rand | 301.82 | 277.65 | 322.79 |
| DynamicLight-FT | 279.99 | 281.87 | 320.49 |
| DynamicLight-MP | 283.80 | 264.45 | 310.69 |
| DynamicLight-MQL | 270.32 | 250.09 | 309.14 |
| DynamicLight-Lite | 277.61 | 254.02 | 506.53 |


Learning capabilities of duration control strategy. To further investigate the effects of the duration control strategy, FixedTime was set as the phase control strategy for DynamicLight and its variants after training, to eliminate the impact of the phase strategy on performance in testing. Table 3 and Table B. 3 present the evaluation results of their learning capabilities on real-world datasets. As shown in Table 3, the ATT of the duration control was significantly influenced by the selection of phase controls during the training phase. DynamicLight and DynamicLight-Lite achieved the two minimum ATT values on the JN1 and JN2 datasets, specifically 263.90 and 245.24, respectively, and DynamicLight-MQL obtained the minimum ATT (309.14) on the HZ1 dataset. These results illustrated the effectiveness of the duration control, demonstrating its ability to outperform RL-based methods even without optimizing phase order.

### 5.4. Case Studies on Intersection Topologies (RQ4)

To assess the capabilities of DynamicLight and its variants in handling various traffic scenarios, three sets of synthetic datasets were utilized, each featuring distinct intersection topologies as illustrated in Figure 5 (a).

Figure 5 (b) and Table B. 4 compare the performance of DynamicLight variants with CoLight and Advanced-CoLight. The results indicate that DynamicLight, DynamicLightMQL, and DynamicLight-Lite exhibit satisfactory performance, with their ATTs surpassing all baseline methods, and ranking in the top three among all models. Note that TSC models, such as FRAP and MPLight, lack the capabilities to effectively handle such intersections. In contrast, DynamicLight and its variants achieved SOTA performance on the three synthetic datasets, highlighting their exceptional capabilities in handling various intersection topologies.

Figure 5 (c) illustrates the ATT ratio of DynamicLight-MQL on the synthetic datasets. DynamicLight-MQL demonstrates effective adaptation to various intersection topologies, indicating its potential for training on one topology

![](https://cdn.mathpix.com/cropped/1fe5f0b8-e3fe-4b77-862c-c8963850497d-08.jpg?height=1066&width=821&top_left_y=238&top_left_x=1066)
Figure 5. (a) Illustration of three different intersection topologies. (b) Performance comparison of DynamicLight variants with baseline models. (c) Comparison of ATT ratio on synthetic datasets, the error bars represent a 95\% confidence interval for ATT ratio.

(Topology 1 in Figure 5 (a)) and successfully transferring that knowledge to others (Topologies 2 and 3). This transferability allows for training the model on a small scale in the real world to reduce costs while deploying it broadly.

## 6. Conclusion

This study introduced a two-stage TSC framework called DynamicLight, utilizing one deep Q-network to dynamically adjust phase durations. DynamicLight begins with a phase control responsible for determining the optimal traffic phase and subsequently employs a duration control to determine the corresponding phase duration. Extensive experiments were conducted on both real-world and synthetic datasets to validate the effectiveness of DynamicLight. The experimental results demonstrate that DynamicLight achieved SOTA performance compared to all baselines, setting a new benchmark for advanced traffic control systems. Furthermore, DynamicLight variants were employed to verify the robustness of our framework, highlighting its significant potential for real-world deployment.

DynamicLight has two main limitations. Firstly, its training process, involving the cooperation of two distinct control strategies, demands extensive calculations to achieve optimal results. Secondly, DynamicLight lacks the capability to incorporate information from neighboring intersections, thus missing out on the benefits of coordinated intersection cooperation. In the future, we plan to develop an enhanced version of DynamicLight that can exchange information with neighboring intersections to improve performance.

## Impact Statements

In the realm of RL-based TSC methodologies, the two-stage DynamicLight framework and its variants exhibit superior suitability for real-world deployment compared to conventional one-stage control approaches. This assertion is underpinned by three pivotal aspects:

- Definitive Phase Duration: Unlike traditional one-stage control systems, DynamicLight provides the capability to prescribe fixed phase durations. This feature enhances predictability and consistency in traffic management, presenting a crucial factor in real-world traffic scenarios.
- Optimized Cyclical Control: The two-stage architecture of DynamicLight facilitates optimized cyclical control, a feature not supported by traditional one-stage RL-based methods. This optimization is integral for deploying control systems in real-world settings that are readily acceptable and user-friendly.
- Versatility Across Diverse Intersection Topologies: A significant advantage of DynamicLight's variants is their adaptability to various intersection topologies. This versatility is paramount in real-world settings where intersection configurations are not uniform and require a flexible control system.

Beyond focusing solely on model performance metrics, DynamicLight and its variants prioritize practical applicability. DynamicLight aims to accelerate the integration and advancement of RL methodologies in real-world traffic control applications, bridging the gap between theoretical models and their practical deployment in dynamic and unpredictable urban traffic environments.

## References

Chen, C., Wei, H., Xu, N., Zheng, G., Yang, M., Xiong, Y., Xu, K., and Li, Z. Toward a thousand lights: Decentralized deep reinforcement learning for large-scale traffic signal control. In Proceedings of the AAAI Conference on Artificial Intelligence, volume 34, pp. 3414-3421, 2020.

Chenguang, Z., Xiaorong, H., and Gang, W. PRGLight: A novel traffic light control framework with pressurebased-reinforcement learning and graph neural network. In IJCAI 2021 Reinforcement Learning for Intelligent Transportation Systems (RLAITS) Workshop, 2021.

Cools, S.-B., Gershenson, C., and D'Hooghe, B. Selforganizing traffic lights: A realistic simulation. In Advances in applied self-organizing systems, pp. 45-55. Springer, 2013.

Finn, C., Abbeel, P., and Levine, S. Model-agnostic metalearning for fast adaptation of deep networks. In International conference on machine learning, pp. 1126-1135. PMLR, 2017.

Ho, J. and Ermon, S. Generative adversarial imitation learning. Advances in neural information processing systems, 29, 2016.

Hunt, P., Robertson, D., Bretherton, R., and Royle, M. C. The SCOOT on-line traffic signal optimisation technique. Traffic Engineering \& Control, 23(4), 1982.

Koonce, P. and Rodegerdts, L. Traffic signal timing manual. Technical report, United States. Federal Highway Administration, 2008.

Kulkarni, T. D., Narasimhan, K., Saeedi, A., and Tenenbaum, J. Hierarchical deep reinforcement learning: Integrating temporal abstraction and intrinsic motivation. Advances in neural information processing systems, 29, 2016.

Lowrie, P. Scats: A traffic responsive method of controlling urban traffic. Sales information brochure published by Roads \& Traffic Authority, Sydney, Australia, 1990.

Mnih, V., Kavukcuoglu, K., Silver, D., Graves, A., Antonoglou, I., Wierstra, D., and Riedmiller, M. Playing atari with deep reinforcement learning. arXiv preprint arXiv:1312.5602, 2013.

Oroojlooy, A., Nazari, M., Hajinezhad, D., and Silva, J. AttendLight: Universal attention-based reinforcement learning model for traffic signal control. Advances in Neural Information Processing Systems, 33:4079-4090, 2020.

Török, J. and Kertész, J. The green wave model of twodimensional traffic: Transitions in the flow properties and in the geometry of the traffic jam. Physica A: Statistical Mechanics and its Applications, 231(4):515-533, 1996.

Van Hasselt, H., Guez, A., and Silver, D. Deep reinforcement learning with double Q-learning. In Proceedings of the AAAI conference on artificial intelligence, volume 30, 2016.

Varaiya, P. Max pressure control of a network of signalized intersections. Transportation Research Part C: Emerging Technologies, 36:177-195, 112013.

Vaswani, A., Shazeer, N., Parmar, N., Uszkoreit, J., Jones, L., Gomez, A. N., Kaiser, Ł., and Polosukhin, I. Attention is all you need. Advances in neural information processing systems, 30, 2017.

Velickovic, P., Cucurull, G., Casanova, A., Romero, A., Lio, P., and Bengio, Y. Graph attention networks. stat, 1050: 20, 2017.

Wang, Z., Schaul, T., Hessel, M., Hasselt, H., Lanctot, M., and Freitas, N. Dueling network architectures for deep reinforcement learning. In International conference on machine learning, pp. 1995-2003. PMLR, 2016.

Wei, H., Zheng, G., Yao, H., and Li, Z. IntelliLight: A reinforcement learning approach for intelligent traffic light control. In Proceedings of the 24th ACM SIGKDD International Conference on Knowledge Discovery \& Data Mining, pp. 2496-2505, 2018.

Wei, H., Chen, C., Zheng, G., Wu, K., Gayah, V., Xu, K., and Li, Z. PressLight: Learning max pressure control to coordinate traffic signals in arterial network. In Proceedings of the 25th ACM SIGKDD International Conference on Knowledge Discovery \& Data Mining, pp. 1290-1298, 2019a.

Wei, H., Xu, N., Zhang, H., Zheng, G., Zang, X., Chen, C., Zhang, W., Zhu, Y., Xu, K., and Li, Z. CoLight: Learning network-level cooperation for traffic signal control. In Proceedings of the 28th ACM International Conference on Information and Knowledge Management, pp. 1913-1922, 2019b.

Xiong, Y., Zheng, G., Xu, K., and Li, Z. Learning traffic signal control from demonstrations. In Proceedings of the 28th ACM International Conference on Information and Knowledge Management, pp. 2289-2292, 2019.

Xu, B., Wang, Y., Wang, Z., Jia, H., and Lu, Z. Hierarchically and cooperatively learning traffic signal control. In Proceedings of the AAAI Conference on Artificial Intelligence, volume 35, pp. 669-677, 2021.

Zang, X., Yao, H., Zheng, G., Xu, N., Xu, K., and Li, Z. MetaLight: Value-based meta-reinforcement learning for traffic signal control. In Proceedings of the AAAI Conference on Artificial Intelligence, volume 34, pp. 1153-1160, 2020.

Zhang, H., Feng, S., Liu, C., Ding, Y., Zhu, Y., Zhou, Z., Zhang, W., Yu, Y., Jin, H., and Li, Z. CityFlow: A multiagent reinforcement learning environment for large scale city traffic scenario. In The World Wide Web Conference, pp. 3620-3624, 2019.

Zhang, L., Wu, Q., Shen, J., Lü, L., Du, B., and Wu, J. Expression might be enough: Representing pressure and demand for reinforcement learning based traffic signal control. In Proceedings of the 39th International Conference on Machine Learning, volume 162 of Proceedings of Machine Learning Research, pp. 26645-26654. PMLR, 17-23 Jul 2022.

Zhang, L., Xie, S., and Deng, J. Leveraging queue length and attention mechanisms for enhanced traffic signal control optimization. In Joint European Conference on Machine Learning and Knowledge Discovery in Databases, pp. 141-156. Springer, 2023.

Zheng, G., Xiong, Y., Zang, X., Feng, J., Wei, H., Zhang, H., Li, Y., Xu, K., and Li, Z. Learning phase competition for traffic signal control. In Proceedings of the 28th ACM International Conference on Information and Knowledge Management, pp. 1963-1972, 2019a.

Zheng, G., Zang, X., Xu, N., Wei, H., Yu, Z., Gayah, V., Xu, K., and Li, Z. Diagnosing reinforcement learning for traffic signal control. arXiv preprint arXiv:1905.04716, 2019b.

## Supplementary Materials <br> DynamicLight: Two-Stage Dynamic Traffic Signal Timing

## A. Model Study Details

In our model study, we employ both DynamicLight and DynamicLight-MQL (see Appendix B.1) to gain comprehensive insights. While DynamicLight is explored to understand its training dynamics, DynamicLight-MQL is adopted as a foundational model due to its simplicity, efficiency, and notably greater stability compared to traditional RL models. This choice effectively reduces the impact of instability factors often encountered in RL-based approaches.

## A.1. Duration Action Space Survey

To thoroughly assess the flexibility of duration control, we evaluate DynamicLight-MQL across five distinct sets of duration action spaces, described as follows: $\mathcal{D}_{1}=\{10,20,30,40\}$ seconds; $\mathcal{D}_{2}=\{10,15,20,25,30,35,40\}$ seconds; $\mathcal{D}_{3}=\{10,13,16,19,22,25,28,31,34,37,40\}$ seconds; $\mathcal{D}_{4}=\{10,15,20,25,30,35,40,45,50,55,60\}$ seconds; and $\mathcal{D}_{5}=\{10,15,20\}$ seconds. The performance of DynamicLight-QML under these varying duration action spaces is detailed in Table A.1. For our study, $\mathcal{D}_{2}$ is chosen as the default duration action space. This selection is based on its balanced range and performance, offering a comprehensive view of the model's capabilities in handling diverse traffic scenarios.

Table A.1. Performance comparison of DynamicLight-MQL across different duration action spaces (ATT in seconds).
| Duration action space | JN dataset |  |  | HZ dataset |  |
| :--- | :--- | :--- | :--- | :--- | :--- |
|  | JN1 | JN2 | JN3 | HZ1 | HZ2 |
| $\mathcal{D}_{1}$ | 245.01 | 230.77 | 228.00 | 272.71 | 303.96 |
| $\mathcal{D}_{2}$ | 241.56 | 230.63 | 225.31 | 272.19 | 303.92 |
| $\mathcal{D}_{3}$ | 241.47 | 229.38 | 227.88 | 273.64 | 305.14 |
| $\mathcal{D}_{4}$ | 242.73 | 229.53 | 226.14 | 271.91 | 304.61 |
| $\mathcal{D}_{5}$ | 247.43 | 228.83 | 226.14 | 272.37 | 311.63 |


## A.2. Feature Fusion Methods Selection

We conducted evaluations on four distinct phase feature fusion methods, each with its unique approach to integrating lane features for phase representation:

- Fusion1: This method employs multi-head self-attention (MHA) (Vaswani et al., 2017) to process features from participating lanes, followed by averaging these features to derive the phase feature. DynamicLight and its variants, excluding DynamicLight-Lite, utilize this method.
- Fusion2: In this approach, the features of participating lanes are directly added together to form the phase feature. This method is adopted by FRAP (Zheng et al., 2019a) and DynamicLight-Lite.
- Fusion3: This method applies MHA to both the participating lane features and their average to obtain the phase feature. AttendLight (Oroojlooy et al., 2020) uses this fusion technique.
- Fusion4: Here, the participating lane features are first concatenated along the final axis, and then a single MLP is used to embed them into a uniform dimension.

The performance of DynamicLight-MQL with these different phase feature fusion methods is detailed in Table A.2. Our findings indicate that DynamicLight-QML achieves optimal performance with Fusion1. Consequently, we have selected Fusion1 as the default method in our neural network design, considering its effectiveness in integrating lane features for phase representation.

Table A.2. Performance comparison of DynamicLight-MQL across different phase feature fusion methods (ATT in seconds).
| Feature fusion method | JN dataset |  |  | HZ dataset |  |
| :--- | :--- | :--- | :--- | :--- | :--- |
|  | JN1 | JN2 | JN3 | HZ1 | HZ2 |
| Fusion1 | 241.56 | 230.63 | 225.31 | 272.19 | 303.92 |
| Fusion2 | 244.07 | 235.01 | 231.57 | 276.92 | 309.91 |
| Fusion3 | 242.09 | 228.42 | 225.69 | 274.16 | 306.36 |
| Fusion4 | 245.39 | 233.66 | 228.17 | 276.87 | 306.97 |


## A.3. Effects of Parameter Sharing for Duration Q-value Prediction

The component responsible for predicting duration Q-values in our model is designed to be potentially shared across different phases. To understand the impact of this design choice, we conducted evaluations both with and without parameter sharing in this module. The results of these evaluations are presented in Table A.3. Our findings reveal that sharing the parameters of the duration Q-value prediction module can indeed enhance the overall performance of the model. This suggests that parameter sharing in this context not only streamlines the model but also contributes positively to its effectiveness.

Table A.3. Performance comparison of DynamicLight-MQL with and without parameter sharing (ATT in seconds).
| Config | JN dataset |  |  | HZ dataset |  |
| :--- | :--- | :--- | :--- | :--- | :--- |
|  | JN1 | JN2 | JN3 | HZ1 | HZ2 |
| w/o sharing | 245.30 | 233.38 | 227.73 | 275.05 | 310.38 |
| w sharing | 241.56 | 230.63 | 225.31 | 272.19 | 303.92 |


## A.4. DynamicLight Network Details

The architecture of the DynamicLight network is outlined as follows:

- Feature fusion. Each incoming lane's characteristics, denoted as $s_{l, i}$ (where $i \in \mathbb{N}^{+}, N=7$ ), are initially embedded. These embeddings are then concatenated to form a lane feature:
$$
\mathbf{F}_{l}=\operatorname{Embed}\left(\operatorname{Embed}\left(s_{l, 1}\right) \oplus \ldots \operatorname{Embed}\left(s_{l, 7}\right)\right),
$$
where symbol ⊕ denotes the concatenation operation, and there are a total of $520((1 \times 4+4) \times 7+(28 \times 16+16))$ parameters. Multi-head self-attention (MHA) (Vaswani et al., 2017) is employed to integrate features from all incoming lanes relevant to each phase:
$$
\mathbf{F}^{p}=\operatorname{Mean}\left(\operatorname{MHA}\left(\mathbf{F}_{l} \oplus \mathbf{F}_{k}\right), l, k \in \mathcal{L}_{p},\right.
$$
where $p$ denotes each phase, $\mathcal{L}_{p}$ is the set of participating entering lanes of phase $p$. We utilize a self-attention mechanism with 4 heads, each having a key (query and value) dimension of 16 , resulting in a total of 4,304 parameters, which is calculated as $4 \times 3 \times(16 \times 16+16)+4 \times 16 \times 16+16$.
- Q-value prediction for phase control. The Fused phase feature is processed using MHA to capture inter-phase correlations:
$$
\mathbf{F}^{\mathcal{P}}=\operatorname{MHA}\left(\mathbf{F}^{p 1} \oplus \mathbf{F}^{p 2} \oplus \mathbf{F}^{p 3} \oplus \mathbf{F}^{p 4}\right), \mathcal{P}=\{p 1, p 2, p 3, p 4\},
$$
We utilize a self-attention mechanism with 4 heads, each having a key (query and value) dimension of 8 , resulting in a total of 2160 parameters. The correlated phase features are further embedded to derive the Q-values:
$$
\widetilde{q}_{p}=\operatorname{Embed}\left(\mathbf{F}^{\mathcal{P}}\right) .
$$
We utilize 3 MLP layers, and there are 1201 (i.e., $(16 \times 20+20)+(20 \times 20+20)+(20 \times 1+1))$ parameters. The phase action is selected based on the maximum Q-value, denoted as $p^{\star}$.

- Q-value prediction for duration control. The determined phase $p^{\star}$ is represented as a matrix $\boldsymbol{H}$, which is utilized to extract features specific to $p^{\star}$ :
$$
\mathbf{F}^{p \star}=\boldsymbol{H} \times\left(\mathbf{F}^{p 1} \oplus \mathbf{F}^{p 2} \oplus \mathbf{F}^{p 3} \oplus \mathbf{F}^{p 4}\right),
$$
and there are no parameters. The phase features are then embedded to calculate the Q-value of each duration action:
$$
\widetilde{q}_{d}=\text { DuelingBlock }\left(\operatorname{Embed}\left(\mathbf{F}^{p^{\star}}\right)\right),
$$
the DuelingBlock is a specialized structure as described in (Wang et al., 2016). There are two MLPs and one dueling block, and a total of 1768 (i.e., $(16 \times 20+20)+(20 \times 20+20) \times 3+(20 \times 1+1)+(20 \times 7+7)$ ) parameters. The duration action is determined with the maximum Q-value.

In summary, DynamicLight contains 9533 parameters.

## A.5. Ablation Study on DynamicLight Training Techniques

In training our DynamicLight model, we employ a variety of techniques, each contributing uniquely to the training process: fix $\theta_{1}$ means fix $\theta_{1}$ when training duration control; clear memory1 means clear the replay memory of phase control before training duration control; clear memory2 means clear the replay memory of duration control before fine-tuning phase control and duration control together; reset lr1 means to reset a lower learning rate of duration control after 30 steps; reset lr2 means to reset a lower learning rate of fine-tuning phase control and duration control; train seperately means first train phase control and next train duration control; and fine-tuning means train phase control and duration control together with a lower learning rate. In the separate training process of DynamicLight, the duration action is consistently fixed at 15 seconds to facilitate the learning of phase control. Concurrently, the optimal phase action is employed to enhance the effectiveness of duration control. This approach ensures a focused and efficient training strategy for each control aspect.

Table A. 4 displays a comparative analysis of DynamicLight's performance with and without the implementation of these training techniques, demonstrating the effectiveness of the approaches we have employed.

Table A.4. Performance comparison of DynamicLigh with and without some training techniques (ATT in seconds).
| Trainig config | JN dataset |  |  | HZ dataset |  |
| :--- | :--- | :--- | :--- | :--- | :--- |
|  | JN1 | JN2 | JN3 | HZ1 | HZ2 |
| w/o fix $\theta_{1}$ | 240.41 | 221.98 | 219.55 | 264.33 | 314.87 |
| w/o clear memory1 | 240.06 | 227.86 | 222.79 | 264.55 | 319.22 |
| w/o clear memory2 | 237.16 | 221.93 | 220.52 | 261.93 | 310.23 |
| w/o reset lr1 | 237.34 | 221.64 | 219.94 | 263.19 | 313.36 |
| w/o reset lr2 | 236.40 | 221.64 | 218.22 | 262.94 | 314.63 |
| w/o train separately | 241.29 | 224.77 | 223.16 | 263.43 | 307.51 |
| w/o fine-tuning | 239.16 | 224.80 | 220.93 | 263.60 | 309.99 |
| DynamicLight | 235.95 | 221.29 | 218.66 | 262.24 | 303.23 |


## A.6. Impact of Fixed Duration Actions

When training DynamicLight separately, the selection of a predetermined duration action plays a crucial role in shaping the phase control performance of DynamicLight, as highlighted in previous studies (Zhang et al., 2022; 2023). To understand this impact in depth, we conducted evaluations of DynamicLight's performance using different fixed duration actions. Specifically, we chose 10, 15, and 20 seconds as the fixed duration actions from the set \{10, 15, 20, 25, 30, 35, 40\}.

Table A. 6 presents the results of DynamicLight under these varying fixed duration actions. Based on our analysis, we have determined that a fixed duration of 15 seconds optimizes performance, and thus, we have selected it as the default duration action for our model.

Table A.5. Performance comparison of DynamicLigh under different fixed duration actions (ATT in seconds).
| Fixed duration action | JN dataset |  |  | HZ dataset |  |
| :--- | :--- | :--- | :--- | :--- | :--- |
|  | JN1 | JN2 | JN3 | HZ1 | HZ2 |
| 10s | 239.73 | 222.24 | 220.01 | 267.51 | 318.93 |
| 15s | 235.95 | 221.29 | 218.66 | 262.24 | 303.23 |
| 20s | 239.63 | 223.59 | 219.95 | 263.90 | 311.56 |


## B. Details of Experimental Results

## B.1. DynamicLight Variants' Network Details

All variants of the DynamicLight model utilize the number of vehicles under the segmented road (four segments of 100 meters each) as the state representation for duration control. This approach is consistent across all variants, maintaining the same network structure for duration control as in the original DynamicLight.

- Lane feature embedding. The characteristics of each entering lane are initially embedded. These embeddings are then concatenated to form a comprehensive lane feature:
$$
\mathbf{F}_{l}=\operatorname{Embed}\left(\operatorname{Embed}\left(s_{l, 4}\right) \oplus \ldots \operatorname{Embed}\left(s_{l, 7}\right)\right),
$$
where symbol ⊕ denotes the concatenation operation. There are 5 MLPs and a total of 304 (i.e., $(1+4) \times 4+(16 \times 16+16)$ ) parameters.
- Phase feature construction. Multi-head self-attention (MHA) is employed to integrate features from all incoming lanes relevant to each phase:
$$
\mathbf{F}^{p}=\operatorname{Mean}\left(\operatorname{MHA}\left(\mathbf{F}_{l} \oplus \mathbf{F}_{k}\right), l, k \in \mathcal{L}_{p},\right.
$$
where $p$ represents one phase, and $\mathcal{L}_{p}$ is the set of participating entering lanes of phase $p$. We utilize a self-attention mechanism with 4 heads, each having a key (query and value) dimension of 16 , resulting in a total of 4,304 parameters, which is calculated as $4 \times 3 \times(16 \times 16+16)+4 \times 16 \times 16+16$.
- Phase feature selection. The phase $p^{\star}$ is determined by the phase control strategy. The corresponding feature of $p^{\star}$ is extracted
$$
\mathbf{F}^{p \star}=\boldsymbol{H} \times\left(\mathbf{F}^{p 1} \oplus \mathbf{F}^{p 2} \oplus \mathbf{F}^{p 3} \oplus \mathbf{F}^{p 4}\right),
$$
where $H$ is a matrix representing $p^{\star}$ for feature selection by matrix multiplication.
- Q-value prediction for duration control. The phase features are further processed to obtain the Q-value of each duration action:
$$
\widetilde{q}_{d}=\text { DuelingBlock }\left(\operatorname{Embed}\left(\mathbf{F}^{p^{\star}}\right)\right) .
$$
There are 2 MLPs and one dueling block, and a total of $1768((16 \times 20+20)+(20 \times 20) \times 3+(20 \times 1+1)+(20 \times 7+7))$ parameters. Finally, the duration action with the maximum Q-value is selected. This network contains 6376 parameters.

## B.2. DynamicLight-Lite's Network Design

Based on a comprehensive understanding and analysis of the DynamicLight variants network, we introduce DynamicLight-Lite. Compared to DynamicLight variants, the DQN of DynamicLight-Lite for duration control is different from the following:

- Lane feature embedding. DynamicLight-Lite embeds all the features of lane $l$ into a one-dimensional latent space with an MLP to obtain each lane's feature:
$$
\begin{aligned}
s_{l} & =s_{l, 4} \oplus \ldots \oplus s_{l, 7} \\
\mathbf{F}_{l} & =\sigma\left(s_{l} \boldsymbol{W}_{e}+\boldsymbol{b}_{e}\right)
\end{aligned}
$$

where ⊕ is the concatenate operation , $s_{l} \in \mathbb{R}^{4}, \boldsymbol{W}_{e} \in \mathbb{R}^{4 \times 1}$ and $\boldsymbol{b}_{e} \in \mathbb{R}^{1}$ are weight matrix and bias vector to learn, and $\sigma$ is the sigmoid function. The number of trainable parameters in this part is $5(4 \times 1+1)$.
- Phase feature construction. The features of $l, l \in \mathcal{L}_{p}$ are directly added to derive the feature of phase $p$.
$$
\mathbf{F}^{p}=\operatorname{Add}\left(\mathbf{F}^{l} \oplus \mathbf{F}^{k}\right), l, k \in \mathcal{L}_{p} .
$$
There are no trainable parameters in this part. Refer to Appendix A. 2 for more details on the performance of this feature fusion method.
- Phase feature selection. The phase $p^{\star}$ is determined by the phase control strategy. The corresponding feature of $p^{\star}$ is extracted by
$$
\mathbf{F}^{p \star}=\boldsymbol{H} \times\left(\mathbf{F}^{p 1} \oplus \mathbf{F}^{p 2} \oplus \mathbf{F}^{p 3} \oplus \mathbf{F}^{p 4}\right),
$$
where $H$ is a matrix representing $p^{\star}$ for feature selection by matrix multiplication. There are no trainable parameters either.
- Q-value prediction. An MLP is directly used to obtain the Q-value of each duration action:
$$
\widetilde{q}_{d}=\operatorname{Embed}\left(\mathbf{F}^{p \star}\right)=\sigma\left(\mathbf{F}^{p \star} \boldsymbol{W}_{c}+\boldsymbol{b}_{c}\right),
$$
where $\boldsymbol{W}_{c} \in \mathbb{R}^{1 \times 7}$ and $\boldsymbol{b}_{c} \in \mathbb{R}^{7}$ are weight matrix and bias vector to learn, $\sigma$ is the ReLU function. The trainable parameters in this part are 14 (i.e., 1 × 7+7).

In summary, DynamicLight-Lite employs MLP twice: the first MLP contains 5 trainable parameters, and the last MLP contains 14 trainable parameters. Other modules do not contain trainable parameters, bringing the total count to 19 . With significantly fewer parameters than other RL models for TSC, DynamicLight-Lite is highly efficient. Table B. 1 compares different models in terms of parameter counts, memory usage, and inference times (for 1000 random samples). The reported memory usage and inference time are averages of five independent results. When built using TensorFlow2, DynamicLight-Lite exhibits the lowest memory and inference time. Its minimal parameter count of just 19 also makes it highly feasible to implement with Numpy, further reducing memory usage and inference time.

Table B.1. Comparison of different models by their parameter counts, memory usage, and inference times.
| Model | Parameters | Memory usage (KB) | Inference time (Second) |
| :--- | :--- | :--- | :--- |
| FRAP (Zheng et al., 2019a) | 1369 | 12961 | 0.31 |
| CoLight (Wei et al., 2019b) | 18756 | 12732 | 0.32 |
| AttentionLight (Zhang et al., 2023) | 3101 | 13466 | 0.33 |
| DynamicLight-MQL | 6376 | 13662 | 0.32 |
| DynamicLight | 9533 | 14232 | 0.39 |
| DynamicLight-Lite | 19 | 12342 | 0.20 |
| DynamicLight-Lite (Numpy) | 19 | - | 4.6e-4 |


[^1]
## B.3. Effects of Duration Control

## B.4. Learning Capability Evaluation

## B.5. Performance of DynamicLight on Synthetic Datasets

Table B.2. Performance comparisons of DynamicLight and its variants with and without the duration control strategy on real-world datasets (ATT in seconds).
| Model | JN dataset |  |  | HZ dataset |  |
| :--- | :--- | :--- | :--- | :--- | :--- |
|  | JN1 | JN2 | JN3 | HZ1 | HZ2 |
| w/o duration | 244.28 | 231.82 | 227.57 | 270.29 | 312.76 |
| DynamicLight | 235.95 | 221.29 | 218.66 | 262.24 | 303.23 |
| Improvement | ↑ 3.41\% | ↑ 4.54\% | ↑ 3.92\% | ↑ 2.98\% | ↑ 3.05\% |
| w/o duration | 559.49 | 506.72 | 513.10 | 560.08 | 466.66 |
| DynamicLight-Rand | 348.48 | 322.78 | 319.23 | 372.91 | 386.50 |
| Improvement | ↑ 37.71\% | ↑ 36.03\% | ↑ 37.78\% | ↑ 33.42\% | ↑ 17.18\% |
| w/o duration | 429.27 | 370.34 | 384.89 | 497.87 | 408.31 |
| DynamicLight-FT | 279.99 | 281.87 | 274.93 | 320.49 | 327.43 |
| Improvement | ↑ 34.78\% | ↑ 23.89\% | ↑ 28.57\% | ↑ 35.63\% | ↑ 19.81\% |
| w/o duration | 274.99 | 246.41 | 244.63 | 289.55 | 349.85 |
| DynamicLight-MP | 253.52 | 240.77 | 235.64 | 281.45 | 328.53 |
| Improvement | ↑ 7.81\% | ↑ 2.29\% | ↑ 3.67\% | ↑ 2.80\% | ↑ 6.09\% |
| w/o duration | 268.87 | 240.02 | 238.51 | 284.32 | 325.44 |
| DynamicLight-MQL | 241.56 | 230.63 | 225.31 | 272.19 | 303.92 |
| Improvement | ↑ 10.16\% | ↑ 3.91\% | ↑ 5.53\% | ↑4.27\% | ↑ 6.61\% |
| w/o duration | 268.87 | 240.02 | 238.51 | 284.32 | 325.44 |
| DynamicLight-Lite | 249.98 | 239.48 | 230.92 | 283.85 | 305.78 |
| Improvement | ↑ 7.03\% | ↑ 0.22\% | ↑ 3.18\% | ↑ 0.17\% | ↑ 6.04\% |


Table B.3. Learning capability of DynamicLight and its variants comparison with maintaining their duration control strategy and changing their phase control strategy as FixedTime (ATT in seconds).
| Model | JN dataset |  |  | HZ dataset |  |
| :--- | :--- | :--- | :--- | :--- | :--- |
|  | JN1 | JN2 | JN3 | HZ1 | HZ2 |
| DynamicLight | 263.90 | 245.24 | 241.00 | 328.31 | 342.77 |
| DynamicLight-Rand | 301.82 | 277.65 | 278.01 | 322.79 | 344.96 |
| DynamicLight-FT | 279.99 | 281.87 | 274.93 | 320.49 | 327.43 |
| DynamicLight-MP | 283.80 | 264.45 | 272.25 | 310.69 | 352.27 |
| DynamicLight-MQL | 270.32 | 250.09 | 245.96 | 309.14 | 319.78 |
| DynamicLight-Lite | 277.61 | 254.02 | 269.32 | 506.53 | 324.72 |


Table B.4. Performance comparisons of DynamicLight and its variants on the synthetic datasets (ATT in seconds).
| Model | Topology 1 |  | Topology 2 |  | Topology 3 |  |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- |
|  | SYN1-1 | SYN1-2 | SYN2-1 | SYN2-2 | SYN3-1 | SYN3-2 |
| FixedTime (Koonce \& Rodegerdts, 2008) | 448.47 | 623.64 | 360.86 | 538.81 | 289.63 | 330.10 |
| Max Pressure (Varaiya, 2013) | 249.19 | 349.35 | 183.86 | 238.07 | 337.67 | 420.30 |
| Max QueueLength (Zhang et al., 2023) | 180.61 | 223.00 | 168.10 | 197.38 | 272.18 | 283.30 |
| CoLight (Wei et al., 2019b) | 197.86 | 294.38 | 182.48 | 228.61 | 229.52 | 283.30 |
| Advanced-CoLight (Zhang et al., 2022) | 197.28 | 295.83 | 170.96 | 234.69 | 216.87 | 309.77 |
| DynamicLight-Rand | 357.14 | 476.96 | 295.35 | 367.48 | 225.90 | 242.92 |
| DynamicLight-FT | 254.75 | 292.10 | 222.33 | 255.45 | 169.58 | 187.25 |
| DynamicLight-MP | 214.65 | 249.75 | 178.58 | 208.04 | 160.24 | 166.90 |
| DynamicLight-MQL | 170.31 | 199.86 | 157.26 | 181.30 | 149.81 | 159.53 |
| DynamicLight-Lite | 175.25 | 212.94 | 162.68 | 187.56 | 157.99 | 172.47 |
| DynamicLight | 163.64 | 195.20 | 150.29 | 174.49 | 142.16 | 153.79 |
| Improvement | ↑ 9.40\% | ↑ 12.47\% | ↑ 10.59\% | ↑ 11.6\% | ↑ 34.45\% | ↑ 45.71\% |


[^0]:    *Equal contribution ${ }^{1}$ State Key Laboratory of Herbage Improvement and Grassland Agro-ecosystems, College of Ecology, Lanzhou University, Lanzhou 730000, China ${ }^{2}$ School of Artificial Intelligence, Beijing University of Posts and Telecommunications ${ }^{3}$ Graduate School of Informatics, Nagoya University, Chikusa, Nagoya 464-8601, Japan. Correspondence to: Jianming Deng [dengjm@lzu.edu.cn](mailto:dengjm@lzu.edu.cn).

    Preprint.

[^1]:    ${ }^{\star}$ DynamicLight-Lite (Numpy) is realized with Numpy and the memory usage is too small to record.

