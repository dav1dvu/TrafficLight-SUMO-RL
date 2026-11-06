# A Parallel Hybrid Action Space Reinforcement Learning Model for Real-world Adaptive Traffic Signal Control 

Yuxuan Wang*, Meng Long*, Qiang Wu ${ }^{\dagger}$, Wei Liu ${ }^{\ddagger}$, Jiatian Pi ${ }^{* §}$, and Xinmin Yang*<br>*National Center For Applied Mathematics In Chongqing<br>Chongqing Normal University, Chongqing 401331, China<br>Email: wangyuxuan@stu.cqnu.edu.cn, longmeng@cqnu.edu.cn, pijiatian@cqnu.edu.cn, xmyang@cqnu.edu.cn<br>${ }^{\dagger}$ Institute of Fundamental and Frontier Sciences<br>University of Electronic Science and Technology of China, Chengdu 611731, China<br>Email: qiang.wu@uestc.edu.cn ${ }^{\ddagger}$ Chongqing Jiaotong University, Chongqing 400074, China<br>Email: neway@cqjtu.edu.cn


#### Abstract

Adaptive traffic signal control (ATSC) can effectively reduce vehicle travel times by dynamically adjusting signal timings but poses a critical challenge in real-world scenarios due to the complexity of real-time decision-making in dynamic and uncertain traffic conditions. The burgeoning field of intelligent transportation systems, bolstered by artificial intelligence techniques and extensive data availability, offers new prospects for the implementation of ATSC. In this study, we introduce a parallel hybrid action space reinforcement learning model (PH-DDPG) that optimizes traffic signal phase and duration of traffic signals simultaneously, eliminating the need for sequential decisionmaking seen in traditional two-stage models. Our model features a task-specific parallel hybrid action space tailored for adaptive traffic control, which directly outputs discrete phase selections and their associated continuous duration parameters concurrently, thereby inherently addressing dynamic traffic adaptation through unified parametric optimization. Furthermore, to ascertain the robustness and effectiveness of this approach, we executed ablation studies focusing on the utilization of a random action parameter mask within the critic network, which decouples the parameter space for individual actions, facilitating the use of preferable parameters for each action. The results from these studies confirm the efficacy of this method, distinctly enhancing real-world applicability. We implemented PH-DDPG with both offline and online frameworks to provide deployment flexibility. Evaluations carried out across multiple real-world datasets, and the introduction of two innovative metrics validate the superior performance of PH-DDPG over existing state-of-theart methods. Our code is released on Github.


Index Terms-Reinforcement learning, Hybrid action space, ATSC.

## I. Introduction

THE optimization of traffic signal control (TSC) is critical for alleviating urban congestion and enhancing road safety, which is a challenging real-world problem and essential for an efficient transportation system. Traditionally, TSC heavily rely on predefined rules by transportation engineers and field calibration, which are not flexible enough to handle highly dynamic traffic scenarios [1]. Until now, predetermined traffic signal plans are still widely used in a substantial

[^0]![](https://cdn.mathpix.com/cropped/9fa6a952-964c-490a-bb7e-a1607225e48c-01.jpg?height=672&width=829&top_left_y=898&top_left_x=1106)
Fig. 1. This figure illustrates the structural differences in reinforcement learning among DDPG, P-DQN, and PH-DDPG. DDPG outputs a single continuous action by maximizing the Q-value for the optimal action parameter. P-DQN focuses on selecting the optimal discrete action under a fixed optimal action parameter. PH-DDPG extends these approaches by computing the Q-value for each discrete action under its respective optimal action parameter. As a result, PH-DDPG generates multiple continuous action parameters in the Actor part, distinguishing it from the other two methods and enabling more flexible and adaptive decision-making in hybrid action spaces.

portion of practical intersections [2]. However, as well as the increasing number of vehicles, the diversified driving behaviors such as navigating on autopilot [3], and the urgent demand for reducing energy consumption. It is becoming much more significant to develop highly adaptive traffic signal control (ATSC), which aims to dynamically adjust signal timing according to real-time traffic conditions.

ATSC approaches have not only attracted considerable attention from research communities, but have also gained wide recognition for their effectiveness and efficiency in practical implementation. Since the 1990s, a large amount of work has been proposed to optimize the ATSC system, such as model-based methods [4], [5], max pressure-based methods [6], and data-driven approaches [7]. In recent years, reinforcement learning (RL) techniques have emerged as a
popular approach for ATSC and have achieved impressive performance in traffic simulation environments. The RL-based methods can learn of an optimised policy from the traffic environment via trial and error without relying on predefined rules. The appealing nature of this property has long attracted researchers to utilize RL in addressing traffic signal control issues. Initially, SARSA [8] and tabular Q-learning [9] are used to solve highly simplified ATSC problems, where the states are required to be discrete and low-dimensional. With the development of deep reinforcement learning [10], many deep RL-based ATSC approaches such as IntelliLight [11], FRAP [12], PressLight [13], AttendLight [14], Efficient-XLight [15], DynamicLight [16], DuaLight [17], leverage highly expressive deep neural networks to effectively process more complex and high-dimensional states. The impressive results achieved by them demonstrate the superiority of deep RL data-driven approaches over conventional methods. Othter advanced modeling techniques have also been adopted to deep RL-based ATSC methods, which improve the signal control scalability from a intersection to thousands of lights in a largescale traffic network [18], [19], [20].

Despite the impressive performance of these methods in simulation environments, their real-world deployment remains limited due to the complexities of practical implementation and the challenges of sim-to-real transfer. Most RL-based ATSC methods use fixed action durations, which fail to achieve dynamic phase durations based on real-time traffic conditions. Authors typically add or subtract a fixed five seconds to adjust the current duration in the next cycle [21], [18], [14], [22]. Unfortunately, such fixed action durations can significantly influence model performance [22] and limit the capability of RL-based methods. CycLight [23] adopts a novel cycle-level strategy to simultaneously optimize cycle length and splits using Parameterized Deep Q-Networks (P-DQN). By jointly evolving both discrete actions and continuous parameters, CycLight enhances the flexibility of phase durations. However, it remains heavily dependent on a cyclical phase structure, which does not fully support real-time adaptive signal control.

Establishing the relationship between phase selection and duration computation in a non-cyclical structure is crucial for RL-based model training. Specifically, phase selection is determined by discrete actions, whereas duration can be treated as a continuous action. Both DynamicLight[16] and H-PPO[24] adhere to the Centralized Training Decentralized Execution (CTDE) framework, facilitating asynchronous decision-making for traffic signal control. Researchers often divide the ATSC process into two stages, as seen in DynamicLight, which separates the optimization of phase control and duration control. DynamicLight, based on Dueling DQN, uses a single agent to predict runtime, with two models providing discrete actions and time parameters. In contrast, H-PPO leverages multiple agents and extends the PPO algorithm by incorporating multiple policy heads to approximate parameterized actions. This approach allows one model to provide discrete actions, while another model optimizes the parameters based on the selected discrete actions, enabling direct optimization in the hybrid action space. Despite their advancements, both models face challenges in hybrid action space decision-making, particularly due to the two-step decision process where the evaluation of discrete actions does not consider action parameters.

To address these challenges, we develop a Parallel Hybrid Action Space method based on Deep Deterministic Policy Gradient for real-world adaptive traffic signal control (PH-DDPG). As shown in Figure 1, PH-DDPG assesses each reward based on its corresponding action parameter, yet completes the overall optimization collaboratively. Our approach leverages the concept of disaggregated rewards, first proposed in [25], which was a pioneering work in applying DDPG to Traffic Signal Control (TSC). The disaggregated rewards concept allows for more granular evaluation of actions, leading to better optimization. By further advancing this concept, PH-DDPG innovatively uses a single critic to evaluate each reward independently for its respective action parameters while achieving joint optimization.

The main contributions of this paper are summarized as follows:

1) We design a method that can optimize multiple hybrid action spaces in parallel, enabling the selection of actions with better action parameters. This ensures the use of optimal phases with the best parameters in signal control processes.
2) We evaluate the effectiveness of our proposed method in seven scenarios. The experimental results demonstrate that our model achieves state-of-the-art performance in single-agent environments. Additionally, we create several variants of our model to adapt to different application needs and conduct comparative studies.
3) We provide an in-depth study of our proposed method for decoupling multiple hybrid action spaces, including mathematical proofs of parallel optimization and tests of the decoupling effectiveness under various configurations.

The remainder of the paper is structured as follows. Section 2 (Related Work) reviews existing literature on Deep Reinforcement Learning (DRL) for Traffic Signal Control (TSC) and Hybrid Action Space Reinforcement Learning, identifying gaps and challenges. Section 3 (Problem Definition) formulates the reinforcement learning problem and defines the traffic environment configuration. Section 4 (Methodology) presents the PH-DDPG approach, detailing action feature representations, neighboring nodes feature embedding, and the decoupled parameterized action reinforcement learning framework, along with implementation specifics. Section 5 (Performance Evaluation) describes the real-world datasets, experimental settings, comparative methods, and introduces new evaluation metrics. Section 6 (Performance Comparison) evaluates the overall performance of PH-DDPG, its variants in offline mode, conducts an ablation study, and examines hyperparameter sensitivity

## II. Related Work

## A. Deep Reinforcement Learning for TSC

Deep Reinforcement Learning (DRL) has significantly advanced Traffic Signal Control (TSC) by leveraging highly
expressive deep neural networks to process complex and highdimensional states. Early approaches like SARSA and tabular Q-learning, introduced by [8] and [9] respectively, laid the groundwork by addressing simplified TSC problems with discrete state representations. However, the development of DRL has enabled more sophisticated methods such as IntelliLight [11], FRAP [12], PressLight [13], AttendLight [14], EfficientXLight [15], DynamicLight [16], and DuaLight [17], which utilize deep learning to optimize traffic signal timings dynamically. These methods have demonstrated superior performance in traffic simulations, showcasing the potential of DRL in TSC. Additionally, hybrid and advanced modeling techniques have been explored to address the limitations of fixed action durations. For instance, CycLight [23] adopts a cyclelevel strategy using Parameterized Deep Q-Networks (P-DQN) to optimize both cycle length and splits, enhancing phase duration flexibility. Other approaches like CoLight [18] and DenseLight [20] improve scalability from single intersections to large-scale traffic networks. Despite these advancements, real-world deployment of DRL-based TSC methods remains limited due to practical implementation complexities and simto-real transfer challenges. Most RL-based TSC methods still relies on fixed action durations, which can significantly influence model performance and limit adaptability to real-time traffic conditions. Future research should focus on developing more dynamic and adaptive DRL models that can handle realtime traffic variations effectively, integrating fairness criteria as seen in the FSPPO algorithm to ensure balanced waiting times for all drivers. In summary, while DRL has shown remarkable progress in TSC, overcoming real-world deployment challenges and enhancing model adaptability remain critical areas for future research.

## B. Hybrid Action Space Reinforcement Learning

Hybrid Action Space Reinforcement Learning has emerged as a promising approach to address the limitations of traditional discrete or continuous action spaces by combining both. Q-PAMDP focuses on learning how to choose an action with continuous parameters by alternately training the action selection process and the continuous parameter selection process, using Q-PAMDP(1) and Q-PAMDP( $\infty$ ) to indicate different update frequencies of the policy network [26]. PA-DDPG extends the Deep Deterministic Policy Gradient (DDPG) algorithm to handle hybrid action spaces by relaxing the action space into a continuous set and restricting the gradient bounds of the action space through methods like zeroing, squashing, and inverting gradients [25]. MP-DQN addresses the problem of excessive parameterization in P-DQN by using parallel batch processing to assign action parameters to the Q network, thereby reducing the influence of a single discrete action on other continuous action parameters [27]. H-PPO proposes an actor-critic structure in a hybrid action space based on the Proximal Policy Optimization (PPO) architecture, featuring multiple parallel sub-actor networks to process discrete and continuous actions simultaneously, and a global critic network to update policies [24]. These methods collectively enhance the flexibility and effectiveness of reinforcement learning in environments requiring both discrete and continuous actions, demonstrating significant improvements in various applications.

## III. Problem Definition

## A. Traffic Environment Configuration

Intersection Layout The traffic environment is structured around intersections and the road network. Each intersection has four entry approaches: North, South, East, and West. Each approach consists of three lanes designated for left-turn, through, and right-turn movements. To manage traffic flow and ensure safety, a three-second yellow signal is implemented at the end of each stage, with a one-second red clearance to prevent collisions during signal transitions. The traffic network is represented as a directed graph where intersections are nodes and roads are edges. Each road comprises several lanes, which are the fundamental units for vehicle movement.

Traffic Signal Control Traffic movements refer to the flow of vehicles in specific directions at intersections, such as left-turn and straight movements. Right-turn movements are generally allowed under any circumstances but must yield to higher-priority movements. Traffic signal control is essential for managing these movements through intersections and road networks. It involves changing signal phases to allow a combination of non-conflicting traffic movements to proceed simultaneously. This control system aims to optimize the flow of traffic based on real-time conditions, ensuring effective and secure vehicle movement.

Phase action and phase duration A phase action is a set of various traffic lights that are activated simultaneously in various lanes to indicate traffic movements. This paper focuses on the main signal phases and vehicles that turn right can pass regardless of the signal. The phased duration is the time that each phase spends within the green signal. In our method, the phase duration is not fixed and can dynamically change with different states.

## B. Reinforcement Learning Formulation

Problem formulation based on Dec-POMDPs The urban traffic signal control task discussed in this paper involves multiple agents making decisions at their respective intersections with input data corresponding to the state information of those intersections. This problem is formulated by decentralized partially observable Markov processes(Dec-POMDPs).

A decentralized partially observable Markov decision process is defined as a tuple $M=\left\langle D, S, A, T, O, \mathcal{O}, R, h, b_{0}\right\rangle$, where:

- $D=\{1, \ldots, n\}$ is the set of $n$ agents.
- $S$ is a (finite) set of states.
- $A$ is the set of joint actions.
- $T$ is the transition probability function.
- $O$ is the set of joint observations.
- $\mathcal{O}$ is the observation probability function.
- $R$ is the immediate reward function.
- $h$ is the horizon of the problem as mentioned above.
- $b_{0} \in \Delta(S)$, is the initial state distribution at time $t=0$.

![](https://cdn.mathpix.com/cropped/9fa6a952-964c-490a-bb7e-a1607225e48c-04.jpg?height=642&width=1777&top_left_y=213&top_left_x=174)
Fig. 2. The illustration of an intersection with two different four-phase action set case.

The Dec-POMDPs model extends single-agent POMDPs models by considering joint actions and observations. In particular, $A=\times_{i \in D} A_{i}$ is the set of joint actions. Here, $A_{i}$ is the set of actions available to agent $i$, which can be different for each agent. At every stage $t$, each agent $i$ takes an action $a_{i, t}$, leading to one joint action $a=\left\langle a_{1}, \ldots, a_{n}\right\rangle$ at every stage. How this joint action influences the environment is described by the transition function $T$, which specifies $\operatorname{Pr}\left(s^{\prime} \mid s, a\right)$. In a Dec-POMDPs, agents only know their own individual actions; they do not observe each other's actions. We will assume that $A_{i}$ does not depend on the stage or state of the environment (but generalisations that do incorporate such constraints are straightforward to specify). Similar to the set of joint actions, $O=\times_{i \in D} O_{i}$ is the set of joint observations, where $O_{i}$ is a set of observations available to agent $i$. Every time step the environment emits one joint observation $o=\left\langle o_{1}, \ldots, o_{n}\right\rangle$ from which each agent $i$ only observes its own component $o_{i}$. The observation function $\mathcal{O}$ specifies the probabilities $\operatorname{Pr}\left(o \mid a, s^{\prime}\right)$ of joint observations.

Application in Urban Traffic Signal Control In the context of urban traffic signal control, the Dec-POMDPs framework is utilized to manage multiple intersections where each agent (traffic signal) operates based on local traffic conditions. The state $S$ for each lane $l$ at an intersection is defined as:

$$
S_{l}=\left(q_{l}, m_{l}, v_{l, 1}, v_{l, 2}, v_{l, 3}, v_{l, 4}\right)
$$

where $q_{l}$ represents the queue length, $m_{l}$ denotes the number of moving vehicles, $v_{l, i}$ indicates the vehicle count in the $i$ th 100-meter segment approaching the intersection, up to 400 meters. The overall state $S$ is the aggregation of $S_{l}$ for all lanes at the intersection. The reward function $R$, aimed at minimizing wait times, aggregates the queue lengths across all lanes, thus incentivizing actions that reduce overall congestion and improve traffic flow.

The action space in this application is defined as a discretecontinuous hybrid space:

$$
\mathcal{A}=\left\{\left(k, x_{k}\right) \mid x_{k} \in \Phi_{k} \text { for all } k \in[K]\right\}
$$

where $K$ represents all available phases at an intersection, and $x_{k}$ is the phase duration associated with the $k$-th phase action. This hybrid action space allows for a flexible adaptation to varying traffic conditions, enabling dynamic control of traffic signals to optimize flow and reduce delays.

The reward function $R$ for the urban traffic signal control is given by:

$$
R=-\sum_{l \in L} q_{l}
$$

where $q_{l}$ is the queue length for lane $l$, and $L$ denotes the set of all incoming lanes at the intersection. The reward $R$ represents the negative sum of queue lengths over all incoming lanes, encouraging the reduction of traffic congestion.

## IV. Methodology

This section provides a comprehensive overview of PH-DDPG, which is a novel intelligent traffic control framework leveraging the decoupled parameterized action reinforcement learning with a specific focus on ATSC. We first introduce the action feature representations based on the traffic state and phase. Then we discuss the architecture and implementation of our PH-DDPG framework, as illustrated in Figure 3. which uniquely addresses the challenge of discrete-continuous hybrid action space by decoupling the action parameters for independent optimization. Finally, we design an action parameter mask function, which demonstrates superior effectiveness for the real-world applicability.

## A. Action Feature Representations

Traffic state representation plays an essential role in RL-based TSC models. Motivated by the idea proposed in the AttentionLight [27], we design a Feature Extractor Module (FEM) to obtain action features based on the observation of queuing vehicles, running vehicles, and the current phase. The process of input embedding is similar to FRAP [12], where each feature is transformed into a higher-dimensional space. Each phase feature is constructed through the fusion

![](https://cdn.mathpix.com/cropped/9fa6a952-964c-490a-bb7e-a1607225e48c-05.jpg?height=930&width=1742&top_left_y=187&top_left_x=191)
Fig. 3. The illustration of our proposed PH-DDPG for ATSC.

of corresponding lane features, and the correlations between features are learned using a self-attention mechanism. To handle a comprehensive range of action representations, we utilize a Self-attention Action Parameter Embedding Module. The update of the module is given by:

$$
\Gamma_{i}=\operatorname{Concat}\left(H_{i}, x_{k}\right),
$$

$H_{i+1}=\alpha \cdot H_{i}+(1-\alpha) \cdot \operatorname{Softmax}\left(\frac{Q\left(\Gamma_{i}\right) \cdot K\left(\Gamma_{i}\right)^{T}}{\sqrt{d_{k}}}\right) \cdot V\left(\Gamma_{i}\right)$.

Here, $H_{i}$ represents the action features obtained by the FEM, and $x_{k}$ is the current phase parameter. $\Gamma_{i}$ is a concatenation of $H_{i}$ and $x_{k}$, which facilitates the embedding of action features combined with phase parameter information into the network's structure. Both $H_{i}$ and $\Gamma_{i}$ are structured as (batch size, num_action, action features), ensuring that all relevant action characteristics are integrated for processing. $H_{i+1}$ is the output of the module, and the coefficient $\alpha$ is a balancing factor that moderates the influence of previous action representations against the newly derived insights from the concatenated representations.

## B. Neighboring Nodes Feature Embedding

To enhance the representation of traffic states, we extend the framework to incorporate data from nearby intersections. This extension enriches the traffic state inputs for each lane at the current intersection by integrating traffic and phase parameters from neighboring nodes. The mathematical formulations for these integrations are given by:

$$
\Gamma_{n b}=\operatorname{Concat}\left(S_{n b}, x_{n b}, E_{\text {direction }}, E_{\text {distance }}\right),
$$

$$
E_{n b}=\operatorname{Sigmoid}\left(\operatorname{Softmax}\left(\frac{Q\left(\Gamma_{n b}\right) \cdot K\left(\Gamma_{n b}\right)^{T}}{\sqrt{d_{k}}}\right) \cdot V\left(\Gamma_{n b}\right)\right),
$$

where: $S_{n b}$ represents the traffic state features from neighboring intersections, $x_{n b}$ denotes the phase parameters of the neighboring intersections, $E_{\text {direction }}$ is the relative direction embedding, encoding the relative direction between the neighboring node and the current intersection, $E_{\text {distance }}$ is the distance embedding, representing the distance between the neighboring node and the current intersection, and $\Gamma_{n b}$ is the concatenated vector combining $S_{n b}, x_{n b}, E_{\text {direction }}$, and $E_{\text {distance }}$, which integrates traffic state features, phase parameters, and spatial relationships into a unified representation.

The coefficient $\alpha$ balances the influence of prior action representations and new insights derived from the current concatenated inputs. $E_{n b}$ is the newly generated embedding for neighboring nodes, capturing their contextual information. This embedding vector $E_{n b}$ is then integrated into the traffic states for corresponding lanes at the current intersection through:

$$
S=\operatorname{Concat}\left(S, E_{n b}\right),
$$

where $S$ represents the updated traffic state features, now augmented with the neighboring information embedding $E_{n b}$. This enriched representation enables the model to better capture the interdependencies between the current intersection and its neighbors, improving the overall traffic signal control performance.

## C. Decoupled Parameterized Action Reinforcement Learning in PH-DDPG

To address the limitations of traditional reinforcement learning methods in continuous action spaces, we introduce a Q-

![](https://cdn.mathpix.com/cropped/9fa6a952-964c-490a-bb7e-a1607225e48c-06.jpg?height=391&width=1616&top_left_y=189&top_left_x=254)
Fig. 4. Schematic diagram of the decoupled action space in the PH-DDPG framework. The critic network $Q_{\varphi}\left(s, \boldsymbol{x}_{k}\right)$ is trained using the reconstructed noisy action parameters, where the action parameter mask function $\psi\left(k, x_{k}\right)$ selectively masks the parameters of the chosen action $k$ and introduces Gaussian noise for the parameters of other actions $j \neq k$.

network $Q_{\varphi}\left(s, \boldsymbol{x}_{k}\right)$ that outputs a vector reward $\hat{\boldsymbol{r}} \in \mathbb{R}^{K}$. The action parameter vector $\boldsymbol{x}_{k}=\left\{x_{k_{1}}, x_{k_{2}}, \ldots, x_{k_{K}}\right\}$ encompasses all phase durations of the available discrete phase actions. The expected rewards for each action are associated with the predicted corresponding parameters, expressed as $\hat{\boldsymbol{r}}=Q_{\varphi}\left(s, \boldsymbol{x}_{k}\right)$.

This model departs from traditional scalar reward predictions, facilitating a more granular optimization of action parameters within a discrete-continuous hybrid action space. The network, parameterized by weights $\varphi$, is optimized through a loss function that minimizes the discrepancy between predicted and actual rewards:

$$
\min _{\varphi} \mathbb{E}_{\left(s, k, x_{k}, r, s^{\prime}\right) \sim D}\left(Q_{\varphi}\left(s, \psi\left(k, x_{k}\right)\right)-r-\gamma Q_{\varphi}^{*}\left(s^{\prime}, \pi_{\theta}\left(s^{\prime}\right)\right)\right)^{2}
$$

where $Q_{\varphi}^{*}\left(s^{\prime}, \pi_{\theta}\left(s^{\prime}\right)\right)$ denotes the maximum expected reward for the next state $s^{\prime}$. To further illustrate the decoupled action space and the masking process during the critic network training, we refer to Figure 4 The figure provides a schematic representation of how the action parameter vector $\boldsymbol{x}_{k}$ is decoupled and processed within the critic network. Specifically, during the training of the critic network, the action parameter mask function $\psi\left(k, x_{k}\right)$ is employed to reconstruct the noisy action parameters. This is achieved by selectively masking the action parameters associated with the chosen action $k$ while introducing Gaussian noise $\epsilon$ for the parameters corresponding to other actions $j \neq k$. The noise is sampled from a normal distribution $\mathcal{N}\left(\mu_{\Phi_{k}}, \sigma_{\Phi_{k}}^{2}\right)$, where $\mu_{\Phi_{k}}$ and $\sigma_{\Phi_{k}}^{2}$ are derived from the distribution $\Phi_{k} \sim D_{N}$. The action parameter mask function $\psi\left(k, x_{k}\right)$ is defined as:

$$
\boldsymbol{x}_{j}=\psi\left(k, x_{k}\right)= \begin{cases}x_{k}, & \text { if } j=k, \\ \epsilon \sim \mathcal{N}\left(\mu_{\Phi_{k}}, \sigma_{\Phi_{k}}^{2}\right), \Phi_{k} \sim D_{N}, & \text { if } j \neq k,\end{cases}
$$

where $\epsilon$ is Gaussian noise sampled from a normal distribution parameterized by the mean $\mu_{\Phi_{k}}$ and variance $\sigma_{\Phi_{k}}^{2}$. These parameters are derived from the distribution $\Phi_{k} \sim D_{N}$, where $D_{N}$ represents the data distribution over a batch of size $N$. Specifically, $N$ denotes the batch size used during training, and $\Phi_{k}$ is sampled from the empirical distribution of the batch data. This ensures that the Gaussian noise introduced for exploration is calibrated to the statistical properties of the training data, enhancing the stability and effectiveness of the exploration process.

The parameterized actor, denoted as $\pi_{\theta}(s)$, is designed to deduce the optimal configuration of action parameters $\boldsymbol{x}_{k}^{*}=\left\{x_{k_{1}}^{*}, x_{k_{2}}^{*}, \cdots, x_{k_{K}}^{*}\right\}=\pi_{\theta}(s)$. We rigorously prove that minimizing the negative sum of accumulated estimated rewards $-\sum_{k \in K} \hat{\boldsymbol{r}}_{k}$ identifies an vector of action parameters $\boldsymbol{x}_{k}^{*}$, which maximizes the expected reward obtained for each action executed in state $s$.

We use a deterministic policy gradient approach, wherein the policy is directly shaped by the gradients obtained from the Q-network relative to the action parameters. The optimization of the parameters in actor network during back-propagation is encapsulated by the following policy gradient formulation:

$$
\begin{array}{r}
\nabla_{\theta} J \approx \frac{1}{N} \sum_{i} \nabla_{\boldsymbol{x}_{k}}\left[\left.\sum_{j \in K} Q_{\varphi}\left(s, \boldsymbol{x}_{k}\right)_{j}\right|_{s=s_{i}, \boldsymbol{x}_{k}=\pi\left(s_{i}\right)}\right] \\
\left.\cdot \nabla_{\theta} \pi_{\theta}(s)\right|_{s=s_{i}} .
\end{array}
$$

This equation defines the gradient of the objective function $J$ with respect to the actor weights $\theta$.

To formally establish the validity of this approach, we need prove that minimizing the negative sum of accumulated estimated rewards $-\sum_{k \in K} \hat{\boldsymbol{r}}_{k}$ identifies a vector of action parameters, which maximizes the expected reward obtained for each action. First, let $x$ denote the action parameters, defined within a finite, simply connected real space, and let the action-value function $Q(s, a)$ be continuously differentiable with respect to $x$ :

Assumptions:

1) $\forall i \quad \in \quad K, \exists x_{i}^{*} \quad \in \quad \Phi_{i} \quad: \quad x_{i}^{*} \quad=$ $\arg \max _{x_{i}} \mathbb{E}_{(s, r) \sim E}\left(r \mid s, a_{i}, x_{i}\right)$.
2) $\forall i \in K, \forall x_{j} \in \Phi_{j}, j \in K \backslash\{i\}: \mathbb{E}_{(s, r) \sim E}\left(r \mid s, a_{i}, x_{i}\right)=$ $Q_{\varphi}\left(s,\left.\boldsymbol{x}\right|_{\boldsymbol{x}_{i}=x_{i}, \boldsymbol{x}_{j}=x_{j}}\right)_{i}$.

Proof:

1 From assumption 2, since the value of $\hat{\boldsymbol{r}}_{i}$ depends solely on the corresponding action parameter $x_{i}$ and is independent of other action parameters $x_{j}$, for $j \neq i$, we always have:
$$
\frac{\partial \hat{\boldsymbol{r}}_{i}}{\partial x_{j}}=0, \quad \forall j \neq i .
$$
Then, from assumption 2, we derive:
$$
\forall i \in K: \quad \mathbb{E}_{(s, r) \sim E}\left(r \mid s, a_{i}, x_{i}\right)=Q_{\varphi}\left(s,\left.\boldsymbol{x}\right|_{\boldsymbol{x}_{i}=x_{i}}\right)_{i}
$$

2 Let us consider the possibility of an alternative parameter array $\boldsymbol{x}^{\prime} \neq \boldsymbol{x}^{*}$ where $\sum_{i \in K} \hat{\boldsymbol{r}}_{i}\left|\boldsymbol{x}^{\prime}>\sum_{i \in K} \hat{\boldsymbol{r}}_{i}\right| \boldsymbol{x}^{*}$. we have that:
$$
\exists i \in K: \hat{\boldsymbol{r}}_{i}\left|\boldsymbol{x}^{\prime}>\hat{\boldsymbol{r}}_{i}\right| \boldsymbol{x}^{*}
$$
Let $x_{i}^{\prime}$ be denoted by $\left(\boldsymbol{x}^{\prime}\right)_{i}$, and based on Proof 1 , we have:
$$
\exists i \in K: Q_{\varphi}\left(s,\left.\boldsymbol{x}\right|_{\boldsymbol{x}_{i}=x_{i}^{\prime}}\right)_{i}>Q_{\varphi}\left(s,\left.\boldsymbol{x}\right|_{\boldsymbol{x}_{i}=x_{i}^{*}}\right)_{i}
$$
This is equivalent to:
$$
\begin{aligned}
& \exists i \in K, \exists x_{i}^{\prime} \in \Phi_{i}: \\
& \quad \mathbb{E}_{(s, r) \sim E}\left(r \mid s, a_{i}, x_{i}^{\prime}\right)>\mathbb{E}_{(s, r) \sim E}\left(r \mid s, a_{i}, x_{i}^{*}\right)
\end{aligned}
$$
contradicting assumption 1. It is concluded that there does not exist any parameter array $\boldsymbol{x}^{\prime}$ that achieves a higher value of $\sum_{i \in K} \hat{\boldsymbol{r}}_{i}$ than $\boldsymbol{x}^{*}$, affirming the superiority of $\boldsymbol{x}^{*}$ in maximizing the accumulated estimated rewards.

## D. The Implementation of PH-DDPG

The implementation of PH-DDPG can be divided into dual modes as delineated in Algorithm 1. This approach distinguishes between two methodologies based on their differing strategies for initializing and updating the replay buffer $D$.

Offline mode: In this configuration, the replay buffer $D$ is populated with a comprehensive dataset derived from historical data, reflecting a broad spectrum of environmental states. Transitions $\left(s, k, x_{k}, r, s^{\prime}\right)$, generated via established decision protocols, populate $D$ for foundational training.

Online mode: This mode initiates with a limited dataset in $D$, which is then incrementally enhanced with data from real-time interactions. This process involves sampling environmental states, optimizing action parameters $\boldsymbol{x}^{*}$ through the actor network $\pi_{\theta}(s)$, and calculating corresponding expected rewards. Subsequently, new transitions $\left(s, k, x_{k}^{*}, \boldsymbol{r}_{k}, s^{\prime}\right)$ are assimilated into $D$.

Experimental analyses are presented to comparatively assess their efficacy under distinct mode.

## V. Performance Evaluation

In this section, we conduct extensive experiments to demonstrate how our proposed model performs compared to other state-of-the-art methods. The experimental datasets strictly follow the real-world traffic characteristics. In addition to using the most frequently measured metric, we have also developed two novel metrics that better align with real-world application evaluations.

## A. Real-world Datasets

We utilize real-world traffic data from three cities: Jinan, Hangzhou, and New York. The road networks are obtained from OpenStreetMap, as illustrated in Figure 5 The Jinan dataset covers 12 intersections in Dongfeng Sub-district, while Hangzhou includes 16 intersections in Gudang Sub-district, both collected through roadside surveillance systems. The New

```
Algorithm 1 PH-DDPG Online/Offline Algorithm
Require: Discrete-continuous hybrid action set \(\mathcal{A}\) indexed by
    \(\left(k, x_{k}\right)\), maximum episodes \(M\), maximum time steps \(T\), interac-
    tion number \(H\) per episode, update frequency \(d\), target network
    update rate \(\tau\)
Ensure: Well-trained Q-network \(Q_{\varphi}\left(s, \boldsymbol{x}_{k}\right)\) and actor \(\pi_{\theta}(s)\)
    Initialize Q-network \(Q_{\varphi}\left(s, \boldsymbol{x}_{k}\right)\) and actor \(\pi_{\theta}(s)\) with random
    parameters \(\varphi\) and \(\theta\)
    Initialize target networks \(Q_{\varphi^{\prime}}\) and \(\pi_{\theta^{\prime}}\) with \(\varphi^{\prime} \leftarrow \varphi, \theta^{\prime} \leftarrow \theta\)
    Initialize replay buffer \(D\) with transitions \(\left(s, k, x_{k}, r, s^{\prime}\right)\) from
    predefined decision scheme
    for episode = 1 to \(M\) do
        for step = 1 to \(T\) do
            Sample batch of \(N\) experiences \(\left(s, k, x_{k}, r, s^{\prime}\right)\) from \(D\)
            Compute \(\boldsymbol{x}_{k}^{\prime} \leftarrow \pi_{\theta^{\prime}}\left(s^{\prime}\right)\)
            Construct action parameter mask \(\psi\left(k, x_{k}\right)\) using (7)
            Update Q-network \(Q_{\varphi}\) using (6)
            if step \(\bmod d==0\) then
                Compute \(\hat{\mathbf{r}}=Q_{\varphi}\left(s, \boldsymbol{x}_{k}, \pi_{\theta}(s)\right)\)
                Update actor \(\pi_{\theta}\) using (8)
                Update target networks:
                    \(\varphi^{\prime} \leftarrow \tau \varphi+(1-\tau) \varphi^{\prime}\)
                    \(\theta^{\prime} \leftarrow \tau \theta+(1-\tau) \theta^{\prime}\)
            end if
        end for
        if Online mode == True then
            for interaction = 1 to \(H\) do
                Sample state \(s\) from environment
                Compute \(\boldsymbol{x}^{*}=\pi_{\theta}(s)\) and \(\boldsymbol{r}=Q_{\varphi}\left(s, \boldsymbol{x}^{*}\right)\)
                Select action \(k \leftarrow \arg \max _{k \in[K]} \boldsymbol{r}_{k}\)
                Execute action \(\left(k, x_{k}^{*}\right)\), observe reward \(\boldsymbol{r}_{k}\) and next
    state \(s^{\prime}\)
                Store transition \(\left(s, k, x_{k}^{*}, \boldsymbol{r}_{k}, s^{\prime}\right)\) in \(D\)
            end for
        end if
    end for
```

York dataset comprises 196 intersections in Manhattan's Upper East Side, with traffic patterns derived from processed taxi trip records. All datasets contain detailed information about lanes, roads, intersections, and signal phases, with traffic flow represented by $(t, u)$, where $t$ indicates the entry time and $u$ represents the pre-determined route.

## B. Experimental Settings

In the experiment, we use the real-world traffic data from three cities: Jinan, Hangzhou and New York. Each dataset consists of lanes, roads, intersections, traffic flow and signal phases. The traffic flow data describes the movement of vehicles via $(t, u)$, where $t$ marks the entry time and $u$ its pre-determined route. For a fair comparison, all the models are executed on a workstation with the following specifications: 126GB memory, Intel Xeon(R) W-2255 CPU @ 3.70GHz × 20, and an NVIDIA GeForce RTX 3090 GPU card. We optimize all the models using the Adam optimizer for a maximum of 100 episodes. Learning rates are adjusted accordingly, and batch sizes are optimised for computational efficiency, $\gamma=0.8$. For online reinforcement learning, performance results are averaged over the last 10 episodes. For offline training of PH-DDPG and its variants, the replay buffer is initialized with data from 30 episodes and trained for 40

![](https://cdn.mathpix.com/cropped/9fa6a952-964c-490a-bb7e-a1607225e48c-08.jpg?height=621&width=1616&top_left_y=178&top_left_x=254)
Fig. 5. Study area road networks with controlled traffic signals (blue dots). (a) 12-intersection network with bidirectional traffic in Jinan; (b) 16-intersection system supporting uni- and bi-directional flows in Hangzhou; (c) 196-signal unidirectional network in Manhattan. Red polygons denote modeled areas.

episodes. Each phase ends with a three-second yellow light followed by a two-second red light.

## C. Comparative Methods

We compare our model with the following two categories of methods: conventional transportation methods and reinforcement learning (RL) methods.

Traditional methods: FixedTime [28] uses a predetermined plan for cycle length and phase duration, which is widely used when the traffic flow is steady. MaxPressure [6] is a method for network-level traffic signal control, which uses a greedy algorithm to choose the phase that maximizes pressure.

RL methods: FRAP [12] is another state-of-the-art RLbased method with a modified network to capture the phase competition relation between different traffic movements. MP-DQN [29] addresses parameterised action-space challenges through multi-pass separation of action-parameters, while in this work we specifically utilize phase timing as the action parameter. CoLight [18] employs a graph attention network to foster cooperation between intersections. Advanced-CoLight [22] adds the advanced traffic states to the observation of CoLight. AttentionLight [27] uses self-attention mechanisms to refine phase feature construction. DynamicLight [16] combines MQL for phase selection with a deep RL network for timing adjustments. DataLight [30] uses a CQL-based approach for offline training with cyclical, expert, and random datasets.

## D. Evaluation Metrics

Following existing studies as mentioned above, we use the average travel time (ATT) to evaluate the performance of different models. It calculates the average travel time of all vehicles in the system, which is the most frequently used measure in transportation. However, we have observed that the traffic backlogs are prematurely cleared at the end of simulation when calculating the ATT, which induces underestimation of results and cannot evaluate model performance fairly. Therefore, we design the destination-arrival average travel time (DATT) and the destination-arrival rate (DAR), that can conduct more accurate assessments and provide a clearer insight into the efficacy of traffic signal control strategies.

DATT: It measures the average travel time for vehicles that have reached their destinations, and directly indicates the effectiveness of TSC strategies in reducing travel times for commuters.

DAR: It calculates the proportion of vehicles arriving at their destinations relative to the total number of vehicles over a specific period. It provides insights into the effectiveness of TSC methods in managing traffic flow during specific periods. In all experiments in this paper, we calculate the DAR in an hour, which allows for a consistent comparison across different datasets.

## E. Performance Comparison

To fully evaluate the effectiveness of our method, we have generated PH-DDPG-NB, PH-DDPG-Cycle, PH-DDPG-Conservative, and PH-DDPG-Conservative-Cycle by our PH-DDPG algorithm template. These methods are designed to enhance signal phase durations according to real-time traffic conditions, with variations tailored to specific operational needs and scenarios.

PH-DDPG-NB: Integrates information from nearby intersections into the traffic state input for each lane at the current intersection, enhancing the model's responsiveness to dynamic traffic conditions.

PH-DDPG-Cycle: Derived from the original framework, it emphasizes cyclical phase transitions that either sustain the present phase or transition to a predetermined subsequent phase, closely simulating real-world scenarios. The core idea involves determining the optimal action $i$ and its best parameter $x$ given the current action $i_{\text {current }}$ and the next action $i_{\text {next }}$ :

$$
(i, x)= \begin{cases}\left(i_{\text {current }}, x_{i_{\text {current }}}\right), & \text { if } Q_{\varphi}\left(s, \boldsymbol{x}_{k}\right)_{i_{\text {current }}} \geq Q_{\varphi}\left(s, \boldsymbol{x}_{k}\right)_{i_{\text {next }}}, \\ \left(i_{\text {next }}, x_{i_{\text {next }}}\right), & \text { if } Q_{\varphi}\left(s, \boldsymbol{x}_{k}\right)_{i_{\text {current }}}<Q_{\varphi}\left(s, \boldsymbol{x}_{k}\right)_{i_{\text {next }}},\end{cases}
$$

where $i_{\text {current }}$ represents the current action, and $i_{\text {next }}$ represents the subsequent action. $Q_{\varphi}\left(s, \boldsymbol{x}_{k}\right)$ denotes the Q-value function, evaluated at state $s$ with action parameter $\boldsymbol{x}_{k}$.

TABLE I
Comparison of performance on the Jinan dataset. The higher DAR values indicate larger vehicle throughput (the higher, the better). The lower ATT or DATT values INDICATE LESS WAITING TIME (THE LOWER, THE BETTER). BEST RESULTS ARE BOLDED.
|  | Method | Jinan-1 |  |  | Jinan-2 |  |  | Jinan-3 |  |  |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- |
|  |  | ATT | DATT | DAR | ATT | DATT | DAR | ATT | DATT | DAR |
| Traditional | FixedTime | 499.9 | 463.3 | 0.7919 | 412.6 | 414.3 | 0.9099 | 445.7 | 438.4 | 0.8407 |
|  | MaxPressure | 319.9 | 329.4 | 0.9018 | 293.2 | 298.9 | 0.9486 | 291.0 | 300.5 | 0.9114 |
| Online RL | MP-DQN | 1014.3 | 591.4 | 0.3720 | 987.6 | 587.2 | 0.4872 | 1006.5 | 601.0 | 0.3981 |
|  | Colight | 311.8 | 320.8 | 0.9088 | 295.9 | 301.5 | 0.9464 | 292.6 | 302.0 | 0.9086 |
|  | QL-FRAP | 302.2 | 311.2 | 0.9123 | 287.3 | 292.9 | 0.9498 | 283.8 | 293.0 | 0.9137 |
|  | AttentionLight | 302.2 | 311.4 | 0.9109 | 286.9 | 292.6 | 0.9509 | 282.9 | 291.9 | 0.9119 |
|  | Advanced-CoLight | 290.8 | 299.2 | 0.9132 | 280.5 | 285.8 | 0.9505 | 275.6 | 284.4 | 0.9155 |
|  | DynamicLight | 287.6 | 296.0 | 0.9167 | 277.3 | 282.5 | 0.9507 | 273.6 | 282.3 | 0.9164 |
|  | PH-DDPG | 284.8 | 292.9 | 0.9171 | 273.7 | 275.8 | 0.9525 | 268.4 | 276.7 | 0.9183 |
|  | PH-DDPG-NB | 283.6 | 291.9 | 0.9186 | 271.8 | 274.3 | 0.9609 | 267.5 | 275.9 | 0.9191 |
| Offline RL | DataLight (random) | 290.8 | 299.4 | 0.9151 | 279.6 | 284.7 | 0.9507 | 277.4 | 286.2 | 0.9157 |
|  | DataLight (expert) | 288.6 | 296.9 | 0.9155 | 277.3 | 282.6 | 0.9521 | 273.7 | 282.1 | 0.9164 |
|  | PH-DDPG (random) | 286.2 | 294.6 | 0.9151 | 275.7 | 280.9 | 0.9521 | 270.8 | 279.3 | 0.9180 |


TABLE II
Comparison of performance on the Hangzhou dataset. The higher DAR values indicate larger vehicle throughput (the higher, the better). The lower ATT or DATT values INDicate less waiting time (the lower, the better). Best results are bolded.
|  | Method | Hangzhou-1 |  |  | Hangzhou-2 |  |  |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- |
|  |  | ATT | DATT | DAR | ATT | DATT | DAR |
| Traditional | FixedTime | 568.8 | 541.6 | 0.8176 | 559.5 | 452.7 | 0.5453 |
|  | MaxPressure | 334.2 | 344.7 | 0.9165 | 442.1 | 404.8 | 0.6268 |
| Online RL | MP-DQN | 1241.2 | 673.5 | 0.4023 | 1311.7 | 696.4 | 0.3011 |
|  | Colight | 338.4 | 348.0 | 0.9135 | 425.5 | 391.9 | 0.6492 |
|  | QL-FRAP | 328.1 | 337.9 | 0.9165 | 413.0 | 375.4 | 0.6569 |
|  | AttentionLight | 328.3 | 338.1 | 0.9155 | 414.1 | 374.7 | 0.6531 |
|  | Advanced-CoLight | 316.7 | 326.5 | 0.9185 | 408.3 | 389.2 | 0.6623 |
|  | DynamicLight | 316.2 | 325.4 | 0.9208 | 406.1 | 384.8 | 0.6672 |
|  | PH-DDPG | 308.1 | 317.1 | 0.9226 | 398.2 | 374.3 | 0.6782 |
|  | PH-DDPG-NB | 307.9 | 317.2 | 0.9235 | 399.5 | 369.2 | 0.6681 |
| Offline RL | DataLight (random) | 318.6 | 327.9 | 0.9192 | 402.1 | 372.8 | 0.6652 |
|  | DataLight (expert) | 314.2 | 323.5 | 0.9205 | 398.2 | 381.7 | 0.6755 |
|  | PH-DDPG (random) | 309.3 | 318.3 | 0.9219 | 397.5 | 377.9 | 0.6729 |


PH-DDPG-Conservative: Aligning with the foundational framework, it constrains temporal adjustments within a 5second margin, a deliberate design choice tailored for preliminary real-world applications to mitigate substantial fluctuations in signal temporalities.

PH-DDPG-Conservative-Cycle: This version amalgamates the conservative time adjustment methodology and phase selection techniques of the Conservative and Cycle iterations, culminating in a comprehensive model tailored for the seamless adoption of PH-DDPG in authentic traffic settings.

1) Overall Performance: Table I and Table II demonstrate the overall performance under multiple real-world datasets concerning the ATT, DATT, and DAR. PH-DDPG achieves a new state-of-the-art performance. While MP-DQN similarly addresses parameterised actions in a parallel framework, it demonstrates limited effectiveness when handling phase timing as action parameters, particularly exhibiting persistent convergence failures in the New York dataset (Table III). This suggests the necessity for further adaption efforts of MP-DQN in traffic control applications. In offline mode, PH-DDPG exhibits superior robustness, outperforming DataLight even when trained on random datasets. This feature underscores the flexibility and efficacy of PH-DDPG, diminishing the need for expert datasets and expediting the deployment of traffic management solutions. Compared to DataLight (expert), PH-DDPG reduces ATT by $1.56 \%$ and $0.18 \%$, and reduces DATT by $1.61 \%$ and $1.00 \%$ in Hangzhou-1 and Hangzhou-2, respectively. These findings underscore the inherent advantage of PH-DDPG in obviating the need for expert data, thereby streamlining the deployment process of algorithms. Addition-

TABLE III
Comparison of performance on the New York dataset. The higher DAR values indicate larger vehicle throughput (the higher, the better). The lower ATT or DATT values INDicate less waiting time (the lower, the better). Best results are bolded.
|  | Method | New York-1 |  |  | New York-2 |  |  |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- |
|  |  | ATT | DATT | DAR | ATT | DATT | DAR |
| Traditional | FixedTime | 1466.5 | 1047.6 | 0.1850 | 1581.7 | 1041.1 | 0.1139 |
|  | MaxPressure | 1229.3 | 917.4 | 0.3235 | 1440.7 | 865.9 | 0.1797 |
| Online RL | MP-DQN | 1786.1 | 1147.6 | 0.1102 | - | - | - |
|  | Colight | 1096.3 | 697.6 | 0.3657 | 1370.0 | 755.2 | 0.2136 |
|  | QL-FRAP | 1105.0 | 778.7 | 0.3851 | 1511.4 | 794.1 | 0.1314 |
|  | AttentionLight | 1194.5 | 677.0 | 0.2931 | 1491.5 | 778.4 | 0.1438 |
|  | Advanced-CoLight | 1058.5 | 638.3 | 0.3942 | 1304.1 | 721.8 | 0.2489 |
|  | DynamicLight | 1145.1 | 791.7 | 0.3441 | 1397.6 | 719.5 | 0.1944 |
|  | PH-DDPG | 1070.1 | 694.9 | 0.3999 | 1318.0 | 758.9 | 0.2511 |
|  | PH-DDPG-NB | 976.4 | 730.1 | 0.4918 | 1233.0 | 789.2 | 0.3075 |
| Offline RL | PH-DDPG (random) | 1092.8 | 704.8 | 0.3728 | 1337.1 | 641.7 | 0.2237 |


![](https://cdn.mathpix.com/cropped/9fa6a952-964c-490a-bb7e-a1607225e48c-10.jpg?height=608&width=1598&top_left_y=995&top_left_x=262)
Fig. 6. ATT with error bars representing model variance under Jinan and Hangzhou datasets.

ally, the performance on the New York dataset further validates the effectiveness of PH-DDPG, particularly in complex urban settings. As shown in Table III, PH-DDPG significantly outperforms Advanced-CoLight in both New York-1 and New York-2, achieving notable reductions in ATT by 7.76\% and 5.45\%, and enhancements in DAR by 9.76\% and 5.86\%. This performance is primarily due to PH-DDPG's ability to utilize state information from a single intersection and effectively incorporate information from neighboring nodes, addressing the limitations faced in densely interconnected urban areas.
2) Evaluation of PH-DDPG Variants in Offline Mode: As illustrated in Figure 6, the performance of the PH-DDPG models across various datasets reveals distinct strengths in their effectiveness and reliability. The PH-DDPG model, facilitating optimal phase selection, consistently outperforms by showcasing the lowest ATT and minimal variability across all datasets. Similarly, the PH-DDPG-Conservative model, although exhibiting slightly higher ATT values, maintains very low variances, highlighting its reliability in initial realworld deployments. In contrast, the PH-DDPG-Cycle and PH- DDPG-Conservative-Cycle models, designed to mimic realworld cyclic phase transitions, show higher ATT values and larger variances. This suggests less stability and efficiency, indicating a need for further optimization to enhance their performance in complex traffic environments. In summary, the dynamic selection of optimal phases emerges as the pivotal element in enhancing traffic management efficiency. While conservative strategies ensure consistent performance with minimal interference, cyclic models necessitate further finetuning to attain similar levels of stability and efficacy.

## F. Ablation Study

Figure 7 illustrates the variations in averaged travel time (ATT) during the training of PH-DDPG across three Jinan datasets (Jinan-1, Jinan-2, Jinan-3), using a shared random exploration dataset. The model is saved after each episode and evaluated in real-traffic scenarios. Without masking, the model exhibits erratic behavior, resulting in high ATT values without convergence. We further compare two masking strategies: Gaussian noise masking and fixed-value masking, where the

![](https://cdn.mathpix.com/cropped/9fa6a952-964c-490a-bb7e-a1607225e48c-11.jpg?height=520&width=1699&top_left_y=193&top_left_x=213)
Fig. 7. Evolution of averaged travel time (ATT) across three Jinan datasets during PH-DDPG offline training with random exploration dataset. Model checkpoints from each training episode were evaluated in real traffic scenarios, comparing three masking strategies: (1) Gaussian noise masking (red), (2) constant mean-value masking (blue), and (3) no masking (green).

TABLE IV
Sensitivity Analysis of Mini-batch Size $N$ on Jinan1/2/3. Values represent mean ± standard deviation of ATT (seconds) across 4 experimental runs. The episode column indicates the mean episode at which the optimal ATT was achieved across the three DATASETS.
| $N$ (Mini-batch) | Jinan-1 ATT (s) | Jinan-2 ATT (s) | Jinan-3 ATT (s) | Optimal ATT Episode (mean) |
| :--- | :--- | :--- | :--- | :--- |
| 20 | 421.2 ± 58.2 | $296.3 \pm 5.9$ | $289.8 \pm 4.2$ | 74 |
| 60 | $289.8 \pm 2.3$ | $279.4 \pm 3.9$ | $273.2 \pm 1.3$ | 18 |
| 80 (Ours) | 286.2 ± 1.2 | $276.2 \pm 2.1$ | $270.8 \pm 0.8$ | 26 |
| 120 | 285.9 ± 0.9 | $275.8 \pm 1.7$ | $270.1 \pm 0.6$ | 48 |
| 250 | 285.1 ± 0.6 | 276.0 ± 1.0 | 269.6 ± 0.3 | 72 |


latter includes two experimental setups-zero-masking and mean-based masking. Zero-masking fails to converge similarly to the unmasked case, while mean-based masking shows a partial convergence trend. However, both fixed-value masking methods are significantly outperformed by our proposed Gaussian noise masking, which achieves superior optimization. This comparison underscores the critical role of Gaussian noise masking in enhancing the performance of our PH-DDPG algorithm.

## G. Parameter Sensitivity Analysis

The mini-batch size $N$ for Gaussian exploration noise significantly impacts the training performance of our model. To quantify this effect, we conducted four experiments for each $N$ value, with each experiment limited to a maximum of 80 episodes. Table IV summarizes the results across three datasets (Jinan-1, Jinan-2, and Jinan-3), reporting the average travel time (ATT) and the mean episode at which the optimal ATT was achieved.

As shown in Table IV, larger mini-batch sizes $N$ generally yield superior ATT performance, with $N=250$ achieving the lowest ATT values across all datasets. This improvement is attributed to the increased diversity of Gaussian noise samples, which enhances the stability of gradient estimation during training. However, the benefits of larger $N$ must be balanced against computational efficiency and convergence speed. While $N=250$ achieves the best theoretical ATT per- formance, it requires significantly more episodes to converge compared to smaller batch sizes.

For a deeper understanding of this phenomenon, we analyze the gradient contribution using the following mathematical framework. The gradient of each reward $r$ with respect to the action parameters $x$ is computed as a proportion of the total gradient of the sum of rewards $\sum_{k \in[K]} r$. Specifically, the gradient contribution matrix is derived from the Jacobian matrices of $\boldsymbol{r}$ with respect to $\boldsymbol{x}$ :

$$
\text { Contr }_{i j}=\left|\sum_{n=1}^{N}\left(\frac{\partial r_{i}^{(n)}}{\partial x_{j}^{(n)}} / \frac{\partial \sum_{k \in[K]} r_{k}^{(n)}}{\partial x_{j}^{(n)}}\right)\right| .
$$

Each row of the gradient contribution matrix is then normalized proportionally:

$$
\tilde{\text { Contr }}_{i j}=\frac{\text { Contr }_{i j}}{\sum_{i=1}^{K} \text { Contr }_{i j}} .
$$

Visualizations of $\tilde{C o n t r}_{i j}$ in Figures 8 and 9 analyze the gradient patterns extracted during Actor network training, specifically investigating the average directional influence of action rewards on their corresponding parameters. The observed diagonal dominance in these matrices reveals fundamental relationships: higher diagonal intensity indicates that each action's Q-value prediction predominantly relies on its own parametric configuration ( $x_{i}^{(n)}$ for action $a_{i}$ ), while offdiagonal elements quantify the unintended coupling where Q-

![](https://cdn.mathpix.com/cropped/9fa6a952-964c-490a-bb7e-a1607225e48c-12.jpg?height=421&width=1416&top_left_y=198&top_left_x=359)
Fig. 8. The normalized proportional gradient contribution matrices from episodes 3, 5, and 18, generated during the training of PH-DDPG on the Jinan-1 datasets with $N=80$.

![](https://cdn.mathpix.com/cropped/9fa6a952-964c-490a-bb7e-a1607225e48c-12.jpg?height=421&width=1414&top_left_y=776&top_left_x=361)
Fig. 9. The normalized proportional gradient contribution matrices from episodes 3, 5, and 18, generated during the training of PH-DDPG on the Jinan-1 datasets with $N=250$.

estimates become influenced by extraneous action parameters ( $x_{j}^{(n)}$ where $j \neq i$ ). The strengthened diagonal pattern with larger $N$ (clearly seen in Fig. 9) confirms that increasing $N$ enhances the effectiveness of the mask function in minimizing noise relative to the total gradient, thereby stabilizing the training process.

In practice, we select $N=80$ as the optimal mini-batch size for both online and offline training modes. This choice balances computational efficiency with performance, particularly in online learning scenarios where rapid convergence is critical. Although larger $N$ values slightly improve ATT, they require additional training iterations or larger training sets, which is undesirable in time-sensitive applications.

## VI. Conclusion

This study introduces PH-DDPG, a unified reinforcement learning framework that simultaneously optimizes traffic signal phase sequencing and duration through integrated parameter learning-contrasting with conventional two-stage optimization approaches-thereby improving real-world applicability. To address decoupled action constraints in dynamic environments, we designed a Gaussian Noise based action masking mechanism. The framework's dual offline/online deployment modes ensure operational flexibility, while extensive empirical evaluations on real-world traffic datasets demonstrate significant superiority over state-of-the-art baselines. Also, we propose transitional algorithm variants to facilitate practical adoption, enabling incremental migration from rulebased configurations to fully adaptive control through configurable action boundaries-a critical feature for balancing stability and adaptability in industrial deployments. Nevertheless, limitations persist: our evaluation scenarios are predominantly confined to established urban traffic patterns, lacking systematic assessment in alternative hybrid action space decisionmaking scenarios. Future investigations prioritize two critical extensions:(1) advancing hybrid action space decision-making through multi-agent coordination mechanisms specifically designed for large-scale urban networks, and (2) systematically extending the application scenarios of this methodologies in hybrid action space settings.

## References

[1] PB Hunt, DI Robertson, RD Bretherton, and M Cr Royle. The scoot online traffic signal optimisation technique. Traffic Engineering \& Control, 23(4), 1982.
[2] Keshuang Tang, Manfred Boltze, Hideki Nakamura, and Zong Tian. Global practices on road traffic signal control: Fixed-time control at isolated intersections. Elsevier, 2019.
[3] Qiangqiang Guo, Li Li, and Xuegang Jeff Ban. Urban traffic signal control with connected and automated vehicles: A survey. Transportation research part C: emerging technologies, 101:313-334, 2019.
[4] Carlos F Daganzo. The cell transmission model, part ii: network traffic. Transportation Research Part B: Methodological, 29(2):79-93, 1995.
[5] Bao-Lin Ye, Weimin Wu, Keyu Ruan, Lingxi Li, Tehuan Chen, Huimin Gao, and Yaobin Chen. A survey of model predictive control methods for traffic signal control. IEEE/CAA Journal of Automatica Sinica, 6(3):623-640, 2019.
[6] Pravin Varaiya. Max pressure control of a network of signalized intersections. Transportation Research Part C: Emerging Technologies, 36:177-195, 2013.
[7] Hua Wei, Guanjie Zheng, Vikash Gayah, and Zhenhui Li. Recent advances in reinforcement learning for traffic signal control: A survey of models and evaluation. ACM SIGKDD Explorations Newsletter, 22(2):12-18, 2021.

[8] Thomas L Thorpe and Charles W Anderson. Traffic light control using sarsa with three state representations. Technical report, Citeseer, 1996.
[9] Baher Abdulhai, Rob Pringle, and Grigoris J Karakoulas. Reinforcement learning for true adaptive traffic signal control. Journal of Transportation Engineering, 129(3):278-285, 2003.
[10] Volodymyr Mnih, Koray Kavukcuoglu, David Silver, Andrei A Rusu, Joel Veness, Marc G Bellemare, Alex Graves, Martin Riedmiller, Andreas K Fidjeland, Georg Ostrovski, et al. Human-level control through deep reinforcement learning. nature, 518(7540):529-533, 2015.
[11] Hua Wei, Guanjie Zheng, Huaxiu Yao, and Zhenhui Li. Intellilight: A reinforcement learning approach for intelligent traffic light control. In Proceedings of the 24th ACM SIGKDD international conference on knowledge discovery \& data mining, pages 2496-2505, 2018.
[12] Guanjie Zheng, Yuanhao Xiong, Xinshi Zang, Jie Feng, Hua Wei, Huichu Zhang, Yong Li, Kai Xu, and Zhenhui Li. Learning phase competition for traffic signal control. In Proceedings of the 28th ACM international conference on information and knowledge management, pages 1963-1972, 2019.
[13] Hua Wei, Chacha Chen, Guanjie Zheng, Kan Wu, Vikash Gayah, Kai Xu, and Zhenhui Li. Presslight: Learning max pressure control to coordinate traffic signals in arterial network. In Proceedings of the 25th ACM SIGKDD international conference on knowledge discovery \& data mining, pages 1290-1298, 2019.
[14] Afshin Oroojlooy, Mohammadreza Nazari, Davood Hajinezhad, and Jorge Silva. Attendlight: Universal attention-based reinforcement learning model for traffic signal control. Advances in Neural Information Processing Systems, 33:4079-4090, 2020.
[15] Qiang Wu, Liang Zhang, Jun Shen, Linyuan Lü, Bo Du, and Jianqing Wu. Efficient pressure: Improving efficiency for signalized intersections. arXiv preprint arXiv:2112.02336, 2021.
[16] Liang Zhang, Qiang Wu, Jun Shen, Linyuan Lü, Bo Du, Akbar Telikani, Jianqing Wu, and Shubin Xie. Dynamiclight: Dynamically tuning traffic signal duration with drl. arXiv preprint arXiv:2211.01025, 2022.
[17] Jiaming Lu, Jingqing Ruan, Haoyuan Jiang, Ziyue Li, Hangyu Mao, and Rui Zhao. Dualight: Enhancing traffic signal control by leveraging scenario-specific and scenario-shared knowledge. arXiv preprint arXiv:2312.14532, 2023.
[18] Hua Wei, Nan Xu, Huichu Zhang, Guanjie Zheng, Xinshi Zang, Chacha Chen, Weinan Zhang, Yanmin Zhu, Kai Xu, and Zhenhui Li. Colight: Learning network-level cooperation for traffic signal control. In Proceedings of the 28th ACM international conference on information and knowledge management, pages 1913-1922, 2019.
[19] Chacha Chen, Hua Wei, Nan Xu, Guanjie Zheng, Ming Yang, Yuanhao Xiong, Kai Xu, and Zhenhui Li. Toward a thousand lights: Decentralized deep reinforcement learning for large-scale traffic signal control. In Proceedings of the AAAI conference on artificial intelligence, volume 34, pages 3414-3421, 2020.
[20] Junfan Lin, Yuying Zhu, Lingbo Liu, Yang Liu, Guanbin Li, and Liang Lin. Denselight: Efficient control for large-scale traffic signals with dense feedback. arXiv preprint arXiv:2306.07553, 2023.
[21] Xiaoyuan Liang, Xunsheng Du, Guiling Wang, and Zhu Han. A deep reinforcement learning network for traffic light cycle control. IEEE Transactions on Vehicular Technology, 68(2):1243-1253, 2019.
[22] Liang Zhang, Qiang Wu, Jun Shen, Linyuan Lü, Bo Du, and Jianqing Wu. Expression might be enough: representing pressure and demand for reinforcement learning based traffic signal control. In International Conference on Machine Learning, pages 26645-26654. PMLR, 2022.
[23] Gengyue Han, Xiaohan Liu, Xianyue Peng, Hao Wang, and Yu Han. Cyclight: learning traffic signal cooperation with a cycle-level strategy. arXiv preprint arXiv:2401.08121, 2024.
[24] Haoqing Luo, Yiming Bie, and Sheng Jin. Reinforcement learning for traffic signal control in hybrid action space. IEEE Transactions on Intelligent Transportation Systems, 25(6):5225-5241, 2024.
[25] Noe Casas. Deep deterministic policy gradient for urban traffic light control. ArXiv, abs/1703.09035, 2017.
[26] Warwick Masson, Pravesh Ranchod, and George Konidaris. Reinforcement learning with parameterized actions. In Proceedings of the AAAI conference on artificial intelligence, volume 30, 2016.
[27] Liang Zhang, Qiang Wu, and Jianming Deng. Attentionlight: Rethinking queue length and attention mechanism for traffic signal control. arXiv preprint arXiv:2201.00006, 2021.
[28] Peter Koonce et al. Traffic signal timing manual. Technical report, United States. Federal Highway Administration, 2008.
[29] Craig J. Bester, Steven D. James, and George D. Konidaris. Multi-pass Q-networks for deep reinforcement learning with parameterised action spaces. arXiv preprint arXiv:1905.04388, 2019.
[30] Liang Zhang and Jianming Deng. Data might be enough: Bridge realworld traffic signal control using offline reinforcement learning. arXiv preprint arXiv:2303.10828, 2023.

[^0]:    ${ }^{\text {§ }}$ Corresponding author: Jiatian Pi. Email: pijiatian@cqnu.edu.cn
    Sponsored by Natural Science Foundation of Chongqing (Grant No. CSTB2022NSCQ-LZX0040, CSTB2023NSCQ-LZX0012, CSTB2023NSCQ-LZX0160).

