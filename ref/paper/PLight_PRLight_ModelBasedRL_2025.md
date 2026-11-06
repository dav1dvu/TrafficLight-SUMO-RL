# Enhancing Traffic Signal Control through Model-based Reinforcement Learning and Policy Reuse 

Yihong Li ${ }^{\mathrm{a}}$, Chengwei Zhang ${ }^{\mathrm{a}, *}$, Furui Zhan ${ }^{\mathrm{a}, *}$, Wanting Liu ${ }^{\mathrm{a}}$, Kailing Zhou ${ }^{\mathrm{a}}$, Longji Zheng ${ }^{\text {a }}$<br>${ }^{a}$ Dalian Maritime University, 1 Linghai Road, Dalian, 116026, Liaoning, China


#### Abstract

Multi-agent reinforcement learning (MARL) has shown significant potential in traffic signal control (TSC). However, current MARL-based methods often suffer from insufficient generalization due to the fixed traffic patterns and road network conditions used during training. This limitation results in poor adaptability to new traffic scenarios, leading to high retraining costs and complex deployment. To address this challenge, we propose two algorithms: PLight and PRLight. PLight employs a model-based reinforcement learning approach, pretraining control policies and environment models using predefined source-domain traffic scenarios. The environment model predicts the state transitions, which facilitates the comparison of environmental features. PRLight further enhances adaptability by adaptively selecting pre-trained PLight agents based on the similarity between the source and target domains to accelerate the learning process in the target domain. We evaluated the algorithms through two transfer settings: (1) adaptability to different traffic scenarios within the same road network, and (2) generalization across different road networks. The results show that PRLight significantly reduces the adaptation time compared to learning from scratch in new TSC scenarios, achieving optimal performance using similarities between available and target scenarios.


Keywords: Traffic Signal Control, Learning Efficiency, Transfer Learning, Model-based Reinforcement Learning

[^0]
## 1. Introduction

As urbanization progresses, traffic congestion becomes increasingly severe, significantly affecting people's daily lives. Traffic Signal Control (TSC) systems are considered effective solutions to alleviate congestion by optimizing traffic light timings and improving road efficiency [1]. Recently, Multi-Agent Reinforcement Learning (MARL) methods have gained widespread attention for TSC tasks. However, MARL still faces many challenges when dealing with complex and variable traffic scenarios. Most existing methods focus on training models under predefined demand scenarios for specific times of day (TOD) [2]. The partial observability of the environment or sparse reward feedback requires even well-trained agents to perform extensive exploration when encountering unfamiliar TOD scenarios, thereby limiting their ability to utilize environmental knowledge.

As a result, it is difficult to make efficient decisions and retrain the model in new environments, which wastes computational resources and makes real-world deployment challenging. Transfer learning (TL) [3] is commonly used to address issues such as low sampling efficiency, slow training speed, and poor generalization in new environments for MARL-based TSC methods. TL involves applying knowledge from existing tasks or domains (the source domain) to related new tasks (the target domain). The core idea is to leverage knowledge, features, or models from the source domain to assist with tasks in the target domain, especially when data are limited or model training is challenging. In adaptive TSC based on reinforcement learning, transfer learning remains an emerging topic facing significant challenges. This complexity stems from the need to transfer knowledge within the framework of Markov decision processes, which requires defining formal rules for traffic scenario models and designing mechanisms for knowledge storage and transfer to incorporate expert insights effectively.

When applying TL to practical ATSC problems, three issues need to be considered: (1) How to characterize transferable source knowledge? (2) What criteria determine the most suitable source domain knowledge? and (3) How to effectively utilize the source domain knowledge? Existing methods offer valuable insights, e.g., leverages graph neural networks to learn spatial relationships at intersections [2], transfers experience among agents within a road network through an experience classifier [4], and use meta-RL to train a generalized meta-learner for multiple tasks [5, 6]. However, these methods still face limitations, such as being restricted to single-intersection tasks, lacking cross-domain transferability, and potentially losing task-specific information. These limitations collectively highlight the need for a method that can handle multi-intersection tasks, adapt to di-
verse road configurations, and enable effective cross-domain transfer. To address these challenges, our method introduces an agent pool mechanism to assist the target agent in learning and adapting to new environments, by supporting knowledge transfer across multi-intersection networks and different road settings, overcoming the limitations of single-intersection tasks, network-specific solutions, and generalized models that lose task-specific details.

We identified that transferable source domain knowledge can be derived from the inherent similarities in traffic network states, as demonstrated by prior work [7] leveraging the symmetry of road topology and traffic flow characteristics. This insight suggests that experiences and decisions from similar environments can be applied to unknown traffic scenarios. Thus, our approach focuses on learning environmental models for traffic networks, comparing the similarity of states in unknown scenarios, and using policies from highly similar environments to aid decision-making in target tasks. To achieve this, we designed agent models for both source and target domains to extract and transfer knowledge. Inspired by model-based reinforcement learning approaches like MQL [8], our network model consists of three components: an Encoder, a Decoder, and a Q-network. The Encoder extracts key features from raw observations by filtering out redundant information. The Decoder, sharing the feature extraction module with the Q-network, predicts the next observation based on the extracted features and actions, learning the state transition model. The Q-network, as the decision-making module, evaluates each action in the current state and selects the best one. Together, the Encoder-Decoder serves as the environmental model, providing external knowledge to facilitate learning in the target task.

After determining the agent model, we focus on reusing source domain knowledge for agent transfer. In the field of RL, TL can be categorized into objective transfer (reshaping the reward function), parameter transfer (reusing network weights), and behavior transfer (leveraging expert policies). Our work adopts behavior transfer [9], which directly utilize the source task's policy to construct the target policy. This approach enables faster adaptation by utilizing high-quality experiences without additional training or network adjustments, thereby reducing computational costs and improving efficiency in ATSC tasks. Specifically, the target agent selects appropriate policies from an agent pool based on similarity weights during interactions with the environment. These weights measure the similarity between source and target tasks using the Euclidean distance between the predicted feature vectors of each policy's decoder and the actual observed feature vectors in the target domain. A smaller distance indicates higher similarity and weight. To validate our method, we conducted transfer experiments from
two perspectives: adapting to varying traffic flows within the same network and generalizing across different networks. Additionally, we performed ablation studies to analyze the impact of jointly learning the environmental model and policy on overall performance. The results show that our method outperforms others in terms of performance, convergence speed, and stability.

In summary, our contributions are as follows:

- We propose a model-based RL approach PLight (Predictive Light) that simultaneously learns the state transition model of task environments and their policies. Those environmental prediction models serve as a knowledge aid for learning new tasks.
- Based on the pre-trained source models, we propose a transfer RL framework PRLight (Policy-Reuse Light) using policy reuse. It calculates similarity weights between tasks to select the most appropriate policy for the target agent. This approach helps the agent explore more effectively in the early stages, thereby improving learning efficiency and training speed.
- We designed a diverse set of traffic network environments and evaluated our transfer method using three types of road networks and eight traffic flow datasets. We also tested the pre-trained model on all tasks to determine whether simultaneously learning the environment model and policy impacts the policy's performance.

The remainder of this paper is organized as follows. Section 2 discusses related work. Section 3 introduces the background knowledge of ATSC and TRL. Section 4.1 presents the proposed algorithm. Section 5 details the experiments and performance analysis. Finally, Section 6 concludes the article.

## 2. Related works

In this section, we provide a comprehensive review of the literature, focusing on three key aspects: the application of DRL in ATSC, an overview of Transfer RL and the generalization of DRL in ATSC.

### 2.1. Application of DRL in ATSC

Research on ATSC using DRL has garnered significant attention in recent years. TSC is essentially a multi-agent cooperative task that aims to improve control efficiency, reduce congestion, and lower vehicle emissions. Effective communication between agents is key. Studies such as those by Chu et al. [10], Wei
et al. [11], and Wang et al. [12] have improved interagent communication by incorporating information or policies from neighboring agents using Graph Attention Networks (GAT) or Long Short-Term Memory (LSTM). These methods optimize system performance and form globally optimal policies through collaborative decision-making. Beyond efficiency, TSC also focuses on fairness and safety. Fairness involves equitable resource allocation among vehicles or intersections. For example, FIT [13] balanced efficiency and fairness by modifying the reward function, inspired by the Proportional Fairness (PF) algorithm. VF-MAPPO [14] further optimized traffic efficiency with vehicle-level fairness by modeling fairness as a constraint. In competitive scenarios, EMVLight [15] prioritized emergency vehicles by modeling emergency lane formation based on the capacity of the road segment and the count of vehicles. SafeLight [16] integrating road safety standards into DRL to achieve zero-collision intersections. To address real-world complexity, studies such as FRAP [17] proposed structure-agnostic models for diverse intersections, while IG-RL [18] used Graph Neural Networks (GNNs) to handle varying lane numbers and topologies.

Despite progress, current DRL applications in TSC face challenges. Most studies rely on trial-and-error in simulators in time-of-day (TOD) scenarios [2], resulting in low training efficiency and slow convergence. These methods often require retraining for new environments, which is impractical in real-world settings. Future research should focus on improving the generalization of DRL algorithms to enable rapid adaptation to new environments.

### 2.2. Deep Transfer Reinforcement Learning

In TSC problems, the real-world traffic conditions are dynamic and constantly changing. Most existing methods require continuous interaction with the environment through trial-and-error learning, which incurs significant costs and is impractical for real-world deployment. Therefore, enhancing the generalizability of reinforcement learning agents in TSC tasks is crucial. Transfer learning (TF) is an effective way to improve the generalization of RL, with applications broadly categorized as objective transfer, parameter transfer, and behavior transfer. Objective transfer reshapes the objective function using external knowledge, as seen in methods like PBRS [19], PBA [20], DPB [21], and DPBA [22]. Parameter transfer initializes the neural network of the target task with parameters from a source task, exemplified by the shared representation extraction network proposed by Rusu et al. [23]. However, these methods may fail to capture environment-specific nuances. Behavior transfer, on the other hand, leverages source policy experiences to enhance exploration in the target task by selecting optimal source policies for
the rapid acquisition of high-value experience samples. This approach, explored in studies such as [24, 25, 26], enables efficient exploration and accelerated learning.

Our work focuses on behavior transfer, which provides an initial optimal policy that allows the agent to adapt to the environment more quickly. Unlike objective and parameter transfer, behavior transfer does not require distillation or additional adaptation training, thus avoiding computational waste and offering a more efficient solution for DRL optimization.

### 2.3. Generalization of DRL in ATSC

Indeed, there are numerous TL works applied in ATSC tasks. TL-GNN [2] addresses the limited exploration issue in predefined TOD scenarios by representing the state as a graph structure and using GNNs, enabling agents to learn spatial relationships between intersections and transfer relational knowledge to unseen data. However, it focuses on single intersections and is not applicable to multiintersection road networks. Exp-TL-TSC [4] introduces transfer learning by categorizing experiences using classifiers, providing high-quality initial experiences to aid in the learning of the target agent. GeneralLight [5] and MetaLight [6] employ model-agnostic meta-reinforcement learning to train a meta-learner with robust initial parameters, allowing rapid adaptation to new environments with minimal fine-tuning. Similarly, Multi-View Encoder TSC [27] divides training into three stages: specialized training for individual intersections, collaborative training of a seed apprentice, and adaptive training at target intersections. However, these methods are based on shared network parameters between environments, which can cause a loss of personalized information learned in other contexts.

Compared to these works, our method supports knowledge transfer across different multi-intersection traffic networks and leverages diverse policies from an agent pool to enable the target agent to learn tasks in the target domain more effectively.

## 3. Preliminaries

This section provides an overview of problem modeling for the ATSC task and the configuration of the source and target domains in TL. We list the main notations in Table 1.

Table 1: Key Notations and Definitions
| Notation | Definition |
| :--- | :--- |
| $o_{i}$ | Observation of agent $i$ |
| $a_{i}$ | Action of agent $i$ |
| $u_{i, l}$ | Queue length of intersection $i$ |
| $r_{i}$ | Individual reward of intersection $i$ |
| $\mathcal{M}_{s}$ | Set of source domain tasks |
| $\mathcal{M}_{s}$ | Source domain task |
| $\mathcal{M}_{\text {tar }}$ | Target domain task |
| $\mathcal{K}_{s}$ | External knowledge from the source domain |
| $\mathcal{K}_{\text {tar }}$ | Internal knowledge from the target domain |


### 3.1. Multi-intersection ATSC as a Markov Game

The task of TSC within a road network can be regarded as a multi-agent problem, and it is modeled using a partially observable Markov game (POMG). It can be formalized as an $\mathcal{M}=\langle\mathcal{N}, \mathcal{S}, \mathcal{O}, \mathcal{A}, \mathcal{P}, \mathcal{R}, \gamma\rangle$ tuple. Here, $\mathcal{N}$ denotes a set of $n$ agents. In our setup, the number of agents $n$ is equal to the number of intersections, which means that each intersection is assigned an agent for control. $\mathcal{S}$ denotes a finite state space, and $\mathcal{O}$ denotes the observation space. Agents obtain local observations $o \in \mathcal{O}$ derived from the global state $s \in \mathcal{S}$. $\mathcal{P}$ denotes the transition probability function. The agent $i$ executes an action $a_{i}$ based on its local observation $o_{i}$. The decisions of all agents form a joint action $\boldsymbol{a}=\left\{a_{1}, a_{2}, \ldots, a_{n}\right\}$, which governs the transition of the state from $s$ to $s^{\prime}$ according to the distribution $\mathcal{P}\left(s^{\prime} \mid s, \boldsymbol{a}\right)$. Upon transition to the next state, each intersection receives a corresponding reward. The rewards are obtained from the reward function $S \times A_{1} \times A_{2} \times \ldots \times A_{n} \rightarrow \mathbb{R}$. Here, $\gamma \in[0,1)$ is the discount factor.

![](https://cdn.mathpix.com/cropped/8464b355-4844-4fb8-8c24-6664fe84f10e-07.jpg?height=197&width=749&top_left_y=1907&top_left_x=686)
Figure 1: Four Traffic Signal Phases.

In the ATSC setting, Agent $i \in \mathcal{N}$ can acquire its exclusive local observation $o_{i}$ from the global state, including the current intersection phase, the number of
waiting vehicles, and information about its neighbors. $\mathcal{A}$ denotes the joint action space, where agent $i$ selects an action $a_{i} \in A_{i}=0,1,2,3$ corresponding to different phases of traffic signals. The action space consists of four phases, as illustrated in Fig. 1. The reward is defined as the length of the negative queue of the incoming lanes at each intersection to improve traffic efficiency.

$$
r_{i}=-\sum_{l} u_{i, l},
$$

where $u_{i, l}$ denotes the queue length of lane $l$. For the aforementioned problem model $\mathcal{M}$, our objective is to learn an optimal policy $\pi_{\mathcal{M}}^{*}$ with the optimal value and Q function.

### 3.2. Source and Target Domains

In transfer learning, the initial task and its associated dataset are termed the source domain $\mathcal{M}_{s}=\left\{\mathcal{M}_{1}, \ldots, \mathcal{M}_{n}\right\}$, while the task to be learned is termed the target domain $\mathcal{M}_{\text {tar }}$. The source and target domains are similar but not identical. In reinforcement learning, the task domain is typically modeled as a Markov decision process (MDP). Differences between the source and target domains can occur in any part of the MDP [3]. Taking TSC as an example, differences in state space may reflect variations in the network topology and traffic distribution. Different intersection structures may have different phases, leading to differences in the action space. Domain reward definitions can also differ, resulting in variations in the reward function. Due to these factors, identical state-action pairs in both domains may have different state transition probabilities. To simplify the problem and facilitate the application of our method, we define the source and target domains in terms of their respective POMG. Although there exist certain similarities between these domains, notable differences are also present. There are certain similarities and differences between the domains:

- $\mathcal{N}$ : When the network structures of the tasks differ, the number of intersections may vary, leading to differences in the number of agents set up for intelligent control.
- $\mathcal{S}$ : Differences in network structures result in variations in vehicle distributions, leading to differences in the state space of the tasks.
- $\mathcal{O}$ : Due to the differences in the state space, the partially observable information obtained will also vary.

- $\mathcal{A}$ : All tasks use the same action space consisting of four mutually exclusive phase actions: east-west straight, north-south straight, east-west left turn, and north-south left turn.
- $\mathcal{P}$ : Due to the differences in the state space, the state transitions will vary.
- $\mathcal{R}$ : The reward function is derived from the state space, hence it differs between tasks. However, to simplify the problem, the reward function is defined similarly.
- $\gamma$ : To achieve consistent cumulative rewards, the discount factor is designed to be the same.

The similarity and difference criteria are consistent with most road network settings. Variations between tasks arise primarily from differences in state space and transition probabilities. Our approach seeks to capture and encode these differences as transferable knowledge to assist the target domain task in learning the optimal policy $\pi^{*}$.

$$
\pi^{*}=\arg \max _{\pi} \mathbb{E}_{s \sim \rho_{0}^{\text {tar }}, a \sim \pi}\left[Q_{\mathcal{M}_{\text {tar }}}^{\pi}(s, a)\right],
$$

where $\pi=\phi\left(\mathcal{K}_{s} \sim \mathcal{M}_{s}, \mathcal{K}_{\text {tar }} \sim \mathcal{M}_{\text {tar }}\right): \mathcal{S}^{\text {tar }} \rightarrow \mathcal{A}^{\text {tar }}$ denotes the policy for the target domain $\mathcal{M}_{\text {tar }}$ based on external knowledge from the source domain $\mathcal{K}_{s}$ and internal knowledge from the target domain $\mathcal{K}_{\text {tar }}$.

## 4. PreditiveLight

This section first introduces the overall framework of PreditiveLight and then introduces each component of PreditiveLight in detail.

### 4.1. Framework Overview

To address the challenge of using existing knowledge to support new tasks, we propose PLight and PRLight. As shown in Fig. 2, the overall framework consists of two parts: (a) pre-training of Source Domain Agents and Model Structure, and (b) training of Target Domain Agents with Policy Reuse. Agents are first trained on source domain tasks to learn task-specific policies and environmental models, which are then stored in the agent pool. For new tasks, the algorithm selects suitable agents from the pool as guide agents to assist with early exploration.

PLight: Pre-training of Source Domain Agents and Model Structure: The left side of Fig. 2 represents the situation for the source domain task $k$. All agents

![](https://cdn.mathpix.com/cropped/8464b355-4844-4fb8-8c24-6664fe84f10e-10.jpg?height=636&width=1357&top_left_y=432&top_left_x=380)
Figure 2: Overall Architecture of the methods. The methods divided into two stages: source domain training and target domain transfer. On the left side (PLight: pre-training), the agent model's network structure and training process for source domain tasks (illustrated using domain $k$-with identical processes for other domains) are shown, and the trained models are stored in an agent pool. On the right side (PRLight: transfer) displays the transfer and training process in the target domain task. Each block in the agent pool denotes an agent, where $\mathbf{E}$ stands for the Encoder structure, $\mathbf{D}$ for the Decoder structure, and $\mathbf{Q}$ for the Q-network.

employ a unified architecture comprising: an Encoder extracts intersection observations, a Decoder predicting next-step intersection features, and a Q network evaluating phase action values. During the training process of the source domain tasks, agents explore using the $\epsilon$-greedy method, accumulating experience while learning the corresponding policies and environmental models. The trained agents are then stored in the agent pool to assist in learning other tasks.

PRLight: Training of Target Domain Agents and Policy Reuse: The right module in Fig. 2 demonstrates the application of cross-domain knowledge. Our transfer mechanism computes environmental similarity by comparing source agents' predicted feature vectors against target domain observations, enabling optimal guide agent selection. The guide agent outputs an action $a_{g}$ based on its observation, which interacts with the environment to facilitate behavior transfer. The experiences obtained from interaction with the environment are stored in the experience replay buffer. During training, pre-trained source agents remain fixed during target domain adaptation, ensuring stable knowledge preservation while
optimizing transfer efficiency.

### 4.2. PLight: Pre-training of Source Domain Agents and Model Structure

In this section, we provide a detailed introduction to the components of the agent model, which are mainly divided into three modules: the Encoder, Decoder, and Q-network. The network structure is illustrated in Fig. 3. Additionally, we explain the agent's training process in the source domain tasks.

![](https://cdn.mathpix.com/cropped/8464b355-4844-4fb8-8c24-6664fe84f10e-11.jpg?height=579&width=1355&top_left_y=812&top_left_x=382)
Figure 3: PLight Network Architecture with Depicted Inputs and Outputs

Encoder: The encoder processes the raw observation information of the current intersection to assist the agent in making better decisions by eliminating redundant information and extracting meaningful features. The raw observation information $o_{i}$ of the intersection $i$ undergoes processing through a multilayer perceptron (MLP) to obtain the corresponding feature vector $h_{i}$.

$$
h_{i}=\operatorname{Embed}\left(o_{i}\right)=\sigma\left(o_{i} W_{e}+b_{e}\right),
$$

where $W_{e}$ and $b_{e}$ are the network weight matrix and bias vector that need to be learned, and $\sigma$ denotes the ReLU activation function.

Building on this, we use attention mechanisms to integrate neighboring features, providing a more comprehensive and accurate basis for decision-making and prediction.

$$
h_{i}^{\prime}=\operatorname{Attention}\left(h_{i}, h_{B_{i}}\right),
$$

$h_{B_{i}}$ denotes the feature information of the neighbors of agent $i$, which is computed from $o_{B_{i}}$ according to Eq. 1, where $o_{B_{i}}$ denotes the collection of observation information of the neighbors corresponding to agent $i$. Leveraging observations from
neighboring agents can enhance collaborative capabilities, and in real-world scenarios, their states are readily observable. The agent's own feature information $h_{i}$ and the neighbor feature information $h_{B_{i}}$ are encoded using an attention mechanism into a representation $h_{i}^{\prime}$ for subsequent prediction and decision-making.

Decoder: The decoder can be regarded as a forward dynamics model composed of MLPs. It takes as input the features $h_{i}^{\prime}$ outputted by the encoder, as well as the actions $a_{i}$ taken by the agent based on the current observation $o_{i}$, and predicts the observation of the intersection $\hat{o}_{i}^{\prime}$ at the next time step.

$$
\hat{o}_{i}^{\prime}=\operatorname{Decoder}\left(\operatorname{concatenate}\left(h_{i}^{\prime}, a_{i}\right)\right),
$$

Q-network: The action-value function is composed of a dueling network, which calculates the value of all actions based on the features $h_{i}^{\prime}$ extracted by the encoder. The action with the maximum value is selected for decision-making in the next step.

$$
q=\text { DuelingBlock }\left(h_{i}^{\prime}\right),
$$

Model Training: The agent in the source domain task starts learning from scratch using the $\epsilon$-greedy method for exploration, continuously interacting with the environment. Once the experience replay buffer reaches a certain size, training begins. The agent employs an Encoder-Decoder structure to learn the environmental state transition model and utilizes an Encoder-Q-network architecture for TSC. During training, decision learning and knowledge storage are optimized simultaneously by minimizing the temporal difference error of the decision module's value function and the mean square error between the prediction module's output and the original observation. The specific loss functions are as follows:

$$
\begin{gathered}
\mathcal{L}_{D}(\varphi, \omega)=\frac{1}{B N} \sum_{b=1}^{B} \sum_{i=1}^{N}\left\|D\left(o_{i}, o_{B_{i}}, a_{i} ; \varphi, \omega\right)-o_{i}^{\prime}\right\|_{2} \\
\mathcal{L}_{Q}(\varphi, \theta)=\frac{1}{B N} \sum_{b=1}^{B} \sum_{i=1}^{N}\left[y_{i}-Q\left(o_{i}^{\prime}, o_{B_{i}}^{\prime}, a_{i} ; \varphi, \theta\right)\right]^{2} \\
\mathcal{L}(\varphi, \omega, \theta)=\mathcal{L}_{D}(\varphi, \omega)+\mathcal{L}_{Q}(\varphi, \theta)
\end{gathered}
$$

where $\varphi, \omega$, and $\theta$ represent the network parameters of the Encoder, Decoder, and Q-network, respectively, and $\varphi^{-}, \theta^{-}$represent the network parameters of the target networks. $B$ denotes the number of batches of training sampling data. $N$ is the number of agents in the road network. $o_{i}$ denotes the current observation of
agent $i$, while $o_{B_{i}}$ denotes the observations of its neighbors. $a_{i}$ denotes the action taken by the current agent. $o_{i}^{\prime}$ denotes the observation information of the next time step at intersection $i . y_{i}=r_{i}+\gamma \max _{a^{\prime}} Q\left(o_{i}^{\prime}, o_{B_{i}}^{\prime}, a^{\prime} ; \varphi^{-}, \omega^{-}\right)$is the optimization objective of the action value network of the intelligent agent at the intersection $i$. $r_{i}$ is the reward obtained by the intelligent agent at the intersection $i$ at the current moment. $o_{i}^{\prime}, o_{B_{i}}^{\prime}$ and $a^{\prime}$ denote the observations and action at the next time step, and $\gamma$ denotes the discount factor.

```
Algorithm 1 PLight-Source Agent Pretraining
Input: Randomly initialized model \(\mathcal{G}=(\phi, \omega, \theta)\) with Encoder \(\phi\), Decoder \(\omega\),
and Q-network \(\theta\) shared by all intersections, and a target model \(\mathcal{G}^{-}=\mathcal{G}\).
Output: Learned model \(\mathcal{G}=(\phi, \omega, \theta)\).
    Initialize experience replay buffer \(\mathcal{D} \leftarrow \emptyset\).
    for episode \(=1, \ldots, \mathrm{E}\) do
        for \(t=1, \ldots, \mathrm{~T}\) do
            For each intersection \(i\), selects action \(a_{i}\) using \(\epsilon\)-greedy strategy based on
            their local and neighbor observations \(o_{i}, o_{B_{i}}\).
            Execute joint action \(\boldsymbol{a}_{\boldsymbol{t}}=\left(a_{1}, \ldots, a_{n}\right)\) in environment.
            Receive reward \(\boldsymbol{r}_{\boldsymbol{t}}=\left(r_{1}, \ldots, r_{n}\right)\) and next observation \(\boldsymbol{o}_{\boldsymbol{t}}^{\prime}=\left(o_{1}^{\prime}, \ldots, o_{n}^{\prime}\right)\),
            and store transition \(\left(\boldsymbol{o}_{t}, \boldsymbol{a}_{t}, \boldsymbol{r}_{t}, \boldsymbol{o}_{t}^{\prime}\right)\) into \(\mathcal{D}\).
            Sample a batch \(B \subset \mathcal{D}\) transactions and update \(\phi, \omega\), and \(\theta\) by Eq. 2.
            Every \(k\) steps synchronize target model by \(\mathcal{G}^{-} \leftarrow \mathcal{G}\).
        end for
    end for
```


### 4.3. PRLight: Training of Target Domain Agents and Policy Reuse

Our method accelerates target agent learning through the selection of similarityweighted guide agents and policy reuse. The core innovation lies in adaptive cross-domain knowledge transfer through environmental similarity measurement.

Traditional random exploration methods suffer from low sample efficiency in unfamiliar traffic environments. To enhance data quality in the experience replay buffer, we implement guided exploration using pre-trained agents. The target agent for each intersection selects optimal guide agents through periodic evaluation of environmental similarity (see Fig. 4), using knowledge from tasks in the source domain with analogous patterns [7]. The agent pool contains both fixed source agents and evolving target agents, enabling progressive adaptation to new environments.

![](https://cdn.mathpix.com/cropped/8464b355-4844-4fb8-8c24-6664fe84f10e-14.jpg?height=846&width=1362&top_left_y=430&top_left_x=378)
Figure 4: Guide Agent Selection: Single-Step Similarity Computation and Guide Agent Acquisition via Weights

Single-step similarity calculation: When the agent interacts with the environment of the target domain, it can obtain a trajectory of observations and actions, the trajectory recorded as a sequence of $m$ time steps representing one cycle. Taking the period from $t \sim t+m$ as an example, at time $t$, the observation feature vector and the action of intersection $i$ are obtained. During the period of $t \sim t+m$, the agents' actions are determined by the guide agent of the previous cycle combined with a small probability of random actions. The reason for adding randomly selected actions is to increase the diversity of experience samples. The observation-action pairs at time $t$ are entered into the agent pool. The agents in the agent pool store the environment models corresponding to the tasks in the source domain. Each model predicts the observation features at time $t+1$ based on the observation-action pairs at time $t$.

To address discrepancies between the predicted and actual observations, we employed an average encoder (obtained by parameter averaging from source encoders) for normalization. Let the normalized true observation feature vector at time $t+1$ be $\mathbf{z}_{t+1}^{\prime} \in \mathbb{R}^{L}$ and the corresponding predicted feature vector be $\hat{\mathbf{z}}^{\prime}{ }_{t+1} \in \mathbb{R}^{L}$, where $L$ is the dimension of the characteristic. The Euclidean dis-
tance at time $t$ is then defined as:

$$
d_{t}=\left\|\hat{\mathbf{z}}_{t+1}^{\prime}-\mathbf{z}_{t+1}^{\prime}\right\|_{2}=\sqrt{\sum_{l=1}^{L}\left(\hat{z}^{\prime}{ }_{t+1, l}-z_{t+1, l}\right)^{2}} .
$$

This distance $d_{t}$ is used to measure the similarity between the source task and the target task at time $t+1$, where the agent with the smallest distance is more similar to the target task.

Obtain guide agent based on weights: To determine the guide agent, we compute the temporal similarity weight for each agent in the agent pool over the interval $[t, t+m]$. For a given agent $i$ (with $i=1,2, \ldots, K$ representing the agents of the source domain and $i=K+1$ representing the target agent), the weight $D_{i}$ is calculated so that a smaller cumulative distance (indicating greater similarity) corresponds to a higher weight. It is defined as

$$
D_{i}=-\sum_{j=t}^{t+m} \lambda^{t+m-j} d_{j}^{i},
$$

where $d_{j}^{i}=\left\|\hat{\mathbf{z}}_{j+1}^{i}-\mathbf{z}_{j+1}^{i}\right\|_{2}$ denotes the Euclidean distance for agent $i$ at step $j+1$, and $\lambda$ is a discount factor that assigns greater importance to more recent time steps. Each agent calculates its similarity weight over this period, resulting in a list of weights $\left[D_{1}, D_{2}, \ldots, D_{K}, D_{K+1}\right]$ (with $D_{K+1}$ also denoted by $D_{\text {tar }}$ ). We then transform these weights into a probability distribution via the softmax function:

$$
p_{k}=\frac{\exp \left(D_{K}\right)}{\sum_{i=1}^{K+1} \exp \left(D_{i}\right)},
$$

where $p_{k}$ is the probability of selecting agent $k$ as the guide agent. Finally, the guide agent is randomly sampled from the agent pool according to the probability distribution $\left\{p_{1}, p_{2}, \ldots, p_{k}, p_{\text {tar }}\right\}$. Initial exploration $(t=0)$ uses random expert sampling until after $m$ time steps.

Model Training: After selecting the guide agent, it makes decisions based on observations and outputs guide action, which interact with the environment to achieve behavior transfer. The experience data from these interactions are stored in the experience replay buffer. Once the replay buffer reaches a certain capacity, the target agent is trained. During training, the source agents in the agent pool remain unchanged, while only the target agent is updated using the same method

```
Algorithm 2 PRLight-Target Agent Training
Input: Agent pool \(P=\left\{\mathcal{G}_{1}, \mathcal{G}_{2}, \ldots, \mathcal{G}_{k}, \mathcal{G}_{\text {tar }}\right\}\), where \(\mathcal{G}_{i}=\left(\varphi_{i}, \omega_{i}, \theta_{i}\right)\), period
\(m\), Experience replay buffer \(\mathcal{D}\), Episodes \(E\), target network update frequency \(k\),
Batch size \(B\).
Output: Learned model \(\mathcal{G}_{\text {tar }}\).
    Initialize: \(\mathcal{G}_{\text {tar }} \leftarrow\) randomly select an agent from \(P, \mathcal{G}_{\text {tar }}^{-} \leftarrow \mathcal{G}_{\text {tar }}\), Experience
    replay buffer \(\mathcal{D} \leftarrow \emptyset\).
    for episode \(=1, \ldots, \mathrm{E}\) do
        Determine the guide agent \(\mathcal{G}_{g}\) for each intersection \(i\).
        for \(t=1, \ldots, \mathrm{~T}\) do
            Every \(m\) step sample a new guide agent \(\mathcal{G}_{g_{i}} \in P\) for each intersection \(i\)
            by distribution calculated by Eq. 3.
            For each intersection \(i\), selects action \(a_{i}^{(G)}\) according to guide agent \(\mathcal{G}_{g_{i}}\)
            based on their local and neighbor observations \(o_{i}, o_{B_{i}}\).
            Execute joint action \(\boldsymbol{a}_{\boldsymbol{t}}=\left(a_{1}^{(G)}, \ldots, a_{n}^{(G)}\right)\) in environment.
            Receive reward \(\boldsymbol{r}_{\boldsymbol{t}}=\left(r_{1}, \ldots, r_{n}\right)\) and next observation \(\boldsymbol{o}_{\boldsymbol{t}}^{\boldsymbol{\prime}}=\left(o_{1}^{\prime}, \ldots, o_{n}^{\prime}\right)\),
            and store transition \(\left(\boldsymbol{o}_{t}, \boldsymbol{a}_{t}, \boldsymbol{r}_{t}, \boldsymbol{o}_{t}^{\prime}\right)\) into \(\mathcal{D}\).
            Sample a batch \(B \subset \mathcal{D}\) transactions and update \(\mathcal{G}_{\text {tar }}\) by Eq. 2.
            Every \(k\) steps synchronize target model by \(\mathcal{G}_{\text {tar }}^{-} \leftarrow \mathcal{G}_{\text {tar }}\).
        end for
    end for
```

as the source domain pre-training. The agent pool can include agents trained on different road network tasks, enabling knowledge transfer across various road networks. As the target agent continuously adapts to the new environment, its probability of being sampled gradually increases. Algorithm 2 outlines the training process of the target agent.

## 5. Experiments

In this section, we design experiments to answer the following questions:

- RQ1: Can PRLight maintain stable performance when transferred across different time-of-day (TOD) scenarios in local road networks?
- RQ2: Does PRLight exhibit robust performance when generalizing to largescale, unfamiliar road networks?

- RQ3: Does the PLight design choice of sharing a feature extraction module between the policy and environment modules compromise overall policy performance?

### 5.1. Experimental Setup

### 5.1.1. Datasets

![](https://cdn.mathpix.com/cropped/8464b355-4844-4fb8-8c24-6664fe84f10e-17.jpg?height=568&width=1172&top_left_y=781&top_left_x=493)
Figure 5: PCA Analysis of Traffic Flow Data: 3 Datasets from Jinan and 4 Datasets from Hangzhou

Our experiments utilize CityFlow, an open-source traffic simulator for TSC. Given traffic data as input, the simulator simulates vehicle movements based on predefined environmental settings. Our method generates TSC commands, which the simulator executes before updating the environment state and returning the new state information.

We evaluate our approach on three real-world traffic networks: the largescale New York road network and synthetically generated datasets for Jinan and Hangzhou. The New York dataset reflects actual traffic conditions, while the Jinan and Hangzhou datasets simulate different time-of-day (TOD) scenarios, each covering an hour of traffic flow. The Jinan dataset includes three traffic flow scenarios, and the Hangzhou dataset contains four. The road networks comprise $3 \times 4$ and 4×4 intersections, respectively. Traffic flow data is generated by the frequency of entering the road network and the probability of vehicle direction. Detailed settings are provided in Table 2.

To visually distinguish between the datasets within the network, we performed Principal Component Analysis (PCA) on the traffic flow files for visualization.

Table 2: Traffic Flow Dataset Configuration for Jinan and Hangzhou Road Networks. Taking the hz1 dataset as an example, the simulation spans 1 hour, divided into three phases with varying vehicle entry frequencies. In the first 20 minutes, vehicles enter the network approximately every 7 seconds from different entry points, following probabilistic routes (straight, right, or left) until exiting. A total of 6,684 vehicles entered the Hangzhou network during this period.
| (a): Jinan dataset traffic distribution settings |  |  |  |  |  |  |  |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| Flow | straight | right | left |  | frequency |  | vehicles |
| jn1 | 0.3 | 0.3 | 0.4 | 9 | 5 |  | 7831 |
| jn2 | 0.4 | 0.4 | 0.2 | 5.5 | 5.5 |  | 9172 |
| jn3 | 0.5 | 0.3 | 0.2 | 8 | 5 |  | 8186 |
| (b): Hangzhou dataset traffic distribution settings |  |  |  |  |  |  |  |
| Flow | straight | right | left | frequency |  |  | vehicles |
| hz1 | 0.6 | 0.15 | 0.25 | 7 | 10.2 | 9.3 | 6684 |
| hz2 | 0.1 | 0.7 | 0.2 | 10 | 11 | 4 | 8444 |
| hz3 | 0.2 | 0.3 | 0.5 | 4 | 10 | 10 | 8433 |
| hz4 | 0.3 | 0.4 | 0.3 | 8 | 5 | 4 | 11012 |


The feature vectors for vehicles entering the network are made up of two aspects: the distribution of vehicle directions and the time of entry into the network. We encoded the direction one hot (e.g., straight as [1,0,0]), recording the vector $p_{t}$ each time a vehicle moves to the next lane. The feature vector for each turn is multiplied by a corresponding discount factor to differentiate between routes. The vectors after each directional change are summed to obtain the feature vector representing the vehicle's route direction distribution, denoted as:

$$
v_{\text {turn }}=\sum_{i=0}^{n} \sigma^{i} p_{i},
$$

In the above equation, $n$ denotes the total number of turns a vehicle makes on its route, and $p_{i}$ denotes the eigenvector on the $i$-th turn. The direction feature vector, combined with the time of entry into the network, constitutes the travel feature vector $V_{\text {travel }}=\left[v_{\text {turn }}, t_{\text {start }}\right]$. By mapping the feature vectors of the traffic flow to a three-dimensional space, the distribution information of the data can be visualized, as shown in the Fig. 5.

### 5.1.2. Compared Methods

- CoLight [11]: This method utilizes a graph attention network to enhance the connections between the current intersection and its neighboring intersections, enabling coordinated control.
- AttendLight [28]: This method employs an attention mechanism to construct phase features and predict the probability of phase changes.
- MPLight [29]: This method uses FRAP as the base model and incorporates pressure into the design of states and rewards.
- AttentionLight [30]: This method effectively represents and designs queue lengths in the state and uses self-attention to learn phase correlations, achieving TSC.

### 5.1.3. Evaluation Metric

Based on current research, we use average travel time, throughput, and queue length to assess the performance of TSC algorithms. The definitions are as follows:

- Travel $\operatorname{Time}\left(m_{t t}\right)$ : The average travel time of all vehicles.
- Throughput $\left(m_{t h}\right)$ : The total number of vehicles reaching their destinations.
- Queue Length $\left(m_{q}\right)$ : The average queue length at each intersection.

In addition, to evaluate the efficiency of the learning process, we introduce two common metrics in transfer learning, both based on average travel time:

- Accumulated Rewards(ar): The area under the agent's reward curve reflects the algorithm's overall performance throughout the learning process. Our experiment uses the area enclosed by the average travel time curve in the training cycle as the evaluation ar. The magnitude of this metric is on the order of $10^{5}$.
- Performance with Fixed Training Epochs(pe): The algorithm's performance after a specified number of training epochs. We use the average travel time after 3 training epochs as the evaluation metric for $p e$.

Table 3: Execution performance comparison. (Top values are in bold, ↑ indicate that larger values are better and ↓ indicate that smaller values are better)
| Metrics |  | CoLight | MPLight | AttendLight | AttentionLight | PLight | PRLight |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| jn3 | $m_{t t} \downarrow$ | 498.36 | 441.81 | 416.49 | 374.97 | 455.62 | 375.67 |
|  | $m_{\text {th }} \uparrow$ | 7055 | 7087 | 7069 | 7351 | 6894 | 7346 |
|  | $m_{q} \downarrow$ | 57.09 | 46.95 | 40.93 | 28.44 | 46.19 | 25.32 |
|  | ar↓ | 2.17556 | 1.49837 | 1.43734 | 1.29838 | 2.04319 | 1.10052 |
|  | $p e$ ↓ | 1292.97 | 864.59 | 540.25 | 575.54 | 1328.57 | 381.96 |
| hz3 | $m_{t t} \downarrow$ | 625.39 | 576.13 | 570.62 | 497.81 | 646.92 | 473.71 |
|  | $m_{\text {th }} \uparrow$ | 8131 | 8207 | 8157 | 8173 | 8198 | 8238 |
|  | $m_{q} \downarrow$ | 35.24 | 38.02 | 41.56 | 26.29 | 33.99 | 22.17 |
|  | ar↓ | 2.55912 | 2.196235 | 1.93544 | 1.75715 | 3.03232 | 1.40221 |
|  | $p e \downarrow$ | 1735.63 | 1090.91 | 757.53 | 1035.09 | 1728.95 | 487.61 |
| newyork | $m_{t t} \downarrow$ | 1043.84 | 1601.04 | 1491.86 | 1155.00 | 1261.43 | 1054.69 |
|  | $m_{\text {th }} \uparrow$ | 8480 | 2538 | 4729 | 7711 | 6394 | 7818 |
|  | $m_{q} \downarrow$ | 9.12 | 17.79 | 14.61 | 10.69 | 12.36 | 8.19 |
|  | $a r \downarrow$ | 3.73232 | 4.47499 | 4.16902 | 3.50759 | 4.00278 | 3.23941 |
|  | $p e \downarrow$ | 1718.73 | 1454.46 | 1423.26 | 1269.86 | 1707.27 | 1188.67 |


### 5.2. Experiment 1: Within-Network Transfer Experiments

We set up two sets of network transmission experiments. To better design transfer experiments and explore the effectiveness of our method, reflecting the differences in traffic flow datasets. We propose two concepts based on the number of vehicles and traffic flow distribution in the traffic flow dataset.

Traffic Flow Density. The number of vehicles entering an intersection is a critical factor in TSC. We define traffic flow density as the number of vehicles per lane per hour, which represents traffic volume. The higher density of traffic flow indicates more vehicles on a road segment, leading to increased congestion, while the lower density suggests fewer vehicles and smoother traffic conditions. The formula for traffic flow density is:

$$
E_{\rho}=\frac{N v e h}{\text { Nlan }},
$$

where Nveh denotes the total number of vehicles passing through all intersections in one hour, and Nlan denotes the number of lanes.

Traffic Flow Distribution Entropy. The distribution of the probability of steering in road networks varies between datasets, reflecting the complexity of

![](https://cdn.mathpix.com/cropped/8464b355-4844-4fb8-8c24-6664fe84f10e-21.jpg?height=568&width=1176&top_left_y=455&top_left_x=466)
Figure 6: Two groups of transfer experiment settings. In the Jinan network, jn1 and jn2 serve as source domains, with jn3 as the target domain, whose distribution lies outside the source domains. In the Hangzhou network, hz1, hz2, and hz4 are source domains, while hz3 is the target domain, whose distribution remains within the source domains.

traffic conditions. We quantify this through entropy $H$, i.e., an informationtheoretic measure of the uncertainty of the event. Higher entropy implies more potential vehicle routes and complex traffic scenarios. To address entropy ambiguity in conventional probability distributions (e.g., [0.2, 0.3, 0.5] vs. [0.3, 0.2, 0.5]), we propose the Cumulative Normalization Transformation (CNT). This method generates discriminative distributions through cumulative normalization, enabling effective differentiation of entropy characteristics for analyzing vehicle steering probabilities (straight/left/right turns). The formula for the entropy of the traffic flow distribution is:

$$
H=-\sum_{i=1}^{3}\left(\frac{1}{S} \sum_{j=1}^{i} p_{j} \log _{2} \frac{1}{S} \sum_{j=1}^{i} p_{j}\right),
$$

where $S=p_{1}+p_{2}+p_{3}$ is a normalization factor. $p_{1}, p_{2}$, and $p_{3}$ denote the probabilities that vehicles continue straight, turn right, and turn left at intersections in the road network, respectively.

We conducted two experiments to assess the influence of source policies on target policies and to verify the robustness of the transfer algorithm. In these experiments, the density of the traffic flow is plotted on the vertical axis and the distribution entropy on the horizontal axis (see Fig. 6). Fig. 7 illustrates the test
curves obtained from evaluating various comparison methods alongside our proposed approach, using the travel-time metric over 30 episodes on both the jn3 and hz3 datasets. Notably, the general pre-trained PLight model consistently underperformed relative to several mainstream TSC methods. This discrepancy is probably due to the relatively simplistic architecture and design of PLight. In stark contrast, our transfer learning method, PRLight, not only achieved superior performance but also demonstrated markedly faster convergence, requiring only 5 episodes to reach a stable performance level. This shows that PRLight effectively uses knowledge in the source domain to accelerate the learning of target tasks. Furthermore, the test curves in Fig. 7 reveal that PRLight exhibits significantly lower variance, thereby demonstrating its robustness and adaptability in dynamic traffic environments.

![](https://cdn.mathpix.com/cropped/8464b355-4844-4fb8-8c24-6664fe84f10e-22.jpg?height=511&width=1324&top_left_y=1088&top_left_x=396)
Figure 7: Travel time performance comparison of RL methods (CoLight '-', MPLight '-', AttendLight '-', AttentionLight '-', PLight '-' and PRLight '-') in WithinNetwork Transfer Experiments: Testing Curves on jn3 and hz3 Datasets over 30 Episodes

### 5.3. Experiment 2: Cross-Network Transfer Experiments

The New York road network is a large-scale grid with dimensions $27 \times 8$, comprising 196 intersections. To evaluate the generalization performance of our method in an unfamiliar and complex environment, we transferred the policies originally developed for the Jinan and Hangzhou road networks to the New York network. In this cross-network transfer experiment, the policies obtained from the jn3 and hz3 target domains during the within-network experiments were employed as expert policies, thereby demonstrating the reusability of our approach. The corresponding results are presented in Fig. 8.

![](https://cdn.mathpix.com/cropped/8464b355-4844-4fb8-8c24-6664fe84f10e-23.jpg?height=516&width=1339&top_left_y=446&top_left_x=389)
Figure 8: Travel time performance comparison of RL methods (CoLight '-', MPLight '-', AttendLight '-', AttentionLight '-', PLight '-' and PRLight '-') in CrossNetwork Transfer (New York) and Environmental Model Impact PLight(EDQ/EQ) over 30 Episodes

CoLight, enhanced by a graph attention network, excels in large-scale road networks due to its adaptability. In contrast, MPLight and AttendLight fail to converge, likely because they are ill-suited to the complexities of large-scale networks and cannot develop effective policies. PRLight outperforms most methods in Experiment 1 but falls short of CoLight in some metrics in Experiment 2. This may be due to the use of homogeneous agents for transfer learning in Experiment 1. In the New York experiment, agents trained on the Jinan and Hangzhou networks were transferred without adaptation, limiting their exploration and resulting in suboptimal policies. Despite these challenges, PRLight's strengths remain intact. It surpasses most methods in learning speed and efficiency, and agents trained in small-scale synthetic datasets can effectively aid learning in large-scale tasks. Although the New York experiment shows higher variance than Experiment 1, PRLight still demonstrates superior stability and adaptability compared to other approaches.

### 5.4. Experiment 3: Investigating the Impact of Environmental Models on policy Performance

To further assess whether learning an environmental model influences policy performance, we conducted an experiment comparing two network variants. The complete network structure PLight(EDQ) incorporates a Decoder environmental model, while the alternative variant PLight(EQ) operates without the Decoder
component. Both models were trained under identical conditions and evaluated for overall policy performance. As shown in Fig. 8, the experimental results revealed that PLight(EQ) achieved marginally better performance metrics compared to PLight (EDQ), although the difference did not reach statistical significance. No substantial disparities in training speed were observed between the two architectures. This suggests that the inclusion of the Decoder module during training does not substantially impact the learning process of the policy component, as both variants demonstrated comparable learning outcomes.

## 6. Conclusion

To address the challenges of poor generalization, low sampling efficiency, and slow training speed in deep reinforcement learning-based TSC methods for new environments, we applied transfer learning techniques. Our PLight method, which constructs an environmental state transition model while learning agent decisionmaking policies, and the PRLight method, designed for policy reuse, demonstrate strong generalization capabilities and learning efficiency. Experimental results validate the effectiveness of our approach, showing its superiority in stability and exploration cost over popular methods.

In future work, exploring strategies for the implementation of our method in complex road networks, such as those with high density intersections and diverse transport facilities, is a promising research direction. Also, since we have reduced the training scale, further studying how to reduce the inference scale to enhance the method's applicability and efficiency is worth exploring. These two directions will help improve the generalization of our method and its practical value.

## Acknowledgments

This work was supported by the National Natural Science Foundation of China under Grants 62376048 and 62406050, and the Shandong Provincial Natural Science Foundation, China, under Grant ZR2022LZH002.

## References

[1] A. Haydari, Y. Yılmaz, Deep reinforcement learning for intelligent transportation systems: A survey, IEEE Transactions on Intelligent Transportation Systems 23 (2020) 11-32.

[2] J. Yoon, K. Ahn, J. Park, et al., Transferable traffic signal control: Reinforcement learning with graph centric state representation, Transportation Research Part C: Emerging Technologies 130 (2021) 103321.
[3] Z. Zhu, K. Lin, A. K. Jain, J. Zhou, Transfer learning in deep reinforcement learning: A survey, IEEE Transactions on Pattern Analysis and Machine Intelligence (2023).
[4] M. Norouzi, M. Abdoos, A. L. C. Bazzan, Experience classification for transfer learning in traffic signal control, The Journal of Supercomputing 77 (2021) 780-795.
[5] H. Zhang, C. Liu, W. Zhang, et al., Generalight: Improving environment generalization of traffic signal control via meta reinforcement learning, in: Proceedings of the 29th ACM International Conference on Information \& Knowledge Management, 2020, pp. 1783-1792.
[6] X. Zang, H. Yao, G. Zheng, et al., Metalight: Value-based metareinforcement learning for traffic signal control, in: Proceedings of the AAAI Conference on Artificial Intelligence, volume 34, 2020, pp. 1153-1160.
[7] E. van der Pol, H. van Hoof, F. A. Oliehoek, M. Welling, Multi-agent mdp homomorphic networks, arXiv preprint arXiv:2110.04495 (2021).
[8] Y. Oh, J. Shin, E. Yang, S. J. Hwang, Model-augmented q-learning, arXiv preprint arXiv:2102.03866 (2021).
[9] P. Scerri, D. Pynadath, M. Tambe, Adjustable autonomy in real-world multiagent environments, in: Proceedings of the fifth international conference on Autonomous agents, 2001, pp. 300-307.
[10] T. Chu, J. Wang, L. Codecà, et al., Multi-agent deep reinforcement learning for large-scale traffic signal control, IEEE Transactions on Intelligent Transportation Systems 21 (2019) 1086-1095.
[11] H. Wei, N. Xu, H. Zhang, et al., Colight: Learning network-level cooperation for traffic signal control, in: Proceedings of the 28th ACM International Conference on Information and Knowledge Management, 2019, pp. 1913-1922.

[12] M. Wang, L. Wu, M. Li, et al., Meta-learning based spatial-temporal graph attention network for traffic signal control, Knowledge-Based Systems 250 (2022) 109166.
[13] J. Chen, Z. Zhang, J. Feng, et al., Fit: Fairness-aware intelligent traffic signal control with deep reinforcement learning, in: 2021 IEEE 23rd International Conference on High Performance Computing \& Communications; 7th International Conference on Data Science \& Systems; 19th International Conference on Smart City; 7th International Conference on Dependability in Sensor, Cloud \& Big Data Systems \& Application (HPCC/DSS/SmartCity/DependSys), IEEE, 2021, pp. 846-852.
[14] W. Liu, C. Zhang, W. Fang, K. Zhou, Y. Li, F. Zhan, Q. Wang, W. Xue, R. Chen, Vehicle-level fairness-oriented constrained multi-agent reinforcement learning for adaptive traffic signal control, IEEE Transactions on Intelligent Transportation Systems (2025) 1-13. doi:10.1109/TITS.2025. 3544223.
[15] H. Su, Y. D. Zhong, J. Y. J. Chow, et al., Emvlight: A multi-agent reinforcement learning framework for an emergency vehicle decentralized routing and traffic signal control system, Transportation Research Part C: Emerging Technologies 146 (2023) 103955.
[16] W. Du, J. Ye, J. Gu, et al., Safelight: A reinforcement learning method toward collision-free traffic signal control, in: Proceedings of the AAAI Conference on Artificial Intelligence, volume 37, 2023, pp. 14801-14810.
[17] G. Zheng, Y. Xiong, X. Zang, J. Feng, H. Wei, H. Zhang, Y. Li, K. Xu, Z. Li, Learning phase competition for traffic signal control, in: Proceedings of the 28th ACM International Conference on Information and Knowledge Management (CIKM), 2019, pp. 1963-1972.
[18] F. X. Devailly, D. Larocque, L. Charlin, Ig-rl: Inductive graph reinforcement learning for massive-scale traffic signal control, IEEE Transactions on Intelligent Transportation Systems 23 (2021) 7496-7507.
[19] A. Y. Ng, D. Harada, S. Russell, Policy invariance under reward transformations: Theory and application to reward shaping, in: Proceedings of the International Conference on Machine Learning (ICML), volume 99, 1999.

[20] E. Wiewiora, G. W. Cottrell, C. Elkan, Principled methods for advising reinforcement learning agents, in: Proceedings of the 20th International Conference on Machine Learning (ICML-03), 2003.
[21] S. M. Devlin, D. Kudenko, Dynamic potential-based reward shaping, in: Proceedings of the 11th International Conference on Autonomous Agents and Multiagent Systems (AAMAS 2012), IFAAMAS, 2012, pp. 433-440.
[22] A. Harutyunyan, S. Devlin, P. Vrancx, et al., Expressing arbitrary reward functions as potential-based advice, in: Proceedings of the AAAI Conference on Artificial Intelligence, volume 29, 2015.
[23] A. A. Rusu, N. C. Rabinowitz, G. Desjardins, et al., Progressive neural networks, arXiv preprint arXiv:1606.04671 (2016).
[24] F. Fernández, M. Veloso, Probabilistic policy reuse in a reinforcement learning agent, in: Proceedings of the Fifth International Joint Conference on Autonomous Agents and Multiagent Systems, 2006, pp. 720-727.
[25] S. Li, C. Zhang, An optimal online method of selecting source policies for reinforcement learning, in: Proceedings of the AAAI Conference on Artificial Intelligence, volume 32, 2018.
[26] M. Gimelfarb, S. Sanner, C. G. Lee, Contextual policy transfer in reinforcement learning domains via deep mixtures-of-experts, in: Proceedings of Uncertainty in Artificial Intelligence (UAI), PMLR, 2021, pp. 1787-1797.
[27] H. Ge, D. Gao, L. Sun, et al., Multi-agent transfer reinforcement learning with multi-view encoder for adaptive traffic signal control, IEEE Transactions on Intelligent Transportation Systems 23 (2021) 12572-12587.
[28] A. Oroojlooy, M. Nazari, D. Hajinezhad, J. Silva, Attendlight: Universal attention-based reinforcement learning model for traffic signal control, Advances in Neural Information Processing Systems 33 (2020) 4079-4090.
[29] L. Zhang, Q. Wu, J. Shen, et al., Expression might be enough: Representing pressure and demand for reinforcement learning based traffic signal control, in: Proceedings of the International Conference on Machine Learning, PMLR, 2022, pp. 26645-26654.
[30] L. Zhang, S. Xie, J. Deng, Leveraging queue length and attention mechanisms for enhanced traffic signal control optimization, in: Joint European Conference on Machine Learning and Knowledge Discovery in Databases, Springer, 2023, pp. 141-156.


[^0]:    *Corresponding authors
    **E-mail addresses: liyihong@dlmu.edu.cn (Y. Li), chenvy@dlmu.edu.cn (C. Zhang), izfree@dlmu.edu.cn (F. Zhan), wantyluu@dlmu.edu.cn (W. Liu), zhoukl@dlmu.edu.cn (K. Zhou), zhenglongji@dlmu.edu.cn (L. Zheng).

