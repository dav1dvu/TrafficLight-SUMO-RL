# LATS: Large Language Model Assisted Teacher-Student Framework for Multi-Agent Reinforcement Learning in Traffic Signal Control 

Yifeng Zhang, Peizhuo Li, Tingguang Zhou, Mingfeng Fan, Guillaume Sartoretti


#### Abstract

Adaptive Traffic Signal Control (ATSC) aims to optimize traffic flow and minimize delays by adjusting traffic lights in real time. Recent advances in Multi-agent Reinforcement Learning (MARL) have shown promise for ATSC, yet existing approaches still suffer from limited representational capacity, often leading to suboptimal performance and poor generalization in complex and dynamic traffic environments. On the other hand, Large Language Models (LLMs) excel at semantic representation, reasoning, and analysis, yet their propensity for hallucination and slow inference speeds often hinder their direct application to decision-making tasks. To address these challenges, we propose a novel learning paradigm named LATS that integrates LLMs and MARL, leveraging the former's strong prior knowledge and inductive abilities to enhance the latter's decision-making process. Specifically, we introduce a plug-and-play teacherstudent learning module, where a trained embedding LLM serves as a teacher to generate rich semantic features that capture each intersection's topology structures and traffic dynamics. A much simpler (student) neural network then learns to emulate these features through knowledge distillation in the latent space, enabling the final model to operate independently from the LLM for downstream use in the RL decision-making process. This integration significantly enhances the overall model's representational capacity across diverse traffic scenarios, thus leading to more efficient and generalizable control strategies. Extensive experiments across diverse traffic datasets empirically demonstrate that our method enhances the representation learning capability of RL models, thereby leading to improved overall performance and generalization over both traditional RL and LLM-only approaches. These results demonstrate our framework's effectiveness across a wide range of complex ATSC tasks, opening up a new avenue for the integration of RL and LLMs in practical traffic signal control applications.


Index Terms-Adaptive Traffic Signal Control, Multi-Agent Reinforcement Learning, Representation Learning, Large Language Models

## I. Introduction

As the number of vehicles in cities continues to grow, Traffic Signal Control (TSC) systems play an increasingly important role in maintaining an orderly traffic flow, ensuring safety, and improving efficiency and accessibility in ever-expanding urban environments. Efficient TSC systems offer a cost-effective solution that minimizes the need for extensive modifications to

[^0]![](https://cdn.mathpix.com/cropped/c5b25ca7-74f1-4e0e-b8e1-2017cf4890e2-01.jpg?height=550&width=868&top_left_y=690&top_left_x=1087)
Fig. 1. The pipeline of our proposed LLM-assisted TSC framework, where we employ LLMs to generate rich semantic features based on customized traffic prompts to enhance the downstream MARL decision-making process.

existing infrastructure while reducing commuting times, easing congestion, lowering vehicle emissions, and significantly enhancing urban living conditions [1], [2]. However, commonly used fixed-time and rule-based signal control systems often fail to adapt to complex and dynamic traffic conditions. To address this, various Adaptive Traffic Signal Control (ATSC) systems like SCOOT [3] and SCATS [4] have been developed to optimize traffic flow and reduce congestion by adjusting signals in real time based on current traffic demands.

Recent advances in Multi-Agent Reinforcement Learning (MARL) approaches have shown substantial progress in developing adaptive signal control strategies. Existing prior RLbased work primarily focuses on three key areas: (1) Enhancing RL agent design, i.e., the definitions of state, action, and reward spaces for TSC tasks [5], [6], [7], [8], [9]. (2) Facilitating efficient collaboration and cooperation among agents [10], [11], [12], [13]. (3) Improving generalization across different scenarios [14], [15], [16], [17], [18]. These methods often rely on parameter-sharing mechanisms to improve learning efficiency and stabilize multi-agent training. However, the limited representational capacity of small, parameter-sharing RL models becomes more pronounced in network-wide ATSC, where diverse intersection topologies and dynamic traffic demands make it challenging to learn robust and effective control strategies, often resulting in suboptimal performance.

On the other hand, Large Language Models (LLMs) have shown promising results in various downstream tasks such
as traffic prediction [19], [20], robotics [21], [22], and autonomous driving [23], [24] due to their advanced abilities in inductive reasoning and understanding contextual information. However, LLMs are prone to "hallucination," where the model generates plausible but factually incorrect information. To make matters worse, as the length of input prompts increases, the inference time and computational demands of LLMs also increase. These factors make it difficult to directly apply LLMs in real-world TSC systems to ensure robust and responsive control over complex, dynamic traffic flows. Nevertheless, LLMs provide strong semantic and contextual understanding that can substantially enhance the representational capacity of RL models in diverse and complex traffic scenarios.

To address these challenges, we introduce LATS, a novel Large Language Model Assisted Teacher-Student learning framework for multi-agent traffic signal control (MATSC). As illustrated in Fig. 1, we leverage the exceptional prior knowledge and contextual understanding abilities of LLMs to process unstructured traffic semantic data, integrating their outputs to enhance the model's representational ability across diverse traffic scenarios. Specifically, we introduce a plugand-play teacher-student learning module, where a trained embedding LLM serves as a knowledgeable teacher during training, generating rich semantic features from traffic prompts that capture each intersection's topology and traffic dynamics. Embedding LLMs are less prone to hallucinations because they focus on accurate semantic representation rather than generating creative open-ended text. The student model learns to emulate these semantic features through knowledge distillation in the latent space. This is achieved by applying two variational autoencoders (VAEs), which encode the semantic features from the teacher LLM and the state vectors from the student model into a shared latent space, aligning their latent distributions by minimizing the Kullback-Leibler (KL) divergence. We then integrate the student's latent features into an RL-based general TSC framework to enhance its phase representations for the downstream RL decision-making process. By doing so, we transfer the semantic representations from the LLM to the student during training, enhancing the RL model's representational capacity for more effective policy learning. Thus, the agent can operate independently without the LLM during execution, mitigating hallucination risks and avoiding the computational overhead of online LLM calls.

We conduct comprehensive simulation experiments using open-source traffic datasets, which include a homogeneous Grid network with 25 identical intersections and a realistic heterogeneous Monaco network with 28 distinct intersections. Our results empirically show that LATS outperforms other baseline methods, including traditional, pure LLM-based, and pure RL-based methods, across various traffic optimization metrics. Additionally, we show that our method exhibits superior zero-shot transferability to diverse spatio-temporal traffic demands compared to other RL-based methods, as well as greater robustness and reduced inference time compared to pure LLM-based methods. These results underscore the effectiveness of LATS, where semantic features distilled from LLMs significantly enhance the model's representation capability, thus leading to more generalizable and efficient signal control strategies. Finally, we show that integrating our LLMassisted teacher-student learning framework into other pure RL-based approaches further enhances their performance by leveraging the richer semantic representations.

In summary, our main contributions are summarized as:

- We propose LATS, a novel LLM-assisted MARL framework for network-wide ATSC that leverages an LLM to generate semantic representations of intersection topology and traffic dynamics, which are integrated into the RL training process, thereby improving the model's representational capacity and enabling more effective and generalizable control strategies. To the best of our knowledge, this is the first work to leverage the semantic representation capability of LLMs for RL-based ATSC.
- We introduce a plug-and-play teacher-student distillation module, where a teacher LLM encodes prompts into semantic embeddings during training, and a much simpler student network learns to emulate them in the latent space. This process distills the semantic representations generated by the LLM into the RL model, enabling it to better capture the structural and dynamic characteristics of traffic environments for downstream ATSC tasks, while supporting LLM-free inference during deployment.
- We conduct extensive experiments on open-source traffic datasets, including both homogeneous and heterogeneous networks, demonstrating the effectiveness and transferability of our LATS compared with various baselines, and showing its ability to enhance the performance of existing RL-based TSC methods when integrated with them.

## II. Related Works

## A. RL-based ATSC

Recent advances in MARL demonstrate significant potential in ATSC tasks, which can be categorized into three areas: RL agent design, collaboration and cooperation, and general policy learning. First, RL Agent Design focuses on developing effective state and reward definitions to enhance the RL agents' ability to learn and adapt to dynamic traffic conditions. For instance, max-pressure (MP) [7], advanced traffic state (ATS) [5], cell transmission state (CTS) [6], and queue dynamic state encoding (QDSE) [25] are proposed to represent local traffic conditions better. Additionally, metrics such as queue length [8], [10], pressure [7], regularized delay [6], and IFDG [26] are proposed as effective surrogate dense optimization objectives. Second, Collaboration and Cooperation focuses on designing advanced MARL strategies that enable agents to optimize traffic flow and reduce congestion jointly. Some works rely on advanced communication or feature aggregation mechanisms, such as graph neural networks [11], [27], [28], [29] and attention networks [30], [31], [25], to facilitate collaboration among agents. Others utilize centralized training with decentralized execution (CTDE) frameworks [32], [12], [13], [33] to achieve effective cooperation by addressing credit assignment problems in optimizing joint objectives. Finally, General Policy Learning aims to develop control strategies that can be applied to different traffic
networks and demands, thereby improving their generalization and transferability to new scenarios. This line of work can be divided into two directions. The first direction [6], [14], [16], [18], [34], [35], [36] develops general ATSC frameworks by unifying intersection topologies, allowing parameter-sharing models to extract features and learn policies across both homogeneous and heterogeneous networks. The second direction [15], [17], [18], [37], [38], [39], [40] focuses on meta-learning and cross-scenario methods that enhance the scalability and transferability of RL approaches to unseen traffic environments. Overall, most RL-based ATSC methods adopt parameter sharing to improve scalability and training efficiency in large-scale traffic networks. However, their limited model capacity and single-modal inputs still constrain representation learning and generalization, making it difficult to learn effective and robust control strategies under complex and dynamic traffic conditions. To address these challenges, we propose the LATS framework, which introduces LLM-assisted semantic representation learning to enhance the model's representational capacity and improve control performance in complex and dynamic traffic scenarios.

## B. LLM-based ATSC

LLMs have recently shown remarkable potential in diverse control tasks due to their zero-shot reasoning and generalization capabilities [21], [22], [23], [41], [42], [43], [44]. Building on this, recent studies have explored the use of LLMs as teachers to guide RL or decision-making processes. For instance, Zhou et al. [45] proposed LLM4Teach, where an LLM guides a student agent within RL environments. Through knowledge distillation, the student eventually outperforms the teacher on benchmarks such as MiniGrid and Habitat. Xu et al. [46] introduced TeLL-Drive, where an LLM teacher with chain-of-thought reasoning assists the training of autonomous driving policies, leading to more efficient and robust learning. Baumann et al. [47] presented a hybrid approach that integrates an LLM with a model predictive controller (MPC), in which the LLM provides high-level reasoning and the MPC ensures safety through reliable low-level execution. Beyond single-agent settings, several studies have applied LLMs to cooperative driving in Connected and Autonomous Vehicles (CAVs) [48], [49], [50]. For example, Liu et al. [48] proposed LDPD, where an LLM teacher provides demonstrations to guide MARL agents through policy distillation. Together, these studies highlight the feasibility of LLMs serving as teachers in practical learning or control processes. Yet, their potential in learning and leveraging rich semantic representations for downstream decision-making remains underexplored.

In parallel, knowledge distillation (KD) for LLMs has emerged as a rapidly growing research direction [51], [52], [53], [54]. Xu et al. [51] conducted a comprehensive survey of KD techniques for LLMs, organizing them into three main pillars: algorithm (the design of distillation methods), skill (the transfer of task-specific abilities), and verticalization (adaptation to specific domains or applications). These methods demonstrate that LLMs can effectively serve as teachers. The distilled student models retain essential capabilities while remaining lightweight and efficient, which makes LLM-based distillation a practical solution for real-world deployment.

Following these advances, researchers have also started to investigate the application of LLMs in ATSC. LLMLight [55] employed LLMs as decision-making agents for ATSC by converting real-time traffic conditions into traffic prompts and leveraging their reasoning abilities to generate control strategies. LA-Light [56] presented a hybrid TSC framework that enhances LLMs' decision-making ability with a suite of perception and decision-making tools, enabling them to interpret and respond to complex traffic scenarios with rare and unexpected events. To mitigate the simulation-to-real gap, [57] utilized LLMs to profile and reason about system dynamics, which enables RL agents to learn realistic policies by understanding traffic dynamics through prompt-based action transformation. Tang et al. [58] further investigated the application of LLMs in arterial TSC, showing great improvements in complex urban environments. Despite these efforts to employ LLMs for ATSC tasks, most validations are conducted in simple, homogeneous traffic networks, and their decisionmaking processes still face significant challenges due to the inherent hallucinations and the substantial computational costs.

## III. Preliminaries

In this section, we first define the key terminologies for the MATSC problem, then present its formulation as a MARL problem, and finally describe the design of the RL agent, including the state, action, and reward definitions.

## A. Traffic Terminology

Definition 1 (Road and Lane): A traffic road is a designated pathway for vehicles, typically consisting of multiple lanes. A lane is a subdivision of a road that directs and organizes traffic, allowing vehicles to travel in an orderly manner.

Definition 2 (Traffic Movement): A specific path that vehicles follow to navigate through an intersection, moving from an incoming lane (entry point) to a connected outgoing lane (exit point). The traffic movement $m_{i j} \in \mathcal{M}$ between incoming lane $i$ and outgoing lane $j$ is defined as $m_{i j}$.

Definition 3 (Traffic Signal Phase): Each phase controls the activation status of traffic movements, with each traffic movement defined as activated $\left(m_{i j}=1\right)$ to permit passage, or deactivated $\left(m_{i j}=0\right)$ to prohibit passage. Let $\mathcal{M}$ represent the complete set of movements at the intersection, and $\mathcal{M}_{p} \in \mathcal{M}$ the subset of non-conflicting activated movements for phase $p$. Then, the phase $p$ can be formally defined as: $p=\{m=$ $\left.1 \mid m \in \mathcal{M}_{p}\right\} \cup\left\{m=0 \mid m \in \mathcal{M} \backslash \mathcal{M}_{p}\right\}$.

Definition 4 (Traffic Agent and Network): A traffic agent manages the traffic phases or timings according to real-time traffic conditions at the intersection. Additionally, a traffic network is a multi-agent system that links various traffic agents via interconnected roads. Homogeneous traffic networks consist of intersections/agents with identical topology structures, while heterogeneous traffic networks feature intersections/agents with diverse topology structures.

In Fig. 2(a), we show a typical 4-arm intersection with four incoming roads and four outgoing roads, such as road

![](https://cdn.mathpix.com/cropped/c5b25ca7-74f1-4e0e-b8e1-2017cf4890e2-04.jpg?height=668&width=877&top_left_y=193&top_left_x=168)
Fig. 2. (a) An illustration of an intersection, which consists of roads, lanes, and traffic movements. (b) Eight non-conflicting traffic signal phases at the intersection. (c) Depiction of the traffic signal control process based on phase selections. (d) Illustration of the state of a traffic movement for RL agents.

$l$ and road $k$. Each road has three lanes, leading to twelve incoming lanes (e.g., lane $l_{0}$, lane $l_{1}$, and lane $l_{2}$ ) and twelve outgoing lanes (e.g., lane $k_{0}$, lane $k_{1}$, and lane $k_{2}$ ). Since each incoming lane can connect to multiple outgoing lanes, there are a total of thirty-six traffic movements within the intersection. We define eight different traffic phases for this intersection by grouping non-conflicting movements, as illustrated in Fig. 2(b). Following the settings of previous work [10], [11], [12], we define the ATSC problem as selecting the next phase to be activated for a predetermined duration, as shown in Fig. 2(c). We set the phase duration between two phase selections to 10 seconds. Changing the phase triggers a 3-second yellow phase, followed by 7 seconds of the selected new phase. Furthermore, Fig. 2(d) illustrates the state of a traffic movement connecting incoming lane $l_{1}$ and outgoing lane $k_{1}$. This state includes the movement's activation status and the number of moving and stopped vehicles measured by 50-meter lane-area detectors in both lanes, which are used to calculate the state vector of the intersection.

## B. Problem Formulation

We formulate the MATSC problem as a MARL problem, where each signalized intersection is considered as a learning agent. This problem is modeled as a Decentralized Partially Observable Markov Decision Process (Dec-POMDP) [59], represented by a tuple $G=<\mathcal{N}, \mathcal{S}, \mathcal{A}, \mathcal{R}, \mathcal{T}, \mathcal{O}, \mathcal{Z}, \rho_{0}, \gamma>$. Here, $\mathcal{N}=\{1, \cdots, n\}$ is the set of traffic agents. $\mathcal{S}$ is the global state space and $\mathcal{A}=\bigcup_{i=1}^{n} \mathcal{A}_{i}$ is the joint action space. At each decision time step $t$, each agent $i$ selects an action $a_{i, t} \in \mathcal{A}_{i}$, contributing to a joint action $\mathbf{a}_{t}=\left\{a_{i, t}\right\}_{i=1}^{k_{t}} \in \mathcal{A}$, which causes an environmental state transition according to $\mathcal{P}\left(s_{t+1} \mid s_{t}, \mathbf{a}_{t}\right): \mathcal{S} \times \mathcal{A} \times \mathcal{S} \rightarrow[0,1]$. Each agent then receives a reward from its reward function $r_{i, t}=\mathcal{R}_{i}\left(s_{t}, \mathbf{a}_{t}\right): \mathcal{S} \times \mathcal{A} \rightarrow \mathbb{R}$. The initial state distribution is given by $\rho_{0}$ and $\gamma$ is the discount factor. In a partially observable setting, agents cannot directly access the full state of the environment $s \in \mathcal{S}$. Instead, each agent draws an individual observation $o_{i, t}$ based on the observation function $o_{i, t}=\mathcal{Z}_{i}\left(s_{t}, a_{t}\right): \mathcal{S} \times \mathcal{A} \rightarrow \mathcal{O}$. We also define the episodic trajectory $\tau$ as $\tau=\left\{\left(s_{t}, \mathbf{a}_{t}, r_{1, t}, \ldots, r_{n, t}\right)\right\}_{t=0}^{T}$, where $T$ represents the maximum environment step. Given policy $\pi_{i}$ parameterized by $\theta_{i}$, the objective is to find the optimal policy $\pi^{*}$ that maximizes the discounted sum of rewards for all agents: $J\left(\theta_{i}\right)=\mathbb{E}_{\tau}\left[R_{i}(\tau)\right]$, where $R_{i}(\tau)=\sum_{t=0}^{T} \gamma^{t} r_{i, t}$.

## C. RL Agent Design

We consider a general RL framework that is applicable to both homogeneous and heterogeneous networks; thus we define the local state, action, and reward space as follows:

1) Local state/Observation: We define the state vector for a single traffic movement $m_{\left(l_{\text {in }}, l_{\text {out }}\right)}$ at an intersection as a combination of five lane features vectors at time step $t$ as:

$$
S_{m}(t) \in \mathbb{R}^{5}=\left[P_{m}(t), Q_{\text {in }}(t), Q_{\text {out }}(t), N_{\text {in }}(t), N_{\text {out }}(t)\right],
$$

where $P_{m}(t) \in\{0,1\}$ represents the activation status of the current movement $m$ (1 if the movement is active, 0 otherwise), $Q_{\text {in }}(t)$ and $Q_{\text {out }}(t)$ are the count of stopped vehicles on the incoming and outgoing lanes of $m$, respectively, and $N_{\text {in }}(t)$ and $N_{\text {out }}(t)$ refer to the number of moving vehicles on these lanes. To ensure consistency across intersections, all four vehicle-related features are represented as scalars normalized to the range [0, 1], measured by 50-meter lane-area detectors installed near the intersection. Thus, the time-variant local state vector for a single phase $p$ at the intersection is expressed as:

$$
S_{p, t}=S_{p}(t) \in \mathbb{R}^{\left|\mathcal{M}_{p}\right| \times 5}=\left[S_{m}(t) \mid m \in \mathcal{M}_{p}\right] .
$$

The state vector for a single intersection is written as:

$$
S_{t}=S(t) \in \mathbb{R}^{|\mathcal{M}| \times 5}=\left[S_{m}(t) \mid m \in \mathcal{M}\right],
$$

which includes the states of all available traffic movements. Additionally, we define the time-invariant phase state vector used to indicate the activation status of traffic movements for a given traffic phase $p$ at the intersection as:

$$
G_{p} \in \mathbb{R}^{|\mathcal{M}|}=\left[1 \text { if } m \in \mathcal{M}_{p} \text { else } 0 \mid m \in \mathcal{M}\right],
$$

Given the total phase set $\mathcal{P}$ of an intersection, we construct the comprehensive phase state vector $G$ as:

$$
G \in \mathbb{R}^{|\mathcal{P}| \times|\mathcal{M}|}=\left[G_{p} \mid p \in \mathcal{P}\right] .
$$

Additionally, we formulate the time-invariant intersection topology vector for an intersection in the following manner:

$$
I=\left[T_{\mathrm{type}}, L^{\mathrm{in}}, V_{\max }^{\mathrm{in}}, N_{\mathrm{l}}^{\mathrm{in}}, N_{\mathrm{m}}^{\mathrm{in}}, L^{\mathrm{out}}, V_{\max }^{\text {out }}, N_{\mathrm{l}}^{\text {out }}\right],
$$

where $T_{\text {type }}$, encoded as a one-hot vector, specifies the phase setting type of the intersection (e.g., 3-phase, 4-phase, or 5phase). $L^{\mathrm{in}}, V_{\text {max }}^{i n}, N_{\mathrm{l}}^{i n}$, and $N_{\mathrm{m}}^{i n}$ represent the average lane length, maximum speed, number of lanes, and total traffic movements on incoming roads, respectively. Similar metrics for outgoing roads include $L_{\text {out }}, V_{\text {max }}^{\text {out }}$, and $N_{1}^{\text {out }}$.

![](https://cdn.mathpix.com/cropped/c5b25ca7-74f1-4e0e-b8e1-2017cf4890e2-05.jpg?height=846&width=1785&top_left_y=193&top_left_x=172)
Fig. 3. Architecture of the proposed LLM-assisted teacher-student learning framework (LATS) for general TSC. The teacher uses a pre-trained embedding LLM to generate semantic embedding vectors from customized traffic prompts (top left) for each phase. The student model emulates these vectors through knowledge distillation in the latent space. These latent vectors are integrated into the downstream RL decision-making process to enhance the phase representations.

2) Action: Consistent with prior works [5], [7], [10], [11], [12], [18], we define the action space for each agent as a finite set of collision-free traffic phases, also denoted as $\mathcal{P}$. Thus, agents synchronously select and implement a traffic phase from this set for a predetermined duration.
3) Reward: The reward for each agent is defined as the negative sum of stopped vehicle counts, measured by lanearea detectors with a 50-meter detection range on the incoming lanes near the intersection. Given the set of incoming lanes at the intersection $\mathcal{L}_{i n}$, the reward is calculated as: $R(t)=-\sum_{l_{i n} \in \mathcal{L}_{i n}} Q_{l_{i n}}(t)$, where $Q_{l_{i n}}(t)$ is the stopped vehicle count measured on each incoming lane $l_{i n}$.

## IV. LLM-assisted Teacher-Student TSC

In this section, we introduce the proposed LATS framework, illustrated in Fig. 3, which consists of an RL-based TSC module and an LLM-assisted teacher-student module. The teacher network, which incorporates a pre-trained LLM, is used only during training to generate semantic representations for distillation, while a lightweight student network learns to emulate these representations and integrates them into the RL-based TSC module. Unlike conventional knowledge distillation for policy imitation or guidance, our method distills semantic representations from the LLM to strengthen the RL model's feature representations. During execution, LATS relies solely on the RL-based TSC and the student network, without the need for the LLM. The overall objective combines RL loss, VAE losses, and latent alignment loss, enabling joint optimization of both modules. Notably, the teacher-student module is designed as a plug-and-play component, making it compatible with various ATSC methods to enhance control performance and generalization across complex traffic environments.

## A. RL-based TSC

In this section, we present our RL-based general TSC framework for MATSC, aiming to learn a parameter-sharing policy for intersections with diverse topologies, as shown at the bottom of Fig. 3. Here, we adopt the general TSC framework proposed in HeteroLight [35] due to its simplicity and efficiency. However, our approach is not limited to this RL paradigm; it is flexible enough to be applied to other general TSC methods, such as FRAP [14] and AttendLight [16]. To obtain the signal control policy, we first transform the state vector $S_{t}$ for each agent (i.e., each intersection) at decision time step $t$ into a high-dimensional embedding vector through a Multi-layer Perceptron (MLP), which comprises two linear layers. The resulting state embedding vector is represented as:

$$
h_{s} \in \mathbb{R}^{d}=\mathbf{M L P}_{s}^{(2)}\left(S_{t}\right),
$$

where $d$ denotes the embedding dimension. The embedding vector is subsequently fed into a recurrent neural network, specifically a Gated Recurrent Unit (GRU) [60], which selectively incorporates historical traffic state information while ignoring the irrelevant ones. The aggregated state embedding vector $h_{s}$ is derived as follows:

$$
\hat{h}_{s} \in \mathbb{R}^{d}=\mathbf{G R U}\left(h_{s}, h_{(s, t-1)}^{G R U}\right),
$$

where $h_{t-1}^{G R U}$ denotes the hidden vector produced by the GRU at the previous decision time step $t-1$. Similarly, we transform the comprehensive phase state vector $G$ for the intersection into a high-dimensional embedding vector using an additional MLP composed of two linear layers. The resulting phase embedding vector $h_{p}$ is then calculated as:

$$
h_{p} \in \mathbb{R}^{|\mathcal{P}| \times d}=\mathbf{M L} \mathbf{P}_{p}^{(2)}(G) .
$$

![](https://cdn.mathpix.com/cropped/c5b25ca7-74f1-4e0e-b8e1-2017cf4890e2-06.jpg?height=799&width=1785&top_left_y=196&top_left_x=170)
Fig. 4. A snapshot of a four-road intersection from the Grid 5×5 network during the simulation for generating semantic features in LATS (left). The traffic prompt for phase $p 0$ at the intersection, which contains the descriptions of static intersection topology and dynamic traffic conditions (right). The black text represents the unified prompt template, while the orange text indicates the filled-in intersection topology and traffic dynamics information.

We further employ a multi-head cross-attention mechanism adopted from Transformer architecture [61] to generate phaseconditioned state embedding vectors. Specifically, for each head $h$ (in total 4 heads), the query vector $Q_{h}$ is derived from the phase embedding vector $h_{p}$, the key vector $K_{h}$ and the value vector $V_{h}$ are generated from the aggregated state embedding vector $\hat{h}_{s}$ produced by the GRU. The query, key, and value vectors are calculated as: Query : $Q_{h} \in$ $\mathbb{R}^{|\mathcal{P}| \times d}=h_{p} W_{h}^{Q}$, Key : $K_{h} \in \mathbb{R}^{1 \times d}=\hat{h}_{s} W_{h}^{K}$, and Value : $V_{h} \in \mathbb{R}^{1 \times d}=\hat{h}_{s} W_{h}^{V}$. Here, $W_{h}^{Q}, W_{h}^{K}$, and $W_{h}^{V}$ are the learnable parameters of the attention mechanism of head $h$. The attention vector for each head is computed as:

$$
\operatorname{Att}_{h}\left(Q_{h}, K_{h}, V_{h}\right)=\operatorname{softmax}\left(\frac{Q_{h}\left(K_{h}\right)^{T}}{\sqrt{d}}\right) V_{h} .
$$

The advanced state embedding vector $h_{s p}$ is obtained by concatenating the attention vectors from all heads and passing them through a linear layer with parameters $W^{O}: h_{s p} \in$ $\mathbb{R}^{|\mathcal{P}| \times d}=$ Concat $\left(\mathrm{Att}_{1}, \mathrm{Att}_{2}, \mathrm{Att}_{3}, \mathrm{Att}_{4}\right) W^{O}$.

## B. LLM-assisted Teacher-Student Module

The complexity of dynamic traffic demands and diverse intersection topologies poses significant challenges in learning efficient general control strategies due to limited model representation capability. Embedding LLMs, with their exceptional understanding and generalization abilities, can provide highquality semantic representations at intersections. By using textual descriptions of both static topology information and dynamic traffic conditions, embedding LLMs provides unique semantic insights and enhances phase representations for RL decision-making. This integration of multi-modal features greatly improves the model's representation capability, leading to more efficient and generalizable shared strategies. Additionally, we propose a plug-and-play teacher-student module, as illustrated in Fig. 3, which transfers the LLM's semantic representation capability to a simpler student network through latent space alignment. We also demonstrate its flexibility by integrating it with other general TSC methods, such as AttendLight [16], to enhance their control performance, as discussed in the ablation study (refer to Section V-E).

In this teacher-student module, we combine the time-variant state vector $S_{t}$, time-invariant phase vector $G_{p}$, and timeinvariant topology vector $I$ to form a vector for each phase $p$ at the intersection: $x_{p}(t)=\left[S_{t}, G_{p}, I\right]$. This vector is then used to automatically produce a customized traffic prompt by filling in a pre-defined template. The prompt design follows two key guidelines, completeness and conciseness, which ensure that each prompt provides sufficient topological and traffic information while remaining concise and focused to preserve the distinctiveness of the generated embeddings.

As shown on the left side of Fig. 3 the template shared across all intersections consists of two parts. The first part depicts the intersection's topology, including the type of intersection, the count of available phases, and the details of all roads and lanes. The second part describes the states of the involved traffic movements given the signal phase $p$, which includes the movement activation status and the counts of moving and stopped vehicles on the incoming and connected outgoing lanes. To better capture traffic dynamics, we include traffic states from the previous four steps to create a temporal state prompt, since this choice offers a practical balance between capturing meaningful temporal context and avoiding redundant information, as further supported by the ablation study in the supplementary materials This prompt describes both the static and dynamic semantic characteristics of the intersection
to provide rich contextual information. An illustration of the prompt for phase $p 0$ of the four-road intersection in the Grid 5×5 network is detailed in Fig. 4. For each phase at the intersection, we use a unified template (shown in black text) to generate the corresponding phase prompt, which shares the same intersection topology description but includes a unique traffic dynamics description for the involved traffic movements (shown in orange text). Additionally, we present the prompts for a more realistic three-road intersection with two phases and a four-road intersection with four phases in the heterogeneous Monaco network in the supplementary materials

Such prompts can be further enriched by adding more contextual information, such as weather, time of day, special events, and historical traffic patterns, to generate richer semantic representations via LLMs. We then input the resulting text prompt to a pre-trained embedding LLM*, specifically jina-embeddings-v2-small-en ${ }^{1}$ [62]. This open-source longcontext embedding model, containing approximately 33 million parameters, is built on a modified BERT architecture with ALiBi attention and trained through large-scale pretraining and multi-stage fine-tuning on diverse text corpora to capture general-purpose semantic representations. It generates a semantic embedding vector $e_{p} \in \mathbb{R}^{d^{\prime}}$, represented as:

$$
e_{p}=\mathbf{L L M}^{*}\left(\operatorname{Prompt}\left(x_{p}(t)\right)\right) .
$$

Following the same sequence in constructing the phase state vector $G$, we obtain the semantic embedding vectors for all available phases at the intersection as: $e \in \mathbb{R}^{|\mathcal{P}| \times d^{\prime}}=\left[e_{p} \mid\right.$ $p \in \mathcal{P}]$, where $d^{\prime}=512$ is the embedding dimension of LLM ${ }^{*}$. The embedding LLM, serving as the teacher model, guides the student model by providing rich semantic features, which the student model learns to emulate through knowledge distillation at the latent space, ensuring more effective feature alignment and learning efficiency. To this end, we apply variational inference techniques, specifically two Variational AutoEncoders (VAEs) [63], to obtain a 32-dimensional latent variable $z_{p}$ of phase $p$, which is derived from a parameterized distribution with a mean vector $z_{p}(\mu)$ and variance vector $z_{p}(\sigma)$, for both teacher model and student model. The detailed architecture of the VAE is illustrated in Fig. 3, consisting of the following components with the step $t$ omitted for simplicity,

$$
\begin{array}{ll}
\text { Encoder : } & q\left(z_{p}^{s} \mid x_{p} ; \psi_{e}\right), q\left(z_{p}^{c} \mid e_{p} ; \omega_{e}\right), \\
\text { Decoder : } & p\left(\hat{x}_{p} \mid z_{p}^{s} ; \psi_{d}\right), p\left(\hat{e}_{p} \mid z_{p}^{c} ; \omega_{d}\right) .
\end{array}
$$

Here, the student's VAE encoder and decoder are parameterized by $\psi_{e}$ and $\psi_{d}$, respectively, while the teacher's VAE encoder and decoder are parameterized by $\omega_{e}$ and $\omega_{d}$. The decoders output $\hat{x}_{p}$ and $\hat{e}_{p}$ to reconstruct the inputs $x_{p}$ and $e_{p}$. The Evidence Lower Bound (ELBO) is the objective function that a VAE maximizes to balance reconstruction accuracy and latent space regularization, which is expressed as:

$$
\begin{aligned}
\operatorname{ELBO}\left(\psi_{e}, \psi_{d}\right) & =\mathbb{E}_{q\left(z_{p}^{s} \mid x_{p} ; \psi_{e}\right)}\left[\log p\left(x_{p} \mid z_{p}^{s} ; \psi_{d}\right)\right] \\
& -\operatorname{KL}\left(q\left(z_{p}^{s} \mid x_{p} ; \psi_{e}\right) \| p\left(z_{p}^{s}\right)\right) \\
\operatorname{ELBO}\left(\omega_{e}, \omega_{d}\right) & =\mathbb{E}_{q\left(z_{p}^{c} \mid e_{p} ; \omega_{e}\right)}\left[\log p\left(e_{p} \mid z_{p}^{c} ; \omega_{d}\right)\right] \\
& -\operatorname{KL}\left(q\left(z_{p}^{c} \mid e_{p} ; \omega_{e}\right) \| p\left(z_{p}^{c}\right)\right) .
\end{aligned}
$$

[^1] Here, the prior distribution of latent variables of teacher model and student model are assumed to be the standard normal distribution: $p\left(z_{p}^{s}\right)=N\left(z_{p}^{s} ; \mathbf{0}, \mathbf{I}\right)$, and $p\left(z_{p}^{c}\right)=N\left(z_{p}^{c} ; \mathbf{0}, \mathbf{I}\right)$. Furthermore, we align the distributions of latent variables derived from the student model with the distributions of latent variables derived from the teacher model to achieve knowledge distillation and impartation. This is achieved by optimizing the parameters of the student model to minimize the KL divergence between the distributions of the latent variables derived from teacher and student models: $\operatorname{KL}\left(z_{p}^{s}, z_{p}^{c}\right)=$ $\operatorname{KL}\left(\mathcal{N}\left(z_{p}^{c}(\mu), z_{p}^{c}(\sigma)\right) \quad \| \quad \mathcal{N}\left(z_{p}^{s}(\mu), z_{p}^{s}(\sigma)\right)\right)$. Thus, the final optimization objective for the teacher-student learning module in LATS to maximize is defined as:
$$
J(\psi, \omega)=\underbrace{E L B O\left(\psi_{e}, \psi_{d}, \omega_{e}, \omega_{d}\right)}_{\text {Sum of Teacher-Student ELBO }}-\underbrace{\operatorname{KL}\left(z_{p}^{s}\left(\psi_{e}\right), z_{p}^{c}\left(\omega_{e}\right)\right)}_{\text {Latent Alignment Loss }} .
$$

The computational complexity of our teacher-student module is mainly dominated by repeated LLM embedding queries, whereas the VAEs in both the teacher and student networks introduce only minor additional overhead. A detailed analysis and discussion are provided in the supplementary materials

## C. Policy Optimization

We then integrate the learned semantic features into the RL decision-making process. We input the latent mean vectors from the student model into a two-layer MLP to calculate the semantic embedding vector of all available phases used for decision-making at the intersection, which is written as:

$$
e_{s p} \in \mathbb{R}^{|\mathcal{P}| \times d}=\mathbf{M L P}_{s p}^{(2)}\left(\left[z_{p}^{s}(\mu) \mid p \in \mathcal{P}\right]\right) .
$$

We concatenate the semantic embedding vector $\mathbf{e}_{s p}$ with the advanced state embedding vector $\mathbf{h}_{s p}$ to form $\widetilde{h}_{s p}=\left[h_{s p} \| e_{s p}\right]$. The policy and value functions are then computed by passing $\widetilde{h}_{s p} \in \mathbb{R}^{|\mathcal{P}| \times 2 d}$ through two different one-layer MLPs, each mapping from $2 d$ to 1 dimension, calculated as:

$$
\begin{aligned}
\pi \in \mathbb{R}^{|\mathcal{P}| \times 1} & =\operatorname{Softmax}\left(\mathbf{M L P}_{\pi}^{(1)}\left(\widetilde{h}_{s p}\right)\right) \\
V \in \mathbb{R}^{1} & =\operatorname{Sum}\left(\mathbf{M L} \mathbf{P}_{v}^{(1)}\left(\widetilde{h}_{s p}\right)\right)
\end{aligned}
$$

Additionally, we generate a vector $\hat{S}$ from a separate one-layer MLP to predict $S_{t+1}$, the state at the next time step using the combined state and semantic embedding vector $\widetilde{h}_{s p}$ :

$$
\hat{S}=\mathbf{M} \mathbf{L} \mathbf{P}_{p r e d}^{(1)}\left(\widetilde{h}_{s p}\right) .
$$

We pad the state vector and phase vector of different intersections to the same dimension to facilitate batch training. Additionally, we apply a mask to filter out those unavailable actions during the phase selection process. We use the Proximal Policy Optimization (PPO) [64] algorithm to update the policy and value functions by calculating the policy loss $L_{\theta}$, value loss $L_{\phi}$, entropy loss $L_{\theta}^{e}$, and prediction loss $L_{\theta, \phi}^{a u}$. For each agent $i$, the loss function $L_{\theta, \tau_{i}}$ for optimizing the policy function parameterized by $\theta$ is written as follows:

$$
-\mathbb{E}_{\tau_{i}}\left[\min \left(r_{\tau_{i}}(\theta) \hat{A}_{\tau_{i}}, \operatorname{clip}\left(r_{\tau_{i}}(\theta), 1-\epsilon, 1+\epsilon\right) \hat{A}_{\tau_{i}}\right)\right],
$$

TABLE I
Comparative results of different methods on both Grid $5 \times 5$ and Monaco networks across average episodic metrics: queue length $(\downarrow)$, speed $(\uparrow)$, intersection delay (↓), completion rate $(\uparrow)$, trip time (↓), and trip delay (↓). Here, ↑ indicates higher values are BETTER, AND ↓ INDICATES LOWER VALUES ARE BETTER, WITH THE BEST RESULT FOR EACH METRIC IN BOLD AND THE SECOND BEST UNDERLINED.
|  | Queue Length ↓ (vehs) | Speed ↑ (m/s) | Intersections Delay ↓ (sec) | Completion Rate ↑ (vehs/sec) | Trip Time ↓ (sec) | Trip Delay ↓ (sec) |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| Homogeneous Grid $5 \times 5$ network with 25 signalized intersections |  |  |  |  |  |  |
| Fixed-Time | 3.16 (1.57) | 2.03 (1.56) | 29.34 (17.65) | 0.62 (0.54) | 657.67 (551.72) | 411.95 (428.68) |
| Greedy | 2.65 (1.72) | 3.27 (2.42) | 42.09 (38.05) | 0.86 (0.41) | 546.96 (429.35) | 263.59 (325.64) |
| Max-Pressure | 2.79 (1.76) | 2.93 (2.19) | 39.17 (37.50) | 0.82 (0.42) | 572.43 (404.92) | 270.41 (292.18) |
| IQLD | 3.51 (2.24) | 2.36 (2.12) | 95.92 (74.70) | 0.58 (0.39) | 492.71 (439.87) | 285.46 (368.77) |
| IQLL | 2.00 (1.23) | 3.38 (2.32) | 40.60 (40.68) | 0.95 (0.47) | 483.48 (406.18) | 240.27 (300.38) |
| IA2C | 3.94 (2.29) | 1.52 (1.09) | 81.49 (48.96) | 0.40 (0.26) | 760.47 (510.71) | 546.28 (446.36) |
| MA2C | 2.83 (1.49) | 2.14 (1.06) | 38.44 (23.92) | 0.65 (0.38) | 595.30 (432.10) | 383.86 (346.76) |
| Llama-2-7b | 4.54 (2.53) | 1.95 (1.52) | 48.37 (27.81) | 0.63 (0.80) | 790.17 (491.24) | 539.55 (416.21) |
| Llama-3-8B | 4.06 (2.29) | 2.07 (1.67) | 66.72 (44.43) | 0.64 (0.79) | 882.89 (592.03) | 639.23 (526.49) |
| IPPO | 4.30 (2.44) | 1.92 (1.44) | 53.36 (34.60) | 0.60 (0.33) | 935.52 (621.47) | 687.05 (563.01) |
| AttendLight | 3.37 (2.17) | 3.22 (2.55) | 62.89 (46.97) | 0.85 (0.37) | 569.80 (491.76) | 358.32 (426.50) |
| HolLight* | 2.47 (1.58) | 3.40 (2.40) | 18.77 (12.62) | 0.94 (0.44) | 607.59 (453.83) | 312.24 (335.18) |
| CoLight* | 1.63 (1.14) | 4.52 (2.26) | 22.39 (15.63) | 1.01 (0.50) | 425.31 (347.22) | 216.29 (279.09) |
| HeteroLight | 1.57 (1.18) | 4.55 (2.29) | 22.18 (16.94) | 1.03 (0.49) | 443.30 (351.48) | 228.67 (283.31) |
| LATS (ours) | 1.26 (1.04) | 4.73 (2.39) | 13.60 (9.91) | 1.03 (0.58) | 389.80 (288.08) | 182.72 (218.25) |
| Heterogeneous Monaco network with 28 signalized intersections |  |  |  |  |  |  |
| Fixed-Time | 2.09 (1.25) | 1.69 (1.83) | 66.41 (53.36) | 0.26 (0.24) | 652.17 (531.78) | 465.60 (484.56) |
| Greedy | 2.08 (1.40) | 2.41 (3.04) | 87.82 (63.38) | 0.20 (0.21) | 529.68 (615.31) | 377.37 (577.15) |
| Max-Pressure | 2.01 (1.33) | 2.42 (3.01) | 85.71 (61.90) | 0.21 (0.21) | 545.64 (608.07) | 392.80 (571.18) |
| IQLD | 2.02 (1.06) | 0.79 (1.10) | 116.92 (34.36) | 0.11 (0.14) | 587.76 (664.27) | 464.95 (640.21) |
| IQLL | 1.27 (0.83) | 2.49 (2.69) | 86.82 (50.28) | 0.28 (0.22) | 419.45 (508.70) | 293.68 (484.05) |
| IA2C | 1.08 (0.56) | 2.07 (2.14) | 82.94 (35.56) | 0.27 (0.18) | 410.69 (507.16) | 296.70 (486.29) |
| MA2C | 1.13 (0.74) | 3.20 (3.64) | 79.60 (57.01) | 0.31 (0.23) | 384.85 (490.66) | 261.57 (467.18) |
| Llama-2-7b | 2.06 (1.05) | 1.16 (1.54) | 83.22 (40.06) | 0.17 (0.41) | 778.38 (629.17) | 630.53 (587.79) |
| Llama-3-8B | 1.75 (0.98) | 2.18 (2.86) | 74.72 (48.64) | 0.26 (0.50) | 722.57 (628.14) | 568.12 (585.41) |
| IPPO | 1.40 (0.78) | 2.37 (2.29) | 73.70 (50.90) | 0.34 (0.18) | 777.14 (678.98) | 627.99 (670.14) |
| AttendLight | 1.46 (1.05) | 3.38 (3.58) | 69.41 (56.94) | 0.37 (0.25) | 484.66 (503.37) | 346.26 (475.15) |
| HolLight* | 1.45 (1.03) | 3.63 (4.20) | 70.78 (55.65) | 0.31 (0.24) | 440.43 (515.72) | 306.15 (486.24) |
| CoLight* | 1.28 (0.82) | 3.62 (4.27) | 78.29 (51.77) | 0.32 (0.22) | 413.19 (548.33) | 287.63 (519.49) |
| HeteroLight | 1.22 (0.76) | 3.45 (3.84) | 102.56 (73.40) | 0.34 (0.23) | 383.87 (483.26) | 252.11 (459.32) |
| LATS (ours) | 1.05 (0.66) | 3.87 (4.05) | 76.48 (52.33) | 0.39 (0.24) | 358.41 (431.60) | 230.38 (408.35) |


where $r_{\tau_{i}}(\theta)=\frac{\pi_{\theta}\left(a_{\tau_{i}} \mid \cdot\right)}{\pi_{\theta_{\text {old }}}\left(a_{\tau_{i}} \mid \cdot\right)}$ is the probability ratio of the new policy to the old policy given trajectory $\tau_{i}$. While $\hat{A}_{\tau_{i}}$ is the advantage estimate, computed using the General Advantage Estimate (GAE) [65]. To encourage exploration during training, we add an entropy bonus, calculated as $L_{\theta}^{e}=\mathbb{E}_{\tau_{i}}\left[\mathcal{H}\left(\pi_{\theta}(\cdot)\right)\right]$, where $\mathcal{H}\left(\pi_{\theta}(\cdot)\right)$ is the policy entropy. This encourages the policy to stay stochastic, avoid premature convergence, and better explore the state-action space. Additionally, let $V_{\phi}$ and $V_{\phi}^{\prime}$ denote the state values of the current and next steps, respectively. The loss function for the value function is calculated based on the temporal difference (TD) error:

$$
L_{\phi, \tau_{i}}=\mathbb{E}_{\tau_{i}}[(\underbrace{R_{\tau_{i}}+\gamma V_{\phi, \tau_{i}}^{\prime}}_{\text {target values }}-V_{\phi, \tau_{i}})^{2}],
$$

where $R$ is the individual reward. To further enhance the model's understanding of traffic dynamics transitions, we define a prediction loss function based on the Mean Square Error (MSE) between the model's predicted state vector $\hat{S}$, obtained from the prediction head, and the actual next traffic state $S^{\prime}$. The prediction loss is computed as:

$$
L_{\theta, \phi, \tau_{i}}^{a u}=\mathbb{E}_{\tau_{i}}\left[\left(\hat{S}_{\tau_{i}}-S_{\tau_{i}}^{\prime}\right)^{2}\right] .
$$

Thus, the overall RL loss function can be computed as:

$$
L_{\theta, \phi}^{r l}\left(\tau_{i}\right)=L_{\theta, \tau_{i}}+c_{1} L_{\phi, \tau_{i}}-c_{2} L_{\theta, \tau_{i}}^{e}+c_{3} L_{\theta, \phi, \tau_{i}}^{a u}
$$

where $c_{1}, c_{2}$, and $c_{3}$ are the weighting coefficients for the value loss, entropy loss, and prediction loss, respectively. By combining the RL losses with the teacher-student module loss $L_{\psi, \omega}^{t s}=-J(\psi, \omega)$ derived from Eqche, the total optimization loss function for all $N$ agents is expressed as:

$$
L(\theta, \phi, \psi, \omega ; \tau)=\frac{1}{N} \sum_{i=1}^{N}\left(L_{\theta, \phi}^{r l}\left(\tau_{i}\right)+L_{\psi, \omega}^{t s}\left(\tau_{i}\right)\right) .
$$

The pseudocode of LATS' optimization algorithm, including the LLM-assisted teacher-student learning and the overall policy optimization process, are provided in the supplementary materials Notably, optimizing the LLM-assisted teacherstudent module and the RL policy can be executed concurrently, using the same set of collected trajectories for training.

TABLE II
Zero-shot performance of various parameter sharing methods trained on the Monaco network and tested on the Grid $5 \times 5$ NETWORK WITH LOW, MEDIUM, AND HIGH DEMANDS.
|  | Queue Length ↓ (vehs) | Speed ↑ (m/s) | Intersection Delay ↓ (sec) | Completion Rate ↑ (vehs/s) | Trip Time ↓ (sec) | Trip Delay ↓ (sec) |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| Low traffic demands for Grid 5×5 network |  |  |  |  |  |  |
| IPPO | 0.68 (0.36) | 2.46 (1.03) | 61.95 (20.47) | 0.20 (0.18) | 625.72 (499.98) | 472.59 (475.34) |
| AttendLight | 0.23 (0.12) | 4.17 (1.74) | 42.23 (23.15) | 0.21 (0.21) | 299.15 (184.76) | 160.65 (180.29) |
| HeteroLight | 0.47 (0.21) | 3.19 (1.98) | 227.85 (160.84) | 0.20 (0.20) | 441.39 (705.13) | 326.66 (707.81) |
| LATS (ours) | 0.12 (0.12) | 6.34 (2.94) | 14.10 (10.12) | 0.22 (0.22) | 209.64 (167.81) | 83.65 (148.05) |
| Medium traffic demands for Grid 5×5 network |  |  |  |  |  |  |
| IPPO | 2.58 (1.19) | 1.68 (1.05) | 131.46 (67.17) | 0.37 (0.25) | 882.97 (754.10) | 717.94 (727.24) |
| AttendLight | 1.72 (0.94) | 2.85 (1.41) | 56.22 (25.75) | 0.57 (0.35) | 614.12 (513.10) | 415.40 (474.18) |
| HeteroLight | 2.13 (1.22) | 2.56 (2.09) | 217.84 (139.27) | 0.43 (0.31) | 690.88 (823.80) | 556.44 (832.08) |
| LATS (ours) | 1.63 (0.86) | 2.86 (1.40) | 79.95 (38.96) | 0.58 (0.39) | 515.51 (464.00) | 335.81 (414.19) |
| High traffic demands for Grid 5×5 network |  |  |  |  |  |  |
| IPPO | 3.78 (1.80) | 1.48 (1.03) | 138.42 (68.45) | 0.44 (0.27) | 1010.58 (873.64) | 834.15 (840.43) |
| AttendLight | 4.08 (2.15) | 2.04 (1.70) | 84.56 (40.37) | 0.57 (0.30) | 910.05 (758.20) | 714.63 (719.66) |
| HeteroLight | 5.21 (3.13) | 1.82 (2.05) | 195.25 (119.39) | 0.43 (0.26) | 1145.30 (930.94) | 958.58 (927.32) |
| LATS (ours) | 3.79 (2.05) | 1.92 (1.42) | 106.07 (41.37) | 0.56 (0.30) | 681.23 (612.32) | 482.87 (560.74) |


TABLE III
Zero-shot performance of various parameter sharing RL methods trained on the homogeneous Grid $5 \times 5$ network and tested on the heterogeneous Monaco network.
|  | Queue Length ↓ (vehs) | Speed ↑ (m/s) | Intersection Delay ↓ (sec) | Completion Rate ↑ (vehs/s) | Trip Time ↓ (sec) | Trip Delay ↓ (sec) |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| AttendLight | 2.14 (1.28) | 1.67 (2.36) | 85.29 (43.15) | 0.15 (0.14) | 1372.88 (875.09) | 1242.56 (850.96) |
| HeteroLight | 1.91 (1.10) | 1.78 (2.39) | 88.55 (43.04) | 0.17 (0.14) | 1272.23 (874.33) | 1145.17 (855.98) |
| LATS (ours) | 1.60 (0.90) | 1.58 (2.04) | 99.18 (36.52) | 0.19 (0.15) | 478.01 (561.71) | 351.49 (535.29) |


## V. EXPERIMENTS AND RESULTS

In this section, we conduct experiments and evaluate the effectiveness of our proposed method, LATS, by answering the following three key questions: (1) Q1: How does the proposed LLM-assisted teacher-student framework perform compared to existing ATSC methods in optimizing traffic flow? (2) Q2: What advantages does our teacher-student approach provide for enhancing generalizability andtransferability across diverse traffic scenarios? (3) Q3: How does the integration of LLMs enhance decision-making in TSC tasks?

## A. Experimental Setup

We conduct simulation experiments using the open-source microscopic traffic simulator, Simulation of Urban MObility (SUMO) [66], utilizing traffic datasets adopted from the prior MA2C work [10]. The dataset comprises two traffic networks along with their corresponding traffic demands. The first network, Grid 5×5, is a homogeneous grid with 25 homogeneous intersections. The second network, Monaco, is a real-world network featuring 28 heterogeneous intersections. Detailed specifics of the intersections within the Grid 5×5 and Monaco networks, as well as the synthetic traffic demands including start times and Origin-Destination (OD) pairs for various dense traffic flows, are provided in the supplementary materials.

## B. Baseline Methods and Evaluation Metrics

We select the following TSC baselines to ensure a comprehensive comparison of performance across different methods:

- Traditional TSC methods: Fixed-time [67], Greedy [12], and Max-pressure [68].
- Pure-LLM-based TSC methods: LLMLight [55] that directly uses conversational LLMs (e.g., Llama-2-7b and Llama-3-8B [69]) for decision-making.
- Pure-RL-based TSC methods: Independent learning methods, including MA2C and its baselines IQLL, IQLD, and IA2C, as well as parameter-sharing RL methods, such as IPPO [64], CoLight* [11], AttendLight [16], HolLight* [36], and HeteroLight [35]. Methods marked with * are reimplemented using the PPO algorithm for a fair comparison within the same RL framework.
- Variants for ablation: LATS w/o T (without the teacher network), LATS w/o S (without the student network), LATS w/o TS (without the entire teacher-student module), and AttendLight w/ TS (AttendLight integrated with the teacher-student module) for the component ablation study; LATS w/ Topo (with the topology-only prompt) and LATS w/ Dyna (with the traffic-dynamicsonly prompt) for the prompt ablation study; LATS w/ BGE (replacing the Jina embedding LLM with the BGE model [70]) for the embedding LLM ablation study.

In all experiments, we adopt a 10 -second green phase and a 3-second yellow phase. If the same phase is maintained, the signal remains green for 10 seconds; if the phase changes, it transitions to a 3-second yellow followed by a 7-second green, resulting in the same 10-second duration. Each episode lasts for 3600 seconds (360 decision steps), following the MA2C [10] setting. All baselines are trained with their official

TABLE IV
Comparison of Average Trip Duration (s) across different ATSC methods on the homogeneous Grid $5 \times 5$ network and the heterogeneous Monaco network.
|  | Grid 5 × 5 Network | Monaco Network |
| :--- | :--- | :--- |
| Fixed-Time | 1145.72 (362.93) | 1117.75 (357.76) |
| Greedy | 679.29 (235.53) | 1025.35 (325.50) |
| Max-Pressure | 914.37 (312.51) | 1027.53 (329.69) |
| AttendLight | 767.36 (255.02) | 909.55 (288.93) |
| HolLight* | 622.11 (215.92) | 920.95 (297.80) |
| CoLight* | 464.27 (161.76) | 884.26 (282.46) |
| HeteroLight | 477.15 (173.31) | 874.64 (280.68) |
| LATS (ours) | 424.77 (139.91) | 771.71 (250.81) |


implementations or under the same configuration as LATS, and are run until convergence before evaluation. The experiments are conducted on an Ubuntu server with 32GB RAM, an Intel Core i9-13900KF processor (24 cores, 32 threads), and an NVIDIA RTX 4090 GPU. The full LATS training takes around 24 hours per 1000 episodes, mainly due to the embedding LLM inference, while other RL baselines such as HeteroLight and AttendLight require about 4 hours under the same setup. We then evaluate all methods over 10 episodes using different random seeds (consistent across methods) and report the evaluation performance as the mean and standard deviation, following the testing protocol of MA2C [10]. The evaluation metrics include average queue length, average speed, average intersection delay, completion rate, average trip time, and average trip delay. Details of all baselines, the training parameters for all RL-based methods, and the evaluation metrics are provided in the supplementary materials.

## C. Overall Performance (Q1)

Considering the results for the challenging homogeneous Grid $5 \times 5$ network, as shown in Table I, our method LATS demonstrates superior performance across six traffic metrics. LATS achieves the lowest average queue length, significantly outperforming traditional methods (Fixed-Time, Greedy, and Max-Pressure), independent learning methods (IQLD, IQLL, IA2C, and MA2C), pure-LLM-based methods, and parametersharing methods (IPPO, AttendLight, HolLight, CoLight, and HeteroLight). It also achieves the highest average speed and the lowest intersection delay, indicating its effectiveness in optimizing traffic flow. Regarding completion rate, trip time, and trip delay, LATS demonstrates the lowest trip time (389.80 seconds) and trip delay (182.72 seconds), along with the highest completion rate (1.03 veh/s). These metrics are significantly better than those of traditional methods, LLM-based methods, independent learning methods (e.g., MA2C: 595.30 seconds trip time, 383.86 seconds trip delay, 0.65 veh/s completion rate), and parameter-sharing methods (e.g., HeteroLight: 443.30 seconds trip time, 228.67 seconds trip delay, 1.03 veh/s completion rate). Among parameter-sharing methods, CoLight achieves the most competitive results, mainly due to its GAT-based feature extraction mechanism, which effectively aggregates critical information from neighboring intersections. Its completion rate (1.01 veh/s), trip time (425.31 seconds), and trip delay (216.29 seconds) are second only to those of LATS. It is important to consider trip time and delay alongside the completion rate, as lower completion rates can lead to overestimated trip times and delays. LATS's high completion rate validates its efficient trip time and delay metrics.

Similarly, we observe consistent results in the more complex heterogeneous Monaco network. LATS achieves the lowest average queue length, the highest average speed, and a relatively low intersection delay, indicating its efficiency in reducing congestion and optimizing traffic flow for complex heterogeneous intersections. It is worth noting that the Fixed-Time and AttendLight record slightly lower average intersection delay than LATS. This metric measures the mean continuous waiting time of vehicles, which resets each time a vehicle starts moving. Consequently, methods that switch phases more frequently tend to achieve lower delay values, even though such behavior may lead to less stable traffic progression. Therefore, this single metric does not fully capture the overall effectiveness of a control strategy and should be interpreted together with other indicators such as queue length, completion rate, and trip time/delay. Additionally, LATS records the lowest trip time of 358.41 seconds and trip delay of 230.38 seconds while maintaining a high completion rate of 0.39 veh/s, significantly outperforming other methods. Notably, the results of pure-LLM-based methods show that they cannot effectively understand and handle complex traffic conditions due to their lack of training on these specific control tasks.

Overall, LATS achieves significant improvements on most key metrics in both homogeneous Grid 5×5 and heterogeneous Monaco networks. This highlights the robustness and generalizability of our LLM-assisted teacher-student MARL framework in managing diverse and dynamic urban traffic conditions. In the supplementary materials, we provide plots of six traffic metrics changing over simulation steps during testing, which offer deeper insights than the averages and variances in the table. By showing how the metrics evolve at each step, these plots reveal the dynamic performance of different methods under varying traffic conditions throughout the simulation, enabling a more detailed analysis of their operational behavior. Regarding inference speed, LATS takes less than $10^{-4}$ seconds per step per agent during execution process, while pure-LLM-based methods take about 6.5 seconds. This indicates that the proposed plug-and-play teacherstudent module can significantly reduce inference time.

To provide a more comprehensive evaluation of networklevel performance, we introduce an extra evaluation metric, Average Trip Duration (ATD), which extends the conventional evaluation metrics adopted from MA2C [10] by accounting for both unfinished trips and vehicles delayed before departure. Specifically, ATD measures the overall trip duration by combining the average travel time of departed vehicles, their departure delay, and the waiting time of vehicles that never departed. This formulation provides a fairer and more complete assessment of overall control performance (detailed definition is provided in the supplementary materials). Based on this refined metric, we evaluate both conventional and representative RL-based ATSC methods. The results in Table IV show that LATS consistently achieves the lowest ATD on both the homogeneous Grid 5×5 and heterogeneous Monaco networks, outperforming the best baseline by 8.51\% and

TABLE V
Optimization performance of various LatS variants and AttendLight variants in the ablation study.
|  | Queue Length ↓ (vehs) | Speed ↑ (m/s) | Intersections Delay ↓ (sec) | Completion Rate ↑ (vehs/s) | Trip Time ↓ (sec) | Trip Delay ↓ (sec) |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| Homogeneous Grid 5×5 network |  |  |  |  |  |  |
| LATS | 1.26 (1.04) | 4.73 (2.39) | 13.60 (9.91) | 1.03 (0.58) | 389.80 (288.08) | 182.72 (218.25) |
| LATS w/o T | 1.69 (1.20) | 4.44 (2.41) | 25.74 (18.89) | 1.01 (0.46) | 451.00 (365.52) | 230.90 (291.86) |
| LATS w/o S | 1.78 (1.17) | 3.89 (2.19) | 26.57 (20.32) | 0.98 (0.47) | 499.38 (372.50) | 227.58 (272.80) |
| LATS w/o TS | 4.30 (2.44) | 1.92 (1.44) | 53.36 (34.60) | 0.60 (0.33) | 935.52 (621.47) | 687.05 (563.01) |
| AttendLight w/ TS | 2.83 (1.84) | 3.52 (2.41) | 49.18 (36.01) | 0.94 (0.41) | 550.86 (450.81) | 339.75 (387.31) |
| AttendLight | 3.37 (2.17) | 3.22 (2.55) | 62.89 (46.97) | 0.85 (0.37) | 569.80 (491.76) | 358.32 (426.50) |
| Heterogeneous Monaco network |  |  |  |  |  |  |
| LATS | 1.05 (0.66) | 3.87 (4.05) | 76.48 (52.33) | 0.39 (0.24) | 358.41 (431.60) | 230.38 (408.35) |
| LATS w/o T | 1.31 (0.83) | 3.54 (3.99) | 95.64 (65.00) | 0.33 (0.22) | 387.03 (492.42) | 259.12 (466.62) |
| LATS w/o S | 1.24 (0.86) | 3.66 (3.79) | 62.93 (47.69) | 0.38 (0.25) | 443.12 (508.24) | 303.91 (476.08) |
| LATS w/o TS | 1.40 (0.78) | 2.37 (2.29) | 73.70 (50.90) | 0.34 (0.18) | 777.14 (678.98) | 627.99 (670.14) |
| AttendLight w/ TS | 1.67 (1.28) | 3.53 (3.83) | 69.96 (57.64) | 0.32 (0.27) | 379.69 (465.65) | 252.16 (438.55) |
| AttendLight | 1.46 (1.05) | 3.38 (3.58) | 69.41 (56.94) | 0.37 (0.25) | 484.66 (503.37) | 346.26 (475.15) |


$11.77 \%$, respectively. This indicates that even when unfinished and delayed-departure vehicles are considered, LATS remains the best-performing method, demonstrating the superiority of our approach in optimizing network-wide traffic flow.

## D. Zero-Shot Transferability (Q2)

To evaluate the transferability and generalizability of different RL methods in diverse scenarios, we conduct experiments where models trained on the heterogeneous Monaco network are tested on the homogeneous Grid 5×5 network with different traffic demands (low, medium, and high). The results, as shown in Table II, highlight LATS's superior transferability, which consistently achieves lower average queue length and trip delay compared to other advanced RL-based general TSC methods such as HeteroLight and AttendLight under varying traffic demands. Especially in high traffic demand scenarios, LATS achieves a trip time of 681.23 seconds and a trip delay of 482.87 seconds, surpassing the second-best AttendLight's 910.05 seconds and 714.63 seconds. While AttendLight records a lower intersection delay under medium and high demands, this is due to the frequent phase switching that resets vehicles' continuous waiting times rather than indicating better overall performance. This indicates that LATS not only performs well in the environment it is trained but also adapts effectively to new and unseen scenarios.

Additionally, we perform a zero-shot transfer experiment where the policy trained on the homogeneous Grid 5×5 network is directly tested on the heterogeneous Monaco network. As shown in Table III, LATS consistently achieves superior performance across several key metrics, including queue length, completion rate, trip time, and trip delay, outperforming other advanced RL-based general TSC methods such as HeteroLight and AttendLight. We exclude IPPO from this comparison because it fails to learn an effective policy on the Grid 5×5 network, which leads to unstable or near-random behavior in the zero-shot transfer setting and prevents a fair comparison with other methods. While all methods exhibit performance degradation when transferred to the Monaco network, this may result from the more uniform and less diverse training data in the homogeneous Grid 5×5 network, which makes the learned policies more sensitive to distribution shifts. Despite this, LATS still achieves better overall traffic performance. This demonstrates that LATS not only performs well in the network it is trained on but also generalizes effectively to more complex and heterogeneous environments.

Overall, the results demonstrate that LATS effectively enhances the transferability of pure-RL-based methods by leveraging LLMs' semantic understanding and rich representational capabilities. The LLM-assisted teacher-student framework allows RL agents to learn from detailed, context-aware semantic representations generated by the embedding LLM, which captures the underlying traffic dynamics in a multi-modal manner compared to traditional representations. This deeper understanding of the traffic environment enables RL agents to generalize better across different scenarios, improving their ability to handle unseen scenarios. Moreover, incorporating the knowledge and insights from embedding LLMs helps RL agents develop more robust strategies that do not overly rely on the specific features of the training scenarios. Instead, the agents learn to recognize broader patterns and relationships within the traffic data, which makes it easier to transfer these strategies to different contexts, thereby enhancing overall performance across diverse and complex traffic scenarios.

## E. Ablation Study (Q3)

1) Ablation Study on LATS Components: We conduct ablation study to evaluate the effectiveness of the LLM-assisted teacher-student module by comparing it with its different variants and integrating it with another general TSC method, AttendLight [16]. The results in Table V show that removing the LLM-assisted teacher-student module from LATS leads to distinct performance degradation. Notably, the variant LATS w/o S encodes the LLMs' semantic features into the latent space. It directly integrates these latent variables into the RL decision-making process, without relying on the feature distillation. The results show that using embedding LLMs as powerful semantic feature extractors and incorporating these multi-modal features in the RL process significantly

![](https://cdn.mathpix.com/cropped/c5b25ca7-74f1-4e0e-b8e1-2017cf4890e2-12.jpg?height=793&width=1598&top_left_y=193&top_left_x=264)
Fig. 5. Illustration of the three selected intersections (agent 2, agent 9, and agent 23) with diverse topology structures from the heterogeneous Monaco traffic network used for t-SNE visualizations (left). 2D t-SNE visualization of phase features for three selected intersections, comparing LATS and IPPO (LATS w/o TS) during training: (a) LATS after 800 episodes, (b) LATS after 1600 episodes, (c) IPPO after 800 episodes, and (d) IPPO after 1600 episodes (right).

enhances the performance of parameter-sharing RL methods. This improvement is likely due to the rich and diverse semantic features provided by embedding LLMs, which enhances the model's representational ability and promotes more diverse control strategies. However, it still relies on the LLM during execution, which slows down its inference speed and poses challenges for real-world deployment. In contrast, our teacherstudent learning module balances accuracy and inference speed, effectively emulating the LLMs' semantic features through feature distillation in the latent space while maintaining a fast speed suitable for real-world TSC applications.

Furthermore, the results of the LATS w/o T variant indicate that even without guidance from the embedding LLMs, directly encoding topology and traffic state vectors into the latent space and integrating the resulting latent vectors into the RL decision-making process still improves the performance of parameter-sharing RL models. This may be because encoding topology and traffic state vectors in the latent space transforms complex traffic information into more expressive latent variables. This enables the model to capture crucial patterns and relationships within the traffic data, thus leading to better decision-making in complex traffic environments. However, the improvements of LATS w/o T remain limited compared to the complete LATS framework, highlighting that while the VAE module provides useful compression and regularization, the semantic guidance from the embedding LLM that enhances the models' representational capability through teacher-student distillation is the primary driver of the performance gains. Overall, LATS achieves the best overall performance, particularly on the key metrics of average queue length, trip completion rate, average trip time, and trip delay.

To further illustrate how our LLM-assisted teacher-student framework enhances the parameter-sharing RL methods, we visualize the phase features learned by LATS and IPPO (i.e., LATS w/o TS) across three selected agents in the Monaco network using the t-SNE method [71]. For each agent, we visualize the features of the first three phases within one episode (totaling 720 phase features including padding). These three agents are illustrated on the left side of Fig. 5. Here agent 2 is a three-road intersection with six traffic movements and two traffic phases, agent 9 is a four-road intersection with eleven traffic movements and four traffic phases, while agent 23 is a five-road intersection with eighteen traffic movements and five traffic phases. As shown on the right side of Fig. 5. LATS shows a stronger capability in distinguishing phase features across different agents, with less overlap compared to IPPO, even after 800 and 1600 episodes of training. This reduced overlap suggests that LATS has a stronger representational ability, as it more effectively captures the features representing the unique topology and traffic dynamics of different agents. However, IPPO exhibits more overlap, indicating that it is less effective at distinguishing between different traffic scenarios and capturing each agent's specific characteristics.

In addition to visualizing the phase features, we introduce the Silhouette Score [72] to quantify how well-separated the different clusters of agent phase features are within the feature space. A higher Silhouette Score means better separation between clusters, while a lower or negative score means there is significant overlap. The Silhouette Scores are calculated as: $-6.60 \times 10^{-3}$ for LATS after 800 episodes, $1.09 \times 10^{-3}$ after 1600 episodes, $-1.29 \times 10^{-2}$ for IPPO after 800 episodes, and $-1.04 \times 10^{-2}$ after 1600 episodes. These quantitative results indicate that our LATS effectively captures and differentiates features of different traffic scenarios, thereby enhancing the model's representational capacity. Overall, these results show that integrating semantic features from LLMs and applying knowledge distillation in the latent space significantly enhances LATS' ability to represent and adapt to complex traffic

TABLE VI
Ablation study of different LATS prompt variants on the homogeneous Grid $5 \times 5$ network and the heterogeneous Monaco network.
|  | Queue Length ↓ (vehs) | Speed ↑ (m/s) | Intersections Delay ↓ (sec) | Completion Rate ↑ (vehs/sec) | Trip Time ↓ (sec) | Trip Delay ↓ (sec) |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| Homogeneous Grid $5 \times 5$ network with 25 signalized intersections |  |  |  |  |  |  |
| LATS w/ Full | 1.26 (1.04) | 4.73 (2.39) | 13.60 (9.91) | 1.03 (0.58) | 389.80 (288.08) | 182.72 (218.25) |
| LATS w/ Topo | 1.50 (1.19) | 4.58 (2.45) | 17.45 (11.88) | 1.03 (0.54) | 431.24 (343.67) | 216.30 (267.82) |
| LATS w/ Dyna | 1.38 (1.10) | 4.74 (2.33) | 16.12 (11.31) | 1.03 (0.54) | 404.81 (329.44) | 200.00 (258.96) |
| LATS w/ Jina | 1.26 (1.04) | 4.73 (2.39) | 13.60 (9.91) | 1.03 (0.58) | 389.80 (288.08) | 182.72 (218.25) |
| LATS w/ BGE | 1.33 (1.06) | 4.85 (2.26) | 14.09 (10.22) | 1.03 (0.54) | 405.75 (303.99) | 191.51 (233.49) |
| Heterogeneous Monaco network with 28 signalized intersections |  |  |  |  |  |  |
| LATS w/ Full | 1.05 (0.66) | 3.87 (4.05) | 76.48 (52.33) | 0.39 (0.24) | 358.41 (431.60) | 230.38 (408.35) |
| LATS w/ Topo | 1.27 (0.82) | 3.71 (4.06) | 97.82 (72.29) | 0.35 (0.23) | 377.06 (504.81) | 249.76 (479.38) |
| LATS w/ Dyna | 1.26 (0.82) | 3.66 (4.02) | 82.69 (55.29) | 0.35 (0.23) | 387.05 (531.72) | 262.36 (506.62) |
| LATS w/ Jina | 1.05 (0.66) | 3.87 (4.05) | 76.48 (52.33) | 0.39 (0.24) | 358.41 (431.60) | 230.38 (408.35) |
| LATS w/ BGE | 1.18 (0.75) | 3.77 (4.07) | 76.03 (49.39) | 0.36 (0.23) | 371.73 (509.63) | 246.63 (486.92) |


scenarios. This leads to greater generalization and robustness, showing the effectiveness of LATS in improving model representation for more efficient control strategies.
2) Ablation Study on Prompt Design: To evaluate the effectiveness of our prompt design for embedding generation in ATSC, we conduct ablation experiments comparing three prompt variants: the full prompt (LATS w/ Full), the topologyonly prompt (LATS w/ Topo), and the dynamics-only prompt (LATS w/ Dyna), as shown in Table VI. The results show that, in both homogeneous and heterogeneous networks, the complete prompt variant (LATS w/ Full) consistently achieves the best performance across almost all metrics, while removing either prompt component leads to performance degradation. In the homogeneous Grid 5×5 network, the variant using only topological information (LATS w/ Topo) performs worse than the one using only dynamic traffic information (LATS w/ Dyna), likely because all intersections share the same topology and the main variation among prompts arises from traffic dynamics. Consequently, excluding topological information has a smaller impact, whereas removing dynamic information results in a more significant performance drop. We hypothesize that prompts containing richer information that captures the unique characteristics of each intersection, particularly its traffic dynamics, generate more distinctive semantic embeddings. These embeddings, when incorporated into the RL model, enhance its representational ability to better distinguish between intersections, thereby improving policy diversity, generalization, and overall performance. In contrast, in the heterogeneous Monaco network, where intersections differ substantially in topology, both topological and dynamic components are crucial for accurately representing intersection semantics. The results support this observation: removing either component leads to a performance decline, indicating that both types of information play important roles in forming a comprehensive semantic representation at intersections.
3) Ablation Study on Embedding LLMs: To evaluate the impact of different embedding LLMs on overall performance, we compare two variants of the LATS framework: one using jinaembeddings-v2-small-en (LATS w/ Jina) and the other using bge-small-en-v1.5 ${ }^{2}$ (LATS w/ BGE). The BGE model [70] is an open-source embedding LLM designed for general-purpose text representation. It is pretrained with a masked autoencoding objective and further refined through contrastive learning on large-scale paired text data, making it a representative and strong baseline in text embedding tasks. As shown in Table IV, on both the homogeneous Grid 5×5 and heterogeneous Monaco networks, the variant using jina-embeddingsv2-small-en achieves slightly better overall performance across most key evaluation metrics. This advantage can be attributed to the Jina-based model's training on more diverse and largescale datasets, as well as its higher embedding dimensionality of 512 compared with 384 in the BGE model. Together, these factors enable it to capture more expressive and fine-grained semantic representations of intersection topologies and traffic dynamics, which in turn contribute to improved downstream RL performance. When compared with other advanced ATSC baselines in Table I, both variants consistently outperform existing methods, indicating that the proposed LATS framework remains effective and robust regardless of the specific embedding LLM adopted. Overall, these results demonstrate that incorporating semantic representations from embedding LLMs enhances both the representational capacity and control performance of RL models in ATSC tasks, highlighting the effectiveness of the proposed LLM-assisted framework.

## VI. Limitations and Future Work

While our method effectively enhances semantic representation at intersections and improves the RL performance for ATSC, several limitations remain to be addressed.

LLM dependency and training efficiency: Although the proposed LATS framework introduces a teacher-student distillation paradigm that allows the final policy to operate independently from the LLM during practical deployment, the training process still relies on LLM-generated embeddings. This dependency introduces a relatively high computational cost, which substantially increases the overall training time. In future work, we will explore more efficient learning schemes to reduce this overhead, such as enabling the student model to

[^2]learn effectively from fewer environment interactions or adopting cross-network joint training to improve sample efficiency and accelerate convergence across diverse traffic networks.

Generalization and representation limitations: While LATS enhances the representational capacity of RL models by integrating multi-modal semantic features, it does not fully address the common out-of-distribution issue in RL [73], where performance may degrade when encountering unseen traffic demands or network topologies. Moreover, the current framework relies on fixed prompt templates and textual inputs, which may limit the expressiveness and variability of the learned semantics. In addition, our method does not explicitly consider more realistic traffic conditions, including weather changes, traffic accidents, and sudden demand surges, mainly because most open-source traffic simulators are not designed to reproduce such complex and unpredictable situations. Future work will focus on developing advanced prompt enhancement strategies for more informative and adaptive semantic representations. We also plan to extend the framework beyond textual inputs by incorporating visual and auditory modalities, thereby broadening the applicability of the approach.

Lack of explicit inter-agent communication: This work focuses primarily on improving intersection-level phase representations rather than modeling explicit communication or cooperation among agents. As a result, the framework currently lacks mechanisms for semantic interaction or message exchange between intersections. Future research will extend LATS toward communication-aware coordination by leveraging LLMs to generate interpretable and context-aware messages among agents, promoting cooperative decision-making and improving network-level traffic control performance.

## VII. Conclusion

In this work, we present LATS, a novel ATSC framework that integrates LLMs with MARL, aiming to leverage LLMs' strong prior knowledge and inductive capabilities to enhance the RL decision-making process by providing precise semantic understanding rather than creative content generation. Specifically, we introduce a plug-and-play teacher-student learning module, where a trained embedding LLM serves as the teacher to generate semantic features based on traffic prompts. While a much simpler student neural network learns to emulate these features through knowledge distillation. Such integration effectively combines the strong inductive abilities and rich semantic understanding of LLMs, with the robustness and fast inference of MARL, thus leading to more efficient, robust, and generalizable control strategies. Extensive experiments across diverse traffic datasets demonstrate the superiority of LATS over other advanced MARL and LLM-only approaches. We also show our method can easily integrate with other RLbased general TSC frameworks to improve their network-wide traffic optimization performance. These results indicate the effectiveness of LATS and its potential to open new avenues for integrating RL and LLMs in practical TSC applications.

## References

[1] H. Wei, G. Zheng, V. Gayah, and Z. Li, "A survey on traffic signal control methods," arXiv preprint arXiv:1904.08117, 2019.
[2] A. Haydari and Y. Yılmaz, "Deep reinforcement learning for intelligent transportation systems: A survey," IEEE Transactions on Intelligent Transportation Systems, vol. 23, no. 1, pp. 11-32, 2020.
[3] P. Hunt, D. Robertson, R. Bretherton, and M. C. Royle, "The scoot on-line traffic signal optimisation technique," Traffic Engineering \& Control, vol. 23, no. 4, 1982.
[4] L. PR, "Scats: A traffic responsive method of controlling urban traffic control/pr lowrie," Roads and Traffic Authority, 1992.
[5] L. Zhang, Q. Wu, J. Shen, L. Lü, B. Du, and J. Wu, "Expression might be enough: representing pressure and demand for reinforcement learning based traffic signal control," in International Conference on Machine Learning, pp. 26645-26654, PMLR, 2022.
[6] E. Liang, Z. Su, C. Fang, and R. Zhong, "Oam: An option-action reinforcement learning framework for universal multi-intersection control," in Proceedings of the AAAI Conference on Artificial Intelligence, vol. 36, pp. 4550-4558, 2022.
[7] H. Wei, C. Chen, G. Zheng, K. Wu, V. Gayah, K. Xu, and Z. Li, "Presslight: Learning max pressure control to coordinate traffic signals in arterial network," in Proceedings of the 25th ACM SIGKDD international conference on knowledge discovery \& data mining, pp. 1290-1298, 2019.
[8] G. Zheng, X. Zang, N. Xu, H. Wei, Z. Yu, V. Gayah, K. Xu, and Z. Li, "Diagnosing reinforcement learning for traffic signal control," arXiv preprint arXiv:1905.04716, 2019.
[9] M. Wang, Y. Chen, Y. Kan, C. Xu, M. Lepech, M.-O. Pun, and X. Xiong, "Traffic signal cycle control with centralized critic and decentralized actors under varying intervention frequencies," IEEE Transactions on Intelligent Transportation Systems, 2024.
[10] T. Chu, J. Wang, L. Codecà, and Z. Li, "Multi-agent deep reinforcement learning for large-scale traffic signal control," IEEE Transactions on Intelligent Transportation Systems, vol. 21, no. 3, pp. 1086-1095, 2019.
[11] H. Wei, N. Xu, H. Zhang, G. Zheng, X. Zang, C. Chen, W. Zhang, Y. Zhu, K. Xu, and Z. Li, "Colight: Learning network-level cooperation for traffic signal control," in Proceedings of the 28th ACM international conference on information and knowledge management, pp. 1913-1922, 2019.
[12] H. Goel, Y. Zhang, M. Damani, and G. Sartoretti, "Sociallight: Distributed cooperation learning towards network-wide traffic signal control," arXiv preprint arXiv:2305.16145, 2023.
[13] Y. Liu, G. Luo, Q. Yuan, J. Li, L. Jin, B. Chen, and R. Pan, "Gplight: grouped multi-agent reinforcement learning for large-scale traffic signal control," in Proceedings of the Thirty-Second International Joint Conference on Artificial Intelligence, pp. 199-207, 2023.
[14] G. Zheng, Y. Xiong, X. Zang, J. Feng, H. Wei, H. Zhang, Y. Li, K. Xu, and Z. Li, "Learning phase competition for traffic signal control," in Proceedings of the 28th ACM international conference on information and knowledge management, pp. 1963-1972, 2019.
[15] X. Zang, H. Yao, G. Zheng, N. Xu, K. Xu, and Z. Li, "Metalight: Value-based meta-reinforcement learning for traffic signal control," in Proceedings of the AAAI conference on artificial intelligence, vol. 34, pp. 1153-1160, 2020.
[16] A. Oroojlooy, M. Nazari, D. Hajinezhad, and J. Silva, "Attendlight: Universal attention-based reinforcement learning model for traffic signal control," Advances in Neural Information Processing Systems, vol. 33, pp. 4079-4090, 2020.
[17] L. Zhu, P. Peng, Z. Lu, and Y. Tian, "Metavim: Meta variationally intrinsic motivated reinforcement learning for decentralized traffic signal control," IEEE Transactions on Knowledge and Data Engineering, 2023.
[18] H. Jiang, Z. Li, Z. Li, L. Bai, H. Mao, W. Ketter, and R. Zhao, "A general scenario-agnostic reinforcement learning for traffic signal control," IEEE Transactions on Intelligent Transportation Systems, 2024.
[19] C. Liu, S. Yang, Q. Xu, Z. Li, C. Long, Z. Li, and R. Zhao, "Spatialtemporal large language model for traffic prediction," arXiv preprint arXiv:2401.10134, 2024.
[20] Z. Li, L. Xia, J. Tang, Y. Xu, L. Shi, L. Xia, D. Yin, and C. Huang, "Urbangpt: Spatio-temporal large language models," arXiv preprint arXiv:2403.00813, 2024.
[21] M. Ahn, A. Brohan, N. Brown, Y. Chebotar, O. Cortes, B. David, C. Finn, C. Fu, K. Gopalakrishnan, K. Hausman, et al., "Do as i can, not as i say: Grounding language in robotic affordances," arXiv preprint arXiv:2204.01691, 2022.
[22] D. Shah, B. Osiński, S. Levine, et al., "Lm-nav: Robotic navigation with large pre-trained models of language, vision, and action," in Conference on robot learning, pp. 492-504, PMLR, 2023.
[23] L. Wen, D. Fu, X. Li, X. Cai, T. Ma, P. Cai, M. Dou, B. Shi, L. He, and Y. Qiao, "Dilu: A knowledge-driven approach to autonomous driving with large language models," arXiv preprint arXiv:2309.16292, 2023.

$[24]$ D. Fu, X. Li, L. Wen, M. Dou, P. Cai, B. Shi, and Y. Qiao, "Drive like a human: Rethinking autonomous driving with large language models," in Proceedings of the IEEE/CVF Winter Conference on Applications of Computer Vision, pp. 910-919, 2024.
[25] Y. Zhang, H. Goel, P. Li, M. Damani, S. Chinchali, and G. Sartoretti, "Coordlight: Learning decentralized coordination for network-wide traffic signal control," IEEE Transactions on Intelligent Transportation Systems, 2025.
[26] J. Lin, Y. Zhu, L. Liu, Y. Liu, G. Li, and L. Lin, "Denselight: Efficient control for large-scale traffic signals with dense feedback," arXiv preprint arXiv:2306.07553, 2023.
[27] Y. Wang, T. Xu, X. Niu, C. Tan, E. Chen, and H. Xiong, "Stmarl: A spatio-temporal multi-agent reinforcement learning approach for cooperative traffic light control," IEEE Transactions on Mobile Computing, vol. 21, no. 6, pp. 2228-2242, 2020.
[28] F.-X. Devailly, D. Larocque, and L. Charlin, "Ig-rl: Inductive graph reinforcement learning for massive-scale traffic signal control," IEEE Transactions on Intelligent Transportation Systems, vol. 23, no. 7, pp. 7496-7507, 2021.
[29] Z. Zeng, "Graphlight: Graph-based reinforcement learning for traffic signal control," in 2021 ieee 6th international conference on computer and communication systems (icccs), pp. 645-650, IEEE, 2021.
[30] L. Wu, M. Wang, D. Wu, and J. Wu, "Dynstgat: Dynamic spatialtemporal graph attention network for traffic signal control," in Proceedings of the 30th ACM international conference on information \& knowledge management, pp. 2150-2159, 2021.
[31] F. Mao, Z. Li, Y. Lin, and L. Li, "Mastering arterial traffic signal control with multi-agent attention-based soft actor-critic model," IEEE Transactions on Intelligent Transportation Systems, vol. 24, no. 3, pp. 3129-3144, 2022.
[32] X. Chen, G. Xiong, Y. Lv, Y. Chen, B. Song, and F.-Y. Wang, "A collaborative communication-qmix approach for large-scale networked traffic signal control," in 2021 IEEE International Intelligent Transportation Systems Conference (ITSC), pp. 3450-3455, IEEE, 2021.
$[33]$ B. Zhou, Q. Zhou, S. Hu, D. Ma, S. Jin, and D.-H. Lee, "Cooperative traffic signal control using a distributed agent-based deep reinforcement learning with incentive communication," IEEE Transactions on Intelligent Transportation Systems, 2024.
[34] M. Wang, X. Xiong, Y. Kan, C. Xu, and M.-O. Pun, "Unitsa: A universal reinforcement learning framework for v2x traffic signal control," IEEE Transactions on Vehicular Technology, 2024.
[35] Y. Zhang, P. Li, M. Fan, and G. Sartoretti, "Heterolight: A general and efficient learning approach for heterogeneous traffic signal control," in 2024 IEEE/RSJ International Conference on Intelligent Robots and Systems (IROS), IEEE, 2024.
[36] S. Qiao and J. Wu, "Hol-light: A holistic framework for efficient and dynamic traffic signal management," in Proceedings of the 33rd ACM International Conference on Information and Knowledge Management, pp. 3984-3988, 2024.
[37] M. Wang, L. Wu, M. Li, D. Wu, X. Shi, and C. Ma, "Meta-learning based spatial-temporal graph attention network for traffic signal control," Knowledge-based systems, vol. 250, p. 109166, 2022.
[38] J. Lu, J. Ruan, H. Jiang, Z. Li, H. Mao, and R. Zhao, "Dualight: Enhancing traffic signal control by leveraging scenario-specific and scenario-shared knowledge," arXiv preprint arXiv:2312.14532, 2023.
[39] H. Zhang, C. Liu, W. Zhang, G. Zheng, and Y. Yu, "Generalight: Improving environment generalization of traffic signal control via meta reinforcement learning," in Proceedings of the 29th ACM international conference on information \& knowledge management, pp. 1783-1792, 2020.
[40] H. Jiang, Z. Li, H. Wei, X. Xiong, J. Ruan, J. Lu, H. Mao, and R. Zhao, "X-light: Cross-city traffic signal control using transformer on transformer as meta multi-agent reinforcement learner," arXiv preprint arXiv:2404.12090, 2024.
[41] D. Driess, F. Xia, M. S. Sajjadi, C. Lynch, A. Chowdhery, B. Ichter, A. Wahid, J. Tompson, Q. Vuong, T. Yu, et al., "Palm-e: An embodied multimodal language model," arXiv preprint arXiv:2303.03378, 2023.
[42] L. Da, K. Liou, T. Chen, X. Zhou, X. Luo, Y. Yang, and H. Wei, "Open-ti: Open traffic intelligence with augmented language model," International Journal of Machine Learning and Cybernetics, pp. 1-26, 2024.
[43] J. Wang, E. Shi, H. Hu, C. Ma, Y. Liu, X. Wang, Y. Yao, X. Liu, B. Ge, and S. Zhang, "Large language models for robotics: Opportunities, challenges, and perspectives," Journal of Automation and Intelligence, vol. 4, no. 1, pp. 52-64, 2025.
[44] C. Sun, S. Huang, and D. Pompili, "Llm-based multi-agent reinforcement learning: Current and future directions," arXiv preprint arXiv:2405.11106, 2024.
[45] Z. Zhou, B. Hu, C. Zhao, P. Zhang, and B. Liu, "Large language model as a policy teacher for training reinforcement learning agents," arXiv preprint arXiv:2311.13373, 2023.
[46] C. Xu, J. Liu, S. Fang, Y. Cui, D. Chen, P. Hang, and J. Sun, "Telldrive: Enhancing autonomous driving with teacher 1lm-guided deep reinforcement learning," arXiv preprint arXiv:2502.01387, 2025.
[47] N. Baumann, C. Hu, P. Sivasothilingam, H. Qin, L. Xie, M. Magno, and L. Benini, "Enhancing autonomous driving systems with on-board deployed large language models," arXiv preprint arXiv:2504.11514, 2025.
[48] J. Liu, C. Xu, P. Hang, J. Sun, M. Ding, W. Zhan, and M. Tomizuka, "Language-driven policy distillation for cooperative driving in multiagent reinforcement learning," IEEE Robotics and Automation Letters, 2025.
[49] S. Fang, J. Liu, M. Ding, Y. Cui, C. Lv, P. Hang, and J. Sun, "Towards interactive and learnable cooperative driving automation: a large language model-driven decision-making framework," IEEE Transactions on Vehicular Technology, 2025.
[50] S. Hu, Z. Fang, Z. Fang, Y. Deng, X. Chen, and Y. Fang, "Agentscodriver: Large language model empowered collaborative driving with lifelong learning," arXiv preprint arXiv:2404.06345, 2024.
[51] X. Xu, M. Li, C. Tao, T. Shen, R. Cheng, J. Li, C. Xu, D. Tao, and T. Zhou, "A survey on knowledge distillation of large language models," arXiv preprint arXiv:2402.13116, 2024.
[52] C. Yang, Y. Zhu, W. Lu, Y. Wang, Q. Chen, C. Gao, B. Yan, and Y. Chen, "Survey on knowledge distillation for large language models: methods, evaluation, and application," ACM Transactions on Intelligent Systems and Technology, 2024.
[53] F. Di Palo, P. Singhi, and B. Fadlallah, "Performance-guided 1 lm knowledge distillation for efficient text classification at scale," arXiv preprint arXiv:2411.05045, 2024.
[54] S. Tan, W. L. Tam, Y. Wang, W. Gong, Y. Yang, H. Tang, K. He, J. Liu, J. Wang, S. Zhao, et al., "Gkd: A general knowledge distillation framework for large-scale pre-trained language model," arXiv preprint arXiv:2306.06629, 2023.
[55] S. Lai, Z. Xu, W. Zhang, H. Liu, and H. Xiong, "Large language models as traffic signal control agents: Capacity and opportunity," arXiv preprint arXiv:2312.16044, 2023.
[56] M. Wang, A. Pang, Y. Kan, M.-O. Pun, C. S. Chen, and B. Huang, "Llm-assisted light: Leveraging large language model capabilities for human-mimetic traffic signal control in complex urban environments," arXiv preprint arXiv:2403.08337, 2024.
[57] L. Da, M. Gao, H. Mei, and H. Wei, "Prompt to transfer: Sim-to-real transfer for traffic signal control with prompt learning," in Proceedings of the AAAI Conference on Artificial Intelligence, vol. 38, pp. 82-90, 2024.
[58] Y. Tang, X. Dai, and Y. Lv, "Large language model-assisted arterial traffic signal control," IEEE Journal of Radio Frequency Identification, 2024.
[59] F. A. Oliehoek, C. Amato, et al., A concise introduction to decentralized POMDPs, vol. 1. Springer, 2016.
[60] J. Chung, C. Gulcehre, K. Cho, and Y. Bengio, "Empirical evaluation of gated recurrent neural networks on sequence modeling," arXiv preprint arXiv:1412.3555, 2014.
[61] A. Vaswani, N. Shazeer, N. Parmar, J. Uszkoreit, L. Jones, A. N. Gomez, Ł. Kaiser, and I. Polosukhin, "Attention is all you need," Advances in neural information processing systems, vol. 30, 2017.
[62] M. Günther, J. Ong, I. Mohr, A. Abdessalem, T. Abel, M. K. Akram, S. Guzman, G. Mastrapas, S. Sturua, B. Wang, et al., "Jina embeddings 2: 8192-token general-purpose text embeddings for long documents," arXiv preprint arXiv:2310.19923, 2023.
[63] D. P. Kingma and M. Welling, "Auto-encoding variational bayes," arXiv preprint arXiv:1312.6114, 2013.
[64] J. Schulman, F. Wolski, P. Dhariwal, A. Radford, and O. Klimov, "Proximal policy optimization algorithms," arXiv preprint arXiv:1707.06347, 2017.
[65] J. Schulman, P. Moritz, S. Levine, M. Jordan, and P. Abbeel, "Highdimensional continuous control using generalized advantage estimation," arXiv preprint arXiv:1506.02438, 2015.
[66] P. A. Lopez, M. Behrisch, L. Bieker-Walz, J. Erdmann, Y.-P. Flötteröd, R. Hilbrich, L. Lücken, J. Rummel, P. Wagner, and E. Wießner, "Microscopic traffic simulation using sumo," in The 21st IEEE International Conference on Intelligent Transportation Systems, IEEE, 2018.

[67] R. P. Roess, E. S. Prassas, and W. R. McShane, Traffic engineering. Pearson/Prentice Hall, 2004.
[68] A. Kouvelas, J. Lioris, S. A. Fayazi, and P. Varaiya, "Maximum pressure controller for stabilizing queues in signalized arterial networks," Transportation Research Record, vol. 2421, no. 1, pp. 133-141, 2014.
[69] H. Touvron, L. Martin, K. Stone, P. Albert, A. Almahairi, Y. Babaei, N. Bashlykov, S. Batra, P. Bhargava, S. Bhosale, et al., "Llama 2: Open foundation and fine-tuned chat models," arXiv preprint arXiv:2307.09288, 2023.
[70] S. Xiao, Z. Liu, P. Zhang, and N. Muennighoff, "C-pack: Packaged resources to advance general chinese embedding," 2023.
[71] L. Van der Maaten and G. Hinton, "Visualizing data using t-sne.," Journal of machine learning research, vol. 9, no. 11, 2008.
[72] P. J. Rousseeuw, "Silhouettes: a graphical aid to the interpretation and validation of cluster analysis," Journal of computational and applied mathematics, vol. 20, pp. 53-65, 1987.
[73] C. Packer, K. Gao, J. Kos, P. Krähenbühl, V. Koltun, and D. Song, "Assessing generalization in deep reinforcement learning," arXiv preprint arXiv:1810.12282, 2018.

[^0]:    This work is supported by A*STAR, CISCO Systems (USA) Pte. Ltd and National University of Singapore under its Cisco-NUS Accelerated Digital Economy Corporate Laboratory (Award I21001E0002). (Corresponding author: Mingfeng Fan).

    Yifeng Zhang, Peizhuo Li, Mingfeng Fan, and Guillaume Sartoretti are with the Department of Mechanical Engineering, National University of Singapore (E-mail: yifeng @u.nus.edu, e0376963 @ u.nus.edu, e1192634 @ u.nus.edu, ming.fan@nus.edu.sg, guillaume.sartoretti@nus.edu.sg)

[^1]:    ${ }^{1}$ https://huggingface.co/jinaai/jina-embeddings-v2-small-en

[^2]:    ${ }^{2}$ https://huggingface.co/BAAI/bge-small-en

