# Explainable Reinforcement Learning for Adaptive Traffic Signal Control 

Dickens Kwesiga, Nishu Choudhary, Angshuman Guin, and Michael Hunter


#### Abstract

Model-free Reinforcement Learning (RL) has emerged as a powerful paradigm for adaptive traffic signal control. This is partly because state-of-the-art RL agents can directly interact with traffic simulation environments to learn highly complex, non-linear traffic control policies without relying on complex predictive models. However, in safety-critical infrastructure like traffic control, the opaque, black-box nature of deep RL models poses challenges for transportation agency acceptance, regulatory compliance, operational trust, troubleshooting, and fine-tuning by traffic engineers. To bridge this gap between high-performance optimization and human-comprehensible interpretability, this effort introduces a novel, explainable entitycentric RL framework for safe and transparent traffic signal control. Rather than processing traffic states through monolithic, flat vectors, the proposed architecture disaggregates real-time intersection observations into distinct, high-dimensional lane entities (acting as Queries) and phase temporal configurations (acting as Keys and Values) to inherently preserve the structural topology and geometric configurations of the intersection. Relational dependencies and inter-lane conflicts are dynamically extracted via a dual-stage attention network featuring sequential multi-head cross-attention and self-attention blocks. This design yields a realtime affinity matrix that quantifies the direct influence of signal phases on specific approach volumes and queues, providing full visual and analytical interpretability. To ensure strict operational reliability, a deterministic action-masking interface is integrated directly into the Proximal Policy Optimization (PPO) pipeline, explicitly blocking invalid phase transitions to guarantee absolute compliance with established signal timing norms and safety constraints. Evaluated in a microscopic simulation environment under diverse traffic demands, the framework matches or outperforms state-of-the-art baselines in delay minimization. More importantly, the emergent attention weights align precisely with established traffic engineering principles, tracking queue clearance and coordinated phase transitions, offering an auditable, trust-enabling, and deployable architecture for next-generation adaptive traffic control systems.


Index Terms-Adaptive traffic signal control, explainable reinforcement learning, attention mechanism, entity embedding, action masking.

## I. Introduction

Model-free Reinforcement Learning (RL) has emerged as a powerful paradigm for adaptive traffic signal control. By interacting directly with microscopic traffic simulation environments, state-of-the-art RL agents can learn highly complex, non-linear optimization policies without relying on complex predictive models. These frameworks map real-time traffic observations directly to optimal signaling decisions,

[^0]consistently demonstrating superior performance over conventional actuated and fixed-time controllers in simulated environments.

Despite the demonstrated successes of RL-based traffic signal controllers in literature, the opaque, black-box nature of deep RL models poses challenges for transportation agency acceptance, operational trust, troubleshooting, and fine-tuning by traffic engineers. Previous deep RL models produce control actions without exposing the underlying causal logic or structural justifications behind their decisions. In safety-critical infrastructure such as traffic control, the absence of explainability introduces significant barriers to deployment, including challenges in regulatory compliance and operational trust. Additionally, black-box models offer no structural diagnostics to distinguish between anomalous sensor inputs, hardware failures and poor policy inference limiting the ability of traffic engineering teams to easily troubleshoot. Furthermore, RL algorithms with obscured internal logic make it impossible for engineers to fine-tune or inject domain knowledge into the control process. There is a clear need for an interpretable, structurally organized RL framework that bridges the gap between high-performance deep optimization and humancomprehensible explainability.

This paper introduces an explainable, entity-centric RL framework designed specifically for safe and transparent traffic signal control. By shifting from flat vector spaces to a decoupled, high-dimensional entity representation, the proposed architecture reveals the underlying dependencies between traffic movements and signal phases that drive control decisions.

The primary contributions of this effort are as follows:

1) Topology-Preserving Entity Embedding: The study proposes an architectural decomposition that isolates raw intersection metrics into individual lane entities (Queries) and phase status elements (Keys/Values), mapping them into a shared high-dimensional latent space to inherently preserve the spatial configuration and spatial topology of the intersection.
2) Hierarchical Relational Attention Mechanism: A dualstage attention architecture combining multi-head crossattention and multi-head self-attention is introduced to model interactions between lanes and signal phases, as well as inter-lane dependencies. This structure provides fully explainable matrices that quantify the direct influence of each signal phase on individual approach lanes, illuminating the model's internal decision-making logic in real time.
3) Constrained Action Masking Interface: To bridge the gap between stochastic policy exploration and deterministic

field safety, the formulated architecture integrates an analytical action-masking layer directly into the RL policy pipeline. This interface mathematically blocks invalid phase transitions, guaranteeing absolute compliance with established signal timing constraints.
4) Empirical Validation and Explainability Assessment: Utilizing the Simulation of Urban MObility (SUMO) environment, the proposed approach demonstrates improved performance in delay reduction compared to baseline methods, while providing interpretable attention visualizations that align with observed traffic phenomena such as queue formation, phase transitions, and spillback mitigation.

## II. RELATED STUDIES

## A. RL for Traffic Signal Control

A substantial body of recent work has focused on developing RL-based adaptive signal control systems [1]-[18]. The appeal of RL-based signal control lies in the model free nature of state-of-the-art RL algorithms. Unlike the current field deployed adaptive signal control systems, model free RL-based adaptive signal control systems do not rely on state predictive models, making them more computationally efficient for realtime implementation. In simulated environments, RL-based has shown superior performance to the state-of-practice fixed time and actuated signal control systems.

Early research efforts largely focused on isolated intersection control, formulating single RL agents trained in microscopic traffic simulation to optimize signal timings at individual intersections [13], [19]-[27]. Several studies propose algorithms based on the deep Q-network (DQN) framework and its extensions [8], [9], [13], [21], [24], [25], [27]-[30] while others propose algorithms based on policy-based methods including actor-critic and its variations such as advantage actor-critic (A2C), deep deterministic policy gradient (DDPG), and proximal policy optimization (PPO) [19], [22], [31], [32].

More recent efforts have focused on extending single agent RL-based signal control to multi agent reinforcement learning (MARL)-based signal control with a single agent controlling each intersection and cooperating with the adjacent intersection agents to generate a coordinated signal timing plan [1], [2], [5]-[7], [10], [11], [14]-[16], [33]-[36]. Several efforts adopt the centralized training and decentralized execution (CTDE) paradigm of MARL which allows implicit communication between the agents during training. Some of these efforts enhance the implicit communication inherent in CTDE with explicit communication modules to exchange observation and action histories across agents [6], [11], [18]. Some studies especially for network level signal control have formulated graph based RL [1], [4], [7], [10]. Graph based RL allows information sharing between neighboring agents through graph neural networks.

## B. Explainable RL for Traffic Signal Control

Recent work has begun to address the interpretability limitations of RL-based traffic signal control. Luo, et al. [37] proposed an interpretable influence mechanism based on efficient hinging hyperplanes neural networks, which leverages ANOVA decomposition to quantify the contribution of individual traffic features and their interactions. This approach enables explicit estimation of feature importance and provides an interpretation of spatiotemporal dependencies among intersections. However, while the method offers strong analytical interpretability, it lacks the intuitive and visual explainability and do not explicitly capture structured relationships between traffic movements and signal phases.

Hu, et al. [38] proposed an explainable RL framework that integrates an attention-based deep Q-network to model vehicle-level interactions and prioritize critical vehicles in decision-making. The study directly encodes individual vehicle attributes, enabling more fine-grained control and improved transparency through attention visualization and counterfactual analysis. Experimental results demonstrated significant improvements in travel time and queue reduction compared to conventional and RL-based baselines, while also providing interpretable insights into the learned control policies. Despite these advances, the reliance on vehicle-level representations introduces challenges in scalability and compatibility with commonly available traffic sensing infrastructure, which is typically aggregated at the lane or movement level. Furthermore, the use of value-based methods limits flexibility in handling complex action spaces and temporal dependencies.

## C. Attention Mechanisms for Explainability

Originally introduced by Bahdanau et al. [39] to overcome the information bottleneck in machine translation, the attention mechanism was designed to dynamically map dependencies between input and output sequences. Subsequent architectural integrations specifically combining scaled dot-product attention with residual connections [40], positional encodings, and layer normalization [41] culminated in the Transformer architecture developed by Vaswani et al. [42]. Beyond its foundational dominance in natural language processing (NLP), the Transformer framework has become ubiquitous across diverse machine learning domains, including computer vision [43], structural biology [44], and molecular design [45].

In addition to driving state-of-the-art predictive performance, attention weights are increasingly leveraged as an intrinsic layer of model interpretability. Because these weights provide a quantifiable distribution of a model's focus across spatial or temporal inputs, they offer a window into the otherwise opaque decision-making processes of deep architectures. This explainability aspect has been utilized across several fields, including medical diagnostic coding using reverse-time dual attention mechanisms [46], [47], and image captioning, where spatial attention heatmaps are superimposed to visualize the exact pixel regions driving textual outputs [48].

Crucially, this interpretive capacity has extended into explainable RL. In safety-critical systems, attention-augmented agents can map internal policies directly back to observable environmental states [49].

## III. Problem Formulation

This section presents the formulation of the proposed attention-based RL framework for traffic signal control. The problem is formulated as a semi-Markov decision process (SMDP) to account for the event-driven nature of signal control, where actions are executed over variable time intervals. To enable structured decision-making and interpretability, the traffic environment is represented using an entity-based state formulation that explicitly captures lane-level traffic conditions and signal phase information. These entities are processed through attention mechanisms to model interactions between traffic demand and control actions.

A high-level overview of the proposed formulation and architecture is illustrated in Fig. 1. The key components of the formulation, including state representation, attention mechanism, action space, reward definition, and policy structure, are described in the following subsections.

## A. State Space Definition

To effectively capture the real-time intersection dynamics and structural topologies, the state space is modeled using an entity-centric representation rather than a flat, monolithic vector. At each decision time-step $t$, the global state vector $s_{t} \in \mathbb{R}^{d}$, aggregates traffic state $s_{t}^{\text {lane }}$ and signal state $s_{t}^{\text {phase }}$ :

$$
s_{t}=\left[s_{t}^{\text {lane }} \| s_{t}^{\text {phase }}\right]
$$

where $\|$ denotes the concatenation operator and $d=N_{l}+$ $N_{p}$ represents the total dimensionality composed of $N_{l}$ lane entities and $N_{p}$ phase entities.

1) State Input Space Decomposition: The state vector is cleanly partitioned into two distinct functional categories:
- Traffic/Lane Elements (Queries): The vector $s_{t}^{\text {lane }}=$ $\left[v_{t}^{1}, v_{t}^{2}, \ldots, v_{t}^{N_{l}}\right] \in \mathbb{R}^{N_{l}}$ captures the intersection traffic demand. Each element $v_{t}^{i}$ represents the vehicle count for lane entity $i$. Within the relational learning mechanism, these elements serve as Queries $(Q)$, prompting the policy to evaluate per-lane demand distribution against signal phasing and green time allocation.
- Signal State Elements (Keys/Values): The vector $s_{t}^{\text {phase }}=\left[g_{t}^{1}, g_{t}^{2}, \ldots, g_{t}^{N_{p}}\right] \in \mathbb{R}^{N_{p}}$ represents the temporal state of the traffic signal controller. Each element $g_{t}^{i}$ tracks the green duration of phase $i$. These elements serve as Keys $(K)$ and Values $(V)$, providing the contextual grid that bounds the traffic/vehicle metrics.
2) Disaggregated High-Dimensional Entity Embedding: Because the global state vector $s_{t}$ aggregates raw features across disparate traffic components (per lane vehicle counts vs. phase durations), feeding a flat vector directly into standard neural layers risks obfuscating the spatial and functional relationships unique to each lane and phase. To preserve structural topology, $s_{t}$ is decomposed into separate, distinct entity representations and map them into a shared highdimensional space $\mathbb{R}^{d_{e}}$, where $d_{e}$ is the embedding dimension.

Let $X_{l, i} \in \mathbb{R}^{1}$ represent the raw feature scalar (vehicle count $\left.v_{t}^{i}\right)$ of lane i and let $X_{p, j} \in \mathbb{R}^{1}$ represent the raw feature scalar (green duration $g_{t}^{j}$ ) of phase j. Using parameterized, entityspecific mapping layers (implemented via specialized dense layers with a Rectified Linear Unit activation), each individual entity is projected into the latent space:

$$
\begin{gathered}
\mathbf{h}_{i}^{\text {lane }}=\operatorname{ReLU}\left(\mathbf{W}_{i}^{\text {lane }} X_{l, i}+b_{i}^{\text {lane }}\right) \in \mathbb{R}^{d_{e}} \\
\mathbf{h}_{j}^{\text {phase }}=\operatorname{ReLU}\left(\mathbf{W}_{j}^{\text {phase }} X_{p, j}+b_{j}^{\text {phase }}\right) \in \mathbb{R}^{d_{e}}
\end{gathered}
$$

where $\mathbf{W}_{i}^{\text {lane }}, \mathbf{W}_{j}^{\text {phase }}$ represent the trainable projection matrices, and $b_{i}^{\text {lane }}, b_{j}^{\text {phase }}$ denote their respective bias vectors.

Following individual projections, the high-dimensional representations are stacked along a new entity dimension to produce the final structured matrices passed to the attention heads:

$$
\begin{aligned}
H^{\text {lane }} & =\left[\begin{array}{ccc}
- & h_{1}^{\text {lane }} & - \\
& \vdots & \\
- & h_{N_{l}}^{\text {lane }} & -
\end{array}\right] \in \mathbb{R}^{N_{l} \times d_{e}} \\
H^{\text {phase }} & =\left[\begin{array}{ccc}
- & h_{1}^{\text {phase }} & - \\
& \vdots & \\
- & h_{N_{p}}^{\text {phase }} & -
\end{array}\right] \in \mathbb{R}^{N_{p} \times d_{e}}
\end{aligned}
$$

By decoupling the entities in this manner, $H^{\text {lane }}$ operates strictly as an array of structured Queries, while $H^{\text {phase }}$ operates as Keys and Values. This guarantees that the subsequent cross-attention layer computes an explicit affinity matrix capturing the exact relational weight between every single approach lane and every traffic phase configuration.

## B. Relational Representational Learning Via Hierarchical Attention

To extract structural dependencies between lanes and phases without assuming a fixed geometric intersection layout, the high-dimensional entity matrices $H^{\text {lane }}$ and $H^{\text {phase }}$ are passed through a hierarchical attention network. This pipeline explicitly models directed lane-to-phase dependencies followed by localized lane-to-lane interactions.

1) Multi-Head Cross-Attention (Lanes - Phase): The first stage establishes contextual relationships between the traffic demand on individual lanes and the operating configurations of the traffic phases. The lane embedding matrix $H^{\text {lane }}$ is projected to form the Queries (Q) while the phase embedding matrix $H^{\text {phase }}$ is projected to form the Keys (K) and Values (V):

$$
Q=H^{\text {lane }} W_{Q}, \quad K=H^{\text {phase }} W_{K}, \quad V=H^{\text {phase }} W_{V}
$$

where $W_{Q}, W_{K}, W_{V} \in \mathbb{R}^{d_{e} X d_{e}}$ are trainable projection matrices. The cross-attention output matrix $Z_{1}$ is computed using a scaled dot-product formulation:

$$
Z_{1}=\operatorname{Attention}(Q, K, V)=\operatorname{softmax}\left(\frac{Q K^{T}}{\sqrt{d_{e}}}\right) V
$$

The intermediate attention weight matrix produced by this block will be used to generate attention maps for explain ability. The cross attention $A_{\text {cross }}$ acts as a verifiable record of agent's reasoning. It mathematically represents the exact

![](https://cdn.mathpix.com/cropped/ec00e70d-6f20-4a5c-a965-49c1bb509762-04.jpg?height=1076&width=1785&top_left_y=208&top_left_x=170)
Fig. 1: Overview of the proposed attention-based RL architecture for traffic signal control.

relational importance assigned to every individual lane relative to each available green signal combination.

$$
A_{\text {cross }}=\operatorname{softmax}\left(\frac{Q K^{T}}{\sqrt{d_{e}}}\right) \in \mathbb{R}^{N_{l} \times N_{p}}
$$

To stabilize training gradients and mitigate information loss, a residual connection followed by layer normalization is applied to generate the first intermediate latent state $H_{1}$ :

$$
H_{1}=\operatorname{LayerNorm}\left(H^{\text {lane }}+Z_{1}\right) \in \mathbb{R}^{N_{l} \times d_{e}}
$$

2) Multi-Head Self-Attention (Lane - Lane interactions): While cross-attention captures lane-to-phase dynamics, lanes approaching an intersection also experience inter-lane dependencies (e.g., merging conflicts or queue spillbacks). To capture these localized conflicts, $H_{1}$ is passed through a multihead self-attention layer where queries, keys, and values are derived entirely from the updated lane representations:

$$
Z_{2}=\operatorname{softmax}\left(\frac{H_{1} H_{1}^{T}}{\sqrt{d_{e}}}\right) H_{1}
$$

A second residual connection and layer normalization step are executed to form the interactive lane representation matrix $H_{2}$

$$
H_{2}=\operatorname{LayerNorm}\left(H_{1}+Z_{2}\right) \in \mathbb{R}^{N_{l} \times d_{e}}
$$

3) Global Representation and Layer Normalization: Prior to generating the final policy distribution, the latent matrix undergoes an additional layer normalization step to ensure numerical stability against extreme variations in traffic patterns:

$$
\widehat{H}=\text { LayerNorm }\left(H_{2}\right) \in \mathbb{R}^{N_{l} \times d_{e}}
$$

Finally, a vectorization operator $(\odot)$ flattens the structured entity matrix across its lane and latent dimensions. This generates a compact, global feature vector $Z_{t}$ capturing the comprehensive structural and traffic state of the intersection:

$$
Z_{t}=\operatorname{vec}(\widehat{H}) \in \mathbb{R}^{N_{l} \cdot d_{e}}
$$

This unified representation $Z_{t}$ encapsulates both traffic demand distributions and signal timing context, serving as the direct input for the downstream action-masking and stochastic policy layers.

## C. Safety Constrained Action Space

In this formulation, action is defined based on the NEMA dual ring-barrier diagram shown in Fig. 2 A discrete set of eight actions (0-7) is defined with each action corresponding to a pair of compatible phases, one from each ring. Actions 0 to 7 correspond to phase combinations (1,5), (1,6), (2,5), (2,6), (3,7), (3,8), (4,7), (4,8). Because of the constraints of minimum green, yellow and red clearance intervals and double barrier crossing requirements, not all the eight actions are available for selection at every decision point. At every decision step t, the algorithm evaluates the valid action set $A_{t}^{\text {valid }} \subset A$ as a

| 1—↑ | ⟵ 2 | □ 3 | $\downarrow^{4}$ |
| :--- | :--- | :--- | :--- |
| ✓ 5 | 6 ⟶ | ${ }^{7}$ → | $\uparrow_{8}$ |

Fig. 2: Ring-barrier diagram

function of active phase, committed phase and elapsed phase duration.

The raw policy network processes the geometric feature vector $Z_{t}$ to output policy logits $f_{\theta}\left(Z_{t}\right) \in \mathbb{R}^{N_{\text {actions }}}$. The outputs are filtered by a deterministic safety mask $m_{t} \in \mathbb{R}^{|A|}$. This mask encodes structural traffic rules including minimum green, yellow, and red clearances, and NEMA dual-ring barrier constraints at runtime:

$$
m_{t}(a)= \begin{cases}0, & \text { if } a \in A_{t}^{\text {valid }} \\ -\infty, & \text { if } a \notin A_{t}^{\text {valid }}\end{cases}
$$

To explicitly eliminate the probability of selecting an invalid and unsafe phase change, the mask vector $m_{t}$ is added directly to the raw network logits. This penalizes invalid choices prior to normal distribution scaling:

$$
\begin{aligned}
\tilde{\pi}\left(a \mid s_{t}\right) & =\operatorname{softmax}\left(f_{\theta}\left(Z_{t}\right)+m_{t}\right) \\
& =\frac{\exp \left(l_{t}(a)+m_{t}(a)\right)}{\sum_{j \in A} \exp \left(l_{t}\left(a_{j}\right)+m_{t}(j)\right)}
\end{aligned}
$$

By setting the logits of invalid movements to $-\infty$, their resulting exponentiated values evaluate cleanly to zero, ensuring that the filtered distribution $\widetilde{\pi}\left(a \mid s_{t}\right)$ assigns zero selection probability to any phase that violates ring-barrier safety constraints. The policy probability $\pi_{\theta}\left(a_{t} \mid s_{t}\right)$ maps directly to the valid action space:

$$
\pi_{\theta}\left(a_{t} \mid s_{t}\right)=\tilde{\pi}\left(a_{t} \mid s_{t}\right)
$$

The actual discrete action $a_{t}$ selected for implementation is sampled directly from this distribution:

$$
a_{t} \sim \pi_{\theta}\left(\cdot \mid s_{t}\right)
$$

This action dictates the next phase configuration or phase extension step to apply over the subsequent control interval, combining high-dimensional representation learning with strict operational guardrails.

## D. Reward Definition

To optimize the efficiency of the intersection, the objective of the RL is to minimize cumulative vehicular delay. The reward function $r_{t}$ at any decision step t is formulated as the negative sum of normalized delays experienced by all active vehicles across the monitored approach lanes:

$$
r_{t}=-\sum_{l \in N_{l}} \sum_{v \in V_{l}(t)} \frac{d_{v}(t)}{D}
$$

where $d_{v}$ is delay for individual vehicle v for all vehicles $V_{l}$ on lane 1 at a time t. D is the normalization scaling factor. The individual vehicle delay $d_{v}(t)$ is calculated analytically as the difference between the total time spent by vehicle $v$ in the network and its theoretical free-flow travel time

## E. Proximal Policy Optimization Formulation

The relational feature vector $Z_{t}$ and filtered distribution $\pi_{\theta}\left(a_{t} \mid s_{t}\right)$ are optimized using Proximal Policy Optimization (PPO), a policy gradient variant formulated by [39] that stabilizes training by constraining policy updates via an analytical clipping mechanism. The agent is structured as an Actor-Critic architecture, updating a parameterized policy network $\pi_{\theta}$ and a state-value function $V_{\vartheta}$.

## F. Generalized Advantage Estimation (GAE)

To minimize variance during trajectory evaluation, the generalized advantage estimator $\tilde{A}_{t}$ is computed via temporal difference errors $\delta_{t}^{V}$ across a discounted reverse-accumulation buffer:

$$
\begin{gathered}
\delta_{t}^{V}=r_{t}+\gamma V_{\vartheta}\left(s_{t+1}\right)\left(1-d_{t}\right)-V_{\vartheta}\left(s_{t}\right) \\
\tilde{A}_{t}=\sum_{k=0}^{T-t-1}(\gamma \lambda)^{k} \delta_{t+k}^{V}, \quad \tilde{A}_{t}^{\text {norm }}=\frac{\tilde{A}_{t}-\mu_{\tilde{A}}}{\sigma_{\tilde{A}}+\epsilon}
\end{gathered}
$$

where $r_{t}$ is the reward, $\gamma$ is the discount factor, $\lambda$ is the GAE trace decay hyperparameter, and $d_{t}$ is the terminal indicator.

## G. Clipped Surrogate Policy Objective

To prevent extreme policy updates that disrupt the delicate attention mappings, PPO enforces a probability ratio constraint. Let $\rho_{t}(\theta)$ define the relative probability tracking parameter between the updated policy $\pi_{\theta}$ and the old policy $\pi_{\theta_{\text {old }}}$ used to collect transitions:

$$
\rho_{t}(\theta)=\frac{\pi_{\theta}\left(a_{t} \mid s_{t}\right)}{\pi_{\theta_{\text {old }}}\left(a_{t} \mid s_{t}\right)}
$$

The surrogate policy objective function minimizes a conservative lower bound, clipping the ratio if it moves outside an acceptable trust region governed by hyperparameter $\epsilon_{\text {clip }}$ :

$$
\begin{aligned}
\mathcal{L}^{\mathrm{CLIP}}(\theta)=\hat{\mathbb{E}}_{t}[ & \min \left(\rho_{t}(\theta) \hat{A}_{t}^{\text {norm }},\right. \\
& \left.\left.\operatorname{clip}\left(\rho_{t}(\theta), 1-\epsilon_{\text {clip }}, 1+\epsilon_{\text {clip }}\right) \hat{A}_{t}^{\text {norm }}\right)\right]
\end{aligned}
$$

To maintain policy diversity and prevent premature convergence to a singular signal sequence, an entropy regularization term $\mathcal{H}\left(\pi_{\theta}\left(\cdot \mid s_{t}\right)\right)$ is introduced with an allocation coefficient $c_{2}$ :

$$
\mathcal{L}^{\text {actor }}(\theta)=\mathcal{L}^{\mathrm{CLIP}}(\theta)+c_{2} \hat{\mathbb{E}}_{t}\left[\mathcal{H}\left(\pi_{\theta}\left(\cdot \mid s_{t}\right)\right)\right]
$$

## IV. Model training

## A. Network Model

The model is trained for a single intersection network illustrated in Fig. 3. The network consists of a four-leg signalized intersection with a major street (east-west) and a minor street (north-south). The main street is configured with two through lanes in each direction and a short exclusive left-turn pocket, while the side street consists of one through lane in each direction with a short left-turn pocket.

![](https://cdn.mathpix.com/cropped/ec00e70d-6f20-4a5c-a965-49c1bb509762-06.jpg?height=857&width=857&top_left_y=191&top_left_x=183)
Fig. 3: Schematic representation of the simulated intersection geometry

The model is trained on three distinct demand patterns (A, B, C) as shown in Table I. These volume patterns are selected to be significantly different from one another, as quantified using the structural similarity index formulated by Wang, et al. [51]. Exposing the model to diverse traffic demand conditions is expected to improve its robustness and ability to generalize to unseen volumes.

TABLE I: O-D Patterns Used to Train the Model
| O-D Pattern | EBL | EBT | WBL | WBT | NBL | NBT | SBL | SBT |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| A | 171 | 1440 | 171 | 1440 | 157 | 270 | 257 | 270 |
| B | 250 | 1440 | 150 | 900 | 50 | 400 | 257 | 270 |
| C | 150 | 900 | 250 | 1440 | 257 | 270 | 50 | 400 |


B. Model Interaction with Simulation Environment and Updating Network parameters

1) Distributed Simulation Environments: Simulation of urban MObility (SUMO) is selected as the simulation environment [52]. The model is trained in distributed simulation environments. As detailed in Algorithm 1, training occurs over E episodes across N independent SUMO simulation environments running in parallel. At the beginning of an episode, each environment $i$ initializes its local simulation instance and constructs an empty trajectory storage buffer $B_{i}$. Over the simulation horizon $T$, step-by-step state tracking and control execution are offloaded to the event-driven routine described in Algorithm 2.

Once the trajectories are collected, the sample buffers are combined into an aggregated dataset $D=\bigcup_{i=1}^{N} B_{i}$. GAE is then performed to calculate the target returns $R_{t}$ and standardized advantages $\widetilde{A}_{t}$ ensuring low-variance gradient trajectories during optimization updates.

```
Algorithm 1 Multi-Environment PPO Training
Require: Number of environments \(N\), episodes \(E\), horizon \(T\)
    Initialize policy \(\pi_{\theta}\) and value network \(V_{\phi}\)
    for \(e=1, \ldots, E\) do
    // Parallel Rollout Collection
        for all environments \(i=1, \ldots, N\) (in parallel) do
            Reset environment and initialize buffer \(\mathcal{B}_{i}\)
            Observe initial state \(s_{0}\)
            for \(t=1, \ldots, T\) do
                Advance simulation by one step
                Execute Algorithm 2
                Store ( \(s_{t}, a_{t}, r_{t}, V_{\phi}\left(s_{t}\right), \log \pi_{\theta}\left(a_{t} \mid s_{t}\right)\) ) in \(\mathcal{B}_{i}\)
            end for
            Store terminal transition
        end for
    // Batch Aggregation
        \(\mathcal{D} \leftarrow \bigcup_{i=1}^{N} \mathcal{B}_{i}\)
    // Advantage Estimation
        Compute returns \(R_{t}\)
        Compute generalized advantages \(\hat{A}_{t}\)
        Normalize \(\hat{A}_{t}\)
    // Policy Update
        for \(k=1, \ldots, K_{\pi}\) do
            Compute probability ratio
                \(r_{t}(\theta)=\frac{\pi_{\theta}\left(a_{t} \mid s_{t}\right)}{\pi_{\theta_{\text {old }}}\left(a_{t} \mid s_{t}\right)}\)
            Maximize clipped PPO objective with entropy
    bonus
            Update policy parameters \(\theta\)
        end for
    // Value Function Update
        for \(k=1, \ldots, K_{V}\) do
            Minimize \(L_{V}=\mathbb{E}\left[\left(V_{\phi}\left(s_{t}\right)-R_{t}\right)^{2}\right]\)
            Update value parameters \(\phi\)
        end for
    // Checkpoint
        Save policy \(\pi_{\theta}\) and value network \(V_{\phi}\)
    end for
```

Ensure: Trained policy $\pi_{\theta}$ and value network $V_{\phi}$
2) Event-Driven RL Control Loop: The real-time interaction between the agent and the simulation is governed by the SMDP in Algorithm 2. Decisions are triggered dynamically at $t=t_{\text {decision }}$. The environment uses the action masking layer to isolate a valid action set $A_{t}$ based on the current signal state. A safe action $a_{t}$ is sampled from the masked distribution $\pi_{\theta}\left(a_{t} \mid s_{t}, A_{t}\right)$, and its continuous operational duration $\Delta t=f\left(a_{t}\right.$, signal state) is computed analytically.

The selected action is implemented in the environment over the variable window ( $t, t_{\text {update }}=t+\Delta t$ ) enforcing required intermediate intervals (such as yellow clearance and all-red safety flags). At $t_{\text {update }}$, a transition event updates the target parameters, records the trajectory tuple $\left(s_{t}, a_{t}, r_{t}, V_{\vartheta}\left(s_{t}\right), \log \pi_{\theta}\left(a_{t} \mid s_{t}\right)\right)$ into buffer $B_{i}$, and increments the next look-ahead decision time step.

```
Algorithm 2 Event-Driven RL-Based Signal Control
Require: Current state \(s_{t}\), policy \(\pi_{\theta}\)
    Initialize decision time \(t_{\text {decision }}\) and update time \(t_{\text {update }}\)
    while simulation is running do
        Advance simulation by one simulation step
        Update traffic state and vehicle tracking
    // Decision Event
        if \(t=t_{\text {decision }}\) then
            Determine valid action set \(\mathcal{A}_{t}\)
            Sample action \(a_{t} \sim \pi_{\theta}\left(a \mid s_{t}, \mathcal{A}_{t}\right)\)
            Estimate state value \(V_{\phi}\left(s_{t}\right)\)
            Compute action duration \(\Delta t=f\left(a_{t}\right.\), signal state \()\)
            \(t_{\text {update }} \leftarrow t+\Delta t\)
        end if
    // Action Execution
        Apply signal control corresponding to \(a_{t}\)
        Maintain the selected phase during \(\left[t, t_{\text {update }}\right)\)
        Enforce minimum green, yellow, and all-red intervals
    // Transition Event
        if \(t=t_{\text {update }}\) then
            Observe next state \(s_{t+1}\)
            Compute reward \(r_{t}\)
            Store transition
            \(\left(s_{t}, a_{t}, r_{t}, V_{\phi}\left(s_{t}\right), \log \pi_{\theta}\left(a_{t} \mid s_{t}\right), s_{t+1}\right)\)
            \(t_{\text {decision }} \leftarrow t+\epsilon\)
            \(s_{t} \leftarrow s_{t+1}\)
        end if
    end while
```

3) Policy and Value Network Optimization: Following data aggregation at the end of each episode, the policy parameters $\theta$ are updated over $K_{\pi}$ epochs. At each epoch, the clipped surrogate loss $\mathcal{L}^{\text {CLIP }}$ balances policy stability against historic target behavior while an entropy regularization term preserves exploration diversity. Concurrently, the critic value parameters $\vartheta$ are adjusted over $K_{v}$ epochs to minimize baseline prediction error. After structural optimization is complete, a network parameter checkpoint is saved, updating the global models across the worker environments.
4) Hyper parameter selection: Preliminary training was performed to select architectural and RL hyper parameters. The final selected hyper parameters are shown in Table 2.

## V. Results and Discussion

A. Model Training

Fig. 4 illustrates the training performance of the proposed PPO agent, showing the evolution of the average episodic reward aggregated across all three distributed environments. The reward is defined as the negative normalized delay, computed from vehicle travel times relative to estimated freeflow conditions. Each episode lasts for 3600 seconds at the end of which the actor and critic networks are updated with experiences collected from all the environments. The learning curve demonstrates a clear and stable learning progression of the model. Initially, the model exhibits high variance and poor performance due to random exploration, reflected in large

TABLE II: Training and Architectural Hyperparameters
| Parameter Category | Hyperparameter Description | Symbol | Value |
| :--- | :--- | :--- | :--- |
| Entity Embedding | High-dimensional embedding dimensions | $d_{e}$ | 32 |
| Layer | Embedding layer activation | $\sigma(\cdot)$ | ReLU |
| Attention Blocks | Number of cross-attention heads | $H_{c}$ | 4 |
|  | Number of self-attention heads | $H_{s}$ | 4 |
| Policy/Critic | Fully connected hidden layers | - | 256, 128 |
| Networks | Network activation function | - | tanh |
| PPO Core | Discount factor | $\gamma$ | 0.99 |
| Parameters | Trace decay parameter (GAE) | $\lambda$ | 0.95 |
|  | PPO clipping ratio | $\epsilon_{\text {clip }}$ | 0.2 |
|  | Entropy coefficient | $c_{2}$ | 0.01 |
|  | Target KL divergence | $\mathrm{KL}_{\text {target }}$ | 0.01 |
| Optimization | Actor learning rate | $\alpha_{\theta}$ | $1 \times 10^{-4}$ |
| Steps | Critic learning rate | $\alpha_{\phi}$ | $1 \times 10^{-4}$ |
|  | Actor/Critic optimization epochs | $K_{\pi}, K_{V}$ | 80 |
|  | Gradient clipping threshold | $g_{\text {clip }}$ | 0.5 |
| Simulation | Parallel environments | $N$ | 3 |
| Setup | Episode horizon | $T$ | 3600 s |


negative rewards. However, as training progresses, the agent consistently improves its policy, leading to a steady increase in average reward. The variability in rewards diminishes over time, reflecting increased policy stability and more consistent decision-making across environments. Full convergence is reached after around 2200 episodes. The smooth convergence of the learning curve toward near-zero reward further suggests that the agent reaches a stable and near-optimal policy, effectively minimizing traffic delay while maintaining robust performance throughout training.

## B. Comparative Performance Analysis: Impact of Attention Mechanism

To evaluate operational efficiency and policy robustness, the proposed entity-centric RL model with hierarchical attention (RL-Att) was benchmarked against two baseline systems: an optimized Actuated Signal Control (ASC) plan configured via Synchro and a standard RL model utilizing a flat vector input state space without attention (RL-NoAtt). RL-NoAtt was formulated and trained on the same volume patterns as RL-Att in an earlier study [53]. Performance was rigorously analyzed over $\mathrm{N}=10$ independent microscopic simulation runs across two distinct traffic demand scenarios featuring structural volume variations completely unseen during model training.

1) Scenario 1: Balanced Baseline Demand : The first validation is performed on a volume set with $V_{E B T}=800$, $V_{E B L}=250, \quad V_{W B T}=666, \quad V_{W B L}=150, \quad V_{N B T}=500$,

![](https://cdn.mathpix.com/cropped/ec00e70d-6f20-4a5c-a965-49c1bb509762-08.jpg?height=670&width=870&top_left_y=198&top_left_x=170)
Fig. 4: Model Learning Curve

$V_{\text {NBL }}=180, V_{\text {SBT }}=400$ and $V_{\text {SBL }}=250$ where $V_{i}$ is the volume in veh/h for movement i. As illustrated in Fig. 5, both RL-based frameworks demonstrate substantial, statistically significant reductions in movement-level vehicular delay relative to the optimized ASC baseline across virtually all approaches, with the sole exception of SBL movement.

This systemic improvement is attributed to the contrast between the rule-based threshold logic of conventional ASC and the adaptive, state-dependent policies learned by the RL agents. The RL models optimize phase selections and green time distributions holistically by evaluating the concurrent traffic state profiles of all conflicting movements. Notably, the attention-infused framework (RL-Att) delivers comparable or superior delay reduction relative to RL-NoAtt, particularly for WBT, NBL and NBT. This indicates that the inclusion of an explanatory mechanism does not induce a performance penalty.

![](https://cdn.mathpix.com/cropped/ec00e70d-6f20-4a5c-a965-49c1bb509762-08.jpg?height=589&width=870&top_left_y=1747&top_left_x=170)
Fig. 5: Comparing the performance of RL with and without Attention against optimized ASC

2) Scenario 2: Highly Asymmetric Demand: To further evaluate the structural robustness of the learned policies, a second scenario was introduced, specifically inflating the northbound left-turn demand (NBL increased from 180 to 432 veh/h). Southbound through (SBT) is increased to 400 veh/h while SBL is set to 30 veh/h. The empirical results for this highly asymmetrical O-D pattern are presented in Fig. 6. Under this demand pattern, RL-Att consistently outperforms RL-NoAtt across all critical movements, showing minor degradation only on SBT movement. Most notably, for the highly congested NBL movement, RL-NoAtt exhibits an accumulation of delay, failing to efficiently adapt to the severe local demand pressure. Conversely, RL-Att dynamically restructures its internal phase sequencing and green-time allocation. By utilizing entity-centric projections, RL-Att isolates specific lane demands and maps their relational dependencies to phase elements. The results suggest that this mathematical structure allows the agent to implicitly capture complex spatial-temporal interactions between geometric lane bottlenecks and active signal phases. Consequently, the attention-weighted architecture appears to anticipate local congestion spillback and proactively extends green intervals, demonstrating superior generalization, robustness, and stability in highly volatile deployment environments.

![](https://cdn.mathpix.com/cropped/ec00e70d-6f20-4a5c-a965-49c1bb509762-08.jpg?height=582&width=864&top_left_y=1100&top_left_x=1085)
Fig. 6: Comparing the performance of RL with and without Attention against optimized ASC on a highly imbalanced volume

## C. Interpretability Analysis and Attention Field Dynamics

To validate the transparent decision-making logic of the agent, the internal latent variations of the hierarchical attention blocks were captured and mapped directly against real-time traffic demand states.

1) Lane-Phase Cross Attention Dynamics: Fig. 7 illustrates the temporal evolution of lane-phase attention alongside vehicle counts in each lane over a representative simulation interval $(t=2221-2310 \mathrm{~s})$. The test volumes are the same as in Section V-B1 above. Active phases are denoted by green arrows and explicit phase markers in square brackets. Because the control framework operates as an event-driven SMDP, decision intervals are non-uniform and occur dynamically based on current signal states and selected actions. Consequently, attention weights are logged exclusively at active policy execution points; intermediate phase preservation loops
(such as the sustained execution of \{P4, P8\} between $t=2241$ and $t=2258 \mathrm{~s}$ ) are omitted for analytical clarity.

An empirical trace of the sequence reveals a highly intuitive alignment with domain-specific traffic control logic:

- At the beginning of the sequence $(t=2221 \mathrm{~s})$, phases \{P2, P6\} are active, serving the east-west through movements. As a queue builds up on the northbound through lane (NB_TH), its query projection assigns a progressively elevated attention weight to the active phases, demanding

- At $t=2227 \mathrm{~s}$, the model initiates a phase transition, from \{P2, P6\} first passing through \{P3, P7\} and subsequently activating phases \{P4, P8\}, which serve the north-south movements. The attention associated with NB_TH remains elevated during this period, consistent with the presence of sustained queuing, and gradually decreases as the queues dissipate.
- As the NB_TH queue dissipates, demand rebuilds along

![](https://cdn.mathpix.com/cropped/ec00e70d-6f20-4a5c-a965-49c1bb509762-09.jpg?height=1865&width=1684&top_left_y=664&top_left_x=219)
(a) Lane-phase attention weights for $t=2212-2258$.

![](https://cdn.mathpix.com/cropped/ec00e70d-6f20-4a5c-a965-49c1bb509762-10.jpg?height=1940&width=1699&top_left_y=196&top_left_x=208)
Fig. 7: Lane-phase cross-attention weights and corresponding active vehicle counts. (a) Weights for interval $t=2212-2258$. (b) Weights for interval $t=2271-2310$.

the east-west approaches, particularly for the through and left-turn movements (EB_TH, WB_TH, EB_LT, and WB_LT). The cross-attention matrix tracks this shift, raising the weights for these lanes on the active phases.
- This pattern repeats over the remainder of the interval, where increases in lane-level demand are followed by el-

This tight temporal alignment between spatial queue buildup, attention weight concentration, and phase triggering demonstrates that the cross-attention mechanism yields a valid, human-interpretable explanation of policy inference.
2) Lane-Lane Self-Attention Under Balanced Traffic Demand: Fig. 8 presents the lane-lane attention weights over a representative simulation interval. In this formulation, each lane attends to other lanes, allowing the model to capture spatial interactions and dependencies across the intersection. The test demand scenario consists of balanced traffic conditions. Similar to the lane-phase analysis in Section V-C1 above, only representative decision points are shown, with non-critical

![](https://cdn.mathpix.com/cropped/ec00e70d-6f20-4a5c-a965-49c1bb509762-11.jpg?height=1987&width=1695&top_left_y=541&top_left_x=213)
(a) Lane-Lane attention weights for $t=603-646$.

![](https://cdn.mathpix.com/cropped/ec00e70d-6f20-4a5c-a965-49c1bb509762-12.jpg?height=2043&width=1695&top_left_y=193&top_left_x=213)
Fig. 8: Lane-lane self-attention weights and corresponding active vehicle counts under balanced traffic demand. (a) Weights for $t=603-646$. (b) Weights for $t=659-707$.

intermediate steps omitted for brevity. A temporal examination of Fig. 8 reveals how lane-lane attention evolves in response to changing demand patterns and phase transitions. At the start of the interval ( $t=603 \mathrm{~s}$ ), phases \{P2, P6\} are active, serving main EB and WB through movements. Queues are building up on side street lanes, and NB_TH and SB_LT lanes receive the highest attention from the opposing movement lanes. The self-attention mechanism establishes NB_TH and SB_LT as

![](https://cdn.mathpix.com/cropped/ec00e70d-6f20-4a5c-a965-49c1bb509762-13.jpg?height=2086&width=1788&top_left_y=191&top_left_x=170)
Fig. 9: Lane-lane self-attention weights under asymmetric traffic demand.

central informational anchors across the entire layer, forcing currently served movements to continuously evaluate their remaining green time against the mounting vehicle pressure of these specific conflicting flows. This look-ahead capability directly registers the urgent need for a service switch, guiding the policy's capacity to handle phase transitions smoothly.

Consequently, at $t=611 \mathrm{~s}$, a phase transition occurs to phases \{P3, P7\}, and subsequently to phases \{P4, P8\} at
$t=626 \mathrm{~s}$. While phases \{P4, P8\} are active, queues start to build up again on the main street, and correspondingly, attention starts to shift back to the main street lanes tracking the emerging demand pressure. A similar pattern is observed throughout the remainder of the sequence, where attention intensifies on lanes experiencing increased demand and subsequently redistributes following phase changes.

Throughout the interval, attention becomes more concentrated on specific lanes during periods of high demand and more diffuse when traffic conditions are balanced, closely tracking the temporal evolution of traffic states and control actions. The attention patterns reveal a clear structure in which lanes with higher vehicle counts exert stronger influence on other lanes, particularly those served by a conflicting phase. Notably, the attention weights concentrate on a subset of critical lanes, suggesting that the model selectively focuses on the most influential traffic streams at each decision point. These patterns evolve over time in response to changing demand, demonstrating that the model learns dynamic, contextdependent relationships between lanes rather than static correlations.
3) Lane-Lane Attention Self-Attention under asymmetric traffic Demand: To further examine the internal representations learned by the model, a highly asymmetrical scenario is introduced by inflating the northbound approach volumes $\left(V_{\text {NBT }}=500, V_{\text {NBL }}=432\right)$ while limiting the opposing southbound left-turn volume $\left(V_{\text {SBL }}=30\right)$. The tracking interval between $t=960 \mathrm{~s}$ and $t=1032 \mathrm{~s}$ is shown in Fig. 9.

Despite this imbalance in volumes, the trained model demonstrates strong robustness by effectively allocating green time to the northbound movements and preventing excessive queue buildup. For the NB approach, phases \{P3, P8\} are frequently paired during periods of sustained demand (only $t=1026 \mathrm{~s}$ to $t=1032 \mathrm{~s}$ shown here). This behavior is particularly important given the limited storage capacity of the northbound left-turn lane. By consistently serving phase P3 (NB left-turn) in coordination with P8 (NB through), the controller limits queue growth and prevents spillback that could block the turn bay or interfere with through traffic.

This coordinated/joint phase selection is reflected in the lane-lane attention patterns, where the NB left-turn lane maintains elevated attention not only within its own movement but also in relation to the NB through lane. This suggests that the model has implicitly learned to account for geometric constraints and potential spillback effects, using coordinated phase activation to mitigate the risk of lane blockage. More broadly, the attention patterns exhibit a sustained focus on the northbound lanes throughout the interval. Unlike the more dynamic attention shifts observed under balanced conditions, the attention weights remain consistently concentrated on these movements, reflecting persistent demand pressure. This behavior indicates that the model adapts its internal representation to prioritize dominant traffic streams while maintaining stable and efficient control without oscillatory phase switching.

## VI. Conclusions

This effort formulates an explainable, entity-centric RL framework designed to overcome the critical trust and transparency barriers that have that have the potential to restrict the real-world deployment of deep RL in traffic signal control. By abandoning flat state vectors in favor of an architecture that explicitly treats intersection components as independent highdimensional lane and phase entities, the proposed model successfully opens the "black box" of deep RL neural networks.

The hierarchical attention mechanism, combining multihead cross-attention and self-attention delivers a real-time explainability output affinity matrix. This enables operators to visually and analytically audit how the network weights competing lane demands against phase configurations. Furthermore, the integration of a deterministic action-masking interface successfully bridges the gap between stochastic policy exploration and critical field safety mandates, ensuring absolute compliance with NEMA ring-barrier, minimum green-time and clearance interval constraints.

Empirical evaluations conducted within the SUMO microscopic traffic simulation environment validate that this injection of transparency does not come at the expense of operational performance. The framework matches or outperforms state-of-the-practice baselines in delay minimization while inherently mitigating structural traffic anomalies such queue spillbacks, turn lane blockages and asymmetric congestion bottlenecks. More importantly, the corresponding attention maps demonstrate intuitive alignment with established traffic engineering principles. By providing human-interpretable diagnostics, this architecture lays the necessary foundation for agency acceptance, operational trust, and collaborative fine-tuning by domain experts, moving adaptive traffic signal control a significant step closer to widespread deployment.

## References

[1] J. Shen, "Hierarchical reinforcement learning-based traffic signal control," Scientific Reports, vol. 15, no. 1, 2025, doi: 10.1038/s41598-025- 18449-1.
[2] K. Othman, X. Wang, A. Shalaby, and B. Abdulhai, "Integrating Multimodality and Partial Observability Solutions Into Decentralized Multiagent Reinforcement Learning Adaptive Traffic Signal Control," IEEE Open Journal of Intelligent Transportation Systems, vol. 6, pp. 322-334, 2025, doi: 10.1109/OJITS.2025.3550312.
[3] X. Li, X. Wang, I. Smirnov, S. Sanner, and B. Abdulhai, "Multi-Hop Upstream Anticipatory Traffic Signal Control With Deep Reinforcement Learning," IEEE Open Journal of Intelligent Transportation Systems, vol. 6, pp. 554-567, 2025, doi: 10.1109/OJITS.2025.3562757.
[4] D. Xu, Z. Yu, X. Liao, and H. Guo, "A Graph Deep Reinforcement Learning Traffic Signal Control for Multiple Intersections Considering Missing Data," IEEE Transactions on Vehicular Technology, vol. 73, no. 12, pp. 18307-18319, 2024, doi: 10.1109/TVT.2024.3444475.
[5] X. Wang, A. Taitler, I. Smirnov, S. Sanner, and B. Abdulhai, "eMARLIN: Distributed Coordinated Adaptive Traffic Signal Control with Topology-Embedding Propagation," Transportation Research Record, vol. 2678, no. 4, pp. 189-202, 2024, doi: 10.1177/03611981231184250.
[6] S. Shuvo et al., "Deep Multi-Agent Reinforcement Learning for RealWorld Signalized Traffic Corridor Control," in Proceedings of the International Conference on Machine Learning and Applications (ICMLA), 2024, pp. 644-651, doi: 10.1109/ICMLA61862.2024.00093.
[7] T. Shi, F. X. Devailly, D. Larocque, and L. Charlin, "Improving the Generalizability and Robustness of Large-Scale Traffic Signal Control," IEEE Open Journal of Intelligent Transportation Systems, vol. 5, pp. 2-15, 2024, doi: 10.1109/OJITS.2023.3331689.
[8] D. Kwesiga, S. Vishnoi, A. Guin, and M. Hunter, "Integrating Transit Signal Priority into Multi-Agent Reinforcement Learning based Traffic Signal Control," arXiv preprint arXiv:2411.19359, 2024.

[9] D. Kwesiga, A. Guin, and M. Hunter, "Adaptive Transit Signal Priority Based on Deep Reinforcement Learning and Connected Vehicles in a Traffic Micro Simulation Environment," in Proceedings of the Winter Simulation Conference (WSC), 2024, pp. 1422-1433, doi: 10.1109/WSC63780.2024.10838807.
[10] X. Jia, M. Guo, Y. Lyu, J. Qu, D. Li, and F. Guo, "Adaptive Traffic Signal Control Based on Graph Neural Networks and Dynamic EntropyConstrained Soft Actor-Critic," Electronics, vol. 13, no. 23, 2024, doi: 10.3390/electronics13234794.
[11] A. Chang, Y. Ji, C. Wang, and Y. Bie, "CVDMARL: A CommunicationEnhanced Value Decomposition Multi-Agent Reinforcement Learning Traffic Signal Control Method," Sustainability, vol. 16, no. 5, 2024, doi: 10.3390/su16052160.
[12] M. Long and E. Chung, "Transit Signal Priority for Arterial Road with Deep Reinforcement Learning," in Proceedings of the International Conference on Models and Technologies for Intelligent Transportation Systems (MT-ITS), 2023, doi: 10.1109/MT-ITS56129.2023.10241759.
[13] X.-Y. Liu, M. Zhu, S. Borst, and A. Walid, "Deep Reinforcement Learning for Traffic Light Control in Intelligent Transportation Systems," arXiv preprint arXiv:2302.03669, 2023.
[14] D. Liu and L. Li, "A traffic light control method based on multi-agent deep reinforcement learning algorithm," Scientific Reports, vol. 13, no. 1, 2023, doi: 10.1038/s41598-023-36606-2.
[15] M. Kolat, B. Kővári, T. Bécsi, and S. Aradi, "Multi-Agent Reinforcement Learning for Traffic Signal Control: A Cooperative Approach," Sustainability, vol. 15, no. 4, 2023, doi: 10.3390/su15043479.
[16] X. Fu, S. Chen, Q. Liang, and Y. Li, "Research on Multi-Agent Reinforcement Learning Traffic Control," in Proceedings of the IEEE International Conference on Control, Electronics and Computer Technology (ICCECT), 2023, pp. 231-239, doi: 10.1109/IC-CECT57938.2023.10140678.
[17] S. Bouktif, A. Cheniki, A. Ouni, and H. El-Sayed, "Deep reinforcement learning for traffic signal control with consistent state and reward design approach," Knowledge-Based Systems, vol. 267, 2023, doi: 10.1016/j.knosys.2023.110440.
[18] R. Bokade, X. Jin, and C. Amato, "Multi-Agent Reinforcement Learning Based on Representational Communication for Large-Scale Traffic Signal Control," IEEE Access, vol. 11, pp. 47646-47658, 2023, doi: 10.1109/ACCESS.2023.3275883.
[19] M. Aslani, M. S. Mesgari, S. Seipel, and M. Wiering, "Developing adaptive traffic signal control by actor-critic and direct exploration methods," Proceedings of the Institution of Civil Engineers: Transport, vol. 172, no. 5, pp. 289-298, 2019, doi: 10.1680/jtran.17.00085.
[20] K. Bálint, T. Tamás, and B. Tamás, "Deep Reinforcement Learning based approach for Traffic Signal Control," Transportation Research Procedia, vol. 62, pp. 278-285, 2022, doi: 10.1016/j.trpro.2022.02.035.
[21] S. Bouktif, A. Cheniki, and A. Ouni, "Traffic signal control using hybrid action space deep reinforcement learning," Sensors, vol. 21, no. 7, 2021, doi: 10.3390/s21072302.
[22] N. Casas, "Deep Deterministic Policy Gradient for Urban Traffic Light Control," arXiv preprint arXiv:1703.09035, 2017.
[23] H. Lee, Y. Han, Y. Kim, and Y. H. Kim, "Effects analysis of reward functions on reinforcement learning for traffic signal control," PLoS ONE, vol. 17, no. 11, 2022, doi: 10.1371/journal.pone.0277813.
[24] D. Li, J. Wu, M. Xu, Z. Wang, and K. Hu, "Adaptive Traffic Signal Control Model on Intersections Based on Deep Reinforcement Learning," Journal of Advanced Transportation, vol. 2020, 2020, doi: 10.1155/2020/6505893.
[25] L. Li, Y. Lv, and F.-Y. Wang, "Traffic Signal Timing via Deep Reinforcement Learning," IEEE Transactions on Intelligent Transportation Systems, vol. 3, 2016.
[26] Y. Li, J. He, and Y. Gao, "Intelligent Traffic Signal Control with Deep Reinforcement Learning at Single Intersection," in Proceedings of the ACM International Conference Proceeding Series, 2021, pp. 399-406, doi: 10.1145/3467707.3467767.
[27] S. Liu, G. Wu, and M. Barth, "A Complete State Transition-Based Traffic Signal Control Using Deep Reinforcement Learning," in Proceedings of the IEEE Conference on Technologies for Sustainability (SusTech), 2022, pp. 100-107, doi: 10.1109/SusTech53338.2022.9794168.
[28] P. Chanloha et al., "Traffic Signal Control with Cell Transmission Model Using Reinforcement Learning for Total Delay Minimisation," International Journal of Computers, Communications \& Control, vol. 10, no. 5, pp. 627-642, 2015, doi: 10.15837/ijccc.2015.5.2025.
[29] S. El-Tantawy, B. Abdulhai, and H. Abdelgawad, "Design of reinforcement learning parameters for seamless application of adaptive traffic signal control," Journal of Intelligent Transportation Systems, vol. 18, no. 3, pp. 227-245, 2014, doi: 10.1080/15472450.2013.810991.
[30] X. Liang, X. Du, G. Wang, and Z. Han, "A Deep Reinforcement Learning Network for Traffic Light Cycle Control," IEEE Transactions on Vehicular Technology, vol. 68, no. 2, pp. 1243-1253, 2019, doi: 10.1109/TVT.2018.2890726.
[31] H. Pang and W. Gao, "Deep Deterministic Policy Gradient for Traffic Signal Control of Single Intersection," in Proceedings of the Chinese Control and Decision Conference (CCDC), 2019, pp. 5861-5866, doi: 10.1109/CCDC.2019.8832406.
[32] S. M. A. Shabestary, B. Abdulhai, H. Ma, and Y. Huo, "Cycle-level vs. Second-by-Second Adaptive Traffic Signal Control using Deep Reinforcement Learning," in Proceedings of the IEEE 23rd International Conference on Intelligent Transportation Systems (ITSC), 2020, pp. 1-8, doi: 10.1109/ITSC45102.2020.9294171.
[33] X. Chen, G. Xiong, Y. Lv, Y. Chen, B. Song, and F. Y. Wang, "A Collaborative Communication-Qmix Approach for Large-scale Networked Traffic Signal Control," in Proceedings of the IEEE International Conference on Intelligent Transportation Systems (ITSC), 2021, pp. 3450-3455, doi: 10.1109/ITSC48978.2021.9564683.
[34] T. Chu, J. Wang, L. Codecà, and Z. Li, "Multi-Agent Deep Reinforcement Learning for Large-scale Traffic Signal Control," arXiv preprint arXiv:1903.04527, 2019.
[35] F. X. Devailly, D. Larocque, and L. Charlin, "Model-Based Graph Reinforcement Learning for Inductive Traffic Signal Control," IEEE Open Journal of Intelligent Transportation Systems, vol. 5, pp. 238-250, 2024, doi: 10.1109/OJITS.2024.3376583.
[36] H. Wei et al., "Colight: Learning network-level cooperation for traffic signal control," in Proceedings of the ACM International Conference on Information and Knowledge Management (CIKM), 2019, pp. 1913-1922, doi: 10.1145/3357384.3357902.
[37] Z. Luo, J. Xu, and F. Chen, "Multi-agent Reinforcement Traffic Signal Control based on Interpretable Influence Mechanism and Biased ReLU Approximation," arXiv preprint arXiv:2403.13639, 2024.
[38] Y. Hu, L. Du, and S. M. Easa, "Explainable reinforcement learning for improved traffic signal control," Computer-Aided Civil and Infrastructure Engineering, vol. 40, no. 24, pp. 3911-3933, 2025, doi: 10.1111/mice.70037.
[39] D. Bahdanau, K. Cho, and Y. Bengio, "Neural machine translation by jointly learning to align and translate," arXiv preprint arXiv:1409.0473, 2014.
[40] K. He, X. Zhang, S. Ren, and J. Sun, "Deep Residual Learning for Image Recognition," in Proceedings of the IEEE Conference on Computer Vision and Pattern Recognition (CVPR), 2016, pp. 770-778, doi: 10.1109/CVPR.2016.90.
[41] J. L. Ba, J. R. Kiros, and G. E. Hinton, "Layer normalization," arXiv preprint arXiv:1607.06450, 2016.
[42] A. Vaswani et al., "Attention is all you need," in Advances in Neural Information Processing Systems (NeurIPS), 2017, pp. 5998-6008.
[43] A. Dosovitskiy et al., "An image is worth 16x16 words: Transformers for image recognition at scale," arXiv preprint arXiv:2010.11929, 2020.
[44] J. Jumper et al., "Highly accurate protein structure prediction with AlphaFold," Nature, vol. 596, no. 7873, pp. 583-589, 2021, doi: 10.1038/s41586-021-03819-2.
[45] M. McGibbon et al., "From intuition to AI: evolution of small molecule representations in drug discovery," Briefings in Bioinformatics, vol. 25, no. 1, p. bbad422, 2024, doi: 10.1093/bib/bbad422.
[46] E. Choi, M. T. Bahadori, J. Sun, J. Kulas, A. Schuetz, and W. Stewart, "Retain: An interpretable predictive model for healthcare using reverse time attention mechanism," in Advances in Neural Information Processing Systems (NeurIPS), 2016, pp. 3504-3512.
[47] J. Mullenbach, S. Wiegreffe, J. Duke, J. Sun, and J. Eisenstein, "Explainable prediction of medical codes from clinical text," in Proceedings of the North American Chapter of the Association for Computational Linguistics: Human Language Technologies (NAACL-HLT), 2018, pp. 1101-1111, doi: 10.18653/v1/N18-1100.
[48] K. Xu et al., "Show, attend and tell: Neural image caption generation with visual attention," in Proceedings of the International Conference on Machine Learning (ICML), 2015, pp. 2048-2057.
[49] A. Mott, D. Zoran, M. Chrzanowski, D. Wierstra, and D. J. Rezende, "Towards interpretable reinforcement learning using attention augmented agents," in Advances in Neural Information Processing Systems (NeurIPS), 2019, pp. 12360-12369.
[50] J. Schulman, F. Wolski, P. Dhariwal, A. Radford, and O. Klimov, "Proximal policy optimization algorithms," arXiv preprint arXiv:1707.06347, 2017.
[51] Z. Wang, A. Bovik, H. Sheikh, and E. Simoncelli, "Image Quality Assessment: From Error Visibility to Structural Similarity," in IEEE

Transactions on Image Processing, vol. 13, no. 4, 2004, pp. 600-612, doi: 10.1109/TIP.2003.819861.
[52] P. A. Lopez et al., "Microscopic Traffic Simulation using SUMO," in Proceedings of the IEEE International Conference on Intelligent Transportation Systems (ITSC), 2018, pp. 2575-2582, doi: 10.1109/ITSC.2018.8569938.
[53] D. Kwesiga, A. Guin, K. Abdelghany, and M. Hunter, "Evaluating the Robustness of Reinforcement Learning based Adaptive Traffic Signal Control," arXiv preprint arXiv:2603.15283, 2026.

## Biography Section

Dickens Kwesiga is a Research Engineer with the School of Civil and Environmental Engineering, Georgia Institute of Technology, Atlanta, GA, USA. His current research focuses on developing deployment-oriented artificial intelligence (AI) systems for Intelligent Transportation Systems (ITS), validated through software-in-the-loop (SIL) and hardware-in-the-loop (HIL) simulation testing to ensure real-world readiness.

Nishu Choudhary is a Research Engineer with the School of Civil and Environmental Engineering at the Georgia Institute of Technology. Her research interests include leveraging machine learning (ML) techniques to develop data-driven solutions for proactive traffic management and intelligent transportation systems.

Angshuman Guin is a Senior Research Engineer with the School of Civil and Environmental Engineering, Georgia Institute of Technology, Atlanta, GA, USA. His research interests include freeway operations, connected and autonomous vehicles, Intelligent Transportation Systems (ITS), transportation safety, traffic simulation, and transportation data management.

Michael Hunter is a Professor with the School of Civil and Environmental Engineering, Georgia Institute of Technology, Atlanta, GA, USA. His teaching and research interests include transportation operations and design, with emphasis on emerging transportation technologies, adaptive traffic signal control, traffic simulation, and arterial corridor operations.


[^0]:    The authors are with the School of Civil and Environmental Engineering, Georgia Institute of Technology, Atlanta, GA 30332 USA (e-mail: dkwesiga@gatech.edu).
    Manuscript received June 30, 2026.

