# Topology-Assisted Spatio-Temporal Pattern Disentangling for Scalable MARL in Large-scale Autonomous Traffic Control 

Rongpeng Li, Jianhang Zhu, Jiahao Huang, Zhifeng Zhao, and Honggang Zhang


#### Abstract

Intelligent Transportation Systems (ITSs) have emerged as a promising solution towards ameliorating urban traffic congestion, with Traffic Signal Control (TSC) identified as a critical component. Although Multi-Agent Reinforcement Learning (MARL) algorithms have shown potential in optimizing TSC through real-time decision-making, their scalability and effectiveness often suffer from large-scale and complex environments. Typically, these limitations primarily stem from a fundamental mismatch between the exponential growth of the state space driven by the environmental heterogeneities and the limited modeling capacity of current solutions. To address these issues, this paper introduces a novel MARL framework that integrates Dynamic Graph Neural Networks (DGNNs) and Topological Data Analysis (TDA), aiming to enhance the expressiveness of environmental representations and improve agent coordination. Furthermore, inspired by the Mixture of Experts (MoE) architecture in Large Language Models (LLMs), a topology-assisted spatial pattern disentangling (TSD)-enhanced MoE is proposed, which leverages topological signatures to decouple graph features for specialized processing, thus improving the model's ability to characterize dynamic and heterogeneous local observations. The TSD module is also integrated into the policy and value networks of the Multi-agent Proximal Policy Optimization (MAPPO) algorithm, further improving decisionmaking efficiency and robustness. Extensive experiments conducted on real-world traffic scenarios, together with comprehensive theoretical analysis, validate the superior performance of the proposed framework, highlighting the model's scalability and effectiveness in addressing the complexities of large-scale TSC tasks.


Index Terms-Large-scale multi-agent reinforcement learning, dynamic graph neural network, pattern disentangling, mixture of experts, traffic light control.

## I. Introduction

TO effectively combat exacerbating traffic congestion issues [1], Intelligent Transportation Systems (ITS) emerge as a promising solution [2], [3], wherein Traffic Signal Control (TSC) stands out as a critical component to regulate the stop-and-go flow of vehicles [4]. However, traditional TSC algorithms, including pre-defined fixed-time strategies [5] and hand-crafted rules [6], struggle to react in real time to highly

[^0]dynamic traffic conditions due to their heuristic and oversimplistic assumptions. In contrast, recent advances in Artificial Intelligence (AI), particularly Multi-Agent Reinforcement Learning (MARL) [7], offer more flexible [8] and practical solutions [9], [10] by explicitly accounting for interdependencies among agents [11]. Meanwhile, although ongoing developments in Connected and Automated Vehicles (CAVs) have stimulated increasing interest in vehicle-infrastructure coordination for traffic management, the realization of a CAVdominated environment is still expected to take decades [12]. In light of these considerations, the optimization of conventional TSC systems remains a highly relevant and impactful research direction [13].

Despite recent advances, MARL methods in TSC also encounter significant performance deficiencies in partially observable large-scale scenarios, owing to the difficulty of tackling heterogeneities therein [9], [10], [14]. As illustrated in Fig. 1, such heterogeneity arises from the irregularities in traffic intersection configurations, including the diverse junction types (e.g., cross intersections, T-junctions) and the varying lane numbers (e.g., two-lane roads versus four-lane roads). To circumvent these disparities, prior approaches typically adopt a uniform representation for individual agents (i.e., Traffic Light Controllers, or TLCs), such as aggregating coarse-grained metrics at the intersection level [15] or collecting per-lane features with a mask matrix for dimension alignment across junctions [14]. Although these methods ensure basic input compatibility across agents, they inevitably obscure critical structural distinctions and introduce noise, thereby impairing the expressive fidelity of the environment. Moreover, along with the exponentially increasing number of agents and exploding diversity of their traffic patterns, current strategies, which are designed with fixed or shallow architectures, lack sufficient representational capacity to distinguish fine-grained local variations. The drawback not only hinders generalization but also exacerbates the risk of overfitting [16]. In essence, the overall performance of MARL in the TSC task is fundamentally constrained by its capacity to accommodate the complexity of large-scale scenarios. Hence, there emerges a strong incentive to develop a scalable MARL framework, competently adapted to a large number of agents with highdimensional state space.

To address the irregularities, a widely adopted methodology is to model each intersection as a graph and process it using Graph Neural Networks (GNNs), where vertices and edges represent road segments and their connections, respectively.

![](https://cdn.mathpix.com/cropped/0b741542-5139-465f-a9ca-4fd89ac19432-02.jpg?height=473&width=855&top_left_y=200&top_left_x=172)
Fig. 1. The illustration of intersection heterogeneities in the real-word map of Hangzhou, where the red and green lines represent possible traffic flow directions. Here, $N_{G}$ represents the number of vertex within each sub-graph, while $N_{M}$ is the maximum number of vertices across all intersections used for dimension alignment.

Given the dynamic nature of traffic flow, Dynamic Graph Neural Networks (DGNNs), which are capable of refining temporal feature evolution, are particularly eligible as the backbone of our framework for environment awareness. Although DGNN models, such as Temporal Graph Network (TGN) [17], can effectively capture intricate interactions within a graph, the resulting embeddings often lack sufficient expressiveness for downstream decision-making. The limitation is largely attributed to the neglect of intrinsic topological patterns across distributed intersections, which are crucial for TSC tasks [18]. To mitigate the endemic in conventional GNNbased methods, TOGL [19] proposes incorporating topological signatures, derived from Topological Data Analysis (TDA) [20], as part of the input features to enhance the expressiveness and improve performance on graph classification tasks. In parallel, as compact and stable representations of graphs [21], topological patterns may also serve as holistic anchors for decomposing complex graphs into more tractable substructures, thereby enabling fine-grained representation learning. However, the over-reliance on global topological descriptors in TOGL overlooks critical local structural variations [22], necessitating a re-design to improve the expressive capacity of DGNN models in large-scale TSC tasks.

In this paper, we propose a Topology-assisted Spatial Disentangling (TSD)-enhanced Mixture of Experts (TMoE) architecture, tailored for scalable MARL in partially observable and large-scale environments such as TSC. Inspired by the demonstrated scalability of the MoE paradigm [23], particularly the SoftMoE variant [24] in Large Language Models (LLMs), TMoE introduces a topology-aware routing mechanism coupled with specialized representation refinement to address the heterogeneous structural variations in traffic intersection configurations. Specifically, by incorporating the TSD module, TMoE classifies and routes graph vertices to their pertinent experts based on local topological similarities. This enables modular observation processing via a TGNbased backbone and facilitates more adaptive decision-making within the MARL framework. Notably, TMoE supports information aggregation across topologically similar yet spatially distant vertices, thus alleviating the expressiveness bottleneck imposed by local smoothness in conventional GNNs [25]. Through such topology-guided atomized learning, TGN with TMoE not only overcomes the limitation of TOGL to characterize local structural variations [22], but also significantly enhances the model's capacity to represent complex, largescale state spaces. When applied to the decision-making module, each expert in TMoE can further specialize its policy by adapting to distinct topological patterns, promoting both robustness and interpretability. Finally, our theoretical analysis demonstrates that TSD provides greater expressive power than TOGL, enabling more nuanced and structure-aware representations of heterogeneous traffic scenarios for downstream TSC tasks. In brief, the contributions of this paper are summarized as follows:

- Towards a scalable MARL solution for large-scale and partially observable TSC environments, we propose a TSD-enhanced MoE architecture (TMoE) to enable finegrained, topology-aware representation of environmental observations. TGN-TMoE, a further integration of TMoE and TGN-based perception backbone, effectively mitigates the structural heterogeneity-induced expressivity bottleneck of conventional GNNs.
- We provide a theoretical framework to demonstrate the superior expressiveness of TGN-TMoE. Notably, our analysis proves that the model subsumes TOGL's expressiveness [19], and surpasses it in scenarios where local topological differences are critical.
- Extensive numerical experiments on traffic networks from three metropolitan cities validate the superiority of TGN-TMoE-empowered Multi-Agent Proximal Policy Optimization (MAPPO) over GLOSA [26], PressLight [10], and CoTV [14]. Ablation studies further verify the necessity and effectiveness of the TSD module and its integration with TGN [17] for improved representation learning.

The remainder of this paper is organized as follows. The related works are reviewed in Section II. Then, we sketch system models and formulate the problem in Section III. We elaborate on the details of the proposed TGN-TMoE module for observation fusion and decision-making for TSC in Section IV. In Section V, we present the experimental results and discussions. Finally, we draw the conclusion and future directions in Section VI.

For convenience, we also list the mainly used notations of this paper in Table I.

## II. Related Work

## A. Control for Traffic Light Signals

Intelligent urban traffic management has garnered increasing attention in recent years, aiming to alleviate congestion and optimize traffic flow. Early attempts predominantly focus on heuristic and hand-crafted rules. For instance, the Green Light Optimal Speed Advisory (GLOSA) system [26] recommends optimal speeds to vehicles, enabling them to traverse intersections during green lights within a specified time window. Similarly, the Sydney Coordinated Adaptive Traffic System

TABLE I
Summary of Major Notations.
| Notation | Definition |
| :--- | :--- |
| $\mathcal{N}$ | Number of agents (traffic light controllers) |
| $\mathcal{S}$ | Global state space of the environment |
| $\mathcal{A}$ | Joint action space of all agents |
| $\mathcal{P}$ | State transition function |
| $\mathcal{R}$ | Global reward function |
| $\mathcal{O}$ | Observation space of agents |
| $V_{\phi}$ | Value function parameterized by $\phi$ |
| $\mathbf{s}_{i}^{(t)}$ | Global state of agent $i$ at time step $t$ |
| $\mathbf{o}_{i}^{(t)}$ | Local state of agent $i$ at time step $t$ |
| $\pi_{\theta}$ | Policy function parameterized by $\theta$ |
| $a_{i}^{(t)}$ | Action of agent $i$ at time step $t$ |
| $\mathcal{N}_{j}$ | Neighbor set of vertex $j$ |
| $\mathcal{V}_{i}, \mathcal{E}_{i}$ | Vertex set and edge set of sub-graph $\mathcal{G}_{i}$ |
| $\mathcal{G}_{i}:=\left\langle\mathcal{V}_{i}, \mathcal{E}_{i}\right\rangle$ | Sub-graph of agent $i$ |
| $\mathcal{G}_{i}^{+}:=\left\langle\mathcal{V}_{i}^{+}, \mathcal{E}_{i}^{+}\right\rangle$ | Augmented subgraph of agent $i$ including MF vertex |
| $A_{i j}$ | Element of adjacency matrix A |
| $\mathbf{e}_{j k}$ | Edge feature between vertices $j$ and $k$ |
| $\mathbf{M e m}_{j}$ | Long-term memory embedding for vertex $j$ |
| $\mathbf{v}_{j}, \tilde{\mathbf{v}}_{j}$ | Actual and predicted feature vector of vertex $j$ |
| $\mathbf{v}_{\text {MF }}, \mathbf{v}_{\text {MF }}^{\prime}$ | Global and localized MF embedding |
| $\hat{\mathbf{v}}_{j}^{(h)}$ | Embedding of vertex $j$ from the $h$-th GAT head |
| $\mathbf{T}_{v}, \mathbf{T}_{e}$ | Topological signatures for vertices and edges |
| $\mathrm{Q}, \widetilde{\mathrm{Q}}$ | Routing weight matrices in SoftMoE |
| $\widehat{\mathbf{X}}_{p}^{m h}$ | Slot generated by the $p$-th router of TMoE |
| $\mathbf{Y}_{p}$ | Output of the $p$-th expert in TMoE |
| $P$ | Number of experts in MoE architecture |
| $H$ | Number of GAT heads |
| $T_{\mathrm{tp}}$ | Waiting threshold for vehicle teleportation |
| $\mathbf{V}_{i}, \mathbf{V}_{i}$ | Actual and predicted feature matrix of agent $i$ |
| $\overline{\mathbf{v}}_{\text {MF }}, \tilde{\mathbf{v}}_{\text {MF }}$ | Temporally and spatially aligned MF embeddings |
| $\widehat{\mathbf{V}}_{i}^{(h)}$ | Embedding matrix of agent $i$ from the $h$-th GAT head |
| $x(l, t)$ | Number of vehicles queued on lane $l$ at time step $t$ |
| $T_{w}(l, t)$ | Cumulative waiting time for vehicles on lane $l$ at time step $t$ |
| $\mathcal{D}^{(0)}, \mathcal{D}^{(1)}$ | The 0-dimensional and 1-dimensional persistence diagrams |
| $d, d_{0}, d_{1}$ | Dimension number of trained vertex features, raw features and the TDA features |


(SCATS) [27] dynamically selects appropriate signal timing plans from a predefined set in response to real-time traffic conditions. While these methods have proven effective in enhancing traffic stability and efficiency in practice, they are fundamentally constrained by their reliance on deterministic models. Such rigidity limits their ability to cope with the highly dynamic and stochastic nature of modern urban traffic, underscoring the need for more adaptive and robust control strategies.

Reinforcement Learning (RL), known for its ability to optimize strategies in dynamic and uncertain environments, has become a powerful tool to address these challenges [7]. Early efforts, such as Ref. [28], apply single-agent RL policies like Deep Q-Learning (DQN) [29] to individual intersections. While effective for isolated intersections, these approaches overlook the intricate interdependencies across the network. To overcome this limitation, MARL introduces coordination into decision-making processes, providing a more holistic solution for TSC tasks. For example, PressLight [10], based on the MaxPressure principle [30], utilizes DQN to optimize traffic efficiency using real-time data. MPLight [31] further demonstrates MARL's scalability on networks with over a thousand signals, showcasing its potential in handling largescale systems. Beyond TSC alone, recent research has explored integrated approaches that jointly manage CAVs and TLCs [32]. In particular, CoTV employs MAPPO to coordinate vehicle speeds and traffic signals, so as to enhance overall system performance [14]. However, as large-scale CAV-infrastructure systems remain decades away from full deployment [12], infrastructure-centered TSC remains a practical and commercially viable research focus.

## B. Collaboration for Multi-Agent Systems with GNN

Despite the progress of MARL in TSC, most approaches fall short in fully leveraging inter-agent cooperation. Recent studies address this by integrating explicit collaboration mechanisms, with GNNs providing a robust framework for learning in MARL [33]. Systems like CoLight [34] and IG-RL [15] demonstrate the advantages of incorporating Graph Attention Network (GAT) [35] into feature-processing pipelines. Building upon this, Ref. [36] proposes a multi-layer GNN that separately models inter- and intra-junction interactions, incorporating geometric and spatial features for improved performance. These advancements highlight the potential of exploring other GNN variants. For example, TGN [17] or other DGNN models [37], which further leverage temporal information, are particularly suited to capturing the rapid evolution of traffic patterns, thereby enabling more adaptive decision-making in TSC [33]. Similarly, incorporating explicit topological signatures derived from TDA tools into GNN has demonstrated further improvements in representation learning [19]. This approach holds promise for generating more expressive states for TSC tasks. However, these methods often rely on fixed or shallow network architectures, which may lack the capacity to generalize across large and complex state spaces, leading to overfitting issues. Effectively addressing structural heterogeneity in dynamic graphs remains a central challenge for developing scalable and robust TSC solutions in large-scale environments.

## C. Scalability for Large-Scale MARL with MoE

Another complication arises when scaling the simulation, as the dimensionality of the state space increases, making the training process progressively more difficult. Relying solely on parameter-sharing optimization strategies to train a single global model may be suboptimal in more heterogeneous and large-scale environments [38]. This observation aligns with broader research trends, such as the rise of LLMs, where MoE architectures emerge as an effective solution to tackle the heterogeneity in large-scale data [23]. Technically, MoE can dynamically route input data to specialized sub-networks, or "experts," allowing each expert to handle specific feature types and thus enabling more calibrated and efficient learning. In fact, early proposals typically follow a dense design, where activate all expert networks to process every input
token [39], improving accuracy at the cost of high computational overhead. Subsequent innovations have emphasized the routing network's design, leading to sparse architectures that select only the top- $K$ experts for each training instance [23]. Various approaches, ranging from fixed rules [40] to linear programming [41] and even with RL [42], have been explored. To further ensure fair training opportunities for all experts, researchers have introduced random noise injection [43], auxiliary loss functions [44], and even reversing the paradigm by letting experts choose tokens rather than the other way around [45]. SoftMoE [24] further advances this concept by discarding the traditional token notion, converting all tokens into a set of condensed slots. Each expert specializes in computing on a subset of these slots, thus ensuring balanced, comprehensive training participation. However, these studies are generally in a Euclidean space, and the application of MoE in non-Euclidean data like GNN is still in its infancy.

This atomized learning approach has expanded beyond natural language processing into multi-modal data analysis [46] and federated learning [47]. Moreover, these architectures demonstrate potential in MARL, particularly in multi-task training [48]. The effectiveness of SoftMoE [24] has been validated for the decision-making processes in algorithms like MADQN and MAPPO [16]. Despite its efficacy, refining and evaluating MoE-based MARL architectures in large-scale traffic environments with significant heterogeneity and complexity poses ongoing challenges.

## III. Preliminary and System Model

## A. System Models

1) TLC Agent To accomplish the TSC task, we formulate the problem as a Decentralized Partially Observable Markov Decision Process (Dec-POMDP). This formulation provides a structured framework to handle the partial observability and decentralized decision-making inherent in multi-agent traffic signal control. Formally, it is defined as an 8-tuple $\langle\mathcal{N}, \mathcal{S}, \mathcal{A}, \mathcal{P}, \mathcal{R}, \mathcal{O}, \Omega, \gamma\rangle$, where $|\mathcal{N}|$ is the number of agents (traffic light controllers) in the set $\mathcal{N}, \mathcal{S}$ is the global state space of the environment, $\mathcal{A}$ represents the joint action space of all agents, $\mathcal{P}$ is the state transition function, $\mathcal{R}$ is the global reward function, $\mathcal{O}$ is the observation space, $\Omega$ denotes the observation function, and $\gamma$ is the discount factor. Within such a framework, each TLC at intersection $i$ makes decisions (e.g., switching traffic light status) based on its local observations (i.e., the current traffic light status and surrounding traffic flow conditions) $\mathbf{o}_{i}^{(t)}$, which are derived from the global state $\mathbf{s}^{(t)}$ using the observation function $\Omega\left(\mathbf{o}_{i}^{(t)} \mid \mathbf{s}^{(t)}\right) \in \mathcal{O}$. Subsequently, the agent $i$ decides whether to switch its current phase following the policy $\pi_{i}\left(a_{i}^{(t)} \mid \mathbf{o}_{i}^{(t)}\right)$, with $\mathbf{a}^{(t)}:=$ $\left\{a_{1}^{(t)}, \cdots, a_{|\mathcal{N}|}^{(t)}\right\}$. Correspondingly, the environment evolves according to the function $\mathcal{P}\left(\mathbf{s}^{(t+1)} \mid \mathbf{s}^{(t)}, \mathbf{a}^{(t)}\right)$. To encourage cooperative behavior, they share a global reward function $\mathcal{R}\left(\mathbf{s}^{(t+1)}, \mathbf{a}^{(t)}\right)$, and the system's objective is to maximize the expected cumulative reward $\mathbb{E}\left[\sum_{t=0}^{\infty} \gamma^{t} \mathcal{R}\left(\mathbf{s}^{(t)}, \mathbf{a}^{(\mathbf{t})}\right)\right]$ over all possible trajectories, where $\gamma$ denotes a discounted constant. Full implementation details are provided in Section V-A.
2) Graph Construction Recalling the limitations posed by the homogeneous assumption for agents, we resort to employing graph-based learning to refine the observations. Specifically, given the time-varying impact of traffic signals on the flow, we regard the observations of agent $i$ as a sequence of intersection-related sub-graph "snapshots" from the very beginning $t_{0}$ to $t$, i.e, $\mathbf{o}_{i}^{(t)}$ is derived from $\left\{\mathcal{G}_{i}\left(t_{0}\right), \cdots, \mathcal{G}_{i}(t)\right\}$. Notably, $\mathcal{G}_{i}(t):=\left\langle\mathcal{V}_{i}(t), \mathcal{E}_{i}(t)\right\rangle$ denotes the sub-graph at $t$ for agent $i$, where each vertex in such a sub-graph corresponds to a specific lane at the current intersection, while the directional traffic flow between lanes defines the edges among vertices. In other words, each vertex feature $\mathbf{v}_{j}^{i}(t)$ encapsulates the traffic flow information of each lane, and $\mathcal{V}_{i}(t):=\left\{\mathbf{v}_{j}^{i}(t) \mid \forall j \in \mathcal{N}_{i}\right\}$ collects the raw vertex features from a set $\mathcal{N}_{i}$ of neighboring lanes. These features can be organized into a matrix representation $\mathbf{V}_{i}(t) \in \mathbb{R}^{\left|\mathcal{N}_{i}\right| \times d_{0}}$ by stacking all the vectors, where $d_{0}$ is the initial feature dimension of each lane. Meanwhile, $\mathcal{E}_{i}(t):=\left\{\mathbf{e}_{j k}^{i}(t) \mid A_{j k}^{i}(t)=1, \forall j, k \in \mathcal{N}_{i}\right\}$ denotes the edge features, which reflect the influence of traffic signals on the flow between the connected lanes, and $A_{j k}^{i}(t)$ is an element in agent $i$ 's adjacent matrix $\mathbf{A}_{i}{ }^{1}$. Specifically, $A_{j k}^{i}=1$ indicates the existence of edge ( $j, k$ ). Unlike most existing methods [34], the methodology that vertices represent lanes and edges denote traffic flow directions allows the dynamic graph to comprehensively encode both the traffic states and the control dynamics within the intersection, facilitating modular processing of vertices with similar local topological patterns.

Based on the aforementioned construction, a sequence of sub-graphs ${ }^{2}$ can be generated for each agent $i$. To enable more flexible inter-agent coordination, we can expand the receptive field of each sub-graph by incorporating additional lanes that are directly influenced by neighboring traffic signals, thereby avoiding reliance on explicit agent-level communication. To further facilitate the interaction between local sub-graphs and global traffic patterns, we construct an augmented subgraph $\mathcal{G}_{i}^{+}$, inspired by the MF mechanism introduced in [49]. Mathematically, we add a virtual vertex MF and a set of edges as

$$
\begin{aligned}
& \mathcal{N}_{i}^{+}=\mathcal{N}_{i} \cup \mathrm{MF}, \\
& \mathcal{V}_{i}^{+}=\mathcal{V}_{i} \cup \mathbf{v}_{\mathrm{MF}}, \\
& \mathcal{E}_{i}^{+}=\mathcal{E}_{i} \cup\left\{\mathbf{e}_{j M} \mid \forall j \in \mathcal{N}_{i}\right\},
\end{aligned}
$$

where each virtual edge $\mathbf{e}_{j M}$ connects the MF vertex $\mathbf{v}_{\mathrm{MF}}$ with the peripheral vertices in $\mathcal{N}_{i}$, encoding abstracted globalcontext information. The computation of $\mathbf{v}_{\mathrm{MF}}$ is detailed in Section IV-A.

## B. Preliminaries

1) MAPPO As a widely adopted MARL approach, MAPPO [14] learns decentralized policies for multiple agents under a centralized training framework, using shared or individualized observations. Notably, MAPPO facilitates the

[^1]training of policies $\pi_{\theta_{i}}\left(\cdot \mid \mathbf{o}_{i}^{(t)}\right)$ and value functions $V_{\phi}\left(\mathbf{s}^{(t)}\right)$ for all agents by periodically updating the target policy and value functions using samples generated by an earlier version of the policy $\pi_{\theta_{\text {old }, i}}$ and an old evaluation function $V_{\phi_{\text {old }}}\left(\mathbf{s}^{(t)}\right)$. In other words,
$$
\begin{aligned}
J_{\pi_{i}}^{(t)}\left(\theta_{i}\right) & =\min \left(r\left(\theta_{i}\right) \hat{A}, \operatorname{clip}\left(r\left(\theta_{i}\right), 1-\epsilon, 1+\epsilon\right) \hat{A}\right), \\
J_{V}^{(t)}(\phi) & =\left(V_{\phi}\left(\mathbf{s}^{(t)}\right)-\left(\hat{A}+V_{\phi_{\text {old }}}\left(\mathbf{s}^{(t)}\right)\right)\right)^{2},
\end{aligned}
$$
where a clipping function $\operatorname{clip}(\cdot)$ is adopted to stabilize the policy update. $\epsilon$ is the clip parameter, $r\left(\theta_{i}\right):=\frac{\pi_{\theta_{i}}\left(\cdot \mid \mathbf{o}_{i}^{(t)}\right)}{\pi_{\theta_{\text {old }, i}}\left(\cdot \mid \mathbf{o}_{i}^{(t)}\right)}$ denotes the probability ratio, measuring the likelihood of taking certain actions under the new policy versus the old one. The term $\hat{A}:=\sum_{l=0}^{\infty}(\gamma \lambda)^{l} \delta^{(t+l)}$ is the generalized advantage estimation (GAE) [50], with the temporal-difference (TD) error $\delta^{(t)}:=\mathcal{R}^{(t)}+\gamma V_{\phi_{\text {old }}}\left(\mathbf{s}^{(t+1)}\right)-V_{\phi_{\text {old }}}\left(\mathbf{s}^{(t)}\right)$ and $\gamma$ being the discount factor. To further encourage exploration, an entropy term is usually employed, which can be expressed as
$$
H\left(\pi_{\theta_{i}}\right):=-\sum_{a \in \mathcal{A}} \pi_{\theta_{i}}\left(a \mid \mathbf{o}_{i}^{(t)}\right) \log \pi_{\theta_{i}}\left(a \mid \mathbf{o}_{i}^{(t)}\right) .
$$

In summary, the final optimization objective of MAPPO can be formulated as

$$
J_{\mathrm{MAPPO}}=\mathbb{E}_{i}\left[J_{\pi_{i}}^{(t)}\left(\theta_{i}\right)+J_{V}^{(t)}(\phi)+\iota H\left(\pi_{\theta_{i}}\right)\right],
$$

where $\iota$ is the weight of the entropy term. To improve training efficiency for MARL, all agents share the relevant parameters, implying that $\pi_{i}=\pi_{\theta}, \forall i \in \mathcal{N}$. Consequently, the objective of policy training can be expressed as

$$
\pi_{\theta}=\arg \max _{\pi} \min _{\phi} J_{\mathrm{MAPPO}} .
$$

The training procedure for this fundamental framework is summarized in Algorithm 1.
2) TDA Notably, we resort to TDA for an enhancement to dynamic graph-based analysis. Under the umbrella of TDA, we can strike at a rigorous study of "shape" from a combination of algebraic topology and other pure mathematical methodologies. Simplicial complexes are the central concept in algebraic topology, while a graph $\mathcal{G}$ can be seen as a low-dimensional simplicial complex that only contains 0-simplices (vertices) and 1-simplices (edges) [19]. In other words, we only consider the 0-dimensional vertex-level and 1-dimensional edge-level topological features.

To extend the expressivity of the topological features, persistent homology employs a series of filtrations to imbue a simplicial complex with scale information, where filtrations imply performing a step-by-step examination of topological spaces based on some thresholds. More specifically, for a sub-graph $\mathcal{G}_{i}^{+}$whose vertices with multi-dimension features, we construct a family of $U$ vertex filtration functions $f_{u}$ : $\mathbb{R}^{d_{0}} \rightarrow \mathbb{R}$ for $u=1, \ldots, U$, where $d_{0}$ denotes the dimension of features, and correspondingly predefine a series of threshold $\mathrm{th}_{u}^{(1)}<\cdots<\mathrm{th}_{u}^{(N)}$, where we assign $N$ as the number of vertices within the graph. Notably, the operator $\Phi:=\left[f_{1}, \ldots, f_{U}\right]$ denotes the combination of all $U$ filtration functions and is responsible for mapping the features into a compact vector space $\mathbb{R}^{U}$ for vertices and edges within the

```
Algorithm 1 The Training of MAPPO for TLC Agent.
Require:
    Obtain the set of traffic light agents to control;
    Initialize the policy network \(\Theta\) and value function \(\Phi\) for
    all traffic light controllers through parameter sharing;
    Initialize the training episode number and other hyperpa-
    rameters of MAPPO;
    for iteration \(=\{1, \cdots, I\}\) do
        for each train episode do
            for \(\mathrm{t}=\{1, \cdots, T\}\) do
                for each TLC agent \(i\) do
                    Observe its own processed local state \(\mathbf{o}_{i}^{(t)}\) from
                    current state \(\mathbf{s}^{(t)}\) and generate an action \(a_{i}^{(t)}\);
                    Calculate the value \(V_{i}^{(t)}\) for current state \(\mathbf{s}^{(t)}\);
                    Execute action \(a_{i}^{(t)}\), and observe the next state
                    \(\mathbf{s}_{i}^{(t+1)}\);
                end for
            end for
            Compute the advantage estimates \(\hat{A}^{(t)}\) for each time
            step \(t\);
        end for
        Update \(\Theta\) and \(\Phi\) for each agent according to Eq. (4)
        via the gradient descent and Adam optimizer.
    end for
```

sub-graph. Through the filtration, we can obtain a family of filtrated sub-graphs $\varnothing \subseteq \mathcal{G}_{u}^{(1)} \subseteq \cdots \subseteq \mathcal{G}_{u}^{(N)}=\mathcal{G}$, where each element $\mathcal{G}_{u}^{(n)}:=\left(\mathcal{V}_{u}^{(n)}, \mathcal{E}_{u}^{(n)}\right)$ is defined with $\mathcal{V}_{u}^{(n)}:=\left\{j \in \mathcal{N}_{i}^{+} \mid f_{u}\left(\mathbf{v}_{j}\right) \leqslant \operatorname{th}_{u}^{(n)}\right\}$ and $\mathcal{E}_{u}^{(n)}:=\left\{\mathbf{e}_{j k}^{i} \mid\right.$ $\left.\max \left\{f_{u}\left(\mathbf{v}_{j}\right), f_{u}\left(\mathbf{v}_{k}\right)\right\} \leqslant \operatorname{th}_{u}^{(n)}\right\}, \forall n \in\{1, \cdots, N\}$.

After completing the filtration processes for all $U$ views of the sub-graph, we can calculate the lifespan of a topological pattern (vertex or edge), denoted by a persistence $\rho:=\left[b_{\rho}, d_{\rho}\right)$, where $b_{\rho}$ and $d_{\rho}$ are the birth and death time, respectively. Corresponding to such a process, $\Upsilon$ denotes a pertinent, pre-defined filter operator. These intervals are visualized in a Persistence Diagram (PD), $\mathcal{D}:=\left\{\left(b_{\rho}, d_{\rho}\right) \in\right.$ $\left.\mathbb{R}^{2} \mid b_{\rho}<d_{\rho}\right\}=\left\{\mathcal{D}_{1}^{(0)}, \cdots, \mathcal{D}_{U}^{(0)}, \mathcal{D}_{1}^{(1)}, \cdots, \mathcal{D}_{U}^{(1)}\right\}$, as the topological summary of the filtration [51]. $\mathcal{D}_{u}^{(l)}, \forall l \in\{0,1\}$ represents the PD result for the $u$-th filtration at the $l$-th simplex (i.e., vertices and edges). However, to integrate PDs into machine learning models, it remains essential to perform some suitable embedding operations $\Psi$, which not only preserve the topological information but also ensure compatibility with graph learning [52], [53]. Appendix A highlights common methods to achieve $\Psi$. In line with the outlined methodologies, we employ a combination of rational hat function [53], triangle point transformation, Gaussian point transformation and line point transformation [52] to transform the PDs into topological signatures and then generate vertex-level and edgelevel topological representations as

$$
\mathbf{T}_{v}, \mathbf{T}_{e}=\operatorname{MLP} \circ \Psi \circ \Upsilon \circ \Phi(\mathcal{G}),
$$

where MLP denotes a Multi-Layer Perceptron (MLP) operator with learnable parameters. Each element $\mathbf{T}_{v}(j) \in \mathbb{R}^{d_{1}}$ can be
interpreted as the concatenation of the aforementioned four embedding results for the vertex $j$.

Subsequently, these TDA-derived topological features can be seamlessly integrated into AI models, (e.g., GNNs), enriching the input data with topological insights. As demonstrated in Ref. [19], the incorporation of topological features has been shown to significantly enhance the expressivity of GNNs from both theoretical and experimental perspectives. This improvement primarily lies in its ability to perceive global topological features, such as PDs.
3) TGN Ref. [17] introduces a canonical DGNN framework TGN , denoted as $\mathrm{TGN}(\cdot): \mathcal{G}_{i}^{+}(t) \rightarrow \widetilde{\mathbf{V}}_{i}(t) \in \mathbb{R}^{\left|\mathcal{N}_{i}^{+}\right| \times d}$, to efficiently predict the evolving features $\widetilde{\mathbf{V}}_{i}(t)$ for vertices in dynamic graphs $\mathcal{G}_{i}^{+}(t)$. Typically, TGN comprises two primary components, i.e., a temporal learning module (including Agg and GRUCell) and a structural learning module GAT. For the temporal patterns, it can be refined with

$$
\begin{aligned}
& \mathbf{M e m}_{j}(t)=\operatorname{Agg}\left(\left[\mathbf{v}_{j}(t-T), \cdots, \mathbf{v}_{j}(t)\right]\right) \\
& \tilde{\mathbf{v}}_{j}(t+1)=\operatorname{GRUCell}\left(\tilde{\mathbf{v}}_{j}(t), \mathbf{M e m}_{j}(t)\right)
\end{aligned}
$$

where $\left[\mathbf{v}_{j}(t-T), \cdots, \mathbf{v}_{j}(t)\right]$ represents the initial features of each vertex $j \in \mathcal{N}_{i}^{+}$within the time window of size $T$ preceding the current timestamp $t . \operatorname{Agg}(\cdot)$ is implemented as an MLP-based aggregator, where a single-step time window (i.e., $T=0$ ) combined with a dense layer suffices to capture short-term dynamics, as evidenced in our prior study [54]. Subsequently, the GRU module [55] represented by $\operatorname{GRUCell}(\cdot)$ is employed to predict the long-term pattern $\tilde{\mathbf{v}}_{j}(t+1)$ with its previously predicted state $\tilde{\mathbf{v}}_{j}(t)$ and the newly derived short-term pattern $\mathbf{M e m}_{j}(t)$.

To achieve a holistic representation of the spatio-temporal patterns, GNNs, particularly the Multi-Head GAT (MH-GAT) models [56], are eligible for subsequent spatial learning. By means of MH-GAT, the embedding of a vertex $j$ is iteratively updated by aggregating the features of its one-hop neighbors $\mathcal{N}_{i}^{+}$as well as the associated edges in the pertinent sub-graph $\mathcal{G}_{i}^{+}$by

$$
\begin{aligned}
& \hat{\mathbf{v}}_{j}^{(h)}=\operatorname{GAT}^{(h)}\left(\tilde{\mathbf{v}}_{j}(t+1), \mathcal{G}_{i}^{+}\right), \\
& \tilde{\mathbf{v}}_{j}(t+1) \leftarrow \sigma\left(\mathbf{W}_{\mathrm{mh}}\left[\hat{\mathbf{v}}_{j}^{(0)}\|\cdots\| \hat{\mathbf{v}}_{j}^{(h)}\right]\right),
\end{aligned}
$$

where $\hat{\mathbf{v}}_{j}^{(h)}$ denotes the hidden state of vertex $j$ generated by the $h$-th head of an MH-GAT layer GAT ${ }^{(h)}(\cdot)$. Subsequently, the final output $\tilde{\mathbf{v}}_{j}(t+1)$ in Eq. (8b) is computed via an MLP with learnable parameters $\mathbf{W}_{\mathrm{mh}}$, the concatenation operator $\|$ and the activation function $\sigma$. Notably, by stacking multiple GNN layers, the final embedding for each vertex incorporates information from a larger receptive field, resulting in a more expressive representation. Correspondingly, the vertex embedding matrix of sub-graph $i$ (i.e., agent $i$ ) is defined as $\widetilde{\mathbf{V}}_{i}(t):=\left[\tilde{\mathbf{v}}_{j}(t+1)\right]_{\forall j \in \mathcal{N}_{i}^{+}} \in \mathbb{R}^{\left|\mathcal{N}_{i}^{+}\right| \times d}$.

The training objective of TGN can be formulated with a Mean Squared Error (MSE) loss,

$$
J_{\mathrm{TGN}}=\frac{1}{\left|\mathcal{N}_{i}^{+}\right|} \sum_{k \in \mathcal{N}_{i}^{+}}\left\|\tilde{\mathbf{v}}_{k}(t+1)-\mathbf{v}_{k}(t+1)\right\|^{2},
$$

where $\tilde{\mathbf{v}}_{k}(t+1)$ represents the predicted features for vertex $k$ as in Eq. (8b), while $\mathbf{v}_{k}(t+1)$ denotes the ground-truth embedding at $t+1$.

## C. Problem Formulation

We aim to enable TLC agents to determine optimal actions through a MARL algorithm. Considering the inherent structural features and dynamic patterns of each agent, we employ a TGN model, described in Section III-B3, to process the raw observations of all agents. The graph-level embedding for agent $i$, denoted as $\mathbf{o}_{i}^{(t)}$, is then extracted via a set of readout layers. Formally, it can be expressed as

$$
\begin{gathered}
\widetilde{\mathbf{V}}_{i}(t) \leftarrow \operatorname{TGN}\left(\mathcal{G}_{i}^{+}(t)\right), \\
\mathbf{o}_{i}^{(t)}=\operatorname{readout}\left(\widetilde{\mathbf{V}}_{i}(t)\right) .
\end{gathered}
$$

The readout module contributes to counteract the non-Euclidean nature of graph data and produces a uniform graphlevel representation. While the specific form of readout(⋅) in Eq. (10b) is flexible, we adopt a first-order statistic, i.e., Max Pooling, as a balance between simplicity and effectiveness. Prior to pooling, the input features are projected into a higher-dimensional space via an MLP layer to enhance the discriminative capacity. Afterward, the processed compact observations $\mathbf{o}_{i} \in \mathbb{R}^{d_{o}}$, which encapsulate partial spatiotemporal patterns of the entire junction, act as the input to the MAPPO decision module.

To jointly optimize the policy performance and the accuracy of graph representation, we define a unified objective function,

$$
J_{\mathrm{tot}}=-J_{\mathrm{MAPPO}}+\lambda_{g} \cdot J_{\mathrm{TGN}},
$$

where $\lambda_{g}$ is a trade-off coefficient controlling the contribution of the TGN loss. This joint optimization approach leverages the differentiability of the entire model, enabling simultaneous optimization of both policy and TGN parameters via unified backpropagation. Since the representation directly informs the decision-making, simply aggregating global features while neglecting local structure differences could undermine the benefits of MAPPO in determining policy performance [22]. Therefore, it remains meaningful to resort to an alternative means to effectively characterize environmental dynamics, so as to maximize Eq. (11).

## IV. Spatial-Temporal Pattern Disentangling for Observation Fusion and Decision-Making

To yield synergistic improvement in both spatio-temporal graph modeling and decision quality, we introduce a TMoE architecture by refining the intricate dynamic graph through routing-based multiple spatially specialized experts. Alongside the extraction of structural pattern with TGN( ⋅ ), the TMoE architecture effectively orchestrates a set of specialized experts for spatial representation learning and decision making. The overall pipeline for TGN-TMoE is illustrated in Fig. 2.

Similar to SoftMoE [24], TMoE also involves routing, projecting, and aggregation procedures, termed as $\operatorname{Route}(\cdot), \operatorname{Proj}(\cdot)$ and Merge(•), respectively. Given input token

![](https://cdn.mathpix.com/cropped/0b741542-5139-465f-a9ca-4fd89ac19432-07.jpg?height=1008&width=1635&top_left_y=191&top_left_x=247)
Fig. 2. The pipeline of our topology-enhanced spatial disentangling model for state processing and decision-making.

matrix $\mathbf{X}$ and $P$ projection experts, the overall computation can be unified as

$$
\mathbf{Y}=\operatorname{Merge}\left(\left[\operatorname{Proj}\left(\operatorname{Route}(\mathbf{X})_{p}\right)_{p}\right]_{p=1}^{P}\right) .
$$

While a straightforward implementation treats each vertex $\tilde{\mathbf{v}}_{j}$ in the subgraph as an input token, i.e., $\mathbf{X}=\widetilde{\mathbf{V}}_{i}$, this strategy disregards the original topological relations among vertices and risks undermining the structural integrity of the graph. Moreover, due to the inherent smoothing effect in GNNs [25], adjacent vertices often yield highly similar embeddings, which biases the routing mechanism toward assigning uniform scores to neighboring vertices. Such informational redundancy is then exacerbated through expert projections, increasing the risk of overfitting and reducing model robustness. These issues highlight the need for more principled routing anchors that preserve topological context and facilitate structural learning.

## A. Topology Enhanced Graph Representation

Inspired by TOGL [19], we introduce explicit topological priors and global coordination signals into the TGN-based learning pipeline. Specifically, between the sub-equations in Eq. (7), we introduce an additional MLP layer, $\operatorname{MLP}_{0}(\cdot)$, to fuse topological features and raw features, including $\mathbf{M e m}_{j}$ and $\tilde{\mathbf{v}}_{j}$, as follows,

$$
\begin{aligned}
& \tilde{\mathbf{v}}_{j} \leftarrow \operatorname{MLP}_{0}\left(\mathbf{T}_{v}(j), \tilde{\mathbf{v}}_{j}\right), \\
& \mathbf{M e m}_{j} \leftarrow \operatorname{MLP}_{0}\left(\mathbf{T}_{v}(j), \mathbf{M e m}_{j}\right), \forall j \in \mathcal{N}_{i}^{+},
\end{aligned}
$$

where $\mathbf{T}_{v}(j)$ is the TDA-based topological embedding generated according to Eq. (6).

Notably, to further enhance agent coordination in largescale environments, we draw upon MF theory, by adding interactions between each agent and a virtual global MF representation. Concretely, based on the latest available information from $t-1$, a virtual vertex, computed as $\mathbf{v}_{\mathrm{MF}}(t-1):=$ $\frac{1}{|\mathcal{N}|} \sum_{i \in \mathcal{N}} \mathbf{v}_{i}(t-1)$, is introduced to represent the global MF and incorporated into each sub-graph throughout the GNN's training process, as demonstrated in Eq. (1). However, such a global MF signal may become outdated and insufficiently reflect the agent-specific relevance of surrounding states. Therefore, we introduce a temporal and spatial synchronization mechanism, defined as

$$
\begin{aligned}
& \overline{\mathbf{v}}_{\mathrm{MF}}(t)=\operatorname{MLP}_{1}\left(\mathbf{v}_{\mathrm{MF}}(t-1)\right), \\
& \tilde{\mathbf{v}}_{\mathrm{MF}}(t)=\operatorname{GRUCell}\left(\overline{\mathbf{v}}_{\mathrm{MF}}(t), \mathbf{v}_{\mathrm{MF}}^{\prime}\right),
\end{aligned}
$$

where the $\operatorname{MLP}_{1}(\cdot)$ ensures the temporal adaptation of the global MF signal, and the local MF embedding, defined as $\mathbf{v}_{\mathrm{MF}}^{\prime}:=\frac{1}{\left|\mathcal{N}_{i}\right|} \sum_{j \in \mathcal{N}_{i}} \mathbf{v}_{j}(t)$, provides localized context for GRU-based refinement, ensuring that the global MF remains sensitive to local interactions.

Finally, the enhanced subgraph $\mathcal{G}_{i}^{+}$, now enriched with both topological priors and MF elements, is processed via TGN(•) to extract informative temporal patterns as described in Eq. (7). Owing to the injected topological priors in Eq. (13), the intermediate representations from Eq. (8a) not only encode the raw attributes but also exhibit topology-aware characteristics, which makes them more suitable as structurepreserving tokens for MoE-based routing.

![](https://cdn.mathpix.com/cropped/0b741542-5139-465f-a9ca-4fd89ac19432-08.jpg?height=537&width=799&top_left_y=191&top_left_x=211)
Fig. 3. The illustration of the TSD module.

## B. Implementations of TGN-TMoE

Recalling the drawbacks of regarding vertex as the input of SoftMoE, we adopt the TMoE architecture by treating the outputs of MH-GAT in Eq. (8a) as the "token" while operating "slot" calculation on the specific vertices. In this design, the outputs of Route(•) in Eq. (12), denoted as $\widehat{\mathbf{X}}_{p}^{\mathrm{mh}}$, comprise both the topological embeddings $\mathbf{T}_{v}$ and the original vertex features $\mathbf{V}_{i}$, enabling the generation of topology-sensitive routing weights for each vertex. Specifically, we first score the importance of individual vertices to an expert $p$, which is designed to specialize in a certain type of topological pattern, with

$$
\mathbf{Q}_{j p}=\frac{\exp \left(\mathbf{W}_{p} \cdot \mathbf{T}_{v}(j)\right)}{\sum_{j \in \mathcal{N}_{i}^{+}} \exp \left(\mathbf{W}_{p} \cdot \mathbf{T}_{v}(j)\right)} \cdot \mathbf{1}_{d \times H}
$$

where $\mathbf{W}_{p} \in \mathbb{R}^{1 \times d_{1}}$ is the expert-oriented weight matrix to be trained while $\mathbf{1}_{d \times H}$ represents the all-ones matrix with the dimension of $d \times H$ used to broadcast the score. Notably, $H$ denotes the number of heads. Theoretically, the value of $\mathbf{Q}_{j p} \in \mathbb{R}^{d \times H}$ can be interpreted as quantifying the topological distance between vertex $j$ and the anchor topology $\mathbf{W}_{p}$.

Subsequently, these weights are then used to construct the expert-specific input slot $\widehat{\mathbf{X}}_{p}^{\mathrm{mh}}$ with

$$
\widehat{\mathbf{X}}_{p}^{\mathrm{mh}}=\mathbf{Q}_{p} \odot\left[\widehat{\mathbf{V}}_{i}^{(1)}, \widehat{\mathbf{V}}_{i}^{(2)}, \cdots, \widehat{\mathbf{V}}_{i}^{(H)}\right]^{\top} \in \mathbb{R}^{\left|\mathcal{N}_{i}^{+}\right| \times d \times H},
$$

where $\mathbf{Q}_{p}$ scatters $\mathbf{Q}_{j p} \in \mathbb{R}^{d \times H}$ to align the index $j$ and ⊙ denotes the element-wise product operator. The matrix $\widehat{\mathbf{V}}_{i}^{(h)}:=\left[\hat{\mathbf{v}}_{j}^{(h)}\right]_{\forall j \in \mathcal{N}_{i}^{+}} \in \mathbb{R}^{\left|\mathcal{N}_{i}^{+}\right| \times d}, \forall h \in[1,2, \ldots, H]$ denotes the output of the $h$-th GAT head in Eq. (8a) that stacks the embeddings of all vertices in $\mathcal{G}_{i}^{+}$. As illustrated in Fig. 3, this routing mechanism selectively emphasizes vertices with similar topological characteristics across all GAT heads within each slot, effectively disentangling subgraphs along structural dimensions. This topology-aware perspective makes the integration of SoftMoE into the spatial learning pipeline both theoretically grounded and practically effective.

Practically, a series of MH-GAT-oriented experts $\operatorname{Proj}(\cdot)$, functionally aligned with Eq. (8b), are employed to process the

```
Algorithm 2 Training Process of TGN-TMoE Model.
Require: Sub-graph \(\mathcal{G}_{i}^{+}\)for each junction and the mean-field
    embedding of the entire map \(\mathcal{G}\).
Ensure: The representations of the whole graph-based junc-
    tion.
    Obtain the MF results for each sub-graph with Eq. (14);
    Insert the customized global map embedding as a virtual
    vertex into \(\mathcal{G}_{i}^{+}\)to obtain the extended graph \(\mathcal{G}_{i}^{+}\);
    Obtain the PD \(\mathcal{D}_{i}\) for \(\mathcal{G}_{i}^{+}\);
    Calculate the topological signatures from the global PD
    \(\mathcal{D}_{i}\) for individual vertex and edge with Eq. (6);
    Update each vertex feature \(\mathbf{v}_{j}\) using memory \(\mathbf{M e m}_{j}, \forall j \in\)
    \(\mathcal{G}_{i}^{+}\)via Eq. (7);
    for each sub-graph \(\mathcal{G}_{i}^{+}\)do
        for each layer of the GAT module do
            Iterate the embeddings of current graph with MH-
            GAT module;
            Regard the multi-head outputs as the tokens for the
            MoE architecture and calculate the topology-oriented
            slot with Eqs. (15) and (16);
            Route slots to experts for delicate processing with
            Eq. (17);
            Merge the disentangled graph-based results into com-
            pact representations via Eqs. (18a) and (18b);
        end for
    end for
    Readout the vertex-level embeddings to obtain a unified
    graph-level representation for decision-making.
```

disentangled representations obtained from the routing stage. In detail, each expert produces

$$
\mathbf{Y}_{p}=\operatorname{MLP}_{2}\left(\widehat{\mathbf{X}}_{p}^{\mathrm{mh}}\right) \in \mathbb{R}^{\left|\mathcal{N}_{i}^{+}\right| \times d},
$$

where $\mathbf{Y}_{p}$ denotes the output of expert $p$ applied to its corresponding slot. To integrate the outputs from all $P$ experts, a learnable aggregation mechanism is further adopted. A combined weight matrix $\widetilde{\mathbf{Q}}$ serves as the routing coefficient for the $\operatorname{Merge}(\cdot)$ operation in Eq. (12), which can be formulated as

$$
\begin{aligned}
\widetilde{\mathbf{Q}}_{p} & =\frac{\exp \left(\sum_{j \in \mathcal{N}_{i}^{+}} \mathbf{W}_{s p} \cdot \mathbf{T}_{v}(j)\right)_{p}}{\sum_{p=1}^{P} \exp \left(\sum_{j \in \mathcal{N}_{i}^{+}} \mathbf{W}_{s p} \cdot \mathbf{T}_{v}(j)\right)_{p}} \cdot \mathbf{1}_{\left|\mathcal{N}_{i}^{+}\right| \times d}, \\
\widetilde{\mathbf{V}}_{i} & =\sum_{p=1}^{P} \widetilde{\mathbf{Q}}_{p} \odot \mathbf{Y}_{p},
\end{aligned}
$$

where $\mathbf{W}_{s p} \in \mathbb{R}^{1 \times d_{1}}$ is a trainable parameter matrix governing the $p$-th expert fusion strategy. Finally, the aforementioned TGN-TMoE replaces the conventional implementation of Eq. (8b) and Eq. (10a), and the aggregated output $\widetilde{\mathbf{V}}_{i}$ is passed through the readout operator in Eq. (10b) to yield the more fine-grained observation $\mathbf{o}_{i}^{(t)}$ for downstream decision-making module.

Finally, we summarize the overall TGN-TMoE procedure in Algorithm 2.
C. Theoretical Analysis of TGN-TMoE

To theoretically validate the effectiveness of the proposed TMoE-enhanced TGN architecture (TGN-TMoE), we demonstrate its superiority over the State-Of-The-Art (SOTA) TOGL [19] in terms of the Weisfeiler-Lehman (WL) test [57], a widely used criterion for evaluating the discriminative capacity of graph models. The 1-WL test iteratively refines vertex labels by aggregating the labels of each vertex and its immediate neighbors using an injective hash function. This process continues until convergence or a predefined maximum number of iterations is reached. Typically, two graphs are considered 1-WL equivalent if their final vertex labels are indistinguishable. Building on this insight, our proposed TGN-TMoE architecture further enhances expressiveness by introducing topologically guided expert specialization. As shown in the following theorem, TGN-TMoE exceeds the expressiveness of TOGL, thereby inheriting and advancing the theoretical guarantees associated with 1-WL test.

Theorem 1 (Superior Expressiveness of TGN-TMoE). The improved model exhibits superior expressivity power compared to TOGL in distinguishing graphs that satisfy the following conditions:

1) The graphs have identical global topological features (e.g., 0-dimensional and 1-dimensional PD are equal).
2) The graphs differ in their local topological structures (e.g., cycles or connectivity patterns).
3) The graphs are distinguishable by the 1-WL test [57].

We leave the proof in Appendix B.
D. TMoE-Based Decision Making

After obtaining the environmental observations, inspired by [16], we adopt a policy mixture architecture with the previously introduced TSD router to ameliorate the performance of MAPPO in large-scale TSC tasks. In particular, we replace the penultimate layer of both the policy and value networks of MAPPO with the proposed TMoE architecture as well. In detail, we divide each subgraph representation that has been compressed with an MLP layer into $B$ equal-size segments, effectively creating $B$ identifiable "tokens". Mathematically, the resulting policy under the TMoE-enhanced architecture can be modified as

$$
\pi\left(a_{i}^{(t)} \mid \mathbf{o}_{i}^{(t)}\right)=\sum_{b=1}^{B} S_{b}^{P} \pi_{b}\left(a_{i}^{(t)} \mid \mathbf{o}_{i}^{(t)}\right),
$$

where $\pi_{b}\left(a_{i}^{(t)} \mid \mathbf{o}_{i}^{(t)}\right)$ is the expert-specific policy that is comprised by the nonlinear transformation within the TMoE framework.
V. Experimental Results and Discussions
A. Experimental Settings

1) Scenario Settings In this section, we evaluate the performance of TGN-TMoE-enabled large-scale MARL in TSC tasks. As illustrated in Fig. 4, our simulations replicate urban real-world traffic intersections in three representative cases, i.e., "small-scale map with high traffic density"

TABLE II
Environment configurations of each map.
| City | Scale | Duration | No. of Veh | No. of TLC |
| :--- | :--- | :--- | :--- | :--- |
| Shenzhen | 5 × 5 | 1, 200 | > 2,300 | 20 |
| Shanghai | 5 × 5 | 600 | > 1, 200 | 50 |
| Hangzhou | 10 × 10 | 800 | > 4,000 | 92 |


TABLE III
Performance comparison under varying numbers of TMoE experts on the Shenzhen map. Bold values are best results, the italics indicate second-best results.
| No. of Experts | 2 | 4 | 8 | 16 |
| :--- | :--- | :--- | :--- | :--- |
| Fuel | 14.212 | 14.073 | 14.069 | 14.023 |
| $\mathrm{CO}_{2}$ | 334.189 | 330.900 | 330.824 | 329.736 |
| Duration | 195.974 | 196.723 | 193.742 | 189.863 |
| Delay | 89.497 | 88.679 | 87.231 | 87.883 |


(Shenzhen), "small-scale map with moderate traffic density" (Shanghai), and "large-scale map with high traffic density" (Hangzhou). Specifically, the Shenzhen and Shanghai maps, covering 5km × 5km, contain 20 and 50 traffic light agents, respectively. The Hangzhou map spans an area of 10km × 10km and includes approximately 100 signalized intersections. For simplicity and computational efficiency, all three maps retain only the main drivable roads, omitting minor lanes and nonmotorized paths.

The experiments are conducted using the standard traffic simulation platform SUMO [58], which provides high-fidelity vehicle dynamics and flexible traffic network configurations. All algorithms are implemented within the FLOW framework [59], which integrates microscopic traffic simulation with deep RL algorithms, facilitating the construction of complex traffic control scenarios. Traffic flow is generated with SUMO's builtin traffic tool, which assigns each vehicle a unique random route: Shenzhen runs for 1,200 seconds with 2,300 vehicles; Shanghai for 600 seconds with more than 1, 200 vehicles; and Hangzhou for 800 seconds with 4,000 vehicles. This setting ensures diversity in traffic patterns and improves the generalization capability of the learning environment. Notably, these durations are intentionally set to half of the full simulation time to balance data diversity and training efficiency. A summary of the experiment configurations is presented in Table II.

All simulations use a fixed time-step of 1 second, and unless stated otherwise, agents make decisions at each step. During training, each iteration corresponds to a complete simulation episode, and all models are trained for at least 600 iterations. To accelerate data collection and model updates, we employ 15 parallel environments. Accordingly, all subsequent results reported in this paper are averaged across these parallel environments.
2) Algorithmic Settings For TGN-TMoE, the optimal number of experts therein is set as 16 due to its superiority on the Shenzhen traffic network in Table III. For decision making, we adopt the MAPPO with the definitions of state, action, and reward as below.

State: The state primarily involves both the traffic light status and the surrounding traffic flow conditions. The former

![](https://cdn.mathpix.com/cropped/0b741542-5139-465f-a9ca-4fd89ac19432-10.jpg?height=486&width=1742&top_left_y=236&top_left_x=191)
Fig. 4. The map of Shenzhen, Shanghai, and Hangzhou.

regulates traffic conditions in each direction at the controlled intersection and is sequentially packed into a vector, where "1" represents a red light, "0" is a green light, and " $\frac{1}{2}$ " denotes a yellow light. In addition to the current signal phase, the state also includes auxiliary information such as the upcoming phase in each direction and the remaining time of the current phase, which are critical for accurate decisionmaking. Regarding traffic flow, the state incorporates essential features of each lane including the queue length, the average speed of vehicles, and the directional layout of incoming and outgoing. All components are concatenated and supplemented with necessary alignment masks to construct a unified state vector $\mathbf{s}^{(t)}$, serving as the input to the observation processing and decision-making modules.

Action: To streamline the action space, we adopt a binary representation that indicates whether the current traffic light phase should be switched to the next phase within a predefined cycle. Specifically, the action value $a=1$ instructs the agent to switch to the next phase, while $a=0$ indicates maintaining the current phase.

Reward: We design a reward function $\mathcal{R}^{(t)}=-\alpha \mathcal{R}_{\text {sta }}^{(t)}-$ $\beta \mathcal{R}_{\text {wait }}^{(t)}$ with tunable hyperparameters $\alpha>0$ and $\beta>0$, that accounts for both traffic flow efficiency $\mathcal{R}_{\text {sta }}^{(t)}$ and the average waiting time of vehicles $\mathcal{R}_{\text {wait }}^{(t)}$. Consistent with "pressure" [10], $\mathcal{R}_{\text {sta }}^{(t)}$ evaluates the imbalance in vehicle density between incoming and outgoing lanes with

$$
\mathcal{R}_{\mathrm{sta}}^{(t)}=\left|\sum_{l \in \mathcal{L}_{\text {in }}} \frac{x(l, t)}{x_{\max }}-\sum_{l \in \mathcal{L}_{\text {out }}} \frac{x(l, t)}{x_{\max }}\right|,
$$

where $\frac{x(l, t)}{x_{\text {max }}}$ represents the normalized vehicle density for a lane $l$ in the in-lane set $\mathcal{L}_{\text {in }}$ or out-lane set $\mathcal{L}_{\text {out }}$ at $t$. Here, $x(l, t)$ denotes the number of vehicles current queued on lane $l$, reflecting the instantaneous queue length, and $x_{\text {max }}$ is the maximum lane capacity in the map used for normalization. In addition, $\mathcal{R}_{\text {wait }}^{(t)}$ records the cumulative delay on each incoming lane up to time $t$ with $T_{w}(l, t)=\left\{T_{v_{0}}^{l}, \cdots, T_{v_{m}}^{l}\right\}, \forall l \in \mathcal{L}_{\text {in }}$ [13], where $m \in\{1, \cdots, M\}$ denotes the vehicle ID on incoming lane $l$ and $M$ is the total vehicle number in that lane. However, due to limitations in rule-based control, rare events such as collisions may cause unrealistically high delays, which are typically handled by resetting the environment. Nevertheless, frequent environment resets may undermine the diversity of samples for MARL training in large-scale simulations. To address this, we introduce a waiting threshold $T_{\mathrm{tp}}$ to "teleport" vehicles that exceed a rational waiting limit and normalize the reward to prevent training instability caused by sparsely scaled rewards. In other words,

$$
\mathcal{R}_{\text {wait }}^{(t)}=\frac{1}{M T_{\mathrm{tp}}} \sum_{l \in \mathcal{L}_{i n}} \sum_{m=1}^{M} T_{v_{m}}^{l} .
$$

Finally, default parameter settings are summarized in Appendix C.
3) Baselines We adopt some prevalent and SOTA baselines in all three scenarios.

FixedTime: The FixedTime baseline operates on a static timing plan that remains unchanged regardless of varying traffic conditions, representing typical urban traffic systems without advanced traffic signal controllers or RL-based CAV coordination. All signal durations are pre-generated by SUMO and vary across intersections.

GLOSA: GLOSA [26] is a non-DRL method that jointly manages traffic light signals and CAVs. It adjusts the speed of CAVs based on the current traffic light phase and the status of each CAV. In our experiments, GLOSA is integrated with adaptive traffic light controllers for joint control. Phase switching is triggered after detecting sufficient time gaps between successive vehicles, resulting in dynamic phase durations.

PressLight: PressLight [10] is a classical DRL-based model proposed to optimize traffic light signals for improving intersection throughput. The model's state includes the number of vehicles on incoming and outgoing roads. Its reward function leverages the concept of "pressure," which is specifically designed to enhance intersection throughput.

CoTV: CoTV [14] is a cooperative control framework that simultaneously optimizes traffic light signals and CAVs through MAPPO. This model trains TLCs and CAVs separately while maintaining efficient coordination through state information exchange within each intersection's communication range. Such coordination ensures that vehicles can promptly respond to signal changes, thereby reducing traffic reaction latency and substantially enhancing overall road throughput.
4) Evaluation Metrics We consider the following 4 metrics:

TABLE IV
Performance comparison of different methods across three traffic scenarios (i.e., Shanghai, Shenzhen, Hangzhou). Bold values INDICATE THE BEST PERFORMANCE FOR EACH METRIC, WHILE italic VALUES IMPLY THE SECOND-BEST.
| City | Metric | Fixed | GLOSA | PressLight | CoTV | TGN | TTGN | TGN-MoE | TGN-TMoE |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| Shenzhen | Fuel | 17.368 | 17.157 | 14.905 | 14.381 | 15.400 | 15.371 | 15.065 | 14.023 |
|  | $\mathrm{CO}_{2}$ | 408.382 | 403.425 | 350.490 | 338.162 | 362.112 | 361.442 | 354.226 | 329.736 |
|  | Travel Time | 233.174 | 229.737 | 208.489 | 198.533 | 213.193 | 211.428 | 208.819 | 189.863 |
|  | Delay | 131.596 | 128.248 | 101.895 | 93.793 | 107.398 | 106.665 | 103.329 | 87.883 |
| Shanghai | Fuel | 17.866 | 17.922 | 15.624 | 14.770 | 15.281 | 15.308 | 15.119 | 14.844 |
|  | $\mathrm{CO}_{2}$ | 420.090 | 421.410 | 367.389 | 347.312 | 359.327 | 359.950 | 355.515 | 349.044 |
|  | Travel Time | 258.885 | 259.398 | 244.368 | 231.485 | 238.211 | 237.412 | 235.598 | 231.556 |
|  | Delay | 142.193 | 142.956 | 119.236 | 106.027 | 114.217 | 114.438 | 114.417 | 106.875 |
| Hangzhou | Fuel | 12.025 | 12.003 | 12.229 | 11.979 | 12.219 | 12.211 | 12.195 | 12.003 |
|  | $\mathrm{CO}_{2}$ | 282.767 | 282.244 | 350.490 | 281.676 | 287.316 | 287.131 | 286.746 | 282.215 |
|  | Travel Time | 324.725 | 325.043 | 313.843 | 312.734 | 309.821 | 310.101 | 312.402 | 309.800 |
|  | Delay | 119.467 | 119.547 | 117.937 | 113.128 | 116.642 | 116.356 | 116.721 | 112.481 |


![](https://cdn.mathpix.com/cropped/0b741542-5139-465f-a9ca-4fd89ac19432-11.jpg?height=503&width=1775&top_left_y=885&top_left_x=174)
Fig. 5. Episode reward evolution in Shenzhen, Shanghai, and Hangzhou.

Fuel Consumption (L/100km): Fuel consumption is defined as the average amount of fuel (in liters) consumed per 100 kilometers traveled. Lower values generally correspond to higher vehicle speeds and smoother acceleration patterns. In our experiments, fuel consumption is computed using SUMO's default vehicle emission model.
$\mathrm{CO}_{2}$ Emissions (g/km): $\mathrm{CO}_{2}$ emissions demonstrate the average amount of carbon dioxide emitted, measured in grams per kilometer traveled by all vehicles. The corresponding calculations are also based on SUMO's default vehicle emission model.

Travel Time (seconds): Travel time refers to the duration each vehicle takes to complete its trip within the road network. The average travel time is calculated based on vehicles that successfully complete their trips in a given scenario.

Delay (seconds): Delay quantifies the difference between a vehicle's actual travel time and its ideal travel time, which is defined as the duration required to complete a trip at the maximum permitted speed.

## B. Results

1) Performance Comparison We summarize the performance comparison between TGN-TMoE and other baselines in Table IV. It can be observed that TGN-TMoE achieves the best or second-best performance across nearly all metrics in Shenzhen, Shanghai, and Hangzhou. Notably, in the Shenzhen scenario, our model outperforms all baselines on every core metric, highlighting its superior adaptability to complex topologies and dynamic traffic conditions. While TGN, TTGN and TGN-MoE show moderate improvements over the classical TSC methodologies, they still fall short of TGN-TMoE, highlighting the benefit of incorporating topological priors and routing mechanisms in expert allocation. In Shanghai, CoTV slightly outperforms the TGN-TMoE framework and similar results also apply for Hangzhou, the "large-scale map with high traffic density" scenario. The reasons lie in CoTV's dense sensing to quickly respond to traffic changes through vehicle-to-infrastructure communication. However, such communication limits its scalability and practicality in larger urban networks. By contrast, TGN-TMoE offers a topology-aware yet infrastructure-independent solution that yields comparable performance and is more suitable for real-world deployment and generalization across diverse scenarios. The fact further confirms the necessity of TMoE-based decision and observation refinement in structurally heterogeneous environments.
2) Ablation Studies of TGN-TMoE To further validate the effectiveness, we conduct a series of ablation experiments by progressively modifying or simplifying the core components of our TGN-TMoE. Specifically, we compare TGN-TMoE with the original TGN model without any topological enhancement, a topology-enhanced variant (TTGN) that incorporates only

![](https://cdn.mathpix.com/cropped/0b741542-5139-465f-a9ca-4fd89ac19432-12.jpg?height=501&width=1779&top_left_y=226&top_left_x=172)
Fig. 6. The involved vehicle number in Shenzhen, Shanghai, and Hangzhou.

![](https://cdn.mathpix.com/cropped/0b741542-5139-465f-a9ca-4fd89ac19432-12.jpg?height=507&width=1779&top_left_y=838&top_left_x=172)
Fig. 7. MSE loss during training.

the TDA-based structural features, TGN-MoE that integrates a standard mixture-of-experts module.

Besides the numerical results in Table IV, Fig. 5 also depicts the reward trends across three urban traffic scenarios. As shown in the figure, TGN-TMoE achieves consistently higher average rewards and exhibits faster convergence with greater training stability in Shenzhen. However, in the Shanghai and Hangzhou scenarios, the original TGN model unexpectedly yields the highest average rewards during the final training stages. To interpret such phenomenon, we additionally monitor the number of participating vehicles at each time step. The results in Fig. 6 reveal that, under the TGN model, the number of active vehicles in the environment decreases significantly in the later phases of training. Considering the reward function is based on the absolute value of pressure imbalance, this may suggest that MAPPO with TGN implicitly learns a shortcut policy that incurs increased congestion in both incoming and outgoing lanes. Such congestion suppresses the pressure metric, thereby inflating the reward without improving traffic flow. Although TGN appears to outperform other methods in terms of raw reward values in these cases, the underlying traffic dynamics suggest compromised throughput and poor system behavior. In contrast, TGN-TMoE maintains stable traffic participation while achieving favorable reward trends, highlighting its robustness and practical effectiveness. Overall, these findings underscore the importance of structural awareness in traffic signal control. The TSD routing mechanism in TGN-TMoE plays a critical role in enhancing the structure learning for TGN, thereby improving the model's representational capacity and decision-making reliability in complex dynamic environments.

To validate the contribution of individual modules like TDA and MoE, we compare the MSE loss during training, as shown in Fig. 7. The results demonstrate that TGN-TMoE consistently achieves the lowest loss across all scenarios, highlighting its superior capability in graph representation learning. Furthermore, a clear downward in loss can be observed as more structural components (e.g., TDA and MoE) are incrementally introduced into the TGN. The consistent reduction in training loss validates the necessity and effectiveness of each proposed module.
3) Analyses of TGN-TMoE To further understand the representational enhancement of TGN-TMoE, Fig. 8 displays the similarity heatmaps of expert outputs under the TGN-MoE and TGN-TMoE architectures, which are computed based on data collected at a stable stage near the end of training. It can be observed that TGN-TMoE consistently exhibits lower interexpert similarity than its TGN-MoE counterparts, as reflected by the overall darker tone in the heatmaps and stronger contrast between off-diagonal elements. It indicates reduced similarity and greater output diversity among experts, suggesting a higher degree of functional specialization. Quantitatively, TGN-TMoE yields lower mean similarity scores (e.g., 0.205 for TGN-TMoE vs. 0.221 for TGN-MoE) and generally higher

![](https://cdn.mathpix.com/cropped/0b741542-5139-465f-a9ca-4fd89ac19432-13.jpg?height=776&width=1429&top_left_y=232&top_left_x=346)
Fig. 8. The comparisons of expert output similarities between TGN-MoE and TGN-TMoE architectures in Shenzhen.

standard deviations across scenarios (e.g., 0.150 for TGN-TMoE vs. 0.104 for TGN-MoE), supporting the observation that the TSD routing mechanism encourages expert diversity.

Fig. 9 illustrates the local topological structure and expert routing behavior at a selected intersection in Shenzhen. Specifically, Fig. 9(a) shows the extracted subgraph centered on the controlled traffic light, where red vertices indicate directly controlled lanes and black vertices represent adjacent ones. Based on this subgraph, Fig. 9(b) presents the vertex-level topological similarity matrix, revealing groups of vertices with similar connectivity patterns, such as vertices 0 and 2. Figs. 9(c) and 9(d) display the expert weight distributions under the standard MoE and the proposed TMoE models, respectively. Unlike the imbalanced distribution in standard MoE, vertices with similar topological signatures (e.g., 0 and 2) are consistently routed to the same experts with close weights, aligning with the clusters observed in Fig.9(b). Moreover, all experts in TMoE are actively engaged, with weights distributed more evenly across the vertex set, avoiding both over-concentration and inactivity. These results validate that the topology-enhanced routing mechanism in TMoE contributes to robust performance in complex, structure-sensitive traffic signal control tasks.

To validate the expressiveness capabilities of the proposed model, we analyze the hidden vectors fed into the policy module under all three architectures. These vectors are projected into a two-dimensional space using t-SNE for visualization. To ensure diversity, samples are collected from multiple time steps, and their corresponding actions are also recorded for comparison. Each point in Fig. 10 represents an agent with color intensity reflecting the sampling time (lighter indicates earlier). Red circles highlight instances where $a=1$, corresponding to switching to the next signal phase. It can be observed that compared to TTGN and TGN-MoE, the incremental involvement of MoE and topology-aware routing in TGN-TMoE yields more distinct separability between $a=1$

TABLE V
Performance of TGN-TMoE under different control intervals (l.e., 1s, 3s, 5s, 10s.) in Shenzhen. Bold values indicate the best PERFORMANCE FOR EACH METRIC, SHOWING THE IMPACT OF CONTROL FREQUENCY ON SYSTEM EFFICIENCY.
| Metric | 1s | 3s | 5s | 10s |
| :--- | :--- | :--- | :--- | :--- |
| Fuel | 14.023 | 14.871 | 14.534 | 14.819 |
| CO2 | 329.736 | 349.676 | 341.741 | 348.458 |
| Duration | 189.863 | 206.400 | 204.930 | 206.165 |
| Delay | 87.883 | 100.982 | 97.325 | 101.035 |


samples and others. Specifically, the $a=1$ samples tend to cluster within a more compact region in the projected space, indicating that the model consistently embeds structurally similar, decision-relevant states into a coherent neighborhood. Such tight clustering confirms the stability and generalization ability of TMoE in improving representation quality and structure-aware decision-making.

To further assess the impact of control frequency on system performance, we evaluate TGN-TMoE under different control intervals (1s, 3s, 5s, and 10s) in the map of Shenzhen. As shown in Table V, the 1s interval achieves the best performance across all key metrics, demonstrating that highfrequency control enables timely responses to traffic dynamics and enhances overall efficiency. On the other hand, while high-frequency control improves performance, it also increases computational and operational overhead. These findings suggest future directions in developing frequency-aware and adaptive scheduling mechanisms for efficient and sustainable multiagent TSC.

## VI. Conclusions and Future Works

In this paper, we have proposed a topology-aware dynamic graph model, TGN-TMoE, which integrates a topologyenhanced mechanism and a mixture-of-experts architecture

![](https://cdn.mathpix.com/cropped/0b741542-5139-465f-a9ca-4fd89ac19432-14.jpg?height=1188&width=1429&top_left_y=238&top_left_x=337)
Fig. 9. Illustration of the local topological structure and routing behavior of the model at a randomly selected intersection in Shenzhen.

![](https://cdn.mathpix.com/cropped/0b741542-5139-465f-a9ca-4fd89ac19432-14.jpg?height=621&width=1719&top_left_y=1543&top_left_x=202)
Fig. 10. t-SNE visualizations of agent representation distributions over time in Shenzhen using TGN, TGN-MoE, and TGN-TMoE architectures.

into TGN to enhance the modeling capacity of DGNNs in TSC tasks. Specifically, we model urban road networks as dynamic graphs, where vertices represent roads, edges denote road connections, and changing traffic flow states are treated as dynamic vertex features. Given the scale and heterogeneity of TSC graphs, we propose to incorporate TDA into the TGN framework and introduce a topology-sensitive TSD routing mechanism to construct a TMoE. The TSD mechanism assigns vertices to experts based on subgraph topological features, enabling each expert to specialize in structurally similar rather than spatially adjacent vertices. We have also theoretically demonstrated that TGN-TMoE achieves at least a capacity comparable to TOGL and outperforms it in certain structuresensitive tasks. Extensive simulations in three real-world sce-
narios validate the model's superiority and effectiveness in large-scale TSC tasks, in terms of systematic performance, feature representation, expert specialization, and policy interpretability.

While TGN-TMoE achieves promising outcomes, our findings also indicate that further performance gains may depend on vehicle-infrastructure coordination. Undoubtedly, the highly dynamic topology between vehicles and infrastructure poses additional challenges for TGN-TMoE. However, the proposed model's enhanced capacity for dynamic graph learning is expected to contribute meaningfully to future advances in this domain.

## Appendix A <br> The Embedding Functions for Persistence Diagrams

In this paper, aligned with the methodology in Ref. [19], we adopt some differentiable embedding functions for computing $\Psi$ from an interval $(b, d)$, including rational hat function [53], triangle point transformation, Gaussian point transformation and line point transformation [52].

Definition 1 (Triangle Point Transformation). The Triangle Point Transformation maps a point $p=(b, d)$ from a persistence diagram to a fixed-dimensional vector using a triangular function. The transformation is defined as

$$
\Psi_{\Lambda}(p)=\left[\Lambda_{p}\left(t_{1}\right), \Lambda_{p}\left(t_{2}\right), \ldots, \Lambda_{p}\left(t_{q}\right)\right]^{T},
$$

where $t_{1}, t_{2}, \ldots, t_{q} \in \mathbb{R}$ are fixed sampling points, and the triangular function $\Lambda_{p}(t)$ is given by

$$
\Lambda_{p}(t)=\max \{0, d-|t-b|\} .
$$

Typically, this triangle point transformation function emphasizes the local response of point $p$ to the predefined sampling points $t_{i}$. By adjusting the locations of sampling points, the transformation can focus on different regions of the persistence diagram, allowing for a tailored representation of local topology.

Definition 2 (Gaussian Point Transformation). The Gaussian Point Transformation uses a Gaussian kernel to map a point $p=(b, d)$ from a PD to a fixed-dimensional vector. The transformation is defined as

$$
\Psi_{\Gamma}(p)=\left[\Gamma_{p}\left(t_{1}\right), \Gamma_{p}\left(t_{2}\right), \ldots, \Gamma_{p}\left(t_{q}\right)\right]^{T},
$$

where $t_{1}, t_{2}, \ldots, t_{q} \in \mathbb{R}^{2}$ are fixed sampling points, and the Gaussian kernel $\Gamma_{p}(t)$ is given by

$$
\Gamma_{b, d}(t)=\exp \left(-\frac{\|p-t\|_{2}^{2}}{2 \sigma^{2}}\right) .
$$

Here, $\|p-t\|_{2}$ is the Euclidean distance between $p$ and $t$, and $\sigma>0$ is the bandwidth parameter that controls the smoothness of the kernel.

The Gaussian kernel provides a smooth similarity measure between a point $p$ and the predefined sampling points $t_{i}$. The parameter $\sigma$ controls the bandwidth of the kernel, influencing the degree of locality in the embedding. A smaller $\sigma$ results in sharper responses, emphasizing local topological features near the sampling points, while a larger $\sigma$ smooths the representation, capturing broader and more global characteristics of the persistence diagram. The sampling points $t_{i}$ can also be adjusted to focus on specific regions of interest, providing a highly flexible and adaptive embedding method suitable for noisy or complex data.

Definition 3 (Line Point Transformation). The Line Point Transformation maps a point $p=(b, d)$ from a PD to a fixeddimensional vector by projecting it onto a set of predefined lines. The transformation is defined as

$$
\Psi_{L}(p)=\left[L_{\Delta_{1}}(p), L_{\Delta_{2}}(p), \ldots, L_{\Delta_{q}}(p)\right]^{T},
$$

where $\Delta_{1}, \Delta_{2}, \ldots, \Delta_{q}$ are predefined lines in $\mathbb{R}^{2}$, and the projection onto a line $\Delta$ is given by

$$
L_{\Delta}(p)=\left\langle p, e_{\Delta}\right\rangle+b_{\Delta} .
$$

Here, $e_{\Delta} \in \mathbb{R}^{2}$ is the direction vector of the line $\Delta$, and $b_{\Delta} \in \mathbb{R}$ is its bias term.

This linear point transformation captures the directional characteristics of points in a PD by projecting them onto lines defined by direction vectors $e_{\Delta}$ and offsets $b_{\Delta}$. The choice of $e_{\Delta}$ and $b_{\Delta}$ plays a crucial role in determining which directional features are emphasized.

Definition 4 (Rational Hat Transformation). The Rational Hat Structure Transformation maps a point $p=(b, d)$ from a PD into a vector space while preserving local topology features and enhancing the distinction of short-lived features. The function is defined as

$$
\Psi_{r a t}(p ; \mu, r, q)=\frac{1}{1+\|p-\mu\|_{q}}-\frac{1}{1+\left|r-\|p-\mu\|_{q}\right|},
$$

where $\mu=\left(\mu_{0}, \mu_{1}\right)$ defines the center point of focus, $r$ controls the effective influence radius, and $q$ specifies the type of norm used to compute distances (e.g., $q=2$ for Euclidean distance or $q=1$ for Manhattan distance).

The rational hat transformation function is constructed to emphasize local features by assigning higher weights to points near $\mu$ through the first term $\frac{1}{1+\|x-\mu\|_{q}}$, while the second term $\frac{1}{1+\left|r-\|x-\mu\|_{q}\right|}$ introduces a negative feedback mechanism that attenuates contributions from points farther away or those near the radius $r$.

## Appendix B <br> Proof of Theorem 1

Essentially, for any graph $\mathcal{G}$, our improved model can be expressed as a composite function

$$
F\left(\hat{\mathbf{V}}, \mathbf{T}_{v}\right)=f_{3}\left(\mathbf{T}_{v}\right) f_{2}\left(f_{1}\left(\mathbf{T}_{v}\right)^{\mathbf{\top}} \cdot \hat{\mathbf{V}}\right),
$$

where $\widehat{\mathbf{V}} \in \mathbb{R}^{H \times N \times d}$ denotes the multi-head output from the GAT-based module (i.e., the TGN model) and $\mathbf{T}_{v} \in \mathbb{R}^{N \times d_{1}}$ is the topological feature (PD representation) obtained via Eq. (6). Here, $d$ denotes the dimension of vertex features, $N$ is the number of vertices in $\mathcal{G}$, and $H$ represents the number of GAT heads. $f_{1}(\cdot)$ is the topology-based weight mapping
function that produces routing scores from $\mathbf{T}_{v}$, corresponding to the Route $(\cdot)$ module in TMoE. $f_{2}(\cdot)$ represents the expert transformation, aligned with $\operatorname{Proj}(\cdot)$ in TMoE, which operates on the weighted combination of $\widehat{\mathbf{V}}$ and $\mathbf{T}_{v} . f_{3}(\cdot)$ denotes the topology-guided fusion function, as formulated in Eq. (18b), and together with $f_{2}$ constitutes the implementation of Merge(⋅) in our proposed TMoE architecture.

To establish a formal comparison, we consider the representation learning in TOGL, where the TOGL embedding can be abstractly represented as

$$
\tilde{\mathbf{V}}=f\left(\mathbf{V}, \mathbf{T}_{v}, \mathcal{G}\right),
$$

where $f$ denotes the topology-aware graph representation function, like GAT. Our target is to demonstrate that the proposed model achieves superior representational capacity relative to TOGL. Beforehand, we introduce the following lemmas.

Lemma 1 (Injectivity of $f_{1}$ ). Consider the normalized topological feature vector $\mathbf{T}_{v} \in \mathbb{R}^{N \times d_{1}}$ satisfying $\left|\mathbf{T}_{v}\right|=1$. Given a randomly initialized weight matrix $\mathbf{W}_{1} \in \mathbb{R}^{d_{1} \times H \times P}$ viewed as a linear transformation, and since $f_{1}$ involves computing softmax along the first dimension of the product, we reshape it into matrices $\widehat{\mathbf{W}}_{1}^{d_{1} \times H \times P}$ and $\widetilde{\mathbf{W}}_{1}^{d_{1} \times(H P)}$. If $\operatorname{rank}\left(\widetilde{\mathbf{W}}_{1}\right)=d_{1}$ and $\operatorname{rank}\left[\widetilde{\mathbf{W}}_{1}, \mathbf{1}_{H \times P}\right]=d_{1}+1$, then $f_{1}\left(\mathbf{T}_{v}^{1}\right) \neq f_{1}\left(\mathbf{T}_{v}^{2}\right)$ for any distinct vectors $\mathbf{T}_{v}^{1} \neq \mathbf{T}_{v}^{2}$.

Proof. We proceed by contradiction. Suppose there exist distinct vectors $\mathbf{T}_{v}^{1} \neq \mathbf{T}_{v}^{2}$ such that $f_{1}\left(\mathbf{T}_{v}^{1}\right)=f_{1}\left(\mathbf{T}_{v}^{2}\right)$, we have Eq. (31).

Taking the natural logarithm on both sides, (31) can be rewritten as

$$
\begin{aligned}
& \ln \left[\frac{\sum_{k=1}^{H} \exp \left(\mathbf{T}_{v}^{2} \widehat{\mathbf{W}}_{1 k}\right)}{\sum_{k=1}^{H} \exp \left(\mathbf{T}_{v}^{1} \widehat{\mathbf{W}}_{1 k}\right)}\right]+\left[\mathbf{T}_{v}^{1} \widehat{\mathbf{W}}_{10}, \cdots, \mathbf{T}_{v}^{1} \widehat{\mathbf{W}}_{1 H}\right]^{\top} \\
& =\left[\mathbf{T}_{v}^{2} \widehat{\mathbf{W}}_{10}, \cdots, \mathbf{T}_{v}^{2} \widehat{\mathbf{W}}_{1 H}\right]^{\top}
\end{aligned}
$$

Since $\mathbf{T}_{v}^{1} \neq \mathbf{T}_{v}^{2}$, we can define $c=\ln \left[\frac{\sum_{k=1}^{h} \exp \left(\mathbf{T}_{v}^{2} \widehat{\mathbf{W}}_{1 k}\right)}{\sum_{k=1}^{h} \exp \left(\mathbf{T}_{v}^{1} \widehat{\mathbf{W}}_{1 k}\right)}\right]$ and obtain $\mathbf{T}_{v}^{1} \widehat{\mathbf{W}}_{1 k}+c=\mathbf{T}_{v}^{2} \widehat{\mathbf{W}}_{1 k}, \forall k$, which implies

$$
\begin{aligned}
& \frac{1}{c}\left(\mathbf{T}_{v}^{2}-\mathbf{T}_{v}^{1}\right) \widehat{\mathbf{W}}_{1 k}=1 \Longrightarrow \frac{1}{c}\left(\mathbf{T}_{v}^{2}-\mathbf{T}_{v}^{1}\right) \widehat{\mathbf{W}}_{1}=\mathbf{1}_{N \times H \times P} \\
& \Longrightarrow \frac{1}{c}\left(\mathbf{T}_{v}^{2}-\mathbf{T}_{v}^{1}\right) \widetilde{\mathbf{W}}_{1}=\mathbf{1}_{N \times(H P)}
\end{aligned}
$$

However, since $\operatorname{rank}\left[\widetilde{\mathbf{W}}_{1}, \mathbf{1}_{H \times P}\right]=d_{1}+1$, the all-ones vector is not in the column space of $\widetilde{\mathbf{W}}_{1}$. Therefore, there cannot exist a scalar $\frac{1}{c}$ that makes Eq. (33) hold. The contradiction with our initial assumption ensures the injectivity of $f_{1}$. $\square$

It is worth noting that due to the random initialization of parameters and our implementation where $d_{1} \leqslant H P$, the assumptions, $\operatorname{rank}\left(\widetilde{\mathbf{W}}_{1}\right)=d_{1}$ and $\operatorname{rank}\left[\widetilde{\mathbf{W}}_{1}, \mathbf{1}_{H \times P}\right]=d_{1}+1$, can be guaranteed in our research [60]. Similarly, we can guarantee the injectivity of $f_{3}$ by the following lemma.

Lemma 2 (Injectivity of $f_{3}$ ). Consider the normalized topological feature vector $\mathbf{T}_{v} \in \mathbb{R}^{N \times d_{1}}$ satisfying $\left|\mathbf{T}_{v}\right|=1$. Given a randomly initialized weight matrix $\mathbf{W}_{3} \in \mathbb{R}^{d_{1} \times H \times P}$ viewed as a linear transformation, and since $f_{1}$ involves computing softmax along the second dimension of the product, we reshape it into matrices $\widehat{\mathbf{W}}_{3}^{d_{1} \times H \times P}$ and $\widetilde{\mathbf{W}}_{1}^{d_{1} \times(H P)}$. If $\operatorname{rank}\left(\widetilde{\mathbf{W}}_{3}\right)=d_{1}$ and $\operatorname{rank}\left[\widetilde{\mathbf{W}}_{3}, \mathbf{1}_{H \times P}\right]=d_{1}+1$, then $f_{3}\left(\mathbf{T}_{v}^{1}\right) \neq f_{1}\left(\mathbf{T}_{v}^{2}\right)$ for any distinct vectors $\mathbf{T}_{v}^{1} \neq \mathbf{T}_{v}^{2}$.

Using these Lemmas, we can ensure the injectivity of the composite function $F\left(\widehat{\mathbf{V}}, \mathbf{T}_{v}\right)$. Next, we are ready to prove the Theorem.

Proof. TOGL possesses expressive power consistent with or even exceeding that of 1-WL [19], on the basis of an injective $f$ in Eq. (30). As demonstrated by the preceding lemmas, our modified module in Eq. (29) still preserves the property of injectivity.

Let $\mathcal{G}_{1}=\left\langle\mathcal{V}_{1}, \mathcal{E}_{1}\right\rangle$ and $\mathcal{G}_{2}=\left\langle\mathcal{V}_{2}, \mathcal{E}_{2}\right\rangle$ be two graphs satisfying the conditions of the theorem. TOGL represents these graphs using static embeddings that combine vertex features and global topological features. If $\mathcal{G}_{1}$ and $\mathcal{G}_{2}$ have identical global topology, like the same global Betti number, while differing in multiple local features, TOGL cannot distinguish between them.

In our improved model, the MH-GAT generates diverse embeddings $\hat{\mathbf{v}}_{j}^{(h)}$ for each vertex in the $h$-th head. Due to the embedding functions of TDA, the generated vertex-level topological representations contain rich local topological information, such as their contributions to cycles or connectivity patterns. Based on the vertex-level topological signatures, the SoftMoE module then dynamically dispatches graph-level tokens to experts. For the generation of slots, we can regard it as selecting a specific topological pattern from the vertexlevel topological signatures, which is similar to highlighting a series of vertices that own identical topological signatures. The dynamic assignment allows the model to focus on specific local topological patterns, such as distinct cycles or connectivity substructures. If the local topological signatures of two graphs are different, the model will generate different embeddings for vertices within the two graphs, that is,

$$
\tilde{\mathbf{V}}_{j}^{\mathcal{G}_{1}} \neq \tilde{\mathbf{V}}_{j}^{\mathcal{G}_{2}}, \quad \text { if } \mathbf{T}_{j}^{\mathcal{G}_{1}} \neq \mathbf{T}_{j}^{\mathcal{G}_{2}} .
$$

$$
\begin{aligned}
& \frac{1}{\sum_{k=1}^{H} \exp \left(\mathbf{T}_{v}^{1} \widehat{\mathbf{W}}_{1 j}\right)}\left[\exp \left(\mathbf{T}_{v}^{1} \widehat{\mathbf{W}}_{10}\right), \cdots, \exp \left(\mathbf{T}_{v}^{1} \widehat{\mathbf{W}}_{1 H}\right)\right]^{\top}=\frac{1}{\sum_{k=1}^{H} \exp \left(\mathbf{T}_{v}^{2} \widehat{\mathbf{W}}_{1 j}\right)}\left[\exp \left(\mathbf{T}_{v}^{2} \widehat{\mathbf{W}}_{10}\right), \cdots, \exp \left(\mathbf{T}_{v}^{2} \widehat{\mathbf{W}}_{1 H}\right)\right]^{\top}, \\
& \Longrightarrow \frac{\sum_{k=1}^{H} \exp \left(\mathbf{T}_{v}^{2} \widehat{\mathbf{W}}_{1 j}\right)}{\sum_{j=1}^{H} \exp \left(\mathbf{T}_{v}^{1} \widehat{\mathbf{W}}_{1 j}\right)}\left[\exp \left(\mathbf{T}_{v}^{1} \widehat{\mathbf{W}}_{10}\right), \cdots, \exp \left(\mathbf{T}_{v}^{1} \widehat{\mathbf{W}}_{1 H}\right)\right]^{\top}=\left[\exp \left(\mathbf{T}_{v}^{2} \widehat{\mathbf{W}}_{10}\right), \cdots, \exp \left(\mathbf{T}_{v}^{2} \widehat{\mathbf{W}}_{1 H}\right)\right]^{\top} .
\end{aligned}
$$

Thus, the improved model produces embeddings that differentiate $\mathcal{G}_{1}$ and $\mathcal{G}_{2}$ based on their local topology, achieving greater expressiveness than TOGL in these scenarios. $\square$

## Appendix C <br> The hyper-parameters list

In our experiments, we adopt the hyperparameter configurations summarized in Table VI, which are consistent with the settings in Refs. [14], [16], [19], [54]. These values have been empirically validated to achieve stable training and competitive performance in our large-scale TSC tasks.

TABLE VI
Hyperparameter Settings for Model Training.
| TGN-TMoE Module |  |
| :--- | :--- |
| No. of GAT layers | 2 |
| No. of GAT heads $(H)$ | 4 |
| No. of experts in TMoE ( $P$ ) | 16 |
| No. of filtrations in TDA $(U)$ | 12 |
| Dimension of raw feature ( $d_{0}$ ) | 7 |
| Dimension of TDA feature ( $d_{1}$ ) | 7 |
| Dimension of TGN's output ( $d$ ) | 7 |
| Dimension of readout layer ( $d_{o}$ ) | 28 |
| MAPPO Module |  |
| No. of experts in TMoE ( $P$ ) | 16 |
| Output dimension of TMoE | 64 |
| First layer size | $(28,128)$ |
| Third layer size | $(64,1)$ |
| Activation function | Tanh |
| Overall Training Settings |  |
| No. of parallel envs | 15 |
| GAE lambda ( $\lambda$ ) | 0.97 |
| Discount factor $(\gamma)$ | 0.99 |
| Clipping parameter ( $\epsilon$ ) | 0.3 |
| Entropy coeff ( $\iota$ ) | 0.003 |
| Number of SGD iterations | 5 |
| Learning rate | $5 \times 10^{-4}$ |
| Shared parameters | True |


## References

[1] Y. Zhang, C. Li, T. H. Luan, et al., "A mobility-aware vehicular caching scheme in content centric networks: Model and optimization," IEEE Trans. Veh. Technol., vol. 68, no. 4, pp. 3100-3112, 2019.
[2] G. Dimitrakopoulos and P. Demestichas, "Intelligent transportation systems," IEEE Veh. Technol. Mag., vol. 5, no. 1, pp. 77-84, 2010.
[3] W. Zhang, L. Zhang, J. Han, et al., "Irregular traffic time series forecasting based on asynchronous spatio-temporal graph convolutional networks," in Proc. SIGKDD, Barcelona, Spain, Aug. 2024.
[4] X. Liang, X. Du, G. Wang, et al., "A deep reinforcement learning network for traffic light cycle control," IEEE Trans. Veh. Technol., vol. 68, no. 2, pp. 1243-1253, 2019.
[5] A. J. Miller, "Settings for fixed-cycle traffic signals," J. Oper. Res. Soc., vol. 14, no. 4, pp. 373-386, 1963.
[6] N. H. Gartner and C. Stamatiadis, "Arterial-based control of traffic flow in urban grid networks," Math. Comput. Model., vol. 35, no. 5-6, pp. 657-671, 2002.
[7] A. Haydari and Y. Yılmaz, "Deep reinforcement learning for intelligent transportation systems: A survey," IEEE Trans. Intell. Transp. Syst., vol. 23, no. 1, pp. 11-32, 2022.
[8] H. Wei, G. Zheng, H. Yao, et al., "Intellilight: A reinforcement learning approach for intelligent traffic light control," in Proc. SIGKDD, London, UK, Aug. 2018.
[9] P. Varaiya, "Max pressure control of a network of signalized intersections," Transp. Res. Part C Emerg. Technol., vol. 36, pp. 177-195, 2013.
[10] H. Wei, C. Chen, G. Zheng, et al., "Presslight: Learning max pressure control to coordinate traffic signals in arterial network," in Proc. SIGKDD, Anchorage, AK, USA, Aug. 2019.
[11] K. Zhang, Z. Yang, and T. Başar, "Multi-agent reinforcement learning: A selective overview of theories and algorithms," Handb. Reinforcement Learn. Control, pp. 321-384, 2021.
[12] H. Wei, G. Zheng, V. Gayah, et al., "Recent advances in reinforcement learning for traffic signal control: A survey of models and evaluation," SIGKDD Explor. Newsl., vol. 22, no. 2, p. 12-18, Jan. 2021.
[13] K. Zhang, Z. Cui, and W. Ma, "A survey on reinforcement learningbased control for signalized intersections with connected automated vehicles," Transp. Rev., vol. 44, no. 6, pp. 1187-1208, 2024.
[14] J. Guo, L. Cheng, and S. Wang, "CoTV: Cooperative control for traffic light signals and connected autonomous vehicles using deep reinforcement learning," IEEE Trans. Intell. Transp. Syst., vol. 24, no. 10, pp. 10501-10512, 2023.
[15] F.-X. Devailly, D. Larocque, and L. Charlin, "IG-RL: Inductive graph reinforcement learning for massive-scale traffic signal control," IEEE Trans. Intell. Transp. Syst., vol. 23, no. 7, pp. 7496-7507, 2022.
[16] J. S. Obando Ceron, G. Sokar, T. Willi, et al., "Mixtures of experts unlock parameter scaling for deep RL," in Proc. ICML, Vienna, Austria, Jul. 2024.
[17] E. Rossi, B. Chamberlain, F. Frasca, et al., "Temporal graph networks for deep learning on dynamic graphs," in Proc. ICML 2020 Workshop on Graph Representation Learning, Virtual Edition, Jul. 2020.
[18] D. Green, K. Lewis, J. Ward, et al., Guide to traffic management part 6: intersections, interchanges and crossings management, 2020, no. AGTM06-20.
[19] M. Horn, E. De Brouwer, M. Moor, et al., "Topological graph neural networks," in Proc. ICLR, Virtual Edition, Apr. 2021.
[20] E. Munch, "A user's guide to topological data analysis," J. Learn. Anal., vol. 4, no. 2, pp. 47-61, 2017.
[21] A. Hatcher, Algebraic Topology. Cambridge: Cambridge University Press, 2002.
[22] B. Zhang, C. Fan, S. Liu, et al., "The expressive power of graph neural networks: A survey," IEEE Trans. Knowl. Data Eng., vol. 37, no. 3, pp. 1455-1474, 2025.
[23] W. Cai, J. Jiang, F. Wang, et al., "A survey on mixture of experts in large language models," IEEE Trans. Knowl. Data Eng., vol. 37, no. 7, pp. 3896-3915, 2025.
[24] J. Puigcerver, C. R. Ruiz, B. Mustafa, et al., "From sparse to soft mixtures of experts," in Proc. ICLR, Vienna, Austria, May 2024.
[25] T. K. Rusch, B. P. Chamberlain, M. W. Mahoney, et al., "Gradient gating for deep multi-rate learning on graphs," in Proc. ICLR, Kigali, Rwanda, May 2023.
[26] H. Suzuki and Y. Marumo, "A new approach to green light optimal speed advisory (GLOSA) systems for high-density traffic flowe," in Proc. ITSC. Maui, HI, USA: IEEE, Nov. 2018.
[27] A. G. Sims and K. W. Dobinson, "The sydney coordinated adaptive traffic (SCAT) system philosophy and benefits," IEEE Trans. Veh. Technol., vol. 29, no. 2, pp. 130-137, 1980.
[28] J. Ault, J. P. Hanna, and G. Sharon, "Learning an interpretable traffic signal control policy," in Proc. AAMAS, Virtual Edition, May 2020.
[29] V. Mnih, "Playing Atari with deep reinforcement learning," in Proc. NeurIPS, Lake Tahoe, NV, USA, Dec. 2013.
[30] A. Kouvelas, J. Lioris, S. A. Fayazi, et al., "Maximum pressure controller for stabilizing queues in signalized arterial networks," Transp. Res. Rec., vol. 2421, no. 1, pp. 133-141, 2014.
[31] C. Chen, H. Wei, N. Xu, et al., "Toward a thousand lights: Decentralized deep reinforcement learning for large-scale traffic signal control," in Proc. AAAI, New York, NY, USA, Feb. 2020.
[32] Q. Sun, L. Zhang, H. Yu, et al., "Hierarchical reinforcement learning for dynamic autonomous vehicle navigation at intelligent intersections," in Proc. SIGKDD, Long Beach, CA, USA, Aug. 2023.
[33] M. Wang, L. Wu, M. Li, et al., "Meta-learning based spatial-temporal graph attention network for traffic signal control," Knowl-based Syst., vol. 250, p. 109166, 2022.
[34] H. Wei, N. Xu, H. Zhang, et al., "Colight: Learning network-level cooperation for traffic signal control," in Proc. CIKM, Beijing, China, Nov. 2019.
[35] P. Veličković, G. Cucurull, A. Casanova, et al., "Graph attention networks," in Proc. ICLR, Vancouver, BC, Canada, Apr. 2018.
[36] T. Wang, Z. Zhu, J. Zhang, et al., "A large-scale traffic signal control algorithm based on multi-layer graph deep reinforcement learning," Transp. Res. Part C Emerg. Technol., vol. 162, p. 104582, 2024.

[37] J. Skarding, B. Gabrys, and K. Musial, "Foundations and modeling of dynamic networks using dynamic graph neural networks: A survey," IEEE Access, vol. 9, pp. 79 143-79 168, May 2021.
[38] F. Christianos, G. Papoudakis, M. A. Rahman, et al., "Scaling multiagent reinforcement learning with selective parameter sharing," in Proc. ICML, Virtual Edition, Jul. 2021.
[39] R. A. Jacobs, M. I. Jordan, S. J. Nowlan, et al., "Adaptive mixtures of local experts," Neural Comput., vol. 3, no. 1, pp. 79-87, 1991.
[40] S. Roller, S. Sukhbaatar, J. Weston, et al., "Hash layers for large sparse models," Dec. 2021.
[41] M. Lewis, S. Bhosale, T. Dettmers, et al., "Base layers: Simplifying training of large, sparse models," in Proc. ICML, Virtual Edition, Jul. 2021.
[42] E. Bengio, P.-L. Bacon, J. Pineau, et al., "Conditional computation in neural networks for faster models," in Proc. ICLR, San Juan, Puerto Rico, May 2015.
[43] N. Shazeer, A. Mirhoseini, K. Maziarz, et al., "Outrageously large neural networks: The sparsely-gated mixture-of-experts layer," in Proc. ICLR, Toulon, France, Apr. 2017.
[44] W. Fedus, B. Zoph, and N. Shazeer, "Switch transformers: Scaling to trillion parameter models with simple and efficient sparsity," J. Mach. Learn. Res., vol. 23, no. 120, pp. 1-39, 2022.
[45] Y. Zhou, T. Lei, H. Liu, et al., "Mixture-of-experts with expert choice routing," in Proc. NeurIPS, New Orleans, LA, USA, Nov. 2022.
[46] S. Chen, Z. Jie, and L. Ma, "LLaVa-MoLE: Sparse mixture of lora experts for mitigating data conflicts in instruction finetuning mllms," arXiv preprint arXiv:2401.16160, 2024.
[47] M. Reisser, C. Louizos, E. Gavves, et al., "Federated mixture of experts," in Proc. ICLR, Vienna, Austria, May 2021.
[48] T. Willi, J. S. O. Ceron, J. N. Foerster, et al., "Mixture of experts in a mixture of RL settings," in Proc. RLC, Amherst, MA, USA, Aug. 2024.
[49] Q. Hao, W. Huang, T. Feng, et al., "GAT-MF: Graph attention mean field for very large scale multi-agent reinforcement learning," in Proc. SIGKDD, Long Beach, CA, USA, Aug. 2023.
[50] J. Schulman, P. Moritz, S. Levine, et al., "High-dimensional continuous control using generalized advantage estimation," in Proc. ICLR, San Juan, Puerto Rico, May 2016.
[51] H. Edelsbrunner, D. Letscher, and A. Zomorodian, "Topological persistence and simplification," Discrete Comput. Geom., vol. 28, pp. 511-533, 2002.
[52] M. Carrière, F. Chazal, Y. Ike, et al., "Perslay: A neural network layer for persistence diagrams and new graph topological signatures," in Proc. AISTATS, Virtual Edition, Aug. 2020.
[53] C. D. Hofer, R. Kwitt, and M. Niethammer, "Learning representations of persistence barcodes," J. Mach. Learn. Res., vol. 20, no. 126, pp. 1-45, 2019.
[54] J. Zhu, R. Li, X. Chen, et al., "Semantics-enhanced temporal graph networks for content popularity prediction," IEEE Trans. Mob. Comput., vol. 23, no. 8, pp. 8478-8492, 2024.
[55] J. Chung, C. Gulcehre, K. Cho, et al., "Empirical evaluation of gated recurrent neural networks on sequence modeling," in Proc. NeurIPS, Montreal, QC, Canada, Dec. 2014.
[56] S. Brody, U. Alon, and E. Yahav, "How attentive are graph attention networks?" in Proc. ICLR, Virtual Edition, Apr. 2022.
[57] B. Weisfeiler and A. Leman, "The reduction of a graph to canonical form and the algebra which appears therein," Nauchno-Technicheskaya Informatsia, Ser. 2, vol. 2, no. 9, pp. 12-16, 1968.
[58] P. A. Lopez, M. Behrisch, L. Bieker-Walz, et al., "Microscopic traffic simulation using SUMO," in Proc. ITSC, Maui, HI, USA, Nov. 2018.
[59] C. Wu, A. R. Kreidieh, K. Parvate, et al., "Flow: A modular learning framework for mixed autonomy traffic," IEEE Trans. Robot., vol. 38, no. 2, pp. 1270-1286, 2021.
[60] D. Han, Y. Pu, Z. Xia, et al., "Bridging the divide: Reconsidering softmax and linear attention," in Proc. NeurIPS, Vancouver, CA, Canada, Dec. 2024.

[^0]:    Rongpeng Li and Jianhang Zhu and Jiahao Huang are with the College of Information Science and Electronic Engineering, Zhejiang University, Hangzhou 310027, China (e-mail: \{lirongpeng; zhujh20; 22331083\}@zju.edu.cn).

    Zhifeng Zhao is with Zhejiang Lab, Hangzhou, China as well as the College of Information Science and Electronic Engineering, Zhejiang University, Hangzhou 310027, China (e-mail: zhaozf@zhejianglab.com).

    Honggang Zhang is with City University of Macau, Macau, China (email: hgzhang@cityu.edu.mo).

[^1]:    ${ }^{1}$ For simplicity, unless explicitly emphasized, we omit the superscript $i$ and the timestamp $t$ of $\mathbf{v}_{j}^{i}(t), \mathbf{e}_{j k}^{i}(t)$, and $A_{j k}^{i}$ hereafter with the understanding that all terms refer to agent $i$ at time $t$.
    ${ }^{2}$ To differentiate it from the graph constructed by the conventional method, we use the term sub-graph to refer to $\mathcal{G}_{i}$ hereafter.

