# cMALC-D: Contextual Multi-Agent LLM-Guided Curriculum Learning with Diversity-Based Context Blending 

Anirudh Satheesh ${ }^{1}$ Keenan Powell ${ }^{1}$ Hua Wei ${ }^{2}$


#### Abstract

Many multi-agent reinforcement learning (MARL) algorithms are trained in fixed simulation environments, making them brittle when deployed in real-world scenarios with more complex and uncertain conditions. Contextual MARL (cMARL) addresses this by parameterizing environments with context variables and training a context-agnostic policy that performs well across all environment configurations. Existing cMARL methods attempt to use curriculum learning to help train and evaluate context-agnostic policies, but they often rely on unreliable proxy signals, such as value estimates or generalized advantage estimates that are noisy and unstable in multi-agent settings due to inter-agent dynamics and partial observability. To address these issues, we propose Contextual Multi-Agent LLM-Guided Curriculum Learning with Diversity-Based Context Blending (cMALC-D), a framework that uses Large Language Models (LLMs) to generate semantically meaningful curricula and provide a more robust evaluation signal. To prevent mode collapse and encourage exploration, we introduce a novel diversity-based context blending mechanism that creates new training scenarios by combining features from prior contexts. Experiments in traffic signal control domains demonstrate that cMALC-D significantly improves both generalization and sample efficiency compared to existing curriculum learning baselines. We provide code at https://github.com/DaRL-LibSignal/cMALC-D.


[^0]
## 1. Introduction

Multi-Agent Reinforcement Learning (MARL) has shown promising results across diverse applications, including realtime strategy games (Samvelyan et al., 2019; Kurach et al., 2020), supply chain management (Liu et al., 2022; Mousa et al., 2024), navigation and pathfinding (Zhang et al., 2024; Skrynnik et al., 2024), and traffic signal control (Chu et al., 2019; Jiang et al., 2022; Satheesh \& Powell, 2025). These successes are largely attributed to the ability of MARL algorithms, such as Independent Proximal Policy Optimization (IPPO) (De Witt et al., 2020) and Multi-Agent Proximal Policy Optimization (MAPPO) (Yu et al., 2022), to train agents capable of coordination and cooperation.

Despite this progress, generalization remains a key challenge. Most MARL algorithms are trained in simulation environments with fixed or limited variability, making them brittle when deployed in real-world scenarios where conditions are more complex and uncertain. External factors such as noise (Bukharin et al., 2023; He et al., 2023) and dynamic changes (Zhang et al., 2020) can degrade MARL performance substantially. These issues are amplified in multi-agent settings due to the combinatorial explosion of agent interactions, which can destabilize learned policies and exacerbate overfitting to training conditions. Prior work has addressed these challenges through meta-learning (Finn et al., 2017; Mao et al., 2023; Harris et al., 2022; Zhang et al., 2021), invariant representation learning (Chen \& Zhang, 2024; McClellan et al., 2024; 2025), and domain adaptation (Tzeng et al., 2020; Da et al., 2024). While effective, these approaches often rely on predefined environment distributions and cannot guarantee robustness to unseen or out-of-distribution scenarios.

To address the challenge of poor generalization to unseen or out-of-distribution environments, we build on the contextual MARL (cMARL) framework (Jayawardana et al., 2024), which explicitly represents environment variability through a context variable $c$ (Hallak et al., 2015). Generalization in cMARL is commonly improved via curriculum learning (Bengio et al., 2009), where agents are trained on contexts that gradually increase in difficulty or novelty (Tobin et al., 2017; Klink et al., 2020; Jiang et al., 2021; Eimer et al., 2021; Parker-Holder et al., 2023). This allows agents
to acquire transferable skills incrementally and improves robustness at test time.

While curriculum learning improves generalization in contextual multi-agent reinforcement learning (MARL) by ordering training environment contexts by difficulty or novelty, existing approaches often depend on handcrafted heuristics or static curriculum schedules. These strategies may struggle to adapt to the evolving agents or the complex dependencies among context variables in dynamic environments. To address these limitations, we explore the use of Large Language Models (LLMs) as high-level curriculum designers. Recent advancements in LLMs, such as GPT-4o, Qwen, and Gemini, have shown strong capabilities in reasoning, planning, and abstraction (Song et al., 2023; Yao et al., 2022; Xu et al., 2023; Ma et al., 2023; Dong et al., 2024). These models can operate in diverse domains through in-context learning, suggesting their potential for adaptively generating and sequencing environment contexts based on the agent's current state and performance.

In this work, we propose Contextual Multi-Agent LLM-Guided Curriculum Learning with Diversity-Based Context Blending (cMALC-D), a novel framework that integrates LLMs into contextual MARL to dynamically generate training curricula. Specifically, in cMALC-D, the LLM acts as a high-level controller that observes the agent's learning progress and adaptively proposes new environment contexts by reasoning over the space of context variables. To enhance coverage and prevent overfitting to narrow task distributions, we introduce a diversity-based context blending mechanism that mixes previously sampled contexts to construct novel yet meaningful training conditions. This LLM-guided process allows the curriculum to evolve in tandem with agent capabilities, providing more targeted and generalizable training experiences. We evaluate cMALC-D in multiple traffic control scenarios, where environments are naturally highdimensional and dynamic. Results show that our approach significantly improves generalization to unseen environment contexts with higher sample efficiency compared to existing self-paced or handcrafted curriculum strategies.

Our contributions are outlined as follows:

- We introduce Contextual Multi-Agent LLM-Guided Curriculum Learning with Diversity-Based Context Blending (cMALC-D), a framework that leverages Large Language Models (LLMs) to generate semantically meaningful context-based curricula for training MARL agents, improving generalization to unseen environment configurations.
- Experiments in multiple traffic-based environments demonstrate that our approach achieves better generalization compared to other self-paced curricula, with higher sample efficiency.

## 2. Related Work

### 2.1. Generalization in MARL

Meta Learning One approach to improving MARL generalizability has been to apply meta-learning to MARL. Meta learning develops a good policy initialization that can rapidly adapt to new tasks or environmental configurations with minimal additional training. This can be done with Model-Agnostic Meta-Learning (MAML) algorithms (Finn et al., 2017; Mao et al., 2023) or through context-based latent variables (Wen et al., 2024; Zhang et al., 2021), both of which train over a task distribution to develop transferable inductive biases. However, such methods face significant scalability issues. MAML requires expensive Hessian computations on the order of the number of model parameters or first-order approximations (Fallah et al., 2021; Nichol et al., 2018). Additionally, prior work focuses on multi-agent solution concepts for two-player games in tabular settings (Mao et al., 2023; Harris et al., 2022; Zhang et al., 2022), which are not extendable to many agents parameterized by neural networks.

Equivariance Multi-agent environments exhibit symmetries that can be leveraged to improve generalization using equivariant networks (McClellan et al., 2024; 2025; Chen \& Zhang, 2024). To fully exploit such invariances, each agent must be parameterized with architectures that respect these symmetries, such as EGNNs (Satorras et al., 2021), E3-MPNNs (Brandstetter et al., 2021), or E2GN2s (McClellan et al., 2024). However, these methods typically require access to the full global state, limiting their applicability in partially observable settings, which encompass most multiagent environments.

Sim-to-Real It is often very challenging to train MARL agents on real-world environment data due to limited accessibility, high costs, and the intricate complexities of realworld systems. A common workaround is to train agents in simulated environments instead. However, simulations often fail to capture the full range of noise and unpredictability found in the real world, making it difficult for agents to transfer their skills effectively (Dulac-Arnold et al., 2021). Several techniques have been proposed to address this simto-real gap, one notable method being Domain Randomization. Domain Randomization exposes agents to a wide range of settings by randomizing key environment parameters (Zhao et al., 2020). While effective in some cases, it can produce unrealistic environments that fail to teach agents transferable skills, an issue that becomes more pronounced in MARL settings. Additional methods try to minimize the sim-to-real gap by aligning simulation trajectories to real ones (Tzeng et al., 2020), or by developing an inverse model to correct for bias in the simulation environment (Da et al., 2024), but these methods require information from specific real-world environments, which may not be available. Re-
cently, large language model (LLM)-based methods have shown promise in generating more coherent and purposeful environments, but their application has been largely limited to single-agent contexts (Ma et al., 2024; Zala et al., 2024).

### 2.2. Self-Paced Curriculum Learning

In contrast to prior approaches such as meta-learning, equivariant architectures, and sim-to-real, curriculum learning (Bengio et al., 2009) aims to improve generalization by structuring agents' learning process, progressing from easier to more challenging tasks. Additional methods explore automated curriculum generation to avoid manual design. For example, Sukhbaatar et al. (2017) leverages self-play to minimize the number of training episodes by generating progressively harder tasks through agent interactions. Dendorfer et al. (2020) and Florensa et al. (2018) use Generative Adversarial Networks (GANs) to create challenging goals tailored to the agent's capabilities. Portelas et al. (2020) uses a Gaussian Mixture Model (GMM) to model the task space and align a student's learning trajectory with a teacher-generated curriculum. However, each of these requires an auxiliary model to determine the learnability of a task. Instead, Klink et al. (2020); Eimer et al. (2021) use self-paced learning, which uses agents' performance to order the curriculum. Thus, each task is tailored to each agent's abilities and ensures that the learning progress is more self-contained.

## 3. Contextual Multi-Agent Reinforcement Learning

We formulate cMALC-D as a contextual decentralized partially observable Markov decision process (cDec-POMDP). A cDec-POMDP is parameterized by the tuple $M_{c}=$ $\left(\mathcal{N}, \mathcal{S}, \mathcal{A}, \mathcal{T}_{c}, R, \Omega, \mathcal{O}, \gamma, \mu\right)$, where $\mathcal{N}$ is the set of agent indices, denoting a system of $n=|\mathcal{N}|$ cooperative agents. $\mathcal{S}$ is the joint state space shared across all agents, and $\mathcal{A}=\prod_{i \in \mathcal{N}} \mathcal{A}^{i}$ is the joint action space, where $\mathcal{A}^{i}$ is the action space for agent $i$. The transition function $\mathcal{T}_{c}: \mathcal{S} \times \mathcal{A} \rightarrow$ $\Delta(\mathcal{S})$ determines the next state distribution given the current state and joint action under context $c$, while the reward function $R: \mathcal{S} \times \mathcal{A} \rightarrow \mathbb{R}$ maps state-action pairs to a scalar reward. $\Omega=\prod_{i \in \mathcal{N}} \Omega^{i}$ denotes the joint observation function, where $\Omega^{i}: \mathcal{S} \rightarrow \mathcal{O}^{i}$ provides a private observation to agent $i$, and $\mathcal{O}=\prod_{i \in \mathcal{N}} \mathcal{O}^{i}$ is the joint observation space. The discount factor $\gamma \in[0,1)$ specifies the importance of future rewards, and $\mu: \mathcal{S} \rightarrow[0,1]$ is the initial state distribution.

To model task variation, we define a distribution over contexts $c \in \mathcal{C}$, where each context specifies a different task instance by altering the transition functions. This induces a set $\mathcal{M}_{\mathcal{C}}=\left\{M_{c} \mid c \in \mathcal{C}\right\}$ of decentralized POMDPs, each corresponding to a distinct environment. Each $M_{c}$ encodes a different task instantiation with a different transition function, and we assume that the reward function and the state, action, and observation spaces remain fixed across all contexts.

The objective of a policy $\pi$ in a cDec-POMDP is to maximize the expected return over the context distribution and over finite horizon $H$ :

$$
\pi^{*}=\underset{\pi \in \Pi}{\arg \max } \mathbb{E}_{c \sim \mathcal{C}}\left[\mathbb{E}_{\pi}\left[\sum_{t=0}^{H-1} \gamma^{t} \mathcal{R}\left(s_{t}, a_{t}\right) \mid \pi, c\right]\right]
$$

where $\Pi=\left\{\pi=\left(\pi^{1}, \ldots, \pi^{n}\right) \mid \pi^{i}: o_{t}^{i} \rightarrow a_{t}^{i}\right\}$ is the set of decentralized policies, with each agent $i \in \mathcal{N}$ selecting actions based only on its local observation $o_{t}^{i}$. The goal is to learn a context-agnostic policy that generalizes well across the set of Dec-POMDPs $\mathcal{M}_{\mathcal{C}}$.

## 4. Evolutionary LLM Self-Paced Curriculum

In this section, we outline the motivations of CMALC-D and its implementation.

### 4.1. Limitations of Existing Self-Paced Curriculum Learning Algorithms

There are two major limitations of current self-paced curriculum learning algorithms for contextual MARL (cMARL), both of which hinder efficient and robust generalization:

- Random Task Sampling Most existing approaches generate new contexts by randomly sampling from the context space, without considering semantic relationships or difficulty progression between sampled environments. This can lead to large variations between contexts across training episodes, making learning unstable and inefficient. For example, an agent might face an easy environment followed by a drastically more difficult or qualitatively different one, forcing it to relearn strategies rather than incrementally building off prior knowledge.
- Unreliable Proxy Evaluation Current methods typically rely on policy metrics like the value estimate or the Generalized Advantage Estimate (GAE) to evaluate agent performance and determine subsequent contexts to train on. While these methods work well for singleagent tasks with many environment updates (Jiang et al., 2021; Parker-Holder et al., 2023), these metrics can be unreliable during early training phases and under sudden domain transfer. They can also be overconfident in underexplored regions of the context space and may not provide a meaningful indication of how well agents will generalize to unseen contexts.

These challenges underscore the need for more structured,
semantically aware curriculum generation strategies coupled with more robust evaluation signals that better reflect generalization and learning progress across context variations.

### 4.2. Evolutionary LLM-Guided Curriculum for Context Generation

To address these limitations, we propose cMALC-D, a novel curriculum learning strategy for contextual MARL that combines the structured reasoning capabilities of large language models (LLMs) with an exploration mechanism based on task arithmetic. This approach improves both the generation of semantically meaningful environment contexts and the robustness of policy evaluation under limited feedback.

LLM-Guided Context Generation Instead of randomly sampling from a context space $C$, we leverage a large language model to reason over a sliding window of past training results and generate new contexts that reflect a meaningful progression in difficulty or diversity. At each curriculum step, the LLM receives a window of the most recent contexts $\left\{c_{t-w}, \cdots, c_{t}\right\}$ and their associated performance metrics $\left\{m_{t-w}, \cdots m_{t}\right\}$ when trained on MARL algorithm $A$. It then leverages this history to propose a new context that either incrementally challenges the current multi-agent policy or targets known weaknesses observed in recent episodes.

Diversity-Based Context Blending To avoid curriculum stagnation and encourage exploration of the context space, we monitor the similarity between successive contexts. If the LLM repeatedly generates highly similar contexts, indicating potential mode collapse in curriculum progression, we enable a diversity mechanism. Specifically, when the number of consecutive similar tasks exceeds a threshold, we blend the current LLM-proposed context with a randomly sampled context from history. This interpolation helps inject novelty in the curriculum while avoiding sudden changes in the curriculum.

Alternating Policy Training and Context Generation Similar to (Ma et al., 2023), we alternate between policy training and context generation. After each training phase, the agent's performance on the current context is recorded and passed to the LLM, which conditions on a sliding window of past evaluations to generate the next context. This approach-in-context context generation-enables the LLM to implicitly reason about task difficulty and progression without gradient updates or handcrafted reward shaping.

We present the full algorithm in Algorithm 1.

## 5. Experimental Setup

In this section, we show experimental details and the baselines we evaluate cMALC-D against.

```
Algorithm 1 Contextual Multi-Agent LLM-Guided Cur-
```

riculum Learning with Diversity Based Context Blending (cMALC-D)

```
Require: MARL algorithm \(A\), context space \(C\), LLM \(M\),
    blending factor \(\alpha\), sliding window size \(w\), similarity
    threshold \(\delta\), max similar count \(k\), initial context \(c_{0}\)
    Initialize context buffer \(H \leftarrow\) [], similarity counter
    \(s \leftarrow 0\)
    Set current context \(c_{0}\)
    for curriculum step \(t=0,1, \ldots, T\) do
        Train policy \(\pi_{t}\) on context \(c_{t}\), collect performance
        metric \(m_{t}\)
        Append \(\left(c_{t}, m_{t}\right)\) by algorithm \(A\) to context buffer \(H\)
        Construct sliding window \(H_{w}=\)
        \(\left\{\left(c_{t-w}, m_{t-w}\right), \ldots,\left(c_{t}, m_{t}\right)\right\}\)
        Query \(M\) with \(H_{w}\) to generate new context \(c_{t+1}^{M}\)
        Compute similarity \(\sigma \leftarrow \operatorname{Sim}\left(\left\{c_{t-w}, \cdots, c_{t}\right\}, c_{t+1}^{M}\right)\)
        if \(\sigma \geq \delta\) then
            Increment similarity counter \(s \leftarrow s+1\)
        else
            Reset similarity counter \(s \leftarrow 0\)
        end if
        if \(s \geq k\) then
            Sample random prior context \(c_{r} \sim \operatorname{Uniform}(H)\)
            Blend: \(c_{t+1} \leftarrow \alpha c_{r}+(1-\alpha) c_{t+1}^{M}\)
            Reset similarity counter \(s \leftarrow 0\)
        else
            Set \(c_{t+1} \leftarrow c_{t+1}^{M}\)
        end if
    end for
```


### 5.1. Experimental Details

We evaluate cMALC-D on three autonomous traffic signal control environments based on real-world data. We choose to evaluate on these datasets for three reasons:

- Real-World Relevance Autonomous traffic signal control has critical real-life applications in reducing congestion, emissions, and travel time. This also gives several metrics outside of reward that we can use for evaluation. More information about environment metrics can be found in Appendix A. 2
- Well Defined Context Space Each vehicle in the traffic signal control environment is clearly defined by several variables that can be altered to generate new contexts. More details about context parameterization can be found in Appendix A.3.
- Multi-Agent Coordination Challenges Traffic signal control inherently involves decentralized decisionmaking and coordination among agents, providing a natural testbed for evaluating the scalability and gener-

alization of our cMARL curriculum framework.
We run our experiments with the CityFlow environment, which is a realistic and efficient traffic flow simulator written in C++ (Zhang et al., 2019). It is also compatible with MARL algorithms via integration with the Gymnasium Library (Brockman, 2016). We train all policies with MAPPO (Yu et al., 2022), but any MARL algorithm will work; we choose to use MAPPO due to its efficiency compared to off-policy algorithms.
We use the Qwen2.5-7B-Instruct model (Team, 2024) as a high-level curriculum designer. To increase computational efficiency, we use the vLLM package (Kwon et al., 2023) to streamline inference and leverage activation-aware weight quantization (Lin et al., 2024) to reduce memory usage. Thus, we only require 2 RTX 2080 TI GPUs for LLMbased experiments, and 1 RTX 2080 TI GPU for non-LLM experiments, and there is a neglible difference in MARL policy training time.
For all experiments, we alternate between expanding the curriculum and training the MARL policy for 500 episodes, where each episode is 360 timesteps, resulting in 180,000 trajectories per training phase. This is done via the Centralized Training Decentralized Execution (CTDE) paradigm, where training is done with access to the global joint observation, but agents only have access to their local observations during policy execution. We reserve a held-out test set of 5 contexts and evaluate the current policy every 5 episodes using greedy action sampling. After training, we generate 10 additional random contexts to assess generalization performance in both a zero-shot setting and after a brief finetuning phase of 5 episodes. In practice, we observe minimal differences between the zero-shot and finetuned policies; therefore, we report performance metrics, such as delay time, throughput, and wait time, based on the finetuned policy. Additional details about these metrics can be found in Appendix A. All experiments are repeated across 5 random seeds to ensure statistical robustness.

\subsection*{5.2. Baselines}
In this work, we compare cMALC-D to 5 other curriculum learning algorithms.
- No Curriculum: For this algorithm, we simply train MARL agents using MAPPO on a single training environment for all epochs, as would be done normally.
- Domain Randomization (Tzeng et al., 2020): Domain Randomization randomly generates an environment using a set of parameters and a probability distribution for each parameter at each timestep. Then, a policy is trained on a rollout from that environment at each timestep.

- Prioritized Level Replay (PLR) (Jiang et al., 2021): PLR is a curriculum learning algorithm that keeps track of previously generated environments (or levels) and scores them based on learning potential using the Temporal Difference Error. After evaluating each level, it decides randomly whether to replay the previously played level with the highest learning potential or create a new level.
- Adversarially Compounding Complexity by Editing Levels (ACCEL) (Parker-Holder et al., 2023): ACCEL is similar to PLR, except instead of training directly on previous levels with high TD-error, ACCEL maintains a population of levels with high TD-error and makes small and randomized mutations to those levels, and decides randomly whether to play on one of the population of those levels or generate a new one.
- Self-Paced Context Evaluation (SPACE) (Eimer et al., 2021): SPACE uses the value estimate to build a curriculum. Taking $V_{t}^{\pi}\left(s_{0}, c_{i}\right)$ to be the estimated total expected reward by following policy $\pi$ from starting state $s_{0}$ with context $c_{i}$ after $t$ training steps, SPACE takes $V_{t}^{\pi}\left(s_{0}, c_{i}\right)-V_{t-1}^{\pi}\left(s_{0}, c_{i}\right)$ to be the performance improvement capacity (PIC) for $c_{i}$. SPACE trains continually in environments with high PIC until it converges, sampling a new environment from the context space.

## 6. Results

In this section, we describe the results of cMALC-D compared to the baselines and perform ablation studies to understand individual components of the algorithm. We aim to answer three main questions: What is the generalization performance of the algorithm? How does the diversity mechanism influence context generation? What kinds of contexts are generated by the LLM curriculum?

### 6.1. Generalization Performance

We show the generalization performance of cMALC-D against the baseline algorithms in Tables 1a, 1b, and 1c. Across all three environments, JN 1 × 3, HZ, and JN 3 × 4, cMALC-D consistently outperforms or matches all other curriculum strategies on the test reward and specific traffic policy metrics, such as average delay and throughput. For example, in JN 1 × 3, it achieves the highest test reward ( $29.01 \pm 0.32$ ) and throughput ( $3073.22 \pm 114.06$ ) while reducing wait time by 2\% over the second-best algorithm. Similar trends hold for the HZ and JN 3 × 4 environments.

Structured curricula are necessary to learn generalizable policies. In contrast, Domain Randomization underperforms compared to cMALC-D, often giving 3rd or 4th place results across performance metrics (e.g., 4th place in
average delay in HZ with 241.79 ± 35.60 vs. cMALC-D's $146.96 \pm 19.93)$. While it occasionally yields high throughput or test rewards over other algorithms (e.g., 2nd place test reward of $27.55 \pm 0.41$ in JN $1 \times 3$ ), these gains are unreliable and highly environment-dependent. This inconsistency highlights a fundamental limitation of randomization-based strategies: while they expose agents to a wide range of environments, they do so without considering progression or context relevance. As a result, agents may struggle to learn the high-level coordination skills necessary for generalization due to rapid context switching in the curriculum.

Original context can be a useful prior, but may encourage overfitting. Training without a curriculum can yield strong performance, particularly in the JN environments, where No Curriculum frequently ranks second after cMALC-D (e.g., throughput of $3704.17 \pm 147.39$ vs. cMALC-D's 3795.46 ± 159.50 in JN 3 × 4). This suggests that the original context provides a good prior, enabling agents to learn basic coordination strategies. However, its effectiveness diminishes in more diverse settings (most notably in the HZ environment, where its average delay of 339.09 ± 53.28 is worse than cMALC-D's 146.96 ± 19.93), where it performs significantly worse than cMALC-D and exhibits high variance even in the JN environments (e.g., test reward standard deviation of 2.44 vs. 1.53 in JN 3 × 4). This drop indicates that without curriculum learning, agents may overfit to features in the original context, which limits generalizability.

LLM-based context evaluation provides a stable signal for effective curriculum learning. While some methods like ACCEL and PLR incorporate similar automatic curriculum schemes, they rely heavily on policy evaluation signals, such as value functions or generalized advantage estimates, to select and schedule tasks. While these signals can be highly effective in single-agent domains with millions of environment updates, they can be noisy or unreliable in MARL due to non-stationarity, partial observability, and inter-agent dependencies (e.g., ACCEL's inconsistent rankings from 4th place in JN 1 × 3 to 2nd place in HZ). On the other hand, cMALC-D's context selection strategy promotes gradual skill acquisition that transfers well across diverse contexts. This is due to using language-based evaluations that can capture qualitative improvements that traditional metrics might overlook (demonstrated by cMALC-D's top performance across all environments with test rewards of $29.01 \pm 0.32,172.87 \pm 1.03$, and $116.57 \pm 1.53$ in JN $1 \times 3$, HZ, and JN $3 \times 4$, respectively).

### 6.2. Influence of the Diversity Mechanism

To evaluate the impact of the diversity mechanism, we compare three variants of our method: the full version with similarity-based diversity (cMALC-D), a baseline without the diversity mechanism (cMALC), and a variant that applies task arithmetic with random probability $\epsilon=0.1$ instead of using similarity checks (cMALC- $\epsilon$ ).

Figure 1 shows the mean test return across five held-out test tasks (rows) and three datasets (columns), with each curve averaged over five random seeds. On the easier Jinan (1×3) dataset (left column), cMALC-D yields clear performance improvements. This is especially evident in test tasks 1, 3, and 4 (first, third, and fourth rows), where cMALC-D consistently achieves a test return around 31, outperforming the other variants by approximately two points on average.

On the Hangzhou dataset (middle column), performance across all three variants is more similar, but cMALC-D still shows consistent gains. Across all settings, the inclusion of the diversity mechanism improves sample efficiency and accelerates convergence. However, cMALC- $\epsilon$ exhibits greater instability. In particular, test tasks 1 through 4 (first four rows) show that cMALC- $\epsilon$ often suffers sharp drops in performance around 170,000 timesteps, sometimes losing much of the progress previously made.

Performance is uniformly lower on the most challenging Jinan (3 × 4) dataset (right column). We attribute this to the increased traffic density, as small changes in the context can cause substantial environment changes. Nevertheless, cMALC-D remains the top-performing variant. Notably, the baseline cMALC frequently shows a decline in test reward over time (particularly visible in test tasks 1-4), which suggests mode collapse and poor generalization to test contexts, further highlighting the need for context diversity during training.

### 6.3. What kinds of contexts are generated?

To better understand how curricula evolve, we visualize context trajectories using heatmaps in Figures 3, 4, and 5. Across all three environments, we observe that context features tend to evolve gradually over time rather than undergoing abrupt shifts. This gradual progression facilitates a smoother learning process for the agents and supports our finding that cMALC-D outperforms Domain Randomization due to a more controlled approach of generating diverse contexts.

We also observe that in the curriculum for the $\mathrm{JN} 1 \times 3$ environment, multiple context features are frequently updated simultaneously. For instance, around episode 125, changes occur simultaneously in maxSpeed and minGap, along with adjustments to vehicle length and width. A similar cluster of updates appears around episode 375, involving both maxNegAcc and usualNegAcc, and in the HZ environment near episode 450.

This raises an interesting question: do LLMs internally form or leverage semantic relationships between features, such as

Table 1. Performance metrics across all environments. Best results per metric are shown in bold and second-best results are underlined. We include uncertainty within one standard deviation of the mean, averaged over 5 seeds.
| Curriculum | Average Time | Throughput | Average Wait Time | Average Delay | Test Reward |
| :--- | :--- | :--- | :--- | :--- | :--- |
| No Curriculum | $\underline{816.00} \pm \underline{35.63}$ | $\underline{3032.72 \pm 114.20}$ | 765.84 ± 36.76 | 728.34 ± 37.56 | 27.56 ± 0.46 |
| Domain Randomization | 865.64 ± 43.08 | 2807.22 ± 141.63 | 816.64 ± 44.41 | 774.43 ± 46.66 | 27.55 ± 0.41 |
| PLR | 841.74 ± 40.63 | 2955.79 ± 127.53 | 795.98 ± 41.65 | 772.72 ± 41.46 | $\underline{27.61} \pm 0.44$ |
| ACCEL | $860.81 \pm 39.57$ | 2813.86 ± 130.81 | 819.49 ± 40.75 | 806.07 ± 41.06 | 26.55 ± 0.45 |
| SPACE | $939.39 \pm 39.96$ | 2544.24 ± 133.01 | 898.71 ± 41.15 | 875.71 ± 41.19 | 26.89 ± 0.43 |
| cMALC-D | $\mathbf{8 0 9 . 3 9 ~ ± ~} 36.37$ | $\mathbf{3 0 7 3 . 2 2} \pm \mathbf{1 1 4 . 0 6}$ | $\mathbf{7 5 0 . 8 1} \pm \mathbf{3 6 . 9 9}$ | $\mathbf{7 1 8 . 7 7} \pm \mathbf{3 7 . 2 6}$ | $\mathbf{2 9 . 0 1} \pm \mathbf{0 . 3 2}$ |


(a) JN $1 \times 3$ Performance Metrics
| Curriculum | Average Time | Throughput | Average Wait Time | Average Delay | Test Reward |
| :--- | :--- | :--- | :--- | :--- | :--- |
| No Curriculum | 710.01 ± 42.78 | 2188.94 ± 74.78 | 342.84 ± 51.55 | 339.09 ± 53.28 | 164.04 ± 2.68 |
| Domain Randomization | 637.52 ± 31.61 | $2318.41 \pm 53.49$ | $239.36 \pm 32.60$ | 241.79 ± 35.60 | 168.53 ± 1.44 |
| PLR | 611.26 ± 26.48 | $2390.56 \pm 38.11$ | $199.22 \pm 23.74$ | 175.96 ± 22.20 | 171.85 ± 1.02 |
| ACCEL | $615.02 \pm 25.46$ | $2393.30 \pm 35.37$ | $212.28 \pm 21.12$ | 178.54 ± 19.56 | 171.07 ± 1.17 |
| SPACE | 588.84 ± 25.11 | $\mathbf{2 4 4 0 . 1 8} \pm \mathbf{3 2 . 0 2}$ | $\underline{166.75} \pm \underline{18.13}$ | $\mathbf{1 4 0 . 2 5} \pm \mathbf{1 6 . 3 0}$ | $\mathbf{1 7 2 . 9 0} \pm \mathbf{1 . 0 5}$ |
| cMALC-D | $\mathbf{5 8 6 . 8 6} \pm \mathbf{2 5 . 5 0}$ | $2440.09 \pm 35.45$ | $\mathbf{1 6 3 . 9 2} \pm \mathbf{1 9 . 7 1}$ | $146.96 \pm 19.93$ | $172.87 \pm 1.03$ |


(b) HZ Performance Metrics
| Curriculum | Average Time | Throughput | Average Wait Time | Average Delay | Test Reward |
| :--- | :--- | :--- | :--- | :--- | :--- |
| No Curriculum | $\underline{829.92} \pm \underline{36.98}$ | $\underline{3704.17 \pm 147.39}$ | $\underline{566.12} \pm 43.18$ | $550.47 \pm 46.03$ | $115.77 \pm 2.44$ |
| Domain Randomization | $976.73 \pm 37.67$ | 3108.67 ± 151.36 | 753.96 ± 45.58 | 756.78 ± 49.21 | $112.38 \pm 1.52$ |
| PLR | $992.79 \pm 47.30$ | $3071.38 \pm 188.12$ | 781.35 ± 57.70 | 786.23 ± 61.33 | $111.98 \pm 1.74$ |
| ACCEL | 1077.27 ± 42.13 | $2699.78 \pm 166.09$ | 903.94 ± 50.26 | 921.75 ± 52.73 | 110.28 ± 1.60 |
| SPACE | 899.94 ± 43.34 | 3447.63 ± 172.27 | 658.07 ± 51.30 | $638.21 \pm 55.47$ | 114.47 ± 1.64 |
| cMALC-D | $\mathbf{8 1 5 . 8 1} \pm \mathbf{3 9 . 5 1}$ | $\mathbf{3 7 9 5 . 4 6} \pm \mathbf{1 5 9 . 5 0}$ | $\mathbf{5 5 7 . 9 6} \pm \mathbf{4 6 . 5 7}$ | $\mathbf{5 2 9 . 8 3} \pm \mathbf{5 0 . 2 8}$ | $\mathbf{1 1 6 . 5 7} \pm \mathbf{1 . 5 3}$ |


(c) JN 3 × 4 Performance Metrics
coupling speed with spacing, or braking with acceleration, to propose more coherent or pedagogically aligned context transitions? To answer this question, we construct correlation matrices between features in the cMALC-D generated curriculum in Figures 6, 7, 8.

In the JN $1 \times 3$ environment, which contains fewer vehicles and simpler dynamics, the LLM identifies and exploits meaningful semantic patterns. For example, maxNegAcc (maximum negative acceleration or braking) has a weak correlation with other features, suggesting that the model implicitly recognizes the limited need for braking behaviors due to the sparsity of interactions in a small-scale scenario. In the HZ environment, vehicle width shows a similarly low correlation, despite the model not being given lane dimensions. This suggests the LLM infers structural properties of the environment, like tight lane-to-vehicle width ratios, and develops curricula that do not depend on this feature, purely from context patterns. Such reasoning allows it to generate more coherent and pedagogically effective curricula without explicit environmental parameters.

On the other hand, the LLM also captures strong correlations between semantically coupled features. For example, in the JN $3 \times 4$ environment (Figure 6), the correlation between maxSpeed and minGap is 0.71, reflecting the LLM's implicit understanding that higher speeds require larger spacing between vehicles to ensure safety. Similarly, in the HZ environment (Figure 7), usualPosAcc and maxPosAcc are correlated with a value of 0.83 , indicating the LLM's awareness that general acceleration behavior is often constrained by maximum performance limits.

## 7. Conclusion and Future Work

In this paper, we develop cMALC-D, an LLM-based curriculum learning algorithm for contextual MARL. Our method leverages the reasoning capabilities of LLMs to generate semantically meaningful curricula. We also introduce a novel diversity-based mechanism based on task arithmetic from continual learning to encourage exploration in the context space and avoid mode collapse. Our experiments on three real-world traffic environments show that cMALC-D en-

![](https://cdn.mathpix.com/cropped/56665d50-bdd5-4925-b36a-6586ca643ed8-08.jpg?height=1649&width=1636&top_left_y=229&top_left_x=219)
Figure 1. Test return over training timesteps across three datasets (columns) and five held-out test tasks (rows). Each plot shows the performance of three algorithm variants (cMALC-D, cMALC, and cMALC- $\epsilon$ ) averaged over five random seeds. The left column shows results for the Jinan (1×3) dataset, the middle column for Hangzhou, and the right column for the more challenging Jinan (3×4) dataset.

hances MARL policy generalization and sample efficiency over a variety of environment configurations.

While our formulation is based on modifying the transition function by altering context features, there are other methods to model different environment configurations. For example, in the traffic signal control setting, sensor malfunctions can cause agents to return noisy data (Yang et al., 2024). One possible way to include this is to have the LLM generate a more general context, such as a noisy environment configuration parameterized by a probability distribution. Another avenue for future work is explicitly encoding semantic feature relationships to augment self-paced curricula.

## References

Bengio, Y., Louradour, J., Collobert, R., and Weston, J. Curriculum learning. In Proceedings of the 26th Annual

International Conference on Machine Learning, ICML '09, pp. 41-48, New York, NY, USA, 2009. Association for Computing Machinery. ISBN 9781605585161. doi: 10.1145/1553374.1553380. URL https://doi.org/10.1145/1553374.1553380.

Brandstetter, J., Hesselink, R., van der Pol, E., Bekkers, E. J., and Welling, M. Geometric and physical quantities improve e (3) equivariant message passing. arXiv preprint arXiv:2110.02905, 2021.

Brockman, G. Openai gym. arXiv preprint arXiv:1606.01540, 2016.

Bukharin, A., Li, Y., Yu, Y., Zhang, Q., Chen, Z., Zuo, S., Zhang, C., Zhang, S., and Zhao, T. Robust multiagent reinforcement learning via adversarial regularization: Theoretical foundation and stable algorithms. Advances in Neural Information Processing Systems, 36: 68121-68133, 2023.

Chen, D. and Zhang, Q. e(3)-equivariant actor-critic methods for cooperative multi-agent reinforcement learning, 2024. URL https://arxiv.org/abs/2308. 11842.

Chu, T., Wang, J., Codecà, L., and Li, Z. Multi-agent deep reinforcement learning for large-scale traffic signal control. IEEE transactions on intelligent transportation systems, 21(3):1086-1095, 2019.

Da, L., Gao, M., Mei, H., and Wei, H. Prompt to transfer: Sim-to-real transfer for traffic signal control with prompt learning. In Proceedings of the AAAI Conference on Artificial Intelligence, volume 38, pp. 82-90, 2024.

De Witt, C. S., Gupta, T., Makoviichuk, D., Makoviychuk, V., Torr, P. H., Sun, M., and Whiteson, S. Is independent learning all you need in the starcraft multi-agent challenge? arXiv preprint arXiv:2011.09533, 2020.

Dendorfer, P., Osep, A., and Leal-Taixé, L. Goal-gan: Multimodal trajectory prediction based on goal position estimation. In Proceedings of the Asian Conference on Computer Vision, 2020.

Dong, Q., Li, L., Dai, D., Zheng, C., Ma, J., Li, R., Xia, H., Xu, J., Wu, Z., Liu, T., Chang, B., Sun, X., Li, L., and Sui, Z. A survey on in-context learning, 2024. URL https://arxiv.org/abs/2301.00234.

Dulac-Arnold, G., Levine, N., Mankowitz, D. J., Li, J., Paduraru, C., Gowal, S., and Hester, T. Challenges of real-world reinforcement learning: definitions, benchmarks and analysis. Machine Learning, 110(9):2419-2468, Sep 2021. ISSN 1573-0565. doi: 10.1007/ s10994-021-05961-4. URL https://doi.org/10.1007/s10994-021-05961-4.

Eimer, T., Biedenkapp, A., Hutter, F., and Lindauer, M. Self-paced context evaluation for contextual reinforcement learning. In International Conference on Machine Learning, pp. 2948-2958. PMLR, 2021.

Fallah, A., Georgiev, K., Mokhtari, A., and Ozdaglar, A. On the convergence theory of debiased model-agnostic metareinforcement learning. Advances in Neural Information Processing Systems, 34:3096-3107, 2021.

Finn, C., Abbeel, P., and Levine, S. Model-agnostic metalearning for fast adaptation of deep networks. In International conference on machine learning, pp. 1126-1135. PMLR, 2017.

Florensa, C., Held, D., Geng, X., and Abbeel, P. Automatic goal generation for reinforcement learning agents. In International conference on machine learning, pp. 1515-1528. PMLR, 2018.

Hallak, A., Di Castro, D., and Mannor, S. Contextual markov decision processes. arXiv preprint arXiv:1502.02259, 2015.

Harris, K., Anagnostides, I., Farina, G., Khodak, M., Wu, Z. S., and Sandholm, T. Meta-learning in games. arXiv preprint arXiv:2209.14110, 2022.

He, S., Han, S., Su, S., Han, S., Zou, S., and Miao, F. Robust multi-agent reinforcement learning with state uncertainty. arXiv preprint arXiv:2307.16212, 2023.

Jayawardana, V., Freydt, B., Qu, A., Hickert, C., Yan, Z., and Wu, C. Intersectionzoo: Eco-driving for benchmarking multi-agent contextual reinforcement learning. arXiv preprint arXiv:2410.15221, 2024.

Jiang, M., Grefenstette, E., and Rocktäschel, T. Prioritized level replay. In International Conference on Machine Learning, pp. 4940-4950. PMLR, 2021.

Jiang, Q., Qin, M., Shi, S., Sun, W., and Zheng, B. Multiagent reinforcement learning for traffic signal control through universal communication method. arXiv preprint arXiv:2204.12190, 2022.

Klink, P., D'Eramo, C., Peters, J. R., and Pajarinen, J. Selfpaced deep reinforcement learning. Advances in Neural Information Processing Systems, 33:9216-9227, 2020.

Kurach, K., Raichuk, A., Stańczyk, P., Zając, M., Bachem, O., Espeholt, L., Riquelme, C., Vincent, D., Michalski, M., Bousquet, O., and Gelly, S. Google research football: A novel reinforcement learning environment. Proceedings of the AAAI Conference on Artificial Intelligence, 34(04):4501-4510, Apr. 2020. doi: 10.1609/ aaai.v34i04.5878. URL https://ojs.aaai.org/index.php/AAAI/article/view/5878.

Kwon, W., Li, Z., Zhuang, S., Sheng, Y., Zheng, L., Yu, C. H., Gonzalez, J. E., Zhang, H., and Stoica, I. Efficient memory management for large language model serving with pagedattention. In Proceedings of the ACM SIGOPS 29th Symposium on Operating Systems Principles, 2023.

Lin, J., Tang, J., Tang, H., Yang, S., Chen, W.-M., Wang, W.-C., Xiao, G., Dang, X., Gan, C., and Han, S. Awq: Activation-aware weight quantization for on-device llm compression and acceleration. Proceedings of Machine Learning and Systems, 6:87-100, 2024.

Liu, X., Hu, M., Peng, Y., and Yang, Y. Multi-agent deep reinforcement learning for multi-echelon inventory management. Production and Operations Management, pp. 10591478241305863, 2022.

Ma, Y. J., Liang, W., Wang, G., Huang, D.-A., Bastani, O., Jayaraman, D., Zhu, Y., Fan, L., and Anandkumar, A. Eureka: Human-level reward design via coding large language models. arXiv preprint arXiv:2310.12931, 2023.

Ma, Y. J., Liang, W., Wang, H.-J., Wang, S., Zhu, Y., Fan, L., Bastani, O., and Jayaraman, D. Dreureka: Language model guided sim-to-real transfer, 2024. URL https: //arxiv.org/abs/2406.01967.

Mao, W., Qiu, H., Wang, C., Franke, H., Kalbarczyk, Z., Iyer, R., and Basar, T. Multi-agent meta-reinforcement learning: Sharper convergence rates with task similarity. In Oh, A., Naumann, T., Globerson, A., Saenko, K., Hardt, M., and Levine, S. (eds.), Advances in Neural Information Processing Systems, volume 36, pp. 66556-66570. Curran Associates, Inc., 2023. URL https://proceedings.neurips. cc/paper_files/paper/2023/file/ d1b1a091088904cbc7f7faa2b45c8f36-Paper-Con pdf.

McClellan, J., Haghani, N., Winder, J., Huang, F., and Tokekar, P. Boosting sample efficiency and generalization in multi-agent reinforcement learning via equivariance. arXiv preprint arXiv:2410.02581, 2024.

McClellan, J., Brothers, G., Huang, F., and Tokekar, P. Penguin: Partially equivariant graph neural networks for sample efficient marl. arXiv preprint arXiv:2503.15615, 2025.

Mousa, M., van de Berg, D., Kotecha, N., del Rio Chanona, E. A., and Mowbray, M. An analysis of multi-agent reinforcement learning for decentralized inventory control systems. Computers \& Chemical Engineering, 188: 108783, 2024.

Nichol, A., Achiam, J., and Schulman, J. On first-order meta-learning algorithms. arXiv preprint arXiv:1803.02999, 2018.

Papoudakis, G., Christianos, F., Schäfer, L., and Albrecht, S. V. Benchmarking multi-agent deep reinforcement learning algorithms in cooperative tasks. In Proceedings of the Neural Information Processing Systems Track on Datasets and Benchmarks (NeurIPS), 2021. URL http://arxiv.org/abs/2006.07869.

Parker-Holder, J., Jiang, M., Dennis, M., Samvelyan, M., Foerster, J., Grefenstette, E., and Rocktäschel, T. Evolving curricula with regret-based environment design, 2023. URL https://arxiv.org/abs/2203.01302.

Portelas, R., Colas, C., Hofmann, K., and Oudeyer, P.-Y. Teacher algorithms for curriculum learning of deep rl in continuously parameterized environments. In Conference on Robot Learning, pp. 835-853. PMLR, 2020.

Samvelyan, M., Rashid, T., de Witt, C. S., Farquhar, G., Nardelli, N., Rudner, T. G. J., Hung, C.-M., Torr, P. H. S., Foerster, J., and Whiteson, S. The StarCraft Multi-Agent Challenge. CoRR, abs/1902.04043, 2019.

Satheesh, A. and Powell, K. A constrained multi-agent reinforcement learning approach to autonomous traffic signal control. arXiv preprint arXiv:2503.23626, 2025.

Satorras, V. G., Hoogeboom, E., and Welling, M. E(n) equivariant graph neural networks. In Meila, M. and Zhang, T. (eds.), Proceedings of the 38th International Conference on Machine Learning, volume 139 of Proceedings of Machine Learning Research, pp. 9323-9332. PMLR, 18-24 Jul 2021. URL https://proceedings.mlr. press/v139/satorras21a.html.

Skrynnik, A., Andreychuk, A., Nesterova, M., Yakovlev, K., and Panov, A. Learn to follow: Decentralized lifelong multi-agent pathfinding via planning and learning. In Proceedittys of the AAAI Conference on Artificial Intelligence, volume 38, pp. 17541-17549, 2024.

Song, C. H., Wu, J., Washington, C., Sadler, B. M., Chao, W.-L., and Su, Y. Llm-planner: Few-shot grounded planning for embodied agents with large language models. In Proceedings of the IEEE/CVF International Conference on Computer Vision (ICCV), October 2023.

Sukhbaatar, S., Kostrikov, I., Szlam, A., and Fergus, R. Intrinsic motivation and automatic curricula via asymmetric self-play. 03 2017. doi: 10.48550/arXiv.1703.05407.

Team, Q. Qwen2.5: A party of foundation models, September 2024. URL https://qwenlm.github.io/ blog/qwen2.5/.

Tobin, J., Fong, R., Ray, A., Schneider, J., Zaremba, W., and Abbeel, P. Domain randomization for transferring deep neural networks from simulation to the real world. In 2017 IEEE/RSJ international conference on intelligent robots and systems (IROS), pp. 23-30. IEEE, 2017.

Tzeng, E., Devin, C., Hoffman, J., Finn, C., Abbeel, P., Levine, S., Saenko, K., and Darrell, T. Adapting deep visuomotor representations with weak pairwise constraints. In Algorithmic Foundations of Robotics XII: Proceedings of the Twelfth Workshop on the Algorithmic Foundations of Robotics, pp. 688-703. Springer, 2020.

Wei, H., Chen, C., Zheng, G., Wu, K., Gayah, V., Xu, K., and Li, Z. Presslight: Learning max pressure control to coordinate traffic signals in arterial network. In Proceedings of the 25th ACM SIGKDD International Conference on Knowledge Discovery \& Data Mining, KDD '19, pp. 1290-1298, New York, NY, USA, 2019a. Association for Computing Machinery. ISBN 9781450362016. doi: 10.1145/3292500.3330949. URL https://doi. org/10.1145/3292500.3330949.

Wei, H., Xu, N., Zhang, H., Zheng, G., Zang, X., Chen, C., Zhang, W., Zhu, Y., Xu, K., and Li, Z. Colight: Learning network-level cooperation for traffic signal control. In Proceedings of the 28th ACM International Conference on Information and Knowledge Management, CIKM '19, pp. 1913-1922, New York, NY, USA, 2019b. Association for Computing Machinery. ISBN 9781450369763. doi: 10.1145/3357384.3357902. URL https://doi. org/10.1145/3357384.3357902.

Wen, L., Tseng, E. H., Peng, H., and Zhang, S. Dream to adapt: Meta reinforcement learning by latent context imagination and mdp imagination. IEEE Robotics and Automation Letters, 2024.

Xu, Y., Li, W., Vaezipoor, P., Sanner, S., and Khalil, E. B. Llms and the abstraction and reasoning corpus: Successes, failures, and the importance of object-based representations. arXiv preprint arXiv:2305.18354, 2023.

Yang, Q., Xie, Z., Wei, H., Zhang, D., and Yang, Y. Mallight: Influence-aware coordinated traffic signal control for traffic signal malfunctions, 2024. URL https: //arxiv.org/abs/2408.09768.

Yao, S., Chen, H., Yang, J., and Narasimhan, K. Webshop: Towards scalable real-world web interaction with grounded language agents. Advances in Neural Information Processing Systems, 35:20744-20757, 2022.

Yu, C., Velu, A., Vinitsky, E., Gao, J., Wang, Y., Bayen, A., and Wu, Y. The surprising effectiveness of ppo in cooperative multi-agent games. Advances in neural information processing systems, 35:24611-24624, 2022.

Zala, A., Cho, J., Lin, H., Yoon, J., and Bansal, M. Envgen: Generating and adapting environments via 1 lms for training embodied agents, 2024. URL https: //arxiv.org/abs/2403.12014.

Zhang, H., Feng, S., Liu, C., Ding, Y., Zhu, Y., Zhou, Z., Zhang, W., Yu, Y., Jin, H., and Li, Z. Cityflow: A multiagent reinforcement learning environment for large scale city traffic scenario. In The world wide web conference, pp. 3620-3624, 2019.

Zhang, K., SUN, T., Tao, Y., Genc, S., Mallya, S., and Basar, T. Robust multi-agent reinforcement learning with model uncertainty. In Larochelle, H., Ranzato, M., Hadsell, R., Balcan, M., and Lin, H. (eds.), Advances in Neural Information Processing Systems, volume 33, pp. 10571-10583. Curran Associates, Inc., 2020. URL https://proceedings.neurips. cc/paper_files/paper/2020/file/ 774412967f19ea61d448977ad9749078-Paper. pdf.

Zhang, M., Zhao, P., Luo, H., and Zhou, Z.-H. Noregret learning in time-varying zero-sum games. In Chaudhuri, K., Jegelka, S., Song, L., Szepesvari, C., Niu, G., and Sabato, S. (eds.), Proceedings of the 39th International Conference on Machine Learning, volume 162 of Proceedings of Machine Learning Research, pp. 26772-26808. PMLR, 17-23 Jul 2022. URL https://proceedings.mlr.press/ v162/zhang22an.html.

Zhang, S., Shen, L., and Han, L. Learning meta representations for agents in multi-agent reinforcement learning. arXiv preprint arXiv:2108.12988, 2021.

Zhang, X.-Y., Liu, Y., Arcaini, P., Jiang, M., and Zheng, Z. Met-mapf: A metamorphic testing approach for multiagent path finding algorithms. ACM Transactions on Software Engineering and Methodology, 33(8):1-37, 2024.

Zhao, W., Queralta, J. P., and Westerlund, T. Sim-to-real transfer in deep reinforcement learning for robotics: a survey. In 2020 IEEE Symposium Series on Computational Intelligence (SSCI), pp. 737-744, 2020. doi: 10.1109/SSCI47803.2020.9308468.

## A. Additional Experimental Details

## A.1. Dataset Details

We use the Cityflow environment with three publicly available datasets derived from real-world data. We use the Jinan $(1 \times 3)$ dataset from PressLight (Wei et al., 2019a) and the Jinan $(3 \times 4)$ and Hangzhou $(4 \times 4)$ datasets from CoLight (Wei et al., 2019b). Each dataset contains a roadnet.json file that gives the topology of the road network and a flow.json file that gives the vehicle routes and flow patterns. A more detailed list of dataset statistics can be found in Table 2.

## A.2. Environment Details

In our experiments, each agent corresponds to a traffic light controlling an intersection. Therefore, the Jinan environments have 3 and 12 agents, respectively, while the Hangzhou environment has 16 agents. Each traffic light agent can choose from 8 possible actions, where each action represents a specific signal phase. A phase refers to a predefined combination of green and red signals assigned to incoming lanes, typically allowing certain directions of traffic (e.g., straight-through, left-turn) while restricting others. Figure 2 illustrates each phase. The observation for each intersection is composed of information about all ingoing and outgoing cars in each lane, such as their position, velocity, and lane number. Each agent has partial observability and cannot use information that is outside the local observation to make decisions. At time $t$, the global state $s_{t}$ is the concatenation of all local observations. The global reward is defined as $\lambda_{f} T_{f}+\lambda_{w} T_{w}$, where $T_{f}$ is the total time vehicles are moving, $T_{w}$ is the total time vehicles are waiting in traffic, and $\lambda_{f}, \lambda_{w}$ are hyperparameters. In practice, we set $\lambda_{f}=0.033$ and $\lambda_{w}=0$.

We evaluate our traffic control policies using several real-world metrics that reflect their effectiveness. Wait time measures the total duration that vehicles remain stationary (i.e., with zero speed) during their journeys. Delay time captures the additional time each vehicle takes to reach its destination compared to the ideal travel time in the absence of any traffic signals or congestion. Finally, we calculate the throughput, which is the total number of vehicles that complete their routes before the end of the episode.

| Dataset | \# Intersections | Mean | Std | Max | Min | \# Lanes | Time Steps |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| Hangzhou | 16 | 526.63 | 86.70 | 676 | 256 | 3 | 3600 |
| Jinan (3 × 4) | 12 | 250.70 | 38.21 | 335 | 208 | 3 | 3600 |
| Jinan (1 × 3) | 3 | 278.23 | 18.47 | 322 | 229 | 3 | 3600 |

Table 2. Data statistics of real-world traffic datasets. Arrival rates are reported vehicles per 300 seconds.

![](https://cdn.mathpix.com/cropped/56665d50-bdd5-4925-b36a-6586ca643ed8-12.jpg?height=199&width=1695&top_left_y=2054&top_left_x=188)
Figure 2. Illustration of all 8 phases for each intersection. Phases are designed so that only two lanes can be active at any time.

## A.3. Context Parameterization Details

| Parameter | Description | Range |
| :--- | :--- | :--- |
| length | Length of each car | 1-10 m |
| width | Width of each car | 1-5 m |
| maxPosAcc | Max acceleration when speeding up | $0.5-5 \mathrm{~m} / \mathrm{s}^{2}$ |
| maxNegAcc | Max deceleration when braking | $0.5-5 \mathrm{~m} / \mathrm{s}^{2}$ |
| usualPosAcc | Default acceleration when speeding up | $1-5 \mathrm{~m} / \mathrm{s}^{2}$ |
| usualNegAcc | Default deceleration when braking | $1-5 \mathrm{~m} / \mathrm{s}^{2}$ |
| minGap | Minimum gap between cars | 1-10 m |
| maxSpeed | Maximum speed a car can travel | 3-15 m/s |
| headwayTime | Desired time to reach the vehicle in front | 1-5 s (int) |

Table 3. Context parameters used for curriculum learning and their specified ranges.

## A.4. Hyperparameters

The MAPPO algorithm is adapted from the ePYMARL library (Papoudakis et al., 2021). We provide a full list of algorithmic environment hyperparameters in Table 4. We also use an Adam optimizer with a learning rate of 0.003 to train the cost estimator. We also list the hyperparameters of cMALC-D and the parameters used for the LLM in Tables 5 and 6 respectively.

Table 4. Hyperparameter for MAPPO
| MAPPO Hyperparameters |  |
| :--- | :--- |
| Eps Clip | 0.2 |
| Epsilon Anneal Time | 180000 |
| Learning Rate (lr) | 0.0003 |
| Hidden Dim | 128 |
| Mini Epochs | 4 |
| Entropy Coef | 0.001 |
| Target Update Interval | 0.01 |
| Batch Size | 1 |
| Buffer Size | 10 |


Table 5. cMALC-D Hyperparameters
| Hyperparameter |  |
| :--- | :--- |
| $A$ | MAPPO |
| $M$ | Qwen2.5-7B-Instruct-AWQ |
| $\alpha$ | 0.5 |
| $w$ | 3 |
| $\delta$ | 0.1 |
| $k$ | 3 |


Table 6. LLM Hyperparameters
| Hyperparameter |  |
| :--- | :--- |
| Temperature | 0.7 |
| Top-p | 0.9 |
| Max New Tokens | 400 |


## B. Further Results

![](https://cdn.mathpix.com/cropped/56665d50-bdd5-4925-b36a-6586ca643ed8-14.jpg?height=292&width=1693&top_left_y=322&top_left_x=189)
Figure 3. Individual feature values over time for cMALC-D for JN 1 × 3.

![](https://cdn.mathpix.com/cropped/56665d50-bdd5-4925-b36a-6586ca643ed8-14.jpg?height=292&width=1691&top_left_y=791&top_left_x=191)
Figure 4. Individual feature values over time for cMALC-D for HZ.

![](https://cdn.mathpix.com/cropped/56665d50-bdd5-4925-b36a-6586ca643ed8-14.jpg?height=292&width=1691&top_left_y=1259&top_left_x=191)
Figure 5. Individual feature values over time for cMALC-D for JN $3 \times 4$.

![](https://cdn.mathpix.com/cropped/56665d50-bdd5-4925-b36a-6586ca643ed8-14.jpg?height=651&width=718&top_left_y=1740&top_left_x=681)
Figure 6. Correlation matrix for cMALC-D generated curriculum on the JN 1 × 3 environment.

![](https://cdn.mathpix.com/cropped/56665d50-bdd5-4925-b36a-6586ca643ed8-15.jpg?height=651&width=722&top_left_y=243&top_left_x=677)
Figure 7. Correlation matrix for cMALC-D generated curriculum on the HZ environment.

![](https://cdn.mathpix.com/cropped/56665d50-bdd5-4925-b36a-6586ca643ed8-15.jpg?height=651&width=720&top_left_y=1085&top_left_x=679)
Figure 8. Correlation matrix for cMALC-D generated curriculum on the JN environment.

## B.1. LLM Prompts

Table 7: The following table contains the prompts used for the LLM, both initially and after receiving data from the environments.

This is the initial prompt given to the LLM.
System: You are a curriculum designer for traffic simulations. Your goal is to generate a curriculum for training an agent to optimize traffic flow. This curriculum needs to test the agent's ability to handle various traffic conditions. Generate one plausible set of car parameters within the given bounds:

- length: (1.0-10.0)
- width: (1.0-5.0)
- maxPosAcc: (0.5-5.0)
- maxNegAcc: (0.5-5.0)
- usualPosAcc: (1.0-5.0)
- usualNegAcc: (1.0-5.0)
- minGap: (1.0-10.0)
- maxSpeed: (3.0-15.0)
- headwayTime: (1-5, integer)

Output a single JSON object of parameter values.

LLM: ...
This is the prompt given to the LLM at all later timesteps, after having results from previous contexts
System: You are a curriculum designer for traffic light simulation. Your goal is to generate a curriculum for training an agent to optimize traffic flow. This curriculum needs to test the agent's ability to handle various traffic conditions.

Use the past trial data to propose the next car configuration for training.
Analyze these past car parameter trials and determine how to generate the next task:
[results given in json format here]
Car Performance Assessment:

1. What parameter combinations were successful?
2. What weaknesses should be addressed?
3. What logical evolutions can we make?
4. Suggest specific values or parameter patterns to evolve the curriculum.

Format your response as:

-1-2 sentences summarizing key insights
- Then "NEXT TASK SUGGESTION:" followed by a JSON object of new car parameters satisfying the bounds:
- length: (1.0-10.0)
- width: (1.0-5.0)
- maxPosAcc: (0.5-5.0)
- maxNegAcc: (0.5-5.0)
- usualPosAcc: (1.0-5.0)
- usualNegAcc: (1.0-5.0)
- minGap: (1.0-10.0)
- maxSpeed: (3.0-15.0)
- headwayTime: (1-5, integer)

Please generate your insights and new parameters.

LLM: ...


[^0]:    ${ }^{1}$ Department of Computer Science, University of Maryland, College Park, Maryland, USA ${ }^{2}$ School of Computing and Augmented Intelligence, Arizona State University, Tempe, Arizona, USA. Correspondence to: Anirudh Satheesh [anirudhs@terpmail.umd.edu](mailto:anirudhs@terpmail.umd.edu), Keenan Powell [kpowell1@terpmail.umd.edu](mailto:kpowell1@terpmail.umd.edu).

    Proceedings of the International Conference on Machine Learning MAS Workshop, Vancouver, Canada. PMLR 267, 2025. Copyright 2025 by the author(s).

