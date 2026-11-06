# SPOTting the Future: Lookahead Explanations for Deep Reinforcement Learning 

Tamar Gozlan ${ }^{1}$, Claudia Goldman ${ }^{2}$<br>${ }^{1}$ Benin School of Computer Science and Engineering, The Hebrew University of Jerusalem<br>${ }^{2}$ Hebrew University Business School, Data Science Department, The Hebrew University of Jerusalem<br>\{tamar.gozlan, claudia.goldman\}@mail.huji.ac.il


#### Abstract

Deep reinforcement learning (DRL) agents achieve strong performance in complex environments, yet their decision-making processes remain difficult to interpret. We introduce SPOT (Sampling Policy Observation Tree), a novel model-agnostic, sampling-based framework for interpreting DRL policies. Given access to the policy and an environment simulator, SPOT constructs an interpretable finite-horizon tree by sampling actions and recursively simulating the resulting successor states. The tree provides an empirical representation of the policy's action preferences and their possible downstream evolution. We provide formal guarantees establishing SPOT's asymptotic recovery of the policy's unique most probable action and characterizing its disagreement behavior under high-entropy policies. We demonstrate SPOT in the SUMO-RL traffic-signal control domain. The case study illustrates how its tree-based representation can be used to inspect policy preferences, compare alternative future trajectories, and reveal downstream behaviors that are not visible through single-timestep feature-attribution methods.


## 1 Introduction

Despite its success in complex decision-making tasks, the application of deep reinforcement learning (DRL) in real-world settings remains limited due to its reliance on large amounts of data, sensitivity to changing environments, and lack of interpretability (e.g., [Lekadir et al., 2025]). Existing explainable AI (XAI) methods for DRL largely focus on featurelevel attribution, identifying which inputs influence a given action. While useful, these approaches are inherently limited to single timesteps and do not capture how decisions affect future states. As a result, they fail to explain long-term consequences or detect suboptimal decisions whose impact emerges over time.

We introduce SPOT (Sampling Policy Observation Tree), a novel XAI framework that addresses these limitations by modeling the distribution of future trajectories induced by the agent's policy. SPOT constructs an interpretable tree through action sampling and state expansion, enabling trajectoryaware explanations that explicitly compare the outcomes of alternative actions.

We consider a human-in-the-loop setting where the agent acts as a decision-support system. Explanations must therefore be actionable, enabling operators to assess whether to follow or override recommendations. SPOT provides domain-readable summaries that highlight key signals to support such decisions.

We demonstrate SPOT in a SUMO-RL traffic control environment, showing that it uncovers behaviors missed by single-timestep explanations and enables more informed decisions.

## 2 Related Work

Deep reinforcement learning (DRL) combines reinforcement learning [Sutton and Barto, 2018] with deep neural networks to learn policies from high-dimensional observations. This integration allows RL to scale to complex environments by leveraging powerful function approximation capabilities [Dong et al., 2020; Arulkumaran et al., 2017].

### 2.1 Taxonomy of DRL Methods

DRL methods are commonly categorized into value-based, policy-based and actor-critic methods. This classification reflects different approaches to solving Markov Decision Processes (MDPs), where the goal is to maximize expected cumulative reward [Dong et al., 2020]. The MDP is given by the tuple $<S, A, P, R, \gamma>$, where $S$ represents the state space, $A$, the actions set, $P$ the transition probabilities (that are not explicitly known by the DRL solution), the reward function $R$ and a discount parameter $\gamma$.
Scope of Taxonomy. Our taxonomy focuses on pure DRL methods, where the core learning and decision-making components are parameterized by deep neural networks. Hybrid systems are excluded because their additional mechanisms fall outside a unified DRL taxonomy. However, our explainability framework can still be applied to the DRL component within such systems.

### 2.2 Value-Based Methods

Value-based reinforcement learning methods aim to estimate value functions that quantify the expected return of states or

![](https://cdn.mathpix.com/cropped/a53639b4-ac9c-44c1-aea0-e9bb01f03add-2.jpg?height=535&width=1238&top_left_y=183&top_left_x=443)
Figure 1: Taxonomy of deep reinforcement learning methods, categorized into value-based, policy-based, and actor-critic approaches. Based on [Dong et al., 2020].

state-action pairs. The state-value function $V(s)$ represents the expected cumulative reward when starting from state $s$, while the action-value function $Q(s, a)$ represents the expected return of taking action $a$ in state $s$ and following a given policy thereafter.
Formally, the state-value function, following a policy $\pi$, is defined as:

$$
V^{\pi}(s)=\mathbb{E}_{\pi}\left[\sum_{t=0}^{\infty} \gamma^{t} r_{t} \mid s_{0}=s\right],
$$

and the action-value function as:

$$
Q^{\pi}(s, a)=\mathbb{E}_{\pi}\left[\sum_{t=0}^{\infty} \gamma^{t} r_{t} \mid s_{0}=s, a_{0}=a\right] .
$$

Q-learning forms the foundation of modern value-based reinforcement learning, where the optimal policy is obtained by selecting actions that maximize the learned $Q$-function. Most subsequent advancements build upon this core formulation, introducing improvements in stability and performance without fundamentally altering the underlying algorithm [McKenzie and McDonnell, 2022].

A major breakthrough occurred with the introduction of the Deep Q-Network (DQN), which combines Q-learning with deep neural networks to approximate value functions in highdimensional state spaces [Mnih et al., 2013]. DQN enabled end-to-end learning from raw inputs and achieved humanlevel performance on Atari benchmarks. Following this milestone, a rich line of work has emerged extending DQN, with each variant designed to address specific shortcomings such as overestimation bias, inefficient sampling, or representation limitations. Notable examples include Double DQN [van Hasselt et al., 2016], prioritized experience replay, and dueling architectures. While these methods differ in their design objectives, they largely retain the core Q-learning framework.

### 2.3 Policy-Based Methods

Policy-based methods directly parameterize the policy $\pi(a \mid s)$ and optimize it using gradient-based methods. The theoretical foundation of policy gradient methods was established by the REINFORCE algorithm [Williams, 1992], which provides an unbiased estimator of the gradient of expected reward.

$$
\nabla_{\theta} J(\theta)=\mathbb{E}\left[(r-b) \nabla_{\theta} \log \pi_{\theta}(a \mid s)\right]
$$

This expression defines how the policy parameters $\theta$ should be updated to maximize expected return. The term $\nabla_{\theta} \log \pi_{\theta}(a \mid s)$ captures the sensitivity of the policy to parameter changes, indicating how a small adjustment in $\theta$ affects the probability of selecting action $a$ in state $s$. The scalar term $(r-b)$ represents the advantage of the action, measuring how much better or worse the observed return $r$ is compared to a baseline $b$.

Intuitively, this update rule increases the probability of actions that yield higher-than-expected returns and decreases the probability of actions that perform worse than expected. Using the baseline $b$ reduces the variance of the gradient estimate, leading to more stable learning.

In practice, modern implementations of policy gradient methods are often referred to as Vanilla Policy Gradient [Schulman et al., 2017], which follows the same fundamental principle as REINFORCE but typically incorporates practical improvements such as batch updates, reward-to-go estimation, and normalization techniques to improve training stability and efficiency.

A key insight of policy gradient methods is that they perform stochastic gradient ascent on the expected return without requiring an explicit model of the environment. In expectation, the update direction aligns with the true gradient of the objective function, ensuring that the policy improves over time.

### 2.4 Actor-Critic Methods

Actor-critic methods combine the advantages of value-based and policy-based approaches by maintaining two components: an actor that represents the policy, and a critic that estimates a value function [Grondman et al., 2012]. These approaches jointly learn a policy and a value function, unlike earlier methods that learn only one. The critic evaluates the current policy by estimating the expected return, while the
actor updates the policy parameters based on this feedback. This interaction reduces the high variance inherent in policy gradient methods while retaining their favorable convergence properties.
Typically, the policy update is guided by the temporaldifference (TD) error which serves as an estimate of the advantage of the taken action:

$$
\delta_{t}=r_{t+1}+\gamma V\left(s_{t+1}\right)-V\left(s_{t}\right),
$$

The resulting policy gradient update takes the form:

$$
\nabla_{\theta} J(\theta)=\mathbb{E}\left[\delta_{t} \nabla_{\theta} \log \pi_{\theta}(a \mid s)\right],
$$

where $\nabla_{\theta} \log \pi_{\theta}(a \mid s)$ captures the sensitivity of the policy to parameter changes, and $\delta_{t}$ indicates whether the action performed better or worse than expected.

As in policy-based methods, this update reinforces actions yielding higher-than-expected returns while suppressing suboptimal ones. Using a learned value function as a baseline reduces the variance of the gradient estimates, leading to more stable and efficient learning.

### 2.5 Explainable Deep Reinforcement Learning Methods

Explainability in deep reinforcement learning (XRL) aims to make an agent's decisions, strategies, and failure modes more transparent to human observers. This need is particularly critical in DRL, where policies are typically represented by deep neural networks, making the decision-making process difficult to interpret in complex environments. Recent work categorizes XRL methods according to the level at which explanations are generated, including feature-level, state-level, dataset-level, and model-level approaches [Cheng et al., 2025].

Feature-level explanations. Feature-level methods aim to identify which components of the input most influence the agent's decisions. For example, SHAP [Lundberg and Lee, 2017] provides a model-agnostic framework based on Shapley values to attribute importance to input features. While these methods offer insight into which features influence decisions, they remain limited to single timesteps and primarily capture low-level correlations, without explaining how decisions affect future outcomes.

State-level explanations. State-level methods explain decisions by identifying important states in the agent's trajectory and analyzing their impact on performance. Prior work includes offline methods that analyze pre-collected trajectories, such as AIRS [Yu et al., 2023]. These methods depend on the quality of collected data and may fail to capture unseen states. Online approaches, such as LazyMDP [Jacq et al., 2022], identify critical steps by modifying actions during interaction. Another line of work uses causal models to explain decisions; for example, [Madumal et al., 2019] learn structural causal models during training to capture cause-effect relationships between variables and actions, while assuming a directed acyclic graph (DAG) specifying the causal relationships between variables is given. These models enable the generation of contrastive explanations (e.g., "why this action and not another") by reasoning over counterfactual scenarios. While effective for highlighting influential states, these approaches may not generalize well to long-term or global policy behavior.
Dataset-level explanations. Dataset-level methods explain agent behavior by quantifying how training data influences the learned policy. These approaches provide a global perspective by identifying influential trajectories or experiences. For example, Data Shapley methods [Ghorbani and Zou, 2019] assign importance scores to data points based on their contribution to policy performance. While such methods help diagnose training dynamics and guide data collection, they are computationally expensive and do not provide insight into individual decisions.

Model-level explanations. Model-level methods provide structured, high-level explanations by analyzing the learned policy or the underlying environment model. For example, [Finkelstein et al., 2022] generate explanations by applying transformations to a Markov Decision Process (MDP) until the agent's behavior aligns with an observer's expectations. These transformations reveal which aspects of the environment, such as constraints or dynamics, explain discrepancies between expected and observed behavior. While such approaches provide global insight into policy behavior, they often require access to a model of the environment and rely on additional assumptions (e.g., a human-observer policy).
Summary. Overall, existing XRL methods differ in both what they explain and how they explain it. Feature- and state-level methods are often useful for local, post-hoc interpretation, whereas dataset-level methods summarize broader behavior, and model-level methods provide more structured and often more semantically meaningful accounts of decision making.

## 3 SPOT: Sampling Policy Observation Tree

We propose SPOT (Sampling Policy Observation Tree), an online sampling-based structure designed to expose and interpret the decision-making process of deep reinforcement learning agents. SPOT constructs a tree rooted at the current state and expands it using samples drawn from the agent's policy, thereby providing an interpretable representation of action preferences and their relative likelihoods.

### 3.1 Model-Agnostic Policy Extraction

SPOT assumes access to a stochastic policy $\pi(a \mid s)$ defined over a finite action space $\mathcal{A}=\left\{a_{1}, \ldots, a_{k}\right\}$. For policybased and actor-critic methods, this policy is directly available as the output of the actor network. For value-based methods, which estimate an action-value function $Q(s, a)$, we derive a stochastic policy using a softmax transformation [Sutton and Barto, 2018]:

$$
\pi\left(a_{i} \mid s\right)=\frac{\exp \left(Q\left(s, a_{i}\right)\right)}{\sum_{j=1}^{k} \exp \left(Q\left(s, a_{j}\right)\right)}
$$

Since a stochastic policy can be derived for each class of deep reinforcement learning methods, SPOT is model-agnostic and can be applied in all settings.

```
Algorithm 1 SPOT Tree Construction
Require: Initial state \(s\), policy \(\pi\), simulator \(\mathcal{E}\)
Require: Sample count \(N\), maximum depth \(K\)
Ensure: SPOT tree \(\mathcal{T}\) rooted at \(s\)
    Initialize \(\mathcal{T}\) with a root node representing \(s\)
    for \(d=0, \ldots, K-1\) do
        for each node \(v\) at depth \(d\) do
            Let \(s_{v}\) denote the state represented by \(v\)
            Draw \(A_{1}, \ldots, A_{N} \sim \pi\left(\cdot \mid s_{v}\right)\)
            for each distinct sampled action \(a_{i}\) do
                \(C_{i} \leftarrow \sum_{n=1}^{N} \mathbf{1}\left\{A_{n}=a_{i}\right\}\)
                \(s_{i}^{\prime} \leftarrow \mathcal{E}\left(s_{v}, a_{i}\right)\)
                Add a child representing \(s_{i}^{\prime}\) to \(v\)
                Label the branch with ( \(a_{i}, C_{i}\) )
            end for
        end for
    end for
    return \(\mathcal{T}\)
```


### 3.2 Tree Construction

SPOT assumes access to an agent's policy $\pi$ and an environment simulator $\mathcal{E}$ capable of generating successor states. Given a current state $s$, SPOT initializes a root node representing $s$ and draws $N$ independent action samples:

$$
A_{1}, \ldots, A_{N} \sim \pi(\cdot \mid s) .
$$

Let $\mathcal{A}=\left\{a_{1}, \ldots, a_{k}\right\}$ denote the action space. Rather than creating a separate branch for every sample, SPOT aggregates identical actions. The visit count of action $a_{i}$ is

$$
C_{i}:=\sum_{n=1}^{N} \mathbf{1}\left\{A_{n}=a_{i}\right\}, \quad \sum_{i=1}^{k} C_{i}=N .
$$

For each action $a_{i}$ with $C_{i}>0$, the simulator generates the successor state

$$
s_{i}^{\prime}=\mathcal{E}\left(s, a_{i}\right) .
$$

SPOT then creates a child node representing $s_{i}^{\prime}$ and labels the corresponding branch with $a_{i}$ and $C_{i}$. The procedure is applied recursively. At each node of depth $d<K$, SPOT samples $N$ actions from the policy at the node's state, aggregates the samples by action, and simulates the corresponding transitions. Expansion continues until the predefined maximum depth $K$ is reached, producing a finite-horizon tree of the policy's local decision behavior. Algorithm 1 summarizes the construction procedure.
This expansion is applied recursively. At each node of depth $d$, we draw $N$ samples from the policy at the corresponding state and construct its child nodes accordingly. The process continues until a predefined maximum depth $K$ is reached, yielding a multi-level tree that captures the agent's decisionmaking over a finite lookahead horizon.

### 3.3 Theoretical Guarantees

We provide theoretical justification for SPOT by analyzing the relationship between its empirical estimates and the underlying policy.

Theorem 1 (Consistency with the Greedy Policy). Let $a^{\star}=$ $\arg \max _{a \in \mathcal{A}} \pi(a \mid s)$ be the unique greedy action, and let $C_{i}$ denote the visit count of action $a_{i}$ obtained from $N$ i.i.d. samples drawn from $\pi(\cdot \mid s)$. Then,

$$
\operatorname{Pr}\left(\arg \max _{a_{i} \in \mathcal{A}} C_{i}=a^{\star}\right) \rightarrow 1 \quad \text { as } N \rightarrow \infty .
$$

This result establishes that SPOT recovers the greedy action in the limit of large sample sizes (proof in the Supplementary Material).

Theorem 2 (Disagreement Under Maximum Uncertainty). Let $\mathcal{A}=\left\{a_{1}, \ldots, a_{k}\right\}$, and define

$$
T_{N}:=\arg \max _{a_{i} \in \mathcal{A}} C_{i},
$$

with ties broken uniformly at random. As the policy approaches the uniform distribution,

$$
\pi\left(a_{i} \mid s\right) \rightarrow \frac{1}{k},
$$

the disagreement probability satisfies

$$
\operatorname{Pr}\left(T_{N} \neq a^{\star}\right) \rightarrow \frac{k-1}{k} .
$$

This result characterizes the behavior of SPOT under highentropy policies, where action preferences become indistinguishable (proof in the Supplementary Material).

### 3.4 Extending SPOT for Rich Policy Analysis

While SPOT represents action preferences through visit counts, the tree structure naturally supports the integration of additional signals that enrich the interpretability of the agent's decision-making process.
Node-Level Information. Each node in the SPOT tree can store auxiliary quantities beyond visit counts, including the critic's value estimate $V(s)$, action-value estimates $Q(s, a)$, advantage estimates $A(s, a)$, and observed rewards along sampled trajectories.

These quantities are computed during tree expansion through environment interaction. For each sampled action, the environment is advanced from the node's state to obtain a successor state $s^{\prime}$ and an immediate reward $r(s, a)$. When a value function is available in the DRL model, the value estimates $V(s)$ and $V\left(s^{\prime}\right)$ are obtained directly from this function. The advantage $A(s, a)$ can be computed using a onestep temporal-difference estimate.

Incorporating these signals provides a richer characterization of each decision, capturing not only action likelihoods but also their expected utility and contribution to long-term outcomes.

Tree-Based Analysis. The SPOT structure enables the extraction of explanations from the agent's decision-making process by analyzing the information encoded in the tree. Similar to planning-based approaches, where tree structures expose the agent's reasoning over possible future trajectories, SPOT provides access to both local decisions and forwardlooking behavior.

In particular, the explanation methods introduced by [Goldman et al., 2025] are directly applicable in the SPOT setting. Plan Next explanations describe the agent's expected future behavior by identifying high-probability trajectories in the tree, effectively indicating what the agent is likely to do next. Contrastive explanations compare alternative branches to explain why a selected action is preferred over other feasible actions, highlighting the differences between competing choices. Finally, Value Component explanations decompose value-related quantities stored in the tree, such as accumulated rewards or value estimates, to explain the contribution of different factors to the agent's decision, when such quantities admit a meaningful decomposition.

By supporting these explanation methods, SPOT enables a structured analysis of both the immediate and long-term consequences of decisions for DeepRL solutions.

Global Behavior Summarization. Beyond local explanations, the SPOT framework can be used to construct a global view of an agent's behavior by identifying and analyzing critical states. Prior work has shown that states in which different actions lead to substantially different outcomes are particularly informative for understanding an agent's strategy [Amir and Amir, 2018].

In SPOT, critical states can be identified by measuring the divergence between the outcomes of alternative actions. States where different actions lead to large differences in expected return or future trajectories are flagged as high-impact decision points. For example, a state where one action leads to low congestion while another results in significant delay is considered critical. To avoid redundancy, we select critical states that represent different regions of the state space (e.g., different traffic patterns or congestion levels). Aggregating the SPOT trees rooted at these states provides a structured summary of the agent's policy; this component is not implemented in the current work and will be reported separately.

## 4 Case Study: Traffic Signal Control

In this section, we demonstrate SPOT on traffic-signal control environment built with SUMO [Behrisch et al., 2011]. The underlying decision-making problem is to dynamically select the traffic signal phase at each timestep so as to minimize cumulative vehicle waiting time at a signalized intersection. In our setting the agent does not act autonomously. Instead, a human operator remains in the loop and uses the agent's recommendations to guide decision-making. In this context, explanations are not merely descriptive but must support actionable oversight: the operator must be able to assess whether to follow or override the agent's decision. We show that SPOT produces temporally grounded, domain-readable explanations that surface critical operational signals that are invisible to single-timestep attribution methods like SHAP [Lundberg and Lee, 2017]. We first describe the explanation extraction pipeline (Section 4.1), then the experimental setup (Section 4.2), and finally a disruption scenario designed to expose the blind spot of attribution-only methods (Section 4.3).

### 4.1 Explanation Extraction Pipeline

Given a SPOT tree for each decision step, the explanation pipeline converts raw numerical tree data into humanreadable text through four successive stages.
Stage 1 - Observation decoding. The 21-dimensional observation vector produced by SUMO-RL is decoded into domain concepts over eight incoming lanes, including the active signal phase, a minimum-green indicator, and per-lane traffic features. (A detailed description of these components is provided in the Supplementary Material).
Stage 2 - Path extraction and trend detection. Two paths are extracted from each tree. The chosen path follows the highest-visit child at every depth, tracing the most likely future trajectory induced by the policy. This corresponds to the Plan-Next (PN) explanation in Goldman et al. [2025], capturing what the agent is expected to do next. The counterfactual path starts from the depth-1 node with the secondhighest visit count and then follows the highest-visit branch thereafter, representing the most plausible alternative trajectory. This corresponds to the Contrastive (CON) explanation in Goldman et al. [2025], capturing what would have happened had a different action been taken.
For each path, we extract six scalar sequences along the trajectory: critic values, immediate rewards, advantages, policy confidence, per-lane queue lengths, and per-lane densities. For each sequence, we compute a qualitative trend label through the following steps:

1. Net change. We summarize each sequence by its overall change between the first and last timestep:
$$
\Delta=x_{T}-x_{0} .
$$
This captures whether the quantity increases, decreases, or remains stable along the path. To interpret the magnitude of this change, we compare $|\Delta|$ to two thresholds scaled by the root critic value $V_{0}$ :
$$
\delta_{\text {small }}=0.2\left|V_{0}\right|, \quad \delta_{\text {large }}=0.6\left|V_{0}\right| .
$$
Changes smaller than $\delta_{\text {small }}$ are treated as negligible (flat), changes between $\delta_{\text {small }}$ and $\delta_{\text {large }}$ are considered small, and changes larger than $\delta_{\text {large }}$ are considered large. Combining magnitude with the sign of $\Delta$ yields five coarse categories: large positive, small positive, flat, small negative, and large negative.
2. Trajectory shape. We then examine step-by-step changes along the sequence to determine whether the trajectory is: (i) monotonic (consistently increasing or decreasing), or (ii) non-monotonic (changing direction).
3. Final classification. Combining the net change and the trajectory shape produces one of seven trend categories: monotone-large-positive, monotone-smallpositive, monotone-large-negative, monotone-smallnegative, non-monotone-net-positive, non-monotonenet-negative, or flat.

Stage 3 - Signal-strength filtering. Not all detected trends are informative enough to be included in the explanation. We therefore apply a signal-strength filter that retains
only trends that exhibit sufficient magnitude or clear directional structure, and suppresses weak or ambiguous signals.

The filter removes noise (small fluctuations or inconsistent patterns) and keeps only trends that provide actionable insight into the system's behavior. Table 2 in the Supplementary Material summarizes the filtering criteria.
Stage 4 - Stance scoring and actionable summary. The chosen path (chosen_dir) is compared against the alternative path (alt_dir) by aggregating evidence across multiple aspects into a single scalar score. Each aspect contributes a signed vote, where positive values support chosen_dir and negative values support alt_dir. The final score is obtained by summing all votes and is mapped to a recommendation: high positive scores indicate Trust, intermediate scores indicate Watch, and strongly negative scores indicate Intervene. Full scoring rules and thresholds are provided in the Supplementary Material file.
Actionable summary. At each decision step, the system produces a concise, one-paragraph summary for the operator. It includes a stance label (Trust, Watch, or InterVENE), the key signals driving the decision, and an indication of the agent's confidence. When the stance is Intervene, the summary also identifies the preferred alternative phase and explains why it is favored.

### 4.2 Experimental Setup

Simulation environment. We use the SUMO-RL Gymnasium wrapper ${ }^{1}$ with a single four-way signalized intersection. Each episode runs for 3,600 simulated seconds. The observation space follows the default SUMO-RL encoding:

```
obs = [phase_one_hot, min_green,
    lane densities, lane queues]
```

which in our network yields a 21 -dimensional state vector. The reward is the change in cumulative vehicle waiting time (diff-waiting-time), so negative reward corresponds to increasing delay. The action space consists of four discrete signal phases (Figure 2), each enabling a set of nonconflicting traffic movements. The minimum green time is 5 s, and every phase transition incurs a 2 s yellow interval. Consequently, the agent acts every 5 simulated seconds (delta_time=5).
Policy. We train a Proximal Policy Optimization (PPO) agent for 100,000 timesteps using Stable-Baselines3 ${ }^{2}$ with standard hyperparameters, including a discount factor of $\gamma=$ 0.99 and a clipping range of 0.2. The agent uses an MLP actor-critic policy and is trained in the single-agent SUMORL environment defined by the two-way single-intersection network and its associated traffic-demand route file. At inference time, the agent acts deterministically according to

$$
a_{t}=\arg \max _{a} \pi\left(a \mid s_{t}\right) .
$$

SPOT Configuration. At each decision step, SPOT constructs a lookahead tree by sampling $N=100$ stochastic actions from the trained policy at every node and expanding the tree to depth $K=3$.

[^0]![](https://cdn.mathpix.com/cropped/a53639b4-ac9c-44c1-aea0-e9bb01f03add-6.jpg?height=509&width=552&top_left_y=200&top_left_x=1246)
Figure 2: Signal phases (agent's actions) used in the SUMO-RL environment.

### 4.3 Accident Scenario: Demonstrating SPOT's Future-Aware Reasoning

Motivation. Methods such as SHAP provide explanations based solely on the current observation. As a result, disruptions that do not immediately affect the observed state-but lead to future degradation-remain undetected. To highlight this limitation, we design a scenario in which a lane blockage is placed upstream of the sensor range. This ensures that the current feature vector appears normal, while the system's performance deteriorates over time.

Scenario design. At $t=600$ (step 120), we introduce a disruption by placing a stationary vehicle on the northbound lane upstream of the sensor coverage region (Figure 3). This causes a queue to form outside the observed region, making the resulting congestion unobservable in the agent's input. The disruption lasts 600 seconds (steps 120-240), allowing congestion to accumulate and its long-term impact to become apparent.

![](https://cdn.mathpix.com/cropped/a53639b4-ac9c-44c1-aea0-e9bb01f03add-6.jpg?height=629&width=471&top_left_y=1667&top_left_x=1289)
Figure 3: Lane-level view of the disruption. The blockage is located upstream of the sensor zone, causing a queue that remains outside the observed region.

In SUMO-RL, traffic is measured only near the stop line. Since the disabled vehicle is positioned upstream, the resulting queue lies outside the sensor's field of view. Consequently, the corresponding queue feature remains light throughout the accident window, even as congestion builds upstream.

This limitation also applies to the SPOT tree: each node is evaluated using the same sensor-based observation, so the blocked lane appears light at all depths. SPOT does not detect the disruption directly, but instead captures its downstream effects.

Example SPOT Explanation. To illustrate SPOT explanations, Figure 4 shows the control panel output for a representative decision during the accident window (step 122). Despite the agent strongly favoring the current phase, SPOT recommends Intervene, identifying an alternative phase that reduces expected future waiting time. Notably, this recommendation arises even though the observed state appears normal, highlighting SPOT's ability to reason beyond immediate observations.

In contrast, Figure 5 shows a later decision (step 172), where SPOT recommends Trust, indicating that the agent's selected phase is well-supported. Here, the lookahead analysis confirms that the current action leads to favorable downstream outcomes.

![](https://cdn.mathpix.com/cropped/a53639b4-ac9c-44c1-aea0-e9bb01f03add-7.jpg?height=266&width=707&top_left_y=1203&top_left_x=256)
Figure 4: SPOT control panel for step 122. The system recommends INTERVENE, suggesting a switch to an alternative phase that improves expected future traffic conditions.

![](https://cdn.mathpix.com/cropped/a53639b4-ac9c-44c1-aea0-e9bb01f03add-7.jpg?height=264&width=707&top_left_y=1712&top_left_x=256)
Figure 5: SPOT control panel for step 172. The system recommends Trust, indicating that the agent's selected phase is supported by favorable expected future outcomes.

Figure 6 shows the SPOT tree corresponding to step 122, where each node encodes visit counts, rewards, critic values, and advantages. The tree reveals that the alternative action leads to more favorable downstream outcomes, even when immediate signals are inconclusive.

For comparison, Figure 7 shows feature-level explanations obtained using SHAP. Although SHAP identifies which fea-

![](https://cdn.mathpix.com/cropped/a53639b4-ac9c-44c1-aea0-e9bb01f03add-7.jpg?height=462&width=685&top_left_y=183&top_left_x=1173)
Figure 6: SPOT for step 122.

![](https://cdn.mathpix.com/cropped/a53639b4-ac9c-44c1-aea0-e9bb01f03add-7.jpg?height=537&width=645&top_left_y=765&top_left_x=1184)
Figure 7: SHAP feature attribution for step 122.

tures drive the agent's immediate decision, it provides no information about the consequences of that decision. Because it operates on a single observation, SHAP cannot account for how traffic conditions evolve over time or how alternative actions would affect future states. In the presence of the upstream disruption-unobservable in the current feature vector-SHAP fails to detect the emerging congestion and instead explains a decision that appears locally reasonable.

## 5 Conclusion

We introduced SPOT, an explainable AI framework for deep reinforcement learning that constructs a sampling-based tree to capture the distribution of future trajectories induced by a policy. The approach is model-agnostic and applies across value-based, policy-based, and actor-critic methods.

We provided theoretical guarantees showing that SPOT faithfully reflects the underlying policy. Empirically, we demonstrated SPOT in a SUMO-RL traffic control setting, where it reveals behaviors not captured by single-timestep explanations. In particular, SPOT uncovers robustness issues arising from partially observable disruptions by reasoning over future trajectories, enabling more informed intervention in a human-in-the-loop setting.

As future work, we plan to conduct user studies to evaluate the actionability of SPOT explanations and their impact on human decision-making.

## References

[Amir and Amir, 2018] Dan Amir and Ofra Amir. Highlights: Summarizing agent behavior to people. In Proceedings of the 17th International Conference on Autonomous Agents and Multiagent Systems (AAMAS), pages 1168-1176. IFAAMAS, 2018.
[Arulkumaran et al., 2017] Kai Arulkumaran, Peter Marc Deisenroth, Miles Brundage, and Anil Anthony Bharath. Deep reinforcement learning: A brief survey. IEEE Signal Processing Magazine, 34(6):26-38, 2017.
[Behrisch et al., 2011] Michael Behrisch, Laura Bieker, Jakob Erdmann, and Daniel Krajzewicz. Sumo - simulation of urban mobility: An overview. In Proceedings of the Third International Conference on Advances in System Simulation (SIMUL), 2011.
[Cheng et al., 2025] Zelei Cheng, Jiahao Yu, and Xinyu Xing. A survey on explainable deep reinforcement learning. arXiv preprint arXiv:2502.06869, 2025.
[Dong et al., 2020] Hao Dong, Zihan Ding, and Shanghang Zhang. Deep Reinforcement Learning: Fundamentals, Research, and Applications. Springer Nature https://doi.org/ 10.1007/978-981-15-4095-0, 2020.
[Finkelstein et al., 2022] Mira Finkelstein, Lucy Liu, Nitsan Levy Schlot, Yoav Kolumbus, David C. Parkes, Jeffrey S. Rosenschein, and Sarah Keren. Explainable reinforcement learning via model transforms. In Advances in Neural Information Processing Systems (NeurIPS), 2022.
[Ghorbani and Zou, 2019] Amirata Ghorbani and James Zou. Data shapley: Equitable valuation of data for machine learning. ICML, 2019.
[Goldman et al., 2025] Claudia V. Goldman, Ronit Bustin, Wenyuan Qi, Zhengyu Xing, Rachel McPhearson-White, and Sally Rogers. The value of real-time automated explanations in stochastic planning. Artificial Intelligence, 343:104323, 2025.
[Grondman et al., 2012] Ivo Grondman, Lucian Busoniu, Gabriel A. D. Lopes, and Robert Babuska. A survey of actor-critic reinforcement learning: Standard and natural policy gradients. IEEE Transactions on Systems, Man, and Cybernetics, Part C, 42(6):1291-1307, 2012.
[Jacq et al., 2022] Alexis Jacq, Johan Ferret, Olivier Pietquin, and Matthieu Geist. Lazy-mdps: Towards interpretable reinforcement learning by learning when to act. Autonomous Agents and Multi-Agent Systems, 2022.
[Lekadir et al., 2025] Karim Lekadir, Alejandro F. Frangi, Antonio R. Porras, Ben Glocker, Celia Cintas, Curtis P. Langlotz, Eva Weicken, Folkert W. Asselbergs, Fred Prior, Gary S. Collins, Georgios Kaissis, Gianna Tsakou, Irène Buvat, Jayashree Kalpathy-Cramer, John Mongan, Julia A. Schnabel, Kaisar Kushibar, Katrine Riklund, Kostas Marias, Lameck M. Amugongo, Lauren A. Fromont, Lena Maier-Hein, Leonor Cerdá-Alberich, Luis Martí-Bonmatí, M. Jorge Cardoso, Maciej Bobowicz, Mahsa Shabani, Manolis Tsiknakis, Maria A. Zuluaga, Marie-Christine Fritzsche, Marina Camacho, Marius George Linguraru, Markus Wenzel, Marleen De Bruijne, Martin G. Tolsgaard, Melanie Goisauf, Mónica Cano Abadía, Nikolaos Papanikolaou, Noussair Lazrak, Oriol Pujol, Richard Osuala, Sandy Napel, Sara Colantonio, Smriti Joshi, Stefan Klein, Susanna Aussó, Wendy A. Rogers, Zohaib Salahuddin, and Martijn P. A. Starmans. FUTURE-AI: International consensus guideline for trustworthy and deployable artificial intelligence in healthcare. BMJ, 388:r340, 2025.
[Lundberg and Lee, 2017] Scott M. Lundberg and Su-In Lee. A unified approach to interpreting model predictions. In Advances in Neural Information Processing Systems (NeurIPS), 2017.
[Madumal et al., 2019] Prashan Madumal, Tim Miller, Liz Sonenberg, and Frank Vetere. Explainable reinforcement learning through a causal lens. arXiv preprint arXiv:1905.10958, 2019.
[McKenzie and McDonnell, 2022] Mark C. McKenzie and Mark D. McDonnell. Modern value-based reinforcement learning: A chronological review. IEEE Access, 10:134704-134720, 2022.
[Mnih et al., 2013] Volodymyr Mnih, Koray Kavukcuoglu, David Silver, Alex Graves, Ioannis Antonoglou, Daan Wierstra, and Martin Riedmiller. Playing atari with deep reinforcement learning. arXiv preprint arXiv:1312.5602, 2013.
[Schulman et al., 2017] John Schulman, Filip Wolski, Prafulla Dhariwal, Alec Radford, and Oleg Klimov. Proximal policy optimization algorithms. arXiv preprint arXiv:1707.06347, 2017.
[Sutton and Barto, 2018] Richard S. Sutton and Andrew G. Barto. Reinforcement Learning: An Introduction. MIT Press, second edition, 2018. Second edition, in progress.
[van Hasselt et al., 2016] Hado van Hasselt, Arthur Guez, and David Silver. Deep reinforcement learning with double q-learning. In Proceedings of the AAAI Conference on Artificial Intelligence (AAAI), volume 30, 2016.
[Williams, 1992] Ronald J. Williams. Simple statistical gradient-following algorithms for connectionist reinforcement learning. Machine Learning, 8(3-4):229-256, 1992.
[Yu et al., 2023] Jiahao Yu, Wenbo Guo, Qi Qin, Gang Wang, Ting Wang, and Xinyu Xing. Airs: Explanation for deep reinforcement learning based security applications. In USENIX Security Symposium, 2023.


[^0]:    ${ }^{1}$ https://github.com/LucasAlegre/sumo-rl
    ${ }^{2}$ https://stable-baselines3.readthedocs.io/

