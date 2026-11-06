# Multi-Agent Reinforcement Learning in Intelligent Transportation Systems: A Comprehensive Survey 

Rexcharles Enyinna Donatus ${ }^{a}$, Kumater Ter ${ }^{a}$ and Daniel Udekwe ${ }^{a, *}$<br>${ }^{a}$ Department of Aerospace of Engineering, Faculty of Air Engineering, Air Force Institute of Technology, Kaduna, Nigeria


#### Abstract

ARTICLE INFO

Keywords: Multi-Agent Reinforcement Learning Intelligent Transportation Systems Traffic Signal Control Simulation Intelligent Control


#### Abstract

The growing complexity of urban mobility and the demand for efficient, sustainable, and adaptive solutions have positioned Intelligent Transportation Systems (ITS) at the forefront of modern infrastructure innovation. At the core of ITS lies the challenge of autonomous decision-making across dynamic, large scale, and uncertain environments where multiple agents traffic signals, autonomous vehicles, or fleet units must coordinate effectively. Multi Agent Reinforcement Learning (MARL) offers a promising paradigm for addressing these challenges by enabling distributed agents to jointly learn optimal strategies that balance individual objectives with system wide efficiency. This paper presents a comprehensive survey of MARL applications in ITS. We introduce a structured taxonomy that categorizes MARL approaches according to coordination models and learning algorithms, spanning value based, policy based, actor critic, and communication enhanced frameworks. Applications are reviewed across key ITS domains, including traffic signal control, connected and autonomous vehicle coordination, logistics optimization, and mobility on demand systems. Furthermore, we highlight widely used simulation platforms such as SUMO, CARLA, and CityFlow that support MARL experimentation, along with emerging benchmarks. The survey also identifies core challenges, including scalability, non stationarity, credit assignment, communication constraints, and the sim to real transfer gap, which continue to hinder real world deployment.


## 1. INTRODUCTION

The global evolution of urban mobility is marked by growing transportation demands, increasing urban congestion, and the pressing need for sustainable and efficient mobility solutions [53, 100]. To meet these challenges, Intelligent Transportation Systems (ITS) have emerged as a cornerstone of modern infrastructure, aiming to integrate advanced sensing, control, and communication technologies to enhance traffic efficiency, safety, and environmental performance [30].

At the heart of ITS lies a critical need for autonomous decision-making in complex, dynamic, and often uncertain environments [7]. Traditional rule-based and optimizationbased methods often fall short when faced with large-scale, stochastic, and multi-agent traffic scenarios [7]. In this context, Reinforcement Learning (RL) has gained traction as a powerful data-driven control paradigm capable of learning optimal or near-optimal policies through interaction with the environment [80]. However, real-world transportation systems are rarely single-agent systems [122]. Instead, they involve numerous distributed and interacting agents such as traffic lights, autonomous vehicles, or fleet units making Multi-Agent Reinforcement Learning (MARL) particularly relevant [66].

While standard reinforcement learning (RL) has shown success in isolated tasks, multi-agent reinforcement learning (MARL) uniquely enables agents to learn both individual policies and coordination strategies, facilitating cooperative

[^0]traffic signal optimization across large networks, vehicleto-vehicle (V2V) and vehicle-to-infrastructure (V2I) coordination in connected autonomous driving, and scalable solutions for complex logistics, ride-sharing, and mobilityon-demand systems. However, despite its growing adoption, the MARL landscape in transportation remains fragmented, characterized by diverse algorithmic designs, inconsistent evaluation standards, and varied assumptions regarding agent interactions and reward structures. A consolidated understanding is urgently needed to clarify which methods are effective, under what conditions, and for what types of transportation problems.

### 1.1. Scope and Contributions

This paper provides a comprehensive survey of MultiAgent Reinforcement Learning (MARL) approaches applied to Intelligent Transportation Systems (ITS), targeting both the transportation and artificial intelligence communities engaged in multi-agent challenges. A structured taxonomy is introduced to classify MARL architectures based on coordination models and learning algorithms. The survey offers a detailed analysis of MARL applications across various ITS domains, including traffic signal control and autonomous driving. In addition, commonly used simulation platforms and open-source benchmarks for MARL evaluation in ITS are reviewed. Key challenges such as scalability, safety, non-stationarity, and the sim-to-real transfer problem are identified as major barriers to practical deployment. The paper concludes by outlining future research directions, emphasizing opportunities in federate

![](https://cdn.mathpix.com/cropped/33347a72-e778-4c62-b2e4-d8aca2473108-02.jpg?height=599&width=504&top_left_y=194&top_left_x=336)
Figure 1: Illustration of the reinforcement learning loop: the agent interacts with the environment by taking actions $a_{t}$, and in return receives the next state $s_{t+1}$ and reward $r_{t}$, forming a continuous feedback cycle for learning optimal behavior.

### 1.2 Organization of the Paper

The remainder of the paper is organized as follows: Section 2 introduces the fundamentals of reinforcement learning and its extension to multi-agent systems. Section 3 classifies MARL architectures and learning paradigms relevant to ITS. Section 4 reviews real-world applications of MARL across various ITS domains. Section 5 presents core challenges and limitations of MARL in transportation. Section 6 outlines future research directions, followed by conclusions in Section 7.

## 2. REINFORCEMENT LEARNING

### 2.1. Single Agent Reinforcement Learning (RL)

Reinforcement Learning (RL) is a framework in which an agent learns to make decisions by interacting with an environment [101, 74, 1]. In the case of single agent reinforcement learning, there exists only one agent that perceives the environment's state, takes actions, and learns from the feedback it receives [84, 3]. This setup forms the foundational structure of many RL algorithms and is depicted in Figure 1.

The agent-environment interaction is typically modeled as a Markov Decision Process (MDP), defined by a tuple $(\boldsymbol{S}, \boldsymbol{A}, \boldsymbol{P}, \boldsymbol{R}, \boldsymbol{\gamma})$ where [11, 87, 96]:

- $S$ is the set of possible states,
- $A$ is the set of possible actions,
- $P\left(s^{\prime} \mid s, a\right)$ defines the transition probabilities,
- $R(s, a)$ is the reward function,
- $\gamma \in[0,1)$ is the discount factor.

The agent is a computational unit responsible for selecting actions based on its current policy $\pi(a \mid s)$ [44]. At each time step $t$, the agent receives a state $s_{t}$ from the environment

![](https://cdn.mathpix.com/cropped/33347a72-e778-4c62-b2e4-d8aca2473108-02.jpg?height=635&width=685&top_left_y=198&top_left_x=1133)
Figure 2: Hierarchy of Reinforcement Learning Methods: Categorizing Approaches into Model-Free and Model-Based

and selects an action $a_{t}$ [18]. This action is executed in the environment, which responds by providing a scalar reward $r_{t}$ and the next state $s_{t+1}$ [97].

The cycle continues as the agent updates its policy or value estimates using this feedback [60]. The aim is to maximize the cumulative reward over time, often formalized as the return [59]:

$$
G_{t}=\sum_{k=0}^{\infty} \gamma^{k} R_{t+k+1}
$$

The environment in Figure 1 is represented with various real-world elements such as traffic signals, parking, and sensors illustrating that reinforcement learning can be applied to complex domains like autonomous driving, smart traffic control, or robotic systems.

Single agent reinforcement learning assumes that the environment is stationary and non-adversarial. The learning process involves trial and error, where the agent explores different strategies and improves its behavior based on observed outcomes [1]. Over time, the agent converges to an optimal or near-optimal policy that maximizes its expected return [136]. This simple yet powerful interaction loop serves as the basis for more advanced scenarios in multi-agent systems, partially observable environments, and continuous control tasks.

Reinforcement Learning (RL) algorithms are commonly classified into three main categories based on their learning strategies: value-based, policy-based, and actor-critic methods, as illustrated in Figure 2. This categorization highlights the different ways in which each approach models the agent's decision-making process during interaction with the environment. The following sections provide an overview of these learning strategies.

### 2.1.1. Value-Based Methods

Value-based reinforcement learning (RL) methods aim to learn a policy that maximizes the expected cumulative reward by estimating the value of states or state-action pairs [75]. In such methods, the agent interacts with the environment and updates its internal estimates of the desirability of being in particular states or performing specific actions [16, 14]. These methods do not require an explicit model of the environment and are widely used due to their simplicity and general applicability [36].

The central idea in value-based approaches is the notion of a value function, which quantifies the expected return from a state or from taking an action in a state under a specific policy [68]. The state-value function under a policy $\pi$, denoted as $V^{\pi}(s)$, represents the expected total discounted reward when starting in state $s$ and following the policy $\pi$ thereafter [78]. It is formally defined as:

$$
V^{\pi}(s)=\mathbb{E}_{\pi}\left[\sum_{k=0}^{\infty} \gamma^{k} R_{t+k} \mid S_{t}=s\right]
$$

where $\gamma \in[0,1)$ is the discount factor, which determines the present value of future rewards, and $R_{t+k}$ is the reward received $k$ steps into the future [86].

Similarly, the action-value function $Q^{\pi}(s, a)$ gives the expected return when the agent starts from state $s$, takes action $a$, and then follows the policy $\pi$ :

$$
Q^{\pi}(s, a)=\mathbb{E}_{\pi}\left[\sum_{k=0}^{\infty} \gamma^{k} R_{t+k} \mid S_{t}=s, A_{t}=a\right]
$$

The goal in reinforcement learning is to find an optimal policy $\pi^{*}$ that yields the highest expected return from each state [9]. The corresponding optimal state-value function is defined as:

$$
V^{*}(s)=\max _{\pi} V^{\pi}(s)
$$

and the optimal action-value function as:

$$
Q^{*}(s, a)=\max _{\pi} Q^{\pi}(s, a)
$$

From the optimal action-value function, an optimal policy can be derived by selecting the action that maximizes the expected return:

$$
\pi^{*}(s)=\arg \max _{a} Q^{*}(s, a)
$$

To compute these value functions, recursive relationships known as Bellman equations are employed [9]. The Bellman expectation equation for the state-value function under policy $\pi$ is given by:

$$
V^{\pi}(s)=\sum_{a} \pi(a \mid s) \sum_{s^{\prime}, r} P\left(s^{\prime}, r \mid s, a\right)\left[r+\gamma V^{\pi}\left(s^{\prime}\right)\right]
$$

where $P\left(s^{\prime}, r \mid s, a\right)$ is the probability of transitioning to state $s^{\prime}$ and receiving reward $r$ after taking action $a$ in state $s$ [71].

Similarly, the Bellman expectation equation for the action-value function is:

$$
Q^{\pi}(s, a)=\sum_{s^{\prime}, r} P\left(s^{\prime}, r \mid s, a\right)\left[r+\gamma \sum_{a^{\prime}} \pi\left(a^{\prime} \mid s^{\prime}\right) Q^{\pi}\left(s^{\prime}, a^{\prime}\right)\right]
$$

When seeking the optimal value functions, the Bellman optimality equations replace the expectations over the policy with maximizations [54]. The optimal state-value function satisfies:

$$
V^{*}(s)=\max _{a} \sum_{s^{\prime}, r} P\left(s^{\prime}, r \mid s, a\right)\left[r+\gamma V^{*}\left(s^{\prime}\right)\right]
$$

and the optimal action-value function is defined recursively as:

$$
Q^{*}(s, a)=\sum_{s^{\prime}, r} P\left(s^{\prime}, r \mid s, a\right)\left[r+\gamma \max _{a^{\prime}} Q^{*}\left(s^{\prime}, a^{\prime}\right)\right]
$$

In practice, these value functions are typically estimated through interaction with the environment. One popular approach is temporal-difference (TD) learning, which updates value estimates using bootstrapping [88]. For instance, the TD(0) update rule for the state-value function is:

$$
V\left(s_{t}\right) \leftarrow V\left(s_{t}\right)+\alpha\left[R_{t+1}+\gamma V\left(s_{t+1}\right)-V\left(s_{t}\right)\right]
$$

where $\alpha$ is the learning rate.
For estimating the action-value function, two widely used algorithms are Q-learning and SARSA. Q-learning is an off-policy method that learns the optimal value function regardless of the agent's current policy. Its update rule is:

$$
Q\left(s_{t}, a_{t}\right) \leftarrow Q\left(s_{t}, a_{t}\right)+\alpha\left[R_{t+1}+\gamma \max _{a^{\prime}} Q\left(s_{t+1}, a^{\prime}\right)-Q\left(s_{t}, a_{t}\right)\right]
$$

SARSA (State-Action-Reward-State-Action), on the other hand, is an on-policy method that updates the value function based on the agent's actual behavior:

$$
Q\left(s_{t}, a_{t}\right) \leftarrow Q\left(s_{t}, a_{t}\right)+\alpha\left[R_{t+1}+\gamma Q\left(s_{t+1}, a_{t+1}\right)-Q\left(s_{t}, a_{t}\right)\right]
$$

These value-based reinforcement learning methods are foundational in the field and serve as the basis for more advanced techniques, including deep reinforcement learning. By learning to accurately estimate value functions, agents can make increasingly effective decisions in complex, uncertain environments.

### 2.1.2. Policy-Based Methods

Policy-based reinforcement learning methods take a different approach from value-based methods by directly parameterizing and optimizing the policy itself, rather than deriving it indirectly from value functions [133]. These methods are particularly well-suited to environments with large or continuous action spaces, where maintaining and maximizing action-value functions becomes computationally expensive or unstable [82].

In policy-based methods, the agent's behavior is described by a policy $\pi(a \mid s ; \theta)$, which defines the probability of selecting action $a$ in state $s$, given a set of parameters $\theta$ [121]. The objective is to find the optimal policy parameters $\theta^{*}$ that maximize the expected return from each state [70].

The performance of a policy is typically quantified using the objective function $J(\theta)$, which measures the expected cumulative reward when following the policy $\pi_{\theta}$ [121]:

$$
J(\theta)=\mathbb{E}_{\pi_{\theta}}\left[\sum_{t=0}^{\infty} \gamma^{t} R_{t}\right]
$$

To optimize this objective, gradient ascent is applied. The core idea is to update the parameters $\theta$ in the direction of the gradient of $J(\theta)$ with respect to $\theta$ [42]. The update rule is:

$$
\theta \leftarrow \theta+\alpha \nabla_{\theta} J(\theta)
$$

The fundamental result enabling this update is the policy gradient theorem, which provides a way to compute the gradient of the expected return without needing to differentiate through the state transition probabilities [41]. The policy gradient is given by:

$$
\nabla_{\theta} J(\theta)=\mathbb{E}_{\pi_{\theta}}\left[\nabla_{\theta} \log \pi_{\theta}(a \mid s) \cdot Q^{\pi_{\theta}}(s, a)\right]
$$

In practice, since the true action-value function $Q^{\pi_{\theta}}(s, a)$ is usually unknown, various estimators are used [117]. One common approach is to use the return $G_{t}$ observed from a trajectory:

$$
\nabla_{\theta} J(\theta) \approx \mathbb{E}_{\pi_{\theta}}\left[\nabla_{\theta} \log \pi_{\theta}\left(a_{t} \mid s_{t}\right) \cdot G_{t}\right]
$$

This forms the basis of the REINFORCE algorithm, a Monte Carlo policy gradient method. While simple and unbiased, REINFORCE suffers from high variance [140]. To reduce this variance, a baseline function $b\left(s_{t}\right)$ often chosen as the state-value function $V^{\pi}\left(s_{t}\right)$ can be subtracted without introducing bias:

$$
\nabla_{\theta} J(\theta) \approx \mathbb{E}_{\pi_{\theta}}\left[\nabla_{\theta} \log \pi_{\theta}\left(a_{t} \mid s_{t}\right) \cdot\left(G_{t}-b\left(s_{t}\right)\right)\right]
$$

Using the state-value function as a baseline leads to the advantage function:

$$
A^{\pi}(s, a)=Q^{\pi}(s, a)-V^{\pi}(s)
$$

In this case, the policy gradient becomes:

$$
\nabla_{\theta} J(\theta)=\mathbb{E}_{\pi_{\theta}}\left[\nabla_{\theta} \log \pi_{\theta}(a \mid s) \cdot A^{\pi}(s, a)\right]
$$

Policy-based methods naturally support stochastic policies, which are essential in partially observable or multiagent environments [58]. Another important property of policy-based methods is their ability to represent deterministic or continuous action distributions, which is difficult for value-based approaches [146]. This makes policy gradient methods suitable for high-dimensional control tasks such as robotics and continuous control benchmarks [69,149].

Despite their advantages, policy-based methods can suffer from problems such as slow convergence and sensitivity to hyperparameters [47]. As a result, much research has been devoted to improving their stability and efficiency, including algorithms such as Trust Region Policy Optimization (TRPO), Proximal Policy Optimization (PPO), and Soft Actor-Critic (SAC) [58].

### 2.1.3. Actor Critic Methods

Actor-critic methods combine the key principles of value-based and policy-based reinforcement learning approaches [106]. In these methods visualized in Figure 3, the agent maintains two separate models: an actor, which is responsible for selecting actions according to a policy, and a critic, which evaluates the chosen actions by estimating value functions [141]. This architecture enables the agent to improve its decision-making process through a blend of policy optimization and value estimation [23].

The actor corresponds to the policy function $\pi_{\theta}(a \mid s)$, parameterized by $\theta$, and determines the agent's behavior by specifying the probability distribution over actions given the current state [27]. The critic, on the other hand, estimates either the state-value function $V^{\pi}(s)$ or the action-value function $Q^{\pi}(s, a)$, using a separate set of parameters, often denoted by $\phi$ [27].

The core idea of actor-critic methods is to use the critic to provide a low-variance estimate of the policy gradient, which guides the actor's updates [139]. Instead of relying on high-variance returns from entire trajectories, the actor adjusts its policy parameters in the direction of the estimated advantage:

$$
\nabla_{\theta} J(\theta) \approx \mathbb{E}_{\pi_{\theta}}\left[\nabla_{\theta} \log \pi_{\theta}\left(a_{t} \mid s_{t}\right) \cdot A^{\pi}\left(s_{t}, a_{t}\right)\right]
$$

![](https://cdn.mathpix.com/cropped/33347a72-e778-4c62-b2e4-d8aca2473108-05.jpg?height=663&width=691&top_left_y=189&top_left_x=245)
Figure 3: Illustration of the Actor-Critic Reinforcement Learning Framework

Here, $A^{\pi}(s, a)$ is the advantage function, defined as:

$$
A^{\pi}(s, a)=Q^{\pi}(s, a)-V^{\pi}(s)
$$

The advantage quantifies how much better (or worse) an action is compared to the average action in that state under the current policy [22]. A positive advantage indicates that the action yields a higher return than expected, encouraging the actor to increase the probability of selecting it.

In practice, $A^{\pi}(s, a)$ is often approximated using bootstrapped estimates. A common estimator is the one-step temporal difference advantage [112]:

$$
\hat{A}_{t}=R_{t+1}+\gamma V\left(s_{t+1}\right)-V\left(s_{t}\right)
$$

This can be extended to multi-step or generalized advantage estimation (GAE) for improved stability and reduced variance. The critic itself is updated using standard temporal-difference learning rules. When estimating the state-value function, the critic's update is typically [112, 86, 85, 111]:

$$
V\left(s_{t}\right) \leftarrow V\left(s_{t}\right)+\alpha\left[R_{t+1}+\gamma V\left(s_{t+1}\right)-V\left(s_{t}\right)\right]
$$

When the action-value function is used instead, the update resembles that of Q-learning or SARSA, depending on whether the method is off-policy or on-policy.

Actor-critic methods can be further categorized based on how the policy is represented and updated [22]. In discrete action spaces, the policy is usually stochastic, and the actor samples from $\pi_{\theta}(a \mid s)$. In continuous action spaces, deterministic policies are often used, and the deterministic policy gradient theorem provides the corresponding update [142]:

$$
\nabla_{\theta} J(\theta)=\mathbb{E}_{s \sim \mathcal{D}}\left[\left.\nabla_{\theta} \pi_{\theta}(s) \cdot \nabla_{a} Q^{\pi}(s, a)\right|_{a=\pi_{\theta}(s)}\right]
$$

Several popular reinforcement learning algorithms are based on the actor-critic framework. These include Advantage Actor-Critic (A2C), Asynchronous Advantage ActorCritic (A3C), Deep Deterministic Policy Gradient (DDPG), Twin Delayed Deep Deterministic Policy Gradient (TD3), Soft Actor-Critic (SAC), and Proximal Policy Optimization (PPO) [142, 137]. Each of these algorithms introduces modifications to improve training stability, sample efficiency, or exploration.

Overall, actor-critic methods offer a powerful and flexible class of algorithms capable of handling high-dimensional and continuous control problems. By combining the strengths of policy gradients and value estimation, they enable effective learning in environments where purely value-based or policy-based methods may struggle.

### 2.2. Multi-Agent Reinforcement Learning (MARL)

Multi-Agent Reinforcement Learning (MARL) extends traditional reinforcement learning to environments involving multiple decision-making agents [4, 40]. Each agent interacts with a shared environment, learning to optimize its behavior based on received rewards and observed states . Unlike single-agent scenarios, MARL introduces additional complexity due to the presence of other learning agents, leading to non-stationary dynamics and coordination challenges [63].

## 3. MARL ARCHITECTURES AND TAXONOMIES

Multi-Agent Reinforcement Learning (MARL) involves multiple agents learning simultaneously within an environment, interacting with each other and the environment to achieve individual or shared objectives [124]. A fundamental challenge in MARL is coordination how agents align their policies or behaviors, especially under partial observability, non-stationarity, and sparse rewards [49].

To handle these challenges, MARL research has introduced a variety of architectures and design taxonomies. One of the most crucial dimensions in this classification is the coordination model, which determines how agents share information, learn policies, and make decisions [49]. This section delves into three prominent coordination models which are shown in Figure 4:

### 3.1. Coordination Models

In Multi-Agent Reinforcement Learning (MARL), coordination models determine how agents are trained and how they act during execution. A widely accepted way to categorize these models is based on the nature of training (centralized or decentralized) and execution (centralized or decentralized) [58]. This framework gives rise to three principal coordination models: centralized training with centralized execution (CTCE), centralized training with decentralized execution (CTDE), and decentralized training with decentralized execution (DTDE) [13].

![](https://cdn.mathpix.com/cropped/33347a72-e778-4c62-b2e4-d8aca2473108-06.jpg?height=728&width=1645&top_left_y=224&top_left_x=213)
Figure 4: Multi-agent reinforcement learning architectures: (a) Decentralized Training and Decentralized Execution (DTDE) agents learn independently with local observations and rewards; (b) Centralized Training with Centralized Execution (CTCE) agents are trained and executed using shared global information; (c) Centralized Training with Decentralized Execution (CTDE) agents are trained with global information but execute using only local observations.

### 3.1.1. Centralized Training with Centralized Execution (CTCE)

In centralized training with centralized execution (CTCE), both the learning and deployment phases rely on a centralized controller that possesses access to the complete global state, actions, and rewards of all agents [81]. The agents are treated as components of a single joint system, with policies often optimized together [28]. At execution time, this central authority continues to dictate the actions of all agents using the combined environmental information [8]. CTCE enables optimal coordination and strategic joint behaviors, often achieving superior performance in fully observable and stable environments [105]. However, it is impractical in many real-world settings due to its high demands on communication, synchronization, and computational overhead [50]. Its reliance on continuous centralized control also renders it vulnerable to single points of failure, and it is largely restricted to simulation environments or highly controlled applications where latency and scalability are not critical concerns [127].

### 3.1.2. Centralized Training with Decentralized Execution (CTDE)

Centralized training with decentralized execution (CTDE) is the most dominant coordination model in contemporary MARL research and applications [127]. In this framework, agents are trained in a centralized manner where they may share access to the global state, other agents' actions, or centralized critics that help stabilize learning and improve credit assignment [50]. However, once trained, the agents operate independently based solely on their local observations during execution [81]. This model achieves a balance between the advantages of centralized learning such as improved coordination, faster convergence, and better sample efficiency and the flexibility and scalability of decentralized action. CTDE is particularly useful in environments with partial observability and dynamic multi-agent interactions, such as in swarm robotics, autonomous vehicles, or multi-drone systems [81]. Despite its advantages, CTDE still depends on centralized infrastructure during training, which might be infeasible in fully distributed settings or environments where privacy and limited observability are critical [28].

### 3.1.3. Decentralized Training with Decentralized Execution (DTDE)

Decentralized training with decentralized execution (DTDE) represents the most decentralized coordination approach in MARL [105]. Here, each agent learns and acts independently using only its own local observations and rewards. There is no shared training infrastructure or global state, and each agent treats others as part of an evolving environment [28]. This model is simple, scalable, and naturally suited to highly distributed or communication-constrained systems, such as sensor networks or large-scale mobile ad hoc networks [105]. However, it suffers significantly from the non-stationarity of the environment since each agent's policy is changing in parallel with others [28]. This leads to unstable learning dynamics and often results in suboptimal policies, especially in cooperative tasks that require coordination. Moreover, the lack of shared information and explicit coordination mechanisms means that DTDE agents may converge to selfish or conflicting behaviors unless strong environmental incentives guide them toward cooperation[105].

![](https://cdn.mathpix.com/cropped/33347a72-e778-4c62-b2e4-d8aca2473108-07.jpg?height=291&width=691&top_left_y=192&top_left_x=243)
Figure 5: Illustration of the Value Decomposition Network (VDN) framework for multi-agent reinforcement learning. Each agent receives its own local observation $\left(o_{t}^{1}, o_{t}^{2}\right)$ and uses an individual Q-network (Q-Net) to estimate its action-value function. Based on these estimates, actions $\left(a_{t}^{1}, a_{t}^{2}\right)$ are selected. The corresponding Q-values are then aggregated (summed) to compute the joint action-value function $q_{t}$, which is used for centralized training.

### 3.2. MARL Algorithms

The complexity of multi-agent environments marked by non-stationarity, partial observability, and inter-agent dependencies has driven the development of specialized algorithms that go beyond simple independent learning. These algorithms enhance stability, improve coordination, and allow for scalable learning across multiple agents. This section introduces several landmark algorithms in MARL used in intelligent transportation systems

### 3.2.1. Value Decomposition Network (VDN)

Decomposes the joint action-value function into an additive sum of individual agent utilities [123]. Suitable for cooperative settings under the CTDE paradigm [123].

Figure 5 illustrates the core architecture of the Value Decomposition Network (VDN), a foundational algorithm in cooperative Multi-Agent Reinforcement Learning (MARL) [33]. VDN is designed for environments where multiple agents work together to maximize a shared reward [123]. It leverages the concept of centralized training with decentralized execution (CTDE) by decomposing the global actionvalue function into individual agent components [104].

At each time step $t$, every agent $i \in\{1,2, \ldots, N\}$ receives a local observation $o_{t}^{i}$ from the environment [37]. These observations are processed independently by each agent's Q-network, producing an estimated action-value function $Q^{i}\left(o_{t}^{i}, a_{t}^{i}\right)$ for each possible action $a_{t}^{i}$ [123]:

$$
Q_{t}^{i}=Q^{i}\left(o_{t}^{i}, a_{t}^{i}\right)
$$

Each agent selects its action $a_{t}^{i}$ using an action selection strategy such as $\epsilon$-greedy, based on its Q-values. These actions are executed simultaneously in the environment, resulting in a joint action vector [37]:

$$
\vec{a}_{t}=\left(a_{t}^{1}, a_{t}^{2}, \ldots, a_{t}^{N}\right)
$$

The environment then transitions to the next state and provides a shared reward $r_{t}$ to all agents [37].

![](https://cdn.mathpix.com/cropped/33347a72-e778-4c62-b2e4-d8aca2473108-07.jpg?height=476&width=678&top_left_y=192&top_left_x=1137)
Figure 6: Illustration of the QMIX framework for value-based multi-agent reinforcement learning. Each agent receives a partial observation and uses a recurrent neural network (RNN) to estimate its individual action-value function. The selected Q-values are aggregated through a mixing network, which is conditioned on the global state and outputs a joint action-value function $Q_{\text {total }}$

The core innovation of VDN lies in how it estimates the joint action-value function $Q_{\text {tot }}$ for the entire agent team. Instead of modeling the full joint Q-function directly which is computationally infeasible due to its exponential complexity VDN approximates it as a sum of individual Qvalues [123]:

$$
Q_{\mathrm{tot}}\left(\vec{o}_{t}, \vec{a}_{t}\right)=\sum_{i=1}^{N} Q^{i}\left(o_{t}^{i}, a_{t}^{i}\right)
$$

This decomposition assumes independent contributions from each agent and allows the overall Q-learning update to be driven by the collective behavior [33]:

$$
\theta \leftarrow \theta-\alpha \nabla_{\theta}\left(\sum_{i=1}^{N} Q^{i}\left(o_{t}^{i}, a_{t}^{i}\right)-y_{t}\right)^{2}
$$

where the target value is defined as[33]:

$$
y_{t}=r_{t}+\gamma \max _{\vec{a}^{\prime}} Q_{\mathrm{tot}}\left(\vec{o}_{t+1}, \vec{a}^{\prime}\right)
$$

and $\gamma$ is the discount factor.
During execution, agents rely only on their local Qnetworks and observations, ensuring decentralized policies while benefiting from centralized training using the global reward signal [33].

### 3.2.2. QMIX

Extends VDN by allowing a monotonic mixing of individual Q-values using a mixing network. Enables more flexible coordination in cooperative tasks [145].

Figure 6 illustrates the architecture of QMIX, a valuebased cooperative Multi-Agent Reinforcement Learning
(MARL) algorithm designed to overcome the limitations of linear factorisation in VDN [144]. While VDN assumes the total team Q-value is the sum of individual agent Q-values, QMIX uses a more expressive nonlinear mixing network that allows for flexible but still consistent value decomposition [145].

Each agent $i \in\{1,2, \ldots, N\}$ receives a partial observation and encodes it using an agent-specific recurrent neural network (RNN). These RNNs output individual Q-values $Q^{i}\left(o_{t}^{i}, a_{t}^{i}\right)$ for local action-observation histories [99]:

$$
Q_{t}^{i}=Q^{i}\left(o_{1: t}^{i}, a_{t}^{i}\right)
$$

The Q-values are combined via a centralized mixing network, which takes as input both [116]:

- the individual agent Q-values $Q_{t}^{1}, Q_{t}^{2}, \ldots, Q_{t}^{N}$, and
- the global state $s_{t}$ available during training.

This mixing network computes the joint action-value function $Q_{\text {tot }}$ [46]:

$$
Q_{\mathrm{tot}}\left(s_{t}, \vec{a}_{t}\right)=\operatorname{MixingNet}\left(Q_{t}^{1}, Q_{t}^{2}, \ldots, Q_{t}^{N} ; s_{t}\right)
$$

The key constraint in QMIX is monotonicity [56]:

$$
\frac{\partial Q_{\mathrm{tot}}}{\partial Q^{i}} \geq 0, \quad \forall i
$$

This ensures that selecting actions to maximize each $Q^{i}$ also maximizes $Q_{\text {tot }}$, preserving decentralized execution while enabling a richer representational capacity during centralized training [56].

The global reward is used to update the joint Q-function, and through backpropagation, each agent's RNN is updated accordingly [116].

- Execution: Fully decentralized each agent acts based only on its own observation.
- Training: Centralized full global state and joint Qvalue are used.

This makes QMIX suitable for partially observable, cooperative tasks such as traffic signal control, robotic team coordination, and multi-drone exploration [116].

### 3.2.3. Multi-Agent Deep Deterministic Policy Gradient (MADDPG)

Uses decentralized actors with centralized critics, enabling agents to handle mixed cooperative-competitive settings using continuous actions [62].

Figure 7 illustrates the architecture of MADDPG (MultiAgent Deep Deterministic Policy Gradient), a prominent algorithm for learning policies in both cooperative and competitive multi-agent environments [143]. MADDPG extends

![](https://cdn.mathpix.com/cropped/33347a72-e778-4c62-b2e4-d8aca2473108-08.jpg?height=392&width=685&top_left_y=189&top_left_x=1137)
Figure 7: Illustration of the MADDPG (Multi-Agent Deep Deterministic Policy Gradient) architecture. Each agent $i$ has its own actor and critic networks. The actor receives the agent's local observation $o_{i}$ and outputs an action $a_{i}$, while the critic is trained with access to the joint observations and actions of all agents.

the Deep Deterministic Policy Gradient (DDPG) framework into the multi-agent setting by adopting a centralized training with decentralized execution (CTDE) paradigm [143].

Each agent $i \in\{1,2, \ldots, N\}$ is modeled as an actor-critic pair. The actor network $\pi^{i}\left(o_{t}^{i}\right)$ outputs a deterministic action $a_{t}^{i}$ given the agent's partial observation $o_{t}^{i}$ [132]. During training, each agent's critic network $Q^{i}$ takes as input the joint observations and actions of all agents [132]:

$$
Q^{i}\left(o_{t}^{1}, \ldots, o_{t}^{N}, a_{t}^{1}, \ldots, a_{t}^{N}\right)
$$

This centralized critic allows each agent to account for the influence of other agents' actions during policy updates, which is critical in non-stationary multi-agent environments [138].

The actor is updated by maximizing the critic's Q-value [38]:

$$
\nabla_{\theta^{i}} J\left(\theta^{i}\right)=\mathbb{E}_{\mathbf{o}, \mathbf{a}}\left[\nabla_{\theta^{i}} \pi^{i}\left(o_{t}^{i}\right) \nabla_{a^{i}} Q^{i}\left(o_{t}^{1}, \ldots, o_{t}^{N}, a_{t}^{1}, \ldots, a_{t}^{N}\right)\right]
$$

The critic is updated by minimizing the temporal-difference (TD) error [138]:

$$
\begin{aligned}
& L\left(\theta^{i}\right)=\mathbb{E}_{\mathbf{o}, \mathbf{a}, r, \mathbf{o}^{\prime}}\left[\left(Q^{i}\left(\mathbf{o}_{t}, \mathbf{a}_{t}\right)-y_{t}\right)^{2}\right] \\
& y_{t}=r_{t}^{i}+\gamma Q^{i^{\prime}}\left(\mathbf{o}_{t+1}, \mathbf{a}_{t+1}^{\prime}\right)
\end{aligned}
$$

where $Q^{i^{\prime}}$ and $\pi^{i^{\prime}}$ are the target networks for stability [138].

Execution Phase: After training, each agent uses only its local actor $\pi^{i}\left(o_{t}^{i}\right)$ to choose actions without requiring access to other agents' observations or actions enabling fully decentralized execution [138].

MADDPG has been effectively applied to:

- Cooperative communication tasks
- Competitive games and navigation
- Autonomous vehicle interactions and adversarial driving

![](https://cdn.mathpix.com/cropped/33347a72-e778-4c62-b2e4-d8aca2473108-09.jpg?height=405&width=680&top_left_y=189&top_left_x=250)
Figure 8: Illustration of the MAPPO (Multi-Agent Proximal Policy Optimization) architecture. Each agent receives a local observation $\left(o_{t}^{1}, \ldots, o_{t}^{n}\right)$ and uses its own actor to produce an action $\left(a_{t}^{1}, \ldots, a_{t}^{n}\right)$. A centralized critic receives the global state $s_{t}$ and reward $r_{t}$ to compute the policy loss $L\left(\theta_{i}\right)$ for updating each actor $i$.

### 3.2.4. Multi-Agent Proximal Policy Optimization (MAPPO)

An extension of PPO to multi-agent domains with centralized critics and stable, scalable performance [24].

Figure 8 depicts the architecture of MAPPO (MultiAgent Proximal Policy Optimization), an actor-critic MARL algorithm adapted from PPO [17]. It leverages centralized training with decentralized execution (CTDE), enabling scalable and stable learning in cooperative multi-agent environments.

Each agent $i \in\{1,2, \ldots, n\}$ receives a local observation $o_{t}^{i}$ from the environment and outputs an action $a_{t}^{i}$ via its decentralized actor policy $\pi_{\theta_{i}}\left(a_{t}^{i} \mid o_{t}^{i}\right)$ [17].

The centralized critic uses the global state $s_{t}$ and all agents' actions to evaluate the joint policy and compute the shared or individual value function $V\left(s_{t}\right)$ or $Q\left(s_{t}, \vec{a}_{t}\right)$ [17]. The critic is used to compute the surrogate objective and advantage estimates required for PPO updates [24].

Each actor is updated using the PPO clipped surrogate objective [24]:

$$
L\left(\theta_{i}\right)=\mathbb{E}_{t}\left[\min \left(r_{t}\left(\theta_{i}\right) \hat{A}_{t}, \operatorname{clip}\left(r_{t}\left(\theta_{i}\right), 1-\epsilon, 1+\epsilon\right) \hat{A}_{t}\right)\right]
$$

where $r_{t}\left(\theta_{i}\right)=\frac{\pi_{\theta_{i}}\left(a_{t}^{i} \mid o_{t}^{i}\right)}{\pi_{\theta_{i}^{\text {old }}}\left(a_{t}^{i} \mid o_{t}^{i}\right)}$ is the probability ratio, and $\hat{A}_{t}$ is the advantage function derived from the critic [24].

Key properties of MAPPO:

- Centralized critic during training enables credit assignment using global information.
- Decentralized actors ensure agents act based only on local observations.
- Clipped updates stabilize policy improvement, inherited from single-agent PPO.

MAPPO has been widely applied in:

- Multi-robot coordination
- Multi-agent games (e.g., StarCraft II micromanagement)
- Urban traffic control and air traffic deconfliction

### 3.2.5. Hysteretic Q-Learning

Hysteretic Q-learning is a value-based reinforcement learning algorithm that introduces asymmetry in learning rates to enhance stability in multi-agent settings [15]. It is particularly effective in cooperative environments where agents face non-stationarity and partial observability due to the presence of other learning agents [15].

Unlike standard Q-learning, which applies a single learning rate for all updates, hysteretic Q-learning uses two distinct learning rates depending on whether the temporaldifference (TD) error is positive or negative [15]. The standard Q-learning update is given by [15]:

$$
Q\left(s_{t}, a_{t}\right) \leftarrow Q\left(s_{t}, a_{t}\right)+\alpha\left(r_{t}+\gamma \max _{a^{\prime}} Q\left(s_{t+1}, a^{\prime}\right)-Q\left(s_{t}, a_{t}\right)\right)
$$

In hysteretic Q-learning, the update is modified as follows [15]:

$$
\begin{array}{ll}
Q\left(s_{t}, a_{t}\right) \leftarrow Q\left(s_{t}, a_{t}\right)+\alpha^{+} \delta_{t} & \text { if } \delta_{t} \geq 0 \\
Q\left(s_{t}, a_{t}\right) \leftarrow Q\left(s_{t}, a_{t}\right)+\alpha^{-} \delta_{t} & \text { if } \delta_{t}<0
\end{array}
$$

where $\delta_{t}$ is the TD-error, and $\alpha^{+}>\alpha^{-}$, ensuring that the agent learns more readily from positive feedback while being cautious about penalizing actions that may appear suboptimal due to the exploratory or noisy behavior of other agents [19].

This hysteresis mechanism helps reduce instability caused by teammates' fluctuating policies, especially in environments with shared team rewards or sparse feedback [19]. It is often used in decentralized training settings, where each agent learns independently using only its local observations and rewards [19].

Applications of hysteretic Q-learning include:

- cooperative robotic exploration
- decentralized traffic signal control
- coordinated navigation tasks

Hysteretic Q-learning serves as a foundational method in multi-agent reinforcement learning and has inspired further developments such as lenient Q-learning, which adds stochastic forgiveness to early mistakes, and Dec-HDRQN, which combines hysteresis with deep recurrent networks [19].

### 3.2.6. Lenient Q-Learning

Lenient Q-learning is an extension of standard Q-learning tailored for cooperative multi-agent environments, particularly under stochastic dynamics and delayed rewards [5]. It introduces the concept of leniency, allowing agents to be forgiving of early mistakes made by themselves or by teammates during exploration [5].

The main idea is to maintain a leniency value for each state-action pair that gradually decays over time [5]. Initially, agents are optimistic about joint actions and ignore low rewards or penalties, enabling them to explore without prematurely discarding potentially beneficial actions due to the noisy influence of other agents [5].

The update rule modifies the Q-learning formula by incorporating a temperature-based leniency factor [5]:

$$
\begin{aligned}
& Q\left(s_{t}, a_{t}\right) \leftarrow \begin{cases}Q\left(s_{t}, a_{t}\right)+\alpha \delta_{t}, & \text { if } \delta_{t}>0 \text { or } p_{l} \\
Q\left(s_{t}, a_{t}\right), & \text { else }\end{cases} \\
& \delta_{t}=r_{t}+\gamma \max _{a^{\prime}} Q\left(s_{t+1}, a^{\prime}\right)-Q\left(s_{t}, a_{t}\right)
\end{aligned}
$$

Each state-action pair $(s, a)$ is associated with a temperature $T(s, a)$ that decreases over time as the pair is visited more frequently [5]. A Boltzmann-like function is used to compute the leniency $L(s, a)$ [5]:

$$
L(s, a)=1-\exp (-\kappa \cdot T(s, a))
$$

where $\kappa$ is a scaling factor. The agent uses $L(s, a)$ to probabilistically ignore negative updates during early exploration [5]. This mechanism encourages optimism and helps the system converge to coordinated joint policies [5].

Key aspects of lenient Q-learning include:

- tolerance of early suboptimal actions, improving learning in stochastic cooperative tasks
- decaying leniency to allow gradual enforcement of accurate value estimates
- decentralized execution, with each agent maintaining and updating its own Q-table and temperature values

Lenient Q-learning has been successfully applied in domains such as cooperative navigation, coordination games, and traffic signal control [5]. It performs particularly well when optimal joint actions require synchronized behavior among agents, and where premature penalization can lead to policy divergence.

### 3.2.7. Parameter Sharing Trust Region Policy Optimization (PS-TRPO)

PS-TRPO (Parameter Sharing Trust Region Policy Optimization) is a policy gradient-based multi-agent reinforcement learning approach that extends Trust Region Policy Optimization (TRPO) to cooperative settings by enforcing parameter sharing among agents [118]. It is particularly useful in environments where agents are homogeneous or perform similar roles [118].

In PS-TRPO, a single policy network is shared among all agents. Each agent receives its own observation $o_{t}^{i}$ and acts independently according to a shared policy $\pi_{\theta}\left(a_{t}^{i} \mid o_{t}^{i}\right)$ [118]. Despite this decentralized execution, training is centralized using the aggregated experience of all agents [135].

The TRPO update is based on maximizing the expected advantage while constraining the KL divergence between the old and new policies [135] [135]:

$$
\begin{aligned}
& \max _{\theta} \mathbb{E}_{(o, a) \sim \pi_{\theta_{\text {old }}}}\left[\frac{\pi_{\theta}(a \mid o)}{\pi_{\theta_{\text {old }}}(a \mid o)} \hat{A}^{\pi_{\theta_{\text {old }}}(o, a)}\right] \\
& \text { subject to } \mathbb{E}_{o}\left[D_{\mathrm{KL}}\left(\pi_{\theta_{\text {old }}}(\cdot \mid o) \| \pi_{\theta}(\cdot \mid o)\right)\right] \leq \delta
\end{aligned}
$$

Here, $\hat{A}^{\pi_{\theta}}$ old is the advantage estimate, and $\delta$ is a small trust region threshold that limits policy updates to stay within a reliable improvement region [135].

Key characteristics of PS-TRPO include:

- parameter sharing reduces model complexity and improves sample efficiency
- centralized training benefits from the collective experiences of all agents
- decentralized execution allows each agent to act independently in real time

PS-TRPO has been shown to perform well in tasks such as cooperative navigation, predator-prey games, and formation control, especially where symmetry among agents makes parameter sharing natural [135]. It also serves as a basis for more complex multi-agent policy gradient methods, including MAPPO and HAPPO.

### 3.2.8. CommNet: Communication Network

CommNet (Communication Network) is a neural network architecture proposed for deep multi-agent reinforcement learning, in which agents are trained end-to-end with differentiable inter-agent communication [55]. Unlike traditional decentralized methods, CommNet enables agents to share information via continuous vectors during training and execution, allowing for learned coordination in cooperative tasks [55, 34].

In CommNet, each agent $i$ receives a local observation $o_{t}^{i}$ and processes it through an encoder to produce a hidden state $h_{t}^{i}$ [34]. These hidden states are then averaged to produce a shared communication vector $c_{t}^{i}$ [34]:

$$
c_{t}^{i}=\frac{1}{N-1} \sum_{j \neq i} h_{t}^{j}
$$

Each agent then updates its own hidden state using both its local information and the communication vector [34]:

$$
h_{t+1}^{i}=f\left(h_{t}^{i}, c_{t}^{i}\right)
$$

The updated hidden state is then used to select an action $a_{t}^{i}$ via a policy network [34]. The entire system is differentiable, and the agents are trained jointly using backpropagation and policy gradient methods such as REINFORCE or actor-critic approaches [34].

CommNet is especially effective in settings where:

- agents require tight coordination (e.g., formation flying, cooperative navigation)
- partial observability limits individual performance
- communication can improve joint value estimation

Because the communication mechanism is fully differentiable and learned jointly with the policy, CommNet provides a natural and scalable way to integrate communication into MARL [55]. It is typically trained with centralized learning and executed in a decentralized manner, assuming agents can communicate their internal states in real time.

CommNet laid the foundation for subsequent communicationaware MARL methods, such as IC3Net, DIAL, and RIAL, which further explore gated, discrete, and attention-based communication mechanisms.

### 3.3. MARL Simulation Platforms

Effective evaluation and development of Multi-Agent Reinforcement Learning (MARL) algorithms require simulation platforms that can model complex, dynamic environments with multiple interacting agents. In the context of autonomous vehicle coordination and intelligent transportation systems (ITS), several simulation environments have become prominent for testing MARL algorithms. These platforms support integration with RL libraries, allow for custom scenario creation, and provide real-time traffic dynamics.

1. SUMO ${ }^{1}$ : An open-source, microscopic traffic simulator that supports large-scale transportation networks. It is widely used for tasks such as intersection control, lane merging, and vehicle routing. MARL agents can interface with SUMO via the TraCI API.
2. CARLA ${ }^{2}$ : A high-fidelity 3D simulator for autonomous driving research. It provides detailed vehicle dynamics, sensor models (e.g., LIDAR, cameras), and supports integration with MARL for decisionmaking in urban environments such as intersections and lane changes.
3. CityFlow ${ }^{3}$ : A high-performance traffic simulator tailored for large-scale signal control environments. Itis particularly suited for graph-based MARL research on coordinated intersection management.
4. SMARTS ${ }^{4}$ : A recent platform focused on realistic multi-agent AV interactions. SMARTS offers modular scenario design and supports MARL algorithms like MAPPO and QMIX in complex environments.
5. Highway-env ${ }^{5}$ : A lightweight simulator for highway scenarios, including lane keeping, merging, and platooning. It is widely used for prototyping and benchmarking MARL methods in constrained driving environments.
6. AIMSUN, VISSIM, and Paramics ${ }^{6}$ : Commercialgrade traffic simulators that support high-fidelity, city-scale modeling. These platforms are used for validating MARL-based strategies in more realistic traffic networks and are often applied in industry or urban policy research.
7. PRESCAN ${ }^{7}$ : A high-fidelity simulation platform designed for autonomous driving research, featuring photorealistic sensor modeling, traffic scenarios, and advanced vehicle dynamics. PRESCAN is widely used in industry and academia for testing MARLbased coordination strategies in safety-critical driving tasks such as intersection negotiation, obstacle avoidance, and multi-agent highway maneuvers.
8. MATLAB/Simulink ${ }^{8}$ : A widely used engineering simulation environment offering powerful tools for modeling vehicle dynamics, control systems, and signal processing. It supports integration with Stateflow and Reinforcement Learning Toolbox, enabling the implementation and testing of MARL algorithms for tasks such as adaptive cruise control, platooning, and cooperative lane changing in a highly customizable and modular framework.

These simulation platforms shown in Figure 9 form the backbone of experimental validation in MARL research. Selecting an appropriate environment depends on the specific task (e.g., lane merging vs. platooning), scale (e.g., intersection vs. city-wide), and required fidelity (e.g., sensorlevel vs. abstracted traffic dynamics).

[^1][^2]Table 1
Summary of MARL Algorithms in Intelligent Transportation Systems
| Algorithm | Agent Type | Structure | Features |
| :--- | :--- | :--- | :--- |
| Hysteretic Q-Learning [19] | Value-based | DTDE | Uses different learning rates for increasing and decreasing Q-values. Requires no communication between agents. |
| Lenient Q-Learning [73] | Value-based | DTDE | Adds leniency to Q-updates by storing temperature values in experience replay, useful in stochastic environments. |
| MAPPO [108] | Policy Optimization | CTDE | Extends PPO to multi-agent settings with decentralized actors and a centralized critic. Supports stable learning through clipped surrogate objectives and trust region constraints. |
| MADQN [115] | Value-based | DTDE | Uses importance sampling and low-dimensional encoding to handle multi-agent experience replay efficiently. |
| PS-TRPO [76] | Policy Optimization | CTCE | Shares policy parameters during centralized training and updates them using trust-region constraints with curriculum learning. |
| VDN [119] | Value-based | CTDE | Decomposes the joint Q -function into a sum of individual agent Q-values, enabling decentralized execution. |
| QMIX [46] | Value-based | CTDE | Extends VDN with a monotonic mixing network for better representational power while retaining decentralized execution. |
| CommNet [89] | Policy Optimization | CTDE | Learns communication and action policies jointly. Agents exchange continuous messages to select coordinated actions. |
| MADDPG [126] | Actor-Critic | CTDE | Employs decentralized actors with centralized critics that observe all agent states and actions. Supports both cooperative and mixed settings with continuous action spaces. |


## 4. APPLICATION OF MARL IN INTELLIGENT TRANSPORTATION SYSTEMS

Multi-Agent Reinforcement Learning (MARL) has emerged as a powerful paradigm for solving complex, dynamic problems in intelligent transportation systems (ITS), where multiple decision-makers vehicles, signals, fleets, or aerial agents must coordinate under uncertainty [49]. MARL's ability to handle distributed decision-making, adapt to realtime data, and scale to large environments makes it especially suitable for managing the growing complexity of modern mobility networks [95]. This section explores its key applications across various ITS domains.

### 4.1. Traffic Signal Control

One of the earliest and most studied applications of MARL in ITS is traffic signal control, where intersections are modeled as agents that learn to minimize congestion and delay [57]. In single intersection control, MARL agents learn optimal phase timings based on local traffic states, such as queue lengths or vehicle waiting times [57]. While effective for localized improvements, this approach is limited in its capacity to optimize flows at a network level [134].

To address this, network-wide control approaches model each intersection as a cooperative agent, where coordination is key [57]. Techniques such as Graph-based MARL (e.g., CoLight, PressLight) allow intersections to exchange information and adjust their strategies based on downstream and upstream traffic dynamics [134]. Coordination strategies like hierarchical learning, value decomposition, or messagepassing enable emergent traffic patterns such as green waves and adaptive lane prioritization [134].

These methods support real-time control by adapting to fluctuating traffic conditions. MARL-based systems can reduce average delays, improve throughput, and dynamically respond to incidents or surges, outperforming traditional rule-based or fixed-timing approaches. A summary of recent MARL papers in TSC is given in Table 2

### 4.2. Autonomous Vehicle Coordination

In the context of connected and autonomous vehicles (CAVs), MARL provides a decentralized framework for vehicle coordination [48]. Applications include lane merging on highways, intersection crossing without traffic lights, and

Table 2: Summary of Multi-Agent RL Approaches for Traffic Signal Control (TSC)
| Paper Main Contribution |  | MARL Algorithm | Objective | Outcome | Simulator |
| :--- | :--- | :--- | :--- | :--- | :--- |
| [120] | Introduced a scalable multiagent framework for adaptive traffic signal control using group-based coordination. | Cooperative Group-Based Multi-Agent Q-Learning (CGB-MAQL) | Improve coordination and scalability in large-scale TSC | Better congestion mitigation and energy efficiency | SUMO |
| [29] | Decentralized A2C with spatial discounting and neighbor awareness | Multi-agent A2C (MA2C) | Stabilize learning and improve policy in large scale TSC | Outperformed Independent A2C (IA2C) and independent Q-learning (IQL) in control efficiency | SUMO |
| [93] | Multi-agent Q-learning with simple cost-based coordination | Q-learning | Reduce average vehicle delay at intersections | Outperformed fixed and adaptive baselines | VISSIM (real road networks) |
| [92] | DQN with coordination via max-plus; focus on reward shaping and stability | DQN with coordination | Improve multi-agent policy coordination in TSC | Coordination improved travel time; noted instability in singleagent cases | SUMO |
| [20] | Introduced GAMEPLAN, a game-theoretic auction system prioritizing agents based on observable driving behavior to ensure collision-free planning. | Game-theoretic MARL | Turn-based ordering for unsignalized traffic scenarios | 10-20\% fewer collisions than DRL; 3.5\% better than state-of-the-art auctions | Real-world + synthetic (merging/intersections/roundabouts) |
| [32] | Developed modular and distributed MADRL policies for large-scale traffic networks with congestion reduction. | Distributed MADRL + Transfer RL | Maximize vehicle outflow and reduce congestion | Improved over human traffic; scalable to hundreds of AVs | SUMO + RLlib |
| [21] | Proposed Delay-Aware Markov Games with centralized training, decentralized execution to mitigate delay effects. | Delay-Aware MARL with CTDE | Improve stability and performance under delay in cooperative/competitive settings | Outperformed standard MARL in delayed environments | Multi-Agent Particle Environment |
| [130] | Proposed MA-DRLS for cooperative control at nonsignalized intersections using FCTP scheduling and DRL. | MA-DRLS DRL) | Throughput maximization and wait time reduction | Significantly better throughput and lower wait time than traffic light methods | Custom intersection simulation with V2X |
| [6] | Presented adv.RAIM using end-to-end MADRL with curriculum self-play and LSTM-based control. | adv.RAIM MADRL) | Eliminate collisions, reduce waiting and travel time at intersections | Reduced travel time 59\%, congestion delay 95\%, waiting time 88\% | Custom AIM simulator (3-lane, 1200 veh/h/lane) |


![](https://cdn.mathpix.com/cropped/33347a72-e778-4c62-b2e4-d8aca2473108-14.jpg?height=1729&width=1432&top_left_y=213&top_left_x=319)
Figure 9: Common Simulators (a) SUMO (b) CARLA (c) CITYFLOW (d) SMARTS (e) HIGHWAY ENV (f) VISSIM (g) PRESCAN (h) MATLAB

roundabout negotiation, where each vehicle acts as an agent that must infer the intentions of others and optimize for safety and efficiency [79].

In platooning and convoy control, groups of autonomous vehicles travel closely together to improve aerodynamics and traffic flow [131]. MARL enables these vehicles to jointly learn policies that minimize fuel consumption while maintaining safety and communication constraints [113]. Adaptive gap control and coordinated acceleration/deceleration patterns are examples of emergent behaviors learned through MARL [43].

Multi-agent highway driving simulations, such as those used in CARLA, SUMO, or Flow, help train and validate MARL policies in realistic traffic scenarios [131, 83]. These simulations test cooperative and competitive interactions between human-driven and autonomous vehicles, ensuring safe deployment of MARL in real-world autonomous traffic [113]. A summary of recent MARL papers in autonomous vehicle coordination and control is given in Table 3

Multi-agent reinforcement learning has also been employed in various domains within intelligent transportation systems, including freight and logistics, UAV control and

Table 3: Summary of MARL-Based Publications for Autonomous Vehicle Coordination
| Paper | Main Contribution | MARL Algorithm | Objective | Outcome | Simulator |
| :--- | :--- | :--- | :--- | :--- | :--- |
| [39] | Introduced a method for cooperative planning at roundabouts | Adaptive Monte Carlo Tree Search (AMCTS) | Time-optimal, collision-free trajectory planning | Efficient and safe roundabout traversal | Custom Simulator |
| [129] | Proposes Relative Position Encoding - Multi-Actor Attention Critic (RPEMAAC) for stabilizing mixed platoons with CAVs and HDVs | RPE-MAAC | Mixed platoon stability and safety | Enhanced comfort and reduced disruptions | Custom numerical simulator |
| [90] | Proposes an cooperative adaptive cruise control (CACC) MARL framework using LSTM with learned communication protocol | Policy Gradient with LSTM for MARL-CACC) | String stability and communication robustness | Improved trajectory and convergence | Custom Simulator |
| [2] | Applies TD3 for energy-efficient CACC in heavy-duty BEVs | TD3 | Energy savings with safety and comfort | Up to 19.8\% energy reduction with comfort preserved | HHDDT driving cycle simulation |
| [147] | Presents Multi-agent Advantage ActorCritic (MA2C) for cooperative lanechanging in mixed AV/HDV traffic | MA2C | Safe, comfortable, fuel-efficient lane-changing | Superior to benchmarks in mixed traffic | Custom highway simulation environment |
| [61] | Explores robust and efficient behavioral planning with risk-sensitive RL | Budgeted RL, Tree-based Planning | Balancing safety and efficiency | Continuum of behaviors from conservative to aggressive | Highway-env (open-source environment) |
| [25] | Graph convolutional Q-network for multi-agent CAV cooperative control | Graph Q-Network (GQN) | Efficient lane-changing in highdensity traffic | Improved safety and mobility compared to rule-based and LSTM fusion methods | Custom simulator |
| [26] | Decentralized collision avoidance without communication via value network | Value network | Collision-free multi-agent path planning under partial observability | 26\% improvement over ORCA in navigation efficiency | 2D simulation environment |
| [102] | Safe hierarchical RL via decomposition of Desires and trajectory planning | Policy Gradient | Learning driving policy with guarantees on safety and comfort | Low-variance RL strategy for autonomous driving under uncertainty | Not specified |
| [110] | Lane-free CAV coordination using coordination graphs and max-plus | Max-plus | Coordination without lanes to increase traffic flow and safety | Higher speeds and flow rates with efficient lateral usage | SUMO |
| [107] | Hierarchical control for head-to-head autonomous racing | Hierarchical RL with planning and control layers | Competitive racing behavior with safety | More robust and aggressive racing strategies | F1TENTH simulator |
| [109] | Inverse RL-based multi-agent lane merging behaviors | IRL with deep policies | Imitate human-like merging decisions in CAVs | Learned policies outperform rule-based merging | CARLA |
| [64] | Energy-aware platoon control using DRL | Actor-Critic | Reduce energy loss during traffic oscillations | Smoother velocity profiles and less energy use | Custom simulator |


coordination, and transportation safety, among others. A summary of recent studies in these areas is presented in Table 4.

## 5. CHALLENGES IN MARL FOR ITS

Multi-Agent Reinforcement Learning (MARL) offers substantial promise for improving the performance and adaptability of Intelligent Transportation Systems (ITS). From managing traffic flows and coordinating fleets to optimizing logistics networks and autonomous vehicle behavior, MARL can enable intelligent decision-making across distributed, dynamic environments. However, transitioning these capabilities from theory to real-world application presents a host of complex and interrelated challenges.

A fundamental challenge lies in the issue of scalability. ITS environments often consist of a large number of interacting agents such as vehicles, traffic signals, or delivery drones operating concurrently. As the number of agents increases, the joint state-action space grows exponentially, making centralized control or joint-policy learning computationally infeasible. This combinatorial explosion necessitates the use of decentralized learning architectures or factorized representations to maintain tractability in large-scale scenarios like network-wide traffic signal coordination or city-level mobility management.

Another major hurdle is credit assignment in cooperative MARL settings. When agents collectively contribute to a global objective, such as minimizing congestion or maximizing throughput, it becomes difficult to determine the contribution of each individual agent to the overall outcome. Inaccurate credit assignment can lead to inefficient or misguided learning, particularly in systems with heterogeneous agents that play different roles. Approaches like value function factorization (e.g., QMIX) and counterfactual baselines (e.g., COMA) attempt to tackle this issue by better estimating individual agent contributions.

Many ITS tasks also involve continuous control variables, such as vehicle acceleration, steering angles, or lanechanging maneuvers. Learning effective policies in continuous action spaces is significantly more challenging than in discrete settings. Algorithms like MADDPG and MAPPO have been developed to address this, but they often require careful parameter tuning, are sensitive to stochastic noise, and may suffer from instability especially when scaled to high-dimensional, multi-agent contexts.

Communication between agents is another vital yet difficult aspect of MARL in ITS. Effective coordination frequently relies on the timely exchange of information between agents, such as vehicle-to-vehicle or vehicle-toinfrastructure messages. However, real-world communication is constrained by limited bandwidth, transmission delays, packet loss, and unreliable connectivity. Designing learning-based communication protocols that are robust, efficient, and scalable remains an active area of research, especially for applications like swarm coordination, cooperative merging, and platooning.

Beyond these algorithmic complexities, the learning process itself presents formidable challenges. ITS scenarios typically involve high-dimensional sensor inputs, rapidly changing environments, and multiple competing goals. Developing MARL agents that can learn effectively in such conditions requires substantial computational resources, meticulous reward design, and extensive tuning of learning parameters. Moreover, the policies must not only succeed in training but also generalize across diverse real-world situations, such as varying traffic densities, unexpected detours, or weather-related disruptions.

Lastly, real-world deployment of MARL in transportation systems must address non-technical constraints such as safety assurance, policy explainability, and operational robustness. A significant gap often exists between performance in simulation and deployment in physical systems, known as the "sim-to-real" gap. This arises due to discrepancies in sensing accuracy, environment dynamics, and agent behaviors. Bridging this gap requires methods like domain randomization, real-world fine-tuning, or adaptive online learning to ensure that trained policies remain effective and safe under real-world conditions.

Collectively, these challenges highlight the complexity of deploying MARL in ITS and underscore the need for continued interdisciplinary research that integrates advances in machine learning, systems engineering, and transportation science.

## 6. FUTURE RESEARCH DIRECTIONS

As Multi-Agent Reinforcement Learning (MARL) becomes increasingly integrated into Intelligent Transportation Systems (ITS), numerous promising research directions have emerged to overcome current limitations and unlock greater potential. These opportunities span theoretical frameworks, algorithmic innovations, and practical deployments, reflecting the complex and evolving nature of ITS environments.

One pressing area for future research is the development of safe and explainable MARL systems. Safety is a critical concern in transportation, and there is an urgent need for MARL algorithms that can offer formal guarantees under uncertainty while adhering to safety constraints. Incorporating methods from safe reinforcement learning, constrained Markov Decision Processes (MDPs), and formal shielding techniques can enhance the reliability of MARL in highstakes environments. At the same time, explainability is essential for trust and adoption. Mechanisms such as interpretable policy models, causal reasoning, and human-in-theloop learning can improve transparency and help stakeholders better understand and validate agent decisions.

Another key challenge lies in sim-to-real transfer and domain adaptation. Policies trained in simulated environments often degrade in performance when deployed in the real world due to discrepancies in dynamics, noise, or context known as the "sim-to-real" gap. Bridging this divide requires techniques like domain randomization, curriculum learning, and adaptive fine-tuning. Moreover, multi-fidelity simulations that integrate both high- and low-resolution models can

Table 4: Key Papers on MARL for ITS
| Paper Category | Main Contribution | MARL Algorithm | Problem Domain | Simulation Environment |
| :--- | :--- | :--- | :--- | :--- |
| [31] | Resource allocation for multi-UAV downlink networks without information exchange between agents. | Independent Q-Learning | Power control, user \& subchannel selection | Custom simulator |
| [94] | Joint target assignment and path planning using MADDPG. | MADDPG | Target allocation \& path planning | Custom 2D dynamic simulator |
| [91] UAV | Field coverage by a UAV team while minimizing overlap using correlated equilibrium. | Game-theoretic MARL with | Coverage optimization | Physical and simulated testbeds |
| [103] | Cooperative spectrum sharing with task allocation in constrained communication settings. | Decentralized Q-Learning | Task division: relaying vs. sensing | MATLAB-based simulator |
| [52] | Energy-aware UAV charging via coordinated deep MARL using CommNet. | CommNet-based MADRL | Charging resource allocation | Simulated smart grid environment |
| [67] | Introduced contextual MARL with scalable coordination for fleet management. | CA2C, CDQN | Ride-hailing fleet repositioning | Custom imulator with Didi Chuxing data |
| [102] | Decomposed policy into safe planning and learnable desires using Option Graph. | Non-Markovian Policy Gradient | Autonomous driving strategy | Custom double-merge scenario |
| [65] | Proposes cooperative MARL for resource balancing in logistics with cooperative reward shaping. | Custom Cooperative MARL | Ocean container repositioning | Simulated ocean freight network |
| [98] | Uses DDMAC-CTDE for lifecycle management of transport infrastructure. | DDMAC-CTDE | Transportation infrastructure I\&M | Custom simulator |
| [45] | MARL for decentralized bidding in freight transport markets. | Policy Gradient | Freight bidding strategy | Custom simulator |
| [114] | Shared MARL for dynamic logistics service collaboration. | Multi-Agent A2C | Freight collaboration | Custom simulator |


| Paper Category | Main Contribution | MARL Algorithm | Problem Domain | Simulation Environment |
| :--- | :--- | :--- | :--- | :--- |
| [35] | Introduced MADRL framework that effectively addresses dynamic flexible assembly job shop scheduling (FAJSS) problems under uncertainty in processing and transport times | MADDPG | Flexible assembly job shop scheduling | Custom Discrete-Event Simulators |
| [12] Safety | Proposes BARK, a benchmark for safetyoriented evaluation of MARL policies. | Independent MADDPG, QMix | Safety benchmarking across environments | MiniGrid, Gymnasium |
| [148] | Hybrid RL model for AV motion planning at unsignalized mid-block crosswalks. | Policy-Gradient RL (hybrid model) | Pedestrian-aware AV driving | Real-world pedestrian speed profiles |
| [10] | RL-MPC integration for safe intersection crossing | TD3 | Urban intersections | Semantic map-based simulator |
| [51] | Joint trajectory prediction using egocentric and allocentric views to enable symmetrical multi-agent modeling with GNN | MADDPG | Multi-agent trajectory prediction (vehicles \& pedestrians) | Custom simulator |
| [72] | Introduces a conditional generative memory for continual multi-agent prediction avoiding catastrophic forgetting | MADDPG | Continual multi-agent interaction behavior prediction | SUMO |
| [128] Trajectory | Latent strategy learning and influence modeling for co-adaptive multi-agent interaction | QMIX | Non-stationary multi-agent interaction | Custom simulator |
| [125] | Survey and experimental framework for modeling cooperation in mixed humanmachine environments | Multiple RL architectures (reviewed) | Cooperative multi-agent learning | Custom simulator |
| [77] | Introduces framework for cooperative control in mixed traffic with attention-based feature integration | Policy gradient | Mixed traffic cooperative control | SUMO-based traffic simulation |

help expose agents to a broader range of scenarios, improving generalization and robustness in real-world applications.

Future research must also address the need for multiobjective and human-centric learning approaches. Transportation systems are inherently multi-faceted, requiring agents to manage trade-offs among efficiency, equity, environmental sustainability, and passenger comfort. Developing MARL frameworks capable of optimizing across multiple, often conflicting objectives will be essential. Additionally, integrating models of human decision-making such as bounded rationality, social norms, and user preferences can produce more realistic and socially aligned agent behaviors that better reflect how people interact with transportation systems.

As ITS increasingly functions in distributed settings, communication-efficient and decentralized MARL methods are becoming more critical. In many scenarios, agents operate in bandwidth-constrained or intermittent communication environments. Research must focus on enabling agents to learn what, when, and with whom to communicate effectively. Innovations such as emergent communication protocols, attention-based messaging systems, and decentralized policy architectures that leverage latent state representations offer promising paths forward.

Lastly, generalization and lifelong learning remain foundational challenges for MARL in ITS. Given the dynamic nature of transportation networks, agents must continuously adapt to new cities, evolving infrastructure, changing traffic patterns, and unforeseen events without retraining from scratch. Strategies such as continual learning, metalearning, few-shot adaptation, and transfer-based pretraining can equip agents with the flexibility to respond to novel tasks and maintain long-term performance across diverse and shifting environments.

Together, these research directions aim to make MARL a more powerful, reliable, and practical tool for next-generation transportation systems capable of delivering safe, adaptive, and intelligent decision-making at scale.

## 7. CONCLUSION

Multi-Agent Reinforcement Learning (MARL) has emerged as a powerful tool for enhancing the adaptability, scalability, and autonomy of Intelligent Transportation Systems (ITS). Through coordinated decision-making and learning in decentralized environments, MARL enables various transportation agents such as vehicles, traffic lights, and delivery systems to collaboratively address the complex and dynamic challenges of modern mobility networks.

This paper has provided a comprehensive overview of recent developments in applying MARL to ITS, highlighting its potential across multiple application domains including traffic management, freight logistics, UAV coordination, and autonomous vehicle interactions. In doing so, it has also identified the fundamental challenges that hinder real-world deployment, such as scalability issues, credit assignment complexity, communication constraints, and the sim-to-real gap.

To bridge these gaps, future research must focus on designing safe, explainable, and human-centric MARL frameworks that can generalize across environments and support real-time operation under uncertainty. Emphasis on communication efficiency, domain adaptation, and lifelong learning will further ensure the robustness and practicality of MARL in large-scale ITS deployments. By addressing these challenges through interdisciplinary collaboration and advanced algorithmic innovations, MARL can play a pivotal role in shaping the future of intelligent, resilient, and sustainable transportation systems.

## CRediT authorship contribution statement

Rexcharles Enyinna Donatus: Data curation. Kumater Ter: Data curation. Daniel Udekwe: Conceptualization of this study, Methodology, Software, Writing - Original draft preparation.

## References

[1] Abel, D., Barreto, A., Van Roy, B., Precup, D., van Hasselt, H.P., Singh, S., 2023. A definition of continual reinforcement learning. Advances in Neural Information Processing Systems 36, 50377-50407.
[2] Acquarone, M., Miretti, F., Misul, D., Sassara, L., 2023. Cooperative adaptive cruise control based on reinforcement learning for heavyduty bevs. IEEE Access 11, 127145-127156.
[3] Adetifa, A., Okonkwo, P., Muhammed, B.B., Udekwe, D., 2023. Deep reinforcement learning for aircraft longitudinal control augmentation system. Nigerian Journal of Technology 42, 144-151.
[4] Albrecht, S.V., Christianos, F., Schäfer, L., 2024. Multi-agent reinforcement learning: Foundations and modern approaches. MIT Press.
[5] Amhraoui, E., Masrour, T., 2024. Expected lenient q-learning: a fast variant of the lenient q-learning algorithm for cooperative stochastic markov games. International Journal of Machine Learning and Cybernetics 15, 2781-2797.
[6] Antonio, G.P., Maria-Dolores, C., 2022. Multi-agent deep reinforcement learning to manage connected autonomous vehicles at tomorrow's intersections. IEEE Transactions on Vehicular Technology 71, 7033-7043.
[7] Azadani, M.N., Boukerche, A., 2021. Driving behavior analysis guidelines for intelligent transportation systems. IEEE transactions on intelligent transportation systems 23, 6027-6045.
[8] Bae, H.J., Koumoutsakos, P., 2022. Scientific multi-agent reinforcement learning for wall-models of turbulent flows. Nature Communications 13, 1443.
[9] Ball, P.J., Smith, L., Kostrikov, I., Levine, S., 2023. Efficient online reinforcement learning with offline data, in: International Conference on Machine Learning, PMLR. pp. 1577-1594.
[10] Bautista-Montesano, R., Galluzzi, R., Ruan, K., Fu, Y., Di, X., 2022. Autonomous navigation at unsignalized intersections: A coupled reinforcement learning and model predictive control approach. Transportation research part C: emerging technologies 139, 103662.
[11] Bennett, A., Kallus, N., 2024. Proximal reinforcement learning: Efficient off-policy evaluation in partially observed markov decision processes. Operations Research 72, 1071-1086.
[12] Bernhard, J., Esterle, K., Hart, P., Kessler, T., 2020. Bark: Open behavior benchmarking in multi-agent environments, in: 2020 IEEE/RSJ International Conference on Intelligent Robots and Systems (IROS), IEEE. pp. 6201-6208.

[13] Bettini, M., Prorok, A., Moens, V., 2024. Benchmarl: Benchmarking multi-agent reinforcement learning. Journal of Machine Learning Research 25, 1-10.
[14] Boute, R.N., Gijsbrechts, J., Van Jaarsveld, W., Vanvuchelen, N., 2022. Deep reinforcement learning for inventory control: A roadmap. European Journal of Operational Research 298, 401-412.
[15] Brown, N.K., Deshpande, A., Garland, A., Pradeep, S.A., Fadel, G., Pilla, S., Li, G., 2023. Deep reinforcement learning for the design of mechanical metamaterials with tunable deformation and hysteretic characteristics. Materials \& Design 235, 112428.
[16] Byeon, H., 2023. Advances in value-based, policy-based, and deep learning-based reinforcement learning. International Journal of Advanced Computer Science and Applications 14.
[17] Cai, W., Huang, X., Chen, Y., Guan, Q., 2024. Joint optimization of spectrum and power for vehicular networks: A mappo based deep reinforcement learning approach, in: 2024 IEEE Wireless Communications and Networking Conference (WCNC), IEEE. pp. 1-6.
[18] Chala, O., Yevsieiev, V., Maksymova, S., Abu-Jassar, A., 2025. Mathematical model based on multi-agent reinforcement learning (marl) and partially observable markov decision process (pomdp) for modeling cargo movement for a mobile robots group. Multidisciplinary Journal of Science and Technology 5, 480-489.
[19] Chalaki, B., Malikopoulos, A.A., 2021. A hysteretic q-learning coordination framework for emerging mobility systems in smart cities, in: 2021 European Control Conference (ECC), IEEE. pp. 17-22.
[20] Chandra, R., Manocha, D., 2022. Gameplan: Game-theoretic multiagent planning with human drivers at intersections, roundabouts, and merging. IEEE Robotics and Automation Letters 7, 2676-2683.
[21] Chen, B., Xu, M., Liu, Z., Li, L., Zhao, D., 2020. Delay-aware multi-agent reinforcement learning for cooperative and competitive environments. arXiv preprint arXiv:2005.05441 .
[22] Chen, J., Wang, Y., Lan, T., 2021a. Bringing fairness to actor-critic reinforcement learning for network utility optimization, in: IEEE INFOCOM 2021-IEEE Conference on Computer Communications, IEEE. pp. 1-10.
[23] Chen, L., Dai, S.L., Dong, C., 2022. Adaptive optimal tracking control of an underactuated surface vessel using actor-critic reinforcement learning. IEEE Transactions on Neural Networks and Learning Systems .
[24] Chen, L., Hu, B., Guan, Z.H., Zhao, L., Shen, X., 2021b. Multiagent meta-reinforcement learning for adaptive multipath routing optimization. IEEE Transactions on Neural Networks and Learning Systems 33, 5374-5386.
[25] Chen, S., Dong, J., Ha, P., Li, Y., Labi, S., 2021c. Graph neural network and reinforcement learning for multi-agent cooperative control of connected autonomous vehicles. Computer-Aided Civil and Infrastructure Engineering 36, 838-857.
[26] Chen, Y.F., Liu, M., Everett, M., How, J.P., 2017. Decentralized noncommunicating multiagent collision avoidance with deep reinforcement learning, in: 2017 IEEE international conference on robotics and automation (ICRA), IEEE. pp. 285-292.
[27] Cheng, C.A., Xie, T., Jiang, N., Agarwal, A., 2022. Adversarially trained actor critic for offline reinforcement learning, in: International Conference on Machine Learning, PMLR. pp. 3852-3878.
[28] Christianos, F., Papoudakis, G., Rahman, M.A., Albrecht, S.V., 2021. Scaling multi-agent reinforcement learning with selective parameter sharing, in: International Conference on Machine Learning, PMLR. pp. 1989-1998.
[29] Chu, T., Wang, J., Codecà, L., Li, Z., 2019. Multi-agent deep reinforcement learning for large-scale traffic signal control. IEEE transactions on intelligent transportation systems 21, 1086-1095.
[30] Creß, C., Bing, Z., Knoll, A.C., 2023. Intelligent transportation systems using roadside infrastructure: A literature survey. IEEE Transactions on Intelligent Transportation Systems 25, 6309-6327.
[31] Cui, J., Liu, Y., Nallanathan, A., 2019. Multi-agent reinforcement learning-based resource allocation for uav networks. IEEE Transactions on Wireless Communications 19, 729-743.
[32] Cui, J., Macke, W., Yedidsion, H., Urieli, D., Stone, P., 2021. Scalable multiagent driving policies for reducing traffic congestion. arXiv preprint arXiv:2103.00058 .
[33] Du, W., Ding, S., 2021. A survey on multi-agent deep reinforcement learning: from the perspective of challenges and applications. Artificial Intelligence Review 54, 3215-3238.
[34] Du, Y., Liu, B., Moens, V., Liu, Z., Ren, Z., Wang, J., Chen, X., Zhang, H., 2021. Learning correlated communication topology in multi-agent reinforcement learning, in: Proceedings of the 20th International Conference on Autonomous Agents and MultiAgent Systems, pp. 456-464.
[35] ElSayed-Aly, I., Bharadwaj, S., Amato, C., Ehlers, R., Topcu, U., Feng, L., 2021. Safe multi-agent reinforcement learning via shielding. arXiv preprint arXiv:2101.11196 .
[36] Esteso, A., Peidro, D., Mula, J., Díaz-Madroñero, M., 2023. Reinforcement learning applied to production planning and control. International Journal of Production Research 61, 5772-5789.
[37] Fu, W., Yu, C., Xu, Z., Yang, J., Wu, Y., 2022. Revisiting some common practices in cooperative multi-agent reinforcement learning. arXiv preprint arXiv:2206.07505 .
[38] Gao, A., Wang, Q., Liang, W., Ding, Z., 2021. Game combined multi-agent reinforcement learning approach for uav assisted offloading. IEEE Transactions on Vehicular Technology 70, 12888-12901.
[39] Gong, X., Lyu, P., Wang, B., 2024. Cooperative motion planning and decision-making for cavs at roundabouts: A data-efficient learningbased iterative optimization method. IEEE Internet of Things Journal .
[40] Gu, S., Kuba, J.G., Chen, Y., Du, Y., Yang, L., Knoll, A., Yang, Y., 2023. Safe multi-agent reinforcement learning for multi-robot control. Artificial Intelligence 319, 103905.
[41] Guo, C., Wang, X., Zheng, Y., Zhang, F., 2022. Real-time optimal energy management of microgrid with uncertainties based on deep reinforcement learning. Energy 238, 121873.
[42] Hambly, B., Xu, R., Yang, H., 2023. Recent advances in reinforcement learning in finance. Mathematical Finance 33, 437-503.
[43] Han, S., Zhou, S., Wang, J., Pepin, L., Ding, C., Fu, J., Miao, F., 2023. A multi-agent reinforcement learning approach for safe and efficient behavior planning of connected autonomous vehicles. IEEE Transactions on Intelligent Transportation Systems 25, 3654-3670.
[44] He, J., Zhao, H., Zhou, D., Gu, Q., 2023. Nearly minimax optimal reinforcement learning for linear markov decision processes, in: International Conference on Machine Learning, PMLR. pp. 12790-12822.
[45] van Heeswijk, W., 2022. Strategic bidding in freight transport using deep reinforcement learning. Annals of Operations Research , 1-38.
[46] Heik, D., Bohm, A., Bahrpeyma, F., Reichelt, D., 2024. Application of inhomogeneous qmix in various architectures to solve dynamic scheduling in manufacturing environments, in: 2024 IEEE 22nd International Conference on Industrial Informatics (INDIN), IEEE. pp. 1-8.
[47] Hua, J., Zeng, L., Li, G., Ju, Z., 2021. Learning for a robot: Deep reinforcement learning, imitation learning, transfer learning. Sensors 21, 1278.
[48] Hua, M., Qi, X., Chen, D., Jiang, K., Liu, Z.E., Sun, H., Zhou, Q., Xu, H., 2025. Multi-agent reinforcement learning for connected and automated vehicles control: Recent advancements and future prospects. IEEE Transactions on Automation Science and Engineering .
[49] Huang, Y., Zhou, C., Cui, K., Lu, X., 2024. A multi-agent reinforcement learning framework for optimizing financial trading strategies based on timesnet. Expert Systems with Applications 237, 121502.
[50] Huh, D., Mohapatra, P., 2023. Multi-agent reinforcement learning: A comprehensive survey. arXiv preprint arXiv:2312.10256 .
[51] Jia, X., Sun, L., Zhao, H., Tomizuka, M., Zhan, W., 2022. Multiagent trajectory prediction by combining egocentric and allocentric views, in: Conference on Robot Learning, PMLR. pp. 1434-1443.

[52] Jung, S., Yun, W.J., Kim, J., Kim, J.H., 2021. Coordinated multiagent deep reinforcement learning for energy-aware uav-based bigdata platforms. Electronics 10, 543.
[53] Karjalainen, L.E., Juhola, S., 2021. Urban transportation sustainability assessments: a systematic review of literature. Transport reviews 41, 659-684.
[54] Kaufmann, T., Weng, P., Bengs, V., Hüllermeier, E., 2023. A survey of reinforcement learning from human feedback. arXiv preprint arXiv:2312.14925 10.
[55] Khan, R., Khan, N., Ahmad, T., 2023. Communication in multiagent reinforcement learning: A survey. The Nucleus 60, 174-184.
[56] Kim, M., 2024. Cooperative multi-agent reinforcement learning on sparse reward battlefield environment using qmix and rnd in ray rllib. Journal of The Korea Society of Computer and Information 29, 11-19.
[57] Kolat, M., Kővári, B., Bécsi, T., Aradi, S., 2023. Multi-agent reinforcement learning for traffic signal control: A cooperative approach. Sustainability 15, 3479.
[58] Kuba, J.G., Chen, R., Wen, M., Wen, Y., Sun, F., Wang, J., Yang, Y., 2021. Trust region policy optimisation in multi-agent reinforcement learning. arXiv preprint arXiv:2109.11251 .
[59] Kumar, N., Derman, E., Geist, M., Levy, K.Y., Mannor, S., 2023. Policy gradient for rectangular robust markov decision processes. Advances in Neural Information Processing Systems 36, 59477-59501.
[60] Kurniawati, H., 2022. Partially observable markov decision processes and robotics. Annual Review of Control, Robotics, and Autonomous Systems 5, 253-277.
[61] Leurent, E., 2020. Safe and efficient reinforcement learning for behavioural planning in autonomous driving. Ph.D. thesis. Université de Lille.
[62] Li, B., Wang, J., Song, C., Yang, Z., Wan, K., Zhang, Q., 2024. Multi-uav roundup strategy method based on deep reinforcement learning cel-maddpg algorithm. Expert Systems with Applications 245, 123018.
[63] Li, C., Wang, T., Wu, C., Zhao, Q., Yang, J., Zhang, C., 2021a. Celebrating diversity in shared multi-agent reinforcement learning. Advances in Neural Information Processing Systems 34, 3991-4002.
[64] Li, M., Cao, Z., Li, Z., 2021b. A reinforcement learning-based vehicle platoon control strategy for reducing energy consumption in traffic oscillations. IEEE Transactions on Neural Networks and Learning Systems 32, 5309-5322.
[65] Li, X., Zhang, J., Bian, J., Tong, Y., Liu, T.Y., 2019. A cooperative multi-agent reinforcement learning framework for resource balancing in complex logistics network. arXiv preprint arXiv:1903.00714 .
[66] Lin, B., Ghaddar, B., Nathwani, J., 2021. Deep reinforcement learning for the electric vehicle routing problem with time windows. IEEE Transactions on Intelligent Transportation Systems 23, 11528-11538.
[67] Lin, K., Zhao, R., Xu, Z., Zhou, J., 2018. Efficient large-scale fleet management via multi-agent deep reinforcement learning, in: Proceedings of the 24th ACM SIGKDD international conference on knowledge discovery \& data mining, pp. 1774-1783.
[68] Liu, Q., Yu, T., Bai, Y., Jin, C., 2021a. A sharp analysis of model-based reinforcement learning with self-play, in: International Conference on Machine Learning, PMLR. pp. 7001-7010.
[69] Liu, R., Nageotte, F., Zanne, P., de Mathelin, M., Dresp-Langley, B., 2021b. Deep reinforcement learning for the control of robotic manipulation: a focussed mini-review. Robotics 10, 22.
[70] Lopez, V.G., Alsalti, M., Müller, M.A., 2023. Efficient off-policy q-learning for data-based discrete-time lqr problems. IEEE Transactions on Automatic Control 68, 2922-2933.
[71] Luo, F.M., Xu, T., Lai, H., Chen, X.H., Zhang, W., Yu, Y., 2024. A survey on model-based reinforcement learning. Science China Information Sciences 67, 121101.
[72] Ma, H., Sun, Y., Li, J., Tomizuka, M., Choi, C., 2021. Continual multi-agent interaction behavior prediction with conditional generative memory. IEEE Robotics and Automation Letters 6, 8410-8417.
[73] Mao, Q., 2021. Multi-agent lenient reinforcement learning based algorithm for balanced train operation of single-track railway considering dos attacks, in: International Conference on Intelligent Transportation Engineering, Springer. pp. 351-361.
[74] Matsuo, Y., LeCun, Y., Sahani, M., Precup, D., Silver, D., Sugiyama, M., Uchibe, E., Morimoto, J., 2022. Deep learning, reinforcement learning, and world models. Neural Networks 152, 267-275.
[75] McKenzie, M.C., McDonnell, M.D., 2022. Modern value based reinforcement learning: a chronological review. IEEE Access 10, 134704-134725.
[76] Menda, K., Chen, Y.C., Grana, J., Bono, J.W., Tracey, B.D., Kochenderfer, M.J., Wolpert, D., 2018. Deep reinforcement learning for event-driven multi-agent decision processes. IEEE Transactions on Intelligent Transportation Systems 20, 1259-1268.
[77] Mo, X., Huang, Z., Xing, Y., Lv, C., 2022. Multi-agent trajectory prediction with heterogeneous edge-enhanced graph attention network. IEEE Transactions on Intelligent Transportation Systems 23, 9554-9567.
[78] Moradimaryamnegari, H., Frego, M., Peer, A., 2022. Model predictive control-based reinforcement learning using expected sarsa. IEEE Access 10, 81177-81191.
[79] Nakka, S.K.S., Chalaki, B., Malikopoulos, A.A., 2022. A multiagent deep reinforcement learning coordination framework for connected and automated vehicles at merging roadways, in: 2022 American control conference (ACC), IEEE. pp. 3297-3302.
[80] Nama, M., Nath, A., Bechra, N., Bhatia, J., Tanwar, S., Chaturvedi, M., Sadoun, B., 2021. Machine learning-based traffic scheduling techniques for intelligent transportation system: Opportunities and challenges. International Journal of Communication Systems 34, e4814.
[81] Ning, Z., Xie, L., 2024. A survey on multi-agent reinforcement learning and its application. Journal of Automation and Intelligence 3, 73-91.
[82] Nousiainen, J., Rajani, C., Kasper, M., Helin, T., Haffert, S.Y., Vérinaud, C., Males, J.R., Van Gorkom, K., Close, L.M., Long, J.D., et al., 2022. Toward on-sky adaptive optics control using reinforcement learning-model-based policy optimization for adaptive optics. Astronomy \& Astrophysics 664, A71.
[83] Okafor, E., Okafor, E., Ubadike, O., Abba, M., Jemitola, P., Shinkafi, A., Sule, G., Bonnet, M., Udekwe, D., 2021a. Electric vehicle integrated with pmsm and regenerative braking system speed evaluation based on diverse control strategies. Journal of Southwest Jiaotong University 56.
[84] Okafor, E., Udekwe, D., Ibrahim, Y., Bashir Mu'azu, M., Okafor, E.G., 2021b. Heuristic and deep reinforcement learning-based pid control of trajectory tracking in a ball-and-plate system. Journal of Information and Telecommunication 5, 179-196.
[85] Okafor, E., Udekwe, D., Muhammad, M., Ubadike, O., Okafor, E., 2021c. Solar system maximum power point tracking evaluation using reinforcement learning, in: Proceedings of 2021 Sustainable Engineering and Industrial Technology Conference, pp. 1-8.
[86] Okafor, E., Udekwe, D., Ubadike, O., Okafor, E., Jemitola, P., Abba, M., 2021d. Photovoltaic system mppt evaluation using classical, meta-heuristics, and reinforcement learning-based controllers: A comparative study. Journal of Southwest Jiaotong University 56.
[87] Ororbia, M.E., Warn, G.P., 2022. Design synthesis through a markov decision process and reinforcement learning framework. Journal of Computing and Information Science in Engineering 22, 021002.
[88] Paniri, M., Dowlatshahi, M.B., Nezamabadi-pour, H., 2021. Anttd: Ant colony optimization plus temporal difference reinforcement learning for multi-label feature selection. Swarm and Evolutionary Computation 64, 100892.
[89] Park, C., Kim, G.S., Park, S., Jung, S., Kim, J., 2023. Multi-agent reinforcement learning for cooperative air transportation services in city-wide autonomous urban air mobility. IEEE Transactions on

Intelligent Vehicles 8, 4016-4030.

[90] Peake, A., McCalmon, J., Raiford, B., Liu, T., Alqahtani, S., 2020. Multi-agent reinforcement learning for cooperative adaptive cruise control, in: 2020 IEEE 32nd International Conference on Tools with Artificial Intelligence (ICTAI), IEEE. pp. 15-22.
[91] Pham, H.X., La, H.M., Feil-Seifer, D., Nefian, A., 2018. Cooperative and distributed reinforcement learning of drones for field coverage. arXiv preprint arXiv:1803.07250 .
[92] Van der Pol, E., Oliehoek, F.A., 2016. Coordinated deep reinforcement learners for traffic light control. Proceedings of learning, inference and control of multi-agent systems (at NIPS 2016) 8, 21-38.
[93] Prabuchandran, K., AN, H.K., Bhatnagar, S., 2014. Multi-agent reinforcement learning for traffic signal control, in: 17th International IEEE Conference on Intelligent Transportation Systems (ITSC), IEEE. pp. 2529-2534.
[94] Qie, H., Shi, D., Shen, T., Xu, X., Li, Y., Wang, L., 2019. Joint optimization of multi-uav target assignment and path planning based on multi-agent reinforcement learning. IEEE access 7, 146264-146272.
[95] Qin, W., Sun, Y.N., Zhuang, Z.L., Lu, Z.Y., Zhou, Y.M., 2021. Multi-agent reinforcement learning-based dynamic task assignment for vehicles in urban transportation system. International Journal of Production Economics 240, 108251.
[96] Ren, L., Ning, X., Wang, Z., 2022. A competitive markov decision process model and a recursive reinforcement-learning algorithm for fairness scheduling of agile satellites. Computers \& Industrial Engineering 169, 108242.
[97] Ronca, A., Licks, G.P., De Giacomo, G., 2022. Markov abstractions for pac reinforcement learning in non-markov decision processes. arXiv preprint arXiv:2205.01053 .
[98] Saifullah, M., Papakonstantinou, K., Andriotis, C., Stoffels, S., 2024. Multi-agent deep reinforcement learning with centralized training and decentralized execution for transportation infrastructure management. arXiv preprint arXiv:2401.12455 .
[99] van Selm, J., 2023. Applying QMIX to Active Wake Control. Ph.D. thesis. Delft University of Technology.
[100] Serdar, M.Z., Koç, M., Al-Ghamdi, S.G., 2022. Urban transportation networks resilience: indicators, disturbances, and assessment methods. Sustainable Cities and Society 76, 103452.
[101] Shakya, A.K., Pillai, G., Chakrabarty, S., 2023. Reinforcement learning algorithms: A brief survey. Expert Systems with Applications 231, 120495.
[102] Shalev-Shwartz, S., Shammah, S., Shashua, A., 2016. Safe, multiagent, reinforcement learning for autonomous driving. arXiv preprint arXiv:1610.03295 .
[103] Shamsoshoara, A., Khaledi, M., Afghah, F., Razi, A., Ashdown, J., 2019. Distributed cooperative spectrum sharing in uav networks using multi-agent reinforcement learning, in: 2019 16th IEEE Annual Consumer Communications \& Networking Conference (CCNC), IEEE. pp. 1-6.
[104] Su, J., Adams, S., Beling, P., 2021. Value-decomposition multi-agent actor-critics, in: Proceedings of the AAAI conference on artificial intelligence, pp. 11352-11360.
[105] Sun, C., Huang, S., Pompili, D., 2024. Llm-based multi-agent reinforcement learning: Current and future directions. arXiv preprint arXiv:2405.11106 .
[106] Sun, W., Zou, Y., Zhang, X., Guo, N., Zhang, B., Du, G., 2022. High robustness energy management strategy of hybrid electric vehicle based on improved soft actor-critic deep reinforcement learning. Energy 258, 124806.
[107] Thakkar, R.S., Samyal, A.S., Fridovich-Keil, D., Xu, Z., Topcu, U., 2024. Hierarchical control for head-to-head autonomous racing. Field Robotics 4, 46-69.
[108] Tian, J., Jia, H., Wang, G., Huang, Q., Wu, R., Gao, H., Liu, C., 2025. Optimal scheduling of shared autonomous electric vehicles with multi-agent reinforcement learning: A mappo-based approach. Neurocomputing 622, 129343.
[109] Toghi, B., Valiente, R., Sadigh, D., Pedarsani, R., Fallah, Y.P., 2021. Altruistic maneuver planning for cooperative autonomous vehicles using multi-agent advantage actor-critic. arXiv preprint arXiv:2107.05664 .
[110] Troullinos, D., Chalkiadakis, G., Papamichail, I., Papageorgiou, M., 2021. Collaborative multiagent decision making for lanefree autonomous driving, in: Proceedings of the 20th international conference on autonomous agents and multiagent systems, pp. 1335-1343.
[111] Udekwe, D., 2025. Evaluating a ddpg reinforcement learning agent on a ball-and-plate system: A comparative study of intelligent control approaches. Nigerian Journal of Technology 44, 338-346.
[112] Udekwe, D., Ajayi, O.o., Ubadike, O., Ter, K., Okafor, E., 2024. Comparing actor-critic deep reinforcement learning controllers for enhanced performance on a ball-and-plate system. Expert systems with applications 245, 123055.
[113] Vinitsky, E., Lichtlé, N., Parvate, K., Bayen, A., 2023. Optimizing mixed autonomy traffic flow with decentralized autonomous vehicles and multi-agent reinforcement learning. ACM Transactions on Cyber-Physical Systems 7, 1-22.
[114] Wang, H., Lin, W., Peng, T., Xiao, Q., Tang, R., 2025. Multi-agent deep reinforcement learning-based approach for dynamic flexible assembly job shop scheduling with uncertain processing and transport times. Expert Systems with Applications 270, 126441.
[115] Wang, J., Li, Y., Sun, Q., Tang, Y., 2024a. Demand-responsive transport dynamic scheduling optimization based on multi-agent reinforcement learning under mixed demand, in: International Conference on Artificial Neural Networks, Springer. pp. 356-368.
[116] Wang, L., Liu, S., Wang, P., Xu, L., Hou, L., Fei, A., 2023a. Qmix-based multi-agent reinforcement learning for electric vehiclefacilitated peak shaving, in: GLOBECOM 2023-2023 IEEE Global Communications Conference, IEEE. pp. 1693-1698.
[117] Wang, L., Pan, Z., Wang, J., 2021a. A review of reinforcement learning based intelligent optimization for manufacturing scheduling. Complex System Modeling and Simulation 1, 257-270.
[118] Wang, M., Cui, J., Wong, Y.W., Chang, Y., Wu, L., Jin, J., 2024b. Urban vehicle trajectory generation based on generative adversarial imitation learning. IEEE Transactions on Vehicular Technology .
[119] Wang, Q., Guo, C., Dai, H.N., Xia, M., 2023b. Variant-depth neural networks for deblurring traffic images in intelligent transportation systems. IEEE Transactions on Intelligent Transportation Systems 24, 5792-5802.
[120] Wang, T., Cao, J., Hussain, A., 2021b. Adaptive traffic signal control for large-scale scenario with cooperative group-based multi-agent reinforcement learning. Transportation research part C: emerging technologies 125, 103046.
[121] Wang, Z., Hunt, J.J., Zhou, M., 2022. Diffusion policies as an expressive policy class for offline reinforcement learning. arXiv preprint arXiv:2208.06193 .
[122] Wei, H., Zheng, G., Gayah, V., Li, Z., 2021. Recent advances in reinforcement learning for traffic signal control: A survey of models and evaluation. ACM SIGKDD explorations newsletter 22, 12-18.
[123] Wei, Q., Li, Y., Zhang, J., Wang, F.Y., 2022. Vgn: Value decomposition with graph attention networks for multiagent reinforcement learning. IEEE Transactions on Neural Networks and Learning Systems 35, 182-195.
[124] Wen, M., Kuba, J., Lin, R., Zhang, W., Wen, Y., Wang, J., Yang, Y., 2022. Multi-agent reinforcement learning is a sequence modeling problem. Advances in Neural Information Processing Systems 35, 16509-16521.
[125] Wiederer, J., Bouazizi, A., Troina, M., Kressel, U., Belagiannis, V., 2022. Anomaly detection in multi-agent trajectories for automated driving, in: Conference on Robot Learning, PMLR. pp. 1223-1233.
[126] Wu, T., Jiang, M., Zhang, L., 2020. Cooperative multiagent deep deterministic policy gradient (comaddpg) for intelligent connected transportation with unsignalized intersection. Mathematical Problems in Engineering 2020, 1820527.

[127] Xia, Z., Du, J., Wang, J., Jiang, C., Ren, Y., Li, G., Han, Z., 2021. Multi-agent reinforcement learning aided intelligent uav swarm for target tracking. IEEE Transactions on Vehicular Technology 71, 931-945.
[128] Xie, A., Losey, D., Tolsma, R., Finn, C., Sadigh, D., 2021. Learning latent representations to influence multi-agent interaction, in: Conference on robot learning, PMLR. pp. 575-588.
[129] Xu, Y., Shi, Y., Tong, X., Chen, S., Ge, Y., 2024. A multi-agent reinforcement learning based control method for connected and autonomous vehicles in a mixed platoon. IEEE Transactions on Vehicular Technology .
[130] Xu, Y., Zhou, H., Ma, T., Zhao, J., Qian, B., Shen, X., 2021. Leveraging multiagent learning for automated vehicles scheduling at nonsignalized intersections. IEEE Internet of Things Journal 8, 11427-11439.
[131] Yadav, P., Mishra, A., Kim, S., 2023. A comprehensive survey on multi-agent reinforcement learning for connected and automated vehicles. Sensors 23, 4710.
[132] Yang, J., Yang, X., Yu, T., 2024. Multi-unmanned aerial vehicle confrontation in intelligent air combat: A multi-agent deep reinforcement learning approach. Drones 8, 382.
[133] Yang, L., Li, X., Sun, M., Sun, C., 2023a. Hybrid policy-based reinforcement learning of adaptive energy management for the energy transmission-constrained island group. IEEE Transactions on Industrial Informatics 19, 10751-10762.
[134] Yang, S., Yang, B., Zeng, Z., Kang, Z., 2023b. Causal inference multi-agent reinforcement learning for traffic signal control. Information Fusion 94, 243-256.
[135] Yu, J., Wu, F., Zhao, J., 2022. Trust region method using k-fac in multi-agent reinforcement learning, in: Proceedings of the 2022 5th International Conference on Algorithms, Computing and Artificial Intelligence, pp. 1-7.
[136] Yu, Q., Zhang, Z., Zhu, R., Yuan, Y., Zuo, X., Yue, Y., Fan, T., Liu, G., Liu, L., Liu, X., et al., 2025. Dapo: An open-source llm reinforcement learning system at scale. arXiv preprint arXiv:2503.14476 .
[137] Yu, Z., Zhang, X., 2023. Actor-critic alignment for offline-to-online reinforcement learning, in: International Conference on Machine Learning, PMLR. pp. 40452-40474.
[138] Zakaryia, S.A., Meaad, M., Nabil, T., Hussein, M.K., 2025. Task offloading and resource allocation for multi-uav asset edge computing with multi-agent deep reinforcement learning. Computing 107, 1-31.
[139] Zamfirache, I.A., Precup, R.E., Petriu, E.M., 2023a. Q-learning, policy iteration and actor-critic reinforcement learning combined with metaheuristic algorithms in servo system control. Facta Universitatis, Series: Mechanical Engineering 21, 615-630.
[140] Zamfirache, I.A., Precup, R.E., Roman, R.C., Petriu, E.M., 2022. Policy iteration reinforcement learning-based control using a grey wolf optimizer algorithm. Information Sciences 585, 162-175.
[141] Zamfirache, I.A., Precup, R.E., Roman, R.C., Petriu, E.M., 2023b. Neural network-based control using actor-critic reinforcement learning and grey wolf optimizer with experimental servo system validation. Expert Systems with Applications 225, 120112.
[142] Zanette, A., Wainwright, M.J., Brunskill, E., 2021. Provable benefits of actor-critic methods for offline reinforcement learning. Advances in neural information processing systems 34, 13626-13640.
[143] Zhang, H., Du, Y., Zhao, S., Yuan, Y., Gao, Q., 2024a. Vnmaddpg: A variable-noise-based multi-agent reinforcement learning algorithm for autonomous vehicles at unsignalized intersections. Electronics 13, 3180.
[144] Zhang, M., Tong, W., Zhu, G., Xu, X., Wu, E.Q., 2024b. Sqix: Qmix algorithm activated by general softmax operator for cooperative multiagent reinforcement learning. IEEE Transactions on Systems, Man, and Cybernetics: Systems .
[145] Zhao, T., Chen, T., Zhang, B., 2025. Qmix-gnn: A graph neural network-based heterogeneous multi-agent reinforcement learning model for improved collaboration and decision-making. Applied Sciences 15, 3794.
[146] Zhou, J., Xue, S., Xue, Y., Liao, Y., Liu, J., Zhao, W., 2021. A novel energy management strategy of hybrid electric vehicle via an improved td3 deep reinforcement learning. Energy 224, 120118.
[147] Zhou, W., Chen, D., Yan, J., Li, Z., Yin, H., Ge, W., 2022. Multiagent reinforcement learning for cooperative lane changing of connected and autonomous vehicles in mixed traffic. Autonomous Intelligent Systems 2, 5.
[148] Zhu, H., Han, T., Alhajyaseen, W.K., Iryo-Asano, M., Nakamura, H., 2022. Can automated driving prevent crashes with distracted pedestrians? an exploration of motion planning at unsignalized midblock crosswalks. Accident Analysis \& Prevention 173, 106711.
[149] Zhu, K., Zhang, T., 2021. Deep reinforcement learning based mobile robot navigation: A review. Tsinghua Science and Technology 26, 674-691.

[^0]:    *Corresponding author
    rdonatus@afit.edu.ng (R.E. Donatus); kumater.ter@afit.edu.ng (K. Ter); daudekwe@afit.edu.ng (D. Udekwe) ORCID(s): 0000-0003-1771-5320 (D. Udekwe)

[^1]:    ${ }^{4}$ https://github.com/huawei-noah/SMARTS
    ${ }^{5}$ https://github.com/Farama-Foundation/HighwayEnv
    ${ }^{6}$ https://www.aimsun.com/
    ${ }^{7}$ https://plm.sw.siemens.com/en-US/simcenter/autonomous-vehiclesolutions/prescan/
    ${ }^{8}$ https://www.mathworks.com/products/simulink.html

[^2]:    ${ }^{1}$ https://eclipse.dev/sumo/
    ${ }^{2}$ https://carla.org/
    ${ }^{3}$ https://cityflow.readthedocs.io/en/latest/introduction.html

