# Convergence of Multiagent Learning Systems for Traffic control 

Sayambhu Sen<br>Amazon Alexa<br>sensayam@amazon.com

Shalabh Bhatnagar<br>Indian Institute of Science<br>shalabh@iisc.ac.in


#### Abstract

Rapid urbanization in cities like Bangalore has led to severe traffic congestion, making efficient Traffic Signal Control (TSC) essential. Multi-Agent Reinforcement Learning (MARL), often modeling each traffic signal as an independent agent using Q-learning, has emerged as a promising strategy to reduce average commuter delays. While prior work [4] has empirically demonstrated the effectiveness of this approach, a rigorous theoretical analysis of its stability and convergence properties in the context of traffic control has not been explored. This paper bridges that gap by focusing squarely on the theoretical basis of this multi-agent algorithm. We investigate the convergence problem inherent in using independent learners for the cooperative TSC task. Utilizing stochastic approximation methods, we formally analyze the learning dynamics. The primary contribution of this work is the proof that the specific multi-agent reinforcement learning algorithm for traffic control is proven to converge under the given conditions extending it from single agent convergence proofs for asynchronous value iteration.


## 1 Introduction

Real-time traffic evolves according to a complex stochastic process. Following [4], we frame the problem of optimizing green signal durations as a minimization of overall road occupancy, which we assume will be the strategy for maximizing traffic flow. While this problem can be framed as a single Markov Decision Process (MDP), a centralized, single-agent approach-where the state space represents all cars in the network-is intractable. As the number of junctions increases, this centralized state space explodes exponentially.

We therefore adopt a Multi-Agent Reinforcement Learning (MARL) approach, which reduces the state space to a manageable size for each agent. Each agent then only needs to explore its local state space. This strategy not only reduces computational overhead but also facilitates faster convergence through more focused exploration.

We model the Traffic Signal Control (TSC) problem as a multi-agent coordination challenge. While previous simulation studies have demonstrated the efficacy of MARL for optimal signal timing, this work focuses on the theoretical analysis. Our primary objective is to model the convergence of the MARL Q-learning algorithm and derive the formal conditions under which it converges.
The paper is organized as follows:

- First, we present the Q-learning algorithm as applied in simulation studies.
- Second, we develop a theoretical model using a simple three-junction network, applying stochastic modeling techniques to formulate preliminary convergence conditions.
- Finally, we introduce the stochastic approximation method, modeling our system as a discrete Euler approximation of an ordinary differential equation (ODE). We then show the

conditions for the ODE's convergence and discuss the implications for both single-agent and multi-agent systems.

## 2 Modelling and Convergence

### 2.1 Modelling the MDP and the Q-Learning algorithm

We will describe the discrete state and action spaces of the MDP to formulate the Q-learning algorithm. For the given traffic network, we will model each junction's state space and action space separately. Each junction is assumed to be connected to neighbouring junctions via 2-way roads. A state $s_{j}$ for a given junction $j$ is defined as a vector of dimension $L+1$, where $L$ denotes the number of incoming lanes to that junction. The $i$-th component of the state vector, $q_{i}^{j}$ (where $i \in\{1,2, \ldots, L\}$ ), denotes the queue length of the traffic in the $i$-th lane of that junction. The final component, $q_{L+1}^{j}$, denotes the index of the phase (or road) that has been set to green for incoming traffic in the round-robin (RR) schedule of the traffic controller.

This state vector can be explicitly written as:

$$
\mathbf{s}_{j}=\left(q_{1}^{j}, q_{2}^{j}, \ldots, q_{L}^{j}, q_{L+1}^{j}\right)
$$

The effective state space for the entire network is the Cartesian product of the individual state spaces for each junction. If $S_{j}$ denotes the set of all states for junction $j$, then the complete state space is given by $S=\times_{j=1}^{N} S_{j}$. If a single, centralized agent were to map actions for every state in this composite space, the complexity of the problem would rise rapidly.

To prevent this, we utilize a decentralized approach with separate agents, where each agent explores only its own junction's state space. However, an agent's actions still affect its local neighbors; thus, the system's dynamics indirectly incorporate the joint actions of neighboring agents.

Since this is equivalent to each agent observing only a part of the state space, we can model this as a Partially Observable Markov Decision Process (POMDP). However, despite considerably reducing the state space size using a decentralized setting, the cardinality of the state space (the number of possible states) is still upper-bounded by $q_{\text {max }}^{L}$. This value, representing the maximum number of vehicles a lane can accommodate, can be exceedingly large for longer roads.

To address this, we segment the road based on occupancy rather than using the exact vehicle count. We discretize the queue length into three segments: $\{$ low $=0$, medium $=1$, high $=2\}$. This characterization is achieved by choosing two distance thresholds, $D_{1}$ and $D_{2}$, from the traffic junction. The traffic level is then classified as \{low, medium, high\} based on whether the queue length has reached these threshold distances. The traffic is characterized as follows:

$$
q_{i}^{j}(t)= \begin{cases}0, & \text { if } q_{i}^{j^{\prime}}<D_{1} \\ 1, & \text { if } D_{1} \leq q_{i}^{j^{\prime}}<D_{2} \\ 2, & \text { if } D_{2} \leq q_{i}^{j^{\prime}}\end{cases}
$$

where $q_{i}^{j^{\prime}}$ denotes the actual congestion level at time $t$ for junction $j$ on lane $i$.
Thus, the state vector $\mathbf{s}_{j}(t)$ for a given junction $j \in\{1,2, \ldots, J\}$ at time $t$ is a vector of the discretized queue lengths for each incoming lane of that junction. It is denoted by:

$$
\mathbf{s}_{j}(t)=\left(q_{1}^{j}(t), \ldots, q_{L_{j}}^{j}(t), q_{L_{j}+1}^{j}(t)\right)^{T}
$$

Here, the last component, $q_{L_{j}+1}^{j}(t)$, denotes the currently active phase in the round-robin (RR) schedule. It is to be noted that outgoing lanes are not explicitly included in this state vector. This is acceptable because each outgoing lane from one junction is considered an incoming lane for another junction, ensuring all roads in the network are covered.

In a similar manner, we also discretize the action space. The action for an agent $j$ is the duration of the green phase in the RR schedule. We do not need to model the *sequence* of the RR schedule, as the sequence is considered fixed and is already accounted for in the state vector (in the $q_{L_{j}+1}^{j}(t)$ component).

Thus, while the action space could have been a continuous regression output representing the time a phase is green, we reduce its size in a similar spirit to the state space reduction. We discretize the action $a_{j}(t)$ into one of three values: \{low, medium, high\}. For simulation studies, these values are typically set to: low = 10 seconds, medium = 20 seconds, and high = 30 seconds.

We are considering a stationary policy for our methods, such that $\pi_{j}=\left\{\mu_{j}, \mu_{j}, \ldots\right\}$, where $\mu_{j}$ is a mapping from the state $\mathbf{s}_{j}(t)$ to one of the discrete actions. Thus, $\mu_{j}\left(\mathbf{s}_{j}(t)\right)$ is the mapping that sets the time duration of the active phase at junction $j$ given the state $\mathbf{s}_{j}(t)$. All actions are assumed to be feasible at every state. The setting is designed such that the policies obtained for each junction satisfy the goal of minimizing the long-term average delay for all vehicle users.

Finally, the cost signal $c_{j}(t)$ for an agent at junction $j$ is determined. This cost is observed after taking action $\mu_{j}\left(\mathbf{s}_{j}(t)\right)$ at state $\mathbf{s}_{j}(t)$, which leads to the next state $\mathbf{s}_{j}(t+1)$. It is defined as the average occupancy of all lanes $i$ across all junctions $k$ in the agent's neighborhood $N_{j}$ (which typically includes $j$ itself):

$$
c_{j}(t)=\frac{1}{\left|N_{j}\right|} \sum_{k \in N_{j}} \sum_{i=1}^{L_{k}} q_{i}^{k}(t+1)
$$

Here, $q_{i}^{k}(t+1)$ represents the discretized occupancy of lane $i$ at junction $k$ at the next time step, as defined in (1). $N_{j}$ denotes the set of neighboring junctions to junction $j$, as well as junction $j$ itself. Consequently, $\left|N_{j}\right|$ denotes the cardinality (or the number of elements) in the set $N_{j}$. This cost function is designed in such a way that each agent is forced to take into account the effect of its actions on the neighboring junctions. The cost $c_{j}(t)$ measures how the queue lengths of neighboring junctions are affected at time $t+1$ by choosing action $a_{j}(t)$ at time $t$.

Each agent, corresponding to its junction, thus obtains cost feedback signals from its neighbors and uses them to update the Q-values for the Q-learning algorithm. The exploration strategies used for the agents are $\epsilon$-greedy and the UCB algorithm. The next section describes the Q-learning algorithm used for learning the state values at each junction, as well as the exploration strategies employed.

### 2.2 Q-Learning algorithm

Q-values are assigned to each state-action pair $(s, a)$. It is these Q-values that determine the optimal policy for the TSC problem. The Q-factor for a policy $\pi$, given by $Q^{\pi}(s, a)$, is a measure of how "good" it is to take action $a$ in state $s$ and subsequently follow policy $\pi$.

When the Q-function is optimal, $Q^{*}(s, a)$ gives the minimum expected sum of discounted single-stage costs achieved by choosing action $a$ in state $s$ at time 0 and subsequently following the optimal policy $\pi^{*}=\left\{\mu^{*}, \mu^{*}, \ldots\right\}$ thereafter. This is expressed as:

$$
Q^{*}(s, a)=k(s, a)+E\left[\sum_{t=1}^{\infty} \beta^{t} k\left(s_{t}, \mu^{*}\left(s_{t}\right)\right) \mid s_{0}=s, a_{0}=a, \mu^{*}\right], \quad \forall(s, a)
$$

where $k(s, a)$ is the immediate or single-stage cost for taking action $a$ in state $s$, and $\beta$ is the discount factor.

In order to find the optimal policy, we must first find the optimal Q-function, $Q^{*}(s, a)$, for all state-action pairs. Once the optimal Q-function is obtained, the policy that minimizes the long-term discounted cost is given by:

$$
\mu^{*}(s)=\arg \min _{a \in A} Q^{*}(s, a)
$$

In order to find the optimal Q-function, we use an iterative update rule so that the Q-values converge to their optimal values.

- The Q learning algorithm for the single agent system.
$$
Q_{t+1}(s, a)=Q_{t}(s, a)+\gamma(t)\left(c(t)+\beta \min _{b \in A} Q_{t}\left(s^{\prime}, b\right)-Q_{t}(s, a)\right)
$$
- The Q Learning algorithm for the Multi-Agent system. [4]
$$
Q_{t+1}^{j}\left(s^{j}, a^{j}\right)=Q_{t}^{j}\left(s^{j}, a^{j}\right)+\gamma(t)\left(c_{j}(t)+\beta \min _{b \in A} Q_{t}^{j}\left(s^{j^{\prime}}, b\right)-Q_{t}^{j}\left(s^{j}, a^{j}\right)\right)
$$

The agent at junction $j$ follows the update rule: Let $Q_{0}^{j}\left(s_{j}, a_{j}\right)$ be initialized for all $s_{j} \in S_{j}, a_{j} \in A$. For all $t \geq 0$ :

$$
\begin{aligned}
Q_{t+1}^{j}\left(s_{j}, a_{j}\right)=Q_{t}^{j}\left(s_{j}, a_{j}\right)+\gamma(t) & \left(c_{j}(t)+\beta \min _{b \in A} Q_{t}^{j}\left(s_{j}^{\prime}, b\right)\right. \\
& \left.-Q_{t}^{j}\left(s_{j}, a_{j}\right)\right)
\end{aligned}
$$

where $s_{j}$ and $s_{j}^{\prime}$ refer to the segregated queue length vectors at junction $j$ at times $t$ and $t+1$, respectively, after taking action $a_{j}$ at time $t$. The step sizes $\gamma(t), t \geq 0$, must satisfy the following standard stochastic approximation conditions:

$$
\gamma(t)>0, \quad \sum_{t=0}^{\infty} \gamma(t)=\infty, \quad \sum_{t=0}^{\infty} \gamma^{2}(t)<\infty
$$

The exploration strategies used are the $\epsilon$-greedy and Upper Confidence Bound (UCB) algorithms. The $\epsilon$-greedy algorithm, in a given state $s$, chooses the action $a=\arg \min _{a \in A} Q(s, a)$ with probability $1-\epsilon$, and chooses a random action (uniformly) from $A$ with probability $\epsilon$. One may keep $\epsilon$ fixed, or gradually decay it from an initial value of 1 towards 0, often using an exponential decay rate.
For the UCB exploration strategy, an action is chosen to balance exploitation and exploration. Since this is a cost-minimization problem, this is equivalent to finding the action that maximizes the negative Q-value (exploitation) plus an exploration bonus. The exploration bonus term is inversely proportional to the number of times that action has been chosen in that state. The action is selected by:

$$
a=\arg \max _{c \in A}\left[-Q_{t}^{j}\left(s_{j}, c\right)+\frac{\ln R_{s_{j}}(t)}{R_{s_{j}, c}(t)}\right]
$$

where $R_{s_{j}}(t)$ denotes the number of times state $s_{j}$ has been visited up to time $t$, and $R_{s_{j}, c}(t)$ denotes the number of times action $c$ has been chosen in state $s_{j}$ up to time $t$.
These two exploration strategies help ensure that all state-action pairs are visited and updated infinitely often, which is a necessary condition for convergence.

### 2.3 Example Simple Stochastic Modelling of a 3 junction traffic network

We begin with a basic three-junction network where all junctions are interconnected. There are three distinct entry points to the network, one at each junction. Cars are assumed to enter the network according to a Poisson distribution.
It should be noted that for each junction, the incoming lanes are numbered relative to the junction itself in a clockwise manner. At any time $t$, we assume the following equations hold:
For lanes fed by external sources:

$$
N_{j}^{i}=n_{j}^{i}+I_{j}
$$

where $N_{j}^{i}$ represents the current number of cars in the $j$-th junction's $i$-th lane. The term $n_{j}^{i}$ represents the number of cars in that same lane just before the last phase change at junction $j$. The term $I_{j}$ represents the number of cars arriving from the outside (the external source) at a Poisson rate towards junction $j$. In this particular diagram, the lane numbered '1' at each junction is the external-facing lane from which cars enter the network. Thus, $N_{j}^{1}$ is the lane inwards to the junction from the outside.
For lanes fed by other junctions (internal lanes):

$$
N_{j}^{i}=n_{j}^{i}+x_{k}^{l}
$$

where $N_{j}^{i}$ and $n_{j}^{i}$ have the same meaning as before. However, $x_{k}^{l}$ refers to the number of cars in the $k$-th junction's $l$-th outgoing lane (which feeds lane $i$ of junction $j$ ).
For each external source $I_{j}$, cars arrive at an average rate $r_{j}$. We assume the number of cars $k$ arriving in a time interval $\Delta t$ follows a Poisson distribution with parameter $\lambda=r_{j} \Delta t$.

$$
P\left(I_{j}(\Delta t)=k\right)=\frac{\left(r_{j} \Delta t\right)^{k} e^{-r_{j} \Delta t}}{k!}
$$

![](https://cdn.mathpix.com/cropped/6c9c2e67-ff1e-4e93-bc26-c130f700cb50-05.jpg?height=966&width=1111&top_left_y=244&top_left_x=505)
Figure 1: A schematic example of a 3 junction traffic network each connected to each other. The junctions are denoted as $J i$ and the road attached to each junction is written in red. Each road is a 2 way road.

All roads are assumed to have a finite capacity, $K_{j}^{i}$ :

$$
0 \leq N_{j}^{i} \leq K_{j}^{i}
$$

We also assume non-negativity for all counts: $n_{j}^{i} \geq 0, I_{j} \geq 0$, and $x_{k}^{l} \geq 0$. Finally, we assume that all cars travel at a constant speed, $v$.
The number of cars departing from an outgoing lane, $x_{j}^{i}$, depends on the junction index $j$, the current phase, and the time $T_{g}$ for which that phase is active. If $\mu_{j}^{i}$ is the saturation flow rate (service rate) for lane $i$ at junction $j$, the number of departing cars can be expressed as an integral of this flow over the green time, constrained by the queue length. A simplified model is:

$$
x_{j}^{i}=\int_{t}^{t+T_{g}} \mu_{j}^{i} \cdot \mathbf{1}\left[N_{j}^{i}(\tau)>0\right] \cdot \mathbf{1}\left[\text { Phase }_{i} \text { is green }\right] d \tau
$$

where $\mathbf{1}[\cdot]$ is the indicator function, ensuring cars only flow when the lane is green and the queue is not empty.

![](https://cdn.mathpix.com/cropped/6c9c2e67-ff1e-4e93-bc26-c130f700cb50-05.jpg?height=127&width=937&top_left_y=2077&top_left_x=593)
Figure 2: A single phase cycle for a junction $j$, showing the green time for each phase (e.g., $t_{j}^{1}, t_{j}^{2}, t_{j}^{3}$ ).

In the Q-learning algorithm, the Q-values $Q_{t}$ are updated each time a full phase cycle is completed. We will first analyze an incoming lane of junction 1 that is fed by an external source (e.g., lane 1). At time $t$, the queue is $N_{1}^{1}(t)=n_{1}^{1}$. At the end of the full cycle $T_{c}=t_{1}^{1}+t_{1}^{2}+t_{1}^{3}$, the queue at time $t+T_{c}$ is $N_{1}^{1}\left(t+T_{c}\right)=n_{1}^{1}+I_{1}$, where $I_{1}$ is the number of arrivals.

Over this cycle, the expected queue length for this lane (which is green only during $t_{1}^{1}$ ) can be modeled. The expected number of arrivals during the red phases $\left(t_{1}^{2}+t_{1}^{3}\right)$ is $r_{1}\left(t_{1}^{2}+t_{1}^{3}\right)$, and the expected number of departures during the green phase $\left(t_{1}^{1}\right)$ is $v t_{1}^{1}$ (assuming a constant service rate $v$ and a non-empty queue). Thus, the change in expected queue length is:

$$
E\left[\Delta N_{1}^{1}\right]=E\left[N_{1}^{1}\left(t+T_{c}\right)\right]-N_{1}^{1}(t) \approx r_{1}\left(t_{1}^{2}+t_{1}^{3}\right)-v t_{1}^{1}
$$

Here, we assume the expected value remains non-negative. If $r_{1}\left(t_{1}^{2}+t_{1}^{3}\right)-v t_{1}^{1}>0$, congestion will tend to increase, and if it is negative, congestion will tend to decrease.
Now, let us consider an incoming lane at junction 1 that is fed by another junction (e.g., lane $2, N_{1}^{2}$ ). Its queue evolution depends on the outflow from neighboring junctions (e.g., from junction 2, lanes 1 and 2, during their green phases $t_{2}^{1}$ and $t_{2}^{2}$ ) and its own outflow (during its green phase $t_{1}^{2}$ ). The expected queue length at the end of the cycle can be approximated as:

$$
\begin{aligned}
E\left[N_{1}^{2}\left(t+T_{c}\right)\right] \approx n_{1}^{2} & +\alpha_{2,1} P\left(N_{2}^{1}>0\right) v t_{2}^{1} \\
& +\alpha_{2,2} P\left(N_{2}^{2}>0\right) v t_{2}^{2}-v t_{1}^{2}
\end{aligned}
$$

where $n_{1}^{2}=N_{1}^{2}(t), \alpha_{k, i}$ is the proportion of traffic from lane $i$ of junction $k$ that turns into lane 2 of junction 1 , and the term $P\left(N_{k}^{i}>0\right) v t_{k}^{i}$ approximates the expected number of cars arriving from the upstream junction's green phase.

A similar expression occurs for all other lane types. Here, we can see that the probability of a car from an incoming lane $i$ turning to an outgoing lane $k$ at junction $j$ is given by $\alpha_{i k}^{j}$. Thus, the sum of probabilities for a car in lane $i$ at junction $j$ to move to *any* of the possible outgoing lanes $k$ must be 1 . Effectively, this means:

$$
\sum_{k} \alpha_{i k}^{j}=1
$$

where the sum is over all valid outgoing lanes $k$ for an incoming lane $i$.
Now, in any one of the junctions (say, junction 1), we can evaluate the expected cost. Assuming a three-junction neighborhood where the cost is the sum of all queue lengths, $N_{j}=\sum_{i} N_{j}^{i}$, we have:

$$
E\left[c_{1}(t)\right]=\frac{1}{\left|N_{1}\right|} E\left[\sum_{j \in N_{1}} \sum_{i=1}^{L_{j}} N_{j}^{i}\right]
$$

Assuming $\left|N_{1}\right|=3$ (all junctions) and that the cost is the same for all junctions, we find:

$$
E\left[c_{1}(t)\right]=\frac{1}{3} E\left[\sum_{j=1}^{3} \sum_{i=1}^{L_{j}} N_{j}^{i}\right]
$$

This can be further expanded by substituting the expected change for each lane, similar to the equations above. If we let $\bar{n}=\sum_{j=1}^{3} \sum_{i=1}^{L_{j}} n_{j}^{i}$ be the total base queue length, the expected cost becomes:

$$
\begin{aligned}
E\left[c_{1}(t)\right]=\frac{1}{3}[\bar{n} & +\left(r_{1}-v\right) t_{1}^{1}+\alpha_{13}^{2} P\left(N_{2}^{1}>0\right) v t_{2}^{1}+\alpha_{23}^{2} P\left(N_{2}^{2}>0\right) v t_{2}^{2} \\
& +\left(r_{1}-v\right) t_{1}^{2}+\alpha_{12}^{3} P\left(N_{3}^{1}>0\right) v t_{3}^{1}+\alpha_{32}^{3} P\left(N_{3}^{3}>0\right) v t_{3}^{3} \\
& +\left(r_{1}-v\right) t_{1}^{3}+\left(r_{2}-v\right) t_{2}^{1}+\alpha_{13}^{3} P\left(N_{3}^{1}>0\right) v t_{3}^{1}+\alpha_{23}^{3} P\left(N_{3}^{2}>0\right) v t_{3}^{2} \\
& +\left(r_{2}-v\right) t_{2}^{2}+\alpha_{32}^{1} P\left(N_{1}^{3}>0\right) v t_{1}^{3}+\alpha_{12}^{1} P\left(N_{1}^{1}>0\right) v t_{1}^{1} \\
& +\left(r_{2}-v\right) t_{2}^{3}+\left(r_{3}-v\right) t_{3}^{1}+\alpha_{13}^{1} P\left(N_{1}^{1}>0\right) v t_{1}^{1}+\alpha_{23}^{1} P\left(N_{1}^{2}>0\right) v t_{1}^{2} \\
& +\left(r_{3}-v\right) t_{3}^{2}+\alpha_{12}^{2} P\left(N_{2}^{1}>0\right) v t_{2}^{1}+\alpha_{32}^{2} P\left(N_{2}^{3}>0\right) v t_{2}^{3} \\
& \left.+\left(r_{3}-v\right) t_{3}^{3}\right]
\end{aligned}
$$

At junction 1, when phase 1 is active, we can analyze the change in cost. Let $\delta c(t)$ be the change in the expected cost $E[c(t)]$ during one cycle. Assuming all other terms in the cost equation sum to a constant $K$, the change attributable to junction 1's phase 1 is:

$$
\delta c(t) \approx \frac{1}{3}\left[K+\left(r_{1}-v\right) t_{1}^{1}+P\left(N_{1}^{1}>0\right) v t_{1}^{1}\right]
$$

We do not know the sign of $K$, but we can control the other two terms by adjusting $t_{1}^{1}$. We can analyze the sign of the coefficient of $t_{1}^{1}$ :

$$
\left(r_{1}-v+\alpha_{13}^{1} P\left(N_{1}^{1}>0\right) v\right)
$$

If $\left(r_{1}-v+P\left(N_{1}^{1}>0\right) v\right)<0$, then the cost is minimized by *increasing* $t_{1}^{1}$. Conversely, if this term is positive, $t_{1}^{1}$ should be decreased to minimize the cost.
Thus, each individual state-action pair $\left(s_{j}, a_{j}\right)$ (which corresponds to setting the time $t_{j}^{i}$ ) should be chosen such that this expected cost is minimized. Only then can we say the total cost will be minimized.

Now, each agent acts observing only its current local state. In this particular problem, we notice that all three agents share the exact same cost function $c(t)$. Each agent, however, controls a different set of terms (its own phase durations $t_{j}^{i}$ ) in this common cost function. The Q-value for an agent is minimized if the expected cost is minimized. Therefore, the multiple agents are implicitly making a joint action to reduce the cost among their neighbors.
Assuming a specific state where junction 1 has phase 1 active, junction 2 has phase 2 active, and junction 3 has phase 3 active, the change in $\operatorname{cost} \delta c_{1}(t)$ is a joint minimization problem. It becomes:

$$
\begin{aligned}
\delta c_{1}(t) \approx \frac{1}{3}[K+ & \left(r_{1}-v\right) t_{1}^{1}+P\left(N_{1}^{1}>0\right) v t_{1}^{1} \\
+ & \left(r_{2}-v\right) t_{2}^{2}+\alpha_{23}^{2} P\left(N_{2}^{2}>0\right) v t_{2}^{2} \\
+ & \left.\left(r_{3}-v\right) t_{3}^{3}+\alpha_{23}^{3} P\left(N_{3}^{3}>0\right) v t_{3}^{3}\right]
\end{aligned}
$$

Thus, the problem is a joint minimization over the variables $t_{1}^{1}, t_{2}^{2}$, and $t_{3}^{3}$.

## 3 General Stochastic Model

The 3-junction network in Section 2.3 provides a concrete example of the underlying stochastic process. We can now generalize this model to a network of $J$ junctions, each with an arbitrary number of lanes and phases.

Let $j \in\{1, \ldots, J\}$ be the index for a junction. Let $L_{j}$ be the number of incoming lanes at junction $j$. Let $P_{j}$ be the number of phases in the RR schedule for junction $j$. Let $t_{j}^{p}$ be the duration of phase $p \in\left\{1, \ldots, P_{j}\right\}$ at junction $j$. The total cycle time for junction $j$ is $T_{c, j}=\sum_{p=1}^{P_{j}} t_{j}^{p}$.
We can categorize the set of incoming lanes $L_{j}$ into two disjoint sets:

- $L_{j, \text { ext }}$ : The set of lanes fed by external sources (e.g., lane 1 in the 3-junction example).
- $L_{j, \text { int }}$ : The set of lanes fed by other junctions in the network.

### 3.1 Queue Evolution for External Lanes

For any lane $i \in L_{j, \text { ext }}$, let its associated phase be $p(i)$. The lane receives arrivals at an average rate $r_{i}$ and is served at a rate $\mu_{i}$ (e.g., $v$ ) during its green time $t_{j}^{p(i)}$. The expected change in queue length over one full cycle $T_{c, j}$ can be approximated as:

$$
E\left[\Delta N_{j}^{i}\right] \approx r_{i}\left(T_{c, j}-t_{j}^{p(i)}\right)-\mu_{i} P\left(N_{j}^{i}>0\right) t_{j}^{p(i)}
$$

The term $r_{i}\left(T_{c, j}-t_{j}^{p(i)}\right)$ represents the expected arrivals during the lane's "red" time (i.e., all phases other than its own). The term $\mu_{i} P\left(N_{j}^{i}>0\right) t_{j}^{p(i)}$ represents the expected departures during its green time.

### 3.2 Queue Evolution for Internal Lanes

For any lane $i \in L_{j, \text { int }}$, the arrivals depend on the departures from one or more upstream junctions. Let $U(i)$ be the set of all upstream (junction, lane) pairs $(k, l)$ that feed into lane $(j, i)$. The expected
change in queue length is:

$$
\begin{array}{r}
E\left[\Delta N_{j}^{i}\right] \approx \sum_{(k, l) \in U(i)}\left(\alpha_{l \rightarrow i}^{k} \mu_{l} P\left(N_{k}^{l}>0\right) t_{k}^{p(l)}\right) \\
-\mu_{i} P\left(N_{j}^{i}>0\right) t_{j}^{p(i)}
\end{array}
$$

Here, $\alpha_{l \rightarrow i}^{k}$ is the turning probability from lane $l$ at junction $k$ into lane $i$ at junction $j$. The summation term represents the total expected arrivals from all upstream lanes during their respective green phases $t_{k}^{p(l)}$. The second term is the expected departure from lane $i$ itself.

### 3.3 Generalized Cost Function

The expected cost for an agent $j$, which is the average queue length across its neighborhood $N_{j}$, can now be written in its general form by summing the expected queue lengths of all lanes in all neighboring junctions:

$$
E\left[c_{j}(t)\right]=\frac{1}{\left|N_{j}\right|} \sum_{k \in N_{j}} \sum_{i=1}^{L_{k}} E\left[N_{k}^{i}(t)\right]
$$

The full expansion of this cost, similar to (20), would involve substituting the queue evolution equations (24) and (25) for every lane in the neighborhood. This confirms that the cost for agent $j$ is a complex function of its own action (phase durations $\left\{t_{j}^{p}\right\}$ ) and the actions of all other agents in the network $\left\{t_{k}^{p}\right\}_{k \neq j}$ that influence its neighborhood. This explicitly frames the problem as a multi-agent coordination game where each agent $j$ seeks to find the optimal durations $\left\{t_{j}^{p}\right\}_{p=1}^{P_{j}}$ that minimize this shared, coupled cost function.

## 4 Stochastic Approximation Setting

### 4.1 Basic Stochastic Approximation Setting

The basic stochastic approximation setting starts with an iterative scheme in $\mathbb{R}^{d}$ given by:

$$
x_{n+1}=x_{n}+a(n)\left[h\left(x_{n}\right)+M_{n+1}\right], \quad n \geq 0,
$$

where $h(\cdot)$ is a function whose fixed point we are trying to find by searching over $x_{n} . M_{n+1}$ is the noise obtained in addition to our function. Generally, we only observe the noisy iterates, $h\left(x_{n}\right)+M_{n+1}$, for our stochastic approximation setting. The following four assumptions are standard for the convergence of this scheme:

(A1) The map $h: \mathbb{R}^{d} \rightarrow \mathbb{R}^{d}$ is Lipschitz, i.e.,
$$
|h(x)-h(y)| \leq L|x-y| \quad \text { for some } 0<L<\infty
$$
(A2) The step sizes $\{a(n)\}$ are positive scalars satisfying:
$$
\sum_{n} a(n)=\infty, \quad \sum_{n} a(n)^{2}<\infty
$$
(A3) $\left\{M_{n}\right\}$ is a martingale difference sequence with respect to the increasing family of $\sigma$-fields $\mathcal{F}_{n}=\sigma\left(x_{m}, M_{m}, m \leq n\right)=\sigma\left(x_{0}, M_{1}, \ldots, M_{n}\right), n \geq 0$, i.e.,
$$
E\left[M_{n+1} \mid \mathcal{F}_{n}\right]=0, \quad \text { a.s., } n \geq 0
$$
and $\left\{M_{n}\right\}$ is square integrable, satisfying:
$$
E\left[\left|M_{n+1}\right|^{2} \mid \mathcal{F}_{n}\right] \leq K\left(1+\left|x_{n}\right|^{2}\right), \quad \text { a.s., } n \geq 0
$$
for some constant $K>0$.
(A4) The iterates remain bounded, i.e.,
$$
\sup _{n}\left|x_{n}\right|<\infty, \quad \text { a.s. }
$$
All of these four assumptions are very important. It can be shown that when all these assumptions are satisfied, the iterates will asymptotically track the ODE [2].
$$
\dot{x}(t)=h(x(t)), \quad t \geq 0
$$

### 4.2 Stochastic Approximation in the Multi-Agent Setting

There are many models of stochastic approximation in the multi-agent setting. We will focus on one for now, based on [2]. It is given by the ODE:

$$
\dot{x}(t)=h(x(t))
$$

with the condition:

$$
\frac{\partial h_{i}}{\partial x_{j}}>0, \quad \forall j \neq i
$$

These are called "co-operative" ODEs, with the idea being that an increase in the $i$-th component (corresponding to some desirable quantity for the $i$-th agent) will lead to an increase in the $j$-th component as well, for $j \neq i$. Suppose the trajectories remain bounded. Then, a theorem by Hirsch (see [3]) states that for almost all initial conditions, $x(t)$ converges to an equilibrium. That is, cooperative dynamics with bounded trajectories generically guarantee convergence rather than oscillation or chaos.

### 4.3 Stochastic Approximation in the Traffic Control Setting

To analyze the multi-agent traffic system, we adopt the stochastic approximation framework, drawing analogies to the Borkar model. We define the comprehensive state vector, $\bar{Q}$, as the collection of all $Q$-values for every state-action pair across all junctions in the network. The evolution of the system's mean-field dynamics can be described by the following Ordinary Differential Equation (ODE):

$$
\dot{\bar{Q}}(t)=\bar{h}(\bar{Q}(t))
$$

where $\bar{h}$ represents the mean drift field.
The algorithm's dynamics are driven by the individual Q-learning update rule for each agent $j$. As established earlier, this update is given by:

$$
\begin{aligned}
Q_{j, t+1}\left(s_{j}, a_{j}\right) & =Q_{j, t}\left(s_{j}, a_{j}\right)+\gamma(t)\left(c_{j}(t)+\beta \min _{b \in \mathcal{A}} Q_{j, t}\left(s_{j}^{\prime}, b\right)-Q_{j, t}\left(s_{j}, a_{j}\right)\right) \\
& =(1-\gamma(t)) Q_{j, t}\left(s_{j}, a_{j}\right)+\gamma(t)\left(c_{j}(t)+\beta \min _{b \in \mathcal{A}} Q_{j, t}\left(s_{j}^{\prime}, b\right)\right)
\end{aligned}
$$

This form illustrates that the new $Q$-value is a convex combination of the previous value and the current target value.

To frame this as a standard stochastic approximation, we must decompose the update into its deterministic drift and stochastic noise components. Let $F_{j, t}(\bar{Q})$ represent the stochastic update term:

$$
F_{j, t}(\bar{Q})=c_{j}(t)+\beta \min _{b \in \mathcal{A}} Q_{j, t}\left(s_{j}^{\prime}, b\right)-Q_{j, t}\left(s_{j}, a_{j}\right)
$$

We define the mean drift $h_{j}(\bar{Q})$ as the conditional expectation of this term, given the history (filtration) $\mathcal{F}_{t}$, which includes the current state $\bar{Q}_{t}$ :

$$
h_{j}\left(\bar{Q}_{t}\right)=\mathbb{E}\left[F_{j, t}(\bar{Q}) \mid \mathcal{F}_{t}\right]
$$

By adding and subtracting this mean drift term inside the update rule (37), we get:

$$
\begin{aligned}
Q_{j, t+1}\left(s_{j}, a_{j}\right)=Q_{j, t}\left(s_{j}, a_{j}\right) & +\gamma(t) h_{j}\left(\bar{Q}_{t}\right) \\
& +\gamma(t)\left(F_{j, t}(\bar{Q})-h_{j}\left(\bar{Q}_{t}\right)\right)
\end{aligned}
$$

This formulation clearly separates the update into two parts:

1. Drift Term: $h_{j}\left(\bar{Q}_{t}\right)$, which corresponds to the vector field $\bar{h}$ in the ODE.
2. Noise Term: $M_{t+1}=F_{j, t}(\bar{Q})-h_{j}\left(\bar{Q}_{t}\right)$. This term is a martingale difference sequence by construction, as $\mathbb{E}\left[M_{t+1} \mid \mathcal{F}_{t}\right]=0$.

Based on the convergence theorems for stochastic approximation ([5]), the algorithm $\bar{Q}_{t}$ is guaranteed to converge to the set of stable fixed points of the ODE $(\dot{\bar{Q}}=\bar{h}(\bar{Q}))$, provided the standard conditions hold: (i) the step sizes satisfy $\sum_{t=0}^{\infty} \gamma(t)=\infty$ and $\sum_{t=0}^{\infty} \gamma(t)^{2}<\infty$, (ii) the noise $M_{t+1}=$ $F_{j, t}(\bar{Q})-h_{j}\left(\bar{Q}_{t}\right)$ is a martingale difference sequence (as shown above), (iii) the iterates $\left\{\bar{Q}_{t}\right\}$ remain bounded almost surely, and (iv) the mean $\operatorname{drift} \bar{h}(\cdot)$ is Lipschitz continuous.

## 5 Convergence Proof

### 5.1 Value Iteration

The basic value iteration method as a vector method is given by:

$$
F \bar{J}=\bar{c}+\beta P \bar{J}
$$

where

$$
\begin{aligned}
& P=\left[\begin{array}{ccc}
p_{11} & p_{12} & \cdots \\
p_{21} & p_{22} & \cdots \\
\vdots & \vdots & \ddots
\end{array}\right] \\
& \bar{c}=\left[\begin{array}{c}
\sum_{j \in S} P_{1 j} c_{1 j}(t) \\
\sum_{j \in S} P_{2 j} c_{2 j}(t) \\
\vdots
\end{array}\right]
\end{aligned}
$$

### 5.2 Asynchronous Value Iteration

The Asynchronous version of the value iteration method says that

$$
J_{k+1}(i)= \begin{cases}\left(T J_{k}\right)(i), & \text { if } i=i_{k} \\ J_{k}(i), & \text { otherwise }\end{cases}
$$

where for $\beta<1$

$$
(T J)(i)=\min _{u \in \mathcal{U}(i)} \sum_{j=0}^{n} p_{i j}(u)(g(i, u, j)+\beta J(j))
$$

It can be proven that this method will converge as long as all states are visited infinite times [1].

### 5.3 Stochastic Approximation Modification

A slightly different stochastic approximation method:

$$
x_{i}(t+1)=x_{i}(t)+\gamma_{i}(t)\left(F_{i}(x(t))-x_{i}(t)+w_{i}(t)\right)
$$

where $x=\left\{x_{1}, x_{2}, \ldots, x_{n}\right\} \in \mathbb{R}^{n}$ and $F=\left\{F_{1}, F_{2}, \ldots, F_{n}\right\}$ are mappings from $\mathbb{R}^{n}$ to $\mathbb{R}$ and $w_{i}$ is a small random noise term. This algorithm is also seen to converge [6].
A slight modification to the Lipschitz assumption is given by

$$
\left\|F(x)-x^{*}\right\|_{v} \leq \beta\left\|x-x^{*}\right\|_{v}
$$

### 5.4 Q-Learning Convergence Proof

For value iteration, the T operator is given by

$$
T_{i}(V)=\min _{u \in U(i)} E\left[c_{i u}\right]+\beta \sum_{j \in S} \rho_{i j}(u) V_{j}
$$

The Q-learning method is based on a modification of the Bellman equation $V^{*}=T\left(V^{*}\right)$.
Let $P=\{(i, u) \mid i \in S, u \in U(i)\}$ be the set of all state-action pairs and let $n$ be its cardinality.
Let after $t$ iterations, the vector $Q(t) \in \mathbb{R}^{n}$, with components $Q_{i u}(t),(i, u) \in P$ be updated according to the formula:

$$
Q_{i u}(t+1)=Q_{i u}(t)+\gamma_{i u}(t)\left[c_{i u}+\beta \min _{v \in U(s(i, u))} Q_{s(i, u), v}(t)-Q_{i u}(t)\right]
$$

We now argue that this equation has the form of (46). Let $F$ be the mapping defined from $\mathbb{R}^{n}$ onto itself with components $F_{i u}$ defined by

$$
F_{i u}(Q)=E\left[c_{i u}\right]+\beta E\left[\min _{v \in U(s(i, u))} Q_{s(i, u), v}\right]
$$

and

$$
E\left[\min _{v \in U(s(i, u))} Q_{s(i, u), v}\right]=\sum_{j \in S} p_{i j}(u) \min _{v \in U(j)} Q_{j v}
$$

In view of (51), (50), the Q-learning update can be written as

$$
Q_{i u}(t+1)=Q_{i u}(t)+\gamma_{i u}(t)\left(F_{i u}(Q(t))-Q_{i u}(t)+w_{i u}(t)\right)
$$

where

$$
\begin{aligned}
w_{i u}(t)=c_{i u}-E\left[c_{i u}\right] & +\min _{v \in U(s(i, u))} Q(s(i, u), v)(t) \\
& -E\left[\min _{v \in U(s(i, u))} Q(s(i, u), v)(t) \mid \mathcal{F}(t)\right]
\end{aligned}
$$

The expectation in the expression $E\left(\min _{v \in U(s(i, u))} Q_{(s(i, u), v)}(t) \mid \mathcal{F}(t)\right)$ is with respect to $s(i, u)$.
The vector form of $F(\bar{Q})$, where $n_{s}$ is the number of states and $n_{a}$ is the number of actions, can be written as:

$$
\left[\begin{array}{c}
F_{1, a_{1}}(Q) \\
F_{1, a_{2}}(Q) \\
\vdots \\
F_{n_{s}, a_{n_{a}}}(Q)
\end{array}\right]=\left[\begin{array}{c}
E\left[c_{1, a_{1}}\right] \\
E\left[c_{1, a_{2}}\right] \\
\vdots \\
E\left[c_{n_{s}, a_{n_{a}}}\right]
\end{array}\right]+\beta\left[\begin{array}{c}
\sum_{j \in S} p_{1 j}\left(a_{1}\right) \min _{v \in U(j)} Q_{j v} \\
\sum_{j \in S} p_{1 j}\left(a_{2}\right) \min _{v \in U(j)} Q_{j v} \\
\vdots \\
\sum_{j \in S} p_{n_{s}, j}\left(a_{n_{a}}\right) \min _{v \in U(j)} Q_{j v}
\end{array}\right]
$$

which in matrix notation becomes $\bar{F}(\bar{Q})=E[\bar{c}]+\beta P \bar{m}$, where

$$
P=\left[\begin{array}{cccc}
P_{11}\left(a_{1}\right) & P_{12}\left(a_{1}\right) & \cdots & P_{1 n_{s}}\left(a_{1}\right) \\
P_{11}\left(a_{2}\right) & P_{12}\left(a_{2}\right) & \cdots & P_{1 n_{s}}\left(a_{2}\right) \\
\vdots & \vdots & \ddots & \vdots
\end{array}\right]
$$

and $\bar{m}=\left[\min _{v \in U(1)} Q_{1 v}, \min _{v \in U(2)} Q_{2 v}, \ldots, \min _{v \in U\left(n_{s}\right)} Q_{n_{s}, v}\right]^{T}$.
Following [6], taking conditional variance on both sides of (53), we find that

$$
E\left[\left\|w_{i u}(t)\right\|^{2} \mid \mathcal{F}(t)\right] \leq \operatorname{Var}\left(c_{i u}\right)+\max _{j \in S} \max _{v \in U(j)} Q_{j v}^{2}(t)
$$

For discounted problems $(\beta<1)$, (50) yields [6]:

$$
\left|F_{i u}(Q)-F_{i u}\left(Q^{\prime}\right)\right| \leq \beta \max _{j \in S, v \in U(j)}\left|Q_{j v}-Q_{j v}^{\prime}\right|, \quad \forall Q, Q^{\prime}
$$

### 5.5 Multi-agent Q-Learning Proof

- First we frame the multi-agent Q-learning problem as a vector update for a single state for the entire system.
- Then, we try to frame the problem as a large vector update over all states.
- Finally, we will state the problem as an asynchronous update of the large vector and show that it also satisfies our criteria for convergence.

### 5.5.1 Single State update for the system

We can think of our system as a network of nodes connected to each other. Thus, our system can be represented as a graph $G=(V, E)$, where $V$ is the set of $N$ junctions and $E$ is the set of roads connecting them. Let $\tilde{A} \in \mathbb{R}^{N \times N}$ denote the adjacency matrix with self-loops, where $\tilde{A}_{i j}=1$ if junctions $i$ and $j$ are neighbors (i.e., share a road) or if $i=j$, and $\tilde{A}_{i j}=0$ otherwise. Let $\tilde{D}=\operatorname{diag}\left(\left|N_{1}\right|, \ldots,\left|N_{N}\right|\right)$ be the degree matrix, where $\left|N_{j}\right|=\sum_{k} \tilde{A}_{j k}$ is the number of junctions in the neighborhood of $j$ (including $j$ itself). The matrix $\tilde{D}^{-1} \tilde{A}$ then computes the average over each agent's neighborhood, consistent with the cost definition in (2).
Define the vector of raw total queue lengths at each junction as:

$$
\bar{\ell}(t)=\left[\begin{array}{c}
\sum_{i=1}^{L_{1}} q_{i}^{1}(t+1) \\
\sum_{i=1}^{L_{2}} q_{i}^{2}(t+1) \\
\vdots \\
\sum_{i=1}^{L_{N}} q_{i}^{N}(t+1)
\end{array}\right]
$$

The cost vector for all agents can then be written as:

$$
\bar{c}(t)=\tilde{D}^{-1} \tilde{A} \bar{\ell}(t)
$$

which recovers $c_{j}(t)=\frac{1}{\left|N_{j}\right|} \sum_{k \in N_{j}} \sum_{i=1}^{L_{k}} q_{i}^{k}(t+1)$ for each component.
At a given time step, suppose each agent $j$ is in state $s^{j}$ and takes action $a^{j}$. The full Q-learning update for the entire system can be written in vector form as:

$$
\left[\begin{array}{c}
Q_{1, t+1}\left(s^{1}, a^{1}\right) \\
Q_{2, t+1}\left(s^{2}, a^{2}\right) \\
\vdots \\
Q_{N, t+1}\left(s^{N}, a^{N}\right)
\end{array}\right]=\left[\begin{array}{c}
Q_{1, t}\left(s^{1}, a^{1}\right) \\
Q_{2, t}\left(s^{2}, a^{2}\right) \\
\vdots \\
Q_{N, t}\left(s^{N}, a^{N}\right)
\end{array}\right]+\gamma(t)\left(\tilde{D^{-1}} \tilde{A} \bar{\ell}(t)+\beta\left[\begin{array}{c}
\min _{b} Q_{1, t}\left(s^{1^{\prime}}, b\right) \\
\min _{b} Q_{2, t}\left(s^{2^{\prime}}, b\right) \\
\vdots \\
\min _{b} Q_{N, t}\left(s^{N^{\prime}}, b\right)
\end{array}\right]-\left[\begin{array}{c}
Q_{1, t}\left(s^{1}, a^{1}\right) \\
Q_{2, t}\left(s^{2}, a^{2}\right) \\
\vdots \\
Q_{N, t}\left(s^{N}, a^{N}\right)
\end{array}\right]\right)
$$

In compact notation:

$$
\bar{Q}_{t+1}=\bar{Q}_{t}+\gamma(t)\left(\tilde{D}^{-1} \tilde{A} \bar{\ell}(t)+\beta \bar{m}(t)-\bar{Q}_{t}\right)
$$

where $\bar{Q}_{t} \quad=\quad\left[Q_{1, t}\left(s^{1}, a^{1}\right), \ldots, Q_{N, t}\left(s^{N}, a^{N}\right)\right]^{T} \quad$ and $\quad \bar{m}(t) \quad=$ $\left[\min _{b} Q_{1, t}\left(s^{1^{\prime}}, b\right), \ldots, \min _{b} Q_{N, t}\left(s^{N^{\prime}}, b\right)\right]^{T}$.

### 5.5.2 Update over all agents, states, actions

We define an analogous set named $P 1=\left\{\left(i, s_{i}, a_{i}\right) \mid i \in J, s_{i} \in S_{i}, a_{i} \in A_{i}\right\}$ with cardinality $n 1$. Thus, the large vector is of the form $Q(t) \in \mathbb{R}^{n 1}$ where $Q_{i, s_{i}, a_{i}}(t)$ update is of the form (6).

- This can also be brought to the form of (46) by adding and subtracting the expectation term.
- Thus, we can write,
$$
Q_{j, s_{j}, a_{j}}(t+1)=Q_{j, s_{j}, a_{j}}(t)+\gamma(t)\left(F_{j, s_{j}, a_{j}}(Q)-Q_{j, s_{j}, a_{j}}(t)+w_{j, s_{j}, a_{j}}(t)\right)
$$
where,
$$
F_{j, s_{j}, a_{j}}(Q)=E\left[c_{j, s_{j}, a_{j}}\right]+\beta E\left[\min _{v \in U\left(s\left(j, s_{j}, a_{j}\right)\right)} Q_{s\left(j, s_{j}, a_{j}\right), v}\right]
$$
and here,
$$
E\left[\min _{v \in U\left(s\left(j, s_{j}, a_{j}\right)\right)} Q_{s\left(j, s_{j}, a_{j}\right), v}\right]=\sum_{s_{j}^{\prime} \in S_{j}} P_{j, s_{j}, s_{j}^{\prime}}\left(u_{j}\right) \min _{v \in U\left(s_{j}^{\prime}\right)} Q_{j, s_{j}^{\prime}, v}
$$

Also, the term $w_{j, s_{j}, a_{j}}$ can be written as:

$$
\begin{aligned}
w_{j, s_{j}, a_{j}}=c_{j, s_{j}, a_{j}} & +\beta \min _{v \in U\left(s\left(j, s_{j}, a_{j}\right)\right)} Q_{s\left(j, s_{j}, a_{j}\right), v} \\
& -\left(E\left[c_{j, s_{j}, a_{j}}\right]+\beta E\left[\min _{v \in U\left(s\left(j, s_{j}, a_{j}\right)\right)} Q_{s\left(j, s_{j}, a_{j}\right), v} \mid \mathcal{F}(t)\right]\right)
\end{aligned}
$$

where

$$
\mathcal{F}(t)=\left\{Q_{j, s_{j}, a_{j}}(0), c_{j, s_{j}, a_{j}}(t) \forall j \in J, \forall s_{j} \in S_{j}, \forall a_{j} \in A_{j}, \forall t \in T\right\}
$$

### 5.5.3 Vector update forms

The component-wise update established in (62)-(65) can also be expressed in an expanded matrix form:

$$
\left[\begin{array}{c}
F\left(Q_{t+1}\left(1_{1}, a_{1}^{1}\right)\right) \\
F\left(Q_{t+1}\left(2_{1}, a_{1}^{2}\right)\right) \\
\vdots \\
F\left(Q_{t+1}\left(1_{1}, a_{2}^{1}\right)\right) \\
F\left(Q_{t+1}\left(2_{1}, a_{2}^{2}\right)\right) \\
\vdots
\end{array}\right]=\left[\begin{array}{c}
E\left[c_{\text {agent } 1}(t)\right] \\
E\left[c_{\text {agent } 2}(t)\right] \\
\vdots
\end{array}\right]+\beta\left[\begin{array}{c}
E\left[\min _{v \in U\left(s\left(1_{1}, a_{1}^{1}\right)\right)} Q_{s\left(1_{1}, a_{1}^{1}\right), v}(t)\right] \\
E\left[\min _{v \in U\left(s\left(2_{1}, a_{1}^{2}\right)\right)} Q_{s\left(2_{1}, a_{1}^{2}\right), v}(t)\right] \\
\vdots
\end{array}\right]
$$

The last Expectation term can be written as:

$$
\begin{gathered}
{\left[\begin{array}{c}
E\left[\min _{v \in U\left(s\left(1_{1}, a_{1}^{1}\right)\right)} Q_{s\left(1_{1}, a_{1}^{1}\right), v}(t)\right] \\
E\left[\min _{v \in U\left(s\left(2_{1}, a_{1}^{2}\right)\right)} Q_{s\left(2_{1}, a_{1}^{2}\right), v}(t)\right] \\
\vdots
\end{array}\right]=} \\
{\left[\begin{array}{cccccc}
P_{1,1_{1}}\left(a_{1}^{1}\right) & 0 & \cdots & P_{1_{1}, 1_{2}}\left(a_{1}^{1}\right) & 0 & \cdots \\
0 & P_{2_{1}, 2_{1}}\left(a_{1}^{2}\right) & \cdots & 0 & P_{2_{1}, 2_{2}}\left(a_{1}^{2}\right) & \cdots \\
\vdots & \vdots & \ddots & \vdots & \vdots & \ddots
\end{array}\right]\left[\begin{array}{c}
\min _{v \in U\left(s\left(1_{1}, a_{1}^{1}\right)\right)} Q \\
\min _{v \in U\left(s\left(2_{1}, a_{1}^{2}\right)\right)} Q \\
\vdots \\
\min _{v \in U\left(s\left(1_{1}, a_{2}^{1}\right)\right)} Q \\
\vdots
\end{array}\right]}
\end{gathered}
$$

### 5.6 Vector Update Lipschitz

Thus, the vector update equation can be written in the form of:

$$
\bar{Q}^{t+1}=\bar{Q}^{t}+\gamma\left(\bar{F}\left(\bar{Q}^{t}\right)-\bar{Q}^{t}+\bar{w}^{t}\right)
$$

where,

$$
\bar{F}\left(\bar{Q}^{t}\right)=E\left(\bar{c}^{t}\right)+\beta \bar{P}\left(\bar{Q}_{n_{s}}^{\prime t}\right)
$$

Thus,

$$
\bar{F}(\bar{Q})-\bar{F}\left(\bar{Q}^{\prime}\right)=\beta P\left(\bar{Q}_{n_{s}}-\bar{Q}^{\prime}{ }_{n_{s}}\right)
$$

Taking $\infty$-norm on both sides, we get,

$$
\left\|\bar{F}(\bar{Q})-\bar{F}\left(\bar{Q}^{\prime}\right)\right\|_{\infty} \leq \beta\left\|\bar{Q}-\bar{Q}^{\prime}\right\|_{\infty}
$$

since,

$$
\|P\|_{\infty} \leq 1
$$

This shows that the $F$ vector operator is Lipschitz, and hence, the operation is a contraction since $\beta<1$. Now, for the Asynchronous update.

### 5.7 Asynchronous Update

Now, the update term will be over a certain component of the state vector with a certain action, and we will show that the contraction property still holds in the asynchronous setting.

For a certain agent $j$, at a state $s_{j}$, with action $a_{j}$, we bound the difference of the $F$ operator evaluated at two different Q -vectors $\bar{Q}$ and $\bar{Q}^{\prime}$ :

$$
\begin{aligned}
& \left|\bar{F}(\bar{Q})_{j, s_{j}, a_{j}}-\bar{F}\left(\bar{Q}^{\prime}\right)_{j, s_{j}, a_{j}}\right| \\
& =\beta\left|E\left[\min _{b} Q_{j}\left(s_{j}^{\prime}, b\right)-\min _{b} Q_{j}^{\prime}\left(s_{j}^{\prime}, b\right)\right]\right| \\
& \leq \beta E\left[\left|\min _{b} Q_{j}\left(s_{j}^{\prime}, b\right)-\min _{b} Q_{j}^{\prime}\left(s_{j}^{\prime}, b\right)\right|\right] \\
& \leq \beta E\left[\max _{b \in U\left(s_{j}^{\prime}\right)}\left|Q_{j}\left(s_{j}^{\prime}, b\right)-Q_{j}^{\prime}\left(s_{j}^{\prime}, b\right)\right|\right] \\
& \leq \beta \max _{j \in J} \max _{s_{j}^{\prime} \in S_{j}} \max _{b \in U\left(s_{j}^{\prime}\right)}\left|Q_{j}\left(s_{j}^{\prime}, b\right)-Q_{j}^{\prime}\left(s_{j}^{\prime}, b\right)\right| \\
& =\beta\left\|\bar{Q}-\bar{Q}^{\prime}\right\|_{\infty}
\end{aligned}
$$

where the third inequality uses the fact that for any vectors $u, v:\left|\min _{b} u_{b}-\min _{b} v_{b}\right| \leq \max _{b}\left|u_{b}-v_{b}\right|$.
This is similar to the form used in (57), confirming that the component-wise operator $\bar{F}_{j, s_{j}, a_{j}}$ is a contraction in the infinity norm with modulus $\beta<1$.

Next, we verify the noise conditions. The noise term $w_{j, s_{j}, a_{j}}(t)$ defined in (65) satisfies:

$$
E\left[w_{j, s_{j}, a_{j}}(t) \mid \mathcal{F}(t)\right]=0
$$

by construction, since it is the difference between a random variable and its conditional expectation.
For the second moment, taking conditional expectation on both sides of (65), we obtain:

$$
E\left[\left\|w_{j, s_{j}, a_{j}}(t)\right\|^{2} \mid \mathcal{F}(t)\right] \leq \operatorname{Var}\left(c_{j, s_{j}, a_{j}}\right)+\max _{j \in J} \max _{s_{j} \in S_{j}} \max _{v \in U\left(s_{j}\right)} Q_{j, s_{j}, v}^{2}(t)
$$

which satisfies the square integrability condition of the form $E\left[\|w\|^{2} \mid \mathcal{F}(t)\right] \leq K\left(1+\left\|\bar{Q}_{t}\right\|^{2}\right)$ required by assumption (A3) in Section 4.1.
Since $\beta<1$, the mapping $\bar{F}$ is a contraction with a unique fixed point $\bar{Q}^{*}$. Following [6], the contraction property together with the variance bound (76) guarantees the iterates remain bounded almost surely (satisfying assumption (A4)). Combined with the assumption that all state-action pairs are visited infinitely often with step sizes satisfying (8), all conditions of the stochastic approximation convergence theorem are met. Hence, the multi-agent Q-learning algorithm converges to the unique fixed point $\bar{Q}^{*}$ almost surely.

## References

[1] Dimitri P. Bertsekas and John N. Tsitsiklis. Neuro-dynamic programming., volume 3 of Optimization and neural computation series. Athena Scientific, 1996.
[2] Vivek S. Borkar. Stochastic approximation: A dynamical systems viewpoint. 2008.
[3] Morris W. Hirsch. Systems of differential equations that are competitive or cooperative ii: Convergence almost everywhere. SIAM J. Math. Anal., 16(3):423-439, May 1985.
[4] Prabuchandran K.J., Hemanth Kumar A.N, and Shalabh Bhatnagar. Multi-agent reinforcement learning for traffic signal control. In 17th International IEEE Conference on Intelligent Transportation Systems (ITSC), pages 2529-2534, 2014.

[5] Harold J. Kushner and Dean S. Clark. Stochastic approximation methods for constrained and unconstrained systems. Applied Mathematical Sciences, 26. Springer-Verlag, New York, New York ;, 1st ed. 1978. edition, 1978.
[6] John N. Tsitsiklis. Asynchronous stochastic approximation and q-learning. Machine Learning, 16(3):185-202, sep 1994.
