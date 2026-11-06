# GuideLight: "Industrial Solutions" Guidance for More Practical Traffic Signal Control Agents 

Haoyuan Jiang ${ }^{1 \dagger}$, Xuantang Xiong ${ }^{2 \dagger}$, Ziyue Li ${ }^{3 \dagger *}$, Hangyu Mao ${ }^{4}$, Guanghu Sui ${ }^{4}$, Jingqing Ruan ${ }^{2}$, Yuheng Cheng ${ }^{2}$, Hua Wei ${ }^{5}$, Wolfgang Ketter ${ }^{3}$, Rui Zhao ${ }^{4}$;


#### Abstract

Currently, traffic signal control (TSC) methods based on reinforcement learning (RL) have proven superior to traditional methods. However, most RL methods face difficulties when applied in the real world due to three factors: input, output, and the cycle-flow relation. The industry's observable input is much more limited than simulation-based RL methods. For real-world solutions, only flow can be reliably collected, whereas common RL methods need more. For the output action, most RL methods focus on acyclic control, which real-world signal controllers do not support. Most importantly, industry standards require a consistent cycle-flow relationship: nondecreasing and different response strategies for low, medium, and high-level flows, which is ignored by the RL methods. To narrow the gap between RL methods and industry standards, we innovatively propose to use industry solutions to guide the RL agent. Specifically, we design behavior cloning and curriculum learning to guide the agent to mimic and meet industry requirements and, at the same time, leverage the power of exploration and exploitation in RL for better performance. We theoretically prove that such guidance can largely decrease the sample complexity to polynomials in the horizon when searching for an optimal policy. Our rigid experiments show that our method has good cycle-flow relation and superior performance. The code is available here


## I. INTRODUCTION

Traffic signal control (TSC) is a critical chapter to maintain traffic efficiency and safety in smart sustainable mobility [1]. Recently, employing reinforcement learning (RL) to solve TSC has become a research hotspot since it does not require too much artificial priori and can improve performance significantly through the paradigm of trial and error. Despite all efforts in this field, there is no real-world deployment of an actual RL-based TSC to date. In fact, it has not yet been proven that RL is even applicable as TSC in a real-world setting. Every investigation so far has been done without considering real-world deployment requirements. In this paper, we aim for a practical RL-based traffic signal control method, considering the following industry requirements:

[^0]![](https://cdn.mathpix.com/cropped/607c22fb-ee3f-4aa7-8c7b-e7dd50ad31ae-01.jpg?height=479&width=821&top_left_y=593&top_left_x=1096)
Fig. 1: Illustration of a standard intersection and phases. A phase is standardized as a combination of two non-conflicting movements, e.g., phase A is movement 1 and 5 combined. In industry, a four-phase cycle control, i.e., $\mathrm{A} \rightarrow \mathrm{D} \rightarrow \mathrm{E} \rightarrow \mathrm{H}$, is common, representing EW-Though → EW-Left → SN-Through → SN-Left.

- R1: Input (State): The RL-based methods usually need multiple environmental observations, which are rather challenging to obtain in the real world. Specifically, they need a combination of queue length, traffic flow, wait or delay time, car position, and so on as the observation space [2], [3], [4], [5], [6], [7]. However, traffic flow is the only available and stable index in most cities. SCATS, SCOOT [8], and other traditional industrial solutions thus only use traffic flow to provide stable and good enough performance.
- R2: Output (Action): The learned RL policies do not align with the industry practice. Firstly, Fig. 1 shows how traffic signals are usually controlled with the basic concept of "phase", i.e., a combination of two non-conflicting traffic movements (more details in Sec III). As shown in Fig. 2(a1), the real-world solution is to directly determine the cycle time for each of the fixed-order four phases, e.g., A-D-E-H, and then repeat, known as "Cyclic Control". (Details in Sec III) In cyclic control, the task is to determine the phase duration for each phase of A, D, E, and H within a cycle. Thus, we can also sum up to get the whole cycle length. Cyclic control is known to be friendly and intuitive for drivers to follow. As depicted in Fig. 2(b1), almost all the RL models [4], [5], [9], [7], [10], [11], [12], [13], [14], [15], [16], [17], [18] follow an "Acyclic Control", which is still conceptual in simulation systems and not validated in real life: the action is to choose one phase from 8 available phases (with fixed 10 seconds

![](https://cdn.mathpix.com/cropped/607c22fb-ee3f-4aa7-8c7b-e7dd50ad31ae-02.jpg?height=489&width=837&top_left_y=172&top_left_x=192)
Fig. 2: The gaps between industry requirements and RL-based academic methods: Industrial requirements: (a1) they follow cyclic control, e.g., the cycle of phases A-D-E-H (details in Fig. 1), and decide the duration for each phase; (a2) The cycle time should be non-decreasing with traffic flow, encouraging stable drivers' behaviors. It also has three stages: non-peak, climbing, and peak, with different stages featuring various controlling patterns. Academic Solutions: (b1) Common RL-based methods in academia control cyclically, i.e., to choose one phase out of eight phases (A-H) for the next time interval, with each chosen phase running for a fixed interval, e.g., 10 seconds; (b2) The cycle time-traffic flow relation is also diverse and unstable, disrupting drivers negatively. Our solution is the first RL-based cyclic TSC agent, which perfectly follows the non-decreasing relations, with also clear three stages.

to release) for every 15 seconds. Thus, the resulting phase sequence can be quite random and unstable, causing drivers' confusion and even potential traffic accidents.

- R3: Cycle-Flow Relation: Most importantly, the industry requires that for each intersection: 1) the trends of the traffic flow and the cycle time should be positively synchronized, which means the cycle-flow curve shown in Fig. 2(a2) should always be non-decreasing, between the required minimal and maximal cycle time. A straightforward explanation is that as the traffic flow regulated by this phase increases, the duration required to fully clear this phase of the traffic flow will also extend. Otherwise, the start time and stop time of the unreleased vehicle will be lost; 2) moreover, the relation between the traffic flow and the cycle time should be three-stage [19]: as shown in Fig. 2(a2), both logistic model [20] and SCATS [21] show that when the flow is medium (yellow region, climbing up to the peak), cycle time should response very sensitively, and the other regions such as the purple region where the flow is reaching the traffic capacity, the cycle time change should be smooth, to avoid further delay. Mechanisms of R2 and R3 cultivate stable behaviors and response patterns from the driver to the traffic lights and avoid confusion and even potential traffic accidents. In contrast, as shown in Fig. 2(b2), the RL-based methods such as DDPG (Deep Deterministic Policy Gradients) [22], FRAP (short for Flipping and Rotation and considering All Phase configurations) [5], and MetaGAT [10], have quite unreasonable cycle-flow relations, heavily confusing the drivers.

In this paper, we present a practical RL model to tackle all three criteria above. We will use the traffic flow as state input and output cyclic phases as action so the trained RL model is campatible with industry practice. Moreover, we also aim to maintain a rigid and rule-based-like cycle-flow relation in Fig. 2 by combining the traditional solution with the RL method, to obtain a solution that meets industrial needs and has good performance at the same time. In this paper, we propose, GuidedLight, an RL-based agent guided by the "industrial solutions". Specifically, we use Behaviour Cloning (BC) to encourage the agent to learn from the teacher, e.g., SCATS, and we also let the learning process be gradual and progressive: we adopt curriculum learning [23], which teaches the agent from easy to advanced. In summary, the contributions are three-fold:

- Our GuideLight lays a significant foundation for the practical implementation of RL-based solutions to be adopted in practice. Technically, our RL framework is purely designed in a way that matches the industry standards in terms of state, action, rewards, and cycleflow relation.
- To guarantee the rigid cycle-flow relation, we innovatively propose to use industrial rule-based solutions to guide the agent via behavior cloning and curriculum learning. Moreover, we also theoretically prove that with guidance from the traditional methods, our method guarantees a polynomial sample complexity in the horizon.
- Experiments show that the proposed method not only respects the cycle-flow relations, but also achieves higher performance, thanks to the "industrial" guidance and the agent's own exploration and exploitation.

The rest of the paper is organized as follows: In Section II, we will review the traditional methods and the RL-based methods for traffic signal control; In Section III, we will give the key background information and preliminaries; Section IV will officially design the proposed "GuideLight" and specifically, Section IV-D will prove that such guidance can largely decrease the sample complexity to polynomials in the horizon when searching for an optimal policy. Section V will present the rigid experiments, Section VI discusses generalization, and Section VII will conclude.

## II. RELATED WORK

## A. Traditional methods

Traditional methods are widely used in the real world, most of them are cyclic control, which is friendly and consistent to drivers; however, they rely on strong assumptions and manually specified rules. Fixed-time control [24] is one of the earliest cycle-based methods: it configures the traffic signal plan as a fixed cycle length, which is inflexible and cannot automatically adapt its policy to the actual situation. Actuated control model [25], [26] instead used pre-defined sets of rules to decide whether to adjust the current phase.

Later on, methods with analytic solutions were proposed: Webster [27] directly calculates a cycle length using the flow ratio as input to minimize the delay time: $C=\frac{1.5 \cdot L+5}{1-Y}$ where $L$ is the loss time, and $Y$ is the sum of the critical flow ratio. Logistic method [27] uses the logistic curve to better respond to different types of traffic flow. SCATS [21] is the most used one worldwide, which does not use a mathematical model but a set of heuristic rules: it uses a set of simple algebraic expressions to describe the traffic characteristics and operating rules of the current road network. As shown in Fig. 2(a2)'s red curve, SCATS handles (1) non-peak traffic flow with "stair-like" rules, with indexes such as Min CT, Alt Min 1, Alt Min 2 to be specified, (2) climbing traffic with rapid response up to Stretch $C T$, and (3) peak traffic with a flatter curse, capped by Max $C T$. All of these traditional methods are simple and interpretable, but their assumption dependencies are relatively straightforward and inflexible. Actual situations may not conform to them, so traditional methods often cannot guarantee optimal results.

## B. RL methods.

In recent years, numerous RL-based TSC methods [28], [29] have achieved significant outcomes. As mentioned before, most RL-based methods are acyclic control, whose action is to decide which phase to choose. In [30], [12], [31], [2], a single agent is employed to manage all intersections within a given scenario. However, due to the joint of their state space or action space, these often encounter issues such as the curse of dimensionality [13] and instability [10]. A different approach is taken by [14], [4], [32], which utilizes image-based states for decentralized intersection control. [5], further proposed FRAP, a widely followed method for acyclic control. It inputs the traffic features of all eight movements, combines two non-conflicting movements into a phase (8 phases obtained in total), and uses deep Q-learning to decide which phase will be selected for the next time step. Building upon this, [9] further presents a General Plug-In (GPI) module, where any arbitrary and various intersections can be mapped into the standard one, thus having a unified state and action space for various intersections. This facilitates the co-training of large-scale scenarios.

Nonetheless, this acyclic control has quite a wide gap to real-world applications, and a major reason is the hardware: most traffic signal controllers only support cyclic phase plans. A few methods have been tried to solve it. For instance, [33] used DDPG [22] to determine each phase duration in the next cycle. Nonetheless, this method requires the total cycle time to be fixed. Alternatively, [34] uses a strategy of deciding whether to remain in the present phase or transition to the subsequent phase during each short interval. However, this approach neglects various practical constraints, such as ensuring that the discrepancy between the durations of two consecutive cycles is not excessively large. An innovative strategy is presented in [35], which modifies one phase's duration during each timestep. This approach accommodates certain constraints and allows for dynamic adjustments in both the complete cycle duration and the duration of individual phases. However, when confronted with a limited variety of observations, e.g., only flow is available and a preferred rigid cycle-flow relationship, this method may be incompetent.

## III. PRELIMINARIES

Some necessary domain information is given here.
Definition 1. Intersection is where two or more roads cross. A 4-arm intersection is shown in Fig. 1, where each arm (N, S, W, E) has entering lanes and exiting lanes.

Definition 2. Traffic Movement is defined as the direction in which a vehicle crosses from an entering lane to an exiting lane, including go-through, turn-right, and turn-left in each arm. In Fig 1, the numbers 1-8 represent the eight movements controlled by the signal (right movements are usually free).

Definition 3. Phase is a combination of two nonconflicting movements that could be released together. For instance, movements 1 and 2 conflict, thus not being able to form a phase; but movements 1 and 5 can form W-E-through phase, denoted as phase-A. In reality, not all the intersections have all four legs with all movements and phases; in that case, zero-padding will be used to mask the missing movement or phase.

Definition 4. Cyclic Control In real-world solutions like SCATS, four phases are usually controlled in a cyclic way: $A \rightarrow D \rightarrow E \rightarrow H$ and then repeat, where in each phase, the phase duration needs to be decided. The cycle time is the summation of all phase durations plus red and yellow time. Our RL method follows the four-phase cyclic control.

## IV. METHOD

Sec. IV-A will introduce the state space, action space, and reward design. Sec. IV-B introduces the network design. Sec. IV-C introduces the training based on behavior cloning and curriculum learning. Sec. IV-D will theoretically prove the improved sample complexity with horizon $H$.

## A. RL Setup

Generally, the single-agent TSC problem is formulated as a Markov decision process $\langle\mathcal{S}, \mathcal{A}, r, \gamma, \pi\rangle$. Every agent controls an intersection independently.

To perfectly match our proposed algorithm with real-world situations, the state, action, and reward are all carefully designed.

State $\mathcal{S}$ : Only traffic flow and last step action-based observations (e.g., sampled every 5 min or 15 min ) are chosen since commonly they are the only available index; Thus, the state space is continuous.

Action $\mathcal{A}$ : Instead of choosing the next phase in the acyclic control, our action is designed to directly output the phase duration for each phase in a cyclic control. Besides, there are two more constraints: the total cycle time should change smoothly and should stay within the minimal and maximal thresholds. Thus, we translate the action into 3 categories, thus being discrete actions, which are adding/cutting 5 seconds (+5s/-5s) or non-changing (0s) for each phase: such a design frees us from the computation burden of the original

![](https://cdn.mathpix.com/cropped/607c22fb-ee3f-4aa7-8c7b-e7dd50ad31ae-04.jpg?height=760&width=1715&top_left_y=181&top_left_x=204)
Fig. 3: Illustration of our proposed GuidedLight. One agent controls one intersection. (a) For each intersection, it will observe movement-level features related to traffic dynamics and then use FRAP's aggregating module to aggregate two non-conflicting movements' embeddings into one phase of traffic embedding. (b) Combining phase traffic embedding with other phase-level features, we get a wholesome embedding for a phase and then input them into LSTM and Actor-Critic. (c) Teachers such as linear controller and industrial controller SCATS are adopted, via Behavior Cloning and Curriculum Learning, to guide the agent's cycle length (CL) in mimicking the teacher's CL.

purely continuous action space, and the small change of 5s on each phase ensures the smoothness of cycle time. To consider the constraint of the total cycle time staying within the minimal and maximal thresholds, once the cycle time hits the min (max) threshold, the action of -5s (+5s) will be masked. Thus, we have:

$$
a= \begin{cases}\{+5 s,-5 s, 0 s\}, & \text { if } \mathrm{CT} \in[\text { min-threds, max-threds }] \\ \text { masked, } & \text { otherwise }\end{cases}
$$

Reward $r(s, a)$ : we define the reward based on throughput $v$ (↑, the higher the better), queue length $l(\downarrow)$, and two factors that matter in the industry, i.e., green-light utilization rate $g r$ $(\uparrow)$, and green imbalance $g i(\downarrow)$. Our reward function is the weighted sum of the four factors, i.e.,

$$
r=w_{v} \cdot v+w_{l} \cdot l+w_{g r} \cdot g r+w_{g i} \cdot g i
$$

with weights tuned and specified in Sec. V-C. Throughput $v$ is the number of vehicles passing through the intersection per unit of time. Queue length measures the length of the vehicle queue at the intersection. Greenlight utilization rate measures the portion of greenlight that is really used to release vehicles, which is inferred as follows for each phase:

$$
g r=\frac{v \times 2.5 s}{\text { phase duration }}
$$

where $v$ is the through-put of this phase and 2.5 seconds (a common setting in traffic control manual [27]) is usually the time for a vehicle to pass the intersection. Green imbalance $g i$ evaluates the standard deviation of all the phases' $g r$ :

$$
g i=\text { standard deviation }\left(\{g r\}_{\text {all phases }}\right)
$$

It is worth mentioning that in the reward, we use metrics beside traffic flow, such as queue length, the reason is: during training in the simulation, the queue length is obtainable and it is beneficial to be part of the reward to give the agent better-informed feedback, so that when being deployed in the real world, even only traffic flow is observable, but agent's action can still tend not to cause long-queue.

Optimal policy $\pi^{*}(a \mid s)$ : At each intersection $i$ and each timestep $t$ the goal of the agent is to find a policy $\pi(a \mid s)$ that maximizes the expected return $G_{t}:=\sum_{t} \mathbb{E}\left[\gamma^{t} r_{t}^{i}\right]$, where $\gamma$ is the discount factor.

$$
\pi^{*}(a \mid s)=\arg \max _{\pi} \sum_{t} \mathbb{E}\left[\gamma^{t} r_{t}^{i}\right]
$$

## B. Network design

The model is shown in Fig. 3 When deciding for $t+1$, we utilize the movement-level and the phase-level features from $t$. Then the fused feature is fed into LSTM [36] to capture long-term decision dynamics, and finally, the actorcritic network makes the action [9].

For the movement-level feature: the $i$-th intersection in the scenario, the $m$-th movement ( $m \in\{1, \ldots, 8\}$ ) observes $K$ features. In our case, $K=3$ includes only traffic dynamics, i.e., traffic flow, and two additional static indices, i.e., road capacity and indicator of whether the movement exists. For any traffic movement, we get its embedding,
where $\|, \operatorname{Sigmoid}(\cdot), M L P(\cdot)$ are concatenation, activation function, and multilayer perceptron, respectively.

$$
\boldsymbol{e}_{i, j}=\|_{k=1}^{K} \operatorname{Sigmoid}\left(M L P_{k}\left(s_{i, m, k}\right)\right),
$$

Then, we use part of FRAP to first aggregate two nonconflicting movements' embeddings into a phase embedding, and then also to embed the phase conflict information into the phase embeddings. (1) Add: FRAP adds the embedding of movements as a phase representation. For the $p$-th phase which consists of movements $j, j^{\prime}, p \in[A, B, \ldots, H]: \overline{\mathbf{e}}_{i, p}=$ $\mathbf{e}_{i, j}+\mathbf{e}_{i, j^{\prime}}$, where the two movements $j, j^{\prime} \in[1,2, \ldots, 8]$. (2) Phase-pair representation: Once obtaining the phase embedding, a phase-pair representation is constructed to capture the pairwise relations for competition: $\hat{\mathbf{e}}_{i}=\overline{\mathbf{e}}_{i, l} \| \overline{\mathbf{e}}_{i, l^{\prime}}$. (3) Phase competition: To avoid phase conflict, pairwise competition scores [5] are learned as a competition mask, denoted as $\boldsymbol{\Omega}$. Thus, the phase-pair representations $\hat{\mathbf{e}}_{i}$ will go through 1 × 1 convolution and multiply with the phase competition mask to yield the masked phase-pair embedding: $\boldsymbol{e}_{i}=\operatorname{Conv}_{1 \times 1}\left(\hat{\mathbf{e}}_{i}\right) \otimes \boldsymbol{\Omega}$, and ⊗ is Kronecker product. We denote the whole FRAP module as $\operatorname{FRAP}(\cdot)$ [5]:

$$
\boldsymbol{e}_{i}=\operatorname{FRAP}\left(\boldsymbol{e}_{i, 1}, \ldots, \boldsymbol{e}_{i, 8}\right) \text {, where } \boldsymbol{e}_{i} \in \mathbb{R}^{4 \times 4 \times d_{f}} \text {, }
$$

$e_{i}$ is 4-phase embedding tensor (phase A-D-E-H), with embedding dimension as $d_{f}$. We sum it along the row direction and get the phase embedding with traffic flow information.

$$
\boldsymbol{p}_{i, f}=\operatorname{sum}\left(\boldsymbol{e}_{i}\right), \text { where } \boldsymbol{p}_{i, f} \in \mathbb{R}^{4 \times d_{f}}
$$

For the phase-level feature: $\hat{s}$ denotes the phase-level raw observations with $\hat{K}$ features in these observations. In our case, $\hat{K}=3$, including more contexts of each phase's duration at the last cycle time, greenlight utilization rate, and green imbalance. We use each MLP to embed them.

$$
\boldsymbol{p}_{i, c}=\|_{\hat{k}=1}^{\hat{K}} \operatorname{MLP}\left(\hat{s}_{\hat{k}}\right),
$$

We concatenate $\boldsymbol{p}_{i, f}$ and $\boldsymbol{p}_{i, c}$ as the intersection $i$ 's feature:

$$
\boldsymbol{p}_{i}=\|\left(\boldsymbol{p}_{i, f}, \boldsymbol{p}_{i, c}\right)
$$

Lastly, we adopt the LSTM to perceive long-term historical states, so that the agent can use historical trends to achieve better consistency between phase duration and traffic flow. We take the phase-level feature $\boldsymbol{p}_{i}^{t}$ at this time step $t$ of the intersection $i$ and last time step LSTM hidden state $c^{t-1}$ to the LSTM and get the $h_{i}^{t}$ and $c^{t}$.

$$
h_{i}^{t}, c^{t}=\operatorname{LSTM}\left(\boldsymbol{p}_{i}, c^{t-1}\right),
$$

For the decision policy $\pi$, it receives the $h_{i}^{t}$ as input and outputs the action $a_{i}^{t}$.

$$
a_{i}^{t}=\pi\left(\cdot \mid h_{i}^{t}\right) .
$$

As mentioned in Sec IV-A about action, $a_{i}^{t}$ is defined as +5s/-5s/0s for each phase.

## C. Training

Our experiments show that solely optimizing the agent using the RL rewarding mechanism only yielded unsatisfactory results regarding the industry requirement (consistent cycleflow relation). The reasons are two-fold: (1) the agent only perceives the traffic flow from the dynamic road network. This restricted input hampers the agent's ability to explore and identify a superior policy. (2) moreover, the reward is hard to align with the stringent requirements of the industry.

Behavior Cloning: To address this predicament, we employ BC to steer the agent's actions: namely, we employ the traditional and market-proved solutions to guide our agent. This approach substantially narrows the agent's exploration domain, facilitating faster optimization [37].

However, the well-developed solutions such as SCATS directly output a continuous phase duration, and ours is a discrete action of +5s/-5s/0s. How can we design a loss to penalize the difference between the two? We translate them into logits. The action of the $p$-th phase from our agent's decision policy $\pi$ can be sampled from below logits:

$$
\boldsymbol{l}_{i, p}^{t}=\operatorname{MLP}_{p}\left(h_{i}^{t}\right), \text { where } \boldsymbol{l}_{i, p}^{t} \in \mathbb{R}^{3},
$$

The label of BC guidance can be generated as:

$$
\boldsymbol{l}_{i, p}^{\hat{t}}=\left\{\begin{array}{cc}
0 & \boldsymbol{E}_{i, p}^{t}-5 \geq T_{i, p}^{t-1} \\
1 & \boldsymbol{E}_{i, p}^{t}+5 \leq T_{i, p}^{t-1} \\
2 & \text { otherwise }
\end{array}\right.
$$

where $\boldsymbol{E}_{i, p}^{t}$ is the phase duration decided by the expert model of at time $t$, the $T_{i, p}^{t-1}$ is the duration time at last time step, the 0/1/2 represents the ground truth is +5s/-5s/0s respectively. Lastly, we employ the Cross Entropy as the BC loss:

$$
\mathcal{L}_{B C}=\operatorname{CrossEntropy}\left(\boldsymbol{l}_{i, p}^{t}, \boldsymbol{l}_{i, p}^{\hat{t}}\right),
$$

Curriculum Learning: Delving deeper into the BC process, we adopt the Curriculum Learning approach to ensure the agent's progressive learning trajectory. We gradually introduce teachers from easy to advanced to generate the label in Eq. (14).

- Easy guide: we choose a linear model that posits a straightforward linear correlation between cycle duration and traffic flow. Phase duration $\approx 0.35 \times v$, where 0.35 is roughly estimated from regression based on large amounts of offline data.
- Medium guide: logistic curve based on [27] could be used, where the cycle time and traffic flow follow a logistic relation between the Max CT and Min CT, as shown in Fig. 2(a2).
- Advanced guide: In contrast, SCATS exhibits a more intricate behavior, with the three-stage cycle-flow relations, as shown in Fig. 2(a2), thus being the most advanced guide.

Total Loss: The Behavior Cloning and Curriculum Learning are combined with the Actor-Critic to formulate the total training loss:

$$
\mathcal{L}=\alpha \mathcal{L}_{\text {Actor }}+\beta \mathcal{L}_{\text {Critic }}+\kappa \mathcal{L}_{B C} .
$$

```
Algorithm 1 GuideLight training process
Input: A set of target intersections \(\mathcal{I}\); training episodes \(E\), a
set of teacher algorithms \(B\);
Output: Optimized policy \(\pi\);
    for episode \(=1, \ldots, E\) do
        Initialize LSTM hidden state \(c^{0}\) for each intersection
        and clean buffer \(\mathcal{D} \leftarrow \emptyset\).
        for each time step \(t\) do
            Record each raw observation of each intersection to
            \(\mathcal{D}\);
            Get the current time step intersection feature ac-
            cording to Eq. (10) and use LSTM to perceive long-
            term historical information according to Eq. (11);
            Get and take action \(a_{i}^{t}\) according to Eq. (12);
            Get the rewards \(\mathbf{r}_{t}^{i}\) and the next time step raw
            observation;
        end for
        for each step in training steps do
            sample minibatch data from \(\mathcal{D}\);
            Select one teacher from \(B\) according to the training
            process and introduce the teacher label according to
            Eq. (14) ;
            Computer \(\mathcal{L}\) according Eq. (16) and update Network
            parameter;
        end for
    end for
```

where $\alpha, \beta, \kappa$ are tuning parameters. The Actor loss and the Critic loss are the same as Proximal Policy Optimization (PPO) [38].
D. Theoretical Analysis

Will introducing such guidance even speed up learning? We prove that our approach, under the assumption of guided policy efficacy, can significantly reduce the sample complexity from exponential in the horizon to polynomial.

Theorem 1. For 0 -initialized $\epsilon$-greedy, where initial estimates for action probabilities start at zero, there exists an MDP instance where the sample complexity scales exponentially with the total time horizon $H$ to identify a policy with a suboptimality less than 0.5. [39]

Assumption 1. Assume that the optimal policy as $\pi^{\star}$, with its visited state distribution as $d^{\star}$. The policy updated based on the guidance loss is denoted as $\hat{\pi^{g}}$ with its visited state distribution as $d^{\hat{g}}$. We make the assumption that $\hat{\pi^{g}}$ cover the states visited by $\pi^{\star}$ subject to an upper limit:

$$
\sup _{s} \frac{d^{\star}(s)}{d^{\hat{g}}(s)} \leq C
$$

This ratio, also referred to as the distribution mismatch coefficient, is used in gradient descent methods [40].

We explain the advantage of guidance based on an online contextual bandit scenario [41], and we look at regret, a measure of the difference between the reward that could have been obtained by always taking the best possible action and the reward that was actually obtained by the policy used.

Assumption 2. We assume that there is a guarantee for the exploratory policy. Within the confines of an online contextual bandit scenario characterized by a stochastic context $s \sim p_{0}$ and a reward function $r(s, a)$ spanning $[0, R]$, an exploratory policy exists in every round, such that the total regret is bounded:

$$
\sum_{t=1}^{T} \mathbb{E}_{s \sim p_{0}}\left[r\left(s, \pi^{\star}(s)\right)-r\left(s, \pi^{t}(s)\right)\right] \leq f(T, R)
$$

This exploratory policy guarantee is a prevailing assumption in extensive literature, whether in tabular methods [42] or in methods similar to ours using general function approximation [43], [44].

Based on the Performance Difference Lemma proposed by Kakade et al. [45], we can establish a relationship between the iterations $I$ and the discrepancy between the optimal value function $V_{0}^{\star}$ and the current value function $V_{0}^{\pi}$.

$$
\begin{aligned}
& E_{s_{0} \sim d_{0}}\left[V_{0}^{\star}\left(s_{0}\right)-V_{0}^{\pi}\left(s_{0}\right)\right] \\
& =\sum_{i=0}^{I} E_{s \sim d_{i}^{\star}}\left[Q_{i}^{\pi}\left(s, \pi_{i}^{\star}(s)\right)-Q_{i}^{\pi}\left(s, \pi_{i}(s)\right)\right]
\end{aligned}
$$

Consequently, we can derive an upper bound for regret. Let $T$ denote the total exploration steps and $E$ represent the number of epochs after which the policy is updated. Hence, the final number of policy iterations is $T /(E H)$.

$$
\begin{aligned}
& \mathbb{E}_{s_{0} \sim d^{\star}}\left[V_{0}^{\star}\left(s_{0}\right)-V_{0}^{\pi}\left(s_{0}\right)\right] \\
& =\sum_{i=0}^{T / E H} \mathbb{E}_{s \sim d_{i}^{\star}}\left[Q_{i}\left(s, \pi_{i}^{\star}(s)\right)-Q_{i}\left(s, \pi_{i}(s)\right)\right] \\
& \leq C \cdot \sum_{i=0}^{T / E H} \mathbb{E}_{s \sim d_{i}^{g}}\left[Q_{i}\left(s, \pi_{i}^{\star}((s))\right)-Q_{i}\left(s, \pi_{i}(s)\right)\right] \\
& \leq C \sum_{i=0}^{T / E H} f(H, R)
\end{aligned}
$$

In the derivation, inequality (20) arises from Assumption 1, while inequality (21) is predicated on Assumption 2. Drawing on the results presented [46], it can be inferred that under the setting of asymptotic functions, $f(H, R)=$ $R \cdot\left(A \mathcal{E}_{F}(H)\right)^{1 / 2}$, where $\mathcal{E}$ is a polynomial function. Consequently, the rate of our algorithm is up to a factor of $C \cdot \operatorname{poly}(H)$ [43].

## V. EXPERIMENT

## A. Towards Real-world Dataset and Simulation

Several efforts have been made to ensure that our evaluation scenario is as consistent as possible with the realworld scenario. (1) Road Network: we built one simulation scenario in SUMO based on a real-world case: Fenglin West Road, Shaoxing, Zhejiang, as shown in Fig. 4 which is a corridor with 10 intersections to be signal-controlled. More details are in [9]; (2) Traffic flow: most SUMO scenarios only support 1-hour-long flow data, which is not enough to train agents to learn to respond to all levels of flow, i.e., the 3-stage cycle-flow relations shown in Fig. 2. Thus, we

![](https://cdn.mathpix.com/cropped/607c22fb-ee3f-4aa7-8c7b-e7dd50ad31ae-07.jpg?height=278&width=857&top_left_y=174&top_left_x=186)
Fig. 4: Illustration of Fenglin scenario.

collect the real 24-h flow data, e.g., shown in Fig. 4(c), and based on the real-world traffic flow distribution, we generated 1400 different flow patterns for each intersection, maximally enhancing the agents' generalizability; (3) More configurations: more detailed designs such as aligning the SUMO's flow sampling rate with the real-world sensors (e.g., every 5min or 15min), following the pre-defined 4-phase plan (i.e., Phase A-D-E-H), supporting the output of phase duration from agent (instead of choosing the next phase), and so on, have been made. The dataset is open-sourced here for the community.
B. Benchmark Methods

We compare our GuideLight with both traditional and RL-based methods:
Traditional Methods:

- Fixed Time Control (FTC) [24] with random offset executes each phase within a loop, utilizing a predefined phase duration.
- SCATS [21] The most widely used conventional traffic control algorithms based on real-time traffic data, road characteristics, and manually designed operational rules.

RL-based Methods:

- DDPG [33] A robust RL model widely employed across diverse problem domains and settings, which is meticulously tailored to suit our setting.
- FRAP* [5]: It is the ground-breaking acyclic RL based on phase competition. We implement it in a cyclic way based on ours without BC.
- MetaGAT* [10] combines contextual metareinforcement learning based on GRU to improve generalization and GAT for cooperation. We also implement it in a cyclic way.
- GuidedLight Our proposed method in this paper. We used the linear guide and SCATS guide.

C. Implementation details of GuidedLight

The implementation details of GuidedLight are summarized in Table II The parameters are fine-tuned mainly based on grid search.
D. Evaluation metrics

We use two metrics to evaluate these methods. Firstly, we evaluate the results based on traffic flow, queue length, and two factors that matter in the industry, i.e., green-light utilization rate, and utilization balance. These factors form our reward function, which our agent receives as input. Here, traffic flow refers to the volume of vehicles passing through the intersection per unit of time. Green-light utilization measures the proportion of effective time when vehicles pass through the intersection during the green light phase. Utilization balance evaluates the level of balance among the four phases of the intersection. Queue length measures the length of the vehicle queue at the intersection.

Additionally, we visualize the synchronization between cycle time and traffic flow. In practice, this is an important indicator of the TSC system. Cycle time tends to increase within a bounded range as traffic flow increases.
E. Results

1) Main Results: Quantitative metrics are displayed in Table I, demonstrating that our method consistently attains the highest overall scores, showing substantial advantages over other algorithms. Particularly, in the crucial metric of green-light utilization rate, which is highly important in realworld applications, our algorithm markedly surpasses both the SCATS and FTC methods. Although our approach only achieves the second-best throughput and green imbalance, the gap between our performance and the best results in these categories is relatively minor. Detailed analysis is as follows:

Behavior Cloning and Curriculum Learning helps GuidedLight learn. Via the delicately designed heuristics, such as the three stages and parameter specifications, SCATS achieves the highest throughput, being the most efficient controller. Thanks to our Behavior Cloning and Curriculum Learning, GuidedLight successfully mimics SCATS's behavior and achieves the second. As illustrated in Fig. 2(b2), our GuidedLight also achieves a non-decreasing cycle timetraffic flow relation, and good-shaped three-stage controlling behavior for non-peak, climbing, and peak traffic.

RL-based agent boosts GuidedLight's performance in other metrics. Through the Actor-Critic-based agent, GuidedLight further optimizes industrial-concerned metrics such as green utilization rate and green imbalance, as well as the queue length, crowning our GuidedLight as the best overall performer.

Academic solutions based on RL have rather discounted performance and confusing cycle time-traffic flow relations. The well-recognized top performers, FRAP and MetaGAT, when applied in practical industrial settings, suffered performance drops and cannot beat industrial solutions such as SCATS and ours. This is because their states, actions, and rewards are all derailed from being practical. Furthermore, as illustrated in Fig. 2(b2), they even have decreasing cycle time-traffic flow relation, meaning higher traffic demand can trigger shorter cycle time and vice versa, which can be rather confusing for drivers.
2) Visualization of Synchronization: We visualize the synchronization of cycle time and traffic flow in Fig. 5 based on two intersections. It shows that our method and the SCATS system achieve notable synchronization; namely, the cycle time co-varies responsively with fluctuations in traffic flow. On the contrary, the FTC and DDPG approaches

TABLE I: Main Results. The best boldfaced and second best underlined. Our method always achieves the top 2.
|  | FTC | SCATS | DDPG | FRAP* | MetaGAT* | GuideLight (Ours) |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| Throughput | $155.95_{ \pm 0.08}$ | $\mathbf{1 6 1 . 8 6}_{ \pm 0.31}$ | $158.34_{ \pm 0.17}$ | $113.15_{ \pm 0.03}$ | $141.24_{ \pm 0.05}$ | $\underline{159.63} \pm 0.28$ |
| Green Utilisation | $87.57_{ \pm 0.01}$ | $92.19_{ \pm 0.02}$ | $117.74_{ \pm 0.01}$ | $103.02_{ \pm 0.02}$ | $98.32_{ \pm 0.01}$ | $\mathbf{1 2 1 . 8 0}_{ \pm 0.02}$ |
| Green Imbalance | $\mathbf{- 5 2 . 6 0}_{ \pm 0.01}$ | $-57.04_{ \pm 0.01}$ | $-58.57_{ \pm 0.01}$ | $-71.57_{ \pm 0.01}$ | $-60.67_{ \pm 0.01}$ | $-56.03_{ \pm 0.01}$ |
| Queue Length | $-82.82_{ \pm 0.02}$ | $-61.30_{ \pm 0.22}$ | $-71.05_{ \pm 0.12}$ | $-265.32_{ \pm 0.13}$ | $-58.91_{ \pm 0.12}$ | $\mathbf{- 5 5 . 6 6}_{ \pm 0.29}$ |
| All | $108.09_{ \pm 0.09}$ | $135.71_{ \pm 0.33}$ | $149.47_{ \pm 0.20}$ | $-120.33_{ \pm 0.15}$ | $119.98_{ \pm 0.15}$ | $\mathbf{1 6 9 . 7 4}_{ \pm 0.39}$ |


![](https://cdn.mathpix.com/cropped/607c22fb-ee3f-4aa7-8c7b-e7dd50ad31ae-08.jpg?height=726&width=1749&top_left_y=509&top_left_x=188)
Fig. 5: The synchronization between cycle time and traffic flow in Fenglin dataset. As in (e2), GuidedLight outputs the control policies with cycle time perfectly following the flow and thus meets industry requirements. Fig 2(b2) summarizes the overall cycle time-traffic flow relation.

TABLE II: Implementation details of GuidedLight
| Items | Details |
| :--- | :--- |
| Learning rate | 5e-4 |
| Actor loss coefficient $\alpha$ | 1 |
| Critic loss coefficient $\beta$ | 1 |
| Behavior cloning loss coefficient $\kappa$ | 0.5 |
| Weight of Green-light utilization rate in Reward $w_{g r}$ | 1 |
| Weight of Green imbalance in Reward $w_{g i}$ | -1 |
| Weight of Throughput in Reward $w_{v}$ | $4 \mathrm{e}-2$ |
| Weight of Queue length in Reward $w_{l}$ | -1e-3 |


remain indifferent to such dynamics. Synthesizing the aforementioned results, it becomes evident that RL algorithms tend to outshine traditional methods in terms of quantitative evaluation scores. However, the conventional SCATS method demonstrates superior synchronicity of cycle time and flow. Our method, underpinned by BC guidance, excels in quantitative scoring and synchronicity, thus delivering an optimized performance.
3) Visualization of Curriculum Training Process: Fig. 6 also shows the training process of the curriculum learning. As we can observe, introducing the linear and logistic guides has quite similar and non-distinguishable effects on the training process, and the main reason is that both linear and logistic guides are smooth (in an extreme case, a logistic function with a tiny slope is almost equivalent to a linear function ).

![](https://cdn.mathpix.com/cropped/607c22fb-ee3f-4aa7-8c7b-e7dd50ad31ae-08.jpg?height=281&width=848&top_left_y=1462&top_left_x=1088)
Fig. 6: Training process under BC: first linear guide, then logistic guide, and lastly SCATS guide. After introducing the linear guide and the logistic guide, the training loss continuously drops. When transitting to the SCATS guide, there was an initial increase in BC loss during the switch, but the reward still had an upward trend throughout the training process. Further, the BC loss steadily decreased. All of these prove the effectiveness of our curriculum learning.

Thus, linear and logistic guides constantly help to reduce the BC loss further and increase the reward; when we introduce the advanced SCATS guide, the loss and reward get worse first for a while, mainly due to the SCATS guide being nonsmooth, but then, the training gets immediately improved since SCATS is a well-tailored industrial solution for traffic signal control, being configured perfectly for the task.
4) Ablation Studies: Ablation studies are conducted to assess the impact of each component within our GuidedLight.

![](https://cdn.mathpix.com/cropped/607c22fb-ee3f-4aa7-8c7b-e7dd50ad31ae-09.jpg?height=666&width=797&top_left_y=180&top_left_x=215)
Fig. 7: Ablation study. Except for the fact that our solution is slightly worse than without BC in Green-light utilization rate, our solution has achieved the best results in another 3 metrics, proving the effectiveness of our design.

As shown in Fig. 7, "w/o BC" denotes the model without guidance at all, "w/o L" is without guidance from the linear and logistic model (since the two have similar effects, so we do not distinguish them), and "w/o S" is without guidance from SCATS.

From Fig. 7(a)-(b), the entry-level guide, the linear model, seems to be more critical to achieving higher throughput and green utilization rate. It may be because the linear model follows a straight rule that more cars need longer cycle time, thus allowing more cars to release, resulting in higher throughput and utilization rates. From Fig. 7 (c)-(d), the advanced guide, SCATS, seems to affect the green imbalance and queue length more: these two indexes are usually more complexly correlated with other traffic factors, and an advanced guide is better. Straightforwardly, the model without any guidance has the worst performance.

## VI. Discussion

Choices of Phase Plan: This paper uses a 4-phase plan as an example, which covers most intersections. It can also handle 3-phase plans by adding masks in state and action. For the 5-phase plan, state and action need to be extended. In addition, due to the integrated features of FRAP [5], our method can also handle various types of intersections.

Generalization to Different Intersection Structures: Given different intersections can have quite different structures, with different numbers of lanes, movements, legs, and shapes (each as T-shape, Y-shape), for a more generalized solution, we recommend using a general plug-in module from GESA [9], which maps various intersections to a unified 4-leg intersection.

## VII. CONCLUSIONS

This paper proposed GuidedLight, an RL-based model for TSC. GuidedLight is delicate to further improve RL methods' applicability in the real world. Several contributions have been made. From the model's perspective: (1) the RL setting is strictly designed following the industry standards in terms of input, output, evaluation, and so on; (2) moreover, to pursue the standard cycle-flow relation, we innovatively incorporate traditional yet effective methods such as SCATS as the guidance and use behavior cloning and curriculum learning to teach the agents. From the data's perspective, our simulation scenario is strictly designed to replicate the real-world case. We theoretically prove that the guided RL can guarantee a polynomial sample complexity, and rigid experiments confirm that our GuidedLight could achieve higher performance and uphold industry requirements.

Future work: we will deploy the GuildedLight model in real cities and consider utilizing multi-agent reinforcement learning to facilitate collaborative coordination among multiple intersections, further improving traffic efficiency while ensuring alignment with industry needs.

## References

[1] W. Ketter, K. Schroer, and K. Valogianni, "Information systems research for smart sustainable mobility: A framework and call for action," Information Systems Research, vol. 34, no. 3, pp. 1045-1065, 2023.
[2] E. Van der Pol and F. A. Oliehoek, "Coordinated deep reinforcement learners for traffic light control," Proceedings of Learning, Inference and Control of Multi-agent Systems (at NIPS 2016), vol. 1, 2016.
[3] S. S. Mousavi, M. Schukat, and E. Howley, "Traffic light control using deep policy-gradient and value-function-based reinforcement learning," IET Intelligent Transport Systems, vol. 11, no. 7, pp. 417-423, 2017.
[4] H. Wei, G. Zheng, H. Yao, and Z. Li, "Intellilight: A reinforcement learning approach for intelligent traffic light control," in Proceedings of the 24th ACM SIGKDD International Conference on Knowledge Discovery \& Data Mining, 2018, pp. 2496-2505.
[5] G. Zheng, Y. Xiong, X. Zang, J. Feng, H. Wei, H. Zhang, Y. Li, K. Xu, and Z. Li, "Learning phase competition for traffic signal control," in Proceedings of the 28th ACM International Conference on Information and Knowledge Management, 2019, pp. 1963-1972.
[6] H. Jiang, Z. Li, L. Bai, R. Zhao, et al., "A general scenario-agnostic reinforcement learning for traffic signal control," 2022.
[7] J. Lu, J. Ruan, H. Jiang, Z. Li, H. Mao, and R. Zhao, "Dualight: Enhancing traffic signal control by leveraging scenario-specific and scenario-shared knowledge," arXiv preprint arXiv:2312.14532, 2023.
[8] P. Hunt, D. Robertson, R. Bretherton, and M. C. Royle, "The SCOOT on-line traffic signal optimisation technique," Traffic Engineering \& Control, vol. 23, no. 4, 1982.
[9] H. Jiang, Z. Li, L. Bai, Z. Li, and R. Zhao, "A general scenarioagnostic reinforcement learning for traffic signal control," 2023. [Online]. Available: https://openreview.net/forum?id=RKMbC8Tslx
[10] Y. Lou, J. Wu, and Y. Ran, "Meta-reinforcement learning for multiple traffic signals control," in Proceedings of the 31st ACM International Conference on Information \& Knowledge Management, 2022, pp. 4264-4268.
[11] X. Zang, H. Yao, G. Zheng, N. Xu, K. Xu, and Z. Li, "Metalight: Value-based meta-reinforcement learning for traffic signal control," in Proceedings of the AAAI Conference on Artificial Intelligence, vol. 34, no. 01, 2020, pp. 1153-1160.
[12] S. El-Tantawy, B. Abdulhai, and H. Abdelgawad, "Multiagent reinforcement learning for integrated network of adaptive traffic signal controllers (MARLIN-ATSC): Methodology and large-scale application on downtown Toronto," IEEE Transactions on Intelligent Transportation Systems, vol. 14, no. 3, pp. 1140-1150, 2013.
[13] A. Wong, T. Bäck, A. V. Kononova, and A. Plaat, "Deep multiagent reinforcement learning: Challenges and directions," Artificial Intelligence Review, vol. 56, no. 6, pp. 5023-5056, 2023.

[14] H. Wei, C. Chen, G. Zheng, K. Wu, V. Gayah, K. Xu, and Z. Li, "Presslight: Learning max pressure control to coordinate traffic signals in arterial network," in Proceedings of the 25th ACM SIGKDD International Conference on Knowledge Discovery \& Data Mining, 2019, pp. 1290-1298.
[15] J. Ruan, Z. Li, H. Wei, H. Jiang, J. Lu, X. Xiong, H. Mao, and R. Zhao, "Coslight: Co-optimizing collaborator selection and decision-making to enhance traffic signal control," arXiv preprint arXiv:2405.17152, 2024.
[16] H. Jiang, Z. Li, H. Wei, X. Xiong, J. Ruan, J. Lu, H. Mao, and R. Zhao, "X-light: Cross-city traffic signal control using transformer on transformer as meta multi-agent reinforcement learner," arXiv preprint arXiv:2404.12090, 2024.
[17] X. Du, Z. Li, C. Long, Y. Xing, S. Y. Philip, and H. Chen, "Felight: Fairness-aware traffic signal control via sample-efficient reinforcement learning," IEEE Transactions on Knowledge and Data Engineering, 2024.
[18] Z. Li, Q. Zeng, Y. Liu, J. Liu, and L. Li, "An improved traffic lights recognition algorithm for autonomous driving in complex scenarios," International Journal of Distributed Sensor Networks, vol. 17, no. 5, p. 15501477211018374, 2021.
[19] H. C. Manual, "Highway capacity manual," Washington, DC, vol. 2, no. 1, 2000.
[20] P. Lloyd, "American, german and british antecedents to pearl and reed's logistic curve," Population Studies, vol. 21, no. 2, pp. 99-108, 1967.
[21] P. Lowrie, "SCATS, Sydney co-ordinated adaptive traffic system: A traffic responsive method of controlling urban traffic," 1990.
[22] T. P. Lillicrap, J. J. Hunt, A. Pritzel, N. Heess, T. Erez, Y. Tassa, D. Silver, and D. Wierstra, "Continuous control with deep reinforcement learning," arXiv preprint arXiv:1509.02971, 2015.
[23] S. Narvekar, B. Peng, M. Leonetti, J. Sinapov, M. E. Taylor, and P. Stone, "Curriculum learning for reinforcement learning domains: A framework and survey," The Journal of Machine Learning Research, vol. 21, no. 1, pp. 7382-7431, 2020.
[24] R. P. Roess, E. S. Prassas, and W. R. McShane, Traffic engineering. Pearson/Prentice Hall, 2004.
[25] M. Fellendorf, "VISSIM: A microscopic simulation tool to evaluate actuated signal control including bus priority," in 64th Institute of Transportation Engineers Annual Meeting, vol. 32. Springer, 1994, pp. 1-9.
[26] P. Mirchandani and L. Head, "A real-time traffic signal control system: architecture, algorithms, and analysis," Transportation Research Part C: Emerging Technologies, vol. 9, no. 6, pp. 415-432, 2001.
[27] P. Koonce and L. Rodegerdts, "Traffic signal timing manual." United States. Federal Highway Administration, Tech. Rep., 2008.
[28] K.-L. A. Yau, J. Qadir, H. L. Khoo, M. H. Ling, and P. Komisarczuk, "A survey on reinforcement learning models and algorithms for traffic signal control," ACM Computing Surveys (CSUR), vol. 50, no. 3, pp. 1-38, 2017.
[29] H. Wei, G. Zheng, V. Gayah, and Z. Li, "A survey on traffic signal control methods," arXiv preprint arXiv:1904.08117, 2019.
[30] L. Prashanth and S. Bhatnagar, "Reinforcement learning with average cost for adaptive control of traffic lights at intersections," in 2011 14th International IEEE Conference on Intelligent Transportation Systems (ITSC). IEEE, 2011, pp. 1640-1645.
[31] L.-H. Xu, X.-H. Xia, and Q. Luo, "The study of reinforcement learning for traffic self-adaptive control under multiagent markov game environment," Mathematical Problems in Engineering, vol. 2013, 2013.
[32] J. Gao, Y. Shen, J. Liu, M. Ito, and N. Shiratori, "Adaptive traffic signal control: Deep reinforcement learning algorithm with experience replay and target network," arXiv preprint arXiv:1705.02755, 2017.
[33] N. Casas, "Deep deterministic policy gradient for urban traffic light control," arXiv preprint arXiv:1703.09035, 2017.
[34] B. Xu, Y. Wang, Z. Wang, H. Jia, and Z. Lu, "Hierarchically and cooperatively learning traffic signal control," in Proceedings of the AAAI Conference on Artificial Intelligence, vol. 35, no. 1, 2021, pp. 669-677.
[35] X. Liang, X. Du, G. Wang, and Z. Han, "A deep reinforcement learning network for traffic light cycle control," IEEE Transactions on Vehicular Technology, vol. 68, no. 2, pp. 1243-1253, 2019.
[36] S. Hochreiter and J. Schmidhuber, "Long short-term memory," Neural computation, vol. 9, no. 8, pp. 1735-1780, 1997.
[37] J. D. Chang, K. Brantley, R. Ramamurthy, D. Misra, and W. Sun, "Learning to generate better than your llm," arXiv preprint arXiv:2306.11816, 2023.
[38] J. Schulman, F. Wolski, P. Dhariwal, A. Radford, and O. Klimov, "Proximal policy optimization algorithms," arXiv preprint arXiv:1707.06347, 2017.
[39] S. Koenig and R. G. Simmons, "Complexity analysis of real-time reinforcement learning," in AAAI, vol. 93, 1993, pp. 99-105.
[40] A. Agarwal, S. M. Kakade, J. D. Lee, and G. Mahajan, "On the theory of policy gradient methods: Optimality, approximation, and distribution shift," The Journal of Machine Learning Research, vol. 22, no. 1, pp. 4431-4506, 2021.
[41] C. Tekin and M. Van Der Schaar, "Distributed online learning via cooperative contextual bandits," IEEE transactions on signal processing, vol. 63, no. 14, pp. 3700-3714, 2015.
[42] J. Langford and T. Zhang, "The epoch-greedy algorithm for contextual multi-armed bandits," Advances in neural information processing systems, vol. 20, no. 1, pp. 96-1, 2007.
[43] D. Simchi-Levi and Y. Xu, "Bypassing the monster: A faster and simpler optimal algorithm for contextual bandits under realizability," Mathematics of Operations Research, vol. 47, no. 3, pp. 1904-1931, 2022.
[44] A. Krishnamurthy, J. Langford, A. Slivkins, and C. Zhang, "Contextual bandits with continuous actions: Smoothing, zooming, and adapting," The Journal of Machine Learning Research, vol. 21, no. 1, pp. 5402-5446, 2020.
[45] S. Kakade and J. Langford, "Approximately optimal approximate reinforcement learning," in Proceedings of the Nineteenth International Conference on Machine Learning, 2002, pp. 267-274.
[46] I. Uchendu, T. Xiao, Y. Lu, B. Zhu, M. Yan, J. Simon, M. Bennice, C. Fu, C. Ma, J. Jiao, et al., "Jump-start reinforcement learning," in International Conference on Machine Learning. PMLR, 2023, pp. 34556-34 583.


[^0]:    ${ }^{1}$ Haoyuan Jiang was a researcher at SenseTime, this work was done there, now in Baidu Inc. jianghaoyuan@zju.edu.cn
    ${ }^{2}$ Xuantang Xiong, Jingqing Ruan, and Yuheng Cheng were research interns at SenseTime Research. They are PhD candidates at the Chinese Academy of Sciences and the Chinese University of Hong Kong.
    ${ }^{3}$ Ziyue Li and Wolfgang Ketter are with the Information Systems Department at the University of Cologne, Germany. zlibn@wiso.uni-koeln.de
    ${ }^{4}$ Hangyu Mao, Guanghu Sui, and Rui Zhao are with SenseTime Research. maohangyu@sensetime.com, zhaorui@sensetime.com
    ${ }^{5}$ Hua Wei is an assistant professor in the School of Computing and Augmented Intelligence at Arizona State University. hua.wei@asu.edu
    † These authors contribute equally to this work.

    * The corresponding author.

