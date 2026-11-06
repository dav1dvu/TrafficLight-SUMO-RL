# Distributionally Robust Multi-Agent Reinforcement Learning for Intelligent Traffic Control 

Shuwei Pei * Joran Borger * Arda Kosay ** Muhammed O. Sayin ** Saeed Ahmed *<br>* Jan C. Willems Center for Systems and Control, ENTEG, Faculty of Science and Engineering, University of Groningen, 9747 AG Groningen, the Netherlands (e-mails: s.pei@rug.nl, j.borger.3@student.rug.nl, s.ahmed@rug.nl)<br>** Department of Electrical, Electronics Engineering, Bilkent University, TR-06800 Ankara, Turkey (e-mail: arda.kosay@bilkent.edu.tr, sayin@ee.bilkent.edu.tr)


#### Abstract

Learning-based traffic signal control is typically optimized for average performance under a few nominal demand patterns, which can result in poor behavior under atypical traffic conditions. To address this, we develop a distributionally robust multi-agent reinforcement learning framework for signal control on a 3 × 3 urban grid calibrated from a contiguous 3 × 3 subarea of central Athens covered by the pNEUMA trajectory dataset (Barmpounakis and Geroliminis, 2020). Our approach proceeds in three stages. First, we train a baseline multi-agent RL controller in which each intersection is governed by a proximal policy optimization agent with discrete signal phases, using a centralized training, decentralized execution paradigm. Second, to capture demand uncertainty, we construct eight heterogeneous origin-destination based traffic scenarios-one directly derived from pNEUMA and seven synthetically generated-to span a wide range of spatial and temporal demand patterns. Over this scenario set, we train a contextual-bandit worst-case estimator that assigns mixture weights to estimate adversarial demand distributions conditioned on context. Finally, without modifying the controller architecture, we fine-tune the baseline multi-agent reinforcement learning agents under these estimated worst-case mixtures to obtain a distributionally robust multi-agent reinforcement learning controller. Across all eight scenarios, as well as on an unseen validation network based on the Sioux Falls configuration, the distributionally robust multi-agent reinforcement learning controller consistently reduces horizon-averaged queues and increases average speeds relative to the baseline, achieving up to 51\% shorter queues and 38\% higher speeds on the worst-performing scenarios.


Keywords: Reinforcement Learning; Distributionally Robust Optimization; Traffic Signal Control; Intelligent Transportation Systems.

## 1. INTRODUCTION

Urban intersections are major bottlenecks in road networks and contribute disproportionately to delay, fuel consumption, and emissions. Congested signalized junctions cause substantial economic losses through wasted time and fuel (Faheem et al., 2024) and worsen urban air quality and public health (Cohen et al., 2005). Rapid urbanization further increases pressure on urban transport systems (Dijkstra et al., 2021). Designing signal control strategies that remain effective under strongly time-varying and uncertain traffic conditions is therefore a central challenge for sustainable urban mobility and it is the main focus of this paper.

Most existing signal-control systems are based on fixedtime, actuated, or rule-based adaptive control. Classical coordination schemes such as SCOOT and SCATS optimize cycle length, green splits, and offsets from historical volumes and limited detector data (Hunt et al., 1982; Luk, 1984). These methods can provide efficient progression under their design conditions, but performance degrades when actual demand deviates from the assumed patterns, for example, during incidents or atypical flows. Fully actuated and adaptive schemes improve local responsiveness, yet remain largely myopic and can struggle in dense networks where spillback, blocking, and safety constraints interact in complex ways (Stevanovic, 2010).

Reinforcement learning (RL) offers a data-driven alternative that can adapt signal timing directly from interaction with traffic (Sutton and Barto, 1998). For single intersections, deep RL controllers with compact lane- or image-based encodings, discrete phase-switching actions, and delay-oriented rewards, have demonstrated improvements over fixed-time baselines in simulation (Huang et al., 2023). To handle networks, multi-agent reinforcement learning (MARL) assigns an agent to each intersection

![](https://cdn.mathpix.com/cropped/c8ddaaff-4ebb-4486-a684-c7b17009e612-2.jpg?height=349&width=876&top_left_y=248&top_left_x=142)
Fig. 1. Schematic of DR-MARL controller for intelligent intersection management.

and coordinates them via local observations and limited neighborhood context, achieving promising results on grid and arterial networks (Zhang et al., 2023). These methods, however, are typically trained on a small set of nominal demand patterns and optimized for expected return, with evaluation focused on average performance.

In practice, operators care strongly about worst-case behaviour across diverse traffic demand scenarios (e.g., peakhours or disrupted conditions), not only average delay. Standard RL objectives provide no guarantees on tail performance, motivating robust and distributionally robust formulations that bias learning toward hard cases by upweighting poorly performing scenario groups (Sagawa et al., 2020). To address this, in this paper, we adopt a contextual-bandit worst-case estimator (CB-WCE) (Liu et al., 2025), which adaptively reweights traffic scenarios during training and thus steers a standard MARL controller trained with proximal policy optimization (PPO) towards improved worst-case performance, while keeping the policy architecture and environment unchanged. While robust and distributionally robust RL methods have been developed and tested mainly on abstract benchmarks with simplified dynamics and unconstrained action spaces (Sagawa et al., 2020; Hashimoto et al., 2018), it is still unclear how well these techniques transfer to networklevel traffic signal control, where demand is highly variable and signal phases must satisfy strict safety constraints.

Contribution: As shown in Fig. 1, starting from a standard MARL controller for signalized networks, we employ a CB-WCE that reweights traffic scenarios during training, yielding a distributionally robust MARL (DR-MARL) variant without changing the underlying policy architecture or environment. Concretely, our contributions are:

(1) We instantiate a MARL controller for a signalized 3 × 3 grid in a centralized training decentralized execution (CTDE) framework as our baseline MARL controller. It uses compact lane-based observations and discrete phase actions in a high-fidelity SUMO simulation environment.
(2) We propose a CB-WCE trained by OD-based demand patterns, enabling the generation of more variable and adversarial traffic scenarios for robust controller training.
(3) We retrain the baseline MARL controller with a worst-case estimator, obtaining a DR-MARL policy, and compare its average and worst-case network performance (delay, queues, throughput) against the original MARL across various traffic scenarios.

Organization: Section 2 formulates the multi-agent traffic-signal control problem on the calibrated 3 × 3 grid and introduces the baseline MARL controller. Section 3 presents the scenario-based robustness objective, the CB-WCE, and the DR-MARL retraining procedure. Section 4 describes the experimental setup, including the network, traffic demand construction, and training protocol. Section 5 discusses numerical results, and Section 6 concludes the findings and outlines future work.

## 2. PROBLEM SETTING AND MARL BASELINE

2.1 Traffic signal control as a multi-agent RL problem

We model network-wide traffic signal control on a 3 × 3 urban grid as a MARL problem. The grid geometry (link lengths, intersection spacing) is calibrated from a contiguous 3 × 3 subarea of central Athens covered by the pNEUMA trajectory dataset (Barmpounakis and Geroliminis, 2020), yielding realistic block lengths and intersection density. Traffic dynamics are simulated in SUMO (Krajzewicz et al., 2012) and interfaced via FLOW (Wu et al., 2022) as a Markov decision process (MDP) for RL training. Details of the simulator stack and network construction are given in Section 4.

We model each signalized intersection as a single learning agent, with all agents treated as homogeneous and sharing a common policy that is updated together. Let $\mathcal{I}:=$ $\{1, \ldots, 9\}$ index the junctions, and let $t \in\{0, \ldots, H-1\}$ denote discrete decision steps within an episode of length $H$. Denote by $z_{t} \in \mathcal{Z}$ the global traffic state at time $t$ and by $\mathbf{a}_{t}:=\left(a_{t}^{i}\right)_{i \in \mathcal{I}}$, the joint signal action over all intersections. The traffic state then evolves according to the Markovian dynamics: $z_{t+1} \sim P_{\text {env }}\left(\cdot \mid z_{t}, \mathbf{a}_{t}\right)$, where the transition kernel $P_{\text {env }}$ is induced by SUMO's microscopic vehicle dynamics and the signal programs.

Observation.For each intersection $i \in \mathcal{I}$, the observation $o_{t}^{i}=f_{i}\left(s_{t}\right)$ summarizes traffic and signal conditions in a local neighborhood. On the traffic side, we track eight aggregated lane movements (straight/right (SR), and left-turn (LT) for North/South/East/West) and, for each movement, record eight features: a movement identifier (SR vs. LT), distances and speeds of the closest and second-closest vehicle to the intersection, lane density, mean speed, and a queue fraction (fraction of vehicles with $v<0.1 \mathrm{~m} / \mathrm{s}$, normalized to a 10-vehicle queue). This yields $8 \times 8=64$ traffic features. In addition, the agent obtains basic signalstate information for the controlled intersection and its four orthogonal neighbors: time since last phase change, current phase index, and a flag indicating whether the signal is in a yellow/all-red (clearance) interval, giving $5 \times 3=15$ signal features. Together, these form a compact observation vector $o_{t}^{i} \in \mathbb{R}^{79}$, designed to capture local pressure and limited neighborhood context.

Action and safety. At each decision step, agent $i$ selects a discrete action $a_{t}^{i} \in\{0, \ldots, 7\}$, choosing one of eight non-conflicting signal phases at that junction. The phase set covers straight/right movements for the northsouth and east-west pairs, protected left turns for these pairs, and four single-approach phases where all movements (SR+LT) on one approach receive green. Safety is enforced via a fixed 5 s clearance interval (yellow plus
all-red) applied whenever a phase changes, ensuring that vehicles clearing the intersection are never exposed to newly conflicting movements. When switching between phases, we allow "green carryover" for movements that are green in both the old and new phase, avoiding unnecessary clearance for non-conflicting streams and improving throughput.

Reward. The agents are homogeneous and share the same local reward specification. At every step $t$, each agent $i$ receives a local reward $r_{t}^{i}$ defined over vehicles on its incoming edges. The reward combines two components: (i) a normalized mean-speed term promoting throughput, and (ii) a penalty on normalized queue length. Concretely, we use $r_{t}^{i}=\kappa_{s} s_{i}-\kappa_{q} \bar{q}_{i}$, where $s_{i}$ is the normalized mean speed on incoming edges, $\bar{q}_{i}$ is a normalized queue measure, and the weights $\kappa_{s}, \kappa_{q}$ are shared across all agents. To train the homogeneous shared policy, we use a single team reward given by the sum of local rewards, $r_{t}=\sum_{i \in \mathcal{I}} r_{t}^{i}$, which provides a common learning signal for all agents.

### 2.2 Traffic demand

For initial training of the baseline policy, we use an even traffic distribution over the outer edges of the grid. Each outer edge acts as an origin, with a fixed inflow of 400 veh/h, resulting in a total demand of 4800 veh/h. For every vehicle spawned at origin $o$, the destination $d$ is sampled uniformly from the remaining 11 outer edges, so that $\operatorname{Pr}\{d \mid o\}=\frac{1}{11}, d \neq o$. Routes between each origin-destination pair follow shortest paths in edge count (breaking ties uniformly at random). This yields a balanced training distribution where all directions and origin-destination (OD) pairs are represented. This even OD pattern is the only demand configuration used during baseline training.

### 2.3 PPO-based MARL controller (baseline)

In the baseline MARL controller, we adopt a CTDE scheme with parameter sharing. All intersections use the same stochastic traffic-signal policy $\pi_{\theta}: \mathcal{O} \rightarrow \Delta(\mathcal{A})$, where $\pi_{\theta}(a \mid o)$ denotes the probability of selecting phase $a \in \mathcal{A}$ given the local observation $o \in \mathcal{O}$ and shared parameters $\theta$. At time $t$, each agent $i$ executes in a decentralized manner by sampling its phase $a_{t}^{i} \sim \pi_{\theta}\left(\cdot \mid o_{t}^{i}\right)$ based solely on its local observation $o_{t}^{i}$. The agents are homogeneous and share the same local reward. During training, trajectories and rewards collected from all intersections are aggregated to perform joint updates of the shared parameters $\theta$. This parameter-sharing CTDE design exploits the homogeneity between intersections, improves sample efficiency, and reduces the number of trainable parameters.

Let $\tau=\left(s_{0}, o_{0}^{1:|\mathcal{I}|}, a_{0}^{1:|\mathcal{I}|}, r_{0}, \ldots, s_{H}\right)$ denote a trajectory induced by $\pi_{\theta}$ and the environment dynamics, where $o_{t}^{1:|\mathcal{I}|}:=\left(o_{t}^{1}, \ldots, o_{t}^{|\mathcal{I}|}\right)$ and similarly for $a_{t}^{1:|\mathcal{I}|}$. The baseline objective maximizes the expected discounted return over the training distribution of traffic scenarios:

$$
J(\theta)=\mathbb{E}_{\tau \sim \pi_{\theta}}\left[\sum_{t=0}^{H-1} \gamma^{t} r_{t}\right],
$$

with discount factor $\gamma \in(0,1]$. In this baseline, the demand pattern is fixed to the even distribution of Section 2.2; the controller is not yet biased toward worst-case conditions.

We optimize (1) using PPO (Schulman et al., 2017), a clipped policy-gradient method that is widely used in continuous-control and multi-agent settings. Given a minibatch $B$ sampled from the replay buffer $\mathcal{D}_{\theta}$, we define the policy-gradient objective

$$
J(\theta ; B):=\frac{1}{|B||\mathcal{I}|} \sum_{\left(o_{t}^{i}, a_{t}^{i}, r_{t}, o_{t+1}^{i}\right) \in B} \sum_{i \in \mathcal{I}} r_{t} \log \pi_{\theta}\left(a_{t}^{i} \mid o_{t}^{i}\right) .
$$

The policy parameters are then updated by ascending the stochastic gradient $\nabla_{\theta} J(\theta ; B)$. Coordination emerges from local observations and the use of a homogeneous, parameter-shared policy. The resulting baseline MARL controller serves as a conventional, expectation-maximizing baseline on the calibrated $3 \times 3$ grid. In Section 3, we build on this baseline by introducing a CB-WCE that reweights or resamples demand scenarios during training, effectively biasing learning toward worst-case conditions, while keeping the underlying PPO objective (1) and update rule unchanged.

## 3. DISTRIBUTIONALLY ROBUST MARL VIA WORST-CASE ESTIMATION

### 3.1 Scenario-based robustness objective

Variability in real world traffic distributions suggests that a traffic-signal controller should perform reliably across sets of demand patterns rather than being tuned to a single nominal case. In our setting, the data-driven preprocessing in Section 2.2 yields a finite set of $K=8$ representative traffic-demand scenarios, $\mathcal{K}=\{0, \ldots, 7\}$, corresponding to synthetic data and a clustered pNEUMA time window with a distinct spatial flow pattern (e.g., different directional imbalances or overall loading).

For a fixed MARL policy $\pi_{\theta}$ and a given scenario $k \in \mathcal{K}$, we define

$$
J_{k}(\theta)=\mathbb{E}\left[R(\tau) \mid \text { scenario } k, \pi_{\theta}\right],
$$

as the expected return when the network is operated under that scenario, where $\tau$ denotes a rollout trajectory and $R(\tau)$ its cumulative reward (a negative delay-based proxy). From these per-scenario returns we derive two evaluation metrics:

$$
J_{\text {avg }}(\theta)=\frac{1}{K} \sum_{k \in \mathcal{K}} J_{k}(\theta), \quad J_{\text {worst }}(\theta)=\min _{k \in \mathcal{K}} J_{k}(\theta) .
$$

Here $J_{\text {avg }}$ captures typical performance across the eight scenarios, while $J_{\text {worst }}$ captures performance under the most challenging one.

In our experiments, the baseline MARL controller is trained only under the synthetic, spatially balanced demand described in Section 2; its $J_{k}(\theta), J_{\text {avg }}(\theta)$, and $J_{\text {worst }}(\theta)$ on the traffic-demand scenarios are therefore purely evaluation quantities, not the objective it was optimized for. As a result, the baseline may perform well near its training distribution but degrade markedly on some of the data-driven scenarios, leading to a low $J_{\text {worst }}$.

Our goal in the remainder of this section is to improve $J_{\text {worst }}(\theta)$ and, ideally, to also improve (or at least preserve) $J_{\text {avg }}(\theta)$ by retraining the MARL policy under trafficdemand patterns that are deliberately chosen to be difficult. To this end, we introduce a CB-WCE that adaptively reweights the traffic-demand scenarios so that training is increasingly focused on those that induce high delay. The estimator itself and its integration with PPO are described next in Sections 3.2-3.3.

### 3.2 Contextual-bandit worst-case estimator

To improve the worst-case performance in (3), we introduce a worst-case estimator that operates on a slower timescale than the traffic-signal MARL controller. Conceptually, this agent plays an adversarial role: for a fixed signal-control policy $\pi_{\theta}$, it tries to select traffic-demand patterns that maximize network-wide congestion, so that subsequent updates of $\pi_{\theta}$ are biased toward difficult conditions.

Observation. The estimator acts once every 600 s, i.e., once per traffic "window", while the traffic-light agents act every simulation second. At the end of window $\tau$, we summarize the recent network state by an 18-dimensional feature vector $s_{\tau} \in \mathbb{R}^{18}$, constructed from the average speed and average density at each of the nine intersections (two scalars per intersection). This compact summary provides coarse information about where congestion currently occurs in the grid.

Action. Given the window-level observation $x_{\tau}$, the estimator outputs a non-negative weight vector

$$
w_{\tau} \in \mathbb{R}_{\geq 0}^{8}, \quad \sum_{k=1}^{8} w_{\tau, k}=1 .
$$

with one component $w_{\tau, k}$ for each of the $K=8$ trafficdemand scenarios. In practice, $w_{\tau}$ is the output of the trained neural network. These weights define a mixed demand pattern for the next 600s by combining the base inflow vectors $\left\{\lambda^{(k)}\right\}_{k=1}^{8}$ extracted from the inflow data:

$$
\lambda_{\operatorname{mix}}\left(w_{\tau}\right)=\sum_{k=1}^{8} w_{\tau, k} \lambda^{(k)} .
$$

The resulting mixed inflows are then applied in the SUMO/Flow environment for the duration of the next window.

Reward. During window $\tau+1$, the MARL traffic-light policy $\pi_{\theta}$ is applied at every second while demand is generated according to $\lambda_{\text {mix }}\left(w_{\tau}\right)$. Over this window, we accumulate the total waiting time of all vehicles in the network, $r_{\tau}^{\mathrm{CB}}=\sum_{v}$ wait_time $_{v}$, where wait_time ${ }_{v}$ is the time vehicle $v$ spends queued in this time window $\tau$. The CB-WCE seeks to maximize this cumulative waiting time, in contrast to the signal controller, which aims to minimize delay.

The worst-case estimator's policy $\pi_{\psi}(w \mid s)$ is parameterized by a neural network and trained with a policy-gradient method. Here, $\pi_{\psi}\left(w_{\tau} \mid s_{\tau}\right)$ denotes a probability distribution over a weight vector for different traffic-demand scenarios, conditioned on the current local observation. As shown in Algorithm 1, training is carried out with $\theta$ frozen at $\theta_{0}$, using tuples $\left(s_{\tau}, w_{\tau}, r_{\tau}^{\mathrm{CB}}\right)$ collected over successive

```
Algorithm 1 Contextual-bandit worst-case estimator
    Input: OD-based group distributions \(\left\{\lambda^{(k)}\right\}_{k=1}^{8}\);
    traffic-light controller policy \(\pi_{\theta}\); window length \(T_{\text {win }}\);
    learning rate \(l_{\psi}\); episode horizon \(H_{\mathrm{W}}\); replay buffer
    \(\mathcal{D}_{w}\).
    Output: Worst-case estimator policy \(\pi_{\psi^{*}}(w \mid s)\).
    Initialize policy parameters \(\psi\) and buffer \(\mathcal{D}_{w} \leftarrow \emptyset\).
    for episode \(=1, \ldots, K\) do
        Reset SUMO/Flow network.
        Warm up under a random mixture of \(\left\{\lambda^{(k)}\right\}\).
        Compute initial observation \(s_{0}\)
        for group window index \(\tau=0, \ldots\), until \(\mathcal{D}_{w}\) do
            Sample weights \(w_{\tau} \sim \pi_{\psi}\left(\cdot \mid s_{\tau}\right)\).
            Construct group \(\lambda_{\text {mix }}\left(w_{\tau}\right)=\sum_{k=1}^{8} w_{\tau, k} \lambda^{(k)}\).
            Apply \(\lambda_{\text {mix }}\left(w_{\tau}\right)\) for the next \(T_{\text {win }}\) seconds.
            Initialize window reward \(r_{\tau}^{\mathrm{CB}} \leftarrow 0\).
            for \(t=1, \ldots, T_{\text {win }}\) do
                for each intersection \(i \in \mathcal{I}\) do
                    Observe \(o_{t}^{i}\) and select \(a_{t}^{i} \sim \pi_{\theta_{0}}\left(\cdot \mid o_{t}^{i}\right)\).
                end for
                Apply \(\left(a_{t}^{i}\right)_{i \in \mathcal{I}}\) under demand \(\lambda_{\text {mix }}\left(w_{\tau}\right)\).
                Compute waiting time \(t_{\text {wait }}\) of each vehicle at \(t\).
                Accumulate \(r_{\tau}^{\mathrm{CB}} \leftarrow r_{\tau}^{\mathrm{CB}}+t_{\text {wait }}\).
            end for
            Compute next estimator observation \(s_{\tau+1}\).
            Store \(\left(s_{\tau}, w_{\tau}, r_{\tau}^{\mathrm{CB}}, s_{\tau+1}\right)\) in \(\mathcal{D}_{w}\).
        end for
        Sample mini-batch \(B \sim \mathcal{D}_{w}\).
        Update \(\psi \leftarrow \psi+l_{\psi} \nabla_{\psi} J_{\mathrm{CB}}(\psi ; B)\).
    end for
```

windows. Given a mini-batch $B$ sampled from the replay buffer $\mathcal{D}_{w}$, we define the contextual-bandit objective

$$
J_{\mathrm{CB}}(\psi ; B):=\frac{1}{|B|} \sum_{\left(s_{\tau}, w_{\tau}, r_{\tau}^{\mathrm{CB}}, s_{\tau+1}\right) \in B} r_{\tau}^{\mathrm{CB}} \log \pi_{\psi}\left(w_{\tau} \mid s_{\tau}\right),
$$

and update the estimator parameters via ascending the stochastic gradient $\nabla_{\psi} J_{\mathrm{CB}}(\psi ; B)$., yielding a policy $\pi_{\psi^{*}}$ that focuses on adverse traffic-demand mixtures. In the subsequent DR-MARL phase (Section 3.3), the worstcase estimator's policy $\pi_{\psi^{*}}$ is kept fixed and used only to generate demand sequences.

### 3.3 DR-MARL training with a frozen worst-case estimator

We now describe how the CB-WCE is used to obtain a DR-MARL controller. As shown in Algorithm 2, after training the baseline MARL controller $\pi_{\theta_{0}}$ on the synthetic, spatially balanced demand (Section 2.2) and training the contextual-bandit estimator $\pi_{\psi^{*}}(w \mid x)$ against this frozen baseline (Section 3.2), we initialize the DR-MARL controller with $\theta=\theta_{0}$ and perform an additional PPO finetuning phase in which only $\theta$ is updated. The CB-WCE $\pi_{\psi^{*}}$ is kept fixed and serves as a scheduler that selects mixed demand patterns during this retraining.
During DR-MARL fine-tuning, each training episode is partitioned into windows of length $T_{\text {win }}=600 \mathrm{~s}$. At the beginning of window $\tau$, we compute the observation $x_{\tau}$ (average speed and density at each intersection over the preceding window, or over an initial warm-up period for $\tau=0$ ) and query the frozen estimator to obtain demand

```
Algorithm 2 DR-MARL with a worst-case estimator
    Input: Worst estimator \(\pi_{\psi^{*}}(w \mid x)\); baseline MARL
    policy parameters \(\theta_{0}\); OD-based group distributions
    \(\left\{\lambda^{(k)}\right\}_{k=1}^{8}\) window length \(T_{\text {win }}\); episode horizon \(H_{\mathrm{DR}}\);
    PPO learning rate \(l_{\theta}\).
    Output: Distributionally robust MARL policy \(\pi_{\theta^{*}}\).
    Initialize policy parameters \(\theta \leftarrow \theta_{0}\) and replay buffer
    \(\mathcal{D}_{\theta}\).
    for episode \(=1, \ldots, K_{\mathrm{DR}}\) do
        Reset SUMO/Flow network.
        Warm up using a random mixture of \(\left\{\lambda^{(k)}\right\}\).
        Compute initial estimator observation \(x_{0}\).
        for group window index \(\tau=0, \ldots\), until \(H_{\mathrm{DR}}\) do
            Sample actions \(w_{\tau} \sim \pi_{\psi^{*}}\left(\cdot \mid x_{\tau}\right)\).
            Construct group \(\lambda_{\text {mix }}\left(w_{\tau}\right)=\sum_{k=1}^{8} w_{\tau, k} \lambda^{(k)}\).
            Apply \(\lambda_{\text {mix }}\left(w_{\tau}\right)\) for the next \(T_{\text {win }}\) seconds.
            for \(t=1, \ldots, T_{\text {win }}\) do
                for each intersection \(i \in \mathcal{I}\) do
                    Observe \(o_{t}^{i}\) and sample \(a_{t}^{i} \sim \pi_{\theta}\left(\cdot \mid o_{t}^{i}\right)\).
                end for
                Apply \(\left(a_{t}^{i}\right)_{i \in \mathcal{I}}\) under demand \(\lambda_{\text {mix }}\left(w_{\tau}\right)\).
                Compute \(r_{t}\) and next observations \(\left\{o_{t+1}^{i}\right\}_{i \in \mathcal{I}}\).
                Store \(\left(\left\{o_{t}^{i}\right\}_{i \in \mathcal{I}},\left\{a_{t}^{i}\right\}_{i \in \mathcal{I}}, r_{t},\left\{o_{t+1}^{i}\right\}_{i \in \mathcal{I}}\right)\) in \(\mathcal{D}_{\theta}\).
            end for
            Compute next estimator observation \(x_{\tau+1}\).
        end for
        Sample mini-batch \(B \sim \mathcal{D}_{\theta}\).
        Update \(\theta \leftarrow \theta+l_{\theta} \nabla_{\theta} J(\theta ; B)\).
    end for
```

weights $w_{\tau} \sim \pi_{\psi^{*}}\left(\cdot \mid x_{\tau}\right)$, which define the mixed demand pattern $\lambda_{\text {mix }}\left(w_{\tau}\right)$ for the upcoming $T_{\text {win }}$ seconds. Within this window, the MARL controller applies actions $a_{t}^{i} \sim$ $\pi_{\theta}\left(\cdot \mid o_{t}^{i}\right)$ at every intersection $i$ each simulation second, while vehicles are generated according to $\lambda_{\text {mix }}\left(w_{\tau}\right)$ and rewards $r_{t}$ are collected exactly as in the baseline setup. After all windows of an episode have been simulated, the resulting trajectory contributes to a PPO update of $\theta$ following the same setting in Section 2.3. The policy parameters are then updated by ascending the stochastic gradient $\nabla_{\theta} J(\theta ; B)$. Episodes are repeatedly generated in this two-timescale fashion, so that the traffic-signal policy gradually adapts to the adversarially chosen mixture of demand scenarios.

## 4. EXPERIMENTAL SETUP: 3X3 GRID WITH TRAFFIC DEMAND

### 4.1 Network

As described in Section 2, we use a $3 \times 3$ signalized grid as the testbed. The geometry is based on a contiguous subarea of central Athens covered by the pNEUMA trajectory dataset (Barmpounakis and Geroliminis, 2020): intersection coordinates are taken from the real network and connected by straight links so that block lengths and intersection spacing reflect typical urban values. The grid does not exactly match the true road layout (which includes one-way streets, heterogeneous lane counts, and side roads), but preserves the overall scale and orientation. The construction of traffic demand is detailed in Section 4.2. Each bidirectional road segment is modeled with four lanes per direction to provide sufficient storage under congested conditions. The lane configuration follows a conventional urban design:

- lane 0 (rightmost): straight or right turn (SR),
- lane 1: straight only,
- lanes 2-3: left turns, with lane 3 also allowing U-turns.

In the RL interface, lanes 0-1 are aggregated into a single straight/right (SR) movement and lanes 2-3 into a single left-turn (LT) movement per approach, yielding two aggregated movements (SR, LT) for each of the four approaches (N, S, E, W).

### 4.2 Traffic demand

To train the worst-case estimator and the DR-MARL controller, we expose the network to a small but diverse set of OD demand patterns. All patterns are defined on the 12 outer edges of the $3 \times 3$ grid.
pNEUMA-based pattern. We first construct a single data-driven OD pattern from the pNEUMA trajectory dataset for central Athens (Barmpounakis and Geroliminis, 2020). Vehicle trajectories recorded at 24 fps are mapped to the nine-intersection study area, and for each recording window we count the number of trips between every origin-destination pair. Aggregating the 20 windows and converting counts to hourly rates yields an OD-rate vector that reflects typical flows in the subnetwork. This vector is then normalized to a total demand of 5000 veh/h and used as the pNEUMA-based scenario.

Synthetic patterns. The aggregated pNEUMA pattern is relatively balanced and does not cover strongly directional or highly congested cases by itself. To probe robustness under a wider range of conditions, we therefore design seven additional synthetic OD patterns. Each pattern is a 12 × 12 OD matrix with the same total inflow of 5000 veh $/ \mathrm{h}$, but with different spatial structure: one nearly uniform pattern, inbound and outbound patterns concentrating flow toward or away from the central area, north-south and east-west corridor patterns, and two diagonal "cross-town" patterns. Small random perturbations are added to avoid perfectly regular grids while keeping flows non-negative.

Scenario set. Together, the one pNEUMA-based pattern and the seven synthetic patterns form eight base demand scenarios. This set constitutes the scenario index $\mathcal{K}$ used in Section 3: during worst-case estimator training and DR-MARL fine-tuning, the estimator selects or mixes these scenarios to generate the traffic demand applied in simulation.

### 4.3 Training protocol

For the baseline MARL controller, we use an episode horizon of $H=900 \mathrm{~s}$, matching the pNEUMA window length. Each training iteration collects $N_{\text {roll }}=10$ rollouts, yielding a total simulated time of $H \times N_{\text {roll }}=9000 \mathrm{~s}$ per iteration. Training is ran for 3000 iterations. The policy is initialized randomly and learns from scratch, without any pre-training or imitation.

For the CB-WCE, we use longer episodes that span multiple 600 s windows so that the estimator can observe the effect of its scenario-selection decisions. An episode horizon of $H_{\text {WCE }}=9600 \mathrm{~s}$ is used, with $N_{\text {roll }}^{\mathrm{WCE}}=8$ rollouts per training iteration and a total of 50 training iterations. In all cases, the per-window duration remains 600 s, and the eight traffic-demand scenarios are switched according to the estimator's weights as described in Section 4.2.

For the final DR-MARL model, we adopt the same multiwindow structure as for the worst-case estimator so that the policy is trained under demand that can change every 600 s. An episode horizon of $H_{D R}=9600 \mathrm{~s}$ is used, with $N_{\text {roll }}^{\mathrm{DR}}=2$ rollouts per training iteration and a total of 400 training iterations. The DR-MARL policy is initialized from the trained baseline MARL controller and further updated under the adaptive scenario selection described in Section 3.3.

### 4.4 Baselines and Evaluation Metrics

In our experiments we compare two controllers:

- PPO MARL: the expectation-maximizing multiagent PPO controller described in Section 2.
- DR-MARL: the same PPO architecture retrained with the CB-WCE, using the eight traffic-demand scenarios.

We evaluate performance using standard network-level traffic metrics:

- Queue length: total number of queued vehicles.
- Average speed: mean vehicle speed over all vehicles.

To evaluate performance over the eight traffic-demand groups, we compute the horizon-average of each metric for every group and report the per-group improvement of DR-MARL over the baseline. The corresponding evaluation results will be presented in the following section.

## 5. RESULTS AND DISCUSSION

### 5.1 Results

We compare the baseline MARL controller and the DR-MARL controller on the seven synthetic trafficdemand groups introduced in Section 3.1 (groups 0-6), the pNEUMA traffic demand introduction in Section 3.1 (group 7), and on one additional group derived from the enriched Sioux Falls scenario (Chakirov and Fourie, 2014) (group 8). For the latter, we consider a subnetwork in Sioux Falls that is consistent with our $3 \times 3$ grid and normalize the total demand to 5000 veh/h. The DR-MARL controller is trained on the distribution groups defined in Section 4.2, whereas the baseline MARL controller is trained on the distribution defined in Section 2.2; the Sioux Falls-based group is used exclusively for evaluation as an independent, previously unseen demand pattern for both controllers. For each controller and each group $k \in\{0, \ldots, 8\}$, we run 10 independent evaluation rollouts of length $H_{\text {eval }}=3600 \mathrm{~s}$. During a rollout, the demand is fixed to group $k$ for the full horizon, the learned policy is kept fixed, and only the stochasticity in vehicle generation and microscopic dynamics varies across rollouts. For every group and controller, we then compute the horizon-average

![](https://cdn.mathpix.com/cropped/c8ddaaff-4ebb-4486-a684-c7b17009e612-6.jpg?height=420&width=877&top_left_y=247&top_left_x=1060)
Fig. 2. Network-wide queue length over time for each demand group under the baseline MARL controller.

![](https://cdn.mathpix.com/cropped/c8ddaaff-4ebb-4486-a684-c7b17009e612-6.jpg?height=420&width=877&top_left_y=820&top_left_x=1060)
Fig. 3. Network-wide queue length over time for each demand group under the DR-MARL controller.

of the two metrics in Section 4.4: average queue length and average speed, averaged again over the 10 rollouts.

Figures 2-3 show the evolution of network-wide queue length over time for all nine groups under the baseline MARL controller and the DR-MARL controller. Each coloured line corresponds to the per-timestep mean queue length (over 10 rollouts) for a single demand group. Under the baseline MARL controller, queues diverge substantially across groups and reach the highest levels for group 7, with several other groups also sustaining long queues. Under DR-MARL, the curves are consistently shifted downward: all groups stabilize at noticeably lower queue levels, with group 5 being the heaviest but still far below the baseline MARL controllers worst case. The unseen Sioux Falls group (group 8) behaves similarly to the training groups and also exhibits a clear reduction in queues under DR-MARL.

Figures 4 and 5 report the corresponding average speeds. Under the baseline MARL controller, steady-state speeds vary between roughly 4.5 m/s to 7 m/s depending on the group, with groups 6 and 7 performing worst. Under DR-MARL, all nine groups attain higher steady-state speeds, typically around 8 m/s or above, with only group 5 clearly below this level. The Sioux Falls group again follows this pattern, confirming that the DR-MARL policy generalises better than the baseline to an unseen demand distribution.

Table 1 summarizes these results numerically by reporting, for each group, the horizon- and rollout-averaged queue length and average speed under both controllers. The DR-MARL controller substantially reduces the average queue length for all groups and at the same time increases the average speed in every group.

![](https://cdn.mathpix.com/cropped/c8ddaaff-4ebb-4486-a684-c7b17009e612-7.jpg?height=423&width=879&top_left_y=244&top_left_x=137)
Fig. 4. Network-wide average speed over time for each demand group under the baseline MARL controller.

![](https://cdn.mathpix.com/cropped/c8ddaaff-4ebb-4486-a684-c7b17009e612-7.jpg?height=420&width=882&top_left_y=806&top_left_x=137)
Fig. 5. Network-wide average speed over time for each demand group under the DR-MARL controller.

Table 1. Comparison of MARL and DR-MARL performance per group (horizon-and-rolloutaveraged).
| groups | queue length |  | average speed |  |
| :--- | :--- | :--- | :--- | :--- |
|  | MARL | DR-MARL | MARL | DR-MARL |
| 0 | 72.287 | 40.137 | 6.882 | 8.411 |
| 1 | 70.318 | 39.959 | 6.925 | 8.404 |
| 2 | 76.829 | 35.250 | 6.297 | 8.571 |
| 3 | 76.062 | 38.528 | 5.429 | 8.358 |
| 4 | 67.008 | 40.250 | 6.105 | 8.347 |
| 5 | 64.620 | 51.302 | 5.647 | 6.524 |
| 6 | 60.094 | 39.914 | 4.714 | 8.330 |
| 7 | 105.153 | 32.932 | 4.910 | 8.685 |
| 8 | 65.711 | 38.372 | 6.795 | 8.353 |


Table 2 reports the relative change of DR-MARL with respect to the baseline (percentage decrease in queue length and percentage increase in average speed). Queue length decreases by roughly 21-69 \% across groups, with the largest reduction in group 7 (-68.68\%). Average speed increases by roughly 16-77\%, with the largest gains in groups 6 and 7 (about +76.7\%). For the unseen Sioux Falls group (group 8), DR-MARL reduces queues by about 41.6 \% and increases speed by about 22.9 \%.

As discussed in Section 3.1, our main interest lies in improving the worst-case performance $J_{\text {worst }}$ across demand groups. From Table 1, we identify group 7 as the worstperforming group in terms of average queue length and group 6 as the worst for average speed under the baseline MARL controller, whereas group 5 is the worst group for both metrics under the DR-MARL controller. Comparing these worst cases, the DR-MARL controller reduces the worst observed average queue length by about 51.2\% (baseline group 7 vs. DR-MARL group 5) and increases

Table 2. Relative decrease in queue length and increase in average speed of DR-MARL compared to MARL (in \%).
| groups | queue length | average speed |
| :--- | :--- | :--- |
|  | decrease | increase |
| 0 | -44.475 | 22.208 |
| 1 | -43.173 | 21.344 |
| 2 | -54.119 | 36.104 |
| 3 | -49.346 | 53.956 |
| 4 | -39.933 | 36.722 |
| 5 | -20.611 | 15.536 |
| 6 | -33.581 | 76.690 |
| 7 | -68.682 | 76.693 |
| 8 | -41.605 | 22.931 |


![](https://cdn.mathpix.com/cropped/c8ddaaff-4ebb-4486-a684-c7b17009e612-7.jpg?height=420&width=877&top_left_y=804&top_left_x=1060)
Fig. 6. Queue length over time for the worst-performing baseline group and the worst-performing DR-MARL group.

![](https://cdn.mathpix.com/cropped/c8ddaaff-4ebb-4486-a684-c7b17009e612-7.jpg?height=423&width=879&top_left_y=1389&top_left_x=1058)
Fig. 7. Average speed over time for the worst-performing baseline group and the worst-performing DR-MARL group.

the worst observed average speed by about 38.4\% (baseline group 6 vs. DR-MARL group 5). Figures 6 and 7 visualize the evolution of queues and speeds over time for these worst-case baseline and DR-MARL groups. The DRMARL trajectories maintain substantially lower queues and higher speeds over most of the horizon, indicating that the contextual-bandit reweighting improves the policy precisely on its most challenging scenarios.

### 5.2 Discussion

The results show that distributionally robust retraining with the contextual-bandit estimator improves both typical and worst-case performance: DR-MARL reduces queues and increases speeds across all nine demand groups, including the unseen Sioux Falls pattern, with large gains on the baseline's most challenging groups. These improvements are obtained without modifying the MARL archi-
tecture or reward, but solely by changing which demand patterns the policy encounters during fine-tuning. At the same time, Figures 6 and 7 show that the shaded regions for the two controllers overlap slightly, meaning that while DR-MARL is better for most rollouts and most of the horizon, some individual rollouts perform similarly to, or marginally worse than, the baseline MARL controller. This residual overlap is expected given the stochastic nature of the simulations and the finite set of demand groups used during training.

## 6. CONCLUSION AND OUTLOOK

We studied distributionally robust multi-agent reinforcement learning for traffic-signal control on a 3 × 3 grid calibrated from the pNEUMA dataset. Building on a baseline MARL controller, we introduced a CB-WCE that runs on a slower time scale, observing aggregate speed and density and selecting mixture weights over eight demand scenarios. These mixtures are used during fine-tuning, improving robustness without changing the MARL architecture or reward in the SUMO/Flow environment.

Numerical experiments on nine distinct traffic-demand patterns show that the DR-MARL controller improves both typical and worst-case performance compared to the baseline. Across nine demand patterns (including an unseen Sioux Falls-based distribution), DR-MARL reduces horizon-averaged queues and increases average speeds, with group-wise improvements of about 21-69, \% in queue length and 16-77, \% in speed, corresponding to a higher $J_{\text {avg }}$ and a clear improvement in $J_{\text {worst }}$. Some rolloutlevel overlap between the two controllers remains, but the overall distribution of outcomes shifts markedly in a favourable direction.

The present study has several limitations. Robustness is assessed on a finite set of hand-crafted demand scenarios on a stylized $3 \times 3$ grid, which restricts the diversity of operating conditions and network structures that are represented. In addition, the worst-case estimator is trained only against the baseline MARL controller and then kept fixed during DR-MARL fine-tuning, so the demand patterns it selects reflect worst cases of the baseline rather than those of the improved controller. Extending the framework to larger and more heterogeneous networks, and allowing the worst-case estimator to adapt to the evolving DR-MARL policy, is left for future work.

## REFERENCES

Barmpounakis, E.N. and Geroliminis, N. (2020). On the new era of urban traffic monitoring with massive drone data: The pNEUMA large-scale field experiment. Transportation Research Part C: Emerging Technologies, 111, 50-71.
Chakirov, A. and Fourie, P.J. (2014). Enriched sioux falls scenario with dynamic and disaggregate demand. Arbeitsberichte Verkehrs-und Raumplanung, 978.
Cohen, A.J., Ross Anderson, H., Ostro, B., Pandey, K.D., Krzyzanowski, M., Künzli, N., Gutschmidt, K., Pope, A., Romieu, I., Samet, J.M., et al. (2005). The global burden of disease due to outdoor air pollution. Journal of Toxicology and Environmental Health, Part A, 68(13-14), 1301-1307.
Dijkstra, L., Florczyk, A.J., Freire, S., Kemper, T., Melchiorri, M., Pesaresi, M., and Schiavina, M. (2021). Applying the degree of urbanisation to the globe: A new harmonised definition reveals a different picture of global urbanisation. Journal of Urban Economics, 125, 103312.
Faheem, H.B., Shorbagy, A.M.E., and Gabr, M.E. (2024). Impact of traffic congestion on transportation system: Challenges and remediations-a review. Mansoura Engineering Journal, 49(2), 18.
Hashimoto, T., Srivastava, M., Namkoong, H., and Liang, P. (2018). Fairness without demographics in repeated loss minimization. In Proceedings of the 35th International Conference on Machine Learning (ICML), Stockholm, Sweden, 1929-1938.
Huang, S.C., Lin, K.E., Kuo, C.Y., Lin, L.H., Sayin, M.O., and Lin, C.W. (2023). Reinforcement-learningbased job-shop scheduling for intelligent intersection management. In Proceedings of the Design, Automation \& Test in Europe Conference \& Exhibition (DATE), Antwerp, Belgium, 1-6.
Hunt, P., Robertson, D., Bretherton, R., and Royle, M.C. (1982). The SCOOT on-line traffic signal optimisation technique. Traffic Engineering \& Control, 23(4), 190-192.
Krajzewicz, D., Erdmann, J., Behrisch, M., and Bieker, L. (2012). Recent development and applications of SUMO - simulation of urban MObility. International Journal on Advances in Systems and Measurements, 5(3\&4), 128-138.
Liu, G., Iloglu, S., Caldara, M., Durham, J.W., and Zavlanos, M.M. (2025). Distributionally robust multiagent reinforcement learning for dynamic chute mapping. In Proceedings of the 42nd International Conference on Machine Learning (ICML), Vancouver, Canada, 38722-38743.
Luk, J. (1984). Two traffic-responsive area traffic control methods: SCAT and SCOOT. Traffic Engineering \& Control, 25(1), 14-22.
Sagawa, S., Koh, P.W., Hashimoto, T., and Liang, P. (2020). Distributionally robust neural networks for group shifts: On the importance of regularization for worst-case generalization. In Proceedings of the 8th International Conference on Learning Representations (ICLR), Virtual.
Schulman, J., Wolski, F., Dhariwal, P., Radford, A., and Klimov, O. (2017). Proximal policy optimization algorithms. arXiv. ArXiv:1707.06347.
Stevanovic, A. (2010). Adaptive traffic control systems: Domestic and foreign state of practice. Technical report, National Cooperative Highway Research Program (NCHRP) Synthesis 403.
Sutton, R.S. and Barto, A.G. (1998). Reinforcement learning: An introduction. MIT Press, Cambridge, MA.
Wu, C., Kreidieh, A.R., Parvate, K., Vinitsky, E., and Bayen, A.M. (2022). Flow: A modular learning framework for mixed autonomy traffic. IEEE Transactions on Robotics, 38(2), 1270-1286.
Zhang, Y., Yu, Z., Zhang, J., Wang, L., Luan, T.H., Guo, B., and Yuen, C. (2023). Learning decentralized traffic signal controllers with multi-agent graph reinforcement learning. IEEE Transactions on Mobile Computing, 23(6), 7180-7195.

