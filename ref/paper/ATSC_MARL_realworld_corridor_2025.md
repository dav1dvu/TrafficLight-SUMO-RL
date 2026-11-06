# Adaptive Traffic Signal Control based on Multi-Agent Reinforcement Learning. Case Study on a Simulated Real-World Corridor 

Dickens Kakitahi Kwesiga ${ }^{1}$, Angshuman Guin ${ }^{1}$, Michael Hunter ${ }^{1}$


#### Abstract

Previous studies that have formulated reinforcement learning (RL) algorithms for adaptive traffic signal control have mainly been limited to single intersection control and very simplified signal timing plans. RL approaches remain untested for the more complex, coordinated and realistic field signal control scenarios. The current study attempts to address these gaps and formulates a multi-agent proximal policy optimization (MA-PPO) algorithm to implement adaptive and coordinated traffic control along an arterial corridor. The formulated MA-PPO has a centralized-critic architecture under a centralized training and decentralized execution framework. Agents are designed to allow selection and implementation of up to eight signal phases, as commonly implemented in field controllers. The formulated algorithm is tested on a simulated real-world seven intersection corridor. The speed of convergence for each agent was found to depend on the size of the action space, which depends on the number and sequence of signal phases. The performance of the formulated MA-PPO adaptive control algorithm is compared with the field implemented actuated-coordinated signal control (ASC), modeled using PTV-Vissim®-MaxTime® software in the loop simulation (SILs). The trained MA-PPO performed significantly better than the ASC for all movements. Compared to ASC the MA-PPO showed 2\% and 24\% improvements in travel time in the primary and secondary coordination directions, respectively. For cross streets movements MA-PPO also showed significant crossing time reductions. Volume sensitivity experiments revealed that the formulated MA-PPO demonstrated good stability, robustness, and adaptability to changes in traffic demand.


Index Terms- adaptive traffic control, Multi-agent reinforcement learning, proximal policy optimization, software in the loop simulation, traffic simulation

[^0]
## I. INTRODUCTION

Wwaser weal aspart att " woul wass was ways asplet
aspart atpate atp asplet aspart aspart and aspart aspacturit away aspart aspart awayaspart atp "

## "

" atp asper assamer aspart asper assum y k now assum away ass are away y "

Several studies have formulated and tested RL-based adaptive traffic signal control algorithms in simulation environments. These studies show that RL-based algorithms can potentially outperform conventional fixed and actuated signal timing [3], [4], [5], [6], [7], [8], [9], [10], [11], [12]. A few recent efforts have attempted to extend RL-based traffic control from a single intersection to multiple intersections and networks [8], [13], [14], [15], [16], [17].

Most of the reviewed studies assume simplified signal plans including limiting the number of allowable phases [3], [4], [5], [8], [9], [10], [12], [13], [16], [18], assuming fixed timing sequences [3], [4], [5], [6], [7], [8], [9], [10], [12], [13], [14], [16], [18], [19], [20], fixing the duration or intervals of green for each selected phase or phase combination [4], [8], [14], [21], and utilizing single ring barrier configurations [4], [8], [14], [21], [22], [23], [24]. Therefore, for most part, RL approaches remain untested for the more complex and realistic field signal control scenarios.

The biggest share of reviewed studies formulate and trains RL control agents based on deep q-networks (DQN) and its variations [5], [8], [9], [11], [16], [18], [21], [23], [25], [26], [27], [28]. The reviewed MARL studies are almost universally based on DQN [13], [14], [15], [17], [19], [27], [29]. However, recent literature shows that policy gradient based methods show better performance and convergence, especially in partially observable environments [30], [31]. In a study intriguingly entitled "the surprising effectiveness of PPO in cooperative multi-agent games", the authors compared the performance of multi-agent proximal policy optimization (PPO) and other centralized training decentralized execution (CTDE) algorithms, including Q-mix, for four multi-agent environments [31]. PPO showed comparable or superior performance and required minimum hyperparameter tuning compared to other algorithms.

Signal coordination is at the heart of arterial traffic flow optimization. A key objective of MARL-based traffic control algorithms is to promote cooperation between individual intersection agents to progress traffic through adjacent intersections. There is a very limited number of studies for MARL-based traffic control. Of the few studies, some have developed q-mix based algorithms [13], [14], [15], [19]. decomposition (VDN) [27], [32] while others have formulated independent q-learning algorithms [17], [29]. However, as indicated above, policy gradient (PG) algorithms, such as MA-PPO, are likely to achieve better performance in partially observable multi-agent environments compared to value-based methods [1], [30].

## B. Problem Definition and Objectives

The current study formulates a multi-agent proximal policy optimization (MA-PPO) adaptive signal control algorithm and tests the algorithm on a simulated real-world corridor with field traffic volumes and geometry. The study seeks to overcome limitations identified in the literature, such as: (a) most studies are limited to single intersection control, (b) the few multiple intersections studies have almost universally formulated value-based RL algorithms, and (c) most studies utilize highly simplified signal control. Reinforcement learning approaches remain largely untested for more complex and normally coordinated real-world signal timing plans.

The formulated MA-PPO has a centralized critic architecture in which each agent is formulated with an actor network that selects independent actions conditioning on local observations and a centralized critic that estimates the agent's value function conditioning on global observations. All agents are formulated to allow the selection and implementation of up to eight signal phases, as commonly implemented in field controllers. For the test corridor and field measured traffic volumes, the performance of the formulated MA-PPO is compared against field implemented actuated-coordinated signal timings modeled using software in the loop simulation (SILs). To test the robustness of the formulated algorithm, sensitivity experiments are performed with volumes adjusted (a) upwards by 5\% and (b) downwards by 10\% from the field measured volumes

## II. METHODOLOGY

## A. Proximal Policy Optimization (PPO) Overview

## 1. Single Agent PPO

Central to much of RL theory and most RL algorithms are value functions. Value functions are used to define the expected returns of individual states and actions. The state value function, $V^{\pi}(s)$, gives the expected returns starting from state ( $s$ ), and following the policy ( $\pi$ ) thereafter. The action value function, $Q^{\pi}(s, a)$, gives the expected returns starting from state ( $s$ ), taking action ( $a$ ), and following the policy thereafter. Thus, the state value function is the expected value across all action value functions, for all possible actions under a given policy.

RL algorithms fall under broad categories of value-based methods and policy-based methods. Value-based methods learn value functions and to select actions, the agent follows a policy derived from the learned value function. In deep RL, value-based methods such as DQN learn parameterized value-functions using neural networks. Policy-based based methods directly learn parametrized policy functions. Policy-based methods can easily learn stochastic policies which comes with several advantages, including (a) better performance under partially observable environments, and (b) better convergence properties as the action probabilities change smoothly as a function of learned parameters because policies are parameterized with continuous values [30]. PG algorithms are policy-based algorithms in which gradient-based optimization is used to optimize the policy parameters.

PPO belongs to a family of PG algorithms called actor-critic. Actor-critic algorithms have an actor network that learns a parameterized policy function to select actions and a critic network that learns a parameterized value function to evaluate the actions selected by the actor network. For discrete action spaces, on the forward pass, the actor network takes the environment state as input and outputs a probability distribution over the discrete action set. During training PG methods compute gradients of the loss function and optimize the policy parameters to follow the direction of higher expected returns. Returns are evaluated by value functions, $V^{\pi}(s)$ and $q^{\pi}(s, a)$. The foundational actor-critic algorithm
called advantage actor critic (A2C) computes estimates of advantage, $\operatorname{Adv}(s, a)$ using

$$
\begin{gathered}
A d v(s, a)=Q(s, a)-V(s)= \\
\left\{\begin{array}{c}
r^{t} \\
r^{t}+\gamma V\left(s^{t+1}\right)-V\left(s^{t}\right) \text { otherwise }
\end{array}\right.
\end{gathered}
$$

to guide policy gradients. In (1), $r^{t}$ is the reward at time step, $t$ with all other parameters already defined. Equations (1) - (4), and (7) are adapted from [1] while (5) and (6) are adapted from[33]. In both cases the notation is modified.

Gradients are computed from the gradient theorem as in

$$
\nabla_{\varphi} J(\varphi)=E_{s \sim \operatorname{Pr}(. \mid \pi), a \sim \pi(. \mid s ; \varphi)}\left[Q^{\pi}(s, a) \frac{\nabla_{\varphi} \pi(a \mid s ; \varphi)}{\pi(a \mid s ; \varphi)}\right]
$$

where J is the function measuring the quality of policy, $\operatorname{Pr}(. \mid \pi)$ represents the state visitation probability under the policy $\pi, s$ is the state, and $\varphi$ are the policy parameters [1].

The actor loss, $L(\varphi)$ is computed as in

$$
\mathrm{L}(\varphi)=-\operatorname{Adv}\left(s^{t}, a^{t}\right) \log \pi\left(a^{t} \mid s^{t} ; \varphi\right)
$$

with all terms defined previously.
On a forward pass, the critic takes the state as input and outputs a single value of the state value function. The critic optimization loss $L(\vartheta)$ is the squared error of the value estimate and the bootstrapped target estimate $y^{t}$ as in

$$
\begin{gathered}
L(\vartheta)=\left(y^{t}-V\left(s^{t} ; \vartheta\right)\right) \\
y^{t}=\left\{\begin{array}{l}
r^{t} \\
r^{t}+\gamma V^{\pi}\left(s^{t+1} ; \vartheta\right)
\end{array}\right. \text { is terminal } \\
r^{t}+\gamma \text { otherwise }
\end{gathered}
$$

where $\vartheta$ are the parameters of the critic network.
A potential challenge of PG methods is a significant change in policy from any individual gradient update which can result in instability. Trust region policy Optimization (TRPO) formulated by [34] and PPO formulated by [33] try to mitigate this risk. PPO builds on TRPO to formulate a computationally efficient surrogate objective function based on importance sampling weights, $\rho(\mathrm{s}, \mathrm{a})$ which is defined as the fraction of probabilities of selecting an action (a) in state (s) for the new and old policies as in.

$$
\rho(s, a)=\frac{\pi_{\text {new }}(a \mid s ; \varphi)}{\pi_{\text {old }}(a \mid s)}
$$

The loss function $L(\varphi)$ is computed by clipping $\rho(\mathrm{s}, \mathrm{a})$ to restrict big changes to the policy for a single gradient update as in

$$
\mathcal{L}(\varphi)=-\min \left(\begin{array}{c}
\rho\left(s^{t}, a^{t}\right) \operatorname{Adv}\left(s^{t}, a^{t}\right) \\
\operatorname{clip}\left(\rho\left(s^{t}, a^{t}\right), 1-\epsilon, 1+\epsilon\right) \operatorname{Adv}\left(s^{t}, a^{t}\right)
\end{array}\right.
$$

In (6), the hyperparameter $\epsilon$ is selected to restrict how much the policy is allowed to change in a single update. Using $\rho(\mathrm{s}, \mathrm{a})$, PPO is able to restrict the magnitude of policy updates and update the policy multiple times using the same data

## 2. Multi-Agent PPO - Centralized Critic

PPO with centralized critic belongs to the CTDE paradigm of MARL. Each agent's actor network selects local actions conditioning on only local observations or local observation histories. The loss function of the actor remains as described earlier. The critic network is only utilized during training and can therefore utilize information that may not be accessible or available during execution. This information can include the full state of the environment and any external data. Fig. 1, adapted from [1], shows the architecture of centralized critic for agent i conditioning on local observations of agent $\mathrm{i}\left(\mathrm{s}_{\mathrm{i}}\right)$ and on observations of all other agents in the environment $\left(\mathrm{s}_{\mathrm{n}}\right.$.i) while still approximating the value function of agent i's policy. In this centralized state value-based critic architecture, each agent i gets a local reward $\mathrm{r}_{\mathrm{i}}$ and does not take actions from other agents as inputs, as in centralized action value-based critic architectures. Despite not taking action inputs, centralized state value-based critics can still approximate advantage functions that provide preference over particular functions [1] and come with much simplicity compared to centralized action value-based critic architectures.

The loss function for agent i's critic is as in

$$
\begin{gathered}
\mathcal{L}\left(\vartheta_{i}\right)=\left(y_{i}-V\left(s_{i}^{t}, s_{n-i}^{t} ; \vartheta_{i}\right)\right)^{2} \\
y_{i}=r_{i}^{t}+\gamma V\left(s_{i}^{t}, s_{n-i}^{t} ; \vartheta_{i}\right)
\end{gathered}
$$

where $\vartheta \mathrm{i}$ are the network parameters, and r is the agent local reward with other variables as defined before.

## B. Definition of State, Action, and Reward Functions

## 1. State Definition

The problem is formulated as a decentralized partially observable Markov decision process (DecPoMDP). At each intersection, the intersection actor network has access to only local observations. The local state has two component vectors, (1) vehicle state $\left(\mathrm{Veh}_{\text {state }}\right)$ and signal state $\left(\mathrm{Sig}_{\text {state }}\right)$. The vehicle state $\mathrm{Veh}_{\text {state }}$ is a vector of the number of vehicles (v) in each lane (n) on each approach (m) as in

$$
\text { Veh }_{\text {state }}=\left[\begin{array}{c}
v_{11} \\
v_{12} \\
\cdot \\
\cdot \\
v_{m n}
\end{array}\right] .
$$

The study assumes the availability of connected vehicle (CV) data or video camera data at the intersection to deduce the total count of vehicles at all the approaches of the intersection. The considered approach distance is the distance to the upstream intersection.

The $\mathrm{Sig}_{\text {state }}$ has entries corresponding to the total number of intersection signal phases ( $\mathrm{n}_{\mathrm{p}}$ ) as in

$$
\text { Sigstate }=\left[\begin{array}{c}
10 \\
0 \\
12 \\
. \\
0
\end{array}\right] .
$$

The entry for phase/s receiving green time are populated with the duration of green that has elapsed while all other entries are populated with zero. For all intersections of the corridor, the study assumes the availability of real time SPaT data which is increasingly ubiquitous.

The state for the centralized critic at intersection $i\left(S c_{i}\right)$ is defined as

$$
\begin{gathered}
S c_{i}=\left[\left[\text { Veh }_{\text {state }_{i}}+\text { Sig }_{\text {state }_{i}}\right]+\right. \\
{\left[\text { Veh }_{\text {state }_{1}}+\text { Sig }_{\text {state }_{1}}+\cdots+\left[\text { Veh }_{\text {state }_{n}}+\text { Sig }_{\text {state }_{n}}\right]\right]}
\end{gathered}
$$

The gloabal state in (10) consists of (1) the local state of the agent which consists of $\mathrm{Veh}_{\text {state }}$ and $\mathrm{Sig}_{\text {state }}$ as defined above and (2) a concatenation of local states at all $n$ other intersections. The local state at the subject intersection $i$ is placed in the first position. It is perhaps worth reiterating that the critic network is only used during training and not during execution. During execution the trained algorithm does not access the global state defined in (10). This allows for flexibility in the information that can be included in the global state, including external data, as this data will not be required during execution.

## 2. Action Definition and Implementation

In this study, at each time $t$, an action is defined as whether the signal keeps the current phase or switches to any other phase in the set of valid phases. When the action changes from remaining in the same phase in time t-1 to selecting a different phase in t, the current phase yellow and red clearance intervals are displayed followed by the minimum green for the next selected phase. Every phase will have set minimum green that must be served, the phase green may be longer but not shorter than the minimum. Yellow and red clearance intervals allow safe termination of the current phase.

As indicated earlier, most of the reviewed studies assume very simplified signal plans. To more realistically replicate the field implemented signal plans, this study defines agent actions based on full dual ring barrier control, with the eight phase configurations as shown in Fig. 2. In dual ring control one phase from each ring is active simultaneously, where Ring 1 consists of phases \{1,2,3,4\} and Ring 2 consists of phases \{5,6,7,8\}. Active phases must not conflict, thus the barriers are defined by the ends of phases [2,6] and [4,8]. When crossing a barrier both rings must change phases simultaneously. Accordingly, there are eight possible discrete actions \{0,1,2,3,4,5,6,7\} corresponding to eight paired phase combinations, \{1,5\},\{1,6\}, \{2,5\}, \{2,6\}, \{3,7\}, \{3,8\}, \{4,7\}, and $\{4,8\}$. Each action represents a compatible phase combination with one phase from each ring. For instance, action 0 calls for phase 1 in ring 1 and phase 5 in ring 2.
[23] describes action selection and implementation with a single ring barrier configuration. Action implementation for the dual ring barrier control in the current study is more complex as allowable actions may be limited at various points throughout the cycle or a phase as shown in Fig. 3. To implement dual ring control the terminology "active phase" to refer to the current phase and "committed phase" to refer to the next selected phase is adopted for each ring. The benefit of tracking active and committed phase is that the only situation these differ is when a phase is in yellow or red clear. Thus, yellow and red clear may be timed without specifically implementing these indications as separate actions. Rather than this approach most recent studies include yellow and red clearance as separate actions in the action set [22], [27], [32]. However, this approach increases in the number of actions, potentially lengthening the training period.

Additionally invalid action masking (IAM) is used to force an agent to select the current active phase when required by signal control constraints. For example, when a phase is in it minimum green, yellow, or clearance intervals, the action must be to maintain the current active phase. IAM is also utilized to implement other constraints, such as implementing the ring barrier constraints. IAM is implemented by replacing logits corresponding to invalid actions with large negative numbers to preclude the selection of these actions.

## 3. Time Step Definition

In implementing RL actions in a simulation environment, there are two time steps being implemented, (1) the simulation time step and (2) the RL algorithm time step. The simulation time step defines the frequency of updating the simulation environment. In the simulation the time step is set to 0.1 second as this provides reasonable flow models and is the fidelity of field signal timing. The MARL algorithm time step defines the frequency of actions by the MARL agents. The size of the MARL algorithm time step ( $\Delta \mathrm{t}$ ) is not constant as defined next. Unless otherwise stated, in this paper, the term time step or variable $\Delta \mathrm{t}$ refers to the MARL algorithm time step. The size of $\Delta \mathrm{t}$ determines the frequency of interaction with the simulation which largely determines the run time and the training duration [23]. It is thus critical to optimize $\Delta \mathrm{t}$ to improve run time efficiency.

To determine the MARL time step $\Delta \mathrm{t}$, the time step for each agent, $\Delta \mathrm{ta}_{\mathrm{i}}$, must be determined, where there are 1 to i agents in the MARL. To determine $\Delta \mathrm{ta}_{\mathrm{i}}$ for an agent, it is necessary to first determine the allowable time step for each agent ring $\Delta \operatorname{tai}_{\mathrm{i}} \mathrm{j}_{\mathrm{j}}$ where there are j rings in agent i. Next, $\Delta \mathrm{ta}_{\mathrm{i}} \mathrm{r}_{\mathrm{j}}$ for ring j depends on the state and duration of active phase and the committed phase in that ring. If the active phase is serving the clearance time, $\Delta \mathrm{ta}_{\mathrm{i}} \mathrm{r}_{\mathrm{j}}$ for ring j is equal to the remaining clearance time plus the minimum green of the committed phase. If the active phase is running minimum green, $\Delta \mathrm{ta}_{\mathrm{i}} \mathrm{r}_{\mathrm{j}}$ for ring j becomes the remaining minimum green duration. If the active green is running green extension, $\Delta \mathrm{ta}_{\mathrm{i}} \mathrm{r}_{\mathrm{j}}$ is set to 1 second. The agent $\Delta \mathrm{ta}_{\mathrm{i}}$ is determined as the minimum of the two ring time steps, i.e., min $\left(\Delta \operatorname{ta}_{i} \mathrm{r}_{1}, \Delta \operatorname{ta}_{i} \mathrm{r}_{2}\right)$. See example illustrations in Fig. 3. Considering all agents in the environment, the overall $\Delta \mathrm{t}$ is selected as the minimum $\Delta \mathrm{ta}_{\mathrm{i}}$ for all agents, i.e., minimum $\left(\Delta \mathrm{ta}_{1}, \Delta \mathrm{ta}_{2}, \ldots \Delta \mathrm{ta}_{\mathrm{i}}\right)$. The more agents there are in the environment the likely smaller the $\Delta \mathrm{t}$ and consequently the larger the run time. The minimum allowable $\Delta \mathrm{t}$ is 0.1 second which corresponds to the simulation resolution of 10 steps per second.

## 4. Reward Definition

The local reward $\mathrm{r}_{\mathrm{i}}$ at each intersection i is taken as the negative sum of the normalized delay for all vehicles V on all approaches of the intersection as in

$$
r_{i}^{t}=-\sum_{v \in V} \frac{d_{v}^{t}}{d_{\max }} .
$$

In (11), $d_{v}^{t}$ is the individual vehicle delay at time t of each vehicle on the intersection approaches, while $\mathrm{d}_{\text {max }}$ is the maximum expected vehicle delay for that intersection. By
using the ratio $d_{v}^{t} / d_{\text {max }}$, the delay is scaled between 0 and 1 . The delay of each vehicle used in the computation of reward at the intersection excludes the delay encountered at previous intersections. This avoids penalizing the side streets in favor of the main line traffic with accumulated delay from other intersections. As shown by previous studies, the summation of normalized delay in the reward tends to output the direct summation of delay values [7].

## III. Case study

## A. Test Network

The selected test network is a section of North Ave corridor in Midtown, Atlanta. Fig. 4 is a google map snapshot showing the test corridor and the surrounding area. The section consists of seven signalized intersections marked with red circles on the figure. Moving from west to east the included intersections are North Ave with Tech Pkwy. NW, Techwood Dr. NW, I-75/I-85 off-ramp, Spring St. NW, W. Peachtree St. NW, Peachtree St. NE, and Jupiter St. NE.

## B. Data

The North Ave main street varies between a 4-lane and 6-lane facility, with turn bays at several intersections. Spring St. NW, W. Peachtree NW, and Jupiter St. NE are one-way streets. All the seven intersections run on Qfree Advanced Traffic Controllers (ATC), utilizing the MaxTime® traffic signal control software. For the signals, the Georgia Department of Transportation (GDOT), as part of an ongoing research project, provided detector layout maps and the signal timing databases. The signal timing databases include detector settings, controller settings, and signal timing plans. For this effort the PM peak was utilized. The existing corridor operates actuated-coordinated signal timing plans with a cycle length of 120 seconds in the PM peak. The coordinated movements are the North Ave. westbound and eastbound through movements, except for North Ave. @ Spring St. NW where the Spring St. southbound movement is coordinated.

Fig. 5 shows the PM peak (04:30-05:30 pm) turning movement counts at the seven intersections collected on April, $04^{\text {th }}$ 2023. The data was collected semi-automatically with videos cameras. The volumes in the figure are in vehicles per hour occurring over the peak hour.

Additional trajectory data (i.e., vehicle location and speed) was drawn from drone videos as part of an ongoing GDOT research project. The drone data was collected on April $04^{\text {th, }}$ 2023, in the PM peak from 3 pm to 7 pm. The data was collected with 6 drones to capture different angles and sections of the corridor. Field collected drone video data was processed using DataFromSky Software tools. The trajectory data was then utilized for simulation model calibration, discussed in section C below.

## C. Model Development and Calibration

1. Simulation Model Development

PTV-Vissim® is selected as the simulation environment. PTV-Vissim® is a microscopic, multi-modal traffic simulation software widely used in industry and research.

The network geometry is drawn from google maps and confirmed through site visits. Model construction, quality control, and quality assurance follow the guidance laid out in [35]. Fig. 6 shows the network model in PTV-Vissim ${ }^{\text {® }}$.

For the existing conditions simulation model, the r emulator is utilized to control the intersections, forming the PTV-Vissim-MaxTime® SILs. The field controller MaxTime® databases with the field signal timing plans are loaded directly into the MaxTime® emulator which ensures that the existing conditions simulation runs the same signal timing plans and execution as the field. Each instance of MaxTime® (one for each intersection) is connected to PTV-Vissim through a unique transmission control protocol (TCP) port. A python event-based script embedded in Vissim is used to open and close MaxTime® instances at the beginning and ending of each simulation run, respectively.

The RL-based simulation similarly leverages the PTV-Vissim. However, the phase changes follow the agent's actions. Phase changes are implemented directly in Vissim with signal indication status controlled through COM.

## 2. Model Calibration

Model calibration involves adjusting the model parameters so that the model performance matches field conditions [35]. Model calibration was performed utilizing the vehicle trajectories drawn from the drone videos. The annotated trajectories were post processed to extract vehicle speeds, headways, accelerations, etc.
[35] was used as guidance for the PTV-Vissim® model calibration. For this effort two sets of parameters are calibrated, (1) speed distribution and (2) car following model parameters. The desired speed distribution parameters in PTV-Vissim® are adjusted such that that the desired speed distribution matches the field observed speed distribution. For car following, the parameters of Wiedemann 74 flow model, that is, ax, bx ${ }_{\text {Add }}, b x_{\text {Mult }}$, are adjusted such that the PTV-Vissim® simulated saturation headway distribution reasonably match field measured headway distribution. Fig. 7 shows a comparison of cumulative distribution function (CDF) of field-measured headways vs calibrated model headways at North Ave. @ Spring St. The final calibrated model parameters are $\mathrm{ax}=9, \mathrm{bx}_{\text {Add }}=2.2$, and $\mathrm{bx}_{\text {Mult }}=3.2$.

## D. RL and Simulation Architecture

Seven agents are formulated, one for each intersection. Fig. 8 shows the interaction of agents with the PTV-Vissim® simulation environment. At each time step, each agent k pulls input from PTV-Vissim® including the local state $\mathrm{S}_{\mathrm{k}}$, and the global state $\mathrm{Sc}_{\mathrm{k}}$. Using the local state as input, each agent k selects action $\mathrm{a}_{\mathrm{k}}$, forming a set of global actions $\mathrm{a}_{1}$ to $\mathrm{a}_{7}$.

Fig. 9 shows the detailed interaction between the agents (1-7) and PTV-Vissim® during the simulation run. To integrate RL into PTV-Vissim® the Component Object Model (COM), an application programming interface (API) for PTV-Vissim®, allows interaction with the simulation to extract data and to read and write to different objects during simulation runtime. This provides the means to extract vehicle data and performance measures to formulate state and rewards
functions and to implement the selected actions in form of signal displays. The utilized architecture utilizes event-based scripts embedded directly in the PTV-Vissim® interface rather than external COM functions. This follows from a recent study by [23] that showed that executing PTV-Vissim® with event scripts is many fold faster than using external COM scripts. Three python scripts are embedded in PTV-Vissim®, the "State \& Reward Script", the "Agent Script" and the "Model Runner Script". The Model Runner Script (MRS) is the central script tracking the simulation time and algorithm time step, initiating actions of the former two scripts and providing signal timings to PTV-Vissim® for implementation.

At a timestep t, MRS passes the current local states $\left(\mathrm{s}_{1-7}\right)$ to the agents' actor networks ( $\mathrm{s}_{1}$ to agent 1 and so forth) to estimate the logits and actions. At the same time, MRS passes the global states $\mathrm{Sck}_{1-7}$, one for each agent's critic network to estimate the state values $\mathrm{V}\left(\mathrm{Sck}_{1-7}\right)$ for that time step. With the selected actions, MRS determines $\Delta \mathrm{t}$ as described earlier. The selected actions for each agent are converted into signal timings and sent to PTV-Vissim® for display for a duration of $\Delta \mathrm{t}$. The minimum green and yellow and clearance times are set to the same values present in the field signal timing plans. After $\Delta \mathrm{t}$, MRS requests the next local state, global state and reward for each agent from the State \& Reward Script. The State \& Reward Script extracts vehicle records and signal states from PTV-Vissim® to formulate local state, global state, and reward functions as discussed in section II.B (8) through (11). A tuple of local state, global states, actions, rewards, logits and state values ( $\mathrm{s}_{1-7}, \mathrm{Sck}_{1-7}, \mathrm{a}_{1-7}, \operatorname{logits}_{1-7}, \mathrm{r}_{1-7}$, $\mathrm{V}\left(\mathrm{Sck}_{1-7}\right)$ with 1 to 7 corresponding to for each agent are saved in the memory buffer for each agent for training at episode end.

## 1. Agent Architecture, Training and Hyperparameter Selection

All the seven agents are formulated with the same architecture for the actor and critic networks. Preliminary training is performed to fine tune the hyperparameters. The finally selected actor network has two hidden layers with 64 and 128 neurons, a clip ratio of 0.2, and a learning rate of 0.0003 . The finally selected critic network has three hidden layers with 128, 256 and 256 neurons, a learning rate of 0.001 and a discount factor of 0.99 .

Fig. 10 shows the training architecture for each agent k. Training is performed at the end of each episode using data archived only that episode (on-policy learning). For a full trajectory over the entire episode using archived rewards and state values, advantage function values are estimated following (1). Using the archived actions, logits, actions and local states, the actor network estimates the importance sampling weights as per (5). Using importance sampling weights and estimated advantage values the actor clipped loss is determined per (6). With the computed loss values, the parameters of the policy/actor network are updated using gradient accent. Using the archived global state values and rewards, the critic loss is computed as per (7). The parameters of the critic network are then update via gradient descent. 2. MA-PPO Testing

Fig. 11 shows the algorithm architecture during testing. As indicated, critic networks are only active during training but not during implementation/testing. During testing, agents 1-7, take local states $\left(\mathrm{s}_{1-7}\right)$ as input to predict the actions/signal timings that are implemented locally at each intersection. For each of the tests described in the section E, ten replicate simulation runs are performed, each with a unique random seed. Each simulation run lasts for one hour with data collected only in the last 45 minutes, with the first 15 minutes of the hour taken as the warm-up period.

## E. Results

## 1. Model Training

Fig. 12 shows the learning curves for the seven agents, one for each intersection. The x-axis plots the episode number while the y-axis plots the reward. Each data point is the average of rewards for all steps within the episode. Each episode lasts for 30 simulation minutes. Simulation runs and model training are performed on an x64-based PC equipped with 12th Gen Intel(R) Core i9-12900, 2400 MHZ, 16 Core(s), 24 Logical Processor(s), 128 GB of RAM, Intel (R) UHD Graphics 770 GPU and Windows 11 operating system. It required approximately 60 hours to reach a fully trained model with the main limiting factor being PTV-Vissim®'s runtime efficiency as fully discussed in a recent study by [23].

The first four agents listed (North Ave. at Jupiter St., Peachtree St. NE, W. Peachtree St., and Spring St. NW) converge within the first 300 episodes. North Ave at I-75/I-85 off-ramp also converges within the first 300 episodes except for continued variability which eventually dies down. These intersections each have a maximum of four phases and despite the higher or comparable traffic volumes at these intersections, convergence occurs significantly faster than at intersections with additional phases.

North Ave. at Tech Pkwy. NW (7 phases) converges after approximately 600 episodes while North Ave. at Techwood Dr. NW (8 phases) requires more than 1000 episodes to converge. The complexity of signal plans, including the number and sequence of phases appears to be the primary factor affecting the convergence. This is intuitively reasonable as the agents have larger action spaces.

## 2. MA-PPO vs field implemented coordinated ASC

The performance of the trained MA-PPO is evaluated against the field implemented signal timing plans using delay and travel time as performance measures. Fig. 13 shows a comparison of main line movement travel time from the trained MA-PPO adaptive signal control and the field implemented coordinated ASC plans modeled using the MaxTime® emulator. The test volumes are the PM peak field volumes as shown in Fig. 5. The two movements are defined on the main street, from end to end of the model, in the eastbound (EB) and westbound (WB) direction. EB travel time is measured from a point upstream of North Ave @ Techpkwy to a point downstream of North Ave @Jupiter St NW while WB travel time is measured from a point upstream of North Ave @Jupiter St NW to a point downstream of North Ave @ Techpkwy. Each box plot is formed from ten data points, the average travel time for all vehicles in each of the ten replicate simulation runs.

In the WB which is the primary coordination direction for ASC, both MA-PPO and ASC show very comparable performance, with MA-PPO showing slightly lower travel time. However, in the WB, MA-PPO performed significantly better than ASC. Compared to the field implemented plans, MA-PPO showed a travel time improvement of $24 \%$ in the WB direction. Coordinated ASC is typically optimized to favor progression in a primary coordination direction, with the secondary direction likely receiving poorer service. This approach may be sub-optimal, especially if there is a high proportion of traffic in the secondary coordination direction. This is the case on North Ave. corridor. The superiority of MA-PPO comes from the ability to optimize performance in both directions.

Fig. 14 shows the performance of the two control systems for the cross street through movements using delay as the performance measure. MA_PPO shows significantly less delay for all the measured cross street movements (only through movements shown here for brevity). This includes Spring St. southbound which is the coordinated movement in the field ASC signal timings. Thus, the selected reward system and the centralized training leads to better performance for both main and cross streets at all intersections compared to the field implemented ASC.

## 3. Volume Sensitivity and MA-PPO Robustness

The above result is based on a single day field volume set and quite possibly may not reflect the typical day for which the ASC signal timings are optimized. To capture the impact of variability of traffic volumes and further test the robustness of the trained MA-PPO, sensitivity experiments are performed for two other volumes sets. Keeping the origin-destination (O-D) ratios fixed, the model entry volumes are adjusted (a) higher by 5\% and (b) lower by 10\% from the field measured volumes of Fig. 5. The limit of 5\% higher is considered as some intersections are at or close to capacity for the field volumes. Fig. 15 shows the main street travel time from MA_PPO and ASC for the three volume levels. Travel time is measured from end to end of the model as described in section 2 above2. As expected, travel time increases as the volumes increase for both control systems. MA-PPO consistently outperforms ASC at all the three volume levels.

Fig. 16 shows a similar comparison for the cross streets, using delay as the performance measure. As with the North Ave. mainline, MA-PPO consistently outperforms ASC at the three volume levels. This demonstrates the robustness of the trained model to adapt to variations in traffic demand.

## IV. conclusion

This study formulates a multi-agent proximal policy optimization algorithm to implement adaptive and coordinated traffic control along an arterial corridor. The formulated MA-PPO has centralized critic architecture in which each agent has an actor network that selects independent actions conditioning on local observations and a centralized critic that estimates the agent's value function conditioning on global observations. All agents are formulated to allow selection and implementation of up to eight signal phases as commonly implemented in the field controllers. The formulated algorithm is tested on a simulated real-world corridor with seven intersections. The performance of the formulated MA-PPO adaptive control algorithm is compared with the field implemented ASC signal timing plans modeled using PTV-Vissim®-MaxTime® SILs.

The speed of convergence for each agent largely depended on the size of the action space which in turn depended on the number and sequence of signal phases. The intersections with 4 or fewer phases converged within 300 episodes each of 30 simulation minutes while the intersections with 7 and 8 phases required double to triple the number of episodes for convergence.

For the field measured traffic volumes, for all movements, the trained MA-PPO performed significantly better than the field implemented ASC signal timings. For the main street, MA-PPO optimizes performance in two directions compared to ASC which largely optimizes performance in the primary coordinated direction. Using travel time as the performance measure, the two control systems showed very comparable performance in the WB direction which is the PM peak direction and the primary coordination direction for ASC. In the EB direction, MA-PPO showed a 24\% reduction in travel time compared to ASC. For cross streets, MA-PPO showed significantly reduced delay

To capture the variability of traffic volumes and further test the robustness of the trained MA-PPO, sensitivity experiments are performed for two other volumes sets, (a) 5\% above and (b) 10\% below the field measured volumes. For both main street movements and cross streets movements, MA-PPO consistently outperformed ASC at the three volume levels. This demonstrated the robustness of the trained model to adapt to variations in traffic demand.

A key challenge of training of RL agents in a high-fidelity traffic microsimulation environment like VISSIM® is run time efficiency to reach hundreds to thousands of simulations runs required to fully train the agents. This study uses online serialized training for the formulated agents. Sixty hours were required to complete training of the agents. This limited the exploration and experimentation that could be achieved. Ongoing follow up studies are considering parallelized training architectures to reduce the required simulation run time.

## References

[1] S. V Albrecht, F. Christianos, and L. Schäfer, Multi-agent reinforcement learning: Foundations and modern approaches. MIT Press, 2024.
[2] K. Zhang, Z. Yang, and T. Başar, "Multi-agent reinforcement learning: A selective overview of theories and algorithms," Handbook of reinforcement learning and control, pp. 321-384, 2021.
[3] M. Aslani, M. S. Mesgari, S. Seipel, and M. Wiering, "Developing adaptive traffic signal control by actor-critic and direct exploration methods," Proceedings of the Institution of Civil Engineers: Transport, vol. 172, no. 5, pp. 289-298, 2019, doi: 10.1680/jtran.17.00085.
[4] K. Bálint, T. Tamás, and B. Tamás, "Deep Reinforcement Learning based approach for Traffic Signal Control," Transportation Research Procedia,

vol. 62, pp. 278-285, 2022, doi:
10.1016/j.trpro.2022.02.035.
[5] S. Bouktif, A. Cheniki, A. Ouni, and H. El-Sayed, "Deep reinforcement learning for traffic signal control with consistent state and reward design approach," Knowl Based Syst, vol. 267, 2023, doi:
10.1016/j.knosys.2023.110440.
[6] N. Casas, "Deep Deterministic Policy Gradient for Urban Traffic Light Control," arXiv preprint arXiv:1703.09035, 2017, [Online]. Available:
http://arxiv.org/abs/1703.09035
[7] H. Lee, Y. Han, Y. Kim, and Y. H. Kim, "Effects analysis of reward functions on reinforcement learning for traffic signal control," PLoS One, vol. 17, no. 11 November, 2022, doi: 10.1371/journal.pone.0277813.
[8] D. Li, J. Wu, M. Xu, Z. Wang, and K. Hu, "Adaptive Traffic Signal Control Model on Intersections Based on Deep Reinforcement Learning," J Adv Transp, vol. 2020, 2020, doi: 10.1155/2020/6505893.
[9] L. Li, S. Member, Y. Lv, and F.-Y. Wang, "Traffic Signal Timing via Deep Reinforcement Learning," 2016. [Online]. Available: http://ieeexplore.ieee.org.
[10] Y. Li, J. He, and Y. Gao, "Intelligent Traffic Signal Control with Deep Reinforcement Learning at Single Intersection," in ACM International Conference Proceeding Series, Association for Computing Machinery, 2021, pp. 399-406. doi: 10.1145/3467707.3467767.
[11] S. Liu, G. Wu, and M. Barth, "A Complete State Transition-Based Traffic Signal Control Using Deep Reinforcement Learning," in 2022 IEEE Conference on Technologies for Sustainability, SusTech 2022, Institute of Electrical and Electronics Engineers Inc., 2022, pp. 100-107. doi:
10.1109/SusTech53338.2022.9794168.
[12] S. M. A. Shabestary, B. Abdulhai, H. Ma, and Y. Huo, "Cycle-level vs. Second-by-Second Adaptive Traffic Signal Control using Deep Reinforcement Learning," in 2020 IEEE 23rd International Conference on Intelligent Transportation Systems (ITSC), 2020, pp. 1-8. doi: 10.1109/ITSC45102.2020.9294171.
[13] R. Bokade, X. Jin, and C. Amato, "Multi-Agent Reinforcement Learning Based on Representational Communication for Large-Scale Traffic Signal Control," IEEE Access, vol. 11, pp. 47646-47658, 2023, doi: 10.1109/ACCESS.2023.3275883.
[14] A. Chang, Y. Ji, C. Wang, and Y. Bie, "CVDMARL: A Communication-Enhanced Value Decomposition Multi-Agent Reinforcement Learning Traffic Signal Control Method," Sustainability (Switzerland), vol. 16, no. 5, 2024, doi: 10.3390/su16052160.
[15] X. Chen, G. Xiong, Y. Lv, Y. Chen, B. Song, and F. Y. Wang, "A Collaborative Communication-Qmix Approach for Large-scale Networked Traffic Signal Control," in IEEE Conference on Intelligent Transportation Systems, Proceedings, ITSC, Institute of Electrical and Electronics Engineers Inc., 2021, pp. 3450-3455. doi: 10.1109/ITSC48978.2021.9564683.
[16] D. Liu and L. Li, "A traffic light control method based on multi-agent deep reinforcement learning algorithm," Sci Rep, vol. 13, no. 1, 2023, doi: 10.1038/s41598-023-36606-2.
[17] C. Wu, Z. Ma, and I. Kim, "Multi-Agent Reinforcement Learning for Traffic Signal Control: Algorithms and Robustness Analysis," in 2020 IEEE 23rd International Conference on Intelligent Transportation Systems (ITSC), 2020, pp. 1-7. doi: 10.1109/ITSC45102.2020.9294623.
[18] S. Bouktif, A. Cheniki, and A. Ouni, "Traffic signal control using hybrid action space deep reinforcement learning," Sensors, vol. 21, no. 7, 2021, doi: 10.3390/s21072302.
[19] X. Fu, S. Chen, Q. Liang, and Y. Li, "Research on Multi-Agent Reinforcement Learning Traffic Control," in 2023 IEEE International Conference on Control, Electronics and Computer Technology, ICCECT 2023, Institute of Electrical and Electronics Engineers Inc., 2023, pp. 231-239. doi:
10.1109/ICCECT57938.2023.10140678.
[20] X.-Y. Liu, M. Zhu, S. Borst, and A. Walid, "Deep Reinforcement Learning for Traffic Light Control in Intelligent Transportation Systems," 2023, [Online]. Available: http://arxiv.org/abs/2302.03669
[21] X. Liang, X. Du, G. Wang, and Z. Han, "A Deep Reinforcement Learning Network for Traffic Light Cycle Control," IEEE Trans Veh Technol, vol. 68, no. 2, pp. 1243-1253, 2019, doi:
10.1109/TVT.2018.2890726.
[22] W. Fan and T. Yang, "Transit Signal Priority Control With Connected Vehicle Technology: Deep Reinforcement Learning Approach," 2024, [Online]. Available: https://rosap.ntl.bts.gov/view/dot/77807
[23] D. Kwesiga, A. Guin, and M. Hunter, "Adaptive Transit Signal Priority Based on Deep Reinforcement Learning and Connected Vehicles in a Traffic Micro Simulation Environment," in 2024 Winter Simulation Conference (WSC), 2024, pp. 1422-1433. doi:
10.1109/WSC63780.2024.10838807.
[24] S. Wang, X. Xie, K. Huang, J. Zeng, and Z. Cai, "Deep reinforcement learning-based traffic signal control using high-resolution event-based data," Entropy, vol. 21, no. 8, 2019, doi:
10.3390/e21080744.
[25] P. Chanloha et al., "Traffic Signal Control with Cell Transmission Model Using Reinforcement Learning for Total Delay Minimisation," International Journal of Computers, Communications \& Control, vol. 10, no. 5, pp. 627-642, 2015, doi:
10.15837/ijccc.2015.5.2025.
[26] S. El-Tantawy, B. Abdulhai, and H. Abdelgawad, "Design of reinforcement learning parameters for seamless application of adaptive traffic signal control," Journal of Intelligent Transportation Systems: Technology, Planning, and Operations, vol. 18, no. 3, pp. 227-245, 2014, doi:
10.1080/15472450.2013.810991.

[27] D. Kwesiga, S. Vishnoi, A. Guin, and M. Hunter, "Integrating Transit Signal Priority into Multi-Agent Reinforcement Learning based Traffic Signal Control," arXiv preprint arXiv:2411.19359, 2024.
[28] H. Pang and W. Gao, "Deep Deterministic Policy Gradient for Traffic Signal Control of Single Intersection," in 2019 Chinese Control And Decision Conference (CCDC), 2019, pp. 5861-5866. doi: 10.1109/CCDC.2019.8832406.
[29] H. Li, S. Li, and X. Zhang, "Coordination Optimization of Real-Time Signal Priority of Self-Driving Buses at Arterial Intersections Considering Private Vehicles," Applied Sciences, vol. 13, no. 19, p. 10803, 2023, [Online]. Available: https://www.mdpi.com/2076-3417/13/19/10803
[30] M. Morales, Grokking deep reinforcement learning. Manning Publications, 2020.
[31] C. Yu et al., "The surprising effectiveness of ppo in cooperative multi-agent games," Adv Neural Inf Process Syst, vol. 35, pp. 24611-24624, 2022.
[32] M. Long and E. Chung, "Transit Signal Priority for Arterial Road with Deep Reinforcement Learning," in 2023 8th International Conference on Models and Technologies for Intelligent Transportation Systems, MT-ITS 2023, Institute of Electrical and Electronics Engineers Inc., 2023. doi: 10.1109/MT-ITS56129.2023.10241759.
[33] J. Schulman, F. Wolski, P. Dhariwal, A. Radford, and O. Klimov, "Proximal policy optimization algorithms," arXiv preprint arXiv:1707.06347, 2017.
[34] J. Schulman, "Trust Region Policy Optimization," arXiv preprint arXiv:1502.05477, 2015.
[35] M. Hunter, M. O. Rodgers, M. Saracco, and A. Pizano, "VISSIM ${ }^{\mathrm{TM}}$ Simulation Calibration Procedure," 2024, [Online]. Available: https://rosap.ntl.bts.gov/view/dot/74243

![](https://cdn.mathpix.com/cropped/aab85c9d-eed0-4589-832f-1850ce530f20-09.jpg?height=391&width=326&top_left_y=204&top_left_x=1091)

DICKENS KAKITAHI KWESIGA is a PhD student and a graduate research assistant in the School of Civil Engineering at Georgia Institute of Technology. His research interests include modeling, simulation and optimization of arterial corridor operations, traffic signal systems, Transit signal priority, emergency vehicle preemption, connected vehicles and AI based traffic control and AI/ML applications in traffic operations. His email is dkwesiga3@gatech.edu
![](https://cdn.mathpix.com/cropped/aab85c9d-eed0-4589-832f-1850ce530f20-09.jpg?height=339&width=335&top_left_y=762&top_left_x=1086)

ANGSHUMAN GUIN is a Senior Research Engineer in the School of Civil and Environmental Engineering at the Georgia Institute of Technology. His research attempts to find answers through innovations in the development of effective means of data collection, quality assurance, and processing to convert these data into informative metrics across a range of time-scales from near real time to decades. Dr. Guin's current research projects at Georgia Tech are broadly in Freeway Operations, Connected and Autonomous Vehicles, Intelligent Transportation Systems (ITS), Transportation Safety, Traffic Simulation and Data Management. His email is angshuman.guin@ce.gatech.edu
![](https://cdn.mathpix.com/cropped/aab85c9d-eed0-4589-832f-1850ce530f20-09.jpg?height=405&width=394&top_left_y=1430&top_left_x=1086)

MICHAEL HUNTER is a Professor in the School of Civil and Environmental Engineering at Georgia Institute of Technology. His primary teaching and research interests are in transportation operations and design, specializing in emerging technology, adaptive signal control, simulation, and arterial corridor operations. His email is michael.hunter@ce.gatech.edu

![](https://cdn.mathpix.com/cropped/aab85c9d-eed0-4589-832f-1850ce530f20-10.jpg?height=351&width=857&top_left_y=201&top_left_x=204)
Fig. 1. Architecture of Centralized critic for agent i, adapted from [1]

![](https://cdn.mathpix.com/cropped/aab85c9d-eed0-4589-832f-1850ce530f20-10.jpg?height=226&width=769&top_left_y=633&top_left_x=199)
Fig. 2. Dual ring barrier diagram

![](https://cdn.mathpix.com/cropped/aab85c9d-eed0-4589-832f-1850ce530f20-10.jpg?height=563&width=1213&top_left_y=952&top_left_x=204)
Fig. 3. Action Implementation in dual ring barrier configuration

![](https://cdn.mathpix.com/cropped/aab85c9d-eed0-4589-832f-1850ce530f20-10.jpg?height=520&width=1649&top_left_y=1597&top_left_x=197)
Fig. 4. Test network extents

![](https://cdn.mathpix.com/cropped/aab85c9d-eed0-4589-832f-1850ce530f20-11.jpg?height=586&width=939&top_left_y=195&top_left_x=192)
Fig. 5. PM peak volumes

![](https://cdn.mathpix.com/cropped/aab85c9d-eed0-4589-832f-1850ce530f20-11.jpg?height=462&width=1176&top_left_y=862&top_left_x=208)
Fig. 6. Network Model in PTV-Vissim®

![](https://cdn.mathpix.com/cropped/aab85c9d-eed0-4589-832f-1850ce530f20-11.jpg?height=658&width=848&top_left_y=1405&top_left_x=199)
Fig. 7. Field Vs. calibrated model headways at North Ave. @ Spring St.

![](https://cdn.mathpix.com/cropped/aab85c9d-eed0-4589-832f-1850ce530f20-11.jpg?height=382&width=971&top_left_y=2138&top_left_x=195)

Fig. 8. Interaction of agents with PTV-Vissim® Simulation environment
![](https://cdn.mathpix.com/cropped/aab85c9d-eed0-4589-832f-1850ce530f20-12.jpg?height=602&width=1136&top_left_y=271&top_left_x=199)

Fig. 9. Agent-Vissim interaction during simulation run
![](https://cdn.mathpix.com/cropped/aab85c9d-eed0-4589-832f-1850ce530f20-12.jpg?height=452&width=1041&top_left_y=964&top_left_x=201)

Fig. 10. Algorithm architecture during training
![](https://cdn.mathpix.com/cropped/aab85c9d-eed0-4589-832f-1850ce530f20-12.jpg?height=557&width=939&top_left_y=1507&top_left_x=204)

Fig. 11. Algorithm architecture during testing

![](https://cdn.mathpix.com/cropped/aab85c9d-eed0-4589-832f-1850ce530f20-13.jpg?height=1217&width=1527&top_left_y=195&top_left_x=190)
Fig. 12. Learning Curves for different intersection agents

![](https://cdn.mathpix.com/cropped/aab85c9d-eed0-4589-832f-1850ce530f20-13.jpg?height=658&width=842&top_left_y=1491&top_left_x=190)
Fig. 13. Main line movement travel time for ASC and MA-PPO for field measured traffic volumes

![](https://cdn.mathpix.com/cropped/aab85c9d-eed0-4589-832f-1850ce530f20-14.jpg?height=988&width=851&top_left_y=193&top_left_x=196)
Fig. 14. Cross street through movement Delays for MaxTime® and MA-PPO for field measured traffic volumes

![](https://cdn.mathpix.com/cropped/aab85c9d-eed0-4589-832f-1850ce530f20-14.jpg?height=657&width=849&top_left_y=1276&top_left_x=200)
Fig. 15. Main street travel time from MA-PPO vs coordinated ASC at three volume levels

![](https://cdn.mathpix.com/cropped/aab85c9d-eed0-4589-832f-1850ce530f20-15.jpg?height=679&width=872&top_left_y=198&top_left_x=189)
Fig. 16. Cross street Delay from MA-PPO vs coordinated ASC at three volume levels


[^0]:    Dickens Kakitahi Kwesiga, Angshuman Guin and Michael Hunter are with the school of Civil and Environmental Engineering, Georgia Institute of Technology, Atlanta GA, 30332 USA (email: dkwesiga3@gatech.edu; angshuman.guin@ce.gatech.edu; michael.hunter@ce.gatech.edu)

