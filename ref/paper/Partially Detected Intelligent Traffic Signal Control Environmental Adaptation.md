# Partially Detected Intelligent Traffic Signal Control: Environmental Adaptation 

Rusheng Zhang*, Romain Leteurtre ${ }^{\dagger}$, Benjamin Striner ${ }^{\ddagger}$, Ammar Alanazi ${ }^{\S}$, Abdullah Alghafis ${ }^{\S}$, Ozan K. Tonguz*<br>*Department of Electrical and Computer Engineering, Carnegie Mellon University, Pittsburgh, USA<br>rushengz@andrew.cmu.edu, tonguz@ece.cmu.edu<br>${ }^{\dagger}$ Faculty of Communication Systems, Ecole Polytechnique Fédérale de Lausanne, Lausanne, Switzerland romain.leteurtre@epfl.ch<br>${ }^{\ddagger}$ Department of Machine Learning, Carnegie Mellon University, Pittsburgh, USA<br>bstriner@cs.cmu.edu<br>${ }^{§}$ King Abdulaziz City for Science and Technology, Riyadh, Saudi Arabia<br>\{salanazi,alghafis\}@kacst.edu.sa


#### Abstract

Partially Detected Intelligent Traffic Signal Control (PD-ITSC) systems that can optimize traffic signals based on limited detected information could be a cost-efficient solution for mitigating traffic congestion in the future. In this paper, we focus on a particular problem in PD-ITSC - adaptation to changing environments. To this end, we investigate different reinforcement learning algorithms, including Q-Learning, Proximal Policy Optimization (PPO), Advantage Actor-Critic (A2C), and Actor-Critic with Kronecker-Factored Trust-Region (ACKTR). Our findings suggest that RL algorithms can find optimal strategies under partial vehicle detection; however, policy-based algorithms can adapt to changing environments more efficiently than value-based algorithms. We use these findings to draw conclusions about the value of different models for PD-ITSC systems.


Index Terms-Partially Detected Intelligent Traffic Signal Control System, Reinforcement Learning, Adaptive Traffic Signal Control

## I. Introduction

□Intelligent Traffic Signal Control (ITSC) systems have attracted the attention of researchers and the general public as a means of alleviating traffic congestion. ITSC systems specifically attempt to make informed decisions about traffic signals using real-time vehicle information from a variety of detectors [1]-[3]. However, these traditional ITSC systems are not financially viable for large-scale ITSC deployments. In this paper, we focus on Partially Detected Intelligent Traffic Signal Control (PD-ITSC), a new form of ITSC that has recently received increasing attention from both academia and industry [4]-[6]. Such systems operate even if only a subset of all vehicles are detected and use partial information to control traffic signals accordingly. An example scenario involving partial detection would be partial adoption of vehicle-mounted devices such as Dedicated Short-Ranged Communications (DSRC) radios or cellphones. Therefore, PD-ITSC is a technology of great interest since it can benefit from the rapid growth of the Internet of Things (IoT) and mobile computing.

[^0]Most traditional ITSC systems operate with an ideal detection scheme, assuming that every vehicle is observed by the agent controlling the traffic signal, and are not optimized for partial vehicle detection. In contrast to fully-observable systems, PD-ITSC systems can be deployed with partial technology penetration (e.g. 10-20\% of vehicles are equipped with a communication device) and adapt to changing detection rates over time. Reinforcement Learning (RL) is a powerful tool for this scenario as it does not require a comprehensive theoretical modeling of the environment. Our previous work has established the viability of RL for PD-ITSC using Qlearning in a static environment [4]. In this paper, we consider several other RL algorithms and evaluate performance in a dynamically changing environment.

Specifically, we investigate several RL algorithms including Q-Learning, Proximal Policy Optimization (PPO), Advantage Actor-Critic (A2C), and Actor-Critic with Kronecker-Factored Trust-Region (ACKTR), and provide quantitative comparisons of the performance of these different RL algorithms.

As a key result, we find that all the RL algorithms investigated in this paper can find near-optimal strategies under partial detection of vehicles, but policy-based algorithms can adapt to changing environments better than value based algorithms.

## II. Background

## A. Reinforcement Learning in Traffic Control

Recent developments in Deep Reinforcement Learning (DRL) have generated a huge interest in applying DRL to traffic control [7]. Several research groups have applied Deep Q-learning (DQL) to traffic control, while others have evaluated the potential of using Q-learning for the traffic signal control problem [8]-[10]. Research parallel to DQL has also proven the viability of several policy-based methods, such as policy gradient [11] and Deep Deterministic Policy Gradient (DDPG) [12].

The research described above relies on traditional ITSC where all the vehicles are detected. The use cases of such
systems are limited since well-established mathematical solutions have been available for decades. In this paper, we apply the RL strategy to a new form of traffic signaling systems, PD-ITSC systems, which we believe will be a fundamental component of future traffic control applications.

## B. Partially Detected Intelligent Traffic Signal Control

The rapid development of the Internet of Things (IoT) in the last 5 years has brought forth new wireless technologies applicable to vehicle sensing for ITS. They include DSRC, C-V2X, RFID, Bluetooth, Ultra-Wide Band (UWB), Zigbee, and even cellphone apps such as Google Map [13]-[17]. All these systems are more cost-efficient than traditional loop detectors or cameras. Performance-wise,these systems are able to provide finer-grained information than traditional systems but only for equipped vehicles.

![](https://cdn.mathpix.com/cropped/1dcd5f33-8d69-4a77-83b6-2567d43faff0-2.jpg?height=376&width=623&top_left_y=892&top_left_x=288)
Fig. 1: Illustration of a PD-ITSC system.

In a PD-ITSC system, both equipped and unequipped vehicles co-exist in the traffic network. Based on the detected vehicles information, the traffic lights decide on the current phase at the intersections, to minimize the overall waiting time for both detected vehicles and undetected vehicles, as illustrated in Figure 1.

![](https://cdn.mathpix.com/cropped/1dcd5f33-8d69-4a77-83b6-2567d43faff0-2.jpg?height=361&width=610&top_left_y=1745&top_left_x=314)
Fig. 2: Increasing detection rate decreases waiting time in a typical PD-ITSC system (results from [4])

Previous studies have shown that a signal control scheme based on Q-learning is capable of handling varying car flow rates (light and heavy traffic) and varying detection rates, showing that RL could be a promising solution for PD-ITSC [4]. Figure 2 shows the typical performance of a PD-ITSC system trained with Q-learning.

PD-ITSC provides a viable adoption strategy. The high price associated with traditional ITSC is borne by the Department of Transportation to install detectors on road surfaces or nearby. In PD-ITSC, detected vehicles have a shorter average waiting time than undetected vehicles, incentivising users to equip their vehicles with a communication device, and companies can profit by selling and installing such devices. It is financially feasible to equip most of the intersections of a city with PD-ITSC, which would not be feasible with a traditional ITSC.

## III. Problem Statement

During initial deployment of a PD-ITSC system, a small percentage of cars might be equipped and, therefore, detected. As time goes by, more commuters will recognize the benefit of being detected (shown in Figure 2) and gradually adopt the devices or services to equip their vehicles. An agent should be able to update itself to the change in detection rate over time. One solution is to periodically update the agent manually. This would be very cumbersome and require constant maintenance and expense, especially for scenarios involving large-scale deployment. Our goal in this paper is to present a solution that can adapt to changing detection rates without manual maintenance and re-calibration.

## IV. Methodology

## A. Reinforcement Learning Algorithms

The goal of reinforcement learning is to train an agent that interacts with the environment by selecting an action in a way that maximizes cumulative reward. At every time step, the agent gets an observation of the state and reward information from the environment and chooses an action. During this process, the agent tries to maximize the cumulative reward. In this paper, we apply several RL algorithms to PD-ITSC, including Q-Learning, PPO, A2C, and ACKTR [18]-[21].

1) Q-Learning: In the Q-learning approach [18], the agent learns the state-action value known as 'Q-Value', $Q\left(s_{t}, a_{t}\right)$, which is the expected cumulative discounted future reward given state and action. The cumulative discounted future reward is defined as:

$$
Q\left(s_{t}, a_{t}\right)=r_{t}+\gamma r_{t+1}+\gamma^{2} r_{t+2}+\gamma^{3} r_{t+3}+\ldots
$$

Here, $r_{t}$ is the reward at each time step, the meaning of which needs to be specified according to the actual problem, and $\gamma<1$ is the discount factor. At every time step, the agent updates its Q function by an update of the Q value:

$$
Q\left(s_{t}, a_{t}\right)=Q\left(s_{t}, a_{t}\right)+\alpha\left(r_{t+1}+\gamma \max Q\left(s_{t+1}, a_{t}\right)-Q\left(s_{t}, a_{t}\right)\right)
$$

2) A2C: A2C algorithm is a policy-based algorithm [19], which tries to learn a probabilistic policy $\pi_{\theta}\left(a_{t} \mid s_{t}\right)$, which is the probability of taking a certain action in certain state, $\theta$ is the policy parameter. The algorithm is considered to have two parts: an actor which determine the agent's action; a critic that tells the actor how good the action is. At each update, the policy parameter $\theta$ can be updated by:

$$
\theta \leftarrow \theta+\alpha \nabla_{\theta}\left(\log \pi_{\theta}\left(s_{t}, a_{t}\right)\right) A\left(s_{t}, a_{t}\right)
$$

Where $\alpha$ is the learning rate, $A\left(s_{t}, a_{t}\right)$ is the advantage function, the value can be approximated by the value function:

$$
A\left(s_{t}, a_{t}\right)=R_{t} \gamma V_{\omega}\left(s_{t+1}\right)-V\left(s_{t}\right)
$$

$V_{\omega}$ is the average reward of the state, known as critic, and $\omega$ is the critic model parameter. The agent can learn the value function by:

$$
\omega \leftarrow \omega+\beta \nabla_{\omega}\left(R_{t}+\gamma V_{\omega}\left(s_{t+1}\right)-V_{\omega}\left(s_{t}\right)\right) V_{\omega}\left(s_{t}, a_{t}\right)
$$

where $\beta$ is a different learning rate for learning the value function.
3) PPO: PPO algorithm is based on Actor-critic and Trust Region Policy Optimization (TRPO) [20]. Unlike TRPO, which uses a standalone constraint, namely, the trust region to constrain the update size [22], PPO achieves the similar goal by using the clipped surrogate objective:

$$
L^{C L I P}(\theta)=\hat{\mathbb{E}}\left[\min \left(r_{t}(\theta) \hat{A}_{t}, \operatorname{clip}\left(r_{t}(\theta), 1-\epsilon, 1+\epsilon\right) \hat{A}_{t}\right)\right]
$$

where $r_{t}(\theta)=\frac{\pi_{\theta}\left(a_{t} \mid s_{t}\right)}{\pi_{\theta_{k}}\left(a_{t} \mid s_{t}\right)}$ denotes how close the sample policy is to the current policy. In this way, the objective function is clipped if the two policies deviate too much, and hence prevent big destructive step size in policy update.
4) ACKTR: The ACKTR algorithm is a modified version of the TRPO method [21]. The ACKTR algorithm applies the Kronecker-factored approximation to optimize both actor and critic. The ACKTR method uses Kronecker-Factored Approximate Curvature (K-FAC) as the approximation of the Fisher Information Matrix (FIM) to reduce computational complexity of TRPO. KFAC calculates small blocks of a matrix layer by layer:

$$
F_{l} \approx \mathbb{E}\left[a a^{T}\right] \otimes \mathbb{E}\left[\nabla_{s} L\left(\nabla_{s} L\right)^{T}\right]:=A \otimes S:=\hat{F}_{l}
$$

where $a$ is activate input of the layer, $L$ is the log likelihood of the current policy, and $s$ is the pre-activation output of the layer, where $\nabla_{W} L=\left(\nabla_{s} L\right) a^{T}, W$ is the weight of a certain layer, $L$ is the output of the layer and $a$ is the activate input of the layer. The weight $W$ of each layer becomes:

$$
\Delta W=\hat{F}^{-1} \operatorname{vec}\left\{\nabla_{W} L\right\}
$$

In this way, the computational complexity is reduced to the order of $W$. To apply K-FAC method to both the actor and critic, in a shared model, one can consider the output as a joint distribution of two independent distributions, the action-state distribution (actor) and the value distribution (critic).

## B. Parameter Modeling

1) Agent action: In our context, the relevant action of the agent is either to keep the current traffic light phase or to switch to the next traffic light phase. At every time step, the agent makes an observation and takes an action accordingly, achieving intelligent control of traffic.
2) Reward: As a primary concern of this paper, the goal is to decrease the average delay of commuters in the network, by using traffic light phasing strategy $\mathcal{S}$. We want to find the best traffic light phasing strategy $\mathcal{S}$, such that $t_{\mathcal{S}}-t_{\text {min }}$ is minimized, where $t_{\mathcal{S}}$ is the average travel time of commuters in the network, under the traffic control scheme $\mathcal{S}$, and $t_{\text {min }}$ is the physically possible lowest average travel time. It has been shown in previous work [4] that maximizing the following reward function at each time $t$ minimizes the delay for all commuters:

$$
R_{t}=-\sum_{c \in C} \frac{1}{v_{\max , c}}\left[v_{\max , c}-v_{\mathcal{S}, c}(t)\right]
$$

where $R_{t}$ denotes immediate reward, $v_{\text {max }, c}$ is the maximum vehicle speed $c, v_{\mathcal{S}, c}(t)$ is the vehicle speed under strategy $\mathcal{S}$ of vehicle $c$ and $C$ is the set of all vehicles on the street. The reward function described in (9) is known as full reward since the summation is over all vehicles on the street. However, the full reward can't be directly observed in the real world by the agent, since the system is not able to perceive undetected vehicles.

To overcome this difficulty, in this paper, we choose partial reward instead:

$$
R_{t}^{\text {partial }}=-\sum_{c \in C_{\text {obs }}} \frac{1}{v_{\max , c}}\left[v_{\max , c}-v_{\mathcal{S}, c}(t)\right]
$$

where $C_{\text {obs }}$ denotes the set of vehicles that can be observed by the traffic control agent.
3) State Representation: Previously, Compact State Representation (CSR) was proposed in [4], which is shown in Table I. This state representation captures the essential information for traffic control and encodes it into a compact vector. The advantage of such representation is its size, as it requires much smaller computational power to work with and hence accelerates the convergence of the algorithm used. In real world deployment, less computation power can reduce the financial cost, and faster convergence rate makes agents adapt to the changing environment much faster.

TABLE I: Compact state representation
| Information | Representation |
| :--- | :--- |
| Detected car count | Number of detected vehicles in each approach (normalized by maximum capacity of the lane) |
| Distance | Distance to nearest detected vehicle on each approach |
| Phase time | How much time elapsed in current phase (in seconds) |
| Amber phase | Indicator of amber phase; 1 if currently in amber phase, otherwise 0 |
| Current phase | An integer to represent current traffic signal phase |
| Current time (optional) | Current time of the day |


## C. Implementation Strategy

There overall implementation strategy of the RL agent includes two phases:

1) Training Phase: Train the traffic control agent in a simulator.
2) Deployment Phase: After training, deploy the agent to the real world.

The agent is trained at first on a simulated environment. Thus, the foremost challenge is for the agent to update its weights after deployment to adapt to the changing environment in a way that avoids instability issues that would be problematic in a live environment.

## V. Simulation and Performance

## A. Simulation Settings

We implemented an OpenAI Gym compatible traffic environment [23] - Gym TrafficLight [24]. Our simulation is based on 'simple' environments where each approach to the intersection has one lane and the traffic light only has two traffic phases (excluding transition phases). We implemented three different realistic car flow scenarios, denoted as 'simplesparse', 'simple-medium' and 'simple-dense':

1) Sparse: Only very few vehicles come to the intersection, which corresponds to a midnight situation. In LuST environment, we use the car flow of 2 AM.
2) Dense: Many vehicles come to the intersection, which corresponds to the rush hour situation. In LuST environment, we use the car flow of 8 AM.
3) Medium: Intermediate car flow, which corresponds to regular hour traffic. In LuST environment, we use the car flow of 2 PM.

## B. Performance in Different Environments

Figure 3 shows the performance found by PPO in different environments, with partial-reward setting. In all situations, the average waiting time of all vehicles asymptotically decreases as the detection rate increases. This is an ideal property as we want the traffic system to improve its performance when the detection rate gradually increases, as theory in Figure 2 suggests.

We can also see from the figures that in every case detected vehicles have lower waiting times. More specifically, in the dense traffic flow scenario, the waiting time of detected vehicles rapidly approaches the one of undetected vehicles. This shows that optimizing only the waiting time for detected vehicles, for a dense traffic flow, is equivalent to optimizing the waiting time for all vehicles. This finding is both useful and interesting, as it provides evidence that ITS does not require detecting all vehicles, but only a subset of vehicles, under dense car flow scenarios.

The results agree with the previous finding with Q-learning, published in [4], suggesting that PPO (and other policygradient based algorithms) are able to converge to the same near-optimal solution as Q-learning does for optimizing PD-ITSC systems.

![](https://cdn.mathpix.com/cropped/1dcd5f33-8d69-4a77-83b6-2567d43faff0-4.jpg?height=1466&width=661&top_left_y=199&top_left_x=1176)
Fig. 3: Performance of algorithm for Simple environment under different car flows

## C. Adaptation to Environment Change

In this simulation scenario, we deployed the agents in an environment where the detection rate linearly increased from 0.1 to 1 in 3 years, a more abrupt evolution than we had estimated. We choose this fast evolving environment to reveal an upper bound on the adaptive capacity of each algorithm.

Figure 4 shows the performance of different agents over 3 years. We see that, in general, the average waiting time of vehicles decreases over these years. However, in the DQL case, the agent sometimes executes a catastrophic update, especially in the early stages of the deployment when detection rate is low. This is due to the high degree of randomness of the environment, and of detected vehicle patterns. This is obviously not a desirable feature, as it can cause major traffic congestion in a real world environment. On the other hand,

![](https://cdn.mathpix.com/cropped/1dcd5f33-8d69-4a77-83b6-2567d43faff0-5.jpg?height=385&width=638&top_left_y=204&top_left_x=260)
Fig. 4: The average waiting time of all vehicles over 3 years, with detection rate increase linearly from 0.1 to 1

the three policy-based algorithms show much better stability. Figure 4 shows the performance of the three policy-based algorithms. Observe that while the three algorithms indeed perform very similarly in the gradually changing environment, PPO and A2C outperform ACKTR slightly as they have less deviation.

The results confirm our intuition, as A2C, ACKTR and PPO algorithms are based on policy gradient method, which, at each update, try to improve their policy based on their approximation of policy gradient, and hence the performance after each iteration gets better; however, Q-learning method is value-based, and rapid Q-value updates in a noisy environment sometimes lead to a 'bad update'.

## VI. Discussion

Preliminary results reported in this paper have shown that in the deployment phase, Q-learning does not safely adapt itself to a dynamic detection rate in a given environment. However, all three policy-gradient algorithms, A2C, ACKTR, and PPO, are practical solutions in satisfying the objectives considered in this paper. Further research is needed to evaluate other important aspects, such as the impact of rewards and the application to more complex environments. We plan to report the results of that investigation in a future paper.

## VII. Conclusion

In this paper, we investigated several RL algorithms to solve the adaptation problem in partially detected intelligent traffic signal control systems. We proposed to solve this problem by using partial reward and policy-based algorithms such as A2C, ACKTR, and PPO.

Simulation results showed that, with the methods proposed, the system preserves all the profitable properties of PD-ITSC systems. The detected vehicles always have less waiting time than undetected vehicles, but this gap becomes smaller with increased detection rates and increased car flow rates.

## References

[1] P. Lowrie, "Scats, sydney co-ordinated adaptive traffic system: A traffic responsive method of controlling urban traffic," 1990.
[2] P. Hunt, D. Robertson, R. Bretherton, and M. C. Royle, "The scoot on-line traffic signal optimisation technique," Traffic Engineering \& Control, vol. 23, no. 4, 1982.
[3] N. H. Gartner, OPAC: A demand-responsive strategy for traffic signal control, 1983, no. 906.
[4] R. Zhang, A. Ishikawa, W. Wang, B. Striner, and O. K. Tonguz, "Intelligent traffic signal control: Using reinforcement learning with partial detection," arXiv preprint arXiv:1807.01628, 2018.
[5] R. Zhang, F. Schmutz, K. Gerard, A. Pomini, L. Basseto, S. Hassen, A. Jaiprakash, I. Ozgunes, A. Alarifi, H. Aldossary et al., "Increasing traffic flows with dsrc technology: Field trials and performance evaluation," in IECON 2018-44th Annual Conference of the IEEE Industrial Electronics Society. IEEE, 2018, pp. 6191-6196.
[6] O. K. Tonguz and R. Zhang, "Harnessing vehicular broadcast communications: Dsrc-actuated traffic control," IEEE Transactions on Intelligent Transportation Systems, in press.
[7] K.-L. A. Yau, J. Qadir, H. L. Khoo, M. H. Ling, and P. Komisarczuk, "A survey on reinforcement learning models and algorithms for traffic signal control," ACM Computing Surveys (CSUR), vol. 50, no. 3, p. 34, 2017.
[8] E. van der Pol, "Deep reinforcement learning for coordination in traffic light control," Master's thesis, University of Amsterdam, 2016.
[9] W. Genders and S. Razavi, "Using a deep reinforcement learning agent for traffic signal control," arXiv preprint arXiv:1611.01142, 2016.
[10] E. Van der Pol and F. A. Oliehoek, "Coordinated deep reinforcement learners for traffic light control," Proceedings of Learning, Inference and Control of Multi-Agent Systems (at NIPS 2016), 2016.
[11] S. S. Mousavi, M. Schukat, and E. Howley, "Traffic light control using deep policy-gradient and value-function-based reinforcement learning," IET Intelligent Transport Systems, vol. 11, no. 7, pp. 417-423, 2017.
[12] N. Casas, "Deep reinforcement learning for urban traffic light control," Master's thesis, Universidad Nacional de Educacin a Distancia, 2017.
[13] M. R. Friesen and R. D. McLeod, "Bluetooth in intelligent transportation systems: a survey," International Journal of Intelligent Transportation Systems Research, vol. 13, no. 3, pp. 143-153, 2015.
[14] F. Qu, F.-Y. Wang, and L. Yang, "Intelligent transportation spaces: vehicles, traffic, communications, and beyond," IEEE Communications Magazine, vol. 48, no. 11, 2010.
[15] O. K. Tonguz, "Red light, green light - no light: Tomorrow's communicative cars could take turns at intersections," IEEE Spectrum Magazine, vol. 55, no. 10, pp. 24-29, October 2018.
[16] R. Zhang, F. Schmutz, K. Gerard, A. Pomini, L. Basseto, S. B. Hassen, A. Ishikawa, I. Ozgunes, and O. Tonguz, "Virtual traffic lights: System design and implementation," in 2018 IEEE 88th Vehicular Technology Conference (VTC-Fall). IEEE, 2018, pp. 1-5.
[17] R. Zhang, L. Song, A. Jaiprakash, T. Talty, A. Alanazi, A. Alghafis, A. A. Biyabani, and O. Tonguz, "Using ultra-wideband technology in vehicles for infrastructure-free localization," arXiv preprint arXiv:1902.07764, 2019.
[18] C. J. Watkins and P. Dayan, "Q-learning," Machine learning, vol. 8, no. 3-4, pp. 279-292, 1992.
[19] V. Mnih, A. P. Badia, M. Mirza, A. Graves, T. Lillicrap, T. Harley, D. Silver, and K. Kavukcuoglu, "Asynchronous methods for deep reinforcement learning," in International conference on machine learning, 2016, pp. 1928-1937.
[20] J. Schulman, F. Wolski, P. Dhariwal, A. Radford, and O. Klimov, "Proximal policy optimization algorithms," arXiv preprint arXiv:1707.06347, 2017.
[21] Y. Wu, E. Mansimov, R. B. Grosse, S. Liao, and J. Ba, "Scalable trustregion method for deep reinforcement learning using kronecker-factored approximation," in Advances in neural information processing systems, 2017, pp. 5279-5288.
[22] J. Schulman, S. Levine, P. Abbeel, M. Jordan, and P. Moritz, "Trust region policy optimization," in International Conference on Machine Learning, 2015, pp. 1889-1897.
[23] G. Brockman, V. Cheung, L. Pettersson, J. Schneider, J. Schulman, J. Tang, and W. Zaremba, "Openai gym," arXiv preprint arXiv:1606.01540, 2016.
[24] R. Zhang, "Gym trafficlight environment," https://github.com/beedrill/ gym_trafficlight 2018.

[^0]:    ${ }^{1}$ The research reported in this paper was partially funded by King Abdulaziz City for Science and Technology (KACST), Riyadh, Kingdom of Saudi Arabia

