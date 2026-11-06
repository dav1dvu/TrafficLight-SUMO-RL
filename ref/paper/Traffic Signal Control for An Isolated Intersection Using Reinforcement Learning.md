# Traffic Signal Control for An Isolated Intersection Using Reinforcement Learning 

$1{ }^{\text {st }}$ Nandan Maiti<br>Transportation Engineering Division<br>IIT Madras<br>Chennai, India<br>ce18d706@smail.iitm.ac.in

$2{ }^{\text {nd }}$ Dr. Bhargava Rama Chilukuri<br>Transportation Engineering Division<br>IIT Madras<br>Chennai, India<br>bhargava@iitm.ac.in


#### Abstract

Recent advances in reinforcement learning techniques have shown promising results in solving complex control problems with high dimensional state and action spaces. Inspired by the success, we show that two advanced reinforcement learning algorithms, Q-Learning and Q-Learning with function approximation, can predict the traffic signal timing plan for an isolated intersection. To deal with the large state cardinality of the input traffic state, we propose a discrete state representation and a finite set of actions for a sample case. The proposed algorithm helps to converge the reward function, average queue in early episodes. Our methods show promising results for an intersection traffic control simulated using SUMO micro simulator.


Index Terms-Reinforcement learning, Q-learning, Function approximation, SUMO.

## I. Introduction

Traffic congestion arising due to constantly increasing urban traffic volumes is a serious concern that needs to be addressed by the transportation research community. Initial attempts to expand the road infrastructure could not alleviate this problem due to limitations on financial and spatial resources. This led to the alternative approach of intelligently controlling the traffic lights at junctions. Many traffic junctions currently use fixed signal timings, i.e., they periodically cycle through the signal configurations in a round-robin manner. Although such a strategy is easy to implement, it does not consider the actual traffic conditions and may result congestion during peak periods. In the recent years, the research on reinforcement learning (RL) has gained popularity especially with Q-learning (QL) with function approximation (FA) in learning control and prediction of the Markov decision process (MDP). RL has been widely studied not only in the machine learning community but also in traffic control theory and applications. RL provides an efficient framework to optimize and select the best possible actions to control the dynamically complex control problems which are difficult to solve using supervised learning methods. To compute the optimal policy of MDP for a complex traffic signal control problem, RL algorithm needs to deal with a large-scale state-space which makes computation more expensive. In this paper, we study the use of a RL-based QL and Q-learning with function approximation(QLFA) technique on the traffic control system.

Prashanth and Bhatnagar (2011) proposed RL based Q-learning algorithm and Q-learning with function approximation for a complex road network. In this literature they implemented this algorithm in different network settings and compared the performance. This algorithm can be easily implemented, converges quickly and requires less computational efforts due to smaller cardinality of state space [1], [2]. Xu et al. (2014) discussed about recent developments in RL algorithm with function approximations [3]. This survey analyzed convergence, and feature representation from theoretical perspective. Abdulhai et al. studied Q-learning with lookup table representation for a single intersection and the algorithm developed to switch green time for all phase in equal priority. This method computationally expensive as it deals with full state representation [4]. In [5], a self-organised traffic light control method was presented. The principle behind allocation of green time is based on the threshold value of elapsed time and number of vehicle in the lane. Queue length was not a direct parameter for sign calculation. In [6]-[8], multi-agent RL framework was used to control and coordinate traffic signal in a network, where every junction works as an agent. Partially and completely observed MDP were used to observe traffic state in the signal control problem. They showed convergence of average waiting time using max-plus RL algorithm to a large-scale problem. X. Liang et al. (2019) proposed deep reinforcement learning model for traffic light control [9]. MDP state was a tuple of positions and speed information of vehicle, reward was waiting time difference between two cycles, and change of green duration was the action. They proposed a convolution neural network (CNN) to link the complex high dimensional large state with the limited actions pair [10], [11]. CNN helps to perceive more state related information in discrete traffic state encoding method, while deep RL agent for traffic signal control reduces average cumulative delay and average queue length compared to one single hidden layer neural network (NN) by 60\%-80\% [12]. Deep NN combining with RL technique is a very efficient method to solve complex traffic light control problem. Use of deep policy gradient and value function-based RL can predict the best possible action to optimize average queue length and average waiting time for an adaptive traffic control system [13]. N. Casas (2017) proposed a deep learning approach to handle large dimensional traffic input variables in the form of deep deterministic policy gradient (DDPG) algorithm in a complex network. The drawbacks of
popular QL algorithm in case of handling large state problem can be solved by using DDPG method. Casas et al., showed DDPG algorithm converged at higher reward return after less number of iteration than traditional RL method [14]. Tantawy et al. (2014) investigated RL learning methods, traffic state representations, action selection methods, traffic signal phasing scheme, reward definitions with variability of flow arrivals to the intersection. It is found that QL and state-action-rewardstate-action (SARSA) performed almost the same whereas $\operatorname{TD}(\lambda)$ performed worse with higher $\lambda$ value and $\epsilon$-greedy, softmax methods allowed for faster convergence in terms of action selection method [15] .

Green time allocation based on the different learning methods failed to allocate the optimal action in round robin manner at the intersection approaches. In our paper, we ensured the simulation process in such a manner that it will always impose optimal green time to the approaches in a cyclic manner. We consider the problem of a traffic signal of fixed cycle length with adaptive control of green timing using QL and QLFA algorithm. We study the performance of QLFA using a linear feature function which does not require features corresponding to the actions.

## II. Problem Statement

The problem definition is a simple one: Minimize the average delay at an isolated intersection. Average delay is a measure of the total accumulated amount of time waited by the vehicles divided by total number of vehicles at a red light. For this problem, we use QL and QLFA, where an agent based on the given state selects an appropriate action. We formulate the traffic signal control problem in the MDP framework. An MDP formulation requires the characterization of states, actions, costs, and the objective criterion. We explain the basic MDP framework as follows.

## A. MDP Framework

A Markov decision process (MDP) is a discrete time stochastic control process. It provides a mathematical framework for modeling decision making in situations where outcomes are partly random and partly under the control of a decision maker.

A MDP is defined by 4 -tuple $(S, A, R, P)$ where $S$-is a finite set of states. $A$ is the finite set of actions $\left(a_{1}, a_{2}, \ldots a_{n}\right)$ available from state $S . p(i, j, a)$ is the probability that action $a$ in state $i$ at time $t$ will lead to state $j$ at time $t+1$. $P_{r}\left(S_{n+1}=j \mid S_{n}=i, A_{n}=a, S_{(n-1)}=i_{(n-1)}, A_{(n-1)}=\right.$ $\left.a_{(n-1)}, \ldots, S_{0}=i_{0}, A_{0}=a_{0}\right)=p(i, a, j)$. These probabilities satisfy $p(i, a, j) \in[0,1] \forall i, j \in S, a \in A(i)$ and that $\sum_{j \in S} p(i, a, j)=1$, for any given $i \in S$ and $a \in A(i)$. A sequence of functions $\pi=\left(\mu_{1}, \mu_{2}, \ldots\right)$, with each $\mu_{n}$ : $S \rightarrow A, n \geq 1$, is said to be an admissible policy if $\mu_{n}(i) \in A(i), \forall i \in S$. Let $\Pi$ denote the set of all admissible policies. For a given admissible policy $\pi \in \Pi$, the value function $V^{\pi}: S \rightarrow R$ is defined by

$$
V^{\pi}(i)=E\left[\sum_{m=0}^{\infty} \gamma^{m} R\left(X_{m}, \mu_{m}\left(X_{m}\right)\right) \mid X_{0}=i\right]
$$

Let $\gamma \in(0,1)$ denote the discount factor. For all $i \in S$. Then the aim is to find optimal policy $\pi^{*}$ that gives the optimal value function $V^{*}: S \rightarrow R$, which is defined by

$$
V^{*}(i)=\max _{\pi \in \Pi} V^{\pi}(i) .
$$

Further, the optimal value function $V^{*}($.$) satisfies the bellman$ equation of optimality as

$$
V^{*}(i)=\max _{a \in A(i)}\left(R(i, a)+\gamma \sum_{j \in S} p(i, a, j) V^{*}(j)\right)
$$

where R is single stage reward and $V^{*}$ is optimal reward to go from a state i.

## III. Traffic Control Problem as an MDP

We consider an isolated intersection with four approaches and two way traffic. The proposed algorithm requires a description of states, actions and rewards. In this study, we named the incoming road as $m, n, o, p$. Our agent gives green time to all incoming roads in a cyclic manner. It will take action at the start of the cycle and all those instances are called as a time step.

1) State :States are defined on the basis of queue length of different incoming roads by a tuple $s \in S$ where $s=\left\{q_{m}, q_{n}, q_{o}, q_{p}\right\}$. we discretize the states into three values-\{low, medium,high\} to handle the curse of dimensionality in states space.
$$
q_{x}= \begin{cases}\text { low } & q_{x}(t) \leq 25 \\ \text { medium } & 25<q_{x}(t) \leq 50 \\ \text { high } & 50<q_{x}(t) \leq 76\end{cases}
$$
where $q_{x}(t)$ is the queue length at incoming road $x$, $x \in m, n, o, p$. Thus the total number of states become $3^{4}$.
2) Action : The action space is a discrete set of green times, $a \in A(s)$ which comprise the sign configuration of the traffic signal. $A(s)$ is the set of actions consist of green time ranging from 0 to 64 with a step of 16.
$$
\begin{gathered}
a=\left\{G_{m}, G_{n}, G_{o}, G_{p}\right\} \\
\sum G_{x}=64 \forall x \\
G_{x} \in\{0,16,32,48,64\}
\end{gathered}
$$
where $x \in m, n, o, p$. In this study, the cycle length is fixed at $80 s e c$ and yellow time at $4 s e c$. So, the available green time for the traffic movement through this intersection is $64 s e c$ per cycle. The agent will choose a green time for an incoming road from the set \{0, 16, 32, 48, 64\} such that summation of green times of all incoming road should be equal to 64. In the simulation run, it is observed that QL algorithm only selected actions of \{0, 16, 32\} from the set of action space $G_{x}$. Thus, the total number of feasible actions in our case is 19.

3) Reward :Reward is defined as the difference of sum of queue length of all incoming roads in consecutive decision step.
$$
R=\left(\sum q_{x}(n)-\sum q_{x}(n+1)\right)
$$
Where $n$ is time step.

## IV. Q-Learning Algorithm

Q-learning is a stochastic approximation algorithm that learns the optimal policy for an MDP by experiencing the simulation samples online. In this algorithm, we update the Q-factors associated with each state-action pairs. Q-factors defined for each policy provide a way to differentiate policies by measuring the effectiveness of actions in states under each policy. Here we defined Q-values $Q(s, a), s \in S$, and $a \in A$ as follows.

$$
Q(s, a)=\left(R(s, a)+\gamma \sum_{j \in S} p(s, a, j) V^{*}(j)\right)
$$

Based on (2), it is easy to see that

$$
V^{*}(s)=\max _{a \in A} Q(s, a)
$$

From (3) and (4), we obtained the following form of the Bellman equation of optimality.

$$
Q(s, a)=\left(R(s, a)+\gamma \sum_{j \in S} p(s, a, j) \max _{b \in A(j)} Q(j, b)\right)
$$

Though, in (2), the minimization is immediately to the right of the equality, in (5), it gets pushed inside the summation on the right, because we are no longer looking at just state values but at values of state-action tuple. Thus, the online incremental update will be stochastic (Q-learning) algorithm.

$$
\begin{array}{r}
Q_{t+1}(s, a)=Q_{t}(s, a)+a(t) \times(R(s, a) \\
\left.+\gamma \max _{b \in A\left(\eta_{t}(s, a)\right)} Q_{t}\left(\eta_{t}(s, a), b\right)-Q_{t}(s, a)\right)
\end{array}
$$

We can start this algorithm by arbitary initializing values of all $Q_{0}(s, a)$ as zero and $\eta_{t}(s, a), t \geq 0$, are i.i.d random variables that have the distribution $p(i, a,$.$) , i.e., \eta_{t}(i, a)=j$ with probability $p(i, a, j)$. Step sizes that satisfy the following condition: $a(t), t \geq 0$

$$
\sum_{t} a(t)=\infty, \sum_{t} a(t)^{2}<\infty
$$

We choose the step size for our experiment as $a(t)=1 / t$, $t \geq 1$. Upon convergence, we obtained the optimal Q-value function and hence, the optimal policy as well.

## V. Q-learning with Function Approximation Algorithm

The above approach requires a lookup table to store the Qvalues for every possible $(s, a)$ tuple. It becomes computationally expensive for larger road network that involves multiple junctions. In this case we have $(19 \times 81)=1539$ state-action pairs. We can reduce it by introducing a function that approximate the Q-values. Here, we do not use the conventional linear approximator but we introduced a non-linear approximation which does not consider features corresponding to action. It approximates Q-value of a state action tuple for a given action by a linear relation.

$$
Q\left(s, a_{y}\right)=\left(\theta^{y}\right)^{T} \dot{\sigma}_{s}
$$

Where $a_{y} \in A, y \in(1 \ldots 19)$ and $\sigma_{s}$ is feature vector. So, there will be 19 equations one for each action. We take queue length of the incoming roads as the feature in our algorithm.

$$
\sigma_{s}=\left(1, Q_{m}, Q_{n}, Q_{o}, Q_{p}\right)
$$

$\theta^{y}$ is a vector, ( $\theta_{0}^{y}, \theta_{1}^{y}, \theta_{2}^{y}, \theta_{3}^{y}, \theta_{4}^{y}$ ), where $\theta_{0}^{y}, \theta_{1}^{y}, \theta_{2}^{y}, \theta_{3}^{y}, \theta_{4}^{y}$ are tunable parameters. Now we have five parameters for every action and nineteen actions. So the total number of tunable parameters are $95(19 \times 5)$. Let $\theta_{t}^{y}$ be the $t^{t h}$ update of the parameter $\theta^{y}$. The QLFA algorithm uses the following updates rule:

$$
\begin{array}{r}
\theta_{t+1}^{y}=\theta_{t}^{y}+\alpha(n) \sigma_{s_{t}} \times\left(R\left(s_{t}, a_{t}\right)\right. \\
\left.+\gamma \max _{a \in A\left(S_{t+1}\right)}\left(\theta_{t}^{y}\right)^{T} \sigma_{s_{t+1}}-\left(\theta_{t}^{y}\right)^{T} \sigma_{s_{t}}\right)
\end{array}
$$

The action $a_{t}$ is chosen in state $s_{t}$ according to $a_{t}=$ $\arg \max _{a \in A} \theta_{t}^{T}$. So when our agent takes action the parameter corresponding to that action will get updated.

## VI. Simulation Experiments

We use a microscopic simulation software SUMO (simulation of urban mobility) for implementation and evaluation of the proposed algorithm. The geometry of the intersection used in this study is shown in figure-1. 2-lane 2-way approaches of

![](https://cdn.mathpix.com/cropped/c134b34a-9b06-49f0-b805-901584e1a67b-3.jpg?height=602&width=797&top_left_y=1465&top_left_x=1121)
Fig. 1. Isolated Intersection with Traffic volume

length 500m. Traffic arrival rate at incoming roads are defined as: EB-120vph, WB-120vph, NB-200vph and in SB-305vph. Simulation period is defined as $3600 s e c$. We used a $\epsilon$-greedy exploration strategy in which the agent takes an optimal action with probability of $(1-\epsilon)$ and a random feasible action with probability $\epsilon$. In this case, we have chosen 0.6 as $\epsilon$ and reduced it by 0.05 after every episode. We defined $\gamma$ as 0.8 and different $\alpha(n)$ in both the cases; for QL $1 / t$ and for QLFA $10^{-5} / t$.

Where $t$ is the number of previous updates of a state-action tuple and tunable parameter in QL and QLFA respectively.

## VII. Result

![](https://cdn.mathpix.com/cropped/c134b34a-9b06-49f0-b805-901584e1a67b-4.jpg?height=582&width=855&top_left_y=391&top_left_x=191)
Fig. 2. A comparison of the average delay per vehicle at the intersection during the evaluation time for the proposed methods

We compare the performance of TLC algorithm using the average delay and average number of vehicle in the system and the performance plot are shown in the figures-2,3, and 4. In figure-2 we compare the average delay per episode between QL and QLFA. The average delay at the convergence point are almost the same for both the algorithms. However, QLFA converges qicker than QL algorithm. In figures-3 and 4, it can be observed that the average number of delayed vehicle decreased over the episodes in both the algorithms and converged almost on same value, again QLFA converging slighly earlier than QL algorithm. Moreover, QLFA algorithm was more efficient compared to QL from the beginning. The number of delayed vehicles did not exceed over 26 vehicles with QLFA algorithm, where as it went up to 46 vehicles with the QL algorithm. However, QLFA algorithm had higher oscillations in the number of delayed vehicles compared to that with the QL algorithm. Finally, it shows that the congestion decreased over the learning episodes.

## VIII. Conclusion

We formulated the traffic signal control problem as a discounted cost MDP and applied the QL and QLFA algorithms at an isolated intersection. Both the performance parameters, delay and throughput were almost same at the point of convergence. If we see from performance point of view both the algorithms are able to decrease the congestion but from implementation point of view QLFA is superior to QL as it is computationally efficient and can be implemented on a bigger network. To the best of our knowledge, this method is more useful than fully actuated traffic control in a congestion state where initial and maintenance cost is higher than that of other control types due to the amount of detection required. Future work concerns the efficiency of the algorithms with

![](https://cdn.mathpix.com/cropped/c134b34a-9b06-49f0-b805-901584e1a67b-4.jpg?height=475&width=763&top_left_y=191&top_left_x=1145)
Fig. 3. Performance of reward function, average queue length of the intersection using the proposed QLFA algorithm during the evaluation time.

![](https://cdn.mathpix.com/cropped/c134b34a-9b06-49f0-b805-901584e1a67b-4.jpg?height=496&width=788&top_left_y=812&top_left_x=1126)
Fig. 4. Performance of reward function, average queue length of the intersection using the proposed QL algorithm during the evaluation time

different traffic conditions and demand at the intersection during the course of the day. Further, queue length and delay for each approach can be analyzed to optimize each approach's performance.

## Acknowledgment

Authors would like to thank Dr. L A Prashanth, Assistant professor, Computer Science and Engineering at IIT Madras for his valuable advices and Mr. Khoshlendar Singh for his help with simulation.

## References

[1] P. LA and S. Bhatnagar, "Reinforcement learning with function approximation for traffic signal control," IEEE Transactions on Intelligent Transportation Systems, vol. 12, no. 2, pp. 412-421, 2011.
[2] N. S. Jadhao and A. S. Jadhao, "Traffic signal control using reinforcement learning," in 2014 Fourth International Conference on Communication Systems and Network Technologies, 2014, pp. 1130- 1135.
[3] X. Xu, L. Zuo, and Z. Huang, "Reinforcement learning algorithms with function approximation: Recent advances and applications," Information Sciences, vol. 261, pp. 1-31, 2014. [Online]. Available: http://www.sciencedirect.com/science/article/pii/S0020025513005975
[4] B. Abdulhai, R. Pringle, and G. J. Karakoulas, "Reinforcement learning for ${ }_{¡} \mathrm{i}_{i}$ true ${ }_{\mathrm{i}} / \mathrm{i}_{\mathrm{i}}$, adaptive traffic signal control," Journal of Transportation Engineering, vol. 129, no. 3, pp. 278-285, 2003.
[5] S.-B. Cools, C. Gershenson, and B. D'Hooghe, Self-Organizing Traffic Lights: A Realistic Simulation. London: Springer London, 2008, pp. 41-50. [Online]. Available: https://doi.org/10.1007/978-1-84628-982-83

[6] B. Bakker, S. Whiteson, L. Kester, and F. C. A. Groen, Traffic Light Control by Multiagent Reinforcement Learning Systems. Berlin, Heidelberg: Springer Berlin Heidelberg, 2010, pp. 475-510. [Online]. Available: https://doi.org/10.1007/978-3-642-11688-9 ${ }_{1} 8$
[7] Prabuchandran K.J., Hemanth Kumar A.N, and S. Bhatnagar, "Multi-agent reinforcement learning for traffic signal control," in 17th International IEEE Conference on Intelligent Transportation Systems (ITSC), 2014, pp. 2529-2534.
[8] M. Abdoos, N. Mozayani, and A. L. C. Bazzan, "Traffic light control in non-stationary environments based on multi agent q-learning," in 2011 14th International IEEE Conference on Intelligent Transportation Systems (ITSC), 2011, pp. 1580-1585.
[9] X. Liang, X. Du, G. Wang, and Z. Han, "A deep reinforcement learning network for traffic light cycle control," IEEE Transactions on Vehicular Technology, vol. 68, no. 2, pp. 1243-1253, 2019.
[10] L. Li, Y. Lv, and F. Wang, "Traffic signal timing via deep reinforcement learning," IEEE/CAA Journal of Automatica Sinica, vol. 3, no. 3, pp. 247-254, 2016.
[11] H. Wei, G. Zheng, H. Yao, and Z. Li, "Intellilight: A reinforcement learning approach for intelligent traffic light control," in Proceedings of the 24th ACM SIGKDD International Conference on Knowledge Discovery amp; Data Mining, ser. KDD '18. New York, NY, USA: Association for Computing Machinery, 2018, p. 2496-2505. [Online]. Available: https://doi.org/10.1145/3219819.3220096
[12] W. Genders and S. Razavi, "Using a deep reinforcement learning agent for traffic signal control," 2016.
[13] S. S. Mousavi, M. Schukat, and E. Howley, "Traffic light control using deep policy-gradient and value-function based reinforcement learning," 2017.
[14] N. Casas, "Deep deterministic policy gradient for urban traffic light control," 2017.
[15] S. El-Tantawy, B. Abdulhai, and H. Abdelgawad, "Design of reinforcement learning parameters for seamless application of adaptive traffic signal control," Journal of Intelligent Transportation Systems, vol. 18, no. 3, pp. 227-245, 2014. [Online]. Available: https://doi.org/10.1080/15472450.2013.810991
