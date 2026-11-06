# A multi-agent reinforcement learning method with curriculum transfer for large-scale dynamic traffic signal control 

Xuesi Li ${ }^{\mathbf{1}} \cdot$ Jingchen $\mathbf{L i}^{\mathbf{1}} \cdot$ Haobin Shi ${ }^{\mathbf{1}}$

Accepted: 18 April 2023 / Published online: 3 June 2023
© The Author(s), under exclusive licence to Springer Science+Business Media, LLC, part of Springer Nature 2023


#### Abstract

Using reinforcement learning to control traffic signal systems has been discussed in recent years, but most works focused on simple scenarios such as a single crossroads, and the methods aiming at large-scale traffic scenarios face long-time training and suboptimal results. In this work, we develop a new multi-agent reinforcement model for large-scale traffic signal control tasks, and a curriculum transfer learning method is developed to optimize the joint policy step by step. The policies for different intersections are trained in a partially observable Markov decision process with centralized training and decentralized execution mechanism, and we design transformer modules for both the policy and evaluation networks by attention mechanism. We first train policies in a simple traffic scenario, and then these policies are transferred to the next curriculum by policy reloading, while the experiences of the source task are reused selectively. With the number of agents increasing, our method can achieve satisfactory performances quickly by reusing the knowledge from previous curriculums. We conduct several experiments on the Cityflow testbed. In the case of more than 10 crossroads, our model improve the mean reward from 3.0 to 5.0.


Keywords Traffic signal control • Reinforcement learning • Curriculum learning

## 1 Introduction

Traffic jam has been an urgent problem in modern human society [1]. According to statistics, the social loss caused by traffic congestion in the United States is as high as 124 billion US dollars every year. Improving the conditions for urban traffic is closely relevant to urban efficiency, further reducing the economic costs and manpower resources required by traffic management. The reasons for traffic jams come from many factors, such as the number of overloaded vehicles and unreasonable road structure, which may need long-term planning and improvement by the government to solve. Nowadays, the most widely used traffic signal control system is still based on some fixed rule or schedule, which

[^0]cannot adapt to changeable traffic conditions, resulting in low utilization efficiency of roadways and intersections [2].

With the development of big data and artificial intelligence technology, intelligent control of traffic lights can become a direct factor in reducing traffic congestion [3]. More and more researchers have attempted to learn adaptive traffic signal control policies by machine learning technologies, in which reinforcement learning is the most feasible one [4]. Reinforcement learning has a characteristic of interacting with environments directly, and the typical method is modeling the road intersection as an agent, while the whole environment is regarded as a Markov Decision Process. In recent years, there have been some efficient methods introducing reinforcement learning into traffic signal control [5]. Some researchers just aim at an independent crossroad. For example, Intellilight [6] proposed a reinforcement learning based method and verified it on the real-world traffic data, FRAP [7] leveraged the intuitive principle of phase competition in traffic signal control to design reinforcement learning model, and PressLight [8] combined reinforcement learning with fixed rules in the transportation field to maximize the throughput of the traffic network. These works outperformed traditional rule-based methods, but the coordination among several crossroads is neglected.

Modeling several crossroads as an agent is feasible in theory. However, the following problem is that the joint action space and state space are too huge, which is also called the curse of dimensionality [9]. To control multiple crossroads simultaneously, some researchers attempted to enhance traffic signal control by multi-agent reinforcement learning technologies [10], such as Colight [11], using graph attentional networks to facilitate communication. The existing multi-agent reinforcement learning frameworks are usually based on the Centralized Training and Decentralized Execution mechanism (CTDE) [12], by which every agent can learn its own policy independently with a centralized evaluation. This characteristic makes multi-agent reinforcement learning be the mainstream in traffic signal control.

The number of crossroads in the real world may be huge. Suppose we model these crossroads as agents with the same number and directly train them in the given environment. In that case, the required training time and computational cost will be unaffordable, while the complexity coming from the increasing of crossroads' number may make the learned policies misconvergence or converge to suboptimal results. For this reason, transfer learning [13] techniques are introduced into traffic signal control, reusing previous knowledge to accelerate the training processes. Xu et al. [14] measured the similarities of traffic conditions, proposing a targeted transfer reinforcement learning model for traffic signal control. Norouzi et al. [15] took experiences as the transfer object, sharing replay buffer among agents. Most existing methods focused on inter-agent transfer. That is, different traffic lights receive knowledge from each other, while all agents need to optimize their policies in this process. Although inter-agent transfer can accelerate the training process to some extent, it cannot achieve a jump start in a large-scale traffic signal control scenario, and the immature experience in the early stage of the training may discourage agents from reaching the flat region of the policy surfaces. From this point of view, curriculum learning [16] is more suitable for large-scale traffic signal control tasks. The training can be started in a simple scenario, and the next curriculum reuses the knowledge while providing further optimization.

This paper is the first work that introduces curriculum learning into traffic signal control tasks, enhancing the control policies for large-scale traffic lights. We first propose a new multi-agent reinforcement learning method, providing more efficient representation results for agents by attention mechanism, and then a curriculum learning method based on policy reloading and experience reusing is developed. The main contributions of our works are summarized as follow:

- We design a more efficient multi-agent reinforcement learning model for traffic signal control task, using attention mechanism to capture the coordination among different crossroads.
- We develop a curriculum learning method to train traffic signal control policies in large-scale scenarios. Our work presents that curriculum learning is a feasible method to be applied in traffic control.
- We conducted several experiments on the Cityflow simulation platform to verify our model, and the experiment results show that our method can learn more advanced policies in large-scale traffic signal control tasks than traditional or other reinforcement learning based methods.

The rest of this paper is organized as follow: The background and problem definition is given in the second and third section. In the fourth section, we present the multi-agent reinforcement learning model, while the proposed curriculum learning method is described. Next, in the fifth section, we present and discuss the results of our experiments. Finally, we conclude in the sixth section and give directions for future research.

## 2 Background

As a branch of reinforcement learning, multi-agent reinforcement learning has shown its worth in many scenarios, such as unmanned aerial vehicles [17], robot soccer [18], and multiaccess edge computing [19]. The Markov Decision Process for a multi-agent system with $N$ agents can be modeled as $\langle O, A, P, R, \gamma\rangle$, where $O=\left(O_{1}, O_{2}, \ldots, O_{N}\right)$ is the joint state space, $A=\left(A_{1}, A_{2}, \ldots, A_{N}\right)$ represents the joint action space, $P: O \leftarrow(O, A)$ denotes the joint state transition function, and $\gamma$ is the discounted factor. Different from single agent reinforcement learning, multi-agent is much more complex because every agent cannot learn its policy directly without the consideration of others' behavior. For this reason, the mainstream method in the multi-agent reinforcement learning community is the CTDE mechanism [12]. That is, each agent makes decisions according to its own observation, while the evaluation process needs to take the behaviors of others into account. This unbiased evaluation makes agents can update their policies in the right direction under various configurations. Based on the CTDE mechanism, many researchers have enhanced multi-agent reinforcement learning in recent years. Iqbal et al. [20] introduced the self-attention mechanism [21] into multi-agent reinforcement learning, developing the multi-agent actorattention-critic (MAAC) method, which is the state-of-the-art model in many multi-agent tasks. Ryu et al. [22] proposed a hierarchical graph attention network, which is used to model the hierarchical relationships among multiple agents. Using multi-agent reinforcement learning technologies in traffic signal control scenarios has been a mature issue. The traffic scenario changing with traffic signal can be modeled as a Markov Decision Process, while the traffic congestion can
reflect the reward function. So that reinforcement learning is a feasible method to optimize traffic signal control in Smart City.

In 2016, Arel et al. [23] first applied deep Q learning [24] to traffic signal control, and this reinforcement learning based method greatly outperformed rule-based methods. Soon, researchers started to combine more and more reinforcement learning methods with traffic signal control scenarios, improving the efficiency of Smart City constantly. Genders et al. [25] model three state representations for traffic conditions, comparing their performance using the asynchronous advantage actor-critic algorithm. Mushtaq et al. [26] proposed a Smart Re-routing technique to improve reinforcement learning for managing traffic flow, which is designed for autonomous vehicles. Multi-agent reinforcement learning methods are usually used for some scenarios. Some researchers used hierarchical reinforcement learning [27], in which recurrent neural networks are introduced to delivery memories. Besides, graph reinforcement learning is also a feasible way to train multi-agent reinforcement learning based traffic signal control policies. A typical work is Graph Convolutional Policy Network [28], considering dynamic network and data defects. However, a problem worth considering is how to accelerate the training process and learn more advanced policies in the case of large-scale scenarios. Li et al. [29] built introducing a communication protocol to share knowledge among agents, speeding up the convergence of the model without significantly increasing the computational burden. Tong et al. [30] developed a Cooperative Group-Based Multi-Agent reinforcement learning method for traffic signal control to stabilize the learning convergence. Table 1 is a selective overview for multi-agent reinforcement learning based traffic signal control methods. In most existing works, the numbers of crossroads were not larger than
5. Traditional multi-agent reinforcement learning methods have no ability to learn satisfactory policies. In traffic signal control, the computational complexity will rise with the number of crossroads, and the too-long training time makes these methods hard to be applied.

Multi-agent curriculum learning [42] is designing a series of curriculums for agents, and the multi-agent system can learn more advanced policies by transferring knowledge among curriculums. The transfer among curriculums can be regarded as transfer in similar domains, so that the transfer object can be explicit such as policies, parameters, and experiences, while agents in the target task have no need to consider the negative transfer. Curriculum learning is useful in complex tasks, and it has shown its worth in robot soccer. However, no existing work has leveraged multi-agent curriculum learning to improve traffic signal control yet.

## 3 Problem definition

In this work, we consider the multi-intersection traffic signal control problem with $N(N \gg 1)$ traffic signals. Each intersection consists of four roads with different directions, which is shown in Fig. 1. Vehicles can enter this intersection from four directions, and each direction has three driveways: left-turn lane, straight lane, and right-turn lane. We define eight movement signals as Fig. 1, in which turning right is not taken into account because vehicles can turn right freely in general traffic rules. We set eight traffic signal phases for each intersection, which is shown in Fig. 2. Each phase allows two movement signals, while the other six movement signals are forbidden.

Each intersection is controlled by a reinforcement learning agent, and the whole traffic signal control system is

Table 1 A selective overview for multi-agent reinforcement learning based traffic signal control methods
| Method | Framework | Cooperation | Platform | Crossroads |
| :--- | :--- | :--- | :--- | :--- |
| Deep Q-Learning [23] | Value-based | With communication | Matlab | 2,4 |
| DDPG [31] | Policy-based | Without communication | Aimsun | 5 |
| MPLight [32] | Value-based | Without communication | CityFlow | 5 |
| A2C [33] | Policy-based | Joint action | SUMO | 4 |
| RL-TSC [34] | Value-based | Without communication | SUMO | 2 |
| PG-QL [35] | Both studied | - | SUMO | 1 |
| Graph RL [36] | Value-based | With communication | SUMO | 2 |
| PG-AC-TLC [37] | Both Studied | Signal Global | GLD | 3 |
| Time Baseline [38] | Policy-based | - | sumo | 5 |
| STMARL [39] | Value-based | With communication | SUMO | 5 |
| Intellilight [40] | Value-based | - | SUMO | 1,3,4,5 |
| Presslight [41] | Value-based | Without communication | CityFlow | 2,5 |
| Colight [28] | Value-based | With communication | CityFlow | 2,5 |
| FRAP [7] | Value-based | Without communication | CityFlow | 4,5 |


Fig. 1 The roads and movement signals in intersections
![](https://cdn.mathpix.com/cropped/3bfea885-39ee-4667-bf2b-6565adfc16a3-04.jpg?height=642&width=1264&top_left_y=191&top_left_x=629)

model as a Partially Observable Markov Decision Process (POMDP), which is denoted by $(S, O, A, P, R, \pi, \gamma)$, where $S$ contains all the states characterizing the environment, $O=\left(O_{1}, O_{2}, \ldots, O_{N}\right)$ is the partial observation space for the $N$ agents, $A=\left(A_{1}, A_{2}, \ldots, A_{N}\right)$ represents the corresponding action spaces, $P: S \leftarrow(S, A)$ is the state transition function, $R=\left(r_{1}, r_{2}, \ldots, r_{N}\right)$ is the reward function, $\pi=\left(\pi_{1}, \pi_{2}, \ldots, \pi_{N}\right)$ is the control policies for the $N$ agents, and $\gamma$ denotes the discounted factor. The purpose of reinforcement learning is to learn an efficient joint policy $\pi$, which can make each intersection select a reasonable phase at next time to minimize its vehicle queue length.

In our work, the partial observation for an agent consists of the current phase, vehicle locations, and vehicle speeds in the roads of the corresponding intersection. Every agent

![](https://cdn.mathpix.com/cropped/3bfea885-39ee-4667-bf2b-6565adfc16a3-04.jpg?height=704&width=391&top_left_y=1627&top_left_x=395)
Fig. 2 The eight traffic signal phases

has eight selectable actions as Fig. 2. For the $i$-th agent, its reward at time $t$ is

$$
r_{t}^{i}=\sum_{j=1}^{4} \sum_{k=1}^{3}\left(l_{i, t}^{j, k}-l_{i, t+1}^{j, k}\right)
$$

Where $l_{i, t}^{j, k}$ is vehicle queue length of the $k$-th lane in its $j$-th road.

## 4 Our method

In a large-scale traffic signal control task, using multi-agent reinforcement learning algorithms to learn the joint policy directly will cause a too-long training time and training cost, while partial observations also make the learned policies suboptimal. Aiming at the two problems, we leverage the curriculum learning mechanism to enhance the learned policies. We first train policies in a simple scenario that contains few intersections, then the learned policies are transferred to a more complex curriculum. Finally, the original task can reuse the knowledge from previous curriculums to learn more advanced policies in a short training time. In this section, we first describe the multi-agent reinforcement learning model we used in this work, and the proposed curriculum learning is presented in the second subsection.

### 4.1 Multi-agent reinforcement learning model

In multi-agent reinforcement learning, the cooperation among agents is strongly related to the learned policies. This work leverages the attention mechanism to enhance the coordination of multi-agent systems, using the transformer to capture the interaction adaptively. Each agent is assigned
a decentralized policy network and a centralized evaluation network. That is, our model is based on an actor-critic framework. Besides, we introduce an attention module into both the policy and evaluation networks to improve the learned policies and evaluation severally.

For the $i$-th intersection, its partial observation is $O_{i}=$ ( $o_{i}^{1}, o_{i}^{2}, o_{i}^{3}, o_{i}^{4}, p_{i}$ ), where $o_{i}^{j}$ is the state of its $j$-th road and $p_{i}$ is its phase at the current time.. $o_{i}^{j}=\left[v_{i}^{j}, l_{i}^{j}\right]$, in which $v_{i}^{j}$ is the states of vehicles and $l_{i}^{j}$ denotes the vehicle queue lengths. Both $v_{i}^{j}$ and $l_{i}^{j}$ have three channels corresponding to the three lanes. The policy network is shown as Fig. 3. The transformer for it takes $p_{i}$ as query, generating scores for $o_{i}^{1}, o_{i}^{2}, o_{i}^{3}, o_{i}^{4}$. Specifically, three transformation matrixes $\left(W^{Q}, W^{K}, W^{V}\right)$ are built to conduct the transformer. For the $j$-th road's state $o_{i}^{j}, W^{K}$ and $W^{V}$ first generate its key $k e y_{i}^{j}$ and value $v a l u e_{i}^{j}$ by matrix multiplication:

$$
\begin{aligned}
k e y_{i}^{j} & =o_{i}^{j} \times W^{K}, \\
\text { value }_{i}^{j} & =o_{i}^{j} \times W^{V},
\end{aligned}
$$

while quer $y_{i}$ is generated by $W^{Q}$ with $p_{i}$ :

$$
\text { query }_{i}=p_{i} \times W^{Q}
$$

The transformer module in the policy network is used to capture the current phase's attention value on different roads, so that $p_{i}$ is regarded as the query body. After that, the attention score for the $j$-th road is calculated by:

$$
\operatorname{score}_{i}^{j}=\frac{\text { quer }_{i} \times \text { key }_{i}^{j, T}}{\sqrt{d_{k}}},
$$

where $d_{k}$ is the dimensionality of $k e y_{i}^{j}$. All scores are handled by a Softmax function to get the final attention value:

$$
\operatorname{att}_{i}^{1}, \ldots, \operatorname{att}_{i}^{4}=\operatorname{Softmax}\left(\operatorname{scor} e_{i}^{1}, \ldots, \operatorname{scor} e_{i}^{4}\right) .
$$

$a t t_{i}^{j}$ presents the importance of the $j$-th road in the decision for the $i$-th agent, and the transformer result $h_{i}$ is:

$$
\begin{aligned}
h_{i}^{j} & =\text { value }_{i}^{j} \cdot \text { att }_{i}^{j} \\
h_{i} & =\text { Concatenate }\left[p_{i}, h_{1}^{j}, h_{2}^{j}, h_{3}^{j}, h_{4}^{j}\right],
\end{aligned}
$$

and it is regarded as the latent state for the $i$-th agent to make decision. At time $t$, the action of the $i$-th agent is output by policy network $\pi\left(; \theta_{\pi_{i}}\right)$ :

$$
a_{i, t} \pi\left(f\left(\operatorname{transformer}\left(O_{i, t}\right)\right) ; \theta_{\pi_{i}}\right),
$$

where $f$ (.) denotes the fully-connected layer in Fig. 3.
Different from the policy network, the evaluation network in our model is centralized. For the $i$-th agent, its evaluation network is shown as Fig. 4. Make other intersections close to

Fig. 3 The policy network for the $i$-th agent
![](https://cdn.mathpix.com/cropped/3bfea885-39ee-4667-bf2b-6565adfc16a3-05.jpg?height=1037&width=1097&top_left_y=1436&top_left_x=798)

Fig. 4 The evaluation network for the $i$-th agent
![](https://cdn.mathpix.com/cropped/3bfea885-39ee-4667-bf2b-6565adfc16a3-06.jpg?height=976&width=1095&top_left_y=191&top_left_x=798)

the $i$-th intersection as its neighbors: $\hat{N}_{i}=\left(\hat{N}_{i}^{1}, \ldots, \hat{N}_{i}^{m} \mid\right.$ $m \leq 4)$. The policy network of the $i$-th agent takes $O_{i}, a_{i}$, and its neighbours behaviors as the input, leveraging a transformer module to capture the impact of neighbours on the $i$-th agent's decision. There are also three transition matrixes in the transformer module. First, each behavior calculates its value and key through $W^{V}$ and $W^{K}$ :

$$
\begin{aligned}
\text { value }_{j} & =a_{j} \times W^{V}, \\
\text { key }_{j} & =a_{j} \times W^{K}, \\
j & \in\left[\hat{N}_{i} \cup i\right],
\end{aligned}
$$

Then the partial observation for the $i$-th agent are concatenated with $a_{i}$, fed to $W^{Q}$ for generating query:

$$
\text { query }=\text { concatenate }\left(O_{i}, a_{i}\right) \times W^{Q} .
$$

The score for the $j$-th agent's behavior in the evaluation for the $i$-th policies is

$$
\text { score }_{j}=\frac{\text { quer }_{i} \times \text { key }_{j, T}}{\sqrt{d_{k}}},
$$

and the attention values are also generated by a Softmax function:

$$
\begin{aligned}
& \operatorname{att}_{i}, \operatorname{att}_{\hat{N}_{i}^{1}}, \ldots, \operatorname{att}_{\hat{N}_{i}^{m}} \\
= & \operatorname{Softmax}\left(\operatorname{score}_{i}, \operatorname{score}_{\hat{N}_{i}^{1}}, \ldots, \operatorname{score}_{\hat{N}_{i}^{m}}\right) .
\end{aligned}
$$

The latent state for the evaluation network consists of the observation for the $i$-th agent and the transformer results:

$$
\begin{aligned}
h_{i}^{j} & =\text { value }_{j} \cdot \text { att }_{j} \\
h_{i} & =\text { Concatenate }\left[O_{i}, h_{i}^{i}, h_{i}^{\hat{N}_{i}^{1}}, \ldots, h_{i}^{\hat{N}_{i}^{m}}\right] .
\end{aligned}
$$

The Q-value for $a_{i}$ at time $t$ can be described as $Q\left(a_{i, t},\left(O_{i, t}, x_{i, t}\right) ; \theta_{Q_{i}}\right)$, where $x_{i, t}=\left(a_{i, t}, a_{\hat{N}_{i}^{1}, t}, \ldots\right.$, $a_{\hat{N}_{i}^{m}, t}$ ) is the behaviors of neighbours.

In our model, the policy network is decentralized, fed by the partial observation of the $i$-th agent, providing the decision for the $i$-th intersection. The transformer module in the policy network acts on the state of different roads, capturing the impacts of these roads on the current phase. As for the centralized evaluation network, its input consists of all neighbours' behavior and the partial observation for the current agent, by which the evaluation for its Q-value is almost unbiased. The transformer module in the evaluation network acts on the behaviors of different agents, while the behavior of the current agent is regarded as the query with its observation. This design is to adapt the effects of other agents' behavior on the decision of the current agent.

Although we make obvious changes on both the policy network and evaluation network, the whole model is still based on CTDE mechanism. That is, the training process for our model also relies on deterministic policy gradient. At time $t$, the $i$-th agent makes decision
according to its partial observation $O_{i, t}$, executes $a_{i, t}$ to interact with the environment and receives the reward $r_{t}^{i}$. After all agents execution their actions, an experience < $O_{i, t}, x_{i, t}, a_{i, t}, r_{i, t}, O_{i, t+1}, x_{i, t+1}>$ is stored into the $i$-th experience buffer $D_{i}$. The optimization goal for the $i$-th policy network is to maximize the expected reward for the $i$-th intersection:

$$
J\left(\theta_{\pi_{i}}\right)=E_{O_{i} \sim P(\pi), a_{i} \sim \pi_{i}}\left[\sum_{t=0}^{\infty} \gamma^{t} r_{t}^{i}\right],
$$

where $P(\pi)$ is the state transition probability with the joint policy $\pi=\left(\pi_{1}, \pi_{2}, \ldots, \pi_{N}\right)$. Using evaluation network, the reward $r_{t}^{i}$ is replaced with the Q-value $Q_{i}\left(a_{i, t},\left(O_{i, t}, x_{i, t}\right)\right)$ at time $t$. With deterministic policy, the corresponding policy gradient can be calculated as

$$
\begin{aligned}
\nabla_{\theta_{\pi_{i}}} J\left(\theta_{\pi_{i}}\right)= & E_{O_{i}, a_{i} \sim D_{i}}\left[\nabla_{\theta_{i}} \log \pi_{i}\left(a_{i} \mid O_{i}\right)\right. \\
& \left.\left.\nabla_{a_{i}} Q_{i}\left(a_{i},\left(O_{i}, x_{i}\right)\right)\right|_{a_{i}=\pi_{i}\left(O_{i}\right)}\right],
\end{aligned}
$$

where $\pi_{i}\left(a_{i} \mid O_{i}\right)$ is the probability of selecting $a_{i}$ in observation $O_{i}$ according $\pi_{i}$.

The update for the evaluation network is based on Qlearning. Make

$$
y=r_{t}^{i}+\gamma Q_{i}\left(a_{i, t+1},\left(O \_i, t+1, x \_i, t+1\right)\right),
$$

the loss function of the evaluation network is

$$
L\left(\theta_{Q_{i}}\right)=E\left[\left(Q_{i}\left(a_{i, t+1},\left(O_{i, t+1}, x_{i, t+1}\right)\right)-y\right)^{2}\right] .
$$

## 5 Curriculum learning framework

In a large-scale traffic signal control scenario, the joint policy learned by multi-agent reinforcement learning directly is usually not satisfactory, and the training time and cost may be unaffordable. So that we introduce curriculum learning into large-scale traffic signal tasks, training a simple (partial) scenario first, and then transferring the learned policies into the next curriculum step by step until it can work in the original task. For a large-scale traffic signal control task with $N$ intersections, we build $\left\lceil\log _{2} N\right\rceil$ curriculums, in which the $i$-th curriculum has $2^{i}$ intersections, and the last curriculum is the original task. We use policy reloading and experience replay to achieve curriculum transfer. That is, the transfer objects from the source curriculum to the target curriculum are the policy models (including policy network and evaluation network) and the experience buffers.

We divide the learned policies into four categories according to the number of neighbours. When transferring knowledge to the next curriculum, each agent is assigned a policy and experience buffer with the same categories randomly. If there are no source policies with the same category for an agent, it should be trained without knowledge transferring.

Let $\pi^{\prime}=\left(\pi_{1}^{\prime}, \pi_{2}^{\prime}, \ldots\right)$ denote the policies learned in the previous curriculum, and $D^{\prime}$ is the corresponding experience buffer. The curriculum learning framework is shown in Fig. 5. First, the policies $\pi=\left(\pi_{1}, \pi_{2}, \ldots\right)$ for the current curriculum are initialized by reloading the parameters of $\pi^{\prime}$. That is, for the $i$-th policy in $\pi$, its initialized parameters are the parameters for a source policy with the same category. As we mentioned before, once there are no source policies with the same category for an agent, it should be trained without knowledge transferring.

![](https://cdn.mathpix.com/cropped/3bfea885-39ee-4667-bf2b-6565adfc16a3-07.jpg?height=1213&width=824&top_left_y=1079&top_left_x=1064)
Fig. 5 The curriculum learning framework

After $\pi$ is initialized through parameter reloading, agents should interact with the environment to further optimize their policies. In the early stage of the training process, the experiences in the current experience buffer $D$ are not enough to update policies, so that we reuse the previous experience buffer $D^{\prime}$. In each update step, we sample $b$ experiences for the $i$-th agent from both $D_{i}$ and $D_{s_{i}}^{\prime}$ as a batch, where $s_{i}$ is the index of the source policy for $\pi_{i}$. With the experiences from $D_{i}$ and $D_{s_{i}}^{\prime}$, the policy gradient for $\pi_{i}$ can be rewritten as

$$
\begin{aligned}
\nabla_{\theta_{\pi_{i}}} J\left(\theta_{\pi_{i}}\right)= & \sum_{k=1}^{b}\left[\nabla_{\theta_{\pi_{i}}} \log \pi\left(a_{i, k, t} \mid O_{i, k, t}\right)\right. \\
& \left.\left.\nabla_{a_{i}} Q_{i}\left(a_{i},\left(O_{i, k, t}, x_{i, k, t}\right)\right)\right|_{a_{i}=\pi_{i}\left(O_{i, k, t}\right)}\right],
\end{aligned}
$$

while the loss function for the evaluation network can be calculated as

$$
L\left(\theta_{Q_{i}}\right)=\sum_{i}^{b}\left[\left(Q_{i}\left(a_{i, k, t+1},\left(O_{i, k, t+1}, x_{i, k, t+1}\right)\right)-y\right)^{2}\right],
$$

where $<O_{i, k, t}, x_{i, k, t}, a_{i, k, t}, r_{i, k, t}, O_{i, k, t+1}, x_{i, k, t+1}>$ is the $k$-th experience in this batch.

The curriculum learning mechanism used in this work is reloading the parameters of the previous curriculum to the current curriculum, by which the excellent policies and knowledge learned in the source task can be directly utilized. Besides, the policies initialized through parameter reloading have high confidence on $D^{\prime}$. Reusing $D^{\prime}$ can stable the training process for the current curriculum, enhancing the adaptability to the target curriculum for agents. The pseudocode for our model is given in Algorithm 1.

## 6 Experiment

In this section, we conduct several experiments on the CityFlow platform [43], which is the most popular experiment environment for traffic signal control, and our model is compared with a rule-based method and other reinforcement learning based methods. First, we present the scenario used in the experiments, and then the baseline methods are described, followed by the experimental settings. Finally, the result analysis and ablation experiment are given. The code of our experiment can be accessed through https://github. com/LiJingchen1212/CurriculumMARL-.

### 6.1 Scenario

We select two large-scale traffic signal control scenarios in our experiments. The one is a normal $3 \times 4$ road network

```
Algorithm 1 The Curriculum learning framework
Definition The original task with \(N\) intersections. The replay buffer
    for the previous curriculum is denoted by \(D\).
    Generate \(\left\lceil\log _{2} N\right\rceil\) curriculums, where the \(i\)-th curriculum has \(2^{i}\)
    intersections.
    for \(i=1\) to \(\left\lceil\log _{2} N\right\rceil\) do
        Generate a scenario with \(n=\min \left(2^{i}, N\right)\) intersections randomly.
        if \(\pi^{\prime}=\) None then
            Initialize \(n\) policy networks \(\pi\) and evaluation networks \(Q\).
        else
            Initialize \(n\) policy networks \(\pi\) and evaluation networks \(Q\) by
    policy reloading.
        end if
        while train do
            \(t=0\)
            Get the joint observation \(O_{t}\) for agents
            Calculate the joint action \(a_{t} \pi\left(O_{t}\right)\) and execution
            Calculate the reward according to Eq.(1), get the next obser-
    vation \(O_{t+1}\)
            for \(j=1\) to \(n\) do
                Store \(<O_{j, t}, x_{j, t}, a_{j, t}, r_{j, t}, O_{j, t+1, x_{j, t+1}}>\) to experience
    buffer \(D_{j}\)
                if \(D^{\prime}=\) None then
                    Update \(\pi_{j}\) and \(Q_{j}\) by (19) and (21)
                else
                    Update \(\pi_{j}\) and \(Q_{j}\) by (22) and (23)
                end if
            end for
            \(t=t+1\)
        end while
        \(D^{\prime}=D, \pi^{\prime}=\pi\)
    end for
```

with 12 intersections, which is shown in Fig. 6 (a). The other one is an irregular road network with 12 intersections, which is given in Fig. 6 (b). The two scenarios are selected to investigate our model's performance on both normal and irregular traffic signal control scenarios.

There are four curriculums for each task, and the numbers of intersections are 2, 4, 8, and 12 (the original task), separately. The road networks for the other three scenarios are generated randomly. In our experiments, the state of every vehicle consists of its location and speed. In each intersection, a vehicle has 10\% chance of turning left, 60\% chance of going straight, and $30 \%$ chance of turning right.

### 6.2 Baselines

In our experiments, four traffic signal control methods are selected as the baseline methods: KS-DDPG, MADDPG, ADQN, and FTC. All the first three are reinforcement learning based methods, and the last one is rule-based method.

KS-DDPG (Knowledge Sharing Deep Deterministic Policy Gradient) [29] designed a intra-agent transfer learning mechanism for traffic signal control tasks, using knwledge sharing to speed the training for homogeneous multi-agent systems. Compared with KS-DDPG, our method is a inter-

![](https://cdn.mathpix.com/cropped/3bfea885-39ee-4667-bf2b-6565adfc16a3-09.jpg?height=1011&width=1713&top_left_y=187&top_left_x=176)
Fig. 6 The two large-scale traffic signal control scenarios

agent transfer mechanism, and we enhance the policy model by the attention mechanism.

MADDPG (Multi-Agent Deep Deterministic Policy Gradient) [12] is the most popular baseline in the multi-agent reinforcement learning community, and many multi-agent reinforcement learning based traffic signal control methods are based on it. So that MADDPG is selected as a baseline method.

ADQN (Asynchronous Deep Q-Learning) [44] used asynchronous n-step Q-learning algorithm with a two hidden layer artificial neural network to control traffic signals. Compared with other methods, ADQN has a strict requirement on the reward function.

FTC (Fixed-time Traffic Light Control) is a rule-based method, greedily choosing the phase that maximizes the pressure (i.e., a metric related to the upstream and downstream queue lengths) [45].

In our experiments, our model is termed CL-MARL (Curriculum Learning based Multi-Agent Reinforcement learning model). Both the reinforcement learning based method (ADQN) and multi-agent reinforcement learning based method (CL-MARL, KS-DDPG, and MADDPG) set the discounted factor $\gamma$ to 0.95 , and the learning rate is 0.001 . The dimensionality of all transition matrixes in transformer modules is 64 . The fully-connected layer following the transformer module has 256 nodes. For other reinforcement learning or multi-agent reinforcement learning based method, we follow their original settings.

### 6.3 Results

We first conduct the experiment on the first curriculum (The previous curriculums are public for the two scenarios), investigating the advantage of our policy model. The first curriculum is simple, having two adjacent intersections.

![](https://cdn.mathpix.com/cropped/3bfea885-39ee-4667-bf2b-6565adfc16a3-09.jpg?height=605&width=818&top_left_y=1777&top_left_x=1064)
Fig. 7 The results on the first curriculum

Table 2 The quantitate results on the first curriculum, in which mean denotes the mean agent reward after training
| Method | mean agent reward | standard deviation |
| :--- | :--- | :--- |
| CL-MARL (ours) | 3.7 | 0.3 |
| KS-DDPG | 2.7 | 0.3 |
| MADDPG | 0.9 | 0.2 |
| ADQN | 3.2 | 0.3 |
| FTC | 0.6 | 0.1 |


The results are given in Fig. 7, from which we can know that all reinforcement learning (or multi-agent reinforcement learning) based methods can outperform FTC. Table 2 gives the quantitate results. Our CL-MARL and ADQN have clear advantages compared with KS-DDPG and MADDPG. Although KS-DDPG leverages knowledge sharing to accelerate the training, the knowledge transferred among agents is not feasible at the beginning of the training. As the prototype of other methods, MADDPG takes no improvement on the policy model, so that it cannot rival others. In a simple scenario, ADQN is hardly influenced by the reward function, so that its performance is similar to that of our CL-MARL.

Then we use our CL-MARL into the whole curriculum learning framework, while other methods train policies in the original directly. We conduct each curriculum 200 episodes. The results are given in Fig. 8, and Table 3 is the corresponding quantitate results. In both two scenarios, our CL-MARL achieved more than 5 mean agent rewards, while other methods lag far behind it. For a large-scale traffic signal control

Fig. 8 The results on the two scenarios
![](https://cdn.mathpix.com/cropped/3bfea885-39ee-4667-bf2b-6565adfc16a3-10.jpg?height=1530&width=1101&top_left_y=891&top_left_x=796)

(b) Second Scenario

Table 3 The quantitate results on the two scenarios, in which mean denotes the mean agent reward after training
| method | first scenario |  | second scenario |  |
| :--- | :--- | :--- | :--- | :--- |
|  | mean | standard deviation | mean | standard deviation |
| CL-MARL (ours) | 7.1 | 0.4 | 4.9 | 0.4 |
| KS-DDPG | 0.3 | 0.2 | 2.2 | 0.2 |
| MADDPG | 0.6 | 0.3 | -1.3 | 0.5 |
| ADQN | 3.1 | 0.4 | 3.7 | 0.4 |
| FTC | 0.1 | 0.04 | 0.1 | 0.03 |


scenario, the complex interaction among intersections affects the training process, resulting in a long training time to find optimal policies. As shown in Fig. 8, although ADQN and KS-DDPG can get satisfactory results in a simple scenario (the first curriculum), their performances are not well in the two original tasks. Using curriculum learning, CL-MARL can find a feasible in previous curriculums quickly, and this knowledge can be made full use for the next curriculum. That is why our CL-MARL gets the best result. As for the baseline methods, they are hard to find the flat region of the policy gradient surface in large-scale traffic signal control scenarios. These results suggest that curriculum learning is suitable for large-scale traffic signal control systems.

The advantages of our CL-MARL come from two improvements: the transformer modules in the policy models and the curriculum learning framework. To verify the two improvements' impact, we introduce the curriculum learning framework into baseline methods, investigating the importance of the two improvements. We also train each curriculum 200 episodes, and the training results are given in Table 4, from which we can know that the proposed transformer-based policy model is better than other multi-agent reinforcement learning models. However, the results are not in accord with our expectations. In the first scenario, the mean agent rewards for different curriculums continue to grow, but in the second scenario, the results for the last three curriculums have little difference. This is because our curriculums are generated randomly, and the agent in the target curriculum will be trained without knowledge transfer if there are no source policies with the same category. The first scenario is a normal $3 \times 4$ road network, and the last curriculum has two categories of agents. In the second scenario, the last curriculum has four categories of agents. So that the second scenario can make full use of the source policies learned by the previous curriculum, resulting in more stable results, and the results for different curriculums are similar to each other. Another noticeable phenomenon is that the curriculum learning results for ADQN are worse than those for others. This is because ADQN is a value-based reinforcement learning method. When knowledge is transferred to a new curriculum, the Q-value $(Q(s, a))$ and state value $(V(s))$ for target policies need finetune for adapting to new environments. When a value-based method is used, the excessive variance results in a long-time training to adjust itself.

### 6.4 Ablation experiments

In this subsection, we conduct several ablation experiments to verify our model. Four control groups are built to investigate the impacts of the corresponding modules in our CL-MARL. In the first control group (Control Group 1), we use a two-layer fully-connected network to replace the transformer module in policy networks. The second control group (Control Group 2) removes the transformer module in the evaluation networks, using a multi-layer perceptron to combine all agents' actions. The other two control groups are built to verify our curriculum learning mechanism, in which Control Group 3 just uses policy reloading to transfer knowledge, and Control Group 4 just reuses the experience buffer.

The ablation results are given in Fig. 9, and Table 5 is the corresponding quantitate results. From the result of Control Group 1 we know that the transformer module in

Table 4 The results of test for curriculum learning, where Cur. denotes curriculum, and the values in the table present the mean agent rewards
| method | 1st Cur | first scenario |  |  | second scenario |  |  |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- |
|  |  | 2nd Cur | 3rd Cur | last Cur | 2nd Cur | 3rd Cur | last Cur |
| CL-MARL | 3.7 | 4.1 | 5.4 | 6.2 | 5.0 | 5.0 | 4.9 |
| KS-DDPG | 2.8 | 3.3 | 4.6 | 5.7 | 4.1 | 4.2 | 4.5 |
| MADDPG | 0.9 | 1.0 | 1.3 | 1.5 | 1.4 | 1.8 | 2.0 |
| ADQN | 3.1 | 3.3 | 3.7 | 4.0 | 3.5 | 4.1 | 4.2 |


Fig. 9 The experimental results of the ablation experiment
![](https://cdn.mathpix.com/cropped/3bfea885-39ee-4667-bf2b-6565adfc16a3-12.jpg?height=1640&width=1095&top_left_y=189&top_left_x=798)

Table 5 The results of ablation experiment, where $C G$ presents Control Group, Cur. denotes curriculum, and the values in the table present the mean agent rewards
| method | first scenario |  |  |  | second scenario |  |  |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- |
|  | 1st Cur | 2nd Cur | 3rd Cur | last Cur | 2nd Cur | 3rd Cur | last Cur |
| CL-MARL | 3.7 | 4.1 | 5.4 | 6.2 | 5.0 | 5.0 | 4.9 |
| CG 1 | 2.7 | 3.5 | 4.4 | 4.9 | 4.7 | 4.4 | 4.6 |
| CG 2 | 2.8 | 4.0 | 4.2 | 4.9 | 3.8 | 4.4 | 4.5 |
| CG 3 | 2.8 | 2.6 | 1.3 | 0.2 | 2.5 | 1.1 | -0.4 |
| CG 4 | 3.7 | 3.9 | 4.9 | 5.0 | 4.7 | 4.8 | 4.6 |


policy networks can accelerate the training. Without it, the mean agent reward on the first curriculum is just 2.8 at 200 episode. We use an attention mechanism to fusion different road conditions for intersections, and that module provides a more efficient representation results on policy networks. From the results of Control Group 2, the improvement coming from the transformer module in evaluation networks can be presented. Different from the transformer module in policy networks, the attention mechanism in evaluation networks is to learn interaction among intersections. In other words, the attention in policy networks acts on roads in the same intersection, while that in evaluation networks acts on different intersections. Comparing Control Group 1 and 2, we can know that the impact of transformer in evaluation network is more significant than that in policy network. The results of Control Group 2 are worse than those of Control 1. From the results of Control Group 3 and 4, the effects of the two transfer objects we used can be investigated. Policy reloading is the core of our curriculum learning framework. Without policy reloading, the transfer results among curriculums are pretty bad. Only reusing experience buffer cannot provide a feasible transfer. Even the negative transfer occurs. When the parameters of policies are initialized randomly, the previous experience buffer is inutile, and it reduces the proportion of correct experiences in training. Besides, if we just use policy reloading to transfer knowledge among curriculums, the performance also worsens. That phenomenon verifies the usefulness of our curriculum framework.

## 7 Conclusion

In this work, we leverage a curriculum learning framework to train traffic signal control policies in large-scale scenarios. First, we proposed a new multi-agent reinforcement learning model for traffic signal control tasks, developing transformer modules in both policy and evaluation networks through an attention mechanism. Then, we design a curriculum learning method to control large-scale traffic signal systems step by step, using policy reloading and experience reusing to transfer knowledge among curriculums. Our method divides complex traffic signal control tasks into several curriculums with different complexities, and this design can assist agents with learning cooperation with fewer training episodes. The experiments in the CityFlow platform show that our CL-MARL not only accelerated the training process of large-scale traffic signal control tasks but also learned more advanced policies.

An anticipated direction for our work is to optimize curriculum generating. In future work, we will develop a more efficient way to form curriculum sequences for large-scale traffic signal control.

Acknowledgements This work is supported by National Natural Science Foundation of China under Grant 61976178 and 62076202, Open Research Projects of Zhejiang Lab (NO.2022NB0AB07), Shaanxi Province Key Research and Development Program of China under Grant 2022GY-090, CAAI-Huawei MindSpore Open Fund (NO.CAAIXSJLJJ-2021-041A), and the Doctor's Scientific Research and Innovation Foundation of Northwestern Polytechnical University (CX2022016).

Data Availability The datasets generated during and/or analysed during the current study are available from the corresponding author on reasonable request.

## Declarations

Conflict of interest We declare that we have no known competing financial interests or personal relationships that could have appeared to influence the work reported in this paper.

## References

1. Xie Y., Dibangoye J., Buffet O.: Optimally solving two-agent decentralized pomdps under one-sided information sharing. In: International Conference on Machine Learning, pp. 10473-10482 (2020). PMLR
2. Voelker A., Kajić I., Eliasmith C.: Legendre memory units: Continuous-time representation in recurrent neural networks. Advances in neural information processing systems 32 (2019)
3. Yang Y., Luo R., Li M., Zhou M., Zhang W., Wang J.: Mean field multi-agent reinforcement learning. In: International Conference on Machine Learning, pp. 5571-5580 (2018). PMLR
4. Zhu K., Liu M., Chen H., Zhao Z., Pan D.Z.: Exploring logic optimizations with reinforcement learning and graph convolutional network. In: 2020 ACM/IEEE 2nd Workshop on Machine Learning for CAD (MLCAD), pp. 145-150 (2020). IEEE
5. Wei H, Zheng G, Gayah V, Li Z (2021) Recent advances in reinforcement learning for traffic signal control: A survey of models and evaluation. ACM SIGKDD Explorations Newsletter 22(2):12-18
6. Shamsoshoara A., Khaledi M., Afghah F., Razi A., Ashdown J.: Distributed cooperative spectrum sharing in uav networks using multi-agent reinforcement learning. In: 2019 16th IEEE Annual Consumer Communications \& Networking Conference (CCNC), pp. 1-6 (2019). IEEE
7. Zheng G., Xiong Y., Zang X., Feng J., Wei H., Zhang H., Li Y., Xu K., Li Z.: Learning phase competition for traffic signal control. In: Proceedings of the 28th ACM International Conference on Information and Knowledge Management, pp. 1963-1972 (2019)
8. Andriotis C, Papakonstantinou K (2019) Managing engineering systems with large state and action spaces through deep reinforcement learning. Reliability Engineering \& System Safety 191:106483
9. Wang T, Cao J, Hussain A (2021) Adaptive traffic signal control for large-scale scenario with cooperative group-based multi-agent reinforcement learning. Transportation research part C: emerging technologies 125:103046
10. Li J, Shi H, Hwang K-S (2021) An explainable ensemble feedforward method with gaussian convolutional filter. Knowledge-Based Systems 225:107103
11. Kim YG, Lee S, Son J, Bae H, Do Chung B (2020) Multiagent system and reinforcement learning approach for distributed

intelligence in a flexible smart manufacturing system. Journal of Manufacturing Systems 57:440-450
12. Zhang K., Yang Z., Başar T.: Multi-agent reinforcement learning: A selective overview of theories and algorithms. Handbook of Reinforcement Learning and Control, 321-384 (2021)
13. Du C, Huang L (2018) Text classification research with attentionbased recurrent neural networks. International Journal of Computers Communications \& Control 13(1):50-61
14. Wang L., Zhang Y., Hu Y., Wang W., Zhang C., Gao Y., Hao J., Lv T., Fan C.: Individual reward assisted multi-agent reinforcement learning. In: International Conference on Machine Learning, pp. 23417-23432 (2022). PMLR
15. Liu X, Yu J, Feng Z, Gao Y (2020) Multi-agent reinforcement learning for resource allocation in iot networks with edge computing. China Communications 17(9):220-236
16. Shi H, Shi L, Xu M, Hwang K-S (2019) End-to-end navigation strategy with deep reinforcement learning for mobile robots. IEEE Transactions on Industrial Informatics 16(4):2393-2402
17. Mu R., Wei A., Li H., Wang Z.-M.: Distributed adaptive faulttolerant consensus control for multi-agent systems with eventtriggered communication. International Journal of Systems Science, 1-15 (2022)
18. Zuo S, Song Y, Lewis FL, Davoudi A (2017) Output containment control of linear heterogeneous multi-agent systems using internal model principle. IEEE transactions on cybernetics 47(8):2099-2109
19. Qian Y-Y, Liu L, Feng G (2018) Distributed event-triggered adaptive control for consensus of linear multi-agent systems with external disturbances. IEEE transactions on cybernetics 50(5):2197-2208
20. Leibo J.Z., Dueñez-Guzman E.A., Vezhnevets A., Agapiou J.P., Sunehag P., Koster R., Matyas J., Beattie C., Mordatch I., Graepel T.: Scalable evaluation of multi-agent reinforcement learning with melting pot. In: International Conference on Machine Learning, pp. 6187-6199 (2021). PMLR
21. Lin T, Huh J, Stauffer C, Lim SN, Isola P (2021) Learning to ground multi-agent communication with autoencoders. Advances in Neural Information Processing Systems 34:15230-15242
22. Wang G., Shi D., Xue C., Jiang H., Wang Y.: Bic-ddpg: Bidirectionally-coordinated nets for deep multi-agent reinforcement learning. In: International Conference on Collaborative Computing: Networking, Applications and Worksharing, pp. 337-354 (2021). Springer
23. Arel I, Liu C, Urbanik T, Kohls AG (2010) Reinforcement learningbased multi-agent system for network traffic signal control. IET Intelligent Transport Systems 4(2):128-135
24. Lowe R., Wu Y., Tamar A., Harb J., Abbeel P., Mordatch I.: Multiagent actor-critic for mixed cooperative-competitive environments. In: Proceedings of the 31st International Conference on Neural Information Processing Systems, pp. 6382-6393 (2017)
25. Mao W., Zhang K., Miehling E., Başar T.: Information state embedding in partially observable cooperative multi-agent reinforcement learning. In: 2020 59th IEEE Conference on Decision and Control (CDC), pp. 6124-6131 (2020). IEEE
26. Geyer F., Carle G.: Learning and generating distributed routing protocols using graph-based deep learning. In: Proceedings of the 2018 Workshop on Big Data Analytics and Machine Learning for Data Communication Networks, pp. 40-45 (2018)
27. Das A., Gervet T., Romoff J., Batra D., Parikh D., Rabbat M., Pineau J.: Tarmac: Targeted multi-agent communication. In: International Conference on Machine Learning, pp. 1538-1546 (2019). PMLR
28. Wei H., Xu N., Zhang H., Zheng G., Zang X., Chen C., Zhang W., Zhu Y., Xu K., Li Z.: Colight: Learning network-level cooperation for traffic signal control. In: Proceedings of the 28th ACM International Conference on Information and Knowledge Management, pp. 1913-1922 (2019)
29. Liu Y.-C., Tian J., Glaser N., Kira Z.: When2com: Multi-agent perception via communication graph grouping. In: Proceedings of the IEEE/CVF Conference on Computer Vision and Pattern Recognition, pp. 4106-4115 (2020)
30. Iqbal S., Sha F.: Actor-attention-critic for multi-agent reinforcement learning. In: International Conference on Machine Learning, pp. 2961-2970 (2019). PMLR
31. Casas N.: Deep deterministic policy gradient for urban traffic light control. arXiv preprint http://arxiv.org/abs/1703. 09035arXiv:1703.09035 (2017)
32. Chen C., Wei H., Xu N., Zheng G., Yang M., Xiong Y., Xu K., Li Z.: Toward a thousand lights: Decentralized deep reinforcement learning for large-scale traffic signal control. In: Proceedings of the AAAI Conference on Artificial Intelligence, vol. 34, pp. 3414-3421 (2020)
33. Chu T, Wang J, Codecà L, Li Z (2019) Multi-agent deep reinforcement learning for large-scale traffic signal control. IEEE Transactions on Intelligent Transportation Systems 21(3):1086-1095
34. Mannion P., Duggan J., Howley E.: An experimental review of reinforcement learning algorithms for adaptive traffic signal control. Autonomic road transport support systems, 47-66 (2016)
35. Mousavi SS, Schukat M, Howley E (2017) Traffic light control using deep policy-gradient and value-function-based reinforcement learning. IET Intelligent Transport Systems 11(7):417-423
36. Nishi T., Otaki K., Hayakawa K., Yoshimura T.: Traffic signal control based on reinforcement learning with graph convolutional neural nets. In: 2018 21st International Conference on Intelligent Transportation Systems (ITSC), pp. 877-883 (2018). IEEE
37. Prashanth L., Bhatnagar S.: Reinforcement learning with average cost for adaptive control of traffic lights at intersections. In: 2011 14th International IEEE Conference on Intelligent Transportation Systems (ITSC), pp. 1640-1645 (2011). IEEE
38. Rizzo S.G., Vantini G., Chawla S.: Time critic policy gradient methods for traffic signal control in complex and congested scenarios. In: Proceedings of the 25th ACM SIGKDD International Conference on Knowledge Discovery \& Data Mining, pp. 1654-1664 (2019)
39. Wang Y, Xu T, Niu X, Tan C, Chen E, Xiong H (2022) Stmarl: A spatio-temporal multi-agent reinforcement learning approach for cooperative traffic light control. IEEE Transactions on Mobile Computing 21(06):2228-2242
40. Wei H., Zheng G., Yao H., Li Z.: Intellilight: A reinforcement learning approach for intelligent traffic light control. In: Proceedings of the 24th ACM SIGKDD International Conference on Knowledge Discovery \& Data Mining, pp. 2496-2505 (2018)
41. Wei H., Chen C., Zheng G., Wu K., Gayah V., Xu K., Li Z.: Presslight: Learning max pressure control to coordinate traffic signals in arterial network. In: Proceedings of the 25th ACM SIGKDD International Conference on Knowledge Discovery \& Data Mining, pp. 1290-1298 (2019)
42. Wang X, Ke L, Qiao Z, Chai X (2020) Large-scale traffic signal control using a novel multiagent reinforcement learning. IEEE transactions on cybernetics 51(1):174-187

43. Zhang H., Feng S., Liu C., Ding Y., Zhu Y., Zhou Z., Zhang W., Yu Y., Jin H., Li Z.: Cityflow: A multi-agent reinforcement learning environment for large scale city traffic scenario. In: The World Wide Web Conference, pp. 3620-3624 (2019)
44. Du W, Ding S (2021) A survey on multi-agent deep reinforcement learning: from the perspective of challenges and applications. Artificial Intelligence Review 54(5):3215-3238
45. Shin J, Badgwell TA, Liu K-H, Lee JH (2019) Reinforcement learning-overview of recent progress and implications for process control. Computers \& Chemical Engineering 127:282-294

Springer Nature or its licensor (e.g. a society or other partner) holds exclusive rights to this article under a publishing agreement with the author(s) or other rightsholder(s); author self-archiving of the accepted manuscript version of this article is solely governed by the terms of such publishing agreement and applicable law.


[^0]:    Jingchen Li and Haobin Shi equally contributed to this work.
    Haobin Shi
    shihaobin@nwpu.edu.cn
    Xuesi Li
    lixuesi@mail.nwpu.edu.cn
    Jingchen Li
    staubs1212@mail.nwpu.edu.cn
    ${ }^{1}$ School of Computer Science, Northwestern Polytechnical University, Youyi Western Street, Xi'an 710079, China

