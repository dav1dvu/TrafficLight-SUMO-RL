# Generative Adversarial Reward Learning for Generalized Behavior Tendency Inference 

Xiaocong Chen, Lina Yao, Member, IEEE, Xianzhi Wang, Member, IEEE, Aixin Sun, Member, IEEE, Wenjie Zhang, Member, IEEE, Quan Z. Sheng, Member, IEEE


#### Abstract

Recent advances in reinforcement learning have inspired increasing interest in learning user modeling adaptively through dynamic interactions, e.g., in reinforcement learning based recommender systems. Reward function is crucial for most of reinforcement learning applications as it can provide the guideline about the optimization. However, current reinforcement-learning-based methods rely on manually-defined reward functions, which cannot adapt to dynamic and noisy environments. Besides, they generally use task-specific reward functions that sacrifice generalization ability. We propose a generative inverse reinforcement learning for user behavioral preference modelling, to address the above issues. Instead of using predefined reward functions, our model can automatically learn the rewards from user's actions based on discriminative actor-critic network and Wasserstein GAN. Our model provides a general way of characterizing and explaining underlying behavioral tendencies, and our experiments show our method outperforms state-of-the-art methods in a variety of scenarios, namely traffic signal control, online recommender systems, and scanpath prediction.


Index Terms-Inverse Reinforcement Learning, Behavioral Tendency Modeling, Adversarial Training, Generative Model

## 1 Introduction

BEHAVIOR modeling provides a footprint about user's behaviors and preferences. It is a cornerstone of diverse downstream applications that support personalized services and predictive decision-making, such as humanrobot interactions, recommender systems, and intelligent transportation systems. Recommender systems generally use users' past activities to predict their future interest [1], [2], [3]; past studies integrate demographic information with user's long-term interest on personalized tasks [4], [5], [6], [7]. In human-robot interaction, a robot learns from user behaviors to predict user's activities and provide necessary support [8]. Multimodal probabilistic models [9] and teacher-student network [10] are often used to predict user's intention for traffic prediction or object segmentation. Travel behavior analysis ; it is a typical task in smart-city applications [11], [12].

Traditional methods learn static behavioral tendencies via modeling user's historical activities with items as a feature space [13] or a user-item matrix [14]. In contrast, reinforcement learning shows advantages in learning user's preference or behavioral tendency through dynamic interactions between agent and environment. It has attracted lots of research interests in recommendation systems [6], intention prediction [15], traffic control [16], and human-robot interaction domains [17]. Reinforcement learning covers several categories of methods, such as value-based methods, policy-

- X. Chen, L. Yao and W. Zhang are with the School of Computer Science and Engineering, University of New South Wales, Sydney, NSW, 2052, Australia.
E-mail: \{xiaocong.chen, lina.yao, wenjie.zhang\}@unsw.edu.au
- X. Wang is with School of Computer Science, University of Technology Sydney, Sydney, NSW, 2007, Australia.
- A. Sun is with Nanyang Technological University, Singapore.
- Q. Sheng is with Department of Computing, Macquarie University, Sydney, NSW, 2109, Australia.

In general, user's activities are noisy, occasionally contaminated by imperfect user behaviors and thus may not always reveal user's interest or intention. For example, in online shopping, a user may follow a clear logic to buy items and randomly add additional items because of promotion or discounts. This makes it difficult to define an accurate reward function because the noises also affect the fulfillment of task goals in reinforcement learning. Another challenge lies in the common practice of adding task-specific terms to the reward function to cope with different tasks. Current studies usually require manually adjusting the reward function to model user's profiles [2], [18], [19]. Manual adjustment tends to produce imperfect results because it is unrealistic to consider all reward function possibilities, not to mention designing reward functions for new tasks.

A better way to determine the reward function is to learn it automatically through dynamic agent-environment interactions. Inverse reinforcement learning recently emerges as an appealing solution, which learns reward function learning from demonstrations in a few scenarios [20]. However, inverse reinforcement learning faces two challenges for user behavior modeling. First, it requires a repeated, computational expensive reinforcement learning process to apply a learned reward function [21]; second, given an expert policy, there could be countless reward functions for choice, making the selection of reward function difficult and the optimization computationally expensive. The only recommendation model |22| that adopts improved inverse reinforcement learning simply skips the repeated reinforcement learning process; thus, it is hard to converge as it
lacks sampling efficiency and training stability; furthermore, the model only works for recommender systems and lacks generalization ability.

With such existing challenges, manually designed reward function has less feasibility and generalizability. Moreover, [22] employs inverse reinforcement learning to learn the reward from demonstration which still suffers the undefined problem due to the nature of the logarithm. To relieve this, we manipulate the function by adding an extra learnable term to avoid such a problem. In addition, existing works do not consider the absorbing state problem such that agents will stop learning once the absorbing states are reached. The major reason why is that agent will receive zero rewards in absorbing states and may lead to a suboptimal policy.

In this paper, we aim to construct user models directly from an array of various demonstrations efficiently and adaptively, based on a generalized inverse reinforcement learning method. Learning from demonstrations not only avoids the need for inferring a reward function but also reduces computational complexity. To this end, we propose a new model that employs a generative adversarial strategy to generate candidate reward functions and to approximate the true reward. We use the new model as a general way of characterizing and explaining tendencies in user behaviors. In summary, we make the following contributions:

- We propose a new inverse reinforcement-learningbased method to capture user's behavioral tendencies. To the best of our knowledge, this is the first work to formulate user's behavioral tendency using inverse reinforcement learning.
- We design a novel stabilized sample-efficient discriminative actor-critic network with Wasserstein GAN to implement the proposed framework. Our framework is off-policy and can reduce interactions between system and environment to improve efficiency. Besides, we integrate a learnable term into our reward function to increase the capability of our method.
- Our extensive experiments demonstrate the generalization ability and feasibility of our approach in three different scenarios. We use visualization to show the explainability of our method.

## 2 Problem Formulation and Preliminary

Behavioral tendency refers to user's preferences at a certain timestamp and is usually hard to be evaluated directly. The common way to evaluate behavioral tendencies is to examine how well the actions taken out of the learned behavioral tendencies match the real actions taken by the user. It is similar to reinforcement learning's decision-making process, where the agent figures out an optimal policy $\pi$ such that each action of it could achieve a good reward.

In this work, we define behavioral tendencies modeling as an optimal policy finding problem. Given a set of users $\mathcal{U}=\left\{u_{0}, u_{1}, \cdots, u_{n}\right\}$, a set of items $\mathcal{O}=\left\{o_{0}, o_{1}, \cdots, o_{m}\right\}$ and user's demographic information $\mathcal{D}=\left\{d_{0}, d_{1}, \cdots, d_{n}\right\}$. We first define the Markov Decision Process (MDP) as a tuple ( $\mathcal{S}, \mathcal{A}, \mathcal{P}, \mathcal{R}, \gamma$ ), where $\mathcal{S}$ is the state space (i.e., the combination of the subset of $\mathcal{O}$, subset of $\mathcal{U}$ and its corresponding $\mathcal{D}$ ). $\mathcal{A}$ is the action space, which includes all possible agent's decisions, $\mathcal{R}$ is a set of rewards received for each action $a \in \mathcal{A}, \mathcal{P}$ is a set of state transition probability, and $\gamma$ is the discount factor used to balance the future reward and the current reward. The policy can be defined as $\pi: \mathcal{S} \rightarrow \mathcal{A}$-given a state $s \in \mathcal{S}, \pi$ will return an action $a \in \mathcal{A}$ so as to maximize the reward. However, it is unrealistic to find a universal reward function for user behavioral tendency, which is highly task-dependent. Hence, we employ Inverse reinforcement learning (IRL) to learn a policy $\pi$ from the demonstration from expert policy $\pi_{E}$, which always results in user's true behavior. We formulate the IRL process using a uniform cost function $c(s, a)$ [20]:

$$
\underset{\pi}{\operatorname{minimize}} \max _{c \in \mathcal{C}} \mathbb{E}_{\pi}[c(s, a)]-\mathbb{E}_{\pi_{E}}[c(s, a)]
$$

The cost function class $\mathcal{C}$ is restricted to convex sets defined by the linear combination of a few basis functions $\left\{f_{1}, f_{2}, \cdots, f_{k}\right\}$. Hence, given a state-action pair $(s, a)$, the corresponding feature vector can be represented as $f(s, a)=$ $\left[f_{1}(s, a), f_{2}(s, a), \cdots, f_{k}(s, a)\right] . \mathbb{E}_{\pi}[c(s, a)]$ is defined as (on $\gamma$-discounted infinite horizon):

$$
\mathbb{E}_{\pi}[c(s, a)]=\mathbb{E}\left[\sum_{t=0}^{\infty} \gamma^{t} c\left(s_{t}, a_{t}\right)\right]
$$

According to Eq.(1), the cost function class $\mathcal{C}$ is convex sets, which have two different formats: linear format [23] and convex format [24], respectively:

$$
\begin{aligned}
\mathcal{C}_{l} & =\left\{\sum_{i} w_{i} f_{i}:\|w\|_{2} \leq 1\right\} \\
\mathcal{C}_{c} & =\left\{\sum_{i} w_{i} f_{i}: \sum_{i} w_{i}=1, \forall i \text { s.t. } w_{i} \geq 0\right\}
\end{aligned}
$$

The corresponding objective functions are as follows:

$$
\begin{aligned}
& \left\|\mathbb{E}_{\pi}[f(s, a)]-\mathbb{E}_{\pi_{E}}[f(s, a)]\right\|_{2} \\
& \mathbb{E}_{\pi}\left[f_{j}(s, a)\right]-\mathbb{E}_{\pi_{E}}\left[f_{j}(s, a)\right]
\end{aligned}
$$

Eq.(5) is known as feature expectation matching [23], which aims to minimize the $l_{2}$ distance between the stateaction pairs that are generated by learned policy $\pi$ and expert policy $\pi_{E}$. Eq.(6) aims to minimize the function $f_{j}$ such that the worst-case should achieve a higher value [25]. Since Eq. 1 suffers the feature ambiguity problem, we introduce $\gamma$-discounted causal entropy [26] (shown below) to relieve the problem:

$$
H(\pi) \triangleq \mathbb{E}_{\pi}[-\log \pi(a \mid s)]=\mathbb{E}_{s_{t}, a_{t} \sim \pi}\left[-\sum_{t=0}^{\infty} \gamma^{t} \log \pi\left(a_{t} \mid s_{t}\right)\right]
$$

As such, Eq.(1) can be written by using the $\gamma$-discounted causal entropy as:

$$
\underset{\pi}{\operatorname{minimize}}-H(\pi)-\mathbb{E}_{\pi_{E}}[c(s, a)]+\max _{c \in \mathcal{C}} \mathbb{E}_{\pi}[c(s, a)]
$$

Suppose $\Pi$ is the policy set. We define the loss function $c(s, a)$ to ensure the expert policy receives the lowest cost while all the other learned policies get higher costs.

![](https://cdn.mathpix.com/cropped/ad860ccd-bac4-4325-b9d4-e9c5dbbaf02c-03.jpg?height=1042&width=1753&top_left_y=161&top_left_x=193)
Fig. 1: Overall structure of the proposed framework. The left-hand side provides three example environments from top to bottom: urban mobility management, recommender system and scanpath prediction. The proposed model will interact with the environment to achieve the corresponding state representations for current task. The expert actions will be achieved simultaneously and feed into our model to participate the training procedure of the discriminator.

Referring to Eq.(8), the maximum causal entropy inverse reinforcement learning [27] works as follows:

$$
\underset{c \in \mathcal{C}}{\operatorname{maximize}}\left(\min _{\pi \in \Pi}-H(\pi)+\mathbb{E}_{\pi}[c(s, a)]\right)-\mathbb{E}_{\pi_{E}}[c(s, a)]
$$

Then, the policy set $\Pi$ can be obtained via policy generation. Policy generation is the problem of matching two occupancy measures and can be solved by training a Generative Adversarial Network (GAN) [28]. The occupancy measure $\rho$ for policy $\pi$ can be defined as:

$$
\rho_{\pi}(s, a)=\pi(s \mid a) \sum_{t=0}^{\infty} \gamma^{t} P\left(s_{t}=s \mid \pi\right)
$$

We adopts GAIL [21] and make an analogy from the occupancy matching to distribution matching to bridge inverse reinforcement learning and GAN. A GA regularizer is designed to restrict the entropy function:

$$
\psi_{G A}(c(s, a))=\left\{\begin{array}{l}
\mathbb{E}_{\pi_{E}}[-c(s, a)-\log (1-\exp (c(s, a)))] \\
\infty
\end{array}\right.
$$

The GA regularizer enables us to measure the difference between the $\pi$ and $\pi_{E}$ directly without the reward function:

$$
\begin{array}{r}
\psi_{G A}\left(\rho_{\pi}-\rho_{\pi_{E}}\right)=\max _{D \in(0,1)^{\mathcal{S} \times \mathcal{A}}} \mathbb{E}_{\pi}[\log D(s, a)] \\
+\mathbb{E}_{\pi_{E}}[\log (1-D(s, a))]
\end{array}
$$

The loss function from the discriminator $D$ is defined as $c(s, a)$ in Eq.(9); it uses negative log loss (commonly used for binary classification) to distinguish the policies $\pi$ and $\pi_{E}$ via state-action pairs. The optimal of Eq.(12) is equivalence to the Jensen-Shannon divergence [29]:

$$
\begin{aligned}
D_{J S}\left(\rho_{\pi}, \rho_{\pi_{E}}\right)= & D_{K L}\left(\rho_{\pi} \|\left(\rho_{\pi}+\rho_{\pi_{E}}\right) / 2\right)+ \\
& D_{K L}\left(\rho_{\pi_{E}} \|\left(\rho_{\pi}+\rho_{\pi_{E}}\right) / 2\right)
\end{aligned}
$$

Finally, we rewrite inverse reinforcement learning by substituting the GA regularizer into Eq.(8):

$$
\underset{\pi}{\operatorname{minimize}}-\lambda H(\pi)+\underbrace{\psi_{G A}\left(\rho_{\pi}-\rho_{\pi_{E}}\right)}_{D_{J S}\left(\rho_{\pi}, \rho_{\pi_{E}}\right)}
$$

where $\lambda$ is a factor with $\lambda \geq 0$. Eq.(14) has the same goal as the GAN, i.e., finding the squared metric between distributions. Eq.(14) can be further extended into the following, which serves as the objective function for GAIL:

$$
\begin{aligned}
& \underset{\pi}{\operatorname{minimize}}-\lambda H(\pi)+\psi_{G A}\left(\rho_{\pi}-\rho_{\pi_{E}}\right) \equiv \min _{\pi} \max _{D} \mathcal{L}_{\mathcal{D}} \\
& \mathcal{L}_{\mathcal{D}}=\mathbb{E}_{\pi}[\log D(s, a)]+\mathbb{E}_{\pi_{E}}[\log (1-D(s, a))]-\lambda H(\pi)
\end{aligned}
$$

We summarized all the notations used in this paper in Table 1

## 3 Methodology

The overall structure of our proposed method (shown in Fig. 1) consists of three components: policy and reward

TABLE 1: Main notations
| Symbols | Meaning |
| :--- | :--- |
| $\mathcal{U}$ | Set of users |
| O | Set of items |
| $\mathcal{R}$ | Set of rewards received |
| $\mathcal{D}$ | Set of demographic information |
| $\|\cdot\|$ | Number of unique elements in • |
| $\gamma$ | Discount Factor |
| $H(\pi)$ | $\gamma$-discounted casual entropy |
| $\mathbb{E}$ | Expectation |
| $\rho$ | Occupancy Measure |
| $S_{t}$ | State space at timestamp $t$ |
| $a_{t}$ | Action space at timestamp $t$ |
| $\pi$ | Policy |
| $\pi_{E}$ | Expert Policy |
| $D$ | Discriminator |
| $D_{K L}$ | Kullback-Leibler divergence |
| $D_{J S}$ | Jensen-Shannon divergence |
| -\|\| | Divergence |


learning, stabilized sample efficient discriminative actorcritic network, and its optimization. Policy and reward learning aims to solve the reward bias and the absorbing state problem by introducing a learnable reward function and environment feedback. The stabilized actor-critic network aims to improve the training stability and sample efficiency for the ex sting methods. Optimization refers to the method to optimize the policy and the algorithms to train the overall approach.

### 3.1 Policy and Reward Learning

We consider behavioral tendencies inference as an agent policy learning problem and an agent policy as the abstraction of user's behavioral tendencies. Policy learning aims to make the learned policy $\pi$ and expert policy $\pi_{E}$. We define the occupancy measure $\rho$ in Eq.(10) and solve policy learning as a occupancy measure based distribution matching problem [23]. To this end, we define a reward function below to determine the performance in existing methods:

$$
r(s, a)=\log (D(s, a))-\log (1-D(s, a))
$$

[30] design a dynamic robust disentangled reward function for the approximation by introducing the future state $s^{\prime}$.

$$
r^{\prime}(s, a)=\log \left(D\left(s, a, s^{\prime}\right)\right)-\log \left(1-D\left(s, a, s^{\prime}\right)\right)
$$

The reward function defined in Eq.(16) is not robust for dynamic environments. Although Eq.(17) improves it by assigning positive and negative rewards for each time step to empower the agent to fit into different scenarios, both Eq.(16) and Eq.(17) have the absorbing state problem, i.e., the agent will receive no reward at the end of each episode, leading to sub-optimal policies [31]. Specifically, instead of exploring more policies, the reward function $r(s, a)$ will assign a negative reward bias for the discriminator to distinguish samples from the generated policies and expert policies at the beginning of the learning process. Since the agent aims to avoid the negative penalty, the zero reward may lead to early stops.

Moreover, the above two reward functions are more suitable for survival or exploration tasks rather than the goal of this study. For survival tasks, the reward used on GAIL is $\log D(s, a)$, which is always negative because $D(s, a)$ $(\in[0,1])$ encourages agent to end current episode to stop more negative rewards. For exploration tasks, the reward function is $-\log (1-D(s, a))$, it is always positive and may result in the agent to loop in the environment to collect more rewards.

We add a bias term to the reward function $r(s, a)$, as defined by either Eq.(16) or Eq.(17) to overcome the reward bias. In addition, we introduce a new reward given by environment $r_{e}$ for reward shaping. Finally, we have the following:

$$
r_{n}(s, a)=\lambda_{i}\left(r(s, a)+\sum_{t=T+1}^{\infty} \gamma^{t-T} r\left(s_{a}, \cdot\right)\right)+r_{e}
$$

where $r\left(s_{a}, \cdot\right)$ is a learnable reward function, which is trainable during the training process. We also add a dimension to indicate whether the current state is an absorbing state or not (denoted by 1 or 0, respectively). Besides, we simply sample the reward from the replay buffer, considering the bias term is unstable in practice.

### 3.2 Stabilized Sample Efficient Discriminative ActorCritic Network

The stabilized sample efficient discriminative actor-critic network aims to enable the agent to learn the policy efficiently. We take a variant of the actor-critic network, advantage actor-critic network [32], as the backbone of our approach. In this network, the actor uses policy gradient and the critic's feedback to update the policy, and the critic uses Q-learning to evaluate the policy and provides feedback [33].

Given the state space at timestamp $t$, the environment determines a state $s_{t}$, which contains user's recent interest and demographic information embedded, via the actornetwork [34], [35]. The actor-network feeds the state $s_{t}$ to a network that has four fully-connected layers with ReLU as the activation function. The final layer of the network outputs a policy function $\pi$, which is parameterized by $\theta$. Then, the critic network takes two inputs: the trajectory $\left(s_{t}, a_{t}\right)$, and the current policy $\pi_{\theta_{t}}$ from the actor-network. We concatenate the state-action pair $\left(s_{t}, a_{t}\right)$ and feed it into a network with four fully-connected layers (with ReLU as the activation function) and a softmax layer. The output of the critic-network is a value $V\left(s_{t}, a_{t}\right) \in \mathbb{R}$ to be used for optimization (to be introduced later).

The discriminator $D$ is the key component of our approach. To build an end-to-end model that better approximates the expert policy $\pi_{E}$, we parameterize the policy with $\pi_{\theta}$ and clip the discriminator's output so that $D: \mathcal{S} \times \mathcal{A} \rightarrow$ $(0,1)$ with weight $w$. The loss function of $D$ is denoted by $\mathcal{L}_{D}$. Besides, we use Adam [36] to optimize weight $w$ (the optimization for $\theta$ will be introduced later). We consider the discriminator $D$ as a local cost function provider to guide the policy update. During the minimization of the loss function $\mathcal{L}_{D}$, i.e., finding a point $(\pi, D)$ for it, the policy will move toward expect-like regions (divided by $D$ ) in the latent space.

Like many other networks, Actor-critic network also suffers the sample inefficiency problem [37], i.e., the agent
has to conduct sampling from the expert policy distribution, given the significant number of agent-environment interactions needed to learn the expert policy during the training process. In this regard, we use an off-policy reinforcement learning algorithm (instead of on-policy reinforcement learning algorithms) to reduce interactions with the environment. In particular, we introduce a replay buffer $\mathcal{R}$ to store previous state-action pairs; when training discriminator we sample the transition from the replay buffer $\mathcal{R}$ in off-policy learning (instead of sampling trajectories from a policy directly). We thereby define the loss function as follows:

$$
\mathcal{L}_{D}=\mathbb{E}_{\mathcal{R}}[\log D(s, a)]+\mathbb{E}_{\pi_{E}}[\log (1-D(s, a))]-\lambda H(\pi)
$$

Eq.(19) matches the occupancy measures between the expert and the distribution induced by $\mathcal{R}$. Instead of comparing the latest trained policy $\pi$ and expert policy $\pi_{E}$, it comprises a mixture of all policy distributions that appeared during training. Considering off-policy learning has different expectation from on-policy learning, we use importance sampling on the replay buffer to balance it.

$$
\begin{aligned}
& \mathcal{L}_{D}=\mathbb{E}_{\mathcal{R}}\left[\frac{\rho_{\pi_{\theta}}(s, a)}{\rho_{\mathcal{R}}(s, a)} \log D(s, a)\right] \\
& +\mathbb{E}_{\pi_{E}}[\log (1-D(s, a))]-\lambda H(\pi)
\end{aligned}
$$

Considering GAN has the training instability problem [38], we employ the Wasserstein GAN [39] to improve the discriminator's performance. While a normal GAN minimizes JS-Divergence cannot measure the distance between two distributions, Wasserstein GANs uses the EM-distance and Kantorovich-Rubinstein duality to resolve the problem [40].

$$
\begin{aligned}
& \mathbb{E}_{\pi}[\log D(s, a)]-\mathbb{E}_{\pi_{E}}[\log (D(s, a))] \\
& +\mathbb{E}_{\pi_{E}}\left[(\|\nabla D(s, a)\|-1)^{2}\right]
\end{aligned}
$$

We further use gradient penalty to improve the training for Wasserstein GANs [39], given the gradient penalty can improve training stability for JS-Divergence-based GANs [41]. We thereby obtain the final loss function as follows:

$$
\begin{array}{r}
\mathcal{L}_{D}=\mathbb{E}_{\mathcal{R}}\left[\frac{\rho_{\pi_{\theta}}(s, a)}{\rho_{\mathcal{R}}(s, a)} \log D(s, a)\right]+\mathbb{E}_{\pi_{E}}[\log (1-D(s, a))] \\
-\lambda H(\pi)+\mathbb{E}_{\pi_{E}}\left[(\|\nabla D(s, a)\|-1)^{2}\right]
\end{array}
$$

### 3.3 Optimization

We conduct a joint training process on the policy network (i.e., the actor-critic network) and the discriminator. We parameterize the policy network with policy parameter $\theta$ and update it using trust region policy optimization (TRPO) [42] based on the discriminator. TRPO introduces a trust region by restricting the agent's step size to ensure a new policy is better than the old one. We formulate the TRPO problem as follows:

$$
\begin{array}{r}
\max _{\theta} \frac{1}{T} \sum_{t=0}^{T}\left[\frac{\pi_{\theta}\left(a_{t} \mid s_{t}\right)}{\pi_{\theta_{\text {old }}}\left(a_{t} \mid s_{t}\right)} A_{t}\right] \\
\text { subject to } D_{K L}^{\theta_{\text {old }}}\left(\pi_{\theta_{\text {old }}}, \pi_{\theta}\right) \leq \eta
\end{array}
$$

where $A_{n}$ is the advantage function calculated by Generalized Advantage Estimation (GAE) [43]. GAE is described as follows:

$$
\begin{aligned}
& A_{t}=\sum_{l=0}^{\infty}\left(\gamma \lambda_{g}\right)^{l} \delta_{t+l}^{V} \\
& \text { where } \delta_{t+l}^{V}=-V\left(s_{t}\right)+\sum_{l=0}^{\infty} \gamma^{l} r_{t+l}
\end{aligned}
$$

where $r_{t+l}$ is the test reward for $l$-step's at timestamp $t$, as defined on Eq.(18). Considering the high computation load of updating TRPO via optimizing Eq.(23), we update the policy using a simpler optimization method called Proximal Policy Optimization (PPO) [44], which has an objective function below:

$$
\begin{aligned}
& \underset{\tau \sim \pi_{\text {old }}}{\mathbb{E}}\left[\sum _ { t = 0 } ^ { T } \operatorname { m i n } \left(\frac{\pi_{\theta}\left(a_{t} \mid s_{t}\right)}{\pi_{\theta_{\text {old }}}\left(a_{t} \mid s_{t}\right)} A_{t}\right.\right. \\
& \left.\left.\operatorname{clip}\left(\frac{\pi_{\theta}\left(a_{t} \mid s_{t}\right)}{\pi_{\theta_{\text {old }}}\left(a_{t} \mid s_{t}\right)}, 1-\epsilon, 1+\epsilon\right) A_{t}\right)\right]
\end{aligned}
$$

where $\epsilon$ is the clipping parameter representing the maximum percentage of change that can be made by each update.

The overall training procedure is illustrated in Algorithm 1, which involves the training of both the discriminator and the actor-critic network. For the discriminator, we use Adma as the optimizer to find the gradient for Eq.(22) for weight $w$ at $\operatorname{step} i$ :

$$
\begin{aligned}
\mathbb{E}_{\pi}\left[\nabla_{w} \log \left(D_{w}(s, a)\right)\right]+ & \mathbb{E}_{\pi_{E}}\left[\nabla_{w} \log \left(1-D_{w}(s, a)\right)\right] \\
& +\mathbb{E}_{\pi_{E}}\left[\left(\left\|\nabla_{w} D(s, a)\right\|-1\right)^{2}\right.
\end{aligned}
$$

## 4 Experiments

We evaluate the proposed framework and demonstrate its generalization capability by conducting experiments in three different environments: Traffic Control, Recommendation System, and Scanpath Prediction. Our model is implemented in Pytorch [45] and all experiments are conducted on a server with 6 NVIDIA TITAN X Pascal GPUs, 2 NVIDIA TITAN RTX with 768 GB memory.

### 4.1 Urban Mobility Management

In the traffic control scenario, the agent is required to control cars to conduct a certain task. The objective is to minimize the total waiting time in the trip.

### 4.1.1 Simulation of Urban Mobility

Traffic signal control is critical to effective mobility management in modern cities. To apply our model to this context, we use the Simulation of Urban MObility (SUMO) [46] library, a microscopic, space-continuous, and time-discrete traffic flow simulation tool, to test the method's performance. The agent controls traffic signals, and a car may take three actions facing traffic lights: go straight, turn left, or turn right, depending on user's preference. We design a simple two-way road network

![](https://cdn.mathpix.com/cropped/ad860ccd-bac4-4325-b9d4-e9c5dbbaf02c-06.jpg?height=490&width=1818&top_left_y=189&top_left_x=155)
Fig. 2: Overall results comparison. From left to right are represented to (a) Traffic Control, (b) Recommendation System and (c) Scanpath Prediction.

that contains eight traffic lights for testing. We employ an open-sourced library sumo-rl ${ }^{1}$ to enable our agent can interact with the simulation environment (including receiving the reward) directly. The number of cars available in the environment is unlimited; the environment keeps generating cars until this simulation step ends or the road reaches its full capacity.

### 4.1.2 Expert Policy Acquisition

Since there is no official expert policy available for our customized road network, we use the same strategy as introduced by [47] to collect a set of imperfect expert policies from a pre-trained policy network. This policy network is built upon actor-critic network, which is trained by using Deep Deterministic Policy Gradients (DDPG) [48]. Expert policies are stored via state-action pairs, which concatenate observed states and expert actions.

### 4.1.3 Baseline Methods

We evaluate our model against several traditional reinforcement learning methods in this scenario.

- Q-Learning: An off-policy reinforcement learning method that finds the best action given the current state.
- Deep Q-learning: A deep Q-learning method that employs the neural network to extract features.
- SARSA [49]: State-action-reward-state-action (SARSA) is an improved Q-learning method commonly used for traffic signal control.
- Advantage Actor-Critic Network (A2C) [32]: An asynchronous method built on an actor-critic network for deep reinforcement learning.

Experiments are conducted in exactly the same environment to ensure a fair comparison. All the baseline methods are implemented by using PyTorch and are publicly available
${ }^{2}$ The reward provided by environment for each simulation step can defined as:

$$
r=\sum_{n=0}^{N_{t s}} s * N_{c p}
$$

where $N_{t s}$ is the number of traffic signals available in the environment, $s$ is the average car speed in this simulation step, and $N_{c p}$ is number of cars passed this traffic signals at the end of this simulation step. The evaluate metric is the total waiting time defined below:

$$
t=\sum_{i=0}^{1000} \sum_{c=0}^{N_{c}} t_{c}^{i}
$$

where $t_{c}^{i}$ is the time that the car $c$ waits at traffic light $i$, and 1,000 is the duration for one simulation step. If car $c$ does not meet traffic light $i$, we set $t_{c}^{i}=0$.

### 4.1.4 Hyper-parameters Setting and Results

DDPG parameters for the pre-trained model include $\gamma=$ $0.95, \tau=0.001$, the size of the hidden layer 128, the size of the reply buffer 1, 000, and the number of episode 20, 000. Parameters for Ornstein-Uhlenbeck Noise include the scale $0.1, \mu=0, \theta=0.15, \sigma=0.2$. For our method, we set the number of time steps to 20, 000, the hidden size of the advantage actor-critic network to 256, the hidden size for discriminator to 128, the learning rate to 0.003, factor $\lambda$ to $10^{-3}$, mini batch size to 5, and the epoch of PPO to 4. For the generalized advantage estimation, we set the discount factor $\gamma$ to $0.995, \lambda_{g}=0.97$, and $\epsilon=0.2$. We also set $\lambda_{i}=1$ for reward shaping and $\lambda=1$ for $H(\pi)$. The results in Fig. 2(a) show our method generally outperforms than all baseline methods.

### 4.2 Recommendation System

In the recommendation scenario, the agent aims to interact with a dynamic environment to mine user's interests and make recommendations to users.

[^0]```
Algorithm 1: Training algorithm for our model
    input: Expert replay buffer \(\mathcal{R}_{E}\), Initialize Policy
            Replay Buffer \(\mathcal{R}\),Initialize policy parameter
            \(\theta_{0}\), clipping parameter \(\epsilon\)
    Function \(\operatorname{Absorbing}(\tau)\) is
        if \(s_{T}\) is a absorbing state then
            \(\left\{s_{T}, a_{T}, \cdot, s_{T}^{\prime}\right\} \leftarrow\left\{s_{T}, a_{T}, \cdot, s_{a}\right\} ;\)
            \(\tau \leftarrow \tau \cup\left\{s_{a}, \cdot, \cdot, s_{a}\right\} ;\)
        end
        return \(\tau\);
    end
    for \(\tau=\left\{s_{t}, a_{t}, \cdot, s_{t}^{\prime}\right\}_{t=1}^{T} \in \mathcal{R}_{E}\) do
        \(\tau \leftarrow \operatorname{Absorbing}(\tau) ;\)
    end
    \(\mathcal{R} \leftarrow \emptyset\);
    for \(i=1,2, \cdots\) do
        Sampling trajectories \(\tau=\left\{s_{t}, a_{t}, \cdot, s_{t}^{\prime}\right\}_{t=1}^{T} \sim \pi_{\theta_{i}}\);
        \(\mathcal{R} \leftarrow \mathcal{R} \cup \operatorname{Absorbing}(\tau) ;\)
        for \(j=1, \cdots,|\tau|\) do
            \(\left\{s_{t}, a_{t}, \cdot, \cdot\right\}_{t=1}^{B} \sim \mathcal{R},\left\{s_{t}^{\prime}, a_{t}^{\prime}, \cdot, \cdot\right\}_{t=1}^{B} \sim \mathcal{R}_{E} ;\)
            Update the parameter \(w_{i}\) by gradient on
            Eq.(26) ;
        end
        for \(j=1, \cdots,|\tau|\) do
            \(\left\{s_{t}, a_{t}, \cdot, \cdot\right\}_{t=1}^{B} \sim \mathcal{R} ;\)
            for \(b=1, \cdots, B\) do
                \(r=\log \left(D_{w_{i}}\left(s_{b}, a_{b}\right)\right)-\log \left(1-D_{w_{i}}\left(s_{b}, a_{b}\right)\right)\)
                ;
                Calculate the reshape reward \(r^{\prime}\) by Eq. (18)
                ;
                \(\left(s_{b}, a_{b}, \cdot, s_{b}^{\prime}\right) \leftarrow\left(s_{b}, a_{b}, r^{\prime}, s_{b}^{\prime}\right) ;\)
            end
            for \(k=0,1, \cdots\) do
                Get the trajectories \((s, a)\) on policy
                \(\pi_{\theta}=\pi\left(\theta_{k}\right)\);
                Estimate advantage \(A_{t}\) using Eq.(24);
                Compute the Policy Update
                    \(\theta_{k+1}=\underset{\theta}{\arg \max }\) Eq.(25)
                By taking \(K\) step of minibatch SGD (via
                Adma)
            end
            \(\theta_{i} \leftarrow \theta_{K}\);
        end
    end
```


### 4.2.1 VirtualTB

We use an open-source online recommendation platform, VirtualTB [50], to test the performance of the proposed methods in a recommendation system. VirtualTB is a dynamic environment built on OpenAI Gym ${ }^{3}$ to test our method's feasibility on recommendation tasks. VirtualTB employs a customized agent to interact with it and achieves the corresponding rewards. It can also generate several customers with different preferences during the agent-

```
Algorithm 2: PPO Update
    input: Initialize policy parameter \(\theta_{0}\), clipping
            parameter \(\epsilon\)
    for \(k=0,1, \cdots\) do
        Get the trajectories \((s, a)\) on policy \(\pi_{\theta}=\pi\left(\theta_{k}\right)\);
        Estimate advantage \(A_{t}\) using Eq.(24);
        Compute the Policy Update
            \(\theta_{k+1}=\underset{\theta}{\arg \max }\) Eq.(25)
        By taking \(K\) step of minibatch SGD (via Adma)
    end
    \(\theta_{i} \leftarrow \theta_{K}\);
```

environment interaction. In VirtualTB, each customer has 11 static attributes encoded into an 88-dimensional space with binary values as the demographic information. The customers have multiple dynamic interests, which are encoded into a 3-dimensional space and may change over the interaction process. Each item has several attributes (e.g., price and sales volume), which are encoded into a 27dimensional space. We use CTR as the evaluation metric because the gym environment can only provide rewards as feedback. CTR is defined as follows:

$$
C T R=\frac{r_{\text {episode }}}{10 * N_{\text {step }}}
$$

where $r_{\text {episode }}$ is the reward that the agent receives at each episode. At each episode, the agent may take $N_{\text {step }}$ steps and receive a maximum reward of 10 per step.

### 4.2.2 Baseline Methods

We evaluate our model against four state-of-the-art methods covering methods based on deep Q-learning, policy gradient, and actor-critic networks.

- IRecGAN [51]: An online recommendation method that employs reinforcement learning and GAN.
- PGCR [52]: A policy-Gradient-based method for contextual recommendation.
- GAUM [53]: A deep Q-learning based method that employs GAN and cascade Q-learning for recommendation.
- KGRL [34]: An Actor-Critic-based method for interactive recommendation, a variant of online recommendation.

Note that GAUM and PGCR are not designed for online recommendation, and KGRL requires a knowledge graphwhich is unavailable to the gym environment-as the side information, . Hence, we only keep the network structure of those networks when testing them on the VirtualTB platform.

### 4.2.3 Hyper-parameters Setting and Results

The hyper-parameters are set in a similar way as in the
traffic signals control. We set the number of episodes to 200,000 for both the pre-trained policy network and our method. To ease comparison, we configure each iteration to contain 100 episodes. The results in Fig. 2 (b) show our method outperform all state-of-the-art methods. KGRL's poor performance may be partially caused by its reliance on knowledge graph, which is unavailable in our experiments.

### 4.3 Scanpath Prediction

Scanpath prediction is a type of goal-directed human intention prediction problem [15]. Take the last task in Fig. 1 for example. Given a few objects, a user may first look at item 1, then follows the item numbers annotated in the figure, and finally reaches item 8. The task aims to predict user's intention (i.e., item 8), given the start item (i.e., item 1).

### 4.3.1 Experimental Setup

We follow the same experimental setup as [15] and conduct all experiments on a public COCO-18 Search dataset ${ }^{4}$ We replace the fully-connected layer in actor-network with CNN to achieve the best performance of our method on images. The critic-network has a new structure with two CNN layers followed by two fully-connected layers. The discriminator contains all CNN layers with a softmax layer as output. We also resize the input image from the original size of $1680 \times 1050$ into $320 \times 512$ and construct the state by using the contextual beliefs calculated from a PanopticFPN with a backbone network (ResNet-50-FPN) pretrained on COCO2017.

### 4.3.2 Baseline Methods

We compare our method with several baseline methods, including simple CNN based methods, behavior-cloning based methods, and inverse reinforcement-learning-based method.

- Detector: A simple CNN to predict the location of a target item.
- Fixation heuristics [15]: A method similar to Detector but using the fixation to predict the location of a target item.
- BC-CNN [54]: A behavior-cloning method that uses CNN as the basic layer structure.
- BC-LSTM [55]: A behavior-cloning method that uses LSTM as the basic layer structure.
- IRL [15]: A state-of-the-art inverse reinforcementlearning-based method for scanpath prediction.

Experiments are conducted under the same conditions to ensure fairness.

[^1]
### 4.3.3 Performance Comparison

The hyper-parameters settings are the same as those used for the recommendation task. We also use the same evaluation metrics as used in [15] to evaluate the performance: cumulative probability, probability mismatch, and scanpath ratio. The results in Fig. 2(c) show the cumulative probability of the gaze landing on the target after first six fixations. We report the probability mismatch and scanpath ratio in table 2.

TABLE 2: Results comparison for selected methods on probability mismatch and scanpath ratio
|  | Probability Mismatch ↓ | Scanpath Ratio↑ |
| :--- | :--- | :--- |
| Human | n.a. | 0.862 |
| Detector | 1.166 | 0.687 |
| BC-CNN | 1.328 | 0.706 |
| BC-LSTM | 3.497 | 0.406 |
| Fixation | 3.046 | 0.545 |
| IRL | 0.987 | 0.862 |
| Ours | 0.961 | 0.881 |


### 4.4 Evaluation on Explainability

Explainability plays a crucial role on the understanding of the decision-making process. By visualizing the learned reward map, we show in this experiment our model can provide a certain level of interpretability. We evaluate the explanability for our model in the scanpath prediction scenario. Fig. 4 shows that the reward maps recovered by the our model depend heavily on the category of the search target. In the first image, the highest reward is assigned to the piazza when drinking beers. Similarly, the searching of road signal on the road, the stop signal get almost all of the reward while the car get only a few.

### 4.5 Ablation Study

We test using three different optimization strategies (DDPG, Adaptive KL Penalty Coefficient and Twin Delayed DDPG) to update the policy parameter $\theta$. (TD3) [56]. The Adaptive KL Penalty Coefficient is defined as:

$$
L(\theta)=\mathbb{E}_{t}\left[\frac{\pi_{\theta^{\prime}}\left(a_{t} \mid s_{t}\right)}{\pi_{\theta}\left(a_{t} \mid s_{t}\right)} A_{t}-\beta \operatorname{KL}\left[\pi_{\theta}\left(\cdot \mid s_{t}\right), \pi_{\theta^{\prime}}\left(\cdot \mid s_{t}\right)\right]\right]
$$

where the $\beta$ will be adjust dynamically by the following,

$$
\begin{cases}\beta \leftarrow \beta / 2 & d<d_{\text {target }} * 1.5 \\ \beta \leftarrow \beta * 2 & d>=d_{\text {target }} * 1.5\end{cases}
$$

where $d=\mathbb{E}_{t}\left[\operatorname{KL}\left[\pi_{\theta_{\text {old }}}\left(\cdot \mid s_{t}\right), \pi_{\theta}\left(\cdot \mid s_{t}\right)\right]\right]$
We empirically choose coefficient 1.5 and 2 and select total waiting time, CTR, and cumulative probability as the evaluation metrics to compare the three optimization strategies for traffic signal control, recommendation system, and scanpath prediction, respectively. The results (shown in Fig. 3) show our optimization method achieve a similar result as TD3 on all the three tasks but is better than TD3 on the recommendation task. Hence, we want to conduct a further step about the parameter selection about the PPO and GAE which can be found on Table 3

![](https://cdn.mathpix.com/cropped/ad860ccd-bac4-4325-b9d4-e9c5dbbaf02c-09.jpg?height=471&width=1751&top_left_y=191&top_left_x=161)
Fig. 3: Results of ablation study for those three selected environments.

TABLE 3: CTR for Different Parameter Settings for GAE and PPO with $95 \%$ Confidence Interval
|  |  | GAE: $\lambda_{g}$ |  |  |  |  |  |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- |
|  |  | 0.94 | 0.95 | 0.96 | 0.97 | 0.98 | 0.99 |
| PPO: $\epsilon$ | 0.05 | $0.630 \pm 0.063$ | $0.632 \pm 0.064$ | $0.633 \pm 0.062$ | $0.630 \pm 0.059$ | $0.626 \pm 0.060$ | $0.629 \pm 0.059$ |
|  | 0.10 | $0.632 \pm 0.062$ | $0.635 \pm 0.060$ | $0.636 \pm 0.061$ | $0.636 \pm 0.058$ | $0.634 \pm 0.061$ | $0.633 \pm 0.060$ |
|  | 0.15 | $0.633 \pm 0.060$ | $0.635 \pm 0.061$ | $0.639 \pm 0.061$ | $0.640 \pm 0.057$ | $0.639 \pm 0.059$ | $0.638 \pm 0.061$ |
|  | 0.20 | 0.634 ± 0.060 | $0.636 \pm 0.060$ | $0.641 \pm 0.063$ | 0.643 ± 0.061 | $0.643 \pm 0.063$ | $0.641 \pm 0.058$ |
|  | 0.25 | $0.631 \pm 0.061$ | $0.635 \pm 0.059$ | $0.636 \pm 0.060$ | 0.637 ± 0.060 | $0.636 \pm 0.061$ | 0.634 ± 0.059 |
|  | 0.30 | 0.630 ± 0.059 | $0.631 \pm 0.061$ | $0.632 \pm 0.060$ | 0.630 ± 0.059 | $0.630 \pm 0.058$ | $0.629 \pm 0.050$ |


![](https://cdn.mathpix.com/cropped/ad860ccd-bac4-4325-b9d4-e9c5dbbaf02c-09.jpg?height=627&width=872&top_left_y=1147&top_left_x=168)
Fig. 4: Reward maps learned by the our model for three different search targets which are piazza, stop signal and piano respectively in the context of Scanpath Prediction. The number means user's vision trajectory for searching target item which is the largest number refers to. For example, in (a) 2 represents piazza, in (b) 4 represents to stop sign and in (c), 6 represents to the piano. In addition, the hotmap represent the highest reward area which will be awarded to agent.

## 5 Related Work

User behavior tendency modeling has been an active topic in research, and most previous efforts have been focusing on feature engineering rather than an end-to-end learning structure. Kim et al. [7] considers long-term interest as a reasonable representation of general interest and acknowledges its importance for personalization services. On this basis, Liu et al. [57] propose a framework that considers both long-term and short-term interest for user behavior modeling. Rather than establishing static models, Chung et al. [58] models long-term and short-term user profile scores to model user behaviors incrementally. Recently, Song et al. [59] propose to jointly model long-term and short-term user interest for recommendation based on deep learning methods. Pi et al. [60] further propose a MIMN model for sequential user behavior modeling. Despite good performance on their respective tasks, all the above methods are taskspecific and lack generalization ability.

Reinforcement learning is widely used for user behavior modeling in recommendation systems. Zheng et al. [2] adopt deep Q-learning to build up user profile during the interaction process in a music recommendation system. Zou et al. [61] improve the Q-learning structure to stabilized the reward function and make the recommendation robust. [34], [62], [63] apply reinforcement learning for extracting user's interest from a knowledge graph. Liu et al. [35] embed user's information into a latent space and conduct recommendation via deep reinforcement learning. Different from those mentioned works, Pan et al. [52] applies the policy gradient directly to optimize the recommendation policy. Chen et al. [53] integrates the GAN into the reinforcement learning framework so that user's side information to enrich the latent space to improve the recommendation accuracy. Shang et al. [64] considers the environment co-founder factors and propose a multi-agent based reinforcement learning method for recommendation. All the above studies require defining accurate reward functions, which are hard to obtain in the real world.

Inverse reinforcement learning emerges where reward functions cannot be defined [20]. Lee et al. [65] firstly use the inverse reinforcement learning to learn user's behavior styles. However, general inverse reinforcement learning is computationally expensive. Ho et al. [21] propose a generative reinforcement learning approach to improve efficiency.

Fu et al. [30] further extend the idea to a general form to obtain a more stable reward function. Kostrikov et al. [31] find a generative method may suffer instability in training, which can be relieved by using EM-distance instead of JS-divergence. Yang et al. [15] first introduces the inverse reinforcement learning into the scanpath prediction and demonstrate the superior performance. IRL demonstrates the huge potential and widely used in robot learning as it can empower agent to learn from the demonstration in different environments and tasks without dramatical exploration about the environment or familiar with the tasks. Chen et al. [22] expands this idea into recommender system and shows the feasibility of IRL in recommendation task.

## 6 Conclusion and Future Work

In this paper, we propose a new method based on advantage actor-critic network with inverse reinforcement learning for user behavior modeling, to overcome the adverse impact caused by an inaccurate reward function. In particular, we use the wasserstein GAN instead of GAN to increase training stability and a reply buffer for off-policy learning to increase sample efficiency.

Comparison of our method with several state-of-the-art methods in three different scenarios (namely traffic signal control, recommendation system, and scanpath prediction) demonstrate our method's feasibility in those scenarios and superior performance to baseline methods.

Experience replay can boost the sample efficiency by switching the sampling process from the environment to replay buffer. However, it is not ideal as some tasks may introduce a giant state and action spaces such as recommendation. Sampling from such giant state and action spaces are not efficient. Moreover, not every experience are useful even it comes from the demonstration. The major reason is that expert demonstrations are sampled from replay buffer randomly and may orthogonal with the current state and lead to opposed actions. The possible solutions including, the state-aware experience replay method or prioritized experience replay based methods [66]. Another potential improvement leads by the Wasserstein GAN as the Lipschitz constraint is hard to enforce and may lead to model converge issue.

## References

[1] J. Hong, E.-H. Suh, J. Kim, and S. Kim, "Context-aware system for proactive personalized service based on context history," Expert Systems with Applications, vol. 36, no. 4, pp. 7448-7457, 2009.
[2] G. Zheng, F. Zhang, Z. Zheng, Y. Xiang, N. J. Yuan, X. Xie, and Z. Li, "Drn: A deep reinforcement learning framework for news recommendation," in Proceedings of the 2018 World Wide Web Conference, 2018, pp. 167-176.
[3] S. Zhang, L. Yao, A. Sun, and Y. Tay, "Deep learning based recommender system: A survey and new perspectives," ACM Computing Surveys (CSUR), vol. 52, no. 1, pp. 1-38, 2019.
[4] L. Hu, L. Cao, S. Wang, G. Xu, J. Cao, and Z. Gu, "Diversifying personalized recommendation with user-session context." in IJCAI, 2017, pp. 1858-1864.
[5] X. Xu, F. Dong, Y. Li, S. He, and X. Li, "Contextual-bandit based personalized recommendation with time-varying user interests." in AAAI, 2020, pp. 6518-6525.
[6] X. Wang, Y. Wang, D. Hsu, and Y. Wang, "Exploration in interactive personalized music recommendation: a reinforcement learning approach," ACM Transactions on Multimedia Computing, Communications, and Applications (TOMM), vol. 11, no. 1, pp. 1-22, 2014.
[7] H. R. Kim and P. K. Chan, "Learning implicit user interest hierarchy for context in personalization," in Proceedings of the 8th international conference on Intelligent user interfaces, 2003, pp. 101-108.
[8] T. B. Sheridan, "Human-robot interaction: status and challenges," Human factors, vol. 58, no. 4, pp. 525-532, 2016.
[9] E. Schmerling, K. Leung, W. Vollprecht, and M. Pavone, "Multimodal probabilistic model-based planning for human-robot interaction," in 2018 IEEE International Conference on Robotics and Automation (ICRA). IEEE, 2018, pp. 1-9.
[10] M. Siam, C. Jiang, S. Lu, L. Petrich, M. Gamal, M. Elhoseiny, and M. Jagersand, "Video object segmentation using teacher-student adaptation in a human robot interaction (hri) setting," in 2019 International Conference on Robotics and Automation (ICRA). IEEE, 2019, pp. 50-56.
[11] C. Badii, P. Bellini, D. Cenni, A. Difino, M. Paolucci, and P. Nesi, "User engagement engine for smart city strategies," in 2017 IEEE International Conference on Smart Computing (SMARTCOMP). IEEE, 2017, pp. 1-7.
[12] P. Bellini, D. Cenni, P. Nesi, and I. Paoli, "Wi-fi based city users' behaviour analysis for smart city," Journal of Visual Languages \& Computing, vol. 42, pp. 31-45, 2017.
[13] S. Seko, T. Yagi, M. Motegi, and S. Muto, "Group recommendation using feature space representing behavioral tendency and power balance among members," in Proceedings of the fifth ACM conference on Recommender systems, 2011, pp. 101-108.
[14] Y. Shi, M. Larson, and A. Hanjalic, "Collaborative filtering beyond the user-item matrix: A survey of the state of the art and future challenges," ACM Computing Surveys (CSUR), vol. 47, no. 1, pp. 1-45, 2014.
[15] Z. Yang, L. Huang, Y. Chen, Z. Wei, S. Ahn, G. Zelinsky, D. Samaras, and M. Hoai, "Predicting goal-directed human attention using inverse reinforcement learning," in Proceedings of the IEEE/CVF Conference on Computer Vision and Pattern Recognition, 2020, pp. 193-202.
[16] A. L. Bazzan, "Opportunities for multiagent systems and multiagent reinforcement learning in traffic control," Autonomous Agents and Multi-Agent Systems, vol. 18, no. 3, p. 342, 2009.
[17] H. Liu, Y. Zhang, W. Si, X. Xie, Y. Zhu, and S.-C. Zhu, "Interactive robot knowledge patching using augmented reality," in 2018 IEEE International Conference on Robotics and Automation (ICRA). IEEE, 2018, pp. 1947-1954.
[18] S.-Y. Chen, Y. Yu, Q. Da, J. Tan, H.-K. Huang, and H.-H. Tang, "Stabilizing reinforcement learning in dynamic environment with application to online recommendation," in Proceedings of the 24th ACM SIGKDD International Conference on Knowledge Discovery \& Data Mining, 2018, pp. 1187-1196.
[19] H. Chen, X. Dai, H. Cai, W. Zhang, X. Wang, R. Tang, Y. Zhang, and Y. Yu, "Large-scale interactive recommendation with treestructured policy gradient," in Proceedings of the AAAI Conference on Artificial Intelligence, vol. 33, 2019, pp. 3312-3320.
[20] A. Y. Ng, S. J. Russell et al., "Algorithms for inverse reinforcement learning." in Icml, vol. 1, 2000, p. 2.
[21] J. Ho and S. Ermon, "Generative adversarial imitation learning," in Advances in neural information processing systems, 2016, pp. 4565-4573.
[22] X. Chen, L. Yao, A. Sun, X. Wang, X. Xu, and L. Zhu, "Generative inverse deep reinforcement learning for online recommendation," arXiv preprint arXiv:2011.02248, 2020.
[23] P. Abbeel and A. Y. Ng, "Apprenticeship learning via inverse reinforcement learning," in Proceedings of the twenty-first international conference on Machine learning. ACM, 2004, p. 1.
[24] U. Syed, M. Bowling, and R. E. Schapire, "Apprenticeship learning using linear programming," in Proceedings of the 25th international conference on Machine learning, 2008, pp. 1032-1039.
[25] U. Syed and R. E. Schapire, "A game-theoretic approach to apprenticeship learning," in Advances in neural information processing systems, 2008, pp. 1449-1456.
[26] M. Bloem and N. Bambos, "Infinite time horizon maximum causal entropy inverse reinforcement learning," in 53rd IEEE Conference on Decision and Control. IEEE, 2014, pp. 4911-4916.
[27] B. D. Ziebart, J. A. Bagnell, and A. K. Dey, "Modeling interaction via the principle of maximum causal entropy," 2010.
[28] I. Goodfellow, J. Pouget-Abadie, M. Mirza, B. Xu, D. Warde-Farley, S. Ozair, A. Courville, and Y. Bengio, "Generative adversarial nets," in Advances in neural information processing systems, 2014, pp. 2672-2680.

[29] X. Nguyen, M. J. Wainwright, M. I. Jordan et al., "On surrogate loss functions and f-divergences," The Annals of Statistics, vol. 37, no. 2, pp. 876-904, 2009.
[30] J. Fu, K. Luo, and S. Levine, "Learning robust rewards with adverserial inverse reinforcement learning," in International Conference on Learning Representations, 2018. [Online]. Available: https://openreview.net/forum?id=rkHywl-A-
[31] I. Kostrikov, K. K. Agrawal, D. Dwibedi, S. Levine, and J. Tompson, "Discriminator-actor-critic: Addressing sample inefficiency and reward bias in adversarial imitation learning," in International Conference on Learning Representations, 2019. [Online]. Available: https://openreview.net/forum?id=Hk4fpoA5Km
[32] V. Mnih, A. P. Badia, M. Mirza, A. Graves, T. Lillicrap, T. Harley, D. Silver, and K. Kavukcuoglu, "Asynchronous methods for deep reinforcement learning," in International conference on machine learning, 2016, pp. 1928-1937.
[33] V. R. Konda and J. N. Tsitsiklis, "Actor-critic algorithms," in Advances in neural information processing systems, 2000, pp. 1008-1014.
[34] X. Chen, C. Huang, L. Yao, X. Wang, W. Liu, and W. Zhang, "Knowledge-guided deep reinforcement learning for interactive recommendation," arXiv preprint arXiv:2004.08068, 2020.
[35] F. Liu, H. Guo, X. Li, R. Tang, Y. Ye, and X. He, "End-to-end deep reinforcement learning based recommendation with supervised embedding," in Proceedings of the 13th International Conference on Web Search and Data Mining, 2020, pp. 384-392.
[36] D. P. Kingma and J. Ba, "Adam: A method for stochastic optimization," arXiv preprint arXiv:1412.6980, 2014.
[37] Z. Wang, V. Bapst, N. Heess, V. Mnih, R. Munos, K. Kavukcuoglu, and N. de Freitas, "Sample efficient actor-critic with experience replay," arXiv preprint arXiv:1611.01224, 2016.
[38] M. Arjovsky, S. Chintala, and L. Bottou, "Wasserstein gan," arXiv preprint arXiv:1701.07875, 2017.
[39] I. Gulrajani, F. Ahmed, M. Arjovsky, V. Dumoulin, and A. C. Courville, "Improved training of wasserstein gans," in Advances in neural information processing systems, 2017, pp. 5767-5777.
[40] C. Villani, Optimal transport: old and new. Springer Science \& Business Media, 2008, vol. 338.
[41] M. Lucic, K. Kurach, M. Michalski, S. Gelly, and O. Bousquet, "Are gans created equal? a large-scale study," in Advances in neural information processing systems, 2018, pp. 700-709.
[42] J. Schulman, S. Levine, P. Abbeel, M. Jordan, and P. Moritz, "Trust region policy optimization," in International conference on machine learning, 2015, pp. 1889-1897.
[43] J. Schulman, P. Moritz, S. Levine, M. Jordan, and P. Abbeel, "Highdimensional continuous control using generalized advantage estimation," arXiv preprint arXiv:1506.02438, 2015.
[44] J. Schulman, F. Wolski, P. Dhariwal, A. Radford, and O. Klimov, "Proximal policy optimization algorithms," arXiv preprint arXiv:1707.06347, 2017.
[45] A. Paszke, S. Gross, F. Massa, A. Lerer, J. Bradbury, G. Chanan, T. Killeen, Z. Lin, N. Gimelshein, L. Antiga et al., "Pytorch: An imperative style, high-performance deep learning library," in Advances in neural information processing systems, 2019, pp. 8026-8037.
[46] P. A. Lopez, M. Behrisch, L. Bieker-Walz, J. Erdmann, Y.-P. Flötteröd, R. Hilbrich, L. Lücken, J. Rummel, P. Wagner, and E. Wießner, "Microscopic traffic simulation using sumo," in The 21st IEEE International Conference on Intelligent Transportation Systems. IEEE, 2018. [Online]. Available: https://elib.dlr.de/124092/
[47] Y. Gao, H. Xu, J. Lin, F. Yu, S. Levine, and T. Darrell, "Reinforcement learning from imperfect demonstrations," 2018. [Online]. Available: https://openreview.net/forum?id=BJJ9bz-0-
[48] T. P. Lillicrap, J. J. Hunt, A. Pritzel, N. Heess, T. Erez, Y. Tassa, D. Silver, and D. Wierstra, "Continuous control with deep reinforcement learning," arXiv preprint arXiv:1509.02971, 2015.
[49] G. A. Rummery and M. Niranjan, On-line Q-learning using connectionist systems. University of Cambridge, Department of Engineering Cambridge, UK, 1994, vol. 37.
[50] J.-C. Shi, Y. Yu, Q. Da, S.-Y. Chen, and A.-X. Zeng, "Virtual-taobao: Virtualizing real-world online retail environment for reinforcement learning," in Proceedings of the AAAI Conference on Artificial Intelligence, vol. 33, 2019, pp. 4902-4909.
[51] X. Bai, J. Guan, and H. Wang, "A model-based reinforcement learning with adversarial training for online recommendation," inAdvances in Neural Information Processing Systems, 2019, pp. 10735-10746.
[52] F. Pan, Q. Cai, P. Tang, F. Zhuang, and Q. He, "Policy gradients for contextual recommendations," in The World Wide Web Conference, 2019, pp. 1421-1431.
[53] X. Chen, S. Li, H. Li, S. Jiang, Y. Qi, and L. Song, "Generative adversarial user model for reinforcement learning based recommendation system," in International Conference on Machine Learning, 2019, pp. 1052-1061.
[54] C. Chen, A. Seff, A. Kornhauser, and J. Xiao, "Deepdriving: Learning affordance for direct perception in autonomous driving," in Proceedings of the IEEE International Conference on Computer Vision, 2015, pp. 2722-2730.
[55] N. Ballas, L. Yao, C. Pal, and A. Courville, "Delving deeper into convolutional networks for learning video representations," arXiv preprint arXiv:1511.06432, 2015.
[56] S. Fujimoto, H. Van Hoof, and D. Meger, "Addressing function approximation error in actor-critic methods," arXiv preprint arXiv:1802.09477, 2018.
[57] H. Liu and M. Zamanian, "Framework for selecting and delivering advertisements over a network based on combined short-term and long-term user behavioral interests," Mar. 15 2007, uS Patent App. 11/225,238.
[58] C. Y. Chung, A. Gupta, J. M. Koran, L.-J. Lin, and H. Yin, "Incremental update of long-term and short-term user profile scores in a behavioral targeting system," Mar. 8 2011, uS Patent 7,904,448.
[59] Y. Song, A. M. Elkahky, and X. He, "Multi-rate deep learning for temporal recommendation," in Proceedings of the 39th International ACM SIGIR conference on Research and Development in Information Retrieval, 2016, pp. 909-912.
[60] Q. Pi, W. Bian, G. Zhou, X. Zhu, and K. Gai, "Practice on long sequential user behavior modeling for click-through rate prediction," in Proceedings of the 25th ACM SIGKDD International Conference on Knowledge Discovery \& Data Mining, 2019, pp. 2671-2679.
[61] L. Zou, L. Xia, P. Du, Z. Zhang, T. Bai, W. Liu, J.-Y. Nie, and D. Yin, "Pseudo dyna-q: A reinforcement learning framework for interactive recommendation," in Proceedings of the 13th International Conference on Web Search and Data Mining, 2020, pp. 816-824.
[62] K. Zhao, X. Wang, Y. Zhang, L. Zhao, Z. Liu, C. Xing, and X. Xie, "Leveraging demonstrations for reinforcement recommendation reasoning over knowledge graphs," in Proceedings of the 43rd International ACM SIGIR Conference on Research and Development in Information Retrieval, 2020, pp. 239-248.
[63] P. Wang, Y. Fan, L. Xia, W. X. Zhao, S. Niu, and J. Huang, "Kerl: A knowledge-guided reinforcement learning model for sequential recommendation," in Proceedings of the 43rd International ACM SI-GIR Conference on Research and Development in Information Retrieval, 2020, pp. 209-218.
[64] W. Shang, Y. Yu, Q. Li, Z. Qin, Y. Meng, and J. Ye, "Environment reconstruction with hidden confounders for reinforcement learning based recommendation," in Proceedings of the 25th ACM SIGKDD International Conference on Knowledge Discovery \& Data Mining, 2019, pp. 566-576.
[65] S. J. Lee and Z. Popović, "Learning behavior styles with inverse reinforcement learning," ACM transactions on graphics (TOG), vol. 29, no. 4, pp. 1-7, 2010.
[66] T. Schaul, J. Quan, I. Antonoglou, and D. Silver, "Prioritized experience replay," arXiv preprint arXiv:1511.05952, 2015.

[^0]:    2. https://github.com/hill-a/stable-baselines
[^1]:    4. https://saliency.tuebingen.ai/datasets/COCO-Search18/index_new.html
