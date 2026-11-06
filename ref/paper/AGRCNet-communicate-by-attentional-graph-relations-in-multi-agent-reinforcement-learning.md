# AGRCNet: communicate by attentional graph relations in multi-agent reinforcement learning for traffic signal control 

Tinghuai Ma ${ }^{\mathbf{1}} \cdot$ Kexing Peng ${ }^{\mathbf{2}}$ • • Huan Rong ${ }^{\mathbf{3}} \cdot$ Yurong Qian ${ }^{\mathbf{4}}$

Received: 19 September 2022 / Accepted: 12 July 2023 / Published online: 30 July 2023
© The Author(s), under exclusive licence to Springer-Verlag London Ltd., part of Springer Nature 2023


#### Abstract

Traffic signal control (TSC) can be described as a multi-agent cooperative game. To realize cooperation, multi-agent reinforcement learning (MARL) is a significant approach, with communication being a core component. The large-scale traffic signals and the partially observable information in TSC pose a considerable challenge in finding the optimal joint control policy. This paper proposed a deep MARL model named attentional graph relations communications network (AGRCNet). Based on the Actor-Critic framework, AGRCNet designs a communication network to exchange observation information with agents to help obtain the optimal joint action, reducing the decision error caused by the partially observable condition. Specifically, through the communication network, the chain propagation of graph attention networks (GAT) and graph convolutional networks is used to expand the receptive domain of agents, improve communication efficiency and promote cooperative behavior. We simulate the traffic situation near the Nanjing Yangtze River Bridge in Simulation of Urban MObility. With a compound reward, our method performs best. Meanwhile, AGRCNet is applied to two abstract environments, and the results show that our approach can also adapt to dynamic agent relationships and is more efficient than comparison algorithms.


Keywords Multi-agent reinforcement learning • Communications • Graph attention networks • Traffic signal control • Graphs

## 1 Introduction

With the development of modern society and large-scale traffic flow, road infrastructure demand is increasing. The construction of road infrastructure is significant. Nowadays, congestion, travel delay, and excessive vehicle emission are closely related to traffic flow planning. There are two ways to improve traffic flow planning intuitively.

[^0]The first method is to optimize and strengthen the road infrastructure, but it will take much time, staffing, and material resources. The second method is to improve the efficiency of managing traffic flow planning systems, such as traffic signal control (TSC) [1]. We advocate the second solution, using the latest technology in the field of artificial intelligence to design a new TSC model [2]. This method is easy to construct, control and saves costs, which researchers can study and develop.

Reinforcement learning (RL) [3] has achieved remarkable success in various complex control problems such as robotics and games [4]. Multi-agent reinforcement learning (MARL) [5] extends RL to multi-agent systems [6], which can model many practical issues such as smart cities. The MARL model is a natural solution to the TSC problem, in which the shared environment is affected by the joint action of multiple homogeneous agents. The multi-agent system can represent a traffic model containing multiple traffic intersections. Each agent represents a controllable intersection with lanes, and the transformation of the traffic
phase selected by signal controllers at the intersection means the action chosen by the agent. For the TSC problem, it is necessary to coordinate many traffic signals and carry out joint control [7], where the traffic conditions of each intersection affect each other. However, each intersection can not fully perceive the traffic conditions other than its area. This environment means that each agent can only observe part of the non-static traffic conditions [8]. Therefore, agents communicating with each other is a solution to the need for more information [9].

The research on agents communication for MARL has recently adopted end-to-end training based on differential communication channels. In this kind of work, agents need to decide what to communicate, and when and with whom to communicate. Each agent defines a message generation network, and the information of each agent is connected to others through communication channels [10]. Then, the message generation network is trained using the gradient of other agents' training network losses. Typically, the message generation network is conditional on the current observation or the hidden state of a recurrent network with observations as input. It has been shown that MARL with a communication scheme performs better than communication-free MARL algorithms such as independent learning in partially observable environments [11]. However, in large-scale TSC problems, using the multi-networks communication approach described above will result in significant computational overhead.

To solve the above problems, we proposed a deep MARL model named Attentional Graph Relations Communication Network (AGRCNet), which is based on the Actor-Critic framework [12], it designs a joint communication network to solve the problem of poor information caused by partially observable environments and improve the cooperation efficiency of large-scale agents. The intuitive understanding of the overall architecture design of AGRCNet is to make the communication network generate communication values that the Actor network and the Critic network can use, conduct end-to-end training through standard policy optimization methods. The communication network is based on a coordination graph structure, using graph attention networks (GATs) [13] and graph convolutional networks (GCNs) [14] technology. Specifically, agents are considered as nodes in the graph, the connectivities of agents are regarded as edges, and the internal state of agents is seen as graph signals [15]. The GAT in the communication network takes the observation of each agent as a dynamic topology graph. It uses the attention mechanism to learn the relationship weights among the agents and corresponding neighbors. In this way, partially observable information of the current agent includes the information of adjacent agents. Then, the implicit coordination graph is generated through the attributes of the stacking convolution layer of GCN, which widens the receptive field of the agent so that the agent can integrate a broader range of information. With the graph neural networks (GNNs) [16], all agents' relationships can be represented by a simple matrix instead of stacking multiple complex calculations. Therefore, AGRCNet only takes a little computing cost and is suitable for large-scale agent environments. And the information, including features of neighbor relationships, obtained by communication network calculation is called communication value. Finally, the communication values are fed into two networks: the Actor and the Critic, which fit the optimal joint policy.

To check the optimization effect of our proposed intelligent transportation method, we used a traffic micro simulator, Simulation of Urban MObility (SUMO) [17]. The reduction of congestion at each intersection is the evaluation index of reward. Taking the traffic simulation environment of Nanjing Yangtze River Bridge as an example, the simulation results show the effectiveness and high efficiency of the model. Meanwhile, our method is generalized and can be applied to various multi-agent cooperative environments, like Predator-Prey and CooperativeNavigation environments [18]. The results show that AGRCNet is suitable for the classical multi-agent cooperation environment, and its performance is better than that of the comparative algorithms.

Contributions of this paper:

- We propose a general model based on the Actor-Critic framework that supplements a joint communication network with GNNs technology.
- We strengthen the attention of neighbor agents by extending GCN and GAT in the communication network, solve the problem of information lack caused by partial observation, and conduct an in-depth analysis of observed values according to the features of GNNs to achieve better cooperation.
- We conduct comprehensive experimental analysis with 41 agents and AGRCNet significantly alleviates congestion in the simulated natural traffic environment. This method is suitable not only for the traffic environment but also for the dynamic environment. Through comparative experiments, it can be concluded that AGRCNet is superior to advanced comparison methods. This article is organized as follows. The related work and preliminaries are presented in Sect. 2 and 3. The overall architecture of AGRCNet is presented in Sect. 4. Description of the experimental evaluation scenarios and results are provided in Sect. 5. Finally, we summarize our findings in Sect. 6.

## 2 Related work

### 2.1 Communication methods in multi-agent reinforcement learning (MARL)

By combining multi-agent reinforcement learning (MARL) with communication methods, agents can leverage the benefits of end-to-end communication networks to enhance their learning capabilities. Effective communication is crucial for agents to leverage shared knowledge and improve their performance in cooperative tasks [19]. There are certain algorithms that are capable of effectively handling unified communication networks, one of which is the Communication Neural Net (CommNet) [20]. CommNet enables internal communication among agents by establishing a communication channel, each agent receives the average value of the hidden state representation from other agents as the communication signal. Another algorithm, the multiagent bidirectionally coordinated network (BicNet) [21], addresses the zero-sum stochastic game (SG) problem by assuming discrete information transmission between agents. BicNet operates within the Actor-Critic framework and utilizes the Deep Deterministic Policy Gradient (DDPG) algorithm [22]. Furthermore, in the communication domain, the Medium Access Control (MAC) method [23] and the SchedNet [24], combined with the ActorCritic framework, focus on agent scheduling and message encoding. However, these methods often rely on predefined communication rules and lack the ability to update dynamic influence weights among agents in real time.

Certain algorithms prioritize the interaction among agents and employ a complex network to train each agent. One notable algorithm that exemplifies this approach is the Multi-agent Deep Deterministic Policy Gradient (MADDPG) [18]. MADDPG is an enhancement of the original DDPG algorithm designed to adapt to multi-agent environments. During centralized training, each agent's Critic can collect action information from all other agents, enabling a comprehensive understanding of the global situation. The Critic, which observes the global state, guides the training of the Actors. Multi-Actor-Attention-Critic (MAAC) [25] builds upon the MADDPG framework but incorporates important modifications. Notably, it replaces the DDPG algorithm used in MADDPG with the more advanced SAC (Soft Actor-Critic) algorithm to enhance the training process. Individualized Controlled Continuous Communication Model (IC3Net) [26] is based on the CommNet architecture and introduces a gated mechanism that enables agents to determine when to communicate, thereby improving performance. These approaches equip each agent with a complex network of policies that facilitate exploration of their respective subregions. Agents can exchange information through a communication network, such as direct communication [27] or shared memory [28]. However, when dealing with real-world tasks, the number of agents involved tends to be large, rendering the application of multi-network approaches challenging in such large-scale multi-agent environments.

In recent advancements in communication methods, there has been a tendency to combine self-attention, which is considered a dynamic relational core. This can be observed in the TarGeted Multi-Agent Communication (TarMAC) [29], which employs explicit agent communication, and the Learning Attentional Communication for Multi-Agent Cooperation (ATOC) [30], which belongs to the category of implicit communication methods. ATOC's fundamental concept revolves around determining whether an agent needs to communicate with others and which agents to communicate with. These approaches all incorporate the attention mechanism to facilitate information screening. Building upon the insights gained from these advanced works, AGRCNet has devised a joint Communication Network that integrates the attention mechanism for modeling the relationships among agents. This integration aims to alleviate the computational burden and facilitate timely communication.

### 2.2 Multi-agent reinforcement learning (MARL) for traffic signal control (TSC)

Nowadays, many excellent works attempt to combine TSC tasks with RL technology, but only some works apply it to multi-agent environments. Zhang et al. [31] models the traffic control problem as a locally observable RL model. It is aimed at improving the effectiveness of a group of traffic conditions. They proposed an algorithm called cooperative important lenient double DQN (CIL-DDQN). Liu et al. [32] propose a distributed deep RL algorithm for the traffic light control problem, which consists of local learning and global consensus. This method combines convolutional neural networks (CNNs) and deep $Q$-network (DQN) [33] and is also tested in SUMO. Ge et al. [34] propose a multi-agent transfer RL method to enhance the MARL performance for TSC, termed as Multi-Agent Transfer Soft Actor-Critic with the multi-view encoder (MT-SAC). It is a multi-view state encoder and a transfer learning paradigm with guidance.

## 3 Preliminaries

### 3.1 Networked multi-agent reinforcement learning (MARL)

We consider a partially observable $N$-agent Markov decision processes (POMDP) [3] and assume that
communication among agents is available. It can be defined as a tuple $<N, S, O, A, R, \gamma, T, C>$. As shown in Fig. 1, At time step $t$, each agent $i \in N$ observes its own observation $o_{i}^{t} \in O$, which is a part of the global environment state $s^{t} \in S$, where $S$ is the environment state space. And selects action $a_{i}^{t} \in A$ and communication message $c_{i}^{t} \in$ $C$ based on its own observation $o_{i}^{t}$, where $A=\prod_{i=1}^{N} a_{i}$ is the joint action space. We assume that the message $c_{i}^{t}$ of agent $i$ is sent to all neighbors agents which GCN will filter out at each time step. The joint action $a^{t}=$ $\left(a_{1}^{t}, \cdots, a_{N}^{t}\right)$ yield the next environment state $s^{t+1}$ and rewards $r^{t} \in R$ according to the transition probability $T: S \times A \times S \rightarrow[0,1]$ and the reward function $R: S \times A \rightarrow R$, respectively. The goal of agent $i$ is to find the policy $\pi_{i}$ that maximizes its discounted return $R_{i}^{t}=\sum_{t^{\prime}=t}^{\infty} \gamma r_{i}^{t^{\prime}}$. Hence, the objective function of agent $i$ is defined as $J_{i}\left(\pi_{i}\right)=E_{\pi}\left[R_{i}^{t}\right]$, where $\pi=\left(\pi_{1}, \cdots, \pi_{N}\right)$ and $\gamma \in[0,1]$ are the joint policy and the discounting factor, respectively.

### 3.2 Graph neural networks (GNNs)

A graph is defined as $G=(V, E)$, as a set of nodes $V$ that are connected by a set of edges $E$. An edge exists between two nodes if they are connected. Each node $i \in V$ is represented by a vector of node feature, which is typically encoded into a hidden state $h_{i} \in R_{N h}$. Edges can include more detailed information about the nodes $i$ and $j$ that they connect in the form of a vector of edge features $e_{i j} \in R_{N e}$. Graph neural networks (GNNs) have revolutionized neural networks' performance on graph models. Since then, many other variants of GNNs have been proposed, including graph convolutional networks (GCN), graph attention

![](https://cdn.mathpix.com/cropped/94b6940f-05f4-47f2-9103-ab2287b8be54-04.jpg?height=674&width=826&top_left_y=1751&top_left_x=178)
Fig. 1 Multi-agent environment description

networks (GAT) and gated graph neural networks (GGNN) [35].

Recently, MARL began to design graph networks and modeling applications. For example, NerveNet [36] uses a graph representation of the body of a robot to learn to control policy for the robot using a GNNs; graph convolutional policy networks (GCPN) [37] uses graph representations of molecular structures to learn to generate agents' relationships; Other work [38] learns to predict the products of chemical reactions. In closely related work to ours, G2ANet [39] models the relationship among agents through a complete graph. It proposes a new game abstraction mechanism based on a two-stage attention network (soft attention and hard attention). It can indicate an interaction between two agents and the importance of interactions.

### 3.3 Attention mechanism

The attention mechanism is very famous and performs well in many applications [40], such as computer vision [41], distributed learning [42], and so forth [43]. The scale-dot attention is a well-known self-attention mechanism has the query layer $q(\cdot)$, key layer $k(\cdot)$ and value layer $v(\cdot)$, with the input $X=\left\{x_{1}, x_{2}, \cdots, x_{N}\right\}$, the similarity between input $x_{i}$ and $x_{j}$ can be obtained as follows,

$$
a_{i, j}=\frac{q\left(x_{i}\right) \cdot k\left(x_{j}\right)}{\sqrt{N}} * v\left(x_{j}\right)
$$

where $a_{n, m}$ stands for attention scores.

## 4 Proposed scheme

### 4.1 Problem definition

AGRCNet is based on the Actor-Critic framework and with a designed communication network. This paper mainly studies how the communication network solves the lack of multi-agent cooperation information caused by partially observable environments and large-scale agent aggregation graphs. The key idea behind the communication network of AGRCNet is that multiple agents determine the relationship weights with their neighbors through the GNNs network, to generate their communication messages. The Actor can generate joint actions by receiving messages containing observations and communication. The Critic calculates the $Q$ value by joint actions, observations, and communication messages.

```
Algorithm 1 Calculation process of AGRCNet
    Initialize replay buffer \(R\)
    Initialize Critic network, Actor network,
    Communication Network \(Q\left(s, a, c \mid \theta^{Q}\right)\),
    \(u\left(s, c \mid \theta^{u}\right), C\left(s \mid \theta^{C}\right)\) and their weights, \(\theta^{Q}\),
    \(\theta^{u}, \theta^{C}\)
    Initialize target Critic network, target Actor
    network, target Communication Network \(Q^{\prime}\),
    \(u^{\prime}, C^{\prime}\) and their weights, \(\theta^{Q^{\prime}}, \theta^{u^{\prime}}, \theta^{C^{\prime}}\)
    Initialize reward discount factor \(\gamma\), target net-
    work update parameters \(\tau\)
    for episode = 1 do
        Random initialization action \(a^{t}\) to explore;
        Get the global state \(s^{t}\);
        for \(t=1, T\) do
            for each agent \(i\) do
                Get communication message \(c_{i}^{t}=\)
    \(C\left(s_{i}^{t} \mid \theta^{C}\right)\)
                Select the execution action \(a_{i}^{t}=\)
    \(u\left(s_{i}^{t}, c_{i}^{t} \mid \theta^{u}\right)\)
                Get reward \(r_{i}^{t}\) and new state \(s^{t+1}\)
            end for
            Store \(\left\{s^{t},\left[a_{i}^{t}, r_{i}^{t}\right]_{i=1}^{N}, s^{t+1}, c^{t+1}\right\}\) to \(R\)
            From \(R\) pick up m Random sample
    \(\left\{s_{m}^{t},\left[a_{m, i}^{t}, r_{m, i}^{t}\right]_{i=1}^{N}, s_{m}^{t+1}, c_{m}^{t}\right\}\)
            Calculate \(c^{\prime}=C^{\prime}\left(s_{m}^{t+1} \mid \theta^{C^{\prime}}\right)\)
            \(y_{m, i} \leftarrow r_{m, i}+\gamma Q^{\prime}\left(s_{m}^{t+1}, u^{\prime}\left(s_{m}^{t+1}, c^{\prime} \mid \theta^{u^{\prime}}\right), c^{\prime} \mid \theta^{Q^{\prime}}\right) ;\)
            Calculating the loss function \(L=\)
    \(\sqrt{\frac{1}{N}} \sum_{i}\left(y_{i}-Q\left(s_{i}, c_{i}, a_{i} \mid \theta^{Q}\right)\right)^{2}\),
            Update Critic network
            Policy gradient update Actor network
    and Communication Network
            \(\nabla_{\theta^{u}} J \leftarrow \frac{1}{N} \sum_{i}\) inverting grad
    \(\left.(\omega) \nabla_{\theta^{u}} u\left(s, c \mid \theta^{u}\right)\right|_{s_{i}}\)
            \(\omega=\left.\nabla_{a} Q\left(s, a, c \mid \theta^{Q}\right)\right|_{s=s_{i}, a=u\left(s_{i}, c_{i}\right)}\)
            Update target network parameters:
            \(\theta^{c^{\prime}} \leftarrow \tau \theta^{c}+(1-\tau) \theta^{c^{\prime}}\)
            \(\theta^{Q^{\prime}} \leftarrow \tau \theta^{Q}+(1-\tau) \theta^{Q^{\prime}}\)
            \(\theta^{u^{\prime}} \leftarrow \tau \theta^{u}+(1-\tau) \theta^{u^{\prime}}\)
        end for
    end for
```

The Actor-Critic framework is composed of Actor network and Critic network. The Critic can see the potential reward of the state and guide the Actor to update every step. Specifically, the Actor-Critic framework combines deep Qnetwork (DQN) [33] and policy gradient method [44]. DQN (Critic) is used to calculate the $Q$ value and update at each step, but it can only solve low dimensional discrete action tasks and can't directly solve continuous action tasks. The policy gradient method (Actor) can solve the continuous action problem but can't update the policy in time. The Actor-Critic framework combines the above advantages and decomposes the RL algorithm into two parts, making the RL algorithm analysis and improvement more convenient.

Based on this framework, AGRCNet expands the algorithm flow of Deep Deterministic Policy Gradient (DDPG). DDPG [22] is a model-free deterministic policy gradient algorithm based on Actor-Critic. In DDPG, the Actor and the Critic are equipped with two neural networks, eval and target, which have the same structure but different update frequencies.

On the basis of the above double networks, we designed a joint communication network. The communication network uses the observations to generate the corresponding communication value. Input from the Actor and Critic network contains correspondence values. AGRCNet's three networks are aggregated to avoid the computational redundancy problem of all agents being equipped with different parameter networks. The overall algorithm is shown in Algorithm 1, and the model framework proposed in this paper is shown in Fig. 2.

To make our method easier to understand, we first introduce the communication network structure in section 4.2. The Actor and the Critic networks are presented in section 4.3. Among them, the design motivation and details are also discussed.

![](https://cdn.mathpix.com/cropped/94b6940f-05f4-47f2-9103-ab2287b8be54-05.jpg?height=1204&width=824&top_left_y=1219&top_left_x=1064)
Fig. 2 The framework of AGRCNet

### 4.2 Communication Network

### 4.2.1 The design motivation of the communication network

When a node is encoded as a latent vector, the spectral filter will consider the aggregate information from its adjacent nodes. Therefore, we use graph convolution to represent the communication among nodes. In this work, the environment is described as a graph. Each agent is regarded as a node, and the edges are defined by measuring the agents relationships. Agents can communicate with each other only when the behaviors of agents affect each other. That is, the corresponding nodes of agents are connected in the graph. As Fig. 3 shows, the current agent expands the perception domain after GCN learning. In communication networks, cooperative agents are regarded as a dynamic graph $G=(V, E)$, a GCN takes as input the feature matrix that summarizes the attributes of each agent $v_{i} \in V$ and outputs a node-level feature matrix.

Based on the inspiration of GAT, the relationships among agents can be learned by the soft attention mechanism. The edges connected among nodes can be represented by attention weight. These attention weights form an implicit coordinate graph illustrating the relationship and information of its adjacency matrix, $M \in R^{n \times n}$. We use self-attention to build coordination diagrams. The overall design of the communication network is affected by deep implicit coordination graph (DICG) [45]. The communication network comprises encoder, attention module, and graph convolution module, and its architecture is shown in Fig. 4. Next, we will introduce the communication network in detail from input to output.

### 4.2.2 The details of the communication network

The partial observation value $\left\{o_{i}\right\}_{i=1}^{N}$ of $N$ agents is the input of the communication network. The encoder outputs $N$ embedding vectors $\left\{h_{i}\right\}_{i=1}^{N}$, each with size $d$ :

$$
h_{i}=\operatorname{Encoder}\left(o_{i}\right) \text {, for } i=1,2, \ldots, N
$$

The Encoder is a simple linear transformation, which can also be changed according to the task's requirements. For

![](https://cdn.mathpix.com/cropped/94b6940f-05f4-47f2-9103-ab2287b8be54-06.jpg?height=193&width=826&top_left_y=2129&top_left_x=178)
Fig. 3 With the stacking of GCN layers, the current agents (black point) can expand the communication field, and the neighbor agents gradually establish contact (the blue points change to orange points after connecting)

A weight matrix $W \in R^{N \times N^{\prime}}$ is trained for all nodes. This weight matrix is the relationship between the input and output $N$ features and the output $N^{\prime}$ features. It's a common feature augment method. $[\cdot \| \cdot]$ concatenates the transformed features of vertex $i, j$.

$$
e_{i}=\left[W h_{i} \| W h_{j}\right], j \in N_{i}
$$

After that, the feature values are input into the attention module. Based on the GAT's attention inspiration, compute the attention weights from agent $i$ to $j$. The attention weight $\mu_{i j}$ is constantly revised according to the network update to learn the correct agents' relationship:

$$
\mu_{i j}=\frac{\exp \left(\operatorname{Attention}\left(e_{i}, e_{j}\right)\right)}{\sum_{n \in N_{i}} \exp \left(\operatorname{Attention}\left(e_{i}, e_{n}\right)\right)}
$$

The attention module is parameterized by $W^{i}, W^{j}$, which is a trainable $d \times d$ weight matrix. This attention mechanism is introduced into the graph structure through masked attention. Only the relationship among adjacent nodes $i$ of node $j$ is calculated. This way, even a large-scale multiagent environment can be anti-interference and robust.

$$
\begin{aligned}
& \operatorname{Attention}\left(e_{i}, e_{j}\right)=e_{j}^{T} W_{j}^{T} W^{i} e_{i} \\
& e_{i}^{\prime}(K)=\|_{k=1}^{K} \sigma\left(\sum_{j \in N_{i}} \mu_{i j}^{k} W^{k} e_{j}\right)
\end{aligned}
$$

We can also use the multi-head attention to consolidate the weight value as needed. Where $K$ is the number of heads of multi-head attention, and according to the calculated attention coefficient, the features are weighted and aggregated. $e^{\prime}{ }_{i}$ is the output, for each vertex $i$ new features (fusion of neighborhood information), $\sigma$ is the activation function.

The parameters of the attention module are shared among multiple agents. These calculated attention weights are based on the agent's node order forms an $N \times N$ positive real-valued adjacency matrix $M$, and $M_{i j}=\mu_{i j}$. The Soft-Max method [46] is applied to regularize the attention weights, $\sum_{j=1}^{n} \mu_{i j}=1$. Such a simple matrix can cover the relationships among multiple agents. Coupled with masked attention, it can reduce the redundant attention value and adapt properly to the environment of largescale agents. What's more, if the task has bandwidth limits on the communication between agents, the hard-attention mechanism can be added, that is, the edge of nodes that have too little influence on each other can be disconnected to reduce redundant communication behaviors.

![](https://cdn.mathpix.com/cropped/94b6940f-05f4-47f2-9103-ab2287b8be54-07.jpg?height=1206&width=1483&top_left_y=197&top_left_x=296)
Fig. 4 Communication network model. The order from input to output is from bottom to top

The relational information is then input into the graph convolution module. We denote the $C=\left[e_{1}^{\prime T} ; e_{2}^{\prime T} ; \ldots ; e_{n}^{\prime T}\right]$, and if before any graph convolution operations is $C^{(0)}$. With the soft adjacency matrix $M$ and the feature matrix $C^{(0)}$, it can learn the agents' information and relationships in real time and output the aggregated composite information tensor. Corresponding to the GCN layer in Fig. 4, the graph convolution layer is:

$$
C^{(l+1)}=\sigma\left(\tilde{D}^{-\frac{1}{2}} \tilde{M} \tilde{D}^{-\frac{1}{2}} C^{(l)} W_{c}^{(l)}\right)
$$

where $C^{(l)}$ is the feature matrix of convolution layer $l$. The elements of $M$ are positive, there is no need to add identity matrix for non-zero self-connection, and can set $\tilde{M}=M$. According to the needs of different environments, the adjacency matrix can also be a hard-coded matrix composed of $[0,1] . \tilde{D}$ is reduced to the identity matrix $I_{n}$, $\widetilde{D}_{i i}=\sum_{j=1}^{n} \tilde{M}_{i j}=\sum_{j=1}^{n} \mu_{i j}=1$, i.e. The $d \times d$ matrix $W_{c}^{(l)}$ is a trainable weight matrix associated with layer $l . \sigma$ is a nonlinear activation that can be selected according to the environment.

According to the above analysis, the formula of the convolution layer can be simplified as follows:

$$
C^{(l+1)}=\sigma\left(M H^{(l)} W_{c}^{(l)}\right)
$$

The above convolution operation can learn accurately after $m$ times, we set $m=2$ and mark in the upper right corner of $C . C^{(l+1)}$ is the final output communication value of our communication network containing neighbors' information. The convolution of GCN can expand the connection of agents with the superposition of graphs. After the attention mechanism is introduced, it is only related to adjacent nodes, that is, the nodes sharing edges, and there is no need to get the information of the whole graph. The training process can run even if the graph is completely unseen. Compared with the traditional MARL method of calculating each agent network, the algorithm complexity of using GCN is lower. Due to the operation mode of the vertex by vertex, attention can adapt well to the dynamic relationship even if the graph's structure is changed during the test. The proposed method's edge weight matrix $M$ can
be calculated without the attention mechanism according to the active graph settings of different environments and agents.

### 4.3 Actor network and Critic network

The Actor network structure, based on CommNet [20] will be introduced below, as shown in Fig. 5. The calculation order is from bottom to top. In this case, all agents (as a whole) are regarded as a large policy network. The feature input of each agent is mapped to the output of the corresponding agent's action weight, and they each occupy a subset of units. The input of the Actor network includes the current observation value $O$ and the communication value $C^{(l+1)}$ calculated by the communication network. The two are linearly combined into $H^{p}=\left(C^{(l+1)}, O\right)$.

The message value $z$ and feature vector $H^{p+1}$ are obtained by weighted average operation and mask. Cascade vector $H^{p}=\left\{H_{1}^{p}, H_{2}^{p}, \ldots, H_{N}^{p}\right\}$ and $z=\left\{z_{1}, z_{2}, \ldots, z_{N}\right\}$, defined as:

![](https://cdn.mathpix.com/cropped/94b6940f-05f4-47f2-9103-ab2287b8be54-08.jpg?height=1131&width=702&top_left_y=1258&top_left_x=238)
Fig. 5 The Actor network model, the calculation order is from bottom to top

$$
z_{i}=\frac{1}{N-1} Z \sum_{i^{\prime} \neq i} H_{i}^{p}
$$

$$
H_{i}^{p+1}=G R U\left(z_{i}, H_{i}^{p}\right)
$$

where $z_{i}$ is the message vector of $i$ th agent and $Z$ is a linear transformation matrix used to transform feature vectors into message tensors. The mask of message between the current agent $i$ and other agents $j$ is obtained by linear change. The mask will protect the current position of agent $i$, and the values of other positions will be nonlinear weighted.

After aggregate message operation, $Z_{i}$ and $H^{p}$ are input to GRU [47] module for information trade-off operation and discard redundant information. Finally, the Soft-Max [46] method is used to output discrete actions.

Then, the Critic network in this paper takes communication value, observation value and action as input, and three-layer full connection layer as composition, and outputs $Q$ value [48]. The above is the overall network architecture and calculation process of AGRCNet. The communication network analyzes the observed values and inputs them to the Actor and Critic network. This model focuses on the novel communication network, and the Actor and Critic networks make the basic algorithm based on DDPG. The three networks balance the input information and enhance the robustness of the overall training.

In order to enhance comprehension, we present a succinct summary of the method as follows: AGRCNet stands as an algorithm rooted in the Actor-Critic framework, enriched by a communication network. It effectively tackles the dearth of cooperative intelligence in scenarios characterized by partial observability and extensive agent aggregation graphs. Through GNNs, the communication network aptly determines the weights of inter-agent relationships, facilitating the generation of vital communication messages. Leveraging observations and communication, the Actor generates joint actions, while the Critic calculates Q-values by incorporating joint actions, observations, and communication messages.

## 5 Experiments

### 5.1 The baselines

We compare AGRCNet with the most relevant and bestperforming multi-agent control methods. The comparison baselines used in the experiments is as Table 1.

Table 1 Comparison algorithms
| Framework | Features | Details |
| :--- | :--- | :--- |
| Unified networks | G2ANet [39] | Employs graph neural networks (GNNs) with both soft and hard attention mechanisms for communication selection |
|  | CommNet [20] | Utilizes information sharing as a means of communication |
|  | BicNet [21] | Implements hidden layer communication with bidirectional RNN |
| Multiple networks | MADDPG [18] | Multi-agent reinforcement learning framework based on DDPG |
|  | MAAC [25] | Uses the attention mechanism to improve scalability in MADDPG |
|  | IC3Net [26] | Based on CommNet, the gate mechanism is used to control when to communicate with the agent |
|  | ATOC [30] | Added a grouping mechanism during the training process; different groups also communicated through shared collaborators |


### 5.2 TSC experiments

SUMO. Simulation of urban mobility, referred to as "SUMO" [17]. It is a traffic simulation software that can customize the road structure, connection, traffic lights, priority, number and speed of vehicles, etc.-designed to handle large networks. It allows multimodal transport simulation, including pedestrians, and is equipped with extensive tools for scene creation. It is mainly developed by employees of the Institute of transport systems of the German Aerospace Center. It is an open-source traffic system simulation software, which can realize the micro control of traffic flow. Each vehicle's operation route on the road can be planned separately. The environment introduces VISUM, Vissim, Shapefile, OSM, RoboCup, MATsim, OpenDRIVE, and XML-Descriptions, and the heuristic determines the missing values. The Simulation of Urban MObility (SUMO) environment can output the required information during the simulation. SUMO is open-source and widely adopted.

### 5.2.1 Agent design

Each agent representing an intersection includes multiple traffic signals, so adjacent phase conflicts will not occur.

### 5.2.2 States

In TSC road networks, each agent observes the number of vehicles $\operatorname{car}_{i}^{t}$ at intersection, the waiting time wait ${ }_{i}^{t}$, the queue length queue ${ }_{i}^{t}$ for each lane at time $t$. Let denotes the $o_{i}^{t}=\left\{\operatorname{Car}_{i}^{t}\right.$, Wait $_{i}^{t}$, Queue $\left._{i}^{t}\right\}, \quad s^{t}=\left\{\right.$ Car $^{t}$, Wait $^{t}$, Queue $\left.^{t}\right\}$. We collect these characterizes in $\Delta t$ :

$$
\operatorname{Car}_{i}^{t}=\sum_{t=0}^{\Delta t} \operatorname{car}_{i}^{t}
$$

$\operatorname{car}_{t}^{i}$ represents the car number of agent ${ }^{i}$ at time $t$. Similar to the $\operatorname{Car}_{t}^{i}$, Wait ${ }_{t}^{i}$, Queue ${ }_{t}^{i}$ is calculated severally.

### 5.2.3 Action space

Each agent can choose three different colors, green, yellow, or red at various intervals, and the behavior of the selected signal is treated as the action. AGRCNet generates both the appropriate phase $p$ of the traffic signals and its corresponding duration $d^{p}$.

The essential elements of the environment in the paper are shown in Fig. 6. Each road at a four-way intersection is bidirectional and contains four lanes. We only consider car traffic. The agent follows a collaborative flow process to avoid traffic flow conflicts, as shown in Fig. 7.

The action space comprises two hierarchical subspaces of traffic light phases and the associated phase durations. According to the greedy policy, each agent choices the max action value $a_{i}^{t}$ :

![](https://cdn.mathpix.com/cropped/94b6940f-05f4-47f2-9103-ab2287b8be54-09.jpg?height=788&width=818&top_left_y=1635&top_left_x=1071)
Fig. 6 A representation of a 4-way intersection

![](https://cdn.mathpix.com/cropped/94b6940f-05f4-47f2-9103-ab2287b8be54-10.jpg?height=719&width=824&top_left_y=200&top_left_x=180)
Fig. 7 The representation of a collaborative flow process

$$
a_{t}^{i}=\operatorname{argmax}\left(a_{i}^{p 1}, a_{i}^{p 2}, a_{i}^{p 3}, a_{i}^{p 4}\right)
$$

When the action is determined, the phase $p_{i}^{t}$ will be compared with the previous phase $p_{i}^{t-1}$ firstly, and if same as the previous one $p_{i}^{t-1}$, the phase will be executed continuously. If not, the traffic light will turn yellow and change to the next phase $p_{\text {next }}$, regarding the action.

$$
p_{i}^{t}=\left\{\begin{array}{c}
p_{i}^{t}, a_{i}^{t}=p_{i}^{t} \\
p_{\text {next }}, a_{i}^{t} \neq p_{i}^{t} .
\end{array}\right.
$$

### 5.2.4 Reward function

Our reward value is the delay of vehicles, and the following factors are considered comprehensively:

1. Number of vehicles per intersection. 2. Average waiting time of vehicle waiting. 3. Rate of flow at the intersection. 4. Average speed of vehicles when exiting the intersection. 5. Average speed of vehicles when arriving at the intersection.

With $l a \in L A$ represents lanes, we define the reward function as the negative sum of queuing vehicles at timestep $t$ stated as follows:

$$
r^{t}=-\sum_{l a=0}^{L A-1} \text { Queue }_{l a}=-\sum_{l a=0}^{L A-1} s^{t+1}(\text { Queue })
$$

### 5.2.5 Training

To make the training framework more complete, Pytorch is straightforward to set up and easily configured to work with a GPU. The training network parameters are shown in Table 2.

### 5.2.6 Simulation environment and experimental result

Since multi-networks methods such as MADDPG, MAAC and ATOC have huge costs in large-scale environments, they do not need to participate in this experiment.

## Experiment 1: 2 × 2 Intersections.

The first test is conducted on a simple junction, shown in Fig. 8. The junction is composed of 4 intersections. This experiment aims to observe the initial performance of all algorithms in a small-scale environment and to compare subsequent experiments to increase the agents quantity size. During the evaluation, an average of 65 vehicles were inserted in 12 min (720 steps per episode), 120,000 steps in total.

Table 3 shows the network's global cumulative delay and sum of queues length of the environment with 2 × 2 intersections. The BOLD data is the best comprehensive performance (large reward values and minor fitting oscillations). The Random method represents the performance of agents exploring without training using the MARL framework. In this simple simulation environment of four intersections, the fitting speed of all methods is almost the same. The final presentation effect will not have too much difference, improving efficiency compared with the random case. At the same time, we compared the performance of the two methods combining GAT (AGRCNet-GAT) and GCN (AGRCNet-GCN), respectively. We can see that the effect of AGRCNet-GAT is slightly better than that of the method combining AGRCNet-GCN.

## Experiment 2: 4 × 4 Intersections

The second test is shown in Fig. 9, which with 16 intersections, which displays a much higher complexity than the intersection presented in the previous section. During the evaluation, an average of 410 vehicles were inserted in 12 min (720 steps per episode), 120,000 steps in total.

Table 4 shows the network's global cumulative delay and sum of queues length of 4x4 intersections. When the number of controllable agents and the traffic volume

Table 2 Parameter setting
| Parameter | Value |
| :--- | :--- |
| Learning rate | 0.0001 |
| Discount factor | 0.95 |
| Soft update factor | 0.001 |
| Optimizer | Adam |
| Memory length | 50,000 |
| Sample size | 64 |


![](https://cdn.mathpix.com/cropped/94b6940f-05f4-47f2-9103-ab2287b8be54-11.jpg?height=758&width=818&top_left_y=200&top_left_x=182)
Fig. 8 Simulated environment of $2 \times 2$ intersections

Table 3 Cumulative delay and sum of queues on $2 \times 2$ intersections
| Controller | Cumulative delay[s] | Sum of queues [m] |
| :--- | :--- | :--- |
| Random | $5^{*} 10^{5}$ | $9 * 10^{3}$ |
| G2ANet | $3^{*} 10^{5} \pm 0.5^{*} 10^{5}$ | $6.5^{*} 10^{3} \pm 1^{*} 10^{3}$ |
| CommNet | $4^{*} 10^{5} \pm 1.3^{*} 10^{5}$ | $8.5^{*} 10^{3} \pm 0.3^{*} 10^{3}$ |
| BicNet | $4.5^{*} 10^{5} \pm 1^{*} 10^{5}$ | $7.5^{*} 10^{3} \pm 0.3^{*} 10^{3}$ |
| IC3Net | $3.8^{*} 10^{5} \pm 0.5^{*} 10^{5}$ | $6^{*} 10^{3} \pm 1^{*} 10^{3}$ |
| AGRCNet-GCN | $3.6^{*} 10^{5} \pm 0.5^{*} 10^{5}$ | $6.5^{*} 10^{3} \pm 0.5^{*} 10^{3}$ |
| AGRCNet-GAT | $3^{*} 10^{5} \pm 0.5^{*} 10^{5}$ | $6.5^{*} 10^{3} \pm 0.5^{*} 10^{3}$ |


![](https://cdn.mathpix.com/cropped/94b6940f-05f4-47f2-9103-ab2287b8be54-11.jpg?height=603&width=820&top_left_y=1665&top_left_x=180)
Fig. 9 Simulated environment of 4x4 intersections

increase, the performance of different methods begins to change. Among them, the performance of G2ANet combined with hard and soft attention and IC3Net with individualized rewards perform well, indicating that paying attention to the relationship among agents is more suitable for large-scale complex networks. As we expected, the performance of AGRCNet-GAT and AGRCNet-GCN is still outstanding, especially since AGRCNet-GAT has a minor delay and queue length. The result shows that analyzing large-scale agent environments with graph structure is helpful for the final training effect. Moreover, the attention mechanism has the possibility of improving the outcomes.

Experiment 3: Simulation of Nanjing Yangtze River Bridge

Taking part of the road network of Nanjing Yangtze River Bridge as a prototype, a TSC simulation system based on SUMO is designed. Figure 10 shows the overall road network view, respectively. The general setting of the environment is as follows: Traffic light junctions have 41 intersections, and an average of 830 vehicles are inserted for 6 min each, that is, 360 steps with a total of 120,000 steps.

Table 5 shows the network's sum of queues length. It can be seen that the AGRCNET-GAT method still performs best. CommNet and BicNet, with average communication allocation, perform poorly in the environment where the scale of the agents and the amount of information expand.

The reward curve during training in this simulator is shown in Fig. 11. In this scenario, the performance of G2ANet is not outstanding, which may be due to a large number of traffic lights and complex observations, making it difficult for the hard-attention in the method to backpropagate. As expected, our method achieves the best training performance. It can be seen from the convergence rate that AGRCNet can quickly adapt to the complex environment of the large-scale agents. Our method can quickly achieve smooth convergence in the training

Table 4 Cumulative delay and sum of queues on $4 \times 4$ intersections
| Controller | Cumulative delay [s] | Sum of queues [m] |
| :--- | :--- | :--- |
| Random | $2.1^{*} 10^{6}$ | $2.5 * 10^{4}$ |
| G2ANet | $1.3^{*} 10^{6} \pm 0.3^{*} 10^{6}$ | $2.4^{*} 10^{4} \pm 0.5^{*} 10^{4}$ |
| CommNet | $1.9^{*} 10^{6} \pm 1^{*} 10^{6}$ | $1.9^{*} 10^{4} \pm 1.3^{*} 10^{4}$ |
| BicNet | $1.8^{*} 10^{6} \pm 1^{*} 10^{6}$ | $2.4^{*} 10^{4} \pm 1^{*} 10^{4}$ |
| IC3Net | $1.3^{*} 10^{6} \pm 1.5^{*} 10^{6}$ | $2.2^{*} 10^{4} \pm 1^{*} 10^{4}$ |
| AGRCNet-GCN | $1.3^{*} 10^{6} \pm 0.1^{*} 10^{6}$ | $2.4^{*} 10^{4} \pm 0.2^{*} 10^{4}$ |
| AGRCNet-GAT | $1.2^{*} 10^{6} \pm 0.1^{*} 10^{6}$ | $2^{*} 10^{4} \pm 0.5^{*} 10^{4}$ |


![](https://cdn.mathpix.com/cropped/94b6940f-05f4-47f2-9103-ab2287b8be54-12.jpg?height=640&width=822&top_left_y=200&top_left_x=180)
Fig. 10 Simulated environment of Nanjing Yangtze River Bridge

Table 5 Sum of queues on Nanjing bridge simulation
| Controller | Sum of queues [m] |
| :--- | :--- |
| Random | $3.8 * 10^{3}$ |
| G2ANet | $2.9^{*} 10^{3} \pm 0.1^{*} 10^{3}$ |
| CommNet | $3.8^{*} 10^{3} \pm 0.2^{*} 10^{3}$ |
| BicNet | $3.4^{*} 10^{3} \pm 0.2^{*} 10^{3}$ |
| IC3Net | $2.8^{*} 10^{3} \pm 0.2^{*} 10^{3}$ |
| AGRCNet-GCN | $2.9^{*} 10^{3} \pm 0.1^{*} 10^{3}$ |
| AGRCNet-GAT | $2.8^{*} 10^{3} \pm 0.1^{*} 10^{3}$ |


process, which benefits from the graph network of the communication module, capturing the influence relationship of the updating agent in time. Compared with BicNet and CommNet, IC3Net and G2ANet show more robust test performance.

In this realistic simulator, there are many comparable actual traffic indicators. Table 6 shows the average value of the parameters from the average of 10 episodes of tests to each vehicle after all methods reach convergence, in which speed is the speed of the vehicle during its journey (m/s), and DepartDelay refers to the time the vehicle had to wait before it could start this journey (s), and TimeLoss is the time lost due to driving below the ideal speed (s). The comparison results in terms of all measures are relatively consistent. It can be seen from Table 6 that AGRCNet has excellent numerical performance in all aspects (indicated in bold, denoting the fastest Speed, least Departdelay, and minimum TimeLoss), which proves that its communication network does coordinate partially observable information so that all traffic signals are well considered. The test performance of the comparison algorithm after convergence is also quite good because they are new communication algorithms combined with an attention mechanism.

In this simulation environment, we mainly test the adaptability of our method to a large-scale agent environment and the utilization efficiency of observable data in complex parts. AGRCNet makes learning complex agent relationships easier and can achieve the best effect. In the research field of MARL, people are keen to generalize the algorithm in real problems, which is the ultimate goal of model research. In the actual application scenario of TSC, the exploration process of MARL algorithm [49] will cause safety problems and material waste in real society, so our model's training stage is carried out in the simulation to avoid the above problems. Although there is a particular gap between the simulator and the natural environment, we

![](https://cdn.mathpix.com/cropped/94b6940f-05f4-47f2-9103-ab2287b8be54-12.jpg?height=747&width=1708&top_left_y=1678&top_left_x=178)
Fig. 11 Training average reward curve of SUMO

Table 6 Compare other parameters
| Metrics | AGRCNet-GAT | IC3Net | G2ANet | CommNet | BicNet |
| :--- | :--- | :--- | :--- | :--- | :--- |
| Speed[m/s] | 18.07 | 18.023 | 17.73 | 17.91 | 17.82 |
| DepartDelay[s] | 0.51 | 0.54 | 0.52 | 0.54 | 0.53 |
| TimeLoss[s] | 29.62 | 30.20 | 29.97 | 29.88 | 30.83 |


try our best to achieve perfect simulation and effect, to facilitate repeated testing of MARL methods.

### 5.3 The settings and effects of dynamic scenes

Since the location and relationship of agents (traffic signals) controlled in SUMO's environment are almost fixed, to test the performance of AGRCNet in the environment of dynamic agent relationship, the following two abstract scenarios [18] are used. The following two environments randomly initial the location of agents at the beginning of each episode and combine their reward values. The relationship among the agents is not fixed. It is described in detail below. The renderings of the two scenes are shown in Fig. 12. The basic parameter settings of all methods are the same with SUMO, as shown in Table 2.

### 5.3.1 Predator-prey (PP)

The predator-prey environment is a standard multi-agent system task consisting of $N$ predators and fixed $M$ preys in a continuous state-action domain. We control the actions of predators and aim to capture as many preys as possible in a given time. When $X$ predators catch a prey simultaneously, the prey is captured, and all predators get shared reward $R_{1}$. Whenever all the preys are captured, the preys are respawned, and the shared reward value $R_{1}$ increases by one with one initial value to accelerate the capture speed for the given time. The initial positions of all predators are the same and randomly determined. Thus, the predators should learn not only how to capture preys but also how to spread out.

![](https://cdn.mathpix.com/cropped/94b6940f-05f4-47f2-9103-ab2287b8be54-13.jpg?height=468&width=826&top_left_y=1927&top_left_x=178)
Fig. 12 Render display of multi-agent particle experiment environment

The settings are as follows: 20,000 episodes are trained in the environment. Each episode contains 25 steps. The model was then trained until convergence, with 10 episodes randomly tested and the average reward recorded every 1000 steps (40 episodes). We set $N=5$ and $M=2$.

The average reward of the eight independent algorithms during the training period is shown in Fig. 13. It can be seen that after 20,000 episodes of training, AGRCNet is superior to all the comparison algorithms in average reward. The convergence here means that the agents can complete the task as soon as possible in a limited number of steps. Compared with MAAC, CommNet, BicNet and G2ANet, AGRCNet has a faster convergence rate in the training process in terms of convergence speed (the rising speed of average reward value in the training process). This is because AGRCNet does an excellent job in communication input processing. However, in the early stage of training, the convergence speed of AGRCNet is slower than CommNet, because the network structure of AGRCNet 's communication network with GAT is more complex, so in the early stage, it is slightly inferior to CommNet, which shared communication among agents. The reward value of AGRCNet after convergence is much higher than other algorithms. The reason is that the communication network can reasonably control the relationship among agents to minimize errors, that is, try not to collide anything. MADDPG, IC3Net and CommNet gradually converge to a level and perform well in the test results. The predator can quickly capture the prey without hesitation. The better performance of AGRCNet verifies that the model in this paper helps improve communication efficiency. AGRCNet has natural advantages for this kind of dynamic cooperative game process. The GAT part of the

![](https://cdn.mathpix.com/cropped/94b6940f-05f4-47f2-9103-ab2287b8be54-13.jpg?height=388&width=822&top_left_y=2034&top_left_x=1067)
Fig. 13 Training average reward curve in predator-prey

communication network can quickly infer the trend of neighbor agents.

### 5.3.2 Cooperation navigation (CN)

The goal of cooperative navigation is for $N$ agents to cover $L$ landmarks while avoiding collisions among the agents. They assigned a specific landmark to cover to each agent (i.e., each agent should cover a landmark of the same color in Fig. 12(b)). The agent receives a shared reward $R_{1}$ which is the sum of the distance among each agent and the corresponding landmark at each time step and success reward $N^{\prime} \times R_{2}$ where $N^{\prime}$ is the number of the covered landmark. Agents who collide with other agents receive a negative reward $R_{3}$. We simulated the environment with $N=L=3, R_{1}=1 / 3, R_{2}=1$ and $R_{3}=-5$. In this environment, we trained 10,000 episodes in the simple and the hard modes, and finally got the convergence results. The setting of simple mode is $N=2$ and $L=3$. Unlike the simple mode, the number of agents and landmarks in the hard mode increases with $N=4$ and $L=5$. In addition to the above settings, the steps and the related stages of evaluation reward in one episode of test settings are consistent with the predator environment. To support discrete communication messages, this paper uses Gumbel Soft-Max [50] estimator.

Figure 14 shows the average reward values of the simple and the hard modes tests in cooperative navigation after training convergence. In the simple mode, most methods perform well, which indicates that the environment with a small number of agents does not have strict requirements on the algorithm. In the simple mode, in addition to AGRCNet, the performance of CommNet, IC3Net, and G2ANet using an aggregate communication network is also very good, which means that in an environment with communication features, the method with explicit communication behavior can better adapt to its task. As seen in the hard mode on the right, AGRCNet's reward result is still slightly higher than other algorithms. BicNet is lower than other algorithms, which shows that training a largescale agent environment increases the difficulty. CommNet

![](https://cdn.mathpix.com/cropped/94b6940f-05f4-47f2-9103-ab2287b8be54-14.jpg?height=399&width=822&top_left_y=2022&top_left_x=180)
Fig. 14 Training average reward curve in cooperative navigation

and IC3Net have a unified communication network and better performance retention ability. Still, their effectiveness is not as good as AGRCNet, which focuses on realtime relationships between agents.

The number of training times required for each algorithm to achieve convergence is shown in Table 7. The convergence means that the agent can complete the task in limited steps. It can be seen that the performance of AGRCNet is better than other comparative algorithms. The training rate of MADDPG decreases with the increase of $N$ and $L$. This paper analyzes this because each agent in MADDPG has a network, which requires more calculation and communication steps. Therefore, when the number of agents is large, the unified strategy network calculation is more conducive to improving the training efficiency.

## 6 Conclusion

This paper proposes a new MARL framework for multiagent cooperation in a large-scale environment. The communication network composed of graph and attention is conducive to the scalability of the MARL algorithm. It mainly aims at communication behavior among agents, using GNNs for relationship modeling, and an attention mechanism to reduce redundant information. With AGRCNet, the agents's communication range is enlarged based on the analysis of partial observations, and complex interaction among the agents is considered. AGRCNet has been proven to implement satisfactory policies and adapt to various environments. For example, in the virtual environment SUMO, dozens of agents can be coordinated simultaneously, and the cooperative relationship can be updated in real time in the dynamic game environment. However, our approach also has limitations. The end-toend network model does reduce unnecessary consumption, but it still needs to consider the communication bandwidth limitations in real environments, such as drone formation, whereas complex interactive environments require higher

Table 7 The number of average convergent training episodes
| Cooperative navigation (avg.episodes) |  |  |
| :--- | :--- | :--- |
| Mode | Simple | Hard |
| MADDPG [18] | $2.5 \mathrm{k} \pm 0.01 \mathrm{k}$ | 5.5k ± 0.02k |
| CommNet [20] | 3k ± 0.02k | 3.6k ± 0.03k |
| BicNet [21] | 3.2k ±0.03k | 4k ± 0.06k |
| G2ANet [39] | 2.8k ± 0.06k | 3.5k ± 0.02k |
| IC3Net [26] | $2.7 \mathrm{k} \pm 0.03 \mathrm{k}$ | 3.3k ± 0.03k |
| AGRCNet | 2.3k ± 0.05k | 3k ± 0.04k |


communication functions. In the future work, we will improve our method to adapt to the heterogeneous agent environment facing complex tasks, such as tasks that require role division. We can better use the mapping relationship between multi-agent system and graph to analyze information such as node attributes for various optimization. We are also working to implement our framework in practical applications such as automatic vehicle control.

Acknowledgements This work is supported in part by National Key Research and Development Program of China (International Technology Cooperation Project No. 2021YFE014400). This work is also supported in part by the National Natural Science Foundation of China (No. 62102187, No. 42175194). This work is also supported in part by Jiangsu Provincial Graduate Research and Practical Innovation Program (No. KYCX23_1358). The authors have not disclosed any funding.

Author contributions All authors contributed to the study conception and design. Material preparation, data collection and analysis were performed by KP, TM and HR, YQ. The first draft of the manuscript was written by KP and all authors commented on previous versions of the manuscript. All authors read and approved the final manuscript.

Data availability Enquiries about data availability should be directed to the authors.

## Declarations

Conflict of interest The authors declare that they have no conflict of interest.

Ethical approval The authors approve that the research presented in this paper is conducted following the principles of ethical and professional conduct.

Consent to participate Not applicable.
Consent for publication Not applicable.

## References

1. Fan Z, Huang D, Xu K et al (2022) Comparative analysis of rail transit braking digital command control strategies based on neural network. Neural Comput Appl 1-13
2. Tsai CW, Teng TC, Liao JT et al (2021) An effective hybridheuristic algorithm for urban traffic light scheduling. Neural Comput Appl 33(24):17,535-17,549
3. Suau M, He J, Congeduti E et al (2022) Influence-aware memory architectures for deep reinforcement learning in pomdps. Neural Comput Appl 1-17
4. Li M, Cai Z, Zhao J et al (2022) Disturbance rejection and high dynamic quadrotor control based on reinforcement learning and supervised learning. Neural Comput Appl 1-21
5. Jia J, Yu R, Du Z et al (2022) Distributed localization for iot with multi-agent reinforcement learning. Neural Comput Appl 34(9):7227-7240
6. Cui Y, Liu X (2022) Adaptive consensus tracking control of strict-feedback nonlinear multi-agent systems with unknown dynamic leader. Neural Comput Appl 34(8):6215-6226
7. Fang Y, Chen P et al (2022) Hint: harnessing the wisdom of crowds for handling multi-phase tasks. Neural Comput Appl 1-23
8. Gronauer S, Diepold K (2022) Multi-agent deep reinforcement learning: a survey. Artif Intell Rev 1-49
9. Mishra S, Arora A (2022) A huber reward function-driven deep reinforcement learning solution for cart-pole balancing problem. Neural Comput Appl 1-18
10. Liu W, Liu S, Cao J et al (2021) Learning communication for cooperation in dynamic agent-number environment. IEEE/ASME Trans Mechatron
11. Ceren R, He K, Doshi P et al (2021) Palo bounds for reinforcement learning in partially observable stochastic games. Neurocomputing 420:36-56
12. Qiu S, Yang Z, Ye J et al (2021) On finite-time convergence of actor-critic algorithm. IEEE J Sel Areas Inf Theory 2(2):652-664
13. Ye Y, Ji S (2021) Sparse graph attention networks. IEEE Trans Knowl Data Eng
14. Chen Z, Xu J, Peng T, et al (2021) Graph convolutional networkbased method for fault diagnosis using a hybrid of measurement and prior knowledge. IEEE Trans Cybern
15. Jiang S, Huang Y, Jafari M, et al (2021) A distributed multi-agent reinforcement learning with graph decomposition approach for large-scale adaptive traffic signal control. IEEE Trans Intell Transp Syst
16. Li J, Ma H, Zhang Z et al (2021) Spatio-temporal graph dualattention network for multi-agent prediction and tracking. IEEE Trans Intell Transp Syst
17. Lopez PA, Behrisch M, Bieker-Walz L et al (2018) Microscopic traffic simulation using sumo. In: 2018 21st International conference on intelligent transportation systems (ITSC). IEEE, pp 2575-2582
18. Lowe R, Wu Y, Tamar A et al (2017) Multi-agent actor-critic for mixed cooperative-competitive environments. Adv Neural Inf Process Syst 30:6379-6390
19. Oroojlooy A, Hajinezhad D (2022) A review of cooperative multi-agent deep reinforcement learning. Appl Intell pp 1-46
20. Sukhbaatar S, Fergus R et al (2016) Learning multiagent communication with backpropagation. Adv Neural Inf Process Syst 29:2244-2252
21. Peng P, Wen Y, Yang Y et al (2017) Multiagent bidirectionallycoordinated nets: emergence of human-level coordination in learning to play starcraft combat games. arXiv preprint arXiv: 1703.10069
22. Yu Z, Tan P, Sun Q et al (2021) Longitudinal wind field prediction based on ddpg. Neural Comput Appl 1-13
23. Khan MA, Ullah I, Kumar N et al (2021) An efficient and secure certificate-based access control and key agreement scheme for flying ad-hoc networks. IEEE Trans Veh Technol 70(5):4839-4851
24. Kim D, Moon S, Hostallero D et al (2019) Learning to schedule communication in multi-agent reinforcement learning. arXiv preprint arXiv:1902.01554
25. Iqbal S, Sha F (2019) Actor-attention-critic for multi-agent reinforcement learning. In: International conference on machine learning. PMLR, pp 2961-2970
26. Singh A, Jain T, Sukhbaatar S (2018) Learning when to communicate at scale in multiagent cooperative and competitive tasks. In: International conference on learning representations
27. Kim D, Moon S, Hostallero D et al (2018) Learning to schedule communication in multi-agent reinforcement learning. In: International conference on learning representations
28. Pesce E, Montana G (2020) Improving coordination in smallscale multi-agent deep reinforcement learning through memorydriven communication. Mach Learn 1-21

29. Das A, Gervet T, Romoff J et al (2019) Tarmac: targeted multiagent communication. In: International conference on machine learning. PMLR, pp 1538-1546
30. Jiang J, Lu Z (2018) Learning attentional communication for multi-agent cooperation. arXiv preprint arXiv:1805.07733
31. Zhang C, Jin S, Xue W et al (2021) Independent reinforcement learning for weakly cooperative multiagent traffic control problem. IEEE Trans Veh Technol
32. Liu B, Ding Z (2022) A distributed deep reinforcement learning method for traffic light control. Neurocomputing 490:390-399
33. Carta S, Ferreira A, Podda AS et al (2021) Multi-dqn: an ensemble of deep q-learning agents for stock market forecasting. Expert Syst Appl 164(113):820
34. Ge H, Gao D, Sun L et al (2021) Multi-agent transfer reinforcement learning with multi-view encoder for adaptive traffic signal control. IEEE Trans Intell Transp Syst
35. Chen YH, Huang L, Wang CD et al (2021) Hybrid-order gated graph neural network for session-based recommendation. IEEE Trans Ind Inform
36. Wang T, Liao R, Ba J et al (2018) Nervenet: learning structured policy with graph neural networks. In: International conference on learning representations
37. You J, Liu B, Ying R et al (2018) Graph convolutional policy network for goal-directed molecular graph generation. In: Proceedings of the 32nd international conference on neural information processing systems, pp 6412-6422
38. Guan Y, Coley CW, Wu H et al (2021) Regio-selectivity prediction with a machine-learned reaction representation and onthe-fly quantum mechanical descriptors. Chem Sci 12(6):2198-2208
39. Liu Y, Wang W, Hu Y, et al (2020) Multi-agent game abstraction via graph attention neural network. In: Proceedings of the AAAI conference on artificial intelligence, pp 7211-7218
40. Yin P, Ji D, Yan H et al (2022) Multimodal deep collaborative filtering recommendation based on dual attention. Neural Comput Appl 1-14
41. Chandaliya PK, Nain N (2022) Aw-gan: face aging and rejuvenation using attention with wavelet gan. Neural Comput Appl 1-15
42. Nikolaidis S, Refanidis I (2022) Consolidating incentivization in distributed neural network training via decentralized autonomous organization. Neural Comput Appl 1-15
43. Girihagama L, Naveed Khaliq M, Lamontagne P et al (2022) Streamflow modelling and forecasting for canadian watersheds using 1stm networks with attention mechanism. Neural Comput Appl 1-21
44. Liu Y, Zhang K, Basar T et al (2020) An improved analysis of (variance-reduced) policy gradient and natural policy gradient methods. In: NeurIPS
45. Li S, Gupta JK, Morales P, et al (2021) Deep implicit coordination graphs for multi-agent reinforcement learning. In: Proceedings of the 20th international conference on autonomous agents and multiagent systems, pp 764-772
46. Vo DM, Nguyen DM, Lee SW (2021) Deep softmax collaborative representation for robust degraded face recognition. Eng Appl Artif Intell 97(104):052
47. Chen J, Feng X, Jiang L et al (2021) State of charge estimation of lithium-ion battery using denoising autoencoder and gated recurrent unit recurrent neural network. Energy 227(120):451
48. Huang HY, Kim KT, Youn HY (2021) Determining node duty cycle using q-learning and linear regression for wsn. Front Comput Sci 15(1):1-7
49. Wang M, Wu L, Li J, et al (2021) Traffic signal control with reinforcement learning based on region-aware cooperative strategy. IEEE Trans Intell Transp Syst
50. Strypsteen T, Bertrand A (2021) End-to-end learnable eeg channel selection for deep neural networks with gumbel-softmax. J Neural Eng

Publisher's Note Springer Nature remains neutral with regard to jurisdictional claims in published maps and institutional affiliations.

Springer Nature or its licensor (e.g. a society or other partner) holds exclusive rights to this article under a publishing agreement with the author(s) or other rightsholder(s); author self-archiving of the accepted manuscript version of this article is solely governed by the terms of such publishing agreement and applicable law.


[^0]:    Kexing Peng
    20211155004@nuist.edu.cn
    ${ }^{1}$ School of Software, Nanjing University of Information Science \& Technology, Nanjing 210-044, Jiangsu, China
    ${ }^{2}$ School of Computer Science, Nanjing University of Information Science \& Technology, Nanjing 210-044, Jiangsu, China
    ${ }^{3}$ School of Artificial Intelligence, Nanjing University of Information Science and Technology, Nanjing, China
    ${ }^{4}$ School of Software, Xinjiang University, Ürümqi 830-008, Xinjiang, China
