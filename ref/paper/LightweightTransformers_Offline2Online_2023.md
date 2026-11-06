# Traffic Signal Control Using Lightweight Transformers: An Offline-to-Online RL Approach 

Xingshuai Huang, Di Wu, and Benoit Boulet<br>Department of Electrical and Computer Engineering McGill University


#### Abstract

Efficient traffic signal control is critical for reducing traffic congestion and improving overall transportation efficiency. The dynamic nature of traffic flow has prompted researchers to explore Reinforcement Learning (RL) for traffic signal control (TSC). Compared with traditional methods, RL-based solutions have shown preferable performance. However, the application of RL-based traffic signal controllers in the real world is limited by the low sample efficiency and high computational requirements of these solutions. In this work, we propose DTLight, a simple yet powerful lightweight Decision Transformer-based TSC method that can learn policy from easily accessible offline datasets. DTLight novelly leverages knowledge distillation to learn a lightweight controller from a well-trained larger teacher model to reduce implementation computation. Additionally, it integrates adapter modules to mitigate the expenses associated with fine-tuning, which makes DTLight practical for online adaptation with minimal computation and only a few fine-tuning steps during real deployment. Moreover, DTLight is further enhanced to be more applicable to real-world TSC problems. Extensive experiments on synthetic and real-world scenarios show that DT-Light pre-trained purely on offline datasets can outperform state-of-the-art online RL-based methods in most scenarios. Experiment results also show that online fine-tuning further improves the performance of DTLight by up to 42.6\% over the best online RL baseline methods. In this work, we also introduce $D$ atasets specifically designed for TSC with offline $R L$ (referred to as DTRL). Our datasets and code are publicly available ${ }^{1}$.


## Introduction

Traffic congestion has led to significant negative impacts on Urban areas, resulting in adverse economic and environmental consequences, such as increased travel time, fuel consumption, and air pollution (Yang 2023). This issue is expected to get worse as the global population continues to grow, leading to greater demand for transportation. Traffic signal control is a promising solution that requires minimal infrastructure reconstruction to manage traffic flow and reduce congestion. However, conventional TSC techniques, such as fixed-time (Roess, Prassas, and McShane 2004; Ault and Sharon 2021) and rule-based (Varaiya 2013; Xu et al. 2022) controllers, rely on preset timings or pre-defined rules,

[^0] making them incapable of handling dynamic traffic circumstances. Reinforcement learning (Sutton and Barto 2018) allows controllers to adapt the decisions based on the environment states, making it a potent data-driven solution.

Researchers have proposed numerous RL-based TSC approaches (Ault and Sharon 2021; Zhu et al. 2023a; Yang 2023; Qiao, Ke, and Wang 2023; Zhu et al. 2023b). Studies include the design of Markov decision processes (MDP) for TSC (Wu et al. 2021; Zhang et al. 2022), collaborative control of traffic signals (Jiang et al. 2022; Yang 2023; Qiao, Ke, and Wang 2023), and more (Jiang et al. 2021; Du et al. 2023). In general, reinforcement learning-based methods have shown better performance over conventional fixedtime and rule-based methods. However, these RL-based controllers rely heavily on interactions with the environment and require significant amounts of training data, rendering them unsuitable for on-device computation. Researchers have attempted to address such sample efficiency issues by adopting meta-learning (Zang et al. 2020; Zhu et al. 2023a) or multi-task learning (Zhu et al. 2022). This involves pretraining a well-initialized or well-generalized controller on source tasks and deploying the controller to target tasks with zero or few training steps. Model-based RL, which learns the dynamics model of the environment and generates imaginary training data for policy learning, is also adopted to improve sample efficiency (Huang et al. 2021; Devailly, Larocque, and Charlin 2022).

Although these methods can help improve sample efficiency, they remain challenging for real-world applications since the undertrained controller at the early training or pre-training phase may cause serious congestion. Offline RL (Prudencio, Maximo, and Colombini 2023), which learns policy on historical offline datasets and requires no interaction with the environment during pre-training, has proven to be a promising technique for solving real-world problems, e.g., automated driving (Diehl et al. 2023), and robotics (Gürtler et al. 2023). Offline RL has also achieved primary success in TSC (Dai et al. 2021; Kunjir and Chawla 2022) while limited to single-intersection control and failing to match the performance of online RL-based methods.

Decision Transformer (DT) (Chen et al. 2021), an offline RL method that formulates policy learning as a sequence modeling problem and employs Transformers to solve it, exhibits superior performance on several offline RL

![](https://cdn.mathpix.com/cropped/504d5311-f327-483e-bcee-0fe82a060e76-2.jpg?height=500&width=545&top_left_y=183&top_left_x=328)
Figure 1: The standard signalized intersection with 12 incoming lanes. 8 different phases are shown on the top right.

tasks. Given that traffic signal control involves understanding the patterns in the flow of traffic over time and can be naturally considered a sequence modeling problem, in this work, we leverage DT to solve TSC issues in both singleand multi-intersection TSC scenarios. We introduce a novel lightweight DT-based algorithm, named DTLight. Specifically, we first build offline datasets on eight TSC scenarios using both a conventional and an RL-based TSC method. To reduce the model size of DTLight and make it applicable, we pre-train a teacher DTLight in large size and use the knowledge distillation technique (Sanh et al. 2019) to learn a smaller-sized student DTLight that retains comparable abilities. To make DTLight adaptable online, we introduce a COMPACTER++ adapter module (Karimi Mahabadi, Henderson, and Ruder 2021) to each layer of the Transformer structure of DTLight. This implies that we only need to update the adapter module during online adaptation, thus avoiding full fine-tuning of the entire model. Further enhancements are applied to make DTLight aligned with realworld TSC settings.

We summarize the contributions of this work: (i) We create DTRL, the first publicly available TSC offline datasets on eight TSC scenarios, including both real-world and synthetic scenarios with single and multiple intersections; (ii) To the best of our knowledge, this is the first attempt to employ offline-to-online reinforcement learning in addressing both single and multiple signalized intersections. Specifically, we propose DTLight, a novel lightweight traffic signal controller based on Decision Transformer. By adopting knowledge distillation, we reduce the model size of the pretrained model for feasible on-device computation. Additionally, we employ adapter modules for online adaptation extending beyond transfer learning. Our DTLight is further enhanced to be more applicable to real-world TSC problems; (iii) Simple yet powerful, DTLight exhibits high sample efficiency, low on-device computation cost, and significantly improved performance over both conventional and offline/online RL-based TSC methods through rigorous experiments. Our datasets and code are openly available.

## Related Work

Reinforcement Learning-Based Traffic Signal Control. The traffic signal control problem can be formulated as a Markov decision process and solved with reinforcement learning. Prior works have delved into the state representation and reward function of TSC. For instance, AdvancedXLight (Zhang et al. 2022) proposes an advanced traffic state to combine efficient pressure (Chen and Wei 2020) with running vehicles. In addition to controlling each signalized intersection with a separate controller, researchers tried to consider multiple intersections in a network as a fully cooperative system and solve it with multi-agent RL algorithms. RESCO (Ault and Sharon 2021) introduces an RL benchmark for both single- and multi-intersection TSC. MABRL (Zhu et al. 2023b) employs a broad network to handle global information and devise a dynamic interaction mechanism to facilitate coordination between agents. Some researchers focus on solving different TSC scenarios with a well-initialized or well-generalized controller. MetaVIM (Zhu et al. 2023a) and MTLight (Zhu et al. 2022) respectively propose meta-learning and multi-task learning pipelines. Offline RL has also been studied in TSC. Kunjir and Chawla (2022) applies a model-based offline RL algorithm DAC-MDP to solve a single roundabout control scenario.

Transformers in Reinforcement Learning. The Transformer architecture (Vaswani et al. 2017) has shown success in a variety of supervised learning tasks in recent years due to its strong sequence modeling capability (Li et al. 2023). Applying Transformer to RL has also attracted the attention of some researchers. Transformer architecture is adopted for representation learning to model local per-timestep sequences (Tang and Ha 2021) and temporal sequences (Melo 2022). Additionally, Transformers form the backbone of the world model in some model-based RL algorithms. IRIS (Micheli, Alonso, and Fleuret 2023) learns the world model with a Transformer backbone via autoregressive learning and achieves state-of-the-art performance on the Atari 100k games. Recently, some works treat learning a policy in RL as a sequence modeling problem. Decision Transformer (Chen et al. 2021) exploits Transformer as a sequential decisionmaking model to solve offline RL and achieves comparable performance as conventional offline RL methods. Online DT (ODT) (Zheng, Zhang, and Grover 2022) further enhances the online performance of DT by fine-tuning a model pretrained offline.

## Preliminaries

Traffic Signal Control Problem
To optimize traffic flow and improve safety, traffic signal controllers should accurately capture the characteristics of each intersection, including approaches, lanes, traffic flow, and phases, as shown in Figure 1.

Approaches and Lanes. An approach is a section of a road with one or more lanes that leads to a junction. Various lane kinds correspond to various vehicle movements, including left turn, right turn, and through movement.

![](https://cdn.mathpix.com/cropped/504d5311-f327-483e-bcee-0fe82a060e76-3.jpg?height=452&width=1586&top_left_y=181&top_left_x=269)
Figure 2: Model structure of DTLight. Left: DTLight takes in recent context and outputs actions. Middle: We add adapter modules only after each feed-forward layer. Right: The COMPACTER++ adapter module consists of low-rank parameterized hypercomplex multiplication (LPHM) down and up projection layers, and a nonlinearity function.

Traffic Flow. The movement of vehicles through an intersection or a road network is referred to as traffic flow in the context of TSC. TSC aims to control traffic flow for effective and secure vehicle movement.

Phases. A phase is a grouping of various traffic lights that are activated simultaneously in various lanes, regulating the orderly passage of vehicles at the intersection and avoiding collisions. There are eight distinct phases in this particular crossing, as shown in Figure1. Since it typically only imposes minor restrictions, the right-hand turn is not included in every phase.

## Offline Reinforcement Learning and Decision Transformer

Reinforcement learning aims to solve Markov Decision Process described by the tuple ( $\mathcal{S}, \mathcal{A}, \mathcal{P}, \mathcal{R}, \gamma$ ) (Sutton and Barto 2018). The MDP tuple consists of state $s \in \mathcal{S}$, action $a \in \mathcal{A}$, state transition $\mathcal{P}\left(s^{\prime} \mid s, a\right)$, reward function $r=\mathcal{R}(s, a)$, and discount factor $\gamma$ (Noaeen et al. 2022). The objective of reinforcement learning is to learn a policy $\pi$ that maximizes the expected future discounted return $E_{\pi}\left[\sum_{t=0}^{\infty} \gamma^{t} \mathcal{R}\left(s_{t}, a_{t}\right)\right]$, where $s_{t}$ and $a_{t}$ represent state and action at time $t$, respectively. Offline RL aims to learn a policy without interactions with the environment but purely from limited historical experience, i.e., an offline dataset typically composed of tuples of the form $\left(s, a, r, s^{\prime}\right)$ and additional information. While offline RL can be more costeffective and safer, it is more difficult as it avoids real-world experimentation and is unable to receive any feedback.

Decision Transformer (Chen et al. 2021) leverages the Transformer architecture (Vaswani et al. 2017), specifically Generative Pre-trained Transformer (GPT)-like architecture (Radford et al. 2018, 2019), to solve offline RL problems by autoregressive modeling trajectories. DT generates action autoregressively given the recent context, a $K$-step subtrajectory $\tau$ including 3 types of tokens: states, return-to-go (RTG) $\hat{g}_{t}=\sum_{t^{\prime}=t}^{T} r_{t^{\prime}}$, and actions (Chen et al. 2021).

$$
\tau=\left(s_{t-K+1}, a_{t-K+1}, \hat{g}_{t-K+1}, \ldots, s_{t}, a_{t}, \hat{g}_{t}\right) .
$$

Equivalently, DT learns a deterministic policy $\pi\left(a_{t} \mid \mathbf{s}_{-K, t}, \hat{\mathbf{g}}_{-K, t}\right)$, where $\mathbf{s}_{-K, t}$ and $\hat{\mathbf{g}}_{-K, t}$ denote the latest $K$-step states and RTG, respectively. Note that the latest actions are generated autoregressively and fed into the policy when predicting the next action; hence, they are omitted in the policy.

## Methodology

In this section, we first define the Markov Decision Process formulation of traffic signal control. Then we introduce the structure of the DTLight base model, followed by knowledge distillation and online fine-tuning. Subsequently, we present how to extend the proposed solution to multi-agent settings and summarize the implementation details. Algorithm 1 illustrates the three main learning processes of DT-Light: pre-training a teacher DTLight base model, knowledge distillation which learns a smaller-size student DT-Light model, and online fine-tuning by merely updating the adapter modules. The model architecture of DTLight is depicted in Figure 2.

## Markov Decision Process Formulation

We formulate TSC as an MDP and the state, action, and reward function are defined as follows.

State. For the DTLight agent, its state includes the queue length, number of approaching vehicles, and accumulated waiting time of stopped vehicles at the corresponding signalized intersection.

Action. Typically, the choice of the phase for an intersection at the next time step is defined as the action $a_{t}$, which controls the vehicle movement (Ault and Sharon 2021).

Reward. We adopt the commonly-used pressure $p$ (Chen and Wei 2020) as the reward function, i.e., $r=-p$. Specifically, pressure $p_{t}$ is the difference between the sum of queue lengths of all entering lanes and those of exiting lanes at a signalized intersection at time step $t$. It is easy to implement and is relevant to boosting traffic efficiency (Ault and Sharon 2021).

## DTLight Base Model

Given traffic's sequential and time-dependent nature, understanding temporal relationships is critical for efficient signal

```
Algorithm 1 DTLight for Traffic Signal Control
Require: offline dataset \(D_{\text {of fline }}\), number of teacher train-
    ing iterations \(J\), distillation iterations \(M\), and online
    fine-tuning iterations \(W\)
    Pre-training Teacher Policy \(\pi_{\theta_{t}}\) :
    Initialize \(\pi_{\theta_{t}}\)
    for \(j\) in \(J\) do
        Sample \(X\) batches of sub-trajectories from \(D_{\text {of fline }}\)
        for each batch of sub-trajectories \(\{(\mathbf{s}, \mathbf{a}, \hat{\mathbf{g}})\}\) do
            Update \(\theta_{t}\) by minimizing \(L_{d t}\left(\theta_{t}\right)\) based on
            \(\{(\mathbf{s}, \mathbf{a}, \hat{\mathbf{g}})\}\)
        end for
    end for
    Knowledge Distillation:
    Initialize student policy \(\pi_{\theta_{s}}\)
    for \(m\) in \(M\) do
        Sample \(Y\) batches of sub-trajectories from \(D_{\text {of fline }}\)
        for each batch of sub-trajectories \(\{(\mathbf{s}, \mathbf{a}, \hat{\mathbf{g}})\}\) do
            Update \(\theta_{s}\) by minimizing \(L\left(\theta_{s}\right)\) based on \(\pi_{\theta_{t}}\)
            and \(\{(\mathbf{s}, \mathbf{a}, \hat{\mathbf{g}})\}\)
        end for
    end for
    Online Fine-tuning:
    Online dataset \(D_{\text {online }} \leftarrow\) top \(C\) trajectories in \(D_{\text {of fline }}\)
    for \(w\) in \(W\) do
        Rollout trajectory \(\tau\) from the environment using pol-
        icy \(\pi_{\theta_{s}}\)
        \(D_{\text {online }} \leftarrow\left\{D_{\text {online }} \backslash\{\right.\) min-return trajectory \(\left.\}\right\} \bigcup\{\tau\}\)
        Label \(\hat{g}\) of \(\tau\) using true rewards
        Sample \(Z\) batches of sub-trajectories from \(D_{\text {online }}\)
        for each batch of sub-trajectories \(\{(\mathbf{s}, \mathbf{a}, \hat{\mathbf{g}})\}\) do
            Update parameters of adapter modules and out-
            put layers in \(\pi_{\theta_{s}}\) while fixing other parameters
        end for
    end for
```

control. DT (Chen et al. 2021), built with self-attention layers and residual connections, excels in sequence modeling by leveraging historical data to predict future traffic conditions and optimize signal timing. Therefore, we adopt DT as our base model (as shown in the left part of Figure 2). Different from DT settings, we propose to learn a stochastic policy that models the discrete action distribution with a categorical distribution. This enables exploration when applying DTLight to online adaptation.

$$
\pi_{\theta}\left(a_{t}=a^{i} \mid \mathbf{s}_{-K, t}, \hat{\mathbf{g}}_{-K, t}\right)=p_{i},
$$

where $a^{i}$ denotes the $i$-th action in the discrete action space of size $N$ and $\sum_{i=1}^{N} p_{i}=1$. We use $(\mathbf{a}, \mathbf{s}, \hat{\mathbf{g}}) \sim \mathcal{T}$ to represent sampling from data distribution $\mathcal{T}$. The stochastic policy $\pi_{\theta}$ with learnable parameters $\theta$ is learned by minimizing the negative log-likelihood loss over the training trajectories.

$$
\begin{gathered}
l(\theta)=\frac{1}{K} \mathbb{E}_{(\mathbf{a}, \mathbf{s}, \hat{\mathbf{g}}) \sim \mathcal{T}}\left[-\log \pi_{\theta}(\mathbf{a} \mid \mathbf{s}, \hat{\mathbf{g}})\right] \\
=\frac{1}{K} \mathbb{E}_{(\mathbf{a}, \mathbf{s}, \hat{\mathbf{g}}) \sim \mathcal{T}}\left[-\sum_{t=1}^{K} \log \pi_{\theta}\left(a_{t} \mid \mathbf{s}_{-K, t}, \hat{\mathbf{g}}-K, t\right)\right] .
\end{gathered}
$$

Following Online DT (Zheng, Zhang, and Grover 2022), we also add an entropy loss to further encourage exploration.

$$
\begin{aligned}
& H_{\theta}^{\mathcal{T}}[\mathbf{a} \mid \mathbf{s}, \hat{\mathbf{g}}]=\frac{1}{K} \mathbb{E}_{(\mathbf{s}, \hat{\mathbf{g}}) \sim \mathcal{T}}\left[H\left[\pi_{\theta}(\mathbf{a} \mid \mathbf{s}, \hat{\mathbf{g}})\right]\right] \\
= & \frac{1}{K} \mathbb{E}_{(\mathbf{s}, \hat{\mathbf{g}}) \sim \mathcal{T}}\left[\sum_{k=1}^{K} H\left[\pi_{\theta}\left(a_{k} \mid \mathbf{s}_{-K, k}, \hat{\mathbf{g}}_{-K, k}\right)\right]\right]
\end{aligned}
$$

where $H[\cdot]$ denotes the Shannon entropy (Zheng, Zhang, and Grover 2022). Therefore, the training loss of DTLight becomes

$$
\begin{aligned}
L_{d t}(\theta)= & \mathbb{E}_{(\mathbf{s}, \mathbf{a}, \hat{\mathbf{g}}) \sim \mathcal{T}}\left[-\log \pi_{\theta}(\mathbf{a} \mid \mathbf{s}, \hat{\mathbf{g}})\right] \\
& -\lambda \mathbb{E}_{(\mathbf{s}, \hat{\mathbf{g}}) \sim \mathcal{T}}\left[H\left[\pi_{\theta}(\cdot \mid \mathbf{s}, \hat{\mathbf{g}})\right]\right],
\end{aligned}
$$

where $\lambda$ is a learnable temperature parameter used for regularization.

## Knowledge Distillation

There is always a gap between large models showing outstanding performance and affordable models in real applications. This also applies to TSC when deploying RL-based methods to solve real-world problems. We alleviate this issue by leveraging knowledge distillation, that is, a student model with a reduced model size is learned by transferring knowledge from a large and cumbersome teacher model without compromising the performance (Hinton, Vinyals, and Dean 2015). This works by making the student's predictions match the soft targets generated by the strong teacher model.

In this work, we first learn a large and stronger teacher DTLight model by minimizing the $L_{d t}$ introduced in Equation 5 over the offline dataset (line 1-7 of Algorithm 1). Subsequently, a smaller student DTLight model is trained (line 8-14 of Algorithm 1) with a loss function linearly combining a distillation loss (soft loss) $L_{k d}$ and a hard loss $L_{d t}$.

$$
\begin{aligned}
L & =\alpha L_{k d}+\beta L_{d t} \\
L_{k d} & =-\sum_{i}^{N} t_{i} \log \left(s_{i}\right),
\end{aligned}
$$

where $\alpha$ and $\beta$ are loss weights. $t_{i}=\frac{\exp \left(z_{i} / T\right)}{\sum_{j}^{N} \exp \left(z_{j} / T\right)}$ and $s_{i}=\frac{\exp \left(v_{i} / T\right)}{\sum_{j}^{N} \exp \left(v_{j} / T\right)}$ denote the generated action distributions by teacher and student, respectively. Further, $z_{i}$ is the output logits for action $i$, and $T$ is a temperature factor controlling the smoothness of the generated action distribution.

## Online Fine-tuning with Adapter Modules

Even though we can learn a relatively smaller DTLight model with knowledge distillation, the backbone Transformer model is still hard to finetune in low-budget TSC systems when online adaptation is required. To make the proposed solution more applicable in the real world, we introduce an adapter module, small learnable neural networks added to specific layers in the pre-trained model (Houlsby et al. 2019), to eliminate the need for retraining the entire model of DTLight. As illustrated in the middle of Figure 2, during fine-tuning, the layer normalizations and lightweight adapter modules with a small number of additional parameters are retrained to adapt to the online environment while
keeping the pre-trained parameters of the large Transformer model fixed.

We adopt COMPACTER++ (Karimi Mahabadi, Henderson, and Ruder 2021) in our work given that COM-PACTER++ has a complexity of $\mathcal{O}(k+d)$ compared with a complexity of $\mathcal{O}(k d)$ for vanilla Adapter (Houlsby et al. 2019). COMPACTER++ keeps only the adapter after the feed-forward layer while removing the adapter module after the self-attention layer in each Transformer block. The right part of Figure 2 illustrates the architecture of the COMPACTER++ adapter module. It replaces the feedforward down and up projection layers of the vanilla Adapter with low-rank parameterized hypercomplex multiplication (LPHM) layers. The resulting COMPACTER++ adapter module can be formulated as:

$$
A(\boldsymbol{x})=\operatorname{LPHM}^{U}\left(\operatorname{GeLU}\left(\operatorname{LPHM}{ }^{D}(\boldsymbol{x})\right)\right)+\boldsymbol{x},
$$

where GeLU is the Gaussian error linear units (nonlinearity) and $x$ is the input hidden state. $U$ and $D$ denote up and down projections, respectively.

When augmenting trajectories online, instead of manually setting the initial RTG values as hyperparameters, we initialize them as the product of the maximum return values in offline trajectories and a scale factor $\gamma_{\text {online }}$. This better exploits the offline data and makes implementation for controlling multiple intersections easier, since manually setting the RTG value for each agent is cumbersome. Similarly, we set an evaluation RTG scale factor $\gamma_{\text {eval }}$ for policy evaluation. Following some other online fine-tuning settings as in online decision transformer (Zheng, Zhang, and Grover 2022), we initialize the replay buffer (online dataset in Algorithm 1) by choosing the trajectories with the top values of return in the offline dataset. Instead of storing transitions in the replay buffer, we replace the old trajectory of the minimum return value with the whole new trajectory obtained by interacting with the environment using the student policy (line 18 of Algorithm 1). The RTG values of the added new trajectories are labeled using true rewards: $\hat{\mathbf{g}}_{t}=\sum_{t^{\prime}=t}^{|\tau|} r_{t^{\prime}}, 1 \leq t \leq|\tau|$.

## Multi-Agent Settings

To address traffic signal control of multiple intersections in a road network, following decentralized settings (Chu et al. 2019), we control each signalized intersection using an independent DTLight agent. This is a simple but effective approach to addressing the combinatorially large joint action space. However, it also suffers from partial observability, i.e., each agent can only access its local state space. While global state sharing is difficult in the real-world traffic system, similar to MA2C (Chu et al. 2019; Ault and Sharon 2021), we introduce neighborhood information to each agent to enhance observability and facilitate coordination between different agents. Each agent not only observes its local state but also shares information about its neighbors, which is feasible under limited communication. Given that traffic conditions in the neighborhood, intersections have no direct impact on the current state of the target intersection, we adopt a discount factor $\delta$ to scale down the states from neighbors. Therefore, the state of each independent agent is the combination of the local state and discounted neighborhood states, i.e., $s=\left[s_{i}\right] \cup \delta\left[s_{j}\right]_{j \in \mathcal{N}_{i}}$, where $\mathcal{N}_{i}$ denotes the neighborhood intersections. In multi-intersection scenarios, DTLight integrates both local and neighborhood information through its attention mechanism, allowing it to capture complex dependencies among various interactions.

## Implementation Details

For easy reproduction of our work, we present the implementation details of DTLight in this part. We use GPT2 architecture (Radford et al. 2019) as the backbone model to learn both the teacher and student policies of DTLight. The teacher model incorporates 6 layers and 8 attention heads, with an embedding dimension of 512, while the student model uses 2 layers and 2 attention heads, with an embedding dimension of 256. The initial temperature $\lambda$ for entropy loss and Softmax temperature $T$ for knowledge distillation are 0.1 and 8, respectively. When combining the distillation loss and hard loss, $\alpha$ is 0.4 , and $\beta$ is 1. The initial RTG values for evaluation and online data augmentation are set to the product of the maximum return values in offline trajectories and scale factors which are 0.2 and 0.3 for evaluation and online fine-tuning, respectively. We designate a batch size of 256 and pre-train the teacher and student models with 2000 and 3000 gradient updates, respectively. DTLight is fine-tuned online for 10 episodes, applying 300 gradient updates per episode. Most of the hyperparameters are selected through the random search, an efficient hyperparameter optimization method (Goodfellow, Bengio, and Courville 2016).

## Experiments

We conduct experiments using a commonly used simulator, SUMO (Lopez et al. 2018) on an Intel(R) Core(TM) i9-12900K CPU and a single NVIDIA GEFORCE RTX 3090 GPU. DTLight is implemented based on the open-source code of RESCO (Ault and Sharon 2021) and the Transformers library (Wolf et al. 2020).

DTRL: Datasets for Traffic Signal Control with Of-fline Reinforcement Learning. To facilitate research on TSC with offline reinforcement learning, in this work, we create DTRL, which includes 16 offline datasets. These datasets are generated by two different behavior policies: a conventional TSC method EMP (Max Pressure (Chen and Wei 2020) with additional $\epsilon$-greedy exploration) and an RLbased TSC method IDQN (Ault and Sharon 2021). We implement each behavior policy on eight TSC scenarios for 100 (training) episodes and store the generated trajectories in JSON files (offline datasets). Specifically, we create two synthetic single-intersection control scenarios, i.e., a signalized intersection with four three-lane approaches named 3-Lane and an intersection with four two-lane approaches named 2-Lane. For these two scenarios, we simulate different traffic conditions, ranging from light to heavy. Three different arrival rates are used for each scenario, i.e., 0.25, 0.5 , and 1 vehicles $/ s$ within a time period of 3600 seconds for 3-Lane, and 0.2, 0.4, and 0.8 vehicles $/ s$ for 2-Lane due to the reduced number of lanes. We adopt the other six scenarios from RESCO (Ault and Sharon 2021) benchmark: two real-world single-intersection control scenarios

Table 1: Average delay performance in seconds (mean ± standard deviation) of different methods on eight TSC scenarios over five random seeds. Improvements 1 and 2 denote improvements of DTLight-o over the best baseline and behavior policy, respectively. The bold values indicate the highest performance among all methods, excluding DTLight-t models, which are not considered for direct applications in this study due to the large size.
|  | Real Single |  | Synthetic Single |  | Real Multiple |  | Synthetic Multiple |  |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- |
|  | Cologne | Ingolstadt | 3-Lane | 2-Lane | 3-Inter | 8-Inter | Grid 4 × 4 | Avenues 4 × 4 |
| Fixed Time | 54.5 | 38.1 | 24.7 | 86.7 | 37.5 | 58.0 | 81.7 | 1256.6 |
| MaxPressure | 27.6 | 22.6 | 16.5 | 35.1 | 23.4 | 28.0 | 50.7 | 825.6 |
| IDQN | 26.0±0.5 | 21.4±0.5 | 16.6±0.4 | 36.7±6.8 | 23.9±1.1 | 22.0±0.3 | 32.9±0.2 | $1168.3 \pm 194.4$ |
| IPPO | $43.2 \pm 11.8$ | 20.9±0.2 | 38.4±4.0 | 71.9±8.2 | 24.0±0.4 | 21.6±0.1 | 42.9±1.0 | 706.5±19.0 |
| MPLight | 28.7±1.6 | 28.3±0.8 | 16.2±0.2 | 31.0±0.2 | $83.6 \pm 27.9$ | 60.4±20.1 | 46.9±0.9 | 837.7±96.4 |
| FMA2C | 30.7±0.3 | 27.0±1.5 | 17.3±0.9 | 34.7±3.1 | 26.8±0.1 | 33.8±0.4 | 95.2±1.9 | 673.5±3.1 |
| EMP (Behavior) | 29.7 | 21.2 | 16.1 | 33.3 | 23.5 | 28.2 | 48.39 | 646.2 |
| DTLight-t (EMP) | 24.4±0.1 | 20.7±0.3 | 13.3±0.2 | 18.5±0.2 | 17.0±0.1 | 32.2±11.1 | $175.6 \pm 30.5$ | $803.9 \pm 2.8$ |
| DTLight-s (EMP) | 24.6±0.4 | 20.7±0.2 | 15.8±0.3 | 19.1±0.5 | 18.9±0.3 | 66.1±39.3 | $446.8 \pm 128.0$ | $1004.9 \pm 335.2$ |
| DTLight-o (EMP) | 24.2±0.3 | 20.4±0.2 | 13.3±0.2 | 18.0±0.3 | 17.6±0.4 | 23.0±0.1 | 49.6±0.4 | 574.3±97.8 |
| Improvements 1 (\%) | 7.0 | 2.2 | 17.6 | 41.9 | 26.5 | - | - | 11.1 |
| Improvements 2 (\%) | 18.7 | 3.8 | 17.5 | 45.9 | 25.1 | 18.8 | - | 11.1 |
| IDQN(Behavior) | 28.2 | 19.9 | 16.0 | 30.9 | 21.6 | 22.0 | 37.81 | 778.7 |
| DTLight-t (IDQN) | 23.8±0.2 | 19.3±0.9 | $12.2 \pm 0.3$ | 17.7±0.2 | 16.6±0.1 | $18.2 \pm 0.1$ | 38.3±8.4 | $782.7 \pm 7.3$ |
| DTLight-s (IDQN) | 40.5±17.8 | 19.4±0.2 | 14.2±0.3 | 18.7±0.1 | 16.9±0.6 | 19.6±1.6 | $61.2 \pm 27.3$ | 777.9±12.6 |
| DTLight-o (IDQN) | 24.4±0.6 | 19.0±0.5 | 12.0±0.1 | 17.8±0.4 | 16.0±0.4 | 18.3±0.2 | 26.7±0.1 | $752.3 \pm 6.3$ |
| Improvements 1 (\%) | 7.0 | 9.2 | 25.5 | 42.6 | 31.6 | 15.2 | 18.94 | - |
| Improvements 2 (\%) | 13.7 | 4.7 | 24.8 | 42.4 | 25.9 | 16.8 | 29.36 | 3.2 |


Table 2: Model size and training time comparison.
|  | Model Sizes |  | Training |
| :--- | :--- | :--- | :--- |
|  | \# param. (M) | Percentage (\%) | Time (s) |
| DTLight-t | 19.44 | 100 | 520 |
| DTLight-s | 1.84 | 9.47 | 326 |
| Adapter | 0.002 | 0.008 | 35 |


from two cities, Cologne (Beckmann 2006) and Ingolstadt (Lobo et al. 2020), two real-world multi-intersection control scenarios with 3 and 8 signalized intersections (3-Inter and 8-Inter for short), respectively (Beckmann 2006), and two synthetic 4 × 4 symmetric network scenarios, i.e., Grid 4 × 4 (Chen and Wei 2020) and Avenues 4 × 4 (Ma and Wu 2020). The task horizon of each TSC scenario is 3600 seconds, with control steps occurring every 10 seconds, except for Avenues 4 × 4, where the control step is 5 seconds.

Baselines. We use both conventional TSC methods and online RL-based methods as baselines for comparison: (1) Fixed Time operates on a predefined cycle and duration; (2) Max Pressure (Chen and Wei 2020) chooses joint phases with the maximum pressure; (3) EMP ( $\epsilon$-greedy Max Pressure); (4) IDQN (independent DQN) (Ault, Hanna, and Sharon 2019) hires separate DQN agents for with a negative waiting time; (5) IPPO (independent proximal policy optimization) (Ault and Sharon 2021) employs numerous PPO agents with network structures identical to IDQN; (6) MPLight (Chen and Wei 2020) shares parameters across all DQN agents and rewards them based on pressure; (7) FMA2C (Feudal Multi-agent Advantage Actor-Critic) (Ault and Sharon 2021; Ma and Wu 2020), a variant of MA2C (Chu et al. 2019), uses A2C agents to control each intersection and suggests improving coordination between agents through neighborhood information, and discounted rewards and states. We adopt the official implementation and results of the above-mentioned baselines from RESCO benchmark (Ault and Sharon 2021).

## Results Analysis

We compare the performance of DTLight with all the baselines on the above-mentioned eight scenarios. Particularly, we denote the teacher DTLight and student DTLight pretrained on offline datasets generated by EMP or IDQN by DTLight- $t$ (EMP) and DTLight-s (EMP), or DTLight- $t$ (IDQN) and DTLight-s (IDQN), respectively. DTLight-o denotes online fine-tuned DTLight.

Performance comparison. Since traffic congestion can be reflected by the signal-induced dealy of vehicles, we present the average delay of different TSC methods in Table 1, which follows a similar pattern as other evaluation metrics, e.g., average travel time (Ault and Sharon 2021). Lower values indicate better performance. Experiments show that IDQN and MPLight demonstrate convergence after 100 online episodes, whereas IPPO and FMA2C require 1400 episodes to achieve convergence. Notably, we only finetune DTLight with 10 online episodes, which significantly reduces the reliance on online interactions with the environment.

As illustrated in Table 1, when trained on offline datasets generated by EMP, DTLight-o achieves superior performance over all baselines and the behavior policy (EMP) on 6 and 7 scenarios, respectively. DTLight-s trained purely offline also outperforms all baselines on 5 out of 8 scenarios. For scenarios where DTLight-s fails to learn qualified policies, DTLight-o restores its high performance via

![](https://cdn.mathpix.com/cropped/504d5311-f327-483e-bcee-0fe82a060e76-7.jpg?height=348&width=824&top_left_y=186&top_left_x=190)
Figure 3: Performance of DTLight with different distillation loss weights $\alpha$ on the 3-intersection scenario. The right subfigure is a magnified view of the left one.

a small number of interactions with the environment. This might be due to that EMP lacks the ability to explore multi-intersection scenarios, resulting in low-quality offline datasets. When pre-trained on datasets generated by IDQN, DTLight-s and DTLight-o outperform all baselines on 6 and 7 out of 8 scenarios, yielding improvements up to 39.7\% and $42.6 \%$, respectively. DTLight-s and DTLight-o surpass the performance of the behavior policy (IDQN) on all scenarios except for DTLight-s on Grid 4 × 4. The close resemblance of results between DTLight-t and DTLight-s demonstrates the effectiveness of our knowledge distillation approach in reducing model complexity while preserving its capability. The observed performance improvement of DTLight-o indicates that online fine-tuning of adapters can effectively and significantly reduce model training parameters and iterations while further enhancing model performance.

Size and training speed. In order to make computation feasible in a real deployment, we employ knowledge distillation and adapter modules to reduce the model size and training time of DTLight. As illustrated in Table 2, DTLightt contains 19.44 million training parameters and costs $520 s$ training time using a single NVIDIA GEFORCE RTX 3090 GPU for a single agent to get a competitive pre-trained policy. However, knowledge distillation reduces the model size to 1.84 million parameters (only 9.47\% of parameters of the teacher model) and offline training time to $326 s$ on the same device to achieve comparable performance. The adapter module further reduces the online training parameters to 0.002 million and training time to $35 s$, which makes it more applicable to fine-tune DTLight online on a real TSC system.

## Ablation Study

We verify the importance of some key components by varying the structure of DTLight.

Distillation loss weight. Knowledge distillation significantly reduces the model size without compromising performance. This works by adopting an additional distillation loss during optimization. We compare the performance of two DTLight models with the same structure while pre-trained with different weights of only distillation loss given that we set the weight of hard loss $\beta$ to 1 . As can be seen in Figure 3, when the distill loss weight is zero, DTLight-s demonstrates an inability to learn an effective policy without the guidance

![](https://cdn.mathpix.com/cropped/504d5311-f327-483e-bcee-0fe82a060e76-7.jpg?height=344&width=824&top_left_y=188&top_left_x=1109)
Figure 4: Performance of DTLight with different evaluation and online RTG scale factors. The vertical red lines specify the chosen best RTG scale factor values.

![](https://cdn.mathpix.com/cropped/504d5311-f327-483e-bcee-0fe82a060e76-7.jpg?height=348&width=837&top_left_y=760&top_left_x=1109)
Figure 5: Performance of DTLight with different adapter structures.

of a teacher model. Nonetheless, through the implementation of online fine-tuning, DTLight's ability to attain a qualified policy is reinstated. We set the distillation loss weight $\alpha$ to 0.4 given that it achieves the lowest average delay for both pre-trained and finetuned models.

RTG scale factor. RTG scale factors better exploit the offline datasets, freeing us from manually setting different RTG values for each DTLight agent. We demonstrate their impacts by varying the values $\gamma_{\text {eval }}$ and $\gamma_{\text {online }}$ for evaluation and online fine-tuning, respectively. The left panel in Figure 4 suggests that, for values exceeding 0.2, a reduction in $\gamma_{\text {eval }}$ leads to a lower average delay. Note that the return is negative in our TSC settings, thereby smaller scale factor indicates a higher initial RTG value. When the value is below 0.2, decreasing $\gamma_{\text {eval }}$ is unable to yield additional gains. As shown in the right panel of Figure4, values of online RTG scale factor $\gamma_{\text {online }}$ above or below 0.3 result in worse delay.

Adapter module. We compare the COMPACTER++ adapter module we adopt (Karimi Mahabadi, Henderson, and Ruder 2021) with some other adapter structures from AdapterHub (Pfeiffer and Rücklé 2020), i.e., Houlsby (Houlsby et al. 2019), Parallel (He et al. 2021), PrefixTuning (PT) (Li and Liang 2021), LoRA (Hu et al. 2021), IA3 (Liu et al. 2022), Mix-and-Match (MaM) (He et al. 2021), and UniPELT (Mao et al. 2021). Incorporating COMPACTER++ as the adapter module in DTLight is motivated not only by its notable advantage in the number of learning parameters but also by its comparatively superior performance over other adapters, as demonstrated in Figure 5.

## Conclusion and Discussion

This paper proposes DTLight, an offline-to-online method for both single- and multi-intersection traffic signal control. We build our DTLight model based on Decision Transfomer and utilize knowledge distillation to obtain lightweight pretrained models. Adapter modules are further employed to make DTLight feasible for on-device online fine-tuning. Additionally, DTLight is extended to multi-agent control by incorporating neighborhood information in the state setting. We also create DTRL, the first offline dataset for traffic signal control using both synthetic and real-world scenarios with single and multiple signalized intersections. Extensive experiments demonstrate that DTLight pre-trained on DTRL outperforms baselines on the majority of control scenarios. The performance can be further enhanced with only 10 episodes of online fine-tuning, yielding an improvement of up to 42.6\%. In our future work, we plan to explore better coordination between multiple DTLight agents in offline settings.

## References

Ault, J.; Hanna, J. P.; and Sharon, G. 2019. Learning an interpretable traffic signal control policy. arXiv preprint arXiv:1912.11023.
Ault, J.; and Sharon, G. 2021. Reinforcement learning benchmarks for traffic signal control. In Thirty-fifth Conference on Neural Information Processing Systems Datasets and Benchmarks Track (Round 1).
Beckmann, K. J. 2006. Integrierte Mikro-Simulation von Raum-und Verkehrsentwicklung: Theorie, Konzepte, Modelle, Praxis; Tagungsband zum 7. Aachener Kolloquium" Mobilität und Stadt". ISB.
Chen, C.; and Wei, H. e. a. 2020. Toward a thousand lights: Decentralized deep reinforcement learning for large-scale traffic signal control. In Proceedings of the AAAI Conference on Artificial Intelligence, volume 34, 3414-3421.
Chen, L.; Lu, K.; Rajeswaran, A.; Lee, K.; Grover, A.; Laskin, M.; Abbeel, P.; Srinivas, A.; and Mordatch, I. 2021. Decision transformer: Reinforcement learning via sequence modeling. Advances in neural information processing systems, 34: 15084-15097.
Chu, T.; Wang, J.; Codecà, L.; and Li, Z. 2019. Multiagent deep reinforcement learning for large-scale traffic signal control. IEEE Transactions on Intelligent Transportation Systems, 21(3): 1086-1095.
Dai, X.; Zhao, C.; Li, X.; Wang, X.; and Wang, F.-Y. 2021. Traffic Signal Control Using Offline Reinforcement Learning. In 2021 China Automation Congress (CAC), 8090-8095. IEEE.
Devailly, F.-X.; Larocque, D.; and Charlin, L. 2022. Modelbased graph reinforcement learning for inductive traffic signal control. arXiv preprint arXiv:2208.00659.
Diehl, C.; Sievernich, T. S.; Krüger, M.; Hoffmann, F.; and Bertram, T. 2023. Uncertainty-aware model-based offline reinforcement learning for automated driving. IEEE Robotics and Automation Letters, 8(2): 1167-1174.

Du, W.; Ye, J.; Gu, J.; Li, J.; Wei, H.; and Wang, G. 2023. Safelight: A reinforcement learning method toward collision-free traffic signal control. In Proceedings of the AAAI Conference on Artificial Intelligence, volume 37, 14801-14810.
Goodfellow, I.; Bengio, Y.; and Courville, A. 2016. Deep learning. MIT press.
Gürtler, N.; Blaes, S.; Kolev, P.; Widmaier, F.; Wüthrich, M.; Bauer, S.; Schölkopf, B.; and Martius, G. 2023. Benchmarking offline reinforcement learning on real-robot hardware. arXiv preprint arXiv:2307.15690.
He, J.; Zhou, C.; Ma, X.; Berg-Kirkpatrick, T.; and Neubig, G. 2021. Towards a Unified View of Parameter-Efficient Transfer Learning. In International Conference on Learning Representations.
Hinton, G.; Vinyals, O.; and Dean, J. 2015. Distilling the knowledge in a neural network. arXiv preprint arXiv:1503.02531.

Houlsby, N.; Giurgiu, A.; Jastrzebski, S.; Morrone, B.; De Laroussilhe, Q.; Gesmundo, A.; Attariyan, M.; and Gelly, S. 2019. Parameter-efficient transfer learning for NLP. In International Conference on Machine Learning, 2790-2799. PMLR.

Hu, E. J.; Shen, Y.; Wallis, P.; Allen-Zhu, Z.; Li, Y.; Wang, S.; Wang, L.; and Chen, W. 2021. Lora: Low-rank adaptation of large language models. arXiv preprint arXiv:2106.09685.
Huang, X.; Wu, D.; Jenkin, M.; and Boulet, B. 2021. Model-Light: Model-Based Meta-Reinforcement Learning for Traffic Signal Control. arXiv preprint arXiv:2111.08067.
Jiang, Q.; Li, J.; SUN, W. S.; and Zheng, B. 2021. Dynamic lane traffic signal control with group attention and multitimescale reinforcement learning. IJCAI.
Jiang, Q.; Qin, M.; Shi, S.; Sun, W.; and Zheng, B. 2022. Multi-Agent Reinforcement Learning for Traffic Signal Control through Universal Communication Method. Proceedings of the Thirty-First International Joint Conference on Artificial Intelligence.
Karimi Mahabadi, R.; Henderson, J.; and Ruder, S. 2021. Compacter: Efficient low-rank hypercomplex adapter layers. Advances in Neural Information Processing Systems, 34: 1022-1035.
Kunjir, M.; and Chawla, S. 2022. Offline Reinforcement Learning for Road Traffic Control. arXiv preprint arXiv:2201.02381.
Li, W.; Luo, H.; Lin, Z.; Zhang, C.; Lu, Z.; and Ye, D. 2023. A Survey on Transformers in Reinforcement Learning. arXiv preprint arXiv:2301.03044.
Li, X. L.; and Liang, P. 2021. Prefix-tuning: Optimizing continuous prompts for generation. arXiv preprint arXiv:2101.00190.

Liu, H.; Tam, D.; Muqeeth, M.; Mohta, J.; Huang, T.; Bansal, M.; and Raffel, C. A. 2022. Few-shot parameterefficient fine-tuning is better and cheaper than in-context learning. Advances in Neural Information Processing Systems, 35: 1950-1965.

Lobo, S. C.; Neumeier, S.; Fernandez, E. M.; and Facchi, C. 2020. InTAS-The Ingolstadt Traffic Scenario for SUMO. arXiv preprint arXiv:2011.11995.
Lopez, P. A.; Behrisch, M.; Bieker-Walz, L.; Erdmann, J.; Flötteröd, Y.-P.; Hilbrich, R.; Lücken, L.; Rummel, J.; Wagner, P.; and Wießner, E. 2018. Microscopic traffic simulation using sumo. In 2018 21st international conference on intelligent transportation systems (ITSC), 2575-2582. IEEE.
Ma, J.; and Wu, F. 2020. Feudal multi-agent deep reinforcement learning for traffic signal control. In Proceedings of the 19th International Conference on Autonomous Agents and Multiagent Systems (AAMAS), 816-824.
Mao, Y.; Mathias, L.; Hou, R.; Almahairi, A.; Ma, H.; Han, J.; Yih, W.-t.; and Khabsa, M. 2021. Unipelt: A unified framework for parameter-efficient language model tuning. arXiv preprint arXiv:2110.07577.
Melo, L. C. 2022. Transformers are meta-reinforcement learners. In International Conference on Machine Learning, 15340-15359. PMLR.
Micheli, V.; Alonso, E.; and Fleuret, F. 2023. Transformers are sample efficient world models. International Conference on Learning Representations.
Noaeen, M.; Naik, A.; Goodman, L.; Crebo, J.; Abrar, T.; Abad, Z. S. H.; Bazzan, A. L.; and Far, B. 2022. Reinforcement learning in urban network traffic signal control: A systematic literature review. Expert Systems with Applications, 116830.
Pfeiffer, J.; and Rücklé, e. a., Andreas. 2020. AdapterHub: A Framework for Adapting Transformers. In Proceedings of the 2020 Conference on Empirical Methods in Natural Language Processing: System Demonstrations, 46-54.
Prudencio, R. F.; Maximo, M. R.; and Colombini, E. L. 2023. A survey on offline reinforcement learning: Taxonomy, review, and open problems. IEEE Transactions on Neural Networks and Learning Systems.
Qiao, Z.; Ke, L.; and Wang, X. 2023. Traffic signal control using a cooperative EWMA-based multi-agent reinforcement learning. Applied Intelligence, 53(4): 4483-4498.
Radford, A.; Narasimhan, K.; Salimans, T.; Sutskever, I.; et al. 2018. Improving language understanding by generative pre-training.
Radford, A.; Wu, J.; Child, R.; Luan, D.; Amodei, D.; Sutskever, I.; et al. 2019. Language models are unsupervised multitask learners. OpenAI blog, 1(8): 9.
Roess, R. P.; Prassas, E. S.; and McShane, W. R. 2004. Traffic engineering. Pearson/Prentice Hall.
Sanh, V.; Debut, L.; Chaumond, J.; and Wolf, T. 2019. DistilBERT, a distilled version of BERT: smaller, faster, cheaper and lighter. arXiv preprint arXiv:1910.01108.
Sutton, R. S.; and Barto, A. G. 2018. Reinforcement learning: An introduction. MIT press.
Tang, Y.; and Ha, D. 2021. The sensory neuron as a transformer: Permutation-invariant neural networks for reinforcement learning. Advances in Neural Information Processing Systems, 34: 22574-22587.

Varaiya, P. 2013. The max-pressure controller for arbitrary networks of signalized intersections. Advances in dynamic network modeling in complex transportation systems, 27-66.
Vaswani, A.; Shazeer, N.; Parmar, N.; Uszkoreit, J.; Jones, L.; Gomez, A. N.; Kaiser, Ł.; and Polosukhin, I. 2017. Attention is all you need. Advances in neural information processing systems, 30.
Wolf, T.; Debut, L.; Sanh, V.; Chaumond, J.; Delangue, C.; Moi, A.; Cistac, P.; Rault, T.; Louf, R.; Funtowicz, M.; Davison, J.; Shleifer, S.; von Platen, P.; Ma, C.; Jernite, Y.; Plu, J.; Xu, C.; Scao, T. L.; Gugger, S.; Drame, M.; Lhoest, Q.; and Rush, A. M. 2020. Transformers: State-of-the-Art Natural Language Processing. In Proceedings of the 2020 Conference on Empirical Methods in Natural Language Processing: System Demonstrations, 38-45. Online: Association for Computational Linguistics.
Wu, Q.; Zhang, L.; Shen, J.; Lü, L.; Du, B.; and Wu, J. 2021. Efficient pressure: Improving efficiency for signalized intersections. arXiv preprint arXiv:2112.02336.
Xu, T.; Barman, S.; Levin, M. W.; Chen, R.; and Li, T. 2022. Integrating public transit signal priority into maxpressure signal control: Methodology and simulation study on a downtown network. Transportation Research Part C: Emerging Technologies, 138: 103614.
Yang, S. 2023. Hierarchical graph multi-agent reinforcement learning for traffic signal control. Information Sciences, 634: 55-72.
Zang, X.; Yao, H.; Zheng, G.; Xu, N.; Xu, K.; and Li, Z. 2020. Metalight: Value-based meta-reinforcement learning for traffic signal control. In Proceedings of the AAAI Conference on Artificial Intelligence, volume 34, 1153-1160.
Zhang, L.; Wu, Q.; Shen, J.; Lü, L.; Du, B.; and Wu, J. 2022. Expression might be enough: representing pressure and demand for reinforcement learning based traffic signal control. In International Conference on Machine Learning, 26645-26654. PMLR.
Zheng, Q.; Zhang, A.; and Grover, A. 2022. Online decision transformer. In International Conference on Machine Learning, 27042-27059. PMLR.
Zhu, L.; Peng, P.; Lu, Z.; and Tian, Y. 2022. MTLight: Efficient Multi-Task Reinforcement Learning for Traffic Signal Control. In ICLR 2022 Workshop on Gamification and Multiagent Solutions.
Zhu, L.; Peng, P.; Lu, Z.; and Tian, Y. 2023a. MetaVIM: Meta Variationally Intrinsic Motivated Reinforcement Learning for Decentralized Traffic Signal Control. IEEE Transactions on Knowledge and Data Engineering.
Zhu, R.; Li, L.; Wu, S.; Lv, P.; Li, Y.; and Xu, M. 2023b. Multi-agent broad reinforcement learning for intelligent traffic light control. Information Sciences, 619: 509-525.


[^0]:    ${ }^{1}$ https://github.com/XingshuaiHuang/DTLight

