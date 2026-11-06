# TinyLight: Adaptive Traffic Signal Control on Devices with Extremely Limited Resources 

Dong Xing ${ }^{1}$, Qian Zheng ${ }^{1}$, Qianhui Liu ${ }^{1,2}$ and Gang Pan ${ }^{1, *}$<br>${ }^{1}$ College of Computer Science and Technology, Zhejiang University, Hangzhou, China<br>${ }^{2}$ Department of Electrical and Computer Engineering, National University of Singapore, Singapore<br>\{dongxing, qianzheng\}@zju.edu.cn, qhliu@nus.edu.sg, gpan@zju.edu.cn


#### Abstract

Recent advances in deep reinforcement learning (DRL) have largely promoted the performance of adaptive traffic signal control (ATSC). Nevertheless, regarding the implementation, most works are cumbersome in terms of storage and computation. This hinders their deployment on scenarios where resources are limited. In this work, we propose TinyLight, the first DRL-based ATSC model that is designed for devices with extremely limited resources. TinyLight first constructs a super-graph to associate a rich set of candidate features with a group of light-weighted network blocks. Then, to diminish the model's resource consumption, we ablate edges in the super-graph automatically with a novel entropy-minimized objective function. This enables TinyLight to work on a standalone microcontroller with merely 2KB RAM and 32KB ROM. We evaluate TinyLight on multiple road networks with real-world traffic demands. Experiments show that even with extremely limited resources, TinyLight still achieves competitive performance. The source code and appendix of this work can be found at https://bit.ly/38hH8t8.


## 1 Introduction

The latest progress of adaptive traffic signal control (ATSC) presents two different situations from views of research and practice. From the view of research, many studies on ATSC have shown superior performance over traditional fixed-cycle solutions [Wei et al., 2020]. Especially, with the development of deep reinforcement learning (DRL) [Xing et al., 2021], works on DRL-based ATSC exhibit great potential when applying them to intersections with various settings. From the view of practice, however, the deployment rate of ATSC in reality is still far from satisfactory. In 2019, less than 5\% of signalized intersections in the USA adopt ATSC systems [Tang et al., 2019]. In developing regions, the application of ATSC is more uncommon [Chauhan et al., 2020]. As traffic signal control is a field with broad application background, how to turn research outcomes into practice is critical.

[^0]One key factor impeding the application of ATSC is its high expense. For example, the cost of ATSC in Florida ranges from \$30,000 to \$96,400 per intersection [Elefteriadou et al., 2019]. Recent studies on tiny machine learning enable simple algorithms such as kNN to work on cheap microcontroller units (MCUs) [Branco et al., 2019]. This inspires us to adopt such devices to partially reduce the cost of ATSC. ${ }^{1}$ An MCU encapsulates processors, memory and I/O peripherals into a single chip. Comparing with a general workstation, the resources on MCUs are much limited (e.g., most MCUs have only KB of memory and mediocre clock rate). This makes its price relatively low (less than \$5 in our case) and therefore affordable in many practical scenarios. Nevertheless, its limitation on resource also poses new constraints on the storage and computation of ATSC implementations.

By interacting with the environment to adapt to real-time traffic flows, recent DRL-based solutions achieve superior performance over traditional ones. However, when considering their deployment, most works do not take into account the issue of resource consumption, leaving their performance on MCUs (or other embedding devices) undetermined. From the storage aspect, many works rely on complex network structures to maintain the representation power, and their memory requirement often exceeds the capacity of a single MCU. From the computation aspect, it is common for existing works to involve massive parallel operations, which greatly affect their response time if GPU is not available. These factors are practical during the deployment. However, we observe that they were rarely discussed in prior works.

To address these issues, we propose TinyLight, the first DRL-based ATSC model that is designed for devices with extremely limited resources. Specifically, TinyLight first constructs a super-graph to associate a rich set of candidate features with a group of light-weighted network blocks. This super-graph covers a wide range of sub-graphs that are compatible with resource-limited devices. Then, we ablate edges in the super-graph automatically with a novel entropyminimized objective function, which greatly diminishes the resource consumption of TinyLight. In our experiments, the model we obtained takes only 4KB ROM. However, it still reaches competitive performance within 0.1s response time

[^1]on devices with extremely low clock rate (8MHz).
As a demonstrative prototype of our model's deployment, we implement TinyLight on a standalone ATmega328P - an MCU with merely 2KB RAM and 32 KB ROM. This MCU is readily available on the market and costs less than \$5, making our work applicable in scenarios with low budgets. We evaluate TinyLight on multiple road networks with real-world traffic flows. Experiments show that even with extremely limited resources, TinyLight still achieves competitive performance. In this way, our work contributes to the transformation of ATSC research into practice. Although we focus on the task of traffic signal control, our methodology can be generalized to many fields that are also cost sensitive [Liu et al., 2020].

## 2 Related Works

This section discusses related works of ATSC from both perspectives of research (works with no hardware involved) and practice (works with hardware involved).

### 2.1 ATSC Research

Many pioneering works on ATSC are manually designed by experts in transportation engineering. For example, SOTL [Cools et al., 2008] counts vehicles with or without the right of way and compares them with empirical thresholds. Max-Pressure [Varaiya, 2013] assumes downstream lanes have infinite capacity and greedily picks phase that maximizes the intersection's throughput. These works highly depend on human experience in transportation systems, making them too rigid for traffic flows that change dynamically.

Instead, DRL-based solutions directly learn from traffic flows and adapt to specific intersections more flexibly. To determine the next phase for a single intersection, [Zheng et al., 2019] compares phases in pairs. [Oroojlooy et al., 2020] applies attention on both lanes and phases, and [Jiang et al., 2021] extends this idea to dynamic lanes. For scenarios with multiple intersections, [Wei et al., 2019b] and [Yu et al., 2020] incorporate the influences of neighboring intersections with graph networks. [Rizzo et al., 2019] develops time critic policy gradient methods for congested networks. [Chen et al., 2020] uses pressure to coordinate signals in regionlevel. Armed with judiciously designed networks, these models achieve superior performance over traditional ones. However, most of them are cumbersome in storage or computation, which impedes their deployment. In contrast, TinyLight is implemented with moderate scales of storage and computation. This enables our model to work on devices with limited resources, making it more practical for the deployment.

### 2.2 ATSC Practice

A number of commercial ATSC systems [Hunt et al., 1981] have been adopted in modern cities. However, the high costs of these systems constrain their popularity in most regions with tight budgets. Several works manage to narrow the gap between simulation and reality. They achieve this by designing communication platforms to evaluate the performance of general ATSC models in real-world environments [Abdelgawad et al., 2015]. However, these works do not change the implementation of ATSC models, leaving the cost of deployment still expensive. EcoLight [Chauhan et al., 2020] is

![](https://cdn.mathpix.com/cropped/5298b7e3-b173-4979-a925-1c0fa55d4540-02.jpg?height=397&width=677&top_left_y=187&top_left_x=1177)
Figure 1: An illustration of the ATSC environment.

a threshold-based model for scenarios with primitive conditions. The authors first design a light-weighted network and then approximate it with a set of empirical thresholds to simplify the deployment. However, this process relies heavily on human expertise in the local traffic conditions, making it hard to generalize to other intersections. In comparison, the formation of TinyLight is fully data-driven, which greatly mitigates the model's dependency on manual operations.

Our work has also been influenced by recent works on neural architecture search [Elsken et al., 2019]. Nevertheless, existing studies in this field usually do not position the ultimate model size in the first place. This constraint, however, is the main focus of TinyLight. Unlike previous works, our design for the super-graph only involves light-weighted network blocks, and our proposed entropy-minimized objective function proactively ablates edges in the super-graph to a great extent. This makes our final model extremely tiny and therefore can even work on devices with only KB of memory.

## 3 Preliminaries

This section provides the definition of related terms and a formal description of the ATSC problem setting.

### 3.1 Term Definitions

We use a four-way intersection (depicted in Figure 1) as an example to introduce the following terms. A road is a wide way where vehicles can drive. A traffic movement refers to a vehicle flow that starts from an incoming road and ends at an outgoing road. A movement signal determines if a traffic movement has the right of way to pass through. A phase is a combination of movement signals that do not conflict with each other. The pressure measures the net difference between vehicles on the incoming and outgoing roads of a traffic movement. These definitions are consistent with previous works [Wei et al., 2020] and can be naturally extended to other intersection structures.

### 3.2 Problem Setting

Our problem follows the setting of existing DRL-based works [Wei et al., 2020]. At time step $t$, the model collects its state $\mathrm{s}_{t}$ and reward $r_{t}$ from the environment, based on which it determines a phase $a_{t}$ from the collection of $|P|$ valid phases to allow some traffic movements to pass through. The chosen phase is executed after 3 seconds of yellow signal to let drivers have enough time to prepare. The target of our

![](https://cdn.mathpix.com/cropped/5298b7e3-b173-4979-a925-1c0fa55d4540-03.jpg?height=804&width=1742&top_left_y=189&top_left_x=180)
Figure 2: The formation process of TinyLight's final model. (a) The super-graph; (b) The intermediate result during edge ablating (stripped line indicates that the value of corresponding $\alpha$ is relatively smaller); (c) The sub-graph (i.e. the policy network).

problem is to maximize the cumulative discounted rewards $\mathbb{E}\left[\sum_{t} \gamma^{t} r_{t}\right]$, where $\gamma$ is the discount factor of future return. For the implementation, we choose negative pressure over intersection at time $t$ as the instant reward $r_{t}$, which suggests that intersections with lower pressures are more favored. This reward is correlated with long term performance indexes such as average travel time and throughput [Wei et al., 2019a].

## 4 Method

This section presents the details of our model. We first describe the implementation of TinyLight in Section 4.1, and then discuss its resource consumption in Section 4.2.

### 4.1 The TinyLight Model

## The Super-Graph

Recall that our goal is to automatically extract a tiny but wellperformed sub-graph from a super-graph, making it applicable on devices with extremely limited resources. Therefore, we expect the super-graph should cover a large quantity of tiny sub-graphs that have miscellaneous representation emphases. To meet this requirement, we implement a multi-scale feature extractor to represent a rich set of candidate features. This procedure depicts the road network from various scales, including (incoming and outgoing) lanes, roads, traffic movements, phases and the intersection. On each scale, a variety of traffic statistics are collected, such as the number of vehicles, the sum of their waiting time and so on. In consequence, nearly 40 types of candidate features are prepared for the upcoming procedure of sub-graph extraction, which constitutes a comprehensive representation for the road network. ${ }^{2}$

[^2]To further exploit these features, we construct a four-layer network structure, depicted in Figure 2a. The 1st layer is reserved for our candidate features. The 2nd and 3rd layers extract high-level representations. The last layer produces the phase. Each layer $I$ has $L_{I}$ parallel components (denoted as black rectangles) whose output dimensions differ from each other. During sub-graph extraction, only components that are most suitable for the current intersection are remained. For layer $J \in\{2,3,4\}$, its $j$-th component accumulates the transformation of all components from its previous layer $I$. Every single transformation involves a linear function and a nonlinear (ReLU) function, which are light-weighted and can be implemented on resource-limited devices (c.f. Section 5.3). It should be mentioned that the structure of our super-graph is not fixed and can be easily enhanced with deeper layers or stronger network blocks if the resource is abundant.

## The Sub-Graph

To enable sub-graph extraction, we let all transformations that start from a common component (e.g., the $i$-th component of layer $I$ where $I \in\{1,2,3\}$ ) be weighted by a shared nonnegative parameter $\alpha_{i \mid I}$. On each layer $I$, the sum of all $\alpha_{i \mid I}$ equals to 1 (ensured by a softmax function). We denote the output of $j$-th component from layer $J$ as $\mathbf{o}_{j \mid J}$. Its relationship with $\mathbf{o}_{i \mid I}$ from the previous layer $I$ is represented as:

$$
\mathbf{o}_{j \mid J}=\sum_{i} \alpha_{i \mid I} \cdot \operatorname{ReLU}\left(\operatorname{Linear}_{\theta}\left(\mathbf{o}_{i \mid I}\right)\right)
$$

where $\theta$ denotes parameters of linear function. After extraction, most $\alpha$ will be set to 0, and their corresponding edges will be ablated. Since we restrict the sum of $\alpha_{i \mid I}$ to be 1 on each layer, there is at least one path that traverses from input to output layer, which guarantees the existence of our final sub-graph (proved in Appendix B.2). In addition, this design

![](https://cdn.mathpix.com/cropped/5298b7e3-b173-4979-a925-1c0fa55d4540-04.jpg?height=342&width=1751&top_left_y=211&top_left_x=187)
Figure 3: The road networks for evaluation. (a) Baochu Rd. and Tiyuchang Rd., Hangzhou; (b) Qingchun Rd. and Yan'an Rd., Hangzhou; (c) Tianmushan Rd. and Xueyuan Rd., Hangzhou; (d) Peachtree St., Atlanta; (e) Dongfeng Dist., Jinan; (f) Lankershim Blvd., Los Angeles.

enables many sub-graphs to co-exist in the same super-graph. Even if the number of remaining connections on each layer is restricted to one, the proposed super-graph still covers a total amount of $\prod_{I}\left|L_{I}\right|$ sub-graphs.

## Two Parallel Objectives

Given the above settings, there are two groups of parameters to be optimized. The first is $\theta$ (parameters of all linear functions), which determines the performance of our sub-graph. The second is $\alpha$ (weights of all edges), which controls the model's sparsity. As our goal is to obtain a model that is both (i) well-performed and (ii) tiny in size, it can be naturally represented as a multi-objective optimization problem.

The first objective is to improve the performance of our sub-graph. This is made possible by minimizing:

$$
\mathcal{L}_{\theta, \alpha}^{(1)}=\mathbb{E}\left[\left(r_{t}+\gamma \max _{a_{t^{\prime}}} Q_{\theta, \alpha}\left(\mathbf{s}_{t^{\prime}}, a_{t^{\prime}}\right)-Q_{\theta, \alpha}\left(\mathbf{s}_{t}, a_{t}\right)\right)^{2}\right]
$$

which is the objective of value-based DRL under the structure defined by $\alpha$. Following convention, we use $Q_{\theta, \alpha}\left(\mathbf{s}_{t}, a_{t}\right)$ to denote the expected return when picking phase $a_{t}$ at state $\mathbf{s}_{t}$. It is an alias for the $a_{t}$-th dimension of $\mathbf{o}_{1 \mid I=4}$. By this objective, both $\theta$ and $\alpha$ are optimized to maximize the $Q$-value, which corresponds to models with better performance.

The second objective is to ablate edges in the super-graph proactively to diminish the size of our ultimate sub-graph. An ideal choice is to minimize the $\mathcal{L}_{0}$-norm of $\alpha$. However, this target is unfortunately intractable. To facilitate the optimization, we propose to minimize the sum of entropy of $\alpha_{i \mid I}$ on each layer $I$, which is represented as:

$$
\mathcal{L}_{\alpha}^{(2)}=\sum_{I} \mathcal{H}\left(\alpha_{\cdot \mid I}\right)=\sum_{I} \sum_{i}-\alpha_{i \mid I} \cdot \log \left(\alpha_{i \mid I}\right)
$$

Theoretically, $\mathcal{L}_{\alpha}^{(2)}$ is minimized when there is only one instance of $\alpha$ remained on each layer (proved in Appendix B.3). This makes the final size of our sub-graph controllable, even when the super-graph is designed to be enormously large. Comparing with $\mathcal{L}_{0}$-norm of $\alpha$, this objective is differentiable and therefore enables most gradient-based optimizers.

## The Optimization

By combining the aforementioned two parallel objectives with one Lagrangian function, we can reformulate our goal as the following entropy-minimized objective function:

$$
\mathcal{L}_{\theta, \alpha}=\mathcal{L}_{\theta, \alpha}^{(1)}+\beta \mathcal{L}_{\alpha}^{(2)}, \text { s.t. } \beta \geq 0
$$

where $\beta$ is a non-negative Lagrangian multiplier. We perform the parameter updating with dual gradient descent, which alternates between the optimization of $\theta$ and $\alpha$. In this process, the $\alpha$ proactively ablates connections in the super-graph (Figure 2b), and the $\theta$ adjusts behavior of our sub-graph given its current structure. At the end of optimization, we remove most edges with negligible weights and eliminate all network blocks that are not in the path to the output layer. We retain two features in layer 1 for a fair comparison with our comparing baselines. Nevertheless, to manifest that our model is tiny in size, we retain only one component in both layer 2 and 3. This determines the ultimate structure of our sub-graph, which is denoted in Figure 2c. Theoretically, its representation power is guaranteed by the universal approximation theorem [Hornik et al., 1989]. Empirically, we observe that its performance remains competitive even when comparing with many strong baselines. ${ }^{3}$

### 4.2 Resource Consumption

In addition to the sparse connection of our sub-graph, there are several additional designs to further reduce its consumption on resources. First, although we adopt massive network blocks to implement the super-graph, all the basic operations are restricted to be in the set of \{linear, ReLU, summation\}. This enables us to implement all modules on embedding devices with no dependency on third-party libraries such as gemmlowp / ruy (required in TensorFlow Lite) or QNNPACK (required in PyTorch), which consume additional memory spaces. Second, we deliberately avoid using complex operators (such as convolution) that cause intensive computations in single-threaded programs. Instead, all our network blocks are chosen with moderate sizes of parameter and computation. This decreases our model's dependency on specialized devices such as GPU. We will quantitatively measure TinyLight's resource consumption in Section 5.3.

## 5 Experiments

This section presents experimental studies. Section 5.1 introduces related settings. Then, we evaluate TinyLight from both aspects of traffic efficiency in Section 5.2 and resource consumption in Section 5.3, which correspond to our two parallel objectives. We also provide an ablation study for the

[^3]|  | Hangzhou-1 |  | Hangzhou-2 |  | Hangzhou-3 |  |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- |
|  | Travel Time (sec./veh.) | Throughput (veh./min.) | Travel Time (sec./veh.) | Throughput (veh./min.) | Travel Time (sec./veh.) | Throughput (veh./min.) |
| EcoLight | $196.82_{ \pm 18.69}$ | $29.73_{ \pm 0.54}$ | $135.33_{ \pm 2.33}$ | $23.16_{ \pm 0.09}$ | $100.45_{ \pm 2.42}$ | $28.67_{ \pm 0.07}$ |
| FixedTime | $282.68_{ \pm 2.01}$ | $27.59_{ \pm 0.04}$ | $135.89_{ \pm 1.94}$ | $23.23_{ \pm 0.03}$ | $418.05_{ \pm 1.85}$ | $23.54_{ \pm 0.03}$ |
| MaxPressure | $121.23_{ \pm 3.07}$ | $31.19_{ \pm 0.09}$ | $138.72_{ \pm 1.75}$ | $23.10_{ \pm 0.05}$ | $103.98_{ \pm 2.41}$ | $28.62_{ \pm 0.05}$ |
| SOTL | $250.58_{ \pm 3.66}$ | $28.69_{ \pm 0.06}$ | $136.74_{ \pm 2.02}$ | $23.21_{ \pm 0.05}$ | $143.35_{ \pm 3.55}$ | $28.32_{ \pm 0.04}$ |
| CoLight | - | - | - | - | - | - |
| FRAP | $129.65_{ \pm 45.77}$ | $30.79_{ \pm 1.21}$ | $137.02_{ \pm 34.42}$ | $23.09_{ \pm 0.37}$ | $107.74_{ \pm 74.03}$ | $28.35_{ \pm 1.20}$ |
| MPLight | $128.61_{ \pm 62.28}$ | $30.81_{ \pm 1.16}$ | $121.87_{ \pm 1.28}$ | $23.24_{ \pm 0.06}$ | $82.48_{ \pm 1.26}$ | $28.73_{ \pm 0.05}$ |
| TLRP | $152.88_{ \pm 89.03}$ | $30.54_{ \pm 1.38}$ | $126.70_{ \pm 11.30}$ | $23.20_{ \pm 0.15}$ | $83.98_{ \pm 6.61}$ | $28.72_{ \pm 0.07}$ |
| TinyLight | $\mathbf{1 0 2 . 8 7}_{\text {± 2.98 }}$ | $\mathbf{3 1 . 3 6}_{ \pm 0.05}$ | $\mathbf{1 2 1 . 0 0}_{ \pm 0.85}$ | $\mathbf{2 3 . 2 5}_{\text {±0.04 }}$ | $\mathbf{8 1 . 7 9}_{ \pm 1.10}$ | $\mathbf{2 8 . 7 4}_{ \pm 0.07}$ |
|  | Atlanta |  | Jinan |  | Los Angeles |  |
|  | Travel Time (sec./veh.) | Throughput (veh./min.) | Travel Time (sec./veh.) | Throughput (veh./min.) | Travel Time (sec./veh.) | Throughput (veh./min.) |
| EcoLight | $303.07_{ \pm 14.93}$ | $47.63_{ \pm 5.26}$ | $384.43_{ \pm 9.64}$ | $92.08_{ \pm 0.79}$ | $659.01_{ \pm 16.36}$ | $19.53_{ \pm 1.12}$ |
| FixedTime | $297.13_{ \pm 3.19}$ | $49.26_{ \pm 0.53}$ | $457.21_{ \pm 2.12}$ | $86.27_{ \pm 0.17}$ | $682.55_{ \pm 2.59}$ | $17.76_{ \pm 0.27}$ |
| MaxPressure | $261.01_{ \pm 4.20}$ | $59.44_{ \pm 1.51}$ | $340.13_{ \pm 1.69}$ | $94.76_{ \pm 0.19}$ | $587.63_{ \pm 30.92}$ | $23.32_{ \pm 2.69}$ |
| SOTL | $416.88_{ \pm 8.13}$ | $8.46_{ \pm 2.22}$ | $424.67_{ \pm 2.44}$ | $90.02_{ \pm 0.22}$ | $624.19_{ \pm 29.48}$ | $21.81_{ \pm 3.99}$ |
| CoLight | - | - | $856.53_{ \pm 451.32}$ | $57.96_{ \pm 30.08}$ | - | - |
| FRAP | $258.21_{ \pm 18.27}$ | $\mathbf{6 3 . 4 9}_{ \pm 8.19}$ | $327.90_{ \pm 23.28}$ | $95.10_{ \pm 1.17}$ | $737.36_{ \pm 84.12}$ | $10.52_{ \pm 5.98}$ |
| MPLight | - | - | $\mathbf{2 9 7 . 0 0}_{+8.32}$ | $\mathbf{9 6 . 2 1}_{ \pm 0.48}$ | - | - |
| TLRP | $311.91_{ \pm 35.18}$ | $41.10_{ \pm 12.51}$ | $699.15_{ \pm 224.30}$ | $65.74_{ \pm 17.31}$ | $508.61_{ \pm 88.51}$ | $30.30_{ \pm 7.00}$ |
| TinyLight | $\mathbf{2 5 3 . 9 9}_{+8.08}$ | $62.16_{ \pm 3.77}$ | $310.62_{ \pm 3.68}$ | $95.79_{ \pm 0.39}$ | $\mathbf{4 8 9 . 9 3}_{ \pm 19.76}$ | $\mathbf{3 1 . 2 9}_{ \pm 2.73}$ |

Table 1: The performance of all models on six real-world road networks (sec. = second, veh. = vehicle, min. = minute).

sub-graph extraction of TinyLight in Section 5.4. The experiments are conducted on CityFlow [Zhang et al., 2019], an open-source simulator for realistic traffic environments.

### 5.1 Experimental Settings

Datasets. We evaluate our work on six road networks with real-world traffic flows, which are all publicly available. ${ }^{4}$ Figure 3 presents a top view of these road networks, including three single intersections from Hangzhou, one $5 \times 1$ network from Atlanta, one 4 × 3 network from Jinan and one 4 × 1 network from Los Angeles. For datasets of Atlanta and Los Angeles, the intersection structures are heterogeneous. This prevents some baselines that require all intersections to be homogeneous. The traffic flows of Hangzhou and Jinan are obtained by surveillance cameras, and those of Atlanta and Los Angeles are collected from open vehicle trajectory data. ${ }^{5}$ To measure the statistical variations of each model, we additionally create nine traffic flows for each road network, which are obtained by shifting the initial appearance time of all vehicles in the real-world records of traffic flow with a random noise $\Delta t \in[-60 s, 60 s]$.
Baselines. We adopt both rule-based ATSC solutions (EcoLight [Chauhan et al., 2020], FixedTime [Miller, 1963], MaxPressure [Varaiya, 2013] and SOTL [Cools et al., 2008]) and

[^4]DRL-based ones (CoLight [Wei et al., 2019b], FRAP [Zheng et al., 2019] and MPLight [Chen et al., 2020]) as our baselines. For the ablation study, we compare TinyLight with its variant that randomly selects paths to form the sub-graph, named TLRP (TinyLight with Random Path).

### 5.2 Traffic Efficiency

We measure the traffic efficiency of all models with two indexes: the travel time (per vehicle) and the throughput (per minute). The first index evaluates the average time required for a vehicle to complete its trip. The second index counts on average how many vehicles complete their trips in a minute. Both of these indexes are widely adopted in previous works on traffic signal control [Wei et al., 2020].

The results of all models on these two indexes are presented in Table 1. It can be observed that TinyLight achieves advanced performances on both indexes. Specifically, our model requires the lowest travel time on five datasets and holds the highest throughput on four of them. Even for datasets where TinyLight has not reached the best score, its performance still remains competitive. For instance, although the average throughput of TinyLight on Atlanta dataset is not the best, it only falls behind FRAP by a margin of 1.33 vehicle per minute. On Jinan dataset, it is also the closest one to MPLight, the baseline which obtains the highest scores. Please note that comparing with all other DRL-based works, TinyLight is implemented with significantly fewer resource
consumption (we will analyze this issue quantitatively in Section 5.3). Nevertheless, our model still reaches competitive performance on these road networks with real-world traffic demands. This supports the feasibility of TinyLight: to find a model that is both well-performed and tiny in size, letting it implementable on cheap devices with limited resources.

### 5.3 Resource Consumption

We analyze the resource consumption of each model with two criteria: storage and computation. They together determine the minimum configuration of the required device. We measure the model's storage by its parameter size and the model's computation by its amount of floating-point operations (FLOPs). These values are chosen because (i) they can be compared quantitatively, and (ii) they are independent of irrelevant conditions such as the clock rate or the optimization flags on compilers. These make them also frequently adopted in other resource-critic domains [Vaswani et al., 2017].

Figure 4 depicts the parameter sizes and FLOPs of each model on an intersection from Jinan dataset. ${ }^{6}$ The values are presented in a log-log plot and the normalized scores of travel time for each model are represented with bars on top of each model. Comparing with rule-based models, although TinyLight has slightly larger scales of storage and computation (but still in the capacity of our target MCU), its performance is on average better than them. This is because rule-based works highly rely on human experience and can be too rigid when dealing with dynamic traffic flows. Comparing with other DRL-based models, TinyLight requires significantly fewer resources. Its storage is diminished by our entropyminimized objective function, which ablates redundant edges proactively and makes its parameter size 19.32 times smaller than CoLight. As FRAP and MPLight are built up with convolutional operators, their parameters only exist in kernels and therefore are also small in scale. However, such operation incurs intensive parallel operations, which severely impact the model's response time (>1.5s on our target MCU) if GPU is not available. Instead, the computation of TinyLight is bounded by our super-graph, which intentionally avoids these complex operators and thus is 90.43 times smaller than FRAP and MPLight. To make these values more intuitive, we plot in Figure 4 the borderlines of 32KB ROM and 0.1s response time on ATmega328P (an MCU with merely 2KB RAM, 32KB ROM and a clock rate of 8MHz), and TinyLight is the only DRL-based work which satisfies both conditions. This manifests the applicability of TinyLight on devices with extremely limited resources.

### 5.4 Ablation Study

We attribute the performance of TinyLight to the procedure of sub-graph extraction, which helps us find a qualified policy network from massive candidates automatically. To support this argument, we further compare TinyLight with TLRP, a variant of itself that replaces the found path with randomly selected ones. Since many of our candidate features are obtained from previous works and our super-graph only involves

[^5]![](https://cdn.mathpix.com/cropped/5298b7e3-b173-4979-a925-1c0fa55d4540-06.jpg?height=556&width=713&top_left_y=189&top_left_x=1160)
Figure 4: Log-log plot for each model's resource consumption. The bar on top of each model denotes its normalized score of travel time.

basic operations, TLRP can be regarded as a model that is empirically designed with the constraint of limited resources. It can be concluded from Table 1 that the variance of TLRP is much higher than that of TinyLight. For example, the variance of TLRP's travel time on Jinan dataset is 60.95 times higher than TinyLight. This reflects that manually designing a fixed network structure to fit all specific intersections is challenging. In contrast, TinyLight is able to adjust itself more smoothly to different intersections, as the model structure is automatically determined by the real traffic flows.

## 6 Conclusion

This paper presents TinyLight, the first DRL-based ATSC model that is designed for devices with extremely limited resources. We first construct a super-graph to cover a wide range of sub-graphs that are compatible with resource-limited devices. Then, we ablate edges in the super-graph automatically with an entropy-minimized objective function. This enables TinyLight to work on a standalone MCU with merely KB of memory and mediocre clock rate, which costs less than \$5. We evaluate TinyLight on multiple road networks with real-world traffic demands and achieve competitive performance with significantly fewer resources. As traffic signal control is a field with broad application background, our work provides a feasible solution to apply ATSC on scenarios with limited budgets. Besides, our methodology can be trivially generalized to a wide range of fields that are cost sensitive.

We also acknowledge the limitations of our current solution and would like to point out some future directions for improvement. First, although TinyLight can be implemented on embedding devices, its training still requires generalpurposed machines. We expect the training won't be frequent as traffic pattern often repeats periodically. However, a better idea is to directly enable on-chip model re-training. Second, currently we are focusing on small-scaled problems as our interested scenarios are those with limited budgets. However, larger problems are also common in the world. Dealing with them is more challenging as the searching space is much wider. Therefore, a more effective sub-graph extraction method is expected under this condition [Yang et al., 2021].

## Acknowledgments

This work was supported by Natural Science Foundation of China (No. 61925603), The Key Research and Development Program of Zhejiang Province in China (2020C03004) and Zhejiang Lab.

## References

[Abdelgawad et al., 2015] Hossam Abdelgawad, Kasra Rezaee, Samah El-Tantawy, Baher Abdulhai, and Tamer Abdulazim. Assessment of adaptive traffic signal control using hardware in the loop simulation. In ITSC, 2015.
[Branco et al., 2019] Sérgio Branco, André G Ferreira, and Jorge Cabral. Machine learning in resource-scarce embedded systems, FPGAs, and end-devices: A survey. Electronics, 8(11), 2019.
[Chauhan et al., 2020] Sachin Chauhan, Kashish Bansal, and Rijurekha Sen. EcoLight: Intersection control in developing regions under extreme budget and network constraints. In NeurIPS, 2020.
[Chen et al., 2020] Chacha Chen, Hua Wei, Nan Xu, Guanjie Zheng, Ming Yang, Yuanhao Xiong, Kai Xu, and Zhenhui Li. Toward a thousand lights: Decentralized deep reinforcement learning for large-scale traffic signal control. In AAAI, 2020.
[Cools et al., 2008] Seung-Bae Cools, Carlos Gershenson, and Bart D'Hooghe. Self-organizing traffic lights: A realistic simulation. In Advances in Applied Self-organizing Systems. 2008.
[Elefteriadou et al., 2019] Lily Elefteriadou, Pruthvi Manjunatha, Sivaramakrishnan Srinivasan, Scott Washburn, Yafeng Yin, Xi Duan, Marian Ankomah, Yinan Zheng, Thomas Chase, Tyler Valila, et al. Before and afterimplementation studies of advanced signal control technologies in Florida. Technical report, 2019.
[Elsken et al., 2019] Thomas Elsken, Jan Hendrik Metzen, and Frank Hutter. Neural architecture search: A survey. JMLR, 20(1), 2019.
[Hornik et al., 1989] Kurt Hornik, Maxwell B. Stinchcombe, and Halbert White. Multilayer feedforward networks are universal approximators. Neural Networks, 2(5), 1989.
[Hunt et al., 1981] PB Hunt, DI Robertson, RD Bretherton, and RI Winton. SCOOT - A traffic responsive method of coordinating signals. Technical report, 1981.
[Jiang et al., 2021] Qize Jiang, Jingze Li, Weiwei Sun, and Baihua Zheng. Dynamic lane traffic signal control with group attention and multi-timescale reinforcement learning. In IJCAI, 2021.
[Liu et al., 2020] Qianhui Liu, Haibo Ruan, Dong Xing, Huajin Tang, and Gang Pan. Effective AER object classification using segmented probability-maximization learning in spiking neural networks. In AAAI, 2020.
[Miller, 1963] Alan J Miller. Settings for fixed-cycle traffic signals. Journal of the Operational Research Society, 14(4), 1963.
[Oroojlooy et al., 2020] Afshin Oroojlooy, MohammadReza Nazari, Davood Hajinezhad, and Jorge Silva. AttendLight: Universal attention-based reinforcement learning model for traffic signal control. In NeurIPS, 2020.
[Rizzo et al., 2019] Stefano Giovanni Rizzo, Giovanna Vantini, and Sanjay Chawla. Time critic policy gradient methods for traffic signal control in complex and congested scenarios. In SIGKDD, 2019.
[Tang et al., 2019] Keshuang Tang, Manfred Boltze, Hideki Nakamura, and Zong Tian. Global Practices on Road Traffic Signal Control: Fixed-time Control at Isolated Intersections. Elsevier, 2019.
[Varaiya, 2013] Pravin Varaiya. The max-pressure controller for arbitrary networks of signalized intersections. In Advances in Dynamic Network Modeling in Complex Transportation Systems, volume 2 of Complex Networks and Dynamic Systems. Springer, 2013.
[Vaswani et al., 2017] Ashish Vaswani, Noam Shazeer, Niki Parmar, Jakob Uszkoreit, Llion Jones, Aidan N. Gomez, Lukasz Kaiser, and Illia Polosukhin. Attention is all you need. In NeurIPS, 2017.
[Wei et al., 2019a] Hua Wei, Chacha Chen, Guanjie Zheng, Kan Wu, Vikash V. Gayah, Kai Xu, and Zhenhui Li. PressLight: Learning max pressure control to coordinate traffic signals in arterial network. In SIGKDD, 2019.
[Wei et al., 2019b] Hua Wei, Nan Xu, Huichu Zhang, Guanjie Zheng, Xinshi Zang, Chacha Chen, Weinan Zhang, Yanmin Zhu, Kai Xu, and Zhenhui Li. CoLight: Learning network-level cooperation for traffic signal control. In CIKM, 2019.
[Wei et al., 2020] Hua Wei, Guanjie Zheng, Vikash V. Gayah, and Zhenhui Li. Recent advances in reinforcement learning for traffic signal control: A survey of models and evaluation. SIGKDD Explor., 22(2), 2020.
[Xing et al., 2021] Dong Xing, Qianhui Liu, Qian Zheng, and Gang Pan. Learning with generated teammates to achieve type-free ad-hoc teamwork. In IJCAI, 2021.
[Yang et al., 2021] Long Yang, Qian Zheng, and Gang Pan. Sample complexity of policy gradient finding secondorder stationary points. In AAAI, 2021.
[Yu et al., 2020] Zhengxu Yu, Shuxian Liang, Long Wei, Zhongming Jin, Jianqiang Huang, Deng Cai, Xiaofei He, and Xian-Sheng Hua. MaCAR: Urban traffic light control via active multi-agent communication and action rectification. In IJCAI, 2020.
[Zhang et al., 2019] Huichu Zhang, Siyuan Feng, Chang Liu, Yaoyao Ding, Yichen Zhu, Zihan Zhou, Weinan Zhang, Yong Yu, Haiming Jin, and Zhenhui Li. CityFlow: A multi-agent reinforcement learning environment for large scale city traffic scenario. In $W W W, 2019$.
[Zheng et al., 2019] Guanjie Zheng, Yuanhao Xiong, Xinshi Zang, Jie Feng, Hua Wei, Huichu Zhang, Yong Li, Kai Xu, and Zhenhui Li. Learning phase competition for traffic signal control. In CIKM, 2019.

## A The Covered Features

## A. 1 The Formal Term Definitions

Before diving into the details, we first define some basic notations to let the definition of our features be more clear. To avoid confusion, we use bold letters to denote sets, and plain letters to denote elements in the set. Some notations are slightly abused to let the definitions more straightforward.
Definition 1 (Intersection, road and lane). An intersection $I$ includes multiple incoming roads $\mathbf{R}_{\mathrm{in}}=\left\{R_{\mathrm{in}}^{1}, R_{\mathrm{in}}^{2}, \cdots\right\} \subset I$ and outgoing roads $\mathbf{R}_{\text {out }}=\left\{R_{\text {out }}^{1}, R_{\text {out }}^{2}, \cdots\right\} \subset I$. The set of all roads that connects to the intersection $I$ is defined as $\mathbf{R}=\mathbf{R}_{\text {in }} \cup$ $\mathbf{R}_{\text {out }} \subset I$. For each incoming road $R_{\mathrm{in}} \in \mathbf{R}_{\mathrm{in}}$, there may exist multiple parallel incoming lanes $\mathbf{L}_{\mathrm{in}}=\left\{L_{\mathrm{in}}^{1}, L_{\mathrm{in}}^{2}, \cdots\right\} \subseteq R_{\mathrm{in}}$. Similarly, there may exist multiple outgoing lanes $\mathbf{L}_{\text {out }}=\left\{L_{\text {out }}^{1}, L_{\text {out }}^{2}, \cdots\right\} \subseteq R_{\text {out }}$ for each outgoing road $R_{\text {out }} \in \mathbf{R}_{\text {out }}$.

It is apparent that intersection, road and lane depict the road network from three different scales. Given the above definitions, we can now define (i) the set of lane links for the current intersection where vehicles can drive, and (ii) the phase which is used to operate the intersection.
Definition 2 (Lane link). A lane link $L_{\text {link }}$ consists of a pair of incoming lane and outgoing lane, denoted as $L_{\text {link }}=$ $\left\{L_{\mathrm{in}}, L_{\mathrm{out}}\right\}$. We only consider the set of valid lane links $\mathbf{L}_{\mathrm{link}}$, where vehicles are allowed to drive from the incoming lane $L_{\text {in }}$ to the outgoing lane $L_{\text {out }}$.
Definition 3 (Phase). A phase $P$ allows vehicles from a set of lane links $\mathbf{L}_{\text {link }}$ to pass through the intersection without introducing any right-of-way conflict. We denote the mapping from phase to passable lane links as $P(I)=\mathbf{L}_{\text {link }}$. Given an intersection $I$, the set of all feasible phases $\mathbf{P}=\left\{P^{1}, P^{2}, \cdots\right\}$ can be determined beforehand.

![](https://cdn.mathpix.com/cropped/5298b7e3-b173-4979-a925-1c0fa55d4540-08.jpg?height=238&width=1387&top_left_y=1052&top_left_x=369)
Figure 5: A diagram for the term relationship in our multi-scaled feature extractor.

Figure 5 depicts the relationship of aforementioned terms. We then define some basic functions to fetch the required information for our road network, which make the following illustrations more straightforward.
Definition 4 (Vehicle). The function $f_{\text {veh }} .(x)$ returns the set of vehicles for $x$, where $x$ can be any lane, road or intersection.
Definition 5 (Speed). The function $f_{\text {spd }}$. (v) returns the current speed of vehicle $v$.
Definition 6 (Delay). The function $f_{\text {delay }}(L)$ returns the estimated delay for lane $L$ when comparing with the ideal condition without any traffic congestion.
Definition 7 (Waiting time). The function $f_{\text {wait }}(v)$ returns the waiting time for vehicle $v$ since its last stop.
Definition 8 (Travel time). The function $f_{\mathrm{tt}} .(v)$ returns the travel time of vehicle $v$.
Definition 9 (Bitmap image). The function $f_{\mathrm{img} .}(I)$ returns a bitmap representation for the intersection $I$.

## A. 2 The List of Covered Features

Here we provide the complete list of candidate features implemented in our work. Some of them also appear in previous DRL-based works (c.f. [Wei et al., 2020] for an up-to-date survey), and the others are their natural extensions under different scales.

1. lane_2_num_vehicle: the mapping from each lane to the number of vehicles on that lane, defined as:
$$
F_{1}=\left\{L \leadsto\left|f_{\text {veh. }}(L)\right| \mid \forall L \in \mathbf{L}\right\}
$$
2. lane_2_num_waiting_vehicle: the mapping from each lane to the number of vehicles that are currently waiting on that lane, defined as:
$$
F_{2}=\left\{L \hookrightarrow\left|\left\{v \in f_{\text {veh. }}(L) \mid f_{\text {spd. }}(v)=0\right\}\right| \mid \forall L \in \mathbf{L}\right\}
$$
3. lane_2_sum_waiting_time: the mapping from each lane to the sum of waiting time of all vehicles on that lane since their last stop, defined as:
$$
F_{3}=\left\{L \hookrightarrow \sum f_{\text {wait }}(v), \forall v \in f_{\text {veh. }}(L) \mid \forall L \in \mathbf{L}\right\}
$$

4. lane_2_delay: the mapping from each lane to the estimated delay on that lane. Defined as:
$$
F_{4}=\left\{L \hookrightarrow f_{\text {delay }}(L) \mid \forall L \in \mathbf{L}\right\}
$$
5. lane_2_num_vehicle_seg_by_k: this feature first splits each lane into $K$ segments and then computes the mapping from each segment to the number of vehicles on that segment. Defined as:
$$
F_{5}=\left\{L^{k} \succ\left|f_{\text {veh. }}\left(L^{k}\right)\right| \mid \forall L \in \mathbf{L}, k \in[1, \cdots, K]\right\}
$$
6. inlane_2_num_vehicle: similar to lane_2_num_vehicle, but only consider incoming lanes. Defined as:
$$
F_{6}=\left\{L_{\text {in }} \succ\left|f_{\text {veh. }}\left(L_{\text {in }}\right)\right| \mid \forall L_{\text {in }} \in \mathbf{L}_{\text {in }}\right\}
$$
7. inlane_2_num_waiting_vehicle: similar to lane_2_num_waiting_vehicle, but only consider incoming lanes. Defined as:
$$
F_{7}=\left\{L_{\text {in }} \rightsquigarrow\left|\left\{v \in f_{\text {veh. }}\left(L_{\text {in }}\right) \mid f_{\text {spd. }}(v)=0\right\}\right| \mid \forall L_{\text {in }} \in \mathbf{L}_{\text {in }}\right\}
$$
8. inlane_2_sum_waiting_time: similar to lane_2_sum_waiting_time, but only consider incoming lanes. Defined as:
$$
F_{8}=\left\{L_{\text {in }} \succ \sum f_{\text {wait }}(v), \forall v \in f_{\text {veh. }}\left(L_{\text {in }}\right) \mid \forall L_{\text {in }} \in \mathbf{L}_{\text {in }}\right\}
$$
9. inlane_2_delay: similar to lane_2_delay, but only consider incoming lanes. Defined as:
$$
F_{9}=\left\{L_{\text {in }} \succ f_{\text {delay }}\left(L_{\text {in }}\right) \mid \forall L_{\text {in }} \in \mathbf{L}_{\text {in }}\right\}
$$
10. inlane_2_num_vehicle_seg_by_k: similar to lane_2_num_vehicle_seg_by_k, but only consider incoming lanes. Defined as:
$$
F_{10}=\left\{L_{\mathrm{in}}^{k} \hookrightarrow\left|f_{\mathrm{veh} .}\left(L_{\mathrm{in}}^{k}\right)\right| \mid \forall L_{\mathrm{in}} \in \mathbf{L}_{\mathrm{in}}, k \in[1, \cdots, K]\right\}
$$
11. inlane_2_pressure: the mapping from each incoming lane to its pressure. Defined as:
$$
F_{11}=\left\{L_{\text {in }} \succ \sum\left(f_{\text {veh. }}\left(L_{\text {out }}\right)-f_{\text {veh. }}\left(L_{\text {in }}\right)\right) \text { where }\left\{L_{\text {in }}, L_{\text {out }}\right\} \in \mathbf{L}_{\text {link }} \mid \forall L_{\text {in }} \in \mathbf{L}_{\text {in }}\right\}
$$
12. outlane_2_num_vehicle: similar to lane_2_num_vehicle, but only consider outgoing lanes. Defined as:
$$
F_{12}=\left\{L_{\text {out }} \succ\left|f_{\text {veh. }}\left(L_{\text {in }}\right)\right| \mid \forall L_{\text {out }} \in \mathbf{L}_{\text {out }}\right\}
$$
13. outlane_2_num_waiting_vehicle: similar to lane_2_num_waiting_vehicle, but only consider outgoing lanes. Defined as:
$$
F_{13}=\left\{L_{\text {out }} \rightsquigarrow\left|\left\{v \in f_{\text {veh. }}\left(L_{\text {out }}\right) \mid f_{\text {spd. }}(v)=0\right\}\right| \mid \forall L_{\text {out }} \in \mathbf{L}_{\text {out }}\right\}
$$
14. outlane_2_sum_waiting_vehicle: similar to lane_2_sum_waiting_vehicle, but only consider outgoing lanes. Defined as:
$$
F_{14}=\left\{L_{\text {out }} \succ \sum f_{\text {wait }}(v), \forall v \in f_{\text {veh. }}\left(L_{\text {out }}\right) \mid \forall L_{\text {out }} \in \mathbf{L}_{\text {out }}\right\}
$$
15. outlane_2_delay: similar to lane_2_delay, but only consider outgoing lanes. Defined as:
$$
F_{15}=\left\{L_{\text {out }} \hookrightarrow f_{\text {delay }}\left(L_{\text {out }}\right) \mid \forall L_{\text {out }} \in \mathbf{L}_{\text {out }}\right\}
$$
16. outlane_2_num_vehicle_seg_by_k: similar to lane_2_num_vehicle_seg_by_k, but only consider outgoing lanes. Defined as:
$$
F_{16}=\left\{L_{\text {out }}^{k} \rightsquigarrow\left|f_{\text {veh. }}\left(L_{\text {out }}^{k}\right)\right| \mid \forall L_{\text {out }} \in \mathbf{L}_{\text {out }}, k \in[1, \cdots, K]\right\}
$$
17. inroad_2_num_vehicle: the mapping from each incoming road to the number of vehicles on that road. Defined as:
$$
F_{17}=\left\{R_{\text {in }} \succ\left|f_{\text {veh. }}\left(R_{\text {in }}\right)\right| \mid \forall R_{\text {in }} \in \mathbf{R}_{\text {in }}\right\}
$$
18. inroad_2_num_waiting_vehicle: the mapping from each incoming road to the number of vehicles that are waiting on that road. Defined as:
$$
F_{18}=\left\{R_{\mathrm{in}} \succ\left|\left\{v \in f_{\mathrm{veh} .}\left(R_{\mathrm{in}}\right) \mid f_{\mathrm{spd} .}(v)=0\right\}\right| \mid \forall R_{\mathrm{in}} \in \mathbf{R}_{\mathrm{in}}\right\}
$$
19. inroad_2_sum_waiting_time: the mapping from each incoming road to the sum of waiting time of all vehicles on that road since their last stop. Defined as:
$$
F_{19}=\left\{R_{\text {in }} \succ \sum f_{\text {wait }}(v), \forall v \in f_{\text {veh. }}\left(R_{\text {in }}\right) \mid \forall R_{\text {in }} \in \mathbf{R}_{\text {in }}\right\}
$$

20. inroad_2_delay: the mapping from each incoming road to the average delay of all lanes on that road. Defined as:
$$
F_{20}=\left\{R_{\text {in }} \succ f_{\text {delay }}\left(R_{\text {in }}\right) \mid \forall R_{\text {in }} \in \mathbf{R}_{\text {in }}\right\}
$$
21. phase_2_num_vehicle: the mapping from each phase to the number of vehicles that have the right of way under that phase. Defined as:
$$
F_{21}=\left\{P \hookrightarrow \sum f_{\text {veh. }}\left(L_{\text {link }}\right), \forall L_{\text {link }} \in P(I) \mid \forall P \in \mathbf{P}\right\}
$$
22. phase_2_num_waiting_vehicle: the mapping from each phase to the number of vehicles that will terminate their waiting state under that phase. Defined as:
$$
F_{22}=\left\{P \hookrightarrow\left|\left\{v \in P(I) \mid f_{\text {spd. }}(v)=0\right\}\right| \mid \forall P \in \mathbf{P}\right\}
$$
23. phase_2_sum_waiting_time: the mapping from each phase to the sum of waiting time for all vehicles that are about to obtain the right of way under that phase. Defined as:
$$
F_{23}=\left\{P \hookrightarrow \sum f_{\text {wait }}(v), \forall v \in P(I) \mid \forall P \in \mathbf{P}\right\}
$$
24. phase_2_delay: the mapping from each phase to the average delay of all lanes that have the right of way under that phase. Defined as:
$$
F_{24}=\left\{P \hookrightarrow f_{\text {delay }}(P(I)) \mid \forall P \in \mathbf{P}\right\}
$$
25. phase_2_pressure: the mapping from each phase to the average pressure over all lane links that have the right of way under that phase. Defined as:
$$
F_{25}=\left\{P \hookrightarrow \sum\left(f_{\text {veh. }}\left(L_{\text {out }}\right)-f_{\text {veh. }}\left(L_{\text {in }}\right)\right) \text { where }\left\{L_{\text {in }}, L_{\text {out }}\right\} \in P(I) \mid \forall P \in \mathbf{P}\right\}
$$
26. inter_2_num_vehicle: the total number of vehicles on that intersection. Defined as:
$$
F_{26}=\left\{I \rightsquigarrow\left|f_{\text {veh. }}(I)\right| \mid \forall I \in \mathbf{I}\right\}
$$
27. inter_2_num_waiting_vehicle: the total number of vehicles that are waiting on that intersection. Defined as:
$$
F_{27}=\left\{I \hookrightarrow\left|\left\{v \in f_{\text {veh. }}(I) \mid f_{\text {spd. }}(v)=0\right\}\right| \mid \forall I \in \mathbf{I}\right\}
$$
28. inter_2_sum_waiting_time: the sum of waiting time of all vehicles on that intersection since their last halt. Defined as:
$$
F_{28}=\left\{I \hookrightarrow \sum f_{\text {wait }}(v), \forall v \in f_{\text {veh. }}(I) \mid \forall I \in \mathbf{I}\right\}
$$
29. inter_2_delay: the average delay of all lanes on that intersection. Defined as:
$$
F_{29}=\left\{I \rightsquigarrow f_{\text {delay }}(I) \mid \forall I \in \mathbf{I}\right\}
$$
30. inter_2_pressure: the average pressure of all lane links on that intersection. Defined as:
$$
F_{30}=\left\{I \hookrightarrow \sum\left(f_{\text {veh. }}\left(L_{\text {out }}\right)-f_{\text {veh. }}\left(L_{\text {in }}\right)\right) \text { where }\left\{L_{\text {in }}, L_{\text {out }}\right\} \in I \mid \forall I \in \mathbf{I}\right\}
$$
31. inter_2_vehicle_position_image: an image for the position of all vehicles on that intersection. Defined as:
$$
F_{31}=\left\{I \hookrightarrow f_{\mathrm{img}}(I) \mid \forall I \in \mathbf{I}\right\}
$$
32. inter_2_current_phase: the one-hot representation of current phase on that intersection. ${ }^{7}$ Defined as:
$$
F_{32}=\left\{I \hookrightarrow\left[\mathbf{1}\left(P_{i=1}\right), \mathbf{1}\left(P_{i=2}\right), \cdots, \mathbf{1}\left(P_{i=|P|}\right)\right] \mid \forall I \in \mathbf{I}\right\}
$$
33. inter_2_phase_has_changed: an indicator to show that whether the phase has been changed at last time. ${ }^{8}$ Defined as:
$$
F_{33}=\left\{I \rightsquigarrow \mathbf{1}\left(P^{t-1}(I)=P^{t}(I)\right) \mid \forall I \in \mathbf{I}\right\}
$$
34. inter_2_num_passed_vehicle_since_last_action: the total number of vehicles that pass the intersection from last action to now. Defined as:
$$
F_{34}=\left\{I \hookrightarrow\left|f_{\text {veh. }}^{t}(I)\right|-\left|f_{\text {veh. }}^{t-1}(I)\right| \mid \forall I \in \mathbf{I}\right\}
$$
35. inter_2_sum_travel_time_since_last_action: the total sum of travel time for vehicles that pass the intersection from last time to now. Defined as:
$$
F_{35}=\left\{I \hookrightarrow \sum f_{\mathrm{tt}}(v) \text { where } v \in I^{t-1} \text { and } v \notin I^{t} \mid \forall I \in \mathbf{I}\right\}
$$
36. lanelink_2_pressure: the mapping from each lane link to its pressure. Defined as:
$$
F_{36}=\left\{L_{\text {link }}=\left\{L_{\text {in }}, L_{\text {out }}\right\} \succ\left|f_{\text {veh. }}\left(L_{\text {out }}\right)\right|-\left|f_{\text {veh. }}\left(L_{\text {in }}\right)\right| \mid \forall L_{\text {link }} \in I\right\}
$$
37. lanelink_2_num_vehicle: the mapping from each lane link to the number of vehicles on that lane link. Defined as:
$$
F_{37}=\left\{L_{\text {link }}=\left\{L_{\text {in }}, L_{\text {out }}\right\} \succ\left|f_{\text {veh. }}\left(L_{\text {link }}\right)\right| \mid \forall L_{\text {link }} \in I\right\}
$$
[^6]
## B Model Specification

## B. 1 The Pseudo Code

The pseudo code for our implementation is presented in Algorithm 1.

```
Algorithm 1 TinyLight
Input: \(\mathcal{G}_{\text {super }}\) (the super-graph)
Output: \(\mathcal{G}_{\text {sub }}\) (the sub-graph)
    /* Search the sub-graph */
    while not converged at episode \(j\) do
        Reset the environment env
        while episode \(j\) has not terminated at time \(t\) do
            \(a_{t}=\mathcal{G}_{\text {super }}\left(\mathbf{s}_{t}\right) \quad\) ▷ Sample a phase \(a_{t}\) from \(\mathcal{G}_{\text {super }}\)
            \(\mathbf{s}_{t^{\prime}}, r_{t}=\) env.step \(\left(a_{t}\right) \quad \triangleright\) Interact with the env
            Update the replay buffer
            if samples are sufficient then
                Sample a mini-batch \(\mathcal{S}\) from the replay buffer
                Update \(\theta\) by: \(\quad \triangleright\) Objective 1: improve the performance of \(\mathcal{G}_{\text {sub }}\)
                    \(\theta \leftarrow \arg \min _{\theta} \mathcal{L}_{\theta, \alpha}^{(1)}=\mathbb{E}_{\mathcal{S}}\left[\left(r_{t}+\gamma \max _{a_{t+1}} Q_{\theta, \alpha}\left(\mathbf{s}_{t+1}, a_{t+1}\right)-Q_{\theta, \alpha}\left(\mathbf{s}_{t}, a_{t}\right)\right)^{2}\right]\)
                        ▷ Objective 2: diminish the size of \(\mathcal{G}_{\text {sub }}\)
                \(\alpha \leftarrow \arg \min _{\alpha} \mathcal{L}_{\theta, \alpha}^{(1)}+\beta \mathcal{L}_{\alpha}^{(2)}=\mathbb{E}_{\mathcal{S}}\left[\left(r_{t}+\gamma \max _{a_{t^{\prime}}} Q_{\theta, \alpha}\left(\mathbf{s}_{t^{\prime}}, a_{t^{\prime}}\right)-Q_{\theta, \alpha}\left(\mathbf{s}_{t}, a_{t}\right)\right)^{2}\right]+\beta \sum_{I} \sum_{i}-\alpha_{i \mid I} \cdot \log \left(\alpha_{i \mid I}\right)\)
                Update the target network
            end if
        end while
        Update the exploration rate \(\epsilon\)
    end while
    /* Refine the sug-graph */
    Extract the sub-graph \(\mathcal{G}_{\text {sub }}\) from \(\mathcal{G}_{\text {super }}\) according to the value of \(\alpha\) on each layer
    while not converged at episode \(j\) do
        Reset the environment env
        while episode \(j\) has not terminated at time \(t\) do
            \(a_{t}=\mathcal{G}_{\text {sub }}\left(\mathbf{s}_{t}\right) \quad\) □ Sample a phase \(a_{t}\) from \(\mathcal{G}_{\text {sub }}\)
            \(\mathbf{s}_{t^{\prime}}, r_{t}=\) env.step \(\left(a_{t}\right) \quad \triangleright\) Interact with the env
            Update replay buffer
            Sample a mini-batch \(\mathcal{S}\) and update \(\theta\) by Eq. \(1 \quad \triangleright\) Refine the sub-graph \(\mathcal{G}_{\text {sub }}\)
        end while
    end while
    return solution
```


## B. 2 Proof for the Existence of Sub-Graph

Theorem 1. Given the structure of our super-graph and the constraint of $\alpha$, there is at least one path that traverses from input to output layer. (Section 4.1)

Proof. This conclusion can be proved by induction. Let's denote $\mathcal{G}_{\text {sub }}^{N}$ as a sub-graph with $N$ layers. If $N=2$ and $\alpha_{i \mid I=1}$ is remained, it is apparent that the $i$-th component in layer 1 leads to all components in layer 2. If $N=M+1$ and $\alpha_{m \mid M}$ is remained, the $m$-th component in layer $M$ leads to all components in layer $N$. As we have a path that begins from input layer and ends at all components in layer $M$, it can be certainly extended to layer $N$. $\square$

## B. 3 Proof for the Sparsity of Sub-Graph

Theorem 2. $\mathcal{L}_{\alpha}^{(2)}$ is minimal when there is only one instance of $\alpha_{. \mid I}$ that is remained on each layer I. (Section 4.1)
Proof. As we restrict all $\alpha$ to be non-negative and their sum equals to 1 on each layer, each term of $\mathcal{L}_{\alpha}^{(2)}$ is greater or equal to zero, that is:

$$
-\alpha_{i \mid I} \cdot \log \left(\alpha_{i \mid I}\right) \geq 0, \forall i, \forall I
$$

Therefore, $\mathcal{L}_{\alpha}^{(2)}$ is minimal when all of its terms are zero, which means each $\alpha$ has to be either zero or one. Under the constraint of $\alpha$, this condition is satisfied only when there is one instance of $\alpha$ that is remained on each layer. $\square$

## B. 4 The Hyperparameters

Table 2 lists the set of hyperparameters in our experiments. Most of these hyperparameters are common in previous DRL-based ATSC works [Wei et al., 2020]. For TinyLight, the values for $D_{L_{2}}$ and $D_{L_{3}}$ are empirically determined with the principle that they are neither too small (to ensure the representation power of the policy network) nor too large (to decrease the resource consumption).

| Symbol | Value | Description |
| :--- | :--- | :--- |
| (1) Parameters for all models. |  |  |
| $-B$ | 100,000 | The maximal size of replay buffer. |
| $-M$ | 32 | The minibatch size for training. |
| $-\gamma$ | 0.9 | The discount factor for future rewards. |
| $-\epsilon$ | 0.0~0.1 | The exploration rate, decreasing with respect to the number of episodes. |
| $-\tau$ | 0.1 | The update ratio for the target Q-network. |
| - lr | $1 \mathrm{e}-3$ | The learning rate. |
| (2) Parameters for TinyLight. |  |  |
| $-\beta$ | 16.0 | The weight of penalty term for the entropy of $\alpha$. |
| $-D_{L_{2}}$ | [16, 18, 20, 22, 24] | The list of output dimensions for layer 2 components in the super-graph. |
| $-D_{L_{3}}$ | [16, 18, 20, 22, 24] | The list of output dimensions for layer 3 components in the super-graph. |

Table 2: The list of hyperparameters in our experiments.

## B. 5 The Training Environment

The experiments are conducted on an Ubuntu 16.04 workstation with 32 CPU cores (Intel Xeon E5-2620), 160G memory and 4 GPU cards (Titan-Xp). All our software dependencies are listed in the README file of our source code, attached in another supplementary material. The evaluation on hardware is performed on an Arduino UNO Rev3 ${ }^{9}$ board, with ATmega328P ${ }^{10}$ as the default MCU (Figure 6). All the experimental results are performed on 10 parallel runs to obtain the distributional information. The training time for each intersection takes about 0.75 hour. The inference time of TinyLight (with post-training quantization) on ATmega328P is about 18.78ms per decision.

![](https://cdn.mathpix.com/cropped/5298b7e3-b173-4979-a925-1c0fa55d4540-12.jpg?height=407&width=857&top_left_y=1796&top_left_x=633)
Figure 6: The Arduino UNO Rev3 and the ATmega328P (source image from Arduino's official website).

[^7]
## C Resource Consumption of Each Model

This section provides a detailed list of parameter size and FLOPs (floating point operations) for each model. Section C. 1 enumerates the relevant atomic structures and operations. From Section C. 2 to C.9, we elaborate on the detailed implementation of CoLight [Wei et al., 2019b], EcoLight [Chauhan et al., 2020], FixedTime [Miller, 1963], FRAP [Zheng et al., 2019], MaxPressure [Varaiya, 2013], MPLight [Chen et al., 2020], SOTL [Cools et al., 2008] and TinyLight (this work), respectively. To make our comparison more intuitive, we choose one intersection from Jinan dataset to instantiate the parameter size and FLOPs of each model. Table 3 shows the meta information of this intersection.

| Symbol | Value | Description |
| :--- | :--- | :--- |
| $L_{\text {in }}$ | 12 | The number of incoming lanes. |
| $L_{\text {out }}$ | 12 | The number of outgoing lanes. |
| $P$ | 9 | The number of feasible phases. |
| $L_{\text {link }}$ | 36 | The number of lane-links. Each lane-link includes an incoming lane and an outgoing lane. |
| $N$ | 5 | The total number of relevant intersections, including the target intersection and all its adjacent intersections. |

Table 3: The meta information of our chosen intersection from Jinan dataset.

## C. 1 Atomic structures and operations

Table 4 lists the parameter size and FLOPs of relevant atomic structures and operations. The signature of each structure (operation) follows the PyTorch API, with some modifications to make the representation of parameter size and FLOPs more clear. The structures (Linear and Conv2d) have names that begin with a capital letter. The operations (relu, matmul and softmax) have names that are fully lowercase, and they have no parameters. For each structure (operation), its FLOPs are counted by the number of floating point arithmetic, such as addition, subtraction, multiplication, division, comparison and exponentiation. We focus on the on-device performance of each model at runtime. Therefore, it is assumed that the input of each model is a single instance, i.e., a mini-batch with a capacity of 1.

| Structure/Operation | Parameter Size | FLOPs |
| :--- | :--- | :--- |
| (1) Linear(in_features $=F_{\text {in }}$, out_features $=F_{\text {out }}$ ) | $\left(F_{\text {in }}+1\right) \times F_{\text {out }}$ | $\left(2 \times F_{\text {in }}+1\right) \times F_{\text {out }}$ |
| (2) Conv2d(in_channels $=C_{\text {in }}$, out_channels $=C_{\text {out }}$, in_width $=W_{\text {in }}$, in_height $=H_{\text {in }}$, kernel_size $=1 \times 1$ ) | $\left(C_{\text {in }}+1\right) \times C_{\text {out }}$ | $\left(2 \times C_{\text {in }}+1\right) \times C_{\text {out }} \times H_{\text {in }} \times W_{\text {in }}$ |
| (3) relu(features $=F$ ) | - | $2 \times F$ |
| (4) matmul(input= Mat $_{X \times Y}$, other= Mat $_{Y \times Z}$ ) | - | $2 \times Y \times X \times Z$ |
| (5) softmax $($ features $=F)$ | - | $3 \times F$ |

Table 4: The parameter size and FLOPs of relevant atomic structures and operations.

The following are supplementary notes to Table 4:

- Linear: The weight matrix occupies a size of $F_{\text {in }} \times F_{\text {out }}$ and the bias occupies a size of $F_{\text {out }}$. For each output feature, the computation involves 1 multiplication and 1 addition on each dimension of input feature (with the weight matrix) and 1 addition for the bias.
- Conv2d: For the implementation of each comparing model, only Conv2d with kernel size 1 × 1 is involved. For all elements in the output, the convolution kernel is shared, but the computation is performed separately. This makes the parameter size of Conv2d similar to that of Linear with $C_{\text {in }}$ input feature and $C_{\text {out }}$ output feature. However, its FLOPs are scaled by a factor of $H_{\text {in }} \times W_{\text {in }}$ because of its separated computation.
- relu: For each feature, the computation involves 1 comparison and 1 assignment.

- matmul: For each element of the output matrix, the computation involves $Y$ multiplications and $Y$ additions. The output matrix has $X \times Z$ elements in total.
- softmax: The computation involves $F$ exponentiations, $F$ additions and $F$ divisions.

## C. 2 CoLight

CoLight [Wei et al., 2019b] incorporates the influences of neighboring intersections to facilitate the decision making of target intersection. The authors implement this idea with an index-free graph attention network, whose parameters are shared among all the intersections to reduce the model size. Table 5 lists the meta information of CoLight, which is obtained from the original paper and its released code ${ }^{11}$. The number of attention head is set to 5 according to the experiments in Section 5.7.3 of [Wei et al., 2019b]. Under this setup, the parameter size and FLOPs of CoLight are presented in Table 6 and 7, respectively.

| Symbol | Value | Description |
| :--- | :--- | :--- |
| $D_{\text {emb. }}$ | 32 | The dimension of observation embedding. |
| $D_{\text {att. }}$ | 32 | The dimension of each attention head. |
| $D_{\text {rep. }}$ | 32 | The dimension of hidden representation. |
| $H$ | 5 | The number of attention head. |

Table 5: The meta information of CoLight.

| Description | Parameter Size | Instantiation |
| :--- | :--- | :--- |
| (1) The observation embedding layer. |  |  |
| - Layer 1 to layer 2 | Linear( $\left[L_{\text {in }}, L_{\text {out }}, P\right], D_{\text {emb. }}$ ) | $34 \times 32=1,088$ |
| - Layer 2 to layer 3 | Linear $\left(D_{\text {emb }}, D_{\text {emb }}.\right)$ | $33 \times 32=1,056$ |
| (2) The mapping of observation embedding to $H$ attention heads. |  |  |
| $-H$ heads | Linear $\left(D_{\text {emb. }}, D_{\text {att. }}\right) \times H$ | $33 \times 32 \times 5=5,280$ |
| 3 The mapping of $N$ neighbor embeddings to $H$ attention heads. |  |  |
| $-H$ heads | Linear $\left(D_{\text {emb. }}, D_{\text {att. }}\right) \times H$ | $33 \times 32 \times 5=5,280$ |
| (4) The mapping of embedding to hidden representation w.r.t. each attention head. |  |  |
| $-H$ heads | Linear $\left(D_{\text {emb. }}, D_{\text {rep. }}\right) \times H$ | $33 \times 32 \times 5=5,280$ |
| 5 The Q-value prediction layer. |  |  |
| - Layer 1 to layer 2 | Linear $\left(D_{\text {rep }}, D_{\text {rep }}.\right)$ | $33 \times 32=1,056$ |
| - Layer 2 to layer 3 | Linear $\left(D_{\text {rep }}, P\right)$ | $33 \times 9=297$ |
| Total <br> 19,337 |  |  |

Table 6: The parameter size of CoLight.

## C. 3 EcoLight

EcoLight [Chauhan et al., 2020] is designed for scenarios with extreme budget and network constraints, which partially shares the goal of TinyLight. The authors first construct a model that has a moderate size of parameters. Then, for the deployment in reality, they replace the model with a series of artificially designed thresholds. This simplifies the deployment. However, it also limits the model's representation power. In this work, we report the result of the original version of EcoLight (defined in Section 3 of [Chauhan et al., 2020]), which stands for its upperbound performance. This version takes two features as input, which are the traffic density on lanes with green signal and red signal, respectively. Its network is constructed with four fully-connected layers. The first layer is the input feature, and the remaining three layers have a shape of 10, 10 and 2, respectively. We present the parameter size and FLOPs of EcoLight in Table 8 and 9.

## C. 4 FixedTime

FixedTime [Miller, 1963] switches phases with regular and consistent intervals, which is widely adopted in the real world. The idea of FixedTime can be realized with a simple digital timer. Therefore, its parameter size and FLOPs are ignored in this work.

[^8]| Description | FLOPs | Instantiation |
| :--- | :--- | :--- |
| (1) The observation embedding layer. |  |  |
| - Layers for the target<br>- Layers for its neighbors | relu(Linear( $\left.\left[L_{\text {in }+ \text { out }}, P\right], D_{\text {emb. }}\right)$ ) relu(Linear $\left(D_{\text {emb }}, D_{\text {emb }}.\right)$ ) $\left.\begin{array}{l}\operatorname{relu}\left(\operatorname{Linear}\left(\left[L_{\text {in }+ \text { out }}, P\right], D_{\text {emb }} .\right)\right) \\ \operatorname{relu}\left(\operatorname{Linear}\left(D_{\text {emb }}, D_{\text {emb } .}\right)\right)\end{array}\right\} \times(N-1)$ | $\begin{array}{r} 67 \times 32+64=2,208 \\ 65 \times 32+64=2,144 \\ (2,208+2,144) \times 4 \\ =17,408 \end{array}$ |
|  | (2) The mapping of observation embedding to $H$ attention heads.<br>- $H$ heads<br>relu(Linear $\left.\left(D_{\text {emb. }}, D_{\text {att. }}\right)\right) \times H$ | $2,144 \times 5=10,720$ |
| 3 The mapping of $N$ neighbor embeddings to $H$ attention heads. |  |  |
| - Dense layer<br>- Computing logits<br>- Softmax<br> | $\operatorname{relu}\left(\right.$ Linear $\left.\left(D_{\text {emb }}, D_{\text {att. }}\right)\right) \times N \left.\left.\underset{\operatorname{softmax}(\mathrm{N})}{\operatorname{mat} \operatorname{mul}\left(\operatorname{Mat}_{N \times D_{\text {att }}}\right.}, \operatorname{Mat}_{D_{\text {att } .} \times 1}\right)\right\} \times H$ | $\begin{array}{r} 10,720 \times 5=53,600 \\ 2 \times 32 \times 5 \times 5=1,600 \\ 3 \times 5 \times 5=75 \end{array}$ |
| 4 The mapping of embedding to hidden representation w.r.t. each attention head. |  |  |
| - Dense layer |  | $2,144 \times 5=10,720$ |
| - Weighting by attention | $\left.\begin{array}{l}\left.\text { relu(Linear }\left(D_{\text {emb }}, D_{\text {rep. }}\right)\right) \\ \operatorname{matmul}\left(\operatorname{Mat}_{1 \times N}, \operatorname{Mat}_{N \times D_{\text {rep. }}}\right)\end{array}\right\} \times H$ | $2 \times 32 \times 5 \times 5=1,600$ |
|  |  |  |
| 5 The Q-value prediction layer. |  |  |
| - Layer 1 to layer 2 | relu(Linear( $\left.D_{\text {rep }}, D_{\text {rep. }}\right)$ ) | $65 \times 32+64=2,144$ |
| - Layer 2 to layer 3 | Linear $\left(D_{\text {rep }}, P\right)$ | $65 \times 9=585$ |
| Total |  | 102,996 |

Table 7: The FLOPs of CoLight.

| Description | Parameter Size | Instantiation |
| :--- | :--- | :--- |
| Layer 1 to layer 2 | Linear(2, 10) | $(2+1) \times 10=30$ |
| Layer 2 to layer 3 | Linear(10, 10) | $(10+1) \times 10=110$ |
| Layer 3 to output layer | Linear(10, 2) | $(10+1) \times 2=22$ |
| Total |  | 162 |

Table 8: The parameter size of EcoLight.

| Description | FLOPs | Instantiation |
| :--- | :--- | :--- |
| Layer 1 to layer 2 | relu(Linear(2, 10)) | $(2 \times 2+3) \times 10=70$ |
| Layer 2 to layer 3 | relu(Linear(10, 10)) | $(2 \times 10+3) \times 10=230$ |
| Layer 3 to output layer | Linear(10, 2) | $(2 \times 10+1) \times 2=42$ |
| Total |  | 342 |

Table 9: The FLOPs of EcoLight.

## C. 5 FRAP

FRAP [Zheng et al., 2019] aims to improve the transportation efficiency with a procedure called phase competition. Briefly, this procedure compares phases in pairs and gives priority to the one with larger traffic movement. In this way, the model becomes invariant to symmetric operations such as flipping and rotation on the target intersection. To implement this idea, the authors design a cube to store the embedding of all phase pairs. Based on this cube, the relationships between each pair of competing phases are extracted with a series of 1 × 1 convolution kernels. We first list the meta information of FRAP in Table 10. Then, its parameter size and FLOPs are presented in Table 11 and 12, respectively. This implementation is in alignment with the authors' released code ${ }^{12}$.

[^9]| Symbol | Value | Description |
| :--- | :--- | :--- |
| $D_{\text {emb. }}$ | 4 | The dimension of observation embedding. |
| $D_{\text {rep }}$. | 16 | The dimension of hidden representation. |
| $D_{2 \times \text { rep }}$. | 32 | The total dimension of a pair of competing phases. |
| $D_{\text {conv. }}$ | 20 | The dimension of intermediate representation for the output of Conv2d. |

Table 10: The meta information of FRAP.

| Description | Parameter Size | Instantiation |
| :--- | :--- | :--- |
| (1) The observation embedding layer. |  |  |
| - Phase embedding | Linear(1, $D_{\text {emb }}$.) | $2 \times 4=8$ |
| - Vehicle embedding | Linear(1, $D_{\text {emb. }}$ ) | $2 \times 4=8$ |
| - Lane-link embedding | Linear $\left(\left[D_{\text {emb }}, D_{\text {emb }}.\right], D_{\text {rep }}.\right)$ | $9 \times 16=144$ |
| - Relationship embedding | Linear $\left(1, D_{\text {emb }}.\right)$ | $2 \times 4=8$ |
| (2) The convolution kernels. |  |  |
| - Pair of phases | Conv2d( $D_{2 \times \text { rep }}, D_{\text {conv }}$.) | $33 \times 20=660$ |
| - Competition mask | Conv2d $\left(D_{\text {emb } .}, D_{\text {conv } .}\right)$ | $5 \times 20=100$ |
| 3 The Q-value prediction layer. |  |  |
| - Layer 1 to layer 2 | Conv2d $\left(D_{\text {conv } .}, D_{\text {conv } .}\right)$ | $21 \times 20=420$ |
| - Layer 2 to layer 3 | Conv2d $\left(D_{\text {conv }}, 1\right)$ | $21 \times 1=21$ |
| Total |  | 1,369 |

Table 11: The parameter size of FRAP.

| Description | FLOPs | Instantiation |
| :--- | :--- | :--- |
| (1) The observation embedding layer. |  |  |
| - Phase embedding | relu(Linear( $\left.1, D_{\text {emb }}.\right)$ ) | $5 \times 4=20$ |
| - Vehicle embedding | relu(Linear( $1, D_{\text {emb }}$.)) | $5 \times 4=20$ |
| - Lane-link embedding | relu(Linear( $\left.\left[D_{\text {emb }}, D_{\text {emb }}.\right], D_{\text {rep. }}\right)$ ) | $19 \times 16=304$ |
| - Relationship embedding | relu(Linear( $1, D_{\text {emb } .}$ )) | $5 \times 4=20$ |
| (2) The convolution operation. |  |  |
| - Pair of phases | $\operatorname{Conv2d}\left(D_{2 \times \text { rep. }}, D_{\text {conv. }}, P, P-1\right)$ | $65 \times 20 \times 9 \times 8=93,600$ |
| - Competition mask | $\operatorname{Conv2d}\left(D_{\text {emb }}, D_{\text {conv. }}, P, P-1\right)$ | $9 \times 20 \times 9 \times 8=12,960$ |
| 3 The Q-value prediction layer. |  |  |
| - Layer 1 to layer 2 | $\operatorname{relu}\left(\operatorname{Conv2d}\left(D_{\text {conv. }}, D_{\text {conv. }}, P, P-1\right)\right)$ | $41 \times 20 \times 9 \times 8+2 \times 20 \times$ |
|  |  | $9 \times 8=61,920$ |
| - Layer 2 to layer 3 | $\operatorname{Conv2d}\left(D_{\text {conv }}, 1, P, P-1\right)$ | $41 \times 1 \times 9 \times 8=2,952$ |
| (4) Intermediate operations. |  |  |
| - Phase-based aggregation | matmul(Mat ${ }_{D_{\text {rep }} \times L_{\text {link }}}, \operatorname{Mat}_{L_{\text {link }} \times P}$ ) | $2 \times 36 \times 16 \times 9=10,368$ |
| - Mask over cube | $D_{\text {rep. }} \times P \times(P-1)$ | $20 \times 9 \times 8=1,440$ |
| - Summation over phase | $P \times(P-1)$ | $9 \times 8=72$ |
| Total |  | 183,676 |

Table 12: The FLOPs of FRAP.

## C. 6 MaxPressure

MaxPressure [Varaiya, 2013] is a rule-based model, which chooses next phase by the one with the largest pressure. This can be implemented with $P$ accumulators. Its computation involves $L_{\text {in }}+L_{\text {out }}$ summations and $P$ comparisons for each decision.

## C. 7 MPLight

MPLight [Chen et al., 2020] addresses to solve the adaptive traffic signal control problem that is of large scale. This model adopts FRAP [Zheng et al., 2019] as its prototype and modify it by (1) using pressure to coordinate with neighboring intersec-
tions, and (2) using parameter sharing to accelerate its training. For the implementation of MPLight on a single intersection, these modifications do not introduce additional overhead in computation and storage when comparing to FRAP. Therefore, MPLight shares the same parameter size and FLOPs with FRAP.

## C. 8 SOTL

SOTL [Cools et al., 2008] is a rule-based model, which counts the vehicles on incoming lanes that have (or not have) the right of way with respect to current phase. These two numbers are then compared with a pair of predefined thresholds to determine whether it is appropriate to switch to the next phase. Therefore, the parameters of SOTL consist of 2 predefined thresholds. Its computation takes $L_{\text {in }}$ additions and 2 comparisons in total.

## C. 9 TinyLight

The output of TinyLight is a four-layer perceptron with two features. To minimize the resource consumption, TinyLight only involves basic structures/operations such as Linear and relu. We sample an instance of TinyLight from our experiments in Jinan dataset. Table 13 lists the meta information of our model. Its parameter size and FLOPs are presented in Table 14 and 15, respectively.

| Symbol | Value | Description |
| :--- | :--- | :--- |
| $D_{1 \text {-fea. }}$ | 12 | The dimension of first feature. |
| $D_{2-\text { fea }}$. | 9 | The dimension of second feature. |
| $D_{2-\text { lay }}$. | 18 | The dimension of second layer. |
| $D_{3-l a y}$. | 20 | The dimension of third layer. |

Table 13: The meta information of TinyLight.

| Description | Parameter Size | Instantiation |
| :--- | :--- | :--- |
| Feature 1 to layer 2 | Linear $\left(D_{1-\text { fea }}, D_{2-\text { lay }}.\right)$ | $(12+1) \times 18=234$ |
| Feature 2 to layer 2 | Linear $\left(D_{2-\text { fea }}, D_{2-\text { lay }}.\right)$ | $(10+1) \times 18=198$ |
| Layer 2 to layer 3 | Linear $\left(D_{2-\text { lay }}, D_{3-\text { lay }}\right)$ | $(18+1) \times 20=380$ |
| Layer 3 to output layer | Linear $\left(D_{\text {3-lay } .}, P\right)$ | $(20+1) \times 9=189$ |
| Total |  | 1,001 |

Table 14: The parameter size of TinyLight.

| Description | FLOPs | Instantiation |
| :--- | :--- | :--- |
| Feature 1 to layer 2 | relu(Linear( $\left.D_{1-\text { fea }}, D_{2-\text { lay } .}\right)$ ) | $(2 \times 12+3) \times 18=486$ |
| Feature 2 to layer 2 | relu(Linear( $\left.D_{2-\text { fea. }}, D_{2-\text { lay } .}\right)$ ) | $(2 \times 9+3) \times 18=378$ |
| Element-wise sum on layer 2 | $D_{2-l a y}$. | 18 |
| Layer 2 to layer 3 | relu(Linear( $\left.D_{2 \text {-lay }}, D_{3 \text {-lay. }}\right)$ ) | $(2 \times 18+3) \times 20=780$ |
| Layer 3 to output layer | Linear $\left(D_{3 \text {-lay. }}, P\right)$ | $(2 \times 20+1) \times 9=369$ |
| Total |  | 2,031 |

Table 15: The FLOPs of TinyLight.


[^0]:    *Gang Pan is the corresponding author.

[^1]:    ${ }^{1}$ We choose MCU as it is a representative device with extremely limited resources, but our work is not restricted to this device.

[^2]:    ${ }^{2}$ Appendix A provides the full list of our covered features.

[^3]:    ${ }^{3}$ Appendix B provides more detailed settings for training.

[^4]:    ${ }^{4}$ https://traffic-signal-control.github.io/
    ${ }^{5}$ https://ops.fhwa.dot.gov/trafficanalysistools/ngsim.htm

[^5]:    ${ }^{6}$ Appendix C provides the detailed computation procedure.

[^6]:    ${ }^{7} \mathbf{1}(\cdot)$ denotes the indicator function, which returns 1 if the condition is true, otherwise it returns 0.
    ${ }^{8}$ We use the superscript $t$ to denote the instance at time step $t$.

[^7]:    ${ }^{9}$ https://store.arduino.cc/products/arduino-uno-rev3/
    ${ }^{10}$ https://www.microchip.com/en-us/product/ATmega328P

[^8]:    ${ }^{11}$ https://github.com/wingsweihua/colight

[^9]:    ${ }^{12}$ https://github.com/gjzheng93/frap-pub

