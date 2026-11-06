# CoMAL: Collaborative Multi-Agent Large Language Models for Mixed-Autonomy Traffic 

Huaiyuan Yao ${ }^{1 *}$, Longchao Da ${ }^{1 *}$, Vishnu Nandam ${ }^{1}$, Justin Turnau ${ }^{1}$, Zhiwei Liu ${ }^{2}$, Linsey Pang ${ }^{2}$, Hua Wei ${ }^{1}$<br>${ }^{1}$ Arizona State University, ${ }^{2}$ Salesforce


#### Abstract

The integration of autonomous vehicles into urban traffic has great potential to improve efficiency by reducing congestion and optimizing traffic flow systematically. In this paper, we introduce CoMAL (Collaborative Multi-Agent LLMs), a framework designed to address the mixed-autonomy traffic problem by collaboration among autonomous vehicles to optimize traffic flow. CoMAL is built upon large language models and operates in an interactive traffic simulation environment. Specifically, It utilizes a Perception Module to observe surrounding agents and a Memory Module to store strategies for each agent. The overall workflow includes a Collaboration Module that encourages autonomous vehicles to discuss the effective strategy and allocate roles, a reasoning engine to determine optimal behaviors based on assigned roles, and an Execution Module that controls vehicle actions using a hybrid approach combining rule-based models. Experimental results demonstrate that CoMAL achieves superior performance on the Flow benchmark. Additionally, we evaluate the impact of different language models and compare our framework with reinforcement learning approaches. It highlights the strong cooperative capability of LLM agents and presents a promising solution to the mixed-autonomy traffic challenge. The code is available at https://github.com/Hyan-Yao/CoMAL


## 1 Introduction

Recently, there has been significant growth in end-toend autonomous driving systems [1]. The integration of large language models (LLMs) [2, 3] enhances the ability to generalize to unseen traffic scenarios with embedded common-sense knowledge. These models [4, 5, 6] primarily focus on optimizing the performance of individual ego vehicles. However, it also matters to study the problem of mixed-autonomy traffic to better deploy autonomous vehicles in society [7]. In mixed-autonomy traffic, connected autonomous vehicles (CAVs) are enabled to collaborate with human-driven

[^0] vehicles across the traffic network, aiming to optimize overall traffic flow and system-wide efficiency.

To optimize the overall dynamics in mixedautonomy traffic, existing researchers propose handdesigned control rules [11, 12, 9, 10] to direct a fleet of vehicles to form a desired stable motion pattern. The experiments [13, 14] suggest that autonomous vehicles can enhance traffic throughput, which highlights the potential of mixed-autonomy systems. To model the complex interactions between autonomous and human-driven vehicles in mixed-autonomy traffic systems, multi-agent reinforcement learning (MARL) methods have proven to be effective in learning cooperative strategies for autonomous vehicles in benchmarking environments like the Flow benchmark [7, 15]. While RL-based models demonstrate strong performance in specific controlled mixed-autonomy scenarios [17, 18], they showed several weaknesses. Firstly, RL methods struggle to generalize across different scenarios [19]. This is because in mixed-autonomy traffic, the varied and unpredictable behaviors of human drivers, combining with diverse road networks, makes the training RL rely on large amounts of data. Additionally, it is difficult to understand the decision-making process of RL, which limits its interpretability.

Rethinking human behavioral patterns, adolescents can learn to drive in just 20 hours and handle unfamiliar situations [20], while youngest can spontaneously cooperate to enhance work efficiency [21]. Human decision-making and cooperation are inherently knowledge-driven, relying on common sense, verbal communication, and reasoning procedures [22]. This is in contrast to data-driven methods that require vast amounts of training data and often struggle with generalization. Recent advancements in LLMs [23] offer promising knowledge-driven solutions for addressing the mixed-autonomy traffic problem. LLMs can emulate human-like knowledge, including the ability to make decisions, form agreements, analyze road situations, and collaborate in real-time. By leveraging this embodied

![](https://cdn.mathpix.com/cropped/ab925c78-dc3b-48e9-b4dd-eeb034ef1f54-02.jpg?height=690&width=1704&top_left_y=262&top_left_x=215)
Figure 1: The overall framework of CoMAL. (a) Single-Agent Pipeline: The prompt generator integrates scenario descriptions, few-shot experiences, and shared messages, which are then fed into the LLM. The LLM subsequently allocates tasks and generates planners. (b) Multi-Agent Workflow comprises three modules: the Collaboration Module, the Reason Engine, and the Execution Module. (c) The three Benchmarks Scenarios for CoMAL Ring: The ring road network consists of a closed-loop road where vehicles continuously travel in a circular fashion. Figure Eight (FE): is an extension of the ring road, consisting of two circular loops connected by an intersection. Merge: The merged network simulates how vehicles entering from an on-ramp cause disturbances.

human knowledge, multiple intelligent LLM agents with distinct roles and attributes can work together to handle complex tasks more efficiently [24], offering new avenues for improving traffic systems through cooperation and common-sense reasoning.

Building upon these insights and recognizing the limitations of RL in generalizing to new traffic situations, we propose leveraging LLMs for their commonsense reasoning and adaptability. LLMs offer better generalization by drawing on embedded knowledge, allowing them to manage complex and unpredictable traffic dynamics more effectively. We developed an innovative framework named CoMAL specifically designed to address mixed-autonomy traffic challenges, as depicted in Figure 1. CoMAL comprises a simulation environment that enables the interaction of individual LLM agents and allows agents to collect perceptual data from the traffic system. Leveraging the stored experiences within the Memory Module, the agents participate in a brainstorming session in the Collaboration Module, where they allocate tasks and establish their specific roles. Subsequently, each agent develops driving plans according to its designated role through the Reason Engine. Then the Engine generates a rule-based driving planner grounded in the Intelligent Driver Model (IDM), which is then implemented in the Execution Module to compensate for the inherent limitations of

LLMs in control performance. Our primary contributions are as follows:

1) To the best of our knowledge, this paper is the first to integrate the collaborative capability of multi-agent language models in autonomous driving. The Collaboration Module effectively establishes a session for multiple agents to engage in brainstorming and task allocation.
2) We propose CoMAL, a multi-agent framework designed to address mixed-autonomy traffic challenges. CoMAL integrates rule-based planners to enhance control mechanisms while leveraging the cooperative and reasoning ability of LLM.
3) We evaluate CoMAL on Flow benchmark in three classical traffic scenarios as shown in Figure 1 (c) and compare its performance against RL methods, with experimental results demonstrating significant performance improvements on average velocity and driving smoothness across various LLMs.
4) We have conducted experiments using multiple LLM models, including GPT-4o-mini and Qwen72B/32B/7B, showcasing the adaptability of CoMAL across a diverse range of LLMs.

## 2 Related Work

### 2.1 Mixed-Autonomy Traffic

Mixed-autonomy traffic, where connected autonomous vehicles (CAVs) along with human-driven vehicles exist in a system [7], presents a significant challenge in traffic dynamics modeling and control. A control strategy named the "slow-in, fast-out" approach [13] has demonstrated improvements in traffic throughput with a minimal percentage of autonomous vehicles.

Reinforcement learning (RL) offers a more dynamic and adaptable solution. Benchmarks in RL [25] like Mujoco and the Arcade Learning Environment [26] provide systematic evaluation and comparison of algorithms. Especially for Mixed-Autonomy, benchmark Flow [7] proposes four traffic scenarios to illustrate distinct RL problems including shockwave minimization, inflow management, efficient merging, and intersection control. It evaluates and compares RL algorithms like Trust Region Policy Optimization (TRPO) [15, 27], Proximal Policy Optimization (PPO) [28], Evolutionary Strategies (ES) [29], and Augmented Random Search (ARS) [30] in traffic scenarios. [31] also explores the mixed-autonomy scenario in a multi-agent traffic signal control system [32]. However, none of the existing work explores the LLMs' applicability in mixedautonomy traffic problems.

### 2.2 Large Language Model-based Multi-Agents

Large Language models (LLMs) have become integral to multi-agent systems [23] due to their capabilities in generalization and common-sense reasoning. LLMbased multi-agent systems leverage these strengths to enhance decision-making and communication among agents [33]. This approach is particularly beneficial in complex scenarios like mixed-autonomy traffic, where it is essential to have effective interaction between human drivers and autonomous systems.

The communication structure of LLM-based multiagent systems varies across different studies to address specific challenges [23, 34, 24]. For example, research [24] has explored both centralized and decentralized communication structures for LLM-based multi-agent systems. In traffic control, LLMs facilitate human-machine interaction and improve decisionmaking processes. The survey [23] discusses how LLMs can be integrated into multi-agent systems to enhance communication and coordination among agents in traffic environments. And the study DiLu [22] explores a knowledge-driven approach using LLMs, while LLMLight [35] utilizes LLMs as decision-making agents for traffic signal control. A pioneering model Open-TI [36] that integrates LLMs with external traffic analysis tools to perform comprehensive traffic simulations and taskspecific operations. Their findings suggest that incorporating domain-specific knowledge into LLMs can significantly enhance the performance and reliability of multi-agent systems in complex scenarios. Even though there exists work about LLM agents for traffic problems, forming better cooperation among agents remains challenging, this paper proposes a novel way to solve the mixed-autonomy task by efficient multi-agent coordinations.

## 3 Methodology

We introduce CoMAL, a framework designed for LLM agents integrated into connected autonomous vehicles (CAVs) to collaborate and enhance the overall velocity and driving smoothness of traffic flow. As illustrated in Figure 1, we delineate CoMAL at two distinct levels: the single-agent pipeline and the multi-agent workflow.

At the single-agent level, the LLM-based agents make decisions based on prompts that include few-shot experiences stored in memory, as well as scenario descriptions derived from environmental perception. The agents operate in two modes: task allocation within the Collaboration Module and planner generation within the Reason Engine. The multi-agent workflow consists of three modules: the Collaboration Module, the Reason Engine, and the Execution Module. In the Collaboration Module, CoMAL establishes a shared message pool that facilitates brainstorming and collaborative decision-making among agents. Within this shared space, agents collectively allocate tasks, define their respective roles, and formulate individual driving plans. Each agent then generates a rule-based driving planner in Reason Engine, which is subsequently executed within the Execution Module to ensure coordinated driving behavior and smooth traffic flow.

### 3.1 Single-Agent Pipeline

The quality of prompts significantly influences the output quality of LLM. CoMAL utilizes a prompt generator that integrates all essential information for effective decision-making. The workflow for each individual agent involves several steps: (1) encode the scenario into a textual description within the Perception Module; (2) recall relevant driving experiences from the Memory Module; (3) receive shared messages from other agents through the Collaboration Module; (4) generate prompts and feed it into the LLM; (5) decode the LLM response for task allocation or planning purposes. In this section, we detail the Environment Perception Module and Memory Module.

### 3.1.1 Environment Perception Module To effi-

 ciently extract prompts from complex environmental![](https://cdn.mathpix.com/cropped/ab925c78-dc3b-48e9-b4dd-eeb034ef1f54-04.jpg?height=950&width=1681&top_left_y=262&top_left_x=217)
Figure 2: (a) Left: A detailed prompt example for CoMAL, consisting of a system prompt that specifies the driving task, along with map description and motion state provided by the Perception Module. (b) Right: A case of the collaboration and reasoning process. Following task allocation during brainstorming, a hierarchical chain of thought breaks down the driving plan into incremental steps, ensuring consistency in decision-making. This process includes role clarification, scene understanding, motion instruction, and planner generation.

data and enhance the scene understanding of LLMs, we design an Environment Perception Module. This module extracts key information from the simulation environment and constructs a textual scenario description. The description follows a set of standard rules to generate a thorough representation in natural language. The scene information is divided into two parts: static map and dynamic agents, as shown in Figure 2.

The static map information represents the scenario type, providing semantic priors for vehicle motion planning. The description of the map helps the LLM intuitively understand the scenario's geometry. The dynamic information describes the motion of the ego vehicle and surrounding agents, which directly influences the planning of vehicles' movement.
3.1.2 Memory Module Similar to human drivers, the agent must make decisions based on reasoning processes that are informed by past driving experiences. To achieve this, we employ a Memory Module that stores experiences from previous driving scenarios and handmade instructions. Initially, the agent is provided with a set of predefined experiences, which the LLM then updates continuously as it engages in reasoning during new situations. This approach allows the agent to refine its decision-making over time, improving its performance in diverse driving contexts.
3.2 Multi-Agent Workflow In a mixed-autonomy traffic setting, where CAVs operate alongside human drivers, the main objective is to optimize overall traffic flow. To achieve this, we propose a three-stage decisionmaking workflow. In the Collaboration Module, agents first discuss and allocate tasks within a public message pool. In Reason Engine, each agent then independently determines its driving plan based on its assigned role and generates a driving planner. Finally, the driving planner is executed in the Execution Module.
3.2.1 Collaboration Module Collaborative agents work together towards a shared objective, typically exchanging information to enhance the collective solution. In the Collaboration Module, all CAVs participate interactively by forming a queue for brainstorming and

![](https://cdn.mathpix.com/cropped/ab925c78-dc3b-48e9-b4dd-eeb034ef1f54-05.jpg?height=620&width=1631&top_left_y=285&top_left_x=247)
Figure 3: Demonstration of the interaction process of agents in the scenario Figure Eight 1. The agents decide to form a queue and subsequently allocate the roles of leader and follower.

communication. In the brainstorming session, the vehicles take turns subsequently speaking in a public channel to propose strategies and assign tasks among themselves. This collaborative effort ensures that each CAV understands its specific role in the traffic system.

Communication Structure In this section, we introduce a shared message pool to boost communication efficiency, as shown in Figure 3. This communication structure maintains a shared message pool where agents can publish messages and subscribe to the latest messages from one another. Agents will take turns to speak one at a time until the strategy is fully developed and each agent's role is clearly defined.
3.2.2 Reason Engine During team brainstorming, each agent determines its role and formulates a strategy to collaborate with other vehicles. Based on these defined roles, the Reason Engine generates an appropriate driving planner to effectively control the vehicle. The Reason Engine takes scenario description and predefined system prompts as inputs. Subsequently, the LLM generates the driving planner based on IDM through reasoning guided by a hierarchical chain-ofthought prompt.

System Prompt The system prompt defines the planning task and associated driving knowledge. Its primary goal is to standardize the format of both input and output data, as well as clarify the objectives of planner generation. Specifically, it ensures a clear understanding of the physical meaning of each parameter in the IDM planner, such as speed limit $\left(v_{0}\right)$, maximum acceleration $\left(a_{m}\right)$, and minimum headway $\left(s_{0}\right)$. This provides a structured foundation for the decision-making process.

Hierarchical Chain-of-thougts The hierarchical chain-of-thought process involves four critical components: role clarification, scene understanding, motion instruction, and planner generation. Initially, it is crucial to clarify the role and task of the ego vehicle within a collaborative context. Then the LLM is directed to focus on key information in the scenario, such as headway distance and lead vehicles. Based on the scenario analysis, the LLM is then prompted to provide motion instructions for the ego vehicle. Finally, each agent utilizes scenario analysis and motion instructions to generate a driving planner, parameterized by IDM model [38].
3.2.3 Execution Module We utilize the rule-based IDM model as a planner to execute driving strategies by adjusting its parameters. IDM is a car-following model to compute longitudinal dynamics. In this model, the acceleration $a_{k}$ for vehicle $k$ is defined by its bumperto-bumper headway $s_{k}$ (distance to preceding vehicle), velocity $v_{k}$, and relative velocity $\Delta v_{k}$, via the following equation:

$$
a_{k}=\frac{d v_{k}}{d t}=a_{\max }\left[1-\left(\frac{v_{k}}{v_{0}}\right)^{\delta}-\left(\frac{s^{*}\left(v_{k}, \Delta v_{k}\right)}{s_{k}}\right)^{2}\right]
$$

where $s^{*}$ is the desired headway of the vehicle, denoted by:

$$
s^{*}\left(v_{k}, \Delta v_{k}\right)=s_{0}+\max \left(0, v_{k} T+\frac{v_{k} \Delta v_{k}}{2 \sqrt{a_{\max } b}}\right)
$$

where $s_{0}, v_{0}, T, \delta, a_{\text {max }}, b$ are given parameters. We set the desired time headway $T$, the comfortable braking
deceleration $b$, and the acceleration exponent $\delta$ as constants while adjusting the desired velocity $v_{0}$, the minimum spacing $s_{0}$, and the maximum acceleration $a_{\text {max }}$ to tailor the driving planners. Thus Reason Engine generates a driving planner by customizing IDM's parameters ( $v_{0}, a_{\text {max }}, s_{0}$ ).

## 4 Experiments

In a mixed-autonomy setting, a subset of vehicles are tasked with the objective of improving overall traffic flow and mitigating the formation and propagation of stop-and-go waves. Thus, in our experiments, we aim to address several key questions:

- How can CAVs enhance traffic flow and eliminate stop-and-go shockwaves?
- How do multiple LLM-based agents collaborate to achieve this goal?
- Do different LLM models influence the results?

4.1 Implementation Details The experiments are conducted in Flow [15] with SUMO [37], a microscopic simulator for traffic and vehicle dynamics. For details on the architecture and on training autonomous vehicles to maximize system-level velocity, we refer the readers to [15]. The environment offers several driving models to simulate human driver and a realistic interaction between vehicles. We adopt OpenAI GPT-4o-mini, Qwen-72B/32B/7B in this paper.
4.2 Scenarios We evaluate our model on the Figure Eight (FE), Ring, and Merge scenarios from the Flow benchmark. Further details are provided below and illustrated in Figure 1 (c).

Ring The ring road network consists of a circular lane where vehicles continuously travel in a loop. It is commonly used to study traffic dynamics, as disturbances can cause stop-and-go waves. In mixedautonomy scenarios, CAVs are deployed to reduce these waves and enhance traffic flow stability.

Figure Eight (FE) The FE network builds on the ring road by connecting two circular loops via an intersection. In mixed-autonomy scenarios, CAVs are introduced to smooth traffic and prevent stop-and-go waves.

Merge The merged network simulates highway disturbances caused by vehicles entering from an onramp, which creates stop-and-go waves. In mixedautonomy scenarios, CAVs are tasked with mitigating these waves based on local observations and adjusting to fluctuating vehicle numbers in the open network.

We investigate different levels of difficulty for each proposed benchmark by adjusting their scenario-specific meta-parameters. Table 1 provides detailed descriptions of the selected meta-parameters for each benchmark.

Table 1: Configurations of Benchmarks
| Scenario Name Time(s) |  | Vehicles Distribution |
| :--- | :--- | :--- |
| FE 0 | 150 | 13 humans, 1 CAV |
| FE 1 | 150 | 7 humans, 7 CAVs |
| FE 2 | 150 | 0 humans, 14 CAVs |
| Ring 0 | 150 | 21 humans, 1 CAV |
| Ring 1 | 150 | 19 humans, 3 CAVs |
| Ring 2 | 150 | 11 humans, 11 CAVs |
| Merge 0 | 75 | 10.0\% CAV penetration rate |
| Merge 1 | 75 | 25.0\% CAV penetration rate |
| Merge 2 | 75 | 33.3\% CAV penetration rate |
| Merge 3 | 75 | 50.0\% CAV penetration rate |
| Merge 4 | 75 | 90.0\% CAV penetration rate |


4.3 Metrics To provide a comprehensive assessment of traffic flow and mitigate the occurrence of shockwaves, we utilize two metrics:

- Average vehicle speed in the network (m/s). Higher values indicate better overall traffic flow.
- Standard deviation of vehicle speed (m/s). The smaller is more stable. Lower values reflect greater stability and consistency in traffic movement.

4.4 Specification on Communication In this section, we focus on the interactive process among agents as they work to solve the mixed-traffic problem. In the FE scenario, the agents recognize the need to form a queue, identify a leader, and designate the remaining agents as followers. The process of task allocation and leader selection is illustrated in Figure 3. Additionally, in the ring and merge scenarios, agents aim to eliminate shockwaves. Their reasoning is as follows: if there is relative traffic congestion ahead of the ego vehicle, the agent approaches the lead vehicle slowly; otherwise, it accelerates to follow the lead vehicle closely.
4.5 Quantitative Results We evaluated our model on the aforementioned benchmarks, varying the number or percentage of CAVs across different settings.

As shown in Table 2, we compared the performance of CoMAL with that of human drivers. The results indicate that as the number of CAVs increases, CoMAL's performance generally improves and surpasses that of human drivers. This highlights the strong capability of LLM agents in achieving effective cooperation. A visualization of the vehicle trajectories in Ring 0 setting is

Table 2: Quantitative Evaluation of CoMAL on Flow Benchmarks
| Metric | Model | FE 0 | FE 1 | FE 2 | Ring 0 | Ring 1 | Ring 2 | Merge 0 | Merge 1 | Merge 2 | Merge 3 | Merge 4 |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| Avg | Human Driver | 5.61 | 5.61 | 5.61 | 2.88 | 2.88 | 2.88 | 6.40 | 6.40 | 6.40 | 6.40 | 6.40 |
|  | CoMAL | 6.40 | 6.47 | 6.29 | 2.86 | 2.85 | 2.87 | 6.59 | 7.40 | 7.42 | 7.86 | 8.83 |
| Std | Human Driver | 4.55 | 4.55 | 4.55 | 0.79 | 0.79 | 0.79 | 3.12 | 3.12 | 3.12 | 3.12 | 3.12 |
|  | CoMAL | 1.74 | 1.77 | 2.24 | 0.29 | 0.26 | 0.31 | 2.88 | 2.91 | 2.61 | 2.47 | 2.70 |


![](https://cdn.mathpix.com/cropped/ab925c78-dc3b-48e9-b4dd-eeb034ef1f54-07.jpg?height=600&width=1502&top_left_y=645&top_left_x=317)
Figure 4: Visualization of vehicle trajectories in Ring 0 setting. The ring road has a total length of 230 meters and contains 22 vehicles. Each line in the space-time diagrams shows the position of a specific vehicle over time, whose speed is indicated with different colors. When a vehicle completes a full lap of the ring, its position resets to zero. Left: In the absence of automated vehicles, human-driven vehicles exhibit stop-and-go shockwaves due to inherent instability. Right: With three connected autonomous vehicles using the CoMAL framework, the unstable vehicles are stabilized.

Table 3: Ablation Study
| No. | Perception | Memory | Collaboration | FE 1 | Merge 1 |
| :--- | :--- | :--- | :--- | :--- | :--- |
| 1 | × | × | × | 5.61 | 6.40 |
| 2 | × | ✓ | ✓ | 5.81 | 6.51 |
| 3 | ✓ | × | ✓ | 5.17 | 6.72 |
| 4 | ✓ | ✓ | × | 5.18 | 6.88 |
| 5 | ✓ | ✓ | ✓ | 6.47 | 7.40 |


shown in Figure 4. We can see that the proposed Co-MAL framework can stabilize the unstable vehicle flow.
4.6 Ablation Studies We further conducted the detailed ablation analysis of the effectiveness of each component of CoMAL in the Figure Eight (FE) 1 and Merge 1 scenarios, the results are presented in Table 3.

Ablation on Perception The comparisons in the second and fifth rows of Table 3 demonstrate the effectiveness of incorporating textual descriptions of the map and agents' motion states in the Perception

Module. Once perception information is lost, agents are no longer able to comprehend the spatial relationships between the ego vehicle and surrounding agents. As a result, their capacity for effective collaboration and reasoning is significantly impaired.

Ablation on Memory The comparisons in the third and fifth rows of Table 3 illustrate the impact of the Memory Module, in which specific experiences are allocated for each scenario. In the absence of high-quality experiences, agents are more susceptible to errors in both discussion and reasoning thus causing a performance decrease in the overall optimization.

Ablation on Collaboration The comparison presented in the fourth and fifth rows of Table 3, as well as in the first row, highlights the effectiveness of the Collaboration Module. The absence of this module causes all agents to adopt nearly identical strategies in our experiment, which in turn leads to conflicts and duplicated efforts in execution. The absence of such collaboration results in performance that can be even worse than that of the simple rule-based model shown in the first row.

Table 4: Quantitative Experiment of Different LLMs: Average Velocity and Standard Deviation Analysis
| Model | Average Velocity (m/s) |  |  |  |  |  |  |  |  |  |  |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- |
|  | FE 0 | FE 1 | FE 2 | Ring 0 | Ring 1 | Ring 2 | Merge 0 | Merge 1 | Merge 2 | Merge 3 | Merge 4 |
| Human Driver | 5.61 | 5.61 | 5.61 | 2.88 | 2.88 | 2.88 | 6.40 | 6.40 | 6.40 | 6.40 | 6.40 |
| GPT-4o-mini | 6.40 | 6.47 | 6.29 | 2.86 | 2.85 | 2.87 | 6.59 | 7.40 | 7.42 | 7.86 | 8.83 |
| Qwen-72B | 6.37 | 5.96 | 6.07 | 2.86 | 2.83 | 2.85 | 6.66 | 7.38 | 7.46 | 8.07 | 8.75 |
| Qwen-32B | 6.39 | 5.73 | 6.11 | 2.84 | 2.86 | 2.81 | 6.58 | 7.12 | 7.39 | 7.73 | 8.54 |
| Qwen-7B | 5.60 | 5.17 | 4.80 | 2.82 | 2.84 | 2.83 | 6.55 | 6.87 | 7.05 | 7.47 | 8.53 |
| Model | Standard Deviation (m/s) |  |  |  |  |  |  |  |  |  |  |
|  | FE 0 | FE 1 | FE 2 | Ring 0 | Ring 1 | Ring 2 | Merge 0 | Merge 1 | Merge 2 | Merge 3 | Merge 4 |
| Human Driver | 4.55 | 4.55 | 4.55 | 0.79 | 0.79 | 0.79 | 3.12 | 3.12 | 3.12 | 3.12 | 3.12 |
| GPT-4o-mini | 1.74 | 1.77 | 2.24 | 0.29 | 0.26 | 0.31 | 2.88 | 2.91 | 2.61 | 2.47 | 2.70 |
| Qwen-72B | 1.73 | 2.76 | 1.92 | 0.32 | 0.32 | 0.30 | 2.82 | 2.71 | 2.54 | 2.61 | 2.78 |
| Qwen-32B | 1.74 | 2.37 | 2.64 | 0.33 | 0.37 | 0.33 | 2.81 | 2.99 | 2.62 | 2.57 | 2.50 |
| Qwen-7B | 4.51 | 1.89 | 1.76 | 0.49 | 0.61 | 0.48 | 3.02 | 2.88 | 2.74 | 2.71 | 2.64 |


Table 5: Comparison to RL Benchmark
| Model | FE 0 | FE 1 | FE 2 | Merge 0 | Merge 1 | Merge 2 |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| IDM | 5.61 | 5.61 | 5.61 | 6.40 | 6.40 | 6.40 |
| ARS | 7.31 | 6.43 | 5.70 | 11.30 | 11.06 | 11.50 |
| ES | 6.87 | - | 5.96 | 13.31 | 17.29 | 17.36 |
| TRPO | 8.26 | 5.61 | 5.03 | 14.95 | 13.74 | 14.14 |
| PPO | 8.26 | 5.61 | 5.03 | 13.66 | 14.61 | 14.54 |
| CoMAL | 6.40 | 6.47 | 6.29 | 6.59 | 7.40 | 7.42 |


### 4.7 Discussion

Comparison with RL methods: We conducted experiments on FE and the Merge scenarios and compared with RL methods developed in [7]. The results are shown in Table 5. The Ring is not included in this experiment because the adopted RL benchmark doesn't have the Ring scenario embedded. In the FE scenario, CoMAL demonstrates robust global collaboration, whereas multi-agent RL models struggle to differentiate roles, hindering effective cooperation. Consequently, CoMAL outperforms RL-based approaches. However, in the Merge scenario, CoMAL performs less effectively than RL, indicating that the collaboration is not global. This finding highlights the critical importance of cooperation in enhancing performance.

Comparison of various LLM models: We evaluate performance across LLM models of varying sizes (see Table 4). The GPT-4o-mini achieves the highest performance among these. Among open-source models, the Qwen 72B has a similar level with the GPT-4o-mini, while the Qwen 32B shows slightly lower performance, and the Qwen 7B performs significantly worse. Notably, we observe that in scenarios requiring extensive collaboration, the performance of smaller models deteriorates more rapidly. This finding suggests that collaboration is a more challenging task than reasoning within the CoMAL framework.

## 5 Conclusion

In this paper, we present the CoMAL, an effective LLM-based multi-agent framework to address mixedautonomy traffic challenges. By prompt-tuning LLMs with a hierarchical LLM-based planner, CoMAL is able to handle complex vehicle driving tasks towards a collaborative goal under mixed-autonomy traffic. The LLM agent does so by serving primarily as a high-level commander, coordinating with lower-level controllers to execute detailed operations. We hope this work can demonstrate the significant potential of multi-agent systems driven by LLMs to make informed decisions and collaborate effectively in mixed-autonomy scenarios.

Besides the great potential, we also acknowledge the limitations of our current work and would like to point out several important future directions. First, a possible extension would be increasing the experimental scale to more agents, and improving their collaboration to observe if emerging behaviors would be formed, just like in RL methods. Second, our paper addresses such mixautonomy problem by the simplified use of LLMs alone, whereas the combination of RL with LLM might be helpful to take advantage of both: exploration and contextual information, and thus improve the performance on this task. In the future, more sophisticated scenarios will be explored to test the possibility of LLM's behavior in complex tasks.

## Acknowledgements

The work was partially supported by NSF awards \#2421839, NAIRR \#240120. This work used AWS through the CloudBank project, which is supported by National Science Foundation grant \#1925001. The views and conclusions contained in this paper are those of the authors and should not be interpreted as representing any funding agencies. We thank OpenAI for providing us with API credits under the Researcher Access program and Amazon Research Awards.

## References

[1] P. S. Chib and P. Singh, "Recent Advancements in End-to-End Autonomous Driving Using Deep Learning: A Survey," in IEEE Transactions on Intelligent Vehicles, vol. 9, no. 1, pp. 103-118, Jan. 2024, doi: 10.1109/TIV.2023.3318070.
[2] Hallgarten, M., Zapata, J., Stoll, M., Renz, K., Zell, A. (2024). Can Vehicle Motion Planning Generalize to Realistic Long-tail Scenarios?. arXiv preprint arXiv:2404.07569.
[3] Da, L., Gao, M., Mei, H., Wei, H. (2024). Prompt to Transfer: Sim-to-Real Transfer for Traffic Signal Control with Prompt Learning. Proceedings of the AAAI Conference on Artificial Intelligence, 38(1), 82-90. https://doi.org/10.1609/aaai.v38i1.27758
[4] Y. Hu et al., "Planning-oriented Autonomous Driving," 2023 IEEE/CVF Conference on Computer Vision and Pattern Recognition (CVPR), Vancouver, BC, Canada, 2023, pp. 17853-17862, doi: 10.1109/CVPR52729.2023.01712.
[5] Dauner, D., Hallgarten, M., Geiger, A., Chitta, K. (2023, December). Parting with misconceptions about learning-based vehicle motion planning. In Conference on Robot Learning (pp. 1268-1281). PMLR.
[6] Mao, J., Qian, Y., Ye, J., Zhao, H., Wang, Y. (2023). Gpt-driver: Learning to drive with gpt. arXiv preprint arXiv:2310.01415.
[7] Vinitsky, E., Kreidieh, A., Flem, L.L., Kheterpal, N., Jang, K., Wu, C., Wu, F., Liaw, R., Liang, E. Bayen, A.M.. (2018). Benchmarks for reinforcement learning in mixed-autonomy traffic. Proceedings of The 2nd Conference on Robot Learning, in Proceedings of Machine Learning Research 87:399-409 Available from https://proceedings.mlr.press/v87/vinitsky18a.html.
[8] Chang, T., Lai, I. (1997). Analysis of characteristics of mixed traffic flow of autopilot vehicles and manual vehicles. Transportation Research Part C-emerging Technologies, 5, 333-348.
[9] C. Wu, A. M. Bayen and A. Mehta, "Stabilizing Traffic with Autonomous Vehicles," 2018 IEEE International Conference on Robotics and Automation (ICRA), Brisbane, QLD, Australia, 2018, pp. 6012-6018, doi: 10.1109/ICRA.2018.8460567.
[10] M. Papageorgiou, C. Diakaki, V. Dinopoulou, A. Kotsialos and Yibing Wang, "Review of road traffic control strategies," in Proceedings of the IEEE, vol. 91, no. 12, pp. 2043-2067, Dec. 2003, doi: 10.1109/JPROC.2003.819610.
[11] B. Besselink and K. H. Johansson, "String Stability and a Delay-Based Spacing Policy for Vehicle Platoons Subject to Disturbances," in IEEE Transactions on Automatic Control, vol. 62, no. 9, pp. 4376-4391, Sept. 2017, doi: 10.1109/TAC.2017.2682421.
[12] SHLADOVER, STEVEN E. 1995. "Review of the State of Development of Advanced Vehicle Control Systems (AVCS)." Vehicle System Dynamics 24 (6-7): 551-95. doi:10.1080/00423119508969108.
[13] Taniguchi, Y., Nishi, R., Tomoeda, A., Shimura, K., Ezaki, T., Nishinari, K. (2015). A Demonstration Experiment of a Theory of Jam-Absorption Driving. In: Chraibi, M., Boltes, M., Schadschneider, A., Seyfried, A. (eds) Traffic and Granular Flow '13. Springer, Cham. https://doi.org/10.1007/978-3-319-10629-853
[14] S. Mosharafian and J. M. Velni, "Cooperative Adaptive Cruise Control in a Mixed-Autonomy Traffic System: A Hybrid Stochastic Predictive Approach Incorporating Lane Change," in IEEE Transactions on Vehicular Technology, vol. 72, no. 1, pp. 136-148, Jan. 2023, doi: 10.1109/TVT.2022.3202084.
[15] C. Wu, A. R. Kreidieh, K. Parvate, E. Vinitsky and A. M. Bayen, "Flow: A Modular Learning Framework for Mixed Autonomy Traffic," in IEEE Transactions on Robotics, vol. 38, no. 2, pp. 1270-1286, April 2022, doi: 10.1109/TRO.2021.3087314.
[16] Wu, C., Kreidieh, A., Vinitsky, E. Bayen, A.M. (2017). Emergent Behaviors in Mixed-Autonomy Traffic. Proceedings of the 1st Annual Conference on Robot Learning, in Proceedings of Machine Learning Research 78:398-407 Available from https://proceedings.mlr.press/v78/wu17a.html.
[17] R. Valiente, B. Toghi, R. Pedarsani and Y. P. Fallah, "Robustness and Adaptability of Reinforcement Learning-Based Cooperative Autonomous Driving in Mixed-Autonomy Traffic," in IEEE Open Journal of Intelligent Transportation Systems, vol. 3, pp. 397-410, 2022, doi: 10.1109/OJITS.2022.3172981.
[18] Liu, Lu, Maonan Wang, Man-On Pun and Xi Xiong. "A Multi-Agent Rollout Approach for Highway Bottleneck Decongenston in Mixed Autonomy." ArXiv abs/2405.03132 (2024): n. pag.
[19] Glanois, C., Weng, P., Zimmer, M. et al. A survey on interpretable reinforcement learning. Mach Learn 113, 5847-5890 (2024). https://doi.org/10.1007/s10994-024-06543-w
[20] LeCun, Yann and Courant. "A Path Towards Autonomous Machine Intelligence Version 0.9.2, 2022-0627." (2022).
[21] M.A. Veldman, S. Doolaard, R.J. Bosker, T.A.B. Snijders, Young children working together. Cooperative learning effects on group work of children in Grade 1 of primary education, Learning and In-

struction, Volume 67, 2020, 101308, ISSN 0959-4752, https://doi.org/10.1016/j.learninstruc.2020.101308.
[22] Wen, L., D. Fu, X. Li, X. Cai, T. Ma, P. Cai, M. Dou, B. Shi, L. He, and Y. Qiao. "DILU: A KNOWLEDGE-DRIVEN APPROACH TO AUTONOMOUS DRIV-ING WITH LARGE LANGUAGE MODELS." In 12th International Conference on Learning Representations, ICLR 2024, 2024.
[23] Guo, Taicheng, Xiuying Chen, Yaqi Wang, Ruidi Chang, Shichao Pei, N. Chawla, Olaf Wiest and Xiangliang Zhang. "Large Language Model based Multi-Agents: A Survey of Progress and Challenges." ArXiv abs/2402.01680 (2024): n. pag.
[24] Talebirad, Yashar and Amirhossein Nadiri. "Multi-Agent Collaboration: Harnessing the Power of Intelligent LLM Agents." ArXiv abs/2306.03314 (2023): n. pag.
[25] Duan, Y., Chen, X., Houthooft, R., Schulman, J. Abbeel, P. (2016). Benchmarking Deep Reinforcement Learning for Continuous Control. Proceedings of The 33rd International Conference on Machine Learning, in Proceedings of Machine Learning Research 48:1329-1338 Available from https://proceedings.mlr.press/v48/duan16.html.
[26] Bellemare M G, Naddaf Y, Veness J, et al. The arcade learning environment: An evaluation platform for general agents[J]. Journal of Artificial Intelligence Research, 2013, 47: 253-279.
[27] John Schulman, Sergey Levine, Philipp Moritz, Michael Jordan, and Pieter Abbeel. 2015. Trust region policy optimization. In Proceedings of the 32nd International Conference on International Conference on Machine Learning - Volume 37 (ICML'15). JMLR.org, 1889-1897.
[28] Schulman J, Wolski F, Dhariwal P, et al. Proximal policy optimization algorithms[J]. arXiv preprint arXiv:1707.06347, 2017.
[29] Salimans T, Ho J, Chen X, et al. Evolution strategies as a scalable alternative to reinforcement learning[J]. arXiv preprint arXiv:1703.03864, 2017.
[30] Mania H, Guy A, Recht B. Simple random search provides a competitive approach to reinforcement learning[J]. arXiv preprint arXiv:1803.07055, 2018.
[31] Hao Mei, Junxian Li, Bin Shi, and Hua Wei, Reinforcement learning approaches for traffic signal control under missing data, Proceedings of the Thirty-Second International Joint Conference on Artificial Intelligence, pp. 2261-2269, 2023.
[32] Mei, H., Lei, X., Da, L. et al. Libsignal: an open library for traffic signal control. Mach Learn 113, 5235-5271 (2024). https://doi.org/10.1007/s10994-023-06412-y
[33] Lei Wang, Chen Ma, Xueyang Feng, Zeyu Zhang, Hao Yang, Jingsen Zhang, Zhiyuan Chen, Jiakai Tang, Xu Chen, Yankai Lin, Wayne Xin Zhao, Zhewei Wei, and Jirong Wen. 2024. A survey on large language model based autonomous agents. Front. Comput. Sci. 18, 6 (Dec 2024). https://doi.org/10.1007/s11704-024-40231-1
[34] Masterman T, Besen S, Sawtell M, et al. The landscape of emerging ai agent architectures for reasoning, planning, and tool calling: A survey[J]. arXiv preprint arXiv:2404.11584, 2024.
[35] Lai S, Xu Z, Zhang W, et al. Large language models as traffic signal control agents: Capacity and opportunity[J]. arXiv preprint arXiv:2312.16044, 2023.
[36] Da L, Liou K, Chen T, et al. Open-ti: Open traffic intelligence with augmented language model[J]. International Journal of Machine Learning and Cybernetics, 2024: 1-26.
[37] Lopez P A, Behrisch M, Bieker-Walz L, et al. Microscopic traffic simulation using sumo[C], 2018 21st international conference on intelligent transportation systems (ITSC). IEEE, 2018: 2575-2582.
[38] Kesting A, Treiber M, Helbing D. Enhanced intelligent driver model to access the impact of driving strategies on traffic capacity[J]. Philosophical Transactions of the Royal Society A: Mathematical, Physical and Engineering Sciences, 2010, 368(1928): 4585-4605.

[^0]:    *Equal contribution.

