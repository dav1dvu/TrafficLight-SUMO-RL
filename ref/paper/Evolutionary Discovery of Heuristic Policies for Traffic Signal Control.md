# Evolutionary Discovery of Heuristic Policies for Traffic Signal Control 

Ruibing Wang ${ }^{1}$, Shuhan Guo ${ }^{2}$, Zeen Li ${ }^{2}$, Zhen Wang ${ }^{1}$, and Quanming Yao ${ }^{2}$<br>${ }^{1}$ Northwestern Polytechnical University, Xi'an, China<br>wrb5261@mail.nwpu.edu.cn, w-zhen@nwpu.edu.cn<br>${ }^{2}$ Tsinghua University, Beijing, China<br>guoshuhan@tsinghua.edu.cn, lze25@mails.tsinghua.edu.cn, qyaoaa@tsinghua.edu.cn


#### Abstract

Traffic Signal Control (TSC) involves a challenging tradeoff: classic heuristics are efficient but oversimplified, while Deep Reinforcement Learning (DRL) achieves high performance yet suffers from poor generalization and opaque policies. Online Large Language Models (LLMs) provide general reasoning but incur high latency and lack environment-specific optimization. To address these issues, we propose Temporal Policy Evolution for Traffic (TPET), which uses LLMs as an evolution engine to derive specialized heuristic policies. The framework introduces two key modules: (1) Structured State Abstraction (SSA), converting high-dimensional traffic data into temporal-logical facts for reasoning; and (2) Credit Assignment Feedback (CAF), tracing flawed micro-decisions to poor macro-outcomes for targeted critique. Operating entirely at the prompt level without training, TPET yields lightweight, robust policies optimized for specific traffic environments, outperforming both heuristics and online LLM actors.


Keywords: Traffic signal control• Sequential decision making. LLMdriven algorithm evolution.

## 1 Introduction

Traffic Signal Control (TSC) [16] is a canonical sequential decision-making problem at the heart of urban mobility. The efficient dispatching of signal phases directly impacts commuter travel time, fuel consumption, and public safety. This high-stakes domain demands policies that are not only efficient but also robust to the non-stationary, dynamic nature of traffic flows.

In striving for effective traffic signal control, researchers have encountered a fundamental trade-off between generality and specialization. Classic transportation models, such as Fixed-Time [8] and MaxPressure [17], represent the general-purpose solution. These methods function as traditional heuristic policies: they rely on manually designed, explicit rules to map observed traffic states directly to signal actions, without the need for parameter training. While computationally trivial and fast, their reliance on simple, myopic logic makes them
fundamentally sub-optimal for any specific intersection's unique topology and complex flow patterns. At the other end of the spectrum, Deep Reinforcement Learning (DRL) methods offer a path to deep specialization and can achieve high performance. This performance, however, comes at a significant cost: DRL agents are notorious "black boxes" with unverifiable policies, and their intensive training on specific data distributions often leads to brittle policies with poor generalization. Recently, Large Language Models (LLMs) have been proposed as a new paradigm, using a general-purpose LLM as an online actor. This approach, while intellectually appealing, suffers from critical, real-world flaws, including prohibitive inference latency incompatible with high-frequency decisions and a fundamental lack of environment-specific specialization.

To address these limitations, We argue that the optimal role for an LLM is not as a slow, generic online actor, but as a powerful discoverer. We introduce the Temporal Policy Evolution for Traffic (TPET) framework, which leverages an LLM-driven evolutionary engine to evolve a specialized, structured, and lightweight policy from the ground up. The final output is a simple heuristic function that solves both problems of the online LLM: it runs with millisecond latency, and it is deeply specialized, having been optimized over thousands of simulated generations specifically for the target environment.

Our scientific hypothesis is that this specialization will lead to a superior performance compared to the generic reasoning of an online LLM and the simplistic logic of classic heuristics. To achieve this, we introduce two key modules to empower the LLM in this discovery process: the Structured State Abstraction (SSA) module to bridge the numerical-to-Semantic gap, and the Credit Assignment Feedback (CAF) module to provide rich, explanatory critiques, allowing the LLM to perform targeted, intelligent mutations that adapt the policy to the environment's unique challenges.

Our contributions can be summarized as follows:

- We introduce the Evolutionary Discovery paradigm for TSC, which leverages an LLM to discover specialized structured policies, offering a novel, practical alternative to fixed strategies and online LLM actors.
- We design and implement the TPET framework with two novel modules: SSA, a state abstraction method for high-frequency time-series data, and CAF, a credit assignment mechanism that back-traces simulation logs for critique-driven evolution.
- We demonstrate through experiments in CityFlow that our discovered policy achieves state-of-the-art performance advantage over both classic heuristics of transportation models and the general-purpose online LLM actor.

## 2 Related Work

### 2.1 Traffic Signal Control (TSC) Problem

The pursuit of effective TSC strategies has broadly followed three paradigms. The most traditional class, classic transportation strategies, provides general-
purpose, computationally trivial solutions such as Fixed-Time [8] and MaxPressure series [17, 20, 10]. While fast, their simple, myopic logic is sub-optimal for complex flows. To achieve deep specialization, Reinforcement Learning (RL) based methods emerged, with a large body of work including MPLight [2], AttendLight [14], PressLight [18], and advanced methods [24, 11]. These methods achieve state-of-the-art performance in simulations but are notorious "black boxes" with unverifiable policies and poor generalization. Most recently, Online LLM-based Approaches have been proposed [5, 9, 22, 13, 1], which use a general LLM as a decision-maker. This paradigm, however, suffers from prohibitive latency and a lack of specialization.

### 2.2 LLM for Heuristic Evolution

Recent advancements have established Large Language Models (LLMs) as engines for automated heuristic design, marking a shift towards "Language HyperHeuristics" where LLMs act as evolutionary operators within function space. These processes typically build on existing heuristics [4, 3, 7] and aim to refine them automatically. FunSearch [15] couples a pre-trained LLM with a systematic evaluator to discover new mathematical knowledge and algorithms. EoH [12] extends this idea by co-evolving natural language thoughts and executable codes, while ReEvo [21] introduces reflection to generate verbal gradients from past performance, improving efficiency and interpretability. NeRM [6] further addresses misalignment between task descriptions and solutions through nested refinement of prompts and algorithms, assisted by predictor-based evaluation. Collectively, these works illustrate a progression from stochastic code search to reflective and structured evolutionary frameworks.

## 3 Methodology

### 3.1 Problem Formulation

Traffic Signal Control is a canonical sequential decision-making problem. Following LLMLight [9], we model the urban traffic network as a graph $G=(V, E)$, where each intersection $v \in V$ is formulated as a discrete-time Markov Decision Process (MDP). The objective is to minimize total waiting time, queue length, and travel time of vehicles. At each step $t$, the agent observes a state $s_{t} \in S$, represented by a high-dimensional vector that captures the traffic situation, including queue length (the number of waiting vehicles for each movement) and waiting time (the accumulated delays reflecting temporal pressure and fairness). The action $a_{t} \in A$ is the selection of the next signal phase from a predefined set, where each phase corresponds to a group of non-conflicting traffic movements given green simultaneously. The agent's decision must respect safety constraints such as minimum green times and clearance intervals.

![](https://cdn.mathpix.com/cropped/afe81209-f761-4ab2-92c6-111000490f45-04.jpg?height=719&width=1190&top_left_y=407&top_left_x=466)
Fig. 1: Framework of TPET, depicting an LLM iteratively evolving heuristic traffic control policies by receiving actionable defect feedback from the Credit Assignment Feedback (CAF) module, which analyzes real-time traffic conditions abstracted by the Structured State Abstraction (SSA) module.

### 3.2 Foundational Framework

Our framework builds upon the biologically inspired co-evolutionary paradigm introduced in NeRM [6]. The core idea is to jointly evolve task specifications and algorithmic solutions through a nested loop of two interleaved modules: Metamorphosis on Prompts (MoP), which iteratively refines natural language task descriptions, and Metamorphosis on Algorithms (MoA), which evolves code solutions conditioned on these refined prompts. While NeRM originally utilizes LLMs to evolve heuristic code for combinatorial optimization, we adapt this methodology to the domain of sequential decision-making. Specifically, the evolutionary engine in TPET targets the generation of heuristic policies for traffic control, optimizing the core decision-making logic (e.g., pressure calculation rules) encapsulated within the control loop.

Challenges in Adaptation However, directly applying this general framework to Traffic Signal Control faces two distinct challenges. First, the Semantic Gap hinders reasoning, as traffic simulators output high-dimensional numerical data while LLMs rely on semantic logic. Second, since rewards in this sequential domain are sparse and delayed, the standard scalar fitness score fails to identify the specific micro-decisions causing macro-level failures.

### 3.3 Temporal Policy Evolution for Traffic (TPET)

To overcome the challenges identified above, we propose the TPET framework, which equips the foundational co-evolutionary backbone with two specific mech-
anisms. We introduce Structured State Abstraction (SSA) to bridge the semantic gap by translating numerical states into interpretable logical facts , and Credit Assignment Feedback (CAF) to resolve the credit assignment problem by replacing sparse rewards with dense, actionable critiques derived from simulation logs.

Structured State Abstraction (SSA) for Context Translation This module is developed to overcome the semantic gap. The raw state vector $s_{t}$ is numerical, while the heuristic $\pi$ we aim to discover should operate on robust, logical concepts. Furthermore, $s_{t}$ is an instantaneous snapshot, lacking the crucial temporal history $H_{t-1}$ required for sequential decisions. The SSA module is designed as a formal, deterministic function $f_{S S A}:\left(S_{t}, H_{t-1}\right) \rightarrow \Sigma_{t}^{*}$. Its purpose is to act as the input interface for the policy $\pi$. During online validation, $\pi$ calls SSA at each step $t$ to translate the raw numerical state $s_{t}$ and its history $H_{t-1}$ into a discrete, structured alphabet $\Sigma_{t}^{*}$.

This transformation is a knowledge-driven synthesis pipeline designed to extract salient temporal-logical facts. This process involves two stages:

- Metric Aggregation and Persistence: The module computes instantaneous aggregate metrics (such as maximum pressure). Crucially, it also maintains and updates persistent temporal metrics (such as a starvation timer for each phase), which explicitly encode the system's history.
- Temporal Predicate Generation: The module applies a set of logical rules to map these quantitative metrics (both instantaneous and persistent) onto a stable, qualitative vocabulary, generating structured facts (predicates).

The resulting alphabet $\Sigma_{t}^{*}$ is a structured set of facts describing the complete state. This set includes the following predicates:

- Congestion Predicates: These describe instantaneous pressure.
    - Examples: "Congestion: Critical", "Congestion: High", "Congestion: Moderate", "Congestion: Low", or "Dominant Flow: Phase 2".
- Temporal-Fairness Predicates: These capture historical context.
    - Examples include "Starvation Risk: High" (triggered by pressure $>\theta_{\text {demand }}$ and starvation_timer $>\tau_{\text {critical }}$ ) or "Queue Urgency: Critical" (derived from max_wait_time).
- Balance Predicates: These describe relationships between flows.
    - Examples: "Imbalance: EW Dominant" or "Imbalance: None".

It is critical to understand how this module functions within the TPET loop. During online validation, the evolved policy $\pi_{i}$ (the Python function) calls the $f_{S S A}$ function at every step $t$ to acquire its numerical input $\Sigma_{t}^{*}$. The logic within $\pi_{i}$ then operates on these inputs. During the evolution stage, the LLM is provided with the description of the structured vocabulary that $f_{S S A}$ produces. This defined interface is the crucial information support that allows the LLM to write a new policy $\pi_{\text {child }}$ that intelligently utilizes these pre-defined structured concepts to address the flaws of the previous policy. An example has been shown in Fig. 2a.

![](https://cdn.mathpix.com/cropped/afe81209-f761-4ab2-92c6-111000490f45-06.jpg?height=735&width=975&top_left_y=319&top_left_x=577)
Fig. 2: Details design of key modules.

Credit Assignment Feedback (CAF) for Post-Hoc Defect Analysis This module aims to address the temporal credit assignment problem. When a policy $\pi_{i}$ completes the evaluation, its final fitness score is an intractably sparse reward.

The CAF module is a post-hoc analysis engine designed to solve this. After the simulation is complete, it performs heuristic-driven back-tracing on the entire simulation $\log L=\left\{\left(\Sigma_{0}^{*}, a_{0}\right),\left(\Sigma_{1}^{*}, a_{1}\right), \ldots,\left(\Sigma_{T}^{*}, a_{T}\right)\right\}$. The core of the CAF is a Defect Pattern Library containing formal definitions of common failure patterns. These patterns are expressed as temporal-logical rules that connect flawed microdecisions to negative macro-outcomes:

- Wasted Green Time: A spatial-instantaneous failure, defined as the agent selecting a phase $a_{t}=i$ when its corresponding structured state $\Sigma_{t}^{*}$ indicated near-zero demand.
- Phase Starvation: A severe temporal failure. This pattern is matched if the $\log L$ shows a phase $i$ that has not been activated for a critical duration $\tau_{\text {crit }}$ (i.e., $a_{k} \neq i$ for $k \in\left[t-\tau_{\text {crit }}, t\right]$ ) and its structured state $\Sigma_{t}^{*}$ indicated high demand.
- Premature Phase Switch: A temporal inefficiency. This pattern is matched if the agent was serving a high-demand phase $i$ (indicated by $\Sigma_{t-1}^{*}$ ) but switched to phase $j\left(a_{t}=j\right)$, incurring the time cost of a yellow-light cycle without fully serving the demand.

The CAF module scans the log, aggregates these defects, and generates a structured critique $C_{i}$ for the entire policy $\pi_{i}$. This critique is the primary feedback signal for the LLM. This process replaces the simple fitness score of a standard evolutionary algorithm with a rich, actionable debug report. An example has been shown in Fig. 2b. Utilizing these two modules, the process is shown in Algorithm 1.

```
Algorithm 1 Learning Process of TPET
Input: Problem description; initial algorithms; LLM;
Output: Generated optimal algorithm.
    \(h^{\star} \leftarrow\) initial algorithm
    while true do
        // Prompt & Algorithm Evolution with SSA & CAF
        for \(j=1,2, \cdots, T\) do
            for \(k=1,2, \cdots, T\) do
                ...
                Reflection & Revolution (with CAF prompt)
                ...
                Evaluation new policy with Real-time Analysis (with SSA module)
            end for
        end for
        \(h^{\star} \leftarrow\) best algorithm from current evolution
        Deploy \(h^{\star}\) in intersections
    end while
```


### 3.4 Comparison with Previous Works

While our evolutionary loop is methodologically based on NeRM's MoP and MoA components , TPET successfully adapts this paradigm to a fully dynamic, high-frequency, sequential decision-making domain. This is a non-trivial leap, as NeRM was designed for static problems using a single fitness score, and NeRM-Net addressed static batch allocation. Our adaptation is enabled exclusively by two modules: SSA serves as the structured interface for the policy, and CAF replaces the simple feedback of prior work with a sequential critique. This reframes the LLM's task from finding a static heuristic to debugging the temporal-logical flaws in a dynamic policy. The final discovered policy is an interpretable, robust algorithm, evolved to explicitly handle the temporal defects identified by CAF.

## 4 Experiments

### 4.1 Experimental Settings

Datasets Our experiments use three real-world traffic flow datasets. Specifically, we select two datasets from Jinan and one dataset from Hangzhou.

- Jinan-1 \& Jinan-2: These two datasets is collected from Dongfeng subdistrict, Jinan, China, featuring 12 intersections. The covered area is approximately 400 meters east-west and 800 meters north-south.
- Hangzhou: This dataset is collected from Gudang sub-district, Hangzhou, China, featuring 16 intersections. The covered area spans 800 meters eastwest and 600 meters north-south.

Table 1: Overall performance comparison of TPET against traditional transportation, reinforcement learning, and LLM-enhanced methods on the Jinan and Hangzhou datasets. The best results are bolded, the second-best results are underlined.
| Models | Jinan-1 |  |  | Jinan-2 |  |  | Hangzhou |  |  |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- |
|  | ATT | AQL | AWT | ATT | AQL | AWT | ATT | AQL | AWT |
| Transportation Methods |  |  |  |  |  |  |  |  |  |
| Random | $552.74_{(12.7)}$ | $529.63_{(20.05)}$ | 99.33(9.18) | $555.23_{(13.72)}$ | $428.38_{(19.77)}$ | $100.40_{(5.64)}$ | $621.14_{(20.37)}$ | $295.81_{(17.08)}$ | $96.06_{(6.46)}$ |
| FixedTime | $450.11_{(0.00)}$ | $394.34_{(0.00)}$ | $69.19_{(0.00)}$ | $441.19_{(0.00)}$ | $294.14_{(0.00)}$ | $66.72_{(0.00)}$ | $616.02_{(0.00)}$ | $301.33_{(0.00)}$ | $73.99_{(0.00)}$ |
| Maxpressure | 265.75(0.00) | $133.90_{(0.00)}$ | $\underline{40.20}_{(0.00)}$ | $273.20_{(0.00)}$ | $106.58_{(0.00)}$ | $\underline{38.25}(0.00)$ | $325.33_{(0.00)}$ | $68.99_{(0.00)}$ | $\underline{49.60}(0.00)$ |
| RL Methods |  |  |  |  |  |  |  |  |  |
| MPLight | $291.79_{(1.25)}$ | $171.70_{(0.92)}$ | $89.93_{(2.40)}$ | $304.51_{(0.88)}$ | 142.25(0.74) | $90.91_{(1.93)}$ | $345.60_{(0.96)}$ | $84.70_{(0.83)}$ | $81.97_{(2.79)}$ |
| AttendLight | $273.02_{(0.87)}$ | 144.05(0.74) | $55.93_{(2.12)}$ | $280.94_{(0.66)}$ | $115.52_{(0.93)}$ | $52.46_{(1.67)}$ | $322.94_{(0.78)}$ | $66.96_{(0.55)}$ | $55.19_{(1.41)}$ |
| PressLight | 275.85(0.74) | $148.18_{(0.81)}$ | $54.81_{(1.39)}$ | $281.46_{(0.75)}$ | $115.99_{(0.62)}$ | $47.27_{(2.38)}$ | 364.13(0.67) | $98.67_{(0.73)}$ | $90.33_{(1.40)}$ |
| CoLight | $266.39_{(0.60)}$ | $135.08_{(0.82)}$ | $53.33_{(2.02)}$ | $274.77_{(0.54)}$ | $108.28_{(0.72)}$ | $54.14_{(1.39)}$ | $322.85_{(0.65)}$ | $66.94_{(0.61)}$ | $61.82_{(2.38)}$ |
| LLMLight (with Generalist LLMs) |  |  |  |  |  |  |  |  |  |
| Qwen2-72B | 274.33(12.72) | $144.95_{(13.70)}$ | $54.94_{(3.68)}$ | $277.78_{(13.74)}$ | $112.13_{(11.71)}$ | $53.12_{(4.69)}$ | $321.91_{(14.73)}$ | $65.75_{(12.70)}$ | $66.52_{(5.68)}$ |
| Llama2-70B | $320.41_{(12.80)}$ | $210.13_{(11.78)}$ | $100.90_{(2.75)}$ | $324.52_{(13.82)}$ | $162.34_{(12.79)}$ | $99.87_{(4.76)}$ | $357.95_{(10.81)}$ | $93.21_{(11.77)}$ | $106.63_{(2.74)}$ |
| Llama3-70B | $271.60_{(7.76)}$ | $142.95_{(11.73)}$ | 54.55(2.70) | $277.49_{(10.78)}$ | $112.86_{(7.74)}$ | $51.76_{(2.71)}$ | 325.85(8.77) | 69.42(9.73) | $71.51_{(3.70)}$ |
| ChatGPT-3.5 | $501.36_{(11.90)}$ | $479.50_{(13.88)}$ | $154.19_{(4.85)}$ | $524.81_{(9.91)}$ | $393.21_{(12.87)}$ | $179.34_{(2.84)}$ | $463.04_{(10.89)}$ | $181.95_{(11.86)}$ | $191.87_{(3.83)}$ |
| GPT-4 | $\mathbf{2 6 4 . 7 0}_{(7.74)}$ | $\mathbf{1 3 2 . 5 3}_{(9.71)}$ | $46.16_{(1.69)}$ | $\mathbf{2 7 1 . 3 4}_{(8.75)}$ | $\mathbf{1 0 5 . 2 2}_{(7.72)}$ | $47.55_{(2.70)}$ | $\underline{318.71}(9.20)$ | $\underline{62.84}(7.62)$ | $58.09_{(1.37)}$ |
| Our Method |  |  |  |  |  |  |  |  |  |
| NeRM | $278.45_{(0.54)}$ | $149.20_{(0.42)}$ | $55.10_{(0.43)}$ | $288.70_{(0.49)}$ | $123.60_{(0.35)}$ | $54.80_{(0.39)}$ | $330.25_{(0.59)}$ | $72.10_{(0.56)}$ | $62.35_{(0.29)}$ |
| TPET | $\underline{265.58}(0.61)$ | $\underline{133.43}(0.47)$ | $\mathbf{3 6 . 8 0}_{(0.49)}$ | $\underline{271.67}(0.52)$ | $\underline{105.30}(0.38)$ | $\mathbf{3 5 . 0 8}_{(0.42)}$ | $\mathbf{3 1 3 . 6 4}_{(0.63)}$ | $\mathbf{5 9 . 1 3}_{(0.59)}$ | $\mathbf{3 1 . 4 1}_{(0.28)}$ |


Evaluation Metrics Following previous studies, we evaluate performance using three standard metrics. These are: Average Travel Time (ATT), the average time for a vehicle to travel from entry to exit; Average Queue Length (AQL), the average number of stationary vehicles across all lanes; and Average Wait Time (AWT), the average accumulated time vehicles spend in a stationary state.

Implementation Details All experiments are conducted within the CityFlow [23] simulation environment. The LLM Evolution Engine is implemented using the GLM-4-Flash model as its core. Our computational environment is equipped with an NVIDIA RTX 3070Ti GPU, an Intel i7-11700K CPU, and 32GB of RAM. During each iteration of the evolutionary loop, 20 policy candidates are generated. Following the critique from the CAF module and the overall fitness evaluation, the top 3 candidates are retained for the next generation. To assess the performance and stability of the discovered policies, each experiment is run three times and has 20 iterations, with the mean and standard deviation reported in our results.

Compared Models To provide a comprehensive evaluation, we consider three categories of comparison methods. First, traditional transportation strategies such as Random, FixedTime [8], and Maxpressure [17, 20, 10] are included as representative baselines. Second, we benchmark against several reinforcement learning algorithms, including MPLight [2], AttendLight [14], PressLight [18], and CoLight [19]. Finally, we instantiate LLMLight [9] with different large language model backbones, specifically GPT-4, ChatGPT-3.5, Qwen, Llama2, and Llama3.

### 4.2 Performance Comparison

The experimental results in Table 1 confirm that our TPET framework delivers strong performance, validating the hypothesis that an LLM-driven evolu-

![](https://cdn.mathpix.com/cropped/afe81209-f761-4ab2-92c6-111000490f45-09.jpg?height=495&width=1149&top_left_y=428&top_left_x=507)
Fig. 3: Performance and robustness comparison on key metrics (ATT, AQL, AWT). Lower values are better for all metrics. Each point represents the mean value, and the error bar represents the standard deviation (±SD) across multiple runs. Note the Y-axis is zoomed in for each metric to highlight variance. TPET achieves top-tier performance with minimal variance, in stark contrast to the high instability (large error bars) of LLM-based actors.

tionary process guided by SSA and CAF can discover specialized policies that outperform heuristics and rival complex models. TPET consistently surpasses traditional strategies such as FixedTime and Maxpressure, and establishes itself as highly competitive with state-of-the-art reinforcement learning methods and online LLM-Light actors. On key metrics like Average Travel Time, its performance is superior to or on par with the strongest baselines, while its exceptional results on Average Wait Time highlight the effectiveness of Attribution Feedback in addressing temporal blind spots often overlooked by other paradigms.

A particularly important comparison is with NeRM, which evolves policies using only sparse fitness scores and lacks our feedback modules. TPET achieves substantial gains over NeRM, demonstrating that the contributions of SSA and CAF are critical for effective policy discovery.

Beyond performance, TPET demonstrates exceptional stability and robustness. As shown in Figure 3, which reports mean performance and standard deviation, generalist LLM actors such as Qwen2-72B and GPT-4 suffer from large error bars, indicating instability. In contrast, TPET maintains consistently tight variance, often comparable to deterministic methods like Maxpressure. This stability confirms that TPET not only achieves strong performance but also delivers optimized and reliable policies, making it a practical solution for real-world traffic signal control.

### 4.3 Ablation Study

To validate the effectiveness of our framework's core components, we conduct an ablation study, with results shown in Table 2. We individually analyze the

Table 2: Ablation study.
| Models | Jinan-1 |  |  | Jinan-2 |  |  | Hangzhou |  |  |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- |
|  | ATT | AQL | AWT | ATT | AQL | AWT | ATT | AQL | AWT |
| TPET | $265.58_{(0.61)}$ | $133.93_{(0.47)}$ | $36.80_{(0.49)}$ | $271.67_{(0.52)}$ | $105.30_{(0.38)}$ | $35.08_{(0.42)}$ | $313.64_{(0.63)}$ | $59.13_{(0.59)}$ | $31.41_{(0.28)}$ |
| w/o SSA | $266.53_{(0.55)}$ | $135.04_{(0.43)}$ | $43.80_{(0.48)}$ | $273.08_{(0.50)}$ | $107.50_{(0.36)}$ | $40.43_{(0.41)}$ | $322.67_{(0.60)}$ | $66.70_{(0.57)}$ | $53.01_{(0.32)}$ |
| w/o CAF | $275.70_{(0.58)}$ | $146.94_{(0.46)}$ | $53.26_{(0.44)}$ | 285.32(0.53) | $120.18_{(0.39)}$ | $52.55_{(0.40)}$ | $326.96_{(0.62)}$ | 69.59(0.61) | $60.20_{(0.30)}$ |


contribution of our two proposed modules: (1) w/o SSA, which removes the Structured State Abstraction, forcing the policy to operate on less processed information; and (2) w/o CAF, which removes the Credit Assignment Feedback, reverting the evolution to a simpler search.

The results demonstrate that both components are indispensable. Removing SSA causes clear performance degradation, confirming that the temporal-logical facts it synthesizes provide crucial high-level abstractions for effective reasoning. The w/o CAF variant shows an even greater drop, indicating that without its targeted critique, the LLM-driven evolution lacks guidance. Together, SSA and CAF are essential for enabling TPET to discover specialized, high-performance policies.

### 4.4 Case Study

![](https://cdn.mathpix.com/cropped/afe81209-f761-4ab2-92c6-111000490f45-10.jpg?height=662&width=1192&top_left_y=1229&top_left_x=475)
Fig. 4: Evolution of TPET for TSC. We outline the key outputs of the SSA and CAF modules. Moreover, we present the best algorithm in the final iteration and compare it with Maxpressure.

To provide a qualitative understanding of our framework, we visualize the evolutionary discovery path of TPET against the NeRM baseline in Figure 4. This figure illustrates the progression from a simple initial policy to a specialized final heuristic, plotting the fitness improvement over generations.

During the evaluation of a policy, the SSA module monitors the runtime statistics. Its primary role is to translate high-dimensional numerical metrics,
which are incomprehensible to the LLM, into a set of interpretable, structured facts, such as the high congestion levels on specific roads shown in the figure. This structured information is then passed to the CAF module. CAF aggregates these structured facts from the simulation logs to generate a high-level reflection. This reflection summarizes the policy's defects and guides the main evolutionary direction, for instance, by shifting focus from a simple scalar fitness to a more balanced, multi-faceted one. This structured critique then informs the next code revolution, allowing the LLM to make targeted, intelligent modifications based on concrete, interpretable feedback. This iterative loop of SSA translation and CAF-guided reflection enables TPET to efficiently navigate the search space and discover a robust, multi-layered final heuristic that significantly outperforms the standard MaxPressure baseline.

## 5 Conclusion

In this paper, we presented TPET framework, an approach utilizes LLM as an evolution engine. Our core contribution lies in architecting a structured feedback loop: the SSA module provides interpretable real-time traffic states, which are then analyzed by the CAF module to generate precise, actionable critiques detailing policy defects. This structured feedback loop empowers the LLM to iteratively debug and refine heuristic policy code, moving beyond opaque optimization towards transparent, explainable, and continually improving control strategies. TPET demonstrates significant advancements in policy interpretability, development efficiency, and performance over traditional methods. We believe this framework paves a robust path for future research into adaptive, LLMguided intelligent transportation systems that prioritize both effectiveness and transparency.

## References

1. Bilal, H., Rehman, A., Aslam, M.S., Ullah, I., Chang, W.J., Kumar, N., Almuhaideb, A.M.: Hybrid trafficai: A generative ai framework for real-time traffic simulation and adaptive behavior modeling. IEEE Transactions on Intelligent Transportation Systems (2025)
2. Chen, C., Wei, H., Xu, N., Zheng, G., Yang, M., Xiong, Y., Xu, K., Li, Z.: Toward a thousand lights: Decentralized deep reinforcement learning for large-scale traffic signal control. Proceedings of the AAAI Conference on Artificial Intelligence (2020)
3. Dorigo, M., Di Caro, G.: Ant colony optimization: a new meta-heuristic. In: Proceedings of the 1999 Congress on Evolutionary Computation-CEC99 (Cat. No. 99TH8406) (1999)
4. Fred Glover, M.L.: Tabu Search Principles (1997)
5. Guo, Q., Li, X., Chen, J., Guo, Z., Li, X., Zhang, L., Li, L.: A dual large language models architecture with herald guided prompts for parallel fine grained traffic signal control. arXiv (2025)
6. Guo, S., Yin, N., Kwok, J., Yao, Q.: Nested-refinement metamorphosis: Reflective evolution for efficient optimization of networking problems. In: Findings of the Association for Computational Linguistics: ACL 2025 (2025)

7. Kennedy, J., Eberhart, R.: Particle swarm optimization. In: Proceedings of ICNN'95 - International Conference on Neural Networks (1995)
8. Koonce, P., Rodegerdts, L.A., Lee, K., Quayle, S., Beaird, S., Braud, C., Bonneson, J.A., Tarnoff, P.J., Urbanik, T.: Traffic signal timing manual. Technical report, Federal Highway Administration, United States (2008)
9. Lai, S., Xu, Z., Zhang, W., Liu, H., Xiong, H.: Llmlight: Large language models as traffic signal control agents. arXiv (2024)
10. Levin, M.W.: Max-pressure traffic signal timing: A summary of methodological and experimental results. Journal of Transportation Engineering, Part A: Systems (2023)
11. Liao, X.C., Mei, Y., Zhang, M.: Gplight+: A genetic programming method for learning symmetric traffic signal control policy. IEEE Transactions on Evolutionary Computation (2025)
12. Liu, F., Xialiang, T., Yuan, M., Lin, X., Luo, F., Wang, Z., Lu, Z., Zhang, Q.: Evolution of heuristics: Towards efficient automatic algorithm design using large language model. In: Forty-first International Conference on Machine Learning (2024)
13. Movahedi, M., Choi, J.: The crossroads of llm and traffic control: A study on large language models in adaptive traffic signal control. IEEE Transactions on Intelligent Transportation Systems (2025)
14. Oroojlooy, A., Nazari, M., Hajinezhad, D., Silva, J.: Attendlight: Universal attention-based reinforcement learning model for traffic signal control. In: Advances in Neural Information Processing Systems (2020)
15. Romera-Paredes, B., Barekatain, M., Novikov, A., Balog, M., et al: Mathematical discoveries from program search with large language models. Nature (2024)
16. Shelby, S.G.: Single-intersection evaluation of real-time adaptive traffic signal control algorithms. Transportation Research Record 1867(1), 183-192 (2004)
17. Varaiya, P.: Max pressure control of a network of signalized intersections. Transportation Research Part C: Emerging Technologies (2013)
18. Wei, H., Chen, C., Zheng, G., Wu, K., Gayah, V., Xu, K., Li, Z.: Presslight: Learning max pressure control to coordinate traffic signals in arterial network. In: Proceedings of the 25th ACM SIGKDD International Conference on Knowledge Discovery \& Data Mining (2019)
19. Wei, H., Xu, N., Zhang, H., Zheng, G., Zang, X., Chen, C., Zhang, W., Zhu, Y., Xu, K., Li, Z.: Colight: Learning network-level cooperation for traffic signal control. In: Proceedings of the 28th ACM international conference on information and knowledge management. pp. 1913-1922 (2019)
20. Wu, Q., Zhang, L., Shen, J., Lü, L., Du, B., Wu, J.: Efficient pressure: Improving efficiency for signalized intersections. arXiv (2021)
21. Ye, H., Wang, J., Cao, Z., Berto, F., Hua, C., Kim, H., Park, J., Song, G.: Reevo: Large language models as hyper-heuristics with reflective evolution. In: Advances in Neural Information Processing Systems (2024)
22. Yuan, Z., Lai, S., Liu, H.: Collmlight: Cooperative large language model agents for network-wide traffic signal control. arXiv (2025)
23. Zhang, H., Feng, S., Liu, C., Ding, Y., Zhu, Y., Zhou, Z., Zhang, W., Yu, Y., Jin, H., Li, Z.: Cityflow: A multi-agent reinforcement learning environment for large scale city traffic scenario. In: Proceedings of The World Wide Web Conference (WWW). pp. 3620-3624. ACM (2019)
24. Zhang, L., Wu, Q., Shen, J., Lü, L., Du, B., Wu, J.: Expression might be enough: representing pressure and demand for reinforcement learning based traffic signal control. In: Proceedings of the 39th International Conference on Machine Learning (2022)
