# DSIP: A Dynamic Coordination Planner for Signal-Free Intersections Using Diffusion-Model-Based Multi-Agent Motion Planning 

Qian Hu, Haoyang Peng, Songan Zhang*, Ming Yang, Member, IEEE, and Hongtei Eric Tseng, Member, IEEE


#### Abstract

Traffic signal control at urban intersections inherently introduces stop-and-go behavior, resulting in increased delays and reduced traffic efficiency, especially under high traffic demand. With the emergence of connected and automated vehicles (CAVs), trajectory-level coordination has emerged as a high-potential strategy to augment or transcend conventional phase-based management. This paper proposes DSIP (Diffusionmodel-based Signal-free Intersection Planner), a multi-agent motion planning framework driven by a generative diffusion process. DSIP shifts the intersection management paradigm from discrete temporal phasing to continuous multi-vehicle trajectory optimization. This work evaluates the theoretical upper-bound performance of this coordination strategy under idealized communication and execution conditions to isolate the core benefits of the diffusion-driven approach. Using the SUMO platform, we evaluate DSIP across diverse four-leg intersection configurations. Experimental results demonstrate that DSIP significantly reduces average delay and maintains higher average speed compared to both fixed-time signal control and state-of-the-art reinforcementlearning-based controllers, particularly in medium- to highdensity traffic. These findings suggest that diffusion-based trajectory planning provides a scalable and robust foundation for future autonomous intersection management. By unlocking latent intersection capacity through software-defined coordination, this approach offers a cost-effective pathway to improve urban traffic flow efficiency without requiring physical infrastructure expansion.


Index Terms-Signal-free intersection control, autonomous intersection management, multi-agent motion planning, diffusionmodel-based planning.

## I. Introduction

IN the face of the global climate crisis, the transportation industry is undergoing a systemic transformation toward low-carbon and sustainable practices. A critical challenge in this transition is the environmental footprint of urban intersections, where idling and frequent stop-and-go maneuvers lead to incomplete fuel combustion, excessive energy waste, and elevated carbon emissions [1]. Empirical research highlights the severity of this issue: when the average vehicle speed drops from 35 km/h to 15 km/h (i.e., traffic conditions deteriorate

[^0]from normal to severely congested), the fuel consumption of gasoline, diesel, and liquefied petroleum gas (LPG) vehicles increases by 81 ± 16\%, 60 ± 15\%, and 107 ± 16\%, respectively, resulting in a significant increase in carbon emissions [2]. Though less sensitive than conventional vehicles, electric vehicles (EVs) still consume 12-22\% more electricity during frequent stops and idling [3]. This highlights the importance of reducing intersection delays for both conventional and electric vehicles. While numerous researchers have attempted to address this issue by optimizing driving strategies on individual vehicles, such as the eco-approach and departure (EAD) strategy [4], such approaches still rely on driver operation and lack systemic coordination. Consequently, enhancing traffic flow at these critical nodes through automated control is imperative for achieving broader emission reduction goals.

Since the seminal Webster formula [5], intersection control has evolved from pre-timed to actuated strategies, yet these remain unresponsive to dynamic or long-term traffic conditions [6]. Recently, reinforcement learning approaches employing complex reward functions [7] and hierarchical architectures [8] have achieved significant improvements; however, they still encounter the fundamental barrier of the curse of dimensionality [6]. Specifically, attempting to optimize phase sequences across multiple intersections or incorporating detailed vehicle states leads to an exponential expansion of the state-action space, hindering efficient policy convergence and limiting scalability under high-density traffic conditions.

Meanwhile, with the development of autonomous driving technology, especially connected and automated vehicles (CAVs) [9], and the maturity of Vehicle-to-Everything (V2X) communication [10], employing strategies such as virtual spring [11], it becomes possible to control vehicles at signalfree intersections. Early pioneering works such as VICS [12] demonstrated the potential of trajectory-level coordination under a model predictive control framework, achieving significant improvements in delay and throughput compared to signalized control. Later, Malikopoulos et al. [13] formulated a longitudinal speed optimization framework for energy-efficient and stop-free CAV passage at signal-free intersections. Lee and Park [14] investigated cooperative vehicle intersection control under connected-vehicle environments and demonstrated the potential benefits of vehicle-level coordination compared with conventional signalized control. Xu et al. [15] further studied distributed conflict-free cooperation for multiple con-
nected vehicles at unsignalized intersections, reinforcing the feasibility of centralized and distributed coordination under idealized CAV assumptions. Despite their achievements, these conventional coordination methods struggle to characterize the complex, non-linear joint trajectory distributions of multiple interacting agents, often leading to sub-optimal or unsafe plans in dynamic environments.

Building upon this line of research, this paper investigates whether diffusion-model-based multi-agent motion planning can serve as an effective coordination mechanism for signalfree intersections. Unlike the aforementioned optimizationbased approaches that rely on rigid, deterministic formulations, our diffusion-model-based method combines learned singleagent trajectory priors with a CBS-based coordination layer to resolve inter-vehicle conflicts. In this way, our study evaluates the potential of continuous vehicle-level planning as an alternative to conventional signalized intersection control in future CAV-intensive traffic environments. Similar assumptions have been adopted in prior studies on signal-free intersection control and CAV-based coordination, such as [15]. Our work follows two core standard assumptions of the field:

1) The traffic stream consists exclusively of CAVs governed by a centralized coordination framework, ensuring precise controllability of all vehicles within the intersection conflict zone;
2) The V2X communication environment is assumed to be perfect with negligible transmission latency and packet loss, thereby isolating the evaluation to the core planning capabilities and upper-bound performance of the proposed method.

In this paper, we introduce DSIP (Diffusion-model-based Signal-free Intersection Planner), a diffusion-model-based multi-agent motion planner for urban signal-free intersections to solve the problem shown in Fig. 1. Our main contributions are:

1) We develop a diffusion-model-based multi-agent motion planner for signal-free intersection management, which jointly optimizes traffic efficiency for large-scale multi-vehicle coordination.
2) We propose a coordination strategy that combines preintersection trajectory initialization with periodic trajectory refresh and step-wise execution within the intersection, maintaining collision-free operation under the idealized SUMO execution setting.
3) We provide comprehensive simulation results with SUMO [16] demonstrating that trajectory-level coordination can achieve superior traffic efficiency and safety compared to traditional signalized control and state-of-the-art reinforcement-learning-based baselines.

The remainder of this paper is organized as follows. Section II introduces some existing research findings related to the problem. The detailed settings of the simulation are included in Section III. Section IV describes the core methods we used, and briefly introduces the traffic signal settings used for the baseline. Sections V and VI present the simulation results and conclude the entire paper, respectively.

## II. Related Works

To position our proposed DSIP framework within the existing literature, this section reviews relevant research across two major paradigms. We first examine Traffic Signal Control (Section II-A), which outlines the traditional and learningbased baselines for intersection management. We then delve into Multi-agent Motion Planning Methodologies (Section II-B), focusing on how CAVs leverage optimization and learningdriven approaches to achieve conflict-free coordination in traffic environments.

## A. Traffic Signal Control

Intersection control has evolved from fixed-time methods [5] to adaptive systems like SCOOT [17] and SCATS [18], which leverage real-time data but primarily optimize local intersections. Subsequent arterial coordination [19], [20] expanded scope to corridors, often at the expense of side streets, while network-wide frameworks like PRODYN [21] achieved broader balance. However, these optimization-based control methods face the dual challenges of insufficient flexibility and high system complexity in practical deployment.

Driven by advancements in artificial intelligence and vehicle-infrastructure cooperation, deep learning and reinforcement learning (RL) have emerged as prominent approaches for signal control. Early foundational works demonstrated the feasibility of using Deep Q-Networks for adaptive timing [7, 22, 23]. For instance, Wei et al. [7] employed a DQN framework to learn optimal phase actions, while Tan et al. [8] introduced hierarchical architectures for network-wide coordination. To further address scalability, advanced frameworks such as MP-Light [24], CoLight [25], and AttentionLight [26] were developed to enhance network-level cooperation and adaptivity. While these methods represent the state-of-the-art in intelligent signal control, they fundamentally operate within the phase-based timing paradigm. Consequently, they cannot fully eliminate the stop-and-go behavior inherent to signalized intersections, which motivates our exploration of signal-free trajectory-level coordination.

## B. Multi-Agent Motion Planning Methodologies

Traditional multi-agent planning primarily relies on graph search, sampling-based algorithms, and Multi-Agent Path Finding (MAPF) formulations [27, 28, 29, 30, 31, 32], which inherently suffer from exponential computational growth in high-density scenarios [33]. To overcome these scalability bottlenecks, data-driven methodologies have shifted the paradigm toward learned motion representations. While imitation learning [34, 35, 36] and early generative frameworks (e.g., Motion Planning Diffusion [37]) successfully bypass explicit search to generate smooth trajectories, they are predominantly restricted to single-agent scenarios and lack inherent mechanisms for collective coordination.

To bridge this gap, recent advancements integrate datadriven approaches into multi-agent planning to address scalability challenges [32]. While methods like MotionDiffuser [38] and Diffusion Policy [39] excel in trajectory generation, they

![](https://cdn.mathpix.com/cropped/856264bd-4476-4bf2-a87a-e07e90d90764-03.jpg?height=962&width=1571&top_left_y=271&top_left_x=251)
Fig. 1. Inherent limitations of typical intersection management schemes and the core framework of this work: (a) Uncoordinated driving of connected and automated vehicles (CAVs) at signal-free intersections brings severe collision risk in the conflict zone; (b) Traditional fixed-cycle traffic light control eliminates collision risk, but introduces mandatory vehicle stops and large traffic delay, resulting in inherent low road utilization; (c) This paper proposes the DSIP scheme, which realizes collision-free and stop-free intersection passing through trajectory coordination of CAVs with fixed driving routes.

often struggle with explicit multi-agent coordination [40]. In contrast, Multi-agent Motion Planning with Diffusion Models (MMD) [41] offers a scalable framework by hybridizing search strategies with generative models and soft constraints. However, direct deployment in structured urban intersections requires additional scenario-specific modeling for vehicle routes, road geometry, and traffic rules.

Synthesizing the aforementioned analysis, the diffusionbased multi-agent planning framework in [41] is adopted as the methodological foundation of this study. This framework provides a generative formulation for coordinated motion planning, making it well suited for modeling continuous trajectory interactions among multiple agents. Compared with conventional search- or optimization-based planning methods, diffusion-based planning offers a flexible and scalable mechanism for generating diverse, feasible, and smooth trajectories under complex interaction constraints.

Building upon this foundation, this work establishes a signal-free intersection coordination framework tailored to CAV coordination in structured urban traffic environments. Specifically, the proposed method combines single-agent diffusion-based trajectory generation with search-based multivehicle conflict resolution, enabling trajectory-level coordination in dense vehicle flows. This generative formulation enables the output of socially compliant, collision-free trajectories without relying on discrete phase-based signal control. In this way, the proposed framework bridges diffusion-based multi-agent planning with signal-free intersection management, providing a robust basis for evaluating trajectory-level coordination in future CAV-intensive traffic systems.

## III. Simulation

This section describes the SUMO-based simulation environment used to evaluate the proposed DSIP framework. To ensure a systematic comparison with traffic signal baselines, we design a series of controlled intersection scenarios by varying lane configurations and traffic densities. The simulation explicitly models intersection geometry, vehicle flows, and traffic rules. By isolating traffic demand and network topology, this setup facilitates a comprehensive assessment of efficiency, safety, and capacity across different operational conditions.

## A. Basic Settings of the Intersection for Experiment

Consistent with the idealized coordination assumptions outlined in Section I, the simulation environment standardizes intersection geometry and operational rules across all scenarios. Specifically, the evaluation is conducted across three distinct lane configurations and five traffic density levels, spanning from normal to highly saturated regimes. This controlled setup isolates the core algorithmic performance of the DSIP framework by eliminating confounding variables such as infrastructure heterogeneity and communication latency.

TABLE I
Experimental Traffic Flow Density Settings
| Direction | L\&R | S |
| :--- | :--- | :--- |
| Minimum Density (MinD) | 240 | 480 |
| Low Density (LowD) | 300 | 600 |
| Medium Density (MedD) | 384 | 768 |
| High Density (HigD) | 480 | 960 |
| Maximum Density (MaxD) | 600 | 1200 |


L/R refers to left-turning and right-turning vehicles; S refers to straight-through vehicles; The unit of traffic density is veh/(h ⋅ lane).

1) Intersection Geometry and Traffic Demand: In this work, we simulate three isolated four-leg intersections with varying lane configurations: two-way roads with 4, 6, and 8 lanes. These scenarios share identical geometric and operational parameters, differing only in lane count to isolate the impact of intersection scale. For each configuration, five distinct traffic density levels were defined, as summarized in Table I, enabling systematic assessment across low- to high-saturation regimes.

Here, the traffic demand is scaled proportionally with the number of lanes to maintain consistent saturation levels across different intersection configurations. The turning movement distribution follows a fixed ratio of Left : Straight : Right = 1 : 2 : 1, reflecting typical urban intersection patterns [42]. Regarding traffic density selection, the fourth and fifth density levels (HigD and MaxD in Table I) represent high-saturation regimes that challenge conventional signalized control strategies.

Vehicles depart from the four approaches of the intersection. The departure time and initial location are controlled by a random seed. A Gaussian departure process is used to introduce actual time variability while maintaining controllable average traffic demand. The departure interval follows a Gaussian distribution:

$$
\Delta T_{\text {interval }} \sim \mathcal{N}\left(\frac{3600}{n d}, 1\right),
$$

where $n$ denotes the number of lanes, and $d$ is the traffic density value as specified in Table I.
2) Traffic Regulations and Safety Constraints: The simulated intersection was modeled as an urban road segment with a centerline, and the maximum speed limit was set to 50 km/h (13.9 m/s) [43]. To ensure operational safety, a minimum inter-vehicle gap of 1.5 meters was enforced; violations of this threshold were recorded as potential collisions [44]. All remaining vehicle dynamics parameters, including acceleration profiles and car-following behavior, were governed by SUMO's default microscopic traffic models to maintain consistency with established simulation practices.

## B. Metrics for Measuring Traffic Efficiency

The primary metrics for assessing traffic efficiency center on average time loss and average speed, both of which serve as proxies for energy consumption and emission performance, aligning with the low-carbon motivation of this study.

1) Average Time Loss: Following SUMO's standard definition, the time loss for vehicle $i$ is calculated as the difference between its actual travel time and the theoretical optimal travel time under free-flow conditions:

$$
\text { TimeLoss }_{i}=T_{\text {actual }, i}-T_{\text {optimal }, i}=T_{\text {actual }, i}-\frac{d_{i}}{v_{\max , i}},
$$

where $T_{\text {actual }, i}$ denotes the actual travel time of vehicle $i$ through the intersection region, $d_{i}$ represents the trip distance within the evaluation zone, and $v_{\text {max }, i}$ is the maximum allowed speed on the corresponding road segment (set to 50 km/h in our experimental setup). At each logging step, the average time loss is computed over all vehicles currently active in the simulation:

$$
\overline{\text { TimeLoss }}=\frac{1}{N} \sum_{i=1}^{N} \text { TimeLoss }_{i} .
$$

This metric quantifies the cumulative delay induced by intersection conflicts and control strategies, with higher values indicating greater efficiency losses and corresponding increases in fuel consumption due to prolonged idling and stop-and-go behavior.
2) Average Speed: At each logging step, the average speed is computed as the mean instantaneous speed of all vehicles currently active in the simulation:

$$
\bar{v}=\frac{1}{N_{\mathrm{act}}} \sum_{i=1}^{N_{\mathrm{act}}} v_{i},
$$

where $N_{\text {act }}$ denotes the number of active vehicles at the current logging step, and $v_{i}$ is the instantaneous speed of vehicle $i$ reported by SUMO. Alternatively, for individual vehicle analysis, the mean speed can be expressed as:

$$
\bar{v}_{i}=\frac{1}{T_{i}} \int_{0}^{T_{i}} v_{i}(t) d t \approx \frac{1}{K} \sum_{k=1}^{K} v_{i}\left(t_{k}\right)
$$

where $v_{i}\left(t_{k}\right)$ represents the instantaneous speed of vehicle $i$ at simulation time step $t_{k}$, and $K$ is the total number of time steps during the traversal period. This metric reflects the smoothness of traffic flow, with higher and more stable speeds indicating reduced acceleration/deceleration events and lower energy waste.

We analyze the temporal evolution of average delay and compare steady-state speeds across control methods under identical intersection geometry and traffic demand. To evaluate operational safety, we additionally monitor collision avoidance performance by recording the count of critical proximity events (inter-vehicle gaps below the 1.5 m safety threshold) and abrupt deceleration incidents, defined as longitudinal deceleration exceeding SUMO's emergency braking threshold. These safety metrics provide a conservative assessment of the planner's robustness under high-density coordination.

## IV. Methodology

This section details the methodology of the proposed signalfree intersection management framework. We first describe the diffusion-model-based multi-agent motion planning algorithm
designed for signal-free intersection. The formulation of motion optimization, collision avoidance constraints, and vehiclelevel control logic is then presented to clarify how continuous, conflict-free coordination is achieved in real time. Finally, the configuration of the signalized baseline is briefly summarized.

## A. Diffusion-Model-Based Multi-Agent Motion Planning Algorithm

To construct the proposed planner for signal-free intersections, we formulate the coordination task as a constrained trajectory generation problem in a two-dimensional road workspace. The SUMO road network is projected onto a global Cartesian coordinate system, where lane centerlines, lane shapes, lane boundaries, and map limits are obtained through the TraCI interface. For vehicle $i$, the route assigned by SUMO is denoted by $\Gamma_{i}$, which specifies its entry edge, turning movement, and exit edge. Based on this route, a start position and a destination position are extracted from the first and last road segments, respectively.

For vehicle $i$, the generated trajectory over a finite horizon is written as

$$
\mathbf{X}_{i}=\left\{\mathbf{x}_{i, 0}, \mathbf{x}_{i, 1}, \ldots, \mathbf{x}_{i, H}\right\},
$$

where $H$ is the planning horizon and $h$ is the discrete time index. The trajectory state is defined as

$$
\mathbf{x}_{i, h}=\left[x_{i, h}, y_{i, h}\right]^{\top},
$$

where ( $x_{i, h}, y_{i, h}$ ) denotes the planned position of vehicle $i$ in the global SUMO map at time step $h$. The trajectory is later executed in SUMO by moving the vehicle to the corresponding planned positions, while the step-wise velocity is calculated from the displacement between adjacent trajectory points.

In this work, the diffusion planner is not trained from scratch for the intersection scenario. Instead, we employ a pretrained single-agent diffusion planner following the framework in [41], and couple it with SUMO-specific route extraction, lane constraints, and multi-vehicle conflict resolution. The diffusion model provides a learned single-agent trajectory prior, while the CBS-based coordination layer handles conflicts among multiple vehicles. Let $\Theta_{i}$ denote the task condition of vehicle $i$, including its start position, destination position, assigned route $\Gamma_{i}$, planning horizon, and map validity constraints. Let $\mathcal{B}_{i}$ denote the constraint set imposed on vehicle $i$, including lane-following soft constraints and collisionavoidance constraints generated during multi-vehicle planning.

The desired trajectory is obtained by maximizing the posterior probability conditioned on the traffic task and constraints:

$$
\mathbf{X}_{i}^{*}=\underset{\mathbf{X}_{i}}{\arg \max } \log P_{\theta}\left(\mathbf{X}_{i} \mid \Theta_{i}, \mathcal{B}_{i}\right) .
$$

Equivalently, this posterior maximization can be written as a cost minimization problem:

$$
\mathbf{X}_{i}^{*}=\underset{\mathbf{X}_{i}}{\arg \min } \mathcal{L}_{i}^{\text {post }}\left(\mathbf{X}_{i}\right),
$$

where the posterior cost is defined as

$$
\mathcal{L}_{i}^{\text {post }}=\mathcal{L}_{i}\left(\mathbf{X}_{i} ; \Theta_{i}, \mathcal{B}_{i}\right)-\lambda_{\mathrm{p}} \log P_{\theta}\left(\mathbf{X}_{i}\right) .
$$

Here, $P_{\theta}\left(\mathbf{X}_{i}\right)$ denotes the trajectory prior represented by the pre-trained diffusion model, $\lambda_{\mathrm{p}}$ is the weight of this learned prior, and $\mathcal{L}_{i}$ represents the traffic-related trajectory cost. In the SUMO intersection scenario, this objective means that the generated trajectory should remain close to the learned smooth-motion distribution, satisfy the given start and destination conditions, follow the assigned route as much as possible, and avoid conflicts with other vehicles.

The traffic-related trajectory cost is written as

$$
\mathcal{L}_{i}=\lambda_{\mathrm{g}} \mathcal{L}_{\text {goal }}+\lambda_{1} \mathcal{L}_{\text {lane }}+\lambda_{\mathrm{s}} \mathcal{L}_{\text {smooth }}+\lambda_{\mathrm{c}} \mathcal{L}_{\text {col }},
$$

where $\mathcal{L}_{\text {goal }}$ penalizes deviation from the destination position extracted from the SUMO route, $\mathcal{L}_{\text {lane }}$ encourages the generated trajectory to remain near the lane points obtained from TraCI, $\mathcal{L}_{\text {smooth }}$ suppresses abrupt trajectory changes, and $\mathcal{L}_{\text {col }}$ penalizes potential conflicts with other vehicles. The weights $\lambda_{\mathrm{g}}, \lambda_{\mathrm{l}}, \lambda_{\mathrm{s}}$, and $\lambda_{\mathrm{c}}$ control the relative importance of destination reaching, lane following, smoothness, and collision avoidance.

The diffusion prior follows a standard denoising process in trajectory space. A clean single-agent trajectory $\mathbf{X}_{i}^{0}$ is progressively perturbed into a noisy trajectory $\mathbf{X}_{i}^{m}$ :

$$
q\left(\mathbf{X}_{i}^{m} \mid \mathbf{X}_{i}^{0}\right)=\mathcal{N}\left(\sqrt{\bar{\alpha}_{m}} \mathbf{X}_{i}^{0},\left(1-\bar{\alpha}_{m}\right) \mathbf{I}\right),
$$

where $m \in\{1, \ldots, M\}$ is the diffusion step, $M$ is the total number of diffusion steps, $\alpha_{m}=1-\beta_{m}, \bar{\alpha}_{m}=\prod_{\ell=1}^{m} \alpha_{\ell}$, and $\beta_{m}$ is the variance schedule. In the present framework, this process is provided by the pre-trained single-agent diffusion planner and is used as a generative prior for two-dimensional trajectory generation.

During online planning, the reverse denoising process starts from a noisy trajectory and gradually recovers a feasible trajectory. At each reverse step, the network predicts a denoised trajectory mean:

$$
\boldsymbol{\mu}_{i}^{m-1}=\boldsymbol{\mu}_{\theta}\left(\mathbf{X}_{i}^{m}, m, \Theta_{i}\right),
$$

where $\boldsymbol{\mu}_{\theta}$ is the denoising network and $\Theta_{i}$ provides the start and destination conditions of vehicle $i$. The task-related guidance gradient is computed as

$$
\mathbf{g}_{i}^{m-1}=\nabla_{\mathbf{X}_{i}} \mathcal{L}_{i}\left(\boldsymbol{\mu}_{i}^{m-1} ; \Theta_{i}, \mathcal{B}_{i}\right) .
$$

The guided reverse sampling step is then expressed as

$$
\mathbf{X}_{i}^{m-1} \sim \mathcal{N}\left(\widehat{\boldsymbol{\mu}}_{i}^{m-1}, \beta_{m-1} \mathbf{I}\right),
$$

where the guided mean is

$$
\widehat{\boldsymbol{\mu}}_{i}^{m-1}=\boldsymbol{\mu}_{i}^{m-1}-\eta \beta_{m-1} \mathbf{g}_{i}^{m-1}
$$

Here, $\eta$ is the guidance step size. The negative gradient direction in Eq. (16) guides the sampled trajectory toward lower task cost, so that lane-following, smoothness, and collisionrelated constraints can influence the denoising process.

Lane information from SUMO is introduced as soft geometric constraints. For the current lane of vehicle $i$, a set of reference points is sampled from the lane shape:

$$
\mathcal{P}_{i}^{\text {lane }}=\left\{\mathbf{p}_{i, 1}, \mathbf{p}_{i, 2}, \ldots, \mathbf{p}_{i, N_{i}}\right\},
$$

where $\mathbf{p}_{i, n} \in \mathbb{R}^{2}$ is the $n$-th reference point on the lane centerline and $N_{i}$ is the number of sampled lane points. These
points are associated with the planning horizon and added to the single-agent planner as soft constraints. The corresponding lane-following cost can be written as

$$
\mathcal{L}_{\text {lane }}=\sum_{h=0}^{H} d^{2}\left(\mathbf{x}_{i, h}, \mathcal{P}_{i}^{\text {lane }}\right),
$$

where $d\left(\mathbf{x}_{i, h}, \mathcal{P}_{i}^{\text {lane }}\right)$ denotes the distance from the planned position $\mathbf{x}_{i, h}$ to the nearest lane reference point. This term does not force the trajectory to exactly coincide with the lane centerline, but encourages route-consistent motion within the SUMO road geometry.

For collision handling, each vehicle is represented by a planar position with a safety radius in the diffusion planning layer. A conflict-related constraint is denoted as

$$
b=\left(\mathbf{c}_{b}, \rho_{b}, \mathcal{H}_{b}\right),
$$

where $\mathbf{c}_{b}$ is the center of a potential conflict region, $\rho_{b}$ is the safety radius, and $\mathcal{H}_{b}$ is the active time-index set of the constraint. The collision penalty for vehicle $i$ is written as

$$
\mathcal{L}_{\mathrm{col}}=\sum_{b \in \mathcal{B}_{i}} \sum_{h \in \mathcal{H}_{b}}\left[\rho_{b}-d_{i, b, h}\right]_{+}^{2},
$$

where $[z]_{+}=\max (z, 0)$, and $d_{i, b, h}$ denotes the distance between vehicle $i$ and the conflict center at time step $h$ :

$$
d_{i, b, h}=\left\|\mathbf{x}_{i, h}-\mathbf{c}_{b}\right\|_{2} .
$$

This formulation matches the disk-based two-dimensional planning model used by the pre-trained planner and provides a conservative safety margin for SUMO vehicle coordination.

Multi-vehicle coordination is handled by a CBS-based conflict-resolution module. For the set of vehicles currently active in SUMO, each vehicle is assigned an individual diffusion planner with its own start and destination positions. The multi-vehicle trajectory set at a planning query is denoted as

$$
\mathcal{X}=\left\{\mathbf{X}_{1}, \mathbf{X}_{2}, \ldots, \mathbf{X}_{n}\right\},
$$

where $n$ is the number of vehicles included in the current planning call. The CBS-based module checks conflicts among the generated trajectories and adds corresponding constraints to the affected low-level diffusion planners. If a conflict between vehicles $i$ and $j$ is detected around time step $h_{c}$, a new constraint can be represented as

$$
b_{i j, h_{c}}=\left(\mathbf{c}_{i j, h_{c}}, \rho_{i j},\left[h_{c}-\Delta h, h_{c}+\Delta h\right]\right),
$$

where $\mathbf{c}_{i j, h_{c}}$ is the conflict center, $\rho_{i j}$ is the required safety radius, and $\Delta h$ defines the temporal width of the constraint. The affected single-agent planner then regenerates a trajectory under the updated constraint set through the guided denoising process in Eqs. (13)-(16). In this way, the framework combines the generative ability of the pre-trained diffusion planner with search-based multi-vehicle conflict resolution.

For clarity, the above CBS-based multi-vehicle planning procedure is denoted as CBS-Diffusion-Plan in Algorithm 1. It takes the active single-agent diffusion planners as input, detects trajectory conflicts, adds the corresponding spatio-temporal constraints to the affected planners, and returns the updated multi-vehicle trajectory set.

Finally, the generated trajectory is converted into SUMO vehicle motion through TraCI. At each simulation step, the planned position is obtained from the stored trajectory, adjusted to remain within the map boundary when necessary, and sent to SUMO. The vehicle heading is calculated from two adjacent planned positions. Thus, the diffusion planner determines the desired position sequence, while SUMO provides the road network, vehicle route, and traffic-state update.

## B. Control Logic for Vehicle Motion and Trajectory

To meet the real-time requirements of traffic scenarios, this paper adopts a two-stage coordination strategy under the fixedroute constraint of SUMO. The diffusion planner generates multi-vehicle trajectories periodically, while SUMO executes the stored trajectory points at each simulation step.

1) Pre-calculation (Pre-intersection Stage): Before a vehicle crosses the stop line, SUMO's built-in lane-changing and routing information [45] is used to determine its legal route. The proposed framework extracts the start and destination positions from the first and last edges of this route, checks whether they are within the map boundary, and initializes an individual diffusion planner for the vehicle. Lane reference points are also sampled from the current lane shape and added as soft constraints to encourage route-consistent motion.

A trajectory validity check and multi-vehicle planning query are performed every four simulation steps. Since the SUMO simulation step is 0.1 s, the planning result is refreshed every 0.4 s. At each planning query, active vehicles are collected, invalid or departed vehicles are removed, and the CBS-based module is called to generate conflict-free trajectories for the valid vehicles. If some vehicles have invalid start or destination positions, they are excluded from the current planning query, while valid vehicles continue to be planned.
2) Real-time fine-tuning (In-intersection Stage): After vehicles enter the interaction area of the intersection, the system continues to execute the latest planned trajectories at every SUMO simulation step. Although the vehicle position is updated every 0.1 s, the diffusion-based multi-vehicle planning result is refreshed every four steps to balance planning latency and traffic responsiveness. Newly active vehicles are initialized when they appear in SUMO, and the next planning query incorporates them into the multi-vehicle coordination process.

At each execution step, the target position is read from the stored trajectory. If the target position exceeds the map boundary, it is clipped to the valid map range. The vehicle heading is calculated from the direction between the current planned position and the next planned position. The vehicle is then moved to the target position through the TraCI interface, while keeping its SUMO route as the reference. This process enables the generated trajectory to be reflected in the microscopic traffic simulation without claiming direct low-level vehicle actuation.
3) Path Confirmation (Legality \& Safety Validation): To ensure the legality and safety of all generated trajectories, a two-stage path confirmation mechanism is applied throughout the planning process:
a) Static path confirmation before vehicle departure: The predefined SUMO route is checked before planner initialization. The start and destination positions extracted from the route must lie within the calculated map boundary. If a position is outside the valid range, it is clipped to the nearest valid map position. Lane polygons and lane shapes are used to verify whether the route-related positions are consistent with the road geometry.
b) Dynamic path confirmation during operation: During simulation, the set of active vehicles is updated at every step. Vehicles that have departed are removed from the planner and trajectory records. Before each planning query, the start and destination positions of active vehicles are checked again. Only vehicles with valid planning states are included in the CBS-based multi-vehicle planning process, and only generated trajectories that pass the boundary and conflict checks are executed.

In the SUMO microscopic traffic simulation, the time step is fixed at 0.1 s, which is widely used for urban traffic flow modeling [16]. The planned trajectory is executed as a sequence of positions. Therefore, the step-wise speed can be approximated by the displacement between two adjacent planned points:

$$
\bar{v}=\frac{\sqrt{(\Delta x)^{2}+(\Delta y)^{2}}}{\Delta t},
$$

where $\bar{v}$ denotes the average speed within one simulation step, $\Delta x$ and $\Delta y$ are the coordinate differences between adjacent planned positions, and $\Delta t=0.1 \mathrm{~s}$ is the simulation step size.

When a potential conflict is detected in the current multivehicle planning query, the CBS-based module introduces additional constraints for the affected single-agent diffusion planners. The constrained planner then updates its trajectory through guided denoising:

$$
\mathbf{X}_{i}^{m-1} \sim \mathcal{N}\left(\widehat{\boldsymbol{\mu}}_{i}^{m-1}, \beta_{m-1} \mathbf{I}\right),
$$

where the guided mean is

$$
\widehat{\boldsymbol{\mu}}_{i}^{m-1}=\boldsymbol{\mu}_{i}^{m-1}-\eta \beta_{m-1} \nabla \mathbf{X}_{i} \mathcal{L}_{i}\left(\boldsymbol{\mu}_{i}^{m-1}\right) .
$$

Here, $\boldsymbol{\mu}_{i}^{m-1}$ is the denoised trajectory mean predicted by the diffusion planner, and $\nabla_{\mathbf{X}_{i}} \mathcal{L}_{i}$ includes lane-following, smoothness, and collision-related costs. This guidance term steers the sampled trajectory toward lower conflict risk and smoother motion before the trajectory is executed in SUMO. Algorithm 1 summarizes the overall DSIP coordination process, including SUMO-based vehicle initialization, periodic CBS-based diffusion planning, and step-wise trajectory execution.

## C. Experiment Setup and Baselines

For each traffic demand level at each intersection configuration, we evaluated five control strategies: the proposed diffusion-based multi-agent planner, traditional fixed-time signal control, and three representative reinforcement-learningbased baselines (MP-Light, CoLight, and AttentionLight). This experimental design yielded 3 intersections × 5 density levels $\times 5$ methods $=75$ distinct test configurations. For each

```
Algorithm 1: DSIP coordination process for signal-
free intersections
    Input: SUMO road network and routes; pre-trained
        single-agent diffusion planner \(f_{\theta}\); planning
        period \(K_{\mathrm{p}}=4\); simulation step \(\Delta t=0.1 \mathrm{~s}\);
        maximum simulation step \(T\)
    Output: Executed vehicle trajectories and logged
        traffic-efficiency metrics
    Initialize TraCI and start the SUMO simulation;
    Extract lane shapes, lane boundaries, edge-lane
    mappings, and map bounds from SUMO;
    Initialize planner dictionary \(\mathcal{F}\) and trajectory
    dictionary \(\mathcal{X}\);
    for \(t=0\) to \(T-1\) do
        Advance SUMO by one simulation step;
        Obtain the active vehicle set \(\mathcal{V}_{t}\) from SUMO;
        Remove departed vehicles from \(\mathcal{F}\) and \(\mathcal{X}\);
        for each new vehicle \(i \in \mathcal{V}_{t}\) do
            Obtain its SUMO route \(\Gamma_{i}\);
            Extract start position \(\mathbf{s}_{i}\) and destination
                position \(\mathbf{g}_{i}\) from the first and last edges of \(\Gamma_{i}\);
            Clip \(\mathbf{s}_{i}\) and \(\mathbf{g}_{i}\) to the valid map range if
                necessary;
            Sample lane reference points \(\mathcal{P}_{i}^{\text {lane }}\) from the
                current lane shape;
            Initialize a single-agent diffusion planner
                \(F_{i} \leftarrow f_{\theta}\left(\mathbf{s}_{i}, \mathbf{g}_{i}, \mathcal{P}_{i}^{\text {lane }}\right) ;\)
            Store \(F_{i}\) in \(\mathcal{F}\);
        if \(t \bmod K_{\mathrm{p}}=0\) then
            Select vehicles with valid start and destination
                states: \(\mathcal{V}_{t}^{\text {valid }} \subseteq \mathcal{V}_{t}\);
            Generate multi-vehicle trajectories by
                CBS-based conflict resolution: \(\left\{\mathbf{X}_{i}\right\}_{i \in \mathcal{V}_{t}^{\text {valid }}} \leftarrow\)
                CBS-Diffusion-Plan \(\left(\left\{F_{i}\right\}_{i \in \mathcal{V}_{t}^{\text {valid }}}\right)\);
            Store the planned trajectories in \(\mathcal{X}\);
        for each vehicle \(i\) with a stored trajectory \(\mathbf{X}_{i} \in \mathcal{X}\)
            do
            Read the target position \(\mathbf{x}_{i, h}\) from the stored
                trajectory;
            Clip \(\mathbf{x}_{i, h}\) to the valid map range if necessary;
            Estimate the heading angle from \(\mathbf{x}_{i, h+1}-\mathbf{x}_{i, h}\);
            Move vehicle \(i\) to \(\mathbf{x}_{i, h}\) through the TraCI
            interface while keeping its SUMO route as
                reference;
        Log average time loss, average speed, and active
    vehicle count at the specified logging interval;
```

configuration, we conducted 30 independent simulation runs with different random seeds, each with a simulation horizon of 1000 seconds, to ensure statistical robustness.

The traditional traffic signal scheme follows the traffic regulations in [43] and adopts a four-phase signal scheme for right-hand traffic. The specific phase sequence within a single cycle is presented in Table II. The calculations in this study are mainly based on Webster's formula [5] and the

TABLE II
Traffic Light Green Time Allocation
| Direction | Left Turn | Straight | Right Turn |
| :--- | :--- | :--- | :--- |
| Green Time (s) | 20 | 40 | Always Green |


revised methods provided by the Highway Capacity Manual (HCM) [42]. The green light duration for each signal phase is determined by traffic volume and intersection scale. According to the traffic flow settings in Table I, the green time allocated for left-turn movements is half of that for through traffic.

For these learning-based baselines, we used their existing configurations and evaluated them under the same intersection geometries, traffic demand settings, simulation horizon, and random-seed protocol as DSIP. No additional task-specific tuning was introduced beyond the scenario interface required for SUMO-based evaluation. In contrast, many pioneering AIM methods lack publicly available code or require substantial engineering effort to interface with SUMO's TraCI protocol, making direct comparison challenging without introducing implementation-specific artifacts. Moreover, the core research question of this work is whether traffic signals remain necessary in CAV-intensive environments, which is directly addressed by benchmarking against the currently deployed standard and its most advanced learning-based variants. Comparisons with other laboratory-scale AIM prototypes, while valuable for algorithm-level benchmarking, are orthogonal to this paradigm-level evaluation and are prioritized in our future work.

MP-Light is a typical decentralized multi-agent reinforcement learning (MARL) framework. It decomposes traffic signal control into decentralized intersection-level or movementlevel decisions, thereby reducing computational costs under low to medium traffic density. CoLight adopts a grid-based, regionally collaborative and centralized MARL framework. It aggregates subregional states to optimize the global policy. AttentionLight enhances state representation by embedding a multi-head attention mechanism into centralized MARL, assigning adaptive weights to critical traffic features such as vehicle speed and lane priority to improve adaptability to complex traffic scenarios. It outperforms earlier methods in mixed traffic flows.

For intersections with traffic lights, the intersection policy is traffic-light; for intersections without traffic lights, the intersection policy is unregulated [46].

## V. Results and Discussion

This section presents a systematic evaluation of the proposed DSIP framework under diverse traffic densities and intersection configurations. The analysis prioritizes three key performance indicators: traffic efficiency, operational robustness, and safety compliance. Initially, the proposed signal-free paradigm is benchmarked against traditional signalized control and state-of-the-art reinforcement-learning-based baselines to establish a performance baseline. Subsequently, performance trends are examined across varying density regimes, with specific emphasis on high-saturation and extreme traffic conditions to stress-test the coordination logic.

## A. Performance Comparison among Different Methods

This section presents a systematic evaluation of the proposed DSIP framework against conventional signalized control paradigms. The analysis prioritizes three key performance indicators: traffic efficiency (quantified by average time loss), operational stability (measured via average speed), and safety compliance (assessed through collision and emergency braking events). Special emphasis is placed on high-saturation scenarios, where the limitations of phase-based control become most pronounced. The following subsections detail the performance disparities observed in 75 distinct experimental configurations, providing empirical evidence for the viability of diffusionbased multi-agent coordination as a sustainable alternative to traffic signals.

1) Average Time Loss: Taking the medium traffic density scenario (MedD in Table I) as a representative case, we evaluated the temporal evolution of average time loss with a sampling interval of 10 seconds. For each control method under identical intersection geometry and traffic demand, results were aggregated over 30 independent simulation runs with distinct random seeds to ensure statistical reliability. The comparative performance across different lane configurations is presented in Figs. 2-4. Average time loss values were square-root transformed to compress the vertical axis, preventing low-delay methods from clustering and enabling clearer visual comparison.

![](https://cdn.mathpix.com/cropped/856264bd-4476-4bf2-a87a-e07e90d90764-08.jpg?height=513&width=866&top_left_y=1454&top_left_x=1089)
Fig. 2. Average time loss under medium traffic density on a two-way fourlane road.

Under medium traffic density, the proposed DSIP framework maintains average vehicle delay below 15 seconds throughout the simulation horizon, outperforming both traditional fixed-time signal control and state-of-the-art reinforcement-learning baselines. As depicted in Figs. 2-4, while signalized methods exhibit a monotonic increase in time loss indicative of queue accumulation, DSIP converges to a stable steady-state within the initial 2000 simulation steps. Furthermore, DSIP exhibits significantly narrower confidence intervals across 30 independent runs, indicating lower variance and higher robustness to stochastic demand fluctuations. In contrast, signalized baselines show widening variance over

![](https://cdn.mathpix.com/cropped/856264bd-4476-4bf2-a87a-e07e90d90764-09.jpg?height=520&width=870&top_left_y=198&top_left_x=174)
Fig. 3. Average time loss under medium traffic density on a two-way six-lane road.

![](https://cdn.mathpix.com/cropped/856264bd-4476-4bf2-a87a-e07e90d90764-09.jpg?height=518&width=870&top_left_y=866&top_left_x=174)
Fig. 4. Average time loss under medium traffic density on a two-way eightlane road.

time, reflecting congestion-induced performance degradation. This stability underscores the advantage of signal-free trajectory coordination, which facilitates smooth vehicle passage through explicit vehicle-level conflict resolution rather than discrete phase segregation.
2) Average Speed: For each combination of intersection configuration, traffic density level, and control method, we conducted 30 independent simulation runs with distinct random seeds to ensure statistical reliability. The aggregated results, presented in Figs. 5-7, illustrate the distribution of average speeds across varying operational conditions. This multi-run evaluation protocol enables robust comparison of central tendency and variance, facilitating assessment of both efficiency gains and operational stability under the proposed signal-free paradigm versus conventional signalized baselines.

Figs. 5-7 illustrate the average traversal speed across varying traffic densities and lane configurations. The proposed DSIP framework consistently achieves the highest average speed, maintaining approximately $9-10 \mathrm{~m} / \mathrm{s}$ even under maximum density (MaxD). In contrast, all signal-based baselines exhibit significant performance degradation as density increases, with average speeds dropping below 3 m/s at MaxD. Notably, the performance gap between DSIP and baseline methods widens progressively from MinD to MaxD. Among baselines, MP-Light shows unstable performance at

![](https://cdn.mathpix.com/cropped/856264bd-4476-4bf2-a87a-e07e90d90764-09.jpg?height=408&width=857&top_left_y=202&top_left_x=1089)
Fig. 5. Average speed under various traffic densities on a two-way four-lane road.

![](https://cdn.mathpix.com/cropped/856264bd-4476-4bf2-a87a-e07e90d90764-09.jpg?height=410&width=859&top_left_y=771&top_left_x=1087)
Fig. 6. Average speed under various traffic densities on a two-way six-lane road.

high densities, occasionally underperforming traditional fixedtime control. This superiority of DSIP in maintaining highspeed flow is consistent across two-way four-, six-, and eightlane scenarios.
3) Collision Avoidance: Across all 450 DSIP simulation runs covering three intersection configurations and five traffic density levels, no collision warnings were observed under the idealized SUMO execution setting. Based on the experimental demand settings and simulation horizon, these runs correspond to over 2 million planned vehicle passages through the intersection. Only three instances of abrupt deceleration events, defined as longitudinal deceleration exceeding SUMO's emergency braking threshold, were observed throughout the entire evaluation. This near-zero incident rate demonstrates that trajectory-level coordination via diffusion-based planning can maintain safe multi-agent operation with reasonable safety margins under complex, high-saturation traffic scenarios, supporting the viability of the signal-free paradigm under the idealized simulation setting.

## B. Traffic Evolution Analysis

To further illustrate the dynamic differences among control strategies, Fig. 8 presents a representative visualization of traffic evolution under identical experimental settings. We select CoLight as a representative RL-based baseline due to the shared phase-based control paradigm among reinforcement learning approaches.

As shown in the figure, fixed-time signal control leads to rapid queue accumulation caused by periodic stopping, while

![](https://cdn.mathpix.com/cropped/856264bd-4476-4bf2-a87a-e07e90d90764-10.jpg?height=410&width=862&top_left_y=200&top_left_x=174)
Fig. 7. Average speed under various traffic densities on a two-way eight-lane road.

CoLight alleviates congestion in the early stage but gradually exhibits queue buildup under high traffic demand. In contrast, the proposed DSIP method achieves a more stable traffic state, where vehicle movements remain continuous and large-scale congestion is effectively mitigated.

These observations are consistent with the quantitative results presented earlier, and further demonstrate that multiagent coordination can effectively reduce congestion compared to phase-based control strategies.

## C. Discussion

Collectively, the results across Figs. 2-7 reveal a consistent performance hierarchy, where DSIP maintains superior efficiency and stability across all lane configurations and density regimes compared to signal-based paradigms. It is important to note that the performance gap between the proposed method and RL-based baselines does not solely stem from algorithmic superiority, but from a fundamental difference in control abstraction. RL-based traffic signal controllers, including MP-Light, CoLight, and AttentionLight, operate at the phase level and rely on aggregated traffic states, which inherently limits their ability to resolve fine-grained vehicle interactions under high saturation. Under extremely high traffic density, several learning-based signal control baselines exhibit even worse performance than fixed-time traffic lights. This phenomenon is mainly due to the limitation of phase-based decision making, where frequent signal switching and inter-agent coordination overhead introduce additional delay under saturated traffic conditions [25]. In contrast, traditional traffic lights maintain stable throughput by allocating long green phases, despite lacking adaptivity. The proposed method avoids this limitation by directly performing multi-agent trajectory-level motion planning, enabling continuous and fine-grained coordination among vehicles. As a result, it remains effective even under maximum traffic density where signal-based control paradigms tend to degrade. By comparison, the proposed signal-free framework directly optimizes continuous vehicle trajectories, enabling explicit conflict resolution at the vehicle level. Therefore, the comparison in this work should be interpreted as a paradigm-level evaluation between phase-based signal control and trajectory-level intersection management, which is consistent with the objective of assessing the necessity of traffic signals in future CAV-dominated environments.

The real-world inference performance of the proposed framework is verified on a computing platform equipped with an Intel Core i7-12650H CPU, NVIDIA GeForce RTX 4060 GPU, and 64 GB of RAM. For the 10,000-step simulation, path planning is triggered every 4 steps ( 0.4 s ), resulting in a total of 2500 planning queries. The framework achieves an average inference latency of 7.75 ms per planning query, which is substantially lower than the 400-ms planning refresh interval used in the simulation, satisfying the real-time update requirements of the simulated urban intersection scenarios. This computational efficiency enables deployment on edge computing units (e.g., roadside units or intersection controllers), facilitating a centralized-distributed hybrid architecture that is compatible with existing V2X communication standards. Such deployability is critical for bridging the gap between theoretical planning algorithms and practical intelligent transportation systems.

## VI. Conclusion

This paper presents DSIP, a diffusion-based framework for signal-free intersection management. Comprehensive evaluations in SUMO demonstrated that trajectory-level coordination can significantly outperform traditional signalized control and state-of-the-art reinforcement-learning-based signal controllers in terms of delay, average speed, and safety, particularly under high-saturation conditions. Notably, the framework achieves an average inference latency of 7.75 ms per planning query, which is substantially lower than the 400-ms planning refresh interval used in the simulation.

While this study focused on isolated four-leg intersections under idealized CAV conditions, this setup was deliberately chosen to establish a performance baseline for the signalfree paradigm, consistent with foundational studies [47]. By isolating the coordination logic from mixed-traffic complexities, we validated the theoretical upper bound of trajectorylevel management. Future work will extend this framework from three core dimensions: first, we will incorporate realistic communication delays and control-tracking deviations into the simulation framework; second, we will extend the current isolated intersection scenario to network-level coordinated control across multiple intersections, and adapt the framework to more complex traffic geometries such as roundabouts; third, we will relax the fixed line-following constraint at the intersection center to further explore the planning freedom of the diffusion model, and maximize the traffic efficiency potential of the signal-free paradigm. Additional research directions include direct comparisons with representative reservation-based and optimization-based AIM methods under a unified simulation interface.

Advancements in V2X communication and autonomous driving technologies continue to bridge the gap between simulation and deployment. This work provides empirical evidence supporting the viability of diffusion-based multiagent coordination as a sustainable alternative to conventional signal control for future intelligent transportation systems. Ultimately, this research contributes to the vision of nextgeneration intelligent transportation systems, where intersection efficiency is defined by collaborative intelligence rather

![](https://cdn.mathpix.com/cropped/856264bd-4476-4bf2-a87a-e07e90d90764-11.jpg?height=988&width=1736&top_left_y=198&top_left_x=191)
Fig. 8. Temporal evolution of traffic states under different control strategies at a four-leg intersection. The experimental scenario shown in the snapshots is a two-way six-lane intersection under medium density (MedD). From top to bottom: pre-timed signal control, CoLight-based adaptive signal control, and the proposed DSIP method. Snapshots are taken at different simulation time steps under identical traffic demand and random seed settings. Signal-based approaches exhibit evident queue accumulation due to phase constraints, while CoLight improves early-stage efficiency but still suffers from congestion buildup in later stages. In contrast, the proposed method maintains smoother traffic flow and avoids long queue formation through continuous multi-agent trajectory coordination.

than fixed infrastructure, paving the way for safer, greener, and more scalable urban mobility.

## References

[1] H. Rakha, K. Ahn, and A. Trani, "Development of VTMicro model for estimating hot stabilized light duty vehicle and truck emissions," Transportation Research Part D: Transport and Environment, vol. 9, no. 1, pp. 49-74, Jan. 2004.
[2] S. Zhang, Y. Wu, H. Liu, R. Huang, P. Un, Y. Zhou, L. Fu, and J. Hao, "Real-world fuel consumption and CO2 (carbon dioxide) emissions by driving conditions for light-duty passenger vehicles in China," Energy, vol. 69, pp. 247-257, May 2014.
[3] H. Wang, X. Zhang, and M. Ouyang, "Energy consumption of electric vehicles based on real-world driving patterns: A case study of Beijing," Applied Energy, vol. 157, pp. 710-719, Nov. 2015.
[4] F. Ye, P. Hao, X. Qi, G. Wu, K. Boriboonsomsin, and M. J. Barth, "Prediction-Based Eco-Approach and Departure at Signalized Intersections With Speed Forecasting on Preceding Vehicles," IEEE Transactions on Intelligent Transportation Systems, vol. 20, no. 4, pp. 1378-1389, Apr. 2019.
[5] F. V. Webster, "Traffic signal settings," Road Research Laboratory, London, U.K., Road Research Technical Paper 39, 1958, her Majesty's Stationery Office.
[6] K.-L. A. Yau, J. Qadir, H. L. Khoo, M. H. Ling, and P. Komisarczuk, "5-A Survey on Reinforcement Learning Models and Algorithms for Traffic Signal Control," ACM Comput. Surv., vol. 50, no. 3, pp. 34:1-34:38, Jun. 2017.
[7] H. Wei, G. Zheng, H. Yao, and Z. Li, "IntelliLight: A Reinforcement Learning Approach for Intelligent Traffic Light Control," in Proceedings of the 24th ACM SIGKDD International Conference on Knowledge Discovery \& Data Mining, ser. KDD '18. New York, NY, USA: Association for Computing Machinery, Jul. 2018, pp. 2496-2505.
[8] T. Tan, F. Bao, Y. Deng, A. Jin, Q. Dai, and J. Wang, "Cooperative Deep Reinforcement Learning for LargeScale Traffic Grid Signal Control," IEEE Transactions on Cybernetics, vol. 50, no. 6, pp. 2687-2700, Jun. 2020.
[9] J. Guanetti, Y. Kim, and F. Borrelli, "Control of connected and automated vehicles: State of the art and future challenges," Annual Reviews in Control, vol. 45, pp. 18-40, 2018.
[10] T. Yoshizawa, D. Singelée, J. T. Muehlberg, S. Delbruel, A. Taherkordi, D. Hughes, and B. Preneel, "A Survey of Security and Privacy Issues in V2X Communication Systems," ACM Comput. Surv., vol. 55, no. 9, pp. 185:1-

185:36, Jan. 2023.
[11] J. Gong, Y. Zhao, J. Cao, J. Guo, M. Abdel-Aty, and W. Huang, "10-A Virtual Spring Strategy for Cooperative Control of Connected and Automated Vehicles at SignalFree Intersections," IEEE Transactions on Intelligent Transportation Systems, vol. 25, no. 2, pp. 1430-1444, Feb. 2024.
[12] M. A. S. Kamal, J.-i. Imura, T. Hayakawa, A. Ohata, and K. Aihara, "A vehicle-intersection coordination scheme for smooth flows of traffic without using traffic lights," IEEE Transactions on Intelligent Transportation Systems, vol. 16, no. 3, pp. 1136-1147, 2015.
[13] A. A. Malikopoulos, C. G. Cassandras, and Y. J. Zhang, "A decentralized energy-optimal control framework for connected automated vehicles at signal-free intersections," Automatica, vol. 93, pp. 244-256, 2018.
[14] J. Lee and B. Park, "Development and evaluation of a cooperative vehicle intersection control algorithm under the connected vehicles environment," IEEE transactions on intelligent transportation systems, vol. 13, no. 1, pp. 81-90, 2012.
[15] B. Xu, S. E. Li, Y. Bian, S. Li, X. J. Ban, J. Wang, and K. Li, "Distributed conflict-free cooperation for multiple connected vehicles at unsignalized intersections," Transportation research part C: emerging technologies, vol. 93, pp. 322-334, 2018.
[16] M. Behrisch, L. Bieker, J. Erdmann, and D. Krajzewicz, "SUMO - Simulation of Urban MObility," SIMUL 2011 : The Third International Conference on Advances in System Simulation, 2011.
[17] P. Hunt, D. Robertson, R. Bretherton, and R. Winton, "Scoot-a traffic responsive method of coordinating signals," Transport and Road Research Laboratory (TRRL), Tech. Rep., 1981.
[18] A. Sims and K. Dobinson, "The Sydney coordinated adaptive traffic (SCAT) system philosophy and benefits," IEEE Transactions on Vehicular Technology, vol. 29, no. 2, pp. 130-137, May 1980.
[19] D. I. Robertson, "Transyt: a traffic network study tool," Road Research Laboratory /UK, Tech. Rep., 1969.
[20] S. Wong, "Group-based optimisation of signal timings using the TRANSYT traffic model," Transportation Research Part B: Methodological, vol. 30, no. 3, pp. 217-244, Jun. 1996.
[21] J.-J. Henry, J. L. Farges, and J. Tuffal, "The prodyn real time traffic algorithm," in Control in transportation systems. Elsevier, 1984, pp. 305-310.
[22] E. Van der Pol and F. A. Oliehoek, "Coordinated deep reinforcement learners for traffic light control," Proceedings of learning, inference and control of multi-agent systems (at NIPS 2016), vol. 8, pp. 21-38, 2016.
[23] T. Zhao, P. Wang, and S. Li, "Traffic signal control with deep reinforcement learning," in 2019 International Conference on Intelligent Computing, Automation and Systems (ICICAS). IEEE, 2019, pp. 763-767.
[24] C. Chen, H. Wei, N. Xu, G. Zheng, M. Yang, Y. Xiong, K. Xu, and Z. Li, "Toward a thousand lights: Decentralized deep reinforcement learning for large-scale traffic signal control," in Proceedings of the AAAI conference on artificial intelligence, vol. 34, no. 04, 2020, pp. 3414-3421.
[25] H. Wei, N. Xu, H. Zhang, G. Zheng, X. Zang, C. Chen, W. Zhang, Y. Zhu, K. Xu, and Z. Li, "Colight: Learning network-level cooperation for traffic signal control," in Proceedings of the 28th ACM International Conference on Information and Knowledge Management, ser. CIKM '19, 2019.
[26] L. Zhang, S. Xie, and J. Deng, "Leveraging queue length and attention mechanisms for enhanced traffic signal control optimization," in Joint European Conference on Machine Learning and Knowledge Discovery in Databases. Springer, 2023, pp. 141-156.
[27] P. E. Hart, N. J. Nilsson, and B. Raphael, "A Formal Basis for the Heuristic Determination of Minimum Cost Paths," IEEE Transactions on Systems Science and Cybernetics, vol. 4, no. 2, pp. 100-107, Jul. 1968.
[28] S. Koenig and M. Likhachev, "D* lite," in Eighteenth national conference on Artificial intelligence, 2002, pp. 476-483.
[29] L. Kavraki, P. Svestka, J.-C. Latombe, and M. Overmars, "Probabilistic roadmaps for path planning in highdimensional configuration spaces," IEEE Transactions on Robotics and Automation, vol. 12, no. 4, pp. 566-580, Aug. 1996.
[30] S. LaValle, "Rapidly-exploring random trees: A new tool for path planning," Research Report 9811, 1998.
[31] S. Karaman and E. Frazzoli, "Sampling-based algorithms for optimal motion planning," The international journal of robotics research, vol. 30, no. 7, pp. 846-894, 2011.
[32] R. Stern, N. Sturtevant, A. Felner, S. Koenig, H. Ma, T. Walker, J. Li, D. Atzmon, L. Cohen, T. Kumar et al., "Multi-agent pathfinding: Definitions, variants, and benchmarks," in Proceedings of the International Symposium on Combinatorial Search, vol. 10, no. 1, 2019, pp. 151-158.
[33] G. Sharon, R. Stern, A. Felner, and N. R. Sturtevant, "Conflict-based search for optimal multi-agent pathfinding," Artificial Intelligence, vol. 219, pp. 40-66, Feb. 2015.
[34] D. A. Pomerleau, "ALVINN: An Autonomous Land Vehicle in a Neural Network," in Advances in Neural Information Processing Systems, vol. 1. Morgan-Kaufmann, 1988.
[35] P. Abbeel and A. Y. Ng, "Apprenticeship learning via inverse reinforcement learning," in Proceedings of the twenty-first international conference on Machine learning, 2004, p. 1.
[36] J. Ho and S. Ermon, "Generative Adversarial Imitation Learning," in Advances in Neural Information Processing Systems, vol. 29. Curran Associates, Inc., 2016.
[37] J. Carvalho, A. T. Le, M. Baierl, D. Koert, and J. Peters, "Motion Planning Diffusion: Learning and Planning of Robot Motions with Diffusion Models," in 2023 IEEE/RSJ International Conference on Intelligent Robots and Systems (IROS), Oct. 2023, pp. 1916-1923.
[38] C. M. Jiang, A. Cornman, C. Park, B. Sapp, Y. Zhou, and
D. Anguelov, "MotionDiffuser: Controllable Multi-Agent Motion Prediction Using Diffusion," in 2023 IEEE/CVF Conference on Computer Vision and Pattern Recognition (CVPR). Vancouver, BC, Canada: IEEE, Jun. 2023, pp. 9644-9653.
[39] C. Chi, Z. Xu, S. Feng, E. Cousineau, Y. Du, B. Burchfiel, R. Tedrake, and S. Song, "Diffusion policy: Visuomotor policy learning via action diffusion," The International Journal of Robotics Research, vol. 44, no. 10-11, pp. 1684-1704, 2025.
[40] G. Sartoretti, J. Kerr, Y. Shi, G. Wagner, T. S. Kumar, S. Koenig, and H. Choset, "Primal: Pathfinding via reinforcement and imitation multi-agent learning," IEEE Robotics and Automation Letters, vol. 4, no. 3, pp. 2378-2385, 2019.
[41] Y. Shaoul, I. Mishani, S. Vats, J. Li, and M. Likhachev, "Multi-robot motion planning with diffusion models," in The Thirteenth International Conference on Learning Representations, 2025.
[42] M. R. Morris, J. B. Barker, A. D. Biehler, P. H. Appel, and R. M. Brewster, "Highway capacity manual 2010," Transportation Research Board, Tech. Rep., 2010.
[43] State Council of the People's Republic of China, "Regulations for the implementation of the road traffic safety law of the people's republic of china," Beijing, China, 2004, article 45, effective since May 1, 2004.
[44] Code for Design of Urban Road Engineering, Ministry of Housing and Urban-Rural Development of the People's Republic of China Std. GB 51 286-2018, 2018.
[45] J. Erdmann, "SUMO's Lane-Changing Model," in Modeling Mobility with Open Data, M. Behrisch and M. Weber, Eds. Cham: Springer International Publishing, 2015, pp. 105-123.
[46] SUMO, "PlainXML - SUMO Documentation," https://sumo.dlr.de/docs/Networks/PlainXML.html.
[47] K. Dresner and P. Stone, "Multiagent traffic management: A reservation-based intersection control mechanism," in Proceedings of the Third International Joint Conference on Autonomous Agents and Multiagent Systems-Volume 2, 2004, pp. 530-537.
![](https://cdn.mathpix.com/cropped/856264bd-4476-4bf2-a87a-e07e90d90764-13.jpg?height=301&width=260&top_left_y=2146&top_left_x=163)

Qian Hu is a sophomore at the Global Institute of Future Technology (GIFT), Shanghai Jiao Tong University, Shanghai, China, where he is currently pursuing the B.S. degree in sustainable energy technology. His main research interests include deep learning and autonomous driving.
![](https://cdn.mathpix.com/cropped/856264bd-4476-4bf2-a87a-e07e90d90764-13.jpg?height=320&width=249&top_left_y=202&top_left_x=1083)

Haoyang Peng received the B.S. degree in artificial intelligence from Shanghai Jiao Tong University, Shanghai, China, in 2025, and is currently pursuing the M.S. degree in electronic information engineering at the same university. His main research interests include deep learning and autonomous driving.
![](https://cdn.mathpix.com/cropped/856264bd-4476-4bf2-a87a-e07e90d90764-13.jpg?height=320&width=219&top_left_y=690&top_left_x=1100)

Songan Zhang received the B.S. and M.S. degrees in automotive engineering from Tsinghua University, Beijing, China, in 2013 and 2016, respectively. In 2021, she earned the Ph.D. degree in mechanical engineering from the University of Michigan, Ann Arbor, MI, USA. Upon graduation, she joined Ford Motor Company as a Research Scientist, where she made contributions to pioneering innovations in smart manufacturing and advanced driver assist systems. She is currently an Assistant Professor with the Global Institute of Future Technology, Shanghai Jiao Tong University, Shanghai, China. Her research interests include accelerated and safety evaluation of autonomous vehicles; verification methods for autonomous driving systems; model-based, trustworthy, and data-efficient reinforcement learning and meta-learning; and the application of foundation models for decision-making in autonomous vehicles and intelligent transportation systems.
![](https://cdn.mathpix.com/cropped/856264bd-4476-4bf2-a87a-e07e90d90764-13.jpg?height=320&width=215&top_left_y=1388&top_left_x=1100)

Ming Yang received the M.S. and Ph.D. degrees from Tsinghua University, Beijing, China, in 1999 and 2003, respectively. He is currently a Full Tenure Professor at Shanghai Jiao Tong University and the Deputy Director of the Innovation Center of Intelligent Connected Vehicles. He has been working in the field of intelligent vehicles for more than 20 years. He participated in several related research projects, such as the THMR-V project (the first intelligent vehicle in China), European CyberCars and CyberMove projects, CyberC3 project, CyberCars-2 project, ITER transfer cask project, and AGV systems, etc.
![](https://cdn.mathpix.com/cropped/856264bd-4476-4bf2-a87a-e07e90d90764-13.jpg?height=320&width=241&top_left_y=1931&top_left_x=1087)

Hongtei Eric Tseng (Member, IEEE) received the B.S. degree from National Taiwan University in 1986, and the M.S. and Ph.D. degrees in mechanical engineering from the University of California, Berkeley in 1991 and 1994, respectively. In May 2024, he joined as a Distinguished University Professor with the Department of Electrical Engineering, The University of Texas at Arlington. In 1994, he joined Ford Motor Company. At Ford from 1994 to 2022, he had a productive career and retired as a Senior Technical Leader of Controls and Automated Systems in research and advanced engineering. Many of his contributed technologies led to production vehicles implementation. He has over 100 U.S. patents and over 160 publications. He is a member of the National Academy of Engineering as of 2021. His technical achievements have been honored with the Fords Annual Technology Award, and the Henry Ford Technology Award, on seven occasions. Additionally, he was a recipient of the Control Engineering Practice Award from American Automatic Control Council in 2013, and a recipient of the Soichiro Honda Medal from the American Society of Mechanical Engineering in 2024.


[^0]:    Qian Hu and Songan Zhang are with the Global Institute of Future Technology, Shanghai Jiao Tong University, Shanghai 200240, China.
    Haoyang Peng and Ming Yang are with the School of Automation and Intelligent Sensing, Shanghai Jiao Tong University, Shanghai 200240, China.
    Hongtei Eric Tseng is with the Department of Electrical Engineering, The University of Texas at Arlington, Arlington, TX 76019 USA.
    Corresponding author: Songan Zhang (e-mail: songanz@sjtu.edu.cn).

