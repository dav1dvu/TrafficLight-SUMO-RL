# Handling Pedestrian Uncertainty in Coordinating Autonomous Vehicles at Signal-Free Intersections* 

Filippos N. Tzortzoglou ${ }^{\mathrm{a}}$, Andreas A. Malikopoulos ${ }^{\mathrm{a}}$<br>${ }^{\mathrm{a}}$ Department of Civil and Enviromental Engineering, Cornell University, Ithaca, NY 14853, USA


#### Abstract

In this paper, we provide a theoretical framework for the coordination of connected and automated vehicles (CAVs) at signalfree intersections, accounting for the unexpected presence of pedestrians. First, we introduce a general vehicle-to-infrastructure communication protocol and a low-level controller that determines the optimal unconstrained trajectories for CAVs, in terms of fuel efficiency and travel time, to cross the intersection without considering pedestrians. If such an unconstrained trajectory is unattainable, we introduce sufficient certificates for each CAV to cross the intersection while respecting the associated constraints. Next, we consider the case where an unexpected pedestrian enters the road. When the CAV's sensors detect a pedestrian, an emergency mode is activated, which imposes certificates related to an unsafe set in the pedestrian's proximity area. Simultaneously, a re-planning mechanism is implemented for all CAVs to accommodate the trajectories of vehicles operating in emergency mode. Finally, we validate the efficacy of our approach through simulations conducted in MATLAB and RoadRunner softwares, which facilitate the integration of sensor tools and the realization of real-time implementation.


Key words: Connected and automated vehicles, pedestrian avoidance, autonomous intersections.

## 1 Introduction

Emerging mobility systems, such as connected and automated vehicles (CAVs), on-demand mobility services, etc., offer substantial benefits for a sustainable transportation network; see Kamargianni et al. (2016). They can improve the quality of life and ensure high safety and efficiency levels; see Zhao and Malikopoulos (2020). From the perspective of CAVs, the industry has made significant improvements in the last decade. Technologies like lane-keeping systems, emergency braking, and adaptive cruise control have already been employed to enhance safety; see Eichelberger and McCartt (2016). Similarly, several studies have provided approaches that leverage such technologies to tackle congestion; see He et al. (2019). While the results are promising, related research on the coordination of CAVs in traffic scenarios, as intersections and merging on-ramps, often neglects the uncertainty introduced by pedestrians; see Wu and Qu (2022). Especially, to the best of our knowledge there is not any approach in the literature that considers pedestrian's unexpected crossing at signal-free intersections. Next, we review the relevant literature in this area.

[^0]
### 1.1 Signal-free intersections and CAVs

A research effort presented by Tachet et al. (2016) showed that autonomous signal-free intersections, namely operating exclusively with CAVs, have the capability of doubling capacity and maximizing throughput in comparison to signalized ones. After the discussion of Tachet et al. (2016), several research efforts have addressed the problem of coordinating CAVs at signal-free intersection using different methodologies. Some approaches by Malikopoulos et al. $(2018,2021)$ and Zhang and Cassandras (2019) proposed coordinating CAVs at signal-free intersections using optimal control. These studies tried to identify optimal trajectories for the CAVs with respect to fuel consumption while minimizing the exit time of each CAV from the intersection with a view to maximizing throughput. However, when using these approaches in congested environments, identifying unconstrained trajectories that do not activate any state or control constraints can be a challenging task for real-time implementation. This applies because the computationally expensive process of piecing together constrained and unconstrained arcs is required; see Malikopoulos et al. (2018) Section 3.1. One method to address this problem is by utilizing control barrier functions (CBFs); see Xu et al. (2022); Xiao et al. (2021) that allow CAVs to avoid collision with other CAVs by sacrificing optimality in the final trajectory. Other research efforts have also utilized reinforcement learning (Zhou et al., 2019; Farazi et al., 2020) for the real-time trajectory identification of the CAVs. Along these lines re-
cently a study proposed the utilization of numerical mathematics Tzortzoglou et al. (2024) to address the same problem.

Finally, some studies have also considered mixed traffic environments where CAVs co-exist with human-driven vehicles; see (Gong and Du, 2018; Keskin et al., 2020; Le et al., 2024), and a combination of routing optimization with coordination of CAVs at traffic scenarios; see (Bang et al., 2022).

### 1.2 Pedestrian avoidance

Recent studies have also explored the impact of pedestrians on traffic networks. One early effort exploring pedestrians' behavior was proposed by Hamed (2001), who attempted to analyze the interaction between pedestrians and drivers at pedestrian crossings. Recently, Niels et al. $(2020,2024)$ proposed a framework where signal phases are defined for pedestrians and subsequently incorporated into a higher-level optimization problem. It is noteworthy that these studies assume pedestrians behave naturally at intersections. Conversely, some studies consider vehicle-pedestrian interaction when the presence of the pedestrian is not anticipated. That is, the pedestrian deviates from normal behavior, interfering with traffic and violating traffic rules. For example, Coelingh et al. (2010) introduced a system called collision warning with full auto brake and pedestrian detection, which assists drivers in avoiding both rear-end and pedestrian accidents by providing warnings and, if necessary, automatically applying full braking power. In this system, pedestrian detection takes place through vehicle sensors. Similarly, Schratter et al. (2019) presented a study where pedestrians are unanticipated and can only be detected through sensors, as well. The vehicle then generates a reachability set that needs to be avoided for each pedestrian and calculates collision-free trajectories. Some other research efforts predict pedestrian intentions using 2D or 3D convolutional neural networks; see Razali et al. (2021); Singh and Suddamalla (2021).

### 1.3 Research gap and contributions of this paper

While there is a considerable amount of work studying the operation of CAVs at signal-free intersections and pedestrian avoidance separately, to the best of our knowledge, no study has simultaneously addressed the presence of unexpected pedestrians and their impact at signal-free intersections. However, note that according to National Center for Statistics and Analysis (2024), 16\% of pedestrian fatalities in 2022 occurred at intersection regions (p. 1, bullet 9). Thus, given the continuous integration of CAVs into the market, we believe that the problem of pedestrian safety under uncertainty at signal-free intersections operated by CAVs will attract considerable attention in the coming years. This is not a trivial problem, as the nature of CAVs implies that an unexpected event may require simultaneous trajectory adjustments from all CAVs at the intersection, along with the implementation of an efficient control policy to avoid the pedestrian without colliding with other CAVs. In this paper, we aim to address this problem. The paper is divided into two parts. The first part (Sections 2-3) focuses on defining optimal trajectories for the CAVs to safely cross the intersection while minimizing fuel consumption and travel time. The second part (Sections 4) introduces a robust control policy for pedestrian avoidance, followed by a re-planning mechanism for all CAVs in the intersection. More specifically, in Section 2 we initially propose the vehicle's dynamics and constraints along with a general vehicleto-infrastructure communication protocol for any traffic scenario. Next, in Section 3 we review the theoretical framework presented by Malikopoulos et al. (2021) to define optimal unconstrained trajectories for CAVs to cross a signalfree intersection. However, when an unconstrained trajectory is unattainable, we need to select an efficient method that can determine an alternative trajectory in real time. For that scenario, we select to build upon the work proposed by Xiao et al. (2021) and Sabouni et al. (2024), who utilized CBFs to create trajectories that jointly minimize travel time and acceleration while respecting the corresponding constraints with the disadvantage of sacrificing optimality. However, Sabouni et al. (2024) assumes a zero standstill distance between vehicles to appropriately define the CBF conditions for vehicles in conflicting paths (see (13) therein and the parameters selection in Section 4). In this paper, we also provide sufficient theoretical arguments for deriving certificates that relax this assumption.

Then, in Section 4, we continue our exposition by considering the case of an unexpected pedestrian's presence. When a pedestrian is detected along the trajectory of a CAV, the CAV enters an emergency mode focusing on avoiding the pedestrian. We define the unsafe area associated with the pedestrian, as a function of 1) the vehicle's speed, 2) the distance between the vehicle and the pedestrian, 3) the pedestrian's speed, and 4) the pedestrian's orientation. Based on this unsafe area, we derive certificates that guarantee our vehicle does not enter the pedestrian's unsafe set. These certificates result in CBF conditions (or barrier conditions) that constitute the constraints of a quadratic programming (QP) problem that minimizes the deviation of the actual control input from a reference control input. Note that during the critical event of pedestrian avoidance, some vehicles may deviate from their initial reference trajectories. Therefore, we implement a re-planning mechanism to optimally derive the reference trajectories of all vehicles, in real-time. Finally, we verify our approach through numerical simulations via MATLAB and RoadRunner.

The contributions of this paper are as follows:

- Expanding the approach proposed by Sabouni et al. (2024) to allow CAVs to maintain a nonzero standstill distance when arriving at the intersection from intersecting paths.
- Introducing a controller that accounts for pedestrian uncertainty at signal-free intersections operated by CAVs.
- Defining an efficient metric for the safe set of each vehicle based on the pedestrian's state, considering the bicycle kinematic model to account for the vehicle's heading angle.
- Incorporating in our contoller an algorithm that enables a resequencing-replanning mechanism for the safe operation of CAVs when some deviate from their reference trajectories during the critical event of pedestrian presence.

### 1.4 Organization of this paper

The remainder of this paper is organized as follows. Section 2 presents the modeling framework of the CAVs.

In Section 3, we introduce our controller in the absence of pedestrians, as previously discussed. Section 4 extends the controller to account for pedestrian detection and defines the resequencing-replanning mechanism. Section 5 provides simulation results using Matlab, and in Section 6 we draw some concluding remarks while providing directions for future work. Additional videos and discussion to facilitate understanding of our approach are available at: https://sites.google.com/cornell.edu/pedestrianavoidance.

## 2 Modeling framework

Our analysis applies to any traffic scenario, i.e., merging onramp, roundabout, intersection etc. We intentionally select an intersection as a reference since it constitutes the most complex case. The intersection includes a control zone (see the left frame in Fig. 1a) where CAVs can exchange information with a coordinator. The coordinator acts only as a database and is not involved in any control of the CAVs. The coordinator may consist of loop detectors or similar sensory devices (road units) capable of monitoring the state of CAVs within the control zone. We thoroughly discuss the communication protocol between CAVs and the coordinator in Section 2.2.

Let $\mathcal{N}(t)=\{1,2, \ldots, N\}, N \in \mathbb{N}$, be the set of CAVs in the control zone at time $t$. Let $\mathcal{G}=\{1,2, \ldots, z, \ldots,|\mathcal{G}|\}, z \in \mathbb{N}$, be the set of the finite paths in the control zone crossing the intersection (see, for example, the right frame in Fig. 1a). In our approach, we consider that CAVs follow their desired path before entering the control zone, preventing lane-change maneuvers. Although this consideration is reasonable given the nature of CAVs, it can be easily relaxed; see Malikopoulos et al. (2021). Lateral collisions may occur at the locations where different paths intersect, which we refer to as conflict points. These points are denoted by the set $\mathcal{O}_{z} \subseteq \mathbb{N}$ for each path $z \in \mathcal{G}$. Namely, $\mathcal{O}_{z}$ contains the set of conflict points on path $z$. For instance, in the upper right frame in Fig. 1a, path $z_{1}$ will pass along 4 conflict points where the last conflict point is $n_{1}$. Note that conflict point $n_{1}$ is the first conflict point for the path $z_{2}$, i.e., $n_{1}$ will be the first element of the set $\mathcal{O}_{z_{2}}$. It is important to note that these points remain fixed for any state within the control zone. Finally, let $L_{z}^{n}$ be the distance of conflict point $n$ from the entry of the control zone for path $z$.

Before we present our dynamics, we define two assumptions that we consider throughout our exposition.

- Assumption 1: Tracking controllers are available at the low-level control layer of CAVs to ensure reference speed tracking and steering for lane keeping.
- Assumption 2: Communication noise and delay between CAVs and traffic lights is negligible.

We impose Assumption 1 to focus explicitly on higher-level decision-making, though deviations could easily be incorporated if needed; see Chalaki and Malikopoulos (2022a). Assumption 2 can be similarly relaxed by introducing communication noise, as demonstrated in previous work Chalaki and Malikopoulos (2022c).

### 2.1 Vehicle Dynamics

We model the dynamics of each CAV as a double-integrator

$$
\begin{aligned}
& \dot{p}_{i}(t)=v_{i}(t), \\
& \dot{v}_{i}(t)=u_{i}(t),
\end{aligned}
$$

where $p_{i} \in \mathcal{P}, v_{i} \in \mathcal{V}$, and $u_{i} \in \mathcal{U}$ denote the position of the rear bumper from the entry of the control zone, speed, and control input (acceleration/deceleration) of the CAV $i$, respectively. Note that we omit the independent variable $t$ from our notation when it does not lead to ambiguity. Next, let $t_{i}^{0}$ be the time a CAV $i$ enters the control zone and $t_{i}^{f}$ the time it exits the control zone. Also, let $t_{i}^{n}$ be the time CAV $i$ reaches conflict point $n \in \mathcal{O}_{z}$ and $p_{i}^{n}$ be the position of CAV $i \in \mathcal{N}$ at conflict point $n$. Let $p_{i}^{0}$ and $p_{i}^{f}$ be the position of the vehicle at the entry and the end of the control zone, respectively. Without loss of generality we consider $p_{i}^{0}=0$.

In the following subsection, we introduce all the constraints that can influence the safe operation of the CAVs.

### 2.1.1 Safety constraints

To prevent any possible rear-end collision between two consecutive vehicles $i \in \mathcal{N}$ and $k \in \mathcal{N} \backslash\{i\}$ where $k$ is the preceding one, we consider the following constraint:

$$
p_{k}(t)-p_{i}(t) \geq \delta_{i}(t)=\phi v_{i}(t)+\gamma,
$$

where $\delta_{i}(t)$ is the safe-dependent distance, while $\phi$ and $\gamma$ are the reaction time and standstill distance, respectively. To visualize the constraint see Fig 1b.

We also impose lateral constraints on CAVs traveling on intersecting paths. For instance, in Fig. 1a, paths $z_{1}$ and $z_{2}$ intersect at conflict point $n_{1}$, requiring the corresponding CAVs to avoid a collision at this point. To rigorously define this constraint, we consider a CAV $k \in \mathcal{N}$ on path $z_{i} \in \mathcal{G}$ that might cause a collision with CAV $i \in \mathcal{N}$ on path $z_{j} \in$ $\mathcal{G}$ at conflict point $n$. Then, at time $t^{n}=\min \left(t_{k}^{n}, t_{i}^{n}\right)$, ( $t^{n}$ represents the time at which CAV $i$ or CAV $k$ is planned to first cross conflict point $n$ ) we obtain the lateral constraint:

$$
\left|p_{k}\left(t^{n}\right)-p_{i}\left(t^{n}\right)\right|-\zeta_{z_{\iota}, z_{j}}^{n} \geq \phi v_{i}\left(t^{n}\right)+\gamma,
$$

which guarantees that once a CAV reaches a conflict point $n$, a potentially conflicting CAV will have a distance from the conflict point greater than or equal to $\phi v_{i}\left(t^{n}\right)+\gamma$. Note that the distance of a conflict point from the entries of two conflicting paths in the control zone might not be the same. Since the function $p_{i}(t)$ tracks the distance from the control zone entry, this difference must be considered. Thus, we introduce the variable $\zeta_{z_{\iota}, z_{j}}^{n}, z_{\iota}, z_{j} \in \mathcal{G}$ that denotes the relative distance difference of a conflict point $n$ from the entries of two conflicting paths $z_{\iota}$ and $z_{j}$, in the control zone. For example in Fig. 1a, for the conflicting paths $z_{1}$ and $z_{2}$ with conflict point $n_{1}$, the value of $\zeta_{z_{1}, z_{2}}^{n_{1}}$ is equal to $\left|L_{z_{1}}^{n_{1}}-L_{z_{2}}^{n_{1}}\right|$, where $L_{z_{1}}^{n_{1}} \neq L_{z_{2}}^{n_{1}}$. For an additional visualization see Fig 1c where a CAV $k$ crosses a conflict point before CAV $i$. Also, note that for each combination of intersecting paths we have only one conflict point in common and we can just use $\zeta_{z_{\iota}, z_{i}}$. Given that $\zeta_{z_{\iota}, z_{j}}$ is a constant we can also incorporate $\zeta_{z_{\iota}, z_{j}}$ into $\gamma$ and obtain:

$$
\left|p_{k}\left(t^{n}\right)-p_{i}\left(t^{n}\right)\right| \geq \phi v_{i}\left(t^{n}\right)+\tilde{\gamma}, \quad t^{n}=\min \left(t_{k}^{n}, t_{i}^{n}\right),
$$

![](https://cdn.mathpix.com/cropped/1ae78957-d40f-4a66-ba3c-3736eb1c0db2-04.jpg?height=638&width=1693&top_left_y=180&top_left_x=138)
Fig. 1. Set up of intersection and illustration of rear-end and lateral constraints.

where $\tilde{\gamma}=\gamma+\zeta_{z_{\iota}, z_{j}}$. Observe that although $\tilde{\gamma}$ is a function of $z_{i}$ and $z_{j}$, we omit writing it as $\tilde{\gamma}\left(z_{\iota}, z_{j}\right)$ (with a slight abuse of notation) for brevity, as this does not lead to any ambiguity. Finally, note that the absolute value is used in (4) because the crossing sequence of CAVs $i$ and $k$ is not predetermined. This applies thanks to the absence of a strict sequence rule.

We also consider the speed limits and the physical acceleration and braking limits of the vehicles. Consequently, for each CAV $i \in \mathcal{N}$ we impose

$$
v_{\min } \leq v_{i}(t) \leq v_{\max }, \quad u_{i, \min } \leq u_{i}(t) \leq u_{i, \max } .
$$

Next, we define the communication protocol inside the control zone and review the control framework presented by Malikopoulos et al. (2021).

### 2.2 Communication protocol within the control zone

Once CAV $i$ enters the control zone, information can be exchanged with the coordinator and other CAVs. Initially, the CAV shares the path $z \in \mathcal{G}$ on which it operates with the coordinator, and at the same time, it receives the tuple $\mathcal{I}_{i}(t)=\left\{\mathcal{C}_{z}, S\right\}$. Here, $\mathcal{C}_{z}$ includes the time intervals when path $z$ makes any of the rear-end or lateral constraints active, and $S$ constitutes the speed limit of the intersection at time $t$. After the CAV has defined its trajectory based on $\mathcal{I}_{i}(t)$, it shares the trajectory with the coordinator. In case where two CAVs enter the control zone simultaneously, we consider that the order of trajectory planning happens with equal probability. Finally, note that the communication with the coordinator can be executed more than once while a CAV is in the control zone. Especially, in the case of resequencing-replanning; see Chalaki and Malikopoulos (2022b), the vehicles need to redefine their reference trajectories while they are inside the control zone, thus requiring access to the coordinator more than once. A resequencingreplanning mechanism is discussed in detail in Section 4.4.

## 3 Low-level controller design for CAVs

In this section, we review the low-level controller introduced by Malikopoulos et al. (2021), which is used in our framework to derive optimal unconstrained trajectories for the CAVs crossing the intersection such that none of the state, control, and safety constraints are active.

### 3.1 Definition of low-level controller

The goal of each CAV is to minimize its travel time while minimizing its control input (acceleration). These objectives aim to maximize throughput at the intersection while indirectly minimizing fuel consumption. To achieve this, we formulate two optimal control problems: (1) for each CAV $i$, an upper-level optimal control problem identifies the exit time from the control zone (time-optimal control problem), which is then passed as an input to (2) a low-level optimal control problem that yields the control input trajectory that minimizes fuel consumption (energy-optimal control problem). The low-level optimization problem is formulated as follows:

## Low-level (energy-optimal) control problem:

$$
\begin{aligned}
& \min _{u_{i} \in \mathcal{U}} \frac{1}{2} \int_{t_{i}^{0}}^{t_{i}^{f}} u_{i}^{2}(t) \mathrm{d} t, \\
& \text { subject to: }(1),(2),(4),(5), \\
& \text { given: } \quad p_{i}\left(t_{i}^{0}\right)=p_{i}^{0}, v_{i}\left(t_{i}^{0}\right)=v_{i}^{0}, p_{i}\left(t_{i}^{f}\right)=p_{i}^{f},
\end{aligned}
$$

where $t_{i}^{f}$ is computed by the upper-level optimization problem, discussed next. This problem can be solved analytically by utilizing the Pontryagin's minimum principle as presented by Malikopoulos et al. (2021). The optimal unconstrained trajectories are

$$
\begin{aligned}
& u_{i}(t)=6 \phi_{i, 3} t+2 \phi_{i, 2} \\
& v_{i}(t)=3 \phi_{i, 3} t^{2}+2 \phi_{i, 2} t+\phi_{i, 1} \\
& p_{i}(t)=\phi_{i, 3} t^{3}+\phi_{i, 2} t^{2}+\phi_{i, 1} t+\phi_{i, 0}
\end{aligned}
$$

where $\phi_{i, 3}, \phi_{i, 2}, \phi_{i, 1}, \phi_{i, 0}$ are constants of integration and can be found using the initial and terminal conditions along the optimal terminal condition $u_{i}\left(t_{i}^{f}\right)=0$.

Upper-level (time-optimal) control problem: At time $t_{i}^{0}$, when CAV enters the control zone, let $\mathcal{F}_{i}\left(t_{i}^{0}\right)=\left[\underline{t}_{i}^{f}, \bar{t}_{i}^{f}\right]$
be the feasible range of travel time under the speed and input constraints of CAV $i$ computed at $t_{i}^{0}$. The values $\underline{t}_{i}^{f}$ and $\bar{t}_{i}^{f}$ correspond to the time that the CAV exits the control zone with the maximum and minimum acceleration subject to (7), respectively. The complete analysis of calculating $\mathcal{F}_{i}\left(t_{i}^{0}\right)=\left[\underline{t}_{i}^{f}, \bar{t}_{i}^{f}\right]$ was defined by Chalaki et al. (2022) (p. 27). Then, CAV $i$ must solve the following time-optimal control problem to find the minimum exit time $t_{i}^{f} \in \mathcal{F}_{i}\left(t_{i}^{0}\right)$ that satisfies all the constraints,

$$
\min _{t_{i}^{f} \in \mathcal{F}_{i}\left(t_{i}^{0}\right)} t_{i}^{f}
$$

subject to: (1), (2), (4), (5), (7)
given: $\quad p_{i}\left(t_{i}^{0}\right)=p_{i}^{0}, v_{i}\left(t_{i}^{0}\right)=v_{i}^{0}, p_{i}\left(t_{i}^{f}\right)=p_{i}^{f}, u_{i}^{*}\left(t_{i}^{f}\right)=0$.
The boundary conditions in (8) are set at the entry and exit of the control zone, and $u_{i}^{*}\left(t_{i}^{f}\right)=0$ denotes the optimal acceleration at $t_{i}^{f}$.

The two optimal control problems aim to find an unconstrained trajectory using the following procedure. Initially, the time $t_{i}^{f}=\underline{t}_{i}^{f}$ is set, and then (6) is solved. If none of the constraints (2), (4), (5) is violated, the solution is given by (7). Otherwise, we set $t_{i}^{f}=t_{i}^{f}+\Delta t$, where $\Delta t$ is a timestep, and we check again if a constraint is violated. We continue this process until no constraint is violated. For a visual demonstration of how this process works, the reader can refer to the paper's website.

Remark 1. The process described above allows us to determine an optimal unconstrained trajectory for each CAV $i$. However, in congested environments, there may be cases where an unconstrained trajectory is not feasible within $\mathcal{F}_{i}\left(t_{i}^{0}\right)=\left[\underline{t}_{i}^{f}, \bar{t}_{i}^{f}\right]$ and the need of piecing together arcs is inevitable if we want to guarantee an optimal solution. An approach to circumvent the computational complexities associated with this process was given by Xiao et al. (2021) and Sabouni et al. (2024), who attempted to define trajectories that satisfy all the constraints using CBFs, with the disadvantage of sacrificing optimality. In this paper we build upon their work, and we also extend their approach, which assumed a standstill distance of zero between consecutive vehicles to efficiently define lateral constraints. In the next subsection, we will relax this constraint.

### 3.2 Certificates for constraint satisfaction.

In this subsection, we associate the constraints presented in our problem formulation with barrier conditions (or equivalently CBF conditions) that are linear in the control input. The key idea is that these barrier conditions ensure the forward invariance property of the constraint set. That is, if a constraint set $C$ defines the feasible region for the system states, the corresponding barrier conditions enforce that, for any initial condition within $C$, the system remains within $C$ for all future time steps. Let us recall the definition of the forward invariance property.

Definition 1. (Khalil (1992)). A set $C \subset \mathbb{R}^{n}$ is forward invariant for a system if the solutions of the trajectories starting at any $\mathbf{x}(0) \in C$ satisfy $\mathbf{x}(t) \in C, \forall t \geq 0$.

Thus, our goal is to define barrier conditions that satisfy the invariance property and then solve an optimization problem that minimizes the deviation of the control input from a reference (optimal) control input, subject to these barrier conditions. Note that since these barrier conditions are linear in the control input, we obtain a QP problem that can be executed in real time. We now define these barrier conditions.

To maintain consistency with the literature in this area, we generalize our system dynamics in the vector form:

$$
\mathbf{x}_{i}(t)=f\left(\mathbf{x}_{i}(t)\right)+g\left(\mathbf{x}_{i}(t)\right) \mathbf{u}_{i}
$$

where, $\mathbf{x}_{i}(t)=\left[p_{i}(t), v_{i}(t)\right]^{T}, f\left(\mathbf{x}_{i}(t)\right)=\left[v_{i}(t), 0\right]^{T}$ and $g\left(\mathbf{x}_{i}(t)\right)=[0,1]^{T}$. Note that $f$ denotes the drift vector field, and $g$ denotes the control vector field. Next, we need to transform each of our constraints (2), (4) and (5) into the CBF form $b_{q}(\mathbf{x}(t)) \geq 0$ where $q \in\{1, \ldots, c\}$, and $c \in \mathbb{N}$ stands for the number of constraints. As it was shown by Ames et al. (2016, 2019), after transforming each of our constraints in the form $b_{q}(\mathbf{x}(t)) \geq 0$, we can define a new equivalent constraint that we call barrier condition which is linear in the control input and satisfies the forward invariance property. This barrier condition is defined as follows:

$$
\mathcal{L}_{f} b_{q}(\mathbf{x}(t))+\mathcal{L}_{g} b_{q}(\mathbf{x}(t)) u(t)+\alpha\left(b_{q}(\mathbf{x}(t))\right) \geq 0,
$$

where the symbol $\mathcal{L}$ stands for the Lie derivatives. The inequality (10) constitutes the certificate associated with the constraint $b_{q}(\mathbf{x}(t)) \geq 0$. The Lie derivative of a function $b(\mathbf{x})$ with respect to the vector field $f$ is given by $\mathcal{L}_{f} b(\mathbf{x})=\langle\nabla b(\mathbf{x}), f(\mathbf{x})\rangle$ where $\nabla b(\mathbf{x})$ is the gradient of the function $b(\mathbf{x})$, i.e., the vector of partial derivatives of $b(\mathbf{x})$ with respect to the state variables. Finally, $\alpha$ stands for the class $\mathcal{K}$ function which is chosen here as the identity function. Let us recall the definition of a class $\mathcal{K}$ function.

Definition 2. (Khalil (1992)). A continuous function $\alpha$ : $[0, \eta) \rightarrow[0, \infty), \eta>0$ is said to belong to class $\mathcal{K}$ if it is strictly increasing and $\alpha(0)=0$.

Next, we transform each of our constraints in the form $b_{q}(\mathbf{x}(t)) \geq 0$ and define the associated barrier conditions based on (10). We begin with the rear-end constraint. Recall that the rear-end safety constraint is $p_{k}(t)-p_{i}(t) \geq \phi v_{i}(t)+\gamma$ that can be written as $b_{1}\left(\mathbf{x}_{i}(t)\right)=p_{k}(t)-p_{i}(t)-\gamma-\phi v_{i}(t) \geq$ 0 . Then, according to (10) we obtain

$$
\underbrace{v_{k}(t)-v_{i}(t)}_{\mathcal{L}_{f} b_{1}}+\underbrace{-\phi}_{\mathcal{L}_{g} b_{1}} u_{i}(t)+\underbrace{p_{k}(t)-p_{i}(t)-\gamma-\phi v_{i}(t)}_{\alpha\left(b_{1}\right)=b_{1}} \geq 0 .
$$

Here $\alpha\left(b_{1}\right)=b_{1}$ confirms that the class $\mathcal{K}$ function is the identity function, as previously discussed. Similarly, we obtain sufficient barrier conditions for the speed limits of the vehicles. Note that the limits related to the speed of the vehicles can be written as $b_{2}\left(\mathbf{x}_{i}(t)\right)=v_{\text {max }}-v_{i}(t) \geq 0$ and $b_{3}\left(\mathbf{x}_{i}(t)\right)=v_{i}(t)-v_{\text {min }} \geq 0$. Thus, the barrier conditions associated with the speed limits are

$$
\begin{aligned}
u_{i}(t) & \leq v_{\max }-v_{i}(t) \\
u_{i}(t) & \geq-v_{i}(t)+v_{\min }
\end{aligned}
$$

For the lateral constraints, there is a technical difficulty in deriving sufficient barrier conditions since these constraints apply only at conflict points and not continuously. To make that clearer recall that in (4) we only evaluate the constraint at the moment $t^{n}$ where the first of two conflicting CAVs ar-
rives at a conflicting point. However, CBFs require a continuous differentiable form for each constraint; see Ames et al. (2016). Therefore, we must effectively transform constraint (4) into a continuous differentiable format. Sabouni et al. (2024) suggested using a reaction-time-based approach, by creating a function $\Phi\left(p_{i}(t)\right)$ that smoothly outputs the reaction time $\phi$ based on the position $p_{i}(t)$. This function operates over a time interval $\left[t_{i}^{0}, t_{i}^{n}\right]$, during which CAV $i$ travels from the entry of the control zone until the corresponding conflict point $n$ (or merging point as defined by Sabouni et al. (2024)). They set initial and terminal conditions as $\Phi\left(p_{i}\left(t_{i}^{0}\right)\right)=0$ and $\Phi\left(p_{i}\left(t_{i}^{n}\right)\right)=\phi$. Using these conditions, the lateral constraint was expressed in a continuous form as

$$
p_{k}(t)-p_{i}(t) \geq \Phi\left(p_{i}(t)\right) v_{i}(t)+\tilde{\gamma} \forall t \in\left[t_{i}^{0}, t_{i}^{n}\right],
$$

which implies that at $t=t_{i}^{0}$, (14) yields $p_{k}(t)-p_{k}(t) \geq$ 0 , if $\tilde{\gamma}=0$. And at $t=t_{i}^{n}$, (14) yields $p_{k}(t)-p_{i}(t) \geq$ $\phi v_{i}(t)+\tilde{\gamma}$. Thus, at the time $t_{i}^{n}$, the function $\Phi\left(p_{i}(t)\right)$ results in the same constraint as before the transformation. Sabouni et al. (2024) used the function $\Phi\left(p_{i}(t)\right)=\frac{\phi p_{i}(t)}{L}$ to meet these requirements, where $L$ was the distance from the entry point of the control zone to the conflict point (in our case $L_{z}^{n}$ ). However, note that if $\tilde{\gamma} \neq 0$, this function does not yield the desired result at $t=t_{i}^{0}$. Especially at $t=t_{i}^{0}$, for $\tilde{\gamma}>0$, the lateral constraint becomes $p_{k}(t)-p_{i}(t) \geq \tilde{\gamma}>0$, meaning that when CAV $k$ arrives at the control zone, CAV $i$ should be positioned $\tilde{\gamma}$ meters away from the entrance point and vice versa. This assumption imposes strict timing on vehicle arrivals. To address this limitation, in the following Lemma we introduce a new format for the function $\Phi\left(p_{i}(t)\right)$ that accommodates any value of $\tilde{\gamma}$ and thus relaxes the assumption on entrance vehicle spacing.

Lemma 1. Consider a CAV $i \in \mathcal{N}$ operating on a path $z \in \mathcal{G}$. Let $\Phi\left(p_{i}(t)\right)$ be a continuously differentiable function satisfying the boundary conditions $\Phi\left(p_{i}\left(t_{i}^{0}\right)\right)=-\frac{\tilde{\gamma}}{v_{i}^{0}}$ and $\Phi\left(p_{i}\left(t_{i}^{n}\right)\right)=\phi$, where $p_{i}\left(t_{i}^{0}\right)=0$ is the position of the vehicle at the initial time $t_{i}^{0}$ and $p_{i}\left(t_{i}^{n}\right)=L_{z}^{n}$ is the position at time $t_{i}^{n}$, when CAV $i$ will reach conflict point $n$. Also $\tilde{\gamma}$, $\phi$, and $v_{i}^{0}$ are constants. Then

$$
\Phi\left(p_{i}(t)\right)=\frac{\phi+\frac{\tilde{\gamma}}{v_{i}^{0}}}{L_{z}^{n}} p_{i}(t)-\frac{\tilde{\gamma}}{v_{i}^{0}},
$$

satisfies the boundary conditions, and the right-hand side of (4) at $t=t_{0}$ is $\Phi\left(p_{i}\left(t_{0}\right)\right) v_{i}\left(t_{0}\right)+\tilde{\gamma}=0 ; \forall \tilde{\gamma} \in \mathbb{R}^{+}$.

Proof. Given that we seek to identify a function to eliminate the term $\tilde{\gamma}$ at $t=t_{i}^{0}$ regardless of its value in (4), we choose $\Phi$ such as $\Phi\left(p_{i}(t)\right)=a p_{i}(t)+b$. From $\Phi\left(p_{i}\left(t_{i}^{0}\right)\right)=-\frac{\tilde{\gamma}}{v_{i}^{0}}$, we obtain $-\frac{\tilde{\gamma}}{v_{i}^{0}}=a p_{i}\left(t_{i}^{0}\right)+b$, hence $b=-\frac{\tilde{\gamma}}{v_{i}^{0}}-a p_{i}\left(t_{i}^{0}\right)$. From $\Phi\left(p_{i}\left(t_{i}^{n}\right)\right)=\phi$, we obtain $\phi=a L_{z}^{n}+b$. Substituting $b$ into the last equation equation, we obtain $\phi=a L_{z}^{n}-$ $\frac{\tilde{\gamma}}{v_{i}^{0}}-a p_{i}\left(t_{i}^{0}\right)$; hence, $a=\frac{\phi+\frac{\tilde{\gamma}}{v_{i}^{0}}}{L_{z}^{n}-p_{i}\left(t_{i}^{0}\right)}$. Substituting $a$ and $b$ into $\Phi\left(p_{i}(t)\right)$, given $p_{i}\left(t_{i}^{0}\right)=0, p_{i}\left(t_{i}^{n}\right)=L_{z}^{n}$ and simplifying yields $\Phi\left(p_{i}(t)\right)=\frac{\phi+\frac{\tilde{\gamma}}{v_{0}^{0}}}{L_{z}^{n}} p_{i}(t)-\frac{\tilde{\gamma}}{v_{i}^{0}}$. Thus lateral constraint at $t=t_{i}^{0}$ becomes $p_{k}(t)-p_{i}(t) \geq \frac{\frac{2}{\gamma}}{v_{i}^{0}} v_{i}^{0}-\tilde{\gamma}=0 \forall \tilde{\gamma} \in \mathbb{R}^{+}$, which completes the proof. $\square$ At this juncture, one may substitute the function $\Phi\left(p_{i}(t)\right)$ as defined in Lemma (1) with $\phi$ in (4). This modification permits the articulation of the lateral constraint in a continuously differentiable format as follows:

$$
\begin{aligned}
b_{4}(\mathbf{x}(t)) & =\left|p_{k}(t)-p_{i}(t)\right|-\Phi\left(p_{i}(t)\right) v_{i}(t)-\tilde{\gamma} \\
& =\left|p_{k}(t)-p_{i}(t)\right|-\left(\frac{\phi+\frac{\tilde{\gamma}}{v_{i}^{0}}}{L_{z}^{n}} p_{i}(t)-\frac{\tilde{\gamma}}{v_{i}^{0}}\right) v_{i}(t)-\tilde{\gamma} \geq 0 .
\end{aligned}
$$

In the following result, we define our berrier condition for the lateral constraint, which imposes no restrictions on the vehicles' standstill distance.

Theorem 1. Consider $C A V i \in \mathcal{N}$ and $C A V k \in \mathcal{N} \backslash\{i\}$ operating at intersecting paths. Consider that CAV k reaches first at conflict point $n$. The barrier condition associated with (16) that guarantees lateral collision avoidance between the two vehicles is given by

$$
\begin{aligned}
& v_{k}(t)-v_{i}(t)-\frac{\phi+\frac{\tilde{\gamma}}{v_{i}^{0}}}{L_{z}^{n}} v_{i}(t)^{2}-\left(\frac{\phi+\frac{\tilde{\gamma}}{v_{i}^{0}}}{L_{z}^{n}} p_{i}(t)-\frac{\tilde{\gamma}}{v_{i}^{0}}\right) u_{i}(t) \\
& +p_{k}(t)-p_{i}(t)-\left(\frac{\phi+\frac{\tilde{\gamma}}{v_{i}^{0}}}{L_{z}^{n}} p_{i}(t)-\frac{\tilde{\gamma}}{v_{i}^{0}}\right) v_{i}(t)-\tilde{\gamma} \geq 0
\end{aligned}
$$

In addition, (17) does not possess any restrictions on the standstill distance and at the arrival times of the vehicles.

Proof. The Lie derivatives of $b_{4}(x(t))$ in (16) with respect to the vector fields $f$ and $g$ are $\mathcal{L}_{f} b_{4}=v_{k}(t)-v_{i}(t)-\frac{\phi+\frac{\tilde{\gamma}}{v_{i}^{0}}}{L_{z_{2}}^{n}} v_{i}(t)^{2}$ and $\mathcal{L}_{g} b_{4}=-\left(\frac{\phi+\frac{\tilde{\gamma}}{v_{i}^{0}}}{L_{z}^{n}} p_{i}(t)-\frac{\tilde{\gamma}}{v_{i}^{0}}\right) u_{i}(t)$, respectively. Since (16) is derived by Lemma 1, there are no restrictions to the standstill distance and vehicles' arrival time. By applying (10), the result follows. $\square$

Given all the barrier conditions, we obtain the following optimization problem:

$$
\min _{u_{i} \in \mathcal{U}} \int_{t_{i}^{0}}^{t_{i}^{f}} \frac{1}{2}\left(u_{i}(t)-u_{\text {ref }}(t)\right)^{2} d t
$$

subject to: (11), (12), (13), and (17).
This optimization problem aims at minimizing the deviation of our control input $u_{i}(t)$ from a reference control trajectory $u_{i, \text { ref }}(t)$ in the time interval $\left[t_{i}^{0}, t_{i}^{f}\right]$. This reference control trajectory can be any optimal unconstrained trajectory. Note that Xu et al. (2022) and Sabouni et al. (2024) utilized the optimal unconstrained trajectory that jointly minimizes travel time and control input. Defining such an unconstrained trajectory utilizes again the Pontryagin's minimum principle as in (6) with the only difference of incorporating the final time $t_{i}^{f}$ as a decision variable. Finally, to solve (18), we discretize the domain $\left[t_{i}^{0}, t_{i}^{f}\right]$ into multiple discrete time steps $\left[t_{i}^{0}, t_{i}^{0}+\Delta t, t_{i}^{0}+2 \Delta t, \ldots, t_{i}^{f}\right]$. This allows us to evaluate the problem at discrete intervals. Since each constraint is linear in the control input, the resulting optimization problem is a QP, which can be efficiently solved in real time.

Up to this point, our analysis has focused solely on the operation of CAVs at signal-free intersections, without accounting for the presence of unexpected pedestrians. Specifically, in Section 3.2, we discussed how to identify unconstrained trajectories, and subsequently presented an approach for defining trajectories based on the works of Xu et al. (2022) and Sabouni et al. (2024) when unconstrained trajectories are not feasible. Also we relaxed an assumption regarding the standstill distance of the vehicles. Following, we consider pedestrian's unexpected crossing.

## 4 Case of unexpected event

In this section, we consider the case of an unexpected event, such as a pedestrian disregarding traffic rules to cross the road. The high-level overview of the following analysis is as follows: once CAV $i \in \mathcal{N}$ detects the pedestrian, it broadcasts a critical event alert to all nearby CAVs. Those traveling on the same road as the pedestrian immediately activate an emergency mode, while the remaining CAVs at the intersection sequentially replan their reference trajectories to account for the altered paths of the CAVs in emergency mode. In this emergency mode, each CAV follows a trajectory that prioritizes pedestrian safety.

In the next subsections, we initially discuss in detail the control strategy during emergency mode and derive our replanning mechanism that allows all the CAVs to safely coordinate during the critical event.

Remark 2. When a CAV enters an emergency mode due to the detection of a pedestrian, it is crucial to incorporate its steering angle in our analysis. Thus, under emergency mode, we relax Assumption 1 regarding steering tracking and treat the heading angle of the CAV as a control input. This provides an extra degree of freedom, which can be critical. We account for the steering angle by considering the bicycle kinematic model.

Remark 3. As shown in the videos available on the paper's website and discussed in the simulation results, we consider that each CAV is equipped with at least a LiDAR and a camera sensor, enabling it to detect and classify pedestrians with high accuracy. This is a reasonable assumption, commonly adopted in many autonomous vehicles to date; see Wang et al. (2019).

### 4.1 Bicycle kinematic model

The dynamics of the bicycle kinematic model are presented in (19). Here, $x$ and $y$ represent the longitudinal and lateral positions, measured at the midpoint of the rear axle while $v$ denotes the linear speed, $\theta$ the heading angle, $\delta$ the steering angle (first input), $u$ the acceleration (second input), and $\sigma$ the vehicle length. However, the model in (19) is not in control-affine form, (namely, it cannot be written as $\mathbf{x}=f(\mathbf{x})+g(\mathbf{x}) \mathbf{u})$, since the control input $\delta$ is an argument of the function $\tan (\cdot)$. To address this, we apply an input transformation as in Karafyllis et al. (2022) to transform the model into a control-affine form. Specifically, we set $u_{1}=\tan (\delta)$, and we obtain $\delta=\tan ^{-1}\left(u_{1}\right)$. For consistency, we also denote $\dot{v}=u_{2}$. This allows us to express the model

![](https://cdn.mathpix.com/cropped/1ae78957-d40f-4a66-ba3c-3736eb1c0db2-07.jpg?height=327&width=662&top_left_y=178&top_left_x=1109)
Fig. 2. Bicycle kinematic model and dynamics for CAV i.

as:

$$
\begin{array}{ll}
\dot{x}=v \cos (\theta), & \dot{\theta}=\frac{v}{\sigma} u_{1}, \\
\dot{y}=v \sin (\theta), & \dot{v}=u_{2} .
\end{array}
$$

After this transformation, the new control inputs of our system are $u_{1}$ and $u_{2}$. To avoid ambiguity with the previous notation we denote the state vector associated with (20) as $\mathbf{x}_{b}=$ $[x, y, \theta, v]$, where the subscript $b$ stands for the bicycle model. The new drift vector field is $f\left(\mathbf{x}_{b}\right)=[v \cos (\theta), v \sin (\theta), 0,0]$ and the new control vector field is $g\left(\mathrm{x}_{b}\right)=\left[0,0, \frac{v}{\sigma}, 1\right]$. The system can now be written as

$$
\dot{\mathbf{x}}_{b}=f\left(\mathbf{x}_{b}\right)+g\left(\mathbf{x}_{b}\right) \mathbf{u}_{b},
$$

where $\mathbf{u}_{b}=\left[u_{1}, u_{2}\right]^{T}$.
Remark 4. Hereinafter, we must consider that an input transformation related to the steering angle $\delta$ was applied when deriving any constraints associated with $\delta$.

In the next subsections, we first define the unsafe set associated with a pedestrian and construct a constraint linking this unsafe set to the coordinates of a CAV (4.2). Next, we develop sufficient barrier conditions based on this constraint (4.3), and we also enforce desired states according the mode of each CAV (4.4). Finally, we present the QP problem that is followed by the CAVs when emergency mode is activated, along with the replanning mechanism adopted by the rest of CAVs (4.5-4.6).

### 4.2 Unsafe set associated with the pedestrian

While there are advanced models for human-motion prediction; see Bajcsy et al. (2020), we choose to develop a conservative, designer-friendly, model to define the unsafe set associated with the pedestrian, for two main reasons. First, no existing data reliably captures human behavior in a fully CAV-integrated transportation network. Second, when safety depends on human behavior, conservative approaches are preferable in the absence of complete certainty. We select the unsafe set to be defined as an ellipse centered around the pedestrian, with the pedestrian positioned at the rear half to reflect the natural dynamics of human motion. This arrangement considers that pedestrians typically move forward rather than backward while the elliptical shape accounts for limited lateral movements, which are generally less expected and physically challenging. The setup of the ellipse is shown in Fig. 3.

The range of the ellipse is selected to be a function of 1) pedestrians' speed, 2) pedestrians' orientation, 3) distance

![](https://cdn.mathpix.com/cropped/1ae78957-d40f-4a66-ba3c-3736eb1c0db2-08.jpg?height=316&width=700&top_left_y=178&top_left_x=213)
Fig. 3. Pedestrian surrounded by the ellipse.

between the pedestrian and CAV, and 4) CAV's speed. We justify this selection for the following reasons: 1) the pedestrian's velocity can affect the dimensions of the unsafe set, as inertia causes higher velocities to correspond to a larger range of potential movement, 2) this potential movement is directly correlated to the pedestrian's orientation, 3) since predicting pedestrian intentions is more challenging at greater distances, it is reasonable that the ellipse's range increase with the distance to the CAV and 4) as a slow-moving CAV poses minimal risk, we want the range of the ellipse to be proportional to the vehicle's speed. Given these factors, we present the following metric that adjusts the ellipse's range according to the state of a CAV $i$ :

$$
\begin{aligned}
& A(t)=\epsilon+\frac{v_{\mathrm{ped}}(t)}{k_{1}} \frac{d_{i}(t)}{k_{2}} \frac{v_{i}(t)}{k_{3}}, \\
& B(t)=\frac{A(t)}{\lambda},
\end{aligned}
$$

where, $A(t)$ and $B(t)$ denote the magnitude of the major and minor axis respectively while $\epsilon$ denotes a safe standstill distance between the CAV and the pedestrian. Also, $v_{\text {ped }}(t)$ and $v_{i}(t)$ represent the velocities of the pedestrian and CAV $i$ at time $t$, respectively, and $d_{i}(t)$ is the Euclidean distance between them. The parameters $k_{1}, k_{2}, k_{3}$, and $\lambda$ are adjustable to set the model's conservativeness and the importance of each term. It is worth noting that if $\lambda=1$, the shape becomes circular. Finally, note that the units of speed and distance are excluded in (22) to avoid an uninterpretable unit for the ellipses' axes.

Given the formula for defining the ellipse, we now need to construct the safety constraint between CAV and pedestrian accordingly. Since we also consider the orientation of the walking pedestrian we want a generalized constraint associated with a rotated ellipse that is not centered at the origin. The derivation of this constraint that represents the CBF between CAV and pedestrian is given in the next Theorem.

Theorem 2. Let the center of the elliptical unsafe set associated with the pedestrian be denoted by $\left(x_{0}, y_{0}\right) \in \mathbb{R}^{2}$, and let the pedestrian's orientation be given by the angle $\xi \in[-\pi, \pi)$. Consider a CAV and let $r_{b}>0$ denote the distance from the CAV's barycentric center to any of its corners. The CBF that encodes safety with respect to the pedestrian's position and orientation is as follows:

$$
\begin{aligned}
& b_{5}\left(x_{b}\right)=: \\
& \frac{\left(\left(x+\frac{\sigma}{2} \cos (\theta)-x_{0}\right) \cos (\xi)+\left(y+\frac{\sigma}{2} \sin (\theta)-y_{0}\right) \sin (\xi)\right)^{2}}{A^{2}}+ \\
& \frac{\left(\left(x+\frac{\sigma}{2} \cos (\theta)-x_{0}\right) \sin (\xi)-\left(y+\frac{\sigma}{2} \sin (\theta)-y_{0}\right) \cos (\xi)\right)^{2}}{B^{2}} \\
& -1-r_{b} \geq 0
\end{aligned}
$$

Proof. The canonical ellipse centered at the origin and aligned with the coordinate axes is

$$
\frac{x^{2}}{A^{2}}+\frac{y^{2}}{B^{2}}=1 .
$$

To relocate the centre to $\left(x_{0}, y_{0}\right)$ we translate the coordinates by setting $\tilde{x}=x-x_{0}$ and $\tilde{y}=y-y_{0}$, which yields

$$
\frac{\tilde{x}^{2}}{A^{2}}+\frac{\tilde{y}^{2}}{B^{2}}=1 .
$$

Next we express $(\tilde{x}, \tilde{y})$ in a frame obtained by a passive, counter-clockwise rotation through the angle $\xi$. Denoting the rotated coordinates by $\left(x^{\prime}, y^{\prime}\right)$, we have

$$
\binom{x^{\prime}}{y^{\prime}}=R(\xi)\binom{\tilde{x}}{\tilde{y}}, \quad R(\xi)=\left(\begin{array}{cc}
\cos (\xi) & \sin (\xi) \\
-\sin (\xi) & \cos (\xi)
\end{array}\right) .
$$

Thus,

$$
\begin{aligned}
& x^{\prime}=\left(x-x_{0}\right) \cos (\xi)+\left(y-y_{0}\right) \sin (\xi), \\
& y^{\prime}=-\left(x-x_{0}\right) \sin (\xi)+\left(y-y_{0}\right) \cos (\xi) .
\end{aligned}
$$

Substituting $\left(x^{\prime}, y^{\prime}\right)$ into (26) yields

$$
\begin{aligned}
& \frac{\left(\left(x-x_{0}\right) \cos (\xi)+\left(y-y_{0}\right) \sin (\xi)\right)^{2}}{A^{2}} \\
& \quad+\frac{\left(-\left(x-x_{0}\right) \sin (\xi)+\left(y-y_{0}\right) \cos (\xi)\right)^{2}}{B^{2}}=1 .
\end{aligned}
$$

The equality in (27) describes the boundary $\partial \mathcal{E}$ of the ellipse, while the interior (the unsafe region) is

$$
\mathcal{E}^{\text {int }}=\left\{(x, y) \in \mathbb{R}^{2}: g(x, y)<1\right\},
$$

where $g(x, y)$ denotes the left-hand side of (27). Safety therefore requires $g(x, y) \geq 1$. Next, recall that $(x, y)$ denotes the rear-axle reference point of a vehicle of length $\sigma$ and heading $\theta$. By applying basic trigonometric principles its barycentric centre is calculated as

$$
x_{c}=x+\frac{\sigma}{2} \cos (\theta), \quad y_{c}=y+\frac{\sigma}{2} \sin (\theta) .
$$

To guarantee that every point of the vehicle lies outside $\mathcal{E}^{\text {int }}$, we augment the ellipse by the closed disc $D_{r_{b}}$ of radius $r_{b}$. Thus the final constraint is

$$
g\left(x_{c}, y_{c}\right) \geq 1-r_{b},
$$

where we deduct $r_{b}$ to ensure that the front, rear and corners of the vehicle remain outside the unsafe set at all times. That completes the proof. $\square$

Thus far, we have derived the bicycle's kinematic model, which is mathematically expressed in (20), and defined a metric to compute the pedestrian's unsafe set in real time, given by (22)-(23). We then introduced CBF (24) linking the unsafe set to the full dimensions of the CAV. That is, we require the coordinates $(x, y)$ of each CAV to satisfy (24). In the next subsection, we design sufficient barrier conditions based on (24) to ensure the safe operation of the CAVs when a pedestrian is detected.
4.3 Derivation of barrier conditions

In comparison to the analysis presented in Section 3, here, if we apply (24) to the inequality (10) (as we did for constraints (11), (12), (13), (17)), we will not obtain a barrier condition including both the control actions $u_{1}, u_{2}$. To circumvent this issue, we introduce the concept of CBFs with higher-order relative degrees that will allow both control actions to arise in the final barrier condition. Before we apply this concept on (24), we review some preliminary definitions as defined by Xiao et al. (2021).

Definition 3. (Relative Degree). The relative degree of a differentiable function $b: \mathbb{R}^{n} \rightarrow \mathbb{R}$ with respect to some system dynamics, with state vector $\mathbf{x}$, is the number of times it is differentiated along its dynamics until all the components of the control vector u explicitly show in the corresponding derivative.

For a state vector $\mathbf{x}$ and a constraint $b(\mathbf{x}) \geq 0$, with relative degree $m, b: \mathbb{R}^{n} \rightarrow \mathbb{R}$, and $\psi_{0}(\mathbf{x}):=b(\mathbf{x})$, we define a sequence of functions $\psi_{i}: \mathbb{R}^{n} \rightarrow \mathbb{R}, i \in\{1, \ldots, m\}$ :

$$
\psi_{i}(\mathbf{x}):=\dot{\psi}_{i-1}(\mathbf{x})+\alpha_{i}\left(\psi_{i-1}(\mathbf{x})\right), \quad i \in\{1, \ldots, m\},
$$

where $\alpha_{i}(\cdot), i \in\{1, \ldots, m\}$ denotes a $(m-i)^{\text {th }}$ order differentiable class $\mathcal{K}$ function. We further define a sequence of sets $C_{i}, i \in\{1, \ldots, m\}$ associated with (28) in the form:

$$
C_{i}:=\left\{\mathbf{x} \in \mathbb{R}^{n}: \psi_{i-1}(\mathbf{x}) \geq 0\right\}, \quad i \in\{1, \ldots, m\} .
$$

Definition 4 (High Order Control Barrier Function (HOCBF)). Let $C_{1}, \ldots, C_{m}$ be defined by (29) and $\psi_{1}(\mathbf{x}), \ldots, \psi_{m}(\mathbf{x})$ be defined by (28). A function $b: \mathbb{R}^{n} \rightarrow \mathbb{R}$ is a HOCBF of relative degree $m$ if there exist $(m-i)^{\text {th }}$ order differentiable class $\mathcal{K}$ functions $\alpha_{i}, i \in\{1, \ldots, m-1\}$ and a class $\mathcal{K}$ function $\alpha_{m}$ such that

$$
\begin{aligned}
& \sup _{\mathbf{u} \in U}\left(\mathcal{L}_{f}^{m} b(\mathbf{x})+\left[\mathcal{L}_{g} L_{f}^{m-1} b(\mathbf{x})\right] u+\right. \\
& \left.O(b(\mathbf{x}))+\alpha_{m}\left(\psi_{m-1}(\mathbf{x})\right)\right) \geq 0, \\
& \underset{\left.\psi_{m-i-1}(\mathbf{x})\right)}{\forall} \mathbf{x} \in C_{1} \cap \ldots \cap C_{m}, \text { and } O(\cdot)=\sum_{i=1}^{m-1} \mathcal{L}_{f}^{i}\left(\alpha_{m-i} \circ\right.
\end{aligned}
$$

Following Definition 4 and (30), and by taking as class $\mathcal{K}$ functions the identity function, we obtain the following form for our barrier condition as was defined in Xiao et al. (2022) (see (19) and (20) therein) :

$$
\mathcal{L}_{f}^{2} b(\mathbf{x})+\mathcal{L}_{g} \mathcal{L}_{f} b(\mathbf{x}) u_{1}+\mathcal{L}_{g} \mathcal{L}_{f} b(\mathbf{x}) u_{2}+2 \mathcal{L}_{f} b(\mathbf{x})+b(\mathbf{x}) \geq 0 .
$$

Hence, the final step is to calculate (31) based on $b_{5}\left(\mathbf{x}_{b}\right)$ that was defined in (24). The corresponding values for this derivation are presented in the following proposition. For brevity, we substitute $q_{1}=\frac{\sigma}{2}, q_{2}=\left(x+q_{1} \cos (\theta)-x_{0}\right)$ and $q_{3}=\left(y+q_{1} \sin (\theta)-y_{0}\right)$.

Proposition 1. For $b(\boldsymbol{x})=b_{5}\left(\boldsymbol{x}_{b}\right)$ in (31), the terms $b_{5}(\boldsymbol{x})$, $\mathcal{L}_{f} b_{5}(\boldsymbol{x}), \mathcal{L}_{f}^{2} b_{5}(\boldsymbol{x}), \mathcal{L}_{g} \mathcal{L}_{f} b_{5}(\boldsymbol{x}) u_{1}, \mathcal{L}_{g} \mathcal{L}_{f} b_{5}(\boldsymbol{x}) u_{2}$, are given by:

$$
\begin{aligned}
\boldsymbol{b}(\boldsymbol{x}) & =\frac{\left(q_{2} \cos (\xi)+q_{3} \sin (\xi)\right)^{2}}{A^{2}}+\frac{\left(q_{2} \sin (\xi)-q_{3} \cos (\xi)\right)^{2}}{B^{2}} \\
& -r_{b}-1
\end{aligned}
$$

$$
\begin{aligned}
\mathcal{L}_{f} \boldsymbol{b} & =v \cos (\theta) \frac{2 \cos (\xi)\left(q_{2} \cos (\xi)+q_{3} \sin (\xi)\right)}{A^{2}} \\
& +v \cos (\theta) \frac{2 \sin (\xi)\left(q_{2} \sin (\xi)-q_{3} \cos (\xi)\right)}{B^{2}} \\
& +v \sin (\theta) \frac{2 \sin (\xi)\left(q_{2} \cos (\xi)+q_{3} \sin (\xi)\right)}{A^{2}} \\
& -v \sin (\theta) \frac{2 \cos (\xi)\left(q_{2} \sin (\xi)-q_{3} \cos (\xi)\right)}{B^{2}}
\end{aligned}
$$

$$
\begin{aligned}
\mathcal{L}_{f}^{2} \boldsymbol{b} & =v \cos (\theta) \frac{2 \cos ^{2}(\xi)}{A^{2}}+v \cos (\theta) \frac{2 \sin ^{2}(\xi)}{B^{2}} \\
& +v \sin (\theta) \frac{2 \sin (\xi) \cos (\xi)}{A^{2}}-v \sin (\theta) \frac{2 \cos (\xi) \sin (\xi)}{B^{2}} \\
& +v \cos (\theta) \frac{2 \cos (\xi) \sin (\xi)}{A^{2}}-v \cos (\theta) \frac{2 \sin (\xi) \cos (\xi)}{B^{2}} \\
& +v \sin (\theta) \frac{2 \sin ^{2}(\xi)}{A^{2}}-v \sin (\theta) \frac{-2 \cos ^{2}(\xi)}{B^{2}}
\end{aligned}
$$

$$
\begin{aligned}
\mathcal{L}_{\boldsymbol{g}_{\boldsymbol{u}_{2}}} \boldsymbol{\mathcal { L }}_{\boldsymbol{f}} \boldsymbol{b} & =u_{2} \cos (\theta) \frac{2 \cos (\xi)\left(q_{2} \cos (\xi)+q_{3} \sin (\xi)\right)}{A^{2}} \\
& +u_{2} \cos (\theta) \frac{2 \sin (\xi)\left(q_{2} \sin (\xi)-q_{3} \cos (\xi)\right)}{B^{2}} \\
& +u_{2} \sin (\theta) \frac{2 \sin (\xi)\left(q_{2} \cos (\xi)+q_{3} \sin (\xi)\right)}{A^{2}} \\
& -u_{2} \sin (\theta) \frac{-2 \cos (\xi)\left(q_{2} \sin (\xi)-q_{3} \cos (\xi)\right)}{B^{2}}
\end{aligned}
$$

$$
\begin{array}{rl}
\mathcal{L}_{g_{u_{1}}} \mathcal{L}_{f} & \boldsymbol{b}=u_{2} \frac{v}{\sigma} \\
& -v \sin \theta \frac{2 \cos (\xi)\left(q_{2} \cos (\xi)+q_{3} \sin (\xi)\right)}{A^{2}} \\
& -v \sin \theta \frac{2 \sin (\xi)\left(q_{2} \sin (\xi)-q_{3} \cos (\xi)\right)}{B^{2}}+ \\
& v \cos \theta \frac{-2 q_{1} \cos ^{2}(\xi) \sin (\theta)+2 q_{1} \sin (\xi) \cos (\xi) \cos (\theta)}{A^{2}}+ \\
& v \cos \theta \frac{-2 q_{1} \sin { }^{2}(\xi) \sin (\theta)-2 q_{1} \sin (\xi) \cos (\xi) \cos (\theta)}{B^{2}}+ \\
& v \cos \theta \frac{2 \sin (\xi)\left(q_{2} \cos (\xi)+q_{3} \sin (\xi)\right)}{A^{2}}- \\
& v \cos \theta \frac{2 \cos (\xi)\left(q_{2} \sin (\xi)-q_{3} \cos (\xi)\right)}{B^{2}}+ \\
& v \sin \theta \frac{-2 q_{1} \sin (\xi) \cos (\xi) \sin (\theta)+2 q_{1} \sin ^{2}(\xi) \cos (\theta)}{A^{2}}- \\
& v \sin \theta \frac{-2 q_{1} \cos (\xi) \sin (\xi) \sin (\theta)-2 q_{1} \cos ^{2}(\xi) \cos (\theta)}{B^{2}}
\end{array}
$$

Proof. The analytical derivation follows the process outlined in Remark 3. Due to the intricacy of the algebraic analysis involved, it is excluded for brevity. $\square$

Remark 5. Because of space constraints we cannot list every term of (32) in a single barrier condition. Throughout the paper we slightly abuse notation by denoting the barrier condition associated with (24) simply as (32).

So far we have derived a barrier condition that couples the pedestrian's unsafe set with the CAV's control inputs. Because the steering angle is now an explicit state, its constraints-as well as those arising from the lane boundaries-must also be enforced. We therefore introduce addi-
tional CBFs to guarantee safety with respect to both the road edges and the steering-angle limits.

The derivation of constraints associated with the lane markings is relatively straightforward. Namely, when moving along the y-axis, we define the left boundary as $x_{\text {left }}$ and the right boundary as $x_{\text {right }}$. Hence we obtain the constraint $x_{\text {left }} \leq x \leq x_{\text {right }}$, which can be expressed as $b_{6}\left(\mathbf{x}_{b}\right)=x-x_{\text {left }} \geq 0$ and $b_{7}\left(\mathbf{x}_{b}\right)=x_{\text {right }}-x \geq 0$. Similarly, for the y axis, we obtain $b_{8}\left(\mathbf{x}_{b}\right)=y-y_{\text {right }} \geq 0$ and $b_{9}\left(\mathbf{x}_{b}\right)=y_{\text {left }}-y \geq 0$. Yet, when a path is curved we use a combination of $b_{6}, b_{7}, b_{8}$ and $b_{9}$. By applying (31), results to the following barrier conditions:

$$
\begin{aligned}
& 0-v \sin (\theta) u_{1}+\cos (\theta) u_{2}+2 v \cos (\theta)+x-x_{\text {left }} \geq 0 \\
& 0+v \sin (\theta) u_{1}-\cos (\theta) u_{2}-2 v \cos (\theta)+x_{\text {right }}-x \geq 0 \\
& 0+v \cos (\theta) u_{1}+\sin (\theta) u_{2}+2 v \sin (\theta)+y-y_{\text {right }} \geq 0 \\
& 0-v \cos (\theta) u_{1}-\sin (\theta) u_{2}-2 v \sin (\theta)+y_{\text {left }}-y \geq 0
\end{aligned}
$$

Note that the first term of each inequality is zero because the first term of (31) is zero in each case; that is, $\mathcal{L}_{f}^{2} b_{i}\left(\mathbf{x}_{b}\right)=0$ for $i \in\{6,7,8,9\}$. Next, we want to also consider a physical constraint related to the steering angle $\delta$ which is generated by the centripetal force of each CAV. Given that the steering angle $\delta$ is already a control input, the associated constraint is already in linear form with respect to $\delta$. To define this constraint, we take motivation from an idea developed by Hsu et al. (2009) who estimates the steering limit based on the speed. Especially, the formula we use to get the maximum steering angle according to the speed of the vehicle is:

$$
\delta_{\max }=\left|\delta_{\max }(0)\left(1-\frac{v}{v_{\max }}\right)\right| .
$$

Here, $\delta_{\text {max }}(0)$ refers to the maximum possible angle of the steering wheel when the vehicle is idle. Note that in (20) we have applied an input transformation, and consequently, we must follow this transformation for the steering angle constraint. In the following proposition we present the final constraint.

Proposition 2. Given the applied input transformation $u_{1}=\tan (\delta)$, the constraint related to the steering angle is:

$$
\left|u_{1}\right| \leq \tan \left(\left|\delta_{\max }(0)\left(1-\frac{v}{v_{\max }}\right)\right|\right) .
$$

Proof. We know from the applied input transformation that $\delta=\tan ^{-1}\left(u_{1}\right)$. Hence, the constraint in (34) becomes: $\tan ^{-1}\left(u_{1}\right) \leq\left|\delta_{\text {max }}(0)\left(1-\frac{v}{v_{\text {max }}}\right)\right|$. By applying the tan function (that is increasing) to both sides, we obtain $\left|u_{1}\right| \leq$ $\tan \left(\left|\delta_{\text {max }}(0)\left(1-\frac{v}{v_{\text {max }}}\right)\right|\right)$. $\square$

Finally, to consider abrupt changes in acceleration when a CAV enters an emergency mode, we add a numerical constraint on the jerk to be within a minimum $j_{\text {min }}$ and maximum $j_{\text {max }}$ value, i.e.,

$$
j_{\min } \leq \frac{u_{2}(t+\Delta t)-u_{2}(t)}{\Delta t} \leq j_{\max } .
$$

Until this point, we derived sufficient CBFs and constraints that each CAV must obey when the emergency mode is activated. However, we have not yet addressed how a CAV smoothly returns to the center of its lane (nominal path) after deviating from it during an emergency maneuver. Additionally, while the certificates account for braking based on proximity to the pedestrian, we want to impose a lower desired speed during emergency mode to ensure uniform speed reduction, even when CAVs are far from the pedestrian and braking is not immediately triggered from the barrier conditions. In the next subsection, we address these cases and incentivize CAVs to: 1) re-align with the center of their lane after safely passing a pedestrian or after the pedestrian clears the roadway, and 2) adopt a lower desired speed during emergency mode.

### 4.4 Introducing desired states as soft constraints

After a CAV has left the lane center to avoid a pedestrian and the avoidance maneuver is complete, we define a recovery period during which the vehicle realigns itself with the center of the road. Thus, we aim the control inputs to minimize a penalty function that captures the distance of the CAV from the center of the lane. This can be done by using a soft constraint associated with state variables in the desired reference trajectory. Namely, we define the function $E\left(\mathbf{x}_{b}(t)\right)=\left(x-x^{\text {ref }}\right)^{2}+\left(y-y^{\text {ref }}\right)^{2}$ that captures the deviation of the nominal path from the current position. Then, the soft constraint is defined as:

$$
\begin{aligned}
\mathcal{L}_{f}^{2} E\left(\mathbf{x}_{b}\right)+\mathcal{L}_{g} \mathcal{L}_{f} E\left(\mathbf{x}_{b}\right) u_{1}+\mathcal{L}_{g} \mathcal{L}_{f} E\left(\mathbf{x}_{b}\right) u_{2}+ & \\
& 2 \mathcal{L}_{f} E\left(\mathbf{x}_{b}\right)+E\left(\mathbf{x}_{b}\right) \leq e(t),
\end{aligned}
$$

where $e(t)$ represents a slack variable. To provide an insight into how this works, we will later see that once a CAV exits the emergency mode, it tries to minimize the objective $e^{2}(t)$ subject to (37). Hence, the system indirectly drives the lefthand side of (37) towards zero. This incentivizes the vehicles to align with the center of their lane, as deviations increase the magnitude of $e(t)$, which the optimization penalizes. By expanding (37), we obtain:

$$
\begin{aligned}
& \underbrace{2 v^{2}}_{\mathcal{L}_{f}^{2} E}+\underbrace{\left.\left.u_{1} \frac{v 2\left(\left(x^{r e f}\right.\right.}{)}-x\right) v \sin (\theta)+\left(y-y^{r e f}\right) v \cos (\theta)\right)}_{\mathcal{L}_{g} \mathcal{L}_{f} E u_{1}}+ \\
& \underbrace{u_{2} 2\left(\left(x-x^{r e f}\right) \cos (\theta)+\left(y-y^{r e f}\right) \sin (\theta)\right)}_{\mathcal{L}_{g} \mathcal{L}_{f} E u_{2}}+ \\
& \underbrace{4\left(\left(x-x^{r e f}\right) v \cos (\theta)+\left(y-y^{r e f}\right) v \sin (\theta)\right)}_{2 \mathcal{L}_{f} E}+ \\
& \underbrace{\left(x-x^{r e f}\right)^{2}+\left(y-y^{r e f}\right)^{2}}_{E} \leq e(t) .
\end{aligned}
$$

Remark 6. When a CAV attempts to return to the center of the lane by using the soft constraint in (38), it may over-correct when reaching the center of the lane. This can lead to oscillations around the lane center, a common issue in control applications when aiming to reach a desired state. To address this, we apply an additional barrier condition in the case when a CAV has deviated from its initial path. For example, this extra barrier condition ensures that if the CAV has steered to the right, it will not surpass the lane center when returning, thus avoiding overcorrection. This additional barrier condition can be easily computed, similarly to those in (33), by replacing the boundary values with the lane center shifted by a tiny value. This addition promotes
a smooth transition back to the initial path, as we will thoroughly discuss in the simulation results.

By following the same idea we can also add a function $S\left(\mathbf{x}_{b}\right)$ that captures deviations from a desired speed. This function is $S\left(\mathbf{x}_{b}\right)=\left(v(t)-v_{\text {ref }}\right)^{2}$. Accordingly, we obtain:

$$
\mathcal{L}_{f} S\left(\mathbf{x}_{b}\right)+\mathcal{L}_{g} \mathcal{L}_{f} S\left(\mathbf{x}_{b}\right) u_{1}+\mathcal{L}_{g} \mathcal{L}_{f} S\left(\mathbf{x}_{b}\right) u_{2}+S\left(\mathbf{x}_{b}\right) \leq s(t)
$$

and by expanding (39) yields:

$$
\underbrace{0}_{\mathcal{L}_{g} \mathcal{L}_{f} S u_{1}}+\underbrace{0}_{\mathcal{L}_{g} \mathcal{L}_{f} S u_{2}}+\underbrace{2\left(v(t)-v_{\mathrm{ref}}\right) u_{2}}_{\mathcal{L}_{f} S}+\underbrace{\left(v(t)-v_{\mathrm{ref}}\right)^{2}}_{S} \leq s(t) .
$$

Remark 7. We observe that (37) and (39) share a similar structure with the inequalities (10) and (31), respectively. First, note that the direction of the inequalities in (37) and (39) differs from that in (10) and (31). This difference arises because the inequalities in (37) and (39) are treated as soft constraints, aiming to drive the left-hand side towards zero. Secondly, note that for (39), we built upon (10), as it was unnecessary to compute higher-order derivatives. That is, the first derivative of $v_{i}(t)$ already involves the control input $u_{2}$, which directly governs the speed. In contrast, for (37), higher-order derivatives were required to ensure that both $u_{1}$ and $u_{2}$ appear explicitly. Thus, we designed the soft constraint using the concept of higher order relative degree; see (31).

Having established the system dynamics and the relevant hard and soft constraints, we now formalize the optimization problem followed by the CAVs in emergency mode.

### 4.5 Optimization problem for pedestrian avoidance

Once a CAV enters an emergency mode, its control inputs are defined through the following QP optimization problem:

$$
\min _{u_{1}, u_{2}} \int_{t_{i c}}^{t_{f c}} w_{1}\left(u_{1}-u_{\mathrm{ref}}\right)^{2}+w_{2} u_{2}^{2}+w_{3} e(t)^{2}+w_{4} s(t)^{2} d t
$$

subject to (11), (12), (13), (17), (32)
(33), (35), (36), (38), (40).

Here, $t_{i c}$ denotes the time when the CAV enters emergency mode, and $t_{f c}$ is the time it fully realigns with the center of its lane (i.e., the nominal path). As already discussed, during the interval $\left[t_{i c}, t_{f c}\right]$, the CAV may transition to a recovery period after avoiding the pedestrian. This phase, referred to as recovery mode, involves realigning the vehicle with the center of the road, right after the emergency mode ends. Both emergency and recovery modes are governed by (41), while the weights $w_{i}, i \in\{1,2,3,4\}$ are adjusted according to the specific requirements of each mode, as discussed below; see the flow chart in Fig. 4.

Next, we discuss in detail how the emergency and recovery modes are governed by (41). The first two terms in (41) aim to minimize deviations in acceleration from a reference value and steering effort, respectively. The remaining two terms prioritize tracking the nominal path and maintaining the desired speed. During emergency mode, safety is paramount so we set minimal values for $w_{1}, w_{2}$, and $w_{3}$. This ensures

![](https://cdn.mathpix.com/cropped/1ae78957-d40f-4a66-ba3c-3736eb1c0db2-11.jpg?height=685&width=737&top_left_y=204&top_left_x=1109)
Fig. 4. Flow chart when a CAV enters the emergency mode.

the optimization focuses primarily on satisfying safety constraints and achieving a significantly reduced desired speed. After emergency mode ends (the pedestrian was avoided, or the pedestrian left the road), the CAV may require time to realign during recovery mode. At this stage, increasing $w_{1}, w_{2}$, and particularly $w_{3}$ is crucial, as this emphasizes control inputs that guide the vehicle back to the lane center. Note that the second term in (41) is included to penalize high steering inputs, which could result in an uncomfortable driving experience.

It is also worth-noting that during emergency mode, the selection of the reference control input $u_{\text {ref }}$ is not critical, as its weight $w_{1}$ is assigned a minimal value. This is reasonable given that the vehicle prioritizes avoiding the pedestrian, rather than following an optimal trajectory. On the other hand, during recovery mode, the value of $u_{\text {ref }}$ is determined based on the analysis presented in Section 3 and the Potryagin's Minimum Principle. Note that during the time that a CAV re-aligns with the center of road, constant replanning is applied. Replanning involves that a CAV updates its reference control input $u_{\text {ref }}$ considering the states of the other CAV. Also, when defining the trajectories of the other vehicles, the lateral movement of the CAV in recovery mode must be accounted for. Specifically, its trajectory is accounted as moving from its current position to the center of the road, following a path analogous to the hypotenuse of a triangle, as discussed in Malikopoulos et al. (2021); see Remark 3. Next, we proceed to discuss the functionality of our re-planning mechanism, when a pedestrian is detected.

### 4.6 Replanning mechanism

When a pedestrian is detected, all CAVs in the intersection constantly replan their reference trajectories, so they can account for the states of the CAVs in emergency mode. When replanning occurs, all vehicles must redefine their reference trajectories simultaneously. That requires careful management of the sequence in which they replan. Re-sequencing algorithms, such as the one proposed in Chalaki and Malikopoulos (2022b), address this issue. In this paper, we utilize the re-sequencing and replanning algorithm introduced in Chalaki and Malikopoulos (2022b). In this approach, each
vehicle is assigned a weight factor $\omega_{i}$, which is inversely proportional to the length of its interval $\mathcal{F}_{i}\left(t_{i}^{0}\right)=\left[\underline{t}_{i}^{f}, \bar{t}_{i}^{f}\right]$, as defined in the Time-optimal control problem in Section 2. This means that vehicles with larger intervals are assigned lower priority, as they have a longer time horizon available for planning. Also for each CAV $i \in \mathcal{N}$, we define a processing time as $P_{i}=\underline{t}_{i}^{f}$, representing the minimum time required to exit the control zone. We then categorize the vehicles operating on each path as distinct chains. For each chain, a constraint is imposed such that a vehicle cannot replan before the vehicle preceding it in the chain. Each chain is then associated with a $\rho$-factor, calculated as $\rho(z)=\max _{\alpha \in\{1, \ldots, k\}}\left(\frac{\sum_{j=1}^{\alpha} \omega_{i}}{\sum_{j=1}^{\alpha} P_{j}}\right)=\frac{\sum_{j=1}^{\alpha^{*}} \omega_{i}}{\sum_{j=1}^{\alpha^{*}} P_{j}}$ where $k$ is the last vehicle on the chain (or path) $z$. The chain with the highest $\rho$-factor is given priority. Vehicles in this chain are sequenced first up to the vehicle $\alpha^{*}$, which is the CAV that maximizes the $\rho$-factor of the chain. These vehicles are then removed from the list and the process is repeated for the remaining CAVs. For a detailed analysis of this algorithm, see Algorithm 1 in Chalaki and Malikopoulos (2022b).

## 5 Simulations

To demonstrate our framework, we conducted simulations in Matlab. We consider an intersection as shown in Fig. 1a, with a control zone range of 100 meters. Additionally, we consider an object shown in Fig. 5a that obstructs pedestrian's view of the oncoming traffic, as well as a pedestrian walking behind the object towards the road without noticing approaching vehicles. We assume the following parameter values: $\Delta t=0.025 \mathrm{~s}, \sigma=2 \mathrm{~m}, u_{\text {max }}=5 \mathrm{~m} / \mathrm{s}^{2}$, $u_{\text {min }}=-5 \mathrm{~m} / \mathrm{s}^{2}, v_{\text {min }}=0.1 \mathrm{~m} / \mathrm{s}, v_{\text {max }}=25 \mathrm{~m} / \mathrm{s}, \phi=1.8$, $\gamma=1.5 \mathrm{~m}, j_{\text {min }}=-7 \mathrm{~m} / \mathrm{s}^{3}, j_{\text {max }}=5 \mathrm{~m} / \mathrm{s}^{3}, w=[0,0,0,1]$ in emergency mode and $w=[1.5,1,2,0]$ in recovery mode. We conducted simulations considering two different scenarios with varying initial conditions and parameter settings.

Scenario 1: Here, in Fig. 5a we see the exact moment when a pedestrian enters the right lane of the upward road. Instantaneously, at $t=4.7$ seconds, the pedestrian is detected by a CAV driving on the same lane with a distance of 18 meters. In addition, two other CAVs are approaching from behind in the middle and left lanes. For clarity, we label the CAV on the right lane as CAV 1, the one in the middle lane as CAV 2, and the one in the left lane as CAV 3 (see the red vehicles in Fig. 5a). Immediately after detection, CAV 1 enters an emergency mode and broadcasts the information to the other CAVs, causing CAVs 2, and 3 to enter emergency mode, as well. We validate that by observing the speed profiles in Fig. 6b, where CAVs 2 and 3 also reduce their speeds to approach the emergency speed of 6 m/s. In contrast, CAV 1 reduces its speed to 2.8 m/s due to the pedestrian's proximity. When the pedestrian leaves the road at $t=7.1 \mathrm{sec}$, as shown in Fig. 5d, CAVs 1, 2, and 3, exit the emergency mode and replan their trajectories using the framework outlined in Section 4.4. In addition, CAV 1 enters a recovery mode due to the heading angle it obtained to avoid the pedestrian. The exit from emergency mode is evident in Fig. 6b, where CAVs 1, 2, and 3 adjust their speed profiles, increasing their speeds based on the methods presented in Section 3. Note that the new speed profiles do not attempt to replicate those prior to the critical event, as the vehicles' states differ during replanning, resulting in unique sequences and trajectories. In addition, it is worth noting that for this scenario, we intentionally selected relatively low initial vehicle speeds to clearly observe changes in the speed profiles before, during, and after the critical event. Moreover, in Fig. 6c, we observe the minimum rear-end distance among all vehicles and the minimum relative distance from shared conflict points between CAVs during and following the critical event. That confirms that the replanning mechanism effectively provides trajectories that allow all CAVs to safely navigate the intersection.

Regarding the incorporation of the bicycle kinematic model, we validate its usefulness in Figs. 5b, 5c, and 5d, where CAV 1 successfully avoids the pedestrian. Finally, in Fig. 8a, we compare the trajectory of CAV 1 under two cases. The dotted line represents the trajectory without the inclusion of the barrier condition discussed in Remark 7, while the solid line represents the case where it is included. It is obvious that its inclusion leads to a smoother trajectory profile that gradually approaches the center of the lane without over-correction during the recovery mode. Conversely, without it, the vehicle tends to over-correct aggressively as it is presented in Fig. 8b resulting in oscillations that may cause discomfort.

Scenario 2: In this scenario, we used higher initial speeds for the CAVs and lower desired speeds for emergency mode. Additionally, we adopted a more conservative parameter selection to define the unsafe set for each CAV. In Fig. 9a we see a moment when several CAVs enter emergency mode due to the presence of a pedestrian. Specifically, Fig 7a illustrates that at $t=7.3$ seconds, CAVs 1, 2, 3, and 4 enter emergency mode, while CAVs 5 and 6 enter the control zone a few seconds later and immediately transitioned into emergency mode, lowering their speeds to 4 m/s. Notably, CAV 2 and 3, which were closest to the pedestrian, brake harder triggering the associated certificates while CAV 2 came even to a full stop unlike in Scenario 1 which lacked a full stop. This behavior could be attributed to either the conservativeness of the unsafe set or the pedestrian's trajectory. The safety between the CAVs and the pedestrian is verified in Fig. 7b. Fig. 7c validates the safety among CAVs. It shows both the minimum rear-end distance among all vehicles and the minimum relative distance from shared conflict points during and after the critical event. This demonstrates that the replanning mechanism effectively generates trajectories that enable all CAVs to safely navigate the intersection. Note that as it is depicted in Fig. 9a in this scenario, we plotted different ellipses around the pedestrian, each corresponding to a different CAV, reflecting varying levels of conservativeness among the CAVs.

We have developed a website for the paper, where we present videos from MATLAB and RoadRunner that can help visualize our results. The website can be accessed by the following link: https://sites.google.com/cornell.edu/pedestrianavoidance.

## 6 Concluding remarks

In this paper, we proposed a framework for signal-free intersections operated by CAVs, accounting for the presence of unexpected pedestrians. Initially, we defined the trajectories of the CAVs based on optimal control, addressing corresponding constraints either by identifying an unconstrained trajectory or by applying CBFs. Next, we relaxed the assumption presented in Sabouni et al. (2024), which considers a zero standstill distance between CAVs. We then introduced our approach for collision avoidance between CAVs

![](https://cdn.mathpix.com/cropped/1ae78957-d40f-4a66-ba3c-3736eb1c0db2-13.jpg?height=403&width=1747&top_left_y=174&top_left_x=145)
Fig. 5. Maneuver of CAV for pedestrian avoidance in Scenario 1.

![](https://cdn.mathpix.com/cropped/1ae78957-d40f-4a66-ba3c-3736eb1c0db2-13.jpg?height=475&width=1756&top_left_y=663&top_left_x=143)
Fig. 6. Verification of safety between CAVs and Pedestrian in Scenario 1

![](https://cdn.mathpix.com/cropped/1ae78957-d40f-4a66-ba3c-3736eb1c0db2-13.jpg?height=502&width=1767&top_left_y=1204&top_left_x=138)
Fig. 7. Verification of safety between CAVs and Pedestrian in Scenario 2.

![](https://cdn.mathpix.com/cropped/1ae78957-d40f-4a66-ba3c-3736eb1c0db2-13.jpg?height=376&width=839&top_left_y=1803&top_left_x=143)
Fig. 8. Trajectory of critical vehicle and steering input in Scenario 1.

and pedestrians, using certificates that account for acceleration and steering angle. We also proposed a replanning mechanism that generates safe trajectories for all CAVs within the control zone. Our simulation results validated our approach, demonstrating two scenarios where CAVs successfully used both deceleration and steering to avoid a collision. Moreover, we verified that our replanning mechanism consistently returned safe trajectories for all the CAVs. Ongoing work focuses on exploring the feasibility challenges and limits posed by our approach, as well as the inclusion of HDVs.

## Acknowledgments

The authors would like to thank Craig Buhr and Xia Meng, MathWorks' employes, for their help in conceptualizing this paper and for contributing to the simulation-results section, including the accompanying RoadRunner video.

## References

A. D. Ames, X. Xu, J. W. Grizzle, and P. Tabuada. Control barrier function based quadratic programs for safety critical systems. IEEE Transactions on Automatic Control, 62(8):3861-3876, 2016.
A. D. Ames, S. Coogan, M. Egerstedt, G. Notomista, K. Sreenath, and P. Tabuada. Control barrier functions: Theory and applications. In 2019 18th European control conference (ECC), pages 3420-3431. IEEE, 2019.
A. Bajcsy, S. Bansal, E. Ratner, C. J. Tomlin, and A. D. Dragan. A robust control framework for human motion prediction. IEEE Robotics and Automation Letters, 6(1): 24-31, 2020.
H. Bang, B. Chalaki, and A. A. Malikopoulos. Combined Optimal Routing and Coordination of Connected and Automated Vehicles. IEEE Control Systems Letters, 6:2749-2754, 2022. doi: 10.1109/LCSYS.2022.3176594.
B. Chalaki and A. A. Malikopoulos. A barrier-certified optimal coordination framework for connected and automated vehicles. In Proceedings of the 61th IEEE Conference on Decision and Control (CDC), pages 2264-2269, 2022a.
B. Chalaki and A. A. Malikopoulos. A priority-aware replanning and resequencing framework for coordination of connected and automated vehicles. IEEE Control Systems Letters, 6:1772-1777, 2022b. doi: 10.1109/LCSYS.2021. 3133416.
B. Chalaki and A. A. Malikopoulos. Robust learning-based trajectory planning for emerging mobility systems. In 2022 American Control Conference (ACC), pages 2154-2159, 2022c.
B. Chalaki, L. E. Beaver, A. M. I. Mahbub, H. Bang, and A. A. Malikopoulos. A research and educational robotic testbed for real-time control of emerging mobility systems: From theory to scaled experiments. IEEE Control Systems, 42(6):20-34, 2022.
E. Coelingh, A. Eidehall, and M. Bengtsson. Collision warning with full auto brake and pedestrian detection-a practical example of automatic emergency braking. In 13th International IEEE Conference on Intelligent Transportation Systems, pages 155-160. IEEE, 2010.
A. H. Eichelberger and A. T. McCartt. Toyota drivers' experiences with dynamic radar cruise control, pre-collision system, and lane-keeping assist. Journal of safety research, 56:67-73, 2016.
N. P. Farazi, T. Ahamed, L. Barua, and B. Zou. Deep reinforcement learning and transportation research: A comprehensive review. arXiv preprint arXiv:2010.06187, 2020.
S. Gong and L. Du. Cooperative platoon control for a mixed traffic flow including human drive vehicles and connected and autonomous vehicles. Transportation research part B: methodological, 116:25-61, 2018.
M. M. Hamed. Analysis of pedestrians' behavior at pedestrian crossings. Safety science, 38(1):63-82, 2001.
Y. He, B. Ciuffo, Q. Zhou, M. Makridis, K. Mattas, J. Li, Z. Li, F. Yan, and H. Xu. Adaptive cruise control strategies implemented on experimental vehicles: A review. IFAC-PapersOnLine, 52(5):21-27, 2019.
Y.-H. J. Hsu, S. M. Laws, and J. C. Gerdes. Estimation of tire slip angle and friction limits using steering torque. IEEE Transactions on Control Systems Technology, 18(4): 896-907, 2009.
M. Kamargianni, W. Li, M. Matyas, and A. Schäfer. A critical review of new mobility services for urban transport. Transportation Research Procedia, 14:3294-3303, 2016.
I. Karafyllis, D. Theodosis, and M. Papageorgiou. Lyapunovbased two-dimensional cruise control of autonomous vehicles on lane-free roads. Automatica, 145:110517, 2022.
M. F. Keskin, B. Peng, B. Kulcsar, and H. Wymeersch. Altruistic control of connected automated vehicles in mixed-autonomy multi-lane highway traffic. IFAC-PapersOnLine, 53(2):14966-14971, 2020.
H. Khalil. Nonlinear systems. 1992.
V.-A. Le, B. Chalaki, F. N. Tzortzoglou, and A. A. Malikopoulos. Stochastic time-optimal trajectory planning for connected and automated vehicles in mixed-traffic merging scenarios. IEEE Transactions on Control Systems Technology, 2024.
A. A. Malikopoulos, C. G. Cassandras, and Y. Zhang. A decentralized energy-optimal control framework for connected automated vehicles at signal-free intersections. Automatica, 93:244-256, 2018.
A. A. Malikopoulos, L. E. Beaver, and I. V. Chremos. Optimal time trajectory and coordination for connected and automated vehicles. Automatica, 125(109469), 2021.
National Center for Statistics and Analysis. Traffic safety facts 2022 data: Pedestrians. Technical Report DOT HS 813 590, National Highway Traffic Safety Administration, July 2024. URL https://crashstats.nhtsa.dot.gov/Api/Public/ViewPublication/813590.
T. Niels, N. Mitrovic, N. Dobrota, K. Bogenberger, A. Stevanovic, and R. Bertini. Simulation-based evaluation of a new integrated intersection control scheme for connected automated vehicles and pedestrians. Transportation research record, 2674(11):779-793, 2020.
T. Niels, K. Bogenberger, M. Papageorgiou, and I. Papamichail. Optimization-based intersection control for connected automated vehicles and pedestrians. Transportation research record, 2678(2):135-152, 2024.
H. Razali, T. Mordan, and A. Alahi. Pedestrian intention prediction: A convolutional bottom-up multi-task approach. Transportation research part C: emerging technologies, 130:103259, 2021.
E. Sabouni, C. G. Cassandras, W. Xiao, and N. Meskin. Optimal control of connected automated vehicles with event/self-triggered control barrier functions. Automatica, 162:111530, 2024.
M. Schratter, M. Hartmann, and D. Watzenig. Pedestrian collision avoidance system for autonomous vehicles. SAE International Journal of Connected and Automated Vehicles, 2(12-02-04-0021):279-293, 2019.
A. Singh and U. Suddamalla. Multi-input fusion for practical pedestrian intention prediction. In Proceedings of the IEEE/CVF International Conference on Computer Vision, pages 2304-2311, 2021.
R. Tachet, P. Santi, S. Sobolevsky, L. I. Reyes-Castro, E. Frazzoli, D. Helbing, and C. Ratti. Revisiting street intersections using slot-based systems. PloS one, 11(3): e0149607, 2016.
F. N. Tzortzoglou, L. E. Beaver, and A. A. Malikopoulos. A feasibility analysis at signal-free intersections. IEEE Control Systems Letters, pages 1-1, 2024. doi: 10.1109/ LCSYS.2024.3410629.
Y. Wang, W.-L. Chao, D. Garg, B. Hariharan, M. Campbell, and K. Q. Weinberger. Pseudo-lidar from visual depth estimation: Bridging the gap in 3d object detection for autonomous driving. In Proceedings of the IEEE/CVF con-

ference on computer vision and pattern recognition, pages 8445-8453, 2019.
J. Wu and X. Qu. Intersection control with connected and automated vehicles: A review. Journal of intelligent and connected vehicles, 5(3):260-269, 2022.
W. Xiao, C. G. Cassandras, and C. A. Belta. Bridging the gap between optimal trajectory planning and safetycritical control with applications to autonomous vehicles. Automatica, 129:109592, 2021.
W. Xiao, C. G. Cassandras, C. A. Belta, and D. Rus. Control barrier functions for systems with multiple control inputs. In 2022 American Control Conference (ACC), pages 2221-2226. Ieee, 2022.
H. Xu, W. Xiao, C. G. Cassandras, Y. Zhang, and L. Li. A general framework for decentralized safe optimal control of connected and automated vehicles in multi-lane signal-free intersections. IEEE Transactions on Intelligent Transportation Systems, 23(10):17382-17396, 2022.
Y. Zhang and C. G. Cassandras. Decentralized optimal control of connected automated vehicles at signal-free intersections including comfort-constrained turns and safety guarantees. Automatica, 109:108563, 2019.
L. Zhao and A. A. Malikopoulos. Enhanced mobility with connectivity and automation: A review of shared autonomous vehicle systems. IEEE ITS Magazine, 14(1): 87-102, 2020.
M. Zhou, Y. Yu, and X. Qu. Development of an efficient driving strategy for connected and automated vehicles at signalized intersections: A reinforcement learning approach. IEEE Transactions on Intelligent Transportation Systems, 21(1):433-443, 2019.

Filippos N. Tzortzoglou (Student
![](https://cdn.mathpix.com/cropped/1ae78957-d40f-4a66-ba3c-3736eb1c0db2-15.jpg?height=317&width=235&top_left_y=1330&top_left_x=149)
Member, IEEE) received the Diploma with an integrated M.S. degree in production engineering and management from the Technical University of Crete, Chania, Greece, in 2022. He is currently pursuing the Ph.D. degree with the Civil and Environmental Engineering Department, Cornell University, Ithaca, NY, USA. In 2022, he joined the Mechanical Engineering Department, University of Delaware, Newark, DE, USA, as a Research and Teaching Assistant. Also, in 2024, he joined MathWorks, Natick, MA, USA, as a Research Intern. His research interests lie in the area of automatic control, with applications in transportation and autonomous vehicles. Mr. Tzortzoglou has received several fellowships from foundations across the USA and the National Research Foundation.

Andreas A. Malikopoulos
![](https://cdn.mathpix.com/cropped/1ae78957-d40f-4a66-ba3c-3736eb1c0db2-15.jpg?height=346&width=265&top_left_y=1991&top_left_x=147)
(S'06-M'09-SM'17) received a Diploma in mechanical engineering from the National Technical University of Athens (NTUA), Greece, in 2000. He received M.S. and Ph.D. degrees in mechanical engineering at the University of Michigan, Ann Arbor, Michigan, USA, in 2004 and 2008, respectively. He is a professor at the School of Civil and Environmental Engineering at Cornell University and the director of the Information and Decision Science (IDS) Laboratory. Prior to these appointments, he was the Terri Connor Kelly and John Kelly Career Development Professor in the Department of Mechanical Engineering (2017-2023) and the founding Director of the Sociotechnical Systems Center (2019-2023) at the University of Delaware (UD). Before he joined UD, he was the Alvin M. Weinberg Fellow (2010-2017) in the Energy \& Transportation Science Division at Oak Ridge National Laboratory (ORNL), the Deputy Director of the Urban Dynamics Institute (2014-2017) at ORNL, and a Senior Researcher in General Motors Global Research \& Development (2008-2010). His research spans several fields, including analysis, optimization, and control of cyber-physical systems (CPS); decentralized stochastic systems; stochastic scheduling and resource allocation; and learning in complex systems. His research aims to develop theories and data-driven system approaches at the intersection of learning and control for making CPS able to realize their optimal operation while interacting with their environment. He has been an Associate Editor of the IEEE Transactions on Intelligent Vehicles and IEEE Transactions on Intelligent Transportation Systems from 2017 through 2020. He is currently an Associate Editor of *Automatica* and *IEEE Transactions on Automatic Control*, and a Senior Editor of *IEEE Transactions on Intelligent Transportation Systems*. He is a member of SIAM, AAAS, and a Fellow of the ASME.


[^0]:    ${ }^{\star}$ This research was supported in part by NSF under Grants CNS-2401007, CMMI-2348381, IIS-2415478, and in part by MathWorks.

    Email addresses: ft253@cornell.edu (Filippos N. Tzortzoglou), amaliko@cornell.edu (Andreas A. Malikopoulos).

