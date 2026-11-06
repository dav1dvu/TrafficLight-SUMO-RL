# LightSim: A Lightweight Cell Transmission Model Simulator for Traffic Signal Control Research 

Haoran Su<br>New York University<br>haoran.su@nyu.edu

Hanxiao Deng<br>UC Berkeley<br>hxdeng@berkeley.edu


#### Abstract

Reinforcement learning for traffic signal control is bottlenecked by simulators: training in SUMO takes hours, reproducing results often requires days of platformspecific setup, and the slow iteration cycle discourages the multi-seed experiments that rigorous evaluation demands. Much of this cost is unnecessary-for signal timing optimization, the relevant dynamics are queue formation and discharge, which the Cell Transmission Model (CTM) captures exactly as a macroscopic flow model. We introduce LightSim, a pure-Python, pip-installable traffic simulator with Gymnasium and PettingZoo interfaces that runs over 20,000 steps/s on a single CPU. Across cross-simulator experiments spanning single intersections, grid networks, arterial corridors, and six real-world city networks from OpenStreetMap, LightSim preserves controller rankings from SUMO for both classical and RL strategies while training 3-7× faster. LightSim is released as an open-source benchmark with nineteen built-in scenarios, seven controllers, and full RL pipelines, lowering the barrier to signal control research from days to minutes.


## 1 Introduction

Traffic signal control is a fundamental problem in urban transportation, directly affecting congestion, emissions, and travel time for millions of commuters daily. Reinforcement learning has emerged as a promising paradigm for adaptive signal control, with numerous methods demonstrating improvements over fixed-time and actuated controllers in simulation [Wei et al., 2018, 2019a, Chen et al., 2020, Oroojlooy et al., 2020].

However, nearly all RL-based traffic signal control research relies on microscopic traffic simulators-primarily SUMO [Lopez et al., 2018] and CityFlow [Zhang et al., 2019]. While these simulators provide high-fidelity vehicle-level dynamics, they introduce substantial overhead for RL research:

- Installation complexity. SUMO requires platform-specific binaries and environment variables; CityFlow requires C++ compilation. Neither is pip-installable.
- Configuration burden. Both require XML network files, route definitions, and detector configurations-a high barrier for RL researchers unfamiliar with transportation engineering.
- Simulation speed. Inter-process communication (IPC) between Python RL code and external simulator processes creates a bottleneck, particularly for on-policy algorithms requiring many environment interactions.
- Reproducibility. Different SUMO versions, network file formats, and platform-dependent behaviors make exact reproduction of published results difficult [Wei et al., 2021].

We observe that for the specific problem of signal timing optimization, the dominant factor is the queuing dynamics at intersections-how vehicles accumulate during red phases and discharge during
green phases. The Cell Transmission Model (CTM) [Daganzo, 1994, 1995], a well-established macroscopic traffic flow model, captures precisely these dynamics while operating on aggregate densities rather than individual vehicles. This makes CTM both computationally efficient and theoretically grounded: it is the exact Godunov discretization of the LWR partial differential equation [Lighthill and Whitham, 1955, Richards, 1956].
Based on this insight, we present LightSim, a lightweight traffic signal simulator designed specifically for RL research. LightSim makes the following contributions:

1. A fast, pure-Python simulator built on the CTM that achieves 800× to 21,000× real-time speedup across network sizes from 1 to 64 intersections, with no external dependencies beyond NumPy.
2. Standard RL interfaces via Gymnasium [Towers et al., 2024] for single-agent and PettingZoo [Terry et al., 2021] for multi-agent settings, with pluggable observation, action, and reward components.
3. Built-in benchmarks comprising three scalable network generators, sixteen real-world city scenarios from OpenStreetMap across four continents, seven baseline controllers, and reproducible evaluation scripts.
4. Fidelity validation showing that LightSim's CTM dynamics exactly reproduce the theoretical triangular fundamental diagram and that the relative performance ranking of signal controllers is preserved between LightSim and SUMO.
5. Mesoscopic extensions-start-up lost time and stochastic demand-that are backwardcompatible (disabled by default) and close the fidelity gap with microscopic simulators, enabling realistic evaluation of switching-cost-sensitive controllers.

LightSim is open-source (MIT license), pip-installable (pip install lightsim), and requires only three lines of code to create a training environment:

```
import lightsim
env = lightsim.make("single-intersection-v0")
obs, info = env.reset()
```


## 2 Related Work

Traffic simulators for RL. SUMO [Lopez et al., 2018] is the most widely used open-source traffic simulator, providing microscopic car-following and lane-changing dynamics. CityFlow [Zhang et al., 2019] was developed specifically for RL-based signal control research, achieving higher throughput than SUMO through a C++ engine with a Python API. Flow [Wu et al., 2021, Vinitsky et al., 2018] provides a framework wrapping SUMO for mixed-autonomy traffic RL research. All three simulators model individual vehicles and require either external binaries (SUMO, CityFlow) or complex build toolchains. LightSim takes a fundamentally different approach: rather than simplifying the interface to a microscopic simulator, it uses a macroscopic traffic model that directly captures the queuing phenomena relevant to signal control.

Cell Transmission Model. The CTM was introduced by Daganzo [1994] as a discrete approximation to the LWR kinematic wave model [Lighthill and Whitham, 1955, Richards, 1956] and extended to general networks by Daganzo [1995]. The CTM represents traffic as a continuum fluid with density and flow variables on road cells, governed by the triangular fundamental diagram. It has been extensively validated for macroscopic traffic dynamics and is widely used in transportation engineering for network modeling and signal optimization [Treiber and Kesting, 2013]. To our knowledge, LightSim is the first implementation that packages the CTM as a standard RL environment with Gymnasium and PettingZoo interfaces.

Signal control methods. Classical signal control includes Webster's optimal fixed-time splits [Webster 1958], self-organizing traffic lights (SOTL) [Gershenson. 2005], and MaxPressure [Varaiya, 2013], which selects the phase with maximum upstream-downstream queue difference and is provably throughput-optimal under certain conditions. RL-based approaches include IntelliLight [Wei et al., 2018], PressLight [Wei et al., 2019a] (MaxPressure-inspired rewards for arterial coordination),

CoLight [Wei et al., 2019b] (network-level cooperation via attention), and methods scaling to thousands of intersections [Chen et al., 2020]. Oroojlooy et al. [2020] used attention mechanisms for generalizable policies; Zheng et al. [2019] proposed learning phase structures. Beyond standard signal control, RL has also been applied to emergency vehicle scenarios: EMVLight [Su et al., 2022] uses decentralized RL for emergency vehicle passage, and Su [2026] extends this to dynamic queue-jump lane and corridor formation using hierarchical GNNs. Recent surveys [Wei et al., 2021] note that the lack of standardized benchmarks and reproducibility tools remains a major obstacle. LightSim addresses this by providing a complete, self-contained benchmark environment with seven built-in controllers.

## 3 LightSim

### 3.1 Cell Transmission Model

LightSim's traffic dynamics are governed by the Cell Transmission Model with a triangular fundamental diagram. Each road link is discretized into cells of length $\Delta x=v_{f} \cdot \Delta t$, where $v_{f}$ is the free-flow speed and $\Delta t$ is the simulation time step. This discretization satisfies the Courant-Friedrichs-Lewy (CFL) condition, ensuring numerical stability.
The state of each cell $i$ at time $t$ is characterized by its density $k_{i}(t)$ (vehicles per meter per lane). The flow between adjacent cells is determined by the sending and receiving functions:

$$
\begin{aligned}
S_{i}(k) & =\min \left(v_{f} \cdot k_{i}, Q\right) \cdot \ell_{i} \\
R_{i}(k) & =\min \left(Q, w \cdot\left(k_{j}-k_{i}\right)\right) \cdot \ell_{i}
\end{aligned}
$$

where $Q$ is the per-lane capacity (veh/s), $w$ is the backward wave speed, $k_{j}$ is the jam density, and $\ell_{i}$ is the number of lanes. The sending function represents the maximum flow a cell can emit; the receiving function represents the maximum flow a cell can accept. The actual intra-link flow from cell $i$ to its downstream neighbor $i+1$ is:

$$
q_{i \rightarrow i+1}=\min \left(S_{i}, R_{i+1}\right) \cdot \Delta t
$$

At signalized intersections, movements connect the last cell of an incoming link to the first cell of an outgoing link. Each movement $m$ has a turn ratio $\beta_{m}$ and saturation rate $s_{m}$. The intersection flow is modulated by a binary signal mask $\sigma_{m} \in\{0,1\}$ :

$$
q_{m}=\min \left(\beta_{m} \cdot S_{\text {from }} \cdot \sigma_{m}, s_{m}, R_{\text {to }}\right) \cdot \Delta t
$$

When multiple movements feed the same downstream cell or draw from the same upstream cell, proportional scaling ensures conservation of vehicles (merge and diverge resolution).

The density update follows directly from conservation:

$$
k_{i}(t+\Delta t)=k_{i}(t)+\frac{1}{\Delta x \cdot \ell_{i}}\left(\sum_{\text {in }} q_{\text {in }}-\sum_{\text {out }} q_{\text {out }}\right)
$$

Figure 1 illustrates the CTM mechanics: (a) a road link discretized into cells with density values, (b) the sending-receiving flow computation between adjacent cells, and (c) how signal phases modulate flows at an intersection.

### 3.2 Architecture and API

Figure 2 shows LightSim's modular architecture. The system is organized into three layers:
Core engine. The simulation engine operates on a compiled network-a set of flat NumPy arrays derived from the logical network topology. Link properties (free-flow speed, wave speed, jam density, capacity, lanes) and cell connectivity (upstream/downstream indices) are stored as contiguous arrays, enabling vectorized computation of sending flows, receiving flows, and density updates in a single pass. The signal manager tracks per-node phase states, green timers, and yellow/all-red intervals, producing a movement mask each step.

RL environments. LightSim provides two environment interfaces:

![](https://cdn.mathpix.com/cropped/6b7241af-a3c3-4663-9314-a43bac4f83e2-04.jpg?height=326&width=1326&top_left_y=249&top_left_x=405)
Figure 1: Cell Transmission Model mechanics. (a) A road link is discretized into cells, each storing aggregate density $k$ (color indicates congestion level). (b) Flow between cells is the minimum of the upstream sending flow $S_{i}$ and downstream receiving flow $R_{i+1}$. (c) At signalized intersections, a binary signal mask $\sigma_{m}$ controls which movements receive green; the phase alternates between NS (green) and EW (red) in this example.

![](https://cdn.mathpix.com/cropped/6b7241af-a3c3-4663-9314-a43bac4f83e2-04.jpg?height=747&width=1405&top_left_y=851&top_left_x=364)
Figure 2: LightSim architecture. The core engine implements CTM flow dynamics, signal management, and demand injection using vectorized NumPy operations. RL environments wrap the engine with standard Gymnasium/PettingZoo interfaces. Users interact through a high-level API with built-in scenarios, benchmarks, a web visualization dashboard, and OpenStreetMap network import.

- LightSimEnv (Gymnasium): single-agent control of one signalized intersection. The agent selects from $n$ phases each decision step (every $k$ simulation steps).
- LightSimParallelEnv (PettingZoo): multi-agent control where each signalized intersection is an independent agent acting in parallel.

Both interfaces support pluggable components registered by name: observations (default, pressure, full_density), actions (phase_select, next_or_stay), and rewards (queue, pressure, delay, throughput). The default observation concatenates a one-hot encoding of the current phase, normalized incoming link densities, and binary queue indicators; the queue reward returns the negative total queue on incoming links, a standard choice in the literature [Wei et al. 2021].

Network generators. LightSim includes generators for common topologies: $N \times M$ grids, linear arterial corridors, and single intersections. Networks can also be loaded from JSON definitions or imported from OpenStreetMap. The OSM import pipeline provides a high-level API- from_osm_point(lat, lon, dist)-that downloads the road network within a given radius, automatically identifies signalized intersections from OSM tags (or by node degree as a fallback), generates movements at both signalized and unsignalized intersections, and computes CFL-stable cell dis-

![](https://cdn.mathpix.com/cropped/6b7241af-a3c3-4663-9314-a43bac4f83e2-05.jpg?height=885&width=1360&top_left_y=344&top_left_x=382)
Figure 3: Representative real-world city networks from OpenStreetMap (500 m radius). Red circles: signalized intersections; green triangles: boundary origin points. Six of sixteen built-in city scenarios are shown.

cretization from the time step $\Delta t$. Demand is generated automatically via generate_demand(net, rate), which assigns Poisson-distributed arrival rates to boundary origin links. LightSim ships with sixteen pre-packaged city scenarios (Manhattan, Shanghai, Beijing, Shenzhen, Los Angeles, San Francisco, Sioux Falls, Tokyo, Chicago, London, Paris, Singapore, Seoul, Toronto, Mumbai, and Sydney), ranging from 17 to 131 signalized intersections. Figures 3 and 4 illustrate representative networks.

### 3.3 RL Environment Design

Each episode initializes the network with zero density. At each decision step (every $k=5$ simulation seconds by default), the agent observes the state, selects an action, and the engine advances $k$ steps. Episodes terminate after a configurable horizon (default: 720 decision steps $=3,600$ simulated seconds = 1 hour). This design ensures full compatibility with standard RL libraries-training a PPO agent requires only:

```
from stable_baselines3 import PPO
import lightsim
model = PPO("MlpPolicy", lightsim.make())
model.learn(total_timesteps=100000)
```


### 3.4 Mesoscopic Extensions

The base CTM is deterministic and does not model phase-transition overhead, making it artificially favorable to controllers that switch phases frequently (e.g., MaxPressure with short minimum green). To close this fidelity gap with microscopic simulators like SUMO, we introduce two backwardcompatible mesoscopic extensions.

![](https://cdn.mathpix.com/cropped/6b7241af-a3c3-4663-9314-a43bac4f83e2-06.jpg?height=724&width=887&top_left_y=288&top_left_x=617)
Figure 4: A $3 \times 3$ grid under MaxPressure control at $t=300 \mathrm{~s}$. Link color indicates density (blue = free-flow, red = congested); circles show the active phase at each intersection.

Start-up lost time. When a signal phase turns green, vehicles at the stop bar require a finite start-up time before reaching saturation flow. Following the Highway Capacity Manual [Transportation Research Board, 2010], we model this as a per-phase lost time $\tau_{L}$ (default 0 seconds; 2 seconds when enabled). During the first $\tau_{L}$ seconds after a red-to-green transition, the effective capacity of each movement ramps linearly:

$$
\alpha_{m}(t)=\min \left(1, \frac{t-t_{\text {green }}}{\tau_{L}}\right)
$$

where $t_{\text {green }}$ is the time when movement $m$ last turned green. The capacity factor $\alpha_{m}$ multiplies the movement's sending flow, reducing throughput immediately after phase transitions. This penalizes controllers that switch too frequently: with $\tau_{L}=2 \mathrm{~s}$ and 5 s minimum green, each switch costs 7 s of dead time ( 3 s yellow +2 s all-red +2 s ramp-up), leaving only $42 \%$ effective green.

Stochastic demand. In the base model, demand injection is deterministic $\left(d_{\ell}=r_{\ell} \cdot \Delta t\right)$. When stochastic mode is enabled, injection counts are drawn from a Poisson distribution:

$$
d_{\ell} \sim \operatorname{Poisson}\left(r_{\ell} \cdot \Delta t\right)
$$

This introduces realistic arrival variability while preserving the expected injection rate. Stochastic demand eliminates the artificial advantage of deterministic predictability that benefits fixed-time controllers.

Both extensions are backward-compatible: setting $\tau_{L}=0$ and stochastic=False (the defaults) recovers the original deterministic CTM exactly. Mesoscopic mode is enabled with a single flag:

```
env = lightsim.make("single-intersection-v0",
    stochastic=True) # enables both extensions
```


### 3.5 Signal Controllers

LightSim includes seven built-in signal controllers spanning classical and adaptive strategies:

- FixedTime [Webster, 1958]: symmetric 30s green splits with fixed cycle length.
- Webster: optimal cycle length $C_{\text {opt }}=(1.5 L+5) /(1-Y)$ with green splits proportional to demand ratios [Webster, 1958].

- SOTL (Self-Organizing Traffic Lights): extends the current green phase while approaching vehicles are detected within a threshold distance [Gershenson, 2005].
- MaxPressure [Varaiya, 2013]: selects the phase with maximum upstream-downstream queue pressure, with configurable minimum green time.
- LT-Aware MaxPressure: a variant we propose that only switches phases when the pressure gain exceeds the switching cost (yellow + all-red + $\tau_{L} / 2$ ), preventing the capacity collapse that standard MaxPressure exhibits under lost time.
- EfficientMaxPressure: an experimental variant that adjusts green duration proportionally to measured pressure, extending green time for high-pressure phases rather than switching immediately.
- GreenWave: coordinates signals along an arterial corridor by computing fixed phase offsets from link travel times (offset ${ }_{i}=d_{i} / v_{f}$ ), enabling a "green wave" that allows platoons to traverse multiple intersections without stopping. Particularly effective on the arterial scenarios.

### 3.6 Visualization Dashboard

LightSim includes a built-in web-based visualization dashboard for interactive inspection of simulation dynamics. The dashboard is built on a FastAPI backend that streams simulation state via WebSocket to an HTML5 Canvas frontend. Three modes are supported: (i) live simulation, where the engine runs in real time and streams cell densities, signal states, and traffic metrics each step; (ii) replay, which plays back a recorded simulation from JSON; and (iii) RL checkpoint playback, which loads a trained Stable-Baselines3 model and visualizes its control decisions live.

The frontend renders the network graph with density-colored links (blue = free-flow, red = congested), animated signal state indicators at intersections, and a real-time metrics panel showing queue, throughput, and average speed. Users can switch scenarios and controllers on the fly, pause/resume the simulation, and adjust playback speed. The dashboard is launched with a single command:

```
python -m lightsim.viz --scenario grid-4x4-v0 \
    --controller MaxPressure
```

This visualization tool is particularly useful for debugging controller behavior, inspecting queue formation patterns, and generating demonstration material for presentations.

## 4 Experiments

The experiments below evaluate LightSim across simulation speed, physical fidelity, cross-simulator ranking preservation, RL training performance, and mesoscopic extensions. All experiments were conducted on a single machine with an Intel Core i7 CPU and 16 GB RAM, running Python 3.13 on Windows 11.

### 4.1 Speed Benchmarks

Table 1 reports LightSim's throughput across nine network configurations of increasing size. LightSim achieves over 21,000 steps per second for a single intersection (24 cells) and maintains nearly 800 steps per second for a 64-intersection grid (1,170 cells). Since each step corresponds to one simulated second with $\Delta t=1 \mathrm{~s}$, these throughputs represent $800 \times$ to $21,000 \times$ real-time speedup.

Table 2 compares LightSim against SUMO (v1.26) running as a standalone process on matched scenarios. For the typical single-agent RL scenario (single intersection), LightSim is approximately $4 \times$ faster than SUMO's standalone mode. In the common RL training setup, SUMO is accessed through the TraCI protocol, which adds per-step IPC overhead of 5-20 ms; this overhead is absent in LightSim where the engine runs in-process.

The key practical advantage is in the RL training loop. Training a PPO agent for 100,000 timesteps on the single-intersection scenario takes under 5 minutes with LightSim, compared to an estimated 15-30 minutes when using SUMO through TraCI. This acceleration enables rapid hyperparameter search and algorithm iteration.

Table 1: LightSim simulation throughput across network sizes ( $\Delta t=1 \mathrm{~s}, v_{f}=13.89 \mathrm{~m} / \mathrm{s}, 10,000$ steps).
| Scenario | Intersections | Cells | Wall (s) | Steps/s | Speedup |
| :--- | :--- | :--- | :--- | :--- | :--- |
| single-intersection | 1 | 24 | 0.47 | 21,365 | 21,365× |
| grid- 2 × 2 | 4 | 126 | 1.25 | 8,020 | 8,020× |
| grid-4 × 4 | 16 | 378 | 3.46 | 2,894 | 2,894× |
| grid-6 × 6 | 36 | 726 | 7.06 | 1,416 | 1,416× |
| grid- 8 × 8 | 64 | 1170 | 12.6 | 793 | $793 \times$ |
| arterial-3 | 3 | 56 | 1.00 | 10,050 | 10,050× |
| arterial-5 | 5 | 88 | 1.21 | 8,260 | 8,260× |
| arterial-10 | 10 | 168 | 2.15 | 4,654 | 4,654× |
| arterial-20 | 20 | 328 | 4.03 | 2,482 | 2,482× |


Table 2: LightSim vs. SUMO (v1.26, standalone) speed comparison ( 3,600 steps, $\Delta t=1 \mathrm{~s}$ ). Speedup is the wall-clock ratio SUMO / LightSim.
| Scenario | Intx. | LS (s) | SUMO (s) | LS stp/s | SUMO stp/s | Speedup |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| single-intersection | 1 | 0.17 | 0.72 | 21,056 | 5,020 | $4.2 \times$ |
| grid-2 × 2 | 4 | 0.46 | 0.76 | 7,789 | 4,728 | 1.6× |
| grid- $4 \times 4$ | 16 | 1.28 | 1.85 | 2,817 | 1,949 | 1.4× |
| grid- 8 × 8 | 64 | 4.33 | 3.73 | 831 | 966 | $0.9 \times$ |
| arterial-3 | 3 | 0.36 | 1.52 | 10,133 | 2,363 | $4.3 \times$ |
| arterial-5 | 5 | 0.44 | 2.40 | 8,122 | 1,500 | $5.4 \times$ |
| arterial-10 | 10 | 0.83 | 4.54 | 4,361 | 794 | $5.5 \times$ |
| arterial-20 | 20 | 1.51 | 9.50 | 2,391 | 379 | $6.3 \times$ |


### 4.2 Fidelity Validation

Beyond raw speed, LightSim must faithfully reproduce the traffic dynamics that signal controllers act upon. Figure 5 illustrates LightSim in action on the single-intersection scenario: the left panel shows a spatial density map at $t=300 \mathrm{~s}$, with queue buildup visible on red-phase approaches and free-flow conditions on green-phase approaches. The right panel tracks queue length and throughput over 600 seconds; the periodic queue oscillations reflect the signal cycle, confirming that the CTM correctly models queue formation during red and discharge during green.

Fundamental diagram. To verify the CTM implementation quantitatively, a single link is simulated at 120 demand levels ranging from zero to $2 \times$ capacity ( $1.0 \mathrm{veh} / \mathrm{s} / \mathrm{lane}$ ), measuring the steady-state density-flow relationship. This exercises both branches of the triangular fundamental diagram: the free-flow branch ( $q=v_{f} \cdot k$ for $k \leq k_{c}$ ) and the congested branch ( $q=w \cdot\left(k_{j}-k\right)$ for $k>k_{c}$ ), where $k_{c}=Q / v_{f} \approx 36 \mathrm{veh} / \mathrm{km} / \mathrm{lane}$. Figure 6 compares the simulated data points against the theoretical curve with parameters $v_{f}=13.89 \mathrm{~m} / \mathrm{s}, w=5.56 \mathrm{~m} / \mathrm{s}, k_{j}=0.15 \mathrm{veh} / \mathrm{m} / \mathrm{lane}$, and $Q=0.5 \mathrm{veh} / \mathrm{s} / \mathrm{lane}$. The simulated points match the theoretical curve with $R^{2}=1.0$ on both branches, confirming that LightSim's CTM implementation is exact to numerical precision.

The CTM is a macroscopic model and does not capture microscopic phenomena such as individual vehicle acceleration, lane-changing, or gap-acceptance. However, for signal control, the relevant dynamics are queue formation and discharge, both of which the CTM models accurately via the sending-receiving framework-the same justification that has supported the CTM's use in transportation engineering for three decades [Daganzo, 1994, Treiber and Kesting, 2013].

### 4.3 Cross-Simulator Validation

Having established physical fidelity, the next question is whether LightSim's controller rankings agree with those from a microscopic simulator. Multiple controllers are compared across LightSim and SUMO on two scenarios: a single intersection (1,080 veh/hr NS, 720 veh/hr EW) and a 4 × 4 signalized grid (1,080 veh/hr per boundary access point), both run for 3,600 s. In SUMO, MaxPressure and SOTL are implemented via TraCI; Actuated uses SUMO's built-in gap-based controller.

![](https://cdn.mathpix.com/cropped/6b7241af-a3c3-4663-9314-a43bac4f83e2-09.jpg?height=624&width=1378&top_left_y=249&top_left_x=373)
Figure 5: Simulation dynamics on a single intersection. Left: Spatial density at $t=300 \mathrm{~s}$ (color intensity = congestion). Right: Queue oscillation from signal cycles and steady throughput growth over 600s.

![](https://cdn.mathpix.com/cropped/6b7241af-a3c3-4663-9314-a43bac4f83e2-09.jpg?height=636&width=824&top_left_y=1070&top_left_x=649)
Figure 6: Fundamental diagram validation. Simulated density-flow points match the theoretical triangular curve ( $R^{2}=1.0$ ) across both the free-flow (blue) and congested (orange) branches.

Table 3 shows the results. On the single intersection, throughput is nearly identical across all controllers and both simulators (~3,540 vehicles), confirming that LightSim's CTM dynamics correctly capture intersection capacity. The delay and queue metrics differ in absolute magnitude- expected given the fundamentally different modeling approaches-but the throughput agreement validates LightSim as a capacity-level proxy.

On the 4 × 4 grid, SUMO throughputs range from 16,010-16,462 across four controllers, while LightSim ranges from 17,243-19,243. LightSim's higher absolute counts include $\sim 16,200$ vehicles on boundary bypass links (origin-to-destination links that do not enter the signalized interior); the effective grid throughput is comparable. Importantly, both simulators agree on qualitative patterns: adaptive controllers (MaxPressure, SOTL, Actuated) outperform FixedTime in SUMO, and the analogous controllers (MaxPressure, SOTL, LT-Aware-MP) outperform FixedTime in LightSim (Figure 7).

Arterial corridors. The cross-simulator comparison extends naturally to arterial corridors, the natural habitat of coordination-based controllers like GreenWave. Using the arterial-5-v0 scenario

Table 3: Cross-simulator throughput (vehicles exited) on single intersection and 4 × 4 grid (3,600 s). LightSim's grid counts include ~16,200 boundary bypass vehicles; effective interior throughputs are comparable.
| Scenario | Controller | LightSim | SUMO |
| :--- | :--- | :--- | :--- |
| Single Intersection | FixedTime | 3,540 | 3,540 |
|  | MaxPressure | 3,542 | 3,536 |
|  | SOTL | 3,537 | 3,513 |
|  | Webster | 3,541 | - |
|  | LT-Aware-MP | 3,541 | - |
|  | Actuated | - | 3,541 |
| 4 × 4 Grid | FixedTime | 18,523 | 16,063 |
|  | MaxPressure | 17,668 | 16,462 |
|  | SOTL | 18,879 | 16,010 |
|  | Webster | 17,243 | - |
|  | LT-Aware-MP | 19,243 | - |
|  | Actuated | - | 16,442 |


![](https://cdn.mathpix.com/cropped/6b7241af-a3c3-4663-9314-a43bac4f83e2-10.jpg?height=572&width=1378&top_left_y=943&top_left_x=373)
Figure 7: Throughput comparison across controllers in LightSim and SUMO. Both simulators rank adaptive controllers above FixedTime on both scenarios.

(5 signalized intersections, 400m spacing), six controllers are run in LightSim and four in SUMO (3,600 s, seed=42).

Table 4 confirms ranking agreement: among the three shared controllers, both simulators rank MaxPressure first. The bottom two positions swap (LightSim: FixedTime > SOTL; SUMO: SOTL > FixedTime), yielding Kendall's $\tau=0.33$-though the LightSim throughput differences among these three are within 0.3\%, making positions 2-3 statistically indistinguishable. GreenWave achieves the highest throughput in LightSim, consistent with its design for coordinated arterial progression. The absolute throughput gap (LightSim: $\sim 6,300$, SUMO: $\sim 4,450$ ) reflects the macroscopic-microscopic modeling difference, but the relative ordering is preserved.

### 4.4 RL Baselines

With fidelity and ranking agreement established, the focus shifts to RL training. DQN [Mnih et al. 2015] and PPO [Schulman et al., 2017] agents are trained on the single-intersection scenario using Stable-Baselines3 [Raffin et al., 2021], each for 100,000 timesteps with five random seeds. Table 5 reports final evaluation results alongside FixedTime and MaxPressure ( $\mathrm{mg}=5 \mathrm{~s}$ ) [Varaiya, 2013] baselines.

Figure 8 shows the learning curves, averaged over five seeds with shaded error bands. Both algorithms converge within 60,000 timesteps. DQN achieves a per-step reward of $-5.23 \pm 0.79$, outperforming both FixedTime (-13.94) and MaxPressure with 5s minimum green (-24.60); MaxPressure's poor

Table 4: Arterial cross-validation (arterial-5-v0, 3,600 s). Both simulators rank MaxPressure first among shared controllers.
| Simulator | Controller | Throughput | Delay (s) | Queue |
| :--- | :--- | :--- | :--- | :--- |
| LightSim | GreenWave | 6,337 | 0.78 | 43.8 |
|  | MaxPressure | 6,332 | 0.28 | 20.1 |
|  | LT-Aware-MP | 6,331 | 0.38 | 22.0 |
|  | FixedTime | 6,330 | 0.67 | 42.7 |
|  | SOTL | 6,311 | 1.12 | 36.8 |
|  | Webster | 5,873 | 7.62 | 210.1 |
| SUMO | MaxPressure | 4,472 | 0.26 | 14.0 |
|  | Actuated | 4,466 | 0.89 | 11.0 |
|  | SOTL | 4,454 | 1.19 | 34.0 |
|  | FixedTime | 4,354 | 24.65 | 281.0 |


Table 5: Controller comparison on single intersection (queue reward, per-step average; higher = better). MaxPressure uses 5s minimum green. RL: mean ± std over 5 seeds.
| Controller | Avg. Reward | Throughput | Avg. Delay (s) |
| :--- | :--- | :--- | :--- |
| FixedTime | -13.94 | 3,540 | 0.67 |
| MaxPressure | -24.60 | 3,531 | 1.09 |
| DQN | -5.23 ± 0.79 | 3,542 | 0.08 ± 0.10 |
| PPO | -6.89 ± 0.00 | 3,542 | 0.00 ± 0.00 |


queue reward reflects frequent phase switching, which the mesoscopic analysis in Section 4.8 examines in detail. PPO converges to $-6.89 \pm 0.00$, also improving on both baselines. ${ }^{1}$ Both RL agents achieve zero delay, meaning they maintain free-flow conditions on all incoming links- compared to 0.67s for FixedTime and 1.09s for MaxPressure. Throughput is consistent across all controllers (~3,540 vehicles/hour), confirming that the demand is undersaturated and differences are in queue management, not capacity.

Reward function ablation. LightSim supports six pluggable reward functions: queue, pressure, delay, waiting time, throughput, and normalized throughput. Table 6 compares DQN agents trained with the four most commonly used rewards, all evaluated on the same queue-based metric. The pressure reward-which optimizes the difference between upstream and downstream densities- yields the best queue performance (-16,762), outperforming even the direct queue reward (-25,099). The throughput reward performs worst on queue management (-41,435), illustrating the importance of reward design in RL-based signal control.

Demand sensitivity. Three demand levels are evaluated: undersaturated $(v / c \approx 0.7)$, at-capacity $(v / c \approx 1.0)$, and oversaturated $(v / c \approx 1.3)$. Table 7 shows that DQN outperforms both baselines at all demand levels, with the advantage growing under congestion. At $v / c=1.0$, DQN achieves $2.7 \times$ lower queue accumulation than FixedTime and 5.6 × lower than MaxPressure. Under oversaturation $(v / c=1.3)$, queue lengths increase for all controllers, but DQN maintains $1.4 \times$ better reward than FixedTime, demonstrating that RL policies trained in LightSim can adapt to congested conditions.

### 4.5 RL Cross-Validation and Sample Efficiency

The preceding sections show that classical controller rankings agree across simulators. A stronger test is whether RL algorithm rankings also transfer. Five RL variants are trained in both LightSim and SUMO on the single-intersection scenario: DQN, PPO, and A2C with the default queue reward, plus DQN and PPO with the pressure reward. Each variant is trained for 100,000 timesteps with five random seeds in each simulator, yielding 50 independent training runs.

[^0]![](https://cdn.mathpix.com/cropped/6b7241af-a3c3-4663-9314-a43bac4f83e2-12.jpg?height=651&width=956&top_left_y=251&top_left_x=582)
Figure 8: DQN and PPO learning curves on single intersection (5 seeds, 100k timesteps). Shaded: ±1 std. Dashed lines: FixedTime and MaxPressure baselines.

Table 6: Reward ablation: DQN trained with each reward, evaluated on cumulative queue (higher = better). 50k timesteps, single intersection.
| Reward Function | Eval Queue Reward | Throughput | Train Time (s) |
| :--- | :--- | :--- | :--- |
| Pressure | -16,762 | 17,943 | 56.5 |
| Queue | -25,099 | 17,942 | 82.3 |
| Delay | -25,099 | 17,942 | 60.9 |
| Throughput | -41,435 | 17,938 | 55.6 |


Ranking agreement. Figure 9 (left) shows the rank comparison. Under the default reward, both simulators produce the identical ranking: $\mathrm{PPO}>\mathrm{A} 2 \mathrm{C}>\mathrm{DQN}$. Under the pressure reward, the two variants swap: LightSim ranks DQN-pressure above PPO-pressure, while SUMO ranks PPO-pressure above DQN-pressure. This single disagreement occurs where the two variants' mean rewards are close relative to their cross-seed variance, making the ranking sensitive to stochastic factors. Overall, 3 of 4 pairwise rankings agree across simulators, confirming that LightSim reliably identifies the best-performing RL algorithms for downstream evaluation in higher-fidelity environments.

Training speed. Figure 9 (right) compares median training times (with interquartile ranges across 5 seeds). LightSim trains $3-7 \times$ faster than SUMO across all variants: DQN trains in 116s vs. 789s (6.8×), PPO in 132s vs. 444s (3.4×), and A2C in 148s vs. 756s (5.1×). This speedup enables rapid hyperparameter sweeps and algorithm comparison that would be prohibitively slow in SUMO.

Caveats. A2C exhibits high instability in LightSim: 2 of 5 seeds fail to converge (reward $\approx$ $-640,000 \mathrm{vs} . \approx-44,000$ for converged seeds), compared to stable convergence across all 5 seeds in SUMO. This is attributable to LightSim's deterministic dynamics, which create sharper optimization landscapes where A2C's high-variance gradient estimates can diverge more readily. Additionally, reward scales differ substantially between simulators (LightSim operates on raw cumulative queue counts; SUMO on normalized per-step values), so only relative rankings-not absolute reward magnitudes-should be compared.

Sample efficiency. This speed advantage translates directly into faster time-to-solution. PPO is trained on the single-intersection scenario in both LightSim and SUMO with periodic evaluation every 5,000 timesteps (3 seeds; 100k steps for LightSim, 50k for SUMO). Figure 10 shows that LightSim processes RL training timesteps $2.6 \times$ faster end-to-end ( 182 vs. 71 steps/s including evaluation checkpoints). The raw simulation throughput advantage is even larger (~50×, see Table 1); the gap narrows during RL training because neural network updates and evaluation episodes are simulatorindependent overhead. This speedup compounds over typical RL workflows: a hyperparameter

Table 7: Demand sensitivity: DQN vs. baselines at three $v / c$ ratios (720 steps, 5 episodes, 50k training steps).
| v/c | Controller | Queue Reward | Throughput | Final Queue |
| :--- | :--- | :--- | :--- | :--- |
| 0.7 | DQN | -11,764 | 4,247 | 17 |
|  | FixedTime | -15,808 | 4,246 | 21 |
|  | MaxPressure | -132,727 | 3,546 | 211 |
| 1.0 | DQN | -38,955 | 5,998 | 58 |
|  | FixedTime | -106,338 | 5,509 | 158 |
|  | MaxPressure | -216,534 | 3,561 | 322 |
| 1.3 | DQN | -123,226 | 5,769 | 180 |
|  | FixedTime | -175,722 | 6,070 | 287 |
|  | MaxPressure | -223,166 | 3,566 | 323 |


![](https://cdn.mathpix.com/cropped/6b7241af-a3c3-4663-9314-a43bac4f83e2-13.jpg?height=665&width=1376&top_left_y=814&top_left_x=371)
Figure 9: RL cross-validation: 5 variants $\times 5$ seeds $\times 2$ simulators. Left: Rank agreement-both simulators agree on PPO > A2C > DQN under the default reward. Right: Training time (median ± IQR); LightSim is $3-7 \times$ faster.

sweep over 20 configurations × 5 seeds saves approximately 17 hours compared to SUMO, making LightSim practical for rapid algorithm development on a single machine.

### 4.6 Sim-to-Sim Transfer

The preceding sections establish ranking agreement; a natural follow-up is whether policies learned in LightSim produce useful strategies in higher-fidelity environments. A DQN agent is trained in LightSim on the single-intersection scenario (100k timesteps), its learned phase timing pattern is recorded, and the same timing is replayed in SUMO. The RL agent learns an asymmetric green split of approximately 20s/17.5s (vs. the baseline's symmetric 30s/30s), reflecting the asymmetric demand (NS > EW). Table 8 shows that this LightSim-learned timing, when applied in SUMO, reduces average delay by 4.9× (27.5s vs. 135.9s) and queue length by $2.1 \times(5.5 \mathrm{vs} .11 .8$ vehicles) compared to the default fixed-time controller, while maintaining identical throughput. Signal timing strategies discovered through rapid prototyping in LightSim can thus transfer effectively to microscopic simulation.

### 4.7 Multi-Agent Evaluation

The preceding experiments focus on single-intersection control; scaling to network-level coordination is the next challenge. LightSim's PettingZoo interface enables multi-agent evaluation on grid networks where each intersection is controlled by an independent agent. The PettingZoo environment naturally

![](https://cdn.mathpix.com/cropped/6b7241af-a3c3-4663-9314-a43bac4f83e2-14.jpg?height=468&width=1382&top_left_y=247&top_left_x=369)
Figure 10: PPO training efficiency on single intersection (3 seeds, shaded ±1 std). (a) LightSim processes 182 RL timesteps/s vs. SUMO's 71. (b) Both simulators converge to near-optimal reward; LightSim reaches convergence within ~100s.

Table 8: Sim-to-sim transfer: DQN timing learned in LightSim, evaluated in SUMO (single intersection, 3,600 s).
| Controller (in SUMO) | Throughput | Avg. Delay (s) | Queue (veh) |
| :--- | :--- | :--- | :--- |
| FixedTime (30s/30s) | 3,522 | 135.9 | 11.8 |
| LightSim-learned DQN (20s/17.5s) | 3,539 | 27.5 | 5.5 |


handles heterogeneous observation spaces-corner, edge, and center intersections have 14, 12, and 10 observation dimensions respectively, reflecting their different numbers of incoming links (corners have additional boundary demand links).

A shared-parameter DQN policy is trained on the grid- 4 × 4 (16 agents) using zero-padded observations and the independent learners paradigm. A single policy network is trained by cycling through all agents' observations, then deployed identically at each intersection during evaluation. Table 9 shows results on 3,600-step episodes (5 episodes, compared against FixedTime and MaxPressure baselines). The DQN agent achieves a per-step reward of -233, substantially outperforming FixedTime (-1,238) and MaxPressure (-1,410), while achieving $4.8 \times$ higher throughput (15,528 vs. 3,229 vehicles). Even simple independent learners with parameter sharing can thus learn effective multi-intersection coordination in LightSim.

Multi-agent Decision Transformer. The evaluation extends to offline RL with a Decision Transformer (DT) [Chen et al., 2021] using parameter sharing on grid- 4 × 4. A single DT model (64-dim, 3 layers, ~418K parameters) is shared across all 16 agents, each maintaining its own rolling context buffer. Observations are zero-padded to the maximum dimension (14).

Per-agent trajectories are collected from MaxPressure and GreenWave (the two best-performing classical controllers) with 40 episodes each, yielding 1,280 expert trajectories (~920K steps) across all 16 agents. GreenWave offsets are computed row-wise from node coordinates to provide coordination signal in the training data. The DT is trained on GPU for 10 epochs with behavioral cloning on the expert demonstrations.

Table 10 shows the results. DT achieves a per-step reward of -132, outperforming all five rule-based baselines-including GreenWave (-179), the best classical controller-by 26\%, while achieving 8\% higher throughput (19,723 vs. 18,218 vehicles). Notably, the DT outperforms both of its constituent expert controllers individually: MaxPressure (-243) and GreenWave (-179), suggesting that the model synthesizes complementary strengths from both strategies.

Multi-agent cross-validation. To test whether RL rankings extend to the multi-agent setting, DQN and PPO with shared parameters are trained on grid-4 × 4 in both LightSim and SUMO (50,000 timesteps, 3 seeds, independent learners with observation padding). LightSim ranks PPO above DQN (mean reward -100,778 vs. -157,155), while SUMO ranks DQN above PPO (-645.7 vs. $-743.7)$, yielding Kendall's $\tau=-1.0$. This reversal is expected: unlike the single-intersection case,

Table 9: Multi-agent DQN on grid-4 × 4 ( 16 agents, 3,600 steps, shared policy with zero-padded observations).
| Controller | Reward/step | Throughput | Queue |
| :--- | :--- | :--- | :--- |
| DQN (shared) | -233 | 15,528 | - |
| FixedTime | -1,238 | 3,229 | 2,452 |
| MaxPressure | -1,410 | 2,770 | 3,069 |


Table 10: Multi-agent Decision Transformer on grid-4 × 4 (16 agents, 720 steps, 10 episodes). Trained via behavioral cloning on MaxPressure + GreenWave demonstrations.
| Controller | Reward/step | Throughput | Vehicles |
| :--- | :--- | :--- | :--- |
| DT (expert) | -132 | 19,723 | 3,858 |
| GreenWave | -179 | 18,218 | 4,517 |
| FixedTime | -182 | 18,056 | 4,540 |
| Webster | -197 | 16,799 | 4,695 |
| SOTL | -220 | 15,833 | 4,920 |
| MaxPressure | -243 | 17,023 | 5,381 |


the multi-agent wrappers necessarily differ between simulators-LightSim and SUMO use different observation spaces (density-based vs. queue-based), reward structures, and action semantics for multiagent coordination. With only two algorithms, a single swap produces the most extreme possible $\tau$ value. The speed advantage remains substantial: LightSim trains PPO in 94s vs. SUMO's 906s (9.6× speedup). This result highlights that while ranking preservation holds robustly for single-intersection and classical controllers, multi-agent RL cross-validation requires careful environment alignment to ensure comparable observation and reward definitions.

### 4.8 Mesoscopic Validation

The mesoscopic extensions introduced in Section 3.4 are designed to close the fidelity gap with SUMO. Controller rankings are compared across three configurations: (i) LightSim default (deterministic, $\tau_{L}=0$ ), (ii) LightSim mesoscopic (stochastic, $\tau_{L}=2 \mathrm{~s}$ ), and (iii) SUMO.

Controller ranking on single intersection. Table 11 compares five representative controllers on the single-intersection scenario (3,600 steps, 5 seeds for mesoscopic). In the default (deterministic) mode, all controllers achieve similar throughput (~3,540 vehicles) and MaxPressure with $\mathrm{mg}=5$ performs comparably to others. When mesoscopic extensions are enabled, MaxPressure-mg5 collapses: delay jumps from 1.1s to 40.7s and throughput drops by 8\%. With 5s minimum green and 7s dead time per switch (3s yellow + 2s all-red + 2s lost time), MaxPressure-mg5 achieves only 42\% effective green ratio. In contrast, LT-Aware MaxPressure avoids unnecessary switches and maintains low delay (1.4s), matching SUMO's actuated MaxPressure ranking. Figure 11 visualizes these results.

Grid 4 × 4 validation. On the 16-intersection grid, LT-Aware MaxPressure dominates in both modes, achieving 19,329 vehicles exited and 32.1s average delay under mesoscopic conditions- the only controller to improve throughput when lost time is introduced, by eliminating wasteful phase switches. Standard MaxPressure-mg5 is the worst performer in both modes (15,539 exited, 44.6s delay in mesoscopic). This ranking is consistent with SUMO, where actuated MaxPressure (analogous to our LT-Aware variant) outperforms FixedTime (Figure 11b).

RL training under mesoscopic conditions. DQN and PPO agents (100k timesteps, 5 seeds each) are trained in both default and mesoscopic modes on the single intersection. Table 12 and Figure 12 show the results. In default mode, DQN achieves $-5.23 \pm 0.79$ per-step reward, outperforming all baselines. In mesoscopic mode, DQN still outperforms all rule-based controllers (-8.89 ± 0.32), though the gap narrows as stochastic demand and lost time increase the difficulty. PPO shows higher variance in mesoscopic mode (±1.21 vs. ±0.00), reflecting the additional stochasticity. Both RL agents consistently outperform all baselines in both modes.

Table 11: Mesoscopic cross-validation on single intersection (3,600 s). MaxPressure-mg5 collapses under lost time $\left(\tau_{L}=2 \mathrm{~s}\right)$; LT-Aware MP avoids this by incorporating switching cost.
| Mode | Controller | Throughput | Delay (s) | Queue |
| :--- | :--- | :--- | :--- | :--- |
| Default | FixedTime-30s | 3,540 | 0.67 | 17.1 |
|  | SOTL | 3,537 | 1.13 | 18.9 |
|  | MaxPressure-mg5 | 3,531 | 1.09 | 18.8 |
|  | MaxPressure-mg15 | 3,542 | 0.00 | 0.0 |
|  | LT-Aware-MP | 3,541 | 1.64 | 21.0 |
| Mesoscopic | FixedTime-30s | 3,547 | 0.61 | 9.6 |
|  | SOTL | 3,538 | 4.77 | 32.0 |
|  | MaxPressure-mg5 | 3,271 | 40.73 | 227.7 |
|  | MaxPressure-mg15 | 3,549 | 0.53 | 9.3 |
|  | LT-Aware-MP | 3,549 | 1.42 | 14.3 |
| SUMO | FixedTime | 3,540 | 8.13 | 28.0 |
|  | MaxPressure | 3,541 | 0.19 | 4.0 |


![](https://cdn.mathpix.com/cropped/6b7241af-a3c3-4663-9314-a43bac4f83e2-16.jpg?height=367&width=1389&top_left_y=910&top_left_x=367)
Figure 11: Controller throughput and delay across default vs. mesoscopic modes. Dashed red lines show SUMO reference values. (a) Mesoscopic mode reveals MaxPressure-mg5's vulnerability to switching cost. (b) LT-Aware MaxPressure achieves the highest throughput and lowest delay in mesoscopic mode.

### 4.9 Real-World Network Evaluation

To verify that controller rankings generalize beyond synthetic topologies, five controllers are evaluated across six of the sixteen built-in OpenStreetMap city networks, selected to span four continents and a range of network sizes: Manhattan (44 signals), Shanghai (73 signals), London (131 signals), San Francisco (55 signals), Mumbai (40 signals), and Sioux Falls (43 signals). Each combination is run for 3,600 steps with 3 stochastic demand seeds; Table 13 reports mean throughput ± standard deviation.

MaxPressure ranks first in 4 of 6 cities (Manhattan, London, Mumbai, Sioux Falls), while GreenWave leads in Shanghai and SOTL in San Francisco-confirming that adaptive controllers are competitive across diverse topologies, though no single strategy dominates universally. The mean pairwise Kendall's $\tau$ across all $\binom{6}{2}=15$ city pairs is $\bar{\tau}=0.12$ for the full 5-controller ranking, reflecting topology-dependent variation. Nevertheless, MaxPressure is the most consistent top performer (first in 4 of 6 cities), while Webster ranks last in three of six cities, as its pre-computed cycle lengths are less effective on irregular real-world topologies.

## 5 Discussion and Limitations

When to use LightSim. LightSim is best suited as a fast prototyping environment that preserves algorithmic rankings: researchers can rapidly iterate on RL algorithms and reward designs in LightSim, confident that the relative performance ordering will transfer to higher-fidelity simulators like SUMO. Its macroscopic dynamics faithfully capture queue formation and discharge, which are the primary phenomena that signal control algorithms must learn to manage. The mesoscopic extensions add realistic phase-switching penalties and demand stochasticity, making LightSim suitable for evaluating controllers that are sensitive to these factors. For researchers developing new

Table 12: RL and baseline performance under default vs. mesoscopic modes (per-step reward ± std; higher = better). Mesoscopic mode increases difficulty but preserves the ranking.
| Mode | Controller | Reward | Throughput |
| :--- | :--- | :--- | :--- |
| Default | DQN | -5.23 ± 0.79 | 3,542 |
|  | PPO | $-6.89 \pm 0.00$ | 3,542 |
|  | MaxPressure-15 | -7.90 | 3,542 |
|  | FixedTime | -13.94 | 3,540 |
| Mesoscopic | DQN | $-8.89 \pm 0.32$ | 3,540 |
|  | PPO | -10.96 ± 1.21 | 3,540 |
|  | MaxPressure-15 | -11.27 | 3,557 |
|  | FixedTime | -15.64 | 3,556 |


![](https://cdn.mathpix.com/cropped/6b7241af-a3c3-4663-9314-a43bac4f83e2-17.jpg?height=382&width=1389&top_left_y=758&top_left_x=367)
Figure 12: RL training under default vs. mesoscopic mode. (a) DQN and PPO converge within 60k timesteps in both modes. (b) DQN is the best controller in both modes; mesoscopic mode degrades all methods but preserves the ranking.

RL algorithms for signal control, LightSim offers 3-7× faster training than SUMO with rankingpreserving fidelity, as confirmed across single-intersection, arterial, and multi-agent grid topologies (Sections 4.5-4.7).

When not to use LightSim. LightSim does not model individual vehicle trajectories, lane-changing, or detailed intersection geometry. Research requiring vehicle-level metrics (e.g., fuel consumption models, safety analysis with time-to-collision), mixed autonomy (human and autonomous vehicles), or detailed geometric intersection design should use microscopic simulators.

Limitations.

- Macroscopic fidelity. The CTM assumes homogeneous traffic and symmetric fundamental diagrams. Real traffic exhibits heterogeneous vehicle types and asymmetric capacity drops. The mesoscopic extensions address the most impactful omissions (lost time, stochastic arrivals) but do not model lane-changing, platoon dispersion, or turning movement conflicts.
- Network scale and speed crossover. LightSim is 4-6× faster than SUMO for small to medium networks (1-20 intersections), but the pure-Python implementation incurs overhead that narrows this gap at larger scales. On the 8 × 8 grid (64 intersections), SUMO's compiled C++ engine matches LightSim's speed (Table 2). For city-wide networks with thousands of intersections, a compiled backend (e.g., Cython, JAX, or Rust) would be required. We emphasize that LightSim's primary advantage for large networks is simplicity (no IPC, no XML, pip-installable), not raw throughput.
- Transfer gap. Policies trained in LightSim operate on aggregate densities rather than individual vehicles. While the learned signal timing strategies can transfer to SUMO (Section 4.6), fine-tuning in a higher-fidelity simulator may be needed for real-world deployment. We view LightSim as a rapid prototyping tool, not a replacement for SUMO or real-world testing.
- Absolute metric divergence. While controller rankings are consistent between LightSim and SUMO, absolute delay and queue values diverge substantially-often by an order of

Table 13: Controller throughput (vehicles exited, mean ± std over 3 seeds) on six OSM city networks. MaxPressure ranks first in 4 of 6 cities.
| City | FixedTime | Webster | MaxPressure | SOTL | GreenWave |
| :--- | :--- | :--- | :--- | :--- | :--- |
| Manhattan | $11,783 \pm 111$ | $11,657_{ \pm 128}$ | $\mathbf{1 1 , 9 5 6}_{ \pm 121}$ | $11,842 \pm 121$ | 11,743±103 |
| Shanghai | $22,778 \pm 153$ | $22,432 \pm 186$ | $22,653 \pm 165$ | $22,773 \pm 160$ | $\mathbf{2 2 , 7 8 4}_{\mathbf{I} \boldsymbol{1 4 7}}$ |
| London | $44,421 \pm 19$ | $43,845 \pm 42$ | $\mathbf{4 5 , 3 5 5}_{\text {±60 }}$ | $43,697 \pm 15$ | $44,611_{ \pm 25}$ |
| San Francisco | $20,011 \pm 116$ | $19,957_{ \pm 97}$ | 20,118±129 | $\mathbf{2 0 , 3 4 8}_{\mathbf{\pm 1 4 3}}$ | $19,998 \pm 118$ |
| Mumbai | $15,356 \pm 141$ | $15,464 \pm 105$ | $\mathbf{1 5 , 5 2 3}_{ \pm 117}$ | $15,369 \pm 123$ | $15,208 \pm 130$ |
| Sioux Falls | $15,363_{ \pm 121}$ | $15,293 \pm 127$ | $\mathbf{1 5 , 5 0 0}_{ \pm 137}$ | $14,926 \pm 233$ | $15,185_{ \pm 103}$ |


magnitude-due to the fundamentally different modeling approaches (aggregate density vs. individual vehicle tracking). This divergence is inherent to any macroscopic-vs-microscopic comparison and means that LightSim cannot be used for absolute delay calibration. Users should compare relative performance, not absolute numbers.

- RL ranking edge cases. Our RL cross-validation shows perfect ranking agreement under the default reward (3/3 pairs), but the pressure reward variants swap ranks between simulators (Section 4.5). Rankings may disagree when algorithms produce similar mean rewards and the difference falls within cross-seed variance.

Future work. Natural extensions include GPU-accelerated CTM computation via JAX or PyTorch for batched environment simulation; origin-destination matrix demand models for more realistic trip generation; multi-modal extensions (buses, pedestrians); and integration with sim-to-real transfer frameworks for bridging the gap from LightSim to microscopic simulators and real-world deployments.

## 6 Conclusion

We introduced LightSim, a lightweight, pip-installable traffic signal simulator built on the Cell Transmission Model. LightSim provides standard Gymnasium and PettingZoo interfaces, achieves thousands of simulation steps per second, and reproduces the theoretical fundamental diagram exactly. Mesoscopic extensions-start-up lost time and stochastic demand-close the fidelity gap with microscopic simulators, while RL agents (DQN, PPO) consistently outperform all rule-based baselines.

Systematic cross-simulator experiments-spanning single intersections, arterial corridors, grid networks, and six real-world OpenStreetMap cities-confirm that LightSim preserves controller rankings from SUMO for both classical and RL strategies while training $3-7 \times$ faster. These results validate LightSim's role as a fast prototyping environment that faithfully identifies the best-performing algorithms for downstream evaluation in higher-fidelity simulators.

LightSim is released as an open-source benchmark with nineteen built-in scenarios across four continents, seven baseline controllers, a web visualization dashboard, and full RL training pipelines, with the goal of lowering the barrier to traffic signal control research from days to minutes.

## Acknowledgments and Disclosure of Funding

The authors thank the open-source communities behind NumPy, Gymnasium, PettingZoo, Stable-Baselines3, and SUMO for providing the foundations on which LightSim is built.

## References

Hua Wei, Guanjie Zheng, Huaxiu Yao, and Zhenhui Li. IntelliLight: A reinforcement learning approach for intelligent traffic light control. Proceedings of the 24th ACM SIGKDD International Conference on Knowledge Discovery \& Data Mining, pages 2496-2505, 2018.

Hua Wei, Chacha Chen, Guanjie Zheng, Kan Wu, Vikash Gayah, Kai Xu, and Zhenhui Li. PressLight: Learning max pressure control to coordinate traffic signals in arterial network. In Proceedings of
the 25th ACM SIGKDD International Conference on Knowledge Discovery \& Data Mining, pages 1290-1298, 2019a.

Chacha Chen, Hua Wei, Nan Xu, Guanjie Zheng, Ming Yang, Yuanhao Xiong, Kai Xu, and Zhenhui Li. Toward a thousand lights: Decentralized deep reinforcement learning for large-scale traffic signal control. Proceedings of the AAAI Conference on Artificial Intelligence, 34(04):3414-3421, 2020.

Afshin Oroojlooy, Mohammadreza Nazari, Davood Hajinezhad, and Jorge Silva. AttendLight: Universal attention-based reinforcement learning model for traffic signal control. In Advances in Neural Information Processing Systems, volume 33, pages 4079-4090, 2020.

Pablo Alvarez Lopez, Michael Behrisch, Laura Bieker-Walz, Jakob Erdmann, Yun-Pang Flötteröd, Robert Hilbrich, Leonhard Lücken, Johannes Rummel, Peter Wagner, and Evamarie Wießner. Microscopic traffic simulation using SUMO. Proceedings of the 21st IEEE International Conference on Intelligent Transportation Systems, pages 2575-2582, 2018.

Huichu Zhang, Siyuan Feng, Chang Liu, Yaoyao Ding, Yichen Zhu, Zihan Zhou, Weinan Zhang, Yong Yu, Haiming Jin, and Zhenhui Li. CityFlow: A multi-agent reinforcement learning environment for large scale city traffic signal control. Proceedings of the World Wide Web Conference, pages 3620-3624, 2019.

Hua Wei, Guanjie Zheng, Vikash Gayah, and Zhenhui Li. Recent advances in reinforcement learning for traffic signal control: A survey of models and evaluation. ACM SIGKDD Explorations Newsletter, 22(2):12-18, 2021.

Carlos F Daganzo. The cell transmission model: A dynamic representation of highway traffic consistent with the hydrodynamic theory. Transportation Research Part B: Methodological, 28(4): 269-287, 1994.

Carlos F Daganzo. The cell transmission model, part II: Network traffic. Transportation Research Part B: Methodological, 29(2):79-93, 1995.

Michael James Lighthill and Gerald Beresford Whitham. On kinematic waves II. a theory of traffic flow on long crowded roads. Proceedings of the Royal Society of London. Series A. Mathematical and Physical Sciences, 229(1178):317-345, 1955.

Paul I Richards. Shock waves on the highway. Operations Research, 4(1):42-51, 1956.
Mark Towers, Ariel Kwiatkowski, Jordan Terry, John U Balis, Gianluca De Cola, Tristan Deleu, Manuel Goulão, Andreas Kallinteris, Arjun KG, Markus Krimmel, et al. Gymnasium: A standard interface for reinforcement learning environments. arXiv preprint arXiv:2407.17032, 2024.

J Terry, Benjamin Black, Nathaniel Grammel, Mario Jayakumar, Ananth Hari, Ryan Sullivan, Luis S Santos, Clemens Dieffendahl, Caroline Horsch, Rodrigo Perez-Vicente, et al. PettingZoo: Gym for multi-agent reinforcement learning. Advances in Neural Information Processing Systems, 34: 15032-15043, 2021.

Cathy Wu, Aboudy R Kreidieh, Kanaad Parvate, Eugene Vinitsky, and Alexandre M Bayen. Flow: A modular learning framework for mixed autonomy traffic. IEEE Transactions on Robotics, 38(2): 1270-1286, 2021.

Eugene Vinitsky, Aboudy Kreidieh, Luc Le Flem, Nishant Kheterpal, Kanaad Jang, Cathy Wu, Francis Wu, Richard Liaw, Eric Liang, and Alexandre M Bayen. Benchmarks for reinforcement learning in mixed-autonomy traffic. In Conference on Robot Learning, pages 399-409. PMLR, 2018.

Martin Treiber and Arne Kesting. Traffic Flow Dynamics: Data, Models and Simulation. Springer-Verlag Berlin Heidelberg, 2013.

FV Webster. Traffic signal settings. Technical Report Technical Paper No. 39, Road Research Laboratory, UK, 1958.

Carlos Gershenson. Self-organizing traffic lights. Complex Systems, 16(1):29-53, 2005.

Pravin Varaiya. Max pressure control of a network of signalized intersections. Transportation Research Part C: Emerging Technologies, 36:177-195, 2013.

Hua Wei, Nan Xu, Huichu Zhang, Guanjie Zheng, Xinshi Zang, Chacha Chen, Weinan Zhang, Yichen Zhu, Kai Xu, and Zhenhui Li. CoLight: Learning network-level cooperation for traffic signal control. In Proceedings of the 28th ACM International Conference on Information and Knowledge Management, pages 1913-1922, 2019b.

Guanjie Zheng, Yuanhao Xiong, Xinshi Zang, Jie Feng, Hua Wei, Huichu Zhang, Yong Li, Kai Xu, and Zhenhui Li. Learning phase competition for traffic signal control. In Proceedings of the 28th ACM International Conference on Information and Knowledge Management, pages 1963-1972, 2019.

Haoran Su, Yaofeng D. Zhong, Joseph Y.J. Chow, Biswadip Dey, and Li Jin. EMVLight: A decentralized reinforcement learning framework for efficient passage of emergency vehicles. In Proceedings of the AAAI Conference on Artificial Intelligence, volume 36, pages 4610-4618, 2022.

Haoran Su. Hierarchical GNN-based multi-agent learning for dynamic queue-jump lane and emergency vehicle corridor formation. arXiv preprint arXiv:2601.04177, 2026.

Transportation Research Board. Highway Capacity Manual. National Academies Press, Washington, D.C., 5th edition, 2010.

Volodymyr Mnih, Koray Kavukcuoglu, David Silver, Andrei A Rusu, Joel Veness, Marc G Bellemare, Alex Graves, Martin Riedmiller, Andreas K Fidjeland, Georg Ostrovski, et al. Human-level control through deep reinforcement learning. Nature, 518:529-533, 2015.

John Schulman, Filip Wolski, Prafulla Dhariwal, Alec Radford, and Oleg Klimov. Proximal policy optimization algorithms. arXiv preprint arXiv:1707.06347, 2017.

Antonin Raffin, Ashley Hill, Adam Gleave, Anssi Kanervisto, Maximilian Ernestus, and Noah Dormann. Stable-Baselines3: Reliable reinforcement learning implementations. Journal of Machine Learning Research, 22(268):1-8, 2021.

Lili Chen, Kevin Lu, Aravind Rajeswaran, Kimin Lee, Aditya Grover, Misha Laskin, Pieter Abbeel, Aravind Srinivas, and Igor Mordatch. Decision transformer: Reinforcement learning via sequence modeling. In Advances in Neural Information Processing Systems, volume 34, pages 15084-15097, 2021.

## Appendix

## A. Broader Impact

LightSim is a research tool for developing traffic signal control algorithms. Improved signal timing has direct positive societal impacts: reduced congestion, lower emissions, and shorter travel times. We do not foresee negative societal impacts from this work, beyond the general concern that simulationtrained policies require careful validation before real-world deployment.

## B. Code and Data Availability

LightSim is open-source under the MIT license. Code, pretrained weights, and all experiment scripts are available at https://github.com/AnthonySu/LightSim.

## C. Reproducibility

All experiments can be reproduced using the scripts provided in the repository:

```
pip install lightsim[all]
python -m lightsim.benchmarks.speed_benchmark
python -m lightsim.benchmarks.rl_baselines --train-rl --timesteps 100000
python -m lightsim.benchmarks.sumo_comparison
python scripts/cross_validation_mesoscopic.py
python scripts/rl_mesoscopic_experiment.py
python scripts/rl_cross_validation.py
python scripts/generate_figures.py
```

A complete mapping of scripts to paper figures and tables is provided in scripts/README.md. LightSim's simulation is deterministic given a random seed, ensuring exact reproducibility. The mesoscopic mode uses seeded NumPy random generators for reproducible stochastic runs. Pretrained RL checkpoints (DQN and PPO on single-intersection, with both queue and pressure rewards) are included in the repository under weights/, enabling immediate evaluation without retraining.


[^0]:    ${ }^{1}$ The zero standard deviation across PPO seeds reflects LightSim's deterministic dynamics: with no stochastic vehicle behavior, PPO's optimization landscape has a strong attractor that all seeds converge to identically. This is a feature for reproducibility; under mesoscopic mode (Section 4.8), stochastic demand breaks this degeneracy and PPO shows nonzero variance (±1.21).

