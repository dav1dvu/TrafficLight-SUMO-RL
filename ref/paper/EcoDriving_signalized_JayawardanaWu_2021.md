# Epidemic Conditions with Temporary Link Deactivation on a Network SIR Disease Model 

Hannah Scanlon ${ }^{1}$ and John Gemmer ${ }^{1}$<br>${ }^{1}$ Department of Mathematics and Statistics, Wake Forest University, Winston Salem NC 27109

July 26, 2021


#### Abstract

The spread of an infectious disease depends on intrinsic properties of the disease as well as the connectivity and actions of the population. This study investigates the dynamics of an SIR type model which accounts for human tendency to avoid infection while also maintaining preexisting, interpersonal relationships. Specifically, we use a network model in which individuals probabilistically deactivate connections to infected individuals and later reconnect to the same individuals upon recovery. To analyze this network model, a mean field approximation consisting of a system of fourteen ordinary differential equations for the number of nodes and edges is developed. This system of equations is closed using a moment closure approximation for the number of triple links. By analyzing the differential equations, it is shown that, in addition to force of infection and recovery rate, the probability of deactivating edges and the average node degree of the underlying network determine if an epidemic occurs.


## 1 Introduction

The COVID-19 pandemic has had a profound impact on society. In response, the mathematics and broader scientific community has focused considerable research efforts to understand the spread of the virus and its impact not only on physical health [12] but on mental health [40], the economy [40, 3], policy [10, 28], climate [38], distribution networks [3], equitable distribution of vaccines [2], and racial disparities [23, 6, 41] to name but a few. Despite a tremendous volume of research in this area, there is still considerable effort devoted to developing and analyzing improved mathematical models that address aspects of the above issues. In particular, there is a clear need for epidemiological models that incorporate human behavior.

In this paper we propose and study a model for the spread of an infectious disease on an adaptive network in which individuals can temporarily deactivate connections with infected individuals and then reconnect upon recovery. Such a situation could arise, for example, in an office setting in which infected employees reduce their work hours or stay at home all together and thus lower their average number of contacts in a day. The problem we address in our model is the determination of a minimal deactivating rate needed to eliminate the spread of the disease as a function of the average node degree of the network, the force of infection, and the recovery rate of the disease.

Naturally, in an adaptive network the spread of the disease can be eliminated by deleting or isolating all connections with infected individuals. However, for realistic human networks the implementation of such a process through stay at home orders or lockdown of businesses could be infeasible for a variety of reasons, e.g. the work force consists of essential workers, compliance may not be absolute, the economic impact would be too extreme [3], etc. Instead, by implementing an intermediary deactivation rate the network can still be productive since some connections are maintained while the spread of the disease is mitigated.

### 1.1 Background and drawbacks of classic models

Before beginning a discussion of modeling the spread of infectious disease on adaptive networks, we first step back and discuss classic models for the spread of infectious diseases. There are a large number of mathematical models for the spread of infectious diseases whose efficacy and valid-
ity vary over a wide range of spatial and temporal scales. Typical mathematical models consist of agent based models at the microscale [29, 11, 18, 35], to network models at the mesoscale [13, 14, 27, 7, 21], to finally mean-field compartment models at the macroscale [15, 1, 25, 4, 5]; see Figure 1(a)-(c). Following the pioneering of Kermack and McKendrick [19], the unifying thread in all of these models is that members of the population are categorized depending on their infection status, e.g., susceptible $(S)$, infected $(I)$, and recovered $(R)$, and the dynamic evolution of each individual's status is modeled either as a stochastic or purely deterministic process. In agent based models this consists of providing rules for the movement of individual agents as well as the transmission of infection between susceptible and infected agents. In network models infection between individuals occurs along undirected edges of an underlying static contact network. Finally, in compartment models the state variables consist of fractions of the total population with a given infection status and the disease evolves according to a differential equation.

For reference, the standard compartment models are the $S I R$ model given by

$$
\begin{aligned}
\dot{S} & =-\beta S I, \\
\dot{I} & =\beta S I-\gamma I, \\
\dot{R} & =\gamma I,
\end{aligned}
$$

and the $S I S$ model given by

$$
\begin{aligned}
\dot{S} & =-\beta S I+\gamma I, \\
\dot{I} & =\beta S I-\gamma I,
\end{aligned}
$$

where $\beta$ is the per capita infection rate and $\gamma$ the recovery rate [15]. The SIR model is often used to study the spread of diseases that confer lifelong immunity while the SIS model is commonly used to study the spread of sexually transmitted diseases.

The network and compartment approaches can be linked by Kurtz's theorem which is essentially a law of large numbers which states that the average dynamics of the Markov process at the network level limits to the dynamics of the deterministic differential equations at the compartment level as the size of the network $N \rightarrow \infty$ [22, 27]. Such a limit we will refer to as a continuum limit.

The benefit of adopting a compartment modeling approach is that they are amenable to mathematical analysis since standard tools from dynamical systems such as bifurcation theory can be used to precisely quantify conditions under which the number of infected individuals grows in time. These conditions are often given in terms of the basic reproduction number $R_{0}>0$ which is the number of individuals a single infected individual infects in a fully susceptible population [15, 8, 37, 25]. Specifically, when

![](https://cdn.mathpix.com/cropped/238400de-217e-4425-b890-ab108eb38c22-02.jpg?height=595&width=774&top_left_y=242&top_left_x=1131)
Figure 1: Illustration of mathematical frameworks for modeling the spread of infections diseases in which the status of each individual is either susceptible $(S)$, infected $(I)$, or recovered $(R)$. (a) Agent based model coupling spatial dynamics with the spread of the disease. Arrows indicate the direction of motion of each individual in the system. (b) Static network with the spread of the disease propagating along edges. (c) Compartment model with the disease spreading between the various population densities. (d) Adaptive network in which the population and edge densities are incorporated into compartment models.

$R_{0}>1$, the infected population will grow causing an epidemic while if $R_{0}<1$ the disease will be eliminated. In the classic $S I R$ and $S I S$ compartment models $R_{0}$ can be explicitly calculated and is given by the ratio $R_{0}=\beta / \gamma$ [15].

Classic compartment models such as $S I R$ and $S I S$ are useful models in predicting the spread of a disease on short timescales but they have a number of drawbacks that limit their efficacy on larger timescales. Namely, such models assume i) a constant population size, ii) a low number of states, iii) a well mixed population and iv) there is no feedback between human behavior and the spread of the disease [27]. The first two drawbacks can be addressed by incorporating population growth into the classic models as well as introducing additional compartments, e.g. exposed $(E)$, treatment $(T)$, quarantine $(Q)$ and vaccinated $(V)$ [37, 20, 16]. The third drawback is equivalent to the assumption that the underlying contact network is given by a complete graph. The fourth drawback can be heuristically addressed by introducing new compartments or by allowing parameters like the infection and recovery rates to depend on the state variables. However, problems with introducing a large number of new compartments include the system might become intractable to analysis and the introduction of a large number of parameters could obscure the physical mechanisms which govern the spread of the disease.

Moreover, by allowing parameters like the infection rate in a compartment model to depend on the state of the disease, it is not clear that such a model could be obtained in a continuum limit from an underlying network model.

### 1.2 Background on adaptive networks

With the prior discussion serving as a backdrop, we now discuss adaptive network models for the spread of infectious diseases that more naturally incorporate human behavior; see for instance [13, 32, 24, 31, 33, 36, 34, 31, 33]. The key idea in such models is that individuals can change the topology of the network depending on the infection status of their contacts. For example, susceptible individuals could replace contacts with infected individuals with connections to susceptible individuals as in [13, 24], or delete contacts with infected individuals as in [36, 34]. In this framework, in addition to the infection status of individual nodes, the edges themselves are also given a status depending on the infection status of the nodes connected by the edge. For example, for an SIS model on a network the three states of the edges are given by $[S S],[S I]$ and $[I I]$ denoting the status of an edge connecting two susceptible nodes, an infected and susceptible node, and two infected nodes respectively. Figure 1(d) illustrates the nine resulting state variables for an SIR model on a network placed within this framework. The adaptive network model then typically assumes that edges with an infected component, i.e. an $[S I]$ edge, will change its status with some probability to reduce the spread of the disease amongst nodes, e.g. an $[S I]$ edge rewires to different nodes to create an $[S S]$ edge with some probability.

The average dynamics on an adaptive network can also be approximated by the dynamics of a compartment model in an appropriate continuum limit. For example, on a static network, the governing equations for an SIS model incorporating edge dynamics is given by:

$$
\begin{aligned}
\dot{S} & =-\beta[S I]+\gamma I \\
\dot{I} & =\beta[S I]-\gamma I \\
{[\dot{S S}] } & =\gamma[S I]-\beta[S S I] \\
{[\dot{S I}] } & =\beta([S S I]-[S I]-[I S I])-\gamma([S I]-2[I I]), \\
{[\dot{I} I] } & =\beta([S I]+[I S I])-2 \gamma[I I],
\end{aligned}
$$

where $[A B C]$ denotes the density of triple links with a given sequence of states $A, B, C \in\{S, I\}$ [13, 21]. The first two equations model the infection and recovery of nodes while the remaining equations correspond to the conversion of various edge types as nodes are infected or recover. The state variables in the above equations are implicitly understood to correspond to the expected values of the node and edge densities, however the notation $\mathbb{E}$ for expectation is suppressed. If we assume further that $\mathbb{E}([S I])=\mathbb{E}(S) \mathbb{E}(I)$, i.e. assume a well mixed population, we obtain the standard SIS model. However, the benefit of retaining the dynamics of the edges is that human behavior can now be incorporated directly into Equation (3) by modifying the dynamics of $[S S],[S I]$, and $[I I]$ while retaining the same dynamics on $S$ and $I$.

The drawback of the continuum limit presented in Equation (3) is that it does not form a system of closed equations. Specifically, the dynamics of the triple links must be specified resulting in the need for equations governing the quartic links and so on. In order to close the system at the level of the dynamics for the edges, the number of triple links must be approximated by using a process called a moment closure. The simplest moment closure can be derived by assuming a homogeneous degree distribution and applying a counting argument. This moment closure is given by:

$$
[A B C] \approx \frac{\langle k\rangle-1}{\langle k\rangle} \frac{[A B][B C]}{B},
$$

where $\langle k\rangle$ is the average degree of a node [21]; see the Appendix for a derivation. More sophisticated moment closures that account for inhomogeneities in the degree distribution arising from the friendship paradox, existence of triangles, a high clustering coefficient, etc. can be derived based on the topology of the network; see for instance [36, 34, 24].

### 1.3 A roadmap

We conclude the Introduction with a roadmap for the paper. In Section 2 we present mathematical models for the spread of an infectious disease on adaptive small world networks at both the network and compartment level. Our models are built on the work of Shaw et. al. in [36, 34] in which an SIS model was implemented on an adaptive network with temporary link deactivation. Network assumptions such as those used by Gross et al. in [13], prioritize maintaining the original connectedness, or average node degree, of a network and reflects some aspects of human interactions by disconnecting potentially infectious connections and creating new, safer links. On an interpersonal scale, however, we know this to be inconsistent with human behavior. To address this concern, our adaptive network model preserves known relationships throughout the course of the disease while allowing individuals to protect themselves from infection by temporarily deactivating potentially infectious interactions.

In Section 3 we present the primary results of our work. We first numerically study the convergence between the network and compartment models in the continuum limit. While the compartment model slightly overestimates the
dynamics of the disease, the edge dynamics agree remarkably well and moreover the parameter conditions in which an epidemic occur are in agreement. To further probe the conditions under which an epidemic occurs, we investigate parameter regimes in our compartment model in which state changes including not only the sign of $\dot{I}(0)$ but also $\ddot{I}(0)$ and $\ddot{S}(0)$ occur. Through these calculations we replicate the standard value of $R_{0}$ as well as identify the following critical edge deactivation rates:

$$
\begin{aligned}
& p_{1}^{*}=\beta\left(\frac{\langle k\rangle}{2}-\frac{3}{2}\right)-\gamma, \\
& p_{2}^{*}=p_{1}^{*}-\gamma+\frac{\gamma^{2}}{\beta\langle k\rangle} .
\end{aligned}
$$

Specifically, if the deactivation rate $p$ satisfies $p>p_{1}$ then $\lim _{I(0) \rightarrow 0} I(0)^{-1} \ddot{S}(0)>0$ and if $p>p_{2}^{*}$ then $\lim _{I(0) \rightarrow 0} I(0)^{-1} \ddot{I}(0)<0$. We provide numerical evidence that if $R_{0}>1$ but the deactivating rate is above these thresholds then the the disease will still initially spread but the total number of infected individuals is drastically reduced. This provides additional criteria beyond $R_{0}<1$ for controlling the spread of an infectious disease.

We conclude in Section 4 with a discussion of our key results, the implications of our results that elucidate the connection between human behavior and the spread of a disease, and avenues for further work.

## 2 Models

This work uses two models to investigate temporary link deactivation on an $S I R$ disease model. The first is a network model which applies system changes including infection, recovery and edge deactivation as probabilities while tracking the states of all individual nodes and edges. We determine appropriate values for the number of Monte-Carlo simulations $M$, the temporal spacing $\Delta t$, and network size $N$ to ensure convergence of our simulations for the mean field dynamics. Using the determined parameter values, we consider the network model to be a proxy for reality since all dynamics are tracked on an individual scale. The second model is an ODE model with compartments for each node and edge type. This model approximates the network behavior on a macro scale while applying system changes as rates applied to the compartments. By developing an ODE model that reflects the network model behavior, we can more efficiently simulate and more robustly analyze the system behavior.

### 2.1 Network Model

For the network model, we study disease spread on a population represented by a graph, $G=\{\mathbf{V}, \mathbf{E}\}$, where V denotes the set of $N$ vertices (i.e. nodes) and $\mathbf{E}$ denotes the set of edges. The graph used is a Watts-Strogatz model which creates a realistic model of human connections referred to as a small-world network [39]. Specifically, this graph has a large number of nodes, short average path lengths and tightly knit groups of nodes as measured by a high clustering coefficient. This graph is created by first generating a ring lattice of average node degree $\langle k\rangle$. Applying the handshaking theorem with a constant degree yields the approximation $\bar{N} \approx \frac{\langle k\rangle N}{2}$ where $\bar{N}$ is the total number of edges in our system. A portion, $\alpha$, of the edges are then randomly rewired. This preserves the average node degree and total number of edges but creates the desired characteristics of a small world network including more tightly clustered nodes. From the graph, we generate an adjacency matrix which is a symmetric, $N \times N$ matrix, $A$, defined by $A_{i, j}=1$ if node $i$ is connected to node $j$ and is 0 otherwise.

We model an SIR type disease progression on this network in which individuals move from susceptible $(S)$ to infected $(I)$ to recovered $(R)$ corresponding to three possible node states $\{S, I, R\}$. Letting $i$ index nodes and $k$ index time, we define $V_{i}^{k} \in\{S, I, R\}$ as the state of node $i$ at time $k \Delta t$ where $\Delta t>0$ is the temporal spacing. Based off of the status of $V_{i}^{k}$ we define another set of vectors $S_{i}^{k}, I_{i}^{k}, R_{i}^{k}$ with the $i^{\text {th }}$ entry equal to 1 if $V_{i}^{k}=S, I, R$ respectively and 0 otherwise. We define $\beta \Delta t$ as the probability of infection applied based on edges between a susceptible and infected node and $\gamma \Delta t$ as the probability of recovery applied to infected nodes. Finally, we apply a temporary deactivation assumption to the edges of the graph by storing deactivated edges in another symmetric, $N \times N$ adjacency matrix, $D$, which is initialized with all zeros.

The probability a node satisfying $V_{i}^{k}=S$ becomes infected at the next time step is equal to $\beta \Delta t$ times the number of active connections between that susceptible node and other infected nodes. The number of such connections is found by taking the difference between the adjacency matrix, $A$, and the current deactivated matrix, $D$, isolating the $i^{\text {th }}$ node's connections by right multiplying by the standard basis vector $e_{i}$ and summing the number of infected connections by left multiplying by the transpose of the vector $I^{k}$. The probability that a susceptible node remains susceptible is then 1 minus the above calculated probability. The probability a node satisfying $V_{i}^{k}=I$ recovers at the next time step is equal to $\gamma \Delta t$ while the probability that the same node remains infected is $1-\gamma \Delta t$. Finally, the probability a node satisfying $V_{i}^{k}=R$ remains recovered is equal to 1 since we assume the recovered class is immune and cannot return to susceptible or infected states. This gives the infection probabilities

$$
\begin{aligned}
& \mathbb{P}\left(V_{i}^{k+1}=S \mid V_{i}^{k}=S\right)=1-\beta \Delta t \cdot\left(I^{k}\right)^{T}(A-D) e_{i}, \\
& \mathbb{P}\left(V_{i}^{k+1}=I \mid V_{i}^{k}=S\right)=\beta \Delta t \cdot\left(I^{k}\right)^{T}(A-D) e_{i}, \\
& \mathbb{P}\left(V_{i}^{k+1}=I \mid V_{i}^{k}=I\right)=1-\gamma \Delta t, \\
& \mathbb{P}\left(V_{i}^{k+1}=R \mid V_{i}^{k}=I\right)=\gamma \Delta t, \\
& \mathbb{P}\left(V_{i}^{k+1}=R \mid V_{i}^{k}=R\right)=1 .
\end{aligned}
$$

For the link deactivation assumption, since infection can be passed by connections between infected and susceptible nodes, we apply a temporary deactivation probability, $p \Delta t$, to any such edges. That is, if at time $k \Delta t, A_{i, j}=1$, $D_{i, j}^{k}=0, S_{i}^{k}=1$, and $I_{j}^{k}=1$ then with probability $p \Delta t, D_{i, j}^{k+1}$ and $D_{j, 1}^{k+1}$ become 1. When deactivated edges $D_{i, j}^{k}=1$ are no longer potentially infectious, i.e. $i, j$ indices correspond to susceptible to recovered and recovered to recovered edges, they are reactivated with probability $r \Delta t$. That is, if at time $k \Delta t, D_{i, j}^{k}=1, R_{i}^{k}=1$ and $S_{j}^{k}=1$ then with probability $r \Delta t, D_{i, j}^{k+1}$ and $D_{j, i}^{k+1}$ become 0 . Similarly, if at time $k \Delta t, D_{i, j}^{k}=1, R_{i}^{k}=1$ and $R_{j}^{k}=1$ then with probability $\frac{r}{2} \Delta t, D_{i, j}^{k+1}$ and $D_{j, i}^{k+1}$ become 0. Note this probability is halved to account for the symmetry of $R$ to $R$ edges. These assumptions preserve the original graph structure as created by the Watts-Strogatz model by never updating the adjacency matrix $A$. This gives the edge transition probabilities

$$
\begin{aligned}
& \mathbb{P}\left(D_{i, j}^{k+1}=1 \mid S_{i}^{k}=I_{j}^{k}=A_{i, j}=1, D_{i, j}^{k}=0\right)=p \Delta t, \\
& \mathbb{P}\left(D_{i, j}^{k+1}=0 \mid R_{i}^{k}=S_{j}^{k}=D_{i, j}^{k}=1\right)=r \Delta t, \\
& \mathbb{P}\left(D_{i, j}^{k+1}=0 \mid R_{i}^{k}=R_{j}^{k}=D_{i, j}^{k}=1\right)=\frac{r}{2} \Delta t,
\end{aligned}
$$

where transitions made to $D_{i, j}^{k+1}$ are made symmetrically to $D_{j, i}^{k+1}$ for all $i$ and $j$.

Figure 2 depicts an example progression of the Watts Strogatz network states through a disease simulation before, during, and after the infectious event. In all simulations, the network was initialized with 10\% of nodes randomly selected to be infected.

### 2.2 Convergence of Network Model

To ensure the consistency of conclusions drawn from the statistics of Monte-Carlo (MC) simulations of our network model we need to test for convergence in the number of simulations $M$, time step $\Delta t$ and network size $N$. For all convergence analysis, we will use the $L_{2}$ norm as our diagnostic for convergence. Specifically, to compute an error for $M$ simulations we will generate two sets of data of $M$ simulations each assuming one of these sets is a proxy

![](https://cdn.mathpix.com/cropped/238400de-217e-4425-b890-ab108eb38c22-05.jpg?height=679&width=830&top_left_y=247&top_left_x=1066)
Figure 2: Snapshots of the dynamics of the $S I R$ network model with link deactivation at (a) time $t=0$, (b) an intermediate time, and (c) the final network state. Black lines correspond to active edges while cyan are temporarily deactivated edges. Susceptible nodes are blue, infected red, and recovered green. The initial conditions consisted of 10 randomly selected infected nodes and the parameters were given by $\beta=0.1, \gamma=0.2, p=0.8$, and $r=0.9$.

for the converged statistics. On each set of $M$ simulations we compute the average number of infected nodes at time step $k$ and denote these computed values by $J^{k}$ and $\bar{J}^{k}$ respectively. The relative error is then computed using the $L_{2}$ norm and is given by

$$
E(M, N, \Delta t, p)=\frac{\left(\sum_{k}\left(J^{k}-\bar{J}^{k}\right)^{2}\right)^{\frac{1}{2}}}{\left(\sum_{k}\left(J^{k}\right)^{2}\right)^{\frac{1}{2}}},
$$

where we have also included $p$ as a variable to emphasize that the deactivating rate could influence the convergence. Note, this definition of the error is equivalent to estimating the variance of the Monte-Carlo estimator [30].

First, we investigate the convergence on a 100 node network over a range of deactivation rates and time step sizes between two sets of 20 MC simulations. Specifically, we compute $E(20,100, \Delta t, p)$ for $\Delta t$ values from 0.1 to 0.0001 and $p$ values ranging from 0 to 2.5. Figure 3(a) shows the value of of our error is below our cut off value of 0.1 for $\Delta t=0.01$ and all tested $p$ values. Additionally, the error did not decrease significantly for smaller $\Delta t$ values. This indicates that averaging 20 simulations with 100 nodes and $\Delta t=0.01$ gives sufficient convergence for any $p \in[0,2.5]$.

Next, in order to compare the network model to a compartment model, we consider the continuum limit of the

![](https://cdn.mathpix.com/cropped/238400de-217e-4425-b890-ab108eb38c22-06.jpg?height=760&width=681&top_left_y=253&top_left_x=233)
Figure 3: Numerically computed error of the average number of infected individuals for MC simulations of the network model. (a) 100 node network with 20 MC simulations for various values of $\Delta t$ and $p$. (b) 200 node network with 2 sets of 20 MC simulations (circles) and 200 vs 100 node network (asterisk) for various $p$ and $\Delta t=0.01$

system as the number of nodes $N \rightarrow \infty$. We compute $E(20,200,0.01, p)$ for $p$ values ranging from 0 to 2.5 . The results shown as circles in Figure 3(b) shows 20 MC simulations is also sufficient for the 200 node network to meet our 0.1 cut off for the relative error.

For our final convergence analysis, we need a different definition of error. This error will compare the results between a set of simulations with 100 nodes and a set with 200 nodes. We compute the average number of infected nodes from each set of simulations at time step $k$ and denote these computed values from the 100 node network by $J^{k}$ and from the 200 node network by $L^{k}$. This relative error is again computed using the $L_{2}$ norm and is given by

$$
F\left(M, N_{1}, N_{2}, \Delta t, p\right)=\frac{\left(\sum_{k}\left(J^{k}-L^{k}\right)^{2}\right)^{\frac{1}{2}}}{\left(\sum_{k}\left(J^{k}\right)^{2}\right)^{\frac{1}{2}}} .
$$

We compute $F(20,100,200,0.01, p)$ for $p$ values ranging from 0 to 2.5. The results shown as asterisks in Figure 3(b) demonstrate convergence of the results from the 200 to the 100 node network. Altogether, this analysis gives us confidence that our 100 node network simulated with time step $\Delta t=0.01$ for $p \in[0,2.5]$ has converged sufficiently to compare results to a compartment ODE model. Table 1 summarizes the parameters previously defined and provides the values used in this study.

| Parameter | Definition | Value |
| :--- | :--- | :--- |
| $\alpha$ | Watts-Strogatz rewiring | 0.2 |
| $\langle k\rangle$ | average node degree | 12 |
| $\beta$ | infection probability | [0, 1] |
| $\gamma$ | recovery probability | 0.2 |
| $p$ | deactivating probability | [0, 2.5] |
| $r$ | reconnecting probability | 0.9 |
| $\Delta t$ | temporal spacing | . 01 |
| $N$ | number of nodes | 100 |
| $\bar{N}$ | number of edges | 600 |
| $M$ | number of MC simulations | 20 |

Table 1: Parameter values used in MC simulations of the network model.

### 2.3 Proposed ODE Model

In order to facilitate system analysis, we approximate the network with a system of ordinary differential equations using a mean-field approach. The following system of differential equations describes the change in the number of each type of node:

$$
\begin{aligned}
\dot{S} & =-\beta[S I], \\
\dot{I} & =\beta[S I]-\gamma I, \\
\dot{R} & =\gamma I,
\end{aligned}
$$

and the number of each type of edge:

$$
\begin{aligned}
{[\dot{S S}] } & =-\beta[S S I] \\
{[\dot{S I}] } & =\beta[S S I]-\beta([S I]+[I S I])-\gamma[S I]-p[S I], \\
{[\dot{S R}] } & =-\beta[I S R]+\gamma[S I]+r[\widehat{S R}], \\
{[\dot{I I}] } & =\beta([S I]+[I S I])-2 \gamma[I I], \\
{[\dot{I R}] } & =2 \gamma[I I]-\gamma[I R]+\beta[I S R], \\
{[\dot{R R}] } & =\gamma[I R]+r[\widehat{R R}], \\
{[\dot{\widehat{S I}}] } & =p[S I]-\gamma[\widehat{S I}]-\beta[I \widehat{S I}], \\
{[\overleftrightarrow{S R}] } & =\gamma[\widehat{S I}]-r[\widehat{S R}]-\beta[I \widehat{S R}], \\
{[\overleftrightarrow{I I}] } & =\beta[I \widehat{S I}]-2 \gamma[\widehat{I I}], \\
{[\overleftrightarrow{I R}] } & =2 \gamma[\widehat{I I}]+\beta[I \widehat{S R}]-\gamma[\widehat{I R}], \\
{[\dot{R R}] } & =\gamma[\widehat{I R}]-r[\widehat{R R}],
\end{aligned}
$$

where $X$ denotes the expected number of nodes of each type and $[X Y]$ and $[\widehat{X Y}]$ denote the number of active and deactivated edges respectively between nodes in state $X$
and $Y$ with $X \in\{S, I, R\}$. The notation $[X \widehat{Y Z}]$ represents triple connection between an $[X Y]$ edge and an $[\widehat{Y Z}]$ edge centered at a $Y$ type node. For ease of presentation we wrote the above equations with the triple link states but these equations were closed using Equation (4).

The transitions in the ODE model reflect the behavior of the previously defined network model and utilize the same parameters. The state transitions are depicted in Figure 4 with the node states, active edge states, and deactivated edge states shown in the first, second and third columns respectively. The node state transitions include susceptible nodes being infected at rate $\beta$ proportional to [SI] edges and $I$ nodes recovering at rate $\gamma$. Edge state transitions involve the parameters $p, r, \beta$, and $\gamma$. The deactivation parameter $p$ is applied only to $[S I]$ which become $[\widehat{S I}]$. The reconnecting parameter $r$ is applied to both $[\widehat{S R}]$ and $[\widehat{R R}]$ which return to their equivalent active edge compartments. Edge states involving the infection of an $S$ node transition at rate $\beta$. For active edges, these transitions include $[S S]$ becoming $[S I]$ through $[S S I]$ triples, $[S I]$ becoming $[I I]$ through both $[S I]$ and $[I S I]$ triples, and $[S R]$ becoming $[I R]$ through $[I S R]$ triples. Deactivated edges involve some of the same transitions including $[\widehat{S I}]$ becoming $[\widehat{I I}]$ through $[I \widehat{S I}]$ triples and $[\widehat{S R}]$ becoming $[\widehat{I R}]$ through $[I \widehat{S R}]$ triples. Notably, the deactivated edges do not include a parallel $[S S]$ transition because $[\widehat{S S}]$ does not exist nor do they include $[\widehat{S I}]$ becoming $[\widehat{I I}]$ directly through $[\widehat{S I}]$ since these deactivated edges cannot pass infection. Finally, the recovery rate $\gamma$ facilitates the transition of edges involved in the recovery of an $I$ node. The transitions include $[S I]$ becoming $[S R],[I I]$ becoming $[I R]$ at twice the recovery rate for each $I$ node involved, and $[I R]$ becoming $[R R]$. The same transitions occur in the equivalent deactivated edge compartments.

For all later simulations, we use ode45 in Matlab[26]. These equations become unstable as $S \rightarrow 0$ since the moment closure approximation divides by $S$. To account for this instability in our simulations, we set all moment closure approximations equal to 0 when $S<0.001$. The system is initialized with $S=90, I=10$ and $R=0$ for the nodes. For the edges, we averaged the initial number of each edge type from 100 network simulations giving initial values $[S S]=485,[S I]=110,[I I]=5$ and 0 for everything else. These initial conditions preserved the total number of nodes, edges and average node degree used in the network simulations.

![](https://cdn.mathpix.com/cropped/238400de-217e-4425-b890-ab108eb38c22-07.jpg?height=937&width=751&top_left_y=244&top_left_x=1104)
Figure 4: Flow chart depicting edge and node dynamics in the ODE model.

## 3 Results

### 3.1 Infected Population Convergence

The size and duration of an infectious event, as measured through the infected population, are key components to understanding the severity of an outbreak. Similarly, the infected nodes and the $I$ compartment are characteristic of overall model dynamics. In Figure 5, we plot the proportion of the population that is infected over time and $\beta$ for $p$ values of 0, 0.5, 1, 1.5, 2, and 2.5 in each subplot. Figure 5(a) has results for the network model. Striations on the plot are a result of the coarseness of simulations on a 100 node network. This plot demonstrates the influence of the deactivation rate as the contours appear to shift upward, towards higher $\beta$ values, for higher $p$ values. With $p=0$, the infected proportion remains less than 0.2 for all time for only $\beta<0.05$. Conversely, with $p=2.5$, the infected proportion is less than 0.2 for all time for $\beta<0.2$. The difference in $\beta$ values corresponding to infected populations of the same size indicates that the deactivation rate lowers the effective infection rate as we would expect.

Figure 5(b) repeats the same plots described above for the compartment model. These plots appear to be roughly the same as those shown for the network model indicating convergence of our compartment model to the network
model. The compartment model plots also show a "tail" where the infected population is non-zero for an extended period of time for a particular $\beta$ value in each $p$ value subplot. Below this tail, the infection has a lower peak and shorter duration than in simulations above the tail. This tail corresponds to a $\beta$ and $p$ combination in which the recovery rate is approximately balanced by the effective infection rate causing a prolonged infectious event as the infected population proportion remains roughly constant. This behavior is hard to detect in the network model given the small, finite number of nodes used in simulations.

Finally, to justify the convergence of the network model to the compartment model, Figure 5(c) shows the absolute difference between the results shown in Figures 5(a) and (b). Note, the scale for the infected proportion only ranges from 0 to 0.5 in this plot. This figure demonstrates remarkable consistency between the infected proportions in the network and the compartment model simulations. The maximum difference in value is less than 0.2 across all plotted values and most inconsistencies are in the the peak value of the infected proportion and along the tail seen in the compartment model.

### 3.2 Comparison of Nodes and Edges over Time

While the previous section analyzed the convergence of the infected population between our models, it is also important to consider the consistency in the other node and edge proportions between the models. Figure 6 plots the proportion of (a) node types and (b) edge types over time for $\beta=0.2$ and $p \in[0,0.5,1,1.5,2,2.5]$. Overall, Figure 6(a) show consistency between the network and compartment model. The most notable discrepancy is an over estimate of the infected population by the compartment model. These plots also demonstrate the influence of the $p$ value in the proportion of the population that is in the recovered category after the disease has died off. Since an SIR model assumes immunity, the ending recovered population proportion is equivalent to the cumulative proportion of the population which was infected over the course of the epidemic. This factor is significant to assessing the severity of an outbreak and will be revisited in the following subsection.

Figure 6(b) demonstrates remarkable consistency in the proportion of edges deactivated over time between the network and compartment model. This is also a key indicator that the compartment model we constructed matches the assumptions made in the network model and strengthens our use of the compartment model for broader system analysis.

### 3.3 Epidemic Severity Analysis

Traditionally, the basic reproduction rate, $R_{0}$, is used to assess the severity of an outbreak. Since this value quanti-

![](https://cdn.mathpix.com/cropped/238400de-217e-4425-b890-ab108eb38c22-08.jpg?height=1948&width=692&top_left_y=283&top_left_x=1136)
Figure 5: Plots of infected population proportions as functions of time and $\beta$ for various values of $p$ for (a) network model, (b) compartment model and (c) absolute difference between models.

![](https://cdn.mathpix.com/cropped/238400de-217e-4425-b890-ab108eb38c22-09.jpg?height=1412&width=708&top_left_y=550&top_left_x=229)
Figure 6: Average proportions in SIR model of (a) node states and (b) edge conditions over time with $\beta=0.2, \gamma=$ $0.2, r=.9, p$ ranging from 0 to 2.5 and $I_{0}=10$. Solid lines correspond to results from the network model and dashed correspond to results from the compartment ODE model.

fies the conditions under which the number of infected individuals grows in time, the rate of growth of the infected compartment can be used to calculate a formula for $R_{0}$. Using the $\dot{I}$ equation from Equation (10), we take the limit as the initial infected population, $I(0)=I_{0}$, goes to zero at time $t=0$. To compute this limit, we approximate $[S I](0)$ as $\langle k\rangle I_{0}$ given that it is expected all edges from the initially infected nodes will be connected to susceptible nodes as $I_{0} \rightarrow 0$. This gives the calculation

$$
\lim _{I_{0} \rightarrow 0} \frac{1}{I_{0}} \dot{I}(0)=\lim _{I_{0} \rightarrow 0} \frac{1}{I_{0}}\left[\beta\langle k\rangle I_{0}-\gamma I_{0}\right]=\beta\langle k\rangle-\gamma .
$$

Setting this equation equal to 0 produces the formula

$$
R_{0}=\frac{\beta\langle k\rangle}{\gamma} .
$$

Substituting in the parameters $\langle k\rangle=12$ and $\gamma=0.2$ we find a critical value $\beta^{*}=\frac{1}{60}$ corresponding to $R_{0}=1$ for our simulations. For values of $\beta<\frac{1}{60}$, we expect the disease to die off immediately since the infected compartment is shrinking. For $\beta>\frac{1}{60}$, we know that the infected compartment does not decrease immediately but we cannot assume anything else about the system behavior.

From Figure 5(b) it is clear that the severity of the disease depends on both $\beta$ and $p$ parameter values while from the above calculation $R_{0}$ does not. Given this limitation and the otherwise limited information provided by the standard $R_{0}$ calculation, we extend our analysis to the $[S I]$ edges. Since $[S I]$ is a key component of the $\dot{I}$ equation, we hypothesize that the growth of this compartment may further exemplify system behaviors. We mirror the same calculations as done above on the $\dot{I}$ equation to the $[\dot{S} I]$ equation as shown in Equation (11). Writing out the moment closure approximation, this equation becomes

$$
\begin{aligned}
{[\dot{S I}]=} & \beta\left(\left(\frac{\langle k\rangle-1}{\langle k\rangle}\right) \frac{[S S][S I]-[S I]^{2}}{[S]}-[S I]\right) \\
& -(\gamma+p)[S I] .
\end{aligned}
$$

Note that $[S S](0)+[S I](0)=\bar{N}$ and, as used above, $[S I](0) \approx\langle k\rangle I_{0}$. Making the above substitutions, we have

$$
\begin{aligned}
\frac{[\dot{S I}](0)}{I_{0}}= & \beta\left(\left(\frac{\langle k\rangle-1}{\langle k\rangle}\right) \frac{\frac{\langle k\rangle^{2} N}{2}-2\langle k\rangle^{2} I_{0}}{N-I_{0}}-\langle k\rangle\right) \\
& -(\gamma+p)\langle k\rangle
\end{aligned}
$$

Therefore,

$$
\lim _{I_{0} \rightarrow 0} \frac{1}{I_{0}}[\dot{S I}](0)=\beta\left(\frac{\langle k\rangle^{2}}{2}-\frac{3}{2}\langle k\rangle\right)-(\gamma+p)\langle k\rangle .
$$

Setting this equal to 0 and solving for $p$ gives $\dot{S I}(0)=0$ when

$$
p_{1}^{*}=\beta\left(\frac{\langle k\rangle}{2}-\frac{3}{2}\right)-\gamma=\frac{\gamma}{2\langle k\rangle}\left(R_{0}(\langle k\rangle-3)-2\langle k\rangle\right) .
$$

Since $\ddot{S}=-\beta[\dot{S} I]$, it follows that $p_{1}^{*}$ is also the critical transition for the concavity or acceleration of the $S$ compartment. Note, necessary and sufficient conditions for $p_{1}^{*}$ to exist in the sense that it is a positive number are that $\langle k\rangle>3$ and $R_{0}>2\langle k\rangle /(\langle k\rangle-3)$. That is, the network has to on average have a sufficiently large number of connections and the disease has to be sufficiently contagious for deactivating edges to be necessary.

To find an equivalent critical value for the concavity of the $I$ compartment, we have

$$
\lim _{I_{0} \rightarrow 0} \frac{1}{I_{0}}[\ddot{I}](0)=\lim _{I_{0} \rightarrow 0}(\beta[\dot{S} I](0)-\gamma \dot{I}(0)) .
$$

Substituting in the previously computed limit for $[\dot{S} I](0)$ as found in Equation (16) and solving for $p$ gives the critical value

$$
p_{2}^{*}=p_{1}^{*}-\gamma+\frac{\gamma^{2}}{\beta\langle k\rangle}=p_{1}^{*}-\gamma\left(1-\frac{1}{R_{0}}\right)
$$

for the concavity or acceleration of the $I$ compartment. Note, necessary and sufficient conditions for $p_{2}^{*}$ to be a positive number are that $p_{1}^{*}>0$, which implies that $R_{0}>1$, and $\gamma<p_{1}^{*} R_{0} /\left(R_{0}-1\right)$. That is, the disease has to be sufficiently contagious and the recovery rate must be not too large for deactivating edges to be necessary.

To investigate the influence of these critical values on system behavior, we consider the cumulative proportion of the population which was infected over the course of the infectious event. In an $S I R$ model, this is equivalent to calculating the ending recovered population proportion, $R\left(t_{f}\right)$. Figure 7 plots the log of the ending recovered population proportion for $0 \leq \beta \leq 0.5$ and $0 \leq p \leq 2.5$. For these simulations, an $I_{0}=10^{-10}$ was used in correspondence with the analytic assumption of $I_{0} \rightarrow 0$. The other compartments were then initialized with $S(0)=100-I_{0}$, $S I(0)=\langle k\rangle I_{0}, S S(0)=\bar{N}-\langle k\rangle I_{0}$ and all others equal to 0 . Additionally, on Figure 7, $\beta^{*}$ corresponding to $R_{0}=1$ is plotted as a solid white line, $p_{1}^{*}$ is a dashed white line and $p_{2}^{*}$ is a dashed-dotted white line.

These critical transitions partition Figure 7 into four regions. In Region I, $R_{0}<1, \dot{I}(0)<0, S(0)<0$ and $I(0)<0$. In this region the disease quickly dies out and the dynamics are equivalent to the standard $S I R$ model with $R_{0}<1$. In Region II, $R_{0}>1, \dot{I}(0)>0, \ddot{S}(0)<0$ and $\ddot{I}(0)<0$. In this region even though $\dot{I}(0)>0$ the total number of infections is still low since the rate of change of

![](https://cdn.mathpix.com/cropped/238400de-217e-4425-b890-ab108eb38c22-10.jpg?height=737&width=801&top_left_y=262&top_left_x=1081)
Figure 7: Contour plot of the log of the total recovered proportion of the population for the compartment model for ranging $\beta$ and $p$. The solid white line corresponds to $\beta=\beta^{*}$. The dashed white line is $p_{1}^{*}$ and the dashed-dotted line is $p_{2}^{*}$.

infections is decelerating. In Region III, $R_{0}>1, \dot{I}(0)>0$, $\ddot{S}(0)>0$ and $\ddot{I}(0)<0$. While the rate of change of infections is initially accelerating in this region, the rate of change of susceptible individuals is initially decelerating and thus again the total number of infections is still comparably low. In Region IV, $R_{0}>1, \dot{I}(0)>0, \ddot{S}(0)>0$ and $\ddot{I}(0)>0$. Consequently, in Region IV the number of infections is orders of magnitude higher than in regions I-III and the dynamics is similar that of a standard $S I R$ model with $R_{0}>1$. It is interesting to note that the existence of Regions II and III are unique to compartment models that include edge dynamics.

## 4 Discussion

In this work we developed and analyzed a mathematical model for the spread of an $S I R$ type infectious disease on an adaptive network with temporary link deactivation. The approach taken was to develop a system of fourteen differential equations for not only the node states but the edge states as well. This mean field approach agreed well with Monte-Carlo simulations of small sized networks. Through an analysis of these equations we not only recovered the standard calculation of $R_{0}$ but identified two new parameters $p_{1}^{*}, p_{2}^{*}$ which also control the severity of the epidemic. Specifically, while the value of $R_{0}$ controls whether the infection is growing in time, if the deactivation rate $p$ is below
$p_{2}^{*}$ then the initial number of infections is accelerating leading to a severe epidemic, i.e. Region IV in Figure 7. This is in contrast with the standard SIR model in which $R_{0}=1$ is the condition in which both $\dot{I}(0)$ and $\ddot{I}(0)$ changes sign. Indeed, one naive approach to understanding the dynamics caused by the deactivating of connections is to assume that deactivating edges is equivalent to lowering the value of $\beta$ in the standard SIR model. Our model shows that this approach will not adequately capture the nonlinear interactions between the node and edge dynamics which are necessary to model the spread of the disease.

It is important to note that while the dynamics of the ODE model captures the mean field dynamics of the edge states it overestimates the severity of the disease as compared to the network model. The cause for this discrepancy is at least three fold. First, the moment closure assumed that the average excess degree $\langle k\rangle_{\text {ex }}$ was equal to $\langle k\rangle-1$. However, the random variables $k$ and $k_{\mathrm{ex}}$ have different distributions and the relationship between their averages is an inequality called the "friendship paradox" where $\langle k\rangle_{\mathrm{ex}} \geq\langle k\rangle+1$ [9]. In particular, in graphs in which there is a significant variance in the degree distribution, it is not clear if a set of differential equations for the various compartments can be derived in the continuum limit [17]. Second, in the derivation of the moment closure, higher order information about the topology of the network such as clustering and the number of triangles were ignored. Third, the truncation of the system at the level of nodes and edges excludes the dynamics of higher order links which depending on the structure of the graph could be relevant. Many of these challenges can be addressed by more carefully approximating the conditional distributions that arise in the moment closure approximation; see for instance [36, 34]. Nevertheless, since the ODE models provide overestimates for the severity of the disease, the critical deactivation rates given by Equation (5) are still useful in that they provide upper bounds for the critical deactivation rates in the realized network dynamics.

Finally, we propose that the general approach of introducing compartments for the edge dynamics discussed in this paper is the more natural approach when modeling adaptive networks. Specifically, when considering the spread of infectious diseases in which there is human behavior in the form of quarantining, contact tracing, reconnecting, etc. it is important to consider the dynamics of the connections themselves, i.e. the edges. The alternative approach of introducing new node states as compartments does not capture how the topology of the connections themselves changes during the epidemic. Indeed, this discrepancy is captured in our model due to the existence of parameters in addition to $R_{0}$ which depend nonlinearly on the average node degree and also govern the severity of the epidemic.

## Appendix

In this appendix we briefly derive the moment closure given by Equation (4) following the derivation given on page 124 of [21]. First, in a network with a average node degree $\langle k\rangle$, it follows that $\langle k\rangle B$ is equal to the expected number of edges containing a node of status $B$ and thus $[A B] /(\langle k\rangle B)$ and $[B C] /(\langle k\rangle B)$ correspond to the expected proportion of edges which start at a status $B$ node that are of type $[A B]$ or $[B C]$ respectively. Therefore, if we are given that a node $B$ is connected to two other nodes then the probability that the three nodes forms a triple link of type $[A B C]$ is approximately given by $[A B][B C] /(\langle k\rangle B)^{2}$. Therefore, since the number of ways to choose the edges connecting to $B$ is given by $\langle k\rangle(\langle k\rangle-1)$, it follows that the probability that a triple link a node status of $B$ at its center is of type $[A B C]$ is equal to $\langle k\rangle(\langle k\rangle-1)([A B][B C])(\langle k\rangle[B])^{2}$. Finally, we calculate the expected value of $[A B C]$ triples by multiplying by the proportion of $B$ nodes to obtain the following moment closure approximation:

$$
[A B C] \approx \frac{\langle k\rangle-1}{\langle k\rangle} \frac{[A B][B C]}{B} .
$$

## Acknowledgements

H.S. and J.G. acknowledge the 2020 American Institute of Mathematics online summer program entitled Dynamics and data in the COVID-19 pandemic in which some of the background research for this project was conducted. H.S. was a student in this program and J.G. an organizer. J.G. acknowledges the support of an Archie award and a Sterge Faculty Fellowship at Wake Forest University which both provided funding for this project.

## Author Contributions

H.S. and J.G. developed the theoretical formalism and performed the analytic calculations. H.S. performed the numerical simulations. All the authors discussed the results, contributed to writing and read and approved the final manuscript.

## References

[1] Linda JS Allen, Fred Brauer, Pauline Van den Driessche, and Jianhong Wu. Mathematical epidemiology, volume 1945. Springer, 2008.
[2] Thomas J Bollyky, Lawrence O Gostin, and Margaret A Hamburg. The equitable distribution of COVID-19 therapeutics and vaccines. JAMA, 2020.

[3] Giovanni Bonaccorsi, Francesco Pierri, Matteo Cinelli, Andrea Flori, Alessandro Galeazzi, Francesco Porcelli, Ana Lucia Schmidt, Carlo Michele Valensise, Antonio Scala, Walter Quattrociocchi, et al. Economic and social consequences of human mobility restrictions under COVID-19. Proceedings of the National Academy of Sciences, 117(27):15530-15535, 2020.
[4] Fred Brauer. Mathematical epidemiology: Past, present, and future. Infectious Disease Modelling, 2(2):113-127, 2017.
[5] Fred Brauer, Carlos Castillo-Chavez, and Zhilan Feng. Mathematical models in epidemiology. Springer, 2019.
[6] Merlin Chowkwanyun and Adolph L Reed Jr. Racial health disparities and COVID-19-caution and context. New England Journal of Medicine, 2020.
[7] Güven Demirel, Edmund Barter, and Thilo Gross. Dynamics of epidemic diseases on a growing adaptive network. Scientific Reports, 7:42352, 022017.
[8] Odo Diekmann, Johan Andre Peter Heesterbeek, and Johan AJ Metz. On the definition and the computation of the basic reproduction ratio r 0 in models for infectious diseases in heterogeneous populations. Journal of mathematical biology, 28(4):365-382, 1990.
[9] Scott L Feld. Why your friends have more friends than you do. American journal of sociology, 96(6):1464-1477, 1991.
[10] Seth Flaxman, Swapnil Mishra, Axel Gandy, H Juliette T Unwin, Thomas A Mellan, Helen Coupland, Charles Whittaker, Harrison Zhu, Tresnia Berah, Jeffrey W Eaton, et al. Estimating the effects of nonpharmaceutical interventions on COVID-19 in europe. Nature, 584(7820):257-261, 2020.
[11] Miguel A Fuentes and Marcelo N Kuperman. Cellular automata and epidemiological models with spatial dependence. Physica A: Statistical Mechanics and its Applications, 267(3-4):471-486, 1999.
[12] Joshua R Goldstein and Ronald D Lee. Demographic perspectives on the mortality of COVID-19 and other epidemics. Proceedings of the National Academy of Sciences, 117(36):22035-22041, 2020.
[13] Thilo Gross, Carlos J Dommar D'Lima, and Bernd Blasius. Epidemic dynamics on an adaptive network. Physical Review Letters, 96(20), May 2006.
[14] Thilo Gross and Hiroki Sayama. Adaptive networks. In Adaptive networks, pages 1-8. Springer, 2009.
[15] Herbert W Hethcote. The mathematics of infectious diseases. SIAM review, 42(4):599-653, 2000.
[16] Manal M Hikal. Dynamic properties for a general seiv epidemic model. SIAM Review, 2(1):26-36, 2014.
[17] Matt J Keeling and Ken TD Eames. Networks and epidemic models. Journal of the royal society interface, 2(4):295-307, 2005.
[18] Matt J Keeling and Pejman Rohani. Modeling infectious diseases in humans and animals. Princeton University Press, 2011.
[19] William Ogilvy Kermack and Anderson G McKendrick. A contribution to the mathematical theory of epidemics. Proceedings of the royal society of london. Series A, Containing papers of a mathematical and physical character, 115(772):700-721, 1927.
[20] Istvan Z Kiss, Jackie Cassell, Mario Recker, and Péter L Simon. The impact of information transmission on epidemic outbreaks. Mathematical biosciences, 225(1):1-10, 2010.
[21] István Z Kiss, Joel C Miller, Péter L Simon, et al. Mathematics of epidemics on networks. Cham: Springer, 598, 2017.
[22] Thomas G Kurtz. Limit theorems for sequences of jump markov processes approximating ordinary differential processes. Journal of Applied Probability, 8(2):344-356, 1971.
[23] Cato T Laurencin and Aneesah McClinton. The COVID-19 pandemic: a call to action to identify and address racial and ethnic disparities. Journal of racial and ethnic health disparities, pages 1-5, 2020.
[24] Vincent Marceau, Pierre-André Noël, Laurent HébertDufresne, Antoine Allard, and Louis J Dubé. Adaptive networks: Coevolution of disease and topology. Physical Review E, 82(3):036116, 2010.
[25] Maia Martcheva. An introduction to mathematical epidemiology, volume 61. Springer, 2015.
[26] MATLAB. R2021a (version 9.10.0). The MathWorks Inc., Natick, Massachusetts, 2021.
[27] Cameron Nowzari, Victor M Preciado, and George J Pappas. Analysis and control of epidemics: A survey of spreading processes on complex networks. IEEE Control Systems Magazine, 36(1):26-46, 2016.
[28] Jianyin Qiu, Bin Shen, Min Zhao, Zhen Wang, Bin Xie, and Yifeng Xu. A nationwide survey of psychological distress among chinese people in the COVID-19 epidemic: implications and policy recommendations. General psychiatry, 33(2), 2020.
[29] Guillaume Rousseau, Bruno Giorgini, Roberto Livi, and Hugues Chaté. Dynamical phases in a cellular automaton model for epidemic propagation. Physica D: Nonlinear Phenomena, 103(1-4):554-563, 1997.
[30] Reuven Y Rubinstein and Dirk P Kroese. Simulation and the Monte Carlo method, volume 10. John Wiley \& Sons, 2016.
[31] Ira B Schwartz and Leah B Shaw. Rewiring for adaptation. Physics, 3(17), 2010.
[32] Leah B Shaw and Ira B Schwartz. Fluctuating epidemics on adaptive networks. Phys. Rev. E, 77:066101, Jun 2008.
[33] Leah B Shaw and Ira B Schwartz. Enhanced vaccine control of epidemics in adaptive networks. Physical Review E, 81(4):046120, 2010.
[34] Maxim S Shkarayev, Ilker Tunc, and Leah B Shaw. Epidemics with temporary link deactivation in scalefree networks. Journal of Physics A: Mathematical and Theoretical, 47(45):455006, 2014.
[35] Lu Tang, Yiwang Zhou, Lili Wang, Soumik Purkayastha, Leyao Zhang, Jie He, Fei Wang, and Peter X-K Song. A review of multi-compartment infectious disease models. International Statistical Review, 88(2):462-513, 2020.
[36] Ilker Tunc, Maxim S Shkarayev, and Leah B Shaw. Epidemics in adaptive social networks with temporary link deactivation. Journal of statistical physics, 151(1):355-366, 2013.
[37] Pauline Van den Driessche and James Watmough. Reproduction numbers and sub-threshold endemic equilibria for compartmental models of disease transmission. Mathematical biosciences, 180(1-2):29-48, 2002.
[38] Zander S Venter, Kristin Aunan, Sourangsu Chowdhury, and Jos Lelieveld. Covid-19 lockdowns cause global air pollution declines. Proceedings of the National Academy of Sciences, 117(32):18984-18990, 2020.
[39] Duncan J Watts and Steven H Strogatz. Collective dynamics of 'small-world'networks. nature, 393(6684):440-442, 1998.
[40] Dirk Witteveen and Eva Velthorst. Economic hardship and mental health complaints during COVID-19. Proceedings of the National Academy of Sciences, 2020.
[41] Elizabeth Wrigley-Field. US racial inequality may be as deadly as COVID-19. Proceedings of the National Academy of Sciences, 117(36):21854-21856, 2020.

