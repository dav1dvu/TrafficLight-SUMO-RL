# Implementing Traffic Signal Optimal Control by Multiagent Reinforcement Learning 

Jiong Song<br>Yunnan Jiao Tong Vocational and technical College<br>Kunming, 650101, China

Zhao Jin, WenJun Zhu<br>Yunnan University<br>Kunming, 650091, China


#### Abstract

In urban traffic environment, the traffic flow is more difficult to be predicted properly because the interaction and intertwinement among multiple crossroads, which makes preset traffic control model can not keep always high performance in all traffic situations. Considering the capability of autonomous learning being inherent in reinforcement learning, we propose a multiagent reinforcement learning based traffic signal control method. Without preset control model, multiple collaborative agents can learn the optimal control policy corresponding real traffic situation. The experiment results demonstrate the applicability and effectiveness of our approach.


Keywords- traffic signal control; multi-agent reinforcement learning; autonomous learning; multi-crossroads urban traffic; traffic flow

## I. Introduction

To implement intelligent traffic signal control is one of the low cost ways for reducing traffic congestion and improving traffic efficiency [1]. But to model the traffic flow is still very difficult, because it is time-varying and stochastic, especially in multi-crossroads urban traffic environment. A preset traffic control model is impossible to fulfill all traffic situations. So more attentions are paid to machine learning on real time traffic flow control [2] [3] [4]. In all these methods of machine learning, reinforcement learning gets more focus, because the capability of autonomous learning, which makes agent can perceive the varying condition and self-adaptively adjust the control policy in order to correspond to traffic conditions.

A Q-learning based adaptive traffic signal control for minimizing delay time is proposed in [2], but only one crossroad is considered. Salkham [3] presented a Reinforcement Learning framework for traffic control optimization, but existing more dependency on hardware infrastructure. Li[4] proposed an adaptive dynamic programming schema to implement multi-crossroads traffic signal intelligent control, but the interaction and intertwined among multiple crossroads are not discussed in detail. Some similar works can be found in [5] [6] [7]. These works express to use the autonomous learning property of reinforcement learning to solve the time-varying traffic flow problem has been one of research focus in intelligent traffic signal control[8]. But some problems keep open and are not discussed in detail.

In this work, we present a multiagent reinforcement learning based multi-crossroads traffic signal control model. First, we define the multiagent reinforcement learning model for the multi-crossroads traffic signal control problem, which include state space, goal state, action, and training episode, to give complete problem description in reinforcement learning language. Then, the multiagent reinforcement learning algorithm to discover the optimal policy for multi-crossroad traffic signal control is presented. The optimal traffic signal control policy is the policy to make all vehicles can leave the urban traffic network which constructed by multiple crossroads in the shortest time. At last, in the simulation environment, we compare the time of all vehicles to leave the urban traffic network between conventional fixed-time control and multiagent reinforcement learning based adaptive control to demonstrate the affectivity of our approach.

## II. The reinforcement learning model for the MULTI-CROSSROADS TRAFFIC SIGNAL CONTROL PROBLEM

First we give the multiagent reinforcement learning model description for the multi-crossroad traffic signal control problem.

In our model, an urban traffic network is constructed by multiple crossroads, for example, Figure. 1 shows a traffic network constructed by 6 crossroads, and it is also the simulation environment we implemented. Of course, the traffic network can be enlarged by more crossroads.

The goal of traffic signal control is make these vehicles on the crossroads to leave traffic network safely and quickly. It is obvious that the vehicles on the crossroads are time-varying and stochastic. The preset control model is impossible to adapt all traffic flows, and this is also the reason we take multiagent reinforcement learning method, which can learn autonomously the optimal policy according to real-time traffic flow.

In traffic signal control, a phase is time interval that a signal lamp are lighting continuously, for example, a lighting red lamp time interval or a lighting green lamp time interval both are phase. By switching the different phase in a reasonable time interval to make vehicles cross the crossroad in shorter time is the major goal of traffic signal control. For example, when the vehicles in east west direction is more than the vehicles in south north direction, then the green lamp phase on the east west direction should be long than the red lamp phase.

![](https://cdn.mathpix.com/cropped/d19c79bd-4a5c-4331-aeaa-71ed924c96b2-2.jpg?height=1165&width=1726&top_left_y=178&top_left_x=155)
Figure 1. The traffic network constructed by 6 cross-roads in the urban traffic simulation environment

Usually the phase time interval is the integer times of a shortest phase time interval, noted as "MinPT". For example, if MinPT=30 second, then the phase time interval should be 30 second, 60 second, 90 second, or 120 second, and so on.

According to the description of traffic signal control problem, the vehicle numbers on all crossroads are combined to be a state, and represent a traffic flow shot. The control goal is to make all vehicles leaving the urban traffic network in shorter time, so when the numbers of every crossroad in the traffic network equal to zero, then the goal state is reached. After finish each shortest phase time interval, control agent can select to light red lamp or green lamp. When one direction is set to light green lamp, then another direction must be set to light red lamp, because only one direction's vehicles can pass in one time. So the action after each shortest phase time interval is just to set one direction's green lamp, because another direction must be red lamp.

The whole training episode can be described as: After finish each shortest phase time interval, control agent select randomly one direction to light green lamp(another direction to light red lamp) to permit vehicles pass or not, and reach another state, then select next action, until all vehicles leave the traffic network(reach the goal state). This process is called a training episode. Fig. 2 shows the state and action in a traffic network of two crossroads.

State:
I11 WL=005 WS=012 NL=014 NS=011 EL=000 ES=000 SL=002 SS=015
$112 \mathrm{WL}=000 \mathrm{WS}=000 \mathrm{NL}=001 \mathrm{NS}=015 \mathrm{EL}=004 \mathrm{ES}=0.4 \mathrm{SL}=014 \mathrm{SS}=003$
Action.
I11 setHStraight
I12 setHS raight

Figure 2. The state and action of traffic control problem
III. The Multiagent Reinforcement Learning Algorithm to Find the Optimal Policy for Multi-Crossroads Traffic Signal Control

We use the most widely used reinforcement learning method: Q-learning [9] to implement the algorithm to find the optimal policy for multi-crossroads traffic signal control. Algorithm 1 gives the formal procedure to find the optimal policy.

| State: |
| :--- |
| I11 WL=005 WS=012 NL=014 NS=011 EL=000 ES=000 SL=002 SS=015 I12 WL=000 WS=000 NL=001 NS=015 EL=004 ES=004 SL=014 SS=003 |
| Action: <br> I11 setHStraight I12 setHStraight |
| State: <br> I11 WL=000 WS=000 NL=011 NS=000 EL=002 ES=000 SL=000 SS=010 $112 \mathrm{WL}=005 \mathrm{WS}=000 \mathrm{NL}=000 \mathrm{NS}=001 \mathrm{EL}=000 \mathrm{ES}=000 \mathrm{SL}=013 \mathrm{SS}=000$ |
| Action: <br> I11 setHLeft I12 setHLeft |
| State: <br> 111 WL=000 WS=000 NL=003 NS=000 EL=001 ES=008 SL=000 SS=000 $112 \mathrm{WL}=003 \mathrm{WS}=008 \mathrm{NL}=000 \mathrm{NS}=000 \mathrm{EL}=000 \mathrm{ES}=000 \mathrm{SL}=005 \mathrm{SS}=000$ |
| Action: <br> I11 setVLeft I12 setHStraight |
| ![](https://cdn.mathpix.com/cropped/d19c79bd-4a5c-4331-aeaa-71ed924c96b2-3.jpg?height=560&width=394&top_left_y=1861&top_left_x=367) <br> 5 <br> 5 |

Figure. 3 The optimal policy in 2 crossroads traffic network

Algorithm. 1 Finding the optimal policy for traffic signal control problem by multiagent reinforcement learning

Create null list: trajectory
Create null list: State-List
Create null set: State-Cluster
For each $s, a$ initialize the table entry $\hat{Q}(s, a)$ to zero
Observe the current state $S$
Add $s$ into trajectory
Repeat
Select an action $a$ and execute it
Receive immediate reward $r$
Observe the current state $s^{\prime}$
Add $s^{\prime}$ into trajectory
Let State-List ← the reverse of trajectory
Update the table entry for $\hat{Q}(s, a)$ as follows:

$$
\hat{Q}(s, a) \leftarrow r+\gamma \max _{a^{\prime}} \hat{Q}\left(s^{\prime}, a^{\prime}\right)
$$

For each list cur_list in State-Cluster do
Let $\mathrm{i} \leftarrow 2$
While $\mathrm{i}<$ the length of cur_list
Let $s^{\text {pre }} \leftarrow$ cur_list [i-1]
Let $s^{\text {now }} \leftarrow$ cur_list [i]
Let $a^{*} \leftarrow$ the action agent takes when it move from $s^{\text {now }}$ to $s^{\text {pre }}$

$$
\hat{Q}\left(s^{\text {now }}, a^{*}\right) \leftarrow r+\gamma \max _{a^{\prime}}\left(s^{\text {pre }}, a^{\prime}\right)
$$

Let $\mathrm{i} \leftarrow \mathrm{i}+1$
End while
End for

$$
s \leftarrow s^{\prime}
$$

Until all table entry $\hat{Q}(s, a)$ are convergent

Fig. 3 gives the optimal policy in the traffic network of two crossroads. From fig.3, it is obvious that the green lamp time in south north direction is longer than the green lamp time in east west direction, because the vehicle numbers in south north direction is greater than the vehicle numbers in east west direction. By algorithm 1, the control agent can adapt its control policy to correspond the real time traffic situation to implement self-adaptive control.

## IV. Experiment

In urban traffic simulation environment, we compare the time of all vehicles to leave the urban traffic network between conventional fixed-time control and multiagent reinforcement learning based adaptive control in 30 times different traffic situation. The result is shown in Fig.4. From the compare diagram, the time of all vehicles to leave the traffic network can be reduced by 20-30\% when adopt the optimal policy found by the multiagent reinforcement learning based traffic signal control method, when compared with the conventional fixed-time traffic signal control method. The result shows our method can significantly reduce the time of all vehicles to leave the urban traffic network even in such a small traffic network.

![](https://cdn.mathpix.com/cropped/d19c79bd-4a5c-4331-aeaa-71ed924c96b2-4.jpg?height=726&width=861&top_left_y=461&top_left_x=1089)
Figure4. The comparison between traditional control and multiagent reinforcement learning based control

## V. Conclusions

In this work, we propose a multiagent reinforcement learning based traffic signal control method. We define the multiagent reinforcement learning model of the traffic signal control problem, and propose the algorithm for discovering the optimal policy. We also implement a simulation environment to demonstrate obviously the control effect of our method, and the experiment results show our methods can significantly reduce the time of all vehicles to leave the urban traffic network.

## Acknowledgment

This work was supported by Yunnan Province Education Department Science Foundation (NO.2010Y249).

## References

[1] A.L.C.Bazzan, Opportunities for multi-agent systems and multi-agent reinforcement learning in traffic control, Autonomous agent multi-agent systems, 18, 342-375,2009.
[2] Lu Shou feng, Liu Ximin, Dai Shiqiang. Q-learning for adaptive traffic signal control based on delay minimization strategy. International Conference on Networking, Sensing and Control. In Proceedings of ICNSC'2008. pp.687-691
[3] A.Salkham, R.Cunningham, A.Garg, and V.Cahill, A Collaborative Reinforcement Learning Approach to Urban Traffic Control Optimization, In: The 2008 International Conference on Web Intelligence and Intelligent Agent Technology, Vol.2, 560-566, 2008.

[4] Li T, Zhao D B, Yi J Q. Adaptive dynamic programming for multicrossroads traffic signal intelligent control. In: Proceedings of the 11th IEEE International Conference on Intelligent Transportation Systems. Beijing, China: IEEE, 2008. 286-291
[5] Cai C. An approximate dynamic programming strategy for responsive traffic signal control. In: Proceedings of IEEE International Symposium on Approximate Dynamic Programming and Reinforcement Learning. Honolulu, USA: IEEE, 2007. 303-310
[6] A.L.C.Bazzan, D.Oliveira , B.C.Silva, Learning in groups of traffic signals, Engineering Applications of Artificial Intelligence, Vol.23, No.4, 560-568, 2010.
[7] G.Balan, S. Luke, History-based traffic control, Proceedings of the fifth international joint conference on Autonomous agents and multiagent systems, Hakodate, Japan, 973-980, 2006.
[8] T.L.Thorpe, C.W.Anderson, Traffic Light Control Using SARSA with Three State Representations[Z], Technical report, IBM Corporation, Boulder, 1996
[9] C.J.Watkins, Q-Learning, Machine Learning,Vol.8, 279-292, 1992.
