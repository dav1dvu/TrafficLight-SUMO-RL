![](https://cdn.mathpix.com/cropped/ae282d68-6598-42fb-b135-035ddc804493-01.jpg?height=509&width=633&top_left_y=286&top_left_x=199)

On Pseudo-Games
Author(s): Alfredo Banos
Source: The Annals of Mathematical Statistics, Vol. 39, No. 6 (Dec., 1968), pp. 1932-1945
Published by: Institute of Mathematical Statistics
Stable URL: http://www.jstor.org/stable/2239292
Accessed: 08/12/2010 10:33

Your use of the JSTOR archive indicates your acceptance of JSTOR's Terms and Conditions of Use, available at http://www.jstor.org/page/info/about/policies/terms.jsp. JSTOR's Terms and Conditions of Use provides, in part, that unless you have obtained prior permission, you may not download an entire issue of a journal or multiple copies of articles, and you may use content in the JSTOR archive only for your personal, non-commercial use.

Please contact the publisher regarding any further use of this work. Publisher contact information may be obtained at http://www.jstor.org/action/showPublisher?publisherCode=ims.

Each copy of any part of a JSTOR transmission must contain the same copyright notice that appears on the screen or printed page of such transmission.

JSTOR is a not-for-profit service that helps scholars, researchers, and students discover, use, and build upon a wide range of content in a trusted digital archive. We use information technology and tools to increase productivity and facilitate new forms of scholarship. For more information about JSTOR, please contact support@jstor.org.

# ON PSEUDO-GAMES ${ }^{1}$ 

By Alfredo Baños ${ }^{2}$<br>San Fernando Valley State College

1. Introduction and summary. In the definition of a two-person zero-sum game given by Von Neumann and Morgenstern it is assumed that both players know the rules of the game (e.g., the game tree, the information sets as well as the distributions of the ensuing payoffs for given strategy choices, etc.). We use the term pseudo-game to denote the case where at least one player does not have complete information. ${ }^{3}$

In this paper we restrict our attention to those pseudo-games in which player I, say, is only aware of his set of pure strategy choices (assumed to contain $m$ elements: $2 \leqq m<\infty$ ) and not of player II's strategy choices (assumed to have uniformly bounded second moments). Player II is assumed to have complete information. More precisely, we shall study pseudo-games $G$ that have the format given below:

Let $A=\left\{a_{1}, \cdots, a_{m}\right\}$ denote the pure strategy choices of player I. Denote by $A^{*}$ the set of probability distributions $p$ over $A$ (player I's mixed strategy choices). We sometimes write $p$ in the form $(p(1), \cdots, p(m)), \sum_{j=1}^{m} p(j)=1$, and $p(j) \geqq 0$, with the interpretation that when player I uses $p$ he will play $a_{j}$ with probability $p(j)$. Any element of $A^{*}$ that assigns mass 1 to some $a \varepsilon A$ will be simply denoted by $a$.

Let $B$ denote the set (not necessarily finite) of pure strategies for player II. Let $\mathcal{B}$ be a fixed $\sigma$-field of subsets of $B$ and denote by $B^{*}$ the set of all probability distributions $q$ over $\mathscr{B}$ (player II's mixed strategies). We assume that $\mathbb{B}$ contains all single point sets of $B$, so that $B^{*}$ contains all finite probability distributions over $B$. We postulate that we are given for each pair $(a, b)$ in the product space $A \times B$ a distribution $P_{(a, b)}$ on the real line which represents the distribution of the loss incurred by player I (or gain by player II) if $a \varepsilon A$ is the strategy choice of I and $b \varepsilon B$ is the strategy choice of II.

Contrary to the usual practice, the payoff for given pure strategy choices is thus allowed to be random. We do this in order that our main results may be proved in greater generality. An example of a pseudo-game with random payoffs is given in Section 2.

[^0]The distributions $P_{(a, b)}$ are assumed to have uniformly bounded second moments. For each $a \varepsilon A$, and fixed Borel set $C, P_{(a, \cdot)}(C)$ is assumed to be $\mathcal{B}$-measurable. For each pair $(a, b) \varepsilon A \times B$, let $X_{(a, b)}$ be a random variable having $P_{(a, b)}$ as its distribution. Suppose that players I and II are using strategies $p$ and $q$, respectively. They can determine the payoff of the pseudo-game by first selecting an $a \varepsilon A$ and a $b \varepsilon B$ according to the distributions $p$ and $q$, respectively, and then treating an observed value of $X_{(a, b)}$ as the payoff.

For every pair of strategies $(p, q)$ that players I and II may use we define the expected value of the payoff $R(p, q)$ by means of the equation ${ }^{4}$ :

$$
R(p, q)=\sum_{j=1}^{m} p(j) \int\left[\int x d P_{\left(a_{j}, b\right)}(x)\right] d q(b)
$$

We are assuming that player I is only aware of the set $A$, while player II has complete information. However, by assuming instead that player I is also aware of the set $B$ as well as the distributions $P_{(a, b)},(a, b) \varepsilon A \times B$, we can associate with every such pseudo-game $G$ a game with complete information $G^{\prime}$. Such concepts as "value" and "minimax strategy" do not carry over to pseudo-games. However by the minimax theorem, since $A$ is assumed finite, every such game $G^{\prime}$ will have a value $v_{G}$ and player I will have a minimax strategy $p^{\prime}$ :

$$
v_{G}=\sup _{q \varepsilon B^{*}} R\left(p^{\prime}, q\right)=\inf _{p \varepsilon A^{*}} \sup _{q \varepsilon B^{*}} R(p, q)=\sup _{q \varepsilon B^{*}} \inf _{p \varepsilon A^{*}} R(p, q) \text {. }
$$

Suppose now that players I and II are playing a sequence of identical pseudogames of the type we have been describing; i.e., they play one game, observe their losses and play the same game again (with possibly different strategy choices), continuing in this manner ad-infinitum. We shall refer to the individual games that make up the sequence as the subgames of the sequence. When playing such a sequence of pseudo-games a strategy for player I would be a rule $P$ that would tell him for every $j$, as a function of his past plays (mixed strategy choices) and losses what mixed strategy to play during the $j$ th subgame; a strategy for player II would be a rule $Q$ that would tell him for every $j$, as a function of his own, and his opponent's past plays and losses, what mixed strategy $q$ to play during the $j$ th subgame of the sequence. We are thus allowing player II to know what plays player I has made, but we are not granting I the same favor.

Among the rules $P$ available to player I we define a special class of rules to be called rules constant on intervals. If $x$ is any real number let $[x]$ denote the largest integer that is less than or equal to $x$. For every $\alpha>1$, let $\Pi(\alpha)=$ $\left(I_{1}(\alpha), I_{2}(\alpha), \cdots, I_{n}(\alpha), \cdots\right)$ denote the partition on the set I of positive integers defined by the equations:

$$
\begin{aligned}
I_{n}(\alpha)=\left\{\left(\sum_{k=1}^{n-1}\left[k^{\alpha}\right]\right)+1,\left(\sum_{k=1}^{n-1}\left[k^{\alpha}\right]\right)+2, \cdots,\right. & \left.\sum_{k=1}^{n}\left[k^{\alpha}\right]\right\} ; \\
& n=1,2,3, \cdots .
\end{aligned}
$$

For example, $I_{1}(2)=\{1\}, I_{2}(2)=\{2,3,4,5\}, I_{3}(2)=\{6,7, \cdots, 14\}$; etc. We

[^1]shall refer to $I_{n}(\alpha)$ as the $n$th interval of the partition $\Pi(\alpha)$. Note that the cardinality of $I_{n}(\alpha)$ is $\left[n^{\alpha}\right]$. Let us suppose that player I is using some rule $P$ that assigns, with probability 1 , the same mixed strategy to the $i$ th subgame as it does to the $j$ th subgame whenever $i$ and $j$ belong to the same interval $I_{n}(\alpha)$, $n=1,2,3, \cdots$. In this case we say that $P$ is constant on intervals. Thus if we say that player I is to play a certain strategy $p$ during the $n$th interval of a partition $\Pi(\alpha)$, we mean that he is to play $p$ during every subgame whose index belongs to $I_{n}(\alpha)$. The particular strategy that player I uses in the $n$th interval (a random variable depending on plays and losses occurring prior to the $n$th interval) will be denoted by $p_{n}$.

For $j=1,2,3, \cdots, N, \cdots$ let $X_{j}$ represent the loss incurred by player I during the $j$ th subgame. Note that the sequence $\left\{X_{n}\right\}$ is a discrete stochastic process whose index set is the set I of positive integers and whose law of evolution is determined by the distributions $P_{(a, b)}$ and by the rules $P$ and $Q$ that the players use. The first objective of this paper is to prove:

Theorem. Suppose players I and II are playing a sequence of identical pseudogames $G$ satisfying (i) and (ii):

(i) Player I has $m \geqq 2$ pure strategy choices.
(ii) The distributions $P_{(a, b)}$ have uniformly bounded second moments and for each $a \varepsilon A$ and every Borel set $C, P_{(a, \cdot)}(C)$ is $\mathcal{B}$-measurable. Then there exists a class of rules $\{P\}_{m}$ for player I such that for all rules $Q$ that player II may use we have:
$$
P_{\mathcal{E}}\{P\}_{m} \Rightarrow \operatorname{Pr}\left(\limsup _{N \rightarrow \infty} N^{-1} \sum_{j=1}^{N} X_{j} \leqq v_{G} \mid P, Q\right)=1 .
$$

We will show, that is, that the player with incomplete information can do as well asymptotically as he could if he had complete information.

The members of $\{P\}_{m}$ will all be constant on intervals. Our second objective will be to seek a strong convergence rate for $N^{-1} \sum_{j=1}^{N} X_{j}$. In the course of achieving this goal we will show that a good partition is obtained by setting $\alpha$ equal to $(m+2) / m$.
2. Examples. A good poker player gains information about an opponent's strategies by observing his eccentricities: his hesitations, his apparent nervousness or calm, the way he holds his cards, etc. Because a player may not be aware of his eccentricities poker is, from this viewpoint, an example of a pseudo-game.

The following is a more concrete example: Consider first a game of matching pennies: players I and II's possible plays being $H$ or $T$ (head or tail). Suppose player I pays player II one unit if the sides of the coins match, and incurs no loss otherwise. A strategy for player I would be a number $\pi(0 \leqq \pi \leqq 1)$, with the interpretation that when he uses $\pi$ he will play $H$ with probability $\pi$. A minimax strategy for player I would be $\pi=\frac{1}{2}$ and the value of the game is $\frac{1}{2}$. Suppose now that player II is a very perceptive opponent and is gaining information from player I's eccentricities. More precisely, let us suppose that player I initiates the game by playing either $H$ or $T$. After I's play, Nature (a third player who operates as player II's spy) will play either $\theta_{1}$ or $\theta_{2}$. We assume that $P\left(\theta_{1} \mid H\right)$
$=P\left(\theta_{2} \mid H\right)=\frac{1}{2}$ and that $P\left(\theta_{1} \mid T\right)=1=1-P\left(\theta_{2} \mid T\right)$; but this information as well as Nature's actual play in any particular instance will be known only by player II. Player II observes Nature's play and proceeds to play either $H$ or $T$. As before, we let $\pi$ denote a mixed strategy choice for player I. A strategy for player II would now be a pair of numbers $(p, q)(0 \leqq p \leqq 1$ and $0 \leqq q \leqq 1)$, with the interpretation that when he uses $(p, q)$ he will play $H$ with probability $p(q)$ if he observes $\theta_{1}\left(\theta_{2}\right)$. $(p, q)$ is known as a test in statistical parlance. Some of the payoffs for given pure strategy choices are random. Thus if player II uses $(0,1)$ and player I plays $H$, the payoff will be 1 with probability $\frac{1}{2}$ and 0 with probability $\frac{1}{2}$. For this example the risk function $R(\pi,(p, q))$ for player I (his expected loss) can be computed as follows:

$$
\begin{aligned}
R(\pi,(p, q))= & \operatorname{Pr}((H, H) \mid(\pi,(p, q)))+\operatorname{Pr}((T, T) \mid(\pi,(p, q))) \\
= & \pi\left[P\left(\theta_{1} \mid H\right) p+P\left(\theta_{2} \mid H\right) q\right] \\
& +(1-\pi)\left[P\left(\theta_{1} \mid T\right)(1-p)+P\left(\theta_{2} \mid T\right)(1-q)\right] \\
= & \frac{1}{2} \pi(p+q)+(1-\pi)(1-p) .
\end{aligned}
$$

Suppose, only for the moment, that player I is also aware of Nature's sample space and of the probabilities $P\left(\theta_{i} \mid H\right)$ and $P\left(\theta_{i} \mid T\right)$ for $i=1,2$. Under this added condition, our example becomes a game in the Von Neumann-Morgenstern sense. The value of the game is $v=\frac{2}{3}$ and $\pi=\frac{2}{3}$ is a minimax strategy for player I.

Player I, by observing his losses over such a sequence of pseudo-games might begin to suspect that he is divulging information to his opponent in one way or another. He knows that $\pi=\frac{1}{2}$ is a minimax strategy in the ordinary game of matching pennies, and this fact might lead him to believe that $\pi=\frac{1}{2}$ would still be a reasonable strategy in the more general case that we have been examining. However, if in this example, player I uses $\pi=\frac{1}{2}$, then player II can use the pure strategy $(0,1)$ and we will have:

$$
R\left(\frac{1}{2},(0,1)\right)=\frac{1}{2} \cdot \frac{1}{2} \cdot 1+\frac{1}{2} \cdot 1=\frac{3}{4}>\frac{2}{3} .
$$

Player I will begin to suspect that he is playing a pseudo-game when it appears to him that although he is playing what he thinks is his minimax strategy, $\pi=\frac{1}{2}$, he is losing more than half the time. The question is what can he do about it? It is clear (to player II) that player I's average loss can be kept to at least $\frac{2}{3}$. The results of this paper show that player I has a strategy that keeps the limiting average loss to at most $\frac{2}{3}$.
3. The class of rules $\{P\}_{m}$. We begin by giving some preliminary definitions. Let $S_{k}(k=1,2,3, \cdots)$ be the set of distributions on $A$ that satisfy for every $j(j=1, \cdots, m)$ the condition that $p(j)=i /\left(2^{k} m\right)$ for some $i \varepsilon\left\{0,1, \cdots, 2^{k} m\right\}$. The number of such distributions is:

$$
\Phi_{k}=\binom{2^{k} m+m-1}{m-1} .
$$

Now let $\alpha$ and $\beta$ be two fixed constants. Define the sequence $n_{0}, n_{1}, n_{2}, \cdots$, $n_{k}, \cdots$ by means of the equations:

$$
n_{0}=0, \quad n_{k}=n_{k-1}+\left[\Phi_{k}^{1 / \beta}\right] \quad \text { for } \quad k=1,2,3, \cdots .
$$

The members of $\{P\}_{m}$ are determined by two parameters: $\alpha$ and $\beta$. An arbitrary member of $\{P\}_{m}$ will be denoted as $P(\alpha, \beta)$. We impose two conditions on the parameters:

$$
\text { (i) } \alpha>1, \quad \text { (ii) } 0<\beta<1 \text {. }
$$

Restriction (ii) insures that $n_{k}-n_{k-1}$ is never smaller than $\Phi_{k}$. Condition (i) is necessary for the proof that is presented of Lemmas 5.2 and 5.3.

A rule $P(\alpha, \beta)$ will be constant on the intervals of the partition $\Pi(\alpha)$. For each interval, player I records the mixed strategy he uses for that interval as well as the average loss incurred by him in that interval. For every interval $n, p_{n}$ (the strategy used in the $n$th interval) is determined by $P(\alpha, \beta)$ in the following manner:

Begin by ordering the elements of $S_{k}(k=1,2,3, \cdots)$ in any manner and call the $j$ th member of the sequence $p_{j}{ }^{(k)}$. The members of $S_{k}$ are called the available probabilities for the $k$ th stage (the intervals numbered $n_{k-1}+1$ through $n_{k}$ ). Begin play as follows: During interval $j\left(j=1,2, \cdots, \Phi_{1}\right)$ play $p_{j}{ }^{(1)}$. During those intervals numbered $\Phi_{1}+1$ through $n_{1}$ play any of the available probabilities for the first stage whose greatest recorded average loss incurred in any interval is a minimum. In general, during interval $i\left(i=n_{k-1}+1, \cdots, n_{k-1}+\Phi_{k}\right)$ play $p_{i-n_{k-1}}^{(k)}$. During those intervals numbered $n_{k-1}+\Phi_{k}+1$ through $n_{k}$, play any of the available probabilities for the $k$ th stage whose greatest recorded average loss incurred in any interval after interval $n_{k-1}$ is a minimum.

An example may clarify the ideas. Suppose $m=2, \alpha=2$, and $\beta=\frac{1}{3}$. Then $\Phi_{1}=5$ and $n_{1}=125 . S_{1}=\left\{(1,0),(0,1),\left(\frac{1}{4}, \frac{3}{4}\right),\left(\frac{3}{4}, \frac{1}{4}\right),\left(\frac{1}{2}, \frac{1}{2}\right)\right\}$. Let $p_{i}{ }^{(1)}(i=1$, $\cdots, 5)$ be the $i$ th member of the ordered sequence given above. During the interval $i(i=1, \cdots, 5)$ player I is to play $p_{i}{ }^{(1)}$. Suppose that the average losses incurred by him in each of those intervals were $7^{\frac{1}{2}}, 4.8,2,3$, and $5 / 2$, respectively.

According to our rule during the 6th interval he would play $p_{3}{ }^{(1)}=\left(\frac{1}{4}, \frac{3}{4}\right)$. Suppose that he does this and that the average loss incurred in that interval is -8. For the 7th interval the indicated choice is again $\left(\frac{1}{4}, \frac{3}{4}\right)$. Suppose he plays $p_{3}{ }^{(1)}$ in the 7th interval and that the average loss incurred in that interval is 5/2. For the 8th interval he can choose either $p_{3}{ }^{(1)}$ or $p_{5}{ }^{(1)}$, but suppose that he plays $p_{3}{ }^{(1)}$ again and that the average loss incurred in that interval is $10^{100}$. For the 9th interval the indicated choice is now $p_{5}{ }^{(1)}$ or $\left(\frac{1}{2}, \frac{1}{2}\right)$. And so on, until the 125th interval. Then the whole process begins again; this time using $\Phi_{2}$ and $n_{2}$. He repeats this procedure again and again, ad-infinitum.
4. The method of proof. Define the distance $d$ of any two distributions $p_{1}$ and $p_{2}$ in $A^{*}$ to be:

$$
d\left(p_{1}, p_{2}\right)=\left[\sum_{j=1}^{m}\left(p_{1}(j)-p_{2}(j)\right)^{2}\right]^{\frac{1}{2}} .
$$

Note that under this relation $A^{*}$ is a metric space. For $p \varepsilon A^{*}$, define $F(p)$ by means of the equation:

$$
F(p)=\sup _{q \varepsilon B^{*}} R(p, q) .
$$

The proof of the theorem presented in the introduction depends on the following results:

Lemma 4.1. For all $p_{1}$ and $p_{2}$ in $A^{*}$ we have $\left|F\left(p_{1}\right)-F\left(p_{2}\right)\right| \leqq c d\left(p_{1}, p_{2}\right)$ where $c=m^{\frac{1}{2}} \max _{1 \leqq j \leqq m} \sup _{q \varepsilon B^{*}}\left|R\left(a_{j}, q\right)\right|$.

Proof. Since the distributions $P_{(a, b)}$ are assumed to have uniformly bounded second moments $m^{\frac{1}{2}} \max _{1 \leqq j \leqq m} \sup _{q \varepsilon B^{*}}\left|R\left(a_{j}, q\right)\right|$ is finite and we are able to prove that the function $F$ is Lipschitzian. Assume without loss of generality that $F\left(p_{1}\right) \geqq F\left(p_{2}\right)$. According to (4.2) for every $\epsilon>0$ there exists a $q(\epsilon) \varepsilon B^{*}$ such that $F\left(p_{1}\right)<R\left(p_{1}, q(\epsilon)\right)+\epsilon$. Therefore:

$$
\begin{aligned}
\left|F\left(p_{1}\right)-F\left(p_{2}\right)\right| & =F\left(p_{1}\right)-F\left(p_{2}\right)<\left|R\left(p_{1}, q(\epsilon)\right)-R\left(p_{2}, q(\epsilon)\right)\right|+\epsilon \\
& =\left|\sum_{j=1}^{m} R\left(a_{j}, q(\epsilon)\right)\left(p_{1}(j)-p_{2}(j)\right)\right|+\epsilon \\
& \leqq \max _{1 \leqq j \leqq m} \sup _{q \epsilon B^{*}}\left|R\left(a_{j}, q\right)\right| \sum_{i=1}^{m}\left|p_{1}(i)-p_{2}(i)\right|+\epsilon \\
& \leqq \max _{1 \leqq j \leqq m} \sup _{q \epsilon B^{*}}\left|R\left(a_{j}, q\right)\right| m^{\frac{1}{2}} d\left(p_{1}, p_{2}\right)+\epsilon .
\end{aligned}
$$

Since this relation is valid for all $\epsilon>0$ the theorem is proved.
Lemma 4.2 For every $p \varepsilon A^{*}$ and every $k \geqq 1$ there exists a distribution $g_{p}{ }^{(k)} \varepsilon S_{k}$ such that $d\left(p, g_{p}{ }^{(k)}\right)<2^{-k}$.

Proof. The proof is straightforward but tedious and will therefore be omitted. As no uniqueness is implied by the lemma, for fixed $p \varepsilon A^{*}$ we will let $g_{p}{ }^{(k)}$ simply denote an arbitrary element of $S_{k}$ satisfying $d\left(p, g_{p}{ }^{(k)}\right)<2^{-k}$.

Although the proof of the main results that is to follow depends on many concepts and is necessarily laborious, the basic idea, which we now outline, is quite simple and intuitive. Consider play within the $k$ th stage only. From (1.2) and (4.2) there exists a $p^{\prime} \varepsilon A^{*}$ satisfying $v_{G}=F\left(p^{\prime}\right)=\inf _{p \in A^{*}} F(p)$. Combining Lemmas 4.1 and 4.2 player I knows that for some available probability $g_{p^{\prime}}^{(k)}$, the average loss incurred in any interval in which $g_{p^{\prime}}^{(k)}$ is used will not exceed $v_{G}$ by more than $c 2^{-k}+\epsilon_{k}$ (where $\epsilon_{k}$ is the $k$ th member of a sequence of random variables satisfying $P\left(\limsup _{k \rightarrow \infty} \epsilon_{k}>0\right)=0$, as will be shown by Lemma 5.2). Now player II can trick him into using an inferior strategy by allowing him some early wins and then reap the profits temporarily. But the key point is that player I may use a strategy $p^{\prime \prime}$ other than $g_{p^{\prime}}^{(k)}$ only so long as the average loss incurred in any interval in which $p^{\prime \prime}$ is used is less than or equal to $v_{G}+c 2^{-k}+\epsilon_{k}$. Since the number of available probabilities for the $k$ th stage is $\Phi_{k}$, it is clear that player I will not incur an average loss exceeding $v_{G}$ by more than $c 2^{-k}+\epsilon_{k}$ on more than $\Phi_{k}-1$ intervals. To convince oneself of the plausibility of the theorem presented in the introduction, one has only to note that $\Phi_{k}=o\left(n_{k}-n_{k-1}\right)$, the number of intervals comprising the $k$ th stage.
5. The proof. Throughout this section we assume that players I and II are
playing a sequence of identical pseudo-games $G$ having the format described in the introduction and that the value of the corresponding game $G^{\prime}$ with complete information is $v_{G}$. We assume that player I is using a rule $P(\alpha, \beta) \varepsilon\{P\}_{m}$, for some fixed $m \geqq 2$, as described in Section 3. Except for the discussion of Theorem 5.2, $\alpha$ and $\beta$ are assumed fixed.

Define the constant $M$ as follows:

$$
M=\sup _{(p, q) \in A^{*} \times B^{*}} \sum_{j=1}^{m} p(j) \int\left[\int x^{2} d P_{\left(a_{j}, b\right)}(x)\right] d q(b) .
$$

For $p \varepsilon A^{*}$, define $G(p)$ as follows:

$$
G(p)=\inf _{q \varepsilon B^{*}} R(p, q) .
$$

For $n=1,2,3, \cdots$, and $j=1, \cdots,\left[n^{\alpha}\right]$, let $Y_{n, j}$ denote the loss incurred by player I during the $j$ th subgame of the $n$th interval, so that $\sum_{j=1}^{\left[n^{\alpha}\right]} Y_{n, j}$ denotes the total loss incurred by player I in the $n$th interval. For arbitrary $n$, the random variables $Y_{n, j}$ are not in general independent, since even if player I is using a rule that is constant on intervals, there is no guarantee that player II is behaving in a similar manner. However, because of the way $M, F(p)$, and $G(p)$ were defined, the following important inequalities are immediately forthcoming for all $n$ and $j=1, \cdots,\left[n^{\alpha}\right]$ :

$$
\begin{aligned}
E\left(\left(Y_{n, j}\right)^{2} \mid Y_{n, j-1}, \cdots, Y_{n, 1}\right) & \leqq M \\
G\left(p_{n}\right) \leqq E\left(Y_{n, j} \mid Y_{n, j-1}, \cdots, Y_{n, 1}, p_{n}\right) & \leqq F\left(p_{n}\right)
\end{aligned}
$$

If $j=1$, (5.3) and (5.4) are simply to be read as $E\left(\left(Y_{n, 1}\right)^{2}\right) \leqq M$ and $G\left(p_{n}\right) \leqq$ $E\left(Y_{n, 1} \mid p_{n}\right) \leqq F\left(p_{n}\right)$, respectively.

Lemma 5.1. For $n=1,2,3, \cdots ; 1 \leqq i \leqq\left[n^{\alpha}\right]$, and all $\gamma>0$, there is a positive constant $M^{*}$ satisfying:

$$
\begin{array}{r}
P\left(\sum_{j=i}^{\left[n^{\alpha}\right]} Y_{n, j}>\left(\left[n^{\alpha}\right]-i+1\right) F\left(p_{n}\right)+\gamma \mid Y_{n, i-1}, \cdots, Y_{n, 1}, p_{n}\right) \\
<M^{*}\left(\left[n^{\alpha}\right]-i+1\right) / \gamma^{2}
\end{array}
$$

$$
\begin{aligned}
P\left(\sum_{j=i}^{\left[n^{\alpha}\right]} Y_{n, j}<\left(\left[n^{\alpha}\right]-i+1\right) G\left(p_{n}\right)\right. & \left.-\gamma \mid Y_{n, i-1}, \cdots, Y_{n, 1}, p_{n}\right) \\
& <M^{*}\left(\left[n^{\alpha}\right]-i+1\right) / \gamma^{2} \text { a.s. }
\end{aligned}
$$

Proof. By symmetry it is sufficient to prove (i). Note that if $M_{1}$ and $M_{2}$ are constants satisfying (i) and (ii) respectively, then $M^{*}=\max \left[M_{1}, M_{2}\right]$ will satisfy both assertions. Assume without loss of generality that $F\left(p_{n}\right)=0$, so that (5.4) and (i) are to be read as $G\left(p_{n}\right) \leqq E\left(Y_{n, j} \mid Y_{n, j-1}, \cdots, Y_{n, 1}, p_{n}\right) \leqq 0$ a.s. and $P\left(\sum_{j=i}^{\left[n^{\alpha}\right]} Y_{n, j}>\gamma \mid Y_{n, i-1}, \cdots, Y_{n, 1}, p_{n}\right)<M^{*}\left(\left[n^{\alpha}\right]-i+1\right) / \gamma^{2}$ a.s., respectively. If in addition $i=1$, then (i) is simply to be read as

$$
P\left(\sum_{j=1}^{\left[n^{\alpha}\right]} Y_{n, j}>\gamma \mid p_{n}\right)<M^{*}\left[n^{\alpha}\right] / \gamma^{2} .
$$

$M$, as defined in (5.1), will play the role of $M^{*}$ in assertion (i).
If $X$ is a random variable, we define the random variable $X^{+}$as follows:

$$
X^{+}=X, \quad \text { if } \quad X \geqq 0, \quad X^{+}=0, \quad \text { otherwise. }
$$

Note that if $X$ and $Y$ are random variables, then we have:

$$
(X+Y)^{+} \leqq\left|X^{+}+Y\right| .
$$

We have only to prove:

$$
P\left(\left(\sum_{j=i}^{\left[n^{\alpha}\right]} Y_{n, j}\right)^{+}>\gamma \mid Y_{n, i-1}, \cdots, Y_{n, 1}, p_{n}\right)<M\left(\left[n^{\alpha}\right]-i+1\right) / \gamma^{2} \text { a.s. }
$$

From a trivial extension of Chebyshev's inequality, it is sufficient to prove:

$$
E\left(\left(\left(\sum_{j=i}^{\left[n^{\alpha}\right]} Y_{n, j}\right)^{+}\right)^{2} \mid Y_{n, i-1}, \cdots, Y_{n, 1}, p_{n}\right) \leqq M\left(\left[n^{\alpha}\right]-i+1\right) \text { a.s. }
$$

Now:

$$
E\left(\left(Y_{n, i}^{+}\right)^{2} \mid Y_{n, i-1}, \cdots, Y_{n, 1}, p_{n}\right) \leqq M \quad \text { a.s. } \quad \text { by }
$$

Thus (5.8) is automatic if $i=\left[n^{\alpha}\right]$. If $i<\left[n^{\alpha}\right]$, then for all $k\left(i \leqq k<\left[n^{\alpha}\right]\right)$ we have:

$$
\begin{aligned}
& E\left(\left(\left(\sum_{j=i}^{k+1} Y_{n, j}\right)^{+}\right)^{2} \mid Y_{n, i-1}, \cdots, Y_{n, 1}, p_{n}\right) \\
& \quad \leqq E\left(\left(\left(\sum_{j=i}^{k} Y_{n, j}\right)^{+}+Y_{n, k+1}\right)^{2} \mid Y_{n, i-1}, \cdots, Y_{n, 1}, p_{n}\right) \quad \text { a.s. by }( \\
& \quad=E\left(E \left(\left(\left(\sum_{j=i}^{k} Y_{n, j}\right)^{+}\right)^{2}+2\left(\sum_{j=i}^{k} Y_{n, j}\right)^{+}\left(Y_{n, k+1}\right)\right.\right. \\
& \left.\left.\quad+\left(Y_{n, k+1}\right)^{2}\right) \mid Y_{n, k}, \cdots, Y_{n, i-1}, \cdots, Y_{n, 1}, p_{n}\right) \quad \text { a.s. } \\
& \quad \leqq E\left(\left(\left(\sum_{j=i}^{k} Y_{n, j}\right)^{+}\right)^{2} \mid Y_{n, i-1}, \cdots, Y_{n, 1}, p_{n}\right)+M \quad \text { a.s. }
\end{aligned}
$$

by (5.3) and (5.4).
Hence, by recursion, we have:

$$
E\left(\left(\left(\sum_{j=i}^{k+1} Y_{n, j}\right)^{+}\right)^{2} \mid Y_{n, i-1}, \cdots, Y_{n, 1}, p_{n}\right) \leqq(k-i+2) M \text { a.s. }
$$

Lemma 5.2. If $0<\epsilon<(\alpha-1) / 2$, then

$$
\operatorname{Pr}\left(\sum_{j=1}^{\left[n^{\alpha}\right]} Y_{n, j}>\left[n^{\alpha}\right] F\left(p_{n}\right)+n^{\alpha-\epsilon} \text { i.o. }\right)=0 .
$$

Proof. Set $i=1$, and $\gamma=n^{\alpha-\epsilon}$ in Lemma 5.1. Since $\alpha>1$, according to (3.3), $\sum_{n=1}^{\infty}\left[n^{\alpha}\right] / \gamma^{2}<\infty$. The lemma follows directly from the Borel-Cantelli lemma [3].

Lemma 5.3. There exists a constant $C$ satisfying:

$$
\operatorname{Pr}\left(\max _{k \leqq\left[n^{\alpha}\right]} \sum_{j=1}^{k} Y_{n, j}>C n^{\alpha} \quad \text { i.o. }\right)=0 .
$$

Proof. Let $M^{\prime}=\sup _{(p, q) \varepsilon A^{*} \mathrm{X}^{*}}|R(p, q)|$. Let $n$ and $\gamma>0$ be fixed. Let $n^{*}$ denote the first $i\left(1 \leqq i \leqq\left[n^{\alpha}\right]\right)$ for which $\sum_{j=1}^{n^{*}} Y_{n, j}>2\left(n^{\alpha} M^{\prime}+\gamma\right)$, if such exists. Then:

$$
\begin{aligned}
& P\left(\sum_{j=1}^{\left[n^{\alpha}\right]} Y_{n, j}>\left(\left[n^{\alpha}\right] M^{\prime}+\gamma\right)\right) \\
& \quad \geqq \sum_{i=1}^{\left[n^{\alpha}\right]} P\left(n^{*}=i\right) P\left(\sum_{j=i+1}^{\left[n^{\alpha}\right]} Y_{n, j} \geqq-\left(\left[n^{\alpha}\right] M^{\prime}+\gamma\right) \mid n^{*}=i\right) \\
& \quad \geqq\left(1-\left(M^{*}\left[n^{\alpha}\right]\right) / \gamma^{2}\right) P\left(\max _{k \leqq\left[n^{\alpha}\right]} \sum_{j=1}^{k} Y_{n, j}>2\left(n^{\alpha} M^{\prime}+\gamma\right)\right)
\end{aligned}
$$

for some positive constant $M^{*}$ by Lemma 5.1.

Let $0<\epsilon<(\alpha-1) / 2$, and set $\gamma=n^{\alpha-\epsilon}$. Then:

$$
\begin{aligned}
P\left(\max _{k \leqq\left[n^{\alpha}\right]} \sum_{j=1}^{k} Y_{n, j}\right. & \left.>2\left(n^{\alpha} M^{\prime}+n^{\alpha-\epsilon}\right)\right) \\
& =O\left(P\left(\sum_{j=1}^{\left[n^{\alpha}\right]} Y_{n, j}>\left[n^{\alpha}\right] M^{\prime}+n^{\alpha-\epsilon}\right)\right) \quad \text { by }(5.12) \\
& =O\left(n^{2 \epsilon-\alpha}\right) \quad \text { by Lemma } 5.1 .
\end{aligned}
$$

By the Borel-Cantelli lemma, since $\alpha>1$, we have for all $\epsilon$ satisfying $0<\epsilon<(\alpha-1) / 2$ :

$$
P\left(\max _{k \leqq\left[n^{\alpha}\right]} \sum_{j=1}^{k} Y_{n, j}>2\left(n^{\alpha} M^{\prime}+n^{\alpha-\epsilon}\right) \text { i.o. }\right)=0 \text {. }
$$

Lemma 5.3 is an immediate corollary of (5.14).
Define $N_{k}$ and $L_{k}$ as follows:

$$
\begin{gathered}
N_{k}=\sum_{n=n_{k-1+1}}^{n_{k}}\left[n^{\alpha}\right], \\
L_{k}=\max _{n_{k-1}+1 \leqq l \leqq n_{k}} \max _{1 \leqq i \leqq\left[\alpha^{\alpha}\right]}\left(\sum_{n=n_{k-1}+1}^{l-1} \sum_{j=1}^{\left[n^{\alpha}\right]} Y_{n, j}+\sum_{j=1}^{i} Y_{l, j}\right) .
\end{gathered}
$$

Note that $N_{k}$ denotes the total number of subgames comprising the $k$ th stage, and that $L_{k}$ denotes the maximum loss incurred by player I during the $k$ th stage.

Recall that $\alpha, \beta$, and $m$ are assumed fixed. For all $\gamma>0$ define $\psi(\gamma)$ as follows:

$$
\begin{aligned}
& \psi(\gamma)=\max [1-\beta /((\alpha+1)(m-1)), \\
& \quad(\alpha+3+2 \gamma) /(2 \alpha+2),(\alpha+\beta) /(\alpha+1)]
\end{aligned}
$$

Lemma 5.4. Assume $v_{G}=0$. Then there exists a constant $H$ such that for all $\gamma>0$ we have:

$$
P\left(L_{k}>H N_{k}^{\psi(\gamma)} \quad \text { i.o. }\right)=0 .
$$

Proof. One can show that Lemma 5.2 implies for all $\gamma>0$ :

$$
P\left(\sum_{j=1}^{\left[n^{\alpha}\right]} Y_{n, j} /\left[n^{\alpha}\right]>F\left(p_{n}\right)+n^{(1-\alpha) / 2+\gamma} \text { i.o. }\right)=0 .
$$

Since $v_{G}=0$ by assumption, (1.2) and (4.2) imply the existence of a $p^{\prime} \varepsilon A^{*}$ satisfying $F\left(p^{\prime}\right)=0$. By Lemma 4.2 there exists for every $k$ a strategy $g_{p^{\prime}}^{(k)} \varepsilon S_{k}$ (the available probabilities for the $k$ th stage) satisfying $d\left(p^{\prime}, g_{p^{\prime}}^{(k)}\right)<2^{-k}$. By Lemma 4.1, we have for all $k: F\left(g_{p^{\prime}}^{(k)}\right)<c 2^{-k}$ where

$$
c=m^{\frac{1}{2}} \max _{1 \leqq j \leqq m} \sup _{q \varepsilon B^{*}}\left|R\left(a_{j}, q\right)\right| .
$$

(5.18) implies the existence of a random variable $k^{*}$, such that if $k>k^{*}$, then for all $\gamma>0$ we have:

$$
\begin{array}{ll}
n_{k-1}+1 \leqq n \leqq n_{k} & \text { and } \\
& p_{n}=g_{p^{\prime}}^{(k)} \Rightarrow \sum_{j=1}^{\left[n^{\alpha}\right]} Y_{n, j} /\left[n^{\alpha}\right] \leqq c 2^{-k}+n^{(1-\alpha) / 2+\gamma}
\end{array}
$$

i.e., if $k>k^{*}$, then for all $\gamma>0$, player I will not incur an average loss greater than $c 2^{-k}+n^{(1-\alpha) / 2+\gamma}$ on any interval within the $k$ th stage in which $g_{p^{\prime}}^{(k)}$ is used.

For all $\gamma>0$, define the set $T(k, \gamma)$ as follows:

$$
T(k, \gamma)=\left\{n \mid n_{k-1}+1 \leqq n \leqq n_{k} \cap \sum_{j=1}^{\left[n^{\alpha}\right]} Y_{n, j} /\left[n^{\alpha}\right]>c 2^{-k}+n^{(1-\alpha) / 2+\gamma}\right\} .
$$

(5.15), (5.16), (5.20), and Lemma 5.3 imply the existence of constants $c$ and $C$ such that for all $\gamma>0$, we have:

$$
P\left(L_{k}>N_{k}\left(c 2^{-k}+n_{k}^{(1-\alpha) / 2+\gamma)}+\sum_{n \varepsilon T(k, \gamma)} \sum_{j=1}^{\left[n^{\alpha}\right]} Y_{n, j}+C n_{k}^{\alpha} \text { i.o. }\right)=0 .\right.
$$

Let $k$ be fixed, and assume $k>k^{*}$ so that (5.19) is satisfied. Each of the members of $S_{k}$ is played in one and only one of the intervals numbered $n_{k-1}+1$ through $n_{k-1}+\Phi_{k}$. (5.19) implies for all $\gamma>0$, that in the intervals numbered $n_{k-1}+\Phi_{k}+1$ through $n_{k}$ a strategy $p^{\prime \prime} \varepsilon S_{k}$ other than $g_{p^{\prime}}^{(k)}$ may be used only if the greatest average loss incurred in any interval in which $p^{\prime \prime}$ is used is not greater than $c 2^{-k}+n^{(1-\alpha) / 2+\gamma}$. Since $S_{k}$ contains $\Phi_{k}$ elements, for all $\gamma>0$, $T(k, \gamma)$ will not contain more than $\Phi_{k}-1$ elements. (5.21), Lemma 5.3, and the contents of this paragraph imply that for some constants $c$ and $C$, and all $\gamma>0$, we have:

$$
P\left(L_{k}>N_{k}\left(c 2^{-k}+n_{k}^{(1-\alpha) / 2+\gamma)}+\Phi_{k} C n_{k}^{\alpha} \quad \text { i.o. }\right)=0 .\right.
$$

In order that (5.22) may imply Lemma 5.4, a careful study of several interesting inequalities is required. (3.1) and (3.2) yield:

$$
n_{k}=\sum_{j=1}^{k}\left[\Phi_{k}^{1 / \beta}\right]<\sum_{j=1}^{k}\left(m\left(2^{j}+1\right)\right)^{(m-1) / \beta}=O\left(2^{k(m-1) / \beta}\right)
$$

and

$$
n_{k}^{\beta} \geqq \Phi_{k} \sim\left(2^{k} m\right)^{m-1} /(m-1)!
$$

Hence:

$$
\begin{array}{rlr}
n_{k}^{\alpha+1} & =n_{k} n_{k}^{\alpha} & \\
& =O\left[\left(2^{k(m-1) / \beta}\right)\left(2^{\alpha k(m-1) / \beta)}\right]\right. & \text { by (5.23) } \\
& =O\left(\left[\Phi_{k}^{1 / \beta}\right]\left[n_{k-1}^{\alpha}\right]\right) & \text { by (5.24) } \\
& =O\left(N_{k}\right) & \text { by (3.2) and (5.15). }
\end{array}
$$

(5.15) also implies:

$$
N_{k}=O\left(n_{k}^{\alpha+1}\right) .
$$

(5.23) and (5.26) yield:

$$
2^{-k}=O\left(n_{k}^{-\beta /(m-1)}\right)=O\left(N_{k}^{-\beta /((m-1)(\alpha+1))}\right) .
$$

(5.24) and (5.25) yield:

$$
n_{k}=O\left(N_{k}^{1 /(\alpha+1)}\right)
$$

and

$$
\Phi_{k} \leqq\left(n_{k}^{\beta}\right)=O\left(N_{k}^{\beta /(\alpha+1)}\right) .
$$

Lemma 5.4 follows directly from (5.17), (5.22), (5.27), (5.28) and (5.29).

Theorem 5.1. Suppose players I and II are playing a sequence of identical pseudo-games $G$ satisfying (i) and (ii):

(i) Player I has $m \geqq 2$ purely strategy choices.
(ii) The distributions $P_{(a, b)}$ have uniformly bounded second moments and for each $a \varepsilon A$ and every Borel set $C, P_{(a, \cdot)}(C)$ is $B$-measurable. Then there exists a class of rules $\{P\}_{m}$ for player I such that for all rules $Q$ that player II may use we have:
$$
P \varepsilon\{P\}_{m} \Rightarrow \operatorname{Pr}\left(\lim \sup _{N \rightarrow \infty} N^{-1} \sum_{j=1}^{N} X_{j} \leqq v_{G} \mid P, Q\right)=1 .
$$

Proof. Since $\alpha$ and $\beta$ satisfy (3.3) and $m$ is $\geqq 2$, (5.17) implies that for sufficiently small $\gamma>0$ we will have $\psi(\gamma)<1$. Thus it is sufficient to prove that there exists a constant $K$ such that for all $\gamma>0$ we have:

$$
P\left(\sum_{j=1}^{N} X_{j}>N v_{G}+K N^{\psi(\gamma)} \quad \text { i.o. }\right)=0 .
$$

We lose no generality by assuming that $v_{G}=0$ and proving instead that for some constant $K$ and all $\gamma>0$ we have:

$$
P\left(\sum_{j=1}^{N} X_{j}>K N^{\psi(\gamma)} \quad \text { i.o. }\right)=0 .
$$

Lemma 5.4 implies the existence of a constant $H$ and a random variable $k^{*}$ such that for all $\gamma>0$ we have:

$$
k>k^{*} \Rightarrow L_{k} \leqq H N_{k}^{\psi(\gamma)} .
$$

By (5.32), for all $k>k^{*}$ and $\gamma>0$ we have:

$$
\sum_{j=1}^{k} L_{j} \leqq \sum_{j=1}^{k^{*}} L_{j}+\sum_{j=k^{*}+1}^{k} H N_{j}^{\psi(\gamma)} .
$$

But:

$$
P\left(\sum_{j=1}^{k^{*}} L_{j}<\infty\right)=1 .
$$

For all $\gamma>0$, (5.33) and (5.34) yield:

$$
P\left(\sum_{j=1}^{k} L_{j}>2 H \sum_{j=1}^{k} N_{j}^{\psi(\gamma)} \text { i.o. }\right)=0 .
$$

Now:

$$
\sum_{j=1}^{k-1} N_{j}<N \leqq \sum_{j=1}^{k} N_{j} \Rightarrow \sum_{j=1}^{N} X_{j} \leqq \sum_{j=1}^{k} L_{j} .
$$

Let $\inf _{\gamma} \psi(\gamma)=r_{0}>0$. By (5.35) and (5.36), in order to prove (5.31) we need only prove that there exists a constant $C$ such that for all $N$ and $r\left(r_{0} \leqq r<2 r_{0}\right)$ we will have:

$$
\sum_{j=1}^{k-1} N_{j}<N \leqq \sum_{j=1}^{k} N_{j} \Rightarrow \sum_{j=1}^{k} N_{j}^{r}<C N^{r} .
$$

To prove (5.37) it is in turn sufficient to prove the existence of a constant $C$ such that for all $k$ and $r\left(r_{0} \leqq r<2 r_{0}\right)$ we will have:

$$
\sum_{j=1}^{k} N_{j}^{r}<C N_{k-1}^{r} .
$$

But $r_{0}$ determines constants $C_{1}, C_{2}$, and $C_{3}$ that satisfy for all $k$ and $r_{0} \leqq r<2 r_{0}$ :

$$
\begin{aligned}
\sum_{j=1}^{k} N_{j}^{r} & <C_{1} \sum_{j=1}^{k} 2^{r j(m-1)(\alpha+1) / \beta} & & \text { by }(5.23) \text { and }(5.26) \\
& <C_{2}\left(2^{(k-1)(m-1)(\alpha+1) / \beta}\right)^{r} & & \\
& <C_{3} N_{k-1}^{r} & & \text { by }(5.24) \text { and }(5.25) .
\end{aligned}
$$

(5.39) completes the proof.

It is interesting to find the optimal choice of $\alpha$ and $\beta$ within the approximation given by (5.30). We therefore choose $\alpha$ and $\beta$ to minimize max $[1-\beta /((\alpha+1)$. $(m-1)),(\alpha+3) /(2 \alpha+2),(\alpha+\beta) /(\alpha+1)]$ and prove:

Theorem 5.2. For all rules $Q$ that player II may use and all $\epsilon>0$ we have:

$$
\operatorname{Pr}\left(\sum_{j=1}^{N} X_{j}>N v_{G}+N^{(2 m+1) /(2 m+2)+\epsilon} \text { i.o. } \mid P((m+2) / m,(m-1) / m), Q\right)=0 .
$$

Proof. Throughout this proof we restrict our attention to values of $m \geqq 2$, $\alpha>1$, and $0<\beta<1$, so that (3.3) is satisfied. To prove Theorem 5.2 it is sufficient to prove:

$$
\begin{aligned}
& \inf _{\alpha, \beta}(\max [1-\beta /((\alpha+1)(m-1)), \\
& \quad(\alpha+3) /(2 \alpha+2),(\alpha+\beta) /(\alpha+1)])=(2 m+1) /(2 m+2)
\end{aligned}
$$

and that the minimum value is obtained for $\alpha=(m+2) / m>1$ and $\beta=(m-1) / m<1$. We have:

$$
\begin{aligned}
& \inf _{\alpha, \beta}[\max [1-\beta /((\alpha+1)(m-1)),(\alpha+3) /(2 \alpha+2), \\
& \quad(\alpha+\beta) /(\alpha+1)]]=\inf _{\alpha}[\max ((\alpha+3) /(2 \alpha+2), \\
& \left.\left.\quad \inf _{\beta}[\max (1-\beta /((\alpha+1)(m-1)),(\alpha+\beta) /(\alpha+1))]\right)\right] .
\end{aligned}
$$

Now note the following: For fixed $\beta$, both $1-\beta /(\alpha+1)(m-1)$ and $(\alpha+\beta) /(\alpha+1)$ are strictly increasing functions of $\alpha$. For fixed $\alpha$, $1-\beta /((\alpha+1)(m-1))$ is a strictly decreasing function of $\beta$, while $(\alpha+\beta) /(\alpha+1)$ is a strictly increasing function of $\beta$. Therefore

$$
\inf _{\beta}[\max (1-\beta /((\alpha+1)(m-1)),(\alpha+\beta) /(\alpha+1))]
$$

is a strictly increasing function of $\alpha$. Also $(\alpha+3) /(2 \alpha+2)$ is a strictly decreasing function of $\alpha$. This implies that the minimum occurs when the functions are equal, if such occurs.

The reader can verify that for $\alpha_{0}=(m+2) / m$ and $\beta_{0}=(m-1) / m$ we have:

$$
\begin{aligned}
1-\beta_{0} /\left(\left(\alpha_{0}+1\right)(m-1)\right) & =\left(\alpha_{0}+3\right) /\left(2 \alpha_{0}+2\right) \\
& =\left(\alpha_{0}+\beta_{0}\right) /\left(\alpha_{0}+1\right)=(2 m+1) /(2 m+2) .
\end{aligned}
$$

The contents of the previous paragraph imply that this solution is unique and that (5.40) follows from (5.41) and (5.42).

## 6. Remarks.

1. Recall that $\Phi_{k}=O\left(2^{k(m-1)}\right)$. The author experimented with rules in which $\Phi_{k}$ satisfied: (a) $\Phi_{k}=O\left(k^{m-1}\right)$ or (b) $\Phi_{k}=O\left(e^{a b k}\right), a>1$ and $b>1$. In both
cases the main result was obtainable. However the method of proof presented in this paper was not sufficient to produce results as good as those obtained in (5.30) and Theorem 5.2.
2. The method of proof presented required $\alpha$ to be greater than 1. Suppose we remove this restriction and suppose that the distributions $P_{(a, b)}$ are allowed to have $m+2+\epsilon$ uniformly bounded moments for some $\epsilon>0$. The author believes that it is possible to prove the following stronger versions of (5.30) and Theorem 5.2:
(a) There exists a constant $H$ such that for every $\gamma>0$ we have:
$\operatorname{Pr}\left(\sum_{j=1}^{N} X_{j}>N v_{G}+H N^{\max [1-\beta /(\alpha+1)(m-1),(\alpha+2+\gamma) / 2(\alpha+1),(\alpha+\beta) /(\alpha+1)]}\right.$ i.o. $)=0$.
(b) For all rules $Q$ that player II may use and all $\epsilon>0$ we have:
$\operatorname{Pr}\left(\sum_{j=1}^{N} X_{j}>N v_{G}+N^{(m+1) /(m+2)+\epsilon}\right.$ i.o. $\left.\mid P(2 / m,(m-1) / m), Q\right)=0$.
He will endeavor to prove these results in a later paper.
3. Suppose player II is using a fixed strategy $q_{0} \varepsilon B^{*}$ throughout the sequence of games and player I is using a strategy $P \varepsilon\{P\}_{m}$, as described in Section 3. Then

$$
\operatorname{Pr}\left(\lim \sup N^{-1} \sum_{i=1}^{N} X_{i} \leqq \inf _{p \in A^{*}} R\left(p, q_{0}\right)\right)=1 .
$$

Thus every $P \varepsilon\{P\}_{m}$ is asymptotically Bayes with respect to $q_{0}$. If player I uses $P((m+2) / m,(m-1) / m)$, then the convergence rate given in Theorem 5.2 is attained.
4. The argument presented in (5.12) can be extended to prove the following generalization of Skorohod's inequality [5]:

Theorem. Let $Z_{1}, Z_{2}, Z_{3}, \cdots$ be a sequence of random variables. Let $S_{k}={ }_{\text {def }}$ $\sum_{j=1}^{k} Z_{j}$. Let $n$ be a fixed positive integer, $\lambda>0$ a fixed constant, and let $n^{*}$ be the first integer $k$ such that $\left|S_{k}\right|>2 \lambda$. Suppose that for some $c \leqq 1$ and all $k \leqq n$ we have $P\left(\left|S_{n}-S_{k}\right|>\lambda \mid n^{*}=k\right) \leqq c$. Then $(1-c) P\left(\max _{k \leqq n}\left|S_{k}\right|>2 \lambda\right) \leqq$ $P\left(\left|S_{n}\right|>\lambda\right)$.

Proof.

$$
\begin{aligned}
P\left(\left|S_{n}\right|>\lambda\right) & \geqq \sum_{k=1}^{n} P\left(n^{*}=k,\left|S_{n}-S_{k}\right| \leqq \lambda\right) \\
& =\sum_{k=1}^{n} P\left(n^{*}=k\right) P\left(\left|S_{n}-S_{k}\right| \leqq \lambda \mid n^{*}=k\right) \\
& \geqq(1-c) P\left(\max _{k \leqq n}\left|S_{k}\right|>2 \lambda\right)
\end{aligned}
$$

Corollary (Skorohod's Inequality). Let $Z_{1}, Z_{2}, Z_{3}, \cdots$ be a sequence of independent random variables and let $S_{k} \stackrel{ }{=}{ }_{\text {def }} \sum_{j=1}^{k} Z_{j}$. Let n be a fixed positive integer and suppose that for some pair $(\lambda, C)$ of positive constants and all $k \leqq n$ we have $P\left(\left|S_{n}-S_{k}\right|>\lambda\right) \leqq C<1$. Then $P\left(\max _{k \leqq n}\left|S_{k}\right|>2 \lambda\right) \leqq P\left(\left|S_{n}\right|>\right.$ $\lambda) /(1-C)$.
5. Convergence problems similar to the one presented here have been studied by Feldman [1], Samuel [4], and Van Ryzin [6], [7]. However in all cases at least a partial knowledge of the payoff function is assumed. Harsanyi [2] has studied
the problem of reducing the analysis of a game with incomplete information $G$ to that of a game with complete information $G^{*}$ equivalent to $G$.
7. Acknowledgment. The author would like to thank Professor Thomas S. Ferguson for invaluable advice throughout the preparation of this paper, Professor Charles J. Stone for some very helpful comments, and the referee for suggestions that considerably improved an earlier version.

## REFERENCES

[1] Feldman, Dorian (1962). Contributions to the "two-armed bandit" problem. Ann. Math. Statist. 33 847-856.
[2] Harsanyi, J. C. (1965). Games with incomplete information played by "Bayesian" players, I-II. Papers presented at the Fifth Princeton Conference on Game Theory.
[3] Loève, Michel (1963). Probability Theory. Van Nostrand, Princeton.
[4] Samuel, Ester (1963). Asymptotic solutions of the Sequential Compound Decision problem. Ann. Math. Statist. 34 1079-1097.
[5] Skorohod, A. V. (1957). Limit theorems for stochastic processes with independent increments. Theor. Prob. Appl. 2 138-171.
[6] Van Ryzin, J. (1966). The sequential compound decision problem with $m \times n$ finite loss matrix. Ann. Math. Statist. 37 954-975.
[7] Van Ryzin, J. (1966). Repetitive play in finite statistical games with unknown distributions. Ann. Math. Statist. 37 976-994.
[8] Von Neumann, J. and Morgenstern, O. (1953). Theory of Games and Economic Behavior. Princeton Univ. Press.

[^0]:    Received 22 March 1967; revised 9 February 1968.
    ${ }^{1}$ The initial version of this paper was the author's doctoral dissertation at UCLA. The research was supported in part by the National Science Foundation under Grant GP-5224.
    ${ }^{2}$ Now at the University of Connecticut.
    ${ }^{3}$ "Complete information," a knowledge of the rules of the game is to be distinguished from "perfect information," the latter requiring that each branch point of the game tree be an information set, or equivalently that at each stage, both players have complete knowledge of all past moves of the game. See Von Neumann and Morgenstern [8].

[^1]:    ${ }^{4}$ Note that the functions $\int x^{k} d P_{\left(a_{j}, \cdot\right)}(x), k=1,2$ and $j=1, \cdots, m$, can be expressed as the limits of finite sums of $\mathcal{B}$-measurable functions and are therefore also $\mathcal{B}$-measurable.

