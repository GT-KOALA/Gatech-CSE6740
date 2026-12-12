---
semester: fall-2026
lecture_number: "21"
slot: course-2
slot_order: 2
role: course_material
role_label: Course materials
tab_title: Core explanation II
assignee: allensctong
issue: 77
---
## Lecture 21, Part II: Markov decision processes and the Bellman equations

This part covers slides 21–39. Part I builds up to it in two steps. A **Markov chain** $$(\mathcal{S}, \mathcal{P})$$ describes states that move randomly without memory. A **Markov reward process** (MRP) $$(\mathcal{S}, \mathcal{P}, \mathcal{R}, \gamma)$$ adds a reward to each state and a discount factor, and its value function satisfies a linear Bellman equation, $$V = \mathcal{R} + \gamma \mathcal{P} V$$.

Neither of those has an *agent*. In an MRP, things just happen to you. Reinforcement learning is about choosing actions, so the last ingredient is control. Adding actions turns an MRP into a **Markov decision process** (MDP), which is the mathematical model behind almost every RL algorithm. This part defines MDPs and policies (slides 21–26) and the two value functions $$V^\pi$$ and $$Q^\pi$$ (slides 27–28). It then derives the **Bellman expectation equation**, which evaluates a fixed policy (slides 29–34), and the **Bellman optimality equation**, which characterizes the best policy (slides 35–39). Everything is checked on the slide's Student MDP. The notes close with a short look at deterministic versus stochastic policies and exploration.

**Notation.** As in Part I, $$S_t$$, $$A_t$$, $$R_t$$ are the state, action, and reward at time $$t$$, and the return is $$G_t = \sum_{k=0}^{\infty} \gamma^k R_{t+k}$$ with $$\gamma \in [0, 1)$$. Probabilities conditioned on something are written $$\Pr(\,\cdot \mid \cdot\,)$$. We assume finite state and action spaces throughout, so all sums are finite. Many textbooks write the transition function as $$P(s' \mid s, a)$$ and the reward as $$r(s, a)$$. These are the same objects as the slides' $$\mathcal{P}(s, a, s')$$ and $$\mathcal{R}(s, a)$$, and these notes follow the slides.

## 1. From reward processes to decision processes (slides 21–22)

Slide 22 defines an MDP as a tuple $$(\mathcal{S}, \mathcal{A}, \mathcal{P}, \mathcal{R}, \gamma)$$:

- **State space** $$\mathcal{S}$$: all situations the agent can be in (as before).
- **Action space** $$\mathcal{A}$$: all the actions the agent can take to influence what happens next. This is the new piece.
- **Transition function** $$\mathcal{P} : \mathcal{S} \times \mathcal{A} \times \mathcal{S} \to [0, 1]$$, with $$\mathcal{P}(s, a, s') = \Pr(S_{t+1} = s' \mid S_t = s, A_t = a)$$.
- **Reward function** $$\mathcal{R} : \mathcal{S} \times \mathcal{A} \to \mathbb{R}$$, with $$\mathcal{R}(s, a) = \mathbb{E}[R_t \mid S_t = s, A_t = a]$$.
- **Discount factor** $$\gamma$$, with the same role as in the MRP.

Compared with an MRP, both $$\mathcal{P}$$ and $$\mathcal{R}$$ now take the action as an extra argument. An MRP has *one* transition matrix. An MDP has *one transition matrix per action*, and the agent chooses which one applies at each step. For every state–action pair, $$\mathcal{P}(s, a, \cdot)$$ is a probability distribution over next states:

$$
\sum_{s' \in \mathcal{S}} \mathcal{P}(s, a, s') = 1 \quad \text{for every } s \in \mathcal{S},\ a \in \mathcal{A}.
$$

The diagram on slide 22 shows this for state $$S_1$$. Under action $$A_t = 0$$, the next state is $$S_1, S_2, S_3, S_4$$ with probabilities $$0.2, 0.5, 0.1, 0.2$$. Under action $$A_t = 1$$, the probabilities become $$0.3, 0.4, 0.2, 0.1$$. Each list sums to 1, and the action does not decide the next state. It only *tilts* the distribution. The Lunar Lander picture on the same slide is a concrete case: firing the left, right, or main engine changes where the lander is likely to be next, but noise and physics still play a role.

The Markov property now reads: given the current state *and action*, the past is irrelevant,

$$
\Pr(S_{t+1} = s' \mid S_t, A_t, S_{t-1}, A_{t-1}, \dots, S_1, A_1) = \Pr(S_{t+1} = s' \mid S_t, A_t).
$$

Slide 11 describes "Markovian" as *memoryless*: what happened in the past does not matter, only what you have now. That does **not** mean the state carries no information about the past. It means the state is a *sufficient summary* of the past: everything in the history that matters for the future has already been folded into $$S_t$$. Lunar Lander is a good illustration. Its 8-dimensional state includes the lander's velocities as well as its position. Position alone would not be Markov, because you would need the previous positions to tell which way the lander is moving. With the velocities included, the history adds nothing. Choosing a state that makes the Markov property hold is part of modeling a problem as an MDP.

## 2. Two examples (slides 23–24)

### 2.1 The maze (slide 24)

In the maze from Part I, a state is a grid cell and an action is one of {left, right, up, down}. Here the transition function is **deterministic**: $$\mathcal{P}(s, a, s') = 1$$ if moving in direction $$a$$ from cell $$s$$ lands in cell $$s'$$, and 0 otherwise. (Bumping into a wall leaves you where you are.) The reward function follows the description of slide 7: $$\mathcal{R}(s, a) = 100$$ if the move reaches the goal, and $$-1$$ for every other step. The $$-1$$ per step is what makes *short* paths better than long ones.

### 2.2 The Student MDP (slide 23)

The running example is a student moving through three classes toward passing. Five states: Class 1, Class 2, Class 3, Pass, and Sleep. In each class the student chooses between two actions, **drink coffee** (green arrows) and **don't drink coffee** (blue arrows). Each arrow in the diagram is labeled with its probability and its reward. Reading it off:

| State | Action | Next state (probability, reward) | $$\mathcal{R}(s, a)$$ |
|---|---|---|---|
| Class 1 | don't drink | Class 2 (0.5, −1); Sleep (0.5) | −1 |
| Class 1 | drink | Class 2 (1, −2) | −2 |
| Class 2 | don't drink | Class 3 (0.5, −1); Sleep (0.5) | −1 |
| Class 2 | drink | Class 3 (1, −2) | −2 |
| Class 3 | don't drink | Pass (0.5, +10); Sleep (0.5, +1) | 5.5 |
| Class 3 | drink | Pass (1, +10) | 10 |
| Pass | don't drink | Sleep (1, −1) | −1 |
| Pass | drink | Pass (1, −2) | −2 |
| Sleep | (only one option) | Class 1 (1, −1) | −1 |

The story: without coffee, there is a 50% chance of falling asleep in each class. Coffee keeps you awake and moving forward (the dotted "0, R=1" arrows say that with coffee, the probability of falling asleep is zero) but costs one extra unit of reward. Passing is worth +10. After passing, drinking more coffee only keeps you awake at a cost of −2, while not drinking sends you to sleep and eventually back to Class 1 for the next round.

Two notes on reading the figure. First, the slide puts rewards on *arrows* (transitions), while the definition on slide 22 puts them on state–action pairs. The two are compatible: $$\mathcal{R}(s, a)$$ is the expected reward over where the arrow lands. For example, $$\mathcal{R}(\text{Class 3}, \text{don't drink}) = 0.5 \cdot 10 + 0.5 \cdot 1 = 5.5$$. Second, the Sleep arrows out of Class 1 and Class 2 carry no reward label. The table assumes they share the action's −1. Section 7 shows that this choice does not change the optimal policy or the optimal values.

## 3. Policies (slides 25–26)

A **policy** is the agent's rule for choosing actions (slide 25):

$$
\pi(a \mid s) = \Pr(A_t = a \mid S_t = s).
$$

A policy fully defines the agent's behavior. The slide makes two restrictions explicit:

- **Markov:** the policy depends only on the current state, not on the history. Because the environment itself is Markov, the current state already contains everything relevant to the future, so looking at the history cannot help.
- **Stationary:** the same rule is used at every time step, $$A_t \sim \pi(\cdot \mid S_t)$$ for all $$t$$. With an infinite horizon and discounting, the future looks the same from every time step, so there is no reason to behave differently at different times.

A policy can be **stochastic** (a distribution over actions) or **deterministic** (one action per state with probability 1). The slides allow both.

**A policy turns an MDP back into an MRP (slide 26).** Once $$\pi$$ is fixed, nobody is choosing anything anymore: the actions are just more randomness. Averaging over the action gives the transition matrix and reward of an ordinary MRP $$(\mathcal{S}, \mathcal{P}^\pi, \mathcal{R}^\pi, \gamma)$$:

$$
\mathcal{P}^\pi(s, s') = \sum_{a \in \mathcal{A}} \pi(a \mid s)\, \mathcal{P}(s, a, s'), \qquad
\mathcal{R}^\pi(s) = \sum_{a \in \mathcal{A}} \pi(a \mid s)\, \mathcal{R}(s, a).
$$

So the state sequence $$S_1, S_2, \dots$$ is a Markov chain $$(\mathcal{S}, \mathcal{P}^\pi)$$, and the state–reward sequence is an MRP. This is the key reduction of the lecture: **everything from Part I about MRPs applies to an MDP under a fixed policy.** It is also the foundation of **policy evaluation**, which computes the expected return of a *given* policy. Policy evaluation is a different problem from **policy optimization** (finding the *best* policy), which Section 7 takes up. Keep the two apart: evaluation is an MRP problem, and optimization is not.

*Example.* Let the student flip a fair coin in every state ($$\pi(\text{drink} \mid s) = 0.5$$). With states ordered (Class 1, Class 2, Class 3, Pass, Sleep),

$$
\mathcal{P}^\pi = \begin{bmatrix}
0 & 0.75 & 0 & 0 & 0.25 \\
0 & 0 & 0.75 & 0 & 0.25 \\
0 & 0 & 0 & 0.75 & 0.25 \\
0 & 0 & 0 & 0.5 & 0.5 \\
1 & 0 & 0 & 0 & 0
\end{bmatrix},
\qquad
\mathcal{R}^\pi = \begin{bmatrix} -1.5 \\ -1.5 \\ 7.75 \\ -1.5 \\ -1 \end{bmatrix}.
$$

For instance, from Class 1 the student reaches Class 2 with probability $$0.5 \cdot 1 + 0.5 \cdot 0.5 = 0.75$$ (coffee, or no coffee and stays awake), and $$\mathcal{R}^\pi(\text{Class 1}) = 0.5(-2) + 0.5(-1) = -1.5$$.

## 4. Value functions (slides 27–28)

Because a fixed policy gives an MRP, it also gives a value function. Slide 27 defines two of them.

The **state-value function** of $$\pi$$ is the expected return from state $$s$$ when following $$\pi$$:

$$
V^\pi(s) = \mathbb{E}_\pi\left[ G_t \mid S_t = s \right].
$$

The **action-value function** (or Q-function) of $$\pi$$ is the expected return when we take action $$a$$ in state $$s$$ *first*, and only then follow $$\pi$$:

$$
Q^\pi(s, a) = \mathbb{E}_\pi\left[ G_t \mid S_t = s, A_t = a \right].
$$

The subscript in $$\mathbb{E}_\pi$$ is a reminder that the expectation is over trajectories generated by $$\pi$$ and $$\mathcal{P}$$ together. The difference between the two functions is only the first step. $$V^\pi$$ lets the policy choose the first action. $$Q^\pi$$ forces a particular first action, which lets us ask, "what if I deviated from my policy just this once?" That question is the basis of policy improvement, and it is why $$Q$$ is the central object in most RL algorithms.

**Why do we care? (slide 28)** The three maze panels on slide 28 answer this. The left panel is the raw maze. The middle panel writes a value in every open cell. These values fall by exactly 0.5 for each extra step to the goal (10 next to the goal, 9.5 one step further back, and so on), so they encode how far each cell is from the goal. The right panel shows the resulting policy: in each cell, an arrow points to the neighbor with the highest value.

So **once we know the values, acting well is easy**: just move toward higher value. (Section 6 makes precise when this simple rule is valid.) A dead-end corridor shows up as values that *decrease* as you go in (the cells reading 0.5, 0, −0.5, −1 at the bottom left), so the arrows there point back out. Finding good behavior therefore reduces to computing value functions, and the Bellman equations below are how we compute them.

## 5. The Bellman expectation equation (slides 29–33)

Slides 30 and 31 relate $$V^\pi$$ and $$Q^\pi$$ through two one-step "lookahead" diagrams. Each one is a direct consequence of the definitions.

**From $$Q$$ to $$V$$ (slide 30).** In state $$s$$, the policy picks action $$a$$ with probability $$\pi(a \mid s)$$, and from then on the expected return is $$Q^\pi(s, a)$$. Averaging over the choice of action (the law of total expectation),

$$
V^\pi(s) = \sum_{a \in \mathcal{A}} \pi(a \mid s)\, Q^\pi(s, a).
$$

**From $$V$$ to $$Q$$ (slide 31).** After taking action $$a$$ in state $$s$$, we collect reward $$R_t$$ with mean $$\mathcal{R}(s, a)$$ and land in $$s'$$ with probability $$\mathcal{P}(s, a, s')$$. From $$s'$$ onward the agent follows $$\pi$$ again. The derivation follows the same four steps as the MRP Bellman equation in Part I:

$$
\begin{aligned}
Q^\pi(s, a) &= \mathbb{E}_\pi\left[R_t + \gamma G_{t+1} \mid S_t = s, A_t = a\right] && \text{split } G_t = R_t + \gamma G_{t+1} \\
&= \mathbb{E}\left[R_t \mid S_t = s, A_t = a\right] + \gamma\, \mathbb{E}_\pi\left[G_{t+1} \mid S_t = s, A_t = a\right] && \text{linearity of expectation} \\
&= \mathcal{R}(s, a) + \gamma \sum_{s' \in \mathcal{S}} \mathcal{P}(s, a, s')\, \mathbb{E}_\pi\left[G_{t+1} \mid S_{t+1} = s'\right] && \text{average over } S_{t+1}\text{; Markov property} \\
&= \mathcal{R}(s, a) + \gamma \sum_{s' \in \mathcal{S}} \mathcal{P}(s, a, s')\, V^\pi(s') && \text{definition of } V^\pi .
\end{aligned}
$$

The third line uses two facts. First, the law of total expectation over the next state $$S_{t+1}$$. Second, once we know $$S_{t+1} = s'$$, the earlier $$(s, a)$$ tells us nothing more about the future, because both the environment and $$\pi$$ are Markov. Two things are worth noticing:

- **The policy does not appear in the transition probabilities.** Once the state and action are fixed, *where we land* is decided by the environment's $$\mathcal{P}(s, a, \cdot)$$, no matter which policy chose $$a$$. The policy enters only from the next state on, through $$V^\pi(s')$$.
- **Expected versus realized return.** The *realized* return $$G_{t+1}$$ is random and differs from one run to the next. The Bellman equation involves only its *conditional expectation* $$V^\pi(s')$$, so it is an equation about averages, not about any single trajectory.

**Putting them together (slides 32–33).** Substituting the second equation into the first gives an equation in $$V^\pi$$ alone, the **Bellman expectation equation**:

$$
V^\pi(s) = \sum_{a \in \mathcal{A}} \pi(a \mid s) \left[ \mathcal{R}(s, a) + \gamma \sum_{s' \in \mathcal{S}} \mathcal{P}(s, a, s')\, V^\pi(s') \right].
$$

Substituting the other way gives the same kind of equation for $$Q^\pi$$ alone:

$$
Q^\pi(s, a) = \mathcal{R}(s, a) + \gamma \sum_{s' \in \mathcal{S}} \mathcal{P}(s, a, s') \sum_{a' \in \mathcal{A}} \pi(a' \mid s')\, Q^\pi(s', a').
$$

Slide 33 then pulls the sum over actions inside, using the definitions of $$\mathcal{P}^\pi$$ and $$\mathcal{R}^\pi$$ from Section 3:

$$
V^\pi(s) = \mathcal{R}^\pi(s) + \gamma \sum_{s' \in \mathcal{S}} \mathcal{P}^\pi(s, s')\, V^\pi(s') \quad\Longleftrightarrow\quad V^\pi = \mathcal{R}^\pi + \gamma \mathcal{P}^\pi V^\pi .
$$

This is *exactly* the MRP Bellman equation from Part I, applied to the MRP that $$\pi$$ induces. Nothing new is needed to solve it.

## 6. Solving for $$V^\pi$$, and the optimal value function (slide 34)

The equation $$V^\pi = \mathcal{R}^\pi + \gamma \mathcal{P}^\pi V^\pi$$ is **linear** in $$V^\pi$$, so

$$
V^\pi = \left(I - \gamma \mathcal{P}^\pi\right)^{-1} \mathcal{R}^\pi .
$$

The inverse always exists when $$\gamma \lt 1$$. Every row of $$\mathcal{P}^\pi$$ is a probability distribution, so every eigenvalue of $$\mathcal{P}^\pi$$ has magnitude at most 1, and every eigenvalue of $$\gamma \mathcal{P}^\pi$$ has magnitude at most $$\gamma \lt 1$$. Hence 1 is never an eigenvalue of $$\gamma \mathcal{P}^\pi$$, and $$I - \gamma \mathcal{P}^\pi$$ is invertible. (With $$\gamma = 1$$ this argument fails. Undiscounted evaluation still works for episodic problems that are guaranteed to reach a terminal state, but the Student MDP never terminates, so these notes keep $$\gamma \lt 1$$.) As in Part I, solving the system costs $$O(n^3)$$ for $$n$$ states. That is why large problems use iterative methods instead.

*Example: evaluating the coin-flip student* ($$\gamma = 0.9$$). Solving the $$5 \times 5$$ system with the $$\mathcal{P}^\pi$$ and $$\mathcal{R}^\pi$$ from Section 3 gives

| | Class 1 | Class 2 | Class 3 | Pass | Sleep |
|---|---|---|---|---|---|
| $$V^\pi$$ (random policy) | −1.61 | 0.65 | 4.00 | −4.73 | −2.45 |
| $$Q^\pi(s, \text{don't drink})$$ | −1.81 | −0.30 | 2.27 | −3.21 | — |
| $$Q^\pi(s, \text{drink})$$ | −1.41 | 1.60 | 5.74 | −6.26 | — |

You can check any entry against the equations. For example, $$V^\pi(\text{Sleep}) = -1 + 0.9 \cdot V^\pi(\text{Class 1}) = -1 + 0.9 \cdot (-1.61) \approx -2.45$$, and in every state $$V^\pi$$ is the average of the two $$Q^\pi$$ values. The $$Q$$-values already hint at something better: in every class, drinking has a higher $$Q^\pi$$ than not drinking, while at Pass the opposite is true.

**Optimal value functions.** Evaluating one policy is not the goal. We want the *best* one. Slide 34 defines the optimal value functions as the best achievable over all policies, state by state:

$$
V^*(s) = \max_{\pi} V^\pi(s), \qquad Q^*(s, a) = \max_{\pi} Q^\pi(s, a).
$$

$$V^*$$ is the best possible performance from each state. A remarkable fact about finite MDPs with $$\gamma \lt 1$$ is that **one** policy achieves the maximum in *every* state simultaneously, and it can be taken to be deterministic and stationary (Puterman, 1994). Once we know $$Q^*$$, that policy is simply

$$
\pi^*(s) = \arg\max_{a \in \mathcal{A}} Q^*(s, a),
$$

which is the slide's last bullet: the optimal value function tells us how to act. (If several actions tie for the maximum, any of them, or any random mixture of them, is optimal. That is why we write $$\pi^*(s) \in \arg\max$$ when we want to be careful.)

How easy it is to read off the policy depends on which value function we have. **From $$Q^*$$**, we just pick $$\arg\max_a Q^*(s, a)$$. No model of the environment is needed, because $$Q^*$$ already includes the effect of each action. **From $$V^*$$**, we must look one step ahead *through the model*:

$$
\pi^*(s) \in \arg\max_{a \in \mathcal{A}} \left[ \mathcal{R}(s, a) + \gamma \sum_{s' \in \mathcal{S}} \mathcal{P}(s, a, s')\, V^*(s') \right],
$$

which requires knowing $$\mathcal{P}$$ and $$\mathcal{R}$$. This is one reason RL algorithms that learn without a model (Lecture 23) usually learn $$Q$$ rather than $$V$$.

This also makes the maze rule from Section 4 precise. "Move to the neighbor with the highest value" is exactly the $$V^*$$ rule above in the special case where moves are **deterministic** (each action leads to one known cell) and **every move earns the same reward** (−1 per step). Then the bracket depends on $$a$$ only through $$V^*(s')$$. If moves could slip, or if different moves cost different amounts, picking the best-looking neighbor could be wrong. You would have to average over where each action might actually take you and include its reward.

## 7. The Bellman optimality equation (slides 35–39)

The optimal value functions satisfy their own pair of one-step relations. They have the same shape as before, except that the agent now *chooses* the action instead of averaging over it.

**From $$Q^*$$ to $$V^*$$ (slide 36).** If we are acting optimally, then in state $$s$$ we should put all our probability on the best action. A weighted average $$\sum_a \pi(a \mid s) Q^*(s, a)$$ can never exceed its largest term, and it reaches it by putting weight 1 on that term. So the maximization over policies collapses into a maximization over actions:

$$
V^*(s) = \max_{\pi} \sum_{a \in \mathcal{A}} \pi(a \mid s)\, Q^*(s, a) = \max_{a \in \mathcal{A}} Q^*(s, a).
$$

**From $$V^*$$ to $$Q^*$$ (slide 37).** After taking $$a$$ in $$s$$, the environment (not the agent) decides where we land, so this step is still an average. From the next state on we act optimally, so

$$
Q^*(s, a) = \mathcal{R}(s, a) + \gamma \sum_{s' \in \mathcal{S}} \mathcal{P}(s, a, s')\, V^*(s').
$$

To see this formally, maximize the $$Q^\pi$$ equation of Section 5 over $$\pi$$. Neither $$\mathcal{R}(s, a)$$ nor $$\mathcal{P}(s, a, s')$$ depends on $$\pi$$, so

$$
Q^*(s, a) = \max_\pi \left[ \mathcal{R}(s, a) + \gamma \sum_{s'} \mathcal{P}(s, a, s')\, V^\pi(s') \right] = \mathcal{R}(s, a) + \gamma \max_\pi \sum_{s'} \mathcal{P}(s, a, s')\, V^\pi(s') .
$$

In general, the maximum of a weighted sum can be smaller than the weighted sum of the individual maxima, because different terms may want different policies. Here they do not: Section 6 noted that a single policy $$\pi^*$$ attains $$V^\pi(s') = V^*(s')$$ in every state at once. So the maximum can be moved inside the sum, and it turns $$V^\pi(s')$$ into $$V^*(s')$$.

**Putting them together (slide 38)** gives the **Bellman optimality equation**:

$$
V^*(s) = \max_{a \in \mathcal{A}} \left[ \mathcal{R}(s, a) + \gamma \sum_{s' \in \mathcal{S}} \mathcal{P}(s, a, s')\, V^*(s') \right],
$$

and in terms of $$Q^*$$ alone:

$$
Q^*(s, a) = \mathcal{R}(s, a) + \gamma \sum_{s' \in \mathcal{S}} \mathcal{P}(s, a, s') \max_{a' \in \mathcal{A}} Q^*(s', a').
$$

Compare this with Section 5: the only change is that $$\sum_a \pi(a \mid s)$$ became $$\max_a$$. That change matters a lot, which is what slide 38 points out:

- **The equation is nonlinear**, because $$\max$$ is not a linear operation. We cannot write it as $$V^* = \mathcal{R} + \gamma \mathcal{P} V^*$$ for a single fixed matrix, since which action's matrix applies depends on $$V^*$$ itself.
- **So there is no closed-form solution** like $$(I - \gamma \mathcal{P}^\pi)^{-1}\mathcal{R}^\pi$$ in general.
- **Many RL algorithms are built on this equation**, and they solve it iteratively. *Value iteration* repeatedly applies the right-hand side as an update: $$V_{k+1}(s) \leftarrow \max_a [\mathcal{R}(s, a) + \gamma \sum_{s'} \mathcal{P}(s, a, s') V_k(s')]$$. Each application shrinks the worst-case error by a factor of at least $$\gamma$$, so $$V_k \to V^*$$. *Policy iteration* alternates between solving the linear expectation equation for the current policy and switching to the greedy policy with respect to its $$Q$$. *Q-learning* and *SARSA* use sampled transitions to solve the $$Q$$-versions of the optimality and expectation equations when $$\mathcal{P}$$ and $$\mathcal{R}$$ are unknown.

**Maximize over actions, not over outcomes.** The $$\max$$ in the optimality equation ranges over the agent's *actions*. The sum over next states $$s'$$ stays an expectation, because the agent controls what it does but not where it lands. A tempting mistake is to write

$$
V^*(s) \overset{\text{wrong}}{=} \max_{a} \left[ \mathcal{R}(s, a) + \gamma \max_{s'} V^*(s') \right],
$$

which pretends the agent can also pick the luckiest outcome. In the Student MDP (solved below), this mistake would make not drinking at Class 1 look worth $$-1 + 0.9 \cdot V^*(\text{Class 2}) = -1 + 0.9 \cdot 10.13 \approx 8.12$$, as if the student were guaranteed to stay awake. The correct value averages over the 50% chance of falling asleep: $$-1 + 0.9\,(0.5 \cdot 10.13 + 0.5 \cdot 5.41) \approx 5.99$$. The wrong version would even flip the decision, since drinking is worth 7.12.

### 7.1 Solving the Student MDP (slide 39)

Here is value iteration on the Student MDP from Section 2.2, written out in NumPy:

```python
import numpy as np

# States: 0 Class 1, 1 Class 2, 2 Class 3, 3 Pass, 4 Sleep.  Actions: 0 don't drink, 1 drink.
P = np.zeros((2, 5, 5))   # P[a, s, s'] = transition probability
R = np.zeros((2, 5))      # R[a, s]     = expected reward R(s, a)

def arrow(a, s, s_next, prob, reward):
    P[a, s, s_next] += prob
    R[a, s] += prob * reward

for c in (0, 1):                      # Class 1 and Class 2
    arrow(0, c, 4, 0.5, -1); arrow(0, c, c + 1, 0.5, -1)
    arrow(1, c, c + 1, 1.0, -2)
arrow(0, 2, 4, 0.5, 1);  arrow(0, 2, 3, 0.5, 10); arrow(1, 2, 3, 1.0, 10)   # Class 3
arrow(0, 3, 4, 1.0, -1); arrow(1, 3, 3, 1.0, -2)                            # Pass
arrow(0, 4, 0, 1.0, -1); arrow(1, 4, 0, 1.0, -1)                            # Sleep: both "actions" are the same

gamma, V = 0.9, np.zeros(5)
for _ in range(500):
    Q = R + gamma * P @ V   # Q[a, s] = R(s, a) + gamma * sum_s' P(s, a, s') V(s')
    V = Q.max(axis=0)       # Bellman optimality update
print(np.round(V, 2), Q.argmax(axis=0))
```

With $$\gamma = 0.9$$ this converges (the largest change per sweep falls below $$10^{-3}$$ after about 90 sweeps) to

| | Class 1 | Class 2 | Class 3 | Pass | Sleep |
|---|---|---|---|---|---|
| $$V^*$$ | 7.12 | 10.13 | 13.48 | 3.87 | 5.41 |
| $$Q^*(s, \text{don't drink})$$ | 5.99 | 7.50 | 9.67 | **3.87** | 5.41 |
| $$Q^*(s, \text{drink})$$ | **7.12** | **10.13** | **13.48** | 1.48 | 5.41 |

The greedy action (bold) is exactly the policy on slide 39: **drink coffee in every class, and stop drinking once you pass**:

$$
\pi^*(\text{drink} \mid s) = 1 \text{ for } s \in \{\text{Class 1}, \text{Class 2}, \text{Class 3}\}, \qquad \pi^*(\text{drink} \mid \text{Pass}) = 0 .
$$

Under this policy the student cycles deterministically through Class 1 → Class 2 → Class 3 → Pass → Sleep → Class 1, collecting rewards $$-2, -2, +10, -1, -1$$. That gives a closed-form check:

$$
V^*(\text{Class 1}) = \frac{-2 + 0.9(-2) + 0.9^2(10) + 0.9^3(-1) + 0.9^4(-1)}{1 - 0.9^5} = \frac{2.915}{0.410} \approx 7.12 .
$$

Some intuition for why this is optimal:

- **In the classes, coffee is worth its cost.** It costs 1 extra unit now, but it removes a 50% chance of falling asleep and having to restart from Class 1. In Class 3 the trade is most lopsided: $$Q^* = 13.48$$ for drinking versus 9.67 for not drinking.
- **At Pass, coffee is not worth it.** Staying awake at Pass only costs −2 per step and earns nothing. Going to sleep costs −1 and restarts the cycle that leads to the next +10.

Two sanity checks on the reading of the diagram:

1. Because $$\pi^*$$ never uses the "don't drink" arrows in Class 1 and Class 2, $$V^*$$ and $$\pi^*$$ are exactly the same whether those unlabeled Sleep arrows give −1 or +1.
2. **The answer depends on $$\gamma$$.** With a myopic $$\gamma = 0.5$$, under either reading, not drinking becomes optimal in Class 1. The +10 is three steps away and heavily discounted, while coffee's extra cost is paid right now. With $$\gamma = 0.9$$ or $$0.99$$, the slide's policy is optimal. This is the "myopic versus far-sighted" trade-off of slide 15 showing up in a decision.

## 8. Deterministic versus stochastic policies, and exploration

Slide 25 defines a policy as a probability distribution over actions, which raises a natural question: when should a policy actually be random? Two different kinds of randomness are easy to mix up:

- **Policy randomness**, $$\pi(a \mid s)$$: the *agent* randomizes over which action to take.
- **Environment randomness**, $$\mathcal{P}(s, a, \cdot)$$: the *world* randomizes over where an action leads.

They are independent of each other. The deterministic policy "never drink coffee" still produces random trajectories, because without coffee the student falls asleep with probability 0.5. Conversely, the coin-flip policy of Section 3 is random even in states where each individual action has a certain outcome. Under the optimal Student policy both happen to be deterministic, since every coffee arrow has probability 1. That is why the closed-form check in Section 7.1 could follow a single fixed cycle.

**When the model is known**, there is no need to randomize. Section 6 noted that a deterministic, stationary optimal policy always exists for finite discounted MDPs. A stochastic policy can also be optimal, but only if it randomizes among actions that tie for $$\max_a Q^*(s, a)$$.

**When the model is unknown**, the agent has to *learn* values from experience, and then randomness becomes useful. Suppose a learner's early estimates say that coffee is worse, for example because so far it has only seen coffee's immediate cost of −2 against −1. A purely greedy learner would keep choosing not to drink and might never collect the experience needed to discover coffee's long-run benefit. This is the **exploration–exploitation trade-off**:

- **Exploit:** act on the current best estimate to collect reward now.
- **Explore:** try actions that currently look worse, to improve the estimates and possibly find something better later.

A simple and common compromise is the **$$\varepsilon$$-greedy** policy: take the greedy action with probability $$1 - \varepsilon$$, and a uniformly random action with probability $$\varepsilon$$. A common pattern in practice is to use a stochastic policy *during training* for exploration and then to deploy the deterministic greedy policy *at evaluation time*, when the goal is simply to maximize expected return.

**Where this goes next.** The objects in this lecture organize the main families of RL methods:

- **Value-based methods** estimate $$V$$ or $$Q$$ by solving a Bellman equation, exactly or from samples, and then act greedily. Examples are value iteration and policy iteration (with a model), and Q-learning and SARSA (without one).
- **Policy-based methods** parameterize the policy directly as $$\pi_\theta(a \mid s)$$ and adjust $$\theta$$ to increase the expected return. Here stochastic policies are natural: they explore, and they make the expected return a smooth function of $$\theta$$.
- **Actor-critic methods** combine the two. The *actor* is a parameterized policy, and the *critic* is a learned value function that evaluates the actor's choices and guides its updates.

The upcoming lectures on policy evaluation and optimization (Lecture 22), model-free RL with Q-learning and SARSA (Lecture 23), and deep RL (Lecture 24) all build on the Bellman equations derived here.

## Summary

- An **MDP** $$(\mathcal{S}, \mathcal{A}, \mathcal{P}, \mathcal{R}, \gamma)$$ is an MRP whose transitions and rewards depend on an action chosen by the agent. An action changes the *distribution* of the next state; it does not choose the next state.
- A **policy** $$\pi(a \mid s)$$ is a Markov, stationary rule for choosing actions. Fixing it turns the MDP into an MRP with $$\mathcal{P}^\pi$$ and $$\mathcal{R}^\pi$$, which is the basis of policy evaluation.
- $$V^\pi(s)$$ is the expected return from $$s$$ under $$\pi$$. $$Q^\pi(s, a)$$ forces the first action to be $$a$$. Knowing $$Q^*$$ gives an optimal policy directly. Knowing $$V^*$$ gives one only together with the model.
- In the **Student MDP** with $$\gamma = 0.9$$, the optimal policy is to drink coffee in every class and stop after passing, with $$V^*(\text{Class 1}) \approx 7.12$$.
- Policy randomness and environment randomness are different things. Stochastic policies matter mostly for exploration while learning.

The two Bellman equations side by side:

| | Bellman expectation | Bellman optimality |
|---|---|---|
| Question answered | How good is a *given* policy $$\pi$$? (policy evaluation) | How good is the *best* policy? (policy optimization) |
| Equation for $$V$$ | $$V^\pi(s) = \sum_a \pi(a \mid s) \left[\mathcal{R}(s,a) + \gamma \sum_{s'} \mathcal{P}(s,a,s') V^\pi(s')\right]$$ | $$V^*(s) = \max_a \left[\mathcal{R}(s,a) + \gamma \sum_{s'} \mathcal{P}(s,a,s') V^*(s')\right]$$ |
| Over actions | Average, weighted by $$\pi(a \mid s)$$ | Maximum |
| Over next states | Average, weighted by $$\mathcal{P}(s, a, s')$$ | Average, weighted by $$\mathcal{P}(s, a, s')$$ (never a max) |
| Linear in the unknown? | Yes | No, because of the $$\max$$ |
| How to solve | Closed form $$(I - \gamma \mathcal{P}^\pi)^{-1}\mathcal{R}^\pi$$, or iteratively | Iteratively: value iteration, policy iteration, Q-learning, SARSA |
| Student MDP, $$\gamma = 0.9$$ | Coin-flip policy: $$V^\pi(\text{Class 1}) \approx -1.61$$ | $$V^*(\text{Class 1}) \approx 7.12$$ |

## References

- Wang, K. (2026). *CSE/ISyE 6740: Computational Data Analysis*, Lecture 21: "Introduction to Reinforcement Learning," Georgia Tech, Fall 2026 (11/16/2026), slides 21–39. The Student MDP, the maze, and all figures discussed are from these slides. The figures are described here, not reproduced, and the numerical values in Sections 3, 6, and 7 were computed for these notes.
- Sutton, R. S., and Barto, A. G. (2018). *Reinforcement Learning: An Introduction* (2nd ed.), Chapters 3–4 (MDPs, Bellman equations, dynamic programming), Section 2.2 (ε-greedy exploration), and Chapter 13 (policy-gradient and actor-critic methods). MIT Press. [Free online edition](http://incompleteideas.net/book/the-book-2nd.html)
- Silver, D. (2015). UCL Course on Reinforcement Learning, Lecture 2: Markov Decision Processes. [Course page](https://www.davidsilver.uk/teaching/) (the original Student MDP example that the slide adapts).
- Puterman, M. L. (1994). *Markov Decision Processes: Discrete Stochastic Dynamic Programming*. Wiley. [DOI](https://doi.org/10.1002/9780470316887) (existence of deterministic stationary optimal policies, convergence of value and policy iteration).
- Bellman, R. (1957). *Dynamic Programming*. Princeton University Press.
- Farama Foundation. Gymnasium documentation: [Lunar Lander](https://gymnasium.farama.org/environments/box2d/lunar_lander/).

**AI assistance:** This section was drafted with help from Claude (Anthropic), and I reviewed the full text against the lecture slides before submitting.
