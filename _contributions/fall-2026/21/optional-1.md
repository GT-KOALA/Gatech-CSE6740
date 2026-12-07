---
semester: fall-2026
lecture_number: "21"
slot: optional-1
slot_order: 3
role: optional_topic
role_label: Optional topic
tab_title: Extension I
assignee: YUYANGFU
issue: 81
---
## Bellman equations with continuous states

Both Bellman equations from Lecture 21 still hold for continuous states in the discounted setting below. Each action is evaluated by adding its expected immediate reward to the discounted expected value of the next state. For a fixed policy, the resulting equation is linear in the value function. The optimality equation also compares actions, which generally makes it nonlinear.

### From a sum to an expectation

Consider an infinite-horizon Markov decision process (MDP) with a continuous state space $$\mathcal S$$, such as an interval with its Borel sets, and a finite, nonempty action set $$\mathcal A$$. Let $$0\le\gamma<1$$ and assume bounded one-step rewards with measurable mean $$r(s,a)$$ given state $$s$$ and action $$a$$. A fixed stationary policy has measurable action probabilities $$\pi(a\mid s)$$ that depend only on the current state.

The transition kernel $$P(\cdot\mid s,a)$$ gives the probability distribution of the next state. For any measurable set $$B$$, $$P(B\mid s,a)$$ is the probability of landing in $$B$$ and is a measurable function of $$(s,a)$$. For instance, if the state is room temperature, $$B$$ could be the interval from 20 to 22 degrees. The Markov property lets us condition on the current state and action to compute the same expectation that appears in the finite-state equations on slides 32 and 38.

$$
\begin{gathered}
\underbrace{\sum_{s'\in\mathcal S}P(s'\mid s,a)\,f(s')}_{\text{finite states}}\\[0.5em]
\underbrace{\int_{\mathcal S}f(s')\,P(ds'\mid s,a)}_{\text{continuous states}}.
\end{gathered}
$$

Write $$C_f(s,a)$$ for the continuous-state integral above. If the next-state law has a density $$p(s'\mid s,a)$$, then $$P(ds'\mid s,a)=p(s'\mid s,a)\,ds'$$. If the transition is deterministic and takes us to $$g(s,a)$$, then $$C_f(s,a)=f(g(s,a))$$.

As in Lecture 21, the one-step action value combines the immediate reward with the discounted continuation value. All three functions below are evaluated at the current pair $$(s,a)$$.

$$
Q_f=r+\gamma C_f.
$$

The **Bellman expectation equation** uses $$Q^\pi=Q_{V^\pi}$$ and averages over $$A\sim\pi(\cdot\mid s)$$. This is still a finite sum with weights $$\pi(a\mid s)$$. The **Bellman optimality equation** uses $$Q^*=Q_{V^*}$$ and takes the maximum over the finite action set.

$$
\begin{aligned}
V^\pi(s)
  &= \mathbb E_\pi[Q^\pi(s,A)],\\
V^*(s)
  &= \max_a Q^*(s,a).
\end{aligned}
$$

### Why evaluating a fixed policy is still linear

On slides 19–20, Lecture 21 writes the finite-state evaluation as a matrix equation. Slide 33 applies the same idea after averaging over a fixed policy. In continuous states, $$r_\pi$$ is the policy-averaged reward and $$P_\pi$$ maps a bounded measurable function to its expected value one step later. Both lines below average over the policy's action at state $$s$$.

$$
\begin{aligned}
r_\pi(s) &= \mathbb E_\pi[r(s,A)],\\
(P_\pi f)(s) &= \mathbb E_\pi[C_f(s,A)].
\end{aligned}
$$

Expectation preserves linear combinations, so $$P_\pi$$ is linear. The evaluation equation rearranges just as it does in the lecture.

$$
\begin{gathered}
V^\pi=r_\pi+\gamma P_\pi V^\pi,\\
(I-\gamma P_\pi)V^\pi=r_\pi.
\end{gathered}
$$

Here $$I$$ is the identity operator. In the finite system, each matrix row gives one expectation and the unknown is a vector with one entry per state. In the continuous system, the operator gives one expectation at each state and the unknown is an entire function.

Both Bellman updates have unique bounded measurable fixed points. Taking an expectation cannot increase the supremum of the absolute difference between two value functions, and the difference between two action maxima is bounded by the largest difference between corresponding action values. Either update $$T$$ thus satisfies $$\lVert Tf-Tg\rVert_\infty\le\gamma\lVert f-g\rVert_\infty$$. Iterating the optimality update from zero gives the best returns for successively longer finite horizons. Bounded rewards and discounting make the omitted tail vanish uniformly, so the fixed point is the optimal infinite-horizon value. Choosing a maximizing action at every state, with ties broken by a fixed action order, gives a measurable policy that attains it.

### A calculation on the unit interval

Suppose the state is $$x\in[0,1]$$. At each step you can **take** the current state's value as a reward or choose a **safe** reward of $$1/2$$. Either way, the next state is drawn uniformly from $$[0,1]$$, independently of the current state. Set $$\gamma=1/2$$. For the fixed policy that always chooses **take**, the evaluation equation is

$$
V(x)=x+\tfrac12\int_0^1 V(y)\,dy.
$$

Let $$m$$ be the average value over the interval. Integrating both sides gives a single equation for $$m$$.

$$
\begin{aligned}
m &= \int_0^1 V(x)\,dx\\
  &= \tfrac12+\tfrac12 m.
\end{aligned}
$$

Solving gives $$m=1$$, so the value at any starting state is

$$
V(x)=x+\tfrac12.
$$

As a check, the first reward is $$x$$ and every later reward has mean $$1/2$$. The discounted contribution from those later rewards is $$1/2$$.

For optimal control, both actions have the same continuation value because they have the same next-state distribution. Choose **safe** below $$1/2$$ and **take** above it. Either action works at the threshold. After each fresh draw, the expected reward is the average of the larger of the two rewards.

$$
\begin{aligned}
\bar r_* &= \int_0^{1/2}\tfrac12\,dy + \int_{1/2}^1 y\,dy\\
         &= \tfrac58.
\end{aligned}
$$

Its discounted contribution after the first step is $$\gamma\bar r_* /(1-\gamma)=5/8$$. Adding the best immediate reward gives

$$
V^*(x)=\max\{x,\tfrac12\}+\tfrac58.
$$

The shared next-state distribution makes these calculations short. When that distribution depends on the current state or action, each Bellman update can require a different integral.

### What changes in practice

A finite table cannot store one value for every real-valued state. Even if we can evaluate the value function at any given state, each Bellman update can still require a next-state integral with no closed form. Two common approaches address these problems.

- **Discretization.** Divide the state space into bins, approximate transition probabilities between bins, and solve the resulting finite problem. A finer grid can capture more detail, but a grid with $$m$$ bins per coordinate has $$m^d$$ cells in $$d$$ dimensions.
- **Function approximation.** Fit a value function with shared parameters, such as weights on basis functions, and use it to predict values at unseen states. With a model, numerical integration can approximate the next-state expectation. With sampled transitions, the sampled next-state values can estimate that expectation. The features and the coverage of the samples affect how well the fitted function generalizes.

### References

- [CSE 6740, Lecture 21 · Introduction to Reinforcement Learning](https://github.com/GT-KOALA/Gatech-CSE6740/blob/main/assets/semesters/fall-2026/lectures/21/lecture-21-introduction-to-reinforcement-learning.pdf), slides 17–20, 25–26, and 32–38.
- Richard S. Sutton and Andrew G. Barto, [*Reinforcement Learning: An Introduction*, 2nd ed.](https://mitpress.mit.edu/9780262039246/reinforcement-learning/), sections 3.5–3.6 and 4.1 on Bellman equations and policy evaluation, and sections 9.1–9.2 on value-function approximation.
- Dimitri P. Bertsekas, [*Abstract Dynamic Programming*, 3rd ed.](https://web.mit.edu/dimitrib/www/abstractdp.html), for the operator and contraction viewpoint.

*AI assistance: Codex assisted with revising these notes.*
