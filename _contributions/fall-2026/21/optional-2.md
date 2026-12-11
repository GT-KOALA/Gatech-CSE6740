---
semester: fall-2026
lecture_number: "21"
slot: optional-2
slot_order: 4
role: optional_topic
role_label: Optional topic
tab_title: Extension II
assignee: ZhaoKunkai
issue: 82
---
## Continuous action spaces and Bellman optimization

Lecture 21 introduces an MDP using states, actions, transition probabilities, rewards, and a discount factor. In the maze example, we can compare four actions. For a robot, an action might instead be a real-valued motor torque. Does this change the Bellman equations, or only how we solve them?

The equations still apply under suitable assumptions. However, finding the best action becomes an optimization problem, and the best value may not be attained by any feasible action.

### 1. From action sums to policy integrals

To focus on continuous actions, keep the state space finite. Let the feasible actions at state $$s$$ be a nonempty Borel set $$\mathcal A(s)\subseteq\mathbb R^d$$. Assume bounded, measurable expected rewards $$\mathcal R(s,a)$$, measurable transition probabilities $$\mathcal P(s,a,s')$$, and $$0\leq\gamma<1$$. These assumptions keep the discounted values finite. The notation follows Lecture 21, including receiving $$R_t$$ after choosing $$A_t$$ [1].

For a stationary policy, write $$\pi(da\mid s)$$ for its probability distribution over actions. This notation includes both policies with a density and deterministic policies. A deterministic policy puts all its probability on one action; it does not need an ordinary probability density [2].

As in the lecture, separate the current reward from the remaining return:

$$
G_t=R_t+\gamma G_{t+1}.
$$

Conditioning on the current state and action gives

$$
Q^\pi(s,a)=\mathcal R(s,a)+\gamma\sum_{s'\in\mathcal S}\mathcal P(s,a,s')V^\pi(s').
$$

Then average over the policy's actions:

$$
V^\pi(s)=\int_{\mathcal A(s)}Q^\pi(s,a)\,\pi(da\mid s).
$$

If the policy has a density, this integral can be written using $$\pi(a\mid s)\,da$$. For a deterministic policy $$\mu$$, it reduces to $$V^\mu(s)=Q^\mu(s,\mu(s))$$. Thus, the action sum in Lecture 21 becomes an integral, but the one-step decomposition is unchanged. If the states are also continuous, the next-state sum must likewise become an integral against a transition probability measure.

For finite states, integrating the rewards and transition probabilities under a fixed policy still gives a finite Markov reward process. Policy evaluation therefore retains the lecture's linear form $$V^\pi=\mathcal R^\pi+\gamma\mathcal P^\pi V^\pi$$, although computing those integrals may need approximation [1].

### 2. Optimality: maximum versus supremum

Define $$V^*(s)=\sup_\pi V^\pi(s)$$. For the finite-state, bounded-reward discounted setting above, the optimality equations take the form

$$
V^*(s)=\sup_{a\in\mathcal A(s)}Q^*(s,a),
$$

$$
Q^*(s,a)=\mathcal R(s,a)+\gamma\sum_{s'\in\mathcal S}\mathcal P(s,a,s')V^*(s').
$$

Here, **supremum** means the least upper bound of the achievable values. A **maximum** is an achievable value equal to that bound. We may replace the supremum by a maximum only when some feasible action attains it [3, Section 4.1.1].

A useful sufficient condition is that $$\mathcal A(s)$$ is compact and $$Q^*(s,\cdot)$$ is continuous. For example, with finite states, a compact action set and continuous reward and transition functions give this continuity. To see why a maximum exists, choose actions whose values approach the supremum. Compactness provides a convergent subsequence with a feasible limit, and continuity makes the value at that limit equal to the supremum. These are sufficient conditions, not necessary ones.

Consider a one-step task with $$\mathcal A(s)=(0,1)$$ and reward $$\mathcal R(s,a)=a$$, followed by termination. Then $$Q^*(s,a)=a$$ and

$$
\sup_{a\in(0,1)}Q^*(s,a)=1.
$$

There is no maximizing action: for every feasible $$a$$, the action $$(a+1)/2$$ is feasible and better. Actions can approach 1, but cannot equal it. Changing the action set to $$[0,1]$$ gives a maximum at $$a=1$$. Compactness alone would not suffice if the objective lacked the needed regularity.

Randomization does not solve the missing-maximum problem. In this example, every action sampled from a policy is strictly below 1, so its expected reward is also strictly below 1.

To see why the recursion remains meaningful, define the Bellman operator

$$
(TV)(s)=\sup_{a\in\mathcal A(s)}\left[\mathcal R(s,a)+\gamma\sum_{s'}\mathcal P(s,a,s')V(s')\right].
$$

For any two bounded value functions, each action's expected continuation value differs by at most $$\gamma\lVert V-W\rVert_\infty$$. Taking suprema preserves this bound, so

$$
\lVert TV-TW\rVert_\infty\leq\gamma\lVert V-W\rVert_\infty.
$$

Thus the operator is a contraction with a unique bounded fixed point. In this finite-state setting, actions arbitrarily close to each state's supremum give arbitrarily good policies, so the fixed point is the optimal value. Existence of a value does not automatically imply existence of an action attaining it. Extending these statements to general continuous state spaces requires additional measurability and policy-selection assumptions.

### 3. Why computing the best action can be difficult

For a finite action set, a Bellman backup can evaluate every action and compare the results. We cannot enumerate a continuum of actions. Replacing each of $$d$$ action coordinates by $$m$$ grid values already gives $$m^d$$ combinations. For example, 21 choices for each of six controls produce 85,766,121 candidate actions at one state.

Still, continuous actions do not automatically make optimization hard. The structure of the action objective matters:

| Structure at a fixed state | What it means for optimization |
| --- | --- |
| Concave objective on a convex feasible set | Maximization is a convex optimization problem after negating the objective; suitable methods can find a global solution under their usual regularity assumptions [3, Section 4.2]. |
| Strictly concave quadratic objective with simple constraints | The best action may have a closed form, as in the example below. |
| Smooth but nonconcave objective | Gradient methods can find a local solution; a zero gradient alone does not certify a global maximum. |
| Nonsmooth, high-dimensional, or expensive objective | Derivative-free search, sampling, or approximation may be useful, but can require many evaluations. |

These statements concern the action optimization **for a given value function**. Learning an accurate value function and estimating next-state expectations remain separate sources of difficulty.

### 4. Small example: choosing a continuous control

Consider one decision at state $$s$$, then a terminal state with value zero. The action $$a\in[-1,1]$$ is a control input, and the reward penalizes both error and effort:

$$
\mathcal R(s,a)=-(s-a)^2-\lambda a^2,\qquad \lambda>0.
$$

Because there are no later rewards, $$Q^*(s,a)=\mathcal R(s,a)$$. Differentiating with respect to the action gives

$$
\frac{\partial Q^*}{\partial a}=2s-2(1+\lambda)a,
\qquad
\frac{\partial^2Q^*}{\partial a^2}=-2(1+\lambda)<0.
$$

The objective is strictly concave. Its unconstrained maximizer is $$s/(1+\lambda)$$, and the constrained solution is

$$
a^*(s)=\operatorname{clip}\left(\frac{s}{1+\lambda},-1,1\right).
$$

For $$s=0.6$$ and $$\lambda=1$$, the optimal action is $$0.3$$ and the value is $$-0.18$$. On the coarse action grid $$\{-1,-0.5,0,0.5,1\}$$, the best action is $$0.5$$ with value $$-0.26$$. Discretization loses $$0.08$$ in this example. This is a one-step example, so that number is not a general bound for a multi-step task.

| Action $$a$$ | Reward at $$s=0.6,\lambda=1$$ |
| --- | --- |
| $$-1$$ | $$-3.56$$ |
| $$-0.5$$ | $$-1.46$$ |
| $$0$$ | $$-0.36$$ |
| $$0.3$$ (continuous optimum) | $$-0.18$$ |
| $$0.5$$ | $$-0.26$$ |
| $$1$$ | $$-1.16$$ |

Here a continuous action is easy to compute because of the quadratic structure. In a multi-step problem, the continuation term can change the shape of the objective, so concavity of the immediate reward alone is not enough.

### 5. Practical approaches

**Numerical optimization.** Optimize the current estimate $$Q(s,a)$$ over feasible actions. Projected gradient ascent is one option for a differentiable objective and a feasible set with an easy projection. Multiple starting points may help with local optima, but do not guarantee a global answer. Repeating this inner optimization at every backup or decision can be expensive [4].

**Action discretization.** Replace the continuous action set with a finite grid. This permits action enumeration again and can work well in a small action dimension. A finer grid increases cost and reduces approximation error when the objective has suitable continuity. Without regularity, grid refinement alone gives no general accuracy guarantee.

**Actor-based methods.** Train a policy to propose an action directly. For example, an actor $$\mu_\theta(s)$$ can be trained to increase a critic's estimate $$Q_\phi(s,\mu_\theta(s))$$. DDPG uses this idea to approximate the action maximization instead of solving a fresh optimization problem from scratch at every decision [2, 4]. A fast actor does not certify that its action is globally optimal: critic error, limited policy capacity, exploration, and training can all affect the result.

The connection to Lecture 21 is that the Bellman equations still describe the relation between current reward and future value. Continuous actions mainly change the policy average and the action-selection step. Whether that step is easy depends on attainment, dimension, constraints, and the shape of the objective.

### References

1. Kai Wang. *Lecture 21: Introduction to Reinforcement Learning*, CSE/ISyE 6740, November 16, 2026. Slides 25–38 cover policies, values, and Bellman equations. [Course slides](https://gt-koala.github.io/Gatech-CSE6740/assets/semesters/fall-2026/lectures/21/lecture-21-introduction-to-reinforcement-learning.pdf).
2. David Silver et al. *Deterministic Policy Gradient Algorithms*, ICML 2014. Section 2 introduces stochastic and deterministic policies for continuous actions. [Paper](https://proceedings.mlr.press/v32/silver14.pdf).
3. Stephen Boyd and Lieven Vandenberghe. *Convex Optimization*, 2004. Sections 4.1.1 (optimal values, attainment, and solution sets) and 4.2 (convex optimization). [Book](https://web.stanford.edu/~boyd/cvxbook/bv_cvxbook.pdf).
4. Timothy P. Lillicrap et al. *Continuous Control with Deep Reinforcement Learning*, ICLR 2016. Sections 1–3 discuss continuous actions, discretization, and DDPG. [Paper](https://arxiv.org/abs/1509.02971).
