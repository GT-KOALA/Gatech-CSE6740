---
semester: fall-2026
lecture_number: "23"
slot: course-2
slot_order: 2
role: course_material
role_label: Course materials
tab_title: Core explanation II
assignee: ADRian123L
issue: 91
---
## Lecture 23, Part II: Model-free policy optimization

These notes cover the second half of Lecture 23 (slides 20–36): greedy improvement on the action-value function, $$\epsilon$$-greedy exploration, SARSA, Q-learning, the difference between on-policy and off-policy learning, and how the temporal-difference methods relate to dynamic programming. Model-free policy evaluation with Monte Carlo and temporal-difference (TD) learning is in Core explanation I.

## Notation

- $$\mathcal{S}$$, $$\mathcal{A}$$: the state set and the action set, with $$\lvert \mathcal{A} \rvert$$ the number of actions
- $$\mathcal{R}(s,a)$$: the expected immediate reward for action $$a$$ in state $$s$$
- $$\mathcal{P}(s,a,s')$$: the probability of arriving in $$s'$$ after action $$a$$ in state $$s$$
- $$\pi(a \mid s)$$: the policy, the probability of choosing $$a$$ in state $$s$$
- $$\gamma$$: the discount factor, and $$\alpha$$: the step size
- $$G_t = R_t + \gamma R_{t+1} + \gamma^2 R_{t+2} + \cdots = R_t + \gamma G_{t+1}$$: the return from time $$t$$
- $$V^\pi(s)$$, $$Q^\pi(s,a)$$: the value of a state, and of a state-action pair, under policy $$\pi$$
- $$V^\ast(s)$$, $$Q^\ast(s,a)$$: the corresponding optimal values
- $$(S, A, R, S', A')$$: a sampled step, made of a state, an action, a reward, the next state and the next action

The slides write $$R_t$$ for the reward received after taking $$A_t$$ in $$S_t$$. Sutton and Barto write the same reward as $$R_{t+1}$$. The updates are identical and only the index differs. These notes follow the slides.

## 1. From evaluation to optimization

The first half of the lecture took a fixed policy $$\pi$$ and estimated its value function from sampled trajectories, with no access to $$\mathcal{R}$$ or $$\mathcal{P}$$. The second half asks how to find a better policy, and in the end the optimal one, under the same restriction. This problem is called control, or policy optimization.

Model-free means the agent cannot read $$\mathcal{R}(s,a)$$ or $$\mathcal{P}(s,a,s')$$. It can only act in the environment and record what happens: it was in $$s$$, took $$a$$, received $$r$$ and arrived in $$s'$$. Every algorithm below is built from these recorded steps.

## 2. Why greedy improvement on $$V$$ needs a model

Lecture 22 gave a loop that reaches the optimal policy when the model is known. Policy iteration repeats two steps:

1. **Policy evaluation:** compute $$V^\pi$$ for the current policy.
2. **Policy improvement:** replace the policy with the one that is greedy with respect to $$V^\pi$$.

<img src="https://github.com/user-attachments/assets/05903818-ca7f-4152-a5d8-968be1576c8d" alt="Slide titled Policy Optimization. A funnel diagram alternates between policy evaluation, labelled V equals V pi, and policy improvement, labelled pi equals greedy of V, with the arrows getting shorter until they meet at V star and pi star. A thought bubble asks why this does not work in the model-free setting." style="max-width: 100%; height: auto;" />

*Policy iteration alternates evaluation (red arrows) and greedy improvement (blue arrows) until it reaches the optimal values and policy. Figure from the Lecture 23 slides (slide 22), K. Wang, CSE 6740.*

The natural plan is to keep this loop and use the model-free evaluation from Core explanation I. The problem appears in the improvement step. Being greedy means choosing, in each state, the action with the largest action value:

$$
a = \arg\max_{a} Q^\pi(s,a)
= \arg\max_{a}\left[\mathcal{R}(s,a) + \gamma \sum_{s' \in \mathcal{S}} \mathcal{P}(s,a,s')\,V^\pi(s')\right].
$$

The right-hand side contains $$\mathcal{R}$$ and $$\mathcal{P}$$, which a model-free agent does not have. The function $$V^\pi$$ says how good each state is. To rank actions, the agent also has to know which states each action leads to and what reward it gives on the way, and that information is the model. So model-free evaluation of $$V^\pi$$ succeeds, and the improvement step then has nothing to work with.

<img src="https://github.com/user-attachments/assets/bf21d212-31ea-4e46-86b4-b70630a95011" alt="Slide titled Greedy Algorithm over Value Function. The greedy action is the argmax over a of Q pi of s and a, which equals the argmax of R of s and a plus gamma times the sum over s prime of P of s, a, s prime times V pi of s prime. The symbols R and P are highlighted in red, and a thought bubble asks what is wrong here." style="max-width: 100%; height: auto;" />

*The greedy step written in terms of $$V^\pi$$ needs the reward and transition functions, highlighted in red. Figure from the Lecture 23 slides (slide 23), K. Wang, CSE 6740.*

## 3. Greedy improvement on $$Q$$

If the agent estimates $$Q^\pi(s,a)$$ directly, the improvement step needs no model:

$$
a = \arg\max_{a} Q^\pi(s,a).
$$

The one-step look-ahead through $$\mathcal{R}$$ and $$\mathcal{P}$$ is already contained in each $$Q$$ value, so improvement becomes a table lookup. The remaining work is to estimate $$Q^\pi$$ from samples. Both estimators from Core explanation I carry over, with the pair $$(S_t, A_t)$$ in the place of the state $$S_t$$.

<img src="https://github.com/user-attachments/assets/f99dd138-fcca-4fdf-8b50-688caa2351e8" alt="Slide titled Greedy Algorithm over Q-function. If we know the Q function, we do not need the transition P and reward R to run the greedy algorithm. A tree of states and actions is shown, with a short path highlighted in red and labelled TD learning, and a long path that reaches a terminal state highlighted in yellow and labelled Monte-Carlo." style="max-width: 100%; height: auto;" />

*Greedy improvement on $$Q$$ needs no model. Monte Carlo follows one sampled path to a terminal state, and TD looks one step ahead. Figure from the Lecture 23 slides (slide 24), K. Wang, CSE 6740.*

### 3.1 Monte Carlo evaluation of $$Q$$

By definition, $$Q^\pi$$ is an expected return:

$$
Q^\pi(S_t, A_t) = \mathbb{E}\left[G_t \mid S_t, A_t\right].
$$

Monte Carlo estimates this expectation by averaging samples. The agent runs an episode to the end, computes the return $$G_t$$ that followed the pair $$(S_t, A_t)$$, and moves the estimate a fraction $$\alpha$$ of the way toward it:

$$
Q(S_t, A_t) \leftarrow Q(S_t, A_t) + \alpha\left(G_t - Q(S_t, A_t)\right).
$$

The same update can be written as $$Q \leftarrow (1-\alpha)\,Q + \alpha\,G_t$$, a weighted average of the old estimate and the new sample. Every update in these notes has this form: the old estimate plus $$\alpha$$ times the difference between a target and the old estimate. The algorithms differ only in the target.

### 3.2 TD evaluation of $$Q$$

TD starts from the same definition and splits the return into the first reward plus the discounted rest:

$$
\begin{aligned}
Q^\pi(S_t, A_t)
&= \mathbb{E}\left[G_t \mid S_t, A_t\right] \\
&= \mathbb{E}\left[R_t + \gamma\,G_{t+1} \mid S_t, A_t\right] \\
&= \mathbb{E}\left[R_t + \gamma\,Q^\pi(S_{t+1}, A_{t+1}) \mid S_t, A_t\right] \\
&\approx R_t + \gamma\,Q(S_{t+1}, A_{t+1}).
\end{aligned}
$$

The third line is exact. Given the next pair $$(S_{t+1}, A_{t+1})$$, with $$A_{t+1}$$ chosen by $$\pi$$, the expected value of $$G_{t+1}$$ is $$Q^\pi(S_{t+1}, A_{t+1})$$ by definition, so the law of total expectation allows the replacement. The approximation enters in the last line in two places: a single sampled step replaces the expectation, and the current estimate $$Q$$ replaces the true $$Q^\pi$$.

The resulting update is

$$
Q(S_t, A_t) \leftarrow Q(S_t, A_t) + \alpha\left(R_t + \gamma\,Q(S_{t+1}, A_{t+1}) - Q(S_t, A_t)\right).
$$

The quantity $$R_t + \gamma\,Q(S_{t+1}, A_{t+1})$$ is called the TD target, and the term in parentheses is the TD error. Using an estimate inside the target is called bootstrapping. It introduces some bias, because the estimate may be wrong, and it lowers the variance, because only one random step enters the target. It also lets the agent update after every step, without waiting for the episode to end.

<img src="https://github.com/user-attachments/assets/d2322ca6-89e0-4e38-9bb5-ee252d3d6873" alt="Slide titled Q-function Policy Evaluation. The Monte-Carlo update moves Q of S t and A t toward the return G t. The temporal difference update moves Q of S t and A t toward R t plus gamma times Q of S t plus 1 and A t plus 1." style="max-width: 100%; height: auto;" />

*The Monte Carlo update (blue) and the TD update (red) for the action-value function. Figure from the Lecture 23 slides (slide 25), K. Wang, CSE 6740.*

### 3.3 Worked example: the two updates on the same pair

Suppose the current estimate is $$Q(S_t, A_t) = 5$$, with $$\alpha = 0.1$$ and $$\gamma = 1$$.

- **Monte Carlo.** The episode continues with rewards $$1$$, $$-2$$ and $$10$$ and then ends, so $$G_t = 1 - 2 + 10 = 9$$. The new estimate is $$5 + 0.1\,(9 - 5) = 5.4$$.
- **TD.** Only the first step is used. With $$R_t = 1$$ and a table value $$Q(S_{t+1}, A_{t+1}) = 6$$, the target is $$1 + 6 = 7$$ and the new estimate is $$5 + 0.1\,(7 - 5) = 5.2$$.

Monte Carlo had to wait three steps for its target. TD had its target after one step.

### 3.4 Policy iteration on $$Q$$

With these estimators, both halves of policy iteration run without a model: evaluate the policy by estimating $$Q^\pi$$ from samples, then improve it by $$\pi \leftarrow \text{greedy}(Q^\pi)$$. The loop is the one from Section 2 with $$Q$$ in the place of $$V$$, and it ends at $$Q^\ast$$ and $$\pi^\ast$$. One problem remains, which is the subject of the next section.

## 4. Exploration and exploitation

### 4.1 Why a purely greedy policy can get stuck

With a model, policy evaluation covers every state and action. With samples, the agent only learns about the pairs $$(s,a)$$ that it visits. A greedy policy picks a single action in each state, so the $$Q$$ values of the other actions are never updated. If one of them is better than its current estimate says, the agent never finds out.

The lecture's example is a choice between two restaurants in the Student Center. If you always return to the one that looks best from your experience so far, your opinion of the other one stays fixed at whatever your first visit happened to be.

A small numerical version: suppose the true average enjoyment is 6 at restaurant A and 8 at restaurant B. The first visit to A scores 6, and the first visit to B falls on a bad day and scores 3. A greedy rule chooses A every day from then on, the estimate for B stays at 3, and the better restaurant is never discovered.

This is the trade-off between two goals:

- **Exploitation:** use current knowledge and take the action with the highest estimate.
- **Exploration:** try other actions to improve the estimates.

### 4.2 The $$\epsilon$$-greedy policy

The simplest way to keep exploring is to randomize at every step. With probability $$1 - \epsilon$$ the agent takes the greedy action, and with probability $$\epsilon$$ it picks an action uniformly at random from all $$\lvert \mathcal{A} \rvert$$ actions. Written as a policy:

$$
\pi(a \mid s) =
\begin{cases}
1 - \epsilon + \dfrac{\epsilon}{\lvert \mathcal{A} \rvert} & \text{if } a = \arg\max_{a'} Q(s,a') \\[8pt]
\dfrac{\epsilon}{\lvert \mathcal{A} \rvert} & \text{otherwise.}
\end{cases}
$$

The greedy action receives the extra $$\epsilon / \lvert \mathcal{A} \rvert$$ because the uniform random pick can also land on it. It can therefore be chosen in two ways: deliberately, with probability $$1 - \epsilon$$, or by the random pick, with probability $$\epsilon \cdot \frac{1}{\lvert \mathcal{A} \rvert}$$.

These probabilities add to 1. There is one greedy action and $$\lvert \mathcal{A} \rvert - 1$$ others, so

$$
\left(1 - \epsilon + \frac{\epsilon}{\lvert \mathcal{A} \rvert}\right)
+ \left(\lvert \mathcal{A} \rvert - 1\right)\frac{\epsilon}{\lvert \mathcal{A} \rvert}
= 1 - \epsilon + \epsilon = 1.
$$

For example, with $$\lvert \mathcal{A} \rvert = 4$$ and $$\epsilon = 0.1$$, the greedy action has probability $$1 - 0.1 + 0.025 = 0.925$$ and each of the other three has probability $$0.025$$, for a total of $$0.925 + 3 \times 0.025 = 1$$.

The important property is that every action keeps a probability of at least $$\epsilon / \lvert \mathcal{A} \rvert > 0$$ in every state, so no state-action pair is excluded permanently. In the restaurant example with $$\epsilon = 0.1$$, restaurant B is visited on about 5 percent of days. Each visit moves its estimate toward 8, and once the estimate passes 6 the greedy choice switches to B.

### 4.3 Policy iteration with $$\epsilon$$-greedy improvement

The only change to the loop is in the improvement step: evaluate the policy by estimating $$Q^\pi$$, then improve it by $$\pi \leftarrow \epsilon\text{-greedy}(Q^\pi)$$. Because the new policy still tries every action, the next round of evaluation receives data on all of them.

With a fixed $$\epsilon$$ the policy is never fully greedy, so the loop settles on the best $$\epsilon$$-greedy policy and stops short of $$\pi^\ast$$. A standard remedy is to let $$\epsilon$$ decrease toward 0 over time, for example $$\epsilon_k = 1/k$$ in episode $$k$$, while every pair is still visited infinitely often. Singh et al. (2000) call such schedules GLIE, for greedy in the limit with infinite exploration.

## 5. Partial policy evaluation

So far each round estimated $$Q^\pi$$ accurately before improving the policy. In practice this is unnecessary. The policy is about to change, so an accurate value for the old policy is discarded as soon as it is computed.

The evaluation step can be cut short: do a few updates of $$Q$$, or only one, and then improve the policy immediately. The policy is improved more often and the process reaches $$Q^\ast$$ and $$\pi^\ast$$ sooner. Lecture 22 made the same change in the model-based setting, where value iteration is policy iteration with the evaluation step reduced to a single sweep. Sutton and Barto call the general pattern generalized policy iteration (Section 4.6).

<img src="https://github.com/user-attachments/assets/190f5440-af49-4d2e-8bb1-f88ae789c461" alt="Slide titled Practical Policy Evaluation. In practice we do not need to run the policy evaluation until it converges, which increases the policy improvement frequency and accelerates the convergence. In the funnel diagram the evaluation arrows stop before reaching the upper line." style="max-width: 100%; height: auto;" />

*With partial evaluation the red evaluation arrows stop before they reach the line $$Q = Q^\pi$$, and improvement starts from there. Figure from the Lecture 23 slides (slide 31), K. Wang, CSE 6740.*

## 6. SARSA

SARSA combines the three ideas above: TD evaluation of $$Q$$ (Section 3.2), $$\epsilon$$-greedy improvement (Section 4) and evaluation reduced to a single update per step (Section 5).

```text
Initialize Q(s, a) for all s, a. Set Q(terminal, a) = 0.
For each episode:
    S  <- start state
    A  <- epsilon-greedy action from Q at S
    Repeat until S is terminal:
        take A, observe R and S'
        A' <- epsilon-greedy action from Q at S'
        Q(S, A) <- Q(S, A) + alpha * (R + gamma * Q(S', A') - Q(S, A))
        S  <- S'
        A  <- A'
```

The update is the TD update from Section 3.2:

$$
Q(S, A) \leftarrow Q(S, A) + \alpha\left(R + \gamma\,Q(S', A') - Q(S, A)\right).
$$

The name lists the quantities that a single update uses: $$S, A, R, S', A'$$. The pseudocode has no separate improvement step. The policy is defined as $$\epsilon$$-greedy on the current table, so it improves as soon as the table changes.

<img src="https://github.com/user-attachments/assets/fc48abdd-5582-409b-a61b-7ea15be649a8" alt="Slide titled SARSA Algorithm (On-Policy). The algorithm samples steps S, A, R, S prime, A prime by the policy pi, updates Q of S and A toward R plus gamma times Q of S prime and A prime, and improves the policy by epsilon-greedy of Q. A box on the right shows the Bellman expectation equation." style="max-width: 100%; height: auto;" />

*The SARSA algorithm, with the Bellman expectation equation that its target samples. Figure from the Lecture 23 slides (slide 32), K. Wang, CSE 6740.*

### 6.1 The equation that the SARSA target samples

The Bellman expectation equation has two parts, $$V^\pi(s) = \sum_{a} \pi(a \mid s)\,Q^\pi(s,a)$$ and $$Q^\pi(s,a) = \mathcal{R}(s,a) + \gamma \sum_{s'} \mathcal{P}(s,a,s')\,V^\pi(s')$$. Substituting the first into the second gives a single equation for $$Q^\pi$$:

$$
Q^\pi(s,a) = \mathcal{R}(s,a) + \gamma \sum_{s' \in \mathcal{S}} \mathcal{P}(s,a,s') \sum_{a' \in \mathcal{A}} \pi(a' \mid s')\,Q^\pi(s',a').
$$

Compare this with the SARSA target $$R + \gamma\,Q(S', A')$$. The observed reward $$R$$ takes the place of $$\mathcal{R}(s,a)$$. The observed next state $$S'$$ is a draw from $$\mathcal{P}(s,a,\cdot)$$ and replaces the sum over $$s'$$. The next action $$A'$$ is a draw from $$\pi(\cdot \mid S')$$ and replaces the sum over $$a'$$. SARSA is therefore a sampled version of the Bellman expectation equation for the policy that is choosing the actions, which is why it is called on-policy.

### 6.2 Worked example: a SARSA update

Take $$\alpha = 0.5$$, $$\gamma = 0.9$$ and $$Q(S, A) = 2$$. The agent takes $$A$$, receives $$R = 1$$ and arrives in $$S'$$, where the table holds $$Q(S', \text{left}) = 4$$ and $$Q(S', \text{right}) = 0$$. Suppose the $$\epsilon$$-greedy policy explores and picks $$A' = \text{right}$$.

- Target: $$1 + 0.9 \times 0 = 1$$.
- Update: $$2 + 0.5\,(1 - 2) = 1.5$$.

The estimate decreases, because the action that the policy took next was a poor one.

## 7. Q-learning

Q-learning keeps the structure of SARSA and replaces $$Q(S', A')$$ in the target with the largest value available in the next state:

$$
Q(S, A) \leftarrow Q(S, A) + \alpha\left(R + \gamma \max_{a'} Q(S', a') - Q(S, A)\right).
$$

```text
Initialize Q(s, a) for all s, a. Set Q(terminal, a) = 0.
For each episode:
    S <- start state
    Repeat until S is terminal:
        A <- epsilon-greedy action from Q at S
        take A, observe R and S'
        target  <- R + gamma * max over a' of Q(S', a')
        Q(S, A) <- Q(S, A) + alpha * (target - Q(S, A))
        S <- S'
```

The update needs only $$S, A, R, S'$$. The next action is not part of it, and the agent chooses that action afterwards with the $$\epsilon$$-greedy rule.

<img src="https://github.com/user-attachments/assets/49d9daef-822a-46bf-95d8-e77a9fae5fb4" alt="Slide titled Q-learning Algorithm (Off-Policy). A more commonly used variant replaces Q of S prime and A prime by the maximum over a prime of Q of S prime and a prime. The algorithm samples steps S, A, R, S prime by the policy pi, applies the update with the max, and improves the policy by epsilon-greedy of Q. A box on the right shows the Bellman optimality equation." style="max-width: 100%; height: auto;" />

*The Q-learning algorithm, with the Bellman optimality equation that its target samples. Figure from the Lecture 23 slides (slide 33), K. Wang, CSE 6740.*

### 7.1 The equation that the Q-learning target samples

The Bellman optimality equation, written for $$Q^\ast$$ alone, is

$$
Q^\ast(s,a) = \mathcal{R}(s,a) + \gamma \sum_{s' \in \mathcal{S}} \mathcal{P}(s,a,s') \max_{a' \in \mathcal{A}} Q^\ast(s',a').
$$

Compare this with the target $$R + \gamma \max_{a'} Q(S', a')$$. As in SARSA, $$R$$ and $$S'$$ are samples that replace $$\mathcal{R}$$ and the sum over $$s'$$. The maximum over $$a'$$ is computed exactly from the table, so no sample is needed for it. Q-learning is a sampled version of the Bellman optimality equation, and it estimates $$Q^\ast$$ directly, whatever action the $$\epsilon$$-greedy policy takes next.

### 7.2 Worked example: the same step with Q-learning

Use the numbers from Section 6.2: $$\alpha = 0.5$$, $$\gamma = 0.9$$, $$Q(S, A) = 2$$, $$R = 1$$, $$Q(S', \text{left}) = 4$$ and $$Q(S', \text{right}) = 0$$.

- Target: $$1 + 0.9 \times \max(4, 0) = 4.6$$.
- Update: $$2 + 0.5\,(4.6 - 2) = 3.3$$.

From the same experience, SARSA moves the estimate to 1.5 and Q-learning moves it to 3.3. SARSA scores the step by the exploratory action that was taken next. Q-learning scores it by the best action that could be taken next.

### 7.3 Convergence

In the tabular case, Q-learning converges to $$Q^\ast$$ with probability 1 if every pair $$(s,a)$$ continues to be updated and the step sizes satisfy $$\sum_t \alpha_t = \infty$$ and $$\sum_t \alpha_t^2 < \infty$$ (Watkins and Dayan, 1992). SARSA converges to $$Q^\ast$$ under the same step-size conditions when the policy is also GLIE (Singh et al., 2000).

## 8. On-policy and off-policy learning

Two policies are involved in learning. The behavior policy chooses the actions and so generates the data. The target policy is the one whose value function is being learned (Sutton and Barto, Section 5.5).

- **On-policy:** the two are the same. SARSA acts with the $$\epsilon$$-greedy policy, and its target uses $$A'$$, which was drawn from that policy as well. It learns the value of the policy it is running, including its exploration.
- **Off-policy:** the two differ. Q-learning acts with the $$\epsilon$$-greedy policy, and its target uses $$\max_{a'}$$, which is what the greedy policy would do. It learns the value of the greedy policy while following a different one.

<img src="https://github.com/user-attachments/assets/920811f3-cac5-4e01-a090-f2c5c7fd956b" alt="Slide titled On-Policy v.s. Off-Policy. On the left, the SARSA update and a backup diagram that goes from S to A to S prime to A prime, with both actions chosen by pi. On the right, the Q-learning update and a backup diagram in which the last step fans out to all actions at S prime and takes the max." style="max-width: 100%; height: auto;" />

*Backup diagrams for SARSA (left) and Q-learning (right). SARSA backs up from the action that $$\pi$$ took, and Q-learning backs up from the best action. Figure from the Lecture 23 slides (slide 34), K. Wang, CSE 6740.*

| | SARSA | Q-learning |
|---|---|---|
| Acts with | $$\epsilon$$-greedy | $$\epsilon$$-greedy |
| Target uses | $$Q(S', A')$$ | $$\max_{a'} Q(S', a')$$ |
| Learns the value of | the $$\epsilon$$-greedy policy | the greedy policy |
| Samples used | $$S, A, R, S', A'$$ | $$S, A, R, S'$$ |
| Type | on-policy | off-policy |

If $$\epsilon = 0$$, the next action is always the greedy one, so $$Q(S', A') = \max_{a'} Q(S', a')$$ and the two updates coincide.

The difference has practical consequences. In the cliff-walking example of Sutton and Barto (Example 6.6), the shortest path runs along the edge of a cliff. Q-learning learns the values of that shortest path, since its target assumes greedy actions from then on, and while it is still exploring, random steps sometimes send it over the edge. The values learned by SARSA include the cost of those exploratory steps, so it learns a longer and safer path and collects more reward during training.

## 9. The relationship between DP and TD

The last slide places Lectures 22 and 23 in a single table. Each row is a Bellman equation and each column is a way of using it.

- **Full backup (DP):** use the model to average over every possible next step.
- **Sample backup (TD):** take an observed step and use it in the place of the average.

<img src="https://github.com/user-attachments/assets/b3e0114c-195d-4e45-97e2-6d582d08d50f" alt="Slide titled Relationship Between DP and TD. A table with three rows, for the Bellman expectation equation for V, the Bellman expectation equation for Q and the Bellman optimality equation for Q. The Full Backup (DP) column lists iterative policy evaluation, Q-policy iteration and Q-value iteration, each with a backup diagram that fans out over all successors. The Sample Backup (TD) column lists TD learning, SARSA and Q-learning, each with a single-path backup diagram." style="max-width: 100%; height: auto;" />

*Each TD method is the sampled counterpart of a DP method. Figure from the Lecture 23 slides (slide 36), K. Wang, CSE 6740.*

| Bellman equation | Full backup, model known | Sample backup, model-free |
|---|---|---|
| Expectation, $$V^\pi$$ | Iterative policy evaluation | TD learning |
| Expectation, $$Q^\pi$$ | Q-policy iteration | SARSA |
| Optimality, $$Q^\ast$$ | Q-value iteration | Q-learning |

The updates behind each row are written out below. In each pair, the first line is the full backup and the second line is the sample backup.

**Expectation equation for $$V^\pi$$:** iterative policy evaluation and TD learning.

$$
\begin{aligned}
&V(s) \leftarrow \sum_{a} \pi(a \mid s)\left[\mathcal{R}(s,a) + \gamma \sum_{s'} \mathcal{P}(s,a,s')\,V(s')\right] \\
&V(S) \leftarrow V(S) + \alpha\left(R + \gamma V(S') - V(S)\right)
\end{aligned}
$$

**Expectation equation for $$Q^\pi$$:** Q-policy iteration and SARSA.

$$
\begin{aligned}
&Q(s,a) \leftarrow \mathcal{R}(s,a) + \gamma \sum_{s'} \mathcal{P}(s,a,s') \sum_{a'} \pi(a' \mid s')\,Q(s',a') \\
&Q(S,A) \leftarrow Q(S,A) + \alpha\left(R + \gamma Q(S',A') - Q(S,A)\right)
\end{aligned}
$$

**Optimality equation for $$Q^\ast$$:** Q-value iteration and Q-learning.

$$
\begin{aligned}
&Q(s,a) \leftarrow \mathcal{R}(s,a) + \gamma \sum_{s'} \mathcal{P}(s,a,s') \max_{a'} Q(s',a') \\
&Q(S,A) \leftarrow Q(S,A) + \alpha\left(R + \gamma \max_{a'} Q(S',a') - Q(S,A)\right)
\end{aligned}
$$

Each TD algorithm is the DP algorithm in the same row with its sums replaced by a single sampled step. All three sample the sum over $$\mathcal{P}$$. TD learning and SARSA also sample the sum over $$\pi$$, and Q-learning keeps its maximum exact. The step size $$\alpha$$ then averages the samples over time.

A note on the slide: the labels of the second and third rows read "Bellman expectation equation for $$Q^\pi(s)$$" and "Bellman optimality equation for $$Q^\pi(s)$$". Based on the equations on slides 32 and 33, they refer to $$Q^\pi(s,a)$$ and $$Q^\ast(s,a)$$.

## Summary

1. Policy iteration needs an improvement step. Greedy improvement on $$V$$ requires $$\mathcal{R}$$ and $$\mathcal{P}$$, so it is unavailable without a model.
2. Greedy improvement on $$Q$$ is a lookup, $$\arg\max_{a} Q(s,a)$$, so the agent estimates $$Q$$ in the place of $$V$$.
3. $$Q^\pi$$ can be estimated by Monte Carlo, with target $$G_t$$, or by TD, with target $$R_t + \gamma Q(S_{t+1}, A_{t+1})$$.
4. A greedy policy stops visiting some actions, so their estimates never improve. The $$\epsilon$$-greedy policy keeps a probability of $$\epsilon / \lvert \mathcal{A} \rvert$$ on every action.
5. Evaluation can be reduced to a single update per step, with the policy improved continuously.
6. SARSA uses the target $$R + \gamma Q(S', A')$$, samples the Bellman expectation equation and is on-policy.
7. Q-learning uses the target $$R + \gamma \max_{a'} Q(S', a')$$, samples the Bellman optimality equation and is off-policy.

## References

- K. Wang, [*Model-free RL: Q-learning and SARSA*](/Gatech-CSE6740/assets/semesters/fall-2026/lectures/23/lecture-23.pdf), CSE/ISyE 6740 Computational Data Analysis, Lecture 23, Georgia Tech, November 23, 2026, slides 20–36. All figures are from these slides.
- R. S. Sutton and A. G. Barto, [*Reinforcement Learning: An Introduction*](http://incompleteideas.net/book/the-book-2nd.html), 2nd edition, MIT Press, 2018. Sections 4.6, 5.4, 5.5, 6.4 and 6.5, and Example 6.6.
- C. J. C. H. Watkins and P. Dayan, "Q-learning," *Machine Learning*, 8:279–292, 1992.
- S. Singh, T. Jaakkola, M. L. Littman and C. Szepesvári, "Convergence results for single-step on-policy reinforcement-learning algorithms," *Machine Learning*, 38:287–308, 2000.
- D. Silver, [*UCL Course on Reinforcement Learning*](https://www.davidsilver.uk/teaching/), Lecture 5: Model-Free Control, 2015.

AI assistance: Claude was used to edit these notes from the lecture slides, including the explanations, the worked examples and the equation typesetting. The contributor reviewed and verified the content.
