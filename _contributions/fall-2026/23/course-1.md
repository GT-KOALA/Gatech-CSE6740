---
semester: fall-2026
lecture_number: "23"
slot: course-1
slot_order: 1
role: course_material
role_label: Course materials
tab_title: Core explanation I
assignee: IzzyS0408
issue: 85
---

## What these notes cover

Slides 1–19 of Lecture 23 ask one question: how good is a fixed policy $$\pi$$ when we do not know the transition and reward functions? These notes explain why this setting matters, the two model-free methods that answer it (**Monte Carlo policy evaluation** and **temporal-difference learning**), and how they compare with model-based methods.

### Notation

| Symbol | Meaning |
|---|---|
| $$\mathcal{S}, \mathcal{A}$$ | State space and action space (known) |
| $$\mathcal{P}(s, a, s^{\prime})$$ | Transition function (unknown here) |
| $$\mathcal{R}(s, a)$$ | Reward function (unknown here) |
| $$\pi$$ | The fixed policy being evaluated |
| $$S_t, A_t, R_t$$ | State, action and reward at time step t |
| $$\gamma \in [0, 1]$$ | Discount factor |
| $$G_t$$ | Return: discounted sum of future rewards |
| $$V^{\pi}(s)$$ | True value of a state under the policy |
| $$V(s)$$ | Our estimate of that value |
| $$N(s)$$ | Number of visits to a state |
| $$\alpha$$ | Step size (learning rate) |

## 1. Why model-free? (slides 3–7)

In the last lecture, we used **dynamic programming** to evaluate a policy. It repeats the Bellman equation:

$$
V^{\pi}(s) = \sum_{a} \pi(a \mid s) \Big[ \mathcal{R}(s, a) + \gamma \sum_{s^{\prime}} \mathcal{P}(s, a, s^{\prime}) \, V^{\pi}(s^{\prime}) \Big].
$$

This equation needs $$\mathcal{P}$$ and $$\mathcal{R}$$. Together they are called the **model** of the environment. In the model-free setting, we still know the states and actions, but we do not know $$\mathcal{P}$$ or $$\mathcal{R}$$. We can still act in the environment and see what happens. We just cannot calculate the expectation directly.

The lecture gives two examples:

- **The student MDP.** The states are Class 1, Class 2, Class 3, Pass and Sleep. In the model-free version, the probabilities and rewards on the arrows are hidden. A student only learns them by actually taking the course.
- **A grid world.** Some cells have an unknown reward. The agent only finds out by stepping on them.

**The evaluation problem.** We are given $$\pi$$. We want $$V^{\pi}(s)$$ for every state, without knowing $$\mathcal{P}$$ or $$\mathcal{R}$$. There are two groups of methods:

| Group | Algorithms | What they need |
|---|---|---|
| Model-based | Exhaustive search, dynamic programming | $$\mathcal{P}$$ and $$\mathcal{R}$$ |
| Model-free | Monte Carlo policy evaluation, TD learning | Only samples from the environment |

In short, model-based methods *calculate* the average over all possible next states. Model-free methods *estimate* it from the next states that actually happened.

## 2. Monte Carlo policy evaluation (slides 8–13)

### 2.1 What we are estimating

The **return** $$G_t$$ is the total discounted reward from time $$t$$ onward, along one trajectory:

$$
G_t = R_t + \gamma R_{t+1} + \gamma^2 R_{t+2} + \cdots = \sum_{k=0}^{\infty} \gamma^k R_{t+k}.
$$

The **value** of a state is the expected return if we start there and follow $$\pi$$:

$$
V^{\pi}(s) = \mathbb{E}_{\pi}\left[ G_t \mid S_t = s \right].
$$

The difference matters. $$G_t$$ comes from *one* run, so it is random. $$V^{\pi}(s)$$ is the average over *all possible* runs. We cannot calculate this average without the model, but we can estimate it by averaging many sampled returns. That is the idea of Monte Carlo.

### 2.2 The basic algorithm: count and average

Monte Carlo is simple: start from a state many times, see what happens, and take the average. The steps are:

1. Use $$\pi$$ to sample a full trajectory $$S_1, A_1, R_1, S_2, A_2, R_2, \ldots, S_T, A_T, R_T$$ until it ends.
2. Since the whole trajectory is known, compute the return $$G_t$$ for every time step.
3. For each visited state, add 1 to its visit count, add $$G_t$$ to its running sum, and set its value to the average:

$$
N(S_t) \leftarrow N(S_t) + 1, \qquad \text{Sum}(S_t) \leftarrow \text{Sum}(S_t) + G_t, \qquad V(S_t) \leftarrow \frac{\text{Sum}(S_t)}{N(S_t)}.
$$

By the law of large numbers, $$V(s) \to V^{\pi}(s)$$ as $$N(s) \to \infty$$. This holds as long as every state keeps being visited and the expected return is finite. Each $$G_t$$ is a real sample, so this estimate does not rely on any guess.

Note: this algorithm counts *every* visit to a state, even if the state appears twice in one trajectory. This is called *every-visit* MC. Another version, *first-visit* MC, only counts the first visit in each trajectory. Both converge to $$V^{\pi}$$ [2, Ch. 5].

### 2.3 From a running sum to an incremental update

We do not need to store the running sum. Suppose $$V(S_t)$$ is the average of the old returns, and a new return $$G_t$$ comes in. Here $$N(S_t)$$ already counts the new visit. The new average is:

$$
V(S_t) \leftarrow \frac{V(S_t)\,\big(N(S_t) - 1\big) + G_t}{N(S_t)} = V(S_t) + \frac{1}{N(S_t)} \Big( G_t - V(S_t) \Big).
$$

The right side means: take the old estimate and move it a little toward the new sample. The term $$G_t - V(S_t)$$ is the error between what we saw and what we predicted. The term $$1/N(S_t)$$ is the step size.

*Quick check.* A state gets returns 4, 8 and 6, starting from $$V = 0$$. The updates give $$0 + \tfrac{1}{1}(4 - 0) = 4$$, then $$4 + \tfrac{1}{2}(8 - 4) = 6$$, then $$6 + \tfrac{1}{3}(6 - 6) = 6$$. This equals the plain average $$(4 + 8 + 6)/3 = 6$$.

### 2.4 A constant step size $$\alpha$$

This update looks like a gradient step: move the estimate in the direction of the error. So we can replace $$1/N(S_t)$$ with a fixed **learning rate** $$\alpha \in (0, 1]$$. This gives the following algorithm:

> **Monte Carlo policy evaluation**
>
> - Given $$\pi$$ and an environment, initialize $$V(s)$$ for all $$s \in \mathcal{S}$$.
> - Repeat until convergence:
>   - Sample a trajectory $$S_1, A_1, R_1, \ldots, S_T, A_T, R_T$$ with $$\pi$$.
>   - For each $$S_t$$ with return $$G_t$$: $$V(S_t) \leftarrow V(S_t) + \alpha \big( G_t - V(S_t) \big)$$.
> - Return $$V(s)$$ for all $$s$$.

A fixed $$\alpha$$ is simpler, because we do not need to keep a counter. It also gives recent returns more weight. With $$1/N$$, a new return barely changes the estimate after many visits. With a fixed $$\alpha$$, every new return still matters. The downside is that the estimate never fully settles. It keeps moving a little around $$V^{\pi}(s)$$, and a smaller $$\alpha$$ means smaller movements.

### 2.5 Example: the student MDP (slide 13)

Treat Sleep as the end state. If we do not know how the course works, Monte Carlo says: take the course many times, record what happens, and average. This is what the slide means by "take as many CDAs as possible". It also shows the weakness of MC. One sample is a whole semester, so collecting many samples is very slow.

Here is one sampled trajectory, with $$\gamma = 1$$, $$\alpha = 0.5$$ and all values starting at 0. It follows the lower (green) arrows between classes and then goes from Pass to Sleep. The rewards come from the slide, but the path is just an example:

$$
\text{Class 1} \xrightarrow{R=-2} \text{Class 2} \xrightarrow{R=-2} \text{Class 3} \xrightarrow{R=10} \text{Pass} \xrightarrow{R=-1} \text{Sleep}.
$$

We add up the rewards from each state to the end to get the returns, then do one MC update:

| State | Return $$G_t$$ | New $$V$$ after one MC update |
|---|---|---|
| Class 1 | $$-2 - 2 + 10 - 1 = 5$$ | $$0 + 0.5(5 - 0) = 2.5$$ |
| Class 2 | $$-2 + 10 - 1 = 7$$ | $$3.5$$ |
| Class 3 | $$10 - 1 = 9$$ | $$4.5$$ |
| Pass | $$-1$$ | $$-0.5$$ |

After just one episode, the +10 reward for passing already affects the value of Class 1. MC sees the whole future at once. But none of these updates can happen until the episode reaches Sleep.

## 3. Temporal-difference learning (slides 14–18)

### 3.1 The problem with Monte Carlo

Monte Carlo works, but it is slow. We only know $$G_t$$ after the trajectory ends, so every update has to wait until the end of the episode. In the student MDP, that is a whole semester. In real problems, an episode can take hundreds or thousands of steps. Also, the MC method here needs episodes that end, so it does not fit tasks that keep going forever.

TD learning fixes this. It updates after **every single step** $$(S_t, A_t, R_t, S_{t+1})$$, and uses the Bellman equation to fill in the part of the future that has not happened yet.

### 3.2 From the MC update to the TD update

We can get TD directly from the MC update. First, the return can be split into the first reward plus the rest. This is always exactly true:

$$
G_t = R_t + \gamma R_{t+1} + \gamma^2 R_{t+2} + \cdots = R_t + \gamma \big( R_{t+1} + \gamma R_{t+2} + \cdots \big) = R_t + \gamma G_{t+1}.
$$

Now put this into the MC update:

$$
\begin{aligned}
V(S_t) &\leftarrow V(S_t) + \alpha \big( G_t - V(S_t) \big) \\
&= V(S_t) + \alpha \big( R_t + \gamma G_{t+1} - V(S_t) \big) \\
&\approx V(S_t) + \alpha \big( R_t + \gamma V(S_{t+1}) - V(S_t) \big).
\end{aligned}
$$

The first two lines are exactly equal. The last line is an approximation, and it is the key idea of TD. We still do not know $$G_{t+1}$$ at this point. But on average it equals $$V^{\pi}(S_{t+1})$$. We do not know the true $$V^{\pi}$$ either, but we have our current estimate $$V$$. So we use $$V(S_{t+1})$$ as a stand-in for "everything that happens after the next step".

This gives the **TD(0) update**:

$$
V(S_t) \leftarrow V(S_t) + \alpha \Big( \underbrace{R_t + \gamma V(S_{t+1})}_{\text{TD target}} - V(S_t) \Big).
$$

Two terms are worth remembering:

- **TD target** $$R_t + \gamma V(S_{t+1})$$: one real reward plus our estimate of the rest.
- **TD error** $$\delta_t = R_t + \gamma V(S_{t+1}) - V(S_t)$$: how far our current estimate is from the target.

Using our own estimate inside the target is called **bootstrapping**. TD bootstraps. MC does not.

### 3.3 The TD algorithm (slide 17)

> **TD policy evaluation**
>
> - Given $$\pi$$ and an environment, initialize $$V(s)$$ for all $$s \in \mathcal{S}$$.
> - Repeat until convergence:
>   - Sample one step $$(S_t, A_t, R_t, S_{t+1})$$ by following $$\pi$$.
>   - Update $$V(S_t) \leftarrow V(S_t) + \alpha \big( R_t + \gamma V(S_{t+1}) - V(S_t) \big)$$.
> - Return $$V(s)$$ for all $$s$$.

Each update only needs the current state, the reward and the next state. It does not need the earlier steps or the later ones. If the next state is the end state, its value is 0, so the target is just $$R_t$$.

### 3.4 The same example with TD

We use the same trajectory as in Section 2.5 ($$\gamma = 1$$, $$\alpha = 0.5$$, all values start at 0). This time we update after each step, using the current value of the next state:

| Step | TD target $$R_t + V(S_{t+1})$$ | New value |
|---|---|---|
| Class 1 → Class 2 | $$-2 + 0 = -2$$ | $$V(\text{Class 1}) = -1$$ |
| Class 2 → Class 3 | $$-2 + 0 = -2$$ | $$V(\text{Class 2}) = -1$$ |
| Class 3 → Pass | $$10 + 0 = 10$$ | $$V(\text{Class 3}) = 5$$ |
| Pass → Sleep | $$-1 + 0 = -1$$ | $$V(\text{Pass}) = -0.5$$ |

After one episode, the +10 reward has only reached Class 3, the state just before it. Class 1 and Class 2 still look bad, because the next state's value was still 0 when they were updated. If we run the same trajectory again, $$V(\text{Class 3})$$ becomes 7.25 and $$V(\text{Class 2})$$ becomes 1. In this example, the good news moves back one state each time we replay the trajectory.

So the two methods behave differently. MC passes information back along the whole trajectory at once, but it must wait until the end. TD updates right away, but it passes information back one step at a time.

The student example changes too. With TD, we do not need each student to finish the whole course first. We can ask many students to take the course and learn from each small piece of their experience as it happens. Every single step is useful on its own, so steps from many different students can all improve the same value estimates. This is why TD uses samples more efficiently.

## 4. Summary: four ways to evaluate a policy (slide 19)

The four methods can be placed on two axes. A similar diagram appears in Sutton and Barto [2].

- **Full vs. sample backup.** A full backup averages over *every* possible next state, using $$\mathcal{P}$$ and $$\mathcal{R}$$. A sample backup only uses the next state that actually happened.
- **Shallow vs. deep backup.** A shallow backup looks one step ahead and uses a value estimate for the rest. A deep backup follows the trajectory all the way to the end.

| | Shallow (one step) | Deep (to the end) |
|---|---|---|
| **Full backup (model-based)** | Dynamic programming: unbiased, more efficient | Exhaustive search: unbiased, less efficient |
| **Sample backup (model-free)** | TD learning: some bias, more efficient | Monte Carlo: unbiased, less efficient |

What the labels mean:

- **Bias.** MC uses the real return $$G_t$$, and its average is exactly $$V^{\pi}(S_t)$$, so MC is unbiased. TD uses the estimate $$V(S_{t+1})$$ in its target. Early in learning, this estimate is often wrong, so the TD target is a bit off. This is the "some bias" on the slide.
- **Efficiency.** Shallow methods learn from one step, so they can update right away. Deep methods have to look at (exhaustive search) or wait for (MC) the whole future.

There is also a trade-off in variance. A single MC return adds up many random rewards, so it can change a lot from one run to the next. A TD target only depends on one step (one reward and one next state), so it usually changes less. Neither method is always better. Which one works better depends on the problem.

## References

[1] Kai Wang. *Model-Free RL*, CSE/ISyE 6740 Lecture 23, Georgia Tech, November 23, 2026 (lecture slides 1–19).

[2] Richard S. Sutton and Andrew G. Barto. *Reinforcement Learning: An Introduction*, 2nd ed., MIT Press, 2018. Chapters 5 (Monte Carlo methods) and 6 (temporal-difference learning). Available at [incompleteideas.net/book/the-book-2nd.html](http://incompleteideas.net/book/the-book-2nd.html).

## AI assistance disclosure

I wrote these notes from the lecture slides and my own lecture notes. Claude helped organize the material into this structure and format the equations.
