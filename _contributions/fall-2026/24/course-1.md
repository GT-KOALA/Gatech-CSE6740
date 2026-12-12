---
semester: fall-2026
lecture_number: "24"
slot: course-1
slot_order: 1
role: course_material
role_label: Course materials
tab_title: Core explanation I
assignee: robyun
issue: 87
---
## Lecture 24 Deep RL
### _Covering topic_: Function approximation for value functions

### _Summary_:
  When there are too many states to store a value table, we learn a parameterized function $$f (s; w)$$ instead and train it with gradient descent (GD), like a regression problem. The difference from standard regression is that we must construct the labels ourselves from experience.

### _Introduction_:
  In the last few lectures, we talked about policy evaluation and policy iteration to learn the action-value (Q) and state-value (V) functions. In practice, we might have a large number of or continuous states and actions that we can't represent in tables, which can be problematic for model-free learning. So we don't need to maintain a table for deep RL; we can just maintain the functions. We learn a parameterized function, $$V(s;w)$$ or $$Q(s,a;w)$$, such as a linear model or a neural network. This is still model-free: we update $$w$$ from sampled transitions $$(S_t, A_t, R_t, S_{t+1})$$ and never need to know or learn the environment's transition probabilities $$P(s' \mid s,a)$$.

## _Function approximators_:
We replace the table with a parameterized function:
$$V(s;w) \approx V^\pi(s), \qquad Q(s,a;w) \approx Q^\pi(s,a)$$
In class, we learned many function approximators, but we focused only on linear and neural network approximators since they are easily differentiable.

#### Linear and neural-network approximators
Features. $$\phi(s)$$ is a vector of numbers that describes the state. For $$Q$$, the feature vector $$\phi(s, a)$$ describes the state and the action together.
So basically, treat state and action as features, and train V and Q as target labels.

**Linear approximator**:

$$V(s;w) = \phi(s)^\top w, \qquad Q(s,a;w) = \phi(s,a)^\top w$$
- Each weight $$w_i$$ says how much feature $$i$$ contributes to the value.
- The gradient is: $$\nabla_w V(s;w) = \phi(s)$$.

**Neural-network approximator**:

$$V(s;w) = NN_w(s), \qquad Q(s,a;w) = NN_w(s,a)$$
- $$w$$ means all the weights and biases of the network.
- Each node computes a weighted sum ($$\Sigma$$) and then a nonlinearity ($$\int$$). These are the $$\Sigma\!\int$$ circles in the slide's diagram.
- $$\nabla_w$$ is computed by backpropagation, which is the chain rule applied layer by layer.

## _State-value approximation_:
If we know the true value $$V^\pi(s)$$ for every state we visit. Then this is an ordinary regression:
- The state will be the input/feature.
- $$V^\pi (s)$$ will be the target label.
- $$V(s;w)$$ will be our prediction.

Then we can calculate:

**Mean squared error (MSE) loss:**

$$J(w) = \frac{1}{2}\sum_{s\sim\pi}\Big(\underbrace{V^\pi(s)}_{\text{target } y} - \underbrace{V(s;w)}_{\text{prediction}}\Big)^2$$

and **Gradient:**

$$\nabla_w J(w) = \sum_{s\sim\pi} \underbrace{-\big(y - V(s;w)\big)\,\nabla_w V(s;w)}_{\Delta w}$$

- $$\big(y - V(s;w)\big)$$ is the error that tells us how wrong the prediction is, and in which direction.
- $$\nabla_w V(s;w)$$ tells us which weights (and directions) in weight space affected the prediction the most.
A gradient-descent step will be $$w \leftarrow w - \alpha\Delta w = w + \alpha\big(y - V(s;w)\big)\nabla_w V(s;w)$$.

In RL, there is no supervisor. So $$V^\pi$$ is what we are trying to learn, and we only have experience samples.

#### Constructing the target from samples: MC vs TD
We observe a trajectory of samples $$S_t, A_t, R_t, S_{t+1}, \dots$$. We can use it as a proxy to approximate the V function. We replace the unknown target $$y = V^\pi(S_t)$$ with something we can compute from those samples.

**Monte Carlo (MC) target: use the actual return**:

$$y = G_t$$

$$\Delta w = -\big(G_t - V(S_t;w)\big)\,\nabla_w V(S_t;w)$$

- $$V^\pi(s) = \mathbb{E}[G_t \mid S_t = s]$$, so each observed $$G_t$$ is an unbiased sample of the true target.
- However, we must wait until the episode ends to know $$G_t$$. Also, $$G_t$$ adds up many random rewards, so it has high variance.

**Temporal-difference (TD) target: one real reward plus our own guess for the rest**:

$$y = R_t + \gamma V(S_{t+1};w)$$

$$\Delta w = -\big(R_t + \gamma V(S_{t+1};w) - V(S_t;w)\big)\,\nabla_w V(S_t;w)$$

The bracket is the **TD error**:

$$\delta_t = R_t + \gamma V(S_{t+1};w) - V(S_t;w)$$

- Using our own estimate inside the target is called **bootstrapping**.

**Semi-gradient update:** The TD target $$y = R_t + \gamma V(S_{t+1};w)$$ also depends on $$w$$. When computing $$\Delta w$$, we hold the target fixed (treat it as a constant label) and differentiate only the prediction $$V(S_t;w)$$. So the TD update is a **semi-gradient**, not the full gradient of the squared TD error. The full gradient would also differentiate through the target:

$$\nabla_w \tfrac{1}{2}\delta_t^2 = \delta_t\big(\gamma\,\nabla_w V(S_{t+1};w) - \nabla_w V(S_t;w)\big)$$

The semi-gradient update drops the $$\gamma\,\delta_t\,\nabla_w V(S_{t+1};w)$$ term, which leaves $$\Delta w = -\delta_t\,\nabla_w V(S_t;w)$$ as above. This is the standard TD update, and DQN later makes the "hold the target fixed" idea explicit by computing the target with frozen parameters $$w^{old}$$.

Comparing the 2:

|                     | MC                              | TD                                      |
| ------------------- | ------------------------------- | --------------------------------------- |
| Target $$y$$          | $$G_t$$                           | $$R_t + \gamma V(S_{t+1};w)$$             |
| When you can update | After the episode ends          | After every single step                 |
| Bias                | Unbiased                        | Biased (relies on the current estimate) |
| Variance            | High (sums many random rewards) | Lower (one random reward)               |

(Table reference: Claude)

## _Action-value approximation_:
Similar to state-value, but now we use $$Q$$. The input is a (state, action) pair and the label is $$Q^\pi(s, a)$$.

**Loss:**

$$J(w) = \frac{1}{2}\sum_{s,a\sim\pi}\Big(\underbrace{Q^\pi(s,a)}_{\text{target } y} - \underbrace{Q(s,a;w)}_{\text{prediction}}\Big)^2$$

**Gradient:**

$$\nabla_w J(w) = \sum_{s,a\sim\pi} \underbrace{-\big(y - Q(s,a;w)\big)\,\nabla_w Q(s,a;w)}_{\Delta w}$$

**MC target**, $$y = G_t$$:

$$\Delta w = -\big(G_t - Q(S_t,A_t;w)\big)\,\nabla_w Q(S_t,A_t;w)$$

**TD target**, $$y = R_t + \gamma Q(S_{t+1},A_{t+1};w)$$:

$$\Delta w = -\big(R_t + \gamma Q(S_{t+1},A_{t+1};w) - Q(S_t,A_t;w)\big)\,\nabla_w Q(S_t,A_t;w)$$

As with $$V$$, the TD target $$R_t + \gamma Q(S_{t+1}, A_{t+1};w)$$ depends on $$w$$ but is held fixed when differentiating, so this is also a semi-gradient update. With $$\delta_t = R_t + \gamma Q(S_{t+1},A_{t+1};w) - Q(S_t,A_t;w)$$, the full gradient of $$\tfrac{1}{2}\delta_t^2$$ would include an extra $$\gamma\,\delta_t\,\nabla_w Q(S_{t+1},A_{t+1};w)$$ term, which we drop.

## _Gradient TD learning algorithm_:

Pick a function approximator $$V(s; w)$$ or $$Q(s, a; w)$$, and initialize $$w$$
Loop:
- Sample a step  $$S_t, A_t, R_t, S_{t+1}$$   (plus $$A_{t+1}$$ for $$Q$$)
- Compute $$Δw$$   (from the table below)
- Update  $$w \leftarrow w - \alpha \Delta w$$

|        | $$\Delta w$$ for the $$V$$ function                                    | $$\Delta w$$ for the $$Q$$ function                                                    |
| ------ | ------------------------------------------------------------------ | ---------------------------------------------------------------------------------- |
| **MC** | $$-\big(G_t - V(S_t;w)\big)\nabla_w V(S_t;w)$$                       | $$-\big(G_t - Q(S_t,A_t;w)\big)\nabla_w Q(S_t,A_t;w)$$                               |
| **TD** | $$-\big(R_t + \gamma V(S_{t+1};w) - V(S_t;w)\big)\nabla_w V(S_t;w)$$ | $$-\big(R_t + \gamma Q(S_{t+1},A_{t+1};w) - Q(S_t,A_t;w)\big)\nabla_w Q(S_t,A_t;w)$$ |

## _Control with Q function approximation_:

We use the same recipe as policy evaluation. It alternates between two steps (see lecture 24, slide 13 for the graphic):

1. **Policy evaluation.** Run gradient TD updates so that $$Q(\cdot,\cdot;w) \approx Q^\pi(\cdot,\cdot)$$.
2. **Policy improvement.** Make the policy $$\epsilon$$-greedy with respect to the current $$Q$$.

### $$\epsilon$$-greedy policy (policy improvement)

$$\pi(a \mid s) =
\begin{cases}
1 - \epsilon + \dfrac{\epsilon}{\lvert\mathcal{A}\rvert}, & \text{if } a = \arg\max_{a'} Q(s,a';w) \\
\dfrac{\epsilon}{\lvert\mathcal{A}\rvert}, & \text{otherwise}
\end{cases}$$

- With probability $$1-\epsilon$$, take the best action. With probability $$\epsilon$$, pick an action uniformly at random. The random pick can also land on the best action, which is why the greedy action gets the extra $$\epsilon/\lvert\mathcal{A}\rvert$$.


#### Reference
- Claude: for converting my handwritten notes to text, making the tables above, and walking me through some of the math.
- Lecture 24 slide



