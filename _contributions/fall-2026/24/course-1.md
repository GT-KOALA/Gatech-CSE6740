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
  When there are too many states to store a value table, we learn a parameterized function $f (s; w)$ instead and train it with gradient descent (GD), like a regression problem. The difference from standard regression is that we must construct the labels ourselves from experience.

### _Introduction_: 
  In the last few lectures, we talked about policy evaluation and policy iteration to learn the action-value (Q) and state-value (V) functions. In practice, we might have a large number of or continuous states and actions that we can't represent in tables, which can be problematic for model-free learning. So we don't need to maintain a table for RL with models; we can just maintain the functions. 

### _Function approximators_:
We replace the table with a parameterized function:
$$V(s;w) \approx V^\pi(s), \qquad Q(s,a;w) \approx Q^\pi(s,a)$$
In class, we learned many function approximators, but we focused only on linear and neural network approximators since they are easily differentiable. 

#### Linear and neural-network approximators
Features. $\phi(s)$ is a vector of numbers that describes the state. For $Q$, the feature vector $\phi(s, a)$ describes the state and the action together. 
So basically, treat state and action as features, and train V and Q as target labels.

**Linear approximator**:

$$V(s;w) = \phi(s)^\top w, \qquad Q(s,a;w) = \phi(s,a)^\top w$$
- Each weight $w_i$ says how much feature $i$ contributes to the value.
- The gradient is: $\nabla_w V(s;w) = \phi(s)$.

**Neural-network approximator**:

$$V(s;w) = NN_w(s), \qquad Q(s,a;w) = NN_w(s,a)$$
- $w$ means all the weights and biases of the network.
- Each node computes a weighted sum ($\Sigma$) and then a nonlinearity ($\int$). These are the $\Sigma\!\int$ circles in the slide's diagram.
- $\nabla_w$ is computed by backpropagation, which is the chain rule applied layer by layer. 

### _State-value approximation_:
If we know the true value $V^\pi(s)$ for every state we visit. Then this is an ordinary regression:
- The state will be the input/feature.
- $V^\pi (s)$ will be the target label.
- $V(s;w)$ will be our prediction.

Then we can calculate:

**Mean squared error (MSE) loss:**
$$J(w) = \frac{1}{2}\sum_{s\sim\pi}\Big(\underbrace{V^\pi(s)}_{\text{target } y} - \underbrace{V(s;w)}_{\text{prediction}}\Big)^2$$

and **Gradient:**
$$\nabla_w J(w) = \sum_{s\sim\pi} \underbrace{-\big(y - V(s;w)\big)\,\nabla_w V(s;w)}_{\Delta w}$$

- $\big(y - V(s;w)\big)$ is the error that tells us how wrong the prediction is, and in which direction.
- $\nabla_w V(s;w)$ tells us which weights (and directions) in weight space affected the prediction the most.
A gradient-descent step will be $w \leftarrow w - \alpha\Delta w = w + \alpha\big(y - V(s;w)\big)\nabla_w V(s;w)$.

In RL, there is no supervisor. So $V^\pi$ is what we are trying to learn, and all we have are experience samples.

#### Constructing the target from samples: MC vs TD
We observe a trajectory of samples $S_t, A_t, R_t, S_{t+1}, \dots$. We can use it as a proxy to approximate the V function. We replace the unknown target $y = V^\pi(S_t)$ with something we can compute from those samples.
**Monte Carlo (MC) target: use the actual return**:
$$y = G_t$$
$$\Delta w = -\big(G_t - V(S_t;w)\big)\,\nabla_w V(S_t;w)$$
- $V^\pi(s) = \mathbb{E}[G_t \mid S_t = s]$, so each observed $G_t$ is an unbiased sample of the true target. 




