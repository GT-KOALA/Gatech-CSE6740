---
semester: fall-2026
lecture_number: "24"
slot: course-2
slot_order: 2
role: course_material
role_label: Course materials
tab_title: Core explanation II
assignee: navyanneldho
issue: 88
---
## Experience Replay and Deep Q-Networks

Function approximation allows value functions to be represented without storing a separate entry for every state or state-action pair. Past interactions with the environment can be reused to train an action-value function approximator $$Q(s,a;w)$$ more efficiently. Here, $$w$$ denotes the trainable parameters and $$\gamma$$ is the discount factor.

### Sample efficiency and experience replay

In a basic online learning procedure, the agent interacts with the environment, observes a transition, computes a stochastic gradient, and updates the parameters. If each transition is used only once, one million gradient updates require one million interactions. This is costly when obtaining experience requires a physical experiment or an expensive simulation.

**Experience replay** allows the agent to retain and reuse previous transitions. After taking action $$A_t$$ in state $$S_t$$, receiving reward $$R_t$$, and reaching state $$S_{t+1}$$, the agent stores the tuple

$$
e_t=(S_t,A_t,R_t,S_{t+1})
$$

in a replay memory $$D$$. Rather than training exclusively on the most recent transition, the agent draws a random mini-batch $$D_{\mathrm{mini}}$$ from this memory and uses it to update the value function.

Replaying transitions improves sample efficiency because an interaction can contribute to several updates. Random sampling also reduces the correlation between successive training examples: neighboring transitions in a trajectory are often similar, whereas a replay batch can contain experiences from different parts of the trajectory or from different episodes. Replay does not create new environment observations, but it allows existing observations to be used more effectively.

### Fixed Q-targets in DQN

A Deep Q-Network (DQN) approximates the optimal action-value function using a neural network. For a transition $$(s,a,r,s')$$, the ordinary Q-learning target based on the current parameters would be

$$
y=r+\gamma\max_{a'\in\mathcal A}Q(s',a';w)
$$

The same parameters $$w$$ appear in both this target and the prediction $$Q(s,a;w)$$. Consequently, an update that changes the prediction can also change the target, making the learning problem less stable.

DQN addresses this issue by keeping a second set of parameters, $$w^{\mathrm{old}}$$, fixed over several training updates. The two networks have distinct roles:

- The **online network** $$Q(s,a;w)$$ estimates the current action values and is updated during training.
- The **target network** $$Q(s',a';w^{\mathrm{old}})$$ provides the bootstrap estimate for constructing the regression target. Its parameters are not differentiated or updated during the online network's gradient step.

For a nonterminal next state, the DQN target is

$$
y=r+\gamma\max_{a'\in\mathcal A}Q(s',a';w^{\mathrm{old}})
$$

For a terminal transition there is no subsequent return, so $$y=r$$. In an implementation, the replay memory therefore also records whether the transition ended the episode.

The target network parameters can periodically be replaced with the current online parameters, $$w^{\mathrm{old}}\leftarrow w$$. The target is thus not permanently fixed; it changes on a slower schedule than the online prediction. Experience replay and fixed Q-targets address different problems and are used together in DQN.

### Loss function and parameter update

As in value function approximation, we can treat learning as a regression problem. The target is now constructed using the observed reward and the fixed target network. The resulting squared-error objective is

$$
J(w)=\frac{1}{2}\mathbb E_{(s,a,r,s')\sim D_{\mathrm{mini}}}\left[\left(r+\gamma\max_{a'}Q(s',a';w^{\mathrm{old}})-Q(s,a;w)\right)^2\right].
$$

For a mini-batch of $$B$$ transitions, let $$y_i$$ denote the target for transition $$i$$. The empirical loss becomes

$$
J(w)=\frac{1}{2B}\sum_{i=1}^{B}\left(y_i-Q(s_i,a_i;w)\right)^2
$$

Since the targets are fixed with respect to $$w$$ during the update, applying the chain rule gives

$$
\nabla_w J(w)=-\frac{1}{B}\sum_{i=1}^{B}\left(y_i-Q(s_i,a_i;w)\right)\nabla_w Q(s_i,a_i;w)
$$

The gradient descent step with learning rate $$\alpha$$ is therefore

$$
w\leftarrow w+\frac{\alpha}{B}\sum_{i=1}^{B}\left(y_i-Q(s_i,a_i;w)\right)\nabla_w Q(s_i,a_i;w)
$$

The difference between the target and prediction is the temporal-difference error. A positive error indicates that the target exceeds the current prediction; a negative error indicates the reverse. The gradient determines how the network weights should change to reduce this discrepancy.

**Illustrative example.** Suppose a sampled nonterminal transition gives $$r=2$$, $$\gamma=0.9$$, and the target network estimates action values of 3, 5, and 4 at the next state. If the online prediction for the action actually taken is $$Q(s,a;w)=4$$, then

$$
\begin{aligned}
y&=2+0.9\max(3,5,4)=6.5,\\
\delta&=6.5-4=2.5,\\
J(w)&=\frac12(2.5)^2=3.125.
\end{aligned}
$$

The target uses the maximum **next-state** action value from the target network, while the prediction uses the **current-state action actually taken** from the online network.

### DQN training procedure

1. Initialize the online network, copy its parameters into the target network, and initialize the replay memory.
2. Select an action using an $$\epsilon$$-greedy policy based on the online Q-network.
3. Execute the action and store the resulting transition in the replay memory.
4. Randomly sample a mini-batch of stored transitions.
5. Compute each Q-learning target using the fixed target network (or the immediate reward for a terminal transition).
6. Calculate the mini-batch loss and update the online parameters by gradient descent.
7. Periodically refresh the target network and repeat the process.

DQN is an **off-policy** method: the agent may gather data using an exploratory behavior policy, but the maximum in the Q-learning target corresponds to greedy action selection. This distinction permits learning from transitions generated by earlier behavior policies without requiring that every stored action was greedy.

DQN can be applied to a variety of control problems. Two examples are:

- [ConvNetJS Deep Q-Learning demo](https://cs.stanford.edu/people/karpathy/convnetjs/demo/rldemo.html): a simulated agent uses sensor observations and discrete turning actions to navigate an environment containing beneficial and harmful objects. It gradually learns which actions lead to better rewards.
- [PyTorch reinforcement learning tutorial](https://pytorch.org/tutorials/intermediate/reinforcement_q_learning.html): the CartPole agent observes the cart and pole state and chooses between pushing left and right, learning to balance the pole for longer periods. The tutorial implements replay memory and a target network; it uses a Huber loss and soft target updates, which are practical alternatives to squared-error loss and periodic hard updates of the target network.

## Policy Optimization

A value-based method learns how desirable each action is before constructing a policy from those values. In some problems, however, it is simpler to describe a good action than to estimate its entire future return.

For example, consider an agent trying to move toward a goal. A simple policy might direct the agent toward the right when it is left of the goal and toward the left when it is right of the goal. In contrast, assigning an accurate value to each possible action could require accounting for distance, future motion, and energy or fuel consumption. This motivates learning the policy directly.

We represent a stochastic policy by a parameterized function $$\pi_\theta$$, where $$\theta$$ denotes the policy parameters. For a discrete action space,

$$
\pi_\theta:\mathcal S\rightarrow\Delta^{\mathcal A},
$$

where $$\Delta^{\mathcal A}$$ is the set of probability distributions over actions. The quantity $$\pi_\theta(a\mid s)$$ is the probability of selecting action $$a$$ in state $$s$$. For each state, the policy satisfies

$$
\pi_\theta(a\mid s)\geq 0,\qquad \sum_{a\in\mathcal A}\pi_\theta(a\mid s)=1.
$$

A neural network can take the state as input and use a softmax output to produce these probabilities. For continuous actions, the policy may instead parameterize a probability density, such as a Gaussian distribution over a control input.

Unlike Q-learning, which first scores possible actions, policy optimization directly adjusts $$\theta$$ to improve the agent's behavior. The question is how to compute a gradient of expected return when experience is generated through interaction with the environment.

## Policy Gradient Theorem

### Objective and trajectory probability

Let $$\tau$$ denote a trajectory and $$R(\tau)$$ its total return. The objective is to maximize the expected return under the policy and the environment transition dynamics $$P$$:

$$
J(\pi_\theta)=\mathbb E_{\tau\sim\pi_\theta,P}[R(\tau)].
$$

Consider a finite-horizon trajectory with actions at times $$t=0,\ldots,T$$ and a final state $$s_{T+1}$$. For the following derivation, assume the initial-state distribution and environment dynamics do not depend on $$\theta$$. Also assume that the return is fixed once a trajectory (including any sampled rewards) is specified and that differentiation under the expectation is valid.

For simplicity, write the trajectory probability for deterministic rewards given a transition; with stochastic rewards, the corresponding joint transition-reward probabilities can be included in the environment factor. The probability (or density, for continuous variables) of a trajectory is

$$
\operatorname{Prob}_\theta(\tau)=\rho_0(s_0)\prod_{t=0}^{T}\left[\pi_\theta(a_t\mid s_t)P(s_{t+1}\mid s_t,a_t)\right],
$$

where $$\rho_0$$ is the initial-state distribution. This expression separates into an environment factor and a policy factor:

$$
\begin{aligned}
P(\tau)&=\rho_0(s_0)\prod_{t=0}^{T}P(s_{t+1}\mid s_t,a_t),\\
\pi_\theta(\tau)&=\prod_{t=0}^{T}\pi_\theta(a_t\mid s_t),\\
\operatorname{Prob}_\theta(\tau)&=P(\tau)\pi_\theta(\tau).
\end{aligned}
$$

Only the policy factor explicitly depends on the policy parameters. Here, $$P(\tau)$$ denotes the environment factor rather than the full trajectory probability.

### Derivation

**Step 1: Expand the expectation.** By definition of expectation, the objective can be written as an integral over possible trajectories (or a sum in the discrete case):

$$
J(\pi_\theta)=\int R(\tau)\operatorname{Prob}_\theta(\tau)\,d\tau.
$$

Taking the gradient with respect to the policy parameters yields

$$
\begin{aligned}
\nabla_\theta J(\pi_\theta)&=\nabla_\theta\int R(\tau)\operatorname{Prob}_\theta(\tau)\,d\tau\\
&=\int R(\tau)\nabla_\theta\operatorname{Prob}_\theta(\tau)\,d\tau.
\end{aligned}
$$

**Step 2: Separate the policy from the environment.** Substituting the factorization of the trajectory probability and using the fact that $$\nabla_\theta P(\tau)=0$$ gives

$$
\begin{aligned}
\nabla_\theta J(\pi_\theta)&=\int R(\tau)\nabla_\theta[P(\tau)\pi_\theta(\tau)]\,d\tau\\
&=\int R(\tau)P(\tau)\nabla_\theta\pi_\theta(\tau)\,d\tau.
\end{aligned}
$$

**Step 3: Apply the log-derivative trick.** For a positive differentiable function $$f(\theta)$$,

$$
\nabla_\theta\log f(\theta)=\frac{\nabla_\theta f(\theta)}{f(\theta)}.
$$

Rearranging gives the identity

$$
\nabla_\theta f(\theta)=f(\theta)\nabla_\theta\log f(\theta).
$$

Applying this identity to the policy factor (on the support of the policy),

$$
\nabla_\theta\pi_\theta(\tau)=\pi_\theta(\tau)\nabla_\theta\log\pi_\theta(\tau).
$$

The gradient becomes

$$
\nabla_\theta J(\pi_\theta)=\int R(\tau)P(\tau)\pi_\theta(\tau)\nabla_\theta\log\pi_\theta(\tau)\,d\tau.
$$

**Step 4: Recognize another expectation.** Since $$P(\tau)\pi_\theta(\tau)=\operatorname{Prob}_\theta(\tau)$$, the integral can be expressed as

$$
\nabla_\theta J(\pi_\theta)=\mathbb E_{\tau\sim\pi_\theta,P}\left[R(\tau)\nabla_\theta\log\pi_\theta(\tau)\right].
$$

The log-derivative identity is important because it restores the trajectory probability inside the integral, allowing the gradient to be written as an expectation that can be estimated from sampled trajectories.

**Step 5: Expand the log-probability of the policy.** Taking the logarithm of the product of action probabilities gives

$$
\begin{aligned}
\log\pi_\theta(\tau)&=\log\prod_{t=0}^{T}\pi_\theta(a_t\mid s_t)\\
&=\sum_{t=0}^{T}\log\pi_\theta(a_t\mid s_t).
\end{aligned}
$$

Substituting its gradient into the expectation, we obtain the trajectory-based policy gradient equation:

$$
\boxed{\nabla_\theta J(\pi_\theta)=\mathbb E_{\tau\sim\pi_\theta,P}\left[\sum_{t=0}^{T}R(\tau)\nabla_\theta\log\pi_\theta(a_t\mid s_t)\right].}
$$

The return weights the gradient of the log-probability of each action. The expression can be estimated by sampling trajectories from the current policy, observing their returns, and calculating the gradients of the policy's action log-probabilities. In particular, it does not require explicit knowledge or differentiation of the environment's transition probabilities.

## REINFORCE

The policy gradient theorem provides a way to optimize the policy by sampling experience. The gradient can be expressed in terms of state-action pairs:

$$
\nabla_\theta J(\pi_\theta)\propto\mathbb E_{s,a\sim\pi_\theta}\left[Q^{\pi_\theta}(s,a)\nabla_\theta\log\pi_\theta(a\mid s)\right].
$$

Here the expectation uses the appropriate state visitation distribution induced by the policy (discounted for a discounted objective). The proportionality accounts for the normalization of that distribution.

Intuitively, actions should be reinforced according to their expected future return, rather than according to rewards that occurred before those actions were taken. In standard Monte Carlo REINFORCE, the unknown action-value function can be estimated using the observed return from time $$t$$ onward,

$$
G_t=\sum_{k=t}^{T}\gamma^{k-t}R_k,
$$

where $$R_k$$ is the reward received after taking action at time $$k$$. Conditional on the state and action, this is a sample of the future return. For the undiscounted finite-horizon objective, $$\gamma=1$$ and a batch of $$N$$ sampled episodes gives the gradient estimate

$$
\widehat{\nabla_\theta J}=\frac{1}{N}\sum_{i=1}^{N}\sum_{t=0}^{T_i}G_t^{(i)}\nabla_\theta\log\pi_\theta(a_t^{(i)}\mid s_t^{(i)}).
$$

For the discounted start-state objective, each time-step term in this expression additionally carries a factor of $$\gamma^t$$. These are reward-to-go estimators; the full-trajectory return estimator is also valid for its corresponding objective.

Since the goal is to maximize expected return rather than minimize a prediction error, we perform **gradient ascent**:

$$
\boxed{\theta\leftarrow\theta+\alpha\widehat{\nabla_\theta J}.}
$$

The basic REINFORCE procedure is:

1. Initialize a differentiable stochastic policy $$\pi_\theta$$.
2. Sample trajectories by interacting with the environment using the current policy.
3. Compute the observed returns and estimate the policy gradient.
4. Update $$\theta$$ by gradient ascent and collect new trajectories using the updated policy.

**Illustrative example.** Consider a one-step problem with two actions, A and B, and let $$\pi_\theta(A\mid s)=\sigma(\theta)$$, where $$\sigma$$ is the sigmoid function. Its log-probability gradient is

$$
\frac{d}{d\theta}\log\pi_\theta(A\mid s)=1-\sigma(\theta).
$$

If action A is sampled and produces a positive return, the corresponding gradient ascent step increases $$\theta$$ and hence the probability of choosing A again. A negative return produces the opposite effect in this simple example. Over many samples, the policy is adjusted in the direction of increasing expected return.

Standard REINFORCE is an on-policy Monte Carlo method: it collects samples using the policy being optimized. Its estimates can have substantial variance because observed returns differ across trajectories. More advanced policy gradient methods may use a baseline or a learned value function to reduce this variance.

## Value-Based vs. Policy-Based Reinforcement Learning

The two approaches differ in what they learn and how they convert a state into an action.

A value-based method represents a scalar action value for every state-action pair:

$$
Q_w:\mathcal S\times\mathcal A\rightarrow\mathbb R.
$$

A greedy action can then be chosen as

$$
a^*=\arg\max_{a\in\mathcal A}Q_w(s,a).
$$

Exploration during training may be introduced through an $$\epsilon$$-greedy policy. In contrast, a stochastic policy-based method directly represents a distribution over actions and selects an action from it:

$$
a\sim\pi_\theta(\cdot\mid s).
$$

| Property | Value-based approach | Policy-based approach |
| --- | --- | --- |
| Learned representation | Action-value function | Parameterized policy |
| Action selection | Compare action values | Use the learned policy |
| Example | DQN | REINFORCE |
| Typical setting | Manageable discrete action spaces | Discrete or continuous action spaces |
| Advantage | Off-policy methods such as DQN can reuse past transitions | A policy can directly represent stochastic behavior or continuous controls |
| Limitation | Maximization over many or continuously many actions can be difficult | Standard on-policy methods require fresh experience and may have high-variance gradient estimates |

For example, if a robot must choose a joint angle from a continuous interval, directly maximizing a general Q-function over all possible angles may require a separate optimization problem. A parameterized policy can instead produce an angle or a distribution over angles without explicitly searching the action space at every step. This is one reason policy optimization is useful for continuous-control applications.

Neither approach is universally preferable. The appropriate choice depends on the action space, the cost of collecting experience, and whether it is easier to learn the behavior or the values that guide that behavior.

## Taxonomy of Reinforcement Learning Algorithms

Reinforcement learning algorithms can be broadly categorized into model-free and model-based approaches, depending on whether they use an explicit model of the environment to make predictions or plan actions.

- **Model-free RL:** learns from interaction without requiring an explicit transition and reward model. DQN belongs to the Q-learning family, while REINFORCE belongs to the policy optimization family. Other examples include PPO and TRPO for policy optimization, and C51 and QR-DQN for value-based learning.
- **Model-based RL:** uses a known or learned model of the environment to predict outcomes and support decision-making. Approaches can be distinguished based on those that learn the model (e.g., World Models) from those that are given a model (e.g., AlphaZero, which uses known game rules).
- **Methods that combine policy and value learning:** the distinction between Q-learning and policy optimization is not absolute. Actor-critic methods maintain a policy (the actor) and a value estimate (the critic) that helps guide its update. Examples connecting these ideas in the taxonomy include DDPG, TD3, and SAC.

The taxonomy is not exhaustive; modern algorithms often combine multiple ideas. Within model-free reinforcement learning, a central distinction is between learning action values from which a policy is derived and directly optimizing a parameterized policy using gradients of expected return.

## References and additional resources

- Kai Wang, [Lecture 24 — Deep Reinforcement Learning](https://github.com/GT-KOALA/Gatech-CSE6740/blob/main/assets/semesters/fall-2026/lectures/24/lecture-24.pdf), CSE/ISyE 6740, Georgia Tech, November 30, 2026, slides 14–25 (primary source for these notes).
- [ConvNetJS Deep Q-Learning demo](https://cs.stanford.edu/people/karpathy/convnetjs/demo/rldemo.html).
- [PyTorch: Reinforcement Learning (DQN) Tutorial](https://pytorch.org/tutorials/intermediate/reinforcement_q_learning.html) (implementation details).
- Lilian Weng, [Policy Gradient Algorithms](https://lilianweng.github.io/posts/2018-04-08-policy-gradient/), 2018 (policy gradients, REINFORCE, and actor-critic methods).
- OpenAI Spinning Up, [Part 3: Intro to Policy Optimization](https://spinningup.openai.com/en/latest/spinningup/rl_intro3.html) (trajectory probability, log-derivative identity, and reward-to-go estimators).
- OpenAI Spinning Up, [Part 2: Kinds of RL Algorithms](https://spinningup.openai.com/en/latest/spinningup/rl_intro2.html) (reinforcement learning taxonomy).

## AI Assistance Disclosure

ChatGPT was used to assist with understanding lecture contents and helping with notes flow organization and writing style refinement. 
