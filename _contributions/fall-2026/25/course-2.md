---
semester: fall-2026
lecture_number: "25"
slot: course-2
slot_order: 2
role: course_material
role_label: Course materials
tab_title: Core explanation II
assignee: sethheyesmith-cloud
issue: 94
---
# Lecture 25, Part II: RL with Human Feedback

## Supervised Fine-Tuning (SFT):
SFT is the process of introducing additional training to a model to hone in on a specific desired behavior. This involves introducing additional training data (tailored to the desired behavior) and a corresponding loss function. In lecture, we looked at data that consisted of question and answer pairs ($$\mathcal{D} = \lbrace(x_i, y_i)\rbrace_{i=1}^N$$), and a loss function that is the cross entropy of the desired answer to a question and the model-predicted answer (cross_entropy(pred_logits, targets)).

## Finetuning as a Reinforcement Learning Problem with Human Feedback
One form this training can take is using human feedback to assess and train a model. This is useful when certain behavior may not be objectively right or wrong, but can still be assessed based on some desired result (such as, is this information useful?). Tangibly, this involves a user interacting with a model, and giving feedback on good vs bad responses. The data is now: $$\mathcal{D}_{pref} = \lbrace(x_i, y_i^+, y_i^-)\rbrace_{i=1}^N$$, where $$y_i^+$$ is the answer the human prefers, and $$y_i^-$$ the one the user dislikes. This is now a reinforcement learning problem: The state is the question posed to the model, the action is the model response, and the reward is learned through this human feedback.

## Bradley-Terry Preference Model
Clearly the reward function is not known before an action is taken (it depends on more a more subjective human opinion provided for each response in the moment), so the reward function must be learned from the dataset. For this, the Bradley-Terry Preference Model is used:

$$
P_\phi(y^+ \succ y^- \mid  x) = \frac{\exp\left(R_\phi(x, y^+)\right)}{\exp\left(R_\phi(x, y^+)\right) + \exp\left(R_\phi(x, y^-)\right)} = \sigma\left(R_\phi(x, y^+) - R_\phi(x, y^-)\right)
$$

 $$P_\phi(y^+ \succ y^- \mid  x)$$ denotes the probability that the user prefers $$y^+$$ over $$y^-$$. $$R_\phi(x, y^+)$$ is the reward for a positive response, $$R_\phi(x, y^-)$$ for a negative response.

The loss function is then as follows:

$$
\mathcal{L}_{\text{RM}}(\phi) = -\mathbb{E}_{(x, y^+, y^-) \sim \mathcal{D}_{\text{pref}}} \left[ \log \sigma \left( R_\phi(x, y^+) - R_\phi(x, y^-) \right) \right].
$$

This is merely the expectation (over all data points) of the negative log likelihood of the Bradley-Terry Preference Model; minimizing this loss function corresponds to maximizing the difference between the reward for better vs worse response, pushing the model towards choosing the responses humans rate as preferable.

The result of this step is a trained function $$R_\phi(x,y)$$, the function that assigns a reward based on the prompt (x) and response (y). This reward function will then be used in the following steps to improve the model.

## RL Finetuning Phase—Goal
The model needs to be actually adjusted to maximize the reward. The maximization must consider all data points and all possible responses from the model. With $$R_\phi(x, y)$$ denoting the reward for a given prompt (x) and response (y)—or in RL terms, the state x and action y—and $$\pi_\theta(y\mid x)$$ denoting the model response for parameters $$\theta$$, our goal is then to maximize the following expectation:

$$
\mathbb{E}_{x \sim \mathcal{D}, y \sim \pi_\theta(y\mid x)} \left[ R_\phi(x, y) \right]
$$

Optionally, we can add in an additional term $$\mathbb{D}_{\text{KL}} \left[ \pi_\theta(y\mid x) \parallel \pi_{\text{ref}}(y\mid x) \right]$$ as a measurement of how close the adjusted model is to the original $$\pi_{ref}(y\mid x)$$. This is subtracted since it's disadvantageous for the model to deviate too far from the original (therefore we want to *minimize* this term), then multiplied by some $$\beta$$ which allows the extent to which this term matters to be controlled. The final goal is therefore the following expression:

$$
\max_{\pi_\theta} \mathbb{E}_{x \sim \mathcal{D}, \, y \sim \pi_\theta(y\mid x)} \left[ R_\phi(x, y) \right] - \beta \mathbb{D}_{\text{KL}} \left[ \pi_\theta(y\mid x) \parallel \pi_{\text{ref}}(y\mid x) \right]
$$

## RL Finetuning as Tokens:

In practice, this looks as follows:

**Context / state**
$$x$$: What is 2 + 2?

| Step | Action $$a_1$$ | Action $$a_2$$ | Action $$a_3$$ | Action $$a_4$$ | Action $$a_5$$ |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **Token** | **The** | **answer** | **is** | **4** | **EOS** |
| **Reward model** | $$0$$ | $$0$$ | $$0$$ | $$0$$ | $$R(x, y)$$ |
| **State transition**<br>*(Append the sampled token)* | $$x_1 = \text{concat}(x, a_1)$$ | $$x_2 = \text{concat}(x_1, a_2)$$ | $$x_3 = \text{concat}(x_2, a_3)$$ | $$x_4 = \text{concat}(x_3, a_4)$$ | $$x_5 = \text{concat}(x_4, a_5)$$ |

The state transition occurs with this pattern since LLMs are designed to produce one token at a time. The context therefore needs to include the beginning of the answer in order to get the next word of the answer. The reward comes at the end since the user will only give feedback once the entire answer has been given by the model, rather than giving feedback on each token.

## RL Finetuning Algorithms:

To actual implement the fine-tuning stage, two options are presented for the method of finding the gradient on which to perform gradient ascent (ascent since the goal is to maximize J):

### PPO:
$$
J(\pi_\theta) \approx \mathbb{E}_{(s, a) \sim \beta} \left[ \hat{A}^{PPO}(s, a) \frac{\pi_\theta(a\mid s)}{\beta(a\mid s)} \right]
$$

Where $$\hat{A}^{PPO}(s, a) := R(s, a) + \gamma V(s') - V(s)$$

This is equivalent to PPO as presented earlier in the lecture, only Q(s,a) is replaced with $$\hat{A}^{PPO}(s, a)$$. As with normal PPO, $$\beta(a\mid s)$$ is the policy generating data points (which is to say, the one being fed into the reward function) while $$\pi_\theta(a\mid s)$$ is the model being trained to result in a better policy. The expectation is taken over some state-actions pairs from the model $$\beta$$.

In the equation for $$\hat{A}^{PPO}(s, a)$$, s is the current state, a is a given action, and s' is the state that that action a would lead to. $$\hat{A}^{PPO}(s, a)$$ is therefore a measure of how a certain action performs are compared to average: $$R(s, a) + \gamma V(s')$$ is the return given a specific action a, while V(s) is the expected return of that state given the policy as a whole. Maximizing $$\hat{A}^{PPO}(s, a)$$ pushes the policy to favor the actions that are an improvement over the value function with the current policy.

### GRPO:
$$
J(\pi_\theta) \approx \mathbb{E}_{(s, a) \sim \beta} \left[ \hat{A}^{GRPO}(s, a) \frac{\pi_\theta(a\mid s)}{\beta(a\mid s)} \right]
$$

Where $$\hat{A}^{GRPO}(s, a) := \frac{r_i - \text{mean}(\mathbf{r})}{\text{std}(\mathbf{r})}$$

This process is fundamentally the same as PPO, only multiple data points are collected in parallel, each one starting from the same initial state (prompt). Then, rather than comparing with a learned value function (as PPO does), GRPO collects the average and standard deviation from these runs. Each $$i$$ in $$r_i$$ denotes a different run, and will have a different action (or a different set of actions), therefore a different reward. The overall results, as with PPO, is that maximizing $$\hat{A}^{GRPO}(s, a)$$ corresponds to finding the best policy that outperforms the average of all others.


## RL with Verifiable Feedback (RLVF):
While human feedback is needed when there may exist no "correct" answer to a prompt, a human-less RLVF algorithm can be used when answers can easily be labeled right or wrong. In this algorithm, some verifier is introduced that merely checks if the answer is right or wrong (according to whatever criteria are appropriate), and gives a reward score of 1 (a pass) or 0 (a fail). This verifier replaces the human feedback step in the algorithms discussed above, but the rest of the algorithm will remain the same, with PPO or GRPO updating the model based on this feedback.


## References
- K. Wang, *RL Finetuning*, CSE 6740 Lecture 25 slides, Georgia Tech, 12/2/2026

*I used the google search AI tool to do MathJax-supported LaTeX formatting.*
