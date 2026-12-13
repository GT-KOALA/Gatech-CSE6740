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
SFT is the process of introducing additional training to a model to hone its behavior in on a specific desired behavior. This involves introducing additional training data and a corresponding loss function. In lecture, we looked at data that consisted of question and answer pairs ($\mathcal{D} = \lbrace(x_i, y_i)\rbrace_{i=1}^N$), and the loss function was the cross entropy of the desired answer to a question and the model-predicted answer (cross_entropy(pred_logits, targets)). 

## SFT without accurate answers:
If the training data does not contain accurate answers, an alternative approach is to use live human feedback to train the model, with a user giving feedback on good vs bad responses. The data is now: $\mathcal{D}\_{pref} = \lbrace(x\_i, y\_i^+, y\_i^-)\rbrace\_{i=1}^N$ This becomes a reinforcement learning problem: The state is the question posed to the model, the action is the model response, and the reward is the human feedback (good vs bad).


## Bradley-Terry Preference Model
Clearly the reward function is not known before an action is taken (it depends what the human thinks in the moment), so the reward function must be learned from the dataset. For this, the Bradley-Terry Preference Model is used:

$$
P\_\phi(y^+ \succ y^- | x) = \frac{\exp\left(R\_\phi(x, y^+)\right)}{\exp\left(R\_\phi(x, y^+)\right) + \exp\left(R\_\phi(x, y^-)\right)} = \sigma\left(R\_\phi(x, y^+) - R\_\phi(x, y^-)\right)
$$

 $y^+$ represents the best possible answer, while $y^-$ represents the worst one. So $$P\_\phi(y^+ \succ y^- | x)$$ denotes the probability that the feedback given to the model is positive rather than negative. $R\_\phi(x, y^+)$ is the reward for a positive response, $R\_\phi(x, y^-)$ for a negative response. 

The loss function is then as follows:

$$
\mathcal{L}\_{\text{RM}}(\phi) = -\mathbb{E}\_{(x, y^+, y^-) \sim \mathcal{D}\_{\text{pref}}} \left[ \log \sigma \left( R\_\phi(x, y^+) - R\_\phi(x, y^-) \right) \right].
$$

This is merely the expectation (over all data points) of the difference between the positive and negative reward; minimizing this loss function corresponds to maximizing the difference between the reward for positive vs negative reward. Put even more simply, this maximizes the positive reward across the dataset. 

## RL Finetuning Phase—Goal
In this stage, the model is adjusted to maximize the reward. The maximization must consider all data points and all possible responses from the model. With $R\_\phi(x, y)$ denoting the reward for a given prompt (x) and response (y)—or in RL terms, the state x and action y—and $\pi\_\theta(y|x)$ denoting the model response for parameters $\theta$, our goal is then to maximize the following expectation: 

$$
\mathbb{E}\_{x \sim \mathcal{D}, y \sim \pi\_\theta(y|x)} \left[ R\_\phi(x, y) \right]
$$

Optionally, we can add in an additional term $\mathbb{D}\_{\text{KL}} \left[ \pi\_\theta(y|x) \parallel \pi\_{\text{ref}}(y|x) \right]$ as a measurement of how close the adjusted is to the original $\pi\_{ref}(y|x)$. This is subtracted, as it is disadvantageous for the model to deviate too far from the original (therefore we want to *minimize* this term), and multiplied by some $\beta$ which allows the extent to which this term matters to be controlled. The final goal is therefore the following expression: 

$$
\max\_{\pi\_\theta} \mathbb{E}\_{x \sim \mathcal{D}, \, y \sim \pi\_\theta(y|x)} \left[ R\_\phi(x, y) \right] - \beta \mathbb{D}\_{\text{KL}} \left[ \pi\_\theta(y|x) \parallel \pi\_{\text{ref}}(y|x) \right]
$$

## RL Finetuning as Tokens:

In practice, this looks as follows: 

**Context / state**  
$x$: What is 2 + 2?

| Step | Action $a\_1$ | Action $a\_2$ | Action $a\_3$ | Action $a\_4$ | Action $a\_5$ |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **Token** | **The** | **answer** | **is** | **4** | **EOS** |
| **Reward model** | $0$ | $0$ | $0$ | $0$ | $R(x, y)$ |
| **State transition**<br>*(Append the sampled token)* | $x\_1 = \text{concat}(x, a\_1)$ | $x\_2 = \text{concat}(x\_1, a\_2)$ | $x\_3 = \text{concat}(x\_2, a\_3)$ | $x\_4 = \text{concat}(x\_3, a\_4)$ | $x\_5 = \text{concat}(x\_4, a\_5)$ |

The state transition occurs with this pattern since LLMs are designed to produce one token at a time. The context therefore needs to include the beginning of the answer in order to get the next word of the answer. The reward comes at the end since the user will only give feedback once per entire answer. 

## RL Finetuning Algorithms:

To actual implement the fine-tuning stage, two options are presented for the method of finding the gradient on which to perform gradient descent: 

### PPO:
$$
J(\pi\_\theta) \approx \mathbb{E}\_{(s, a) \sim \beta} \left[ \hat{A}^{PPO}(s, a) \frac{\pi\_\theta(a|s)}{\beta(a|s)} \right]
$$

Where $\hat{A}^{PPO}(s, a) := R(s, a) + \gamma V(s') - V(s)$

This is equivalent to PPO as presented earlier in the lecture, only Q(s,a) is replaced with $\hat{A}^{PPO}(s, a)$. 

### GRPO:
$$
J(\pi\_\theta) \approx \mathbb{E}\_{(s, a) \sim \beta} \left[ \hat{A}^{GRPO}(s, a) \frac{\pi\_\theta(a|s)}{\beta(a|s)} \right]
$$

Where $\hat{A}^{GRPO}(s, a) := \frac{r\_i - \text{mean}(\mathbf{r})}{\text{std}(\mathbf{r})}$




## References
- K. Wang, *RL Finetuning*, CSE 6740 Lecture 25 slides, Georgia Tech, 12/2/2026
  
*I used the google search AI tool to do MathJax-supported LaTeX formatting.*




