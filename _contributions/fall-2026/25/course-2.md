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

## RL Finetuning Phase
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

## References
- K. Wang, *RL Finetuning*, CSE 6740 Lecture 25 slides, Georgia Tech, 12/2/2026
  
*I used the google search AI tool to do MathJax-supported LaTeX formatting.*




