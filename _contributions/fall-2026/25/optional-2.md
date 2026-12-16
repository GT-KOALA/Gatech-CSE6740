---
semester: fall-2026
lecture_number: "25"
slot: optional-2
slot_order: 4
role: optional_topic
role_label: Optional topic
tab_title: Extension II
assignee: quant-queen
issue: 96
---
# Learning from Human Preferences without a Reward Model: ΨPO and IPO

Lecture 25 [1] trains a reward model $$R_\phi$$ on preference pairs with the Bradley–Terry model, then finetunes the LLM $$\pi_\theta$$ to maximize that reward with a KL penalty toward $$\pi_{\text{ref}}$$. Azar et al. [2] ask what this pipeline quietly assumes and whether we can learn from preferences more directly. They answer with a family of objectives called ΨPO. RLHF and DPO are both special cases of it, and they propose a new family member called IPO (Identity Preference Optimization) which fixes a problem they find in DPO.

## 0. Notation

| Symbol | Meaning |
|---|---|
| $$x \sim \rho$$ | context (prompt) and its distribution |
| $$y, y'$$ | responses (the paper calls them actions or generations) |
| $$\mu(\cdot\mid x)$$ | behaviour policy that generated the responses in the dataset |
| $$\pi_\theta$$, or just $$\pi$$ | policy being trained |
| $$\pi_{\text{ref}}$$ | reference policy (in Lecture 25, the SFT model) |
| $$p^\ast(y\succ y'\mid x)$$ | true probability that a human prefers $$y$$ to $$y'$$ |
| $$p^\ast(y\succ\mu\mid x)$$ | probability that $$y$$ beats a response drawn from $$\mu$$ |
| $$p^\ast_\rho(\pi\succ\mu)$$ | probability that a response from $$\pi$$ beats one from $$\mu$$, averaged over $$x\sim\rho$$ |
| $$I(y,y')$$ | observed 0/1 preference label, Bernoulli with mean $$p^\ast(y\succ y')$$ |
| $$\mathcal{D}_{\text{pref}}=\{(x_i,y_i^+,y_i^-)\}_{i=1}^N$$ | preference data, preferred response first (the paper writes $$y_w, y_l$$) |
| $$R_\phi(x,y)$$ | learned reward model (the paper writes $$r$$) |
| $$\sigma$$ | logistic sigmoid, $$\sigma(z)=1/(1+e^{-z})$$ |
| $$\beta$$ | KL regularization strength (the paper writes $$\tau$$) |
| $$\Psi$$ | a non-decreasing function $$[0,1]\to\mathbb{R}$$ |
| $$h_\pi(y,y')$$ | log-likelihood-ratio gap relative to $$\pi_{\text{ref}}$$ (Section 4) |

After the ΨPO objective, I remove $$x$$ from the notation like the paper does, so $$\pi(y)$$ is actually $$\pi(y\mid x)$$. The math works the same for each prompt.

## 1. The Problem and the Two Approximations

The paper treats preference learning like an offline contextual bandit. A context $$x$$ is drawn from $$\rho$$. Two responses $$y, y'$$ are sampled independently from a behaviour policy $$\mu(\cdot\mid x)$$, and a human labels which one they prefer. The paper assumes finite context and response sets. This makes the math easier, but is not realistic for actual LLMs.

The key quantity is the true preference probability:

$$p^\ast(y \succ y' \mid x) = \mathbb{E}_h\big[\mathbb{1}\{h \text{ prefers } y \text{ to } y' \text{ given } x\}\big],$$

where the expectation is over human raters. It is also useful to compare one response against a whole distribution:

$$p^\ast(y \succ \mu \mid x) = \mathbb{E}_{y'\sim\mu}\big[p^\ast(y \succ y' \mid x)\big].$$

Using Lecture 25 notation, RLHF [4] solves

$$\max_{\pi_\theta}\ \mathbb{E}_{x\sim\rho,\ y\sim\pi_\theta(\cdot\mid x)}\big[R_\phi(x,y)\big] - \beta\, \mathbb{D}_{\text{KL}}\big(\pi_\theta \,\|\, \pi_{\text{ref}}\big),$$

with $$\mathbb{D}_{\text{KL}}(\pi\,\|\,\pi_{\text{ref}}) = \mathbb{E}_{x\sim\rho}\big[\mathrm{KL}(\pi(\cdot\mid x)\,\|\,\pi_{\text{ref}}(\cdot\mid x))\big]$$. The authors say this pipeline relies on two approximations [2, Section 1]:

1. **Pairwise → pointwise.** Preferences between pairs are assumed to come from a single score per response, through Bradley–Terry: $$p^\ast(y\succ y') = \sigma\big(R(y) - R(y')\big)$$.
2. **Reward model generalization.** The reward model, trained only on responses in the dataset, is assumed to score correctly the new responses the policy generates during finetuning.

DPO [3] removes approximation 2 by skipping the reward model and optimizing the policy directly from preference pairs. It still uses approximation 1, because the DPO loss is derived from Bradley–Terry.

## 2. The General Framework: ΨPO

For any non-decreasing $$\Psi:[0,1]\to\mathbb{R}$$, the paper defines the ΨPO objective [2, Eq. 6]:

$$\max_{\pi}\ \mathbb{E}_{x\sim\rho,\ y\sim\pi(\cdot\mid x),\ y'\sim\mu(\cdot\mid x)}\Big[\Psi\big(p^\ast(y\succ y'\mid x)\big)\Big] - \beta\, \mathbb{D}_{\text{KL}}\big(\pi \,\|\, \pi_{\text{ref}}\big).$$

The policy generates $$y$$, we compare it with a baseline response $$y'$$ from $$\mu$$, and the policy gets rewarded based on its transformed win probability. The objective is written directly in terms of pairwise preferences, so it needs neither a pointwise reward nor a reward model. $$\Psi$$ controls how much a given win probability is worth.

The maximizer has the same softmax form as KL-regularized RL [2, Eq. 7]:

$$\pi^\ast(y) \propto \pi_{\text{ref}}(y)\, \exp\!\Big(\beta^{-1}\, \mathbb{E}_{y'\sim\mu}\big[\Psi(p^\ast(y\succ y'))\big]\Big).$$

**RLHF and DPO as special cases.** Take the log-odds function $$\Psi(q) = \log\frac{q}{1-q}$$. If Bradley–Terry holds, then $$\Psi(p^\ast(y\succ y')) = R(y) - R(y')$$. The $$R(y')$$ term does not depend on $$\pi$$, so the ΨPO objective becomes the lecture's RLHF objective up to a constant. Proposition 1 of the paper states that, under Bradley–Terry, the ΨPO objective with this $$\Psi$$, the RLHF objective and the DPO objective all have the same optimal policy [2, Section 4.1].

## 3. Why this matters: DPO can ignore the KL term

The log-odds function blows up to $$+\infty$$ as $$q\to 1$$, and that is the source of the problem.

Suppose $$y$$ is always preferred to $$y'$$, so $$p^\ast(y\succ y')=1$$. Under Bradley–Terry this requires $$R(y)-R(y')\to\infty$$. Plugging this into the softmax solution gives $$\pi^\ast(y')=0$$ for every $$\beta$$. The KL penalty is supposed to keep the policy near $$\pi_{\text{ref}}$$, but here it has no effect [2, Section 4.2].

This is not only an issue when humans are perfectly consistent. With finite data, an empirical win rate can easily be exactly 1. If the true $$p^\ast(y\succ y')$$ is 0.8 but $$y$$ happened to win in the few comparisons collected, the empirical problem behaves as if $$p^\ast=1$$, and the optimal policy again puts zero probability on $$y'$$. In other words, DPO overfits the dataset instead of staying close to the reference.

The log-odds transform also has an odd incentive even when nothing is infinite. It is so steep near 1 that raising a win probability from 0.98 to 0.99 adds about as much log-odds (≈0.70) as raising it from 0.50 to 0.67.

The authors argue that standard RLHF is somewhat protected in practice. A reward model trained on 0/1 labels is usually underfit or regularized and does not output infinite reward gaps. DPO doesn't have a reward model step, so nothing in the objective stops this.

## 4. The Algorithm: IPO

The fix is to choose a bounded $$\Psi$$. The simplest choice is the identity, $$\Psi(q)=q$$, which gives IPO [2, Eq. 8]:

$$\max_\pi\ p^\ast_\rho(\pi\succ\mu) - \beta\, \mathbb{D}_{\text{KL}}\big(\pi\,\|\,\pi_{\text{ref}}\big).$$

Win probabilities are always between 0 and 1, so the reward never explodes and the KL term always matters. This objective could be optimized with RLHF using the reward $$p^\ast(y\succ\mu)$$, but then we'd need a reward model and RL again. The paper instead derives an offline loss, similar to DPO.

**From objective to regression.** For a pair of responses, define the log-likelihood-ratio gap relative to the reference:

$$h_\pi(y,y') = \log\frac{\pi(y)\,\pi_{\text{ref}}(y')}{\pi(y')\,\pi_{\text{ref}}(y)}.$$

Taking the ratio of the softmax solution at $$y$$ and $$y'$$, the paper shows that the optimal policy satisfies

$$h_{\pi^\ast}(y,y') = \beta^{-1}\big(p^\ast(y\succ\mu) - p^\ast(y'\succ\mu)\big)$$

for every pair. IPO turns this system of equations into one least-squares loss [2, Eq. 13]:

$$L(\pi) = \mathbb{E}_{y,y'\sim\mu}\Big[\Big(h_\pi(y,y') - \frac{p^\ast(y\succ\mu)-p^\ast(y'\succ\mu)}{\beta}\Big)^2\Big].$$

We do not actually know $$p^\ast$$, but the paper shows that replacing the target with the observed label, $$\beta^{-1} I(y,y')$$, only changes the loss by a constant that does not depend on $$\pi$$ [2, Proposition 3]. Using each observed pair in both orders, with labels 1 and 0, we get the practical sampled IPO loss [2, Eq. 17 and Algorithm 1]:

$$\mathcal{L}_{\text{IPO}}(\pi) = \mathbb{E}_{(x,y^+,y^-)\sim\mathcal{D}_{\text{pref}}}\Big[\Big(h_\pi(y^+,y^-) - \frac{1}{2\beta}\Big)^2\Big].$$

The $$\frac{1}{2\beta}$$ comes from the two orders. For one pair, $$(h-\beta^{-1})^2 + (-h-0)^2 = 2\big(h - \tfrac{1}{2\beta}\big)^2 + \text{const}$$. The algorithm starts from $$\pi=\pi_{\text{ref}}$$ and minimizes this loss with a gradient method.

## 5. Relationship to RLHF and DPO

Compare the IPO loss with the DPO loss in the same notation:

$$\mathcal{L}_{\text{DPO}}(\pi) = -\mathbb{E}_{(x,y^+,y^-)\sim\mathcal{D}_{\text{pref}}}\Big[\log\sigma\big(\beta\, h_\pi(y^+,y^-)\big)\Big].$$

Both losses depend on the policy only through $$h_\pi(y^+,y^-)$$, and neither trains a reward model. The difference is what they do with that quantity:

| | RLHF | DPO | IPO |
|---|---|---|---|
| Reward model? | Yes, $$R_\phi$$ | No | No |
| Uses Bradley–Terry? | Yes | Yes | No |
| $$\Psi$$ in ΨPO | log-odds | log-odds | identity |
| Loss on $$h_\pi$$ | (RL on $$R_\phi$$) | $$-\log\sigma(\beta h)$$ | $$(h - \frac{1}{2\beta})^2$$ |
| If $$y^+$$ always wins | Bounded only if $$R_\phi$$ is regularized | $$h\to\infty$$, KL ignored | $$h\to\frac{1}{2\beta}$$, stays near $$\pi_{\text{ref}}$$ |

The DPO loss keeps decreasing as $$h$$ grows, so when one response always wins there is no finite minimizer. The IPO loss is a regression toward a fixed target. A larger $$\beta$$ gives a smaller target gap, so the policy stays closer to the reference.

## 6. Theoretical Claims and their Assumptions

- **Equivalence (Proposition 1).** RLHF, DPO and ΨPO with the log-odds $$\Psi$$ have the same optimal policy. This assumes Bradley–Terry holds for $$p^\ast$$. Proposition 4 in Appendix B extends the RLHF–DPO equivalence beyond Bradley–Terry whenever a minimizer of the Bradley–Terry loss exists. That condition rules out exactly the infinite-reward cases from Section 3.
- **Weak regularization (Section 4.2).** If preferences are deterministic (or look deterministic in the data), the DPO/RLHF optimum puts zero probability on losing responses for every $$\beta$$. This argument is about the ideal optimum. It does not model an imperfect reward model or early stopping, which the authors acknowledge can act as regularizers in practice.
- **Uniqueness for IPO (Theorem 2).** If $$\mu$$ and $$\pi_{\text{ref}}$$ have the same support, then over policies with that support, the IPO loss $$L$$ has a unique local and global minimum, and it is the IPO-optimal policy. In logit space, the loss is a convex quadratic. It is strictly convex except along the all-ones direction, and moving in that direction doesn't change the policy anyway. That is why there are no bad local minima. The support assumption matters: Appendix A.2 gives an example with infinitely many minimizers when the policy can put mass outside the support of $$\mu$$.
- **Sampled loss (Proposition 3).** The loss using observed 0/1 labels equals the loss using $$p^\ast$$ up to a constant. The proof uses that $$y$$ and $$y'$$ are drawn independently from $$\mu$$, and that $$h_\pi$$ splits into a term in $$y$$ minus a term in $$y'$$.

## 7. What the Illustrative Results Do and Don't Show

**Two-action example [2, Section 5.3.1].** Assume $$y_1$$ always beat $$y_2$$, with uniform $$\pi_{\text{ref}}$$ and $$\mu$$. Counting a response against itself as a coin flip,

$$p^\ast(y_1\succ\mu)=\tfrac12\cdot\tfrac12+\tfrac12\cdot 1=\tfrac34, \qquad p^\ast(y_2\succ\mu)=\tfrac14.$$

The IPO optimum is $$\pi^\ast(y_1)=\sigma(0.5/\beta)$$, while DPO converges to $$\pi(y_1)=1$$ for every $$\beta$$. The values below are computed from that formula:

| $$\beta$$ | 0.1 | 0.25 | 0.5 | 1 | 2 |
|---|---|---|---|---|---|
| IPO $$\pi^\ast(y_1)$$ | 0.993 | 0.881 | 0.731 | 0.622 | 0.562 |
| DPO limit | 1 | 1 | 1 | 1 | 1 |

I checked this by running gradient descent on the sampled losses for a single pair (two logits, uniform reference). IPO converged to $$h=\frac{1}{2\beta}$$ and matched the table. DPO's $$h$$ kept growing the whole time I ran it (code in Appendix A).

**Three-action experiments [2, Sections 5.3–5.4].** The paper uses actions $$\{y_a,y_b,y_c\}$$ with a softmax policy trained by Adam, averaged over 10 seeds.

- With a total ordering, $$\mathcal{D}_1=\{y_a\succ y_b,\ y_b\succ y_c,\ y_a\succ y_c\}$$, DPO becomes deterministic for every $$\beta$$, while IPO stays close to $$\pi_{\text{ref}}$$ when $$\beta$$ is large.
- The second experiment (Section 5.3, Figure 2) is about an action that never wins in the data. DPO pushes its probability to zero regardless of $$\beta$$, while IPO lowers it gradually, depending on $$\beta$$. One thing I noticed is that the dataset printed for this case, $$\mathcal{D}_3=\{(y_a,y_b),(y_b,y_a)\}$$, never includes $$y_c$$ at all. With softmax logits, $$h_\pi(y_a,y_b)$$ depends only on $$s_a-s_b$$, so as printed, neither loss gives $$y_c$$'s logit any gradient. Its probability can still change through the softmax normalization if minibatch noise pushes $$s_a$$ and $$s_b$$ apart, but that would also make $$y_a$$ and $$y_b$$ unequal, while the plots show both near 0.5. When I simulated the printed setup (softmax, Adam with learning rate 0.01, minibatches of 9, 10 seeds), $$\pi(y_c)$$ stayed near 1/3 for both methods (code in Appendix B). The paper's description of this experiment seems incomplete, so I would rely on the general claim rather than this exact setup.

**What they don't show.** These are tiny tabular bandits with no prompts, no neural networks and no real human data. They show that IPO's regularization works as the theory predicts. They do not show that IPO produces better language models than DPO or RLHF, and the only empirical baseline is DPO. The authors say these experiments are sufficient to show that IPO is better suited to sampled preferences. I see them more as a check of the theory. The authors include scaling to LLM training on human preference data as future work [2, Section 6].

## 8. Takeaways for Lecture 25

- The lecture's pipeline (Bradley–Terry reward model, then KL-regularized RL) is one instance of a larger family of preference objectives, specifically where $$\Psi$$ is log-odds.
- The choice of $$\Psi$$ decides whether the KL term survives near-deterministic preferences. An unbounded $$\Psi$$ (log-odds, as in RLHF and DPO) can override it. A bounded one (identity, as in IPO) cannot.
- In the RLHF pipeline from the lecture, the reward model's imperfection is actually helpful: underfitting keeps reward gaps finite, so the KL term keeps the policy near the reference. The paper's analysis doesn't model this directly.
- IPO keeps DPO's practical advantage of no reward model and no sampling during training. It changes only the loss on $$h_\pi$$, from logistic to squared error.

## Appendix: Simulation Code

### A. Two-action example (Section 7)

```python
import numpy as np

BETAS = [0.1, 0.25, 0.5, 1.0, 2.0]
LR = 0.05
STEPS = 20_000
GRAD_TOL = 1e-10
THEORY_TOL = 1e-4


def sigmoid(z):
    return 1 / (1 + np.exp(-z))


def softmax(x):
    e = np.exp(x - x.max())
    return e / e.sum()


def grad_wrt_h(h, beta, method):
    """Derivative of the loss with respect to the margin h."""
    if method == "IPO":
        return 2 * (h - 1 / (2 * beta))
    if method == "DPO":
        return -beta * (1 - sigmoid(beta * h))
    raise ValueError(method)


def train(beta, method, lr, steps):
    theta = np.zeros(2)
    for step in range(steps):
        h = theta[0] - theta[1]
        g = grad_wrt_h(h, beta, method)
        if abs(g) < GRAD_TOL:
            return theta, step, True
        # dh/dtheta = [1, -1], so chain rule gives [g, -g]
        theta -= lr * np.array([g, -g])
    return theta, step, False

def ipo_theory(beta):
    return sigmoid(1 / (2 * beta))

def run_checks(beta, lr, steps):
    """Sanity checks: IPO matches theory, DPO keeps growing with more steps."""
    theta, _, _ = train(beta, "IPO", lr, steps)
    p = softmax(theta)[0]
    assert abs(p - ipo_theory(beta)) < THEORY_TOL, (
        f"IPO off theory at beta={beta}: got {p:.6f}, expected {ipo_theory(beta):.6f}"
    )

    theta_short, _, _ = train(beta, "DPO", lr, steps)
    theta_long, _, _ = train(beta, "DPO", lr, 2 * steps)
    h_short = theta_short[0] - theta_short[1]
    h_long = theta_long[0] - theta_long[1]
    assert h_long > h_short, f"DPO margin should keep growing at beta={beta}"


def main():
    results = []
    for beta in BETAS:
        for method in ["IPO", "DPO"]:
            theta, steps_taken, converged = train(beta, method, LR, STEPS)
            p = softmax(theta)
            h = theta[0] - theta[1]
            results.append((beta, method, p, h, steps_taken, converged))
            theory = f"  theory={ipo_theory(beta):.4f}" if method == "IPO" else ""
            print(f"beta={beta:<5} {method}: pi(y1)={p[0]:.4f}  h={h:7.3f}  \n steps={steps_taken:<6} converged={converged}{theory}")

        run_checks(beta, LR, STEPS)
    return results


if __name__ == "__main__":
    main()

```

### B. $$\mathcal{D}_3$$ with minibatches (Section 7)

```python
import numpy as np

def sigmoid(z):
    return 1 / (1 + np.exp(-z))

def softmax(x):
    e = np.exp(x - x.max())
    return e / e.sum()

# D3 = {(a, b), (b, a)}
pairs = np.array([[0, 1],
                 [1, 0]])

# pairs = np.array([[0, 1], [1, 0], [0, 2], [1, 2]])


def run(method, beta, seed, steps=12000, lr=0.01, batch_size=9):
    rng = np.random.default_rng(seed)
    logits = np.zeros(3)                     # scores for a, b, c
    m, v = np.zeros(3), np.zeros(3)          # Adam moment estimates

    for t in range(1, steps + 1):
        # sample a batch of (winner, loser) pairs
        batch = pairs[rng.integers(0, len(pairs), batch_size)]
        winners, losers = batch[:, 0], batch[:, 1]
        margin = logits[winners] - logits[losers]

        # d(loss)/d(margin) for each pair
        if method == "dpo":   # loss = -log sigmoid(beta * margin)
            d_margin = -beta * (1 - sigmoid(beta * margin))
        else:                 # ipo: loss = (margin - 1/(2*beta))^2
            d_margin = 2 * (margin - 1 / (2 * beta))

        # margin goes up with the winner and down with the loser,
        # so the winner gets +d_margin and the loser gets -d_margin
        grad = (np.bincount(winners, d_margin, minlength=3)
                - np.bincount(losers, d_margin, minlength=3)) / batch_size

        # Adam update
        m = 0.9 * m + 0.1 * grad
        v = 0.999 * v + 0.001 * grad**2
        m_hat = m / (1 - 0.9**t)
        v_hat = v / (1 - 0.999**t)
        logits -= lr * m_hat / (np.sqrt(v_hat) + 1e-8)

    return softmax(logits)


for method in ["dpo", "ipo"]:
    for beta in [0.1, 0.5, 1.0]:
        policies = np.array([run(method, beta, seed) for seed in range(10)])
        print(method, beta, "mean pi(a,b,c):", policies.mean(axis=0).round(3))
```

### References

1. Kai Wang. *Lecture 25: RL Finetuning*, CSE/ISyE 6740, December 2, 2026. Slides on human preference datasets, the Bradley–Terry reward model, and the KL-regularized finetuning objective. [Course slides](https://gt-koala.github.io/Gatech-CSE6740/assets/semesters/fall-2026/lectures/25/lecture-25-rl-finetuning.pdf).
2. Mohammad Gheshlaghi Azar, Mark Rowland, Bilal Piot, Daniel Guo, Daniele Calandriello, Michal Valko, and Rémi Munos. *A General Theoretical Paradigm to Understand Learning from Human Preferences*, AISTATS 2024 (PMLR 238). [arXiv:2310.12036](https://arxiv.org/abs/2310.12036).
3. Rafael Rafailov, Archit Sharma, Eric Mitchell, Stefano Ermon, Christopher D. Manning, and Chelsea Finn. *Direct Preference Optimization: Your Language Model is Secretly a Reward Model*, NeurIPS 2023. [arXiv:2305.18290](https://arxiv.org/abs/2305.18290).
4. Long Ouyang et al. *Training Language Models to Follow Instructions with Human Feedback*, NeurIPS 2022. [arXiv:2203.02155](https://arxiv.org/abs/2203.02155).

*AI assistance: I used Claude for formatting, revisions, and to write the D3 and two-action simulation code in the appendix.*