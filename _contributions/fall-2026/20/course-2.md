---
semester: fall-2026
lecture_number: "20"
slot: course-2
slot_order: 2
role: course_material
role_label: Course materials
tab_title: Core explanation II
assignee: allensctong
issue: 75
---
## Lecture 20, Part II: Finetuning LLMs, and making them cheaper to run

This part covers slides 16–29. Part I covers how a transformer is pre-trained: tokenize a large corpus, predict the next token with a cross-entropy loss, and generate text by sampling. It ends with the bill. Slide 14 estimates that even a "small" 8-billion-parameter model needs about 128 GB of GPU memory to run gradient descent, and about 22,000 A100 GPU-hours to pre-train.

Most of us will never pre-train a model like that. What we *can* do is start from a model someone else pre-trained and adapt it to our own data. That is **finetuning**. This part answers three questions:

1. How can we finetune without paying the full 128 GB? (**LoRA**, slides 17–24)
2. How can we make the model cheaper to *store and run*? (**quantization** and the **KV cache**, slides 25–27)
3. What loss do we actually train on? (**supervised finetuning**, slide 28)

**Notation.** A linear layer computes $$h = Wx$$ with weight $$W \in \mathbb{R}^{d \times k}$$, input $$x \in \mathbb{R}^k$$, and output $$h \in \mathbb{R}^d$$. This is the convention of the LoRA slides. (Slide 17 writes the attention projections the other way, as $$x_i W_q$$ with $$W_q \in \mathbb{R}^{d \times d_k}$$. The two conventions differ only by a transpose.) The LoRA rank is $$r$$, and $$\mathcal{L}$$ is the training loss. Memory is counted in bytes, with 4 bytes per FP32 number and 2 bytes per FP16/BF16 number, and $$1\text{ GB} = 10^9$$ bytes.

## 1. Where the parameters live (slide 17)

Slide 17 makes a simple observation: almost every parameter in a transformer sits inside a **matrix multiplication**. In self-attention, every token $$x_i$$ is multiplied by three matrices to produce its query, key, and value:

$$
q_i = x_i W_q, \qquad k_i = x_i W_k, \qquad v_i = x_i W_v .
$$

A fourth matrix (the output projection) mixes the attention heads back together, and the MLP after attention is made of more fully connected layers. If we can make these multiplications cheaper, or train fewer of their entries, we save cost everywhere.

To see how dominant these matrices are, here is the count for Qwen3-8B, the model on slide 14. Its published configuration has 36 transformer blocks, hidden size 4096, 32 query heads and 8 key/value heads of dimension 128, and an MLP width of 12,288.

| Matrix (one block) | Shape | Parameters |
|---|---|---|
| Query $$W_q$$ | 4096 × 4096 | 16.8 M |
| Key $$W_k$$, value $$W_v$$ | 4096 × 1024 each | 4.2 M each |
| Output $$W_o$$ | 4096 × 4096 | 16.8 M |
| MLP (three matrices) | 4096 × 12288 each | 50.3 M each |
| **Block total** | | **192.9 M** |

Thirty-six blocks give $$36 \times 192.9\text{M} \approx 6.95\text{B}$$ parameters. That is exactly the "non-embedding" count on the model card. The remaining 1.24 B are the input and output token-embedding matrices, which are also matrices. Normalization layers add well under 0.01%. So "the model" is essentially a few hundred large matrices, and everything in this part is about handling them more cheaply.

## 2. Low-rank approximation, and why it is not enough (slide 18)

Recall that a matrix has **rank** $$r$$ if all of its columns lie in an $$r$$-dimensional subspace. Any rank-$$r$$ matrix $$W \in \mathbb{R}^{d \times k}$$ can be written as a product of two thin matrices:

$$
W = BA, \qquad B \in \mathbb{R}^{d \times r}, \quad A \in \mathbb{R}^{r \times k}.
$$

Storing $$B$$ and $$A$$ takes $$r(d+k)$$ numbers instead of $$dk$$. Computing $$Wx$$ as $$B(Ax)$$ takes $$r(d+k)$$ multiply-adds instead of $$dk$$. For $$d = k = 4096$$ and $$r = 8$$, that is 65,536 instead of 16,777,216, a factor of 256.

If $$W$$ has full rank, the best we can do is approximate it. The singular value decomposition $$W = \sum_i \sigma_i u_i v_i^\top$$ (with $$\sigma_1 \ge \sigma_2 \ge \dots \ge 0$$) gives the best rank-$$r$$ approximation directly: keep the top $$r$$ terms. By the Eckart–Young theorem, the error of that truncation is

$$
\min_{\operatorname{rank}(\widehat W) \le r} \lVert W - \widehat W \rVert_F^2 = \sum_{i > r} \sigma_i^2 .
$$

This is the catch on slide 18: **it only works if $$W$$ is close to low rank**, meaning the singular values after the first $$r$$ are small. The weight matrices of a trained network usually are not like that. Their singular values decay slowly, so cutting a $$4096 \times 4096$$ matrix down to rank 8 would throw away most of what the network learned. Compressing the pretrained weights directly is the wrong target.

## 3. LoRA: make the *change* low-rank (slide 19)

LoRA (Low-Rank Adaptation; Hu et al., 2021) moves the low-rank assumption from the weights to the **update**. Finetuning changes the pretrained weight $$W$$ to $$W + \Delta W$$. LoRA freezes $$W$$ and learns only $$\Delta W$$, restricted to rank $$r$$:

$$
h = Wx + \Delta W x = Wx + \frac{\alpha}{r}\, B A x, \qquad B \in \mathbb{R}^{d \times r}, \quad A \in \mathbb{R}^{r \times k}, \quad r \ll \min(d, k).
$$

Slide 19 draws this as two paths. The frozen path is $$Wx$$, and next to it runs a trainable "bottleneck" that squeezes $$x$$ down to $$r$$ numbers with $$A$$ and expands it back to $$d$$ numbers with $$B$$. The constant $$\alpha / r$$ is a fixed scaling factor from the paper. It lets you change $$r$$ without retuning the learning rate, and slide 19 folds it into $$B$$.

**Initialization.** $$A$$ starts with small random Gaussian entries and $$B$$ starts at **zero**. So $$\Delta W = BA = 0$$ at step 0, and the finetuned model starts out *identical* to the pretrained one. Training can only move away from it gradually, which is exactly what we want when the pretrained model is already good.

**Gradients.** Write $$g = \partial \mathcal{L} / \partial h \in \mathbb{R}^d$$ for the gradient arriving at the layer's output, and $$u = Ax \in \mathbb{R}^r$$. The chain rule gives

$$
\frac{\partial \mathcal{L}}{\partial B} = \frac{\alpha}{r}\, g\, u^\top, \qquad
\frac{\partial \mathcal{L}}{\partial A} = \frac{\alpha}{r}\, B^\top g\, x^\top, \qquad
\frac{\partial \mathcal{L}}{\partial x} = W^\top g + \frac{\alpha}{r}\, A^\top B^\top g .
$$

There is no $$\partial \mathcal{L} / \partial W$$ to compute or store, because $$W$$ is frozen. Also note that at step 0, $$B = 0$$ makes $$\partial \mathcal{L}/\partial A = 0$$ but not $$\partial \mathcal{L}/\partial B$$. So $$B$$ moves first, and then $$A$$ starts to learn. The input gradient $$\partial \mathcal{L}/\partial x$$ still has to flow through $$W$$, because earlier layers have adapters that need it.

**Why should the change be low-rank?** It is a hypothesis, but a well-supported one. Aghajanyan et al. (2021) showed that finetuning a pretrained language model can reach most of its full-finetuning accuracy while optimizing in a random subspace of only a few hundred dimensions. In other words, adapting a good model to a new task needs far fewer degrees of freedom than learning it from scratch. Hu et al. found that LoRA on GPT-3 175B matched or beat full finetuning with ranks as small as 1–8, while cutting the number of trainable parameters by about 10,000 times and GPU memory by about 3 times.

**Low-rank is not the same as sparse.** A *sparse* update changes only a few entries of $$W$$ and leaves the rest at zero change. A *low-rank* update $$BA$$ is generally **dense**: almost every entry of $$W$$ changes. What is restricted is the *structure* of the change, since all of its columns lie in an $$r$$-dimensional subspace. LoRA assumes the second property, not the first.

## 4. What does LoRA save? (slides 20–21)

Slides 20 and 21 ask the same two questions about standard finetuning and LoRA: what do inference and training cost? Here are the answers for one layer and one token, counting multiply-adds for compute and stored numbers for memory. The training memory column counts the weights, their gradients, and Adam's two moment estimates. It does not count activations, which LoRA barely changes.

| | Standard finetuning | LoRA |
|---|---|---|
| Inference compute | $$dk$$ | $$dk$$ if merged; $$dk + r(d+k)$$ if kept separate |
| Inference memory | $$dk$$ | $$dk$$ if merged; $$dk + r(d+k)$$ if kept separate |
| Training compute | $$\approx 3dk$$ (forward, input gradient, weight gradient) | $$\approx 2dk + 3r(d+k)$$ (no weight gradient for $$W$$) |
| Training memory | $$4dk$$ (weights, gradients, two Adam moments) | $$dk + 4r(d+k)$$ |

The three things to notice:

- **Inference can be free.** After training, compute $$W' = W + \frac{\alpha}{r}BA$$ once and use $$W'$$ in place of $$W$$. The finetuned model then has exactly the same size and speed as the original. Alternatively, keep $$BA$$ separate and swap in different adapters for different tasks on top of one shared base model. That costs a little extra compute per token.
- **Training compute drops by about a third**, not more, because the forward pass and the input gradient still go through the full $$W$$. Only the weight gradient is skipped.
- **Training memory is where LoRA wins.** Gradients and Adam states now exist only for the $$r(d+k)$$ adapter entries. With $$d = k = 4096$$ and $$r = 8$$, that is $$4 \times 65{,}536$$ numbers instead of $$3 \times 16{,}777{,}216$$ extra numbers per layer.

It helps to keep several kinds of cost apart. **Asymptotically, LoRA changes nothing:** both methods hold $$O(dk)$$ numbers per layer and do $$O(dk)$$ work per token, because the frozen $$W$$ is still stored and still multiplied in every forward pass, and the backward pass still sends gradients back through it. LoRA therefore does **not** remove the compute cost of the base model. What it changes is the **constant factor** on parameter-related memory, from about $$4dk$$ to about $$dk$$. At billions of parameters, constant factors decide whether a job fits on the hardware at all: a factor of 4 is the difference between 128 GB and 32 GB in the next section. Activation memory, which depends on batch size and sequence length, is a separate cost and is not part of either count.

## 5. Where to put the adapters (slide 22)

LoRA can be attached to any linear layer. Slide 22 shows two places:

- **Attention:** adapters $$\Delta W_q$$ and $$\Delta W_v$$ beside the query and value projections. In the diagram, $$W_k$$ has no adapter. Other layers can be adapted too: the code on slide 24 lets you list them in `target_modules` (its comment reads `["q_proj", "v_proj", ...]`). Adapting $$W_q$$ and $$W_v$$ is the main configuration in the original LoRA paper, which found that spreading a fixed budget over $$W_q$$ and $$W_v$$ worked better than putting a larger rank on one matrix. It is also PEFT's default for Qwen models (Section 7).
- **MLP:** adapters $$\Delta W_1$$ and $$\Delta W_2$$ beside the two fully connected layers around the ReLU.

In practice many recipes now attach adapters to *every* linear layer in each block, which costs more parameters but often adapts better. Modern models such as Qwen3 also replace the two-matrix ReLU MLP with a gated MLP that has three matrices (gate, up, down), so "all linear layers" means seven matrices per block.

## 6. The memory table (slide 23)

Slide 23 puts numbers on all of this. All values assume FP32 (4 bytes per number), and "Adam" means the gradient plus Adam's two moment estimates, three numbers per trainable weight.

| Model | Finetuning | Frozen weights | Trainable weights | Adam (3×) | Total |
|---|---|---|---|---|---|
| Qwen3-8B | Full | — | 32 GB | 96 GB | 128 GB |
| Qwen3-8B | LoRA | 32 GB | 0.03 GB | 0.09 GB | 32.12 GB |
| Beam 501.3B | Full | — | 2,005.2 GB | 6,015.6 GB | 8,020.8 GB |
| Beam 501.3B | LoRA | 2,005.2 GB | 0.06 GB | 0.17 GB | 2,005.4 GB |

Here is where the rows come from:

- **Full finetuning** stores 4 bytes per parameter for the weights ($$8\text{B} \times 4 = 32$$ GB) and 12 more bytes per parameter for the gradient and the two Adam moments ($$96$$ GB). That is 16 bytes per parameter in total.
- **LoRA's 0.03 GB** matches rank $$r = 16$$ on $$W_q$$ and $$W_v$$ in every block of Qwen3-8B. Per block, that is $$16 \times (4096 + 4096) + 16 \times (4096 + 1024) = 212{,}992$$ adapter entries. Over 36 blocks, that is 7.67 M parameters, or 0.031 GB in FP32.
- **The total barely moves below the frozen weights.** With LoRA, the 32 GB of frozen weights is now 99.6% of the bill. For the 501B model, the frozen weights alone (2,005 GB) need at least seven 288 GB GPUs just to be held in memory.

These are simplified estimates of parameter and optimizer memory, not complete training-memory requirements. The table leaves out activation memory (which grows with batch size and sequence length and is about the same for both methods), attention buffers, temporary workspace, and framework overhead. Real finetuning runs need noticeably more than the "Total" column.

## 7. LoRA in practice: the PEFT library (slide 24)

You do not have to wire adapters in by hand. Hugging Face's PEFT (Parameter-Efficient Fine-Tuning) library wraps an existing model: you specify the LoRA settings, and it inserts the adapters and freezes everything else for you. Slide 24's example finetunes Qwen2.5-3B-Instruct. In essence:

```python
from transformers import AutoModelForCausalLM
from peft import LoraConfig, TaskType, get_peft_model

model = AutoModelForCausalLM.from_pretrained("Qwen/Qwen2.5-3B-Instruct")
peft_config = LoraConfig(
    r=16,                         # rank of the update B @ A
    lora_alpha=32,                # the update is scaled by lora_alpha / r = 2
    task_type=TaskType.CAUSAL_LM,
    # target_modules=["q_proj", "v_proj", ...]   # optional: which nn.Linear layers get adapters
)
model = get_peft_model(model, peft_config)
model.print_trainable_parameters()
# prints: trainable params: 3,686,400 || all params: 3,089,625,088 || trainable%: 0.1193

# ... train on your dataset (e.g. with the transformers Trainer) ...
model.save_pretrained("qwen2.5-3b-lora")   # saves only the adapter matrices, not the 3B base model
```

The printed count can be checked by hand. When `target_modules` is omitted, PEFT uses a built-in default for known architectures. For Qwen models that default is `q_proj` and `v_proj`, matching the attention picture on slide 22. Qwen2.5-3B has 36 blocks and hidden size 2048, and its value projection is only 256 wide (2 key/value heads of dimension 128). So the adapters hold

$$
36 \times 16 \times \big[(2048 + 2048) + (2048 + 256)\big] = 36 \times 102{,}400 = 3{,}686{,}400
$$

parameters, about 0.12% of the model. The same settings applied to Qwen3-8B give the 7.67 M adapter parameters behind slide 23's 0.03 GB. After training, `model.merge_and_unload()` folds $$BA$$ into $$W$$ if you want a plain model with no adapter overhead at inference (Section 4).

The second bullet on slide 24 is the important caveat, and it is the same lesson as the table: **you still need enough memory to host the base model.** LoRA shrinks what you *train*, not what you *load*. The next section shrinks what you load.

## 8. Quantization (slides 25–26)

Slide 25 opens a short tour of other techniques that make LLMs practical. The first is **quantization**: store the weights (and sometimes the activations) as low-precision integers instead of 16- or 32-bit floating-point numbers.

The simplest scheme is *symmetric absmax* quantization. Choose a scale $$s$$ so that the largest weight maps to the largest integer, then round:

$$
s = \frac{\max_{ij} \vert W_{ij} \vert}{2^{b-1} - 1}, \qquad Q(W)_{ij} = \operatorname{round}\!\left(\frac{W_{ij}}{s}\right), \qquad W \approx s \cdot Q(W).
$$

Here $$b$$ is the number of bits ($$2^{b-1} - 1 = 127$$ for INT8 and $$7$$ for INT4). One float, $$s$$, is stored alongside the integers. Rounding moves each entry by at most half a step, so the reconstruction error is at most $$s/2$$ per entry. The *asymmetric* variant on the slide adds an integer offset (zero point) $$z$$, with $$W \approx s\,(Q(W) - z)$$, which helps when the values are not centered at zero.

Here is the slide's example matrix quantized both ways:

$$
W = \begin{bmatrix} 0.42 & -1.37 & 0.90 & 2.68 \\ -0.91 & 0.31 & 1.52 & -0.47 \\ 1.27 & -2.34 & 0.63 & 0.15 \\ -0.28 & 1.96 & -1.08 & 0.44 \end{bmatrix}
$$

- **INT8:** $$s = 2.68 / 127 \approx 0.0211$$. The first row becomes $$[20, -65, 43, 127]$$, and the largest reconstruction error over the whole matrix is 0.0074. That is tiny compared with the weights themselves.
- **INT4:** $$s = 2.68 / 7 \approx 0.383$$. The first row becomes $$[1, -4, 2, 7]$$, which reconstructs to $$[0.38, -1.53, 0.77, 2.68]$$. The largest error is now 0.16, so the 15 possible values are visibly coarse.

The slide labels its matrix as illustrative and pairs it with an example scale of 0.21, so its integers sketch the idea rather than follow one specific rounding rule. The worked numbers above use the absmax rule, which is why they differ from the slide's. The mechanism is the same: divide by a scale, round to an integer, and multiply back to approximate $$W$$.

Some practical points:

- **The memory savings are large.** For Qwen3-8B's 8.2 B parameters, the weights take about 32.8 GB in FP32, 16.4 GB in BF16, 8.2 GB in INT8, and 4.1 GB in INT4, plus a small overhead for the scales. INT4 is 4× smaller than FP16, which is the slide's "~4x". This is what the slide's third benefit means: the same hardware can hold larger models, or serve a model more cheaply.
- **One scale per matrix is too coarse in practice.** A single outlier weight inflates $$s$$ for everyone, so real methods use one scale per row or per small group of weights (for example 64 or 128).
- **Precision is traded for memory.** Fewer bits mean coarser values, as the INT4 example shows. Whether that hurts accuracy depends on the model and the method. Speedups also depend on hardware: integer arithmetic is faster only on GPUs and kernels that support it, which is the slide's "on supported GPUs".
- **Quantization and LoRA address different costs.** Quantization reduces the *bytes per stored number* (precision). LoRA reduces *how many numbers are trained*. Neither replaces the other. They combine well: QLoRA (Dettmers et al., 2023) stores the frozen base model in 4 bits and trains ordinary LoRA adapters on top, in higher precision. This attacks exactly the term that dominated the slide-23 table, and it made finetuning a 65B-parameter model possible on a single 48 GB GPU.

## 9. The KV cache (slide 27)

The second technique speeds up **generation**. Recall from Part I that a model generates text one token at a time: it computes the next-token distribution, samples a token, appends it, and repeats.

The key property is **causal attention**: token $$i$$ attends only to tokens $$1, \dots, i$$. So when token $$t$$ is appended, the keys and values of all earlier tokens are unchanged, because nothing about them depends on the future. Recomputing them at every step is pure waste. The **KV cache** keeps every layer's past keys $$k_1, \dots, k_{t-1}$$ and values $$v_1, \dots, v_{t-1}$$ in memory, and at step $$t$$ computes only the new $$q_t$$, $$k_t$$, $$v_t$$:

$$
\text{output}_t = \sum_{i=1}^{t} \operatorname{softmax}_i\!\left(\frac{q_t^\top k_i}{\sqrt{d_k}}\right) v_i .
$$

Stacking the cached keys and values as the rows of $$K_{1:t}, V_{1:t} \in \mathbb{R}^{t \times d_k}$$, the same thing in matrix form is

$$
o_t = \operatorname{softmax}\!\left(\frac{q_t^\top K_{1:t}^\top}{\sqrt{d_k}}\right) V_{1:t} .
$$

This needs one dot product with each of the $$t$$ cached keys and a weighted sum of $$t$$ cached values. That is the slide's $$O(t)$$ per token, treating the model width as a constant. Without the cache, step $$t$$ would re-run the whole model on all $$t$$ tokens. That costs $$O(t^2)$$ for attention among them, plus the projections and MLP for every one of them.

The diagram on slide 27 shows why only this one row is needed. In the causal attention grid (queries as rows, keys as columns), everything above the diagonal is masked, so row $$i$$ involves only $$k_1, \dots, k_i$$. At step $$t$$, rows $$1, \dots, t-1$$ were already computed at earlier steps, and appending a new token cannot change them, because they never look at later keys. Only the newest row, for $$q_t$$, is new. The slide breaks each step into three parts: (1) compute $$q_t, k_t, v_t$$ from the new token, (2) append $$k_t, v_t$$ to the cache, and (3) attend from $$q_t$$ to all cached keys and values. This is also why it is a *KV* cache and not a QKV cache. Past queries are never used again, so there is nothing to gain from storing them.

The cache speeds up *generation*, but the prompt still has to be processed once. Before the first new token, the model runs a **prefill** pass over the whole prompt in parallel, which fills the cache. With standard dense attention, prefill on a prompt of $$P$$ tokens costs $$O(P^2)$$ attention work.

The price is memory. Each token stores one key and one value vector per KV head per layer. For Qwen3-8B in BF16, that is

$$
2 \times 36 \text{ layers} \times 8 \text{ KV heads} \times 128 \times 2 \text{ bytes} = 147{,}456 \text{ bytes} \approx 144 \text{ KiB per token}.
$$

For a fixed model, the cache grows **linearly** with context length. A single 32,768-token context therefore needs about 4.5 GiB of cache, on top of the weights. This is why Qwen3 uses *grouped-query attention* (Ainslie et al., 2023): its 32 query heads share 8 key/value heads, which shrinks the cache 4× compared with giving every query head its own keys and values (about 18 GiB).

## 10. Supervised finetuning (slide 28)

With the tools in place, the training itself is almost anticlimactic. **Supervised finetuning (SFT)** continues training a pretrained model on a task-specific dataset of inputs paired with desired outputs. It uses the same next-token cross-entropy loss as pre-training. The picture on slide 28 shows the pipeline: a dataset (here, the course's own website) is fed to a base model, and out comes a finetuned model specialized to that data.

SFT and LoRA answer different questions, so they are not competing choices. **SFT is the training objective and data** (what the model learns from). **LoRA is the parameterization** (which numbers are allowed to change). On the slide, SFT trains the LoRA adapters. The same objective could also update every weight (full finetuning), at the memory cost of Section 6. In the LoRA case, for a prompt $$x$$ and target response $$y = (y_1, \dots, y_T)$$, the loss is

$$
\mathcal{L}(A, B) = -\sum_{t=1}^{T} \log p_{W + BA}\!\left(y_t \mid x,\, y_{\lt t}\right),
$$

where $$p_{W + BA}$$ is the model with the frozen weights plus the adapters, and the gradient is taken with respect to $$A$$ and $$B$$ only. A common detail is to sum the loss only over the *response* tokens, not the prompt, so the model learns to answer rather than to imitate questions.

The slide's last bullet is the general principle: nothing about LoRA is specific to cross-entropy. **Any differentiable loss can be backpropagated into the adapters.** Examples include a classification loss for a labeling task, or preference-based objectives such as DPO (Rafailov et al., 2023), which train on pairs of preferred and rejected answers.

## 11. Discussion: the two questions on slide 29

**Why not simply replace $$W$$ with a low-rank $$BA \approx W$$?** That would be the low-rank approximation of Section 2, applied to the pretrained weights themselves. By Eckart–Young, the best rank-$$r$$ replacement still loses $$\sum_{i>r} \sigma_i^2$$, and for trained weight matrices with slowly decaying singular values that loss is large. Much of what pre-training put into $$W$$ would be gone before finetuning even starts. LoRA avoids this by keeping $$W$$ intact at full rank and only constraining the *change* to be low-rank. The model starts exactly at the pretrained solution ($$B = 0$$) and can still use all of $$W$$'s capacity.

**Does the KV cache make generating a length-$$L$$ sequence linear in $$L$$?** No. It makes each *step* linear: step $$t$$ costs $$O(t)$$ attention work instead of re-processing the whole prefix. Summing over the steps gives

$$
\sum_{t=1}^{L} O(t) = O(L^2),
$$

so generation is still quadratic in $$L$$. The cache removes a factor of $$L$$ compared with recomputing everything at every step ($$\sum_t O(t^2) = O(L^3)$$ for attention), but it cannot remove the fact that every new token must look at every earlier one. Getting truly linear-time generation requires changing the architecture itself (for example linear attention or state-space models), not just caching.

## Summary

- Almost all LLM parameters sit in large matrix multiplications, so cost savings target those matrices.
- Pretrained weight matrices are generally **not** low-rank, so compressing them directly loses information.
- **LoRA** freezes $$W$$ and learns a rank-$$r$$ update $$\Delta W = BA$$, with $$B$$ initialized to zero. Gradients and optimizer states shrink from $$O(dk)$$ to $$O(r(d+k))$$ per layer. Merging $$BA$$ into $$W$$ afterwards makes inference cost the same as the base model.
- For Qwen3-8B, LoRA cuts training memory for parameters from 128 GB to about 32 GB, and the frozen base model becomes the dominant cost.
- **Quantization** shrinks the base model by storing weights as scaled integers (4× smaller than FP16 at INT4). Combined with LoRA, this is QLoRA.
- The **KV cache** turns each generation step from re-processing the whole prefix into $$O(t)$$ work. Total generation is still $$O(L^2)$$, and the cache costs memory per token.
- **SFT** trains on task data with the familiar cross-entropy loss. It can update all weights or only LoRA adapters, and any differentiable loss works the same way.
- **Slide 29's two questions:** (1) Replacing $$W$$ by a low-rank $$BA$$ would throw away information in a matrix that is generally not low-rank, so LoRA keeps $$W$$ and makes only the update low-rank. (2) The KV cache does not make generation linear. Each step costs $$O(t)$$, so the total is still $$O(L^2)$$, down from $$O(L^3)$$ without caching.

## References

- Wang, K. (2026). *CSE/ISyE 6740: Computational Data Analysis*, Lecture 20: "LLM Training and Finetuning," Georgia Tech, Fall 2026 (11/11/2026), slides 16–29. The memory table and example matrix are from these slides. The figures are described here, not reproduced.
- Hu, E. J., Shen, Y., Wallis, P., Allen-Zhu, Z., Li, Y., Wang, S., Wang, L., and Chen, W. (2021). LoRA: Low-rank adaptation of large language models. *ICLR 2022*. [arXiv:2106.09685](https://arxiv.org/abs/2106.09685)
- Aghajanyan, A., Zettlemoyer, L., and Gupta, S. (2021). Intrinsic dimensionality explains the effectiveness of language model fine-tuning. *ACL*. [arXiv:2012.13255](https://arxiv.org/abs/2012.13255)
- Eckart, C., and Young, G. (1936). The approximation of one matrix by another of lower rank. *Psychometrika*, 1(3), 211–218. [DOI](https://doi.org/10.1007/BF02288367)
- Kingma, D. P., and Ba, J. (2015). Adam: A method for stochastic optimization. *ICLR*. [arXiv:1412.6980](https://arxiv.org/abs/1412.6980)
- Dettmers, T., Pagnoni, A., Holtzman, A., and Zettlemoyer, L. (2023). QLoRA: Efficient finetuning of quantized LLMs. *NeurIPS*. [arXiv:2305.14314](https://arxiv.org/abs/2305.14314)
- Jacob, B., et al. (2018). Quantization and training of neural networks for efficient integer-arithmetic-only inference. *CVPR*. [arXiv:1712.05877](https://arxiv.org/abs/1712.05877)
- Ainslie, J., Lee-Thorp, J., de Jong, M., Zemlyanskiy, Y., Lebrón, F., and Sanghai, S. (2023). GQA: Training generalized multi-query transformer models from multi-head checkpoints. *EMNLP*. [arXiv:2305.13245](https://arxiv.org/abs/2305.13245)
- Pope, R., et al. (2023). Efficiently scaling transformer inference. *MLSys*. [arXiv:2211.05102](https://arxiv.org/abs/2211.05102)
- Rafailov, R., Sharma, A., Mitchell, E., Ermon, S., Manning, C. D., and Finn, C. (2023). Direct preference optimization: Your language model is secretly a reward model. *NeurIPS*. [arXiv:2305.18290](https://arxiv.org/abs/2305.18290)
- Qwen Team. Qwen3-8B [model card](https://huggingface.co/Qwen/Qwen3-8B) and [configuration file](https://huggingface.co/Qwen/Qwen3-8B/blob/main/config.json) (source of the layer sizes in Sections 1, 6, and 9), and the Qwen2.5-3B-Instruct [configuration file](https://huggingface.co/Qwen/Qwen2.5-3B-Instruct/blob/main/config.json) (Section 7).
- Hugging Face PEFT documentation: [LoRA](https://huggingface.co/docs/peft/developer_guides/lora).

**AI assistance:** This section was drafted with help from Claude (Anthropic), and I reviewed the full text against the lecture slides before submitting.
