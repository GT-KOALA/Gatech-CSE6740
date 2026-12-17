---
semester: fall-2026
lecture_number: "18"
slot: course-2
slot_order: 2
role: course_material
role_label: Course materials
tab_title: Core explanation II
assignee: ItachiDebruyne
issue: 63
---

These notes cover slides 19–33 of Lecture 18: the one-to-many RNN, the RNN summary, LSTM, GRU, and the closing slide on gradient clipping.

## Notation

- $$x_t \in \mathbb{R}^d$$: input at step $$t$$; $$h_t \in \mathbb{R}^m$$: hidden state; $$c_t \in \mathbb{R}^m$$: LSTM cell state
- $$d$$: input size, $$m$$: hidden size (the slides take $$d = m$$ and write $$h$$ for it)
- $$\sigma$$: sigmoid, $$\odot$$: elementwise multiplication
- $$i, f, o, g$$: LSTM input, forget, output gates and the candidate ("gate gate")
- $$r_t, z_t, n_t$$: GRU reset gate, update gate, new state

## 1. One-to-Many RNNs and Long Sequences (Slides 19–21)

### 1.1 One-to-many (slide 19)

Here the RNN gets one input $$x_t$$ at the first step and then keeps producing outputs $$y_t, y_{t+1}, y_{t+2}, \ldots$$. The slide calls this autoregressive. In text generation, the token picked at one step becomes the input at the next step:

$$
x_{t+1} = \mathrm{embed}(\hat{w}_t),
$$

where $$\hat{w}_t$$ is the token chosen from $$y_t$$. Generation stops at an end token or a length limit. LLMs generate text the same way, one token at a time, but with a Transformer instead of an RNN.

### 1.2 RNN summary (slide 20)

- The same network is applied at every step to get $$h_t$$ from $$h_{t-1}$$ and $$x_t$$.
- The outputs are computed from the hidden states.
- Gradients are unstable for long sequences. Repeated multiplication by $$W_h$$ can shrink or amplify gradients: eigenvalue magnitudes below 1 tend to make them vanish ($$W_h^T \to 0$$), and eigenvalue magnitudes above 1 may lead to exploding gradients ($$W_h^T \to \infty$$), depending also on the activation derivatives.

To see why, take a 1-D RNN, $$h_t = \tanh(w h_{t-1} + u x_t + b)$$. Going back one step multiplies the gradient by $$(1 - h_t^2)\,w$$, so going back $$T$$ steps multiplies it by

$$
\frac{\partial h_T}{\partial h_0} = \prod_{t=1}^{T} (1 - h_t^2)\, w .
$$

The tanh derivative $$1 - h_t^2$$ is at most 1, so the size of this is at most $$\lvert w\rvert^T$$. With $$T = 20$$:

- $$w = 0.5$$: $$0.5^{20} \approx 9.5 \times 10^{-7}$$, so almost nothing reaches step 0.
- $$w = 0.9$$: $$0.9^{20} \approx 0.12$$.
- $$w = 1.5$$: $$1.5^{20} \approx 3300$$, which can blow up if the tanh units are not saturated.

For a matrix $$W_h$$, the eigenvalue magnitudes play the role of $$\lvert w\rvert$$: repeated multiplication can shrink or amplify the gradient along the eigenvector directions, but whether it actually explodes also depends on the tanh derivatives at each step.

### 1.3 RNN unit with stacked inputs (slide 21)

Slide 21 writes the vanilla RNN with one weight matrix by stacking $$h_{t-1}$$ and $$x_t$$:

$$
h_t = \tanh\left( W \begin{pmatrix} h_{t-1} \\ x_t \end{pmatrix} + b \right),
\qquad
W = \begin{pmatrix} W_h & W_x \end{pmatrix}.
$$

This is the same as $$\tanh(W_x x_t + W_h h_{t-1} + b_h)$$. With hidden size $$m$$ and input size $$d$$, $$W$$ is $$m \times (m + d)$$. The slides use $$d = m$$, so they write $$h \times 2h$$. The LSTM uses the same stacking.

## 2. LSTM (Slides 22–26)

LSTM (Hochreiter and Schmidhuber, 1997) adds a second state, the **cell state** $$c_t$$, next to the hidden state $$h_t$$.

### 2.1 The four blocks

One matrix multiply gives four vectors, each with its own activation:

$$
\begin{pmatrix} i \\ f \\ o \\ g \end{pmatrix}
=
\begin{pmatrix} \sigma \\ \sigma \\ \sigma \\ \tanh \end{pmatrix}
\left( W \begin{pmatrix} h_{t-1} \\ x_t \end{pmatrix} \right),
\qquad
W \in \mathbb{R}^{4m \times (m+d)}.
$$

From slide 25:

- $$i$$ (input gate, sigmoid): whether to write to the cell
- $$f$$ (forget gate, sigmoid): whether to erase the cell
- $$o$$ (output gate, sigmoid): how much of the cell to reveal
- $$g$$ ("gate gate", tanh): how much to write to the cell

Sigmoid outputs are in $$(0, 1)$$, so $$i$$, $$f$$, $$o$$ work like soft on/off switches. $$g$$ is in $$(-1, 1)$$. The slides leave out the bias, but PyTorch includes one for each block.

### 2.2 Cell and hidden state updates

$$
c_t = f \odot c_{t-1} + i \odot g,
\qquad
h_t = o \odot \tanh(c_t).
$$

$$\odot$$ is elementwise multiplication. The forget gate decides how much of the old cell to keep, the input gate decides how much new content $$g$$ to add, and the output gate decides how much of $$\tanh(c_t)$$ goes into $$h_t$$. In the slide 26 diagram, $$c_{t-1} \to c_t$$ runs along the top and only goes through $$\odot$$ and $$+$$.

**Example** (1-D): $$c_{t-1} = 2.0$$, $$f = 0.9$$, $$i = 0.2$$, $$g = 0.8$$, $$o = 0.5$$.

$$
c_t = 0.9(2.0) + 0.2(0.8) = 1.96,
\qquad
h_t = 0.5 \tanh(1.96) \approx 0.48.
$$

Most of the old cell value is kept since $$f$$ is close to 1 and $$i$$ is small.

## 3. LSTM Backpropagation (Slides 27–29)

Going from $$c_t$$ back to $$c_{t-1}$$ only uses elementwise multiply and add, with no matrix multiplication (slide 27). Along this path,

$$
\frac{\partial c_t}{\partial c_{t-1}} = \mathrm{diag}(f_t),
\qquad
\frac{\partial c_t}{\partial c_s} = \mathrm{diag}\left( f_t \odot f_{t-1} \odot \cdots \odot f_{s+1} \right).
$$

So the gradient along the cells is just a product of forget gate values. If they stay near 1 it does not die out. For example $$0.95^{20} \approx 0.36$$, compared with about $$10^{-6}$$ for the $$w = 0.5$$ RNN above. Slide 28 shows this route across several LSTM units: the gradient flows through the cells without the vanishing/exploding issue.

Slide 29 points out the limits:

- $$f = 1$$ keeps the cell information and $$f = 0$$ erases it, so it is easier to keep or drop information over many steps.
- The cell route is only one route. The routes through $$h_{t-1}$$ and the gates still go through $$W$$.
- So LSTM does not solve vanishing/exploding gradients, but there is at least one good route.

(The formula above only follows the direct cell path. $$c_{t-1}$$ also affects $$h_{t-1}$$, which affects the gates at step $$t$$; those are the "other routes".)

## 4. Other RNN Architectures (Slides 30–32)

### 4.1 GRU (slide 31)

The GRU comes from Cho et al. (2014), the RNN encoder–decoder paper for machine translation shown on the slide. It has no separate cell state. From the PyTorch docs:

$$
\begin{aligned}
r_t &= \sigma(W_{ir}x_t + b_{ir} + W_{hr}h_{t-1} + b_{hr}) \quad \text{(reset)}\\
z_t &= \sigma(W_{iz}x_t + b_{iz} + W_{hz}h_{t-1} + b_{hz}) \quad \text{(update)}\\
n_t &= \tanh(W_{in}x_t + b_{in} + r_t \odot (W_{hn}h_{t-1} + b_{hn})) \quad \text{(new state)}\\
h_t &= (1 - z_t) \odot n_t + z_t \odot h_{t-1}
\end{aligned}
$$

$$h_t$$ is a mix of the new candidate $$n_t$$ and the old state. If $$z_t \approx 1$$ the old state is copied forward, similar to $$f \approx 1$$ in the LSTM. The reset gate $$r_t$$ controls how much of $$h_{t-1}$$ is used to build $$n_t$$.

Parameter counts for one layer in PyTorch with $$d = 8$$, $$m = 16$$ (formula $$k(md + m^2 + 2m)$$, where $$k$$ is the number of blocks):

- RNN ($$k = 1$$): 416
- GRU ($$k = 3$$): 1,248
- LSTM ($$k = 4$$): 1,664

### 4.2 Architecture search (slide 32)

Slide 32 compares the LSTM cell with two cells from Zoph and Le's paper *Neural Architecture Search with Reinforcement Learning* (ICLR 2017), where a controller trained with reinforcement learning proposes cell designs built from add, multiply, sigmoid, tanh, ReLU, and so on. The found cells are more complicated than the LSTM, which suggests the LSTM is one good hand-designed cell, not the only option.

## 5. Summary and Gradient Clipping (Slide 33)

- RNNs let us process sequence data.
- Vanilla RNNs can have vanishing/exploding gradients.
- LSTM and GRU improve gradient flow.
- Controlling the gradient is still important, e.g. gradient clipping.
- Architecture search is still an active research area, including for LLMs.

**Gradient clipping (by norm):** if the gradient norm $$\|g\|$$ is bigger than a threshold $$\tau$$, scale it down:

$$
g \leftarrow \frac{\tau}{\|g\|}\, g \quad \text{if } \|g\| > \tau.
$$

The direction stays the same and only the size is capped. This helps with exploding gradients but not vanishing ones.

### PyTorch example

Many-to-one LSTM with one training step and clipping. `nn.LSTM` returns `(h_n, c_n)` instead of just `h_n`.

```python
import torch
from torch import nn

T, B, d, m = 20, 4, 8, 16
x = torch.randn(T, B, d)          # (T, B, d), batch_first=False
target = torch.randn(B, 1)

lstm = nn.LSTM(input_size=d, hidden_size=m)
head = nn.Linear(m, 1)
params = list(lstm.parameters()) + list(head.parameters())
optimizer = torch.optim.SGD(params, lr=0.1)

out, (h_n, c_n) = lstm(x)         # out: (T, B, m), h_n and c_n: (1, B, m)
pred = head(h_n[-1])              # use the last hidden state
loss = nn.functional.mse_loss(pred, target)

optimizer.zero_grad()
loss.backward()
nn.utils.clip_grad_norm_(params, max_norm=1.0)
optimizer.step()
```

For a GRU, use `nn.GRU` and `out, h_n = gru(x)`, since there is no cell state.

## References

- K. Wang, [*Recurrent Neural Networks*](https://github.com/GT-KOALA/Gatech-CSE6740/blob/main/assets/semesters/fall-2026/lectures/18/lecture-18-rnn-lstm.pdf), CSE/ISyE 6740 Lecture 18, Georgia Tech, November 4, 2026, slides 19–33 (main source for these notes).
- S. Hochreiter and J. Schmidhuber, ["Long Short-Term Memory"](https://doi.org/10.1162/neco.1997.9.8.1735), *Neural Computation*, 1997.
- K. Cho et al., ["Learning Phrase Representations using RNN Encoder–Decoder for Statistical Machine Translation"](https://arxiv.org/abs/1406.1078), EMNLP 2014 (GRU).
- R. Pascanu, T. Mikolov, and Y. Bengio, ["On the Difficulty of Training Recurrent Neural Networks"](https://arxiv.org/abs/1211.5063), ICML 2013 (vanishing/exploding gradients and gradient clipping).
- PyTorch docs: [nn.LSTM](https://docs.pytorch.org/docs/stable/generated/torch.nn.LSTM.html), [nn.GRU](https://docs.pytorch.org/docs/stable/generated/torch.nn.GRU.html), [clip_grad_norm_](https://docs.pytorch.org/docs/stable/generated/torch.nn.utils.clip_grad_norm_.html) (equations, output shapes, and the code example).

*AI assistance: Used Claude to help format these notes. I checked the equations, numbers, and code against the slides and the sources above.*
