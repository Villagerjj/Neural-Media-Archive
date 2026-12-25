# How the Mamba-2 and Mamba-3 state actually works

Primary sources: Dao and Gu, “Transformers are SSMs,” [arXiv:2405.21060](https://arxiv.org/abs/2405.21060) (ICML 2024), and Lahoti, Li, Chen, Wang, Bick, Kolter, Dao, and Gu, “Mamba-3: Improved Sequence Modeling using State Space Principles,” [arXiv:2603.15569](https://arxiv.org/abs/2603.15569) (ICLR 2026). The Mamba-3 HTML used below is `https://arxiv.org/html/2603.15569v1`. The public block lives in [state-spaces/mamba](https://github.com/state-spaces/mamba) as `modules/mamba3.py`.

## The recurrence both papers share

A continuous selective SSM is

```
h'(t) = A(t) h(t) + B(t) x(t)
y(t)  = C(t)^T h(t)
```

Mamba-1 and Mamba-2 discretize it, in the implementation, as the exponential-Euler step

```
h_t = exp(Δ_t A_t) h_{t-1} + Δ_t B_t x_t
y_t = C_t^T h_t
```

Mamba-3 is the paper that names this rule. The Mamba-1 writeup claimed zero-order hold. The released code used one further approximation, holding the input at the right endpoint and applying Euler’s rule to the input integral. Mamba-3, section 3.1.1 and Table 1, identifies that formula as exponential-Euler and points at the implementation note in [state-spaces/mamba issue 129](https://github.com/state-spaces/mamba/issues/129).

Δ is the selectivity knob, and it is one knob for two effects. Mamba-3, section 2:

> a larger Δ_t forgets faster and up-weights the current token more strongly, while a smaller Δ_t retains the hidden state with minimal contributions from the current token.

α_t = exp(Δ_t A_t) is the memory horizon of that head. There is no separate “read” and “forget.” Trusting the current frame and erasing history are the same learned scalar.

## What Mamba-2 changed about the state

The line of models narrowed the transition matrix on purpose. S4 used a complex normal-plus-low-rank matrix. Mamba-1 reduced it to a diagonal of reals, one SSM per channel. Mamba-2 reduced it again to a scalar times the identity, and grouped channels into heads with head dimension P around 64 (Mamba-3, section 3.2; Dao’s [SSD notes](https://tridao.me/blog/2024/mamba2-part1-model/) spell out the head-dimension change). The scalar-identity constraint is what makes the state-space duality work: the recurrence has a parallel form as a 1-semiseparable mask times a low-rank attention-like product, so training can be a chunked matmul instead of a sequential scan (Dao and Gu, sections 3–5).

The cost of that constraint is that every channel inside a head forgets by the same factor on the same step. The state of a head is a matrix (head dimension by state dimension N), not a vector of independent memories. Writing a token is an outer product into that matrix. Reading it is a query against the matrix. This is why the Mamba-2 paper talks about the state the way linear attention talks about a KV cache that has been summed instead of stored: associative recall has to fit inside the matrix.

They measured that directly with multi-query associative recall (MQAR), the task from the Zoology / Based line in which the model must memorize many key-value pairs and later retrieve them. From the Mamba-2 paper, Figure 8 and the surrounding text:

- The task is hard specifically because the pairs have to live in the recurrent state.
- Raising N from 16 to 64 to 256 steadily improves MQAR. The larger matrix holds more pairs.
- Mamba-2 also beats Mamba-1 at a matched N of 16, so the gain is not only capacity. The paper leaves the architectural cause of that gap open.

A later scaling-law paper makes the capacity requirement a bit count. Any recurrent model whose context is a fixed state of `S` scalars at `b` bits each cannot solve associative recall of `N_f` facts, over a vocabulary of size `V`, with success probability greater than `1 - δ`, unless `bS = Ω(N_f log V)`. The derived form is `bS ≥ (1-δ) N_f log2(V/2) - 1`. For one Mamba layer that is `ND = Ω(N_f log V)`; across `Λ` layers it is `Λ ND`. Selectivity does not remove the bound, because the argument only uses that the context is a fixed-size summary. A single-layer simplified Mamba matches it: high-probability multi-query recall once `ND = O(N_f log V)`, with expansion 2, convolution width 2, and length `L = 4 N_f` ([arXiv:2609.07681](https://arxiv.org/abs/2609.07681)). An earlier construction gets a one-layer Mamba-2 without a gate down to `N = log κ` by using the short convolutions as a shift ([arXiv:2506.11891](https://arxiv.org/abs/2506.11891), Theorem 3). That construction is an existence result for a different parameterization. The bit bound is the one that applies to a fixed state you actually carry.

Training is chunked. The parallel algorithm computes a chunk with matmuls and passes a single state into the next chunk. Inside that algorithm the chunk is split. The intra-chunk (diagonal) term is an SSM that pretends the chunk started at `h = 0`. A second (off-diagonal) term is the only one that reads the state passed in from earlier chunks. The reference path sums them, and if no initial state is provided it uses zeros (Dao and Gu; the reference module in [mamba2.py](https://github.com/state-spaces/mamba/blob/main/mamba_ssm/modules/mamba2.py)). A query that sits in the same chunk as the fact can be answered with the incoming state unused. The handoff only matters once the fact and the query are in different chunks, and only if the trainer passes the state instead of the default zero.

The paper’s displayed readout is `y_t = C_t^T h_t`. The released Mamba-2 module then adds a per-head skip `D`, initialized to ones, after the `C` contraction. The state update itself is the decay times `h` plus the `B` term. `D · x` is added to the output only. It does not read `h` and it does not write `h`.

## What Mamba-3 changed

Three changes, all derived from the SSM view rather than from the linear-attention view. The authors flag that these are not obvious if you only look at Mamba as masked linear attention.

### Exponential-trapezoidal discretization

Euler’s rule on the input integral is first order. The trapezoidal rule averages the two ends of the step, and Mamba-3 lets the average be data-dependent. Proposition 1:

```
h_t = exp(Δ_t A_t) h_{t-1}
    + (1 - λ_t) Δ_t exp(Δ_t A_t) B_{t-1} x_{t-1}
    + λ_t Δ_t B_t x_t
```

with λ_t in [0, 1]. λ = 1 recovers Mamba-2. λ = 1/2 recovers the classical trapezoid. They do not constrain λ to 1/2; the appendix ablations say the unconstrained version trains better.

Unrolled, the mask is a 1-semiseparable decay times a 2-band matrix (equation 7). The 2-band factor is a convolution of width 2 applied to the state input B_t x_t inside the recurrence, not a convolution on the raw token outside it. Remark 4 draws that distinction carefully, because Mamba and Gated DeltaNet already have an external short convolution and it is a different object.

The practical consequence they measured: with explicit biases on B and C, this internal width-2 mix replaces the external short causal convolution. On 440M models at a Chinchilla token budget the test perplexities are 16.68 with neither bias nor the trapezoidal term, 16.49 with the trapezoidal term and no bias, 15.72 for full Mamba-3, and 15.85 for Mamba-3 plus the short convolution. The external convolution is a preprocessor of the SSM input. Kernel width 4 and the joint convolution of `x`, `B`, and `C` are defaults of the reference module; the paper’s block equation writes the convolution on `x`. It is not an output path around `h`. It does keep a separate cache: subtracting one token’s selective-state contribution leaves that token in the conv buffer for the next three positions, and Mamba-2.8B could still refer to it ([arXiv:2404.03646](https://arxiv.org/abs/2404.03646)). Stuffed Mamba’s appendix A.2 measures the same conv as the last 4 tokens per layer, hence the last `4L` tokens after `L` layers.

### Complex state, implemented as data-dependent RoPE

Real non-negative eigenvalues cannot rotate. Mamba-3 cites Grazzi et al. 2024, Theorem 1, for the formal statement, and gives the example everyone uses: parity of a bit string is the recurrence h_t = R(π x_t) h_{t-1} with R a 2-D rotation. A diagonal of positive decays only scales.

Proposition 2 rewrites a complex SSM as a real SSM whose transition is block-diagonal 2×2 rotations, each scaled by the usual exp(Δ A). Proposition 3 shows those rotations, accumulated over time and applied to B and C, are a data-dependent rotary embedding. The RoPE trick (Su et al. 2023) makes this cheap. Proposition 4 extends the same identity to the trapezoidal rule, which is the recurrence Mamba-3 actually runs.

The empirical claim is a table, not a vibe. Scaled accuracy on parity, modular arithmetic without brackets, and modular arithmetic with brackets (Mamba-3, Table 5(b)):

| model | parity | no brackets | with brackets |
| --- | ---: | ---: | ---: |
| Mamba-3 (data-dependent rotation) | 100.00 | 98.51 | 87.75 |
| Mamba-3, standard RoPE | 1.56 | 20.70 | 2.62 |
| Mamba-3, no RoPE | 2.27 | 1.49 | 0.72 |
| Mamba-2 | 0.90 | 47.81 | 0.88 |
| Gated delta, gates in [-1, 1] | 100.00 | 99.25 | 93.50 |

Data-independent RoPE does not do it. Mamba-2 is on the floor except on unbracketed modular arithmetic. A gated-delta model whose gate can be negative matches Mamba-3, which is the same fact as “the transition has to be able to rotate or flip.” If the transition cannot, a blink counter does not fit in `h`.

Khavari et al. ([arXiv:2508.07395](https://arxiv.org/abs/2508.07395)) tighten the same point. A layer needs both input-dependent transitions and negative (or complex) eigenvalues. Stacking an input-independent complex SSM (S4D) with an input-dependent non-negative SSM (Mamba) still fails parity. You cannot get the rotation by mixing the two older layers.

The limit of this fix is also documented. A single complex diagonal layer still cannot track a non-abelian group at finite precision (Shakerinava et al., [arXiv:2603.01959](https://arxiv.org/abs/2603.01959)). Merrill, Petty, and Sabharwal ([arXiv:2404.08819](https://arxiv.org/abs/2404.08819), ICML 2024) show that the scalable diagonal SSM family sits in TC0 with transformers and cannot express permutation composition, which is the algebraic form of “track which entity is which.” They give two minimal extensions that restore permutation composition and warn that both can hurt the parallelism that makes SSMs trainable. Fujii and Yamakita ([arXiv:2609.28273](https://arxiv.org/abs/2609.28273)) take a smaller step that stays inside Mamba-3: add an input-dependent rank-one reflection on top of the diagonal transition, keep the trapezoidal rule and the RoPE readout, and the block can represent non-commutative updates. They demonstrate it on group word problems and on a shell game with continuous observations, trained by behavioral cloning. A shell game is an occlusion-and-identity task. That is the video version of the expressivity gap, and a rank-one reflection is the smallest published patch that stays compatible with the Mamba-3 scan.

### MIMO

SISO Mamba writes a rank-1 update per head per step (an outer product). MIMO writes a small matrix product instead. From the signal-processing side this is the ordinary jump from single-input single-output dynamics to multi-input multi-output. From the systems side it raises arithmetic intensity during decode: more FLOPs on the same state bytes, so the memory-bound state update stops leaving the GPU idle.

The paper’s measured trade:

- Decode FLOPs up to 4× versus Mamba-2 at fixed state size, with similar wall-clock decode latency.
- At the 1.5B scale, Mamba-3 SISO is +0.6 points of average downstream accuracy over the next best model, which was Gated DeltaNet. MIMO adds another 1.2, for +1.8 over Gated DeltaNet, +1.9 over Mamba-2, and +2.2 over a Transformer baseline.
- On 440M models trained to twice the Chinchilla count on FineWeb-Edu, with state dimension in {16, 32, 64, 128}, Mamba-3 at half the state size has better pretraining perplexity than the matched Mamba-2. MIMO at state size 64 matches Mamba-2 at state size 128. The paper treats state dimension as a decode-speed proxy, because the recurrent state dominates memory traffic, and presents that match as the same quality at half the latency. The half-latency figure is that proxy, not a separate wall-clock measurement of the pair.

The constructor in the repo README is the operational definition:

```python
Mamba3(
    d_model=dim,
    d_state=128,
    headdim=64,
    is_mimo=True,
    mimo_rank=4,
    chunk_size=16,   # 64 / mimo_rank in bf16
)
```

The comment there says the module is about 6 d_model² parameters. MIMO rank 4 is the knob that decides how much of a wide video latent can enter the state on a single frame without growing the state you have to carry at 30 fps.

## What the state is not

It is not a tape of the prime. It is a fixed matrix per head, decayed or rotated every frame, overwritten at low rank every frame. Capacity is “how many associations fit before they collide,” which MQAR and the needle-in-a-haystack numbers measure, not “how many frames fit.” Stuffed Mamba’s other finding belongs here too: a 370M Mamba-2, continued-pretrained, can reach near-perfect 5-digit passkey retrieval out to 256K context, and the context length of perfect retrieval grows exponentially with state size. So a small state can hold a few precise facts for a long time. It cannot hold a 60-frame 720p prime as pixels. The training target has to be those facts.

It is also not automatically a memory just because it is recurrent. Merrill et al. title the result “the illusion of state”: under finite depth the diagonal SSM does not simulate an RNN, despite the recurrence on the page. Gu et al. 2021 can simulate general recurrences only by spending depth that grows without a fixed bound. A fixed stack of Mamba-2 or Mamba-3 blocks will not become an RNN by being trained longer.
