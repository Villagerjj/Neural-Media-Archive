# What the source check added

An independent pass re-opened the Mamba-2 and Mamba-3 papers and the reference module, then checked a second set of papers on knockout, recall capacity, and state readout. It was partial: several candidate claims were dropped before verification, and it did not re-derive the delta rule, Longhorn, Titans, or the video curricula. Those stay in [03-forcing-and-corrections.md](03-forcing-and-corrections.md), from the papers named there. This file is only the claims that survived the check and that change the earlier notes.

The corrections already applied in the other files:

- `D` is a real output skip. The paper’s readout is `y_t = C_t^T h_t`. [mamba2.py](https://github.com/state-spaces/mamba/blob/main/mamba_ssm/modules/mamba2.py) adds a per-head `D`, initialized to ones, after the `C` contraction. The state update is the decay times `h` plus the `B` term. `D · x` neither reads nor writes `h`.
- The short convolution is a preprocessor, not an output path around `h`. Width 4, and convolution of the concatenated `x`, `B`, and `C`, are defaults of the reference module. The paper’s block equation writes the convolution on `x`. The inference cache stores that buffer separately from the SSM state, whose shape is (batch, heads, head dimension, state dimension).
- Chunked SSD computes the intra-chunk term as if the chunk started at zero. Only the off-diagonal term reads the state passed from earlier chunks. The reference path sums the two and uses a zero initial state when none is given.

## Mamba-3 numbers that were only summarized before

Exponential-Euler, identified with Mamba-1/2, is `h_t = exp(Δ_t A_t) h_{t-1} + Δ_t B_t x_t`. The trapezoidal update adds the `(1-λ_t)` term on `x_{t-1}` and returns to Mamba-2 at `λ_t = 1`. The extra term is a data-dependent width-2 convolution on the state input, inside the recurrence. The `O(Δ_t^3)` local error needs `λ_t = 1/2 + O(Δ_t)`. The paper does not enforce that, because unconstrained `λ_t` trained better.

A complex state of size `N/2` matches a real state of size `N` whose transition is a scalar decay times a block-diagonal of `2×2` data-dependent rotations, applied to `B` and `C` rather than by complex arithmetic. The same rotary form covers the trapezoidal recurrence.

SISO writes an outer product `Δ_t B_t x_t^T` into a state in `R^{N×P}`. MIMO lifts `B` and `x` by a rank `R`, with `B_t ∈ R^{N×R}` and `x_t ∈ R^{P×R}`, and the write is a matrix multiply. Experiments use `R = 4`. Decode FLOPs rise by up to 4× at fixed state size. Wall-clock decode latency stays similar because the extra work sits in the memory-bound state update.

On 440M models trained to twice the Chinchilla count on FineWeb-Edu, state dimension in {16, 32, 64, 128}, Mamba-3 at half the state size has better pretraining perplexity than the matched Mamba-2. MIMO at state 64 matches Mamba-2 at state 128. “Half the latency” is the authors’ reading of state dimension as a decode-speed proxy. It is not a separate wall-clock number for that pair. Per-size plot points were not in the HTML text, so the comparison is the paper’s prose.

Short-convolution ablation, same 440M scale, Chinchilla token budget, test perplexity:

| variant | perplexity |
| --- | ---: |
| no `B`/`C` bias, no trapezoidal term | 16.68 |
| trapezoidal term, no bias | 16.49 |
| Mamba-3 | 15.72 |
| Mamba-3 plus the short convolution | 15.85 |

The row label “− trap” is read here as falling back to exponential-Euler. The table does not spell that out.

State tracking, scaled accuracy:

| model | parity | no brackets | with brackets |
| --- | ---: | ---: | ---: |
| Mamba-3 | 100.00 | 98.51 | 87.75 |
| Mamba-3, standard RoPE | 1.56 | 20.70 | 2.62 |
| Mamba-3, no RoPE | 2.27 | 1.49 | 0.72 |
| Mamba-2 | 0.90 | 47.81 | 0.88 |
| Gated delta, gates in [-1, 1] | 100.00 | 99.25 | 93.50 |

Standard RoPE is the data-independent one. The rotational model and the gated-delta model with a gate that can be negative are the runs that learn the tasks.

Mamba-2 shapes, from the SSD paper: one scalar decay per head and time, so `A` is `(T, H)`, while `B` and `C` are `(T, H, N)`. The same `(A, B, C)` is broadcast across a head dimension `P`. The expanded state is an `(N, P)` tensor per head. `N` and `P` stay near 64 or 128 as width grows. One reported setting is `N = P = 64`. The effective state of this scalar-identity selective SSM is `ND`. SSD is described as allowing recurrent states about eight times Mamba-1’s or larger.

## Recall capacity

Zoology ([arXiv:2312.04927](https://arxiv.org/abs/2312.04927)) defines multi-query associative recall as a demand, at every query index, for the token that followed an earlier copy of the query. On vocabulary 8192 and lengths 64–512, two-layer attention is perfect at model dimension 64. Two-layer gated convolutions stay at or below accuracy 0.9 unless the dimension is at least the sequence length. Their parameter bound for a data-independent BaseConv solution is `Õ(N log c)` parameters, an existence result, not a proved `Ω(N)` width lower bound. The `d ≥ N` cutoff is the two-layer empirical claim. Their `Ω(N)`-bit statement, via the index problem, is for single-query associative recall when a `d×d` state has `d ≤ √N`. The surrounding prose sometimes attaches it to multi-query recall. The corollary is the single-query case.

The matching lower and upper bound for Mamba is [arXiv:2609.07681](https://arxiv.org/abs/2609.07681). A fixed state of `S` scalars at `b` bits cannot recall `N_f` facts over vocabulary `V` with probability greater than `1-δ` unless

```
bS ≥ (1-δ) N_f log2(V/2) - 1
```

For one Mamba layer, `ND = Ω(N_f log V)`. Across `Λ` layers, `Λ ND`. With expansion 2 the state has `S = 2ND` entries. Selectivity does not remove it. A single-layer simplified Mamba achieves high-probability multi-query recall once `ND = O(N_f log V)`, expansion 2, convolution width 2, `L = 4 N_f`. Exact recall of every context uses a non-compressive model with `N = D = V`. The high-probability form they also state is `ND = Ω(N_f log(V/δ))`. On grids of `D` and `N`, accuracy goes from failure to near-perfect as both grow, multi-query recall is harder than single recall at the same size, and the checks run to vocabulary 50K and length 4K.

For the video loop this is the budget on the code, not on pixels. `N_f` is the number of distinct facts the prime must still answer after the gap. `V` is the size of the codebook those facts are drawn from. A linear head that asks `h` for a whole latent is asking for a `V` this state will not have.

## Diagnostics, with the limits the check recorded

**Channel knockout** ([arXiv:2505.24244](https://arxiv.org/abs/2505.24244)). Channels are split by the L1 norm of the decay. The slowest third are treated as context-dependent, the fastest third as context-independent, because a decay near zero loses memory and concentrates on local information. Knocking out only the context-dependent subject-to-last connections matches full knockout. Knocking out the context-independent third has little or no effect. The authors call the split correlational. It does not show that the model reads history from the state rather than from the current token. Separately, blocking the last token’s flow into itself over the final nine layers of Mamba-1 drives correct-token probability to nearly 1 regardless of the starting likelihood.

**State edits do not isolate a token** ([arXiv:2404.03646](https://arxiv.org/abs/2404.03646)). Subtracting one past token’s selective-SSM contribution from a later state leaves that token in the width-4 convolution for the next three positions. The SiLU after the convolution makes an exact correction hard. Mamba-2.8B could still refer to the subtracted token on copy and factual-recall tasks. A video knockout has to clear the conv cache in the same pass that zeros `h`.

**Freezing selective maps** ([arXiv:2607.11796](https://arxiv.org/abs/2607.11796)). Freezing each selective signal at its corpus mean, on Mamba-1’s migrating-band measurement: freezing `B` lifts the median gap from 0.70 to 0.96 and removes most of the migration. Freezing `C` lifts it to 0.84. Freezing `Δ` overlays the original curve at 0.72. The paper’s downstream evaluation stops at 1024 tokens. This is which parameter moves mode energy, not a direct test that the layer ignores `h_{t-1}` in favor of `x_t`.

**Dissipativity penalty** ([arXiv:2505.11602](https://arxiv.org/abs/2505.11602)). A sampled block linear-matrix-inequality on the selective scan, used as a training penalty. Under one quadratic storage certificate for every selection, a state direction that has become energy-less cannot be made observable again by a later gate. The penalty cuts Mamba-core violations by roughly 92% on all 28 dataset–horizon pairs, at a clean-MSE cost under 0.018%. The certificate is a sufficient lens, not a claim about every trained Mamba, and the paper does not report a long-range accuracy gain. It is a guard against irreversible erasure. It is not a force that makes the prime get stored.

**Reading the past back out of the final state** ([arXiv:2512.15653](https://arxiv.org/abs/2512.15653)). A decoder initialized from a frozen encoder’s final SSM state and its convolution state:

| measurement | value |
| --- | ---: |
| ROUGE F1, Mamba-130M, length 4 | 98.6 |
| ROUGE F1, Mamba-130M, length 256 | 66.6 |
| F1 at length 256, natural text | 66.5 |
| F1 at length 256, random numeric sequences | 0.5 |
| DM Mathematics F1, length 4 | 99.9 |
| DM Mathematics F1, length 256 | 41.6 |
| CoNLL number omission, 130M / 1.4B | 50.8% / 22.7% |
| CoNLL organization omission, 130M / 1.4B | 35.8% / 12.3% |

Short natural text comes back. A long past, and anything that looks like a random code, does not. The decoder sees both the SSM state and the conv state, and decoder errors can themselves omit tokens, so these rates are not a pure test that `h` lacks the token. They are still the right shape of failure for a readout head aimed at a 60-frame prime.

## What this pass did not verify

No claim that survived the check specifies a delta-rule write, Longhorn’s update, Titans’ surprise memory, masked or black frames, disocclusion, scheduled sampling, reverse scheduled sampling, PredRNN’s memory decoupling, or professor forcing. Those notes were taken from the papers themselves and were not part of this pass. One correction from the pass is worth keeping next to PredRNN: reverse scheduled sampling hides a frame by substituting the model’s own prediction. It does not insert a black frame. Memory decoupling regularizes two memory cells. It does not remove the current-frame input. The black-frame gap in [04-video-loop.md](04-video-loop.md) is a stricter hole than RSS, chosen so the current latent stops being a sufficient statistic. RSS is the citation for the curriculum shape, not for the hole.
