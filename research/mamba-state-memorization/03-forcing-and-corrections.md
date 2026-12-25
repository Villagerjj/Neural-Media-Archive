# Training methods and correction systems

Nothing in this list adds a new memory cell. Each one either removes a path that can answer without h, writes h with a rule whose fixed point is a memory, or changes the target so the current frame is not enough.

## 1. Make the target depend on h

### Input gap after the prime

Prime on real latents so the write has something to store. Then, for K steps, replace the input latent with a learned blank token, or feed the last latent with its gradient stopped. Put the loss on a prediction that is a function of the prime and not of the blank: the frame K steps ahead, a spatially pooled copy of a prime frame, or a label that was visible only in the prime (which object left, what the phase of a cycle was).

K is a curriculum. Start at 1 so the product of α’s is short and the gradient reaches the write. Increase K only while the knockout gap in section 4 stays open. PredRNN’s reverse scheduled sampling is the published video version of a schedule, with the opposite end of the curriculum from the one this project wants. Wang et al. ([arXiv:2103.09504](https://arxiv.org/abs/2103.09504), section IV-D) define a probability ε_k of feeding the true frame during encoding, and 1 − ε_k of feeding the model’s own previous prediction. ε_k rises over training, from ε_s toward ε_e, with a linear, exponential, or sigmoid schedule. Early training is multi-step prediction with holes in the context. Late training relaxes back toward ordinary one-step encoding, because at test time the encoder does see real frames.

Their Moving MNIST ablation (Table VI, the two schedules for combining RSS with scheduled sampling) has the no-RSS PredRNN at MSE 57.3, and the better of the two RSS strategies (exponential, ε_s = 0.5, ε_e = 1.0) at 50.6. The headline PredRNN-V2 number, MSE 48.4 versus the conference PredRNN at 56.8, mixes RSS with the memory-decoupling loss, so it should not be read as an RSS-only gain. The mechanism statement does not depend on that mix. They write that the true frame is a more informative signal than the hidden state, and that this keeps the model out of the non-Markov structure of the history.

For the compressor, copy the early part of their schedule and refuse the late part. Deployment is a long free run plus a rare repair, not a one-step encoder sitting on ground truth. If ε goes to 1 and stays there, the last phase of training is exactly the phase that teaches the model to stop using h. Keep a floor: every batch contains rollout steps whose input is not the true latent.

Holes that match video, rather than a generic blank, teach a more useful write:

- occluder frames (a mask, a hand, a cutaway) over a region that was visible in the prime, with the loss on the hidden region
- objects that leave and re-enter
- a duplicated frame that has two different futures in two clips, so appearance cannot decide
- a cut, where the correct action is to clear h, followed by a shot where the correct action is to keep it

### State swap

Take two primes in the batch. After the prime, run clip A’s later inputs with clip B’s state. The target is the quantity that lives in B’s prime. A local function of A’s pixels gets the swap loss wrong on every step, so the bypass that was optimal for next-frame loss is now the wrong function. This is the method to use on steps where you still want to show real latents, for example while training the repair head, and you still want a gradient that punishes an unused state.

The swap is also the right eval, separate from training. Training on swaps and then only reporting next-frame PSNR will hide a regression back to the local solution.

### A linear readout, on a small code

Add a linear head on h_t that must reconstruct a code computed from a frame that is no longer in the input. Linear, not a deep probe. A deep probe can decode a trace the rest of the network never uses. A linear head forces the scan itself to keep the code in a readable subspace.

The code has to be small. The state of one layer is a fixed matrix. Supervising h to reconstruct a 720p frame, or even a full latent, exceeds that matrix and the gradient becomes “memory is impossible, ignore this term.” Pool the prime frame, or predict a quantity the future depends on: phase, scene id, the embedding of an object that exited.

## 2. Change the write so the state is a memory at the fixed point

Mamba’s write adds a new outer product and scales the whole matrix by α. The fixed point of that write is an exponentially weighted average of recent tokens. That is a smoother, not an addressable memory. Three published writes change the fixed point.

### Delta rule and Gated DeltaNet

The delta rule (Schlag, Irie, and Schmidhuber; made parallel by Yang et al., NeurIPS 2024, and explained in [Yang’s notes](https://sustcsonglin.github.io/blog/2024/deltanet-1/)) updates the state by the error of its own read:

```
v_old = S_{t-1} k_t
S_t   = S_{t-1} + β_t (v_t - v_old) k_t^T
```

which is the same as

```
S_t = S_{t-1} (I - β_t k_t k_t^T) + β_t v_t k_t^T
```

After the write, reading with k_t returns something closer to v_t, and keys orthogonal to k_t are untouched. That is the difference from an additive SSM write, which moves every stored association.

Gated DeltaNet (Yang, Kautz, Hatamizadeh, ICLR 2025, [arXiv:2412.06464](https://arxiv.org/abs/2412.06464)) multiplies the previous state by α_t first:

```
S_t = α_t S_{t-1} (I - β_t k_t k_t^T) + β_t v_t k_t^T
```

α → 0 clears the head on a cut. α → 1 reduces to the pure delta rule and edits one association. The paper’s section 3.2 case study is the evidence that both ends are used: pure delta retains a single fact better, the gate filters a haystack better, and the combination beats Mamba-2 on the tasks that need both. They also write the same update as the closed form of an online objective, and place Longhorn and DeltaNet as neighboring objectives (their comparison table in section 2). Mamba-2’s objective in that table is an inner product that accumulates; it does not regress the state toward “reading k returns v.”

Gated DeltaNet-2 (Hatamizadeh, Choi, Kautz, [arXiv:2605.22791](https://arxiv.org/abs/2605.22791)) splits the single β into a channel-wise erase gate on the key side and a channel-wise write gate on the value side. The repo README reports the retrieval consequence against Mamba-3 MIMO: on single-needle number retrieval at 4K the recurrent Gated DeltaNet-2 is at 93.0 where Mamba-3 MIMO is at 64.2, and on multi-key retrieval at 4K it is 37.8 versus 18.0. Those are README figures, so treat them as the authors’ reported comparison rather than a number re-derived here. The mechanism is the part to copy if Mamba-3’s scalar decay still drops markers during the gap curriculum: a write that can erase one subspace and commit another, instead of one α for the whole head.

Using this inside the video block means choosing k and v on purpose. A reasonable assignment for the repair loop: k is a learned query from the current latent, v is the latent (or the repair residual) you want to be able to read back later. The loss on a future blank-input step then has a path that reads k and gets v, which is the path MQAR trains in the language models.

### Longhorn

Liu, Wang, Wu, Feng, Stone, and Liu, “Longhorn: State Space Models are Amortized Online Learners,” ICLR 2025, [arXiv:2407.14207](https://arxiv.org/abs/2407.14207). They treat the design of the recurrence as the design of an online learning problem. The state update is the closed form of one step of that problem, not a parameterized gate that might learn to be the identity. Longhorn’s problem is online associative recall: the implicit step minimizes a distance to the previous state plus a regression penalty so that S_t k_t ≈ v_t. The paper reports matching Mamba’s validation perplexity with 1.8× less data and extrapolating to contexts 16× longer than training.

The useful piece for this project is the design rule, not a requirement to swap in Longhorn. If you want a guarantee that the state is a memory, write the update as the solution of “reading this key returns this value,” and let the video loss choose the keys and values. A free Δ does not have that fixed point. Longhorn also drops the separate forget gate; clearance has to come from the regression itself. For video, clearance on a cut is load-bearing, so the gated form is the closer match, and Longhorn is the argument that the update should be derived from the recall objective.

### Titans, for the repair decision

Behrouz, Zhong, and Mirrokni, “Titans: Learning to Memorize at Test Time,” [arXiv:2501.00663](https://arxiv.org/abs/2501.00663), and the Google writeup [Titans + MIRAS](https://research.google/blog/titans-miras-helping-ai-have-long-term-memory/). The long-term memory is a small network updated at test time. The write is a gradient step on that memory’s own prediction error, which they call surprise, with a momentum term that accumulates surprise and a weight decay that forgets. An input the memory already predicted has a small gradient and is not stored. An input that breaks the memory’s prediction is stored. They report the resulting models beating Mamba-2 and Gated DeltaNet at the same size on language modeling, and they show the same memory working on DNA and on time series, so the rule is not language-specific.

This is the same decision the repair tape is trying to make, moved inside the state. A surprise gate on the video model: if h already predicts the next latent within the quality band, write nothing and emit no repair. If it does not, write the residual into h with the delta update, and emit a repair only when the write still leaves the prediction outside the band. Training can use the memory loss Titans use (the state should predict the next latent before the update) as the signal that decides whether a write happens. The compressor’s bitrate is then the number of times the surprise stays high after the write, which is the quantity you wanted the state to drive down.

Titans is a heavier memory than a Mamba state (the memory has depth and a test-time gradient). At 9M parameters the thing to take is the surprise rule, not the deep memory module. The rule attaches to whatever state you already carry.

## 3. Match the state you train to the state you decode

### Scheduled sampling

Bengio, Vinyals, Jaitly, and Shazeer, 2015, [arXiv:1506.03099](https://arxiv.org/abs/1506.03099). Teacher forcing feeds the true previous token. Free run feeds the model’s output. The train/test gap makes the state at step t depend on an input distribution it never saw, and errors compound. Scheduled sampling flips a coin at each step and feeds the model’s own previous output with a probability that rises over training.

In this loop the prime stays teacher-forced. The coin flip applies on the rollout, which is the part that will run free at decode, with repairs as occasional true inputs. PredRNN applies ordinary scheduled sampling on the forecasting half and reverse scheduled sampling on the encoding half, and finds the two schedules should not be wild opposites of each other early in training (their strategy 2, where encoder and forecaster see true frames at similar rates early, is the better of the two).

### Professor forcing

Lamb, Goyal, Zhang, Zhang, Courville, and Bengio, NeurIPS 2016, [arXiv:1610.09038](https://arxiv.org/abs/1610.09038). Scheduled sampling mixes inputs. It does not constrain the hidden state. Professor forcing runs the same RNN twice, once teacher-forced and once free-running, and trains a discriminator to tell the two hidden-state trajectories apart. The RNN is trained to model the data and to make those trajectories indistinguishable. They show the two clouds of hidden states diverging in a t-SNE under teacher forcing, and coinciding once the adversarial term is on. The empirical effect they report is a regularizer: better test likelihood on character-level Penn Treebank and sequential MNIST, and samples that hold up further past the training horizon.

For the Mamba loop the discriminator sees the SSM state (and the output latent), not every intermediate activation. One trajectory is the prime-plus-rollout with real latents. The other is the prime with real latents and the rollout with the model’s own latents. The adversarial term is what keeps h from meaning one thing in training and another thing on the phone, which is the failure you get if the prime is always teacher-forced and the rollout is always free.

### Do not detach, do not reset

The chunked scan in Mamba-2 and Mamba-3 is equivalent to the recurrence only when each chunk receives the previous chunk’s final state. A shot has to be one state lifetime: h starts at 0 on the first prime frame of a shot, and every later chunk of that shot, including the first rollout chunk, receives the running state. Detaching h every 10 frames to save memory reintroduces the window the Mamba upgrade was supposed to remove. If memory is the constraint, checkpoint the scan or truncate BPTT at a horizon longer than the gap curriculum, not at 10.

Gradient scale is the product of α along the path. Initializing Δ so that α starts near 1, and only lengthening the gap while the knockout margin holds, is what keeps that product from vanishing before the write is learned. Once a head’s Δ is large, lengthening the gap does nothing to that head.

## 4. The certificate

Run the live state and a stopped-gradient copy with h set to zero.

```
gap = L(y | h = 0).detach() - L(y | h)
L   = L(y | h) + λ * relu(m - gap)
```

Detaching the dead pass matters. If the dead loss is live, the optimizer can inflate it by making the block explode whenever h is zero, which satisfies the hinge without storing anything. Detached, the only legal way through the hinge is to make the live loss smaller than the dead loss by m. And that is only possible when the task is easier with h than without it. On a pure next-frame loss the two losses stay locked together, the hinge stays open, and you have a dashboard that says the state is unused. That dashboard is the point.

Log three numbers on held-out shots, in this order: live rollout loss, zero-state loss, swapped-state loss. The model is using its state when the first stays below the second by m, and when the swapped rollout moves toward the clip the state came from.

## 5. The repair, as a state update

The tape in `idea-v2.txt` stores a repair when the decoded frame leaves the band, then feeds the repaired latent back as the next input. Fed back as an input, the repair enters h only through the ordinary write γ B x, multiplied by whatever Δ the head has learned. If the head has learned a large Δ, the repair updates the output and not the belief, and the next frame needs the same repair.

Write the repair as a value in the delta update instead.

```
k     = query(z_t)                  # from the latent that failed
v     = z_t + repair                # the corrected latent
S     = α S (I - β k k^T) + β v k^T
```

One stored repair then changes what the state returns for that query on later frames. The tape gets shorter because the second, third, and fourth occurrence of the same failure are answered by the read. This is also the point where a Hopfield of repair prototypes, which the notes suggest, plugs in without fighting the SSM: the prototype blend is v, and the state stores the blend under k. The Hopfield does not have to be a second recurrent memory. It is the codebook the write draws from.

Titans’ surprise signal is a reasonable gate on β. If the state already reads back a latent inside the band, β stays near 0 and no repair is emitted. If the read misses, β rises, the residual is written, and a repair is emitted only if the band is still missed after the write. The training loss for that gate is the band error after a forced silent rollout, plus a rate penalty on the emitted repairs. A model that uses h reduces the rate term. A model that ignores h pays it on every hard frame.

## 6. Diagnostics the cross-check added

These do not replace the gap or the swap. They say which knob moved in a trained model, and one of them is a regularizer against irreversible erasure. Each one has a limit, listed with it. Details and citations are in [05-verified-addenda.md](05-verified-addenda.md).

**Zero `D` before you trust a knockout.** `D` is initialized to ones and added after the state contraction. A knockout of `h` leaves `D · x` in the output. The gap then measures the skip, not the state.

**Clear the conv cache in the same knockout.** Width 4. A token subtracted out of the selective state is still in the buffer for three steps. Mamba-2.8B still named that token. The dead pass has to zero `h` and the conv buffer, or the gap understates dependence on `h`.

**Freezing the write is a different test from freezing Δ.** On Mamba-1, freezing `B` at its corpus mean removed most of a measured “migrating band” in the state spectrum (median gap 0.70 to 0.96). Freezing `C` moved it to 0.84. Freezing `Δ`, the scalar usually described as the persist-versus-current switch, left the curve at 0.72. That intervention is about which selective parameter moves mode energy, on contexts up to 1024, not a proof that video models forget through `B` rather than through `Δ`. The recurrence still multiplies `h` by `exp(Δ A)`. Both knobs stay in the protocol: initialize `Δ` small so the product of decays can carry a gradient, and put the recall loss on a write that has to land in `B`.

**A dissipativity penalty can stop a direction from becoming unreadable.** Under one quadratic storage certificate for every value of the gate, a state direction whose energy has hit zero cannot be made observable again by any later selection. A sampled linear-matrix-inequality penalty cut those violations by about 92% on all 28 dataset–horizon pairs in that paper, at under 0.018% clean-MSE cost. The certificate is an assumption, not a property of every trained Mamba, and the paper does not report a gain on a long-range task. Use it as a guard against the trap where a head decays a subspace and then cannot get it back. It will not create a reason to store the prime.

## 7. What not to add

A second full-frame memory bank that the loss can lean on. The state will go unused for the same reason it goes unused next to a local convolution.

A deep probe trained to decode the past from h, with no gradient into the scan, reported as “the information is in the state.” A probe can read a trace the block does not use for prediction. The readout in section 1 is linear and the prediction loss depends on it.

Annealing the gap, the swap, and the free-run floor to zero in the last phase of training. That phase is where PredRNN intentionally returns the encoder to one-step prediction, and it is the phase in which a compressor would give the memory back.

Judging success by teacher-forced PSNR. The loop that spends the repair budget is the free run. The number that decides whether h is doing that work is the knockout gap on the free run.
