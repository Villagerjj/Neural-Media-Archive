# Forcing Mamba-2 and Mamba-3 to use their state

Research notes for the video predictor in `idea-v2.txt`: a Mamba-3 block primed on 60 real latents, then rolled forward, with a repair written only when the prediction leaves the quality band. The aim of that loop is a long stretch of frames whose only memory is the recurrent state. These notes are about how to make that happen, instead of the block quietly becoming a one-frame predictor.

The papers do not contain a loss that creates memory by itself. They do contain a sharp split between three facts.

1. The state is real and small. Mamba-2 carries a fixed matrix per head and decays the whole head by one scalar. Mamba-3 keeps that structure, replaces the decay step with a trapezoidal rule, rotates the state with a data-dependent RoPE, and can write a thicker update per frame (MIMO). The state does not grow with time.
2. A selective SSM often stores nothing useful. If the current input already predicts the target, the learned step size Δ grows, the state is multiplied by a small α, and the current token dominates. On a pass-key recall task this is measurable: Mamba-2 falls from 99.2% at 1K tokens to 30.4% at 8K, while a delta-rule memory without that decay stays near 99% ([Yang, Kautz, and Hatamizadeh, ICLR 2025](https://arxiv.org/abs/2412.06464)).
3. Real, non-negative decays cannot represent some kinds of memory at all. Parity and other flip-style counters need the state to rotate. Mamba-3’s complex update is the fix for that class, and the paper shows Mamba-2 and Mamba-3 without RoPE sitting at chance on those arithmetic tasks ([Lahoti et al., ICLR 2026](https://arxiv.org/abs/2603.15569)). Permutation-style memory (which object is which after an occlusion) is a harder class. Diagonal SSMs, including complex diagonal ones, are still limited there ([Merrill, Petty, and Sabharwal, ICML 2024](https://arxiv.org/abs/2404.08819); [Shakerinava et al. 2026](https://arxiv.org/abs/2603.01959)).

## What actually forces the state to be used

A next-frame loss on a stream of real latents does not. The previous latent is usually a sufficient statistic for the next one, so the optimum ignores `h`. PredRNN states this directly for video RNNs: during encoding, the true frame is a stronger signal than the hidden state, and the model never has to learn non-Markov dynamics ([Wang et al., TPAMI 2022](https://arxiv.org/abs/2103.09504)).

The condition that makes state use necessary is: the target still depends on the past after the current input has been stripped of that information. Then any successful model has stored the information in whatever persistent buffer it has. In this architecture that buffer is `h`. Two training moves create that condition, and one measurement checks it.

**Gap the input.** After the 60-frame prime, replace the next `K` latents with a learned blank (or hold the last latent and stop its gradient) and still demand a future frame, a downsampled prime frame, or a label that existed only in the prime. Grow `K` on a curriculum. Do not anneal `K` to zero at the end of training. PredRNN’s reverse scheduled sampling is this idea with a specific schedule: early in training the encoder is fed its own predictions so it cannot lean on the previous ground-truth frame; the probability of seeing the true frame rises over training ([Wang et al.](https://arxiv.org/abs/2103.09504)). For a compressor that must keep working with the state at deployment, keep a floor on `K` in every batch. If the floor goes away, the late optimizer is rewarded for forgetting.

**Swap the state.** Run two clips. After both primes, continue clip A’s inputs with clip B’s state and demand whatever target is carried by B (the identity of B’s prime, or B’s future under blank inputs). A function of the current frame alone gets this wrong. This is the cleanest correction when you do not want to destroy the input on every step.

**Certificate, not a substitute.** With the state zeroed, the same forward pass must get worse by a margin:

```
L = L(y | h) + λ * relu(m - (L(y | h = 0).detach() - L(y | h)))
```

The zero-state pass is detached. If a bypass still solves the task, `L(y | h)` and `L(y | h = 0)` stay equal and the hinge cannot be satisfied. That is the test failing, which is what you want to see. The hinge does not invent a reason to use `h`. The gap or the swap does. Log the gap on every eval: prime, then score the rollout with the real state, a zero state, and a swapped state. Ship only when quality follows the state.

## What to change in the block

Keep Mamba-3, and use the MIMO variant. The public block is `Mamba3(d_model, d_state, headdim, is_mimo=True, mimo_rank, chunk_size)` in [state-spaces/mamba](https://github.com/state-spaces/mamba). MIMO writes a matrix into the state each step instead of a rank-1 outer product, which is the difference between squirting one direction of a video latent in per frame and squirting several, at the same state size and about the same decode latency. At 1.5B, MIMO added 1.2 points of downstream accuracy on top of the SISO Mamba-3 gain, and a MIMO state of 64 matched Mamba-2’s perplexity at state 64’s double ([Lahoti et al.](https://arxiv.org/abs/2603.15569)).

Leave the complex / RoPE update on. It is what lets the state track phase: a periodic motion, a blink counter, a light that toggles. The rotation sits on top of the decay, so the magnitude can stay near 1 while the phase moves. A pure decay cannot do that; Grazzi et al. 2024, as cited by the Mamba-3 paper, show that real non-negative eigenvalues cannot implement the 2-D rotation that solves parity.

Zero the `D` skip. The Mamba-2 recurrence on the page is `y_t = C_t^T h_t`. The released module then adds a per-head `D`, initialized to ones, after the `C` contraction. `D · x` never reads `h` and never writes it ([mamba2.py](https://github.com/state-spaces/mamba/blob/main/mamba_ssm/modules/mamba2.py)). That is the instantaneous bypass. Leave it at its default and a head can ignore its state on every frame.

Drop the external short convolution for a different reason. It is a preprocessor of the SSM input, not a second output path around `h`. With `B`/`C` biases and the trapezoidal term, Mamba-3’s test perplexity is 15.72 without that convolution and 15.85 with it (440M, Chinchilla token budget; [Lahoti et al.](https://arxiv.org/abs/2603.15569)). It still matters for ablations: width 4, so a token remains in the conv buffer for three more positions after you subtract its contribution from the SSM state. Editing or zeroing `h` does not remove it, and Mamba-2.8B could still name the subtracted token ([Locating and Editing Factual Associations in Mamba](https://arxiv.org/abs/2404.03646)). A knockout that leaves the conv cache live will overstate how much the model knows from `h`.

One more path never sees the state from earlier chunks. Chunked SSD builds each chunk’s intra-chunk output as if that chunk started at `h = 0`. Only a separate off-diagonal term uses the state passed in from before. The fact you care about has to land in an earlier chunk than the query, and the trainer has to pass that state. A prime and a query inside one chunk can be solved with the incoming state unused.

If recall of a specific past latent still fails after the above, change the write rule, not the loss. Mamba’s update adds the new token and multiplies everything already stored by the same α. The delta rule instead reads what the state currently returns for this key and writes only the error:

```
S_t = α_t * S_{t-1} * (I - β_t * k_t k_t^T) + β_t * v_t k_t^T
```

α near 0 clears the head. α near 1 edits one association and leaves the others. That is Gated DeltaNet ([Yang et al.](https://arxiv.org/abs/2412.06464)). On a haystack of real text, the gate is what prevents old junk from colliding with the fact you meant to keep; on a clean pass-key, the ungated delta rule remembers longer than Mamba-2. Video needs both behaviors: clear on a cut, edit on a repair. A later split of the erase gate from the write gate (Gated DeltaNet-2, [arXiv:2605.22791](https://arxiv.org/abs/2605.22791)) is the same idea with per-channel erase and write.

## What to change in the training loop

Match training to the decode loop. The decode path feeds the model’s own latents back, and it primes on 60 real frames. Teacher-forced one-step loss trains a different dynamical system than that loop. Scheduled sampling (Bengio et al., 2015, [arXiv:1506.03099](https://arxiv.org/abs/1506.03099)) replaces some inputs with the model’s own output. Professor forcing (Lamb et al., NeurIPS 2016, [arXiv:1610.09038](https://arxiv.org/abs/1610.09038)) adds a discriminator on the hidden-state trajectory so the state evolves the same way under teacher forcing and under free run. Use both. The prime always sees real latents. The rollout sees a mixture, with the mixture shifting toward free run, and a residual floor of free-run steps that never disappears.

Carry `h` from the prime into the rollout and across chunk boundaries of the same shot. Mamba-2 and Mamba-3 train with a chunked parallel scan. The chunk algorithm is only equivalent to the recurrence if the chunk’s incoming state is the previous chunk’s outgoing state. A trainer that zeros `h` at every window of 10 or 60 frames has defined the memory horizon to be that window. The 10-frame window in `idea.txt` is exactly this bug if the state is detached there.

Initialize Δ small and grow the gap before you let Δ get large. The gradient of a loss at time `T` with respect to an input at time 0 is scaled by the product of the α’s in between. Once the model has learned a large Δ, that product is ~0 and the optimizer cannot recover the memory it erased. Mamba-3 states the local effect: a larger Δ forgets faster and up-weights the current token. Short-gap training while Δ is still small is how the product stays alive long enough to be learned.

Put the repair rate in the loss. If the only loss is next-frame error and a repair is free, the model is a one-step predictor and the repair tape holds the memory. Roll out `K` steps with the repair head clamped off, and penalize the head for turning on. When a repair does fire, write it into `h` with a delta update (the correction is `v`, the current query is `k`), then feed the corrected latent onward. A repair that only patches the decoded frame fixes one frame. The next frame repeats the same error, and the tape fills up.

Do not ask `h` to reconstruct 60 frames of pixels. A phone-scale network (the 9M-parameter budget in the notes) has a recurrent state on the order of one low-resolution latent per layer, not a tape of the prime. Supervise a small code that the future actually depends on and that the current frame does not contain: motion phase, scene identity, an object that left the frame. Full-frame readout from `h` fails by capacity and teaches the model that memory is hopeless.

## Two failure modes that look like success

**The state is stuffed.** If training sequences are shorter than the state can hold, Mamba-2 never learns to forget, old tokens collide, and accuracy dies past the training length. The training length at which forgetting appears scales linearly with state size ([Wang, 2024](https://arxiv.org/abs/2410.07145)). A video model that is only ever trained on 60-frame primes will not know how to clear itself on a cut. Include cuts, and let α go to 0 there. Include shots longer than the state can store verbatim, so forgetting has a gradient.

**Local attention is added “so frames look sharp.”** Po et al. found that a plain Mamba scan is bad at precise local retrieval and put a frame-wise local attention block after every scan ([arXiv:2505.20171](https://arxiv.org/abs/2505.20171)). That is the right fix for sharpness inside a frame and the wrong fix for long memory: the local window becomes the new bypass. If a spatial mixer is added, restrict it to the current frame. Temporal memory stays in the SSM state, and the knockout test is how you know the restriction held.

## How these notes are organized

- [01-how-the-state-works.md](01-how-the-state-works.md) — Mamba-2 SSD and Mamba-3’s three changes, with the recurrences.
- [02-why-training-ignores-it.md](02-why-training-ignores-it.md) — the bypasses, the expressivity limits, and the video-specific version of the problem.
- [03-forcing-and-corrections.md](03-forcing-and-corrections.md) — losses, curricula, delta / Longhorn / Titans writes, and the repair update.
- [04-video-loop.md](04-video-loop.md) — a concrete protocol for the 60-frame prime and the repair tape.
- [05-verified-addenda.md](05-verified-addenda.md) — what an independent source check added or corrected: the `D` skip, the chunk-diagonal path, the recall bit lower bound, the arithmetic table, and three diagnostics.
