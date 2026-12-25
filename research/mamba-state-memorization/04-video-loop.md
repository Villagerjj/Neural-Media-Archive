# Protocol for the 60-frame prime and the repair loop

This applies the mechanisms in the other notes to the loop in `idea-v2.txt`. The block is Mamba-3 MIMO with the RoPE state update left on, the `D` skip fixed at zero, and the external short convolution left off. The state is carried from the first prime frame to the last rollout frame of a shot. The query that is supposed to use the prime sits in a later scan chunk than the prime, because the intra-chunk term is computed as if that chunk’s state started at zero. Repairs, when they fire, are delta-writes into that state, not only patches on the decoded frame.

The parameter budget in the notes is about 9M. The official Mamba-3 module is roughly 6 d_model² parameters, so a single wide block at that budget has d_model near 1200, and a stack of blocks is narrower. Either way the recurrent state is one fixed matrix per head per layer. Plan on it holding a handful of codes about the shot (phase, scene, objects that are offscreen), not the prime as pixels. The prime’s job is to write those codes. The rollout’s job is to keep them and use them.

## Batch structure

Every training sequence is one shot, long enough that the state cannot store every frame. Stuffed Mamba’s linear threshold is the reason: if every sequence fits in the state, the decay never learns to clear, and the first real cut on the phone collides with the prime.

Each sequence is split into three regions.

1. **Prime, 60 real latents.** Teacher-forced. h starts at 0. Gradients flow through the prime. This is the only region that is allowed to see a long run of ground truth, because deployment primes the same way.
2. **Gap, K frames.** Input is a blank latent, or the last prime latent with stopped gradient. The loss is on a small code from the prime plus the frame K steps ahead. K starts at 1 and rises. A floor K_min stays in the mix for the whole run.
3. **Rollout, the rest of the shot.** Input is the model’s own previous latent with probability p, and the true latent otherwise. p rises over training and floors at something well above 0 (PredRNN’s better schedule kept the encoder and the forecaster on similar rates early; the floor is the part their test-time encoder does not need and this decoder does). A repair head may fire here. When it does not fire, the loss is the frame error. When it fires, the rate term charges for the repair and the corrected latent is both the next input and the value of a delta write.

Cuts inside a sequence are labeled, even crudely. On a cut the target for α is “clear,” and the following frames are a new prime or a new shot. Without that label the forgetting bug and the retention bug pull on the same scalar.

## Losses

On gap and silent-rollout frames:

```
L_pred = prediction loss against the real frame
L_code = || W h_t - code(prime) ||^2        # W linear, code small
gap    = L_pred(h = 0).detach() - L_pred
L_mem  = L_pred + L_code + λ * relu(m - gap)
```

On a random subset of batches, replace L_pred’s target using the state swap from [03-forcing-and-corrections.md](03-forcing-and-corrections.md): inputs from clip A, state from clip B, target from B. One subset is enough. The swap is there so a batch that happens to be Markov still has a term that is not.

On rollout frames, add professor forcing. A small discriminator sees the sequence of h and of output latents and classifies teacher-forced versus free-run. The block is trained so those two sequences of states cannot be told apart. Lamb et al. ([arXiv:1610.09038](https://arxiv.org/abs/1610.09038)) use this as a regularizer on the dynamics. Here it is the constraint that the prime-time state and the free-run state are the same object.

On repair frames:

```
L_rate = bits(repair)
# and the write
S <- α S (I - β k k^T) + β (z + repair) k^T
```

β is high only when the read from S misses the band (the surprise gate). A repair that the state could already have produced is pure rate and should go to zero. The silent rollout, repair head clamped off for K_min frames, is what makes “the state could have produced it” a differentiable statement.

## What is carried at runtime

Encode and decode both:

- run the 60-frame prime with the stored (or original) latents, discard the predictions, keep h
- step with h and the previous latent
- when the tape says so, apply the repair as a delta write and as the next latent
- never re-zero h mid-shot

The VAE bypass in the notes (feed the predicted latent straight back, skip the encoder when the frame is inside the band) is compatible with this. The encoder is not the memory. Re-encoding a good frame and feeding it as the next input is another copy of the “current latent is sufficient” shortcut. Skipping the encoder on good frames is the right call. The state has to survive that skip, which is why the gap region trains exactly that situation: no new information from the encoder, prediction still required.

## Eval, before any checkpoint is trusted

On held-out shots, after the prime:

| condition | what you feed | what should happen if h is the memory |
| --- | --- | --- |
| live | free-run latents, repair off, for K_min frames | frame error stays inside the band on easy motion |
| zero state | the same inputs, h = 0, conv cache cleared, D = 0 | frame error jumps by at least m |
| swapped state | clip A’s inputs, clip B’s h | the prediction moves toward B, not toward A |
| cut | a shot boundary | α collapses and the post-cut frames do not replay the previous shot |
| stuffed check | a shot longer than any training shot | error grows because of forgetting, not because h was zero the whole time |

Teacher-forced PSNR can stay in the log. It is not the gate.

If the zero-state row matches the live row, the block is a one-frame predictor and the repair tape will be dense. Lengthening training will not fix it while the gap floor is zero. If the swapped row ignores the donor state, the write is not addressable: move that head from a scalar Mamba decay to the gated delta write, and keep the Mamba-3 rotation and MIMO rank. If phase-like patterns (blinks, cycles) fail while the swap works, the RoPE update is off or Δ is large enough to shrink the rotation to nothing. If identity swaps after occlusion fail while parity-style tests pass, that is the diagonal-SSM limit, and the rank-one reflection of Fujii and Yamakita ([arXiv:2609.28273](https://arxiv.org/abs/2609.28273)) is the patch that stays inside the Mamba-3 scan.

## A small synthetic task in the same batch

MQAR, or a selective copy of a few latent codes across a blank gap, mixed in at a low rate. Mamba-2’s Figure 8 is the evidence that this task is solved by the state and that N matters. It is also cheap compared with video. The point of mixing it is to keep a gradient on the write even on video batches where every frame is predictable from the previous one. The video losses above are the ones that align that write with pixels. The synthetic task is the one that keeps the write from being pruned in the meantime.

## Order to turn the pieces on

1. Mamba-3 MIMO, RoPE on, `D` fixed at 0, external conv off, state carried across the whole shot, query in a later chunk than the prime. Train the prime and a one-step rollout. Confirm the loop runs and the knockout gap is ~0. That zero is the baseline, not a bug in the metric.
2. Add the gap with K = 1 and the linear code loss. The gap should open. If it does not, Δ is already large or the code is too big for the state.
3. Raise K. Stop raising it when the gap shrinks, and set the floor there.
4. Turn on scheduled sampling and professor forcing on the rollout.
5. Turn on the repair head with the delta write and the rate penalty. The tape length on a held-out free run is the number that should fall as the gap stays open.
6. Only if identity-after-occlusion is part of the target, add the rank-one reflection. Only if marker recall still dies while the gap is open, replace that head’s scalar decay with the gated delta write.

Stopping at step 1 and training for a long time is how you get a strong one-frame predictor with an expensive unused state.
