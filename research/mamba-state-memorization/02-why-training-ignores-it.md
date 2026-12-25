# Why a video model can ignore the state and still train

The failure mode for this project is specific. The loop in `idea-v2.txt` feeds the previous latent in at every step. For a large fraction of natural video the next latent is a smooth function of the previous one. A stateless map `z_t -> z_{t+1}` gets a low next-frame loss. The SSM state is then a degree of freedom the optimizer can set to “do nothing,” and the selective step size is a direct switch for that.

## The switch is Δ

Mamba-3, section 2, on the discrete step used by Mamba-1 and Mamba-2: Δ multiplies the write of the current token and, through α = exp(Δ A), multiplies the entire previous state. One learned scalar per head. When the current latent predicts the target, the gradient on Δ points toward forgetting. After that, the gradient of any later loss with respect to earlier inputs is the product of those α’s. A head that has learned to forget receives ~0 gradient from the far future, so it stays forgetful. This is a trap, not a steady state you can fine-tune out of. The curriculum has to demand memory while Δ is still small.

The same scalar is also why “just make the state bigger” is an incomplete answer. Extra columns in the state matrix add capacity. They do not stop the head from multiplying all of those columns by a small α on every frame. Mamba-2’s own MQAR plot shows capacity mattering when the task forces storage. A next-frame video loss does not force storage, at any N.

## Measured forgetting, and the opposite bug

Yang, Kautz, and Hatamizadeh, “Gated Delta Networks,” ICLR 2025, [arXiv:2412.06464](https://arxiv.org/abs/2412.06464), compare 1.3B models on RULER’s single-needle tasks. The numbers are their Table 2.

Pass-key retrieval, where the model only has to keep one fact in a repeated synthetic context:

| model | 1K | 2K | 4K | 8K |
| --- | ---: | ---: | ---: | ---: |
| DeltaNet | 97.4 | 96.8 | 99.0 | 98.8 |
| Mamba-2 | 99.2 | 98.8 | 65.4 | 30.4 |
| Gated DeltaNet | 98.4 | 88.4 | 91.4 | 91.8 |

Their reading: decay hurts retention. Mamba-2 drops the fact. DeltaNet, whose update has no decay, keeps it. Gated DeltaNet keeps most of it because the gate can sit near 1 and the write then behaves like the pure delta rule.

Number-in-a-haystack, where the context is real prose and the state has to reject most of what it sees:

| model | 1K | 2K | 4K | 8K |
| --- | ---: | ---: | ---: | ---: |
| DeltaNet | 98.4 | 45.6 | 18.6 | 14.4 |
| Mamba-2 | 99.4 | 98.8 | 56.2 | 17.0 |
| Gated DeltaNet | 100.0 | 99.8 | 92.2 | 29.6 |

Here the ungated delta rule collapses. With a fixed matrix and no way to clear it, facts land on top of each other. The gate is what deletes the haystack. UUID retrieval shows the same split at 4K: Mamba-2 at 4.6, DeltaNet at 22.4, Gated DeltaNet at 27.6.

Video has both regimes inside one shot. A marker that left the frame is the pass-key: decay will eat it. The other 59 frames of the prime are the haystack: a write with no erase will smear them across the marker. A scalar α that is shared by the whole head cannot erase the haystack and keep the marker unless they live along different keys and the write is a delta update along one key. That is the content of section 3 of the Gated DeltaNet paper, and it is the reason a stock Mamba-3 block is not yet a memory you can point at a particular past frame.

The opposite failure is also measured, and it will show up if the prime is the longest sequence the model ever sees. Wang, “Stuffed Mamba,” [arXiv:2410.07145](https://arxiv.org/abs/2410.07145): Mamba-2 trained on contexts shorter than its state capacity never learns to forget, even though the decay parameter exists. The shortest training length at which forgetting appears scales linearly with state size. Past the training length, leftover tokens interfere and retrieval breaks. Continued pretraining on long enough contexts changes this; a 370M model then retrieves a 5-digit passkey out to 256K, and that perfect-retrieval length scales exponentially with state size. For the video loop the lesson is operational. Shots in the training mix have to be long enough, and varied enough, that clearing the state is sometimes the right action. A diet of 60-frame clips shorter than the state will produce a model that cannot reset on a cut.

## Bypasses that are not the SSM

Each of these can solve a short video problem with h unused or zeroed.

**The current latent, every frame.** This is the dominant one. The loop is `z_{t-1} -> Mamba -> z_t`. Until z_{t-1} is masked, blanked, or replaced by the model’s own drifting prediction, h is optional. PredRNN (Wang et al., [arXiv:2103.09504](https://arxiv.org/abs/2103.09504), section IV-D) describes the identical pathology in an LSTM video model. In the encoder, the true frame is more informative than the hidden state and the temporal memory, so the network learns one-step prediction and never digs into non-Markov structure. The forecaster, which only sees its own previous prediction, is the only place the memory is required. Training the two halves differently leaves the memory untrained. Their sentence is the right diagnosis for a teacher-forced Mamba prime followed by a one-step latent loss.

**The `D` skip.** The paper writes `y_t = C_t^T h_t`. The released Mamba-2 module adds `D · x` after that contraction, with `D` initialized to ones. The product does not read `h` and does not write `h`. A head can match a local target through `D` while the scan carries whatever it likes. Zero `D` before you read a knockout gap. Otherwise the gap can stay shut on a path that was never going to touch the state.

**The chunk-diagonal term.** Chunked SSD computes each chunk’s intra-chunk output as an SSM whose initial state is zero. A separate term is the one that reads the state arriving from earlier chunks. A prime and a query that fall inside one chunk have a legal path that never consults the carried state. Put the query in a later chunk than the fact, and pass the state. The default, when no initial state is given, is zeros.

**The external short convolution, as a leak rather than an output skip.** It is applied to the SSM input (the reference module uses width 4, and convolves `x`, `B`, and `C` together; the paper’s block equation writes it on `x`). Its output is what the scan consumes, so it is not a parallel path around `h`. Two consequences remain. Mamba-3 with `B`/`C` biases and the trapezoidal term has lower test perplexity without it (15.72) than with it (15.85), so it is not earning its keep as a language-model piece. And it has its own cache: after you subtract a token’s selective-state contribution, the width-4 buffer still carries that token for three positions, and Mamba-2.8B could still refer to the subtracted token ([arXiv:2404.03646](https://arxiv.org/abs/2404.03646)). A state knockout that leaves the conv cache live is not a test of `h`. Stuffed Mamba’s appendix A.2 is the same buffer, measured as the last 4 tokens per layer and the last `4L` tokens after `L` layers. A construction that solves MQAR at `N = log κ` uses those convolutions as a shift ([arXiv:2506.11891](https://arxiv.org/abs/2506.11891)); that is a way to implement recall in the preprocessor. The bit lower bound in [01-how-the-state-works.md](01-how-the-state-works.md) is the constraint on the state you actually carry.

**The per-token gate.** The Mamba block multiplies the SSM output by a gate computed from the current token (the z branch). The gate has no temporal state. It can suppress the SSM output entirely, which is another route to a purely local block. Worth remembering when you ablate: zeroing h and zeroing the SSM output are different tests. The certificate in the README zeros h inside the scan, so a gate that was depending on h fails, and a gate that ignores the scan does not.

**A local attention window, if one gets added later.** Po, Nitzan, Zhang, Chen, Dao, Shechtman, Wetzstein, and Huang, “Long-Context State-Space Video World Models,” [arXiv:2505.20171](https://arxiv.org/abs/2505.20171), build a causal video world model on Mamba and then report that Mamba is weak at the precise local retrieval video frames need. Their fix is a dense local-attention block on the current frame plus a short window of previous frames, after every Mamba scan, plus a block-wise temporal scan so each spatial block has its own state. They evaluate long-horizon spatial retrieval on Memory Maze and Minecraft, which is the right kind of test. The architecture is also a recipe for letting the local window do the work. If this design is borrowed, the attention window has to be the current frame only, and the knockout test has to be run with that window intact. Otherwise a green eval only says the local window is a good predictor.

**Chunk resets and detached windows.** A 10-frame BPTT window with h detached, which is the setup `idea.txt` is trying to outgrow, makes cross-window memory unrepresentable in the gradient. The state can still be carried at inference, but nothing in the loss ever punished a bad carried state, so the carried state stays arbitrary.

## Expressivity limits that look like an optimization bug

Some tasks will never move the state, because the state cannot represent them. Training longer will not show up as a slow climb. It will show up as the model routing around the SSM.

| kind of memory | example in video | fits in stock Mamba-2? | fits in Mamba-3 with RoPE? |
| --- | --- | --- | --- |
| a few precise facts, if the loss requires them | a marker seen in the prime and queried later under a blank input | yes, if N is large enough and Δ stays small (MQAR, pass-key) | yes, and at smaller N |
| a flip, a counter, a phase | blinking light, periodic gait, “have we seen an odd number of cuts” | no, real non-negative eigenvalues cannot rotate | yes, this is the arithmetic result in Mamba-3 |
| permutation of identities | two similar objects cross, or a shell game | no, TC0 / diagonal limit (Merrill et al.) | not by a single complex diagonal layer (Shakerinava et al.); a rank-one reflection on the Mamba-3 transition is the published patch (Fujii and Yamakita) |

Merrill, Petty, and Sabharwal also make the depth point. An SSM can simulate a general RNN if you spend unbounded layers (the Gu et al. 2021 construction). At the fixed depth of a 9M-parameter stack, the simulation is not available. Adding layers is not a substitute for a transition that can rotate or for a non-diagonal update, and the phone budget does not have layers to spare.

## What “the state is used” has to mean in an eval

A low next-frame loss does not mean it. The eval that matches the claim:

1. Prime on the 60 real latents. Record h.
2. Roll forward on blank inputs, or on a frozen input, for K steps. Score the future against the real video.
3. Repeat from the same prime with h zeroed.
4. Repeat with h taken from a different clip’s prime, and score against that other clip’s future.

Used means (2) beats (3) by a margin you set, and (4) follows the state rather than the pixels that are still on screen. Po et al. run the video version of (2) as spatial retrieval after a long horizon. The Gated DeltaNet table is the language version of the same measurement. Either protocol is enough. Next-frame PSNR on teacher-forced latents is not.
