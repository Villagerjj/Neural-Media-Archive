# Sources

Pages were opened while writing the notes. Where a number is quoted, it comes from the page named on that line.

## The two architectures

- Tri Dao and Albert Gu. *Transformers are SSMs: Generalized Models and Efficient Algorithms Through Structured State Space Duality.* ICML 2024. [arXiv:2405.21060](https://arxiv.org/abs/2405.21060), HTML `https://arxiv.org/html/2405.21060v1`. MQAR and state size N ∈ {16, 64, 256}; scalar-identity SSD.
- Tri Dao. *State Space Duality (Mamba-2) Part I — The Model.* [tridao.me/blog/2024/mamba2-part1-model](https://tridao.me/blog/2024/mamba2-part1-model/). Head dimension P > 1 versus Mamba-1’s per-channel SSM.
- Aakash Lahoti, Kevin Y. Li, Berlin Chen, Caitlin Wang, Aviv Bick, J. Zico Kolter, Tri Dao, and Albert Gu. *Mamba-3: Improved Sequence Modeling using State Space Principles.* ICLR 2026. [arXiv:2603.15569](https://arxiv.org/abs/2603.15569), HTML `https://arxiv.org/html/2603.15569v1`. Trapezoidal recurrence (Proposition 1, equation 7), complex SSM as data-dependent RoPE (Propositions 2–4), MIMO, the 1.5B accuracy deltas, state 64 versus Mamba-2 state 128.
- [state-spaces/mamba](https://github.com/state-spaces/mamba). `Mamba3` constructor, MIMO rank, chunk size, the ~6 d_model² parameter note. The Mamba-1 discretization mismatch is [issue 129](https://github.com/state-spaces/mamba/issues/129), cited by Mamba-3.

## Why the state goes unused

- William Merrill, Jackson Petty, and Ashish Sabharwal. *The Illusion of State in State-Space Models.* ICML 2024. [arXiv:2404.08819](https://arxiv.org/abs/2404.08819). Diagonal SSMs are in TC0 at fixed depth and cannot express permutation composition. Two minimal extensions restore it and can hurt parallelism.
- Riccardo Grazzi et al. 2024, Theorem 1, as cited in Mamba-3 section 3.2. Real non-negative eigenvalues cannot implement the rotation that solves parity. The parity recurrence h_t = R(π x_t) h_{t-1} is quoted from Mamba-3.
- Behnoush Khavari et al. *Parity Requires Unified Input Dependence and Negative Eigenvalues in SSMs.* [arXiv:2508.07395](https://arxiv.org/abs/2508.07395). Input-dependent and negative eigenvalues have to be in the same layer. Stacking S4D and Mamba still fails parity.
- Mehran Shakerinava et al. *The Expressive Limits of Diagonal SSMs for State-Tracking.* [arXiv:2603.01959](https://arxiv.org/abs/2603.01959). A single input-dependent complex diagonal layer still cannot track a non-abelian group at finite precision.
- Hiroki Fujii and Masaki Yamakita. *Non-Commutative State Tracking with Input-Dependent Low-Rank Updates in Mamba-3.* [arXiv:2609.28273](https://arxiv.org/abs/2609.28273). Rank-one reflection on the Mamba-3 diagonal; shell game with continuous observations.
- Songlin Yang, Jan Kautz, and Ali Hatamizadeh. *Gated Delta Networks: Improving Mamba2 with Delta Rule.* ICLR 2025. [arXiv:2412.06464](https://arxiv.org/abs/2412.06464). Table 2 S-NIAH numbers; decay versus gating versus the delta write. Update is equation (10).
- Peihao Wang. *Stuffed Mamba: Oversized States Lead to the Inability to Forget.* [arXiv:2410.07145](https://arxiv.org/abs/2410.07145), HTML `https://arxiv.org/html/2410.07145v4`. Forgetting appears only once training length exceeds state capacity and that threshold scales linearly with state size. A continued-pretrained 370M Mamba-2 retrieves a 5-digit passkey out to 256K. Appendix A.2: the short conv sees the last 4 tokens, hence 4L after L layers.
- *Understanding Input Selectivity in Mamba.* [arXiv:2506.11891](https://arxiv.org/abs/2506.11891). Theorem 3: one Mamba-2 layer without a gate solves MQAR for κ pairs at state size N = log κ, using the short convolutions as a shift.

## Video

- Yunbo Wang et al. *PredRNN: A Recurrent Neural Network for Spatiotemporal Predictive Learning.* TPAMI 2022. [arXiv:2103.09504](https://arxiv.org/abs/2103.09504), HTML `https://ar5iv.labs.arxiv.org/html/2103.09504`. Section IV-D reverse scheduled sampling, equation (9), ε schedules. Table VI: no-RSS MSE 57.3; strategy 2 exponential (ε_s = 0.5, ε_e = 1.0) MSE 50.6. Headline PredRNN-V2 MSE 48.4 versus conference PredRNN 56.8 mixes RSS with memory decoupling.
- Samy Bengio, Oriol Vinyals, Navdeep Jaitly, and Noam Shazeer. *Scheduled Sampling for Sequence Prediction with Recurrent Neural Networks.* 2015. [arXiv:1506.03099](https://arxiv.org/abs/1506.03099).
- Alex Lamb, Anirudh Goyal, Ying Zhang, Saizheng Zhang, Aaron Courville, and Yoshua Bengio. *Professor Forcing: A New Algorithm for Training Recurrent Networks.* NeurIPS 2016. [arXiv:1610.09038](https://arxiv.org/abs/1610.09038). Adversarial match of teacher-forced and free-run hidden-state dynamics.
- Ryan Po, Yotam Nitzan, Richard Zhang, Berlin Chen, Tri Dao, Eli Shechtman, Gordon Wetzstein, and Xun Huang. *Long-Context State-Space Video World Models.* [arXiv:2505.20171](https://arxiv.org/abs/2505.20171). Causal Mamba video model; local attention added because Mamba is weak at precise frame retrieval; block-wise temporal state. Memory Maze and Minecraft.

## Writes that are memories by construction

- Songlin Yang et al. DeltaNet. NeurIPS 2024, and the notes at [sustcsonglin.github.io/blog/2024/deltanet-1](https://sustcsonglin.github.io/blog/2024/deltanet-1/). The error-correction update.
- Bo Liu, Rui Wang, Lemeng Wu, Yihao Feng, Peter Stone, and Qiang Liu. *Longhorn: State Space Models are Amortized Online Learners.* ICLR 2025. [arXiv:2407.14207](https://arxiv.org/abs/2407.14207). Recurrence as the closed form of online associative recall. 1.8× sample efficiency versus Mamba and 16× context extrapolation, from the abstract.
- Ali Hatamizadeh, Yejin Choi, and Jan Kautz. *Gated DeltaNet-2: Decoupling Erase and Write in Linear Attention.* [arXiv:2605.22791](https://arxiv.org/abs/2605.22791). Channel-wise erase and write. The RULER comparison against Mamba-3 MIMO quoted in the notes is from the project README (`https://github.com/NVlabs/GatedDeltaNet-2`), not re-measured here.
- Ali Behrouz, Peilin Zhong, and Vahab Mirrokni. *Titans: Learning to Memorize at Test Time.* [arXiv:2501.00663](https://arxiv.org/abs/2501.00663). Surprise as the gradient of the memory’s prediction error. Overview also at [research.google/blog/titans-miras-helping-ai-have-long-term-memory](https://research.google/blog/titans-miras-helping-ai-have-long-term-memory/).

## From the independent source check

- [state-spaces/mamba `mamba_ssm/modules/mamba2.py`](https://github.com/state-spaces/mamba/blob/main/mamba_ssm/modules/mamba2.py). Per-head `D` initialized to ones, added after the `C` contraction. Chunked SSD diagonal term at zero initial state, off-diagonal term for the carried state. Reference conv: width 4, groups equal to channels, on concatenated `x`, `B`, `C`.
- *Locating and Editing Factual Associations in Mamba.* [arXiv:2404.03646](https://arxiv.org/abs/2404.03646). Width-4 conv still carries a token for three positions after its selective-state contribution is removed. Mamba-2.8B could still refer to that token.
- *Mamba Knockout for Unraveling Factual Information Flow.* [arXiv:2505.24244](https://arxiv.org/abs/2505.24244). Slow-decay versus fast-decay channel knockout. The split is correlational.
- *An Exact Instrument for State Usage in Selective State-Space Models, and the Input-Driven Migration It Reveals.* [arXiv:2607.11796](https://arxiv.org/abs/2607.11796). Freezing `B` versus freezing `Δ` on Mamba-1. Downstream eval only to 1024 tokens.
- *Regularity and Stability Properties of Selective SSMs with Discontinuous Gating.* [arXiv:2505.11602](https://arxiv.org/abs/2505.11602). Dissipativity penalty, about 92% fewer certificate violations, under 0.018% clean-MSE cost. Not a long-range accuracy result.
- *Characterizing Mamba's Selective Memory using Auto-Encoders.* [arXiv:2512.15653](https://arxiv.org/abs/2512.15653). Decoder on the final SSM state and the conv state. ROUGE 98.6 at length 4, 66.6 at length 256, Mamba-130M.
- Simran Arora et al. *Zoology: Measuring and Improving Recall in Efficient Language Models.* [arXiv:2312.04927](https://arxiv.org/abs/2312.04927). MQAR definition. Two-layer attention perfect at dimension 64. The `Ω(N)`-bit corollary checked here is single-query associative recall.
- *On the Recall Scaling Laws in Mamba: A Theoretical and Mechanistic Study via Hashing.* [arXiv:2609.07681](https://arxiv.org/abs/2609.07681). `bS ≥ (1-δ) N_f log2(V/2) - 1`. One layer: `ND = Ω(N_f log V)`, matched by a simplified Mamba at `ND = O(N_f log V)`.

## Local context these notes are aimed at

- `idea.txt` and `idea-v2.txt` in the repo root. The 60-frame prime, the Mamba-3 predictor, the repair tape, the ~9M parameter phone budget, and the 10-frame window the state is supposed to outgrow.
