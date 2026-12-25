# Performance

Every number below is a verification-model encoder against VVC intra (VTM), under JPEG AI common test conditions. The standard does not define the encoder, so a different encoder is a different rate-distortion curve. Negative BD-rate means JPEG AI uses less rate than VVC at the same score.

## The average everybody quotes

Seven metrics are averaged: MS-SSIM, VIF, FSIM, VMAF, NLPD, PSNR-HVS-M, and IW-SSIM. PSNR is not in the set.

Esenlik et al. ([arXiv:2510.13867](https://arxiv.org/abs/2510.13867)), JPEG AI test set, `encoderID = 0`, average BD-rate versus VVC intra:

| decoder | average rate saved |
| --- | ---: |
| decoderID 0 | 16.0% |
| decoderID 1 | 20.2% |
| decoderID 2 | 21.1% |

The same paper says five of the seven metrics (MS-SSIM, FSIM, NLPD, IW-SSIM, VMAF) are wins by a large margin for that encoder, and that Kodak and the CLIC 2024 validation set move the average only a little relative to the JPEG AI test set. The Kodak row they print for decoder 0 shows the average moving a lot, and two metrics flipping sign. Both statements are in the paper. The table is the one to use.

Kodak, anchor VTM, decoderID 0, BD-rate as printed in their Table V. Negative means JPEG AI saves rate.

| metric | BD-rate |
| --- | ---: |
| average of the seven | −7.5% |
| MS-SSIM | −29.8% |
| VIF | +18.1% |
| FSIM | −19.7% |
| NLPD | −0.2% |
| IW-SSIM | −24.1% |
| VMAF | −22.3% |
| PSNR-HVS | +25.3% |

On Kodak, at this operating point, JPEG AI is a large MS-SSIM and VMAF win and a large VIF and PSNR-HVS loss. NLPD is a tie. An “average BD-rate” that folds those seven together reports a 7.5% win. That average is a committee score, not a description of every metric.

Jia, Brand, Yu, Karabutov, Alshina, and Kaup ([arXiv:2503.16288](https://arxiv.org/abs/2503.16288)) report the same kind of average for the variable-rate tools: 13.1% BD-rate savings for the main profile at low complexity, 19.2% for the high profile at high complexity, mean of the seven metrics, against VVC intra. Their high-operating-point bitrate matcher, in the earlier VM 4.1 study ([arXiv:2402.17487](https://arxiv.org/abs/2402.17487)), sits at −22.1% versus VVC intra. The base-point matcher in that study improved about 1.1% BD-rate over the previous JPEG AI matcher and cut the search roughly fourfold. Those are tool papers about one VM revision. They are consistent with “teens of percent on the seven-metric average against VVC intra,” and they are not the Kodak per-metric table.

The committee page states a separate subjective result: about 30% rate reduction at the same subjective quality relative to current conventional standards, DSCQS, natural photographic content, low to high rate. Subjective 30% and objective-average 13–21% are different experiments. Neither one is a PSNR result.

VM 3.4’s base operating point was described by Jia et al. ([arXiv:2402.17470](https://arxiv.org/abs/2402.17470)) as more than 10% BD-rate over VVC intra. That paper’s own follow-up is that the spatial bit distribution of the network was not the reason people thought: VVC’s variable block sizes already allocate bits unevenly, and copying a VVC-style allocation onto the VM bought at most 0.45 dB PSNR-Y. The perceptual win and the PSNR behaviour are not the same phenomenon.

## Bit-exactness

The overview paper draws the conformance line after arithmetic decoding. Integer network operators with 8-bit multipliers and 32-bit registers reproduce the quantized residual tensors, and therefore the reconstructed latents, across platforms. Synthesis after that line may diverge from the reference by a small amount. Part 4, ISO/IEC 6048-4:2026, is the conformance document, and the overview says it allows a conforming decoder that is not bit-exact in the reconstructed picture. The practical consequence: a cross-check of two JPEG AI decoders should compare the entropy-decoded tensors if the question is interoperability, and should compare pixels only inside one synthesis profile if the question is image quality.

Liashko et al. on VM 3.4’s base point ([arXiv:2312.11209](https://arxiv.org/abs/2312.11209)) is the earlier measurement of how expensive that integer constraint was on one snapshot: about 0.5% BD-rate for 16-bit weights and activations, about 7.9% for 8-bit weights and 16-bit activations, with the quantized decoder then bit-exact at the picture. The published design kept the strict integer constraint on the entropy path and relaxed it on synthesis, which is a different trade than quantizing the whole decoder.

## Complexity snapshots

These are VM measurements, not levels from Part 2.

Alshina’s November 2024 VCIP slides list an 8K encode at about 5 seconds for one encoder configuration and about 20 seconds for another, against a VVC reference encode of the same slide’s 8K anchor measured in hours. The slide’s reference-software comparison is a Python VM against a C++ VTM, so the ratio is not an optimized-decoder comparison. The same deck’s mobile configuration (DecID 1) prints per-block parameter counts on the order of 0.02M to 1.6M parameters for the individual networks, which is the size class of the base decoder that the Mate 50 Pro demo runs, not the high synthesis.

The 111th-meeting energy experiment, as summarized in the August 2026 SIGMM column, found the FPGA implementation the most energy-efficient of the CPU, GPU, and FPGA builds they compared, and the GPU build the lowest latency. No joules or milliseconds are in that summary.

## How not to read a JPEG AI number

A figure that says “JPEG AI is 30% better than VVC” has dropped the metric, the dataset, the decoder profile, and the VM revision. The stable statement is narrower. Against VVC intra, on the JPEG committee’s seven perceptual metrics, the VM encoder saves on the order of 15–20% rate on the committee’s own test set, more on MS-SSIM and VMAF, and it can lose on VIF and PSNR-HVS. Subjective testing on natural photos was the result the committee led with, at about 30%. PSNR was never the target.
