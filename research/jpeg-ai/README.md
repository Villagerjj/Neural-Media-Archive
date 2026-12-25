# JPEG AI

JPEG AI is a finished learning-based still-image standard, not a rumored codec. The core text is ITU-T T.840.1 | ISO/IEC 6048-1:2025, approved 16 March 2025 and published as an International Standard in 2025. It is the first joint ISO/IEC/ITU image coding standard whose decoder is an end-to-end trained network. Version 1 targets human viewing. Compressed-domain machine tasks are in the scope statement and are still being experimented on. The committee’s public overview is [jpeg.org/jpegai](https://jpeg.org/jpegai/). The technical walkthrough is Esenlik, Wu, Zhang, Wang, Zhang, Zhang, Ascenso, and Liu, *An Overview of the JPEG AI Learning-Based Image Coding Standard*, IEEE TCSVT, February 2026 ([arXiv:2510.13867](https://arxiv.org/abs/2510.13867)).

It feels elusive for mechanical reasons, not because the project stalled.

The common text is paywalled on both storefronts. ITU recommendations are usually free. The [T.840.1 catalogue page](https://www.itu.int/rec/T-REC-T.840.1) says this one is payment-only because of the agreement with ISO and IEC. The ISO edition is the usual catalog purchase. A short scope preview is public. The 110-page decoding specification is not.

The weights are not in that document. The ITU summary says the trained parameters are part of the standard and were left out because of their size, with the download named in subclause 18.2. The public summary page drops those URLs. The overview paper says Part 1 specifies four ONNX models, one per trained rate point, fetched from a link in its reference [18].

The software that actually runs is the Verification Model, cited for years as [jpeg-git.lx.it.pt/jpegai/vm](https://jpeg-git.lx.it.pt/jpegai/vm). That host is the JPEG git at Instituto de Telecomunicações. Training and test sets are DVC objects pulled over SSH from the same host, and the training pull needs an account. Public GitHub trees exist (`akarabutov/jpeg-ai-reference-software`, older ONNX exports such as `SmartHarmony/JPEG-AI-OPT` of VM 3.3). They are not a substitute for the normative models, and several of them still point their DVC remote back at `jpeg-git.lx.it.pt`.

Papers quote VM 3.4, 4.1, 6.1, and 7.0. Those are development snapshots. The published decoder is the text plus the four model files, not whichever VM a 2024 paper cloned.

“Bit-exact JPEG AI” does not mean two decoders emit the same pixels. The overview paper puts the bit-exact conformance point at the end of entropy decoding. The residual and latent tensors are produced with integer network ops (8-bit multipliers, 32-bit accumulators) so those tensors match across devices. The synthesis transform after that point may differ. Part 4, the conformance standard, allows a decoder to conform without bit-exact reconstruction. One codestream is defined to feed up to three synthesis transforms.

## What the decoder is

One still image goes in. A non-normative encoder writes one codestream. A normative decoder parses it and reconstructs pixels. The encoder, the colour pre-process, and the display path are outside the standard. The scope preview of ISO/IEC 6048-1 lists 4:4:4, 4:2:2, and 4:2:0, and bit depths 8, 10, 12, 14, and 16, plus region-of-interest and progressive decoding.

The learned piece is a conditional colour-separation codec. Luma and chroma have their own analysis, hyperprior, and synthesis, so a machine task that only needs luma can skip chroma. A hyperprior (side stream) predicts the latent. A multistage context model fills the latent in four passes, each pass producing a quarter of the residual, using already-decoded samples. Entropy decoding of that residual is the interoperable core. Three synthesis networks of different cost (the published decoder profiles Main@Simple, Main@Base, and Main@High) can turn the same latent into a picture. The encoder is allowed to forbid some of those decoders.

Rate is not one network with a continuous λ knob inside the bitstream. Part 1 has four trained models, selected by a model id in the picture header. Finer control is a channel-wise gain unit plus a spatial quality map. Jia, Brand, Yu, Karabutov, Alshina, and Kaup describe that combination as covering a continuous rate up to 2.0 bpp ([arXiv:2503.16288](https://arxiv.org/abs/2503.16288)).

Tiles give spatial random access. The hyperstream alone is a low-quality preview, and latent channels are ordered so later bytes improve the picture. HDR signalling includes Dolby Vision and HDR Vivid metadata. The committee page says the design goal includes a royalty-free baseline. The ITU work item has a declared-patent link. This note does not audit that list.

## Status

| part | title | where it stands |
| --- | --- | --- |
| ITU-T T.840.1 \| ISO/IEC 6048-1:2025 | Core coding system | Published. ITU approval 16 March 2025. Stage 60.60. |
| ITU-T T.840.2 \| ISO/IEC 6048-2:2026 | Profiles and levels | Published. ITU approval 13 January 2026. Main stream profile, three decoder profiles. |
| ITU-T T.840.3 \| ISO/IEC 6048-3 | Reference software | ITU text approved 13 January 2026. The [JPEG workplan](https://jpeg.org/jpegai/workplan.html) still lists the ISO part at stage 60.00 (under publication). |
| ISO/IEC 6048-4:2026 | Conformance | ISO catalog: published September 2026, 9 pages, stage 60.60. The same workplan page still lists it at stage 60.00. |
| ITU-T T.840.5 \| ISO/IEC 6048-5:2026 | File format | Published, stage 60.60. |

A revision of the core recommendation (T.840.1 V2) is on the ITU work programme with a 2027 timing. The 111th JPEG meeting, reported in the [August 2026 SIGMM column](https://records.sigmm.org/2026/08/07/jpeg-column-111th-jpeg-meeting/), was still running core experiments on energy, bit-exact reconstruction, and compressed-domain vision. In those reports the FPGA build used the least energy, the GPU build had the lowest latency, and a JPEG AI latent trained an earth-observation segmenter with nearly ten times fewer parameters than the pixel-domain counterpart.

History, from the committee page: the project opened at the 82nd JPEG meeting in January 2019. The final call for proposals went out at the 94th meeting in January 2022. Fourteen teams registered and twelve codecs were tested for the standard reconstruction task at the 96th meeting in July 2022. The verification model under consideration was the merger of the Team 14 and Team 24 proposals ([wg1n100279](https://ds.jpeg.org/documents/jpegai/wg1n100279-096-ICQ-Description_of_the_JPEG_AI_Verification_Model_under_Consideration_and_associated_software_integration_procedure.pdf)). That merger was done by October 2022. Part 1 came out in 2025.

## What the rate claims actually say

The committee page says about 30% rate reduction at the same subjective quality against the best conventional standards in common use, judged with DSCQS on natural photos. Objective scores use seven metrics: MS-SSIM, VIF, FSIM, VMAF, NLPD, PSNR-HVS-M, and IW-SSIM. The average of those seven is the number papers quote. It hides a split.

On the JPEG AI test set, with the VM encoder at `encoderID = 0`, the overview paper’s three decoders beat VVC intra by 16.0%, 20.2%, and 21.1% on that average. On Kodak, decoder 0’s average shrinks to 7.5% rate saved, MS-SSIM saves 29.8%, and VIF and PSNR-HVS go the other way (VVC uses less rate for the same score). Jia et al. report 13.1% average BD-rate savings for the low-complexity main profile and 19.2% for the high-complexity high profile, again the mean of the seven metrics, against VVC intra. Those are VM-encoder results under the JPEG AI common test conditions. They are not a property of every conforming encoder, because the encoder is not specified.

PSNR is not one of the seven. A codec trained on a mix of MSE and MS-SSIM, which is how the overview paper describes the Part 1 weights, will look better on the metrics it was scored on than on PSNR. That is the comparison to keep in mind next to a PSNR-targeted video codec.

## Where this sits relative to a learned video codec

JPEG AI does not predict across time. There is no recurrent state. The interoperable object is the entropy-decoded latent, and the pixel decoder is a swappable synthesis transform with three legal sizes. A phone can run the cheap synthesis of a stream that a server synthesized with the expensive one, provided the encoder allowed that decoder. The Mate 50 Pro demo on the committee page is that idea: base operating point, 4K, real time, on a Snapdragon 8+ Gen 1.

The part worth copying is the split between a bit-exact integer entropy core and a synthesis stack that is allowed to be inexact. The part that does not transfer is the rate table. Intra VVC is the anchor, the win is concentrated in perceptual metrics, and a 400 kbit/s video stream is a different operating point.

## Files

- [architecture.md](architecture.md) — the pipeline, the integer entropy core, the three decoders.
- [performance.md](performance.md) — the BD-rate tables and what they do not say.
- [where-it-lives.md](where-it-lives.md) — spec, weights, VM, and which public repos are actually the standard.
- [sources.md](sources.md) — pages these notes were taken from.
