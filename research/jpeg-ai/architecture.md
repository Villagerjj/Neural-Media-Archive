# Architecture

Sources for this page are the committee overview at [jpeg.org/jpegai](https://jpeg.org/jpegai/), the scope preview of ISO/IEC 6048-1, and Esenlik et al., [arXiv:2510.13867](https://arxiv.org/abs/2510.13867). Older VM papers describe the same skeleton at an earlier snapshot. Where a detail comes from a snapshot rather than the published text, the snapshot is named.

## What is normative

Part 1 specifies the codestream syntax and the decoding process that turns that stream into an image. Pre-processing, the encoding algorithm, multiplexing, loss recovery, post-processing, and display are out of scope. Two conforming encoders may produce different streams for the same picture. A decoder is conforming if it implements the parsing and reconstruction rules for the profile it claims, not if it matches a particular lab’s pixels. See [performance.md](performance.md) for the bit-exact boundary.

The trainable weights are part of the standard and are not printed in the PDF. The ITU summary of T.840.1 points at subclause 18.2 for the download. The overview paper says the four Part 1 models are stored as ONNX and selected by a model-id syntax element in the picture header.

## Colour and the two towers

The codec runs in YUV. The committee page calls the tool conditional colour separation: luma and chroma are coded independently, which cuts peak memory and still lets the chroma tower use luma information. A monochrome or machine-vision consumer can skip the chroma tower. Sampling can be 4:4:4, 4:2:2, or 4:2:0. Sample bit depth can be 8, 10, 12, 14, or 16. The 2021 white paper’s framework diagram is the older scope picture (human reconstruction, image processing on the latent, and a computer-vision head on the latent). Version 1 of the standard specifies the human-reconstruction path. The latent-task path is why the stream is a single representation rather than a picture plus a separate feature bitstream.

## Analysis, hyperprior, residual

The encoder’s analysis transform is not normative, but every published description of the VM is the same shape as a hyperprior codec:

- An analysis transform produces a latent `y` at reduced resolution.
- A hyper-encoder produces a side latent `z`, entropy-coded with a factorized model.
- The hyper-decoder and a hyper-scale decoder turn `z` into a prediction of `y` and a variance (scale) field.
- A residual between the prediction and `y` is quantized and entropy-coded.
- The synthesis transform maps the reconstructed latent back to pixels.

The overview paper’s decoder-side description of the primary branch: the hyper-decoder emits a primary prediction tensor and a log-variance tensor. A multistage context model (MCM) then predicts and quantizes in four stages. Each stage emits one quarter of the quantized residual, and later stages see the quarters already decoded. A secondary branch does the same job at a different channel count for the other colour component. The reconstructed latent is the prediction plus the decoded residual.

Elena Alshina’s VCIP 2024 slides name the entropy coder as an me-tANS decoder and describe the spatial predictor as a 3D checkerboard over the latent, which is the same idea as the four-stage MCM: decode a subset, then use it to predict the next subset. Those slides also give the integer convolution used where bit-exactness is required. The weight tensor is 8-bit. The bias is a 31-bit integer. A clip, a per-channel descaling shift, and the scale of the quantized parameters keep the accumulator inside 32 bits. The slides mark the entropy path as the place where bit-exact behaviour is mandatory, and the synthesis path as the place where it is not.

Liashko, Ascenso, and Testolina, writing about the base operating point of VM 3.4.0, measured one quantization recipe on that snapshot: 16-bit weights and 16-bit activations cost about 0.5% BD-rate, and 8-bit weights with 16-bit activations cost about 7.9%, with bit-exact reconstructed images for the configuration they quantized ([arXiv:2312.11209](https://arxiv.org/abs/2312.11209)). That paper’s base operating point had already dropped the autoregressive context and used simplified layers. It is a snapshot of the entropy-quantization problem, not a description of the published High decoder.

## One stream, three syntheses

The published decoder profiles are Main@Simple, Main@Base, and Main@High. They are three synthesis transforms on one codestream, so a device picks a cost point without asking the encoder for a different file. The encoder can still restrict which of the three a stream allows. Experimental papers call the same three rungs SOP, BOP, and HOP, or `decoderID` 0, 1, and 2. This note does not equate a particular integer with a particular profile name. The committee’s public demo is the base operating point: 4K stills, real time, on a Huawei Mate 50 Pro with a Snapdragon 8+ Gen 1, including tiles and arbitrary resolution.

Progressive decoding falls out of the side stream. A preview can be built from the hyperstream alone, before the residual arrives. Channels of the latent are ordered so additional bytes raise quality. Tiles give spatial random access. A 3D gain unit is the region-of-interest tool: it scales the latent spatially so one part of the picture can be quantized more finely than another.

## Rate control

Four discrete models cover four trained Lagrange multipliers. The picture header carries the model id. Between those four points, a channel-wise gain (the gain unit) and a spatial quality map move the rate without switching networks. Jia et al. ([arXiv:2503.16288](https://arxiv.org/abs/2503.16288)) describe the three mechanisms together as a continuous rate function up to 2.0 bpp, with separate rate allocation between colour components. Their paper also records that matching a target bitrate in the VM used to be a search over the map, slow enough that a later algorithm cut that search by about four times at the base point and about six times at the high point ([arXiv:2402.17487](https://arxiv.org/abs/2402.17487)).

The overview paper says the Part 1 parameters were trained with a distortion that combines MSE and MS-SSIM. That choice is visible in the metric split in [performance.md](performance.md): large savings on MS-SSIM and its relatives, and losses against VVC on some of the other seven metrics.

## What the early VM was made of

The July 2022 integration note is public and is the origin of the pipeline. The verification model under consideration was Team 14 plus Team 24. Team 14 contributed colour separation, a conditional-coding network, and four models for the rate points, with boundary handling for the convolutions. The first integration step explicitly removed Team 14’s decoder residual-block variant and its autoregressive context. Team 24 contributed a decoupled architecture with wavefront processing: a prediction-fusion model, a context model, a hyper-scale decoder, and a matching hyper encoder and decoder. The autoregressive context that was stripped at that meeting is not the same object as the four-stage MCM in the published overview. The MCM is the context tool that the collaboration phase kept and made implementable. Wavefront / decoupled processing is why a latent stage can run without waiting for a full-frame serial scan.

## Machine consumption

The scope text says the same stream should support classification and semantic segmentation without a full pixel decode. The 2021 white paper draws that as a head reading the latent after entropy decoding, skipping synthesis. Version 1 does not standardize those heads. The 111th-meeting report says a JPEG AI latent was used for earth-observation segmentation with nearly ten times fewer parameters than a pixel-domain model. That is an experiment on the representation, not a second conformance point.
