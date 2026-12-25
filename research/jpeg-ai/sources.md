# Sources

Pages opened while writing these notes. Numbers are taken from the page named on the line.

## The standard and the committee

- [jpeg.org/jpegai](https://jpeg.org/jpegai/). Scope, the five parts, the three decoder profiles, conditional colour separation, progressive decoding and tiles, the Mate 50 Pro demo, the ~30% subjective claim, the seven objective metrics, and the history from the 82nd meeting (January 2019) through Part 1 in 2025.
- [jpeg.org/jpegai/workplan.html](https://jpeg.org/jpegai/workplan.html). Publication status. Parts 1, 2, and 5 at stage 60.60. Part 3 and Part 4 still listed at stage 60.00 on that page. ITU-T T.840.3 listed as approved ITU text.
- [jpeg.org/jpegai/documentation.html](https://jpeg.org/jpegai/documentation.html). Index of public working documents, the 2021 white paper, and the bibliographic entries for the TCSVT overview and the two IEEE MultiMedia articles.
- ITU-T T.840.1 catalogue, [itu.int/rec/T-REC-T.840.1](https://www.itu.int/rec/T-REC-T.840.1). Payment-only because of the ISO/IEC agreement. Approval in the sample front matter: 16 March 2025, Study Group 21, unique ID 11.1002/1000/16265.
- ITU summary of T.840.1, [the SUM HTML](https://www.itu.int/dms_pubrec/itu-t/rec/t/T-REC-T.840.1-202503-I%21%21SUM-HTM-E.htm). Weights are part of the recommendation, omitted for size, location given as subclause 18.2. The summary’s URLs are empty.
- ISO/IEC 6048-1 scope preview (sample PDF). 4:4:4, 4:2:2, 4:2:0. Bit depths 8, 10, 12, 14, 16. Encoder and pre/post-processing out of scope. ROI and progressive decoding in scope.
- [ISO/IEC 6048-4:2026](https://www.iso.org/standard/87579.html). Conformance. Published September 2026, 9 pages, stage 60.60. This is later than the workplan page’s stage 60.00 listing.
- ITU AAP records: [T.840.2](https://www.itu.int/t/aap/recdetails/11390) and [T.840.3](https://www.itu.int/t/aap/recdetails/11391), both approved 13 January 2026. T.840.3 editors Alexander Karabutov and Yaojun Wu.
- ITU work programme for T.840.1 V2, timing 2027, editors Elena Alshina and João Ascenso. Declared-patent link on the work-item page. Not audited here.
- [SIGMM JPEG column, 111th meeting](https://records.sigmm.org/2026/08/07/jpeg-column-111th-jpeg-meeting/), 7 August 2026. Energy (FPGA lowest energy, GPU lowest latency), bit-exact reconstruction experiments, earth-observation segmentation at nearly ten times fewer parameters.

## Working-group documents that are actually public

- [wg1n100279](https://ds.jpeg.org/documents/jpegai/wg1n100279-096-ICQ-Description_of_the_JPEG_AI_Verification_Model_under_Consideration_and_associated_software_integration_procedure.pdf), 96th meeting, July 2022. VMuC = Team 14 + Team 24. First integration drops Team 14’s autoregressive context. Team 24 supplies decoupled wavefront prediction, context, and the hyper-scale path.
- [wg1n100095](https://ds.jpeg.org/documents/jpegai/wg1n100095-094-REQ-Final_Call_for_Proposals_for_JPEG_AI.pdf), final call for proposals, 94th meeting, January 2022.
- [White paper on scope and framework](https://ds.jpeg.org/whitepapers/jpeg-ai-white-paper.pdf), WG1 N90049, 2021. Triple-purpose stream: human reconstruction, processing on the latent, vision on the latent. Predates the published syntax.
- Common training and test conditions are linked from the documentation page (several revisions, 2022–2023). The v8 file is [wg1n100600](https://ds.jpeg.org/documents/jpegai/wg1n100600-100-CPM-JPEG_AI_Common_Training_&_Test_Conditions_v8_0.pdf).

## Papers

- Semih Esenlik, Yaojun Wu, Zhaobin Zhang, Ye-Kui Wang, Kai Zhang, Li Zhang, João Ascenso, and Shan Liu. *An Overview of the JPEG AI Learning-Based Image Coding Standard.* IEEE TCSVT, vol. 36, no. 2, pp. 2520–2537, February 2026. doi:10.1109/TCSVT.2025.3613244. [arXiv:2510.13867](https://arxiv.org/abs/2510.13867). Pipeline, four-stage MCM, bit-exact line after entropy decoding, four ONNX models, decoderID 0/1/2 averages of 16.0%, 20.2%, and 21.1% on the JPEG AI test set, Kodak Table V.
- Panqi Jia, Fabian Brand, Dequan Yu, Alexander Karabutov, Elena Alshina, and André Kaup. *Overview of Variable Rate Coding in JPEG AI.* [arXiv:2503.16288](https://arxiv.org/abs/2503.16288). Four models, gain unit, spatial quality map, continuous rate to 2.0 bpp. 13.1% and 19.2% average BD-rate savings versus VVC intra.
- Panqi Jia et al. *Bit Rate Matching Algorithm Optimization in JPEG-AI Verification Model.* [arXiv:2402.17487](https://arxiv.org/abs/2402.17487). VM 4.1. High operating point −22.1% versus VVC intra. Search sped up about 4× at base and about 6× at high.
- Panqi Jia et al. *Bit Distribution Study and Implementation of Spatial Quality Map in the JPEG-AI Standardization.* [arXiv:2402.17470](https://arxiv.org/abs/2402.17470). VM 3.4 base point over 10% BD-rate versus VVC intra. VVC-style spatial allocation added at most 0.45 dB PSNR-Y.
- Liashko, Ascenso, and Testolina. Decoder quantization on VM 3.4.0 base operating point. [arXiv:2312.11209](https://arxiv.org/abs/2312.11209). 0.5% BD-rate at 16-bit weights and activations, 7.9% at 8-bit weights and 16-bit activations. Cites the VM URL `https://jpeg-git.lx.it.pt/jpegai/vm`.
- Elena Alshina, João Ascenso, and Touradj Ebrahimi. *JPEG AI: The First International Standard for Image Coding Based on an End-to-End Learning-Based Approach.* IEEE MultiMedia, vol. 31, no. 4, pp. 60–69, 2024. doi:10.1109/MMUL.2024.3485255. Listed by the committee. Not quoted for numbers here.
- João Ascenso, Elena Alshina, and Touradj Ebrahimi. *The JPEG AI Standard: Providing Efficient Human and Machine Visual Data Consumption.* IEEE MultiMedia, vol. 30, no. 1, pp. 100–111, 2023. doi:10.1109/MMUL.2023.3245919. Same caveat.
- Elena Alshina, VCIP 2024 keynote slides, [vcip2024.org PDF](https://www.vcip2024.org/documents/VCIP2024_Keynote_E_Alshina.pdf). 8-bit weights, 31-bit biases, 32-bit accumulators, me-tANS, 3D checkerboard prediction, DecID 1 block sizes, Python VM versus C++ VTM timing on one 8K slide.

## Software that is public, and the limit of that publicity

- VM URL used by the papers: [jpeg-git.lx.it.pt/jpegai/vm](https://jpeg-git.lx.it.pt/jpegai/vm).
- [github.com/akarabutov/jpeg-ai-reference-software](https://github.com/akarabutov/jpeg-ai-reference-software). Public VM-shaped tree. DVC remote described as `ssh://storage_reader@jpeg-git.lx.it.pt`.
- [github.com/SmartHarmony/JPEG-AI-OPT](https://github.com/SmartHarmony/JPEG-AI-OPT). ONNX graphs from VM 3.3, for kernel benchmarks, not an end-to-end codec.
