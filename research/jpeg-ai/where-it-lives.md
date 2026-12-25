# Where the pieces actually are

JPEG AI is split across a paywalled text, an external weight file, and a members’ git. None of the three is enough on its own.

## The text

| document | public page | how to get the bytes |
| --- | --- | --- |
| Core, ITU-T T.840.1 (03/2025) \| ISO/IEC 6048-1:2025 | [ITU catalogue](https://www.itu.int/rec/T-REC-T.840.1), [ISO](https://www.iso.org/standard/88911.html) | ITU’s own page says the common text is payment-only, unlike a normal ITU recommendation. ISO sells the same text. A scope preview circulates as a sample PDF. Unique ID on the sample cover: 11.1002/1000/16265. About 110 pages. |
| Profiles, T.840.2 \| ISO/IEC 6048-2:2026 | [ITU AAP record](https://www.itu.int/t/aap/recdetails/11390), approved 13 January 2026 | Same common-text arrangement. |
| Reference software recommendation, T.840.3 | [ITU AAP record](https://www.itu.int/t/aap/recdetails/11391), approved 13 January 2026. Editors Alexander Karabutov and Yaojun Wu. | The recommendation identifies the software. The repository it points at is the VM below. ISO/IEC 6048-3 was still listed at stage 60.00 on the JPEG workplan. |
| Conformance, ISO/IEC 6048-4:2026 | [ISO](https://www.iso.org/standard/87579.html), published September 2026, 9 pages | Catalog price was CHF 67 at the time of the ISO page. |
| File format, T.840.5 \| ISO/IEC 6048-5:2026 | listed published on the [workplan](https://jpeg.org/jpegai/workplan.html) | Container for the codestream, including metadata. |

Editors named on the ITU work programme for the core revision are Elena Alshina and João Ascenso. That revision (T.840.1 V2) is under study with a 2027 timing. It is not a second codec.

The committee’s free document list is the useful public shelf: [jpeg.org/jpegai/documentation.html](https://jpeg.org/jpegai/documentation.html). It links the 2021 scope white paper, the call for proposals, the common test conditions, the July 2022 VM integration note, use-cases revisions through the 110th meeting (January 2026), and the 2026 “from paper to practice” slides. Those are working-group outputs. They are not Part 1.

## The weights

T.840.1’s summary says the parameters belong to the standard and were omitted from the PDF for size, with the location given in subclause 18.2. The HTML summary publishes the sentence and then an empty pair of links. Esenlik et al. say the four ONNX models are downloaded from the URL in their reference [18], and the model id in the picture header selects among them. Until that URL is in hand, a cloned network with random or third-party weights is not a JPEG AI decoder, even if the graph matches a paper’s diagram.

Development checkpoints inside the VM are a different set: per-rate PyTorch files (the public trees show names like `decoder_UV_0.002.pth`), pulled with DVC or Git LFS, then exported to ONNX. Those checkpoints moved with the VM version. The four ONNX files named by Part 1 are the ones a conforming decoder loads.

## The verification model

Papers cite [https://jpeg-git.lx.it.pt/jpegai/vm](https://jpeg-git.lx.it.pt/jpegai/vm). That is the JPEG git administered at Instituto de Telecomunicações. Access is an account on that server, not a public clone. The training-set script in the public mirrors shells out to a DVC remote at `ssh://storage_reader@jpeg-git.lx.it.pt`. `download_train_ds` is the step that needs credentials. Test-set and model pulls are scripted the same way (`download_models.sh`, `download_test_ds.sh`) and some model files are also Git LFS objects.

What a mirror gets you:

- `akarabutov/jpeg-ai-reference-software` on GitHub is a public tree of the VM layout: conda env `jpeg_ai_vm`, C++ entropy library, `make test`, `make download_models`, ONNX export. DeepWiki’s reading of that tree still points DVC at the private SSH remote. Treat it as a source snapshot that becomes a running codec only after the LFS and DVC objects are fetched from somewhere that has them.
- `smohsinali/jpeg-ai` is another public tree with the same shape (`make test`, `make download_models`, MD5 checks on the model download). Same caveat.
- `SmartHarmony/JPEG-AI-OPT` publishes ONNX graphs for five network pairs (analysis, hyper encoder, hyper decoder, hyper-scale decoder, synthesis), luma and chroma separately, from VM 3.3. The repository’s own readme says the ONNX and the JAIOPT backend are for performance measurement, not an end-to-end codec. VM 3.3 predates the published standard by several revisions.

A Python VM is what the collaboration phase ran. Alshina’s 2024 slides contrast that Python reference with VTM’s C++. Part 3 exists so there is an identified reference implementation. Running it still depends on the weight download.

## A practical order if the goal is to try it

1. Read the free committee documents, especially wg1n100279 (what the VM was built from) and the common test conditions, so a later number has a dataset and a metric attached.
2. Get T.840.1, or the overview paper if the text is not in hand yet. The paper is the architecture. The recommendation is the syntax.
3. Request an account on `jpeg-git.lx.it.pt` and clone `jpegai/vm`. Pull models with the repo’s script. Confirm the MD5 the script prints.
4. Decode with a named profile and a named model id. Compare entropy-decoded tensors for interoperability. Compare pixels only inside one synthesis profile.
5. Ignore BD-rate claims that do not name the VM tag, the decoder id, the dataset, and which of the seven metrics went into the average.

## Licensing note

The committee overview says the standard is designed to support a royalty-free licensing baseline. The ITU work item exposes a declared-patent page. Those two facts are both public and they are not a license opinion. The software repositories carry their own licenses (the ONNX export tree uses Apache and MIT files). The text of the standard is copyrighted by ISO, IEC, and ITU.
