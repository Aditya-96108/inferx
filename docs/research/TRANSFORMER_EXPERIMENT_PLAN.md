# CX-004 cloud transformer experiment plan

**Status:** cloud-only experiment code and notebook are implemented and publishable. No transformer weights were downloaded and no cloud training was executed in CX-004. Local laptop use is prohibited for heavy frameworks, model weights, large datasets, caches and training. The approved starting platforms are free Colab/Kaggle GPU runtimes, subject to availability. The participant approved CX-004 checkpoints and reports in Colab Drive after interactive authorization or in Kaggle notebook output; paid compute and other artifact destinations still require approval.

| English candidate | Availability and license | Size and intended trial |
| --- | --- | --- |
| [DistilBERT base uncased](https://huggingface.co/distilbert/distilbert-base-uncased) | Apache-2.0, Safetensors, DistilBertForMaskedLM base architecture; 66,985,530 parameters. Exact revision `12040accade4e8a0f71eabdb258fecc2e7e948be`. The selected Safetensors file is 268 MB. |
| [all-MiniLM-L6-v2](https://huggingface.co/sentence-transformers/all-MiniLM-L6-v2) | Apache-2.0, BertModel sentence encoder; 22,713,216 F32 parameters. Exact revision `1110a243fdf4706b3f48f1d95db1a4f5529b4d41`. Its weights are about 91 MB. Start with frozen embeddings and a trained Logistic Regression head. |
| [ModernBERT-base](https://huggingface.co/answerdotai/ModernBERT-base) | Public Safetensors, Apache 2.0 | Approx. 149M parameters in the [publisher paper](https://arxiv.org/abs/2412.13663), roughly 596 MB FP32 weights. Defer pending a long-input need and hardware budget. |

## Controlled protocol

1. Adjudicate the review set and add source-diverse independent examples, especially research, data analysis and ambiguity. Keep the v3 test as a historical comparison. Use a fresh confirmatory holdout if CX-003B observations inform label policy. Preserve source, conversation and paraphrase groups. Pin model/tokenizer revisions and source checksums.
2. Use each publisher tokenizer, initially 128 tokens with dynamic padding. Compare a message-only arm against up to two bounded preceding turns, reserving the final tokens for the target message. Record truncation rate by slice. Trial 256 only if validation shows missing context.
3. Use a six-way domain head on unambiguous valid requests with separate ambiguity and OOD heads only when those targets have enough independent labels. For an eight-outcome controlled reference use cross-entropy with weights fit on train. Keep intent and complexity scope separate.
4. Fit frozen MiniLM embeddings plus LR, then full DistilBERT on GPU if approved, with 2–3 epochs, early stopping, a small learning-rate grid and three fixed seeds. Compare a parameter-efficient DistilBERT adapter, such as LoRA on attention projections, only if memory or training time warrants it. Use matched data, token limits, validation criteria and output heads.
5. Report comparable macro F1, per-class P/R, confusion matrices, confidence calibration, OOD and ambiguity P/R, selective risk, source and challenge slices, classifier latency, throughput, memory and size. Calibrate only on validation. Predefine minimum challenge performance and coverage before running final test.
6. Export a trained candidate to ONNX and verify tokenization and logits against the original model on representative fixtures. Benchmark batch-1 CPU FP32 and dynamic INT8 with the same tokenizer, measured hardware, concurrency and validation threshold policy. Quantization is feasible to test but operator support and parity must be measured. See [ONNX Runtime transformer tools](https://github.com/microsoft/onnxruntime/blob/main/onnxruntime/python/tools/transformers/README.md).

## Cloud execution

- Open [`notebooks/CX004_cloud_transformers.ipynb`](../../notebooks/CX004_cloud_transformers.ipynb) in Colab or Kaggle, enable GPU, and run cells in order. It clones the public repository, checks GPU before package installation, installs the pinned optional cloud requirements, downloads the pinned dataset/model revisions remotely, runs a small training smoke test, then exposes MiniLM, weighted/unweighted DistilBERT and LoRA runs.
- `experiments/cloud_transformers.py` records package versions, repository/model/data revisions, loss curves, changed trainable parameters, validation-selected temperature/abstention, common-test metrics, memory, latency and checkpoints. It refuses execution outside Colab/Kaggle with a CUDA GPU. `experiments/compare_cloud_transformers.py` verifies test checksum and ID/order parity against the statistical reference.
- Each transformer run has a separate ID and can resume from its last complete epoch. Resume validates dataset and run configuration, then performs a weights-only warm restart; optimizer/scheduler state is not saved. MiniLM caches are separate from classifier result files.
- Colab Drive stores checkpoint and report artifacts after interactive user authorization. Kaggle uses `/kaggle/working` and requires saving a notebook version to retain outputs. A results-only ZIP exports JSON/CSV/Markdown manifests and metrics without weights, checkpoints, embedding caches or raw data. No model hub or inference service upload occurs.
- The fixed eight-outcome head is retained for a controlled comparison against the existing taxonomy. It does not establish independently validated ambiguity/OOD detection; expansion to separate heads waits for adjudicated, adequately supported targets.
- The final adjudicated review set is not used for epoch, temperature or abstention selection. Existing v3 data is small and source-confounded; human adjudication and independent rare-class coverage are prerequisites for strong generalization claims.

## Resource estimates, not measurements

FP32 weight storage above is approximately four bytes per parameter. Model download plus caches and outputs require additional cloud disk. The selected laptop has a 12th Gen Intel i5-1240P, 7.7 GiB RAM, 79.8 GiB free disk and no detected `nvidia-smi`; no training is planned locally. The notebook starts DistilBERT on a cloud GPU at batch 8, max sequence 128 and mixed precision; this is an initial setting, not a guaranteed fit. It instructs the participant to reduce batch size after an OOM and records the actual accelerator/memory. Free cloud GPU availability, VRAM and duration remain unknown until a notebook is run.

The notebook performs training/evaluation only in the cloud runtime. It prepares CX-005 ONNX and INT8 methodology but intentionally does not execute export or quantization in CX-004.
