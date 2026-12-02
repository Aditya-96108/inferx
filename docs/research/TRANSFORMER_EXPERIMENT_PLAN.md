# CX-004 transformer experiment plan

**Status:** planned, no weights downloaded or deep learning framework installed in CX-003B. Publisher cards consulted 2026-12-03.

| English candidate | Availability and license | Size and intended trial |
| --- | --- | --- |
| [DistilBERT base uncased](https://huggingface.co/distilbert/distilbert-base-uncased) | Public Safetensors, Apache 2.0 | 67M parameters, roughly 268 MB FP32 weights. First full fine-tuning reference if explicitly approved. |
| [all-MiniLM-L6-v2](https://huggingface.co/sentence-transformers/all-MiniLM-L6-v2) | Public Safetensors, Apache 2.0 | 22.7M parameters, about 91 MB FP32 weights. Start with frozen embeddings and a linear head as the smaller CPU reference. Test fine-tuning only after this comparison. |
| [ModernBERT-base](https://huggingface.co/answerdotai/ModernBERT-base) | Public Safetensors, Apache 2.0 | Approx. 149M parameters in the [publisher paper](https://arxiv.org/abs/2412.13663), roughly 596 MB FP32 weights. Defer pending a long-input need and hardware budget. |

## Controlled protocol

1. Adjudicate the review set and add source-diverse independent examples, especially research, data analysis and ambiguity. Keep the v3 test as a historical comparison. Use a fresh confirmatory holdout if CX-003B observations inform label policy. Preserve source, conversation and paraphrase groups. Pin model/tokenizer revisions and source checksums.
2. Use each publisher tokenizer, initially 128 tokens with dynamic padding. Compare a message-only arm against up to two bounded preceding turns, reserving the final tokens for the target message. Record truncation rate by slice. Trial 256 only if validation shows missing context.
3. Use a six-way domain head on unambiguous valid requests with separate ambiguity and OOD heads only when those targets have enough independent labels. For an eight-outcome controlled reference use cross-entropy with weights fit on train. Keep intent and complexity scope separate.
4. Fit frozen MiniLM embeddings plus LR, then full DistilBERT on GPU if approved, with 2–3 epochs, early stopping, a small learning-rate grid and three fixed seeds. Compare a parameter-efficient DistilBERT adapter, such as LoRA on attention projections, only if memory or training time warrants it. Use matched data, token limits, validation criteria and output heads.
5. Report comparable macro F1, per-class P/R, confusion matrices, confidence calibration, OOD and ambiguity P/R, selective risk, source and challenge slices, classifier latency, throughput, memory and size. Calibrate only on validation. Predefine minimum challenge performance and coverage before running final test.
6. Export a trained candidate to ONNX and verify tokenization and logits against the original model on representative fixtures. Benchmark batch-1 CPU FP32 and dynamic INT8 with the same tokenizer, measured hardware, concurrency and validation threshold policy. Quantization is feasible to test but operator support and parity must be measured. See [ONNX Runtime transformer tools](https://github.com/microsoft/onnxruntime/blob/main/onnxruntime/python/tools/transformers/README.md).

## Resource estimates, not measurements

FP32 weight storage above is approximately four bytes per parameter. Model download plus caches and output artifacts require additional disk. Budget roughly 8–16 GB host RAM for a CPU smoke run with frozen MiniLM, and start timing on a 100-row subset. For full DistilBERT start with 8 GB GPU VRAM, batch 8 or less and mixed precision if supported. ModernBERT may need more than 8 GB depending on attention implementation, token length and optimizer. These are planning ranges, not verified minimums or promised training times. Measure peak memory and throughput on approved hardware before a full run.
