# ADR-0005: Cloud-only transformer experiments and opt-in remote inference

- **Status:** Accepted for CX-004 implementation; no cloud training or service deployment has occurred.
- **Date:** 2026-12-03

## Context

The participant's 12th Gen Intel i5-1240P laptop exposes 7.7 GiB RAM, 79.8 GiB free disk and no accessible `nvidia-smi`. Installing PyTorch and transformer stacks or placing checkpoints/caches there would violate the participant's explicit cloud-only compute preference. The six/eight-outcome v3 task also remains research-limited by source confounding, three labels with eight training rows, an unreviewed adjudication CSV and a synthetic challenge slice.

## Decision

Keep transformer weights, heavy dependencies, dataset preparation, training and performance profiling in a disposable Colab/Kaggle GPU runtime. Pin source model revisions and cloud package versions. Check GPU presence before package/model downloads. Keep all weights and caches out of GitHub and local development; do not write to Drive, model hubs or paid infrastructure without separate approval. Execute no ONNX or INT8 work in CX-004.

Add a small cloud-only Python runner for frozen MiniLM embeddings plus a Logistic Regression head, full DistilBERT fine-tuning and LoRA. Run an engineering smoke test before full training. Keep model selection/calibration on validation and compare with existing statistical results only when dataset hashes and ordered test IDs match. Do not modify v3 or manufacture minority examples; await independent authorship/adjudication before claiming stronger coverage.

Keep the InferX API lightweight. Transformers are served via an explicit standard-library remote adapter configured by environment variables. Require HTTPS outside loopback tests, require an environment-injected bearer key for environment-based configuration, bound timeout and response size, reject redirects, validate the response schema, report model version, and support explicit rules fallback or error behavior. The default classifier is unchanged. No remote endpoint is provisioned by this decision.

## Consequences

- Existing laptop Python environments, lockfile and CI do not gain heavy packages.
- Free GPU availability and resource sizes vary; a cloud run may need smaller batches or be deferred.
- Remote inference adds latency and a privacy/availability boundary. The default fallback may reduce classification quality and is disclosed.
- Cloud model artifacts are ephemeral until the participant approves a concrete storage/service destination.
- A single eight-way head is kept only for comparison against the historical target; independent ambiguity/OOD heads require better labels.

## Verification evidence

See [CX-004 session evidence](../../codex/sessions/CX-004.md), [cloud execution guide](../../research/CLOUD_EXECUTION.md), and the [cloud notebook](../../../notebooks/CX004_cloud_transformers.ipynb). Actual training numbers remain pending a participant-run notebook session.
