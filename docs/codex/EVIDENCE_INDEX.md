# Codex evidence index

**Project state:** planning documentation created in CX-001; no application implementation, tests, training, benchmark, deployment or competition submission occurred in this session.

| Evidence area | Record | Status |
|---|---|---|
| Session activity and decisions | [CX-001 session record](sessions/CX-001.md) | Recorded from available conversation and tool output |
| Lifecycle coverage | [SDLC coverage](SDLC_COVERAGE.md) | Planning/research/design/docs complete for this session; later phases pending |
| Model metadata | [Model usage](MODEL_USAGE.md) | Product/model and reasoning-effort metadata unavailable; pending participant confirmation |
| Prompts/workflows | [Prompt log](PROMPT_LOG.md) | User's CX-001 brief recorded as faithful task summary; exact attachment available in environment path noted in session record |
| Competition artifacts | [Competition checklist](COMPETITION_CHECKLIST.md) | Participant-provided checklist, official verification pending |
| Architecture | [System design](../architecture/SYSTEM_DESIGN.md), [ADRs](../architecture/decisions/) | Proposed only |
| Benchmarks | [Methodology](../benchmarks/METHODOLOGY.md) | Protocol proposed; no result artifacts |

## Evidence integrity

Do not infer session model, reasoning effort, hidden tool calls, agent delegation or successful execution from product descriptions. Mark unavailable telemetry as pending participant confirmation. Keep measured, estimated, simulated and planned claims distinct. Update this index when a significant implementation, experiment, deployment or submission creates new evidence.

## CX-002 evidence

| Work | Evidence |
| --- | --- |
| Local implementation, commands, failures and verification | [CX-002 session](sessions/CX-002.md) |
| Participant brief | [CX-002 prompt](prompts/CX-002.txt) |
| Synthetic data and measured classification benchmark | [Dataset](../../data/baseline-v1/README.md), [report](../benchmarks/BASELINE_RESULTS.md), [JSON](../benchmarks/baseline-v1.json) |
| Python 3.12 local verification | [CX-002 session](sessions/CX-002.md), [measured rerun and error analysis](../benchmarks/BASELINE_RESULTS_PY312.md) |
| GitHub Actions | [Workflow](../../.github/workflows/ci.yml). See the session record for remote observations. |

## CX-003 evidence

- [Session and verification commands](sessions/CX-003.md)
- [Paired benchmark and raw predictions](../benchmarks/CLASSIFICATION_V2.md)
- [Model card](../architecture/CLASSIFIER_MODEL_CARD.md)
- [Dataset and leakage boundaries](../../data/classification-v2/README.md)

## CX-003B evidence

- [Session, publication verification and local checks](sessions/CX-003B.md)
- [Dataset selection, provenance and licenses](../research/DATASET_SELECTION.md)
- [Measured statistical comparison and confidence curves](../benchmarks/CLASSIFICATION_V3.md)
- [Human review instructions](../../data/classification-v3/README.md)
- [Transformer experiment plan](../research/TRANSFORMER_EXPERIMENT_PLAN.md)

## CX-004 evidence

- [Session, implementation and pending cloud-run evidence](sessions/CX-004.md)
- [Dataset limitations and pre-training risk analysis](../research/PROBLEM_ANALYSIS.md#cx-004-classification-v3-experiment-risks)
- [Cloud execution and remote classifier configuration](../research/CLOUD_EXECUTION.md)
- [Colab/Kaggle notebook](../../notebooks/CX004_cloud_transformers.ipynb)
- [ADR-0005 cloud-only training and remote inference](../architecture/decisions/ADR-0005-cloud-transformers-and-remote-inference.md)

## CX-004R evidence

- [Colab/Kaggle runtime compatibility repair, tests and cloud-run limitations](sessions/CX-004R.md)
- [Repaired cloud notebook](../../notebooks/CX004_cloud_transformers.ipynb)
- [Cloud runtime dependency, storage and recovery instructions](../research/CLOUD_EXECUTION.md)

## CX-005 evidence

- [Vercel deployment fix, JEV adapter, local checks and pending approvals](sessions/CX-005.md)
- [JEV integration, configuration and LiteLLM investigation](../deployment/JEV_DECISIONS.md)
- [Paired decision benchmark and external-call approval protocol](../benchmarks/DECISION_PROVIDERS.md)
- [Vercel deployment verification instructions](../deployment/VERCEL.md)
