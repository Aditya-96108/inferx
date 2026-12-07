# Codex SDLC coverage — CX-001

Status is per **this session**, not a claim about all future development.

| Lifecycle stage | CX-001 status | Evidence / boundary |
|---|---|---|
| Problem discovery | Complete for initial desk analysis | Product vision and problem analysis created. User interviews and workload validation remain pending. |
| Requirements | Partial | Participant-supplied product brief and competition checklist captured; official rules and acceptance thresholds not independently confirmed. |
| Planning | Complete for initial plan | 30-day roadmap proposed; needs participant decisions and date/resource baseline. |
| Architecture/design | Complete for proposed design | System design and three initial ADRs recorded; implementation and API contracts remain pending. |
| Implementation | Not started | No runtime/product code changed. |
| Testing/QA | Not performed | No tests requested or run; no implementation exists. |
| ML/data | Not started | No dataset chosen or downloaded; no dependencies installed, model trained or hardware benchmark run. |
| Benchmarking | Protocol proposed only | No measured, simulated or estimated product result produced. |
| Security/privacy review | Planning controls documented | No implemented system or threat model has been tested. |
| Deployment/release | Not started | No build, deployment, release or publish action. |
| Maintenance/submission | Not started | Official competition requirements and final artifact expectations remain unverified. |

## Codex role

Codex assisted repository/environment inspection, primary-source research, product/architecture/experiment/roadmap planning and documentation editing in a single-agent session. No sub-agents were used. Available product/tool output did not expose model name or reasoning effort; see [MODEL_USAGE.md](MODEL_USAGE.md). This session does not claim complete lifecycle coverage.

## CX-002 coverage

| Stage | Observed work |
| --- | --- |
| Requirements and design | Reconciled the API-first roadmap with the decision-only endpoints. Recorded MIT approval and separated online serving from offline evaluation. |
| Implementation | Implemented FastAPI endpoints, typed request and decision contracts, deterministic classification, registries, routing and traces. |
| Verification | Passed 27 automated tests, static and formatting checks, and localhost HTTP checks on Python 3.13.12 and 3.12.12. |
| Data and benchmarking | Versioned 156 synthetic examples. Evaluated a 78-item frozen split and saved measured results. |
| CI and release | Configured a Python 3.12 push and PR workflow. See the session record for remote verification. Public deployment and competition submission are pending. |

## CX-003 coverage

Implemented split validation, CPU training, a versioned heuristic, a JSON inference adapter and opt-in API configuration. Ran a reproducibility check, paired evaluation, 34 local tests, lint, static checks and CI-equivalent smoke commands. Observed remote CI success for the published CX-002 revision. CX-003 remains local. See [session evidence](sessions/CX-003.md).

## CX-003B coverage

Published CX-003 after a separate reproduction, safety review and verification. Verified its remote workflow. Built and measured the CX-003B dataset and statistical classifiers locally, added an optional API adapter and prepared a participant review export. Human review and transformer implementation are pending. [CX-003B evidence](sessions/CX-003B.md)

## CX-004 coverage

Verified CX-003B publication and remote CI. Inspected the v3 data/risks and workstation resources. Updated `AGENTS.md` with the participant's cloud-only restriction; prepared pinned cloud-only MiniLM/DistilBERT/LoRA scripts and notebook, a standard-library remote classifier adapter, ADR and documentation. Added lightweight tests; no heavy local dependency, weight, dataset or training workload was run. Cloud training, model storage and endpoint deployment remain pending. See [CX-004 evidence](sessions/CX-004.md).

## CX-004R coverage

Repaired cloud notebook bootstrap to preserve provider-native CUDA PyTorch, install explicit project/cloud dependencies without editable `uv_build`, detect package changes requiring a kernel restart, configure repository/PYTHONPATH/cache paths, verify APIs and CUDA in kernel and subprocess, and use temporary artifact storage by default with guarded optional Drive fallback. Added independent checked experiment cells, DistilBERT/LoRA smoke checkpoint checks, safe results-only export/download, and regression tests. Static/local verification is recorded in [CX-004R evidence](sessions/CX-004R.md); fresh Colab/Kaggle GPU execution remains pending. No local heavy packages/weights/datasets or training were used.
