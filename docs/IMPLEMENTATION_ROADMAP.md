# 30-day implementation roadmap

**Status:** CX-002 delivered the decision API; CX-003/CX-003B published versioned statistical baselines and dataset evidence. CX-004 cloud-only training infrastructure and an opt-in remote classifier adapter are complete; cloud experiments and endpoint deployment are pending. Prioritize human adjudication and broader support for rare outcomes before production routing claims. See the [cloud experiment and integration plan](research/TRANSFORMER_EXPERIMENT_PLAN.md).

## Priorities

- **P0:** required for a credible MVP and reproducible release.
- **P1:** add only after P0 acceptance and measured need.
- **Stretch:** omit if it threatens a working deployment and evidence.

| Days | Milestone and dependencies | Acceptance criteria / deliverables | Test/evidence requirements | Risks and mitigation |
|---|---|---|---|---|
| 1–3 | Repository/product decisions; no code dependency | Confirm MVP workflow, language/runtime, dataset scope, license, official event rules and resource constraints. Keep docs aligned. | Decision log; reproducible environment inventory; no unsupported claims. | Scope creep; choose one representative task family and measurable success criterion. |
| 4–7 | P0 decision API and later provider abstraction | Local classification and routing endpoints validate input and return typed decisions. Add OpenAI-compatible chat completion with a real provider adapter. | API contract and invalid input tests, local startup check. Gate any paid provider tests. | Provider key access and API compatibility. Build decision contracts first. |
| 8–10 | P0 rules policy and trace schema; depends on API skeleton | Explainable rule decision, confidence/abstain representation, manual override, bounded timeout and structured redacted trace. | Unit tests for precedence/fallback; secret-redaction and trace schema tests. | Overdesigned policy; keep initial label set small. |
| 11–14 | P0 baseline dataset and rules/TF-IDF evaluation; depends on data provenance and trace | Licensed, deduplicated, grouped split; rules and TF-IDF + Logistic Regression evaluated on fixed holdout with manifest. | Data leak checks; macro F1/calibration/confusion; deterministic offline rerun. | No valid data or labels; use a small participant-authored dataset, state limits, defer ML claims. |
| 15–18 | P0 context baseline and topic switch cases; depends on context contract | Full-history and simple selected-context paths; source-linked topic records; continue/new/restore/cross-topic/ambiguous behavior with safe abstention. | Multi-topic and tenant isolation tests; token and required-fact accounting. | Omission or privacy leakage; authorization before retrieval, provenance and full-context fallback. |
| 19–21 | P0 adaptive router and provider adapter; depends on measured baselines, budget availability | Configurable static/rule router across at least two eligible paths (local/mock counts only as simulated); pinned override and safe failure behavior. | Contract and failure tests; compare same requests and include decision overhead. No paid experiment without explicit budget authorization. | Classifier overhead or routing errors; threshold gate and disable switch. |
| 22–24 | P0 evaluation/verification policy; depends on route and task success rubric | Evaluation runner reports complete cost/latency/quality, unsuccessful calls, verification and escalation. Select verifier only under declared policy/budget. | Repeated/paired run manifests, ablations, failure-path coverage. Distinguish measured vs simulated. | Automated judge bias or extra cost; deterministic checks first and blind human spot checks. |
| 25–27 | P0 packaging, docs and CI; depends on working local flow | One-command documented local quickstart, pinned dependencies, CI for formatting/lint/type/tests, sample config with placeholders. | Clean setup in a fresh environment; CI results recorded; no credentials/data artifacts in Git. | Python 3.13 dependency gaps; choose supported matrix or document tested version. |
| 28–30 | P0 release readiness and competition submission; depends on participant approval and verified requirements | Reproducible runnable release/demo; repository and evidence pack complete; deployment only if a safe authorized target and credentials exist. Participant reviews changes before commit/push/deploy where required. | Clean git diff, end-to-end demo, submission checklist verified against official rules, artifacts linked and limitations stated. | Deployment spend, unverified requirements or weak evidence; ship local reproducible release, flag pending items and avoid fabricated completion. |

## Essential MVP feature set

1. OpenAI-compatible single-request ingress with auth/config boundaries.
2. Transparent rules classifier and safe manual route override.
3. Provider adapter interface, bounded timeout/error/fallback handling.
4. A measurable full-context comparator and simple context-selection path with source/provenance and topic-switch cases.
5. Structured privacy-aware traces and evaluation runner.
6. Same-task static-versus-adaptive comparison reporting quality, complete overhead and cost per success.
7. Reproducible local setup, tests, license decision, docs and runnable demo.

## Optional stretch goals

- TF-IDF + Logistic Regression model and calibrated abstention, if provenance-valid labeled data exists.
- Hosted Jev/JEV adapter after official service, terms, price/data handling, schema and contract tests are verified.
- Fine-tuned transformer, PEFT, INT8 comparison only if hardware/data/budget and MVP results justify them.
- Framework integrations (OpenAI Agents SDK, LangGraph), enterprise auth/tenancy and shared persistence.
- Live deployment, dashboard, streaming, multimodal routing or advanced multi-agent patterns.

## Deployment milestones

- **Local:** reproducible install/run, mock mode, contract tests and sample config.
- **Preview:** only after auth, rate limiting, tenant/privacy boundary, provider secret handling, cost cap, health and rollback are reviewed.
- **Public release:** license and third-party assets confirmed; documented threat/privacy model; tagged reproducible build; changelog and known limitations.
- **Live service:** optional. Budget, credentials, data retention and service operator responsibilities require participant choice; no external compute or paid deployment is authorized by this roadmap.

## Competition milestones

Competition rubric/mandatory artifacts below were participant-supplied, not verified. Before relying on them: locate official rules, submission deadline, license/IP provisions, team/solo rules, required use of Codex, demo format and repository visibility policy; archive source/date and reconcile checklist. Build authentic commit history through actual reviewed work, never synthetic commits. Capture real prompts, workflow/tool/model metadata where available, and leave unavailable metadata pending. Produce a short demo script only after functionality works.

## Exit criteria

Pause feature scope if the representative workload, quality metric, or data provenance is not ready. The MVP is ready when offline rerun reproduces core metrics, the demo exercises a working path, all failure/quality caveats are visible, the fresh setup passes, and release/submission claims match recorded artifacts.
