# InferX system design

**Status:** CX-002 implements the decision-only FastAPI slice described below. The full architecture remains proposed.

## CX-002 implementation

The single Python service validates inputs, classifies by rules, selects typed agent and capability entries, and returns a route recommendation or abstention. A generated UUID correlates structured errors and decision metadata. Context is accepted as bounded input and stays request-local. The rules inspect the current message and flag a limited set of unresolved references. Offline tools live under `experiments/`. Chat completion/provider execution remains deferred; the later CX-004 and CX-005 work adds separate opt-in remote classification and typed decision adapters. The development service binds to loopback in the documented command.

CX-003 keeps the original rules as the API default and exposes an expanded heuristic and an offline-trained linear classifier by startup configuration. The linear model uses a bounded, schema-validated JSON artifact and pure Python inference. Invalid classifier configuration fails startup. See the [classifier model card](CLASSIFIER_MODEL_CARD.md).

CX-003B adds a third opt-in statistical adapter. It keeps confidence, ambiguity, OOD and acceptance separate at the API boundary. Unknown requests can be rejected for insufficient evidence without asserting OOD. See [ADR-0004](decisions/ADR-0004-classification-and-abstention.md).

CX-004 adds an opt-in, standard-library-only remote classifier adapter. It sends bounded validated inputs to a configured HTTPS `/v1/classify` endpoint, supports environment-based bearer authentication, bounded timeouts, explicit rules fallback and model-version reporting. The local default remains `rules-v1`. `/v1/model` reports selected model ID and whether execution is local or remote; `/ready` validates local service configuration but does not probe the remote model. Training code is isolated to the cloud-only notebook and optional requirements.

CX-005 adds `/v1/decision`, a provider-independent interface that adapts all existing classifiers and optionally uses Vercel AI Gateway's native typed Jev endpoint. `local-first` is the default. `jev-only` and validation-threshold hybrid routing are opt-in and require a service API key; tool recommendations remain suggestions only. The application does not implement a global budget or serverless-safe rate limiter, so those must be enforced at the gateway and deployment edge before public exposure. The benchmark harness is implemented but live provider measurements are pending approval.

## Design goals

- OpenAI-compatible ingress and direct route override.
- Explicit, bounded, inspectable policy over classification, context, orchestration, model choice and selective verification.
- Optimize measured cost/latency per successful task subject to quality, privacy and reliability constraints.
- Keep online serving lean and independent from offline training/evaluation.
- Run a rules-only baseline without accelerator or heavyweight ML packages.

## Logical architecture

```mermaid
flowchart LR
    Client[SDK / application] --> Auth[Gateway: auth, quotas, validation]
    Auth --> API[OpenAI-compatible API]
    API --> Trace[Execution trace / metrics]
    API --> Intel[Request intelligence]
    Intel --> Rules[Rule baseline]
    Intel --> ML[TF-IDF + Logistic Regression]
    Intel --> Remote[Optional hosted transformer classifier]
    Intel --> Jev[Opt-in typed Jev decisions]
    Rules --> Cal[Confidence calibration + ambiguity policy]
    ML --> Cal
    Remote --> Cal
    Jev --> Cal
    Cal --> Context[Topic-aware context selector]
    Context --> Prompt[Dynamic prompt assembly]
    Prompt --> Registry[Agent/tool registry, allowlisted]
    Registry --> Route[Adaptive model router]
    Route --> Provider[Provider adapters / model backends]
    Provider --> Verify[Selective verifier / escalation]
    Verify --> Respond[Response + usage metadata]
    Verify --> Route
    Respond --> Trace
    Trace --> Eval[Evaluation and benchmark engine]
    Offline[Offline data curation, train, calibrate, evaluate] --> Rules
    Offline --> ML
    Cloud[Colab / Kaggle GPU: optional training only] --> Remote
    Offline --> Eval
    SDK[Developer SDK / enterprise integration] --> API
    Deploy[Packaging, CI/CD, deploy] -. ships .-> API
```

## Request path

1. **Gateway:** authenticate the caller, enforce tenant scope and quotas, validate the OpenAI-compatible request and attach a trace/request ID. Apply timeouts and size limits before classification.
2. **Request intelligence:** extract task kind, complexity cues, constraints, modality, risk and continuation signals. Begin with auditable rules. Optional learned classifiers return a schema-validated label distribution, calibrated confidence and model version.
3. **Ambiguity policy:** preserve top candidate interpretations and confidence. Route only above a validation-set threshold; otherwise use a conservative fallback, ask for clarification when supported, or respect caller-pinned model/context policy.
4. **Context selection:** retrieve user-authorized current-topic state, relevant prior facts and cross-topic dependencies. Track provenance, timestamp and confidence. Exclude stale, unrelated or other-tenant material. Keep a full-context baseline and an opt-out.
5. **Prompt assembly:** include task, explicit user constraints, selected source-linked context and tool contracts. Bound token budget. Record selected item IDs and token estimates/counts, with content redaction by default.
6. **Agent/tool registry:** invoke only registered capabilities whose policy and caller authorization allow them. Tools have bounded inputs, deadlines, typed outputs and side-effect controls. Agent execution is optional; simple completion remains a first-class path.
7. **Model routing:** choose an eligible provider/model based on task, quality floor, price/latency budget, availability, privacy/region policy and context fit. Support manual override and fallback. Use actual usage/pricing metadata when available; label estimates clearly.
8. **Verification:** choose a verifier only when expected value exceeds its cost or a policy requires it. Use deterministic checks where possible, otherwise an independent rubric/model. Escalate within a bounded budget; do not loop without a stopping condition.
9. **Response and trace:** return compatible output and stable errors. Emit a structured decision trace with route, policy/model versions, confidence, selected context IDs, tool/verification steps, timings, usage, retries and final status. Avoid chain-of-thought and raw prompt logging.
10. **Evaluation:** offline evaluation replays fixed data against baselines. Online aggregate telemetry supports monitoring only with privacy controls; do not silently train on customer data.

## Component contracts

| Component | Contract and key outputs | Failure behavior |
|---|---|---|
| API gateway | Compatible request/response, auth context, limits, request ID | Stable 4xx/5xx error; no provider call before auth/validation |
| Classifier interface | Labels, calibrated scores, abstention, implementation/version, latency | Rules or conservative fallback; do not assume confidence means correctness |
| Context selector | Authorized, source-linked items, topic IDs, token budget, exclusion rationale | Empty/minimal safe context; never cross tenant; optional direct full-history path |
| Provider adapter | Normalized completion, usage, timing, provider/model identity | Bounded retry/fallback; surface timeout and partial status |
| Tool registry | Typed tool metadata, permission and side-effect classification | Deny unknown tool; explicit approval where required |
| Verifier | Pass/fail/rubric and evidence pointers, verifier version, cost | Mark unverified or escalate once under budget; no silent claim of verification |
| Trace sink | Structured event with redaction and retention policy | Best-effort or fail-closed by security policy; never block completion on noncritical telemetry |

## Classification progression

1. **Rules:** transparent routing for explicit parameters, pinned models, obvious modes, size limits and known safety constraints.
2. **TF-IDF + Logistic Regression:** inexpensive text baseline; versioned vocabulary and label map; evaluate calibration and drift.
3. **Fine-tuned DistilBERT or lightweight encoder:** only if the lower-cost baseline misses acceptance criteria. Compare full fine-tuning with parameter-efficient tuning only when the selected model/training stack supports a fair, reproducible comparison.
4. **Jev adapter:** implemented as an opt-in typed `DecisionProvider` using Vercel AI Gateway's native evaluation API. It records the provider/model and optional provider confidence, token counts and cost, validates response types, and never treats tool suggestions as permissions. Live reliability, retention, costs for this account and decision quality remain unverified.

Training and threshold calibration use train/validation data only; online serving loads immutable model artifacts. Each model falls back to rules or abstention when unavailable. `local-first` remains the default. `jev-only` and `hybrid` are explicit modes; hybrid requires an operator-supplied validation-selected local threshold. Confidence values remain provider-specific. External decision routes require `INFERX_SERVICE_API_KEY`, and one incoming decision is bounded to two attempts. The service key does not provide a global rate or spend limit on serverless deployments.

Jev sends the bounded message and recent context to the configured provider endpoint. The adapter accepts only TLS to the Vercel AI Gateway evaluation URL, enforces time and response limits, retries at most once for transient HTTP/network failures, and returns redacted errors. Callers must configure gateway account budgets and platform rate limits before public exposure. No live provider request has been made in CX-005.

### Cloud-only transformer and remote-serving boundary

Transformer weights, training, embedding extraction and profiling stay in a participant-approved cloud GPU runtime; the laptop and default CI remain lightweight. The remote adapter accepts only configured HTTPS endpoints (loopback HTTP is limited to tests), uses an environment secret, enforces a finite timeout and a response byte limit, validates the existing `Classification` schema, and never logs credentials or payloads. The default unavailable-service policy falls back to local `rules-v1`; deployments may choose `error`. This fallback can reduce semantic quality and is identified in the explanation. Model version is surfaced in `classifier_id` and `GET /v1/model`. No inference service is provisioned by this repository.

## Context and topic model

Represent conversation state as a set of simultaneous topic records, not one “current topic” summary. Each topic has stable ID, short title, user-visible summary, source turn references, entities/decisions/open questions, timestamp, sensitivity/access scope and confidence. A switch resolver predicts `continue`, `new_topic`, `restore_topic`, `cross_topic_link` or `ambiguous`, plus candidate topics and evidence. Preserve links between topics. For ambiguous pronouns, defer action or request clarification. Context ranking combines explicit user pinning, recency, semantic relevance, dependency edges and token budget; safety/tenant filtering precedes ranking. Summaries are derived caches with source pointers, not sole truth.

## Offline versus online separation

```mermaid
flowchart TB
    Sources[Licensed and provenance-recorded data] --> Curate[Deduplicate, label, split, audit]
    Curate --> Train[Train rules / ML / optional transformer]
    Train --> Calibrate[Validate and calibrate thresholds]
    Calibrate --> Artifact[Versioned artifact + model card]
    Artifact --> Release[Review and signed release]
    Release --> Serve[Online gateway loads read-only version]
    Serve --> Trace[Redacted execution telemetry]
    Trace --> Aggregate[Approved aggregate export]
    Aggregate -. explicit review, no automatic training .-> Curate
```

## Deployment shape

MVP: one modular service and optional local model artifact; external providers connect through adapters. Training/evaluation are CLI jobs, not online request handlers. Add a database only when state persistence requires it; choose in-memory state as a local/dev adapter. Container packaging and CI/CD follow a reproducible local run. Enterprise auth, shared state, multitenancy, key management and deployment recipes are stretch scope after the single-tenant baseline.

## Trade-offs

- More stages may save generation cost but increase per-request latency, complexity and failure surfaces.
- Smaller context reduces tokens but can omit a critical fact; keep source pointers, direct mode and evaluation of fact recall.
- Learned classification can handle semantic variation but requires labeled data, inference resources, monitoring and calibration; compare against rules before adopting.
- Verification can catch errors but adds a second cost and may agree incorrectly; prefer deterministic checks and measure marginal value.
- Framework integration widens adoption but creates version/compatibility burden; define small adapters and avoid framework-specific core state.
- Detailed traces improve diagnosis but create privacy risk; default to metadata, redaction and configurable retention.

## Major failure scenarios and controls

| Scenario | Control / fallback |
|---|---|
| Misclassified difficult request routed to weak model | Confidence threshold, quality floors, route override, selective verification, bounded escalation and route-regret evaluation |
| Ambiguous switch restores wrong topic | Maintain candidates and links; abstain or clarify; test topic restoration, pronouns and cross-topic references |
| Context omission or stale summary | Provenance links, time decay, source fact recall tests, user pinning and full-context comparator |
| Cross-user or cross-tenant memory leak | Authorization filtering before retrieval, scoped IDs, isolation tests and minimal telemetry |
| Prompt injection through user/retrieved/tool text | Treat content as data, constrain tools, isolate instructions, validate tool results and require approval for consequential side effects |
| Provider outage, throttling or model drift | Timeouts, bounded retries, policy-approved fallback and version/health telemetry |
| Classifier/Jev service unavailable or changed schema | Contract validation, immutable adapter version, rules fallback, explicit service health and no fail-open privilege expansion |
| Tool loop or verification loop inflates cost | Step/time/token budgets, loop detection, maximum escalation count and cost ceiling |
| Telemetry contains secret or personal data | Metadata-first tracing, redaction, opt-in content capture, retention controls and access audit |
| Routing overhead exceeds savings | Include all stages in end-to-end benchmark; disable unhelpful stages by policy |

## Open architecture decisions

- The foundation uses Python 3.12 as the target and FastAPI. Review runtime dependency support before adopting the ML stack.
- Persistence format and default storage lifecycle for topic state.
- Pricing source and how to treat provider caching/discounts.
- Exact meaning and suitability of “JEV” / Jev adapter.
- Dependency, model and data license compatibility under the approved MIT license.
- Deployment target and CI provider, after participant priorities and hardware constraints are known.
