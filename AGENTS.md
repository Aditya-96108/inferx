# InferX engineering instructions

These instructions apply to the entire repository. Read this file before substantive work, and follow it unless the participant explicitly updates it. The participant's latest explicit instruction takes precedence. Ask for confirmation before spending money, using paid or external compute, changing the selected license, publishing or pushing, or taking destructive action.

## Mission

InferX is an open-source, ML-assisted inference gateway intended to reduce the cost and latency of successfully completed AI tasks while preserving measurable quality. It explores request classification, selective context assembly, routing, agent/tool orchestration and response verification. The mission is a hypothesis to evaluate, not a promise of savings.

## Architecture principles

- Start as a modular monolith with clear interfaces. Split services only when measured deployment, scaling, reliability or security needs justify the operational cost.
- Keep the OpenAI-compatible ingress, policy decisions, provider adapters, context handling and telemetry separable behind documented contracts.
- Make every router decision inspectable and overridable. Provide safe defaults, explicit fallbacks, confidence thresholds and a direct-routing escape hatch.
- Keep offline data preparation/training/evaluation separate from latency-sensitive online serving.
- Keep orchestration optional and bounded. Do not execute arbitrary tools, expose hidden reasoning, or silently broaden a request's authority.
- Treat conversation state as user-scoped data. Preserve multiple topics, source links, timestamps, unresolved references and cross-topic dependencies; retrieve only relevant, authorized context.
- Prefer the smallest measured design that meets the product acceptance criteria. Record significant architecture deviations and trade-offs.

## Coding conventions

- Use type hints, focused modules, explicit interfaces and descriptive names. Keep functions small and side effects visible.
- Validate external input at boundaries. Return compatible errors and stable request identifiers.
- Use structured configuration and dependency injection for models/providers. Never make a network call at import time.
- Keep comments useful and explain why where intent is not obvious. Follow existing formatter, lint and type-check configurations when present; add tools only with a documented need.
- Do not add heavy ML or infrastructure dependencies before an accepted implementation phase.

## Testing requirements

- Add or update focused unit tests for each behavior change; add contract tests for provider/API adapters and regression tests for reported defects.
- Add integration tests for routing, context isolation, tool boundaries, retries/timeouts and verification paths.
- Make tests deterministic, offline by default and independent of paid endpoints. Gate network tests and label them explicitly.
- Record commands and outcomes. Never report a test as run unless it was run; distinguish skipped, failed and unavailable checks.
- Verify formatting, linting, type checks and test suites that are configured before declaring an implementation done.

## Security and privacy

- Never hardcode credentials, print secrets or ask users to paste keys into source files. Use environment variables or a secret manager; commit only placeholders in `.env.example`.
- Apply authentication, authorization, tenant isolation, rate limits, input size limits and safe error handling at the gateway boundary.
- Treat prompts, retrieved context and tool output as untrusted data. Defend against prompt injection and cross-tenant context leakage.
- Minimize logged content. Redact secrets and personal data; make payload logging opt-in and document retention/access controls.
- Use allowlisted tools with least privilege, bounded arguments, timeouts and explicit user approval for consequential actions.
- Pin and review dependencies; do not disable TLS checks or weaken security controls to make a demo work.

## ML reproducibility and data integrity

- Record dataset origin, license/terms, version or immutable hash, collection date, preprocessing, label schema and known limitations before use.
- Keep train/validation/test splits deterministic and group related examples to prevent leakage. Deduplicate before splitting; never tune thresholds on test data.
- Record seeds, code revision, environment, dependency versions, hardware, model/tokenizer revisions, hyperparameters and training/evaluation commands.
- Save model cards and evaluation artifacts with provenance. Do not claim a model was trained, fine-tuned or deployed without artifacts and logs supporting that claim.
- Start with rules and a lightweight TF-IDF plus linear model. Add transformer or parameter-efficient fine-tuning only if held-out evidence shows a worthwhile benefit under measured resource limits.
- Treat any hosted classifier adapter as optional; verify API availability, terms, data handling, schema, reliability, cost and latency before integration.

## Cloud-only transformer and heavy ML work

- The participant's laptop is for lightweight development, repository work, API work and existing lightweight checks only. Never install PyTorch, CUDA, Transformers, Sentence Transformers, PEFT, ONNX Runtime or similar heavy frameworks locally. Never download pretrained weights, large datasets, model caches or training checkpoints to the laptop.
- Run transformer training, inference profiling, model downloads and large dataset preparation only in an approved cloud notebook/runtime. The supported reproducible path is the Colab/Kaggle GPU notebook in `notebooks/`; its training CLI rejects non-hosted and non-GPU execution.
- Never use paid cloud compute without explicit participant approval. Free-tier availability and quota are not guaranteed.
- Keep model/data artifacts in cloud storage only. Colab Drive persistence is approved for CX-004 after interactive user authorization; Kaggle outputs may be retained through a saved notebook version. For other durable destinations, obtain participant approval. Do not commit weights, caches, credentials or private runtime data, and never download them to the laptop.
- Keep transformer dependencies in `requirements-cloud.txt`; do not add them to default runtime/dev dependencies or lightweight CI.
- Remote inference is opt-in. Load credentials only from environment/secret management, require TLS except loopback tests, bound timeouts and request/response sizes, redact errors, report model versions and preserve a conservative documented fallback. Never expose credentials in source, logs or API responses.
- Apply this policy to all future InferX sessions, including inference optimization, JEV integration and deployment.
- JEV is an external, potentially billable decision provider. Never make live JEV calls or external benchmark calls without the participant's explicit approval for the concrete sample count and usage cap. An ignored `.env.local` may be loaded for local development, but check that it is Git-ignored before relying on it and never print its values.
- JEV and remote-classifier routes require `INFERX_SERVICE_API_KEY`; preserve `local-first` as the default. Keep each decision to one provider request with at most one bounded retry. Process-local limits do not form a global quota on serverless deployments; document and require provider-account spend/rate controls before public exposure.
- JEV questions return semantic suggestions only. Tool availability and execution permissions remain deterministic application policy and must never be inferred from a model answer.

## Benchmark integrity

- Keep measured, estimated, simulated and planned results explicitly labeled everywhere, including charts and README examples.
- Compare systems on identical requests, provider/model versions, generation settings, budgets and hardware where applicable. Randomize order or control provider drift.
- Report quality and cost together. Include classifier, orchestration, verification, retries, failures and context-processing overhead in end-to-end cost and latency.
- Define success before measurement; report confidence intervals or repeated runs for noisy results. Preserve raw inputs, outputs, traces and scripts subject to privacy/terms.
- Never state theoretical token savings as measured savings or omit low-quality failures from cost-per-success calculations.

## Documentation and evidence

- Keep architecture, methodology, roadmap and user-facing setup aligned with shipped behavior. Update relevant docs and evidence records whenever a significant change occurs.
- Cite authoritative sources for external capability and policy claims, with access date and scope. Separate verified facts, hypotheses, decisions and open questions.
- Record actual Codex lifecycle work, prompts/workflows and model metadata only when available. Never invent model, reasoning-effort, tool-use or activity metadata; mark unknown values pending participant confirmation.
- Keep submission checklist items as pending until evidence exists. A plan is not evidence of implementation or deployment.

## Git and changes to existing components

- Inspect status, history and the relevant files before editing. Preserve unrelated user changes; do not reset, discard or rewrite history.
- Use conventional, imperative commit subjects such as `docs: establish InferX planning baseline`. Do not commit or push unless the participant explicitly approves the concrete reviewed change.
- Modify existing components in place when that is the minimal coherent change. Explain and document compatibility impacts. Avoid duplicate files or parallel implementations without an explicit reason.
- Treat changes to this `AGENTS.md` as intentional and reviewable. Do not weaken its integrity, evidence or security requirements as incidental cleanup.

## Definition of done

A change is done when its acceptance criteria are met, focused checks have actually run and their results are recorded, docs and evidence reflect the behavior, security/data implications are reviewed, the diff is scoped and readable, and no fabricated claims remain. If a criterion cannot be met, state the concrete blocker and the remaining work instead of claiming completion.

## Capability labels

Every feature/result description must distinguish:

- **Measured** — produced by a recorded run with methodology and artifacts.
- **Estimated** — calculated from explicit assumptions, not observed end-to-end.
- **Simulated** — produced by a mock or model that does not exercise the real external capability.
- **Planned** — design intent that has not been implemented.
