# InferX

InferX is a planned, open-source AI inference gateway exploring how request classification, context selection, model routing, orchestration and selective verification can work together to reduce the cost and latency of successful AI tasks while maintaining measured output quality.

**Status: planning baseline.** The current repository contains project planning documentation; it does not yet contain a runnable gateway, trained model, benchmark results or deployment. No savings or quality claims have been measured.

## Why explore this?

Applications often choose a model statically, send broad conversation history on every turn, and evaluate routing, context and response quality in separate places. These choices can waste tokens or send a task to a model that is too weak or unnecessarily expensive. Whether a unified, observable policy can improve completed-task economics is a hypothesis InferX must test against existing routing and agent tools.

## Project documents

- [Product vision](docs/PRODUCT_VISION.md)
- [Problem analysis and competitive landscape](docs/research/PROBLEM_ANALYSIS.md)
- [System design](docs/architecture/SYSTEM_DESIGN.md)
- [Proposed source tree](docs/architecture/PROPOSED_STRUCTURE.md)
- [Benchmark methodology](docs/benchmarks/METHODOLOGY.md)
- [30-day roadmap](docs/IMPLEMENTATION_ROADMAP.md)
- [Architecture decisions](docs/architecture/decisions/)
- [Codex evidence index](docs/codex/EVIDENCE_INDEX.md)
- [Repository instructions](AGENTS.md)

## Intended MVP

The first implementation should prioritize an OpenAI-compatible API path, explicit and inspectable rule-based routing, a measured context-selection baseline, provider adapters, safe direct-route override, traceable cost/latency/quality evaluation, and reproducible local setup. Learned classifiers and advanced orchestration are gated on evidence and resource availability.

## Development

No installable application or development command is defined yet. See [the roadmap](docs/IMPLEMENTATION_ROADMAP.md) for staged implementation and acceptance criteria. Read AGENTS.md before substantive contributions.

## Configuration and secrets

No provider credentials are required to read the planning documentation. Future integrations must read credentials from environment variables or a secret manager. Never commit real configuration secrets.

## License

The existing MIT license is pending participant confirmation. See [ADR-0003](docs/architecture/decisions/ADR-0003-license-and-release.md).

## Competition and project status

Competition requirements in the project brief are participant-supplied and have not been independently verified. See the [competition checklist](docs/codex/COMPETITION_CHECKLIST.md). This project does not yet claim compliance, public deployment or benchmark results.
