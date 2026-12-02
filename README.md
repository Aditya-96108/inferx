# InferX

InferX is a planned, open-source AI inference gateway exploring how request classification, context selection, model routing, orchestration and selective verification can work together to reduce the cost and latency of successful AI tasks while maintaining measured output quality.

**Status:** CX-002 provides a local classification and routing API, a synthetic dataset and a measured rules benchmark. The API returns routing recommendations. Provider execution, tool execution and chat completions are planned.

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

## Local development

Install uv and use Python 3.12. If it is missing, `uv python install 3.12` installs a separate managed interpreter. Read [AGENTS.md](AGENTS.md) before substantive contributions. Run these commands from the repository root.

```powershell
$env:UV_PROJECT_ENVIRONMENT = ".venv-py312"
uv sync --locked --python 3.12
uv run --locked uvicorn inferx.api:app --host 127.0.0.1 --port 8000
```

Open [interactive API documentation](http://127.0.0.1:8000/docs). In another PowerShell window:

```powershell
Invoke-RestMethod http://127.0.0.1:8000/v1/classify -Method Post -ContentType 'application/json' -Body '{"message":"Explain Python decorators."}'
Invoke-RestMethod http://127.0.0.1:8000/v1/route -Method Post -ContentType 'application/json' -Body '{"message":"Can you fix it?"}'
```

The API also exposes `GET /health`, `GET /ready` and `GET /v1/agents`. Payloads accept a message, an optional conversation ID and optional recent context. Rules currently examine the message and abstain on detected unresolved references. An ambiguous route returns `clarify`. An unsupported route returns `abstain`.

```powershell
uv run --locked pytest
uv run --locked ruff check .
uv run --locked ruff format --check .
uv run --locked mypy
uv run --locked python -m experiments.evaluate --split dev --repeats 1
uv run --locked python -m experiments.evaluate --split frozen --repeats 20 --json docs/benchmarks/baseline-rerun.json --markdown docs/benchmarks/baseline-rerun.md
```

See the [Python 3.12 benchmark and error analysis](docs/benchmarks/BASELINE_RESULTS_PY312.md), [original Python 3.13 report](docs/benchmarks/BASELINE_RESULTS.md), and [dataset](data/baseline-v1/README.md). Set `UV_PROJECT_ENVIRONMENT` in each PowerShell session to use the same isolated environment.

## Configuration and secrets

Run the development service on loopback. Public exposure requires authentication, rate limits and operational controls. The API issues request IDs, validates message and body sizes, and emits decision metadata through the `inferx.decisions` logger when INFO logging is enabled. It avoids recording prompt and conversation contents. Future integrations must read credentials from environment variables or a secret manager.

## License

The participant confirmed [MIT](LICENSE) in [ADR-0003](docs/architecture/decisions/ADR-0003-license-and-release.md). Review future dependencies, model weights and datasets for compatible terms.

## Competition and project status

Competition requirements in the project brief are participant-supplied and have not been independently verified. See the [competition checklist](docs/codex/COMPETITION_CHECKLIST.md). This project does not yet claim compliance, public deployment or benchmark results.
