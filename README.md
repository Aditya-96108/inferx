# InferX

InferX is a planned, open-source AI inference gateway exploring how request classification, context selection, model routing, orchestration and selective verification can work together to reduce the cost and latency of successful AI tasks while maintaining measured output quality.

**Status:** InferX provides a local classification and routing API, versioned lightweight classifiers, an optional remote transformer classifier, and an opt-in typed-decision adapter for Vercel AI Gateway/Jev. The default remains local `rules-v1`; decisions and tool suggestions never execute tools. Live JEV access and external benchmarks remain unverified and require explicit approval.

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

## Vercel deployment

The FastAPI application is configured for Vercel's Python runtime through `tool.vercel.entrypoint`. Python 3.12 is selected by `.python-version`. The deployment excludes tests, experiment code, datasets, notebooks, caches and checkpoints while preserving any separately supplied classifier artifacts. See the [Vercel deployment notes](docs/deployment/VERCEL.md) for runtime and serverless filesystem constraints.

## Train and compare CPU classifiers

Run from the repository root with the locked development dependencies.

```powershell
$env:UV_PROJECT_ENVIRONMENT = ".venv-py312"
$env:OPENBLAS_NUM_THREADS = "1"
$env:OMP_NUM_THREADS = "1"
uv sync --locked --python 3.12
uv run --locked python -m experiments.train_classifier
uv run --locked python -m experiments.compare_classifiers --repeats 30 --output artifacts/comparison.json
```

Use the trained classifier in the same classification and routing endpoints:

```powershell
$env:INFERX_CLASSIFIER = "tfidf-logreg-v1"
$env:INFERX_MODEL_PATH = "artifacts/tfidf-logreg-v1.json"
uv run --locked uvicorn inferx.api:app --host 127.0.0.1 --port 8000
```

Use `heuristic-v2` for the expanded phrase rules, or `rules-v1` for the original default. Training and scoring are offline. Serving the exported JSON requires only the existing API dependencies. See the [paired benchmark](docs/benchmarks/CLASSIFICATION_V2.md), [dataset](data/classification-v2/README.md) and [model card](docs/architecture/CLASSIFIER_MODEL_CARD.md).

### CX-003B public-data experiment

The versioned dataset builder downloads under 9 MB of pinned public source files. It writes the splits and the 128-row human-review CSV under ignored `data/processed/classification-v3/`. See [source licenses](docs/research/DATASET_SELECTION.md) and [review instructions](data/classification-v3/README.md).

```powershell
$env:UV_PROJECT_ENVIRONMENT = ".venv-py312"
$env:OPENBLAS_NUM_THREADS = "1"
$env:OMP_NUM_THREADS = "1"
uv sync --locked --python 3.12
uv run --locked python -m experiments.dataset_v3 --download
uv run --locked python -m experiments.statistical_v3
```

Serve the validation-selected model only for local evaluation:

```powershell
$env:INFERX_CLASSIFIER = "statistical-v3"
$env:INFERX_MODEL_PATH = "artifacts/classification-v3/statistical-v3.json"
uv run --locked uvicorn inferx.api:app --host 127.0.0.1 --port 8000
```

In another window, send `{"message":"Where can I check my bank account balance?"}` to `POST /v1/route` to obtain a finance recommendation with a confidence estimate. A request with no learned features can return `abstention_reason: "no_features"` and `action: "abstain"`. Existing endpoints and the default rules remain supported. See the [comparison, curves and limitations](docs/benchmarks/CLASSIFICATION_V3.md).

### CX-004 cloud-only transformer experiments

Transformer packages, weights, caches and training are restricted to a Colab/Kaggle GPU runtime. Do not run the transformer notebook on the laptop. The repaired notebook preserves the provider's native CUDA PyTorch build, verifies dependency/API compatibility before data preparation, uses two rerunnable setup cells, and defaults to temporary cloud artifact/cache paths. Google Drive is optional and off by default; no credential propagation is required. If package installation changes the runtime, restart it and rerun the setup cells.

[![Open in Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/Aditya-96108/inferx/blob/383d46f4521bd3ed7fb3766c6342b92fac084786/notebooks/CX004_cloud_transformers.ipynb)

Open the [cloud execution guide](docs/research/CLOUD_EXECUTION.md) for setup and recovery instructions. The notebook includes GPU/import checks, separate DistilBERT and LoRA smokes, frozen MiniLM, DistilBERT weighted/unweighted runs, LoRA, profiling and paired evaluation. Temporary cloud storage may be deleted when the runtime expires; optional Drive/Kaggle persistence and checkpoint recovery are described in the guide. The results-only ZIP excludes weights, checkpoints, raw data and caches; a separate download cell is disabled by default. CX-004R has repaired the infrastructure, but a fresh cloud run is still required before claiming compatibility through actual training or reporting model results. ONNX/INT8 remains deferred.

### CX-005 typed decision provider

`POST /v1/decision` uses the provider-independent decision interface. `INFERX_ROUTING_MODE` defaults to `local-first`; optional `jev-only` and `hybrid` modes use Vercel AI Gateway's native `POST /v1/evaluate` API with typed Choice, Score and Boolean questions. The local classifier selection remains independently configurable through `INFERX_CLASSIFIER`. Hybrid mode requires an explicit validation-selected `INFERX_HYBRID_THRESHOLD`; local and Jev confidence values are recorded with provider identity and are never treated as interchangeable. Tool suggestions are not execution permissions.

The native request sends the message and bounded recent context to Vercel when a remote mode is enabled. Use only data permitted for that provider. `.env.local` is Git-ignored and loaded for local development; do not paste or print its values. Configure `AI_GATEWAY_API_KEY`, `JEV_MODEL=typesafe-ai/jev-1.14.0`, `JEV_API_URL=https://ai-gateway.vercel.sh/v1/evaluate`, `INFERX_ROUTING_MODE`, and a separate `INFERX_SERVICE_API_KEY` in your local secret file or deployment environment. Externally billed decision requests require the `X-InferX-Service-Key` header.

```powershell
$env:INFERX_ROUTING_MODE = "jev-only"
$env:INFERX_SERVICE_API_KEY = "<local service secret>"
uv run --locked uvicorn inferx.api:app --host 127.0.0.1 --port 8000
```

The process allows at most two gateway attempts per decision (one retry for a bounded transient failure); the benchmark harness disables retries and caps a whole benchmark invocation at five external requests across its selected external arms. The separate fixed smoke script caps each approved run at five requests with no retries. A shared service key is authentication, not a per-user quota. Serverless process limits are not a global spending cap: configure provider-account usage/spend controls and platform rate limits before public exposure. External JEV calls and benchmark runs are not performed by tests. See the [JEV adapter notes](docs/deployment/JEV_DECISIONS.md), [paired benchmark protocol](docs/benchmarks/DECISION_PROVIDERS.md), and [session evidence](docs/codex/sessions/CX-005.md).

For an already-hosted, authenticated InferX-compatible classifier, the API supports an explicit remote opt-in. Inject the key from a secret manager and configure an HTTPS endpoint; do not commit credentials:

```powershell
$env:INFERX_CLASSIFIER = "remote-transformer-v1"
$env:INFERX_REMOTE_URL = "https://classifier.example/v1/classify"
$env:INFERX_REMOTE_API_KEY = "<deployment secret>"
$env:INFERX_REMOTE_MODEL_VERSION = "distilbert-v1"
$env:INFERX_REMOTE_TIMEOUT_SECONDS = "2"
$env:INFERX_REMOTE_FALLBACK = "rules-v1"
uv run --locked uvicorn inferx.api:app --host 127.0.0.1 --port 8000
```

The adapter uses a bounded timeout and response size, validates the existing classification schema, reports the model ID at `GET /v1/model`, and falls back to local `rules-v1` by default. `INFERX_REMOTE_FALLBACK=error` disables fallback. No hosted endpoint is included or deployed. Read the [remote inference and cloud storage constraints](docs/research/CLOUD_EXECUTION.md) before connecting user data.

## Configuration and secrets

Run the development service on loopback. Public exposure requires authentication, rate limits and operational controls. The API issues request IDs, validates message and body sizes, and emits decision metadata through the `inferx.decisions` logger when INFO logging is enabled. It avoids recording prompt and conversation contents. Future integrations must read credentials from environment variables or a secret manager.

## License

The participant confirmed [MIT](LICENSE) in [ADR-0003](docs/architecture/decisions/ADR-0003-license-and-release.md). Review future dependencies, model weights and datasets for compatible terms.

## Competition and project status

Competition requirements in the project brief are participant-supplied and have not been independently verified. See the [competition checklist](docs/codex/COMPETITION_CHECKLIST.md). This project does not yet claim compliance, public deployment or benchmark results.
