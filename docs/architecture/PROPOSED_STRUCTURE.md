# Proposed repository structure

This is a future-facing layout, not a claim that these application modules exist. Add directories when their first accepted implementation is ready; do not create empty scaffolding for every stretch feature.

```text
inferx/
├── AGENTS.md
├── README.md
├── LICENSE                         # Existing MIT text; participant confirmation pending
├── .gitignore
├── pyproject.toml                  # Proposed Python config once runtime choice is approved
├── src/inferx/
│   ├── api/                        # OpenAI-compatible request/response boundary
│   ├── policy/                     # Explicit decision schema and policy evaluation
│   ├── intelligence/               # Rules, optional ML/Jev classifier adapters
│   ├── context/                    # Topic state, retrieval, provenance, prompt assembly
│   ├── routing/                    # Model selection, budgets, fallback
│   ├── providers/                  # Provider adapters and normalized usage
│   ├── agents/                     # Optional allowlisted agent/tool registry
│   ├── verification/               # Selective deterministic/model verification
│   ├── telemetry/                  # Redacted structured traces and metrics
│   └── config/                     # Validated configuration and safe defaults
├── tests/
│   ├── unit/
│   ├── contract/
│   └── integration/
├── data/
│   ├── manifests/                  # Provenance and split manifests; data itself may be external
│   └── README.md                   # Acquisition, license and privacy notes
├── models/                         # Small versioned references/metadata only; weights external
├── experiments/
│   ├── configs/
│   └── scripts/
├── results/                        # Aggregate reproducible outputs; no secrets/PII
├── docs/
│   ├── architecture/
│   │   └── decisions/
│   ├── benchmarks/
│   ├── codex/sessions/
│   └── research/
└── .github/workflows/              # CI after platform and checks are selected
```

### Structure rules

- Keep online-serving modules under `src/inferx/`; keep dataset preparation/training/evaluation under `experiments/` or a separate CLI boundary.
- Store data provenance and manifests in Git; do not commit raw licensed/private data, model weights or customer traces by default.
- Keep tests offline by default. Contract tests may use local fakes; paid/live-provider checks are opt-in.
- Avoid a database, dashboard, microservices or generated SDK directories until an accepted feature needs them.
- Revisit this tree after the initial API and classifier interfaces exist; delete planned entries that do not earn their complexity.
