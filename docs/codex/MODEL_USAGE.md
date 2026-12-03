# Model and reasoning-effort record

**Session:** CX-001, 2026-12-02 (Asia/Calcutta project date context).

| Field | Value | Evidence status |
|---|---|---|
| Codex model identifier | Pending participant confirmation | Not exposed in the session metadata available to this record |
| Reasoning effort | Pending participant confirmation | Not exposed in the session metadata available to this record |
| Other model/provider calls for project work | None recorded in this session | No product model was invoked, trained or benchmarked |
| External research | Web search results from primary documentation and repository/paper pages | Sources listed in `docs/research/PROBLEM_ANALYSIS.md`; web tool identity is not model-use metadata |
| Delegated agents | None | No agents spawned |

Never substitute a model name suggested by system catalogs or a default guess. Participant should confirm any unavailable Codex session metadata if it is required by the evidence pack.

## CX-002

| Field | Value | Evidence |
| --- | --- | --- |
| Codex model identifier | `gpt-6.2-sol` | Session runtime metadata |
| Reasoning effort | Pending participant confirmation | No setting supplied |
| Product inference and training | None | The measured classifier was deterministic Python rules |
| Delegated agents | None | This session used one Codex agent |

## CX-003

The runtime identifies Codex as `gpt-6.2-sol`. Reasoning effort was unavailable and participant confirmation was requested. Codex authored the separate synthetic training and holdout batches. The evaluated learned classifier was locally trained Logistic Regression using scikit-learn 1.9.1. No delegated agents or external inference services were used.

## CX-003B

Available runtime metadata identifies the Codex model as `gpt-6.2-sol`. Reasoning effort remains pending participant confirmation. Codex wrote 48 synthetic challenge examples. Scikit-learn 1.9.1 executed the measured classical models locally. No external inference or transformer training was used.

## CX-004

Available runtime metadata identifies the Codex model as `gpt-6.2-sol`. Reasoning effort is not exposed in the available session metadata and remains pending participant confirmation. No delegated agents or model inference services were used. Transformer training was not executed; no cloud notebook runtime was available to this session.

## CX-005

Codex model identifier and reasoning effort are not exposed in the available live-session metadata; both remain pending participant confirmation. No delegated agents or live model inference services were used. The Jev HTTP contract tests used a mocked transport only.
