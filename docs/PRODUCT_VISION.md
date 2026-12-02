# InferX product vision

**Status:** planned product direction; no application behavior or performance has yet been measured.

## Vision

Give AI application developers one transparent policy layer that can decide, for each request, what context is relevant, which execution path is appropriate, and whether the result needs another pass. Optimize for **cost and latency per successful task**, subject to quality, privacy, reliability and user control.

## The problem to test

An application can waste compute through static model choices, repeated irrelevant history, needless high-capability calls, unnecessary retries or verification, and failed outputs that need rework. A router that only selects a model does not by itself decide what context to send, manage topic switches, execute bounded tools, or establish whether the final task succeeded. However, existing platforms already cover meaningful parts of this space. InferX must show that putting the decisions behind one measurable policy and feedback loop adds value for a specific workflow.

## Initial users

- **AI application developers** operating multiple model providers and wanting a drop-in gateway with inspectable policies.
- **Teams with long-lived conversations** where topic switching, relevance and privacy boundaries affect token spend and answer quality.
- **Cost- and latency-sensitive product teams** that need to compare routing strategies against task-level quality rather than raw token use alone.
- **Platform and enterprise teams** needing tenant-aware controls, model/provider policy, traces, governance and integration points.

These are candidate users, not validated market findings. Interview developers and test a narrow workflow before expanding.

## Product principles

1. **Success over cheapness:** optimize cost/latency per successful task, with quality thresholds and safe escalation.
2. **Visible decisions:** expose route, confidence, context selection, tool calls, verification, timings and estimated/actual provider usage without exposing private chain-of-thought.
3. **User and developer control:** explicit model pinning, context exclusions, policy configuration, limits, opt-out and graceful bypass.
4. **Relevant context, scoped by identity:** retrieve concise, sourced memories and topic state, never blend tenants or silently treat uncertain references as facts.
5. **Progressive complexity:** rules first; lightweight classifiers and more complex components only when holdout evidence justifies their operating cost.
6. **Honest evidence:** publish methods, baselines, raw aggregate results, limitations and provenance.

## Initial outcome measures

Primary: **cost per successful task** at a preregistered quality threshold. Report success rate and quality alongside it. Secondary: end-to-end p50/p95 latency, input/output tokens, context precision/recall, classification macro F1, route regret, tool/verification overhead, failure and escalation rates, and resource footprint.

Task success, quality rubric, costs, provider versions and workload must be defined before comparing a policy. There are no baseline values yet.

## Product boundary for the MVP

Start with a single-process, OpenAI-compatible gateway and replaceable classifier/context/router/verifier interfaces. Support explicit policy, safe fallback, direct-route override and structured traces. Keep training offline. Keep execution tools opt-in and allowlisted. A classifier for topic and task routing is not a general-purpose agent, memory database or model-serving runtime.

## Hypotheses and falsification

| Hypothesis | Evidence that would support it | Evidence that would weaken it |
|---|---|---|
| A lightweight intent/complexity classifier can route a subset to lower-cost paths with acceptable quality. | Paired evaluation improves cost per successful task at a fixed quality floor, after including routing and escalation overhead. | Quality loss, route regret or overhead erases savings across representative workloads. |
| Selective context can reduce prompt tokens without losing important facts. | On held-out long-context and topic-switch cases, token use falls while task success and required-fact recall remain within preregistered bounds. | Important facts are omitted, wrong topics are restored, or summarization/retrieval cost offsets savings. |
| A single policy trace can make multi-stage optimization easier to evaluate and debug. | Developers can attribute cost, latency and quality failures to decisions and reproduce policies. | Existing tools already provide sufficient end-to-end evidence or integration burden exceeds benefit. |

## Non-goals for the first release

- Claiming universal savings or universal superiority over existing routers/frameworks.
- Training a large model or requiring a GPU.
- Automatically executing arbitrary agents or user-authorized external actions.
- Replacing orchestration frameworks, vector databases or provider runtimes.
- Enforcing a hosted JEV/Jev dependency before its current availability, terms, data handling and performance are verified.
