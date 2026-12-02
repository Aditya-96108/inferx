# Problem analysis and competitive research framework

**Research date:** 2026-12-02. Claims below reflect linked primary sources checked for this planning session; product surfaces change and must be rechecked before implementation or submission. Competition rules are participant-provided and remain unverified.

## Problem decomposition

### Potential sources of unnecessary compute

- A static choice sends every request to the same tier even when difficulty and task needs vary.
- Long conversation histories may contain repeated or irrelevant turns; sending them again can consume input tokens. Whether they are actually billed depends on the provider and caching policy.
- Broad tool or agent workflows may invoke expensive steps that are not needed for a straightforward request.
- Repeated retries, verification or escalation can increase spend and latency, especially when policy does not account for what earlier steps cost.
- Failed or low-quality answers consume resources and may require a second user turn or human repair.

The existence and scale of these costs are workflow- and provider-dependent. InferX has no production workload measurement yet.

### Why static model selection may be inefficient

Task difficulty, output constraints, freshness, modality, privacy, latency budgets and provider availability differ by request. A fixed model is simple and predictable, but can over-serve easy requests or under-serve difficult ones. Adaptive selection introduces classifier errors, policy overhead, provider drift and more failure modes; measure those costs against the static baseline.

### Why raw conversation history may be wasteful

Conversation history preserves continuity but can accumulate stale or unrelated material, causing repeated tokens, attention dilution, prompt injection carryover and possible privacy overexposure. Summaries and retrieval reduce payload size but risk omitting critical facts, losing provenance or merging topics. Context selection needs a relevance measure, topic-aware state, safe isolation, and a direct full-context comparator.

### Why ambiguous context switches are hard

Users commonly refer to a prior topic with shorthand (“go back to the deployment issue”) or a pronoun (“use that budget”). A system must distinguish continuation, new topic, restoration of an older topic and a cross-topic dependency. Some references remain ambiguous. The safe behavior is to retain candidate interpretations and ask for clarification or use the least harmful bounded action rather than silently selecting a topic.

### Why a model router alone is incomplete

A router can select among candidate models, but task success can also depend on context quality, multi-step tool execution, state management, verification and recovery. A gateway that coordinates these decisions could expose end-to-end costs and outcomes, but coordination itself adds latency, dependencies and privacy surface. Existing products already cover gateways, semantic decisions, orchestration and memory; the gap is not assumed.

## Candidate beneficiaries

Developers and enterprises running multi-provider AI applications, especially long-lived support/coding/research conversations and multi-step tasks with differentiated quality or latency needs. Validate with user interviews and representative traces; do not infer market size or demand from the problem description.

## Competitive landscape: capability comparison framework

This is a first-pass positioning aid, not an exhaustive feature audit. “Verified” below means supported by the linked primary source at research time. Absence from a source is not proof a product lacks a capability.

| System | Verified scope from primary sources | What InferX must compare | Potential distinction to test |
|---|---|---|---|
| LiteLLM | Gateway/router documentation covers routing, load balancing, retries/fallbacks and routing strategies; current docs also describe auto routing. [Routing](https://docs.litellm.ai/docs/routing), [strategies](https://docs.litellm.ai/docs/router/learn/strategies), [auto routing](https://docs.litellm.ai/docs/proxy/auto_routing) | Provider coverage, policy/observability, deployment overhead, total call economics | Task-level context plus route plus verification optimization with comparable, reproducible quality accounting; validate actual gap against current features. |
| RouteLLM | Open-source model serving/evaluation framework with trained routers, OpenAI-compatible serving, benchmarks and model-pair routing in repository documentation. [Repository](https://github.com/lm-sys/RouteLLM), [paper](https://arxiv.org/abs/2406.18665) | How routing method, models, threshold and benchmark match InferX workload | Extend the unit of evaluation beyond pairwise/single request model selection to topic-aware context and multi-step task completion, if evidence supports it. |
| vLLM Semantic Router | Open decision layer between agent harnesses and models; docs describe signals, policies, model selection/coordination, plugins, YAML control plane and observability. [System overview](https://github.com/vllm-project/semantic-router/blob/main/website/docs/overview/semantic-router-overview.md) | Its coverage and deployment/integration requirements overlap broadly with InferX's proposed routing/control layer | Do not claim broad routing or policy novelty. Test a lightweight local development experience and a task-success benchmark focused on context switching and full workflow overhead. |
| OpenAI Agents SDK | Official docs describe code-first agents, tools, handoffs, guardrails, tracing and sessions. [SDK overview](https://developers.openai.com/api/docs/guides/agents/sdk), [orchestration](https://developers.openai.com/api/docs/guides/agents/orchestration), [tracing](https://developers.openai.com/api/docs/guides/agents-api/tracing) | Fit for tool orchestration, state, observability and provider/model policy in supported configurations | InferX could complement an SDK as a provider-neutral policy gateway, not replace its agent loop. Demonstrate integration and incremental value. |
| LangGraph | Official docs cover graph execution, checkpointing/persistence and memory patterns. [Memory](https://langchain-ai.github.io/langgraph/concepts/memory/), [checkpoints](https://langchain-ai.github.io/langgraph/reference/checkpoints/) | State, recovery, memory retrieval, control and observability versus a gateway-focused policy layer | Interoperate with frameworks; differentiate only if end-to-end inference economics and transparent decisions improve over an equivalent LangGraph baseline. |
| Context engineering/memory systems | A broad category, not one product. LangGraph memory docs distinguish short-/long-term memory and semantic/procedural patterns; evaluate concrete systems such as a summarizer, retrieval store and framework memory implementation. [LangGraph memory](https://langchain-ai.github.io/langgraph/concepts/memory/) | Retrieval quality, provenance, tenant isolation, topic restoration, token/latency overhead, portability | Explicit topic graph with ambiguity handling and measurable context precision/recall, if it beats full history and established memory baselines. |

### Defensible differentiation, if demonstrated

InferX should not claim invention of model routing, semantic classification, context engineering, agents, tool use, verification, or telemetry. Potential defensible value is an integrated, reproducible policy loop that jointly evaluates request classification, topic-aware context selection, adaptive model choice and selective verification against **cost per successful task**, with per-decision traces, portable policy interfaces and local-first baselines. This is a hypothesis, and current vLLM Semantic Router already overlaps substantially in decision-layer scope. The narrowest promising research question may be topic-aware context switching plus task-level economics as an interoperable layer.

## Research questions still open

1. Which actual user workflow suffers enough from combined context and routing waste to justify another gateway?
2. Can a small classifier predict a cost/quality-appropriate path better than explicit user policy or existing auto routers?
3. Can topic-aware context reduce input tokens without increasing task failures, recovery turns, privacy exposure or time to answer?
4. What is the full marginal cost of classification, summarization, memory storage/retrieval, tracing and verification?
5. What concrete overlap and integration behavior do latest LiteLLM and vLLM Semantic Router versions provide?
6. What does the participant's “JEV” mean? If TypeSafe AI's **Jev** is intended, verify official API/SDK, terms, data handling, schema, reliability, price and latency before an adapter is approved.
7. Are the provided competition rubric and mandatory submission requirements accurate? Verify against official event material before treating them as rules.

## Evidence labels

- **Verified fact:** directly supported by a linked primary source at the cited date; scope is limited to the source.
- **Hypothesis:** plausible mechanism or product claim to test on a representative workload.
- **Planned:** intended work not yet implemented.
- **Unknown:** no sufficiently authoritative evidence or measurement yet.

## CX-004: classification-v3 experiment risks

The classification-v3 split is 2,412 train, 524 validation and 557 test rows. Its published manifest and benchmark are the source of counts below. Before fitting transformer candidates, treat the following as constraints on what these experiments can establish:

- **Severe class imbalance:** training has only eight examples each for research, data analysis and ambiguity. Validation and test contain similarly small supports for the rare taxonomy outcomes. Weighted loss can change optimization emphasis but cannot create coverage or representative variation.
- **Source-label confounding:** coding is principally supplied by MBPP prompts, mathematics by GSM8K questions, finance by BANKING77 plus mapped CLINC intents, general assistance by selected CLINC intents, and rare research examples by a narrow synthetic source. A model can exploit source style or task format rather than InferX domain semantics. Per-source and synthetic challenge slices are required; random row splits would not solve this.
- **Shortcut/template leakage:** v3 cleaning groups exact matches, source identities, shared template signatures and near-duplicate text before splitting. The challenge slice is forced into test. This reduces known leakage but cannot rule out semantic paraphrase overlap or broad source cues.
- **Domain and intent mismatch:** some upstream intent labels are mapped to InferX domains. For example, CLINC finance intents become finance and selected device actions become OOD relative to InferX's supported taxonomy. The resulting task is a deliberate product taxonomy projection, not the original publisher's intent benchmark.
- **Context-dependent ambiguity:** only a few ambiguity examples exist and the human review file has no participant-confirmed annotations. Eight-way single-label training is retained only to compare to the historical output taxonomy. It cannot separately validate ambiguity detection, reference resolution or confidence in missing context.
- **OOD overconfidence:** the OOD slice is built from selected intents and limited authored challenges. Softmax OOD/ambiguity class scores are not calibrated truth probabilities. ECE and risk-coverage are descriptive for this split, with temperature/acceptance selected on validation only.
- **Human-review status:** all 128 `confirmed_label` and adjudication fields in the local review export are blank. No independent human agreement rate or adjudicated confirmatory subset exists. Never silently convert these rows into training labels.

**Decision:** CX-004 does not create a synthetic v4 merely to reach a rare-class quota. The cloud notebook first runs a small engineering smoke test, then matched model experiments on the existing pinned v3 splits, explicitly labeled exploratory. To improve coverage, collect independently authored or properly licensed examples and complete blinded adjudication first; freeze a new grouped split before new model selection. A separately held-out adjudicated subset must remain untouched until final confirmation.

## Sources checked

- LiteLLM routing and auto-routing docs, accessed 2026-12-02: <https://docs.litellm.ai/docs/routing>, <https://docs.litellm.ai/docs/router/learn/strategies>, <https://docs.litellm.ai/docs/proxy/auto_routing>.
- RouteLLM repository and paper: <https://github.com/lm-sys/RouteLLM>, <https://arxiv.org/abs/2406.18665>.
- vLLM Semantic Router official overview: <https://github.com/vllm-project/semantic-router/blob/main/website/docs/overview/semantic-router-overview.md>.
- OpenAI Agents SDK and orchestration/tracing docs: <https://developers.openai.com/api/docs/guides/agents/sdk>, <https://developers.openai.com/api/docs/guides/agents/orchestration>, <https://developers.openai.com/api/docs/guides/agents-api/tracing>.
- LangGraph memory/checkpoint documentation: <https://langchain-ai.github.io/langgraph/concepts/memory/>, <https://langchain-ai.github.io/langgraph/reference/checkpoints/>.
- No official Jev source or GeeksforGeeks × OpenAI Build with Codex competition rules were verified in this session. Treat them as open research items.
